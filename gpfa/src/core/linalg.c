#include "linalg.h"

#include <math.h>
#include <string.h>

#ifdef GPFA_USE_ACCELERATE
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

/*
 * linalg.c — implementation outline.
 *
 * ORDER OF WORK
 *   1. Get every function correct with the plain triple-loop version.
 *   2. Check each one in tests/test_linalg.c, against small hand-worked
 *      examples and, with ACCEL=1, against Accelerate.
 *   3. Only then do the OPTIMIZATION notes, one at a time, re-running the
 *      tests and bench_estep after each change.
 *
 * GENERAL OPTIMIZATION NOTES (apply to gemm / syrk / chol / trsm)
 *   (a) Loop order for column-major: put the ROW index i innermost, so the
 *       innermost loop walks down a column with stride 1. For C = A B use
 *       j-k-i order:  for j { for k { b = B[k,j]; for i: C[i,j] += A[i,k]*b } }
 *   (b) Mark pointers `restrict` and hoist column base pointers out of the
 *       inner loop, so the compiler can auto-vectorize (check with
 *       -Rpass=loop-vectorize on clang).
 *   (c) Cache blocking: tile i/j/k in blocks of about 64 (tune it), so a tile
 *       of A, B and C fits in L1/L2 (Apple M-series: 128 KB L1d per P-core).
 *   (d) Register micro-kernel: compute a 4x4 or 8x4 block of C in registers
 *       with NEON float64x2_t intrinsics (vfmaq_f64), or let clang do it
 *       with -O3 -march=native / -mcpu=apple-m1.
 *   (e) Blocked Cholesky: factor a 64-wide panel with the scalar algorithm,
 *       then update the trailing matrix with SYRK/GEMM. Then almost all the
 *       flops run through your fast GEMM.
 *   (f) Symmetry: for SPD matrices only compute and store the lower triangle;
 *       mirror it only when a full matrix is required.
 *   (g) Packing: copy tiles of A and B into contiguous aligned buffers from a
 *       scratch arena before the micro-kernel. This is the big step from
 *       "blocked" to "near-BLAS" speed.
 *   (h) Threads: not needed for the project. If you want it, parallelize the
 *       E-step over TRIALS instead (embarrassingly parallel), not inside GEMM.
 */

/* ======================================================================== */
/* allocation / basic ops                                                    */
/* ======================================================================== */

/*
 * Conventions for this section (decided in Phase 1a):
 *   - New matrices get stride = rows (no padding): a full matrix is one
 *     contiguous block. Padding to 64 B columns is a Phase 7 experiment.
 *   - Loops run j (column) outside, i (row) inside, so the inner loop walks
 *     down a column with stride 1 (column-major, see types.h).
 *   - Shapes are ASSERTed; ASSERT stays on in -O3 builds.
 */

/* rows x cols matrix from arena `a`, contents uninitialized. The caller picks
 * the arena, and so the lifetime: perm (params), iter (one EM iteration) or
 * scratch (inside one function). */
Mat mat_push(Arena *a, i32 rows, i32 cols)
{
    ASSERT(rows >= 0 && cols >= 0);
    Mat m = {rows, cols, rows, PUSH_ARRAY(a, f64, (u64)rows * (u64)cols)};
    return m;
}

Mat mat_push_zero(Arena *a, i32 rows, i32 cols)
{
    ASSERT(rows >= 0 && cols >= 0);
    Mat m = {rows, cols, rows, PUSH_ARRAY_ZERO(a, f64, (u64)rows * (u64)cols)};
    return m;
}

Mat mat_push_identity(Arena *a, i32 n)
{
    Mat m = mat_push_zero(a, n, n);
    for (i32 i = 0; i < n; i++) MAT(m, i, i) = 1.0;
    return m;
}

/* A fresh contiguous copy. src may be a strided view; the copy has stride = rows. */
Mat mat_push_copy(Arena *a, Mat src)
{
    Mat m = mat_push(a, src.rows, src.cols);
    mat_copy(m, src);
    return m;
}

Vec vec_push(Arena *a, i32 n)
{
    ASSERT(n >= 0);
    Vec v = {n, PUSH_ARRAY(a, f64, n)};
    return v;
}

Vec vec_push_zero(Arena *a, i32 n)
{
    ASSERT(n >= 0);
    Vec v = {n, PUSH_ARRAY_ZERO(a, f64, n)};
    return v;
}

/* dst = src. Copied column by column because dst and src may have different
 * strides (e.g. copying a sub-block view into a fresh matrix). Partially
 * overlapping views are not supported (memcpy). */
void mat_copy(Mat dst, Mat src)
{
    ASSERT(dst.rows == src.rows && dst.cols == src.cols);
    if (dst.data == src.data && dst.stride == src.stride) return;  /* same view */
    for (i32 j = 0; j < src.cols; j++)
        memcpy(&MAT(dst, 0, j), &MAT(src, 0, j), (size_t)src.rows * sizeof(f64));
}

/* m = 0. One memset when the matrix is contiguous, else one per column (a
 * view with stride > rows must not touch the gap rows between its columns). */
void mat_set_zero(Mat m)
{
    if (m.stride == m.rows) {
        memset(m.data, 0, (size_t)m.rows * (size_t)m.cols * sizeof(f64));
        return;
    }
    for (i32 j = 0; j < m.cols; j++)
        memset(&MAT(m, 0, j), 0, (size_t)m.rows * sizeof(f64));
}

/* m *= s */
void mat_scale(Mat m, f64 s)
{
    for (i32 j = 0; j < m.cols; j++)
        for (i32 i = 0; i < m.rows; i++)
            MAT(m, i, j) *= s;
}

/* y += alpha * x  (BLAS "axpy", element-wise on matrices) */
void mat_axpy(Mat y, f64 alpha, Mat x)
{
    ASSERT(y.rows == x.rows && y.cols == x.cols);
    for (i32 j = 0; j < y.cols; j++)
        for (i32 i = 0; i < y.rows; i++)
            MAT(y, i, j) += alpha * MAT(x, i, j);
}

/* dst = src^T. If dst and src are the same square matrix, transpose in place
 * by swapping m[i,j] <-> m[j,i] for j > i (each pair swapped once). The
 * out-of-place loop would overwrite entries before reading them. Non-square
 * in-place transpose (the shape changes) is not supported.
 * OPTIMIZATION (Phase 7): 8x8 tiles, since one side is always a strided walk. */
void mat_transpose(Mat dst, Mat src)
{
    ASSERT(dst.rows == src.cols && dst.cols == src.rows);
    if (dst.data == src.data) {
        ASSERT(src.rows == src.cols && dst.stride == src.stride);
        for (i32 j = 1; j < src.cols; j++)
            for (i32 i = 0; i < j; i++) {
                f64 tmp = MAT(src, i, j);
                MAT(src, i, j) = MAT(src, j, i);
                MAT(src, j, i) = tmp;
            }
        return;
    }
    for (i32 j = 0; j < src.cols; j++)
        for (i32 i = 0; i < src.rows; i++)
            MAT(dst, j, i) = MAT(src, i, j);
}

/* m += s * I. Builds the sigma_n^2 * delta(t1,t2) term of the SE kernel
 * (Yu et al. Eq. 3); also used for jitter (K + eps I) and the R floor. */
void mat_diag_add(Mat m, f64 s)
{
    i32 n = MIN(m.rows, m.cols);
    for (i32 i = 0; i < n; i++) MAT(m, i, i) += s;
}

/* m = (m + m^T) / 2. Rounding breaks the exact symmetry of computed
 * covariances (e.g. E-step posteriors, §2); Cholesky then sees a slightly
 * non-symmetric matrix. Only the strict upper triangle is visited. */
void mat_symmetrize(Mat m)
{
    ASSERT(m.rows == m.cols);
    for (i32 j = 1; j < m.cols; j++)
        for (i32 i = 0; i < j; i++) {
            f64 v = 0.5 * (MAT(m, i, j) + MAT(m, j, i));
            MAT(m, i, j) = v;
            MAT(m, j, i) = v;
        }
}

/* tr(m) = sum_i m[i,i] */
f64 mat_trace(Mat m)
{
    ASSERT(m.rows == m.cols);
    f64 s = 0.0;
    for (i32 i = 0; i < m.rows; i++) s += MAT(m, i, i);
    return s;
}

/* tr(A B) = sum_{i,j} A[i,j] * B[j,i], in O(nm) without forming A B (which
 * would be O(n^2 m)). A is n x m, B is m x n. B is read along rows (strided);
 * fine at our sizes. Used for the trace terms of the GPFA likelihood and the
 * tau gradient (J. Neurophysiol. appendix). */
f64 mat_trace_prod(Mat A, Mat B)
{
    ASSERT(A.rows == B.cols && A.cols == B.rows);
    f64 s = 0.0;
    for (i32 j = 0; j < A.cols; j++)
        for (i32 i = 0; i < A.rows; i++)
            s += MAT(A, i, j) * MAT(B, j, i);
    return s;
}

/* ||A - B||_F = sqrt(sum (A[i,j] - B[i,j])^2). Used by tests to compare variants. */
f64 mat_frobenius_diff(Mat A, Mat B)
{
    ASSERT(A.rows == B.rows && A.cols == B.cols);
    f64 s = 0.0;
    for (i32 j = 0; j < A.cols; j++)
        for (i32 i = 0; i < A.rows; i++) {
            f64 d = MAT(A, i, j) - MAT(B, i, j);
            s += d * d;
        }
    return sqrt(s);
}

/* Debug print: name, shape, then at most 8x8 entries ("..." marks the rest). */
void mat_print(const char *name, Mat m)
{
    enum { MAX_SHOW = 8 };
    printf("%s (%d x %d):\n", name ? name : "Mat", m.rows, m.cols);
    i32 nr = MIN(m.rows, MAX_SHOW), nc = MIN(m.cols, MAX_SHOW);
    for (i32 i = 0; i < nr; i++) {
        for (i32 j = 0; j < nc; j++) printf(" %10.4g", MAT(m, i, j));
        printf(m.cols > MAX_SHOW ? "  ...\n" : "\n");
    }
    if (m.rows > MAX_SHOW) printf("  ...\n");
}

/* x . y with Kahan (compensated) summation. `c` carries the low-order bits
 * lost when each term is added to the running sum, and they are fed back
 * into the next term. Summation error is O(eps) instead of O(n eps), for
 * about 4 flops per term instead of 2. Only the summation is compensated:
 * each product x[i]*y[i] is still rounded once.
 * Requires strict IEEE arithmetic: -ffast-math would let the compiler
 * simplify c = (t - s) - yi to 0 and silently remove the compensation. */
f64 vec_dot(Vec x, Vec y)
{
    ASSERT(x.n == y.n);
    f64 s = 0.0, c = 0.0;
    for (i32 i = 0; i < x.n; i++) {
        f64 yi = x.data[i] * y.data[i] - c;
        f64 t = s + yi;
        c = (t - s) - yi;
        s = t;
    }
    return s;
}

/* ======================================================================== */
/* BLAS-like products                                                        */
/* ======================================================================== */

void gemm(f64 alpha, Mat A, Trans ta, Mat B, Trans tb, f64 beta, Mat C)
{
#ifdef GPFA_USE_ACCELERATE
    // REFERENCE PATH (verification only):
    // cblas_dgemm(CblasColMajor, ta ? CblasTrans : CblasNoTrans,
    //             tb ? CblasTrans : CblasNoTrans, C.rows, C.cols, K,
    //             alpha, A.data, A.stride, B.data, B.stride, beta, C.data, C.stride);
    // Tip: keep your own version callable as gemm_ref() so the test can
    // compare both in the same binary.
#endif
    // Step 1: Work out the effective shapes:
    //           op(A) is M x K, op(B) is K x N, C is M x N. ASSERT they agree.
    // Step 2: If beta != 1, scale C by beta first (if beta == 0, SET C to 0
    //         rather than multiply, so NaN garbage in C does not propagate).
    // Step 3: Handle the 4 transpose cases. Simplest correct version:
    //           C[i,j] += alpha * sum_k opA(i,k) * opB(k,j)
    //         where opA(i,k) = ta ? A[k,i] : A[i,k], etc.
    // Step 4 (OPTIMIZATION): specialise the NO_TRANS/NO_TRANS case in j-k-i
    //         order (note (a)), then block it (c), then add a micro-kernel (d).
    //         For TRANS A, the inner loop over k walks down column i of A,
    //         which is contiguous, so it becomes a dot product.
    // Cost: 2 M N K flops.
}

void gemv(f64 alpha, Mat A, Trans ta, Vec x, f64 beta, Vec y)
{
    // NO_TRANS: y = beta y; for j: { xj = alpha*x[j]; for i: y[i] += A[i,j]*xj }
    //           (column axpy form, stride 1 inner loop.)
    // TRANS   : y[j] = beta*y[j] + alpha * dot(A[:,j], x)   (dot form, stride 1.)
    // Cost: 2 M N.
}

void syrk_t(f64 alpha, Mat A, f64 beta, Mat C)
{
    // Computes C = alpha * A^T A + beta * C,  with A n x k and C k x k.
    // Step 1: For j in 0..k-1, for i in j..k-1 (lower triangle only):
    //            C[i,j] = beta*C[i,j] + alpha * dot(A[:,i], A[:,j]).
    //         Both columns are contiguous, so this is pure dot products.
    // Step 2: Mirror the lower triangle to the upper.
    // Cost: n k^2 flops (half of a GEMM).
    // Use: C^T R^{-1} C with diagonal R: first B = diag(R^{-1/2}) C
    //      (mat_scale_rows), then syrk_t(1, B, 0, out).
}

void mat_scale_cols(Mat B, Mat A, Vec d)
{
    // B[:,j] = d[j] * A[:,j]   (B may alias A)
}

void mat_scale_rows(Mat B, Vec d, Mat A)
{
    // B[i,j] = d[i] * A[i,j]   (B may alias A)
    // Use: R^{-1} C with R diagonal: never form R^{-1} as a q x q matrix.
}

/* ======================================================================== */
/* Cholesky family                                                           */
/* ======================================================================== */

int chol_inplace(Mat A)
{
#ifdef GPFA_USE_ACCELERATE
    // REFERENCE: dpotrf_("L", &n, A.data, &lda, &info); return info;
#endif
    // Column-oriented (left-looking) Cholesky, A = L L^T, lower triangle:
    // for j = 0..n-1:
    //   Step 1: s = A[j,j] - sum_{k<j} L[j,k]^2
    //   Step 2: if s <= 0 (or not finite) return j+1. The matrix is not PD;
    //           the caller can add jitter and retry.
    //   Step 3: L[j,j] = sqrt(s)
    //   Step 4: for i = j+1..n-1:
    //             L[i,j] = (A[i,j] - sum_{k<j} L[i,k] L[j,k]) / L[j,j]
    //   (Step 4 written column-wise: L[j+1:,j] -= L[j+1:,0:j] * L[j,0:j]^T,
    //    which is a GEMV, then scale by 1/L[j,j].)
    // Then zero the strict upper triangle (or just never read it).
    // Cost: n^3 / 3 flops.
    // OPTIMIZATION (e): blocked right-looking version with block size nb:
    //   factor diagonal block -> TRSM the panel below -> SYRK/GEMM-update the
    //   trailing submatrix. Almost all flops then run inside your fast GEMM.
    return 0;
}

void trsm_lower(Mat L, Mat B)
{
    // Solve L X = B, overwrite B with X (forward substitution, column by column):
    // for each column b of B:
    //   for i = 0..n-1:  b[i] = (b[i] - sum_{k<i} L[i,k] b[k]) / L[i,i]
    // Column-major friendly form ("axpy" order):
    //   for k = 0..n-1: b[k] /= L[k,k]; b[k+1:] -= b[k] * L[k+1:,k]
    // Cost: n^2 per right-hand side.
}

void trsm_lower_t(Mat L, Mat B)
{
    // Solve L^T X = B (back substitution), overwrite B:
    // for i = n-1..0:  b[i] = (b[i] - sum_{k>i} L[k,i] b[k]) / L[i,i]
    // Here the inner sum walks down column i of L, which is contiguous: good.
}

void chol_solve(Mat L, Mat B)
{
    // A X = B with A = L L^T:
    //   trsm_lower(L, B);     // L  Z = B
    //   trsm_lower_t(L, B);   // L^T X = Z
    // NEVER form A^{-1} just to multiply by it. Solves are cheaper and more
    // accurate. Only form an inverse when the inverse itself is needed (e.g.
    // Sigma, the posterior covariance, IS the inverse we want).
}

f64 chol_logdet(Mat L)
{
    // 2 * sum_i log(L[i,i]).  Never compute det() directly: it overflows or
    // underflows for pT ~ 1000.
    return 0.0;
}

void chol_inverse(Mat L, Mat Ainv)
{
#ifdef GPFA_USE_ACCELERATE
    // REFERENCE: copy L into Ainv; dpotri_("L", ...); then mirror lower->upper.
#endif
    // Option A (simple): Ainv = I, then chol_solve(L, Ainv).   Cost: ~ n^3.
    // Option B (faster, ~ n^3/3 + n^3/3):
    //   1. W = L^{-1} by forward-substituting the identity (W is lower
    //      triangular, so skip the zeros).
    //   2. Ainv = W^T W (a SYRK-like product of triangular matrices).
    // Afterwards call mat_symmetrize(Ainv).
}

int spd_inverse_logdet(Mat A, Mat Ainv, f64 *logdet)
{
    // Step 1: ArenaTemp s = scratch_get(NULL, 0); L = mat_push_copy(s.arena, A);
    // Step 2: info = chol_inplace(L). If info != 0, then (optionally) retry with
    //         jitter: add eps*I, with eps = 1e-10 * trace(A)/n, growing by 10x up
    //         to a few times; log a warning if jitter was needed.
    // Step 3: if (logdet) *logdet = chol_logdet(L).
    // Step 4: chol_inverse(L, Ainv).
    // Step 5: temp_end(s); return info.
    return 0;
}

/* ======================================================================== */
/* symmetric eigen-decomposition                                             */
/* ======================================================================== */

void sym_eigen_jacobi(Mat A, Mat V, Vec w, f64 tol, i32 max_sweeps)
{
#ifdef GPFA_USE_ACCELERATE
    // REFERENCE: dsyev_("V", "L", ...) (gives ascending order, so reverse it).
#endif
    // Cyclic Jacobi (Golub & Van Loan §8.5): repeatedly zero off-diagonal
    // entries with Givens rotations until off(A) < tol * ||A||_F.
    // Step 1: V = I.
    // Step 2: for sweep in 0..max_sweeps:
    //           off = sqrt(sum_{i != j} A[i,j]^2); if off < tol: break.
    //           for p < q:
    //             if |A[p,q]| tiny: continue
    //             theta = (A[q,q] - A[p,p]) / (2 A[p,q])
    //             t = sign(theta) / (|theta| + sqrt(theta^2 + 1))
    //             c = 1/sqrt(t^2+1); s = t c
    //             Apply the rotation J(p,q,c,s) to rows and cols p,q of A:
    //               A <- J^T A J   (only rows/cols p and q change)
    //             V <- V J        (columns p and q of V change)
    // Step 3: w[i] = A[i,i].
    // Step 4: Sort (w, columns of V) in DESCENDING order of w.
    // Why Jacobi: simple, very accurate, and fine for the sizes we need
    // (q ~ 100-200 for PCA, p ~ 10-20 for orthonormalization).
    // Cost: ~ O(n^3) per sweep, about 5-10 sweeps.
}

/* ======================================================================== */
/* structured matrices                                                       */
/* ======================================================================== */

void toeplitz_solve(Vec r, Vec b, Vec x, f64 *logdet)
{
    // Solve T x = b where T[i,j] = r[|i-j|] is SPD (the GP kernel matrix on
    // evenly spaced bins). Levinson–Durbin recursion (Golub & Van Loan §4.7):
    //   Normalise: work with r/r[0] (T has a unit diagonal), then rescale.
    //   Keep y (the Yule–Walker solution) and x, updated from size k to k+1:
    //     beta_k  = (1 - alpha_{k-1}^2) beta_{k-1}         (beta_0 = 1)
    //     mu      = (b[k] - r[1:k+1]^T reverse(x[0:k])) / beta_k
    //     x[0:k] += mu * reverse(y[0:k]); x[k] = mu
    //     alpha   = -(r[k+1] + r[1:k+1]^T reverse(y[0:k])) / beta_k
    //     y[0:k] += alpha * reverse(y[0:k]); y[k] = alpha
    //   log det T = n log r[0] + sum_k log beta_k.
    // Cost: O(n^2) instead of O(n^3), with O(n) memory (scratch arena).
    // Numerical note: Levinson is only weakly stable. The SE kernel with a
    // large tau is very ill-conditioned (that is why sigma_n^2 = 1e-3 is
    // added); compare against Cholesky in the tests.
}

void toeplitz_inverse(Vec r, Mat Tinv, f64 *logdet)
{
    // Trench's algorithm (G&VL §4.7.4): the inverse of a symmetric Toeplitz
    // matrix is persymmetric and fully determined by its first column, which
    // comes from one Levinson solve with b = e_1. The remaining entries
    // follow from a recurrence in O(n^2):
    //   Step 1: Solve the Yule–Walker system to get v = first column of T^{-1}.
    //   Step 2: Fill Tinv[0,:] and Tinv[:,0] from v.
    //   Step 3: For i, j >= 1:
    //             Tinv[i,j] = Tinv[i-1,j-1] + (v[i] v[j] - v[n-j] v[n-i]) / v[0]
    //           (only fill one triangle, then mirror and use persymmetry).
    // Simpler fallback: n Levinson solves against e_j (O(n^3)). That is still
    // useful as a benchmark row.
}

void kron_identity_apply(Mat M, i32 T, Mat X, Mat Y)
{
    // Y = (I_T kron M) X, where M is a x b, X is (b*T) x k and Y is (a*T) x k.
    // For each t: Y[t*a:(t+1)*a, :] = M * X[t*b:(t+1)*b, :]   (one small GEMM per t)
    // Use mat_view() for the blocks, so nothing is copied.
    // Even better: if X is re-viewed as a b x (T*k) matrix (each time block
    // becomes a column group), the whole thing is ONE gemm: M * Xr.
    // That trick works when k == 1: reshape the stacked vector xbar (pT x 1)
    // to p x T, which is exactly the "X" matrix of the model.
    // Use: C-bar xbar, C-bar^T R-bar^{-1} (ybar - dbar) in the E-step.
}

void mat_expm(Mat A, Mat out)
{
    // Pade(13) scaling and squaring (Higham 2005), or a simpler Pade(6):
    // Step 1: s = max(0, ceil(log2(||A||_1 / theta))); A_s = A / 2^s.
    // Step 2: Compute U, V from the even/odd Pade polynomial terms of A_s.
    // Step 3: Solve (V - U) R = (V + U) with an LU or Cholesky-free solve.
    //         (V - U is not SPD in general, so this needs a small
    //         partial-pivot LU: write a tiny lu_solve here.)
    // Step 4: Square R s times: out = R^(2^s).
    // Only used on small (m x m, m <= 10) state-space matrices in kalman.c,
    // so it does not need to be fast.
}
