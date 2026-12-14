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

/*
 * Shared GEMM contract:  C = alpha * op(A) * op(B) + beta * C
 *   op(A) is M x K, op(B) is K x N, C is M x N.
 * Paper use sites ([JN] Appendix): Eq. A6  K C' (C K C' + R)^{-1}  and
 * Eq. A8  sum_t y_t [<x_t>' 1]  (= Y Xhat^T, the NO_TRANS/TRANS case).
 * Plain (non-Kahan) sums, like BLAS: error ~ K eps |A||B|.
 */

/* opA(i,k) for either transpose flag: (ta ? A[k,i] : A[i,k]). */
#define OP(M, t, r, c) ((t) ? MAT(M, c, r) : MAT(M, r, c))

/* Check shapes and aliasing, return the inner dimension K. */
static i32 gemm_check(Mat A, Trans ta, Mat B, Trans tb, Mat C)
{
    i32 M = ta ? A.cols : A.rows, KA = ta ? A.rows : A.cols;
    i32 KB = tb ? B.cols : B.rows, N = tb ? B.rows : B.cols;
    ASSERT(C.rows == M && C.cols == N && KA == KB);
    // C is written while A and B are still being read: they must not share
    // storage. (Only exact-base aliasing is detected, not partial overlap.)
    ASSERT(C.data != A.data || M * N == 0);
    ASSERT(C.data != B.data || M * N == 0);
    return KA;
}

/* C = beta * C, with beta == 0 meaning SET to zero: 0 * NaN = NaN, and C
 * often holds uninitialized arena memory (0xFF poison = NaN in debug). */
static void gemm_scale_beta(Mat C, f64 beta)
{
    if (beta == 0.0)      mat_set_zero(C);
    else if (beta != 1.0) mat_scale(C, beta);
}

/* Textbook triple loop, the test oracle. i-j outer, k inner: each C[i,j]
 * is one dot product of row i of op(A) with column j of op(B). Cost 2MNK. */
void gemm_ref(f64 alpha, Mat A, Trans ta, Mat B, Trans tb, f64 beta, Mat C)
{
    i32 K = gemm_check(A, ta, B, tb, C);
    gemm_scale_beta(C, beta);
    if (alpha == 0.0) return;
    for (i32 j = 0; j < C.cols; j++)
        for (i32 i = 0; i < C.rows; i++) {
            f64 s = 0.0;
            for (i32 k = 0; k < K; k++) s += OP(A, ta, i, k) * OP(B, tb, k, j);
            MAT(C, i, j) += alpha * s;
        }
}

/*
 * gemm: same arithmetic, loop order chosen per case so the innermost loop
 * is stride 1 in column-major memory (OPTIMIZATION note (a)).
 *   op(A) = A  (NN, NT): j-k-i "axpy" form   C[:,j] += A[:,k] * (alpha opB(k,j))
 *                        A's column k and C's column j are both contiguous;
 *                        opB(k,j) is one scalar per (k, j), so tb is free.
 *   op(A) = A' (TN, TT): i-j-k "dot" form    C[i,j] += alpha <A[:,i], opB(:,j)>
 *                        A's column i is contiguous; for TN so is B's column j,
 *                        for TT B is read along row j (stride B.stride).
 * Cost 2MNK flops. Blocking / micro-kernel come in Phase 7.
 */
void gemm(f64 alpha, Mat A, Trans ta, Mat B, Trans tb, f64 beta, Mat C)
{
    i32 K = gemm_check(A, ta, B, tb, C);
    gemm_scale_beta(C, beta);
    if (alpha == 0.0) return;

    if (!ta) {
        for (i32 j = 0; j < C.cols; j++) {
            f64 *c = &MAT(C, 0, j);
            for (i32 k = 0; k < K; k++) {
                f64 b = alpha * OP(B, tb, k, j);
                const f64 *a = &MAT(A, 0, k);
                for (i32 i = 0; i < C.rows; i++) c[i] += a[i] * b;
            }
        }
    } else {
        for (i32 j = 0; j < C.cols; j++)
            for (i32 i = 0; i < C.rows; i++) {
                const f64 *a = &MAT(A, 0, i);   // column i of A = row i of A'
                f64 s = 0.0;
                if (!tb) {
                    const f64 *b = &MAT(B, 0, j);
                    for (i32 k = 0; k < K; k++) s += a[k] * b[k];
                } else {
                    for (i32 k = 0; k < K; k++) s += a[k] * MAT(B, j, k);
                }
                MAT(C, i, j) += alpha * s;
            }
    }
}

/* y = beta * y, with beta == 0 meaning SET (same NaN reasoning as gemm). */
static void vec_scale_beta(Vec y, f64 beta)
{
    if (beta == 0.0)      memset(y.data, 0, (size_t)y.n * sizeof(f64));
    else if (beta != 1.0) for (i32 i = 0; i < y.n; i++) y.data[i] *= beta;
}

/*
 * y = alpha * op(A) * x + beta * y.   A is M x N.
 *   NO_TRANS (y: M, x: N): column-axpy form, y += A[:,j] * (alpha x[j]).
 *   TRANS    (y: N, x: M): dot form, y[j] += alpha <A[:,j], x>.
 * Both have a stride-1 inner loop. Use: Eq. A6's (y - d) applied to a
 * matrix, Eq. A9 residuals. Cost 2MN.
 */
void gemv(f64 alpha, Mat A, Trans ta, Vec x, f64 beta, Vec y)
{
    ASSERT(x.n == (ta ? A.rows : A.cols));
    ASSERT(y.n == (ta ? A.cols : A.rows));
    ASSERT(y.data != x.data || y.n == 0);
    vec_scale_beta(y, beta);
    if (alpha == 0.0) return;

    if (!ta) {
        for (i32 j = 0; j < A.cols; j++) {
            f64 xj = alpha * x.data[j];
            const f64 *a = &MAT(A, 0, j);
            for (i32 i = 0; i < A.rows; i++) y.data[i] += a[i] * xj;
        }
    } else {
        for (i32 j = 0; j < A.cols; j++) {
            const f64 *a = &MAT(A, 0, j);
            f64 s = 0.0;
            for (i32 i = 0; i < A.rows; i++) s += a[i] * x.data[i];
            y.data[j] += alpha * s;
        }
    }
}

/*
 * C = alpha * A' A + beta * C,  A n x k, C k x k symmetric.
 * Only the lower triangle (i >= j) is computed, each entry one dot product
 * of two contiguous columns, then mirrored. Only C's lower triangle is
 * READ for the beta term: C is assumed symmetric on entry.
 * Use: C' R^{-1} C with diagonal R, as (R^{-1/2} C)'(R^{-1/2} C):
 *   B = diag(R^{-1/2}) C (mat_scale_rows), then syrk_t(1, B, 0, out).
 * Cost n k(k+1) flops, about half of gemm(TRANS, NO_TRANS).
 */
void syrk_t(f64 alpha, Mat A, f64 beta, Mat C)
{
    ASSERT(C.rows == A.cols && C.cols == A.cols);
    ASSERT(C.data != A.data || C.rows == 0);
    i32 n = A.rows, k = A.cols;
    for (i32 j = 0; j < k; j++) {
        const f64 *aj = &MAT(A, 0, j);
        for (i32 i = j; i < k; i++) {
            const f64 *ai = &MAT(A, 0, i);
            f64 s = 0.0;
            for (i32 t = 0; t < n; t++) s += ai[t] * aj[t];
            f64 old = (beta == 0.0) ? 0.0 : beta * MAT(C, i, j);
            MAT(C, i, j) = old + alpha * s;
        }
    }
    for (i32 j = 1; j < k; j++)
        for (i32 i = 0; i < j; i++) MAT(C, i, j) = MAT(C, j, i);
}

/* B = A diag(d):  B[:,j] = d[j] A[:,j].  B may be A (element-wise, so
 * in place is safe). Cost MN. */
void mat_scale_cols(Mat B, Mat A, Vec d)
{
    ASSERT(B.rows == A.rows && B.cols == A.cols && d.n == A.cols);
    for (i32 j = 0; j < A.cols; j++) {
        f64 dj = d.data[j];
        for (i32 i = 0; i < A.rows; i++) MAT(B, i, j) = dj * MAT(A, i, j);
    }
}

/* B = diag(d) A:  B[i,j] = d[i] A[i,j].  B may be A.
 * Use: R^{-1} C with R diagonal (q x q never formed), Eqs. A6, A9.
 * Cost MN. */
void mat_scale_rows(Mat B, Vec d, Mat A)
{
    ASSERT(B.rows == A.rows && B.cols == A.cols && d.n == A.rows);
    for (i32 j = 0; j < A.cols; j++)
        for (i32 i = 0; i < A.rows; i++) MAT(B, i, j) = d.data[i] * MAT(A, i, j);
}

/* ======================================================================== */
/* Cholesky family                                                           */
/* ======================================================================== */

/*
 * Paper use sites ([JN] Appendix): every SPD inverse, solve and log-det.
 *   Eq. A5  Sigma = (Kbar^{-1} + I kron C'R^{-1}C)^{-1}   chol_inverse
 *   Eq. A6  E[x|y] (posterior mean)                      chol_solve
 *   Eq. A7  log N(y; d, C K C' + R): log-det + quad form chol_logdet, trsm
 *   Eq. A8  [C d] = Syx Sxx^{-1}                         chol_solve
 *   Eq. 3   K_i^{-1}, log|K_i| (non-Toeplitz path)        spd_inverse_logdet
 * Algorithms: Golub & Van Loan, Matrix Computations (4th ed.) §4.2 (Cholesky)
 * and §3.1 (triangular systems). Accelerate (dpotrf/dpotri) is used only in
 * tests, as with gemm.
 */

/*
 * A = L L^T, L lower triangular, overwriting A. Left-looking ("jik"):
 *   L[j,j] = sqrt(A[j,j] - sum_{k<j} L[j,k]^2)
 *   L[i,j] = (A[i,j] - sum_{k<j} L[i,k] L[j,k]) / L[j,j]      (i > j)
 * Column j is built in two stride-1 passes:
 *   1. a[j:] -= L[j:,k] * L[j,k]  for each earlier column k  (axpy)
 *   2. L[j,j] = sqrt(a[j]),  a[j+1:] /= L[j,j]
 * Returns 0, or j+1 if the pivot s at column j is <= 0 or not finite: the
 * leading (j+1)x(j+1) block of A is not (numerically) PD. Columns < j are
 * already overwritten by then. No jitter: GPFA's matrices are PD by
 * construction (Eq. 3 adds sigma_n^2 to K), so failure means a bug.
 * The strict upper triangle is set to 0, so L is a clean Mat.
 * Cost n^3/3 flops. Blocked right-looking version = OPTIMIZATION (e).
 */
int chol_inplace(Mat A)
{
    ASSERT(A.rows == A.cols);
    i32 n = A.rows;
    for (i32 j = 0; j < n; j++) {
        f64 *a = &MAT(A, 0, j);
        for (i32 i = 0; i < j; i++) a[i] = 0.0;          // strict upper part

        for (i32 k = 0; k < j; k++) {
            f64 ljk = MAT(A, j, k);
            const f64 *lk = &MAT(A, 0, k);
            for (i32 i = j; i < n; i++) a[i] -= lk[i] * ljk;
        }

        f64 s = a[j];
        if (!(s > 0.0) || !isfinite(s)) return j + 1;   // !(s > 0) also catches NaN
        f64 ljj = sqrt(s);
        a[j] = ljj;
        for (i32 i = j + 1; i < n; i++) a[i] /= ljj;
    }
    return 0;
}

/*
 * Solve L X = B for X, overwriting B (forward substitution). Per column b:
 *   for k: b[k] /= L[k,k];  b[k+1:] -= b[k] * L[k+1:,k]      (axpy, stride 1)
 * Once b[k] is final, its contribution is removed from every later row.
 * Cost n^2 flops per column of B.
 */
void trsm_lower(Mat L, Mat B)
{
    ASSERT(L.rows == L.cols && B.rows == L.rows);
    ASSERT(B.data != L.data || B.rows * B.cols == 0);
    i32 n = L.rows;
    for (i32 c = 0; c < B.cols; c++) {
        f64 *b = &MAT(B, 0, c);
        for (i32 k = 0; k < n; k++) {
            const f64 *lk = &MAT(L, 0, k);
            f64 bk = (b[k] /= lk[k]);
            for (i32 i = k + 1; i < n; i++) b[i] -= bk * lk[i];
        }
    }
}

/*
 * Solve L^T X = B for X, overwriting B (back substitution). Per column b:
 *   for i = n-1..0:  b[i] = (b[i] - <L[i+1:,i], b[i+1:]>) / L[i,i]
 * Row i of L^T is column i of L, so the dot product is stride 1.
 * Cost n^2 flops per column of B.
 */
void trsm_lower_t(Mat L, Mat B)
{
    ASSERT(L.rows == L.cols && B.rows == L.rows);
    ASSERT(B.data != L.data || B.rows * B.cols == 0);
    i32 n = L.rows;
    for (i32 c = 0; c < B.cols; c++) {
        f64 *b = &MAT(B, 0, c);
        for (i32 i = n - 1; i >= 0; i--) {
            const f64 *li = &MAT(L, 0, i);
            f64 s = b[i];
            for (i32 k = i + 1; k < n; k++) s -= li[k] * b[k];
            b[i] = s / li[i];
        }
    }
}

/*
 * Solve A X = B with A = L L^T, overwriting B:  L Z = B, then L^T X = Z.
 * Never form A^{-1} just to multiply by it: two solves cost 2 n^2 per column
 * (the same as one multiply by A^{-1}) without the n^3 inverse, and are
 * backward stable. Form the inverse only when it IS the output (Sigma).
 */
void chol_solve(Mat L, Mat B)
{
    trsm_lower(L, B);
    trsm_lower_t(L, B);
}

/*
 * log|A| = log|L|^2 = 2 sum_i log L[i,i]. Sums logs, never forms det():
 * det of a pT ~ 1000 covariance overflows or underflows f64
 * (range ~1e+-308) long before its log does.
 */
f64 chol_logdet(Mat L)
{
    ASSERT(L.rows == L.cols);
    f64 s = 0.0;
    for (i32 i = 0; i < L.rows; i++) s += log(MAT(L, i, i));
    return 2.0 * s;
}

/*
 * A^{-1} = L^{-T} L^{-1} = W^T W  with W = L^{-1}, computed IN Ainv:
 *  1. W = L^{-1}, lower triangular, into Ainv's lower part. Column j solves
 *     L w = e_j. w[0:j] = 0, so forward substitution starts at row j.
 *     About n^3/3 flops.
 *  2. Lower triangle of W^T W in place. For i >= j,
 *        (W^T W)[i,j] = sum_{k >= i} W[k,i] W[k,j]   (W[k,i] = 0 for k < i),
 *     a dot of two contiguous partial columns. Going j ascending, i ascending:
 *     entry (i,j) overwrites W[i,j], which no later entry reads (column j is
 *     only read from row i+1 on; later columns read columns >= j+1).
 *     About n^3/3 flops.
 *  3. Mirror lower -> upper: Ainv is exactly symmetric.
 * Total about 2n^3/3, vs about 2n^3 for chol_solve(L, I). No scratch.
 */
void chol_inverse(Mat L, Mat Ainv)
{
    ASSERT(L.rows == L.cols && Ainv.rows == L.rows && Ainv.cols == L.cols);
    ASSERT(Ainv.data != L.data || L.rows == 0);
    i32 n = L.rows;

    // 1. W = L^{-1}
    for (i32 j = 0; j < n; j++) {
        f64 *w = &MAT(Ainv, 0, j);
        for (i32 i = 0; i < n; i++) w[i] = 0.0;
        w[j] = 1.0;
        for (i32 k = j; k < n; k++) {
            const f64 *lk = &MAT(L, 0, k);
            f64 wk = (w[k] /= lk[k]);
            for (i32 i = k + 1; i < n; i++) w[i] -= wk * lk[i];
        }
    }

    // 2. lower(W^T W), in place
    for (i32 j = 0; j < n; j++) {
        const f64 *wj = &MAT(Ainv, 0, j);
        for (i32 i = j; i < n; i++) {
            const f64 *wi = &MAT(Ainv, 0, i);
            f64 s = 0.0;
            for (i32 k = i; k < n; k++) s += wi[k] * wj[k];
            MAT(Ainv, i, j) = s;
        }
    }

    // 3. mirror
    for (i32 j = 1; j < n; j++)
        for (i32 i = 0; i < j; i++) MAT(Ainv, i, j) = MAT(Ainv, j, i);
}

/*
 * Ainv = A^{-1}, *logdet = log|A| (logdet may be NULL). A is untouched
 * (it is copied to scratch first), so Ainv may BE A: an in-place inverse.
 * Returns chol_inplace's info. On failure *logdet = NaN and Ainv is
 * unspecified, with no jitter (see chol_inplace).
 * Cost n^3/3 + 2n^3/3 = n^3.
 */
int spd_inverse_logdet(Mat A, Mat Ainv, f64 *logdet)
{
    ASSERT(A.rows == A.cols && Ainv.rows == A.rows && Ainv.cols == A.cols);
    ArenaTemp s = scratch_get(NULL, 0);
    Mat L = mat_push_copy(s.arena, A);
    int info = chol_inplace(L);
    if (info == 0) {
        if (logdet) *logdet = chol_logdet(L);
        chol_inverse(L, Ainv);
    } else if (logdet) {
        *logdet = NAN;
    }
    temp_end(s);
    return info;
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
