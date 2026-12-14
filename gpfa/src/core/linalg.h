#ifndef GPFA_LINALG_H
#define GPFA_LINALG_H

/*
 * linalg.h — hand-rolled dense linear algebra on column-major Mat views.
 *
 * Everything GPFA needs reduces to a handful of kernels:
 *   GEMM / GEMV / SYRK     matrix products            (M-step, E-step)
 *   Cholesky + solves      SPD inverses and log-dets  (E-step, likelihood)
 *   Symmetric eigen        PCA, orthonormalizing C    (baselines, plotting)
 *   Toeplitz solver        fast K_i^{-1}              (kernel.c / estep.c)
 *
 * The functions are written first as textbook loops, then optimized (see
 * the OPTIMIZATION notes in linalg.c). Compile with ACCEL=1
 * (-DGPFA_USE_ACCELERATE) to route a REFERENCE implementation through Apple
 * Accelerate (BLAS/LAPACK). That is only for checking correctness and speed
 * in tests/benchmarks; your own code stays the default.
 *
 * Memory: functions named *_push allocate their result from the given
 * arena. All other functions write into caller-provided outputs.
 */

#include "types.h"
#include "arena.h"

typedef enum { NO_TRANS = 0, TRANS = 1 } Trans;

/* ---- allocation / basic ops ------------------------------------------- */

Mat  mat_push(Arena *a, i32 rows, i32 cols);          /* uninitialized   */
Mat  mat_push_zero(Arena *a, i32 rows, i32 cols);
Mat  mat_push_identity(Arena *a, i32 n);
Mat  mat_push_copy(Arena *a, Mat src);
Vec  vec_push(Arena *a, i32 n);
Vec  vec_push_zero(Arena *a, i32 n);

void mat_copy(Mat dst, Mat src);                      /* dst = src       */
void mat_set_zero(Mat m);
void mat_scale(Mat m, f64 s);                         /* m *= s          */
void mat_axpy(Mat y, f64 alpha, Mat x);               /* y += alpha * x  */
void mat_transpose(Mat dst, Mat src);                 /* dst = src^T     */
void mat_diag_add(Mat m, f64 s);                      /* m += s * I      */
void mat_symmetrize(Mat m);                           /* m = (m + m^T)/2 */
f64  mat_trace(Mat m);
f64  mat_trace_prod(Mat A, Mat B);                    /* tr(A B), no product formed */
f64  mat_frobenius_diff(Mat A, Mat B);                /* ||A - B||_F     */
void mat_print(const char *name, Mat m);

f64  vec_dot(Vec x, Vec y);

/* ---- BLAS-like products ------------------------------------------------ */

/* C = alpha * op(A) * op(B) + beta * C */
void gemm(f64 alpha, Mat A, Trans ta, Mat B, Trans tb, f64 beta, Mat C);
/* Same contract, textbook triple loop. Obviously correct, slow: the oracle
 * that tests compare gemm against. Never call it from model code. */
void gemm_ref(f64 alpha, Mat A, Trans ta, Mat B, Trans tb, f64 beta, Mat C);

/* y = alpha * op(A) * x + beta * y */
void gemv(f64 alpha, Mat A, Trans ta, Vec x, f64 beta, Vec y);

/* C = alpha * A^T A + beta * C   (only the lower triangle is computed, then mirrored).
 * Used for C^T R^{-1} C, written as (R^{-1/2} C)^T (R^{-1/2} C). */
void syrk_t(f64 alpha, Mat A, f64 beta, Mat C);

/* B = A * diag(d)  or  B = diag(d) * A   (scaling columns / rows) */
void mat_scale_cols(Mat B, Mat A, Vec d);
void mat_scale_rows(Mat B, Vec d, Mat A);

/* ---- Cholesky family (SPD matrices) ------------------------------------ */

/* In-place lower Cholesky: A = L L^T, L overwrites the lower triangle.
 * Returns 0 on success, or k+1 if the leading k x k minor is not positive definite. */
int  chol_inplace(Mat A);

/* Solve L X = B in place (forward substitution), L lower triangular. */
void trsm_lower(Mat L, Mat B);
/* Solve L^T X = B in place (back substitution). */
void trsm_lower_t(Mat L, Mat B);

/* Given L from chol_inplace, solve A X = B in place (two triangular solves). */
void chol_solve(Mat L, Mat B);

/* log det(A) = 2 * sum_i log L_ii */
f64  chol_logdet(Mat L);

/* A^{-1} from its Cholesky factor, written to Ainv (full symmetric). */
void chol_inverse(Mat L, Mat Ainv);

/* Convenience: Ainv = A^{-1} and *logdet = log|A| for SPD A. Uses scratch. */
int  spd_inverse_logdet(Mat A, Mat Ainv, f64 *logdet);

/* ---- symmetric eigen-decomposition -------------------------------------- */

/* Cyclic Jacobi: A = V diag(w) V^T, eigenvalues sorted DESCENDING.
 * A is destroyed. V is n x n, w has length n. */
void sym_eigen_jacobi(Mat A, Mat V, Vec w, f64 tol, i32 max_sweeps);

/* ---- structured matrices ----------------------------------------------- */

/* Solve T x = b for symmetric positive definite Toeplitz T with first column r
 * (Levinson–Durbin, O(n^2)). Optionally also returns log det T. */
void toeplitz_solve(Vec r, Vec b, Vec x, f64 *logdet);

/* Full inverse of SPD Toeplitz T (Trench's algorithm, O(n^2)). */
void toeplitz_inverse(Vec r, Mat Tinv, f64 *logdet);

/* Y = (I_T kron M) X  without forming the Kronecker product.
 * X is (m*T) x k stacked by time; each m-block is multiplied by M. */
void kron_identity_apply(Mat M, i32 T, Mat X, Mat Y);

/* Matrix exponential (Pade(13) scaling-and-squaring). Used by kalman.c. */
void mat_expm(Mat A, Mat out);

#endif /* GPFA_LINALG_H */
