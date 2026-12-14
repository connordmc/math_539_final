/*
 * test_linalg.c — correctness of every linalg kernel. Write these tests
 * BEFORE optimizing, then keep running them after each optimization.
 */

#include "test_main.h"

#include "../src/core/arena.h"
#include "../src/core/linalg.h"
#include "../src/core/rng.h"

#include <math.h>
#include <string.h>

#ifdef GPFA_USE_ACCELERATE
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#endif

TEST(test_arena_basics)
{
    // - push returns 64-byte aligned pointers
    // - pop_to restores pos; temp_begin/temp_end nest correctly
    // - scratch_get(&a, 1) never returns `a` itself
}

/* Fill m column-major with 1, 2, 3, ... so every entry is distinct. */
static void fill_seq(Mat m)
{
    f64 v = 1.0;
    for (i32 j = 0; j < m.cols; j++)
        for (i32 i = 0; i < m.rows; i++) MAT(m, i, j) = v++;
}

TEST(test_helpers)
{
    ArenaTemp tmp = scratch_get(NULL, 0);
    Arena *a = tmp.arena;

    /* push: stride = rows, 64 B aligned, identity correct */
    Mat I3 = mat_push_identity(a, 3);
    CHECK(I3.stride == 3 && ((u64)I3.data & 63) == 0);
    CHECK(MAT(I3, 1, 1) == 1.0 && MAT(I3, 0, 1) == 0.0 && mat_trace(I3) == 3.0);

    /* strided view: 2x2 block at (1,1) of a 5x4 matrix, stride 5 > rows 2 */
    Mat big = mat_push(a, 5, 4);
    fill_seq(big);                                   /* big[i,j] = 1 + i + 5j */
    Mat v = mat_view(big, 1, 1, 2, 2);
    Mat vc = mat_push_copy(a, v);                    /* contiguous copy */
    CHECK(vc.stride == 2 && MAT(vc, 0, 0) == 7.0 && MAT(vc, 1, 1) == 13.0);
    mat_set_zero(v);                                 /* must not touch the gap rows */
    CHECK(MAT(big, 1, 1) == 0.0 && MAT(big, 2, 2) == 0.0);
    CHECK(MAT(big, 0, 1) == 6.0 && MAT(big, 3, 1) == 9.0 && MAT(big, 1, 3) == 17.0);

    /* scale, axpy */
    Mat A = mat_push(a, 2, 3), B = mat_push(a, 2, 3);
    fill_seq(A);                                     /* [1 3 5; 2 4 6] */
    mat_copy(B, A);
    mat_scale(B, 2.0);
    mat_axpy(B, -1.0, A);                            /* B = 2A - A = A */
    CHECK(mat_frobenius_diff(A, B) == 0.0);

    /* transpose: out of place 2x3 -> 3x2 */
    Mat At = mat_push(a, 3, 2);
    mat_transpose(At, A);
    CHECK(MAT(At, 2, 0) == 5.0 && MAT(At, 0, 1) == 2.0 && MAT(At, 2, 1) == 6.0);

    /* transpose: in place, square */
    Mat S = mat_push(a, 3, 3);
    fill_seq(S);
    Mat S0 = mat_push_copy(a, S);
    mat_transpose(S, S);
    int ok = 1;
    for (i32 j = 0; j < 3; j++)
        for (i32 i = 0; i < 3; i++) ok &= (MAT(S, i, j) == MAT(S0, j, i));
    CHECK(ok);

    /* diag_add, symmetrize, trace */
    mat_diag_add(S, 10.0);
    CHECK(mat_trace(S) == (1.0 + 5.0 + 9.0) + 30.0);
    mat_symmetrize(S);                               /* (S + S^T)/2 */
    CHECK(MAT(S, 0, 1) == MAT(S, 1, 0) && MAT(S, 0, 1) == 3.0);  /* (2+4)/2 */
    CHECK(MAT(S, 0, 0) == 11.0);                     /* diagonal unchanged */

    /* trace_prod: A (2x3), At (3x2). tr(A A^T) = sum of squares = 91 */
    CHECK(mat_trace_prod(A, At) == 91.0);
    CHECK(mat_trace_prod(At, A) == 91.0);            /* tr(AB) = tr(BA) */
    /* non-symmetric check: tr(A C) with C != A^T. C = [1 0; 0 1; 1 1]:
       A C = [1+5, 3+5; 2+6, 4+6] = [6 8; 8 10], trace 16 */
    Mat C = mat_push_zero(a, 3, 2);
    MAT(C, 0, 0) = 1; MAT(C, 1, 1) = 1; MAT(C, 2, 0) = 1; MAT(C, 2, 1) = 1;
    CHECK(mat_trace_prod(A, C) == 16.0);

    /* frobenius: ||A - 0||_F = sqrt(91) */
    Mat Z = mat_push_zero(a, 2, 3);
    CHECK_NEAR(mat_frobenius_diff(A, Z), sqrt(91.0), 1e-15);

    /* vec_dot: exact small case */
    Vec x = vec_push(a, 3), y = vec_push(a, 3);
    for (i32 i = 0; i < 3; i++) { x.data[i] = i + 1; y.data[i] = 4 - i; }
    CHECK(vec_dot(x, y) == 1 * 4 + 2 * 3 + 3 * 2);

    /* vec_dot: Kahan matters. 1 followed by 1e6 terms of 1e-16. Each 1e-16 is
       below half an ulp of 1 (1.1e-16), so a plain loop returns exactly 1.0
       and loses the 1e-10. Kahan keeps it. */
    enum { N = 1000001 };
    Vec u = vec_push(a, N), w = vec_push(a, N);
    u.data[0] = 1.0; w.data[0] = 1.0;
    for (i32 i = 1; i < N; i++) { u.data[i] = 1e-16; w.data[i] = 1.0; }
    f64 naive = 0.0;
    for (i32 i = 0; i < N; i++) naive += u.data[i] * w.data[i];
    CHECK(naive == 1.0);                             /* demonstrates the problem */
    CHECK_NEAR(vec_dot(u, w), 1.0 + 1e-10, 1e-15);

    temp_end(tmp);
}

/* Fill with N(0,1) draws. */
static void fill_normal(Mat m, Rng *r)
{
    for (i32 j = 0; j < m.cols; j++)
        for (i32 i = 0; i < m.rows; i++) MAT(m, i, j) = rng_normal(r);
}

/* A strided view: a rows x cols block inside a (rows+3) x (cols+2) parent,
 * offset by (1, 1), so stride != rows and gaps exist on every side. */
static Mat push_strided(Arena *a, i32 rows, i32 cols)
{
    Mat parent = mat_push_zero(a, rows + 3, cols + 2);
    return mat_view(parent, 1, 1, rows, cols);
}

/* max_ij |A - B| / (1 + max |B|): a scale-aware relative error. */
static f64 rel_err(Mat A, Mat B)
{
    f64 d = 0.0, s = 0.0;
    for (i32 j = 0; j < A.cols; j++)
        for (i32 i = 0; i < A.rows; i++) {
            d = MAX(d, fabs(MAT(A, i, j) - MAT(B, i, j)));
            s = MAX(s, fabs(MAT(B, i, j)));
        }
    return d / (1.0 + s);
}

TEST(test_gemm_small)
{
    ArenaTemp tmp = scratch_get(NULL, 0);
    Arena *a = tmp.arena;

    // A = [1 2 3; 4 5 6] (2x3),  B = [7 8; 9 10; 11 12] (3x2)
    // A B = [58 64; 139 154]   (by hand: 1*7+2*9+3*11 = 58, ...)
    Mat A = mat_push(a, 2, 3), B = mat_push(a, 3, 2);
    f64 av[] = {1, 4, 2, 5, 3, 6}, bv[] = {7, 9, 11, 8, 10, 12};  // column-major
    memcpy(A.data, av, sizeof av);
    memcpy(B.data, bv, sizeof bv);
    Mat At = mat_push(a, 3, 2), Bt = mat_push(a, 2, 3);
    mat_transpose(At, A);
    mat_transpose(Bt, B);
    const f64 want[] = {58, 139, 64, 154};

    // All 4 transpose cases must give the same A B. Pass the matrix whose
    // op() is A (resp. B): (A,N), (At,T), and so on.
    Mat As[2] = {A, At}, Bs[2] = {B, Bt};
    for (int ta = 0; ta < 2; ta++)
        for (int tb = 0; tb < 2; tb++) {
            Mat C = mat_push(a, 2, 2);
            for (int q = 0; q < 4; q++) C.data[q] = NAN;   // beta=0 must ignore this
            gemm(1.0, As[ta], (Trans)ta, Bs[tb], (Trans)tb, 0.0, C);
            for (int q = 0; q < 4; q++) CHECK_NEAR(C.data[q], want[q], 1e-15);
            // gemm_ref, same check
            for (int q = 0; q < 4; q++) C.data[q] = NAN;
            gemm_ref(1.0, As[ta], (Trans)ta, Bs[tb], (Trans)tb, 0.0, C);
            for (int q = 0; q < 4; q++) CHECK_NEAR(C.data[q], want[q], 1e-15);
        }

    // alpha / beta: C = 2 A B + 0.5 C0 with C0 = ones.
    Mat C = mat_push(a, 2, 2);
    for (int q = 0; q < 4; q++) C.data[q] = 1.0;
    gemm(2.0, A, NO_TRANS, B, NO_TRANS, 0.5, C);
    for (int q = 0; q < 4; q++) CHECK_NEAR(C.data[q], 2.0 * want[q] + 0.5, 1e-15);

    // alpha = 0: only the beta scaling happens.
    gemm(0.0, A, NO_TRANS, B, NO_TRANS, 2.0, C);
    for (int q = 0; q < 4; q++) CHECK_NEAR(C.data[q], 2.0 * (2.0 * want[q] + 0.5), 1e-15);

    // K = 0: op(A) is 2x0, op(B) is 0x2, so C = beta C.
    Mat A0 = mat_push(a, 2, 0), B0 = mat_push(a, 0, 2);
    for (int q = 0; q < 4; q++) C.data[q] = 3.0;
    gemm(1.0, A0, NO_TRANS, B0, NO_TRANS, 1.0, C);
    for (int q = 0; q < 4; q++) CHECK(C.data[q] == 3.0);

    temp_end(tmp);
}

TEST(test_gemm_random_vs_reference)
{
    // Odd sizes M x K x N = 37 x 53 x 29: no dimension is a multiple of
    // anything, which catches edge bugs once gemm is blocked (Phase 7).
    // Every operand is a strided view, so stride != rows is exercised.
    ArenaTemp tmp = scratch_get(NULL, 0);
    Arena *a = tmp.arena;
    Rng r = rng_seed(539);
    const i32 M = 37, K = 53, N = 29;

    for (int ta = 0; ta < 2; ta++)
        for (int tb = 0; tb < 2; tb++) {
            Mat A = push_strided(a, ta ? K : M, ta ? M : K);
            Mat B = push_strided(a, tb ? N : K, tb ? K : N);
            Mat C0 = push_strided(a, M, N);
            fill_normal(A, &r);
            fill_normal(B, &r);
            fill_normal(C0, &r);

            Mat C = push_strided(a, M, N), Cref = push_strided(a, M, N);
            mat_copy(C, C0);
            mat_copy(Cref, C0);
            gemm    (0.7, A, (Trans)ta, B, (Trans)tb, -1.3, C);
            gemm_ref(0.7, A, (Trans)ta, B, (Trans)tb, -1.3, Cref);
            CHECK(rel_err(C, Cref) < 1e-12);

#ifdef GPFA_USE_ACCELERATE
            // Third opinion: Apple's BLAS (verification only, never in model code).
            Mat Cb = push_strided(a, M, N);
            mat_copy(Cb, C0);
            cblas_dgemm(CblasColMajor, ta ? CblasTrans : CblasNoTrans,
                        tb ? CblasTrans : CblasNoTrans, M, N, K,
                        0.7, A.data, A.stride, B.data, B.stride, -1.3, Cb.data, Cb.stride);
            CHECK(rel_err(C, Cb) < 1e-12);
#endif
        }

    temp_end(tmp);
}

TEST(test_products)
{
    ArenaTemp tmp = scratch_get(NULL, 0);
    Arena *a = tmp.arena;
    Rng r = rng_seed(7);
    const i32 M = 23, N = 17;

    // ---- gemv vs gemm with a 1-column matrix (x as N x 1) ----------------
    Mat A = push_strided(a, M, N);
    fill_normal(A, &r);
    for (int ta = 0; ta < 2; ta++) {
        i32 nx = ta ? M : N, ny = ta ? N : M;
        Vec x = vec_push(a, nx), y = vec_push(a, ny);
        for (i32 i = 0; i < nx; i++) x.data[i] = rng_normal(&r);
        for (i32 i = 0; i < ny; i++) y.data[i] = rng_normal(&r);
        Mat X = {nx, 1, nx, x.data};
        Mat Yref = mat_push(a, ny, 1);
        memcpy(Yref.data, y.data, (size_t)ny * sizeof(f64));
        gemv(0.7, A, (Trans)ta, x, -1.3, y);
        gemm_ref(0.7, A, (Trans)ta, X, NO_TRANS, -1.3, Yref);
        Mat Y = {ny, 1, ny, y.data};
        CHECK(rel_err(Y, Yref) < 1e-12);

        // beta = 0 with NaN in y
        for (i32 i = 0; i < ny; i++) y.data[i] = NAN;
        gemv(1.0, A, (Trans)ta, x, 0.0, y);
        CHECK(!isnan(y.data[0]) && !isnan(y.data[ny - 1]));
    }

    // ---- syrk_t vs gemm(TRANS, NO_TRANS) ---------------------------------
    // beta != 0 needs a symmetric C on entry (only its lower half is read).
    Mat S0 = mat_push(a, N, N);
    fill_normal(S0, &r);
    mat_symmetrize(S0);
    Mat S = push_strided(a, N, N), Sref = mat_push(a, N, N);
    mat_copy(S, S0);
    mat_copy(Sref, S0);
    syrk_t(0.7, A, -1.3, S);
    gemm_ref(0.7, A, TRANS, A, NO_TRANS, -1.3, Sref);
    CHECK(rel_err(S, Sref) < 1e-12);           // both triangles, incl. mirror
    int sym = 1;
    for (i32 j = 0; j < N; j++)
        for (i32 i = 0; i < N; i++) sym &= MAT(S, i, j) == MAT(S, j, i);
    CHECK(sym);                                  // exactly symmetric
    // beta = 0 with NaN in C
    for (i32 j = 0; j < N; j++)
        for (i32 i = 0; i < N; i++) MAT(S, i, j) = NAN;
    syrk_t(1.0, A, 0.0, S);
    gemm_ref(1.0, A, TRANS, A, NO_TRANS, 0.0, Sref);
    CHECK(rel_err(S, Sref) < 1e-12);

    // ---- scale_rows / scale_cols vs gemm with an explicit diag ----------
    Vec dr = vec_push(a, M), dc = vec_push(a, N);
    for (i32 i = 0; i < M; i++) dr.data[i] = rng_normal(&r);
    for (i32 j = 0; j < N; j++) dc.data[j] = rng_normal(&r);
    Mat Dr = mat_push_zero(a, M, M), Dc = mat_push_zero(a, N, N);
    for (i32 i = 0; i < M; i++) MAT(Dr, i, i) = dr.data[i];
    for (i32 j = 0; j < N; j++) MAT(Dc, j, j) = dc.data[j];

    Mat Bm = push_strided(a, M, N), Bref = mat_push(a, M, N);
    mat_scale_rows(Bm, dr, A);
    gemm_ref(1.0, Dr, NO_TRANS, A, NO_TRANS, 0.0, Bref);
    CHECK(rel_err(Bm, Bref) < 1e-15);
    mat_scale_cols(Bm, A, dc);
    gemm_ref(1.0, A, NO_TRANS, Dc, NO_TRANS, 0.0, Bref);
    CHECK(rel_err(Bm, Bref) < 1e-15);

    // in place: B == A
    Mat Ain = push_strided(a, M, N);
    mat_copy(Ain, A);
    mat_scale_rows(Ain, dr, Ain);
    mat_scale_cols(Ain, Ain, dc);
    Mat tmpm = mat_push(a, M, N);
    gemm_ref(1.0, Dr, NO_TRANS, A, NO_TRANS, 0.0, tmpm);
    gemm_ref(1.0, tmpm, NO_TRANS, Dc, NO_TRANS, 0.0, Bref);
    CHECK(rel_err(Ain, Bref) < 1e-15);

    temp_end(tmp);
}

/* Random SPD: A = G G^T + n I with G ~ N(0,1) n x n. The + nI keeps the
 * smallest eigenvalue >= n, so cond(A) is modest (about 5 for large n). */
static void fill_spd(Mat A, Arena *a, Rng *r)
{
    i32 n = A.rows;
    Mat G = mat_push(a, n, n);
    fill_normal(G, r);
    gemm(1.0, G, NO_TRANS, G, TRANS, 0.0, A);
    mat_diag_add(A, (f64)n);
}

TEST(test_cholesky)
{
    ArenaTemp tmp = scratch_get(NULL, 0);
    Arena *a = tmp.arena;

    // ---- hand-worked 3x3 (Golub & Van Loan style example) ---------------
    // A = [4 12 -16; 12 37 -43; -16 -43 98] = L L^T, L = [2 0 0; 6 1 0; -8 5 3]
    // det A = (2*1*3)^2 = 36.
    Mat A3 = mat_push(a, 3, 3);
    f64 a3[] = {4, 12, -16, 12, 37, -43, -16, -43, 98};
    memcpy(A3.data, a3, sizeof a3);
    CHECK(chol_inplace(A3) == 0);
    f64 l3[] = {2, 6, -8, 0, 1, 5, 0, 0, 3};   // column-major, upper = 0
    for (int q = 0; q < 9; q++) CHECK_NEAR(A3.data[q], l3[q], 1e-15);
    CHECK_NEAR(chol_logdet(A3), log(36.0), 1e-14);

    // ---- random SPD, strided, odd n -------------------------------------
    Rng r = rng_seed(1031);
    const i32 n = 37;
    Mat A0 = mat_push(a, n, n);
    fill_spd(A0, a, &r);
    Mat L = push_strided(a, n, n);
    mat_copy(L, A0);
    CHECK(chol_inplace(L) == 0);

    int upper_zero = 1;
    for (i32 j = 0; j < n; j++)
        for (i32 i = 0; i < j; i++) upper_zero &= MAT(L, i, j) == 0.0;
    CHECK(upper_zero);

    Mat LLt = mat_push(a, n, n);
    gemm(1.0, L, NO_TRANS, L, TRANS, 0.0, LLt);
    CHECK(rel_err(LLt, A0) < 1e-14);

    // log|alpha A| = n log alpha + log|A|  (alpha = 1e3: det(alpha A) alone
    // would be ~ 1e111 * det A, the reason we sum logs)
    f64 ld = chol_logdet(L);
    Mat L2 = mat_push_copy(a, A0);
    mat_scale(L2, 1e3);
    CHECK(chol_inplace(L2) == 0);
    CHECK_NEAR(chol_logdet(L2), ld + n * log(1e3), 1e-13);

    // log|c I| = n log c
    Mat cI = mat_push_identity(a, n);
    mat_scale(cI, 2.5);
    CHECK(chol_inplace(cI) == 0);
    CHECK_NEAR(chol_logdet(cI), n * log(2.5), 1e-14);

#ifdef GPFA_USE_ACCELERATE
    // LAPACK dpotrf on the same matrix: compare the lower triangles.
    Mat Lp = mat_push_copy(a, A0);
    __LAPACK_int nn = n, lda = Lp.stride, info = -1;
    dpotrf_("L", &nn, Lp.data, &lda, &info);
    CHECK(info == 0);
    f64 dmax = 0.0;
    for (i32 j = 0; j < n; j++)
        for (i32 i = j; i < n; i++) dmax = MAX(dmax, fabs(MAT(Lp, i, j) - MAT(L, i, j)));
    CHECK(dmax < 1e-12 * sqrt((f64)n));
#endif

    // ---- failure index --------------------------------------------------
    // Positive diagonal and symmetric, but indefinite. Leading 2x2 [1 2; 2 5]
    // is PD (det 1); at j = 2: s = 1 - 0^2 - 3^2 = -8, so it returns 3.
    Mat F = mat_push(a, 4, 4);
    f64 fv[] = {1, 2, 0, 0,  2, 5, 3, 0,  0, 3, 1, 0,  0, 0, 0, 1};
    memcpy(F.data, fv, sizeof fv);
    CHECK(chol_inplace(F) == 3);

    // NaN input fails at the first pivot.
    Mat N1 = mat_push_identity(a, 3);
    MAT(N1, 0, 0) = NAN;
    CHECK(chol_inplace(N1) == 1);

    // n = 0: succeeds, log|A| = 0 (empty product = 1).
    Mat E = mat_push(a, 0, 0);
    CHECK(chol_inplace(E) == 0);
    CHECK(chol_logdet(E) == 0.0);

    temp_end(tmp);
}

TEST(test_solves_and_inverse)
{
    ArenaTemp tmp = scratch_get(NULL, 0);
    Arena *a = tmp.arena;
    Rng r = rng_seed(2718);
    const i32 n = 37, m = 5;

    Mat A = mat_push(a, n, n);
    fill_spd(A, a, &r);
    Mat L = push_strided(a, n, n);
    mat_copy(L, A);
    CHECK(chol_inplace(L) == 0);

    Mat B = mat_push(a, n, m), X = push_strided(a, n, m), R = mat_push(a, n, m);
    fill_normal(B, &r);

    // L X = B
    mat_copy(X, B);
    trsm_lower(L, X);
    gemm(1.0, L, NO_TRANS, X, NO_TRANS, 0.0, R);
    CHECK(rel_err(R, B) < 1e-14);

    // L^T X = B
    mat_copy(X, B);
    trsm_lower_t(L, X);
    gemm(1.0, L, TRANS, X, NO_TRANS, 0.0, R);
    CHECK(rel_err(R, B) < 1e-14);

    // A X = B
    mat_copy(X, B);
    chol_solve(L, X);
    gemm(1.0, A, NO_TRANS, X, NO_TRANS, 0.0, R);
    CHECK(rel_err(R, B) < 1e-13);

    // A Ainv = I, Ainv exactly symmetric. Fill with NaN first: every entry
    // must be written.
    Mat Ainv = push_strided(a, n, n), Id = mat_push_identity(a, n), P = mat_push(a, n, n);
    for (i32 j = 0; j < n; j++)
        for (i32 i = 0; i < n; i++) MAT(Ainv, i, j) = NAN;
    chol_inverse(L, Ainv);
    gemm(1.0, A, NO_TRANS, Ainv, NO_TRANS, 0.0, P);
    CHECK(rel_err(P, Id) < 1e-13);
    int sym = 1;
    for (i32 j = 0; j < n; j++)
        for (i32 i = 0; i < n; i++) sym &= MAT(Ainv, i, j) == MAT(Ainv, j, i);
    CHECK(sym);

    // inverse agrees with solving against I (two different algorithms)
    Mat Xi = mat_push_identity(a, n);
    chol_solve(L, Xi);
    CHECK(rel_err(Ainv, Xi) < 1e-13);

#ifdef GPFA_USE_ACCELERATE
    Mat Ap = mat_push_copy(a, A);
    __LAPACK_int nn = n, lda = Ap.stride, info = -1;
    dpotrf_("L", &nn, Ap.data, &lda, &info);
    CHECK(info == 0);
    dpotri_("L", &nn, Ap.data, &lda, &info);
    CHECK(info == 0);
    for (i32 j = 1; j < n; j++)                       // dpotri fills lower only
        for (i32 i = 0; i < j; i++) MAT(Ap, i, j) = MAT(Ap, j, i);
    CHECK(rel_err(Ainv, Ap) < 1e-13);
#endif

    // spd_inverse_logdet: same answer, A untouched; then in place (Ainv = A)
    Mat A_keep = mat_push_copy(a, A), Ainv2 = mat_push(a, n, n);
    f64 ld = 0.0;
    CHECK(spd_inverse_logdet(A, Ainv2, &ld) == 0);
    CHECK(rel_err(Ainv2, Ainv) < 1e-15);
    CHECK_NEAR(ld, chol_logdet(L), 1e-15);
    CHECK(rel_err(A, A_keep) == 0.0);
    CHECK(spd_inverse_logdet(A, A, NULL) == 0);          // in place, no logdet
    CHECK(rel_err(A, Ainv) < 1e-15);

    // failure: info passed through, logdet = NaN
    Mat F = mat_push(a, 4, 4), Fi = mat_push(a, 4, 4);
    f64 fv[] = {1, 2, 0, 0,  2, 5, 3, 0,  0, 3, 1, 0,  0, 0, 0, 1};
    memcpy(F.data, fv, sizeof fv);
    ld = 0.0;
    CHECK(spd_inverse_logdet(F, Fi, &ld) == 3);
    CHECK(isnan(ld));

    temp_end(tmp);
}

TEST(test_jacobi_eigen)
{
    // A V = V diag(w); V^T V = I; eigenvalues descending; a diagonal input
    // gives back its sorted diagonal.
}

TEST(test_toeplitz)
{
    // SE kernel first column for tau in {0.5, 2, 10} bins, T = 50:
    // toeplitz_solve vs chol_solve; toeplitz_inverse vs chol_inverse;
    // the log-dets agree. Note how the error grows with tau (conditioning).
}

TEST(test_kron_identity_apply)
{
    // Compare with an explicitly formed I_T kron M for small T, m.
}

int main(void)
{
    scratch_init(MB(256));
    RUN(test_arena_basics);
    RUN(test_helpers);
    RUN(test_gemm_small);
    RUN(test_gemm_random_vs_reference);
    RUN(test_products);
    RUN(test_cholesky);
    RUN(test_solves_and_inverse);
    RUN(test_jacobi_eigen);
    RUN(test_toeplitz);
    RUN(test_kron_identity_apply);
    scratch_shutdown();
    return test_report();
}
