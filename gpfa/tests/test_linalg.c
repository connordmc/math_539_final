/*
 * test_linalg.c — correctness of every linalg kernel. Write these tests
 * BEFORE optimizing, then keep running them after each optimization.
 */

#include "test_main.h"

#include "../src/core/arena.h"
#include "../src/core/linalg.h"
#include "../src/core/rng.h"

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

TEST(test_gemm_small)
{
    // 2x3 * 3x2 against a hand-computed answer; all 4 transpose combos;
    // beta = 0 with NaN-filled C must NOT produce NaN.
}

TEST(test_gemm_random_vs_reference)
{
    // Random A, B for odd sizes (e.g. 37 x 53 x 29, which catches
    // block-edge bugs). Compare the optimized gemm with a plain triple loop
    // (and with cblas_dgemm under GPFA_USE_ACCELERATE). Tolerance ~1e-12 relative.
}

TEST(test_cholesky)
{
    // A = B B^T + n I (random SPD). L = chol(A); check ||L L^T - A||_F small;
    // chol_logdet vs the sum of log eigenvalues (from Jacobi);
    // a non-PD matrix returns non-zero.
}

TEST(test_solves_and_inverse)
{
    // chol_solve: ||A X - B|| small. chol_inverse: ||A Ainv - I|| small.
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
    RUN(test_cholesky);
    RUN(test_solves_and_inverse);
    RUN(test_jacobi_eigen);
    RUN(test_toeplitz);
    RUN(test_kron_identity_apply);
    scratch_shutdown();
    return test_report();
}
