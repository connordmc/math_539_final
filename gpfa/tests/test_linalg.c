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
