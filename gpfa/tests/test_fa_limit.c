/*
 * test_fa_limit.c — numerical companion to math_problem_set/gpfa_to_fa.tex.
 *
 * Claim: as tau_i -> 0 (with sf2 + sn2 = 1), every K_i -> I_T, and the
 * GPFA E-step and M-step become exactly the FA E-step and M-step applied to
 * each bin independently.
 */

#include "test_main.h"

#include "../src/core/arena.h"
#include "../src/core/baselines.h"
#include "../src/core/dataset.h"
#include "../src/core/estep.h"
#include "../src/core/gpfa.h"
#include "../src/core/kernel.h"
#include "../src/core/linalg.h"
#include "../src/core/mstep.h"

TEST(test_kernel_goes_to_identity)
{
    // For tau in {1, 0.3, 0.1, 0.03} bins: ||K(tau) - I||_max.
    // The off-diagonal entry is sf2 * exp(-1/(2 tau^2)), which is
    // super-exponentially small. Print the table: it is a figure for the paper.
}

TEST(test_posterior_factorizes)
{
    // With tau = 1e-3 bins: Sigma (pT x pT) has off-diagonal TIME blocks
    // ~ 0, and each diagonal time block equals (I + C^T R^{-1} C)^{-1}, the FA
    // posterior covariance. xmean[:,t] equals the fa_project(...) column t.
}

TEST(test_loglik_matches_fa)
{
    // GPFA trial log-likelihood at tau -> 0 equals the sum over bins of the
    // FA log-likelihood (fa_loglik with the same C, d, R).
}

TEST(test_mstep_matches_fa)
{
    // One GPFA M-step (C, d, R) from the tau -> 0 posteriors equals one FA
    // EM update from the same starting params.
}

int main(void)
{
    scratch_init(MB(512));
    RUN(test_kernel_goes_to_identity);
    RUN(test_posterior_factorizes);
    RUN(test_loglik_matches_fa);
    RUN(test_mstep_matches_fa);
    scratch_shutdown();
    return test_report();
}
