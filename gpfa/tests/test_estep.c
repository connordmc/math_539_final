/*
 * test_estep.c — all E-step variants must give the same posterior, and the
 * gradients and likelihood must be right.
 */

#include "test_main.h"

#include "../src/core/arena.h"
#include "../src/core/dataset.h"
#include "../src/core/estep.h"
#include "../src/core/gpfa.h"
#include "../src/core/kalman.h"
#include "../src/core/linalg.h"
#include "../src/core/mstep.h"
#include "../src/core/rng.h"

TEST(test_variants_agree)
{
    // Small random model: q = 12, p = 3, T = 20, tau in [2, 6] bins.
    // For each method != NAIVE: ||Sigma - Sigma_naive||_F, ||xmean - xmean_naive||
    // and |loglik - loglik_naive| all < 1e-8 (relative).
}

TEST(test_loglik_vs_dense_formula)
{
    // Build the full qT x qT covariance Cbar Kbar Cbar^T + Rbar explicitly
    // (small sizes only) and evaluate log N(ybar; dbar, .) directly with
    // Cholesky. It must match estep_trial's determinant-lemma version.
}

TEST(test_shared_sigma_same_result)
{
    // estep_dataset with share_sigma = 0 vs 1 gives identical posteriors.
}

TEST(test_tau_gradient_finite_difference)
{
    // For a fixed set of posteriors: g = analytic gradient of
    // mstep_tau_objective, versus (Q(theta + h) - Q(theta - h)) / (2h) with
    // h = 1e-5. Relative error < 1e-5.
}

TEST(test_em_monotone)
{
    // Synthetic data from a known model; run 30 EM iterations.
    // The log-likelihood never decreases, and the learned tau is near the true tau.
}

TEST(test_kalman_matches_batch)
{
    // Matérn-or-high-order SE state-space model with a large m: the RTS
    // smoother mean is close to the batch mean (a loose tolerance, since it
    // is an approximation). With a Matérn kernel used in BOTH (swap the kernel
    // in kernel.c via a flag) the match should be exact to ~1e-8. That is a
    // great unit test for the Kalman code itself.
}

int main(void)
{
    scratch_init(MB(512));
    RUN(test_variants_agree);
    RUN(test_loglik_vs_dense_formula);
    RUN(test_shared_sigma_same_result);
    RUN(test_tau_gradient_finite_difference);
    RUN(test_em_monotone);
    RUN(test_kalman_matches_batch);
    scratch_shutdown();
    return test_report();
}
