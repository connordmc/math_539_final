#include "metrics.h"
#include "estep.h"
#include "linalg.h"

#include <math.h>

PredError lno_error_gpfa(const GPFAParams *P, const Dataset *test, EStepMethod method)
{
    PredError e = {0};
    // For j in 0..q-1:
    //   Step 1: Build P_minus_j: C without row j, d and R without entry j
    //           (scratch arena; q-1 rows).
    //   Step 2: Build test_minus_j: each trial's Y without row j (scratch views
    //           will not work for dropping a row in column-major, so copy).
    //   Step 3: posts = gpfa_infer(scratch, &P_minus_j, &test_minus_j, method).
    //   Step 4: For each trial, bin t: yhat = C[j,:] xmean[:,t] + d[j];
    //           e.sse += (Y[j,t] - yhat)^2.
    //   temp_end per neuron, so memory stays bounded.
    // Cost: q full E-steps. With shared Sigma that is q * (#distinct T)
    // inversions, which is fine.
    // SPEED TRICK (Yu et al. Appendix): use the shared-Sigma rank-one
    // structure to avoid recomputation, i.e. removing neuron j is a rank-one
    // downdate of C^T R^{-1} C. That is optional and a nice benchmark extra.
    // Yu et al. also orthonormalize and report the error using only the top
    // k orthonormalized dims for k = 1..p. Implement it as an option once the
    // basic version works.
    return e;
}

PredError lno_error_fa(const FAModel *m, const Dataset *test_smoothed, const Dataset *test_raw)
{
    PredError e = {0};
    // Same leave-neuron-out procedure with the FA posterior mean:
    //   x = (I + C_-j^T R_-j^{-1} C_-j)^{-1} C_-j^T R_-j^{-1} (y_-j - d_-j)
    // computed on the SMOOTHED test data (that is the two-stage pipeline).
    // DECISION TO MAKE AND DOCUMENT: compare yhat_j against the RAW (sqrt)
    // held-out counts (test_raw) or against the smoothed ones. Check which
    // convention Yu et al. 2009 use in their cross-validation section, then
    // use that same target for every method so the comparison is fair.
    return e;
}

PredError lno_error_pca(const PCAModel *m, const Dataset *test_smoothed, const Dataset *test_raw)
{
    PredError e = {0};
    // PCA has no noise model, so "inferring from the other neurons" uses
    // least squares: x = (W_-j^T W_-j)^{-1} W_-j^T (y_-j - mean_-j),
    // yhat_j = W[j,:] x + mean_j.
    return e;
}

f64 latent_mse(Mat Xa, Mat Xb)
{
    // mean over entries of (Xa - Xb)^2. For causal-vs-smoothed, also report
    // it per time bin, since the filter is worst early in the trial.
    return 0.0;
}

void subspace_angles(Mat C1, Mat C2, Vec angles_out)
{
    // Step 1: Orthonormal bases Q1 and Q2 of col(C1) and col(C2). Use the
    //         eigen trick from gpfa_orthonormalize, or Gram-Schmidt (modified
    //         GS for stability).
    // Step 2: M = Q1^T Q2 (p x p). The singular values of M are cos(theta_k).
    //         Get them as sqrt(eig(M^T M)).
    // Step 3: angles = acos(clamp(s, -1, 1)), in degrees.
    // Small angles mean your GPFA found the same latent subspace as Elephant.
}
