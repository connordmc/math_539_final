#ifndef GPFA_METRICS_H
#define GPFA_METRICS_H

/*
 * metrics.h — how methods are compared.
 *
 * LEAVE-NEURON-OUT PREDICTION ERROR (Yu et al. 2009, "Methods: cross-validation")
 *   Fit the model on training trials. On each TEST trial, for each neuron j:
 *     1. Infer latents using all neurons EXCEPT j (drop row j of C, d, R).
 *     2. Predict y_j,t = c_j^T E[x_t | y_{-j}] + d_j.
 *   Error = sum over test trials, neurons and bins of (y_jt - yhat_jt)^2.
 *   Every method (smooth+PCA, smooth+FA, GPFA) can be scored the same way,
 *   which makes the comparison fair, and it gives a principled way to choose
 *   p and the smoothing width.
 */

#include "types.h"
#include "arena.h"
#include "dataset.h"
#include "gpfa.h"
#include "baselines.h"

typedef struct {
    f64 sse;       /* sum of squared errors                      */
    f64 r2;        /* 1 - sse / total sum of squares             */
    i64 n;         /* number of predicted entries                */
} PredError;

/* Leave-neuron-out for GPFA (orthonormalized prediction for dims 1..p_eval). */
PredError lno_error_gpfa(const GPFAParams *P, const Dataset *test, EStepMethod method);

/* Same for the two-stage baselines (test data smoothed with sigma first). */
PredError lno_error_fa (const FAModel *m,  const Dataset *test_smoothed, const Dataset *test_raw);
PredError lno_error_pca(const PCAModel *m, const Dataset *test_smoothed, const Dataset *test_raw);

/* Error between two latent estimates (e.g. causal filter vs full smoother). */
f64  latent_mse(Mat Xa, Mat Xb);

/* Principal angles between the column spaces of C1 and C2 (validating
 * against Elephant: C is only identifiable up to an invertible transform). */
void subspace_angles(Mat C1, Mat C2, Vec angles_out);

#endif /* GPFA_METRICS_H */
