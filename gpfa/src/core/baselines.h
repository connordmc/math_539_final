#ifndef GPFA_BASELINES_H
#define GPFA_BASELINES_H

/*
 * baselines.h — the two-stage methods GPFA is compared against
 * (Yu et al. 2009, Fig. 3; Cunningham & Yu 2014):
 *
 *   1. Smooth each neuron's spike train with a Gaussian kernel (width sigma).
 *   2. Reduce dimension with PCA or FA (applied to the smoothed bins,
 *      treating bins as i.i.d.).
 *
 * sigma is chosen by cross-validation (compare_baselines.c).
 * FA is also used to initialise GPFA (gpfa_init).
 */

#include "types.h"
#include "arena.h"
#include "dataset.h"

/* ---- smoothing --------------------------------------------------------- */

/* Return a smoothed copy of ds (new matrices in `out`), Gaussian sigma in bins. */
void smooth_dataset(Arena *out, const Dataset *ds, f64 sigma_bins, Dataset *smoothed);

/* Concatenate all bins of all trials into one q x N matrix (column = bin). */
Mat  stack_bins(Arena *out, const Dataset *ds);

/* ---- PCA --------------------------------------------------------------- */

typedef struct {
    i32 q, p;
    Vec mean;       /* q          */
    Mat W;          /* q x p      top-p eigenvectors of the sample covariance */
    Vec eigvals;    /* q          all eigenvalues, descending                 */
} PCAModel;

PCAModel pca_fit(Arena *out, Mat Yall, i32 p);
/* Latents: x = W^T (y - mean)   (p x T per trial) */
Mat      pca_project(Arena *out, const PCAModel *m, Mat Y);

/* ---- FA ---------------------------------------------------------------- */

typedef struct {
    i32 q, p;
    Mat C;          /* q x p */
    Vec d;          /* q     */
    Vec R;          /* q     (diagonal) */
    f64 loglik;
    i32 n_iters;
} FAModel;

/* EM for factor analysis on columns of Yall (bins i.i.d.). */
FAModel fa_fit(Arena *out, Mat Yall, i32 p, i32 max_iters, f64 tol, f64 min_var_frac);

/* Posterior mean E[x|y] = (I + C^T R^{-1} C)^{-1} C^T R^{-1} (y - d)  for each column. */
Mat     fa_project(Arena *out, const FAModel *m, Mat Y);

/* Log-likelihood of columns of Y under y ~ N(d, C C^T + R). */
f64     fa_loglik(const FAModel *m, Mat Y);

#endif /* GPFA_BASELINES_H */
