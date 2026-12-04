#ifndef GPFA_ESTEP_H
#define GPFA_ESTEP_H

/*
 * estep.h — posterior over latents for one trial, several algorithms.
 *
 * STACKED NOTATION (one trial of length T)
 *   xbar = [x_1; ...; x_T]       (pT)       time-major stacking
 *   ybar = [y_1; ...; y_T]       (qT)
 *   Cbar = I_T kron C            (qT x pT)  block diagonal
 *   Rbar = I_T kron R            (qT x qT)  diagonal
 *   dbar = 1_T kron d            (qT)
 *   Kbar                         (pT x pT)  Cov(xbar); entry
 *        Kbar[(t1,i),(t2,j)] = delta_ij K_i(t1,t2)
 *        (block diagonal only if you reorder to LATENT-major stacking;
 *         in time-major order it is a "block-Toeplitz with diagonal blocks")
 *
 * POSTERIOR (Gaussian conditioning)
 *   Sigma = (Kbar^{-1} + Cbar^T Rbar^{-1} Cbar)^{-1}
 *         = Kbar - Kbar Cbar^T (Rbar + Cbar Kbar Cbar^T)^{-1} Cbar Kbar   (Woodbury)
 *   mu    = Sigma Cbar^T Rbar^{-1} (ybar - dbar)
 *
 * MARGINAL LIKELIHOOD
 *   ybar ~ N(dbar, Cbar Kbar Cbar^T + Rbar)
 *   log p(ybar) = -qT/2 log 2pi - 1/2 log|Cbar Kbar Cbar^T + Rbar|
 *                 - 1/2 (ybar - dbar)^T (Cbar Kbar Cbar^T + Rbar)^{-1} (ybar - dbar)
 *   Evaluate it cheaply with the determinant lemma and Woodbury:
 *     log|Cbar Kbar Cbar^T + Rbar| = log|Rbar| + log|Kbar| - log|Sigma|
 *     (.)^{-1} = Rbar^{-1} - Rbar^{-1} Cbar Sigma Cbar^T Rbar^{-1}
 *
 * The Sigma-dependent part (everything except mu and the quadratic term)
 * depends only on (T, params), so it can be shared across trials. That is
 * the SigmaCache below.
 */

#include "types.h"
#include "arena.h"
#include "gpfa.h"

/* Precomputed, y-independent quantities for one trial length T. */
typedef struct {
    i32 T;
    Mat Sigma;        /* pT x pT posterior covariance (time-major)  */
    f64 logdet_K;     /* log|Kbar|                                  */
    f64 logdet_Sigma; /* log|Sigma|                                 */
} SigmaEntry;

typedef struct {
    i32         n;
    SigmaEntry *entries;  /* lives in the `iter` arena; reset after every M-step */
} SigmaCache;

/* Quantities shared by every trial in one E-step (computed once per iteration). */
typedef struct {
    Mat CtRinv;      /* p x q : C^T R^{-1}           */
    Mat CtRinvC;     /* p x p : C^T R^{-1} C         */
    f64 logdet_R;    /* sum_j log R_jj               */
} EStepShared;

EStepShared estep_shared_push(Arena *iter, const GPFAParams *P);

/* Get or build the SigmaEntry for length T. */
const SigmaEntry *sigma_cache_get(Arena *iter, SigmaCache *cache, const GPFAParams *P,
                                  const EStepShared *sh, i32 T, EStepMethod method);

/* Posterior for one trial. `out` receives xmean/Vsm/VsmGP/loglik. */
void estep_trial(Arena *out, const GPFAParams *P, const EStepShared *sh,
                 const SigmaEntry *sig, Mat Y, TrialPosterior *post);

/* Individual algorithms for building Sigma (exposed for the benchmark). */
void estep_sigma_naive(Arena *iter, const GPFAParams *P, const EStepShared *sh, i32 T, SigmaEntry *e);
void estep_sigma_woodbury(Arena *iter, const GPFAParams *P, const EStepShared *sh, i32 T, SigmaEntry *e);
void estep_sigma_block(Arena *iter, const GPFAParams *P, const EStepShared *sh, i32 T, SigmaEntry *e);
void estep_sigma_toeplitz(Arena *iter, const GPFAParams *P, const EStepShared *sh, i32 T, SigmaEntry *e);

/* Full E-step over a dataset: returns the total log-likelihood. */
f64  estep_dataset(Arena *out, Arena *iter, const GPFAParams *P, const Dataset *ds,
                   EStepMethod method, b32 share_sigma, TrialPosterior *posts);

#endif /* GPFA_ESTEP_H */
