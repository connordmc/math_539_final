#ifndef GPFA_GPFA_H
#define GPFA_GPFA_H

/*
 * gpfa.h — Gaussian-process factor analysis (Yu et al., 2009).
 *
 * MODEL (one trial, T bins, q neurons, p latents)
 *   y_t | x_t ~ N(C x_t + d, R),        R = diag(r_1..r_q)
 *   x_{i,:}   ~ N(0, K_i),  i = 1..p,   independent across i
 *   K_i(t1,t2) = sf2_i * exp(-(t1-t2)^2 / (2 tau_i^2)) + sn2_i * delta(t1,t2)
 *
 *   Identifiability: C can absorb any scale of x, so the GP scale is fixed
 *   with sf2_i = 1 - sn2_i (prior variance of each latent = 1). sn2_i is a
 *   small fixed constant (1e-3) that keeps K_i well conditioned.
 *
 * LEARNED PARAMETERS
 *   C (q x p), d (q), R (q diagonal), tau (p).
 *
 * FITTING: EM
 *   E-step (estep.h): posterior over each trial's latents.
 *   M-step (mstep.h): closed form for C, d, R; gradient ascent for tau.
 *
 * TIME UNITS: tau is stored in units of BINS inside the math. Convert with
 * bin_ms only for reporting (tau_ms = tau_bins * bin_ms).
 */

#include "types.h"
#include "arena.h"
#include "dataset.h"

typedef struct GPFAParams {
    i32 q, p;
    Mat C;        /* q x p                     */
    Vec d;        /* q                         */
    Vec R;        /* q   (diagonal of R)       */
    Vec tau;      /* p   timescale, in bins    */
    Vec sn2;      /* p   GP noise variance     */
    /* sf2_i = 1 - sn2_i (derived, not stored) */
} GPFAParams;

typedef enum {
    ESTEP_NAIVE = 0,      /* dense (pT x pT) inverse                         */
    ESTEP_WOODBURY,       /* Woodbury in the smaller of pT / qT              */
    ESTEP_BLOCK,          /* exploit block structure of K-bar (per latent)   */
    ESTEP_TOEPLITZ,       /* Toeplitz K_i^{-1} via Levinson/Trench           */
    ESTEP_KALMAN,         /* state-space approx: RTS smoother (kalman.h)     */
    ESTEP_COUNT
} EStepMethod;

typedef struct {
    i32         p;               /* latent dimension                     */
    i32         max_iters;       /* EM iterations (Yu et al. use ~500)   */
    f64         tol;             /* stop when relative LL change < tol   */
    f64         tau_init_ms;     /* initial timescale (e.g. 100 ms)      */
    f64         sn2;             /* fixed GP noise variance (1e-3)       */
    f64         min_var_frac;    /* R floor = frac * Var(y_j) (0.01)     */
    i32         tau_grad_steps;  /* inner gradient steps per M-step      */
    f64         tau_lr;          /* step size on log tau (or line search)*/
    b32         learn_tau;       /* false => GPFA with fixed timescales  */
    b32         share_sigma;     /* cache Sigma per distinct T           */
    EStepMethod estep;
    i32         verbose;
} GPFAConfig;

/* Per-trial posterior returned by the E-step. */
typedef struct {
    i32 T;
    Mat xmean;      /* p x T     : E[x_t]  (column t)                       */
    Mat Vsm;        /* p x p x T : Cov[x_t] for each t, stored as p x (p*T) */
    Mat VsmGP;      /* T x T x p : Cov[x_{i,:}] per latent, T x (T*p)       */
                    /*   (needed for the tau gradient)                      */
    f64 loglik;     /* log p(ybar) for this trial                           */
} TrialPosterior;

typedef struct {
    GPFAParams      params;
    GPFAConfig      cfg;
    f64            *loglik_trace;  /* LL after each iteration (length n_iters) */
    i32             n_iters;
    TrialPosterior *post;          /* one per training trial (in perm)         */
    Vec             var_floor;     /* q : min_var_frac * Var(y_j), R floor     */
    Mat             Corth;         /* orthonormalized loading matrix           */
    Mat             orth_T;        /* p x p map: x_orth = orth_T * x           */
} GPFAModel;

GPFAConfig gpfa_default_config(i32 p);

/* Allocate params of size (q, p) in `a`. */
GPFAParams gpfa_params_push(Arena *a, i32 q, i32 p);
void       gpfa_params_copy(GPFAParams *dst, const GPFAParams *src);

/* sf2_i = 1 - sn2_i */
f64        gpfa_sf2(const GPFAParams *P, i32 i);

/* Initialise C, d, R from factor analysis on all bins; tau from cfg. */
void gpfa_init(Arena *perm, const Dataset *train, const GPFAConfig *cfg, GPFAParams *out);

/* Run EM. Uses `perm` for outputs and creates/clears its own `iter` arena. */
GPFAModel gpfa_fit(Arena *perm, const Dataset *train, const GPFAConfig *cfg);

/* Infer latents on new trials with fixed params (E-step only). */
TrialPosterior *gpfa_infer(Arena *out, const GPFAParams *P, const Dataset *ds,
                           EStepMethod method);

/* Total log-likelihood of a dataset under P (sum of per-trial log p(ybar)). */
f64  gpfa_loglik(const GPFAParams *P, const Dataset *ds, EStepMethod method);

/* Orthonormalize: C = U D V^T; x_orth = D V^T x. Columns ordered by variance. */
void gpfa_orthonormalize(Arena *perm, GPFAModel *m);

#endif /* GPFA_GPFA_H */
