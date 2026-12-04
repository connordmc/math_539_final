#ifndef GPFA_KALMAN_H
#define GPFA_KALMAN_H

/*
 * kalman.h — causal inference for GPFA via a state-space approximation of
 * the GP prior (Hartikainen & Särkkä 2010).
 *
 * IDEA
 *   A stationary GP with a RATIONAL spectral density is exactly the output of
 *   a linear SDE  ds/dt = F s + L w,  f = h^T s  (state dimension m).
 *   The SE kernel's spectrum S(w) = sf2 sqrt(2 pi) tau exp(-tau^2 w^2 / 2)
 *   is not rational, so approximate it:
 *     (a) Taylor-expand exp(tau^2 w^2 / 2) to order m in the DENOMINATOR,
 *         take the stable spectral factor -> F in companion form, or
 *     (b) substitute a Matérn-(m - 1/2) kernel with a matched lengthscale
 *         (exact state space; m = 2 gives Matérn-3/2, m = 3 gives Matérn-5/2).
 *   Discretize at the bin width (Delta = 1 bin):
 *     A = expm(F Delta),  Q = Pinf - A Pinf A^T,
 *     where Pinf solves F Pinf + Pinf F^T + L Qc L^T = 0 (Lyapunov).
 *
 * FULL GPFA STATE (p independent latents)
 *   s_t = [s_1,t; ...; s_p,t]  (p m),   A_full = blkdiag(A_i), Q_full = blkdiag(Q_i)
 *   x_t = H s_t + w_t,  H = blkdiag(h^T) (p x pm),  w_t ~ N(0, diag(sn2))
 *   y_t = C x_t + d + eps_t
 *       = (C H) s_t + d + (C w_t + eps_t)
 *   so the observation noise is R_eff = R + C diag(sn2) C^T. It is no longer
 *   diagonal, but it is fixed after training (precompute it once).
 *
 * COST: O(T (pm)^3) per trial, LINEAR in T, vs O((pT)^3) for the batch E-step.
 * The FILTER uses only y_1..y_t (causal: what a real-time BMI can do).
 * The RTS SMOOTHER uses all bins and approximates the full GPFA posterior.
 */

#include "types.h"
#include "arena.h"
#include "gpfa.h"

typedef enum {
    SSM_SE_TAYLOR = 0,   /* (a) Taylor/spectral-factor approximation of SE */
    SSM_MATERN           /* (b) Matérn-(m-1/2) substitute                 */
} SSMApprox;

/* Discrete-time LTI state-space model for the whole latent vector. */
typedef struct {
    i32 p, m, q;     /* latents, state order per latent, neurons         */
    Mat A;           /* pm x pm  transition                               */
    Mat Q;           /* pm x pm  process noise                            */
    Mat P0;          /* pm x pm  stationary prior covariance (Pinf)       */
    Mat Hobs;        /* q  x pm  observation = C H                        */
    Mat Hx;          /* p  x pm  latent read-out H (x_t = Hx s_t)         */
    Vec d;           /* q                                                 */
    Mat Reff;        /* q  x q   R + C diag(sn2) C^T                      */
} StateSpaceModel;

/* Build the (A, Q, Pinf, h) for ONE latent with SE timescale tau (bins). */
void ssm_single_latent(Arena *a, f64 tau, f64 sf2, i32 m, SSMApprox approx,
                       Mat *A, Mat *Q, Mat *Pinf, Vec *h);

/* Assemble the full model from trained GPFA params (params are frozen). */
StateSpaceModel ssm_from_gpfa(Arena *a, const GPFAParams *P, i32 m, SSMApprox approx);

/* Check the approximation: max |k_ssm(k) - k_SE(k)| over lags k = 0..T-1,
 * with k_ssm(k) = h^T A^k Pinf h. */
f64  ssm_kernel_error(const StateSpaceModel *ssm, const GPFAParams *P, i32 i, i32 T);

/* Causal Kalman filter: filtered latent means E[x_t | y_1..t] (p x T) and,
 * optionally, filtered covariances. Also returns log p(y) via the innovations. */
f64  kalman_filter(Arena *out, const StateSpaceModel *ssm, Mat Y,
                   Mat *xfilt, Mat *sfilt, Mat *Pfilt, Mat *Ppred);

/* RTS smoother on top of the filter: E[x_t | y_1..T] (p x T). */
void rts_smoother(Arena *out, const StateSpaceModel *ssm, Mat sfilt, Mat Pfilt,
                  Mat Ppred, Mat *xsmooth);

/* Fill a TrialPosterior using the smoother (for ESTEP_KALMAN). */
void kalman_smoother_posterior(Arena *out, const StateSpaceModel *ssm, Mat Y,
                               TrialPosterior *post);

/* Steady-state gain: iterate the Riccati recursion to convergence, then the
 * per-bin filter is just s_t = A s_{t-1} + Kss (y_t - d - Hobs A s_{t-1}).
 * This is the cheapest real-time decoder (O((pm)^2 + q pm) per bin). */
Mat  kalman_steady_state_gain(Arena *a, const StateSpaceModel *ssm, i32 max_iters, f64 tol);

#endif /* GPFA_KALMAN_H */
