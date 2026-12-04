#ifndef GPFA_MSTEP_H
#define GPFA_MSTEP_H

/*
 * mstep.h — maximize the expected complete-data log-likelihood
 *   Q(theta) = E_{x|y, theta_old}[ log p(y, x | theta) ]
 * over theta = (C, d, R, tau).
 *
 * Q splits into an OBSERVATION part (C, d, R; closed form, linear regression
 * of y on E[x]) and a PRIOR part (tau; one term per latent, gradient ascent).
 */

#include "types.h"
#include "arena.h"
#include "gpfa.h"

/* Sufficient statistics accumulated over all trials and bins (N = total bins). */
typedef struct {
    i64 N;
    Mat Syx;   /* q x (p+1) : sum_t y_t E[xt~]^T,  xt~ = [x_t; 1]   */
    Mat Sxx;   /* (p+1) x (p+1) : sum_t E[xt~ xt~^T]              */
    Vec Syy;   /* q : sum_t y_t .* y_t   (diagonal of sum y y^T)    */
} MStepStats;

MStepStats mstep_stats_push(Arena *iter, i32 q, i32 p);
void       mstep_stats_accumulate(MStepStats *s, Mat Y, const TrialPosterior *post);

/* Closed-form C, d, R update (writes into P). */
void mstep_update_CdR(const MStepStats *s, Vec var_floor, GPFAParams *P);

/* Gradient-ascent update of tau_i on log scale (writes P->tau). */
void mstep_update_tau(const Dataset *ds, const TrialPosterior *posts,
                      const GPFAConfig *cfg, GPFAParams *P);

/* Q_i(log tau) and its gradient for one latent (exposed for gradient checks). */
f64  mstep_tau_objective(const Dataset *ds, const TrialPosterior *posts, i32 i,
                         f64 log_tau, f64 sf2, f64 sn2, f64 *grad);

#endif /* GPFA_MSTEP_H */
