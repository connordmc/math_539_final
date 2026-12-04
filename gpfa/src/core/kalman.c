#include "kalman.h"
#include "kernel.h"
#include "linalg.h"

#include <math.h>

void ssm_single_latent(Arena *a, f64 tau, f64 sf2, i32 m, SSMApprox approx,
                       Mat *A, Mat *Q, Mat *Pinf, Vec *h)
{
    // CONTINUOUS MODEL ds/dt = F s + L w, w white noise with spectral density Qc.
    //
    // (b) MATÉRN (start here: exact and simple). With nu = m - 1/2 and
    //     lambda = sqrt(2 nu) / ell, choose ell so the Matérn kernel matches the
    //     SE kernel's curvature at 0 or its half-width (state which one you use).
    //     m = 2 (Matérn-3/2):  F = [[0, 1], [-lambda^2, -2 lambda]], L = [0; 1],
    //                          Qc = 4 lambda^3 sf2
    //     m = 3 (Matérn-5/2):  F = [[0,1,0],[0,0,1],[-lambda^3, -3 lambda^2, -3 lambda]],
    //                          Qc = 16/3 lambda^5 sf2
    //     h = e_1 (we observe the first state component).
    //
    // (a) SE via TAYLOR (Hartikainen & Särkkä 2010, §3):
    //     S(w) = sf2 sqrt(2 pi) ell exp(-ell^2 w^2 / 2)
    //          ~ const / sum_{n=0}^{m} (ell^2 w^2 / 2)^n / n!      (series of 1/S)
    //     Step 1: Write the denominator as a polynomial in (i w): P(iw) P(-iw).
    //     Step 2: Find the roots of the degree-2m polynomial and keep the m roots
    //             with NEGATIVE real part (the stable spectral factor). You need
    //             a small polynomial root finder (companion-matrix eigenvalues,
    //             or Durand–Kerner, which is easy to write).
    //     Step 3: The stable polynomial's coefficients a_0..a_{m-1} give the
    //             companion F (last row = -a), with L = e_m.
    //     Step 4: Choose Qc so that k(0) = sf2 (rescale after computing Pinf).
    //     Larger m means a better approximation but a worse-conditioned model;
    //     m = 4..6 is typical. Plot kernel error vs m in the paper.
    //
    // DISCRETIZE (Delta = 1 bin) — same for both:
    //   Step A: Pinf solves the Lyapunov equation F Pinf + Pinf F^T + L Qc L^T = 0.
    //           For small m, solve it as a linear system with vec():
    //             (I kron F + F kron I) vec(Pinf) = -vec(L Qc L^T)
    //           (an m^2 x m^2 system; write a small LU with partial pivoting).
    //   Step B: A = mat_expm(F * Delta).
    //   Step C: Q = Pinf - A Pinf A^T   (exact for a stationary process).
    //   Symmetrize Pinf and Q.
}

StateSpaceModel ssm_from_gpfa(Arena *a, const GPFAParams *P, i32 m, SSMApprox approx)
{
    StateSpaceModel s = {0};
    // Step 1: For each latent i: ssm_single_latent(tau_i, sf2_i, ...) and place
    //         A_i, Q_i, Pinf_i in diagonal block i of A, Q, P0 (pm x pm).
    // Step 2: Hx = blkdiag(h_i^T) (p x pm); Hobs = C * Hx (q x pm).
    // Step 3: Reff = diag(R) + C diag(sn2) C^T. The GP "jitter" sn2 becomes
    //         observation noise because it is white in time.
    // Step 4: d = P->d.
    return s;
}

f64 ssm_kernel_error(const StateSpaceModel *ssm, const GPFAParams *P, i32 i, i32 T)
{
    // For lag k = 0..T-1:
    //   k_ssm(k) = h^T A_i^k Pinf_i h   (iterate v <- A_i v, starting from v = Pinf_i h)
    //   k_se(k)  = sf2 exp(-k^2 / (2 tau^2))
    //   err = max |k_ssm - k_se|
    // Report it in the paper's table, alongside the decoding accuracy.
    return 0.0;
}

f64 kalman_filter(Arena *out, const StateSpaceModel *ssm, Mat Y,
                  Mat *xfilt, Mat *sfilt, Mat *Pfilt, Mat *Ppred)
{
    // n = p*m. Allocate sfilt (n x T), Pfilt (n x n*T), Ppred (n x n*T),
    // xfilt (p x T) in `out`.
    // Initialise: s_pred = 0, P_pred = P0 (the stationary prior).
    // For t = 0..T-1:
    //   (predict; skipped at t = 0)
    //     s_pred = A s_{t-1};  P_pred = A P_{t-1} A^T + Q
    //   (update)
    //     v  = y_t - d - Hobs s_pred                    innovation (q)
    //     S  = Hobs P_pred Hobs^T + Reff                (q x q)   <- EXPENSIVE
    //     K  = P_pred Hobs^T S^{-1}                     (n x q)
    //     s_t = s_pred + K v
    //     P_t = (I - K Hobs) P_pred (I - K Hobs)^T + K Reff K^T   (Joseph form: stays PSD)
    //     loglik += -1/2 (q log 2pi + log|S| + v^T S^{-1} v)
    //   xfilt[:,t] = Hx s_t
    //
    // OPTIMIZATION (important since q ~ 150 >> n = p m ~ 30):
    //   Do NOT invert the q x q S. Use the information form:
    //     P_t^{-1} = P_pred^{-1} + Hobs^T Reff^{-1} Hobs        (n x n)
    //     s_t      = P_t (P_pred^{-1} s_pred + Hobs^T Reff^{-1} (y_t - d))
    //   Hobs^T Reff^{-1} Hobs and Hobs^T Reff^{-1} are CONSTANT: precompute them
    //   once. Each step then costs O(n^3 + q n) instead of O(q^3).
    //   (It is the same Woodbury idea as in the E-step and in FA.)
    //   Then the log-likelihood uses the determinant lemma.
    return 0.0;
}

void rts_smoother(Arena *out, const StateSpaceModel *ssm, Mat sfilt, Mat Pfilt,
                  Mat Ppred, Mat *xsmooth)
{
    // Rauch–Tung–Striebel, backwards:
    //   s^s_{T-1} = s_{T-1},  P^s_{T-1} = P_{T-1}
    //   for t = T-2..0:
    //     G     = P_t A^T (P_pred,t+1)^{-1}          (Cholesky solve, n x n)
    //     s^s_t = s_t + G (s^s_{t+1} - A s_t)
    //     P^s_t = P_t + G (P^s_{t+1} - P_pred,t+1) G^T
    //   xsmooth[:,t] = Hx s^s_t;  Cov(x_t) = Hx P^s_t Hx^T + diag(sn2).
    // VALIDATION: with large m this should match the batch GPFA posterior mean
    // (estep_trial) closely. That is the check that the state-space conversion
    // is right.
}

void kalman_smoother_posterior(Arena *out, const StateSpaceModel *ssm, Mat Y,
                               TrialPosterior *post)
{
    // Run kalman_filter + rts_smoother. Fill post->xmean, post->Vsm (per-t
    // p x p covariances) and post->loglik (from the filter's innovations).
    // VsmGP (cross-time covariances) is not directly available from RTS
    // without the lag-one smoother covariance. Leave it empty: the Kalman
    // E-step is used for INFERENCE with frozen params, not for learning tau.
}

Mat kalman_steady_state_gain(Arena *a, const StateSpaceModel *ssm, i32 max_iters, f64 tol)
{
    Mat K = {0};
    // Iterate predict/update covariance only (no data needed) from P = P0
    // until ||P_new - P||_F < tol, then return K = P_pred Hobs^T S^{-1}.
    // The decoder becomes a fixed linear filter, which is the cheapest
    // real-time option. In kalman_eval, compare its accuracy with the
    // time-varying filter (it differs only in the first few bins).
    return K;
}
