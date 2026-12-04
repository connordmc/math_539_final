#ifndef GPFA_KERNEL_H
#define GPFA_KERNEL_H

/*
 * kernel.h — squared-exponential (SE) GP covariance used as the prior on
 * each latent dimension.
 *
 *   K(t1,t2) = sf2 * exp( -(t1 - t2)^2 / (2 tau^2) ) + sn2 * delta(t1,t2)
 *
 * Times are integer bin indices 0..T-1, so K depends only on |t1 - t2|:
 * K is symmetric TOEPLITZ and fully described by its first column
 *   r[k] = sf2 * exp(-k^2 / (2 tau^2)) + sn2 * [k == 0],   k = 0..T-1.
 */

#include "types.h"
#include "arena.h"

/* First column r (length T) of the Toeplitz kernel matrix. */
void kernel_se_first_col(f64 tau, f64 sf2, f64 sn2, Vec r);

/* Dense T x T kernel matrix K. */
void kernel_se_build(f64 tau, f64 sf2, f64 sn2, Mat K);

/* dK/dtau (T x T). Entry: sf2 * exp(-k^2/(2 tau^2)) * k^2 / tau^3.  */
void kernel_se_dtau(f64 tau, f64 sf2, Mat dK);

/* dK/d(log tau) = tau * dK/dtau  (we optimize log tau so tau stays > 0). */
void kernel_se_dlogtau(f64 tau, f64 sf2, Mat dK);

/* K^{-1} and log|K| via Cholesky (dense) or Toeplitz (Trench). */
void kernel_se_inverse(f64 tau, f64 sf2, f64 sn2, b32 use_toeplitz,
                       Mat Kinv, f64 *logdet);

/* Gaussian smoothing kernel weights for the two-stage baseline:
 * w[k] proportional to exp(-k^2 / (2 sigma^2)), k = -half..half. */
Vec  kernel_gauss_smoother(Arena *a, f64 sigma_bins, i32 *half_width_out);

#endif /* GPFA_KERNEL_H */
