#include "kernel.h"
#include "linalg.h"

#include <math.h>

void kernel_se_first_col(f64 tau, f64 sf2, f64 sn2, Vec r)
{
    // for k in 0..T-1: r[k] = sf2 * exp(-0.5 * (k / tau)^2);  then r[0] += sn2.
    // Note: for small tau, exp underflows to exactly 0 for k >= ~40 tau.
    // That is fine, and it is precisely the tau -> 0 limit studied in the
    // problem set (K -> (sf2 + sn2) I = I).
}

void kernel_se_build(f64 tau, f64 sf2, f64 sn2, Mat K)
{
    // Step 1: Build the first column r with kernel_se_first_col (scratch).
    // Step 2: K[i,j] = r[|i - j|]  (fill it Toeplitz-style; never call exp()
    //         T^2 times).
}

void kernel_se_dtau(f64 tau, f64 sf2, Mat dK)
{
    // dK[i,j] = sf2 * exp(-k^2/(2 tau^2)) * (k^2 / tau^3),  k = |i - j|.
    // (sn2 * delta does not depend on tau, so it drops out.)
    // Also Toeplitz: compute T values, then fill.
}

void kernel_se_dlogtau(f64 tau, f64 sf2, Mat dK)
{
    // Chain rule: dK/d(log tau) = tau * dK/dtau
    //   = sf2 * exp(-k^2/(2 tau^2)) * (k^2 / tau^2).
    // Optimizing log tau keeps tau > 0 without constraints, and the gradient
    // is better scaled when tau spans 1..100 bins.
}

void kernel_se_inverse(f64 tau, f64 sf2, f64 sn2, b32 use_toeplitz,
                       Mat Kinv, f64 *logdet)
{
    // if use_toeplitz:
    //     r = first column; toeplitz_inverse(r, Kinv, logdet).   O(T^2)
    // else:
    //     K = kernel_se_build (scratch); spd_inverse_logdet(K, Kinv, logdet).  O(T^3)
    // Both paths must agree to ~1e-8 (tests/test_estep.c checks this).
}

Vec kernel_gauss_smoother(Arena *a, f64 sigma_bins, i32 *half_width_out)
{
    Vec w = {0};
    // Step 1: half = ceil(3 * sigma_bins)  (truncate at 3 sigma).
    // Step 2: w = vec_push(a, 2*half + 1); w[k + half] = exp(-k^2 / (2 sigma^2)).
    // Step 3: Normalise to sum 1. (In smooth.c, renormalise again near trial
    //         edges, where part of the kernel falls outside the trial.)
    // Step 4: *half_width_out = half; return w.
    return w;
}
