/*
 * bench_estep.c — computational benchmark of the E-step variants.
 *
 * Measures (on synthetic params, so p, q, T can be swept freely):
 *   method in {NAIVE, WOODBURY, BLOCK, TOEPLITZ, KALMAN}
 *   x share_sigma in {0, 1}
 *   x p in {2, 5, 10, 20}, T in {25, 50, 100, 200, 400}, q fixed (e.g. 150)
 *   x n_trials (e.g. 100, all the same T, so sharing matters)
 * Output CSV: method,p,q,T,n_trials,share,mean_ms,min_ms,max_abs_diff_vs_naive
 *
 * usage: ./build/bench_estep -out results/bench.csv [-reps 5]
 */

#include <stdio.h>

#include "../core/arena.h"
#include "../core/dataset.h"
#include "../core/estep.h"
#include "../core/gpfa.h"
#include "../core/io.h"
#include "../core/kalman.h"
#include "../core/linalg.h"
#include "../core/rng.h"
#include "../core/timer.h"

int main(int argc, char **argv)
{
    // Step 1: scratch_init; perm arena; Rng.
    //
    // Step 2: for each (p, T):
    //   (a) Random but well-conditioned params:
    //         C ~ N(0, 1/p), d ~ N(0,1), R ~ U(0.5, 1.5),
    //         tau ~ U(2, 10) bins, sn2 = 1e-3.
    //   (b) Synthetic data: dataset_sample_gpfa(&perm, &P, n_trials, T, ...),
    //       so the inputs are realistic and the posterior is meaningful.
    //   (c) Reference: posts_ref = NAIVE posterior (when pT <= ~3000; skip the
    //       reference beyond that and mark it in the CSV).
    //   (d) for method, share:
    //         warm-up run; then reps timed runs of estep_dataset(...) into a
    //         temp arena (temp_begin/temp_end around each run, so memory does
    //         not grow).
    //         max_abs_diff = max over trials of |xmean - xmean_ref|.
    //         KALMAN is approximate, so report its diff separately (as an
    //         accuracy-vs-m curve), not as a correctness check.
    //         io_append_csv(...)
    //
    // Step 3: Also time the sub-kernels in isolation (these are the plots that
    //         show WHERE the time goes):
    //           - chol_inplace / chol_inverse on n x n SPD, n in {64..4096}:
    //             GFLOP/s of your code vs Accelerate (ACCEL=1 build)
    //           - gemm n x n x n: naive vs blocked vs micro-kernel vs Accelerate
    //           - K^{-1}: dense Cholesky vs Trench (Toeplitz) vs T
    //
    // EXPECTED SHAPE OF RESULTS (to discuss in the paper):
    //   naive/block ~ T^3 p^3; toeplitz is a constant-factor gain at best;
    //   share_sigma divides the Sigma cost by n_trials; kalman ~ T (linear).
    (void)argc; (void)argv;
    printf("bench_estep: skeleton only\n");
    return 0;
}
