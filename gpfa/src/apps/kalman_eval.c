/*
 * kalman_eval.c — accuracy cost of CAUSAL decoding with frozen GPFA params.
 *
 * Protocol:
 *   1. Load trained params (io_load_params) from train.c's output.
 *   2. Reference = batch GPFA posterior means on test trials (uses all bins).
 *   3. For state order m in {1..6} and approx in {MATERN, SE_TAYLOR}:
 *        ssm = ssm_from_gpfa(params, m, approx)
 *        kernel error      = ssm_kernel_error(...)          (approximation quality)
 *        smoother vs batch = latent_mse(RTS, batch)          (should -> 0 as m grows)
 *        filter vs batch   = latent_mse(filter, batch)       (the causal price)
 *        steady-state gain filter vs batch                   (cheapest decoder)
 *        time per bin for filter / steady-state              (real-time budget:
 *                                                             one 20 ms bin)
 *   4. Also: leave-neuron-out error using filtered latents vs smoothed latents.
 *
 * usage: ./build/kalman_eval data/mc_maze.bin results/run1/params.bin -out results/kalman.csv
 */

#include <stdio.h>

#include "../core/arena.h"
#include "../core/dataset.h"
#include "../core/gpfa.h"
#include "../core/io.h"
#include "../core/kalman.h"
#include "../core/metrics.h"
#include "../core/timer.h"

int main(int argc, char **argv)
{
    // Step 1: Parse args; scratch_init; perm; load and prepare the data with
    //         EXACTLY the same preprocessing and test split as train.c (same seed).
    // Step 2: io_load_params -> P (frozen).
    // Step 3: batch = gpfa_infer(&perm, &P, &test, ESTEP_BLOCK).
    // Step 4: Loop over (approx, m) as described above. For each test trial:
    //           kalman_filter(...) -> xfilt;  rts_smoother(...) -> xsmooth
    //           accumulate latent_mse(xfilt, batch.xmean), latent_mse(xsmooth, ...)
    //         Also store the per-bin error curve averaged over trials (the
    //         filter has the largest error at the start of each trial).
    //         io_append_csv(...).
    // Step 5: Timing: wrap the per-trial filter loop with timer_now(); report
    //         microseconds per bin.
    (void)argc; (void)argv;
    printf("kalman_eval: skeleton only\n");
    return 0;
}
