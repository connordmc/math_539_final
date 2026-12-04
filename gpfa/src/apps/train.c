/*
 * train.c — fit GPFA to a preprocessed dataset and save params + latents.
 *
 * usage: ./build/train data/mc_maze.bin [-p 8] [-iters 500] [-estep block]
 *                      [-no-share] [-fixed-tau 100] [-out results/run1]
 */

#include <stdio.h>
#include <string.h>

#include "../core/arena.h"
#include "../core/dataset.h"
#include "../core/gpfa.h"
#include "../core/io.h"
#include "../core/timer.h"

int main(int argc, char **argv)
{
    // Step 1: Parse arguments (a simple loop over argv with strcmp is enough).
    //         Start from cfg = gpfa_default_config(p) and override fields.
    //
    // Step 2: Memory.
    //           scratch_init(GB(1));
    //           Arena perm = arena_create(GB(4));
    //         Everything long-lived goes in perm; gpfa_fit manages its own
    //         per-iteration arena internally.
    //
    // Step 3: Load the data (this was the "need to load the data" TODO).
    //           Dataset ds; if (dataset_load(&perm, path, &ds)) { error; return 1; }
    //           dataset_drop_low_rate(&perm, &ds, 1.0);   // < 1 Hz neurons
    //           dataset_sqrt_transform(&ds);
    //
    // Step 4: Split: dataset_split(&perm, &ds, 0.8, seed, &train, &test).
    //
    // Step 5: Fit and time it:
    //           f64 t0 = timer_now();
    //           GPFAModel m = gpfa_fit(&perm, &train, &cfg);
    //           print iterations, final LL, seconds, tau_i in ms.
    //
    // Step 6: Evaluate on held-out trials:
    //           f64 ll_test = gpfa_loglik(&m.params, &test, cfg.estep);
    //           (leave-neuron-out error is done in compare_baselines.c)
    //
    // Step 7: Save:
    //           io_save_params(out/params.bin), io_save_latents(out/latents.bin)
    //           print arena peak usage: perm.peak / 1e6 MB.
    //
    // Step 8: arena_destroy(&perm); scratch_shutdown(); return 0.
    (void)argc; (void)argv;
    printf("train: skeleton only — fill in src/apps/train.c\n");
    return 0;
}
