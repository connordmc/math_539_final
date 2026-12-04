/*
 * compare_baselines.c — the main accuracy experiment (Yu et al. 2009, Fig. 3).
 *
 * For p in {1, 2, 4, 6, 8, 10, 12, 15} and K-fold CV:
 *   - smooth+PCA  for sigma in {20, 40, 60, 80, 100, 150, 200} ms
 *   - smooth+FA   for the same sigmas
 *   - GPFA        (learned tau, no hand-chosen smoothing)
 * report the leave-neuron-out prediction error for each (method, p, sigma).
 *
 * usage: ./build/compare_baselines data/mc_maze.bin -folds 4 -out results/compare.csv
 */

#include <stdio.h>

#include "../core/arena.h"
#include "../core/baselines.h"
#include "../core/dataset.h"
#include "../core/gpfa.h"
#include "../core/io.h"
#include "../core/metrics.h"

int main(int argc, char **argv)
{
    // Step 1: Parse args; scratch_init; perm arena; load + drop + sqrt the data
    //         (exactly as in train.c; consider a shared helper load_prepared()).
    //
    // Step 2: for fold k in 0..n_folds-1:
    //   dataset_fold(&perm, &ds, n_folds, k, seed, &train, &test)
    //   ArenaTemp fold_mem = temp_begin(&perm);       // free everything per fold
    //
    //   (a) TWO-STAGE baselines: for each sigma:
    //         smooth_dataset(train) -> Yall = stack_bins -> for each p:
    //           pca = pca_fit(Yall, p); err = lno_error_pca(...)
    //           fa  = fa_fit (Yall, p, ...); err = lno_error_fa(...)
    //           io_append_csv(out, "fold,method,p,sigma_ms,sse,r2", row)
    //       Speed-up: PCA for all p comes from ONE eigen-decomposition (take the
    //       top-p columns). FA must be refit per p.
    //
    //   (b) GPFA: for each p:
    //         m = gpfa_fit(&perm, &train, &cfg_p);
    //         err = lno_error_gpfa(&m.params, &test, cfg.estep);
    //         also log the learned tau_i (ms), for the "timescale" figure.
    //
    //   temp_end(fold_mem);
    //
    // Step 3: The Python plotting script aggregates the CSV:
    //   Figure A: error vs p, one curve per method (best sigma for two-stage).
    //   Figure B: two-stage error vs sigma (shows that the best sigma is a
    //             compromise, which motivates GPFA's per-latent tau).
    //   Figure C: histogram of learned tau_i (multi-scale dynamics).
    //
    // OPTIONAL "tau -> 0" experiment (paper section "Limit of GPFA to static FA"):
    //   GPFA with learn_tau = 0 and tau fixed to small values (0.01..1 bins),
    //   showing that its error converges to unsmoothed FA's error.
    (void)argc; (void)argv;
    printf("compare_baselines: skeleton only\n");
    return 0;
}
