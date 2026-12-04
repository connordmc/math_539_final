#include "dataset.h"
#include "gpfa.h"
#include "kernel.h"
#include "linalg.h"
#include "rng.h"

#include <math.h>
#include <string.h>

int dataset_load(Arena *perm, const char *path, Dataset *out)
{
    // Step 1: FILE *f = fopen(path, "rb"); return -1 on failure.
    // Step 2: Read and check the header: memcmp(magic, "GPFA", 4) == 0 and
    //         version == 1. Read q, n_trials and bin_ms.
    // Step 3: out->trials = PUSH_ARRAY(perm, Trial, n_trials).
    // Step 4: For each trial: read id, T, condition; then
    //           tr->Y = mat_push(perm, q, T);
    //           fread(tr->Y.data, sizeof(f64), q*T, f)   (column-major already)
    //         Check every fread return value; on a short read, report which
    //         trial was truncated.
    // Step 5: fclose, fill in out->q / n_trials / bin_ms, return 0.
    // Sanity print: q, n_trials, min/max/mean T, mean firing rate.
    return -1;
}

void dataset_sqrt_transform(Dataset *ds)
{
    // For every trial and entry: y = sqrt(y).
    // Why: spike counts are roughly Poisson (variance = mean). The square
    // root makes the variance roughly constant, which fits GPFA's Gaussian
    // observation model better (Yu et al. 2009, Methods). Apply the SAME
    // transform for every method you compare.
}

i32 dataset_drop_low_rate(Arena *perm, Dataset *ds, f64 min_rate_hz)
{
    // Step 1: Mean count per bin for each neuron, over all trials:
    //           rate_hz_j = mean_j / (bin_ms / 1000).
    // Step 2: keep[j] = rate_hz_j >= min_rate_hz.
    // Step 3: For each trial, build a new q' x T matrix with only the kept rows
    //         (push into perm; the old ones are simply abandoned, which is
    //         fine for a perm arena loaded once).
    // Step 4: ds->q = q'; return q'.
    // Why: a neuron that never fires has Var = 0, so R_jj -> 0 and R^{-1} blows up.
    return ds->q;
}

void dataset_split(Arena *perm, const Dataset *ds, f64 train_frac, u64 seed,
                   Dataset *train, Dataset *test)
{
    // Step 1: idx = 0..n-1; rng_shuffle_i32(seed) the indices.
    // Step 2: n_train = round(train_frac * n).
    // Step 3: train->trials = PUSH_ARRAY(perm, Trial, n_train) and copy the
    //         Trial STRUCTS (they hold Mat views, so no spike data is copied).
    //         Same for test with the remaining indices.
    // Step 4: Copy q and bin_ms.
}

void dataset_fold(Arena *perm, const Dataset *ds, i32 n_folds, i32 k, u64 seed,
                  Dataset *train, Dataset *test)
{
    // Like dataset_split, but after the shuffle trial idx[i] goes to test iff
    // i % n_folds == k. Use the same seed for every k so the folds partition
    // the data.
    // Yu et al. use 4-fold CV for choosing p and the kernel width.
}

LengthGroups dataset_group_by_length(Arena *a, const Dataset *ds)
{
    LengthGroups g = {0};
    // Step 1: Collect the distinct T values (sort a copy of the T array, or a
    //         simple O(n * groups) scan; n_trials is only ~2000).
    // Step 2: For each distinct T, count its trials and fill trial_idx.
    // Why: Sigma-bar = (K-bar^{-1} + C-bar^T R-bar^{-1} C-bar)^{-1} depends
    //      ONLY on T and the params, not on y. Trials of equal length can
    //      share one Sigma per EM iteration, which removes the expensive
    //      inversion from all but one trial per group.
    // Tip: NLB MC_Maze trials can be cut to a fixed alignment window (e.g.
    //      -250..+450 ms around movement onset), which makes ALL trials
    //      equal length. Do that in preprocess_nlb.py for the main
    //      experiments; keep variable-length support for generality.
    return g;
}

i64 dataset_total_bins(const Dataset *ds)
{
    // sum over trials of T.
    return 0;
}

void dataset_sample_gpfa(Arena *perm, const GPFAParams *truth, i32 n_trials,
                         i32 T, f64 bin_ms, u64 seed, Dataset *out, Mat *latents_out)
{
    // Generate data from a KNOWN model to test that EM recovers it.
    // For each trial:
    //   Step 1: For each latent i: build K_i (kernel_build, T x T), take its
    //           Cholesky factor L_i, draw z ~ N(0, I_T), and set x_{i,:} = L_i z.
    //   Step 2: For each t: y_t = C x_t + d + sqrt(R) .* eps, eps ~ N(0, I_q).
    //   Step 3: Store Y in out->trials[n].Y and optionally X in latents_out[n].
    // Tests: check that fitted tau is close to the true tau, and that C matches
    // up to an invertible p x p transform (compare subspaces via principal
    // angles, not entries).
}
