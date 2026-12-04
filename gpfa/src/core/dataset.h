#ifndef GPFA_DATASET_H
#define GPFA_DATASET_H

/*
 * dataset.h — binned spike-count trials loaded from the binary file written
 * by scripts/preprocess_nlb.py.
 *
 * BINARY FORMAT (little-endian, version 1)
 *   header:
 *     char magic[4]   = "GPFA"
 *     u32  version    = 1
 *     u32  q          number of neurons
 *     u32  n_trials
 *     f64  bin_ms     bin width in ms (e.g. 20.0)
 *   then for each trial:
 *     u32  trial_id
 *     u32  T          number of bins in this trial
 *     u32  condition  reach condition id (for plotting / grouping)
 *     f64  Y[q*T]     spike counts, COLUMN-MAJOR (all q neurons of bin 0,
 *                     then bin 1, ...)
 */

#include "types.h"
#include "arena.h"

typedef struct {
    u32 id;
    u32 condition;
    i32 T;
    Mat Y;          /* q x T, counts (or transformed counts, see below) */
} Trial;

typedef struct {
    i32    q;
    i32    n_trials;
    f64    bin_ms;
    Trial *trials;
} Dataset;

/* Trials grouped by length T (enables sharing Sigma across equal-T trials). */
typedef struct {
    i32  T;
    i32  count;
    i32 *trial_idx;  /* indices into Dataset.trials */
} LengthGroup;

typedef struct {
    i32          n_groups;
    LengthGroup *groups;
} LengthGroups;

/* Read the whole file into `perm`. Returns 0 on success. */
int  dataset_load(Arena *perm, const char *path, Dataset *out);

/* y <- sqrt(y) (variance-stabilizing transform; Yu et al. use it for GPFA). */
void dataset_sqrt_transform(Dataset *ds);

/* Drop neurons whose mean firing rate is below `min_rate_hz`
 * (silent neurons make R singular). Returns the new q. */
i32  dataset_drop_low_rate(Arena *perm, Dataset *ds, f64 min_rate_hz);

/* Deterministic shuffled split into train/test (views into ds, no copy). */
void dataset_split(Arena *perm, const Dataset *ds, f64 train_frac, u64 seed,
                   Dataset *train, Dataset *test);

/* K-fold split for cross-validation: fold k of n_folds. */
void dataset_fold(Arena *perm, const Dataset *ds, i32 n_folds, i32 k, u64 seed,
                  Dataset *train, Dataset *test);

/* Group trial indices by T. */
LengthGroups dataset_group_by_length(Arena *a, const Dataset *ds);

/* Total number of bins sum_n T_n (the "N" used in the M-step averages). */
i64  dataset_total_bins(const Dataset *ds);

/* Synthetic data drawn from a known GPFA model (for tests / sanity checks). */
struct GPFAParams;
void dataset_sample_gpfa(Arena *perm, const struct GPFAParams *truth, i32 n_trials,
                         i32 T, f64 bin_ms, u64 seed, Dataset *out, Mat *latents_out);

#endif /* GPFA_DATASET_H */
