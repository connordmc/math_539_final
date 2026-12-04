#ifndef GPFA_IO_H
#define GPFA_IO_H

/*
 * io.h — save fitted models and latents for plotting in Python/matplotlib.
 *
 * FORMAT: same style as the dataset file. Magic "GPFM", version, q, p,
 * then C (q*p f64, column-major), d (q), R (q), tau (p, in bins), sn2 (p),
 * bin_ms. The latents file "GPFL" holds n_trials, then for each trial
 * (id, T, condition, p*T f64 of xorth).
 * Loading them in numpy is a few lines with np.fromfile / np.frombuffer.
 */

#include "types.h"
#include "arena.h"
#include "gpfa.h"

int  io_save_params (const char *path, const GPFAParams *P, f64 bin_ms);
int  io_load_params (Arena *perm, const char *path, GPFAParams *P, f64 *bin_ms);
int  io_save_latents(const char *path, const Dataset *ds, const TrialPosterior *posts,
                     Mat orth_T);

/* Write a CSV of (name, value) rows: used for benchmark tables. */
int  io_append_csv(const char *path, const char *header, const char *row);

#endif /* GPFA_IO_H */
