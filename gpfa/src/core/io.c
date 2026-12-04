#include "io.h"
#include "linalg.h"

#include <string.h>

int io_save_params(const char *path, const GPFAParams *P, f64 bin_ms)
{
    // Step 1: fopen(path, "wb").
    // Step 2: fwrite "GPFM", u32 version = 1, u32 q, u32 p, f64 bin_ms.
    // Step 3: fwrite C column by column (respect the stride), then d, R, tau, sn2.
    // Step 4: fclose; return 0 on success, -1 on any short write.
    return -1;
}

int io_load_params(Arena *perm, const char *path, GPFAParams *P, f64 *bin_ms)
{
    // Mirror of io_save_params: check magic and version,
    // *P = gpfa_params_push(perm, q, p), then fread each block.
    // Used by kalman_eval to freeze a trained model.
    return -1;
}

int io_save_latents(const char *path, const Dataset *ds, const TrialPosterior *posts,
                    Mat orth_T)
{
    // For each trial: xorth = orth_T * xmean (scratch), then write id, T,
    // condition and xorth. Python then plots the top-3 dims coloured by condition.
    return -1;
}

int io_append_csv(const char *path, const char *header, const char *row)
{
    // If the file does not exist (fopen "r" fails), write the header first.
    // Then append the row and a newline. Benchmarks write e.g.
    //   method,p,T,share_sigma,mean_ms,min_ms
    return -1;
}
