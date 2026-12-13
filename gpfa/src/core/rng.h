#ifndef GPFA_RNG_H
#define GPFA_RNG_H

/*
 * rng.h — small deterministic PRNG (xoshiro256**) plus normal samples.
 * Used for shuffling train/test splits, synthetic data, and random test
 * matrices. Seeded explicitly, so every experiment is reproducible.
 */

#include "types.h"

typedef struct { u64 s[4]; } Rng;

Rng  rng_seed(u64 seed);          /* expand seed with splitmix64          */
u64  rng_u64(Rng *r);
f64  rng_uniform(Rng *r);         /* in [0, 1)                            */
f64  rng_normal(Rng *r);          /* N(0,1) via Box–Muller or Marsaglia   */
i32  rng_range(Rng *r, i32 n);    /* uniform integer in [0, n)            */
void rng_shuffle_i32(Rng *r, i32 *a, i32 n);  /* Fisher–Yates          */

static inline u64 rotl64(u64 x, int n) {
	n &= 63;
	return (x << n) | (x >> ((64 -n) & 63));
}
#endif /* GPFA_RNG_H */
