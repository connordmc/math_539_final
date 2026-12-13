#include "rng.h"

#include <math.h>

/*
 * rng.c — infrastructure, not part of the GPFA model: Yu et al. (2009) has no
 * equations here. Used for train/test shuffles (dataset.c) and synthetic test
 * data. Sources are cited per function.
 */

/* splitmix64 (Steele, Lea & Flood 2014; seeding recipe from Blackman & Vigna
 * 2018). Expands one 64-bit seed into the 4 state words. Its output is a
 * bijection of a counter, so 4 consecutive outputs can't all be 0 and the
 * xoshiro state is never all-zero (the one forbidden state), even for seed 0. */
Rng rng_seed(u64 seed)
{
    Rng r = {{0}};
    for (int i = 0; i < 4; i++) {
        seed += 0x9E3779B97F4A7C15ull;              /* golden-ratio increment */
        u64 z = seed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        r.s[i] = z ^ (z >> 31);
    }
    return r;
}

/* xoshiro256** (Blackman & Vigna 2018). Period 2^256 - 1.
 * "**" scrambler: output = rotl(s1 * 5, 7) * 9, computed from the OLD s[1]. */
u64 rng_u64(Rng *r)
{
    u64 *s = r->s;
    u64 result = rotl64(s[1] * 5, 7) * 9;
    u64 t = s[1] << 17;

    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = rotl64(s[3], 45);

    return result;
}

/* Uniform on [0, 1): take the top 53 bits (a double's mantissa precision) and
 * scale by 2^-53. Every output k * 2^-53, k in [0, 2^53), is exact and equally
 * likely. The max is 1 - 2^-53 < 1. */
f64 rng_uniform(Rng *r)
{
    return (f64)(rng_u64(r) >> 11) * 0x1.0p-53;
}

/* Box–Muller (Box & Muller 1958). For u1, u2 ~ U(0,1]:
 *   z = sqrt(-2 ln u1) * cos(2 pi u2)  ~  N(0, 1).
 * u1 = 1 - uniform is in (0, 1], so log(u1) is finite. The paired sin() sample
 * is thrown away (decided: Rng stays pure xoshiro state). */
f64 rng_normal(Rng *r)
{
    f64 u1 = 1.0 - rng_uniform(r);
    f64 u2 = rng_uniform(r);
    return sqrt(-2.0 * log(u1)) * cos(2.0 * M_PI * u2);
}

/* Uniform integer in [0, n) by scaling the [0,1) uniform. The bias is at most
 * ~n / 2^53, which is negligible for our n (trial / neuron counts). Never
 * returns n: (1 - 2^-53) * n rounds below n for every n < 2^31. */
i32 rng_range(Rng *r, i32 n)
{
    ASSERT(n > 0);
    return (i32)(rng_uniform(r) * (f64)n);
}

/* Fisher–Yates / Knuth shuffle (TAOCP Vol. 2, §3.4.2, Algorithm P). Each of
 * the n! permutations is equally likely: position i takes a uniform pick from
 * the not-yet-placed prefix a[0..i]. */
void rng_shuffle_i32(Rng *r, i32 *a, i32 n)
{
    for (i32 i = n - 1; i > 0; i--) {
        i32 j = rng_range(r, i + 1);   /* j in [0, i] — includes i itself */
        i32 tmp = a[i];
        a[i] = a[j];
        a[j] = tmp;
    }
}
