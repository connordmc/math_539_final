#include "rng.h"

#include <math.h>

Rng rng_seed(u64 seed)
{
    Rng r = {{0}};
    // splitmix64 to fill the 4 state words from one seed:
    //   for i in 0..3:
    //     seed += 0x9E3779B97F4A7C15;
    //     z = seed; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9;
    //     z = (z ^ (z >> 27)) * 0x94D049BB133111EB; r.s[i] = z ^ (z >> 31);
    return r;
}

u64 rng_u64(Rng *r)
{
    // xoshiro256** (Blackman & Vigna):
    //   result = rotl(s[1] * 5, 7) * 9;
    //   t = s[1] << 17;
    //   s[2] ^= s[0]; s[3] ^= s[1]; s[1] ^= s[2]; s[0] ^= s[3];
    //   s[2] ^= t; s[3] = rotl(s[3], 45);
    //   return result;
    return 0;
}

f64 rng_uniform(Rng *r)
{
    // (rng_u64(r) >> 11) * 0x1.0p-53     (53 random mantissa bits)
    return 0.0;
}

f64 rng_normal(Rng *r)
{
    // Box–Muller: u1, u2 uniform in (0,1]; return sqrt(-2 log u1) cos(2 pi u2).
    // (Optionally cache the paired sin() sample in the Rng struct.)
    return 0.0;
}

i32 rng_range(Rng *r, i32 n)
{
    // (i32)(rng_uniform(r) * n)   (bias is negligible for our n)
    return 0;
}

void rng_shuffle_i32(Rng *r, i32 *a, i32 n)
{
    // Fisher–Yates: for i = n-1 down to 1: j = rng_range(r, i+1); swap a[i], a[j].
}
