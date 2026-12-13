/*
 * test_rng.c — correctness of the PRNG (src/core/rng.c).
 *
 * Bit-exact reference values were produced by an independent Python
 * implementation of splitmix64 / xoshiro256**. splitmix64(0)'s first output,
 * 0xE220A8397B1DCDAF, also matches the widely published value.
 */

#include "test_main.h"

#include "../src/core/rng.h"

/* ---- bit-exact generators ---------------------------------------------- */

TEST(test_splitmix_seed0)
{
    Rng r = rng_seed(0);
    CHECK(r.s[0] == 0xE220A8397B1DCDAFull);
    CHECK(r.s[1] == 0x6E789E6AA1B965F4ull);
    CHECK(r.s[2] == 0x06C45D188009454Full);
    CHECK(r.s[3] == 0xF88BB8A8724C81ECull);
}

TEST(test_xoshiro_known_state)
{
    /* Hand-set state: the first output is rotl(2*5, 7) * 9 = 1280 * 9 = 0x2D00. */
    Rng r = {{1, 2, 3, 4}};
    const u64 want[6] = {
        0x2D00ull, 0x0ull, 0x5A007080ull,
        0x10E0000000009D80ull, 0x10E0B61CE1009D80ull, 0x0870021CE143AD00ull,
    };
    for (int i = 0; i < 6; i++) CHECK(rng_u64(&r) == want[i]);
}

TEST(test_seed_then_draw)
{
    Rng r = rng_seed(42);
    CHECK(rng_u64(&r) == 0x15780B2E0C2EC716ull);
    CHECK(rng_u64(&r) == 0x6104D9866D113A7Eull);
    CHECK(rng_u64(&r) == 0xAE17533239E499A1ull);
}

TEST(test_reproducible)
{
    Rng a = rng_seed(7), b = rng_seed(7), c = rng_seed(8);
    int same_ab = 1, same_ac = 1;
    for (int i = 0; i < 100; i++) {
        u64 x = rng_u64(&a), y = rng_u64(&b), z = rng_u64(&c);
        same_ab &= (x == y);
        same_ac &= (x == z);
    }
    CHECK(same_ab);
    CHECK(!same_ac);
}

/* ---- distributions (statistical; fixed seed so deterministic) ---------- */

#define N_DRAWS 1000000

TEST(test_uniform_range_and_moments)
{
    Rng r = rng_seed(1);
    double sum = 0, sumsq = 0;
    int in_range = 1;
    for (int i = 0; i < N_DRAWS; i++) {
        double u = rng_uniform(&r);
        in_range &= (u >= 0.0 && u < 1.0);
        sum += u;
        sumsq += u * u;
    }
    double mean = sum / N_DRAWS, var = sumsq / N_DRAWS - mean * mean;
    CHECK(in_range);
    /* U(0,1): mean 1/2, var 1/12. SE(mean) ~ 3e-4; 5e-3 tolerance is ~15 SE. */
    CHECK(fabs(mean - 0.5) < 5e-3);
    CHECK(fabs(var - 1.0 / 12.0) < 5e-3);
}

TEST(test_normal_moments)
{
    Rng r = rng_seed(2);
    double s1 = 0, s2 = 0, s4 = 0;
    int finite = 1;
    for (int i = 0; i < N_DRAWS; i++) {
        double z = rng_normal(&r);
        finite &= isfinite(z);
        s1 += z;
        s2 += z * z;
        s4 += z * z * z * z;
    }
    CHECK(finite);
    /* N(0,1): E z = 0, E z^2 = 1, E z^4 = 3 (kurtosis checks the tails). */
    CHECK(fabs(s1 / N_DRAWS) < 1e-2);
    CHECK(fabs(s2 / N_DRAWS - 1.0) < 1e-2);
    CHECK(fabs(s4 / N_DRAWS - 3.0) < 5e-2);
}

TEST(test_range_bounds_and_coverage)
{
    Rng r = rng_seed(3);
    enum { N = 7 };
    int counts[N] = {0};
    int ok = 1;
    for (int i = 0; i < 70000; i++) {
        i32 k = rng_range(&r, N);
        if (k < 0 || k >= N) { ok = 0; continue; }
        counts[k]++;
    }
    CHECK(ok);
    for (int k = 0; k < N; k++) CHECK(counts[k] > 9500 && counts[k] < 10500);
    CHECK(rng_range(&r, 1) == 0);
}

/* ---- shuffle ----------------------------------------------------------- */

TEST(test_shuffle_is_permutation)
{
    Rng r = rng_seed(4);
    enum { N = 100 };
    i32 a[N], seen[N] = {0};
    for (i32 i = 0; i < N; i++) a[i] = i;
    rng_shuffle_i32(&r, a, N);
    int moved = 0;
    for (i32 i = 0; i < N; i++) {
        CHECK(a[i] >= 0 && a[i] < N);
        if (a[i] >= 0 && a[i] < N) seen[a[i]]++;
        moved += (a[i] != i);
    }
    for (i32 i = 0; i < N; i++) CHECK(seen[i] == 1);
    CHECK(moved > N / 2);   /* not the identity */

    rng_shuffle_i32(&r, a, 0);  /* edge cases: must not touch memory */
    rng_shuffle_i32(&r, a, 1);
}

TEST(test_shuffle_uniform_n3)
{
    /* All 3! = 6 permutations should be equally likely. Encode as a[0]*3 + a[1]. */
    Rng r = rng_seed(5);
    int counts[9] = {0};
    for (int t = 0; t < 60000; t++) {
        i32 a[3] = {0, 1, 2};
        rng_shuffle_i32(&r, a, 3);
        counts[a[0] * 3 + a[1]]++;
    }
    const int perms[6] = {0*3+1, 0*3+2, 1*3+0, 1*3+2, 2*3+0, 2*3+1};
    for (int p = 0; p < 6; p++)
        CHECK(counts[perms[p]] > 9500 && counts[perms[p]] < 10500);
}

int main(void)
{
    RUN(test_splitmix_seed0);
    RUN(test_xoshiro_known_state);
    RUN(test_seed_then_draw);
    RUN(test_reproducible);
    RUN(test_uniform_range_and_moments);
    RUN(test_normal_moments);
    RUN(test_range_bounds_and_coverage);
    RUN(test_shuffle_is_permutation);
    RUN(test_shuffle_uniform_n3);
    return test_report();
}
