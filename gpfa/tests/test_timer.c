/*
 * test_timer.c — correctness of the timing helpers (src/core/timer.c).
 *
 * The stat arithmetic is checked exactly. The clock checks are loose on
 * purpose (the OS may oversleep), so they test sanity, not precision.
 */

#include "test_main.h"

#include "../src/core/timer.h"

#include <time.h>

TEST(test_stat_basic)
{
    TimerStat s = {.name = "x"};
    timer_stat_add(&s, 0.003);
    timer_stat_add(&s, 0.001);
    timer_stat_add(&s, 0.002);
    CHECK(s.n == 3);
    CHECK_NEAR(s.total, 0.006, 1e-15);
    CHECK_NEAR(s.total / s.n, 0.002, 1e-15);
    CHECK(s.min == 0.001);
    CHECK(s.max == 0.003);
}

TEST(test_stat_first_sample_sets_min)
{
    /* A zero-initialised min must not stay 0 after positive samples. */
    TimerStat s = {0};
    timer_stat_add(&s, 5.0);
    CHECK(s.min == 5.0 && s.max == 5.0 && s.n == 1);
}

TEST(test_now_monotonic)
{
    f64 prev = timer_now();
    int ok = 1;
    for (int i = 0; i < 100000; i++) {
        f64 t = timer_now();
        ok &= (t >= prev);
        prev = t;
    }
    CHECK(ok);
}

TEST(test_now_measures_sleep)
{
    struct timespec req = {0, 10 * 1000 * 1000};   /* 10 ms */
    f64 t0 = timer_now();
    nanosleep(&req, NULL);
    f64 dt = timer_now() - t0;
    CHECK(dt >= 0.010);   /* can't wake early */
    CHECK(dt < 0.200);    /* generous: a loaded machine may oversleep */
}

int main(void)
{
    RUN(test_stat_basic);
    RUN(test_stat_first_sample_sets_min);
    RUN(test_now_monotonic);
    RUN(test_now_measures_sleep);
    return test_report();
}
