#include "timer.h"

#include <time.h>

/*
 * timer.c — benchmarking support, not part of the GPFA model (Yu et al. 2009
 * has no equations here). Used by bench_estep / kalman_eval / train.
 */

/* Prefer CLOCK_MONOTONIC_RAW: on macOS (Apple Silicon) it ticks every ~41 ns
 * (24 MHz hardware timer), while CLOCK_MONOTONIC is rounded to 1 us. Both
 * are monotonic (never jump backwards, unaffected by setting the wall clock).
 * Fall back to plain POSIX CLOCK_MONOTONIC where RAW isn't defined. */
#ifdef CLOCK_MONOTONIC_RAW
#define TIMER_CLOCK CLOCK_MONOTONIC_RAW
#else
#define TIMER_CLOCK CLOCK_MONOTONIC
#endif

/* Seconds since an arbitrary fixed origin (POSIX clock_gettime). Only
 * differences t1 - t0 are meaningful. An f64 holding ~1e6 s still resolves
 * ~1e-10 s, finer than the clock's tick, so returning seconds loses nothing. */
f64 timer_now(void)
{
    struct timespec ts;
    clock_gettime(TIMER_CLOCK, &ts);
    return (f64)ts.tv_sec + 1e-9 * (f64)ts.tv_nsec;
}

/* Add one measurement. Works on a zero-initialised TimerStat: the first
 * sample sets min = max, so min doesn't start at a bogus 0. */
void timer_stat_add(TimerStat *s, f64 seconds)
{
    if (s->n == 0) {
        s->min = seconds;
        s->max = seconds;
    }
    s->n++;
    s->total += seconds;
    if (seconds < s->min) s->min = seconds;
    if (seconds > s->max) s->max = seconds;
}

/* Why min / mean / max: noise (interrupts, cold caches, core migration) only
 * ever ADDS time, so MIN is the cleanest estimate of the code's own cost;
 * MEAN is typical cost; MAX >> MIN warns that a run was disturbed.
 *
 * BENCHMARK HYGIENE (for the paper's experimental-setup section):
 *   - Warm up once before timing, so caches and first-touch page faults settle.
 *   - Keep the compiler from deleting the timed work: use the result
 *     (e.g. accumulate and print a checksum). */
void timer_stat_print(const TimerStat *s)
{
    const char *name = s->name ? s->name : "(unnamed)";
    if (s->n == 0) {
        printf("%-20s n=0  (no samples)\n", name);
        return;
    }
    printf("%-20s n=%d  mean=%.3f ms  min=%.3f ms  max=%.3f ms\n",
           name, s->n, 1e3 * s->total / s->n, 1e3 * s->min, 1e3 * s->max);
}
