#include "timer.h"

#include <time.h>

f64 timer_now(void)
{
    // Step 1: struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    //         (On macOS you can also use CLOCK_UPTIME_RAW or
    //          mach_absolute_time(), which has slightly lower overhead.)
    // Step 2: return ts.tv_sec + 1e-9 * ts.tv_nsec;
    return 0.0;
}

void timer_stat_add(TimerStat *s, f64 seconds)
{
    // Step 1: If s->n == 0, set min = max = seconds.
    // Step 2: s->n++, s->total += seconds, update min / max.
}

void timer_stat_print(const TimerStat *s)
{
    // printf("%-20s n=%d  mean=%.3f ms  min=%.3f ms  max=%.3f ms\n", ...)
    //
    // BENCHMARK HYGIENE (write these up in the paper's experimental setup):
    //   - Do a warm-up run before timing, so caches and page faults settle.
    //   - Report the MIN over runs as the "best case" and the mean for typical cost.
    //   - Make sure the compiler cannot dead-code-eliminate the work: use the
    //     result, e.g. accumulate a checksum and print it.
}
