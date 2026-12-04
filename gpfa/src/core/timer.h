#ifndef GPFA_TIMER_H
#define GPFA_TIMER_H

/*
 * timer.h — monotonic wall-clock timing for the E-step benchmarks.
 */

#include "types.h"

/* Current monotonic time in seconds (high resolution). */
f64 timer_now(void);

/* Simple accumulator for repeated measurements (mean / min over runs). */
typedef struct {
    const char *name;
    i32 n;
    f64 total;
    f64 min;
    f64 max;
} TimerStat;

void timer_stat_add(TimerStat *s, f64 seconds);
void timer_stat_print(const TimerStat *s);

#endif /* GPFA_TIMER_H */
