#ifndef GPFA_TEST_MAIN_H
#define GPFA_TEST_MAIN_H

/*
 * test_main.h — minimal test harness (no external framework).
 *
 *   TEST(name) { CHECK(cond); CHECK_NEAR(a, b, tol); }
 *   int main(void) { RUN(name); ...; return test_report(); }
 */

#include <math.h>
#include <stdio.h>

static int g_tests_run, g_tests_failed, g_checks_failed;

#define TEST(name) static void name(void)

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            g_checks_failed++;                                                 \
            fprintf(stderr, "  FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                  \
    do {                                                                       \
        double _a = (a), _b = (b);                                             \
        if (!(fabs(_a - _b) <= (tol) * (1.0 + fabs(_b)))) {                    \
            g_checks_failed++;                                                 \
            fprintf(stderr, "  FAIL %s:%d: %s = %.12g, expected %.12g\n",      \
                    __FILE__, __LINE__, #a, _a, _b);                           \
        }                                                                      \
    } while (0)

#define RUN(name)                                                              \
    do {                                                                       \
        int _before = g_checks_failed;                                         \
        name();                                                                \
        g_tests_run++;                                                         \
        if (g_checks_failed != _before) g_tests_failed++;                      \
        printf("%s %s\n", g_checks_failed == _before ? "[ OK ]" : "[FAIL]", #name); \
    } while (0)

static inline int test_report(void)
{
    printf("%d/%d tests passed\n", g_tests_run - g_tests_failed, g_tests_run);
    return g_tests_failed ? 1 : 0;
}

#endif /* GPFA_TEST_MAIN_H */
