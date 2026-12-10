/*
 * test_arena.c — correctness of the arena allocator (src/core/arena.c).
 *
 * Abort-path tests (out of memory, popping forward, bad alignment) run the
 * offending call in a forked child and check that the child died with SIGABRT.
 */

#include "test_main.h"

#include "../src/core/arena.h"

#include <signal.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

#define IS_ALIGNED(p, n) ((((u64)(p)) & ((u64)(n) - 1)) == 0)

/* Run fn(arg) in a child process; return 1 if the child aborted. */
static int dies_with_abort(void (*fn)(void *), void *arg)
{
    fflush(stdout);
    fflush(stderr);
    pid_t pid = fork();
    if (pid == 0) {
        freopen("/dev/null", "w", stderr);  /* hide the expected error message */
        fn(arg);
        _exit(0);                           /* survived: no abort */
    }
    int status = 0;
    waitpid(pid, &status, 0);
    return WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT;
}

/* ---- create / destroy -------------------------------------------------- */

TEST(test_create_fields)
{
    Arena a = arena_create(MB(1));
    long page = sysconf(_SC_PAGESIZE);

    CHECK(a.base != NULL);
    CHECK(a.cap >= MB(1));
    CHECK(a.cap % (u64)page == 0);
    CHECK(a.pos == 0);
    CHECK(a.peak == 0);
    CHECK(IS_ALIGNED(a.base, page));

    arena_destroy(&a);
}

TEST(test_create_rounds_to_page)
{
    long page = sysconf(_SC_PAGESIZE);
    Arena a = arena_create(1);              /* 1 byte -> one whole page */
    CHECK(a.cap == (u64)page);
    arena_destroy(&a);
}

TEST(test_destroy_zeroes_struct)
{
    Arena a = arena_create(MB(1));
    arena_push(&a, 100, 64);
    arena_destroy(&a);

    CHECK(a.base == NULL);
    CHECK(a.cap == 0);
    CHECK(a.pos == 0);
    CHECK(a.peak == 0);
}

/* ---- push -------------------------------------------------------------- */

TEST(test_push_alignment)
{
    Arena a = arena_create(MB(1));
    u64 aligns[] = { 1, 2, 8, 16, 64, 256, 4096 };

    for (size_t i = 0; i < ARRAY_COUNT(aligns); i++) {
        arena_push(&a, 3, 1);               /* knock pos off alignment */
        void *p = arena_push(&a, 10, aligns[i]);
        CHECK(IS_ALIGNED(p, aligns[i]));
    }
    arena_destroy(&a);
}

TEST(test_push_advances_pos_and_peak)
{
    Arena a = arena_create(MB(1));

    u8 *p = arena_push(&a, 100, 64);
    CHECK(p == a.base);                     /* first push starts at base */
    CHECK(a.pos == 100);
    CHECK(a.peak == 100);

    u8 *q = arena_push(&a, 10, 64);
    CHECK(q == a.base + 128);               /* 100 rounded up to 128 */
    CHECK(a.pos == 138);
    CHECK(a.peak == 138);

    arena_destroy(&a);
}

TEST(test_push_no_overlap)
{
    Arena a = arena_create(MB(1));
    enum { N = 50, SZ = 40 };
    u8 *ptrs[N];

    for (int i = 0; i < N; i++) {
        ptrs[i] = arena_push(&a, SZ, 16);
        memset(ptrs[i], i, SZ);
    }
    for (int i = 0; i < N; i++) {
        if (i > 0) CHECK(ptrs[i] >= ptrs[i - 1] + SZ);
        for (int k = 0; k < SZ; k++) {
            if (ptrs[i][k] != (u8)i) { CHECK(ptrs[i][k] == (u8)i); break; }
        }
    }
    arena_destroy(&a);
}

TEST(test_push_zero_size)
{
    Arena a = arena_create(MB(1));
    arena_push(&a, 5, 1);
    void *p = arena_push(&a, 0, 64);
    CHECK(p != NULL);
    CHECK(IS_ALIGNED(p, 64));
    CHECK(a.pos == 64);                     /* only the padding */
    arena_destroy(&a);
}

TEST(test_push_fills_exactly_to_cap)
{
    Arena a = arena_create(1);              /* one page */
    void *p = arena_push(&a, a.cap, 1);     /* new_pos == cap is allowed */
    CHECK(p == a.base);
    CHECK(a.pos == a.cap);
    arena_destroy(&a);
}

TEST(test_push_zero_clears_recycled_memory)
{
    Arena a = arena_create(MB(1));

    u8 *dirty = arena_push(&a, 256, 64);
    memset(dirty, 0xAB, 256);
    arena_pop_to(&a, 0);

    u8 *clean = arena_push_zero(&a, 256, 64);
    CHECK(clean == dirty);                  /* same bytes reused */
    int all_zero = 1;
    for (int i = 0; i < 256; i++) all_zero &= (clean[i] == 0);
    CHECK(all_zero);

    arena_destroy(&a);
}

TEST(test_push_array_macros)
{
    Arena a = arena_create(MB(1));

    f64 *x = PUSH_ARRAY(&a, f64, 37);
    CHECK(IS_ALIGNED(x, ARENA_DEFAULT_ALIGN));
    for (int i = 0; i < 37; i++) x[i] = i;  /* writable */

    f64 *z = PUSH_ARRAY_ZERO(&a, f64, 37);
    CHECK(IS_ALIGNED(z, ARENA_DEFAULT_ALIGN));
    CHECK((u8 *)z >= (u8 *)(x + 37));
    CHECK(z[0] == 0.0 && z[36] == 0.0);

    arena_destroy(&a);
}

/* ---- pop / clear ------------------------------------------------------- */

TEST(test_pop_to_restores_pos_and_reuses_memory)
{
    Arena a = arena_create(MB(1));

    arena_push(&a, 100, 64);
    u64 mark = arena_pos(&a);
    CHECK(mark == 100);

    void *p1 = arena_push(&a, 500, 64);
    arena_push(&a, 500, 64);
    arena_pop_to(&a, mark);
    CHECK(a.pos == mark);

    void *p2 = arena_push(&a, 500, 64);
    CHECK(p2 == p1);                        /* freed space is handed out again */

    arena_destroy(&a);
}

TEST(test_pop_to_current_pos_is_noop)
{
    Arena a = arena_create(MB(1));
    arena_push(&a, 100, 64);
    arena_pop_to(&a, a.pos);
    CHECK(a.pos == 100);
    arena_destroy(&a);
}

TEST(test_peak_survives_pop_and_clear)
{
    Arena a = arena_create(MB(1));

    arena_push(&a, 1000, 64);
    arena_pop_to(&a, 0);
    CHECK(a.pos == 0);
    CHECK(a.peak == 1000);

    arena_push(&a, 10, 64);                 /* lower than the old peak */
    CHECK(a.peak == 1000);

    arena_push(&a, 5000, 64);
    CHECK(a.peak == 64 + 5000);

    arena_clear(&a);
    CHECK(a.pos == 0);
    CHECK(a.peak == 64 + 5000);

    arena_destroy(&a);
}

TEST(test_clear)
{
    Arena a = arena_create(MB(1));
    void *first = arena_push(&a, 100, 64);
    arena_push(&a, 100, 64);
    arena_clear(&a);
    CHECK(a.pos == 0);
    CHECK(arena_push(&a, 8, 64) == first);
    arena_destroy(&a);
}

/* ---- temp_begin / temp_end -------------------------------------------- */

TEST(test_temp_nesting)
{
    Arena a = arena_create(MB(1));
    arena_push(&a, 100, 64);
    u64 p0 = a.pos;

    ArenaTemp outer = temp_begin(&a);
    CHECK(outer.arena == &a);
    CHECK(outer.pos == p0);
    arena_push(&a, 200, 64);
    u64 p1 = a.pos;

    ArenaTemp inner = temp_begin(&a);
    CHECK(inner.pos == p1);
    arena_push(&a, 300, 64);

    temp_end(inner);
    CHECK(a.pos == p1);
    temp_end(outer);
    CHECK(a.pos == p0);

    arena_destroy(&a);
}

/* ---- scratch arenas ---------------------------------------------------- */

TEST(test_scratch_get)
{
    scratch_init(MB(16));

    ArenaTemp s0 = scratch_get(NULL, 0);
    CHECK(s0.arena != NULL);
    if (!s0.arena) { scratch_shutdown(); return; }  /* not implemented yet */
    CHECK(s0.arena->base != NULL);
    temp_end(s0);

    /* Passing a scratch arena as a conflict must return the OTHER one. */
    ArenaTemp s1 = scratch_get(&s0.arena, 1);
    CHECK(s1.arena != NULL && s1.arena != s0.arena);
    if (s1.arena) temp_end(s1);

    /* A conflict that isn't a scratch arena doesn't block either. */
    Arena out = arena_create(MB(1));
    Arena *conf = &out;
    ArenaTemp s2 = scratch_get(&conf, 1);
    CHECK(s2.arena != NULL && s2.arena != &out);
    if (s2.arena) temp_end(s2);
    arena_destroy(&out);

    scratch_shutdown();
}

TEST(test_scratch_pattern_keeps_result)
{
    /* The usage pattern from arena.h: scratch temporaries are freed by
     * temp_end, while the result pushed to `out` stays valid. */
    scratch_init(MB(16));
    Arena out = arena_create(MB(1));
    Arena *outp = &out;

    ArenaTemp scratch = scratch_get(&outp, 1);
    CHECK(scratch.arena != NULL);
    if (!scratch.arena) { arena_destroy(&out); scratch_shutdown(); return; }

    u64 scratch_pos_before = scratch.arena->pos;
    f64 *tmp = PUSH_ARRAY(scratch.arena, f64, 1000);
    f64 *res = PUSH_ARRAY(&out, f64, 10);
    for (int i = 0; i < 1000; i++) tmp[i] = i;
    for (int i = 0; i < 10; i++) res[i] = tmp[i * 100];
    temp_end(scratch);

    CHECK(scratch.arena->pos == scratch_pos_before);
    CHECK(out.pos >= 10 * sizeof(f64));
    CHECK(res[9] == 900.0);

    arena_destroy(&out);
    scratch_shutdown();
}

/* ---- abort paths ------------------------------------------------------- */

static void do_push_past_cap(void *unused)
{
    (void)unused;
    Arena a = arena_create(1);
    arena_push(&a, a.cap + 1, 1);
}

static void do_pop_forward(void *unused)
{
    (void)unused;
    Arena a = arena_create(MB(1));
    arena_push(&a, 100, 64);
    arena_pop_to(&a, 200);
}

static void do_bad_align(void *unused)
{
    (void)unused;
    Arena a = arena_create(MB(1));
    arena_push(&a, 8, 48);
}

TEST(test_abort_paths)
{
    CHECK(dies_with_abort(do_push_past_cap, NULL));
    CHECK(dies_with_abort(do_pop_forward, NULL));
    CHECK(dies_with_abort(do_bad_align, NULL));
}

/* ---- size overflow ------------------------------------------------------ */

/* offset + size must not wrap around 2^64 and sneak under the cap check.
 * With pos = 8, size = 2^64 - 8 gives new_pos = 0 after wraparound. */
static void do_push_size_overflow(void *unused)
{
    (void)unused;
    Arena a = arena_create(MB(1));
    arena_push(&a, 8, 1);
    arena_push(&a, UINT64_MAX - 7, 1);
}

TEST(test_push_size_overflow_aborts)
{
    CHECK(dies_with_abort(do_push_size_overflow, NULL));
}

/* The realistic way to hit the overflow: a bad (negative) i32 dimension.
 * sizeof(f64) * (u64)-1 == 2^64 - 8. */
static void do_push_array_negative(void *unused)
{
    (void)unused;
    Arena a = arena_create(MB(1));
    arena_push(&a, 8, 1);
    i32 n = -1;
    f64 *x = PUSH_ARRAY(&a, f64, n);
    (void)x;
}

TEST(test_push_array_negative_count_aborts)
{
    CHECK(dies_with_abort(do_push_array_negative, NULL));
}

/* ---- alignment beyond a page -------------------------------------------- */

TEST(test_align_larger_than_page)
{
    Arena a = arena_create(MB(1));
    u64 aligns[] = { 8192, 65536 };

    for (size_t i = 0; i < ARRAY_COUNT(aligns); i++) {
        arena_push(&a, 3, 1);               /* knock pos off alignment */
        u8 *p = arena_push(&a, 10, aligns[i]);
        CHECK(IS_ALIGNED(p, aligns[i]));
        CHECK(a.pos == (u64)(p - a.base) + 10);
    }
    arena_destroy(&a);
}

/* ---- large reserve is lazy ---------------------------------------------- */

/* The design relies on reserving GBs being free until touched. Reserve the
 * real default, then touch only the first and last byte (two pages). */
TEST(test_large_reserve_lazy)
{
    Arena a = arena_create(ARENA_DEFAULT_RESERVE);
    CHECK(a.base != NULL);
    CHECK(a.cap >= ARENA_DEFAULT_RESERVE);

    u8 *p = arena_push(&a, a.cap, 1);
    p[0] = 1;
    p[a.cap - 1] = 2;
    CHECK(p[0] == 1 && p[a.cap - 1] == 2);

    arena_destroy(&a);
}

/* ---- debug poisoning ---------------------------------------------------- */

TEST(test_debug_poison_after_pop)
{
#ifdef GPFA_DEBUG
    Arena a = arena_create(MB(1));
    arena_push(&a, 100, 64);
    u64 mark = arena_pos(&a);

    f64 *x = PUSH_ARRAY(&a, f64, 8);
    for (int i = 0; i < 8; i++) x[i] = 1.0;
    arena_pop_to(&a, mark);

    u8 *bytes = (u8 *)x;
    int all_ff = 1;
    for (size_t i = 0; i < 8 * sizeof(f64); i++) all_ff &= (bytes[i] == 0xFF);
    CHECK(all_ff);
    CHECK(isnan(x[0]));                     /* use-after-pop reads NaN */

    arena_destroy(&a);
#endif
    /* Without GPFA_DEBUG there is no poisoning; nothing to check. */
}

/* ---- scratch: conflict rule --------------------------------------------- */

TEST(test_scratch_get_both_directions)
{
    scratch_init(MB(1));

    ArenaTemp t0 = scratch_get(NULL, 0);
    Arena *a0 = t0.arena;
    CHECK(a0 != NULL);
    if (!a0) { scratch_shutdown(); return; }
    temp_end(t0);

    /* Conflict {a0} -> the other one. */
    ArenaTemp t1 = scratch_get(&a0, 1);
    Arena *a1 = t1.arena;
    CHECK(a1 != NULL && a1 != a0);
    if (!a1) { scratch_shutdown(); return; }
    temp_end(t1);

    /* Conflict {a1} -> back to a0. */
    ArenaTemp t2 = scratch_get(&a1, 1);
    CHECK(t2.arena == a0);
    if (t2.arena) temp_end(t2);

    scratch_shutdown();
}

static void do_scratch_two_conflicts(void *unused)
{
    (void)unused;
    scratch_init(MB(1));
    ArenaTemp t0 = scratch_get(NULL, 0);
    Arena *a0 = t0.arena;
    ArenaTemp t1 = scratch_get(&a0, 1);
    Arena *both[2] = { a0, t1.arena };
    scratch_get(both, 2);                   /* no scratch arena left: must abort */
}

TEST(test_scratch_get_two_conflicts_aborts)
{
    CHECK(dies_with_abort(do_scratch_two_conflicts, NULL));
}

/* scratch_get must behave like temp_begin (save the current pos), NOT clear
 * the arena, or it would destroy a caller's live temporaries. */
TEST(test_scratch_get_preserves_existing_pos)
{
    scratch_init(MB(1));

    ArenaTemp t1 = scratch_get(NULL, 0);
    CHECK(t1.arena != NULL);
    if (!t1.arena) { scratch_shutdown(); return; }

    u8 *live = arena_push(t1.arena, 100, 64);
    memset(live, 0x5A, 100);
    u64 live_pos = t1.arena->pos;

    ArenaTemp t2 = scratch_get(NULL, 0);
    CHECK(t2.arena != NULL);
    if (!t2.arena) { temp_end(t1); scratch_shutdown(); return; }
    CHECK(t2.pos == t2.arena->pos);
    if (t2.arena == t1.arena) CHECK(t2.pos == live_pos);

    arena_push(t2.arena, 500, 64);
    temp_end(t2);

    CHECK(t1.arena->pos == live_pos);
    int intact = 1;
    for (int i = 0; i < 100; i++) intact &= (live[i] == 0x5A);
    CHECK(intact);

    temp_end(t1);
    CHECK(t1.arena->pos == t1.pos);

    scratch_shutdown();
}

/* ---- scratch: nested calls (the reason there are two) ------------------- */

/* "linalg" level: wants scratch, writes its result to `out`. */
static f64 *inner_sum(Arena *out, int n)
{
    ArenaTemp s = scratch_get(&out, 1);
    CHECK(s.arena != NULL && s.arena != out);
    if (!s.arena) return NULL;

    f64 *tmp = PUSH_ARRAY(s.arena, f64, n);
    for (int i = 0; i < n; i++) tmp[i] = 1.0;

    f64 *res = PUSH_ARRAY(out, f64, 1);
    res[0] = 0.0;
    for (int i = 0; i < n; i++) res[0] += tmp[i];

    temp_end(s);
    CHECK(s.arena->pos == s.pos);
    return res;
}

/* "E-step" level: uses scratch A, and passes A as `out` to inner_sum. */
TEST(test_scratch_nested_calls)
{
    scratch_init(MB(16));

    ArenaTemp A = scratch_get(NULL, 0);
    CHECK(A.arena != NULL);
    if (!A.arena) { scratch_shutdown(); return; }

    f64 *mine = PUSH_ARRAY(A.arena, f64, 16);
    for (int i = 0; i < 16; i++) mine[i] = 42.0;

    f64 *res = inner_sum(A.arena, 256);
    CHECK(res != NULL);
    if (res) {
        CHECK(res[0] == 256.0);
        /* res must still be live in A (inner's temp_end must not free it). */
        CHECK((u8 *)res >= A.arena->base);
        CHECK((u8 *)(res + 1) <= A.arena->base + A.arena->pos);
    }

    int intact = 1;
    for (int i = 0; i < 16; i++) intact &= (mine[i] == 42.0);
    CHECK(intact);

    temp_end(A);
    CHECK(A.arena->pos == A.pos);

    scratch_shutdown();
}

int main(void)
{
    RUN(test_create_fields);
    RUN(test_create_rounds_to_page);
    RUN(test_destroy_zeroes_struct);
    RUN(test_push_alignment);
    RUN(test_push_advances_pos_and_peak);
    RUN(test_push_no_overlap);
    RUN(test_push_zero_size);
    RUN(test_push_fills_exactly_to_cap);
    RUN(test_push_zero_clears_recycled_memory);
    RUN(test_push_array_macros);
    RUN(test_pop_to_restores_pos_and_reuses_memory);
    RUN(test_pop_to_current_pos_is_noop);
    RUN(test_peak_survives_pop_and_clear);
    RUN(test_clear);
    RUN(test_temp_nesting);
    RUN(test_scratch_get);
    RUN(test_scratch_pattern_keeps_result);
    RUN(test_abort_paths);
    RUN(test_push_size_overflow_aborts);
    RUN(test_push_array_negative_count_aborts);
    RUN(test_align_larger_than_page);
    RUN(test_large_reserve_lazy);
    RUN(test_debug_poison_after_pop);
    RUN(test_scratch_get_both_directions);
    RUN(test_scratch_get_two_conflicts_aborts);
    RUN(test_scratch_get_preserves_existing_pos);
    RUN(test_scratch_nested_calls);
    return test_report();
}
