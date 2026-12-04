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
    return test_report();
}
