#include "arena.h"

#include <string.h>
#include <sys/mman.h>

/*
 * arena.c — implementation outline. See arena.h for the design rationale.
 */

/* The two global scratch arenas (see scratch_get). */
static Arena g_scratch[2];

Arena arena_create(u64 reserve)
{
    Arena a = {0};
    // Step 1: Round `reserve` up to a multiple of the page size
    //         (sysconf(_SC_PAGESIZE), 16 KB on Apple Silicon).
    // Step 2: Reserve address space:
    //             base = mmap(NULL, reserve, PROT_READ | PROT_WRITE,
    //                         MAP_PRIVATE | MAP_ANON, -1, 0);
    //         On macOS/Linux, pages are only backed by RAM once touched, so a
    //         big reservation is cheap. If mmap returns MAP_FAILED, print an
    //         error and abort().
    //         (Simpler alternative if you prefer: base = malloc(reserve). That
    //          works, but malloc may commit the memory immediately for large sizes.)
    // Step 3: Fill in a.base, a.cap = reserve, a.pos = 0, a.peak = 0.
    // Step 4: return a.
    return a;
}

void arena_destroy(Arena *a)
{
    // Step 1: munmap(a->base, a->cap)   (or free() if you used malloc).
    // Step 2: Zero the struct so accidental reuse crashes loudly.
}

void *arena_push(Arena *a, u64 size, u64 align)
{
    // Step 1: ASSERT align is a power of two: (align & (align - 1)) == 0.
    // Step 2: Compute the aligned offset of the next allocation:
    //             u64 cur     = (u64)(a->base + a->pos);
    //             u64 aligned = (cur + (align - 1)) & ~(align - 1);
    //             u64 new_pos = (aligned - (u64)a->base) + size;
    // Step 3: If new_pos > a->cap, print the requested size and the capacity,
    //         then abort(). Running out means the arena was sized wrong, which
    //         is a bug, not a recoverable error.
    // Step 4: a->pos = new_pos; a->peak = MAX(a->peak, new_pos).
    // Step 5: return (void *)aligned.
    //
    // DEBUG IDEA: under -DGPFA_DEBUG, fill new memory with a NaN pattern (e.g.
    // 0xFF bytes) so reads of uninitialized matrices show up as NaN in results.
    return NULL;
}

void *arena_push_zero(Arena *a, u64 size, u64 align)
{
    // Step 1: p = arena_push(a, size, align).
    // Step 2: memset(p, 0, size).
    //         (Freshly mmap'd pages are already zero, but recycled ones after
    //          pop/clear are not, so always memset.)
    // Step 3: return p.
    return NULL;
}

u64 arena_pos(Arena *a)
{
    // return a->pos;
    return 0;
}

void arena_pop_to(Arena *a, u64 pos)
{
    // Step 1: ASSERT(pos <= a->pos). You can only pop backwards (LIFO).
    // Step 2: a->pos = pos.
    // Optional: under GPFA_DEBUG, memset the freed range to a poison pattern
    // so use-after-pop bugs show up immediately.
}

void arena_clear(Arena *a)
{
    // arena_pop_to(a, 0);
    //
    // Optional optimization for very large arenas: madvise(base, cap,
    // MADV_DONTNEED / MADV_FREE) to return pages to the OS. This is NOT needed
    // per EM iteration, because reusing warm pages is exactly what we want.
}

ArenaTemp temp_begin(Arena *a)
{
    ArenaTemp t = {0};
    // t.arena = a; t.pos = a->pos; return t;
    return t;
}

void temp_end(ArenaTemp t)
{
    // arena_pop_to(t.arena, t.pos);
}

void scratch_init(u64 reserve_each)
{
    // Step 1: g_scratch[0] = arena_create(reserve_each);
    // Step 2: g_scratch[1] = arena_create(reserve_each);
    // Size guide: the largest temporary is the NAIVE E-step's (pT x pT)
    // matrix. With p = 20 and T = 140 that is 2800^2 * 8 B, about 63 MB.
    // Reserve generously (1 GB each); untouched pages are free.
    (void)g_scratch;
}

void scratch_shutdown(void)
{
    // arena_destroy on both scratch arenas.
}

ArenaTemp scratch_get(Arena **conflicts, int n_conflicts)
{
    ArenaTemp t = {0};
    // Step 1: For i in {0, 1}:
    //            if &g_scratch[i] is not equal to any conflicts[k], pick it.
    // Step 2: ASSERT that one was found. More than one conflict means the call
    //         graph needs a 3rd scratch arena.
    // Step 3: return temp_begin(&g_scratch[i]).
    return t;
}
