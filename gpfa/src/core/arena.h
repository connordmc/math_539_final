#ifndef GPFA_ARENA_H
#define GPFA_ARENA_H

/*
 * arena.h — linear (bump) allocator used for ALL memory in the project.
 *
 * WHY AN ARENA?
 *   GPFA's EM loop allocates many temporary matrices of a few known sizes
 *   (pT x pT, q x p, T x T ...) every iteration. With malloc/free that means
 *   thousands of small heap calls, fragmentation, and leak bookkeeping.
 *   An arena turns allocation into "bump a pointer" (a few instructions) and
 *   freeing into "reset the pointer", and memory stays contiguous, which keeps
 *   it cache friendly.
 *
 * DESIGN
 *   - One big contiguous region is RESERVED up front with mmap (virtual
 *     address space only). The OS commits physical pages lazily on first
 *     touch, so reserving e.g. 8 GB costs nothing until it is used.
 *   - `pos` is the offset of the next free byte. push = align pos, bump pos.
 *   - Freeing is LIFO only: pop_to(pos) / clear(). There is no per-object free.
 *   - Default alignment is 64 bytes, which equals the cache-line size and
 *     satisfies NEON (16 B) / AVX-512 (64 B) loads.
 *
 * LIFETIMES USED IN THIS PROJECT
 *   perm    : lives for the whole program. Dataset, GPFAParams, final latents.
 *   iter    : arena_clear()'d at the TOP of every EM iteration. Holds the
 *             per-iteration sufficient statistics and the shared-Sigma cache
 *             (Sigma depends on the params, so it is stale after each M-step).
 *   scratch : two global scratch arenas (see scratch_get) for temporaries
 *             inside linalg / E-step functions. Always used through
 *             temp_begin/temp_end so they are reset when the function returns.
 *
 * SCRATCH CONFLICT RULE (why there are TWO scratch arenas)
 *   Suppose f(Arena *out) wants scratch memory and also writes its result to
 *   `out`. If `out` IS the scratch arena, then temp_end() inside f would free
 *   the result. So scratch_get() takes a list of arenas the caller is already
 *   using ("conflicts") and returns a scratch arena NOT in that list. With
 *   two scratch arenas, one is always available, as long as at most one
 *   conflict is passed.
 *
 * TYPICAL USAGE
 *   Mat foo(Arena *out, ...) {
 *       ArenaTemp scratch = scratch_get(&out, 1);
 *       Mat tmp = mat_push(scratch.arena, n, n);   // temporary
 *       Mat res = mat_push(out, n, 1);             // returned to caller
 *       ...
 *       temp_end(scratch);                         // frees tmp, keeps res
 *       return res;
 *   }
 */

#include "types.h"

#define ARENA_DEFAULT_ALIGN 64
#define ARENA_DEFAULT_RESERVE GB(4)

typedef struct {
    u8  *base;     /* start of reserved region                         */
    u64  cap;      /* bytes reserved                                   */
    u64  pos;      /* next free offset                                 */
    u64  peak;     /* high-water mark (useful to report memory usage)  */
} Arena;

/* A saved position, used to free everything pushed after it. */
typedef struct {
    Arena *arena;
    u64    pos;
} ArenaTemp;

/* ---- lifetime ---------------------------------------------------------- */

/* Reserve `reserve` bytes of address space. Aborts on failure. */
Arena  arena_create(u64 reserve);

/* Release the whole region back to the OS. */
void   arena_destroy(Arena *a);

/* ---- allocation -------------------------------------------------------- */

/* Push `size` bytes aligned to `align` (power of two). Contents undefined.
 * Aborts if the arena is out of space (never returns NULL). */
void  *arena_push(Arena *a, u64 size, u64 align);

/* Same as arena_push but memset to zero. */
void  *arena_push_zero(Arena *a, u64 size, u64 align);

#define PUSH_ARRAY(a, T, n)      ((T *)arena_push((a), sizeof(T) * (u64)(n), ARENA_DEFAULT_ALIGN))
#define PUSH_ARRAY_ZERO(a, T, n) ((T *)arena_push_zero((a), sizeof(T) * (u64)(n), ARENA_DEFAULT_ALIGN))
#define PUSH_STRUCT(a, T)        PUSH_ARRAY_ZERO(a, T, 1)

/* ---- freeing (LIFO only) ----------------------------------------------- */

u64    arena_pos(Arena *a);
void   arena_pop_to(Arena *a, u64 pos);
void   arena_clear(Arena *a);

/* ---- scoped temporaries ------------------------------------------------ */

ArenaTemp temp_begin(Arena *a);
void      temp_end(ArenaTemp t);

/* ---- global scratch arenas ---------------------------------------------- */

/* Call once at program start (creates the 2 scratch arenas). */
void      scratch_init(u64 reserve_each);
void      scratch_shutdown(void);

/* Get a scratch arena not in `conflicts[0..n_conflicts)`, already wrapped in
 * temp_begin. The caller must call temp_end() on the result before returning. */
ArenaTemp scratch_get(Arena **conflicts, int n_conflicts);

#endif /* GPFA_ARENA_H */
