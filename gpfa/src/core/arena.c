#include "arena.h"

#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

/*
 * arena.c — implementation outline. See arena.h for the design rationale.
 */

/* The two global scratch arenas (see scratch_get). */
static Arena g_scratch[2];

Arena arena_create(u64 reserve)
{
    Arena a = {0};
	u64 page_size = sysconf(_SC_PAGESIZE);

	//rounding reserve to next page size
	reserve = ((reserve + page_size - 1)/page_size) * page_size;

	// allocate the page, use mmap instead of malloc 
	void* base =  mmap(NULL, reserve, PROT_READ | PROT_WRITE,
                                MAP_PRIVATE | MAP_ANON, -1, 0);
 	if (base == MAP_FAILED) {
		perror("mmap failed");
		exit(1);
	}
	// update the arena a
	a.base =  base;
	a.cap = reserve;
	a.pos = 0;
	a.peak = 0;

    return a;
}

// destroy and zero an allocated arena
void arena_destroy(Arena *a)
{
	if (munmap(a->base, a->cap) == -1) {
		perror("arena destroy munmap failed");
	}
	memset(a, 0, sizeof(*a));	// zero the struct (not the local pointer)
}

/* check an aligned spot after the last alloc
 * update pos
 * update peak if needed */
void *arena_push(Arena *a, u64 size, u64 align)
{
	ASSERT(align != 0 && (align & (align - 1)) == 0);	// power of two
	u64 cur = (u64)(a->base + a->pos);
	u64 aligned = (cur + (align - 1)) & ~(align -1); // bump up to align then round down
	u64 new_pos = (aligned - (u64)a->base) + size;
	if (new_pos > a->cap) {
		fprintf(stderr, "arena out of memory: requested %llu (align %llu), pos %llu, cap %llu\n",
		        (unsigned long long)size, (unsigned long long)align,
		        (unsigned long long)a->pos, (unsigned long long)a->cap);
		abort();
	}
	a->pos  = new_pos;
	a->peak = MAX(a->peak, new_pos);
	return (void*) aligned;
}

/*
 * arena_push but set to 0 as well
 */
void *arena_push_zero(Arena *a, u64 size, u64 align)
{
	void* p = arena_push(a, size, align);	// never returns NULL
	memset(p, 0, size);
	return p;
}

u64 arena_pos(Arena *a)
{
	return a->pos;
}

/* pop the arena back to a saved position */
void arena_pop_to(Arena *a, u64 pos)
{
	ASSERT(pos <= a->pos);	// LIFO: can only pop backwards
#ifdef GPFA_DEBUG
	// poison the freed range (0xFF bytes = NaN as f64) so use-after-pop shows up
	memset(a->base + pos, 0xFF, a->pos - pos);
#endif
	a->pos = pos;
}

/* clear the arena and set the pos to 0
 * look at reusing warm pages
 */
void arena_clear(Arena *a)
{
	arena_pop_to(a, 0);
    // Optional optimization for very large arenas: madvise(base, cap,
    // MADV_DONTNEED / MADV_FREE) to return pages to the OS. This is NOT needed
    // per EM iteration, because reusing warm pages is exactly what we want.
}

/* temp arenas are used to free things, start a temp arena */
ArenaTemp temp_begin(Arena *a)
{
    ArenaTemp t = {0};
	t.arena = a;
	t.pos = a->pos;
    return t;
}

void temp_end(ArenaTemp t)
{
	arena_pop_to(t.arena, t.pos);
}

void scratch_init(u64 reserve_each)
{
	g_scratch[0] = arena_create(reserve_each);
	g_scratch[1] = arena_create(reserve_each);
}

void scratch_shutdown(void)
{
	arena_destroy(&g_scratch[0]);
	arena_destroy(&g_scratch[1]);
}

ArenaTemp scratch_get(Arena **conflicts, int n_conflicts)
{
    ArenaTemp t = {0};
	for (int i = 0; i < 2; i++) {
		for (int j = 0; j < n_conflicts; j++) {
			if (&g_scratch[i] == conflicts[j]) {
				break;
			}
		
    // Step 1: For i in {0, 1}:
    //            if &g_scratch[i] is not equal to any conflicts[k], pick it.
    // Step 2: ASSERT that one was found. More than one conflict means the call
    //         graph needs a 3rd scratch arena.
    // Step 3: return temp_begin(&g_scratch[i]).
    return t;
}
