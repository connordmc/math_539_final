# Implementation notes (running log for the final paper)

One section per component: what algorithm it is, where the paper uses it,
cost, the design decisions with the alternatives considered, numerical issues,
and how it is tested. Updated after every function.

**Report weight** (a suggestion for what to put in the paper):
- **High**: part of the method, or an experimental result; belongs in the paper.
- **Med**: worth a sentence or two in implementation details.
- **Low**: infrastructure; an appendix at most.

Paper references: **[NIPS]** = Yu et al., NIPS 2008 (the PDF in `paper_sources/`).
**[JN]** = Yu et al., J. Neurophysiol. 102:614–635 (2009), whose appendix holds
the EM equations (to be added to `paper_sources/`).

---

## 0. Build and test infrastructure — *Report weight: Low*

- **Language and build:** C11, clang, `-O3 -mcpu=native`. No external libraries
  except libm. Apple Accelerate is used only as an optional reference
  (`make ACCEL=1`) to check correctness and speed.
- **Tests:** one binary per component (`tests/test_*.c`) with a ~50-line
  harness (`test_main.h`: `TEST`, `CHECK`, `CHECK_NEAR`, `RUN`).
  - `make test` runs them all; `make test-<name>` runs one suite.
  - `make DEBUG=1 test` builds with `-O0` plus AddressSanitizer and
    UndefinedBehaviorSanitizer, which catch out-of-bounds access and undefined
    behaviour such as over-wide shifts.
- **`.SECONDARY:`** keeps object files that make would otherwise delete as
  "intermediate", so running one test suite doesn't recompile everything.
- **Floating point:** never compile with `-ffast-math`. Kahan summation
  (`vec_dot`) depends on strict IEEE evaluation order.

## 1. Arena allocator (`arena.c`) — *Report weight: Med*

- **What:** a bump (linear) allocator. All memory in the project comes from
  arenas, and nothing is `malloc`/`free`d.
- **Why:** EM allocates many temporary matrices of a few fixed sizes every
  iteration (pT×pT, q×p, T×T). With an arena, allocating is "bump a pointer"
  and freeing is "reset a pointer", with no fragmentation and no per-object
  frees to track.
- **Design:**
  - A large region is reserved with `mmap`. The OS commits physical pages
    only when they are first touched, so a 4 GB reservation costs nothing
    until it's used.
  - `push` aligns the position to 64 B (one cache line; also satisfies NEON
    alignment), then bumps it.
  - Freeing is LIFO only: `pop_to(pos)` and `clear()`.
  - `peak` records the high-water mark, for reporting memory use.
- **Lifetimes:**
  - **perm**: the whole run (dataset, parameters, results).
  - **iter**: cleared at the top of each EM iteration (sufficient statistics,
    the Σ cache).
  - **scratch**: two global arenas for function-local temporaries, always
    used through `temp_begin`/`temp_end`.
- **Two scratch arenas:** a function whose output arena happens to be a
  scratch arena would otherwise free its own result when it calls
  `temp_end`. `scratch_get(conflicts)` returns a scratch arena not in the
  conflict list, and with two arenas there is always one free.
- **Debug aid:** under `GPFA_DEBUG`, popped memory is filled with `0xFF`
  bytes, which read as NaN when interpreted as f64. Use-after-free then shows
  up as NaN instead of silently stale values.
- **Kept warm on purpose:** `clear` does not `madvise` pages back to the OS,
  because reusing warm pages every EM iteration is exactly what we want.
- **Tests:** `test_arena.c`, 27 tests. They cover alignment, pop/restore,
  temp nesting and scratch conflicts. Abort paths (out of memory, popping
  forward) run in a forked child process.

## 2. Random numbers (`rng.c`) — *Report weight: Low (one sentence)*

Used for train/test shuffles, synthetic data and random test matrices. Every
experiment is reproducible from its seed. The paper has no equations here.

| Function | Algorithm | Notes |
|---|---|---|
| `rng_seed` | splitmix64 ×4 (Steele, Lea & Flood 2014) | Spreads one 64-bit seed over the 256-bit state, and never produces the all-zero state, even for seed 0. |
| `rng_u64` | xoshiro256** (Blackman & Vigna 2018) | Period 2²⁵⁶−1, fast, passes BigCrush. Output `rotl(s1·5, 7)·9`, taken from the *old* `s[1]`. |
| `rng_uniform` | top 53 bits × 2⁻⁵³ | Exactly uniform over the 2⁵³ evenly spaced doubles in [0,1). |
| `rng_normal` | Box–Muller (1958) | u₁ = 1 − U ∈ (0,1], so `log(u₁)` is never `log(0)`. |
| `rng_range` | ⌊U·n⌋ | Bias ≈ n/2⁵³, negligible. Never returns n, because (1−2⁻⁵³)·n rounds below n for n < 2³¹. |
| `rng_shuffle_i32` | Fisher–Yates (Knuth, TAOCP Vol. 2, §3.4.2, Algorithm P) | j ∈ [0, i], i included. This gives n! equally likely swap paths, one per permutation, so the shuffle is uniform. |

- **Decision: the paired Box–Muller sample is discarded, not cached.** The
  state stays 4 words of pure xoshiro state, so the output depends only on
  the seed and the number of calls. The cost is one extra `log` and `sqrt` per
  normal, which doesn't matter off the hot path.
- **Shuffle variants, for the explanation:**
  - j ∈ [0, n) at every step gives nⁿ paths. That is biased, because nⁿ is
    not divisible by n!.
  - j ∈ [0, i) is Sattolo's algorithm. It produces only n-cycles, i.e.
    (n−1)! permutations.
- **Tests:** `test_rng.c`, 9 tests.
  - Exact output values. splitmix64(0)'s first output, `0xE220A8397B1DCDAF`,
    matches the widely published value. The xoshiro values come from an
    independent Python implementation, *not* the authors' published vectors.
  - Moments: uniform mean ½, variance 1/12. Normal mean 0, variance 1,
    fourth moment 3, all over 10⁶ draws.
  - Uniformity of `rng_range`. The shuffle is a permutation, and all 3! = 6
    orderings come up equally often.
- **Bug caught by the tests:** in `rotl64`, `x >> (64-n) & 63` parses as
  `(x >> (64-n)) & 63`, because `>>` binds tighter than `&`. That broke 6 of
  9 tests. The fix is `x >> ((64-n) & 63)`, where the mask also keeps the
  shift defined when n = 0.

## 3. Timing (`timer.c`) — *Report weight: Med (experimental-setup paragraph)*

- **`timer_now`:** `clock_gettime(CLOCK_MONOTONIC_RAW)`, falling back to
  `CLOCK_MONOTONIC` where RAW doesn't exist. Returns seconds as an f64.
- **Measured on this Mac (Apple Silicon):**
  - `CLOCK_MONOTONIC` ticks only every 1 µs.
  - `CLOCK_MONOTONIC_RAW` and `CLOCK_UPTIME_RAW` tick every 41 ns, which is the
    24 MHz hardware timer.
  - The RAW clock was chosen because small E-steps can take only a few µs.
- **Precision:** an f64 holding about 10⁶ s since boot still resolves about
  10⁻¹⁰ s, finer than the tick, so returning seconds loses nothing.
- **`TimerStat`:** a running n / total / min / max with O(1) memory.
  - **min** is the best estimate of the algorithm's own cost. Noise
    (interrupts, cold caches, P- and E-core migration) only ever adds time.
  - **mean** is the typical cost.
  - **max ≫ min** flags a disturbed run.
  - Sanity identity: mean ≥ min + (max − min)/n.
- **Benchmark hygiene, for the experimental-setup section:**
  - Warm up once before timing.
  - Report min, and mean too.
  - Use the result (e.g. print a checksum) so the compiler can't delete the
    timed work.
- **Tests:** `test_timer.c`, 4 tests. The stat arithmetic is checked
  exactly, the clock never goes backwards, and a 10 ms sleep measures between
  10 and 200 ms.

## 4. Linear algebra (`linalg.c`)

General conventions (Phase 1a):
- All matrices are column-major, as in LAPACK and MATLAB: element (i,j) is
  stored at `data[i + j·stride]`.
- **Decision: new matrices get stride = rows**, i.e. no padding. A matrix is
  then one contiguous block, which keeps copies, memsets and tests simple.
  The alternative was padding each column to a multiple of 8 doubles, so every
  column starts on a cache line; that is deferred to Phase 7, where its
  effect can be measured.
- Loops run j (column) outside and i (row) inside, so the inner loop walks
  memory with stride 1.
- Shapes are ASSERTed in every function. The checks stay on in optimized
  builds; their cost is negligible.
- Linear algebra isn't in the paper, so each entry cites where the paper
  *uses* the routine.

### 4a. Helpers — *Report weight: Low, except `trace_prod` and `vec_dot` (Med)*

| Function | Cost | Paper use / notes |
|---|---|---|
| `mat_push`, `_zero`, `_identity`, `_copy`, `vec_push`, `_zero` | O(rows·cols) | Allocate from a caller-chosen arena; the arena choice sets the lifetime. |
| `mat_copy` | O(rows·cols) | Copies one column at a time, because source and destination strides may differ (e.g. sub-block views). |
| `mat_set_zero` | O(rows·cols) | One `memset` if contiguous, else one per column, so it never writes into the gap rows of a view. |
| `mat_scale`, `mat_axpy` | O(rows·cols) | |
| `mat_transpose` | O(rows·cols) | Out of place, plus an in-place path for square matrices (swap m[i,j] ↔ m[j,i] for j > i). |
| `mat_diag_add` | O(n) | Builds the σ²ₙ,ᵢ·δ term of the SE kernel ([NIPS] Eq. 3, σ²ₙ = 10⁻³), plus jitter and the R floor. |
| `mat_symmetrize` | O(n²) | Restores the exact symmetry of posterior covariances that rounding breaks ([NIPS] §2, E-step), before Cholesky. |
| `mat_trace` | O(n) | |
| `mat_trace_prod` | O(nm) | tr(AB) = Σᵢⱼ A[i,j]·B[j,i] without forming AB, which would cost O(n²m). Gives the trace terms of the log-likelihood and the τ gradient ([JN] appendix). |
| `mat_frobenius_diff` | O(rows·cols) | ‖A − B‖_F, for tests that compare variants. |
| `mat_print` | — | Debug output, at most 8×8 entries. |
| `vec_dot` | O(n) | Kahan-compensated summation. |

**Design decisions:**
- **`trace_prod` uses the general formula**, not the symmetric shortcut
  Σᵢⱼ A[i,j]·B[i,j]. The shortcut reads both matrices down their columns,
  which is cache-friendly, but it is silently wrong if B is not symmetric. The
  general formula reads B along rows (strided); at our sizes that is fine.
- **In-place transpose for square matrices only.** The out-of-place loop
  `dst[j,i] = src[i,j]` corrupts data when dst and src are the same memory,
  because it overwrites entries before reading them. Swapping each
  off-diagonal pair once is correct and simple. Non-square in-place transpose
  changes the shape and needs a cycle-following algorithm, so it isn't
  supported (it ASSERTs). Products never need an explicit transpose anyway:
  `gemm`/`gemv` take a `TRANS` flag.
- **Kahan summation in `vec_dot`:**
  - A plain loop has error ≲ n·ε·Σ|xᵢyᵢ|. Kahan has error ≲ 2ε·Σ|xᵢyᵢ|,
    independent of n, at about 4 flops per term instead of 2.
  - Only the summation is compensated; each product xᵢyᵢ is still rounded
    once.
  - It needs strict IEEE arithmetic: `-ffast-math` would simplify the
    compensation c = (t − s) − y to 0.
  - **Demonstration (in the test):** 1 + 10⁶ terms of 10⁻¹⁶. Each 10⁻¹⁶ is
    below half an ulp of 1, which is 1.1×10⁻¹⁶. A plain loop returns exactly
    1.0 and loses the whole 10⁻¹⁰; Kahan returns 1 + 10⁻¹⁰.

**Tests:** `test_linalg.c :: test_helpers`. It uses hand-checked 2×3 and 3×3
matrices with distinct entries, a strided view (a 2×2 block of a 5×4
matrix, stride 5) to catch stride bugs, a non-symmetric `trace_prod` case,
tr(AB) = tr(BA), and the Kahan demonstration. It passes under `-O3` and under
ASan + UBSan.

---

## Open issues / to decide later
- Add [JN] (J. Neurophysiol. 2009) to `paper_sources/` before Phase 3/4.
  [NIPS] has no E-step, M-step, log-likelihood or τ-gradient formulas.
