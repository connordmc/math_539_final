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
the EM equations (Eqs. A1–A10). It is in `paper_sources/`.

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

### 4b. Products: `gemm`, `gemv`, `syrk_t`, `mat_scale_rows/cols` — *Report weight: Med (gemm/syrk loop order + R-diagonal trick); High later, once Phase 7 benchmarks exist*

| Function | Math | Paper use site | Cost |
|---|---|---|---|
| `gemm` | C ← α op(A) op(B) + βC | [JN] Eq. A6 K̄C̄′(C̄K̄C̄′+R̄)⁻¹; Eq. A8 Σₜ y:,t[⟨x:,t⟩′ 1] = Y X̂ᵀ | 2MNK |
| `gemm_ref` | same, textbook triple loop | test oracle only | 2MNK |
| `gemv` | y ← α op(A) x + βy | Eq. A6 (ȳ − d̄); Eq. A9 residuals | 2MN |
| `syrk_t` | C ← α AᵀA + βC (lower half computed, mirrored) | C′R⁻¹C = (R^{-½}C)′(R^{-½}C) inside Eq. A6 after Woodbury | nk(k+1) ≈ half a gemm |
| `mat_scale_rows/cols` | diag(d)A, A diag(d) | R⁻¹C with diagonal R (Eqs. A6, A9) | MN |

**Algorithm: loop order is the whole story (column-major).**
`MAT(m,i,j) = data[i + j·stride]`, so walking i (down a column) is stride 1.
- **op(A) = A (NN, NT): j-k-i "axpy" form.**
  `for j, for k: b = α·opB(k,j); C[:,j] += A[:,k]·b`
  The inner loop reads one column of A and writes one column of C, both
  contiguous. B is used only one scalar per (k, j), so its transpose flag
  costs nothing. NT is the M-step's Y X̂ᵀ case.
- **op(A) = Aᵀ (TN, TT): i-j-k "dot" form.**
  `C[i,j] += α⟨A[:,i], opB(:,j)⟩`
  Row i of Aᵀ is column i of A, so it is contiguous. In TN, B's column j is
  contiguous too. In TT, B is read along row j, which is stride `B.stride`.
  That is the only strided case, and GPFA never uses it on large matrices.
- **gemm_ref:** `C[i,j] += α Σₖ opA(i,k) opB(k,j)` with the macro
  `OP(M,t,r,c) = t ? M[c,r] : M[r,c]`. It is slow, but obviously correct.

**Design decisions**
- **gemm_ref + specialized gemm** (rejected: one naive loop; all-4 fully
  tuned now). The reference is the oracle in tests, and stays the oracle
  after Phase 7 blocking/micro-kernels. *Note:* the plan was "specialize
  NN/TN, index NT/TT". NT turned out to need only one index swap in the
  scalar opB(k,j), so it got the fast j-k-i form for free.
- **Accelerate (`ACCEL=1`) is a check, never the implementation.** gemm
  always runs our code. Under `ACCEL=1`, `test_gemm_random_vs_reference`
  also calls `cblas_dgemm` and requires agreement to 1e-12. *To do in
  Phase 7:* benchmarks should time `cblas_dgemm` as a baseline next to our
  gemm (GFLOP/s = 2MNK / t).
- **Plain sums, not Kahan** (unlike `vec_dot`). The error bound is
  |fl(AB) − AB| ≲ K·ε·|A||B| (Higham, *Accuracy and Stability of Numerical
  Algorithms*, §3.5), with ε = 2⁻⁵³ ≈ 1.1e-16. For K ≤ a few hundred that is
  ~1e-14 relative, which is negligible next to EM convergence tolerances.
  Kahan would cost ~4× the flops and stop the axpy form vectorizing. It
  also matches what BLAS does, so cblas comparisons are like for like.
- **β = 0 means *set*, not multiply.** IEEE says 0·NaN = NaN, and outputs
  are often fresh arena memory (debug builds poison it with 0xFF bytes, which
  is a NaN). This is the BLAS convention, and it is tested with NaN-filled
  outputs.
- **Edge cases:**
  - α = 0 skips the product, leaving C = βC.
  - K = 0 also leaves C = βC.
  - An empty M or N does nothing.
- **Aliasing:** ASSERT that C's base pointer is not A's or B's (gemm,
  syrk_t), and y ≠ x (gemv). Partial overlap is not detected.
  `mat_scale_rows/cols` explicitly allow B = A, because element-wise ops are
  safe in place.
- **syrk_t reads only C's lower triangle** for the β term (C is assumed
  symmetric). Its output is *exactly* symmetric, because the mirror is a copy
  rather than a recomputation. That matters downstream, since Cholesky
  needs exact symmetry.
- **Why the R-diagonal functions matter (Report-worthy).** R is q×q but
  diagonal (FA noise model, [JN] Eq. A2). Forming R⁻¹ densely costs q²
  memory and makes R⁻¹C a q²p gemm. `mat_scale_rows` does it in qp.
  Similarly, C′R⁻¹C becomes `scale_rows` with r^{-½} followed by `syrk_t`:
  qp + qp² instead of q²p + qp².

**Tests:** `test_linalg.c`, all 10/10 passing under `-O3`, DEBUG
(ASan + UBSan), and ACCEL.
- `test_gemm_small`: the hand-worked product [1 2 3; 4 5 6]·[7 8; 9 10; 11 12]
  = [58 64; 139 154], checked in all 4 transpose cases (passing pretransposed
  copies) for both gemm and gemm_ref. It also checks β = 0 with a NaN-filled
  C, the α/β combination, α = 0, and K = 0.
- `test_gemm_random_vs_reference`: 37×53×29 (odd sizes, which will catch
  block-edge bugs in Phase 7), all 4 cases, α = 0.7, β = −1.3. Every operand
  is a strided view (stride = rows + 3, offset (1,1)). It compares against
  gemm_ref, and against cblas_dgemm under ACCEL, to 1e-12 relative.
- `test_products`:
  - gemv (both cases) against gemm_ref on a 1-column matrix, plus β = 0 with
    NaN.
  - syrk_t against gemm_ref(TRANS, NO_TRANS), on both triangles, with an
    exact-symmetry check and β = 0 with NaN.
  - scale_rows/cols against gemm with an explicit diag(d), including in
    place.
- **Mutation check:** breaking the TT branch made both gemm tests fail, so
  the tests are not vacuous.

### 4c. Cholesky family — *Report weight: High (log-det via Cholesky, solve-not-invert, the inverse algorithm, no jitter); Med for trsm details*

| Function | Math | Paper use site | Cost (flops) |
|---|---|---|---|
| `chol_inplace` | A = LLᵀ, L overwrites A, upper part set to 0 | every SPD matrix below | n³/3 |
| `trsm_lower` | solve LX = B (forward substitution) | Eq. A7 quadratic form; Woodbury E-step W = L_S⁻¹G | n²m |
| `trsm_lower_t` | solve LᵀX = B (back substitution) | second half of `chol_solve` | n²m |
| `chol_solve` | AX = B via LZ = B, then LᵀX = Z | Eq. A6 posterior mean; Eq. A8 [C d] = Σyx·Sxx⁻¹ | 2n²m |
| `chol_logdet` | log\|A\| = 2 Σᵢ log Lᵢᵢ | Eq. A7 log-likelihood; log\|Kᵢ\|, log\|Σ\| | n |
| `chol_inverse` | A⁻¹ = WᵀW, W = L⁻¹, computed in place in Ainv | Eq. A5 Σ, the inverse *is* the output | ⅔n³ |
| `spd_inverse_logdet` | scratch copy → chol → logdet → inverse | Eq. 3 Kᵢ⁻¹ (dense path); E-step Σ | n³ |

References: Golub & Van Loan, *Matrix Computations* 4th ed., §4.2 (Cholesky)
and §3.1 (triangular systems); Higham, *Accuracy and Stability*, ch. 10.

**Algorithms**
- **Cholesky, left-looking.** Column j is finished using only the earlier
  columns:
  - L_jj = √(A_jj − Σ_{k<j} L_jk²)
  - L_ij = (A_ij − Σ_{k<j} L_ik L_jk) / L_jj
  - Implemented as two stride-1 passes per column: for each k < j,
    `a[j:] −= L[j:,k]·L_jk` (axpy); then √ and divide.
  - The pivot s is the Schur complement of the leading j×j block. It is > 0
    for every j exactly when A is PD, which makes Cholesky the cheapest PD
    test there is.
- **Forward substitution (`trsm_lower`), axpy order.**
  `b[k] /= L_kk; b[k+1:] −= b[k]·L[k+1:,k]`. Once b[k] is final, its
  contribution is removed from all later rows, walking down column k.
- **Back substitution (`trsm_lower_t`), dot order.**
  `b[i] = (b[i] − ⟨L[i+1:,i], b[i+1:]⟩)/L_ii`. Row i of Lᵀ is column i of L,
  so this is also stride 1. Both solves touch only contiguous memory.
- **Inverse (option B, in place).** A⁻¹ = (LLᵀ)⁻¹ = L⁻ᵀL⁻¹ = WᵀW.
  1. W = L⁻¹, lower triangular, written into Ainv's lower part. Column j
     solves Lw = eⱼ, and since w[0:j] = 0 the substitution starts at row j.
  2. Compute lower(WᵀW) *in place*, using
     (WᵀW)ᵢⱼ = Σ_{k≥i} W_ki W_kj for i ≥ j (since W_ki = 0 for k < i).
     That is a dot of two contiguous partial columns.
  3. Mirror the lower triangle to the upper.

  **Why in place is legal:** go j ascending, and i ascending within j. Entry
  (i,j) overwrites W_ij. Later entries in column j read only W_kj for
  k ≥ i+1, and later columns j′ > j never read column j. *Demonstrated:*
  running i descending corrupts the result, and both inverse tests fail.

**Design decisions**
- **Solve, don't invert** (`chol_solve` for A6 and A8). Two triangular
  solves cost 2n² per right-hand side, the same as multiplying by a stored
  A⁻¹, but skip the n³ inverse, and they are backward stable: the computed
  x solves (A + δA)x = b with ‖δA‖ ≲ cₙ ε ‖A‖ (Higham Thm 10.4). Multiplying
  by a computed inverse carries no such guarantee. We form an inverse only
  where it *is* the output: Σ in Eq. A5, and Kᵢ⁻¹.
- **Log-det from the factor, never det().** det of a pT ≈ 1000 covariance
  leaves f64's range (~10^±308) long before its log does. The test scales
  a 37×37 matrix by 10³: det would change by 10¹¹¹, yet the log-det moves
  by exactly 37·log 10³.
- **Inverse via WᵀW** (rejected: Ainv = I then chol_solve, about 2n³ flops,
  3× slower, and it ignores the zeros in I). The planned scratch buffer
  turned out to be unnecessary (see the in-place argument above). The
  result is exactly symmetric, because it is mirrored rather than computed
  twice.
- **No jitter retry** (rejected: an automatic εI retry, or an opt-in flag).
  GPFA's matrices are PD *by construction*:
  - Kᵢ has σ²ₙ = 10⁻³ added to its diagonal (Eq. 3).
  - Σ⁻¹ = K̄⁻¹ + (PSD term).
  - C̄K̄C̄′ + R̄ has R diagonal and positive.

  So a failure signals a bug, such as R collapsing to 0 or a NaN from
  upstream, and silently adding jitter would hide it. It would also make the
  returned log-det belong to A + εI. Instead the function returns j+1 and
  sets *logdet = NaN.
- **Failure index = j+1** when the pivot s ≤ 0 *or* is not finite. The test
  is written `!(s > 0)` so NaN fails too. Columns < j are already
  overwritten at that point.
- **Strict upper triangle zeroed**, so L is a clean Mat that can go straight
  into gemm. This costs O(n²) (rejected: LAPACK's behavior of leaving A's
  upper half in place).
- **`spd_inverse_logdet` copies A to scratch first**, so A is untouched and
  `Ainv` may *be* A (an in-place inverse; tested).
- **Accelerate is tests-only**: dpotrf and dpotri compared under `ACCEL=1`.
  Gotcha: Accelerate includes `<complex.h>`, whose macro `I` broke a test
  variable named `I` (renamed to `Id`).

**Tests:** all pass under -O3, ASan + UBSan, and ACCEL.
- `test_cholesky`:
  - The textbook 3×3 [4 12 −16; 12 37 −43; −16 −43 98] gives
    L = [2 0 0; 6 1 0; −8 5 3], with log-det = log 36.
  - A random SPD G Gᵀ + nI with n = 37, as a strided view: ‖LLᵀ − A‖ <
    1e-14 relative, and the upper triangle is exactly 0.
  - log\|10³A\| = log\|A\| + n log 10³, and log\|2.5 I\| = n log 2.5.
  - dpotrf agreement under ACCEL.
  - Failure index: a symmetric 4×4 with a positive diagonal whose leading
    2×2 is PD but whose 3×3 is not returns exactly 3, showing that a
    positive diagonal does not imply PD.
  - NaN input returns 1, and n = 0 gives log-det 0.
- `test_solves_and_inverse`:
  - Residuals of both trsm solves and of chol_solve (n = 37, m = 5, strided).
  - A·Ainv = I < 1e-13, with Ainv pre-filled with NaN so every entry must be
    written.
  - Ainv is exactly symmetric.
  - The inverse matches chol_solve(L, I), two different algorithms.
  - dpotri agreement under ACCEL.
  - spd_inverse_logdet leaves A untouched, works in place, and on failure
    returns 3 with log-det NaN.

---

## Open issues / to decide later
- Phase 7: benchmark gemm against cblas_dgemm (GFLOP/s), per the ACCEL
  decision in §4b.
