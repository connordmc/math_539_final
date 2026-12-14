# GPFA from first principles (C)

This is a re-implementation of Gaussian-process factor analysis (Yu et al., 2009) in plain C11. All memory comes from arenas, and the linear algebra is hand-written. The repo also compares GPFA against two-stage methods (smoothing, then PCA or FA) on the NLB MC_Maze data, benchmarks faster ways to compute the E-step, and approximates GPFA with a causal Kalman filter.

The math exercises that go with it, showing that GPFA reduces to FA as τ → 0, are in `../math_problem_set/gpfa_to_fa.tex`.

## Layout

```
src/core/        library
  types.h          f64 / Mat / Vec (column-major), MAT(m,i,j)
  arena.*          bump allocator: perm / iter / scratch lifetimes
  linalg.*         gemm, syrk, Cholesky, solves, Jacobi eigen, Toeplitz, expm
  rng.*  timer.*   xoshiro256** + normals; monotonic timing
  dataset.*        binary loader, sqrt transform, splits/folds, group-by-T, synthetic data
  kernel.*         SE kernel K_i, dK/dτ, Gaussian smoother weights
  baselines.*      smoothing, PCA, FA (EM)
  estep.*          posterior: naive / woodbury / block / toeplitz (+ shared Σ cache)
  mstep.*          closed-form C, d, R; gradient ascent on log τ
  gpfa.*           init from FA, EM loop, inference, orthonormalization
  kalman.*         state-space approx of SE prior, Kalman filter, RTS smoother
  metrics.*        leave-neuron-out error, latent MSE, subspace angles
  io.*             save params / latents, append CSV rows
src/apps/        train, compare_baselines, bench_estep, kalman_eval
tests/           test_linalg, test_estep, test_fa_limit (+ test_main.h harness)
scripts/         preprocess_nlb.py (NWB → .bin), compare_elephant.py
```

Each `.c` file currently holds a numbered comment outline of what to implement. The equations, shapes and costs are written next to each function.

## Build

```sh
make                 # optimized build of all apps + tests → build/
make test            # build and run tests
make DEBUG=1 test    # -O0 -g + AddressSanitizer/UBSan (catches arena misuse)
make ACCEL=1 ...     # also compile Apple Accelerate reference paths (verification only)
make clean
```

Once the outlines are filled in, remove the `-Wno-unused-*` flags from the `Makefile`.

## Pipeline

```sh
python scripts/preprocess_nlb.py --nwb <mc_maze.nwb> --out data/mc_maze.bin --bin-ms 20
./build/train data/mc_maze.bin -p 8 -out results/run1
./build/compare_baselines data/mc_maze.bin -folds 4 -out results/compare.csv
./build/bench_estep -out results/bench.csv
./build/kalman_eval data/mc_maze.bin results/run1/params.bin -out results/kalman.csv
python scripts/compare_elephant.py --data data/mc_maze.npz --params results/run1/params.bin --p 8
```

---

## Implementation TODO

Work top to bottom. Every item ends with a "done when" check, so you know it works before moving on. Delete items as you finish them.

### Phase 0: foundations
- [x] `arena.c`: `arena_create` (mmap), `arena_push`/`_zero` (64 B align), `pop_to`, `clear`, `temp_begin/end`, `scratch_init/get`.
  *Done when:* `test_arena_basics` checks alignment, pop/restore, and that `scratch_get` avoids its conflicts. It must be clean under `make DEBUG=1 test`.
- [x] `rng.c`: splitmix seeding, xoshiro256**, uniform, normal, shuffle.
  *Done when:* the mean and variance of 1e6 normals are close to 0 and 1.
- [x] `timer.c`: `timer_now`, `timer_stat_add/print`.

### Phase 1: linear algebra (plain loops first, no optimization yet)
- [x] `mat_push*`, `vec_push*`, `mat_copy`, `mat_set_zero`, `mat_scale`, `mat_axpy`, `mat_transpose`, `mat_diag_add`, `mat_symmetrize`, `mat_trace`, `mat_trace_prod`, `mat_frobenius_diff`, `vec_dot`, `mat_print`.
- [x] `gemm` (all 4 transpose cases), `gemv`, `syrk_t`, `mat_scale_rows/cols`.
  *Done when:* `test_gemm_small` and `test_gemm_random_vs_reference` pass, including odd sizes.
- [x] `chol_inplace`, `trsm_lower`, `trsm_lower_t`, `chol_solve`, `chol_logdet`, `chol_inverse`, `spd_inverse_logdet` (no jitter retry: decided against, see implementation_notes §4c).
  *Done when:* `test_cholesky` and `test_solves_and_inverse` pass.
- [ ] `sym_eigen_jacobi` (cyclic Jacobi, sorted descending).
  *Done when:* `test_jacobi_eigen` passes.
- [ ] `kron_identity_apply`.
  *Done when:* `test_kron_identity_apply` matches the explicitly formed Kronecker product.
- [ ] `make ACCEL=1 test`: your kernels agree with Accelerate.

### Phase 2: data
- [ ] `scripts/preprocess_nlb.py`: load NWB, bin at 20 ms, cut a fixed window around movement onset, write `.bin` and `.npz`.
- [ ] `dataset.c`: `dataset_load`, `dataset_sqrt_transform`, `dataset_drop_low_rate`, `dataset_total_bins`, `dataset_split`, `dataset_fold`, `dataset_group_by_length`.
  *Done when:* `train` loads the file and prints sensible values for q, number of trials, T and mean firing rate.

### Phase 3: static baselines (FA is also GPFA's initialization)
- [ ] `kernel.c`: `kernel_gauss_smoother`. `baselines.c`: `smooth_dataset`, `stack_bins`.
- [ ] `pca_fit`, `pca_project`.
- [ ] `fa_fit` (EM working from the covariance S, with Woodbury so only p×p inverses appear), `fa_project`, `fa_loglik`.
  *Done when:* the FA log-likelihood never decreases over iterations, and FA on synthetic data recovers the col-space of C (`subspace_angles` gives small angles).

### Phase 4: GPFA core, naive E-step first
- [ ] `kernel.c`: `kernel_se_first_col`, `kernel_se_build`, `kernel_se_dtau`, `kernel_se_dlogtau`, `kernel_se_inverse` (dense path).
- [ ] `gpfa.c`: `gpfa_default_config`, `gpfa_params_push/copy`, `gpfa_sf2`.
- [ ] `estep.c`: `estep_shared_push`, `estep_sigma_naive`, `estep_trial` (mean, Vsm, VsmGP, log-likelihood), `sigma_cache_get`, `estep_dataset`.
  *Done when:* `test_loglik_vs_dense_formula` passes and `test_shared_sigma_same_result` passes.
- [ ] `dataset_sample_gpfa`, which generates synthetic data from a known model.
- [ ] `mstep.c`: `mstep_stats_push`, `mstep_stats_accumulate`, `mstep_update_CdR`.
- [ ] `mstep_tau_objective` and `mstep_update_tau` (on log τ, with backtracking line search).
  *Done when:* `test_tau_gradient_finite_difference` passes.
- [ ] `gpfa_init` (from FA), `gpfa_fit` (EM loop, arena lifetimes, convergence check), `gpfa_infer`, `gpfa_loglik`.
  *Done when:* `test_em_monotone` passes: the log-likelihood never decreases and the learned τ is close to the true τ on synthetic data.
- [ ] `gpfa_orthonormalize`.
- [ ] `io.c`: `io_save_params`, `io_load_params`, `io_save_latents`, `io_append_csv`.
- [ ] `apps/train.c`: wire everything together, then run it on MC_Maze.

### Phase 5: validate against the theory and against Elephant
- [ ] Work through `../math_problem_set/gpfa_to_fa.tex`, Problems 1–6.
- [ ] `tests/test_fa_limit.c`: all four tests (K → I, the posterior splits over time, the log-likelihood equals FA's, the M-step equals FA's).
- [ ] `scripts/compare_elephant.py`: τ agrees within a few %, the subspace angles between the two C's are small, and d and R match.

### Phase 6: accuracy experiment
- [ ] `metrics.c`: `lno_error_gpfa`, `lno_error_fa`, `lno_error_pca`. Decide whether baselines are scored against raw or smoothed counts, and record the decision.
- [ ] `apps/compare_baselines.c`: CV over p and the smoothing width σ, written to CSV.
- [ ] Plots: error vs p for each method; two-stage error vs σ; histogram of the learned τ.
- [ ] Optional: fix τ at small values and show that GPFA's error approaches unsmoothed FA's.

### Phase 7: faster E-step and benchmarks
- [ ] `estep_sigma_block`: structured assembly in latent-major order, storing only the lower triangle.
- [ ] `toeplitz_solve` (Levinson–Durbin), `toeplitz_inverse` (Trench), then the Toeplitz path in `kernel_se_inverse`, then `estep_sigma_toeplitz`.
  *Done when:* `test_toeplitz` passes.
- [ ] `estep_sigma_woodbury` (a stability cross-check).
  *Done when:* `test_variants_agree` passes.
- [ ] `apps/bench_estep.c`: sweep p and T, with and without shared Σ, and time the sub-kernels.
- [ ] Optimize `linalg.c` one step at a time, re-running the tests and benchmark after each:
  1. j-k-i loop order and `restrict`
  2. cache blocking
  3. NEON micro-kernel
  4. blocked Cholesky
  5. packing
- [ ] Plots: E-step time vs T for each method; your GEMM/Cholesky GFLOP/s vs Accelerate.

### Phase 8: causal Kalman approximation
- [ ] `mat_expm`, and a small LU solve for the Lyapunov equation.
- [ ] `ssm_single_latent`: Matérn first, then SE-Taylor (polynomial roots).
- [ ] `ssm_from_gpfa`, `ssm_kernel_error`.
- [ ] `kalman_filter` (information form, so no q×q inverse), `rts_smoother`, `kalman_smoother_posterior`, `kalman_steady_state_gain`.
  *Done when:* `test_kalman_matches_batch` passes. It is exact when both sides use the Matérn kernel.
- [ ] `apps/kalman_eval.c`: kernel error vs m, then filter vs smoother vs batch, then time per bin.
- [ ] Plots: latent error vs state order m; error vs time within a trial (causal vs smoothed).

### Phase 9: write-up
- [ ] Remove `-Wno-unused-*` from the `Makefile`, then run `make DEBUG=1 test` for a clean run.
- [ ] Fill in the `../final_paper/final_paper.tex` sections using the CSVs and plots.
