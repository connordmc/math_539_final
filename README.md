# Gaussian-Process Factor Analysis from First Principles

**Final project for Math 539: Introduction to Mathematical Machine Learning, UMass Amherst (Fall 2026)**
Connor McLaughlin

## Overview

Individual motor-cortex neurons are very noisy, so the spike train from a single trial is an unreliable picture of the intended movement. Population activity, however, tends to lie on a low-dimensional manifold. The standard way to recover that structure has two stages. First each neuron's spikes are smoothed with a fixed Gaussian kernel, and then the result is reduced with PCA or factor analysis. A single fixed smoothing width can't serve both fast transients and slow, prepared dynamics.

**Gaussian-process factor analysis (GPFA)** (Yu et al., 2009) does smoothing and dimension reduction in one model. It is factor analysis whose latent factors have independent Gaussian-process priors. Each latent's timescale τ is learned by maximum likelihood with EM. The model draws on three course topics: dimension reduction, Gaussian-process regression, and maximum-likelihood model selection.

This project:

1. **Re-implements GPFA from scratch in C11.** It uses hand-written linear algebra and arena memory management, with no external numerical libraries.
2. **Compares GPFA with two-stage methods** (kernel smoothing followed by PCA, and kernel smoothing followed by FA, with the smoothing width chosen by cross-validation). The data are real motor-cortex recordings from the Neural Latents Benchmark MC_Maze dataset. The implementation is also validated against the Elephant library's GPFA.
3. **Shows mathematically that GPFA reduces to static factor analysis** as τ → 0. In that limit the GP prior's off-diagonal terms vanish, so GPFA is FA with a temporal smoothness prior added.
4. **Benchmarks faster E-steps.** The naive posterior needs an O((pT)³) inverse. The alternatives tested are the Woodbury identity, Toeplitz structure in the kernel matrix, and sharing Σ across trials of equal length.
5. **Builds a causal approximation (extension).** The GP prior is approximated by a low-order state-space model, which turns inference into a Kalman filter that could run in real time. The cost in accuracy of filtering causally, instead of smoothing over the whole trial, is measured.

## Repository layout

```
final_project/
├── README.md                        this file
├── Math ML project proposal-4.pdf   original project proposal (motivation, model, references)
├── final_paper/                     LaTeX source and PDF of the final write-up
├── math_problem_set/
│   └── gpfa_to_fa.tex               companion exercises: GPFA → FA as τ → 0
├── gpfa/                            C implementation, tests, and experiment drivers
│   └── README.md                    build instructions, code layout, pipeline
└── paper_sources/                   reference papers
```

To build the code and run the pipeline, see [gpfa/README.md](gpfa/README.md).

## Data

The data are MC_Maze from the [Neural Latents Benchmark](https://neurallatents.github.io/) (Pei et al., 2021): recordings from the primary motor and premotor cortex of a monkey making delayed reaches through a maze. `gpfa/scripts/preprocess_nlb.py` converts the NWB files into the binary format the C code reads.

## Key references

1. B. M. Yu, J. P. Cunningham, G. Santhanam, S. I. Ryu, K. V. Shenoy, M. Sahani. Gaussian-process factor analysis for low-dimensional single-trial analysis of neural population activity. *J. Neurophysiol.* 102(1):614–635, 2009.
2. F. Pei et al. Neural Latents Benchmark '21. *NeurIPS Datasets and Benchmarks*, 2021.
3. C. E. Rasmussen, C. K. I. Williams. *Gaussian Processes for Machine Learning*. MIT Press, 2006.
4. C. M. Bishop. *Pattern Recognition and Machine Learning*. Springer, 2006.
5. J. Hartikainen, S. Särkkä. Kalman filtering and smoothing solutions to temporal Gaussian process regression models. *MLSP*, 2010.

The full reference list is in the proposal PDF and the final paper.
