#include "baselines.h"
#include "kernel.h"
#include "linalg.h"

#include <math.h>

void smooth_dataset(Arena *out, const Dataset *ds, f64 sigma_bins, Dataset *smoothed)
{
    // Step 1: w = kernel_gauss_smoother(scratch, sigma_bins, &half).
    // Step 2: For each trial, Ys = mat_push(out, q, T). For each neuron j and bin t:
    //           num = sum_{k=-half..half, 0<=t+k<T} w[k+half] * Y[j, t+k]
    //           den = sum of the same w's     (edge renormalisation)
    //           Ys[j,t] = num / den
    //         Loop order: the bin index is the column, so for cache
    //         friendliness loop t (outer) and k, and inside update all q
    //         neurons at once: Ys[:,t] += w * Y[:,t+k] (contiguous axpy).
    // Step 3: smoothed->trials[n].Y = Ys; copy the metadata.
    // Cost: O(q T (2 half + 1)) per trial. (An FFT is not worth it at these sizes.)
    // NOTE (non-causal): this kernel uses future bins too, just like the
    // GPFA smoother. Compare causal-vs-acausal fairly in kalman_eval.
}

Mat stack_bins(Arena *out, const Dataset *ds)
{
    Mat Y = {0};
    // Y = mat_push(out, q, total_bins); copy each trial's columns in order.
    // (Column-major means each trial is one contiguous memcpy.)
    return Y;
}

PCAModel pca_fit(Arena *out, Mat Yall, i32 p)
{
    PCAModel m = {0};
    // Step 1: mean = row means of Yall (q).
    // Step 2: S = (1/N) (Yall - mean)(Yall - mean)^T   (q x q).
    //         Centre in scratch, then one syrk-style product. Since Yall is
    //         q x N, use the transposed form, or gemm(Yc, NO_TRANS, Yc, TRANS).
    // Step 3: sym_eigen_jacobi(S, V, eigvals) -> descending order.
    // Step 4: W = first p columns of V.
    // Report: fraction of variance explained = sum(eig[0:p]) / sum(eig).
    return m;
}

Mat pca_project(Arena *out, const PCAModel *m, Mat Y)
{
    Mat X = {0};
    // X = W^T (Y - mean 1^T)     (p x T): one gemm with TRANS on W.
    return X;
}

FAModel fa_fit(Arena *out, Mat Yall, i32 p, i32 max_iters, f64 tol, f64 min_var_frac)
{
    FAModel m = {0};
    // Model: y = C x + d + eps, x ~ N(0, I_p), eps ~ N(0, R), R diagonal.
    // Bishop PRML §12.2.4.
    //
    // INIT
    // Step 1: d = sample mean; S = sample covariance (q x q).
    // Step 2: C = top-p PCA directions scaled by sqrt(eigval) (or random small).
    //         R = diag(S) (or diag(S - C C^T), floored).
    //         var_floor = min_var_frac * diag(S).
    //
    // EM (bins are i.i.d., so we can work with S alone and never loop over N!):
    // for it in 0..max_iters-1:
    //   Step 3 (E-step, shared by all bins since the posterior covariance does
    //           not depend on y):
    //     M      = I_p + C^T R^{-1} C                 (p x p)
    //     beta   = M^{-1} C^T R^{-1}                  (p x q)   E[x|y] = beta (y - d)
    //     Covx   = M^{-1}                             (p x p)   posterior covariance
    //   Step 4 (expected sufficient statistics, expressed through S):
    //     E[x (y-d)^T] averaged      = beta S                     (p x q)
    //     E[x x^T]     averaged      = Covx + beta S beta^T       (p x p)
    //   Step 5 (M-step):
    //     C = (S beta^T) (Covx + beta S beta^T)^{-1}
    //     R = diag( S - C beta S ), floored at var_floor
    //   Step 6: loglik = -N/2 ( q log 2pi + log|CC^T + R| + tr((CC^T+R)^{-1} S) )
    //           Use Woodbury and the determinant lemma so only p x p matrices
    //           are inverted:
    //             (CC^T+R)^{-1} = R^{-1} - R^{-1} C M^{-1} C^T R^{-1}
    //             log|CC^T+R|   = log|R| + log|M|
    //           Stop when the relative change < tol.
    //
    // CONNECTION: Steps 3-5 are EXACTLY the GPFA E/M-steps with Kbar = I.
    // tests/test_fa_limit.c checks this numerically, and the problem set
    // proves it.
    return m;
}

Mat fa_project(Arena *out, const FAModel *m, Mat Y)
{
    Mat X = {0};
    // beta = (I + C^T R^{-1} C)^{-1} C^T R^{-1}  (p x q); X = beta (Y - d 1^T).
    // (Smooth+FA baseline: call this on the SMOOTHED trials.)
    return X;
}

f64 fa_loglik(const FAModel *m, Mat Y)
{
    // Sum over columns of log N(y_t; d, CC^T + R), computed with the
    // Woodbury/determinant-lemma forms from fa_fit Step 6 (never q x q inverses).
    return 0.0;
}
