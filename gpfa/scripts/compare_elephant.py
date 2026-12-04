"""
compare_elephant.py — validate the C implementation against Elephant's GPFA
(elephant.gpfa.GPFA) on the SAME binned data.

usage:
    python scripts/compare_elephant.py --data data/mc_maze.npz \
        --params results/run1/params.bin --p 8 --bin-ms 20

OUTLINE
  1. Load the binned trials from the .npz written by preprocess_nlb.py.
     Elephant expects neo.SpikeTrain lists. Either rebuild spike trains from
     the counts (place k spikes in each bin), or call its lower-level
     functions (elephant.gpfa.gpfa_core.em / fit) directly with
     seqs = [{'T': T, 'y': Y_qT}] arrays, which skips the binning step and
     guarantees identical inputs. The second option is better.

  2. Use matching settings: x_dim = p, bin_size, em_max_iters, the same
     sqrt transform, and the same min-rate neuron filtering. NOTE: Elephant
     gives everything in BINS internally (gamma = (bin_width / tau)^2): convert
     to compare tau.

  3. Read the C model's params.bin (format in src/core/io.h) with np.fromfile.

  4. Compare:
       - learned tau (sorted): should agree within a few %
       - principal angles between the C subspaces (scipy.linalg.subspace_angles)
       - log-likelihood curves over EM iterations (same init => close curves)
       - d and R (directly comparable, since they are not rotation-ambiguous)
       - orthonormalized latents on a few trials, as an overlay plot
     Differences in init (Elephant's FA init vs yours) will cause small
     differences. To get an exact comparison, initialise both from the SAME FA
     params (export Elephant's init and load it in C, or vice versa).
"""


def main():
    raise NotImplementedError("compare_elephant.py: skeleton only")


if __name__ == "__main__":
    main()
