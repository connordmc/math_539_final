"""
preprocess_nlb.py — turn NLB MC_Maze (NWB/HDF5) into the simple binary format
read by src/core/dataset.c. Doing this in Python keeps HDF5 out of the C code.

usage:
    python scripts/preprocess_nlb.py --nwb path/to/sub-Jenkins_ses-full_desc-train_behavior+ecephys.nwb \
        --out data/mc_maze.bin --bin-ms 20 --align move_onset_time --window -250 450

Dependencies: pip install nlb_tools pynwb numpy   (DANDI dataset 000128)

OUTLINE
  1. Load:
       from nlb_tools.nwb_interface import NWBDataset
       ds = NWBDataset(path)            # spikes at 1 ms in ds.data['spikes']
       ds.resample(bin_ms)              # sums counts into bin_ms bins
     (Or read the NWB units table directly with pynwb.)

  2. Choose neurons: use 'heldin' units only, or all of them. Write down the choice.

  3. Cut trials with a FIXED window around an alignment event, so every
     trial has the same T (this enables the shared-Sigma cache in C):
       trial_data = ds.make_trial_data(align_field='move_onset_time',
                                       align_range=(-250, 450))
     -> one (T x q) array per trial. Keep the trial id and condition id
        (trial_info['trial_type'] / 'trial_version').
     Drop trials with a failed outcome or NaNs.

  4. Write the binary (little-endian), matching dataset.h:
       f.write(b"GPFA")
       np.array([1, q, n_trials], dtype='<u4').tofile(f)
       np.array([bin_ms], dtype='<f8').tofile(f)
       for each trial:
           np.array([trial_id, T, condition], dtype='<u4').tofile(f)
           # C expects COLUMN-major q x T, i.e. bin by bin:
           Y_qT = counts_Tq.T                    # q x T
           np.asfortranarray(Y_qT).astype('<f8').ravel(order='F').tofile(f)

  5. Sanity print: q, n_trials, T, mean rate (Hz) per neuron, # of silent neurons.
     Also save a small .npz with the same arrays for the Elephant comparison.
"""


def main():
    # Fill in following the outline above (argparse -> load -> cut -> write).
    raise NotImplementedError("preprocess_nlb.py: skeleton only")


if __name__ == "__main__":
    main()
