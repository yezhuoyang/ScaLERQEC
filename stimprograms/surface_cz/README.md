# Rotated surface codes with CZ and H gates

Circuits of György P. Gehér, Ophelia Crawford and Earl T. Campbell, "Tangling schedules eases hardware connectivity requirements for quantum error
correction", [arXiv:2307.10147](https://arxiv.org/abs/2307.10147), from their data on Zenodo,
[10.5281/zenodo.8391674](https://doi.org/10.5281/zenodo.8391674), under the licence
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Only the names of the files are new. `X_h5_w3_p0.001.stim` was
`default_q_mem_circuit_mX_xd3_zd5_nr2_noisy.stim`: the memory of the logical X, a patch of height 5 and width 3, two rounds, and noise of the strength p = 0.001.

The programs of [reproductions/s2307_10147.py](../../reproductions/s2307_10147.py) are these circuits with X and Z exchanged. A test puts the detectors of the
authors on our programs: every error flips the same ones with the same probability, and the two logical operators differ only by detectors.
