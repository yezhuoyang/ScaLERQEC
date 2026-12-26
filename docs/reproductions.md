# Published results, measured again

ScaLERQEC measures 1733 published numbers from 51 papers again. Every paper has one script in
[reproductions/](../reproductions). It builds the circuits, noise models and decoders with the public interface, so it also is an
example of how to write them. The published numbers and where they are from are in
[reproductions/published/](../reproductions/published), and what ScaLERQEC finds is in
[reproductions/results/](../reproductions/results).

    python reproductions/run.py                 # all papers and their verdicts
    python reproductions/run.py 2204.13834      # measure what has no result yet, and compare

**The verdicts follow from the numbers** ([compare.py](../reproductions/compare.py)):

* **reproduced**: the differences are no larger than chance explains (neither their sum of squares, nor the largest one, nor the
  average ratio has a probability below 0.001), and the comparison is sharp enough: this ratio is known to 20 % or better.
* **reproduced within x %**: the script says why a small difference is expected, such as another version of the decoder. No
  point differs by more than x % and what chance explains.
* **not reproduced**: every other difference.
* **too weak**: the numbers cannot tell.

**Not everything agrees.** About 50 more curves, from 30 papers, do not agree so far: nearly half of them by less than 10 %, a quarter by 10 to 35 %,
and the others by more, up to a factor of 4.
Such a difference has many possible reasons: a decoder that is not public, a setting that the paper does not mention, our reading of the
text, or a mistake on either side. These comparisons are not in the table until the reason is known.

This table is written by `python reproductions/run.py --report`.

| paper | curve or table | points | published values | ours / published, with 95 % interval | verdict |
|---|---|---|---|---|---|
| **[1108.5738](../reproductions/s1108_5738.py)** | **Fault-tolerant quantum computing with color codes**, A. J. Landahl, J. T. Anderson, P. R. Rice, arXiv:1108.5738 (2011) | | | | |
| | Perfect syndromes, exact polynomials | 24 | 5.7e-09 to 0.19 | 1.000 (1.000 to 1.000) | reproduced |
| | Perfect syndromes, d = 9 | 3 | 0.13 to 0.16 | 0.985 (0.964 to 1.007) | reproduced |
| | Noisy syndromes, d rounds | 12 | 0.056 to 0.19 | 0.988 (0.957 to 1.021) | reproduced |
| **[1308.6270](../reproductions/s1308_6270.py)** | **Simulation of rare events in quantum error correction**, S. Bravyi, A. Vargo, Phys. Rev. A 88, 062308 (2013) | | | | |
| | Perfect syndromes, paths | 16 | 5.3e-18 to 0.058 | 0.971 (0.936 to 1.006) | reproduced |
| | Perfect syndromes, loops | 16 | 2.6e-19 to 0.0077 | 1.008 (0.963 to 1.055) | reproduced |
| | Noisy syndromes, paths | 12 | 3.5e-18 to 0.0043 | 1.021 (0.979 to 1.065) | reproduced |
| | Noisy syndromes, loops | 12 | 2.9e-20 to 0.00031 | 1.029 (0.961 to 1.100) | reproduced |
| **[1904.02703](../reproductions/s1904_02703.py)** | **Degenerate quantum LDPC codes with good finite length performance**, P. Panteleev, G. Kalachev, Quantum 5, 585 (2021) | | | | |
| | BP alone | 25 | 3.6e-05 to 0.71 | 1.024 (0.971 to 1.080) | reproduced |
| | BP-OSD-0 | 14 | 5.2e-06 to 0.7 | 1.037 (0.947 to 1.135) | reproduced |
| | [[882,48,16]], order of the OSD | 15 | 0.00057 to 0.21 | 0.947 (0.870 to 1.031) | reproduced |
| | Codes with 180, 900 and 1922 qubits, BP-OSD-10 | 12 | 3.5e-05 to 0.22 | 0.991 (0.911 to 1.079) | reproduced |
| **[1905.06903](../reproductions/s1905_06903.py)** | **Magic state distillation: not as costly as you think**, D. Litinski, Quantum 3, 205 (2019) | | | | |
| | Perfect logical gates | 3 | 1e-11 to 5.5e-08 | 1.000 (1.000 to 1.000) | reproduced |
| | 15-to-1 with small patches | 5 | 1.9e-11 to 4.5e-08 | 1.000 (0.995 to 1.005) | reproduced |
| | Two levels | 15 | 6.3e-25 to 5.7e-09 | 1.000 (0.997 to 1.004) | reproduced |
| **[2005.07016](../reproductions/s2005_07016.py)** | **Decoding across the quantum LDPC code landscape**, J. Roffe, D. R. White, S. Burton, E. T. Campbell, Phys. Rev. Research 2, 043423 (2020) | | | | |
| | Toric codes, BP+OSD-CS | 15 | 3.3e-05 to 0.35 | 1.001 (0.980 to 1.023) | reproduced |
| | Random codes, BP+OSD-CS | 15 | 0.00083 to 0.94 | 1.007 (0.991 to 1.023) | reproduced |
| | Semi-topological codes, BP+OSD-CS | 14 | 0.00033 to 0.48 | 0.990 (0.969 to 1.013) | reproduced |
| | Toric code, BP+OSD-E | 5 | 0.0088 to 0.26 | 0.976 (0.938 to 1.016) | reproduced |
| | BP alone | 16 | 0.021 to 0.92 | 0.998 (0.981 to 1.014) | reproduced |
| **[2009.07851](../reproductions/s2009_07851.py)** | **The XZZX surface code**, J. P. Bonilla Ataides, D. K. Tuckett, S. D. Bartlett, S. T. Flammia, B. J. Brown, Nature Communications 12, 2172 (2021) | | | | |
| | L x (L + 1), bias 300 | 15 | 0.00047 to 0.013 | 1.004 (0.985 to 1.024) | reproduced |
| | Noisy syndromes, L x L | 24 | 0.034 to 0.7 | 0.994 (0.982 to 1.006) | reproduced |
| **[2010.09626](../reproductions/s2010_09626.py)** | **Subsystem codes with high thresholds by gauge fixing and reduced qubit overhead**, O. Higgott, N. P. Breuckmann, Phys. Rev. X 11, 031039 (2021) | | | | |
| | Small toric codes, many copies | 20 | 0.0075 to 0.87 | 1.002 (0.991 to 1.013) | reproduced |
| | Large toric codes near the threshold | 18 | 0.055 to 0.7 | 0.992 (0.972 to 1.012) | reproduced |
| | Threshold of ZX | 1 | 0.0067 to 0.0067 | 0.984 (0.919 to 1.053) | reproduced |
| **[2105.13082](../reproductions/s2105_13082.py)** | **PyMatching: A Python package for decoding quantum codes with minimum-weight perfect matching**, O. Higgott, ACM Trans. Quantum Comput. 3, 16 (2022) | | | | |
| | Failures, perfect syndromes | 1 | 0.19 to 0.19 | 1.004 (0.997 to 1.012) | reproduced |
| | Failures, noisy syndromes | 1 | 0.069 to 0.069 | 1.016 (1.001 to 1.031) | reproduced |
| | Threshold, perfect syndromes | 1 | 0.1 to 0.1 | 1.001 (0.999 to 1.004) | reproduced |
| | Threshold, noisy syndromes | 1 | 0.029 to 0.029 | 0.998 (0.990 to 1.007) | reproduced |
| **[2108.10457](../reproductions/s2108_10457.py)** | **A fault-tolerant honeycomb memory**, C. Gidney, M. Newman, A. Fowler, M. Broughton, Quantum 5, 605 (2021) | | | | |
| | Honeycomb code, EM3, matching | 18 | 5.8e-06 to 0.056 | 1.000 (0.980 to 1.022) | reproduced |
| | Honeycomb code, SD6, matching | 16 | 2.1e-06 to 0.051 | 1.016 (0.995 to 1.038) | reproduced |
| | Honeycomb code, SI1000, matching | 16 | 8.8e-06 to 0.053 | 1.025 (1.002 to 1.048) | reproduced |
| | Surface code, SD6 and SI1000, matching | 32 | 6.3e-06 to 0.015 | 0.997 (0.983 to 1.012) | reproduced |
| | Both codes, correlated matching | 10 | 0.00012 to 0.0014 | 1.052 (1.024 to 1.080) | reproduced within 25 % |
| **[2109.14609](../reproductions/s2109_14609.py)** | **Constant-overhead quantum error correction with thin planar connectivity**, M. A. Tremblay, N. Delfosse, M. E. Beverland, Phys. Rev. Lett. 129, 050504 (2022) | | | | |
| | Hypergraph product codes | 14 | 0.0016 to 0.15 | 1.000 (0.939 to 1.065) | reproduced within 25 % |
| **[2201.03540](../reproductions/s2201_03540.py)** | **Erasure conversion for fault-tolerant quantum computing in alkaline earth Rydberg atom arrays**, Y. Wu, S. Kolkowitz, S. Puri, J. D. Thompson, Nat. Commun. 13, 4657 (2022) | | | | |
| | Only erasures, d = 5 | 12 | 1.1e-06 to 0.3 | 1.033 (0.980 to 1.088) | reproduced |
| | 98 % erasures | 17 | 1.5e-06 to 0.27 | 0.954 (0.911 to 1.000) | reproduced |
| **[2202.11845](../reproductions/s2202_11845.py)** | **Benchmarking the planar honeycomb code**, C. Gidney, M. Newman, M. McEwen, Quantum 6, 813 (2022) | | | | |
| | EM3, matching | 22 | 9.6e-07 to 0.034 | 1.001 (0.981 to 1.022) | reproduced |
| **[2203.04948](../reproductions/s2203_04948.py)** | **Improved decoding of circuit noise and fragile boundaries of tailored surface codes**, O. Higgott, T. C. Bohdanowicz, A. Kubica, S. T. Flammia, E. T. Campbell, Phys. Rev. X 13, 031007 (2023) | | | | |
| | Surface code, matching | 12 | 0.021 to 0.098 | 0.992 (0.983 to 1.002) | reproduced |
| | Surface code, belief-matching | 6 | 0.031 to 0.076 | 1.067 (1.014 to 1.122) | reproduced |
| | XY code, belief-matching | 7 | 0.0015 to 0.15 | 1.045 (0.990 to 1.102) | reproduced |
| **[2204.13834](../reproductions/s2204_13834.py)** | **Stability experiments: the overlooked dual of memory experiments**, C. Gidney, Quantum 6, 786 (2022) | | | | |
| | Memory experiment | 18 | 7.3e-05 to 0.27 | 0.988 (0.969 to 1.007) | reproduced within 20 % |
| | Different noise for measurements and gates | 16 | 1.9e-06 to 0.5 | 0.976 (0.955 to 0.997) | reproduced within 20 % |
| **[2206.12780](../reproductions/s2206_12780.py)** | **A pair measurement surface code on pentagons**, C. Gidney, Quantum 7, 1156 (2023) | | | | |
| | Pair measurements on pentagons, correlated matching | 22 | 0.0001 to 0.059 | 1.008 (0.993 to 1.023) | reproduced |
| **[2302.02192](../reproductions/s2302_02192.py)** | **Relaxing hardware requirements for surface code circuits using time-dynamics**, M. McEwen, D. Bacon, C. Gidney, Quantum 7, 1172 (2023) | | | | |
| | Square grid | 24 | 8.5e-05 to 0.27 | 1.034 (1.013 to 1.056) | reproduced within 20 % |
| | Hexagonal grid | 24 | 9e-05 to 0.34 | 0.994 (0.974 to 1.014) | reproduced |
| **[2302.07395](../reproductions/s2302_07395.py)** | **Inplace access to the surface code Y basis**, C. Gidney, Quantum 8, 1310 (2024) | | | | |
| | Memory of logical X and Z | 14 | 1.8e-05 to 0.029 | 1.018 (0.990 to 1.048) | reproduced |
| | Three rounds between perfect measurements | 18 | 1.8e-05 to 0.033 | 1.038 (1.012 to 1.064) | reproduced within 20 % |
| | Memory of logical Y, with the published circuits | 14 | 4.2e-05 to 0.089 | 1.016 (0.988 to 1.045) | reproduced |
| **[2302.12292](../reproductions/s2302_12292.py)** | **Cleaner magic states with hook injection**, C. Gidney, arXiv (2023) | | | | |
| | Error rate of an injected state | 11 | 4.4e-05 to 0.0039 | 1.006 (0.964 to 1.049) | reproduced |
| | Share of the shots that are kept | 11 | 0.25 to 0.88 | 1.000 (0.999 to 1.001) | reproduced |
| **[2303.15933](../reproductions/s2303_15933.py)** | **Sparse Blossom: correcting a million errors per core second with minimum-weight matching**, O. Higgott, C. Gidney, Quantum 9, 1600 (2025) | | | | |
| | Threshold | 1 | 0.0071 to 0.0071 | 1.002 (0.991 to 1.013) | reproduced |
| **[2307.10147](../reproductions/s2307_10147.py)** | **Tangling schedules eases hardware connectivity requirements for quantum error correction**, G. P. Geher, O. Crawford, E. T. Campbell, PRX Quantum 5, 010348 (2024) | | | | |
| | Rotated surface code | 14 | 2.6e-07 to 0.0012 | 1.005 (0.976 to 1.035) | reproduced |
| | Tangled surface code | 14 | 3.6e-07 to 0.0026 | 0.875 (0.785 to 0.975) | reproduced |
| **[2308.03750](../reproductions/s2308_03750.py)** | **Constructions and performance of hyperbolic and semi-hyperbolic Floquet codes**, O. Higgott, N. P. Breuckmann, PRX Quantum 5, 040327 (2024) | | | | |
| | Bolza surface, EM3 and SD6, 16 rounds | 10 | 0.0022 to 0.93 | 0.991 (0.973 to 1.009) | reproduced |
| | 32 patches of the planar honeycomb code, EM3 | 9 | 0.0023 to 0.58 | 1.029 (1.002 to 1.056) | reproduced |
| **[2308.07915](../reproductions/s2308_07915.py)** | **High-threshold and low-overhead fault-tolerant quantum memory**, S. Bravyi, A. W. Cross, J. M. Gambetta, D. Maslov, P. Rall, T. J. Yoder, Nature 627, 778 (2024) | | | | |
| | [[72,12,6]] | 7 | 7.8e-06 to 0.068 | 0.989 (0.911 to 1.073) | reproduced |
| | [[90,8,10]] | 6 | 5.1e-06 to 0.064 | 0.988 (0.894 to 1.092) | reproduced |
| | [[108,8,10]] | 6 | 3.1e-06 to 0.058 | 0.976 (0.877 to 1.086) | reproduced |
| | [[144,12,12]] | 5 | 2e-05 to 0.053 | 0.977 (0.860 to 1.110) | reproduced |
| **[2308.08648](../reproductions/s2308_08648.py)** | **Constant-Overhead Fault-Tolerant Quantum Computation with Reconfigurable Atom Arrays**, Q. Xu, J. P. Bonilla Ataides, C. A. Pattison, N. Raveendran, D. Bluvstein, J. Wurtz, B. Vasic, M. D. Lukin, L. Jiang, H. Zhou, Nat. Phys. 20, 1084 (2024) | | | | |
| | Hypergraph product codes | 8 | 0.0043 to 0.13 | 1.015 (0.914 to 1.126) | reproduced |
| **[2312.04522](../reproductions/s2312_04522.py)** | **Yoked surface codes**, C. Gidney, M. Newman, P. Brooks, C. Jones, Nature Communications 16, 4498 (2025) | | | | |
| | Patches with and without yokes, plain matching | 13 | 0.00028 to 0.068 | 0.994 (0.962 to 1.027) | reproduced |
| | Logical errors of one patch, plain matching | 9 | 1.2e-05 to 0.0084 | 1.032 (1.005 to 1.060) | reproduced |
| | Matching with correlations | 10 | 2.6e-05 to 0.017 | 1.053 (1.011 to 1.098) | reproduced |
| **[2312.08813](../reproductions/s2312_08813.py)** | **New circuits for an open source color code**, C. Gidney, C. Jones, arXiv:2312.08813 (2023) | | | | |
| | Surface code with circuit noise, plain matching | 10 | 4.3e-06 to 0.0072 | 1.006 (0.977 to 1.035) | reproduced |
| | Surface code with circuit noise, matching with correlations | 8 | 6.4e-06 to 0.0072 | 1.029 (0.985 to 1.075) | reproduced within 10 % |
| | Surface code and repetition code with noisy checks | 9 | 1e-06 to 0.051 | 0.966 (0.935 to 0.998) | reproduced |
| | Toric color code with fewer checks, plain matching | 3 | 0.00017 to 0.15 | 1.001 (0.933 to 1.074) | reproduced |
| **[2312.11605](../reproductions/s2312_11605.py)** | **Error-corrected Hadamard gate simulated at the circuit level**, G. P. Geher, C. McLauchlan, E. T. Campbell, A. E. Moylett, O. Crawford, Quantum 8, 1394 (2024) | | | | |
| | Quantum memory | 11 | 5.2e-06 to 0.27 | 1.000 (0.995 to 1.006) | reproduced |
| | Logical Hadamard gate | 14 | 4.3e-06 to 0.31 | 0.996 (0.991 to 1.001) | reproduced |
| **[2403.03272](../reproductions/s2403_03272.py)** | **Correlated decoding of logical algorithms with transversal gates**, M. Cain, C. Zhao, H. Zhou, N. Meister, J. P. Bonilla Ataides, A. Jaffe, D. Bluvstein, M. D. Lukin, Phys. Rev. Lett. 133, 240602 (2024) | | | | |
| | A CNOT, each block decoded by itself | 21 | 0.011 to 0.26 | 1.028 (1.020 to 1.036) | reproduced within 5 % |
| | A CNOT, the most likely errors of both blocks | 24 | 0.0087 to 0.32 | 0.992 (0.982 to 1.001) | reproduced |
| **[2403.18901](../reproductions/s2403_18901.py)** | **Toward low-latency iterative decoding of QLDPC codes under circuit-level noise**, A. Gong, S. Cammerer, J. M. Renes, arXiv:2403.18901 (2024) | | | | |
| | Circuit noise, all rounds at once | 15 | 0.00012 to 0.081 | 0.994 (0.961 to 1.029) | reproduced |
| | Circuit noise, sliding windows | 15 | 0.00014 to 0.12 | 0.953 (0.916 to 0.991) | reproduced |
| | Errors of data qubits | 40 | 8.2e-05 to 0.25 | 0.988 (0.966 to 1.010) | reproduced |
| **[2404.07482](../reproductions/s2404_07482.py)** | **Color code decoder with improved scaling for correcting circuit-level noise**, S.-H. Lee, A. Li, S. D. Bartlett, Quantum 9, 1609 (2025) | | | | |
| | Bit flips | 15 | 8.3e-07 to 0.17 | 1.001 (0.996 to 1.006) | reproduced |
| | Circuit noise near the threshold | 12 | 0.24 to 0.91 | 1.001 (0.998 to 1.003) | reproduced |
| | Circuit noise, seven rounds | 2 | 0.00072 to 0.00072 | 1.029 (0.987 to 1.073) | reproduced |
| | Circuit noise, 4 d rounds | 17 | 3.3e-10 to 0.0079 | 1.009 (0.975 to 1.045) | reproduced |
| **[2405.05337](../reproductions/s2405_05337.py)** | **Characterization of errors in a CNOT between surface code patches**, B. Domokos, A. Marton, J. K. Asboth, Quantum 8, 1577 (2024) | | | | |
| | ZZ measurement by lattice surgery | 5 | 2e-06 to 0.0033 | 0.809 (0.706 to 0.926) | reproduced |
| | ZZ measurement, patches at a distance | 4 | 0.00021 to 0.0069 | 0.905 (0.787 to 1.041) | reproduced |
| **[2406.14445](../reproductions/s2406_14445.py)** | **High-threshold, low-overhead and single-shot decodable fault-tolerant quantum memory**, T. R. Scruby, T. Hillmann, J. Roffe, arXiv:2406.14445 (2024) | | | | |
| | Logical error rate against p, basis Z | 8 | 0.00056 to 0.57 | 0.989 (0.923 to 1.060) | reproduced |
| | Failures against the number of rounds | 6 | 0.001 to 0.014 | 0.958 (0.850 to 1.080) | reproduced |
| **[2406.18655](../reproductions/s2406_18655.py)** | **Localized statistics decoding for quantum low-density parity-check codes**, T. Hillmann, L. Berent, A. O. Quintavalle, J. Eisert, R. Wille, J. Roffe, Nature Communications 16 (2025) | | | | |
| | Bicycle codes, BP+LSD, main figure | 20 | 3.9e-05 to 0.37 | 0.998 (0.952 to 1.047) | reproduced |
| | Bicycle codes, BP+LSD, 30 iterations | 15 | 0.00024 to 0.37 | 1.015 (0.976 to 1.055) | reproduced |
| | Surface code, BP+OSD | 15 | 0.00044 to 0.26 | 0.975 (0.934 to 1.019) | reproduced |
| | Surface code, BP+LSD | 15 | 0.00042 to 0.27 | 0.972 (0.931 to 1.016) | reproduced |
| | [[882,48,16]], one layer of noise | 19 | 0.0014 to 0.79 | 0.971 (0.940 to 1.003) | reproduced |
| **[2406.19151](../reproductions/s2406_19151.py)** | **Multivariate bicycle codes**, L. Voss, S. J. Xian, T. Haug, K. Bharti, Phys. Rev. A 111 (2025) | | | | |
| | Seven codes, errors of data qubits | 31 | 4.9e-06 to 0.46 | 0.995 (0.954 to 1.038) | reproduced |
| | Pseudo-thresholds of 14 codes | 14 | 0.023 to 0.1 | 1.054 (0.991 to 1.122) | reproduced |
| **[2407.13826](../reproductions/s2407_13826.py)** | **Designing fault-tolerant circuits using detector error models**, P.-J. H. S. Derks, A. Townsend-Teague, A. G. Burchards, J. Eisert, Quantum 9, 1905 (2025) | | | | |
| | Memory, noisy measurements | 18 | 0.00018 to 0.024 | 0.998 (0.979 to 1.018) | reproduced |
| | Stability, noisy measurements | 18 | 7.5e-05 to 0.048 | 1.005 (0.985 to 1.026) | reproduced |
| | SI1000 noise | 12 | 9.5e-05 to 0.0072 | 1.010 (0.986 to 1.035) | reproduced |
| **[2407.16336](../reproductions/s2407_16336.py)** | **Lowering connectivity requirements for bivariate bicycle codes using morphing circuits**, M. H. Shaw, B. M. Terhal, Phys. Rev. Lett. 134, 090602 (2025) | | | | |
| | End-cycle code [[72,12,6]] | 8 | 1.1e-05 to 0.078 | 0.925 (0.802 to 1.067) | reproduced |
| | End-cycle code [[54,8,8]] | 4 | 5.9e-05 to 0.082 | 0.869 (0.743 to 1.017) | reproduced |
| | Reversed circuits | 9 | 8.8e-05 to 0.095 | 0.878 (0.783 to 0.983) | reproduced |
| **[2407.18490](../reproductions/s2407_18490.py)** | **Fast and Parallelizable Logical Computation with Homological Product Codes**, Q. Xu, H. Zhou, G. Zheng, D. Bluvstein, J. P. Bonilla Ataides, M. D. Lukin, L. Jiang, Phys. Rev. X 15, 021065 (2025) | | | | |
| | Number of logical qubits | 4 | 9 to 25 | 1.000 (0.999 to 1.001) | reproduced |
| | Distance | 4 | 4 to 9 | 1.000 (0.999 to 1.001) | reproduced |
| | Logical translations | 4 | 9 to 25 | 1.000 (0.999 to 1.001) | reproduced |
| **[2408.00758](../reproductions/s2408_00758.py)** | **To reset, or not to reset -- that is the question**, G. P. Geher, M. Jastrzebski, E. T. Campbell, O. Crawford, arXiv:2408.00758 (2024) | | | | |
| | Quantum memory | 15 | 0.00056 to 0.5 | 1.001 (0.986 to 1.016) | reproduced |
| | Stability experiment | 15 | 7e-09 to 0.22 | 0.981 (0.966 to 0.996) | reproduced |
| **[2409.17595](../reproductions/s2409_17595.py)** | **Magic state cultivation: growing T states as cheap as CNOT gates**, C. Gidney, N. Shutty, C. Jones, arXiv:2409.17595 (2024) | | | | |
| | Cultivation at distance 3, states S and Z | 11 | 4e-08 to 0.00067 | 0.990 (0.957 to 1.024) | reproduced |
| | Cultivation at distance 3, state T | 6 | 9.7e-07 to 0.00091 | 0.981 (0.934 to 1.030) | reproduced |
| | The circuits of the authors, distance 3 and 5, state S | 9 | 3.5e-10 to 4.8e-06 | 0.998 (0.974 to 1.022) | reproduced |
| | Idling surface code | 2 | 1.5e-07 to 6.2e-06 | 0.915 (0.832 to 1.006) | reproduced |
| **[2412.01391](../reproductions/s2412_01391.py)** | **Transversal logical Clifford gates on rotated surface codes with reconfigurable neutral atom arrays**, Z. Chen, M. Chen, C. Lu, J. Pan, arXiv (2024) | | | | |
| | Two S gates with rounds of checks before, between and after them | 15 | 1.7e-07 to 0.032 | 1.024 (0.994 to 1.055) | reproduced |
| | Two S gates near the start and the end | 6 | 1.6e-06 to 0.0095 | 1.027 (0.976 to 1.081) | reproduced |
| | The memory with as many rounds | 9 | 1.1e-07 to 0.019 | 0.991 (0.953 to 1.031) | reproduced |
| **[2502.07150](../reproductions/s2502_07150.py)** | **Computing Efficiently in QLDPC Codes**, A. J. Malcolm, A. N. Glaudell, P. Fuentes, D. Chandra, A. Schotte, C. DeLisle, R. Haenel, A. Ebrahimi, J. Roffe, and others, Nat. Commun. 17, 7286 (2026) | | | | |
| | [[49,9,4]], windows of two rounds | 8 | 0.00023 to 0.38 | 0.775 (0.738 to 0.814) | reproduced within 25 % |
| | [[49,9,4]], windows of two, three and four rounds | 18 | 3.3e-05 to 0.39 | 0.785 (0.759 to 0.813) | reproduced within 25 % |
| | [[225,16,8]], windows of two, three and four rounds | 10 | 9.7e-06 to 0.37 | 0.787 (0.743 to 0.834) | reproduced within 25 % |
| | Nine surface codes of distance 3 | 11 | 2.2e-05 to 0.17 | 0.993 (0.977 to 1.010) | reproduced |
| | [[49,9,4]], windows of two rounds, BP+LSD | 8 | 0.00023 to 0.38 | 1.265 (1.171 to 1.366) | reproduced within 25 % |
| **[2503.10988](../reproductions/s2503_10988.py)** | **Tesseract: a search-based decoder for quantum error correction**, L. Aghababaie Beni, O. Higgott, N. Shutty, arXiv:2503.10988 (2025) | | | | |
| | Bicycle codes, BP+OSD | 17 | 0.00011 to 0.76 | 1.009 (0.957 to 1.064) | reproduced |
| **[2505.13587](../reproductions/s2505_13587.py)** | **Fast correlated decoding of transversal logical algorithms**, M. Cain, D. Bluvstein, C. Zhao, S. Gu, N. Maskara, M. Kalinowski, A. A. Geim, A. Kubica, M. D. Lukin, H. Zhou, arXiv (2025) | | | | |
| | Ten logical qubits, 14 layers of random gates | 16 | 3.8e-05 to 0.073 | 0.996 (0.973 to 1.020) | reproduced |
| **[2505.13599](../reproductions/s2505_13599.py)** | **Decoding across Transversal Clifford Gates in the Surface Code**, M. Serra-Peralta, M. H. Shaw, B. M. Terhal, PRX Quantum 7, 010335 (2026) | | | | |
| | Repeated transversal gates, phenomenological noise | 24 | 0.00016 to 0.1 | 0.994 (0.988 to 1.000) | reproduced |
| | Repeated transversal gates, SI1000 | 18 | 1.9e-07 to 0.031 | 1.002 (0.994 to 1.010) | reproduced |
| **[2505.23567](../reproductions/s2505_23567.py)** | **Scalable decoding protocols for fast transversal logic in the surface code**, M. L. Turner, E. T. Campbell, O. Crawford, N. I. Gillespie, J. Camps, arXiv (2025) | | | | |
| | 32 layers of random Clifford gates on four blocks | 12 | 0.00013 to 0.11 | 0.991 (0.970 to 1.011) | reproduced |
| **[2510.06159](../reproductions/s2510_06159.py)** | **Batched high-rate logical operations for quantum LDPC codes**, Q. Xu, H. Zhou, D. Bluvstein, M. Cain, M. Kalinowski, J. Preskill, M. D. Lukin, N. Maskara, arXiv:2510.06159 | | | | |
| | Self-dual codes [[42,6,6]] and [[66,6,8]] | 10 | 3.6e-06 to 0.02 | 1.048 (0.990 to 1.110) | reproduced |
| **[2511.15177](../reproductions/s2511_15177.py)** | **Fail fast: techniques to probe rare events in quantum error correction**, M. E. Beverland, M. Carroll, A. W. Cross, T. J. Yoder, arXiv:2511.15177 (2025) | | | | |
| | Toric codes, bit flips, P(p) | 27 | 3.6e-06 to 0.5 | 0.994 (0.985 to 1.003) | reproduced |
| | Toric codes, bit flips, f(w) | 27 | 0.00018 to 0.76 | 0.996 (0.990 to 1.001) | reproduced |
| | Surface codes, circuit noise, P(p) | 16 | 9.6e-06 to 0.27 | 0.881 (0.850 to 0.914) | reproduced within 15 % |
| | Surface codes, circuit noise, f(w) | 18 | 0.00023 to 0.49 | 0.971 (0.955 to 0.988) | reproduced within 15 % |
| | Sets of d/2 faults that cannot be corrected | 5 | 24 to 3.8e+08 | 0.992 (0.991 to 0.993) | reproduced within 6 % |
| **[2603.01628](../reproductions/s2603_01628.py)** | **No More Hooks in the Surface Code: Distance-Preserving Syndrome Extraction for Arbitrary Layouts at Minimum Depth**, Y. Hirai, S. Ikari, Y. Ueno, Y. Suzuki, arXiv (2026) | | | | |
| | Logical XX measurement, normal order of the gates | 9 | 9.5e-08 to 0.067 | 1.029 (1.006 to 1.053) | reproduced |
| | Logical XX measurement, alternating order of the gates | 9 | 9.2e-09 to 0.061 | 1.005 (0.983 to 1.028) | reproduced |
| | The same with SI1000 noise, normal order | 7 | 1.3e-06 to 0.0038 | 0.988 (0.959 to 1.019) | reproduced |
| | The same with SI1000 noise, alternating order | 7 | 3.2e-07 to 0.0031 | 1.015 (0.985 to 1.046) | reproduced |
| **[2604.21472](../reproductions/s2604_21472.py)** | **LightStim: A Framework for QEC Protocol Evaluation and Prototyping with Automated DEM Construction**, X. Fang, M. Wang, Y. Wu, S. Prabhu, D. Tullsen, N. R. Miniskar, F. Mueller, T. Humble, Y. Ding, arXiv (2026) | | | | |
| | Memory of the surface code that is not rotated | 12 | 3.8e-06 to 0.0033 | 1.008 (0.950 to 1.070) | reproduced |
| | Injection with post-selection | 24 | 0.0018 to 0.022 | 1.010 (0.981 to 1.039) | reproduced |
| | Injection, share of the shots that are kept | 24 | 0.035 to 0.9 | 1.000 (0.998 to 1.002) | reproduced |
| **[2607.28795](../reproductions/s2607_28795.py)** | **High-rate qLDPC processors**, A. Bhardwaj, M. Ma, N. Meister, R. King, D. Bluvstein, J. Preskill, M. Cain, Q. Xu, H.-Y. Huang, arXiv:2607.28795 | | | | |
| | Mitten code [[150,30,10]] | 3 | 0.0059 to 0.083 | 0.908 (0.775 to 1.063) | reproduced |
| **[2609.18922](../reproductions/s2609_18922.py)** | **Exact logical error rates for magic state cultivation**, K. H. Wan, A. Zapirain, arXiv:2609.18922 (2026) | | | | |
| | Cultivation with T gates, distance 3 | 7 | 1.6e-07 to 0.00087 | 1.000 (1.000 to 1.000) | reproduced |
| | Cultivation with T gates, distance 5 | 5 | 2.8e-10 to 5.2e-08 | 0.999 (0.986 to 1.013) | reproduced |
| **[quant-ph/0207088](../reproductions/squant_ph_0207088.py)** | **Confinement-Higgs transition in a disordered gauge theory and the accuracy threshold for quantum memory**, C. Wang, J. Harrington, J. Preskill, Ann. Phys. 303, 31 (2003) | | | | |
| | Perfect syndromes, even L | 18 | 0.21 to 0.34 | 1.003 (0.998 to 1.008) | reproduced |
| | Perfect syndromes, odd L | 18 | 0.2 to 0.32 | 0.999 (0.994 to 1.004) | reproduced |
| | Noisy syndromes, periodic time | 11 | 0.11 to 0.21 | 1.005 (0.995 to 1.015) | reproduced |

## Notes

**1905.06903.** The logical error rates of the patches are those that the paper assumes

**2105.13082.** The paper varies the number of neighbours in local matching, which PyMatching no longer has; compared is the limit of many neighbours.

**2108.10457.** Both codes, correlated matching: The decoder of the paper is not public. PyMatching with correlations uses the same idea, but not the same rules.

**2109.14609.** Hypergraph product codes: The matrices of the authors are not published. In a test with five random codes [[625,25]], the rates differ by up to 30 %.

**2204.13834.** Memory experiment: The paper used an internal decoder of Google, matching with correlations. The matching with correlations in PyMatching is another implementation of this idea. Different noise for measurements and gates: The paper used an internal decoder of Google, matching with correlations. The matching with correlations in PyMatching is another implementation of this idea.

**2206.12780.** Pair measurements on pentagons, correlated matching: The decoder of the paper is not public. PyMatching with correlations uses the same idea, but not the same rules.

**2302.02192.** Square grid: The paper used an internal decoder of Google, matching with correlations. The matching with correlations in PyMatching is another implementation of this idea. Hexagonal grid: The paper used an internal decoder of Google, matching with correlations. The matching with correlations in PyMatching is another implementation of this idea.

**2302.07395.** Memory of logical X and Z: The paper used an internal decoder of Google, matching with correlations. The matching with correlations in PyMatching is another implementation of this idea. Three rounds between perfect measurements: The paper used an internal decoder of Google, matching with correlations. The matching with correlations in PyMatching is another implementation of this idea. At d=3 and p=0.001 it fails 12 to 25 % more often than published, also when it decodes the published circuits without ScaLERQEC. Memory of logical Y, with the published circuits: The paper used an internal decoder of Google, matching with correlations. The matching with correlations in PyMatching is another implementation of this idea.

**2302.12292.** Error rate of an injected state: the author's correlated matching is not public. PyMatching's is another version of the same idea, and such decoders differ by about 10 %

**2307.10147.** Tangled surface code: The paper names BP+OSD, but not its settings, and this circuit depends on them: these are from the example of the package bposd.

**2308.08648.** Hypergraph product codes: The matrices of the authors are not published. These are other random codes of the same kind with the same n, k and d.

**2312.04522.** Matching with correlations: The paper used an early version of the matching with correlations that is now in PyMatching. For one patch at d=5, PyMatching 2.4 fails 10 % more often than published, also when it decodes the published circuit without ScaLERQEC.

**2312.08813.** Surface code with circuit noise, matching with correlations: The paper used an early version of the matching with correlations that is now in PyMatching. At distance 3 and in the basis X, PyMatching 2.4 fails 18 % more often than published, also when it decodes the published circuit without ScaLERQEC. Surface code and repetition code with noisy checks: The paper used Chromobius, which does the same as matching for these codes, but less accurately. For the surface code with circuit noise, the paper has both decoders, and Chromobius fails 7 to 16 % more often.

**2403.03272.** A CNOT, each block decoded by itself: How Stim splits the copied errors depends on the order of the detectors, which is not published. Our rates fall by 2 % if the checks of the two blocks take turns.

**2406.14445.** Logical error rate against p, basis Z: BpOsd repeats its search as long as it finds a more likely solution, the package ldpc of the authors does not. On the same 4000 shots, BpOsd had 106 failures and ldpc 132.

**2502.07150.** [[49,9,4]], windows of two rounds: The windowed decoder of the authors is not public. With BP+OSD in the windows, the rates are near to the published ones at low noise (one point is 1.7 times higher) and down to 0.66 times these at high noise. With the BP+LSD of the package ldpc it is the other way round: equal at high noise, and up to 1.8 times the published rates at low noise. [[49,9,4]], windows of two, three and four rounds: The windowed decoder of the authors is not public. With BP+OSD in the windows, the rates are near to the published ones at low noise (one point is 1.7 times higher) and down to 0.66 times these at high noise. With the BP+LSD of the package ldpc it is the other way round: equal at high noise, and up to 1.8 times the published rates at low noise. [[225,16,8]], windows of two, three and four rounds: The windowed decoder of the authors is not public. With BP+OSD in the windows, the rates are near to the published ones at low noise (one point is 1.7 times higher) and down to 0.66 times these at high noise. With the BP+LSD of the package ldpc it is the other way round: equal at high noise, and up to 1.8 times the published rates at low noise. [[49,9,4]], windows of two rounds, BP+LSD: The windowed decoder of the authors is not public. With BP+OSD in the windows, the rates are near to the published ones at low noise (one point is 1.7 times higher) and down to 0.66 times these at high noise. With the BP+LSD of the package ldpc it is the other way round: equal at high noise, and up to 1.8 times the published rates at low noise.

**2505.23567.** Decoded as in arXiv:2505.13599, which published the counts

**2511.15177.** Surface codes, circuit noise, P(p): The paper counts slightly more faults in the circuit, 16556 instead of 16464 for d = 6. And without weights, many corrections are equally good: another order of the faults alone changes f(3) by up to 9 %. Surface codes, circuit noise, f(w): The paper counts slightly more faults in the circuit, 16556 instead of 16464 for d = 6. And without weights, many corrections are equally good: another order of the faults alone changes f(3) by up to 9 %. Sets of d/2 faults that cannot be corrected: The paper counts slightly more faults in the circuit of the surface code, 16556 instead of 16464 for d = 6.

**2607.28795.** Mitten code [[150,30,10]]: The settings of our decoder were chosen at p = 0.006, as those with the fewest failures, when the published rate was already known. So this point is no independent test; the other two are.

**2609.18922.** The published values are exact, so the whole error is ours.
