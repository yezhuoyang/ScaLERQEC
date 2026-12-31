# Published results

1,825 published numbers from 50 papers. (For one of the papers, 2505.23567, another group has published the numbers.) Every paper
has one script in [reproductions/](../reproductions), which builds its circuits, noise models and decoders with the public interface,
and **[a page with plots](https://yezhuoyang.github.io/ScaLERQEC/papers/)**.

## Reproduced by a proof: 258 of 1,825, and 8 statements about codes

A number is **reproduced** if Lean has checked a derivation for both ends of it, or for its exact value, and also everything that
this rests on: the code, the program, the noise, the decoder, and that the circuit in the theorem is this program with this noise.
Samples do not count.

| paper | reproduced | what | upper end / lower end, at most | decoders in the theorem |
|---|---|---|---|---|
| [1108.5738](../reproductions/s1108_5738.py) | 24 of 39 | 24 numbers of 3 polynomials | exact | `Fewest`: a smallest set of errors |
| [1905.06903](../reproductions/s1905_06903.py) | 3 of 23 | all 3 output errors with perfect logical gates | exact | none: only the shots with d = 0 count |
| [2108.10457](../reproductions/s2108_10457.py) | 4 of 82 | 4 rates of the surface code with d = 3, nine rounds and the noise SI1000 | 3.22 | every one at most 1/100 from a lightest set; the paper's own matching program is not public, and for PyMatching in its place this is tested, not proved |
| [2208.05601](../reproductions/s2208_05601.py) | 89 of 221; 4 proved; the published value is outside the proved ends | 89 averages of rounds at distances 3, 5, 7 and 9, error rates and pseudothresholds at distance 3 | 1.1 | `Lookup`: a table with one error for each syndrome; the averages need none |
| [2302.12292](../reproductions/s2302_12292.py) | 9 of 22 | 9 shares of the shots that are kept | less than 1.0001 | none: the numbers are about the program and its noise |
| [2305.00784](../reproductions/s2305_00784.py) | 2 of 3; 1 proved; the published value is outside the proved ends | 2 pseudothresholds | less than 1.0001 | none: the tables that turn results into a correction are part of the program |
| [2307.10147](../reproductions/s2307_10147.py) | 14 of 14 | 14 rates of the patches from 3 × 3 to 7 × 7 at p = 0.001 | 5.44 | every one at most 1/100 from a lightest set; for the paper's PyMatching this is tested, not proved |
| [2404.07482](../reproductions/s2404_07482.py) | 3 of 46 | 3 rates of the color codes with d = 3 and 5 under bit flips | 1.03 | every one that answers by smallest sets on each lattice; for the paper's decoder, which runs PyMatching on each lattice, this is tested, not proved |
| [2407.13826](../reproductions/s2407_13826.py) | 10 of 30 | 10 rates of stability experiments and memories with one or two ancillas for each check | 9.99 | every one at most 1/100 from a lightest set, or 1/28 for the memory with two ancillas; for the paper's PyMatching this is tested, not proved |
| [2407.18490](../reproductions/s2407_18490.py) | 8 statements about codes | k and the distance of the four codes |  |  |
| [2408.00758](../reproductions/s2408_00758.py) | 7 of 30 | 7 rates of stability experiments and memories, with and without a reset | 7.27 | every one at most 1/100 from a lightest set, or 1/50 for 11 rounds; for the paper's PyMatching this is tested, not proved |
| [2409.17595](../reproductions/s2409_17595.py) | 17 of 28 | 17 rates of a Clifford state at distance 3 | less than 1.0001 | none: only the shots with d = 0 count |
| [2502.07150](../reproductions/s2502_07150.py) | 11 of 11 | 11 rates of nine surface codes of distance 3 | 1.01 | every one at most 1/20 from a lightest set; for the paper's PyMatching this is tested, not proved |
| [2511.15177](../reproductions/s2511_15177.py) | 17 of 93 | the counts 24 and 120, eight rates of the two tori with d = 6, and seven shares f(w) of the sets of w flips that fail | 5.67 | every one with a set of the fewest flips; that the paper's is one is not proved |
| [2604.21472](../reproductions/s2604_21472.py) | 48 of 60 | 48 numbers of injected states at distances 3, 5 and 7, and of a memory at distance 3 | 7.52 | every one whose edges weigh at most 1 more than a lightest set; for the paper's PyMatching this is tested, not proved; for the memory every one at most 1/100 from a lightest set; for the rates at distance 5 and 7 every one whose edges weigh at most 5/4 more than a lightest set; for the shares at distance 5 and 7 none |

<details><summary>The 263 numbers, each with its ends</summary>

| paper | number | published | proved | the published value is |
|---|---|---|---|---|
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 3, p = 0.001 | 2.090221e-05 | 2.0902210e-05, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 3, p = 0.01 | 0.002004075 | 2.0040750e-03, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 3, p = 0.02 | 0.0076488043 | 7.6488043e-03, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 3, p = 0.05 | 0.041486337 | 4.1486337e-02, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 3, p = 0.08 | 0.09204288 | 9.2042880e-02, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 3, p = 0.1 | 0.1306432 | 1.3064320e-01, rounded | the proved value |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 3, p = 0.1056 | 0.14180622 | 1.4180622e-01, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 3, p = 0.12 | 0.17081548 | 1.7081548e-01, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 5, p = 0.001 | 3.2901801e-07 | 3.2901801e-07, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 5, p = 0.01 | 0.00030315973 | 3.0315973e-04, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 5, p = 0.02 | 0.0022115515 | 2.2115515e-03, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 5, p = 0.05 | 0.026012781 | 2.6012781e-02, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 5, p = 0.08 | 0.079507416 | 7.9507416e-02, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 5, p = 0.1 | 0.12729587 | 1.2729587e-01, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 5, p = 0.1056 | 0.14173134 | 1.4173134e-01, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 5, p = 0.12 | 0.17995652 | 1.7995652e-01, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 7, p = 0.001 | 5.7238589e-09 | 5.7238589e-09, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 7, p = 0.01 | 5.0215204e-05 | 5.0215204e-05, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 7, p = 0.02 | 0.00069311113 | 6.9311113e-04, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 7, p = 0.05 | 0.017166571 | 1.7166571e-02, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 7, p = 0.08 | 0.070293362 | 7.0293362e-02, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 7, p = 0.1 | 0.12474642 | 1.2474642e-01, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 7, p = 0.1056 | 0.14180154 | 1.4180154e-01, rounded | the proved value, rounded |
| [1108.5738](../reproductions/s1108_5738.py) | Perfect syndromes, exact polynomials, d = 7, p = 0.12 | 0.18758969 | 1.8758969e-01, rounded | the proved value, rounded |
| [1905.06903](../reproductions/s1905_06903.py) | Perfect logical gates, p = 0.0001, protocol = 15-to-1, error = Z | 3.501e-11 | 3.5010504e-11, rounded | the proved value, rounded |
| [1905.06903](../reproductions/s1905_06903.py) | Perfect logical gates, p = 0.0001, protocol = 15-to-1, error = X, Y, Z | 1.03724e-11 | 1.0372445e-11, rounded | the proved value, rounded |
| [1905.06903](../reproductions/s1905_06903.py) | Perfect logical gates, p = 0.0001, protocol = 20-to-4, error = Z | 5.505e-08 | 5.5051014e-08, rounded | the proved value, rounded |
| [2108.10457](../reproductions/s2108_10457.py) | Surface code, SD6 and SI1000, matching, noise = SI1000, d = 3, basis = X, p = 0.0003 | 3.710e-04 | 3.0935803e-04 to 3.9297545e-04 | between the ends |
| [2108.10457](../reproductions/s2108_10457.py) | Surface code, SD6 and SI1000, matching, noise = SI1000, d = 3, basis = Z, p = 0.0003 | 3.665e-04 | 3.0198234e-04 to 3.8563068e-04 | between the ends |
| [2108.10457](../reproductions/s2108_10457.py) | Surface code, SD6 and SI1000, matching, noise = SI1000, d = 3, basis = X, p = 0.002 | 1.452e-02 | 6.6822401e-03 to 2.1505003e-02 | between the ends |
| [2108.10457](../reproductions/s2108_10457.py) | Surface code, SD6 and SI1000, matching, noise = SI1000, d = 3, basis = Z, p = 0.002 | 1.448e-02 | 7.6807159e-03 to 2.0999621e-02 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Pseudothresholds, d = 3, d = 3, rule = Shor | 0.0004122 | 4.2380000e-04 to 4.2390000e-04 | below the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Pseudothresholds, d = 3, d = 3, rule = adaptive strong | 0.0003875 | 3.9180000e-04 to 3.9190000e-04 | below the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Pseudothresholds, d = 3, d = 3, rule = adaptive weak | 0.001636 | 1.6025000e-03 to 1.6026000e-03 | above the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 3, d = 3, rule = Shor, p = 0.0001 | 2.02 | 2.0177024e+00, rounded | the proved value, rounded |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 3, d = 3, rule = Shor, p = 0.001 | 2.17 | 2.1717554e+00, rounded | the proved value, rounded |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 3, d = 3, rule = Shor, p = 0.01 | 3.24 | 3.2168017e+00, rounded | above the proved value, and no error is given |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 3, d = 3, rule = Shor, p = 0.1 | 3.95 | 3.9528428e+00, rounded | the proved value, rounded |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 3, d = 3, rule = Shor, p = 1.0 | 3.96 | 3.9533691e+00, rounded | above the proved value, and no error is given |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 3, d = 3, rule = adaptive strong, p = 0.0001 | 2.01 | 2.0123169e+00, rounded | the proved value, rounded |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 3, d = 3, rule = adaptive strong, p = 0.001 | 2.12 | 2.1160308e+00, rounded | the proved value, rounded |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 3, d = 3, rule = adaptive strong, p = 0.01 | 2.69 | 2.6889631e+00, rounded | the proved value, rounded |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 3, d = 3, rule = adaptive strong, p = 0.1 | 2.98 | 2.9841976e+00, rounded | the proved value, rounded |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 3, d = 3, rule = adaptive strong, p = 1.0 | 2.98 | 2.9843750e+00, rounded | the proved value, rounded |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 3, d = 3, rule = adaptive weak, p = 0.0001 | 1.01 | 1.0061793e+00, rounded | the proved value, rounded |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 3, d = 3, rule = adaptive weak, p = 0.001 | 1.06 | 1.0599733e+00, rounded | the proved value, rounded |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 3, d = 3, rule = adaptive weak, p = 0.01 | 1.45 | 1.4532501e+00, rounded | the proved value, rounded |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 3, d = 3, rule = adaptive weak, p = 0.1 | 1.98 | 1.9759289e+00, rounded | the proved value, rounded |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 3, d = 3, rule = adaptive weak, p = 1.0 | 1.99 | 1.9843750e+00, rounded | above the proved value, and no error is given |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 5, rule = Shor, p = 0.0001 | 3.13 | 3.1305000e+00 to 3.1429000e+00 | the end, rounded |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 5, rule = Shor, p = 0.001 | 4.55 | 4.2725000e+00 to 4.7128000e+00 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 5, rule = Shor, p = 0.01 | 8.98 | 8.9732000e+00 to 8.9814000e+00 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 5, rule = Shor, p = 0.1 | 9 | 8.9999000e+00 to 9 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 5, rule = Shor, p = 1.0 | 9 | 8.9999000e+00 to 9 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 5, rule = adaptive strong, p = 0.0001 | 3.07 | 3.0680000e+00 to 3.0736000e+00 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 5, rule = adaptive strong, p = 0.001 | 3.64 | 3.6197000e+00 to 3.6750000e+00 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 5, rule = adaptive strong, p = 0.01 | 4.96 | 4.9656000e+00 to 4.9802000e+00 | below the end, and no error is given |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 5, rule = adaptive strong, p = 0.1 | 5 | 4.9999000e+00 to 5 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 5, rule = adaptive strong, p = 1.0 | 5 | 4.9999000e+00 to 5 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 5, rule = adaptive weak, p = 0.0001 | 2.05 | 2.0489000e+00 to 2.0516000e+00 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 5, rule = adaptive weak, p = 0.001 | 2.47 | 2.4558000e+00 to 2.4743000e+00 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 5, rule = adaptive weak, p = 0.01 | 3.86 | 3.8562000e+00 to 3.8625000e+00 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 5, rule = adaptive weak, p = 0.1 | 4 | 3.9999000e+00 to 4 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 5, rule = adaptive weak, p = 1.0 | 4 | 3.9999000e+00 to 4 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 7, rule = Shor, p = 0.01 | 16 | 1.5994500e+01 to 16 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 7, rule = Shor, p = 0.1 | 16 | 1.5994500e+01 to 16 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 7, rule = Shor, p = 1.0 | 16 | 1.5994500e+01 to 16 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 7, rule = adaptive strong, p = 0.01 | 7 | 6.9976000e+00 to 7 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 7, rule = adaptive strong, p = 0.1 | 7 | 6.9976000e+00 to 7 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 7, rule = adaptive strong, p = 1.0 | 7 | 6.9976000e+00 to 7 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 7, rule = adaptive weak, p = 0.01 | 5.99 | 5.9463000e+00 to 6 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 7, rule = adaptive weak, p = 0.1 | 6 | 5.9463000e+00 to 6 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 7, rule = adaptive weak, p = 1.0 | 6 | 5.9463000e+00 to 6 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 9, rule = Shor, p = 0.01 | 25 | 2.4999900e+01 to 25 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 9, rule = Shor, p = 0.1 | 25 | 2.4999900e+01 to 25 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 9, rule = Shor, p = 1.0 | 25 | 2.4999900e+01 to 25 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 9, rule = adaptive strong, p = 0.01 | 9 | 8.9999000e+00 to 9 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 9, rule = adaptive strong, p = 0.1 | 9 | 8.9999000e+00 to 9 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 9, rule = adaptive strong, p = 1.0 | 9 | 8.9999000e+00 to 9 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 9, rule = adaptive weak, p = 0.01 | 8 | 7.9974000e+00 to 8 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 9, rule = adaptive weak, p = 0.1 | 8 | 7.9974000e+00 to 8 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Average number of rounds, d = 5 to 9, d = 9, rule = adaptive weak, p = 1.0 | 8 | 7.9974000e+00 to 8 | between the ends |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, Shor, d = 3, d = 3, rule = Shor, p = 0.0001 | 1.63e-05 | 1.5633200e-05 to 1.5633300e-05 | above the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, Shor, d = 3, d = 3, rule = Shor, p = 0.0001259 | 2.599e-05 | 2.4793600e-05 to 2.4793700e-05 | above the end, within two standard deviations |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, Shor, d = 3, d = 3, rule = Shor, p = 0.0001585 | 4.027e-05 | 3.9322700e-05 to 3.9322800e-05 | above the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, Shor, d = 3, d = 3, rule = Shor, p = 0.0001995 | 6.594e-05 | 6.2349300e-05 to 6.2349400e-05 | above the end, within two standard deviations |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, Shor, d = 3, d = 3, rule = Shor, p = 0.0002512 | 0.0001028 | 9.8951300e-05 to 9.8951400e-05 | above the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, Shor, d = 3, d = 3, rule = Shor, p = 0.0003162 | 0.0001597 | 1.5697300e-04 to 1.5697400e-04 | above the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, Shor, d = 3, d = 3, rule = Shor, p = 0.0003981 | 0.0002573 | 2.4917200e-04 to 2.4917300e-04 | above the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, Shor, d = 3, d = 3, rule = Shor, p = 0.0005012 | 0.0003977 | 3.9558700e-04 to 3.9558800e-04 | above the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, Shor, d = 3, d = 3, rule = Shor, p = 0.000631 | 0.0005958 | 6.2814600e-04 to 6.2814700e-04 | below the end, within two standard deviations |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, Shor, d = 3, d = 3, rule = Shor, p = 0.0007943 | 0.001043 | 9.9723400e-04 to 9.9723500e-04 | above the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, Shor, d = 3, d = 3, rule = Shor, p = 0.001 | 0.001413 | 1.5835300e-03 to 1.5835400e-03 | below the end, within three standard deviations |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, Shor, d = 3, d = 3, rule = Shor, p = 0.001259 | 0.002335 | 2.5137700e-03 to 2.5137800e-03 | below the end, within two standard deviations |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, Shor, d = 3, d = 3, rule = Shor, p = 0.001585 | 0.003684 | 3.9867000e-03 to 3.9867200e-03 | below the end, within two standard deviations |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, Shor, d = 3, d = 3, rule = Shor, p = 0.001995 | 0.0064 | 6.3098700e-03 to 6.3099300e-03 | above the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive strong, d = 3, d = 3, rule = adaptive strong, p = 7.943e-05 | 1.085e-05 | 1.0855700e-05 to 1.0855800e-05 | below the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive strong, d = 3, d = 3, rule = adaptive strong, p = 0.0001 | 1.702e-05 | 1.7193600e-05 to 1.7193700e-05 | below the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive strong, d = 3, d = 3, rule = adaptive strong, p = 0.0001259 | 2.684e-05 | 2.7227900e-05 to 2.7228000e-05 | below the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive strong, d = 3, d = 3, rule = adaptive strong, p = 0.0001585 | 4.06e-05 | 4.3103200e-05 to 4.3103300e-05 | below the end, within two standard deviations |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive strong, d = 3, d = 3, rule = adaptive strong, p = 0.0001995 | 6.768e-05 | 6.8185500e-05 to 6.8185600e-05 | below the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive strong, d = 3, d = 3, rule = adaptive strong, p = 0.0002512 | 0.0001083 | 1.0790100e-04 to 1.0790200e-04 | above the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive strong, d = 3, d = 3, rule = adaptive strong, p = 0.0003162 | 0.000165 | 1.7056100e-04 to 1.7056200e-04 | below the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive strong, d = 3, d = 3, rule = adaptive strong, p = 0.0003981 | 0.0002742 | 2.6954500e-04 to 2.6954600e-04 | above the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive strong, d = 3, d = 3, rule = adaptive strong, p = 0.0005012 | 0.000427 | 4.2560500e-04 to 4.2560600e-04 | above the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive strong, d = 3, d = 3, rule = adaptive strong, p = 0.000631 | 0.0006914 | 6.7132000e-04 to 6.7132100e-04 | above the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive strong, d = 3, d = 3, rule = adaptive strong, p = 0.0007943 | 0.001028 | 1.0571800e-03 to 1.0571900e-03 | below the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive strong, d = 3, d = 3, rule = adaptive strong, p = 0.001 | 0.00181 | 1.6624200e-03 to 1.6624300e-03 | above the end, within two standard deviations |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive strong, d = 3, d = 3, rule = adaptive strong, p = 0.001259 | 0.002535 | 2.6084700e-03 to 2.6084800e-03 | below the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive strong, d = 3, d = 3, rule = adaptive strong, p = 0.001585 | 0.00427 | 4.0807200e-03 to 4.0807300e-03 | above the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive strong, d = 3, d = 3, rule = adaptive strong, p = 0.001995 | 0.006169 | 6.3574500e-03 to 6.3574600e-03 | below the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive weak, d = 3, d = 3, rule = adaptive weak, p = 0.0003981 | 6.445e-05 | 6.6344900e-05 to 6.6345000e-05 | below the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive weak, d = 3, d = 3, rule = adaptive weak, p = 0.0005012 | 0.0001155 | 1.0511800e-04 to 1.0511900e-04 | above the end, within two standard deviations |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive weak, d = 3, d = 3, rule = adaptive weak, p = 0.000631 | 0.0001486 | 1.6652700e-04 to 1.6652800e-04 | below the end, within two standard deviations |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive weak, d = 3, d = 3, rule = adaptive weak, p = 0.0007943 | 0.0002818 | 2.6368100e-04 to 2.6368200e-04 | above the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive weak, d = 3, d = 3, rule = adaptive weak, p = 0.001 | 0.0004433 | 4.1751000e-04 to 4.1751100e-04 | above the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive weak, d = 3, d = 3, rule = adaptive weak, p = 0.001259 | 0.0006022 | 6.6083700e-04 to 6.6083800e-04 | below the end, within two standard deviations |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive weak, d = 3, d = 3, rule = adaptive weak, p = 0.001585 | 0.001021 | 1.0452300e-03 to 1.0452400e-03 | below the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive weak, d = 3, d = 3, rule = adaptive weak, p = 0.001995 | 0.00164 | 1.6510600e-03 to 1.6510700e-03 | below the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive weak, d = 3, d = 3, rule = adaptive weak, p = 0.002512 | 0.00265 | 2.6066100e-03 to 2.6066200e-03 | above the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive weak, d = 3, d = 3, rule = adaptive weak, p = 0.003162 | 0.004109 | 4.1048400e-03 to 4.1048600e-03 | above the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive weak, d = 3, d = 3, rule = adaptive weak, p = 0.003981 | 0.00604 | 6.4490000e-03 to 6.4490500e-03 | below the end, within two standard deviations |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive weak, d = 3, d = 3, rule = adaptive weak, p = 0.005012 | 0.0102 | 1.0091000e-02 to 1.0091500e-02 | above the end, within one standard deviation |
| [2208.05601](../reproductions/s2208_05601.py) | Figure 3, adaptive weak, d = 3, d = 3, rule = adaptive weak, p = 0.00631 | 0.01623 | 1.5700400e-02 to 1.5703200e-02 | above the end, within two standard deviations |
| [2302.12292](../reproductions/s2302_12292.py) | Share of the shots that are kept, state = +, end = measured, small = 5, checked = 2, p = 0.0002, grown = False | 8.778e-01 | 8.7782010e-01 to 8.7782020e-01 | a sample of the proved rate, within one standard deviation |
| [2302.12292](../reproductions/s2302_12292.py) | Share of the shots that are kept, state = +, end = measured, small = 5, checked = 2, p = 0.0005, grown = False | 7.222e-01 | 7.2216130e-01 to 7.2216140e-01 | a sample of the proved rate, within one standard deviation |
| [2302.12292](../reproductions/s2302_12292.py) | Share of the shots that are kept, state = +, end = measured, small = 5, checked = 2, p = 0.001, grown = False | 5.220e-01 | 5.2200710e-01 to 5.2200720e-01 | a sample of the proved rate, within one standard deviation |
| [2302.12292](../reproductions/s2302_12292.py) | Share of the shots that are kept, state = +, end = measured, small = 5, checked = 2, p = 0.002, grown = False | 2.738e-01 | 2.7355000e-01 to 2.7355010e-01 | a sample of the proved rate, within one standard deviation |
| [2302.12292](../reproductions/s2302_12292.py) | Share of the shots that are kept, state = +, end = measured, small = 7, checked = 2, p = 0.001, grown = False | 2.708e-01 | 2.7058200e-01 to 2.7058210e-01 | a sample of the proved rate, within two standard deviations |
| [2302.12292](../reproductions/s2302_12292.py) | Share of the shots that are kept, state = i, end = perfect, small = 3, checked = 2, p = 0.001, grown = False | 8.032e-01 | 8.0391220e-01 to 8.0391230e-01 | a sample of the proved rate, within two standard deviations |
| [2302.12292](../reproductions/s2302_12292.py) | Share of the shots that are kept, state = i, end = perfect, small = 5, checked = 2, p = 0.001, grown = False | 5.196e-01 | 5.1971790e-01 to 5.1971810e-01 | a sample of the proved rate, within one standard deviation |
| [2302.12292](../reproductions/s2302_12292.py) | Share of the shots that are kept, state = i, end = perfect, small = 7, checked = 2, p = 0.001, grown = False | 2.682e-01 | 2.6816840e-01 to 2.6816860e-01 | a sample of the proved rate, within one standard deviation |
| [2302.12292](../reproductions/s2302_12292.py) | Share of the shots that are kept, state = i, end = perfect, small = 5, checked = 3, p = 0.001, grown = False | 3.581e-01 | 3.5839560e-01 to 3.5839570e-01 | a sample of the proved rate, within two standard deviations |
| [2305.00784](../reproductions/s2305_00784.py) | Pseudothresholds, code = [[5,1,3]], protocol = unmodified | 0.0035729 | 3.5801000e-03 to 3.5802000e-03 | below the end, within one standard deviation |
| [2305.00784](../reproductions/s2305_00784.py) | Pseudothresholds, code = [[5,1,3]], protocol = f = 1 reduction | 0.003703 | 3.6934000e-03 to 3.6935000e-03 | above the end, within one standard deviation |
| [2305.00784](../reproductions/s2305_00784.py) | Pseudothresholds, code = Steane, protocol = unmodified | 0.0021927 | 2.1613000e-03 to 2.1614000e-03 | above the end, and no error is given |
| [2307.10147](../reproductions/s2307_10147.py) | Rotated surface code, basis = X, h = 3, w = 3, p = 0.001 | 3.509e-04 | 3.5212610e-04 to 3.5212630e-04 | a sample of the proved rate, within one standard deviation |
| [2307.10147](../reproductions/s2307_10147.py) | Rotated surface code, basis = X, h = 5, w = 3, p = 0.001 | 9.510e-06 | 4.5583479e-06 to 1.1298000e-05 | between the ends |
| [2307.10147](../reproductions/s2307_10147.py) | Rotated surface code, basis = X, h = 7, w = 3, p = 0.001 | 2.555e-07 | 8.7753769e-08 to 3.1564000e-07 | between the ends |
| [2307.10147](../reproductions/s2307_10147.py) | Rotated surface code, basis = Z, h = 3, w = 3, p = 0.001 | 3.635e-04 | 3.6508180e-04 to 3.6510760e-04 | a sample of the proved rate, within one standard deviation |
| [2307.10147](../reproductions/s2307_10147.py) | Rotated surface code, basis = Z, h = 5, w = 3, p = 0.001 | 7.699e-04 | 7.6590670e-04 to 7.6918460e-04 | between the ends |
| [2307.10147](../reproductions/s2307_10147.py) | Rotated surface code, basis = Z, h = 7, w = 3, p = 0.001 | 1.168e-03 | 6.4868390e-04 to 1.2943000e-03 | between the ends |
| [2307.10147](../reproductions/s2307_10147.py) | Rotated surface code, basis = X, h = 3, w = 5, p = 0.001 | 7.574e-04 | 7.5701120e-04 to 7.5702340e-04 | a sample of the proved rate, within one standard deviation |
| [2307.10147](../reproductions/s2307_10147.py) | Rotated surface code, basis = X, h = 3, w = 7, p = 0.001 | 1.156e-03 | 6.4462962e-04 to 1.2740000e-03 | between the ends |
| [2307.10147](../reproductions/s2307_10147.py) | Rotated surface code, basis = Z, h = 3, w = 5, p = 0.001 | 9.360e-06 | 4.6642178e-06 to 1.1331000e-05 | between the ends |
| [2307.10147](../reproductions/s2307_10147.py) | Rotated surface code, basis = Z, h = 3, w = 7, p = 0.001 | 2.659e-07 | 9.0214442e-08 to 3.2161000e-07 | between the ends |
| [2307.10147](../reproductions/s2307_10147.py) | Rotated surface code, basis = X, h = 5, w = 5, p = 0.001 | 2.542e-05 | 1.0271354e-05 to 3.1079000e-05 | between the ends |
| [2307.10147](../reproductions/s2307_10147.py) | Rotated surface code, basis = X, h = 7, w = 7, p = 0.001 | 1.660e-06 | 3.8907042e-07 to 2.1169000e-06 | between the ends |
| [2307.10147](../reproductions/s2307_10147.py) | Rotated surface code, basis = Z, h = 5, w = 5, p = 0.001 | 2.587e-05 | 1.0403361e-05 to 3.1383000e-05 | between the ends |
| [2307.10147](../reproductions/s2307_10147.py) | Rotated surface code, basis = Z, h = 7, w = 7, p = 0.001 | 1.540e-06 | 3.9290967e-07 to 2.1302000e-06 | between the ends |
| [2404.07482](../reproductions/s2404_07482.py) | Bit flips, d = 3, p = 0.08 | 0.167 | 1.6714190e-01 to 1.6714200e-01 | below the end, within one standard deviation |
| [2404.07482](../reproductions/s2404_07482.py) | Bit flips, d = 5, p = 0.02 | 0.003949 | 3.9604650e-03 to 4.0652640e-03 | below the end, within one standard deviation |
| [2404.07482](../reproductions/s2404_07482.py) | Bit flips, d = 5, p = 0.05 | 0.04768 | 4.7739830e-02 to 4.9200660e-02 | below the end, within one standard deviation |
| [2407.13826](../reproductions/s2407_13826.py) | Stability, noisy measurements, experiment = stability, ancillas = 1, d = 4, p = 0.0014, bias = 1 | 3.628e-03 | 2.7670000e-03 to 5.1090000e-03 | between the ends |
| [2407.13826](../reproductions/s2407_13826.py) | Stability, noisy measurements, experiment = stability, ancillas = 2, d = 4, p = 0.0014, bias = 1 | 2.670e-03 | 1.3920000e-03 to 4.0730000e-03 | between the ends |
| [2407.13826](../reproductions/s2407_13826.py) | Stability, noisy measurements, experiment = stability, ancillas = 1, d = 4, p = 0.0014, bias = 5 | 8.910e-03 | 7.5190000e-03 to 1.4110000e-02 | between the ends |
| [2407.13826](../reproductions/s2407_13826.py) | Stability, noisy measurements, experiment = stability, ancillas = 2, d = 4, p = 0.0014, bias = 10 | 4.210e-03 | 2.1200000e-03 to 8.0180000e-03 | between the ends |
| [2407.13826](../reproductions/s2407_13826.py) | Stability, noisy measurements, experiment = stability, ancillas = 1, d = 4, p = 0.0014, bias = 20 | 4.844e-02 | 4.3260000e-02 to 8.8510000e-02 | between the ends |
| [2407.13826](../reproductions/s2407_13826.py) | Stability, noisy measurements, experiment = stability, ancillas = 2, d = 4, p = 0.0014, bias = 20 | 7.856e-03 | 4.0360000e-03 to 1.6910000e-02 | between the ends |
| [2407.13826](../reproductions/s2407_13826.py) | SI1000 noise, experiment = memory, ancillas = 1, d = 5, p = 0.00095 | 8.303e-04 | 4.8430000e-04 to 1.2570000e-03 | between the ends |
| [2407.13826](../reproductions/s2407_13826.py) | SI1000 noise, experiment = memory, ancillas = 2, d = 5, p = 0.00095 | 7.766e-04 | 1.3130000e-04 to 1.3115000e-03 | between the ends |
| [2407.13826](../reproductions/s2407_13826.py) | SI1000 noise, experiment = stability, ancillas = 1, d = 4, p = 0.0014 | 7.189e-03 | 5.8960000e-03 to 9.9910000e-03 | between the ends |
| [2407.13826](../reproductions/s2407_13826.py) | SI1000 noise, experiment = stability, ancillas = 2, d = 4, p = 0.0014 | 2.466e-03 | 8.4000000e-04 to 3.6810000e-03 | between the ends |
| [2408.00758](../reproductions/s2408_00758.py) | Quantum memory, d = 5, p = 0.001, reset = True | 0.001371 | 8.0143936e-04 to 2.0239749e-03 | between the ends |
| [2408.00758](../reproductions/s2408_00758.py) | Quantum memory, d = 5, p = 0.001259, reset = False | 0.002025 | 9.9115428e-04 to 3.1375351e-03 | between the ends |
| [2408.00758](../reproductions/s2408_00758.py) | Stability experiment, rounds = 5, p = 0.001, reset = True | 0.0005632 | 3.4450000e-04 to 7.7080000e-04 | between the ends |
| [2408.00758](../reproductions/s2408_00758.py) | Stability experiment, rounds = 9, p = 0.001, reset = True | 2.774e-06 | 8.2160000e-07 to 5.1270000e-06 | between the ends |
| [2408.00758](../reproductions/s2408_00758.py) | Stability experiment, rounds = 5, p = 0.003162, reset = False | 0.02906 | 1.6720000e-02 to 5.8290000e-02 | between the ends |
| [2408.00758](../reproductions/s2408_00758.py) | Stability experiment, rounds = 7, p = 0.001, reset = False | 0.0003864 | 1.9350000e-04 to 5.3890000e-04 | between the ends |
| [2408.00758](../reproductions/s2408_00758.py) | Stability experiment, rounds = 11, p = 0.001, reset = False | 6.261e-06 | 1.4820000e-06 to 1.0780000e-05 | between the ends |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = S, p = 0.0005 | 4.000e-08 | 4.1255934e-08 to 4.1256066e-08 | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = S, p = 0.001 | 3.423e-07 | 3.4166229e-07 to 3.4166341e-07 | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = S, p = 0.002 | 2.846e-06 | 2.9326076e-06 to 2.9326176e-06 | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = S, p = 0.003 | 1.063e-05 | 1.0636318e-05 to 1.0636358e-05 | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = S, p = 0.005 | 5.347e-05 | 5.7140639e-05 to 5.7141347e-05 | a sample of the proved rate, within three standard deviations |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = S, p = 0.01 | 6.707e-04 | 6.8167288e-04 to 6.8260874e-04 | below the end, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = Z, p = 0.001 | 2.869e-07 | 2.8628383e-07 to 2.8628495e-07 | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = Z, p = 0.002 | 2.397e-06 | 2.4598408e-06 to 2.4598509e-06 | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = Z, p = 0.003 | 8.862e-06 | 8.9328306e-06 to 8.9328700e-06 | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = Z, p = 0.005 | 5.057e-05 | 4.8137394e-05 to 4.8138119e-05 | a sample of the proved rate, within two standard deviations |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = Z, p = 0.01 | 5.991e-04 | 5.8028315e-04 to 5.8124984e-04 | above the end, within two standard deviations |
| [2409.17595](../reproductions/s2409_17595.py) | Bell pairs and teleportation at distance 3, state S, injection = bell, d = 3, p = 0.0005 | 4.913e-08 | 4.8929166e-08 to 4.8931392e-08 | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Bell pairs and teleportation at distance 3, state S, injection = bell, d = 3, p = 0.001 | 3.920e-07 | 3.9918922e-07 to 3.9932427e-07 | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Bell pairs and teleportation at distance 3, state S, injection = bell, d = 3, p = 0.002 | 3.254e-06 | 3.3232601e-06 to 3.3318293e-06 | below the end, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Bell pairs and teleportation at distance 3, state S, injection = teleport, d = 3, p = 0.0005 | 7.276e-08 | 7.1684372e-08 to 7.1688002e-08 | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Bell pairs and teleportation at distance 3, state S, injection = teleport, d = 3, p = 0.001 | 5.792e-07 | 5.8362840e-07 to 5.8385325e-07 | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Bell pairs and teleportation at distance 3, state S, injection = teleport, d = 3, p = 0.002 | 4.810e-06 | 4.8387365e-06 to 4.8530373e-06 | below the end, within one standard deviation |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.0001, d = 3, copies = 9 | 2.242e-05 | 2.3674938e-05 to 2.3741861e-05 | below the end, within two standard deviations |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.0002, d = 3, copies = 9 | 8.839e-05 | 9.4437637e-05 to 9.4708445e-05 | below the end, within three standard deviations |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.0003, d = 3, copies = 9 | 2.206e-04 | 2.1189317e-04 to 2.1250943e-04 | above the end, within two standard deviations |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.0005, d = 3, copies = 9 | 5.617e-04 | 5.8529186e-04 to 5.8704173e-04 | below the end, within two standard deviations |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.00075, d = 3, copies = 9 | 1.277e-03 | 1.3075685e-03 to 1.3116102e-03 | below the end, within one standard deviation |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.001, d = 3, copies = 9 | 2.282e-03 | 2.3078623e-03 to 2.3152284e-03 | below the end, within one standard deviation |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.002, d = 3, copies = 9 | 9.265e-03 | 8.9607280e-03 to 8.9928996e-03 | above the end, within two standard deviations |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.003, d = 3, copies = 9 | 2.036e-02 | 1.9543412e-02 to 1.9621284e-02 | above the end, within three standard deviations |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.005, d = 3, copies = 9 | 5.051e-02 | 5.0820644e-02 to 5.1065996e-02 | below the end, within one standard deviation |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.0075, d = 3, copies = 9 | 1.095e-01 | 1.0466583e-01 to 1.0534417e-01 | above the end, within two standard deviations |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.01, d = 3, copies = 9 | 1.738e-01 | 1.6996252e-01 to 1.7170723e-01 | above the end, within one standard deviation |
| [2511.15177](../reproductions/s2511_15177.py) | Toric codes, bit flips, P(p), code = RT, d = 6, p = 0.002 | 7.136e-06 | 5.7188820e-06 to 6.9157520e-06 | above the end, within one standard deviation |
| [2511.15177](../reproductions/s2511_15177.py) | Toric codes, bit flips, P(p), code = RT, d = 6, p = 0.004 | 4.858e-05 | 4.4868520e-05 to 5.4737570e-05 | between the ends |
| [2511.15177](../reproductions/s2511_15177.py) | Toric codes, bit flips, P(p), code = RT, d = 6, p = 0.01 | 0.0007349 | 6.6091370e-04 to 8.2500060e-04 | between the ends |
| [2511.15177](../reproductions/s2511_15177.py) | Toric codes, bit flips, P(p), code = RT, d = 6, p = 0.03 | 0.01631 | 1.4569820e-02 to 1.9060260e-02 | between the ends |
| [2511.15177](../reproductions/s2511_15177.py) | Toric codes, bit flips, P(p), code = RT, d = 6, p = 0.08 | 0.1787 | 1.6030970e-01 to 2.0982150e-01 | between the ends |
| [2511.15177](../reproductions/s2511_15177.py) | Toric codes, bit flips, P(p), code = UT, d = 6, p = 0.003 | 3.57e-06 | 3.2074828e-06 to 4.4039803e-06 | between the ends |
| [2511.15177](../reproductions/s2511_15177.py) | Toric codes, bit flips, P(p), code = UT, d = 6, p = 0.004 | 7.634e-06 | 7.5697954e-06 to 1.1641437e-05 | between the ends |
| [2511.15177](../reproductions/s2511_15177.py) | Toric codes, bit flips, P(p), code = UT, d = 6, p = 0.01 | 0.0001596 | 1.1309444e-04 to 3.9512704e-04 | between the ends |
| [2511.15177](../reproductions/s2511_15177.py) | Toric codes, bit flips, f(w), code = RT, d = 6, w = 3 | 0.1127 | 1.0210084e-01 to 1.2226891e-01 | between the ends |
| [2511.15177](../reproductions/s2511_15177.py) | Toric codes, bit flips, f(w), code = RT, d = 6, w = 4 | 0.3342 | 2.8877005e-01 to 4.1772345e-01 | between the ends |
| [2511.15177](../reproductions/s2511_15177.py) | Toric codes, bit flips, f(w), code = RT, d = 6, w = 5 | 0.5567 | 4.9109530e-01 to 6.7969347e-01 | between the ends |
| [2511.15177](../reproductions/s2511_15177.py) | Toric codes, bit flips, f(w), code = RT, d = 6, w = 8 | 0.7552 | 7.3615425e-01 to 7.6169779e-01 | between the ends |
| [2511.15177](../reproductions/s2511_15177.py) | Toric codes, bit flips, f(w), code = UT, d = 6, w = 3 | 0.001772 | 2.0120724e-03, rounded | below the end, within two standard deviations |
| [2511.15177](../reproductions/s2511_15177.py) | Toric codes, bit flips, f(w), code = UT, d = 6, w = 4 | 0.01235 | 7.6983641e-03 to 2.0120724e-02 | between the ends |
| [2511.15177](../reproductions/s2511_15177.py) | Toric codes, bit flips, f(w), code = UT, d = 6, w = 5 | 0.04198 | 1.8396826e-02 to 1.0426240e-01 | between the ends |
| [2511.15177](../reproductions/s2511_15177.py) | Sets of d/2 faults that cannot be corrected, code = UT, d = 4, noise = bit flips | 24 | 24 | the proved value |
| [2511.15177](../reproductions/s2511_15177.py) | Sets of d/2 faults that cannot be corrected, code = UT, d = 6, noise = bit flips | 120 | 120 | the proved value |
| [2604.21472](../reproductions/s2604_21472.py) | Memory of the surface code that is not rotated, basis = Z, d = 3, p = 0.001 | 7.752e-04 | 6.4710520e-04 to 1.9146740e-03 | between the ends |
| [2604.21472](../reproductions/s2604_21472.py) | Memory of the surface code that is not rotated, basis = Z, d = 3, p = 0.002 | 3.091e-03 | 2.0416420e-03 to 1.1194992e-02 | between the ends |
| [2604.21472](../reproductions/s2604_21472.py) | Memory of the surface code that is not rotated, basis = X, d = 3, p = 0.001 | 1.041e-03 | 6.2797340e-04 to 2.2523890e-03 | between the ends |
| [2604.21472](../reproductions/s2604_21472.py) | Memory of the surface code that is not rotated, basis = X, d = 3, p = 0.002 | 3.333e-03 | 1.8901870e-03 to 1.4215912e-02 | between the ends |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = corner, state = Z, d = 3, p = 0.001 | 3.894e-03 | 4.1133043e-03 to 4.1133152e-03 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = corner, state = Z, d = 3, p = 0.005 | 2.208e-02 | 2.1476774e-02 to 2.1476866e-02 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = corner, state = Z, d = 5, p = 0.001 | 4.059e-03 | 4.0769210e-03 to 4.1450701e-03 | below the end, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = corner, state = Z, d = 5, p = 0.005 | 2.035e-02 | 2.0007814e-02 to 2.5063059e-02 | between the ends |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = corner, state = Z, d = 7, p = 0.001 | 3.763e-03 | 4.0669311e-03 to 4.2485754e-03 | below the end, within two standard deviations |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = corner, state = Z, d = 7, p = 0.005 | 1.924e-02 | 1.8972563e-02 to 3.5704427e-02 | between the ends |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = corner, state = X, d = 3, p = 0.001 | 2.189e-03 | 1.9978722e-03 to 1.9978825e-03 | a sample of the proved rate, within two standard deviations |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = corner, state = X, d = 3, p = 0.005 | 1.134e-02 | 1.1290700e-02 to 1.1290773e-02 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = corner, state = X, d = 5, p = 0.001 | 1.845e-03 | 1.9660101e-03 to 2.0008168e-03 | below the end, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = corner, state = X, d = 5, p = 0.005 | 9.935e-03 | 1.0117843e-02 to 1.4231848e-02 | below the end, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = corner, state = X, d = 7, p = 0.001 | 1.926e-03 | 1.9604615e-03 to 2.1051007e-03 | below the end, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = corner, state = X, d = 7, p = 0.005 | 1.102e-02 | 9.5365823e-03 to 2.5040436e-02 | between the ends |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = middle, state = Z, d = 3, p = 0.001 | 2.085e-03 | 1.9823934e-03 to 1.9824036e-03 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = middle, state = Z, d = 3, p = 0.005 | 1.058e-02 | 1.0903217e-02 to 1.0903289e-02 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = middle, state = Z, d = 5, p = 0.001 | 1.950e-03 | 1.9395675e-03 to 2.0052036e-03 | between the ends |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = middle, state = Z, d = 5, p = 0.005 | 9.396e-03 | 9.5535323e-03 to 1.4357919e-02 | below the end, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = middle, state = Z, d = 7, p = 0.001 | 1.863e-03 | 1.9343263e-03 to 2.0994655e-03 | below the end, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = middle, state = Z, d = 7, p = 0.005 | 1.053e-02 | 9.0539259e-03 to 2.5033140e-02 | between the ends |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = middle, state = X, d = 3, p = 0.001 | 2.250e-03 | 2.1842987e-03 to 2.1843089e-03 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = middle, state = X, d = 3, p = 0.005 | 1.128e-02 | 1.1972453e-02 to 1.1972526e-02 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = middle, state = X, d = 5, p = 0.001 | 2.305e-03 | 2.1416001e-03 to 2.1913396e-03 | above the end, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = middle, state = X, d = 5, p = 0.005 | 1.145e-02 | 1.0569860e-02 to 1.5057812e-02 | between the ends |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = middle, state = X, d = 7, p = 0.001 | 2.079e-03 | 2.1363499e-03 to 2.2913479e-03 | below the end, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = middle, state = X, d = 7, p = 0.005 | 1.105e-02 | 1.0023559e-02 to 2.5867954e-02 | between the ends |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = corner, state = Z, d = 3, p = 0.001 | 9.030e-01 | 9.0289666e-01 to 9.0289667e-01 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = corner, state = Z, d = 3, p = 0.005 | 6.068e-01 | 6.0237993e-01 to 6.0237996e-01 | a sample of the proved rate, within two standard deviations |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = corner, state = Z, d = 5, p = 0.001 | 7.214e-01 | 7.2220080e-01 to 7.2220100e-01 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = corner, state = Z, d = 5, p = 0.005 | 1.965e-01 | 1.9844820e-01 to 1.9844860e-01 | a sample of the proved rate, within two standard deviations |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = corner, state = Z, d = 7, p = 0.001 | 5.121e-01 | 5.1268430e-01 to 5.1268470e-01 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = corner, state = Z, d = 7, p = 0.005 | 3.535e-02 | 3.6062900e-02 to 3.6095400e-02 | a sample of the proved rate, within three standard deviations |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = corner, state = X, d = 3, p = 0.001 | 9.010e-01 | 9.0289660e-01 to 9.0289670e-01 | a sample of the proved rate, within three standard deviations |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = corner, state = X, d = 3, p = 0.005 | 5.997e-01 | 6.0237975e-01 to 6.0238006e-01 | a sample of the proved rate, within two standard deviations |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = corner, state = X, d = 5, p = 0.001 | 7.216e-01 | 7.2220080e-01 to 7.2220100e-01 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = corner, state = X, d = 5, p = 0.005 | 1.976e-01 | 1.9844820e-01 to 1.9844860e-01 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = corner, state = X, d = 7, p = 0.001 | 5.142e-01 | 5.1268430e-01 to 5.1268470e-01 | a sample of the proved rate, within two standard deviations |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = corner, state = X, d = 7, p = 0.005 | 3.629e-02 | 3.6062900e-02 to 3.6095400e-02 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = middle, state = Z, d = 3, p = 0.001 | 9.027e-01 | 9.0163762e-01 to 9.0163772e-01 | a sample of the proved rate, within two standard deviations |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = middle, state = Z, d = 3, p = 0.005 | 5.956e-01 | 5.9824750e-01 to 5.9824781e-01 | a sample of the proved rate, within two standard deviations |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = middle, state = Z, d = 5, p = 0.001 | 7.212e-01 | 7.2177270e-01 to 7.2177290e-01 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = middle, state = Z, d = 5, p = 0.005 | 1.978e-01 | 1.9789030e-01 to 1.9789080e-01 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = middle, state = X, d = 3, p = 0.001 | 9.023e-01 | 9.0163762e-01 to 9.0163772e-01 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = middle, state = X, d = 3, p = 0.005 | 6.027e-01 | 5.9824750e-01 to 5.9824781e-01 | a sample of the proved rate, within two standard deviations |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = middle, state = X, d = 5, p = 0.001 | 7.207e-01 | 7.2177270e-01 to 7.2177290e-01 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = middle, state = X, d = 5, p = 0.005 | 1.956e-01 | 1.9789030e-01 to 1.9789080e-01 | a sample of the proved rate, within two standard deviations |

</details>

<details><summary>1108.5738: what the theorems say and a derivation</summary>

Each theorem is about all p ≤ 1/2, and the numbers are values of the polynomials. `ℙ[E] = p⁷ + 7·p⁶·(1 − p) + 28·p⁴·(1 − p)³ + 7·p³·(1 − p)⁴ + 21·p²·(1 − p)⁵`

The derivation of Perfect3, line by line:

```text
theorem Perfect3 (p : ℝ)
0 ≤ p ≤ 1/2
{ q : SquareOctagon(3), Z̄(q) = 1 }
{ ℙ[ Z̄(q) ≠ (−1)^c ] = p⁷ + 7·p⁶·(1 − p) + 28·p⁴·(1 − p)³ + 7·p³·(1 − p)⁴ + 21·p²·(1 − p)⁵ }
q, s ← SquareOctagonChecks(q)
Flip(p)
c ← Fewest(s)

where
  E ≔ Z̄(q) ≠ (−1)^c
  T ≔ the errors that happen, out of X(q[0]), …, X(q[6]), each with probability p, independent
  |T| ≔ the number of errors in T
  ∂T ≔ the bits of s that T flips
  L(T) ≔ 1 if T changes the sign of Z̄(q), otherwise 0
  g ≔ the graph of these errors: a vertex for each bit of s, an edge for each error that flips something
  c = ⊥ if the decoder has no answer, and then E happens
  C ≔ a smallest set with ∂C = ∂T: |C| ≤ |T'| for each T' with ∂T' = ∂T

  1  { q : SquareOctagon(3), Z̄(q) = 1 } q, s ← SquareOctagonChecks(q) with errors T { s = ∂T, Z̄(q) = (−1)^L(T) }
       by H-flow
  2  { any s } Fewest { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → |C| ≤ |T| }
       by H-decoder
  3  ∀ T, |T| ≤ 1: { s = ∂T } Fewest { c ≠ ⊥ }
       by H-decoder
  4  ∀ T: |C| ≤ 1, and L(C) is the same for each such C
       by the kernel: with a bit for each ∂T and L(T): what 0, 1, 2, … errors flip
  5  ∀ T: { s = ∂T } Fewest { E ⇔ L(C) ≠ L(T) }
       by H-weaken, lines 1, 2, 3 and 4: c = L(C)
  6  ℙ[ L(C) ≠ L(T) ] = p⁷ + 7·p⁶·(1 − p) + 28·p⁴·(1 − p)³ + 7·p³·(1 − p)⁴ + 21·p²·(1 − p)⁵
       by H-sum: the kernel adds up all sets T
  7  ℙ[E] = ℙ[ L(C) ≠ L(T) ]
       by H-promise, lines 5 and 6: with the answer of the decoder, E is this statement about T
  ∴  the theorem, by Born's rule, line 7
```

</details>

<details><summary>1905.06903: what the theorems say and a derivation</summary>

No decoder: only the shots with d = 0 count. The equations hold for 0 ≤ p ≤ 1, and each published number is their value at p = 10⁻⁴, rounded. The noise is that of the paper: after each π/8 rotation a Pauli error with probability p. LogicalQ has no T gates, so the program has a qubit for each rotation. Each file also has the paper's own definition with density matrices, and the proof that its output error is the rate in the assertion. `ℙ[E | d = 0] = (1 − 15·(1 − 2·p)⁷ + 15·(1 − 2·p)⁸ − (1 − 2·p)¹⁵)/(2·(1 + 15·(1 − 2·p)⁸))`, `ℙ[E | d = 0] = (1 − 15·(1 − 4·p/3)⁷ + 15·(1 − 4·p/3)⁸ − (1 − 4·p/3)¹⁵)/(2·(1 + 15·(1 − 4·p/3)⁸))`, `ℙ[E | d = 0] = (15 − 6·(1 − 2·p)⁶ − 8·(1 − 2·p)⁷ + 9·(1 − 2·p)⁸ − 24·(1 − 2·p)⁹ − 36·(1 − 2·p)¹⁰ − 24·(1 − 2·p)¹¹ + 89·(1 − 2·p)¹² − 8·(1 − 2·p)¹³ − 6·(1 − 2·p)¹⁴ − (1 − 2·p)²⁰)/(16·(1 + (1 − 2·p)⁸ + 6·(1 − 2·p)¹²))`

The derivation of Fifteen_to_one, line by line:

```text
theorem Fifteen_to_one (p : ℝ)
0 ≤ p ≤ 1
{ q : Fifteen, X̄(q) = 1 }
{ ℙ[ d = 0 ] = (1 + 15·(1 − 2·p)⁸)/16,
  ℙ[ X̄(q) ≠ 1 | d = 0 ] = (1 − 15·(1 − 2·p)⁷ + 15·(1 − 2·p)⁸ − (1 − 2·p)¹⁵)/(2·(1 + 15·(1 − 2·p)⁸)) }
q, d ← Distill15(q)
Rotations(p)
no decoder: only the shots with d = 0 count

where
  E ≔ X̄(q) ≠ 1
  T ≔ the errors that happen, out of Z(q[0]), …, Z(q[14]), each with probability p, independent
  ∂T ≔ the bits of d that T flips
  L(T) ≔ 1 if T changes the sign of X̄(q), otherwise 0
  χ·v ≔ the XOR of the bits of v where χ is 1

  1  { q : Fifteen, X̄(q) = 1 } q, d ← Distill15(q) with errors T { d = ∂T, X̄(q) = (−1)^L(T) }
       by H-flow
  2  ∀ T: E ⇔ L(T) = 1
       by H-weaken
  3  ∀ χ ∈ 𝔹⁴: m places flip χ·∂T, with m = 0 for 1 χ, m = 8 for 15 χ
       by the kernel: the kernel counts the places for each χ
  4  ℙ[ ∂T = 0 ] = (1 + 15·(1 − 2·p)⁸)/16
       by H-sum, line 3: ℙ[ v = 0 ] is the mean of all (−1)^(χ·v), and each of the m places has a factor of its own
  5  ∀ χ ∈ 𝔹⁵: m places flip χ·(∂T, L(T)), with m = 0 for 1 χ, m = 7 for 15 χ, m = 8 for 15 χ, m = 15 for 1 χ
       by the kernel: the kernel counts the places for each χ
  6  ℙ[ ∂T = 0 ∧ L(T) = 0 ] = (1 + 15·(1 − 2·p)⁷ + 15·(1 − 2·p)⁸ + (1 − 2·p)¹⁵)/32
       by H-sum, line 5: ℙ[ v = 0 ] is the mean of all (−1)^(χ·v), and each of the m places has a factor of its own
  7  ℙ[ L(T) = 1 | ∂T = 0 ] = (1 − 15·(1 − 2·p)⁷ + 15·(1 − 2·p)⁸ − (1 − 2·p)¹⁵)/(2·(1 + 15·(1 − 2·p)⁸))
       by H-minus, lines 4 and 6: without the kept shots with L(T) = 0
  ∴  the theorem, by Born's rule, lines 2, 4 and 7
```

</details>

<details><summary>2108.10457: what the theorems say and a derivation</summary>

The paper decodes with its own minimum-weight matching program, without correlations, which is not public. Each theorem is about every decoder whose set of edges is at most 1/100 heavier than a lightest one. Blossom is proved to be one. For PyMatching, in place of the paper's program, this is tested, not proved: for samples of patterns. The upper end adds up chains of errors. The lower end holds for every decoder that gets the checks of the kind of L. `3.0935803e-04 ≤ (1 − (1 − 2·ℙ[ c ≠ L ])^(1/3))/2 ≤ 3.9297545e-04`

The derivation of SurfaceX_0_0003, line by line:

```text
theorem SurfaceX_0_0003 (p : ℝ)
p = 3/10000
{ any state }
{ 9.275·10⁻⁴ ≤ ℙ[ c ≠ L ] ≤ 0.001178 }
L, s, e ← Memory(3, 9)(0)
  q : Surface(3), one logical qubit, prepared with X̄(q) = 1
  (−1)^s[r, i] ≔ S[i](q), measured in round r | r ∈ {0..8}, i ∈ {0..7}
  (−1)^L ≔ X̄(q), measured at the end
  (−1)^e[i] ≔ (−1)^s[8, i] · S[i](q), measured at the end | i ∈ {0..3}
SI1000(p)
d ≔ s[0, i] | i ∈ {0..3}, s[r, i] ⊕ s[r + 1, i] | r ∈ {0..7}, i ∈ {0..3}, e[i] | i ∈ {0..3}
c ← D(d), for Blossom and every other decoder D with
  c = L(C), where ∂C = d, and C is at most 1/100 heavier than a lightest such set of edges
  an edge with the probability P under SI1000(p) weighs ln((1 − P)/P)

where
  E ≔ c ≠ L
  T ≔ the errors that happen
  ∂T ≔ the bits of d that T flips
  L(T) ≔ 1 if T changes whether c = L, otherwise 0
  C ≔ a set of edges; ∂C and L(C) are what its edges flip together
  near(s) ≔ the sets C with ∂C = s that are at most 1/100 heavier than any other such set

  1  { any state } L, s, e ← Memory(3, 9)(0) with errors T { d = ∂T, L(T) = L }
       by H-flow
  2  ∀ s: { s = d } D { c = L(C) for a C ∈ near(s) }
       by H-decoder: the theorem asks this of D
  3  ∀ s: { s = d } Blossom { c = L(C) for a C ∈ near(s) }
       by H-decoder
  4  for every decoder that reads d: ℙ[E] ≥ 9.275·10⁻⁴
       by H-sum: the kernel adds up a lower end for each value of ∂T
  5  ℙ[ L(C) ≠ L(T) for a C ∈ near(∂T) ] ≤ 0.001178
       by H-sum: the kernel adds up all values of ∂T
  6  ℙ[E] ≥ 9.275·10⁻⁴
       by H-weaken, line 4
  7  ℙ[E] ≤ 0.001178
       by H-weaken, lines 2 and 5: c = L(C) for one such C
  ∴  the theorem, by Born's rule, lines 6 and 7
```

</details>

<details><summary>2208.05601: what the theorems say and a derivation</summary>

Proved; the published value is outside the proved ends: d = 3, Shor, p = 0.01: published 3.24, proved 3.2168; d = 3, Shor, p = 1.0: published 3.96, proved 3.9534; d = 3, adaptive weak, p = 1.0: published 1.99, proved 1.9844; d = 5, adaptive strong, p = 0.01: published 4.96, proved 4.9656 to 4.9802. The paper gives no error and no number of shots for its averages. Its error rates are samples, and the proved ends lie inside the bounds that the paper draws. A pseudothreshold is where the error rate is 2/3·p. Up to the first of two values of p it is at most this, and from the second one to p = 0.01 at least this. A search has found the two. For the averages at distance 5 to 9 the mean has two proved ends, for every p up to 0.01 at distance 5 and for large p at each distance. `L(p) ≤ ℙ[E] ≤ L(p) + 1.00·10¹⁷·p⁹ for all p ≤ 0.01, where L(p) = 350956·(p/15)²·(1 − p)²⁸⁶ + …`, `2.017702367 ≤ 𝔼[ rounds ] ≤ 2.017702369 at p = 0.0001`, `8.9732 ≤ 𝔼[ rounds ] ≤ 8.9814 at p = 1/100, and for every p ≤ 1/100 by a formula`, `8.9999 ≤ 𝔼[ rounds ] ≤ 9 for 1/10 ≤ p ≤ 1`

The derivation of ShorRate, line by line:

```text
theorem ShorRate (p : ℝ) (x : 𝔹)
0 ≤ p ≤ 0.01
{ q : Color(3), Z̄(q) = (−1)^x }
{ L(p) ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ L(p) + 99325722910333920·p⁹ }
  L(p) = 350956·(p/15)²·(1 − p)²⁸⁶ + 1629011296·(p/15)³·(1 − p)²⁸⁵ + 3043931038924·(p/15)⁴·(1 − p)²⁸⁴ + 3522846349800936·(p/15)⁵·(1 − p)²⁸³ + 2992955897449568228·(p/15)⁶·(1 − p)²⁸² + 2029367467756456896336·(p/15)⁷·(1 − p)²⁸¹ + 1152552679635299934345756·(p/15)⁸·(1 − p)²⁸⁰
(q, u ← Shor(q)) ∥ CatGates(p, data)
  q, a ← ShorRound(q)
  q, b ← ShorRound(q)
  if a ≠ b {
    q, c ← ShorRound(q)
    if b ≠ c {
      q, d ← ShorRound(q)
      u ← d
    } else {
      u ← c
    }
  } else {
    u ← b
  }
  ShorRound(q) : (q, s) ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..5}
  data ≔ {q[i] | i ∈ {0..6}}
(q, s ← Checks(q)) ∥ nothing
  Checks(q) : (q, s) ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..5}
f ← Lookup(u[3..5])
g ← Lookup(u[3..5] ⊕ s[3..5])

  1  Lookup: 000 ↦ 0, 100 ↦ 1, 010 ↦ 1, 110 ↦ 1, 001 ↦ 0, 101 ↦ 0, 011 ↦ 0, 111 ↦ 0
       by H-decoder
  2  L(p) ≤ ℙ[ a ≠ b ∧ b ≠ c ∧ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ L(p) + 33108574303444640·p⁹,  L(p) = 285034·(p/15)²·(1 − p)²⁸⁶ + 1449337519·(p/15)³·(1 − p)²⁸⁵ + 2795908564957·(p/15)⁴·(1 − p)²⁸⁴ + 3288746045851134·(p/15)⁵·(1 − p)²⁸³ + 2822388345922123992·(p/15)⁶·(1 − p)²⁸² + 1927005313053616818173·(p/15)⁷·(1 − p)²⁸¹ + 1099908661156563565621771·(p/15)⁸·(1 − p)²⁸⁰
       by H-sum, line 1: the kernel counts the errors of the calls on this way, once for all p
  3  L(p) ≤ ℙ[ a ≠ b ∧ b = c ∧ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ L(p) + 33108574303444640·p⁹,  L(p) = 52800·(p/15)²·(1 − p)²⁸⁶ + 138168439·(p/15)³·(1 − p)²⁸⁵ + 182423935631·(p/15)⁴·(1 − p)²⁸⁴ + 164572031030966·(p/15)⁵·(1 − p)²⁸³ + 114742927040791862·(p/15)⁶·(1 − p)²⁸² + 66058305869004178117·(p/15)⁷·(1 − p)²⁸¹ + 32701582945095366726477·(p/15)⁸·(1 − p)²⁸⁰
       by H-sum, line 1: the kernel counts the errors of the calls on this way, once for all p
  4  L(p) ≤ ℙ[ a = b ∧ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ L(p) + 33108574303444640·p⁹,  L(p) = 13122·(p/15)²·(1 − p)²⁸⁶ + 41505338·(p/15)³·(1 − p)²⁸⁵ + 65598538336·(p/15)⁴·(1 − p)²⁸⁴ + 69528272918836·(p/15)⁵·(1 − p)²⁸³ + 55824624486652374·(p/15)⁶·(1 − p)²⁸² + 36303848833835900046·(p/15)⁷·(1 − p)²⁸¹ + 19942435533641001997508·(p/15)⁸·(1 − p)²⁸⁰
       by H-sum, line 1: the kernel counts the errors of the calls on this way, once for all p
  5  L(p) ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ L(p) + 99325722910333920·p⁹,  L(p) = 350956·(p/15)²·(1 − p)²⁸⁶ + 1629011296·(p/15)³·(1 − p)²⁸⁵ + 3043931038924·(p/15)⁴·(1 − p)²⁸⁴ + 3522846349800936·(p/15)⁵·(1 − p)²⁸³ + 2992955897449568228·(p/15)⁶·(1 − p)²⁸² + 2029367467756456896336·(p/15)⁷·(1 − p)²⁸¹ + 1152552679635299934345756·(p/15)⁸·(1 − p)²⁸⁰
       by H-ways, lines 2, 3 and 4: each run takes one of these ways
  ∴  the theorem, by Born's rule, line 5

and so, by arithmetic,
  p = 0.0001: 1.56332·10⁻⁵ ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 1.56333·10⁻⁵
  p = 0.0001259: 2.47936·10⁻⁵ ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 2.47937·10⁻⁵
  p = 0.0001585: 3.93227·10⁻⁵ ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 3.93228·10⁻⁵
  p = 0.0001995: 6.23493·10⁻⁵ ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 6.23494·10⁻⁵
  p = 0.0002512: 9.89513·10⁻⁵ ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 9.89514·10⁻⁵
  p = 0.0003162: 1.56973·10⁻⁴ ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 1.56974·10⁻⁴
  p = 0.0003981: 2.49172·10⁻⁴ ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 2.49173·10⁻⁴
  p = 0.0005012: 3.95587·10⁻⁴ ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 3.95588·10⁻⁴
  p = 0.000631: 6.28146·10⁻⁴ ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 6.28147·10⁻⁴
  p = 0.0007943: 9.97234·10⁻⁴ ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 9.97235·10⁻⁴
  p = 0.001: 0.00158353 ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 0.00158354
  p = 0.001259: 0.00251377 ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 0.00251378
  p = 0.001585: 0.00398670 ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 0.00398672
  p = 0.001995: 0.00630987 ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 0.00630993
  0 ≤ p ≤ 0.0004238: ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 2/3·p
  0.0004239 ≤ p ≤ 0.01: ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≥ 2/3·p
```

</details>

<details><summary>2302.12292: what the theorems say and a derivation</summary>

A shot is kept if no check of the first rounds fires. This number needs no decoder. `2.735500e-01 ≤ ℙ[ d = 0 ] ≤ 2.735501e-01 at p = 1/500`

The derivation of HookX5_2, line by line:

```text
theorem HookX5_2 (p : ℝ)
0 ≤ p ≤ 1/500
{ any state }
{ (1 − p/10)⁵⁰⁰·(1 − p)¹⁴⁹·(1 − 2·p)¹²³·(1 − 5·p)⁴⁸·(1 + 33.0666·p + 3290.29·p² + 137374·p³ + 7135440·p⁴ + 295757000·p⁵ + 12161900000·p⁶)
  ≤ ℙ[ d = 0 ] ≤
  (1 − p/10)⁵⁰⁰·(1 − p)¹⁴⁹·(1 − 2·p)¹²³·(1 − 5·p)⁴⁸·(1 + 33.0667·p + 3290.29·p² + 137375·p³ + 7135450·p⁴ + 295758000·p⁵ + 12162000000·p⁶ + 501275000000·p⁷) }
q, s ← Hook(5, 2, 0)()
  q : Surface(5), one logical qubit
SI1000M(p)
d ≔ s[0, i] | i ∈ {0..2}, s[0, i] | i ∈ {4..5}, s[0, 8], s[0, 11], s[0, 18], s[0, 20],
  s[0, i] | i ∈ {22..23}, s[0, i] ⊕ s[1, i] | i ∈ {0..23}
no decoder

where
  T ≔ the errors that happen
  ∂T ≔ the bits of d that T flips
  P₀ ≔ (1 − p/10)⁵⁰⁰·(1 − p)¹⁴⁹·(1 − 2·p)¹²³·(1 − 5·p)⁴⁸

  1  { any state } q, s ← Hook(5, 2, 0)() with errors T { d = ∂T }
       by H-flow
  2  ℙ[ ∂T = 0 ] = P₀·(N₀ + N₁·(p/30) + N₂·(p/30)² + …),  all Nₖ ≥ 0,  N₀, …, N₆ = 1, 992, 2961261, 3709113236, 5779707578427, 7186911488080992, 8866060950465481604
       by H-sum: a sum over all sets χ of bits. With −2ᵇ for p/L, the numbers Nₖ are the digits of its value
  3  ℙ[ ∂T = 0 ] ≤ 0.27355006251  for p = 1/500
       by H-sum: the same sum at the largest p
  4  ℙ[ ∂T = 0 ] ≥ (1 − p/10)⁵⁰⁰·(1 − p)¹⁴⁹·(1 − 2·p)¹²³·(1 − 5·p)⁴⁸·(1 + 33.0666·p + 3290.29·p² + 137374·p³ + 7135440·p⁴ + 295757000·p⁵ + 12161900000·p⁶)
       by H-weaken, lines 2 and 3: the first numbers Nₖ, and the largest p for all the others
  5  ℙ[ ∂T = 0 ] ≤ (1 − p/10)⁵⁰⁰·(1 − p)¹⁴⁹·(1 − 2·p)¹²³·(1 − 5·p)⁴⁸·(1 + 33.0667·p + 3290.29·p² + 137375·p³ + 7135450·p⁴ + 295758000·p⁵ + 12162000000·p⁶ + 501275000000·p⁷)
       by H-weaken, lines 2 and 3: the first numbers Nₖ, and the largest p for all the others
  ∴  the theorem, by Born's rule, lines 4 and 5
```

</details>

<details><summary>2305.00784: what the theorems say and a derivation</summary>

Proved; the published value is outside the proved ends: code = Steane, protocol = unmodified: published 0.0021927, proved 0.0021613 to 0.0021614. The logical error rate has two proved ends for every p up to 0.01. They show that the pseudothreshold is between two neighbouring values of p. For the Steane code the paper has 0.0021927, and the proved ends are 0.0021613 and 0.0021614: 1.4 % apart. The paper gives no error for its value, so this number is not counted. `L(p) ≤ ℙ[E] ≤ L(p) + 51692149080·p⁸ for all p ≤ 0.01, where L(p) = 67472·(p/15)²·(1 − p)⁶⁴ + …`

The derivation of FlagRate, line by line:

```text
theorem FlagRate (p : ℝ)
0 ≤ p ≤ 0.01
{ q : Five, r : 𝒬, X̄(q)·X(r) = 1, Z̄(q)·Z(r) = 1 }
{ L(p) ≤ ℙ[ XXXXX(q)·X(r) ≠ (−1)^x ∨ ZZZZZ(q)·Z(r) ≠ (−1)^z ] ≤ L(p) + 51692149080·p⁸ }
  L(p) = 67472·(p/15)²·(1 − p)⁶⁴ + 44586472·(p/15)³·(1 − p)⁶³ + 15017279308·(p/15)⁴·(1 − p)⁶² + 3425434425344·(p/15)⁵·(1 − p)⁶¹ + 593064558259780·(p/15)⁶·(1 − p)⁶⁰ + 82829969967511256·(p/15)⁷·(1 − p)⁵⁹
(q, x, z ← CorrectTwice(q)) ∥ FlagGates(p)
  CorrectTwice(q) : (q, x, z) ⊨ X̄(q) ↦ XXXXX(q), Z̄(q) ↦ ZZZZZ(q)

where
  E ≔ XXXXX(q)·X(r) ≠ (−1)^x ∨ ZZZZZ(q)·Z(r) ≠ (−1)^z
  r[0], r[1], … ≔ the results of the run, one after the other

  1  L(p) ≤ ℙ[ r[1] = 1 ∧ E ] ≤ L(p) + 5743572120·p⁸,  L(p) = 6140·(p/15)²·(1 − p)⁶⁴ + 5144980·(p/15)³·(1 − p)⁶³ + 2123766468·(p/15)⁴·(1 − p)⁶² + 576119704436·(p/15)⁵·(1 − p)⁶¹ + 115589517784676·(p/15)⁶·(1 − p)⁶⁰ + 18300100821018772·(p/15)⁷·(1 − p)⁵⁹
       by H-sum: the kernel carries each error through this way, and sums over all sets of places
  2  L(p) ≤ ℙ[ r[1] = 0 ∧ r[0] = 1 ∧ E ] ≤ L(p) + 5743572120·p⁸,  L(p) = 6532·(p/15)²·(1 − p)⁶⁴ + 5213096·(p/15)³·(1 − p)⁶³ + 2055836040·(p/15)⁴·(1 − p)⁶² + 534246245224·(p/15)⁵·(1 − p)⁶¹ + 102931456262024·(p/15)⁶·(1 − p)⁶⁰ + 15683394103511464·(p/15)⁷·(1 − p)⁵⁹
       by H-sum: the kernel carries each error through this way, and sums over all sets of places
  3  L(p) ≤ ℙ[ r[1] = 0 ∧ r[0] = 0 ∧ r[1] ⊕ r[3] = 1 ∧ E ] ≤ L(p) + 5743572120·p⁸,  L(p) = 6872·(p/15)²·(1 − p)⁶⁴ + 5149632·(p/15)³·(1 − p)⁶³ + 1909163488·(p/15)⁴·(1 − p)⁶² + 467317581568·(p/15)⁵·(1 − p)⁶¹ + 85021060922272·(p/15)⁶·(1 − p)⁶⁰ + 12269050596030016·(p/15)⁷·(1 − p)⁵⁹
       by H-sum: the kernel carries each error through this way, and sums over all sets of places
  4  L(p) ≤ ℙ[ r[1] = 0 ∧ r[0] = 0 ∧ r[1] ⊕ r[3] = 0 ∧ r[0] ⊕ r[2] = 1 ∧ E ] ≤ L(p) + 5743572120·p⁸,  L(p) = 9079·(p/15)²·(1 − p)⁶⁴ + 6402860·(p/15)³·(1 − p)⁶³ + 2241573644·(p/15)⁴·(1 − p)⁶² + 519630799212·(p/15)⁵·(1 − p)⁶¹ + 89758332713660·(p/15)⁶·(1 − p)⁶⁰ + 12324901688320876·(p/15)⁷·(1 − p)⁵⁹
       by H-sum: the kernel carries each error through this way, and sums over all sets of places
  5  L(p) ≤ ℙ[ r[1] = 0 ∧ r[0] = 0 ∧ r[1] ⊕ r[3] = 0 ∧ r[0] ⊕ r[2] = 0 ∧ r[3] ⊕ r[5] = 1 ∧ E ] ≤ L(p) + 5743572120·p⁸,  L(p) = 7258·(p/15)²·(1 − p)⁶⁴ + 4732254·(p/15)³·(1 − p)⁶³ + 1539466734·(p/15)⁴·(1 − p)⁶² + 333442167646·(p/15)⁵·(1 − p)⁶¹ + 54133588970574·(p/15)⁶·(1 − p)⁶⁰ + 7029926257628862·(p/15)⁷·(1 − p)⁵⁹
       by H-sum: the kernel carries each error through this way, and sums over all sets of places
  6  L(p) ≤ ℙ[ r[1] = 0 ∧ r[0] = 0 ∧ r[1] ⊕ r[3] = 0 ∧ r[0] ⊕ r[2] = 0 ∧ r[3] ⊕ r[5] = 0 ∧ r[2] ⊕ r[4] = 1 ∧ E ] ≤ L(p) + 5743572120·p⁸,  L(p) = 10387·(p/15)²·(1 − p)⁶⁴ + 6375352·(p/15)³·(1 − p)⁶³ + 1954824072·(p/15)⁴·(1 − p)⁶² + 399647235608·(p/15)⁵·(1 − p)⁶¹ + 61332166117272·(p/15)⁶·(1 − p)⁶⁰ + 7540163523525112·(p/15)⁷·(1 − p)⁵⁹
       by H-sum: the kernel carries each error through this way, and sums over all sets of places
  7  L(p) ≤ ℙ[ r[1] = 0 ∧ r[0] = 0 ∧ r[1] ⊕ r[3] = 0 ∧ r[0] ⊕ r[2] = 0 ∧ r[3] ⊕ r[5] = 0 ∧ r[2] ⊕ r[4] = 0 ∧ r[5] ⊕ r[7] = 1 ∧ E ] ≤ L(p) + 5743572120·p⁸,  L(p) = 7000·(p/15)²·(1 − p)⁶⁴ + 3980298·(p/15)³·(1 − p)⁶³ + 1131133270·(p/15)⁴·(1 − p)⁶² + 215236407186·(p/15)⁵·(1 − p)⁶¹ + 30958287545598·(p/15)⁶·(1 − p)⁶⁰ + 3598646554601594·(p/15)⁷·(1 − p)⁵⁹
       by H-sum: the kernel carries each error through this way, and sums over all sets of places
  8  L(p) ≤ ℙ[ r[1] = 0 ∧ r[0] = 0 ∧ r[1] ⊕ r[3] = 0 ∧ r[0] ⊕ r[2] = 0 ∧ r[3] ⊕ r[5] = 0 ∧ r[2] ⊕ r[4] = 0 ∧ r[5] ⊕ r[7] = 0 ∧ r[4] ⊕ r[6] = 1 ∧ E ] ≤ L(p) + 5743572120·p⁸,  L(p) = 12179·(p/15)²·(1 − p)⁶⁴ + 6242306·(p/15)³·(1 − p)⁶³ + 1619117234·(p/15)⁴·(1 − p)⁶² + 283783132002·(p/15)⁵·(1 − p)⁶¹ + 37852076210882·(p/15)⁶·(1 − p)⁶⁰ + 4101118997038050·(p/15)⁷·(1 − p)⁵⁹
       by H-sum: the kernel carries each error through this way, and sums over all sets of places
  9  L(p) ≤ ℙ[ r[1] = 0 ∧ r[0] = 0 ∧ r[1] ⊕ r[3] = 0 ∧ r[0] ⊕ r[2] = 0 ∧ r[3] ⊕ r[5] = 0 ∧ r[2] ⊕ r[4] = 0 ∧ r[5] ⊕ r[7] = 0 ∧ r[4] ⊕ r[6] = 0 ∧ E ] ≤ L(p) + 5743572120·p⁸,  L(p) = 2025·(p/15)²·(1 − p)⁶⁴ + 1345694·(p/15)³·(1 − p)⁶³ + 442398358·(p/15)⁴·(1 − p)⁶² + 96011152462·(p/15)⁵·(1 − p)⁶¹ + 15488071732822·(p/15)⁶·(1 − p)⁶⁰ + 1982667425836510·(p/15)⁷·(1 − p)⁵⁹
       by H-sum: the kernel carries each error through this way, and sums over all sets of places
 10  L(p) ≤ ℙ[ E ] ≤ L(p) + 51692149080·p⁸,  L(p) = 67472·(p/15)²·(1 − p)⁶⁴ + 44586472·(p/15)³·(1 − p)⁶³ + 15017279308·(p/15)⁴·(1 − p)⁶² + 3425434425344·(p/15)⁵·(1 − p)⁶¹ + 593064558259780·(p/15)⁶·(1 − p)⁶⁰ + 82829969967511256·(p/15)⁷·(1 − p)⁵⁹
       by H-ways, lines 1, 2, 3, 4, 5, 6, 7, 8 and 9: each run takes exactly one way
  ∴  the theorem, by Born's rule, line 10

and so, by arithmetic,
  0 ≤ p ≤ 0.0035801: ℙ[E] ≤ p
  0.0035802 ≤ p ≤ 0.01: ℙ[E] ≥ p
```

</details>

<details><summary>2307.10147: what the theorems say and a derivation</summary>

The paper decodes with PyMatching. Each theorem is about every decoder whose set of edges is at most 1/100 heavier than a lightest one. Blossom is proved to be one. For PyMatching this is tested, not proved: for all patterns of the 3 × 3 patches, and for samples of patterns of the others. The published numbers are samples. For the four patches 3 × 3, Z 5 × 3 and X 3 × 5 Lean adds up all patterns of detectors, so the ends are close to each other, and the samples lie a little outside: 0.3 and 0.4 % below, and 0.09 and 0.05 % above. Their own error is 14 to 17 %, if the paper took the P^−1.5 shots that it names as the least. For the other ten patches the ends are a factor of 2 to 5.5 apart, and the samples lie between them. The lower end holds for every decoder. In these theorems X and Z are exchanged compared with the paper: its basis X is the memory of Z̄ here, and its basis Z the memory of X̄. After this exchange every error flips the same detectors with the same probability as in the circuits of the authors. This is tested for the ten patches whose circuits we have: all but 5 × 5 and 7 × 7. `3.5212610e-04 ≤ ℙ[ c ≠ L ] ≤ 3.5212630e-04`, `4.5583479e-06 ≤ ℙ[ c ≠ L ] ≤ 1.1298000e-05`

The derivation of Memory33Z, line by line:

```text
theorem Memory33Z (p : ℝ)
p = 1/1000
{ any state }
{ 3.521261·10⁻⁴ ≤ ℙ[ c ≠ L ] ≤ 3.521263·10⁻⁴ }
L, s, e ← Memory(3, 3, 2)(0)
  q : SurfaceRectangle(3, 3), one logical qubit, prepared with Z̄(q) = 1
  (−1)^s[r, i] ≔ S[i](q), measured in round r | r ∈ {0..1}, i ∈ {0..7}
  (−1)^L ≔ Z̄(q), measured at the end
  (−1)^e[i] ≔ (−1)^s[1, i + 4] · S[i + 4](q), measured at the end | i ∈ {0..3}
OneTenth(p)
d ≔ s[0, i] | i ∈ {4..7}, s[0, i] ⊕ s[1, i] | i ∈ {0..7}, e[i] | i ∈ {0..3}
c ← D(d), for Blossom and every other decoder D with
  c = L(C), where ∂C = d, and C is at most 1/100 heavier than a lightest such set of edges
  an edge with the probability P under OneTenth(p) weighs ln((1 − P)/P)

where
  E ≔ c ≠ L
  T ≔ the errors that happen
  ∂T ≔ the bits of d that T flips
  L(T) ≔ 1 if T changes whether c = L, otherwise 0
  C ≔ a set of edges; ∂C and L(C) are what its edges flip together
  near(s) ≔ the sets C with ∂C = s that are at most 1/100 heavier than any other such set

  1  { any state } L, s, e ← Memory(3, 3, 2)(0) with errors T { d = ∂T, L(T) = L }
       by H-flow
  2  ∀ s: { s = d } D { c = L(C) for a C ∈ near(s) }
       by H-decoder: the theorem asks this of D
  3  ∀ s: { s = d } Blossom { c = L(C) for a C ∈ near(s) }
       by H-decoder
  4  ℙ[ L(C) ≠ L(T) for every C ∈ near(∂T) ] ≥ 3.521261·10⁻⁴
       by H-sum: the kernel adds up all values of ∂T
  5  ℙ[ L(C) ≠ L(T) for a C ∈ near(∂T) ] ≤ 3.521263·10⁻⁴
       by H-sum: the kernel adds up all values of ∂T
  6  ℙ[E] ≥ 3.521261·10⁻⁴
       by H-weaken, lines 2 and 4: c = L(C) for one such C
  7  ℙ[E] ≤ 3.521263·10⁻⁴
       by H-weaken, lines 2 and 5: c = L(C) for one such C
  ∴  the theorem, by Born's rule, lines 6 and 7
```

</details>

<details><summary>2404.07482: what the theorems say and a derivation</summary>

The flips occur twice, as in the authors' program: before the round and before the last measurement. The text of the paper describes one round. The three published numbers are samples, 0.08, 0.3 and 0.13 % below the lower ends, and their own 99 % intervals are ±0.5, ±3.8 and ±3.8 %. For d = 3 the number can be derived by hand: if one round fails with the probability r = 0.09204288, one of the two fails, and not both, with 2·r·(1 − r) = 0.16714198. On each lattice all sets of one size are equally likely, so the lightest sets of the paper are the smallest ones: this is proved. The paper does not say how ties are broken, so the ends are for every way to break them. That algorithm 1 of the paper with PyMatching is such a decoder is tested for every d, not proved. `1.671419e-01 ≤ ℙ[E] ≤ 1.671420e-01 at p = 2/25`, `3.960465e-03 ≤ ℙ[E] ≤ 4.065264e-03 at p = 1/50`, `4.773983e-02 ≤ ℙ[E] ≤ 4.920066e-02 at p = 1/20`

The derivation of ColorFlips3, line by line:

```text
theorem ColorFlips3 (p : ℝ)
p = 2/25
{ q : Color(3), Z̄(q) = 1 }
{ 0.1671419 ≤ ℙ[ Z̄(q) ≠ (−1)^c ] ≤ 0.167142 }
(q, s ← Checks(q)) ∥ Flip(p)
(q, d ← Changes(q, s)) ∥ Flip(p)
c ← D(d), for ColorMatching and every other decoder D with
  c = L(V[a]) for a color a with the least |V[a]| of the three colors
  V[a] ≔ a smallest set of errors with ∂V[a] = d and V[a] without a = E[a]
  E[a] ≔ a smallest set of parts e without a of errors e, with ∂E[a] = d without a
  V without a ≔ ⊕ {e without a | e ∈ V}: equal parts cancel in pairs, and empty ones do not count
  d without a, e without a ≔ the bits of d, or those that the error e flips, but not those of the color a; d[i] has the color i mod 3

where
  E ≔ Z̄(q) ≠ (−1)^c
  T ≔ the errors that happen
  ∂T ≔ the bits of d that T flips
  L(T) ≔ 1 if T changes the sign of Z̄(q), otherwise 0
  answers(s) ≔ the values c = L(V[a]) for d = s: one for each choice among equally small sets

  1  { q : Color(3), Z̄(q) = 1 } q, s ← Checks(q) ; q, d ← Changes(q, s) with errors T { d = ∂T, Z̄(q) = (−1)^L(T) }
       by H-flow
  2  ∀ s: { s = d } D { c ∈ answers(s) }
       by H-decoder
  3  ∀ s: { s = d } ColorMatching { c ∈ answers(s) }
       by H-decoder
  4  ℙ[ c ≠ L(T) for every c ∈ answers(∂T) ] ≥ 0.1671419
       by H-sum
  5  ℙ[ c ≠ L(T) for a value c ∈ answers(∂T) ] ≤ 0.167142
       by H-sum
  6  ℙ[E] ≥ 0.1671419
       by H-weaken, lines 2 and 4
  7  ℙ[E] ≤ 0.167142
       by H-weaken, lines 2 and 5
  ∴  the theorem, by Born's rule, lines 6 and 7
```

</details>

<details><summary>2407.13826: what the theorems say and a derivation</summary>

The paper decodes with PyMatching. Each theorem is about every decoder whose set of edges is at most 1/100 heavier than a lightest one, or 1/28 for the memory with two ancillas. Blossom is proved to be one. For PyMatching this is tested, not proved: for samples of patterns. The upper end adds up chains of errors. The lower end holds for every decoder that gets the same results: it is from pairs of sets of errors that look the same and differ in L, or it adds up what the best decoder loses in regions of the detectors. The checks of the other kind are measured, too, but no error of one place flips only them and L, so matching does not use them for L. `2.7670000e-03 ≤ ℙ[ c ≠ L ] ≤ 5.1090000e-03`

The derivation of Stability4OneBiased1_0_0014, line by line:

```text
theorem Stability4OneBiased1_0_0014 (p : ℝ)
p = 7/5000
{ any state }
{ 0.002767 ≤ ℙ[ c ≠ L ] ≤ 0.005109 }
L, d, e ← Stability(4, 4, 1)()
Biased1(p)
c ← D(d), for Blossom and every other decoder D with
  c = L(C), where ∂C = d, and C is at most 1/100 heavier than a lightest such set of edges
  an edge with the probability P under Biased1(p) weighs ln((1 − P)/P)

where
  E ≔ c ≠ L
  T ≔ the errors that happen
  ∂T ≔ the bits of d that T flips
  L(T) ≔ 1 if T changes whether c = L, otherwise 0
  C ≔ a set of edges; ∂C and L(C) are what its edges flip together
  near(s) ≔ the sets C with ∂C = s that are at most 1/100 heavier than any other such set

  1  { any state } L, d, e ← Stability(4, 4, 1)() with errors T { d = ∂T, L(T) = L }
       by H-flow
  2  ∀ s: { s = d } D { c = L(C) for a C ∈ near(s) }
       by H-decoder: the theorem asks this of D
  3  ∀ s: { s = d } Blossom { c = L(C) for a C ∈ near(s) }
       by H-decoder
  4  for every decoder that reads d: ℙ[E] ≥ 0.002767
       by H-sum: the kernel adds up a lower end for each value of ∂T
  5  ℙ[ L(C) ≠ L(T) for a C ∈ near(∂T) ] ≤ 0.005109
       by H-sum: the kernel adds up all values of ∂T
  6  ℙ[E] ≥ 0.002767
       by H-weaken, line 4
  7  ℙ[E] ≤ 0.005109
       by H-weaken, lines 2 and 5: c = L(C) for one such C
  ∴  the theorem, by Born's rule, lines 6 and 7
```

</details>

<details><summary>2407.18490: what the theorems say</summary>

The distance ≥ 9 of ⟦625, 25, 9⟧ follows from a theorem about products of codes: the kernel looks at the 2⁵ words of the classical code, and at no error on the 625 qubits. For the other three codes these are 2³, 2³ and 2⁴ words. `⟦117, 9, 4⟧`, `⟦225, 9, 6⟧`, `⟦400, 16, 8⟧`, `⟦625, 25, 9⟧`

</details>

<details><summary>2408.00758: what the theorems say and a derivation</summary>

The paper decodes with PyMatching. Each theorem is about every decoder whose set of edges is at most 1/100 heavier than a lightest one, or 1/50 for 11 rounds. Blossom is proved to be one. For PyMatching this is tested, not proved: for samples of patterns. The upper end adds up chains of errors. The lower end holds for every decoder that gets the same results: it is from pairs of sets of errors that look the same and differ in L, or it adds up what the best decoder loses in regions of the detectors. In the stability experiment L is the product of all Z checks in the first round, which is 1 without errors. The checks of the other kind are measured, too, but no part of an error flips only them and L, so matching does not use them for L. A memory of the paper is two memories, for X̄ and for Z̄, with P = 1 − (1 − P_X)·(1 − P_Z), and there is a theorem about each. The rates of qubits that wait are those of the paper, rounded to 12 digits after the point. `3.4450000e-04 ≤ ℙ[ c ≠ L ] ≤ 7.7080000e-04`

The derivation of Stability5_0_001, line by line:

```text
theorem Stability5_0_001 (p : ℝ)
p = 1/1000
{ any state }
{ 3.445·10⁻⁴ ≤ ℙ[ c ≠ L ] ≤ 7.708·10⁻⁴ }
L, d, e ← Stability(5, 1)()
Durations(p)
c ← D(d), for Blossom and every other decoder D with
  c = L(C), where ∂C = d, and C is at most 1/100 heavier than a lightest such set of edges
  an edge with the probability P under Durations(p) weighs ln((1 − P)/P)

where
  E ≔ c ≠ L
  T ≔ the errors that happen
  ∂T ≔ the bits of d that T flips
  L(T) ≔ 1 if T changes whether c = L, otherwise 0
  C ≔ a set of edges; ∂C and L(C) are what its edges flip together
  near(s) ≔ the sets C with ∂C = s that are at most 1/100 heavier than any other such set

  1  { any state } L, d, e ← Stability(5, 1)() with errors T { d = ∂T, L(T) = L }
       by H-flow
  2  ∀ s: { s = d } D { c = L(C) for a C ∈ near(s) }
       by H-decoder: the theorem asks this of D
  3  ∀ s: { s = d } Blossom { c = L(C) for a C ∈ near(s) }
       by H-decoder
  4  for every decoder that reads d: ℙ[E] ≥ 3.445·10⁻⁴
       by H-sum: the kernel adds up a lower end for each value of ∂T
  5  ℙ[ L(C) ≠ L(T) for a C ∈ near(∂T) ] ≤ 7.708·10⁻⁴
       by H-sum: the kernel adds up all values of ∂T
  6  ℙ[E] ≥ 3.445·10⁻⁴
       by H-weaken, line 4
  7  ℙ[E] ≤ 7.708·10⁻⁴
       by H-weaken, lines 2 and 5: c = L(C) for one such C
  ∴  the theorem, by Born's rule, lines 6 and 7
```

</details>

<details><summary>2409.17595: what the theorems say and a derivation</summary>

No decoder: only the shots with d = 0 count. Each theorem says how often this is, too. The six points of the state T are not among these numbers: the program has T gates there, and no theorem is about them yet. `(318.957·p³ + 21674·p⁴ + 1242030·p⁵ + 53124900·p⁶ + 2145450000·p⁷ + 77817600000·p⁸ + 2635720000000·p⁹ + 83156300000000·p¹⁰)/(1 + 768.165·p² + 10100·p³ + 514219·p⁴ + 13125200·p⁵ + 423144000·p⁶ + 12337300000·p⁷ + 362461000000·p⁸ + 10321900000000·p⁹ + 285557000000000·p¹⁰ + 10197200000000000·p¹¹) ≤ ℙ[ YYYYYYY(q) ≠ 1 | d = 0 ] ≤ (318.958·p³ + 21674.1·p⁴ + 1242040·p⁵ + 53125000·p⁶ + 2145460000·p⁷ + 77817700000·p⁸ + 2635730000000·p⁹ + 83156400000000·p¹⁰ + 10197200000000000·p¹¹)/(1 + 768.164·p² + 10099.9·p³ + 514218·p⁴ + 13125100·p⁵ + 423143000·p⁶ + 12337200000·p⁷ + 362460000000·p⁸ + 10321800000000·p⁹ + 285556000000000·p¹⁰) for all p ≤ 1/100`

The derivation of StateS, line by line:

```text
theorem StateS (p : ℝ)
0 ≤ p ≤ 1/100
{ any state }
{ P₀(p)·k(p) ≤ ℙ[ d = 0 ] ≤ P₀(p)·K(p),
  f(p)/K(p) ≤ ℙ[ YYYYYYY(q) ≠ 1 | d = 0 ] ≤ F(p)/k(p) }
  P₀(p) ≔ (1 − 2·p/3)⁶¹·(1 − 4·p/5)²¹·(1 − 14·p/15)¹⁷·(1 − p)³⁰³
  k(p) ≔ 1 + 768.164·p² + 10099.9·p³ + 514218·p⁴ + 13125100·p⁵ + 423143000·p⁶ + 12337200000·p⁷ + 362460000000·p⁸ + 10321800000000·p⁹ + 285556000000000·p¹⁰
  K(p) ≔ 1 + 768.165·p² + 10100·p³ + 514219·p⁴ + 13125200·p⁵ + 423144000·p⁶ + 12337300000·p⁷ + 362461000000·p⁸ + 10321900000000·p⁹ + 285557000000000·p¹⁰ + 10197200000000000·p¹¹
  f(p) ≔ 318.957·p³ + 21674·p⁴ + 1242030·p⁵ + 53124900·p⁶ + 2145450000·p⁷ + 77817600000·p⁸ + 2635720000000·p⁹ + 83156300000000·p¹⁰
  F(p) ≔ 318.958·p³ + 21674.1·p⁴ + 1242040·p⁵ + 53125000·p⁶ + 2145460000·p⁷ + 77817700000·p⁸ + 2635730000000·p⁹ + 83156400000000·p¹⁰ + 10197200000000000·p¹¹
(q, s, c ← Cultivation(0)()) ∥ Uniform(p)
(q, e ← FinalChecks(q)) ∥ nothing
  q : Color(3), one logical qubit, YYYYYYY(q) = −Ȳ(q)·S[2](q)·S[5](q)
d ≔ s[i] | i ∈ {0..6}, c[i] | i ∈ {0..6}, e[i] | i ∈ {0..5}
no decoder: only the shots with d = 0 count

where
  Ȳ(q) = −YYY(q[0], q[1], q[2])
  S[2](q) = XXXX(q[3], q[4], q[5], q[6])
  S[5](q) = ZZZZ(q[3], q[4], q[5], q[6])
  E ≔ YYYYYYY(q) ≠ 1
  T ≔ the errors that happen
  ∂T ≔ the bits of d that T flips
  L(T) ≔ 1 if T changes the sign of YYYYYYY(q), otherwise 0

  1  { any state } q, s, c ← Cultivation(0)() ; q, e ← FinalChecks(q) with errors T { d = ∂T, YYYYYYY(q) = (−1)^L(T) }
       by H-flow
  2  ∀ T: E ⇔ L(T) = 1
       by the kernel: the event is this comparison
  3  ℙ[ ∂T = 0 ] = P₀(p)·Σ Nₖ·(p/15)ᵏ,  ℙ[ ∂T = 0, L(T) = 1 ] = P₀(p)·Σ Aₖ·(p/15)ᵏ,  0 ≤ Aₖ ≤ Nₖ,  N₀, N₁, … = 1, 0, 172837, 34087366, 26032287354, 9966914345657, 4819867688498972, 2107941725113187194, 928945931370101504881, 396808275664096475924784, 164666493983865975206883626, …,  A₀, A₁, … = 0, 0, 0, 1076481, 1097246913, 943169384394, 605126536866868, 366571415410633991, 199438057104008752082, 101325976589006182950945, 47952149828628727857145825, …
       by H-sum: a sum over all sets χ of results. With −2ᵇ for p/L, the numbers Nₖ are the digits of its value. The same for these results and L(T) gives Nₖ − Aₖ
  4  ℙ[ ∂T = 0 ] ≤ 0.02493317858  for p = 1/100
       by H-sum: the kernel adds up all sets χ of results at this p
  5  ℙ[ ∂T = 0 ] ≥ P₀(p)·k(p)
       by H-weaken, lines 3 and 4: the other Nₖ are at least 0
  6  ℙ[ ∂T = 0 ] ≤ P₀(p)·K(p)
       by H-weaken, lines 3 and 4: all other terms together are at most what is left at the largest p
  7  ℙ[ L(T) = 1 | ∂T = 0 ] ≥ f(p)/K(p)
       by H-weaken, lines 3 and 4: the lower end of ℙ[ ∂T = 0, L(T) = 1 ] and the upper end of ℙ[ ∂T = 0 ]
  8  ℙ[ L(T) = 1 | ∂T = 0 ] ≤ F(p)/k(p)
       by H-weaken, lines 3 and 4: the upper end of ℙ[ ∂T = 0, L(T) = 1 ] and the lower end of ℙ[ ∂T = 0 ]
  ∴  the theorem, by Born's rule, lines 5, 6, 7 and 8
```

</details>

<details><summary>2502.07150: what the theorems say and a derivation</summary>

The paper decodes with PyMatching. Each theorem is about every decoder whose set of edges is at most 1/20 heavier than a lightest one. Blossom is proved to be one. For PyMatching this is tested for every pattern of detectors, not proved. That rounds and codes are independent is an assumption of the paper, and its formula is a part of the theorem. `791.3422·p²·(1 − p)¹³⁹ + 88254.8·p³·(1 − p)¹³⁸ + 4662326·p⁴·(1 − p)¹³⁷ + 160374095·p⁵·(1 − p)¹³⁶ + 4120143416·p⁶·(1 − p)¹³⁵ + 85218961348·p⁷·(1 − p)¹³⁴ ≤ ℙ[ c ≠ L ] ≤ 793.5467·p²·(1 − p)¹³⁹ + 88824.72·p³·(1 − p)¹³⁸ + 4709644·p⁴·(1 − p)¹³⁷ + 162488415·p⁵·(1 − p)¹³⁶ + 4184981331·p⁶·(1 − p)¹³⁵ + 86750835922·p⁷·(1 − p)¹³⁴ + 8840013758548·p⁸·(1 − p)¹³³ for all p ≤ 1/130`, `1.6996252e-01 ≤ 1 − ((1 + (1 − 2·ℙ[ c ≠ L ])^(1/3))/2)⁹ ≤ 1.7170723e-01`

The derivation of Surface3, line by line:

```text
theorem Surface3 (p : ℝ)
0 ≤ p ≤ 1/130
{ any state }
{ a(p) ≤ ℙ[ c ≠ L ] ≤ b(p) }
  a(p) ≔ 791.3422·p²·(1 − p)¹³⁹ + 88254.8·p³·(1 − p)¹³⁸ + 4662326·p⁴·(1 − p)¹³⁷ + 160374095·p⁵·(1 − p)¹³⁶ + 4120143416·p⁶·(1 − p)¹³⁵ + 85218961348·p⁷·(1 − p)¹³⁴
  b(p) ≔ 793.5467·p²·(1 − p)¹³⁹ + 88824.72·p³·(1 − p)¹³⁸ + 4709644·p⁴·(1 − p)¹³⁷ + 162488415·p⁵·(1 − p)¹³⁶ + 4184981331·p⁶·(1 − p)¹³⁵ + 86750835922·p⁷·(1 − p)¹³⁴ + 8840013758548·p⁸·(1 − p)¹³³
L, s, e ← Memory(3, 3)(0)
  q : Surface(3), one logical qubit, prepared with Z̄(q) = 1
  (−1)^s[r, i] ≔ S[i](q), measured in round r | r ∈ {0..2}, i ∈ {0..7}
  (−1)^L ≔ Z̄(q), measured at the end
  (−1)^e[i] ≔ (−1)^s[2, i + 4] · S[i + 4](q), measured at the end | i ∈ {0..3}
FourRates(p)
d ≔ s[0, i] | i ∈ {4..7}, s[r, i] ⊕ s[r + 1, i] | r ∈ {0..1}, i ∈ {0..7}, e[i] | i ∈ {0..3}
c ← D(d), for Blossom and every other decoder D with
  c = L(C), where ∂C = d, and C is at most 1/20 heavier than a lightest such set of edges
  an edge weighs ln((1 − P)/P), where P is its probability under FourRates(p′), for one p′ with 0 < p′ ≤ 1/130

where
  E ≔ c ≠ L
  T ≔ the errors that happen
  ∂T ≔ the bits of d that T flips
  L(T) ≔ 1 if T changes whether c = L, otherwise 0
  C ≔ a set of edges; ∂C and L(C) are what its edges flip together
  near(s, p′) ≔ the sets C with ∂C = s that are at most 1/20 heavier than any other such set, with the weights for p′
  p′ ≔ a value with 0 < p′ ≤ 1/130

  1  { any state } L, s, e ← Memory(3, 3)(0) with errors T { d = ∂T, L(T) = L }
       by H-flow
  2  for one p′, ∀ s: { s = d } D { c = L(C) for a C ∈ near(s, p′) }
       by H-decoder: the theorem asks this of D
  3  for one p′, ∀ s: { s = d } Blossom { c = L(C) for a C ∈ near(s, p′) }
       by H-decoder
  4  ℙ[ L(C) ≠ L(T) for every p′ and every C ∈ near(∂T, p′) ] ≥ a(p)
       by H-sum: for k = 0, 1, 2, … errors, the kernel counts the ways to flip each ∂T with L(T)
  5  ℙ[ L(C) ≠ L(T) for a p′ and a C ∈ near(∂T, p′) ] ≤ b(p)
       by H-sum: for k = 0, 1, 2, … errors, the kernel counts the ways to flip each ∂T with L(T), and the last term is for more errors
  6  ℙ[E] ≥ a(p)
       by H-weaken, lines 2 and 4: c = L(C) for one such C
  7  ℙ[E] ≤ b(p)
       by H-weaken, lines 2 and 5: c = L(C) for one such C
  ∴  the theorem, by Born's rule, lines 6 and 7
```

</details>

<details><summary>2511.15177: what the theorems say and a derivation</summary>

The rates and the shares are about every decoder that answers with a set of the fewest flips: so the paper defines a minimum-weight decoder. `Fewest` and `Blossom` are proved to be such. That PyMatching, which the paper uses, is one is not proved. Several smallest sets can flip different logical operators, and the paper does not say which one its decoder takes. So both ends are apart: by 21 to 31 % for P(p) of RT(6), and by up to a factor of 5.7 for f(5) of UT(6). f(3) of UT(6) is exactly 120/59640. This is the formula of the paper; the point in its figure is a sample, 12 % below, and its error bar contains the exact value. P(0.002) of RT(6) is a sample, too, 3 % above the upper end, and its own error is 13 %. In the theorems Toric4, Toric6 and RotatedToric6 X and Z are exchanged compared with the paper; the toric code is the same after this exchange. `24·p²·(1 − p)³⁰ ≤ ℙ[E] ≤ 24·p² + 960·p³ + 35960·p⁴`, `120·p³·(1 − p)⁶⁹ ≤ ℙ[E] ≤ 120·p³ + 12600·p⁴ + 13991544·p⁵`, `5.718882e-06 ≤ ℙ[E] ≤ 6.915752e-06 at p = 1/500`, `4.486852e-05 ≤ ℙ[E] ≤ 5.473757e-05 at p = 1/250`, `6.609137e-04 ≤ ℙ[E] ≤ 8.250006e-04 at p = 1/100`, `1.456982e-02 ≤ ℙ[E] ≤ 1.906026e-02 at p = 3/100`, `1.603097e-01 ≤ ℙ[E] ≤ 2.098215e-01 at p = 2/25`, `120·p³·(1 − p)⁶⁹ + 7920·p⁴·(1 − p)⁶⁸ + 257400·p⁵·(1 − p)⁶⁷ ≤ ℙ[E] ≤ 120·p³·(1 − p)⁶⁹ + 20700·p⁴·(1 − p)⁶⁸ + 1458792·p⁵·(1 − p)⁶⁷ + 156238908·p⁶`, `729·p³·(1 − p)³³ + 17010·p⁴·(1 − p)³² + 185139·p⁵·(1 − p)³¹ + 1224432·p⁶·(1 − p)³⁰ + 5864733·p⁷·(1 − p)²⁹ + 22276278·p⁸·(1 − p)²⁸ ≤ ℙ[E] ≤ 873·p³·(1 − p)³³ + 24606·p⁴·(1 − p)³² + 256239·p⁵·(1 − p)³¹ + 1459644·p⁶·(1 − p)³⁰ + 6328377·p⁷·(1 − p)²⁹ + 23049234·p⁸·(1 − p)²⁸ + 94143280·p⁹`

The derivation of Toric4, line by line:

```text
theorem Toric4 (p : ℝ)
0 ≤ p ≤ 1/2
{ q : Toric(4), ∀ i ∈ {0..1}, Z̄[i](q) = 1 }
{ 24·p²·(1 − p)³⁰ ≤ ℙ[ ∃ i ∈ {0..1}, Z̄[i](q) ≠ (−1)^c[i] ] ≤ 24·p² + 960·p³ + 35960·p⁴ }
q, s ← ToricChecks(q)
Flip(p)
c ← Fewest(s)

where
  E ≔ ∃ i ∈ {0..1}, Z̄[i](q) ≠ (−1)^c[i]
  T ≔ the errors that happen, out of X(q[0]), …, X(q[31]), each with probability p, independent
  |T| ≔ the number of errors in T
  ∂T ≔ the bits of s that T flips
  L(T)[i] ≔ 1 if T changes the sign of Z̄[i](q), otherwise 0, for each i ∈ {0..1}
  g ≔ the graph of these errors: a vertex for each bit of s, an edge for each error that flips something
  c = ⊥ if the decoder has no answer, and then E happens
  z ranges over all sets of errors with ∂z = 0, L(z) ≠ 0 and |z| ≤ 6
  A(z) ≔ |T ∩ z| ≥ |z|/2 ∧ c = L(T ⊕ z)
  F ranges over families of errors T with |T| = 2, one ∂T, and another L(T) for each T ∈ F

  1  { q : Toric(4), ∀ i ∈ {0..1}, Z̄[i](q) = 1 } q, s ← ToricChecks(q) with errors T { s = ∂T, ∀ i ∈ {0..1}, Z̄[i](q) = (−1)^L(T)[i] }
       by H-flow
  2  { any s } Fewest { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → |C| ≤ |T| }
       by H-decoder
  3  ∀ T, |T| ≤ 3: { s = ∂T } Fewest { c ≠ ⊥ }
       by H-decoder
  4  each z with ∂z = 0, L(z) ≠ 0 and |z| ≤ 6 is one of 8 sets of 4 errors or of 96 sets of 6 errors
       by the kernel
  5  for every decoder that reads s, for each z with |z| = 4: ℙ[ A(z) ] ≤ C(3, 2)·p² = 3·p²
       by H-twins, line 4: of T and T ⊕ z, only one gets this answer
  6  for every decoder that reads s, for each z with |z| = 6: ℙ[ A(z) ] ≤ C(5, 3)·p³ = 10·p³
       by H-twins, line 4: of T and T ⊕ z, only one gets this answer
  7  for every decoder that reads s: ℙ[ ∃ z, A(z) ] ≤ 8·3·p² + 96·10·p³ = 24·p² + 960·p³
       by H-union, lines 4, 5 and 6
  8  ∀ T, |T| ≤ 3: { s = ∂T } Fewest { ¬E ∨ ∃ z, A(z) }
       by H-weaken, lines 1, 2, 3 and 4: C has at most as many errors as T
  9  ℙ[ |T| > 3 ] ≤ C(32, 4)·p⁴ = 35960·p⁴
       by H-sum
 10  ℙ[ E ∧ ¬∃ z, A(z) ] ≤ ℙ[ |T| > 3 ] ≤ 35960·p⁴
       by H-promise, lines 8 and 9
 11  ℙ[E] ≤ 24·p² + 960·p³ + 35960·p⁴
       by H-union, lines 7 and 10
 12  each half of a z with |z| = 4 is in one of 24 families F; Σ |F| = 48, Σ (|F| − 1) = 24
       by the kernel
 13  for every decoder that reads s: ℙ[E] ≥ Σ (|F| − 1)·p²·(1 − p)³⁰ = 24·p²·(1 − p)³⁰
       by H-groups, lines 1 and 12: one answer for all T ∈ F
  ∴  the theorem, by Born's rule
```

</details>

<details><summary>2604.21472: what the theorems say and a derivation</summary>

Only the shots in which no check of the two rounds fires count. Each theorem is about every p ≤ 1/50, and has both numbers: how many shots these are, and their error rate. The paper decodes with PyMatching. The theorems are about every decoder that finds, for these shots, a set of edges that weighs at most 1 more than a lightest one. Blossom is proved to be one. For PyMatching this is tested for each of the 16 patterns that are left, not proved. The 16 published numbers are samples. They lie outside of the ends, because these are narrow: by at most 2.1 standard deviations of the paper's own counts, and 9 of the 16 by less than one. The theorems about the memory hold for every p ≤ 1/500 and for every decoder whose set of edges is at most 1/100 heavier than a lightest one. The four published numbers are samples, and they lie between the ends. For the decoder of the paper this is tested, not proved. The error rates at distance 5 and 7 are about every p ≤ 1/200. Lean counts exactly how one and two errors lead to c ≠ L, and three or more only as shots that count. So the ends are 1.02 to 2.8 apart. PyMatching is tested for the values of d that one or two errors give, at both published p, not proved. Of the 16 published samples 7 are between the ends, and the others are outside by at most 1.2 standard deviations of the paper's own counts. For distance 5 and 7 the theorems are about how often a shot counts, for every p ≤ 1/200. This number needs no decoder. `(4.06666·p + 112.746·p² + 2044.19·p³ + 37464.1·p⁴ + 555549·p⁵ + 7768140·p⁶)/(1 + 16.2·p + 370.298·p² + 6027.08·p³ + 93681.3·p⁴ + 1322980·p⁵ + 17428900·p⁶ + 278535000·p⁷) ≤ ℙ[ c ≠ L | d[0..10] = 0 ] ≤ (4.06667·p + 112.747·p² + 2044.2·p³ + 37464.2·p⁴ + 555550·p⁵ + 7768150·p⁶ + 278535000·p⁷)/(1 + 16.2·p + 370.297·p² + 6027.07·p³ + 93681.2·p⁴ + 1322970·p⁵ + 17428800·p⁶) for all p ≤ 1/50`, `(1 − 174.4·p)·783.8·p² ≤ ℙ[ c ≠ L ] ≤ 1030.6·p² + 884074·p³ for all p ≤ 1/500`, `(4.06666·p + 172.328·p²)/(1 + 38.3334·p + 1379.8·p² + 38110·p³ + 949746·p⁴ + 21346800·p⁵ + 445823000·p⁶ + 9636660000·p⁷) ≤ ℙ[ c ≠ L | d[0..33] = 0 ] ≤ (4.06667·p + 204.094·p² + 38110·p³ + 949746·p⁴ + 21346800·p⁵ + 445823000·p⁶ + 9636660000·p⁷)/(1 + 38.3333·p + 1379.79·p² + 38109.9·p³ + 949745·p⁴ + 21346700·p⁵ + 445822000·p⁶) for all p ≤ 1/200`, `1.984482e-01 ≤ ℙ[ d = 0 ] ≤ 1.984486e-01 at p = 1/200`

The derivation of CornerZ, line by line:

```text
theorem CornerZ (p : ℝ)
0 ≤ p ≤ 1/50
{ any state }
{ P₀(p)·k(p) ≤ ℙ[ d[0..10] = 0 ] ≤ P₀(p)·K(p),
  f(p)/K(p) ≤ ℙ[ c ≠ L | d[0..10] = 0 ] ≤ F(p)/k(p) }
  P₀(p) ≔ (1 − 2·p/3)²⁵·(1 − 4·p/5)¹⁸·(1 − 14·p/15)²³·(1 − p)⁶⁶
  k(p) ≔ 1 + 16.2·p + 370.297·p² + 6027.07·p³ + 93681.2·p⁴ + 1322970·p⁵ + 17428800·p⁶
  K(p) ≔ 1 + 16.2·p + 370.298·p² + 6027.08·p³ + 93681.3·p⁴ + 1322980·p⁵ + 17428900·p⁶ + 278535000·p⁷
  f(p) ≔ 4.06666·p + 112.746·p² + 2044.19·p³ + 37464.1·p⁴ + 555549·p⁵ + 7768140·p⁶
  F(p) ≔ 4.06667·p + 112.747·p² + 2044.2·p³ + 37464.2·p⁴ + 555550·p⁵ + 7768150·p⁶ + 278535000·p⁷
L, s, e ← InjectZ(3, 2)(0)
  q : Surface(3), one logical qubit, prepared with Z̄(q) = 1 and S[i](q) = 1 | i ∈ {1, 3, 7}
  (−1)^s[r, i] ≔ S[i](q), measured in round r | r ∈ {0..1}, i ∈ {0..7}
  (−1)^L ≔ Z̄(q), measured at the end
  (−1)^e[i] ≔ (−1)^s[1, i + 4] · S[i + 4](q), measured at the end | i ∈ {0..3}
TurnedBases(p, data)
  data ≔ {q[0], q[1], q[2], q[4], q[5], q[8], q[3], q[6], q[7]}
d ≔ s[0, 1], s[0, 3], s[0, 7], s[0, i] ⊕ s[1, i] | i ∈ {0..7}, e[i] | i ∈ {0..3}
c ← D(d), for Blossom and every other decoder D with
  c = L(C) if d[0..10] = 0, where ∂C = d, and C is at most 1 heavier than a lightest such set of edges
  an edge weighs ln((1 − P)/P), where P is its probability under TurnedBases(p′, data), for one p′ with 0 < p′ ≤ 1/50
only the shots with d[0..10] = 0 count

where
  E ≔ c ≠ L
  T ≔ the errors that happen
  ∂T ≔ the bits of d that T flips
  L(T) ≔ 1 if T changes whether c = L, otherwise 0
  C ≔ a set of edges; ∂C and L(C) are what its edges flip together
  near(s, p′) ≔ the sets C with ∂C = s that are at most 1 heavier than any other such set, with the weights for p′
  p′ ≔ a value with 0 < p′ ≤ 1/50
  a(s) ≔ 1 if s[11..14] is one of 0100, 0001, 1001, 1101, 0111
  a(s) ≔ 0 otherwise

  1  { any state } L, s, e ← InjectZ(3, 2)(0) with errors T { d = ∂T, L(T) = L }
       by H-flow
  2  for one p′, ∀ s with s[0..10] = 0: { s = d } D { c = L(C) for a C ∈ near(s, p′) }
       by H-decoder: the theorem asks this of D
  3  for one p′, ∀ s: { s = d } Blossom { c = L(C) for a C ∈ near(s, p′) }
       by H-decoder
  4  ∀ s with s[0..10] = 0, ∀ p′, ∀ C ∈ near(s, p′): L(C) = a(s)
       by the kernel: for each of these s the kernel compares the lightest C with L(C) = 0 and with L(C) = 1, for all p′ at once
  5  ℙ[ ∂T[0..10] = 0 ] = P₀(p)·Σ Nₖ·(p/15)ᵏ,  ℙ[ ∂T[0..10] = 0, L(T) ≠ a(∂T) ] = P₀(p)·Σ Aₖ·(p/15)ᵏ,  0 ≤ Aₖ ≤ Nₖ,  N₀, N₁, … = 1, 243, 83317, 20341394, 4742613055, 1004632114578, 198525832255207, …,  A₀, A₁, … = 0, 61, 25368, 6899169, 1896623239, 421870109808, 88484070613063, …
       by H-sum: a sum over all sets χ of bits. With −2ᵇ for p/L, the numbers Nₖ are the digits of its value. The same with a sign for each value of the last bits gives Aₖ
  6  ℙ[ ∂T[0..10] = 0 ] ≤ 0.14082702555  for p = 1/50
       by H-sum: the kernel adds up all sets χ of bits at this p
  7  ℙ[ ∂T[0..10] = 0 ] ≥ P₀(p)·k(p)
       by H-weaken, lines 5 and 6: the other Nₖ are at least 0
  8  ℙ[ ∂T[0..10] = 0 ] ≤ P₀(p)·K(p)
       by H-weaken, lines 5 and 6: all other terms together are at most what is left at the largest p
  9  ℙ[ L(T) ≠ a(∂T) | ∂T[0..10] = 0 ] ≥ f(p)/K(p)
       by H-weaken, lines 5 and 6: the lower end of the event and the upper end of ℙ[ ∂T = 0 ] for these bits
 10  ℙ[ L(T) ≠ a(∂T) | ∂T[0..10] = 0 ] ≤ F(p)/k(p)
       by H-weaken, lines 5 and 6: the upper end of the event and the lower end of ℙ[ ∂T = 0 ] for these bits
 11  ℙ[ E | ∂T[0..10] = 0 ] ≥ f(p)/K(p)
       by H-weaken, lines 2, 4 and 9: c = L(C) = a(d)
 12  ℙ[ E | ∂T[0..10] = 0 ] ≤ F(p)/k(p)
       by H-weaken, lines 2, 4 and 10: c = L(C) = a(d)
  ∴  the theorem, by Born's rule, lines 7, 8, 11 and 12
```

</details>

We keep the statement and its derivation, line by line, and not the long proof behind them: Lean can make it again on your computer.

    python reproductions/theorems.py --again ColorFlips3    # about two minutes, with Lean 4

718 of the 1,825 numbers have no program in LogicalQ yet: nothing says what the code and the circuit promise. 179 of the 1,825 numbers: the paper's decoder is not public. 116 of the 1,825 numbers: the paper does not say what its decoder does after more than t errors.

| paper | numbers | reproduced | proved; the published value is outside the proved ends | open | of these: both ends for the circuit | one end for the circuit |
|---|---|---|---|---|---|---|
| [1108.5738](../reproductions/s1108_5738.py) | 39 | 24 |  | 15 |  |  |
| [1905.06903](../reproductions/s1905_06903.py) | 23 | 3 |  | 20 |  |  |
| [2108.10457](../reproductions/s2108_10457.py) | 82 | 4 |  | 78 |  |  |
| [2208.05601](../reproductions/s2208_05601.py) | 221 | 89 | 4 | 128 |  |  |
| [2302.12292](../reproductions/s2302_12292.py) | 22 | 9 |  | 13 |  |  |
| [2305.00784](../reproductions/s2305_00784.py) | 3 | 2 | 1 | 0 |  |  |
| [2307.10147](../reproductions/s2307_10147.py) | 14 | 14 |  | 0 |  |  |
| [2308.07915](../reproductions/s2308_07915.py) | 24 | 0 |  | 24 |  | 3 |
| [2403.18901](../reproductions/s2403_18901.py) | 70 | 0 |  | 70 |  | 4 |
| [2404.07482](../reproductions/s2404_07482.py) | 46 | 3 |  | 43 |  |  |
| [2406.18655](../reproductions/s2406_18655.py) | 84 | 0 |  | 84 |  | 7 |
| [2407.13826](../reproductions/s2407_13826.py) | 30 | 10 |  | 20 |  |  |
| [2408.00758](../reproductions/s2408_00758.py) | 30 | 7 |  | 23 |  |  |
| [2409.17595](../reproductions/s2409_17595.py) | 28 | 17 |  | 11 |  |  |
| [2502.07150](../reproductions/s2502_07150.py) | 11 | 11 |  | 0 |  |  |
| [2511.15177](../reproductions/s2511_15177.py) | 93 | 17 |  | 76 |  |  |
| [2604.21472](../reproductions/s2604_21472.py) | 60 | 48 |  | 12 |  |  |
| the other 33 papers | 945 | 0 | | 945 | | |

    python reproductions/bounds.py 2307.10147   # each number between its ends, and what is still open

## Cross-check by measurement

ScaLERQEC also measures the numbers again, with samples. The published numbers and where they are from are in
[reproductions/published/](../reproductions/published), and what ScaLERQEC finds is in [reproductions/results/](../reproductions/results).

    python reproductions/run.py                 # all papers and their verdicts
    python reproductions/run.py 2204.13834      # measure what has no result yet, and compare

**The verdicts follow from the measured numbers** ([compare.py](../reproductions/compare.py)). None of them is a proof:

* **measured, agrees**: the differences are no larger than chance explains. Neither their sum of squares, nor the largest one, nor the
  average ratio has a probability below 0.001.
* **measured, agrees within x %**: the script says why a small difference is expected, such as another version of the decoder. The
  average ratio differs by no more than x %. So does every point, up to what chance explains (what is beyond x %, for all points
  together, has a probability of 0.01 or more).
* **measured, too weak**: the average ratio is not known to 10 % or better, so the numbers cannot tell.
* **measured, does not agree**: everything else.

The table has only results of the first two kinds, with 1698 of the numbers. In 11 of 107 rows with the verdict "measured, agrees", 1
is outside the 95 % interval of the ratio. Chance alone would lead to about 5. So some of our circuits or settings
probably differ a little from those of the papers, although no single row proves it.

**Not everything agrees.** In 73 other comparisons (single curves or tables), from 36 papers, ScaLERQEC and the paper do not
agree so far. The average ratio is less than 10 % off in 32 of them (there the errors are small enough to see it, or single
points are further away), 10 to 35 % in 28, and more in 13, up to a factor of 6 or more. Such a difference has many
possible reasons: a decoder that is not public, a setting that the paper does not mention, our reading of the text, or a
detail of our circuits. These comparisons are not in the table until the reason is known. 12 of them are on the page of their
paper, with all their numbers.

**Errors.** For every curve and table, [published/](../reproductions/published) says what the errors in the paper are, such as 95 %
intervals or one standard deviation. Where a paper does not say what its error bars mean, we say what we assumed, and what would
change.

**A verdict is about the curve or table that its row names, not about the paper as a whole.** 49 of the comparisons that do not
agree so far belong to 23 papers in the table. The line with the title of such a paper says how many.

**Choices.** Some papers leave something open, such as a setting of the decoder. If we made such a choice after a look at the
published numbers, the note about the paper below the table says so, and what the alternative gives. Then "measured, agrees" means that
there is a reasonable reading of the paper that leads to its numbers. It is no independent test of this reading.

| paper | curve or table | points | published values | ours / published, with 95 % interval | verdict |
|---|---|---|---|---|---|
| **[1108.5738](../reproductions/s1108_5738.py)** | **Fault-tolerant quantum computing with color codes**, A. J. Landahl, J. T. Anderson, P. R. Rice, arXiv:1108.5738 (2011). *Not here: 1 other curve or table of this paper, which so far does not agree.* | | | | |
| | Perfect syndromes, exact polynomials | 24 | 5.7e-09 to 0.19 | 1.000 (1.000 to 1.000) | measured, agrees |
| | Perfect syndromes, d = 9 | 3 | 0.13 to 0.16 | 0.985 (0.964 to 1.007) | measured, agrees |
| | Noisy syndromes, d rounds | 12 | 0.056 to 0.19 | 0.988 (0.957 to 1.021) | measured, agrees |
| **[1308.6270](../reproductions/s1308_6270.py)** | **Simulation of rare events in quantum error correction**, S. Bravyi, A. Vargo, Phys. Rev. A 88, 062308 (2013) | | | | |
| | Perfect syndromes, paths | 16 | 5.3e-18 to 0.058 | 0.961 (0.921 to 1.002) | measured, agrees |
| | Perfect syndromes, loops | 16 | 2.6e-19 to 0.0077 | 0.972 (0.916 to 1.032) | measured, agrees |
| | Noisy syndromes, paths | 12 | 3.5e-18 to 0.0043 | 1.035 (0.988 to 1.083) | measured, agrees |
| | Noisy syndromes, loops | 12 | 2.9e-20 to 0.00031 | 1.087 (0.991 to 1.193) | measured, agrees |
| **[1904.02703](../reproductions/s1904_02703.py)** | **Degenerate quantum LDPC codes with good finite length performance**, P. Panteleev, G. Kalachev, Quantum 5, 585 (2021). *Not here: 1 other curve or table of this paper, which so far does not agree.* | | | | |
| | BP alone | 25 | 3.6e-05 to 0.71 | 1.024 (0.971 to 1.080) | measured, agrees |
| | BP-OSD-0 | 14 | 5.2e-06 to 0.7 | 1.037 (0.947 to 1.135) | measured, agrees |
| | [[882,48,16]], order of the OSD | 15 | 0.00057 to 0.21 | 0.947 (0.870 to 1.031) | measured, agrees |
| | Codes with 180, 900 and 1922 qubits, BP-OSD-10 | 12 | 3.5e-05 to 0.22 | 0.991 (0.911 to 1.079) | measured, agrees |
| **[1905.06903](../reproductions/s1905_06903.py)** | **Magic state distillation: not as costly as you think**, D. Litinski, Quantum 3, 205 (2019) | | | | |
| | Perfect logical gates | 3 | 1e-11 to 5.5e-08 | 1.000 (1.000 to 1.000) | measured, agrees |
| | 15-to-1 with small patches | 5 | 1.9e-11 to 4.5e-08 | 1.000 (0.995 to 1.005) | measured, agrees |
| | Two levels | 15 | 6.3e-25 to 5.7e-09 | 1.000 (0.997 to 1.004) | measured, agrees |
| **[2005.07016](../reproductions/s2005_07016.py)** | **Decoding across the quantum LDPC code landscape**, J. Roffe, D. R. White, S. Burton, E. T. Campbell, Phys. Rev. Research 2, 043423 (2020) | | | | |
| | Toric codes, BP+OSD-CS | 15 | 3.3e-05 to 0.35 | 1.001 (0.980 to 1.023) | measured, agrees |
| | Random codes, BP+OSD-CS | 15 | 0.00083 to 0.94 | 1.007 (0.991 to 1.023) | measured, agrees |
| | Semi-topological codes, BP+OSD-CS | 14 | 0.00033 to 0.48 | 0.990 (0.969 to 1.013) | measured, agrees |
| | Toric code, BP+OSD-E | 5 | 0.0088 to 0.26 | 0.976 (0.938 to 1.016) | measured, agrees |
| | BP alone | 16 | 0.021 to 0.92 | 0.998 (0.981 to 1.014) | measured, agrees |
| **[2009.07851](../reproductions/s2009_07851.py)** | **The XZZX surface code**, J. P. Bonilla Ataides, D. K. Tuckett, S. D. Bartlett, S. T. Flammia, B. J. Brown, Nature Communications 12, 2172 (2021). *Not here: 1 other curve or table of this paper, which so far does not agree.* | | | | |
| | L x (L + 1), bias 300 | 15 | 0.00047 to 0.013 | 1.004 (0.985 to 1.024) | measured, agrees |
| | Noisy syndromes, L x L | 24 | 0.034 to 0.7 | 0.994 (0.982 to 1.006) | measured, agrees |
| **[2010.09626](../reproductions/s2010_09626.py)** | **Subsystem codes with high thresholds by gauge fixing and reduced qubit overhead**, O. Higgott, N. P. Breuckmann, Phys. Rev. X 11, 031039 (2021) | | | | |
| | Small toric codes, many copies | 20 | 0.0075 to 0.87 | 1.002 (0.991 to 1.013) | measured, agrees |
| | Large toric codes near the threshold | 18 | 0.055 to 0.7 | 0.992 (0.972 to 1.012) | measured, agrees |
| | Threshold of ZX | 1 | 0.0067 to 0.0067 | 0.984 (0.919 to 1.053) | measured, agrees |
| **[2105.13082](../reproductions/s2105_13082.py)** | **PyMatching: A Python package for decoding quantum codes with minimum-weight perfect matching**, O. Higgott, ACM Trans. Quantum Comput. 3, 16 (2022) | | | | |
| | Failures, perfect syndromes | 1 | 0.19 to 0.19 | 1.004 (0.997 to 1.012) | measured, agrees |
| | Failures, noisy syndromes | 1 | 0.069 to 0.069 | 1.016 (1.001 to 1.031) | measured, agrees |
| | Threshold, perfect syndromes | 1 | 0.1 to 0.1 | 1.001 (0.999 to 1.004) | measured, agrees |
| | Threshold, noisy syndromes | 1 | 0.029 to 0.029 | 0.998 (0.990 to 1.007) | measured, agrees |
| **[2108.10457](../reproductions/s2108_10457.py)** | **A fault-tolerant honeycomb memory**, C. Gidney, M. Newman, A. Fowler, M. Broughton, Quantum 5, 605 (2021). *Not here: 1 other curve or table of this paper, which so far does not agree.* | | | | |
| | Honeycomb code, EM3, matching | 18 | 5.8e-06 to 0.056 | 1.000 (0.980 to 1.022) | measured, agrees |
| | Honeycomb code, SD6, matching | 16 | 2.1e-06 to 0.051 | 1.016 (0.995 to 1.038) | measured, agrees |
| | Honeycomb code, SI1000, matching | 16 | 8.8e-06 to 0.053 | 1.025 (1.002 to 1.048) | measured, agrees |
| | Surface code, SD6 and SI1000, matching | 32 | 6.3e-06 to 0.015 | 0.997 (0.983 to 1.012) | measured, agrees |
| **[2109.14609](../reproductions/s2109_14609.py)** | **Constant-overhead quantum error correction with thin planar connectivity**, M. A. Tremblay, N. Delfosse, M. E. Beverland, Phys. Rev. Lett. 129, 050504 (2022) | | | | |
| | Hypergraph product codes | 14 | 0.0016 to 0.15 | 1.000 (0.939 to 1.065) | measured, agrees within 25 % |
| **[2201.03540](../reproductions/s2201_03540.py)** | **Erasure conversion for fault-tolerant quantum computing in alkaline earth Rydberg atom arrays**, Y. Wu, S. Kolkowitz, S. Puri, J. D. Thompson, Nat. Commun. 13, 4657 (2022). *Not here: 1 other curve or table of this paper, which so far does not agree.* | | | | |
| | Only erasures, d = 5 | 12 | 1.1e-06 to 0.3 | 1.033 (0.980 to 1.088) | measured, agrees |
| | 98 % erasures | 17 | 1.5e-06 to 0.27 | 0.954 (0.911 to 1.000) | measured, agrees |
| **[2202.11845](../reproductions/s2202_11845.py)** | **Benchmarking the planar honeycomb code**, C. Gidney, M. Newman, M. McEwen, Quantum 6, 813 (2022). *Not here: 4 other curves or tables of this paper, which so far do not agree.* | | | | |
| | EM3, matching | 22 | 9.6e-07 to 0.034 | 1.001 (0.981 to 1.022) | measured, agrees |
| **[2203.04948](../reproductions/s2203_04948.py)** | **Improved decoding of circuit noise and fragile boundaries of tailored surface codes**, O. Higgott, T. C. Bohdanowicz, A. Kubica, S. T. Flammia, E. T. Campbell, Phys. Rev. X 13, 031007 (2023). *Not here: 3 other curves or tables of this paper, which so far do not agree.* | | | | |
| | Surface code, matching | 12 | 0.021 to 0.098 | 0.992 (0.983 to 1.002) | measured, agrees |
| **[2204.13834](../reproductions/s2204_13834.py)** | **Stability experiments: the overlooked dual of memory experiments**, C. Gidney, Quantum 6, 786 (2022). *Not here: 1 other curve or table of this paper, which so far does not agree.* | | | | |
| | Memory experiment | 18 | 7.3e-05 to 0.27 | 0.983 (0.965 to 1.002) | measured, agrees within 20 % |
| | Different noise for measurements and gates | 16 | 1.9e-06 to 0.5 | 0.972 (0.952 to 0.993) | measured, agrees within 20 % |
| **[2206.12780](../reproductions/s2206_12780.py)** | **A pair measurement surface code on pentagons**, C. Gidney, Quantum 7, 1156 (2023) | | | | |
| | Pair measurements on pentagons, correlated matching | 22 | 0.0001 to 0.059 | 1.008 (0.993 to 1.023) | measured, agrees |
| **[2208.05601](../reproductions/s2208_05601.py)** | **Adaptive syndrome measurements for Shor-style error correction**, T. Tansuwannont, B. Pato, K. R. Brown, Quantum 7, 1075 (2023). *Not here: 10 other curves or tables of this paper, which so far do not agree.* | | | | |
| | Pseudothresholds, d = 3 | 3 | 0.00039 to 0.0016 | 1.013 (0.957 to 1.072) | measured, agrees |
| | Average number of rounds, d = 3 | 15 | 1 to 4 | 0.999 (0.999 to 1.000) | measured, agrees within 1 % |
| | Average number of rounds, d = 5 to 9 | 45 | 2 to 25 | 1.000 (1.000 to 1.000) | measured, agrees within 1 % |
| | Figure 3, Shor, d = 3 | 14 | 1.6e-05 to 0.0064 | 1.014 (0.978 to 1.051) | measured, agrees |
| | Figure 3, adaptive strong, d = 3 | 15 | 1.1e-05 to 0.0062 | 0.982 (0.949 to 1.017) | measured, agrees |
| | Figure 3, adaptive weak, d = 3 | 13 | 6.4e-05 to 0.016 | 1.012 (0.968 to 1.058) | measured, agrees |
| **[2302.02192](../reproductions/s2302_02192.py)** | **Relaxing hardware requirements for surface code circuits using time-dynamics**, M. McEwen, D. Bacon, C. Gidney, Quantum 7, 1172 (2023) | | | | |
| | Square grid | 24 | 8.5e-05 to 0.27 | 1.017 (1.000 to 1.035) | measured, agrees within 20 % |
| | Hexagonal grid | 24 | 9e-05 to 0.34 | 0.994 (0.974 to 1.014) | measured, agrees |
| **[2302.07395](../reproductions/s2302_07395.py)** | **Inplace access to the surface code Y basis**, C. Gidney, Quantum 8, 1310 (2024) | | | | |
| | Memory of logical X and Z | 14 | 1.8e-05 to 0.029 | 1.018 (0.990 to 1.048) | measured, agrees |
| | Three rounds between perfect measurements | 18 | 1.8e-05 to 0.033 | 0.998 (0.971 to 1.026) | measured, agrees within 20 % |
| | Memory of logical Y, with the published circuits | 14 | 4.2e-05 to 0.089 | 1.016 (0.988 to 1.045) | measured, agrees |
| **[2302.12292](../reproductions/s2302_12292.py)** | **Cleaner magic states with hook injection**, C. Gidney, arXiv (2023) | | | | |
| | Error rate of an injected state | 11 | 4.4e-05 to 0.0039 | 1.006 (0.964 to 1.049) | measured, agrees |
| | Share of the shots that are kept | 11 | 0.25 to 0.88 | 1.000 (0.999 to 1.001) | measured, agrees |
| **[2303.15933](../reproductions/s2303_15933.py)** | **Sparse Blossom: correcting a million errors per core second with minimum-weight matching**, O. Higgott, C. Gidney, Quantum 9, 1600 (2025) | | | | |
| | Threshold | 1 | 0.0071 to 0.0071 | 1.002 (0.991 to 1.013) | measured, agrees |
| **[2305.00784](../reproductions/s2305_00784.py)** | **Low-depth flag-style syndrome extraction for small quantum error-correction codes**, D. Bhatnagar, M. Steinberg, D. Elkouss, C. G. Almudever, S. Feld, IEEE QCE 2023, 63-69. *Not here: 2 other curves or tables of this paper, which so far do not agree.* | | | | |
| | Pseudothresholds | 3 | 0.0022 to 0.0037 | 0.996 (0.989 to 1.004) | measured, agrees |
| **[2307.10147](../reproductions/s2307_10147.py)** | **Tangling schedules eases hardware connectivity requirements for quantum error correction**, G. P. Geher, O. Crawford, E. T. Campbell, PRX Quantum 5, 010348 (2024). *Not here: 1 other curve or table of this paper, which so far does not agree.* | | | | |
| | Rotated surface code | 14 | 2.6e-07 to 0.0012 | 1.005 (0.976 to 1.035) | measured, agrees |
| **[2308.03750](../reproductions/s2308_03750.py)** | **Constructions and performance of hyperbolic and semi-hyperbolic Floquet codes**, O. Higgott, N. P. Breuckmann, PRX Quantum 5, 040327 (2024). *Not here: 1 other curve or table of this paper, which so far does not agree.* | | | | |
| | Bolza surface, EM3 and SD6, 16 rounds | 10 | 0.0022 to 0.93 | 0.991 (0.973 to 1.009) | measured, agrees |
| | 32 patches of the planar honeycomb code, EM3 | 9 | 0.0023 to 0.58 | 1.029 (1.002 to 1.056) | measured, agrees |
| **[2308.07915](../reproductions/s2308_07915.py)** | **High-threshold and low-overhead fault-tolerant quantum memory**, S. Bravyi, A. W. Cross, J. M. Gambetta, D. Maslov, P. Rall, T. J. Yoder, Nature 627, 778 (2024) | | | | |
| | Four codes with 72 to 144 qubits | 24 | 3.1e-06 to 0.068 | 0.984 (0.936 to 1.034) | measured, agrees |
| **[2308.08648](../reproductions/s2308_08648.py)** | **Constant-Overhead Fault-Tolerant Quantum Computation with Reconfigurable Atom Arrays**, Q. Xu, J. P. Bonilla Ataides, C. A. Pattison, N. Raveendran, D. Bluvstein, J. Wurtz, B. Vasic, M. D. Lukin, L. Jiang, H. Zhou, Nat. Phys. 20, 1084 (2024). *Not here: 2 other curves or tables of this paper, which so far do not agree.* | | | | |
| **[2312.04522](../reproductions/s2312_04522.py)** | **Yoked surface codes**, C. Gidney, M. Newman, P. Brooks, C. Jones, Nature Communications 16, 4498 (2025) | | | | |
| | Patches with and without yokes, plain matching | 13 | 0.00028 to 0.068 | 0.994 (0.962 to 1.027) | measured, agrees |
| | Logical errors of one patch, plain matching | 9 | 1.2e-05 to 0.0084 | 1.032 (1.005 to 1.060) | measured, agrees |
| | Matching with correlations | 10 | 2.6e-05 to 0.017 | 1.053 (1.011 to 1.098) | measured, agrees |
| **[2312.08813](../reproductions/s2312_08813.py)** | **New circuits for an open source color code**, C. Gidney, C. Jones, arXiv:2312.08813 (2023). *Not here: 1 other curve or table of this paper, which so far does not agree.* | | | | |
| | Surface code with circuit noise, plain matching | 10 | 4.3e-06 to 0.0072 | 1.006 (0.977 to 1.035) | measured, agrees |
| | Surface code with circuit noise, matching with correlations | 8 | 6.4e-06 to 0.0072 | 1.042 (1.011 to 1.073) | measured, agrees within 10 % |
| | Surface code and repetition code with noisy checks | 9 | 1e-06 to 0.051 | 0.966 (0.935 to 0.998) | measured, agrees |
| | Toric color code with fewer checks, plain matching | 3 | 0.00017 to 0.15 | 1.001 (0.933 to 1.074) | measured, agrees |
| **[2312.11605](../reproductions/s2312_11605.py)** | **Error-corrected Hadamard gate simulated at the circuit level**, G. P. Geher, C. McLauchlan, E. T. Campbell, A. E. Moylett, O. Crawford, Quantum 8, 1394 (2024) | | | | |
| | Quantum memory | 11 | 5.2e-06 to 0.27 | 1.000 (0.995 to 1.006) | measured, agrees |
| | Logical Hadamard gate | 14 | 4.3e-06 to 0.31 | 0.996 (0.991 to 1.001) | measured, agrees |
| **[2403.03272](../reproductions/s2403_03272.py)** | **Correlated decoding of logical algorithms with transversal gates**, M. Cain, C. Zhao, H. Zhou, N. Meister, J. P. Bonilla Ataides, A. Jaffe, D. Bluvstein, M. D. Lukin, Phys. Rev. Lett. 133, 240602 (2024) | | | | |
| | A CNOT, each block decoded by itself | 21 | 0.011 to 0.26 | 1.024 (1.018 to 1.031) | measured, agrees within 5 % |
| | A CNOT, the most likely errors of both blocks | 24 | 0.0087 to 0.32 | 0.992 (0.982 to 1.001) | measured, agrees |
| **[2403.18901](../reproductions/s2403_18901.py)** | **Toward low-latency iterative decoding of QLDPC codes under circuit-level noise**, A. Gong, S. Cammerer, J. M. Renes, arXiv:2403.18901 (2024) | | | | |
| | Circuit noise, all rounds at once | 15 | 0.00012 to 0.081 | 0.961 (0.928 to 0.996) | measured, agrees |
| | Circuit noise, sliding windows | 15 | 0.00014 to 0.12 | 0.946 (0.909 to 0.984) | measured, agrees |
| | Errors of data qubits | 40 | 8.2e-05 to 0.25 | 0.988 (0.966 to 1.010) | measured, agrees |
| **[2404.07482](../reproductions/s2404_07482.py)** | **Color code decoder with improved scaling for correcting circuit-level noise**, S.-H. Lee, A. Li, S. D. Bartlett, Quantum 9, 1609 (2025) | | | | |
| | Bit flips | 15 | 8.3e-07 to 0.17 | 1.001 (0.996 to 1.006) | measured, agrees |
| | Circuit noise near the threshold | 12 | 0.24 to 0.91 | 1.001 (0.998 to 1.003) | measured, agrees |
| | Circuit noise, seven rounds | 2 | 0.00072 to 0.00072 | 1.029 (0.987 to 1.073) | measured, agrees |
| | Circuit noise, 4 d rounds | 17 | 3.3e-10 to 0.0079 | 1.009 (0.975 to 1.045) | measured, agrees |
| **[2406.14445](../reproductions/s2406_14445.py)** | **High-threshold, low-overhead and single-shot decodable fault-tolerant quantum memory**, T. R. Scruby, T. Hillmann, J. Roffe, arXiv:2406.14445 (2024). *Not here: 2 other curves or tables of this paper, which so far do not agree.* | | | | |
| | Logical error rate against p, basis Z | 8 | 0.00056 to 0.57 | 0.989 (0.923 to 1.060) | measured, agrees |
| | Failures against the number of rounds | 6 | 0.001 to 0.014 | 0.960 (0.877 to 1.052) | measured, agrees |
| **[2406.18655](../reproductions/s2406_18655.py)** | **Localized statistics decoding for quantum low-density parity-check codes**, T. Hillmann, L. Berent, A. O. Quintavalle, J. Eisert, R. Wille, J. Roffe, Nature Communications 16 (2025) | | | | |
| | Bicycle codes, BP+LSD, main figure | 20 | 3.9e-05 to 0.37 | 0.971 (0.939 to 1.003) | measured, agrees |
| | Bicycle codes, BP+LSD, 30 iterations | 15 | 0.00024 to 0.37 | 0.997 (0.963 to 1.032) | measured, agrees |
| | Surface code, BP+OSD | 15 | 0.00044 to 0.26 | 0.975 (0.934 to 1.019) | measured, agrees |
| | Surface code, BP+LSD | 15 | 0.00042 to 0.27 | 0.972 (0.931 to 1.016) | measured, agrees |
| | [[882,48,16]], one layer of noise | 19 | 0.0014 to 0.79 | 0.971 (0.940 to 1.003) | measured, agrees |
| **[2406.19151](../reproductions/s2406_19151.py)** | **Multivariate bicycle codes**, L. Voss, S. J. Xian, T. Haug, K. Bharti, Phys. Rev. A 111 (2025). *Not here: 2 other curves or tables of this paper, which so far do not agree.* | | | | |
| | Seven codes, errors of data qubits | 31 | 4.9e-06 to 0.46 | 0.995 (0.954 to 1.038) | measured, agrees |
| | Pseudo-thresholds of 14 codes | 14 | 0.023 to 0.1 | 1.054 (0.991 to 1.122) | measured, agrees |
| **[2407.13826](../reproductions/s2407_13826.py)** | **Designing fault-tolerant circuits using detector error models**, P.-J. H. S. Derks, A. Townsend-Teague, A. G. Burchards, J. Eisert, Quantum 9, 1905 (2025). *Not here: 1 other curve or table of this paper, which so far does not agree.* | | | | |
| | Stability, noisy measurements | 18 | 7.5e-05 to 0.048 | 1.005 (0.985 to 1.026) | measured, agrees |
| | SI1000 noise | 12 | 9.5e-05 to 0.0072 | 1.026 (1.002 to 1.052) | measured, agrees |
| **[2407.18490](../reproductions/s2407_18490.py)** | **Fast and Parallelizable Logical Computation with Homological Product Codes**, Q. Xu, H. Zhou, G. Zheng, D. Bluvstein, J. P. Bonilla Ataides, M. D. Lukin, L. Jiang, Phys. Rev. X 15, 021065 (2025) | | | | |
| | Number of logical qubits | 4 | 9 to 25 | 1.000 (1.000 to 1.000) | measured, agrees |
| | Distance | 4 | 4 to 9 | 1.000 (1.000 to 1.000) | measured, agrees |
| | Logical translations | 4 | 9 to 25 | 1.000 (1.000 to 1.000) | measured, agrees |
| **[2408.00758](../reproductions/s2408_00758.py)** | **To reset, or not to reset -- that is the question**, G. P. Geher, M. Jastrzebski, E. T. Campbell, O. Crawford, arXiv:2408.00758 (2024) | | | | |
| | Quantum memory | 15 | 0.00056 to 0.5 | 1.001 (0.986 to 1.016) | measured, agrees |
| | Stability experiment | 15 | 7e-09 to 0.22 | 0.981 (0.966 to 0.996) | measured, agrees |
| **[2409.17595](../reproductions/s2409_17595.py)** | **Magic state cultivation: growing T states as cheap as CNOT gates**, C. Gidney, N. Shutty, C. Jones, arXiv:2409.17595 (2024). *Not here: 2 other curves or tables of this paper, which so far do not agree.* | | | | |
| | Cultivation at distance 3, states S and Z | 11 | 4e-08 to 0.00067 | 1.008 (0.990 to 1.026) | measured, agrees |
| | Cultivation at distance 3, state T | 6 | 9.7e-07 to 0.00091 | 0.981 (0.934 to 1.030) | measured, agrees |
| | Bell pairs and teleportation at distance 3, state S | 6 | 4.9e-08 to 4.8e-06 | 1.006 (0.981 to 1.031) | measured, agrees |
| | Idling surface code | 2 | 1.5e-07 to 6.2e-06 | 1.020 (0.957 to 1.087) | measured, agrees |
| **[2412.01391](../reproductions/s2412_01391.py)** | **Transversal logical Clifford gates on rotated surface codes with reconfigurable neutral atom arrays**, Z. Chen, M. Chen, C. Lu, J. Pan, arXiv (2024) | | | | |
| | Two S gates with rounds of checks before, between and after them | 15 | 1.7e-07 to 0.032 | 1.024 (0.994 to 1.055) | measured, agrees |
| | Two S gates near the start and the end | 6 | 1.6e-06 to 0.0095 | 1.027 (0.976 to 1.081) | measured, agrees |
| | The memory with as many rounds | 9 | 1.1e-07 to 0.019 | 0.991 (0.953 to 1.031) | measured, agrees |
| **[2502.07150](../reproductions/s2502_07150.py)** | **Computing Efficiently in QLDPC Codes**, A. J. Malcolm, A. N. Glaudell, P. Fuentes, D. Chandra, A. Schotte, C. DeLisle, R. Haenel, A. Ebrahimi, J. Roffe, and others, Nat. Commun. 17, 7286 (2026). *Not here: 3 other curves or tables of this paper, which so far do not agree.* | | | | |
| | Nine surface codes of distance 3 | 11 | 2.2e-05 to 0.17 | 0.993 (0.977 to 1.010) | measured, agrees |
| **[2503.10988](../reproductions/s2503_10988.py)** | **Tesseract: a search-based decoder for quantum error correction**, L. Aghababaie Beni, O. Higgott, N. Shutty, arXiv:2503.10988 (2025). *Not here: 1 other curve or table of this paper, which so far does not agree.* | | | | |
| | Bicycle codes, BP+OSD | 17 | 0.00011 to 0.76 | 1.009 (0.957 to 1.064) | measured, agrees |
| **[2505.13587](../reproductions/s2505_13587.py)** | **Fast correlated decoding of transversal logical algorithms**, M. Cain, D. Bluvstein, C. Zhao, S. Gu, N. Maskara, M. Kalinowski, A. A. Geim, A. Kubica, M. D. Lukin, H. Zhou, arXiv (2025) | | | | |
| | Ten logical qubits, 14 layers of random gates | 16 | 3.8e-05 to 0.073 | 0.996 (0.973 to 1.020) | measured, agrees |
| **[2505.13599](../reproductions/s2505_13599.py)** | **Decoding across Transversal Clifford Gates in the Surface Code**, M. Serra-Peralta, M. H. Shaw, B. M. Terhal, PRX Quantum 7, 010335 (2026) | | | | |
| | Repeated transversal gates, phenomenological noise | 24 | 0.00016 to 0.1 | 0.994 (0.988 to 1.000) | measured, agrees |
| | Repeated transversal gates, SI1000 | 18 | 1.9e-07 to 0.031 | 1.002 (0.994 to 1.010) | measured, agrees |
| **[2505.23567](../reproductions/s2505_23567.py)** | **Scalable decoding protocols for fast transversal logic in the surface code**, M. L. Turner, E. T. Campbell, O. Crawford, N. I. Gillespie, J. Camps, arXiv (2025) | | | | |
| | 32 layers of random Clifford gates on four blocks | 12 | 0.00013 to 0.11 | 0.991 (0.970 to 1.011) | measured, agrees |
| **[2510.06159](../reproductions/s2510_06159.py)** | **Batched high-rate logical operations for quantum LDPC codes**, Q. Xu, H. Zhou, D. Bluvstein, M. Cain, M. Kalinowski, J. Preskill, M. D. Lukin, N. Maskara, arXiv:2510.06159. *Not here: 1 other curve or table of this paper, which so far does not agree.* | | | | |
| | Self-dual codes [[42,6,6]] and [[66,6,8]] | 10 | 3.6e-06 to 0.02 | 1.048 (0.990 to 1.110) | measured, agrees |
| **[2511.15177](../reproductions/s2511_15177.py)** | **Fail fast: techniques to probe rare events in quantum error correction**, M. E. Beverland, M. Carroll, A. W. Cross, T. J. Yoder, arXiv:2511.15177 (2025). *Not here: 5 other curves or tables of this paper, which so far do not agree.* | | | | |
| | Toric codes, bit flips, P(p) | 27 | 3.6e-06 to 0.5 | 0.994 (0.985 to 1.003) | measured, agrees |
| | Toric codes, bit flips, f(w) | 27 | 0.00018 to 0.76 | 0.996 (0.990 to 1.001) | measured, agrees |
| | Surface codes, circuit noise, P(p) | 16 | 9.6e-06 to 0.27 | 0.889 (0.862 to 0.917) | measured, agrees within 15 % |
| | Surface codes, circuit noise, f(w) | 18 | 0.00023 to 0.49 | 0.971 (0.955 to 0.988) | measured, agrees within 15 % |
| | Sets of d/2 faults that cannot be corrected | 5 | 24 to 3.8e+08 | 0.992 (0.991 to 0.993) | measured, agrees within 6 % |
| **[2603.01628](../reproductions/s2603_01628.py)** | **No More Hooks in the Surface Code: Distance-Preserving Syndrome Extraction for Arbitrary Layouts at Minimum Depth**, Y. Hirai, S. Ikari, Y. Ueno, Y. Suzuki, arXiv (2026) | | | | |
| | Logical XX measurement, normal order of the gates | 9 | 9.5e-08 to 0.067 | 1.029 (1.006 to 1.053) | measured, agrees |
| | Logical XX measurement, alternating order of the gates | 9 | 9.2e-09 to 0.061 | 1.005 (0.983 to 1.028) | measured, agrees |
| | The same with SI1000 noise, normal order | 7 | 1.3e-06 to 0.0038 | 0.988 (0.959 to 1.019) | measured, agrees |
| | The same with SI1000 noise, alternating order | 7 | 3.2e-07 to 0.0031 | 1.015 (0.985 to 1.046) | measured, agrees |
| **[2604.21472](../reproductions/s2604_21472.py)** | **LightStim: A Framework for QEC Protocol Evaluation and Prototyping with Automated DEM Construction**, X. Fang, M. Wang, Y. Wu, S. Prabhu, D. Tullsen, N. R. Miniskar, F. Mueller, T. Humble, Y. Ding, arXiv (2026). *Not here: 2 other curves or tables of this paper, which so far do not agree.* | | | | |
| | Memory of the surface code that is not rotated | 12 | 3.8e-06 to 0.0033 | 1.008 (0.950 to 1.070) | measured, agrees |
| | Injection with post-selection | 24 | 0.0018 to 0.022 | 1.014 (0.986 to 1.044) | measured, agrees |
| | Injection, share of the shots that are kept | 24 | 0.035 to 0.9 | 1.000 (0.999 to 1.002) | measured, agrees |
| **[2609.18922](../reproductions/s2609_18922.py)** | **Exact logical error rates for magic state cultivation**, K. H. Wan, A. Zapirain, arXiv:2609.18922 (2026) | | | | |
| | Cultivation with T gates, distance 3 | 7 | 1.6e-07 to 0.00087 | 1.000 (1.000 to 1.000) | measured, agrees |
| | Cultivation with T gates, distance 5 | 5 | 2.8e-10 to 5.2e-08 | 0.999 (0.986 to 1.013) | measured, agrees |
| **[quant-ph/0207088](../reproductions/squant_ph_0207088.py)** | **Confinement-Higgs transition in a disordered gauge theory and the accuracy threshold for quantum memory**, C. Wang, J. Harrington, J. Preskill, Ann. Phys. 303, 31 (2003) | | | | |
| | Perfect syndromes, even L | 18 | 0.21 to 0.34 | 1.003 (0.998 to 1.008) | measured, agrees |
| | Perfect syndromes, odd L | 18 | 0.2 to 0.32 | 0.999 (0.994 to 1.004) | measured, agrees |
| | Noisy syndromes, periodic time | 11 | 0.11 to 0.21 | 1.005 (0.995 to 1.015) | measured, agrees |

## Notes

**1904.02703.** The paper leaves this open: We read "min-sum" so that the smaller one of two weights also stands for "one of two errors". The exact sum fails about 5 % less often. The schedule is "layered (serial)": the checks are updated in the order of the matrix, first those of X and then those of Z. Other orders change the rates of BP alone by up to 50 %. The paper leaves this open, and we chose after a look at its numbers: The messages of belief propagation are limited to 50. The paper mentions no limit. Without one, they grow in every iteration if belief propagation does not converge, and after 32 iterations they say little about the qubits. Then BP-OSD-0 fails 3 to 12 times as often for the code with 1024 qubits at p = 0.1, depending on the order of the checks. With limits from 5 to 200 the rate is the same. The limit came when the first comparison, without one, had failed, and then all points were measured again.

**1905.06903.** The logical error rates of the patches are those that the paper assumes.

**2010.09626.** The paper leaves this open, and nobody wrote down whether we chose before or after a look at its numbers: The preparation and the last measurement of the data qubits have no noise. The paper does not say how an experiment begins and ends. We have no numbers for another way.

**2105.13082.** The paper leaves this open, and nobody wrote down whether we chose before or after a look at its numbers: With noisy syndromes, the last one is perfect, as in the example notebook of PyMatching 0.4. The paper does not say it. We have no numbers for another end. The figures of the paper show both over the number of neighbours m of "local matching", which connects every defect only with its m nearest ones. This belongs to the first version of PyMatching. Since version 2.0 the matching is always exact, so the numbers here are those that the paper finds for many neighbours, where its curves are flat.

**2109.14609.** *Hypergraph product codes*: The matrices of the authors are not published. In a test with five random codes [[625,25]], the rates differ by up to 30 %.

**2201.03540.** The paper leaves this open, and nobody wrote down whether we chose before or after a look at its numbers: All clusters of the union-find decoder grow at the same time. The paper does not say in which order they grow. We have no numbers for another order.

**2203.04948.** Chosen after a look at the numbers: which qubits wait with noise. Here they are the data qubits without a gate, and all data qubits between two rounds. The article does not say it exactly. If ancillas without a gate have this noise, too, 2.5 % more shots fail for d = 5.

**2204.13834.** *Memory experiment*, *Different noise for measurements and gates*: The paper used an internal decoder of Google, matching with correlations. The matching with correlations in PyMatching is another implementation of this idea.

**2206.12780.** *Pair measurements on pentagons, correlated matching*: The decoder of the paper is not public. PyMatching with correlations uses the same idea, but not the same rules.

**2208.05601.** The paper leaves this open, and we chose after a look at its numbers: The checks that see the errors which count are measured first. This was chosen with figure 3 for d = 3, where the decoder leaves nothing open: every syndrome is that of at most one error. For the three rules, our rates are 1.01 ± 0.01, 1.01 ± 0.01 and 1.02 ± 0.02 times the published ones. The other way it is 1.15 to 1.22 times. They could be the last ones, as in arXiv:2306.12862, a later paper of the same group. This was our choice before. Only a flipped logical zero is a failure, as in that later paper. Logical errors of both kinds could count. A syndrome that no t errors explain gets the canonical recovery operator of that later paper. It could get the lightest error. The Hadamard gates before the measurements have no errors. They could have those of a gate with one qubit. The curves for d = 3 agree within 2 %, those for d = 5, 7 and 9 differ by 4 to 17 %, and one pseudothreshold of 12 by 4.7 ± 0.3 %. A possible reason, which is not proved: the paper does not say what its decoder does with a syndrome that no t errors explain. For d = 3 there is no such syndrome. The pseudothreshold is that for d = 9 with the rule of Shor, and ours is the higher one. With eight other sets of fixed operators, chosen at random, our rate at the published pseudothreshold for d = 9 with the rule of Shor was 0.91 to 1.13 times the published one, and with those that we use it is 0.82 times. So this choice alone moves the rate by as much. This does not say which of the two results is right. *Average number of rounds, d = 3*, *Average number of rounds, d = 5 to 9*: The paper gives no errors, and does not say how many shots were averaged.

**2302.02192.** *Square grid*, *Hexagonal grid*: The paper used an internal decoder of Google, matching with correlations. The matching with correlations in PyMatching is another implementation of this idea.

**2302.07395.** *Memory of logical X and Z*, *Memory of logical Y, with the published circuits*: The paper used an internal decoder of Google, matching with correlations. The matching with correlations in PyMatching is another implementation of this idea. *Three rounds between perfect measurements*: The paper used an internal decoder of Google, matching with correlations. The matching with correlations in PyMatching is another implementation of this idea. At d=3 and p=0.001 it fails 12 to 25 % more often than published, also when it decodes the published circuits without ScaLERQEC.

**2302.12292.** *Error rate of an injected state*: The correlated matching of the author is not public. That of PyMatching is another version of the same idea, and such decoders differ by about 10 %.

**2305.00784.** The two others are protocols with flags for the code with 7 qubits: there, our pseudothresholds are 33 % higher. ScaLERQEC finds 3.22e-3 for the one that is shorter after a flag and after a syndrome, where the paper has 2.43e-3, and 3.14e-3 for the one with three checks of weight 6, where it has 2.36e-3. In the figure of the paper, the logical error rate of the last one falls about like p at low noise. Ours falls like p^2. With perfect resets, the three pseudothresholds are 4 to 7 % larger.

**2308.08648.** [[625,25,6]] at p = 0.004 does not agree: 0.047 in each cycle, published 0.029. We do not know why, and it may be our mistake. After we had seen this, we looked at three things. First, four other random codes of the same kind have 0.040 to 0.047, so none of them explains it. Second, twice as many iterations do not explain it: they give 0.036 here, but at p = 0.00553, which agrees now, they give 0.099 and not 0.129. Third, 12 cycles in place of 42 give 0.031, the published value within the errors. The supplement says 42 cycles for p ≤ 0.004, the main text 42 below 0.004 and 12 above. In the figure of the main text this point is at 0.0036, so both texts say 42 for it. All 8 rows were counted again on 27 December 2026. In the first counts, the decoder did not know the data errors before each window: our script put them in front of the preparation of the qubits, where they do nothing. The rates changed little by this. On the same shots, the repaired decoder fails 1.10 ± 0.05 times as often at p = 0.004 with 12 cycles, and 1.02 ± 0.03 times as often at p = 0.00553. Why one could think of twice as many iterations: the paper has n/R of them, with n for the size of the code. We take the 625 data qubits, and with the ancillas there are 1225.

**2312.04522.** The paper leaves this open, and we chose after a look at its numbers: For one patch, a difference of up to 5 % is allowed. The published numbers have errors of 0.3 to 1.8 %. Nothing is chosen in the program: with 1 %, it only takes longer until a number is CONFIRMED. *Matching with correlations*: The paper used an early version of the matching with correlations that is now in PyMatching. For one patch at d=5, PyMatching 2.4 fails 10 % more often than published, also when it decodes the published circuit without ScaLERQEC.

**2312.08813.** *Surface code with circuit noise, matching with correlations*: The paper used an early version of the matching with correlations that is now in PyMatching. At distance 3 and in the basis X, PyMatching 2.4 fails 18 % more often than published, also when it decodes the published circuit without ScaLERQEC. *Surface code and repetition code with noisy checks*: The paper used Chromobius, which does the same as matching for these codes, but less accurately. For the surface code with circuit noise, the paper has both decoders, and Chromobius fails 7 to 16 % more often.

**2403.03272.** *A CNOT, each block decoded by itself*: Matching sees the copied errors as Stim splits them, as in the paper. How Stim splits the copied errors depends on the order of the detectors, which is not published. Our rates fall by 2 % if the checks of the two blocks take turns.

**2404.07482.** The bit flips occur twice, before the round and before the measurement of the data qubits, as in the published program. With one layer only, about half as many shots fail for d = 3.

**2406.14445.** *Logical error rate against p, basis Z*: BpOsd repeats its search as long as it finds a more likely solution, the package ldpc of the authors does not. On the same 4000 shots, BpOsd had 106 failures and ldpc 132.

**2406.18655.** The paper leaves this open, and we chose after a look at its numbers: The main figure is decoded with 30 iterations and the factor 1. The paper and its files name several settings. These are the ones of a second file of the authors, which has the same rates as the figure at all 21 points that are in both. With 4 iterations and the factor 0.625, our rates are 2.1 times the published ones. For [[882,48,16]], p is the strength of depolarizing noise, as in the data file.

**2406.19151.** The paper leaves this open: The decoder has the settings in the program of Bravyi et al. (arXiv:2308.07915), whose method the authors follow: min-sum with the parallel schedule, at most 10,000 iterations, the factor 1 - 2^-k in iteration k, and a combination sweep of order 7. The paper does not state its settings. The paper leaves this open, and we chose after a look at its numbers: The pseudo-threshold is the p at which the logical error rate is p, as in the paper's curves. Another usual definition compares with the rate of k qubits without a code, and gives larger values.

**2409.17595.** At distance 5 the paper counts 0, 50 and 263 failures. ScaLERQEC adds up all faults and expects 3.6, 44.3 and 220.5. Chance makes a difference as large in 0.4 % of all cases. The reason is not known. All papers together have about 200 such comparisons, and among so many chance alone gives about one like this. The share of shots without an alarm is the same as ours in six digits.  The authors have two programs that take shots of the states S and Z, perfectionist and twirl_intercept. Both keep a shot if no detector fires, and nothing is corrected.

**2503.10988.** The paper leaves this open, and we chose after a look at its numbers: The settings of BP+OSD, which the paper does not state, are the defaults of the package stimbposd. They agree with another figure of the paper. Other settings give 0.8 to 2.5 times the rates of that figure.

**2505.23567.** These are not the numbers of the paper itself, whose decoder is not public. The authors of arXiv:2505.13599 have decoded its circuits with matching for each observable alone, and published the numbers of failures.

**2510.06159.** The paper leaves this open, and we chose after a look at its numbers: Preparations and measurements have noise. Without this noise, the toric codes of the same paper would fail half as often. Only the X checks are decoded. With the Z checks, too, the rates would be half of the published ones at low noise. The decoder is another one than in the paper, BP+OSD.

**2511.15177.** The paper leaves this open, and we chose after a look at its numbers: The matching of the surface codes has no weights. The paper does not say it, but the spectra tell the two apart. With weights, less than half as many sets of few faults fail. *Surface codes, circuit noise, P(p)*, *Surface codes, circuit noise, f(w)*: The paper counts slightly more faults in the circuit, 16556 instead of 16464 for d = 6. And without weights, many corrections are equally good: another order of the faults alone changes f(3) by up to 9 %. *Sets of d/2 faults that cannot be corrected*: The paper counts slightly more faults in the circuit of the surface code, 16556 instead of 16464 for d = 6.

**2604.21472.** The paper leaves this open, and we chose after a look at its numbers: An injection is discarded if a detector of its two rounds fires, but not for those of the last measurement. If these count, too, the share of the shots that are kept is smaller than published.

**2609.18922.** The published values are exact, so the whole error is ours. No interval fits into an exact number: so each one alone stays OPEN, however close ours is.

**quant-ph/0207088.** The authors choose at random among matchings of equal weight, and PyMatching by a rule of its own. The published rates agree with this rule. If small random changes of the weights choose instead, 5 % fewer shots fail for L = 8 and 11 % fewer for L = 20.
