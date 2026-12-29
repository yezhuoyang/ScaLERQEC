# Published results

1,825 published numbers from 50 papers. (For one of the papers, 2505.23567, another group has published the numbers.) Every paper
has one script in [reproductions/](../reproductions), which builds its circuits, noise models and decoders with the public interface,
and **[a page with plots](https://yezhuoyang.github.io/ScaLERQEC/papers/)**.

## Reproduced by a proof: 93 of 1,825, and 8 statements about codes

A number is **reproduced** if Lean has checked a derivation for both ends of it, or for its exact value, and also everything that
this rests on: the code, the program, the noise, the decoder, and that the circuit in the theorem is this program with this noise.
Samples do not count.

| paper | reproduced | what | upper end / lower end, at most | decoders in the theorem |
|---|---|---|---|---|
| [1108.5738](../reproductions/s1108_5738.py) | 24 of 39 | 24 numbers of 3 polynomials | exact | `Fewest`: a smallest set of errors |
| [1905.06903](../reproductions/s1905_06903.py) | 3 of 23 | all 3 output errors with perfect logical gates | exact | none: only the shots with d = 0 count |
| [2307.10147](../reproductions/s2307_10147.py) | 2 of 14 | 2 rates of the patches from 3 × 3 to 7 × 3 at p = 0.001 | less than 1.0001 | every one at most 1/100 from a lightest set; for the paper's PyMatching this is tested, not proved |
| [2404.07482](../reproductions/s2404_07482.py) | 3 of 46 | 3 rates of the color codes with d = 3 and 5 under bit flips | 1.03 | every one that answers by smallest sets on each lattice; for the paper's PyMatching this is tested, not proved |
| [2407.18490](../reproductions/s2407_18490.py) | 8 statements about codes | k and the distance of the four codes |  |  |
| [2409.17595](../reproductions/s2409_17595.py) | 17 of 28 | 17 rates of a Clifford state at distance 3 | less than 1.0001 | none: only the shots with d = 0 count |
| [2502.07150](../reproductions/s2502_07150.py) | 11 of 11 | 11 rates of nine surface codes of distance 3 | 1.01 | every one at most 1/20 from a lightest set; for the paper's PyMatching this is tested, not proved |
| [2511.15177](../reproductions/s2511_15177.py) | 17 of 93 | the counts 24 and 120, eight rates of the two tori with d = 6, and seven shares f(w) of the sets of w flips that fail | 5.67 | every one with a set of the fewest flips; that the paper's is one is not proved |
| [2604.21472](../reproductions/s2604_21472.py) | 16 of 60 | 16 numbers of injected states at distance 3 | less than 1.0001 | every one at most 1/50 from a lightest set; for the paper's PyMatching this is tested, not proved |

<details><summary>The 93 numbers, each with its ends</summary>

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
| [2307.10147](../reproductions/s2307_10147.py) | Rotated surface code, basis = X, h = 3, w = 3, p = 0.001 | 3.509e-04 | 3.5212610e-04 to 3.5212630e-04 | a sample of the proved rate, within one standard deviation |
| [2307.10147](../reproductions/s2307_10147.py) | Rotated surface code, basis = Z, h = 3, w = 3, p = 0.001 | 3.635e-04 | 3.6508180e-04 to 3.6510760e-04 | a sample of the proved rate, within one standard deviation |
| [2404.07482](../reproductions/s2404_07482.py) | Bit flips, d = 3, p = 0.08 | 0.167 | 1.6714190e-01 to 1.6714200e-01 | below the end, within one standard deviation |
| [2404.07482](../reproductions/s2404_07482.py) | Bit flips, d = 5, p = 0.02 | 0.003949 | 3.9604650e-03 to 4.0652640e-03 | below the end, within one standard deviation |
| [2404.07482](../reproductions/s2404_07482.py) | Bit flips, d = 5, p = 0.05 | 0.04768 | 4.7739830e-02 to 4.9200660e-02 | below the end, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = S, p = 0.0005 | 4.000e-08 | 4.1255977e-08, rounded | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = S, p = 0.001 | 3.423e-07 | 3.4166265e-07, rounded | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = S, p = 0.002 | 2.846e-06 | 2.9326106e-06, rounded | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = S, p = 0.003 | 1.063e-05 | 1.0636330e-05, rounded | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = S, p = 0.005 | 5.347e-05 | 5.7140839e-05, rounded | a sample of the proved rate, within three standard deviations |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = S, p = 0.01 | 6.707e-04 | 6.8198220e-04, rounded | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = Z, p = 0.001 | 2.869e-07 | 2.8628449e-07, rounded | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = Z, p = 0.002 | 2.397e-06 | 2.4598466e-06, rounded | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = Z, p = 0.003 | 8.862e-06 | 8.9328525e-06, rounded | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = Z, p = 0.005 | 5.057e-05 | 4.8137651e-05, rounded | a sample of the proved rate, within two standard deviations |
| [2409.17595](../reproductions/s2409_17595.py) | Cultivation at distance 3, states S and Z, state = Z, p = 0.01 | 5.991e-04 | 5.8058558e-04, rounded | a sample of the proved rate, within two standard deviations |
| [2409.17595](../reproductions/s2409_17595.py) | Bell pairs and teleportation at distance 3, state S, injection = bell, d = 3, p = 0.0005 | 4.913e-08 | 4.8929610e-08, rounded | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Bell pairs and teleportation at distance 3, state S, injection = bell, d = 3, p = 0.001 | 3.920e-07 | 3.9921477e-07, rounded | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Bell pairs and teleportation at distance 3, state S, injection = bell, d = 3, p = 0.002 | 3.254e-06 | 3.3249210e-06, rounded | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Bell pairs and teleportation at distance 3, state S, injection = teleport, d = 3, p = 0.0005 | 7.276e-08 | 7.1685038e-08, rounded | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Bell pairs and teleportation at distance 3, state S, injection = teleport, d = 3, p = 0.001 | 5.792e-07 | 5.8366549e-07, rounded | a sample of the proved rate, within one standard deviation |
| [2409.17595](../reproductions/s2409_17595.py) | Bell pairs and teleportation at distance 3, state S, injection = teleport, d = 3, p = 0.002 | 4.810e-06 | 4.8411398e-06, rounded | a sample of the proved rate, within one standard deviation |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.0001, d = 3, copies = 9 | 2.242e-05 | 2.3675686e-05 to 2.3675696e-05 | a sample of the proved rate, within two standard deviations |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.0002, d = 3, copies = 9 | 8.839e-05 | 9.4443597e-05 to 9.4443658e-05 | a sample of the proved rate, within three standard deviations |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.0003, d = 3, copies = 9 | 2.206e-04 | 2.1191322e-04 to 2.1191332e-04 | a sample of the proved rate, within two standard deviations |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.0005, d = 3, copies = 9 | 5.617e-04 | 5.8538373e-04 to 5.8538434e-04 | a sample of the proved rate, within two standard deviations |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.00075, d = 3, copies = 9 | 1.277e-03 | 1.3078752e-03 to 1.3078768e-03 | a sample of the proved rate, within one standard deviation |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.001, d = 3, copies = 9 | 2.282e-03 | 2.3085816e-03 to 2.3085832e-03 | a sample of the proved rate, within one standard deviation |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.002, d = 3, copies = 9 | 9.265e-03 | 8.9629334e-03 to 8.9769085e-03 | above the end, within two standard deviations |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.003, d = 3, copies = 9 | 2.036e-02 | 1.9580541e-02 to 1.9580914e-02 | a sample of the proved rate, within three standard deviations |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.005, d = 3, copies = 9 | 5.051e-02 | 5.0935090e-02 to 5.0935678e-02 | a sample of the proved rate, within one standard deviation |
| [2502.07150](../reproductions/s2502_07150.py) | Nine surface codes of distance 3, p = 0.0075, d = 3, copies = 9 | 1.095e-01 | 1.0492032e-01 to 1.0508078e-01 | above the end, within two standard deviations |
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
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = corner, state = Z, d = 3, p = 0.001 | 3.894e-03 | 4.1133115e-03 to 4.1133116e-03 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = corner, state = Z, d = 3, p = 0.005 | 2.208e-02 | 2.1476828e-02 to 2.1476830e-02 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = corner, state = X, d = 3, p = 0.001 | 2.189e-03 | 1.9978756e-03 to 1.9978757e-03 | a sample of the proved rate, within two standard deviations |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = corner, state = X, d = 3, p = 0.005 | 1.134e-02 | 1.1290725e-02 to 1.1290726e-02 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = middle, state = Z, d = 3, p = 0.001 | 2.085e-03 | 1.9823968e-03 to 1.9823969e-03 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = middle, state = Z, d = 3, p = 0.005 | 1.058e-02 | 1.0903241e-02 to 1.0903242e-02 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = middle, state = X, d = 3, p = 0.001 | 2.250e-03 | 2.1843021e-03 to 2.1843022e-03 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection with post-selection, place = middle, state = X, d = 3, p = 0.005 | 1.128e-02 | 1.1972479e-02 to 1.1972480e-02 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = corner, state = Z, d = 3, p = 0.001 | 9.030e-01 | 9.0289666e-01 to 9.0289667e-01 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = corner, state = Z, d = 3, p = 0.005 | 6.068e-01 | 6.0237995e-01 to 6.0237996e-01 | a sample of the proved rate, within two standard deviations |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = corner, state = X, d = 3, p = 0.001 | 9.010e-01 | 9.0289666e-01 to 9.0289667e-01 | a sample of the proved rate, within three standard deviations |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = corner, state = X, d = 3, p = 0.005 | 5.997e-01 | 6.0237995e-01 to 6.0237996e-01 | a sample of the proved rate, within two standard deviations |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = middle, state = Z, d = 3, p = 0.001 | 9.027e-01 | 9.0163768e-01 to 9.0163769e-01 | a sample of the proved rate, within two standard deviations |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = middle, state = Z, d = 3, p = 0.005 | 5.956e-01 | 5.9824770e-01 to 5.9824771e-01 | a sample of the proved rate, within two standard deviations |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = middle, state = X, d = 3, p = 0.001 | 9.023e-01 | 9.0163768e-01 to 9.0163769e-01 | a sample of the proved rate, within one standard deviation |
| [2604.21472](../reproductions/s2604_21472.py) | Injection, share of the shots that are kept, place = middle, state = X, d = 3, p = 0.005 | 6.027e-01 | 5.9824770e-01 to 5.9824771e-01 | a sample of the proved rate, within two standard deviations |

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

<details><summary>2307.10147: what the theorems say and a derivation</summary>

The paper decodes with PyMatching. Each theorem is about every decoder whose set of edges is at most 1/100 heavier than a lightest one. Blossom is proved to be one. For PyMatching this is tested, not proved: for all patterns of the 3 × 3 patches, and for samples of patterns of the others. The published numbers are samples. For the four patches 3 × 3, Z 5 × 3 and X 3 × 5 Lean adds up all patterns of detectors, so the ends are close to each other, and the samples lie a little outside: 0.3 and 0.4 % below, and 0.09 and 0.05 % above. Their own error is 14 to 17 %, if the paper took the P^−1.5 shots that it names as the least. For the other patches the ends are a factor of 2 to 3.6 apart, and the samples lie between them. The lower end holds for every decoder. The two 7 × 7 patches have no theorem yet. In these theorems X and Z are exchanged compared with the paper: its basis X is the memory of Z̄ here, and its basis Z the memory of X̄. After this exchange every error flips the same detectors with the same probability as in the circuits of the authors. This is tested for the ten patches whose circuits we have: all but 5 × 5. `3.5212610e-04 ≤ ℙ[ c ≠ L ] ≤ 3.5212630e-04`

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

<details><summary>2407.18490: what the theorems say</summary>

The distance ≥ 9 of ⟦625, 25, 9⟧ follows from a theorem about products of codes: the kernel looks at the 2⁵ words of the classical code, and at no error on the 625 qubits. For the other three codes these are 2³, 2³ and 2⁴ words. `⟦117, 9, 4⟧`, `⟦225, 9, 6⟧`, `⟦400, 16, 8⟧`, `⟦625, 25, 9⟧`

</details>

<details><summary>2409.17595: what the theorems say and a derivation</summary>

No decoder: only the shots with d = 0 count. Each theorem says how often this is, too. The six points of the state T are not among these numbers: the program has T gates there, and no theorem is about them yet. `4.1255977e-08 ≤ ℙ[ YYYYYYY(q) ≠ 1 | d = 0 ] ≤ 4.1255977e-08`

The derivation of StateS_0_0005, line by line:

```text
theorem StateS_0_0005 (p : ℝ)
p = 1/2000
{ any state }
{ 0.8285996608 ≤ ℙ[ d = 0 ] ≤ 0.8285996609,
  4.125597691·10⁻⁸ ≤ ℙ[ YYYYYYY(q) ≠ 1 | d = 0 ] ≤ 4.125597692·10⁻⁸ }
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
  3  ℙ[ ∂T = 0 ] ≥ 0.8285996608
       by H-sum: the kernel adds up the errors with ∂T = 0
  4  ℙ[ ∂T = 0 ] ≤ 0.8285996609
       by H-sum: the kernel adds up the errors with ∂T = 0
  5  ℙ[ L(T) = 1 | ∂T = 0 ] ≥ 4.125597691·10⁻⁸
       by H-sum: the kernel adds up the errors with ∂T = 0
  6  ℙ[ L(T) = 1 | ∂T = 0 ] ≤ 4.125597692·10⁻⁸
       by H-sum: the kernel adds up the errors with ∂T = 0
  ∴  the theorem, by Born's rule, lines 3, 4, 5 and 6
```

</details>

<details><summary>2502.07150: what the theorems say and a derivation</summary>

The paper decodes with PyMatching. Each theorem is about every decoder whose set of edges is at most 1/20 heavier than a lightest one. Blossom is proved to be one. For PyMatching this is tested for every pattern of detectors, not proved. That rounds and codes are independent is an assumption of the paper, and its formula is a part of the theorem. `2.3675686e-05 ≤ 1 − ((1 + (1 − 2·ℙ[ c ≠ L ])^(1/3))/2)⁹ ≤ 2.3675696e-05`

The derivation of Surface3At10, line by line:

```text
theorem Surface3At10 (p : ℝ)
p = 1/10000
{ any state }
{ 7.891937·10⁻⁶ ≤ ℙ[ c ≠ L ] ≤ 7.89194·10⁻⁶ }
L, s, e ← Memory(3, 3)(0)
  q : Surface(3), one logical qubit, prepared with Z̄(q) = 1
  (−1)^s[r, i] ≔ S[i](q), measured in round r | r ∈ {0..2}, i ∈ {0..7}
  (−1)^L ≔ Z̄(q), measured at the end
  (−1)^e[i] ≔ (−1)^s[2, i + 4] · S[i + 4](q), measured at the end | i ∈ {0..3}
FourRates(p)
d ≔ s[0, i] | i ∈ {4..7}, s[r, i] ⊕ s[r + 1, i] | r ∈ {0..1}, i ∈ {0..7}, e[i] | i ∈ {0..3}
c ← D(d), for Blossom and every other decoder D with
  c = L(C), where ∂C = d, and C is at most 1/20 heavier than a lightest such set of edges
  an edge with the probability P under FourRates(p) weighs ln((1 − P)/P)

where
  E ≔ c ≠ L
  T ≔ the errors that happen
  ∂T ≔ the bits of d that T flips
  L(T) ≔ 1 if T changes whether c = L, otherwise 0
  C ≔ a set of edges; ∂C and L(C) are what its edges flip together
  near(s) ≔ the sets C with ∂C = s that are at most 1/20 heavier than any other such set

  1  { any state } L, s, e ← Memory(3, 3)(0) with errors T { d = ∂T, L(T) = L }
       by H-flow
  2  ∀ s: { s = d } D { c = L(C) for a C ∈ near(s) }
       by H-decoder: the theorem asks this of D
  3  ∀ s: { s = d } Blossom { c = L(C) for a C ∈ near(s) }
       by H-decoder
  4  ℙ[ L(C) ≠ L(T) for every C ∈ near(∂T) ] ≥ 7.891937·10⁻⁶
       by H-sum: the kernel adds up all values of ∂T
  5  ℙ[ L(C) ≠ L(T) for a C ∈ near(∂T) ] ≤ 7.89194·10⁻⁶
       by H-sum: the kernel adds up all values of ∂T
  6  ℙ[E] ≥ 7.891937·10⁻⁶
       by H-weaken, lines 2 and 4: c = L(C) for one such C
  7  ℙ[E] ≤ 7.89194·10⁻⁶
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

Only the shots in which no check of the two rounds fires count. Each theorem has both numbers: how many shots these are, and their error rate. The paper decodes with PyMatching. The theorems are about every decoder that finds, for these shots, a set of edges at most 1/50 heavier than a lightest one. Blossom is proved to be one. For PyMatching this is tested for each of the 16 patterns that are left, not proved. All 16 published numbers are samples. They lie outside of the ends, because these are narrow: by at most 2.1 standard deviations of the paper's own counts, and 9 of the 16 by less than one. `4.1133115e-03 ≤ ℙ[ c ≠ L | d[0..10] = 0 ] ≤ 4.1133116e-03`

The derivation of CornerZ_0_001, line by line:

```text
theorem CornerZ_0_001 (p : ℝ)
p = 1/1000
{ any state }
{ 0.90289666 ≤ ℙ[ d[0..10] = 0 ] ≤ 0.90289667,
  0.0041133115 ≤ ℙ[ c ≠ L | d[0..10] = 0 ] ≤ 0.0041133116 }
L, s, e ← InjectZ(3, 2)(0)
  q : Surface(3), one logical qubit, prepared with Z̄(q) = 1 and S[i](q) = 1 | i ∈ {1, 3, 7}
  (−1)^s[r, i] ≔ S[i](q), measured in round r | r ∈ {0..1}, i ∈ {0..7}
  (−1)^L ≔ Z̄(q), measured at the end
  (−1)^e[i] ≔ (−1)^s[1, i + 4] · S[i + 4](q), measured at the end | i ∈ {0..3}
TurnedBases(p, data)
  data ≔ {q[0], q[1], q[2], q[4], q[5], q[8], q[3], q[6], q[7]}
d ≔ s[0, 1], s[0, 3], s[0, 7], s[0, i] ⊕ s[1, i] | i ∈ {0..7}, e[i] | i ∈ {0..3}
c ← D(d), for Blossom and every other decoder D with
  c = L(C) if d[0..10] = 0, where ∂C = d, and C is at most 1/50 heavier than a lightest such set of edges
  an edge with the probability P under TurnedBases(p, data) weighs ln((1 − P)/P)
only the shots with d[0..10] = 0 count

where
  E ≔ c ≠ L
  T ≔ the errors that happen
  ∂T ≔ the bits of d that T flips
  L(T) ≔ 1 if T changes whether c = L, otherwise 0
  C ≔ a set of edges; ∂C and L(C) are what its edges flip together
  near(s) ≔ the sets C with ∂C = s that are at most 1/50 heavier than any other such set

  1  { any state } L, s, e ← InjectZ(3, 2)(0) with errors T { d = ∂T, L(T) = L }
       by H-flow
  2  ∀ s with s[0..10] = 0: { s = d } D { c = L(C) for a C ∈ near(s) }
       by H-decoder: the theorem asks this of D
  3  ∀ s: { s = d } Blossom { c = L(C) for a C ∈ near(s) }
       by H-decoder
  4  ℙ[ ∂T[0..10] = 0 ] ≥ 0.90289666
       by H-sum: the kernel adds up the errors that flip none of these bits
  5  ℙ[ ∂T[0..10] = 0 ] ≤ 0.90289667
       by H-sum: the kernel adds up the errors that flip none of these bits
  6  ℙ[ L(C) ≠ L(T) for every C ∈ near(∂T) | ∂T[0..10] = 0 ] ≥ 0.0041133115
       by H-sum: the kernel adds up all values of ∂T with these bits 0
  7  ℙ[ L(C) ≠ L(T) for a C ∈ near(∂T) | ∂T[0..10] = 0 ] ≤ 0.0041133116
       by H-sum: the kernel adds up all values of ∂T with these bits 0
  8  ℙ[ E | ∂T[0..10] = 0 ] ≥ 0.0041133115
       by H-weaken, lines 2 and 6: c = L(C) for one such C
  9  ℙ[ E | ∂T[0..10] = 0 ] ≤ 0.0041133116
       by H-weaken, lines 2 and 7: c = L(C) for one such C
  ∴  the theorem, by Born's rule, lines 4, 5, 8 and 9
```

</details>

We keep the statement and its derivation, line by line, and not the long proof behind them: Lean can make it again on your computer.

    python reproductions/theorems.py --again ColorFlips3    # about two minutes, with Lean 4

773 of the 1,825 numbers have no program in LogicalQ yet: nothing says what the code and the circuit promise. 179 of the 1,825 numbers: the paper's decoder is not public. 116 of the 1,825 numbers: the paper does not say what its decoder does after more than t errors.

| paper | numbers | reproduced | proved; the published value is outside the proved ends | open | of these: both ends for the circuit | one end for the circuit |
|---|---|---|---|---|---|---|
| [1108.5738](../reproductions/s1108_5738.py) | 39 | 24 |  | 15 |  |  |
| [1905.06903](../reproductions/s1905_06903.py) | 23 | 3 |  | 20 |  |  |
| [2307.10147](../reproductions/s2307_10147.py) | 14 | 2 |  | 12 |  |  |
| [2404.07482](../reproductions/s2404_07482.py) | 46 | 3 |  | 43 |  |  |
| [2409.17595](../reproductions/s2409_17595.py) | 28 | 17 |  | 11 |  |  |
| [2502.07150](../reproductions/s2502_07150.py) | 11 | 11 |  | 0 |  |  |
| [2511.15177](../reproductions/s2511_15177.py) | 93 | 17 |  | 76 |  |  |
| [2604.21472](../reproductions/s2604_21472.py) | 60 | 16 |  | 44 |  |  |
| the other 42 papers | 1,511 | 0 | | 1,511 | | |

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
| | Pseudothresholds | 3 | 0.0022 to 0.0037 | 0.997 (0.990 to 1.004) | measured, agrees |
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
