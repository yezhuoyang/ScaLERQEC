"""Six rounds of the bicycle code [[72,12,6]] with noise at every operation, as in Gong, Cammerer and Renes 2024 (arXiv:2403.18901) and Hillmann et al. 2025 (arXiv:2406.18655): a lower end for every decoder.

    ℙ[ ∃ i ∈ {0..11}, Z̄[i](q) ≠ (−1)^c[i] ] ≥ 58968·p³ − 4710000·p⁴ − 359000000·p⁵ − 9410000000·p⁶   for 0 ≤ p ≤ 1/100

for every decoder that reads the 252 bits of the Z checks, where c[i] is its answer for Z̄[i]. This is the rate of all six rounds. The end is more than 0 for p ≤ 0.0074:

| p | the end | 2403.18901, all rounds at once | in windows | 2406.18655, BP+LSD | BP+LSD of order 0 |
|---|---|---|---|---|---|
| 0.001 | 5.38e-5 | 1.19e-4 | 1.42e-4 | 2.03e-4 | 2.41e-4 |
| 0.002 | 3.84e-4 | 1.56e-3 | 2.14e-3 | 3.15e-3 | 3.34e-3 |

The article says that all idle qubits have noise. The authors' program has one idle error for each data qubit and round, and none for the right block in the last round; their notebook says that only one is implemented
(https://github.com/gongaa/SlidingWindowDecoder/blob/0e088feb22c0543ecc6e8c33faba6e28c4483147/IBM.ipynb). The proved end is about this program.

There is no upper end for the decoders of the papers, so no number is reproduced by this.

    python reproductions/p2403_18901.py folder    # finds the 7,200 families of sets of three errors in about 20 minutes, and writes the derivation for Lean
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "verified/prob"))
import bicycle_count

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    bicycle_count.write("once", Path(sys.argv[1]))
