import CatStates.Noise
import CatStates.Averages
import CatStates.Rates
import CatStates.Lookup
/-!
# Syndrome measurement with cat states and as many rounds as the results ask for (arXiv:2208.05601), distance 3

| File | |
|---|---|
| `Rounds` | the noise of the paper, for p ≤ 3/4 and for p ≤ 1, a round beside it, and the three rules: Shor's, the strong and the weak one. **To be read** |
| `Noise` | both noise models keep what they promise |
| `Programs` | the programs, as Python writes them |
| `Runs` | each program is what stands beside the noise |
| `First` | the first rounds: their noise, and that all checks are 0 without errors |
| `Averages` | from the numbers of the kernel to the mean number of rounds, `{ any state of the code } rounds ← Rule(q) ∥ CatGates(p, data) { a ≤ 𝔼[ rounds ] ≤ b }`: `strong_mean`, `weak_mean`, `shor_mean` |
| `Event` | the event of the logical error rate, `fails`, after the correction for `u` and one more without noise. Its first part is **to be read** |
| `WaysStrong`, `WaysWeak`, `WaysShor` | what each program returns, and the ways through it |
| `Rates` | from the numbers to the assertion about the program: `strong_rate`, `weak_rate`, `shor_rate`, for every decoder that gives these eight answers |
| `Lookup` | the decoder `Lookup` gives them: this follows from its promise |

The numbers are not here: `verified/rates/cat_states.py` writes them for one `p`, and Lean checks them.
-/
