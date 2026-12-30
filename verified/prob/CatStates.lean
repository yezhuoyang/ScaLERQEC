import CatStates.WaysShor
import CatStates.WaysStrong
import CatStates.WaysWeak
import CatStates.SameRounds
/-!
# Syndrome measurement with cat states and as many rounds as the results ask for (arXiv:2208.05601), distance 3

| File | |
|---|---|
| `Rounds` | the noise of the paper, for p ≤ 3/4 and for p ≤ 1, a round beside it, and the three rules: Shor's, the strong and the weak one. **To be read** |
| `Noise` | both noise models keep what they promise |
| `Code`, `ShorRound`, `Shor`, `AdaptiveStrong`, `AdaptiveWeak`, `Checks` | the Steane code, the round, the three programs and the perfect checks at the end, each with its specification and its proof, as Python writes them |
| `Programs` | short names for the code and the round, and what is proved about each rule |
| `RunsShor`, `RunsStrong`, `RunsWeak` | each program is what stands beside the noise |
| `First` | the first rounds: their noise, and that all checks are 0 without errors |
| `Sums`, `Rows4` | what each error flips, and the order in which the kernel adds up the errors for the averages, for every p |
| `Averages` | from the sums of the kernel to a line `a ≤ ℙ[ a ≠ b ] ≤ b` of the derivation of `𝔼[ rounds ]` |
| `Event` | the event of the logical error rate, `fails`, after the correction for `u` and one more without noise. Its first part is **to be read** |
| `Lookup` | the decoder `Lookup`, its promise, and its answers for this code, which follow from the promise |
| `Rates` | from the sums of the kernel to a line `a ≤ ℙ[ a ≠ b ∧ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ b` |
| `Curves` | the same line once for all p ≤ 0.01, with polynomials as its ends |
| `SameRounds` | all rounds have the same noise, and so the kernel finds the numbers of these polynomials from one round |
| `TablesShor` | the ways through the program of Shor, and that their errors are those of the tables, once for every p ≤ 1/2 |
| `WaysShor`, `WaysStrong`, `WaysWeak` | what each program returns, the ways through it, and the assertion `asks` about its rate. `asks` is **to be read** |

The numbers are not here. `reproductions/p2208_05601.py` writes a short file for each rule about its error rate for all p ≤ 0.01, and one for each published average. Each has its assertion, its derivation, and a theorem with all layers.
-/
