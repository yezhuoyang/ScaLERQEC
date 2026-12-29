import LogicalQ.StepsStretch
import LogicalQ.StepsSame
import LogicalQ.SameNoise
/-!
# The table of errors, round by round: an example by hand

Three qubits, begun in |000⟩, and two rounds.  In each round first every qubit flips with probability `p`, and then the checks Z(q[0])·Z(q[1]) and Z(q[1])·Z(q[2]) are measured, with the
results `a[t, 0]` and `a[t, 1]`.  At the end both are measured once more, without noise: `b`.  The decoder gets six bits, the changes from one round to the next one:

| bit | 0, 1 | 2, 3 | 4, 5 |
|---|---|---|---|
| | `a[0, i]` | `a[0, i] ⊕ a[1, i]` | `a[1, i] ⊕ b[i]` |

A flip of `q[0]` in round 0 changes the result of the first check in both rounds and at the end, so it flips bit 0 only, and Z(q[0]).  A flip of `q[1]` in round 1 flips the bits 2 and 3.
In the numbers below, bit `k` has the value `2^k`, and Z(q[0]) has the value 64.  So the six errors are `65, 3, 2` and `68, 12, 8`.

`state` says what a flip of each qubit does before round 0, before round 1, behind the loop, and at the end.  The kernel checks one round at a time.
-/
namespace LogicalQ.StretchExample
open Noise ScalerCore.Clifford
open SameNoise (call noisy quiet)

/-- `a[0, i], a[0, i] ⊕ a[1, i], a[1, i] ⊕ b[i]`: the outputs are `q`, `a[0]`, `a[1]` and `b`. -/
def reads : Reads := .rows "d" [.all "i" 0 1 fun i => .is (.part 1 i), .all "i" 0 1 fun i => .xor (.is (.part 1 i)) (.is (.part 2 i)), .all "i" 0 1 fun i => .xor (.is (.part 2 i)) (.is (.part 3 i))]
/-- `Z(q[0]) = 1` and `Z(q[j])·Z(q[j + 1]) = 1` at the beginning: this is |000⟩.  Each comparison of the walk goes back to one of these three. -/
def zeros : List Input := [.is (.on [.Z] [.part 0 0]) .one, .all "j" 0 1 fun j => (.on [.Z, .Z] [.part 0 j, .part 0 (j + 1)], .one)]

/-- `{ Z(q[0]) = Z(q[0])·Z(q[1]) = Z(q[1])·Z(q[2]) = 1 } for t ∈ {0..1} { q, a[t] ← Wait(q) ∥ Flip(p) } ; q, b ← Wait(q) ∥ nothing ; c ← D(d), for every decoder D { c ≠ Z(q[0]) }` -/
def assertion : Experiment 3 where
  name := "TwoRounds"
  numbers := ["p"]
  range := [[(.num 0 0), (.name "p"), (.div (.num 1 0) (.num 2 0))]]
  input := zeros
  event := .differ (.on [.Z] [.part 0 0]) (.sign (.is (.part 4 0)))
  ends := []
  runs := [{ loop := some ("t", 2), calls := [call .all ⟨"a", some "t"⟩] }, { calls := [call .nothing ⟨"b", none⟩] }]
  noise := SameNoise.flip false
  resting := [0, 1, 2]
  circuit := [⟨2, noisy [0, 1, 2]⟩, ⟨1, quiet⟩]
  decoded := "D"
  decoder := ⟨.skip, 0, 0, 0, [], 0⟩
  whose := .every
  reads
  answer := ("c", 1)

/-- The results have the numbers 3, 4 in round 0, 5, 6 in round 1, and 7, 8 at the end.  Before them are the three values at the beginning. -/
def found : Found where
  given := (List.replicate 2 SameNoise.given).flatten ++ SameNoise.checks
  asked := { bits := [[3], [4], [3, 5], [4, 6], [5, 7], [6, 8]], parts := [⟨[0], [], [0]⟩], event := .unequal 0 }
  operators := [[⟨0, false, true⟩]]
  places := [[65], [3], [2], [68], [12], [8]]
  shares := [1, 1, 1, 1, 1, 1]
  parts := 1
  errors := 2
  parameter := "p"
  most := (1, 2)
  graph := []

/-- Numbers with seven bits, one after the other -/
def pack (l : List ℕ) : ℕ := (l.zipIdx.map fun x => x.1 <<< (7 * x.2)).sum
/-- A result that is reported wrong flips these bits.  The last one is Z(q[0]). -/
def wrong : ℕ := pack [0, 0, 0, 5, 10, 20, 40, 16, 32, 64]
def state (t : ℕ) : Flat := ([⟨pack [65, 3, 2], 0, wrong⟩, ⟨pack [68, 12, 8], 0, wrong⟩, ⟨pack [80, 48, 32], 0, wrong⟩, ⟨pack [64, 0, 0], 0, wrong⟩] : List Flat).getD t {}
def at_ (t : ℕ) : Pos := ⟨3 + 2 * t, 0⟩
def start : Start := (assertion.start []).getD []
def reading : Reading := found.reading 3

theorem round0 : stretch reading SameNoise.given (noisy [0, 1, 2]) (at_ 0) (at_ 1) (state 0) (state 1) [[65], [3], [2]] [1, 1, 1] = true := by decide +kernel
theorem round1 : stretch reading SameNoise.given (noisy [0, 1, 2]) (at_ 1) (at_ 2) (state 1) (state 2) [[68], [12], [8]] [1, 1, 1] = true := by decide +kernel
theorem behind : stretch reading SameNoise.checks quiet (at_ 2) (at_ 3) (state 2) (state 3) [] [] = true := by decide +kernel
/-- The errors of round 0 are not those of round 1. -/
theorem not_round1 : stretch reading SameNoise.given (noisy [0, 1, 2]) (at_ 1) (at_ 2) (state 1) (state 2) [[65], [3], [2]] [1, 1, 1] = false := by decide +kernel
/-- A state that says too little about a flip of `q[1]` is refused. -/
theorem not_state : stretch reading SameNoise.given (noisy [0, 1, 2]) (at_ 1) (at_ 2) ⟨pack [68, 4, 8], 0, wrong⟩ (state 2) [[68], [12], [8]] [1, 1, 1] = false := by decide +kernel

theorem both_rounds : Stretch reading found.given (unroll assertion.circuit) (after (start.map fun x => (.pad x.2 : Op))) (at_ 3) (state 0) (state 3) found.places found.shares :=
  Stretch.rounds (at_ := at_) (m := 3) 2 (fun | 0, _ => .of round0 | 1, _ => .of round1) (.of behind)

/-- The circuit is that of the text, its errors are the six of the table, and without errors nothing is flipped. -/
theorem right : found.Right assertion :=
  .of (by decide +kernel) (Found.known_of (by decide +kernel)) (by decide) (s := start) (by decide +kernel) both_rounds (by decide +kernel)
end LogicalQ.StretchExample
