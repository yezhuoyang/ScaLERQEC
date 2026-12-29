import LogicalQ.CurveRounds
/-!
# The smallest example of `CurveRounds.lean`: one bit that is measured again and again

In each round the bit is flipped with the probability `p`, and then it is measured, and the result is flipped with the probability `p`.  There are two rounds.  The event: both results are the same, and
the bit is not as at the beginning.  By hand: `x₀, x₁` are the flips of the bit and `m₀, m₁` those of the results.  The results are the same if `x₁ = m₀ ⊕ m₁`, and the bit is flipped if `x₀ ⊕ x₁ = 1`.

| m₀ m₁ | x₁ | x₀ | errors |
|---|---|---|---|
| 0 0 | 0 | 1 | 1 |
| 1 0 | 1 | 0 | 2 |
| 0 1 | 1 | 0 | 2 |
| 1 1 | 0 | 1 | 3 |

So `ℙ = 1·p·(1 − p)³ + 2·p²·(1 − p)² + 1·p³·(1 − p)`, and the numbers are 0, 1, 2, 1, 0.
-/
namespace LogicalQ.Noise.Signs.Example
open LerProof (Factors.Test)

/-- One round.  Bit 0 is the comparison with the round before, bit 1 the comparison of the next round with this one, and bit 2 is the bit at the end. -/
def oneRound : Shares := [[(0b101, 1)], [(0b011, 1)]]
/-- Two rounds.  Bits 0, 1 and 2 are the comparisons: the first result with 0, the second one with the first one, and the end with the second one.  Bit 3 is the bit at the end. -/
def twoRounds : Shares := [[(0b1001, 1)], [(0b0011, 1)], [(0b1010, 1)], [(0b0110, 1)]]
/-- The comparisons, the last one first -/
def nodes : List (List (List ℕ)) := [[[2]], [[1]], [[0]]]

theorem same : SameRounds twoRounds nodes [[3]] (inRound [[1]] [[0]] [[2]] oneRound) 1 1 := .of_pieces 2 2 (by decide) (by decide +kernel) (by decide +kernel)
/-- In `free`, `true` says that this comparison is 0.  `forms` has only the bit at the end. -/
def event : Asks where
  idle := 0
  places := 4
  nodes := nodes
  free := [false, true, false]
  forms := [([0, 0, 0], 1)]
  g := .bit [0]
  Ns := [0, 1, 2, 1, 0]
theorem counted : rounds oneRound [[1]] [[0]] [[2]] 1 1 (1, 1, 1) (fun _ => 0) 11 4 [event] = true := by decide +kernel
/-- The numbers of the table above -/
theorem numbers : Coefficients twoRounds 4 1 4 [.not (.bit [1]), .bit [3]] [0, 1, 2, 1, 0] :=
  .of_rounds (m := 0) same (by decide) counted (List.mem_singleton.2 rfl) rfl (by decide +kernel)
end LogicalQ.Noise.Signs.Example
