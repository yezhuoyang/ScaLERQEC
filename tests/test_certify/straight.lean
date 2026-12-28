import LerProof.EveryLeast
open LerProof Memory Ways
set_option maxRecDepth 100000

/-- The kernel adds up all sets of flips on straight ways through one window of `d = 3` with one round, and of `d = 3`, `5` with 3 and 5 rounds. -/
theorem one₃ : Straight 3 1 (1 / 1000) (1462 / 10000000) = true := by decide +kernel
theorem sum₃ : Straight 3 3 (1 / 1000) (5582 / 10000000) = true := by decide +kernel
theorem sum₅ : Straight 5 5 (1 / 1000) (4829 / 100000000) = true := by decide +kernel

/-- `d = 5`, every decoder, every number of rounds and every `p = a / b ≤ 1 / 1000`: for `5` to `10` rounds the answer is `⊥` or another value than the
flip of `Z̄` with probability at least `4.829 · 10⁻⁵ · (1000 p) ^ 3`, and with 6 more rounds there is one window more. -/
theorem five (r a b : Nat) (hr : 1 ≤ r) (pos : 0 < b) (small : a ≤ b) (low : (a : Rat) / b ≤ 1 / 1000)
    (D : Nat → Option Nat) (proper : (memory 5 r a b).Proper) :
    ((memory 5 r a b).withNoise proper).risk D ((memory 5 r a b).withNoise proper).noneOrOther ≥
      (1 - (1 - 2 * (4829 / 100000000 * (a / b / (1 / 1000)) ^ 3)) ^ ((r + 1) / 6)) / 2 :=
  (memory_straight sum₅ r a b (by decide) (by decide) hr pos low small D).sound

#print axioms five
#print axioms one₃
/-- The first sum of `Straight`, from its definition, without the loops of the kernel. -/
def sets (d s : Nat) : Nat := masses (counts₁ 1) (fun g => if g = (d + 1) / 2 then 1 else 0) ((s + 1) * wide d) ((level (flipsFrom d 0 s) 0).map (Entry.rung d))
  (levels d (flipsFrom d 0 s) 1 (d - 1))
#eval [sets 3 1, sets 3 2, sets 3 3]
