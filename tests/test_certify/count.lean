import LerProof.EveryNumbers
open LerProof Memory
set_option maxRecDepth 100000

/-- The kernel adds up all ways from side to side with 2 to 12 errors for `d = 3`, one number for each, and one for all with more errors. -/
theorem sum₃ : Fits uneven 3 { errors := 12 } (1 / 1000) (717 / 1000000) = true := by decide +kernel
theorem sum₅ : Fits uneven 5 { errors := 14 } (1 / 1000) (1061 / 10000000) = true := by decide +kernel
theorem sum₇ : Fits uneven 7 { errors := 16 } (1 / 1000) (1551 / 100000000) = true := by decide +kernel

/-- `d = 7`: for `matching` with the weights 5, 6 and 4 and `2 ^ 24` words of its memory for proposals, every number of rounds up to 10000 and every
`p = a / b ≤ 1 / 1000`, the answer is another value than the flip of `Z̄` with probability at most `(r + 1) · 1.551 · 10⁻⁵ · (1000 p) ^ 4`. -/
theorem seven (r a b : Nat) (hr : 1 ≤ r) (most : r ≤ 10000) (pos : 0 < b) (small : a ≤ b) (low : (a : Rat) / b ≤ 1 / 1000)
    (propose : Nat → List Nat) (proper : (memory 7 r a b).Proper) :
    ((memory 7 r a b).withNoise proper).risk (matching (heavy uneven 7 r).graph (net 7 r).n (2 ^ 24) propose)
      ((memory 7 r a b).withNoise proper).otherAnswer ≤ (r + 1) * (1551 / 100000000) * (a / b / (1 / 1000)) ^ 4 :=
  (memory_count sum₇ r a b (2 ^ 24) (by decide) (by decide) hr pos small low (by omega) propose).sound

#print axioms seven
#print axioms sum₃
#print axioms sum₅
/-- The ways with `n` errors that weigh at least as much as the free steps, read off one number (`ways_numbers`). -/
noncomputable def count (d n : Nat) : Nat :=
  nth (n - 1) (numbers uneven d n (room 40) (room 40 ^ (6 * n + 1)) (tableOf uneven d (6 * n / 4))) % room 40 ^ (6 * n + 1) % (room 40 - 1)
theorem counts : [count 3 1, count 3 2, count 3 3, count 5 2, count 5 3] = [0, 138544, 294528661, 0, 224480861] := by decide +kernel
/-- The same without the program. -/
def slow (d n : Nat) : Nat := ways uneven d (6 * n / 4) (fun g => if g ≤ 6 * n then 1 else 0) (n - 1)
#eval [slow 3 1, slow 3 2, slow 5 2]
