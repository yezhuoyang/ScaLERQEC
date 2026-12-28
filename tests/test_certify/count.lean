import LerProof.EveryNumbers
open LerProof Memory
set_option maxRecDepth 100000

/-- The kernel adds up all ways from side to side with 2 to 19 errors for `d = 3`. -/
theorem sum₃ : Fits 3 19 288 (1 / 1000) (183 / 100000) = true := by decide +kernel
theorem sum₅ : Fits 5 22 376 (1 / 1000) (472 / 1000000) = true := by decide +kernel
theorem sum₇ : Fits 7 24 440 (1 / 1000) (981 / 10000000) = true := by decide +kernel

/-- `d = 7`: for `matching` with `2 ^ 24` words of its memory for proposals, every number of rounds up to 10000 and every `p = a / b ≤ 1 / 1000`,
the answer is another value than the flip of `Z̄` with probability at most `(r + 1) · 9.81 · 10⁻⁵ · (1000 p) ^ 4`. -/
theorem seven (r a b : Nat) (hr : 1 ≤ r) (most : r ≤ 10000) (pos : 0 < b) (small : a ≤ b) (low : (a : Rat) / b ≤ 1 / 1000)
    (propose : Nat → List Nat) (proper : (memory 7 r a b).Proper) :
    ((memory 7 r a b).withNoise proper).risk (matching (net 7 r).graph (net 7 r).n (2 ^ 24) propose)
      ((memory 7 r a b).withNoise proper).otherAnswer ≤ (r + 1) * (981 / 10000000) * (a / b / (1 / 1000)) ^ 4 :=
  (memory_count sum₇ r a b (2 ^ 24) (by decide) (by decide) hr pos small low (by omega) propose).sound

#print axioms seven
#print axioms sum₃
#print axioms sum₅
#eval [count 3 1, count 3 2, count 3 3, count 3 4, count 5 3]
