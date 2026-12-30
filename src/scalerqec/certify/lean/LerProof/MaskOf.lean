/-!
# Tables of sets

A set of edges or detectors is a number with one bit for each of them.  A table of such numbers is slow for the kernel, if many of them have the same last 64 bits, as
`2^64`, `2^65`, … do.  So a table has the places of the bits, each plus 1, as the digits of one number in base `b`, and `maskOf` makes the set of them: `maskOf 1024 3 71` is `2^70`.

* Measured: `#eval` says that the hash of the number `2^70` is 0 in Lean 4.29.1, and so is that of `2^71`: it is the last 64 bits.  One pass through a list takes, for 500, 1000 and 2000
  numbers `2^k` from `k = 64` on, 0.2, 0.9 and 4.9 s.  For the numbers `2^k + k`, whose last bits are different, it takes 0.03, 0.06 and 0.1 s.
* Inferred from this, and not read in the source of the kernel: it keeps what it has calculated in a table and finds it by the hash, so it compares with all entries that have the same one.
-/
namespace LerProof

/-- The places of the bits: the digits of `c` in base `b`, each minus 1, up to the first 0 and at most `n` -/
def placesOf (b : Nat) : (n c : Nat) → List Nat
  | 0, _ => []
  | n + 1, c => bif Nat.beq c 0 then [] else (c % b - 1) :: placesOf b n (c / b)
/-- The set with these places -/
def maskOf (b : Nat) : (n c : Nat) → Nat
  | 0, _ => 0
  | n + 1, c => bif Nat.beq c 0 then 0 else 1 <<< (c % b - 1) ||| maskOf b n (c / b)
/-- A table of sets, in rows -/
def masksOf (b n : Nat) (l : List (List Nat)) : List (List Nat) := l.map fun r => r.map (maskOf b n)
/-- A table of sets with a share for each -/
def sharesOf (b n : Nat) (l : List (List (Nat × Nat))) : List (List (Nat × Nat)) := l.map fun r => r.map fun a => (maskOf b n a.1, a.2)

/-- **What is in the set.** -/
theorem testBit_maskOf (b i : Nat) : ∀ n c, (maskOf b n c).testBit i = (placesOf b n c).contains i
  | 0, _ => by simp [maskOf, placesOf]
  | n + 1, c => by
    unfold maskOf placesOf
    cases Nat.beq c 0
    · simp only [cond_false, Nat.testBit_or, testBit_maskOf b i n, List.contains_cons, Nat.one_shiftLeft, Nat.testBit_two_pow]
      congr 1
      rw [Bool.eq_iff_iff, decide_eq_true_iff, beq_iff_eq]; exact ⟨Eq.symm, Eq.symm⟩
    · simp

/-- All places are less than `m`, so the set is less than `2^m`. -/
theorem maskOf_lt {b n c m : Nat} (h : ∀ i ∈ placesOf b n c, i < m) : maskOf b n c < 2 ^ m := by
  refine Nat.lt_pow_two_of_testBit _ fun i hi => ?_
  rw [testBit_maskOf, ← Bool.not_eq_true, List.contains_iff_mem]
  exact fun mem => absurd (h i mem) (Nat.not_lt_of_le hi)
end LerProof
