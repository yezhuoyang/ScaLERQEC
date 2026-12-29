import LogicalQ.CurveRate
/-!
# Errors that flip only the event

`CurveRate` writes both probabilities with the same `P₀`, the probability that no error flips a bit of `d` or the event.  The sum for `d` alone does not see an error that flips only the event, so its
numbers `Nₖ` belong to another `P₀`.  They are changed here: for `P₀·Σ Nₖ·xᵏ = P₀′·Σ N′ₖ·xᵏ` the kernel compares both sides for `x = −2^b` modulo `2^(b·m)`, and then the first `m` numbers are right.
-/
namespace LogicalQ
open Noise Noise.Spectrum Noise.Curves Finset
variable {n : ℕ}
namespace Noise.Spectrum

/-- `T'` are the first numbers for the places `kinds'`, if `T` are those for `kinds`. -/
def changes (b : ℕ) (kinds kinds' : List (ℕ × ℕ)) (T T' : List ℕ) : Bool :=
  let B := Nat.pow 2 b
  let P := (kinds.map fun k => Nat.pow (Nat.succ (Nat.mul k.1 B)) k.2).prod
  let P' := (kinds'.map fun k => Nat.pow (Nat.succ (Nat.mul k.1 B)) k.2).prod
  let S := signed B T
  let S' := signed B T'
  let N := Nat.pow B T'.length
  Nat.beq T.length T'.length && T'.all (Nat.blt · B) && Nat.blt (Nat.pow (Nat.succ (kinds'.map fun k => Nat.mul k.2 k.1).sum) (Nat.pred T'.length)) B &&
    Nat.beq (Nat.mod (Nat.add (Nat.mul P S.1) (Nat.mul P' S'.2)) N) (Nat.mod (Nat.add (Nat.mul P S.2) (Nat.mul P' S'.1)) N)

theorem counts_changed {D b : ℕ} {kinds kinds' : List (ℕ × ℕ)} {T T' : List ℕ} {W : Shares} (counted : tally kinds ((seen (cut D W)).map (kindOf (kinds.map (·.1)))) = true)
    (counted' : tally kinds' ((seen W).map (kindOf (kinds'.map (·.1)))) = true) (h : changes b kinds kinds' T T' = true)
    (all : ∀ k < T.length, counts (quiet D) (kindOf (kinds.map (·.1))) (seen (cut D W)) 0 k = T.getD k 0) :
    T.length = T'.length ∧ ∀ k < T'.length, counts (quiet D) (kindOf (kinds'.map (·.1))) (seen W) 0 k = T'.getD k 0 := by
  simp only [changes, Bool.and_eq_true, Nat.beq_eq, Nat.blt_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨long, small⟩, wide⟩, are⟩ := h
  refine ⟨long, ?_⟩
  set κ := kindOf (kinds.map (·.1)) with hκ
  set κ' := kindOf (kinds'.map (·.1)) with hκ'
  obtain ⟨z, series⟩ := likely_mod (E := quiet D) (κ := κ) (-(2 ^ b : ℕ) : ℤ) T'.length (W := seen (cut D W)) (fun c _ => rate_le_kindOf _ c) 0
  have sum : ∑ k ∈ range T'.length, (counts (quiet D) κ (seen (cut D W)) 0 k : ℤ) * (-(2 ^ b : ℕ) : ℤ) ^ k = poly T (-(2 ^ b : ℕ) : ℤ) := by
    rw [poly_eq, long]; exact sum_congr rfl fun k hk => by rw [all k (long ▸ mem_range.1 hk)]
  rw [sum, likely_seen, noErrors_eq counted, show (0 : ℕ) = 0 % 2 ^ D by simp, likely_cut, ← likely_seen] at series
  refine counts_of_mod (B := 2 ^ b) (y := noErrors kinds (-(2 ^ b : ℕ) : ℤ) * poly T (-(2 ^ b : ℕ) : ℤ)) (fun c _ => rate_le_kindOf _ c) (fun k hk => ?_) (fun k hk => ?_) ?_ ?_
  · have total : ((seen W).map κ').sum = (kinds'.map fun k => k.2 * k.1).sum := tally_sum counted'
    rw [total]
    calc _ ≤ (Nat.succ (kinds'.map fun k => k.2 * k.1).sum) ^ k := Nat.pow_le_pow_left (Nat.le_succ _) _
      _ ≤ (Nat.succ (kinds'.map fun k => k.2 * k.1).sum) ^ (T'.length - 1) := Nat.pow_le_pow_right (Nat.succ_pos _) (Nat.le_sub_one_of_lt hk)
      _ < _ := wide
  · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk]; exact small _ (List.getElem_mem hk)
  · rw [series, add_sub_cancel_left]
    exact ⟨(-1) ^ T'.length * z, by rw [neg_pow]; push_cast; ring⟩
  · have sum' : ∑ k ∈ range T'.length, (T'.getD k 0 : ℤ) * (-(2 ^ b : ℕ) : ℤ) ^ k = poly T' (-(2 ^ b : ℕ) : ℤ) := (poly_eq _ _).symm
    rw [sum', noErrors_eq counted', noErrors_signed, noErrors_signed, signed_eq, signed_eq]
    set P := (kinds.map fun k => (k.1 * 2 ^ b + 1) ^ k.2).prod
    set P' := (kinds'.map fun k => (k.1 * 2 ^ b + 1) ^ k.2).prod
    have e : P * (signed (2 ^ b) T).1 + P' * (signed (2 ^ b) T').2 ≡ P * (signed (2 ^ b) T).2 + P' * (signed (2 ^ b) T').1 [MOD (2 ^ b) ^ T'.length] := are
    refine (dvd_of_eq ?_).trans ((Int.natCast_modEq_iff.2 e).symm.dvd.trans (dvd_of_eq ?_))
    · push_cast; rfl
    · push_cast; ring
end Noise.Spectrum

section
variable {e : Experiment n} {f : Found} {c : Curved} {V : Values}

/-- **H-numbers**, if some errors flip only the event: `T'` are the numbers for `d` alone with the places of both, from `T` with its own places -/
theorem H_numbers_changed {m α β X b : ℕ} {kinds : List (ℕ × ℕ)} {T T' U A : List ℕ} (shared : f.shared e [(c.x, 1, 1, 1)] c.L m α β c.shares = true)
    (all : ∀ k < T.length, counts (quiet f.asked.bits.length) (kindOf (kinds.map (·.1))) (seen (cut f.asked.bits.length c.shares)) 0 k = T.getD k 0)
    (rest : ∀ k < U.length, counts (quiet (f.asked.bits.length + 1)) (kindOf (c.units.map (·.1))) (seen c.shares) 0 k = U.getD k 0)
    (counted : tally kinds ((seen (cut f.asked.bits.length c.shares)).map (kindOf (kinds.map (·.1)))) = true) (counted' : tally c.units ((seen c.shares).map (kindOf (c.units.map (·.1)))) = true)
    (change : changes b kinds c.units T T' = true) (small : smaller X c.units = true) (unit : X = c.L * c.P) (minus : splits T' U A = true) : (RateFact.numbers T' A).Holds e f c V := by
  obtain ⟨L₀, low⟩ := Found.shares_low shared
  subst unit
  obtain ⟨h1, h2, h3⟩ := splits_right minus
  have first := (counts_changed counted counted' change all).2
  set D := f.asked.bits.length
  set κ := kindOf (c.units.map (·.1))
  have sum := counts_split D κ (seen c.shares) 0
  have back (x : ℝ) : (c.L : ℝ) * x / c.L = x := mul_div_cancel_left₀ _ (Nat.cast_ne_zero.2 L₀.ne')
  refine ⟨_, _, first, fun k hk => ?_, h2, fun k => (sum k).symm ▸ Nat.le_add_left _ _, ?_, ?_⟩
  · have := sum k
    rw [first k hk, rest k (h1 ▸ hk), h3 k] at this
    exact (Nat.add_left_cancel this).symm
  · refine (congrArg (fun g => Curve g _ _ _ _) (funext fun x => ?_)).mp (event_series (quiet D) counted' small)
    rw [Curved.zeros_eq low, back]
  · refine (congrArg (fun g => Curve g _ _ _ _) (funext fun x => ?_)).mp (event_series (only D) counted' small)
    rw [Curved.ones_eq low, back]
end
end LogicalQ
