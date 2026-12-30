import LogicalQ.PieceCount
import LogicalQ.RoundErrors
/-!
# The places of all rounds in one list

In each round there are first the `n` errors before the checks, and then the `m` results, each of which may be flipped.  `flipped` is the number in the table of the circuit for
one place: its bits are the changes of the checks, round after round, and then the logical operators.  A smallest unseen set of places is one of errors and flipped results
(`split_smallest`), so there are at most as many of them as in `RoundSets.lean` (`count_places`).
-/
namespace LogicalQ.Layers
open Finset
variable {n m K R : ℕ}

/-- The place of an error, or of a flipped result, of round `t`. -/
def place (n m R : ℕ) : Fin R × (Fin n ⊕ Fin m) ≃ Fin (R * (n + m)) := (Equiv.prodCongr (Equiv.refl _) finSumFinEquiv).trans finProdFinEquiv

theorem place_error (t : Fin R) (q : Fin n) : (place n m R (t, .inl q)).val = q + (n + m) * t := rfl
theorem place_result (t : Fin R) (i : Fin m) : (place n m R (t, .inr i)).val = n + i + (n + m) * t := rfl

theorem sum_place {M : Type*} [AddCommMonoid M] (f : Fin (R * (n + m)) → M) :
    ∑ j, f j = ∑ t : Fin R, (∑ q : Fin n, f (place n m R (t, .inl q)) + ∑ i : Fin m, f (place n m R (t, .inr i))) := by
  rw [← (place n m R).sum_comp f, Fintype.sum_prod_type]
  exact sum_congr rfl fun t _ => Fintype.sum_sum_type _

/-- The errors and the flipped results at these places. -/
def split (z : Bits (R * (n + m))) : Errors n m R := (fun t q => z (place n m R (t, .inl q)), fun t i => z (place n m R (t, .inr i)))
/-- And back. -/
def glue (z : Errors n m R) : Bits (R * (n + m)) := fun j => match (place n m R).symm j with
  | (t, .inl q) => z.1 t q
  | (t, .inr i) => z.2 t i

theorem split_glue (z : Errors n m R) : split (glue z) = z := by
  refine Prod.ext (funext fun t => funext fun q => ?_) (funext fun t => funext fun i => ?_)
  · show (match (place n m R).symm (place n m R (t, .inl q)) with | (t, .inl q) => z.1 t q | (t, .inr i) => z.2 t i) = _
    rw [Equiv.symm_apply_apply]
  · show (match (place n m R).symm (place n m R (t, .inr i)) with | (t, .inl q) => z.1 t q | (t, .inr i) => z.2 t i) = _
    rw [Equiv.symm_apply_apply]

theorem split_inj : Function.Injective (split (n := n) (m := m) (R := R)) := fun a b h => by
  funext j
  obtain ⟨⟨t, k⟩, rfl⟩ := (place n m R).surjective j
  cases k with
  | inl q => exact congrFun (congrFun (congrArg Prod.fst h) t) q
  | inr i => exact congrFun (congrFun (congrArg Prod.snd h) t) i

theorem split_wt (z : Bits (R * (n + m))) : many (split z) = wt z := by
  classical
  simp only [many, wt, card_filter]
  rw [sum_place, sum_add_distrib]; rfl

/-- What a place flips.  The low `K` bits of `col q` are the logical operators, and the next ones the checks. -/
def flipped (n m K R : ℕ) (col : ℕ → ℕ) (j : ℕ) : ℕ :=
  let k := j % (n + m); let t := j / (n + m)
  if k < n then (col k >>> K) <<< (t * m) ||| (col k % 2 ^ K) <<< ((R + 1) * m) else 2 ^ (t * m + (k - n)) ||| 2 ^ ((t + 1) * m + (k - n))

section
variable {col : ℕ → ℕ}

theorem flipped_error (t : Fin R) (q : Fin n) : flipped n m K R col (place n m R (t, .inl q)) = (col q >>> K) <<< (t.val * m) ||| (col q % 2 ^ K) <<< ((R + 1) * m) := by
  have h : q.val < n + m := by omega
  rw [flipped, place_error, Nat.add_mul_mod_self_left, Nat.add_mul_div_left _ _ (by omega : 0 < n + m), Nat.mod_eq_of_lt h, Nat.div_eq_of_lt h, zero_add]
  exact if_pos q.isLt

theorem flipped_result (t : Fin R) (i : Fin m) : flipped n m K R col (place n m R (t, .inr i)) = 2 ^ (t.val * m + i) ||| 2 ^ ((t.val + 1) * m + i) := by
  have h : n + i.val < n + m := by omega
  rw [flipped, place_result, Nat.add_mul_mod_self_left, Nat.add_mul_div_left _ _ (by omega : 0 < n + m), Nat.mod_eq_of_lt h, Nat.div_eq_of_lt h, zero_add]
  rw [if_neg (by omega), Nat.add_sub_cancel_left]

theorem same_place {s t i j : ℕ} (hi : i < m) (hj : j < m) : s * m + i = t * m + j ↔ s = t ∧ i = j := by
  constructor
  · intro h
    have e : i = j := by
      have := congrArg (· % m) h
      simpa [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hi, Nat.mod_eq_of_lt hj] using this
    subst e
    exact ⟨Nat.eq_of_mul_eq_mul_right (by omega : 0 < m) (by omega), rfl⟩
  · rintro ⟨rfl, rfl⟩; rfl

theorem high {x k : ℕ} (h : x < 2 ^ (K + m)) (le : m ≤ k) : (x >>> K).testBit k = false := by
  rw [Nat.testBit_shiftRight]
  exact Nat.testBit_lt_two_pow (h.trans_le (Nat.pow_le_pow_right (by omega) (by omega)))

theorem error_check {t : Fin R} {q : Fin n} (low : col q < 2 ^ (K + m)) {s i : ℕ} (hs : s ≤ R) (hi : i < m) :
    (flipped n m K R col (place n m R (t, .inl q))).testBit (s * m + i) = (decide (s = t.val) && (col q).testBit (K + i)) := by
  have room : s * m + i < (R + 1) * m := by
    calc s * m + i < s * m + m := by omega
      _ = (s + 1) * m := by ring
      _ ≤ _ := Nat.mul_le_mul_right m (by omega)
  rw [flipped_error, Nat.testBit_or, Nat.testBit_shiftLeft, Nat.testBit_shiftLeft, decide_eq_false (by omega : ¬ s * m + i ≥ (R + 1) * m), Bool.false_and, Bool.or_false]
  rcases Nat.lt_trichotomy s t.val with h | h | h
  · have : s * m + m ≤ t.val * m := by
      calc s * m + m = (s + 1) * m := by ring
        _ ≤ _ := Nat.mul_le_mul_right m h
    rw [decide_eq_false (by omega), decide_eq_false (by omega), Bool.false_and, Bool.false_and]
  · subst h
    rw [Nat.add_sub_cancel_left, Nat.testBit_shiftRight, decide_eq_true (by omega : t.val * m + i ≥ t.val * m), decide_eq_true rfl]
  · have : t.val * m + m ≤ s * m := by
      calc t.val * m + m = (t.val + 1) * m := by ring
        _ ≤ _ := Nat.mul_le_mul_right m h
    rw [high low (by omega), decide_eq_false (by omega : ¬ s = t.val), Bool.and_false, Bool.false_and]

theorem error_logical {t : Fin R} {q : Fin n} (low : col q < 2 ^ (K + m)) {j : ℕ} (hj : j < K) :
    (flipped n m K R col (place n m R (t, .inl q))).testBit ((R + 1) * m + j) = (col q).testBit j := by
  have : t.val * m + m ≤ (R + 1) * m := by
    calc t.val * m + m = (t.val + 1) * m := by ring
      _ ≤ _ := Nat.mul_le_mul_right m (by omega)
  rw [flipped_error, Nat.testBit_or, Nat.testBit_shiftLeft, Nat.testBit_shiftLeft, high low (by omega), Bool.and_false, Bool.false_or, Nat.add_sub_cancel_left, Nat.testBit_mod_two_pow,
    decide_eq_true (by omega : (R + 1) * m + j ≥ (R + 1) * m), decide_eq_true hj, Bool.true_and, Bool.true_and]

theorem result_check {t : Fin R} {k : Fin m} {s i : ℕ} (hi : i < m) :
    (flipped n m K R col (place n m R (t, .inr k))).testBit (s * m + i) = (decide (i = k.val) && (decide (s = t.val) || decide (s = t.val + 1))) := by
  have one (u : ℕ) : decide (u * m + k.val = s * m + i) = (decide (i = k.val) && decide (s = u)) := by
    rw [Bool.eq_iff_iff, Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq, decide_eq_true_eq, same_place k.isLt hi]
    exact ⟨fun h => ⟨h.2.symm, h.1.symm⟩, fun h => ⟨h.2.symm, h.1.symm⟩⟩
  rw [flipped_result, Nat.testBit_or, Nat.testBit_two_pow, Nat.testBit_two_pow, one, one, Bool.and_or_distrib_left]

theorem result_logical {t : Fin R} {k : Fin m} {j : ℕ} : (flipped n m K R col (place n m R (t, .inr k))).testBit ((R + 1) * m + j) = false := by
  have : t.val * m + m + m ≤ (R + 1) * m := by
    calc t.val * m + m + m = (t.val + 1 + 1) * m := by ring
      _ ≤ _ := Nat.mul_le_mul_right m (by omega)
  have e : (t.val + 1) * m = t.val * m + m := by ring
  rw [flipped_result, Nat.testBit_or, Nat.testBit_two_pow, Nat.testBit_two_pow, decide_eq_false (by omega), decide_eq_false (by omega)]; rfl

/-! ## The checks of all rounds -/

/-- The changes of all checks, and the logical operators, for places that flip `v j`. -/
abbrev allChecks (N m R : ℕ) (v : ℕ → ℕ) : Bits N →+ Bits ((R + 1) * m) := act (lights 0 ((R + 1) * m) v)
abbrev allLogical (N m K R : ℕ) (v : ℕ → ℕ) : Bits N →+ Bits K := act (lights ((R + 1) * m) K v)

theorem at_sum {k : ℕ} (f : Fin R → Bits k) (s : ℕ) (i : Fin k) : at_ f s i = ∑ t : Fin R, f t i * if s = t.val then 1 else 0 := by
  rw [at_]
  split
  · rename_i h
    rw [sum_eq_single (⟨s, h⟩ : Fin R) (fun t _ ne => by rw [if_neg fun e => ne (Fin.ext e.symm), mul_zero]) fun no => absurd (mem_univ _) no, if_pos rfl, mul_one]
  · rename_i h
    exact (sum_eq_zero fun t _ => by rw [if_neg (by have := t.isLt; omega), mul_zero]).symm

theorem bit_and (s t : ℕ) (b : Bool) : (if (decide (s = t) && b) = true then 1 else 0 : ZMod 2) = (if s = t then 1 else 0) * if b = true then 1 else 0 := by
  by_cases h : s = t <;> cases b <;> simp [h]

theorem all_checks (low : ∀ q < n, col q < 2 ^ (K + m)) (z : Bits (R * (n + m))) {s : ℕ} (hs : s ≤ R) (i : Fin m) (h : s * m + i.val < (R + 1) * m) :
    allChecks (R * (n + m)) m R (flipped n m K R col) z ⟨s * m + i, h⟩ = changed (act (lights K m col)) (split z) s i := by
  have e : allChecks (R * (n + m)) m R (flipped n m K R col) z ⟨s * m + i, h⟩ =
      ∑ j : Fin (R * (n + m)), z j * if (flipped n m K R col j).testBit (0 + (s * m + i)) then 1 else 0 := rfl
  have errors : ∑ t : Fin R, ∑ q : Fin n, z (place n m R (t, .inl q)) * (if (flipped n m K R col (place n m R (t, .inl q))).testBit (0 + (s * m + i)) then 1 else 0) =
      act (lights K m col) (at_ (split z).1 s) i := by
    show _ = ∑ q, at_ (split z).1 s q * lights K m col q i
    rw [sum_comm]
    refine sum_congr rfl fun q _ => ?_
    rw [at_sum, sum_mul]
    refine sum_congr rfl fun t _ => ?_
    rw [zero_add, error_check (low q q.isLt) hs i.isLt, bit_and, mul_assoc]; rfl
  have results (u : ℕ) : ∑ t : Fin R, ∑ k : Fin m, z (place n m R (t, .inr k)) * (if i.val = k.val ∧ u = t.val then 1 else 0) = at_ (split z).2 u i := by
    rw [at_sum]
    refine sum_congr rfl fun t _ => ?_
    rw [sum_eq_single i (fun k _ ne => by rw [if_neg fun h => ne (Fin.ext h.1.symm), mul_zero]) fun no => absurd (mem_univ _) no]
    simp [split]
  rw [e, sum_place, sum_add_distrib, errors]
  cases s with
  | zero =>
    rw [changed, Pi.add_apply, ← results 0]
    congr 1
    refine sum_congr rfl fun t _ => sum_congr rfl fun k _ => ?_
    rw [zero_add, result_check i.isLt]
    simp
  | succ s =>
    rw [changed, Pi.add_apply, Pi.add_apply, ← results (s + 1), ← results s, add_assoc, ← sum_add_distrib]
    congr 1
    refine sum_congr rfl fun t _ => ?_
    rw [← sum_add_distrib]
    refine sum_congr rfl fun k _ => ?_
    rw [zero_add, result_check i.isLt, ← mul_add]
    congr 1
    by_cases a : i.val = k.val <;> by_cases b : s + 1 = t.val <;> by_cases c : s = t.val <;> simp [a, b, c] <;> omega

theorem all_logical (low : ∀ q < n, col q < 2 ^ (K + m)) (z : Bits (R * (n + m))) : allLogical (R * (n + m)) m K R (flipped n m K R col) z = act (changes K col) (∑ t, (split z).1 t) := by
  funext j
  show ∑ p : Fin (R * (n + m)), z p * (if (flipped n m K R col p).testBit ((R + 1) * m + j) then 1 else 0) = ∑ q, (∑ t, (split z).1 t) q * changes K col q j
  rw [sum_place, sum_add_distrib, sum_eq_zero (f := fun t : Fin R => ∑ k : Fin m, _) fun t _ => sum_eq_zero fun k _ => by rw [result_logical]; simp, add_zero, sum_comm]
  refine sum_congr rfl fun q _ => ?_
  rw [Finset.sum_apply, sum_mul]
  exact sum_congr rfl fun t _ => by rw [error_logical (low q q.isLt) j.isLt]; rfl

theorem unseen_split (low : ∀ q < n, col q < 2 ^ (K + m)) (z : Bits (R * (n + m))) :
    Unseen (allChecks (R * (n + m)) m R (flipped n m K R col)) (allLogical (R * (n + m)) m K R (flipped n m K R col)) z ↔
      UnseenAll (act (lights K m col)) (act (changes K col)) (split z) := by
  constructor
  · rintro ⟨h1, h2⟩
    refine ⟨fun s hs => funext fun i => ?_, by rwa [all_logical low] at h2⟩
    have room : s * m + i.val < (R + 1) * m := by
      calc s * m + i.val < s * m + m := by omega
        _ = (s + 1) * m := by ring
        _ ≤ _ := Nat.mul_le_mul_right m (by omega)
    rw [← all_checks low z hs i room, h1]; rfl
  · rintro ⟨h1, h2⟩
    refine ⟨funext fun j => ?_, by rwa [all_logical low]⟩
    have pos : 0 < m := Nat.pos_of_ne_zero fun h => by have := j.isLt; simp [h] at this
    have e : j = ⟨j.val / m * m + (⟨j.val % m, Nat.mod_lt _ pos⟩ : Fin m).val, by rw [Nat.div_add_mod']; exact j.isLt⟩ := Fin.ext (Nat.div_add_mod' _ _).symm
    have le : j.val / m ≤ R := Nat.lt_succ_iff.1 (Nat.div_lt_of_lt_mul (lt_of_lt_of_eq j.isLt (mul_comm _ _)))
    rw [e, all_checks low z le, h1 _ le]; rfl

/-- **A smallest unseen set of places is one of errors and flipped results.** -/
theorem split_smallest (low : ∀ q < n, col q < 2 ^ (K + m)) {z : Bits (R * (n + m))}
    (h : Smallest₁ (allChecks (R * (n + m)) m R (flipped n m K R col)) (allLogical (R * (n + m)) m K R (flipped n m K R col)) z) :
    SmallestAll (act (lights K m col)) (act (changes K col)) (split z) := by
  refine ⟨(unseen_split low z).1 h.toUnseen, fun z' h1 h2 h3 => ?_⟩
  rw [← split_glue z'] at h3 ⊢
  rw [h.least (glue z') (fun j => ?_) ((unseen_split low _).2 h3)]
  obtain ⟨⟨t, k⟩, rfl⟩ := (place n m R).surjective j
  have e := split_glue z'
  cases k with
  | inl q =>
    have := h1 t q
    rw [← e] at this; exact this
  | inr i =>
    have := h2 t i
    rw [← e] at this; exact this

/-- How many errors on qubits, and how many flipped results. -/
def errorsIn (z : Bits (R * (n + m))) : ℕ := ∑ t, wt ((split z).1 t)
def resultsIn (z : Bits (R * (n + m))) : ℕ := ∑ t, wt ((split z).2 t)
theorem wt_in (z : Bits (R * (n + m))) : wt z = errorsIn z + resultsIn z := (split_wt z).symm

/-- From the first round with an error to the last one: the number of steps. -/
def stepsIn (z : Bits (R * (n + m))) : ℕ := span (split z).1

theorem results_in (low : ∀ q < n, col q < 2 ^ (K + m)) {μ : ℕ} (hμ : ∀ y : Bits n, act (lights K m col) y = 0 ∨ μ ≤ wt (act (lights K m col) y)) {z : Bits (R * (n + m))}
    (h : Smallest₁ (allChecks (R * (n + m)) m R (flipped n m K R col)) (allLogical (R * (n + m)) m K R (flipped n m K R col)) z) :
    μ * stepsIn z ≤ resultsIn z ∧ (stepsIn z = 0 → resultsIn z = 0) := (split_smallest low h).results hμ

open Classical in
/-- **A smallest unseen set is known by its errors on qubits.** -/
theorem count_places (low : ∀ q < n, col q < 2 ^ (K + m)) {N s : ℕ} :
    (univ.filter fun z : Bits (R * (n + m)) => Smallest₁ (allChecks (R * (n + m)) m R (flipped n m K R col)) (allLogical (R * (n + m)) m K R (flipped n m K R col)) z ∧
        errorsIn z = N ∧ stepsIn z = s).card ≤
      (univ.filter fun x : Fin R → Bits n => Smallest (act (lights K m col)) (act (changes K col)) x ∧ ∑ t, wt (x t) = N ∧ span x = s).card := by
  refine card_le_card_of_injOn (fun z => (split z).1) (fun z hz => ?_) fun a ha b hb e => split_inj ?_
  · obtain ⟨-, h1, h2, h3⟩ := mem_filter.1 hz
    exact mem_filter.2 ⟨mem_univ _, (split_smallest low h1).smallest.1, h2, h3⟩
  · have e : (split a).1 = (split b).1 := e
    rw [(split_smallest low (mem_filter.1 ha).2.1).smallest.2.1, (split_smallest low (mem_filter.1 hb).2.1).smallest.2.1, e]
end
end LogicalQ.Layers
