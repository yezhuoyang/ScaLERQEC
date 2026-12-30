import LerProof.EveryUnion
/-!
# What can spoil a curve, from its levels alone

What an arc may lose depends only on the levels of its two ends, on the levels of the errors and on the additional step.  These are the `Word` of a curve.  `Word.harm` is the sum over
all arcs in these terms, and `spoiled_word` says that it is large enough.

Two arcs from `a` to `b` and from `a'` to `b'` lie one behind the other (`b ≤ a'`), or cross each other (`a < a' < b < b'`), or one is inside the other (`a ≤ a'`, `b' ≤ b`).  What they
may lose together is then a sum with one term for each of the four ends.  So the sum over all pairs is a sum of products over the level `a'` (`Word.both`).
-/
namespace LerProof
open DecoderProof
open Memory (add_le raise raise_nonneg raise_sum)

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

/-! ## Sums over a part of the levels -/

theorem lsum_from {n : Nat} (f : Nat → Int) {a : Nat} (h : a ≤ n) : lsum n (fun l => if a ≤ l then f l else 0) = lsum n f - lsum a f := by
  induction n with
  | zero => obtain rfl : a = 0 := by omega
            rfl
  | succ n ih =>
    by_cases e : a = n + 1
    · subst e
      rw [lsum_congr (g := fun _ => 0) fun l hl => if_neg (by omega), lsum_zero]; omega
    · rw [lsum, ih (by omega), if_pos (by omega), lsum]; omega

theorem lsum_inside {n : Nat} (f : Nat → Int) {a b : Nat} (ab : a ≤ b) (hb : b ≤ n) : lsum n (fun l => if inside l (a, b) then f l else 0) = lsum b f - lsum a f := by
  induction n with
  | zero => obtain rfl : b = 0 := by omega
            obtain rfl : a = 0 := by omega
            rfl
  | succ n ih =>
    by_cases e : b = n + 1
    · subst e
      rw [← lsum_from f ab]
      exact lsum_congr fun l hl => by simp only [inside, decide_eq_true_eq]; congr 1; simp only [eq_iff_iff]; omega
    · rw [lsum, ih (by omega), if_neg (by simp only [inside, decide_eq_true_eq]; omega), Int.add_zero]

/-! ## Words -/

/-- **The word of a curve**: the levels of its errors, and level and weight of the additional step (`0` and `0` if there is none). -/
structure Word where
  err : Nat → Bool
  hop : Nat
  toll : Nat

namespace Word
variable (w : Word) (d : Nat) (y : Nat → Nat)

/-- What the levels below `b` weigh, positive with an error and negative without. -/
def rise (b : Nat) : Int := lsum b fun l => if w.err l then (y l : Int) else -(y l : Int)
/-- What the levels below `b` weigh. -/
def total (b : Nat) : Int := lsum b fun l => (y l : Int)
/-- What the levels of the errors weigh. -/
def heavy : Int := lsum d fun l => if w.err l then (y l : Int) else 0
/-- What the curve weighs less than the errors. -/
def slack : Int := w.rise y d - w.toll
/-- The curve has one place on each level, and two on the level of the additional step. -/
def twice (v : Nat) : Nat := if v = w.hop ∧ v ≠ 0 then 2 else 1

/-- The levels between the sides. -/
def levels : List Nat := List.range' 1 (d - 1)

/-- An arc between two errors. -/
def Tied (a b : Nat) : Prop := a < b ∧ (a = 0 ∨ w.err (a - 1) = true) ∧ (b = d ∨ w.err b = true) ∧ (b = d → ∃ l < d, a ≤ l ∧ w.err l = true)

/-- What an arc may lose. -/
noncomputable def limit (c : Int) (a b : Nat) : Int := open Classical in
  if w.Tied d a b then max (w.rise y b - w.rise y a - w.slack d y) (if ∃ l < d, a ≤ l ∧ l < b ∧ w.err l = true then w.rise y a - w.rise y b + (if a ≤ w.hop ∧ w.hop ≤ b then (w.toll : Int) else 0)
    else total y b - total y a - c) else w.rise y b - w.rise y a - w.slack d y

variable (h : Nat × Nat → Rat)

/-- One arc, for each pair of places on these two levels. -/
def often (e : Nat × Nat) : Rat := ((w.twice e.1 * w.twice e.2 : Nat) : Rat) * h e

def toNears : List (Nat × Nat) := (levels d).map (0, ·)
def toFars : List (Nat × Nat) := (levels d).map (·, d)
def toMids : List (Nat × Nat) := (levels d).flatMap fun a => ((levels d).filter fun b => decide (a ≤ b)).map (a, ·)
/-- **The levels of all arcs**: from the near side, to the far side, and between two places. -/
def ends : List (Nat × Nat) := toNears d ++ (toFars d ++ toMids d)

section
variable (σ τ : Rat)
/-- The factor of an arc that ends not after level `v`. -/
def before (v : Nat) (e : Nat × Nat) : Rat := if e.2 ≤ v then raise σ τ (w.rise y e.2 - w.rise y e.1) else 0
/-- The factor of an arc that begins on level `v`. -/
def after (v : Nat) (e : Nat × Nat) : Rat := if e.1 = v then raise σ τ (w.rise y e.2 - w.rise y e.1) else 0
/-- The factor of an arc over the level `v`, with another one that begins there and ends after it. -/
def over (v : Nat) (e : Nat × Nat) : Rat := if e.1 < v ∧ v < e.2 ∧ e.2 < d then raise σ τ (-(w.rise y e.1 + w.rise y e.2)) else 0
def across (v : Nat) (e : Nat × Nat) : Rat := if e.1 = v then raise σ τ (w.rise y e.1 + w.rise y e.2) else 0
/-- The factor of an arc over the level `v`, with another one inside of it that begins there. -/
def around (v : Nat) (e : Nat × Nat) : Rat := if e.1 ≤ v ∧ v ≤ e.2 then raise σ τ (w.rise y e.2 - w.rise y e.1) else 0
def within (v : Nat) (e : Nat × Nat) : Rat := if e.1 = v ∧ e.2 < d then raise σ τ (-(w.rise y e.2 - w.rise y e.1)) else 0

/-- The sum over all arcs, each with a factor. -/
def all (f : Nat × Nat → Rat) : Rat := rsum (ends d) fun e => f e * w.often h e

/-- **Two arcs**: one behind the other, or both crossing, or one inside the other. -/
def both : Rat := rsum (levels d) fun v => w.all d h (w.before y σ τ v) * w.all d h (w.after y σ τ v) +
  (w.all d h (w.over d y σ τ v) * w.all d h (w.across y σ τ v) + w.all d h (w.around y σ τ v) * w.all d h (w.within d y σ τ v))

variable (κ : Rat) (t : Nat × Nat → Rat)
/-- **All arcs that can spoil a curve with this word**: one, two, or more. -/
def harm : Rat := rsum (ends d) (w.often t) + (raise σ τ (-w.slack d y) * (2 * w.both d y h σ τ) +
  raise σ τ (w.heavy d y - w.slack d y) * (rsum (toNears d ++ toMids d) (w.often h) * rsum (toMids d ++ toFars d) (w.often h) * (rsum (toMids d) (w.often h) * κ)))
end

theorem mem_levels {v : Nat} : v ∈ levels d ↔ 1 ≤ v ∧ v < d := by rw [levels, List.mem_range'_1]; omega
variable {d}
theorem mem_nears {e : Nat × Nat} (h : e ∈ toNears d) : e.1 = 0 ∧ 1 ≤ e.2 ∧ e.2 < d := by
  obtain ⟨b, hb, rfl⟩ := List.mem_map.1 h; exact ⟨rfl, (mem_levels d).1 hb⟩
theorem mem_fars {e : Nat × Nat} (h : e ∈ toFars d) : 1 ≤ e.1 ∧ e.1 < d ∧ e.2 = d := by
  obtain ⟨b, hb, rfl⟩ := List.mem_map.1 h; have := (mem_levels d).1 hb; exact ⟨this.1, this.2, rfl⟩
theorem mem_mids {e : Nat × Nat} (h : e ∈ toMids d) : 1 ≤ e.1 ∧ e.1 ≤ e.2 ∧ e.2 < d := by
  obtain ⟨a, ha, h⟩ := List.mem_flatMap.1 h
  obtain ⟨b, hb, rfl⟩ := List.mem_map.1 h
  obtain ⟨hb, le⟩ := List.mem_filter.1 hb
  exact ⟨((mem_levels d).1 ha).1, of_decide_eq_true le, ((mem_levels d).1 hb).2⟩

variable {w y h} {σ τ : Rat}

theorem often_nonneg (h₀ : ∀ e, 0 ≤ h e) (e : Nat × Nat) : 0 ≤ w.often h e := Rat.mul_nonneg Rat.natCast_nonneg (h₀ e)

/-- The factor for two arcs is among the products. -/
theorem worth_two (σ₀ : 0 ≤ σ) (τ₀ : 0 ≤ τ) (inv : σ * τ = 1) {e e' : Nat × Nat} (he : e.1 ≤ e.2 ∧ e.2 < d) (he' : 1 ≤ e'.1 ∧ e'.1 < d ∧ e'.1 ≤ e'.2 ∧ e'.2 ≤ d) (f : Nat → Int)
    (hf : ∀ b, w.rise y b = lsum b f) :
    let D := fun e e' => rsum (levels d) fun v => w.before y σ τ v e * w.after y σ τ v e' + (w.over d y σ τ v e * w.across y σ τ v e' + w.around y σ τ v e * w.within d y σ τ v e')
    raise σ τ (lsum d fun l => if inside l e ^^ inside l e' then f l else 0) ≤ D e e' + D e' e := by
  intro D
  obtain ⟨a, b⟩ := e
  obtain ⟨a', b'⟩ := e'
  simp only at he he'
  have r₀ (m : Int) : 0 ≤ raise σ τ m := raise_nonneg σ₀ τ₀ m
  have n₁ v e : 0 ≤ w.before y σ τ v e := by unfold before; split; exact r₀ _; exact Rat.le_refl
  have n₂ v e : 0 ≤ w.after y σ τ v e := by unfold after; split; exact r₀ _; exact Rat.le_refl
  have n₃ v e : 0 ≤ w.over d y σ τ v e := by unfold over; split; exact r₀ _; exact Rat.le_refl
  have n₄ v e : 0 ≤ w.across y σ τ v e := by unfold across; split; exact r₀ _; exact Rat.le_refl
  have n₅ v e : 0 ≤ w.around y σ τ v e := by unfold around; split; exact r₀ _; exact Rat.le_refl
  have n₆ v e : 0 ≤ w.within d y σ τ v e := by unfold within; split; exact r₀ _; exact Rat.le_refl
  have t₀ (e e' : Nat × Nat) (v : Nat) : 0 ≤ w.before y σ τ v e * w.after y σ τ v e' + (w.over d y σ τ v e * w.across y σ τ v e' + w.around y σ τ v e * w.within d y σ τ v e') :=
    Rat.add_nonneg (Rat.mul_nonneg (n₁ ..) (n₂ ..)) (Rat.add_nonneg (Rat.mul_nonneg (n₃ ..) (n₄ ..)) (Rat.mul_nonneg (n₅ ..) (n₆ ..)))
  have D₀ (e e' : Nat × Nat) : 0 ≤ D e e' := rsum_nonneg fun v _ => t₀ e e' v
  have one (e e' : Nat × Nat) {v : Nat} (hv : 1 ≤ v ∧ v < d) {x : Rat} (le : x ≤ w.before y σ τ v e * w.after y σ τ v e' + (w.over d y σ τ v e * w.across y σ τ v e' + w.around y σ τ v e * w.within d y σ τ v e')) :
      x ≤ D e e' := by
    refine Rat.le_trans le ?_
    obtain ⟨l, m, is⟩ := List.append_of_mem ((mem_levels d).2 hv)
    simp only [D]
    rw [is, rsum_append, rsum_cons]
    have := rsum_nonneg (l := l) fun v _ => t₀ e e' v
    have := rsum_nonneg (l := m) fun v _ => t₀ e e' v
    grind
  -- the levels that only one of the two has
  have parts {p₁ p₂ p₃ p₄ : Nat} (h₁ : p₁ ≤ p₂) (h₃ : p₃ ≤ p₄) (h₂ : p₂ ≤ p₃) (h₄ : p₄ ≤ d) (same : ∀ l, (inside l (a, b) ^^ inside l (a', b')) = (inside l (p₁, p₂) || inside l (p₃, p₄))) :
      (lsum d fun l => if inside l (a, b) ^^ inside l (a', b') then f l else 0) = (w.rise y p₂ - w.rise y p₁) + (w.rise y p₄ - w.rise y p₃) := by
    rw [hf, hf, hf, hf, ← lsum_inside (n := d) f h₁ (by omega), ← lsum_inside f h₃ h₄, ← lsum_add]
    refine lsum_congr fun l _ => ?_
    rw [same]
    by_cases i : inside l (p₁, p₂) = true
    · have : inside l (p₃, p₄) = false := by simp only [inside, decide_eq_true_eq, decide_eq_false_iff_not] at i ⊢; omega
      rw [i, this]; simp
    · rw [Bool.not_eq_true] at i; rw [i]; simp
  have add {x a b : Rat} (h : x ≤ a) (b₀ : 0 ≤ b) : x ≤ a + b := by grind
  have add' {x a b : Rat} (h : x ≤ b) (a₀ : 0 ≤ a) : x ≤ a + b := by grind
  have two (m n : Int) : raise σ τ (m + n) = raise σ τ m * raise σ τ n := raise_sum inv m n
  by_cases h₁ : b ≤ a'
  · -- one behind the other
    rw [parts he.1 he'.2.2.1 h₁ he'.2.2.2 fun l => by simp only [inside]; by_cases i : a ≤ l ∧ l < b <;> by_cases j : a' ≤ l ∧ l < b' <;> simp only [i, j] <;> simp <;> omega]
    refine add (one _ _ (v := a') (by omega) (add (le_of_same ?_) (Rat.add_nonneg (Rat.mul_nonneg (n₃ ..) (n₄ ..)) (Rat.mul_nonneg (n₅ ..) (n₆ ..))))) (D₀ ..)
    rw [before, after, if_pos h₁, if_pos rfl, two]
  by_cases h₂ : b' ≤ a
  · rw [parts he'.2.2.1 he.1 h₂ (by omega) fun l => by simp only [inside]; by_cases i : a ≤ l ∧ l < b <;> by_cases j : a' ≤ l ∧ l < b' <;> simp only [i, j] <;> simp <;> omega]
    refine add' (one _ _ (v := a) (by omega) (add (le_of_same ?_) (Rat.add_nonneg (Rat.mul_nonneg (n₃ ..) (n₄ ..)) (Rat.mul_nonneg (n₅ ..) (n₆ ..))))) (D₀ ..)
    rw [before, after, if_pos h₂, if_pos rfl, two]
  by_cases h₃ : a < a' ∧ b < b'
  · -- crossing
    rw [parts (p₁ := a) (p₂ := a') (p₃ := b) (p₄ := b') (by omega) (by omega) (by omega) he'.2.2.2 fun l => by
      simp only [inside]; by_cases i : a ≤ l ∧ l < b <;> by_cases j : a' ≤ l ∧ l < b' <;> simp only [i, j] <;> simp <;> omega]
    refine add (one _ _ (v := a') (by omega) (add' (add (le_of_same ?_) (Rat.mul_nonneg (n₅ ..) (n₆ ..))) (Rat.mul_nonneg (n₁ ..) (n₂ ..)))) (D₀ ..)
    rw [over, across, if_pos ⟨h₃.1, by omega, by omega⟩, if_pos rfl, ← two]
    simp only; congr 1; omega
  by_cases h₄ : a' < a ∧ b' < b
  · rw [parts (p₁ := a') (p₂ := a) (p₃ := b') (p₄ := b) (by omega) (by omega) (by omega) (by omega) fun l => by
      simp only [inside]; by_cases i : a ≤ l ∧ l < b <;> by_cases j : a' ≤ l ∧ l < b' <;> simp only [i, j] <;> simp <;> omega]
    refine add' (one _ _ (v := a) (by omega) (add' (add (le_of_same ?_) (Rat.mul_nonneg (n₅ ..) (n₆ ..))) (Rat.mul_nonneg (n₁ ..) (n₂ ..)))) (D₀ ..)
    rw [over, across, if_pos ⟨h₄.1, by omega, by omega⟩, if_pos rfl, ← two]
    simp only; congr 1; omega
  by_cases h₅ : a ≤ a' ∧ b' ≤ b
  · -- one inside the other
    rw [parts (p₁ := a) (p₂ := a') (p₃ := b') (p₄ := b) (by omega) (by omega) (by omega) (by omega) fun l => by
      simp only [inside]; by_cases i : a ≤ l ∧ l < b <;> by_cases j : a' ≤ l ∧ l < b' <;> simp only [i, j] <;> simp <;> omega]
    refine add (one _ _ (v := a') (by omega) (add' (add' (le_of_same ?_) (Rat.mul_nonneg (n₃ ..) (n₄ ..))) (Rat.mul_nonneg (n₁ ..) (n₂ ..)))) (D₀ ..)
    rw [around, within, if_pos ⟨h₅.1, by omega⟩, if_pos ⟨rfl, by omega⟩, ← two]
    simp only; congr 1; omega
  · rw [parts (p₁ := a') (p₂ := a) (p₃ := b) (p₄ := b') (by omega) (by omega) (by omega) (by omega) fun l => by
      simp only [inside]; by_cases i : a ≤ l ∧ l < b <;> by_cases j : a' ≤ l ∧ l < b' <;> simp only [i, j] <;> simp <;> omega]
    refine add' (one _ _ (v := a) (by omega) (add' (add' (le_of_same ?_) (Rat.mul_nonneg (n₃ ..) (n₄ ..))) (Rat.mul_nonneg (n₁ ..) (n₂ ..)))) (D₀ ..)
    rw [around, within, if_pos ⟨by omega, by omega⟩, if_pos ⟨rfl, by omega⟩, ← two]
    simp only; congr 1; omega

theorem all_mul (f g : Nat × Nat → Rat) : w.all d h f * w.all d h g = rsum (ends d) fun e => rsum (ends d) fun e' => f e * g e' * (w.often h e * w.often h e') := by
  unfold all
  rw [Rat.mul_comm, ← rsum_mul]
  refine rsum_congr fun e _ => ?_
  rw [Rat.mul_comm, ← rsum_mul]
  exact rsum_congr fun e' _ => by grind

/-- **All pairs of arcs** are at most twice the sum of the products. -/
theorem pairs_le (h₀ : ∀ e, 0 ≤ h e) (σ₀ : 0 ≤ σ) (τ₀ : 0 ≤ τ) (inv : σ * τ = 1) (f : Nat → Int) (hf : ∀ b, w.rise y b = lsum b f) :
    rsum (toNears d ++ toMids d) (fun e => rsum (toMids d ++ toFars d) fun e' => raise σ τ (lsum d fun l => if inside l e ^^ inside l e' then f l else 0) * (w.often h e * w.often h e')) ≤ 2 * w.both d y h σ τ := by
  obtain ⟨D, hD⟩ : ∃ D : Nat × Nat → Nat × Nat → Rat, ∀ e e', D e e' = rsum (levels d) fun v => w.before y σ τ v e * w.after y σ τ v e' + (w.over d y σ τ v e * w.across y σ τ v e' + w.around y σ τ v e * w.within d y σ τ v e') :=
    ⟨_, fun _ _ => rfl⟩
  have r₀ (m : Int) : 0 ≤ raise σ τ m := raise_nonneg σ₀ τ₀ m
  have D₀ (e e' : Nat × Nat) : 0 ≤ D e e' := by
    rw [hD]
    refine rsum_nonneg fun v _ => Rat.add_nonneg (Rat.mul_nonneg ?_ ?_) (Rat.add_nonneg (Rat.mul_nonneg ?_ ?_) (Rat.mul_nonneg ?_ ?_))
    · unfold before; split; exact r₀ _; exact Rat.le_refl
    · unfold after; split; exact r₀ _; exact Rat.le_refl
    · unfold over; split; exact r₀ _; exact Rat.le_refl
    · unfold across; split; exact r₀ _; exact Rat.le_refl
    · unfold around; split; exact r₀ _; exact Rat.le_refl
    · unfold within; split; exact r₀ _; exact Rat.le_refl
  have o₀ (e e' : Nat × Nat) : 0 ≤ w.often h e * w.often h e' := Rat.mul_nonneg (often_nonneg h₀ _) (often_nonneg h₀ _)
  -- `both` as a sum over pairs
  have whole : w.both d y h σ τ = rsum (ends d) fun e => rsum (ends d) fun e' => D e e' * (w.often h e * w.often h e') := by
    unfold both
    simp only [all_mul]
    rw [rsum_congr (g := fun v => rsum (ends d) fun e => rsum (ends d) fun e' => (w.before y σ τ v e * w.after y σ τ v e' + (w.over d y σ τ v e * w.across y σ τ v e' + w.around y σ τ v e * w.within d y σ τ v e')) *
      (w.often h e * w.often h e')) fun v _ => ?_, rsum_comm]
    · refine rsum_congr fun e _ => ?_
      rw [rsum_comm]
      refine rsum_congr fun e' _ => ?_
      rw [hD, Rat.mul_comm (rsum _ _), ← rsum_mul]
      exact rsum_congr fun v _ => Rat.mul_comm _ _
    · rw [← rsum_add, ← rsum_add]
      refine rsum_congr fun e _ => ?_
      rw [← rsum_add, ← rsum_add]
      exact rsum_congr fun e' _ => by grind
  have part (f : Nat × Nat → Nat × Nat → Rat) (f₀ : ∀ e e', 0 ≤ f e e') : rsum (toNears d ++ toMids d) (fun e => rsum (toMids d ++ toFars d) (f e)) ≤ rsum (ends d) fun e => rsum (ends d) (f e) := by
    have inner (e : Nat × Nat) : rsum (toMids d ++ toFars d) (f e) ≤ rsum (ends d) (f e) := by
      rw [ends, rsum_append, rsum_append, rsum_append]
      have := rsum_nonneg (l := toNears d) fun e' _ => f₀ e e'
      grind
    refine Rat.le_trans (rsum_le fun e _ => inner e) ?_
    rw [ends, rsum_append, rsum_append, rsum_append]
    have := rsum_nonneg (l := toFars d) (f := fun e => rsum (toNears d ++ (toFars d ++ toMids d)) (f e)) fun e _ => rsum_nonneg fun e' _ => f₀ e e'
    grind
  refine Rat.le_trans (rsum_le fun e he => rsum_le (g := fun e' => D e e' * (w.often h e * w.often h e') + D e' e * (w.often h e' * w.often h e)) fun e' he' => ?_) ?_
  · have a : e.1 ≤ e.2 ∧ e.2 < d := by
      rcases List.mem_append.1 he with m | m
      · have := mem_nears m; omega
      · have := mem_mids m; omega
    have b : 1 ≤ e'.1 ∧ e'.1 < d ∧ e'.1 ≤ e'.2 ∧ e'.2 ≤ d := by
      rcases List.mem_append.1 he' with m | m
      · have := mem_mids m; omega
      · have := mem_fars m; omega
    have := worth_two (w := w) (d := d) (y := y) σ₀ τ₀ inv a b f hf
    simp only [← hD] at this
    have := Rat.mul_le_mul_of_nonneg_right this (o₀ e e')
    grind
  · rw [rsum_congr fun e _ => rsum_add _ _ _, rsum_add]
    have one := part (fun e e' => D e e' * (w.often h e * w.often h e')) fun e e' => Rat.mul_nonneg (D₀ _ _) (o₀ _ _)
    have two := part (fun e e' => D e' e * (w.often h e' * w.often h e)) fun e e' => Rat.mul_nonneg (D₀ _ _) (o₀ _ _)
    rw [rsum_comm (ends d) (ends d) fun e e' => D e' e * (w.often h e' * w.often h e), ← whole] at two
    rw [← whole] at one
    grind
end Word

/-! ## The arcs of a curve -/

/-- Pairs of a rising list. -/
theorem pairs_all {l : List Nat} (rise : l.Pairwise (· ≤ ·)) {g : Nat × Nat → Rat} (g₀ : ∀ e, 0 ≤ g e) :
    rsum (pairsOf l) g ≤ rsum l fun a => rsum l fun b => if a ≤ b then g (a, b) else 0 := by
  have pos (a b : Nat) : 0 ≤ if a ≤ b then g (a, b) else 0 := by split; exact g₀ _; exact Rat.le_refl
  induction rise with
  | nil => exact Rat.le_refl
  | cons h _ ih =>
    rename_i a l _
    rw [pairsOf, rsum_append, rsum_map]
    refine Rat.le_trans ?_ (le_of_same (rsum_cons _ _ _).symm)
    refine add_le (le_of_same (rsum_congr fun b hb => ?_)) (Rat.le_trans ih (rsum_le fun a' _ => ?_))
    · rw [if_pos]
      rcases List.mem_cons.1 hb with e | m
      · omega
      · exact h b m
    · rw [rsum_cons]; have := pos a' a; grind

namespace Curve
open Word
variable {N : Net} {α : Type} {S : Ways N α} {lev : Nat → Nat} {d : Nat}

/-- The word of a curve. -/
def word (K : Curve N lev d) : Word := ⟨K.err, K.extra.elim 0 (·.1), K.toll⟩

variable {K : Curve N lev d} {G : Sides S} {ρ : Nat} {y : Nat → Nat} {c : Int}

theorem heights_sum (f : Nat → Rat) : rsum K.heights f = rsum (levels d) fun v => (K.word.twice v : Rat) * f v := by
  rw [heights, rsum_flatMap]
  refine rsum_congr fun v hv => ?_
  have v₁ := ((mem_levels d).1 hv).1
  have is : K.twice v = decide (v = K.word.hop ∧ v ≠ 0) := by
    unfold twice word
    cases K.extra with
    | none => simp
    | some e =>
      have : (e.1 == v) = decide (e.1 = v) := rfl
      simp only [Option.elim_some]; rw [this]
      by_cases h : e.1 = v
      · rw [decide_eq_true h]; exact (decide_eq_true ⟨h.symm, by omega⟩).symm
      · rw [decide_eq_false h]; exact (decide_eq_false fun h' => h h'.1.symm).symm
  rw [is, Word.twice]
  simp only [decide_eq_true_eq]
  split
  · simp only [List.cons_append, List.nil_append, rsum_cons, rsum_nil]
    rw [show ((2 : Nat) : Rat) = 2 from rfl]; grind
  · simp only [List.nil_append, rsum_cons, rsum_nil]
    rw [show ((1 : Nat) : Rat) = 1 from rfl]; grind

theorem hop_lt (K : Curve N lev d) : K.word.hop = 0 ∨ K.word.hop < d := by
  show (K.extra.elim 0 (·.1)) = 0 ∨ (K.extra.elim 0 (·.1)) < d
  cases x : K.extra with
  | none => exact .inl rfl
  | some e => exact .inr (K.spare e.1 e.2 x).2.1

theorem twice_ends (K : Curve N lev d) : K.word.twice 0 = 1 ∧ K.word.twice d = 1 := by
  have := K.hop_lt
  unfold Word.twice
  exact ⟨if_neg (by omega), if_neg (by omega)⟩

theorem nears_sum (f : Nat × Nat → Rat) : rsum (K.nears G ρ N.m) (fun s => f s.1) = rsum (toNears d) (K.word.often f) := by
  rw [nears, rsum_map, toNears, rsum_map, ← rsum_map lev K.places fun b => f (0, b), places_heights, heights_sum]
  refine rsum_congr fun v _ => ?_
  rw [often, K.twice_ends.1, Nat.one_mul]

theorem fars_sum (f : Nat × Nat → Rat) : rsum (K.fars G ρ N.m) (fun s => f s.1) = rsum (toFars d) (K.word.often f) := by
  rw [fars, rsum_map, toFars, rsum_map, ← rsum_map lev K.places fun a => f (a, d), places_heights, heights_sum]
  refine rsum_congr fun v _ => ?_
  rw [often, K.twice_ends.2, Nat.mul_one]

theorem mids_sum {f : Nat × Nat → Rat} (f₀ : ∀ e, 0 ≤ f e) : rsum (K.mids (S := S) ρ N.m) (fun s => f s.1) ≤ rsum (toMids d) (K.word.often f) := by
  rw [mids, rsum_map, ← rsum_map (fun e => (lev e.1, lev e.2)) (pairsOf K.places) f, ← pairsOf_map, places_heights]
  refine Rat.le_trans (pairs_all heights_rise f₀) (le_of_same ?_)
  rw [heights_sum, toMids, rsum_flatMap]
  refine rsum_congr fun a _ => ?_
  rw [heights_sum, rsum_map, rsum_kept, ← rsum_mul]
  refine rsum_congr fun b _ => ?_
  simp only [decide_eq_true_eq]
  split
  · rw [often, Rat.natCast_mul]; simp only; grind
  · grind

theorem word_rise (y : Nat → Nat) (b : Nat) : K.word.rise y b = lsum b (K.side y) := rfl

theorem word_slack (y : Nat → Nat) : K.word.slack d y = K.slack y := rfl

theorem worth_err (y : Nat → Nat) : K.worth y K.err = K.word.heavy d y := lsum_congr fun l _ => by
  show (if K.err l = true then K.side y l else 0) = if K.err l = true then (y l : Int) else 0
  by_cases h : K.err l = true
  · rw [if_pos h, if_pos h, side, if_pos h]
  · rw [if_neg h, if_neg h]

/-- **What an arc may lose depends only on the word.** -/
theorem limit_word {a b : Nat} (ab : a ≤ b) (hb : b ≤ d) : K.limit y c (a, b) = K.word.limit d y c a b := by
  classical
  have w : K.worth y (inside · (a, b)) = K.word.rise y b - K.word.rise y a := lsum_inside _ ab hb
  have same {f : Nat → Int} : (lsum d fun l => if a ≤ l ∧ l < b then f l else 0) = lsum b f - lsum a f := by
    rw [← lsum_inside f ab hb]; exact lsum_congr fun l _ => by simp only [inside, decide_eq_true_eq]
  unfold limit Word.limit
  rw [w, word_slack]
  by_cases h : K.Tied (a, b)
  · rw [if_pos h, if_pos (show K.word.Tied d a b from h), tie]
    congr 1
    by_cases h' : ∃ l < d, a ≤ l ∧ l < b ∧ K.err l = true
    · rw [if_pos h', if_pos (show ∃ l < d, a ≤ l ∧ l < b ∧ K.word.err l = true from h'), own]
      congr 1
      · rw [same (f := fun l => -K.side y l), word_rise, word_rise]
        have neg (n : Nat) : (lsum n fun l => -K.side y l) = -lsum n (K.side y) := by
          have := lsum_sub n (fun _ => 0) (K.side y)
          rw [lsum_zero] at this
          rw [← Int.zero_sub, ← this]; exact lsum_congr fun l _ => by omega
        rw [neg, neg]; omega
      · show _ = if a ≤ K.extra.elim 0 (·.1) ∧ K.extra.elim 0 (·.1) ≤ b then ((K.extra.elim 0 fun e => N.w e.2 : Nat) : Int) else 0
        cases K.extra with
        | none => simp
        | some e => rfl
    · rw [if_neg h', if_neg (show ¬∃ l < d, a ≤ l ∧ l < b ∧ K.word.err l = true from h'), same (f := fun l => (y l : Int))]; rfl
  · rw [if_neg h, if_neg (show ¬K.word.Tied d a b from h)]

theorem pairs_move {A C : List Origin} {A' C' : List (Nat × Nat)} {w : Word} (R : Nat × Nat → Nat × Nat → Rat) (R₀ : ∀ e e', 0 ≤ R e e')
    (hA : ∀ {f : Nat × Nat → Rat}, (∀ e, 0 ≤ f e) → rsum A (fun s => f s.1) ≤ rsum A' (w.often f)) (hC : ∀ {f : Nat × Nat → Rat}, (∀ e, 0 ≤ f e) → rsum C (fun s => f s.1) ≤ rsum C' (w.often f)) :
    rsum A (fun s => rsum C fun s' => R s.1 s'.1) ≤ rsum A' fun e => rsum C' fun e' => ((w.twice e.1 * w.twice e.2 : Nat) : Rat) * (((w.twice e'.1 * w.twice e'.2 : Nat) : Rat) * R e e') := by
  have F₀ (e : Nat × Nat) : 0 ≤ rsum C' (w.often (R e)) := rsum_nonneg fun e' _ => often_nonneg (R₀ e) e'
  refine Rat.le_trans (rsum_le fun s _ => hC (R₀ s.1)) (Rat.le_trans (hA F₀) (le_of_same (rsum_congr fun e _ => ?_)))
  rw [often, ← rsum_mul]; rfl

/-- **What can spoil a curve depends only on its word.** -/
theorem spoiled_word {t h : Nat × Nat → Rat} (t₀ : ∀ e, 0 ≤ t e) (h₀ : ∀ e, 0 ≤ h e) {ω σ τ κ : Rat} (σ₀ : 0 ≤ σ) (τ₀ : 0 ≤ τ) (inv : σ * τ = 1) (κ₀ : 0 ≤ κ) :
    K.spoiled G ρ y ω t σ τ κ h ≤ ω + K.word.harm d y h σ τ κ t := by
  have r₀ (m : Int) : 0 ≤ raise σ τ m := raise_nonneg σ₀ τ₀ m
  have before {f : Nat × Nat → Rat} (f₀ : ∀ e, 0 ≤ f e) : rsum (K.nears G ρ N.m ++ K.mids (S := S) ρ N.m) (fun s => f s.1) ≤ rsum (toNears d ++ toMids d) (K.word.often f) := by
    rw [rsum_append, rsum_append, nears_sum]; exact add_le Rat.le_refl (mids_sum f₀)
  have after {f : Nat × Nat → Rat} (f₀ : ∀ e, 0 ≤ f e) : rsum (K.mids (S := S) ρ N.m ++ K.fars G ρ N.m) (fun s => f s.1) ≤ rsum (toMids d ++ toFars d) (K.word.often f) := by
    rw [rsum_append, rsum_append, fars_sum]; exact add_le (mids_sum f₀) Rat.le_refl
  have sum₀ (l : List (Nat × Nat)) : 0 ≤ rsum l (K.word.often h) := rsum_nonneg fun e _ => often_nonneg h₀ e
  have sum₁ (l : List Origin) : 0 ≤ rsum l fun s => h s.1 := rsum_nonneg fun s _ => h₀ s.1
  have mul_le {a b a' b' : Rat} (a₀ : 0 ≤ a) (b₀ : 0 ≤ b) (h : a ≤ a') (h' : b ≤ b') : a * b ≤ a' * b' :=
    Rat.le_trans (Rat.mul_le_mul_of_nonneg_left h' a₀) (Rat.mul_le_mul_of_nonneg_right h (Rat.le_trans b₀ h'))
  unfold spoiled harm several
  refine add_le Rat.le_refl (add_le ?_ (add_le ?_ ?_))
  · rw [sources, Word.ends, rsum_append, rsum_append, rsum_append, rsum_append, nears_sum, fars_sum]
    exact add_le Rat.le_refl (add_le Rat.le_refl (mids_sum t₀))
  · -- two arcs
    have two := pairs_le (w := K.word) (d := d) (y := y) h₀ σ₀ τ₀ inv (K.side y) (word_rise y)
    refine Rat.le_trans ?_ (Rat.mul_le_mul_of_nonneg_left two (r₀ _))
    refine Rat.le_trans (pairs_move (fun e e' => raise σ τ (K.worth y (fun l => inside l e ^^ inside l e') - K.slack y) * (h e * h e')) (fun e e' => Rat.mul_nonneg (r₀ _) (Rat.mul_nonneg (h₀ _) (h₀ _))) before after) (le_of_same ?_)
    rw [← rsum_mul]
    refine rsum_congr fun e _ => ?_
    rw [← rsum_mul]
    refine rsum_congr fun e' _ => ?_
    have split : K.worth y (fun l => inside l e ^^ inside l e') - K.slack y = -K.word.slack d y + (lsum d fun l => if inside l e ^^ inside l e' then K.side y l else 0) := by
      rw [word_slack, Int.sub_eq_add_neg, Int.add_comm]; rfl
    try dsimp only
    rw [split, raise_sum inv]
    unfold often
    grind
  · -- more arcs
    rw [worth_err, ← word_slack]
    refine Rat.mul_le_mul_of_nonneg_left ?_ (r₀ _)
    refine mul_le (Rat.mul_nonneg (sum₁ _) (sum₁ _)) (Rat.mul_nonneg (sum₁ _) κ₀) (mul_le (sum₁ _) (sum₁ _) (before h₀) (after h₀)) ?_
    exact Rat.mul_le_mul_of_nonneg_right (mids_sum h₀) κ₀

end Curve
end LerProof
