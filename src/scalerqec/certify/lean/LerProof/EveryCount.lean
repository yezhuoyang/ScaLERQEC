import LerProof.EverySteps
import LerProof.Eval
import LerProof.Price
/-!
# The upper end as a count, for every distance

`every_gap` takes the condition "at most as many free steps as errors" by a factor for each error and each free step.  Here the
condition is counted.  `count d n` adds up all ways from side to side with `n` errors and at most `n` free steps that start in one
given layer; each way counts the product of the prices of its errors.  Time has no ends in it, so the number is the same
for each layer, and it does not depend on the number of rounds.
-/
namespace LerProof
open DecoderProof

/-- The sum of `f` over a list. -/
def nsum {α : Type} (l : List α) (f : α → Nat) : Nat := (l.map f).sum

section
variable {α β : Type}
@[simp] theorem nsum_nil (f : α → Nat) : nsum [] f = 0 := rfl
@[simp] theorem nsum_cons (a : α) (l : List α) (f : α → Nat) : nsum (a :: l) f = f a + nsum l f := rfl
theorem nsum_append (l k : List α) (f : α → Nat) : nsum (l ++ k) f = nsum l f + nsum k f := by simp [nsum]
theorem nsum_cast (l : List α) (f : α → Nat) : ((nsum l f : Nat) : Rat) = rsum l fun a => (f a : Rat) := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [nsum_cons, rsum_cons, Rat.natCast_add, ih]
theorem nsum_congr {l : List α} {f g : α → Nat} (h : ∀ a ∈ l, f a = g a) : nsum l f = nsum l g := by
  rw [nsum, nsum, List.map_congr_left h]
theorem nsum_mul (c : Nat) (l : List α) (f : α → Nat) : nsum l (fun a => c * f a) = c * nsum l f := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [nsum_cons, nsum_cons, ih, Nat.mul_add]
theorem nsum_zero {l : List α} {f : α → Nat} (h : ∀ a ∈ l, f a = 0) : nsum l f = 0 := by
  rw [nsum_congr h]; induction l <;> simp_all [nsum]
end

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

private theorem all_zero {α : Type} {l : List α} {f : α → Rat} (h : ∀ a ∈ l, f a = 0) : rsum l f = 0 := by
  rw [rsum_congr h, rsum_zero]

private theorem rsum_only {α : Type} (l : List α) (p : α → Prop) [DecidablePred p] (f : α → Rat) :
    rsum l (fun a => if p a then f a else 0) = rsum (l.filter fun a => decide (p a)) f := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [rsum_cons, ih, List.filter_cons]
    by_cases h : p a
    · rw [if_pos h, if_pos (decide_eq_true h), rsum_cons]
    · rw [if_neg h, if_neg (by simpa using h), Rat.zero_add]

/-! ## Layers at the same distance -/

/-- A list without repetition, all of whose members are in another list, is not longer. -/
theorem length_le_of_nodup {α : Type} [DecidableEq α] {l m : List α} (nodup : l.Nodup) (sub : ∀ a ∈ l, a ∈ m) : l.length ≤ m.length := by
  induction l generalizing m with
  | nil => exact Nat.zero_le _
  | cons a l ih =>
    obtain ⟨new, nodup⟩ := List.nodup_cons.1 nodup
    have mem := sub a (.head _)
    have := ih nodup (m := m.erase a) fun b hb => (List.mem_erase_of_ne fun e => by subst e; exact new hb).2 (sub b (.tail _ hb))
    have := List.length_pos_of_mem mem
    rw [List.length_erase_of_mem mem] at *
    rw [List.length_cons]; omega

/-- From a place, so many layers of another place are `i` steps further than the nearest ones, if the levels are `L` apart. -/
def layers (L i : Nat) : Nat := if i = 0 then L + 1 else 2

theorem beyond_count (L a₀ : Int) (A i : Nat) :
    ((List.range A).filter fun a : Nat => decide (beyond L (a - a₀) = i)).length ≤ layers L.natAbs i := by
  have nodup : ((List.range A).filter fun a : Nat => decide (beyond L (a - a₀) = i)).Nodup := .filter _ List.nodup_range
  unfold layers; split
  · next h =>
    subst h
    have := length_le_of_nodup nodup (m := (List.range (L.natAbs + 1)).map fun k : Nat => (min a₀ (a₀ + L) + k).toNat) fun a ha => by
      have := of_decide_eq_true (List.mem_filter.1 ha).2
      unfold beyond at this
      refine List.mem_map.2 ⟨(a - min a₀ (a₀ + L)).toNat, List.mem_range.2 ?_, ?_⟩ <;> omega
    simpa using this
  · next h =>
    have := length_le_of_nodup nodup (m := [(min a₀ (a₀ + L) - i).toNat, (max a₀ (a₀ + L) + i).toNat]) fun a ha => by
      have := of_decide_eq_true (List.mem_filter.1 ha).2
      unfold beyond at this
      simp only [List.mem_cons, List.not_mem_nil, or_false]; omega
    exact this

/-- **All layers of a place.**  What a layer is worth depends on its distance only. -/
theorem layers_sum (L a₀ : Int) (A : Nat) {m : Nat} {h : Nat → Rat} (h₀ : ∀ i, 0 ≤ h i) (hm : ∀ i, m < i → h i = 0) :
    rsum (List.range A) (fun a : Nat => h (beyond L (a - a₀))) ≤ rsum (List.range (m + 1)) fun i => (layers L.natAbs i : Rat) * h i := by
  have one : ∀ a : Nat, h (beyond L (a - a₀)) = rsum (List.range (m + 1)) fun i => if beyond L (a - a₀) = i then h i else 0 := fun a => by
    generalize beyond L (a - a₀) = b
    by_cases hb : b < m + 1
    · rw [← rsum_unit hb h]; exact rsum_congr fun i _ => by split <;> simp
    · rw [hm b (by omega), all_zero]
      intro i hi; rw [if_neg]; have := List.mem_range.1 hi; omega
  rw [rsum_congr fun a _ => one a, rsum_comm]
  refine rsum_le fun i _ => ?_
  have : rsum (List.range A) (fun a : Nat => if beyond L (a - a₀) = i then h i else 0) =
      ((List.range A).filter fun a : Nat => decide (beyond L (a - a₀) = i)).length * h i := by
    rw [rsum_only]
    generalize List.filter _ _ = l
    induction l with
    | nil => simp
    | cons a l ih => rw [rsum_cons, ih, List.length_cons, Rat.natCast_add]; grind
  rw [this]
  exact Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 (beyond_count L a₀ A i)) (h₀ i)

namespace Memory

/-! ## The count -/

/-- A check without its layer: the level `l` and the number `a`. -/
abbrev Check := Nat × Nat

variable (d : Nat)

/-- The patch has this column on this level. -/
def Column (l a : Nat) : Prop := l ≤ d ∧ l ≤ 2 * a ∧ 2 * a ≤ l + d

instance (l a : Nat) : Decidable (Column d l a) := by unfold Column; infer_instance

/-- The checks of one layer. -/
def checks : List Check :=
  ((List.range d).flatMap fun l => (List.range (d + 1)).map fun a => (l, a)).filter fun Q => decide (1 ≤ Q.1 ∧ Column d Q.1 Q.2)

/-- The price of a step that begins on level `l`, in units of `p / 15`. -/
def fee (l : Nat) (δ : Point) : Nat := fifteenths d ((l, 0, 0), shift (l, 0, 0) δ)

/-- **The errors at a check**: the price of each one, and the check where it ends, or `none` for the far side. -/
def errors (Q : Check) : List (Nat × Option Check) := kinds.flatMap fun δ =>
  (if Column d (Q.1 + δ.1) (Q.2 + δ.2.1) then
    [(fee d Q.1 δ, if Q.1 + δ.1 = d then none else some (Q.1 + δ.1, Q.2 + δ.2.1))] else []) ++
  if δ.1 < Q.1 ∧ δ.2.1 ≤ Q.2 ∧ Column d (Q.1 - δ.1) (Q.2 - δ.2.1) then
    [(fee d (Q.1 - δ.1) δ, some (Q.1 - δ.1, Q.2 - δ.2.1))] else []

/-- The errors at the near side: the price of each one, and the check where it ends. -/
def nearErrors : List (Nat × Check) := (List.range (d / 2 + 1)).flatMap fun j => kinds.flatMap fun δ =>
  if δ.1 = 1 ∧ δ.2.1 ≤ j + 1 ∧ Column d 0 (j + 1 - δ.2.1) then [(fee d 0 δ, (1, j + 1))] else []

/-- The least number of steps from one check to another, for the best layers. -/
def least (P Q : Check) : Nat := ((Q.1 : Int) - P.1).natAbs + beyond (Q.1 - P.1) (Q.2 - P.2)

/-- **The ways on** from a check to the far side with `n` more errors and at most `m` free steps.  First come free steps to
some check `Q`, then an error. -/
def onward : Nat → Nat → Option Check → Nat
  | 0, _, none => 1
  | 0, m, some P => if d - P.1 ≤ m then 1 else 0
  | _ + 1, _, none => 0
  | n + 1, m, some P => nsum (checks d) fun Q => nsum (errors d Q) fun e => e.1 * nsum (List.range (m + 1)) fun i =>
      layers ((Q.1 : Int) - P.1).natAbs i * if least P Q + i ≤ m then onward n (m - (least P Q + i)) e.2 else 0

/-- **The ways from side to side** with `n + 1` errors and at most `m` free steps, that start in one given layer. -/
def crossings (n m : Nat) : Nat :=
  nsum (nearErrors d) (fun e => e.1 * onward d n m (some e.2)) +
    nsum (checks d) fun Q => nsum (errors d Q) fun e => e.1 * if Q.1 ≤ m then onward d n (m - Q.1) e.2 else 0

/-- The ways with `n` errors that can make `matching` answer something else than the errors did, in units of `(p / 15) ^ n`. -/
def count (n : Nat) : Nat := crossings d (n - 1) n

variable {d} {r : Nat}

/-! ## The count is a limit -/

/-- A place without its layer. -/
def flat (P : Point) : Check := (P.1, P.2.1)

theorem fee_shift (P δ : Point) : fifteenths d (P, shift P δ) = fee d P.1 δ := by
  simp only [fee, fifteenths, shift]; grind

/-- The price of an edge in units of `p / 15`. -/
def units (d r i : Nat) : Rat := 15 * price d r i

theorem units_index {e : Point × Point} (h : e ∈ steps d r) : units d r (index d r e) = (fifteenths d e : Nat) := by
  rw [units, price_index h]; grind

theorem units_nonneg (i : Nat) : 0 ≤ units d r i := Rat.mul_nonneg (by decide) (fifteenth_nonneg _)

theorem mem_checks {Q : Check} : Q ∈ checks d ↔ 1 ≤ Q.1 ∧ Q.1 < d ∧ Column d Q.1 Q.2 := by
  obtain ⟨l, a⟩ := Q
  rw [checks, List.mem_filter, decide_eq_true_eq]
  simp only [List.mem_flatMap, List.mem_map, List.mem_range, Prod.mk.injEq, Column]
  constructor
  · rintro ⟨⟨l', hl, a', ha, rfl, rfl⟩, h⟩; omega
  · intro h; exact ⟨⟨l, by omega, a, by omega, rfl, rfl⟩, by omega⟩

private theorem option_sum {α β : Type} {A B : Prop} [Decidable A] [Decidable B] {x : α} {y : β} {f : α → Rat} {g : β → Rat} (h : A → B ∧ f x = g y)
    (h₀ : 0 ≤ g y) : rsum (if A then [x] else []) f ≤ rsum (if B then [y] else []) g := by
  by_cases a : A
  · rw [if_pos a, if_pos (h a).1, rsum_cons, rsum_cons, (h a).2]; exact Rat.le_refl
  · rw [if_neg a, rsum_nil]; split
    · rw [rsum_cons, rsum_nil, Rat.add_zero]; exact h₀
    · exact Rat.le_refl

/-- The errors at a place are those at its check. -/
theorem around_errors (odd : d % 2 = 1) (P : Point) {F : Option Check → Rat} (F₀ : ∀ o, 0 ≤ F o) :
    rsum (around d r P) (fun s => units d r s.1 * F (s.2.map flat)) ≤
      if flat P ∈ checks d then rsum (errors d (flat P)) fun e => (e.1 : Rat) * F e.2 else 0 := by
  have pos : ∀ (c : Nat) o, 0 ≤ (c : Rat) * F o := fun c o => Rat.mul_nonneg Rat.natCast_nonneg (F₀ o)
  split
  · next hP =>
    rw [around, errors, rsum_flatMap, rsum_flatMap]
    refine rsum_le fun δ hδ => ?_
    rw [rsum_append, rsum_append]
    refine add_le (option_sum (fun h => ?_) (pos _ _)) (option_sum (fun h => ?_) (pos _ _))
    · obtain ⟨δ', hδ', e, h₁, h₂, h₃, _⟩ := (mem_steps odd).1 h.1
      refine ⟨by simp only [Here, shift, Column, flat] at h₂ ⊢; omega, ?_⟩
      simp only [units_index h.1, fee_shift]
      have : Option.map flat (if (shift P δ).1 = d then none else some (shift P δ)) =
          if (flat P).1 + δ.1 = d then none else some ((flat P).1 + δ.1, (flat P).2 + δ.2.1) := by
        by_cases far : P.1 + δ.1 = d
        · rw [if_pos (show (shift P δ).1 = d from far), if_pos (show (flat P).1 + δ.1 = d from far)]; rfl
        · rw [if_neg (show ¬ (shift P δ).1 = d from far), if_neg (show ¬ (flat P).1 + δ.1 = d from far)]; rfl
      rw [this]; rfl
    · have back := shift_before odd hδ h.1 (.inl h.2.1)
      obtain ⟨δ', hδ', e, h₁, h₂, h₃, _⟩ := (mem_steps odd).1 h.1
      refine ⟨?_, ?_⟩
      · obtain ⟨P₁, P₂, P₃⟩ := P
        simp only [Here, shift, before, Column, flat, Prod.mk.injEq] at *; omega
      · simp only [units_index h.1]
        have := fee_shift (d := d) (before P δ) δ
        rw [back] at this; rw [this]; rfl
  · next hP =>
    refine le_of_same (all_zero fun s hs => absurd ?_ hP)
    obtain ⟨δ, _, hs⟩ := List.mem_flatMap.1 hs
    rcases List.mem_append.1 hs with hs | hs <;> split at hs
    · next h =>
      obtain ⟨δ', _, _, h₁, h₂, h₃, _⟩ := (mem_steps odd).1 h.1
      exact mem_checks.2 (by simp only [Here, Column, flat] at *; omega)
    · cases hs
    · next h =>
      obtain ⟨δ', _, _, h₁, h₂, h₃, _⟩ := (mem_steps odd).1 h.1
      refine mem_checks.2 ?_
      have := h.2; simp only [Here, Column, flat, before] at *; omega
    · cases hs

/-- The sum over a list of all levels and columns, if only the checks count. -/
private theorem board_sum (F : Check → Rat) :
    rsum ((List.range d).flatMap fun l => (List.range (d + 1)).map fun a => ((l, a) : Check)) (fun Q => if Q ∈ checks d then F Q else 0) ≤
      rsum (checks d) F := by
  have : ∀ l : List Check, (∀ Q ∈ l, Q ∈ checks d ↔ 1 ≤ Q.1 ∧ Column d Q.1 Q.2) → rsum l (fun Q => if Q ∈ checks d then F Q else 0) =
      rsum (l.filter fun Q => decide (1 ≤ Q.1 ∧ Column d Q.1 Q.2)) F := by
    intro l h
    induction l with
    | nil => rfl
    | cons Q l ih =>
      have := h Q List.mem_cons_self
      rw [rsum_cons, ih fun Q hQ => h Q (List.mem_cons_of_mem _ hQ), List.filter_cons]
      by_cases c : 1 ≤ Q.1 ∧ Column d Q.1 Q.2
      · simp only [this.2 c, c, and_self, decide_true, if_true, rsum_cons]
      · rw [if_neg fun x => c (this.1 x), if_neg (by simpa using c), Rat.zero_add]
  rw [this _ fun Q hQ => ?_]
  · exact Rat.le_refl
  · simp only [List.mem_flatMap, List.mem_map, List.mem_range] at hQ
    obtain ⟨l, hl, a, _, rfl⟩ := hQ
    exact mem_checks.trans ⟨fun h => ⟨h.1, h.2.2⟩, fun h => ⟨h.1, hl, h.2⟩⟩

section
variable {μ : Rat} {side error : Rat} (S : Spaced (net d r) d (d + 1) (d + r + 1) ((r + 1) * (d / 2 + 1)) μ (price d r) side error)

/-- What a list of errors with its free steps counts, if there are `n` errors and at most `m` free steps. -/
def tally (d r n m : Nat) (w : List Nat × Nat) : Rat := if w.1.length = n ∧ w.2 ≤ m then wgt (units d r) w.1 else 0

theorem tally_nonneg (n m : Nat) (w : List Nat × Nat) : 0 ≤ tally d r n m w := by
  unfold tally; split
  · exact wgt_nonneg units_nonneg _
  · exact Rat.le_refl

theorem tally_cons (n m i g : Nat) (w : List Nat × Nat) :
    tally d r (n + 1) m (i :: w.1, g + w.2) = units d r i * if g ≤ m then tally d r n (m - g) w else 0 := by
  simp only [tally, List.length_cons, Nat.add_right_cancel_iff, wgt]
  by_cases h : g ≤ m
  · simp only [h, if_true, show g + w.2 ≤ m ↔ w.2 ≤ m - g by omega]; split <;> simp
  · simp only [h, if_false, show ¬ g + w.2 ≤ m by omega, and_false, Rat.mul_zero]

theorem tally_error (m i g : Nat) (w : List Nat × Nat) : tally d r 0 m (i :: w.1, g + w.2) = 0 := by simp [tally]

variable {S} (odd : d % 2 = 1) (around_S : S.steps = around d r)
include odd around_S

/-- One error at `Q` after `g` free steps, and what follows. -/
private theorem error_count {n g m N : Nat} {Q : Point}
    (ih : ∀ m (o : Option Point), rsum (S.legs N o) (tally d r n m) ≤ (onward d n m (o.map flat) : Nat)) :
    rsum ((S.steps Q).flatMap fun s => (S.legs N s.2).map fun w => (s.1 :: w.1, g + w.2)) (tally d r (n + 1) m) ≤
      if flat Q ∈ checks d then rsum (errors d (flat Q)) fun e => (e.1 : Rat) * (if g ≤ m then onward d n (m - g) e.2 else 0 : Nat) else 0 := by
  rw [rsum_flatMap, around_S]
  refine Rat.le_trans (rsum_le fun s _ => ?_)
    (around_errors odd Q (F := fun o => ((if g ≤ m then onward d n (m - g) o else 0 : Nat) : Rat)) fun _ => Rat.natCast_nonneg)
  rw [rsum_map, rsum_congr fun w _ => tally_cons n m s.1 g w, rsum_mul]
  refine Rat.mul_le_mul_of_nonneg_left ?_ (units_nonneg _)
  split
  · exact ih _ _
  · rw [rsum_zero]; exact Rat.le_refl

/-- **What may follow after an error is counted by `onward`.** -/
theorem legs_count (n : Nat) : ∀ N m (o : Option Point), rsum (S.legs N o) (tally d r n m) ≤ (onward d n m (o.map flat) : Nat) := by
  induction n with
  | zero =>
    intro N m o
    match N, o with
    | _, none =>
      have : ∀ N, S.legs N none = [([], 0)] := fun N => by cases N <;> rfl
      rw [this, rsum_cons, rsum_nil, Rat.add_zero]
      simp [tally, onward, wgt]
    | 0, some P => exact Rat.natCast_nonneg
    | N + 1, some P =>
      rw [Spaced.legs, rsum_cons, all_zero, Rat.add_zero]
      · simp only [tally, Option.map_some, onward, flat, List.length_nil, true_and, wgt]; split <;> simp
      · intro w hw
        obtain ⟨Q, _, hw⟩ := List.mem_flatMap.1 hw
        obtain ⟨s, _, hw⟩ := List.mem_flatMap.1 hw
        obtain ⟨w', _, rfl⟩ := List.mem_map.1 hw
        exact tally_error ..
  | succ n ih =>
    intro N m o
    match N, o with
    | _, none =>
      have : ∀ N, S.legs N none = [([], 0)] := fun N => by cases N <;> rfl
      rw [this, rsum_cons, rsum_nil, Rat.add_zero]
      simp [tally, onward]
    | 0, some P => exact Rat.natCast_nonneg
    | N + 1, some P =>
      rw [Spaced.legs, rsum_cons, show tally d r (n + 1) m ([], d - P.1) = 0 by simp [tally], Rat.zero_add, rsum_flatMap]
      let H (j : Nat) (e : Option Check) : Rat := (if j ≤ m then onward d n (m - j) e else 0 : Nat)
      refine Rat.le_trans (rsum_le fun Q _ => error_count odd around_S (Q := Q) (g := P.apart Q) (ih N)) ?_
      -- the sum over the layers of each check
      rw [box, rsum_flatMap]
      have split : ∀ l a, rsum ((List.range (d + r + 1)).map fun b => ((l, a, b) : Point)) (fun Q => if flat Q ∈ checks d then
          rsum (errors d (flat Q)) fun e => (e.1 : Rat) * H (P.apart Q) e.2 else 0) ≤ if ((l, a) : Check) ∈ checks d then
            ((nsum (errors d (l, a)) fun e => e.1 * nsum (List.range (m + 1)) fun i => layers ((l : Int) - P.1).natAbs i *
              if least (flat P) (l, a) + i ≤ m then onward d n (m - (least (flat P) (l, a) + i)) e.2 else 0 : Nat) : Rat) else 0 := fun l a => by
        rw [rsum_map]
        simp only [flat]
        by_cases hQ : ((l, a) : Check) ∈ checks d
        · simp only [hQ, if_true]
          rw [rsum_comm, nsum_cast]
          refine rsum_le fun e _ => ?_
          rw [rsum_mul, Rat.natCast_mul]
          refine Rat.mul_le_mul_of_nonneg_left ?_ Rat.natCast_nonneg
          have := layers_sum ((l : Int) - P.1) P.2.2 (d + r + 1) (m := m) (h := fun i => H (least (flat P) (l, a) + i) e.2)
            (fun _ => Rat.natCast_nonneg) fun i hi => by simp only [H]; rw [if_neg (by omega)]; rfl
          rw [nsum_cast]
          refine Rat.le_trans this (rsum_le fun i _ => ?_)
          simp only [H, Rat.natCast_mul, flat]; exact Rat.le_refl
        · simp only [hQ, if_false]
          rw [rsum_zero]; exact Rat.le_refl
      have all := board_sum (d := d) (fun Q => ((nsum (errors d Q) fun e => e.1 * nsum (List.range (m + 1)) fun i =>
        layers ((Q.1 : Int) - P.1).natAbs i * if least (flat P) Q + i ≤ m then onward d n (m - (least (flat P) Q + i)) e.2 else 0 : Nat) : Rat))
      rw [rsum_flatMap] at all
      rw [Option.map_some, onward, nsum_cast]
      refine Rat.le_trans (rsum_le fun l _ => ?_) all
      rw [rsum_flatMap, rsum_map]
      exact rsum_le fun a _ => split l a

omit S odd around_S in
/-- The errors at the near side, in all layers. -/
theorem first_errors (odd : d % 2 = 1) {F : Check → Rat} (F₀ : ∀ Q, 0 ≤ F Q) :
    rsum (first d r) (fun s => units d r s.1 * F (flat s.2)) ≤ (r + 1) * rsum (nearErrors d) fun e => (e.1 : Rat) * F e.2 := by
  have pos : ∀ (c : Nat) Q, 0 ≤ (c : Rat) * F Q := fun c Q => Rat.mul_nonneg Rat.natCast_nonneg (F₀ Q)
  rw [first, grid, List.flatMap_assoc, rsum_flatMap]
  refine Rat.le_trans (rsum_le_length (B := rsum (nearErrors d) fun e => (e.1 : Rat) * F e.2) fun t _ => ?_) ?_
  · rw [show List.range 1 = [0] from rfl, List.flatMap_cons, List.flatMap_nil, List.append_nil, nearErrors, rsum_flatMap, rsum_flatMap, rsum_map]
    refine rsum_le fun j hj => ?_
    rw [rsum_flatMap, rsum_flatMap]
    refine rsum_le fun δ hδ => option_sum (fun h => ?_) (pos _ _)
    have back := shift_before odd hδ h.1 (.inr (by simp [spot]))
    obtain ⟨δ', _, _, h₁, h₂, _, _⟩ := (mem_steps odd).1 h.1
    refine ⟨?_, ?_⟩
    · have := List.mem_range.1 hj
      have := h.2
      simp only [Here, shift, before, spot, Column, Prod.mk.injEq] at *; omega
    · simp only [units_index h.1]
      have := fee_shift (d := d) (before (spot t (1 + 0) j) δ) δ
      rw [back, h.2] at this; rw [this]; rfl
  · rw [List.length_range, Rat.natCast_add]; exact Rat.le_refl

omit S odd around_S in
/-- All checks on one level, in all layers. -/
theorem row_checks (odd : d % 2 = 1) {l : Nat} (hl : l ≤ d) {F : Check → Rat} (F₀ : ∀ Q, 0 ≤ F Q) :
    rsum (grid d r l 1) (fun Q => if flat Q ∈ checks d then F (flat Q) else 0) ≤
      (r + 1) * rsum (List.range (d + 1)) fun a => if ((l, a) : Check) ∈ checks d then F (l, a) else 0 := by
  rw [grid, rsum_flatMap]
  refine Rat.le_trans (rsum_le_length (B := rsum (List.range (d + 1)) fun a => if ((l, a) : Check) ∈ checks d then F (l, a) else 0) fun t _ => ?_) ?_
  · rw [show List.range 1 = [0] from rfl, List.flatMap_cons, List.flatMap_nil, List.append_nil, rsum_map]
    have := rsum_le_range (l := (List.range (d / 2 + 1)).map fun j => j + (l + 1) / 2) (n := d + 1)
      (f := fun a => if ((l, a) : Check) ∈ checks d then F (l, a) else 0) (nodup_map List.nodup_range fun j _ j' _ h => by omega)
      (fun a ha => by obtain ⟨j, hj, rfl⟩ := List.mem_map.1 ha; have := List.mem_range.1 hj; omega)
      fun a _ => by
        show 0 ≤ if (l, a) ∈ checks d then F (l, a) else 0
        split
        · exact F₀ _
        · exact Rat.le_refl
    rw [rsum_map] at this
    exact this
  · rw [List.length_range, Rat.natCast_add]; exact Rat.le_refl

variable (first_S : S.first = first d r) (row_S : S.row = fun l => grid d r l 1)
include first_S row_S

/-- **All lists of errors from side to side are counted by `crossings`**, once for each of the `r + 1` layers. -/
theorem starts_count (n m N : Nat) : rsum (S.starts N) (tally d r (n + 1) m) ≤ (r + 1) * (crossings d n m : Nat) := by
  have legs := legs_count (S := S) odd around_S n
  rw [Spaced.starts, rsum_append, crossings, Rat.natCast_add, Rat.mul_add]
  refine add_le ?_ ?_
  · rw [rsum_flatMap, first_S, nsum_cast]
    refine Rat.le_trans (rsum_le fun s _ => ?_) (Rat.le_trans (first_errors odd (F := fun Q => ((onward d n m (some Q) : Nat) : Rat))
      fun _ => Rat.natCast_nonneg) (le_of_same ?_))
    · rw [rsum_map, rsum_congr (g := fun w => units d r s.1 * tally d r n m w) fun w _ => ?_, rsum_mul]
      · exact Rat.mul_le_mul_of_nonneg_left (legs N m (some s.2)) (units_nonneg _)
      · have := tally_cons (d := d) (r := r) n m s.1 0 w
        rwa [Nat.zero_add, if_pos (Nat.zero_le m), Nat.sub_zero] at this
    · simp only [Rat.natCast_mul]
  · let F (Q : Check) : Rat := rsum (errors d Q) fun e => (e.1 : Rat) * (if Q.1 ≤ m then onward d n (m - Q.1) e.2 else 0 : Nat)
    have F₀ : ∀ Q, 0 ≤ F Q := fun Q => rsum_nonneg fun e _ => Rat.mul_nonneg Rat.natCast_nonneg Rat.natCast_nonneg
    have total : ((nsum (checks d) fun Q => nsum (errors d Q) fun e => e.1 * if Q.1 ≤ m then onward d n (m - Q.1) e.2 else 0 : Nat) : Rat) =
        rsum (checks d) F := by
      rw [nsum_cast]; refine rsum_congr fun Q _ => ?_
      rw [nsum_cast]; exact rsum_congr fun e _ => Rat.natCast_mul ..
    let g (l : Nat) : Rat := rsum (List.range (d + 1)) fun a => if ((l, a) : Check) ∈ checks d then F (l, a) else 0
    have all := board_sum (d := d) F
    rw [rsum_flatMap] at all
    have move : rsum (List.range d) (fun l => g (l + 1)) = rsum (List.range d) g := by
      have zero : ∀ l, l = 0 ∨ l = d → g l = 0 := fun l hl => all_zero fun a _ => if_neg fun h => by
        have := mem_checks.1 h; simp only at this; omega
      have a : rsum (List.range (d + 1)) g = rsum (List.range d) g := by
        rw [List.range_succ, rsum_append, rsum_cons, rsum_nil, zero d (.inr rfl)]; grind
      have b : rsum (List.range (d + 1)) g = rsum (List.range d) fun l => g (l + 1) := by
        rw [List.range_succ_eq_map, rsum_cons, rsum_map, zero 0 (.inl rfl)]; grind
      rw [← a, b]
    rw [rsum_flatMap, total]
    have r₀ : (0 : Rat) ≤ r + 1 := by have := Rat.natCast_nonneg (a := r); grind
    refine Rat.le_trans (rsum_le (g := fun l => (r + 1) * g (l + 1)) fun l hl => ?_) ?_
    · have hl := List.mem_range.1 hl
      rw [rsum_flatMap, row_S]
      refine Rat.le_trans (rsum_le fun Q hQ => ?_) (row_checks odd hl F₀)
      have level : Q.1 = l + 1 := S.row_level (l + 1) Q (by rw [row_S]; exact hQ)
      have := error_count (S := S) odd around_S (n := n) (g := l + 1) (m := m) (N := N) (Q := Q) (legs N)
      simp only [F, flat, level] at this ⊢; exact this
    · rw [rsum_mul, move]
      refine Rat.mul_le_mul_of_nonneg_left (Rat.le_trans (le_of_same (rsum_congr fun l _ => ?_)) all) r₀
      rw [rsum_map]

end

/-- A list that is long enough has at most `M` errors, or more. -/
private theorem short_or_long {α : Type} {l : List α} {p q : α → Bool} {f g : α → Rat} (f₀ : ∀ a, 0 ≤ f a) (g₀ : ∀ a, 0 ≤ g a)
    (h : ∀ a, p a = true → q a = true ∨ f a ≤ g a) : rsum (l.filter p) f ≤ rsum l g + rsum (l.filter q) f := by
  induction l with
  | nil => rw [List.filter_nil, List.filter_nil, rsum_nil, rsum_nil, Rat.add_zero]; exact Rat.le_refl
  | cons a l ih =>
    have := f₀ a; have := g₀ a; have := h a
    simp only [List.filter_cons, rsum_cons]
    cases hp : p a <;> cases hq : q a <;> simp only [hp, hq, if_true, if_false, Bool.false_eq_true, rsum_cons, false_or, forall_const] at * <;> grind

/-- **The upper end as a count, for every odd distance and every number of rounds**: if any set of steps is hit with
probability at most the product of their prices times `p`, a smallest set with the same ends differs from the errors at
the near side with probability at most

    (r + 1) · ( count d k · (p/15)^k + … + count d M · (p/15)^M )  +  what more than `M` errors can do, by `every_gap`. -/
theorem net_count (d r k M : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (k₁ : 1 ≤ k) (hk : 2 * k ≤ d + 1) {μ ν x p₀ K : Rat} (inv : μ * ν = 1)
    (μ₀ : 0 ≤ μ) (ν₀ : 0 ≤ ν) (H : Closes x μ p₀ (99 / 15) (95 / 15 * μ + 132 / 15 + 91 / 15 * ν) K) {p : Rat} (p₁ : 0 ≤ p) (p₂ : p ≤ p₀)
    {Pr : (Choice → Prop) → Rat} (cover : ∀ (𝓕 : List (List Nat)) {A : Choice → Prop},
      (∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) → Pr A ≤ rsum 𝓕 (wgt fun i => p * price d r i)) :
    Pr ((net d r).Bad 0) ≤ (r + 1) * rsum (List.range' k (M + 1 - k)) (fun n => count d n * (p / 15) ^ n) +
      ((r + 1) * (d / 2 + 1) : Nat) * K * (p / p₀) ^ (M + 1) / μ ^ d := by
  let S := spaced d r odd hd inv μ₀ ν₀
  have q₀ : 0 ≤ p / 15 := by rw [Rat.div_def]; exact Rat.mul_nonneg p₁ (by decide +kernel)
  have price₀ : ∀ i, 0 ≤ p * price d r i := fun i => Rat.mul_nonneg p₁ (S.price_nonneg i)
  have scaled : ∀ F, wgt (fun i => p * price d r i) F = (p / 15) ^ F.length * wgt (units d r) F := fun F => by
    rw [← wgt_scaled]; congr 1; funext i; rw [units, Rat.div_def]; grind
  refine Rat.le_trans (cover _ fun e he => S.bad_listed (net_ok odd (by omega)) (fun _ _ => rfl) k₁ hk he) ?_
  rw [rsum_map]
  refine Rat.le_trans (short_or_long (q := enough (M + 1)) (g := fun w => rsum (List.range' k (M + 1 - k)) fun n => (p / 15) ^ n * tally d r n n w)
    (fun w => wgt_nonneg price₀ _) (fun w => rsum_nonneg fun n _ => Rat.mul_nonneg (Rat.pow_nonneg q₀) (tally_nonneg n n w)) fun w hw => ?_)
    (add_le ?_ (S.enough_le H (by omega) (M + 1) p₁ p₂))
  · simp only [enough, Bool.and_eq_true, decide_eq_true_eq] at hw ⊢
    by_cases long : M + 1 ≤ w.1.length
    · exact .inl ⟨hw.1, long⟩
    · refine .inr ?_
      have mem : w.1.length ∈ List.range' k (M + 1 - k) := List.mem_range'_1.2 (by omega)
      obtain ⟨a, b, e⟩ := List.append_of_mem mem
      have rest : ∀ l : List Nat, 0 ≤ rsum l fun n => (p / 15) ^ n * tally d r n n w := fun l =>
        rsum_nonneg fun n _ => Rat.mul_nonneg (Rat.pow_nonneg q₀) (tally_nonneg n n w)
      have := rest a; have := rest b
      rw [e, rsum_append, rsum_cons, scaled, tally, if_pos ⟨rfl, hw.1⟩]
      grind
  · rw [rsum_comm, ← rsum_mul]
    refine rsum_le fun n hn => ?_
    obtain ⟨n, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by have := List.mem_range'_1.1 hn; omega⟩
    rw [rsum_mul]
    have := Rat.mul_le_mul_of_nonneg_left (starts_count (S := S) odd rfl rfl rfl n (n + 1) (net d r).m) (Rat.pow_nonneg (n := n + 1) q₀)
    rw [count, Nat.add_sub_cancel]
    grind

end Memory
end LerProof
