import LerProof.EveryRing
import LerProof.EveryNumbers
/-!
# One number for all gaps, and one for all steps

`ring_digits` needs a number `G` that has the terms of all gaps, and a number `S` that has those of all steps.  `gapNumber` adds the gaps up line by line, always two
neighbours together (`join`), so that no number is moved more often than necessary, and folds the sum once on the circle.
-/
namespace LerProof

/-! ## Sums of shifted numbers -/

/-- `Σ l[j] · 2 ^ (e j)`. -/
noncomputable def value (e : Nat) (l : List Nat) : Nat := l.rec 0 fun a _ s => Nat.add a (Nat.shiftLeft s e)

/-- Always two neighbours together. -/
noncomputable def pairs (e : Nat) (l : List Nat) : Option Nat → List Nat :=
  l.rec (fun h => h.rec [] fun a => [a]) fun a _ more h => h.rec (more (some a)) fun b => Nat.add b (Nat.shiftLeft a e) :: more none

/-- The same sum, in at most `2 ^ n` parts. -/
noncomputable def join (n : Nat) : Nat → List Nat → Nat :=
  n.rec value fun _ more e l => force (Nat.add e e) fun e' => more e' (pairs e l none)

theorem value_cons (e a : Nat) (l : List Nat) : value e (a :: l) = a + value e l * 2 ^ e := by
  show a + (value e l) <<< e = _; rw [Nat.shiftLeft_eq]

theorem value_pairs (e : Nat) (l : List Nat) : ∀ h : Option Nat, value (e + e) (pairs e l h) = h.elim (value e l) fun b => b + value e l * 2 ^ e := by
  induction l with
  | nil =>
    intro h
    cases h with
    | none => rfl
    | some b => show value (e + e) [b] = _; rw [value_cons]; simp [value]
  | cons a l ih =>
    intro h
    cases h with
    | none => show value (e + e) (pairs e l (some a)) = _; rw [ih, Option.elim_some, Option.elim_none, value_cons]
    | some b =>
      show value (e + e) ((b + a <<< e) :: pairs e l none) = _
      rw [value_cons, ih, Option.elim_none, Option.elim_some, value_cons, Nat.shiftLeft_eq, Nat.pow_add]; grind

theorem join_eq (n : Nat) : ∀ e l, join n e l = value e l := by
  induction n with
  | zero => exact fun _ _ => rfl
  | succ n ih =>
    intro e l
    show force (e + e) (fun e' => join n e' (pairs e l none)) = _
    rw [force_eq, ih, value_pairs]; rfl

theorem value_range (e : Nat) (f : Nat → Nat) (n : Nat) : value e ((List.range n).map f) = nsum (List.range n) fun j => f j * 2 ^ (e * j) := by
  induction n generalizing f with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ_eq_map, List.map_cons, value_cons, List.map_map, ih, nsum_cons, Nat.mul_zero, Nat.pow_zero, Nat.mul_one, Nat.mul_comm (nsum _ _), ← nsum_mul]
    congr 1
    rw [nsum, nsum, List.map_map]
    exact congrArg List.sum (List.map_congr_left fun j _ => by simp only [Function.comp_def]; rw [Nat.mul_succ, Nat.pow_add]; grind)

namespace Memory
open DecoderProof
variable (W : Weights) (F : Frame) (D : Nat)

/-! ## All gaps -/

/-- What makes all numbers of places positive. -/
def Frame.back : Nat := F.m - (F.α * D + F.β * D + F.γ * F.layers) % F.m

/-- The number of the first place of a plane. -/
def Frame.plane (i : Nat) : Nat := (F.α * i + F.back D) % F.m

/-- A gap as a digit, if it is not too long. -/
noncomputable def leaf (b cut g : Nat) : Nat := cond (Nat.ble g cut) (Nat.shiftLeft 1 (Nat.mul b (Nat.succ g))) 0

/-- **All gaps, each as one digit**, before the numbers are folded. -/
noncomputable def gapSum : Nat :=
  force F.bits fun b => force F.cut fun cut => force (b * F.len W) fun row => force (row * F.β) fun β => force (row * F.γ) fun γ =>
    (List.range (2 * D + 1)).rec 0 fun i _ s => Nat.add (Nat.shiftLeft (join 4 β ((List.range (2 * D + 1)).map fun j : Nat =>
      gapRow W F.layers ((i : Int) - D) ((j : Int) - D) fun l => join 6 γ (l.map (leaf b cut)))) (Nat.mul row (F.plane D i))) s

/-- The number `G`. -/
noncomputable def gapNumber : Nat := wrap F.E (F.len W * F.m) (gapSum W F D)

/-- The same sum for each function. -/
def gapSpread (f : Nat → Nat) : Nat := nsum (List.range (2 * D + 1)) fun i => nsum (List.range (2 * D + 1)) fun j => nsum (List.range (2 * F.layers + 1)) fun l =>
  if W.gap ((i : Int) - D) ((j : Int) - D) ((l : Int) - F.layers) ≤ F.cut then
    f (F.len W * (F.plane D i + F.β * j + F.γ * l) + (W.gap ((i : Int) - D) ((j : Int) - D) ((l : Int) - F.layers) + 1)) else 0

variable {W F D}

theorem gapSpread_adds : Adds (gapSpread W F D) := .sum _ fun i _ => .sum _ fun j _ => .sum _ fun l _ => by
  split
  · exact .one _
  · exact .zero

theorem gapSum_eq : gapSum W F D = gapSpread W F D fun g => F.E ^ g := by
  rw [gapSum, force_eq, force_eq, force_eq, force_eq, force_eq]
  have list : ∀ (l : List Nat) (f : Nat → Nat), (l.rec 0 fun i _ s => Nat.add (f i) s : Nat) = nsum l f := by
    intro l f
    induction l with
    | nil => rfl
    | cons a l ih => exact congrArg (f a + ·) ih
  rw [list, gapSpread]
  refine nsum_congr fun i _ => ?_
  show (join 4 _ _) <<< _ = _
  rw [Nat.shiftLeft_eq, join_eq, value_range, Nat.mul_comm, ← nsum_mul]
  refine nsum_congr fun j _ => ?_
  rw [gapRow_eq, join_eq, List.map_map, value_range, Nat.mul_comm (nsum _ _), ← nsum_mul, ← nsum_mul]
  refine nsum_congr fun l _ => ?_
  simp only [Function.comp_def, leaf]
  generalize W.gap ((i : Int) - D) ((j : Int) - D) ((l : Int) - F.layers) = g
  show 2 ^ (F.bits * F.len W * F.plane D i) * (2 ^ (F.bits * F.len W * F.β * j) * ((bif Nat.ble g F.cut then 1 <<< (F.bits * (g + 1)) else 0) * 2 ^ (F.bits * F.len W * F.γ * l))) = _
  split
  · next h =>
    rw [Nat.ble_eq_true_of_le h, cond_true, Nat.shiftLeft_eq, Nat.one_mul, Frame.E, ← Nat.pow_mul, ← Nat.pow_add, ← Nat.pow_add, ← Nat.pow_add]
    congr 1
    simp only [Nat.mul_add, ← Nat.mul_assoc]; omega
  · next h => rw [show Nat.ble g F.cut = false from Bool.eq_false_iff.2 fun e => h (Nat.le_of_ble_eq_true e), cond_false, Nat.zero_mul, Nat.mul_zero, Nat.mul_zero]

theorem nsum_flatMap {α β : Type} (l : List α) (g : α → List β) (f : β → Nat) : nsum (l.flatMap g) f = nsum l fun a => nsum (g a) f := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.flatMap_cons, nsum_append, nsum_cons, ih]

theorem nsum_map {α β : Type} (g : α → β) (l : List α) (f : β → Nat) : nsum (l.map g) f = nsum l fun a => f (g a) := by rw [nsum, nsum, List.map_map]; rfl

theorem nsum_offsets (D Z : Nat) (f : Int × Int × Int → Nat) : nsum (offsets D Z) f = nsum (List.range (2 * D + 1)) fun i : Nat => nsum (List.range (2 * D + 1)) fun j : Nat =>
    nsum (List.range (2 * Z + 1)) fun l : Nat => f ((i : Int) - D, (j : Int) - D, (l : Int) - Z) := by
  rw [offsets, nsum_flatMap]
  refine nsum_congr fun i _ => ?_
  rw [nsum_flatMap]
  exact nsum_congr fun j _ => nsum_map _ _ _

theorem _root_.LerProof.Adds.lt {s : (Nat → Nat) → Nat} (h : Adds s) {E n : Nat} (few : s (fun _ => 1) < E) (short : (s fun g => if n ≤ g then 1 else 0) = 0) (n₀ : 0 < n) :
    (s fun g => E ^ g) < E ^ n := by
  obtain ⟨l, h⟩ := h
  simp only [h] at few short ⊢
  have E₀ : 0 < E := by omega
  obtain ⟨n, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by omega⟩
  have : (nsum l fun x => x.1 * E ^ x.2) ≤ E ^ n * nsum l fun x => x.1 * 1 := by
    rw [← nsum_mul]
    have each : ∀ x ∈ l, x.1 * (if n + 1 ≤ x.2 then 1 else 0) = 0 := fun x hx => by
      have := le_nsum (f := fun x : Nat × Nat => x.1 * (if n + 1 ≤ x.2 then 1 else 0)) hx
      rw [short] at this
      exact Nat.le_zero.1 this
    refine nsum_mono fun x hx => ?_
    have := each x hx
    split at this
    · rw [Nat.mul_one] at this; rw [this, Nat.zero_mul]; exact Nat.zero_le _
    · rw [Nat.mul_one, Nat.mul_comm]; exact Nat.mul_le_mul_right _ (Nat.pow_le_pow_right E₀ (by omega))
  refine Nat.lt_of_le_of_lt this ?_
  rw [Nat.pow_succ]
  exact Nat.mul_lt_mul_of_pos_left few (Nat.pow_pos E₀)

/-- What a frame has to fulfil: no digit is too large, and no gap goes twice around the circle. -/
structure Frame.Fits (W : Weights) (F : Frame) (D : Nat) : Prop where
  m₀ : 0 < F.m
  few : (2 * D + 1) * ((2 * D + 1) * (2 * F.layers + 1)) + 1 < F.E
  short : F.β * (2 * D) + F.γ * (2 * F.layers) < F.m
  cut : F.cut + 1 < F.len W

theorem plane_place (fits : F.Fits W D) (i j l : Nat) : ((F.plane D i + F.β * j + F.γ * l : Nat) : Int) % F.m = F.num ((i : Int) - D, (j : Int) - D, (l : Int) - F.layers) % F.m := by
  have m₀ := fits.m₀
  have a := Nat.div_add_mod (F.α * D + F.β * D + F.γ * F.layers) F.m
  have lt := Nat.mod_lt (F.α * D + F.β * D + F.γ * F.layers) m₀
  have b := Nat.div_add_mod (F.α * i + F.back D) F.m
  have : ((F.plane D i + F.β * j + F.γ * l : Nat) : Int) = F.num ((i : Int) - D, (j : Int) - D, (l : Int) - F.layers) +
      F.m * (((F.α * D + F.β * D + F.γ * F.layers) / F.m : Nat) + 1 - ((F.α * i + F.back D) / F.m : Nat)) := by
    unfold Frame.plane Frame.num
    unfold Frame.back at b ⊢
    generalize (F.α * i + (F.m - (F.α * D + F.β * D + F.γ * F.layers) % F.m)) / F.m = q at *
    generalize (F.α * i + (F.m - (F.α * D + F.β * D + F.γ * F.layers) % F.m)) % F.m = s at *
    generalize (F.α * D + F.β * D + F.γ * F.layers) / F.m = q' at *
    generalize (F.α * D + F.β * D + F.γ * F.layers) % F.m = s' at *
    have a' : ((F.m * q' + s' : Nat) : Int) = (F.α * D + F.β * D + F.γ * F.layers : Nat) := by rw [a]
    have b' : ((F.m * q + s : Nat) : Int) = (F.α * i + (F.m - s') : Nat) := by rw [b]
    push_cast [Nat.le_of_lt lt] at a' b' ⊢
    grind
  rw [this, Int.add_mul_emod_self_left]

theorem nsum_const {α : Type} (l : List α) (c : Nat) : (nsum l fun _ => c) = l.length * c := by
  induction l with
  | nil => simp [nsum]
  | cons a l ih => rw [nsum_cons, ih, List.length_cons, Nat.succ_mul, Nat.add_comm]

/-- The digits of a sum are at most the whole sum. -/
theorem _root_.LerProof.Adds.bulk {s : (Nat → Nat) → Nat} (h : Adds s) {E : Nat} (few : s (fun _ => 1) < E) (n : Nat) : LerProof.bulk E n (s fun g => E ^ g) ≤ s fun _ => 1 := by
  rw [LerProof.bulk, row, nsum_congr (g := fun p => (s fun g => if g = p then 1 else 0) * 1) fun p _ => by rw [dig, h.digit few p]]
  obtain ⟨l, h⟩ := h
  simp only [h]
  clear h few
  induction l with
  | nil => exact Nat.le_of_eq (nsum_zero fun _ _ => rfl)
  | cons x l ih =>
    simp only [nsum_cons, Nat.add_mul]
    rw [nsum_add]
    refine Nat.add_le_add ?_ ih
    rw [nsum_at n x.1 x.2 fun _ => 1]
    split
    · exact Nat.le_refl _
    · exact Nat.zero_le _

/-- **The number `G`** has all gaps. -/
private theorem gapNumber_spec (fits : F.Fits W D) : Over F.E (F.len W * F.m) (gapNumber W F D) (gapTerms W F D 0) ∧
    bulk F.E (F.len W * F.m) (gapNumber W F D) ≤ (2 * D + 1) * ((2 * D + 1) * (2 * F.layers + 1)) := by
  have hlen : 0 < F.len W := by have := fits.cut; omega
  have n₀ : 0 < F.len W * F.m := Nat.mul_pos hlen fits.m₀
  have E₀ : 0 < F.E := Nat.two_pow_pos _
  have count : gapSpread W F D (fun _ => 1) ≤ (2 * D + 1) * ((2 * D + 1) * (2 * F.layers + 1)) := by
    refine Nat.le_trans (nsum_mono (g := fun _ => (2 * D + 1) * (2 * F.layers + 1)) fun i _ => Nat.le_trans (nsum_mono (g := fun _ => 2 * F.layers + 1) fun j _ =>
      Nat.le_trans (nsum_mono (g := fun _ => 1) fun l _ => by split; exact Nat.le_refl _; exact Nat.zero_le _) ?_) ?_) ?_ <;> rw [nsum_const, List.length_range] <;> simp
  have few : gapSpread W F D (fun _ => 1) + 1 < F.E := Nat.lt_of_le_of_lt (Nat.add_le_add_right count 1) fits.few
  -- where the digits are
  have place (i j l : Nat) (h : W.gap ((i : Int) - D) ((j : Int) - D) ((l : Int) - F.layers) ≤ F.cut) :
      (F.len W * (F.plane D i + F.β * j + F.γ * l) + (W.gap ((i : Int) - D) ((j : Int) - D) ((l : Int) - F.layers) + 1)) % (F.len W * F.m) =
        pos (F.len W) F.m (F.num ((i : Int) - D, (j : Int) - D, (l : Int) - F.layers)) (W.gap ((i : Int) - D) ((j : Int) - D) ((l : Int) - F.layers) + 1) := by
    have := fits.cut
    rw [pos_wrap (by omega), pos_congr (plane_place fits i j l)]
  have short : (gapSpread W F D fun g => if 2 * (F.len W * F.m) ≤ g then 1 else 0) = 0 := by
    refine nsum_zero fun i _ => nsum_zero fun j hj => nsum_zero fun l hl => ?_
    split
    · next h =>
      refine if_neg ?_
      have hj := List.mem_range.1 hj
      have hl := List.mem_range.1 hl
      have a : F.plane D i < F.m := Nat.mod_lt _ fits.m₀
      have b := Nat.mul_le_mul_left F.β (show j ≤ 2 * D by omega)
      have c := Nat.mul_le_mul_left F.γ (show l ≤ 2 * F.layers by omega)
      have := fits.short
      have := fits.cut
      have d : F.len W * (F.plane D i + F.β * j + F.γ * l + 1) ≤ F.len W * (2 * F.m) := Nat.mul_le_mul_left _ (by omega)
      rw [Nat.mul_add, Nat.mul_one, Nat.mul_left_comm] at d
      omega
    · rfl
  have eq (f : Nat → Nat) : gapTerms W F D 0 f = gapSpread W F D fun g => f (g % (F.len W * F.m)) := by
    rw [gapTerms, nsum_offsets, gapSpread]
    refine nsum_congr fun i _ => nsum_congr fun j _ => nsum_congr fun l _ => ?_
    simp only [Weights.gapOf, Nat.zero_le, true_and]
    split
    · next h => rw [place i j l h]
    · rfl
  have adds : Adds (gapTerms W F D 0) := by
    rw [show gapTerms W F D 0 = _ from funext eq]; exact gapSpread_adds.comp _
  have number : gapNumber W F D = gapTerms W F D 0 fun g => F.E ^ g := by rw [gapNumber, gapSum_eq, gapSpread_adds.wrap few short, eq]
  rw [number]
  have none : (gapTerms W F D 0 fun g => if F.len W * F.m ≤ g then 1 else 0) = 0 := by
    rw [eq]; exact nsum_zero fun i _ => nsum_zero fun j _ => nsum_zero fun l _ => by
      split
      · exact if_neg (Nat.not_le.2 (Nat.mod_lt _ n₀))
      · rfl
  have few' : gapTerms W F D 0 (fun _ => 1) < F.E := by rw [eq]; omega
  exact ⟨Over.of_sum adds few' none (adds.lt few' none n₀), Nat.le_trans (adds.bulk few' _) (by rw [eq]; exact count)⟩

theorem gapNumber_over (fits : F.Fits W D) : Over F.E (F.len W * F.m) (gapNumber W F D) (gapTerms W F D 0) := (gapNumber_spec fits).1

theorem gapNumber_bulk (fits : F.Fits W D) : bulk F.E (F.len W * F.m) (gapNumber W F D) ≤ (2 * D + 1) * ((2 * D + 1) * (2 * F.layers + 1)) := (gapNumber_spec fits).2

/-! ## All steps -/

variable (W F) in
/-- **The number `S`**: the six kinds of steps in both directions. -/
noncomputable def stepNumber (fees : List Nat) : Nat := kinds.rec 0 fun δ _ s => Nat.add (Nat.mul (feeOf fees δ)
  (Nat.add (Nat.shiftLeft 1 (F.bits * pos (F.len W) F.m (-F.spot δ) (W.top - W.kind δ))) (Nat.shiftLeft 1 (F.bits * pos (F.len W) F.m (F.spot δ) (W.top - W.kind δ))))) s

theorem stepTerms_adds (fees : List Nat) : Adds (stepTerms W F fees) := .sum _ fun _ _ => .times _ (.add (.one _) (.one _))

theorem stepNumber_over {fees : List Nat} (m₀ : 0 < F.m) (cut : W.top < F.len W) (few : 2 * nsum kinds (feeOf fees) < F.E) :
    Over F.E (F.len W * F.m) (stepNumber W F fees) (stepTerms W F fees) := by
  have n₀ : 0 < F.len W * F.m := Nat.mul_pos (by omega) m₀
  have number : stepNumber W F fees = stepTerms W F fees fun g => F.E ^ g := by
    have list : ∀ (l : List Point) (f : Point → Nat), (l.rec 0 fun i _ s => Nat.add (f i) s : Nat) = nsum l f := by
      intro l f
      induction l with
      | nil => rfl
      | cons a l ih => exact congrArg (f a + ·) ih
    rw [stepNumber, list, stepTerms]
    refine nsum_congr fun δ _ => ?_
    show feeOf fees δ * (1 <<< _ + 1 <<< _) = _
    rw [Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.one_mul, Nat.one_mul, Frame.E, Nat.pow_mul, Nat.pow_mul]
  have few' : stepTerms W F fees (fun _ => 1) < F.E := by
    refine Nat.lt_of_le_of_lt (Nat.le_of_eq ?_) few
    rw [← nsum_mul]; exact nsum_congr fun δ _ => Nat.mul_comm _ _
  have none : (stepTerms W F fees fun g => if F.len W * F.m ≤ g then 1 else 0) = 0 := nsum_zero fun δ _ => by
    have (k : Int) := pos_lt (len := F.len W) m₀ k (i := W.top - W.kind δ) (by omega)
    show feeOf fees δ * ((if _ ≤ _ then 1 else 0) + if _ ≤ _ then 1 else 0) = 0
    rw [if_neg (Nat.not_le.2 (this _)), if_neg (Nat.not_le.2 (this _))]; exact Nat.mul_zero _
  rw [number]
  exact Over.of_sum (stepTerms_adds fees) few' none ((stepTerms_adds fees).lt few' none n₀)
end Memory
end LerProof
