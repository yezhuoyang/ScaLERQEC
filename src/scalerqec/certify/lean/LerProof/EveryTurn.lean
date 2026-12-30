import LerProof.EveryRows
import LerProof.EveryTours
import LerProof.EveryCount
/-!
# One more error, seen from a place

`further` adds up the next error of an arc: a gap from `P` to a place `Q`, and then an error at `Q`.  Seen from `P` the places `Q` are displacements, and
in the middle of the memory all of them look the same.  So the sum is at most a sum over displacements and the six kinds of steps in both directions (`further_le`), for
every function `ψ` that knows a place only by the number `φ(l, a, b) = α l + β a + γ b`.

What a circuit has to meet: the edges are the steps of `EverySteps`, and a step of the kind `δ` between two checks has at most the probability `fee δ · x` (`Fees.inner`).
-/
namespace LerProof.Memory
open DecoderProof

variable {W : Weights} {d r : Nat}

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

/-- A gap weighs the same in both directions. -/
theorem Weights.gap_neg (x y z : Int) : W.gap (-x) (-y) (-z) = W.gap x y z := by
  unfold Weights.gap
  rw [Int.natAbs_neg]
  generalize W.lines = l
  induction l with
  | nil => rfl
  | cons s l ih =>
    rw [List.foldr_cons, List.foldr_cons, ih, Int.neg_neg, Int.neg_neg]
    congr 1
    rw [Nat.max_comm, show highest s.2 x y - s.1 * -z = highest s.2 x y + s.1 * z by grind, show highest s.2 (-x) (-y) + s.1 * -z = highest s.2 (-x) (-y) - s.1 * z by grind]

/-! ## Sums over places -/

/-- All places of a row, seen from one of them. -/
theorem times_back {A J b₀ : Nat} (hA : A ≤ J + 1) (hb : b₀ ≤ J) {h : Int → Rat} (h₀ : ∀ z, 0 ≤ h z) :
    rsum (List.range A) (fun b : Nat => h (b₀ - b)) ≤ rsum (List.range (2 * J + 1)) fun j : Nat => h (j - J) := by
  have := rsum_le_range (l := (List.range A).map fun b => b₀ + J - b) (n := 2 * J + 1) (f := fun j : Nat => h (j - J))
    (nodup_map List.nodup_range fun b hb b' hb' h => by have := List.mem_range.1 hb; have := List.mem_range.1 hb'; omega)
    (fun a ha => by obtain ⟨b, hb, rfl⟩ := List.mem_map.1 ha; omega) fun _ _ => h₀ _
  rw [rsum_map] at this
  refine Rat.le_trans (rsum_le fun b hb => ?_) this
  have := List.mem_range.1 hb
  rw [show ((b₀ : Int) - b) = ((b₀ + J - b : Nat) : Int) - J by omega]; exact Rat.le_refl

/-- Only the first `Z` layers in both directions, and the rest. -/
theorem layers_split {J Z : Nat} (hZ : Z ≤ J) {h : Int → Rat} : rsum (List.range (2 * J + 1)) (fun j : Nat => h (j - J)) =
    rsum (List.range (2 * Z + 1)) (fun j : Nat => h (j - Z)) + rsum (List.range (J - Z)) fun j : Nat => h (Z + 1 + j) + h (-(Z + 1 + j)) := by
  obtain ⟨n, rfl⟩ : ∃ n, J = Z + n := ⟨J - Z, by omega⟩
  rw [Nat.add_sub_cancel_left]
  induction n with
  | zero => rw [List.range_zero, rsum_nil, Rat.add_zero]; rfl
  | succ n ih =>
    have shift : rsum (List.range (2 * (Z + (n + 1)) + 1)) (fun j : Nat => h (j - (Z + (n + 1) : Nat))) =
        h (-(Z + 1 + n)) + (rsum (List.range (2 * (Z + n) + 1)) (fun j : Nat => h (j - (Z + n : Nat))) + h (Z + 1 + n)) := by
      rw [show 2 * (Z + (n + 1)) + 1 = (2 * (Z + n) + 1 + 1) + 1 by omega, List.range_succ_eq_map, rsum_cons, rsum_map, List.range_succ, rsum_append, rsum_cons, rsum_nil, Rat.add_zero]
      congr 1
      · congr 1; omega
      · congr 1
        · exact rsum_congr fun j _ => congrArg h (by omega)
        · congr 1; omega
    rw [shift, ih (by omega), List.range_succ (n := n), rsum_append, rsum_cons, rsum_nil, Rat.add_zero]
    generalize rsum (List.range (2 * Z + 1)) _ = a
    generalize rsum (List.range n) _ = b
    grind

/-- A check, not at a side. -/
def Inner (d r : Nat) (P : Point) : Prop := Here d r P ∧ 1 ≤ P.1 ∧ P.1 < d

instance (d r : Nat) (P : Point) : Decidable (Inner d r P) := by unfold Inner; infer_instance

/-- A sum over some members. -/
theorem rsum_where {β : Type} (l : List β) (p : β → Bool) (f : β → Rat) : rsum (l.filter p) f = rsum l fun a => if p a then f a else 0 := by
  induction l with
  | nil => rfl
  | cons a l ih => cases h : p a <;> simp [h, ih, Rat.zero_add]

/-- **All checks, seen from one of them.** -/
theorem box_back {P : Point} (hP : Inner d r P) (hd : 3 ≤ d) {f : Int → Int → Int → Rat} (f₀ : ∀ x y z, 0 ≤ f x y z) :
    rsum (box d (d + 1) (d + r + 1)) (fun Q => if 1 ≤ Q.1 ∧ 1 ≤ Q.2.1 ∧ Q.2.1 < d then f ((P.1 : Int) - Q.1) ((P.2.1 : Int) - Q.2.1) ((P.2.2 : Int) - Q.2.2) else 0) ≤
      rsum (List.range (2 * (d - 2) + 1)) fun x : Nat => rsum (List.range (2 * (d - 2) + 1)) fun y : Nat => rsum (List.range (2 * (d + r) + 1)) fun z : Nat =>
        f (x - (d - 2 : Nat)) (y - (d - 2 : Nat)) (z - (d + r : Nat)) := by
  obtain ⟨l, a, b⟩ := P
  simp only [Inner, Here] at hP
  obtain ⟨e, rfl⟩ : ∃ e, d = e + 2 := ⟨d - 2, by omega⟩
  rw [Nat.add_sub_cancel]
  have pos : ∀ {n : Nat} {g : Nat → Rat}, (∀ i, 0 ≤ g i) → 0 ≤ rsum (List.range n) g := fun h => rsum_nonneg fun i _ => h i
  rw [box, rsum_flatMap]
  -- the levels
  have levels := times_back (A := e + 1) (J := e) (b₀ := l - 1) (Nat.le_refl _) (by omega)
    (h := fun x => rsum (List.range (2 * e + 1)) fun y : Nat => rsum (List.range (2 * (e + 2 + r) + 1)) fun z : Nat => f x (y - e) (z - (e + 2 + r : Nat)))
    fun _ => pos fun _ => pos fun _ => f₀ ..
  refine Rat.le_trans ?_ levels
  rw [show e + 2 = (e + 1) + 1 by omega, List.range_succ_eq_map, rsum_cons, rsum_map Nat.succ]
  have none : rsum ((List.range (e + 1 + 1 + 1)).flatMap fun a => (List.range (e + 1 + 1 + r + 1)).map fun b => ((0, a, b) : Point)) (fun Q : Point => if 1 ≤ Q.1 ∧ 1 ≤ Q.2.1 ∧ Q.2.1 < e + 1 + 1 then f (((l, a, b) : Point).1 - Q.1) (((l, a, b) : Point).2.1 - Q.2.1) (((l, a, b) : Point).2.2 - Q.2.2) else 0) = 0 := by
    rw [rsum_congr (g := fun _ => 0) fun Q hQ => ?_, rsum_zero]
    obtain ⟨_, _, hQ⟩ := List.mem_flatMap.1 hQ
    obtain ⟨_, _, rfl⟩ := List.mem_map.1 hQ
    exact if_neg (by simp)
  rw [none, Rat.zero_add]
  refine rsum_le fun x _ => ?_
  rw [rsum_flatMap]
  -- the columns
  have columns := times_back (A := e + 1) (J := e) (b₀ := a - 1) (Nat.le_refl _) (by omega)
    (h := fun y => rsum (List.range (2 * (e + 2 + r) + 1)) fun z : Nat => f (((l - 1 : Nat) : Int) - x) y (z - (e + 2 + r : Nat))) fun _ => pos fun _ => f₀ ..
  refine Rat.le_trans ?_ columns
  rw [List.range_succ, rsum_append, rsum_cons, rsum_nil, Rat.add_zero, List.range_succ_eq_map, rsum_cons, rsum_map Nat.succ]
  have zero : rsum ((List.range (e + 1 + 1 + r + 1)).map fun b => ((x.succ, 0, b) : Point)) (fun Q : Point => if 1 ≤ Q.1 ∧ 1 ≤ Q.2.1 ∧ Q.2.1 < e + 1 + 1 then f (((l, a, b) : Point).1 - Q.1) (((l, a, b) : Point).2.1 - Q.2.1) (((l, a, b) : Point).2.2 - Q.2.2) else 0) = 0 := by
    rw [rsum_congr (g := fun _ => 0) fun Q hQ => ?_, rsum_zero]
    obtain ⟨_, _, rfl⟩ := List.mem_map.1 hQ
    exact if_neg (by simp)
  have last : rsum ((List.range (e + 1 + 1 + r + 1)).map fun b => ((x.succ, e + 2, b) : Point)) (fun Q : Point => if 1 ≤ Q.1 ∧ 1 ≤ Q.2.1 ∧ Q.2.1 < e + 1 + 1 then f (((l, a, b) : Point).1 - Q.1) (((l, a, b) : Point).2.1 - Q.2.1) (((l, a, b) : Point).2.2 - Q.2.2) else 0) = 0 := by
    rw [rsum_congr (g := fun _ => 0) fun Q hQ => ?_, rsum_zero]
    obtain ⟨_, _, rfl⟩ := List.mem_map.1 hQ
    exact if_neg (by simp)
  rw [zero, last, Rat.zero_add, Rat.add_zero]
  refine rsum_le fun y hy => ?_
  have := List.mem_range.1 hy
  rw [rsum_map]
  -- the layers
  refine Rat.le_trans (rsum_le fun z _ => ?_) (times_back (A := e + 1 + 1 + r + 1) (J := e + 2 + r) (b₀ := b) (by omega) (by omega) (h := fun z => f (((l - 1 : Nat) : Int) - x) (((a - 1 : Nat) : Int) - y) z) fun _ => f₀ ..)
  rw [if_pos (by simp only; omega)]
  simp only
  rw [show (l : Int) - (x.succ : Nat) = ((l - 1 : Nat) : Int) - x by omega, show (a : Int) - (y.succ : Nat) = ((a - 1 : Nat) : Int) - y by omega]
  exact Rat.le_refl

/-! ## The errors at a place -/

/-- The number of a place, as a linear function. -/
def phi (α β γ : Nat) (P : Point) : Int := α * P.1 + β * P.2.1 + γ * P.2.2

/-- The price of each kind of steps, in the order of `kinds`. -/
def feeOf (fees : List Nat) (δ : Point) : Nat := fees.getD (kinds.idxOf δ) 0

/-- **What a circuit has to meet**: a step of the kind `δ` between two checks has at most the probability `fee δ · x`. -/
structure Fees (d r : Nat) (q : Nat → Rat) (fees : List Nat) (x : Rat) : Prop where
  nonneg : ∀ i, 0 ≤ q i
  unit : 0 ≤ x
  inner : ∀ P, ∀ δ ∈ kinds, (P, shift P δ) ∈ steps d r → 1 ≤ P.1 → (shift P δ).1 < d → q (index d r (P, shift P δ)) ≤ feeOf fees δ * x

private theorem phi_shift (α β γ : Nat) (P δ : Point) : phi α β γ (shift P δ) = phi α β γ P + phi α β γ δ := by
  simp only [phi, shift]; push_cast; grind

/-- All errors at a check that do not lead to a side. -/
theorem around_kinds (odd : d % 2 = 1) {q : Nat → Rat} {fees : List Nat} {x : Rat} (hq : Fees d r q fees x) {α β γ : Nat} {ψ : Int → Nat → Rat} (ψ₀ : ∀ k w, 0 ≤ ψ k w) (Q : Point) :
    rsum (around d r Q) (fun s => s.2.elim 0 fun R => q s.1 * ψ (phi α β γ R) ((heavy W d r).w s.1)) ≤
      if Inner d r Q then x * rsum kinds fun δ => feeOf fees δ * (ψ (phi α β γ Q + phi α β γ δ) (W.kind δ) + ψ (phi α β γ Q - phi α β γ δ) (W.kind δ)) else 0 := by
  have pos : ∀ (δ : Point) (k : Int), 0 ≤ (feeOf fees δ : Rat) * x * ψ k (W.kind δ) := fun δ k => Rat.mul_nonneg (Rat.mul_nonneg Rat.natCast_nonneg hq.unit) (ψ₀ _ _)
  split
  · next hQ =>
    rw [← rsum_mul, around, rsum_flatMap]
    refine rsum_le fun δ hδ => ?_
    rw [rsum_append, show x * ((feeOf fees δ : Rat) * (ψ (phi α β γ Q + phi α β γ δ) (W.kind δ) + ψ (phi α β γ Q - phi α β γ δ) (W.kind δ))) =
      feeOf fees δ * x * ψ (phi α β γ Q + phi α β γ δ) (W.kind δ) + feeOf fees δ * x * ψ (phi α β γ Q - phi α β γ δ) (W.kind δ) by grind]
    refine add_le (option_le (fun h => ?_) (pos _ _)) (option_le (fun h => ?_) (pos _ _))
    · simp only
      split
      · exact pos _ _
      · next far =>
        obtain ⟨-, -, -, -, h₂, -⟩ := (mem_steps odd).1 h.1
        have low : (shift Q δ).1 < d := Nat.lt_of_le_of_ne h₂.1 far
        simp only [Option.elim_some]
        rw [phi_shift, heavy_w h.1, weight_shift, Weights.heft, if_neg (by have : (shift Q δ).1 = Q.1 + δ.1 := rfl; omega)]
        exact Rat.mul_le_mul_of_nonneg_right (hq.inner Q δ hδ h.1 h.2 low) (ψ₀ _ _)
    · have back := shift_before odd hδ h.1 (.inl h.2.1)
      have weigh := weight_shift (W := W) (d := d) (before Q δ) δ
      have price := hq.inner (before Q δ) δ hδ (by rw [back]; exact h.1) h.2.1 (by rw [back]; exact h.2.2)
      have place := phi_shift α β γ (before Q δ) δ
      rw [back] at weigh price place
      simp only [Option.elim_some]
      have same : (before Q δ).1 + δ.1 = Q.1 := congrArg Prod.fst back
      rw [heavy_w h.1, weigh, Weights.heft, if_neg (by have := h.2; omega), show phi α β γ Q - phi α β γ δ = phi α β γ (before Q δ) by omega]
      exact Rat.mul_le_mul_of_nonneg_right price (ψ₀ _ _)
  · next hQ =>
    have none : ∀ s ∈ around d r Q, False := fun s hs => by
      obtain ⟨δ, hδ, hs⟩ := List.mem_flatMap.1 hs
      refine hQ ?_
      rcases List.mem_append.1 hs with hs | hs
      · split at hs
        · next h =>
          obtain ⟨-, -, -, h₁, -, low, -⟩ := (mem_steps odd).1 h.1
          exact ⟨h₁, h.2, low⟩
        · cases hs
      · split at hs
        · next h =>
          have back := shift_before odd hδ h.1 (.inl h.2.1)
          obtain ⟨-, -, -, -, h₂, -⟩ := (mem_steps odd).1 h.1
          exact ⟨h₂, by have : (before Q δ).1 + δ.1 = Q.1 := congrArg Prod.fst back; omega, h.2.2⟩
        · cases hs
    match e : around d r Q with
    | [] => exact Rat.le_refl
    | s :: _ => exact (none s (e ▸ List.mem_cons_self)).elim

/-- **One more error, seen from `P`**, for all errors that do not lead to a side. -/
theorem further_le (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) {q : Nat → Rat} {fees : List Nat} {x : Rat} (hq : Fees d r q fees x) {α β γ : Nat} {ψ : Int → Int → Rat}
    (ψ₀ : ∀ k m, 0 ≤ ψ k m) {P : Point} (hP : Inner d r P) (ρ : Nat) (m : Int) :
    rsum (((sides W d r good odd hd).board.filter fun Q => decide (ρ ≤ (sides W d r good odd hd).gap P Q))) (fun Q => rsum ((sides W d r good odd hd).steps Q) fun s =>
        s.2.elim 0 fun R => q s.1 * ψ (phi α β γ R) (m - (((sides W d r good odd hd).gap P Q : Int) - (heavy W d r).w s.1))) ≤
      rsum (List.range (2 * (d - 2) + 1)) fun i : Nat => rsum (List.range (2 * (d - 2) + 1)) fun j : Nat => rsum (List.range (2 * (d + r) + 1)) fun k : Nat =>
        let X : Int := i - (d - 2 : Nat); let Y : Int := j - (d - 2 : Nat); let Z : Int := k - (d + r : Nat)
        if ρ ≤ W.gap X Y Z then x * rsum kinds fun δ => feeOf fees δ *
          (ψ (phi α β γ P - (α * X + β * Y + γ * Z) + phi α β γ δ) (m - W.gap X Y Z + W.kind δ) + ψ (phi α β γ P - (α * X + β * Y + γ * Z) - phi α β γ δ) (m - W.gap X Y Z + W.kind δ)) else 0 := by
  let g : Int → Int → Int → Rat := fun X Y Z => if ρ ≤ W.gap X Y Z then x * rsum kinds fun δ => feeOf fees δ *
    (ψ (phi α β γ P - (α * X + β * Y + γ * Z) + phi α β γ δ) (m - W.gap X Y Z + W.kind δ) + ψ (phi α β γ P - (α * X + β * Y + γ * Z) - phi α β γ δ) (m - W.gap X Y Z + W.kind δ)) else 0
  have g₀ : ∀ X Y Z, 0 ≤ g X Y Z := fun X Y Z => by
    simp only [g]; split
    · exact Rat.mul_nonneg hq.unit (rsum_nonneg fun δ _ => Rat.mul_nonneg Rat.natCast_nonneg (Rat.add_nonneg (ψ₀ ..) (ψ₀ ..)))
    · exact Rat.le_refl
  refine Rat.le_trans ?_ (box_back hP hd (f := g) g₀)
  rw [rsum_where]
  refine rsum_le fun Q hQ => ?_
  have gaps : (sides W d r good odd hd).gap P Q = W.gap ((P.1 : Int) - Q.1) ((P.2.1 : Int) - Q.2.1) ((P.2.2 : Int) - Q.2.2) := by
    show W.gap _ _ _ = _
    rw [show ((Q.1 : Int) - P.1) = -(P.1 - Q.1) by omega, show ((Q.2.1 : Int) - P.2.1) = -(P.2.1 - Q.2.1) by omega, show ((Q.2.2 : Int) - P.2.2) = -(P.2.2 - Q.2.2) by omega, Weights.gap_neg]
  simp only [decide_eq_true_eq, gaps]
  have inner : 0 ≤ (if 1 ≤ Q.1 ∧ 1 ≤ Q.2.1 ∧ Q.2.1 < d then g ((P.1 : Int) - Q.1) ((P.2.1 : Int) - Q.2.1) ((P.2.2 : Int) - Q.2.2) else 0) := by
    split; exact g₀ ..; exact Rat.le_refl
  split
  · next far =>
    refine Rat.le_trans (around_kinds (W := W) odd hq (α := α) (β := β) (γ := γ) (ψ := fun k w => ψ k (m - ((W.gap ((P.1 : Int) - Q.1) ((P.2.1 : Int) - Q.2.1) ((P.2.2 : Int) - Q.2.2) : Int) - w))) (fun _ _ => ψ₀ ..) Q) ?_
    split
    · next h =>
      rw [if_pos (by simp only [Inner, Here] at h; omega)]
      simp only [g, if_pos far]
      refine le_of_same (congrArg (x * ·) (rsum_congr fun δ _ => ?_))
      have place : phi α β γ P - (α * ((P.1 : Int) - Q.1) + β * ((P.2.1 : Int) - Q.2.1) + γ * ((P.2.2 : Int) - Q.2.2)) = phi α β γ Q := by simp only [phi]; grind
      have less (a b c : Int) : a - (b - c) = a - b + c := by omega
      rw [place, less]
    · exact inner
  · exact inner
end LerProof.Memory
