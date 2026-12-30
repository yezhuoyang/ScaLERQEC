import LerProof.EveryCurve
import LerProof.EveryUnion
/-!
# All ways from side to side

`matching` differs only if a way from side to side has free steps that weigh at most as much as the errors on it.  `memory_curve` bounds how likely that is by a sum over such ways, and here
the same sum is stated for itself (`wholes_le`): the lower end with other errors subtracts it.
-/
namespace LerProof.Memory
open DecoderProof

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

variable {W : Weights} {d r : Nat}

private theorem load_le {F : List Nat} {g : Nat} (h : g ≤ (heavy W d r).len F) : g + nsum F (spare W d r) ≤ F.length * W.top := by
  refine Nat.le_trans (Nat.add_le_add_right h _) (Nat.le_of_eq ?_)
  clear h
  induction F with
  | nil => simp [Net.len]
  | cons i F ih =>
    have : (heavy W d r).w i ≤ W.top := weight_le _
    rw [Net.len, nsum_cons, List.length_cons, Nat.add_mul, Nat.one_mul, ← ih, spare]; omega

/-- Each way that is listed has an error. -/
theorem starts_some {N : Net} {α : Type} (S : Ways N α) (n : Nat) : ∀ w ∈ S.starts n, w.1 ≠ [] := by
  intro w hw
  unfold Ways.starts at hw
  rcases List.mem_append.1 hw with h | h
  · obtain ⟨s, -, h⟩ := List.mem_flatMap.1 h
    obtain ⟨w', -, rfl⟩ := List.mem_map.1 h
    exact List.cons_ne_nil _ _
  · obtain ⟨Q, -, h⟩ := List.mem_flatMap.1 h
    obtain ⟨s, -, h⟩ := List.mem_flatMap.1 h
    obtain ⟨w', -, rfl⟩ := List.mem_map.1 h
    exact List.cons_ne_nil _ _

/-- **The ways from side to side**, for the price `p * price` of each edge. -/
theorem wholes_le {E : Reach} {p₀ : Rat} {as : List Rat} (H : Counted W d E (Curve E.errors ((d + 1) / 2) (((E.den : Rat) / E.num) ^ W.top) p₀ as) = true) (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d)
    {p : Rat} (pos : 0 < p) (small : p ≤ p₀) :
    rsum (LerProof.Curve.wholes (sides W d r good odd hd)) (wgt fun i => p * price d r i) ≤ (r + 1) * (p ^ ((d + 1) / 2) * poly as p) := by
  let S := sides W d r good odd hd
  obtain ⟨l, hl⟩ : ∃ l, l = S.starts (heavy W d r).m := ⟨_, rfl⟩
  have some : ∀ w ∈ l, w.1 ≠ [] := hl ▸ starts_some S _
  have p₁ := Rat.le_of_lt pos
  obtain ⟨K, hK⟩ : ∃ K, ∀ w ∈ l, w.1.length ≤ K := by
    clear hl some
    induction l with
    | nil => exact ⟨0, nofun⟩
    | cons w l ih =>
      obtain ⟨K, h⟩ := ih
      exact ⟨K + w.1.length, fun w' hw => by
        rcases List.mem_cons.1 hw with rfl | hw
        · omega
        · have := h w' hw; omega⟩
  have q₀ : 0 ≤ p / 15 := by rw [Rat.div_def]; exact Rat.mul_nonneg p₁ (by decide +kernel)
  have scaled : ∀ F, wgt (fun i => p * price d r i) F = (p / 15) ^ F.length * wgt (units d r) F := fun F => by
    rw [← wgt_scaled]; congr 1; funext i; rw [units, Rat.div_def]; grind
  let term (w : List Nat × Nat) (n : Nat) : Rat := (p / 15) ^ (n + 1) * carries W d r (upto ((n + 1) * W.top)) (n + 1) 0 w
  have term₀ : ∀ w n, 0 ≤ term w n := fun w n => Rat.mul_nonneg (Rat.pow_nonneg q₀) (carries_nonneg (upto_nonneg _) ..)
  have first : rsum (LerProof.Curve.wholes S) (wgt fun i => p * price d r i) ≤ rsum l fun w => rsum (List.range K) (term w) := by
    unfold LerProof.Curve.wholes
    rw [← hl, rsum_map]
    clear hl
    induction l with
    | nil => exact Rat.le_refl
    | cons w l ih =>
      have := ih (fun w' hw => some w' (List.mem_cons_of_mem _ hw)) fun w' hw => hK w' (List.mem_cons_of_mem _ hw)
      have pos : 0 ≤ rsum (List.range K) (term w) := rsum_nonneg fun n _ => term₀ w n
      rw [List.filter_cons, rsum_cons]
      split
      · next c =>
        have h := of_decide_eq_true c
        have len : w.1.length = w.1.length - 1 + 1 := by
          have := List.length_pos_iff.2 (some w List.mem_cons_self); omega
        have mem : w.1.length - 1 ∈ List.range K := List.mem_range.2 (by have := hK w List.mem_cons_self; omega)
        obtain ⟨a, b, e⟩ := List.append_of_mem mem
        have rest : ∀ l : List Nat, 0 ≤ rsum l (term w) := fun l => rsum_nonneg fun n _ => term₀ w n
        have one : wgt (fun i => p * price d r i) w.1 = term w (w.1.length - 1) := by
          simp only [term, carries]
          rw [if_pos len, upto, if_pos (by rw [← len, Nat.zero_add]; exact load_le h), Rat.mul_one, scaled, ← len]
        have := rest a; have := rest b
        rw [rsum_cons, e, rsum_append, rsum_cons, one]
        grind
      · grind
  have second : (rsum l fun w => rsum (List.range K) (term w)) ≤ (r + 1) * rsum (List.range K) fun n => (p / 15) ^ (n + 1) * crossing W d (d + r) (upto ((n + 1) * W.top)) n := by
    rw [rsum_comm, ← rsum_mul]
    refine rsum_le fun n _ => ?_
    have := Rat.mul_le_mul_of_nonneg_left (starts_ride (r := r) (upto_nonneg ((n + 1) * W.top)) good odd hd (Nat.le_refl _) n (heavy W d r).m) (Rat.pow_nonneg (n := n + 1) q₀)
    rw [rsum_mul, hl]
    refine Rat.le_trans this (le_of_same ?_)
    grind
  have r₀ : (0 : Rat) ≤ r + 1 := by have := Rat.natCast_nonneg (a := r); grind
  have sum := sum_numbers (curve_fits H pos small) odd hd p₁ Rat.le_refl (way := fun n => crossing W d (d + r) (upto ((n + 1) * W.top)) n) (fun n => crossing_nonneg (upto_nonneg _) n)
    (fun n => ⟨_, Rat.le_refl⟩) K
  have one : (p / p) ^ ((d + 1) / 2) = 1 := by rw [Rat.div_def, Rat.mul_inv_cancel _ (Rat.ne_of_gt pos), one_pow']
  rw [one, Rat.mul_one] at sum
  exact Rat.le_trans first (Rat.le_trans second (Rat.mul_le_mul_of_nonneg_left sum r₀))
end LerProof.Memory
