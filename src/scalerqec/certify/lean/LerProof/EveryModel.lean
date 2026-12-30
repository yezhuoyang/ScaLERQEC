import LerProof.EveryPrices
/-!
# A memory with a noise model of your own: one bound for every distance

`memory_matching_at` and `memory_lightest_at` are about the noise SD6.  Here the same is proved for the rates `N : Rates`, for errors of strength `p = a / b`:

* `N.side` is the price of all steps from one place to a side, `N.level` of all steps on a level, and `N.ahead` and `N.inner` of all steps to the next level and back,
* `Rates.Gains N x μ p₀ K` are a few inequalities between fractions, which the kernel checks at once.

`memory_matching_of` is about the program `matching`, and `memory_lightest_of` about every decoder that answers with a lightest set of edges.
-/
namespace LerProof
open DecoderProof
namespace Rates
variable (N : Rates)

/-- The price of a step to an earlier layer, wherever it is. -/
def late (near far : Prop) [Decidable near] [Decidable far] : Nat := max (N.back near far True) (N.back near far False)
/-- The price of a check in two layers, wherever it is. -/
def held : Nat := max (N.twice True) (N.twice False)
/-- The price of all steps from a place to the next level. -/
def onward (near far : Prop) [Decidable near] [Decidable far] : Nat := N.aslant near far + (N.along near far + (N.late near far + N.forth near far))

/-- All steps from the near side to a place. -/
def side : Nat := N.onward True False
/-- All steps from a place to the next level, away from the sides. -/
def inner : Nat := N.onward False False
/-- All steps from a place to the next level, which can be the far side. -/
def ahead : Nat := max N.inner (N.onward False True)
/-- All steps from a place on its level. -/
def level : Nat := 2 * N.held + 4 * N.one

/-- The two inequalities of `Closes` with the prices of these rates. -/
abbrev Gains (x μ p₀ K : Rat) : Prop :=
  Closes x μ p₀ (N.side / N.unit) (N.ahead / N.unit * μ + N.level / N.unit + N.inner / N.unit * μ⁻¹) K

/-! ## The strength of the noise is a factor of the prices -/

section
variable {N : Rates} {a b : Nat}

private theorem one_times : (N.times a b).one = N.one * a := by simp only [one, times, Nat.mul_assoc]
private theorem still_times : (N.times a b).still = N.still * a := by simp only [still, times, Nat.mul_assoc]
private theorem rest_times : (N.times a b).rest = N.rest * a := by
  have sum (l : List Nat) : (l.map (· * a)).sum = l.sum * a := by
    induction l with
    | nil => exact (Nat.zero_mul a).symm
    | cons x l ih => rw [List.map_cons, List.sum_cons, List.sum_cons, ih, Nat.add_mul]
  simp only [rest, times, sum, Nat.mul_assoc]
private theorem spread_times : (N.times a b).spread = N.spread * a := by
  simp only [spread, one_times, still_times, ← Nat.mul_assoc, Nat.mul_max_mul_right]
private theorem reset_times : (N.times a b).reset = N.reset * a := rfl
private theorem measure_times : (N.times a b).measure = N.measure * a := rfl

private theorem ite_times {c : Prop} [Decidable c] {x y : Nat} : (if c then x * a else y * a) = (if c then x else y) * a := by split <;> rfl

theorem price_times (d : Nat) (e : Point × Point) : (N.times a b).price d e = N.price d e * a := by
  have zero : 0 = 0 * a := (Nat.zero_mul a).symm
  have none {c : Prop} [Decidable c] {x : Nat} : (if c then 0 else x * a) = (if c then 0 else x) * a := by split <;> simp only [Nat.zero_mul]
  simp only [price, twice, aslant, along, back, forth, one_times, still_times, rest_times, spread_times, reset_times, measure_times, none, ← Nat.mul_assoc, ite_times,
    ← Nat.add_mul, Nat.mul_max_mul_right]
end

/-! ## Prices away from the sides -/

section
variable {N : Rates} {near far near' far' miss : Prop} [Decidable near] [Decidable far] [Decidable near'] [Decidable far'] [Decidable miss]

private theorem back_le : N.back near far miss ≤ N.late near far := by
  unfold late
  by_cases h : miss
  · refine Nat.le_trans (Nat.le_of_eq ?_) (Nat.le_max_left _ _); simp only [back, h, if_true]
  · refine Nat.le_trans (Nat.le_of_eq ?_) (Nat.le_max_right _ _); simp only [back, h, if_false]

private theorem twice_le : N.twice miss ≤ N.held := by
  unfold held
  by_cases h : miss
  · refine Nat.le_trans (Nat.le_of_eq ?_) (Nat.le_max_left _ _); simp only [twice, h, if_true]
  · refine Nat.le_trans (Nat.le_of_eq ?_) (Nat.le_max_right _ _); simp only [twice, h, if_false]

private theorem aslant_of (h : near ↔ near') (h' : far ↔ far') : N.aslant near far = N.aslant near' far' := by unfold aslant; simp only [h, h']
private theorem along_of (h : near ↔ near') (h' : far ↔ far') : N.along near far = N.along near' far' := by unfold along; simp only [h, h']
private theorem forth_of (h : near ↔ near') (h' : far ↔ far') : N.forth near far = N.forth near' far' := by unfold forth; simp only [h, h']
private theorem late_of (h : near ↔ near') (h' : far ↔ far') : N.late near far = N.late near' far' := by unfold late back; simp only [h, h']

/-- The prices of the six steps that begin at `P`. -/
theorem price_from (d : Nat) (P : Point) (near : P.1 = 0 ↔ near') (far : P.1 + 1 = d ↔ far') :
    N.price d (P, Memory.shift P (1, 0, 0)) ≤ N.aslant near' far' ∧ N.price d (P, Memory.shift P (1, 1, 1)) ≤ N.along near' far' ∧
    N.price d (P, Memory.shift P (1, 1, 0)) ≤ N.late near' far' ∧ N.price d (P, Memory.shift P (1, 0, 1)) ≤ N.forth near' far' ∧
    N.price d (P, Memory.shift P (0, 0, 1)) ≤ N.held ∧ N.price d (P, Memory.shift P (0, 1, 0)) ≤ 2 * N.one := by
  have up (n : Nat) : ¬ n = n + 1 := Nat.ne_of_lt (Nat.lt_succ_self n)
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> simp only [price, Memory.shift, Nat.add_zero, up, if_true, if_false]
  · exact Nat.le_of_eq (aslant_of near far)
  · exact Nat.le_of_eq (along_of near far)
  · exact Nat.le_trans back_le (Nat.le_of_eq (late_of near far))
  · exact Nat.le_of_eq (forth_of near far)
  · exact twice_le
  · exact Nat.le_refl _
end
end Rates

namespace Memory
variable {N : Rates} {d r : Nat}

variable (N d r) in
/-- How likely the errors of the steps are, as multiples of `p`. -/
def cost (i : Nat) : Rat := (if i < (steps d r).length then N.price d ((steps d r).getD i default) else 0 : Nat) / N.unit

theorem cost_index {e : Point × Point} (h : e ∈ steps d r) : cost N d r (index d r e) = (N.price d e : Nat) / N.unit := by
  have := List.idxOf_lt_length_of_mem h
  have at_index : (steps d r).getD (index d r e) default = e := by
    rw [index, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem this]
    exact eq_of_beq (List.findIdx_getElem (p := (· == e)) (w := this))
  rw [cost, index, if_pos this, ← index, at_index]

section
variable (u₀ : 0 < N.unit)
include u₀

private theorem over_le {c c' : Nat} (h : c ≤ c') : (c : Rat) / N.unit ≤ c' / N.unit := by
  have h : (c : Rat) ≤ c' := by exact_mod_cast h
  rw [Rat.div_def, Rat.div_def]
  exact Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.inv_pos.2 (by exact_mod_cast u₀)))

private theorem over_nonneg (c : Nat) : 0 ≤ (c : Rat) / N.unit := by
  have := over_le u₀ (Nat.zero_le c)
  rwa [show ((0 : Nat) : Rat) / N.unit = 0 by rw [Rat.div_def]; exact Rat.zero_mul _] at this

variable {μ ν : Rat} (inv : μ * ν = 1) (μ₀ : 0 ≤ μ) (ν₀ : 0 ≤ ν) (P : Point)
include inv μ₀ ν₀

/-- One kind of steps at a check: `c` for the step that begins here, and `c'` for the step that ends here. -/
private theorem kind_cost (odd : d % 2 = 1) {δ : Point} (hδ : δ ∈ kinds) (c c' : Nat) (hc : 1 ≤ P.1 → N.price d (P, shift P δ) ≤ c)
    (hc' : 1 ≤ (before P δ).1 → P.1 < d → shift (before P δ) δ = P → N.price d (before P δ, P) ≤ c') :
    rsum ((if (P, shift P δ) ∈ steps d r ∧ 1 ≤ P.1 then
      [(index d r (P, shift P δ), if (shift P δ).1 = d then none else some (shift P δ))] else []) ++
      if (before P δ, P) ∈ steps d r ∧ 1 ≤ (before P δ).1 ∧ P.1 < d then [(index d r (before P δ, P), some (before P δ))] else [])
      (fun s : Nat × Option Point => cost N d r s.1 * μ ^ (s.2.elim d (·.1))) ≤ (c / N.unit * μ ^ δ.1 + c' / N.unit * ν ^ δ.1) * μ ^ P.1 := by
  rw [rsum_append, Rat.add_mul]
  refine add_le ?_ ?_
  · have M : 0 ≤ μ ^ δ.1 * μ ^ P.1 := Rat.mul_nonneg (Rat.pow_nonneg μ₀) (Rat.pow_nonneg μ₀)
    rw [Rat.mul_assoc]
    refine option_le (fun h => ?_) (Rat.mul_nonneg (over_nonneg u₀ c) M)
    have level : (if (shift P δ).1 = d then none else some (shift P δ)).elim d (·.1) = δ.1 + P.1 := by
      split
      · next far => exact far.symm.trans (Nat.add_comm _ _)
      · exact Nat.add_comm _ _
    simp only [level]
    rw [cost_index h.1, pow_add]
    exact Rat.mul_le_mul_of_nonneg_right (over_le u₀ (hc h.2)) M
  · have M : 0 ≤ ν ^ δ.1 * μ ^ P.1 := Rat.mul_nonneg (Rat.pow_nonneg ν₀) (Rat.pow_nonneg μ₀)
    rw [Rat.mul_assoc]
    refine option_le (fun h => ?_) (Rat.mul_nonneg (over_nonneg u₀ c') M)
    have back := shift_before odd hδ h.1 (.inl h.2.1)
    have level : μ ^ (before P δ).1 = ν ^ δ.1 * μ ^ P.1 := by
      have a : P.1 = δ.1 + (before P δ).1 := (congrArg Prod.fst back).symm.trans (Nat.add_comm _ _)
      rw [a, pow_add, ← Rat.mul_assoc, ← mul_pow, Rat.mul_comm ν, inv, one_pow', Rat.one_mul]
    simp only [Option.elim_some, level]
    rw [cost_index h.1]
    exact Rat.mul_le_mul_of_nonneg_right (over_le u₀ (hc' h.2.1 h.2.2 back)) M

/-- **All steps at a check**, each with `μ ^ level` of its other end. -/
theorem around_cost (odd : d % 2 = 1) :
    rsum (around d r P) (fun s => cost N d r s.1 * μ ^ (s.2.elim d (·.1))) ≤
      (N.ahead / N.unit * μ + N.level / N.unit + N.inner / N.unit * ν) * μ ^ P.1 := by
  have M : 0 ≤ μ ^ P.1 := Rat.pow_nonneg μ₀
  -- the steps that end here begin on a level that is not next to the far side, and not on the near side
  have down {δ : Point} (hδ : δ ∈ kinds) {c : Nat} (h : ∀ Q : Point, 1 ≤ Q.1 → Q.1 + δ.1 < d → N.price d (Q, shift Q δ) ≤ c) :
      1 ≤ (before P δ).1 → P.1 < d → shift (before P δ) δ = P → N.price d (before P δ, P) ≤ c := fun pos low back => by
    have := h (before P δ) pos (by have := congrArg Prod.fst back; simp only [shift] at this; omega)
    rwa [back] at this
  have ends (Q : Point) (pos : 1 ≤ Q.1) (low : Q.1 + 1 < d) := Rates.price_from (N := N) (near' := False) (far' := False) d Q (by simp; omega) (by simp; omega)
  have flat (Q : Point) := Rates.price_from (N := N) d Q (near' := Q.1 = 0) (far' := Q.1 + 1 = d) Iff.rfl Iff.rfl
  have all {far : Prop} [Decidable far] (hfar : P.1 + 1 = d ↔ far) :
      rsum (around d r P) (fun s => cost N d r s.1 * μ ^ (s.2.elim d (·.1))) ≤
        (N.onward False far / N.unit * μ + N.level / N.unit + N.inner / N.unit * ν) * μ ^ P.1 := by
    have u (pos : 1 ≤ P.1) := Rates.price_from (N := N) (near' := False) (far' := far) d P (by simp; omega) hfar
    simp only [around, kinds, List.flatMap_cons, List.flatMap_nil, List.append_nil]
    simp only [rsum_append (α := Nat × Option Point) (_ ++ _)]
    refine Rat.le_trans (add_le (kind_cost u₀ inv μ₀ ν₀ P (δ := (1, 0, 0)) odd (by decide) _ _ (fun p => (u p).1) (down (by decide) fun Q p l => (ends Q p l).1))
      (add_le (kind_cost u₀ inv μ₀ ν₀ P (δ := (1, 1, 1)) odd (by decide) _ _ (fun p => (u p).2.1) (down (by decide) fun Q p l => (ends Q p l).2.1))
      (add_le (kind_cost u₀ inv μ₀ ν₀ P (δ := (1, 1, 0)) odd (by decide) _ _ (fun p => (u p).2.2.1) (down (by decide) fun Q p l => (ends Q p l).2.2.1))
      (add_le (kind_cost u₀ inv μ₀ ν₀ P (δ := (1, 0, 1)) odd (by decide) _ _ (fun p => (u p).2.2.2.1) (down (by decide) fun Q p l => (ends Q p l).2.2.2.1))
      (add_le (kind_cost u₀ inv μ₀ ν₀ P (δ := (0, 0, 1)) odd (by decide) _ _ (fun _ => (flat P).2.2.2.2.1) (down (by decide) fun Q _ _ => (flat Q).2.2.2.2.1))
      (kind_cost u₀ inv μ₀ ν₀ P (δ := (0, 1, 0)) odd (by decide) _ _ (fun _ => (flat P).2.2.2.2.2) (down (by decide) fun Q _ _ => (flat Q).2.2.2.2.2))))))) ?_
    simp only [← Rat.add_mul]
    refine Rat.mul_le_mul_of_nonneg_right ?_ M
    simp only [Rates.inner, Rates.onward, Rates.level, Rat.natCast_add, Rat.natCast_mul, Rat.natCast_ofNat, Rat.pow_zero, Rat.pow_succ, Rat.one_mul, Rat.mul_one]
    grind
  refine Rat.le_trans (all Iff.rfl) (Rat.mul_le_mul_of_nonneg_right ?_ M)
  have most : N.onward False (P.1 + 1 = d) ≤ N.ahead := by
    by_cases h : P.1 + 1 = d
    · refine Nat.le_trans (Nat.le_of_eq ?_) (Nat.le_max_right _ _); simp only [h]
    · refine Nat.le_trans (Nat.le_of_eq ?_) (Nat.le_max_left _ _); simp only [h, Rates.inner]
  have := Rat.mul_le_mul_of_nonneg_right (over_le u₀ most) μ₀
  grind

omit inv μ₀ ν₀ in
/-- The steps from the near side, for each check on level 1. -/
theorem first_cost (odd : d % 2 = 1) (hd : 2 ≤ d) : rsum (first d r) (fun s => cost N d r s.1) ≤ ((r + 1) * (d / 2 + 1) : Nat) * (N.side / N.unit) := by
  rw [first, rsum_flatMap]
  have len : (grid d r 1 1).length = (r + 1) * (d / 2 + 1) := by simp [grid, List.length_flatMap, List.map_const', List.sum_replicate_nat]
  rw [← len]
  refine rsum_le_length fun Q hQ => ?_
  have one : Q.1 = 1 := by
    simp only [grid, spot, List.mem_flatMap, List.mem_map, List.mem_range] at hQ
    obtain ⟨t, _, i, hi, j, _, rfl⟩ := hQ; simp only; omega
  have ends (Q' : Point) (zero : Q'.1 = 0) := Rates.price_from (N := N) (near' := True) (far' := False) d Q' (by simp [zero]) (by simp; omega)
  have down {δ : Point} (hδ : δ ∈ kinds) (c : Nat) (hc : ∀ Q' : Point, Q'.1 = 0 → N.price d (Q', shift Q' δ) ≤ c) :
      rsum (if (before Q δ, Q) ∈ steps d r ∧ (before Q δ).1 = 0 then [(index d r (before Q δ, Q), Q)] else []) (fun s => cost N d r s.1) ≤ c / N.unit := by
    refine option_le (fun h => ?_) (over_nonneg u₀ c)
    simp only
    rw [cost_index h.1]
    have := hc _ h.2
    rw [shift_before odd hδ h.1 (.inr (by omega))] at this
    exact over_le u₀ this
  have flat {δ : Point} (zero : δ.1 = 0) :
      rsum (if (before Q δ, Q) ∈ steps d r ∧ (before Q δ).1 = 0 then [(index d r (before Q δ, Q), Q)] else []) (fun s => cost N d r s.1) ≤ 0 :=
    option_le (fun h => absurd h.2 (by simp only [before]; omega)) Rat.le_refl
  simp only [kinds, List.flatMap_cons, List.flatMap_nil, List.append_nil, rsum_append]
  refine Rat.le_trans (add_le (down (by decide) _ fun Q' z => (ends Q' z).1) (add_le (down (by decide) _ fun Q' z => (ends Q' z).2.1)
    (add_le (down (by decide) _ fun Q' z => (ends Q' z).2.2.1) (add_le (down (by decide) _ fun Q' z => (ends Q' z).2.2.2.1) (add_le (flat rfl) (flat rfl)))))) ?_
  simp only [Rates.side, Rates.onward, Rat.natCast_add]
  grind

variable (N d r) in
/-- **The graph in space**, with the prices of these rates. -/
def spacedOf (odd : d % 2 = 1) (hd : 3 ≤ d) : Spaced (net d r) d (d + 1) (d + r + 1) ((r + 1) * (d / 2 + 1)) μ (cost N d r) (N.side / N.unit)
    (N.ahead / N.unit * μ + N.level / N.unit + N.inner / N.unit * ν) :=
  let S := spaced d r odd hd inv μ₀ ν₀
  { unit := S.unit, spot := S.spot, steps := S.steps, first := S.first, row := S.row, inside := S.inside, one := S.one, first_all := S.first_all, far_last := S.far_last,
    all := S.all, row_all := S.row_all, row_le := S.row_le, row_level := S.row_level, first_level := S.first_level, steps_level := S.steps_level,
    price_nonneg := fun _ => over_nonneg u₀ _, first_price := first_cost u₀ odd (by omega), steps_price := fun P => around_cost u₀ inv μ₀ ν₀ P odd }
end

/-- **For every odd distance and every number of rounds**, for errors of strength `p ≤ p₀`: see `net_bad`. -/
theorem net_bad_of (d r k : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (hk : 2 * k ≤ d + 1) (u₀ : 0 < N.unit) {x μ p₀ K : Rat} (H : N.Gains x μ p₀ K)
    {p : Rat} (p₁ : 0 ≤ p) (p₂ : p ≤ p₀) {Pr : (Choice → Prop) → Rat} (cover : ∀ (𝓕 : List (List Nat)) {A : Choice → Prop},
      (∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) → Pr A ≤ rsum 𝓕 (wgt fun i => p * cost N d r i)) :
    Pr ((net d r).Bad 0) ≤ (r + 1) * ((d + 1) / 2) * K * (p / p₀) ^ k / μ ^ d := by
  have μ₀ := H.μ_pos
  have := every_gap (net_ok odd (by omega)) (spacedOf N d r u₀ (Rat.mul_inv_cancel _ (Rat.ne_of_gt μ₀)) (Rat.le_of_lt μ₀) (Rat.le_of_lt (Rat.inv_pos.2 μ₀)) odd hd) H
    (by omega) hk p₁ p₂ cover
  have W : (((r + 1) * (d / 2 + 1) : Nat) : Rat) = (r + 1) * ((d + 1) / 2) := by
    obtain ⟨h, rfl⟩ : ∃ h, d = 2 * h + 1 := ⟨d / 2, by omega⟩
    rw [show (2 * h + 1) / 2 = h by omega]
    simp only [Rat.natCast_add, Rat.natCast_mul, Rat.natCast_ofNat]; grind
  rwa [W] at this

/-! ## Any circuit whose errors are the steps of the graph -/

/-- **The errors of the circuit `C` are the steps of the graph**: the decoder sees their ends, and step `i` is among them with probability at most `price i`. -/
abbrev Walks (C : Circuit) (d r : Nat) (price : Nat → Rat) : Prop :=
  C.Coupling (fun s l y => s = (net d r).graph.syndrome y ∧ l = (net d r).graph.observables y) price

/-- **The errors of a memory with the rates `N.times a b` are the steps of the graph**, each with at most its price times `a / b`. -/
theorem memoryOf_walks {a b : Nat} (odd : d % 2 = 1) (hd : 2 ≤ d) (hr : 1 ≤ r) (fine : (N.times a b).Fine) :
    Walks (memoryOf (N.times a b) d r) d r fun i => (a : Rat) / b * cost N d r i := by
  obtain ⟨F, cs, tail, le⟩ := memoryOf_follows (d := d) (r := r) odd hd hr fine
  have den : 0 < N.unit * b := fine.1
  have b₀ : (0 : Rat) < b := by exact_mod_cast Nat.pos_of_mul_pos_left den
  have u₀ : (0 : Rat) < N.unit := by exact_mod_cast Nat.pos_of_mul_pos_right den
  refine (tail.coupling (memory d r 0 0).seen_none den (r := 1) (by decide) Rat.le_refl (Circuit.below_self (C := memoryOf (N.times a b) d r) den)
    (price := fun i => (a : Rat) / b * cost N d r i) fun i => ?_).weaken (fun s l y ⟨m, h, hs, hl⟩ => ?_) fun _ => Rat.le_refl
  · rw [Rat.one_mul]
    show (load i cs : Rat) / (N.unit * b : Nat) ≤ a / b * cost N d r i
    by_cases hi : i < (net d r).m
    · obtain ⟨e, he, rfl⟩ := edge_step hi
      rw [cost_index he]
      have most : (load (index d r e) cs : Rat) ≤ (N.price d e : Nat) * a := by
        have := Nat.le_trans (le _) (totalOf_le_price odd hd he)
        rw [Rates.price_times] at this
        exact_mod_cast this
      have b₁ : (b : Rat) ≠ 0 := Rat.ne_of_gt b₀
      have u₁ : (N.unit : Rat) ≠ 0 := Rat.ne_of_gt u₀
      rw [Rat.natCast_mul, show (a : Rat) / b * ((N.price d e : Nat) / N.unit) = (N.price d e : Nat) * a / (N.unit * b) by grind, Rat.div_def, Rat.div_def]
      exact Rat.mul_le_mul_of_nonneg_right most (Rat.le_of_lt (Rat.inv_pos.2 (Rat.mul_pos u₀ b₀)))
    · rw [tail.outside i (by rw [signs, List.length_map]; exact Nat.not_lt.1 hi), cost, if_neg (show ¬ i < (steps d r).length from hi)]
      show (0 : Rat) / _ ≤ _ * ((0 : Rat) / _)
      rw [Rat.div_def, Rat.div_def]; grind
  · obtain ⟨h₁, h₂⟩ := memory_shows (a := 0) (b := 0) odd hd h
    exact ⟨hs.trans h₁, hl.trans h₂⟩

theorem memoryOf_proper {a b : Nat} (odd : d % 2 = 1) (hd : 2 ≤ d) (hr : 1 ≤ r) (fine : (N.times a b).Fine) : (memoryOf (N.times a b) d r).Proper :=
  (memoryOf_walks odd hd hr fine).proper

/-- The errors show the same if the edges have other weights. -/
private theorem same_marks {l : List Nat} {f f' : Nat → Edge} (h : ∀ i, (f i).dets = (f' i).dets ∧ (f i).obs = (f' i).obs) :
    ∀ y, Graph.syndrome (l.map f) y = Graph.syndrome (l.map f') y ∧ Graph.observables (l.map f) y = Graph.observables (l.map f') y := by
  induction l with
  | nil => exact fun _ => ⟨rfl, rfl⟩
  | cons i l ih =>
    intro y
    simp only [List.map_cons, Graph.syndrome, Graph.observables, h i, ih, and_self]

private theorem marks_same (w : Nat → Nat) (y : Choice) :
    (net d r).graph.syndrome y = (Net.graph { net d r with w := w }).syndrome y ∧ (net d r).graph.observables y = (Net.graph { net d r with w := w }).observables y :=
  same_marks (l := List.range (net d r).m)
    (f := fun i => ({ w := (net d r).w i, D := [(net d r).u i, (net d r).v i].filter (· < (net d r).n), L := if (net d r).inc i (net d r).near then [0] else [] } : Edge))
    (f' := fun i => ({ w := w i, D := [(net d r).u i, (net d r).v i].filter (· < (net d r).n), L := if (net d r).inc i (net d r).near then [0] else [] } : Edge))
    (fun _ => ⟨rfl, rfl⟩) y

/-- **`matching` for every circuit whose errors are the steps of the graph**, with any weights that are not too large. -/
theorem matching_walks {C : Circuit} {price : Nat → Rat} (walks : Walks C d r price) (size : C.detectors.length = (places d r).length) {w : Nat → Nat}
    (light : ∀ i, 2 * w i < 4294967296) (odd : d % 2 = 1) (hd : 2 ≤ d) {long : Nat}
    (fits : 39 * (r + 1) * (d * (d + 1)) + 3 * ((r + 1) * (d ^ 2 - 1)) + long + 11 < 2 ^ 30) {q : Rat}
    (bound : walks.Pr (Net.Bad { net d r with w := w } 0) ≤ q) (propose : Nat → List Nat) :
    Derives (matching (Net.graph { net d r with w := w }) (net d r).n long propose) (C.withNoise walks.proper) (C.withNoise walks.proper).otherAnswer .le q := by
  have places := places_length (r := r) odd
  have steps := steps_length (r := r) odd
  let G := Net.graph { net d r with w := w }
  have ready : Checker.ready G (net d r).n long = true := by
    refine Net.ready (N := { net d r with w := w }) (fun i _ => light i) (fun i hi => ?_) ?_
    · obtain ⟨e, he, rfl⟩ := edge_step hi
      obtain ⟨h, -, -, -, h', -⟩ := ends_cases (r := r) odd hd he
      show (net d r).u _ < (net d r).n ∨ (net d r).v _ < (net d r).n
      rw [net_u he, net_v he, h, h']
      have := (step_ends odd he); omega
    · show 13 * (Memory.steps d r).length + 5 * (Memory.places d r).length + long + 11 < _
      generalize (r + 1) * (d ^ 2 - 1) = A at *
      rw [show 39 * (r + 1) * (d * (d + 1)) = 13 * (3 * (r + 1) * (d * (d + 1))) by grind] at fits
      omega
  let X := C.withNoise walks.proper
  have few : X.ℙ (fun T => Ambiguous G 0 (X.seen T) (X.flips T)) ≤ q := by
    have law : X.ℙ (fun T => Ambiguous G 0 (X.seen T) (X.flips T)) = C.expect fun s l => ind (Ambiguous G 0 s l) :=
      Circuit.withNoise_law _ fun s l => ind (Ambiguous G 0 s l)
    rw [law]
    refine Rat.le_trans (walks.event_le fun s l y ⟨hs, hl⟩ h => ?_) bound
    have marks := marks_same (d := d) (r := r) w y
    exact ambiguous_bad (Net.names (N := { net d r with w := w })) y ((hs.trans marks.1) ▸ (hl.trans marks.2) ▸ h)
  refine .promise_spec (A := X.agree G) (matching_computes _ _ long propose) (matching_spec ready) (fun T _ => ?_)
    (fun T same c is ⟨answer, other⟩ => is.elim answer fun ⟨x, best, e⟩ => other (e.trans (congrArg _ (same x best)))) ?_
  · exact Nat.lt_of_lt_of_eq (Nat.mod_lt _ (Nat.two_pow_pos _)) (congrArg (2 ^ ·) size)
  · refine .upper (s := .eq) nofun (fun T _ not => ?_) (.sum _) few
    obtain ⟨x, not⟩ := Classical.not_forall.1 not
    obtain ⟨best, other⟩ := Classical.not_imp.1 not
    exact ⟨x, best, other⟩

/-- **Every decoder that answers with a lightest set, for every circuit whose errors are the steps of the graph.** -/
theorem lightest_walks {C : Circuit} {price : Nat → Rat} (walks : Walks C d r price) {w : Nat → Nat} {q : Rat}
    (bound : walks.Pr (Net.Bad { net d r with w := w } 0) ≤ q) {D : Nat → Option Nat} (hD : Lightest (Net.graph { net d r with w := w }) D) :
    (C.expect fun s l => ind (D s ≠ some l)) ≤ q := by
  refine Rat.le_trans (walks.event_le fun s l y ⟨hs, hl⟩ h => ?_) bound
  have marks := marks_same (d := d) (r := r) w y
  obtain ⟨x, best, e⟩ := hD s ⟨y, (hs.trans marks.1).symm⟩
  have fails : Ambiguous (Net.graph { net d r with w := w }) 0 s l := ⟨x, best, fun h' => h (e.trans (congrArg some h'))⟩
  exact ambiguous_bad (Net.names (N := { net d r with w := w })) y ((hs.trans marks.1) ▸ (hl.trans marks.2) ▸ fails)

end Memory

/-- **A memory of the rotated surface code with the rates `N`, decoded by `matching`**, for every odd distance `d ≥ 3` and every number of rounds `r ≥ 1` that fit
into the memory of the program, and for every strength `p = a / b ≤ p₀`.  The answer is another value than the flip of `Z̄` with probability at most
`(r + 1) (d + 1) / 2 · K (p / p₀) ^ k / μ ^ d`, where `2 k ≤ d + 1`. -/
theorem memory_matching_of {N : Rates} {x μ p₀ K : Rat} (H : N.Gains x μ p₀ K) (d r a b k long : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r)
    (hk : 2 * k ≤ d + 1) (fine : (N.times a b).Fine) (low : (a : Rat) / b ≤ p₀)
    (fits : 39 * (r + 1) * (d * (d + 1)) + 3 * ((r + 1) * (d ^ 2 - 1)) + long + 11 < 2 ^ 30) (propose : Nat → List Nat) :
    Derives (matching (Memory.net d r).graph (Memory.net d r).n long propose)
      ((memoryOf (N.times a b) d r).withNoise (Memory.memoryOf_proper odd (by omega) hr fine))
      ((memoryOf (N.times a b) d r).withNoise (Memory.memoryOf_proper odd (by omega) hr fine)).otherAnswer .le
      ((r + 1) * ((d + 1) / 2) * K * (a / b / p₀) ^ k / μ ^ d) :=
  Memory.matching_walks (Memory.memoryOf_walks odd (by omega) hr fine) (List.length_map _) (w := fun _ => 1) (fun _ => show 2 * 1 < 4294967296 by decide) odd (by omega) fits
    (Memory.net_bad_of d r k odd hd hk (Nat.pos_of_mul_pos_right fine.1) H (ratio_nonneg a b) low fun 𝓕 _ hA => (Memory.memoryOf_walks odd (by omega) hr fine).cover 𝓕 hA) propose

/-- **The same for every decoder that answers with a lightest set of edges**, for every odd distance and every number of rounds.  With `μ > 1` this end is as small as
one likes for large distances, so the threshold of all these decoders is at least `p₀`. -/
theorem memory_lightest_of {N : Rates} {x μ p₀ K : Rat} (H : N.Gains x μ p₀ K) (d r a b k : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r)
    (hk : 2 * k ≤ d + 1) (fine : (N.times a b).Fine) (low : (a : Rat) / b ≤ p₀) {D : Nat → Option Nat} (hD : Memory.Lightest (Memory.net d r).graph D) :
    ((memoryOf (N.times a b) d r).expect fun s l => ind (D s ≠ some l)) ≤ (r + 1) * ((d + 1) / 2) * K * (a / b / p₀) ^ k / μ ^ d :=
  Memory.lightest_walks (Memory.memoryOf_walks odd (by omega) hr fine) (w := fun _ => 1)
    (Memory.net_bad_of d r k odd hd hk (Nat.pos_of_mul_pos_right fine.1) H (ratio_nonneg a b) low fun 𝓕 _ hA => (Memory.memoryOf_walks odd (by omega) hr fine).cover 𝓕 hA) hD

end LerProof
