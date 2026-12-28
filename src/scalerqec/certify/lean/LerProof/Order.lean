import LerProof.Channel
/-!
# How many faults a failure needs

The bound of a certificate holds for all weaker noise as well, but as a constant.  The true error rate falls with a power
of the noise, because a failure needs several faults.  Here the faults on a chain are counted.  If every chain names at
least `t` faults, then scaling all fault probabilities by `r ≤ 1` lowers the bound by the factor `r ^ t`.

The count is certified like the prices, with thresholds in place of potentials.  A chain that has just ended a run at `h`
with a slack below `after h k - s` needs more than `k` further faults, and so does a chain that begins a run at `a` with a
slack below `before a k - s`.  The number `s` only shifts the thresholds, so that they are natural numbers.
-/
namespace LerProof
open DecoderProof

/-- The local conditions for the thresholds, up to `t` faults.  `reach r a c` holds if a run of `r` faults may lead from `a`
to `c`. -/
structure Counts (N : Net) (gap gain : Nat → Nat → Nat) (dip cap : Nat → Nat) (s t : Nat)
    (after before : Nat → Nat → Nat) (reach : Nat → Nat → Nat → Prop) : Prop where
  first : 1 < t → ∀ a, ∀ d ∈ N.darts a, reach 1 a d.2
  next : ∀ r a c, 1 ≤ r → r + 1 < t → reach r a c → ∀ d ∈ N.darts c, reach (r + 1) a d.2
  /-- A run of `r` faults cannot lift the slack over the threshold for the rest. -/
  credit : ∀ r k a c, 1 ≤ r → r ≤ k → k < t → reach r a c →
    before a k + gain a c ≤ after c (k - r) ∨ s + cap c < after c (k - r)
  /-- Neither does a gap. -/
  skip : ∀ h a k, h ≤ N.near → h ≠ N.far → a ∈ tails N.n h → k < t → after h k ≤ gap h a + before a k
  /-- The search does not stop below a threshold. -/
  stop : ∀ h k, h ≤ N.near → k < t → after h k + dip N.far ≤ gap h N.far + s

namespace Counts
variable {N : Net} {gap gain : Nat → Nat → Nat} {dip cap : Nat → Nat} {s t : Nat} {after before : Nat → Nat → Nat}
  {reach : Nat → Nat → Nat → Prop}

/-- Below the thresholds the search finds larger sets only. -/
private theorem sets (h : Counts N gap gain dip cap s t after before reach) (hN : N.Ok) (n : Nat) :
    (∀ g (b : Int) k F, g ≤ N.near → k < t → b + s < after g k → F ∈ (chain N gap gain dip cap).sets n (.free g b) →
      k < F.length) ∧
    ∀ a c (b : Int) r k F, 1 ≤ r → c ≤ N.near → (r < t → reach r a c) → k < t → b + s < before a k →
      F ∈ (chain N gap gain dip cap).sets n (.run a c b) → k < r + F.length := by
  have quiet : ∀ {g k} {b : Int}, g ≤ N.near → k < t → b + s < after g k →
      (chain N gap gain dip cap).stop (.free g b) = false := fun {g k b} hg hk low =>
    decide_eq_false fun hs => by have := h.stop g k hg hk; omega
  induction n with
  | zero =>
    refine ⟨fun g b k F hg hk low hF => ?_, fun a c b r k F _ _ _ _ _ hF => ?_⟩
    · simp [Search.sets, quiet hg hk low] at hF
    · simp [Search.sets, chain] at hF
  | succ n ih =>
    refine ⟨fun g b k F hg hk low hF => ?_, fun a c b r k F hr hc known hk low hF => ?_⟩
    · simp only [Search.sets, quiet hg hk low, Bool.false_eq_true, if_false, List.mem_flatMap, List.mem_map] at hF
      obtain ⟨m, hm, F, hF, rfl⟩ := hF
      simp only [chain] at hm
      split at hm
      · simp at hm
      · rename_i far
        simp only [List.mem_flatMap, List.mem_map] at hm
        obtain ⟨a, ha, d, hd, rfl⟩ := hm
        have gone := h.skip g a k hg far (List.mem_filter.1 ha).1 hk
        have := ih.2 a d.2 (b - gap g a) 1 k F (Nat.le_refl 1) (Nat.le_succ_of_le (hN.dart_le hd))
          (fun ht => h.first ht a d hd) hk (by omega) hF
        simpa [Nat.add_comm] using this
    · have go : (chain N gap gain dip cap).stop (.run a c b) = false := rfl
      simp only [Search.sets, go, Bool.false_eq_true, if_false, List.mem_flatMap, List.mem_map] at hF
      obtain ⟨m, hm, F, hF, rfl⟩ := hF
      simp only [chain, List.mem_cons, List.mem_map] at hm
      obtain rfl | ⟨d, hd, rfl⟩ := hm
      · rcases Nat.lt_or_ge k r with small | large
        · simp; omega
        · have := ih.1 c (min (b + gain a c) (cap c)) (k - r) F hc (by omega)
            (by rcases h.credit r k a c hr large hk (known (by omega)) with done | done <;> omega) hF
          simp; omega
      · have := ih.2 a d.2 b (r + 1) k F (by omega) (Nat.le_succ_of_le (hN.dart_le hd))
          (fun ht => h.next r a c hr ht (known (by omega)) d hd) hk low hF
        simp; omega

/-- Every set that the chain search finds has at least `t` faults. -/
theorem order (h : Counts N gap gain dip cap s t after before reach) (hN : N.Ok) (start : 0 < t → s < after N.near (t - 1))
    {n : Nat} {F : List Nat} (hF : F ∈ (chain N gap gain dip cap).sets n (.free N.near 0)) : t ≤ F.length := by
  rcases Nat.eq_zero_or_pos t with rfl | pos
  · exact Nat.zero_le _
  · have := (h.sets hN n).1 N.near 0 (t - 1) F (Nat.le_refl _) (by omega) (by have := start pos; omega) hF
    omega

end Counts

/-! ## Weaker noise -/

/-- Powers of a number between zero and one. -/
private theorem pow_le {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {t n : Nat} (h : t ≤ n) : r ^ n ≤ r ^ t := by
  induction h with
  | refl => exact Rat.le_refl
  | @step n _ ih =>
    have := Rat.mul_le_mul_of_nonneg_left h₁ (Rat.pow_nonneg h₀ (n := n))
    rw [Rat.pow_succ]; grind

/-- Prices that are smaller by a common factor. -/
private theorem wgt_scale (r : Rat) (q : Nat → Rat) (F : List Nat) :
    wgt (fun i => r * q i) F = r ^ F.length * wgt q F := by
  induction F with
  | nil => simp [wgt, Rat.pow_zero]
  | cons i F ih => simp only [wgt, ih, List.length_cons, Rat.pow_succ]; grind

/-- Large sets become cheaper by a power of the factor. -/
theorem rsum_scale {𝓕 : List (List Nat)} {t : Nat} (h : ∀ F ∈ 𝓕, t ≤ F.length) {q : Nat → Rat} (hq : ∀ i, 0 ≤ q i)
    {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) : rsum 𝓕 (wgt fun i => r * q i) ≤ r ^ t * rsum 𝓕 (wgt q) := by
  rw [← rsum_mul]
  refine rsum_le fun F hF => ?_
  rw [wgt_scale]
  exact Rat.mul_le_mul_of_nonneg_right (pow_le h₀ h₁ (h F hF)) (wgt_nonneg hq F)

/-- **The matching theorem for weaker noise.**  If all chains have at least `t` faults, and the fault probabilities are at
most `r` times the prices, the bound falls by the factor `r ^ t`. -/
theorem Prices.power {N : Net} (hN : N.Ok) {δ κ : Nat} {gap gain : Nat → Nat → Nat} {dip cap : Nat → Nat} {z : Nat}
    (tab : Table N δ κ gap gain dip cap) {q : Nat → Rat} {K : Nat → Nat → Rat} {X : Nat → Int → Rat}
    (h : Prices N gap gain dip cap z q K X) {t : Nat}
    (order : ∀ {n F}, F ∈ (chain N gap gain dip cap).sets n (.free N.near 0) → t ≤ F.length) {r : Rat} (h₀ : 0 ≤ r)
    (h₁ : r ≤ 1) {den : Nat} {cs : List Channel} (hc : Exclusive den cs)
    (hq : ∀ i, (LerProof.load i cs : Rat) / den ≤ r * q i) :
    flipped den (fun y => ind (N.Bad κ y)) cs quiet ≤ r ^ t * X N.near 0 := by
  refine Rat.le_trans (flipped_cover hc hq ((chain N gap gain dip cap).sets (2 * N.m + 2) (.free N.near 0)) fun y hy => ?_)
    (Rat.le_trans (rsum_scale (fun _ hF => order hF) h.q_nonneg h₀ h₁)
      (Rat.mul_le_mul_of_nonneg_left ((h.super hN).sets_le h.q_nonneg _ _ ⟨Nat.le_refl _, by omega, by omega⟩)
        (Rat.pow_nonneg h₀)))
  obtain ⟨F, hF, hn, hs⟩ := chain_cover hN tab y hy
  exact ⟨F, hF, hn, fun i hi => (hs i hi).2⟩

end LerProof
