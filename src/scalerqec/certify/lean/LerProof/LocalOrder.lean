import LerProof.LocalPrice
import LerProof.Order
/-!
# How many faults the local search finds

As in `LerProof.Order`, the faults on a chain are counted with thresholds in place of potentials.  A chain that has just
ended a run or cut a gap at `h` with a slack below `after h k - s` needs more than `k` further faults, and so does a chain
that begins a run at `a` with a slack below `before a k - s`.
-/
namespace LerProof
open DecoderProof
namespace Rules

/-- The local conditions for the thresholds, up to `t` faults.  `reach r a c` holds if a run of `r` faults may lead from `a`
to `c`.  A threshold above `cap` stands for any slack. -/
structure Counts (R : Rules) (N : Net) (s t : Nat) (after before : Nat → Nat → Nat) (reach : Nat → Nat → Nat → Prop) :
    Prop where
  first : 1 < t → ∀ a, ∀ d ∈ N.darts a, d.2 ≠ a → R.sees a d.2 = true → reach 1 a d.2
  next : ∀ r a c, 1 ≤ r → r + 1 < t → reach r a c → ∀ d ∈ N.darts c, d.2 ≠ a → R.sees a d.2 = true → reach (r + 1) a d.2
  /-- A run of `r` faults cannot lift the slack over the threshold for the rest. -/
  run : ∀ r k a c, 1 ≤ r → r ≤ k → k < t → reach r a c →
    before a k + R.gain a c ≤ after c (k - r) ∨ s + R.cap c < after c (k - r)
  run_cut : ∀ r k a c, 1 ≤ r → r ≤ k → k < t → reach r a c → R.cut a c = true →
    before a k + R.gain a c ≤ before c (k - r) ∨ s + R.cap c < before c (k - r)
  /-- Neither does a gap. -/
  gap : ∀ h a k, a ∈ R.ends N h → k < t → after h k ≤ R.gap h a + before a k ∨ s + R.cap a < before a k
  gap_cut : ∀ h a k, a ∈ R.ends N h → k < t → R.cut h a = true →
    after h k ≤ R.gap h a + after a k ∨ s + R.cap a < after a k
  /-- The search does not stop below a threshold. -/
  stop : ∀ h k, h ≤ N.near → k < t → after h k ≤ R.last h + s

namespace Counts
variable {R : Rules} {N : Net} {s t : Nat} {after before : Nat → Nat → Nat} {reach : Nat → Nat → Nat → Prop}

/-- Runs with few faults reach what they may. -/
private theorem known (h : R.Counts N s t after before reach) {a k : Nat} {r : List Nat × Nat}
    (hr : r ∈ runs N (R.sees a) a k) : 1 ≤ r.1.length ∧ (r.1.length < t → reach r.1.length a r.2) := by
  induction k generalizing r with
  | zero => simp [runs] at hr
  | succ k ih =>
    simp only [runs, List.mem_append, List.mem_flatMap] at hr
    obtain hr | ⟨r', hr', hr⟩ := hr <;> obtain ⟨i, hu, hb, hs, e⟩ := mem_longer.1 hr
    · rw [e]; exact ⟨by simp, fun ht => h.first (by simpa using ht) a (i, r.2) (Net.mem_darts.2 hu) hb hs⟩
    · have := ih hr'
      rw [e, List.length_append]
      exact ⟨by simp, fun ht => h.next _ a r'.2 this.1 (by simpa using ht) (this.2 (by simp at ht; omega)) (i, r.2)
        (Net.mem_darts.2 hu) hb hs⟩

/-- Below the thresholds the search finds larger sets only. -/
private theorem sets (h : R.Counts N s t after before reach) (hN : N.Ok) (n : Nat) :
    (∀ g (b : Int) k F, g ≤ N.near → k < t → b + s < after g k → F ∈ R.found N n (.free g b) → k < F.length) ∧
    ∀ a (b : Int) k F, k < t → b + s < before a k → F ∈ R.found N n (.go a b) → k < F.length := by
  have quiet {g k} {b : Int} (hg : g ≤ N.near) (hk : k < t) (low : b + s < after g k) : R.stop (.free g b) = false :=
    decide_eq_false fun hs => by have := h.stop g k hg hk; omega
  induction n with
  | zero =>
    refine ⟨fun g b k F hg hk low hF => ?_, fun a b k F _ _ hF => ?_⟩
    · simp [found, quiet hg hk low] at hF
    · simp [found, Rules.stop] at hF
  | succ n ih =>
    refine ⟨fun g b k F hg hk low hF => ?_, fun a b k F hk low hF => ?_⟩
    · simp only [found, quiet hg hk low, Bool.false_eq_true, if_false, List.mem_flatMap, List.mem_map] at hF
      obtain ⟨m, hm, F, hF, rfl⟩ := hF
      obtain ⟨a, ha, hm⟩ := List.mem_flatMap.1 hm
      have ha := (List.mem_filter.1 ha).1
      simp only [onward, List.mem_cons] at hm
      obtain rfl | hm := hm
      · exact ih.2 a _ k F hk (by have := h.gap g a k ha hk; omega) hF
      · split at hm
        · rename_i hc
          obtain rfl := List.mem_singleton.1 hm
          exact ih.1 a _ k F (ends_le ha).1 hk (by have := h.gap_cut g a k ha hk hc; omega) hF
        · simp at hm
    · simp only [found, Rules.stop, Bool.false_eq_true, if_false, List.mem_flatMap, List.mem_map] at hF
      obtain ⟨m, hm, F, hF, rfl⟩ := hF
      obtain ⟨r, hr, hm⟩ := List.mem_flatMap.1 hm
      have hr := (List.mem_filter.1 hr).1
      obtain ⟨pos, may⟩ := h.known hr
      have fst : m.1 = r.1 := by
        simp only [onward, List.mem_cons] at hm
        obtain rfl | hm := hm
        · rfl
        · split at hm <;> simp at hm; rw [hm]
      rw [List.length_append, fst]
      rcases Nat.lt_or_ge k r.1.length with small | large
      · omega
      · have may := may (by omega)
        simp only [onward, List.mem_cons] at hm
        obtain rfl | hm := hm
        · have := ih.1 r.2 _ (k - r.1.length) F (Nat.le_succ_of_le (runs_end hN hr)) (by omega)
            (by have := h.run _ k a r.2 pos large hk may; omega) hF
          omega
        · split at hm
          · rename_i hc
            obtain rfl := List.mem_singleton.1 hm
            have := ih.2 r.2 _ (k - r.1.length) F (by omega)
              (by have := h.run_cut _ k a r.2 pos large hk may hc; omega) hF
            omega
          · simp at hm

/-- Every set that the search finds has at least `t` faults. -/
theorem order (h : R.Counts N s t after before reach) (hN : N.Ok) (start : 0 < t → s < after N.near (t - 1))
    {n : Nat} {F : List Nat} (hF : F ∈ R.found N n (.free N.near 0)) : t ≤ F.length := by
  rcases Nat.eq_zero_or_pos t with rfl | pos
  · exact Nat.zero_le _
  · have := (h.sets hN n).1 N.near 0 (t - 1) F (Nat.le_refl _) (by omega) (by have := start pos; omega) hF
    omega

end Counts

/-- **The matching theorem for weaker noise.**  If all chains have at least `t` faults, and the fault probabilities are at
most `r` times the prices, the bound falls by the factor `r ^ t`. -/
theorem Costs.power {R : Rules} {N : Net} (hN : N.Ok) {δ κ : Nat} (fit : R.Fit N δ κ) {q : Nat → Rat}
    {K : Nat → Nat → Rat} {X Y : Nat → Int → Rat} (h : R.Costs N q K X Y) {t : Nat}
    (order : ∀ {n F}, F ∈ R.found N n (.free N.near 0) → t ≤ F.length) {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {den : Nat}
    {cs : List Channel} (hc : Exclusive den cs) (hq : ∀ i, (LerProof.load i cs : Rat) / den ≤ r * q i) :
    flipped den (fun y => ind (N.Bad κ y)) cs quiet ≤ r ^ t * X N.near 0 := by
  refine Rat.le_trans (flipped_cover hc hq (R.found N (N.m + 1) (.free N.near 0)) fun y hy => ?_)
    (Rat.le_trans (rsum_scale (fun _ hF => order hF) h.q_nonneg h₀ h₁)
      (Rat.mul_le_mul_of_nonneg_left (h.found_le hN _ (.free N.near 0) ⟨Nat.le_refl _, by omega, by omega⟩)
        (Rat.pow_nonneg h₀)))
  obtain ⟨F, hF, hn, hs⟩ := cover hN fit y hy
  exact ⟨F, hF, hn, fun i hi => (hs i hi).2⟩

/-- **The matching theorem for the local search**, for edges that flip independently. -/
theorem Costs.flips {R : Rules} {N : Net} (hN : N.Ok) {δ κ : Nat} (fit : R.Fit N δ κ) {q : Nat → Rat}
    {K : Nat → Nat → Rat} {X Y : Nat → Int → Rat} (h : R.Costs N q K X Y) {ps : List Rat} (law : Law ps)
    (hq : ∀ i, ps.getD i 0 ≤ q i) : Pr ps (N.Bad κ) ≤ X N.near 0 := by
  refine Rat.le_trans (Pr_cover law hq (R.found N (N.m + 1) (.free N.near 0)) fun y hy => ?_)
    (h.found_le hN _ (.free N.near 0) ⟨Nat.le_refl _, by omega, by omega⟩)
  obtain ⟨F, hF, hn, hs⟩ := cover hN fit y hy
  exact ⟨F, hF, hn, fun i hi => (hs i hi).2⟩

/-- **The matching theorem for the local search**, for exclusive faults. -/
theorem Costs.bound {R : Rules} {N : Net} (hN : N.Ok) {δ κ : Nat} (fit : R.Fit N δ κ) {q : Nat → Rat}
    {K : Nat → Nat → Rat} {X Y : Nat → Int → Rat} (h : R.Costs N q K X Y) {den : Nat} {cs : List Channel}
    (hc : Exclusive den cs) (hq : ∀ i, (LerProof.load i cs : Rat) / den ≤ q i) :
    flipped den (fun y => ind (N.Bad κ y)) cs quiet ≤ X N.near 0 := by
  have := Costs.power hN fit h (t := 0) (fun _ => Nat.zero_le _) (r := 1) (by decide) (by decide) hc
    (by simpa [Rat.one_mul] using hq)
  simpa [Rat.pow_zero, Rat.one_mul] using this

end Rules
end LerProof
