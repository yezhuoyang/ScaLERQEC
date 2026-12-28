import LerProof.Allowed
/-!
# Corrections that are almost as light as possible

The contract with the tolerance `κ` allows corrections that weigh at most `κ` more than the lightest one.  Decoders that only
approximate the minimum are off by much when many faults have happened, so they need a large tolerance.  But this tolerance
then also applies after a single fault, where the lightest corrections weigh little, and there it allows nearly everything.

A factor avoids this: the correction weighs at most `a / b` times as much as the lightest one (`Spec.approx`).  Neither of
the two demands implies the other in general.  For the decoders that need a large tolerance, the factor gave the better
bounds in all examples.  This file finds the allowed answers in the table of least weights that `Weigh` has certified.  As
there, the kernel compares the two halves of the table, now after it has multiplied them by `a` and `b`.
-/
namespace LerProof
open DecoderProof
namespace Weigh

/-- `F` marks the views that weigh more than `a / b` times the view with the other observable.  No weight exceeds `top`. -/
def ratioOk (n k a b top W F : Nat) : Bool :=
  let N := Nat.pow 2 (n + 1)
  let H := rep k (Nat.pow 2 (Nat.sub k 1)) (n + 1)
  Nat.ble 1 b && Nat.ble b a && Nat.blt (Nat.succ (Nat.mul a top)) (Nat.pow 2 (Nat.sub k 1))
    && lanesLe k N H W (rep k top (n + 1)) && Nat.beq (Vec.widen k (n + 1) F)
      (lanesCmp k N H (Nat.add (Nat.mul a (Vec.flip k (n + 1) n W)) (rep k 1 (n + 1))) (Nat.mul b W))

/-- What `ratioOk` says, view by view. -/
private theorem ratioOk_sound {sel : List Nat} {k a b top W F : Nat} (hk : 0 < k) (hW : W < 2 ^ (k * 2 ^ (sel.length + 1)))
    (hF : F < 2 ^ 2 ^ (sel.length + 1)) (h : ratioOk sel.length k a b top W F = true) : b ≤ a ∧ ∀ s, ∀ l < 2,
      (F.testBit (seen sel s l) = true ↔ a * lane k W (seen sel s (1 - l)) < b * lane k W (seen sel s l)) := by
  simp only [ratioOk, Bool.and_eq_true, Nat.ble_eq, Nat.blt_eq, Nat.beq_eq, rep_eq] at h
  obtain ⟨⟨⟨⟨pos, le⟩, small⟩, bound⟩, marks⟩ := h
  change a * top + 1 < 2 ^ (k - 1) at small
  have half := Nat.two_pow_pred_lt_two_pow hk
  have top_le : top ≤ a * top := Nat.le_mul_of_pos_left _ (Nat.lt_of_lt_of_le pos le)
  -- the products fit into the lanes
  have weight (x : Nat) : lane k W x ≤ top := by
    by_cases hx : x < 2 ^ (sel.length + 1)
    · have := lanesLe_sound hk bound x hx
      rwa [lane_fill (by omega), if_pos hx] at this
    · rw [lane_eq_zero hW (Nat.le_of_not_lt hx)]; exact Nat.zero_le _
  have fits (x : Nat) : a * lane k W x ≤ a * top := Nat.mul_le_mul_left _ (weight x)
  have fits' (x : Nat) : b * lane k W x ≤ a * top := Nat.mul_le_mul le (weight x)
  obtain ⟨lt, flipped⟩ := Vec.lane_flip hk (Nat.lt_succ_self _) hW
  have other (x : Nat) : lane k (Vec.flip k (sel.length + 1) sel.length W) x =
      if x < 2 ^ (sel.length + 1) then lane k W (x ^^^ 2 ^ sel.length) else 0 := by
    split
    · exact flipped x ‹_›
    · exact lane_eq_zero lt (Nat.le_of_not_lt ‹_›)
  have left (x : Nat) : lane k (a * Vec.flip k (sel.length + 1) sel.length W + fill k 1 (2 ^ (sel.length + 1))) x =
      if x < 2 ^ (sel.length + 1) then a * lane k W (x ^^^ 2 ^ sel.length) + 1 else 0 := by
    have one := lane_fill (k := k) (Nat.one_lt_two_pow (Nat.ne_of_gt hk)) (2 ^ (sel.length + 1))
    have times (x : Nat) := lane_mul (k := k) (c := a) (x := Vec.flip k (sel.length + 1) sel.length W) (fun x => by
      rw [other]; have := fits (x ^^^ 2 ^ sel.length); split <;> omega) x
    rw [lane_add fun x => ?_, times, one, other]
    · split <;> simp
    · rw [times, one, other]; have := fits (x ^^^ 2 ^ sel.length); split <;> omega
  have right (x : Nat) : lane k (b * W) x = b * lane k W x := lane_mul (fun x => by have := fits' x; omega) x
  refine ⟨le, fun s l hl => ?_⟩
  have cmp := lanesCmp_sound hk (n := 2 ^ (sel.length + 1)) (fun x => ?_) (fun x hx => ?_) (fun x => ?_) (seen sel s l)
    (x := a * Vec.flip k (sel.length + 1) sel.length W + fill k 1 (2 ^ (sel.length + 1))) (y := b * W)
  · have mark := (Vec.lane_widen hk hF).2 _ (seen_lt sel s l)
    rw [marks] at mark
    have := cmp.symm.trans mark
    rw [left, right, if_pos (seen_lt sel s l), seen_other sel s hl] at this
    constructor
    · intro marked
      rw [if_pos marked] at this
      split at this
      · rename_i c; omega
      · cases this
    · intro lt
      rw [if_pos ⟨seen_lt sel s l, by omega⟩] at this
      split at this
      · assumption
      · cases this
  · rw [left]; have := fits (x ^^^ 2 ^ sel.length); split <;> omega
  · rw [left, if_neg (Nat.not_lt.2 hx)]
  · rw [right]; have := fits' x; omega

/-- **The answers that a factor allows.**  If the syndrome `s` has an explanation, then exactly the answers that `F` does not
mark belong to corrections that weigh at most `a / b` times as much as the lightest one. -/
theorem approx_iff {sel : List Nat} {n k a b top : Nat} (hn : sel.length = n) {G : Graph} {es : List Step} {W A F : Nat}
    (h₁ : stepsOk sel k G es = true) (h₂ : tableOk n k es.length W A = true) (h₃ : Reached n k W es A)
    (hF : F < 2 ^ 2 ^ (n + 1)) (h₄ : ratioOk n k a b top W F = true) {s : Nat} (hs : Reaches G s) (d : Nat) :
    (∃ x, (G.syndrome x = s ∧ ∀ y, G.syndrome y = s → b * G.weight x ≤ a * G.weight y) ∧ G.observables x = d) ↔
      d < 2 ∧ F.testBit (seen sel s d) = false := by
  subst hn
  obtain ⟨low, attained⟩ := table_least rfl h₁ h₂ h₃
  have size : 3 ≤ k ∧ W < 2 ^ (k * 2 ^ (sel.length + 1)) := by
    simp only [tableOk, Bool.and_eq_true, Nat.ble_eq, Nat.blt_eq] at h₂
    exact ⟨h₂.1.1.1.1.1, h₂.1.1.1.2⟩
  obtain ⟨le, heavy⟩ := ratioOk_sound (by omega) size.2 hF h₄
  obtain ⟨x₀, rfl⟩ := hs
  have inside := (low x₀).1
  -- for each answer an explanation that weighs as much as the table says
  have lightest (l : Nat) (hl : l < 2) : ∃ y, G.syndrome y = G.syndrome x₀ ∧ G.observables y = l ∧
      G.weight y ≤ lane k W (seen sel (G.syndrome x₀) l) := by
    obtain ⟨y, hy, wy⟩ := attained _ (seen_lt sel (G.syndrome x₀) l)
    have pos := Nat.two_pow_pos sel.length
    have below := select_lt sel
    have bit := (low y).2.1
    rw [Exact.seen_eq_add, Exact.seen_eq_add, Nat.mod_eq_of_lt bit, Nat.mod_eq_of_lt hl] at hy
    have same : select sel (G.syndrome y) = select sel (G.syndrome x₀) := by
      have := congrArg (· % 2 ^ sel.length) hy
      simpa only [Nat.mul_add_mod, Nat.mod_eq_of_lt (below _)] using this
    refine ⟨y, select_inj (low y).1 inside same, ?_, wy⟩
    rw [same] at hy
    exact Nat.eq_of_mul_eq_mul_left pos (Nat.add_right_cancel hy)
  have view {y : Choice} (hy : G.syndrome y = G.syndrome x₀) :
      lane k W (seen sel (G.syndrome x₀) (G.observables y)) ≤ G.weight y := hy ▸ (low y).2.2
  constructor
  · rintro ⟨x, ⟨hx, light⟩, rfl⟩
    have bit := (low x).2.1
    refine ⟨bit, Bool.eq_false_iff.2 fun marked => ?_⟩
    obtain ⟨y, hy, -, wy⟩ := lightest (1 - G.observables x) (by omega)
    have := (heavy _ _ bit).1 marked
    have := Nat.mul_le_mul_left b (view hx)
    have := Nat.mul_le_mul_left a wy
    have := light y hy
    omega
  · rintro ⟨hd, unmarked⟩
    obtain ⟨x, hx, rfl, wx⟩ := lightest d hd
    refine ⟨x, ⟨hx, fun y hy => ?_⟩, rfl⟩
    have free : ¬_ < _ := fun lt => by rw [(heavy _ _ hd).2 lt] at unmarked; cases unmarked
    have wx := Nat.mul_le_mul_left b wx
    have wy := view hy
    have bit := (low y).2.1
    rcases (by omega : G.observables y = G.observables x ∨ G.observables y = 1 - G.observables x) with e | e <;> rw [e] at wy
    · exact Nat.le_trans wx (Nat.mul_le_mul le wy)
    · exact Nat.le_trans (Nat.le_trans wx (Nat.le_of_not_lt free)) (Nat.mul_le_mul_left a wy)

end Weigh

namespace Exact
variable {S : Nat → Nat → Prop} {sel : List Nat} {Q : Spec}

/-- `F` marks the answers that are too heavy for the factor `a / b`.  All others are allowed.  The view of a decoder has to
show all edges, since edges that it does not show would also count for the weights. -/
theorem Allows.approx {n k a b top : Nat} (hn : sel.length = n) {G₁ G₂ : Graph} {es : List Weigh.Step} {W A F : Nat}
    (h₁ : Weigh.stepsOk sel k G₁ es = true) (h₂ : G₂ = []) (h₃ : Weigh.tableOk n k es.length W A = true)
    (h₄ : Weigh.Reached n k W es A) (hF : Nat.blt F (Nat.pow 2 (Nat.pow 2 (n + 1))) = true)
    (h₅ : Weigh.ratioOk n k a b top W F = true) (hR : ∀ s l, S s l → Reaches (G₁ ++ G₂) s) :
    Allows sel S (Spec.approx (G₁ ++ G₂) a b) (other (n + 1) F) := by
  have hF := Nat.blt_eq.mp hF
  subst hn h₂
  rw [List.append_nil] at hR ⊢
  obtain ⟨lt, bits⟩ := testBit_other hF
  refine ⟨lt, fun {s l} hs d => ?_⟩
  have reached := hR s l hs
  rw [bits _ (Weigh.seen_lt sel s d), Bool.not_eq_true', ← Weigh.approx_iff rfl h₁ h₃ h₄ hF h₅ reached d]
  exact ⟨fun h => h reached, fun h _ => h⟩

end Exact
end LerProof
