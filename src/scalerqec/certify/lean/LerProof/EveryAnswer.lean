import LerProof.EverySpoiled
import LerProof.EveryChains
import LerProof.EveryOnce
import LerProof.EveryTiers
import LerProof.EveryMeets
/-!
# What `matching` answers for errors whose curve is alone

If the errors `T` are there, and nothing spoils their curve (`Lonely`), then every lightest correction `C` of all the errors `z` has `L(C) ≠ L(z)` (`lonely_answer`).  And two different sets of
as many errors never have both a curve that is alone (`lonely_once`), so that the probabilities of the sets can be added.
-/
namespace LerProof
open DecoderProof

/-- A lightest correction of the graph is a lightest set of edges of the net. -/
theorem Net.best_light {N : Net} {s : Nat} {x : Choice} (best : N.graph.Best s x) : N.Light 0 x ∧ N.graph.syndrome x = s := by
  obtain ⟨hs, least⟩ := best
  have wt (z : Choice) : N.graph.weight z = N.wt z := by
    rw [Net.wt, (Net.names (N := N)).count]; exact Graph.weight_eq fun i hi => by rw [(Net.names (N := N)).weight i hi]
  refine ⟨fun y same => ?_, hs⟩
  have := least y (Eq.trans (Nat.eq_of_testBit_eq fun k => ?_) hs)
  · rw [wt, wt] at this; exact this
  · by_cases hk : k < N.n
    · rw [Net.seen_bit _ hk, Net.seen_bit _ hk]; exact same k hk
    · rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (Net.seen_lt y) (Nat.pow_le_pow_right (by decide) (Nat.le_of_not_lt hk))),
        Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (Net.seen_lt x) (Nat.pow_le_pow_right (by decide) (Nat.le_of_not_lt hk)))]

namespace Memory.Ways
open DecoderProof

variable {W : Weights} {d r : Nat}

/-- Every edge weighs at least as much as the levels that it crosses. -/
theorem edge_cover (flat : ∀ δ ∈ kinds, δ.1 = 1 → W.kind δ = W.level) (odd : d % 2 = 1) (hd : 2 ≤ d) (i a b : Nat) (join : (heavy W d r).joins i a b = true) :
    cover (nodeLevel d r) d (W.ledge d) a b ≤ (heavy W d r).w i := by
  obtain ⟨e, he, rfl, ends⟩ := joins_step (d := d) (r := r) join
  have sym : cover (nodeLevel d r) d (W.ledge d) a b = cover (nodeLevel d r) d (W.ledge d) (Memory.number d r e.1) (Memory.number d r e.2) := by
    rcases ends with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · rfl
    · exact lsum_congr fun l _ => by rw [between_comm]
  rw [sym, heavy_w he]
  have low := level_first (r := r) odd hd he
  have high := level_second (r := r) odd hd he
  have cross (l : Nat) : LerProof.between (nodeLevel d r) l (Memory.number d r e.1) (Memory.number d r e.2) = (decide (l < e.1.1) ^^ decide (l < e.2.1)) := by
    show (decide (l < nodeLevel d r _) ^^ decide (l < nodeLevel d r _)) = _
    rw [low, high]
  obtain ⟨g₁, g₂, g₃, g₄, g₅⟩ := step_ends odd he
  by_cases flat' : e.2.1 = e.1.1
  · refine Int.le_trans (Int.le_of_eq (Eq.trans (lsum_congr (g := fun _ => 0) fun l _ => ?_) (lsum_zero _))) (Int.natCast_nonneg _)
    simp only [cross, flat', Bool.xor_self, Bool.false_eq_true, if_false]
  · have up : e.2.1 = e.1.1 + 1 := by omega
    rw [weight_up odd flat he up]
    refine Int.le_of_eq (Eq.trans (lsum_congr (g := fun l => if l = e.1.1 then (W.ledge d e.1.1 : Int) else 0) fun l _ => ?_) (lsum_one (by omega) _))
    simp only [cross, up]
    by_cases h : l = e.1.1
    · subst h; simp
    · rw [if_neg h, if_neg]
      by_cases h' : l < e.1.1
      · simp [h', Nat.lt_succ_of_lt h']
      · simp [h', show ¬l < e.1.1 + 1 by omega]

/-- What all lightest corrections do that are seen by the changes and `L` of `v`. -/
def Differs (W : Weights) (d r v : Nat) : Prop :=
  ∀ y, (heavy W d r).graph.Best (v % 2 ^ (net d r).n) y → (heavy W d r).graph.observables y ≠ v / 2 ^ (net d r).n

/-- **All lightest corrections have `L(C) ≠ L(z)`** if the curve of `T` is alone among the errors `z`. -/
theorem lonely_answer {h j c ρ : Nat} (plain : W.Plain d h j c) (odd : d % 2 = 1) (hd : 3 ≤ d) (hρ : 0 < ρ) {T : List (Point × Point)} {K : LerProof.Curve (heavy W d r) (nodeLevel d r) d}
    (traced : Traced W d r h c T K) {z : Choice} (alone : K.Lonely (sides W d r plain.1 odd hd) ρ c (W.ledge d) z) : Differs W d r (pick (signs d r) z) := by
  intro x best same
  have marks := heavy_marks (W := W) (d := d) (r := r) z
  have lt : (heavy W d r).graph.syndrome z < 2 ^ (net d r).n := Net.seen_lt (N := heavy W d r) z
  rw [pick_signs odd (by omega), marks.1, marks.2] at best same
  rw [Nat.mul_add_mod, Nat.mod_eq_of_lt lt] at best
  rw [Nat.mul_add_div (Nat.two_pow_pos _), Nat.div_eq_of_lt lt, Nat.add_zero] at same
  obtain ⟨light, seen⟩ := Net.best_light best
  refine alone.differs hρ (by omega) (heavy_ok plain.1 odd (by omega)) (edge_cover plain.2.1 odd (by omega)) (fun l hl _ => Nat.le_of_eq (traced.weigh l hl)) level_far level_near
    traced.wins light (fun a ha => ?_) ?_
  · rw [← Net.seen_bit _ ha, ← Net.seen_bit _ ha, seen]
  · rw [← Net.flips_bit, ← Net.flips_bit, same]

/-- **Only one set of `h` errors is alone.** -/
theorem lonely_once {h j c ρ : Nat} (plain : W.Plain d h j c) (odd : d % 2 = 1) (hd : 3 ≤ d) (hρ : 0 < ρ) {T T' : List (Point × Point)} {K K' : LerProof.Curve (heavy W d r) (nodeLevel d r) d}
    (traced : Traced W d r h c T K) (traced' : Traced W d r h c T' K') (all : ∀ e ∈ T, e ∈ steps d r) (all' : ∀ e ∈ T', e ∈ steps d r) {z : Choice}
    (alone : K.Lonely (sides W d r plain.1 odd hd) ρ c (W.ledge d) z) (alone' : K'.Lonely (sides W d r plain.1 odd hd) ρ c (W.ledge d) z) : T = T' := by
  have same := alone.once alone' hρ (by omega) (traced.count.trans traced'.count.symm) traced.weigh traced'.weigh traced.wins traced'.wins traced.small traced'.small
  rw [traced.errors, traced'.errors] at same
  clear alone alone' traced traced'
  induction T generalizing T' with
  | nil => cases T' with
    | nil => rfl
    | cons e T' => cases same
  | cons e T ih => cases T' with
    | nil => cases same
    | cons e' T' =>
      rw [List.map_cons, List.map_cons, List.cons.injEq] at same
      rw [index_inj (all _ List.mem_cons_self) (all' _ List.mem_cons_self) same.1, ih (fun e he => all e (List.mem_cons_of_mem _ he)) (fun e he => all' e (List.mem_cons_of_mem _ he)) same.2]

end Memory.Ways
end LerProof
