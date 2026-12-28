import LerProof.DrawnCircuit
import LerProof.DrawnRule
import LerProof.Acting
import DecoderProof.Lightest
import LerProof.Union
/-!
# Limits from both sides for the cluster route, from draws of halves of logical operators

The union bound of the cluster route (`ler_le_union`) sums over a list: all sets of `⌈w / 2⌉` marks of all irreducible
logical operators with `w ≤ top` marks.  A decoder that answers with the fewest marks can only fail if the pattern of
faults contains one of these sets, or if more than `top / 2` marks were flipped.  The sum `U` counts a failure once for
each set that it contains.  Draws from the same list (`Drawn.drawBy`) tell how much of `U` is really there.

Whether a pattern is a failure is decided by the contract of the decoder, and not by running one.  Let `y` be the marks
that were flipped an odd number of times.

* `Graph.Sure`: every lightest explanation of the syndrome of `y` has other observables.  Then every decoder within the
  contract fails.
* `Graph.Maybe`: some lightest explanation has other observables.  Otherwise no decoder within the contract fails.

`cluster_drawn` is the statement for the numbers of accepted draws: the logical error rate of each decoder within the
contract lies between the lower limit and the upper limit plus the probability of more than `top / 2` faults, or the numbers
are unlikely.

In `Acting.drawn`, what is assumed about the list is written out as conditions: every half of every operator is an item
(`Complete`), no item has a mark twice, the prices of the items cover the faults, and `U` is at least the sum of the
products.  The rule may be any function that names an item inside the pattern whenever a possible failure contains one
(`Selects`).  `Acting.drawn_union` has the conditions of `ler_le_union` instead, which a certificate of the cluster route
proves: then there is such a list, and any `U` that is at least the first part of the union bound will do.

The noisy operations are any list of channels that acts like the noise of the circuit (`Acting`): the theorems hold for every
such list.  `Circuit.symptomChannels` is one, computed from the circuit.
-/
namespace LerProof
open DecoderProof

end LerProof
namespace DecoderProof.Graph.Maybe
open LerProof
variable {G : Graph} {κ : Nat} {y : Choice}

/-- Some decoder within the contract errs on a possible failure. -/
theorem decoder (h : G.Maybe κ y) : ∃ D, MinWeight G D κ ∧ D (G.syndrome y) ≠ G.observables y := by
  obtain ⟨x, best, wrong⟩ := h
  refine ⟨fun s => if s = G.syndrome y then G.observables x else lightest G s, fun s hs => ?_, ?_⟩
  · by_cases e : s = G.syndrome y
    · subst e; exact ⟨x, best, (if_pos rfl).symm⟩
    · obtain ⟨x', hx', ho⟩ := (lightest_minWeight G).mono (Nat.zero_le κ) s hs
      exact ⟨x', hx', ho.trans (if_neg e).symm⟩
  · show (if G.syndrome y = G.syndrome y then G.observables x else lightest G (G.syndrome y)) ≠ _
    rw [if_pos rfl]; exact wrong

/-- **Half of a logical operator**, for every possible failure, if all marks weigh the same. -/
theorem half {c : Nat} (weight : ∀ g ∈ G, g.w = c) (hκ : κ < c) (h : G.Maybe κ y) :
    ∃ z, G.Logical z ∧ (G.size z + 1) / 2 ≤ G.size fun i => z i && y i := by
  obtain ⟨D, hD, err⟩ := h.decoder
  obtain ⟨z, hz, half⟩ := hD.half err
  exact ⟨z, hz, half_size weight hκ half⟩

end DecoderProof.Graph.Maybe
namespace LerProof
open DecoderProof
variable {G : Graph} {κ : Nat} {y : Choice}

namespace Symptoms
open Chance Drawn
variable {price : Nat → Rat} {G : Graph}

variable {c κ top m : Nat} {F : Nat → List Nat}

/-- Every irreducible logical operator with `w ≤ top` marks is written as a list, and every part of this list with
`⌈w / 2⌉` entries is an item. -/
def Complete (G : Graph) (top m : Nat) (F : Nat → List Nat) : Prop :=
  ∀ z, G.Logical z → G.size z ≤ top → ∃ L : List Nat, z = picked L ∧ ∀ P ∈ parts L ((G.size z + 1) / 2), ∃ j < m, F j = P

/-- The rule names an item inside the pattern whenever a possible failure contains one. -/
def Selects (G : Graph) (κ m : Nat) (F : Nat → List Nat) (rule : Tally → Nat) : Prop :=
  ∀ n : Tally, G.Maybe κ n.odd → (∃ j < m, ∀ i ∈ F j, 0 < n i) → rule n < m ∧ ∀ i ∈ F (rule n), 0 < n i

/-- A possible failure contains an item of a complete list, or more than `top / 2` marks were flipped. -/
theorem covered (weight : ∀ g ∈ G, g.w = c) (hκ : κ < c) (complete : Complete G top m F) {y : Choice}
    (maybe : G.Maybe κ y) :
    (∃ j < m, ∀ i ∈ F j, y i = true) ∨ ∃ P ∈ subsets G.length ((top + 2) / 2), ∀ i ∈ P, y i = true := by
  obtain ⟨z, hz, half⟩ := maybe.half weight hκ
  by_cases hw : G.size z ≤ top
  · obtain ⟨L, e, items⟩ := complete z hz hw
    have both : (fun i => z i && y i) = picked (L.filter y) := funext fun i => by
      rw [e, Bool.eq_iff_iff]; simp [picked]
    rw [both] at half
    obtain ⟨P, hP, all⟩ := exists_part (Nat.le_trans half (tot_picked_le _ _))
    obtain ⟨j, hj, e'⟩ := items P hP
    exact .inl ⟨j, hj, fun i hi => all i (e' ▸ hi)⟩
  · refine .inr (exists_subset (Nat.le_trans (Nat.le_trans (by omega) half) (tot_mono fun i _ => ?_)))
    cases h : z i <;> simp [h]

/-! ## The list of the certificate -/

/-- A sum over the entries of a list, by their numbers. -/
private theorem rsum_getD (l : List (List Nat)) (f : List Nat → Rat) :
    rsum (List.range l.length) (fun j => f (l.getD j [])) = rsum l f := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [List.length_cons, List.range_succ_eq_map, rsum_cons, rsum_map]
    simp only [List.getD_cons_zero, List.getD_cons_succ, Nat.succ_eq_add_one, ih, rsum_cons]

/-- An entry of a list by its number. -/
private theorem getD_eq {l : List (List Nat)} {j : Nat} (h : j < l.length) : l.getD j [] = l[j] := by
  first
    | simp [List.getD_eq_getElem?_getD, h]
    | simp [List.getD, List.getElem?_eq_getElem h]

/-- **The list behind the union bound.**  If there are at most `N w` irreducible logical operators with `w` marks, for
`w ≤ top`, there is a complete list of halves without repeated marks, and with the price `q` for each mark of the graph the
products of the prices add up to at most the first part of the union bound. -/
theorem exists_list {q : Rat} (h₀ : 0 ≤ q) (price₀ : ∀ i, 0 ≤ price i) {N : Nat → Nat}
    (count : ∀ w ≤ top, G.AtMost w (N w)) : ∃ 𝓗 : List (List Nat),
      Complete G top 𝓗.length (fun j => 𝓗.getD j []) ∧ (∀ j < 𝓗.length, (𝓗.getD j []).Nodup) ∧
      rsum (List.range 𝓗.length) (fun j => wgt (fun i => if i < G.length then q else price i) (𝓗.getD j [])) ≤
        rsum (List.range (top + 1)) fun w => ((N w * choose w ((w + 1) / 2) : Nat) : Rat) * q ^ ((w + 1) / 2) := by
  obtain ⟨𝓛, h𝓛⟩ := Classical.axiomOfChoice (r := fun w 𝓛 => w ≤ top → (𝓛 : List (List Nat)).length ≤ N w ∧
    (∀ F ∈ 𝓛, F.Nodup ∧ F.length = w) ∧ ∀ z, G.Logical z → G.size z = w → ∃ F ∈ 𝓛, z = picked F) fun w => by
      by_cases hw : w ≤ top
      · obtain ⟨𝓛, h⟩ := count w hw; exact ⟨𝓛, fun _ => h⟩
      · exact ⟨[], fun h => absurd h hw⟩
  let inside (w : Nat) := (𝓛 w).filter fun F => F.all fun i => decide (i < G.length)
  let halves := (List.range (top + 1)).flatMap fun w => (inside w).flatMap fun F => parts F ((w + 1) / 2)
  have mem {w : Nat} {F : List Nat} (h : F ∈ inside w) : F ∈ 𝓛 w ∧ ∀ i ∈ F, i < G.length := by
    simpa [inside] using h
  have entry {P : List Nat} (hP : P ∈ halves) : ∃ j < halves.length, halves.getD j [] = P := by
    obtain ⟨j, hj, e⟩ := List.mem_iff_getElem.1 hP
    exact ⟨j, hj, by rw [getD_eq hj, e]⟩
  have nodup {P : List Nat} (hP : P ∈ halves) : P.Nodup := by
    obtain ⟨w, hw, hP⟩ := List.mem_flatMap.1 hP
    obtain ⟨F, hF, hP⟩ := List.mem_flatMap.1 hP
    have := List.mem_range.1 hw
    exact ((h𝓛 w (by omega)).2.1 F (mem hF).1).1.sublist (mem_parts hP).1
  refine ⟨halves, fun z hz hw => ?_, fun j hj => ?_, ?_⟩
  · obtain ⟨F, hF, e⟩ := (h𝓛 _ hw).2.2 z hz rfl
    have all : ∀ i ∈ F, i < G.length := fun i hi => hz.inside i (by rw [e]; simpa [picked] using hi)
    refine ⟨F, e, fun P hP => entry (List.mem_flatMap.2 ⟨G.size z, List.mem_range.2 (by omega),
      List.mem_flatMap.2 ⟨F, ?_, hP⟩⟩)⟩
    simpa [inside, hF] using all
  · exact nodup (by rw [getD_eq hj]; exact List.getElem_mem hj)
  · rw [rsum_getD halves (wgt fun i => if i < G.length then q else price i), rsum_flatMap]
    refine rsum_le fun w hw => ?_
    obtain ⟨len, ok, _⟩ := h𝓛 w (by have := List.mem_range.1 hw; omega)
    refine halves_le (fun i => ?_) h₀ (Nat.le_trans (List.length_filter_le _ _) len) fun F hF =>
      ⟨(ok F (mem hF).1).2, fun i hi => ?_⟩
    · split
      · exact h₀
      · exact price₀ i
    · rw [if_pos ((mem hF).2 i hi)]; exact Rat.le_refl

end Symptoms

namespace Acting
open Chance Drawn Symptoms
variable {C : Circuit} {dets obs : List Nat} {price : Nat → Rat} {cs : List Channel}
  (acting : Acting C dets obs price cs) {G : Graph} (same : dets = G.map (·.dets) ∧ obs = G.map (·.obs))
variable {c κ top m : Nat} {F : Nat → List Nat} {q : Nat → Nat → Rat} {U T : Rat} {rule : Tally → Nat}

include same acting in
/-- **What the numbers of draws prove, for the cluster route.**  All marks weigh the same, and the tolerance of the decoder
is less than that.  The list is complete up to `top`, no item has a mark twice, the prices of each item cover the prices of
the symptoms, `U` is at least the sum of the products, and the rule names an item inside each possible failure that
contains one.  Then the logical error rate of each decoder within the contract lies between the lower limit and the upper
limit plus the probability of more than `top / 2` faults, or the numbers `a` and `b` of accepted draws are unlikely. -/
theorem drawn (weight : ∀ g ∈ G, g.w = c) (hκ : κ < c) (complete : Complete G top m F) (nodup : ∀ j < m, (F j).Nodup)
    (hq : ∀ j i, price i ≤ q j i) (hU : rsum (List.range m) (fun j => wgt (q j) (F j)) ≤ U) (pos : 0 < U)
    (hT : rsum (List.range G.length) price ≤ T) (selects : Selects G κ m F rule) {n a b : Nat} {δ lo hi : Rat}
    (h₁ : LowerLimit U n a δ lo) (h₂ : UpperLimit U n b δ hi) {D : Nat → Nat} (hD : MinWeight G D κ) :
    (lo ≤ C.ler D ∧ C.ler D ≤ hi + power T ((top + 2) / 2)) ∨
      (drawBy C.den m F q U rule cs).Unlikely n a b (Sure G κ) (Maybe G κ) δ := by
  have priced (j i : Nat) : (load i cs : Rat) / C.den ≤ q j i := Rat.le_trans (acting.priced i) (hq j i)
  have proper : (drawBy C.den m F q U rule cs).Proper := drawBy_proper acting.exclusive priced hU
  have cancel (v : Rat) : U * (v / U) = v := by rw [Rat.mul_comm]; exact Rat.div_mul_cancel (Rat.ne_of_gt pos)
  obtain ⟨low, high⟩ := acting.between same hD
  refine proper.limits_tail ?_ ?_ h₁ h₂
  · -- from below: a draw is accepted at most as often as the law says
    have := drawBy_le (m := m) (F := F) (U := U) (rule := rule) acting.exclusive priced (Rat.le_of_lt pos)
      fun n => G.Sure κ n.odd
    have := Rat.mul_le_mul_of_nonneg_left this (Rat.le_of_lt pos)
    rw [cancel] at this
    exact Rat.le_trans this low
  · -- from above: the possible failures that contain an item, and the patterns with many faults
    let inside (y : Choice) : Prop := G.Maybe κ y ∧ ∃ j < m, ∀ i ∈ F j, y i = true
    have split := Rat.le_trans (acting.law.pr_mono (B := fun n => inside n.odd ∨
      ∃ P ∈ subsets G.length ((top + 2) / 2), ∀ i ∈ P, n.odd i = true) fun n maybe =>
        (covered weight hκ complete maybe).imp (fun h => ⟨maybe, h⟩) id) (acting.law.pr_or _ _)
    have many := Rat.le_trans (acting.many G.length ((top + 2) / 2))
      (power_mono (rsum_nonneg fun i _ => acting.price_nonneg i) hT ((top + 2) / 2))
    have odd (n : Tally) (i : Nat) (h : n.odd i = true) : 0 < n i := by
      have : n i % 2 = 1 := by simpa [Tally.odd] using h
      omega
    have law := drawBy_law (m := m) (F := F) (U := U) (rule := rule) priced (A := fun n => inside n.odd)
      fun n ⟨maybe, j, hj, all⟩ =>
      have ⟨lt, flipped⟩ := selects n maybe ⟨j, hj, fun i hi => odd n i (all i hi)⟩
      ⟨lt, nodup _ lt, flipped⟩
    have less : (drawBy C.den m F q U rule cs).Pr (Accepted fun n => inside n.odd) ≤
        (drawBy C.den m F q U rule cs).Pr (Maybe G κ) := proper.pr_mono fun r hr => by
      cases r with
      | none => exact hr
      | some n => exact hr.1
    have less := Rat.mul_le_mul_of_nonneg_left less (Rat.le_of_lt pos)
    rw [law, cancel] at less
    grind

include same acting in
/-- **Draws from the list of the certificate.**  Under the conditions of `ler_le_union` there is a list of halves of logical
operators, complete up to `top`, such that draws from it with any `U` that is at least the first part of the union bound
prove limits from both sides: for every rule that names an item inside each possible failure that contains one, the
logical error rate of each decoder within the contract lies between the lower limit and the upper limit plus the
probability of more than `top / 2` faults, or the numbers of accepted draws are unlikely. -/
theorem drawn_union (weight : ∀ g ∈ G, g.w = c) (hκ : κ < c) {q : Rat} (h₀ : 0 ≤ q) (hq : ∀ i < G.length, price i ≤ q)
    (hT : rsum (List.range G.length) price ≤ T) {N : Nat → Nat} (count : ∀ w ≤ top, G.AtMost w (N w)) :
    ∃ (m : Nat) (F : Nat → List Nat) (prices : Nat → Rat), Complete G top m F ∧
      ∀ {U : Rat}, 0 < U → unionBound q T top N ≤ U + power T ((top + 2) / 2) →
      ∀ {rule : Tally → Nat}, Selects G κ m F rule → ∀ {n a b : Nat} {δ lo hi : Rat}, LowerLimit U n a δ lo →
      UpperLimit U n b δ hi → ∀ {D : Nat → Nat}, MinWeight G D κ →
        (lo ≤ C.ler D ∧ C.ler D ≤ hi + power T ((top + 2) / 2)) ∨
          (drawBy C.den m F (fun _ => prices) U rule cs).Unlikely n a b (Sure G κ) (Maybe G κ) δ := by
  obtain ⟨𝓗, complete, nodup, total⟩ := exists_list (G := G) (top := top) h₀ acting.price_nonneg count
  refine ⟨𝓗.length, fun j => 𝓗.getD j [], fun i => if i < G.length then q else price i, complete,
    fun pos hU _ selects _ _ _ _ _ _ h₁ h₂ _ hD => ?_⟩
  refine acting.drawn same weight hκ complete nodup (fun _ i => ?_) (Rat.le_trans total ?_) pos hT selects h₁ h₂ hD
  · split
    · rename_i lt; exact hq i lt
    · exact Rat.le_refl
  · unfold unionBound at hU
    grind

end Acting

end LerProof
