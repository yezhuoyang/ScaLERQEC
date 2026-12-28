import LerProof.DrawnCircuit
import LerProof.DrawnRule
/-!
# The logical error rate of one decoder, from draws

`DrawnCircuit` judges a pattern of faults by the contract alone: `Sure` if every decoder within the contract fails on it,
`Maybe` if some decoder does.  The two events differ whenever a syndrome has lightest corrections with different
observables, and at even distance that is the rule.  Then the limits for all decoders at once are far apart.

One decoder has one answer for each syndrome, so for one decoder `D` there is one event: *`D` is wrong on the pattern*
(`Drawn.Wrong`).  The law of a draw then gives an identity, not two inequalities:

    C.ler D = U * Pr[the draw is accepted and D is wrong on its pattern]

for every decoder within the contract (`LocalTables.draw_decoder`), since a pattern on which such a decoder is wrong is a
possible failure and therefore contains a set of the list.  For any decoder at all, the right side is a lower limit
(`LocalTables.draw_decoder_le`): its failures on patterns that contain no set of the list are not drawn.

The answer of a decoder may depend on all detectors.  The marks of the chain route are the edges of one part of the
matching graph, and a pattern of marks tells the detectors of this part only.  So here the identity is about decoders
that read only these detectors (`reads`): the answer to a syndrome is the answer to its part.  A matching decoder on a
graph that falls into parts is of this kind.  In the cluster route the marks tell all detectors (`DrawnListed`).

`Graph.least` is a decoder that is defined by a specification without a choice: of the observables that the lightest
explanations of a syndrome flip, it answers the least one, as a number.  It keeps the contract (`Graph.least_minWeight`).
So its verdict on a pattern is defined in Lean, and a program that judges the draws can be compared with the definition.
For a part of a graph it is `Graph.leastOn`, which reads only the detectors of the part and keeps the contract for the whole
graph (`Graph.leastOn_reads`, `Graph.leastOn_minWeight`).  Both have the same rate (`LocalTables.ler_least`), so the identity
holds for `Graph.least` of the whole graph without a hypothesis on a decoder (`LocalTables.draw_least`).

That a program which counts the draws on which `D` is wrong computes `D`, and that the draws follow the law, is not
proved here.
-/
namespace LerProof
open DecoderProof

/-! ## Limits with a rest, and limits from one side -/

/-- Equal numbers are in order. -/
theorem le_of_eq {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

namespace Chance
variable {α : Type} {x : Chance α} {n : Nat}

/-- **Confidence, with a rest.**  Let `value` lie between `U` times the probability of one event and `U` times the
probability of another one plus a rest.  A rule that reports limits for all possible numbers of draws reports wrong ones
with a probability of at most `2 δ`. -/
theorem Proper.confidence_tail (h : x.Proper) (A B : α → Prop) {U value rest δ : Rat} (hδ : 0 ≤ δ)
    {lower upper : Nat → Rat} (below : U * x.Pr A ≤ value) (above : value ≤ U * x.Pr B + rest)
    (h₁ : ∀ a ≤ n, LowerLimit U n a δ (lower a)) (h₂ : ∀ b ≤ n, UpperLimit U n b δ (upper b)) :
    Pr (shots x n) (fun l => ¬ (lower (number A l) ≤ value ∧ value ≤ upper (number B l) + rest)) ≤ δ + δ := by
  refine Rat.le_trans ((shots_proper h n).pr_mono fun l wrong => ?_) (h.confidence A B hδ h₁ h₂)
  rintro ⟨low, high⟩
  exact wrong ⟨Rat.le_trans low below, by grind⟩

/-- **A lower limit alone.**  If `value` is at least `U` times the probability of an event, it is at least the lower limit,
or so many draws with this event are unlikely. -/
theorem Proper.lower (h : x.Proper) {A : α → Prop} {U value lo δ : Rat} {a : Nat} (below : U * x.Pr A ≤ value)
    (h₁ : LowerLimit U n a δ lo) : lo ≤ value ∨ Pr (shots x n) (fun l => a ≤ number A l) ≤ δ := by
  by_cases low : lo ≤ value
  · exact .inl low
  · refine .inr (Rat.le_trans (atLeast_number h A n a) (h₁ _ (h.pr_nonneg A) (h.pr_le_one A) ?_))
    exact Std.lt_of_le_of_lt below (Rat.not_le.1 low)

end Chance

/-! ## One decoder -/

namespace Drawn
open Chance

/-- The draw is accepted, and the decoder `D` is wrong on its pattern: what `D` answers to the syndrome of the marks that
were flipped an odd number of times is not what these marks flip. -/
def Wrong (G : Graph) (D : Nat → Nat) : Option Tally → Prop :=
  Accepted fun n => D (G.syndrome n.odd) ≠ G.observables n.odd

variable {den m : Nat} {q : Nat → Rat} {U : Rat} {𝓕 : List (List Nat)} {cs : List Channel}

/-- A larger event is accepted at least as often. -/
theorem draw_mono (hc : Exclusive den cs) (hq : ∀ i, (load i cs : Rat) / den ≤ q i) (hU : 0 ≤ U) {A B : Tally → Prop}
    (hAB : ∀ n, A n → B n) : (draw den q U 𝓕 cs).Pr (Accepted A) ≤ (draw den q U 𝓕 cs).Pr (Accepted B) := by
  show draw den q U 𝓕 cs (fun r => ind (Accepted A r)) ≤ draw den q U 𝓕 cs (fun r => ind (Accepted B r))
  rw [draw_eq hq (ind_false id), draw_eq hq (ind_false id), Rat.div_def, Rat.div_def]
  refine Rat.mul_le_mul_of_nonneg_right ((noise_proper hc).mono fun n => ?_) ?_
  · split
    · exact Rat.le_refl
    · exact ind_mono (hAB n)
  · by_cases h : U = 0
    · rw [h, Rat.inv_zero]; exact Rat.le_refl
    · exact Rat.le_of_lt (Rat.inv_pos.2 (Rat.lt_of_le_of_ne hU (Ne.symm h)))

/-- The same for draws that are accepted by a rule. -/
theorem drawBy_mono {F : Nat → List Nat} {q : Nat → Nat → Rat} {rule : Tally → Nat} (hc : Exclusive den cs)
    (hq : ∀ j i, (load i cs : Rat) / den ≤ q j i) (hU : 0 ≤ U) {A B : Tally → Prop} (hAB : ∀ n, A n → B n) :
    (drawBy den m F q U rule cs).Pr (Accepted A) ≤ (drawBy den m F q U rule cs).Pr (Accepted B) := by
  show drawBy den m F q U rule cs (fun r => ind (Accepted A r)) ≤ drawBy den m F q U rule cs (fun r => ind (Accepted B r))
  rw [drawBy_eq hq (ind_false id), drawBy_eq hq (ind_false id), Rat.div_def, Rat.div_def]
  refine Rat.mul_le_mul_of_nonneg_right ((noise_proper hc).mono fun n => ?_) ?_
  · split
    · exact ind_mono (hAB n)
    · exact Rat.le_refl
  · by_cases h : U = 0
    · rw [h, Rat.inv_zero]; exact Rat.le_refl
    · exact Rat.le_of_lt (Rat.inv_pos.2 (Rat.lt_of_le_of_ne hU (Ne.symm h)))

end Drawn

/-! ## A decoder without a choice -/

end LerProof
namespace DecoderProof.Graph
open LerProof

/-- Some lightest explanation of the syndrome `s` flips the observables `l`. -/
def Lightest (G : Graph) (s l : Nat) : Prop := ∃ x, G.Best s x ∧ G.observables x = l

/-- A property of numbers that holds for some number holds for a least one. -/
private theorem exists_least {P : Nat → Prop} (h : ∃ l, P l) : ∃ l, P l ∧ ∀ k, P k → l ≤ k := by
  obtain ⟨l, hl⟩ := h
  induction l using Nat.strongRecOn with
  | _ l ih =>
    by_cases least : ∀ k, P k → l ≤ k
    · exact ⟨l, hl, least⟩
    · obtain ⟨k, hk⟩ := Classical.not_forall.1 least
      obtain ⟨pk, lt⟩ := Classical.not_imp.1 hk
      exact ih k (Nat.lt_of_not_le lt) pk

open Classical in
/-- **The decoder that answers with the least observables of a lightest explanation.**  The observables are a bit mask,
and so a number.  Unlike the contract `MinWeight`, this fixes the answer for every syndrome.  A syndrome without an
explanation gets the answer `0`. -/
noncomputable def least (G : Graph) (s : Nat) : Nat :=
  if h : ∃ l, G.Lightest s l then Classical.choose (exists_least h) else 0

/-- The answer belongs to a lightest explanation, and no lightest explanation flips less. -/
theorem least_spec (G : Graph) {s l : Nat} (h : G.Lightest s l) : G.Lightest s (G.least s) ∧ G.least s ≤ l := by
  have some : ∃ l, G.Lightest s l := ⟨l, h⟩
  have spec := Classical.choose_spec (exists_least some)
  rw [least, dif_pos some]
  exact ⟨spec.1, spec.2 l h⟩

/-- This decoder keeps the contract of minimum weight. -/
theorem least_minWeight (G : Graph) : MinWeight G G.least := fun s hs =>
  have ⟨x, best, _⟩ := lightest_minWeight G s hs
  (G.least_spec ⟨x, best, rfl⟩).1

/-! ### The same decoder on a part of the graph -/

/-- **The decoder `Graph.least` for a part of a graph.**  It reads only the detectors that the part touches
(`leastOn_reads`), and answers with the least observables of a lightest explanation of them by edges of the part. -/
noncomputable def leastOn (G : Graph) (s : Nat) : Nat := G.least (s &&& G.touched)

/-- It reads only the detectors of the part. -/
theorem leastOn_reads (G : Graph) (s : Nat) : G.leastOn s = G.leastOn (s &&& G.touched) := by
  rw [leastOn, leastOn, Nat.and_assoc, Nat.and_self]

/-- What edges of the part flip is not cut. -/
theorem leastOn_syndrome (G : Graph) (y : Choice) : G.leastOn (G.syndrome y) = G.least (G.syndrome y) := by
  rw [leastOn, syndrome_touched]

variable {G₁ G₂ : Graph} (split : Splits G₁.touched G₁ G₂)
include split

/-- If the other edges touch neither the part nor an observable, the lightest explanations on the whole graph flip the same
observables as those on the part. -/
theorem lightest_part {s : Nat} (hs : Reaches (G₁ ++ G₂) s) (l : Nat) :
    Lightest (G₁ ++ G₂) s l ↔ G₁.Lightest (s &&& G₁.touched) l := by
  constructor
  · rintro ⟨x, best, rfl⟩
    have ⟨best, same⟩ := Best.part split best
    exact ⟨x, best, same.symm⟩
  · rintro ⟨x, best, rfl⟩
    exact Best.whole split hs best

/-- **On each syndrome that has an explanation, `Graph.least` for the whole graph answers the same as for the part.** -/
theorem least_part {s : Nat} (hs : Reaches (G₁ ++ G₂) s) : least (G₁ ++ G₂) s = G₁.leastOn s := by
  obtain ⟨x, best⟩ := exists_best (G₁ ++ G₂) hs
  have whole : Lightest (G₁ ++ G₂) s _ := ⟨x, best, rfl⟩
  have part := (lightest_part split hs _).1 whole
  have a := least_spec (G₁ ++ G₂) whole
  have b := least_spec G₁ part
  exact Nat.le_antisymm (least_spec (G₁ ++ G₂) ((lightest_part split hs _).2 b.1)).2
    (least_spec G₁ ((lightest_part split hs _).1 a.1)).2

/-- **This decoder keeps the contract for the whole graph.**  The contract says nothing about syndromes without an
explanation. -/
theorem leastOn_minWeight : MinWeight (G₁ ++ G₂) G₁.leastOn := fun s hs =>
  least_part split hs ▸ least_minWeight (G₁ ++ G₂) s hs

end DecoderProof.Graph
namespace LerProof
open DecoderProof
variable {G₁ G₂ : Graph} (split : Splits G₁.touched G₁ G₂)

/-! ## The chain route -/

namespace LocalTables
open Chance (number LowerLimit UpperLimit shots_proper)
variable {C : LocalTables} {near far : C.Ref} {P : Backward} {F : Tables.Frame} {G₁ G₂ : Graph} {Ci : Circuit}

/-- What a run shows of the part: the edges that were flipped tell its detectors, and the observable. -/
private theorem shown_part (h : C.Sites near far) (hC : P.Checked C.base F G₁ G₂ Ci) {s l : Nat} {y : Choice}
    (shown : Backward.Shown P G₁ Ci s l y) : s &&& G₁.touched = G₁.syndrome y ∧ l = G₁.observables y := by
  obtain ⟨m, seen, rfl, rfl⟩ := shown
  have hs := Tables.sizes_sound h.base
  obtain ⟨_, inside⟩ := hC.names hs
  obtain ⟨part, obs⟩ := hC.seen hs seen
  refine ⟨?_, obs⟩
  rw [← touched_inside inside, Nat.and_comm G₁.touched, ← Nat.and_assoc, part, syndrome_touched]

/-- The other edges of the graph touch neither the part nor the observable. -/
theorem splits (h : C.Sites near far) (hC : P.Checked C.base F G₁ G₂ Ci) : Splits G₁.touched G₁ G₂ := by
  have hs := Tables.sizes_sound h.base
  have within := touched_inside (hC.names hs).2
  obtain ⟨forest, framed⟩ := hC.framed hs
  simp only [Tables.frameOk, Bool.and_eq_true, List.all_eq_true, Nat.beq_eq, Tables.mask_eq] at framed
  refine ⟨fun g hg => ?_, fun g hg => ?_⟩
  · obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 hg
    have one : G₁.syndrome (only i) = G₁[i].dets := by
      rw [Graph.syndrome_eq, pick_only]; simp [List.getD, hi]
    exact one ▸ syndrome_touched G₁ (only i)
  · have ⟨dets, obs⟩ := framed.1.2 g hg
    refine ⟨?_, obs⟩
    rw [← within, Nat.and_comm G₁.touched, ← Nat.and_assoc, show g.dets &&& F.part = 0 from dets, Nat.zero_and]

/-- The syndrome of each run has an explanation. -/
private theorem shown_reaches (h : C.Sites near far) (hC : P.Checked C.base F G₁ G₂ Ci) {s l : Nat} {y : Choice}
    (shown : Backward.Shown P G₁ Ci s l y) : Reaches (G₁ ++ G₂) s := by
  classical
  have hs := Tables.sizes_sound h.base
  refine Classical.byContradiction fun out => ?_
  -- the contract allows any answer to a syndrome without an explanation, but the part explains the answer
  have free : MinWeight (G₁ ++ G₂) (fun s => if Reaches (G₁ ++ G₂) s then Graph.least (G₁ ++ G₂) s else 2)
      C.base.shape.κ := fun s hs => by
    simp only [if_pos (show Reaches (G₁ ++ G₂) s from hs)]
    exact (Graph.least_minWeight _).mono (Nat.zero_le _) s hs
  obtain ⟨-, x, -, answer⟩ := hC.answers hs free shown
  rw [if_neg out] at answer
  have small : G₁.observables x &&& 1 = G₁.observables x := by
    rw [Graph.observables_eq]
    refine pick_inside (fun d hd => ?_) x
    obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hd
    obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 hg
    rw [(hC.names hs).1.obs i hi]; split <;> rfl
  rw [answer] at small
  cases small

variable (h : C.Sites near far) (apart : ∀ b ≤ C.n + 1, C.Apart near far b) (hC : P.Checked C.base F G₁ G₂ Ci) {r : Rat}
  (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {Ci' : Circuit} (below : Ci'.Below r Ci) {D : Nat → Nat}
  (reads : ∀ s, D s = D (s &&& G₁.touched))
include h apart hC h₀ h₁ below reads

/-- **The rate of one decoder is the probability of the patterns on which it is wrong**, if it reads only the detectors of
the part.  No contract is needed for this. -/
theorem noise_decoder : Ci'.ler D =
    (Drawn.noise Ci'.den (Ci'.channels G₁)).Pr fun n => D (G₁.syndrome n.odd) ≠ G₁.observables n.odd := by
  have c := coupled h apart hC h₀ h₁ below
  have proper := Drawn.noise_proper c.exclusive
  have law (A : Choice → Prop) : flipped Ci'.den (fun y => ind (A y)) (Ci'.channels G₁) quiet =
      (Drawn.noise Ci'.den (Ci'.channels G₁)).Pr fun n => A n.odd :=
    (Drawn.noise_odd Ci'.den (fun y => ind (A y)) (Ci'.channels G₁)).symm
  have same {s l : Nat} {y : Choice} (shown : Backward.Shown P G₁ Ci s l y) :
      D s ≠ l ↔ D (G₁.syndrome y) ≠ G₁.observables y := by
    obtain ⟨part, obs⟩ := shown_part h hC shown
    rw [reads s, part, obs]
  rw [Circuit.ler_expect]
  have upper := c.event_le (A := fun s l => D s ≠ l) (B := fun y => D (G₁.syndrome y) ≠ G₁.observables y)
    fun s l y shown wrong => (same shown).1 wrong
  have lower := c.event_le (A := fun s l => ¬ D s ≠ l) (B := fun y => ¬ D (G₁.syndrome y) ≠ G₁.observables y)
    fun s l y shown right wrong => right ((same shown).2 wrong)
  have all := Ci'.expect_not fun s l => D s ≠ l
  rw [law] at upper lower
  rw [proper.pr_not] at lower
  exact Rat.le_antisymm upper (by grind)

variable {U : Rat} (pos : 0 < U)
include pos

/-- **A lower limit for any decoder** that reads only the detectors of the part: it fails at least `U` times as often as a
draw is accepted on which it is wrong. -/
theorem draw_decoder_le : U * (C.draw G₁ r U Ci').Pr (Drawn.Wrong G₁ D) ≤ Ci'.ler D := by
  have c := coupled h apart hC h₀ h₁ below
  have cancel (a : Rat) : U * (a / U) = a := by rw [Rat.mul_comm]; exact Rat.div_mul_cancel (Rat.ne_of_gt pos)
  have := Rat.mul_le_mul_of_nonneg_left (Drawn.draw_le (𝓕 := C.sets) c.exclusive c.priced (Rat.le_of_lt pos)
    fun n => D (G₁.syndrome n.odd) ≠ G₁.observables n.odd) (Rat.le_of_lt pos)
  rw [cancel, ← noise_decoder h apart hC h₀ h₁ below reads] at this
  exact this

/-- **The identity for one decoder within the contract.**  Its logical error rate is `U` times the probability that a draw
is accepted and the decoder is wrong on the pattern. -/
theorem draw_decoder (hD : MinWeight (G₁ ++ G₂) D C.base.shape.κ) :
    Ci'.ler D = U * (C.draw G₁ r U Ci').Pr (Drawn.Wrong G₁ D) := by
  have c := coupled h apart hC h₀ h₁ below
  have hs := Tables.sizes_sound h.base
  have cancel (a : Rat) : U * (a / U) = a := by rw [Rat.mul_comm]; exact Rat.div_mul_cancel (Rat.ne_of_gt pos)
  -- the patterns on which the decoder is wrong and may be wrong
  let V (n : Drawn.Tally) : Prop :=
    G₁.Maybe C.base.shape.κ n.odd ∧ D (G₁.syndrome n.odd) ≠ G₁.observables n.odd
  have run : Ci'.ler D ≤ (Drawn.noise Ci'.den (Ci'.channels G₁)).Pr V := by
    rw [Circuit.ler_expect]
    have := c.event_le (A := fun s l => D s ≠ l)
      (B := fun y => G₁.Maybe C.base.shape.κ y ∧ D (G₁.syndrome y) ≠ G₁.observables y) fun s l y shown wrong => by
        obtain ⟨obs, x, best, answer⟩ := hC.answers hs hD shown
        obtain ⟨part, _⟩ := shown_part h hC shown
        exact ⟨⟨x, best, by rw [answer, ← obs]; exact wrong⟩, by rw [← part, ← reads s, ← obs]; exact wrong⟩
    exact Rat.le_trans this (le_of_eq (Drawn.noise_odd Ci'.den _ (Ci'.channels G₁)).symm)
  have law : (C.draw G₁ r U Ci').Pr (Drawn.Accepted V) = (Drawn.noise Ci'.den (Ci'.channels G₁)).Pr V / U :=
    Drawn.draw_law c.priced fun n v => sets_cover h hC n v.1
  have more : (C.draw G₁ r U Ci').Pr (Drawn.Accepted V) ≤ (C.draw G₁ r U Ci').Pr (Drawn.Wrong G₁ D) :=
    Drawn.draw_mono c.exclusive c.priced (Rat.le_of_lt pos) fun n v => v.2
  have more := Rat.mul_le_mul_of_nonneg_left more (Rat.le_of_lt pos)
  rw [law, cancel] at more
  exact Rat.le_antisymm (Rat.le_trans run more) (draw_decoder_le h apart hC h₀ h₁ below reads pos)

omit reads pos in
/-- **`Graph.least` for the whole graph has the rate of `Graph.leastOn` for the part**: they give the same answer to each
syndrome that a run can have. -/
theorem ler_least : Ci'.ler (Graph.least (G₁ ++ G₂)) = Ci'.ler G₁.leastOn := by
  have c := coupled h apart hC h₀ h₁ below
  have proper := Drawn.noise_proper c.exclusive
  have law (A : Choice → Prop) : flipped Ci'.den (fun y => ind (A y)) (Ci'.channels G₁) quiet =
      (Drawn.noise Ci'.den (Ci'.channels G₁)).Pr fun n => A n.odd :=
    (Drawn.noise_odd Ci'.den (fun y => ind (A y)) (Ci'.channels G₁)).symm
  -- both rates are the probability of the same patterns
  rw [noise_decoder h apart hC h₀ h₁ below G₁.leastOn_reads, Circuit.ler_expect]
  have same {s l : Nat} {y : Choice} (shown : Backward.Shown P G₁ Ci s l y) :
      Graph.least (G₁ ++ G₂) s ≠ l ↔ G₁.leastOn (G₁.syndrome y) ≠ G₁.observables y := by
    obtain ⟨part, obs⟩ := shown_part h hC shown
    rw [Graph.least_part (splits h hC) (shown_reaches h hC shown), G₁.leastOn_reads s, part, obs]
  have upper := c.event_le (A := fun s l => Graph.least (G₁ ++ G₂) s ≠ l)
    (B := fun y => G₁.leastOn (G₁.syndrome y) ≠ G₁.observables y) fun s l y shown wrong => (same shown).1 wrong
  have lower := c.event_le (A := fun s l => ¬ Graph.least (G₁ ++ G₂) s ≠ l)
    (B := fun y => ¬ G₁.leastOn (G₁.syndrome y) ≠ G₁.observables y)
    fun s l y shown right wrong => right ((same shown).2 wrong)
  have all := Ci'.expect_not fun s l => Graph.least (G₁ ++ G₂) s ≠ l
  rw [law] at upper lower
  rw [proper.pr_not] at lower
  exact Rat.le_antisymm upper (by grind)

omit reads in
/-- **The identity for `Graph.least`**, without a hypothesis on a decoder: the logical error rate of the decoder that
answers with the least observables of a lightest explanation is `U` times the probability that a draw is accepted and this
decoder, applied to the part, is wrong on the pattern. -/
theorem draw_least : Ci'.ler (Graph.least (G₁ ++ G₂)) = U * (C.draw G₁ r U Ci').Pr (Drawn.Wrong G₁ G₁.least) := by
  rw [ler_least h apart hC h₀ h₁ below, draw_decoder h apart hC h₀ h₁ below G₁.leastOn_reads pos
    ((Graph.leastOn_minWeight (splits h hC)).mono (Nat.zero_le _))]
  have : Drawn.Wrong G₁ G₁.leastOn = Drawn.Wrong G₁ G₁.least := by
    simp only [Drawn.Wrong, Graph.leastOn_syndrome]
  rw [this]

/-! ## Many draws -/

variable {t : Nat} (order : ∀ E ∈ C.sets, t ≤ E.length) (hU : r ^ t * C.bound near ≤ U)
include order hU

/-- **What the number of draws on which one decoder is wrong proves.**  Let `lo` and `hi` be limits for `a` and `b`
accepted draws on which the decoder `D` is wrong; one counts them, so `a = b`, unless the verdict on some draws is not
known.  Then the logical error rate of `D` lies between the limits, or the numbers are unlikely. -/
theorem drawn_decoder {n a b : Nat} {δ lo hi : Rat} (h₂ : LowerLimit U n a δ lo) (h₃ : UpperLimit U n b δ hi)
    (hD : MinWeight (G₁ ++ G₂) D C.base.shape.κ) : (lo ≤ Ci'.ler D ∧ Ci'.ler D ≤ hi) ∨
      (C.draw G₁ r U Ci').Unlikely n a b (Drawn.Wrong G₁ D) (Drawn.Wrong G₁ D) δ :=
  have e := draw_decoder h apart hC h₀ h₁ below reads pos hD
  (draw_proper h apart hC h₀ h₁ below order hU).limits (le_of_eq e.symm) (le_of_eq e) h₂ h₃

omit reads in
/-- The same from below, for any decoder that reads only the detectors of the part. -/
theorem drawn_decoder_lower (reads : ∀ s, D s = D (s &&& G₁.touched)) {n a : Nat} {δ lo : Rat}
    (h₂ : LowerLimit U n a δ lo) : lo ≤ Ci'.ler D ∨
      Chance.Pr (shots (C.draw G₁ r U Ci') n) (fun l => a ≤ number (Drawn.Wrong G₁ D) l) ≤ δ :=
  (draw_proper h apart hC h₀ h₁ below order hU).lower (draw_decoder_le h apart hC h₀ h₁ below reads pos) h₂

/-- **What the procedure is worth, for one decoder.**  A rule tells the limits for all possible numbers of accepted draws on
which the decoder is wrong.  Then `n` draws lead to limits that are wrong with a probability of at most `2 δ`. -/
theorem drawn_decoder_confidence {n : Nat} {δ : Rat} (hδ : 0 ≤ δ) {lower upper : Nat → Rat}
    (h₂ : ∀ a ≤ n, LowerLimit U n a δ (lower a)) (h₃ : ∀ b ≤ n, UpperLimit U n b δ (upper b))
    (hD : MinWeight (G₁ ++ G₂) D C.base.shape.κ) :
    Chance.Pr (shots (C.draw G₁ r U Ci') n) (fun l => ¬ (lower (number (Drawn.Wrong G₁ D) l) ≤ Ci'.ler D ∧
      Ci'.ler D ≤ upper (number (Drawn.Wrong G₁ D) l))) ≤ δ + δ := by
  have e := draw_decoder h apart hC h₀ h₁ below reads pos hD
  have := (draw_proper h apart hC h₀ h₁ below order hU).confidence (Drawn.Wrong G₁ D) (Drawn.Wrong G₁ D) hδ h₂ h₃
  rwa [← e] at this

omit reads in
/-- **What the number of draws proves for `Graph.least`**, without a hypothesis on a decoder: its logical error rate lies
between the limits, or the numbers `a` and `b` of accepted draws on which it is wrong are unlikely. -/
theorem drawn_least {n a b : Nat} {δ lo hi : Rat} (h₂ : LowerLimit U n a δ lo) (h₃ : UpperLimit U n b δ hi) :
    (lo ≤ Ci'.ler (Graph.least (G₁ ++ G₂)) ∧ Ci'.ler (Graph.least (G₁ ++ G₂)) ≤ hi) ∨
      (C.draw G₁ r U Ci').Unlikely n a b (Drawn.Wrong G₁ G₁.least) (Drawn.Wrong G₁ G₁.least) δ :=
  have e := draw_least h apart hC h₀ h₁ below pos
  (draw_proper h apart hC h₀ h₁ below order hU).limits (le_of_eq e.symm) (le_of_eq e) h₂ h₃

omit reads in
/-- What the procedure is worth for `Graph.least`: limits that are found from `n` draws in this way are wrong with a
probability of at most `2 δ`. -/
theorem drawn_least_confidence {n : Nat} {δ : Rat} (hδ : 0 ≤ δ) {lower upper : Nat → Rat}
    (h₂ : ∀ a ≤ n, LowerLimit U n a δ (lower a)) (h₃ : ∀ b ≤ n, UpperLimit U n b δ (upper b)) :
    Chance.Pr (shots (C.draw G₁ r U Ci') n) (fun l =>
      ¬ (lower (number (Drawn.Wrong G₁ G₁.least) l) ≤ Ci'.ler (Graph.least (G₁ ++ G₂)) ∧
        Ci'.ler (Graph.least (G₁ ++ G₂)) ≤ upper (number (Drawn.Wrong G₁ G₁.least) l))) ≤ δ + δ := by
  have e := draw_least h apart hC h₀ h₁ below pos
  have := (draw_proper h apart hC h₀ h₁ below order hU).confidence (Drawn.Wrong G₁ G₁.least) (Drawn.Wrong G₁ G₁.least) hδ
    h₂ h₃
  rwa [← e] at this

end LocalTables

end LerProof
