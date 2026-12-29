import LogicalQ.StepsFewest
import LogicalQ.Losing
/-!
# The exact rate for a decoder that finds the fewest errors

For a code with few checks the kernel knows for each set `T` of errors what the smallest sets with the same syndrome flip.  This decides whether the event happens, and the kernel
counts the sets `T` with `0, 1, 2, …` errors for which it does.  So the rate is a polynomial.  The lines are those of `StepsFewest.lean`, and these.

| rule | says |
|---|---|
| H-search | each `∂T` is that of few errors, and two smallest sets with the same `∂T` flip the same |
| H-weaken | so the event is a statement about the errors: `E ⇔ L(C) ≠ L(T)` for a smallest set `C` with `∂C = ∂T` |
| H-sum | how likely this statement is, from the numbers of sets |
| H-promise | so this is the rate of the event |

If two smallest sets flip something else, then the promise of the decoder does not say which one it takes.  Then there are two ends: the errors for which each smallest set flips
something else, and those for which one of them does.
-/
namespace LogicalQ
open Noise
open DecoderProof (Graph)
variable {n : ℕ}

/-- What the kernel has to know. -/
structure AllSets where
  /-- the errors, in the order of `Found.places` -/
  graph : Graph
  /-- The decoder promises an answer for so many errors. -/
  most : ℕ
  /-- Short names for what the errors flip: a check that no error flips has no bit in them. -/
  names : Names
  /-- These names in an order that is quick for the kernel -/
  quick : List ℕ
  /-- For so many sets with `0, 1, …` errors, each smallest set flips something else. -/
  each : List ℕ
  /-- The same for one smallest set.  This is `each` if there are no ties. -/
  one : List ℕ := each

/-- What a line of the derivation says. -/
inductive ExactFact
  /-- a line of `StepsFewest.lean` -/
  | fewest (a : FewestFact)
  /-- `∀ T: ∃ C, ∂C = ∂T ∧ |C| ≤ most` -/
  | short
  /-- the same, and two smallest sets with the same `∂` flip the same -/
  | alone
  /-- `∀ T: { s = ∂T } ↦ { E ⇔ L(C) ≠ L(T) }` for a smallest set `C` with `∂C = ∂T` -/
  | loses
  /-- `∀ T: { s = ∂T } ↦ { E }` if each smallest set `C` with `∂C = ∂T` has `L(C) ≠ L(T)`, and `{ ¬E }` if none has -/
  | ties
  /-- `ℙ[ L(C) ≠ L(T) ] = q` for one or for each smallest set `C` with `∂C = ∂T` -/
  | size (all : Bool) (q : Rate)
  /-- `ℙ[E] = q` -/
  | exact (q : Rate)

section
variable (e : Experiment n) (f : Found) (S : AllSets)

/-- What `StepsFewest.lean` needs: the errors, and for how many of them there is an answer. -/
def AllSets.unseen : Unseen := { graph := S.graph, most := S.most, half₁ := 0, many₁ := 0, half₂ := 0, many₂ := 0, sets₁ := [], sets₂ := [] }
/-- For one or for each smallest set `C` with `∂C = ∂T`: `L(C) ≠ L(T)` -/
def AllSets.Other (all : Bool) (T : Happened) : Prop := if all then LosesAll S.graph f.bits T else Loses S.graph f.bits T
/-- `Σ m[k]·pᵏ·(1 − p)ⁿ⁻ᵏ` -/
noncomputable def AllSets.sum (V : Values) (m : List ℕ) : ℝ := poly S.graph.length (f.rate V) (fun k => m.getD k 0) S.graph.length
/-- The answer has one bit for each part of the event, the errors flip no other bits, and the names fit. -/
def AllSets.low : Bool := f.asked.each && ((outputs S.graph f.bits).all (fun v => Nat.blt v (2 ^ (f.bits + f.asked.parts.length))) &&
  S.names.fits (outputs S.graph f.bits) f.bits f.asked.parts.length)
def AllSets.short : Bool := reaches S.names.columns S.names.bits f.asked.parts.length S.most
/-- No other smallest set flips something else. -/
def AllSets.alone : Bool :=
  Nat.beq (surely S.names.columns S.names.bits f.asked.parts.length S.most) (perhaps S.names.columns S.names.bits f.asked.parts.length S.most)
/-- The kernel counts the sets. -/
def AllSets.counts (all : Bool) : Bool := S.names.columns.isPerm S.quick && if all
  then countedIs S.quick (surely S.names.columns S.names.bits f.asked.parts.length S.most) S.each
  else countedIs S.quick (perhaps S.names.columns S.names.bits f.asked.parts.length S.most) S.one

def ExactFact.Holds (V : Values) : ExactFact → Prop
  | fewest a => a.Holds e f S.unseen V
  | short => ∀ x, ∃ y, S.graph.syndrome y = S.graph.syndrome x ∧ S.graph.count y ≤ S.most
  | alone => (∀ x, ∃ y, S.graph.syndrome y = S.graph.syndrome x ∧ S.graph.count y ≤ S.most) ∧ ∀ s c c', Smallest S.graph s c → Smallest S.graph s c' → c = c'
  | loses => ∀ T, Possible (f.sources V) T → Answer f.bits e.decoder.promising () T fun c => f.asked.run ⟨T, some c⟩ ↔ S.Other f false T
  | ties => ∀ T, Possible (f.sources V) T → (S.Other f true T → Answer f.bits e.decoder.promising () T fun c => f.asked.run ⟨T, some c⟩) ∧
      (¬ S.Other f false T → Answer f.bits e.decoder.promising () T fun c => ¬ f.asked.run ⟨T, some c⟩)
  | size all q => ℙ (f.sources V) (S.Other f all) = q.at V
  | exact q => ℙ (f.sources V) (S.Other f false) = q.at V ∧ Derives (f.sources V) f.bits e.decoder.promising () f.asked.run .eq (q.at V)

/-! ## The rules -/
variable {e f S} {V : Values}

theorem AllSets.fits_iff (h : S.unseen.fits f = true) : f.sources V = same (f.rate V) (single (outputs S.graph f.bits)) ∧
    (outputs f.graph f.bits).Perm (outputs S.graph f.bits) ∧ (∀ g ∈ S.graph, g.dets < 2 ^ f.bits) ∧ ∀ g ∈ f.graph, g.dets < 2 ^ f.bits :=
  ⟨Unseen.fits_sources h, (Unseen.fits_iff h).2⟩

theorem AllSets.low_iff (h : S.low f = true) : f.asked.each = true ∧ (∀ v ∈ outputs S.graph f.bits, v < 2 ^ (f.bits + f.asked.parts.length)) ∧
    S.names.fits (outputs S.graph f.bits) f.bits f.asked.parts.length = true := by
  simpa only [low, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq] using h

/-- **H-search**: each `∂T` is that of few errors -/
theorem H_reaches (h : S.unseen.fits f = true) (low : S.low f = true) (short : S.short f = true) : ExactFact.short.Holds e f S V :=
  reaches_all (AllSets.fits_iff (V := V) h).2.2.1 (AllSets.low_iff low).2.2 short

/-- **H-search**: and two smallest sets flip the same -/
theorem H_unique (h : S.unseen.fits f = true) (low : S.low f = true) (short : S.short f = true) (alone : S.alone f = true) : ExactFact.alone.Holds e f S V := by
  have all := H_reaches (e := e) (V := V) h low short
  exact ⟨all, fun _ _ _ => no_ties (AllSets.fits_iff (V := V) h).2.2.1 (AllSets.low_iff low).2.2 (AllSets.low_iff low).2.1 all (Nat.eq_of_beq_eq_true alone)⟩

/-- The event compares what is flipped. -/
theorem AllSets.differs (h : S.low f = true) {T : Happened} (hT : Possible (same (f.rate V) (single (outputs S.graph f.bits))) T) {s c : ℕ} (dets : ∀ g ∈ S.graph, g.dets < 2 ^ f.bits)
    (small : Smallest S.graph s c) : f.asked.run ⟨T, some c⟩ ↔ c ≠ T.logical f.bits := by
  obtain ⟨each, low, -⟩ := AllSets.low_iff h
  obtain ⟨x, -, rfl, -⟩ := small
  constructor
  · exact fun a e => Asked.each_same each e a
  · intro ne
    have S' : Possible (same (f.rate V) (single (outputs S.graph f.bits))) (chosen 0 (outputs S.graph f.bits) x) := possible_chosen
    have is : (chosen 0 (outputs S.graph f.bits) x).logical f.bits = S.graph.observables x := by rw [Happened.logical, chosen_flips, (outputs_flip dets).2]
    refine (Asked.each_other (T := T) (S := chosen 0 (outputs S.graph f.bits) x) each ?_ (some (S.graph.observables x))).resolve_right (Asked.each_same each is.symm)
    show T.logical f.bits % _ ≠ (chosen 0 (outputs S.graph f.bits) x).logical f.bits % _
    rw [Nat.mod_eq_of_lt (hT.logical_lt low), Nat.mod_eq_of_lt (S'.logical_lt low), is]
    exact Ne.symm ne

/-- What the decoder answers for the errors `T`: what a smallest set flips. -/
theorem AllSets.answer (h : S.unseen.fits f = true) (least : (ExactFact.fewest .fewest).Holds e f S V) (answers : (ExactFact.fewest .answers).Holds e f S V)
    (short : ExactFact.short.Holds e f S V) {T : Happened} (hT : Possible (f.sources V) T) :
    Answer f.bits e.decoder.promising () T (Smallest S.graph (T.syndrome f.bits)) := by
  obtain ⟨same', perm, h1, h2⟩ := AllSets.fits_iff (V := V) h
  rw [same'] at hT
  obtain ⟨x, -, rfl, -⟩ := hT.number
  obtain ⟨y, a, few⟩ := short x.testBit
  have small : S.graph.syndrome y < 2 ^ f.bits := by rw [a, ← (outputs_flip h1).1]; exact Nat.mod_lt _ (Nat.two_pow_pos _)
  refine Answer.smallest (fewest_perm h2 h1 perm least) (answered_perm h2 h1 perm answers) small few ?_
  rw [Happened.syndrome, fromBits_flips, flipBits_eq, (outputs_flip h1).1, a]

/-- **H-weaken**: with the specification of the decoder, the errors decide whether the event happens -/
theorem H_weaken_loses (h : S.unseen.fits f = true) (low : S.low f = true) (_ : (ExactFact.fewest (.fact .flow)).Holds e f S V) (least : (ExactFact.fewest .fewest).Holds e f S V)
    (answers : (ExactFact.fewest .answers).Holds e f S V) (alone : ExactFact.alone.Holds e f S V) : ExactFact.loses.Holds e f S V := fun T hT => by
  refine (AllSets.answer h least answers alone.1 hT).weaken fun c small => ?_
  obtain ⟨same', -, dets, -⟩ := AllSets.fits_iff (V := V) h
  rw [AllSets.differs low (same' ▸ hT) dets small]
  exact ⟨fun ne => ⟨c, small, ne⟩, fun ⟨c', small', ne⟩ => alone.2 _ _ _ small small' ▸ ne⟩

/-- **H-weaken** if there are ties -/
theorem H_weaken_ties (h : S.unseen.fits f = true) (low : S.low f = true) (_ : (ExactFact.fewest (.fact .flow)).Holds e f S V) (least : (ExactFact.fewest .fewest).Holds e f S V)
    (answers : (ExactFact.fewest .answers).Holds e f S V) (short : ExactFact.short.Holds e f S V) : ExactFact.ties.Holds e f S V := fun T hT => by
  have answer := AllSets.answer h least answers short hT
  obtain ⟨same', -, dets, -⟩ := AllSets.fits_iff (V := V) h
  refine ⟨fun all => answer.weaken fun c small => ?_, fun none => answer.weaken fun c small => ?_⟩
  · exact (AllSets.differs low (same' ▸ hT) dets small).2 (all c small)
  · rw [AllSets.differs low (same' ▸ hT) dets small]
    exact fun ne => none ⟨c, small, ne⟩

/-- **H-sum**: how likely it is that a smallest set flips something else -/
theorem H_sum_all {all : Bool} {q : Rate} (h : S.unseen.fits f = true) (low : S.low f = true) (short : S.short f = true) (counts : S.counts f all = true)
    (value : S.sum f V (if all then S.each else S.one) = q.at V) : (ExactFact.size all q).Holds e f S V := by
  obtain ⟨same', -, dets, -⟩ := AllSets.fits_iff (V := V) h
  have few := H_reaches (e := e) (V := V) h low short
  obtain ⟨-, small, names⟩ := AllSets.low_iff low
  have len : (outputs S.graph f.bits).length = S.graph.length := List.length_map _
  simp only [AllSets.counts, Bool.and_eq_true] at counts
  obtain ⟨perm, counts⟩ := counts
  show ℙ (f.sources V) _ = _
  rw [← value, same', AllSets.sum]
  cases all with
  | true =>
    exact (counted_prob (A := S.Other f true) names (List.isPerm_iff.1 perm) counts fun T hT => losesAll_bit dets names small few hT).trans (by rw [len]; rfl)
  | false =>
    exact (counted_prob (A := S.Other f false) names (List.isPerm_iff.1 perm) counts fun T hT => loses_bit dets names small few hT).trans (by rw [len]; rfl)

/-- **H-promise**: the event is a statement about the errors, so it is as likely as this one -/
theorem H_promise_all {q : Rate} (loses : ExactFact.loses.Holds e f S V) (size : (ExactFact.size false q).Holds e f S V) : (ExactFact.exact q).Holds e f S V :=
  ⟨size, .decided loses size⟩

/-- **H-weaken** for an exact rate: the same number in other words, or an end -/
theorem H_all_same {q r : Rate} (same : q.at V = r.at V) (exact' : (ExactFact.exact q).Holds e f S V) : (ExactFact.fewest (.fact (.bound false .eq r))).Holds e f S V := by
  have := exact'.2
  rwa [same] at this
theorem H_all_above {q r : Rate} (le : q.at V ≤ r.at V) (exact' : (ExactFact.exact q).Holds e f S V) : (ExactFact.fewest (.fact (.bound false .le r))).Holds e f S V :=
  .upper (s := .eq) (by simp) (fun _ => id) exact'.2 le
theorem H_all_below {q r : Rate} (le : r.at V ≤ q.at V) (exact' : (ExactFact.exact q).Holds e f S V) : (ExactFact.fewest (.fact (.bound false .ge r))).Holds e f S V :=
  .lower (s := .eq) (by simp) (fun _ => id) exact'.2 le

/-- **H-promise** if there are ties: the event needs one smallest set that flips something else -/
theorem H_ties_above {q r : Rate} (le : q.at V ≤ r.at V) (ties : ExactFact.ties.Holds e f S V) (size : (ExactFact.size false q).Holds e f S V) :
    (ExactFact.fewest (.fact (.bound false .le r))).Holds e f S V :=
  .upper (by simp) (fun _ => id) (.promise (A := fun T => ¬ S.Other f false T) (fun T hT no => (ties T hT).2 no) (.upper (by simp) (fun _ h => not_not.1 h) (.sum _) (le_of_eq size))) le
/-- and it happens if each one does. -/
theorem H_ties_below {q r : Rate} (le : r.at V ≤ q.at V) (ties : ExactFact.ties.Holds e f S V) (size : (ExactFact.size true q).Holds e f S V) :
    (ExactFact.fewest (.fact (.bound false .ge r))).Holds e f S V :=
  .lower (by simp) (fun _ => id) (.differ (A := S.Other f true) (fun T hT a => (ties T hT).1 a) (.lower (by simp) (fun _ => id) (.sum _) (ge_of_eq size))) le
end

/-! ## The text of the lines -/

namespace ExactFact
variable (e : Experiment n) (f : Found) (S : AllSets)
def text : ExactFact → String
  | fewest a => a.text e f S.unseen
  | short => s!"∀ T: |C| ≤ {S.most}"
  | alone => s!"∀ T: |C| ≤ {S.most}, and L(C) is the same for each such C"
  | loses => s!"∀ T: \{ s = ∂T } {e.decoded} \{ E ⇔ L(C) ≠ L(T) }"
  | ties => s!"∀ T: \{ s = ∂T } {e.decoded} \{ E } if L(C) ≠ L(T) for each such C, and \{ ¬E } if for none"
  | size all q => s!"ℙ[ L(C) ≠ L(T){if S.one = S.each then "" else if all then " for each C" else " for a C"} ] = {q.text}"
  | exact _ => "ℙ[E] = ℙ[ L(C) ≠ L(T) ]"
end ExactFact

/-- The lines above the derivation: what no answer means, and what `C` is. -/
def AllSets.text (e : Experiment n) (f : Found) (_ : AllSets) : List String := f.text e ++
  [if (List.range (2 ^ f.asked.parts.length)).all fun a => f.asked.at a none then "c = ⊥ if the decoder has no answer, and then E happens" else "?",
    "C ≔ a smallest set with ∂C = ∂T: |C| ≤ |T'| for each T' with ∂T' = ∂T"]
end LogicalQ
