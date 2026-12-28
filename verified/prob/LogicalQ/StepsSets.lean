import LogicalQ.StepsFewest
import LogicalQ.AllSets
/-!
# The derivation for a small code and a decoder that finds the fewest errors

For a code with few places, such as two rounds of three qubits, the sets of errors stand in the text (`AllSets.lean`).  The lines are those of `StepsFewest.lean`, and these.

| rule | says |
|---|---|
| H-search | for how many sets `T` the event holds, if the answer is what a smallest set with the syndrome of `T` flips |
| H-conseq | that the answer is this one, from the two promises of the decoder |
| H-groups | both ends: the decoder has one answer for all errors with the same syndrome |
| H-sum | how likely more errors are |
| H-union | few errors or more |
-/
namespace LogicalQ
open Noise
open DecoderProof (Graph)
variable {n : ℕ}

/-- The sets of errors as they stand in the text. -/
structure EverySet where
  /-- the errors, in the order of `Found.places` -/
  graph : Graph
  /-- The decoder promises an answer for so many errors. -/
  most : ℕ
  /-- The sets with at most so many errors are in the rows. -/
  size : ℕ
  rows : List SetRow

/-- What a line of the derivation says. -/
inductive SetFact
  /-- a line of `StepsFewest.lean` -/
  | fewest (a : FewestFact)
  /-- If the answer is what a smallest set with the same syndrome flips, then for each `k` the event holds for at least `low[k]` and at most `high[k]` sets with `k` errors
  (`sureIn_le`). -/
  | table (low high : List ℕ)
  /-- `∀ T, |T| ≤ t: { s = ∂T } ↦ { ∃ C, ∂C = ∂T ∧ c = L(C) ∧ ∀ S, ∂S = ∂T → |C| ≤ |S| }` -/
  | smallest
  /-- `ℙ[ E ∧ |T| ≤ t ] ≤ Σ high[k]·pᵏ·(1 − p)ⁿ⁻ᵏ = q` -/
  | few (q : Rate)
  /-- `ℙ[ |T| > t ] ≤ (n choose t + 1)·pᵗ⁺¹ = q` -/
  | many (q : Rate)

section
variable (e : Experiment n) (f : Found) (S : EverySet)

/-- What `StepsFewest.lean` needs: the errors, and for how many of them there is an answer. -/
def EverySet.unseen : Unseen := { graph := S.graph, most := S.most, half₁ := 0, many₁ := 0, half₂ := 0, many₂ := 0, sets₁ := [], sets₂ := [] }
/-- For so many sets with `k` errors the event holds for sure. -/
def EverySet.with (k : ℕ) : ℕ := sureIn (fun l c => f.asked.at l (some c)) S.rows k
/-- And for so many it does not hold for sure. -/
def EverySet.without (k : ℕ) : ℕ := sureIn (fun l c => !f.asked.at l (some c)) S.rows k

/-- `Σ m[k]·pᵏ·(1 − p)ⁿ⁻ᵏ` -/
noncomputable def EverySet.sum (V : Values) (m : List ℕ) : ℝ := poly S.graph.length (f.rate V) (fun k => m.getD k 0) S.size

def SetFact.Holds (V : Values) : SetFact → Prop
  | fewest a => a.Holds e f S.unseen V
  | table low high => rowsFit (outputs S.graph f.bits) f.bits S.size S.most S.rows = true ∧ (List.range (S.size + 1)).map (S.with f) = low ∧
      (List.range (S.size + 1)).map (fun k => high.getD k 0 + S.without f k) = (List.range (S.size + 1)).map (S.graph.length.choose ·)
  | smallest => ∀ T, Possible (f.sources V) T → T.count ≤ S.size → Answer f.bits e.decoder.promising () T (Smallest S.graph (T.syndrome f.bits))
  | few q => Derives (f.sources V) f.bits e.decoder.promising () (fun r => r.errors.count ≤ S.size ∧ f.asked.run r) .le (q.at V)
  | many q => (S.graph.length.choose (S.size + 1) : ℝ) * f.rate V ^ (S.size + 1) = q.at V ∧
      Derives (f.sources V) f.bits e.decoder.promising () (fun r => ¬ r.errors.count ≤ S.size) .le (q.at V)

/-! ## The rules -/
variable {e f S} {V : Values}

/-- **H-search**: the kernel looks at the rows -/
theorem H_table {low high : List ℕ} (fit : rowsFit (outputs S.graph f.bits) f.bits S.size S.most S.rows = true) (h1 : (List.range (S.size + 1)).map (S.with f) = low)
    (h2 : (List.range (S.size + 1)).map (fun k => high.getD k 0 + S.without f k) = (List.range (S.size + 1)).map (S.graph.length.choose ·)) :
    (SetFact.table low high).Holds e f S V := ⟨fit, h1, h2⟩

/-- **H-conseq**: both promises of the decoder together -/
theorem H_conseq_smallest {low high : List ℕ} (h : S.unseen.fits f = true) (least : (SetFact.fewest .fewest).Holds e f S V) (answers : (SetFact.fewest .answers).Holds e f S V)
    (table : (SetFact.table low high).Holds e f S V) : SetFact.smallest.Holds e f S V := by
  intro T hT few
  obtain ⟨-, perm, h1, h2⟩ := Unseen.fits_iff h
  rw [Unseen.fits_sources h] at hT
  obtain ⟨r, -, -, x, s, low, le⟩ := rows_few h1 table.1 hT few
  exact Answer.smallest (fewest_perm h2 h1 perm least) (answered_perm h2 h1 perm answers) low le s.symm

/-- The answer stands in the row. -/
theorem EverySet.answer {low high : List ℕ} (h : S.unseen.fits f = true) (table : (SetFact.table low high).Holds e f S V) (smallest : SetFact.smallest.Holds e f S V) :
    ∀ r ∈ S.rows, ∀ T, Possible (same (f.rate V) (single (outputs S.graph f.bits))) T → T.syndrome f.bits = r.syndrome → T.count ≤ S.size →
      Answer f.bits e.decoder.promising () T (· ∈ r.answers) := by
  intro r hr T hT s few
  have := smallest T (by rw [Unseen.fits_sources h]; exact hT) few
  rw [s] at this
  exact this.weaken fun c hc => SetRow.smallest (Unseen.fits_iff h).2.2.1 table.1 hr hc

theorem EverySet.sum_eq {m : List ℕ} {g : ℕ → ℕ} (h : (List.range (S.size + 1)).map g = (List.range (S.size + 1)).map fun k => m.getD k 0) :
    poly S.graph.length (f.rate V) g S.size = S.sum f V m := by
  unfold EverySet.sum poly
  refine congrArg List.sum (List.map_congr_left fun k hk => ?_)
  rw [List.map_inj_left.1 h k hk]

/-- **H-groups**, for a lower end -/
theorem H_groups_least {low high : List ℕ} {q : Rate} (h : S.unseen.fits f = true) (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1) (_ : (SetFact.fewest (.fact .flow)).Holds e f S V)
    (table : (SetFact.table low high).Holds e f S V) (smallest : SetFact.smallest.Holds e f S V) (value : S.sum f V low = q.at V) :
    (SetFact.fewest (.fact (.bound false .ge q))).Holds e f S V := by
  have rule := Derives.rows_least (words := ()) table.1 h0 h1 (B := f.asked.run) (fun l c => f.asked.at l (some c))
    (fun r hr y hy a g => by show f.asked.at ((fromBits (outputs S.graph f.bits) y.2.2).logical f.bits) (some a) = true; rw [(SetRow.flips table.1 hr hy).2]; exact g) (EverySet.answer h table smallest)
  show Derives (f.sources V) f.bits e.decoder.promising () f.asked.run .ge (q.at V)
  rw [Unseen.fits_sources h, ← value]
  have len : (outputs S.graph f.bits).length = S.graph.length := List.length_map _
  rw [len] at rule
  refine .lower (by simp) (fun _ => id) rule (le_of_eq (Eq.symm (EverySet.sum_eq ?_)))
  refine table.2.1.trans (List.ext_getElem (by simp [← table.2.1]) fun k hk _ => ?_)
  rw [List.getElem_map, List.getElem_range, List.getD, List.getElem?_eq_getElem hk, Option.getD_some]

/-- **H-groups**, for an upper end -/
theorem H_groups_few {low high : List ℕ} {q : Rate} (h : S.unseen.fits f = true) (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1) (_ : (SetFact.fewest (.fact .flow)).Holds e f S V)
    (table : (SetFact.table low high).Holds e f S V) (smallest : SetFact.smallest.Holds e f S V) (value : S.sum f V high = q.at V) : (SetFact.few q).Holds e f S V := by
  have rule := Derives.rows_most (words := ()) table.1 h0 h1 (B := f.asked.run) (fun l c => !f.asked.at l (some c))
    (fun r hr y hy a g => by
      show ¬ f.asked.at ((fromBits (outputs S.graph f.bits) y.2.2).logical f.bits) (some a) = true
      rw [(SetRow.flips table.1 hr hy).2]; simpa using g) (EverySet.answer h table smallest)
  show Derives (f.sources V) f.bits e.decoder.promising () (fun r => r.errors.count ≤ S.size ∧ f.asked.run r) .le (q.at V)
  rw [Unseen.fits_sources h, ← value]
  have len : (outputs S.graph f.bits).length = S.graph.length := List.length_map _
  rw [len] at rule
  refine .upper (by simp) (fun _ => id) rule (le_of_eq ?_)
  rw [sub_eq_iff_eq_add]
  unfold EverySet.sum poly
  rw [← List.sum_map_add]
  refine congrArg List.sum (List.map_congr_left fun k hk => ?_)
  rw [← add_mul, ← Nat.cast_add]
  exact congrArg (fun m : ℕ => (m : ℝ) * _) (List.map_inj_left.1 table.2.2 k hk).symm

/-- The same if the rows have all sets of errors -/
theorem H_groups_most {low high : List ℕ} {q : Rate} (h : S.unseen.fits f = true) (all : S.size = S.graph.length) (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1)
    (flow : (SetFact.fewest (.fact .flow)).Holds e f S V) (table : (SetFact.table low high).Holds e f S V) (smallest : SetFact.smallest.Holds e f S V)
    (value : S.sum f V high = q.at V) : (SetFact.fewest (.fact (.bound false .le q))).Holds e f S V := by
  have few := H_groups_few h h0 h1 flow table smallest value
  refine Derives.only (fun r can b => ⟨?_, b⟩) few
  rw [Unseen.fits_sources h] at can
  have len : (outputs S.graph f.bits).length = S.graph.length := List.length_map _
  obtain ⟨x, -, e, -⟩ := can.number
  rw [e, fromBits_count, all, ← len]
  exact manyBits_le

/-- **H-sum** as an upper end -/
theorem H_sum_many {q : Rate} (h : S.unseen.fits f = true) (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1)
    (value : (S.graph.length.choose (S.size + 1) : ℝ) * f.rate V ^ (S.size + 1) = q.at V) : (SetFact.many q).Holds e f S V := by
  refine ⟨value, ?_⟩
  have len : (outputs S.graph f.bits).length = S.graph.length := List.length_map _
  rw [← value, Unseen.fits_sources h, ← len]
  exact .upper (by simp) (fun r no => Nat.lt_of_not_le no) (.many_errors h0 h1 _ (S.size + 1)) le_rfl

/-- **H-union**: few errors or more -/
theorem H_union_many {q r t : Rate} (few : (SetFact.few q).Holds e f S V) (many : (SetFact.many r).Holds e f S V) (value : q.at V + r.at V = t.at V) :
    (SetFact.fewest (.fact (.bound false .le t))).Holds e f S V :=
  .upper (by simp) (fun r b => (Classical.em (r.errors.count ≤ S.size)).imp (⟨·, b⟩) id) (.union few many.2) (le_of_eq value)

/-- **H-weaken** and **H-both**, if both ends are for this decoder -/
theorem H_below_this {q r : Rate} (h : r.at V ≤ q.at V) (bound : (Fact.bound false .ge q).Holds e f V) : (Fact.bound false .ge r).Holds e f V :=
  .lower (s := .ge) (by simp) (fun _ h => h) bound h
theorem H_both_this {a b q : Rate} (ha : a.at V = q.at V) (hb : b.at V = q.at V) (above : (Fact.bound false .le a).Holds e f V)
    (below : (Fact.bound false .ge b).Holds e f V) : (Fact.bound false .eq q).Holds e f V := by
  simp only [Fact.Holds, Bound, ha] at above
  simp only [Fact.Holds, Bound, hb] at below
  exact .both above below
end

/-! ## The text of the lines -/

namespace SetFact
variable (e : Experiment n) (f : Found) (S : EverySet)
/-- `20 with |T| = 3`, or `12 to 14 with |T| = 2` -/
def counted (low high k : ℕ) : String := s!"{if low = high then s!"{low}" else s!"{low} to {high}"} with |T| = {k}"
def text : SetFact → String
  | fewest a => a.text e f S.unseen
  | table low high =>
    let some' := (low.zip high).zipIdx.filterMap fun x => if x.1.2 = 0 then none else some (counted x.1.1 x.1.2 x.2)
    s!"if c = L(C) for a smallest C with ∂C = ∂T, then E holds for these sets T: {comma some'}, and no other{if S.size = S.graph.length then "" else s!" with |T| ≤ {S.size}"}"
  | smallest => s!"∀ T{if S.size = S.graph.length then "" else s!", |T| ≤ {S.size}"}: \{ s = ∂T } {e.decoded} \{ ∃ C, ∂C = ∂T ∧ c = L(C) ∧ ∀ S, ∂S = ∂T → |C| ≤ |S| }"
  | few q => s!"ℙ[ E ∧ |T| ≤ {S.size} ] ≤ {q.text}"
  | many q => s!"ℙ[ |T| > {S.size} ] ≤ C({S.graph.length}, {S.size + 1})·{FewestFact.power f (S.size + 1)} = {q.text}"
end SetFact

/-- The lines above the derivation, and what no answer means. -/
def EverySet.text (e : Experiment n) (f : Found) : List String := f.text e ++
  [if (List.range (2 ^ f.asked.parts.length)).all fun a => f.asked.at a none then "c = ⊥ if the decoder has no answer, and then E happens" else "?"]
end LogicalQ
