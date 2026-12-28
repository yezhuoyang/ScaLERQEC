import LogicalQ.StepsFast
import LogicalQ.Leading
/-!
# The derivation for a decoder that finds the fewest errors

The lines are those of `Steps.lean`, and these.  `T` are the errors that happen, and `z` is a set of errors that flips nothing that the decoder gets, but a logical
operator.  `A(z)` says that at least half of `z` has happened, and that the answer is what is flipped by the errors with this part of `z` replaced by the other one.

| rule | says |
|---|---|
| H-decoder | what the decoder promises: each answer belongs to a set of errors with this syndrome, and no other one is smaller; and there is an answer for few errors |
| H-search | all small sets `z`, counted by the kernel |
| H-ties | `ℙ[A(z)] ≤ (2h − 1 choose h)·p^h` for `|z| = 2h`: of `T` and `T ⊕ z`, only one gets this answer, so half of the cases do not count |
| H-union | the probabilities of several events, added |
| H-fewest | after few errors, the event does not happen, or `A(z)` holds for one `z` |
| H-sum | how likely many errors are |
| H-promise | so without `A(z)` the event needs many errors |

The smallest sets also give an end for every decoder, and the same first term for this one.  `F` is a family of errors with one syndrome, where each two flip something
different that the event compares.

| rule | says |
|---|---|
| H-search | all halves of the smallest sets `z`, in their families |
| H-twins | for every decoder: it has one answer for a family, so the event happens for all of its errors but one |
| H-groups | for this decoder: its answer is what one error of the family flips, so the event does not happen for this one |
| H-ties | the errors that are in no family: more than half of `z`, or half of `z` and another one |
-/
namespace LogicalQ
open Noise
open DecoderProof (Graph)
variable {n : ℕ}

/-- What the search for small sets has found. -/
structure Unseen where
  /-- the errors, in the order of `Found.places` -/
  graph : Graph
  /-- The decoder promises an answer for so many errors.  So sets with up to twice as many are needed. -/
  most : ℕ
  /-- `many₁` sets with `2·half₁` errors -/
  half₁ : ℕ
  many₁ : ℕ
  /-- and `many₂` sets with `2·half₂` errors -/
  half₂ : ℕ
  many₂ : ℕ
  /-- Each number is a set: bit `j` is the error number `j`. -/
  sets₁ : List ℕ
  sets₂ : List ℕ
  /-- The first sets again: the place of each error, and what it flips. -/
  given : List (List (ℕ × ℕ)) := []
  /-- All halves of them, in families with one syndrome -/
  table : Alike := .none

/-- What a line of the derivation says. -/
inductive FewestFact
  /-- a line of `Steps.lean` -/
  | fact (a : Fact)
  /-- `{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → |C| ≤ |T| }` -/
  | fewest
  /-- `∀ T, |T| ≤ t: { s = ∂T } ↦ { c ≠ ⊥ }` -/
  | answers
  /-- all `z` with `∂z = 0`, `L(z) ≠ 0` and `|z| ≤ 2t` -/
  | unseen
  /-- `ℙ[ A(z) ] ≤ q` for the sets of the first or of the second size, for every decoder -/
  | tie (second : Bool) (q : Rate)
  /-- `ℙ[ ∃ z, A(z) ] ≤ many₁·q₁ + many₂·q₂ = q`, for every decoder -/
  | ties (q₁ q₂ q : Rate)
  /-- `∀ T, |T| ≤ t: { s = ∂T } ↦ { ¬E ∨ ∃ z, A(z) }` -/
  | either
  /-- `ℙ[ |T| > t ] ≤ q` -/
  | many (q : Rate)
  /-- `ℙ[ E ∧ ¬∃ z, A(z) ] ≤ q` -/
  | rest (q : Rate)
  /-- the halves of the first sets, in families `F` with one `∂T` and different `L(T)` -/
  | alike
  /-- `ℙ[E] ≥ Σ (|F| − 1)·p^h·(1 − p)^(n − h) = q`, for every decoder -/
  | low (q : Rate)
  /-- `ℙ[ E ∧ ∃ F, T ∈ F ] ≤ Σ (|F| − 1)·p^h·(1 − p)^(n − h) = q` -/
  | first (q : Rate)
  /-- `ℙ[ A(z) ∧ ∀ F, T ∉ F ] ≤ q` for the first sets, for every decoder -/
  | outside (q : Rate)
  /-- `ℙ[ ∃ z, A(z) ∧ ∀ F, T ∉ F ] ≤ many₁·q₁ + many₂·q₂ = q`, for every decoder -/
  | others (q₁ q₂ q : Rate)

section
variable (e : Experiment n) (f : Found) (S : Unseen)

/-- How likely one error is. -/
noncomputable def Found.rate (V : Values) : ℝ := V.number f.parameter / f.parts
/-- `∃ z, A(z)` -/
def Unseen.Tie (r : Noise.Run) : Prop := ∃ z ∈ S.sets₁ ++ S.sets₂, Noise.Tie S.graph f.bits z r
/-- `∃ F, T ∈ F` -/
def Unseen.InGroup (r : Noise.Run) : Prop := r.errors ∈ S.table.numbers.map (fromBits (outputs S.graph f.bits))
/-- `Σ (|F| − 1)` -/
def Unseen.lost : ℕ := S.table.total (· - 1)
def Unseen.half (second : Bool) : ℕ := if second then S.half₂ else S.half₁
def Unseen.sets (second : Bool) : List ℕ := if second then S.sets₂ else S.sets₁

def FewestFact.Holds (V : Values) : FewestFact → Prop
  | fact a => a.Holds e f V
  | fewest => e.decoder.promising.Fewest f.graph f.bits
  | answers => e.decoder.promising.Answered f.graph fun x => f.graph.count x ≤ S.most
  | unseen => Small S.graph (2 * S.most) S.half₁ S.half₂ S.many₁ S.many₂ S.sets₁ S.sets₂
  | tie second q => ((2 * S.half second - 1).choose (S.half second) : ℝ) * f.rate V ^ S.half second = q.at V ∧
      ∀ z ∈ S.sets second, ∀ {X : Type} (C : DecoderProof.IR.Decoder X) (words : X), Derives (f.sources V) f.bits C words (Noise.Tie S.graph f.bits z) .le (q.at V)
  | ties q₁ q₂ q => S.many₁ * q₁.at V + S.many₂ * q₂.at V = q.at V ∧
      ∀ {X : Type} (C : DecoderProof.IR.Decoder X) (words : X), Derives (f.sources V) f.bits C words (S.Tie f) .le (q.at V)
  | either => ∀ T, Possible (f.sources V) T → T.count ≤ S.most →
      Answer f.bits e.decoder.promising () T fun c => ¬ f.asked.run ⟨T, some c⟩ ∨ S.Tie f ⟨T, some c⟩
  | many q => (f.places.length.choose (S.most + 1) : ℝ) * f.rate V ^ (S.most + 1) = q.at V ∧
      Derives (f.sources V) f.bits e.decoder.promising () (fun r => S.most < r.errors.count) .le (q.at V)
  | rest q => Derives (f.sources V) f.bits e.decoder.promising () (fun r => f.asked.run r ∧ ¬ S.Tie f r) .le (q.at V)
  | alike => S.sets₁ = S.given.map bitsOf ∧ S.table.halves S.graph.length S.half₁ S.given = true ∧
      S.table.fits (outputs S.graph f.bits) f.bits S.half₁ 0 (2 ^ f.bits) = true ∧ ∀ v ∈ outputs S.graph f.bits, v < 2 ^ (f.bits + f.asked.parts.length)
  | low q => Bound e f V .ge q true
  | first q => Derives (f.sources V) f.bits e.decoder.promising () (fun r => f.asked.run r ∧ S.InGroup f r) .le (q.at V)
  | outside q => (((2 * S.half₁ - 1).choose S.half₁ * (S.graph.length - 2 * S.half₁ : ℕ) + (2 * S.half₁).choose (S.half₁ + 1)) * f.rate V ^ (S.half₁ + 1) : ℝ) = q.at V ∧
      ∀ z ∈ S.sets₁, ∀ {X : Type} (C : DecoderProof.IR.Decoder X) (words : X),
        Derives (f.sources V) f.bits C words (fun r => Noise.Tie S.graph f.bits z r ∧ ¬ S.InGroup f r) .le (q.at V)
  | others q₁ q₂ q => S.many₁ * q₁.at V + S.many₂ * q₂.at V = q.at V ∧
      ∀ {X : Type} (C : DecoderProof.IR.Decoder X) (words : X), Derives (f.sources V) f.bits C words (fun r => S.Tie f r ∧ ¬ S.InGroup f r) .le (q.at V)

/-- The places have one error each, those of `S.graph`, and the graph of the decoder has the same errors in some order. -/
def Unseen.fits : Bool := decide (f.places = single (outputs S.graph f.bits) ∧ f.shares = []) && (outputs f.graph f.bits).isPerm (outputs S.graph f.bits) &&
  S.graph.all (fun g => decide (g.dets < 2 ^ f.bits)) && f.graph.all fun g => decide (g.dets < 2 ^ f.bits)

/-! ## The rules -/
variable {e f S} {V : Values}

theorem Unseen.fits_iff (h : S.fits f = true) : f.places = single (outputs S.graph f.bits) ∧ (outputs f.graph f.bits).Perm (outputs S.graph f.bits) ∧
    (∀ g ∈ S.graph, g.dets < 2 ^ f.bits) ∧ ∀ g ∈ f.graph, g.dets < 2 ^ f.bits := by
  simp only [fits, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  exact ⟨h.1.1.1.1, List.isPerm_iff.1 h.1.1.2, h.1.2, h.2⟩

theorem Unseen.fits_sources (h : S.fits f = true) : f.sources V = same (f.rate V) (single (outputs S.graph f.bits)) := by
  have plain : f.shares = [] := by
    simp only [fits, Bool.and_eq_true, decide_eq_true_eq] at h
    exact h.1.1.1.2
  rw [Found.sources_plain plain, (fits_iff h).1]; rfl

/-- **H-flow** -/
theorem H_flow_fewest (h : f.checked e = true) : (FewestFact.fact .flow).Holds e f S V := H_flow (V := V) h

/-- **H-decoder**: no set of errors with this syndrome is smaller than the one of the answer -/
theorem H_decoder_fewest (promised : e.decoder.promising.Fewest f.graph f.bits) : FewestFact.fewest.Holds e f S V := promised

/-- **H-search** -/
theorem H_search (counted : Small S.graph (2 * S.most) S.half₁ S.half₂ S.many₁ S.many₂ S.sets₁ S.sets₂) : FewestFact.unseen.Holds e f S V := counted

/-- **H-decoder**: an answer for few errors -/
theorem H_decoder_answers {P : DecoderProof.Choice → Prop} (answered : e.decoder.promising.Answered f.graph P) (enough : ∀ x, f.graph.count x ≤ S.most → P x) :
    FewestFact.answers.Holds e f S V := fun x few words => answered x (enough x few) words

/-- **H-ties** -/
theorem H_ties {second : Bool} {q : Rate} (h : S.fits f = true) (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1) (unseen : FewestFact.unseen.Holds e f S V)
    (value : ((2 * S.half second - 1).choose (S.half second) : ℝ) * f.rate V ^ S.half second = q.at V) : (FewestFact.tie second q).Holds e f S V := by
  refine ⟨value, fun z hz X C words => ?_⟩
  rw [Unseen.fits_sources h, ← value]
  cases second with
  | false => obtain ⟨a, b, c⟩ := unseen.first z hz; exact .tied (Unseen.fits_iff h).2.2.1 a b c h0 h1
  | true => obtain ⟨a, b, c⟩ := unseen.second z hz; exact .tied (Unseen.fits_iff h).2.2.1 a b c h0 h1

/-- **H-union** over all `z` -/
theorem H_union_ties {q₁ q₂ q : Rate} (unseen : FewestFact.unseen.Holds e f S V) (first : (FewestFact.tie false q₁).Holds e f S V)
    (second : (FewestFact.tie true q₂).Holds e f S V) (value : S.many₁ * q₁.at V + S.many₂ * q₂.at V = q.at V) : (FewestFact.ties q₁ q₂ q).Holds e f S V := by
  refine ⟨value, fun C words => ?_⟩
  rw [← value, ← unseen.one, ← unseen.two, ← same_sum, ← same_sum]
  exact .upper (by simp) (fun r ⟨z, hz, h⟩ => (List.mem_append.1 hz).imp (⟨z, ·, h⟩) (⟨z, ·, h⟩))
    (.union (.any (f := fun _ => q₁.at V) fun z hz => first.2 z hz C words) (.any (f := fun _ => q₂.at V) fun z hz => second.2 z hz C words)) le_rfl

/-- **H-fewest**: the specification of the decoder for the errors `T` -/
theorem H_fewest (h : S.fits f = true) (each : f.asked.each = true) (_ : Fact.flow.Holds e f V) (least : FewestFact.fewest.Holds e f S V)
    (answers : FewestFact.answers.Holds e f S V) (unseen : FewestFact.unseen.Holds e f S V) : FewestFact.either.Holds e f S V := by
  intro T hT few
  obtain ⟨-, perm, h1, h2⟩ := Unseen.fits_iff h
  rw [Unseen.fits_sources h] at hT
  exact (Answer.least (fewest_perm h2 h1 perm least) (answered_perm h2 h1 perm answers) h1 unseen hT few).weaken fun c h => h.imp (Asked.each_same each) id

/-- **H-sum** as an upper end -/
theorem H_many {q : Rate} (h : S.fits f = true) (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1)
    (value : (f.places.length.choose (S.most + 1) : ℝ) * f.rate V ^ (S.most + 1) = q.at V) : (FewestFact.many q).Holds e f S V := by
  refine ⟨value, ?_⟩
  rw [← value, Unseen.fits_sources h, (Unseen.fits_iff h).1, single_length]
  exact .many_errors h0 h1 _ _

/-- **H-promise** -/
theorem H_promise_rest {q : Rate} (either : FewestFact.either.Holds e f S V) (many : (FewestFact.many q).Holds e f S V) : (FewestFact.rest q).Holds e f S V :=
  .promise (A := fun T => T.count ≤ S.most) (fun T hT few => (either T hT few).weaken fun _ h ⟨a, b⟩ => h.elim (· a) b)
    (.upper (by simp) (fun _ h => Nat.not_le.1 h) many.2 le_rfl)

/-- **H-union**: with `A(z)` or without -/
theorem H_union {q₁ q₂ q r t : Rate} (ties : (FewestFact.ties q₁ q₂ q).Holds e f S V) (rest : (FewestFact.rest r).Holds e f S V) (value : q.at V + r.at V = t.at V) :
    (Fact.bound false .le t).Holds e f V := by
  refine .upper (by simp) (fun r h => ?_) (.union (ties.2 _ _) rest) (le_of_eq value)
  by_cases some : S.Tie f r
  · exact .inl some
  · exact .inr ⟨h, some⟩

/-! ### The same first term from both sides -/

/-- **H-search** for the halves -/
theorem H_halves {F : Flips} (sets : S.sets₁ = S.given.map bitsOf) (halves : S.table.halves S.graph.length S.half₁ S.given = true)
    (same : (F.fits && decide (F.list = outputs S.graph f.bits)) = true) (quick : S.table.quick F f.bits S.half₁ S.graph.length 0 (2 ^ f.bits) = true)
    (low : ((outputs S.graph f.bits).all fun v => Nat.blt v (2 ^ (f.bits + f.asked.parts.length))) = true) : FewestFact.alike.Holds e f S V := by
  simp only [Bool.and_eq_true, decide_eq_true_eq] at same
  refine ⟨sets, halves, ?_, fun v hv => by simpa using List.all_eq_true.1 low v hv⟩
  rw [← same.2]
  refine Alike.quick_right same.1 ?_
  rw [same.2, outputs, List.length_map]; exact quick

/-- **H-twins** for the families -/
theorem H_twins_alike {q : Rate} (h : S.fits f = true) (each : f.asked.each = true) (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1) (_ : Fact.flow.Holds e f V)
    (alike : FewestFact.alike.Holds e f S V) (value : (S.lost : ℝ) * (f.rate V ^ S.half₁ * (1 - f.rate V) ^ (S.graph.length - S.half₁)) = q.at V) :
    (FewestFact.low q).Holds e f S V := by
  intro X C words
  obtain ⟨-, -, fits, low⟩ := alike
  have len : (outputs S.graph f.bits).length = S.graph.length := List.length_map _
  rw [Unseen.fits_sources h, ← value, ← len]
  refine .alike_twins fits h0 h1 fun T U hT hU ne c => Asked.each_other each ?_ c
  show T.logical f.bits % _ ≠ U.logical f.bits % _
  rw [Nat.mod_eq_of_lt (hT.logical_lt low), Nat.mod_eq_of_lt (hU.logical_lt low)]
  exact ne

/-- **H-groups**, with the specification of the decoder -/
theorem H_groups_alike {q : Rate} (h : S.fits f = true) (each : f.asked.each = true) (sizes : S.half₁ < S.half₂ ∧ S.half₁ ≤ S.most) (h0 : 0 ≤ f.rate V)
    (h1 : f.rate V ≤ 1) (_ : Fact.flow.Holds e f V) (least : FewestFact.fewest.Holds e f S V) (answers : FewestFact.answers.Holds e f S V)
    (unseen : FewestFact.unseen.Holds e f S V) (alike : FewestFact.alike.Holds e f S V)
    (value : (S.lost : ℝ) * (f.rate V ^ S.half₁ * (1 - f.rate V) ^ (S.graph.length - S.half₁)) = q.at V) : (FewestFact.first q).Holds e f S V := by
  obtain ⟨sets, halves, fits, -⟩ := alike
  obtain ⟨-, perm, d1, d2⟩ := Unseen.fits_iff h
  have small : Small S.graph (2 * S.most) S.half₁ S.half₂ S.many₁ S.many₂ (S.given.map bitsOf) S.sets₂ := sets ▸ unseen
  show Derives (f.sources V) f.bits e.decoder.promising () (fun r => f.asked.run r ∧ S.InGroup f r) .le (q.at V)
  rw [Unseen.fits_sources h, ← value]
  have apart (r : Noise.Run) (a : f.asked.run r) : r.out ≠ some (r.errors.logical f.bits) := by
    obtain ⟨T, o⟩ := r
    rintro (out : o = _)
    exact Asked.each_same each (T := T) rfl (out ▸ a)
  exact .upper (by simp) (fun r ⟨a, b⟩ => ⟨b, apart r a⟩)
    (Derives.first_term (fewest_perm d2 d1 perm least) (answered_perm d2 d1 perm answers) d1 small fits halves sizes.1 sizes.2 h0 h1) le_rfl

/-- **H-ties** outside of the families -/
theorem H_ties_outside {q : Rate} (h : S.fits f = true) (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1) (unseen : FewestFact.unseen.Holds e f S V)
    (alike : FewestFact.alike.Holds e f S V) (value : (((2 * S.half₁ - 1).choose S.half₁ * (S.graph.length - 2 * S.half₁ : ℕ) + (2 * S.half₁).choose (S.half₁ + 1)) *
      f.rate V ^ (S.half₁ + 1) : ℝ) = q.at V) : (FewestFact.outside q).Holds e f S V := by
  obtain ⟨sets, halves, -, -⟩ := alike
  have small : Small S.graph (2 * S.most) S.half₁ S.half₂ S.many₁ S.many₂ (S.given.map bitsOf) S.sets₂ := sets ▸ unseen
  refine ⟨value, fun z hz X C words => ?_⟩
  rw [Unseen.fits_sources h, ← value]
  exact .tied_more (Unseen.fits_iff h).2.2.1 small halves (sets ▸ hz) h0 h1

/-- **H-union** over all `z`, outside of the families -/
theorem H_union_others {q₁ q₂ q : Rate} (unseen : FewestFact.unseen.Holds e f S V) (first : (FewestFact.outside q₁).Holds e f S V)
    (second : (FewestFact.tie true q₂).Holds e f S V) (value : S.many₁ * q₁.at V + S.many₂ * q₂.at V = q.at V) : (FewestFact.others q₁ q₂ q).Holds e f S V := by
  refine ⟨value, fun C words => ?_⟩
  rw [← value, ← unseen.one, ← unseen.two, ← same_sum, ← same_sum]
  exact .upper (by simp) (fun r ⟨⟨z, hz, h⟩, no⟩ => (List.mem_append.1 hz).imp (⟨z, ·, h, no⟩) (⟨z, ·, h⟩))
    (.union (.any (f := fun _ => q₁.at V) fun z hz => first.2 z hz C words) (.any (f := fun _ => q₂.at V) fun z hz => second.2 z hz C words)) le_rfl

/-- **H-union**: in a family, with `A(z)`, or without -/
theorem H_union_first {q q₁ q₂ s r t : Rate} (first : (FewestFact.first q).Holds e f S V) (others : (FewestFact.others q₁ q₂ s).Holds e f S V)
    (rest : (FewestFact.rest r).Holds e f S V) (value : q.at V + (s.at V + r.at V) = t.at V) : (Fact.bound false .le t).Holds e f V := by
  refine .upper (by simp) (fun r h => ?_) (.union first (.union (others.2 _ _) rest)) (le_of_eq value)
  by_cases group : S.InGroup f r
  · exact .inl ⟨h, group⟩
  by_cases some : S.Tie f r
  · exact .inr (.inl ⟨some, group⟩)
  · exact .inr (.inr ⟨h, some⟩)
end

/-! ## The text of the lines -/

namespace FewestFact
variable (e : Experiment n) (f : Found) (S : Unseen)
/-- `p³` -/
def power (h : ℕ) : String := (Rate.pow (.name f.parameter) (.num h 0)).text
/-- `p³·(1 − p)⁶⁹` -/
def one : String := (Rate.mul (.pow (.name f.parameter) (.num S.half₁ 0)) (.pow (.sub (.num 1 0) (.name f.parameter)) (.num (S.graph.length - S.half₁) 0))).text
def text : FewestFact → String
  | fact a => a.text e f
  | fewest => s!"\{ any s } {e.decoded} \{ c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → |C| ≤ |T| }"
  | answers => s!"∀ T, |T| ≤ {S.most}: \{ s = ∂T } {e.decoded} \{ c ≠ ⊥ }"
  | unseen => s!"each z with ∂z = 0, L(z) ≠ 0 and |z| ≤ {2 * S.most} is one of {S.many₁} sets of {2 * S.half₁} errors or of {S.many₂} sets of {2 * S.half₂} errors"
  | tie second q => let h := S.half second
      s!"{Fact.everyOne e}, for each z with |z| = {2 * h}: ℙ[ A(z) ] ≤ C({2 * h - 1}, {h})·{power f h} = {q.text}"
  | ties q₁ q₂ q => s!"{Fact.everyOne e}: ℙ[ ∃ z, A(z) ] ≤ {S.many₁}·{q₁.text} + {S.many₂}·{q₂.text} = {q.text}"
  | either => s!"∀ T, |T| ≤ {S.most}: \{ s = ∂T } {e.decoded} \{ ¬E ∨ ∃ z, A(z) }"
  | many q => s!"ℙ[ |T| > {S.most} ] ≤ C({f.places.length}, {S.most + 1})·{power f (S.most + 1)} = {q.text}"
  | rest q => s!"ℙ[ E ∧ ¬∃ z, A(z) ] ≤ ℙ[ |T| > {S.most} ] ≤ {q.text}"
  | alike => s!"each half of a z with |z| = {2 * S.half₁} is in one of {S.table.total fun _ => 1} families F; Σ |F| = {S.table.total id}, Σ (|F| − 1) = {S.lost}"
  | low q => s!"{Fact.everyOne e}: ℙ[E] ≥ Σ (|F| − 1)·{one f S} = {q.text}"
  | first q => s!"ℙ[ E ∧ ∃ F, T ∈ F ] ≤ Σ (|F| − 1)·{one f S} = {q.text}"
  | outside q => let h := S.half₁
      s!"{Fact.everyOne e}, for each z with |z| = {2 * h}: ℙ[ A(z) ∧ ¬∃ F, T ∈ F ] ≤ (C({2 * h - 1}, {h})·{S.graph.length - 2 * h} + C({2 * h}, {h + 1}))·{power f (h + 1)} = {q.text}"
  | others q₁ q₂ q => s!"{Fact.everyOne e}: ℙ[ (∃ z, A(z)) ∧ ¬∃ F, T ∈ F ] ≤ {S.many₁}·{q₁.text} + {S.many₂}·{q₂.text} = {q.text}"
end FewestFact

/-- The lines above the derivation, what no answer means, and what `z` and `A(z)` are. -/
def Unseen.text (e : Experiment n) (f : Found) (S : Unseen) : List String := f.text e ++
  [if (List.range (2 ^ f.asked.parts.length)).all fun a => f.asked.at a none then "c = ⊥ if the decoder has no answer, and then E happens" else "?",
    s!"z ranges over all sets of errors with ∂z = 0, L(z) ≠ 0 and |z| ≤ {2 * S.most}",
    if S.fits f then "A(z) ≔ |T ∩ z| ≥ |z|/2 ∧ c = L(T ⊕ z)" else "?"] ++
  if S.given.isEmpty then [] else [s!"F ranges over families of errors T with |T| = {S.half₁}, one ∂T, and another L(T) for each T ∈ F"]
end LogicalQ
