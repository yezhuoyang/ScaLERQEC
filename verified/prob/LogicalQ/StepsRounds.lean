import LogicalQ.FewestNoise
import LogicalQ.RoundPrices
import LogicalQ.RoundNumbers
import LogicalQ.RoundFlow
import LogicalQ.SharpSum
import LogicalQ.StepsFewest
/-!
# The derivation for several rounds, with flipped results

A program runs in a loop, and at its end all checks are known.  An error on a qubit flips checks from its round on, and a flipped result is a change in two rounds.  `T` is the set of
places where something happens, and `z` is a smallest set that changes nothing that the decoder gets, but a logical operator.  `A(z)` says that at least half of `z` has happened,
and that the answer is what is flipped by the errors with this part of `z` replaced by the other one.  `B` says that at least half of two sets `z` without a common place has happened.
`F` is a family of sets with three errors that change the same checks, and different logical operators.  An error on a qubit and a flipped result can have different probabilities
(`shares`): then `A(z)` needs half of `z`, whatever kinds of places these are.

| rule | says |
|---|---|
| H-for | the flow of one round, for each round |
| H-decoder | what the decoder promises, proved on its program |
| H-search | one round: all sets of errors that no check sees, counted by the kernel, and the families `F` |
| H-rounds | so all rounds with flipped results have at most so many `z` |
| H-ties | `ℙ[A(z)] ≤ (2h − 1 choose h)·p^h` for `|z| = 2h` or `|z| = 2h − 1` |
| H-union | the probabilities of several events, added |
| H-groups | the decoder has one answer for a family, so the event happens for all of its sets but one, and `A(z)` for all halves but one |
| H-fewest | after few errors, the event does not happen, or `A(z)` holds for one `z`, or `B` |
| H-promise | so without `A(z)` and `B` the event needs many errors |
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise Finset Layers Layers.Far
open ScalerCore.Clifford (Op Product)
variable {n : ℕ}

/-- One round, and what the search has found in it. -/
structure Layered where
  rounds : ℕ
  /-- errors, checks and logical operators of one round -/
  errors : ℕ
  checks : ℕ
  values : ℕ
  /-- What an error flips: the low bits are the logical operators, and the next ones the checks. -/
  col : ℕ → ℕ
  /-- The decoder promises an answer for so many errors.  So sets with up to twice as many are needed. -/
  most : ℕ
  /-- In one round: sets with so many errors that no check sees, and with `true` only those that flip a logical operator -/
  classes : List (ℕ × Bool)
  /-- and how many of them there are, at most, if those with a part of this kind do not count. -/
  pieces : List ℕ
  /-- So many sets `z` have `a` errors on qubits, with `s` steps from the first round with an error to the last one: `kinds[s][a]`. -/
  kinds : List (List ℕ)
  /-- The families of one round.  Each number is a set of errors. -/
  groups : List (List ℕ)
  /-- how many families of all rounds have three sets, and the sum of `|F| − 1` -/
  threes : ℕ
  lost : ℕ
  /-- An error on a qubit has the probability `x₁·p/parts`, and a flipped result `x₂·p/parts`. -/
  shares : ℕ × ℕ := (1, 1)
  /-- `p/parts ≤ 1/scale` -/
  scale : ℕ := 4

namespace Layered
variable (S : Layered)
abbrev places : ℕ := S.rounds * (S.errors + S.checks)
abbrev bits : ℕ := (S.rounds + 1) * S.checks
/-- What an error or a flipped result flips. -/
abbrev flips : ℕ → ℕ := Layers.flipped S.errors S.checks S.values S.rounds S.col
def list : List ℕ := (List.range S.places).map S.flips
/-- `∂` and `L`, for sets of places -/
abbrev seen : Bits S.places →+ Bits S.bits := allChecks S.places S.checks S.rounds S.flips
abbrev changed : Bits S.places →+ Bits S.values := allLogical S.places S.checks S.values S.rounds S.flips
/-- the same in one round, without flipped results -/
abbrev inOne : Bits S.errors →+ Bits S.checks := act (lights S.values S.checks S.col)
/-- So many sets `z` have `a` errors over `s` steps. -/
def kind (s a : ℕ) : ℕ := (S.kinds.getD s []).getD a 0
/-- The parts of the probability at the place `j`. -/
def parts (j : ℕ) : ℕ := if j % (S.errors + S.checks) < S.errors then S.shares.1 else S.shares.2
/-- What this is for the kernel: nothing, if all are the same. -/
def partsOf : List ℕ := if S.shares = (1, 1) then [] else (List.range S.places).map S.parts
/-- The probability at the place `j`. -/
noncomputable def rates (f : Found) (V : Values) (j : ℕ) : ℝ := S.parts j * f.rate V
/-- The probability of an error on a qubit. -/
noncomputable def high (f : Found) (V : Values) : ℝ := S.shares.1 * f.rate V
/-- The price of one `z`, and of all whose half has `h` places. -/
def cost (z : Bits S.places) : ℕ := costOf S.shares (errorsIn z) (resultsIn z)
def price : ℕ → ℕ := priceOf S.shares S.scale S.most S.kind
/-- So often `(p/parts)^(t + 1)` is in the sum over all choices of `t + 1` places. -/
def tail : ℕ := if S.shares.1 = S.shares.2 then ch S.places (S.most + 1) * S.shares.1 ^ (S.most + 1) else mixed S.shares (S.rounds * S.errors) (S.rounds * S.checks) (S.most + 1)
/-- The sum over all `z`, with one answer for each family. -/
def firstOf (c : List ℕ) : List ℤ := firstP c (S.kind 0 6) S.threes S.shares.1
/-- With at most 6 places there are only sets with 6 errors in one round. -/
def least : Bool := (List.range 3).all fun s => (List.range (7 - 3 * s)).all fun a => (Nat.beq s 0 && Nat.beq a 6) || Nat.beq (S.kind s a) 0
/-- The families of all rounds. -/
abbrev family : Fin S.rounds × Fin S.groups.length → Finset (Finset (Fin S.places)) := Far.groups (errorAt S.errors S.checks S.rounds) S.groups

/-- The places of the assertion are those of the rounds. -/
structure Fits (f : Found) : Prop where
  places : f.places = single S.list
  shares : f.shares = S.partsOf
  bits : f.asked.bits.length = S.bits
  values : f.asked.parts.length = S.values
  each : f.asked.each = true
  asks : 0 < S.values

/-- `ℙ[B] ≤ q` or `ℙ[B] ≥ q`: this is derived for an event about the places `T` and the answer. -/
def Says (f : Found) (V : Values) {X : Type} (C : DecoderProof.IR.Decoder X) (words : X) (s : Direction) (B : Finset (Fin S.places) → Option (Bits S.values) → Prop) (q : ℝ) : Prop :=
  Noise.Says S.list S.places (S.rates f V) S.bits C words (read S.values) s B q

/-- The numbers are probabilities. -/
structure Small (f : Found) (V : Values) : Prop where
  zero : 0 ≤ f.rate V
  most : S.scale * f.rate V ≤ 1
  room : S.shares.1 ≤ S.scale ∧ S.shares.2 ≤ S.scale ∧ 0 < S.scale

/-- `A(z)` -/
def Tie (z : Bits S.places) (T : Finset (Fin S.places)) (c : Option (Bits S.values)) : Prop :=
  #(support z) ≤ 2 * #(T ∩ support z) ∧ c = some (S.changed (ofSet T) + S.changed z)
end Layered

/-- What a line of the derivation says. -/
inductive LayeredFact
  /-- a line of `Steps.lean` -/
  | fact (a : Fact)
  /-- Outcomes of one place that flip the same are one error, with the sum of their probabilities. -/
  | effects
  /-- `{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → |C| ≤ |T| }` -/
  | fewest
  /-- `∀ T, |T| ≤ t: { s = ∂T } ↦ { c ≠ ⊥ }` -/
  | answers
  /-- one round: all sets of errors that no check sees -/
  | one
  /-- all rounds: so many `z` -/
  | all
  /-- the families `F` -/
  | groups
  /-- `ℙ[ A(z) ] ≤ (2h − 1 choose h)·p^h`, for every decoder, or all choices of `h` places if they have different probabilities -/
  | tie
  /-- `ℙ[ ∃ z, A(z) ] ≤ q`, for every decoder -/
  | first (q : Rate)
  /-- `ℙ[B] ≤ (2·a)²` -/
  | two (a : Rate)
  /-- `∀ T, |T| ≤ t: { s = ∂T } ↦ { ¬E ∨ (∃ z, A(z)) ∨ B }` -/
  | either
  /-- `ℙ[ |T| > t ] ≤ q` -/
  | many (q : Rate)
  /-- `Σ (|F| − 1)·ℙ[ T has one set of F, and no other family ] ≥ q` -/
  | alone (q : Rate)

section
variable (e : Experiment n) (f : Found) (S : Layered)

open Classical in
def LayeredFact.Holds (V : Values) : LayeredFact → Prop
  | fact a => a.Holds e f V
  | effects => ∀ s T, e.start [] = some s → f.asked.table (n + e.apart.length) s f.given (unroll e.circuit) f.operators = some T → ∀ event : ℕ → Bool,
      ℙ (f.sources V) (fun S => event S.flips = true) =
        ∑ v ∈ range (2 ^ (f.asked.bits.length + f.asked.parts.length)), if event v then weight (T.map (Fault.row (e.noise.values V))) v else 0
  | fewest => e.decoder.promising.Fewest f.graph S.bits
  | answers => e.decoder.promising.Answered f.graph fun x => f.graph.count x ≤ S.most
  | one => (∀ y, S.inOne y = 0 ∨ 3 ≤ wt (S.inOne y)) ∧ ∀ p ∈ S.classes.zip S.pieces, #(univ.filter fun z : Bits S.errors => Piece S.inOne z ∧ InClass S.values S.col p.1 z) ≤ p.2
  | all => (∀ z, Smallest₁ S.seen S.changed z → 3 * stepsIn z ≤ resultsIn z ∧ (stepsIn z = 0 → resultsIn z = 0)) ∧
      ∀ s a, #(univ.filter fun z : Bits S.places => (Smallest₁ S.seen S.changed z ∧ wt z ≤ 2 * S.most) ∧ errorsIn z = a ∧ stepsIn z = s) ≤ S.kind s a
  | groups => (∀ k, ∀ h ∈ S.family k, #h = 3) ∧ (∀ k k', ∀ h ∈ S.family k, h ∈ S.family k' → k = k') ∧
      (∀ k, ∀ h ∈ S.family k, ∀ h' ∈ S.family k, S.seen (ofSet h) = S.seen (ofSet h') ∧ (h ≠ h' → S.changed (ofSet h) ≠ S.changed (ofSet h'))) ∧
      #(univ.filter fun k => #(S.family k) = 3) = S.threes ∧ ∑ k, (#(S.family k) - 1) = S.lost
  | tie => ∀ {X : Type} (C : DecoderProof.IR.Decoder X) (words : X) (z : Bits S.places), Layers.Unseen S.seen S.changed z →
      S.Says f V C words .most (S.Tie z) (S.cost z * f.rate V ^ ((wt z + 1) / 2))
  | first q => ∀ {X : Type} (C : DecoderProof.IR.Decoder X) (words : X), S.Says f V C words .most (fun T c => ∃ z, (Smallest₁ S.seen S.changed z ∧ wt z ≤ 2 * S.most) ∧ S.Tie z T c) (q.at V)
  | two a => ∀ {X : Type} (C : DecoderProof.IR.Decoder X) (words : X), S.Says f V C words .most (fun T _ => Two S.seen S.changed S.most T) ((2 * a.at V) ^ 2)
  | either => ∀ T, Possible (f.sources V) T → T.count ≤ S.most → Answer S.bits e.decoder.promising () T fun c =>
      ¬ f.asked.run ⟨T, some c⟩ ∨ Half S.seen S.changed S.most (placesIn S.places T) (read S.values (some c)) ∨ Two S.seen S.changed S.most (placesIn S.places T)
  | many q => (S.tail : ℝ) * f.rate V ^ (S.most + 1) = q.at V ∧
      ∀ {X : Type} (C : DecoderProof.IR.Decoder X) (words : X), S.Says f V C words .most (fun T _ => S.most < #T) (q.at V)
  | alone q => ∀ X : Finset ((Fin S.rounds × Fin S.groups.length) × Finset (Fin S.places)), (∀ x, x ∈ X ↔ Good S.family x.1 x.2) →
      q.at V ≤ ∑ x ∈ X, ((#(S.family x.1) - 1 : ℕ) : ℝ) * (S.high f V ^ 3 * (1 - S.high f V) ^ (#(Far.places S.family x.1) - 3) * Layers.Far.chance (fun i : Fin S.places => S.rates f V i) (Far.places S.family x.1)ᶜ x.2)
end

/-! ## The rules -/
section
variable {e : Experiment n} {f : Found} {S : Layered} {V : Values}

theorem Layered.list_length : S.list.length = S.places := by rw [Layered.list, List.length_map, List.length_range]
theorem Layered.list_is : ∀ j (h : j < S.list.length), S.list[j] = S.flips j := fun j h => by simp [Layered.list]
/-- Each place has its own probability. -/
theorem own_shared (u : ℝ) : ∀ {V : List ℕ} {k : List ℕ}, V.length = k.length → shared u (single V) k = own V fun j => k.getD j 0 * u
  | [], [], _ => rfl
  | v :: V, k :: K, h => congrArg ([(v, (k : ℝ) * u)] :: ·) (own_shared u (V := V) (k := K) (by simpa using h))
theorem own_congr {V : List ℕ} : ∀ {r s : ℕ → ℝ}, (∀ j < V.length, r j = s j) → own V r = own V s := by
  induction V with
  | nil => intros; rfl
  | cons v V ih =>
    intro r s h
    show [(v, r 0)] :: _ = [(v, s 0)] :: _
    rw [h 0 (by simp), ih fun j hj => h (j + 1) (by simpa using hj)]
theorem Layered.Fits.sources (h : S.Fits f) : f.sources V = own S.list (S.rates f V) := by
  by_cases one : S.shares = (1, 1)
  · rw [Found.sources_plain (by rw [h.shares, Layered.partsOf, if_pos one]), h.places, ← own_same]
    refine congrArg _ (funext fun j => ?_)
    show V.number f.parameter / f.parts = S.parts j * f.rate V
    rw [Layered.parts, one, ite_self, Nat.cast_one, one_mul]; rfl
  · have len : S.list.length = f.shares.length := by rw [h.shares, Layered.partsOf, if_neg one, Layered.list_length, List.length_map, List.length_range]
    by_cases none : f.shares = []
    · rw [none, List.length_nil] at len
      rw [Found.sources_plain none, h.places, List.length_eq_zero_iff.1 len]; rfl
    · rw [Found.sources_shared none, h.places, own_shared _ len]
      refine own_congr fun j hj => ?_
      show ((f.shares.getD j 0 : ℕ) : ℝ) * f.rate V = S.parts j * f.rate V
      rw [h.shares, Layered.partsOf, if_neg one]
      simp [List.getD_eq_getElem?_getD, Layered.list_length ▸ hj]
theorem Layered.Fits.can (h : S.Fits f) {T : Happened} (can : Possible (f.sources V) T) : Possible (same 0 (single S.list)) T := possible_own.1 (h.sources (V := V) ▸ can)

namespace Layered.Small
variable (small : S.Small f V)
include small
theorem share {k : ℕ} (h : k ≤ S.scale) : 0 ≤ (k : ℝ) * f.rate V ∧ (k : ℝ) * f.rate V ≤ 1 :=
  ⟨mul_nonneg (Nat.cast_nonneg k) small.zero, (mul_le_mul_of_nonneg_right (by exact_mod_cast h) small.zero).trans small.most⟩
theorem place (j : ℕ) : 0 ≤ S.rates f V j ∧ S.rates f V j ≤ 1 := small.share (by rw [Layered.parts]; split <;> [exact small.room.1; exact small.room.2.1])
theorem high : 0 ≤ S.high f V ∧ S.high f V ≤ 1 := small.share small.room.1

/-- The logic has the rules for sets of places. -/
theorem most_rules {X : Type} (C : DecoderProof.IR.Decoder X) (words : X) : Upper (fun i : Fin S.places => S.rates f V i) (Alike S.seen) (S.Says f V C words .most) :=
  upper_rules S.list_length (fun i => (small.place i).1) (fun i => (small.place i).2) (same_syndrome S.list_length S.list_is)
theorem least_rules {X : Type} (C : DecoderProof.IR.Decoder X) (words : X) : Lower (fun i : Fin S.places => S.rates f V i) (Alike S.seen) (S.Says f V C words .least) :=
  lower_rules S.list_length (fun i => (small.place i).1) (fun i => (small.place i).2) (same_syndrome S.list_length S.list_is)
end Layered.Small

theorem Layered.rates_is (j : Fin S.places) : S.rates f V j = ((if j.val % (S.errors + S.checks) < S.errors then S.shares.1 else S.shares.2 : ℕ) : ℝ) * f.rate V := rfl
/-- The places of errors on qubits. -/
theorem Layered.rates_error (t : Fin S.rounds) (q : Fin S.errors) : S.rates f V (errorAt S.errors S.checks S.rounds (t, q)) = S.high f V := by
  have := (place_on (m := S.checks) t (.inl q)).2 rfl
  show ((if (Layers.place S.errors S.checks S.rounds (t, .inl q)).val % (S.errors + S.checks) < S.errors then S.shares.1 else S.shares.2 : ℕ) : ℝ) * _ = _
  rw [if_pos this]; rfl
theorem Layered.rates_group (k : Fin S.rounds × Fin S.groups.length) : ∀ i ∈ Far.places S.family k, S.rates f V i = S.high f V := fun i hi => by
  rw [Far.places_groups, inRound, mem_map] at hi
  obtain ⟨q, -, rfl⟩ := hi
  exact S.rates_error _ q

/-- `E`, for sets of places -/
theorem Layered.Fits.run (h : S.Fits f) {r : Noise.Run} (can : Possible (f.sources V) r.errors) :
    f.asked.run r ↔ read S.values r.out ≠ some (S.changed (ofSet (placesIn S.places r.errors))) :=
  run_iff S.list_length S.list_is h.each h.bits h.values h.asks (h.can can)

/-- **H-for**: the flow of one round, for each round. -/
theorem H_for (h : f.checked e = true) : (LayeredFact.fact .flow).Holds e f S V := H_flow (V := V) h

/-- **Outcomes with the same effect** are one error: the law of the flipped bits is that of the noise of the circuit. -/
theorem H_effects (h : f.checked e = true) (own : f.shares ≠ []) (named : (e.noise.values V).number f.parameter = V.number f.parameter)
    (h0 : 0 ≤ V.number f.parameter) (h1 : V.number f.parameter ≤ f.most.1 / f.most.2) : LayeredFact.effects.Holds e f S V := by
  intro s T hs hT event
  simp only [Found.checked, Bool.and_eq_true, List.all_eq_true] at h
  have h := h.2 _ (Found.mem_vectors (List.length_replicate (n := e.bits.length) (a := false)))
  rw [e.start_zeros, hs] at h
  split at h
  · rename_i start c e1 e2
    cases e1
    simp only [hT, Bool.and_eq_true] at h
    have placed := h.2
    unfold Found.placed at placed
    split at placed
    · contradiction
    · rw [Found.sources_shared own]
      exact prob_sharedOf placed (by simp [Terms.Right, named]) h0 h1 event
  · cases h

/-- **H-decoder**: no set with this syndrome has fewer errors than the one of the answer. -/
theorem H_decoder_least (promised : e.decoder.promising.Fewest f.graph S.bits) : LayeredFact.fewest.Holds e f S V := promised

/-- **H-decoder**: an answer for few errors. -/
theorem H_decoder_some {P : DecoderProof.Choice → Prop} (answered : e.decoder.promising.Answered f.graph P) (enough : ∀ x, f.graph.count x ≤ S.most → P x) :
    LayeredFact.answers.Holds e f S V := fun x few => answered x (enough x few)

/-- **H-search**, in one round. -/
theorem H_one {b : ℕ} {rel : ℕ → ℕ} (relations : related S.errors S.values S.checks b S.col rel = true)
    (counts : ∀ p ∈ S.classes.zip S.pieces, #(by classical exact univ.filter fun z : Bits S.errors => Piece S.inOne z ∧ InClass S.values S.col p.1 z) ≤ p.2) :
    LayeredFact.one.Holds e f S V := ⟨three_or_none relations, fun p hp => (le_of_eq (by congr)).trans (counts p hp)⟩

/-- **H-rounds** -/
theorem H_rounds {r δ : ℕ} {a c : List ℕ} (graph : sparse S.errors S.values S.checks r S.col = true) (all : covers S.classes S.pieces a c (2 * S.most) δ = true)
    (few : 2 * S.most < 3 * δ + 3)
    (numbers : (List.range (2 * S.most / 3 + 1)).all (fun s => (List.range (2 * S.most - 3 * s + 1)).all fun N => Nat.beq (allRounds S.errors S.rounds a c s N) (S.kind s N)) = true)
    (one : LayeredFact.one.Holds e f S V) : LayeredFact.all.Holds e f S V := by
  classical
  have structure' : ∀ z, Smallest₁ S.seen S.changed z → 3 * stepsIn z ≤ resultsIn z ∧ (stepsIn z = 0 → resultsIn z = 0) := fun z h => results_in (sparse_right graph).2 one.1 h
  refine ⟨structure', fun s N => ?_⟩
  by_cases le : N + 3 * s ≤ 2 * S.most
  · have number := Nat.eq_of_beq_eq_true (List.all_eq_true.1 (List.all_eq_true.1 numbers s (List.mem_range.2 (by omega))) N (List.mem_range.2 (by omega)))
    rw [← number]
    refine le_trans (card_le_card fun z hz => ?_) ((count_places (sparse_right graph).2).trans
      (count_all (sparse_right graph).1 (fun p hp => (le_of_eq (by congr)).trans (one.2 p hp)) all (by omega) fun h => by omega))
    obtain ⟨-, a, b⟩ := mem_filter.1 hz
    exact mem_filter.2 ⟨mem_univ _, a.1, b⟩
  · rw [card_eq_zero.2 (filter_eq_empty_iff.2 fun z _ h => ?_)]
    · exact Nat.zero_le _
    · have := (structure' z h.1.1).1
      have := wt_in z
      have := h.1.2
      omega

/-- **H-search**: the families of one round are families of all rounds. -/
theorem H_groups_search {r : ℕ} (graph : sparse S.errors S.values S.checks r S.col = true) (round : Round S.errors S.checks S.values S.col S.groups)
    (threes : S.rounds * (S.groups.countP fun g => Nat.beq g.length 3) = S.threes) (lost : S.rounds * (S.groups.map fun g => g.length - 1).sum = S.lost) :
    LayeredFact.groups.Holds e f S V := by
  classical
  refine ⟨round.size, fun k k' h a b => round.group_apart a b, fun k h a h' b => round.group_alike (sparse_right graph).2 a b, ?_, ?_⟩
  · have one : ∀ gs : List (List ℕ), ∑ i : Fin gs.length, (if gs[i].length = 3 then 1 else 0) = gs.countP fun g => Nat.beq g.length 3 := fun gs => by
      induction gs with
      | nil => rfl
      | cons g gs ih =>
        rw [List.countP_cons, ← ih]
        refine (Fin.sum_univ_succ _).trans ?_
        rw [add_comm]; congr 1
        show (if g.length = 3 then 1 else 0) = _
        by_cases h : g.length = 3 <;> simp [h]
    rw [← threes, ← one, card_filter, Fintype.sum_prod_type]
    simp only [round.many]
    refine (sum_const (∑ i : Fin S.groups.length, if S.groups[i].length = 3 then 1 else 0)).trans ?_
    rw [card_univ, Fintype.card_fin, smul_eq_mul]
  · have one : ∀ gs : List (List ℕ), ∑ i : Fin gs.length, (gs[i].length - 1) = (gs.map fun g => g.length - 1).sum := fun gs => by
      induction gs with
      | nil => rfl
      | cons g gs ih => rw [List.map_cons, List.sum_cons, ← ih]; exact Fin.sum_univ_succ _
    rw [← lost, ← one, Fintype.sum_prod_type]
    simp only [round.many]
    refine (sum_const (∑ i : Fin S.groups.length, (S.groups[i].length - 1))).trans ?_
    rw [card_univ, Fintype.card_fin, smul_eq_mul]

theorem Layered.cost_nonneg (small : S.Small f V) (z : Bits S.places) : 0 ≤ (S.cost z : ℝ) * f.rate V ^ ((wt z + 1) / 2) := mul_nonneg (Nat.cast_nonneg _) (pow_nonneg small.zero _)

/-- Sets whose places have all the same probability. -/
theorem Layered.cost_same {z : Bits S.places} (h : resultsIn z = 0 ∨ S.shares.1 = S.shares.2) :
    (∀ i ∈ support z, S.rates f V i = S.high f V) ∧ (S.cost z : ℝ) * f.rate V ^ ((wt z + 1) / 2) = half (S.high f V) (wt z) := by
  refine ⟨fun i hi => ?_, by rw [Layered.cost, wt_in, costOf_same h]; rfl⟩
  rw [rates_is, Layered.high]
  congr 2
  split
  · rfl
  · rename_i no
    rcases h with h | h
    · have mem : i ∈ support z ∩ onResults S.errors S.checks S.rounds := mem_inter.2 ⟨hi, mem_filter.2 ⟨mem_univ _, no⟩⟩
      rw [card_eq_zero.1 ((support_on z).2.trans h)] at mem
      exact absurd mem (notMem_empty _)
    · exact h.symm

/-- **H-ties** -/
theorem H_tie (small : S.Small f V) : LayeredFact.tie.Holds e f S V := fun C words z h => by
  have U := small.most_rules C words
  by_cases same : resultsIn z = 0 ∨ S.shares.1 = S.shares.2
  · rw [(S.cost_same (f := f) (V := V) same).2]
    exact U.one (fun i => (small.place i).1) (fun i => (small.place i).2) (S.cost_same same).1 h
  · rw [Layered.cost, costOf, if_neg same, ← wt_in, ← hits_cost S.rates_is]
    exact U.mixed (fun i => (small.place i).1) fun i => (small.place i).2

open Classical in
/-- The sum over all `z`. -/
theorem Layered.sum_all (small : S.Small f V) (counts : LayeredFact.all.Holds e f S V) :
    ∑ z ∈ univ.filter (fun z : Bits S.places => Smallest₁ S.seen S.changed z ∧ wt z ≤ 2 * S.most), (S.cost z : ℝ) * f.rate V ^ ((wt z + 1) / 2) ≤
      ∑ h ∈ range (S.most + 1), (S.price h : ℝ) * f.rate V ^ h := by
  have s := sum_kinds (S := univ.filter fun z : Bits S.places => Smallest₁ S.seen S.changed z ∧ wt z ≤ 2 * S.most) (errors := errorsIn) (steps := stepsIn) (results := resultsIn)
    (x := S.shares) (M := S.scale) (W := S.most) (kind := S.kind) small.zero small.most small.room.2.2 (fun z hz => by rw [← wt_in]; exact (mem_filter.1 hz).2.2)
    (fun z hz => counts.1 z (mem_filter.1 hz).2.1) fun s a => by rw [filter_filter]; exact le_trans (le_of_eq (by congr)) (counts.2 s a)
  refine le_trans (le_of_eq (sum_congr rfl fun z _ => ?_)) s
  rw [wt_in]; rfl

/-- **H-union and H-groups**: one `z`. -/
theorem H_first {c : List ℕ} {q : Rate} (small : S.Small f V) (three : 3 ≤ S.most) (zeros : S.least = true) (costs : (List.range (S.most + 1)).map S.price = c)
    (counts : LayeredFact.all.Holds e f S V) (alike : LayeredFact.groups.Holds e f S V) (ties : LayeredFact.tie.Holds e f S V)
    (value : poly (S.firstOf c) (f.rate V) = q.at V) :
    (LayeredFact.first q).Holds e f S V := by
  classical
  intro X C words
  obtain ⟨size, apart, same, threes, -⟩ := alike
  set p := S.high f V
  obtain ⟨p0, p1⟩ : 0 ≤ p ∧ p ≤ 1 := small.high
  have p4 : 0 ≤ 15 * p ^ 4 := by positivity
  -- a set with at most 6 places has 6 errors in one round
  have six : ∀ z, Smallest₁ S.seen S.changed z → wt z ≤ 6 → errorsIn z = 6 ∧ stepsIn z = 0 ∧ resultsIn z = 0 := fun z h le => by
    obtain ⟨steps, still⟩ := counts.1 z h
    have w := wt_in z
    have zero := List.all_eq_true.1 (List.all_eq_true.1 zeros (stepsIn z) (List.mem_range.2 (by omega))) (errorsIn z) (List.mem_range.2 (by omega))
    simp only [Bool.or_eq_true, Bool.and_eq_true] at zero
    rcases zero with ⟨a, b⟩ | a
    · exact ⟨Nat.eq_of_beq_eq_true b, Nat.eq_of_beq_eq_true a, still (Nat.eq_of_beq_eq_true a)⟩
    · have none := counts.2 (stepsIn z) (errorsIn z)
      rw [Nat.eq_of_beq_eq_true a, Nat.le_zero, card_eq_zero] at none
      have mem : z ∈ univ.filter fun y : Bits S.places => (Smallest₁ S.seen S.changed y ∧ wt y ≤ 2 * S.most) ∧ errorsIn y = errorsIn z ∧ stepsIn y = stepsIn z :=
        mem_filter.2 ⟨mem_univ _, ⟨h, by omega⟩, rfl, rfl⟩
      have none' : (univ.filter fun y : Bits S.places => (Smallest₁ S.seen S.changed y ∧ wt y ≤ 2 * S.most) ∧ errorsIn y = errorsIn z ∧ stepsIn y = stepsIn z) = ∅ := by
        rw [← none]
      rw [none'] at mem
      exact absurd mem (notMem_empty _)
  have least : ∀ z, Layers.Unseen S.seen S.changed z → 6 ≤ wt z := fun z h => by
    by_contra lt
    obtain ⟨u, hu, part⟩ := h.smallest
    have le : wt u ≤ wt z := by have := wt_rest part; omega
    have := six u hu (by omega)
    have := wt_in u
    omega
  have most := (small.most_rules C words).sharp (t := S.most) three (fun i => (small.place i).1) (fun i => (small.place i).2) p0 p1 least
    (g := fun z => (S.cost z : ℝ) * f.rate V ^ ((wt z + 1) / 2))
    (fun z h w => ⟨(S.cost_same (.inl (six z h w.le).2.2)).1, by
      show (S.cost z : ℝ) * f.rate V ^ ((wt z + 1) / 2) = _
      rw [(S.cost_same (f := f) (V := V) (.inl (six z h w.le).2.2)).2, w]⟩) (fun z h _ => ties C words z h.toUnseen)
    size (G := univ.filter fun k => #(S.family k) = 3) (fun k hk => (mem_filter.1 hk).2) (fun k _ k' _ h a b => apart k k' h a b) fun k _ => same k
  refine (small.most_rules C words).larger (fun _ _ => id) most ?_
  have few : (#(univ.filter fun k => #(S.family k) = 3) : ℝ) = S.threes := by rw [← threes]
  have cs : ∀ h ∈ range (S.most + 1), (S.price h : ℝ) * f.rate V ^ h = (c.getD h 0 : ℝ) * f.rate V ^ h := fun h hh => by
    rw [← costs]; simp [List.getD_eq_getElem?_getD, mem_range.1 hh]
  rw [few, ← value, Layered.firstOf, ← first_sum, ← whole_sum _ c (S.most + 1) (by rw [← costs]; simp), sum_add_distrib]
  refine add_le_add (add_le_add ((Layered.sum_all small counts).trans (le_of_eq (sum_congr rfl cs))) ?_) le_rfl
  rw [← Finset.sum_filter, sum_const, nsmul_eq_mul]
  refine mul_le_mul_of_nonneg_right ?_ p4
  have : #((univ.filter fun z : Bits S.places => Smallest₁ S.seen S.changed z ∧ wt z ≤ 2 * S.most).filter fun z => wt z ≤ 6) ≤ S.kind 0 6 := by
    refine le_trans (card_le_card fun z hz => ?_) (le_trans (le_of_eq (by congr)) (counts.2 0 6))
    obtain ⟨a, b⟩ := mem_filter.1 hz
    have a := (mem_filter.1 a).2
    have := six z a.1 b
    exact mem_filter.2 ⟨mem_univ _, a, this.1, this.2.1⟩
  exact_mod_cast this

/-- **H-sum and H-union**: two sets `z` without a common place. -/
theorem H_two {c : List ℕ} {a : Rate} (small : S.Small f V) (costs : (List.range (S.most + 1)).map S.price = c) (counts : LayeredFact.all.Holds e f S V)
    (value : poly (whole c) (f.rate V) = a.at V) : (LayeredFact.two a).Holds e f S V := by
  classical
  intro X C words
  have pair : ∀ z, Smallest₁ S.seen S.changed z → wt z ≤ 2 * S.most →
      hits (fun i : Fin S.places => S.rates f V i) (support z) ((wt z + 1) / 2) ≤ 2 * ((S.cost z : ℝ) * f.rate V ^ ((wt z + 1) / 2)) := fun z _ _ => by
    by_cases same : resultsIn z = 0 ∨ S.shares.1 = S.shares.2
    · obtain ⟨rate, e⟩ := S.cost_same (f := f) (V := V) same
      rw [e, hits_same rate]; exact halves_le small.high.1 _
    · have := S.cost_nonneg small z
      rw [hits_cost S.rates_is]
      have e : S.cost z = mixed S.shares (errorsIn z) (resultsIn z) ((wt z + 1) / 2) := by rw [Layered.cost, costOf, if_neg same, wt_in]
      rw [e] at this ⊢
      linarith
  refine (small.most_rules C words).larger (fun _ _ => id) ((small.most_rules C words).two (fun i => (small.place i).1) (fun i => (small.place i).2) (S.cost_nonneg small) pair) ?_
  have cs : ∀ h ∈ range (S.most + 1), (S.price h : ℝ) * f.rate V ^ h = (c.getD h 0 : ℝ) * f.rate V ^ h := fun h hh => by
    rw [← costs]; simp [List.getD_eq_getElem?_getD, mem_range.1 hh]
  have s := (Layered.sum_all small counts).trans (le_of_eq (sum_congr rfl cs))
  rw [whole_sum _ c (S.most + 1) (by rw [← costs]; simp), value] at s
  exact pow_le_pow_left₀ (mul_nonneg (by norm_num) (sum_nonneg fun z _ => S.cost_nonneg small z)) (mul_le_mul_of_nonneg_left s (by norm_num)) 2

/-- **H-fewest** -/
theorem H_either (fits : S.Fits f) (dets : ∀ g ∈ f.graph, g.dets < 2 ^ S.bits) (order : (outputs f.graph S.bits).Perm S.list) (_ : Fact.flow.Holds e f V)
    (fewest : LayeredFact.fewest.Holds e f S V) (answers : LayeredFact.answers.Holds e f S V) : LayeredFact.either.Holds e f S V := fun T can few => by
  have few' : #(placesIn S.places T) ≤ S.most := by rw [← Noise.count_places S.list_length (fits.sources (V := V) ▸ can)]; exact few
  refine (Answer.belongs (K := S.values) S.list_length S.list_is dets order fewest answers (fits.can can) few').weaken fun c least => ?_
  exact (Least.cases (d := S.seen) (l := S.changed) least few').imp (fun h no => (fits.run (r := ⟨T, some c⟩) can).1 no h) id

/-- **H-sum**: many errors. -/
theorem H_many_places {q : Rate} (small : S.Small f V) (value : (S.tail : ℝ) * f.rate V ^ (S.most + 1) = q.at V) : (LayeredFact.many q).Holds e f S V := by
  classical
  refine ⟨value, fun {X} C words => ?_⟩
  have all := hit (ι := Fin S.places) (z := univ) (k := S.most + 1) (r := fun i : Fin S.places => S.rates f V i) (fun i => (small.place i).1) fun i => (small.place i).2
  have full : support (fun _ => 1 : Bits S.places) = univ := by ext j; simp [support]
  have sum : hits (fun i : Fin S.places => S.rates f V i) univ (S.most + 1) = S.tail * f.rate V ^ (S.most + 1) := by
    rw [Layered.tail]
    split
    · rename_i e
      rw [hits_same (p := S.high f V) fun i _ => by rw [S.rates_is, ← e, ite_self]; rfl, card_univ, Fintype.card_fin, ch_eq, Layered.high, mul_pow]; push_cast; ring
    · rw [← full, hits_cost S.rates_is]
      congr 3 <;> simp [errorsIn, resultsIn, split, wt]
  rw [sum, value] at all
  have U := small.most_rules C words
  exact U.larger (fun _ _ => id) (U.sum (fun T => S.most < #T) (univ.filter fun T => S.most + 1 ≤ #(T ∩ univ)) fun T => by simp only [mem_filter, mem_univ, true_and, inter_univ]; omega) all

/-- **H-union and H-promise**: `E` needs one `z`, or two, or many errors.  A number of 1 or more is always an upper end. -/
theorem H_upper {q₁ a q₃ q : Rate} (fits : S.Fits f) (small : S.Small f V) (first : (LayeredFact.first q₁).Holds e f S V) (two : (LayeredFact.two a).Holds e f S V)
    (either : LayeredFact.either.Holds e f S V) (many : (LayeredFact.many q₃).Holds e f S V) (le : 1 ≤ q.at V ∨ q₁.at V + (2 * a.at V) ^ 2 + q₃.at V ≤ q.at V) :
    (Fact.bound false .le q).Holds e f V := by
  classical
  show Rules (f.sources V) f.asked.bits.length e.decoder.promising () f.asked.run .most (q.at V)
  rw [fits.sources, fits.bits]
  have U := small.most_rules e.decoder.promising ()
  rcases le with le | le
  · have all := U.sum (fun _ => True) univ fun T => by simp
    rw [← powerset_univ, chance_all] at all
    exact Rules.larger (fun _ _ => trivial) (show Rules _ _ _ _ (fun _ => True) _ _ from all) le
  · have sure := Rules.sure (W := own S.list (S.rates f V)) (D := S.bits) (C := e.decoder.promising) (words := ()) (A := fun T => T.count ≤ S.most)
      (B := fun r => ¬ f.asked.run r ∨ Half S.seen S.changed S.most (placesIn S.places r.errors) (read S.values r.out) ∨ Two S.seen S.changed S.most (placesIn S.places r.errors)) (fits.sources (V := V) ▸ either)
    have sum : Rules _ _ _ _ _ _ _ := U.either (U.either (first _ _) (two _ _)) (many.2 _ _)
    refine ((sum.either sure).larger_possible fun r can run => ?_).larger (fun _ => id) (by rw [add_zero]; exact le)
    by_cases few : r.errors.count ≤ S.most
    · by_cases b : ¬ f.asked.run r ∨ Half S.seen S.changed S.most (placesIn S.places r.errors) (read S.values r.out) ∨ Two S.seen S.changed S.most (placesIn S.places r.errors)
      · rcases b with b | b | b
        · exact absurd run b
        · exact .inl (.inl (.inl b))
        · exact .inl (.inl (.inr b))
      · exact .inr ⟨few, b⟩
    · refine .inl (.inr ?_)
      show S.most < _
      rw [← Noise.count_places S.list_length can]; omega

/-- The kernel has compared the polynomials: this is the last inequality. -/
theorem Layered.upper_right {U : List ℤ} {c : List ℕ} {D : ℕ} {cuts more : List ℕ} {q₁ a q₃ q : Rate} (ok : upperOk U (S.firstOf c) (whole c) S.tail (S.most + 1) D cuts more = true)
    (small : S.Small f V) (le : D * f.rate V ≤ (more.getLastD 0 : ℕ)) (e₁ : poly (S.firstOf c) (f.rate V) = q₁.at V) (e₂ : poly (whole c) (f.rate V) = a.at V)
    (e₃ : (S.tail : ℝ) * f.rate V ^ (S.most + 1) = q₃.at V) (e : poly U (f.rate V) = q.at V) : 1 ≤ q.at V ∨ q₁.at V + (2 * a.at V) ^ 2 + q₃.at V ≤ q.at V := by
  rw [← e₁, ← e₂, ← e₃, ← e]
  exact_mod_cast upper_ok ok small.zero le

/-- The same for the lower end: `m` kinds of families. -/
theorem Layered.lower_right {kind : ℕ → ℕ × ℕ × ℕ × ℕ} {kinds : List ℕ} {m : ℕ} {L : List ℤ} {D : ℕ} {cuts more : List ℕ} {q : Rate} (few : (kinds.all fun k => Nat.blt k m) = true)
    (ok : lowerOk L (aloneP S.rounds S.groups.flatten.length S.shares.1 kind kinds m) D cuts more = true) (small : S.Small f V) (le : D * f.rate V ≤ (more.getLastD 0 : ℕ))
    (e : poly L (f.rate V) = q.at V) : q.at V ≤ 0 ∨ q.at V ≤ S.rounds * (kinds.map fun k => share S.rounds S.groups.flatten.length (S.high f V) (kind k)).sum := by
  rw [← e, Layered.high, alone_sum few]
  exact lower_ok ok small.zero le

/-- **H-search**, for the places of a family: which sets of other families can come in with errors at other places. -/
theorem H_alone {kind : ℕ → ℕ × ℕ × ℕ × ℕ} {kinds : List ℕ} {q : Rate} (small : S.Small f V) (round : Round S.errors S.checks S.values S.col S.groups)
    (many : S.groups.length = kinds.length) (look : scans kind S.groups.flatten S.groups kinds = true)
    (value : q.at V ≤ 0 ∨ q.at V ≤ S.rounds * (kinds.map fun k => share S.rounds S.groups.flatten.length (S.high f V) (kind k)).sum) : (LayeredFact.alone q).Holds e f S V := by
  classical
  intro X hX
  obtain ⟨p0, p1⟩ := small.high
  have rest : 0 ≤ 1 - S.high f V := by linarith
  have whole : q.at V ≤ _ := value.elim
    (fun h => h.trans (sum_nonneg fun k _ => sum_nonneg fun F _ => mul_nonneg (Nat.cast_nonneg _) (mul_nonneg (by positivity) (chance_nonneg (r := fun i : Fin S.places => S.rates f V i) (fun i => (small.place i).1) (fun i => (small.place i).2) _ _))))
    fun h => h.trans (round.lower (s := fun i : Fin S.places => S.rates f V i) (fun i => (small.place i).1) (fun i => (small.place i).2) p0 p1 S.rates_group many look)
  refine whole.trans (le_of_eq ?_)
  rw [sum_finset_product X univ (fun k => univ.filter (Good S.family k)) fun x => by simp [hX]]

/-- **H-groups**, for every decoder: it has one answer for a family, so `E` happens for all of its sets but one, always with the same errors at other places. -/
theorem H_lower {q : Rate} (fits : S.Fits f) (small : S.Small f V) (_ : Fact.flow.Holds e f V) (alike : LayeredFact.groups.Holds e f S V)
    (alone : (LayeredFact.alone q).Holds e f S V) : (Fact.bound true .ge q).Holds e f V := by
  classical
  intro X C words
  show Rules (f.sources V) f.asked.bits.length C words f.asked.run .least (q.at V)
  rw [fits.sources, fits.bits]
  obtain ⟨size, -, same, -⟩ := alike
  have least := (small.least_rules C words).ends (B := fun T c => c ≠ some (S.changed (ofSet T))) S.rates_group size
    (fun k F good a ha b hb => by
      show S.seen _ = S.seen _
      rw [ofSet_union (apart_of ha good.apart), ofSet_union (apart_of hb good.apart), map_add, map_add, (same k a ha b hb).1])
    (fun k F good c a ha b hb na nb => by
      by_contra ne
      rw [not_not] at na nb
      have x := Option.some.inj (na.symm.trans nb)
      rw [ofSet_union (apart_of ha good.apart), ofSet_union (apart_of hb good.apart), map_add, map_add] at x
      exact (same k a ha b hb).2 ne (add_right_cancel x)) alone
  exact Rules.smaller_possible (show Rules _ _ _ _ _ _ _ from least) fun r can h => (fits.run (V := V) (fits.sources (V := V) ▸ can)).2 h
end

/-! ## What Lean computes before -/

/-- **H-for**: Lean goes back through one round, and this gives the table of the whole circuit. -/
theorem Found.checked_rounds {e : Experiment n} {f : Found} {T : Noise.Turn} {s : Start} {N : ℕ} {given more : List (List Op)} {round rest : List Noisy} (same : f.same e = true)
    (quiet : f.quiet e = true) (circuit : unroll e.circuit = (List.replicate N round).flatten ++ rest) (lines : f.given = (List.replicate N given).flatten ++ more)
    (start : e.start [] = some s) (flow : (T.flow f.asked (n + e.apart.length) s N given round more rest f.operators).isSome = true)
    (table : f.placed (T.tables N) = true) : f.checked e = true := by
  have whole := T.flow_tables flow
  rw [← circuit, ← lines] at whole
  exact Found.checked_of_table same quiet start whole table

/-! ## The text of the lines -/

namespace Layered
variable (S : Layered)
/-- So many sets `z` have at least `N` errors and flipped results, if each step has just three results. -/
def sizes : List ℕ := (List.range (2 * S.most + 1)).map fun N => ((List.range (N / 3 + 1)).map fun s => S.kind s (N - 3 * s)).sum
/-- `(6, 504), (8, 6444), …`: at most 504 sets `z` with at most 6 errors and flipped results -/
def counted : List (ℕ × ℕ) := ((List.range S.sizes.length).filter fun N => S.sizes.getD N 0 ≠ 0).map fun N => (N, (S.sizes.take (N + 1)).sum)
/-- `120 with 6 errors (84 of them with L ≠ 0)` -/
def ofOne : List String := ((S.classes.zip S.pieces).filter fun c => !c.1.2).reverse.map fun c =>
  let some' := (S.classes.zip S.pieces).filter fun x => x.1.2 && x.1.1 = c.1.1
  s!"{if c.2 = 0 then "none" else toString c.2} with {c.1.1} errors" ++ String.join (some'.map fun x => s!" ({x.2} of them with L ≠ 0)")
/-- the same as the base of a power: `(2·p/3)` -/
def base (f : Found) (k : ℕ) : String := let r := f.part k; if r.level < 9 then s!"({r.text})" else r.text
def power (f : Found) (k h : ℕ) : String := (Rate.pow (f.part k) (.num h 0)).text
/-- `504·C(5, 3)·p³ + 5940·C(7, 4)·p⁴ + …`, or only the numbers if the places of these `z` have different probabilities -/
def ties (f : Found) : String := " + ".intercalate (((List.range (S.most + 1)).filter fun h => 0 < S.price h).map fun h =>
  let many := S.sizes.getD (2 * h - 1) 0 + S.sizes.getD (2 * h) 0
  if many * ch (2 * h - 1) h * S.shares.1 ^ h = S.price h then s!"{many}·C({2 * h - 1}, {h})·{power f S.shares.1 h}" else s!"{S.price h}·{power f 1 h}")
/-- All places have the same probability. -/
def alike : Bool := S.shares.1 = S.shares.2
end Layered

def LayeredFact.text (e : Experiment n) (f : Found) (S : Layered) : LayeredFact → String
  | fact a => a.text e f
  | effects => (e.effects f).getD "?"
  | fewest => s!"\{ any s } {e.decoded} \{ c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → |C| ≤ |T| }"
  | answers => s!"∀ T, |T| ≤ {S.most}: \{ s = ∂T } {e.decoded} \{ c ≠ ⊥ }"
  | one => s!"one round: errors on qubits flip no check, or at least 3. Sets that flip no check, and have no part like this: at most {comma S.ofOne}"
  | all => s!"all {S.rounds} rounds, with flipped results: at most {comma (S.counted.map fun x => s!"{x.2} z with |z| ≤ {x.1}")}"
  | groups => s!"{S.rounds * S.groups.length} families F; Σ (|F| − 1) = {S.lost}, and |F| = 3 for {S.threes} of them"
  | tie =>
    let high := Layered.base f S.shares.1; let low := Layered.base f S.shares.2
    if S.alike then s!"{Fact.everyOne e}, for each z: ℙ[ A(z) ] ≤ C(2h − 1, h)·{high}ʰ with h = ⌈|z|/2⌉"
    else s!"{Fact.everyOne e}, for each z with a errors on qubits and b flipped results: ℙ[ A(z) ] ≤ C(2h − 1, h)·{high}ʰ if b = 0, and ≤ Σ C(a, i)·C(b, h − i)·{high}ⁱ·{low}ʰ⁻ⁱ if not, with h = ⌈|z|/2⌉"
  | first q => s!"{Fact.everyOne e}: ℙ[ ∃ z, A(z) ] ≤ {S.ties f} + {S.kind 0 6}·15·{Layered.power f S.shares.1 4} − {S.threes}·({Layered.power f S.shares.1 3} − 18·{Layered.power f S.shares.1 4}) = {q.text}"
  | two a => s!"ℙ[B] ≤ (2·Σ {if S.alike then s!"C(2h − 1, h)·{Layered.base f S.shares.1}ʰ" else "of these ends for A(z)"})² ≤ {(Rate.pow (.mul (.num 2 0) a) (.num 2 0)).text}"
  | either => s!"∀ T, |T| ≤ {S.most}: \{ s = ∂T } {e.decoded} \{ ¬E ∨ (∃ z, A(z)) ∨ B }"
  | many q =>
    let k := S.most + 1
    if S.alike then s!"ℙ[ |T| > {S.most} ] ≤ C({S.places}, {k})·{Layered.power f S.shares.1 k} = {q.text}"
    else s!"ℙ[ |T| > {S.most} ] ≤ Σ C({S.rounds * S.errors}, i)·C({S.rounds * S.checks}, {k} − i)·{Layered.base f S.shares.1}ⁱ·{Layered.base f S.shares.2}{Noise.raised k}⁻ⁱ = {q.text}"
  | alone q => s!"Σ (|F| − 1)·ℙ[ alone(F) ] ≥ {q.text}"

/-- What the places of the assertion have to be, for the kernel. -/
def Layered.fits (f : Found) (S : Layered) : Bool := decide (f.places = single S.list) && decide (f.shares = S.partsOf) && decide (f.asked.bits.length = S.bits) &&
  decide (f.asked.parts.length = S.values) && f.asked.each && decide (0 < S.values)
theorem Layered.fits_iff {f : Found} {S : Layered} (h : S.fits f = true) : S.Fits f := by
  simp only [fits, Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.1.1.1, h.1.1.1.1.2, h.1.1.1.2, h.1.1.2, h.1.2, h.2⟩

/-- The lines above the derivation: what no answer means, and what `z`, `A(z)`, `B`, `F` and `alone(F)` are. -/
def Layered.text (e : Experiment n) (f : Found) (S : Layered) : List String := f.text e ++ if S.fits f then [
  "c = ⊥ if the decoder has no answer, and then E happens",
  s!"z ranges over all sets with ∂z = 0, L(z) ≠ 0, |z| ≤ {2 * S.most}, and no smaller part like this",
  "A(z) ≔ |T ∩ z| ≥ |z|/2 ∧ c = L(T ⊕ z)",
  "B ≔ ∃ z, z' without a common place: |T ∩ z| ≥ |z|/2 ∧ |T ∩ z'| ≥ |z'|/2",
  "F ranges over families of sets of 3 errors in one round, with one ∂ and another L for each set of F",
  "alone(F) ≔ T is one set of F (always the same one) and errors at other places, and with each set of F in its stead, T has no set of another family"] else ["?"]
end LogicalQ
