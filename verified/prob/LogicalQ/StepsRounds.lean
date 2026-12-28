import LogicalQ.FewestNoise
import LogicalQ.PieceCount
import LogicalQ.RoundFlow
import LogicalQ.SharpSum
import LogicalQ.StepsFewest
/-!
# The derivation for several rounds, with flipped results

A program runs in a loop, and at its end all checks are known.  An error on a qubit flips checks from its round on, and a flipped result is a change in two rounds.  `T` is the set of
places where something happens, and `z` is a smallest set that changes nothing that the decoder gets, but a logical operator.  `A(z)` says that at least half of `z` has happened,
and that the answer is what is flipped by the errors with this part of `z` replaced by the other one.  `B` says that at least half of two sets `z` without a common place has happened.
`Y` is a group of sets with three errors that change the same checks, and different logical operators.

| rule | says |
|---|---|
| H-for | the flow of one round, for each round |
| H-decoder | what the decoder promises, proved on its program |
| H-search | one round: all sets of errors that no check sees, counted by the kernel, and the groups `Y` |
| H-rounds | so all rounds with flipped results have at most so many `z` |
| H-ties | `ℙ[A(z)] ≤ (2h − 1 choose h)·p^h` for `|z| = 2h` or `|z| = 2h − 1` |
| H-union | the probabilities of several events, added |
| H-groups | the decoder has one answer for a group, so the event happens for all of its sets but one, and `A(z)` for all halves but one |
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
  /-- So many sets `z` with 0, 1, 2, … errors and flipped results all rounds have. -/
  sizes : List ℕ
  /-- The groups of one round.  Each number is a set of errors. -/
  groups : List (List ℕ)
  /-- how many groups of all rounds have three sets, and the sum of `|Y| − 1` -/
  threes : ℕ
  lost : ℕ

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
/-- The groups of all rounds. -/
abbrev family : Fin S.rounds × Fin S.groups.length → Finset (Finset (Fin S.places)) := Far.groups (errorAt S.errors S.checks S.rounds) S.groups

/-- The places of the assertion are those of the rounds. -/
structure Fits (f : Found) : Prop where
  places : f.places = single S.list
  bits : f.asked.bits.length = S.bits
  values : f.asked.parts.length = S.values
  each : f.asked.each = true
  asks : 0 < S.values

/-- `ℙ[B] ≤ q` or `ℙ[B] ≥ q`: this is derived for an event about the places `T` and the answer. -/
def Says (f : Found) (V : Values) {X : Type} (C : DecoderProof.IR.Decoder X) (words : X) (s : Direction) (B : Finset (Fin S.places) → Option (Bits S.values) → Prop) (q : ℝ) : Prop :=
  Noise.Says S.list S.places (f.rate V) S.bits C words (read S.values) s B q

/-- `A(z)` -/
def Tie (z : Bits S.places) (T : Finset (Fin S.places)) (c : Option (Bits S.values)) : Prop :=
  #(support z) ≤ 2 * #(T ∩ support z) ∧ c = some (S.changed (ofSet T) + S.changed z)
end Layered

/-- What a line of the derivation says. -/
inductive LayeredFact
  /-- a line of `Steps.lean` -/
  | fact (a : Fact)
  /-- `{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → |C| ≤ |T| }` -/
  | fewest
  /-- `∀ T, |T| ≤ t: { s = ∂T } ↦ { c ≠ ⊥ }` -/
  | answers
  /-- one round: all sets of errors that no check sees -/
  | one
  /-- all rounds: so many `z` -/
  | all
  /-- the groups `Y` -/
  | groups
  /-- `ℙ[ A(z) ] ≤ (2h − 1 choose h)·p^h`, for every decoder -/
  | tie
  /-- `ℙ[ ∃ z, A(z) ] ≤ q`, for every decoder -/
  | first (q : Rate)
  /-- `ℙ[B] ≤ (2·a)²` -/
  | two (a : Rate)
  /-- `∀ T, |T| ≤ t: { s = ∂T } ↦ { ¬E ∨ (∃ z, A(z)) ∨ B }` -/
  | either
  /-- `ℙ[ |T| > t ] ≤ q` -/
  | many (q : Rate)
  /-- `Σ (|Y| − 1)·ℙ[ T has one set of Y, and no other group ] ≥ q` -/
  | alone (q : Rate)

section
variable (e : Experiment n) (f : Found) (S : Layered)

open Classical in
def LayeredFact.Holds (V : Values) : LayeredFact → Prop
  | fact a => a.Holds e f V
  | fewest => e.decoder.promising.Fewest f.graph S.bits
  | answers => e.decoder.promising.Answered f.graph fun x => f.graph.count x ≤ S.most
  | one => (∀ y, S.inOne y = 0 ∨ 3 ≤ wt (S.inOne y)) ∧ ∀ p ∈ S.classes.zip S.pieces, #(univ.filter fun z : Bits S.errors => Piece S.inOne z ∧ InClass S.values S.col p.1 z) ≤ p.2
  | all => ∀ m ≤ 2 * S.most, #(univ.filter fun z : Bits S.places => Smallest₁ S.seen S.changed z ∧ wt z ≤ m) ≤ ∑ N ∈ range (m + 1), S.sizes.getD N 0
  | groups => (∀ k, ∀ h ∈ S.family k, #h = 3) ∧ (∀ k k', ∀ h ∈ S.family k, h ∈ S.family k' → k = k') ∧
      (∀ k, ∀ h ∈ S.family k, ∀ h' ∈ S.family k, S.seen (ofSet h) = S.seen (ofSet h') ∧ (h ≠ h' → S.changed (ofSet h) ≠ S.changed (ofSet h'))) ∧
      #(univ.filter fun k => #(S.family k) = 3) = S.threes ∧ ∑ k, (#(S.family k) - 1) = S.lost
  | tie => ∀ {X : Type} (C : DecoderProof.IR.Decoder X) (words : X) (z : Bits S.places), Layers.Unseen S.seen S.changed z → S.Says f V C words .most (S.Tie z) (half (f.rate V) (wt z))
  | first q => ∀ {X : Type} (C : DecoderProof.IR.Decoder X) (words : X), S.Says f V C words .most (fun T c => ∃ z, (Smallest₁ S.seen S.changed z ∧ wt z ≤ 2 * S.most) ∧ S.Tie z T c) (q.at V)
  | two a => ∀ {X : Type} (C : DecoderProof.IR.Decoder X) (words : X), S.Says f V C words .most (fun T _ => Two S.seen S.changed S.most T) ((2 * a.at V) ^ 2)
  | either => ∀ T, Possible (same (f.rate V) (single S.list)) T → T.count ≤ S.most → Answer S.bits e.decoder.promising () T fun c =>
      ¬ f.asked.run ⟨T, some c⟩ ∨ Half S.seen S.changed S.most (placesIn S.places T) (read S.values (some c)) ∨ Two S.seen S.changed S.most (placesIn S.places T)
  | many q => (S.places.choose (S.most + 1) : ℝ) * f.rate V ^ (S.most + 1) = q.at V ∧
      ∀ {X : Type} (C : DecoderProof.IR.Decoder X) (words : X), S.Says f V C words .most (fun T _ => S.most < #T) (q.at V)
  | alone q => ∀ X : Finset ((Fin S.rounds × Fin S.groups.length) × Finset (Fin S.places)), (∀ x, x ∈ X ↔ Good S.family x.1 x.2) →
      q.at V ≤ ∑ x ∈ X, ((#(S.family x.1) - 1 : ℕ) : ℝ) * (f.rate V ^ 3 * (1 - f.rate V) ^ (#(Far.places S.family x.1) - 3) * Layers.Far.chance (f.rate V) (Far.places S.family x.1)ᶜ x.2)
end

/-! ## Sums over sets that are counted -/

/-- If at most `s 0 + … + s m` of the `z` have a size of at most `m`, then the sum of `g` over their sizes is at most `Σ s N·g N`, for numbers `g` that get smaller. -/
theorem sum_counts {α : Type*} (A : Finset α) (w : α → ℕ) (s : ℕ → ℕ) : ∀ (W : ℕ) {g : ℕ → ℝ}, (∀ N, 0 ≤ g N) → Antitone g →
    (∀ m ≤ W, #(A.filter fun z => w z ≤ m) ≤ ∑ N ∈ range (m + 1), s N) → ∑ z ∈ A.filter (fun z => w z ≤ W), g (w z) ≤ ∑ N ∈ range (W + 1), (s N : ℝ) * g N := by
  intro W
  have cast : ∀ m, (#(A.filter fun z => w z ≤ m) ≤ ∑ N ∈ range (m + 1), s N) → (#(A.filter fun z => w z ≤ m) : ℝ) ≤ ∑ N ∈ range (m + 1), (s N : ℝ) := fun m h => by exact_mod_cast h
  induction W with
  | zero =>
    intro g pos _ count
    have c := cast 0 (count 0 le_rfl)
    rw [sum_congr rfl fun z hz => by rw [Nat.le_zero.1 (mem_filter.1 hz).2], sum_const, nsmul_eq_mul]
    simp only [zero_add, range_one, sum_singleton] at c ⊢
    exact mul_le_mul_of_nonneg_right c (pos 0)
  | succ W ih =>
    intro g pos down count
    set r := g (W + 1) with hr
    have h := ih (g := fun N => g (min N (W + 1)) - r) (fun N => sub_nonneg.2 (down (min_le_right _ _)))
      (fun a b ab => sub_le_sub_right (down (min_le_min_right _ ab)) r) fun m hm => count m (by omega)
    have c := cast (W + 1) (count (W + 1) le_rfl)
    have split : ∑ z ∈ A.filter (fun z => w z ≤ W + 1), g (w z) = ∑ z ∈ A.filter (fun z => w z ≤ W), (g (min (w z) (W + 1)) - r) + #(A.filter fun z => w z ≤ W + 1) * r := by
      have same : ∑ z ∈ A.filter (fun z => w z ≤ W + 1), (g (w z) - r) = ∑ z ∈ A.filter (fun z => w z ≤ W), (g (min (w z) (W + 1)) - r) := by
        refine (sum_congr rfl fun z hz => ?_).trans (sum_subset (fun z hz => ?_) fun z hz no => ?_).symm
        · rw [min_eq_left (mem_filter.1 hz).2]
        · exact mem_filter.2 ⟨(mem_filter.1 hz).1, (mem_filter.1 hz).2.trans (Nat.le_succ W)⟩
        · obtain ⟨a, b⟩ := mem_filter.1 hz
          have : w z = W + 1 := by
            by_contra ne; exact no (mem_filter.2 ⟨a, by omega⟩)
          rw [this, min_self, ← hr, sub_self]
      rw [← same, sum_sub_distrib, sum_const, nsmul_eq_mul]; ring
    have right : ∑ N ∈ range (W + 1), (s N : ℝ) * (g (min N (W + 1)) - r) = ∑ N ∈ range (W + 1), (s N : ℝ) * g N - (∑ N ∈ range (W + 1), (s N : ℝ)) * r := by
      rw [sum_mul, ← sum_sub_distrib]
      exact sum_congr rfl fun N hN => by rw [min_eq_left (by have := mem_range.1 hN; omega)]; ring
    rw [split, sum_range_succ (fun N => (s N : ℝ) * g N)]
    rw [right] at h
    rw [sum_range_succ (fun N => (s N : ℝ))] at c
    have := mul_le_mul_of_nonneg_right c (pos (W + 1))
    rw [← hr] at this ⊢
    linarith

/-! ## The rules -/
section
variable {e : Experiment n} {f : Found} {S : Layered} {V : Values}

theorem Layered.list_length : S.list.length = S.places := by rw [Layered.list, List.length_map, List.length_range]
theorem Layered.list_is : ∀ j (h : j < S.list.length), S.list[j] = S.flips j := fun j h => by simp [Layered.list]
theorem Layered.Fits.sources (h : S.Fits f) : f.sources V = same (f.rate V) (single S.list) := by rw [Found.sources, h.places]; rfl

/-- The logic has the rules for sets of places. -/
theorem Layered.most_rules (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1) {X : Type} (C : DecoderProof.IR.Decoder X) (words : X) :
    Upper (f.rate V) (Alike S.seen) (S.Says f V C words .most) := upper_rules S.list_length h0 h1 (same_syndrome S.list_length S.list_is)
theorem Layered.least_rules (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1) {X : Type} (C : DecoderProof.IR.Decoder X) (words : X) :
    Lower (f.rate V) (Alike S.seen) (S.Says f V C words .least) := lower_rules S.list_length h0 h1 (same_syndrome S.list_length S.list_is)

/-- `E`, for sets of places -/
theorem Layered.Fits.run (h : S.Fits f) {r : Noise.Run} (can : Possible (same (f.rate V) (single S.list)) r.errors) :
    f.asked.run r ↔ read S.values r.out ≠ some (S.changed (ofSet (placesIn S.places r.errors))) :=
  run_iff S.list_length S.list_is h.each h.bits h.values h.asks can

/-- **H-for**: the flow of one round, for each round. -/
theorem H_for (h : f.checked e = true) : (LayeredFact.fact .flow).Holds e f S V := H_flow (V := V) h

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
    (few : 2 * S.most < 3 * δ + 3) (numbers : ∀ N < 2 * S.most + 1, allRounds S.errors S.rounds 3 a c N = S.sizes.getD N 0) (one : LayeredFact.one.Holds e f S V) :
    LayeredFact.all.Holds e f S V := by
  classical
  intro m hm
  have pos : ∀ N : ℕ, 0 ≤ if N ≤ m then (1 : ℝ) else 0 := fun N => by split <;> norm_num
  have down : Antitone fun N : ℕ => if N ≤ m then (1 : ℝ) else 0 := fun x y xy => by
    dsimp only
    split <;> split
    · exact le_rfl
    · omega
    · exact zero_le_one
    · exact le_rfl
  have s := (sum_places (n := S.errors) (m := S.checks) (K := S.values) (R := S.rounds) (W := 2 * S.most) (sparse_right graph).2 pos).trans
    ((sum_errors pos).trans (sum_all pos down (sparse_right graph).1 one.1 (fun p hp => (le_of_eq (by congr)).trans (one.2 p hp)) all few))
  have left : (#(univ.filter fun z : Bits S.places => Smallest₁ S.seen S.changed z ∧ wt z ≤ m) : ℝ) =
      ∑ z ∈ univ.filter (fun z : Bits S.places => Smallest₁ S.seen S.changed z ∧ wt z ≤ 2 * S.most), if wt z ≤ m then (1 : ℝ) else 0 := by
    rw [sum_boole, filter_filter]
    congr 2
    ext z
    simp only [mem_filter, mem_univ, true_and]
    constructor
    · rintro ⟨a, b⟩; exact ⟨⟨a, b.trans hm⟩, b⟩
    · rintro ⟨⟨a, -⟩, b⟩; exact ⟨a, b⟩
  have right : ∑ N ∈ range (2 * S.most + 1), (allRounds S.errors S.rounds 3 a c N : ℝ) * (if N ≤ m then (1 : ℝ) else 0) = ∑ N ∈ range (m + 1), (S.sizes.getD N 0 : ℝ) := by
    rw [← sum_subset (range_subset_range.2 (by omega : m + 1 ≤ 2 * S.most + 1)) fun N _ no => by rw [if_neg fun h => no (mem_range.2 (by omega)), mul_zero]]
    exact sum_congr rfl fun N hN => by have := mem_range.1 hN; rw [if_pos (by omega), mul_one, numbers N (by omega)]
  rw [right] at s
  have goal : (#(univ.filter fun z : Bits S.places => Smallest₁ S.seen S.changed z ∧ wt z ≤ m) : ℝ) ≤ ∑ N ∈ range (m + 1), (S.sizes.getD N 0 : ℝ) := by
    rw [left]; exact le_trans (le_of_eq (sum_congr (by congr) fun _ _ => rfl)) s
  exact le_trans (le_of_eq (by congr)) (by exact_mod_cast goal)

/-- **H-search**: the groups of one round are groups of all rounds. -/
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

/-- **H-ties** -/
theorem H_tie (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1) : LayeredFact.tie.Holds e f S V := fun C words _ h => (S.most_rules h0 h1 C words).one h0 h1 h

/-- The sum over all `z` with numbers that get smaller. -/
theorem Layered.sum_all (counts : LayeredFact.all.Holds e f S V) {g : ℕ → ℝ} (pos : ∀ N, 0 ≤ g N) (down : Antitone g) :
    ∑ z ∈ (by classical exact univ.filter fun z : Bits S.places => Smallest₁ S.seen S.changed z ∧ wt z ≤ 2 * S.most), g (wt z) ≤ ∑ N ∈ range (2 * S.most + 1), (S.sizes.getD N 0 : ℝ) * g N := by
  classical
  have same : ∀ m, (univ.filter fun z : Bits S.places => Smallest₁ S.seen S.changed z ∧ wt z ≤ m) = (univ.filter fun z : Bits S.places => Smallest₁ S.seen S.changed z).filter fun z => wt z ≤ m :=
    fun m => (filter_filter _ _ _).symm
  refine le_trans (le_of_eq (sum_congr (by rw [← same]) fun _ _ => rfl))
    (sum_counts (univ.filter fun z : Bits S.places => Smallest₁ S.seen S.changed z) wt (fun N => S.sizes.getD N 0) (2 * S.most) pos down fun m hm => ?_)
  rw [← same]
  exact le_trans (le_of_eq (by congr)) (counts m hm)

/-- **H-union and H-groups**: one `z`. -/
theorem H_first {q : Rate} (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1 / 4) (three : 3 ≤ S.most) (zeros : ∀ N < 6, S.sizes.getD N 0 = 0)
    (counts : LayeredFact.all.Holds e f S V) (alike : LayeredFact.groups.Holds e f S V) (ties : LayeredFact.tie.Holds e f S V)
    (value : ∑ N ∈ range (2 * S.most + 1), (S.sizes.getD N 0 : ℝ) * half (f.rate V) N + S.sizes.getD 6 0 * (15 * f.rate V ^ 4) + S.threes * (18 * f.rate V ^ 4 - f.rate V ^ 3) = q.at V) :
    (LayeredFact.first q).Holds e f S V := by
  classical
  intro X C words
  obtain ⟨size, apart, same, threes, -⟩ := alike
  set p := f.rate V
  have p4 : 0 ≤ 15 * p ^ 4 := by positivity
  have least : ∀ z, Layers.Unseen S.seen S.changed z → 6 ≤ wt z := fun z h => by
    by_contra lt
    obtain ⟨u, hu, part⟩ := h.smallest
    have le : wt u ≤ wt z := by have := wt_rest part; omega
    have none := counts 5 (by omega)
    rw [sum_eq_zero fun N hN => zeros N (mem_range.1 hN), Nat.le_zero, card_eq_zero] at none
    have mem : u ∈ univ.filter fun z : Bits S.places => Smallest₁ S.seen S.changed z ∧ wt z ≤ 5 := mem_filter.2 ⟨mem_univ _, hu, by omega⟩
    rw [none] at mem
    exact absurd mem (notMem_empty _)
  have most := (S.most_rules h0 (by linarith) C words).sharp (t := S.most) three h0 (by linarith) least (ties C words) size (G := univ.filter fun k => #(S.family k) = 3)
    (fun k hk => (mem_filter.1 hk).2) (fun k _ k' _ h a b => apart k k' h a b) fun k _ => same k
  refine (S.most_rules h0 (by linarith) C words).larger (fun _ _ => id) most ?_
  have down : Antitone fun N : ℕ => half p N + if N ≤ 6 then 15 * p ^ 4 else 0 := (half_down h0 h1).add fun a b ab => by
    split <;> split
    · exact le_rfl
    · omega
    · exact p4
    · exact le_rfl
  have s := Layered.sum_all counts (fun N => add_nonneg (half_pos h0 N) (by split <;> positivity)) down
  have few : (#(univ.filter fun k => #(S.family k) = 3) : ℝ) = S.threes := by rw [← threes]
  rw [few, ← value]
  refine add_le_add (le_trans (le_of_eq (sum_congr (by congr) fun _ _ => rfl)) (s.trans (le_of_eq ?_))) le_rfl
  simp only [mul_add, sum_add_distrib, mul_ite, mul_zero]
  congr 1
  rw [sum_eq_single 6 (fun N _ ne => ?_) fun no => absurd (mem_range.2 (by omega)) no, if_pos le_rfl]
  split
  · rw [zeros N (by omega)]; simp
  · rfl

/-- **H-sum and H-union**: two sets `z` without a common place. -/
theorem H_two {a : Rate} (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1 / 4) (counts : LayeredFact.all.Holds e f S V)
    (value : ∑ N ∈ range (2 * S.most + 1), (S.sizes.getD N 0 : ℝ) * half (f.rate V) N = a.at V) : (LayeredFact.two a).Holds e f S V := by
  classical
  intro X C words
  refine (S.most_rules h0 (by linarith) C words).larger (fun _ _ => id) ((S.most_rules h0 (by linarith) C words).two h0 (by linarith)) ?_
  have s := Layered.sum_all counts (half_pos h0) (half_down h0 h1)
  rw [value] at s
  exact pow_le_pow_left₀ (mul_nonneg (by norm_num) (sum_nonneg fun z _ => half_pos h0 _)) (mul_le_mul_of_nonneg_left (le_trans (le_of_eq (sum_congr (by congr) fun _ _ => rfl)) s) (by norm_num)) 2

/-- **H-fewest** -/
theorem H_either (fits : S.Fits f) (dets : ∀ g ∈ f.graph, g.dets < 2 ^ S.bits) (order : (outputs f.graph S.bits).Perm S.list) (_ : Fact.flow.Holds e f V)
    (fewest : LayeredFact.fewest.Holds e f S V) (answers : LayeredFact.answers.Holds e f S V) : LayeredFact.either.Holds e f S V := fun T can few => by
  have few' : #(placesIn S.places T) ≤ S.most := by rw [← count_places S.list_length can]; exact few
  refine (Answer.belongs (K := S.values) S.list_length S.list_is dets order fewest answers can few').weaken fun c least => ?_
  exact (Least.cases (d := S.seen) (l := S.changed) least few').imp (fun h no => (fits.run (r := ⟨T, some c⟩) can).1 no h) id

/-- **H-sum**: many errors. -/
theorem H_many_places {q : Rate} (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1) (value : (S.places.choose (S.most + 1) : ℝ) * f.rate V ^ (S.most + 1) = q.at V) :
    (LayeredFact.many q).Holds e f S V := by
  classical
  refine ⟨value, fun {X} C words => ?_⟩
  have := hit (ι := Fin S.places) (z := univ) (k := S.most + 1) h0 h1
  rw [card_univ, Fintype.card_fin, value] at this
  have U := S.most_rules h0 h1 C words
  exact U.larger (fun _ _ => id) (U.sum (fun T => S.most < #T) (univ.filter fun T => S.most + 1 ≤ #(T ∩ univ)) fun T => by simp only [mem_filter, mem_univ, true_and, inter_univ]; omega) this

/-- **H-union and H-promise**: `E` needs one `z`, or two, or many errors.  A number of 1 or more is always an upper end. -/
theorem H_upper {q₁ a q₃ q : Rate} (fits : S.Fits f) (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1) (first : (LayeredFact.first q₁).Holds e f S V) (two : (LayeredFact.two a).Holds e f S V)
    (either : LayeredFact.either.Holds e f S V) (many : (LayeredFact.many q₃).Holds e f S V) (le : 1 ≤ q.at V ∨ q₁.at V + (2 * a.at V) ^ 2 + q₃.at V ≤ q.at V) :
    (Fact.bound false .le q).Holds e f V := by
  classical
  show Rules (f.sources V) f.asked.bits.length e.decoder.promising () f.asked.run .most (q.at V)
  rw [fits.sources, fits.bits]
  have U := S.most_rules h0 h1 e.decoder.promising ()
  rcases le with le | le
  · have all := U.sum (fun _ => True) univ fun T => by simp
    rw [← powerset_univ, chance_all] at all
    exact Rules.larger (fun _ _ => trivial) (show Rules _ _ _ _ (fun _ => True) _ _ from all) le
  · have sure := Rules.sure (W := same (f.rate V) (single S.list)) (D := S.bits) (C := e.decoder.promising) (words := ()) (A := fun T => T.count ≤ S.most)
      (B := fun r => ¬ f.asked.run r ∨ Half S.seen S.changed S.most (placesIn S.places r.errors) (read S.values r.out) ∨ Two S.seen S.changed S.most (placesIn S.places r.errors)) either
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
      rw [← count_places S.list_length can]; omega

/-- **H-search**, for the places of a group: which sets of other groups can come in with errors at other places. -/
theorem H_alone {kind : ℕ → ℕ × ℕ × ℕ × ℕ} {kinds : List ℕ} {q : Rate} (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1) (round : Round S.errors S.checks S.values S.col S.groups)
    (many : S.groups.length = kinds.length) (look : scans kind S.groups.flatten S.groups kinds = true)
    (value : q.at V ≤ 0 ∨ q.at V ≤ S.rounds * (kinds.map fun k => share S.rounds S.groups.flatten.length (f.rate V) (kind k)).sum) : (LayeredFact.alone q).Holds e f S V := by
  classical
  intro X hX
  have rest : 0 ≤ 1 - f.rate V := by linarith
  have whole : q.at V ≤ _ := value.elim
    (fun h => h.trans (sum_nonneg fun k _ => sum_nonneg fun F _ => mul_nonneg (Nat.cast_nonneg _) (mul_nonneg (by positivity) (chance_nonneg h0 h1 _ _))))
    fun h => h.trans (round.lower h0 h1 many look)
  refine whole.trans (le_of_eq ?_)
  rw [sum_finset_product X univ (fun k => univ.filter (Good S.family k)) fun x => by simp [hX]]

/-- **H-groups**, for every decoder: it has one answer for a group, so `E` happens for all of its sets but one, always with the same errors at other places. -/
theorem H_lower {q : Rate} (fits : S.Fits f) (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1) (_ : Fact.flow.Holds e f V) (alike : LayeredFact.groups.Holds e f S V)
    (alone : (LayeredFact.alone q).Holds e f S V) : (Fact.bound true .ge q).Holds e f V := by
  classical
  intro X C words
  show Rules (f.sources V) f.asked.bits.length C words f.asked.run .least (q.at V)
  rw [fits.sources, fits.bits]
  obtain ⟨size, -, same, -⟩ := alike
  have least := (S.least_rules h0 h1 C words).ends (B := fun T c => c ≠ some (S.changed (ofSet T))) size
    (fun k F good a ha b hb => by
      show S.seen _ = S.seen _
      rw [ofSet_union (apart_of ha good.apart), ofSet_union (apart_of hb good.apart), map_add, map_add, (same k a ha b hb).1])
    (fun k F good c a ha b hb na nb => by
      by_contra ne
      rw [not_not] at na nb
      have x := Option.some.inj (na.symm.trans nb)
      rw [ofSet_union (apart_of ha good.apart), ofSet_union (apart_of hb good.apart), map_add, map_add] at x
      exact (same k a ha b hb).2 ne (add_right_cancel x)) alone
  exact Rules.smaller_possible (show Rules _ _ _ _ _ _ _ from least) fun r can h => (fits.run can).2 h
end

/-! ## What Lean computes before -/

/-- **H-for**: Lean goes back through one round, and this gives the table of the whole circuit. -/
theorem Found.checked_rounds {e : Experiment n} {f : Found} {T : Turn} {s : Start} {N : ℕ} {given more : List (List Op)} {round rest : List Noisy} (same : f.same e = true)
    (none : e.bits = []) (quiet : f.quiet e = true) (circuit : unroll e.circuit = (List.replicate N round).flatten ++ rest) (lines : f.given = (List.replicate N given).flatten ++ more)
    (start : e.start [] = some s) (flow : (T.flow f.asked (n + e.apart.length) s N given round more rest f.operators).isSome = true)
    (table : placesOf (T.tables N) (f.asked.bits.length + f.asked.parts.length) [(f.parameter, 1, 1, 1)] f.parts f.errors f.most.1 f.most.2 f.places = true) : f.checked e = true := by
  have whole := T.flow_tables flow
  rw [← circuit, ← lines] at whole
  simp only [Found.same, Found.quiet, checked, Bool.and_eq_true, List.all_eq_true] at same quiet ⊢
  refine ⟨same, fun x hx => ?_⟩
  have h := quiet x hx
  have : x = [] := by rw [none] at hx; exact List.mem_singleton.1 hx
  subst this
  rw [start] at h ⊢
  split at h
  · rename_i start' c h1 h2
    cases h1
    simp only [h2, whole, Bool.and_eq_true]
    exact ⟨h, table⟩
  · cases h

/-! ## The text of the lines -/

namespace Layered
variable (S : Layered)
/-- `(6, 504), (8, 6444), …`: at most 504 sets `z` with at most 6 errors and flipped results -/
def counted : List (ℕ × ℕ) := ((List.range S.sizes.length).filter fun N => S.sizes.getD N 0 ≠ 0).map fun N => (N, (S.sizes.take (N + 1)).sum)
/-- `120 with 6 errors (84 of them with L ≠ 0)` -/
def ofOne : List String := ((S.classes.zip S.pieces).filter fun c => !c.1.2).reverse.map fun c =>
  let some' := (S.classes.zip S.pieces).filter fun x => x.1.2 && x.1.1 = c.1.1
  s!"{if c.2 = 0 then "none" else toString c.2} with {c.1.1} errors" ++ String.join (some'.map fun x => s!" ({x.2} of them with L ≠ 0)")
/-- `504·C(5, 3)·p³ + 5940·C(7, 4)·p⁴ + …` -/
def ties (f : Found) : String := " + ".intercalate (((List.range (S.most + 1)).map fun h => (h, S.sizes.getD (2 * h - 1) 0 + S.sizes.getD (2 * h) 0)).filter (fun x => 0 < x.1 && 0 < x.2)
  |>.map fun x => s!"{x.2}·C({2 * x.1 - 1}, {x.1})·{FewestFact.power f x.1}")
end Layered

def LayeredFact.text (e : Experiment n) (f : Found) (S : Layered) : LayeredFact → String
  | fact a => a.text e f
  | fewest => s!"\{ any s } {e.decoded} \{ c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → |C| ≤ |T| }"
  | answers => s!"∀ T, |T| ≤ {S.most}: \{ s = ∂T } {e.decoded} \{ c ≠ ⊥ }"
  | one => s!"one round: errors on qubits flip no check, or at least 3. Sets that flip no check, and have no part like this: at most {comma S.ofOne}"
  | all => s!"all {S.rounds} rounds, with flipped results: at most {comma (S.counted.map fun x => s!"{x.2} z with |z| ≤ {x.1}")}"
  | groups => s!"{S.rounds * S.groups.length} groups Y; Σ (|Y| − 1) = {S.lost}, and |Y| = 3 for {S.threes} of them"
  | tie => s!"for every decoder, for each z: ℙ[ A(z) ] ≤ C(2h − 1, h)·{f.parameter}ʰ with h = ⌈|z|/2⌉"
  | first q => s!"for every decoder: ℙ[ ∃ z, A(z) ] ≤ {S.ties f} + {S.sizes.getD 6 0}·15·{FewestFact.power f 4} − {S.threes}·({FewestFact.power f 3} − 18·{FewestFact.power f 4}) = {q.text}"
  | two a => s!"ℙ[B] ≤ (2·Σ C(2h − 1, h)·{f.parameter}ʰ)² ≤ {(Rate.pow (.mul (.num 2 0) a) (.num 2 0)).text}"
  | either => s!"∀ T, |T| ≤ {S.most}: \{ s = ∂T } {e.decoded} \{ ¬E ∨ (∃ z, A(z)) ∨ B }"
  | many q => s!"ℙ[ |T| > {S.most} ] ≤ C({S.places}, {S.most + 1})·{FewestFact.power f (S.most + 1)} = {q.text}"
  | alone q => s!"Σ (|Y| − 1)·ℙ[ alone(Y) ] ≥ {q.text}"

/-- What the places of the assertion have to be, for the kernel. -/
def Layered.fits (f : Found) (S : Layered) : Bool := decide (f.places = single S.list) && decide (f.asked.bits.length = S.bits) && decide (f.asked.parts.length = S.values) &&
  f.asked.each && decide (0 < S.values)
theorem Layered.fits_iff {f : Found} {S : Layered} (h : S.fits f = true) : S.Fits f := by
  simp only [fits, Bool.and_eq_true, decide_eq_true_eq] at h
  exact ⟨h.1.1.1.1, h.1.1.1.2, h.1.1.2, h.1.2, h.2⟩

/-- The lines above the derivation: what no answer means, and what `z`, `A(z)`, `B`, `Y` and `alone(Y)` are. -/
def Layered.text (e : Experiment n) (f : Found) (S : Layered) : List String := f.text e ++ if S.fits f then [
  "c = ⊥ if the decoder has no answer, and then E happens",
  s!"z ranges over all sets with ∂z = 0, L(z) ≠ 0, |z| ≤ {2 * S.most}, and no smaller part like this",
  "A(z) ≔ |T ∩ z| ≥ |z|/2 ∧ c = L(T ⊕ z)",
  "B ≔ ∃ z, z' without a common place: |T ∩ z| ≥ |z|/2 ∧ |T ∩ z'| ≥ |z'|/2",
  "Y ranges over groups of sets of 3 errors in one round, with one ∂ and another L for each set of Y",
  "alone(Y) ≔ T is one set of Y (always the same one) and errors at other places, and with each set of Y in its stead, T has no set of another group"] else ["?"]
end LogicalQ
