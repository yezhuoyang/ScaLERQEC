import LogicalQ.StepsGiven
import LogicalQ.Cycles
/-!
# Both ends for more than half of a smallest set

For a larger code the kernel cannot count all syndromes, as `StepsShares.lean` does, but it can list the small sets `z` of errors that no check sees and that flip a logical operator.  The
decoder takes a smallest set.  So if the event happens for few errors `T`, at least half of some `z` is in `T`, and the answer is `L(T ⊕ z)`.  This gives a number for each `z` and each `k`:
from the sets with `k` errors that have half of `z`, only one of `T` and `T ⊕ z` counts, and all sets with more than half of `z` count.  The lines are those of `StepsFewest.lean`, and these.

| rule | says |
|---|---|
| H-search | the kernel lists the `z`: each small set that no check sees and that flips a logical operator is one of them and errors that flip nothing |
| H-fewest | after few errors, the event does not happen, or `A(z)` holds for one `z` |
| H-ties | `ℙ[ A(z) ∧ |T| = k ]`: half of `z`, for one of `T` and `T ⊕ z`, or more than half |
| H-union | the sum over all `z`, and over all `k` |
| H-twins | for every decoder: if some `z` have no error in common, `T` has half of at most one of them, and the event happens for one of `T` and `T ⊕ z` |
| H-share | each number is a share of all sets with `k` errors: `ℙ[ E | |T| = k ]`, see `StepsGiven.lean` |
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise Noise.BySyndrome
open DecoderProof (Graph)
variable {n : ℕ}

/-- What the search for small sets has found. -/
structure SmallSets where
  /-- the errors, in the order of `Found.places` -/
  graph : Graph
  /-- The decoder promises an answer for so many errors.  So sets with up to twice as many are needed. -/
  most : ℕ
  /-- The smallest sets have `2·first` errors. -/
  first : ℕ
  /-- `many[i]` sets with `2·(first + i)` errors -/
  many : List ℕ
  /-- Each number is a set: bit `j` is the error number `j`. -/
  sets : List ℕ
  /-- Some of the smallest ones, and no two of them have an error in common. -/
  apart : List ℕ
  /-- Of the sets with `0, 1, …` errors, so many are lost at least -/
  low : List ℕ
  /-- and at most. -/
  high : List ℕ

/-- What a line of the derivation says. -/
inductive CycleFact
  /-- a line of `StepsFewest.lean` -/
  | fewest (a : FewestFact)
  /-- all `z` -/
  | cycles
  /-- `∀ T, |T| ≤ most: { s = ∂T } ↦ { ¬E ∨ ∃ z, A(z) }` -/
  | either
  /-- `ℙ[ A(z) ∧ |T| = k ] ≤ m(h, k)·pᵏ·(1 − p)ⁿ⁻ᵏ` for `|z| = 2·h`, for every decoder -/
  | tie
  /-- `ℙ[ E ∧ |T| = k ] ≤ high[k]·pᵏ·(1 − p)ⁿ⁻ᵏ` -/
  | upper
  /-- `ℙ[ E ∧ |T| ≤ most ] ≤ Σ high[k]·pᵏ·(1 − p)ⁿ⁻ᵏ = q` -/
  | few (q : Rate)
  /-- `ℙ[ |T| > most ] ≤ (n choose most + 1)·p^(most + 1) = q` -/
  | many (q : Rate)
  /-- some `z` of the smallest size with no error in common -/
  | apart
  /-- `ℙ[ E ∧ |T| = k ] ≥ low[k]·pᵏ·(1 − p)ⁿ⁻ᵏ`, for every decoder -/
  | lower

/-- `n choose k`, as the kernel multiplies it -/
def halvedBy (n h k : ℕ) : ℕ := if Nat.ble h k then Nat.mul (Nat.div (quotient (Nat.mul 2 h) h) 2) (quotient (Nat.sub n (Nat.mul 2 h)) (Nat.sub k h)) else 0
def largerBy (n h k : ℕ) : ℕ :=
  (((List.range (Nat.add k 1)).filter fun j => Nat.blt h j).map fun j => Nat.mul (quotient (Nat.mul 2 h) j) (quotient (Nat.sub n (Nat.mul 2 h)) (Nat.sub k j))).sum

theorem quotient_eq (n k : ℕ) : quotient n k = n.choose k := (Nat.choose_eq_descFactorial_div_factorial _ _).symm
theorem halvedBy_eq (n h k : ℕ) : halvedBy n h k = halved n h k := by
  unfold halvedBy halved
  simp only [quotient_eq, Nat.ble_eq]; rfl
theorem largerBy_eq (n h k : ℕ) : largerBy n h k = larger n h k := by
  unfold largerBy larger
  simp only [quotient_eq]; rfl

section
variable (e : Experiment n) (f : Found) (S : SmallSets)

/-- What `StepsFewest.lean` needs: the errors, and for how many of them there is an answer. -/
def SmallSets.unseen : Unseen := { graph := S.graph, most := S.most, half₁ := 0, many₁ := 0, half₂ := 0, many₂ := 0, sets₁ := [], sets₂ := [] }
/-- `pᵏ·(1 − p)ⁿ⁻ᵏ` -/
noncomputable def SmallSets.one (V : Values) (k : ℕ) : ℝ := f.rate V ^ k * (1 - f.rate V) ^ (S.graph.length - k)
/-- `Σ m[k]·pᵏ·(1 − p)ⁿ⁻ᵏ` -/
noncomputable def SmallSets.sum (V : Values) (m : List ℕ) : ℝ := poly S.graph.length (f.rate V) (fun k => m.getD k 0) S.most
/-- The errors flip nothing but what the decoder gets and what the event compares, and the numbers `low` and `high` are those of the rules. -/
def SmallSets.counts : Bool := (outputs S.graph f.bits).all (fun v => Nat.blt v (2 ^ (f.bits + f.asked.parts.length))) && (Nat.blt S.most (2 * S.first) &&
  (List.range (S.most + 1)).all fun k => Nat.beq (S.low.getD k 0) (S.apart.length * halvedBy S.graph.length S.first k) &&
    Nat.beq (S.high.getD k 0) ((List.range S.many.length).map fun i => S.many.getD i 0 * (halvedBy S.graph.length (S.first + i) k + largerBy S.graph.length (S.first + i) k)).sum)

def CycleFact.Holds (V : Values) : CycleFact → Prop
  | fewest a => a.Holds e f S.unseen V
  | cycles => Cycles S.graph S.most S.first S.many S.sets
  | either => ∀ T, Possible (f.sources V) T → T.count ≤ S.most →
      Answer f.bits e.decoder.promising () T fun c => ¬ f.asked.run ⟨T, some c⟩ ∨ ∃ z ∈ S.sets, Noise.Tie S.graph f.bits z ⟨T, some c⟩
  | tie => ∀ z ∈ S.sets, ∀ k, ∀ {X : Type} (C : DecoderProof.IR.Decoder X) (words : X), Derives (f.sources V) f.bits C words
      (fun r => Noise.Tie S.graph f.bits z r ∧ r.errors.count = k) .le (ways S.graph.length (middle S.graph.length z) k * S.one f V k)
  | upper => ∀ k ≤ S.most, Derives (f.sources V) f.bits e.decoder.promising () (fun r => f.asked.run r ∧ r.errors.count = k) .le (S.high.getD k 0 * S.one f V k)
  | few q => Derives (f.sources V) f.bits e.decoder.promising () (fun r => r.errors.count ≤ S.most ∧ f.asked.run r) .le (q.at V)
  | many q => (S.graph.length.choose (S.most + 1) : ℝ) * f.rate V ^ (S.most + 1) = q.at V ∧
      Derives (f.sources V) f.bits e.decoder.promising () (fun r => ¬ r.errors.count ≤ S.most) .le (q.at V)
  | apart => Apart S.graph S.first S.apart
  | lower => ∀ k ≤ S.most, ∀ {X : Type} (C : DecoderProof.IR.Decoder X) (words : X), Derives (f.sources V) f.bits C words
      (fun r => f.asked.run r ∧ r.errors.count = k) .ge (S.low.getD k 0 * S.one f V k)

/-! ## The rules -/
variable {e f S} {V : Values}

theorem SmallSets.counts_iff (h : S.counts f = true) : (∀ v ∈ outputs S.graph f.bits, v < 2 ^ (f.bits + f.asked.parts.length)) ∧ S.most < 2 * S.first ∧ ∀ k ≤ S.most,
    S.low.getD k 0 = S.apart.length * halved S.graph.length S.first k ∧
    S.high.getD k 0 = ((List.range S.many.length).map fun i => S.many.getD i 0 * ways S.graph.length (S.first + i) k).sum := by
  simp only [counts, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq, Nat.beq_eq, halvedBy_eq, largerBy_eq, List.mem_range, Nat.lt_succ_iff] at h
  exact ⟨h.1, h.2.1, h.2.2⟩

/-- **H-search** -/
theorem H_search_cycles (found : Cycles S.graph S.most S.first S.many S.sets) : CycleFact.cycles.Holds e f S V := found
theorem H_search_apart (h : S.unseen.fits f = true) (found : Noise.disjoint (outputs S.graph f.bits) f.bits S.first S.apart = true) : CycleFact.apart.Holds e f S V :=
  Apart.of (Unseen.fits_iff h).2.2.1 found

/-- Both promises of the decoder together -/
theorem SmallSets.smallest (h : S.unseen.fits f = true) (least : (CycleFact.fewest .fewest).Holds e f S V) (answers : (CycleFact.fewest .answers).Holds e f S V) :
    ∀ T, Possible (f.sources V) T → T.count ≤ S.most → Answer f.bits e.decoder.promising () T (Smallest S.graph (T.syndrome f.bits)) := fun T hT few => by
  obtain ⟨-, perm, h1, h2⟩ := Unseen.fits_iff h
  rw [Unseen.fits_sources h] at hT
  obtain ⟨x, -, rfl, -⟩ := hT.number
  have is : (fromBits (outputs S.graph f.bits) x).syndrome f.bits = S.graph.syndrome x.testBit := (number_flips h1 x).1
  have small : S.graph.syndrome x.testBit < 2 ^ f.bits := by rw [← is]; exact Nat.mod_lt _ (Nat.two_pow_pos _)
  refine Answer.smallest (K := S.most) (fewest_perm h2 h1 perm least) (answered_perm h2 h1 perm answers) small ?_ is
  rwa [fromBits_count, manyBits_eq, outputs, List.length_map, ← count_size] at few

/-- **H-fewest**: the specification of the decoder for the errors `T` -/
theorem H_fewest_cycles (h : S.unseen.fits f = true) (each : f.asked.each = true) (_ : (CycleFact.fewest (.fact .flow)).Holds e f S V)
    (least : (CycleFact.fewest .fewest).Holds e f S V) (answers : (CycleFact.fewest .answers).Holds e f S V) (cycles : CycleFact.cycles.Holds e f S V) :
    CycleFact.either.Holds e f S V := fun T hT few => by
  have hT' := hT
  rw [Unseen.fits_sources h] at hT'
  exact (SmallSets.smallest h least answers T hT few).weaken fun c is => (Smallest.cycle (Unseen.fits_iff h).2.2.1 cycles hT' few is).imp_left (Asked.each_same each)

/-- **H-ties** for `k` errors -/
theorem H_ties_cycles (h : S.unseen.fits f = true) (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1) (cycles : CycleFact.cycles.Holds e f S V) : CycleFact.tie.Holds e f S V :=
  fun z hz k X C words => by
    obtain ⟨a, b, c, d⟩ := cycles.each z hz
    rw [Unseen.fits_sources h]
    exact .tie_at (Unseen.fits_iff h).2.2.1 a b c d h0 h1

/-- **H-promise** and **H-union** over all `z` -/
theorem H_union_cycles (counts : S.counts f = true) (cycles : CycleFact.cycles.Holds e f S V) (either : CycleFact.either.Holds e f S V) (tie : CycleFact.tie.Holds e f S V) :
    CycleFact.upper.Holds e f S V := fun k hk => by
  have outside : Derives (f.sources V) f.bits e.decoder.promising () (fun r => r.errors.count = k ∧ ¬ (¬ f.asked.run r ∨ ∃ z ∈ S.sets, Noise.Tie S.graph f.bits z r)) .le 0 :=
    .sure (A := fun T => T.count = k) (B := fun r => ¬ f.asked.run r ∨ ∃ z ∈ S.sets, Noise.Tie S.graph f.bits z r) fun T hT size => either T hT (size.trans_le hk)
  have all := Derives.any (l := S.sets) (E := fun z r => Noise.Tie S.graph f.bits z r ∧ r.errors.count = k) fun z hz => tie z hz k e.decoder.promising ()
  refine .upper (by simp) (fun r ⟨b, size⟩ => ?_) (.union all outside) ?_
  · rw [add_zero, ((SmallSets.counts_iff counts).2.2 k hk).2, ← cycles.sizes fun h => ways S.graph.length h k, Nat.cast_list_sum, List.map_map, ← List.sum_map_mul_right]; exact le_rfl
  · by_cases t : ∃ z ∈ S.sets, Noise.Tie S.graph f.bits z r
    · obtain ⟨z, hz, t⟩ := t; exact .inl ⟨z, hz, t, size⟩
    · exact .inr ⟨size, fun h => h.elim (· b) t⟩

/-- **H-union** over the number of errors -/
theorem H_cycles_few {q : Rate} (upper : CycleFact.upper.Holds e f S V) (value : S.sum f V S.high = q.at V) : (CycleFact.few q).Holds e f S V :=
  .upper (by simp) (fun r ⟨a, b⟩ => ⟨r.errors.count, List.mem_range.2 (Nat.lt_succ_of_le a), b, rfl⟩)
    (Derives.any (l := List.range (S.most + 1)) (E := fun k r => f.asked.run r ∧ r.errors.count = k) (f := fun k => (S.high.getD k 0 : ℝ) * S.one f V k) fun k hk =>
      upper k (Nat.lt_succ_iff.1 (List.mem_range.1 hk))) (le_of_eq value)

/-- **H-sum** as an upper end -/
theorem H_cycles_many {q : Rate} (h : S.unseen.fits f = true) (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1) (value : (S.graph.length.choose (S.most + 1) : ℝ) * f.rate V ^ (S.most + 1) = q.at V) :
    (CycleFact.many q).Holds e f S V := by
  refine ⟨value, ?_⟩
  have len : (outputs S.graph f.bits).length = S.graph.length := List.length_map _
  rw [← value, Unseen.fits_sources h]
  show Derives (same (f.rate V) (single (outputs S.graph f.bits))) f.bits _ _ _ _ _
  rw [← len]
  exact .upper (by simp) (fun r no => Nat.lt_of_not_le no) (.many_errors h0 h1 _ (S.most + 1)) le_rfl

/-- **H-union**: few errors or more -/
theorem H_cycles_union {q r t : Rate} (few : (CycleFact.few q).Holds e f S V) (many : (CycleFact.many r).Holds e f S V) (value : q.at V + r.at V = t.at V) :
    (CycleFact.fewest (.fact (.bound false .le t))).Holds e f S V :=
  .upper (by simp) (fun r b => (Classical.em (r.errors.count ≤ S.most)).imp (⟨·, b⟩) id) (.union few many.2) (le_of_eq value)

/-- **H-twins**, for every decoder -/
theorem H_twins_cycles (h : S.unseen.fits f = true) (each : f.asked.each = true) (counts : S.counts f = true) (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1)
    (_ : (CycleFact.fewest (.fact .flow)).Holds e f S V) (apart : CycleFact.apart.Holds e f S V) : CycleFact.lower.Holds e f S V := fun k hk X C words => by
  obtain ⟨low, room, numbers⟩ := SmallSets.counts_iff counts
  rw [(numbers k hk).1, Unseen.fits_sources h]
  by_cases enough : S.first ≤ k
  · exact .cycles_least (Unseen.fits_iff h).2.2.1 apart.each apart.once apart.none enough (by omega) h0 h1 (B := f.asked.run) fun T U hT hU ne c => Asked.each_other each (by
      show T.logical f.bits % _ ≠ U.logical f.bits % _
      rw [Nat.mod_eq_of_lt (hT.logical_lt low), Nat.mod_eq_of_lt (hU.logical_lt low)]
      exact ne) c
  · rw [halved, if_neg enough, Nat.mul_zero, Nat.cast_zero, zero_mul]
    exact .lower (A := fun _ => False) (s := .eq) (by simp) (by simp) (.sum fun _ => False) (by simp [ℙ])

/-- **H-union** over the number of errors, for every decoder: `T` has one number of errors. -/
theorem H_cycles_least {q : Rate} (lower : CycleFact.lower.Holds e f S V) (value : S.sum f V S.low = q.at V) : (CycleFact.fewest (.fact (.bound true .ge q))).Holds e f S V :=
  fun C words => .lower (by simp) (fun _ ⟨_, _, b, _⟩ => b)
    (Derives.any_least (l := List.range (S.most + 1)) (E := fun k r => f.asked.run r ∧ r.errors.count = k) (f := fun k => (S.low.getD k 0 : ℝ) * S.one f V k) List.nodup_range
      (fun _ _ _ _ _ x y => x.2.symm.trans y.2) fun k hk => lower k (Nat.lt_succ_iff.1 (List.mem_range.1 hk)) C words) (le_of_eq value.symm)
end

/-- **H-share**: from the lines to the theorem about exactly `k` errors, for every decoder that takes a smallest set. -/
theorem Experiment.holds_cycles (e : Experiment n) (f : Found) (S : SmallSets) (g : Given) (checked : f.checked e = true) (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit))
    (sound : e.decoder.sound = true) (sized : e.decoder.sized = true) (named : ∀ V, (e.noise.values V).number f.parameter = V.number f.parameter)
    (simple : e.range = [[.num 0 0, .name f.parameter, .div (.num f.most.1 0) (.num f.most.2 0)]]) (most : (Nat.blt 0 f.most.1 && Nat.blt f.most.1 f.most.2) = true)
    (parameter : f.parameter ∈ e.numbers) (parts : f.parts = 1) (fitting : S.unseen.fits f = true)
    (kinds : e.noise.oneKind f.parameter (Placed.sites (Noise.placed e.resting (clean (unroll e.circuit)))) f.places.length = true) (counts : S.counts f = true)
    (small : (Nat.ble g.errors f.places.length && Nat.blt 0 g.sets) = true) (each : f.asked.each = true)
    (exactly : (Nat.ble g.errors S.most && (Nat.beq (S.low.getD g.errors 0) g.low && (Nat.beq (S.high.getD g.errors 0) g.high && Nat.beq (quotient S.graph.length g.errors) g.sets))) = true)
    (least : ∀ V, e.InRange V → (CycleFact.fewest .fewest).Holds e f S V)
    (answers : ∀ V, e.InRange V → (CycleFact.fewest .answers).Holds e f S V)
    (cycles : ∀ V, e.InRange V → CycleFact.cycles.Holds e f S V)
    (apart : ∀ V, e.InRange V → CycleFact.apart.Holds e f S V)
    (right : e.Right := by exact Experiment.right_none rfl) (own : e.whose = .own := by rfl) (plain : f.shares = [] := by rfl) : e.HoldsGiven g := by
  simp only [Bool.and_eq_true, Nat.beq_eq, Nat.ble_eq] at exactly
  obtain ⟨hk, ha, hb, hm⟩ := exactly
  let V₀ : Values := ⟨fun _ => f.most.1 / f.most.2, fun _ _ => 0, fun _ => ∅, fun _ _ => 0, fun _ => 0⟩
  have inside : e.InRange V₀ := (Experiment.inRange_iff simple V₀).2 ⟨by positivity, le_rfl⟩
  have cycles : Cycles S.graph S.most S.first S.many S.sets := cycles V₀ inside
  have apart : Apart S.graph S.first S.apart := apart V₀ inside
  have dets := (Unseen.fits_iff fitting).2.2.1
  refine Experiment.holds_given_of e f S.unseen g checked fits sound sized named simple most parameter parts fitting kinds small
    (fun V inside T hT size => SmallSets.smallest fitting (least V inside) (answers V inside) T hT (size.trans_le hk)) (fun V r0 r1 decoder is => ?_) right own plain
  have len : (Noise.outputs S.graph f.bits).length = S.graph.length := List.length_map _
  have fair : Fair (f.sources V) := by rw [Unseen.fits_sources fitting]; exact same_fair single_size r0.le (by push_cast; linarith)
  have answer : ∀ T, Possible (Noise.same (f.rate V) (single (Noise.outputs S.graph f.bits))) T → T.count = g.errors →
      Answer f.bits (told decoder) () T (Smallest S.graph (T.syndrome f.bits)) := fun T hT size => by
    obtain ⟨y, -, rfl, -⟩ := hT.number
    rw [fromBits_count, manyBits_eq, Noise.outputs, List.length_map, ← count_size] at size
    obtain ⟨o, a, b⟩ := is y size
    have same : (fromBits (Noise.outputs S.graph f.bits) y).syndrome f.bits = S.graph.syndrome y.testBit := (number_flips dets y).1
    have a : decoder (S.graph.syndrome y.testBit) = some o := a
    rw [← same] at a
    have b : Smallest S.graph ((fromBits (Noise.outputs S.graph f.bits) y).syndrome f.bits) o := by rw [same]; exact b
    exact Answer.of (told_computes decoder) a b
  have count : S.graph.length.choose g.errors = g.sets := (Nat.choose_eq_descFactorial_div_factorial _ _).trans hm
  refine ⟨S.one f V g.errors, ?_, ?_, ?_⟩
  · rw [Unseen.fits_sources fitting]
    show ℙ (Noise.same (f.rate V) (single (Noise.outputs S.graph f.bits))) _ = _
    rw [prob_at single_size, single_length, len, count, Nat.cast_one, one_mul, mul_assoc]; rfl
  · have rule := H_twins_cycles (e := e) (V := V) fitting each counts r0.le r1.le (H_flow_fewest (S := S.unseen) (V := V) checked) apart g.errors hk (told decoder) ()
    rw [ha] at rule
    exact rule.sound (told_computes decoder) fair
  · have rule := Derives.cycles_most (words := ()) answer dets cycles hk r0.le r1.le (B := f.asked.run) fun T c h => Asked.each_same each h
    rw [← ((SmallSets.counts_iff counts).2.2 g.errors hk).2, hb] at rule
    have rule : Derives (f.sources V) f.bits (told decoder) () (fun r => f.asked.run r ∧ r.errors.count = g.errors) .le (g.high * S.one f V g.errors) := by
      rw [Unseen.fits_sources fitting]; exact rule
    exact rule.sound (told_computes decoder) fair

/-! ## The text of the lines -/

namespace CycleFact
variable (e : Experiment n) (f : Found) (S : SmallSets)
/-- `pᵏ·(1 − p)⁷²⁻ᵏ` -/
def one : String := s!"{f.parameter}ᵏ·(1 − {f.parameter}){raised S.graph.length}⁻ᵏ"
/-- `120 for k = 3, 20700 for k = 4` -/
def numbers (m : List ℕ) : String := comma (m.zipIdx.filterMap fun x => if x.1 = 0 then none else some s!"{x.1} for k = {x.2}")
/-- The sizes of the sets, each with the number of sets -/
def sizes : List (ℕ × ℕ) := (S.many.zipIdx.filter fun x => x.1 ≠ 0).map fun x => (S.first + x.2, x.1)
/-- `12·m(3, k) + 360·m(4, k)` -/
def parts : String := " + ".intercalate ((sizes S).map fun x => s!"{x.2}·m({x.1}, k)")
def text : CycleFact → String
  | fewest a => a.text e f S.unseen
  | cycles => s!"each S with ∂S = 0, L(S) ≠ 0 and |S| ≤ {2 * S.most} is one of these z together with errors that flip nothing: {comma ((sizes S).map fun x => s!"{x.2} with |z| = {2 * x.1}")}"
  | either => s!"∀ T, |T| ≤ {S.most}: \{ s = ∂T } {e.decoded} \{ ¬E ∨ ∃ z, A(z) }"
  | tie => s!"{Fact.everyOne e}, for each z with |z| = 2h, for each k: ℙ[ A(z) ∧ |T| = k ] ≤ m(h, k)·{one f S}"
  | upper => s!"for each k ≤ {S.most}: ℙ[ E ∧ |T| = k ] ≤ ({parts S})·{one f S}, with {numbers S.high}"
  | few q => s!"ℙ[ E ∧ |T| ≤ {S.most} ] ≤ {q.text}"
  | many q => s!"ℙ[ |T| > {S.most} ] ≤ C({S.graph.length}, {S.most + 1})·{FewestFact.power f (S.most + 1)} = {q.text}"
  | apart => s!"{S.apart.length} of the z with |z| = {2 * S.first} have no error in common, so T with |T| < {2 * S.first} has half of at most one of them"
  | lower => let h := S.first
      s!"{Fact.everyOne e}, for each k ≤ {S.most}: ℙ[ E ∧ |T| = k ] ≥ {S.apart.length}·C({2 * h}, {h})/2·C({S.graph.length - 2 * h}, k − {h})·{one f S}, with {numbers S.low}"
end CycleFact

/-- The lines above the derivation, what no answer means, and what `z`, `A(z)` and `m(h, k)` are. -/
def SmallSets.text (e : Experiment n) (f : Found) (S : SmallSets) : List String := f.text e ++
  [if (List.range (2 ^ f.asked.parts.length)).all fun a => f.asked.at a none then "c = ⊥ if the decoder has no answer, and then E happens" else "?",
    s!"z ranges over a list of sets of errors with ∂z = 0, L(z) ≠ 0 and |z| ≤ {2 * S.most}",
    if S.unseen.fits f then "A(z) ≔ |T ∩ z| ≥ |z|/2 ∧ c = L(T ⊕ z)" else "?",
    s!"m(h, k) ≔ C(2h, h)/2·C({S.graph.length} − 2h, k − h) + the sum of C(2h, j)·C({S.graph.length} − 2h, k − j) over all j > h"]
end LogicalQ
