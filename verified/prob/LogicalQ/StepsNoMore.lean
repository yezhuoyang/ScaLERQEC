import LogicalQ.StepsHalves
import DecoderProof.OneTurnSweep
/-!
# The derivation for a decoder whose answer needs no more errors than the ones that happened

`OneTurnSweep` does not promise a smallest set for every syndrome.  It promises: the answer is `L(C)` for errors `C` with the same syndrome, and `|C| ≤ |T|` if at most one error of `T` is outside
of the basis `B` of its elimination.  For few errors `T` this is so: the errors of `T` come first, because more of their checks fire.  That is enough, for each decoder with this promise.

| rule | says |
|---|---|
| H-decoder | what the decoder promises for each syndrome, and that there is an answer for at most `k` errors |
| H-order | at most one of at most `k` errors is outside of `B`: a fact about the graph (`OneOutside.lean`) |
| H-consequence | so after at most `k` errors `T` the answer is `L(C)` with `|C| ≤ |T|` |
| H-smallest | such a `C` is a smallest set.  A smaller one `M` gives `C ⊕ M` with fewer than `2·k` errors, and all small sets `z` are known: it is none of them, so `L(M) = L(C)` |
| H-few | after fewer than `k` errors the event does not happen: at least half of some `z` has to be there |
| H-groups | after exactly `k` errors it does not happen for one of each family `F`, and for no errors outside of the families |
| H-union | `k` errors, or more |

The lines about the sets `z`, about their halves, about many errors and for every decoder are those of `StepsFewest.lean`.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise Noise.BySyndrome
open DecoderProof (Graph)
open DecoderProof.IR.Named (Board)
variable {n : ℕ}

/-- **With all small sets, no more than `T` is smallest.** -/
theorem Noise.smallest_of {G : Graph} {k h₂ a b : ℕ} {Z₁ Z₂ : List ℕ} {x y : ℕ → Bool} (S : Small G (2 * k) k h₂ a b Z₁ Z₂) (less : k < h₂) (same : G.syndrome y = G.syndrome x)
    (le : G.count y ≤ G.count x) (few : G.count x ≤ k) : Smallest G (G.syndrome x) (G.observables y) := by
  obtain ⟨-, m, sm, -, least⟩ := smallest_there (rfl : G.syndrome x = G.syndrome x)
  by_cases eq : G.observables m = G.observables y
  · exact ⟨m, sm, eq, least⟩
  have closed : G.syndrome (fun i => m i ^^ y i) = 0 := by rw [Graph.syndrome_xor, sm, same, Nat.xor_self]
  have ne : G.observables (fun i => m i ^^ y i) ≠ 0 := fun h => eq (by
    rw [Graph.observables_xor] at h
    rw [← Nat.xor_zero (G.observables m), ← Nat.xor_self (G.observables y), ← Nat.xor_assoc, h, Nat.zero_xor])
  have my := least y same
  obtain ⟨s, -⟩ := size_xor (n := G.length) (x := m) (z := y)
  rw [← count_size (x := m), ← count_size (x := y)] at s
  obtain ⟨z, hz, same'⟩ := S.all _ closed ne (by omega)
  have size : 2 * k ≤ many G.length fun i => m i ^^ y i := by
    rw [← size_congr same']
    rcases List.mem_append.1 hz with h | h
    · exact (S.first z h).2.2.ge
    · rw [(S.second z h).2.2]; omega
  exact ⟨y, same, rfl, fun w hw => (show G.count y ≤ G.count m by omega).trans (least w hw)⟩

/-- There are no other sets. -/
theorem Noise.Small.only {G : Graph} {k h₁ h₂ a : ℕ} {Z₁ Z₂ : List ℕ} (S : Small G k h₁ h₂ a 0 Z₁ Z₂) : Small G k h₁ h₂ a 0 Z₁ [] := by
  obtain rfl := List.eq_nil_of_length_eq_zero S.two; exact S

/-- What a line of the derivation says.  `B` is the graph as the program sees it. -/
inductive NoMoreFact
  /-- a line of `StepsFewest.lean` -/
  | of (a : FewestFact)
  /-- `{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s ∧ |T ∖ B| ≤ 1 → |C| ≤ |T| }` -/
  | sweeps (B : Board)
  /-- `∀ T, |T| ≤ k: |T ∖ B| ≤ 1` -/
  | first (B : Board)
  /-- `∀ T, |T| ≤ k: { s = ∂T } ↦ { ∃ C, ∂C = ∂T ∧ c = L(C) ∧ |C| ≤ |T| }` -/
  | noMore
  /-- all `z` with `∂z = 0`, `L(z) ≠ 0` and `|z| ≤ 2k`: they have `2k` errors -/
  | sets
  /-- `∀ T, |T| ≤ k: { s = ∂T } ↦ { c = L(C) for a smallest C with ∂C = ∂T }` -/
  | smallest
  /-- `∀ T, |T| < k: { s = ∂T } ↦ { ¬E }` -/
  | few
  /-- `ℙ[ E ∧ |T| = k ] ≤ Σ (|F| − 1)·p^k·(1 − p)^(n − k) = q` -/
  | just (q : Rate)

section
variable (e : Experiment n) (f : Found) (S : Unseen)

def NoMoreFact.Holds (V : Values) : NoMoreFact → Prop
  | of a => a.Holds e f S V
  | sweeps B => B.graph = f.graph ∧ B.detectors = f.bits ∧ e.decoder.promising.Sweeps B
  | first B => B.graph = f.graph ∧ ∀ T, B.graph.count T ≤ S.most → ∀ o, B.Basis (B.graph.syndrome T) o → B.Once T o
  | noMore => e.decoder.promising.NoMore f.graph fun x => f.graph.count x ≤ S.most
  | sets => FewestFact.unseen.Holds e f S V ∧ S.most = S.half₁ ∧ S.half₁ < S.half₂ ∧ S.many₂ = 0
  | smallest => ∀ T, Possible (f.sources V) T → T.count ≤ S.most → Answer f.bits e.decoder.promising () T (Smallest S.graph (T.syndrome f.bits))
  | few => ∀ T, Possible (f.sources V) T → T.count < S.half₁ → Answer f.bits e.decoder.promising () T fun c => ¬ f.asked.run ⟨T, some c⟩
  | just q => Derives (f.sources V) f.bits e.decoder.promising () (fun r => f.asked.run r ∧ r.errors.count = S.half₁) .le (q.at V)

/-! ## The rules -/
variable {e f S} {V : Values} {B : Board}

/-- **H-decoder**, for every syndrome -/
theorem H_decoder_sweeps (graph : B.graph = f.graph) (bits : B.detectors = f.bits) (promised : e.decoder.promising.Sweeps B) : (NoMoreFact.sweeps B).Holds e f S V := ⟨graph, bits, promised⟩

/-- **H-order**: the errors come first, because more of their checks fire -/
theorem H_order [B.Good] (graph : B.graph = f.graph) (sparse : B.Sparse) (thin : B.Thin) (most : S.most ≤ 3) : (NoMoreFact.first B).Holds e f S V :=
  ⟨graph, fun _ few _ basis _ la _ lb ta tb oa ob => DecoderProof.IR.Named.Outside.one_outside sparse (few.trans most) (fun _ => thin) basis la lb ta tb oa ob⟩

/-- **H-consequence** -/
theorem H_no_more [B.Good] (sweeps : (NoMoreFact.sweeps B).Holds e f S V) (first : (NoMoreFact.first B).Holds e f S V) (answers : FewestFact.answers.Holds e f S V) :
    NoMoreFact.noMore.Holds e f S V := by
  obtain ⟨graph, -, sweeps⟩ := sweeps
  show e.decoder.promising.NoMore f.graph _
  rw [← graph]
  exact sweeps.noMore (fun T few => first.2 T few) (graph ▸ answers)

/-- **H-search**: all small sets have `2·k` errors -/
theorem H_search_first (counted : Small S.graph (2 * S.most) S.half₁ S.half₂ S.many₁ S.many₂ S.sets₁ S.sets₂) (sizes : (Nat.beq S.most S.half₁ && Nat.blt S.half₁ S.half₂ && Nat.beq S.many₂ 0) = true) : NoMoreFact.sets.Holds e f S V := by
  simp only [Bool.and_eq_true, Nat.beq_eq, Nat.blt_eq] at sizes
  exact ⟨counted, sizes.1.1, sizes.1.2, sizes.2⟩

/-- **H-smallest** -/
theorem H_smallest (h : S.fits f = true) (more : NoMoreFact.noMore.Holds e f S V) (sets : NoMoreFact.sets.Holds e f S V) : NoMoreFact.smallest.Holds e f S V := by
  intro T hT few
  obtain ⟨unseen, most, less, -⟩ := sets
  obtain ⟨-, perm, d1, d2⟩ := Unseen.fits_iff h
  rw [Unseen.fits_sources h] at hT
  obtain ⟨x, -, rfl, -⟩ := hT.number
  have syndrome : (fromBits (outputs S.graph f.bits) x).syndrome f.bits = S.graph.syndrome x.testBit := (number_flips d1 x).1
  rw [fromBits_count, manyBits_eq, outputs, List.length_map, ← count_size] at few
  obtain ⟨w, w1, -, w3⟩ := graph_perm d1 d2 perm.symm x.testBit
  obtain ⟨o, a, y, y1, y2, y3⟩ := more w (w3.trans_le few) ()
  obtain ⟨z, z1, z2, z3⟩ := graph_perm d2 d1 perm y
  have unseen : Small S.graph (2 * S.most) S.half₁ S.half₂ S.many₁ S.many₂ S.sets₁ S.sets₂ := unseen
  rw [most] at unseen
  have least := smallest_of unseen less (z1.trans (y1.trans w1)) (by omega : S.graph.count z ≤ S.graph.count x.testBit) (few.trans_eq most)
  obtain ⟨t, ends, is⟩ := a
  refine DecoderProof.IR.ends_iff.1 fun s h => ⟨t, by rw [h, syndrome, ← w1]; exact ends, ?_⟩
  rw [syndrome, is, ← y2, ← z2]; exact least

/-- **H-few**: at least half of some `z` has to be there -/
theorem H_few (h : S.fits f = true) (each : f.asked.each = true) (_ : FewestFact.Holds e f S V (.fact .flow)) (smallest : NoMoreFact.smallest.Holds e f S V) (sets : NoMoreFact.sets.Holds e f S V) :
    NoMoreFact.few.Holds e f S V := by
  intro T hT few
  obtain ⟨unseen, most, less, -⟩ := sets
  refine (smallest T hT (by omega)).weaken fun c small => ?_
  rw [Unseen.fits_sources h] at hT
  rcases Smallest.tie (Unseen.fits_iff h).2.2.1 unseen hT (by omega) small with same | ⟨z, hz, half, -⟩
  · exact Asked.each_same each same
  have most' : T.hits z.testBit ≤ T.count := List.countP_le_length
  have half : middle S.graph.length z ≤ T.hits z.testBit := half
  rw [middle] at half
  rcases List.mem_append.1 hz with h | h
  · rw [(unseen.first z h).2.2] at half; omega
  · rw [(unseen.second z h).2.2] at half; omega

/-- **H-groups** -/
theorem H_groups_just {q : Rate} (h : S.fits f = true) (each : f.asked.each = true) (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1) (_ : FewestFact.Holds e f S V (.fact .flow))
    (smallest : NoMoreFact.smallest.Holds e f S V) (sets : NoMoreFact.sets.Holds e f S V) (alike : FewestFact.alike.Holds e f S V)
    (value : (S.lost : ℝ) * (f.rate V ^ S.half₁ * (1 - f.rate V) ^ (S.graph.length - S.half₁)) = q.at V) : (NoMoreFact.just q).Holds e f S V := by
  obtain ⟨unseen, most, less, -⟩ := sets
  obtain ⟨given, halves, table, -⟩ := alike
  have unseen : Small S.graph (2 * S.most) S.half₁ S.half₂ S.many₁ S.many₂ (S.given.map bitsOf) S.sets₂ := given ▸ unseen
  show Derives (f.sources V) f.bits e.decoder.promising () _ .le (q.at V)
  have answer := smallest
  unfold NoMoreFact.Holds at answer
  rw [Unseen.fits_sources h] at answer ⊢
  rw [← value]
  exact Derives.halves_most (fun T hT size => answer T hT (by omega)) (Unseen.fits_iff h).2.2.1 unseen table halves less most.ge h0 h1 fun T c h => Asked.each_same each h

/-- **H-union**: `k` errors, or more -/
theorem H_union_just {q r t : Rate} (few : NoMoreFact.few.Holds e f S V) (sets : NoMoreFact.sets.Holds e f S V) (just : (NoMoreFact.just q).Holds e f S V)
    (many : (FewestFact.many r).Holds e f S V) (value : q.at V + r.at V = t.at V) : (Fact.bound false .le t).Holds e f V := by
  obtain ⟨-, most, -, -⟩ := sets
  have none : Derives (f.sources V) f.bits e.decoder.promising () (fun r => r.errors.count < S.half₁ ∧ ¬ ¬ f.asked.run r) .le 0 :=
    .sure (A := fun T => T.count < S.half₁) (B := fun r => ¬ f.asked.run r) few
  refine .upper (by simp) (fun r h => ?_) (.union just (.union none many.2)) (by rw [zero_add]; exact value.le)
  rcases lt_trichotomy r.errors.count S.half₁ with l | l | l
  · exact .inr (.inl ⟨l, not_not.2 h⟩)
  · exact .inl ⟨h, l⟩
  · exact .inr (.inr (most ▸ l))
end

/-- **H-share for the first `k`**: `ℙ[ E | |T| = k ]` is the same number for every decoder that takes a smallest set, and this one does so for `k` errors. -/
theorem Experiment.holds_no_more (e : Experiment n) (f : Found) (S : Unseen) (g : Given) (checked : f.checked e = true) (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit))
    (sound : e.decoder.sound = true) (sized : e.decoder.sized = true) (named : ∀ V, (e.noise.values V).number f.parameter = V.number f.parameter)
    (simple : e.range = [[.num 0 0, .name f.parameter, .div (.num f.most.1 0) (.num f.most.2 0)]]) (most : (Nat.blt 0 f.most.1 && Nat.blt f.most.1 f.most.2) = true)
    (parameter : f.parameter ∈ e.numbers) (parts : f.parts = 1) (fitting : S.fits f = true)
    (kinds : e.noise.oneKind f.parameter (Placed.sites (Noise.placed e.resting (clean (unroll e.circuit)))) f.places.length = true)
    (small : (Nat.ble g.errors f.places.length && Nat.blt 0 g.sets) = true)
    (exactly : (f.asked.each && (Nat.beq g.errors S.half₁ && (Nat.beq g.low S.lost && (Nat.beq g.high S.lost && Nat.beq (quotient S.graph.length S.half₁) g.sets)))) = true)
    (smallest : ∀ V, e.InRange V → NoMoreFact.smallest.Holds e f S V) (sets : ∀ V, e.InRange V → NoMoreFact.sets.Holds e f S V) (alike : ∀ V, e.InRange V → FewestFact.alike.Holds e f S V)
    (right : e.Right := by exact Experiment.right_none rfl) (own : e.whose = .own := by rfl) (plain : f.shares = [] := by rfl) : e.HoldsGiven g := by
  simp only [Bool.and_eq_true, Nat.beq_eq] at exactly
  obtain ⟨each, hk, ha, hb, hm⟩ := exactly
  obtain ⟨-, -, d1, -⟩ := Unseen.fits_iff fitting
  let V₀ : Values := ⟨fun _ => f.most.1 / f.most.2, fun _ _ => 0, fun _ => ∅, fun _ _ => 0, fun _ => 0⟩
  have inside : e.InRange V₀ := (Experiment.inRange_iff simple V₀).2 ⟨by positivity, le_rfl⟩
  obtain ⟨unseen, same', less, -⟩ := sets V₀ inside
  obtain ⟨given, halves, table, low⟩ := alike V₀ inside
  have unseen : Small S.graph (2 * S.most) S.half₁ S.half₂ S.many₁ S.many₂ (S.given.map bitsOf) S.sets₂ := given ▸ unseen
  refine Experiment.holds_given_of e f S g checked fits sound sized named simple most parameter parts fitting kinds small (fun V h T hT size => smallest V h T hT (by omega))
    (fun V r0 r1 decoder is => ?_) right own plain
  have len : (Noise.outputs S.graph f.bits).length = S.graph.length := List.length_map _
  have fair : Fair (f.sources V) := by rw [Unseen.fits_sources fitting]; exact same_fair single_size r0.le (by push_cast; linarith)
  have answer : ∀ T, Possible (Noise.same (f.rate V) (single (Noise.outputs S.graph f.bits))) T → T.count = S.half₁ → Answer f.bits (told decoder) () T (Smallest S.graph (T.syndrome f.bits)) := fun T hT size => by
    obtain ⟨y, -, rfl, -⟩ := hT.number
    rw [fromBits_count, manyBits_eq, Noise.outputs, List.length_map, ← count_size] at size
    obtain ⟨o, a, b⟩ := is y (size.trans hk.symm)
    rw [← (number_flips d1 y).1] at a b
    exact Answer.of (told_computes decoder) a b
  have count : S.graph.length.choose S.half₁ = g.sets := (Nat.choose_eq_descFactorial_div_factorial _ _).trans hm
  refine ⟨f.rate V ^ S.half₁ * (1 - f.rate V) ^ (S.graph.length - S.half₁), ?_, ?_, ?_⟩
  · rw [Unseen.fits_sources fitting, prob_at single_size, single_length, len, hk, count, Nat.cast_one, one_mul, mul_assoc]
  · have rule := Derives.halves_least (C := told decoder) (words := ()) table r0.le r1.le (B := f.asked.run) fun T U hT hU ne c => Asked.each_other each (by
      show T.logical f.bits % _ ≠ U.logical f.bits % _
      rw [Nat.mod_eq_of_lt (hT.logical_lt low), Nat.mod_eq_of_lt (hU.logical_lt low)]
      exact ne) c
    rw [ha, hk]
    rw [← Unseen.fits_sources fitting] at rule
    exact rule.sound (told_computes decoder) fair
  · have rule := Derives.halves_most (words := ()) answer d1 unseen table halves less same'.ge r0.le r1.le (B := f.asked.run) fun T c h => Asked.each_same each h
    rw [hb, hk]
    rw [← Unseen.fits_sources fitting] at rule
    exact rule.sound (told_computes decoder) fair

/-! ## The text of the lines -/

namespace NoMoreFact
variable (e : Experiment n) (f : Found) (S : Unseen)
def text : NoMoreFact → String
  | of a => a.text e f S
  | sweeps _ => s!"\{ any s } {e.decoded} \{ c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s ∧ |T ∖ B| ≤ 1 → |C| ≤ |T| }"
  | first _ => s!"∀ T, |T| ≤ {S.most}: |T ∖ B| ≤ 1, for the errors of T come first: more of their checks fire"
  | noMore => s!"∀ T, |T| ≤ {S.most}: \{ s = ∂T } {e.decoded} \{ ∃ C, ∂C = ∂T ∧ c = L(C) ∧ |C| ≤ |T| }"
  | sets => s!"each z with ∂z = 0, L(z) ≠ 0 and |z| ≤ {2 * S.most} is one of {S.many₁} sets of {2 * S.half₁} errors"
  | smallest => s!"∀ T, |T| ≤ {S.most}: \{ s = ∂T } {e.decoded} \{ ∃ C, ∂C = ∂T ∧ c = L(C) ∧ ∀ M, ∂M = ∂T → |C| ≤ |M| }"
  | few => s!"∀ T, |T| < {S.half₁}: \{ s = ∂T } {e.decoded} \{ ¬E }"
  | just q => s!"ℙ[ E ∧ |T| = {S.half₁} ] ≤ Σ (|F| − 1)·{FewestFact.one f S} = {q.text}"
end NoMoreFact

/-- The lines above the derivation, with what `B` is -/
def Unseen.textNoMore (e : Experiment n) (f : Found) (S : Unseen) : List String := f.text e ++
  [if (List.range (2 ^ f.asked.parts.length)).all fun a => f.asked.at a none then "c = ⊥ if the decoder has no answer, and then E happens" else "?",
    "B ≔ the basis that the elimination finds for s: errors with more fired checks come first",
    s!"z ranges over all sets of errors with ∂z = 0, L(z) ≠ 0 and |z| ≤ {2 * S.most}",
    s!"F ranges over families of errors T with |T| = {S.half₁}, one ∂T, and another L(T) for each T ∈ F"]
end LogicalQ
