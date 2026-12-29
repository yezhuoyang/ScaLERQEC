import LogicalQ.StepsExact
import LogicalQ.StepsSets
import LogicalQ.SyndromeEnds
/-!
# Both ends if smallest sets flip something else

On a torus, or for an even distance, many syndromes have smallest sets that flip different logical operators.  The specification of the decoder does not say which of them it takes.  But
it gives one answer for each syndrome `s`, so all sets with `∂T = s` get the same one.  For each `s` and `k` the kernel counts the sets with `k` errors that flip what one
of the smallest sets flips.  So for each `k` it is known for how many sets with `k` errors the event happens, at least and at most.  The lines are those of `StepsFewest.lean`, and these.

| rule | says |
|---|---|
| H-conseq | the answer is what a smallest set `C` with `∂C = ∂T` flips |
| H-search | the kernel counts for each syndrome: if all sets with one `∂T` get the same answer, `L(C) ≠ L(T)` for so many sets with `k` errors, at least and at most |
| H-groups | so `ℙ[E]` is at least, and for few errors at most, the sum of their probabilities |
| H-share | and each number is a share of all sets with `k` errors: `ℙ[ E | |T| = k ]`, see `StepsGiven.lean` |
-/
namespace LogicalQ
open Noise Noise.BySyndrome
open DecoderProof (Graph)
variable {n : ℕ}

/-- What the kernel has to know. -/
structure ClassCounts where
  sets : AllSets
  /-- What the errors flip, in the short names, in an order that is quick for the kernel -/
  order : List ℕ
  /-- It counts the sets with at most so many errors. -/
  size : ℕ
  /-- Each number gets so many bits. -/
  wide : ℕ
  /-- Of the sets with `0, 1, …` errors, so many are lost at least, if all sets with the same syndrome get one answer -/
  low : List ℕ
  /-- and at most. -/
  high : List ℕ

/-- What a line of the derivation says. -/
inductive ShareFact
  /-- a line of `StepsFewest.lean` -/
  | fewest (a : FewestFact)
  /-- `∀ T, |T| ≤ size: { s = ∂T } ↦ { ∃ C, ∂C = ∂T ∧ c = L(C) ∧ ∀ S, ∂S = ∂T → |C| ≤ |S| }` -/
  | smallest
  /-- for each `k ≤ size`, the event holds for at least `low[k]` and at most `high[k]` sets with `k` errors -/
  | counted
  /-- `ℙ[ E ∧ |T| ≤ size ] ≤ Σ high[k]·pᵏ·(1 − p)ⁿ⁻ᵏ = q` -/
  | few (q : Rate)
  /-- `ℙ[ |T| > size ] ≤ (n choose size + 1)·p^(size + 1) = q` -/
  | many (q : Rate)

section
variable (e : Experiment n) (f : Found) (S : ClassCounts)

/-- `Σ m[k]·pᵏ·(1 − p)ⁿ⁻ᵏ` -/
noncomputable def ClassCounts.sum (V : Values) (m : List ℕ) : ℝ := poly S.sets.graph.length (f.rate V) (fun k => m.getD k 0) S.size
/-- The numbers that the kernel has to find: so many sets are lost at least, and so many are not lost at least. -/
def ClassCounts.claims : List (ℕ × ℕ) := (List.range (S.size + 1)).map fun k => (S.low.getD k 0, Nat.sub (quotient S.sets.graph.length k) (S.high.getD k 0))
/-- **The kernel counts for each syndrome.** -/
noncomputable def ClassCounts.counts : Bool := S.sets.names.columns.isPerm S.order && countsBySyndrome S.wide S.sets.names.bits f.asked.parts.length S.size S.order S.claims

def ShareFact.Holds (V : Values) : ShareFact → Prop
  | fewest a => a.Holds e f S.sets.unseen V
  | smallest => ∀ T, Possible (f.sources V) T → T.count ≤ S.size → Answer f.bits e.decoder.promising () T (Smallest S.sets.graph (T.syndrome f.bits))
  | counted => ∀ k ≤ S.size, ∃ μ γ : ℕ → ℕ, S.low.getD k 0 ≤ ∑ s ∈ Finset.range (2 ^ S.sets.names.bits), μ s ∧
      S.sets.graph.length.choose k ≤ S.high.getD k 0 + ∑ s ∈ Finset.range (2 ^ S.sets.names.bits), γ s ∧
      Split S.sets.graph f.bits S.sets.names.columns S.sets.names.bits k false μ ∧ Split S.sets.graph f.bits S.sets.names.columns S.sets.names.bits k true γ
  | few q => Derives (f.sources V) f.bits e.decoder.promising () (fun r => r.errors.count ≤ S.size ∧ f.asked.run r) .le (q.at V)
  | many q => (S.sets.graph.length.choose (S.size + 1) : ℝ) * f.rate V ^ (S.size + 1) = q.at V ∧
      Derives (f.sources V) f.bits e.decoder.promising () (fun r => ¬ r.errors.count ≤ S.size) .le (q.at V)

/-! ## The rules -/
variable {e f S} {V : Values}

/-- **H-conseq**: both promises of the decoder together -/
theorem H_conseq_shares (h : S.sets.unseen.fits f = true) (least : (ShareFact.fewest .fewest).Holds e f S V) (answers : (ShareFact.fewest .answers).Holds e f S V)
    (enough : S.size ≤ S.sets.most) : ShareFact.smallest.Holds e f S V := fun T hT few => by
  obtain ⟨same', perm, h1, h2⟩ := AllSets.fits_iff (V := V) h
  rw [same'] at hT
  obtain ⟨x, -, rfl, -⟩ := hT.number
  have is : (fromBits (outputs S.sets.graph f.bits) x).syndrome f.bits = S.sets.graph.syndrome x.testBit := (number_flips h1 x).1
  have small : S.sets.graph.syndrome x.testBit < 2 ^ f.bits := by rw [← is]; exact Nat.mod_lt _ (Nat.two_pow_pos _)
  refine Answer.smallest (fewest_perm h2 h1 perm least) (answered_perm h2 h1 perm answers) small ?_ is
  rw [fromBits_count, manyBits_eq, outputs, List.length_map, ← count_size] at few
  exact few.trans enough

/-- **H-search**: the kernel's numbers -/
theorem H_counted (h : S.sets.unseen.fits f = true) (low : S.sets.low f = true) (counts : S.counts f = true) : ShareFact.counted.Holds e f S V := fun k hk => by
  obtain ⟨-, -, dets, -⟩ := AllSets.fits_iff (V := V) h
  obtain ⟨-, small, names⟩ := AllSets.low_iff low
  simp only [ClassCounts.counts, Bool.and_eq_true] at counts
  obtain ⟨perm, counts⟩ := counts
  obtain ⟨μ, γ, a, b, split⟩ := split_counts dets names small ((counts_sound counts k hk).perm (List.isPerm_iff.1 perm))
  have at' : S.claims.getD k (0, 0) = (S.low.getD k 0, Nat.sub (quotient S.sets.graph.length k) (S.high.getD k 0)) := by
    rw [ClassCounts.claims, List.getD, List.getElem?_map, List.getElem?_range (by omega)]; rfl
  rw [at'] at a b
  refine ⟨μ, γ, a, ?_, split⟩
  have b : S.sets.graph.length.descFactorial k / k.factorial - S.high.getD k 0 ≤ _ := b
  rw [← Nat.choose_eq_descFactorial_div_factorial] at b
  omega

section
variable (h : S.sets.unseen.fits f = true) (low : S.sets.low f = true)
include h low

/-- What `Derives.split` gives for the event, or for its opposite, and for every program that answers with a smallest set. -/
theorem ClassCounts.split {X : Type} {C : DecoderProof.IR.Decoder X} {words : X} (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1) {B : Noise.Run → Prop} {ks : List ℕ} (once : ks.Nodup)
    (smallest : ∀ T, Possible (f.sources V) T → T.count ∈ ks → Answer f.bits C words T (Smallest S.sets.graph (T.syndrome f.bits))) (same' : Bool)
    (μ : ℕ → ℕ → ℕ) (split : ∀ k ∈ ks, Split S.sets.graph f.bits S.sets.names.columns S.sets.names.bits k same' (μ k))
    (each : ∀ T c, T.count ∈ ks → (f.asked.run ⟨T, some c⟩ ↔ same' = false) → B ⟨T, some c⟩) :
    Derives (f.sources V) f.bits C words B .ge
      ((ks.map fun k => ((∑ s ∈ Finset.range (2 ^ S.sets.names.bits), μ k s : ℕ) : ℝ) * (f.rate V ^ k * (1 - f.rate V) ^ (S.sets.graph.length - k))).sum) := by
  obtain ⟨same, -, dets, -⟩ := AllSets.fits_iff (V := V) h
  obtain ⟨-, small, names⟩ := AllSets.low_iff low
  have rule := Derives.split (C := C) (words := words) (B := B) dets names small h0 h1 once μ split (fun T hT hk c hc is => each T c hk (by
      rw [AllSets.differs low hT dets hc, ← is]
      simp [eq_comm])) fun T hT hk => smallest T (by rw [same]; exact hT) hk
  rw [same]
  have len : (outputs S.sets.graph f.bits).length = S.sets.graph.length := List.length_map _
  rwa [len] at rule

/-- **H-groups**, for a lower end -/
theorem H_shares_least {q : Rate} (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1) (_ : (ShareFact.fewest (.fact .flow)).Holds e f S V) (smallest : ShareFact.smallest.Holds e f S V)
    (counted : ShareFact.counted.Holds e f S V) (value : S.sum f V S.low = q.at V) : (ShareFact.fewest (.fact (.bound false .ge q))).Holds e f S V := by
  choose! μ γ a _ split _ using counted
  have rule := ClassCounts.split (C := e.decoder.promising) (words := ()) h low h0 h1 (B := f.asked.run) (List.nodup_range (n := S.size + 1)) (fun T hT hk => smallest T hT (Nat.lt_succ_iff.1 (List.mem_range.1 hk))) false μ (fun k hk => split k (Nat.lt_succ_iff.1 (List.mem_range.1 hk)))
    fun _ _ _ is => is.2 rfl
  refine .lower (by simp) (fun _ => id) rule ?_
  rw [← value]
  refine List.sum_le_sum fun k hk => mul_le_mul_of_nonneg_right (by exact_mod_cast a k (Nat.lt_succ_iff.1 (List.mem_range.1 hk))) ?_
  exact mul_nonneg (pow_nonneg h0 _) (pow_nonneg (sub_nonneg.2 h1) _)

/-- **H-groups**, for an upper end: all sets with few errors but those for which the event does not happen -/
theorem H_shares_few {q : Rate} (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1) (_ : (ShareFact.fewest (.fact .flow)).Holds e f S V) (smallest : ShareFact.smallest.Holds e f S V)
    (counted : ShareFact.counted.Holds e f S V) (value : S.sum f V S.high = q.at V) : (ShareFact.few q).Holds e f S V := by
  choose! μ γ _ b _ split using counted
  have rule := ClassCounts.split (C := e.decoder.promising) (words := ()) h low h0 h1 (B := fun r => r.errors.count ≤ S.size ∧ ¬ f.asked.run r) (List.nodup_range (n := S.size + 1)) (fun T hT hk => smallest T hT (Nat.lt_succ_iff.1 (List.mem_range.1 hk))) true γ
    (fun k hk => split k (Nat.lt_succ_iff.1 (List.mem_range.1 hk))) fun T _ hk is => ⟨Nat.lt_succ_iff.1 (List.mem_range.1 hk), fun happens => by simpa using is.1 happens⟩
  have len : (outputs S.sets.graph f.bits).length = S.sets.graph.length := List.length_map _
  have most := Derives.at_most (u := f.rate V) (D := f.bits) (C := e.decoder.promising) (words := ()) (outputs S.sets.graph f.bits) S.size
  rw [← (AllSets.fits_iff (V := V) h).1, len] at most
  refine .upper (by simp) (fun _ => id) (.minus most rule) ?_
  rw [← value, sub_le_iff_le_add, ClassCounts.sum, poly, poly, ← List.sum_map_add]
  refine List.sum_le_sum fun k hk => ?_
  rw [← add_mul]
  refine mul_le_mul_of_nonneg_right ?_ (mul_nonneg (pow_nonneg h0 _) (pow_nonneg (sub_nonneg.2 h1) _))
  exact_mod_cast b k (Nat.lt_succ_iff.1 (List.mem_range.1 hk))

omit low in
/-- **H-sum** as an upper end -/
theorem H_shares_many {q : Rate} (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1) (value : (S.sets.graph.length.choose (S.size + 1) : ℝ) * f.rate V ^ (S.size + 1) = q.at V) :
    (ShareFact.many q).Holds e f S V := by
  refine ⟨value, ?_⟩
  have len : (outputs S.sets.graph f.bits).length = S.sets.graph.length := List.length_map _
  rw [← value, (AllSets.fits_iff (V := V) h).1, ← len]
  exact .upper (by simp) (fun r no => Nat.lt_of_not_le no) (.many_errors h0 h1 _ (S.size + 1)) le_rfl

omit h low in
/-- **H-union**: few errors or more -/
theorem H_shares_union {q r t : Rate} (few : (ShareFact.few q).Holds e f S V) (many : (ShareFact.many r).Holds e f S V) (value : q.at V + r.at V = t.at V) :
    (ShareFact.fewest (.fact (.bound false .le t))).Holds e f S V :=
  .upper (by simp) (fun r b => (Classical.em (r.errors.count ≤ S.size)).imp (⟨·, b⟩) id) (.union few many.2) (le_of_eq value)

/-- **H-share for every program** that answers with a smallest set for each set of `k` errors: of all sets with `k` errors, so many are lost at least and at most. -/
theorem ClassCounts.share {X : Type} {C : DecoderProof.IR.Decoder X} {words : X} {k a b m : ℕ} (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1)
    (smallest : ∀ T, Possible (f.sources V) T → T.count = k → Answer f.bits C words T (Smallest S.sets.graph (T.syndrome f.bits))) (counted : ShareFact.counted.Holds e f S V)
    (fits : (Nat.ble k S.size && (Nat.beq (S.low.getD k 0) a && (Nat.beq (S.high.getD k 0) b && Nat.beq (quotient S.sets.graph.length k) m))) = true) :
    ∃ q : ℝ, ℙ (f.sources V) (fun T => T.count = k) = m * q ∧ Derives (f.sources V) f.bits C words (fun r => f.asked.run r ∧ r.errors.count = k) .ge (a * q) ∧
      Derives (f.sources V) f.bits C words (fun r => f.asked.run r ∧ r.errors.count = k) .le (b * q) := by
  simp only [Bool.and_eq_true, Nat.ble_eq, Nat.beq_eq] at fits
  obtain ⟨hk, ha, hb, hm⟩ := fits
  have hm : S.sets.graph.length.choose k = m := (Nat.choose_eq_descFactorial_div_factorial _ _).trans hm
  obtain ⟨μ, γ, c1, c2, split1, split2⟩ := counted k hk
  have len : (outputs S.sets.graph f.bits).length = S.sets.graph.length := List.length_map _
  set q := f.rate V ^ k * (1 - f.rate V) ^ (S.sets.graph.length - k) with hq
  have pos : 0 ≤ q := mul_nonneg (pow_nonneg h0 _) (pow_nonneg (sub_nonneg.2 h1) _)
  have all : ℙ (f.sources V) (fun T => T.count = k) = m * q := by
    rw [(AllSets.fits_iff (V := V) h).1, prob_at single_size k, single_length, len, hm, Nat.cast_one, one_mul, mul_assoc]
  refine ⟨q, all, ?_, ?_⟩
  · have rule := ClassCounts.split (C := C) (words := words) h low h0 h1 (B := fun r => f.asked.run r ∧ r.errors.count = k) (List.nodup_singleton k) (fun T hT hk => smallest T hT (List.mem_singleton.1 hk)) false (fun _ => μ) (fun i hi => List.mem_singleton.1 hi ▸ split1)
      fun _ _ hi is => ⟨is.2 rfl, List.mem_singleton.1 hi⟩
    refine .lower (by simp) (fun _ => id) rule ?_
    rw [List.map_singleton, List.sum_singleton, ← hq, ← ha]
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast c1) pos
  · have rule := ClassCounts.split (C := C) (words := words) h low h0 h1 (B := fun r => r.errors.count = k ∧ ¬ f.asked.run r) (List.nodup_singleton k) (fun T hT hk => smallest T hT (List.mem_singleton.1 hk)) true (fun _ => γ) (fun i hi => List.mem_singleton.1 hi ▸ split2)
      fun _ _ hi is => ⟨List.mem_singleton.1 hi, fun happens => by simpa using is.1 happens⟩
    have most : Derives (f.sources V) f.bits C words (fun r => r.errors.count = k) .le (m * q) := .upper (by simp) (fun _ => id) (.sum fun T => T.count = k) (le_of_eq all)
    refine .upper (by simp) (fun _ b => ⟨b.2, b.1⟩) (.minus most rule) ?_
    rw [List.map_singleton, List.sum_singleton, ← hq, ← hb, sub_le_iff_le_add, ← add_mul, ← hm]
    exact mul_le_mul_of_nonneg_right (by exact_mod_cast c2) pos
end
end

/-! ## The text of the lines -/

namespace ShareFact
variable (e : Experiment n) (f : Found) (S : ClassCounts)
def text : ShareFact → String :=
  let some' := if S.size = S.sets.graph.length then "" else s!", |T| ≤ {S.size}"
  let among := if S.size = S.sets.graph.length then "" else s!" with |T| ≤ {S.size}"
  fun
  | fewest a => a.text e f S.sets.unseen
  | smallest => s!"∀ T{some'}: \{ s = ∂T } {e.decoded} \{ ∃ C, ∂C = ∂T ∧ c = L(C) ∧ ∀ S, ∂S = ∂T → |C| ≤ |S| }"
  | counted =>
    let found := (S.low.zip S.high).zipIdx.filterMap fun x => if x.1.2 = 0 then none else some (SetFact.counted x.1.1 x.1.2 x.2)
    s!"if all T with one ∂T have one answer c = L(C), for a smallest C: E holds for no T{among}{if found.isEmpty then "" else s!" except {comma found}"}"
  | few q => s!"ℙ[ E ∧ |T| ≤ {S.size} ] ≤ {q.text}"
  | many q => s!"ℙ[ |T| > {S.size} ] ≤ C({S.sets.graph.length}, {S.size + 1})·{FewestFact.power f (S.size + 1)} = {q.text}"
end ShareFact

/-- The lines above the derivation -/
def ClassCounts.text (e : Experiment n) (f : Found) : List String := f.text e ++
  [if (List.range (2 ^ f.asked.parts.length)).all fun a => f.asked.at a none then "c = ⊥ if the decoder has no answer, and then E happens" else "?"]
end LogicalQ
