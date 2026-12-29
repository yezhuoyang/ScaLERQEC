import LogicalQ.StepsCycles
/-!
# The rate for every decoder that takes a smallest set

A decoder that finds a smallest set of errors does not say which one it takes if there are several.  So the theorem here is about the decoder that it names **and about every other one with
this promise**.  The other one may break ties in any way, and for larger sets nothing is asked of it.

```
theorem UT6Every (p : ℝ)
0 ≤ p ≤ 1/2
{ q : Toric(6), ∀ i ∈ {0..1}, X̄[i](q) = 1 }
{ 120·p³·(1 − p)⁶⁹ + … ≤ ℙ[ ∃ i ∈ {0..1}, X̄[i](q) ≠ (−1)^c[i] ] ≤ 120·p³·(1 − p)⁶⁹ + … }
q, s ← ToricChecks(q)
PhaseFlip(p)
c ← D(s), for Fewest and every other decoder D with
  c = L(C) if |C| ≤ 5, where C is a smallest set of errors with ∂C = s
```

The lines of a derivation for `Fewest` use only this promise.  So the same rules give the same two ends for each `D`:

    ℙ[ E ∧ |T| = k ] ≥ low[k]·pᵏ·(1 − p)ⁿ⁻ᵏ       for each k ≤ m, from the promise of D
    ℙ[ E ∧ |T| = k ] ≤ high[k]·pᵏ·(1 − p)ⁿ⁻ᵏ      for each k ≤ m, from the promise of D
    ℙ[ |T| > m ] ≤ C(n, m + 1)·pᵐ⁺¹                 H-sum
    Σ low[k]·pᵏ·(1 − p)ⁿ⁻ᵏ ≤ ℙ[E] ≤ Σ high[k]·pᵏ·(1 − p)ⁿ⁻ᵏ + C(n, m + 1)·pᵐ⁺¹     H-union
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise Noise.BySyndrome
open DecoderProof (Graph)
variable {n : ℕ}

/-- **`c = L(C)` if `|C| ≤ m`, where `C` is a smallest set of errors with `∂C = s`**, for each `s` that some errors flip -/
def SmallestsTo (T : List Fault) (D m : ℕ) (decoder : ℕ → Option ℕ) : Prop := ∀ k ≤ m, Smallests T D k decoder

/-- **What such a theorem means.**  As `Experiment.Holds`, but both ends are true for every function that answers with a smallest set (`SmallestsTo`), and the decoder that `e` names is
one of them. -/
def Experiment.HoldsForFewest (e : Experiment n) (m : ℕ) : Prop := e.whose = .own ∧ e.Right ∧ ∃ given asked operators, e.same given = true ∧ e.asked = some (asked, operators) ∧
  ∀ V : Values, e.data.Fits V → e.InRange V → ∀ x : List Bool, x.length = e.bits.length → ∃ start, e.start x = some start ∧
    ∃ T, asked.table (n + e.apart.length) start given (Noise.unroll e.circuit) operators = some T ∧ SmallestsTo T asked.bits.length m e.decoder.decoder ∧
      ∀ decoder, SmallestsTo T asked.bits.length m decoder → ∀ b ∈ e.ends,
        e.noise.Ends e.resting (n + e.apart.length) start given (Noise.unroll e.circuit) V operators (asked.holds decoder) b.1 (b.2.at V)

/-- **The theorem that people read** -/
def Experiment.textForFewest (e : Experiment n) (name : String) (m : ℕ) : List String := match e.whose, e.text with
  | .own, _ :: text => " ".intercalate (s!"theorem {name}" :: e.numbers.map (s!"({·} : ℝ)") ++ e.bits.eraseDups.map e.bitsText) :: text.dropLast ++
      [s!"{e.answer.1} ← D({e.gets}), for {e.decoded} and every other decoder D with", s!"  {e.answer.1} = L(C) if |C| ≤ {m}, where C is a smallest set of errors with ∂C = {e.gets}"]
  | _, _ => ["?"]

/-! ## The rule -/

/-- A program keeps the promise for the errors `T`, up to `m` of them. -/
def KeepsTo (f : Found) (S : Unseen) (V : Values) (m : ℕ) {X : Type} (C : DecoderProof.IR.Decoder X) (words : X) : Prop :=
  ∀ T, Possible (f.sources V) T → T.count ≤ m → Answer f.bits C words T (Smallest S.graph (T.syndrome f.bits))

/-- **H-union** over the number of errors, for each program: both ends from those for exactly `k` errors -/
theorem Derives.by_count {f : Found} {S : Unseen} {V : Values} {X : Type} {C : DecoderProof.IR.Decoder X} {words : X} {B : Noise.Run → Prop} {m : ℕ} {low high : List ℕ}
    (fitting : S.fits f = true) (h0 : 0 ≤ f.rate V) (h1 : f.rate V ≤ 1)
    (each : ∀ k ≤ m, Derives (f.sources V) f.bits C words (fun r => B r ∧ r.errors.count = k) .ge (low.getD k 0 * (f.rate V ^ k * (1 - f.rate V) ^ (S.graph.length - k))) ∧
      Derives (f.sources V) f.bits C words (fun r => B r ∧ r.errors.count = k) .le (high.getD k 0 * (f.rate V ^ k * (1 - f.rate V) ^ (S.graph.length - k)))) :
    Derives (f.sources V) f.bits C words B .ge (poly S.graph.length (f.rate V) (fun k => low.getD k 0) m) ∧
      Derives (f.sources V) f.bits C words B .le (poly S.graph.length (f.rate V) (fun k => high.getD k 0) m + S.graph.length.choose (m + 1) * f.rate V ^ (m + 1)) := by
  have within {k : ℕ} (hk : k ∈ List.range (m + 1)) : k ≤ m := Nat.lt_succ_iff.1 (List.mem_range.1 hk)
  constructor
  · exact .lower (by simp) (fun _ ⟨_, _, b, _⟩ => b) (Derives.any_least (l := List.range (m + 1)) (E := fun k r => B r ∧ r.errors.count = k)
      (f := fun k => (low.getD k 0 : ℝ) * (f.rate V ^ k * (1 - f.rate V) ^ (S.graph.length - k))) List.nodup_range (fun _ _ _ _ _ x y => x.2.symm.trans y.2) fun k hk => (each k (within hk)).1) le_rfl
  · have len : (outputs S.graph f.bits).length = S.graph.length := List.length_map _
    have many : Derives (f.sources V) f.bits C words (fun r => m + 1 ≤ r.errors.count) .le (S.graph.length.choose (m + 1) * f.rate V ^ (m + 1)) := by
      rw [Unseen.fits_sources fitting, ← len]; exact .many_errors h0 h1 _ (m + 1)
    refine .upper (by simp) (fun r b => ?_) (.union (Derives.any (l := List.range (m + 1)) (E := fun k r => B r ∧ r.errors.count = k)
      (f := fun k => (high.getD k 0 : ℝ) * (f.rate V ^ k * (1 - f.rate V) ^ (S.graph.length - k))) fun k hk => (each k (within hk)).2) many) le_rfl
    by_cases few : r.errors.count ≤ m
    · exact .inl ⟨_, List.mem_range.2 (Nat.lt_succ_of_le few), b, rfl⟩
    · exact .inr (Nat.lt_of_not_le few)

/-- **From the rules to the theorem.**  `own` is what the decoder of `e` promises, and `lines` are derivations for each program that promises the same. -/
theorem Experiment.holds_for_fewest (e : Experiment n) (f : Found) (S : Unseen) (m : ℕ) (checked : f.checked e = true) (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit))
    (sound : e.decoder.sound = true) (sized : e.decoder.sized = true) (named : ∀ V, (e.noise.values V).number f.parameter = V.number f.parameter)
    (range : ∀ V, e.InRange V → 0 ≤ V.number f.parameter ∧ V.number f.parameter ≤ f.most.1 / f.most.2) (fitting : S.fits f = true)
    (own : ∀ V, e.InRange V → KeepsTo f S V m e.decoder.promising ())
    (lines : ∀ V, e.InRange V → ∀ C : DecoderProof.IR.Decoder Unit, KeepsTo f S V m C () → ∀ b ∈ e.ends, Derives (f.sources V) f.bits C () f.asked.run b.1 (b.2.at V))
    (right : e.Right := by exact Experiment.right_none rfl) (whose : e.whose = .own := by rfl) (plain : f.shares = [] := by rfl) : e.HoldsForFewest m := by
  have all := checked
  simp only [Found.checked, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at all
  refine ⟨whose, right, f.given, f.asked, f.operators, all.1.1, all.1.2, fun V fits_V inside x hx => ?_⟩
  have h := all.2 x (Found.mem_vectors hx)
  split at h
  swap
  · simp at h
  rename_i start c h1 h2
  simp only [Bool.and_eq_true] at h
  obtain ⟨h3, h4⟩ := h
  split at h4
  swap
  · simp at h4
  rename_i T h5
  unfold Found.placed at h4
  split at h4
  swap
  · rename_i ne; exact absurd plain (by simpa using ne)
  obtain ⟨h0, h6⟩ := range V inside
  have same' := Unseen.fits_sources (V := V) fitting
  have dets := (Unseen.fits_iff fitting).2.2.1
  have errors : T.map (fun r => r.sets.map (·.1)) = single (Noise.outputs S.graph f.bits) := by
    rw [← (Unseen.fits_iff fitting).1]
    have h4 := h4
    simp only [placesOf, Bool.and_eq_true, decide_eq_true_eq] at h4
    exact weights_sets h4.1.2
  refine ⟨start, h1, T, h5, fun k hk => (smallests_iff (T := T) dets errors _).2 fun y hy => ?_, fun decoder is b hb => ?_⟩
  · -- the decoder that is named
    have possible : Possible (f.sources V) (fromBits (Noise.outputs S.graph f.bits) y) := by rw [same']; exact fromBits_possible
    have answer := own V inside _ possible (by rw [fromBits_count, manyBits_eq, Noise.outputs, List.length_map, ← count_size, hy]; exact hk)
    obtain ⟨t, ends, post⟩ := DecoderProof.IR.ends_iff.2 answer _ rfl
    rw [(number_flips dets y).1] at ends post
    exact ⟨_, (DecoderProof.IR.Tabled.answers_iff sound sized).1 ⟨t, ends, rfl⟩, post⟩
  · -- every decoder like that
    have line := lines V inside (told decoder) (fun T' hT few => by
      rw [same'] at hT
      obtain ⟨y, -, rfl, -⟩ := hT.number
      rw [fromBits_count, manyBits_eq, Noise.outputs, List.length_map, ← count_size] at few
      obtain ⟨o, a, b⟩ := (smallests_iff (T := T) dets errors decoder).1 (is _ few) y rfl
      rw [← (number_flips dets y).1] at a b
      exact Answer.of (told_computes decoder) a b) b hb
    rw [Found.sources_plain plain] at line
    exact line.ends (told_computes decoder) fits h5 (fun d hd => by rw [h2] at hd; exact Option.some.inj hd ▸ h3) h4 fits_V (by simp [Terms.Right, named]) h0 h6

/-! ## The two ways to count -/

/-- What the ends of the text are: the two sums -/
def Experiment.EndsAre (e : Experiment n) (f : Found) (N m : ℕ) (low high : List ℕ) (V : Values) : Prop := ∀ b ∈ e.ends,
  b.1 = .ge ∧ poly N (f.rate V) (fun k => low.getD k 0) m = b.2.at V ∨
    b.1 = .le ∧ poly N (f.rate V) (fun k => high.getD k 0) m + N.choose (m + 1) * f.rate V ^ (m + 1) = b.2.at V

theorem Experiment.EndsAre.lines {e : Experiment n} {f : Found} {N m : ℕ} {low high : List ℕ} {V : Values} (are : e.EndsAre f N m low high V) {C : DecoderProof.IR.Decoder Unit}
    (both : Derives (f.sources V) f.bits C () f.asked.run .ge (poly N (f.rate V) (fun k => low.getD k 0) m) ∧
      Derives (f.sources V) f.bits C () f.asked.run .le (poly N (f.rate V) (fun k => high.getD k 0) m + N.choose (m + 1) * f.rate V ^ (m + 1))) :
    ∀ b ∈ e.ends, Derives (f.sources V) f.bits C () f.asked.run b.1 (b.2.at V) := fun b hb => by
  rcases are b hb with ⟨s, q⟩ | ⟨s, q⟩ <;> rw [s, ← q]
  · exact both.1
  · exact both.2

section
variable (e : Experiment n) (f : Found) (checked : f.checked e = true) (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit))
  (sound : e.decoder.sound = true) (sized : e.decoder.sized = true) (named : ∀ V, (e.noise.values V).number f.parameter = V.number f.parameter)
  (range : ∀ V, e.InRange V → 0 ≤ V.number f.parameter ∧ V.number f.parameter ≤ f.most.1 / f.most.2) (one : ∀ V, e.InRange V → 0 ≤ f.rate V ∧ f.rate V ≤ 1)
include checked fits sound sized named range one

/-- From the small sets `z` that no check sees: the lines of `StepsCycles.lean` -/
theorem Experiment.holds_for_cycles (S : SmallSets) (fitting : S.unseen.fits f = true) (counts : S.counts f = true) (each : f.asked.each = true)
    (least : ∀ V, e.InRange V → (CycleFact.fewest .fewest).Holds e f S V) (answers : ∀ V, e.InRange V → (CycleFact.fewest .answers).Holds e f S V)
    (cycles : ∀ V, e.InRange V → CycleFact.cycles.Holds e f S V) (apart : ∀ V, e.InRange V → CycleFact.apart.Holds e f S V)
    (are : ∀ V, e.InRange V → e.EndsAre f S.graph.length S.most S.low S.high V)
    (right : e.Right := by exact Experiment.right_none rfl) (whose : e.whose = .own := by rfl) (plain : f.shares = [] := by rfl) : e.HoldsForFewest S.most :=
  e.holds_for_fewest f S.unseen S.most checked fits sound sized named range fitting (fun V inside => SmallSets.smallest fitting (least V inside) (answers V inside))
    (fun V inside C keeps => (are V inside).lines (Derives.by_count (S := S.unseen) fitting (one V inside).1 (one V inside).2 fun k hk =>
      ⟨H_twins_cycles (e := e) (V := V) fitting each counts (one V inside).1 (one V inside).2 (H_flow_fewest (S := S.unseen) (V := V) checked) (apart V inside) k hk C (), by
        rw [((SmallSets.counts_iff counts).2.2 k hk).2, Unseen.fits_sources fitting]
        exact .cycles_most (fun T hT size => keeps T (by rw [Unseen.fits_sources fitting]; exact hT) (size.trans_le hk)) (Unseen.fits_iff fitting).2.2.1 (cycles V inside) hk
          (one V inside).1 (one V inside).2 fun T c h => Asked.each_same each h⟩)) right whose plain

/-- From what the kernel counts for each syndrome: the lines of `StepsShares.lean` -/
theorem Experiment.holds_for_counts (S : ClassCounts) (fitting : S.sets.unseen.fits f = true) (names : S.sets.low f = true) (room : Nat.ble S.size S.sets.graph.length = true)
    (smallest : ∀ V, e.InRange V → ShareFact.smallest.Holds e f S V) (counted : ∀ V, e.InRange V → ShareFact.counted.Holds e f S V)
    (are : ∀ V, e.InRange V → e.EndsAre f S.sets.graph.length S.size S.low S.high V)
    (right : e.Right := by exact Experiment.right_none rfl) (whose : e.whose = .own := by rfl) (plain : f.shares = [] := by rfl) : e.HoldsForFewest S.size :=
  e.holds_for_fewest f S.sets.unseen S.size checked fits sound sized named range fitting smallest
    (fun V inside C keeps => (are V inside).lines (Derives.by_count (S := S.sets.unseen) fitting (one V inside).1 (one V inside).2 fun k hk => by
      obtain ⟨q, sum, a, b⟩ := ClassCounts.share (e := e) (V := V) (C := C) (words := ()) (k := k) (a := S.low.getD k 0) (b := S.high.getD k 0) (m := quotient S.sets.graph.length k) fitting names
        (one V inside).1 (one V inside).2 (fun T hT size => keeps T hT (size.trans_le hk)) (counted V inside) (by simp [hk])
      have len : (Noise.outputs S.sets.graph f.bits).length = S.sets.graph.length := List.length_map _
      rw [Unseen.fits_sources fitting] at sum
      change ℙ (Noise.same (f.rate V) (single (Noise.outputs S.sets.graph f.bits))) _ = _ at sum
      rw [prob_at single_size, single_length, len, Nat.cast_one, one_mul, mul_assoc, quotient_eq] at sum
      have pos : (S.sets.graph.length.choose k : ℝ) ≠ 0 := by exact_mod_cast (Nat.choose_pos (hk.trans (Nat.le_of_ble_eq_true room))).ne'
      have value := mul_left_cancel₀ pos sum
      rw [← value] at a b
      exact ⟨a, b⟩)) right whose plain
end
end LogicalQ
