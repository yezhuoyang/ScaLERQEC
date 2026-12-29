import LogicalQ.ErrorCount
import LogicalQ.StepsShares
/-!
# Theorems about exactly `k` errors

```
theorem RotatedToric6Given3 (p : ℝ)
0 < p ≤ 1/2
{ q : RotatedToric(6), ∀ i ∈ {0..1}, Z̄[i](q) = 1 }
{ 729/7140 ≤ ℙ[ ∃ i ∈ {0..1}, Z̄[i](q) ≠ (−1)^c[i] | |T| = 3 ] ≤ 873/7140 }
  the value is the same for every such p
q, s ← RotatedToricChecks(q)
Flip(p)
  T ≔ the places where Flip(p) puts an error
c ← D(s), for Fewest and every other decoder D with
  c = L(C), where C is a smallest set of errors with ∂C = s
```

`T` and the condition are defined in `ErrorCount.lean`, from the noise.  The condition needs `0 < p`: without errors, `|T| = 3` never happens.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise Noise.BySyndrome
open DecoderProof (Graph)
open Finset hiding card_filter
variable {n : ℕ}

/-- `low/sets ≤ ℙ[ E | |T| = errors ] ≤ high/sets` -/
structure Given where
  name : String
  errors : ℕ
  low : ℕ
  high : ℕ
  sets : ℕ

/-- All sets of errors that the circuit can have, at most one at each place: how many errors, and what they flip together.  The first bits are `∂`, those that the decoder gets, and the
others are `L`, the parts of the event. -/
def setsOf (T : List Fault) : List (ℕ × ℕ) := everyCase (T.map fun r => r.sets.map (·.1))

/-- **`c = L(C)`, where `C` is a smallest set of errors with `∂C = s`**, for each `s = ∂T` of a set `T` of `k` errors.  For other `s` nothing is asked. -/
def Smallests (T : List Fault) (D k : ℕ) (decoder : ℕ → Option ℕ) : Prop := ∀ a ∈ setsOf T, a.1 = k →
  ∃ c ∈ setsOf T, c.2 % 2 ^ D = a.2 % 2 ^ D ∧ (∀ b ∈ setsOf T, b.2 % 2 ^ D = a.2 % 2 ^ D → c.1 ≤ b.1) ∧ decoder (a.2 % 2 ^ D) = some (c.2 / 2 ^ D)

/-- **What such a theorem means.**  The program, the noise, the event and the input are those of `e`.  The decoder that `e` names answers with a smallest set (`Smallests`), and what follows
is true for every function that does.  For all bits `x` there is one number `r` between the two ends, and for all values of the parameters in the range that are not 0, for every state in
which the operators have the values that the text says: `|T| = k` can happen, and `ℙ[ E | |T| = k ] = r`. -/
def Experiment.HoldsGiven (e : Experiment n) (g : Given) : Prop := e.whose = .own ∧ e.Right ∧ ∃ given asked operators, e.same given = true ∧ e.asked = some (asked, operators) ∧
  ∀ x : List Bool, x.length = e.bits.length → ∃ start, e.start x = some start ∧
    ∃ T, asked.table (n + e.apart.length) start given (Noise.unroll e.circuit) operators = some T ∧ Smallests T asked.bits.length g.errors e.decoder.decoder ∧
      ∀ decoder, Smallests T asked.bits.length g.errors decoder → ∃ r : ℝ, (g.low : ℝ) / g.sets ≤ r ∧ r ≤ (g.high : ℝ) / g.sets ∧
        ∀ V : Values, e.data.Fits V → e.InRange V → (∀ y ∈ e.numbers, 0 < V.number y) →
          e.noise.Share e.resting (n + e.apart.length) start given (Noise.unroll e.circuit) V operators (asked.holds decoder) g.errors r

/-! ## What the logic counts -/

namespace Noise
/-- For so many sets of `k` errors, `P` is true for what they flip. -/
def ofCount (U : List (List ℕ)) (P : ℕ → Bool) (k : ℕ) : ℕ := (everyCase U).countP fun c => decide (c.1 = k) && P c.2

variable {U : List (List ℕ)} {u : ℝ} (size : ∀ l ∈ U, l.length = 1)
include size

theorem risk_ofCount (A : Asked) (decoder : ℕ → Option ℕ) : risk (same u U) A.bits.length decoder A.run =
    ∑ k ∈ range (U.length + 1), (ofCount U (A.of decoder) k : ℝ) * (u ^ k * (1 - u) ^ (U.length - k)) := by
  classical
  rw [risk_sum]
  refine (prob_same size fun c => A.of decoder c.2 = true).trans ?_
  have le := everyCase_le (U := U)
  unfold ofCount
  generalize everyCase U = C at le
  induction C with
  | nil => simp
  | cons c C ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at le
    rw [List.map_cons, List.sum_cons, ih le.2]
    simp only [List.countP_cons, Nat.cast_add, add_mul, sum_add_distrib]
    rw [add_comm]
    congr 1
    rw [sum_eq_single c.1]
    · by_cases h : A.of decoder c.2 = true <;> simp [h, chance]
    · intro k _ ne; simp [Ne.symm ne]
    · intro no; exact absurd (mem_range.2 (Nat.lt_succ_of_le le.1)) no

theorem risk_ofCount_just (A : Asked) (decoder : ℕ → Option ℕ) (k : ℕ) : risk (same u U) A.bits.length decoder (fun r => A.run r ∧ r.errors.count = k) =
    (ofCount U (A.of decoder) k : ℝ) * (u ^ k * (1 - u) ^ (U.length - k)) := by
  classical
  rw [risk_sum]
  refine (prob_same size fun c => A.of decoder c.2 = true ∧ c.1 = k).trans ?_
  unfold ofCount
  generalize everyCase U = C
  induction C with
  | nil => simp
  | cons c C ih =>
    rw [List.map_cons, List.sum_cons, ih, List.countP_cons, Nat.cast_add, add_mul, add_comm]
    congr 1
    by_cases h : A.of decoder c.2 = true <;> by_cases h' : c.1 = k <;> simp [h, h', chance]
end Noise

/-! ## Every function that answers with a smallest set -/

/-- The program that has the answers of `d` in its memory from the start, and refuses where there is none -/
def told (d : ℕ → Option ℕ) : DecoderProof.IR.Decoder Unit := ⟨.check (.var 0), fun s _ => ⟨fun x => if x = 0 then (d s).isSome.toNat else (d s).getD 0, fun _ => 0, 0⟩⟩

theorem told_run (d : ℕ → Option ℕ) (s : ℕ) : DecoderProof.IR.run 0 (told d).program ((told d).start s ()) = if (d s).isSome then .done ((told d).start s ()) else .refused := by
  simp only [told, DecoderProof.IR.run, DecoderProof.IR.Exp.ok, DecoderProof.IR.Exp.val, if_true]
  cases d s <;> simp

theorem told_computes (d : ℕ → Option ℕ) : Computes (told d) () d := fun s o => by
  unfold DecoderProof.IR.Decoder.Answers DecoderProof.IR.Ends
  simp only [told, DecoderProof.IR.run, DecoderProof.IR.Exp.ok, DecoderProof.IR.Exp.val, if_true]
  cases d s <;> simp

theorem told_total (d : ℕ → Option ℕ) (D : ℕ) : (told d).Total D := fun s _ _ => by
  cases h : d s with
  | none => exact .inr ⟨0, by rw [told_run, h]; rfl⟩
  | some o => exact .inl ⟨o, (told_computes d s o).2 h⟩

/-- The errors of the circuit are the places. -/
theorem weights_sets {names : Terms} {L m α β : ℕ} {T : List Fault} {U : List (List ℕ)} (h : weights names L m α β T = some (U.map fun l => (0, l.map fun v => (v, 1)))) :
    T.map (fun r => r.sets.map (·.1)) = U := by
  have one : ∀ {sets : List (ℕ × Rate)} {l : List (ℕ × ℕ)}, setWeights names L sets = some l → sets.map (·.1) = l.map (·.1) := by
    intro sets
    induction sets with
    | nil => intro l h; simp only [setWeights, Option.some.injEq] at h; subst h; rfl
    | cons s sets ih =>
      intro l h
      simp only [setWeights, Option.bind_eq_some_iff] at h
      obtain ⟨⟨a, b, e⟩, -, l', h2, h⟩ := h
      split_ifs at h
      simp only [Option.some.injEq] at h; subst h
      rw [List.map_cons, List.map_cons, ih h2]
  induction T generalizing U with
  | nil =>
    simp only [weights, Option.some.injEq] at h
    cases U with
    | nil => rfl
    | cons _ _ => simp at h
  | cons r T ih =>
    simp only [weights, Option.bind_eq_some_iff] at h
    obtain ⟨l, h1, T', h2, h⟩ := h
    split_ifs at h
    simp only [Option.some.injEq] at h
    cases U with
    | nil => simp at h
    | cons u U =>
      simp only [List.map_cons, List.cons.injEq, Prod.mk.injEq] at h
      obtain ⟨⟨-, rfl⟩, rfl⟩ := h
      rw [List.map_cons, ih h2, one h1, List.map_map]
      simp [Function.comp_def]

/-- A set of errors of the circuit is a set of edges. -/
theorem mem_every {G : Graph} {D : ℕ} {a : ℕ × ℕ} : a ∈ everyCase (single (outputs G D)) ↔ ∃ x : ℕ, a = (G.count x.testBit, (fromBits (outputs G D) x).flips) := by
  constructor
  · intro h
    obtain ⟨T, hT, a1, a2⟩ := possible_of (u := 0) single_size h
    obtain ⟨x, -, rfl, -⟩ := hT.number
    refine ⟨x, Prod.ext ?_ a2.symm⟩
    rw [← a1, fromBits_count, manyBits_eq, outputs, List.length_map, ← count_size]
  · rintro ⟨x, rfl⟩
    have := (fromBits_possible (u := 0) (V := outputs G D) (x := x)).case single_size
    rwa [fromBits_count, manyBits_eq, outputs, List.length_map, ← count_size] at this

/-- **The two ways to say it**: with the errors of the circuit, and with the edges of the graph. -/
theorem smallests_iff {T : List Fault} {G : Graph} {D k : ℕ} (dets : ∀ g ∈ G, g.dets < 2 ^ D) (h : T.map (fun r => r.sets.map (·.1)) = single (outputs G D)) (decoder : ℕ → Option ℕ) :
    Smallests T D k decoder ↔ ∀ x : ℕ, G.count x.testBit = k → ∃ c, decoder (G.syndrome x.testBit) = some c ∧ Smallest G (G.syndrome x.testBit) c := by
  have bits (x : ℕ) : (fromBits (outputs G D) x).flips % 2 ^ D = G.syndrome x.testBit ∧ (fromBits (outputs G D) x).flips / 2 ^ D = G.observables x.testBit := number_flips dets x
  unfold Smallests setsOf
  rw [h]
  constructor
  · intro all x hx
    obtain ⟨c, hc, h1, h2, h3⟩ := all _ (mem_every.2 ⟨x, rfl⟩) hx
    obtain ⟨z, rfl⟩ := mem_every.1 hc
    simp only [(bits _).1, (bits _).2] at h1 h2 h3
    refine ⟨_, h3, z.testBit, h1, rfl, fun y hy => ?_⟩
    obtain ⟨n, -, same⟩ := as_number G.length y
    have cs : G.count n.testBit = G.count y := by rw [count_size, count_size]; exact size_congr same
    have ss : G.syndrome n.testBit = G.syndrome y := by rw [← (outputs_flip dets).1, ← (outputs_flip dets).1, flipsAt_congr (by simpa [outputs] using same)]
    have := h2 _ (mem_every.2 ⟨n, rfl⟩) (by rw [(bits n).1, ss, hy])
    exact this.trans_eq cs
  · rintro all a ha rfl
    obtain ⟨x, rfl⟩ := mem_every.1 ha
    obtain ⟨c, h3, z, h1, rfl, h2⟩ := all x rfl
    obtain ⟨n, -, same⟩ := as_number G.length z
    have cs : G.count n.testBit = G.count z := by rw [count_size, count_size]; exact size_congr same
    have flips : flipsAt (outputs G D) n.testBit = flipsAt (outputs G D) z := flipsAt_congr (by simpa [outputs] using same)
    have ss : G.syndrome n.testBit = G.syndrome z := by rw [← (outputs_flip dets).1, ← (outputs_flip dets).1, flips]
    have os : G.observables n.testBit = G.observables z := by rw [← (outputs_flip dets).2, ← (outputs_flip dets).2, flips]
    refine ⟨_, mem_every.2 ⟨n, rfl⟩, ?_, fun b hb is => ?_, ?_⟩
    · simp only [(bits _).1]; rw [ss, h1]
    · obtain ⟨y, rfl⟩ := mem_every.1 hb
      simp only [(bits _).1] at is ⊢
      exact cs.trans_le (h2 _ is)
    · simp only [(bits _).1, (bits _).2]; rw [h3, os]

/-! ## From the lines to the theorem -/

theorem Experiment.inRange_iff {e : Experiment n} {p : String} {a b : ℕ} (simple : e.range = [[.num 0 0, .name p, .div (.num a 0) (.num b 0)]]) (V : Values) :
    e.InRange V ↔ 0 ≤ V.number p ∧ V.number p ≤ a / b := by
  unfold Experiment.InRange
  rw [simple]
  simp only [forall_eq, List.mem_singleton, List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, IsEmpty.forall_iff, implies_true,
    List.Pairwise.nil, and_true, Rate.at, pow_zero, div_one, Nat.cast_zero]
  constructor
  · rintro ⟨⟨h1, -⟩, h2⟩; exact ⟨h1, h2⟩
  · rintro ⟨h1, h2⟩; exact ⟨⟨h1, h1.trans h2⟩, h2⟩

/-- **From the lines to the theorem**, for noise with one kind of error at each place.  `own` is what the decoder of `e` promises, and `ends` says for
each decoder like that how many of the sets of `k` errors are lost.  A rule of the logic proves it. -/
theorem Experiment.holds_given_of (e : Experiment n) (f : Found) (S : Unseen) (g : Given) (checked : f.checked e = true) (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit))
    (sound : e.decoder.sound = true) (sized : e.decoder.sized = true) (named : ∀ V, (e.noise.values V).number f.parameter = V.number f.parameter)
    (simple : e.range = [[.num 0 0, .name f.parameter, .div (.num f.most.1 0) (.num f.most.2 0)]]) (most : (Nat.blt 0 f.most.1 && Nat.blt f.most.1 f.most.2) = true)
    (parameter : f.parameter ∈ e.numbers) (parts : f.parts = 1) (fitting : S.fits f = true)
    (kinds : e.noise.oneKind f.parameter (Placed.sites (Noise.placed e.resting (clean (unroll e.circuit)))) f.places.length = true)
    (small : (Nat.ble g.errors f.places.length && Nat.blt 0 g.sets) = true)
    (smallest : ∀ V, e.InRange V → ∀ T, Possible (f.sources V) T → T.count = g.errors → Answer f.bits e.decoder.promising () T (Smallest S.graph (T.syndrome f.bits)))
    (ends : ∀ V, 0 < f.rate V → f.rate V < 1 → ∀ decoder : ℕ → Option ℕ,
      (∀ x : ℕ, S.graph.count x.testBit = g.errors → ∃ c, decoder (S.graph.syndrome x.testBit) = some c ∧ Smallest S.graph (S.graph.syndrome x.testBit) c) →
      ∃ q : ℝ, ℙ (f.sources V) (fun T => T.count = g.errors) = g.sets * q ∧ g.low * q ≤ risk (f.sources V) f.bits decoder (fun r => f.asked.run r ∧ r.errors.count = g.errors) ∧
        risk (f.sources V) f.bits decoder (fun r => f.asked.run r ∧ r.errors.count = g.errors) ≤ g.high * q)
    (right : e.Right := by exact Experiment.right_none rfl) (own : e.whose = .own := by rfl) (plain : f.shares = [] := by rfl) : e.HoldsGiven g := by
  classical
  have all := checked
  simp only [Found.checked, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at all
  simp only [Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq] at most small
  obtain ⟨m1, m2⟩ := most
  obtain ⟨hk, m0⟩ := small
  have m0' : (0 : ℝ) < g.sets := by exact_mod_cast m0
  have r0 : (0 : ℝ) < f.most.1 / f.most.2 := div_pos (by exact_mod_cast m1) (by exact_mod_cast m1.trans m2)
  have r1 : (f.most.1 : ℝ) / f.most.2 < 1 := (div_lt_one (by exact_mod_cast m1.trans m2)).2 (by exact_mod_cast m2)
  refine ⟨own, right, f.given, f.asked, f.operators, all.1.1, all.1.2, fun x hx => ?_⟩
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
  -- some value is in the range
  let V0 : Values := ⟨fun _ => f.most.1 / f.most.2, fun _ _ => 0, fun _ => ∅, fun _ _ => 0, fun _ => 0⟩
  have inside0 := (Experiment.inRange_iff simple V0).2 ⟨r0.le, le_rfl⟩
  have same' := Unseen.fits_sources (V := V0) fitting
  have dets := (Unseen.fits_iff fitting).2.2.1
  have single' : f.places = single (Noise.outputs S.graph f.bits) := (Unseen.fits_iff fitting).1
  have size : ∀ l ∈ f.places, l.length = 1 := by rw [single']; exact single_size
  have errors : T.map (fun r => r.sets.map (·.1)) = single (Noise.outputs S.graph f.bits) := by
    rw [← single']
    have h4 := h4
    simp only [placesOf, Bool.and_eq_true, decide_eq_true_eq] at h4
    exact weights_sets h4.1.2
  have which := smallests_iff (T := T) (k := g.errors) dets errors
  refine ⟨start, h1, T, h5, (which _).2 fun y hy => ?_, fun decoder is => ?_⟩
  · -- the decoder that is named
    have possible : Possible (f.sources V0) (fromBits (Noise.outputs S.graph f.bits) y) := by rw [same']; exact fromBits_possible
    have answer := smallest V0 inside0 _ possible (by rw [fromBits_count, manyBits_eq, Noise.outputs, List.length_map, ← count_size, hy])
    obtain ⟨t, ends, post⟩ := DecoderProof.IR.ends_iff.2 answer _ rfl
    rw [(number_flips dets y).1] at ends post
    exact ⟨_, (DecoderProof.IR.Tabled.answers_iff sound sized).1 ⟨t, ends, rfl⟩, post⟩
  -- every decoder like that
  have is := (which decoder).1 is
  set U := f.places with hU
  let c' : ℕ → ℝ := fun k => ofCount U (f.asked.of decoder) k
  have computes := told_computes decoder
  have choose' : (0 : ℝ) < U.length.choose g.errors := by exact_mod_cast Nat.choose_pos hk
  -- the two ends, from one value of the parameter
  obtain ⟨low, high⟩ : (g.low : ℝ) / g.sets ≤ c' g.errors / U.length.choose g.errors ∧ c' g.errors / U.length.choose g.errors ≤ (g.high : ℝ) / g.sets := by
    have rate : f.rate V0 = f.most.1 / f.most.2 := by simp [Found.rate, V0, parts]
    obtain ⟨q, sum, least, few⟩ := ends V0 (by rw [rate]; exact r0) (by rw [rate]; exact r1) decoder is
    rw [Found.sources_plain plain, parts, Nat.cast_one, div_one] at sum least few
    change ℙ (Noise.same ((f.most.1 : ℝ) / f.most.2) U) _ = _ at sum
    change _ ≤ risk (Noise.same ((f.most.1 : ℝ) / f.most.2) U) _ _ _ at least
    change risk (Noise.same ((f.most.1 : ℝ) / f.most.2) U) _ _ _ ≤ _ at few
    rw [Found.bits, risk_ofCount_just size] at least few
    rw [prob_at size, Nat.cast_one, one_mul, mul_assoc] at sum
    set w := ((f.most.1 : ℝ) / f.most.2) ^ g.errors * (1 - (f.most.1 : ℝ) / f.most.2) ^ (U.length - g.errors) with hw
    have w0 : 0 < w := mul_pos (pow_pos r0 _) (pow_pos (by linarith) _)
    have least : (g.low : ℝ) * q ≤ c' g.errors * w := least
    have few : c' g.errors * w ≤ (g.high : ℝ) * q := few
    rw [div_le_div_iff₀ m0' choose', div_le_div_iff₀ choose' m0']
    constructor
    · refine le_of_mul_le_mul_right ?_ w0
      calc (g.low : ℝ) * U.length.choose g.errors * w = g.low * q * g.sets := by linear_combination (g.low : ℝ) * sum
        _ ≤ c' g.errors * w * g.sets := mul_le_mul_of_nonneg_right least m0'.le
        _ = _ := by ring
    · refine le_of_mul_le_mul_right ?_ w0
      calc c' g.errors * g.sets * w = c' g.errors * w * g.sets := by ring
        _ ≤ g.high * q * g.sets := mul_le_mul_of_nonneg_right few m0'.le
        _ = _ := by linear_combination -(g.high : ℝ) * sum
  refine ⟨_, low, high, fun V fits_V inside pos => ?_⟩
  obtain ⟨-, top⟩ := (Experiment.inRange_iff simple V).1 inside
  let W : ℝ → Values := fun t => V.let_ f.parameter t
  have number : ∀ t, (W t).number f.parameter = t := fun t => by simp [W, Values.let_]
  have back : W (V.number f.parameter) = V := by
    simp only [W, Values.let_]
    congr 1
    funext y; split_ifs with h
    · rw [h]
    · rfl
  have link := Model.share_of_rates (M := e.noise) (resting := e.resting) (n := n + e.apart.length) (start := start) (given := f.given) (circuit := unroll e.circuit) (Ps := f.operators)
    (φ := f.asked.holds decoder) (x := f.parameter) (W := W) (c := c') r0 r1 (fun t => (named _).trans (number t)) kinds (fun t t0 t1 => by
      have derived : Derives (Noise.same (t / f.parts) U) f.asked.bits.length (told decoder) () f.asked.run .eq
          (∑ k ∈ Finset.range (U.length + 1), c' k * (t ^ k * (1 - t) ^ (U.length - k))) := by
        refine Derives.complete computes (told_total _ _) ?_
        rw [parts, Nat.cast_one, div_one]
        exact risk_ofCount size _ _
      exact derived.ends computes fits h5 (fun d hd => by rw [h2] at hd; exact Option.some.inj hd ▸ h3) h4 fits_V (by simp [Terms.Right, named, number]) t0.le t1)
    (k := g.errors) hk (pos _ parameter) top
  rwa [back] at link

/-- **From the lines to the theorem**, if the kernel has counted the sets for each syndrome. -/
theorem Experiment.holds_given (e : Experiment n) (f : Found) (S : ClassCounts) (g : Given) (checked : f.checked e = true) (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit))
    (sound : e.decoder.sound = true) (sized : e.decoder.sized = true) (named : ∀ V, (e.noise.values V).number f.parameter = V.number f.parameter)
    (simple : e.range = [[.num 0 0, .name f.parameter, .div (.num f.most.1 0) (.num f.most.2 0)]]) (most : (Nat.blt 0 f.most.1 && Nat.blt f.most.1 f.most.2) = true)
    (parameter : f.parameter ∈ e.numbers) (parts : f.parts = 1) (fitting : S.sets.unseen.fits f = true) (names : S.sets.low f = true)
    (kinds : e.noise.oneKind f.parameter (Placed.sites (Noise.placed e.resting (clean (unroll e.circuit)))) f.places.length = true)
    (small : (Nat.ble g.errors f.places.length && Nat.blt 0 g.sets) = true)
    (exactly : (Nat.ble g.errors S.size && (Nat.beq (S.low.getD g.errors 0) g.low && (Nat.beq (S.high.getD g.errors 0) g.high && Nat.beq (quotient S.sets.graph.length g.errors) g.sets))) = true)
    (smallest : ∀ V, e.InRange V → ShareFact.smallest.Holds e f S V) (counted : ∀ V, e.InRange V → ShareFact.counted.Holds e f S V)
    (right : e.Right := by exact Experiment.right_none rfl) (own : e.whose = .own := by rfl) (plain : f.shares = [] := by rfl) : e.HoldsGiven g := by
  have enough := exactly
  simp only [Bool.and_eq_true, Nat.ble_eq] at enough
  refine Experiment.holds_given_of e f S.sets.unseen g checked fits sound sized named simple most parameter parts fitting kinds small
    (fun V inside T hT hk => smallest V inside T hT (hk.le.trans enough.1)) (fun V r0 r1 decoder is => ?_) right own plain
  have same' := Unseen.fits_sources (V := V) fitting
  have dets := (Unseen.fits_iff fitting).2.2.1
  let V0 : Values := ⟨fun _ => f.most.1 / f.most.2, fun _ _ => 0, fun _ => ∅, fun _ _ => 0, fun _ => 0⟩
  have inside0 := (Experiment.inRange_iff simple V0).2 ⟨by positivity, le_rfl⟩
  obtain ⟨q, sum, least, few⟩ := ClassCounts.share (n := n) (e := e) (V := V) (C := told decoder) (words := ()) fitting names r0.le r1.le (fun T hT hk => by
    rw [same'] at hT
    obtain ⟨y, -, rfl, -⟩ := hT.number
    rw [fromBits_count, manyBits_eq, Noise.outputs, List.length_map, ← count_size] at hk
    obtain ⟨o, a, b⟩ := is y hk
    rw [← (number_flips dets y).1] at a b
    exact Answer.of (told_computes decoder) a b) (counted V0 inside0) exactly
  have size : ∀ l ∈ f.places, l.length = 1 := by rw [(Unseen.fits_iff fitting).1]; exact single_size
  have fair : Fair (f.sources V) := by
    rw [Found.sources_plain plain]
    have rate : f.rate V = V.number f.parameter / f.parts := by simp [Found.rate]
    rw [← rate]
    exact same_fair size r0.le (by simp; linarith)
  exact ⟨q, sum, least.sound (told_computes decoder) fair, few.sound (told_computes decoder) fair⟩

/-! ## The text -/

namespace Experiment
variable (e : Experiment n) (g : Given)

def rangeGiven : List Rate → String
  | [a, x, b] => if a.text = "0" then s!"0 < {x.text} ≤ {b.text}" else "?"
  | _ => "?"
/-- `ℙ[ ∃ i ∈ {0..1}, Z̄[i](q) ≠ (−1)^c[i] | |T| = 3 ]` -/
def asksGiven : String := s!"ℙ[ {(e.event.text e.after).text} | |T| = {g.errors} ]"
def endsGiven : String := if g.low = g.high then s!"{e.asksGiven g} = {g.low}/{g.sets}" else s!"{g.low}/{g.sets} ≤ {e.asksGiven g} ≤ {g.high}/{g.sets}"
/-- What comes before the decoder -/
def beforeDecoder : List String := e.programs.take (e.programs.length - 1)
/-- **The theorem that people read** -/
def textGiven : List String := [
  " ".intercalate (s!"theorem {g.name}" :: e.numbers.map (s!"({·} : ℝ)") ++ e.bits.eraseDups.map e.bitsText),
  comma (e.range.map rangeGiven),
  e.inputText,
  "{ " ++ e.endsGiven g ++ " }",
  s!"  the value is the same for every such {comma e.numbers}"] ++ e.beforeDecoder ++ [
  s!"  T ≔ the places where {e.noiseText} puts an error",
  s!"{e.answer.1} ← D({e.gets}), for {e.decoded} and every other decoder D with",
  s!"  {e.answer.1} = L(C), where C is a smallest set of errors with ∂C = {e.gets}"]
/-- What `T` is here: `T ⊆ {0..35}, each qubit with probability p, independent` -/
def placesGiven (x : String) : String :=
  let l := (Placed.sites (Noise.placed e.resting (clean (unroll e.circuit)))).filter fun s => ((e.noise.kindAt x s).getD none).isSome
  if l.all (·.qubits.length = 1) && decide (l.flatMap (·.qubits)).Nodup then s!"T ⊆ {setText (l.flatMap (·.qubits))}, each qubit with probability {x}, independent"
  else s!"T: {l.length} places, each with probability {x}, independent"
end Experiment
end LogicalQ
