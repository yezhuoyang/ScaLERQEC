import LogicalQ.NoiseFast
import Mathlib.Algebra.Polynomial.Inductions
import Mathlib.Data.Nat.Digits.Defs
/-!
# The logical error rate of a program with noise and a decoder

`NoiseResults.lean` says how likely the outcomes of a circuit with noise are, by Born's rule.  Here a decoder reads the detectors, and it fails if it
does not find the observables that are flipped.  How likely this is, is the logical error rate: `Model.ErrorRate`.  This definition has to be read.

The rest is the proof that it can be computed: all errors that can happen, one after the other, as whole numbers (`weight`).
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb ScalerCore.Clifford
open scoped ENNReal

/-- Does the decoder fail if just these outputs are flipped?  The first `D` bits of `v` are the detectors, the others are the observables.  It fails if
its answer is not the observables, and also if it has no answer. -/
def fails (decoder : ℕ → Option ℕ) (D v : ℕ) : Bool := decoder (v % 2 ^ D) != some (v / 2 ^ D)

/-- The circuit in which these operations stand at the end of a line, too.  `withSet [(3, [X₀, X₁])]` puts two of them after line 3.  They have no noise.
This is how a bit goes into an experiment. -/
def withSet (set : List (ℕ × List Op)) (c : List Step) : List Step :=
  c.zipIdx.map fun x => { x.1 with second := x.1.second ++ (set.filter (·.1 = x.2)).flatMap (·.2) }

/-- **The logical error rate of a circuit with noise and a decoder is `r`.**  The operations in `set` have no noise.  Without noise, all `D` detectors and
`K` observables are certain: `o`.  With the noise of the model they are `y` with the probability that Born's rule says.  The decoder gets the detectors
that differ from `o`, and `r` is the probability that its answer is not the observables that differ from `o`. -/
def Model.ErrorRate (M : Model) (resting : List ℕ) (n : ℕ) (given : List (List Op)) (circuit : List Noisy) (set : List (ℕ × List Op)) (D K : ℕ)
    (decoder : ℕ → Option ℕ) (V : Values) (r : ℝ) : Prop :=
  ∃ c, (steps given (clean circuit)).map (withSet set) = some c ∧ (after (allOps c)).dets = D ∧ reports circuit = [] ∧ ∃ o : ℕ → Bool,
    (∀ y : Fin (D + K) → Bool, outcomes n c (reports circuit) (PMF.pure 0) y = if ∀ i, y i = o i then 1 else 0) ∧
    let S := placed resting (clean circuit)
    ∀ results, ∑ y : Fin (D + K) → Bool, (if fails decoder D (Nat.ofBits fun i => y i ^^ o i) then
      outcomes n c (reports circuit) ((M.noise V (Placed.sites S) results).map (Placed.all S)) y else 0) = r

/-! ## The sum over all errors -/

/-- How likely it is that together just the outputs `v` are flipped, times a common denominator.  A row is one source of errors: the weight of
"nothing happens", and sets of outputs with their weights. -/
def weight {R : Type*} [CommSemiring R] : List (R × List (ℕ × R)) → ℕ → R
  | [], v => if v = 0 then 1 else 0
  | (q, l) :: T, v => q * weight T v + (l.map fun x => x.2 * weight T (v ^^^ x.1)).sum

/-- The same row with other numbers. -/
def rowMap {R S : Type*} (f : R → S) (r : R × List (ℕ × R)) : S × List (ℕ × S) := (f r.1, r.2.map fun x => (x.1, f x.2))

theorem weight_map {R S : Type*} [CommSemiring R] [CommSemiring S] (f : R →+* S) (T : List (R × List (ℕ × R))) (v : ℕ) :
    f (weight T v) = weight (T.map (rowMap f)) v := by
  induction T generalizing v with
  | nil => simp only [weight, List.map_nil]; split_ifs <;> simp
  | cons r T ih =>
    simp only [weight, List.map_cons, rowMap, map_add, map_mul, ih, map_list_sum, List.map_map, Function.comp_def]

theorem weight_scale {R : Type*} [CommSemiring R] (T : List (R × List (ℕ × R))) (s : R) (v : ℕ) :
    weight (T.map (rowMap (s * ·))) v = s ^ T.length * weight T v := by
  induction T generalizing v with
  | nil => simp [weight]
  | cons r T ih =>
    simp only [weight, List.map_cons, rowMap, List.map_map, Function.comp_def, ih, List.length_cons, pow_succ, mul_add, ← List.sum_map_mul_left]
    congr 1
    · ring
    · congr 1; exact List.map_congr_left fun x _ => by ring

/-- A row of a table with the numbers that its rates are. -/
noncomputable def Fault.row (V : Values) (r : Fault) : ℝ × List (ℕ × ℝ) :=
  (1 - (r.sets.map fun x => x.2.at V).sum, r.sets.map fun x => (x.1, x.2.at V))

/-- The numbers of a row are probabilities. -/
def Fault.Fine (V : Values) (r : Fault) : Prop :=
  (∀ x ∈ r.sets, 0 ≤ x.2.at V) ∧ (r.sets.map fun x => x.2.at V).sum ≤ 1 ∧ (r.sets.map fun x => x.2.at V).sum ≤ r.most.1 / r.most.2

theorem Fault.law_bind {A : Type*} (V : Values) {r : Fault} (h : r.Fine V) (g : ℕ → PMF A) (a : A) :
    ((r.law V).bind g a).toReal = (1 - (r.sets.map fun x => x.2.at V).sum) * (g 0 a).toReal + (r.sets.map fun x => x.2.at V * (g x.1 a).toReal).sum := by
  obtain ⟨h1, h2, h3⟩ := h
  have e : (r.sets.map fun x => (x.1, x.2.at V)).map (·.2) = r.sets.map fun x => x.2.at V := by simp
  have ok : (∀ o ∈ r.sets.map fun x => (x.1, x.2.at V), 0 ≤ o.2) ∧ ((r.sets.map fun x => (x.1, x.2.at V)).map (·.2)).sum ≤ 1 ∧
      ((r.sets.map fun x => (x.1, x.2.at V)).map (·.2)).sum ≤ (r.most.1 / r.most.2 : ℝ) := by
    rw [e]; exact ⟨List.forall_mem_map.2 h1, h2, h3⟩
  rw [Fault.law, atMostOne, dif_pos ok, PMF.bind_map, PMF.bind_apply, tsum_fintype, 
    ENNReal.toReal_sum (by intro i _; exact ENNReal.mul_ne_top (PMF.apply_ne_top _ _) (PMF.apply_ne_top _ _)), Fintype.sum_option]
  simp only [ENNReal.toReal_mul, PMF.ofFintype_apply, Option.elim, Function.comp_apply, e]
  rw [ENNReal.toReal_ofReal (by linarith)]
  congr 1
  have := Fin.sum_univ_fun_getElem r.sets fun x => x.2.at V * (g x.1 a).toReal
  rw [← this]
  refine Fintype.sum_equiv (finCongr (by simp)) _ _ fun i => ?_
  rw [ENNReal.toReal_ofReal]
  · simp
  · exact ok.1 _ (List.getElem_mem _)

theorem odd_bits {N v : ℕ} : odd (bits N v) = fun i : Fin N => v.testBit i := by
  funext i; rw [odd, bits, bit_one]

theorem bits_inj {N v w : ℕ} (hv : v < 2 ^ N) (hw : w < 2 ^ N) (h : bits N v = bits N w) : v = w := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  by_cases hi : i < N
  · have := congrFun (congrArg odd h) ⟨i, hi⟩
    simpa [odd_bits] using this
  · have big : ∀ x < 2 ^ N, x.testBit i = false := fun x hx => Nat.testBit_lt_two_pow (hx.trans_le (Nat.pow_le_pow_right (by decide) (not_lt.1 hi)))
    rw [big v hv, big w hw]

/-- The law of a table is a sum over all errors. -/
theorem total_weight (V : Values) (N : ℕ) {T : List Fault} (fine : ∀ r ∈ T, r.Fine V) (small : ∀ r ∈ T, ∀ x ∈ r.sets, x.1 < 2 ^ N) {v : ℕ}
    (hv : v < 2 ^ N) : (total (T.map fun r => (r.law V).map (bits N)) (bits N v)).toReal = weight (T.map (Fault.row V)) v := by
  induction T generalizing v with
  | nil =>
    simp only [List.map_nil, total_nil, PMF.pure_apply, weight]
    by_cases h : v = 0
    · simp [h]
    · rw [if_neg h, if_neg fun e => h (bits_inj hv (by positivity) (by rw [e, bits_zero]))]; rfl
  | cons r T ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at fine small
    have ih := @ih fine.2 small.2
    have shift : ∀ (Q : PMF (Fin N → ZMod 2)) (a b : Fin N → ZMod 2), (Q.map (a + ·)) b = Q (a + b) := fun Q a b => by
      have twice : ∀ x : Fin N → ZMod 2, a + (a + x) = x := fun x => funext fun i => by
        simp only [Pi.add_apply]; generalize a i = u; generalize x i = w; revert u w; decide
      rw [PMF.map_apply, tsum_eq_single (a + b)]
      · simp [twice]
      · intro x hx; rw [if_neg]; rintro rfl; exact hx (twice x).symm
    rw [List.map_cons, total_cons, plus, PMF.bind_map, Fault.law_bind V fine.1]
    simp only [Function.comp_apply, shift]
    simp only [bits_zero, zero_add, List.map_cons, Fault.row, weight, List.map_map, Function.comp_def]
    rw [ih hv]
    congr 2
    refine List.map_congr_left fun x hx => ?_
    rw [← bits_xor, ih (Nat.xor_lt_two_pow (small.1 x hx) hv), Nat.xor_comm]

theorem chances_weight (V : Values) (N : ℕ) {T : List Fault} (fine : ∀ r ∈ T, r.Fine V) (small : ∀ r ∈ T, ∀ x ∈ r.sets, x.1 < 2 ^ N) {v : ℕ}
    (hv : v < 2 ^ N) : (chances V N T fun i => v.testBit i).toReal = weight (T.map (Fault.row V)) v := by
  rw [← total_weight V N fine small hv, chances_eq, ← odd_bits, PMF.map_apply]
  congr 1
  have inj : ∀ a b : Fin N → ZMod 2, odd a = odd b → a = b := fun a b h => funext fun i => by
    have := congrFun h i
    simp only [odd] at this
    generalize a i = x at this ⊢; generalize b i = y at this ⊢; revert x y; decide
  rw [tsum_eq_single (bits N v)]
  · simp
  · intro a ha; rw [if_neg fun h => ha (inj _ _ h).symm]

/-- All outcomes as numbers. -/
theorem sum_outputs (N : ℕ) (o : ℕ → Bool) (f : ℕ → ℝ) (g : (Fin N → Bool) → ℝ) (h : ∀ v < 2 ^ N, g (fun i => v.testBit i) = f v) :
    ∑ y : Fin N → Bool, (g fun i => y i ^^ o i) = ∑ v ∈ Finset.range (2 ^ N), f v := by
  refine Finset.sum_bij' (fun y _ => Nat.ofBits fun i => y i ^^ o i) (fun v _ i => v.testBit i ^^ o i) (fun y _ => Finset.mem_range.2 (Nat.ofBits_lt_two_pow _))
    (fun _ _ => Finset.mem_univ _) (fun y _ => ?_) (fun v hv => ?_) fun y _ => ?_
  · funext i; simp
  · simp only [Bool.xor_assoc, Bool.xor_self, Bool.xor_false]
    rw [Nat.ofBits_testBit, Nat.mod_eq_of_lt (Finset.mem_range.1 hv)]
  · rw [← h _ (Nat.ofBits_lt_two_pow _)]
    congr 1; funext i; simp

/-- What `Model.Sees` says, for the circuit with these operations. -/
def Model.SeesWith (M : Model) (D : Data) (resting : List ℕ) (n : ℕ) (given : List (List Op)) (circuit : List Noisy) (set : List (ℕ × List Op))
    (T : List Fault) : Prop :=
  ∃ c, (steps given (clean circuit)).map (withSet set) = some c ∧ ∃ o : ℕ → Bool, ∀ N : ℕ,
    (∀ y : Fin N → Bool, outcomes n c (reports circuit) (PMF.pure 0) y = if ∀ i, y i = o i then 1 else 0) ∧
    ∀ V, D.Fits V → let S := placed resting (clean circuit)
      ∀ results (y : Fin N → Bool), outcomes n c (reports circuit) ((M.noise V (Placed.sites S) results).map (Placed.all S)) y =
        (chances (M.values V) N T fun i => y i ^^ o i).toReal

theorem withSet_nil (c : List Step) : withSet [] c = c := by
  simp only [withSet, List.filter_nil, List.flatMap_nil, List.append_nil]
  exact List.zipIdx_map_fst 0 c

theorem Model.Sees.with {M : Model} {D : Data} {resting : List ℕ} {n : ℕ} {given : List (List Op)} {circuit : List Noisy} {T : List Fault}
    (sees : M.Sees D resting n given circuit T) : M.SeesWith D resting n given circuit [] T := by
  obtain ⟨c, hc, h⟩ := sees
  exact ⟨c, by rw [hc, Option.map_some, withSet_nil], h⟩

/-- The table of a circuit with these operations, as `tableOf`. -/
def tableWith (n : ℕ) (given : List (List Op)) (circuit : List Noisy) (set : List (ℕ × List Op)) : Option (List Fault) :=
  ((steps given (clean circuit)).map (withSet set)).bind fun c =>
    let ops := allOps c
    if check (ops.map .op) = none ∧ (∀ op ∈ ops, op.physical n) ∧ (sources circuit).all (·.below n) then
      let l := look (after ops).dets c {}
      some (rowsOf l (reports circuit).length (sources circuit) 0)
    else none

open ScalerCore.Clifford.Frame in
/-- The proof of `outcomes_right`, which does not ask where the operations come from. -/
theorem outcomes_with {n : ℕ} {given : List (List Op)} {circuit : List Noisy} {set : List (ℕ × List Op)} {T : List Fault} (hR : (reports circuit).Nodup)
    (h : tableWith n given circuit set = some T) :
    ∃ c, (steps given (clean circuit)).map (withSet set) = some c ∧ ∃ o : ℕ → Bool, ∀ N : ℕ,
      (∀ y : Fin N → Bool, outcomes n c (reports circuit) (PMF.pure 0) y = if ∀ i, y i = o i then 1 else 0) ∧
      ∀ (V : Values) (y : Fin N → Bool), outcomes n c (reports circuit) (stim V circuit) y = (chances V N T fun i => y i ^^ o i).toReal := by
  unfold tableWith at h
  obtain ⟨c, hc, h⟩ := Option.bind_eq_some_iff.1 h
  refine ⟨c, hc, ?_⟩
  simp only at h
  split_ifs at h with h1
  obtain ⟨h1, h2, h3⟩ := h1
  simp only [Option.some.injEq] at h
  have right := check_sound h1
  have hw := right.wellFormed
  rw [circuitOf_ops] at hw
  obtain ⟨hi, hp⟩ := wellFormed_ideal hw
  obtain ⟨o, ho⟩ := exists_possible h2
  set l := look (after (allOps c)).dets c {} with hl
  set R := reports circuit with hR'
  have key : ∀ (N : ℕ) (E : Errors) (y : Fin N → Bool),
      mean n (withErrors n E 0 c) (zeros n) (fun _ o' => if ∀ i : Fin N, observed R E o' i = y i then 1 else 0) =
      if odd (noted n l R N E) = (fun i => y i ^^ observed R 0 o i) then 1 else 0 := fun N E y => by
    have hd : ideal (withErrors n E 0 c) = allOps c := ideal_withErrors hi E 0
    rw [sampler_law (cert := (allOps c).map .op) h1 (by rw [circuitOf_ops, hd])
      (fun op hop => (withErrors_mem hop).elim (h2 op) id) (o := o) (by rw [hd]; exact ho) fun o' => if ∀ i : Fin N, observed R E o' i = y i then 1 else 0]
    rw [coinsOf_ops]
    have e : ∀ j, outputs (withErrors n E 0 c) j = decide (effect n E 0 l j = 1) := fun j => by
      rw [outputs, flips, ← after_ideal, hd, ← (look_right hi hp E 0 j {}).2, bit_one]
    simp only [sumCoins, List.length_nil, pow_zero, e, funext_iff]
    have e' : (∀ i : Fin N, observed R E (fun j => o j ^^ decide (effect n E 0 l j = 1)) i = y i) ↔
        ∀ i : Fin N, odd (noted n l R N E) i = (y i ^^ observed R 0 o i) :=
      forall_congr' fun i => by
        rw [odd, noted_apply, observed, observed]
        split_ifs with hi
        · simp [eq_comm]
        · show _ ↔ decide (effect n E 0 l (i - R.length) = 1) = _
          generalize decide (effect n E 0 l (i - R.length) = 1) = a; generalize o _ = b; generalize y i = d; revert a b d; decide
    simp only [e']
    split_ifs <;> simp
  have all : ∀ (N : ℕ) (μ : PMF Errors) (y : Fin N → Bool), outcomes n c R μ y =
      (μ.map (fun E => odd (noted n l R N E)) fun i => y i ^^ observed R 0 o i).toReal := fun N μ y => by
    rw [outcomes, ← sum_law]
    refine tsum_congr fun E => ?_
    rw [key]
    split_ifs <;> simp
  refine ⟨observed R 0 o, fun N => ⟨fun y => ?_, fun V y => ?_⟩⟩
  · rw [all, PMF.pure_map, map_zero, PMF.pure_apply]
    have : (fun i => y i ^^ observed R 0 o i) = odd (0 : Fin N → ZMod 2) ↔ ∀ i : Fin N, y i = observed R 0 o i := by
      rw [funext_iff]; exact forall_congr' fun i => by simp [odd]
    simp only [this]
    split_ifs <;> simp
  · rw [all, flipped_law V _ N hR fun s hs => List.all_eq_true.1 h3 s hs, h]

theorem Model.IsNoiseOf.seesWith {M : Model} {D : Data} {resting : List ℕ} {n : ℕ} {given : List (List Op)} {circuit : List Noisy}
    {set : List (ℕ × List Op)} {T : List Fault} (hM : M.IsNoiseOf D resting circuit) (h : tableWith n given circuit set = some T) :
    M.SeesWith D resting n given circuit set T := by
  obtain ⟨c, hc, o, ho⟩ := outcomes_with hM.1.2.2 h
  refine ⟨c, hc, o, fun N => ⟨(ho N).1, fun V hV => ?_⟩⟩
  intro S results y
  rw [← (ho N).2, (hM.2 V hV).2 results]

/-- **The logical error rate is a sum over all sets of outputs** that the errors can flip, and for which the decoder fails. -/
theorem Model.SeesWith.errorRate {M : Model} {D : Data} {resting : List ℕ} {n : ℕ} {given : List (List Op)} {circuit : List Noisy}
    {set : List (ℕ × List Op)} {T : List Fault}
    (sees : M.SeesWith D resting n given circuit set T) {c : List Step} (hc : (steps given (clean circuit)).map (withSet set) = some c) {dets K : ℕ}
    (hD : (after (allOps c)).dets = dets) (none : reports circuit = []) (small : ∀ r ∈ T, ∀ x ∈ r.sets, x.1 < 2 ^ (dets + K)) (decoder : ℕ → Option ℕ)
    {V : Values} (hV : D.Fits V) (fine : ∀ r ∈ T, r.Fine (M.values V)) :
    M.ErrorRate resting n given circuit set dets K decoder V
      (∑ v ∈ Finset.range (2 ^ (dets + K)), if fails decoder dets v then weight (T.map (Fault.row (M.values V))) v else 0) := by
  obtain ⟨c', hc', o, ho⟩ := sees
  obtain rfl : c' = c := Option.some.inj (hc'.symm.trans hc)
  refine ⟨c', hc, hD, none, o, (ho _).1, fun results => ?_⟩
  simp only [(ho (dets + K)).2 V hV results]
  refine sum_outputs (dets + K) o _ (fun y => if fails decoder dets (Nat.ofBits y) then (chances (M.values V) (dets + K) T y).toReal else 0) fun v hv => ?_
  simp only [Nat.ofBits_testBit, Nat.mod_eq_of_lt hv, chances_weight _ _ fine small hv]


/-! ## For all values of a parameter

If every rate is a multiple of `t`, then with `u = t / L` a source of errors with the weights `a₁, a₂, …` picks its set number `j` with the probability
`aⱼ·u`, and none of them with `q + b·u`, where `q = 1 - m·u`.  So the logical error rate is a sum of terms `c·u^k·q^(n-k)` with whole numbers `c`.
One computation with whole numbers finds all of them: for `q = 1` and a large `u`, they are the digits of its result. -/

/-- What names are: `(x, a, b, e)` says that `x = a/b·t^e`. -/
abbrev Terms := List (String × ℕ × ℕ × ℕ)

def Terms.Right (names : Terms) (V : Values) (t : ℝ) : Prop := ∀ x ∈ names, 0 < x.2.2.1 ∧ V.number x.1 = x.2.1 / x.2.2.1 * t ^ x.2.2.2

/-- This rate is `a/b·t^e`. -/
def Rate.term (names : Terms) : Rate → Option (ℕ × ℕ × ℕ)
  | .num n d => some (n, 10 ^ d, 0)
  | .name y => names.lookup y
  | .same a => a.term names
  | .mul r s => (r.term names).bind fun x => (s.term names).map fun y => (x.1 * y.1, x.2.1 * y.2.1, x.2.2 + y.2.2)
  | .div r s => (r.term names).bind fun x => (s.term names).bind fun y =>
      if y.1 ≠ 0 ∧ y.2.2 = 0 then some (x.1 * y.2.1, x.2.1 * y.1, x.2.2) else none
  | _ => none

theorem mem_of_lookup {A : Type*} {l : List (String × A)} {x : String} {a : A} (h : l.lookup x = some a) : (x, a) ∈ l := by
  induction l with
  | nil => simp at h
  | cons y l ih =>
    rw [List.lookup_cons] at h
    split at h
    · rename_i e; simp only [Option.some.injEq] at h; subst h; rw [beq_iff_eq] at e; subst e; exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ (ih h)

theorem Rate.term_right {names : Terms} {V : Values} {t : ℝ} (hn : names.Right V t) {r : Rate} {a b e : ℕ} (h : r.term names = some (a, b, e)) :
    0 < b ∧ r.at V = a / b * t ^ e := by
  induction r generalizing a b e with
  | num n d => simp only [Rate.term, Option.some.injEq, Prod.mk.injEq] at h; obtain ⟨rfl, rfl, rfl⟩ := h; simp [Rate.at]
  | name y => exact hn _ (mem_of_lookup h)
  | same r ih => exact ih h
  | mul r s ihr ihs =>
    simp only [Rate.term, Option.bind_eq_some_iff, Option.map_eq_some_iff, Prod.exists, Prod.mk.injEq] at h
    obtain ⟨a1, b1, e1, h1, a2, b2, e2, h2, rfl, rfl, rfl⟩ := h
    obtain ⟨p1, q1⟩ := ihr h1; obtain ⟨p2, q2⟩ := ihs h2
    refine ⟨Nat.mul_pos p1 p2, ?_⟩
    rw [Rate.at, q1, q2, pow_add]; push_cast; ring
  | div r s ihr ihs =>
    simp only [Rate.term, Option.bind_eq_some_iff, Prod.exists] at h
    obtain ⟨a1, b1, e1, h1, a2, b2, e2, h2, h⟩ := h
    split_ifs at h with h0
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl, rfl⟩ := h; obtain ⟨h0, rfl⟩ := h0
    obtain ⟨p1, q1⟩ := ihr h1; obtain ⟨p2, q2⟩ := ihs h2
    refine ⟨Nat.mul_pos p1 (Nat.pos_of_ne_zero h0), ?_⟩
    have : (a2 : ℝ) ≠ 0 := by exact_mod_cast h0
    have : (b2 : ℝ) ≠ 0 := by exact_mod_cast p2.ne'
    have : (b1 : ℝ) ≠ 0 := by exact_mod_cast p1.ne'
    rw [Rate.at, q1, q2]; push_cast; field_simp
  | _ => simp [Rate.term] at h

/-- The weights of the sets of a source of errors, for `u = t / L`. -/
def setWeights (names : Terms) (L : ℕ) : List (ℕ × Rate) → Option (List (ℕ × ℕ))
  | [] => some []
  | s :: l => (s.2.term names).bind fun x => (setWeights names L l).bind fun l =>
      if x.2.2 = 1 ∧ L % x.2.1 = 0 then some ((s.1, x.1 * (L / x.2.1)) :: l) else none

/-- The table with weights: for every source `b` and the weights of its sets.  Together they are `m`.  For `t ≤ α/β` they are probabilities. -/
def weights (names : Terms) (L m α β : ℕ) : List Fault → Option (List (ℕ × List (ℕ × ℕ)))
  | [] => some []
  | r :: T => (setWeights names L r.sets).bind fun l => (weights names L m α β T).bind fun T =>
      let all := (l.map (·.2)).sum
      if all ≤ m ∧ 0 < r.most.2 ∧ all * α * r.most.2 ≤ r.most.1 * (β * L) then some ((m - all, l) :: T) else none

theorem setWeights_right {names : Terms} {V : Values} {t : ℝ} (hn : names.Right V t) {L : ℕ} (hL : 0 < L) {sets : List (ℕ × Rate)} {l : List (ℕ × ℕ)}
    (h : setWeights names L sets = some l) : (sets.map fun x => (x.1, x.2.at V)) = l.map fun x => (x.1, x.2 * (t / L)) := by
  induction sets generalizing l with
  | nil => simp only [setWeights, Option.some.injEq] at h; subst h; rfl
  | cons s sets ih =>
    simp only [setWeights, Option.bind_eq_some_iff] at h
    obtain ⟨⟨a, b, e⟩, h1, l', h2, h⟩ := h
    split_ifs at h with h0
    simp only [Option.some.injEq] at h; subst h
    obtain ⟨rfl, h0⟩ := h0
    obtain ⟨hb, h3⟩ := Rate.term_right hn h1
    obtain ⟨k, rfl⟩ := Nat.dvd_of_mod_eq_zero h0
    rw [List.map_cons, List.map_cons, ih h2, h3]
    have : (b : ℝ) ≠ 0 := by exact_mod_cast hb.ne'
    have : (k : ℝ) ≠ 0 := by rintro h; simp only [Nat.cast_eq_zero] at h; subst h; simp at hL
    congr 2
    rw [Nat.mul_div_cancel_left _ hb]; push_cast; field_simp

/-- With these weights, all numbers are probabilities, and the rows are those of `weight`. -/
theorem weights_right {names : Terms} {V : Values} {t : ℝ} (hn : names.Right V t) {L m α β : ℕ} (hL : 0 < L) (hβ : 0 < β) (small : m * α ≤ β * L)
    (h0 : 0 ≤ t) (h1 : t ≤ α / β) {T : List Fault} {W : List (ℕ × List (ℕ × ℕ))} (h : weights names L m α β T = some W) :
    (∀ r ∈ T, r.Fine V) ∧ T.map (Fault.row V) = W.map fun r => (1 - m * (t / L) + r.1 * (t / L), r.2.map fun x => (x.1, x.2 * (t / L))) := by
  have hL' : (0 : ℝ) < L := by exact_mod_cast hL
  have hβ' : (0 : ℝ) < β := by exact_mod_cast hβ
  have u0 : 0 ≤ t / L := by positivity
  have u1 : ∀ k : ℕ, k * (t / L) ≤ k * α / (β * L) := fun k => by
    rw [mul_div_assoc]; refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    rw [div_le_div_iff₀ hL' (by positivity)]
    calc t * (β * L) ≤ α / β * (β * L) := by gcongr
      _ = α * L := by field_simp
  induction T generalizing W with
  | nil => simp only [weights, Option.some.injEq] at h; subst h; simp
  | cons r T ih =>
    simp only [weights, Option.bind_eq_some_iff] at h
    obtain ⟨l, h2, W', h3, h⟩ := h
    split_ifs at h with h4
    simp only [Option.some.injEq] at h; subst h
    obtain ⟨h4, h5, h6⟩ := h4
    obtain ⟨i1, i2⟩ := ih h3
    have e := setWeights_right hn hL h2
    have e' : (r.sets.map fun x => x.2.at V) = l.map fun x => (x.2 : ℝ) * (t / L) := by
      have := congrArg (List.map (·.2)) e; simpa [List.map_map, Function.comp_def] using this
    have s : (r.sets.map fun x => x.2.at V).sum = ((l.map (·.2)).sum : ℕ) * (t / L) := by
      rw [e', List.sum_map_mul_right, Nat.cast_list_sum, List.map_map]; rfl
    refine ⟨List.forall_mem_cons.2 ⟨⟨fun x hx => ?_, ?_, ?_⟩, i1⟩, ?_⟩
    · have : x.2.at V ∈ r.sets.map fun x => x.2.at V := List.mem_map.2 ⟨x, hx, rfl⟩
      rw [e'] at this; obtain ⟨y, -, hy⟩ := List.mem_map.1 this
      rw [← hy]; positivity
    · rw [s]; refine (u1 _).trans ((div_le_one (by positivity)).2 ?_)
      exact_mod_cast (Nat.mul_le_mul_right α h4).trans small
    · rw [s]; refine (u1 _).trans ((div_le_div_iff₀ (by positivity) (by exact_mod_cast h5)).2 ?_)
      exact_mod_cast h6
    · rw [List.map_cons, List.map_cons, i2, Fault.row, e, s, Nat.cast_sub h4]
      congr 2; ring

/-! ### Terms as digits -/

theorem ofDigits_cons {R : Type*} [Semiring R] (b : R) (c : ℕ) (l : List ℕ) : Nat.ofDigits b (c :: l) = c + b * Nat.ofDigits b l := rfl

open Polynomial in
theorem coeff_of_eval {B : ℕ} (F : ℕ[X]) (h : ∀ k, F.coeff k < B) (k : ℕ) : F.coeff k = F.eval B / B ^ k % B := by
  induction k generalizing F with
  | zero =>
    have e := congrArg (Polynomial.eval B) (divX_mul_X_add F)
    simp only [eval_add, eval_mul, eval_X, eval_C] at e
    rw [pow_zero, Nat.div_one, ← e, Nat.mul_add_mod', Nat.mod_eq_of_lt (h 0)]
  | succ k ih =>
    have e := congrArg (Polynomial.eval B) (divX_mul_X_add F)
    simp only [eval_add, eval_mul, eval_X, eval_C] at e
    have hB : 0 < B := (Nat.zero_le _).trans_lt (h 0)
    rw [← coeff_divX, ih _ fun k => by rw [coeff_divX]; exact h _, pow_succ', ← Nat.div_div_eq_div_mul, ← e, Nat.add_comm, Nat.add_mul_div_right _ _ hB,
      Nat.div_eq_of_lt (h 0), Nat.zero_add]

open Polynomial in
/-- A polynomial with small coefficients is known by one value: its coefficients are the digits. -/
theorem eval_digits {B : ℕ} {F : ℕ[X]} (h : F.eval 1 < B) {digits : List ℕ} (small : ∀ c ∈ digits, c < B) (e : F.eval B = Nat.ofDigits B digits) :
    F = Nat.ofDigits X digits := by
  have hB : 0 < B := (Nat.zero_le _).trans_lt h
  have h1 : ∀ k, F.coeff k < B := fun k => by
    refine lt_of_le_of_lt ?_ h
    rw [eval_eq_sum_range]
    simp only [one_pow, mul_one]
    by_cases hk : k ∈ Finset.range (F.natDegree + 1)
    · exact Finset.single_le_sum (f := fun i => F.coeff i) (fun _ _ => Nat.zero_le _) hk
    · rw [coeff_eq_zero_of_natDegree_lt (by simpa using hk)]; exact Nat.zero_le _
  have h2 : ∀ k, (Nat.ofDigits (X : ℕ[X]) digits).coeff k < B := by
    clear e
    induction digits with
    | nil => intro k; simpa [Nat.ofDigits] using hB
    | cons c l ih =>
      intro k
      rw [ofDigits_cons, coeff_add]
      cases k with
      | zero => simpa using small c List.mem_cons_self
      | succ k => simpa [coeff_natCast_ite] using ih (fun c hc => small c (List.mem_cons_of_mem _ hc)) k
  have h3 : (Nat.ofDigits (X : ℕ[X]) digits).eval B = Nat.ofDigits B digits := by
    clear e h2 small
    induction digits with
    | nil => simp [Nat.ofDigits]
    | cons c l ih => rw [ofDigits_cons, ofDigits_cons, eval_add, eval_mul, eval_X, ih]; simp
  ext k
  rw [coeff_of_eval F h1, coeff_of_eval _ h2, h3, e]

/-- `Σ c·u^k·q^(n-k)` for the digits `c`, where `k` begins with 0. -/
def errorTerms (u q : ℝ) : ℕ → List ℕ → ℝ
  | _, [] => 0
  | n, c :: l => c * q ^ n + u * errorTerms u q (n - 1) l

theorem errorTerms_eq {u q : ℝ} (hq : q ≠ 0) {n : ℕ} {l : List ℕ} (h : l.length ≤ n + 1) : errorTerms u q n l = q ^ n * Nat.ofDigits (u / q) l := by
  induction l generalizing n with
  | nil => simp [errorTerms, Nat.ofDigits]
  | cons c l ih =>
    rw [errorTerms, ofDigits_cons]
    cases n with
    | zero =>
      have : l = [] := List.length_eq_zero_iff.1 (by simpa using h)
      subst this; simp [errorTerms, Nat.ofDigits]
    | succ n =>
      rw [Nat.add_sub_cancel, ih (by simpa using h)]; field_simp; ring

/-- The rows of `weight` for `q = 1` and `u = B`. -/
def rowsAt (B : ℕ) (W : List (ℕ × List (ℕ × ℕ))) : List (ℕ × List (ℕ × ℕ)) := W.map fun r => (1 + r.1 * B, r.2.map fun x => (x.1, x.2 * B))

/-- The sum over all sets of outputs for which the decoder fails. -/
def failSum (fail : ℕ → Bool) (N : ℕ) (T : List (ℕ × List (ℕ × ℕ))) : ℕ := ((List.range N).map fun v => if fail v then weight T v else 0).sum

open Polynomial in
theorem failSum_right {fail : ℕ → Bool} {N B : ℕ} {W : List (ℕ × List (ℕ × ℕ))} {digits : List ℕ} (h : failSum fail N (rowsAt 1 W) < B)
    (small : ∀ c ∈ digits, c < B) (e : failSum fail N (rowsAt B W) = Nat.ofDigits B digits) (short : digits.length ≤ W.length + 1) {u q : ℝ} (hq : q ≠ 0) :
    ∑ v ∈ Finset.range N, (if fail v then weight (W.map fun r => (q + r.1 * u, r.2.map fun x => (x.1, x.2 * u))) v else 0) = errorTerms u q W.length digits := by
  let P : List (ℕ[X] × List (ℕ × ℕ[X])) := W.map fun r => (1 + (r.1 : ℕ[X]) * X, r.2.map fun x => (x.1, (x.2 : ℕ[X]) * X))
  let F : ℕ[X] := ((List.range N).map fun v => if fail v then weight P v else 0).sum
  have at' : ∀ b : ℕ, F.eval b = failSum fail N (rowsAt b W) := fun b => by
    have := map_list_sum (evalRingHom b) ((List.range N).map fun v => if fail v then weight P v else 0)
    rw [coe_evalRingHom] at this
    rw [this, failSum, List.map_map]
    congr 1
    refine List.map_congr_left fun v _ => ?_
    rw [Function.comp_apply, apply_ite (eval b), eval_zero, ← coe_evalRingHom, weight_map]
    simp [P, rowsAt, rowMap, Function.comp_def]
  have d := eval_digits (F := F) (by rw [show (1 : ℕ) = ((1 : ℕ) : ℕ) from rfl, at']; exact h) small (by rw [at', e])
  rw [errorTerms_eq hq short]
  let φ : ℕ[X] →+* ℝ := eval₂RingHom (Nat.castRingHom ℝ) (u / q)
  have f : φ F = Nat.ofDigits (u / q) digits := by
    rw [d]
    clear d e small h short
    induction digits with
    | nil => simp [Nat.ofDigits]
    | cons c l ih => rw [ofDigits_cons, ofDigits_cons, map_add, map_mul, ih]; simp [φ]
  have one : ∀ v, q ^ W.length * φ (weight P v) = weight (W.map fun r => (q + r.1 * u, r.2.map fun x => (x.1, x.2 * u))) v := fun v => by
    rw [weight_map, show W.length = (P.map (rowMap φ)).length by simp [P], ← weight_scale]
    congr 1
    simp only [P, List.map_map]
    refine List.map_congr_left fun r _ => ?_
    simp only [Function.comp_apply, rowMap, List.map_map, Prod.mk.injEq]
    refine ⟨by simp [φ]; field_simp, List.map_congr_left fun x _ => ?_⟩
    simp only [Function.comp_apply, Prod.mk.injEq, true_and]
    simp [φ]; field_simp
  rw [← f, map_list_sum, List.map_map, ← List.sum_map_mul_left, ← List.sum_toFinset _ List.nodup_range, List.toFinset_range]
  refine Finset.sum_congr rfl fun v _ => ?_
  rw [Function.comp_apply, apply_ite φ, map_zero, mul_ite, mul_zero, one]

/-! ## The decoder as a table -/

/-- What a decoder answers, if `l` is the list of its answers.  The number `2^32` says that it has none. -/
def fromList (l : List (ℕ × ℕ)) (s : ℕ) : Option ℕ := ((l.find? (Nat.beq s ·.1)).map (·.2)).bind fun a => if a = 4294967296 then none else some a

theorem answer_right {decoder : ℕ → Option ℕ} {l : List (ℕ × ℕ)} (h : ∀ r ∈ l, decoder r.1 = if r.2 = 4294967296 then none else some r.2) {s : ℕ}
    (hs : (l.find? (Nat.beq s ·.1)).isSome = true) : decoder s = fromList l s := by
  obtain ⟨r, hr⟩ := Option.isSome_iff_exists.1 hs
  have e : s = r.1 := Nat.eq_of_beq_eq_true (by simpa using List.find?_some hr)
  rw [fromList, hr, e, h r (List.mem_of_find?_eq_some hr)]; rfl

/-- What Lean computes for the logical error rate.  `l` are the answers of the decoder for all syndromes. -/
def rateIs (given : List (List Op)) (circuit : List Noisy) (set : List (ℕ × List Op)) (T : List Fault) (D K : ℕ) (names : Terms) (L m α β : ℕ) (W : List (ℕ × List (ℕ × ℕ)))
    (l : List (ℕ × ℕ)) (B : ℕ) (digits : List ℕ) : Bool :=
  decide (((steps given (clean circuit)).map (withSet set)).map (fun c => (after (allOps c)).dets) = some D) && (reports circuit).isEmpty &&
  T.all (fun r => r.sets.all fun x => decide (x.1 < 2 ^ (D + K))) && decide (0 < L ∧ 0 < β ∧ m * α < β * L) &&
  decide (weights names L m α β T = some W) && (List.range (2 ^ D)).all (fun s => (l.find? (Nat.beq s ·.1)).isSome) &&
  decide (digits.length ≤ W.length + 1) && digits.all (fun c => decide (c < B)) &&
  decide (failSum (fails (fromList l) D) (2 ^ (D + K)) (rowsAt 1 W) < B) &&
  decide (failSum (fails (fromList l) D) (2 ^ (D + K)) (rowsAt B W) = Nat.ofDigits B digits)

/-- **The logical error rate for all values of a parameter.**  Here `u = t/L` and `q = 1 - m·u`, and `digits` are the numbers `c` in `Σ c·u^k·q^(n-k)`. -/
theorem Model.SeesWith.rate {M : Model} {data : Data} {resting : List ℕ} {n : ℕ} {given : List (List Op)} {circuit : List Noisy}
    {set : List (ℕ × List Op)} {T : List Fault} (sees : M.SeesWith data resting n given circuit set T) {D K : ℕ} {decoder : ℕ → Option ℕ} {l : List (ℕ × ℕ)}
    (runs : ∀ r ∈ l, decoder r.1 = if r.2 = 4294967296 then none else some r.2) {names : Terms} {L m α β : ℕ} {W : List (ℕ × List (ℕ × ℕ))} {B : ℕ}
    {digits : List ℕ} (is : rateIs given circuit set T D K names L m α β W l B digits = true) {V : Values} (hV : data.Fits V) {t : ℝ}
    (hn : names.Right (M.values V) t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) :
    M.ErrorRate resting n given circuit set D K decoder V (errorTerms (t / L) (1 - m * (t / L)) W.length digits) := by
  simp only [rateIs, Bool.and_eq_true, decide_eq_true_eq, List.isEmpty_iff, List.all_eq_true, List.mem_range] at is
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨i1, i2⟩, i3⟩, hL, hβ, i4⟩, i5⟩, i6⟩, i7⟩, i8⟩, i9⟩, i10⟩ := is
  obtain ⟨c, hc, hD⟩ := Option.map_eq_some_iff.1 i1
  obtain ⟨fine, rows⟩ := weights_right hn hL hβ i4.le h0 h1 i5
  have hL' : (0 : ℝ) < L := by exact_mod_cast hL
  have hβ' : (0 : ℝ) < β := by exact_mod_cast hβ
  have hq : (1 : ℝ) - m * (t / L) ≠ 0 := by
    refine (sub_pos.2 ?_).ne'
    calc m * (t / L) ≤ m * (α / β / L) := by gcongr
      _ = m * α / (β * L) := by field_simp
      _ < 1 := (div_lt_one (by positivity)).2 (by exact_mod_cast i4)
  rw [← failSum_right i9 i8 i10 i7 hq, ← rows]
  have same : ∀ v ∈ Finset.range (2 ^ (D + K)), fails (fromList l) D v = fails decoder D v := fun v _ => by
    rw [fails, fails, answer_right runs (i6 _ (Nat.mod_lt _ (by positivity)))]
  have := sees.errorRate hc hD i2 i3 decoder hV fine
  convert this using 1
  exact Finset.sum_congr rfl fun v hv => by rw [same v hv]

/-! ## Case by case -/

/-- **All cases.**  In each one, every source of errors has picked one of its sets, the number says which one, and 0 is nothing.  Then: the outputs that are
flipped, and the product of the weights. -/
def allCases {R : Type*} [CommSemiring R] : List (R × List (ℕ × R)) → List (List ℕ × ℕ × R)
  | [] => [([], 0, 1)]
  | (q, l) :: T => (allCases T).map (fun c => (0 :: c.1, c.2.1, q * c.2.2)) ++
      l.zipIdx.flatMap fun x => (allCases T).map fun c => ((x.2 + 1) :: c.1, c.2.1 ^^^ x.1.1, x.1.2 * c.2.2)

/-- `weight` is the sum over the cases in which just these outputs are flipped. -/
theorem weight_cases {R : Type*} [CommSemiring R] (T : List (R × List (ℕ × R))) (v : ℕ) :
    weight T v = ((allCases T).map fun c => if c.2.1 = v then c.2.2 else 0).sum := by
  induction T generalizing v with
  | nil => simp [weight, allCases, eq_comm]
  | cons r T ih =>
    have one (a : R) (w : ℕ) : a * weight T (v ^^^ w) = ((allCases T).map fun c => if c.2.1 ^^^ w = v then a * c.2.2 else 0).sum := by
      rw [ih, ← List.sum_map_mul_left]
      congr 1
      refine List.map_congr_left fun c _ => ?_
      have : c.2.1 = v ^^^ w ↔ c.2.1 ^^^ w = v :=
        ⟨fun h => by rw [h, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero], fun h => by rw [← h, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]⟩
      simp only [this, mul_ite, mul_zero]
    obtain ⟨q, l⟩ := r
    rw [weight, allCases, List.map_append, List.sum_append]
    congr 1
    · have := one q 0
      simpa [List.map_map, Function.comp_def] using this
    · simp only [one]
      rw [List.map_flatMap, List.flatMap_def, List.sum_flatten, List.map_map]
      conv_lhs => rw [← List.zipIdx_map_fst 0 l, List.map_map]
      simp only [Function.comp_def, List.map_map]

/-- What a decoder does in one case: which set every source has picked, the outputs that are flipped, the product of the weights, the answer of the decoder
(`2^32` if it has none), and whether it fails. -/
def judged (D : ℕ) (l : List (ℕ × ℕ)) (W : List (ℕ × List (ℕ × ℕ))) : List (List ℕ × ℕ × ℕ × ℕ × Bool) :=
  (allCases (W.map fun r => (1, r.2))).map fun c =>
    (c.1, c.2.1, c.2.2, (fromList l (c.2.1 % 2 ^ D)).getD 4294967296, fails (fromList l) D c.2.1)
end LogicalQ.Noise
