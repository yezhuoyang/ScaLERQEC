import LogicalQ.DecisionRates
import LogicalQ.EveryRate
import Mathlib.Algebra.Polynomial.Roots
/-!
# A rate for every `p`: from the program to one sum with `p` as a variable

At each place in a table one of the errors `(v, s)` happens with the probability `s·x`, and flips the bits of `v`.  `meanOf U x f v` is the mean of `f` for the bits that are flipped at last, if
those of `v` are flipped at the beginning.  It is a polynomial in `x`.

The kernel compares the errors of a program with a table once, for `p = 1/β`.  Then the probability of an event is `meanOf` for every real `p ≤ 1/β` (`Straight.Fits.every`): two polynomials that
are the same for `p = 1/β, 1/(β+1), …` are the same.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb ScalerCore ScalerCore.Clifford
open LerProof (Factors.Test sameLaw)

/-- The mean of `f` over all errors: at each place at most one of the errors `(v, s)` happens, with the probability `s·x`. -/
def meanOf {R : Type*} [CommRing R] : Shares → R → (ℕ → R) → ℕ → R
  | [], _, f, v => f v
  | l :: U, x, f, v => (1 - (l.map fun a => (a.2 : R)).sum * x) * meanOf U x f v + x * (l.map fun a => a.2 * meanOf U x f (v ^^^ a.1)).sum

theorem meanOf_map {R R' : Type*} [CommRing R] [CommRing R'] (φ : R →+* R') (x : R) (f : ℕ → R) : ∀ (U : Shares) (v : ℕ), φ (meanOf U x f v) = meanOf U (φ x) (fun v => φ (f v)) v
  | [], v => rfl
  | l :: U, v => by
    simp only [meanOf, map_add, map_mul, map_sub, map_one, map_natCast, meanOf_map φ x f U, map_list_sum, List.map_map, Function.comp_def]

/-- `meanOf` is a polynomial. -/
theorem meanOf_polynomial (f : ℕ → ℝ) : ∀ (U : Shares) (v : ℕ), ∃ P : Polynomial ℝ, ∀ x, meanOf U x f v = P.eval x
  | [], v => ⟨.C (f v), fun x => by simp [meanOf]⟩
  | l :: U, v => by
    choose P hP using meanOf_polynomial f U
    have sum : ∀ x, (l.map fun a => Polynomial.C (a.2 : ℝ) * P (v ^^^ a.1)).sum.eval x = (l.map fun a => (a.2 : ℝ) * (P (v ^^^ a.1)).eval x).sum := fun x => by
      clear hP
      induction l with
      | nil => simp
      | cons a l ih => simp only [List.map_cons, List.sum_cons, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C, ih]
    refine ⟨(1 - .C (l.map fun a => (a.2 : ℝ)).sum * .X) * P v + .X * (l.map fun a => .C (a.2 : ℝ) * P (v ^^^ a.1)).sum, fun x => ?_⟩
    simp only [meanOf, hP, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_sub, Polynomial.eval_one, Polynomial.eval_C, Polynomial.eval_X, sum]

/-- **Two tables that give the same for `x = u/β, u/(β+1), …` give the same for every `x`.** -/
theorem meanOf_same {U W : Shares} {f : ℕ → ℝ} {v : ℕ} {u : ℝ} (hu : u ≠ 0) {β : ℕ} (hβ : 0 < β) (h : ∀ b : ℕ, β ≤ b → meanOf U (u / b) f v = meanOf W (u / b) f v) (x : ℝ) : meanOf U x f v = meanOf W x f v := by
  obtain ⟨P, hP⟩ := meanOf_polynomial f U v
  obtain ⟨Q, hQ⟩ := meanOf_polynomial f W v
  have many : (Set.range fun i : ℕ => u / ((β + i : ℕ) : ℝ)).Infinite := Set.infinite_range_of_injective fun i j e => by
    have hi : ((β + i : ℕ) : ℝ) ≠ 0 := by exact_mod_cast (by omega : β + i ≠ 0)
    have hj : ((β + j : ℕ) : ℝ) ≠ 0 := by exact_mod_cast (by omega : β + j ≠ 0)
    have e : u / ((β + i : ℕ) : ℝ) = u / ((β + j : ℕ) : ℝ) := e
    rw [div_eq_div_iff hi hj] at e
    have := mul_left_cancel₀ hu e
    have : β + j = β + i := by exact_mod_cast this
    omega
  have e : P = Q := Polynomial.eq_of_infinite_eval_eq P Q (many.mono (by
    rintro _ ⟨i, rfl⟩
    show P.eval _ = Q.eval _
    rw [← hP, ← hQ]
    exact h _ (Nat.le_add_right _ _)))
  rw [hP, hQ, e]

/-- The mean of `f` as a sum over all sets of bits, each with its `weight` -/
theorem sum_weight {R : Type*} [CommRing R] {N : ℕ} (x : R) (f : ℕ → R) {U : Shares} (small : ∀ r ∈ U, ∀ a ∈ r, a.1 < 2 ^ N) {v : ℕ} (hv : v < 2 ^ N) :
    ∑ w ∈ Finset.range (2 ^ N), f w * weight (U.map fun r => (1 - (r.map fun a => a.2 * x).sum, r.map fun a => (a.1, a.2 * x))) (w ^^^ v) = meanOf U x f v := by
  induction U generalizing v with
  | nil =>
    have zero : ∀ w : ℕ, w ^^^ v = 0 ↔ w = v := fun w =>
      ⟨fun h => by rw [← Nat.xor_zero w, ← Nat.xor_self v, ← Nat.xor_assoc, h, Nat.zero_xor], fun h => by rw [h, Nat.xor_self]⟩
    simp only [List.map_nil, weight, zero, mul_ite, mul_one, mul_zero, meanOf]
    rw [Finset.sum_ite_eq' _ _ f, if_pos (Finset.mem_range.2 hv)]
  | cons l U ih =>
    replace ih := fun {v : ℕ} (hv : v < 2 ^ N) => ih (List.forall_mem_cons.1 small).2 hv
    replace small := (List.forall_mem_cons.1 small).1
    simp only [List.map_cons, weight, meanOf, List.map_map, Function.comp_def, mul_add, Finset.sum_add_distrib]
    congr 1
    · rw [← ih hv, Finset.mul_sum]
      refine Finset.sum_congr rfl fun w _ => ?_
      rw [List.sum_map_mul_right]; ring
    · induction l with
      | nil => simp
      | cons a l ih' =>
        simp only [List.mem_cons, forall_eq_or_imp] at small
        simp only [List.map_cons, List.sum_cons, mul_add, Finset.sum_add_distrib, ih' small.2]
        congr 1
        rw [← ih (Nat.xor_lt_two_pow hv small.1), Finset.mul_sum, Finset.mul_sum]
        exact Finset.sum_congr rfl fun w _ => by rw [Nat.xor_assoc]; ring

/-- The circuit of a table has the law of the table. -/
theorem asCircuit_meanOf {den D K : ℕ} {U : Shares} (small : ∀ r ∈ U, ∀ a ∈ r, a.1 < 2 ^ (D + K)) (g : ℕ → ℕ → ℚ) :
    (asCircuit den D K U).expect g = meanOf U (1 / den : ℚ) (fun v => g (v % 2 ^ D) (v / 2 ^ D)) 0 := by
  rw [asCircuit_expect small, ← sum_weight (1 / (den : ℚ)) _ small (Nat.two_pow_pos _)]
  simp only [Nat.xor_zero, Shares.rows, mul_one_div]

/-- **The probability of an event for every `p`**: the kernel has compared the errors with the table `U` for `p = 1/β`, and `t` is any real number up to there. -/
theorem Model.told_every {M : Model} {data : Data} {resting : List ℕ} {n : ℕ} {start : Start} {given : List (List Op)} {circuit : List Noisy} {Ps : List Product} {A : Asked} {names : Terms} {L m β : ℕ} {U : Shares}
    (hM : M.IsNoiseOf data resting circuit) (same : A.sameAs n start given circuit Ps names L m 1 β (L * β) (asCircuit (L * β) A.bits.length A.parts.length U) = true)
    (small : ∀ r ∈ U, ∀ a ∈ r, a.1 < 2 ^ (A.bits.length + A.parts.length)) (quiet : ∀ c, steps given (clean circuit) = some c → A.Quiet n start c Ps)
    {V : Values} (hV : data.Fits V) {t : ℝ} (hn : names.Right (M.values V) t) (h0 : 0 ≤ t) (h1 : t ≤ 1 / β) (φ : ℕ → ℕ → Bool) {s : Sign} {q : ℝ}
    (value : s.Holds (meanOf U (t / L) (fun v => if A.reads φ v then 1 else 0) 0) q) : M.Ends resting n start given circuit V Ps (A.tells φ) s q := by
  have every := fun b (h : β ≤ b) => Asked.sameAs_every (a := 1) (b := b) (d := L * b) same one_pos (by omega)
  unfold Asked.sameAs at same every
  cases table : A.table n start given circuit Ps with
  | none => simp [table] at same
  | some T =>
    cases shares : sharesOf T (A.bits.length + A.parts.length) names L m 1 β with
    | none => simp [table, shares] at same
    | some W =>
      have shares' := shares
      unfold sharesOf at shares'
      split_ifs at shares' with ok
      obtain ⟨smallT, hL, hβ, most⟩ := ok
      obtain ⟨W', hW, rfl⟩ := Option.map_eq_some_iff.1 shares'
      have L0 : (L : ℝ) ≠ 0 := by exact_mod_cast hL.ne'
      obtain ⟨fine, rows⟩ := weights_right hn hL hβ most h0 (by simpa using h1) hW
      -- the first number of a row is the rest
      have rows' : T.map (Fault.row (M.values V)) = (W'.map (·.2)).map fun r => (1 - (r.map fun a => (a.2 : ℝ) * (t / L)).sum, r.map fun a => (a.1, (a.2 : ℝ) * (t / L))) := by
        have := congrArg (List.map fun r : ℝ × List (ℕ × ℝ) => (1 - (r.2.map (·.2)).sum, r.2)) rows
        simpa only [List.map_map, Function.comp_def, Fault.row] using this
      have smallW : ∀ r ∈ W'.map (·.2), ∀ a ∈ r, a.1 < 2 ^ (A.bits.length + A.parts.length) := by
        have sets := congrArg (List.map fun r : ℝ × List (ℕ × ℝ) => r.2.map (·.1)) rows
        simp only [List.map_map, Function.comp_def, Fault.row] at sets
        intro r hr x hx
        obtain ⟨r', hr', rfl⟩ := List.mem_map.1 hr
        have : r'.2.map (·.1) ∈ T.map fun r => r.sets.map (·.1) := by rw [sets]; exact List.mem_map.2 ⟨r', hr', rfl⟩
        obtain ⟨u, hu, e⟩ := List.mem_map.1 this
        have : x.1 ∈ u.sets.map (·.1) := by rw [e]; exact List.mem_map_of_mem hx
        obtain ⟨y, hy, e⟩ := List.mem_map.1 this
        exact e ▸ smallT u hu y hy
      refine Model.ends_told hM table quiet smallT φ hV fine ((congrArg (s.Holds · q) ?_).mp value)
      rw [rows']
      have all := sum_weight (t / (L : ℝ)) (fun v => if A.reads φ v then (1 : ℝ) else 0) smallW (Nat.two_pow_pos _)
      simp only [Nat.xor_zero, ite_mul, one_mul, zero_mul] at all
      rw [all]
      -- the same for `p = 1/b`, in the kernel's numbers
      rw [show t / (L : ℝ) = t * (1 / L) by ring]
      refine (meanOf_same (u := 1 / (L : ℝ)) (by positivity) hβ (fun b hb => ?_) _).symm
      have b0 : 0 < b := hβ.trans_le hb
      have again := sharesOf_every (a := 1) (b := b) one_pos (by omega) shares
      simp only [mul_one, Prod.mk.eta, List.map_id'] at again
      have := every b hb (Nat.mul_pos hL b0)
      simp only [table, again, mul_one, Option.bind_some, Option.elim_some, Bool.and_eq_true, decide_eq_true_eq] at this
      have same := LerProof.Circuit.expect_same this.2 fun d x => if φ d x then 1 else 0
      rw [show (asCircuit (L * β) A.bits.length A.parts.length U).scaled 1 (L * b) = asCircuit (L * b) A.bits.length A.parts.length U by
        simp [asCircuit, LerProof.Circuit.scaled, LerProof.Syndromes.louder, List.map_map, Function.comp_def]] at same
      rw [asCircuit_meanOf smallW, asCircuit_meanOf small] at same
      have same := congrArg (Rat.castHom ℝ) same
      rw [meanOf_map, meanOf_map] at same
      have x : (Rat.castHom ℝ) (1 / ((L * b : ℕ) : ℚ)) = 1 / L / b := by simp; ring
      have g : (fun v => (Rat.castHom ℝ) (if φ (v % 2 ^ A.bits.length) (v / 2 ^ A.bits.length) = true then 1 else 0)) = fun v => if A.reads φ v = true then (1 : ℝ) else 0 := by
        funext v; unfold Asked.reads; split_ifs <;> simp
      rw [x, g] at same
      exact same

/-- **The same for one way through a program** with a table that the kernel has compared for `p = 1/β` -/
theorem Straight.Fits.every {a : Straight} {S : Setting} {data : Data} {start : SignSums} {k : ℕ} {x : List Bool} {Ps : List Product} {A : Asked} {names : Terms} {L m β : ℕ} {U : Shares}
    (T : a.Fits S data start k x Ps A names L m 1 β (L * β) (asCircuit (L * β) A.bits.length A.parts.length U)) (rows : ∀ r ∈ U, ∀ a ∈ r, a.1 < 2 ^ (A.bits.length + A.parts.length)) (minus : A.minus = [])
    (hP : ∀ P ∈ Ps, ∀ a ∈ P, a.qubit < S.qubits) {V : Values} (hV : data.Fits V) {t : ℝ} (hn : names.Right (S.noise.values V) t) (h0 : 0 ≤ t) (h1 : t ≤ 1 / β) {tests : List Factors.Test}
    (small : within (A.bits.length + A.parts.length) tests = true) {φ : (ℕ → Bool) → List Bool → Prop}
    (is : ∀ r : ℕ → Bool, (∀ m < S.start.length, r m = (S.start.map (·.2)).getD m false) → ∀ v, φ r v ↔ tests.all (holdsFor (A.bit r v)) = true)
    {ψ : Clifford.State} (hψ : S.start.Of S.qubits ψ) :
    (Deciding.ends a).chance S.noise V S.resting S.qubits S.start ψ Ps φ = meanOf U (t / L) (fun v => if tests.all (·.at_ v) then 1 else 0) 0 := by
  have both := fun (s : Sign) (q : ℝ) => Model.told_every (s := s) (q := q) (Model.fits_right T.noise) T.same rows
    (fun c hc => by
      obtain rfl := Option.some.inj ((a.is).symm.trans hc)
      have same := T.same
      unfold Asked.sameAs at same
      cases table : A.table S.qubits (start.at k x) a.given a.circuit Ps with
      | none => simp [table] at same
      | some T' => exact Asked.known_right table hc T.known) hV hn h0 h1 (allHold A.bits.length tests)
  have e : (fun v => if A.reads (allHold A.bits.length tests) v = true then (1 : ℝ) else 0) = fun v => if tests.all (·.at_ v) = true then 1 else 0 := by
    funext v; unfold Asked.reads allHold; simp only [Nat.mod_add_div]
  rw [T.begins, e] at both
  obtain ⟨c, hc, -, lower⟩ := both .ge _ le_rfl
  obtain ⟨c', hc', -, upper⟩ := both .le _ le_rfl
  obtain rfl := Option.some.inj ((a.is).symm.trans hc)
  obtain rfl := Option.some.inj ((a.is).symm.trans hc')
  rw [Deciding.chance_congr (R := .ends a) T.right (χ := A.tells (allHold A.bits.length tests)) fun r hr v => (is r hr v).trans (tells_both minus small r v).symm, Deciding.chance_ends hP _ []]
  exact le_antisymm (upper ψ hψ []) (lower ψ hψ [])
end LogicalQ.Noise
