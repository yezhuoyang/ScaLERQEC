import LogicalQ.Weights
import Mathlib.Algebra.Polynomial.AlgebraMap
import Mathlib.Algebra.Polynomial.Inductions
import Mathlib.Algebra.Polynomial.Coeff
/-!
# One number tells a whole curve

A rate with noise at `n` places is a polynomial in `p` with whole numbers `N₀, N₁, …`:

    ℙ[E] = Σ_k N_k · x^k · (1 − m·x)^(n − k)          x = p/L

The kernel does not have to find the numbers one after the other.  It adds up the event once, with a large number `B` instead of the odds `x/(1 − m·x)`, and the result is `Σ_k N_k·B^k`.  If all `N_k`
are smaller than `B`, they are its digits in base `B`.  And `N_k ≤ (n choose k)·m^k`, because this is the coefficient of all events together.

| theorem | says |
|---|---|
| `digit` | the digits of the value at `B` are the coefficients, also if only the last `M + 1` digits are known |
| `weight_curve` | the probability of any event of a table is such a polynomial, for all `x` |
| `curve_lower`, `curve_upper` | `Σ_{k ≤ M} N_k·x^k·(1 − m·x)^(n − k) ≤ ℙ[E] ≤ the same + (n choose M + 1)·(m·x)^(M + 1)` |

So one check by the kernel is about all `p`, and a value of `p` is put in at the end.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Digits
open Polynomial Finset Noise

/-! ## The digits of a value are the coefficients -/

/-- Digit `k` of `N` in base `B` -/
def digitOf (B N k : ℕ) : ℕ := N / B ^ k % B

theorem digit_self {P : ℕ[X]} {B k : ℕ} (small : ∀ i ≤ k, P.coeff i < B) : digitOf B (P.eval B) k = P.coeff k := by
  have split (P : ℕ[X]) : P.eval B = P.coeff 0 + B * P.divX.eval B := by
    conv_lhs => rw [← P.divX_mul_X_add]
    simp only [eval_add, eval_mul, eval_X, eval_C]; ring
  induction k generalizing P with
  | zero => rw [digitOf, pow_zero, Nat.div_one, split, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (small 0 le_rfl)]
  | succ k ih =>
    have pos : 0 < B := (Nat.zero_le _).trans_lt (small 0 (Nat.zero_le _))
    rw [digitOf, pow_succ', ← Nat.div_div_eq_div_mul, split, Nat.add_mul_div_left _ _ pos, Nat.div_eq_of_lt (small 0 (Nat.zero_le _)), zero_add, ← coeff_divX]
    exact ih fun i hi => by rw [coeff_divX]; exact small _ (Nat.succ_le_succ hi)

/-- **The digits are the coefficients**, if the value at `B` is known up to multiples of `B ^ (M + 1)`. -/
theorem digit {P : ℕ[X]} {B M N : ℕ} (small : ∀ k ≤ M, P.coeff k < B) (is : N % B ^ (M + 1) = P.eval B % B ^ (M + 1)) {k : ℕ} (hk : k ≤ M) : digitOf B N k = P.coeff k := by
  have cut (N : ℕ) : N % B ^ (M + 1) / B ^ k % B = digitOf B N k := by
    rw [show B ^ (M + 1) = B ^ k * B ^ (M + 1 - k) by rw [← pow_add]; congr 1; omega, Nat.mod_mul_right_div_self,
      Nat.mod_mod_of_dvd _ (dvd_pow_self B (by omega)), digitOf]
  rw [← cut, is, cut, digit_self fun i hi => small i (hi.trans hk)]

/-! ## A polynomial at `x`, with the odds `x/q` -/

/-- `q^n · P(x/q) = Σ_k N_k · x^k · q^(n − k)` -/
theorem scaled {P : ℕ[X]} {n : ℕ} (deg : P.natDegree ≤ n) {x q : ℝ} (hq : q ≠ 0) : q ^ n * aeval (x / q) P = ∑ k ∈ range (n + 1), P.coeff k * x ^ k * q ^ (n - k) := by
  rw [aeval_eq_sum_range' (Nat.lt_succ_of_le deg), mul_sum]
  refine sum_congr rfl fun k hk => ?_
  have : q ^ n = q ^ k * q ^ (n - k) := by rw [← pow_add, Nat.add_sub_cancel' (Nat.lt_succ_iff.1 (mem_range.1 hk))]
  rw [nsmul_eq_mul, div_pow, this]; field_simp

/-- What is left of all events: more than `M` errors at `n` places -/
theorem tail {n M : ℕ} {a : ℝ} (a0 : 0 ≤ a) (a1 : a ≤ 1) : ∑ k ∈ (range (n + 1)).filter (M < ·), (n.choose k : ℝ) * a ^ k * (1 - a) ^ (n - k) ≤ n.choose (M + 1) * a ^ (M + 1) := by
  have b0 : 0 ≤ 1 - a := sub_nonneg.2 a1
  by_cases h : M + 1 ≤ n
  swap
  · rw [filter_false_of_mem fun k hk => by have := mem_range.1 hk; omega, sum_empty]; positivity
  -- each of these sets has M + 1 of its places
  have each : ∀ k ∈ (range (n + 1)).filter (M < ·), (n.choose k : ℝ) * a ^ k * (1 - a) ^ (n - k) ≤
      n.choose (M + 1) * a ^ (M + 1) * ((n - (M + 1)).choose (k - (M + 1)) * a ^ (k - (M + 1)) * (1 - a) ^ ((n - (M + 1)) - (k - (M + 1)))) := fun k hk => by
    obtain ⟨h1, h2⟩ := mem_filter.1 hk
    have h1 := mem_range.1 h1
    have less : n.choose k ≤ n.choose (M + 1) * (n - (M + 1)).choose (k - (M + 1)) := by
      rw [← Nat.choose_mul (Nat.succ_le_of_lt h2)]; exact Nat.le_mul_of_pos_right _ (Nat.choose_pos (by omega))
    have less : (n.choose k : ℝ) ≤ n.choose (M + 1) * (n - (M + 1)).choose (k - (M + 1)) := by exact_mod_cast less
    have : a ^ k = a ^ (M + 1) * a ^ (k - (M + 1)) := by rw [← pow_add]; congr 1; omega
    rw [this, show n - k = n - (M + 1) - (k - (M + 1)) by omega]
    calc _ ≤ (n.choose (M + 1) * (n - (M + 1)).choose (k - (M + 1)) : ℝ) * (a ^ (M + 1) * a ^ (k - (M + 1))) * (1 - a) ^ (n - (M + 1) - (k - (M + 1))) := by gcongr
      _ = _ := by ring
  refine (sum_le_sum each).trans ?_
  rw [← mul_sum]
  refine mul_le_of_le_one_right (by positivity) ?_
  have all := add_pow a (1 - a) (n - (M + 1))
  rw [add_sub_cancel, one_pow] at all
  refine (le_of_eq (sum_nbij' (fun k => k - (M + 1)) (fun k => k + (M + 1)) ?_ ?_ ?_ ?_ ?_)).trans all.ge
  · intro k hk; obtain ⟨h1, h2⟩ := mem_filter.1 hk; have h1 := mem_range.1 h1; exact mem_range.2 (show k - (M + 1) < n - (M + 1) + 1 by omega)
  · intro k hk; have := mem_range.1 hk; exact mem_filter.2 ⟨mem_range.2 (show k + (M + 1) < n + 1 by omega), show M < k + (M + 1) by omega⟩
  · intro k hk; obtain ⟨h1, h2⟩ := mem_filter.1 hk; exact Nat.sub_add_cancel h2
  · intro k _; exact Nat.add_sub_cancel ..
  · intro k _; dsimp only; ring

/-- The first `M + 1` terms with the coefficients `c`: `Σ_{k ≤ M} c_k·x^k·(1 − m·x)^(n − k)` -/
noncomputable def first (n m M : ℕ) (c : ℕ → ℕ) (x : ℝ) : ℝ := ∑ k ∈ range (M + 1), c k * x ^ k * (1 - m * x) ^ (n - k)

section ends
variable {P : ℕ[X]} {n m M : ℕ} {x : ℝ} {c : ℕ → ℕ}

/-- `P` has no more than all events together. -/
structure Under (P : ℕ[X]) (n m : ℕ) : Prop where
  coeff_le : ∀ k, P.coeff k ≤ n.choose k * m ^ k

theorem Under.degree (h : Under P n m) : P.natDegree ≤ n := natDegree_le_iff_coeff_eq_zero.2 fun k hk => by
  have := h.coeff_le k; rwa [Nat.choose_eq_zero_of_lt hk, zero_mul, Nat.le_zero] at this

/-- Two parts of a program with errors at different places -/
theorem Under.mul {Q : ℕ[X]} {n' : ℕ} (h : Under P n m) (h' : Under Q n' m) : Under (P * Q) (n + n') m where
  coeff_le k := by
    have both : (n + n').choose k = ∑ ij ∈ antidiagonal k, n.choose ij.1 * n'.choose ij.2 := by
      have := congrArg (coeff · k) (pow_add (1 + X : ℕ[X]) n n')
      simpa only [coeff_mul, coeff_one_add_X_pow, Nat.cast_id] using this
    rw [coeff_mul, both, sum_mul]
    refine sum_le_sum fun ij hij => (Nat.mul_le_mul (h.coeff_le ij.1) (h'.coeff_le ij.2)).trans (le_of_eq ?_)
    rw [← mem_antidiagonal.1 hij, pow_add]; ring

/-- **The lower end for all `x`** -/
theorem curve_lower (h : Under P n m) (is : ∀ k ≤ M, c k = P.coeff k) (x0 : 0 ≤ x) (x1 : m * x < 1) : first n m M c x ≤ (1 - m * x) ^ n * aeval (x / (1 - m * x)) P := by
  have q0 : 0 < 1 - m * x := sub_pos.2 x1
  rw [scaled h.degree q0.ne', first]
  rcases le_total M n with le | le
  · rw [sum_congr rfl fun k hk => by rw [is k (Nat.lt_succ_iff.1 (mem_range.1 hk))]]
    exact sum_le_sum_of_subset_of_nonneg (range_subset_range.2 (by omega)) fun k _ _ => by positivity
  · rw [sum_congr rfl fun k hk => by rw [is k (Nat.lt_succ_iff.1 (mem_range.1 hk))]]
    refine le_of_eq (sum_subset (range_subset_range.2 (by omega)) fun k _ hk => ?_).symm
    rw [coeff_eq_zero_of_natDegree_lt (h.degree.trans_lt (by simpa using hk))]; simp

/-- **The upper end for all `x`** -/
theorem curve_upper (h : Under P n m) (is : ∀ k ≤ M, c k = P.coeff k) (x0 : 0 ≤ x) (x1 : m * x < 1) :
    (1 - m * x) ^ n * aeval (x / (1 - m * x)) P ≤ first n m M c x + n.choose (M + 1) * (m * x) ^ (M + 1) := by
  have q0 : 0 < 1 - m * x := sub_pos.2 x1
  rw [scaled h.degree q0.ne', first, ← sum_filter_add_sum_filter_not (range (n + 1)) (M < ·), add_comm]
  refine add_le_add ?_ (le_trans (sum_le_sum fun k _ => ?_) (tail (by positivity) x1.le))
  · rw [sum_congr rfl fun k hk => by rw [← is k (not_lt.1 (mem_filter.1 hk).2)]]
    exact sum_le_sum_of_subset_of_nonneg (fun k hk => mem_range.2 (Nat.lt_succ_of_le (not_lt.1 (mem_filter.1 hk).2))) fun k _ _ => by positivity
  · have : (P.coeff k : ℝ) ≤ n.choose k * m ^ k := by exact_mod_cast h.coeff_le k
    rw [mul_pow, ← mul_assoc]; gcongr
end ends

/-! ## Every event of a table is such a polynomial -/

theorem weight_map {R S : Type*} [CommSemiring R] [CommSemiring S] (f : R →+* S) (T : List (R × List (ℕ × R))) (v : ℕ) :
    f (weight T v) = weight (T.map fun r => (f r.1, r.2.map fun x => (x.1, f x.2))) v := by
  induction T generalizing v with
  | nil => simp only [weight, List.map_nil]; split_ifs <;> simp
  | cons r T ih => simp only [weight, List.map_cons, List.map_map, Function.comp_def, map_add, map_mul, map_list_sum, ih]

theorem weight_scale {R : Type*} [CommSemiring R] (q : R) (T : List (R × List (ℕ × R))) (v : ℕ) :
    weight (T.map fun r => (q * r.1, r.2.map fun x => (x.1, q * x.2))) v = q ^ T.length * weight T v := by
  induction T generalizing v with
  | nil => simp [weight]
  | cons r T ih =>
    simp only [weight, List.map_cons, List.map_map, Function.comp_def, ih, List.length_cons, mul_add, ← List.sum_map_mul_left]
    congr 1
    · ring
    · exact congrArg _ (List.map_congr_left fun x _ => by ring)

/-- The rows of a table with `x` for one share: nothing happens with `1 + b·x`, and each error with `k·x`. -/
def rowsAt {R : Type*} [CommSemiring R] (x : R) (W : List (ℕ × List (ℕ × ℕ))) : List (R × List (ℕ × R)) := W.map fun r => (1 + r.1 * x, r.2.map fun a => (a.1, a.2 * x))

/-- The event `v ∈ S` as a polynomial -/
noncomputable def polyOf (W : List (ℕ × List (ℕ × ℕ))) (S : Finset ℕ) : ℕ[X] := ∑ v ∈ S, weight (rowsAt X W) v

/-- **What the kernel adds up** is its value at `B`. -/
theorem polyOf_eval (W : List (ℕ × List (ℕ × ℕ))) (S : Finset ℕ) (B : ℕ) : (polyOf W S).eval B = ∑ v ∈ S, weight (rowsAt B W) v := by
  rw [polyOf, eval_finset_sum]
  refine sum_congr rfl fun v _ => ?_
  have := weight_map (evalRingHom B) (rowsAt X W) v
  simpa [rowsAt, List.map_map, Function.comp_def] using this

/-- **The probability for all `x`**: with `1 − m·x + b·x` for nothing, and `k·x` for each error -/
theorem weight_curve (W : List (ℕ × List (ℕ × ℕ))) (S : Finset ℕ) {x q : ℝ} (hq : q ≠ 0) :
    ∑ v ∈ S, weight (W.map fun r => (q + r.1 * x, r.2.map fun a => (a.1, a.2 * x))) v = q ^ W.length * aeval (x / q) (polyOf W S) := by
  rw [polyOf, map_sum, mul_sum]
  refine sum_congr rfl fun v _ => ?_
  have := weight_map (aeval (R := ℕ) (x / q)).toRingHom (rowsAt X W) v
  simp only [AlgHom.toRingHom_eq_coe, RingHom.coe_coe] at this
  have long := weight_scale q ((rowsAt (X : ℕ[X]) W).map fun r => (aeval (x / q) r.1, r.2.map fun a => (a.1, aeval (x / q) a.2))) v
  rw [show ((rowsAt (X : ℕ[X]) W).map fun r => (aeval (x / q) r.1, r.2.map fun a => (a.1, aeval (x / q) a.2))).length = W.length by simp [rowsAt]] at long
  rw [this, ← long]
  congr 1
  simp only [rowsAt, List.map_map, Function.comp_def, map_add, map_one, map_mul, map_natCast, aeval_X]
  refine List.map_congr_left fun r _ => Prod.ext ?_ (List.map_congr_left fun a _ => Prod.ext rfl ?_) <;> field_simp

theorem coeff_list_sum (l : List ℕ[X]) (k : ℕ) : l.sum.coeff k = (l.map (·.coeff k)).sum := by
  induction l with
  | nil => simp
  | cons a l ih => simp [ih]

/-- All events together: `(1 + m·X)^n` -/
theorem polyOf_under {W : List (ℕ × List (ℕ × ℕ))} {m : ℕ} (full : ∀ r ∈ W, r.1 + (r.2.map (·.2)).sum = m) (S : Finset ℕ) : Under (polyOf W S) W.length m := by
  have main : ∀ (W : List (ℕ × List (ℕ × ℕ))), (∀ r ∈ W, r.1 + (r.2.map (·.2)).sum = m) → ∀ (S : Finset ℕ) (k : ℕ), (∑ v ∈ S, weight (rowsAt (X : ℕ[X]) W) v).coeff k ≤ W.length.choose k * m ^ k := by
    intro W
    induction W with
    | nil =>
      intro _ S k
      simp only [rowsAt, List.map_nil, weight, sum_ite_eq', List.length_nil]
      split_ifs <;> cases k <;> simp [coeff_one]
    | cons r W ih =>
      intro full S k
      obtain ⟨all, full⟩ := List.forall_mem_cons.1 full
      have ih := ih full
      have moved (e : ℕ) : ∑ v ∈ S, weight (rowsAt (X : ℕ[X]) W) (v ^^^ e) = ∑ v ∈ S.image (· ^^^ e), weight (rowsAt X W) v :=
        (sum_image fun a _ b _ h => by simpa [Nat.xor_assoc] using congrArg (· ^^^ e) h).symm
      have swap (l : List (ℕ × ℕ)) : ∑ v ∈ S, (l.map fun a => ((a.2 : ℕ[X]) * X) * weight (rowsAt (X : ℕ[X]) W) (v ^^^ a.1)).sum =
          (l.map fun a => ((a.2 : ℕ[X]) * X) * ∑ v ∈ S.image (· ^^^ a.1), weight (rowsAt X W) v).sum := by
        induction l with
        | nil => simp
        | cons a l ih => simp only [List.map_cons, List.sum_cons, sum_add_distrib, ih, ← moved, mul_sum]
      have step : ∑ v ∈ S, weight (rowsAt (X : ℕ[X]) (r :: W)) v = (∑ v ∈ S, weight (rowsAt (X : ℕ[X]) W) v) + ((r.1 : ℕ[X]) * X * ∑ v ∈ S, weight (rowsAt (X : ℕ[X]) W) v +
          (r.2.map fun a => ((a.2 : ℕ[X]) * X) * ∑ v ∈ S.image (· ^^^ a.1), weight (rowsAt X W) v).sum) := by
        rw [← swap]
        simp only [rowsAt, List.map_cons, weight, List.map_map, Function.comp_def, sum_add_distrib, ← mul_sum]
        ring
      rw [step, coeff_add, coeff_add, coeff_list_sum, List.map_map]
      cases k with
      | zero =>
        have zero (a : ℕ) (Q : ℕ[X]) : ((a : ℕ[X]) * X * Q).coeff 0 = 0 := by simp
        have h := ih S 0
        have : (r.2.map ((·.coeff 0) ∘ fun a => ((a.2 : ℕ[X]) * X) * ∑ v ∈ S.image (· ^^^ a.1), weight (rowsAt X W) v)).sum = 0 :=
          List.sum_eq_zero fun y hy => by obtain ⟨a, -, rfl⟩ := List.mem_map.1 hy; exact zero _ _
        rw [zero, this]; simpa using h
      | succ k =>
        have shift (a : ℕ) (Q : ℕ[X]) : ((a : ℕ[X]) * X * Q).coeff (k + 1) = a * Q.coeff k := by
          rw [mul_assoc, ← C_eq_natCast, coeff_C_mul, coeff_X_mul, Nat.cast_id]
        have each : (r.2.map ((·.coeff (k + 1)) ∘ fun a => ((a.2 : ℕ[X]) * X) * ∑ v ∈ S.image (· ^^^ a.1), weight (rowsAt X W) v)).sum ≤ (r.2.map (·.2)).sum * (W.length.choose k * m ^ k) := by
          rw [← List.sum_map_mul_right]
          exact List.sum_le_sum fun a _ => by simp only [Function.comp_def, shift]; exact Nat.mul_le_mul_left _ (ih _ k)
        rw [shift, List.length_cons, Nat.choose_succ_succ]
        have a := ih S (k + 1); have b := Nat.mul_le_mul_left r.1 (ih S k)
        calc _ ≤ W.length.choose (k + 1) * m ^ (k + 1) + (r.1 * (W.length.choose k * m ^ k) + (r.2.map (·.2)).sum * (W.length.choose k * m ^ k)) := add_le_add a (add_le_add b each)
          _ = _ := by rw [← add_mul, all]; ring
  exact ⟨main W full S⟩

/-- **One check, one curve.**  `N` is what the kernel adds up for the event `v ∈ S`, with `B` for one share, up to multiples of `B ^ (M + 1)`.  Then for all `x` the digits of `N` give both ends of the
probability of the event, and they are less than `(n choose M + 1)·(m·x)^(M + 1)` apart. -/
theorem curve {W : List (ℕ × List (ℕ × ℕ))} {S : Finset ℕ} {m M B N : ℕ} (full : ∀ r ∈ W, r.1 + (r.2.map (·.2)).sum = m) (wide : ∀ k ≤ M, W.length.choose k * m ^ k < B)
    (is : N % B ^ (M + 1) = (∑ v ∈ S, weight (rowsAt B W) v) % B ^ (M + 1)) {x : ℝ} (x0 : 0 ≤ x) (x1 : m * x < 1) :
    let rate := ∑ v ∈ S, weight (W.map fun r => (1 - m * x + r.1 * x, r.2.map fun a => (a.1, a.2 * x))) v
    first W.length m M (digitOf B N) x ≤ rate ∧ rate ≤ first W.length m M (digitOf B N) x + W.length.choose (M + 1) * (m * x) ^ (M + 1) := by
  have under := polyOf_under full S
  have same : ∀ k ≤ M, digitOf B N k = (polyOf W S).coeff k := fun k hk => digit (fun i hi => (under.coeff_le i).trans_lt (wide i hi)) (by rw [is, polyOf_eval]) hk
  intro rate
  have : rate = _ := weight_curve W S (x := x) (q := 1 - m * x) (sub_pos.2 x1).ne'
  rw [this]
  exact ⟨curve_lower under same x0 x1, curve_upper under same x0 x1⟩

/-! ### The repetition code with three qubits

Each qubit flips with `p`, and two or three flips change the majority.  With 10 for the odds the four cases add up to `3·10² + 1·10³ = 1300`, and the digits say `ℙ = 3·p²·(1 − p) + p³`. -/

private def three : List (ℕ × List (ℕ × ℕ)) := [(0, [(1, 1)]), (0, [(2, 1)]), (0, [(4, 1)])]
#guard ([3, 5, 6, 7].map (weight (rowsAt 10 three))).sum = 1300
#guard (List.range 4).map (digitOf 10 1300) = [0, 0, 3, 1]
example {p : ℝ} (p0 : 0 ≤ p) (p1 : p < 1) : ∑ v ∈ {3, 5, 6, 7}, weight (three.map fun r => (1 - 1 * p + r.1 * p, r.2.map fun a => (a.1, a.2 * p))) v = 3 * p ^ 2 * (1 - p) + p ^ 3 := by
  obtain ⟨low, high⟩ := curve (W := three) (S := {3, 5, 6, 7}) (m := 1) (M := 3) (B := 10) (N := 1300) (by decide) (by decide) (by decide +kernel) p0 (by simpa using p1)
  rw [show digitOf 10 1300 = fun k => 1300 / 10 ^ k % 10 from rfl] at low high
  simp only [first, three, sum_range_succ, range_zero, sum_empty, List.length_cons, List.length_nil, Nat.choose] at low high ⊢
  norm_num at low high ⊢
  linarith
end LogicalQ.Digits
