import LogicalQ.AsCircuit
import LogicalQ.Digits
import LogicalQ.Together
/-!
# One theorem for the whole curve

Noise has a probability `p`, and an event about the errors happens with the probability `f p`.  In a file about a circuit this `f` is a long sum, and a proof with numbers is about one value of `p`.
Here is the form of `f` for all `p` together:

    f p = ℙ[no error] · (N₀ + N₁·p + N₂·p² + …),     and no N_k is negative.

`N_k` counts the ways to have the event with `k` errors.  Two rules follow, and they are the whole method:

* **lower end** (`Curve.lower`): with the first numbers `N₀, …, N_M`, or smaller ones, the sum is a lower end for every `p ≤ p₀`;
* **upper end** (`Curve.upper`): one more term `K·p^(M + 1)`, where `K` is large enough for **one** upper end at `p₀`, from any other proof.  Then it is large enough for every `p ≤ p₀`.

So a rare event at `p = 10⁻⁶` costs nothing more than the same event at `p₀`.

## How to use it

1. Show that the rate is a curve.  There are two ways:
   * `Curve.of_places`: a list `W` of places.  Each has errors with the probabilities `k·x`, where `x` is the unit of the noise, such as `p/15`.  The places can have **different rates**
     (`p/10`, `p`, `2·p`, `5·p` in the same circuit), and the event is any `E : ℕ → Bool` about what the errors flip, so it can ask a decoder.  `likely_eq` says that `likely` is this probability.
   * `Curve.of_poly`: a polynomial with natural numbers, `(1 − m·p)^n · P(p/(1 − m·p))`, as `Digits.weight_curve` has it for one rate at all places.  Its coefficients can come from lists of
     failing sets, too: `Curve.lower` needs only lower ends for them.
2. Find the first numbers.  For places, `counts_of_mod` reads them from one number: the same sum with `x = −B`, where `B` is large.
3. Take an upper end at `p₀` that is proved already, and choose `K`.
4. `Curve.lower` and `Curve.upper` are the theorem, with `p ≤ p₀` as a premise.  A published value of `p` is then one line.

| name | says |
|---|---|
| `Curve` | `f x = Q x · Σ N_k·(o x)^k` for `0 ≤ x ≤ x₀`, with `N_k ≥ 0` |
| `Curve.lower`, `Curve.upper` | both ends for all `x ≤ x₀` |
| `Curve.of_places`, `Curve.of_poly` | where such an `f` comes from |
| `Curve.of_errors`, `same_as`, `shared_as` | the same for `ℙ` with the noise `same` or `shared` of the other files |
| `likely`, `likely_eq` | the probability of an event for places with several rates |
| `noError`, `counts` | the probability of no error, and the numbers `N_k` for such places |
| `counts_of_mod` | the first numbers from one check by the kernel |
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.Curves
open Finset

/-! ## The rules -/

/-- **`f` is `Q` times a series without negative coefficients.**  `Q x` is the probability of no error, and the series is one in `o x`: this is `x`, or the odds `x/(1 − m·x)`. -/
structure Curve (f Q o : ℝ → ℝ) (N : ℕ → ℝ) (x₀ : ℝ) : Prop where
  coeff_nonneg : ∀ k, 0 ≤ N k
  none_nonneg : ∀ x, 0 ≤ x → x ≤ x₀ → 0 ≤ Q x
  odds_nonneg : ∀ x, 0 ≤ x → x ≤ x₀ → 0 ≤ o x
  odds_le : ∀ x, 0 ≤ x → x ≤ x₀ → o x ≤ o x₀
  series : ∀ x, 0 ≤ x → x ≤ x₀ → ∃ h, HasSum (fun k => N k * o x ^ k) h ∧ f x = Q x * h

namespace Curve
variable {f Q o : ℝ → ℝ} {N : ℕ → ℝ} {x₀ x : ℝ}

/-- **The lower end, for every `x ≤ x₀`**: the first `m` terms, with the numbers `N_k` or smaller ones -/
theorem lower (h : Curve f Q o N x₀) {m : ℕ} {c : ℕ → ℝ} (le : ∀ k < m, c k ≤ N k) (x0 : 0 ≤ x) (x1 : x ≤ x₀) :
    Q x * ∑ k ∈ range m, c k * o x ^ k ≤ f x := by
  obtain ⟨y, sum, is⟩ := h.series x x0 x1
  have o0 := h.odds_nonneg x x0 x1
  rw [is]
  refine mul_le_mul_of_nonneg_left ?_ (h.none_nonneg x x0 x1)
  calc _ ≤ ∑ k ∈ range m, N k * o x ^ k := sum_le_sum fun k hk => mul_le_mul_of_nonneg_right (le k (mem_range.1 hk)) (pow_nonneg o0 k)
    _ ≤ y := sum_le_hasSum _ (fun k _ => mul_nonneg (h.coeff_nonneg k) (pow_nonneg o0 k)) sum

/-- **The upper end, for every `x ≤ x₀`**, from one upper end at `x₀`: the first `m` terms with the numbers `N_k` or larger ones, and `K·(o x)^m` for all others -/
theorem upper (h : Curve f Q o N x₀) {m : ℕ} {c d : ℕ → ℝ} {K : ℝ} (le : ∀ k < m, c k ≤ N k) (ge : ∀ k < m, N k ≤ d k) (some : 0 < Q x₀) (odds : 0 < o x₀)
    (one : f x₀ ≤ Q x₀ * (∑ k ∈ range m, c k * o x₀ ^ k + K * o x₀ ^ m)) (x0 : 0 ≤ x) (x1 : x ≤ x₀) :
    f x ≤ Q x * (∑ k ∈ range m, d k * o x ^ k + K * o x ^ m) := by
  obtain ⟨y, sum, is⟩ := h.series x x0 x1
  obtain ⟨y₀, sum₀, is₀⟩ := h.series x₀ (x0.trans x1) le_rfl
  have o0 := h.odds_nonneg x x0 x1
  rw [is]
  refine mul_le_mul_of_nonneg_left ?_ (h.none_nonneg x x0 x1)
  rw [is₀] at one
  have one := le_of_mul_le_mul_left one some
  -- all terms from `m` on
  have rest := (hasSum_nat_add_iff' m).2 sum
  have rest₀ := ((hasSum_nat_add_iff' m).2 sum₀).mul_left ((o x / o x₀) ^ m)
  have ratio : 0 ≤ o x / o x₀ := div_nonneg o0 odds.le
  have small : o x / o x₀ ≤ 1 := (div_le_one odds).2 (h.odds_le x x0 x1)
  have back : o x / o x₀ * o x₀ = o x := div_mul_cancel₀ _ odds.ne'
  have less := hasSum_le (fun k => show N (k + m) * o x ^ (k + m) ≤ (o x / o x₀) ^ m * (N (k + m) * o x₀ ^ (k + m)) by
    have : o x ^ (k + m) ≤ (o x / o x₀) ^ m * o x₀ ^ (k + m) := by
      rw [pow_add, pow_add]
      calc o x ^ k * o x ^ m ≤ o x₀ ^ k * o x ^ m := by gcongr; exact h.odds_le x x0 x1
        _ = o x₀ ^ k * (o x / o x₀ * o x₀) ^ m := by rw [back]
        _ = _ := by rw [mul_pow]; ring
    calc _ ≤ N (k + m) * ((o x / o x₀) ^ m * o x₀ ^ (k + m)) := mul_le_mul_of_nonneg_left this (h.coeff_nonneg _)
      _ = _ := by ring) rest rest₀
  have first : ∑ k ∈ range m, c k * o x₀ ^ k ≤ ∑ k ∈ range m, N k * o x₀ ^ k := sum_le_sum fun k hk => mul_le_mul_of_nonneg_right (le k (mem_range.1 hk)) (by positivity)
  have second : ∑ k ∈ range m, N k * o x ^ k ≤ ∑ k ∈ range m, d k * o x ^ k := sum_le_sum fun k hk => mul_le_mul_of_nonneg_right (ge k (mem_range.1 hk)) (pow_nonneg o0 k)
  have tail : (o x / o x₀) ^ m * (y₀ - ∑ k ∈ range m, N k * o x₀ ^ k) ≤ K * o x ^ m := by
    calc _ ≤ (o x / o x₀) ^ m * (K * o x₀ ^ m) := mul_le_mul_of_nonneg_left (by linarith) (pow_nonneg ratio m)
      _ = K * (o x / o x₀ * o x₀) ^ m := by rw [mul_pow]; ring
      _ = _ := by rw [back]
  linarith

/-- The same curve for a smaller range -/
theorem mono (h : Curve f Q o N x₀) (x1 : x ≤ x₀) (up : ∀ y, 0 ≤ y → y ≤ x → o y ≤ o x) : Curve f Q o N x where
  coeff_nonneg := h.coeff_nonneg
  none_nonneg y y0 y1 := h.none_nonneg y y0 (y1.trans x1)
  odds_nonneg y y0 y1 := h.odds_nonneg y y0 (y1.trans x1)
  odds_le := up
  series y y0 y1 := h.series y y0 (y1.trans x1)

/-- One of two events that exclude each other -/
theorem add {f' : ℝ → ℝ} {N' : ℕ → ℝ} (h : Curve f Q o N x₀) (h' : Curve f' Q o N' x₀) : Curve (fun x => f x + f' x) Q o (fun k => N k + N' k) x₀ where
  coeff_nonneg k := add_nonneg (h.coeff_nonneg k) (h'.coeff_nonneg k)
  none_nonneg := h.none_nonneg
  odds_nonneg := h.odds_nonneg
  odds_le := h.odds_le
  series x x0 x1 := by
    obtain ⟨y, sum, is⟩ := h.series x x0 x1
    obtain ⟨y', sum', is'⟩ := h'.series x x0 x1
    exact ⟨y + y', by simpa only [add_mul] using sum.add sum', by rw [is, is', mul_add]⟩

/-- **A polynomial with natural numbers**, for places that have all the same rate: `N_k` is the number of ways with `k` errors out of `n`, as in `Digits`. -/
theorem of_poly {P : Polynomial ℕ} {n m : ℕ} (deg : P.natDegree ≤ n) (x1 : m * x₀ < 1) :
    Curve (fun x => (1 - m * x) ^ n * Polynomial.aeval (x / (1 - m * x)) P) (fun x => (1 - m * x) ^ n) (fun x => x / (1 - m * x)) (fun k => P.coeff k) x₀ := by
  have pos {x : ℝ} (h : x ≤ x₀) : 0 < 1 - m * x := sub_pos.2 (lt_of_le_of_lt (mul_le_mul_of_nonneg_left h (Nat.cast_nonneg m)) x1)
  refine ⟨fun k => Nat.cast_nonneg _, fun x _ h => (pow_pos (pos h) n).le, fun x x0 h => div_nonneg x0 (pos h).le, fun x x0 h => ?_, fun x _ _ => ⟨_, ?_, rfl⟩⟩
  · rw [div_le_div_iff₀ (pos h) (pos le_rfl)]; nlinarith
  · rw [Polynomial.aeval_eq_sum_range' (Nat.lt_succ_of_le deg)]
    simp only [nsmul_eq_mul]
    refine hasSum_sum_of_ne_finset_zero fun k hk => ?_
    rw [Polynomial.coeff_eq_zero_of_natDegree_lt (deg.trans_lt (by simpa using hk))]; simp
end Curve

/-! ## Places with several rates

A place is a list of errors `(v, k)`: the error flips `v`, and it has the probability `k·x`. -/

/-- One of the errors at this place happens with the probability `rate c · x`. -/
def rate (c : List (ℕ × ℕ)) : ℕ := (c.map (·.2)).sum
/-- **How likely the event `E` is** for what the errors at these places flip, together with `v` -/
def likely {R : Type*} [CommRing R] (E : ℕ → Bool) (x : R) : Shares → ℕ → R
  | [], v => if E v then 1 else 0
  | c :: W, v => likely E x W v + x * (c.map fun a => (a.2 : R) * (likely E x W (v ^^^ a.1) - likely E x W v)).sum
/-- **How likely it is that no place has an error**, if a place has one with the probability `κ·x`.  Here `κ c` is at least `rate c`: what is more is an error that flips nothing. -/
def noError {R : Type*} [CommRing R] (κ : List (ℕ × ℕ) → ℕ) (x : R) (W : Shares) : R := (W.map fun c => 1 - (κ c : R) * x).prod
/-- The coefficients of `x·f/(1 − κ·x)` -/
def later (κ : ℕ) (f : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | k + 1 => κ * later κ f k + f k
/-- **The numbers `N_k`**: the coefficients of `ℙ[ E ] / ℙ[ no error ]` -/
def counts (E : ℕ → Bool) (κ : List (ℕ × ℕ) → ℕ) : Shares → ℕ → ℕ → ℕ
  | [], v, k => if k = 0 ∧ E v then 1 else 0
  | c :: W, v, k => counts E κ W v k + later (κ c) (fun j => (κ c - rate c) * counts E κ W v j + (c.map fun a => a.2 * counts E κ W (v ^^^ a.1) j).sum) k

variable {E : ℕ → Bool} {κ : List (ℕ × ℕ) → ℕ}

private theorem shares_sum {R : Type*} [CommRing R] (A : R) (F : ℕ → R) : ∀ c : List (ℕ × ℕ),
    (c.map fun a => (a.2 : R) * (F a.1 - A)).sum = (c.map fun a => (a.2 : R) * F a.1).sum - rate c * A
  | [] => by simp [rate]
  | a :: c => by
    simp only [List.map_cons, List.sum_cons, shares_sum A F c, rate]; push_cast; ring

/-- **What `likely` is**: for places with the probabilities `k·x`, it is `ℙ[ E ]`. -/
theorem likely_eq {N : ℕ} {W : Shares} (low : ∀ c ∈ W, ∀ a ∈ c, a.1 < 2 ^ N) (E : ℕ → Bool) (x : ℝ) : likely E x W 0 = ℙ (W.map (times x)) fun T => E T.flips = true := by
  have small : ∀ l ∈ W.map (times x), ∀ a ∈ l, a.1 < 2 ^ N := fun l hl a ha => by
    obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hl
    obtain ⟨b, hb, rfl⟩ := List.mem_map.1 ha
    exact low c hc b hb
  have main : ∀ (W : Shares), (∀ c ∈ W, ∀ a ∈ c, a.1 < 2 ^ N) → ∀ u, likely E x W u = ∑ v ∈ range (2 ^ N), (if E (u ^^^ v) then 1 else 0) * weight (rowsFor (W.map (times x))) v := by
    intro W
    induction W with
    | nil =>
      intro _ u
      simp only [likely, rowsFor, List.map_nil, weight, mul_ite, mul_one, mul_zero]
      rw [sum_ite_eq' _ 0, if_pos (mem_range.2 (by positivity)), Nat.xor_zero]
    | cons c W ih =>
      intro low u
      obtain ⟨here, low⟩ := List.forall_mem_cons.1 low
      have ih := ih low
      have moved : ∀ a ∈ c, ∑ v ∈ range (2 ^ N), (if E (u ^^^ v) then 1 else 0) * weight (rowsFor (W.map (times x))) (v ^^^ a.1) = likely E x W (u ^^^ a.1) := fun a ha => by
        rw [sum_xor (here a ha) (fun v => if E (u ^^^ v) then 1 else 0), ih]
        simp only [Nat.xor_assoc]
      have errors : (c.map fun a => (a.2 * x) * likely E x W (u ^^^ a.1)).sum =
          ∑ v ∈ range (2 ^ N), (c.map fun a => (if E (u ^^^ v) then 1 else 0) * ((a.2 * x) * weight (rowsFor (W.map (times x))) (v ^^^ a.1))).sum := by
        rw [sum_lists]
        refine congrArg _ (List.map_congr_left fun a ha => ?_)
        rw [← moved a ha, mul_sum]
        exact sum_congr rfl fun v _ => by ring
      have share : ((times x c).map (·.2)).sum = rate c * x := by
        rw [rate, Nat.cast_list_sum, ← List.sum_map_mul_right]; simp [times, List.map_map, Function.comp_def]
      have right : likely E x (c :: W) u = (1 - rate c * x) * likely E x W u + (c.map fun a => (a.2 * x) * likely E x W (u ^^^ a.1)).sum := by
        rw [likely, shares_sum (likely E x W u) fun a => likely E x W (u ^^^ a),
          show (c.map fun a => ((a.2 : ℝ) * x) * likely E x W (u ^^^ a.1)).sum = x * (c.map fun a => (a.2 : ℝ) * likely E x W (u ^^^ a.1)).sum by
            rw [← List.sum_map_mul_left]; exact congrArg _ (List.map_congr_left fun a _ => by ring)]
        ring
      rw [right, errors, ih u, mul_sum, ← sum_add_distrib]
      refine sum_congr rfl fun v _ => ?_
      show _ = _ * ((1 - ((times x c).map (·.2)).sum) * weight (rowsFor (W.map (times x))) v + ((times x c).map fun a => a.2 * weight (rowsFor (W.map (times x))) (v ^^^ a.1)).sum)
      rw [share, mul_add, ← List.sum_map_mul_left]
      simp only [times, List.map_map, Function.comp_def]
      ring
  rw [main W low, prob_flips small]
  simp

/-! ### The numbers `N_k` are not large -/

theorem later_le {κ r : ℕ} {f : ℕ → ℕ} (h : ∀ j, f j ≤ κ * r ^ j) : ∀ k, later κ f k + r ^ k ≤ (r + κ) ^ k
  | 0 => by simp [later]
  | k + 1 => by
    have ih := later_le h k
    calc later κ f (k + 1) + r ^ (k + 1) ≤ κ * later κ f k + κ * r ^ k + r * r ^ k := by rw [later, pow_succ']; have := h k; omega
      _ = κ * (later κ f k + r ^ k) + r * r ^ k := by ring
      _ ≤ κ * (r + κ) ^ k + r * (r + κ) ^ k := Nat.add_le_add (Nat.mul_le_mul_left _ ih) (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (Nat.le_add_right _ _) _))
      _ = (r + κ) ^ (k + 1) := by rw [pow_succ']; ring

private theorem inner_le {κ b F : ℕ} {G : ℕ → ℕ} {c : List (ℕ × ℕ)} (small : rate c ≤ κ) (h : F ≤ b) (h' : ∀ v, G v ≤ b) :
    (κ - rate c) * F + (c.map fun a => a.2 * G a.1).sum ≤ κ * b := by
  have two : (c.map fun a => a.2 * G a.1).sum ≤ rate c * b := by
    rw [rate, ← List.sum_map_mul_right]
    exact List.sum_le_sum fun a _ => Nat.mul_le_mul_left _ (h' _)
  calc _ ≤ (κ - rate c) * b + rate c * b := Nat.add_le_add (Nat.mul_le_mul_left _ h) two
    _ = κ * b := by rw [← Nat.add_mul, Nat.sub_add_cancel small]

/-- `N_k ≤ r^k`, where `r` is the sum of all rates. -/
theorem counts_le : ∀ {W : Shares}, (∀ c ∈ W, rate c ≤ κ c) → ∀ v k, counts E κ W v k ≤ (W.map κ).sum ^ k
  | [], _, v, k => by
    rw [counts]; split
    · next h => simp [h.1]
    · exact Nat.zero_le _
  | c :: W, h, v, k => by
    have ih := counts_le fun c hc => h c (List.mem_cons_of_mem _ hc)
    have now := later_le (κ := κ c) (r := (W.map κ).sum) (f := fun j => (κ c - rate c) * counts E κ W v j + (c.map fun a => a.2 * counts E κ W (v ^^^ a.1) j).sum)
      (fun j => inner_le (G := fun a => counts E κ W (v ^^^ a) j) (h c List.mem_cons_self) (ih v j) fun a => ih (v ^^^ a) j) k
    have := ih v k
    rw [counts, List.map_cons, List.sum_cons, Nat.add_comm (κ c)]
    omega

/-! ### The series -/

private theorem later_sum {κ : ℕ} {f : ℕ → ℕ} {x y : ℝ} (x0 : 0 ≤ x) (x1 : κ * x < 1) (sum : HasSum (fun k => (f k : ℝ) * x ^ k) y) :
    HasSum (fun k => (later κ f k : ℝ) * x ^ k) (x * y / (1 - κ * x)) := by
  have q : 0 < 1 - κ * x := sub_pos.2 x1
  have pos (k : ℕ) : 0 ≤ (later κ f k : ℝ) * x ^ k := by positivity
  have next (k : ℕ) : (later κ f (k + 1) : ℝ) * x ^ (k + 1) = x * (κ * ((later κ f k : ℝ) * x ^ k) + f k * x ^ k) := by rw [later]; push_cast; ring
  have zero : (later κ f 0 : ℝ) * x ^ 0 = 0 := by simp [later]
  have y0 : 0 ≤ y := sum.nonneg fun k => by positivity
  -- the partial sums stay below the limit
  have bound (n : ℕ) : ∑ k ∈ range n, (later κ f k : ℝ) * x ^ k ≤ x * y / (1 - κ * x) := by
    induction n with
    | zero => simp only [range_zero, sum_empty]; positivity
    | succ n ih =>
      rw [sum_range_succ', zero, add_zero, sum_congr rfl fun k _ => next k, ← mul_sum, sum_add_distrib, ← mul_sum]
      have part : ∑ k ∈ range n, (f k : ℝ) * x ^ k ≤ y := sum_le_hasSum _ (fun k _ => by positivity) sum
      calc _ ≤ x * (κ * (x * y / (1 - κ * x)) + y) := by gcongr
        _ = x * y / (1 - κ * x) := by rw [eq_div_iff q.ne', mul_assoc, add_mul, mul_assoc (κ : ℝ), div_mul_cancel₀ _ q.ne']; ring
  have able := summable_of_sum_range_le pos bound
  have step := able.tsum_eq_zero_add
  rw [zero, zero_add, tsum_congr next, tsum_mul_left, (able.mul_left (κ : ℝ)).tsum_add sum.summable, tsum_mul_left, sum.tsum_eq] at step
  have : ∑' k, (later κ f k : ℝ) * x ^ k = x * y / (1 - κ * x) := by
    rw [eq_div_iff q.ne']; linear_combination step
  exact this ▸ able.hasSum

private theorem sum_as {f g : ℕ → ℝ} {a : ℝ} (h : HasSum f a) (same : ∀ k, f k = g k) : HasSum g a := by rwa [show g = f from (funext same).symm]

private theorem lists_sum {x : ℝ} {v : ℕ} {N : ℕ → ℕ → ℕ} {h : ℕ → ℝ} (is : ∀ v, HasSum (fun k => (N v k : ℝ) * x ^ k) (h v)) : ∀ c : List (ℕ × ℕ),
    HasSum (fun k => (((c.map fun a => a.2 * N (v ^^^ a.1) k).sum : ℕ) : ℝ) * x ^ k) (c.map fun a => (a.2 : ℝ) * h (v ^^^ a.1)).sum
  | [] => by simp [hasSum_zero]
  | a :: c => by
    have := ((is (v ^^^ a.1)).mul_left (a.2 : ℝ)).add (lists_sum (v := v) is c)
    refine sum_as this fun k => ?_
    simp only [List.map_cons, List.sum_cons]; push_cast; ring

/-- **The probability is `noError` times the series.** -/
theorem likely_series {x : ℝ} (x0 : 0 ≤ x) : ∀ {W : Shares}, (∀ c ∈ W, rate c ≤ κ c ∧ κ c * x < 1) → ∀ v,
    ∃ h, HasSum (fun k => (counts E κ W v k : ℝ) * x ^ k) h ∧ likely E x W v = noError κ x W * h
  | [], _, v => by
    refine ⟨if E v then 1 else 0, ?_, by simp [likely, noError]⟩
    have := hasSum_single (f := fun k => (counts E κ [] v k : ℝ) * x ^ k) 0 fun k hk => by simp [counts, hk]
    simpa [counts] using this
  | c :: W, h, v => by
    obtain ⟨⟨small, one⟩, rest⟩ := List.forall_mem_cons.1 h
    choose H sum is using likely_series x0 rest
    have q : 1 - (κ c : ℝ) * x ≠ 0 := (sub_pos.2 one).ne'
    have inner : HasSum (fun k => (((κ c - rate c) * counts E κ W v k + (c.map fun a => a.2 * counts E κ W (v ^^^ a.1) k).sum : ℕ) : ℝ) * x ^ k)
        (((κ c : ℝ) - rate c) * H v + (c.map fun a => (a.2 : ℝ) * H (v ^^^ a.1)).sum) := by
      refine sum_as (((sum v).mul_left ((κ c : ℝ) - rate c)).add (lists_sum sum c)) fun k => ?_
      push_cast [Nat.cast_sub small]; ring
    refine ⟨_, sum_as ((sum v).add (later_sum x0 one inner)) fun k => ?_, ?_⟩
    · rw [counts]; push_cast; ring
    · rw [likely, shares_sum (likely E x W v) fun a => likely E x W (v ^^^ a)]
      simp only [is, noError, List.map_cons, List.prod_cons]
      rw [show (c.map fun a => (a.2 : ℝ) * ((W.map fun c => 1 - (κ c : ℝ) * x).prod * H (v ^^^ a.1))).sum = (W.map fun c => 1 - (κ c : ℝ) * x).prod * (c.map fun a => (a.2 : ℝ) * H (v ^^^ a.1)).sum by
        rw [← List.sum_map_mul_left]; exact congrArg _ (List.map_congr_left fun a _ => by ring)]
      set P := (W.map fun c => 1 - (κ c : ℝ) * x).prod
      set I := ((κ c : ℝ) - rate c) * H v + (c.map fun a => (a.2 : ℝ) * H (v ^^^ a.1)).sum with hI
      have back : (1 - (κ c : ℝ) * x) * (x * I / (1 - κ c * x)) = x * I := mul_div_cancel₀ _ q
      rw [hI] at back ⊢
      linear_combination -P * back

/-- **Every event for places with several rates is a curve.** -/
theorem Curve.of_places {W : Shares} {x₀ : ℝ} (E : ℕ → Bool) (h : ∀ c ∈ W, rate c ≤ κ c ∧ κ c * x₀ < 1) :
    Curve (fun x => likely E x W 0) (fun x => noError κ x W) id (fun k => counts E κ W 0 k) x₀ where
  coeff_nonneg k := Nat.cast_nonneg _
  none_nonneg x _ x1 := List.prod_nonneg fun a ha => by
    obtain ⟨c, hc, rfl⟩ := List.mem_map.1 ha
    have := mul_le_mul_of_nonneg_left x1 (Nat.cast_nonneg (κ c) : (0 : ℝ) ≤ κ c)
    linarith [(h c hc).2]
  odds_nonneg _ x0 _ := x0
  odds_le _ _ x1 := x1
  series x x0 x1 := likely_series x0 (fun c hc => ⟨(h c hc).1, (mul_le_mul_of_nonneg_left x1 (Nat.cast_nonneg _)).trans_lt (h c hc).2⟩) 0

/-- The same with the errors that happen: `T.flips` is what they flip. -/
theorem Curve.of_errors {N : ℕ} {W : Shares} {x₀ : ℝ} (low : ∀ c ∈ W, ∀ a ∈ c, a.1 < 2 ^ N) (E : ℕ → Bool) (h : ∀ c ∈ W, rate c ≤ κ c ∧ κ c * x₀ < 1) :
    Curve (fun x => ℙ (W.map (times x)) fun T => E T.flips = true) (fun x => noError κ x W) id (fun k => counts E κ W 0 k) x₀ := by
  simp only [← likely_eq low]; exact Curve.of_places E h

/-- `same`, where each error has the probability `x` -/
theorem same_as (x : ℝ) (U : List (List ℕ)) : same x U = (U.map fun l => l.map fun v => (v, 1)).map (times x) := by
  simp [same, times, List.map_map, Function.comp_def]
/-- `shared`, where the place `i` has the probability `kᵢ·x` for each of its errors -/
theorem shared_as (x : ℝ) (U : List (List ℕ)) (k : List ℕ) : shared x U k = (List.zipWith (fun l k => l.map fun v => (v, k)) U k).map (times x) := by
  simp [shared, times, List.map_zipWith, List.map_map, Function.comp_def]

/-! ## The first numbers, from one check

In every ring, `noError` times the first `m` terms is the probability, up to a multiple of `x^m`.  With `x = −B` for a large `B`, all errors have positive factors, and one number has all `N_k` in it. -/

private theorem later_mod {R : Type*} [CommRing R] (x : R) (κ : ℕ) (f : ℕ → ℕ) (m : ℕ) :
    (1 - (κ : R) * x) * ∑ k ∈ range m, (later κ f k : R) * x ^ k = x * ∑ k ∈ range m, (f k : R) * x ^ k - (later κ f m : R) * x ^ m := by
  induction m with
  | zero => simp [later]
  | succ m ih => rw [sum_range_succ, sum_range_succ, mul_add, ih, later]; push_cast; ring

theorem likely_mod {R : Type*} [CommRing R] (x : R) (m : ℕ) : ∀ {W : Shares}, (∀ c ∈ W, rate c ≤ κ c) → ∀ v,
    ∃ y, likely E x W v = noError κ x W * ∑ k ∈ range m, (counts E κ W v k : R) * x ^ k + x ^ m * y
  | [], _, v => by
    rcases m with - | m
    · exact ⟨likely E x [] v, by simp⟩
    · refine ⟨0, ?_⟩
      rw [sum_eq_single_of_mem 0 (mem_range.2 (Nat.succ_pos m)) fun k _ hk => by simp [counts, hk]]
      simp [likely, noError, counts]
  | c :: W, h, v => by
    obtain ⟨small, rest⟩ := List.forall_mem_cons.1 h
    choose y is using likely_mod x m rest
    set f : ℕ → ℕ := fun j => (κ c - rate c) * counts E κ W v j + (c.map fun a => a.2 * counts E κ W (v ^^^ a.1) j).sum with hf
    set S : ℕ → R := fun v => ∑ k ∈ range m, (counts E κ W v k : R) * x ^ k with hS
    have lists : ∀ c : List (ℕ × ℕ), ∑ k ∈ range m, (((c.map fun a => a.2 * counts E κ W (v ^^^ a.1) k).sum : ℕ) : R) * x ^ k = (c.map fun a => (a.2 : R) * S (v ^^^ a.1)).sum := by
      intro c
      induction c with
      | nil => simp
      | cons a c ih => simp only [List.map_cons, List.sum_cons, Nat.cast_add, add_mul, sum_add_distrib, ih, hS, mul_sum, Nat.cast_mul, mul_assoc]
    have inner : ∑ k ∈ range m, (f k : R) * x ^ k = ((κ c : R) - rate c) * S v + (c.map fun a => (a.2 : R) * S (v ^^^ a.1)).sum := by
      rw [← lists c, hS, mul_sum, ← sum_add_distrib]
      exact sum_congr rfl fun k _ => by rw [hf]; push_cast [Nat.cast_sub small]; ring
    have now : ∑ k ∈ range m, (counts E κ (c :: W) v k : R) * x ^ k = S v + ∑ k ∈ range m, (later (κ c) f k : R) * x ^ k := by
      rw [hS, ← sum_add_distrib]
      exact sum_congr rfl fun k _ => by rw [counts]; push_cast; ring
    have others : (c.map fun a => (a.2 : R) * likely E x W (v ^^^ a.1)).sum =
        noError κ x W * (c.map fun a => (a.2 : R) * S (v ^^^ a.1)).sum + x ^ m * (c.map fun a => (a.2 : R) * y (v ^^^ a.1)).sum := by
      rw [← List.sum_map_mul_left, ← List.sum_map_mul_left, ← List.sum_map_add]
      exact congrArg _ (List.map_congr_left fun a _ => by rw [is]; ring)
    have step := later_mod x (κ c) f m
    rw [inner] at step
    refine ⟨(1 - (rate c : R) * x) * y v + x * (c.map fun a => (a.2 : R) * y (v ^^^ a.1)).sum + noError κ x W * later (κ c) f m, ?_⟩
    rw [likely, shares_sum (likely E x W v) fun a => likely E x W (v ^^^ a), others, is v, now, show noError κ x (c :: W) = (1 - (κ c : R) * x) * noError κ x W from rfl]
    linear_combination -(noError κ x W) * step

/-- Two sums `Σ ± N_k·B^k` with the same remainder have the same digits. -/
private theorem digits_eq {B : ℕ} : ∀ {m : ℕ} {a b : ℕ → ℕ}, (∀ k < m, a k < B) → (∀ k < m, b k < B) →
    (B : ℤ) ^ m ∣ ∑ k ∈ range m, (a k : ℤ) * (-B) ^ k - ∑ k ∈ range m, (b k : ℤ) * (-B) ^ k → ∀ k < m, a k = b k
  | 0, _, _, _, _, _, k, hk => absurd hk (Nat.not_lt_zero k)
  | m + 1, a, b, ha, hb, dvd, k, hk => by
    have pos : 0 < B := (Nat.zero_le _).trans_lt (ha 0 (Nat.succ_pos m))
    have split (a : ℕ → ℕ) : ∑ k ∈ range (m + 1), (a k : ℤ) * (-B) ^ k = a 0 - B * ∑ k ∈ range m, (a (k + 1) : ℤ) * (-B) ^ k := by
      rw [sum_range_succ', mul_sum, pow_zero, mul_one, add_comm, sub_eq_add_neg, ← sum_neg_distrib]
      exact congrArg _ (sum_congr rfl fun k _ => by ring)
    rw [split a, split b] at dvd
    set A := ∑ k ∈ range m, (a (k + 1) : ℤ) * (-B) ^ k
    set A' := ∑ k ∈ range m, (b (k + 1) : ℤ) * (-B) ^ k
    have zero : a 0 = b 0 := by
      have : (B : ℤ) ∣ a 0 - b 0 := by
        have h := (dvd_pow_self (B : ℤ) (Nat.succ_ne_zero m)).trans dvd
        have : (a 0 : ℤ) - b 0 = (a 0 - B * A - (b 0 - B * A')) + B * (A - A') := by ring
        exact this ▸ h.add (dvd_mul_right _ _)
      have small := Int.eq_zero_of_abs_lt_dvd this (by
        have := ha 0 (Nat.succ_pos m); have := hb 0 (Nat.succ_pos m)
        rw [abs_lt]; omega)
      omega
    cases k with
    | zero => exact zero
    | succ k =>
      refine digits_eq (a := fun k => a (k + 1)) (b := fun k => b (k + 1)) (fun k hk => ha _ (Nat.succ_lt_succ hk)) (fun k hk => hb _ (Nat.succ_lt_succ hk)) ?_ k (Nat.lt_of_succ_lt_succ hk)
      have : (a 0 : ℤ) - B * A - (b 0 - B * A') = B * (A' - A) := by rw [zero]; ring
      rw [this, pow_succ'] at dvd
      have := Int.dvd_of_mul_dvd_mul_left (by exact_mod_cast pos.ne') dvd
      exact (dvd_sub_comm).1 this

/-- **The first numbers from one check.**  `T` are the numbers that somebody found.  If all are smaller than `B`, and `y` is the probability with `x = −B`, up to a multiple of `B^m`, then one equation
says that they are the coefficients. -/
theorem counts_of_mod {W : Shares} {B m : ℕ} {T : ℕ → ℕ} {y : ℤ} (h : ∀ c ∈ W, rate c ≤ κ c) (wide : ∀ k < m, (W.map κ).sum ^ k < B) (small : ∀ k < m, T k < B)
    (is : (B : ℤ) ^ m ∣ likely E (-B : ℤ) W 0 - y) (same : (B : ℤ) ^ m ∣ y - noError κ (-B : ℤ) W * ∑ k ∈ range m, (T k : ℤ) * (-B) ^ k) :
    ∀ k < m, counts E κ W 0 k = T k := by
  obtain ⟨z, series⟩ := likely_mod (E := E) (-B : ℤ) m h 0
  refine digits_eq (fun k hk => (counts_le h 0 k).trans_lt (wide k hk)) small ?_
  have one : IsCoprime (B : ℤ) (noError κ (-B : ℤ) W) := by
    clear series same is wide h
    induction W with
    | nil => exact isCoprime_one_right
    | cons c W ih => exact IsCoprime.mul_right ⟨-κ c, 1, by ring⟩ ih
  refine (one.pow_left (m := m)).dvd_of_dvd_mul_left ?_
  have last : (B : ℤ) ^ m ∣ (-B : ℤ) ^ m * z := ⟨(-1) ^ m * z, by rw [neg_pow]; ring⟩
  have all := (dvd_add is same).sub last
  rw [series] at all
  refine all.trans (dvd_of_eq ?_)
  ring

/-! ## The smallest example

Two qubits with the check `ZZ`.  The first one is flipped with the probability `p` and the second one with `3·p`.  The check is 0 if no qubit is flipped, or both:

    (1 − p)·(1 − 3·p) + 3·p² = (1 − p)·(1 − 3·p)·(1 + 3·p² + 12·p³ + …)

With `p = −1000` its value is `1001·3001 + 3·1000² = 6004001`, and one equation about this number shows 1, 0, 3, 12. -/
namespace Example
def two : Shares := [[(1, 1)], [(1, 3)]]
def zero (v : ℕ) : Bool := v % 2 = 0
theorem numbers : ∀ k < 4, counts zero rate two 0 k = [1, 0, 3, 12].getD k 0 :=
  counts_of_mod (B := 1000) (y := likely zero (-1000 : ℤ) two 0) (by decide) (by decide) (by decide) (by simp) (by decide +kernel)
/-- **For every `p ≤ 1/100`**, from one value at `1/100`.  The numbers 1, 0, 3 are exact, and 12.6·p³ is enough for all others. -/
theorem curve {p : ℝ} (p0 : 0 ≤ p) (p1 : p ≤ 1 / 100) :
    (1 - p) * (1 - 3 * p) * (1 + 3 * p ^ 2) ≤ (1 - p) * (1 - 3 * p) + 3 * p ^ 2 ∧
      (1 - p) * (1 - 3 * p) + 3 * p ^ 2 ≤ (1 - p) * (1 - 3 * p) * (1 + 3 * p ^ 2 + 12.6 * p ^ 3) := by
  have h : Curve (fun x => likely zero x two 0) (fun x => noError rate x two) id (fun k => counts zero rate two 0 k) (1 / 100) :=
    Curve.of_places zero (by simp [two, rate]; norm_num)
  have is (k : ℕ) (hk : k < 3) : (counts zero rate two 0 k : ℝ) = ([1, 0, 3].getD k 0 : ℕ) := by
    rw [numbers k (by omega)]; interval_cases k <;> simp
  have low := h.lower (m := 3) (fun k hk => (is k hk).ge) p0 p1
  have high := h.upper (m := 3) (K := 12.6) (fun k hk => (is k hk).ge) (fun k hk => (is k hk).le) (by simp [noError, two, rate]; norm_num) (by norm_num)
    (by simp [likely, noError, two, rate, zero, sum_range_succ]; norm_num) p0 p1
  simp [likely, noError, two, rate, zero, sum_range_succ] at low high
  constructor <;> nlinarith
end Example
#print axioms Example.curve
end LogicalQ.Noise.Curves
