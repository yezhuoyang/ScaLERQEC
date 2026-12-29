import LogicalQ.RangeNear
import LogicalQ.NearLines
/-!
# How much an edge weighs, for all `p ≤ p₀`

An edge is in the errors of some places, at each of them with a probability `aⱼ/2·θ`, where `θ = p/p₀`.  It is flipped with the probability `P = (1 − ∏ (1 − θ·aⱼ))/2`, and `(1 − P)/P` is about
`2/(θ·A)`, with `A = Σ aⱼ`.  Exactly:

    (1 − P₁)/P₁ − z ≤ θ·(1 − P)/P ≤ 2/A + z             where P₁ is P for θ = 1.

So the weight `ln((1 − P)/P)` is `ln(1/θ)` plus a number between `ln((1 − P₁)/P₁ − z)` and `ln(2/A + z)`.  Both can be computed once, and `ln(1/θ)` is the same for all edges.
If more than about `1/A` places have the edge, both ends need a little more room, `z`, with `2·E ≤ (1 + z)·(A − E)²`, where `E` is the sum of all products of two of the `aⱼ`.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise

namespace Ranged
/-- The sum of all products of two of them -/
def pairs {R : Type*} [CommSemiring R] : List R → R
  | [] => 0
  | a :: l => pairs l + a * l.sum
noncomputable def none (θ : ℝ) (l : List ℝ) : ℝ := (l.map fun a => 1 - θ * a).prod

variable {l : List ℝ} {θ : ℝ}

theorem none_ends (t0 : 0 ≤ θ) (t1 : θ ≤ 1) : ∀ {l : List ℝ}, (∀ a ∈ l, 0 ≤ a ∧ a ≤ 1) → 0 ≤ none θ l ∧ none θ l ≤ 1 ∧ 0 ≤ l.sum ∧ 0 ≤ pairs l
  | [], _ => by simp [none, pairs]
  | a :: l, h => by
    obtain ⟨⟨a0, a1⟩, h⟩ := List.forall_mem_cons.1 h
    obtain ⟨h1, h2, h3, h4⟩ := none_ends t0 t1 h
    have b0 : 0 ≤ θ * a := mul_nonneg t0 a0
    have b1 : θ * a ≤ 1 := mul_le_one₀ t1 a0 a1
    have e : none θ (a :: l) = (1 - θ * a) * none θ l := rfl
    refine ⟨?_, ?_, ?_, ?_⟩
    · rw [e]; exact mul_nonneg (by linarith) h1
    · rw [e]; exact mul_le_one₀ (by linarith) h1 h2
    · rw [List.sum_cons]; linarith
    · rw [pairs]; have := mul_nonneg a0 h3; linarith

/-- `1 − θ·A ≤ ∏ (1 − θ·aⱼ) ≤ 1 − θ·A + θ²·E` -/
theorem none_near (t0 : 0 ≤ θ) (t1 : θ ≤ 1) : ∀ {l : List ℝ}, (∀ a ∈ l, 0 ≤ a ∧ a ≤ 1) → 1 - θ * l.sum ≤ none θ l ∧ none θ l ≤ 1 - θ * l.sum + θ ^ 2 * pairs l
  | [], _ => by simp [none, pairs]
  | a :: l, h => by
    obtain ⟨⟨a0, a1⟩, h⟩ := List.forall_mem_cons.1 h
    obtain ⟨h1, h2⟩ := none_near t0 t1 h
    obtain ⟨-, h3, -, -⟩ := none_ends t0 t1 h
    have b0 : 0 ≤ θ * a := mul_nonneg t0 a0
    have e : none θ (a :: l) = none θ l - θ * a * none θ l := by show (1 - θ * a) * none θ l = _; ring
    rw [e, List.sum_cons, pairs]
    have x := mul_le_mul_of_nonneg_left h3 b0
    have y := mul_le_mul_of_nonneg_left h1 b0
    constructor
    · linarith
    · calc _ ≤ 1 - θ * l.sum + θ ^ 2 * pairs l - θ * a * (1 - θ * l.sum) := by linarith
        _ = _ := by ring

theorem none_change (t0 : 0 ≤ θ) (t1 : θ ≤ 1) : ∀ {l : List ℝ}, (∀ a ∈ l, 0 ≤ a ∧ a ≤ 1) →
    none 1 l ≤ none θ l ∧ none θ l - none 1 l ≤ (1 - θ) * l.sum ∧ (1 - none θ l) - θ * (1 - none 1 l) ≤ θ * (1 - θ) * pairs l
  | [], _ => by simp [none, pairs]
  | a :: l, h => by
    obtain ⟨⟨a0, a1⟩, h⟩ := List.forall_mem_cons.1 h
    obtain ⟨h1, h2, h3⟩ := none_change t0 t1 h
    obtain ⟨p0, p1, s0, -⟩ := none_ends t0 t1 h
    obtain ⟨q0, -, -, -⟩ := none_ends zero_le_one le_rfl h
    have e (θ : ℝ) : none θ (a :: l) = none θ l - θ * a * none θ l := by show (1 - θ * a) * none θ l = _; ring
    have r : 0 ≤ 1 - θ := by linarith
    have k1 : none 1 l - θ * none θ l ≤ 1 - θ := by
      have := mul_le_mul_of_nonneg_left p1 r; linarith
    refine ⟨?_, ?_, ?_⟩
    · rw [e, e]
      have x := mul_le_mul_of_nonneg_right t1 (mul_nonneg a0 q0)
      have y := mul_le_mul_of_nonneg_left h1 (show 0 ≤ 1 - θ * a by have := mul_le_one₀ t1 a0 a1; linarith)
      linarith
    · rw [e, e, List.sum_cons]
      have := mul_le_mul_of_nonneg_left k1 a0
      linarith
    · rw [e, e, pairs]
      have := mul_le_mul_of_nonneg_left h2 (mul_nonneg t0 a0)
      linarith

/-- **Both ends for all `θ`.**  If the edge is at few places, `z = 0`. -/
theorem ratio {z : ℝ} (t0 : 0 < θ) (t1 : θ ≤ 1) (h : ∀ a ∈ l, 0 ≤ a ∧ a ≤ 1) (some : 0 < l.sum) (less : pairs l < l.sum) (z0 : 0 ≤ z) (few : 2 * pairs l ≤ (1 + z) * (l.sum - pairs l) ^ 2) :
    0 < 1 - none θ l ∧ 0 < 1 - none 1 l ∧ (1 + none 1 l) / (1 - none 1 l) - z ≤ θ * ((1 + none θ l) / (1 - none θ l)) ∧ θ * ((1 + none θ l) / (1 - none θ l)) ≤ 2 / l.sum + z := by
  obtain ⟨p0, p1, s0, e0⟩ := none_ends t0.le t1 h
  obtain ⟨-, h1⟩ := none_near t0.le t1 h
  obtain ⟨-, h2⟩ := none_near zero_le_one le_rfl h
  obtain ⟨-, -, h3⟩ := none_change t0.le t1 h
  obtain ⟨h4, -⟩ := none_near t0.le t1 h
  set A := l.sum
  set E := pairs l
  set x := none θ l
  set y := none 1 l
  have g : 0 < A - E := by linarith
  have dy : A - E ≤ 1 - y := by linarith
  have dx : θ * (A - E) ≤ 1 - x := by
    have := mul_le_mul_of_nonneg_right (mul_le_of_le_one_left t0.le t1) e0
    calc θ * (A - E) = θ * A - θ * E := by ring
      _ ≤ θ * A - θ * θ * E := by linarith
      _ ≤ 1 - x := by linarith [show θ ^ 2 * E = θ * θ * E by ring]
  have px : 0 < 1 - x := (mul_pos t0 g).trans_le dx
  have py : 0 < 1 - y := g.trans_le dy
  have b : θ * (A - E) ^ 2 ≤ (1 - y) * (1 - x) := by
    calc _ = (A - E) * (θ * (A - E)) := by ring
      _ ≤ _ := mul_le_mul dy dx (by positivity) py.le
  refine ⟨px, py, ?_, ?_⟩
  · rw [← mul_div_assoc, div_sub' py.ne', div_le_div_iff₀ py px]
    have a := mul_le_mul_of_nonneg_left few (mul_nonneg t0.le (sub_nonneg.2 t1))
    have c := mul_le_mul_of_nonneg_left b (mul_nonneg (sub_nonneg.2 t1) (by linarith : 0 ≤ 1 + z))
    have d : (1 - θ) * z * ((1 - y) * (1 - x)) ≤ z * ((1 - y) * (1 - x)) := by
      have := mul_nonneg (mul_nonneg t0.le z0) (mul_pos py px).le
      linarith
    linarith
  · rw [← mul_div_assoc, div_add' _ _ _ some.ne', div_le_div_iff₀ px some]
    have a : 2 * E ≤ (1 + z) * (A * (A - E)) := few.trans (mul_le_mul_of_nonneg_left (by rw [pow_two]; exact mul_le_mul_of_nonneg_right (by linarith) g.le) (by linarith))
    have b := mul_le_mul_of_nonneg_left a (sq_nonneg θ)
    have c := mul_le_mul_of_nonneg_left dx (mul_nonneg (mul_nonneg t0.le s0) (by linarith : 0 ≤ 1 + z))
    have d : θ * z * (A * (1 - x)) ≤ z * (A * (1 - x)) := by
      have := mul_nonneg (mul_nonneg (sub_nonneg.2 t1) z0) (mul_nonneg s0 px.le)
      linarith
    linarith

/-! ## The check -/

/-- The shares of an edge at the places where it is in an error -/
def sharesAt (M : Shares) (i : ℕ) : List ℕ := M.map fun r => (r.map fun a => if a.1.testBit i then a.2 else 0).sum

/-- **The check of one edge**: `lo ≤ K·ln((1 − P₁)/P₁ − z)` and `K·ln(2/A + z) ≤ hi`, where all shares are multiples of `1/den` for `p₀`.  The kernel takes the least `z` that will do, in units of 1/128. -/
def edge (den : ℕ) (M : Shares) (K i lo hi : ℕ) : Bool :=
  let x := Weighs.products den i M
  let k := (sharesAt M i).filter (0 < ·)
  let s := k.sum
  let e := pairs k
  let a := x.2 - x.1
  let r := (s * den - 2 * e) ^ 2
  let z := (2 * e * den ^ 2 * 128 + r - 1) / r - 128
  Nat.blt 0 a && Nat.ble ((128 + z) * a) (128 * (x.2 + x.1) - z * a) && Nat.blt 0 s && Nat.ble s den && Nat.blt (2 * e) (s * den) && Nat.ble (2 * e * den ^ 2 * 128) ((128 + z) * r) &&
    decide ((lo : ℚ) ≤ K * (lnEnds (128 * a) (128 * a + (128 * (x.2 + x.1) - z * a))).1) && decide (K * (lnEnds (128 * s) (128 * s + (128 * den + z * s))).2 ≤ (hi : ℚ))

/-- `aⱼ = 2·kⱼ/den` -/
noncomputable def parts (den : ℕ) (k : List ℕ) : List ℝ := k.map fun k : ℕ => 2 * (k : ℝ) / den

theorem parts_sum (den : ℕ) (k : List ℕ) : (parts den k).sum = 2 * (k.sum : ℕ) / den := by
  induction k with
  | nil => simp [parts]
  | cons a k ih => rw [parts, List.map_cons, List.sum_cons, List.sum_cons, ← parts, ih]; push_cast; ring

theorem parts_pairs {den : ℕ} (hd : 0 < den) (k : List ℕ) : pairs (parts den k) = 4 * (pairs k : ℕ) / den ^ 2 := by
  have hd : (den : ℝ) ≠ 0 := by exact_mod_cast hd.ne'
  induction k with
  | nil => simp [parts, pairs]
  | cons a k ih =>
    rw [parts, List.map_cons, pairs, ← parts, ih, parts_sum, pairs]; push_cast; field_simp; ring

/-- Only the places with the edge count. -/
theorem none_shares {den : ℕ} (M : Shares) (i : ℕ) (θ : ℝ) :
    none θ (parts den ((sharesAt M i).filter (0 < ·))) = (M.map fun r => 1 - 2 * (r.map fun a => if a.1.testBit i then (a.2 : ℝ) * (θ / den) else 0).sum).prod := by
  induction M with
  | nil => simp [sharesAt, parts, none]
  | cons r M ih =>
    have cast : (r.map fun a => if a.1.testBit i then (a.2 : ℝ) * (θ / den) else 0).sum = ((r.map fun a => if a.1.testBit i then a.2 else 0).sum : ℕ) * (θ / den) := by
      clear ih
      induction r with
      | nil => simp
      | cons a r ih => rw [List.map_cons, List.sum_cons, List.map_cons, List.sum_cons, ih]; push_cast; split_ifs <;> ring
    rw [List.map_cons, List.prod_cons, cast, ← ih, sharesAt, List.map_cons, ← sharesAt]
    generalize (r.map fun a => if a.1.testBit i then a.2 else 0).sum = k
    rcases Nat.eq_zero_or_pos k with rfl | pos
    · rw [List.filter_cons_of_neg (by simp)]; simp
    · rw [List.filter_cons_of_pos (by simpa using pos)]
      show (1 - θ * (2 * (k : ℝ) / den)) * _ = _
      congr 1; ring

private theorem few_cast {s e den z : ℕ} (hd : 0 < den) (less : 2 * e < s * den) (few : 2 * e * den ^ 2 * 128 ≤ (128 + z) * (s * den - 2 * e) ^ 2) :
    2 * (4 * (e : ℝ) / den ^ 2) ≤ (1 + z / 128) * (2 * (s : ℝ) / den - 4 * e / den ^ 2) ^ 2 := by
  have hd : (0 : ℝ) < den := by exact_mod_cast hd
  have few : (2 * e * den ^ 2 * 128 : ℝ) ≤ (128 + z) * (s * den - 2 * e) ^ 2 := by
    have := (Nat.cast_le (α := ℝ)).2 few
    push_cast [Nat.cast_sub less.le] at this; exact this
  rw [show 2 * (s : ℝ) / den - 4 * e / den ^ 2 = 2 * (s * den - 2 * e) / den ^ 2 by field_simp; ring, div_pow, ← mul_div_assoc, ← mul_div_assoc, div_le_div_iff₀ (by positivity) (by positivity)]
  have := mul_le_mul_of_nonneg_left few (show (0 : ℝ) ≤ 4 * den ^ 2 / 128 by positivity)
  linarith

theorem edge_right {den K i lo hi : ℕ} {M : Shares} (hd : 0 < den) (small : ∀ r ∈ M, 2 * (r.map (·.2)).sum ≤ den) (h : edge den M K i lo hi = true) {θ : ℝ} (t0 : 0 < θ) (t1 : θ ≤ 1)
    {P : ℝ} (is : P = (1 - (M.map fun r => 1 - 2 * (r.map fun a => if a.1.testBit i then (a.2 : ℝ) * (θ / den) else 0).sum).prod) / 2) :
    (lo : ℝ) + K * Real.log (1 / θ) ≤ K * Real.log ((1 - P) / P) ∧ K * Real.log ((1 - P) / P) ≤ hi + K * Real.log (1 / θ) := by
  simp only [edge, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨ha, hb⟩, hs⟩, hsd⟩, less⟩, few⟩, low⟩, high⟩ := h
  generalize (2 * pairs ((sharesAt M i).filter (0 < ·)) * den ^ 2 * 128 + (((sharesAt M i).filter (0 < ·)).sum * den - 2 * pairs ((sharesAt M i).filter (0 < ·))) ^ 2 - 1) /
    (((sharesAt M i).filter (0 < ·)).sum * den - 2 * pairs ((sharesAt M i).filter (0 < ·))) ^ 2 - 128 = z at hb few low high
  obtain ⟨h1, h2, h3⟩ := Weighs.products_right (i := i) hd small
  set k := (sharesAt M i).filter (0 < ·) with hk
  set x := Weighs.products den i M
  have hd' : (0 : ℝ) < den := by exact_mod_cast hd
  have x2 : (0 : ℝ) < x.2 := by exact_mod_cast h1
  have s0 : (0 : ℝ) < (k.sum : ℕ) := by exact_mod_cast hs
  have each : ∀ a ∈ parts den k, 0 ≤ a ∧ a ≤ 1 := fun a ha => by
    obtain ⟨c, hc, rfl⟩ := List.mem_map.1 ha
    obtain ⟨r, hr, rfl⟩ := List.mem_map.1 (List.mem_of_mem_filter hc)
    have le : (r.map fun a => if a.1.testBit i then a.2 else 0).sum ≤ (r.map (·.2)).sum := List.sum_le_sum fun a _ => by split_ifs <;> omega
    refine ⟨by positivity, (div_le_one hd').2 ?_⟩
    exact_mod_cast (Nat.mul_le_mul_left 2 le).trans (small r hr)
  have sum := parts_sum den k
  have two := parts_pairs hd k
  have less : pairs (parts den k) < (parts den k).sum := by
    rw [sum, two, div_lt_div_iff₀ (by positivity) hd']
    have : (2 * (pairs k : ℕ) : ℝ) < (k.sum : ℕ) * den := by exact_mod_cast less
    nlinarith
  have few : 2 * pairs (parts den k) ≤ (1 + (z : ℝ) / 128) * ((parts den k).sum - pairs (parts den k)) ^ 2 := by rw [sum, two]; exact few_cast hd (by assumption) few
  obtain ⟨p1, p2, lower, upper⟩ := ratio t0 t1 each (by rw [sum]; positivity) less (by positivity) few
  have own : none θ (parts den k) = 1 - 2 * P := by rw [hk, none_shares, is]; ring
  have one : none 1 (parts den k) = (x.1 : ℝ) / x.2 := by
    rw [hk, none_shares, h3]
    refine congrArg _ (List.map_congr_left fun r _ => ?_)
    refine congrArg (1 - 2 * List.sum ·) (List.map_congr_left fun a _ => ?_)
    split <;> simp [div_eq_mul_inv]
  rw [own] at p1 lower upper
  rw [one] at p2 lower
  have quot : (1 + (1 - 2 * P)) / (1 - (1 - 2 * P)) = (1 - P) / P := by
    rw [show 1 + (1 - 2 * P) = 2 * (1 - P) by ring, show 1 - (1 - 2 * P) = 2 * P by ring, mul_div_mul_left _ _ two_ne_zero]
  rw [quot] at lower upper
  have a0 : (0 : ℝ) < ((x.2 - x.1 : ℕ) : ℝ) := by exact_mod_cast ha
  set v := x.2 - x.1 with hv
  have hv' : (v : ℝ) = x.2 - x.1 := by rw [hv, Nat.cast_sub h2]
  have less' : z * v ≤ 128 * (x.2 + x.1) := by
    by_contra no
    rw [Nat.sub_eq_zero_of_le (by omega), Nat.le_zero, Nat.mul_eq_zero] at hb; omega
  have first : (1 + (x.1 : ℝ) / x.2) / (1 - (x.1 : ℝ) / x.2) - z / 128 = ((128 * v + (128 * (x.2 + x.1) - z * v) - 128 * v : ℕ) : ℝ) / ((128 * v : ℕ) : ℝ) := by
    rw [Nat.add_sub_cancel_left, Nat.cast_sub less']
    have e : 1 - (x.1 : ℝ) / x.2 = v / x.2 := by rw [hv']; field_simp
    rw [e]; push_cast; field_simp
  have last : 2 / (parts den k).sum + z / 128 = ((128 * k.sum + (128 * den + z * k.sum) - 128 * k.sum : ℕ) : ℝ) / ((128 * k.sum : ℕ) : ℝ) := by
    rw [sum, Nat.add_sub_cancel_left]; clear * - s0 hd'; generalize k.sum = s at s0 ⊢; push_cast; field_simp
  rw [first] at lower
  rw [last] at upper
  have large : 128 * v ≤ 128 * v + (128 * (x.2 + x.1) - z * v) - 128 * v := by
    rw [Nat.add_sub_cancel_left]; exact (Nat.mul_le_mul_right v (Nat.le_add_right 128 z)).trans hb
  obtain ⟨l1, -⟩ := lnEnds_right (Nat.mul_pos (by norm_num) ha) large
  obtain ⟨-, l2⟩ := lnEnds_right (Nat.mul_pos (by norm_num) hs) (show 128 * k.sum ≤ 128 * k.sum + (128 * den + z * k.sum) - 128 * k.sum by omega)
  have pos1 : 0 < ((128 * v + (128 * (x.2 + x.1) - z * v) - 128 * v : ℕ) : ℝ) / ((128 * v : ℕ) : ℝ) :=
    div_pos (by exact_mod_cast (Nat.mul_pos (by norm_num) ha).trans_le large) (by exact_mod_cast Nat.mul_pos (by norm_num) ha)
  have pos : 0 < θ * ((1 - P) / P) := pos1.trans_le lower
  have pos' : 0 < (1 - P) / P := (mul_pos_iff_of_pos_left t0).1 pos
  have split : Real.log ((1 - P) / P) = Real.log (θ * ((1 - P) / P)) + Real.log (1 / θ) := by
    rw [Real.log_mul t0.ne' pos'.ne', one_div, Real.log_inv]; ring
  have K0 : (0 : ℝ) ≤ K := Nat.cast_nonneg K
  have low : (lo : ℝ) ≤ K * ((lnEnds (128 * v) (128 * v + (128 * (x.2 + x.1) - z * v))).1 : ℝ) := by exact_mod_cast (Rat.cast_le (K := ℝ)).2 low
  have high : (K : ℝ) * ((lnEnds (128 * k.sum) (128 * k.sum + (128 * den + z * k.sum))).2 : ℝ) ≤ hi := by exact_mod_cast (Rat.cast_le (K := ℝ)).2 high
  have a := mul_le_mul_of_nonneg_left (l1.trans (Real.log_le_log pos1 lower)) K0
  have b := mul_le_mul_of_nonneg_left ((Real.log_le_log pos upper).trans l2) K0
  rw [split, mul_add]
  constructor <;> linarith
end Ranged

/-- All edges -/
def Weighs.ranged (den : ℕ) (M : Shares) (K : ℕ) (l : List (ℕ × ℕ)) : Bool := l.zipIdx.all fun e => Ranged.edge den M K e.2 e.1.1 e.1.2

/-- **For every `p ≤ p₀` the weights are `μ` plus numbers between the two of the list.**  `p₀ = α/β`, and all shares are multiples of `1/den` for it. -/
theorem Weighs.ranged_right {w : Weighs} {D N : ℕ} {T : List Fault} {names : Terms} {L m α β den K : ℕ} {W M : Shares} {l : List (ℕ × ℕ)}
    (fits : w.fits den D W M = true) (is : sharesOf T N names L m α β = some W) (unit : den * α = L * β) (hα : 0 < α) (ok : Weighs.ranged den M K l = true) {V : Values} {t : ℝ}
    (hn : names.Right V t) (t0 : 0 < t) (t1 : t ≤ α / β) :
    ∃ μ : ℝ, 0 ≤ μ ∧ ∀ e ∈ l.zipIdx, (e.1.1 : ℝ) + μ ≤ K * w.exact V T e.2 ∧ K * w.exact V T e.2 ≤ e.1.2 + μ := by
  simp only [Weighs.fits, Bool.and_eq_true, decide_eq_true_eq, Nat.blt_eq, Nat.ble_eq, List.all_eq_true] at fits
  obtain ⟨⟨⟨hd, rfl⟩, size, whole⟩, small⟩ := fits
  unfold sharesOf at is
  split_ifs at is with h
  obtain ⟨-, hL, hβ, i4⟩ := h
  obtain ⟨W', h2, rfl⟩ := Option.map_eq_some_iff.1 is
  obtain ⟨-, rows⟩ := weights_right hn hL hβ i4 t0.le t1 h2
  have hL' : (0 : ℝ) < L := by exact_mod_cast hL
  have hβ' : (0 : ℝ) < β := by exact_mod_cast hβ
  have hα' : (0 : ℝ) < α := by exact_mod_cast hα
  have hd' : (0 : ℝ) < den := by exact_mod_cast hd
  set θ : ℝ := t * β / α with hθ
  have θ0 : 0 < θ := by positivity
  have θ1 : θ ≤ 1 := by rw [hθ, div_le_one hα']; exact (le_div_iff₀ hβ').1 t1
  have share : t / L = θ / den := by
    have unit : (den : ℝ) * α = L * β := by exact_mod_cast unit
    rw [hθ, div_div, div_eq_div_iff hL'.ne' (by positivity)]; linear_combination t * unit
  have sets : (T.map fun f => f.sets.map fun x => (x.1, x.2.at V)) = (W'.map (·.2)).map fun r => r.map fun x => (x.1, (x.2 : ℝ) * (θ / den)) := by
    have := congrArg (List.map fun r : ℝ × List (ℕ × ℝ) => r.2) rows
    simp only [List.map_map, Function.comp_def, Fault.row, share] at this ⊢
    exact this
  have both : ((T.zip w.split).map fun f => (f.1.sets.map fun x => (x.1, x.2.at V), f.2)) = ((W'.map (·.2)).zip w.split).map fun r => (r.1.map fun x => (x.1, (x.2 : ℝ) * (θ / den)), r.2) := by
    have := congrArg (·.zip w.split) sets
    simpa only [List.zip_map_left, Prod.map, id] using this
  have chance (i : ℕ) : w.chance V T i = (1 - ((w.within (W'.map (·.2))).map fun r => 1 - 2 * ((r.map fun a => if a.1.testBit i then (a.2 : ℝ) * (θ / den) else 0).sum)).prod) / 2 := by
    have := congrArg (List.map fun f : List (ℕ × ℝ) × List ℕ => 1 - 2 * ((f.1.zip f.2).map fun x => if x.2.testBit i then x.1.2 else 0).sum) both
    simp only [List.map_map, Function.comp_def, List.zip_map_left, Prod.map, id] at this
    rw [Weighs.chance]
    rw [this]
    simp only [Weighs.within, List.map_map, Function.comp_def, List.zip_map_left, Prod.map, id]
  refine ⟨K * Real.log (1 / θ), mul_nonneg (Nat.cast_nonneg K) (Real.log_nonneg (by rw [one_div]; exact (one_le_inv₀ θ0).2 θ1)), fun e he => ?_⟩
  exact Ranged.edge_right hd small (List.all_eq_true.1 ok e he) θ0 θ1 (chance e.2)
end LogicalQ
