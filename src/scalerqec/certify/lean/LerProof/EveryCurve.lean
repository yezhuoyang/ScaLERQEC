import LerProof.EveryNumbers
import LerProof.EveryLeast
import LerProof.Once
/-!
# One curve for each distance

A memory of the rotated surface code with the noise SD6 has two ends that are polynomials in `p`, with their coefficients in the theorem.  The kernel does
one computation for one distance, and then both ends hold for **every** `p ≤ p₀` and **every** number of rounds:

* `memory_curve`: with `matching`, the answer is another value than the flip of `Z̄` with probability at most

      (r + 1) · p ^ h · (a₀ + a₁ p + a₂ p² + … ),    h = (d + 1) / 2.

  The first coefficients count the ways from side to side with `h`, `h + 1`, … errors.  The last one stands for all others: they grow at least as fast as
  this power of `p`, and so one inequality at `p₀` is enough for all smaller `p` (`left_scale`).
* `memory_curve_least`: every decoder answers `⊥` or another value at least that often:

      (1 - (1 - 2 A) ^ ((r + 1) / (s + 1))) / 2,    A = (1 - 4 p / 15) ^ m · (1 - 10 p / 15) ^ n · p ^ h · (u - v p).
-/
namespace LerProof
open DecoderProof
namespace Memory

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

private theorem _root_.LerProof.one_pow (n : Nat) : (1 : Rat) ^ n = 1 := by
  induction n with
  | zero => exact Rat.pow_zero _
  | succ n ih => rw [Rat.pow_succ, ih, Rat.mul_one]

/-- `a₀ + a₁ p + a₂ p² + …`, for the list of the coefficients. -/
def poly : List Rat → Rat → Rat
  | [], _ => 0
  | a :: as, p => a + p * poly as p

/-! ## Few coefficients for a long sum -/

/-- What `layerSum` has from `n + 1` errors on. -/
noncomputable def left (M : Nat) (N : List Nat) (q x rate start : Rat) (n : Nat) : Rat :=
  rsum (List.range' n (M - n)) (fun n => q ^ (n + 1) * (nth n N : Nat)) + q * x * start * ((q * x * rate) ^ M * (1 - q * x * rate)⁻¹)

theorem left_zero (M : Nat) (N : List Nat) (q x rate start : Rat) : left M N q x rate start 0 = layerSum M N q x rate start := by
  rw [left, layerSum, Nat.sub_zero, List.range_eq_range']

theorem left_succ {M n : Nat} (h : n < M) (N : List Nat) (q x rate start : Rat) :
    left M N q x rate start n = q ^ (n + 1) * (nth n N : Nat) + left M N q x rate start (n + 1) := by
  rw [left, left, show M - n = (M - (n + 1)) + 1 by omega, List.range'_succ, rsum_cons, Rat.add_assoc]

/-- From `n + 1` errors on, everything grows at least as fast as `p ^ (n + 1)`. -/
theorem left_scale {M n : Nat} (h : n ≤ M) {N : List Nat} {q x rate start t : Rat} (q₀ : 0 ≤ q) (x₀ : 0 ≤ x) (rate₀ : 0 ≤ rate) (start₀ : 0 ≤ start)
    (t₀ : 0 ≤ t) (t₁ : t ≤ 1) (fade : q * x * rate < 1) : left M N (q * t) x rate start n ≤ t ^ (n + 1) * left M N q x rate start n := by
  have a₀ : 0 ≤ q * x * rate := Rat.mul_nonneg (Rat.mul_nonneg q₀ x₀) rate₀
  have less : q * x * rate * t ≤ q * x * rate := by have := Rat.mul_le_mul_of_nonneg_left t₁ a₀; rwa [Rat.mul_one] at this
  have few : rsum (List.range' n (M - n)) (fun n => (q * t) ^ (n + 1) * (nth n N : Nat)) ≤
      t ^ (n + 1) * rsum (List.range' n (M - n)) (fun n => q ^ (n + 1) * (nth n N : Nat)) := by
    rw [← rsum_mul]
    refine rsum_le fun j hj => ?_
    have := (List.mem_range'_1.1 hj).1
    have := Rat.mul_le_mul_of_nonneg_left (pow_split t₀ t₁ (show n + 1 ≤ j + 1 by omega))
      (Rat.mul_nonneg (Rat.pow_nonneg (n := j + 1) q₀) (Rat.natCast_nonneg (a := nth j N)))
    rw [mul_pow]; grind
  have inv : (1 - q * x * rate * t)⁻¹ ≤ (1 - q * x * rate)⁻¹ := Grid.inv_le (by grind) (by grind)
  have inv₀ : 0 ≤ (1 - q * x * rate)⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 (by grind))
  have more : q * t * x * start * ((q * t * x * rate) ^ M * (1 - q * t * x * rate)⁻¹) ≤
      t ^ (n + 1) * (q * x * start * ((q * x * rate) ^ M * (1 - q * x * rate)⁻¹)) := by
    have b₀ : 0 ≤ q * x * start * (q * x * rate) ^ M := Rat.mul_nonneg (Rat.mul_nonneg (Rat.mul_nonneg q₀ x₀) start₀) (Rat.pow_nonneg a₀)
    have h₁ := Rat.mul_le_mul_of_nonneg_left inv (Rat.mul_nonneg b₀ (Rat.pow_nonneg (n := M + 1) t₀))
    have h₂ := Rat.mul_le_mul_of_nonneg_left (pow_split t₀ t₁ (show n + 1 ≤ M + 1 by omega)) (Rat.mul_nonneg b₀ inv₀)
    rw [show q * t * x * rate = q * x * rate * t by grind, mul_pow (q * x * rate) t]
    refine Rat.le_trans (le_of_same ?_) (Rat.le_trans h₁ (Rat.le_trans (le_of_same ?_) (Rat.le_trans h₂ (le_of_same ?_))))
    · rw [Rat.pow_succ]; grind
    · grind
    · grind
  rw [left, left]
  have := add_le few more
  refine Rat.le_trans this (le_of_same ?_)
  grind

/-- **What the kernel compares**, from `n + 1` errors on: a coefficient with the ways that have so many errors, the last one with all that is left at `p₀`. -/
noncomputable def Under (M : Nat) (N : List Nat) (x rate start p₀ : Rat) : Nat → List Rat → Bool
  | _, [] => false
  | n, [a] => decide (n ≤ M ∧ left M N (p₀ / 15) x rate start n ≤ a * p₀ ^ (n + 1))
  | n, a :: as => decide (n < M ∧ ((nth n N : Nat) : Rat) ≤ a * 15 ^ (n + 1)) && Under M N x rate start p₀ (n + 1) as

theorem under_spec {M : Nat} {N : List Nat} {x rate start p₀ p : Rat} (x₀ : 0 ≤ x) (rate₀ : 0 ≤ rate) (start₀ : 0 ≤ start) (pos : 0 < p₀)
    (fade : p₀ / 15 * x * rate < 1) (p₁ : 0 ≤ p) (p₂ : p ≤ p₀) : ∀ (as : List Rat) (n : Nat), Under M N x rate start p₀ n as = true →
      left M N (p / 15) x rate start n ≤ p ^ (n + 1) * poly as p := by
  have ne := Rat.ne_of_gt pos
  have inv₀ : 0 ≤ p₀⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 pos)
  have t₀ : 0 ≤ p / p₀ := by rw [Rat.div_def]; exact Rat.mul_nonneg p₁ inv₀
  have t₁ : p / p₀ ≤ 1 := by
    rw [Rat.div_def, ← Rat.mul_inv_cancel _ ne]; exact Rat.mul_le_mul_of_nonneg_right p₂ inv₀
  have q₀ : 0 ≤ p₀ / 15 := by rw [Rat.div_def]; exact Rat.mul_nonneg (Rat.le_of_lt pos) (by decide +kernel)
  have p_eq : p / 15 = p₀ / 15 * (p / p₀) := by grind
  intro as
  induction as with
  | nil => intro n h; exact absurd h Bool.false_ne_true
  | cons a as ih =>
    intro n h
    cases as with
    | nil =>
      obtain ⟨short, h⟩ := of_decide_eq_true h
      have one := left_scale (N := N) short q₀ x₀ rate₀ start₀ t₀ t₁ fade
      have two := Rat.mul_le_mul_of_nonneg_left h (Rat.pow_nonneg (n := n + 1) t₀)
      have back : (p / p₀) ^ (n + 1) * p₀ ^ (n + 1) = p ^ (n + 1) := by rw [← mul_pow]; congr 1; grind
      rw [p_eq]
      refine Rat.le_trans one (Rat.le_trans two (le_of_same ?_))
      rw [poly, poly, Rat.mul_zero, Rat.add_zero, ← back]; grind
    | cons b as =>
      rw [Under, Bool.and_eq_true] at h
      · obtain ⟨⟨short, first⟩, rest⟩ := h.imp of_decide_eq_true id
        have next := ih (n + 1) rest
        have same : (p / 15) ^ (n + 1) * 15 ^ (n + 1) = p ^ (n + 1) := by rw [← mul_pow]; congr 1; grind
        have fifteenth : 0 ≤ (p / 15) ^ (n + 1) := Rat.pow_nonneg (by rw [p_eq]; exact Rat.mul_nonneg q₀ t₀)
        have now := Rat.mul_le_mul_of_nonneg_left first fifteenth
        rw [left_succ short, poly]
        refine Rat.le_trans (add_le now next) (le_of_same ?_)
        rw [Rat.pow_succ p (n + 1), ← same]; grind
      · exact fun h => List.cons_ne_nil _ _ h

/-- **What the kernel checks for the upper end** with the three results of its computation. -/
noncomputable def Curve (M h : Nat) (x p₀ : Rat) (as : List Rat) (N : List Nat) (rate start : Nat) : Bool :=
  decide (0 < p₀ ∧ 1 ≤ h ∧ h ≤ M + 1 ∧ p₀ / 15 * x * rate < 1) && ((List.range (h - 1)).all fun n => Nat.beq (nth n N) 0) &&
    Under M N x rate (start * ((grain : Rat)⁻¹ * ((grain : Rat)⁻¹ * (grain : Rat)⁻¹))) p₀ (h - 1) as

theorem left_first {M : Nat} {N : List Nat} {q x rate start : Rat} : ∀ n, n ≤ M → (∀ j < n, nth j N = 0) →
    layerSum M N q x rate start = left M N q x rate start n
  | 0, _, _ => (left_zero ..).symm
  | n + 1, h, free => by
    rw [left_first n (by omega) fun j hj => free j (by omega), left_succ (by omega), free n (by omega)]
    rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.mul_zero, Rat.zero_add]

variable {W : Weights} {d : Nat} {E : Reach} {p₀ : Rat} {as : List Rat}

/-- One computation at `p₀` is good for every smaller `p`, each with its own end. -/
theorem curve_fits (H : Counted W d E (Curve E.errors ((d + 1) / 2) (((E.den : Rat) / E.num) ^ W.top) p₀ as) = true) {p : Rat} (pos : 0 < p) (small : p ≤ p₀) :
    Fits W d E p (p ^ ((d + 1) / 2) * poly as p) = true := by
  refine Counted.fits H pos fun N rate start h => ?_
  rw [Curve, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨p₀pos, one, long, fade⟩, none⟩, under⟩ := h
  have x₀ : (0 : Rat) ≤ ((E.den : Rat) / E.num) ^ W.top := Rat.pow_nonneg (by
    have := ratio_nonneg E.den E.num; exact this)
  have rate₀ : (0 : Rat) ≤ rate := Rat.natCast_nonneg
  have start₀ : (0 : Rat) ≤ start * ((grain : Rat)⁻¹ * ((grain : Rat)⁻¹ * (grain : Rat)⁻¹)) := Rat.mul_nonneg Rat.natCast_nonneg (by decide +kernel)
  refine ⟨Std.lt_of_le_of_lt (Rat.mul_le_mul_of_nonneg_right (Rat.mul_le_mul_of_nonneg_right ?_ x₀) rate₀) fade, ?_⟩
  · rw [Rat.div_def, Rat.div_def]; exact Rat.mul_le_mul_of_nonneg_right small (by decide +kernel)
  · have := under_spec x₀ rate₀ start₀ p₀pos fade (Rat.le_of_lt pos) small as _ under
    rw [show (d + 1) / 2 - 1 + 1 = (d + 1) / 2 by omega] at this
    rw [left_first ((d + 1) / 2 - 1) (by omega) fun j hj => Nat.eq_of_beq_eq_true (none j (List.mem_range.2 hj))]
    exact this

end Memory

/-- **A memory of the rotated surface code with the noise SD6, decoded by `matching` with the weights `W`: one curve.**  For every number of rounds `r ≥ 1`
that fits into the memory of the program and every `p = a / b ≤ p₀`, the answer is another value than the flip of `Z̄` with probability at most
`(r + 1) · p ^ h · (a₀ + a₁ p + a₂ p² + …)` with `h = (d + 1) / 2`. -/
theorem memory_curve {W : Memory.Weights} {d : Nat} {E : Memory.Reach} {p₀ : Rat} {as : List Rat}
    (H : Memory.Counted W d E (Memory.Curve E.errors ((d + 1) / 2) (((E.den : Rat) / E.num) ^ W.top) p₀ as) = true) (r a b long : Nat)
    (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r) (pos : 0 < b) (small : a ≤ b) (top : 0 < p₀) (low : (a : Rat) / b ≤ p₀)
    (fits : 39 * (r + 1) * (d * (d + 1)) + 3 * ((r + 1) * (d ^ 2 - 1)) + long + 11 < 2 ^ 30) (propose : Nat → List Nat) :
    Derives (matching (Memory.heavy W d r).graph (Memory.net d r).n long propose)
      ((memory d r a b).withNoise (Memory.memory_proper odd (by omega) hr pos small))
      ((memory d r a b).withNoise (Memory.memory_proper odd (by omega) hr pos small)).otherAnswer .le
      ((r + 1) * ((a / b) ^ ((d + 1) / 2) * Memory.poly as (a / b))) := by
  have light := Memory.fits_light (Memory.curve_fits H top Rat.le_refl)
  refine Memory.matching_end (w := fun i => W.weight d ((Memory.steps d r).getD i default))
    (fun i => by have := Memory.weight_le (W := W) (d := d) ((Memory.steps d r).getD i default); (try dsimp only); omega) odd (by omega) hr pos small fits ?_ propose
  have numbers {p₀ c : Rat} (F : Memory.Fits W d E p₀ c = true) (low : (a : Rat) / b ≤ p₀) := Memory.net_numbers F odd hd r (ratio_nonneg a b) low
    fun 𝓕 _ hA => (Memory.memory_coupling odd (by omega) hr pos small).cover 𝓕 hA
  have half : (d + 1) / 2 = (d + 1) / 2 - 1 + 1 := by omega
  have p₁ := ratio_nonneg a b
  by_cases zero : (a : Rat) / b = 0
  · have h := numbers (Memory.curve_fits H top Rat.le_refl) low
    have none : ((0 : Rat) / p₀) ^ ((d + 1) / 2) = 0 := by rw [half, Rat.pow_succ, Rat.div_def, Rat.zero_mul, Rat.mul_zero]
    have none' : (0 : Rat) ^ ((d + 1) / 2) = 0 := by rw [half, Rat.pow_succ, Rat.mul_zero]
    exact Rat.le_trans h (Memory.le_of_same (by rw [zero, none, none', Rat.zero_mul, Rat.mul_zero, Rat.mul_zero]))
  · have p₀' : 0 < (a : Rat) / b := by grind
    have h := numbers (Memory.curve_fits H p₀' low) Rat.le_refl
    have one : ((a : Rat) / b / (a / b)) ^ ((d + 1) / 2) = 1 := by
      rw [Rat.div_def, Rat.mul_inv_cancel _ zero, show (1 : Rat) ^ ((d + 1) / 2) = 1 from one_pow _]
    exact Rat.le_trans h (Memory.le_of_same (by rw [one, Rat.mul_one]))

namespace Memory.Ways

/-- What one window of a memory loses at `p`. -/
def least (h m n : Nat) (u v p : Rat) : Rat := (1 - 4 * p / 15) ^ m * (1 - 10 * p / 15) ^ n * (p ^ h * (u - v * p))

/-- **What the kernel checks for the lower end** with the two sums and with the number of the flips. -/
def Least (d m n : Nat) (u v p₀ : Rat) (S₁ S₂ m₄ m₁₀ : Nat) : Bool :=
  decide (0 < p₀ ∧ 4 * p₀ ≤ 1 ∧ m₄ ≤ m ∧ m₁₀ ≤ n ∧ 0 ≤ v ∧ v * p₀ ≤ u ∧ u * 15 ^ ((d + 1) / 2) ≤ S₁ ∧
    (S₂ : Rat) / 65536 ^ (d - (d + 1) / 2) ≤ v * (4 * 15 ^ ((d + 1) / 2 + 1)))

theorem least_window {d s m n : Nat} {u v p₀ p : Rat} (H : Windowed d s (Least d m n u v p₀) = true) (hd : 3 ≤ d) (pos : 0 < p) (small : p ≤ p₀) :
    Window d s p (least ((d + 1) / 2) m n u v p) := by
  obtain ⟨m₄, m₁₀, S₁, S₂, ⟨four, ten⟩, ⟨one, two, zero⟩, h⟩ := windowed_spec H hd
  obtain ⟨-, quarter, le₄, le₁₀, v₀, uv, first, second⟩ := of_decide_eq_true h
  obtain ⟨h, half⟩ : ∃ h, (d + 1) / 2 = h := ⟨_, rfl⟩
  unfold Window
  rw [half] at one two zero first second ⊢
  have x₀ : 0 ≤ p / 15 := by rw [Rat.div_def]; exact Rat.mul_nonneg (Rat.le_of_lt pos) (by decide +kernel)
  have rest : 0 ≤ u - v * p := by have := Rat.mul_le_mul_of_nonneg_left small v₀; grind
  have P₀ : 0 ≤ p ^ h := Rat.pow_nonneg (Rat.le_of_lt pos)
  have same (k : Nat) : (p / 15) ^ k * 15 ^ k = p ^ k := by rw [← mul_pow]; congr 1; grind
  have a := Rat.mul_le_mul_of_nonneg_left first (Rat.pow_nonneg (n := h) x₀)
  have b := Rat.mul_le_mul_of_nonneg_left second (show 0 ≤ (p / 15) ^ (h + 1) / 4 by rw [Rat.div_def]; exact Rat.mul_nonneg (Rat.pow_nonneg x₀) (by decide +kernel))
  have value : p ^ h * (u - v * p) = (p / 15) ^ h * (u * 15 ^ h) - (p / 15) ^ (h + 1) / 4 * (v * (4 * 15 ^ (h + 1))) := by
    rw [show (p / 15) ^ (h + 1) / 4 * (v * (4 * 15 ^ (h + 1))) = v * ((p / 15) ^ (h + 1) * 15 ^ (h + 1)) by grind, same, Rat.pow_succ, ← same h]; grind
  have Q₀ : 0 ≤ (1 - 4 * p / 15) ^ m * (1 - 10 * p / 15) ^ n := Rat.mul_nonneg (Rat.pow_nonneg (by grind)) (Rat.pow_nonneg (by grind))
  refine ⟨m, n, S₁, _, ⟨Nat.le_trans four le₄, Nat.le_trans ten le₁₀⟩, ⟨one, two, zero⟩, pos, by grind, ?_, ?_, ?_⟩
  · exact Rat.mul_nonneg Q₀ (Rat.mul_nonneg P₀ rest)
  · have := Rat.mul_nonneg P₀ rest; grind
  · rw [least, show 4 * (p / 15) = 4 * p / 15 by grind, show 10 * (p / 15) = 10 * p / 15 by grind]
    exact Rat.mul_le_mul_of_nonneg_left (by grind) Q₀

end Memory.Ways

/-- **The same memory with every decoder: one curve from below.**  For every number of rounds `r ≥ 1` and every `p = a / b ≤ p₀`, every decoder answers `⊥` or
another value than the flip of `Z̄` with at least this probability. -/
theorem memory_curve_least {d s m n : Nat} {u v p₀ : Rat} (H : Memory.Ways.Windowed d s (Memory.Ways.Least d m n u v p₀) = true) (r a b : Nat) (odd : d % 2 = 1)
    (hd : 3 ≤ d) (hr : 1 ≤ r) (pos : 0 < b) (small : a ≤ b) (top : 0 < p₀) (low : (a : Rat) / b ≤ p₀) (D : Nat → Option Nat) :
    Derives D ((memory d r a b).withNoise (Memory.memory_proper odd (by omega) hr pos small))
      ((memory d r a b).withNoise (Memory.memory_proper odd (by omega) hr pos small)).noneOrOther .ge
      ((1 - (1 - 2 * Memory.Ways.least ((d + 1) / 2) m n u v (a / b)) ^ ((r + 1) / (s + 1))) / 2) := by
  refine Loses.derives _ ?_ D
  have half : (d + 1) / 2 = (d + 1) / 2 - 1 + 1 := by omega
  have p₁ := ratio_nonneg a b
  by_cases zero : (a : Rat) / b = 0
  · have h := memory_loses (Memory.Ways.least_window H hd top Rat.le_refl) r a b odd hd hr pos low small
    have none : ((0 : Rat) / p₀) ^ ((d + 1) / 2) = 0 := by rw [half, Rat.pow_succ, Rat.div_def, Rat.zero_mul, Rat.mul_zero]
    have none₀ : (0 : Rat) ^ ((d + 1) / 2) = 0 := by rw [half, Rat.pow_succ, Rat.mul_zero]
    have none' : Memory.Ways.least ((d + 1) / 2) m n u v 0 = 0 := by
      rw [Memory.Ways.least, none₀, Rat.zero_mul, Rat.mul_zero]
    rw [zero, none, Rat.mul_zero] at h
    rw [zero, none']
    exact h
  · have p₀' : 0 < (a : Rat) / b := by grind
    have h := memory_loses (Memory.Ways.least_window H hd p₀' low) r a b odd hd hr pos Rat.le_refl small
    have one : ((a : Rat) / b / (a / b)) ^ ((d + 1) / 2) = 1 := by
      rw [Rat.div_def, Rat.mul_inv_cancel _ zero, show (1 : Rat) ^ ((d + 1) / 2) = 1 from one_pow _]
    rw [one, Rat.mul_one] at h
    exact h

end LerProof
