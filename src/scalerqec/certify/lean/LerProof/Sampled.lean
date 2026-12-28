import LerProof.Rules
/-!
# What a sample proves

For some circuits no search finds a useful bound.  Then one can still run the circuit with its decoder many times and count
the failures.  A sample never proves that the logical error rate is small, because the shots may have been lucky.  What it
does prove is a statement about chances:

*If the logical error rate were larger than `u`, then at most `k` failures in `n` independent shots would have had at most
the probability `δ`.*

The least number `u` with this property is the upper limit of Clopper and Pearson.  The proof has three steps.

* `atMost f n k` is the probability of at most `k` failures in `n` shots if each shot fails with probability `f`.
  `Circuit.shots_atMost` says that this is right for the runs of a circuit, and `atMost_anti` that it falls when `f` grows.
* `tailOk` computes an upper bound for `atMost u n k`.  Its time depends on `k` and hardly on `n`.
* `Circuit.sampled` puts both together.

`Circuit.confidence` tells what such limits are worth: a tool that reports a limit after every sample, whatever the number of
failures was, reports one below the true rate with a probability of at most `δ`.

That the shots were independent runs of this circuit, and that `k` of them failed, cannot be proved here.  These two facts
come from the program that took the sample.
-/
namespace LerProof
open DecoderProof

/-! ## At most `k` failures -/

/-- The probability that at most `k` of `n` independent shots fail, if each of them fails with probability `f`. -/
def atMost (f : Rat) : Nat → Nat → Rat
  | 0, _ => 1
  | n + 1, 0 => (1 - f) * atMost f n 0
  | n + 1, k + 1 => (1 - f) * atMost f n (k + 1) + f * atMost f n k

/-- A probability is not negative. -/
theorem atMost_nonneg {f : Rat} (h₀ : 0 ≤ f) (h₁ : f ≤ 1) (n k : Nat) : 0 ≤ atMost f n k := by
  have q₀ : 0 ≤ 1 - f := by grind
  induction n generalizing k with
  | zero => exact (by decide : (0 : Rat) ≤ 1)
  | succ n ih =>
    cases k with
    | zero => exact Rat.mul_nonneg q₀ (ih 0)
    | succ k => exact Rat.add_nonneg (Rat.mul_nonneg q₀ (ih _)) (Rat.mul_nonneg h₀ (ih k))

/-- It is more likely if one more failure is allowed. -/
theorem atMost_le_succ {f : Rat} (h₀ : 0 ≤ f) (h₁ : f ≤ 1) (n k : Nat) : atMost f n k ≤ atMost f n (k + 1) := by
  have q₀ : 0 ≤ 1 - f := by grind
  induction n generalizing k with
  | zero => exact Rat.le_refl
  | succ n ih =>
    have good := Rat.mul_le_mul_of_nonneg_left (ih k) q₀
    cases k with
    | zero => have := Rat.mul_nonneg h₀ (atMost_nonneg h₀ h₁ n 0); simp only [atMost]; grind
    | succ k => have bad := Rat.mul_le_mul_of_nonneg_left (ih k) h₀; simp only [atMost]; grind

/-- **The larger the error rate, the less likely are few failures.** -/
theorem atMost_anti {f g : Rat} (h₀ : 0 ≤ f) (h : f ≤ g) (h₁ : g ≤ 1) (n k : Nat) : atMost g n k ≤ atMost f n k := by
  have f₁ := Rat.le_trans h h₁
  have g₀ := Rat.le_trans h₀ h
  have d₀ : 0 ≤ g - f := by grind
  induction n generalizing k with
  | zero => exact Rat.le_refl
  | succ n ih =>
    have good := Rat.mul_le_mul_of_nonneg_left (ih k) (show 0 ≤ 1 - g by grind)
    cases k with
    | zero => have := Rat.mul_nonneg d₀ (atMost_nonneg h₀ f₁ n 0); simp only [atMost]; grind
    | succ k =>
      have bad := Rat.mul_le_mul_of_nonneg_left (ih k) g₀
      have := Rat.mul_le_mul_of_nonneg_left (atMost_le_succ h₀ f₁ n k) d₀
      simp only [atMost]; grind

/-! ## Independent shots -/

/-- Expected value of `g` for the results of `n` independent shots, where `E` gives the expected value for one shot. -/
def shots {α : Type} (E : (α → Rat) → Rat) : Nat → (List α → Rat) → Rat
  | 0, g => g []
  | n + 1, g => E fun a => shots E n fun l => g (a :: l)

section
variable {α : Type} {E : (α → Rat) → Rat} {fails : α → Bool} {f : Rat}

/-- Larger values have a larger expected value. -/
theorem shots_mono (mono : ∀ g h : α → Rat, (∀ a, g a ≤ h a) → E g ≤ E h) {n : Nat} {g h : List α → Rat}
    (le : ∀ l, l.length = n → g l ≤ h l) : shots E n g ≤ shots E n h := by
  induction n generalizing g h with
  | zero => exact le [] rfl
  | succ n ih => exact mono _ _ fun a => ih fun l hl => le (a :: l) (by simp [hl])

variable (mix : ∀ x y, E (fun a => if fails a then x else y) = f * x + (1 - f) * y)
include mix

/-- A constant is its own expected value. -/
theorem shots_const (c : Rat) (n : Nat) : shots E n (fun _ => c) = c := by
  have one : E (fun _ => c) = c := by simpa using (mix c c).trans (by grind)
  induction n with
  | zero => rfl
  | succ n ih => simp only [shots, ih, one]

/-- If one shot fails with probability `f`, then at most `k` of `n` shots fail with probability `atMost f n k`. -/
theorem shots_atMost (n k : Nat) : shots E n (fun l => if l.countP fails ≤ k then 1 else 0) = atMost f n k := by
  induction n generalizing k with
  | zero => simp [shots, atMost]
  | succ n ih =>
    have first (a : α) : shots E n (fun l => if (a :: l).countP fails ≤ k then (1 : Rat) else 0) =
        if fails a then (match k with | 0 => 0 | k + 1 => atMost f n k) else atMost f n k := by
      cases h : fails a
      · simp [h, ih]
      · cases k with
        | zero => simp [h, shots_const mix]
        | succ k => simp [h, ih]
    rw [shots, funext first, mix]
    cases k <;> simp only [atMost] <;> grind

/-- **Confidence.**  Let `limit k` be reported after `k` failures.  If each limit below the true rate `f` needs an event of
probability `δ` or less, then a limit below the true rate is reported with probability `δ` or less. -/
theorem shots_confidence (mono : ∀ g h : α → Rat, (∀ a, g a ≤ h a) → E g ≤ E h) {n : Nat} {limit : Nat → Rat} {δ : Rat}
    (h₀ : 0 ≤ δ) (h : ∀ k, limit k < f → atMost f n k ≤ δ) :
    shots E n (fun l => if limit (l.countP fails) < f then 1 else 0) ≤ δ := by
  -- look at samples with at most `m` failures, for one `m` after the other
  have upTo (m : Nat) : shots E n (fun l => if limit (l.countP fails) < f ∧ l.countP fails ≤ m then 1 else 0) ≤ δ := by
    have wrong (m : Nat) (hm : limit m < f) :
        shots E n (fun l => if limit (l.countP fails) < f ∧ l.countP fails ≤ m then 1 else 0) ≤ δ := by
      refine Rat.le_trans (shots_mono mono fun l _ => ?_) (shots_atMost mix n m ▸ h m hm)
      split <;> split <;> grind
    induction m with
    | zero =>
      by_cases hm : limit 0 < f
      · exact wrong 0 hm
      · refine Rat.le_trans (shots_mono mono (h := fun _ => 0) fun l _ => ?_) (by rw [shots_const mix]; exact h₀)
        split <;> grind
    | succ m ih =>
      by_cases hm : limit (m + 1) < f
      · exact wrong _ hm
      · refine Rat.le_trans (shots_mono mono fun l _ => ?_) ih
        split <;> split <;> grind
  refine Rat.le_trans (shots_mono mono fun l hl => ?_) (upTo n)
  have := List.countP_le_length (p := fails) (l := l)
  simp [show l.countP fails ≤ n by omega]
end

/-! ## A bound for the kernel to compute

Let `t i` be the probability of exactly `i` failures in `n` shots.  Then `t 0 = (1 - u) ^ n`, and `t (i + 1) = r i * t i`
with `r i = (n - i) * u / ((i + 1) * (1 - u))`, so

    atMost u n k = (1 - u) ^ n * (1 + r 0 * (1 + r 1 * (1 + … (1 + r (k - 1)))))

`Tail.later` evaluates the brackets from the inside, and `Tail.squares` the power.  Each division is rounded up, so the
result is an upper bound.  The brackets can be as large as `e ^ (n * u)` and the power as small as `e ^ (- n * u)`.  So the
unit for the power is chosen after the brackets are known, and the kernel multiplies such long numbers quickly. -/

/-- `force` for compiled code. -/
def forceCode {α : Type} (n : Nat) (f : Nat → α) : α := f n

/-- Both forms of `force` agree. -/
@[csimp] theorem force_code : @force = @forceCode := by funext α n f; exact force_eq n f

namespace Tail

/-- `⌈x / y⌉`, or one more. -/
def divUp (x y : Nat) : Nat := Nat.succ (Nat.div x y)

/-- One bracket after the other, for `u = a / (a + b)`.  If the terms after `t k` add up to `g / one * t k` or less, then
those after `t 0` add up to `later n a b one k g / one * t 0` or less. -/
def later (n a b one k : Nat) : Nat → Nat :=
  Nat.rec (fun g => g) (fun i ih g =>
    force (divUp (Nat.mul (Nat.add one g) (Nat.mul (Nat.sub n i) a)) (Nat.mul (Nat.succ i) b)) ih) k

/-- Repeated squaring with the unit `1 / N`.  If `y / N` is an upper bound for the power of `x / N` whose exponent has the
bits of `n` from number `i` on, then `squares N x n i y / N` is one for `(x / N) ^ n`. -/
def squares (N x n i : Nat) : Nat → Nat :=
  Nat.rec (fun y => y) (fun i ih y =>
    force (divUp (Nat.mul y y) N) fun y => cond (Nat.testBit n i) (force (divUp (Nat.mul y x) N) ih) (ih y)) i

end Tail

open Tail in
/-- `atMost (u₁ / u₂) n k ≤ d₁ / d₂`, computed with an upper bound.  Let `T / one` be the value of the brackets.  Then the
power has to be at most `d₁ * one / (T * d₂)`, so `1 / (T * d₂)` is a suitable unit for it. -/
def tailOk (n k u₁ u₂ d₁ d₂ : Nat) : Bool :=
  let one := Nat.pow 2 128
  let b := Nat.sub u₂ u₁
  Nat.blt u₁ u₂ && Nat.blt 0 d₂ &&
  force (Nat.add one (later n u₁ b one k 0)) fun T =>
  force (Nat.mul T d₂) fun N =>
  Nat.ble (squares N (divUp (Nat.mul b N) u₂) n (Nat.succ (Nat.log2 n)) N) (Nat.mul d₁ one)

/-- The probability that exactly `k` of `n` independent shots fail. -/
def exactly (f : Rat) : Nat → Nat → Rat
  | 0, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, 0 => (1 - f) * exactly f n 0
  | n + 1, k + 1 => (1 - f) * exactly f n (k + 1) + f * exactly f n k

theorem exactly_nonneg {f : Rat} (h₀ : 0 ≤ f) (h₁ : f ≤ 1) (n k : Nat) : 0 ≤ exactly f n k := by
  have q₀ : 0 ≤ 1 - f := by grind
  induction n generalizing k with
  | zero => cases k <;> simp only [exactly] <;> decide
  | succ n ih =>
    cases k with
    | zero => exact Rat.mul_nonneg q₀ (ih 0)
    | succ k => exact Rat.add_nonneg (Rat.mul_nonneg q₀ (ih _)) (Rat.mul_nonneg h₀ (ih k))

/-- No failure at all. -/
private theorem none_fails (f : Rat) (n : Nat) : exactly f n 0 = (1 - f) ^ n ∧ atMost f n 0 = (1 - f) ^ n := by
  induction n with
  | zero => exact ⟨(Rat.pow_zero _).symm, (Rat.pow_zero _).symm⟩
  | succ n ih => simp only [exactly, atMost, ih, Rat.pow_succ]; grind

/-- At most `k + 1` failures are at most `k` or exactly `k + 1`. -/
theorem atMost_succ (f : Rat) (n k : Nat) : atMost f n (k + 1) = atMost f n k + exactly f n (k + 1) := by
  induction n generalizing k with
  | zero => simp only [atMost, exactly]; grind
  | succ n ih =>
    cases k with
    | zero => have := none_fails f n; simp only [atMost, exactly, ih]; grind
    | succ k => simp only [atMost, exactly, ih]; grind

/-- Each term from the one before. -/
theorem exactly_succ (f : Rat) (n k : Nat) :
    ((k : Rat) + 1) * (1 - f) * exactly f n (k + 1) = ((n : Rat) - k) * f * exactly f n k := by
  induction n generalizing k with
  | zero => cases k <;> simp only [exactly] <;> grind
  | succ n ih =>
    have now := ih k
    cases k with
    | zero => simp only [exactly]; grind
    | succ k => have last := ih k; simp only [exactly]; grind

namespace Tail

theorem le_divUp (x : Nat) {y : Nat} (hy : 0 < y) : (x : Rat) ≤ y * (divUp x y : Nat) := by
  exact_mod_cast Nat.le_of_lt (Nat.lt_mul_div_succ x hy)

private theorem later_sound {n a b one : Nat} (hb : 0 < b) {u V : Rat} (h₀ : 0 ≤ u) (h₁ : u ≤ 1) (hu : u * (a + b) = a)
    (k g : Nat) (h : V * one ≤ atMost u n k * one + g * exactly u n k) :
    V * one ≤ (one + (later n a b one k g : Nat)) * (1 - u) ^ n := by
  induction k generalizing g with
  | zero =>
    obtain ⟨e₁, e₂⟩ := none_fails u n
    rw [e₁, e₂] at h
    show V * one ≤ (one + g) * (1 - u) ^ n
    grind
  | succ i ih =>
    have step : later n a b one (i + 1) g = later n a b one i (divUp ((one + g) * ((n - i) * a)) ((i + 1) * b)) :=
      force_eq (divUp ((one + g) * ((n - i) * a)) ((i + 1) * b)) (later n a b one i)
    rw [step]
    refine ih _ (Rat.le_trans h ?_)
    have hB : 0 < (i + 1) * b := Nat.mul_pos (Nat.succ_pos i) hb
    have up := le_divUp ((one + g) * ((n - i) * a)) hB
    generalize divUp ((one + g) * ((n - i) * a)) ((i + 1) * b) = g' at up
    have now := exactly_nonneg h₀ h₁ n i
    have next := exactly_succ u n i
    rw [atMost_succ]
    suffices ((one : Rat) + g) * exactly u n (i + 1) ≤ g' * exactly u n i by grind
    generalize exactly u n (i + 1) = F at *
    generalize exactly u n i = E at *
    -- the next term, without divisions
    have few : (n : Rat) ≤ i + (n - i : Nat) := by exact_mod_cast (show n ≤ i + (n - i) by omega)
    have next : ((i : Rat) + 1) * b * F ≤ (n - i : Nat) * a * E := by
      have scaled : ((i : Rat) + 1) * b * F = (n - i) * a * E := by
        have : ((i : Rat) + 1) * ((1 - u) * (a + b)) * F = (n - i) * (u * (a + b)) * E := by grind
        rwa [show (1 - u) * ((a : Rat) + b) = b by grind, hu] at this
      have := Rat.mul_le_mul_of_nonneg_right (Rat.mul_le_mul_of_nonneg_right few (Rat.natCast_nonneg (a := a))) now
      grind
    have hB : (0 : Rat) < (i + 1) * b := by exact_mod_cast hB
    refine Rat.le_of_mul_le_mul_left ?_ hB
    have wide : (0 : Rat) ≤ one + g := by exact_mod_cast Nat.zero_le (one + g)
    have h₂ := Rat.mul_le_mul_of_nonneg_left next wide
    have h₃ := Rat.mul_le_mul_of_nonneg_right up now
    simp only [Rat.natCast_mul, Rat.natCast_add] at h₃
    grind

private theorem squares_sound {N x : Nat} (hN : 0 < N) {q : Rat} (h₀ : 0 ≤ q) (hx : q * N ≤ x) (n i y : Nat)
    (hy : q ^ (n >>> i) * N ≤ y) : q ^ n * N ≤ (squares N x n i y : Nat) := by
  have times {i j y z : Nat} (hy : q ^ i * N ≤ y) (hz : q ^ j * N ≤ z) : q ^ (i + j) * N ≤ (divUp (y * z) N : Nat) := by
    have hN' : (0 : Rat) < N := Rat.natCast_pos.2 hN
    have up := le_divUp (y * z) hN
    have a := Rat.mul_le_mul_of_nonneg_left hz (Rat.mul_nonneg (Rat.pow_nonneg h₀ (n := i)) (Rat.le_of_lt hN'))
    have b := Rat.mul_le_mul_of_nonneg_right hy (Rat.natCast_nonneg (a := z))
    refine Rat.le_of_mul_le_mul_left ?_ hN'
    rw [Lean.Grind.Semiring.pow_add]
    rw [Rat.natCast_mul] at up
    grind
  induction i generalizing y with
  | zero => exact hy
  | succ i ih =>
    have double := times hy hy
    have bit : n >>> i = (n >>> (i + 1) + n >>> (i + 1)) + (n.testBit i).toNat := by
      rw [Nat.shiftRight_succ, Nat.testBit_eq_decide_div_mod_eq, ← Nat.shiftRight_eq_div_pow]
      by_cases h : n >>> i % 2 = 1 <;> simp [h] <;> omega
    show _ ≤ ((force (divUp (y * y) N) _ : Nat) : Rat)
    rw [force_eq]
    cases e : n.testBit i with
    | false => rw [e] at bit; exact ih _ (bit ▸ double)
    | true =>
      show _ ≤ ((force (divUp (divUp (y * y) N * x) N) _ : Nat) : Rat)
      rw [force_eq]
      rw [e] at bit
      exact ih _ (bit ▸ times double (by rw [show true.toNat = 1 from rfl, Rat.pow_one]; exact hx))

end Tail

open Tail in
/-- **The computation is right.** -/
theorem tailOk_sound {n k u₁ u₂ d₁ d₂ : Nat} (h : tailOk n k u₁ u₂ d₁ d₂ = true) :
    atMost ((u₁ : Rat) / u₂) n k ≤ (d₁ : Rat) / d₂ := by
  simp only [tailOk, force_eq, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, Nat.sub_eq, Nat.add_eq, Nat.mul_eq] at h
  obtain ⟨⟨less, hd⟩, h⟩ := h
  have hb : 0 < u₂ - u₁ := by omega
  have hu₂ : 0 < u₂ := by omega
  have pos : 0 < Nat.pow 2 128 := by decide
  generalize Nat.pow 2 128 = one at *
  obtain ⟨h₀, h₁⟩ := ratio_unit hu₂ (Nat.le_of_lt less)
  have part : (u₁ : Rat) / u₂ * u₂ = u₁ := Rat.div_mul_cancel (Rat.ne_of_gt (Rat.natCast_pos.2 hu₂))
  have split : (u₂ : Rat) = u₁ + (u₂ - u₁ : Nat) := by exact_mod_cast (show u₂ = u₁ + (u₂ - u₁) by omega)
  generalize (u₁ : Rat) / u₂ = u at *
  generalize u₂ - u₁ = b at *
  -- the brackets
  have sum := later_sound (V := atMost u n k) (n := n) (one := one) hb h₀ h₁ (by rwa [← split]) k 0
    (by rw [show ((0 : Nat) : Rat) = 0 from rfl]; grind)
  obtain ⟨T, hT⟩ : ∃ T, T = one + later n u₁ b one k 0 := ⟨_, rfl⟩
  rw [← hT] at h
  have hT : (T : Rat) = one + (later n u₁ b one k 0 : Nat) := by exact_mod_cast hT
  rw [← hT] at sum
  -- the power
  have hN : 0 < T * d₂ := Nat.mul_pos (by omega) hd
  have base : (1 - u) * (T * d₂ : Nat) ≤ (divUp (b * (T * d₂)) u₂ : Nat) := by
    have up := le_divUp (b * (T * d₂)) hu₂
    refine Rat.le_of_mul_le_mul_left ?_ (Rat.natCast_pos.2 hu₂)
    rwa [← Rat.mul_assoc, show (u₂ : Rat) * (1 - u) = b by grind, ← Rat.natCast_mul]
  have power := squares_sound hN (by grind) base n (n.log2 + 1) (T * d₂) (by
    rw [Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt Nat.lt_log2_self, Rat.pow_zero, Rat.one_mul]; exact Rat.le_refl)
  have power : (1 - u) ^ n * (T * d₂ : Nat) ≤ (d₁ * one : Nat) := Rat.le_trans power (by exact_mod_cast h)
  -- both together, and the units cancel
  have d₀ : (0 : Rat) < d₂ := Rat.natCast_pos.2 hd
  have T₀ : (0 : Rat) < T := Rat.natCast_pos.2 (by omega)
  have one₀ : (0 : Rat) < one := Rat.natCast_pos.2 pos
  have both := Rat.le_trans (Rat.mul_le_mul_of_nonneg_right sum (Rat.natCast_nonneg (a := T * d₂)))
    (by rw [Rat.mul_assoc]; exact Rat.mul_le_mul_of_nonneg_left power (Rat.le_of_lt T₀))
  simp only [Rat.natCast_mul] at both
  refine Rat.le_of_mul_le_mul_right (c := d₂ * (T * one)) ?_ (Rat.mul_pos d₀ (Rat.mul_pos T₀ one₀))
  rw [← Rat.mul_assoc (_ / _), Rat.div_mul_cancel (Rat.ne_of_gt d₀)]
  grind

/-- An error rate above the limit makes few failures unlikely. -/
theorem atMost_of_tailOk {n k u₁ u₂ d₁ d₂ : Nat} (ok : tailOk n k u₁ u₂ d₁ d₂ = true) {f : Rat} (h : (u₁ : Rat) / u₂ < f)
    (h₁ : f ≤ 1) : atMost f n k ≤ (d₁ : Rat) / d₂ :=
  Rat.le_trans (atMost_anti (ratio_nonneg u₁ u₂) (Rat.le_of_lt h) h₁ n k) (tailOk_sound ok)

/-! ## Shots of a circuit -/

namespace Circuit
variable {C : Circuit}

/-- Expected value of `g` for the results of `n` independent runs of the circuit.  The result of a run is the difference to
the run without faults. -/
def shots (C : Circuit) : Nat → (List PauliFrame → Rat) → Rat := LerProof.shots fun g => outcome C.den g C.ops .none

/-- The decoder `D` fails in a run with the result `s`. -/
def fails (C : Circuit) (D : Nat → Nat) (s : PauliFrame) : Bool := D (parities s.m C.detectors) != parities s.m C.observables

/-- Expected values at the end of a circuit are linear. -/
private theorem outcome_linear (den : Nat) (g : PauliFrame → Rat) (x y : Rat) (ops : List Op) (s : PauliFrame) :
    outcome den (fun s => x * g s + y) ops s = x * outcome den g ops s + y := by
  have one (g : PauliFrame → Rat) (s : PauliFrame) (l : List Fault) (rest : Rat) :
      oneOf den (fun s => x * g s + y) s l rest = x * oneOf den g s l rest + rest * y := by
    induction l generalizing rest with
    | nil => simp only [oneOf]; grind
    | cons a l ih => simp only [oneOf, ih]; grind
  induction ops generalizing s with
  | nil => rfl
  | cons op ops ih =>
    cases op with
    | noise l => simp only [outcome, funext ih, one]; grind
    | _ => exact ih _

/-- A value that depends on success or failure only. -/
private theorem mix (C : Circuit) (D : Nat → Nat) (x y : Rat) :
    outcome C.den (fun s => if C.fails D s then x else y) C.ops .none = C.ler D * x + (1 - C.ler D) * y := by
  have split : (fun s => if C.fails D s then x else y) =
      fun s => (x - y) * (if D (parities s.m C.detectors) = parities s.m C.observables then 0 else 1) + y := by
    funext s
    by_cases h : D (parities s.m C.detectors) = parities s.m C.observables <;> simp [fails, h] <;> grind
  rw [split, outcome_linear, ← ler]; grind

/-- **What `atMost` means.**  In `n` independent runs of the circuit, the decoder `D` fails at most `k` times with the
probability `atMost (C.ler D) n k`. -/
theorem shots_atMost (C : Circuit) (D : Nat → Nat) (n k : Nat) :
    C.shots n (fun runs => if runs.countP (C.fails D) ≤ k then 1 else 0) = atMost (C.ler D) n k :=
  LerProof.shots_atMost (C.mix D) n k

/-- **Confidence.**  Let `limit k` be reported after `k` failures in `n` runs, for example the limits of `Circuit.sampled`
with the same `δ` for all `k`.  A limit below the logical error rate is then reported with probability `δ` or less. -/
theorem confidence (hC : C.Proper) (D : Nat → Nat) {n : Nat} {limit : Nat → Rat} {δ : Rat} (h₀ : 0 ≤ δ)
    (h : ∀ k, limit k < C.ler D → atMost (C.ler D) n k ≤ δ) :
    C.shots n (fun runs => if limit (runs.countP (C.fails D)) < C.ler D then 1 else 0) ≤ δ := by
  refine shots_confidence (C.mix D) (fun g h le => ?_) h₀ h
  have view (g : PauliFrame → Rat) : outcome C.den g C.ops .none = (program C.den C.ops).E (fun r => g r.frame) ⟨.none, 0⟩ :=
    (program_E C.den C.ops (fun r => g r.frame) ⟨.none, 0⟩).symm
  rw [view, view]
  exact Cmd.E_mono hC.fair (fun r => le r.frame) _

/-- A logical error rate is at most one. -/
theorem ler_le_one (hC : C.Proper) (D : Nat → Nat) : C.ler D ≤ 1 := by
  have all := C.expect_not fun s l => D s ≠ l
  have rest : 0 ≤ C.expect fun s l => ind (¬ D s ≠ l) := by
    rw [C.expect_eq]
    have := Cmd.E_mono hC.fair (φ := fun _ => 0) (ψ := fun r : Run => ind (¬ D (parities r.frame.m C.detectors) ≠
      parities r.frame.m C.observables)) (fun _ => ind_nonneg _) ⟨.none, 0⟩
    rwa [Cmd.E_const] at this
  rw [ler_expect]; grind

/-- The faults of the operation have at most the total probability one. -/
noncomputable def fairOp (den : Nat) (op : Op) : Bool :=
  Op.rec (fun _ => true) (fun _ => true) (fun _ _ => true) (fun _ _ => true) (fun _ => true) (fun _ _ => true)
    (fun faults => Nat.ble (List.rec 0 (fun a _ sum => Nat.add a.p sum) faults) den) op

/-- `fairOp` for all operations. -/
noncomputable def fairOk (den : Nat) (ops : List Op) : Bool :=
  List.rec true (fun op _ ih => cond (fairOp den op) ih false) ops

private theorem fairOk_cons (den : Nat) (op : Op) (ops : List Op) :
    fairOk den (op :: ops) = (fairOp den op && fairOk den ops) := by
  show cond (fairOp den op) (fairOk den ops) false = _
  cases fairOp den op <;> rfl

/-- The check can be done in parts. -/
theorem fairOk_append {den : Nat} {ops more : List Op} (h : fairOk den ops = true) (rest : fairOk den more = true) :
    fairOk den (ops ++ more) = true := by
  induction ops with
  | nil => exact rest
  | cons op ops ih =>
    rw [fairOk_cons, Bool.and_eq_true] at h
    rw [List.cons_append, fairOk_cons, Bool.and_eq_true]
    exact ⟨h.1, ih h.2⟩

/-- The probabilities in the circuit are proper if the check passes. -/
theorem proper_of_ok (pos : Nat.blt 0 C.den = true) (h : fairOk C.den C.ops = true) : C.Proper := by
  refine ⟨Nat.blt_eq.mp pos, fun faults mem => ?_⟩
  generalize C.ops = ops at *
  induction ops with
  | nil => cases mem
  | cons op ops ih =>
    rw [fairOk_cons, Bool.and_eq_true] at h
    rcases List.mem_cons.1 mem with rfl | mem
    · have sum (l : List Fault) : (l.map Fault.p).sum = List.rec 0 (fun a _ sum => Nat.add a.p sum) l := by
        induction l with
        | nil => rfl
        | cons a l ih => rw [List.map_cons, List.sum_cons, ih]; rfl
      rw [sum]; exact Nat.le_of_ble_eq_true h.1
    · exact ih h.2 mem

/-- **What a sample proves.**  If the logical error rate were larger than `u₁ / u₂`, then at most `k` failures in `n`
independent runs would have a probability of at most `d₁ / d₂`. -/
theorem sampled (hC : C.Proper) {n k u₁ u₂ d₁ d₂ : Nat} (ok : tailOk n k u₁ u₂ d₁ d₂ = true) {D : Nat → Nat}
    (h : (u₁ : Rat) / u₂ < C.ler D) : atMost (C.ler D) n k ≤ (d₁ : Rat) / d₂ :=
  atMost_of_tailOk ok h (C.ler_le_one hC D)

end Circuit

end LerProof
