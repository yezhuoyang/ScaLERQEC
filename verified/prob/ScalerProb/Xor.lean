import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Ring.Parity
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
# XOR and signs

Output bits are XORs of many bits. Signs turn XORs into products: `sgn (a ^^ b) = sgn a * sgn b`.
-/

namespace ScalerProb

open Finset

variable {ι κ β : Type*}

/-- `-1` for `true` and `1` for `false`. -/
def sgn (b : Bool) : ℝ := if b then -1 else 1

@[simp] theorem sgn_false : sgn false = 1 := rfl
@[simp] theorem sgn_true : sgn true = -1 := rfl

theorem sgn_xor (a b : Bool) : sgn (a ^^ b) = sgn a * sgn b := by cases a <;> cases b <;> simp

theorem sgn_injective : Function.Injective sgn := fun a b h => by
  cases a <;> cases b <;> simp_all <;> norm_num at h

theorem sgn_odd (n : ℕ) : sgn (decide (Odd n)) = (-1) ^ n := by
  rcases Nat.even_or_odd n with h | h
  · rw [h.neg_one_pow, decide_eq_false (Nat.not_odd_iff_even.2 h), sgn_false]
  · rw [h.neg_one_pow, decide_eq_true h, sgn_true]

/-- The XOR of the bits `f c` over all `c`: true if an odd number of them are true. -/
def xorAll [Fintype ι] (f : ι → Bool) : Bool := decide (Odd #{c | f c})

theorem sgn_xorAll [Fintype ι] (f : ι → Bool) : sgn (xorAll f) = ∏ c, sgn (f c) := by
  rw [xorAll, sgn_odd]
  simp only [sgn, prod_ite, prod_const, one_pow, mul_one]

/-- `(a XOR over all c) AND b`. -/
theorem sgn_xorAll_and [Fintype ι] (f : ι → Bool) (b : Bool) :
    sgn (xorAll f && b) = ∏ c, sgn (f c && b) := by
  cases b
  · simp
  · simp [sgn_xorAll]

/-! ### Characters of bit vectors -/

/-- `(-1)^(a · x)`, where `a · x` is the XOR of `a i ∧ x i`. -/
def chi [Fintype κ] (a x : κ → Bool) : ℝ := sgn (xorAll fun i => a i && x i)

theorem chi_eq_prod [Fintype κ] (a x : κ → Bool) : chi a x = ∏ i, sgn (a i && x i) := sgn_xorAll _

theorem chi_or [Fintype κ] (a x : κ → Bool) : chi a x = 1 ∨ chi a x = -1 := by
  unfold chi; cases xorAll fun i => a i && x i <;> simp

theorem chi_comm [Fintype κ] (a x : κ → Bool) : chi a x = chi x a := by
  simp only [chi, Bool.and_comm]

@[simp] theorem chi_zero_right [Fintype κ] (a : κ → Bool) : chi a (fun _ => false) = 1 := by
  simp [chi_eq_prod]

@[simp] theorem chi_zero_left [Fintype κ] (x : κ → Bool) : chi (fun _ => false) x = 1 := by
  simp [chi_eq_prod]

theorem chi_xor [Fintype κ] (a x y : κ → Bool) : chi a (fun i => x i ^^ y i) = chi a x * chi a y := by
  simp only [chi_eq_prod, ← prod_mul_distrib, ← sgn_xor, Bool.and_xor_distrib_left]

/-- A character of the XOR of those `v c` for which `x c` is set. -/
theorem chi_xorAll [Fintype ι] [Fintype κ] (a : κ → Bool) (x : ι → Bool) (v : ι → κ → Bool) :
    chi a (fun b => xorAll fun c => x c && v c b) = ∏ c, if x c then chi a (v c) else 1 := by
  simp only [chi_eq_prod, Bool.and_comm (a _), sgn_xorAll_and]
  rw [prod_comm]
  refine prod_congr rfl fun c _ => ?_
  cases x c <;> simp

theorem sum_prod_bool [Fintype κ] [DecidableEq κ] (F : κ → Bool → ℝ) :
    ∑ a : κ → Bool, ∏ i, F i (a i) = ∏ i, (F i false + F i true) := by
  have := (prod_univ_sum (fun _ : κ => (univ : Finset Bool)) F).symm
  rw [Fintype.piFinset_univ] at this
  rw [this]
  exact prod_congr rfl fun i _ => by simp [add_comm]

/-- Different characters are orthogonal. -/
theorem sum_chi_mul_chi [Fintype κ] [DecidableEq κ] (x y : κ → Bool) :
    ∑ a, chi a x * chi a y = if x = y then 2 ^ Fintype.card κ else 0 := by
  rw [sum_congr rfl fun a _ => by rw [← chi_xor, chi_eq_prod],
    sum_prod_bool fun i b => sgn (b && (x i ^^ y i))]
  split_ifs with hxy
  · subst hxy
    simp only [Bool.xor_self, Bool.and_false, sgn_false, prod_const, card_univ]
    norm_num
  · obtain ⟨i, hi⟩ := Function.ne_iff.1 hxy
    refine prod_eq_zero (mem_univ i) ?_
    have : (x i ^^ y i) = true := by simpa using hi
    simp [this]

/-- Fourier inversion on bit vectors. -/
theorem fourier_inversion [Fintype κ] [DecidableEq κ] (f : (κ → Bool) → ℝ) (y : κ → Bool) :
    ∑ a, (∑ x, f x * chi a x) * chi a y = 2 ^ Fintype.card κ * f y := by
  simp only [sum_mul, mul_assoc]
  rw [sum_comm]
  simp only [← mul_sum, sum_chi_mul_chi]
  simp [mul_comm]

end ScalerProb
