import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Linarith
/-!
# How many unseen sets go over several rounds

An unseen set of errors `x` says for each of `n` qubits in which of `r` rounds it has an error.  Put together in one round, it is an unseen set `y` of
qubits.  With a weight `v` for each error, all `x` that give `y` have together `odd ^ |y| · even ^ (n − |y|)`: a product over the qubits.  So the few
sets `y` of one round bound the number of all sets `x`: `few_over_rounds`.
-/
namespace LogicalQ.Layers
open Finset
variable {n r : ℕ}

/-- The weight of all ways to have an error in an odd number, or in an even number, of `r` rounds. -/
noncomputable def odd (v : ℝ) (r : ℕ) : ℝ := ((1 + v) ^ r - (1 - v) ^ r) / 2
noncomputable def even (v : ℝ) (r : ℕ) : ℝ := ((1 + v) ^ r + (1 - v) ^ r) / 2

/-- The rounds with an error. -/
def size (b : Fin r → Bool) : ℕ := ∑ t, (b t).toNat
/-- Is this number odd? -/
def parity (b : Fin r → Bool) : Bool := size b % 2 = 1

theorem size_cons (a : Bool) (b : Fin r → Bool) : size (Fin.cons a b : Fin (r + 1) → Bool) = a.toNat + size b := by
  rw [size, size, Fin.sum_univ_succ]; rfl

theorem parity_cons (a : Bool) (b : Fin r → Bool) : parity (Fin.cons a b : Fin (r + 1) → Bool) = (a ^^ parity b) := by
  rw [parity, parity, size_cons]
  cases a <;> rcases Nat.mod_two_eq_zero_or_one (size b) with h | h <;> simp [h, Nat.add_mod]

theorem first_round (f : (Fin (r + 1) → Bool) → ℝ) : (∑ b, f b) = (∑ b : Fin r → Bool, f (Fin.cons true b)) + ∑ b : Fin r → Bool, f (Fin.cons false b) := by
  rw [← (Fin.consEquiv fun _ : Fin (r + 1) => Bool).sum_comp, Fintype.sum_prod_type, Fintype.sum_bool]; rfl

/-- One qubit: all its patterns with this parity. -/
theorem one_qubit (v : ℝ) : ∀ (r : ℕ) (o : Bool), (∑ b : Fin r → Bool, if parity b = o then v ^ size b else 0) = if o then odd v r else even v r
  | 0, o => by cases o <;> simp [parity, size, odd, even]
  | r + 1, o => by
    have h := fun o => one_qubit v r o
    have flip : ∀ b : Fin r → Bool, (if parity (Fin.cons true b : Fin (r + 1) → Bool) = o then v ^ size (Fin.cons true b : Fin (r + 1) → Bool) else 0) =
        v * if parity b = !o then v ^ size b else 0 := by
      intro b; rw [parity_cons, size_cons, pow_add]; cases o <;> cases parity b <;> simp
    have keep : ∀ b : Fin r → Bool, (if parity (Fin.cons false b : Fin (r + 1) → Bool) = o then v ^ size (Fin.cons false b : Fin (r + 1) → Bool) else 0) =
        if parity b = o then v ^ size b else 0 := by
      intro b; rw [parity_cons, size_cons]; simp
    rw [first_round]
    simp only [flip, keep, ← mul_sum]
    rw [h, h]
    cases o <;> simp only [odd, even, Bool.not_true, Bool.not_false, if_true, if_false, Bool.false_eq_true] <;> ring

/-- All errors of `x`. -/
def total (x : Fin n → Fin r → Bool) : ℕ := ∑ q, size (x q)

/-- All sets that give `y` in one round. -/
theorem all_over (v : ℝ) (y : Fin n → Bool) :
    (∑ x : Fin n → Fin r → Bool, if (fun q => parity (x q)) = y then v ^ total x else 0) =
      odd v r ^ (univ.filter fun q => y q = true).card * even v r ^ (univ.filter fun q => ¬ y q = true).card := by
  have : ∀ x : Fin n → Fin r → Bool, (if (fun q => parity (x q)) = y then v ^ total x else 0) = ∏ q, if parity (x q) = y q then v ^ size (x q) else 0 := by
    intro x
    split
    · rename_i h; subst h; simp [total, prod_pow_eq_pow_sum]
    · rename_i h
      obtain ⟨q, hq⟩ := Function.ne_iff.1 h
      exact (prod_eq_zero (mem_univ q) (if_neg hq)).symm
  simp only [this]
  rw [← Fintype.prod_sum fun q (b : Fin r → Bool) => if parity b = y q then v ^ size b else 0]
  simp only [one_qubit]
  rw [prod_ite, prod_const, prod_const]

/-- **The count.**  `Y` are sets of qubits.  Every `x` in `X` gives one of them, and has with `rest x` more errors at most `N`, of which at least `m` are not
on qubits.  Then the number of these `x` is at most `v ^ (m − N)` times the weight of `Y`, whatever `v` is. -/
theorem few_over_rounds {v : ℝ} (hv : 0 < v) (hv' : v ≤ 1) (X : Finset (Fin n → Fin r → Bool)) (Y : Finset (Fin n → Bool)) (rest : (Fin n → Fin r → Bool) → ℕ)
    {m N : ℕ} (gives : ∀ x ∈ X, (fun q => parity (x q)) ∈ Y) (few : ∀ x ∈ X, total x + rest x ≤ N) (steps : ∀ x ∈ X, m ≤ rest x) :
    (X.card : ℝ) * v ^ N ≤ v ^ m * ∑ y ∈ Y, odd v r ^ (univ.filter fun q => y q = true).card * even v r ^ (univ.filter fun q => ¬ y q = true).card := by
  have each : ∀ x ∈ X, v ^ N ≤ v ^ m * v ^ total x := fun x h => by
    rw [← pow_add]; exact pow_le_pow_of_le_one hv.le hv' (by have := few x h; have := steps x h; omega)
  calc (X.card : ℝ) * v ^ N = ∑ x ∈ X, v ^ N := by rw [sum_const, nsmul_eq_mul]
    _ ≤ ∑ x ∈ X, v ^ m * v ^ total x := sum_le_sum each
    _ = v ^ m * ∑ x ∈ X, v ^ total x := (mul_sum ..).symm
    _ ≤ v ^ m * ∑ x : Fin n → Fin r → Bool, ∑ y ∈ Y, if (fun q => parity (x q)) = y then v ^ total x else 0 := by
      refine mul_le_mul_of_nonneg_left ?_ (by positivity)
      calc ∑ x ∈ X, v ^ total x = ∑ x ∈ X, ∑ y ∈ Y, if (fun q => parity (x q)) = y then v ^ total x else 0 :=
            sum_congr rfl fun x h => by rw [sum_ite_eq, if_pos (gives x h)]
        _ ≤ _ := sum_le_sum_of_subset_of_nonneg (subset_univ X) fun x _ _ => sum_nonneg fun y _ => by split <;> positivity
    _ = _ := by rw [sum_comm]; simp only [all_over]

end LogicalQ.Layers
#print axioms LogicalQ.Layers.few_over_rounds
