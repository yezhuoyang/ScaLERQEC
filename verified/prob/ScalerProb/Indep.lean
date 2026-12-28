import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Probability.ProbabilityMassFunction.Constructions

/-!
# Independent families

The law of a family whose members are drawn independently of each other.  This is a file of its own, because loading it takes less time than
loading `Law`: noise models of `LogicalQ` need nothing else.
-/

namespace ScalerProb

open Finset
open scoped ENNReal

variable {α β ι κ : Type*}

theorem tsum_fin_prod (n : ℕ) (f : Fin n → α → ℝ≥0∞) :
    ∑' x : Fin n → α, ∏ i, f i (x i) = ∏ i, ∑' a, f i a := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [← (Fin.consEquiv fun _ => α).tsum_eq, ENNReal.tsum_prod']
    simp only [Fin.consEquiv, Equiv.coe_fn_mk, Fin.prod_univ_succ, Fin.cons_zero, Fin.cons_succ,
      ENNReal.tsum_mul_left, ENNReal.tsum_mul_right, ih fun i => f i.succ]

theorem tsum_prod [Fintype ι] (f : ι → α → ℝ≥0∞) :
    ∑' x : ι → α, ∏ i, f i (x i) = ∏ i, ∑' a, f i a := by
  let e := Fintype.equivFin ι
  rw [← (Equiv.arrowCongr e.symm (Equiv.refl α)).tsum_eq, ← e.symm.prod_comp,
    ← tsum_fin_prod _ fun j => f (e.symm j)]
  refine tsum_congr fun x => ?_
  rw [← e.symm.prod_comp]
  simp

/-- The law of independent `x i ~ p i`. -/
noncomputable def indep [Fintype ι] (p : ι → PMF α) : PMF (ι → α) :=
  ⟨fun x => ∏ i, p i (x i), ENNReal.summable.hasSum_iff.2 (by rw [tsum_prod]; simp)⟩

theorem indep_apply [Fintype ι] (p : ι → PMF α) (x : ι → α) : indep p x = ∏ i, p i (x i) := rfl

/-- Functions of different members of an independent family are independent. -/
theorem indep_map [Fintype ι] (p : ι → PMF α) (f : ι → α → β) :
    (indep p).map (fun x i => f i (x i)) = indep fun i => (p i).map (f i) := by
  classical
  ext y
  simp only [PMF.map_apply, indep_apply, ← tsum_prod, funext_iff, prod_ite_zero, mem_univ,
    forall_true_left]

/-- Independent random computations with independent inputs are independent. -/
theorem indep_bind [Fintype ι] (p : ι → PMF α) (f : ι → α → PMF β) :
    ((indep p).bind fun x => indep fun i => f i (x i)) = indep fun i => (p i).bind (f i) := by
  ext y
  simp only [PMF.bind_apply, indep_apply, ← prod_mul_distrib]
  exact tsum_prod fun i a => p i a * f i a (y i)

/-- The sequence `a, x 0, x 1, …`. -/
def push {n : ℕ} (a : α) (x : Fin n → α) : Fin (n + 1) → α := Fin.cons a x

@[simp] theorem push_zero {n : ℕ} (a : α) (x : Fin n → α) : push a x 0 = a := rfl

@[simp] theorem push_succ {n : ℕ} (a : α) (x : Fin n → α) (i : Fin n) : push a x i.succ = x i := rfl

theorem push_inj {n : ℕ} {a b : α} {x y : Fin n → α} : push a x = push b y ↔ a = b ∧ x = y := Fin.cons_inj

/-- An independent sequence is drawn by drawing its first member, and then the others. -/
theorem indep_succ {n : ℕ} (p : Fin (n + 1) → PMF α) :
    indep p = (p 0).bind fun a => (indep fun i : Fin n => p i.succ).map (push a) := by
  classical
  ext x
  obtain ⟨a, x, rfl⟩ : ∃ a x', x = push a x' := ⟨x 0, Fin.tail x, (Fin.cons_self_tail x).symm⟩
  have h : ∀ b, (indep fun i : Fin n => p i.succ).map (push b) (push a x) =
      if a = b then (indep fun i : Fin n => p i.succ) x else 0 := fun b => by
    simp only [PMF.map_apply, push_inj, ite_and]
    split_ifs
    · rw [tsum_eq_single x fun y hy => if_neg hy.symm, if_pos rfl]
    · simp
  simp only [PMF.bind_apply, h]
  rw [tsum_eq_single a fun b hb => by rw [if_neg hb.symm, mul_zero], if_pos rfl]
  simp [indep_apply, Fin.prod_univ_succ]

theorem map_equiv_apply (p : PMF α) (e : α ≃ β) (b : β) : p.map e b = p (e.symm b) := by
  classical
  rw [PMF.map_apply, tsum_eq_single (e.symm b) fun a ha => if_neg fun h => ha (by simp [h])]
  simp

/-- An independent family with two indices, seen as an independent family of independent families. -/
theorem indep_curry [Fintype ι] [Fintype κ] (p : ι → κ → PMF α) :
    (indep fun x : ι × κ => p x.1 x.2).map (fun x i k => x (i, k)) = indep fun i => indep (p i) := by
  ext y
  refine (map_equiv_apply _ (Equiv.curry ι κ α) y).trans ?_
  simp [indep_apply, Fintype.prod_prod_type]

end ScalerProb
