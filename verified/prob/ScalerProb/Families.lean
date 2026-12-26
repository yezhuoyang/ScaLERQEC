import Mathlib.Data.Matrix.Mul
import Mathlib.Data.Matrix.Block
import Mathlib.Data.ZMod.Basic
import Mathlib.Algebra.CharP.Two
import Mathlib.Algebra.BigOperators.Group.Finset.Basic

/-!
# Why the code families are codes, and why their circuits measure the checks

`scalerqec.codes` builds check matrices from formulas and circuits from schedules. Every single one is checked when it is built. The
theorems here say that this never fails for the formulas, and that the check of a schedule is the right one.

* `hx_mul_hz`: the checks of a **lifted product** commute, for all matrices over the group algebra of every finite group, abelian or
  not (arXiv:2012.04068). With one row and one column these are the two-block codes, among them the bivariate bicycle codes. The group
  with one element gives the hypergraph products, among them the surface and toric codes.
* `x_check`, `z_check`: what the **ancillas of a circuit measure** if the gates of X and Z checks are mixed in any order. An ancilla
  measures its check, and nothing else, if and only if it shares with every check of the other kind an even number of qubits on which
  the gate of the other check comes first.
-/

namespace ScalerProb.Families

open Finset Matrix

/-! ### Lifted products -/

section Product

variable {G R₁ C₁ R₂ C₂ : Type*} [Group G] [Fintype G] [DecidableEq R₁] [DecidableEq C₁] [DecidableEq R₂] [DecidableEq C₂]
  [Fintype R₁] [Fintype C₁] [Fintype R₂] [Fintype C₂]

/-- The X checks: `[L(a ⊗ 1) | R(1 ⊗ b*)]`. The entry `a i j g` is 1 if the sum in row `i` and column `j` of the matrix `a` contains the
group element `g`. In the part `L`, column `h` has its 1 in row `g * h` for every such `g`. In the part `R`, column `h` has it in row `h * g`,
for the elements `g` of `b l k`. -/
def hx (a : R₁ → C₁ → G → ZMod 2) (b : R₂ → C₂ → G → ZMod 2) :
    Matrix (R₁ × C₂ × G) ((C₁ × C₂ × G) ⊕ (R₁ × R₂ × G)) (ZMod 2) :=
  fun (i, k, u) => Sum.elim
    (fun (j, k', h) => if k = k' then a i j (u * h⁻¹) else 0)
    (fun (i', l, h) => if i = i' then b l k (h⁻¹ * u) else 0)

/-- The Z checks: `[R(1 ⊗ b) | L(a* ⊗ 1)]`. -/
def hz (a : R₁ → C₁ → G → ZMod 2) (b : R₂ → C₂ → G → ZMod 2) :
    Matrix (C₁ × R₂ × G) ((C₁ × C₂ × G) ⊕ (R₁ × R₂ × G)) (ZMod 2) :=
  fun (j, l, v) => Sum.elim
    (fun (j', k, h) => if j = j' then b l k (v⁻¹ * h) else 0)
    (fun (i, l', h) => if l = l' then a i j (h * v⁻¹) else 0)

/-- **All checks of a lifted product commute.** Both halves of the qubits give the same number of common elements `g₁ * v * g₂ = u`. In
the first half this product is computed as `g₁ * (v * g₂)`, in the second one as `(g₁ * v) * g₂`. -/
theorem hx_mul_hz (a : R₁ → C₁ → G → ZMod 2) (b : R₂ → C₂ → G → ZMod 2) : hx a b * (hz a b)ᵀ = 0 := by
  ext ⟨i, k, u⟩ ⟨j, l, v⟩
  have left : ∑ q : C₁ × C₂ × G, hx a b (i, k, u) (.inl q) * hz a b (j, l, v) (.inl q) =
      ∑ h : G, a i j (u * h⁻¹) * b l k (v⁻¹ * h) := by
    simp [hx, hz, Fintype.sum_prod_type, Finset.sum_ite_eq]
  have right : ∑ q : R₁ × R₂ × G, hx a b (i, k, u) (.inr q) * hz a b (j, l, v) (.inr q) =
      ∑ h : G, b l k (h⁻¹ * u) * a i j (h * v⁻¹) := by
    simp [hx, hz, Fintype.sum_prod_type, Finset.sum_ite_eq]
  have same : ∑ h : G, b l k (h⁻¹ * u) * a i j (h * v⁻¹) = ∑ h : G, a i j (u * h⁻¹) * b l k (v⁻¹ * h) := by
    refine Fintype.sum_equiv ((Equiv.inv G).trans ((Equiv.mulLeft v).trans (Equiv.mulRight u))) _ _ fun h => ?_
    simp [mul_assoc, mul_comm]
  rw [Matrix.mul_apply, Fintype.sum_sum_type]
  simp only [Matrix.transpose_apply]
  rw [left, right, same, CharTwo.add_self_eq_zero, Matrix.zero_apply]

end Product

/-! ### Schedules -/

section Schedule

variable {X Z Q : Type*} [DecidableEq X] [DecidableEq Z] [DecidableEq Q]

/-- The CNOT gates of a syndrome measurement. `x i q` has its control on the ancilla of X check `i` and its target on the data qubit
`q`. `z j q` has its control on the data qubit and its target on the ancilla of Z check `j`. -/
inductive Gate (X Z Q : Type*)
  | x (i : X) (q : Q)
  | z (j : Z) (q : Q)

/-- A product of X operators, or one of Z operators: on the ancillas of X checks, on those of Z checks, and on the data. -/
structure Operator (X Z Q : Type*) where
  onX : X → ZMod 2
  onZ : Z → ZMod 2
  data : Q → ZMod 2

namespace Operator

/-- Conjugation by one gate, for a product of X operators: an X on the control gets a partner on the target (`CX` in the table of
gates in `ScalerCore/Gates.lean`). -/
def throughX (o : Operator X Z Q) : Gate X Z Q → Operator X Z Q
  | .x i q => { o with data := o.data + Pi.single q (o.onX i) }
  | .z j q => { o with onZ := o.onZ + Pi.single j (o.data q) }

/-- The same for a product of Z operators: a Z on the target gets a partner on the control. -/
def throughZ (o : Operator X Z Q) : Gate X Z Q → Operator X Z Q
  | .x i q => { o with onX := o.onX + Pi.single i (o.data q) }
  | .z j q => { o with data := o.data + Pi.single q (o.onZ j) }

end Operator

/-- What a measurement after the gates `l` measures, in terms of the qubits before them: the last gate acts first. -/
def before (through : Operator X Z Q → Gate X Z Q → Operator X Z Q) (l : List (Gate X Z Q)) (o : Operator X Z Q) : Operator X Z Q :=
  l.foldr (fun g o => through o g) o

/-- The row of check `i` that the gates realize: how often there is a gate between its ancilla and a qubit, modulo 2. -/
def rowX (i : X) : List (Gate X Z Q) → Q → ZMod 2
  | [] => 0
  | .x i' q :: l => rowX i l + if i' = i then Pi.single q 1 else 0
  | .z _ _ :: l => rowX i l

def rowZ (j : Z) : List (Gate X Z Q) → Q → ZMod 2
  | [] => 0
  | .z j' q :: l => rowZ j l + if j' = j then Pi.single q 1 else 0
  | .x _ _ :: l => rowZ j l

/-- On how many qubits, modulo 2, the gate of Z check `j` comes before the gate of X check `i`. -/
def zFirst (i : X) (j : Z) : List (Gate X Z Q) → ZMod 2
  | [] => 0
  | .z j' q :: l => zFirst i j l + if j' = j then rowX i l q else 0
  | .x _ _ :: l => zFirst i j l

/-- On how many qubits, modulo 2, the gate of X check `i` comes before the gate of Z check `j`. -/
def xFirst (i : X) (j : Z) : List (Gate X Z Q) → ZMod 2
  | [] => 0
  | .x i' q :: l => xFirst i j l + if i' = i then rowZ j l q else 0
  | .z _ _ :: l => xFirst i j l

/-- **What the ancilla of X check `i` measures**: its own X, times X on the qubits of its row, times X on the ancilla of every Z check `j`
with an odd number of qubits on which `j` came first. -/
theorem x_check (i : X) (l : List (Gate X Z Q)) :
    before Operator.throughX l ⟨Pi.single i 1, 0, 0⟩ = ⟨Pi.single i 1, fun j => zFirst i j l, rowX i l⟩ := by
  induction l with
  | nil => rfl
  | cons g l ih =>
    rw [before, List.foldr_cons, ← before, ih]
    cases g with
    | x i' q =>
      simp only [Operator.throughX, rowX, zFirst, Pi.single_apply]
      congr 1
      split_ifs <;> simp_all
    | z j' q =>
      simp only [Operator.throughX, rowX, zFirst]
      congr 1
      ext j
      simp only [Pi.add_apply, Pi.single_apply, eq_comm]

/-- **What the ancilla of Z check `j` measures.** -/
theorem z_check (j : Z) (l : List (Gate X Z Q)) :
    before Operator.throughZ l ⟨0, Pi.single j 1, 0⟩ = ⟨fun i => xFirst i j l, Pi.single j 1, rowZ j l⟩ := by
  induction l with
  | nil => rfl
  | cons g l ih =>
    rw [before, List.foldr_cons, ← before, ih]
    cases g with
    | x i' q =>
      simp only [Operator.throughZ, rowZ, xFirst]
      congr 1
      ext i
      simp only [Pi.add_apply, Pi.single_apply, eq_comm]
    | z j' q =>
      simp only [Operator.throughZ, rowZ, xFirst, Pi.single_apply]
      congr 1
      split_ifs <;> simp_all

variable [Fintype Q]

/-- On every qubit that two checks share, one of them is first. So for checks that commute, both conditions are the same. -/
theorem first_or_first (i : X) (j : Z) (l : List (Gate X Z Q)) : zFirst i j l + xFirst i j l = rowX i l ⬝ᵥ rowZ j l := by
  induction l with
  | nil => simp [zFirst, xFirst, rowX, rowZ]
  | cons g l ih =>
    cases g with
    | x i' q =>
      simp only [zFirst, xFirst, rowX, rowZ, add_dotProduct, ← add_assoc, ih]
      split_ifs <;> simp
    | z j' q =>
      simp only [zFirst, xFirst, rowX, rowZ, dotProduct_add, ← ih]
      split_ifs <;> simp [add_right_comm]

end Schedule

end ScalerProb.Families
