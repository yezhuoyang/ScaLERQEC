import LogicalQ.library.Qubits
/-!
# One check `Y⊗Y⊗…⊗Y`

`ParityY.code k` has `k + 1` qubits and one check, `Y` on all of them: `⟦k + 1, k, 1⟧`.  It is an outer code: in `ParityY(k) ∘ Surface(d)`, one product of `Ȳ` of all blocks is a check.

Written by an AI agent.  Nobody has to read the proofs below: Lean has checked them.  What has to be read is `Code.lean`.
-/
namespace LogicalQ
open Finset Matrix

namespace ParityY
def code (k : ℕ) : Code (k + 1) k where
  S _ := ⟨((k + 1 : ℕ) : ZMod 4), 1, 1⟩
  X j := ⟨0, Pi.single j.castSucc 1 + Pi.single (Fin.last k) 1, 0⟩
  Z j := ⟨1, Pi.single j.castSucc 1, Pi.single j.castSucc 1⟩

theorem twice_nat (m : ℕ) : twice (m : ZMod 2) = -((m : ZMod 4) + m) := by
  induction m with
  | zero => decide
  | succ m h => rw [Nat.cast_succ, twice_add, h, show twice 1 = -(1 + 1) by decide]; push_cast; ring

theorem parts (k : ℕ) : (code k).Parts 1 where
  size := Nat.le_succ k
  none := rfl
  good := by
    refine ⟨fun i => decide_eq_true ?_, fun j => ?_, fun j => ?_⟩
    · have ones : (1 : Fin (k + 1) → ZMod 2) ⬝ᵥ 1 = ((k + 1 : ℕ) : ZMod 2) := by simp [dotProduct]
      have two : (1 : Fin (k + 1) → ZMod 2) + 1 = 0 := Pauli.twice_zero _
      simp only [code, Pauli.mul, ones, twice_nat, two, Pauli.one, Pauli.mk.injEq, and_true]; ring
    · simp [code, Pauli.good, Pauli.mul, Pauli.one, twice, Pauli.twice_zero]
    · simp [code, Pauli.good, Pauli.mul, Pauli.one, twice, Pauli.twice_zero]; decide
  checks i i' := by simp [code, Pauli.comm]
  logical i j := by
    refine ⟨?_, ?_⟩ <;> simp [code, Pauli.comm, dotProduct_add]; decide
  pairs j j' := by
    refine ⟨by simp [code, Pauli.comm], by simp only [code, Pauli.comm, dot_single, decide_eq_true_eq]; simp only [eq_comm], ?_⟩
    have a : Fin.last k ≠ j'.castSucc := (Fin.castSucc_lt_last j').ne'
    have b : j.castSucc = j'.castSucc ↔ j = j' := Fin.castSucc_inj
    simp only [code, Pauli.comm, zero_dotProduct, dotProduct_add, dot_single, a, b, if_false, add_zero, decide_eq_true_eq]; split <;> simp [*]
  free i := by
    refine ⟨⟨0, Pi.single 0 1, 0⟩, fun i' => ?_⟩
    have same : i' = i := Fin.ext (by have := i.isLt; have := i'.isLt; omega)
    simp [code, Pauli.comm, same]
  distance := (code k).least

theorem valid (k : ℕ) (h : 0 < k) : (code k).Is 1 where
  commute := (parts k).sound.1
  count := (parts k).sound.2.1
  logical := (parts k).sound.2.2
  lower := (parts k).distance
  upper := by
    have s := (parts k).pairs ⟨0, h⟩ ⟨0, h⟩
    exact ⟨(code k).Z ⟨0, h⟩, Qubits.weight_one _ _ _ _, fun i => ((parts k).logical i ⟨0, h⟩).2, ⟨0, h⟩, fun c => s.2.2.1 c.1 rfl⟩
end ParityY
end LogicalQ
