import LogicalQ.library.Concatenated
/-!
# Qubits without checks

`Qubits.code k` are `k` qubits without any check, `⟦k, k, 1⟧`.  In `Qubits(k) ∘ Surface(d)`, these are `k` blocks side by side.

Written by an AI agent.  Nobody has to read the proofs below: Lean has checked them.  What has to be read is `Code.lean`.
-/
namespace LogicalQ
open Finset Matrix

theorem Pauli.one_of_weight {n : ℕ} {e : Pauli n} (w : e.weight < 1) : e.x = 0 ∧ e.z = 0 := by
  have := card_eq_zero.1 (Nat.lt_one_iff.1 w)
  rw [filter_eq_empty_iff] at this
  exact ⟨funext fun q => by have := this (mem_univ q); tauto, funext fun q => by have := this (mem_univ q); tauto⟩
/-- `distance ≥ 1` says nothing. -/
theorem Code.least {n k : ℕ} (C : Code n k) : ∀ e : Pauli n, e.weight < 1 → (∀ i, (C.S i).comm e) → ∀ j, (C.X j).comm e ∧ (C.Z j).comm e := by
  intro e w _ j; obtain ⟨x, z⟩ := Pauli.one_of_weight w; simp [Pauli.comm, x, z]
theorem Code.Parts.sound {n k d : ℕ} {C : Code n k} (h : C.Parts d) : Concatenated.Sound C :=
  ⟨⟨h.good.1, h.checks⟩, ⟨h.size, h.free, by simp [h.none]⟩, fun j => ⟨h.good.2.1 j, h.good.2.2 j⟩, h.logical, h.pairs⟩

theorem Pauli.twice_zero {n : ℕ} (v : Fin n → ZMod 2) : v + v = 0 := funext fun _ => CharTwo.add_self_eq_zero _
theorem dot_single {n : ℕ} (i j : Fin n) : (Pi.single i 1 : Fin n → ZMod 2) ⬝ᵥ Pi.single j 1 = if j = i then 1 else 0 := by
  rw [single_dotProduct, one_mul, Pi.single_apply]; simp only [eq_comm]

namespace Qubits
def code (k : ℕ) : Code k k where
  S _ := .one
  X j := ⟨0, Pi.single j 1, 0⟩
  Z j := ⟨0, 0, Pi.single j 1⟩

theorem parts (k : ℕ) : (code k).Parts 1 where
  size := le_rfl
  none := rfl
  good := ⟨fun i => absurd i.isLt (by simp), fun j => by simp [code, Pauli.good, Pauli.mul, Pauli.one, twice, Pauli.twice_zero],
    fun j => by simp [code, Pauli.good, Pauli.mul, Pauli.one, twice, Pauli.twice_zero]⟩
  checks i := absurd i.isLt (by simp)
  logical i := absurd i.isLt (by simp)
  pairs j j' := by
    refine ⟨by simp [code, Pauli.comm], by simp [code, Pauli.comm], ?_⟩
    simp only [code, Pauli.comm, zero_dotProduct, dot_single, decide_eq_true_eq]; split <;> simp [*]
  free i := absurd i.isLt (by simp)
  distance := (code k).least
theorem weight_one {n : ℕ} (j : Fin n) (a : ZMod 4) (x z : ZMod 2) : (⟨a, Pi.single j x, Pi.single j z⟩ : Pauli n).weight ≤ 1 := by
  refine Pauli.weight_le [j.val] fun q h => ?_
  by_contra c; have c : q ≠ j := fun e => c (by simp [e])
  simp [c] at h
theorem short (k : ℕ) (h : 0 < k) : (code k).Short 1 := ⟨⟨0, h⟩, rfl, by simpa [code] using weight_one (⟨0, h⟩ : Fin k) 0 1 0⟩
theorem valid (k : ℕ) (h : 0 < k) : (code k).Is 1 := (parts k).is ⟨0, h⟩ (by simpa [code] using weight_one (⟨0, h⟩ : Fin k) 0 1 0)
theorem every (k : ℕ) {p : Pauli k → Prop} : ∀ s ∈ (code k).every, p s := Code.every_all rfl fun i => absurd i.isLt (by simp)
theorem css (k : ℕ) : (code k).CSS := every k
theorem weight (k : ℕ) : (code k).Weight 0 := every k
end Qubits

end LogicalQ
