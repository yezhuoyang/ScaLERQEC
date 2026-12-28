import LogicalQ.Code
/-!
# The parts of `C ⊨ ⟦n, k, d⟧`, for the proofs about families

Written by an AI agent.  Nobody has to read this file.
-/
namespace LogicalQ
variable {n k : ℕ}

/-- What a proof for a family shows, one by one.  It has no checks that are products of others. -/
structure Code.Parts (C : Code n k) (d : ℕ) : Prop where
  size : k ≤ n
  none : C.T = []
  good : (∀ i, (C.S i).good) ∧ (∀ j, (C.X j).good) ∧ ∀ j, (C.Z j).good
  checks : ∀ i i', (C.S i).comm (C.S i')
  logical : ∀ i j, (C.S i).comm (C.X j) ∧ (C.S i).comm (C.Z j)
  pairs : ∀ j j', (C.X j).comm (C.X j') ∧ (C.Z j).comm (C.Z j') ∧ ((C.X j).comm (C.Z j') ↔ j ≠ j')
  free : ∀ i, ∃ e : Pauli n, ∀ i', (C.S i').comm e ↔ i' ≠ i
  distance : ∀ e : Pauli n, e.weight < d → (∀ i, (C.S i).comm e) → ∀ j, (C.X j).comm e ∧ (C.Z j).comm e

/-- `C` has `a` qubits, and `b` of them are logical. -/
def Code.Size (_ : Code n k) (a b : ℕ) : Prop := n = a ∧ k = b

/-- There is an X̄ with only X, on at most `d` qubits. -/
def Code.Short (C : Code n k) (d : ℕ) : Prop := ∃ j, (C.X j).z = 0 ∧ (C.X j).weight ≤ d

theorem Pauli.comm_swap (p q : Pauli n) : p.comm q = q.comm p := by simp only [Pauli.comm, eq_comm]

/-- With a logical operator on at most `d` qubits, the distance is `d`. -/
theorem Code.Parts.is {C : Code n k} {d : ℕ} (h : C.Parts d) (j : Fin k) (w : (C.X j).weight ≤ d) : C.Is d where
  commute := ⟨h.good.1, h.checks⟩
  count := ⟨h.size, h.free, by simp [h.none]⟩
  logical := ⟨fun j => ⟨h.good.2.1 j, h.good.2.2 j⟩, h.logical, h.pairs⟩
  lower := h.distance
  upper := ⟨C.X j, w, fun i => (h.logical i j).1, j, fun q => (h.pairs j j).2.2.1 ((Pauli.comm_swap ..).trans q.2) rfl⟩

theorem Code.every_all {C : Code n k} {p : Pauli n → Prop} (none : C.T = []) (h : ∀ i, p (C.S i)) : ∀ s ∈ C.every, p s := by
  intro s m; rw [Code.every, none, List.append_nil] at m
  obtain ⟨i, rfl⟩ := (List.mem_ofFn ..).1 m; exact h i

/-- If an operator does something only on the qubits of a list, then it is on at most so many qubits. -/
theorem Pauli.weight_le {p : Pauli n} (l : List ℕ) (h : ∀ q : Fin n, p.x q ≠ 0 ∨ p.z q ≠ 0 → q.val ∈ l) : p.weight ≤ l.length := by
  refine le_trans ?_ (List.toFinset_card_le l)
  refine Finset.card_le_card_of_injOn Fin.val (fun q m => ?_) fun a _ b _ e => Fin.ext e
  simp only [Finset.coe_filter, Set.mem_setOf_eq, Finset.mem_univ, true_and] at m
  simpa using h q m
end LogicalQ
