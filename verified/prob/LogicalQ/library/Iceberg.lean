import LogicalQ.library.Parts
/-!
# The Iceberg codes `⟦2m+2, 2m, 2⟧`, for every `m ≥ 1`

Written by an AI agent.  Nobody has to read the proofs below: Lean has checked them.  What has to be read is `Code.lean`.
-/
namespace LogicalQ.Iceberg
open LogicalQ
variable {m : ℕ}

def x (v : Fin (2 * m + 2) → ZMod 2) : Pauli (2 * m + 2) := ⟨0, v, 0⟩
def z (v : Fin (2 * m + 2) → ZMod 2) : Pauli (2 * m + 2) := ⟨0, 0, v⟩
/-- 1 at the two places -/
def two (a b : Fin (2 * m + 2)) : Fin (2 * m + 2) → ZMod 2 := Pi.single a 1 + Pi.single b 1
def at' (j : Fin (2 * m)) : Fin (2 * m + 2) := ⟨j + 1, by omega⟩

def code (m : ℕ) : Code (2 * m + 2) (2 * m) where
  S i := if i.val = 0 then x 1 else z 1
  X j := x (two 0 (at' j))
  Z j := z (two (at' j) (Fin.last _))

theorem self (v : Fin (2 * m + 2) → ZMod 2) : v + v = 0 := funext fun _ => CharTwo.add_self_eq_zero _
theorem x_good (v : Fin (2 * m + 2) → ZMod 2) : (x v).good := by simp [Pauli.good, Pauli.mul, x, self, Pauli.one, twice]
theorem z_good (v : Fin (2 * m + 2) → ZMod 2) : (z v).good := by simp [Pauli.good, Pauli.mul, z, self, Pauli.one, twice]
theorem one_two (a b : Fin (2 * m + 2)) : (1 : Fin (2 * m + 2) → ZMod 2) ⬝ᵥ two a b = 0 := by
  simp [two, dotProduct_add]; decide
theorem two_one (a b : Fin (2 * m + 2)) : two a b ⬝ᵥ (1 : Fin (2 * m + 2) → ZMod 2) = 0 := by
  rw [dotProduct_comm]; exact one_two a b
theorem even : (1 : Fin (2 * m + 2) → ZMod 2) ⬝ᵥ 1 = 0 := by
  simp [dotProduct]; have : (2 : ZMod 2) = 0 := rfl
  rw [this]; simp
theorem meet (j j' : Fin (2 * m)) : two (at' j') (Fin.last _) ⬝ᵥ two 0 (at' j) = if j = j' then 1 else 0 := by
  have a : at' j' ≠ 0 := by simp [at', Fin.ext_iff]
  have b : (Fin.last (2 * m + 1)) ≠ 0 := by simp [Fin.ext_iff]
  have c : (Fin.last (2 * m + 1)) ≠ at' j := by simp [at', Fin.ext_iff]; omega
  have d' : at' j = at' j' ↔ j = j' := by simp [at', Fin.ext_iff]
  simp [two, dotProduct_add, Pi.single_apply, a.symm, b.symm, c.symm, d']

/-- An error on one qubit, or none, whose bits sum up to 0, is none. -/
theorem alone {v : Fin (2 * m + 2) → ZMod 2} {q} (h : ∀ r, r ≠ q → v r = 0) (s : v ⬝ᵥ 1 = 0) : v = 0 := by
  have e : v ⬝ᵥ 1 = v q := by
    simp only [dotProduct, Pi.one_apply, mul_one]; exact Finset.sum_eq_single q (fun r _ => h r) (by simp)
  funext r; by_cases k : r = q
  · subst k; rw [← e]; exact s
  · exact h r k

theorem parts (m : ℕ) : (code m).Parts 2 where
  size := by omega
  none := rfl
  good := ⟨fun i => by dsimp only [code]; split; exacts [x_good _, z_good _], fun _ => x_good _, fun _ => z_good _⟩
  checks i i' := by
    dsimp only [code]; split <;> split <;>
      simp only [Pauli.comm, x, z, even, dotProduct_zero, zero_dotProduct, decide_true]
  logical i j := by
    dsimp only [code]; split <;> simp [Pauli.comm, x, z, one_two, two_one]
  pairs j j' := by
    refine ⟨by simp [code, Pauli.comm, x], by simp [code, Pauli.comm, z], ?_⟩
    simp only [code, Pauli.comm, x, z, zero_dotProduct, meet, decide_eq_true_eq]; split <;> simp [*]
  free i := by
    have l := i.isLt
    refine ⟨if i.val = 0 then z (Pi.single 0 1) else x (Pi.single 0 1), fun i' => ?_⟩
    have l' := i'.isLt; have q : i' = i ↔ i'.val = i.val := Fin.ext_iff
    by_cases a : i.val = 0 <;> by_cases b : i'.val = 0 <;> simp [code, a, b, q, Pauli.comm, x, z] <;> omega
  distance e w h := by
    have hx := h ⟨0, by omega⟩; have hz := h ⟨1, by omega⟩
    simp [code, Pauli.comm, x, z] at hx hz
    have w : (Finset.univ.filter fun q => e.x q ≠ 0 ∨ e.z q ≠ 0).card ≤ 1 := Nat.le_of_lt_succ w
    rw [Finset.card_le_one_iff_subset_singleton] at w
    obtain ⟨q, w⟩ := w
    have out : ∀ r, r ≠ q → e.x r = 0 ∧ e.z r = 0 := by
      intro r k; by_contra n
      exact k (Finset.mem_singleton.1 (w (Finset.mem_filter.2 ⟨Finset.mem_univ r, by tauto⟩)))
    have a : e.x = 0 := alone (fun r k => (out r k).1) (by rw [dotProduct_comm]; simpa using hz)
    have b : e.z = 0 := alone (fun r k => (out r k).2) (by simpa using hx.symm)
    simp [code, Pauli.comm, x, z, a, b]

theorem short (m : ℕ) (h : 0 < m) : (code m).Short 2 := by
  refine ⟨⟨0, by omega⟩, rfl, Pauli.weight_le [0, 1] fun q k => ?_⟩
  simp only [code, x, two, at', Pi.add_apply, Pi.single_apply, Pi.zero_apply, ne_eq, not_true, or_false, Fin.ext_iff, Fin.val_zero] at k
  by_contra c; simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at c
  exact k (by rw [if_neg c.1, if_neg (by omega)]; rfl)

theorem valid (m : ℕ) (h : 0 < m) : (code m).Is 2 := by
  obtain ⟨j, -, w⟩ := short m h; exact (parts m).is j w

theorem css (m : ℕ) : (code m).CSS := Code.every_all rfl fun i => by
  dsimp only [code]; split; exacts [.inl rfl, .inr rfl]

end LogicalQ.Iceberg
