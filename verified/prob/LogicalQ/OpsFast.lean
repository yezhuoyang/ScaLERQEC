import LogicalQ.SameCircuit
/-!
# The operations of a program, computed quickly

`prepared` asks every qubit whether it is the one that a line prepares.  Here the kernel finds it from the bits of the number, which counts for a program on 100 qubits.  This page does not have
to be read: `opsFast_eq` says that it is the same.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open ScalerCore.Clifford (Op)
variable {n : ℕ}

def preparedFast : Circuit n → Option (Fin n)
  | .seq (.meas p) (.ite (.back 0) (.seq (.rot q) (.rot r)) .skip) =>
    computed p.z.toNat.log2 fun i => if h : i < n then if p = .Z i h ∧ q = .X i h ∧ r = q then some ⟨i, h⟩ else none else none
  | _ => none

theorem find_only {P : Fin n → Bool} {k : ℕ} (only : ∀ i, P i = true → (i : ℕ) = k) : (List.finRange n).find? P = if h : k < n then if P ⟨k, h⟩ then some ⟨k, h⟩ else none else none := by
  cases hf : (List.finRange n).find? P with
  | none =>
    have := List.find?_eq_none.1 hf
    split_ifs with h h'
    · exact absurd h' (this _ (List.mem_finRange _))
    · rfl
    · rfl
  | some i =>
    have hi := List.find?_some hf
    obtain rfl := only i hi
    simp [hi]

theorem preparedFast_eq (c : Circuit n) : preparedFast c = prepared c := by
  unfold preparedFast prepared
  split
  · rename_i p q r
    dsimp only
    rw [computed_eq, find_only (k := p.z.toNat.log2)]
    · simp only [decide_eq_true_eq]
    · intro i hi
      obtain ⟨rfl, -, -⟩ := of_decide_eq_true hi
      have : (BitVec.twoPow n i).toNat = 2 ^ (i : ℕ) := by rw [BitVec.toNat_twoPow, Nat.mod_eq_of_lt (Nat.pow_lt_pow_right (by norm_num) i.2)]
      show (i : ℕ) = (BitVec.twoPow n i).toNat.log2
      rw [this, Nat.log2_two_pow]
  · split <;> simp_all

def Circuit.opsFast : Circuit n → List Result → ℕ → Option (List Op × List Result × ℕ)
  | .skip, s, k => some ([], s, k)
  | .abort, _, _ => none
  | .rot p, s, k => (Circuit.rot p).gates.map (·, s, k)
  | .meas p, s, k => computed k fun k => if p.factors = [] then none else p.minus.map fun b => ([.measure b p.factors], .number k :: s, k + 1)
  | .seq c d, s, k => match preparedFast (.seq c d), (Circuit.seq c d).gates with
    | some q, _ => some ([.reset ⟨q, false, true⟩], .hidden :: s, k)
    | _, some l => some (l, s, k)
    | _, _ => (c.opsFast s k).bind fun x => (d.opsFast x.2.1 x.2.2).map fun y => (x.1 ++ y.1, y.2)
  | .ite e c d, s, k => (e.known s).bind fun b =>
    let zeros := List.replicate (max c.size d.size - (if b then c.size else d.size)) (.value false)
    (if b then c.opsFast s k else d.opsFast s k).map fun x => (x.1, zeros ++ x.2.1, x.2.2)

theorem Circuit.opsFast_eq (c : Circuit n) (s : List Result) (k : ℕ) : c.opsFast s k = c.ops s k := by
  induction c generalizing s k with
  | skip => rfl
  | abort => rfl
  | rot p => rfl
  | meas p => rw [opsFast, ops, computed_eq]
  | seq c d ih ih' =>
    simp only [opsFast, ops, preparedFast_eq, ih, ih']
    cases prepared (.seq c d) <;> cases (Circuit.seq c d).gates <;> rfl
  | ite e c d ih ih' => simp only [opsFast, ops, ih, ih']

end LogicalQ
