import LogicalQ.SameCircuit
/-!
# The operations of a program, computed quickly

`Circuit.ops` asks every qubit whether an operator is on it, for every gate.  Here the kernel finds the qubits from the bits of the number, so a program on 100 qubits needs a tenth of the
time.  This page does not have to be read: `opsFast_eq` says that it is the same.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open ScalerCore.Clifford (Op Factor)
variable {n : ℕ}

theorem filterMap_if {α β : Type*} (l : List α) (P : α → Bool) (f : α → β) : (l.filterMap fun q => if P q then some (f q) else none) = (l.filter P).map f := by
  induction l with
  | nil => rfl
  | cons a l ih => cases h : P a <;> simp [h, ih]

def Word.factorsFast (p : Word n) : List Factor := computed p.x.toNat fun x => computed p.z.toNat fun z => (onesOf (x ||| z) n).map fun q => ⟨q, x.testBit q, z.testBit q⟩
theorem Word.factorsFast_eq (p : Word n) : p.factorsFast = p.factors := by
  rw [factorsFast, computed_eq, computed_eq, onesOf_eq, factors, ← List.map_coe_finRange_eq_range, List.filter_map, List.map_map]
  rw [filterMap_if (List.finRange n) (fun q => p.x.getLsb q || p.z.getLsb q) fun q => (⟨q, p.x.getLsb q, p.z.getLsb q⟩ : Factor)]
  have : ((p.x.toNat ||| p.z.toNat).testBit ∘ fun i : Fin n => (i : ℕ)) = fun q => p.x.getLsb q || p.z.getLsb q := by
    funext q; simp [Nat.testBit_or, BitVec.getLsb]
  rw [this]
  rfl

def Word.minusFast (p : Word n) : Option Bool :=
  let ys := (p.factorsFast.filter fun f => f.x && f.z).length
  if p.a = ys then some false else if p.a = ys + 2 then some true else none
theorem Word.minusFast_eq (p : Word n) : p.minusFast = p.minus := by unfold minusFast minus; rw [factorsFast_eq]

def Circuit.gatesFast (c : Circuit n) : Option (List Op) := c.turns.bind fun ps =>
  let pauli := match ps with
    | [p, q] => if p = q && p.minusFast.isSome then some p.factorsFast else none
    | _ => none
  match pauli with
  | some l => l.mapM fun f => (Noise.Gate.entry (if f.x then if f.z then .Y else .X else .Z)).map (.gate1 · f.qubit)
  | none =>
    let qubits := ((ps.flatMap Word.factorsFast).map (·.qubit)).eraseDups
    let is := fun g : Circuit n => decide (g.turns = some ps)
    let one := qubits.flatMap fun a => if h : a < n then (oneGates.filter fun g => is (g.2 a h)).filterMap fun g => g.1.entry.map (.gate1 · a) else []
    let two := qubits.flatMap fun a => qubits.flatMap fun b => if h : a < n ∧ b < n ∧ a ≠ b then
      (twoGates.filter fun g => is (g.2 a b h.1 h.2.1)).filterMap fun g => g.1.entry.map (.gate2 · a b) else []
    (one ++ two).head?.map ([·])
theorem Circuit.gatesFast_eq (c : Circuit n) : c.gatesFast = c.gates := by
  have e : (Word.factorsFast : Word n → List Factor) = Word.factors := funext Word.factorsFast_eq
  have e' : (Word.minusFast : Word n → Option Bool) = Word.minus := funext Word.minusFast_eq
  unfold gatesFast gates; rw [e, e']; rfl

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
  | .rot p, s, k => (Circuit.rot p).gatesFast.map (·, s, k)
  | .meas p, s, k => computed k fun k => if p.factorsFast = [] then none else p.minusFast.map fun b => ([.measure b p.factorsFast], .number k :: s, k + 1)
  | .seq c d, s, k => match preparedFast (.seq c d), (Circuit.seq c d).gatesFast with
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
  | rot p => rw [opsFast, ops, gatesFast_eq]
  | meas p => rw [opsFast, ops, computed_eq, Word.factorsFast_eq, Word.minusFast_eq]
  | seq c d ih ih' =>
    simp only [opsFast, ops, preparedFast_eq, gatesFast_eq, ih, ih']
    cases prepared (.seq c d) <;> cases (Circuit.seq c d).gates <;> rfl
  | ite e c d ih ih' => simp only [opsFast, ops, ih, ih']

end LogicalQ
