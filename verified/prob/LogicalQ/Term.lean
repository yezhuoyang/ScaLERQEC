import LogicalQ.Derivation
import LogicalQ.Spec
/-!
# One operator for a term

Lean multiplies the operators of a term (`Term.word`), and collects its signs (`Term.cond`).  `Term.word_right` says that this is the operator
that `Spec.lean` means.  So nobody has to trust how Python multiplies.
-/
namespace LogicalQ
variable {n : ℕ}

/-- The product of the words whose bit is set in `m`. -/
def Word.span : List (Word n) → ℕ → Word n
  | [], _ => one
  | s :: l, m => if m.testBit 0 then s.mul (span l (m / 2)) else span l (m / 2)

section Terms
variable (ports : List (Port n))

/-- `(-1)^e` as a condition on the results -/
def Bit.cond : Bit → Cond
  | const b => if b then .not (.sum 0) else .sum 0
  | is p => (p.bits ports).foldr Cond.or (.sum 0)
  | not e => .not e.cond
  | and e f => .and e.cond f.cond
  | or e f => .or e.cond f.cond
  | xor e f => .xor e.cond f.cond
  | eq e f => .not (.xor e.cond f.cond)
  | ne e f => .xor e.cond f.cond

namespace Term
/-- The sign of a term, and its operator without this sign -/
def cond : Term → Cond
  | neg t => t.cond
  | mul s t => .xor s.cond t.cond
  | sign e => e.cond ports
  | _ => .sum 0
def word : Term → Word n
  | one => .one
  | on letters places => ((letters.zip (places.flatMap (·.qubits ports))).map fun x => x.1.word x.2).foldr Word.mul .one
  | xbar i p => (port ports p).word Rows.X (i.getD 0)
  | zbar i p => (port ports p).word Rows.Z (i.getD 0)
  | ybar i p => (((port ports p).word Rows.X (i.getD 0)).mul ((port ports p).word Rows.Z (i.getD 0))).turn
  | check i p => (port ports p).word Rows.S i
  | neg s => s.word.neg
  | mul r s => r.word.mul s.word
  | sign _ => .one
end Term

theorem Bit.cond_right (t : Record) (e : Bit) : (e.cond ports).at t = e.at ports t := by
  have any : ∀ l : List Cond, (l.foldr Cond.or (Cond.sum 0)).at t = l.any (·.at t) := by
    intro l; induction l with
    | nil => simp [Cond.at, value_zero]
    | cons e l h => simp [Cond.at, h]
  induction e with
  | const b => cases b <;> simp [cond, Bit.at, Cond.at, value_zero]
  | is p => simp only [cond, Bit.at, any]
  | not e h => simp only [cond, Bit.at, Cond.at, h]
  | eq e f h k => simp only [cond, Bit.at, Cond.at, h, k]; cases e.at ports t <;> cases f.at ports t <;> rfl
  | ne e f h k => simp only [cond, Bit.at, Cond.at, h, k, Bool.bne_eq_xor]
  | _ e f h k => simp only [cond, Bit.at, Cond.at, h, k]

theorem Term.word_right (t : Record) (a : Term) : a.op ports t = ((a.word ports).pauli.sg ((a.cond ports).at t)).op := by
  have plain : ∀ p : Pauli n, p.sg (value 0 t) = p := by intro p; simp [value_zero, Pauli.sg]
  induction a with
  | one => simp only [op, word, cond, Cond.at, plain, Word.pauli_one, op_one]
  | on letters places =>
    simp only [op, word, cond, Cond.at, plain]
    generalize letters.zip _ = l
    induction l with
    | nil => simp [Word.pauli_one, op_one]
    | cons x l h => simp only [List.map_cons, List.prod_cons, List.foldr_cons, Word.pauli_mul, op_mul, h]
  | ybar i p => simp only [op, word, cond, Cond.at, plain, Word.pauli_turn, op_turn, Word.pauli_mul, op_mul]
  | neg s h =>
    simp only [op, word, cond, h, Word.pauli_neg, Pauli.op_sg, op_neg]
    rw [smul_neg]
  | mul r s h k =>
    simp only [op, word, cond, Cond.at, h, k, Word.pauli_mul, Pauli.op_sg, op_mul]
    rw [smul_mul_smul_comm]; congr 1
    cases (r.cond ports).at t <;> cases (s.cond ports).at t <;> simp
  | sign e =>
    simp only [op, word, cond, Bit.cond_right, Pauli.op_sg, Word.pauli_one, op_one]
    cases e.at ports t
    exacts [(one_smul _ _).symm, (neg_one_smul _ _).symm]
  | _ => simp only [op, word, cond, Cond.at, plain]
end Terms

/-- The operator of a term whose sign uses no result. -/
def Term.plain (ports : List (Port n)) (a : Term) : Word n := (a.word ports).sg ((a.cond ports).at [])
theorem Term.plain_right (ports : List (Port n)) (a : Term) : a.op ports [] = (a.plain ports).pauli.op := by
  rw [word_right, plain, Word.pauli_sg]
end LogicalQ
