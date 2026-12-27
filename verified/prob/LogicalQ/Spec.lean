import LogicalQ.Gates
/-!
# What the specification of a program means

    def Fix (a b : 𝒬) : (a b : 𝒬, m : 𝔹) ⊨ X(a)·X(b) ↦ (−1)^m, Z(a) ↦ Z(a)·Z(b) ≔ …

This page has to be read.  It says what a theorem `program.Meets spec` means, where `spec` is the text between ⊨ and ≔, part by part and
without any simplification.  Lean prints it again and compares it with the text (`Text.lean`).

**In short.**  In every course of events, let `K` be what the circuit does to the state, with its measurements.  Then for every line `A ↦ B`

    B · K = K · A        measuring B afterwards is the same as measuring A before

where the signs in `B` may depend on the bits that the program returns.
-/
namespace LogicalQ
open Complex
variable {n : ℕ}

/-! ## A program and its names -/

/-- The operators of a code on `k` qubits: its checks `S[0]`, `S[1]`, …, and X̄ and Z̄ of each logical qubit. -/
structure Rows where
  name : String
  k : ℕ
  S : List (Word k)
  X : List (Word k)
  Z : List (Word k)
deriving DecidableEq

/-- A name in the first line of a program: some qubits, or some bits.  Each bit is a condition on the results of the circuit.  A block of a
code has the operators of its code, too. -/
structure Port (n : ℕ) where
  name : String
  qubits : List (Fin n) := []
  bits : List Cond := []
  code : Option Rows := none

/-- A circuit, and the names of what goes in and of what comes out. -/
structure Program (n : ℕ) where
  circuit : Circuit n
  inputs : List (Port n)
  outputs : List (Port n)

/-! ## Operators as they are written -/

inductive Letter | I | X | Y | Z
/-- `a` or `a[i]`, where `a` is the name number `port`. -/
inductive Place
  | all (port : ℕ)
  | part (port i : ℕ)
/-- A condition on bits. -/
inductive Bit
  | const (b : Bool)
  | is (p : Place)
  | not (e : Bit)
  | and (e f : Bit)
  | or (e f : Bit)
  | xor (e f : Bit)
  | eq (e f : Bit)
  | ne (e f : Bit)
/-- An operator. -/
inductive Term
  | one
  /-- `XX(a, b)`: one letter for each qubit -/
  | on (letters : List Letter) (places : List Place)
  /-- `X̄(a)` or `X̄[i](a)` -/
  | xbar (i : Option ℕ) (port : ℕ)
  | ybar (i : Option ℕ) (port : ℕ)
  | zbar (i : Option ℕ) (port : ℕ)
  /-- `S[i](a)` -/
  | check (i : ℕ) (port : ℕ)
  | neg (t : Term)
  | mul (s t : Term)
  /-- `(−1)^e` -/
  | sign (e : Bit)

/-! ## What they mean -/

/-- The operator of a code, where the qubit `i` of the code is the qubit `qubits[i]` of the program. -/
def Word.placed {k : ℕ} (p : Word k) (qubits : List (Fin n)) : Word n := ⟨p.a, spread p.x, spread p.z⟩
where
  spread (v : BitVec k) : BitVec n := (qubits.zipIdx.filter fun x => v.toNat.testBit x.2).foldr (fun x u => .twoPow n x.1 ||| u) 0

def Letter.word (q : Fin n) : Letter → Word n
  | I => ⟨0, 0, 0⟩
  | X => .X q q.2
  | Y => .Y q q.2
  | Z => .Z q q.2

section Meaning
variable (ports : List (Port n))

def port (i : ℕ) : Port n := ports.getD i { name := "" }

def Place.qubits : Place → List (Fin n)
  | all p => (port ports p).qubits
  | part p i => (port ports p).qubits[i]?.toList
def Place.bits : Place → List Cond
  | all p => (port ports p).bits
  | part p i => (port ports p).bits[i]?.toList

/-- The value of a condition, if `t` are the results of the circuit.  (A place in a condition is always one bit.) -/
def Bit.at (t : Record) : Bit → Bool
  | const b => b
  | is p => (p.bits ports).any (·.at t)
  | not e => !e.at t
  | and e f => e.at t && f.at t
  | or e f => e.at t || f.at t
  | xor e f => e.at t ^^ f.at t
  | eq e f => e.at t == f.at t
  | ne e f => e.at t != f.at t

/-- An operator of the code of a block. -/
def Port.word (p : Port n) (row : (c : Rows) → List (Word c.k)) (i : ℕ) : Word n :=
  match p.code with
  | some c => ((row c).getD i ⟨0, 0, 0⟩).placed p.qubits
  | none => ⟨0, 0, 0⟩

/-- **The operator that a term means**, if `t` are the results of the circuit. -/
def Term.op (t : Record) : Term → Oper n
  | one => 1
  | on letters places => ((letters.zip (places.flatMap (·.qubits ports))).map fun x => (x.1.word x.2).pauli.op).prod
  | xbar i p => ((port ports p).word Rows.X (i.getD 0)).pauli.op
  | zbar i p => ((port ports p).word Rows.Z (i.getD 0)).pauli.op
  | ybar i p => I • (((port ports p).word Rows.X (i.getD 0)).pauli.op * ((port ports p).word Rows.Z (i.getD 0)).pauli.op)
  | check i p => ((port ports p).word Rows.S i).pauli.op
  | neg s => -s.op t
  | mul r s => r.op t * s.op t
  | sign e => if e.at ports t then -1 else 1

/-- The checks of all blocks. -/
def checks : List (Word n) := ports.flatMap fun p => match p.code with
  | some c => c.S.map (·.placed p.qubits)
  | none => []
end Meaning

/-- **What a specification means.**  For every state `ψ` on which all checks of the inputs have the value 1, and for every course of events
with results `t`, which does `K` to the state: all checks of the outputs have the value 1, and `B` after `K` is the same as `A` before `K`,
for every line `(A, B)` of the specification. -/
def Program.Meets (p : Program n) (spec : List (Term × Term)) : Prop :=
  ∀ ψ : State n, (∀ s ∈ checks p.inputs, s.pauli.op ψ = ψ) → ∀ t K, Run p.circuit.prog [] t K →
    (∀ s ∈ checks p.outputs, s.pauli.op (K ψ) = K ψ) ∧
    ∀ f ∈ spec, f.2.op p.outputs t (K ψ) = K (f.1.op p.inputs [] ψ)
end LogicalQ
