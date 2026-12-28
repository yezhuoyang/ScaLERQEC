import LogicalQ.Gates
/-!
# What the specification of a program means

    def Fix (a b : 𝒬) : (a b : 𝒬, m : 𝔹) ⊨ X(a)·X(b) ↦ (−1)^m, Z(a) ↦ Z(a)·Z(b) ≔ …

This page has to be read.  It says what a theorem `program.Meets spec` means, where `spec` is the text between ⊨ and ≔, part by part and
without any simplification.  Lean prints it again and compares it with the text (`Text.lean`).

New since 26 December 2026, and everything else is as it was:
* A type can say more about the checks of a block, `q : Five[s]` and `q : Five[?]`.  This is in `Signs`, in the field `signs` of `Port`, in
  `checks`, and in the two lines of `Program.Meets` that use `checks`.
* Bits can go in, `(x : 𝔹)`.  They are the first results: this is the field `known` of `Program`, and `r` in `Program.Meets`.
* A list of bits can be a table.  This is the field `columns` of `Port`, and it changes only names.

**In short.**  In every course of events, let `K` be what the circuit does to the state, with its measurements.  Then for every line `A ↦ B`

    B · K = K · A        measuring B afterwards is the same as measuring A before

where the signs in `B` may depend on the bits that the program returns.  And if a block of a code goes in or comes out, its checks have the
values that its type says.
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

/-- What a type says about the checks of a block.  (New.) -/
inductive Signs
  /-- `q : Five`: all checks are 1. -/
  | one
  /-- `q : Five[?]`: nothing.  The block is only a name for its qubits, with the operators of the code. -/
  | any
  /-- `q : Five[s]`: the check `S[i]` is `(−1)^s[i]`, where `s` is the name number `port`. -/
  | bits (port : ℕ)
deriving DecidableEq

/-- A name in the first line of a program: some qubits, or some bits.  Each bit is a condition on the results of the circuit.  A block of a
code has the operators of its code, too, and its type says something about the checks.  A table has its bits row after row.  (New: how many
`columns` it has, which only changes how its bits are written: `b[r, i]`.) -/
structure Port (n : ℕ) where
  name : String
  qubits : List (Fin n) := []
  bits : List Cond := []
  code : Option Rows := none
  signs : Signs := .one
  columns : ℕ := 0

/-- A circuit, and the names of what goes in and of what comes out. -/
structure Program (n : ℕ) where
  circuit : Circuit n
  inputs : List (Port n)
  outputs : List (Port n)
  /-- How many bits go in.  In every condition, they are the results 0, 1, …, and the first measurement of the circuit has the next number.
  (New.) -/
  known : ℕ := 0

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

/-- **What the types say about the checks of all blocks**: each of these terms has the value 1.  It is `S[i](q)` for a block `q : Five`, and
`(−1)^s[i]·S[i](q)` for `q : Five[s]`.  (New: before, every check had to be 1.) -/
def checks : List Term := ports.zipIdx.flatMap fun (b, p) => match b.code, b.signs with
  | some c, .one => (List.range c.S.length).map fun i => .check i p
  | some c, .bits s => (List.range c.S.length).map fun i => .mul (.sign (.is (.part s i))) (.check i p)
  | _, _ => []
end Meaning

/-- **What a specification means.**  For all values `r` of the bits that go in, for every state `ψ` for which the checks of the inputs are as
their types say, and for every course of events, which does `K` to the state and gives the results `t`, after those in `r`: the checks of the
outputs are as their types say, and `B` after `K` is the same as `A` before `K`, for every line `(A, B)` of the specification.
(New: `r`.  Before, no bits went in, and there was `[]` in its place.) -/
def Program.Meets (p : Program n) (spec : List (Term × Term)) : Prop :=
  ∀ r : Record, r.length = p.known →
  ∀ ψ : State n, (∀ s ∈ checks p.inputs, s.op p.inputs r ψ = ψ) → ∀ t K, Run p.circuit.prog r t K →
    (∀ s ∈ checks p.outputs, s.op p.outputs t (K ψ) = K ψ) ∧
    ∀ f ∈ spec, f.2.op p.outputs t (K ψ) = K (f.1.op p.inputs r ψ)
end LogicalQ
