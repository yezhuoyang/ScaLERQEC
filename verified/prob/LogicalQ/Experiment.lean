import LogicalQ.Block
import LogicalQ.SameCircuit
import LogicalQ.FinalState
import LogicalQ.NoiseText
/-!
# The text of an assertion about the final state

`{ q : Rep3, Z̄(q) = (−1)^x } Wait(q) ∥ Flip(p) ∥ c ← Majority(d) { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 3·p² − 2·p³ }`

`Experiment` is this text as a tree.  `Experiment.Holds` is what it means, and `Experiment.text` prints it.  Lean compares the printed text with the one
that people get.  So nobody has to trust the program that wrote the tree, but this page.  It has to be read.

The operators are those of the program and of its codes: `Z̄(q)` is the same operator as in the specification of the program.
-/
namespace LogicalQ
open ScalerCore.Clifford (Op Factor Product)
open Noise (Sign Rate Model Data Values Start Asked Unequal Noisy Line Step)
variable {n : ℕ}

/-! ## The language -/

/-- An event about the final state: comparisons of operators with their values, or of bits, joined by ¬, ∧ and ∨. -/
inductive Event
  /-- `A = B`: a measurement of `A·B` gives +1 -/
  | same (A B : Term)
  /-- `A ≠ B` -/
  | differ (A B : Term)
  | equal (e f : Bit)
  | unequal (e f : Bit)
  | not (φ : Event)
  | and (φ χ : Event)
  | or (φ χ : Event)

/-- An assertion about a program with noise and with a decoder. -/
structure Experiment (n : ℕ) where
  name : String
  /-- the parameters `p : ℝ` and `x : 𝔹` -/
  numbers : List String := []
  bits : List String := []
  /-- `0 ≤ p ≤ 1/2` -/
  range : List (List Rate) := []
  /-- qubits of a reference: neither the program nor the noise knows them -/
  apart : List String := []
  /-- what is known at the beginning: `A = B` -/
  input : List (Term × Term)
  event : Event
  /-- `ℙ[event] = q`, `≤ q`, `≥ q` -/
  ends : List (Sign × Rate)
  /-- the names in `q, d ← Wait(q)`: those on the left, `Wait`, and what goes in -/
  returns : List String
  calls : String
  takes : List String
  program : Program n
  noise : Model
  data : Data := ⟨[], []⟩
  resting : List ℕ
  circuit : List Noise.Part
  /-- the name of the decoder, and what it answers -/
  decoded : String
  decoder : DecoderProof.IR.Tabled
  /-- the output of the program that the decoder gets -/
  reads : ℕ
  /-- the name of the answer, and how many bits it has -/
  answer : String × ℕ

/-! ## What the names are -/

/-- The same qubits, if there are `k` more. -/
def Port.up (k : ℕ) (p : Port n) : Port (n + k) := { p with qubits := p.qubits.map (Fin.castAdd k) }
/-- The same with the names that the assertion gives them. -/
def called (names : List String) (ports : List (Port n)) : List (Port n) := names.zipWith (fun s p => { p with name := s }) ports

namespace Experiment
variable (e : Experiment n)

/-- How many results the program has. -/
def size : ℕ := e.program.circuit.size
def references : List (Port (n + e.apart.length)) := (List.finRange e.apart.length).map fun i => { name := e.apart.get i, qubits := [Fin.natAdd n i] }
/-- The bits `x`.  Their numbers come after those of the results. -/
def known (first : ℕ) : List (Port (n + e.apart.length)) := e.bits.zipIdx.map fun x => { name := x.1, bits := [.sum (2 ^ (first + x.2))] }
def inputs : List (Port n) := called e.takes e.program.inputs
def outputs : List (Port n) := called e.returns e.program.outputs
/-- The names at the beginning. -/
def before : List (Port (n + e.apart.length)) := e.inputs.map (·.up _) ++ e.references ++ e.known 0
/-- The names at the end.  The bits of the answer have the last numbers. -/
def after : List (Port (n + e.apart.length)) := e.outputs.map (·.up _) ++ e.references ++ e.known e.size ++
  [{ name := e.answer.1, bits := (List.range e.answer.2).map fun i => .sum (2 ^ (e.size + e.bits.length + i)) }]
/-- Each input and each output has a name, and no name is for two things at the same time. -/
def named : Bool := e.takes.length = e.program.inputs.length && e.returns.length = e.program.outputs.length &&
  decide (e.before.map (·.name)).Nodup && decide (e.after.map (·.name)).Nodup
end Experiment

/-! ## What a comparison is -/

/-- The results in an XOR, as a number, and whether a 1 is added.  `none`: it is no XOR of results. -/
def Cond.xors : Cond → Option (ℕ × Bool)
  | .sum m => some (m, false)
  | .not e => e.xors.map fun x => (x.1, !x.2)
  | .xor e f => e.xors.bind fun x => f.xors.map fun y => (x.1 ^^^ y.1, x.2 ^^ y.2)
  | .or e f => match e.xors, f.xors with
    | some x, some (0, false) => some x
    | some (0, false), some y => some y
    | _, _ => none
  | _ => none

/-- `P = (−1)^(the bits of this number)` -/
structure Compared where
  operator : Product
  sum : ℕ
  sign : Bool

/-- `A = B` is the same as `A·B = 1`.  `none`: `A·B` has no value, because A and B anticommute, or a sign is no XOR. -/
def compared (ports : List (Port n)) (A B : Term) : Option Compared :=
  let w := (A.word ports).mul (B.word ports)
  w.minus.bind fun b => (Cond.xor (A.cond ports) (B.cond ports)).xors.map fun m => ⟨w.factors, m.1, b ^^ m.2⟩

/-- `e = f` for bits -/
def bitsCompared (ports : List (Port n)) (e f : Bit) : Option Compared := (Cond.xor (e.cond ports) (f.cond ports)).xors.map fun m => ⟨[], m.1, m.2⟩

namespace Event
/-- All comparisons, from the left to the right. -/
def parts (ports : List (Port n)) : Event → List (Option Compared)
  | same A B | differ A B => [compared ports A B]
  | equal e f | unequal e f => [bitsCompared ports e f]
  | not φ => φ.parts ports
  | and φ χ | or φ χ => φ.parts ports ++ χ.parts ports
def count : Event → ℕ
  | not φ => φ.count
  | and φ χ | or φ χ => φ.count + χ.count
  | _ => 1
/-- The event, where the first comparison has the number `k`. -/
def tree : Event → ℕ → Asked.Event
  | same .., k | equal .., k => .not (.unequal k)
  | differ .., k | unequal .., k => .unequal k
  | not φ, k => .not (φ.tree k)
  | and φ χ, k => .and (φ.tree k) (χ.tree (k + φ.count))
  | or φ χ, k => .or (φ.tree k) (χ.tree (k + φ.count))
end Event

namespace Experiment
variable (e : Experiment n)

/-- The bits of a number, below `k`. -/
def ones (m k : ℕ) : List ℕ := (List.range k).filter m.testBit

/-- What is known at the beginning: each check of the blocks as its type says, and then the lines of the assertion. -/
def lines : List (Option Compared) := (checks e.before).map (compared e.before · .one) ++ e.input.map fun l => compared e.before l.1 l.2
def start (x : List Bool) : Option Start := (e.lines.mapM id).map fun l => l.map fun c => (c.operator, (ones c.sum e.bits.length).foldr (fun i b => x.getD i false ^^ b) c.sign)

/-- The first results are the values that are known at the beginning.  The bit `x` is the one with the operator that has the value `(−1)^x`. -/
def place (i : ℕ) : Option ℕ := e.lines.findIdx? fun c => match c with
  | some c => c.sum = 2 ^ i && !c.sign
  | none => false

/-- The results of the program, as numbers of its measurements.  `none`: it has something that has no operation. -/
def results : Option (List Result) := (e.program.circuit.ops [] 0).map (·.2.1)

/-- A comparison in the event.  Its operator has the number `k`. -/
def part (s : List Result) (k : ℕ) (c : Compared) : Option (Unequal × List Product) := do
  let (l, b) ← numbersOf c.sum s
  let xs ← (ones (c.sum >>> e.size) e.bits.length).mapM e.place
  if b ^^ c.sign then none
  let operators := if c.operator = [] then [] else [c.operator]
  return ({ operators := operators.map fun _ => k, results := l.map (e.lines.length + ·) ++ xs,
            answer := ones (c.sum >>> (e.size + e.bits.length)) e.answer.2 }, operators)
def partsFrom (s : List Result) : ℕ → List (Option Compared) → Option (List Unequal × List Product)
  | _, [] => some ([], [])
  | k, c :: l => do
    let (u, P) ← e.part s k (← c)
    let (us, Ps) ← partsFrom s (k + P.length) l
    return (u :: us, P ++ Ps)

/-- **What is asked about the final state**, and the operators in it.  The decoder gets the bits of the output `reads`. -/
def asked : Option (Asked × List Product) := do
  let s ← e.results
  let bits ← (port e.program.outputs e.reads).bits.mapM fun b => do
    let (m, a) ← b.xors
    let (l, b) ← numbersOf m s
    if a ^^ b then none else some (l.map (e.lines.length + ·))
  let (parts, Ps) ← e.partsFrom s 0 (e.event.parts e.after)
  return ({ bits, parts, event := e.event.tree 0 }, Ps)

/-! ## What the assertion means -/

def isMark : Line → Bool
  | .mark .. => true
  | _ => false
/-- **The circuit with noise is one round of this program**: its operations are those of the program, and `at round` is at its beginning, on the qubits
that go in.  Every name has one meaning.  `given` are the operators that the lines `MPP` measure. -/
def same (given : List (List Op)) : Bool :=
  let c := Noise.clean (Noise.unroll e.circuit)
  e.named && e.program.known = 0 && e.resting = List.range n &&
  (match c with
    | .mark "round" groups :: rest => groups = (e.program.inputs.flatMap (·.qubits)).map (fun q => [q.val]) && !rest.any isMark
    | _ => false) &&
  match e.program.circuit.ops [] 0, Noise.steps given c with
  | some (l, _, _), some c => sameOps n l (Noise.allOps c)
  | _, _ => false

/-- The parameters have values in their range. -/
def InRange (V : Values) : Prop := ∀ r ∈ e.range, (r.map (·.at V)).Pairwise (· ≤ ·)

/-- **What the assertion means.**  For all values of the parameters in the range, for all bits `x`, and for every state in which the operators have the
values that the text says: at the end, ℙ[event] is as the text says. -/
def Holds : Prop := ∃ given asked operators, e.same given = true ∧ e.asked = some (asked, operators) ∧
  ∀ V : Values, e.data.Fits V → e.InRange V → ∀ x : List Bool, x.length = e.bits.length → ∃ start, e.start x = some start ∧
    ∀ b ∈ e.ends, e.noise.Ends e.resting (n + e.apart.length) start given (Noise.unroll e.circuit) V operators (asked.holds e.decoder.decoder) b.1 (b.2.at V)
end Experiment

/-! ## The text -/

def Event.text (ports : List (Port n)) : Event → Printed
  | same A B => { text := s!"{(A.text ports).text} = {(B.text ports).text}", sign := " = ", level := 4 }
  | differ A B => { text := s!"{(A.text ports).text} ≠ {(B.text ports).text}", sign := " ≠ ", level := 4 }
  | equal e f => (Bit.eq e f).text ports
  | unequal e f => (Bit.ne e f).text ports
  | not φ => { text := "¬" ++ (φ.text ports).within 7, level := 7 }
  | and φ χ => .join " ∧ " 2 (φ.text ports) (χ.text ports)
  | or φ χ => .join " ∨ " 2 (φ.text ports) (χ.text ports)

namespace Experiment
variable (e : Experiment n)

def comma (l : List String) : String := ", ".intercalate l
def kind (p : Port n) : String := match p.code, p.signs with
  | some c, .one => s!"{p.name} : {c.name}"
  | some _, _ => "?"
  | none, _ => if p.bits ≠ [] then "?" else if p.qubits.length = 1 then s!"{p.name} : 𝒬" else s!"{p.name} : 𝒬^{p.qubits.length}"
def asks : String := s!"ℙ[ {(e.event.text e.after).text} ]"
def endsText : String := match e.ends with
  | [(.eq, q)] => s!"{e.asks} = {q.text}"
  | [(.le, q)] => s!"{e.asks} ≤ {q.text}"
  | [(.ge, q)] => s!"{e.asks} ≥ {q.text}"
  | [(.ge, a), (.le, b)] => s!"{a.text} ≤ {e.asks} ≤ {b.text}"
  | _ => "?"
/-- `q, d ← Wait(q)` -/
def call : String := s!"{comma e.returns} ← {e.calls}({comma e.takes})"
/-- **The assertion that people read**: the name and the parameters, the range, the input, the event with its probability, the program, the noise and the decoder. -/
def text : List String := [
  " ".intercalate (s!"theorem {e.name}" :: e.numbers.map (s!"({·} : ℝ)") ++ e.bits.map (s!"({·} : 𝔹)")),
  comma (e.range.map fun r => " ≤ ".intercalate (r.map (·.text))),
  "{ " ++ comma (e.inputs.map kind ++ e.apart.map (s!"{·} : 𝒬") ++ e.input.map fun l => s!"{(l.1.text e.before).text} = {(l.2.text e.before).text}") ++ " }",
  "{ " ++ e.endsText ++ " }",
  e.call,
  s!"{e.noise.name}{Noise.given (e.noise.parameters.flatMap (·.1))}",
  s!"{e.answer.1} ← {e.decoded}({(port e.outputs e.reads).name})"]
end Experiment
end LogicalQ
