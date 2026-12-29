import LogicalQ.Block
import LogicalQ.SameCircuit
import LogicalQ.FinalState
import LogicalQ.NoiseText
import LogicalQ.Memory
/-!
# The text of an assertion about the final state

`{ q : Rep3, Z̄(q) = (−1)^x } Wait(q) ∥ Flip(p) ∥ c ← Majority(d) { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 3·p² − 2·p³ }`

`Experiment` is this text as a tree.  `Experiment.Holds` is what it means, and `Experiment.text` prints it.  Lean compares the printed text with the one
that people get.  So nobody has to trust the program that wrote the tree, but this page.  It has to be read.

A block can have many logical qubits: `{ q : Bicycle, ∀ i ∈ {0..11}, Z̄[i](q) = 1 }` and `ℙ[ ∃ i ∈ {0..11}, Z̄[i](q) ≠ (−1)^c[i] ]`.

A program without blocks prepares all its qubits: `{ any state } L, s, e ← Memory(0) ∥ Noise(p) ∥ c ← D(d) { ℙ[ c ≠ L ] ≤ 1/1000 }`, with
`d ≔ s[0, i] ⊕ s[1, i] | i ∈ {0..7}, e[0]`.  Below a memory stands which code its block has, which operator it prepares, and what its results are.

There can be several calls, one after the other, and a loop: `for t ∈ {0..5} { (q, a[t] ← Wait(q)) ∥ Flip(p) } ; (q, d ← Checks(q, a)) ∥ nothing ; c ← D(d)`.

The operators are those of the program and of its codes: `Z̄(q)` is the same operator as in the specification of the program.
-/
namespace LogicalQ
open ScalerCore.Clifford (Op Factor Product)
open Noise (Sign Rate Model Data Values Start Asked Unequal Noisy Line Step)
variable {n : ℕ}

/-! ## The language -/

/-- An event about the final state: comparisons of operators with their values, or of bits, joined by ¬, ∧ and ∨, and ∃ and ∀ for a range of numbers. -/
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
  /-- `∃ i ∈ {a..a + more}, φ i`: this is `φ a ∨ φ (a + 1) ∨ … ∨ φ (a + more)`, see `Event.at_any` -/
  | any (i : String) (a more : ℕ) (φ : ℕ → Event)
  /-- `∀ i ∈ {a..a + more}, φ i`: this is `φ a ∧ φ (a + 1) ∧ … ∧ φ (a + more)`, see `Event.at_all` -/
  | all (i : String) (a more : ℕ) (φ : ℕ → Event)

/-- What is known at the beginning. -/
inductive Input
  /-- `A = B` -/
  | is (A B : Term)
  /-- `∀ i ∈ {a..a + more}, A = B`, where A and B depend on `i` -/
  | all (i : String) (a more : ℕ) (f : ℕ → Term × Term)

/-- The equations, each for one number. -/
def Input.lines : Input → List (Term × Term)
  | is A B => [(A, B)]
  | all _ a more f => (List.range (more + 1)).map fun j => f (a + j)

/-- A name on the left side of a call: `d`, or `a[t]` in a loop over `t`. -/
structure Called where
  name : String
  part : Option String := none

/-- Where the noise of the assertion is during a call: `∥ Flip(p)`, `∥ Flip(p) on {q[0], q[1]}`, or `∥ nothing`. -/
inductive Beside
  | all
  | only (places : List (String × ℕ))
  | nothing
deriving DecidableEq

/-- What a call runs: a program, a program with its time steps, or a memory with so many rounds. -/
inductive Body (n : ℕ)
  | program (p : Program n)
  | timed (p : Program n) (steps : List (Circuit n))
  | memory (m : Memory n) (rounds : ℕ)
instance : Coe (Program n) (Body n) := ⟨.program⟩
namespace Body
def whole : Body n → Program n
  | program p | timed p _ => p
  | memory m k => m.program k
/-- **The time steps**: the commands in one step happen together.  A program without `tick` is one step. -/
def steps : Body n → List (Circuit n)
  | program p => [p.circuit]
  | timed _ l => l
  | memory m k => m.steps k
/-- For a memory: the qubits of its block, and its time steps, cut where a round begins. -/
def turns : Body n → Option (List ℕ × List (List (Circuit n)))
  | memory m k => some ((m.round.inputs.flatMap (·.qubits)).map (·.val), m.turns k)
  | _ => none
/-- The time steps, one after the other, are the program. -/
def fits (b : Body n) : Bool := match b with
  | program _ => true
  | _ => b.steps.flatMap Circuit.flat = b.whole.circuit.flat
end Body

/-- `q, d ← Wait(q)`: the names of what comes out, the name of the program, and what goes in.  `0` is a bit that goes in with this value. -/
structure Call (n : ℕ) where
  returns : List Called
  calls : String
  takes : List String
  program : Body n
  noise : Beside := .all

/-- One call after the other: once, or for each `t ∈ {0..many − 1}`. -/
structure Turns (n : ℕ) where
  loop : Option (String × ℕ) := none
  calls : List (Call n)

/-- `s[0, 3]`, or `s[0, i] ⊕ s[1, i] | i ∈ {a..a + more}`, or `s[r, i] ⊕ s[r + 1, i] | r ∈ {a..a + more}, i ∈ {b..b + many}` -/
inductive Row
  | one (e : Bit)
  | all (i : String) (a more : ℕ) (e : ℕ → Bit)
  | each (r : String) (a more : ℕ) (i : String) (b many : ℕ) (e : ℕ → ℕ → Bit)

def Row.bits : Row → List Bit
  | one e => [e]
  | all _ a more e => (List.range (more + 1)).map fun j => e (a + j)
  | each _ a more _ b many e => (List.range (more + 1)).flatMap fun j => (List.range (many + 1)).map fun k => e (a + j) (b + k)

/-- What the decoder gets: the bits of an output, by its number, or `d ≔ s[0, 3], s[0, i] ⊕ s[1, i] | i ∈ {0..7}`. -/
inductive Reads
  | output (k : ℕ)
  | rows (name : String) (l : List Row)
instance (k : ℕ) : OfNat Reads k := ⟨.output k⟩

/-- Which sets of edges a decoder may take, if an edge has the probability `P`. -/
inductive Takes
  /-- A lightest set, if the edges weigh `round(scale·ln((1 − P)/P))`.  The assertion is about the decoder that it names. -/
  | lightest (scale : ℕ)
  /-- Every set that is at most `δ` heavier than a lightest one, if the edges weigh `ln((1 − P)/P)`.  The assertion is about all such decoders, and the one that it names is one of them. -/
  | near (δ : Rate)

/-- **What stands below a decoder**: the edges.  Each error is some edges together: the error number `j` at the place number `i` is those with the bits of `split[i][j]`. -/
structure Weighs where
  graph : DecoderProof.Graph
  split : List (List ℕ)
  takes : Takes
namespace Weighs
variable (w : Weighs) (V : Values) (T : List Noise.Fault)
/-- What these edges flip together, for a decoder that gets `D` bits. -/
def flips (D m : ℕ) : ℕ := (w.graph.zipIdx.map fun e => if m.testBit e.2 then e.1.dets ||| e.1.obs <<< D else 0).foldr (· ^^^ ·) 0
/-- **The probability of the edge number `i`**: that an odd number of errors contain it.  The places of `T` are independent, at each one there is at most one error, and `q` is the
probability that it contains the edge.  So this is `(1 − ∏ (1 − 2·q)) / 2`. -/
noncomputable def chance (i : ℕ) : ℝ :=
  (1 - ((T.zip w.split).map fun f => 1 - 2 * ((f.1.sets.zip f.2).map fun x => if x.2.testBit i then x.1.2.at V else 0).sum).prod) / 2
/-- `ln((1 − P)/P)` -/
noncomputable def exact (i : ℕ) : ℝ := Real.log ((1 - w.chance V T i) / w.chance V T i)
/-- What the edges of `C` weigh together. -/
noncomputable def heavy (C : DecoderProof.Choice) : ℝ := (w.graph.zipIdx.map fun e => if C e.2 then w.exact V T e.2 else 0).sum
/-- Together, the edges of an error flip what the error flips: the bits that the decoder gets, and then the parts of the event. -/
def Whole (D : ℕ) : Prop := T.length = w.split.length ∧ ∀ f ∈ T.zip w.split, f.1.sets.length = f.2.length ∧ ∀ x ∈ f.1.sets.zip f.2, x.1.1 = w.flips D x.2
/-- Each edge weighs `round(scale·ln((1 − P)/P))`. -/
def Rounded (scale : ℕ) : Prop := ∀ e ∈ w.graph.zipIdx, |(e.1.w : ℝ) - scale * w.exact V T e.2| ≤ 1 / 2
/-- **The decoder answers `L(C)`, where `C` is a lightest set of edges with `∂C = d`**, for all `d` of `D` bits. -/
def Lightest (D : ℕ) (decoder : ℕ → Option ℕ) : Prop := ∀ s < 2 ^ D, ∃ C, w.graph.Best s C ∧ decoder s = some (w.graph.observables C)
/-- **The decoder answers `L(C)`, where `C` is a set of edges with `∂C = d`, and at most `δ` heavier than any other one**, for all `d` of `D` bits. -/
def Near (D : ℕ) (δ : ℝ) (decoder : ℕ → Option ℕ) : Prop := ∀ s < 2 ^ D, ∃ C, w.graph.syndrome C = s ∧ decoder s = some (w.graph.observables C) ∧
  ∀ C', w.graph.syndrome C' = s → w.heavy V T C ≤ w.heavy V T C' + δ
/-- What the text says about the decoder `own`, for the errors `T` of the circuit. -/
def Right (D : ℕ) (own : ℕ → Option ℕ) : Prop := w.Whole T D ∧ match w.takes with
  | .lightest scale => w.Rounded V T scale ∧ w.Lightest D own
  | .near δ => w.Near V T D (δ.at V) own
/-- The decoders that the assertion is about. -/
def About (D : ℕ) (own decoder : ℕ → Option ℕ) : Prop := match w.takes with
  | .lightest _ => decoder = own
  | .near δ => w.Near V T D (δ.at V) decoder
end Weighs

/-- **Which decoders the assertion is about.** -/
inductive Whose
  /-- the one that it names -/
  | own
  /-- those whose sets of edges are like this, and the one that it names is one of them -/
  | sets (w : Weighs)
  /-- every function from the bits that a decoder gets to an answer or `⊥`: only for ends `≥` -/
  | every
  /-- There is no decoder, and only the shots count in which all bits `d` are 0: `ℙ[event | d = 0]`.  The list has the ends of `ℙ[d = 0]`: how often this is. -/
  | kept (often : List (Sign × Rate))
  /-- Only the shots count in which the first `first` bits of `d` are 0, and a decoder gets `d` then: `ℙ[event | d[0..first−1] = 0]`.  `often` has the ends of `ℙ[d[0..first−1] = 0]`.
  The decoders are those that answer like one of `sets` whenever a shot counts: what they do with another `d` does not matter.  The edges do not know about the choice of shots: `P` is
  the probability without a condition, and "lightest" is about all sets of edges with `∂C = d`. -/
  | keptSets (sets : Weighs) (first : ℕ) (often : List (Sign × Rate))

/-- An assertion about programs with noise and with a decoder. -/
structure Experiment (n : ℕ) where
  name : String
  /-- the parameters `p : ℝ`, and `x : 𝔹`, or `x : 𝔹^12`: then the name `x` is there twelve times, once for each bit -/
  numbers : List String := []
  bits : List String := []
  /-- `0 ≤ p ≤ 1/2`, and `1/1000 ≤ p ≤ 1/1000` is `p = 1/1000` -/
  range : List (List Rate) := []
  /-- qubits of a reference: neither the program nor the noise knows them.  For `r : 𝒬^12` the name `r` is there twelve times, once for each qubit -/
  apart : List String := []
  /-- what is known at the beginning -/
  input : List Input
  event : Event
  /-- `ℙ[event] = q`, `≤ q`, `≥ q` -/
  ends : List (Sign × Rate)
  runs : List (Turns n)
  noise : Model
  data : Data := ⟨[], []⟩
  resting : List ℕ
  circuit : List Noise.Part
  /-- the name of the decoder, and what it answers -/
  decoded : String := ""
  decoder : DecoderProof.IR.Tabled := ⟨.skip, 0, 0, 0, [], 0⟩
  whose : Whose := .own
  reads : Reads
  /-- the name of the answer, and how many bits it has -/
  answer : String × ℕ := ("", 0)

/-! ## The calls, one after the other -/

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

/-- What a name stands for between two calls.  `a[t]` has the name `a` and the number `t`.  The bits are XORs of results, where all measurements have numbers. -/
structure Known (n : ℕ) where
  name : String
  part : Option ℕ := none
  port : Port n

/-- One call of the circuit. -/
structure Did where
  /-- the operations of each time step -/
  steps : List (List Op)
  /-- the qubits that go in, if the call has noise -/
  noisy : Option (List ℕ)
  /-- for a memory: the qubits of its block, and the operations, cut where a round begins -/
  turns : Option (List ℕ × Option (List (List Op))) := none

/-- What the calls do up to here. -/
structure Course (n : ℕ) where
  known : List (Known n)
  /-- how many measurements there are -/
  size : ℕ := 0
  done : List Did := []

namespace Course
variable (w : Course n)
/-- The qubits with this name. -/
def qubits (x : String) : Option (List (Fin n)) := (w.known.find? fun k => k.name = x && k.part.isNone && !k.port.qubits.isEmpty).map (·.port.qubits)
/-- The bits with this name.  Those of `a` are the bits of `a[0]`, `a[1]`, …, if these are there. -/
def bits (x : String) : Option (List Cond) :=
  let l := w.known.filter fun k => k.name = x && k.port.qubits.isEmpty
  if l.map (·.part) = [none] ∨ l.map (·.part) = (List.range l.length).map some then some (l.flatMap (·.port.bits)) else none
/-- The number of a result, or 0, if the bit is nothing else. -/
def one : Cond → Option Result
  | .sum 0 => some (.value false)
  | .sum m => if m = 2 ^ m.log2 then some (.number m.log2) else none
  | _ => none
/-- A name for qubits stands for what the call returns.  A name for bits is used once. -/
def put (k : Known n) : Option (Course n) :=
  if k.port.qubits.isEmpty then
    if w.known.any fun l => l.name = k.name && l.part = k.part then none else some { w with known := w.known ++ [k] }
  else if w.known.any fun l => l.name = k.name then some { w with known := w.known.map fun l => if l.name = k.name then k else l }
  else some { w with known := w.known ++ [k] }
end Course

/-- The bit of a program as an XOR of measurements.  `s` are the results of the program. -/
def Cond.numbered (s : List Result) (b : Cond) : Option Cond := b.xors.bind fun x => (numbersOf x.1 s).map fun y =>
  let m := y.1.foldr (fun i m => 2 ^ i ^^^ m) 0
  if x.2 ^^ y.2 then .not (.sum m) else .sum m

/-- The qubits with noise, if these go in. -/
def Beside.qubits (own : List (String × List (Fin n))) : Beside → Option (Option (List ℕ))
  | .all => some (some (own.flatMap fun x => x.2.map (·.val)))
  | .only l => if l = [] ∨ ¬ l.Nodup then none else (l.mapM fun p => (own.find? (·.1 = p.1)).bind fun x => x.2[p.2]?).map fun l => some (l.map (·.val))
  | .nothing => some none

/-- The operations of each circuit, one after the other, and the results. -/
def opsOf : List (Circuit n) → List Result → ℕ → Option (List (List Op) × List Result × ℕ)
  | [], s, k => some ([], s, k)
  | c :: l, s, k => (c.ops s k).bind fun x => (opsOf l x.2.1 x.2.2).map fun y => (x.1 :: y.1, y.2)

/-- In a time step each qubit has one operation.  So `|0⟩` and then H, both in one step, is the operation `|+⟩`. -/
def joined : List Op → List Op
  | [] => []
  | [o] => [o]
  | .reset a :: o :: l => if !a.x && a.z && (Noise.Gate.H.on a.qubit).any (sameOp · o) then .reset ⟨a.qubit, true, false⟩ :: joined l else .reset a :: joined (o :: l)
  | o :: o' :: l => o :: joined (o' :: l)
/-- The operations in a step of the program. -/
def Body.step : Body n → List Op → List Op
  | program _, l => l
  | _, l => joined l

/-- The operations of parts of a program, one part after the other. -/
def turnsOf : List (List (Circuit n)) → List Result → ℕ → Option (List (List Op))
  | [], _, _ => some []
  | c :: l, s, k => (opsOf c s k).bind fun x => (turnsOf l x.2.1 x.2.2).map (x.1.flatMap joined :: ·)

/-- **One call.**  The qubits that go in are those with the same name, and so are the bits.  Each bit that goes in is 0 or a result of a measurement, and in the program these are the
results 0, 1, 2, … -/
def Call.go (c : Call n) (t : Option (String × ℕ)) (w : Course n) : Option (Course n) := do
  let p := c.program.whole
  let inputs := c.takes.zip p.inputs
  let own := inputs.filter fun x => !x.2.qubits.isEmpty
  let given ← (inputs.filter fun x => x.2.qubits.isEmpty).mapM fun x => if x.1 = "0" then some (x.2.bits.map fun _ => .sum 0) else w.bits x.1
  let known ← given.flatten.mapM Course.one
  let bits := p.inputs.flatMap fun p => if p.qubits.isEmpty then p.bits.map Cond.xors else []
  if !(c.program.fits && c.takes.length = p.inputs.length && c.returns.length = p.outputs.length && (own.all fun x => w.qubits x.1 = some x.2.qubits) &&
      bits = ((List.range p.known).map fun i => some (2 ^ i, false)) && known.length = p.known) then none
  let first := w.size
  let (steps, s, k) ← opsOf c.program.steps known.reverse first
  let places ← c.noise.qubits (own.map fun x => (x.1, x.2.qubits))
  let left := w.known.filter fun k => !(own.any fun x => x.1 = k.name) || c.returns.any fun y => y.name = k.name
  let w := { known := left, size := k, done := w.done ++ [⟨steps.map c.program.step, places, c.program.turns.map fun x => (x.1, turnsOf x.2 known.reverse first)⟩] }
  (c.returns.zip p.outputs).foldlM (init := w) fun w x => do
    let part ← match x.1.part, t with
      | none, _ => some none
      | some i, some (j, t) => if i = j then some (some t) else none
      | some _, none => none
    w.put { name := x.1.name, part, port := { x.2 with bits := ← x.2.bits.mapM (·.numbered s) } }

/-- All calls of a line. -/
def Turns.go (r : Turns n) (w : Course n) : Option (Course n) := match r.loop with
  | none => r.calls.foldlM (fun w c => c.go none w) w
  | some (x, many) => (List.range many).foldlM (fun w t => r.calls.foldlM (fun w c => c.go (some (x, t)) w) w) w

/-! ## What the names are -/

/-- The same qubits, if there are `k` more. -/
def Port.up (k : ℕ) (p : Port n) : Port (n + k) := { p with qubits := p.qubits.map (Fin.castAdd k) }
/-- The same with the names that the assertion gives them. -/
def called (names : List String) (ports : List (Port n)) : List (Port n) := names.zipWith (fun s p => { p with name := s }) ports
/-- `a[t]` -/
def Known.whole (k : Known n) : Port n := { k.port with name := match k.part with | none => k.name | some t => s!"{k.name}[{t}]" }

namespace Experiment
variable (e : Experiment n)

/-- What goes into the first call, and no later call can need more. -/
def inputs : List (Port n) := match e.runs.flatMap (·.calls) with
  | c :: _ => (called c.takes c.program.whole.inputs).filter (·.name ≠ "0")
  | [] => []
/-- **What all calls do.** -/
def course : Option (Course n) := e.runs.foldlM (fun w r => r.go w) { known := (e.inputs.filter fun p => !p.qubits.isEmpty).map fun p => { name := p.name, port := p } }
/-- How many measurements there are. -/
def size : ℕ := (e.course.map (·.size)).getD 0
def references : List (Port (n + e.apart.length)) := e.apart.eraseDups.map fun x =>
  { name := x, qubits := ((List.finRange e.apart.length).filter (e.apart.get · = x)).map (Fin.natAdd n) }
/-- The bits `x`, or `x[0]`, `x[1]`, ….  Their numbers come after those of the results. -/
def known (first : ℕ) : List (Port (n + e.apart.length)) := e.bits.eraseDups.map fun x =>
  { name := x, bits := (e.bits.zipIdx.filter (·.1 = x)).map fun y => .sum (2 ^ (first + y.2)) }
/-- What the calls return. -/
def outputs : List (Port n) := (e.course.map fun w => w.known.map (·.whole)).getD []
/-- The names at the beginning. -/
def before : List (Port (n + e.apart.length)) := e.inputs.map (·.up _) ++ e.references ++ e.known 0
/-- The names at the end.  The bits of the answer have the last numbers. -/
def after : List (Port (n + e.apart.length)) := e.outputs.map (·.up _) ++ e.references ++ e.known e.size ++
  [{ name := e.answer.1, bits := (List.range e.answer.2).map fun i => .sum (2 ^ (e.size + e.bits.length + i)) }]
/-- The name of what the decoder gets. -/
def gets : String := match e.reads with
  | .output k => (port e.outputs k).name
  | .rows d _ => d
/-- No name is for two things at the same time. -/
def named : Bool := decide (e.before.map (·.name)).Nodup && decide (e.after.map (·.name)).Nodup && match e.reads with
  | .output _ => true
  | .rows d _ => e.after.all (·.name ≠ d)
end Experiment

/-! ## What a comparison is -/

/-- `P = (−1)^(the bits of this number)` -/
structure Compared where
  operator : Product
  sum : ℕ
  sign : Bool

/-- `A = B` is the same as `A·B = 1`.  `none`: `A·B` has no value, because A and B anticommute, or a sign is no XOR, or A or B is about something that is not there. -/
def compared (ports : List (Port n)) (A B : Term) : Option Compared :=
  if !(A.there ports && B.there ports) then none else
  let w := (A.word ports).mul (B.word ports)
  w.minus.bind fun b => (Cond.xor (A.cond ports) (B.cond ports)).xors.map fun m => ⟨w.factors, m.1, b ^^ m.2⟩

/-- `e = f` for bits -/
def bitsCompared (ports : List (Port n)) (e f : Bit) : Option Compared := if !(e.there ports && f.there ports) then none else (Cond.xor (e.cond ports) (f.cond ports)).xors.map fun m => ⟨[], m.1, m.2⟩

namespace Event
/-- The operators that are written letter by letter: `XXX(q)`. -/
def letters : Event → List Term
  | same A B | differ A B => [A, B].filter fun | .on .. => true | _ => false
  | not φ => φ.letters
  | and φ χ | or φ χ => φ.letters ++ χ.letters
  | any _ a more φ | all _ a more φ => (List.range (more + 1)).flatMap fun j => (φ (a + j)).letters
  | _ => []
/-- All comparisons, from the left to the right. -/
def parts (ports : List (Port n)) : Event → List (Option Compared)
  | same A B | differ A B => [compared ports A B]
  | equal e f | unequal e f => [bitsCompared ports e f]
  | not φ => φ.parts ports
  | and φ χ | or φ χ => φ.parts ports ++ χ.parts ports
  | any _ a more φ | all _ a more φ => (List.range (more + 1)).flatMap fun j => (φ (a + j)).parts ports
def count : Event → ℕ
  | not φ => φ.count
  | and φ χ | or φ χ => φ.count + χ.count
  | any _ a more φ | all _ a more φ => ((List.range (more + 1)).map fun j => (φ (a + j)).count).sum
  | _ => 1
/-- How many comparisons stand before those of `φ (a + j)`. -/
def before (φ : ℕ → Event) (a j : ℕ) : ℕ := ((List.range j).map fun l => (φ (a + l)).count).sum
/-- The event, where the first comparison has the number `k`. -/
def tree : Event → ℕ → Asked.Event
  | same .., k | equal .., k => .not (.unequal k)
  | differ .., k | unequal .., k => .unequal k
  | not φ, k => .not (φ.tree k)
  | and φ χ, k => .and (φ.tree k) (χ.tree (k + φ.count))
  | or φ χ, k => .or (φ.tree k) (χ.tree (k + φ.count))
  | any _ a more φ, k => (List.range more).foldl (fun A j => .or A ((φ (a + (j + 1))).tree (k + before φ a (j + 1)))) ((φ a).tree k)
  | all _ a more φ, k => (List.range more).foldl (fun A j => .and A ((φ (a + (j + 1))).tree (k + before φ a (j + 1)))) ((φ a).tree k)

/-- **∃ is one of these events.** -/
theorem at_any (i : String) (a more : ℕ) (φ : ℕ → Event) (k : ℕ) (u : ℕ → Bool) :
    ((any i a more φ).tree k).at u = true ↔ ∃ j ≤ more, ((φ (a + j)).tree (k + before φ a j)).at u = true := by
  induction more with
  | zero => simp [tree, before]
  | succ m ih =>
    simp only [tree, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, Asked.Event.at, Bool.or_eq_true] at ih ⊢
    rw [ih]
    constructor
    · rintro (⟨j, hj, h⟩ | h)
      · exact ⟨j, by omega, h⟩
      · exact ⟨m + 1, le_rfl, h⟩
    · rintro ⟨j, hj, h⟩
      rcases Nat.lt_or_ge m j with hm | hm
      · obtain rfl : j = m + 1 := by omega
        exact .inr h
      · exact .inl ⟨j, hm, h⟩

/-- **∀ is all of these events.** -/
theorem at_all (i : String) (a more : ℕ) (φ : ℕ → Event) (k : ℕ) (u : ℕ → Bool) :
    ((all i a more φ).tree k).at u = true ↔ ∀ j ≤ more, ((φ (a + j)).tree (k + before φ a j)).at u = true := by
  induction more with
  | zero => simp [tree, before]
  | succ m ih =>
    simp only [tree, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, Asked.Event.at, Bool.and_eq_true] at ih ⊢
    rw [ih]
    constructor
    · rintro ⟨h, h'⟩ j hj
      rcases Nat.lt_or_ge m j with hm | hm
      · obtain rfl : j = m + 1 := by omega
        exact h'
      · exact h j hm
    · exact fun h => ⟨fun j hj => h j (by omega), h (m + 1) le_rfl⟩
end Event

namespace Experiment
variable (e : Experiment n)

/-- The bits of a number, below `k`. -/
def ones (m k : ℕ) : List ℕ := onesOf m k

/-- What is known at the beginning: each check of the blocks as its type says, and then the lines of the assertion.  If this is nothing, it is `1 = 1`. -/
def lines : List (Option Compared) := match (checks e.before).map (compared e.before · .one) ++ (e.input.flatMap Input.lines).map fun l => compared e.before l.1 l.2 with
  | [] => [some ⟨[], 0, false⟩]
  | l => l
def start (x : List Bool) : Option Start := (e.lines.mapM id).map fun l => l.map fun c => (c.operator, (ones c.sum e.bits.length).foldr (fun i b => x.getD i false ^^ b) c.sign)

/-- The first results are the values that are known at the beginning.  The bit `x` is the one with the operator that has the value `(−1)^x`. -/
def place (i : ℕ) : Option ℕ := e.lines.findIdx? fun c => match c with
  | some c => c.sum = 2 ^ i && !c.sign
  | none => false

/-- A comparison in the event.  Its operator has the number `k`.  The sign is in `Asked.minus`. -/
def part (size k : ℕ) (c : Compared) : Option (Unequal × List Product) := do
  let xs ← (ones (c.sum >>> size) e.bits.length).mapM e.place
  let operators := if c.operator = [] then [] else [c.operator]
  return ({ operators := operators.map fun _ => k, results := (ones c.sum size).map (e.lines.length + ·) ++ xs,
            answer := ones (c.sum >>> (size + e.bits.length)) e.answer.2 }, operators)
def partsFrom (size : ℕ) : ℕ → List (Option Compared) → Option (List Unequal × List Product)
  | _, [] => some ([], [])
  | k, c :: l => do
    let (u, P) ← e.part size k (← c)
    let (us, Ps) ← partsFrom size (k + P.length) l
    return (u :: us, P ++ Ps)

/-- **The bits that the decoder gets**, in this order. -/
def given : Option (List Cond) := match e.reads with
  | .output k => some (port e.outputs k).bits
  | .rows _ l => (l.flatMap Row.bits).mapM fun b => if b.there e.outputs then some (b.cond e.outputs) else none
/-- **What is asked about the final state**, and the operators in it. -/
def asked : Option (Asked × List Product) := do
  let w ← e.course
  let bits ← (← e.given).mapM fun b => do
    let (m, a) ← b.xors
    if a then none else some ((ones m w.size).map (e.lines.length + ·))
  let compared := e.event.parts e.after
  let (parts, Ps) ← e.partsFrom w.size 0 compared
  let minus := (List.range compared.length).filter fun k => (compared[k]?.bind id).any (·.sign)
  return ({ bits, parts, event := e.event.tree 0, minus }, Ps)

/-! ## What the assertion means -/

def isMark : Line → Bool
  | .mark .. => true
  | _ => false
/-- An operation without noise. -/
def isIdeal : Line → Bool
  | .op _ _ ideal => ideal
  | _ => false
/-- The end of a time step, `TICK` -/
def isTick : Line → Bool
  | .tick => true
  | _ => false
/-- The first lines, with so many operations, up to the end of the last time step. -/
def cut : ℕ → List (Line × Step) → List (Line × Step) × List (Line × Step)
  | _, [] => ([], [])
  | 0, l => l.span fun x => isTick x.1
  | k + 1, x :: l => let (a, b) := cut (k + 1 - (Noise.allOps [x.2]).length) l; (x :: a, b)
/-- No line is a mark or ideal. -/
def plain (l : List Line) : Bool := !l.any fun l => isMark l || isIdeal l
/-- **There is a mark where a round begins**, on these qubits, and nowhere else.  `same` compares the operations of each part with those of its lines. -/
def atRounds (same : List Op → List Op → Bool) (groups : List (List ℕ)) : List (List Op) → List (Line × Step) → Bool
  | [], _ => false
  | [part], c => plain (c.map (·.1)) && same part (Noise.allOps (c.map (·.2)))
  | part :: more, c => let (own, rest) := c.span fun x => !isMark x.1
    plain (own.map (·.1)) && same part (Noise.allOps (own.map (·.2))) && match rest with
    | (.mark "round" groups', _) :: rest => groups' = groups && atRounds same groups more rest
    | _ => false
/-- **The noise of a call is where the text says.**  In a call with noise no operation is ideal.  If there can be noise at marks, the call begins with `at round`, on the qubits that go
in, and in a memory each round begins with it, on the qubits of the block.  In a call beside `nothing`, there are only ideal operations, and time steps with only these have no noise. -/
def placed (same : List Op → List Op → Bool) (marks : Bool) (did : Did) (own : List (Line × Step)) : Bool :=
  let lines := own.map (·.1)
  match did.noisy, did.turns with
  | some _, some (block, parts) => if marks then (parts.map fun l => atRounds same (block.map ([·])) l own).getD false else plain lines
  | some qubits, none => match lines with
    | .mark "round" groups :: rest => groups = qubits.map ([·]) && plain rest
    | _ => !marks && plain lines
  | none, _ => lines.all fun l => isIdeal l || isTick l
/-- **These lines are these calls**, one after the other.  Each call has its own lines, with its operations and its noise. -/
def fits (marks : Bool) : List Did → List (Line × Step) → Bool
  | [], c => c.isEmpty
  | did :: more, c =>
    let (own, rest) := if more.isEmpty then (c, []) else cut did.steps.flatten.length c
    sameOps n did.steps.flatten (Noise.allOps (own.map (·.2))) && fits marks more rest && placed (sameOps n) marks did own
/-- The operations of each time step.  A time step ends with `TICK`. -/
def inTime : List (Line × Step) → List (List Op)
  | [] => [[]]
  | (.tick, _) :: l => [] :: inTime l
  | x :: l => match inTime l with
    | [] => []
    | o :: l => (Noise.allOps [x.2] ++ o) :: l
/-- **The time steps of the circuit are those of the calls**, one after the other, and nothing comes after the last one. -/
def sameTime (l : List Did) (c : List (Line × Step)) : Bool :=
  let (own, steps) := (inTime c, l.flatMap (·.steps) ++ [[]])
  own.length = steps.length && (own.zip steps).all fun x => sameOps n x.1 x.2
/-- The noise is only at marks, and not at operations.  `on {q[0]}` does not say which operations have noise. -/
def marked : Bool := e.noise.rules.all fun r => match r.spot with
  | .mark _ => true
  | _ => r.happens.isEmpty
/-- There is noise at marks. -/
def marks : Bool := e.noise.rules.any fun r => match r.spot with
  | .mark _ => !r.happens.isEmpty
  | _ => false
/-- There is noise on qubits that rest: then the time steps count. -/
def rests : Bool := e.noise.rules.any fun r => match r.spot with
  | .idle _ | .wait => !r.happens.isEmpty
  | _ => false
/-- Does a call have noise on some of its qubits? -/
def partly : Bool := e.runs.any fun r => r.calls.any fun c => match c.noise with
  | .only _ => true
  | _ => false
/-- The sets of qubits and the tables of qubits that the noise model names. -/
def asksFor (table : Bool) : List String := (e.noise.parameters.filter fun x => decide (x.2 ∈ if table then [.turn] else [.set, .set₂])).flatMap (·.1)
/-- **Each of them is there**, and each name and each entry of a table is there once.  So there are such sets, and the text says which ones. -/
def complete : Bool :=
  let once (l : List String) := decide l.Nodup
  once (e.data.sets.map (·.1)) && once (e.data.turns.map (·.1)) && (e.data.turns.all fun x => decide (x.2.map (·.1)).Nodup) &&
  (e.asksFor false).all (e.data.sets.map (·.1)).contains && (e.asksFor true).all (e.data.turns.map (·.1)).contains
/-- The text shows that a ≤ b: they are the same, or both are numbers such as `1/1000`. -/
def atMost (a b : Rate) : Bool := a = b || match a.term [], b.term [] with
  | some x, some y => Nat.ble (x.1 * y.2.1) (y.1 * x.2.1)
  | _, _ => false
/-- The same from one range, such as `0 ≤ p ≤ 1/2`: `a` is at most one of its parts, and this one or a later one is at most `b`. -/
def atMostIn (a b : Rate) : List Rate → Bool
  | [] => false
  | x :: l => (atMost a x && (x :: l).any (atMost · b)) || atMostIn a b l
/-- **The noise model allows every value that the text allows**: its numbers are at least 0, and as the model says, for example `p ≤ 3/4`.  No text gives the entries of a table of
rates, so a model that has one is refused. -/
def allowed : Bool :=
  let below (a b : Rate) : Bool := atMost a b || e.range.any (atMostIn a b)
  e.noise.tables.isEmpty && e.noise.numbers.all (fun x => below (.num 0 0) (.name x)) && e.noise.promises.all fun
    | .range a b => below a b
    | _ => true
/-- **The circuit with noise is that of the calls.**  Every name has one meaning, and the noise model allows the range.  `given` are the operators that the lines `MPP` measure. -/
def same (given : List (List Op)) : Bool :=
  let c := Noise.clean (Noise.unroll e.circuit)
  e.named && e.complete && e.allowed && (!e.partly || e.marked) && e.resting = List.range n && match e.course, Noise.steps given c with
  | some w, some s => fits (n := n) e.marks w.done (c.zip s) && (!e.rests || sameTime (n := n) w.done (c.zip s))
  | _, _ => false

/-- The parameters have values in their range. -/
def InRange (V : Values) : Prop := ∀ r ∈ e.range, (r.map (·.at V)).Pairwise (· ≤ ·)

theorem atMost_right {V : Values} {a b : Rate} (h : atMost a b = true) : a.at V ≤ b.at V := by
  simp only [atMost, Bool.or_eq_true, decide_eq_true_eq] at h
  rcases h with rfl | h
  · exact le_rfl
  split at h
  · rename_i x y hx hy
    have none : Noise.Terms.Right [] V 1 := fun _ h => absurd h List.not_mem_nil
    obtain ⟨x0, hx⟩ := Rate.term_right none hx
    obtain ⟨y0, hy⟩ := Rate.term_right none hy
    rw [hx, hy, one_pow, one_pow, mul_one, mul_one, div_le_div_iff₀ (by exact_mod_cast x0) (by exact_mod_cast y0)]
    exact_mod_cast Nat.le_of_ble_eq_true h
  · cases h
theorem atMostIn_right {V : Values} {a b : Rate} : ∀ {l : List Rate}, (l.map (·.at V)).Pairwise (· ≤ ·) → atMostIn a b l = true → a.at V ≤ b.at V
  | [], _, h => by cases h
  | x :: l, sorted, h => by
    rw [List.map_cons, List.pairwise_cons] at sorted
    simp only [atMostIn, Bool.or_eq_true, Bool.and_eq_true, List.any_eq_true] at h
    rcases h with ⟨h1, y, hy, h2⟩ | h
    · refine (atMost_right h1).trans (le_trans ?_ (atMost_right h2))
      rcases List.mem_cons.1 hy with rfl | hy
      · exact le_rfl
      · exact sorted.1 _ (List.mem_map_of_mem hy)
    · exact atMostIn_right sorted.2 h
/-- **What `allowed` says**: the noise model allows all values of the parameters in the range. -/
theorem allowed_right {e : Experiment n} (h : e.allowed = true) {V : Values} (inside : e.InRange V) : e.noise.InRange V := by
  simp only [allowed, Bool.and_eq_true, List.all_eq_true, List.isEmpty_iff] at h
  obtain ⟨⟨none, numbers⟩, promises⟩ := h
  have below {a b : Rate} (h : (atMost a b || e.range.any (atMostIn a b)) = true) : a.at V ≤ b.at V := by
    rcases Bool.or_eq_true_iff.1 h with h | h
    · exact atMost_right h
    · obtain ⟨r, hr, h⟩ := List.any_eq_true.1 h
      exact atMostIn_right (inside r hr) h
  refine ⟨fun x hx => by simpa [Rate.at] using below (numbers x hx), fun x hx => by simp [none] at hx, fun p hp => ?_⟩
  have this := promises p hp
  cases p with
  | range a b =>
    have same (qs : List ℕ) : ({ V with number := fun x => if x ∈ e.noise.tables then V.table x qs else V.number x } : Values) = V := by simp [none]
    exact fun qs => (congrArg a.at (same qs)).le.trans (below this)
  | _ => trivial

/-- The memories in the text. -/
def memories : List (Call n × Memory n × ℕ) := (e.runs.flatMap (·.calls)).filterMap fun c => match c.program with
  | .memory m k => some (c, m, k)
  | _ => none
/-- **What stands below a memory**: its preparation, each round and its last measurements do what they promise, and they fit together. -/
def Right : Prop := ∀ c ∈ e.memories, c.2.1.start.Meets c.2.1.begins ∧ c.2.1.round.Meets c.2.1.keeps ∧ c.2.1.finish.Meets c.2.1.ends ∧ c.2.1.fits = true
/-- Without a memory there is nothing to say. -/
theorem right_none {e : Experiment n} (h : e.memories = []) : e.Right := fun _ hc => absurd (h ▸ hc) List.not_mem_nil
theorem right_one {e : Experiment n} {c : Call n} {m : Memory n} {k : ℕ} (h : e.memories = [(c, m, k)]) (begins : m.start.Meets m.begins)
    (keeps : m.round.Meets m.keeps) (ends : m.finish.Meets m.ends) (fits : m.fits = true) : e.Right := fun c' hc => by
  obtain rfl := List.mem_singleton.1 (h ▸ hc)
  exact ⟨begins, keeps, ends, fits⟩

/-- **What the assertion means.**  The memories are right.  For all values of the parameters in the range, for all bits `x`, and for every state in which the operators have the
values that the text says: at the end, ℙ[event] is as the text says, and what stands below the decoder is right for the errors of this circuit.
`same` says that the noise model allows this range.  A model can also say no range, or one with p > 1.  Numbers that are no probabilities mean no error (`Choice.law`), so whoever writes
a model has to prove that all its numbers are probabilities: `Model.Promised`.
With `keptSets`, a decoder agrees with one of the class for each `d` that counts.  It may answer anything for the others, because those shots are not counted. -/
def Holds : Prop := e.Right ∧ ∃ given asked operators, e.same given = true ∧ e.asked = some (asked, operators) ∧
  ∀ V : Values, e.data.Fits V → e.InRange V → ∀ x : List Bool, x.length = e.bits.length → ∃ start, e.start x = some start ∧
    let is := e.noise.Ends e.resting (n + e.apart.length) start given (Noise.unroll e.circuit) V operators
    let isIf := e.noise.EndsIf e.resting (n + e.apart.length) start given (Noise.unroll e.circuit) V operators
    let ends := fun decoder => ∀ b ∈ e.ends, is (asked.holds decoder) b.1 (b.2.at V)
    match e.whose with
    | .own => ends e.decoder.decoder
    | .sets w => ∃ T, asked.table (n + e.apart.length) start given (Noise.unroll e.circuit) operators = some T ∧
        w.Right (e.noise.values V) T asked.bits.length e.decoder.decoder ∧
        ∀ decoder, w.About (e.noise.values V) T asked.bits.length e.decoder.decoder decoder → ends decoder
    | .every => (∀ b ∈ e.ends, b.1 = .ge) ∧ ∀ decoder, ends decoder
    | .kept often => let zero := fun r _ => asked.word r = 0
        often ≠ [] ∧ (∀ u ∈ asked.parts, u.answer = []) ∧ (∀ b ∈ often, is zero b.1 (b.2.at V)) ∧
        ∀ b ∈ e.ends, isIf (asked.holds fun _ => none) zero b.1 (b.2.at V)
    | .keptSets w first often => let zero := fun r _ => asked.word r % 2 ^ first = 0
        0 < first ∧ first ≤ asked.bits.length ∧ often ≠ [] ∧ (∀ b ∈ often, is zero b.1 (b.2.at V)) ∧
        ∃ T, asked.table (n + e.apart.length) start given (Noise.unroll e.circuit) operators = some T ∧
          w.Right (e.noise.values V) T asked.bits.length e.decoder.decoder ∧
          ∀ decoder one, w.About (e.noise.values V) T asked.bits.length e.decoder.decoder one → (∀ s, s % 2 ^ first = 0 → decoder s = one s) →
            ∀ b ∈ e.ends, isIf (asked.holds decoder) zero b.1 (b.2.at V)
end Experiment

/-! ### Examples: the time steps -/

/-- Are these the time steps of the circuit?  The program has one qubit. -/
private def timeTest (steps : List (Circuit 1)) (c : List Line) : Bool := match opsOf steps [] 0, Noise.steps (c.map fun _ => []) c with
  | some (l, _), some s => Experiment.sameTime (n := 1) [{ steps := l.map joined, noisy := some [] }] (c.zip s)
  | _, _ => false
example : timeTest [.prepare 0, .H 0] [.op .R [[0]], .tick, .op .H [[0]], .tick] = true := by decide +kernel
-- one step more, one step less, and a step that does not end
example : timeTest [.prepare 0, .H 0] [.op .R [[0]], .tick, .tick, .op .H [[0]], .tick] = false := by decide +kernel
example : timeTest [.prepare 0, .H 0] [.op .R [[0]], .op .H [[0]], .tick] = false := by decide +kernel
example : timeTest [.prepare 0, .H 0] [.op .R [[0]], .tick, .op .H [[0]]] = false := by decide +kernel
-- `|+⟩` is one operation: |0⟩ and H in one step are `RX`, in two steps they are not
example : timeTest [.seq (.prepare 0) (.H 0)] [.op .RX [[0]], .tick] = true := by decide +kernel
example : timeTest [.prepare 0, .H 0] [.op .RX [[0]], .tick] = false := by decide +kernel
example : timeTest [.seq (.prepare 0) (.S 0)] [.op .RX [[0]], .tick] = false := by decide +kernel
/-- Is this circuit `|0⟩`, and then H beside `nothing`? -/
private def callsTest (c : List Line) : Bool := match opsOf [(.prepare 0 : Circuit 1)] [] 0, opsOf [(.H 0 : Circuit 1)] [] 0, Noise.steps (c.map fun _ => []) c with
  | some (a, _), some (b, _), some s => let calls := [{ steps := a, noisy := some [] }, { steps := b, noisy := none }]; Experiment.fits (n := 1) false calls (c.zip s) && Experiment.sameTime (n := 1) calls (c.zip s)
  | _, _, _ => false
example : callsTest [.op .R [[0]], .tick, .op .H [[0]] true, .tick] = true := by decide +kernel
-- H has noise, |0⟩ has none, and both in one time step
example : callsTest [.op .R [[0]], .tick, .op .H [[0]], .tick] = false := by decide +kernel
example : callsTest [.op .R [[0]] true, .tick, .op .H [[0]] true, .tick] = false := by decide +kernel
example : callsTest [.op .R [[0]], .op .H [[0]] true, .tick] = false := by decide +kernel

/-! ## The text -/

def comma (l : List String) : String := ", ".intercalate l
/-- The same in lines of at most 100 letters, if there is a comma to end them. -/
def commas (first : String) (l : List String) : List String :=
  let (done, last) := l.zipIdx.foldl (fun (done, line) (x, i) =>
    if i = 0 then (done, line ++ x) else if line.length + x.length + 2 > 100 then (done ++ [line ++ ","], "  " ++ x) else (done, line ++ ", " ++ x)) ([], first)
  done ++ [last]
#guard commas "d ≔ " ["a", "b"] = ["d ≔ a, b"]
#guard commas "" ["".pushn 'a' 60, "".pushn 'b' 38, "c"] = ["".pushn 'a' 60 ++ ", " ++ "".pushn 'b' 38 ++ ",", "  c"]

/-- **A number at the end of a comparison**: a decimal below 1/1000 is `4.12·10⁻⁸`, and all others stand as they are written. -/
def Noise.Rate.short : Rate → String
  | .num n d =>
    let digits := toString n
    let power := d + 1 - digits.length
    if n = 0 || 10 ^ d ≤ n * 1000 then (Rate.num n d).text else
    (if n = 1 then "" else (digits.take 1).toString ++ (if n < 10 then "" else "." ++ (digits.drop 1).toString) ++ "·") ++ s!"10⁻{Noise.raised power}"
  | q => q.text
#guard [(4125597691, 17), (1, 4), (999, 6), (5, 7), (10, 5)].map (fun x => (Rate.num x.1 x.2).short) = ["4.125597691·10⁻⁸", "10⁻⁴", "9.99·10⁻⁴", "5·10⁻⁷", "1.0·10⁻⁴"]
#guard [(1, 3), (0, 5), (1360, 6), (25, 1)].map (fun x => (Rate.num x.1 x.2).short) = ["0.001", "0.00000", "0.001360", "2.5"]

/-- **One text for a range of numbers**, with `i` in the place of the number: `Z̄[i](q) = 1`.  If `[k]` stands there in the place of `[i]`, this is the text for `k`, for each `k`
of the range.  If there is no such text, or `i` is a name of something else, it is a `?`. -/
def Event.ranged (ports : List (Port n)) (i : String) (a more : ℕ) (text : ℕ → String) : String :=
  let far := a + more + 10 ^ 9
  let one := (text far).replace s!"[{far}]" s!"[{i}]"
  if (List.range (more + 1)).all (fun j => one.replace s!"[{i}]" s!"[{a + j}]" = text (a + j)) && ports.all (·.name ≠ i) then one else "?"
/-- `i ∈ {0..11}` -/
def Event.over (i : String) (a more : ℕ) : String := s!"{i} ∈ \{{a}..{a + more}}"

def Event.text (ports : List (Port n)) : Event → Printed
  | same A B => { text := s!"{(A.text ports).text} = {(B.text ports).text}", sign := " = ", level := 4 }
  | differ A B => { text := s!"{(A.text ports).text} ≠ {(B.text ports).text}", sign := " ≠ ", level := 4 }
  | equal e f => (Bit.eq e f).text ports
  | unequal e f => (Bit.ne e f).text ports
  | not φ => { text := "¬" ++ (φ.text ports).within 7, level := 7 }
  | and φ χ => .join " ∧ " 2 (φ.text ports) (χ.text ports)
  | or φ χ => .join " ∨ " 2 (φ.text ports) (χ.text ports)
  | any i a more φ => { text := s!"∃ {over i a more}, {ranged ports i a more fun k => ((φ k).text ports).text}", level := 1 }
  | all i a more φ => { text := s!"∀ {over i a more}, {ranged ports i a more fun k => ((φ k).text ports).text}", level := 1 }

def Input.text (ports : List (Port n)) : Input → String
  | is A B => equation (A, B)
  | all i a more f => s!"∀ {Event.over i a more}, {Event.ranged ports i a more fun k => equation (f k)}"
where equation (l : Term × Term) : String := s!"{(l.1.text ports).text} = {(l.2.text ports).text}"

/-- `s[0, i] ⊕ s[1, i] | i ∈ {0..7}`: as in `Event.ranged`, this is the text of each bit, with its number in the place of `i`. -/
def Row.text (ports : List (Port n)) : Row → String
  | one e => (e.text ports).text
  | all i a more e =>
    let put (x y s : String) := (s.replace s!"[{x}]" s!"[{y}]").replace s!", {x}]" s!", {y}]"
    let row := put s!"{a}" i ((e a).text ports).text
    if (List.range (more + 1)).all (fun j => put i s!"{a + j}" row = ((e (a + j)).text ports).text) && ports.all (·.name ≠ i) then s!"{row} | {Event.over i a more}" else "?"
  | each r a more i b many e =>
    let put (s : String) (old new : ℕ → String) := (s.replace (old 0) (new 0)).replace (old 1) (new 1)
    let at' (j k l : ℕ) := s!"[{j + l}, {k}]"
    let any (l : ℕ) := if l = 0 then s!"[{r}, {i}]" else s!"[{r} + 1, {i}]"
    let row := put ((e a b).text ports).text (at' a b) any
    let same := (List.range (more + 1)).all fun j => (List.range (many + 1)).all fun k => put row any (at' (a + j) (b + k)) = ((e (a + j) (b + k)).text ports).text
    if same && r ≠ i && ports.all (fun p => p.name ≠ r && p.name ≠ i) then s!"{row} | {Event.over r a more}, {Event.over i b many}" else "?"

namespace Experiment
variable (e : Experiment n)

def kind (p : Port n) : String := match p.code, p.signs with
  | some c, .one => s!"{p.name} : {c.name}"
  | some _, _ => "?"
  | none, _ => if p.bits ≠ [] then "?" else if p.qubits.length = 1 then s!"{p.name} : 𝒬" else s!"{p.name} : 𝒬^{p.qubits.length}"
/-- `d[0..11] = 0`: the first 12 bits of what the decoder gets are 0. -/
def firsts (first : ℕ) : String := if first = 1 then s!"{e.gets}[0] = 0" else s!"{e.gets}[0..{first - 1}] = 0"
def asks : String := match e.whose with
  | .kept _ => s!"ℙ[ {(e.event.text e.after).text} | {e.gets} = 0 ]"
  | .keptSets _ first _ => s!"ℙ[ {(e.event.text e.after).text} | {e.firsts first} ]"
  | _ => s!"ℙ[ {(e.event.text e.after).text} ]"
def endsOf (asks : String) : List (Sign × Rate) → String
  | [(.eq, q)] => s!"{asks} = {q.short}"
  | [(.le, q)] => s!"{asks} ≤ {q.short}"
  | [(.ge, q)] => s!"{asks} ≥ {q.short}"
  | [(.ge, a), (.le, b)] => s!"{a.short} ≤ {asks} ≤ {b.short}"
  | _ => "?"
/-- `{ 1/4 ≤ ℙ[ c ≠ L ] ≤ 1/3 }`.  With `ℙ[ event | d = 0 ]` there is also `ℙ[ d = 0 ]`. -/
def endsText : List String := match e.whose with
  | .kept often => ["{ " ++ endsOf s!"ℙ[ {e.gets} = 0 ]" often ++ ",", "  " ++ endsOf e.asks e.ends ++ " }"]
  | .keptSets _ first often => ["{ " ++ endsOf s!"ℙ[ {e.firsts first} ]" often ++ ",", "  " ++ endsOf e.asks e.ends ++ " }"]
  | _ => ["{ " ++ endsOf e.asks e.ends ++ " }"]
/-- `q, a[t] ← Wait(q)` -/
def _root_.LogicalQ.Call.text (c : Call n) : String :=
  s!"{comma (c.returns.map fun x => x.name ++ (x.part.map (s!"[{·}]")).getD "")} ← {c.calls}({comma c.takes})"
/-- One call after the other.  `f` writes a call. -/
def _root_.LogicalQ.Turns.text (f : Call n → String) (r : Turns n) : String :=
  let l := " ; ".intercalate (r.calls.map f)
  match r.loop with
  | none => l
  | some (x, many) => s!"for {x} ∈ \{0..{many - 1}} \{ {l} }"
/-- `q, d ← Wait(q)`, or all calls -/
def call : String := " ; ".intercalate (e.runs.map (·.text Call.text))
/-- `Flip(p)` -/
def noiseText : String := s!"{e.noise.name}{Noise.given (e.noise.parameters.flatMap (·.1))}"
/-- `Flip(p) on {q[0], q[1]}` -/
def noiseOf : Beside → String
  | .all => e.noiseText
  | .only l => s!"{e.noiseText} on \{{comma (l.map fun x => s!"{x.1}[{x.2}]")}}"
  | .nothing => "nothing"
/-- **The sets and the tables of qubits that the noise has**: `left ≔ {q[i] | i ∈ {0..35}}`, or one qubit after the other.  `qubit 40` is one that no block has. -/
def sets : List String :=
  let ports := e.outputs ++ e.inputs ++ e.memories.map fun c => port c.2.1.round.inputs 0
  let place (q : ℕ) : String × ℕ := (ports.findSome? fun p => (p.qubits.findIdx? (·.val = q)).map (p.name, ·)).getD ("qubits", q)
  let name (x : String × ℕ) : String := s!"{x.1}[{x.2}]"
  let row (x : String) (l : List String) : List String := (match l.getLast? with
    | none => [s!"{x} ≔ \{}"]
    | some last => commas s!"{x} ≔ \{" (l.dropLast ++ [last ++ "}"])).map ("  " ++ ·)
  let set (x : String) (l : List (List ℕ)) : List String :=
    let one := l.flatMap (·.map place)
    let (p, a) := one.headD ("", 0)
    if l.all (·.length = 1) && one.length > 1 && one = (List.range one.length).map fun j => (p, a + j) then [s!"  {x} ≔ \{{p}[i] | {Event.over "i" a (one.length - 1)}}"]
    else row x (l.map fun g => match g with
      | [q] => name (place q)
      | _ => s!"({comma (g.map fun q => name (place q))})")
  ((e.asksFor false).flatMap fun x => ((e.data.sets.lookup x).map (set x)).getD ["  ?"]) ++
  (e.asksFor true).flatMap fun x => ((e.data.turns.lookup x).map fun l => row x (l.map fun y => s!"{name (place y.1)} ↦ {name (place y.2)}")).getD ["  ?"]
/-- `{0..7}`, or `{1, 3}` -/
def setText : List ℕ → String
  | [] => "{}"
  | a :: l => if l = (List.range l.length).map (a + 1 + ·) then if l = [] then s!"\{{a}}" else s!"\{{a}..{a + l.length}}" else s!"\{{comma ((a :: l).map toString)}}"
/-- **What a memory does**: the code of its block, what it prepares, and what its results are. -/
def memoryText (c : Call n) (m : Memory n) (rounds : ℕ) : List String :=
  let block := port m.round.inputs 0
  match c.returns, c.takes, block.code with
  | [⟨L, none⟩, ⟨s, none⟩, ⟨e, none⟩], [x], some code =>
    let bar (j : String) := s!"{if m.X then "X̄" else "Z̄"}{j}({block.name})"
    let value := if x = "0" then "1" else s!"(−1)^{x}"
    let k := code.Z.length
    let all := s!"j ∈ {setText (List.range k)}"
    let (many, prepared, last) :=
      if m.logical = [none] && k = 1 then ("one logical qubit", s!"{bar ""} = {value}", s!"(−1)^{L} ≔ {bar ""}, measured at the end")
      else if m.logical = (List.range k).map some then
        (s!"{k} logical qubits", s!"∀ {all}, {bar "[j]"} = {if x = "0" then value else value ++ "[j]"}", s!"(−1)^{L}[j] ≔ {bar "[j]"}, measured at the end | {all}")
      else ("?", "?", "?")
    let a := m.basis.headD 0
    let row := m.basis = (List.range m.basis.length).map (a + ·)
    let check := if row then if a = 0 then "i" else s!"i + {a}" else "k"
    let those := if row then s!"i ∈ {setText (List.range m.basis.length)}" else s!"(i, k) ∈ \{{comma (m.basis.zipIdx.map fun x => s!"({x.2}, {x.1})")}}"
    -- only if the state is injected: the checks that are known are not those of the last measurements
    let more := if m.known = m.basis then "" else s!" and S[i]({block.name}) = 1 | i ∈ {setText m.known}"
    [s!"  {block.name} : {code.name}, {many}, prepared with {prepared}{more}",
      s!"  (−1)^{s}[r, i] ≔ S[i]({block.name}), measured in round r | r ∈ {setText (List.range rounds)}, i ∈ {setText (List.range m.checks)}",
      "  " ++ last,
      s!"  (−1)^{e}[i] ≔ (−1)^{s}[{rounds - 1}, {check}] · S[{check}]({block.name}), measured at the end | {those}"]
  | _, _, _ => ["  ?"]
/-- **What an operator of the event is**, if it is one of the logical qubits of its block, times checks: `YYYYYYY(q)` is `−Ȳ(q)·S[2](q)·S[5](q)`.  Here are the sign, `Ȳ(q)` and
the checks.  The block has the number `p`.  The checks are found row after row, and `compared` finds the sign. -/
def logical (p : ℕ) (code : Rows) (A : Term) : Option (Bool × Term × List Term) :=
  let bits (t : Term) := let w := t.word e.after; w.x.toNat + w.z.toNat * 2 ^ (n + e.apart.length)
  let without := (List.foldl fun v (r : ℕ × ℕ) => if v.1.testBit r.1.log2 then (v.1 ^^^ r.1, v.2 ^^^ r.2) else v : ℕ × ℕ → List (ℕ × ℕ) → ℕ × ℕ)
  let checks := (List.range code.S.length).foldl (fun l i => match without (bits (.check i p), 2 ^ i) l with
    | (0, _) => l
    | r => l ++ [r]) []
  let names := (if code.X.length = 1 then [none] else (List.range code.X.length).map some).flatMap fun i => [Term.xbar i p, .ybar i p, .zbar i p]
  names.findSome? fun L => match without (bits A ^^^ bits L, 0) checks with
    | (0, those) =>
      let used := ((List.range code.S.length).filter those.testBit).map (Term.check · p)
      match compared e.after A (used.foldl .mul L) with
      | some ⟨[], 0, minus⟩ => some (minus, L, used)
      | _ => none
    | _ => none
def equation (A : Term) (minus : Bool) (B : Term) : String := s!"{(A.text e.after).text} = {if minus then "−" else ""}{(B.text e.after).text}"
/-- The blocks that begin in the programs: their numbers and codes -/
def begun : List (ℕ × Rows) := e.outputs.zipIdx.filterMap fun (b, p) => b.code.bind fun code =>
  if e.inputs.any (fun a => a.name = b.name && a.code.map (·.name) = some code.name) then none else some (p, code)
/-- **Their lines**: the code, how many logical qubits, and what the operators of the event are that stand there letter by letter. -/
def blocks : List String := e.begun.map fun (p, code) =>
  let many := if code.X.length = 1 then "one logical qubit" else s!"{code.X.length} logical qubits"
  let equal := e.event.letters.filterMap fun A => (e.logical p code A).map fun (minus, L, used) => e.equation A minus (used.foldl .mul L)
  s!"  {comma (s!"{(port e.outputs p).name} : {code.name}" :: many :: equal)}"
/-- **The operators that these lines name**, qubit by qubit, for the closed part of a page: `S[2](q) = XXXX(q[3], q[4], q[5], q[6])`. -/
def spelled : List String := e.begun.flatMap fun (p, code) =>
  let named := e.event.letters.flatMap fun A => ((e.logical p code A).map fun (_, L, used) => L :: used).getD []
  (named.map fun A =>
    let w := A.word e.after
    let on := (port e.after p).qubits.zipIdx.filterMap fun (q, i) => match w.x.getLsbD q, w.z.getLsbD q with
      | false, false => none
      | true, false => some (Letter.X, i)
      | true, true => some (Letter.Y, i)
      | false, true => some (Letter.Z, i)
    let B := Term.on (on.map (·.1)) (on.map (Place.part p ·.2))
    match compared e.after A B with
    | some ⟨[], 0, minus⟩ => e.equation A minus B
    | _ => "?").eraseDups
/-- The decoders whose sets of edges are like this, for all `d` or only ` if d[0..11] = 0`. -/
def setsText (only : String := "") : Weighs → List String
  | ⟨_, _, .lightest scale⟩ => [s!"{e.answer.1} ← {e.decoded}({e.gets})",
      s!"  {e.answer.1} = L(C), where C is a lightest set of edges with ∂C = {e.gets}",
      s!"  an edge with the probability P under {e.noiseText} weighs round({scale}·ln((1 − P)/P))"]
  | ⟨_, _, .near δ⟩ => [s!"{e.answer.1} ← D({e.gets}), for {e.decoded} and every other decoder D with",
      s!"  {e.answer.1} = L(C){only}, where ∂C = {e.gets}, and C is at most {δ.text} heavier than a lightest such set of edges",
      s!"  an edge with the probability P under {e.noiseText} weighs ln((1 − P)/P)"]
/-- **The programs that people read.**  One call, its noise and the decoder are three parts.  Of several calls, each one stands beside its noise. -/
def programs : List String :=
  let last := (match e.reads with
    | .output _ => []
    | .rows d l => commas s!"{d} ≔ " (l.map (·.text e.outputs))) ++ match e.whose with
      | .own => [s!"{e.answer.1} ← {e.decoded}({e.gets})"]
      | .sets w => e.setsText "" w
      | .every => [if e.ends.all fun | (.ge, _) => true | _ => false then s!"{e.answer.1} ← D({e.gets}), for every decoder D" else "?"]
      | .kept _ => [s!"no decoder: only the shots with {e.gets} = 0 count"]
      | .keptSets w first _ => e.setsText s!" if {e.firsts first}" w ++ [s!"only the shots with {e.firsts first} count"]
  let below := (e.memories.flatMap fun c => memoryText c.1 c.2.1 c.2.2) ++ e.blocks
  match e.runs with
  | [{ loop := none, calls := [c] }] => [c.text] ++ below ++ [e.noiseOf c.noise] ++ e.sets ++ last
  | runs => runs.map (·.text fun c => s!"({c.text}) ∥ {e.noiseOf c.noise}") ++ below ++ e.sets ++ last
/-- `(x : 𝔹)`, or `(x : 𝔹^12)` -/
def bitsText (x : String) : String := match e.bits.count x with
  | 1 => s!"({x} : 𝔹)"
  | k => s!"({x} : 𝔹^{k})"
/-- `{ q : Rep3, Z̄(q) = 1 }`, or `{ any state }` if nothing is known -/
def inputText : String := match e.inputs.map kind ++ e.references.map kind ++ e.input.map (·.text e.before) with
  | [] => "{ any state }"
  | l => s!"\{ {comma l} }"
/-- **The assertion that people read**: the name and the parameters, the range, the input, the event with its probability, the program, the noise and the decoder. -/
def text : List String := [
  " ".intercalate (s!"theorem {e.name}" :: e.numbers.map (s!"({·} : ℝ)") ++ e.bits.eraseDups.map e.bitsText),
  comma (e.range.map fun r => match r.map (·.text) with
    | [a, x, b] => if a = b then s!"{x} = {a}" else s!"{a} ≤ {x} ≤ {b}"
    | l => " ≤ ".intercalate l),
  e.inputText] ++ e.endsText ++ e.programs
end Experiment
end LogicalQ
