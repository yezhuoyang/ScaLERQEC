import LogicalQ.Block
import LogicalQ.SameCircuit
import LogicalQ.FinalState
import LogicalQ.NoiseText
/-!
# The text of an assertion about the final state

`{ q : Rep3, Z̄(q) = (−1)^x } Wait(q) ∥ Flip(p) ∥ c ← Majority(d) { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 3·p² − 2·p³ }`

`Experiment` is this text as a tree.  `Experiment.Holds` is what it means, and `Experiment.text` prints it.  Lean compares the printed text with the one
that people get.  So nobody has to trust the program that wrote the tree, but this page.  It has to be read.

A block can have many logical qubits: `{ q : Bicycle, ∀ i ∈ {0..11}, Z̄[i](q) = 1 }` and `ℙ[ ∃ i ∈ {0..11}, Z̄[i](q) ≠ (−1)^c[i] ]`.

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

/-- `q, d ← Wait(q)`: the names of what comes out, the name of the program, and what goes in. -/
structure Call (n : ℕ) where
  returns : List Called
  calls : String
  takes : List String
  program : Program n
  noise : Beside := .all

/-- One call after the other: once, or for each `t ∈ {0..many − 1}`. -/
structure Turns (n : ℕ) where
  loop : Option (String × ℕ) := none
  calls : List (Call n)

/-- An assertion about programs with noise and with a decoder. -/
structure Experiment (n : ℕ) where
  name : String
  /-- the parameters `p : ℝ`, and `x : 𝔹`, or `x : 𝔹^12`: then the name `x` is there twelve times, once for each bit -/
  numbers : List String := []
  bits : List String := []
  /-- `0 ≤ p ≤ 1/2` -/
  range : List (List Rate) := []
  /-- qubits of a reference: neither the program nor the noise knows them -/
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
  decoded : String
  decoder : DecoderProof.IR.Tabled
  /-- the number of the name that the decoder gets, in `outputs` -/
  reads : ℕ
  /-- the name of the answer, and how many bits it has -/
  answer : String × ℕ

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

/-- What the calls do up to here. -/
structure Course (n : ℕ) where
  known : List (Known n)
  /-- how many measurements there are -/
  size : ℕ := 0
  /-- For each call: its operations, and the qubits with noise.  `none`: there is no noise. -/
  done : List (List Op × Option (List ℕ)) := []

namespace Course
variable (w : Course n)
/-- The qubits with this name. -/
def qubits (x : String) : Option (List (Fin n)) := (w.known.find? fun k => k.name = x && k.part.isNone && !k.port.qubits.isEmpty).map (·.port.qubits)
/-- The bits with this name.  Those of `a` are the bits of `a[0]`, `a[1]`, …, if these are there. -/
def bits (x : String) : Option (List Cond) :=
  let l := w.known.filter fun k => k.name = x && k.port.qubits.isEmpty
  if l.map (·.part) = [none] ∨ l.map (·.part) = (List.range l.length).map some then some (l.flatMap (·.port.bits)) else none
/-- The number of a result, if the bit is nothing else. -/
def one : Cond → Option ℕ
  | .sum m => if m = 2 ^ m.log2 then some m.log2 else none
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

/-- **One call.**  The qubits that go in are those with the same name, and so are the bits.  Each bit that goes in is a result of a measurement, and in the program these are the results
0, 1, 2, … -/
def Call.go (c : Call n) (t : Option (String × ℕ)) (w : Course n) : Option (Course n) := do
  let inputs := c.takes.zip c.program.inputs
  let own := inputs.filter fun x => !x.2.qubits.isEmpty
  let given ← (inputs.filter fun x => x.2.qubits.isEmpty).mapM fun x => w.bits x.1
  let known ← given.flatten.mapM Course.one
  let first := c.program.inputs.flatMap fun p => if p.qubits.isEmpty then p.bits.map Cond.xors else []
  if !(c.takes.length = c.program.inputs.length && c.returns.length = c.program.outputs.length && (own.all fun x => w.qubits x.1 = some x.2.qubits) &&
      first = ((List.range c.program.known).map fun i => some (2 ^ i, false)) && known.length = c.program.known) then none
  let (l, s, k) ← c.program.circuit.ops (known.map .number).reverse w.size
  let places ← c.noise.qubits (own.map fun x => (x.1, x.2.qubits))
  let left := w.known.filter fun k => !(own.any fun x => x.1 = k.name) || c.returns.any fun y => y.name = k.name
  let w := { known := left, size := k, done := w.done ++ [(l, places)] }
  (c.returns.zip c.program.outputs).foldlM (init := w) fun w x => do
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
  | c :: _ => called c.takes c.program.inputs
  | [] => []
/-- **What all calls do.** -/
def course : Option (Course n) := e.runs.foldlM (fun w r => r.go w) { known := (e.inputs.filter fun p => !p.qubits.isEmpty).map fun p => { name := p.name, port := p } }
/-- How many measurements there are. -/
def size : ℕ := (e.course.map (·.size)).getD 0
def references : List (Port (n + e.apart.length)) := (List.finRange e.apart.length).map fun i => { name := e.apart.get i, qubits := [Fin.natAdd n i] }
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
/-- No name is for two things at the same time. -/
def named : Bool := decide (e.before.map (·.name)).Nodup && decide (e.after.map (·.name)).Nodup
end Experiment

/-! ## What a comparison is -/

section There
variable (ports : List (Port n))
/-- The block has this operator: `Z̄[i](q)`, or `Z̄(q)` if there is only one. -/
def Port.has (p : Port n) (row : (c : Rows) → List (Word c.k)) (i : Option ℕ) : Bool := match p.code, i with
  | some c, some i => i < (row c).length
  | some c, none => (row c).length = 1
  | none, _ => false
/-- There is such a qubit or bit. -/
def Place.there : Place → Bool
  | all p => p < ports.length
  | part p i => i < (port ports p).qubits.length || i < (port ports p).bits.length
def Bit.there : Bit → Bool
  | const _ => true
  | is p => p.there ports
  | not e => e.there
  | and e f | or e f | xor e f | eq e f | ne e f => e.there && f.there
/-- **There are such operators.**  A logical qubit that a block does not have would have the operator 1. -/
def Term.there : Term → Bool
  | one => true
  | on letters places => places.all (·.there ports) && (places.flatMap (·.qubits ports)).length = letters.length
  | xbar i p => (port ports p).has Rows.X i
  | zbar i p => (port ports p).has Rows.Z i
  | ybar i p => (port ports p).has Rows.X i && (port ports p).has Rows.Z i
  | check i p => (port ports p).has Rows.S (some i)
  | neg t => t.there
  | mul s t => s.there && t.there
  | sign e => e.there ports
end There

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

/-- What is known at the beginning: each check of the blocks as its type says, and then the lines of the assertion. -/
def lines : List (Option Compared) := (checks e.before).map (compared e.before · .one) ++ (e.input.flatMap Input.lines).map fun l => compared e.before l.1 l.2
def start (x : List Bool) : Option Start := (e.lines.mapM id).map fun l => l.map fun c => (c.operator, (ones c.sum e.bits.length).foldr (fun i b => x.getD i false ^^ b) c.sign)

/-- The first results are the values that are known at the beginning.  The bit `x` is the one with the operator that has the value `(−1)^x`. -/
def place (i : ℕ) : Option ℕ := e.lines.findIdx? fun c => match c with
  | some c => c.sum = 2 ^ i && !c.sign
  | none => false

/-- A comparison in the event.  Its operator has the number `k`. -/
def part (size k : ℕ) (c : Compared) : Option (Unequal × List Product) := do
  let xs ← (ones (c.sum >>> size) e.bits.length).mapM e.place
  if c.sign then none
  let operators := if c.operator = [] then [] else [c.operator]
  return ({ operators := operators.map fun _ => k, results := (ones c.sum size).map (e.lines.length + ·) ++ xs,
            answer := ones (c.sum >>> (size + e.bits.length)) e.answer.2 }, operators)
def partsFrom (size : ℕ) : ℕ → List (Option Compared) → Option (List Unequal × List Product)
  | _, [] => some ([], [])
  | k, c :: l => do
    let (u, P) ← e.part size k (← c)
    let (us, Ps) ← partsFrom size (k + P.length) l
    return (u :: us, P ++ Ps)

/-- **What is asked about the final state**, and the operators in it.  The decoder gets the bits of the output `reads`. -/
def asked : Option (Asked × List Product) := do
  let w ← e.course
  let bits ← (port e.outputs e.reads).bits.mapM fun b => do
    let (m, a) ← b.xors
    if a then none else some ((ones m w.size).map (e.lines.length + ·))
  let (parts, Ps) ← e.partsFrom w.size 0 (e.event.parts e.after)
  return ({ bits, parts, event := e.event.tree 0 }, Ps)

/-! ## What the assertion means -/

def isMark : Line → Bool
  | .mark .. => true
  | _ => false
/-- An operation without noise. -/
def isIdeal : Line → Bool
  | .op _ _ ideal => ideal
  | _ => false
/-- The first lines, with so many operations. -/
def cut : ℕ → List (Line × Step) → List (Line × Step) × List (Line × Step)
  | _, [] => ([], [])
  | 0, l => ([], l)
  | k + 1, x :: l => let (a, b) := cut (k + 1 - (Noise.allOps [x.2]).length) l; (x :: a, b)
/-- **These lines are these calls**, one after the other.  Each call has its own lines, with its operations.  A call with noise begins with `at round`, on the qubits
with noise, and none of its operations is ideal.  In a call beside `nothing`, there are only ideal operations. -/
def fits : List (List Op × Option (List ℕ)) → List (Line × Step) → Bool
  | [], c => c.isEmpty
  | (l, places) :: more, c =>
    let (own, rest) := if more.isEmpty then (c, []) else cut l.length c
    sameOps n l (Noise.allOps (own.map (·.2))) && fits more rest &&
    match places, (own.map (·.1) : List Line) with
    | some qubits, .mark "round" groups :: rest => groups = qubits.map ([·]) && !rest.any fun l => isMark l || isIdeal l
    | some _, _ => false
    | none, own => own.all isIdeal
/-- The noise is only at marks, and not at operations.  `on {q[0]}` does not say which operations have noise. -/
def marked : Bool := e.noise.rules.all fun r => match r.spot with
  | .mark _ => true
  | _ => r.happens.isEmpty
/-- Does a call have noise on some of its qubits? -/
def partly : Bool := e.runs.any fun r => r.calls.any fun c => match c.noise with
  | .only _ => true
  | _ => false
/-- **The circuit with noise is that of the calls.**  Every name has one meaning.  `given` are the operators that the lines `MPP` measure. -/
def same (given : List (List Op)) : Bool :=
  let c := Noise.clean (Noise.unroll e.circuit)
  e.named && (!e.partly || e.marked) && e.resting = List.range n && match e.course, Noise.steps given c with
  | some w, some s => fits (n := n) w.done (c.zip s)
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

def comma (l : List String) : String := ", ".intercalate l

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

namespace Experiment
variable (e : Experiment n)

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
/-- **The programs that people read.**  One call, its noise and the decoder are three parts.  Of several calls, each one stands beside its noise. -/
def programs : List String :=
  let last := s!"{e.answer.1} ← {e.decoded}({(port e.outputs e.reads).name})"
  match e.runs with
  | [{ loop := none, calls := [c] }] => [c.text, e.noiseOf c.noise, last]
  | runs => runs.map (·.text fun c => s!"({c.text}) ∥ {e.noiseOf c.noise}") ++ [last]
/-- `(x : 𝔹)`, or `(x : 𝔹^12)` -/
def bitsText (x : String) : String := match e.bits.count x with
  | 1 => s!"({x} : 𝔹)"
  | k => s!"({x} : 𝔹^{k})"
/-- **The assertion that people read**: the name and the parameters, the range, the input, the event with its probability, the program, the noise and the decoder. -/
def text : List String := [
  " ".intercalate (s!"theorem {e.name}" :: e.numbers.map (s!"({·} : ℝ)") ++ e.bits.eraseDups.map e.bitsText),
  comma (e.range.map fun r => " ≤ ".intercalate (r.map (·.text))),
  "{ " ++ comma (e.inputs.map kind ++ e.apart.map (s!"{·} : 𝒬") ++ e.input.map (·.text e.before)) ++ " }",
  "{ " ++ e.endsText ++ " }"] ++ e.programs
end Experiment
end LogicalQ
