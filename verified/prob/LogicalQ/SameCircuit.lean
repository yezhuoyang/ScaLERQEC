import LogicalQ.Block
import LogicalQ.Text
import LogicalQ.ErrorRate
/-!
# The circuit of an experiment is the program that is proved

A proof of `Program.Meets` is about a circuit of LogicalQ, and `Model.ErrorRate` is about the operations of a circuit with noise.  `sameCircuit` compares
them.  This page has to be read.

* The program becomes a list of operations: `Circuit.ops`.  The bits that go in are known, so every decision about them is made.
* Both lists have the same operations on every qubit, in the same order, and the same measurements in the same order (`sameOps`).  So one list becomes the
  other if operations without a common qubit change their places.
* A line of the specification `1 ↦ (−1)^m` is a detector, and a line `(−1)^x ↦ (−1)^m` is an observable: both circuits take the same results for them.
-/
namespace LogicalQ
open ScalerCore.Clifford (Op Factor)
variable {n : ℕ}

/-- What is known about a result: its value, the number of its measurement, or nothing. -/
inductive Result
  | value (b : Bool)
  | number (i : ℕ)
  | hidden
deriving DecidableEq

/-- The values of a sum of results, if all of them are known.  The last result is the first one of the list. -/
def valueOf (m : ℕ) : List Result → Option Bool
  | [] => some false
  | r :: s => if m.testBit s.length then match r with
      | .value b => (valueOf m s).map (b ^^ ·)
      | _ => none
    else valueOf m s

def Cond.known (s : List Result) : Cond → Option Bool
  | .sum m => valueOf m s
  | .back k => match s[k]? with
    | some (.value b) => some b
    | _ => none
  | .not e => (e.known s).map (!·)
  | .and e f => (e.known s).bind fun a => (f.known s).map (a && ·)
  | .or e f => (e.known s).bind fun a => (f.known s).map (a || ·)
  | .xor e f => (e.known s).bind fun a => (f.known s).map (a ^^ ·)

/-- An operator as a product. -/
def Word.factors (p : Word n) : List Factor :=
  (List.finRange n).filterMap fun q => if p.x.getLsb q || p.z.getLsb q then some ⟨q, p.x.getLsb q, p.z.getLsb q⟩ else none

/-- Is the operator `-1` times the product of its letters?  `none` if it is `i` or `-i` times this product. -/
def Word.minus (p : Word n) : Option Bool :=
  let ys := (p.factors.filter fun f => f.x && f.z).length
  if p.a = ys then some false else if p.a = ys + 2 then some true else none

/-- The names of the gates of `ones` and `twos`, for the other circuit. -/
def oneGates : List (Noise.Gate × ((q : ℕ) → q < n → Circuit n)) :=
  [(.S, @Circuit.S n), (.S_DAG, @Circuit.S_DAG n), (.SQRT_X, @Circuit.SQRT_X n), (.SQRT_X_DAG, @Circuit.SQRT_X_DAG n), (.SQRT_Y, @Circuit.SQRT_Y n),
    (.SQRT_Y_DAG, @Circuit.SQRT_Y_DAG n), (.H, @Circuit.H n), (.C_XYZ, @Circuit.C_XYZ n), (.C_ZYX, @Circuit.C_ZYX n)]
def twoGates : List (Noise.Gate × ((a b : ℕ) → a < n → b < n → Circuit n)) :=
  [(.CX, @Circuit.CX n), (.CY, @Circuit.CY n), (.CZ, @Circuit.CZ n), (.SWAP, @Circuit.SWAP n)]

/-- The gates that a circuit is.  A Pauli operator is twice the same rotation. -/
def Circuit.gates (c : Circuit n) : Option (List Op) := c.turns.bind fun ps =>
  let pauli := match ps with
    | [p, q] => if p = q && p.minus.isSome then some p.factors else none
    | _ => none
  match pauli with
  | some l => l.mapM fun f => (Noise.Gate.entry (if f.x then if f.z then .Y else .X else .Z)).map (.gate1 · f.qubit)
  | none =>
    let qubits := ((ps.flatMap Word.factors).map (·.qubit)).eraseDups
    let is := fun g : Circuit n => decide (g.turns = some ps)
    let one := qubits.flatMap fun a => if h : a < n then (oneGates.filter fun g => is (g.2 a h)).filterMap fun g => g.1.entry.map (.gate1 · a) else []
    let two := qubits.flatMap fun a => qubits.flatMap fun b => if h : a < n ∧ b < n ∧ a ≠ b then
      (twoGates.filter fun g => is (g.2 a b h.1 h.2.1)).filterMap fun g => g.1.entry.map (.gate2 · a b) else []
    (one ++ two).head?.map ([·])

/-- The operations of a circuit and its results, after the results `s` and `k` measurements.  `none`: something has no operation there, or a decision is
about a result that is not known. -/
def Circuit.ops : Circuit n → List Result → ℕ → Option (List Op × List Result × ℕ)
  | .skip, s, k => some ([], s, k)
  | .abort, _, _ => none
  | .rot p, s, k => (Circuit.rot p).gates.map (·, s, k)
  | .meas p, s, k => if p.factors = [] then none else p.minus.map fun b => ([.measure b p.factors], .number k :: s, k + 1)
  | .seq c d, s, k => match prepared (.seq c d), (Circuit.seq c d).gates with
    | some q, _ => some ([.reset ⟨q, false, true⟩], .hidden :: s, k)
    | _, some l => some (l, s, k)
    | _, _ => (c.ops s k).bind fun x => (d.ops x.2.1 x.2.2).map fun y => (x.1 ++ y.1, y.2)
  | .ite e c d, s, k => (e.known s).bind fun b =>
    let zeros := List.replicate (max c.size d.size - (if b then c.size else d.size)) (.value false)
    (if b then c.ops s k else d.ops s k).map fun x => (x.1, zeros ++ x.2.1, x.2.2)

/-- The qubits of an operation. -/
def qubitsOf : Op → List ℕ
  | .gate1 _ q => [q]
  | .gate2 _ a b => [a, b]
  | .spp _ P | .measure _ P | .feedback _ P | .error P | .observable _ _ P => P.map (·.qubit)
  | .reset a => [a.qubit]
  | _ => []

/-- A gate on one qubit, as an operation. -/
def Noise.Gate.on (g : Noise.Gate) (q : ℕ) : List Op := (g.entry.map (.gate1 · q)).toList

/-- Is this the same operation? -/
def sameOp : Op → Op → Bool
  | .gate1 g q, .gate1 h r => g = h && q = r
  | .gate2 g a b, .gate2 h c d => g = h && a = c && b = d
  | .measure b P, .measure c Q => b = c && P = Q
  | .reset a, .reset b => a = b
  | .spp b P, .spp c Q => b = c && P = Q
  | _, _ => false

def sameList (l l' : List Op) : Bool := l.length = l'.length && (l.zip l').all fun x => sameOp x.1 x.2
def isMeasure : Op → Bool
  | .measure .. => true
  | _ => false

/-- **The same operations on every qubit in the same order, and the same measurements in the same order.** -/
def sameOps (n : ℕ) (l l' : List Op) : Bool :=
  l.length = l'.length && sameList (l.filter isMeasure) (l'.filter isMeasure) && ((l ++ l').all fun o => (qubitsOf o).all (· < n)) &&
  (List.range n).all fun q => sameList (l.filter fun o => (qubitsOf o).contains q) (l'.filter fun o => (qubitsOf o).contains q)

/-- The numbers of the measurements in a sum of results, and the sum of its known values.  `none`: a result is in it that nobody sees. -/
def numbersOf (m : ℕ) : List Result → Option (List ℕ × Bool)
  | [] => some ([], false)
  | r :: s => (numbersOf m s).bind fun x => if m.testBit s.length then match r with
      | .value b => some (x.1, b ^^ x.2)
      | .number i => some (x.1 ++ [i], x.2)
      | .hidden => none
    else some x

/-- Is something on the left side of a line? -/
def Term.goesIn : Term → Bool
  | .one => false
  | _ => true

/-- The lines of a specification without operators: does a bit go in, and which results make the sign at the end? -/
def Program.sums (p : Program n) (s : List Result) (spec : List (Term × Term)) : Option (List (Bool × List ℕ × Bool)) := spec.mapM fun line =>
  if p.before line = .one then match p.after line with
    | .is q m => if q = .one then (numbersOf m s).map fun x => (line.1.goesIn, x) else none
    | _ => none
  else none

/-- Measurements, one after the other, in which each of them stands an odd number of times -/
def gathered (l : List ℕ) (k : ℕ) : List ℕ := (List.range k).filter fun i => (l.count i) % 2 = 1

/-- The results that the detectors and the observables of a circuit take, by the numbers of the measurements.  `none`: there is something else in it. -/
def taken : List Op → ℕ → Option (List (List ℕ) × List (ℕ × List ℕ))
  | [], _ => some ([], [])
  | .detector ks :: c, k => if ks.all fun i => decide (0 < i ∧ i ≤ k) then (taken c k).map fun x => (gathered (ks.map (k - ·)) k :: x.1, x.2) else none
  | .observable j ks [] :: c, k => if ks.all fun i => decide (0 < i ∧ i ≤ k) then (taken c k).map fun x => (x.1, (j, ks.map (k - ·)) :: x.2) else none
  | .measure .. :: c, k => taken c (k + 1)
  | .pad _ :: _, _ | .feedback .. :: _, _ | .observable .. :: _, _ | .error _ :: _, _ | .flip :: _, _ => none
  | _ :: c, k => taken c k

def isOutput : Op → Bool
  | .detector _ | .observable .. => true
  | _ => false

/-- **The circuit `c` is this program**, if the bits `x` go in.  Its detectors are the lines `1 ↦ (−1)^m` of the specification, and its observables are the
lines `(−1)^x ↦ (−1)^m`, in their order.  Without noise, all of them are 0, except for the bits that go in. -/
def sameCircuit (p : Program n) (spec : List (Term × Term)) (x : List Bool) (c : List Noise.Step) : Bool :=
  let all := Noise.allOps c
  match p.circuit.ops (x.reverse.map .value) 0 with
  | none => false
  | some (l, s, k) => decide (x.length = p.known) && sameOps n l (all.filter fun o => !isOutput o) && match p.sums s spec, taken all 0 with
    | some lines, some (dets, obs) =>
      decide (dets = (lines.filter (!·.1)).map (·.2.1)) && ((lines.filter (·.1)).zipIdx.all fun y =>
        gathered ((obs.filter (·.1 = y.2)).flatMap (·.2)) k = y.1.2.1) && obs.all (·.1 < (lines.filter (·.1)).length)
    | _, _ => false

end LogicalQ
