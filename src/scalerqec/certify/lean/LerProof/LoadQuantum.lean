import LerProof.LoadCircuit
import LerProof.SourceRead
import LerProof.Show
/-!
# The rate of a circuit by Born's rule

    circuit_quantum name "circuit.stim"

reads a circuit twice: `name.source` has all its gates and signs, and `name.circuit` is the circuit in the theorems about rates. The kernel finds out
whether `name.circuit` is the reduction of `name.source`, and whether its detectors and observables are fixed without noise. Then the command states

    theorem name.quantum : (∃ o, name.source.Possible n o) ∧
      ∀ o, name.source.Possible n o → ∀ E, name.source.quantum n o E = name.circuit.expect fun d x => if E d x then 1 else 0

for the number `n` of its qubits, which is `name.qubits`. So the numbers in the theorems about this circuit are probabilities of quantum mechanics: see `Circuit.ler_eq`,
`Circuit.otherAnswer_eq` and `Circuit.noneOrOther_eq`. It may follow other commands with the same name and the same circuit.

`show_source name "file"` prints `name.source`, so that another program can compare it with the file.
-/
namespace LerProof
open ScalerCore.Clifford (Gate Factor Product)

/-- The faults of `DEPOLARIZE2` and of other common noise. -/
def Op.faults : Op → List Fault
  | .noise l => l
  | _ => []

namespace Load
open DecoderProof
open Lean Meta Elab Command

def qubitsOf : LerProof.Line → List Nat
  | .gate1 _ q => [q]
  | .gate2 _ a b => [a, b]
  | .spp _ P | .measure _ P _ => P.map (·.qubit)
  | .reset a | .measureReset _ a _ => [a.qubit]
  | .pad _ _ => []
  | .noise l => l.flatMap fun a => a.x ++ a.z

def boolExpr (b : Bool) : Expr := mkConst (if b then ``Bool.true else ``Bool.false)
def gateExpr (g : Gate) : Expr := mkApp (mkConst ``Born.gate) (mkStrLit g.name)
def factorExpr (a : Factor) : Expr := mkAppN (mkConst ``Factor.mk) #[lit a.qubit, boolExpr a.x, boolExpr a.z]
def productExpr (P : Product) : Expr := listOf (mkConst ``Factor) (P.map factorExpr)

def lineExpr : LerProof.Line → Expr
  | .gate1 g q => mkApp2 (mkConst ``Line.gate1) (gateExpr g) (lit q)
  | .gate2 g a b => mkApp3 (mkConst ``Line.gate2) (gateExpr g) (lit a) (lit b)
  | .spp dag P => mkApp2 (mkConst ``Line.spp) (boolExpr dag) (productExpr P)
  | .reset a => mkApp (mkConst ``Line.reset) (factorExpr a)
  | .measure neg P w => mkApp3 (mkConst ``Line.measure) (boolExpr neg) (productExpr P) (lit w)
  | .measureReset neg a w => mkApp3 (mkConst ``Line.measureReset) (boolExpr neg) (factorExpr a) (lit w)
  | .pad v w => mkApp2 (mkConst ``Line.pad) (boolExpr v) (lit w)
  | .noise l => mkApp (mkConst ``Line.noise) (mkApp (mkConst ``Op.faults) (opExpr (.noise l)))

elab "circuit_quantum " name:ident stim:str : command => atomically <| withLargeProofs do
  let base := (← getCurrNamespace) ++ name.getId
  let start ← IO.monoMsNow
  let text ← IO.FS.readFile stim.getString
  let read {α : Type} (f : String → Except String α) : CommandElabM α := match f text with
    | .ok a => pure a
    | .error e => throwErrorAt stim "{stim}: {e}"
  let S ← read Stim.readSource
  let C ← read Stim.readStim
  let n := S.lines.foldl (fun n l => (qubitsOf l).foldl max n) 0 + 1
  loadOps base C
  let (_, lines) ← pieces base "lines" (mkConst ``LerProof.Line) (S.lines.toArray.map lineExpr) longSize
  let sets (l : List (List Nat)) := listOf (mkApp (mkConst ``List [0]) nat) (l.map natList)
  let source := mkConst (base ++ `source)
  define (base ++ `qubits) nat (lit n)
  define (base ++ `source) (mkConst ``Source) (mkAppN (mkConst ``Source.mk) #[lit S.den, lines, sets S.detectors, sets S.observables])
  let ready ← IO.monoMsNow
  let circuit := mkConst (base ++ `circuit)
  try evaluate (base ++ `reduces) (mkApp3 (mkConst ``Source.reducesTo) source circuit (lit n)) catch e =>
    throwErrorAt stim "{stim}: the kernel does not find that the circuit is the reduction of its source: {e.toMessageData}"
  let compared ← IO.monoMsNow
  try evaluate (base ++ `fixed) (mkApp2 (mkConst ``Circuit.fixedOk) circuit (lit n)) catch e =>
    throwErrorAt stim "{stim}: the kernel does not find that all detectors and observables are fixed without noise: {e.toMessageData}"
  let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
  elabCommand <| ← `(/-- Each event about the detectors and observables has the probability that Born's rule gives. -/
    theorem $(id `quantum) : (∃ o, Source.Possible $(id `source) $(id `qubits) o) ∧
        ∀ o, Source.Possible $(id `source) $(id `qubits) o → ∀ E, Source.quantum $(id `source) $(id `qubits) o E =
          Circuit.expect $(id `circuit) fun d x => if E d x then 1 else 0 :=
      Source.quantum_eq $(id `reduces) $(id `fixed))
  logInfo m!"the probabilities are those of quantum mechanics, for {n} qubits, {S.lines.length} lines, {C.ops.length} operations and {""
    }{C.detectors.length} detectors; milliseconds: files {ready - start}, comparison {compared - ready}, {""
    }fixed values {(← IO.monoMsNow) - compared}"

/-! ## The source as text -/

def isTrue (e : Expr) : MetaM Bool := return (← partsOf e).1 == ``Bool.true

def signOf (e : Expr) : MetaM String := return if ← isTrue e then "!" else ""

def textOfFactor (e : Expr) : MetaM String := do
  let (_, a) ← partsOf e
  let x ← isTrue a[1]!
  let z ← isTrue a[2]!
  let pauli := if x && z then "Y" else if x then "X" else if z then "Z" else "I"
  return s!"{pauli}{← natOf a[0]!}"

def textOfProduct (e : Expr) : MetaM String := return "*".intercalate (← (← entriesOf e).mapM textOfFactor).toList

/-- `Born.gate name` is the gate of Stim with this name. -/
def textOfGate (e : Expr) : MetaM String := do
  if let .app f (.lit (.strVal name)) := e then if f.isConstOf ``Born.gate then return name
  throwError "not a gate with a name: {e}"

/-- One line of a source, as it is stored. The numbers at the end are probabilities, as multiples of `1 / den`. -/
def textOfLine (e : Expr) : MetaM String := do
  let (c, a) ← partsOf e
  match c with
  | ``Line.gate1 => return s!"{← textOfGate a[0]!} {← natOf a[1]!}"
  | ``Line.gate2 => return s!"{← textOfGate a[0]!} {← natOf a[1]!} {← natOf a[2]!}"
  | ``Line.spp => return s!"SPP {← signOf a[0]!}{← textOfProduct a[1]!}"
  | ``Line.reset => return s!"R {← textOfFactor a[0]!}"
  | ``Line.measure => return s!"M {← signOf a[0]!}{← textOfProduct a[1]!} {← natOf a[2]!}"
  | ``Line.measureReset => return s!"MR {← signOf a[0]!}{← textOfFactor a[1]!} {← natOf a[2]!}"
  | ``Line.pad => return s!"MPAD {if ← isTrue a[0]! then 1 else 0} {← natOf a[1]!}"
  | ``Line.noise => return "noise " ++ " ; ".intercalate (← (← entriesOf a[0]!).mapM fun f => do
      let (_, a) ← partsOf f
      return s!"{← natOf a[0]!} | {← numbers a[1]!} | {← numbers a[2]!} | {← numbers a[3]!}").toList
  | _ => throwError "not a line: {e}"

def textOfSource (source : Expr) : MetaM (Array String) := do
  let (_, a) ← partsOf source
  return #[s!"den {← natOf a[0]!}"] ++ (← (← entriesOf a[1]!).mapM textOfLine) ++
    (← (← entriesOf a[2]!).mapM fun l => return s!"detector {← numbers l}") ++
    (← (← entriesOf a[3]!).mapM fun l => return s!"observable {← numbers l}")

/-- Write the source of a circuit to a file, as it is stored for the kernel. -/
elab "show_source " name:ident path:str : command => atomically do
  let base := (← getCurrNamespace) ++ name.getId
  IO.FS.writeFile path.getString (linesOf (← liftTermElabM (textOfSource (mkConst (base ++ `source)))))

end LerProof.Load
