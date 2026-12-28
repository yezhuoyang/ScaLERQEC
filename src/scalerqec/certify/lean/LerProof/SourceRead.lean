import LerProof.Stim
import LerProof.SourceCheck
/-!
# Reading a Stim circuit with all gates and signs

`readSource` turns the text of a Stim circuit into a `Source`: each target, pair or product of an instruction is one line, and loops are unrolled.
Annotations and faults of probability zero are left out. An instruction that `Line` does not have is an error with its name.

This file decides which circuit a claim about Born's rule is about, so it belongs to the statement. `show_source` prints what it has read.
-/
namespace LerProof.Stim
open ScalerCore.Clifford (Factor Product)

/-- The lines so far, and what `Stim.instruction` keeps: the results, the detectors and the observables. -/
abbrev SourceReader := StateT (Array LerProof.Line) Reader

def add (l : LerProof.Line) : SourceReader Unit := modify (·.push l)

/-- The name in `ScalerCore.Clifford.table` for a gate that has several names. -/
def canonical (name : String) : String := match name with
  | "H_XZ" => "H"
  | "SQRT_Z" => "S"
  | "SQRT_Z_DAG" => "S_DAG"
  | "CNOT" | "ZCX" => "CX"
  | "ZCY" => "CY"
  | "ZCZ" => "CZ"
  | "SWAPCZ" => "CZSWAP"
  | name => name

/-- A qubit without a sign. -/
def plain (t : String) : Reader Nat := match t.toNat? with
  | some q => return q
  | none => throw s!"target {t} is not supported"

/-- `!5` is qubit 5 with the sign minus. -/
def signed (t : String) : Reader (Bool × Nat) := return (t.startsWith "!", ← qubit t)

def factor (pauli : Char) (q : Nat) : Factor := ⟨q, pauli ≠ 'Z', pauli ≠ 'X'⟩

/-- `X1*!Z2` is a product with the sign minus. -/
def signedProduct (t : String) : Reader (Bool × Product) := do
  let factors ← product t
  let signs := (t.splitOn "*").countP (·.startsWith "!")
  return (signs % 2 = 1, factors.map fun (c, q) => factor c q)

/-- The probability that a result is recorded wrongly. -/
def wrong (l : Line) : Reader Nat := match l.args with
  | [] => return 0
  | [p] => units p 1
  | _ => throw "too many arguments of a measurement"

/-- An instruction whose line makes the next result. -/
def addResult (l : LerProof.Line) : SourceReader Unit := do
  add l
  modifyThe State fun s => { s with results := s.results + 1 }

/-- The gates and the things that `Stim.instruction` reads for both circuits: noise, detectors and observables. -/
def lineOf (l : Line) : SourceReader Unit := do
  let name := canonical l.name
  let noArguments : Reader Unit := unless l.args.isEmpty do throw "no arguments are expected"
  let measured (paulis : List Char) : SourceReader Unit := do
    let w ← wrong l
    let targets ← (l.targets.mapM signed : Reader _)
    if paulis.length = 1 then
      for (neg, q) in targets do addResult (.measure neg (paulis.map (factor · q)) w)
    else for ((n₁, a), (n₂, b)) in ← twos targets do
      addResult (.measure (n₁ ^^ n₂) (List.zipWith factor paulis [a, b]) w)
  let measuredReset (pauli : Char) : SourceReader Unit := do
    let w ← wrong l
    for (neg, q) in ← (l.targets.mapM signed : Reader _) do addResult (.measureReset neg (factor pauli q) w)
  let resets (pauli : Char) : SourceReader Unit := do
    noArguments
    for q in ← (l.targets.mapM plain : Reader _) do add (.reset (factor pauli q))
  if let some g := ScalerCore.Clifford.table.find? fun g => g.name == name then
    noArguments
    let qs ← (l.targets.mapM plain : Reader _)
    if g.qubits = 1 then for q in qs do add (.gate1 g q)
    else for (a, b) in ← pairs qs do add (.gate2 g a b)
  else match name with
  | "TICK" | "QUBIT_COORDS" | "SHIFT_COORDS" | "I_ERROR" | "II_ERROR" => return
  | "SPP" | "SPP_DAG" =>
    noArguments
    for t in l.targets do
      let (neg, P) ← signedProduct t
      add (.spp (name == "SPP_DAG" ^^ neg) P)
  | "M" | "MZ" => measured ['Z']
  | "MX" => measured ['X']
  | "MY" => measured ['Y']
  | "MXX" => measured ['X', 'X']
  | "MYY" => measured ['Y', 'Y']
  | "MZZ" => measured ['Z', 'Z']
  | "MPP" =>
    let w ← wrong l
    for t in l.targets do
      let (neg, P) ← signedProduct t
      addResult (.measure neg P w)
  | "MR" | "MRZ" => measuredReset 'Z'
  | "MRX" => measuredReset 'X'
  | "MRY" => measuredReset 'Y'
  | "R" | "RZ" => resets 'Z'
  | "RX" => resets 'X'
  | "RY" => resets 'Y'
  | "MPAD" =>
    let w ← wrong l
    for t in l.targets do
      unless t = "0" || t = "1" do throw s!"target {t} is not supported"
      addResult (.pad (t = "1") w)
  | "X_ERROR" | "Y_ERROR" | "Z_ERROR" | "DEPOLARIZE1" | "DEPOLARIZE2" | "PAULI_CHANNEL_1" | "PAULI_CHANNEL_2" | "E" | "CORRELATED_ERROR" =>
    -- both circuits have the same faults
    modifyThe State fun s => { s with ops := #[] }
    instruction l
    for op in (← getThe State).ops do if let .noise faults := op then add (.noise faults)
  | "DETECTOR" | "OBSERVABLE_INCLUDE" => instruction l
  | _ => throw "this instruction is not supported"
where
  twos {α : Type} : List α → Reader (List (α × α))
    | [] => return []
    | a :: b :: l => return (a, b) :: (← twos l)
    | _ => throw "odd number of targets"

/-- Read a circuit with all its gates and signs. -/
def readSource (text : String) : Except String Source := do
  let mut read := #[]
  for s in text.splitOn "\n" do if let some l ← Line.read s then read := read.push l
  let (lines, _) ← unroll read 0 false
  let noisy (l : Line) : Bool := !["DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"].contains l.name
  let mut k := 0
  for l in lines do if noisy l then for a in l.args do k := max k (← decimal a).k
  let one (l : Line) : SourceReader Unit := fun s t => (lineOf l s t).mapError fun e => s!"{l.name}: {e}"
  let (((), out), s) ← ((lines.forM one).run #[]).run { den := 15 * 10 ^ k }
  return ⟨s.den, out.toList, s.detectors.toList, s.observables.toList⟩

end LerProof.Stim
