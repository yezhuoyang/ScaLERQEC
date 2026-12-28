import LerProof.Circuit
/-!
# Reading Stim circuits

`readStim` turns the text of a Stim circuit into the operations of `LerProof.Circuit`.  Composite gates are expanded; Pauli
gates and signs are left out, because they do not change how faults spread.  All probabilities get the common denominator
`15 * 10^k`, so the shares of the depolarizing channels are whole numbers.  Faults of probability zero are left out.

What does not fit is an error: an instruction that is not known, probabilities that add up to more than one, and a detector
or an observable that is random even without noise.

This file decides which circuit a claim is about, so it belongs to the statement.
-/
namespace LerProof.Stim
open DecoderProof

/-- A probability `m / 10^k`. -/
structure Decimal where
  m : Nat
  k : Nat

/-- Read a decimal number such as `0.001` or `5e-05`. -/
def decimal (s : String) : Except String Decimal := do
  let s := s.trimAscii.toString
  let (body, e) ← match (s.replace "E" "e").splitOn "e" with
    | [b] => pure (b, (0 : Int))
    | [b, x] => match (if x.startsWith "+" then (x.drop 1).toString else x).toInt? with
      | some x => pure (b, x)
      | none => throw s!"bad exponent in {s}"
    | _ => throw s!"bad number {s}"
  let (whole, frac) ← match body.splitOn "." with
    | [a] => pure (a, "")
    | [a, b] => pure (a, b)
    | _ => throw s!"bad number {s}"
  let some m := (whole ++ frac).toNat? | throw s!"bad number {s}"
  let k : Int := frac.length - e
  if k < 0 then return ⟨m * 10 ^ (-k).toNat, 0⟩ else return ⟨m, k.toNat⟩

structure Line where
  name : String
  args : List String
  targets : List String
deriving Inhabited

/-- Split an instruction into its name, its arguments and its targets.  Comments and tags are dropped. -/
def Line.read (s : String) : Except String (Option Line) := do
  let s := s.trimAscii.toString
  let head := (s.takeWhile fun c => c ≠ '(' && c ≠ '[' && c ≠ '#' && c ≠ ' ' && c ≠ '\t').toString
  let mut rest := (s.drop head.length).toString
  if rest.startsWith "[" then
    let parts := rest.splitOn "]"
    if parts.length < 2 then throw s!"a tag without an end: {s}"
    rest := "]".intercalate (parts.drop 1)
  rest := (rest.splitOn "#").headD ""
  let mut args := []
  if rest.startsWith "(" then
    let parts := rest.splitOn ")"
    if parts.length ≠ 2 then throw s!"bad arguments: {s}"
    args := (((parts.headD "").drop 1).toString.splitOn ",").map fun a => a.trimAscii.toString
    rest := (parts.drop 1).headD ""
  let targets := ((rest.replace "\t" " ").splitOn " ").filter (· ≠ "")
  if head.isEmpty then
    unless args.isEmpty && targets.isEmpty do throw s!"bad line: {s}"
    return none
  return some ⟨head.map Char.toUpper, args.filter (· ≠ ""), targets⟩

/-- Unroll the loops, beginning at line `i`.  A closing brace is expected if this is the `body` of one. -/
partial def unroll (lines : Array Line) (i : Nat) (body : Bool) : Except String (Array Line × Nat) := do
  let mut out := #[]
  let mut i := i
  while i < lines.size do
    let l := lines[i]!
    if l.name = "}" then
      unless body && l.args.isEmpty && l.targets.isEmpty do throw "a closing brace in the wrong place"
      return (out, i + 1)
    if l.name = "REPEAT" then
      let some n := (match l.targets with | [n, "{"] => n.toNat? | _ => none) | throw "bad REPEAT"
      if n = 0 then throw "a loop that is repeated zero times"
      let (inner, next) ← unroll lines (i + 1) true
      for _ in [0:n] do out := out ++ inner
      i := next
    else
      if l.targets.any fun t => t.contains '{' || t.contains '}' then throw "a brace in the wrong place"
      out := out.push l
      i := i + 1
  if body then throw "a loop without an end"
  return (out, i)

structure State where
  den : Nat
  /-- Number of results so far. -/
  results : Nat := 0
  ops : Array Op := #[]
  detectors : Array (List Nat) := #[]
  observables : Array (List Nat) := #[]

abbrev Reader := StateT State (Except String)

/-- Add an operation. -/
def emit (op : Op) : Reader Unit := do
  let mut op := op
  if let .noise faults := op then
    let faults := faults.filter (·.p ≠ 0)
    if faults.isEmpty then return
    if (← get).den < faults.foldl (fun t a => t + a.p) 0 then throw "probabilities that add up to more than one"
    op := .noise faults
  modify fun s => { s with ops := s.ops.push op }

/-- `p / c` as a number of units of the common denominator. -/
def units (p : String) (c : Nat) : Reader Nat := do
  let d ← liftM (decimal p)
  let x := d.m * (← get).den
  let y := 10 ^ d.k * c
  if x % y = 0 then return x / y else throw s!"the denominator does not fit {p}"

def qubit (t : String) : Reader Nat :=
  let t := if t.startsWith "!" then (t.drop 1).toString else t
  match t.toNat? with
  | some q => return q
  | none => throw s!"target {t} is not supported"

def qubits (l : Line) : Reader (List Nat) := l.targets.mapM qubit

partial def pairs : List Nat → Reader (List (Nat × Nat))
  | [] => return []
  | a :: b :: l => return (a, b) :: (← pairs l)
  | _ => throw "odd number of targets"

/-- The results that a detector or an observable refers to. -/
def records (l : Line) : Reader (List Nat) := l.targets.mapM fun t => do
  let n := (← get).results
  match ((t.replace "rec[-" "").replace "]" "").toNat? with
  | some k => if t.startsWith "rec[-" && 0 < k && k ≤ n then return n - k else throw s!"bad target {t}"
  | none => throw s!"target {t} is not supported"

/-- The next measurement result comes from `q`, or it is a constant.  With the probability in `args` it is inverted. -/
def measure (args : List String) (q : Option Nat) : Reader Unit := do
  let i := (← get).results
  if let some q := q then emit (.M q i)
  modify fun s => { s with results := i + 1 }
  match args with
  | [] => return
  | [p] => emit (.flipM (← units p 1) i)
  | _ => throw "too many arguments of a measurement"

/-- Exchange a Pauli operator with `Z`. -/
def turn (pauli : Char) (q : Nat) : List Op := match pauli with
  | 'X' => [.H q]
  | 'Y' => [.H q, .S q, .H q]
  | _ => []

/-- Bring the product of Pauli operators on different qubits to the operator `Z` of the last one, act there, and go back. -/
def onProduct (factors : List (Char × Nat)) (act : Nat → Reader Unit) : Reader Unit := do
  let qs := factors.map (·.2)
  unless qs.eraseDups.length = qs.length do throw "a product with two factors on the same qubit"
  let some last := qs.getLast? | throw "an empty product"
  let turns := factors.flatMap fun (c, q) => turn c q
  let parity := qs.dropLast.map fun q => Op.CX q last
  for op in turns ++ parity do emit op
  act last
  for op in parity ++ turns do emit op

def measureProduct (args : List String) (factors : List (Char × Nat)) : Reader Unit :=
  onProduct factors fun q => measure args q

/-- Measure `q` in the basis of a Pauli operator, and prepare its eigenstate. -/
def measureReset (args : List String) (pauli : Char) (q : Nat) : Reader Unit := do
  for op in turn pauli q do emit op
  measure args q
  for op in .R q :: turn pauli q do emit op

/-- A target such as `X1*!Z2*Y5`. -/
def product (t : String) : Reader (List (Char × Nat)) :=
  (t.splitOn "*").mapM fun f => do
    let f := if f.startsWith "!" then (f.drop 1).toString else f
    let c := (f.front).toUpper
    let some q := (f.drop 1).toNat? | throw s!"target {t} is not supported"
    unless c = 'X' || c = 'Y' || c = 'Z' do throw s!"target {t} is not supported"
    return (c, q)

def oneArg (l : Line) : Reader String := match l.args with
  | [p] => return p
  | _ => throw s!"{l.name} needs one argument"

/-- Gates and resets of one qubit. -/
def single (name : String) (q : Nat) : Option (List Op) := match name with
  | "H" | "H_XZ" | "H_NXZ" | "SQRT_Y" | "SQRT_Y_DAG" => some [.H q]
  | "S" | "SQRT_Z" | "S_DAG" | "SQRT_Z_DAG" | "H_XY" | "H_NXY" => some [.S q]
  | "SQRT_X" | "SQRT_X_DAG" | "H_YZ" | "H_NYZ" => some (turn 'Y' q)
  | "C_XYZ" | "C_NXYZ" | "C_XNYZ" | "C_XYNZ" => some [.S q, .H q]
  | "C_ZYX" | "C_NZYX" | "C_ZNYX" | "C_ZYNX" => some [.H q, .S q]
  | "R" | "RZ" => some [.R q]
  | "RX" => some (.R q :: turn 'X' q)
  | "RY" => some (.R q :: turn 'Y' q)
  | _ => none

/-- Gates on two qubits. -/
def double (name : String) (a b : Nat) : Option (List Op) :=
  let swap : List Op := [.CX a b, .CX b a, .CX a b]
  let root : List Op := [.S a, .S b, .CZ a b]
  let both (pauli : Char) : List Op := turn pauli a ++ turn pauli b
  match name with
  | "CX" | "CNOT" | "ZCX" => some [.CX a b]
  | "CZ" | "ZCZ" => some [.CZ a b]
  | "CY" | "ZCY" => some [.S b, .CX a b, .S b]
  | "XCX" => some [.H a, .CX a b, .H a]
  | "XCY" => some [.H a, .S b, .CX a b, .S b, .H a]
  | "XCZ" => some [.CX b a]
  | "YCX" => some (turn 'Y' a ++ [.CX a b] ++ turn 'Y' a)
  | "YCY" => some (turn 'Y' a ++ [.S b, .CX a b, .S b] ++ turn 'Y' a)
  | "YCZ" => some [.S a, .CX b a, .S a]
  | "SWAP" => some swap
  | "CXSWAP" => some [.CX b a, .CX a b]
  | "SWAPCX" => some [.CX a b, .CX b a]
  | "CZSWAP" | "SWAPCZ" => some (.CZ a b :: swap)
  | "ISWAP" | "ISWAP_DAG" => some (root ++ swap)
  | "SQRT_ZZ" | "SQRT_ZZ_DAG" => some root
  | "SQRT_XX" | "SQRT_XX_DAG" => some (both 'X' ++ root ++ both 'X')
  | "SQRT_YY" | "SQRT_YY_DAG" => some (both 'Y' ++ root ++ both 'Y')
  | _ => none

/-- The operations of one instruction. -/
def instruction (l : Line) : Reader Unit := do
  if (single l.name 0).isSome || (double l.name 0 0).isSome then
    unless l.args.isEmpty do throw s!"{l.name} has no arguments"
    if (single l.name 0).isSome then for q in ← qubits l do for op in (single l.name q).getD [] do emit op
    else for (a, b) in ← pairs (← qubits l) do for op in (double l.name a b).getD [] do emit op
  else match l.name with
  | "TICK" | "QUBIT_COORDS" | "SHIFT_COORDS" | "I" | "II" | "I_ERROR" | "II_ERROR" | "X" | "Y" | "Z" => return
  | "SPP" | "SPP_DAG" => for t in l.targets do onProduct (← product t) fun q => emit (.S q)
  | "M" | "MZ" => for q in ← qubits l do measureProduct l.args [('Z', q)]
  | "MX" => for q in ← qubits l do measureProduct l.args [('X', q)]
  | "MY" => for q in ← qubits l do measureProduct l.args [('Y', q)]
  | "MR" | "MRZ" => for q in ← qubits l do measureReset l.args 'Z' q
  | "MRX" => for q in ← qubits l do measureReset l.args 'X' q
  | "MRY" => for q in ← qubits l do measureReset l.args 'Y' q
  | "MXX" => for (a, b) in ← pairs (← qubits l) do measureProduct l.args [('X', a), ('X', b)]
  | "MYY" => for (a, b) in ← pairs (← qubits l) do measureProduct l.args [('Y', a), ('Y', b)]
  | "MZZ" => for (a, b) in ← pairs (← qubits l) do measureProduct l.args [('Z', a), ('Z', b)]
  | "MPP" => for t in l.targets do measureProduct l.args (← product t)
  | "MPAD" => for _ in ← qubits l do measure l.args none
  | "X_ERROR" => let p ← units (← oneArg l) 1; for q in ← qubits l do emit (.flipX p q)
  | "Z_ERROR" => let p ← units (← oneArg l) 1; for q in ← qubits l do emit (.flipZ p q)
  | "Y_ERROR" => let p ← units (← oneArg l) 1; for q in ← qubits l do emit (.noise [⟨p, [q], [q], []⟩])
  | "DEPOLARIZE1" => let p ← units (← oneArg l) 3; for q in ← qubits l do emit (.depolarize1 p q)
  | "DEPOLARIZE2" =>
    let p ← units (← oneArg l) 15
    for (a, b) in ← pairs (← qubits l) do emit (.depolarize2 p a b)
  | "PAULI_CHANNEL_1" => match l.args with
    | [x, y, z] =>
      let x ← units x 1; let y ← units y 1; let z ← units z 1
      for q in ← qubits l do emit (.noise [⟨x, [q], [], []⟩, ⟨y, [q], [q], []⟩, ⟨z, [], [q], []⟩])
    | _ => throw "PAULI_CHANNEL_1 needs three arguments"
  | "PAULI_CHANNEL_2" =>
    let ps ← l.args.mapM (units · 1)
    unless ps.length = 15 do throw "PAULI_CHANNEL_2 needs fifteen arguments"
    for (a, b) in ← pairs (← qubits l) do
      match Op.depolarize2 0 a b with
      | .noise faults => emit (.noise (List.zipWith (fun f p => { f with p }) faults ps))
      | _ => throw "impossible"
  | "E" | "CORRELATED_ERROR" =>
    let p ← units (← oneArg l) 1
    let mut x := []
    let mut z := []
    for t in l.targets do
      let t := if t.startsWith "!" then (t.drop 1).toString else t
      let some q := (t.drop 1).toNat? | throw s!"target {t} is not supported"
      if t.startsWith "X" || t.startsWith "Y" then x := x ++ [q]
      if t.startsWith "Z" || t.startsWith "Y" then z := z ++ [q]
      unless t.startsWith "X" || t.startsWith "Y" || t.startsWith "Z" do throw s!"target {t} is not supported"
    emit (.noise [⟨p, x, z, []⟩])
  | "DETECTOR" => let r ← records l; modify fun s => { s with detectors := s.detectors.push r }
  | "OBSERVABLE_INCLUDE" =>
    let some k := (l.args.headD "").toNat? | throw "bad observable"
    let r ← records l
    modify fun s =>
      let all := if s.observables.size ≤ k then s.observables ++ Array.replicate (k + 1 - s.observables.size) []
        else s.observables
      { s with observables := all.set! k (all[k]! ++ r) }
  | name => throw s!"the instruction {name} is not supported"

/-- The first detector or observable that is random even without noise.  Observables are counted after the detectors.

Going backwards, `x` and `z` tell for each qubit which of them a bit flip or a phase flip would invert.  A phase flip does
nothing to a qubit that has just been reset or measured, or at the start.  Whatever it would invert there is random. -/
def random? (C : Circuit) : Option Nat := Id.run do
  let most (l : List Nat) : Nat := l.foldl max 0
  let qubits := 1 + most (C.ops.map fun
    | .H q | .S q | .R q | .M q _ => q
    | .CX a b | .CZ a b => max a b
    | .noise _ => 0)
  let sets := C.detectors ++ C.observables
  let mut results := Array.replicate (1 + most (C.ops.map fun | .M _ i => i | _ => 0) + most (sets.map most)) 0
  let mut d := 0
  for l in sets do
    for i in l do results := results.modify i (· ^^^ 1 <<< d)
    d := d + 1
  let mut x := Array.replicate qubits 0
  let mut z := x
  let mut random := 0
  for op in C.ops.reverse do
    match op with
    | .H q => let (a, b) := (x[q]!, z[q]!); x := x.set! q b; z := z.set! q a
    | .S q => x := x.modify q (· ^^^ z[q]!)
    | .CX a b => x := x.modify a (· ^^^ x[b]!); z := z.modify b (· ^^^ z[a]!)
    | .CZ a b => x := (x.modify a (· ^^^ z[b]!)).modify b (· ^^^ z[a]!)
    | .R q => random := random ||| z[q]!; x := x.set! q 0; z := z.set! q 0
    | .M q i => random := random ||| z[q]!; x := x.modify q (· ^^^ results[i]!)
    | .noise _ => pure ()
  for m in z do random := random ||| m
  return (List.range d).find? random.testBit

/-- Read a circuit. -/
def readStim (text : String) : Except String Circuit := do
  let mut read := #[]
  for s in text.splitOn "\n" do if let some l ← Line.read s then read := read.push l
  let (lines, _) ← unroll read 0 false
  let noisy (l : Line) : Bool := !["DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"].contains l.name
  let mut k := 0
  for l in lines do if noisy l then for a in l.args do k := max k (← decimal a).k
  let ((), s) ← (lines.forM instruction).run { den := 15 * 10 ^ k }
  let C : Circuit := ⟨s.den, s.ops.toList, s.detectors.toList, s.observables.toList⟩
  if let some d := random? C then
    throw <| (if d < C.detectors.length then s!"detector {d}" else s!"observable {d - C.detectors.length}") ++
      " is random even without noise"
  return C

end LerProof.Stim
