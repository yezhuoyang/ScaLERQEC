import LerProof.LoadQuantum
import LerProof.ValuesWindows
import LerProof.NamesWindows
/-!
# The rate of a large circuit by Born's rule

    circuit_quantum_by_windows name "circuit.stim"

says the same as `circuit_quantum`, with the same names, but the kernel does its work in many small parts, and so needs little memory. It compares the circuit with its
source one stretch after the other. And it finds out that the detectors and observables are fixed without noise for some of them at a time, only with the stretches that
they are about.

    circuit_zero_by_windows name "circuit.stim"

may follow it. It states `name.zero : name.source.valuesOk = true`: without noise all detectors and observables are 0. It is refused if the pass of `LerProof.Values`
refuses the circuit.
-/
namespace LerProof.Load
open DecoderProof LerProof.Born
open ScalerCore.Clifford (Factor)
open Lean Meta Elab Command

/-- Some instructions and the stretches of the circuit that they make: the first one and their number, and the numbers of the results before and after them. -/
structure Read where
  lines : List LerProof.Line
  start : Nat
  length : Nat
  before : Nat
  after : Nat
deriving Inhabited

/-- For each stretch the instructions that make it. If a stretch ends within an instruction, the next stretch goes with it. -/
def readsOf (lines : List LerProof.Line) (cut : Array (List Op)) : Array Read := Id.run do
  let mut out := #[]
  let mut rest := lines
  let mut (r, before, start, need) := (0, 0, 0, 0)
  let mut taken := #[]
  for h : j in [0:cut.size] do
    need := need + cut[j].length
    while true do
      let l :: more := rest | break
      let made := (l.reduce r).length
      if made > need || need = 0 && j + 1 < cut.size then break
      (rest, need, r, taken) := (more, need - made, l.results r, taken.push l)
    if need = 0 || j + 1 = cut.size then
      out := out.push { lines := taken.toList, start, length := j + 1 - start, before, after := r }
      (taken, before, start) := (#[], r, j + 1)
  return out

/-- Define `base.source`, and add `base.reduces : base.source.reducesTo base.circuit n = true`, from one check of the kernel for each stretch. -/
def readByWindows (base : Name) (S : Source) (C : Circuit) (n : Nat) : CommandElabM Unit := do
  let op := mkConst ``Op
  let line := mkConst ``LerProof.Line
  let reads := readsOf S.lines (stretchesOf C)
  for h : j in [0:reads.size] do
    define (item base "lines" j) (mkApp (mkConst ``List [0]) line) (listOf line (reads[j].lines.map lineExpr))
  let lines := (List.range reads.size).foldr (fun j l => append line (mkConst (item base "lines" j)) l) (nil line)
  let sets (l : List (List Nat)) := listOf (mkApp (mkConst ``List [0]) nat) (l.map natList)
  let source := mkConst (base ++ `source)
  let circuit := mkConst (base ++ `circuit)
  define (base ++ `source) (mkConst ``Source) (mkAppN (mkConst ``Source.mk) #[lit S.den, lines, sets S.detectors, sets S.observables])
  let of (a b : Name) := #[mkApp (mkConst a) source, mkApp (mkConst b) circuit]
  evaluate (base ++ `same_unit) (mkAppN (mkConst ``Nat.beq) (of ``Source.den ``Circuit.den))
  evaluate (base ++ `same_detectors) (mkAppN (mkConst ``eqSets) (of ``Source.detectors ``Circuit.detectors))
  evaluate (base ++ `same_observables) (mkAppN (mkConst ``eqSets) (of ``Source.observables ``Circuit.observables))
  let mut proof := mkApp2 (mkConst ``Reads.nil) (lit n) (lit ((reads.back?.map (·.after)).getD 0))
  let mut (M, P) := (nil line, nil op)
  for j in (List.range reads.size).reverse do
    let read := reads[j]!
    let L := mkConst (item base "lines" j)
    let own := (List.range read.length).map fun i => mkConst (item base "ops" (read.start + i))
    let O := own.tail.foldl (append op) own.head!
    evaluate (item base "reads" j) (mkAppN (mkConst ``readsTo) #[lit n, lit read.after, L, lit read.before, O])
    proof := mkAppN (mkConst ``Reads.step) #[lit n, lit read.before, lit read.after, L, M, O, P, mkConst (item base "reads" j), proof]
    M := append line L M
    -- `((a ++ b) ++ c) ++ P` becomes `a ++ (b ++ (c ++ P))`
    for i in (List.range (own.length - 1)).reverse do
      let A := (own.take (i + 1)).tail.foldl (append op) own.head!
      proof := mkAppN (mkConst ``Reads.assoc) #[lit n, lit read.before, M, A, own[i + 1]!, P, proof]
      P := append op own[i + 1]! P
    P := append op own.head! P
  prove (base ++ `reduces) (mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool) (mkApp3 (mkConst ``Source.reducesTo) source circuit (lit n)) (mkConst ``Bool.true))
    (mkAppN (mkConst ``Source.reducesTo_of) #[source, circuit, lit n, mkConst (base ++ `same_unit), mkConst (base ++ `same_detectors),
      mkConst (base ++ `same_observables), proof])

/-- Number of detectors in one window. -/
def windowSize : Nat := 128

/-- What a window needs: the number of its detectors, its first stretch and their number, the numbers of the results that it is about, and the detectors that it
leaves before it, for each qubit. -/
structure Seen where
  size : Nat
  start : Nat
  length : Nat
  lo : Nat
  hi : Nat
  before : Nat

/-- One operation backwards, as in `Born.back`. -/
def backwards (rows : Std.HashMap Nat Nat) (XZ : Array Nat × Array Nat) (op : Op) : Array Nat × Array Nat :=
  let (X, Z) := XZ
  match op with
  | .H q => let x := X[q]!; (X.set! q Z[q]!, Z.set! q x)
  | .S q => (X.modify q (· ^^^ Z[q]!), Z)
  | .CX a b => (X.modify a (· ^^^ X[b]!), Z.modify b (· ^^^ Z[a]!))
  | .CZ a b => let x := X.modify a (· ^^^ Z[b]!); (x.modify b (· ^^^ Z[a]!), Z)
  | .R q => (X.set! q 0, Z)
  | .M q i => (X.modify q (· ^^^ rows.getD i 0), Z)
  | .noise _ => (X, Z)

/-- The same for the operators of `Values.backLine`. There are `r` results before the instruction. -/
def valuesBackwards (rows : Std.HashMap Nat Nat) (AB : Array Nat × Array Nat) (r : Nat) (l : LerProof.Line) : Array Nat × Array Nat :=
  let (A, B) := AB
  let clear (f : Factor) (AB : Array Nat × Array Nat) := if f.x then (AB.1.set! f.qubit 0, AB.2) else (AB.1, AB.2.set! f.qubit 0)
  let count (f : Factor) (AB : Array Nat × Array Nat) :=
    if f.x then (AB.1.modify f.qubit (· ^^^ rows.getD r 0), AB.2) else (AB.1, AB.2.modify f.qubit (· ^^^ rows.getD r 0))
  match l with
  | .gate1 _ q => let a := A[q]!; (A.set! q B[q]!, B.set! q a)
  | .gate2 _ a b => (A.modify b (· ^^^ A[a]!), B.modify a (· ^^^ B[b]!))
  | .reset f => clear f (A, B)
  | .measure _ [f] _ => count f (A, B)
  | .measureReset _ f _ => count f (clear f (A, B))
  | _ => (A, B)

/-- The window of the sets `G`, from the last stretch with one of their results back to the place before which they are about nothing. The stretch number `j` begins after
`marks[j]` results, and `back j` goes through it backwards. -/
def windowOf (n : Nat) (marks : Array Nat) (G : List (List Nat)) (back : Std.HashMap Nat Nat → Nat → Array Nat × Array Nat → Array Nat × Array Nat) (left : Array Nat × Array Nat → Array Nat) :
    Seen := Id.run do
  let mut rows : Std.HashMap Nat Nat := {}
  let mut bit := 1
  for l in G do
    for i in l do rows := rows.insert i (rows.getD i 0 ^^^ bit)
    bit := 2 * bit
  let all := G.flatten
  let hi := all.foldl (fun m i => max m (i + 1)) 0
  let lo := all.foldl min hi
  let mut stop := 1
  while stop + 1 < marks.size && marks[stop]! < hi do stop := stop + 1
  let mut start := stop
  let mut XZ := (Array.replicate n 0, Array.replicate n 0)
  while start > 0 && (start = stop || marks[start]! > lo || XZ.1.any (· ≠ 0) || XZ.2.any (· ≠ 0)) do
    start := start - 1
    XZ := back rows start XZ
  return { size := G.length, start, length := stop - start, lo := marks[start]!, hi := marks[stop]!, before := (left XZ).foldr (fun x all => all <<< G.length ||| x) 0 }

/-- Detectors in groups of `windowSize`, and each observable alone. -/
def groupsOf (C : Circuit) : List (Nat × List (List Nat)) := Id.run do
  let mut out := #[]
  let mut rest := C.detectors
  let mut first := 0
  while !rest.isEmpty do
    out := out.push (first, rest.take windowSize)
    first := first + (rest.take windowSize).length
    rest := rest.drop windowSize
  for l in C.observables do
    out := out.push (first, [l])
    first := first + 1
  return out.toList

/-- Add `base.fixed : base.circuit.fixedOk n = true`, from one check of the kernel for each window. -/
def fixedByWindows (base : Name) (C : Circuit) (n : Nat) : CommandElabM Nat := do
  let cut := stretchesOf C
  let mut marks := #[0]
  for ops in cut do marks := marks.push (ops.foldl (fun r op => op.results r) marks.back!)
  let circuit := mkConst (base ++ `circuit)
  let part := mkConst ``Part
  let parts := mkConst (base ++ `op_parts)
  define (base ++ `op_parts) (mkApp (mkConst ``List [0]) part) <| listOf part <|
    (cut.mapIdx fun j _ => mkAppN (mkConst ``Part.mk) #[lit marks[j]!, lit marks[j + 1]!, mkConst (item base "ops" j)]).toList
  evaluate (base ++ `marked) (mkApp (mkConst ``partsOk) parts)
  evaluate (base ++ `fits) (mkApp3 (mkConst ``fitsOk) (lit n) (mkApp (mkConst ``Circuit.ops) circuit) (lit 0))
  let ops := mkApp (mkConst ``List [0]) (mkConst ``Op)
  prove (base ++ `ops_joined) (mkApp3 (mkConst ``Eq [1]) ops (mkApp (mkConst ``Circuit.ops) circuit) (mkApp (mkConst ``allOps) parts))
    (mkApp2 (mkConst ``Eq.refl [1]) ops (mkApp (mkConst ``Circuit.ops) circuit))
  let groups := groupsOf C
  let sets := mkApp3 (mkConst ``List.append [0]) (mkApp (mkConst ``List [0]) nat) (mkApp (mkConst ``Circuit.detectors) circuit) (mkApp (mkConst ``Circuit.observables) circuit)
  let count := mkApp2 (mkConst ``List.length [0]) (mkApp (mkConst ``List [0]) nat) sets
  let total := C.detectors.length + C.observables.length
  evaluate (base ++ `ended) (mkApp2 (mkConst ``Nat.ble) count (lit total))
  evaluate (base ++ `some) (mkApp2 (mkConst ``Nat.blt) (lit 0) count)
  let mut proof := mkApp3 (mkConst ``Circuit.quiet_end) circuit (lit total) (mkConst (base ++ `ended))
  let mut j := groups.length
  for (first, G) in groups.reverse do
    j := j - 1
    let w := windowOf n marks G (fun rows j => (cut[j]!.reverse.foldl (backwards rows) ·)) (·.1)
    let numbers := #[w.start, w.length, w.lo, w.hi, w.before].map lit
    evaluate (item base "window" j) <| mkAppN (mkConst ``windowOk) (#[lit w.size, parts, mkApp3 (mkConst ``Circuit.some) circuit (lit first) (lit w.size)] ++ numbers)
    proof := mkAppN (mkConst ``Circuit.quiet_step) (#[lit w.size, circuit, lit n, lit first, lit w.size] ++ numbers ++ #[parts,
      mkConst (base ++ `fits), mkConst (base ++ `ops_joined), mkConst (base ++ `marked), mkConst (item base "window" j), proof])
  prove (base ++ `fixed) (mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool) (mkApp2 (mkConst ``Circuit.fixedOk) circuit (lit n)) (mkConst ``Bool.true))
    (mkAppN (mkConst ``Circuit.fixedOk_of_windows) #[circuit, lit n, mkConst (base ++ `fits), mkConst (base ++ `some), proof])
  return groups.length

/-- Add `base.zero : base.source.valuesOk = true`, from one check of the kernel for each window. -/
def zeroByWindows (base : Name) (S : Source) (C : Circuit) (n : Nat) : CommandElabM Nat := do
  let reads := readsOf S.lines (stretchesOf C)
  let marks := #[0] ++ reads.map (·.after)
  let numbered := reads.map fun read => (read.lines.foldl (fun (r, out) l => (l.results r, (r, l) :: out)) (read.before, [])).2
  let source := mkConst (base ++ `source)
  let part := mkConst ``LinePart
  let parts := mkConst (base ++ `line_parts)
  define (base ++ `line_parts) (mkApp (mkConst ``List [0]) part) <| listOf part <|
    (reads.mapIdx fun j read => mkAppN (mkConst ``LinePart.mk) #[lit read.before, lit read.after, mkConst (item base "lines" j)]).toList
  evaluate (base ++ `line_parts_fine) (mkApp (mkConst ``linePartsOk) parts)
  evaluate (base ++ `line_marks) (mkApp3 (mkConst ``marksOk) (lit marks.back!) parts (lit 0))
  let lines := mkApp (mkConst ``List [0]) (mkConst ``LerProof.Line)
  prove (base ++ `line_joined) (mkApp3 (mkConst ``Eq [1]) lines (mkApp (mkConst ``Source.lines) source) (mkApp (mkConst ``allLines) parts))
    (mkApp2 (mkConst ``Eq.refl [1]) lines (mkApp (mkConst ``Source.lines) source))
  let groups := groupsOf C
  let sets := mkApp3 (mkConst ``List.append [0]) (mkApp (mkConst ``List [0]) nat) (mkApp (mkConst ``Source.detectors) source) (mkApp (mkConst ``Source.observables) source)
  let count := mkApp2 (mkConst ``List.length [0]) (mkApp (mkConst ``List [0]) nat) sets
  let total := S.detectors.length + S.observables.length
  evaluate (base ++ `zero_ended) (mkApp2 (mkConst ``Nat.ble) count (lit total))
  evaluate (base ++ `zero_some) (mkApp2 (mkConst ``Nat.blt) (lit 0) count)
  let known := #[parts, mkConst (base ++ `line_joined), mkConst (base ++ `line_parts_fine), mkConst (base ++ `line_marks)]
  let mut proof := mkApp3 (mkConst ``Source.zero_end) source (lit total) (mkConst (base ++ `zero_ended))
  let mut j := groups.length
  for (first, G) in groups.reverse do
    j := j - 1
    let w := windowOf n marks G (fun rows j => (numbered[j]!.foldl (fun AB (r, l) => valuesBackwards rows AB r l) ·)) (·.2)
    let numbers := #[w.start, w.length, w.lo, w.hi, w.before].map lit
    evaluate (item base "zero_window" j) <| mkAppN (mkConst ``valuesWindowOk) (#[lit w.size, parts, mkApp3 (mkConst ``Source.some) source (lit first) (lit w.size)] ++ numbers)
    proof := mkAppN (mkConst ``Source.zero_step) (#[source, lit first, lit w.size, lit w.size] ++ numbers ++ #[lit marks.back!] ++ known ++
      #[mkConst (item base "zero_window" j), proof])
  prove (base ++ `zero) (mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool) (mkApp (mkConst ``Source.valuesOk) source) (mkConst ``Bool.true))
    (mkAppN (mkConst ``Source.valuesOk_of_windows) (#[source, lit marks.back!] ++ known ++ #[mkConst (base ++ `zero_some), proof]))
  return groups.length

elab "circuit_zero_by_windows " name:ident stim:str : command => atomically <| withLargeProofs do
  let base := (← getCurrNamespace) ++ name.getId
  let start ← IO.monoMsNow
  let text ← IO.FS.readFile stim.getString
  let read {α : Type} (f : String → Except String α) : CommandElabM α := match f text with
    | .ok a => pure a
    | .error e => throwErrorAt stim "{stim}: {e}"
  let S ← read Stim.readSource
  let n := S.lines.foldl (fun n l => (qubitsOf l).foldl max n) 0 + 1
  let windows ← try zeroByWindows base S (← read Stim.readStim) n catch e =>
    throwErrorAt stim "{stim}: the kernel does not find that all detectors and observables are 0 without noise: {e.toMessageData}"
  logInfo m!"without noise all detectors and observables are 0: {windows} windows, {(← IO.monoMsNow) - start} milliseconds"

elab "circuit_quantum_by_windows " name:ident stim:str : command => atomically <| withLargeProofs do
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
  define (base ++ `qubits) nat (lit n)
  let ready ← IO.monoMsNow
  try readByWindows base S C n catch e =>
    throwErrorAt stim "{stim}: the kernel does not find that the circuit is the reduction of its source: {e.toMessageData}"
  let compared ← IO.monoMsNow
  let windows ← try fixedByWindows base C n catch e =>
    throwErrorAt stim "{stim}: the kernel does not find that all detectors and observables are fixed without noise: {e.toMessageData}"
  let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
  elabCommand <| ← `(/-- Each event about the detectors and observables has the probability that Born's rule gives. -/
    theorem $(id `quantum) : (∃ o, Source.Possible $(id `source) $(id `qubits) o) ∧
        ∀ o, Source.Possible $(id `source) $(id `qubits) o → ∀ E, Source.quantum $(id `source) $(id `qubits) o E =
          Circuit.expect $(id `circuit) fun d x => if E d x then 1 else 0 :=
      Source.quantum_eq $(id `reduces) $(id `fixed))
  logInfo m!"the probabilities are those of quantum mechanics, for {n} qubits, {S.lines.length} lines, {C.ops.length} operations and {""
    }{C.detectors.length} detectors in {windows} windows; milliseconds: files {ready - start}, comparison {compared - ready}, {""
    }fixed values {(← IO.monoMsNow) - compared}"

end LerProof.Load
