import ScalerCore.Certificate

/-!
# The text format of certificates

One line per operation or claim, words separated by single spaces, no comments. Operations are written
in capitals, in the order of execution. Qubits are numbers; a Pauli operator on a qubit is `X3`, `Y3` or `Z3`.

    CX 3 4                a gate of the table on its qubits
    SPP X3 Z4             exp(-iπ/4 X3·Z4); SPP_DAG for exp(iπ/4 X3·Z4)
    M X3 Z4               measure X3·Z4; `M - X3 Z4` measures -X3·Z4
    R X3                  reset qubit 3 to the +1 eigenstate of X
    PAD 0                 append 0 to the record
    IF 2 X3               apply X3 if the last result but one, rec[-2], is 1
    DETECTOR 1 5          the parity of rec[-1] and rec[-5]
    OBSERVABLE 0 1 5 X3   observable 0 includes rec[-1], rec[-5] and the Pauli operator X3
    site 3 : 5 7 : 8      here an X error on qubit 3 flips the outputs 5 and 7, and a Z error the output 8
    result : 5 9          if the result recorded last is wrong, the outputs 5 and 9 flip (not before the first result)
    coin : 5 6            5, 6 is a gauge set (anywhere in the file)

Output `i` is detector `i`; output `D + j` is observable `j`, if there are `D` detectors.
-/

namespace ScalerCore.Clifford

/-- The limit is that of `circuit.cpp`. The checker needs memory for all qubits and all outputs up to the largest number. -/
def parseNat (s : String) : Except String Nat :=
  match if s.all Char.isDigit then s.toNat? else none with -- `toNat?` reads `1_0` as 10
  | some n => if n < 2 ^ 24 then .ok n else .error s!"{s} is too large"
  | none => .error s!"expected a number instead of '{s}'"

def parseFactor (s : String) : Except String Factor := do
  let q ← parseNat (s.drop 1).toString
  match s.front with
  | 'X' => return ⟨q, true, false⟩
  | 'Y' => return ⟨q, true, true⟩
  | 'Z' => return ⟨q, false, true⟩
  | _ => .error s!"expected a Pauli operator instead of '{s}'"

def parseLine (line : String) : Except String Line := do
  match line.splitOn " " with
  | "SPP" :: ps => return .op (.spp false (← ps.mapM parseFactor))
  | "SPP_DAG" :: ps => return .op (.spp true (← ps.mapM parseFactor))
  | "M" :: "-" :: ps => return .op (.measure true (← ps.mapM parseFactor))
  | "M" :: ps => return .op (.measure false (← ps.mapM parseFactor))
  | ["R", p] => return .op (.reset (← parseFactor p))
  | ["PAD", "0"] => return .op (.pad false)
  | ["PAD", "1"] => return .op (.pad true)
  | "IF" :: k :: ps => return .op (.feedback (← parseNat k) (← ps.mapM parseFactor))
  | "DETECTOR" :: ks => return .op (.detector (← ks.mapM parseNat))
  | "OBSERVABLE" :: j :: rest =>
    let isNumber (w : String) := w.front.isDigit
    return .op (.observable (← parseNat j) (← (rest.takeWhile isNumber).mapM parseNat)
      (← (rest.dropWhile isNumber).mapM parseFactor))
  | "site" :: q :: ":" :: rest =>
    let (x, z) := rest.span (· ≠ ":")
    if z.isEmpty then .error "a site needs two sets"
    return .site (← parseNat q) (← x.mapM parseNat) (← z.tail.mapM parseNat)
  | "result" :: ":" :: s => return .result (← s.mapM parseNat)
  | "coin" :: ":" :: s => return .coin (← s.mapM parseNat)
  | name :: qs =>
    match table.find? (·.name == name), ← qs.mapM parseNat with
    | some g, [q] => if g.qubits = 1 then return .op (.gate1 g q)
    | some g, [a, b] => if g.qubits = 2 then return .op (.gate2 g a b)
    | _, _ => pure ()
    .error s!"cannot read '{line}'"
  | [] => .error "empty line"

/-- Read a certificate; the error says which line is malformed. -/
def parse (text : String) : Except String Certificate := do
  let lines := text.splitOn "\n"
  let lines := if lines.getLast? = some "" then lines.dropLast else lines
  let mut out := #[]
  for line in lines do
    match parseLine line with
    | .ok l => out := out.push l
    | .error e => .error s!"line {out.size + 1}: {e}"
  return out.toList

end ScalerCore.Clifford
