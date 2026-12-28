import LerProof.Load
import LerProof.Circuit
import LerProof.Exact
/-!
# What a theorem talks about, as text

A certificate defines the circuit, the graph or the table that its theorem mentions.  The command
`show_statement name "file"` writes these definitions to a text file, as they are stored for the kernel.  Another program
can then compare them with the circuit and with the decoder, without trusting the command that read the certificate.

Lean does not know where the circuit and the graph of a theorem come from.  So the command also says which ones they are: it
prints a fingerprint of each, the SHA-256 of a text that depends only on the definition.

* For the circuit, the text has one line for each operation, as in the file, but with reduced fractions `p/q` as
  probabilities and without faults of probability zero, then a line for each detector and for each observable.
* For the graph, it has one line for each edge, in alphabetical order.
-/
namespace LerProof.Load
open DecoderProof
open Lean Meta Elab Command

/-- The constants of SHA-256. -/
def shaRound : Array UInt32 := #[
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]

/-- SHA-256 of a text, as 64 hexadecimal digits. -/
def sha256 (text : String) : String := Id.run do
  let data := text.toUTF8
  let size := data.size
  let mut data := data.push 0x80
  for _ in [0:(119 - size % 64) % 64] do data := data.push 0
  for i in [0:8] do data := data.push (UInt8.ofNat ((8 * size) >>> (8 * (7 - i))))
  let turn (x n : UInt32) : UInt32 := x >>> n ||| x <<< (32 - n)
  let mut (a, b, c, d) : UInt32 × UInt32 × UInt32 × UInt32 := (0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a)
  let mut (e, f, g, h) : UInt32 × UInt32 × UInt32 × UInt32 := (0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19)
  for block in [0:data.size / 64] do
    let mut w : Array UInt32 := Array.mkEmpty 64
    for i in [0:16] do
      let j := 64 * block + 4 * i
      w := w.push ((data.get! j).toUInt32 <<< 24 ||| (data.get! (j + 1)).toUInt32 <<< 16 |||
        (data.get! (j + 2)).toUInt32 <<< 8 ||| (data.get! (j + 3)).toUInt32)
    for i in [16:64] do
      let x := w[i - 15]!
      let y := w[i - 2]!
      w := w.push (w[i - 16]! + (turn x 7 ^^^ turn x 18 ^^^ x >>> 3) + w[i - 7]! + (turn y 17 ^^^ turn y 19 ^^^ y >>> 10))
    let (a₀, b₀, c₀, d₀, e₀, f₀, g₀, h₀) := (a, b, c, d, e, f, g, h)
    for i in [0:64] do
      let s := h + (turn e 6 ^^^ turn e 11 ^^^ turn e 25) + (e &&& f ^^^ (~~~e) &&& g) + shaRound[i]! + w[i]!
      let t := (turn a 2 ^^^ turn a 13 ^^^ turn a 22) + (a &&& b ^^^ a &&& c ^^^ b &&& c)
      (h, g, f, e, d, c, b, a) := (g, f, e, d + s, c, b, a, s + t)
    (a, b, c, d) := (a₀ + a, b₀ + b, c₀ + c, d₀ + d)
    (e, f, g, h) := (e₀ + e, f₀ + f, g₀ + g, h₀ + h)
  return String.join ([a, b, c, d, e, f, g, h].map fun x =>
    let digits := String.ofList (Nat.toDigits 16 x.toNat)
    "".pushn '0' (8 - digits.length) ++ digits)

/-- The value of a closed number. -/
def natOf (e : Expr) : MetaM Nat := do
  match (← whnf e).rawNatLit? with
  | some n => return n
  | none => match ← evalNat e with
    | some n => return n
    | none => throwError "not a number: {e}"

/-- The entries of a closed list. -/
partial def entriesOf (e : Expr) : MetaM (Array Expr) := go e #[]
where
  go (e : Expr) (out : Array Expr) : MetaM (Array Expr) := do
    let e ← whnf e
    match e.getAppFn.constName?, e.getAppArgs with
    | some ``List.nil, _ => return out
    | some ``List.cons, #[_, a, l] => go l (out.push a)
    | _, _ => throwError "not a list: {e}"

/-- The arguments of a constructor. -/
def partsOf (e : Expr) : MetaM (Name × Array Expr) := do
  let e ← whnf e
  let some c := e.getAppFn.constName? | throwError "not a constructor: {e}"
  return (c, e.getAppArgs)

def numbers (e : Expr) : MetaM String := do
  return " ".intercalate ((← (← entriesOf e).mapM natOf).toList.map toString)

/-- `w | detectors | observables` for an edge or a mechanism. -/
def rowOf (e : Expr) : MetaM String := do
  let (_, a) ← partsOf e
  return s!"{← natOf a[0]!} | {← numbers a[1]!} | {← numbers a[2]!}"

/-- One operation of a circuit, as it is stored, and its line in the text for the fingerprint. -/
def opOf (den : Nat) (e : Expr) : MetaM (String × Option String) := do
  let (c, a) ← partsOf e
  if c = ``Op.noise then
    let faults ← (← entriesOf a[0]!).mapM fun f => do
      let (_, a) ← partsOf f
      return (← natOf a[0]!, s!" | {← numbers a[1]!} | {← numbers a[2]!} | {← numbers a[3]!}")
    let line (l : List String) := "noise " ++ " ; ".intercalate l
    let possible := faults.toList.filter (·.1 ≠ 0)
    return (line (faults.toList.map fun (p, s) => s!"{p}{s}"),
      if possible.isEmpty then none else line (possible.map fun (p, s) => s!"{p / p.gcd den}/{den / p.gcd den}{s}"))
  let line := s!"{c.getString!} " ++ " ".intercalate ((← a.mapM natOf).toList.map toString)
  return (line, line)

def linesOf (lines : Array String) : String := "\n".intercalate lines.toList ++ "\n"

/-- Every definition below `base` that a statement can mention, and the fingerprints of the circuit and of the graph. -/
def statementOf (base : Name) : MetaM (Array String × Array (String × String)) := do
  let env ← getEnv
  let mut out := #[]
  let mut marks := #[]
  if env.contains (base ++ `circuit) then
    let (_, a) ← partsOf (mkConst (base ++ `circuit))
    let den ← natOf a[0]!
    out := out.push s!"den {den}"
    let ops ← (← entriesOf a[1]!).mapM (opOf den)
    let ends := (← (← entriesOf a[2]!).mapM fun l => return s!"detector {← numbers l}") ++
      (← (← entriesOf a[3]!).mapM fun l => return s!"observable {← numbers l}")
    out := out ++ ops.map (·.1) ++ ends
    marks := marks.push ("circuit", sha256 (linesOf (ops.filterMap (·.2) ++ ends)))
  if env.contains (base ++ `dem) then
    let (_, a) ← partsOf (mkConst (base ++ `dem))
    out := out.push s!"den {← natOf a[0]!}"
    for m in ← entriesOf a[1]! do out := out.push s!"mechanism {← rowOf m}"
  if env.contains (base ++ `graph) then
    let edges ← (← entriesOf (mkConst (base ++ `graph))).mapM fun g => return s!"edge {← rowOf g}"
    out := out ++ edges
    marks := marks.push ("graph", sha256 (linesOf (edges.qsort (· < ·))))
  if env.contains (base ++ `symptoms) then
    for g in ← entriesOf (mkConst (base ++ `symptoms)) do out := out.push s!"symptom {← rowOf g}"
  if env.contains (base ++ `sel) then out := out.push s!"look {← numbers (mkConst (base ++ `sel))}"
  return (out, marks)

/-- Write the definitions of a statement to a file, and say which circuit and which graph they are. -/
elab "show_statement " name:ident path:str : command => atomically do
  let base := (← getCurrNamespace) ++ name.getId
  let (lines, marks) ← liftTermElabM (statementOf base)
  IO.FS.writeFile path.getString (linesOf (lines ++ marks.map fun (what, mark) => s!"fingerprint {what} {mark}"))
  for (what, mark) in marks do
    logInfo m!"the theorems about `{name.getId}` are about the {what} with the SHA-256 {mark}"

/-- One table, or a list with a table for each observable, as hexadecimal numbers. -/
def tablesOf (c : Name) : MetaM String := do
  let e := mkConst c
  let Ts ← if (← whnf (← inferType e)).isConstOf ``Nat then pure #[← natOf e] else (← entriesOf e).mapM natOf
  return String.join (Ts.toList.map fun T => String.ofList (Nat.toDigits 16 T) ++ "\n")

/-- The tables of a decoder, one line for each observable. -/
elab "show_table " name:ident path:str : command => atomically do
  IO.FS.writeFile path.getString (← liftTermElabM (tablesOf ((← getCurrNamespace) ++ name.getId)))

/-- The register with the answer of a word program, then its instructions. -/
def programOf (base : Name) : MetaM String := do
  let code ← (← entriesOf (mkConst (base ++ `program))).mapM fun i => do
    let (c, a) ← partsOf i
    return s!"{c.getString!} " ++ " ".intercalate ((← a.mapM natOf).toList.map toString)
  return s!"{← natOf (mkConst (base ++ `out))}\n" ++ String.join (code.toList.map (· ++ "\n"))

elab "show_program " name:ident path:str : command => atomically do
  IO.FS.writeFile path.getString (← liftTermElabM (programOf ((← getCurrNamespace) ++ name.getId)))

end LerProof.Load
