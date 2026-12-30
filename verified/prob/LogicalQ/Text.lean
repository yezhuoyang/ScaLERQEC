import LogicalQ.Code
/-!
# The text of a circuit, and of a specification

`Circuit.lines` prints a circuit in the language of Stim, with names for results and with decisions.  Lean compares these lines with
the circuit that people get.  `Program.says` prints a specification as people read it, and Lean compares this, too.  So nobody has to
trust the program that wrote them, but this page.  It has to be read.

A `?` stands for something that has no text.  Nothing that people get has one, so it is refused.
-/
namespace LogicalQ
open Circuit
variable {n : ℕ}

/-- A condition, where `first` results are there, and the sign between its parts.  Parentheses stand only between different signs. -/
def Cond.text (name : ℕ → String) (first : ℕ) : Cond → String × String
  | sum m => match (List.range (m.log2 + 1)).filter m.testBit with
    | [] => ("0", "")
    | [i] => (name i, "")
    | l => (" ^ ".intercalate (l.map name), "^")
  | back k => (if k < first then name (first - 1 - k) else "?", "")
  | not e => ("!" ++ side "" (e.text name first), "")
  | and e f => both "&" (e.text name first) (f.text name first)
  | or e f => both "|" (e.text name first) (f.text name first)
  | xor e f => both "^" (e.text name first) (f.text name first)
where
  side (sign : String) (part : String × String) : String := if part.2 ∈ ["", sign] then part.1 else s!"({part.1})"
  both (sign : String) (a b : String × String) := (s!"{side sign a} {sign} {side sign b}", sign)

/-- The letters of an operator, and their qubits. -/
def Word.letters (p : Word n) : List (String × Fin n) :=
  (List.finRange n).filterMap fun q => match p.x.getLsb q, p.z.getLsb q with
    | false, false => none
    | true, false => some ("X", q)
    | true, true => some ("Y", q)
    | false, true => some ("Z", q)

/-- Measure an operator.  If it is 1 or -1, the result is known. -/
def Word.measured (p : Word n) (result : Option String) : List String :=
  let ys := (p.letters.filter (·.1 = "Y")).length
  let minus := if p.a = ys then "" else if p.a = ys + 2 then "!" else "?"
  let front := (result.map (· ++ " = ")).getD ""
  match p.letters with
  | [] => result.toList.map fun r => s!"LET {r} = {if minus = "" then "0" else if minus = "!" then "1" else "?"}"
  | [(l, q)] => [s!"{front}M{if l = "Z" then "" else l} {minus}{q}"]
  | ls => [s!"{front}MPP {minus}{"*".intercalate (ls.map fun (l, q) => s!"{l}{q}")}"]

/-- The rotations of a circuit that has nothing else. -/
def Circuit.turns : Circuit n → Option (List (Word n))
  | rot p => some [p]
  | seq c d => do return (← c.turns) ++ (← d.turns)
  | _ => none

/-- The gates on one qubit and on two, with their names. -/
def ones : List (String × ((q : ℕ) → q < n → Circuit n)) :=
  [("S", @S n), ("S_DAG", @S_DAG n), ("SQRT_X", @SQRT_X n), ("SQRT_X_DAG", @SQRT_X_DAG n), ("SQRT_Y", @SQRT_Y n),
    ("SQRT_Y_DAG", @SQRT_Y_DAG n), ("H", @H n), ("C_XYZ", @C_XYZ n), ("C_ZYX", @C_ZYX n)]
def twos : List (String × ((a b : ℕ) → a < n → b < n → Circuit n)) :=
  [("CX", @CX n), ("CY", @CY n), ("CZ", @CZ n), ("SWAP", @SWAP n)]

/-- The text of a circuit that is one gate.  A Pauli operator is twice the same rotation. -/
def gate (c : Circuit n) : Option (List String) := do
  let ps ← c.turns
  if let [p, q] := ps then if p = q then return p.letters.map fun (l, q) => s!"{l} {q}"
  let qubits := ((ps.flatMap Word.letters).map (·.2)).eraseDups
  let is := fun g : Circuit n => g.turns = some ps
  let found := qubits.flatMap fun a =>
    (ones.filter fun (_, g) => is (g a a.2)).map (fun (name, _) => s!"{name} {a}") ++
    (qubits.erase a).flatMap fun b => (twos.filter fun (_, g) => is (g a b a.2 b.2)).map fun (name, _) => s!"{name} {a} {b}"
  return [← found.head?]

/-- The qubit of a `prepare`. -/
def prepared : Circuit n → Option (Fin n)
  | seq (meas p) (.ite (.back 0) (seq (rot q) (rot r)) skip) =>
    (List.finRange n).find? fun i => p = .Z i i.2 ∧ q = .X i i.2 ∧ r = q
  | _ => none

/-- The lines of a circuit.  `names` are the results that have a name, and `first` is the number of the next one. -/
def Circuit.lines (names : List (ℕ × String)) : Circuit n → ℕ → List String
  | skip, _ => []
  | abort, _ => ["DISCARD IF 1"]
  | rot p, _ => (gate (rot p)).getD ["?"]
  | meas p, first => p.measured (names.lookup first)
  | seq c d, first =>
    match gate (seq c d), prepared (seq c d), names.lookup first with
    | some lines, _, _ => lines
    | _, some q, none => [s!"R {q}"]
    | _, _, _ => c.lines names first ++ d.lines names (first + c.size)
  | .ite e c d, first =>
    let zeros := fun size => names.filterMap fun (i, name) =>
      if first + size ≤ i ∧ i < first + max c.size d.size then some s!"LET {name} = 0" else none
    let yes := c.lines names first ++ zeros c.size
    let no := d.lines names first ++ zeros d.size
    let inside := List.map ("    " ++ ·)
    s!"IF {(e.text (fun i => (names.lookup i).getD "?") first).1} \{" :: inside yes
      ++ (if no = [] then [] else "} ELSE {" :: inside no) ++ ["}"]

/-- **The circuit that people get.**  Two results never have the same name.  `first` is the number of the first measurement: it is not 0 if
bits go in (new), and then `Program.names` compares it. -/
def Circuit.reads (c : Circuit n) (names : List (ℕ × String)) (lines : List String) (first : ℕ := 0) : Bool :=
  (names.map (·.2)).Nodup ∧ c.lines names first = lines

/-! ## The text of a specification -/

/-- A printed part: its text, the sign between its parts, and how strongly this sign binds. -/
structure Printed where
  text : String
  sign : String := ""
  level : ℕ := 9
namespace Printed
/-- In parentheses, if it would be read in another way without them. -/
def within (p : Printed) (level : ℕ) : String := if p.level < level then s!"({p.text})" else p.text
/-- `a ∧ b ∧ c`: no parentheses between the same signs.  Different signs of the levels 2 and 4 need them. -/
def join (sign : String) (level : ℕ) (a b : Printed) : Printed :=
  let left := if a.sign = sign then a.text else a.within (if level = 6 then 6 else level + 1)
  { text := left ++ sign ++ b.within (level + 1), sign, level }
end Printed

section
variable (ports : List (Port n))
def Place.text : Place → String
  | all p => (port ports p).name
  | part p i =>
    let p := port ports p
    if p.columns = 0 then s!"{p.name}[{i}]" else s!"{p.name}[{i / p.columns}, {i % p.columns}]"
def Bit.text : Bit → Printed
  | const b => { text := if b then "1" else "0" }
  | is p => { text := p.text ports }
  | not e => { text := "¬" ++ e.text.within 7, level := 7 }
  | and e f => .join " ∧ " 2 e.text f.text
  | or e f => .join " ∨ " 2 e.text f.text
  | xor e f => .join " ⊕ " 2 e.text f.text
  | eq e f => .join " = " 4 e.text f.text
  | ne e f => .join " ≠ " 4 e.text f.text
def Letter.text : Letter → String
  | I => "I" | X => "X" | Y => "Y" | Z => "Z"
def Term.text : Term → Printed
  | one => { text := "1" }
  | on letters places =>
    let front := String.join (letters.map Letter.text)
    let back := places.map (·.text ports)
    -- in a code, the qubits have only numbers: `XZZXI`, `X[3]`
    { text := if ports.map (·.name) = [""] then front ++ String.join back else s!"{front}({", ".intercalate back})" }
  | xbar i p => bar "X̄" i p
  | ybar i p => bar "Ȳ" i p
  | zbar i p => bar "Z̄" i p
  | check i p => bar "S" (some i) p
  | neg t => { text := "−" ++ t.text.within 7, level := 7 }
  | mul s t => .join "·" 6 s.text t.text
  | sign (.const b) => { text := if b then "(−1)¹" else "(−1)⁰", level := 8 }
  | sign e => { text := "(−1)^" ++ (e.text ports).within 9, level := 8 }
where
  bar (name : String) (i : Option ℕ) (p : ℕ) : Printed :=
    { text := s!"{name}{(i.map fun i => s!"[{i}]").getD ""}({(port ports p).name})" }

/-! What is not there means 1 in `Term.op`, such as `Z̄[5]` of a code with one logical qubit.  The specification prints `?` for it. -/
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
def Term.said (t : Term) : String := if t.there ports then (t.text ports).text else "?"
end

/-- **The specification that people read**: one text for every line `A ↦ B`. -/
def Program.says (p : Program n) (spec : List (Term × Term)) : List String :=
  spec.map fun f => s!"{f.1.said p.inputs} ↦ {f.2.said p.outputs}"

/-- **The operators of a code that people read.** -/
def Listed.says (c : Listed) (n : ℕ) : List (List String) := [c.S, c.X, c.Z].map (·.map (·.said (ports n)))

/-- **The promises that people read.** -/
def Promise.text (n k : ℕ) : Promise → String
  | size => s!"⟦{n}, {k}⟧"
  | atLeast d => s!"distance ≥ {d}"
  | atMost d => s!"distance ≤ {d}"
  | weight w => s!"weight ≤ {w}"
  | degree w => s!"degree ≤ {w}"
  | css => "CSS"

/-- What a name is: `b = 1` is the qubit 1, `c : Five = 2, 3, 4, 5, 6` is a block, and `x = m0 ^ m1` is a bit.  In `c : Five[s] = …`, `s` is
one of the names in `ports`.  (This and `Port.fits` are new.) -/
def Port.text (ports : List (Port n)) (names : List (ℕ × String)) (p : Port n) : String :=
  let bits := p.bits.map fun e => (e.text (fun i => (names.lookup i).getD "?") 0).1
  let kind := match p.code, p.signs with
    | none, _ => ""
    | some c, .one => s!" : {c.name}"
    | some c, .any => s!" : {c.name}[?]"
    | some c, .bits s => s!" : {c.name}[{(port ports s).name}]"
  let kind := if p.columns = 0 then kind else s!"{kind} ({p.columns} columns)"
  s!"{p.name}{kind} = {", ".intercalate (p.qubits.map (s!"{·}") ++ bits)}"
/-- `c : Five[s]` needs one bit in `s` for each check. -/
def Port.fits (ports : List (Port n)) (p : Port n) : Bool := match p.code, p.signs with
  | some c, .bits s => (port ports s).bits.length = c.S.length
  | _, _ => true

/-- **What the names of the circuit are.**  No qubit goes in or comes out twice.  `first` bits go in: each one has a number of its own, and
these are the numbers before those of the measurements (new). -/
def Program.names (p : Program n) (names : List (ℕ × String)) (inputs outputs : List String) (first : ℕ := 0) : Bool :=
  p.known = first ∧ (p.inputs.flatMap (·.bits)).length = first ∧
    ((List.range first).all fun i => (p.inputs.flatMap (·.bits)).any fun | .sum m => m = 2 ^ i | _ => false) ∧
    p.inputs.map (·.text p.inputs names) = inputs ∧ p.outputs.map (·.text p.outputs names) = outputs ∧
    p.inputs.all (·.fits p.inputs) ∧ p.outputs.all (·.fits p.outputs) ∧
    (p.inputs.flatMap (·.qubits)).Nodup ∧ (p.outputs.flatMap (·.qubits)).Nodup

/-! ## Examples -/
section
def example1 : Circuit 3 :=
  prepare 1 ;; (prepare 2 ;; H 2 ;; .skip) ;; CX 1 0 ;; .meas ⟨2, 1, 6⟩ ;; .meas ⟨3, 2, 2⟩ ;;
  fix (.xor (.back 0) (.back 1)) ⟨1, 5, 4⟩ ;;
  .ite (.and (.not (.back 0)) (.or (.back 1) (.back 0))) (.meas ⟨0, 0, 1⟩ ;; .skip) (S_DAG 0 ;; SWAP 2 0 ;; .skip) ;;
  fix (.back 0) ⟨0, 1, 0⟩ ;; discard (.back 0) ;; .skip
#guard example1.reads [(2, "a"), (3, "b"), (4, "c")] [
  "R 1", "R 2", "H 2", "CX 1 0", "a = MPP !X0*Z1*Z2", "b = MY !1", "IF b ^ a {", "    X 0", "    Y 2", "}",
  "IF !b & (a | b) {", "    c = M 0", "} ELSE {", "    S_DAG 0", "    SWAP 2 0", "    LET c = 0", "}",
  "IF c {", "    X 0", "}", "IF c {", "    DISCARD IF 1", "}"]
#guard !example1.reads [(2, "a"), (3, "a"), (4, "c")] (example1.lines [(2, "a"), (3, "a"), (4, "c")] 0)
/-- What a program has measured and corrected is no `R`: the result has a name. -/
def example2 : Circuit 1 := prepare 0
#guard example2.reads [(0, "a")] ["a = M 0", "IF a {", "    X 0", "}"]
def example3 : Program 3 where
  circuit := example1
  inputs := [{ name := "p", qubits := [0, 1, 2] }]
  outputs := [{ name := "q", qubits := [2, 0] }, { name := "s", bits := [.sum 4, .xor (.sum 24) (.not (.sum 4))] }, { name := "r", qubits := [1] }]
#guard example3.names [(2, "a"), (3, "b"), (4, "c")] ["p = 0, 1, 2"] ["q = 2, 0", "s = a, b ^ c ^ !a", "r = 1"]
/-- Blocks: their checks are 1, or `(−1)^s[i]`, or not known.  `s` needs one bit for each check. -/
def pair : Rows := { name := "Pair", k := 2, S := [⟨0, 0, 3⟩], X := [⟨0, 3, 0⟩], Z := [⟨0, 0, 1⟩] }
def example4 (bits : List Cond) : Program 6 where
  circuit := .meas ⟨0, 0, 3⟩
  inputs := [{ name := "a", qubits := [0, 1], code := some pair, signs := .any }, { name := "b", qubits := [2, 3], code := some pair }]
  outputs := [{ name := "a", qubits := [0, 1], code := some pair, signs := .bits 1 }, { name := "s", bits }]
#guard (example4 [.sum 1]).names [(0, "m")] ["a : Pair[?] = 0, 1", "b : Pair = 2, 3"] ["a : Pair[s] = 0, 1", "s = m"]
#guard !(example4 []).names [(0, "m")] ["a : Pair[?] = 0, 1", "b : Pair = 2, 3"] ["a : Pair[s] = 0, 1", "s = "]
/-- Two bits go in, and the measurement gets the number 2. -/
def example5 : Program 3 where
  circuit := .ite (.sum 1) (.meas ⟨0, 0, 1⟩ ;; .skip) .skip ;; .skip
  inputs := [{ name := "q", qubits := [0, 1, 2], code := some { pair with k := 3, S := [⟨0, 0, 3⟩, ⟨0, 0, 6⟩], X := [], Z := [] }, signs := .bits 1 },
    { name := "s", bits := [.sum 1, .sum 2] }]
  outputs := [{ name := "m", bits := [.xor (.sum 4) (.sum 2)] }]
  known := 2
#guard example5.circuit.reads [(0, "s[0]"), (1, "s[1]"), (2, "x")] ["IF s[0] {", "    x = M 0", "} ELSE {", "    LET x = 0", "}"] 2
#guard example5.names [(0, "s[0]"), (1, "s[1]"), (2, "x")] ["q : Pair[s] = 0, 1, 2", "s = s[0], s[1]"] ["m = x ^ s[1]"] 2
#guard !example5.names [(0, "s[0]"), (1, "s[1]"), (2, "x")] ["q : Pair[s] = 0, 1, 2", "s = s[0], s[1]"] ["m = x ^ s[1]"]
#guard !{ example5 with known := 3 }.names [(0, "s[0]"), (1, "s[1]"), (2, "x")] ["q : Pair[s] = 0, 1, 2", "s = s[0], s[1]"] ["m = x ^ s[1]"] 3
/-- A table with two rows.  Its number of columns stands with its name, and so in every line. -/
def example6 (columns : ℕ) : Program 1 where
  circuit := .skip
  inputs := [{ name := "t", bits := [.sum 1, .sum 2, .sum 4, .sum 8, .sum 16, .sum 32], columns }]
  outputs := []
  known := 6
#guard (example6 3).says [(.sign (.is (.part 0 5)), .one), (.sign (.is (.part 0 1)), .one)] = ["(−1)^t[1, 2] ↦ 1", "(−1)^t[0, 1] ↦ 1"]
#guard (example6 0).says [(.sign (.is (.part 0 5)), .one)] = ["(−1)^t[5] ↦ 1"]
#guard (example6 3).names (names := (List.range 6).map fun i => (i, s!"t{i}")) ["t (3 columns) = t0, t1, t2, t3, t4, t5"] [] 6
#guard !(example6 2).names (names := (List.range 6).map fun i => (i, s!"t{i}")) ["t (3 columns) = t0, t1, t2, t3, t4, t5"] [] 6
-- One bit cannot have two names.
#guard !{ example5 with inputs := [{ name := "s", bits := [.sum 1] }, { name := "t", bits := [.sum 1] }] }.names
  [(0, "s"), (2, "x")] ["s = s", "t = s"] ["m = x ^ ?"] 2
#guard example3.says [
  (.neg (.on [.X, .I, .Z] [.all 0]), .mul (.mul (.sign (.is (.part 1 0))) (.on [.X, .Y] [.part 0 1, .all 2])) (.neg (.on [.Z] [.part 0 0]))),
  (.one, .mul (.sign (.and (.and (.is (.part 1 0)) (.xor (.is (.part 1 1)) (.const true))) (.not (.eq (.is (.part 1 0)) (.const false)))))
    (.neg (.mul (.one) (.on [.X] [.part 0 0]))))] =
  ["−XIZ(p) ↦ (−1)^s[0]·XY(q[1], r)·−Z(q[0])", "1 ↦ (−1)^(s[0] ∧ (s[1] ⊕ 1) ∧ ¬(s[0] = 0))·−(1·X(q[0]))"]
#guard (Listed.mk [.on [.X, .Z] [.all 0], .mul (.on [.X] [.part 0 1]) (.neg (.on [.Z] [.part 0 0]))] [.one] []).says 2 =
  [["XZ", "X[1]·−Z[0]"], ["1"], []]
end
end LogicalQ
