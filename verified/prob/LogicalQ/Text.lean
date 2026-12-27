import LogicalQ.Gates
/-!
# The text of a circuit

`Circuit.lines` prints a circuit in the language of Stim, with names for results and with decisions.  Lean compares these lines with
the circuit that people get.  So nobody has to trust the program that wrote it, but this page.  It has to be read.

A `?` stands for something that has no text.  No circuit that people get has one, so it is refused.
-/
namespace LogicalQ
open Circuit
variable {n : ℕ}

/-- A condition, where `first` results are there, and the sign between its parts.  Parentheses stand only between different signs. -/
def Cond.text (name : ℕ → String) (first : ℕ) : Cond → String × String
  | sum m => (if m = 0 then "0" else "?", "")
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

/-- **The circuit that people get.**  Two results never have the same name. -/
def Circuit.reads (c : Circuit n) (names : List (ℕ × String)) (lines : List String) : Bool :=
  (names.map (·.2)).Nodup ∧ c.lines names 0 = lines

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
end
end LogicalQ
