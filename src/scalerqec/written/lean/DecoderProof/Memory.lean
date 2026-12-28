import DecoderProof.Meant
import DecoderProof.Notation
/-!
# The text of a decoder that has its tables in the memory

Such a decoder is written with names for the variables of DecoderIR and for words of its memory, and in parts.  Here is its tree, node
by node, and two functions, as in `Meant.lean`:

* `Decoder.text` prints it.  The file about a decoder compares this with the text that people read.
* `Decoder.program` is what the text means: a program in DecoderIR, whose meaning is in `IR.lean`.
-/
namespace DecoderProof.IR.Memory

open Notation
open Named.Meant (block chains)

/-! ## Trees -/

mutual
inductive Value where
  | number (n : Nat)
  /-- `mem[a]` -/
  | word (a : Value)
  | binary (sign : String) (a b : Value)
  /-- A name, or a part with what is given to it: `x`, `f(a, b)` -/
  | call (f : String) (given : Given)
/-- Statements, one after the other. -/
inductive Steps where
  | done
  /-- `to ← v` -/
  | assign (to v : Value) (next : Steps)
  | require (c : Value) (next : Steps)
  | choice (c : Value) (yes no next : Steps)
  /-- `while c { … }` -/
  | repeat (c : Value) (body next : Steps)
  /-- `for i ← first down to 1 { … }` -/
  | count (i first : Value) (body next : Steps)
  /-- A part, with what is given to it: `p`, `p(a, { … })` -/
  | call (p : String) (given : Given) (next : Steps)
/-- What is given to a part: values, and statements in braces. -/
inductive Given where
  | none
  | value (v : Value) (next : Given)
  | steps (p : Steps) (next : Given)
end

/-- The name of a variable, a word, a number, a parameter, or a part. -/
def Value.name (x : String) : Value := .call x .none

/-- `def f(x, y) ≔ …`: a value, or statements in braces. -/
structure Part where
  name : String
  parameters : List String
  body : Value ⊕ Steps

structure Decoder where
  name : String
  /-- `Graph₂`: each edge has at most two detectors.  This says which graph the library makes for a circuit, and nothing is proved with it. -/
  pairs : Bool
  /-- `names x = x3, … ;` for variables, `words size = 0, … ;` for `mem[0]`, …, and `numbers all = 7, … ;` -/
  names : List (String × List (String × Nat))
  /-- `sandbox low = 9, turns = 6, room = 8 ;`: the number of turns has the words 6 and 7. -/
  sandbox : Option (Nat × Nat × Nat)
  parts : List Part
  promises : List Named.Meant.Promise
  body : Steps
  answer : Value

/-! ## The text -/

def number (n : Nat) : String := (Named.Meant.Value.number n).text

/-- What stands after a name: nothing, or parentheses. -/
def inside (given : List String) : String := if given.isEmpty then "" else "(" ++ ", ".intercalate given ++ ")"

mutual
def Value.text : Value → String
  | .number n => number n
  | .word a => s!"mem[{a.text}]"
  | .binary sign a b =>
    let left := match a with
      | .binary s _ _ => Named.Meant.braced (!(s == sign && chains.contains sign)) a.text
      | _ => a.text
    let right := match b with | .binary .. => s!"({b.text})" | _ => b.text
    let space := if sign = "·" then "" else " "
    left ++ space ++ sign ++ space ++ right
  | .call f given => f ++ inside given.texts
def Steps.texts : Steps → List String
  | .done => []
  | .assign to v next => s!"{to.text} ← {v.text}" :: next.texts
  | .require c next => s!"require {c.text}" :: next.texts
  | .choice c yes no next =>
    let other := match no with | .done => "" | _ => " else " ++ block no.texts
    s!"if {c.text} {block yes.texts}{other}" :: next.texts
  | .repeat c body next => s!"while {c.text} {block body.texts}" :: next.texts
  | .count i first body next => s!"for {i.text} ← {first.text} down to 1 {block body.texts}" :: next.texts
  | .call p given next => (p ++ inside given.texts) :: next.texts
def Given.texts : Given → List String
  | .none => []
  | .value v next => v.text :: next.texts
  | .steps p next => block p.texts :: next.texts
end

def Part.text (p : Part) : String :=
  s!"def {p.name}{inside p.parameters} ≔ " ++ match p.body with | .inl v => v.text | .inr p => block p.texts

/-- The whole text. -/
def Decoder.text (d : Decoder) : String :=
  let names := d.names.map fun (kind, names) =>
    let x := if kind = "names" then "x" else ""
    s!"{kind} {", ".intercalate (names.map fun (name, n) => s!"{name} = {x}{number n}")} ;"
  let box := match d.sandbox with
    | some (low, turns, room) => [s!"sandbox low = {low}, turns = {turns}, room = {room} ;"]
    | none => []
  let spec := Named.Meant.specified s!"decoder {d.name} (g : Graph{if d.pairs then "₂" else ""}, s : Syndrome, mem : Memory)"
    (d.promises.map (·.text "g" "s"))
  let whole := s!"{spec} ≔ {block (d.body.texts ++ [s!"return {d.answer.text}"])}"
  "\n\n".intercalate ("\n".intercalate (names ++ box) :: d.parts.map (·.text) ++ [whole])

/-! ## What it means -/

abbrev Names := List (String × (Exp ⊕ Stmt))

/-- The parts so far, and what each of them makes of what is given to it. -/
abbrev Parts := List (String × (List (Exp ⊕ Stmt) → Option (Exp ⊕ Stmt)))

/-- What a name stands for.  A parameter hides everything else with its name. -/
def meaning (parts : Parts) (names : Names) (x : String) (given : List (Exp ⊕ Stmt)) : Option (Exp ⊕ Stmt) :=
  match names.lookup x, given with
  | some found, [] => some found
  | some _, _ => none
  | none, _ => do (← parts.lookup x) given

def operation (sign : String) (a b : Exp) : Option Exp := match sign with
  | "=" => some (a.same b)
  | "≠" => some (a.other b)
  | "<" => some (a <' b)
  | "≤" => some (a.most b)
  | ">" => some (a.more b)
  | "≥" => some (a.least b)
  | "<±" => some (a <± b)
  | "≤±" => some (a.most' b)
  | ">±" => some (a.more' b)
  | "≥±" => some (a.least' b)
  | _ => (Named.Meant.operation sign).map (.op · a b)

/-- Only a variable or a word in the memory can get a value. -/
def isPlace : Exp → Bool
  | .var _ | .at _ => true
  | _ => false

def together : List Stmt → Stmt
  | [] => .skip
  | [p] => p
  | p :: q => p ;; together q

mutual
def Value.exp (parts : Parts) (names : Names) : Value → Option Exp
  | .number n => some (.num n)
  | .word a => do return .at (← a.exp parts names)
  | .binary sign a b => do operation sign (← a.exp parts names) (← b.exp parts names)
  | .call f given => do
    let .inl e ← meaning parts names f (← given.each parts names) | none
    return e
def Steps.each (parts : Parts) (names : Names) : Steps → Option (List Stmt)
  | .done => some []
  | .assign to v next => do
    let to ← to.exp parts names
    guard (isPlace to)
    return (to ::= (← v.exp parts names)) :: (← next.each parts names)
  | .require c next => do return .check (← c.exp parts names) :: (← next.each parts names)
  | .choice c yes no next => do
    return .ite (← c.exp parts names) (together (← yes.each parts names)) (together (← no.each parts names)) :: (← next.each parts names)
  | .repeat c body next => do return .loop (← c.exp parts names) (together (← body.each parts names)) :: (← next.each parts names)
  | .count i first body next => do
    let i ← i.exp parts names
    guard (isPlace i)
    return Notation.each i (← first.exp parts names) (together (← body.each parts names)) :: (← next.each parts names)
  | .call p given next => do
    let .inr p ← meaning parts names p (← given.each parts names) | none
    return p :: (← next.each parts names)
def Given.each (parts : Parts) (names : Names) : Given → Option (List (Exp ⊕ Stmt))
  | .none => some []
  | .value v next => do
    return .inl (← v.exp parts names) :: (← next.each parts names)
  | .steps p next => do return .inr (together (← p.each parts names)) :: (← next.each parts names)
end

/-- A part.  A call copies it, and gives each parameter its value. -/
def Part.with (parts : Parts) (names : Names) (p : Part) (given : List (Exp ⊕ Stmt)) : Option (Exp ⊕ Stmt) := do
  guard (p.parameters.length = given.length)
  let names := p.parameters.zip given ++ names
  match p.body with
  | .inl v => return .inl (← v.exp parts names)
  | .inr p => return .inr (together (← p.each parts names))

/-- What stands before the parts. -/
def Decoder.all (d : Decoder) : Option Names := do
  let each ← d.names.mapM fun (kind, names) => match kind with
    | "names" => some (names.map fun (x, n) => (x, .inl (.var n)))
    | "words" => some (names.map fun (x, n) => (x, .inl (.at (.num n))))
    | "numbers" => some (names.map fun (x, n) => (x, .inl (.num n)))
    | _ => none
  return each.flatten

/-- The program that the text means.  The answer is the variable 15.  No two names or parts may have the same name. -/
def Decoder.program (d : Decoder) : Option Stmt := do
  let names ← d.all
  guard (names.map (·.1) ++ d.parts.map (·.name)).Nodup
  let parts : Parts := d.parts.foldl (fun parts p => (p.name, p.with parts names) :: parts) []
  let answer ← d.answer.exp parts names
  let last := if answer = .var 15 then [] else [.var 15 ::= answer]
  let p := together ((← d.body.each parts names) ++ last)
  return match d.sandbox with
  | some (low, turns, room) => p.sandbox low turns room
  | none => p

end DecoderProof.IR.Memory
