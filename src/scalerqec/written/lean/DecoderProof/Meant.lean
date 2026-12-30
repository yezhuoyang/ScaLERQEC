import DecoderProof.Named
/-!
# The text of a decoder

A decoder is written by people as a text.  Here is its tree, node by node, and two functions:

* `Decoder.text` prints it.  The file about a decoder compares this with the text that people read.
* `Decoder.named` is what the text means: a program with names, whose meaning is in `Named.lean`.

So nobody has to trust the reader of texts or the compiler in Python.  What a person has to read is this file.
-/
namespace DecoderProof.IR.Named

/-- Statements one after the other. -/
def Cmd.block : List Cmd → Cmd
  | [] => .skip
  | [p] => p
  | p :: q => .seq p (block q)

/-- The statements of a program, without the marks on the checks that can be left out. -/
def Cmd.list : Cmd → List Cmd
  | .skip => []
  | .seq p q => p.list ++ q.list
  | .known c => [.check c]
  | .ite c p q => [.ite c (.block p.list) (.block q.list)]
  | .loop c p => [.loop c (.block p.list)]
  | .each place last x near i p => [.each place last x near i (.block p.list)]
  | p => [p]

def Cmd.plain (p : Cmd) : Cmd := .block p.list

private theorem wlp_append {B : Board} {sure : Bool} {l l' : List Cmd} {Q : State → Prop} :
    wlp B sure (.block (l ++ l')) Q = wlp B sure (.block l) (wlp B sure (.block l') Q) := by
  induction l with
  | nil => rfl
  | cons p l ih =>
    cases l with
    | nil => cases l' <;> rfl
    | cons q l => exact congrArg (wlp B sure p) ih

/-- This changes nothing: `Compiles` has the proof that each check with a mark succeeds. -/
theorem wlp_plain {B : Board} {p : Cmd} {Q : State → Prop} : wlp B false p.plain Q = wlp B false p Q := by
  unfold Cmd.plain
  induction p generalizing Q with
  | seq p q hp hq => rw [Cmd.list, wlp_append, hq, hp]; rfl
  | ite c p q hp hq => funext σ; simp only [Cmd.list, Cmd.block, wlp, hp, hq]
  | loop c p hp => funext σ; simp only [Cmd.list, Cmd.block, wlp, hp]
  | each y z x near i p hp => funext σ; simp only [Cmd.list, Cmd.block, wlp, hp]
  | known c => funext σ; simp [Cmd.list, Cmd.block, wlp]
  | _ => rfl

namespace Meant

/-! ## Trees -/

/-- A value, or a formula after `invariant`. -/
inductive Value where
  | number (n : Nat)
  | name (x : String)
  /-- `a[i]` -/
  | item (a : String) (i : Value)
  /-- `a[r, i]`, the entry `r·m + i` of an array with rows of `m` entries -/
  | cell (a : String) (r i : Value)
  /-- `g.edges` -/
  | field (g what : String)
  /-- `g.weight[i]` -/
  | entry (g what : String) (i : Value)
  | power (a : Value) (n : Nat)
  /-- `¬ a` -/
  | no (a : Value)
  | binary (sign : String) (a b : Value)
  | old (a : Value)
  /-- `∀ first ≤ x < last, a`, and the same with `∃`, `Σ` and `⊕` -/
  | big (sign x : String) (first last a : Value)
  /-- `∀ x ∈ l, a` -/
  | among (sign x : String) (l a : Value)
  /-- `|a|`: how many edges are in a set, or numbers in a list -/
  | size (a : Value)
  /-- `weight(T)` -/
  | weight (a : Value)
  /-- `∂T`: the detectors that fire if just the edges in `T` have happened -/
  | flipped (a : Value)
  /-- `∅` -/
  | nothing
  /-- `{a, b}` is `.with a (.with b .nothing)` -/
  | with (a rest : Value)
deriving DecidableEq, Repr

/-- Statements, one after the other. -/
inductive Steps where
  | done
  /-- `array a[n]`, `bits a[n]` -/
  | array (ghost : Bool) (kind a : String) (n : Value) (next : Steps)
  /-- `to ← v` -/
  | assign (ghost : Bool) (to v : Value) (next : Steps)
  /-- `to ← f(…)`, or only `f(…)` -/
  | call (to : Option Value) (f : String) (given : List Value) (next : Steps)
  | require (c : Value) (next : Steps)
  | choice (c : Value) (yes no next : Steps)
  /-- `while c max n invariant … { … }` -/
  | repeat (c n : Value) (facts : List Value) (body next : Steps)
  /-- `for first ≤ x < last max n invariant … { … }` -/
  | count (x : String) (first last : Value) (n : Option Value) (facts : List Value) (body next : Steps)
  /-- `for x ∈ l invariant … { … }` -/
  | each (x : String) (l : Value) (facts : List Value) (body next : Steps)
deriving Repr

/-- `def f(x, y) ≔ { … ; return v }` -/
structure Part where
  name : String
  parameters : List String
  body : Steps
  answer : Value

/-- A promise, such as `total` or `∀ T, |T| ≤ 1: { s = ∂T } ↦ { c = L(T) }`.  This one has the name `corrects`, the name `T` and the condition. -/
structure Promise where
  assumed : Bool
  name : String
  number : Option Value
  set : Option String := none

structure Decoder where
  name : String
  graph : String
  detected : String
  /-- `Graph₂`: each edge has at most two detectors.  This says which graph the library makes for a circuit, and nothing is proved with it. -/
  pairs : Bool
  promises : List Promise
  parts : List Part
  body : Steps
  answer : Value

/-! ## The text -/

def comparisons : List String := ["<", "≤", ">", "≥", "=", "≠", "<±", "≤±", ">±", "≥±"]

/-- How strongly a sign binds. -/
def level (sign : String) : Nat :=
  if sign = "→" then 1 else if sign = "∨" then 2 else if sign = "∧" then 3 else if comparisons.contains sign then 5 else if sign = "^" then 7 else 6

/-- `a + b + c` has no parentheses. -/
def chains : List String := ["+", "·", "&", "|", "⊕", "∧", "∨"]

def braced (yes : Bool) (s : String) : String := if yes then s!"({s})" else s

def raised (n : Nat) : String := String.join ((toString n).toList.map fun c => "⁰¹²³⁴⁵⁶⁷⁸⁹".toList.getD (c.toNat - 48) ' ' |>.toString)

/-- The text of a value.  It has to bind as strongly as `l`, and `last` says that nothing follows it. -/
def Value.text (l : Nat := 0) (last : Bool := true) : Value → String
  | .number n => if n < 2 ^ 24 then toString n else "0x" ++ String.ofList (Nat.toDigits 16 n)
  | .name x => x
  | .item a i => s!"{a}[{i.text}]"
  | .cell a r i => s!"{a}[{r.text}, {i.text}]"
  | .field g what => s!"{g}.{what}"
  | .entry g what i => s!"{g}.{what}[{i.text}]"
  | .power a n => (match a with | .power .. => s!"({a.text})" | _ => a.text 9 false) ++ raised n
  | .no a => braced (4 < l) s!"¬ {a.text 9 false}"
  | .binary "min" a b => s!"min({a.text}, {b.text})"
  | .binary sign a b =>
    let own := level sign
    let again := match a with | .binary s _ _ => s == sign && chains.contains sign | _ => false
    let space := if sign = "·" ∨ sign = "^" then "" else " "
    braced (own < l) (a.text (if again then own else own + 1) false ++ space ++ sign ++ space ++
      b.text (if sign = "→" then own else own + 1) (last || own < l))
  | .old a => s!"old({a.text})"
  | .big sign x first last' a =>
    let start := if first = .number 0 then "" else s!"{first.text 6 false} ≤ "
    range sign s!"{start}{x} < {last'.text 6 false}" (a.text (inside sign))
  | .among sign x t a => range sign s!"{x} ∈ {t.text}" (a.text (inside sign))
  | .size a => s!"|{a.text}|"
  | .weight a => s!"weight({a.text})"
  | .flipped a => s!"∂{a.text 9 false}"
  | .nothing => "∅"
  | .with a rest => "{" ++ a.text ++ (if rest = .nothing then "}" else ", " ++ String.ofList (rest.text.toList.drop 1))
where
  inside (sign : String) : Nat := if sign = "∀" ∨ sign = "∃" then 0 else 6
  range (sign over a : String) : String :=
    braced (!(last && decide (l ≤ if sign = "∀" ∨ sign = "∃" then 4 else 6))) s!"{sign} {over}, {a}"

def lines (s : String) : List String := s.splitOn "\n"

/-- A block.  One short statement stands in the same line. -/
def block (texts : List String) : String :=
  match texts with
  | [] => "{ }"
  | [s] => if (lines s).length = 1 ∧ s.length ≤ 60 then "{ " ++ s ++ " }" else long
  | _ => long
where
  long := "{\n" ++ "\n".intercalate ((lines (" ;\n".intercalate texts)).map ("  " ++ ·)) ++ "\n}"

/-- A loop with its invariants. -/
def loop (head : String) (facts : List Value) (body : String) : String :=
  let facts := facts.map fun f => s!"invariant {f.text}"
  let line := " ".intercalate (head :: facts ++ [body])
  if facts.isEmpty ∨ ((lines line).length = 1 ∧ line.length ≤ 90) then line else "\n    ".intercalate (head :: facts) ++ " " ++ body

def Steps.texts : Steps → List String
  | .done => []
  | .array ghost kind a n next => s!"{of ghost}{kind} {a}[{n.text}]" :: next.texts
  | .assign ghost to v next => s!"{of ghost}{to.text} ← {v.text}" :: next.texts
  | .call to f given next =>
    let to := match to with | some x => s!"{x.text} ← " | none => ""
    s!"{to}{f}({", ".intercalate (given.map (·.text))})" :: next.texts
  | .require c next => s!"require {c.text}" :: next.texts
  | .choice c yes no next =>
    let other := match no with
      | .done => ""
      | .choice _ _ _ .done => " else " ++ String.join no.texts
      | _ => " else " ++ block no.texts
    s!"if {c.text} {block yes.texts}{other}" :: next.texts
  | .repeat c n facts body next => loop s!"while {c.text} max {n.text}" facts (block body.texts) :: next.texts
  | .count x first last n facts body next =>
    let start := if first = .number 0 then "" else s!"{first.text 6 false} ≤ "
    let most := match n with | some n => s!" max {n.text}" | none => ""
    loop s!"for {start}{x} < {last.text 6 false}{most}" facts (block body.texts) :: next.texts
  | .each x l facts body next => loop s!"for {x} ∈ {l.text}" facts (block body.texts) :: next.texts
where of (ghost : Bool) : String := if ghost then "ghost " else ""

def whole (body : Steps) (answer : Value) : String := block (body.texts ++ [s!"return {answer.text}"])

/-- A promise, where `g` is the name of the graph and `s` the one of the syndrome. -/
def Promise.text (g s : String) (p : Promise) : String :=
  (if p.assumed then "assume " else "") ++ match p.name, p.number, p.set with
    | "steps", some n, _ => s!"steps ≤ {n.text}"
    | "corrects", some n, some t => s!"∀ {t}, {n.text}: \{ {s} = ∂{t} } ↦ \{ c = L({t}) }"
    | "answers", some n, some t => s!"∀ {t}, {n.text}: \{ {s} = ∂{t} } ↦ \{ c ≠ ⊥ }"
    | "explains", _, _ => some' "}"
    | "lightest", _, _ => some' s!"{least} }"
    | "within", some n, _ => some' s!"{least} + {n.text} }"
    | "fewest", _, _ => some' s!"∧ ∀ T, ∂T = {s} → |C| ≤ |T| }"
    | "first", _, _ => some' s!"∧ ∀ T, ∂T = {s} → |C| < |T| ∨ (|C| = |T| ∧ C ≼ T) }"
    | "lowest", _, _ => some' s!"∧ ∀ T, ∂T = {s} → ∀ e ∈ C, ∃ i ∈ T, {g}.weight[e] ≤ {g}.weight[i] }"
    | "likeliest", some n, _ => s!"\{ any {s} } ↦ \{ c = ⊥ ∨ ∀ o, ℙ[∂T = {s} ∧ L(T) = o] ≤ ℙ[∂T = {s} ∧ L(T) = c] + {n.text}/2³⁰ }"
    | "two_passes", _, _ => s!"\{ any {s} } ↦ \{ c = ⊥ ∨ ∃ C₁ C₂, ∂C₁ = {s} ∧ ∂C₂ = {s} ∧ c = L(C₂) ∧ " ++
        s!"∀ T, ∂T = {s} → weight(C₁) ≤ weight(T) ∧ weight(C₂ | C₁) ≤ weight(T | C₁) }"
    | name, _, _ => name
where
  some' (rest : String) : String := s!"\{ any {s} } ↦ \{ c = ⊥ ∨ ∃ C, ∂C = {s} ∧ c = L(C) {rest}"
  least : String := s!"∧ ∀ T, ∂T = {s} → weight(C) ≤ weight(T)"

/-- The first line of a decoder with its promises.  Each has a line of its own if they do not fit. -/
def specified (head : String) (promises : List String) : String :=
  let line := ", ".intercalate promises
  if promises.isEmpty then head else if (head ++ line).length < 95 then s!"{head} ⊨ {line}"
  else s!"{head}\n    ⊨ " ++ ",\n      ".intercalate promises

def Part.text (p : Part) : String := s!"def {p.name}({", ".intercalate p.parameters}) ≔ {whole p.body p.answer}"

/-- The whole text. -/
def Decoder.text (d : Decoder) : String :=
  let head := s!"decoder {d.name} ({d.graph} : Graph{if d.pairs then "₂" else ""}, {d.detected} : Syndrome)"
  let spec := specified head (d.promises.map (·.text d.graph d.detected))
  "\n\n".intercalate (d.parts.map (·.text) ++ [s!"{spec} ≔ {whole d.body d.answer}"])

/-! ## What it means -/

/-- What a name stands for. -/
inductive Meaning where
  | graph
  /-- A variable, and perhaps a number that it is always below. -/
  | var (x : Nat) (below : Option Size)
  /-- An array with so many entries, which are words or bits.  It can have rows, and then each of them has `width` entries. -/
  | array (bits : Bool) (a : Nat) (n : Size) (width : Option Size)

abbrev Names := List (String × Meaning)

/-- The arrays up to here, and the next numbers for a variable and for the array of a ghost. -/
structure Numbers where
  arrays : List (Bool × Size)
  next : Nat
  ghost : Nat

abbrev M := StateT Numbers Option

def fresh : M Nat := modifyGet fun s => (s.next, { s with next := s.next + 1 })

/-- A value of the program: `before` has to be done first. -/
structure Got where
  exp : Val
  before : List Cmd := []
  /-- It is 0 or 1. -/
  truth : Bool := false
  /-- It depends only on the graph. -/
  size : Option Size := none
  below : Option Size := none

/-- A number is a word if it is one, and otherwise it stands in the memory. -/
def known (n : Size) : Val :=
  match n with
  | .num k => if k < 2 ^ 32 then .num k else .size n
  | _ => .size n

def ofSize (n : Size) : Got := { exp := known n, size := some n }

def Got.simple (v : Got) : Bool := match v.exp with | .var _ | .num _ => true | _ => false

/-- The place `v` in an array with `n` entries.  Without an entry there, the program ends without an answer. -/
def place (n : Size) (v : Got) : M Got := do
  let sure := v.below = some n || match v.size, n with | some (.num k), .num m => decide (k < m) | _, _ => false
  if sure then return v
  let v ← if v.simple then pure v else do let x ← fresh; pure { exp := .var x, before := v.before ++ [.set x v.exp] }
  return { exp := v.exp, before := v.before ++ [.check (.op .ltu v.exp (known n))] }

/-- 1 if the value is not zero. -/
def truth (v : Got) : Got := if v.truth then v else { exp := .op .ltu (.num 0) v.exp, before := v.before, truth := true }

/-- `a ∧ b` and `a ∨ b`.  If something has to be done for `b`, it is only done if `b` matters. -/
def both (and : Bool) (a b : Got) : M Got := do
  let a := truth a
  let b := truth b
  if b.before.isEmpty then return { exp := .op (if and then .and else .or) a.exp b.exp, before := a.before, truth := true }
  let x ← fresh
  let right := Cmd.block (b.before ++ [.set x b.exp])
  let choice := if and then .ite (.var x) right .skip else .ite (.var x) .skip right
  return { exp := .var x, before := a.before ++ [.set x a.exp, choice], truth := true }

/-- `a < b` and the others.  With `±` the words are numbers with a sign. -/
def compared (sign : String) (a b : Val) : Option Val :=
  let same := if b = .num 0 then a else .op .xor a b
  let less (o : Op) (sign : String) : Option Val := match sign with
    | "<" => some (.op o a b)
    | ">" => some (.op o b a)
    | "≤" => some (.op .xor (.op o b a) (.num 1))
    | "≥" => some (.op .xor (.op o a b) (.num 1))
    | _ => none
  match sign with
  | "=" => some (.op .ltu same (.num 1))
  | "≠" => some (.op .ltu (.num 0) same)
  | "<±" => less .lt "<"
  | ">±" => less .lt ">"
  | "≤±" => less .lt "≤"
  | "≥±" => less .lt "≥"
  | _ => less .ltu sign

def operation (sign : String) : Option Op := match sign with
  | "+" => some .add | "−" => some .sub | "·" => some .mul
  | "&" => some .and | "|" => some .or | "⊕" => some .xor
  | "<<" => some .sll | ">>" => some .srl | ">>±" => some .sra
  | _ => none

/-- `+`, `−`, `·` and `^` for what is known before the program starts.  `n × m` is a product, too: it says that an array has rows. -/
def fixed (sign : String) (a b : Size) : Option Got := match if sign = "×" then "·" else sign, a, b with
  | "+", .num a, .num b => some (number (a + b))
  | "·", .num a, .num b => some (number (a * b))
  | "−", .num a, .num b =>
    some (if b ≤ a then number (a - b) else { exp := .num (((a : Int) - b) % 2 ^ 32).toNat })
  | "+", a, b => some (ofSize (.add a b))
  | "^", .num a, .num b => some (ofSize (.num (a ^ b)))
  | "·", a, b => some (ofSize (.mul a b))
  | "−", a, b => some (ofSize (.sub a b))
  | "^", a, b => some (ofSize (.pow a b))
  | _, _, _ => none
where number (n : Nat) : Got := { exp := .num (n % 2 ^ 32), truth := n < 2, size := some (.num n) }

def joined (sign : String) (a b : Got) : M Got := do
  let before := a.before ++ b.before
  if sign = "∧" ∨ sign = "∨" then both (sign = "∧") a b
  else if comparisons.contains sign then return { exp := ← compared sign a.exp b.exp, before, truth := true }
  else match (do fixed sign (← a.size) (← b.size)) with
    | some n => return { n with before }
    | none => return { exp := .op (← operation sign) a.exp b.exp, before, truth := a.truth && b.truth && ["&", "|", "⊕"].contains sign }

/-- The place of `a[r, i]`. -/
def inRow (n : Size) (width : Option Size) (r i : Got) : M Got := do
  place n (← joined "+" (← joined "·" r (ofSize (← width))) i)

def property (what : String) : Option Size := match what with
  | "edges" => some .edges | "detectors" => some .detectors | "observables" => some .observables
  | _ => none

/-- What a value means.  `old`, `∀` and the others are only for formulas, which are for the proof and for the promises. -/
def Value.got (names : Names) : Value → M Got
  | .number n => return { exp := .num n, truth := n < 2, size := some (.num n) }
  | .name x => do
    let some (.var x below) := names.lookup x | failure
    return { exp := .var x, below }
  | .item a i => do
    let some (.array bits a n _) := names.lookup a | failure
    let i ← place n (← i.got names)
    return { exp := if bits then .bit a i.exp else .word a i.exp, before := i.before, truth := bits }
  | .cell a r i => do
    let some (.array bits a n width) := names.lookup a | failure
    let r ← r.got names
    let i ← inRow n width r (← i.got names)
    return { exp := if bits then .bit a i.exp else .word a i.exp, before := i.before, truth := bits }
  | .field g what => do
    let some .graph := names.lookup g | failure
    return ofSize (← property what)
  | .entry g what i => do
    let some .graph := names.lookup g | failure
    let i ← place .edges (← i.got names)
    match what with
    | "weight" | "chance" => return { exp := .weight i.exp, before := i.before }
    | "flips" => return { exp := .flips i.exp, before := i.before }
    | _ => failure
  | .power a n => do
    match (← a.got names).size with
    | some (.num a) => return ofSize (.num (a ^ n))
    | some a => return ofSize (.pow a (.num n))
    | none => failure
  | .no a => do
    let a ← a.got names
    return { exp := .op .ltu a.exp (.num 1), before := a.before, truth := true }
  | .binary sign a b => do
    let a ← a.got names
    joined sign a (← b.got names)
  | .old _ | .big .. | .among .. | .size _ | .weight _ | .flipped _ | .nothing | .with .. => failure

/-- How many entries each row has, in an `array a[n × m]`. -/
def Value.width (names : Names) : Value → M (Option Size)
  | .binary "×" _ m => return (← m.got names).size
  | _ => return none

/-- How many names a formula binds.  Each of them has a number. -/
def Value.binds : Value → Nat
  | .number _ | .name _ | .field .. | .nothing => 0
  | .item _ a | .entry _ _ a | .power a _ | .no a | .old a | .size a | .weight a | .flipped a => a.binds
  | .binary _ a b | .with a b | .cell _ a b => a.binds + b.binds
  | .big _ _ a b c => a.binds + b.binds + c.binds + 1
  | .among _ _ a b => a.binds + b.binds + 1

def skip (facts : List Value) : M Unit := modify fun s => { s with next := s.next + (facts.map (·.binds)).sum }

/-- Refuse after so many turns: what is done before the loop, and in each turn. -/
def limit (n : Value) (names : Names) : M (Cmd × List Cmd) := do
  let some n := (← n.got names).size | failure
  let x ← fresh
  return (.set x (known n), [.check (.var x), .set x (.op .sub (.var x) (.num 1))])

/-- What a definition does with what is given to it, and its answer. -/
abbrev Parts := List (String × (List (Meaning ⊕ Got) → M (List Cmd × Got)))

/-- Write `v` to the place `to`, and the names after it. -/
def write (names : Names) (to : Value) (given : M (List Cmd × Got)) (ghost : Bool) : M (List Cmd × Names) := do
  let last (p : Cmd) : Cmd := if ghost then .ghost p else p
  match to with
  | .name x =>
    let (first, v) ← given
    match names.lookup x with
    | none =>
      let n ← fresh
      return (first ++ [last (.set n v.exp)], (x, .var n none) :: names)
    | some (.var n _) => return (first ++ [last (.set n v.exp)], names)
    | some _ => failure
  | .item a i =>
    let some (.array bits a n _) := names.lookup a | failure
    entry bits a (← place n (← i.got names)) last
  | .cell a r i =>
    let some (.array bits a n width) := names.lookup a | failure
    let r ← r.got names
    entry bits a (← inRow n width r (← i.got names)) last
  | _ => failure
where
  entry (bits : Bool) (a : Nat) (i : Got) (last : Cmd → Cmd) : M (List Cmd × Names) := do
    let (first, v) ← given
    let first := i.before ++ first
    if bits then
      let address ← fresh
      let old ← fresh
      return (first ++ [last (.bit address old a i.exp v.exp)], names)
    else return (first ++ [last (.word a i.exp v.exp)], names)

/-- What statements mean. -/
def Steps.got (parts : Parts) (names : Names) : Steps → M (List Cmd × Names)
  | .done => return ([], names)
  | .array ghost kind a n next => do
    let width ← n.width names
    let some n := (← n.got names).size | failure
    let bits := kind = "bits"
    let number ← modifyGet fun s =>
      if ghost then (s.ghost, { s with ghost := s.ghost + 1 }) else (s.arrays.length, { s with arrays := s.arrays ++ [(decide bits, n)] })
    next.got parts ((a, .array bits number n width) :: names)
  | .assign ghost to v next => do
    let (p, names) ← write names to (do let v ← v.got names; return (v.before, v)) ghost
    let (q, names) ← next.got parts names
    return (p ++ q, names)
  | .call to f given next => do
    let some part := parts.lookup f | failure
    let does : M (List Cmd × Got) := do
      let given ← given.mapM fun v => do
        match v with
        | .name x => match names.lookup x with
          | some (.var ..) | none => return .inr (← v.got names)
          | some whole => return .inl whole
        | _ => return .inr (← v.got names)
      let (p, v) ← part given
      return (p ++ v.before, v)
    let (p, names) ← match to with
      | some to => write names to does false
      | none => do pure ((← does).1, names)
    let (q, names) ← next.got parts names
    return (p ++ q, names)
  | .require c next => do
    let c ← c.got names
    let (q, names) ← next.got parts names
    return (c.before ++ .check c.exp :: q, names)
  | .choice c yes no next => do
    let c ← c.got names
    let (yes, _) ← yes.got parts names
    let (no, _) ← no.got parts names
    let (q, names) ← next.got parts names
    return (c.before ++ .ite c.exp (.block yes) (.block no) :: q, names)
  | .repeat c n facts body next => do
    let c ← c.got names
    skip facts
    let (body, _) ← body.got parts names
    let (first, turn) ← limit n names
    let p ← if c.before.isEmpty then pure [first, .loop c.exp (.block (turn ++ body))] else do
      let again ← fresh
      let ask := c.before ++ [.set again c.exp]
      pure (first :: ask ++ [.loop (.var again) (.block (turn ++ body ++ ask))])
    let (q, names) ← next.got parts names
    return (p ++ q, names)
  | .count x a b n facts body next => do
    let i ← fresh
    let a ← a.got names
    let b ← b.got names
    let (first, last) ← match b.size with
      | some n => pure (a.before ++ b.before, known n)
      | none => do let y ← fresh; pure (a.before ++ b.before ++ [.set y b.exp], .var y)
    let (most, turn) ← match n with
      | some n => do let (first, turn) ← limit n names; pure ([first], turn)
      | none => if a.size.isSome ∧ b.size.isSome then pure ([], []) else failure
    skip facts
    let (body, _) ← body.got parts ((x, .var i b.size) :: names)
    let step := .set i (.op .add (.var i) (.num 1))
    let p := first ++ .set i a.exp :: most ++ [.loop (.op .ltu (.var i) last) (.block (turn ++ body ++ [step]))]
    let (q, names) ← next.got parts names
    return (p ++ q, names)
  | .each x l facts body next => do
    let .entry g what i := l | failure
    let some .graph := names.lookup g | failure
    let near ← match what with | "near" => pure true | "ends" => pure false | _ => failure
    let i ← place (.rows near) (← i.got names)
    let y ← fresh
    let start ← fresh
    let last ← fresh
    skip facts
    let (body, _) ← body.got parts ((x, .var y (some (.bound near))) :: names)
    let (q, names) ← next.got parts names
    return (i.before ++ .each start last y near i.exp (.block body) :: q, names)

/-- A definition.  A call copies it, and gives each parameter its value.  Arrays and the graph have the same name for both. -/
def Part.got (parts : Parts) (p : Part) (given : List (Meaning ⊕ Got)) : M (List Cmd × Got) := do
  guard (p.parameters.length = given.length)
  let mut first := []
  let mut names : Names := []
  for (x, v) in p.parameters.zip given do
    match v with
    | .inl whole => names := (x, whole) :: names
    | .inr v =>
      let n ← fresh
      first := first ++ v.before ++ [.set n v.exp]
      names := (x, .var n none) :: names
  let (body, all) ← p.body.got parts names
  let answer ← p.answer.got all
  return (first ++ body, answer)

/-! ## The condition `φ` in `∀ T, φ: { s = ∂T } ↦ { c = L(T) }`, or with `{ c ≠ ⊥ }` -/

/-- The same numbers are in both lists.  A condition compares lists as sets. -/
def Alike (l l' : List Nat) : Prop := ∀ v, v ∈ l ↔ v ∈ l'
@[inherit_doc] infix:50 " ≐ " => Alike

/-- `|∂T|`: how many detectors fire if just the edges in `T` have happened. -/
def _root_.DecoderProof.IR.Named.Board.fired (B : Board) (T : Choice) : Nat := tot B.detectors fun v => ((B.graph.syndrome T).testBit v).toNat

section
variable (B : Board) (g t : String) (x : Choice)

/-- A number about the graph `g` and about the set `x` of edges, which has the name `t`. -/
def Value.number? (names : List (String × Nat)) : Value → Option Nat
  | .number n => some n
  | .name i => names.lookup i
  | .field g' what => if g' = g then (property what).map (·.val B) else none
  | .entry g' what i =>
    if g' = g ∧ (what = "weight" ∨ what = "chance") then (i.number? names).map B.weight
    else if g' = g ∧ what = "flips" then (i.number? names).map B.flips else none
  | .item t' i => if t' = t then (i.number? names).map fun e => (x e).toNat else none
  | .size (.name t') => if t' = t then some (B.graph.count x) else none
  | .size (.flipped (.name t')) => if t' = t then some (B.fired x) else none
  | .size (.entry g' what i) =>
    if g' = g ∧ what = "ends" then (i.number? names).map fun e => (B.ends e).length
    else if g' = g ∧ what = "near" then (i.number? names).map fun d => (B.near d).length else none
  | .weight (.name t') => if t' = t then some (B.graph.weight x) else none
  | .power a n => (a.number? names).map (· ^ n)
  | .binary "^" a b => return (← a.number? names) ^ (← b.number? names)
  | .binary "+" a b => return (← a.number? names) + (← b.number? names)
  | .binary "·" a b => return (← a.number? names) * (← b.number? names)
  | .binary "=" a b => return if (← a.number? names) = (← b.number? names) then 1 else 0
  | _ => none

/-- A list of the graph, or the numbers between braces. -/
def Value.list? (names : List (String × Nat)) : Value → Option (List Nat)
  | .entry g' what i =>
    if g' = g ∧ what = "ends" then (i.number? B g t x names).map B.ends
    else if g' = g ∧ what = "near" then (i.number? B g t x names).map B.near else none
  | .nothing => some []
  | .with a rest => return (← a.number? B g t x names) :: (← rest.list? names)
  | _ => none

/-- What a condition says.  A part to which this gives no meaning is no condition, so that the promise says more then, and not less. -/
def Value.holds (names : List (String × Nat)) : Value → Prop
  | .binary "∧" a b => a.holds names ∧ b.holds names
  | .binary "<" a (.field g' "distance") => if g' = g then ∀ n, a.number? B g t x names = some n → B.graph.BelowDistance n else True
  | .binary "<" a b => ∀ m n, a.number? B g t x names = some m → b.number? B g t x names = some n → m < n
  | .binary "≤" a b => ∀ m n, a.number? B g t x names = some m → b.number? B g t x names = some n → m ≤ n
  | .binary "=" a b => (∀ m n, a.number? B g t x names = some m → b.number? B g t x names = some n → m = n) ∧
      ∀ l l', a.list? B g t x names = some l → b.list? B g t x names = some l' → l ≐ l'
  | .binary "≠" a b => (∀ m n, a.number? B g t x names = some m → b.number? B g t x names = some n → m ≠ n) ∧
      ∀ l l', a.list? B g t x names = some l → b.list? B g t x names = some l' → ¬ l ≐ l'
  | .big "∀" i first last a => ∀ m n, first.number? B g t x names = some m → last.number? B g t x names = some n →
      ∀ k, m ≤ k → k < n → a.holds ((i, k) :: names)
  | _ => True

end

/-- The sets `T` of edges for which a decoder returns `L(T)`, or anything, if it keeps its promise number `k`, counted from 0: those with its
condition.  For any other promise these are all sets. -/
def Decoder.corrected (d : Decoder) (k : Nat) (B : Board) (x : Choice) : Prop := match d.promises[k]? with
  | some ⟨false, _, some c, some t⟩ => c.holds B d.graph t x []
  | _ => True

/-- The program that the text means, and its arrays.  The first one is the syndrome, and the answer is the variable 0. -/
def Decoder.named (d : Decoder) : Option (Cmd × List (Bool × Size)) :=
  let parts : Parts := d.parts.foldl (fun parts p => (p.name, p.got parts) :: parts) []
  let names : Names := [(d.graph, .graph), (d.detected, .array true 0 .detectors none)]
  let start : Numbers := { arrays := [(true, .detectors)], next := 1, ghost := 1 + real d.body }
  let run : M Cmd := do
    let (body, names) ← d.body.got parts names
    let answer ← d.answer.got names
    return .block (body ++ answer.before ++ [.set 0 answer.exp])
  (run.run start).map fun (p, s) => (p, s.arrays)
where
  /-- How many arrays are no ghosts. -/
  real : Steps → Nat
    | .array ghost _ _ _ next => (if ghost then 0 else 1) + real next
    | .assign _ _ _ next | .call _ _ _ next | .require _ next | .choice _ _ _ next => real next
    | .repeat _ _ _ _ next | .count _ _ _ _ _ _ next | .each _ _ _ _ next => real next
    | .done => 0

end DecoderProof.IR.Named.Meant
