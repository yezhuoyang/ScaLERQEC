import Lean
/-!
# The judge

Somebody claims to have a proof.  This program decides whether that is so, without trusting anything that Lean has stored
for the author's files.  Two processes share the work, and only plain text goes from the first to the second:

    lean --run RunJudge.lean write proof.txt LerProof.Task.goal Proof Step1 Step2
    lean --run RunJudge.lean check proof.txt LerProof.Task.goal Statement LerProof.Task.Goal

`write` is on the author's side.  It writes down the theorem `LerProof.Task.goal` and all declarations of the modules
`Proof`, `Step1`, … that it depends on.

`check` is the judge.  It imports the module `Statement` with the claim, and the library, but no module of the author.  It
builds every declaration anew from the text and lets the kernel check it.  In the end it compares what the theorem states
with the claim, and collects the axioms.  The text can only contain definitions, theorems and inductive types: there are no
words for an axiom or for anything that is not checked.

## The text

Each line describes one object.  Names, levels and expressions are numbered in the order in which they appear, and later
lines refer to these numbers.  Name 0 is the empty name and level 0 is zero.  Numbers are decimal, but the value of a
literal is hexadecimal, and strings are given by the hexadecimal digits of their bytes.

| line | meaning |
| --- | --- |
| `import M` | the proof needs the library module `M` |
| `N s n str`, `N i n k` | a name: `n` followed by a string or by a number |
| `L s u`, `L m u v`, `L i u v`, `L p n` | a level: successor, maximum, impredicative maximum, parameter |
| `E v i`, `E s u`, `E c n u…`, `E a f x` | an expression: bound variable, sort, constant, application |
| `E l n t b k`, `E p n t b k`, `E z n t v b` | function, function type, `let`; `k` tells the kind of the binder |
| `E j n i e`, `E n hex`, `E t str` | projection, number, string |
| `def n h t v u…` | the definition `n : t := v` with the level parameters `u`; `h` is a hint for the kernel |
| `thm n t v u…`, `opaque n t v u…` | a theorem, an opaque definition |
| `ind k u…`, `type n t`, `ctor n t`, `end` | a block of inductive types with `k` parameters |
-/
open Lean

namespace Judge

def fail {α : Type} (s : String) : IO α := throw <| IO.userError s

/-- The axioms of Lean's logic. -/
def allowed : List Name := [``propext, ``Classical.choice, ``Quot.sound]

/-! ## Writing -/

/-- `k` hexadecimal digits.  Long numbers are cut in halves, which is fast. -/
partial def digits (n k : Nat) : String :=
  if k ≤ 15 then let d := Nat.toDigits 16 n; "".pushn '0' (k - d.length) ++ String.ofList d
  else let half := k / 2; digits (n >>> (4 * half)) (k - half) ++ digits (n % 2 ^ (4 * half)) half

def hexOf (n : Nat) : String := digits n (n.log2 / 4 + 1)

def bytesOf (s : String) : String := s.toUTF8.foldl (fun out b => out ++ digits b.toNat 2) "x"

structure Written where
  names : Std.HashMap Name Nat := {}
  levels : Std.HashMap Level Nat := {}
  exprs : Std.HashMap Expr Nat := {}
  done : NameSet := {}

structure Source where
  env : Environment
  /-- The modules of the author. -/
  own : List Name
  out : IO.FS.Handle

abbrev Writer := ReaderT Source <| StateRefT Written IO

def put (parts : List String) : Writer Unit := do (← read).out.putStrLn (" ".intercalate parts)

partial def name (n : Name) : Writer Nat := do
  if n.isAnonymous then return 0
  if let some i := (← get).names[n]? then return i
  match n with
  | .str p s => put ["N s", toString (← name p), bytesOf s]
  | .num p k => put ["N i", toString (← name p), toString k]
  | .anonymous => return 0
  modifyGet fun w => let i := w.names.size + 1; (i, { w with names := w.names.insert n i })

partial def level (u : Level) : Writer Nat := do
  if u.isZero then return 0
  if let some i := (← get).levels[u]? then return i
  match u with
  | .succ v => put ["L s", toString (← level v)]
  | .max v w => put ["L m", toString (← level v), toString (← level w)]
  | .imax v w => put ["L i", toString (← level v), toString (← level w)]
  | .param n => put ["L p", toString (← name n)]
  | _ => fail "a level that is not finished"
  modifyGet fun w => let i := w.levels.size + 1; (i, { w with levels := w.levels.insert u i })

def kind : BinderInfo → String
  | .default => "0" | .implicit => "1" | .strictImplicit => "2" | .instImplicit => "3"

partial def expr (e : Expr) : Writer Nat := do
  if let .mdata _ b := e then return ← expr b
  if let some i := (← get).exprs[e]? then return i
  match e with
  | .bvar i => put ["E v", toString i]
  | .sort u => put ["E s", toString (← level u)]
  | .const c us => let us ← us.mapM level; put ("E c" :: toString (← name c) :: us.map toString)
  | .app f a => let f ← expr f; let a ← expr a; put ["E a", toString f, toString a]
  | .lam n t b k => let t ← expr t; let b ← expr b; put ["E l", toString (← name n), toString t, toString b, kind k]
  | .forallE n t b k => let t ← expr t; let b ← expr b; put ["E p", toString (← name n), toString t, toString b, kind k]
  | .letE n t v b _ =>
    let t ← expr t; let v ← expr v; let b ← expr b
    put ["E z", toString (← name n), toString t, toString v, toString b]
  | .proj s i b => let b ← expr b; put ["E j", toString (← name s), toString i, toString b]
  | .lit (.natVal n) => put ["E n", hexOf n]
  | .lit (.strVal s) => put ["E t", bytesOf s]
  | _ => fail "an expression that is not finished"
  modifyGet fun w => let i := w.exprs.size; (i, { w with exprs := w.exprs.insert e i })

/-- Write a constant, and before it all others that it needs. -/
partial def constant (c : Name) : Writer Unit := do
  if (← get).done.contains c then return
  modify fun w => { w with done := w.done.insert c }
  let s ← read
  let some info := s.env.find? c | fail s!"there is no {c}"
  let some home := (s.env.getModuleIdxFor? c).bind fun i => s.env.header.moduleNames[i.toNat]? | fail s!"no module has {c}"
  unless s.own.contains home do return
  let line (word : String) (v : ConstantVal) (value : Expr) (hint : List String := []) : Writer Unit := do
    for d in v.type.getUsedConstants ++ value.getUsedConstants do constant d
    let t ← expr v.type
    let x ← expr value
    let us ← v.levelParams.mapM name
    put (word :: toString (← name c) :: hint ++ [toString t, toString x] ++ us.map toString)
  match info with
  | .thmInfo v => line "thm" v.toConstantVal v.value
  | .opaqueInfo v => if v.isUnsafe then fail s!"{c} is unsafe" else line "opaque" v.toConstantVal v.value
  | .defnInfo v =>
    unless v.safety matches .safe do fail s!"{c} is unsafe or partial"
    line "def" v.toConstantVal v.value
      [match v.hints with | .opaque => "o" | .abbrev => "a" | .regular n => toString n]
  | .ctorInfo v => constant v.induct
  | .recInfo v => for t in v.all do constant t
  | .inductInfo v =>
    if v.isUnsafe then fail s!"{c} is unsafe"
    let mut types := #[]
    for t in v.all do
      let some (.inductInfo t) := s.env.find? t | fail s!"{t} is not an inductive type"
      modify fun w => { w with done := w.done.insert t.name }
      let ctors ← t.ctors.mapM fun k => do
        let some k := s.env.find? k | fail s!"there is no {k}"
        pure (k.name, k.type)
      types := types.push ((t.name, t.type), ctors)
    for (t, ctors) in types do for (_, u) in t :: ctors do for d in u.getUsedConstants do constant d
    let us ← v.levelParams.mapM name
    let mut lines := #["ind" :: toString v.numParams :: us.map toString]
    for (t, ctors) in types do
      lines := lines.push ["type", toString (← name t.1), toString (← expr t.2)]
      for k in ctors do lines := lines.push ["ctor", toString (← name k.1), toString (← expr k.2)]
    for l in lines do put l
    put ["end"]
  | .axiomInfo _ => fail s!"the proof declares the axiom {c}"
  | .quotInfo _ => fail s!"the proof declares {c}"

def write (file : String) (goal : Name) (own : List Name) : IO Unit := do
  let env ← importModules (own.toArray.map fun m => { module := m }) {}
  let out ← IO.FS.Handle.mk file .write
  let mut seen : List Name := own
  for m in env.header.moduleNames, d in env.header.moduleData do
    if own.contains m then
      for i in d.imports do
        unless seen.contains i.module do
          seen := i.module :: seen
          out.putStrLn s!"import {i.module}"
  ((constant goal).run { env, own, out }).run' {}

/-! ## Checking -/

def digit (b : UInt8) : Option Nat :=
  if 48 ≤ b && b ≤ 57 then some (b.toNat - 48) else if 97 ≤ b && b ≤ 102 then some (b.toNat - 87) else none

/-- The digits `lo … hi-1` as a number. -/
partial def ofHex (s : ByteArray) (lo hi : Nat) : Option Nat :=
  if hi ≤ lo then none
  else if hi - lo ≤ 15 then (List.range' lo (hi - lo)).foldlM (fun n i => return 16 * n + (← digit s[i]!)) 0
  else do
    let mid := hi - (hi - lo) / 2
    return (← ofHex s lo mid) <<< (4 * (hi - mid)) + (← ofHex s mid hi)

def string (s : String) : IO String := do
  let b := s.toUTF8
  unless b.size % 2 = 1 && b[0]! = 120 do fail "bad string"
  let mut out := ByteArray.empty
  for i in [0:b.size / 2] do
    let some x := ofHex b (2 * i + 1) (2 * i + 3) | fail "bad string"
    out := out.push x.toUInt8
  match String.fromUTF8? out with
  | some t => return t
  | none => fail "bad string"

def number (s : String) : IO Nat := match s.toNat? with
  | some n => return n
  | none => fail s!"bad number {s}"

/-- An entry that an earlier line has defined. -/
def entry {α : Type} (a : Array α) (s : String) : IO α := do
  match a[← number s]? with
  | some x => return x
  | none => fail s!"no line has defined number {s}"

def binder : String → IO BinderInfo
  | "0" => return .default | "1" => return .implicit | "2" => return .strictImplicit | "3" => return .instImplicit
  | s => fail s!"bad binder {s}"

/-- Larger numbers would not fit into the fields where Lean keeps what it knows about a level or an expression. -/
def most : Nat := 2 ^ 19

structure Judged where
  env : Kernel.Environment
  names : Array Name := #[.anonymous]
  levels : Array Level := #[.zero]
  exprs : Array Expr := #[]
  /-- The block of inductive types that is being read, last line first. -/
  block : Option (Nat × List Name × List InductiveType) := none

/-- Let the kernel check a declaration.  A theorem that is known already, with the same statement, needs no other proof. -/
def Judged.add (s : Judged) (d : Declaration) : IO Judged := do
  if let .thmDecl t := d then
    if let some (.thmInfo old) := s.env.find? t.name then
      if old.type == t.type && old.levelParams == t.levelParams then return s
  match s.env.addDeclCore 0 0 d none with
  | .ok env => return { s with env }
  | .error x => fail s!"the kernel rejects {d.getNames}: {(← (x.toMessageData {}).toString).take 1500}"

def Judged.line (s : Judged) (l : String) : IO Judged := do
  let val (n t : String) (us : List String) : IO ConstantVal := do
    return { name := ← entry s.names n, type := ← entry s.exprs t, levelParams := ← us.mapM (entry s.names) }
  let expr (e : Expr) : IO Judged := return { s with exprs := s.exprs.push e }
  let level (u : Level) : IO Judged := do
    unless s.levels.size < most do fail "too many levels"
    return { s with levels := s.levels.push u }
  match s.block, l.splitOn " " with
  | none, ["E", "a", f, a] => expr (.app (← entry s.exprs f) (← entry s.exprs a))
  | none, "E" :: "c" :: n :: us => expr (.const (← entry s.names n) (← us.mapM (entry s.levels)))
  | none, ["E", "l", n, t, b, k] =>
    expr (.lam (← entry s.names n) (← entry s.exprs t) (← entry s.exprs b) (← binder k))
  | none, ["E", "p", n, t, b, k] =>
    expr (.forallE (← entry s.names n) (← entry s.exprs t) (← entry s.exprs b) (← binder k))
  | none, ["E", "v", i] =>
    let i ← number i
    unless i < most do fail "a bound variable with a large number"
    expr (.bvar i)
  | none, ["E", "n", h] => match ofHex h.toUTF8 0 h.utf8ByteSize with
    | some n => expr (.lit (.natVal n))
    | none => fail "bad literal"
  | none, ["E", "t", t] => expr (.lit (.strVal (← string t)))
  | none, ["E", "s", u] => expr (.sort (← entry s.levels u))
  | none, ["E", "z", n, t, v, b] =>
    expr (.letE (← entry s.names n) (← entry s.exprs t) (← entry s.exprs v) (← entry s.exprs b) false)
  | none, ["E", "j", n, i, e] => expr (.proj (← entry s.names n) (← number i) (← entry s.exprs e))
  | none, ["N", "s", p, t] => return { s with names := s.names.push (.str (← entry s.names p) (← string t)) }
  | none, ["N", "i", p, k] => return { s with names := s.names.push (.num (← entry s.names p) (← number k)) }
  | none, ["L", "s", u] => level (.succ (← entry s.levels u))
  | none, ["L", "m", u, v] => level (.max (← entry s.levels u) (← entry s.levels v))
  | none, ["L", "i", u, v] => level (.imax (← entry s.levels u) (← entry s.levels v))
  | none, ["L", "p", n] => level (.param (← entry s.names n))
  | none, "thm" :: n :: t :: v :: us =>
    s.add (.thmDecl { ← val n t us with value := ← entry s.exprs v })
  | none, "def" :: n :: h :: t :: v :: us =>
    let hints ← match h with
      | "o" => pure .opaque
      | "a" => pure .abbrev
      | h => pure (ReducibilityHints.regular (← number h).toUInt32)
    s.add (.defnDecl { ← val n t us with value := ← entry s.exprs v, hints, safety := .safe })
  | none, "opaque" :: n :: t :: v :: us =>
    s.add (.opaqueDecl { ← val n t us with value := ← entry s.exprs v, isUnsafe := false })
  | none, "ind" :: k :: us => return { s with block := some (← number k, ← us.mapM (entry s.names), []) }
  | some (k, us, types), ["type", n, t] =>
    return { s with block := some (k, us, { name := ← entry s.names n, type := ← entry s.exprs t, ctors := [] } :: types) }
  | some (k, us, i :: types), ["ctor", n, t] =>
    let c : Constructor := { name := ← entry s.names n, type := ← entry s.exprs t }
    return { s with block := some (k, us, { i with ctors := i.ctors ++ [c] } :: types) }
  | some (k, us, types), ["end"] => Judged.add { s with block := none } (.inductDecl us k types.reverse false)
  | _, _ => fail s!"bad line {l.take 80}"

/-- Collect the axioms behind a constant. -/
partial def visit (env : Kernel.Environment) (n : Name) : StateM (NameSet × Array Name) Unit := do
  unless (← get).1.contains n do
    modify fun (seen, axioms) => (seen.insert n, axioms)
    match env.find? n with
    | none => modify fun (seen, axioms) => (seen, axioms.push n)
    | some c =>
      if c matches .axiomInfo _ then modify fun (seen, axioms) => (seen, axioms.push n)
      let parts := c.type.getUsedConstants ++ match c with
        | .defnInfo d => d.value.getUsedConstants
        | .thmInfo t => t.value.getUsedConstants
        | .opaqueInfo o => o.value.getUsedConstants
        | .inductInfo i => i.ctors.toArray
        | .ctorInfo c => #[c.induct]
        | .recInfo r => r.all.toArray ++ r.rules.toArray.flatMap (·.rhs.getUsedConstants)
        | _ => #[]
      for m in parts do visit env m

/-- Judge a text.  With `copy`, the checked declarations are also stored as a module, for a second kernel. -/
def check (file : String) (goal stated claim : Name) (copy : Option String) : IO Unit := do
  let text ← IO.FS.Handle.mk file .read
  let mut line ← text.getLine
  let mut imports : Array Import := #[{ module := stated }]
  while line.startsWith "import " do
    let module := (line.drop 7).trimAscii.toString.toName
    if module.isAnonymous then fail s!"bad line {line.trimAsciiEnd}"
    imports := imports.push { module }
    line ← text.getLine
  let env ← importModules imports {}
  let home := (env.getModuleIdxFor? claim).bind fun i => env.header.moduleNames[i.toNat]?
  unless home == some stated do fail s!"{claim} does not come from {stated}"
  let mut s : Judged := { env := env.toKernelEnv }
  let mut count := 0
  while !line.isEmpty do
    s ← s.line line.trimAsciiEnd.toString
    count := count + 1
    line ← text.getLine
  let some (.thmInfo t) := s.env.find? goal | fail s!"there is no theorem {goal}"
  unless t.levelParams.isEmpty && t.type == .const claim [] do fail s!"the theorem {goal} does not state {claim}"
  let (_, (_, axioms)) := (visit s.env goal).run ({}, #[])
  for a in axioms do unless allowed.contains a do fail s!"the proof depends on the axiom {a}"
  if let some copy := copy then
    let new := s.env.constants.foldStage2 (fun l _ c => c :: l) [] |>.toArray
    saveModuleData copy `Judged
      { isModule := false, imports, constNames := new.map (·.name), constants := new, extraConstNames := #[], entries := #[] }
  IO.println s!"accepted: {count} lines, axioms {" ".intercalate (axioms.toList.map toString)}"

def main (args : List String) : IO Unit := do
  initSearchPath (← findSysroot)
  match args with
  | "write" :: file :: goal :: own => write file goal.toName (own.map String.toName)
  | ["check", file, goal, stated, claim] => check file goal.toName stated.toName claim.toName none
  | ["check", file, goal, stated, claim, copy] => check file goal.toName stated.toName claim.toName (some copy)
  | _ => fail "usage: write FILE THEOREM MODULE… | check FILE THEOREM MODULE CLAIM [COPY]"

end Judge
