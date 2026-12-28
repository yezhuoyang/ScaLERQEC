import LerProof.Load
/-!
# Large values of any type from a file

The command `values name "file"` adds one definition for each line of a file.  A line has the name of the definition, its type, and
its value.  The value is written by its type: a number in hexadecimal; a list or a tree with its length and the entries; for each other type
the number of the constructor if it has more than one, and the fields.  `@a` stands for the value of the definition `a` of the same file.

The file is only data.  The kernel checks the types of the definitions, and all that is said about them is in the theorems that use them.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command

/-- How to read a value of a type. -/
inductive Shaped where
  | nat
  | list (ty : Expr) (item : Shaped)
  | tree (ty : Expr) (item : Shaped)
  /-- For each constructor the term without its fields, and the fields. -/
  | made (ways : Array (Expr × Array Shaped))
deriving Inhabited

partial def shapeOf (ty : Expr) : MetaM Shaped := do
  let ty ← Meta.whnf ty
  let .const n us := ty.getAppFn | throwError "no values of the type {ty}"
  let args := ty.getAppArgs
  if n = ``Nat then return .nat
  if n = ``List then return .list args[0]! (← shapeOf args[0]!)
  if n = ``Tree then return .tree args[0]! (← shapeOf args[0]!)
  let some (.inductInfo I) := (← getEnv).find? n | throwError "no values of the type {ty}"
  let ways ← I.ctors.toArray.mapM fun c => do
    let head := mkAppN (mkConst c us) args
    let fields ← Meta.forallTelescope (← Meta.inferType head) fun xs _ => xs.mapM fun x => do shapeOf (← Meta.inferType x)
    return (head, fields)
  return .made ways

/-- The words of a line, and how many of them are read. -/
abbrev Words := StateT Nat (ReaderT (Name × Array String) (Except String))

def word : Words String := do
  let i ← get
  let some w := (← read).2[i]? | throw "a line is too short"
  set (i + 1); return w

partial def someOf (ty : Expr) (a : Array (Nat × Expr)) (lo hi : Nat) : Expr :=
  if lo = hi then mkApp (mkConst ``Tree.leaf) ty else
    let i := (lo + hi) / 2
    mkAppN (mkConst ``Tree.node) #[ty, someOf ty a lo i, lit a[i]!.1, a[i]!.2, someOf ty a (i + 1) hi]

/-- Read a value.  Only a part of a value can stand for another definition. -/
partial def filled (s : Shaped) (part := true) : Words Expr := do
  let w ← word
  if part && w.startsWith "@" then return mkConst ((← read).1 ++ (w.drop 1).toName)
  match s with
  | .nat => return lit (hex w)
  | .list ty item =>
    let mut l := #[]
    for _ in [0:hex w] do l := l.push (← filled item)
    return listOf ty l.toList
  | .tree ty item =>
    if w = "*" then
      -- a tree with some of the numbers
      let mut l := #[]
      for _ in [0:hex (← word)] do l := l.push (hex (← word), ← filled item)
      return someOf ty l 0 l.size
    let mut l := #[]
    for _ in [0:hex w] do l := l.push (← filled item)
    return treeOf ty l 0 l.size
  | .made ways =>
    -- a type with one constructor has no number
    let mut i := 0
    if ways.size = 1 then modify (· - 1) else i := hex w
    let some (head, fields) := ways[i]? | throw s!"there is no constructor {i}"
    return mkAppN head (← fields.mapM fun s => filled s)

/-- The type at the start of a line. -/
partial def typeOf : Words Expr := do
  let w ← word
  if w = "List" then return mkApp (mkConst ``List [0]) (← typeOf)
  if w = "Tree" then return mkApp (mkConst ``Tree) (← typeOf)
  if w = "Nat" then return nat
  if w = "Pairs" then return mkApp (mkConst ``List [0]) (mkApp2 (mkConst ``Prod [0, 0]) nat nat)
  return mkConst (`LerProof.Grid ++ w.toName)

elab "values " name:ident path:str : command => atomically do
  let base := (← getCurrNamespace) ++ name.getId
  let mut known : Std.HashMap Expr Shaped := {}
  -- one line at a time, because the file can be large
  let file ← IO.FS.Handle.mk path.getString .read
  while true do
    let l ← file.getLine
    if l.isEmpty then break
    let words := ((l.trimAsciiEnd.toString.splitOn " ").filter (· ≠ "")).toArray
    if words.isEmpty then continue
    match typeOf.run 1 |>.run (base, words) with
    | .error e => throwError "{words[0]!}: {e}"
    | .ok (ty, i) =>
      let shape ← match known[ty]? with
        | some s => pure s
        | none => liftTermElabM (shapeOf ty)
      known := known.insert ty shape
      match (filled shape (part := false)).run i |>.run (base, words) with
      | .error e => throwError "{words[0]!}: {e}"
      | .ok (e, i) =>
        unless i = words.size do throwError "{words[0]!}: the line is too long"
        define (base ++ words[0]!.toName) ty e

end LerProof.Load
