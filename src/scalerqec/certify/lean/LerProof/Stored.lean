import LerProof.LoadTerms
import LerProof.Balance
/-!
# Values of a certificate as definitions

A loader computes with ordinary values, and the kernel reads definitions.  `Stored` goes from one to the other: `put` writes a value as a
term, and `get` reads it again from a definition of this file or of a file that was compiled before.

Nothing here is trusted: what a loader writes is only data, and the kernel checks all that a theorem says about it.
-/
namespace LerProof.Load
open DecoderProof Grid
open Lean Elab Command

/-- Reading a term.  A name in it stands for its value. -/
abbrev Look := ReaderT Environment Option

/-- A type whose values can be written as terms and read from them. -/
class Stored (α : Type) where
  type : Expr
  put : α → Expr
  get : Expr → Look α
export Stored (put get)

/-- The value that a name stands for. -/
partial def valueOf (e : Expr) : Look Expr := do
  let .const c _ := e | return e
  match (← read).find? c with
  | some (.defnInfo d) => valueOf d.value
  | _ => return e

/-- The constructor of a value, and its fields. -/
def made (e : Expr) : Look (Name × Array Expr) := do
  let e ← valueOf e
  let .const c _ := e.getAppFn | none
  let some (.ctorInfo i) := (← read).find? c | none
  return (c, e.getAppArgs.extract i.numParams)

instance : Stored Nat where
  type := nat
  put := lit
  get e := do
    let .lit (.natVal n) ← valueOf e | none
    return n

instance : Stored Bool where
  type := mkConst ``Bool
  put b := mkConst (if b then ``true else ``false)
  get e := do return (← made e).1 == ``true

section
variable {α β : Type} [Stored α] [Stored β]

partial def getList (e : Expr) (out : Array α) : Look (Array α) := do
  let (c, a) ← made e
  if c = ``List.nil then return out else getList a[1]! (out.push (← get a[0]!))

instance : Stored (List α) where
  type := mkApp (mkConst ``List [0]) (Stored.type α)
  put l := listOf (Stored.type α) (l.map put)
  get e := return (← getList e #[]).toList

partial def putTree : Tree α → Expr
  | .leaf => mkApp (mkConst ``Tree.leaf) (Stored.type α)
  | .node l i a r => mkAppN (mkConst ``Tree.node) #[Stored.type α, putTree l, lit i, put a, putTree r]

partial def getTree (e : Expr) : Look (Tree α) := do
  let (c, a) ← made e
  if c = ``Tree.leaf then return .leaf
  return .node (← getTree a[0]!) (← get a[1]!) (← get a[2]!) (← getTree a[3]!)

instance : Stored (Tree α) := ⟨mkApp (mkConst ``Tree) (Stored.type α), putTree, getTree⟩

instance : Stored (α × β) where
  type := mkApp2 (mkConst ``Prod [0, 0]) (Stored.type α) (Stored.type β)
  put x := mkAppN (mkConst ``Prod.mk [0, 0]) #[Stored.type α, Stored.type β, put x.1, put x.2]
  get e := do let (_, a) ← made e; return (← get a[0]!, ← get a[1]!)
end

/-- `stored T f g …` for a structure with these fields. -/
local macro "stored " T:ident fs:ident* : command => do
  let puts ← fs.mapM fun f => `(Stored.put x.$f)
  let gets ← (List.range fs.size).toArray.mapM fun i => `((← Stored.get a[$(quote i)]!))
  `(instance : Stored $T where
      type := mkConst ``$T
      put x := mkAppN (mkConst (``$T ++ `mk)) #[$puts,*]
      get e := do let (_, a) ← made e; return ⟨$gets,*⟩)

stored Arc edge tail head
stored Lot arcs own turn lo hi tail
stored Fan next flat norm slot form run kin kout lots
stored Stop place back ahead hold team exp fans ins outs tails tailCount
stored Team place back hold members slots
stored Form near far starts stops need lev top
stored GapRow form alone weight start steps
stored RunRow ups lev mids steps
stored Panel width ranks cols data
stored Book κ wide rows C r keys
stored Sheet n top m flats spots outs pairs keys prices odds book

instance : Stored Grid.Op where
  type := mkConst ``Grid.Op
  put
    | .fresh near m => mkApp2 (mkConst ``Grid.Op.fresh) (put near) (lit m)
    | .many b => mkApp (mkConst ``Grid.Op.many) (lit b)
    | .side b => mkApp (mkConst ``Grid.Op.side) (lit b)
  get e := do
    let (c, a) ← made e
    if c = ``Grid.Op.fresh then return .fresh (← get a[0]!) (← get a[1]!)
    if c = ``Grid.Op.many then return .many (← get a[0]!) else return .side (← get a[0]!)

stored Forms ops gaps gapCount runs runCount
stored Ruler sheet wide ones lifts keys fine cost tl ta tb hl ha hb froms tos
stored Route ruler stops count teams crews norms num den mid base wide lasts

/-- Define a value, unless it is a name already. -/
def store {α : Type} [Stored α] (n : Name) (a : α) : CommandElabM Unit := define n (Stored.type α) (put a)

/-- The value of a definition. -/
def fetch (α : Type) [Stored α] (n : Name) : CommandElabM α := do
  let some a := (get (mkConst n)).run (← getEnv) | throwError "there is no value {n} of the type {Stored.type α}"
  return a

/-- A tree of the definitions `stem0`, `stem1`, … -/
def named (α : Type) [Stored α] (base : Name) (stem : String) (count : Nat) : Expr :=
  treeOf (Stored.type α) ((Array.range count).map fun i => mkConst (item base stem i)) 0 count

end LerProof.Load
