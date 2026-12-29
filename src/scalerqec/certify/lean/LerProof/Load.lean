import Lean.Elab.Command
import LerProof.Sound
import LerProof.CheckOrder
/-!
# Reading a certificate file

This file has the tools that all loaders share: they read numbers, add definitions, and ask the kernel to evaluate checks.
Long lists are cut into pieces with one theorem each.  Nothing here is trusted: every fact becomes a theorem that the
kernel accepts by computation.

It also reads the statement of a certificate, that is an error model and a matching graph, and the older format with complete
tables, which have an entry for every pair of nodes (`loadDenseModel`).  See `LoadLocal` for the commands.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command

/-! ## Numbers -/

/-- A number with at most fifteen hexadecimal digits, read by a function that is compiled in Lean's core. -/
def shortHex (s : String) : Nat := (Syntax.decodeNatLitVal? ("0x" ++ s)).getD 0

/-- Hexadecimal digits, combined in halves so that long numbers are read quickly. -/
partial def hexRange (b : ByteArray) (lo hi : Nat) : Nat :=
  if hi - lo ≤ 15 then shortHex (String.fromUTF8! (b.extract lo hi))
  else
    let mid := hi - ((hi - lo) / 15 + 1) / 2 * 15
    (hexRange b lo mid) <<< (4 * (hi - mid)) + hexRange b mid hi

def hex (s : String) : Nat := let b := s.toUTF8; hexRange b 0 b.size

def nums (line : String) : List Nat := ((line.trimAscii.toString.splitOn " ").filter (· ≠ "")).map hex

/-- The bits of a mask, in ascending order. -/
partial def bitsOf (x : Nat) (above : List Nat := []) : List Nat :=
  if x = 0 then above else let b := x.log2; bitsOf (x - 2 ^ b) (b :: above)

/-! ## The file -/

/-- The thresholds for counting faults. -/
structure Thresholds where
  t : Nat
  shift : Nat
  edge : Nat
  after : List Nat
  before : List Nat
  hops : Array Nat

structure File where
  den : Nat
  mechs : Array Mech
  part : Array Edge
  rest : Array Edge
  mask : Nat
  gauge : Nat
  counts : Array Nat
  forest : List Nat
  shape : Shape
  links : Array Link
  rows : Array Row
  order : Option Thresholds

/-- Repeat a pattern of `k` bits `n` times. -/
partial def repeated (k c n : Nat) : Nat :=
  if n = 0 then 0 else
    let h := repeated k c (n / 2)
    let two := h <<< (k * (n / 2)) + h
    if n % 2 = 0 then two else two <<< k + c

abbrev Reader := StateT Nat (ReaderT (Array String) IO)

def line : Reader (List Nat) := do
  let i ← get
  let some l := (← read)[i]? | throw <| IO.userError s!"certificate ends at line {i}"
  set (i + 1); return nums l

def block {α : Type} (f : List Nat → Option α) : Reader (Array α) := do
  let [c] ← line | throw <| IO.userError s!"count expected before line {← get}"
  let mut out := #[]
  for _ in [0:c] do
    let some a := f (← line) | throw <| IO.userError s!"bad entry in line {← get}"
    out := out.push a
  return out

def edge : List Nat → Option Edge
  | [w, dets, obs] => some { w, D := bitsOf dets, L := bitsOf obs }
  | _ => none

/-- For each node `c`, the least number of faults on a run from `a` to `c` in lane `a`, or `t` if it is not smaller. -/
def hopsOf (S : Shape) (links : Array Link) (rows : Array Row) (t : Nat) : Array Nat := Id.run do
  let far := S.n
  let near := S.n + 1
  let mut out := #[]
  for c in [0:S.n + 2] do
    let mut hop := Array.replicate (S.n + 2) t
    let mut level := #[c]
    hop := hop.set! c 0
    for k in [1:t] do
      let mut next := #[]
      for b in level do
        for i in rows[b]!.adj do
          let a := Tables.other links[i]! b
          if a ≠ far && hop[a]! = t then
            hop := hop.set! a k
            if a ≠ near then next := next.push a
      level := next
    let mut x := 0
    for v in hop.reverse do x := x <<< S.kd + v
    out := out.push x
  return out

/-- The thresholds for counting faults, if the file has them. -/
def order (S : Shape) (links : Array Link) (rows : Array Row) : Reader (Option Thresholds) := do
  let next := (← read)[← get]?.getD ""
  if next.trimAscii.toString.isEmpty then return none
  let [t, shift] ← line | throw <| IO.userError "bad thresholds"
  let mut after := #[]
  let mut before := #[]
  for _ in [0:t] do
    let [x, y] ← line | throw <| IO.userError "bad threshold"
    after := after.push x
    before := before.push y
  let edge := rows.reverse.foldl (fun x r => x <<< S.kd + r.e) 0
  return some { t, shift, edge, after := after.toList, before := before.toList, hops := hopsOf S links rows t }

def file : Reader File := do
  let [den] ← line | throw <| IO.userError "bad denominator"
  let mechs ← block fun | [p, dets, obs] => some ({ p, D := bitsOf dets, L := bitsOf obs } : Mech) | _ => none
  let part ← block edge
  let rest ← block edge
  let [mask, gauge] ← line | throw <| IO.userError "bad hints"
  let counts ← line
  let forest ← line
  let [n, m, δ, κ, kd, kr, k, t, s, z, B, G] ← line | throw <| IO.userError "bad shape"
  let mut links := #[]
  for _ in [0:m] do
    let [u, v, w, q] ← line | throw <| IO.userError "bad link"
    links := links.push { u, v, w, q }
  let mut rows : Array Row := #[]
  for _ in [0:n + 2] do
    let [det, e, col, run, x] ← line | throw <| IO.userError "bad row"
    let c := z + (e + (δ - 1)) / δ
    let x := x + repeated k (x >>> (k * c)) (B + G - c - 1) <<< (k * (c + 1))
    rows := rows.push { det, adj := (← line), e, col, run, x, y := 0 }
  let shape : Shape := { n, m, δ, κ, kd, kr, k, t, s, z, B, G }
  let total (a : Nat) : Nat := Id.run do
    if a = n then return 0
    let r := rows[a]!
    let mut sum := 0
    for c in [0:n + 2] do sum := sum + Tables.runTerm shape (kd * a) r.e r.run c rows[c]!
    let lo := k * (z - (r.e + κ) / δ)
    return ((sum % 2 ^ (k * B)) >>> lo) <<< lo
  return { den, mechs, part, rest, mask, gauge, counts := counts.toArray, forest, shape, links,
           order := ← order shape links rows, rows := rows.mapIdx fun a r => { r with y := total a } }

/-! ## Terms -/

def lit (n : Nat) : Expr := mkRawNatLit n
def nat : Expr := mkConst ``Nat

def listOf (ty : Expr) (l : List Expr) : Expr :=
  l.foldr (fun a r => mkAppN (mkConst ``List.cons [0]) #[ty, a, r]) (mkApp (mkConst ``List.nil [0]) ty)

def natList (l : List Nat) : Expr := listOf nat (l.map lit)

partial def treeOf (ty : Expr) (a : Array Expr) (lo hi : Nat) : Expr :=
  if lo = hi then mkApp (mkConst ``Tree.leaf) ty else
    let i := (lo + hi) / 2
    mkAppN (mkConst ``Tree.node) #[ty, treeOf ty a lo i, lit i, a[i]!, treeOf ty a (i + 1) hi]

def mechExpr (m : Mech) : Expr := mkAppN (mkConst ``Mech.mk) #[lit m.p, natList m.D, natList m.L]
def edgeExpr (g : Edge) : Expr := mkAppN (mkConst ``Edge.mk) #[lit g.w, natList g.D, natList g.L]
def linkExpr (l : Link) : Expr := mkAppN (mkConst ``Link.mk) #[lit l.u, lit l.v, lit l.w, lit l.q]
def rowExpr (r : Row) : Expr :=
  mkAppN (mkConst ``Row.mk) #[lit r.det, natList r.adj, lit r.e, lit r.col, lit r.run, lit r.x, lit r.y]
def shapeExpr (S : Shape) : Expr :=
  mkAppN (mkConst ``Shape.mk) (#[S.n, S.m, S.δ, S.κ, S.kd, S.kr, S.k, S.t, S.s, S.z, S.B, S.G].map lit)

/-- Options for large certificates: long lists need a higher limit for the recursion, and one theorem is checked after the
other, since each of them can need much memory. -/
def withLargeProofs {α : Type} (x : CommandElabM α) : CommandElabM α :=
  withScope (fun s => { s with opts := Elab.async.set (maxRecDepth.set s.opts 100000) false }) x

/-- Do all or nothing.  Every command of this library runs inside this, so that a command that fails leaves nothing behind:
the environment is again the one before the command, and no later theorem in the same file can use what the command had
defined until then.  A command fails if it throws an error, and also if it only reports one: Lean's own commands go on after
an error in a proof, with a theorem that depends on `sorryAx`, and `elabCommand` reports an error and returns.  One
declaration is checked after the other, so that every error is there when the command ends.

A command that is added to the library begins with it: `elab "my_command " … : command => atomically do …`. -/
def atomically {α : Type} (x : CommandElabM α) : CommandElabM α := do
  let env ← getEnv
  let before := (← get).messages
  modify fun s => { s with messages := {} }
  let finish : CommandElabM Bool := modifyGet fun s => (s.messages.hasErrors, { s with messages := before ++ s.messages })
  let a ← try withScope (fun s => { s with opts := Elab.async.set s.opts false }) x catch e =>
    discard finish
    setEnv env
    throw e
  if ← finish then
    setEnv env
    throwAbortCommand
  return a

set_option linter.unusedVariables false in
/-- The kernel checks a declaration.  Lean 4.29 has no limit for the depth here. -/
def addCore (env : Environment) (beats depth : USize) (decl : Declaration) : Except Kernel.Exception Environment := by
  first
  | exact env.addDeclCore beats depth decl none
  | exact env.addDeclCore beats decl none

/-- Have the kernel check a declaration, and add it to the environment.  `Lean.addDecl` does this too, and on its way it keeps
records for an editor and for elaboration on several threads: four kilobytes and much of the time for each declaration, and a
certificate has hundreds of thousands of them.  A declaration that the kernel rejects is not added in any form. -/
def addChecked (decl : Declaration) : CommandElabM Unit := do
  let opts ← getOptions
  -- the names before the last dot are namespaces
  let rec spaces (env : Environment) : Name → Environment
    | .str p@(.str ..) _ => spaces (env.registerNamespace p) p
    | _ => env
  let env := decl.getNames.foldl spaces (← getEnv)
  match addCore env (Core.getMaxHeartbeats opts).toUSize (maxRecDepth.get opts).toUSize decl with
  | .ok env => setEnv env
  | .error e => liftCoreM <| throwKernelException e

def define (n : Name) (ty val : Expr) : CommandElabM Unit :=
  addChecked <| .defnDecl { name := n, levelParams := [], type := ty, value := val, hints := .abbrev, safety := .safe }

def prove (n : Name) (ty val : Expr) : CommandElabM Unit :=
  addChecked <| .thmDecl { name := n, levelParams := [], type := ty, value := val }

/-- Add `n : val = true`, proved by evaluation in the kernel. -/
def evaluate (n : Name) (val : Expr) : CommandElabM Unit :=
  prove n (mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool) val (mkConst ``Bool.true))
    (mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) (mkConst ``Bool.true))

def nil (ty : Expr) : Expr := mkApp (mkConst ``List.nil [0]) ty
def append (ty a b : Expr) : Expr := mkApp3 (mkConst ``List.append [0]) ty a b

/-- Define the pieces `stem0`, `stem1`, … of a list; return their names and the list they make up. -/
def pieces (base : Name) (stem : String) (ty : Expr) (l : Array Expr) (size : Nat) : CommandElabM (Array Expr × Expr) := do
  let mut names := #[]
  for j in [0:(l.size + size - 1) / size] do
    let n := base ++ Name.mkSimple s!"{stem}{j}"
    define n (mkApp (mkConst ``List [0]) ty) (listOf ty (l.extract (j * size) ((j + 1) * size)).toList)
    names := names.push (mkConst n)
  return (names, names.foldr (append ty) (nil ty))

/-- `All p lo hi` from proofs of `p lo … p (hi-1)`. -/
partial def allOf (p : Expr) (proof : Nat → Expr) (lo hi : Nat) : Expr :=
  if hi ≤ lo + 1 then mkAppN (mkConst ``All.one) #[p, lit lo, proof lo] else
    let mid := (lo + hi) / 2
    mkAppN (mkConst ``All.join) #[p, lit lo, lit mid, lit hi, allOf p proof lo mid, allOf p proof mid hi]

/-- The least fraction with a power of ten below that is at least `x / y` and has five digits. -/
def roundUp (x y : Nat) : Nat × Nat := Id.run do
  let mut ten := 1
  while x * ten < 10000 * y && ten < 10 ^ 60 do ten := 10 * ten
  return ((x * ten + y - 1) / y, ten)

/-- Number of edges in one piece of the part, and length of the other pieces. -/
def pieceSize : Nat := 32
def longSize : Nat := 256

/-- The name of item `a` in a family. -/
def item (base : Name) (stem : String) (a : Nat) : Name := base ++ Name.mkSimple s!"{stem}{a}"

/-- Define the tables. -/
def loadTables (base : Name) (F : File) : CommandElabM Unit := do
  let S := F.shape
  for h : a in [0:F.rows.size] do define (item base "row" a) (mkConst ``Row) (rowExpr F.rows[a])
  define (base ++ `shape) (mkConst ``Shape) (shapeExpr S)
  define (base ++ `links) (mkApp (mkConst ``Tree) (mkConst ``Link))
    (treeOf (mkConst ``Link) (F.links.map linkExpr) 0 S.m)
  define (base ++ `rows) (mkApp (mkConst ``Tree) (mkConst ``Row))
    (treeOf (mkConst ``Row) (F.rows.mapIdx fun a _ => mkConst (item base "row" a)) 0 (S.n + 2))
  define (base ++ `Hd) nat (lit (repeated S.kd (2 ^ (S.kd - 1)) (S.n + 2)))
  define (base ++ `Hr) nat (lit (repeated S.kr (2 ^ (S.kr - 1)) (S.n + 1)))
  define (base ++ `H) nat (lit (repeated S.k (2 ^ (S.k - 1)) (S.B + S.G)))
  define (base ++ `ones) nat (lit (repeated S.kd 1 (S.n + 2)))
  define (base ++ `unit) nat (lit (repeated S.k 1 (S.B + S.G)))
  let fields := #[`shape, `links, `rows, `Hd, `Hr, `H, `ones, `unit].map fun a => mkConst (base ++ a)
  define (base ++ `tables) (mkConst ``Tables) (mkAppN (mkConst ``Tables.mk) fields)
  let reach : Nat := F.forest.foldl (fun R f => if f = 0 then R else R ||| 1 <<< (f - 1)) 0
  define (base ++ `frame) (mkConst ``Tables.Frame)
    (mkAppN (mkConst ``Tables.Frame.mk) #[lit F.den, lit F.mask, lit reach, lit F.gauge])

/-- Edges `lo … hi-1` of the part with the mechanisms that flip them. -/
structure Piece where
  lo : Nat
  hi : Nat
  counts : Expr
  edges : Expr
  mechs : Expr
  proof : Expr

/-- Define the edges of the part and their mechanisms, piece by piece, and check each piece.  Also return the number of
mechanisms that were used. -/
def loadPart (base : Name) (F : File) : CommandElabM (Array Piece × Nat) := do
  let (parts, _) ← pieces base "part" (mkConst ``Edge) (F.part.map edgeExpr) pieceSize
  let mut out : Array Piece := #[]
  let mut used : Nat := 0
  for j in [0:parts.size] do
    let lo : Nat := j * pieceSize
    let hi : Nat := min F.part.size (lo + pieceSize)
    let next : Nat := (F.counts.extract lo hi).foldl (· + ·) used
    let counts := natList (F.counts.extract lo hi).toList
    let mechs := mkConst (item base "mechs" j)
    define (item base "mechs" j) (mkApp (mkConst ``List [0]) (mkConst ``Mech))
      (listOf (mkConst ``Mech) ((F.mechs.extract used next).map mechExpr).toList)
    evaluate (item base "piece" j) (mkAppN (mkConst ``Tables.pieceOk)
      #[mkConst (base ++ `tables), mkConst (base ++ `frame), lit hi, parts[j]!, counts, lit lo, mechs])
    out := out.push { lo, hi, counts, edges := parts[j]!, mechs, proof := mkConst (item base "piece" j) }
    used := next
  return (out, used)

/-- Define the statement and check it: the pieces of the part, then all other mechanisms and edges. -/
def loadStatement (base : Name) (F : File) : CommandElabM Unit := do
  let mech := mkConst ``Mech
  let edge := mkConst ``Edge
  let T := mkConst (base ++ `tables)
  let frame := mkConst (base ++ `frame)
  let (inside, used) ← loadPart base F
  let (others, _) ← pieces base "others" mech ((F.mechs.extract used F.mechs.size).map mechExpr) longSize
  for j in [0:others.size] do
    evaluate (item base "outside" j) (mkApp2 (mkConst ``Tables.outsideOk) frame others[j]!)
  let mut proof := mkApp2 (mkConst ``Tables.Pieces.done) T frame
  let mut mechs := nil mech
  for j in (List.range others.size).reverse do
    let ok := mkConst (item base "outside" j)
    proof := mkAppN (mkConst ``Tables.Pieces.outside) #[T, frame, others[j]!, mechs, ok, proof]
    mechs := append mech others[j]! mechs
  let mut part := nil edge
  for P in inside.reverse do
    proof := mkAppN (mkConst ``Tables.Pieces.inside)
      #[T, frame, lit P.lo, lit P.hi, P.edges, part, P.counts, P.mechs, mechs, P.proof, proof]
    mechs := append mech P.mechs mechs
    part := append edge P.edges part
  let (_, rest) ← pieces base "rest" edge (F.rest.map edgeExpr) longSize
  define (base ++ `mechs) (mkApp (mkConst ``List [0]) mech) mechs
  define (base ++ `dem) (mkConst ``Dem) (mkApp2 (mkConst ``Dem.mk) (lit F.den) (mkConst (base ++ `mechs)))
  define (base ++ `part) (mkConst ``Graph) part
  define (base ++ `rest) (mkConst ``Graph) rest
  define (base ++ `graph) (mkConst ``Graph) (append edge (mkConst (base ++ `part)) (mkConst (base ++ `rest)))
  prove (base ++ `pieces)
    (mkAppN (mkConst ``Tables.Pieces) #[T, frame, lit 0, mkConst (base ++ `part), mkConst (base ++ `mechs)]) proof
  evaluate (base ++ `framed) (mkAppN (mkConst ``Tables.frameOk)
    #[T, frame, mkConst (base ++ `part), mkConst (base ++ `rest), natList F.forest])

/-- Check one property of all nodes. -/
def loadNodes (base : Name) (n : Nat) (stem : String) (check : Name) : CommandElabM Unit := do
  for a in [0:n] do evaluate (item base stem a) (mkApp2 (mkConst check) (mkConst (base ++ `tables)) (lit a))

/-- What `loadNodes` proved, as one statement. -/
def allNodes (base : Name) (n : Nat) (stem : String) (check : Name) : Expr :=
  allOf (.lam `a nat (mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool)
    (mkApp2 (mkConst check) (mkConst (base ++ `tables)) (.bvar 0)) (mkConst ``Bool.true)) .default)
    (fun a => mkConst (item base stem a)) 0 n

/-- Check the tables node by node. -/
def loadAllNodes (base : Name) (F : File) : CommandElabM Unit := do
  let n := F.shape.n + 2
  let T := mkConst (base ++ `tables)
  evaluate (base ++ `sizes) (mkApp (mkConst ``Tables.sizesOk) T)
  evaluate (base ++ `joined) (mkApp (mkConst ``Tables.linksOk) T)
  let checks := [("node", ``Tables.nodeOk), ("run", ``Tables.runPart), ("gap", ``Tables.gapPart)]
  for (stem, check) in checks do loadNodes base n stem check
  prove (base ++ `nodes) (mkApp (mkConst ``Tables.Nodes) T) (mkAppN (mkConst ``Tables.nodes_of)
    (#[T, lit n, mkApp2 (mkConst ``Eq.refl [1]) nat (lit n), mkConst (base ++ `sizes), mkConst (base ++ `joined)]
      ++ checks.map fun (stem, check) => allNodes base n stem check))

/-- State the claim, and prove it from everything that was checked.  Returns the bound. -/
def loadClaim (base : Name) (F : File) : CommandElabM (Nat × Nat) := do
  let S := F.shape
  let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
  let near := mkIdent (`_root_ ++ item base "row" (S.n + 1))
  let (top, ten) := roundUp (F.rows[S.n + 1]!.x >>> (S.k * S.z) % 2 ^ S.k) (2 ^ S.s)
  let hi ← `(($(Syntax.mkNatLit top) : Rat) / $(Syntax.mkNatLit ten))
  let D := mkIdent `D
  let spec ← if S.κ = 0 then `(MinWeight $(id `graph) $D) else `(MinWeight $(id `graph) $D $(Syntax.mkNatLit S.κ))
  elabCommand <| ← `(/-- Upper bound for the model and for all weaker noise. -/
    theorem $(id `below) {M : Dem} (weak : M.Below $(id `dem)) {$D : Nat → Nat} (h : $spec) : ler M $D ≤ $hi :=
      Tables.ler_le $(id `nodes) $(id `framed) $(id `pieces) (near := $near) rfl (by decide +kernel) weak h)
  elabCommand <| ← `(/-- Upper bound for the model. -/
    theorem $(id `bound) {$D : Nat → Nat} (h : $spec) : ler $(id `dem) $D ≤ $hi :=
      $(id `below) (Tables.frame_self $(id `framed)) h)
  return (top, ten)

/-- Load a certificate for a detector error model with complete tables: each node has an entry for every other node. -/
def loadDenseModel (name : Ident) (path : StrLit) : CommandElabM Unit := do
  let base := (← getCurrNamespace) ++ name.getId
  let start ← IO.monoMsNow
  let F ← ((file.run' 1).run ((← IO.FS.readFile path.getString).splitOn "\n").toArray : IO File)
  let read ← IO.monoMsNow
  loadTables base F
  let tables ← IO.monoMsNow
  loadStatement base F
  let statement ← IO.monoMsNow
  loadAllNodes base F
  let nodes ← IO.monoMsNow
  let (top, ten) ← loadClaim base F
  logInfo m!"logical error rate at most {top}/{ten}; milliseconds: file {read - start}, tables {tables - read}, {""
    }statement {statement - tables}, nodes {nodes - statement}, claim {(← IO.monoMsNow) - nodes}"

end LerProof.Load
