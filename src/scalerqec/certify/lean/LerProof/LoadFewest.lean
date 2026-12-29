import LerProof.Answers
import LerProof.LoadLocal
import LerProof.FewestCircuit
/-!
# Certificates for the search for the fewest faults

A certificate of this kind also begins with the statement and the links, as in `LerProof.LoadLocal`.  For each node it lists
the gaps with the group in which each of them arrives, the gaps that each class hides, and the class after each single fault from
each group.  Everything else is computed here: the distances, the prices of walks, the sets of nodes that belong to classes
and groups, and the potentials, which are the least numbers that satisfy the inequalities (`FewestFile.least`).  A certificate
whose potentials do not fit into the memory of one part lists them, too.  Nothing in this file is trusted: the kernel checks each
inequality.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command

/-- A certificate file.  `C` has the statement, the links, and one line with the potentials of each node, if the file lists them. -/
structure FewestFile where
  C : LocalFile
  M : Nat
  K : Nat
  cap : Nat
  L : Nat
  /-- The number of lanes of the potentials of each node. -/
  len : Array Nat
  /-- The gaps from each node: the other end, the group, and whether the gap may be cut there. -/
  gaps : Array (Array (Nat × Nat × Bool))
  /-- For each class of a node the gaps that it hides, as a mask. -/
  hides : Array (Array Nat)
  codes : Array (Array Nat)
  /-- Does the file list the potentials? -/
  listed : Bool
  /-- The bounds for chains with few faults, with one row for each node. -/
  count : Option (CountTables × Array Nat)

/-- Read a certificate, with the same options as `localFile`.  With `most`, the potentials end after so many bytes: those of the
other nodes are for the next parts. -/
def fewestFile (edges : Bool := true) (first : Nat → Nat := fun _ => 0) (most : Option Nat := none) : Pull FewestFile := do
  let line := Pull.line
  let next := Pull.next
  discard next
  let [den] ← line | throw <| IO.userError "bad denominator"
  let mechs ← Pull.block fun | p :: obs :: dets => some ({ p, D := dets, L := bitsOf obs } : Mech) | _ => none
  let some' : Pull (Array Edge) := do
    if edges then Pull.block shortEdge else
      let [c] ← line | throw <| IO.userError "a count is expected"
      for _ in [0:c] do discard next
      return #[]
  let part ← some'
  let rest ← some'
  let [mask, gauge] ← line | throw <| IO.userError "bad hints"
  let counts ← line
  let forest ← line
  let [n, m, δ, κ, t, W, M, ρ, K, kd, kr, k, s, cap, L] ← line | throw <| IO.userError "bad shape"
  let mut links : Array Link := #[]
  let mut adj : Array (Array Nat) := Array.replicate (n + 2) #[]
  for i in [0:m] do
    let [u, v, w, q] ← line | throw <| IO.userError "bad link"
    links := links.push { u, v, w, q }
    adj := (adj.modify u (·.push i)).modify v (·.push i)
  let mut rows : Array Row := #[]
  let mut e : Array Nat := #[]
  let mut f : Array Nat := #[]
  let mut len : Array Nat := #[]
  for a in [0:n + 2] do
    let [det, e', f', len'] ← line | throw <| IO.userError "bad node"
    rows := rows.push { det, adj := adj[a]!.toList, e := 0, col := 0, run := 0, x := 0, y := 0 }
    e := e.push e'
    f := f.push f'
    len := len.push len'
  let mut gaps := #[]
  for _ in [0:n + 2] do
    let l := (← line).toArray
    gaps := gaps.push ((Array.range (l.size / 2)).map fun i => (l[2 * i]!, l[2 * i + 1]! / 2, l[2 * i + 1]! % 2 == 1))
  let mut hides := #[]
  for _ in [0:n + 2] do hides := hides.push (← line).toArray
  let mut codes := #[]
  for _ in [0:n + 2] do codes := codes.push (← line).toArray
  let from' := first n
  let mut text := Array.mkEmpty (n + 2)
  let mut size := 0
  let listed ← match (← next).trimAscii.toString with
    | "listed" => pure true
    | "least" => pure false
    | _ => throw <| IO.userError "the file does not say where the potentials are"
  if listed then
    for a in [0:n + 2] do
      let l ← next
      let keep := a ≥ from' && most.all (size ≤ ·)
      if keep then size := size + l.utf8ByteSize
      text := text.push (if keep then l else "")
  let mut count := none
  let l ← next
  unless l.isEmpty do
    let [t, c, base, most, k] := nums l | throw <| IO.userError "bad bounds for few faults"
    let mut levels := #[]
    for _ in [0:n + 2] do levels := levels ++ (← line).toArray
    count := some ({ t, c, zero := base, most, k, H := 0, ones := 0, rows := .leaf }, levels)
  let bits (v : Nat) : Nat := if v = 0 then 0 else v.log2 + 1
  let shape : Shape := { n, m, δ, κ, kd := bits W + 3, kr := t + 3, k := 2 * bits (n + 2) + t + 3, t, s := 0, z := 0, B := 0, G := 0 }
  let F : File := { den, mechs, part, rest, mask, gauge, counts := counts.toArray, forest, shape, links, rows, order := none }
  return { C := { F, S := { W, ρ, kd, kr, s, k, z := 0, B := L, G := 0 }, e, f, stop := #[], text, count := none }
           M, K, cap, L, len, gaps, hides, codes, listed, count }

/-! ## Tables -/

/-- The largest slack at node `a`. -/
def FewestFile.top (C : FewestFile) (a : Nat) : Nat :=
  let S := C.C.F.shape
  (2 * C.C.e[a]! + S.κ + (S.δ - 1)) / S.δ

/-- What is needed to give each digit of a potential its own lane.  A digit has 24 bits, as in `unpack`.  To treat the digits one
by one would take most of the time of the loader, so here all of them move at once: first the upper half of the digits moves up,
then the upper half of each half, and so on. -/
structure Spreader where
  k : Nat
  /-- For each round the lower and the upper half of each block, and by how much the upper half moves. -/
  rounds : Array (Nat × Nat × Nat)
  ones : Nat
  mantissas : Nat

def Spreader.of (k size : Nat) : Spreader :=
  let m := size.log2 + 1
  { k, ones := repeated k 1 (2 ^ m), mantissas := repeated k (2 ^ 16 - 1) (2 ^ m),
    rounds := (Array.range m).map fun i =>
      let j := m - 1 - i
      let low := repeated (k * 2 ^ (j + 1)) (2 ^ (24 * 2 ^ j) - 1) (2 ^ i)
      (low, low <<< (24 * 2 ^ j), (k - 24) * 2 ^ j) }

/-- The same as `unpack`, for at most `size` digits.  The lanes must have at least 24 bits. -/
def Spreader.unpack (S : Spreader) (packed : Nat) : Nat := Id.run do
  let mut x := packed
  for (low, high, up) in S.rounds do x := (x &&& low) ||| ((x &&& high) <<< up)
  let mut out := x &&& S.mantissas
  for i in [0:8] do
    let bit := (x >>> (16 + i)) &&& S.ones
    unless bit = 0 do
      let move := out &&& (bit <<< S.k - bit)
      out := (out ^^^ move) ||| (move <<< 2 ^ i)
  return out

/-- The potentials of node `a` that the file lists, with all their lanes: those of its classes, and then those of its groups. -/
def FewestFile.potentials (C : FewestFile) (S : Spreader) (a : Nat) : Array Nat :=
  let k := C.C.S.k
  let top := C.top a
  let more := (S.ones &&& (2 ^ (k * (C.len[a]! - top - 1)) - 1)) <<< (k * (top + 1))
  let full (packed : Nat) : Nat :=
    let part := S.unpack packed
    part + part >>> (k * top) * more
  ((nums C.C.text[a]!).map full).toArray

/-- What follows from the links for all nodes: the distances to each node, the prices of the walks from each node, and for each
node the groups in which the gaps from the other nodes arrive. -/
structure Reach where
  col : Array Nat
  /-- `walk[a][k]` has the prices of the walks from `a` with `k + 1` faults. -/
  walk : Array (Array Nat)
  mem : Array Nat

def FewestFile.reach (C : FewestFile) : Reach := Id.run do
  let n := C.C.F.shape.n
  let kd := C.C.S.kd
  let kr := C.C.S.kr
  let t := C.C.F.shape.t
  let N := Web.of C.C
  let out := (N.colBlock 0 (n + 2)).1
  let farCol := out[n]!
  let at' (x a : Nat) : Nat := x >>> (kd * a) % 2 ^ kd
  let near := lanesOf kd (((Array.range (n + 1)).map fun b => at' out[b]! (n + 1)).push C.C.S.ρ)
  let col := (Array.range (n + 2)).map fun b =>
    if b = n then farCol else if b = n + 1 then near else out[b]! + at' farCol b <<< (kd * n)
  let mut walk := Array.replicate (n + 2) (#[] : Array Nat)
  let mut last := (Array.range (n + 2)).map fun a => 2 ^ t <<< (kr * a)
  let round := repeated kr (2 ^ t - 1) (n + 2)
  let mask := repeated kr (2 ^ (kr - t) - 1) (n + 2)
  for _ in [0:C.K] do
    let before := last
    last := mapAll (fun a l => if a = n then 0 else
      let sum := l.foldl (fun s (b, l) => if b = n + 1 then s else s + l.q * before[b]!) 0
      (if sum = 0 then 0 else ((sum + round) >>> t) &&& mask)) N.adj
    walk := walk.mapIdx fun a w => w.push last[a]!
  let mut mem := Array.replicate (n + 2) 0
  for h : a in [0:C.gaps.size] do
    for (x, g, _) in C.gaps[a] do mem := mem.modify x (· + 1 <<< (kd * a + g))
  return { col, walk, mem }

def shelf {α : Type} (f : Nat → α) : Shelf α :=
  ⟨f 0, f 1, f 2, f 3, f 4, f 5, f 6, f 7, f 8, f 9, f 10, f 11, f 12, f 13, f 14, f 15⟩

/-- **The least potentials that satisfy the inequalities**, for all nodes in the form of `FewestFile.potentials`: all numbers begin with
zero, and each turn replaces them by what the inequality at their node asks for, until nothing changes.  The nodes take their turns
from the far side to the near side, and each of them uses the newest numbers of the others.  The sums are those of
`FewestTables.spotOk`, with one number for all lanes of a row.  The result is `none` if the numbers do not settle. -/
def FewestFile.least (C : FewestFile) (R : Reach) : Option (Array (Array Nat)) := Id.run do
  let S := C.C.S
  let k := S.k
  let e := C.C.e
  let { n, δ, t, .. } := C.C.F.shape
  let lane (x a : Nat) : Nat := x >>> (S.kd * a) % 2 ^ S.kd
  -- what the gap from `a` to `c` costs, and what a run from `a` to `c` saves
  let cost (a c : Nat) : Nat := (S.ρ - lane R.col[a]! c + e[a]! - e[c]!) / δ
  let gain (a c : Nat) : Nat :=
    let x := lane R.col[a]! c
    let way := if x = 0 then e[a]! + e[c]! else min (e[a]! + e[c]!) (S.ρ - x)
    (way + e[c]! - e[a]! + δ - 1) / δ
  let ones := repeated k 1 C.L
  let round := ones * (2 ^ t - 1)
  let mask := ones * (2 ^ (k - t) - 1)
  let low (size : Nat) : Nat := 2 ^ (k * size) - 1
  -- the lanes above the largest slack repeat the last one
  let whole (a x : Nat) : Nat :=
    let top := C.top a
    x + x >>> (k * top) * ((ones &&& low (C.len[a]! - top - 1)) <<< (k * (top + 1)))
  let mut X := (Array.range (n + 2)).map fun a =>
    Array.replicate C.hides[a]!.size (if a = n then ones <<< S.s &&& low C.len[a]! else 0)
  let mut Y := C.codes.map fun l => Array.replicate l.size 0
  let arms := (Array.range (n + 2)).map fun a => C.C.F.rows[a]!.adj.toArray.map fun i =>
    let l := C.C.F.links[i]!
    let c := Tables.other l a
    (c, l.q, k * gain a c)
  let longs := (Array.range (n + 2)).map fun a => if a = n then #[] else
    let many := (R.walk[a]!.extract 1 C.K).foldl (· + ·) 0
    let last := R.walk[a]![C.K - 1]!
    ((entries S.kr (n + 2) many).filter (·.1 ≠ a)).map fun (c, m) => (c, m, last >>> (S.kr * c) % 2 ^ S.kr, k * gain a c)
  let gaps := (Array.range (n + 2)).map fun a => C.gaps[a]!.map fun (c, g, cut) => (c, g, cut, k * cost a c)
  let order := ((Array.range (n + 2)).filter (· ≠ n)).qsort fun a b => C.C.f[a]! < C.C.f[b]! || C.C.f[a]! = C.C.f[b]! && a < b
  -- the nodes that use the numbers of each node
  let mut users := Array.replicate (n + 2) (#[] : Array Nat)
  for a in order do
    let used := arms[a]!.map (·.1) ++ longs[a]!.map (·.1) ++ gaps[a]!.map (·.1)
    for c in used.foldl (fun l c => if l.contains c then l else l.push c) #[] do users := users.modify c (·.push a)
  let mut due : Array Bool := (Array.range (n + 2)).map (· != n)
  for _ in [0:1000] do
    unless due.contains true do return some <| (Array.range (n + 2)).map fun a => if a = n then X[a]! else X[a]! ++ Y[a]!
    for a in order do
      unless due[a]! do continue
      due := due.set! a false
      let size := C.top a + 1
      let mut changed := false
      let long := longs[a]!.foldl (fun sum (c, m, l, move) => sum + (m * X[c]![0]! + l * Y[c]![0]!) >>> move) 0
      for g in [0:Y[a]!.size] do
        let code := C.codes[a]![g]!
        let mut sum := long
        for h : i in [0:arms[a]!.size] do
          let (c, q, move) := arms[a]![i]
          let d := code >>> (6 * i) % 64
          unless d = 0 do sum := sum + (q * X[c]![d - 1]!) >>> move
        let row := whole a (((sum &&& low size) + (round &&& low size)) >>> t &&& mask)
        unless row = Y[a]![g]! do
          changed := true
          Y := Y.modify a (·.set! g row)
      let terms := gaps[a]!.map fun (c, g, cut, move) => (Y[c]![g]! + if cut then X[c]![0]! else 0) <<< move
      let all := terms.foldl (· + ·) (if a = n + 1 then Y[a]![0]! else 0)
      let close := min size ((C.C.f[a]! + e[a]! + δ - 1) / δ)
      let done := (ones <<< S.s &&& low (size - close)) <<< (k * close)
      for j in [0:X[a]!.size] do
        let sum := (bitsOf C.hides[a]![j]!).foldl (fun sum i => sum - terms[i]!) all
        let row := whole a ((sum &&& low close) + done)
        unless row = X[a]![j]! do
          changed := true
          X := X.modify a (·.set! j row)
      if changed then for b in users[a]! do due := due.set! b true
  return none

/-- The tables of node `a` with the potentials `P`. -/
def FewestFile.spot (C : FewestFile) (R : Reach) (P : Array Nat) (a : Nat) : Except String Spot := do
  let kd := C.C.S.kd
  let J := C.hides[a]!.size
  let G := if a = C.C.F.shape.n then 0 else C.codes[a]!.size
  unless P.size = J + G do throw s!"node {a} has {P.size} potentials instead of {J + G}"
  let mut hide := 0
  for j in [0:J] do
    for i in bitsOf C.hides[a]![j]! do hide := hide + 1 <<< (kd * C.gaps[a]![i]!.1 + j)
  return { e := C.C.e[a]!, f := C.C.f[a]!, len := C.len[a]!, J, G, col := R.col[a]!, hide, mem := R.mem[a]!,
           x := shelf fun j => if j < J then P[j]! else 0, y := shelf fun g => if g < G then P[J + g]! else 0
           walk := if a = C.C.F.shape.n then [] else R.walk[a]!.toList }

/-! ## Terms -/

/-- A list for the kernel. -/
partial def packOf (ty : Expr) (l : List Expr) : Expr := match l with
  | a :: b :: c :: d :: e :: f :: g :: h :: l => mkAppN (mkConst ``Pack.eight) #[ty, a, b, c, d, e, f, g, h, packOf ty l]
  | a :: l => mkApp3 (mkConst ``Pack.one) ty a (packOf ty l)
  | [] => mkApp (mkConst ``Pack.nil) ty

def shelfOf (ty : Expr) (f : Nat → Expr) : Expr :=
  mkAppN (mkConst ``Shelf.mk) (#[ty] ++ (Array.range 16).map f)

def slotExpr (j : Nat) : Expr := mkConst (``Slot ++ Name.mkSimple s!"s{j}")

def shelfExpr (e : Shelf Nat) : Expr :=
  let l := #[e.a0, e.a1, e.a2, e.a3, e.a4, e.a5, e.a6, e.a7, e.a8, e.a9, e.a10, e.a11, e.a12, e.a13, e.a14, e.a15]
  shelfOf nat fun i => lit l[i]!

def placeExpr (s : Spot) : Expr :=
  mkAppN (mkConst ``Spot.mk) #[lit s.e, lit s.f, lit s.len, lit s.J, lit s.G, lit s.col, lit s.hide, lit s.mem, shelfExpr s.x,
    shelfExpr s.y, natList s.walk]

def sizeOfSpot (s : Spot) : Nat :=
  let shelf (e : Shelf Nat) := [e.a0, e.a1, e.a2, e.a3, e.a4, e.a5, e.a6, e.a7, e.a8, e.a9, e.a10, e.a11, e.a12, e.a13, e.a14, e.a15]
  ([s.col, s.hide, s.mem] ++ s.walk ++ shelf s.x ++ shelf s.y).foldl (fun t v => t + bytesOf v) 200

/-- The tree of the tables of all nodes, as a term. -/
def spotTree (base : Name) (n : Nat) : Expr :=
  treeOf (mkConst ``Spot) ((Array.range (n + 2)).map fun a => mkConst (item base "place" a)) 0 (n + 2)

/-- For each node a proof that its tables are the entry of the tree.  The theorems that this needs are added if `add` is set. -/
def spotProofs (base : Name) (n : Nat) (add : Bool) : CommandElabM (Array Expr) :=
  allEntries (base ++ `placeAt) (mkConst ``Spot) (mkConst ``instInhabitedSpot) (mkConst (base ++ `places)) (spotTree base n) (n + 2) add

/-- Define the tables of the search, once those of all nodes are defined, and check their sizes. -/
def loadFewest (base : Name) (C : FewestFile) : CommandElabM Unit := do
  let n := C.C.F.shape.n
  let S := C.C.S
  define (base ++ `places) (mkApp (mkConst ``Tree) (mkConst ``Spot)) (spotTree base n)
  define (base ++ `guard₁) nat (lit (repeated S.kd (2 ^ (S.kd - 1)) (n + 2)))
  define (base ++ `guard₂) nat (lit (repeated S.kr (2 ^ (S.kr - 1)) (n + 2)))
  define (base ++ `guard₃) nat (lit (repeated S.k (2 ^ (S.k - 1)) C.L))
  define (base ++ `ones₁) nat (lit (repeated S.kd 1 (n + 2)))
  define (base ++ `ones₃) nat (lit (repeated S.k 1 C.L))
  define (base ++ `search) (mkConst ``FewestTables) (mkAppN (mkConst ``FewestTables.mk)
    (#[mkConst (base ++ `tables), mkConst (base ++ `places)] ++ #[S.W, C.M, S.ρ, C.K, S.kd, S.kr, S.k, S.s, C.cap, C.L].map lit ++
      #[`guard₁, `guard₂, `guard₃, `ones₁, `ones₃].map fun a => mkConst (base ++ a)))
  discard <| spotProofs base n true
  evaluate (base ++ `room) (mkApp (mkConst ``FewestTables.sizesOk) (mkConst (base ++ `search)))

/-- Define a reference to each node.  `there` comes from `spotProofs`. -/
def loadSpotRefs (base : Name) (C : FewestFile) (there : Array Expr) : CommandElabM Unit := do
  let T := mkConst (base ++ `search)
  for a in [0:C.C.F.shape.n + 2] do
    let bit := lit (C.C.S.kd * a)
    define (item base "ref" a) (mkApp (mkConst ``FewestTables.Ref) T) (mkAppN (mkConst ``FewestTables.Ref.mk)
      #[T, lit a, bit, mkConst (item base "place" a), mkApp2 (mkConst ``Eq.refl [1]) nat bit, there[a]!])

/-- The nodes where a longer run from `b` can end. -/
def longEnds (C : FewestFile) (b : Nat) (walk : Array Nat) : Array Nat :=
  let many := (walk.extract 1 C.K).foldl (· + ·) 0
  ((entries C.C.S.kr (C.C.F.shape.n + 2) many).filter (·.1 ≠ b)).map (·.1)

/-- Check the tables of the search at node `b`. -/
def loadFewestNode (base : Name) (C : FewestFile) (b : Nat) (longs : Array Nat) : CommandElabM Unit := do
  let n := C.C.F.shape.n
  let T := mkConst (base ++ `search)
  let ref := mkApp (mkConst ``FewestTables.Ref) T
  let arm := mkApp (mkConst ``FewestTables.Arm) T
  let gap := mkApp (mkConst ``FewestTables.Gap) T
  let refAt (a : Nat) : Expr := mkConst (item base "ref" a)
  let links := C.C.F.links
  let arms := C.C.F.rows[b]!.adj.map fun i => mkAppN (mkConst ``FewestTables.Arm.mk)
    #[T, lit i, mkConst (item base "link" i), refAt (Tables.other links[i]! b), mkConst (item base "link_eq" i)]
  let gaps (cuts : Bool) : List Expr := ((C.gaps[b]!.filter (·.2.2 == cuts)).map fun (x, g, _) =>
    mkApp3 (mkConst ``FewestTables.Gap.mk) T (refAt x) (slotExpr g)).toList
  let choices (g : Nat) : Expr := (List.range arms.length).foldr (init := mkConst ``Choices.nil) fun i l =>
    let d := C.codes[b]![g]! >>> (6 * i) % 64
    if d = 0 then mkApp (mkConst ``Choices.drop) l else mkApp2 (mkConst ``Choices.take) (slotExpr (d - 1)) l
  let pack (ty : Expr) : Expr := mkApp (mkConst ``Pack) ty
  define (item base "arms" b) (mkApp (mkConst ``List [0]) arm) (listOf arm arms)
  define (item base "inner" b) (pack gap) (packOf gap (gaps false))
  define (item base "cuts" b) (pack gap) (packOf gap (gaps true))
  define (item base "longs" b) (pack ref) (packOf ref (longs.map refAt).toList)
  define (item base "choices" b) (mkApp (mkConst ``Shelf) (mkConst ``Choices))
    (shelfOf (mkConst ``Choices) fun g => if g < C.codes[b]!.size then choices g else mkConst ``Choices.nil)
  evaluate (item base "node" b) (mkAppN (mkConst ``FewestTables.spotOk) (#[T, refAt (n + 1), refAt n, refAt b] ++
    #["arms", "inner", "cuts", "longs", "choices"].map fun a => mkConst (item base a b)))

/-- All nodes have passed the checks. -/
def loadAllSpots (base : Name) (C : FewestFile) : CommandElabM Unit := do
  let n := C.C.F.shape.n
  let T := mkConst (base ++ `search)
  let refAt (a : Nat) : Expr := mkConst (item base "ref" a)
  let near := refAt (n + 1)
  let far := refAt n
  let checked (b : Nat) : Expr := mkAppN (mkConst ``FewestTables.Checked.mk) (#[T, near, far, refAt b] ++
    #["arms", "inner", "cuts", "longs", "choices", "node"].map fun a => mkConst (item base a b))
  let eq (a : Nat) := mkApp2 (mkConst ``Eq.refl [1]) nat (lit a)
  prove (base ++ `nodes) (mkApp3 (mkConst ``FewestTables.Sites) T near far) (mkAppN (mkConst ``FewestTables.sites_of)
    #[T, near, far, lit (n + 2), eq (n + 2), mkConst (base ++ `sizes), mkConst (base ++ `joined), mkConst (base ++ `room),
      eq (n + 1), eq n, allOf (mkApp3 (mkConst ``FewestTables.Checked) T near far) checked 0 (n + 2)])

/-- The tables that say how many faults a failure needs. -/
def loadCounting (base : Name) (C : FewestFile) (O : CountTables) (rows : Array Nat) : CommandElabM Unit := do
  define (base ++ `counting) (mkConst ``CountTables) (mkAppN (mkConst ``CountTables.mk) (#[O.t, O.c, O.zero, O.most, O.k,
    repeated O.k (2 ^ (O.k - 1)) O.t, repeated O.k 1 O.t].map lit ++ #[treeOf nat (rows.map lit) 0 (C.C.F.shape.n + 2)]))
  evaluate (base ++ `scales) (mkApp2 (mkConst ``FewestTables.countSizes) (mkConst (base ++ `search)) (mkConst (base ++ `counting)))

/-- An argument of the tables of node `b`, as an earlier step has defined them. -/
def placeArg (base : Name) (b i : Nat) : CommandElabM Expr := do
  let some info := (← getEnv).find? (item base "place" b) | throwError "the tables of node {b} are missing"
  let some arg := (info.value?.map (·.getAppArgs)).bind (·[i]?) | throwError "the tables of node {b} are not as this command defines them"
  return arg

/-- The bound of the certificate, scaled by `2 ^ s`: the potential of the near side for its first class and the largest slack. -/
def FewestFile.value (C : FewestFile) (base : Name) : CommandElabM Nat := do
  let a := C.C.F.shape.n + 1
  let k := C.C.S.k
  let some (Expr.lit (.natVal x)) := (← placeArg base a 8).getAppArgs[1]? | throwError "the near side has no potentials"
  return x >>> (k * C.top a) % 2 ^ k

/-! ## Steps -/

/-- The tables of the nodes. -/
def FewestFile.placesStep (C : FewestFile) (s : Steps) : CommandElabM Bool := do
  let n := C.C.F.shape.n
  let mut a ← firstMissing s.base "place" 0 (n + 2)
  if a = n + 2 then return true
  -- the part has not read all potentials, and none if it began before the steps for the circuit were done: the next one goes on
  if C.listed && C.C.text[a]!.isEmpty then return false
  let R ← s.meter.find "neighbourhoods" fun _ => C.reach
  let least ← if C.listed then pure #[] else
    match ← s.meter.find "potentials" fun _ => C.least R with
      | some P => pure P
      | none => throwError "the noise is too strong: the potentials do not settle"
  let S := Spreader.of C.C.S.k ((Array.range (n + 2)).foldl (fun t a => max t (C.len[a]!)) 1)
  while a < n + 2 do
    if C.listed && C.C.text[a]!.isEmpty then return false
    let P ← if C.listed then s.meter.find "potentials" fun _ => C.potentials S a else pure least[a]!
    let spot ← match ← s.meter.find "neighbourhoods" fun _ => C.spot R P a with
      | .ok spot => pure spot
      | .error e => throwError e
    unless ← s.meter.take (sizeOfSpot spot) do return false
    s.meter.timed "tables" (define (item s.base "place" a) (mkConst ``Spot) (placeExpr spot))
    a := a + 1
  return true

/-- The tables of the search and the references to the nodes. -/
def FewestFile.searchStep (C : FewestFile) (s : Steps) : CommandElabM Bool := do
  let n := C.C.F.shape.n
  unless ← s.has `room do
    unless ← s.meter.take (600 * n + (n + 2) * C.C.S.kd / 4) do return false
    s.meter.timed "tables" (loadFewest s.base C)
  if (← firstMissing s.base "ref" 0 (n + 2)) = n + 2 then return true
  unless ← s.meter.take (1000 * n) do return false
  s.meter.timed "tables" (do loadSpotRefs s.base C (← spotProofs s.base n false))
  return true

/-- The prices of the walks from node `b`, and the size of its tables, as an earlier step has defined them. -/
def walksOf (base : Name) (b : Nat) : CommandElabM (Array Nat) := do
  return natsOf (← placeArg base b 10)

/-- An upper bound for the size of the tables of node `a`. -/
def FewestFile.spotBytes (C : FewestFile) (a : Nat) : Nat :=
  let S := C.C.S
  ((C.C.F.shape.n + 2) * (3 * S.kd + C.K * S.kr) + (C.hides[a]!.size + C.codes[a]!.size) * C.len[a]! * S.k) / 8 + 1000

/-- The checks at the nodes.  The tables of a node that an imported file has defined come into memory when a check reads them for
the first time. -/
def FewestFile.nodesStep (C : FewestFile) (s : Steps) : CommandElabM Bool := do
  let n := C.C.F.shape.n
  let mut b ← firstMissing s.base "node" 0 (n + 2)
  if b = n + 2 then return true
  let env ← getEnv
  let mine (a : Nat) : Bool := (env.getModuleIdxFor? (item s.base "place" a)).isNone
  let mut read : Std.HashSet Nat := {}
  while b < n + 2 do
    let longs := longEnds C b (← walksOf s.base b)
    let ends := C.C.F.rows[b]!.adj.map fun i => Tables.other C.C.F.links[i]! b
    let mut new := #[]
    for a in #[b, n, n + 1] ++ ends.toArray ++ C.gaps[b]!.map (·.1) ++ longs do
      unless mine a || read.contains a || new.contains a do new := new.push a
    let size := new.foldl (fun t a => t + C.spotBytes a) 0
    unless ← s.meter.take (100 * (C.gaps[b]!.size + longs.size) + 200 * ends.length + 3000) size (4 * C.spotBytes b) do return false
    read := read.insertMany new
    s.meter.timed "nodes" (loadFewestNode s.base C b longs)
    b := b + 1
  return true

/-- Check the tables that say how many faults a failure needs, one piece of the links and nodes after the other. -/
def FewestFile.countStep (C : FewestFile) (s : Steps) (O : CountTables) (rows : Array Nat) : CommandElabM Bool := do
  let n := C.C.F.shape.n
  let m := C.C.F.shape.m
  if ← s.has `leveled then return true
  unless ← s.has `scales do
    unless ← s.meter.take (300 * n) do return false
    s.meter.timed "count" (loadCounting s.base C O rows)
  let args := #[mkConst (s.base ++ `search), mkConst (s.base ++ `counting)]
  let count := (max m (n + 2) + 255) / 256
  for j in [(← firstMissing s.base "piece" 0 count):count] do
    -- by measurement the kernel needs this much for each link
    unless ← s.meter.take 1000 (256 * 160000) do return false
    s.meter.timed "count" (evaluate (item s.base "piece" j) (mkAppN (mkConst ``FewestTables.countPiece) (args.push (lit j))))
  let piece := mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool) (mkAppN (mkConst ``FewestTables.countPiece) (args.push (.bvar 0))) (mkConst ``Bool.true)
  prove (s.base ++ `leveled) (mkAppN (mkConst ``FewestTables.Counts) args) (mkAppN (mkConst ``FewestTables.Counts.of) (args ++
    #[mkConst (s.base ++ `scales), lit count, allOf (.lam `j nat piece .default) (fun j => mkConst (item s.base "piece" j)) 0 count,
      mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) (mkConst ``Bool.true)]))
  return true

/-- State the table of chains: `name.proper` and `name.chains`, for the decoder that gets the detectors of the certificate. -/
def chainsClaim (base : Name) (value s mask κ : Nat) : CommandElabM Unit := do
  let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
  let (_, hi, _, _) ← claimTerms base value s 0
  elabCommand <| ← `(/-- The circuit is a circuit with noise. -/
    theorem $(id `proper) : Circuit.Proper $(id `circuit) := Circuit.proper_of_all (by decide +kernel))
  let type ← if κ = 0 then `(Circuit.Chains $(id `circuit) $(id `graph) $(Syntax.mkNatLit mask) $hi)
    else `(Circuit.Chains $(id `circuit) $(id `graph) $(Syntax.mkNatLit mask) $hi $(Syntax.mkNatLit κ))
  elabCommand <| ← `(/-- The table of chains, with its total. -/
    noncomputable def $(id `chains) : $type :=
      FewestTables.circuit_chains $(id `nodes) $(id `checked) $(id `proper) rfl rfl (by decide +kernel))

/-- Load a certificate for a circuit, or as much of it as the limit allows. -/
def loadFewestCircuit (name : Ident) (stim path : StrLit) (limit : Option Limit) : CommandElabM Unit := inTurn do
  let base := (← getCurrNamespace) ++ name.getId
  let meter ← Meter.new limit
  let env ← getEnv
  -- the potentials are needed where tables of nodes are missing
  let first (n : Nat) : Nat := if limit.isSome && !env.contains (base ++ `joined) then n + 2 else Id.run do
    let mut a := 0
    while a < n + 2 && env.contains (item base "place" a) do a := a + 1
    return a
  let C ← meter.timed "files" do (fewestFile (!env.contains (base ++ `checked)) first (limit.map (·.bytes / 4))).run (← Lines.of path.getString)
  meter.read.set (C.C.text.foldl (fun t l => t + l.utf8ByteSize) 0)
  let s : Steps := { base, meter, C := C.C }
  let circuit ← IO.mkRef none
  unless ← s.circuit stim circuit do return ← meter.stop false
  meter.mark "tables"
  unless ← C.placesStep s do return ← meter.stop false
  meter.mark "search"
  unless ← C.searchStep s do return ← meter.stop false
  meter.mark "nodes"
  unless ← C.nodesStep s do return ← meter.stop false
  meter.mark "count"
  if let some (O, rows) := C.count then
    unless ← C.countStep s O rows do return ← meter.stop false
  meter.mark "end"
  -- a part leaves the claim to the command without a limit
  if limit.isSome then return ← meter.stop true
  unless ← s.has `nodes do meter.timed "claim" (loadAllSpots base C)
  let κ := C.C.F.shape.κ
  let value ← C.value base
  let (top, ten) ← meter.timed "claim" (circuitClaim base ``FewestTables.circuit_bound value C.C.S.s κ)
  meter.timed "claim" (chainsClaim base value C.C.S.s C.C.F.mask κ)
  if let some (O, _) := C.count then meter.timed "claim" do
    let args := #[mkConst (base ++ `search), mkConst (item base "ref" (C.C.F.shape.n + 1)), mkConst (item base "ref" C.C.F.shape.n),
      mkConst (base ++ `counting)]
    unless ← s.has `counted do
      prove (base ++ `counted) (mkAppN (mkConst ``FewestTables.Counted) args)
        (mkAppN (mkConst ``FewestTables.Counted.mk) (args ++ #[mkConst (base ++ `nodes), mkConst (base ++ `leveled)]))
    scaledClaim base ``FewestTables.circuit_scaled value C.C.S.s κ O.t
  let faults := match C.count with
    | some (O, _) => s!"at least {O.t} faults in a failure; "
    | none => ""
  logInfo m!"logical error rate at most {top}/{ten}; {faults}milliseconds: {← meter.report}"

/-- Load a certificate for a detector error model. -/
def loadFewestModel (name : Ident) (path : StrLit) : CommandElabM Unit := inTurn do
  let base := (← getCurrNamespace) ++ name.getId
  let meter ← Meter.new none
  let C ← meter.timed "files" do (fewestFile).run (← Lines.of path.getString)
  let s : Steps := { base, meter, C := C.C }
  discard <| s.links (pure C.C.F)
  meter.timed "statement" (loadStatement base C.C.F)
  evaluate (base ++ `joined) (mkApp (mkConst ``Tables.linksOk) (mkConst (base ++ `tables)))
  discard <| C.placesStep s
  discard <| C.searchStep s
  discard <| C.nodesStep s
  loadAllSpots base C
  let (top, ten) ← meter.timed "claim" (modelClaim base ``FewestTables.ler_le (← C.value base) C.C.S.s C.C.F.shape.κ)
  logInfo m!"logical error rate at most {top}/{ten}; milliseconds: {← meter.report}"

/-- Leave a certificate with another format to the other rules of a command. -/
def ifFewest (path : StrLit) (load : CommandElabM Unit) : CommandElabM Unit := do
  unless (← formatOf path) == "chain 6" do throwUnsupportedSyntax
  withLargeProofs load

/-! The commands for certificates load this format too. -/

elab_rules : command
  | `(circuit_certificate $name $stim $path $[$limit]?) => atomically do ifFewest path <| loadFewestCircuit name stim path (readLimit limit)

elab_rules : command
  | `(chain_certificate $name $path) => atomically do ifFewest path <| loadFewestModel name path

end LerProof.Load
