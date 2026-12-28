import LerProof.LoadSymptoms
import LerProof.SoundCluster
import LerProof.SoundClosings
import LerProof.Faults
/-!
# Certificates for quantum LDPC codes

The command `cluster_certificate name "circuit.stim" "file.cert"` proves upper bounds on the logical error rate of a circuit
whose faults flip up to seven detectors.  It defines

* `name.circuit`: the circuit in the Stim file;
* `name.graph`: its symptoms, that is, the different effects of its faults, as edges that all have the weight one.  So
  `MinWeight name.graph D` says that the decoder `D` explains each syndrome with the fewest symptoms;
* `name.number`: how many irreducible logical operators there can be of each size,

and proves

    theorem name.counts (w : Nat) : name.graph.AtMost w (name.number w)
    theorem name.distance {z : Choice} (h : name.graph.Logical z) : d ≤ name.graph.size z
    theorem name.bound {D : Nat → Nat} (h : MinWeight name.graph D) : name.circuit.ler D ≤ hi

The bound falls with the error rate.  The certificate lists some factors `r` below one.  For each of them the command proves
that `r` times weaker noise has a smaller logical error rate, and it proves how the bound depends on `r`:

    theorem name.at1 {D : Nat → Nat} (h : MinWeight name.graph D) {C : Circuit}
        (weak : C.Below r name.circuit) : C.ler D ≤ hi1
    theorem name.scaled {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {D : Nat → Nat} (h : MinWeight name.graph D) {C : Circuit}
        (weak : C.Below r name.circuit) (top : Nat) : C.ler D ≤ unionBound (r * q) (r * T) top name.number

    theorem name.falls {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {D : Nat → Nat} (h : MinWeight name.graph D) {C : Circuit}
        (weak : C.Below r name.circuit) : C.ler D ≤ r ^ t * hi
    theorem name.corrects {D : Nat → Nat} (h : MinWeight name.graph D) : name.circuit.Corrects D (t - 1)

where `q` is the largest probability of a symptom, `T` is the sum of the probabilities of all symptoms, and `t` is half of
the distance, rounded up.  For a number `r` that is not in the certificate, `Cluster.unionBound_le` turns `name.scaled` into
a number.

## How it works

`Cycles` explains the search for logical operators, `Forest` the program that the kernel runs, `ForestTables` the tables of
this program, and `Symmetry` how a search from a few start edges says something about all edges.  A long search is cut into
pieces, with one theorem for each piece.  The loader follows the plan of the certificate once, with a function that does the
same as `Forest.eval` (`follow`).  So it knows the state in which a piece begins and the value that the piece has, and the
kernel evaluates each piece only once.  The kernel keeps all numbers of a piece until it is done, and a state has some bits
for each edge.  So the pieces are smaller if there are many edges.

**Large certificates.**  The same work can be spread over several modules, so that each of them needs less memory, and so
that the searches can run at the same time.  The first one has the command `cluster_tables name "file.cert"`.  Each of some
others imports it and does the searches from the start edges number `lo … hi - 1` with
`cluster_searches name "file.cert" lo hi`.  The last one imports all of these and has
`cluster_claims name "circuit.stim" "file.cert"`, which proves the theorems above.

## The file

All numbers are hexadecimal.  The first line has eight numbers: the numbers of detectors and of observables, the size `W` up
to which cycles are searched, and the numbers of edges, of extra edges, of symmetries, of start edges, and of bounds.  Then
there are

* a line for each edge: the mask of the observables that it flips, and its detectors in ascending order.  The edges are the
  symptoms of the circuit in any order.  The extra edges follow, which are needed only for the symmetries;
* four lines for each symmetry: the image of each edge, the image of each detector, for each detector the observables that
  are flipped once more if it is flipped, and the image of each observable.  The last two are masks;
* two lines for each start edge.  The first line has the edge, the value of the search (`cycleAt`, `stopAt` and `otherAt`),
  and how many stops the walk makes along each symmetry (`Orbits.walk`).  The second line is the plan;
* a line `u v top x y` for each bound: for noise that is `u / v` times as strong as in the circuit, the logical error rate is
  at most `x / y`, where logical operators up to the size `top` are counted.  The first one is for the circuit itself;
* nothing else, or a part about small cycles, which makes the bounds better (`Closings`).  Let `g` be the size of the
  smallest cycles.  The part begins with a line `L b₀ … b_L`: at most `b_l` cycles contain a given set of edges and have
  exactly `l` more.  Then there is a line for each size from `g` up to the smaller of `2 L` and `2 g - 1`.  It has `L`
  numbers: at most so many cycles of this size contain the same `1 … L` edges, if no cycle has more than half of its
  edges among them (`Graph.Tight`).  Then there is a line for each start edge and each of these sizes, with the number
  of all cycles of this size through this edge, and the edges of these cycles, one cycle after the other.  The edges of
  a cycle are in ascending order.  The cycles are in the order of their largest edges, then of the second largest, etc.

**The plan** says what `Forest.Plan` says, except for what the loader can compute itself.  It begins after the start edge.  A
state is a violated detector, where the search goes on, then a list of the edges that are tried, and then a number that tells
why no others have to be tried.  The entry for an edge `e` is one of

* `8 e + 1`: a cycle ends with `e`;
* `8 e + 2`, `8 t + n` and `n` edges: the search stops after `e`, and only these free edges have more than `t` violated
  detectors;
* `8 e + 3`, and then the state after `e`: the search goes on there;
* `8 e + 4`, `c`, `8 t + d`: the search gets stuck at the violated detector `c`, because free edges have at most `t` violated
  detectors, and those at `c` have at least `d` fewer;
* `8 e + 5`, `f`, `t`: a cycle ends with the edge `f` after `e`, and without `f` the search stops because of `t`.

A number `8 (64 + c)` in this list says that the edges after it are at the violated detector `c`.  The number at the end is 0
if all free edges at the detector were tried.  Otherwise it is `8 (8 t + d)`, with the same meaning as above.
-/
namespace LerProof.LoadCluster
open DecoderProof
open Load Lean Elab Command
open Forest (Cand Site Shelf Levels Plan Known Masks tagOf cycleAt otherAt stopAt)

/-! ## The file -/

/-- A symmetry: the images of the edges and the edge that has each image, the images of the detectors, the observables that
are flipped once more together with a detector, and the images of the observables. -/
structure Move where
  edge : Array Nat
  back : Array Nat
  det : Array Nat
  more : Array Nat
  obs : Array Nat
deriving Inhabited

/-- A start edge, the value of its search, the number of stops along each symmetry, and the line with the plan.  Plans can
have millions of numbers, so they are read one after the other when they are needed. -/
structure Root where
  edge : Nat
  value : Nat
  stops : List Nat
  plan : String
deriving Inhabited

/-- The logical error rate is at most `x / y` if the noise is `u / v` times as strong. -/
structure Claim where
  u : Nat
  v : Nat
  top : Nat
  x : Nat
  y : Nat
deriving Inhabited

/-- What is in the file.  The first `own` edges are the symptoms, the others are extra edges. -/
structure File where
  m : Nat
  k : Nat
  W : Nat
  own : Nat
  edges : Array Edge
  moves : Array Move
  roots : Array Root
  claims : Array Claim
  /-- the lines about small cycles, see `readSmall` -/
  more : Array (List Nat) := #[]

/-- The mask of all bits below `k`. -/
def below (k : Nat) : Nat := 2 ^ k - 1

/-- The hexadecimal numbers in a line, like `nums`, but with less memory for long lines. -/
partial def numbers (line : String) : Array Nat :=
  let b := line.toUTF8
  let rec go (i x : Nat) (inside : Bool) (out : Array Nat) : Array Nat :=
    if i ≥ b.size then if inside then out.push x else out else
      let c := (b.get! i).toNat
      if c ≤ 32 then go (i + 1) 0 false (if inside then out.push x else out)
      else go (i + 1) (16 * x + (if c ≤ 57 then c - 48 else (c ||| 32) - 87)) true out
  go 0 0 false #[]

/-- Read an edge, and see whether the theory covers it. -/
def readEdge (m k j : Nat) (l : List Nat) : Except String Edge := do
  let mask :: D := l | throw s!"edge {j} is missing"
  if D.isEmpty then throw s!"edge {j} has no detector"
  if D.length > 7 then throw s!"edge {j} has {D.length} detectors, and at most 7 are possible"
  unless (D.zip D.tail).all (fun (a, b) => a < b) && D.all (· < m) do throw s!"edge {j} has wrong detectors: {D}"
  if mask >>> k ≠ 0 then throw s!"edge {j} flips observables that do not exist"
  return { w := 1, D, L := bitsOf mask }

/-- Read a symmetry of `n` edges, `m` detectors and `k` observables from four lines. -/
def readMove (n m k q : Nat) (l : Array (List Nat)) : Except String Move := do
  let row (i size limit : Nat) (what : String) : Except String (Array Nat) := do
    let a := l[i]!.toArray
    unless a.size = size && a.all (· < limit) do throw s!"symmetry {q} has a wrong table for {what}"
    return a
  let edge ← row 0 n n "the edges"
  let mut back := Array.replicate n 0
  for h : i in [0:edge.size] do back := back.set! edge[i] i
  return { edge, back, det := ← row 1 m m "the detectors", more := ← row 2 m (2 ^ k) "the observables of the detectors",
           obs := ← row 3 k (2 ^ k) "the observables" }

/-- Read a certificate.  The errors say what is outside of the limits of the theory. -/
def readFile (text : String) : Except String File := do
  let lines := (text.trimAscii.toString.splitOn "\n").toArray
  let row (i : Nat) := nums lines[i]!
  let [m, k, W, own, extra, s, r, c] := row 0 | throw "the first line should have eight numbers"
  let n := own + extra
  let size := 1 + n + 4 * s + 2 * r + c
  unless size ≤ lines.size do throw s!"the file has {lines.size} lines instead of {size}"
  let more := (lines.extract size lines.size).map nums
  if n ≥ 65535 then throw s!"{n} edges, and less than 65535 are possible"
  if m = 0 || m ≥ 65536 then throw s!"{m} detectors, and between 1 and 65535 are possible"
  if k > 1000 then throw s!"{k} observables, and at most 1000 are possible"
  if W < 2 || W > 80 then throw s!"a search for cycles with up to {W} edges, and between 2 and 80 are possible"
  if r = 0 then throw "there is no start edge"
  let edges ← (Array.range n).mapM fun j => readEdge m k j (row (1 + j))
  let moves ← (Array.range s).mapM fun q => readMove n m k q ((Array.range 4).map fun i => row (1 + n + 4 * q + i))
  let roots ← (Array.range r).mapM fun i => do
    let edge :: value :: stops := row (1 + n + 4 * s + 2 * i) | throw s!"start edge {i} is missing"
    unless edge < n && stops.length = s && stops.foldl (fun x t => x * max t 1) 1 ≤ 1000000 do
      throw s!"start edge {i} is wrong"
    return { edge, value, stops, plan := lines[2 + n + 4 * s + 2 * i]! }
  let claims ← (Array.range c).mapM fun i => do
    let [u, v, top, x, y] := row (1 + n + 4 * s + 2 * r + i) | throw s!"bound {i} should have five numbers"
    unless u ≤ v && 0 < v && 0 < y do throw s!"bound {i} is not for weaker noise"
    if top > 1000 then throw s!"bound {i} counts logical operators up to the size {top}, and at most 1000 is possible"
    return { u, v, top, x, y }
  unless claims[0]?.any fun c => c.u = c.v do throw "the first bound should be for the circuit itself"
  return { m, k, W, own, edges, moves, roots, claims, more }

/-! ## The numbers in the tables -/

/-- The numbers in the tables, for the kernel and for the loader itself: those of `Layout` and `Masks`, and then those of
each detector and of each edge.  An entry of a table (`Site`) also has some others that follow from these. -/
structure Grid where
  W : Nat
  m : Nat
  po : Nat
  pe : Nat
  /-- the number of bits for each edge -/
  w : Nat
  /-- the largest number of edges at a detector -/
  most : Nat
  masks : Masks
  /-- for each detector: its bit, twice its unit, and a one for each edge there -/
  bit : Array Nat
  twice : Array Nat
  ones : Array Nat
  /-- for each edge: the bits of its detectors, the observables, and what is added -/
  dets : Array Nat
  flips : Array Nat
  add : Array Nat

/-- The lowest bit for the edge `j`, and its flag. -/
def Grid.place (N : Grid) (j : Nat) : Nat := N.pe + N.w * j
def Grid.flag (N : Grid) (j : Nat) : Nat := 8 <<< N.place j

/-- Compute these numbers.  A field has at least 5 bits, and more if the edges at a detector cannot be counted with 5
bits. -/
def gridOf (F : File) : Grid := Id.run do
  let n := F.edges.size
  let mut degree := Array.replicate F.m 0
  for g in F.edges do
    for c in g.D do degree := degree.modify c (· + 1)
  let most := degree.foldl max 0
  let w := max 5 ((most + 1).log2 + 1)
  let po := 64 + F.m
  let pe := (po + 8 * F.k + 3 + (w - 1)) / w * w - 3
  let mut ones := Array.replicate F.m 0
  for h : j in [0:n] do
    let one := 1 <<< (pe + w * j)
    for c in F.edges[j].D do ones := ones.modify c (· + one)
  let unit := ones.mapIdx fun c x => 1 + tagOf c <<< 16 + 1 <<< (64 + c) + x
  let flips := F.edges.map fun g => g.L.foldl (fun x i => x + 1 <<< (po + 8 * i)) 0
  let all := repeated w 1 n <<< pe
  return {
    W := F.W, m := F.m, po, pe, w, most, ones, flips
    bit := (Array.range F.m).map fun c => 1 <<< (64 + c), twice := unit.map (2 * ·)
    masks := { edges := 2 * all, observables := repeated 8 1 F.k <<< po, bad := 2 ^ (32 * (3 * F.W + 3)), ones := all
               test := 2 ^ 15 + 16 * all, detectors := below F.m <<< 64, count := below w }
    dets := F.edges.map fun g => g.dets <<< 64
    add := F.edges.mapIdx fun j g => g.D.foldl (fun x c => x + unit[c]!) flips[j]! }

/-! ## Terms -/

/-- Where the parts of a certificate are: `base` has the names for the user, and `base.pass` everything else. -/
structure Names where
  base : Name

/-- The prefix of the names for everything else. -/
def Names.sub (N : Names) : Name := N.base ++ `pass

/-- The constant `base.a`. -/
def Names.top (N : Names) (a : Name) : Expr := mkConst (N.base ++ a)

/-- The constant `base.pass.a`. -/
def Names.own (N : Names) (a : Name) : Expr := mkConst (N.sub ++ a)

/-- The constant with the number `i` in the series `base.pass.a`. -/
def Names.nth (N : Names) (a : String) (i : Nat) : Expr := mkConst (item N.sub a i)

/-- The proof of `b = true` by evaluation of `b`. -/
def yes : Expr := mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) (mkConst ``Bool.true)

/-- The proof of `a = b` by evaluation of `b`, if the result is `a`. -/
def refl (ty a : Expr) : Expr := mkApp2 (mkConst ``Eq.refl [1]) ty a

/-- The first line of an error message. -/
def firstLine (err : Exception) : CommandElabM String :=
  return ((← err.toMessageData.toString).splitOn "\n").headD ""

/-- Add the constant `n`, for which the kernel has to evaluate a check.  If this is false, the error says in one line what is
wrong. -/
def expect (n : Name) (wrong : String) (add : CommandElabM Unit) : CommandElabM Unit := do
  try add catch err =>
    let line ← firstLine err
    if ["declaration", "application"].any fun what => line.startsWith s!"(kernel) {what} type mismatch" then
      throwError "{wrong} (the check {n} fails)"
    throwError "the check {n} was not finished: {line}"

/-- Have the kernel evaluate a check, as the theorem `n`. -/
def check (n : Name) (e : Expr) (wrong : String) : CommandElabM Unit := expect n wrong (evaluate n e)

/-- Add a theorem or a definition that follows from others.  Its type is the one that the term has, or the given one. -/
def conclude (n : Name) (proof : MetaM Expr) (type : Option Expr := none) : CommandElabM Unit := do
  let (type, proof) ← liftTermElabM do
    let proof ← instantiateMVars (← proof)
    return (← instantiateMVars (← type.getDM (Meta.inferType proof)), proof)
  prove n type proof

/-- Add a definition, and return its constant. -/
def introduce (n : Name) (type val : Expr) : CommandElabM Expr := do
  define n type val
  return mkConst n

/-- The search tree with the entries `lo … hi - 1`. -/
partial def shelfExpr (ty : Expr) (entry : Nat → Expr) (lo hi : Nat) : Expr :=
  if hi ≤ lo + 1 then mkApp2 (mkConst ``Shelf.leaf) ty (entry lo) else
    let mid := (lo + hi) / 2
    mkAppN (mkConst ``Shelf.node) #[ty, lit mid, shelfExpr ty entry lo mid, shelfExpr ty entry mid hi]

/-- The same for numbers, as `Symmetry` needs it. -/
partial def indexExpr (a : Array Nat) (lo hi : Nat) : Expr :=
  if hi ≤ lo + 1 then mkApp (mkConst ``Symmetry.Index.one) (lit a[lo]!) else
    let mid := (lo + hi) / 2
    mkApp3 (mkConst ``Symmetry.Index.node) (lit mid) (indexExpr a lo mid) (indexExpr a mid hi)

/-! ## The graph and its tables -/

/-- Edges `lo … hi - 1` of the graph with the extra edges, as a constant. -/
structure Piece where
  lo : Nat
  hi : Nat
  edges : Expr
deriving Inhabited

/-- The number of edges that are checked in one theorem. -/
def edgesPer : Nat := 32

/-- The number of detectors that are checked in one theorem. -/
def sitesPer : Nat := 64

/-- Everything that later steps need: the file, the numbers in the tables, the pieces of the graph and of the extra edges,
and the constants that are used most often. -/
structure Setting where
  file : File
  grid : Grid
  names : Names
  inner : Array Piece
  outer : Array Piece
  /-- the layout, the graph with the extra edges, and the masks -/
  X : Expr
  G : Expr
  M : Expr
  /-- the types of the detectors and edges and of the known states in a plan -/
  D : Expr
  K : Expr
  /-- the constants for the detectors and for the edges in a plan, and the literals up to 7 -/
  detector : Array Expr
  edge : Array Expr
  small : Array Expr
  /-- the empty list, the lists with one detector, and the functions that put a detector or an edge in front of a list -/
  empty : Expr
  single : Array Expr
  before : Array Expr
  ahead : Array Expr
  /-- the constructors of a plan with their first arguments.  There are eight in a row for each edge in `plain`, `stop` and
  `light`, one for each `t`; `light` is `stop` without heavy edges.  For each detector there are 64 in a row in `stuck`, and
  there are 64 in `low`. -/
  last : Expr
  low : Array Expr
  turn : Array Expr
  plain : Array Expr
  stop : Array Expr
  light : Array Expr
  stuck : Array Expr
  cycle : Array Expr
  close : Array Expr
  go : Array Expr
  known : Array Expr

/-- The tables of the detectors and of the edges as functions. -/
def Setting.sites (S : Setting) : Expr := mkApp2 (mkConst ``Shelf.get) (mkConst ``Site) (S.names.own `sites)
def Setting.entries (S : Setting) : Expr := mkApp2 (mkConst ``Shelf.get) (mkConst ``Site) (S.names.own `entries)

/-- Compute the setting from the file.  The constants in it are only names.  `loadGraph` and `loadTables` define them. -/
def settingOf (F : File) (N : Names) : Setting :=
  let grid := gridOf F
  let (X, G, M) := (N.own `layout, N.own `all, N.own `masks)
  let D := mkApp3 (mkConst ``Forest.Spot) X G (lit grid.most)
  let K := mkApp2 (mkConst ``Cluster.Done) X G
  let cut (lo hi : Nat) (stem : String) : Array Piece := (Array.range ((hi - lo + edgesPer - 1) / edgesPer)).map fun i =>
    { lo := lo + i * edgesPer, hi := min hi (lo + (i + 1) * edgesPer), edges := N.nth stem i }
  let detector := (Array.range F.m).map (N.nth "detector")
  let edge := (Array.range F.edges.size).map (N.nth "edge")
  let small := (Array.range 8).map lit
  let empty := nil D
  let ahead := mkApp (mkApp (mkConst ``List.cons [0]) D)
  let before := detector.map ahead
  let each (name : Name) (l : Array Expr) : Array Expr := l.map (mkApp (mkApp2 (mkConst name) D K))
  let eight (l : Array Expr) : Array Expr := l.flatMap fun e => small.map (mkApp e)
  let stop := eight (each ``Plan.stop edge)
  let reasons := eight (each ``Plan.stuck small)
  { file := F, grid, names := N, inner := cut 0 F.own "edges", outer := cut F.own F.edges.size "extra", X, G, M, D, K
    detector, edge, small, empty, single := before.map (mkApp · empty), before, ahead := edge.map ahead
    last := mkApp2 (mkConst ``Plan.done) D K, low := eight (each ``Plan.low small)
    turn := each ``Plan.turn detector, plain := eight (each ``Plan.plain edge), stop
    light := stop.map (mkApp · empty), stuck := detector.flatMap fun c => reasons.map (mkApp · c)
    cycle := each ``Plan.cycle edge, close := each ``Plan.close edge, go := each ``Plan.go edge
    known := each ``Plan.known edge }

/-- Define `base.graph` and `base.extra`, piece by piece, and what the tables have in common. -/
def loadGraph (S : Setting) : CommandElabM Unit := do
  let (F, N, a) := (S.file, S.names, S.grid.masks)
  let graph := mkConst ``Graph
  let join (lo hi : Nat) (stem : String) : CommandElabM Expr := do
    return (← pieces N.sub stem (mkConst ``Edge) ((F.edges.extract lo hi).map edgeExpr) edgesPer).2
  define (N.base ++ `graph) graph (← join 0 F.own "edges")
  define (N.base ++ `extra) graph (← join F.own F.edges.size "extra")
  define (N.sub ++ `all) graph (append (mkConst ``Edge) (N.top `graph) (N.top `extra))
  define (N.sub ++ `layout) (mkConst ``Forest.Layout) (mkAppN (mkConst ``Forest.Layout.mk)
    (#[F.W, F.m, F.k, S.grid.po, S.grid.pe, S.grid.w].map lit |>.push (mkConst ``tagOf)))
  define (N.sub ++ `masks) (mkConst ``Masks) (mkAppN (mkConst ``Masks.mk)
    (#[a.edges, a.observables, a.bad, a.ones, a.test, a.detectors, a.count].map lit))

/-- Check that the edges of the graph are the symptoms of the circuit, and prove `base.same`. -/
def loadSame (S : Setting) : CommandElabM Unit := do
  check (S.names.sub ++ `alike) (mkApp2 (mkConst ``Cluster.alikeOk) (S.names.top `symptoms) (S.names.top `graph))
    "the symptoms of the circuit are not the edges in the certificate"
  let equal (a f : Name) := mkApp3 (mkConst ``Eq [1]) (mkApp (mkConst ``List [0]) nat) (S.names.top a)
    (mkApp4 (mkConst ``List.map [0, 0]) (mkConst ``Edge) nat (mkConst f) (S.names.top `graph))
  prove (S.names.base ++ `same) (mkApp2 (mkConst ``And) (equal `dets ``Edge.dets) (equal `obs ``Edge.obs))
    (mkApp3 (mkConst ``Cluster.same_of_alike) (S.names.top `symptoms) (S.names.top `graph) (S.names.own `alike))

/-- The first pass over the edges of `ps`, with one theorem for each piece.  The last one ends before the edge `hi`, and
the total before the first one is `t`.  Returns the proof of `Edges` for these edges, and the total behind them. -/
def checkEdges (S : Setting) (ps : Array Piece) (hi t : Nat) : CommandElabM (Expr × Nat) := do
  let fixed := #[S.X, S.sites, S.entries]
  let share (j : Nat) : Nat := let D := S.file.edges[j]!.D
    D.foldl (fun x c => x + 1 <<< (16 * c)) (D.length <<< (16 * S.file.m + S.grid.place j))
  let mut totals := #[t]
  for p in ps do totals := totals.push ((List.range (p.hi - p.lo)).foldl (fun t i => t + share (p.lo + i)) totals.back!)
  let last := lit totals.back!
  let mut proof := mkAppN (mkConst ``Forest.Edges.none) (fixed ++ #[lit hi, last])
  let mut rest := nil (mkConst ``Edge)
  let mut after := last
  for i in (List.range ps.size).reverse do
    let p := ps[i]!
    let before := lit totals[i]!
    let ends := #[lit p.lo, before, lit p.hi, after]
    let n := item S.names.sub "listed" p.lo
    check n (mkAppN (mkConst ``Forest.edgesOk) (fixed ++ #[lit p.hi, after, p.edges, lit p.lo, before]))
      s!"the tables do not fit the edges {p.lo} to {p.hi - 1}"
    proof := mkAppN (mkConst ``Forest.Edges.join) (fixed ++ ends ++ #[lit hi, last, p.edges, rest,
      mkAppN (mkConst ``Forest.Edges.piece) (fixed ++ ends ++ #[p.edges, mkConst n]), proof])
    rest := append (mkConst ``Edge) p.edges rest
    after := before
  return (proof, totals.back!)

/-- The second pass, with one theorem for some detectors each.  Returns the proof of `Sites` for all detectors, and the total
behind them. -/
def checkSites (S : Setting) : CommandElabM (Expr × Nat) := do
  let fixed := #[S.X, S.sites, lit S.grid.most]
  let (m, N) := (S.file.m, S.grid)
  let share (c : Nat) : Nat := ((8 * N.ones[c]!) % N.masks.count) <<< (16 * c) + N.ones[c]! <<< (16 * m)
  let starts := (Array.range ((m + sitesPer - 1) / sitesPer)).map (· * sitesPer)
  let mut totals := #[0]
  for lo in starts do
    totals := totals.push ((List.range (min sitesPer (m - lo))).foldl (fun t i => t + share (lo + i)) totals.back!)
  let last := lit totals.back!
  let mut proof : Option Expr := none
  let mut after := last
  for i in (List.range starts.size).reverse do
    let lo := starts[i]!
    let hi := min m (lo + sitesPer)
    let before := lit totals[i]!
    let ends := #[lit lo, before, lit hi, after]
    let n := item S.names.sub "suits" lo
    check n (mkAppN (mkConst ``Forest.sitesOk) (fixed ++ #[lit hi, after, lit (hi - lo), lit lo, before]))
      s!"the tables do not fit the detectors {lo} to {hi - 1}"
    let piece := mkAppN (mkConst ``Forest.Sites.piece) (fixed ++ ends ++ #[lit (hi - lo), mkConst n])
    proof := some <| match proof with
      | none => piece
      | some rest => mkAppN (mkConst ``Forest.Sites.join) (fixed ++ ends ++ #[lit m, last, piece, rest])
    after := before
  return (proof.get!, totals.back!)

/-- The proof of `i < n` by evaluation, where `n` is the value of the term `size`. -/
def inside (i : Nat) (size : Expr) : Expr := mkApp3 (mkConst ``Nat.le_of_ble_eq_true) (lit (i + 1)) size yes

/-- Define the tables and check that they belong to the graph.  Then define the detectors and the edges for the search
program. -/
def loadTables (S : Setting) : CommandElabM Unit := do
  let (F, N) := (S.file, S.grid)
  let sub := S.names.sub
  let own := S.names.own
  let n := F.edges.size
  let site := mkConst ``Site
  let sites := (Array.range F.m).map fun c => mkAppN (mkConst ``Site.detector)
    #[lit N.bit[c]!, lit N.twice[c]!, lit N.ones[c]!, lit (8 * N.ones[c]!)]
  let entries := (Array.range n).map fun j => mkAppN (mkConst ``Site.edge)
    #[lit (N.dets[j]! + N.flag j), lit (N.place j), lit N.flips[j]!, lit (N.flag j), lit N.add[j]!]
  define (sub ++ `sites) (mkApp (mkConst ``Shelf) site) (shelfExpr site (sites[·]!) 0 F.m)
  define (sub ++ `entries) (mkApp (mkConst ``Shelf) site) (shelfExpr site (entries[·]!) 0 n)
  let (first, t) ← checkEdges S S.inner F.own 0
  let (second, total) ← checkEdges S S.outer n t
  let fixed := #[S.X, S.sites, S.entries]
  let edges := mkAppN (mkConst ``Forest.Edges.join) (fixed ++ #[lit 0, lit 0, lit F.own, lit t, lit n, lit total,
    S.names.top `graph, S.names.top `extra, first, second])
  let (detectors, total') ← checkSites S
  unless total = total' do throwError "the tables of the detectors do not fit the edges"
  let most := lit N.most
  check (sub ++ `space) (mkApp3 (mkConst ``Forest.roomOk) S.X most (lit n)) "a state has no room for all of its parts"
  check (sub ++ `masksRight) (mkApp3 (mkConst ``Forest.masksOk) S.X (lit n) S.M) "the masks are wrong"
  let sizes := fixed ++ #[most, lit n, lit total, S.G]
  conclude (sub ++ `checked) (pure (mkAppN (mkConst ``Forest.Checked.mk)
    (sizes ++ #[own `space, mkConst ``Forest.tagOf_lt, edges, detectors])))
  let about (name : Name) (more : Array Expr) : Expr := mkAppN (mkConst name) (sizes ++ #[own `checked] ++ more)
  conclude (sub ++ `room) (pure (about ``Forest.Checked.room #[]))
  conclude (sub ++ `masked) (pure (about ``Forest.Checked.masked #[S.M, own `masksRight]))
  conclude (sub ++ `degree) (pure (about ``Forest.Checked.degree #[]))
  let spot := mkApp3 (mkConst ``Forest.Spot.mk) S.X S.G most
  let width := mkApp (mkConst ``Forest.Layout.m) S.X
  for c in [0:F.m] do
    define (item sub "detector" c) S.D (mkApp2 spot sites[c]! (about ``Forest.Checked.detector #[lit c, inside c width]))
  for j in [0:n] do
    define (item sub "edge" j) S.D (mkApp2 spot entries[j]! (about ``Forest.Checked.edge #[lit j, inside j (lit n)]))

/-! ## Symmetries -/

/-- Evaluate a test for all edges of `ps`, with one theorem for each piece.  Returns a proof for the whole list. -/
def checkEach (S : Setting) (stem : String) (test : Expr) (ps : Array Piece) (hi : Nat) (wrong : String) :
    CommandElabM Expr := do
  let mut proof := mkApp2 (mkConst ``Symmetry.eachOk_nil) test (lit hi)
  let mut rest := nil (mkConst ``Edge)
  for p in ps.reverse do
    let n := item S.names.sub (stem ++ "_") p.lo
    check n (mkAppN (mkConst ``Symmetry.eachOk) #[test, lit p.hi, p.edges, lit p.lo])
      s!"{wrong}, see the edges {p.lo} to {p.hi - 1}"
    proof := mkAppN (mkConst ``Symmetry.eachOk_append)
      #[test, p.edges, rest, lit p.lo, lit p.hi, lit hi, mkConst n, proof]
    rest := append (mkConst ``Edge) p.edges rest
  return proof

/-- Evaluate a test for the edges of the graph and for the extra edges.  This gives the theorem `stem` for all of them, and
`stem ++ "Own"` for the graph alone. -/
def checkAll (S : Setting) (stem : String) (test : Expr) (wrong : String) : CommandElabM Unit := do
  let (own, n) := (S.file.own, S.file.edges.size)
  let holds (G : Expr) (hi : Nat) : Expr := mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool)
    (mkAppN (mkConst ``Symmetry.eachOk) #[test, lit hi, G, lit 0]) (mkConst ``Bool.true)
  let first ← checkEach S stem test S.inner own wrong
  prove (S.names.sub ++ .mkSimple (stem ++ "Own")) (holds (S.names.top `graph) own) first
  let second ← checkEach S stem test S.outer n wrong
  prove (S.names.sub ++ .mkSimple stem) (holds S.G n) (mkAppN (mkConst ``Symmetry.eachOk_append)
    #[test, S.names.top `graph, S.names.top `extra, lit 0, lit own, lit n, S.names.own (.mkSimple (stem ++ "Own")), second])

/-- Define a function on numbers. -/
def defineFun (n : Name) (f : Expr) : CommandElabM Expr := introduce n (.forallE `i nat nat .default) f

/-- A table with `w` bits for each entry, as one number. -/
def packed (w : Nat) (a : Array Nat) : Expr := lit (lanesOf w a)

/-- Check the marks of all edges, from which the kernel reads what an edge flips. -/
def loadMarks (S : Setting) : CommandElabM Unit := do
  let sub := S.names.sub
  let marks := S.file.edges.map fun g => g.dets ||| g.obs <<< S.file.m
  define (sub ++ `marks) (mkConst ``Symmetry.Index) (indexExpr marks 0 marks.size)
  let mark ← defineFun (sub ++ `mark) (mkApp (mkConst ``Symmetry.Index.get) (S.names.own `marks))
  checkAll S "marked" (mkApp2 (mkConst ``Symmetry.markOk) mark (lit S.file.m)) "the marks of the edges are wrong"
  conclude (sub ++ `small) (Meta.mkAppM ``Symmetry.small_of_marks #[S.names.own `marked])
  conclude (sub ++ `length) (Meta.mkAppM ``Symmetry.length_of_each #[S.names.own `marked])
  conclude (sub ++ `lengthOwn) (Meta.mkAppM ``Symmetry.length_of_each #[S.names.own `markedOwn])

/-- Define the tables of the symmetry number `q`, and prove `symmetryq`. -/
def loadMove (S : Setting) (q : Nat) (s : Move) : CommandElabM Unit := do
  let (F, sub) := (S.file, S.names.sub)
  let table (w : Nat) (a : Array Nat) := mkApp2 (mkConst ``Cluster.field) (lit w) (packed w a)
  let edge ← defineFun (item sub "move" q) (table 16 s.edge)
  let back ← defineFun (item sub "back" q) (table 16 s.back)
  let det ← defineFun (item sub "det" q)
    (mkApp4 (mkConst ``Cluster.image) (lit F.k) (packed 16 s.det) (packed F.k s.more) (lit F.m))
  let obs ← defineFun (item sub "obs" q) (table F.k s.obs)
  let test := mkAppN (mkConst ``Symmetry.moveOk) #[S.names.own `mark, lit F.edges.size, lit F.m, edge, back, det, obs]
  checkAll S s!"moved{q}" test s!"symmetry {q} does not take edges to edges"
  conclude (item sub "symmetry" q) (Meta.mkAppM ``Symmetry.of_moves #[S.names.own `marked, S.names.nth "moved" q])
    (some (mkApp3 (mkConst ``Symmetry) S.G (lit F.m) edge))

/-- The edges that the walk from a start edge reaches, as a mask. -/
def reachOf (F : File) (root : Root) : Nat := Id.run do
  let mut all := #[root.edge]
  for (move, times) in F.moves.toList.zip root.stops do
    let mut layer := all
    for _ in [1:times] do
      layer := layer.map fun j => move.edge[j]!
      all := all ++ layer
  return all.foldl (fun mask j => mask ||| 1 <<< j) 0

/-- The number of edges in a mask that belong to the graph itself. -/
def ownIn (F : File) (reach : Nat) : Nat := (bitsOf (reach % 2 ^ F.own)).length

/-- Check that the walk from the start edge number `i` reaches the edges that it should reach, and prove `righti`. -/
def loadWalk (S : Setting) (i : Nat) (root : Root) : CommandElabM Unit := do
  let (F, sub) := (S.file, S.names.sub)
  let reach := reachOf F root
  let start ← introduce (item sub "start" i) (mkConst ``Orbits.Start)
    (mkAppN (mkConst ``Orbits.Start.mk) #[lit root.edge, lit reach, lit (ownIn F reach), lit root.value])
  let mut walk := mkApp (mkConst ``Nat.shiftLeft) (lit 1)
  let mut images ← liftTermElabM <| Meta.mkAppM ``Orbits.Images.here #[S.names.own `small]
  for (q, times) in ((List.range F.moves.size).zip root.stops).reverse do
    walk := mkApp3 (mkConst ``Orbits.walk) (S.names.nth "move" q) (lit times) walk
    images ← liftTermElabM <|
      Meta.mkAppM ``Orbits.Images.along #[S.names.own `small, S.names.nth "symmetry" q, images, lit times]
  let found := images
  check (item sub "walk" i) (mkAppN (mkConst ``Orbits.startOk)
    #[walk, lit F.edges.size, lit F.own, lit (Nat.log2 F.own + 1), start])
    s!"the walk from the start edge {root.edge} does not reach the edges that it should reach"
  conclude (item sub "right" i)
    (Meta.mkAppM ``Orbits.Start.right_of_ok #[S.names.own `length, found, S.names.nth "walk" i])

/-- Check that the start edges reach all edges, and prove `orbits`. -/
def loadOrbits (S : Setting) : CommandElabM Unit := do
  let (F, sub) := (S.file, S.names.sub)
  let start := mkConst ``Orbits.Start
  for h : i in [0:F.roots.size] do loadWalk S i F.roots[i]
  let ids := (List.range F.roots.size)
  let starts ← introduce (S.names.base ++ `starts) (mkApp (mkConst ``List [0]) start)
    (listOf start (ids.map (S.names.nth "start")))
  check (sub ++ `covered) (mkApp2 (mkConst ``Orbits.coverOk) (lit F.edges.size) starts)
    "the start edges do not reach all edges"
  let right := Expr.lam `s start (mkAppN (mkConst ``Orbits.Start.Right) #[S.G, lit F.m, lit F.own, .bvar 0]) .default
  let proof : MetaM Expr := do
    let mut rest := nil start
    let mut proof ← Meta.mkAppOptM ``List.forall_mem_nil #[start, right]
    for i in ids.reverse do
      let s := S.names.nth "start" i
      let step ← Meta.mkAppOptM ``List.forall_mem_cons #[start, right, s, rest]
      proof ← Meta.mkAppM ``Iff.mpr #[step, ← Meta.mkAppM ``And.intro #[S.names.nth "right" i, proof]]
      rest := mkApp3 (mkConst ``List.cons [0]) start s rest
    Meta.mkAppM ``Orbits.of_ok
      #[S.names.own `small, S.names.own `length, S.names.own `lengthOwn, proof, S.names.own `covered]
  conclude (sub ++ `orbits) proof
    (some (mkAppN (mkConst ``Orbits) #[S.names.top `graph, S.names.top `extra, lit F.m, starts]))

/-! ## Searches -/

/-- How many edges are tried in one piece of a search, if a state has `size` bytes. -/
def triesPer (size : Nat) : Nat := max 100 (min 2000 (5000000 / size))

/-- A state after the search from there.  The search goes on at the detector `site`, and `left` more edges may follow.  It
finds at most `count` cycles and stops, which are worth `value`.  The term `kids` is the plan for the edges at the detector.
It tries `tries` edges, not counting those in pieces that are already done.  If this state is the beginning of such a piece,
the constant for it is `done`. -/
structure Visited where
  site : Nat
  left : Nat
  state : Nat
  value : Nat
  count : Nat
  tries : Nat
  kids : Expr
  done : Option Expr := none
deriving Inhabited

/-- Where the loader is in a plan, and the numbers of states, of edges that were tried, and of pieces so far. -/
structure Progress where
  next : Nat
  states : Nat
  tries : Nat
  pieces : Nat

/-- An entry of the list for a state.  It is a term that only lacks the rest of the list, or the edge `e` after which the
search goes on, with the list of its other violated detectors and the number of the state after it. -/
inductive Entry where
  | leaf (term : Expr)
  | on (e : Nat) (others : Expr) (state : Nat)

/-- What was read of the list for a state: the next number in the plan, the detector of the next edges, the state without the
edges that were tried, their number, the number of stops, the value of the rest, and a bound on the number of all things that
were found. -/
structure Walk where
  next : Nat
  site : Nat
  state : Nat
  tries : Nat := 0
  stops : Nat := 0
  value : Nat := 0
  count : Nat := 0
  list : Array Entry := #[]

/-- Define the levels of the search, and prove that they are the ones of `levels`. -/
def loadLevels (S : Setting) : CommandElabM Unit := do
  let W := S.file.W
  let width := mkApp (mkConst ``Forest.Layout.W) S.X
  for r in [0:W] do
    let u := W - r
    let next := if r = 0 then mkConst ``Levels.nil else S.names.nth "level" (r - 1)
    define (item S.names.sub "level" r) (mkConst ``Levels) (mkAppN (mkConst ``Levels.cons)
      ((#[r, cycleAt u, otherAt W u, stopAt W u].map lit).push next))
    let value := S.names.nth "level" r
    let general := mkAppN (mkConst ``Forest.levels)
      #[width, mkConst ``cycleAt, mkApp (mkConst ``otherAt) width, mkApp (mkConst ``stopAt) width, lit r]
    prove (item S.names.sub "leveled" r) (mkApp3 (mkConst ``Eq [1]) (mkConst ``Levels) general value)
      (refl (mkConst ``Levels) value)

/-- Have the kernel evaluate a piece of a search.  It becomes a known state, which other pieces can use.  Everything about it
is in one constant, because a large search has many thousand pieces. -/
def cutPiece (S : Setting) (x : Nat) (v : Visited) : StateT Progress CommandElabM Visited := do
  let i := (← get).pieces
  modify fun s => { s with pieces := i + 1 }
  let numbers := #[lit v.state, lit v.value, lit v.count]
  let known := mkAppN (mkConst ``Known.mk) (#[lit v.left] ++ numbers)
  let about := #[S.X, S.G, S.M, lit S.grid.most, S.names.own `room, S.names.own `masked, lit v.left,
    S.names.nth "level" v.left, S.names.nth "leveled" v.left, S.detector[v.site]!, v.kids]
  let valid := mkAppN (mkConst ``Cluster.valid_of_piece) (about ++ numbers ++ #[yes])
  let n := item S.names.sub s!"done{x}_" i
  expect n s!"the search from the start edge {x} does not find what the certificate says" <|
    define n S.K (mkApp4 (mkConst ``Cluster.Done.mk) S.X S.G known valid)
  return { v with done := some (mkConst n), tries := 1, kids := default }

/-- The violated detectors of the edge `e` in the state `T`, without the detector `c`, as a list for a plan. -/
def Setting.others (S : Setting) (T c e : Nat) : Expr :=
  let hit := T &&& S.grid.dets[e]!
  if hit = S.grid.bit[c]! then S.empty else
    match S.file.edges[e]!.D.filter fun v => v ≠ c && hit.testBit (64 + v) with
    | [] => S.empty
    | v :: more => more.foldl (fun l v => mkApp S.before[v]! l) S.single[v]!

/-- The state after the edge `e` was used in the state `T`. -/
def Setting.after (S : Setting) (T e : Nat) : Nat :=
  let N := S.grid
  S.file.edges[e]!.D.foldl (init := T - N.flag e + N.add[e]!) fun C v => if T.testBit (64 + v) then C - N.twice[v]! else C

/-- The value of a cycle with `u` edges that ends with the edge `e` in the state `T`. -/
def Grid.ends (N : Grid) (T e u : Nat) : Nat :=
  if T &&& N.masks.observables = N.flips[e]! then otherAt N.W u else cycleAt u

/-- Read a part of the list for a state with `u - 1` used edges.  This ends at an edge where the search goes on, or at the
end of the list, where the second result is empty.  Whether everything is right is left to the kernel. -/
partial def Setting.walk (S : Setting) (plan : Array Nat) (u : Nat) (w : Walk) : Except String (Walk × Option Nat) := do
  let N := S.grid
  let some a := plan[w.next]? | throw "it ends too early"
  let (e, kind, next, T) := (a / 8, a % 8, w.next + 1, w.state)
  let (x, y) := (plan.getD next 0, plan.getD (next + 1) 0)
  let detector (c : Nat) : Except String Unit := do unless c < N.m do throw s!"there is no detector {c}"
  let edge (e : Nat) : Except String Unit := do unless e < N.dets.size do throw s!"there is no edge {e}"
  if kind = 0 then
    if e = 0 then return ({ w with next, list := w.list.push (.leaf S.last) }, none)
    if e < 64 then
      let stops := w.stops + (T &&& (8 * N.ones[w.site]!)) % N.masks.count
      return ({ w with next, stops, count := w.count + N.most, list := w.list.push (.leaf S.low[e]!) }, none)
    let c := e - 64
    detector c
    return ← S.walk plan u { w with next, site := c, list := w.list.push (.leaf S.turn[c]!) }
  edge e
  if kind = 3 then return ({ w with next, tries := w.tries + 1 }, some e)
  let w := { w with state := T - N.flag e, tries := w.tries + 1, count := w.count + 1 }
  if kind = 1 then
    return ← S.walk plan u { w with next, value := w.value + N.ends T e u, list := w.list.push (.leaf S.cycle[e]!) }
  let others := S.others T w.site e
  let w := { w with stops := w.stops + 1 }
  if kind = 2 then
    let (t, n) := (x / 8 % 8, x % 8)
    if n = 0 && others == S.empty then
      return ← S.walk plan u { w with next := next + 1, list := w.list.push (.leaf S.plain[8 * e + t]!) }
    let heavy ← (List.range n).foldlM (init := S.empty) fun l i => do
      let f := plan.getD (next + 1 + i) 0
      edge f
      return mkApp S.ahead[f]! l
    let term := if n = 0 then mkApp S.light[8 * e + t]! others else mkApp2 S.stop[8 * e + t]! heavy others
    return ← S.walk plan u { w with next := next + 1 + n, list := w.list.push (.leaf term) }
  if kind = 4 then
    detector x
    let term := mkApp2 S.stuck[64 * x + y % 64]! S.edge[e]! others
    return ← S.walk plan u { w with next := next + 2, list := w.list.push (.leaf term) }
  if kind = 5 then
    edge x
    let term := mkApp3 S.close[e]! others S.edge[x]! S.small[y % 8]!
    let value := w.value + N.ends (T + N.flips[e]!) x (u + 1)
    return ← S.walk plan u { w with next := next + 2, value, count := w.count + 1, list := w.list.push (.leaf term) }
  throw s!"the number {a} has no meaning"

/-- Follow the plan of the start edge `x` from the state `C`, where `left` more edges may follow.  This finds the same as
`Forest.eval`.  If many edges are tried after a state, some of the searches there become pieces of their own. -/
partial def follow (S : Setting) (x : Nat) (plan : Array Nat) (C left : Nat) : StateT Progress CommandElabM Visited := do
  let N := S.grid
  let site := plan.getD (← get).next N.m
  if left = 0 || N.m ≤ site then throwError "the plan for the start edge {x} is wrong at the number {(← get).next}"
  modify fun s => { s with states := s.states + 1, next := s.next + 1 }
  let u := N.W - left + 1
  let mut w : Walk := { next := (← get).next, site, state := C }
  let mut after : Array Visited := #[]
  repeat
    let (w', on) ← match S.walk plan u w with
      | .ok r => pure r
      | .error e => throwError "the plan for the start edge {x} is wrong: {e}"
    w := w'
    let some e := on | break
    let others := S.others w.state w.site e
    modify fun s => { s with next := w'.next }
    let v ← follow S x plan (S.after w.state e) (left - 1)
    w := { w with next := (← get).next, state := w.state - N.flag e, value := w.value + v.value, count := w.count + v.count
                  list := w.list.push (.on e others after.size) }
    after := after.push v
  let (next, tries) := (w.next, w.tries)
  modify fun s => { s with next, tries := s.tries + tries }
  -- the largest searches become pieces of their own, until the rest is small enough
  let limit := triesPer (N.masks.ones.log2 / 8)
  while after.foldl (fun x v => x + v.tries) tries > limit do
    let some j := (List.range after.size).foldl (init := none) fun best j =>
      if after[j]!.done.isSome || best.any (fun k => after[k]!.tries ≥ after[j]!.tries) then best else some j
      | break
    after := after.set! j (← cutPiece S x after[j]!)
  let kids := w.list.foldr (init := default) fun a rest => match a with
    | .leaf term => if rest == default then term else mkApp term rest
    | .on e others j => let v := after[j]!; match v.done with
      | some done => mkApp3 S.known[e]! others done rest
      | none => mkApp4 S.go[e]! others S.detector[v.site]! v.kids rest
  return { site, left, state := C, value := w.value + w.stops * stopAt N.W u, count := w.count, kids
           tries := after.foldl (fun x v => x + v.tries) tries }

/-- Do the search from the start edge number `i`.  Proves `foundi`. -/
def loadSearch (S : Setting) (i : Nat) (root : Root) : StateT Progress CommandElabM Unit := do
  let N := S.grid
  let sub := S.names.sub
  let x := root.edge
  let n := lit S.file.edges.size
  let first ← introduce (item sub "first" i) (mkConst ``Cand)
    (mkApp2 (mkConst ``Cand.mk) (lit (N.flag x)) (lit N.add[x]!))
  check (item sub "firstRight" i) (mkApp2 (mkConst ``Forest.startOk) (mkApp S.entries (lit x)) first)
    s!"the start edge {x} is not described rightly"
  conclude (item sub "firstEdge" i) (Meta.mkAppM ``Forest.Checked.first
    #[S.names.own `checked, inside x n, S.names.nth "firstRight" i])
  modify fun s => { s with next := 0 }
  let plan := numbers root.plan
  let v ← follow S x plan (4 * N.masks.edges - N.flag x + N.add[x]!) (N.W - 1)
  unless (← get).next = plan.size do throwError "the plan for the start edge {x} has too many numbers"
  let v ← cutPiece S x { v with value := root.value }
  let done := v.done.get!
  check (item sub "rootRight" i) (mkApp4 (mkConst ``Cluster.rootOk) S.X S.M first
    (mkApp3 (mkConst ``Cluster.Done.known) S.X S.G done)) s!"the search does not begin at the start edge {x}"
  let start := S.names.nth "start" i
  let type := mkApp4 (mkConst ``Cluster.Found) S.X S.G (mkApp (mkConst ``Orbits.Start.edge) start)
    (mkApp (mkConst ``Orbits.Start.value) start)
  conclude (item sub "found" i) (type := type) (pure (mkAppN (mkConst ``Cluster.found_of_root)
    #[S.X, S.G, S.M, S.names.own `masked, lit x, first, S.names.nth "firstEdge" i, done, S.names.nth "rootRight" i]))

/-- The size of the smallest cycle that some search has found. -/
def girthOf (F : File) : Nat :=
  let some (v : Nat) (place u : Nat) : Bool := Forest.digit v (place * (F.W + 1) + u) ≠ 0
  ((List.range (F.W + 1)).find? fun u => F.roots.any fun r => some r.value 0 u || some r.value 2 u).getD (F.W + 1)

/-- Do the searches from the start edges number `lo … hi - 1`.  None of them may find a cycle with fewer than `g` edges.
Returns the numbers of states, tries and pieces. -/
def loadSearches (S : Setting) (g lo hi : Nat) : CommandElabM Progress := do
  let sub := S.names.sub
  let mut progress : Progress := { next := 0, states := 0, tries := 0, pieces := 0 }
  for i in [lo:hi] do
    progress := (← (loadSearch S i S.file.roots[i]!).run progress).2
    check (item sub "girth" i) (mkApp3 (mkConst ``Forest.girthOk) (mkApp (mkConst ``Forest.Layout.W) S.X) (lit g)
      (mkApp (mkConst ``Orbits.Start.value) (S.names.nth "start" i))) s!"there is a cycle with fewer than {g} edges"
  return progress

/-- Put all searches together, and prove `searches`. -/
def joinSearches (S : Setting) (g : Nat) : CommandElabM Unit := do
  let start := mkConst ``Orbits.Start
  let fixed := #[S.X, S.G, lit g]
  let mut proof := mkAppN (mkConst ``Cluster.Searches.nil) fixed
  let mut rest := nil start
  for i in (List.range S.file.roots.size).reverse do
    let s := S.names.nth "start" i
    proof := mkAppN (mkConst ``Cluster.Searches.cons)
      (fixed ++ #[s, rest, S.names.nth "found" i, S.names.nth "girth" i, proof])
    rest := mkApp3 (mkConst ``List.cons [0]) start s rest
  conclude (S.names.sub ++ `searches) (pure proof)
    (some (mkApp4 (mkConst ``Cluster.Searches) S.X S.G (lit g) (S.names.top `starts)))

/-! ## Few ways to close a cycle -/

/-- What the file says about small cycles, for the theorem `Closings.closes_of_lists`: the numbers `L` and `M`, the
bounds `b₀ … b_L`, the numbers for the cycles with `g … M` edges that contain the same `1 … L` edges, and for each start
edge the lists of cycles. -/
structure Small where
  most : Nat
  size : Nat
  ways : Array Nat
  caps : Array Nat
  cycles : Array (Array (List (List Nat)))

/-- Cut a list into lists of `s` numbers. -/
partial def cutList (s : Nat) (l : List Nat) : List (List Nat) :=
  if s = 0 || l.isEmpty then [] else l.take s :: cutList s (l.drop s)

/-- Read the lines about small cycles, if the file has them.  The smallest cycles have `g` edges. -/
def readSmall (F : File) (g : Nat) : Except String (Option Small) := do
  if F.more.isEmpty then return none
  let L :: ways := F.more[0]! | throw "the line after the bounds is empty"
  let M := min (2 * L) (2 * g - 1)
  let sizes := M + 1 - g
  unless 0 < sizes && ways.length = L + 1 && F.more.size = 1 + sizes * (1 + F.roots.size) do
    throw s!"the part about small cycles has {F.more.size} lines, and it begins with {L} and {ways.length} more numbers"
  let caps ← (Array.range sizes).mapM fun i => do
    let row := F.more[1 + i]!
    unless row.length = L do throw s!"there are {row.length} numbers for the cycles with {g + i} edges instead of {L}"
    return row.toArray
  let cycles ← (Array.range F.roots.size).mapM fun q => (Array.range sizes).mapM fun i => do
    let count :: edges := F.more[1 + sizes * (1 + q) + i]! |
      throw s!"a list of cycles through the start edge {q} is missing"
    unless edges.length = count * (g + i) do
      throw s!"the start edge {q} has no complete list of the cycles with {g + i} edges"
    return cutList (g + i) edges
  return some { most := L, size := M, ways := ways.toArray, caps := caps.flatten, cycles }

/-- Check the lists of cycles through the start edge number `q`, for each size from `g` up to `M`.  The start edges
`avoid` came before it, and `fixed` has the other arguments of `Closings.listOk`.  Returns the proof of
`Closings.HasLists`. -/
def loadLists (S : Setting) (P : Small) (g q : Nat) (fixed : Array Expr) (avoid : Expr) : CommandElabM Expr := do
  let sub := S.names.sub
  let list (a : Expr) : Expr := mkApp (mkConst ``List [0]) a
  let ty := list (list nat)
  let (lists, test) := (s!"cycles{q}_", s!"few{q}_")
  let hi := P.size + 1
  let all (s : Expr) (small large : Expr) : Expr :=
    mkAppN (mkConst ``Closings.listOk) (fixed ++ #[avoid, S.names.nth "start" q, s, small, large])
  for s in [g:hi] do
    define (item sub lists s) ty (listOf (list nat) (P.cycles[q]![s - g]!.map natList))
    check (item sub test s) (all (lit s) (S.names.nth lists g) (S.names.nth lists s))
      s!"the cycles with {s} edges through the edge {S.file.roots[q]!.edge} are not as the certificate says"
  let get := mkApp2 (mkConst ``Shelf.get) ty (shelfExpr ty (S.names.nth lists) g hi)
  let holds := mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool) (all (.bvar 0) (mkApp get (lit g)) (mkApp get (.bvar 0)))
    (mkConst ``Bool.true)
  return mkAppN (mkConst ``Closings.HasLists.of_all)
    (fixed ++ #[lit P.size, avoid, S.names.nth "start" q, get,
      allOf (.lam `s nat holds .default) (S.names.nth test) g hi])

/-- Prove `ways`: for each `l` up to some number, at most `few l` cycles contain a given set of edges and have `l` more.
Without lists of small cycles, this is known for less than half of the size `g` of the smallest cycles, and then there
is only one.  Returns the largest `l`, and `few` as a function. -/
def loadWays (S : Setting) (g : Nat) : CommandElabM (Nat × (Nat → Nat)) := do
  let (F, sub) := (S.file, S.names.sub)
  let own := S.names.own
  let of (a : Name) := mkIdent (`_root_ ++ sub ++ a)
  let some P ← ofExcept (readSmall F g) | do
    let l := (g - 1) / 2
    discard <| defineFun (sub ++ `few) (.lam `l nat (lit 1) .default)
    elabCommand <| ← `(/-- Different cycles differ by many edges. -/
      theorem $(of `ways) : ∀ l ≤ $(Syntax.mkNatLit l), Graph.Closes $(of `all) l ($(of `few) l) := fun _ few =>
        Graph.Closes.one (Cluster.girth_of_searches $(of `orbits) $(of `searches) (by decide +kernel)) few)
    return (l, fun _ => 1)
  let (L, M, z) := (P.most, P.size, S.grid.most - 1)
  let W := mkApp (mkConst ``Forest.Layout.W) S.X
  let (caps, ways) := (lit (lanesOf 32 P.caps), lanesOf 32 P.ways)
  discard <| defineFun (sub ++ `few) (mkApp (mkConst ``Forest.digit) (lit ways))
  check (sub ++ `enough)
    (mkAppN (mkConst ``Closings.waysOk) #[W, lit F.edges.size, lit z, lit g, lit L, lit M, caps, lit ways])
    "there may be more ways to close a cycle than the certificate says"
  let fixed := #[own `mark, W, lit F.m, lit F.edges.size, lit g, lit L,
    mkApp3 (mkConst ``Closings.capAt) (lit g) (lit L) caps]
  let start := mkConst ``Orbits.Start
  let mut before := #[nil start]
  let mut lists := #[]
  for q in [0:F.roots.size] do
    lists := lists.push (← loadLists S P g q fixed before[q]!)
    before := before.push (mkApp3 (mkConst ``List.cons [0]) start (S.names.nth "start" q) before[q]!)
  let listed := mkAppN (mkConst ``Closings.HasLists) (fixed.push (lit M))
  let mut proof := mkApp2 (mkConst ``Closings.Each.nil) listed before[F.roots.size]!
  let mut rest := nil start
  for q in (List.range F.roots.size).reverse do
    let t := S.names.nth "start" q
    proof := mkAppN (mkConst ``Closings.Each.cons) #[listed, before[q]!, rest, t, lists[q]!, proof]
    rest := mkApp3 (mkConst ``List.cons [0]) start t rest
  prove (sub ++ `lists) (mkApp3 (mkConst ``Closings.Each) listed (nil start) (S.names.top `starts)) proof
  elabCommand <| ← `(/-- Few cycles contain a given set and have few more edges. -/
    theorem $(of `ways) : ∀ l ≤ $(Syntax.mkNatLit L), Graph.Closes $(of `all) l ($(of `few) l) :=
      Closings.closes_of_lists (d := $(Syntax.mkNatLit z)) $(of `orbits) $(of `searches) $(of `marked) $(of `degree)
        $(of `lists) $(of `enough))
  return (L, Forest.digit ways)

/-! ## The claims -/

/-- State the claims and prove them, where the circuit `C` has the symptoms `rows`, and `loadWays` has returned `l` and
`few`.  Returns the bounds and what is known about the distance, for the message at the end. -/
def loadClaims (S : Setting) (C : Circuit) (rows : Array Edge) (l : Nat) (few : Nat → Nat) : CommandElabM String := do
  let (F, sub) := (S.file, S.names.sub)
  let id (a : Name) := mkIdent (`_root_ ++ S.names.base ++ a)
  let of (a : Name) := mkIdent (`_root_ ++ sub ++ a)
  let num (n : Nat) := Syntax.mkNatLit n
  let z := S.grid.most - 1
  let most := rows.foldl (fun x e => max x e.w) 0
  let sum := rows.foldl (fun x e => x + e.w) 0
  define (S.names.base ++ `number) (.forallE `w nat nat .default)
    (mkApp5 (mkConst ``Cluster.numberOf) (lit F.W) (lit l) (S.names.own `few) (lit z) (S.names.top `starts))
  elabCommand <| ← `(/-- At most `number w` irreducible logical operators consist of `w` symptoms. -/
    theorem $(id `counts) (w : Nat) : Graph.AtMost $(id `graph) w ($(id `number) w) :=
      Cluster.atMost_of_searches (X := $(of `layout)) (d := $(num z)) $(of `orbits) $(of `searches) $(of `ways)
        $(of `degree) w)
  -- the distance
  let counts := F.roots.map fun r => (ownIn F (reachOf F r), r.value)
  let number (w : Nat) : Nat := counts.foldl (fun x (c, v) => x + c * Forest.countOf F.W l few z v w) 0 / w
  let d := ((List.range (F.W + 1)).find? (number · ≠ 0)).getD (F.W + 1)
  check (sub ++ `none) (mkApp2 (mkConst ``Cluster.noneBelow) (S.names.top `number) (lit d))
    s!"there is a logical operator with fewer than {d} edges"
  elabCommand <| ← `(/-- Each logical operator consists of at least so many symptoms. -/
    theorem $(id `distance) {z : Choice} (h : Graph.Logical $(id `graph) z) : $(num d) ≤ Graph.size $(id `graph) z :=
      Cluster.distance_of_counts $(id `counts) $(of `none) h)
  -- what the bounds have in common
  check (sub ++ `ones) (mkApp (mkConst ``Cluster.onesOk) (S.names.top `graph)) "an edge has another weight than one"
  check (sub ++ `prices) (mkApp4 (mkConst ``Cluster.pricesOk) (lit most) (lit sum) (S.names.top `symptoms) (lit 0))
    "the sum of the probabilities is wrong"
  elabCommand <| ← `(/-- What the bounds are based on. -/
    theorem $(of `counted) : Cluster.Counted $(id `dets) $(id `obs) $(id `symptoms) $(id `graph) $(num most) $(num sum)
        $(id `number) := ⟨rfl, $(id `same), $(of `ones), $(of `prices), $(id `counts)⟩)
  elabCommand <| ← `(/-- How the bound depends on the strength of the noise.  Logical operators up to any size `top` can be
    counted one by one. -/
    theorem $(id `scaled) {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {$(mkIdent `D) : Nat → Nat}
        (h : MinWeight $(id `graph) $(mkIdent `D)) {$(mkIdent `C) : Circuit}
        (weak : Circuit.Below $(mkIdent `C) r $(id `circuit)) (top : Nat) : Circuit.ler $(mkIdent `C) $(mkIdent `D) ≤
          unionBound (r * (($(num most) : Nat) / ($(num C.den) : Nat))) (r * (($(num sum) : Nat) / ($(num C.den) : Nat))) top
            $(id `number) :=
      ($(of `counted)).scaled h₀ ($(id `weaker) h₀ h₁ weak) h top)
  -- the bounds
  let mut bounds := []
  for h : i in [0:F.claims.size] do
    let b := F.claims[i]
    let hi ← `(($(num b.x) : Rat) / $(num b.y))
    let times (k n : Nat) : Expr := mkApp2 (mkConst ``Nat.mul) (lit k) (lit n)
    let (q, den, T) := if i = 0 then (lit most, lit C.den, lit sum) else (times b.u most, times b.v C.den, times b.u sum)
    let ok := mkIdent (`_root_ ++ item sub "union" i)
    check (item sub "union" i)
      (mkAppN (mkConst ``unionOk) #[q, den, T, lit b.top, S.names.top `number, lit b.x, lit b.y])
      s!"the bound {b.x}/{b.y} for {b.u}/{b.v} times the noise of the circuit is too small"
    if i = 0 then
      elabCommand <| ← `(/-- Upper bound for the circuit. -/
        theorem $(id `bound) {$(mkIdent `D) : Nat → Nat} (h : MinWeight $(id `graph) $(mkIdent `D)) :
            Circuit.ler $(id `circuit) $(mkIdent `D) ≤ $hi := ($(of `counted)).own $(id `noise) h $ok)
      bounds := [s!"logical error rate at most {b.x}/{b.y}"]
      -- the bound falls like a power of the noise, and so the decoder corrects few faults
      let t := (d + 1) / 2
      if 0 < t && t ≤ (b.top + 2) / 2 && b.x ≤ b.y then
        elabCommand <| ← `(/-- Weaker noise makes the bound smaller by a power of the factor. -/
          theorem $(id `falls) {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {$(mkIdent `D) : Nat → Nat}
              (h : MinWeight $(id `graph) $(mkIdent `D)) {$(mkIdent `C) : Circuit}
              (weak : Circuit.Below $(mkIdent `C) r $(id `circuit)) :
              Circuit.ler $(mkIdent `C) $(mkIdent `D) ≤ r ^ $(num t) * $hi :=
            ($(of `counted)).falls (t := $(num t)) $ok (Cluster.noneBelow_mono (by decide) $(of `none)) (by decide) h₀ h₁
              ($(id `weaker) h₀ h₁ weak) h)
        elabCommand <| ← `(/-- No set of so few faults makes the decoder fail. -/
          theorem $(id `corrects) {$(mkIdent `D) : Nat → Nat} (h : MinWeight $(id `graph) $(mkIdent `D)) :
              Circuit.Corrects $(id `circuit) $(mkIdent `D) $(num (t - 1)) :=
            Circuit.corrects_of_weaker (by decide) (by decide +kernel) (fun h₀ h₁ _ weak => $(id `falls) h₀ h₁ h weak)
              (by decide : $(num (t - 1)) < $(num t)))
    else
      let r ← `(($(num b.u) : Rat) / $(num b.v))
      elabCommand <| ← `(/-- Upper bound for weaker noise. -/
        theorem $(id (.mkSimple s!"at{i}")) {$(mkIdent `D) : Nat → Nat} (h : MinWeight $(id `graph) $(mkIdent `D))
            {$(mkIdent `C) : Circuit} (weak : Circuit.Below $(mkIdent `C) $r $(id `circuit)) :
            Circuit.ler $(mkIdent `C) $(mkIdent `D) ≤ $hi :=
          ($(of `counted)).factor ($(id `weaker) (by decide +kernel) (by decide +kernel) weak) h $ok)
      bounds := s!"at most {b.x}/{b.y} for {b.u}/{b.v} times the noise" :: bounds
  let small := if d ≤ F.W then s!"at least {d} symptoms, and at most {number d} have {d}" else s!"at least {d} symptoms"
  return s!"{"; ".intercalate bounds.reverse}; logical operators have {small}"

/-! ## The commands -/

/-- Find the symptoms of the circuit, and check that they are the edges of the graph. -/
def loadCircuit (S : Setting) (stim path : StrLit) : CommandElabM (Circuit × Array Edge) := do
  let F := S.file
  let own := F.edges.extract 0 F.own
  let (C, rows) ← try loadSymptoms S.names.base stim own catch err =>
    throwErrorAt stim "the symptoms of the circuit were not found: {← firstLine err}"
  let effect (g : Edge) := s!"flips the detectors {g.D} and the observables {g.L}, but the certificate has"
  if let some g := rows[F.own]? then throwErrorAt path "a fault {effect g} no such edge"
  if let some j := (List.range F.own).find? fun j => rows[j]!.w = 0 then
    throwErrorAt path "no fault {effect own[j]!} such an edge"
  loadSame S
  return (C, rows)

/-- Define what the searches have in common besides the tables: the symmetries, the start edges and the levels. -/
def loadSymmetries (S : Setting) : CommandElabM Unit := do
  loadMarks S
  for h : q in [0:S.file.moves.size] do loadMove S q S.file.moves[q]
  loadOrbits S
  loadLevels S

/-- Read a certificate, and use it for something that consists of several steps.  A step is an action with a name.  At the
end there is a message with the result and the times. -/
def withCertificate (name : TSyntax `ident) (path : StrLit) (steps : Setting →
    (∀ {α : Type}, String → CommandElabM α → CommandElabM α) → CommandElabM String) : CommandElabM Unit := do
  let times ← IO.mkRef #[]
  let step {α : Type} (what : String) (x : CommandElabM α) : CommandElabM α := do
    let before ← IO.monoMsNow
    let a ← x
    let after ← IO.monoMsNow
    times.modify (·.push s!"{what} {after - before}")
    return a
  let S ← step "reading" do match readFile (← IO.FS.readFile path.getString) with
    | .ok F => return settingOf F { base := (← getCurrNamespace) ++ name.getId }
    | .error e => throwErrorAt path "{path}: {e}"
  withLargeProofs do
    let result ← steps S step
    if (← get).messages.hasErrors then throwErrorAt name "the claims do not follow from the checks"
    logInfo m!"{result}; milliseconds: {", ".intercalate (← times.get).toList}"

/-- A number with a noun. -/
def several (n : Nat) (what : String) (more := "s") (one := "") : String := s!"{n} {what}{if n = 1 then one else more}"

/-- The size of the graph, for a message. -/
def sizeOf (F : File) : String := ", ".intercalate [several F.own "symptom", several (F.edges.size - F.own) "extra edge",
  several F.moves.size "symmetr" "ies" "y", several F.roots.size "start edge"]

/-- What the searches have done, for a message. -/
def Progress.text (p : Progress) : String :=
  s!"{several p.states "state"} with {several p.tries "tr" "ies" "y"} in {several p.pieces "piece"}"

/-- Prove bounds on the logical error rate of a circuit with a certificate, see the beginning of this file. -/
elab "cluster_certificate " name:ident stim:str path:str : command => atomically do
  withCertificate name path fun S step => do
    let g := girthOf S.file
    let (C, rows) ← step "circuit" do loadGraph S; loadCircuit S stim path
    step "tables" (loadTables S)
    step "symmetries" (loadSymmetries S)
    let progress ← step "searches" (loadSearches S g 0 S.file.roots.size)
    let (l, few) ← step "small cycles" do
      joinSearches S g
      try loadWays S g catch err => throwErrorAt path "{← firstLine err}"
    let result ← step "claims" (loadClaims S C rows l few)
    return s!"{result}; {sizeOf S.file}, {progress.text}"

/-- The first part of a large certificate: the graph, its tables, and its symmetries. -/
elab "cluster_tables " name:ident path:str : command => atomically do
  withCertificate name path fun S step => do
    step "tables" do loadGraph S; loadTables S
    step "symmetries" (loadSymmetries S)
    return sizeOf S.file

/-- The second part of a large certificate: the searches from the start edges number `lo … hi - 1`. -/
elab "cluster_searches " name:ident path:str lo:num hi:num : command => atomically do
  withCertificate name path fun S step => do
    let progress ← step "searches" (loadSearches S (girthOf S.file) lo.getNat (min hi.getNat S.file.roots.size))
    return progress.text

/-- The last part of a large certificate: the circuit and the bounds. -/
elab "cluster_claims " name:ident stim:str path:str : command => atomically do
  withCertificate name path fun S step => do
    let g := girthOf S.file
    let (C, rows) ← step "circuit" (loadCircuit S stim path)
    let (l, few) ← step "small cycles" do
      joinSearches S g
      try loadWays S g catch err => throwErrorAt path "{← firstLine err}"
    step "claims" (loadClaims S C rows l few)

end LerProof.LoadCluster
