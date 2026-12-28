import LerProof.LoadBackward
import LerProof.SoundLines
import LerProof.SoundTrellis
import LerProof.SoundSlabs
import LerProof.SoundPaths
import LerProof.Strip
/-!
# A floor for the logical error rate of a circuit

    circuit_floor name "circuit.stim" "floor.txt"

reads a circuit and a certificate, has the kernel check the certificate, and states

    theorem name.floor (D : Nat → Nat) : x / y ≤ name.circuit.ler D

for the numbers `x` and `y` of the certificate.  It holds for every decoder `D`.

A certificate with a line `strip mask` is about the decoders that read only the detectors of the mask, see `Strip`.  The
command then defines `name.strip`, the mask, and states

    theorem name.floor_strip (D : Nat → Nat) (reads : ∀ s, D s = D (s &&& name.strip)) : x / y ≤ name.circuit.ler D

about the same circuit.  The kernel checks the certificate against the circuit in which the other detectors never fire, so
the slots of such a certificate name detectors of the mask only.  The two commands may follow each other, with the same name.

The certificate is a text file of decimal numbers:

    floor 1
    bound x y
    strip mask          only in a certificate for the decoders that read the detectors of the mask alone
    slot o d₁ d₂ …      one line for each slot: what the slot flips, namely the observable if o = 1, and these detectors
    line n h cap low    one line for each line: its next n slots, see `Line.Spec`
    op j r mask         the noisy operation number j, counted from the start of the circuit, is listed for slot r,
                        with the faults whose bits are set in the mask (bit 0 is its first fault)

A certificate with a slab in place of the lines begins with `floor 2` and has, in place of the lines `line`:

    slab start fin theta cap low c k    the two ends, and the numbers of `Trellis.slabOk`
    node o d₁ d₂ …                      one line for each node 0, 1, …: its potential, in the form of a slot
    reach v u₁ u₂ …                     one line for each node: the nodes to which gaps from `v` are followed
    layer                               a new layer begins
    arc tail head                       the next slot is an arc of this layer, between these nodes

There may be several slabs, each one with its own nodes, which are numbered from zero again; the slots are counted on.
Then the line of a slab has two more numbers, and the bound is the one of `Trellis.sumOk`:

    slab start fin theta cap low c k value mass     value: the numerator, over `den ^ c`, of the sum over the sets of
                                                    arcs, at most; mass: the numerator, over `den ^ slots`, of the
                                                    probability of the patterns with `c` or `k` slots on, at least

With these two numbers the kernel checks a slab in pieces, one layer after the other, also if it is the only one.

A certificate with windows of runs and gaps, see `SoundPaths`, begins with `floor 3`:

    format e m z                    a window has 2 ^ e lanes, the first m of them for its classes; z is the common number of the
                                    claims of the windows
    window c c' j s y δ μ a b x mass    the numbers of `Paths.Spec`; the windows are numbered from zero
    classes v v …                   the numerators of the classes of this window
    node o d₁ d₂ …                  a node 0, 1, … of this window: its potential.  Node 0 is the end, and the last one the start;
                                    the numbers go down from layer to layer
    layer                           a new layer begins
    arc tail head o d₁ d₂ …         the next slot of this window: an arc of this layer, between these nodes, and what it flips; the
                                    arcs of a layer come with their tails going down
    op j t i zeros r mask r mask …  the noisy operation number j is shown in window t and counted for class i; the faults of the
                                    mask zeros do nothing, and those of each other mask do what slot r of the window does

A line that begins with an unknown word is refused, so new kinds of windows can be added with new words.

This file only finds what the kernel needs to repeat the pass: the sets of the qubits between the stretches, and the
accounts.  It does not look at what a fault does: that is checked in the kernel, see `Backward.legOk`.  Nothing here is
trusted.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command

/-- The slab of a certificate. -/
structure SlabFile where
  start : Nat
  fin : Nat
  theta : Nat
  capn : Nat
  low : Nat
  c : Nat
  k : Nat
  pots : Array Nat
  reach : Array Nat
  layers : Array (Array (Nat × Nat))
  /-- What the slab adds: `value` and `mass`. -/
  claim : Option (Nat × Nat) := none
deriving Inhabited

/-- A window with runs and gaps. -/
structure RunFile where
  /-- `c c' j s y δ μ a b x mass`. -/
  numbers : Array Nat
  classes : Array Nat := #[]
  pots : Array Nat := #[]
  /-- The arcs of each layer: tail, head, and what the arc flips. -/
  layers : Array (Array (Nat × Nat × Nat)) := #[]
deriving Inhabited

/-- What the certificate says about a noisy operation. -/
inductive Listed where
  | slot (r mask : Nat)
  | shown (t i zeros : Nat) (cells : List (Nat × Nat))
deriving Inhabited

structure FloorFile where
  x : Nat
  y : Nat
  lines : Array Line.Spec
  slabs : Array SlabFile
  /-- What each slot flips, in the plain form. -/
  names : Array Nat
  /-- For the number of a noisy operation, its slot and the mask of its faults, or the window where it is shown. -/
  listed : Std.HashMap Nat Listed
  runs : Array RunFile := #[]
  /-- `e m z` for the windows with runs. -/
  format : Array Nat := #[]
  /-- The detectors that the decoders read, if the certificate is about such decoders only. -/
  strip : Option Nat := none

def readFloor (text : String) : Except String FloorFile := do
  let mut x := 0
  let mut y := 0
  let mut lines := #[]
  let mut names := #[]
  let mut listed : Std.HashMap Nat Listed := {}
  let mut runs : Array RunFile := #[]
  let mut format : Array Nat := #[]
  let mut head := false
  let mut kind := 1
  let mut slabs : Array SlabFile := #[]
  let mut slab : SlabFile := ⟨0, 0, 0, 0, 0, 0, 0, #[], #[], #[], none⟩
  let mut begun := false
  let mut strip : Option Nat := none
  for l in text.splitOn "\n" do
    let words := (l.trimAscii.toString.splitOn " ").filter (· ≠ "")
    match words with
    | [] => pure ()
    | key :: rest =>
      let some v := rest.mapM (·.toNat?) | throw s!"bad line: {l}"
      if !head && key ≠ "floor" then throw "this is not a certificate for a floor"
      match key, v with
      | "floor", [1] => head := true
      | "floor", [2] => head := true; kind := 2
      | "floor", [3] => head := true; kind := 3
      | "slab", [start, fin, theta, capn, low, c, k] =>
        if begun then slabs := slabs.push slab
        slab := { start, fin, theta, capn, low, c, k, pots := #[], reach := #[], layers := #[] }
        begun := true
      | "slab", [start, fin, theta, capn, low, c, k, value, mass] =>
        if begun then slabs := slabs.push slab
        slab := { start, fin, theta, capn, low, c, k, pots := #[], reach := #[], layers := #[], claim := some (value, mass) }
        begun := true
      | "format", [e, m, z] =>
        if kind ≠ 3 ∨ !format.isEmpty then throw s!"bad line: {l}"
        if 40 < e then throw "a window has too many lanes"
        format := #[e, m, z]
      | "window", [_, _, _, _, _, _, _, _, _, _, _] =>
        if kind ≠ 3 then throw s!"bad line: {l}"
        runs := runs.push { numbers := v.toArray }
      | "classes", vs =>
        if runs.isEmpty then throw "classes before the first window"
        runs := runs.modify (runs.size - 1) fun w => { w with classes := vs.toArray }
      | "node", o :: ds =>
        if 1 < o then throw s!"bad line: {l}"
        if kind = 3 then
          if runs.isEmpty then throw "a node before the first window"
          runs := runs.modify (runs.size - 1) fun w => { w with pots := w.pots.push (ds.foldl (fun v d => v ^^^ 2 ^ (d + 2)) o) }
        else slab := { slab with pots := slab.pots.push (ds.foldl (fun v d => v ^^^ 2 ^ (d + 2)) o) }
      | "reach", v :: us =>
        if v ≠ slab.reach.size then throw s!"bad line: {l}"
        slab := { slab with reach := slab.reach.push (us.foldl (fun m u => m ||| 2 ^ u) 0) }
      | "layer", [] =>
        if kind = 3 then
          if runs.isEmpty then throw "a layer before the first window"
          runs := runs.modify (runs.size - 1) fun w => { w with layers := w.layers.push #[] }
        else slab := { slab with layers := slab.layers.push #[] }
      | "arc", [t, h] =>
        if slab.layers.isEmpty then throw "an arc before the first layer"
        slab := { slab with layers := slab.layers.modify (slab.layers.size - 1) (·.push (t, h)) }
      | "arc", t :: h :: o :: ds =>
        if 1 < o ∨ kind ≠ 3 then throw s!"bad line: {l}"
        if (runs.back?.map (·.layers.isEmpty)).getD true then throw "an arc before the first layer"
        let name := ds.foldl (fun v d => v ^^^ 2 ^ (d + 2)) o
        runs := runs.modify (runs.size - 1) fun w => { w with layers := w.layers.modify (w.layers.size - 1) (·.push (t, h, name)) }
      | "bound", [a, b] => x := a; y := b
      | "strip", [mask] =>
        if strip.isSome then throw "the mask is given twice"
        strip := some mask
      | "line", [n, h, cap, low] => lines := lines.push (⟨n, h, cap, low⟩ : Line.Spec)
      | "slot", o :: ds =>
        if 1 < o then throw s!"bad line: {l}"
        names := names.push (ds.foldl (fun v d => v ^^^ 2 ^ (d + 2)) o)
      | "op", j :: rest =>
        if listed.contains j then throw s!"operation {j} is listed twice"
        match kind, rest with
        | 3, t :: i :: zeros :: cells =>
          let rec pairs : List Nat → Except String (List (Nat × Nat))
            | [] => pure []
            | r :: mask :: rest => return (r, mask) :: (← pairs rest)
            | _ => throw s!"bad line: {l}"
          listed := listed.insert j (.shown t i zeros (← pairs cells))
        | 3, _ => throw s!"bad line: {l}"
        | _, [r, mask] => listed := listed.insert j (.slot r mask)
        | _, _ => throw s!"bad line: {l}"
      | _, _ => throw s!"bad line: {l}"
  if !head then throw "this is not a certificate for a floor"
  if begun then slabs := slabs.push slab
  if kind = 3 then
    unless lines.isEmpty ∧ slabs.isEmpty ∧ names.isEmpty do throw "a certificate with windows has no lines and no slabs"
    if format.isEmpty ∨ runs.isEmpty then throw "a certificate of this kind needs a format and a window"
    let room := 2 ^ format[0]!
    for w in runs do
      if (w.numbers.extract 0 7).any (100000 < ·) then throw "a window has a number that is too large"
      if room < format[1]! + w.layers.foldl (· + ·.size) 0 ∨ format[1]! < w.classes.size then throw "a window has too many slots or classes"
      if w.pots.isEmpty then throw "a window needs its nodes"
      for A in w.layers do
        for (t, h, _) in A do
          unless t < w.pots.size ∧ h < w.pots.size do throw "an arc at a node that is not there"
    for (_, g) in listed do
      if let .shown t _ _ cells := g then
        let some w := runs[t]? | throw "an operation of a window that is not there"
        if cells.any fun c => w.layers.foldl (· + ·.size) 0 ≤ c.1 then throw "an operation for a slot that is not there"
  else if kind = 2 then
    unless lines.isEmpty do throw "a certificate with a slab has no lines"
    if slabs.isEmpty then throw "a certificate of this kind needs a slab"
    if 1 < slabs.size ∧ slabs.any (·.claim.isNone) then throw "each of several slabs needs its value and its mass"
    for B in slabs do
      unless B.reach.size = B.pots.size do throw "every node needs its potential and the nodes it reaches"
      for A in B.layers do
        for (t, h) in A do
          unless t < B.pots.size ∧ h < B.pots.size do throw "an arc at a node that is not there"
  else
    unless slabs.isEmpty do throw "a certificate with lines has no slab"
  return { x, y, lines, names, listed, slabs, strip, runs, format }

/-- A stretch of the circuit as the pass reads it, with the sets before it. -/
structure FloorLeg where
  marks : Array (Code × Option Listed)
  b : Nat
  s : Nat
  lo : Nat
  X : Nat
  Z : Nat
  hints : List Nat
  account : Nat
deriving Inhabited

structure FloorRoute where
  qubits : Nat
  K : Nat
  w : Nat
  total : Nat
  keep : Nat
  results : Array Nat
  legs : Array FloorLeg

/-- One operation, backwards.  Noise changes nothing. -/
def Track.gate (s : Track) (results : Array Nat) (op : Op) : Track := match op with
  | .H q => { s with X := s.X.set! q s.Z[q]!, Z := s.Z.set! q s.X[q]! }
  | .S q => { s with X := xorAt s.X q s.Z[q]! }
  | .CX a b => { s with X := xorAt s.X a s.X[b]!, Z := xorAt s.Z b s.Z[a]! }
  | .CZ a b => { s with X := xorAt (xorAt s.X a s.Z[b]!) b s.Z[a]! }
  | .R q => { s with X := s.X.set! q 0, Z := s.Z.set! q 0 }
  | .M q i =>
    let v := results[i]!
    { s with X := xorAt s.X q v, hints := s.hints.push (.set v), seen := s.seen ||| v >>> 66 }
  | .noise _ => s

/-- What an operation books: lanes and numbers.  For a slot these are the lanes `2 r` and `2 r + 1`. -/
def FloorFile.books (F : FloorFile) (c : Code) (g : Listed) : List (Nat × Nat) :=
  let l := match c.op with | .noise l => l | _ => []
  let some (mask : Nat) := ((List.range l.length).zip l).foldl (fun q (i, a) => if mask.testBit i then q + a.p else q) 0
  match g with
  | .slot r mask => [(2 * r, some mask), (2 * r + 1, (l.map (·.p)).foldl (· + ·) 0)]
  | .shown t i _ cells =>
    let first := t <<< F.format[0]!
    (first + i, 1) :: cells.map fun (r, mask) => (first + F.format[1]! + r, some mask)

/-- Go backwards through the circuit, with all detectors and the observable followed. -/
def findFloor (C : Circuit) (F : FloorFile) : Except String FloorRoute := do
  unless C.observables.length = 1 do throw "the circuit must have exactly one observable"
  let more := F.listed.fold (fun n _ g => match g with | .shown _ _ _ cells => n + cells.length + 1 | _ => n) 0
  let w := ((C.ops.length + more) * C.den).log2 + 1
  let most (l : List Nat) : Nat := l.foldl max 0
  let top (f : Op → Nat) : Nat := C.ops.foldl (fun t op => max t (f op)) 0
  let qubits := 1 + top fun
    | .H q | .S q | .R q | .M q _ => q
    | .CX a b | .CZ a b => max a b
    | .noise l => most (l.map fun a => max (most a.x) (most a.z))
  let count := 1 + top fun
    | .M _ i => i
    | .noise l => most (l.map fun a => most a.m)
    | _ => 0
  let keep := 2 ^ (C.detectors.length + 2) - 1
  let mut results := Array.replicate count 0
  let mut bit := 0
  for l in C.observables ++ [] :: C.detectors do
    for i in l do
      unless i < count do throw "a detector or the observable has a result that is never measured"
      results := xorAt results i (setOf [bit])
    bit := bit + 1
  let cut := stretchesOf C
  -- the number of the first noisy operation of each stretch
  let mut starts := #[]
  let mut noisy := 0
  for ops in cut do
    starts := starts.push noisy
    noisy := noisy + (ops.filter fun | .noise _ => true | _ => false).length
  for (j, _) in F.listed do
    unless j < noisy do throw s!"there is no noisy operation number {j}"
  -- first the sets with all detectors
  let none := Array.replicate qubits 0
  let mut s : Track := { X := none, Z := none }
  let mut found : Array (Array (Code × Option Listed) × Track) := #[]
  let within (s : Track) : Nat := s.Z.foldl (fun a v => a ||| v >>> 66) (s.X.foldl (fun a v => a ||| v >>> 66) s.seen)
  let mut spans := #[]
  let mut first := C.detectors.length
  let mut high := 0
  let mut K := 66
  for j in (List.range cut.size).reverse do
    let ops := cut[j]!
    let mut marks := #[]
    let mut number := starts[j]!
    for op in ops do
      match op with
      | .noise _ =>
        marks := marks.push (codeOf op, F.listed[number]?)
        number := number + 1
      | _ => marks := marks.push (codeOf op, Option.none)
    s := { s with hints := #[], seen := 0 }
    let before := s
    s := ops.foldr (fun op s => s.gate results op) s
    let all := within { before with seen := s.seen }
    if all ≠ 0 then
      first := min first (lowest all)
      high := all.log2 + 1
    K := max K (66 + (high - min first high))
    spans := spans.push first
    found := found.push (marks, s)
  let last := within { s with seen := 0 }
  spans := spans.push (if last = 0 then first else min first (lowest last))
  K := max K (66 + (last.log2 + 1 - spans.back!))
  -- stretches at the end that meet no detector begin where the first one that meets one does: the sets there are empty,
  -- and a step from the number of detectors down to that one need not fit a lane
  let met := (spans.find? (· < C.detectors.length)).getD C.detectors.length
  spans := spans.map fun b => if b = C.detectors.length then met else b
  -- then relative to the first detector that matters
  let mut legs := #[]
  let mut total := 0
  for h : j in [0:found.size] do
    let (marks, t) := found[j]
    let b := spans[j]!
    let b' := spans[j + 1]!
    let mut used := #[]
    for (c, m) in marks do
      if let some g := m then
        for b in F.books c g do used := used.push b
    let lo := used.foldl (fun lo u => min lo u.1) (used[0]?.map (·.1) |>.getD 0)
    let account := used.foldl (fun a (lane, v) => a + v <<< (w * (lane - lo))) 0
    total := total + account <<< (w * lo)
    let hints := t.hints.toList.map fun | .edge i => i | .set v => fromDetector b v
    let short (a : Array Nat) : Nat := lanesOf K (a.map (fromDetector b'))
    legs := legs.push { marks, b, s := b - b', lo, X := short t.X, Z := short t.Z, hints, account }
  return { qubits, K, w, total, keep, results := results.map fun v => v >>> 64, legs := legs.reverse }

def markExpr (m : Code × Option Listed) : Expr := match m with
  | (c, some (.slot r mask)) => mkApp3 (mkConst ``Mark.listed) (codeExpr c) (lit r) (lit mask)
  | (c, _) => mkApp (mkConst ``Mark.plain) (codeExpr c)

/-- A pair, as a term. -/
def pairExpr (α β a b : Expr) : Expr := mkApp4 (mkConst ``Prod.mk [0, 0]) α β a b

/-- The same for the windows with runs and gaps. -/
def tagExpr (F : FloorFile) (m : Code × Option Listed) : Expr := match m with
  | (c, some (.shown t i zeros cells)) =>
    let first := t <<< F.format[0]! + F.format[1]!
    mkApp5 (mkConst ``Tag.shown) (codeExpr c) (lit t) (lit i) (lit zeros)
      (listOf (mkApp2 (mkConst ``Prod [0, 0]) nat nat) (cells.map fun (r, mask) => pairExpr nat nat (lit (first + r)) (lit mask)))
  | (c, _) => mkApp (mkConst ``Tag.plain) (codeExpr c)

/-- The windows with runs and gaps: the format, the table of the slots, and for each window its terms.  Returns the exponents
of the table. -/
def runInfo (detectors : Nat) (F : FloorFile) : (Nat × Nat) × Array Nat × Array (Array Nat) := Id.run do
  let A := detectors + 2
  let B := (F.runs.foldl (fun m (w : RunFile) => max m w.pots.size) 0).log2 + 1
  let room := 2 ^ F.format[0]!
  let mut info := Array.replicate (F.runs.size * room + 1) 0
  let mut reaches := #[]
  for h : t in [0:F.runs.size] do
    let w := F.runs[t]
    let first := t * room
    for i in [0:w.classes.size] do info := info.set! (first + i) w.classes[i]!
    let mut reach := (Array.range w.pots.size).map fun v => 2 ^ v
    for L in w.layers.reverse do
      for (u, v, _) in L do reach := reach.set! u (reach[u]! ||| reach[v]!)
    let mut r := first + F.format[1]!
    for L in w.layers do
      for (u, v, name) in L do
        info := info.set! r (name + u <<< A + reach[v]! <<< (A + B))
        r := r + 1
    reaches := reaches.push reach
  return ((A, B), info, reaches)

/-! ### The sweep over a window

These functions compute what the kernel will find, so that a long sweep can be cut into pieces, see `Paths.Swept`. -/

/-- The nodes in front with their rows and sums, and the nodes behind with the numbers of `Paths.Behind`. -/
structure Swept where
  heads : Array (Nat × Nat × Nat)
  behind : Array (Array Nat)
deriving Inhabited

/-- The numbers of a sweep: `j L m y s A`. -/
structure Widths where
  j : Nat
  L : Nat
  m : Nat
  y : Nat
  s : Nat
  A : Nat

def Widths.field (w : Widths) (i acc : Nat) : Nat := (acc >>> (i * w.A)) % 2 ^ w.A

/-- One layer more; `G` has the arcs of each tail. -/
def Swept.next (w : Widths) (q : Nat → Nat) (S : Swept) (G : Array (Nat × Array (Nat × Nat))) : Swept := Id.run do
  let new := S.heads.map fun (v, _, acc) =>
    #[w.L * w.m * (v / w.m), w.L * (v % w.m), 2 ^ w.s, w.field 1 acc <<< w.y, w.field 0 acc <<< w.A,
      (w.field 3 acc <<< w.y) <<< (2 * w.A), w.field 2 acc <<< (3 * w.A)]
  let old := S.behind.map fun e => #[e[0]!, e[1]!, e[2]! <<< w.s, e[3]! <<< w.y, e[4]!, e[5]! <<< w.y, e[6]!]
  let behind := new ++ old
  let heads := G.map fun (u, arcs) => Id.run do
    let mut row := 0
    for (r, h) in arcs do
      if let some (_, x, _) := S.heads.find? (·.1 == h) then row := row + q r * x
    let mut acc := 0
    for e in behind do
      let x := (row >>> (e[0]! + e[1]!)) % 2 ^ w.L
      unless x = 0 do
        let p := x ^ w.j
        acc := acc + (x * e[3]! + e[4]!) + (p * x * e[5]! + (e[2]! / p + 1) * e[6]!)
    return (u, 1 <<< (w.L * u) + row, acc)
  return { heads, behind }

/-- The nodes in front and behind, as terms. -/
def Swept.exprs (S : Swept) : Expr × Expr :=
  (listOf (mkConst ``Paths.Head) (S.heads.map fun (v, row, acc) => mkApp3 (mkConst ``Paths.Head.mk) (lit v) (lit row) (lit acc)).toList,
   S.behind.foldr (fun e rest => mkApp (mkAppN (mkConst ``Paths.Behind.cons) (e.map lit)) rest) (mkConst ``Paths.Behind.nil))

/-- A sweep is cut into pieces, for the memory of the kernel.  Whether and where it is cut makes no difference to the theorem. -/
register_option lerproof.pairsAtOnce : Nat := {
  defValue := 30000
  descr := "a sweep over a window is cut where the pairs of a node in front and one behind would be more than this" }

/-- Have the kernel check a certificate.  The operations are those of `base.circuit`, and `circuit` is that circuit or the
one with some of its detectors only; all other names are below `sub`.  Returns the proof of the floor for the numbers of
the certificate. -/
def loadFloor (base sub : Name) (C : Circuit) (circuit : Expr) (F : FloorFile) (R : FloorRoute) :
    CommandElabM (Expr × String) := do
  let t₀ ← IO.monoMsNow
  let pairsAtOnce := lerproof.pairsAtOnce.get (← getOptions)
  let pass := mkConst (sub ++ `pass)
  define (sub ++ `pass) (mkConst ``Backward) (mkAppN (mkConst ``Backward.mk) #[lit R.qubits, lit R.K, lit (2 ^ R.K - 1),
    lit (repeated R.K 1 R.qubits), lit C.detectors.length, lit R.keep, binExpr (R.results.push 0 |>.map lit) 0 (R.results.size + 1),
    lit 0, lit 0, lit 0, lit R.w, lit R.total])
  let many := !F.runs.isEmpty
  let ((A, B), info, reaches) := if many then runInfo C.detectors.length F else ((0, 0), F.names.push 0, #[])
  let names := mkConst (sub ++ `names)
  define (sub ++ `names) (mkConst ``Bin) (binExpr (info.map lit) 0 info.size)
  let den := mkApp (mkConst ``Circuit.den) circuit
  let op := mkConst ``Op
  let mark := mkConst (if many then ``Tag else ``Mark)
  let fmt := mkConst (sub ++ `format)
  if many then
    define (sub ++ `format) (mkConst ``Format)
      (mkApp4 (mkConst ``Format.mk) (lit F.format[0]!) (lit F.format[1]!) (lit A) (lit B))
  -- the arguments with which the terms of the two kinds of passes begin
  let front := if many then #[pass, fmt, den, names] else #[pass, den, names]
  let laneW := mkApp (mkConst ``Backward.w) pass
  let width := if many then mkApp2 (mkConst ``Nat.mul) laneW else
    mkApp2 (mkConst ``Nat.mul) (mkApp2 (mkConst ``Nat.mul) (mkNatLit 2) laneW)
  let mut b := lit (R.legs.back?.map (·.b) |>.getD 0)
  let mut proof := mkApp (mkAppN (mkConst (if many then ``Backward.Stages.done else ``Backward.Legs.done)) front) b
  let mut ops := nil op
  let mut accs := nil nat
  let mut n := lit 0
  let mut X := lit 0
  let mut Z := lit 0
  for j in (List.range R.legs.size).reverse do
    let l := R.legs[j]!
    let mine := mkConst (item base "ops" j)
    let marks := mkConst (item sub "marks" j)
    define (item sub "marks" j) (mkApp (mkConst ``List [0]) mark) (listOf mark (l.marks.map (if many then tagExpr F else markExpr)).toList)
    let c := lit (l.marks.foldl (fun n m => n + match m.2 with | some (.shown _ _ _ cells) => cells.length + 1 | _ => 1) 0)
    let acc := mkConst (item sub "account" j)
    define (item sub "account" j) nat (lit l.account)
    let hints := natList l.hints
    let X' := mkConst (item sub "bits" j)
    let Z' := mkConst (item sub "phases" j)
    define (item sub "bits" j) nat (lit l.X)
    define (item sub "phases" j) nat (lit l.Z)
    let b' := lit (l.b - l.s)
    -- the lanes of a slot are two, and the pass of `SoundWindow` counts slots
    let lo := lit (if many then l.lo else l.lo / 2)
    let args := #[lit l.b, lit l.s, b', lo, X, Z, X', Z']
    evaluate (item sub "leg" j)
      (mkAppN (mkConst (if many then ``Backward.stageOk else ``Backward.legOk)) (front ++ #[marks, c] ++ args ++ #[hints, acc]))
    prove (item sub "same" j) (mkApp3 (mkConst ``Eq [1]) (mkApp (mkConst ``List [0]) op)
      (mkApp4 (mkConst ``List.map [0, 0]) mark op (mkConst (if many then ``Tag.op else ``Mark.op)) marks) mine)
      (mkApp2 (mkConst ``Eq.refl [1]) (mkApp (mkConst ``List [0]) op) mine)
    proof := mkAppN (mkConst (if many then ``Backward.Stages.more else ``Backward.Legs.more)) (front ++ #[marks, mine, ops, c] ++ args ++
      #[acc, n, hints, accs, mkConst (item sub "leg" j), mkConst (item sub "same" j), proof])
    ops := append op mine ops
    accs := mkApp3 (mkConst ``List.cons [0]) nat (mkApp2 (mkConst ``Nat.shiftLeft) acc (width lo)) accs
    n := mkApp2 (mkConst ``Nat.add) c n
    X := X'; Z := Z'; b := b'
  prove (sub ++ `legs) (mkAppN (mkConst (if many then ``Backward.Stages else ``Backward.Legs))
    (front ++ #[mkApp (mkConst ``Circuit.ops) circuit, b, X, Z, accs, n]))
    proof
  let t₁ ← IO.monoMsNow
  let N := lit R.results.size
  evaluate (sub ++ `masks) (mkApp (mkConst ``Backward.masksOk) pass)
  evaluate (sub ++ `read) (mkApp3 (mkConst ``Backward.resultsOk) pass N circuit)
  evaluate (sub ++ `paid) (mkAppN (mkConst ``Backward.paidOk) #[pass, den, n, accs])
  let t₂ ← IO.monoMsNow
  let c (a : Name) := mkConst (sub ++ a)
  if many then
    let z := lit F.format[2]!
    let two := mkApp2 (mkConst ``Prod [0, 0]) nat nat
    let twos := mkApp (mkConst ``List [0]) two
    let fan := mkApp2 (mkConst ``Prod [0, 0]) nat twos
    let fans := mkApp (mkConst ``List [0]) fan
    let spec := mkConst ``Paths.Spec
    let total := mkApp (mkConst ``Backward.total) pass
    let front := #[fmt, names, den, laneW, total, z]
    let mut found : Array (Expr × Expr) := #[]
    for h : t in [0:F.runs.size] do
      let w := F.runs[t]
      let mut r := t <<< F.format[0]! + F.format[1]!
      let mut layers := #[]
      let mut fanned := #[]
      for L in w.layers do
        -- the arcs of each tail
        let mut groups : Array (Nat × Array Expr) := #[]
        let mut arcs : Array (Nat × Array (Nat × Nat)) := #[]
        for (u, v, _) in L do
          let a := pairExpr nat nat (lit r) (lit v)
          if (groups.back?.map (·.1)) == some u then
            groups := groups.modify (groups.size - 1) fun g => (g.1, g.2.push a)
            arcs := arcs.modify (arcs.size - 1) fun g => (g.1, g.2.push (r, v))
          else
            groups := groups.push (u, #[a])
            arcs := arcs.push (u, #[(r, v)])
          r := r + 1
        layers := layers.push (listOf fan (groups.toList.map fun g => pairExpr nat twos (lit g.1) (listOf two g.2.toList)))
        fanned := fanned.push arcs
      -- the pieces of the sweep, from the end
      let size := w.layers.size
      let numbers : Widths := { j := w.numbers[2]!, L := size * (w.numbers[5]! + 1) + w.numbers[6]!, m := 2 ^ w.numbers[6]!,
                                y := w.numbers[4]!, s := w.numbers[3]!, A := w.numbers[4]! * (size + 1) }
      let q (r : Nat) : Nat := (R.total >>> (R.w * r)) % 2 ^ R.w
      let mut state : Swept := { heads := #[(0, 1, (1 + 1 <<< numbers.A) + (1 <<< (2 * numbers.A) + 1 <<< (3 * numbers.A)))], behind := #[] }
      let mut states := #[]
      let mut parts : Array (List Expr) := #[]
      let mut part := []
      let mut pairs := 0
      for i in (List.range size).reverse do
        let more := fanned[i]!.size * (state.behind.size + state.heads.size)
        if pairsAtOnce < pairs + more ∧ !part.isEmpty then
          states := states.push state
          parts := parts.push part
          part := []
          pairs := 0
        state := state.next numbers q fanned[i]!
        part := layers[i]! :: part
        pairs := pairs + more
      states := states.push state
      parts := parts.push part
      let mut all := nil fans
      for h : i in [0:parts.size] do
        let mine := item sub s!"layers{t}_" i
        define mine (mkApp (mkConst ``List [0]) fans) (listOf fans parts[i])
        all := if i = 0 then mkConst mine else append fans (mkConst mine) all
      define (item sub "layers" t) (mkApp (mkConst ``List [0]) fans) all
      define (item sub "potentials" t) (mkConst ``Bin) (binExpr (w.pots.push 0 |>.map lit) 0 (w.pots.size + 1))
      define (item sub "reach" t) (mkConst ``Bin) (binExpr (reaches[t]!.push 0 |>.map lit) 0 (w.pots.size + 1))
      let mine (a : String) := mkConst (item sub a t)
      let sp := mine "spec"
      define (item sub "spec" t) spec (mkAppN (mkConst ``Paths.Spec.mk) (#[lit t, mine "potentials", mine "reach",
        lit (w.pots.size - 1), lit 0, mine "layers"] ++ w.numbers.map lit))
      evaluate (item sub "graph" t) (mkAppN (mkConst ``Paths.graphOk) #[fmt, names, sp])
      evaluate (item sub "small" t) (mkAppN (mkConst ``Paths.smallOk) #[laneW, total, sp])
      let acc := (state.heads.find? (·.1 = w.pots.size - 1)).elim 0 (·.2.2)
      let J := lit (numbers.field 0 acc + numbers.field 1 acc)
      let K := lit (numbers.field 2 acc + numbers.field 3 acc)
      let summed := mkAppN (mkConst ``Paths.Summed) #[laneW, total, sp, J, K]
      let rate := mkApp2 (mkConst ``Paths.rateK) laneW total
      let ofSpec (f : Name) := mkApp (mkConst (``Paths.Spec ++ f)) sp
      let (js, ss, ys, fin) := (ofSpec `j, ofSpec `s, ofSpec `y, ofSpec `fin)
      if parts.size = 1 then
        prove (item sub "summed" t) summed (mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) (mkConst ``Bool.true))
      else
        let (Ls, ms, As) := (lit numbers.L, lit numbers.m, lit numbers.A)
        let yes (n : Name) := mkConst n
        let mut swept := default
        let mut done := default
        for h : i in [0:parts.size] do
          let St := mkConst (item sub s!"heads{t}_" i)
          let V := mkConst (item sub s!"behind{t}_" i)
          let (eSt, eV) := states[i]!.exprs
          define (item sub s!"heads{t}_" i) (mkApp (mkConst ``List [0]) (mkConst ``Paths.Head)) eSt
          define (item sub s!"behind{t}_" i) (mkConst ``Paths.Behind) eV
          let these := mkConst (item sub s!"layers{t}_" i)
          let piece := item sub s!"piece{t}_" i
          if i = 0 then
            evaluate piece (mkAppN (mkConst ``Paths.lastOk) #[rate, js, ss, ys, Ls, ms, As, fin, these, St, V])
            swept := mkAppN (mkConst ``Paths.Swept.last) #[rate, js, ss, ys, Ls, ms, As, fin, these, St, V, yes piece]
            done := these
          else
            let St₀ := mkConst (item sub s!"heads{t}_" (i - 1))
            let V₀ := mkConst (item sub s!"behind{t}_" (i - 1))
            evaluate piece (mkAppN (mkConst ``Paths.pieceOk) #[rate, js, ss, ys, Ls, ms, As, St₀, V₀, these, St, V])
            swept := mkAppN (mkConst ``Paths.Swept.more) #[rate, js, ss, ys, Ls, ms, As, fin, these, done, St₀, St, V₀, V, yes piece, swept]
            done := append fans these done
        let St := mkConst (item sub s!"heads{t}_" (parts.size - 1))
        let V := mkConst (item sub s!"behind{t}_" (parts.size - 1))
        let (ds, us, start) := (ofSpec `δ, ofSpec `μ, ofSpec `start)
        let gs := mine s!"layers"
        prove (item sub "swept" t) (mkAppN (mkConst ``Paths.Swept) #[rate, js, ss, ys, Ls, ms, As, fin, gs, St, V]) swept
        evaluate (item sub "end" t) (mkAppN (mkConst ``Paths.endOk) #[ys, ds, us, start, Ls, ms, As, gs, St, V, J, K])
        prove (item sub "summed" t) summed (mkAppN (mkConst ``Paths.Swept.sums) #[rate, js, ss, ys, Ls, ms, As, fin, ds, us, start, J, K,
          gs, St, V, mine "swept", mine "end"])
      evaluate (item sub "value" t) (mkAppN (mkConst ``Paths.valueOk) #[fmt, names, den, laneW, total, sp, z, J, K])
      found := found.push (J, K)
    let mut chain := mkApp (mkAppN (mkConst ``Paths.Chain.done) front) (lit F.runs.size)
    let mut after := nil spec
    let mut sumF := 0
    let mut sumW := 0
    for t in (List.range F.runs.size).reverse do
      let mine (a : String) := mkConst (item sub a t)
      let true' := mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) (mkConst ``Bool.true)
      chain := mkAppN (mkConst ``Paths.Chain.more) (front ++ #[mine "spec", after, lit t, lit sumF, lit sumW, found[t]!.1, found[t]!.2,
        true', mine "graph", mine "small", mine "summed", mine "value", chain])
      after := mkApp3 (mkConst ``List.cons [0]) spec (mine "spec") after
      sumF := F.runs[t]!.numbers[9]! + sumF
      sumW := F.runs[t]!.numbers[10]! + sumW
    define (sub ++ `specs) (mkApp (mkConst ``List [0]) spec) after
    prove (sub ++ `chain) (mkAppN (mkConst ``Paths.Chain) (front ++ #[c `specs, lit 0, lit sumF, lit sumW])) chain
    evaluate (sub ++ `sum) (mkAppN (mkConst ``Paths.sumOk) #[mkApp (mkConst ``Paths.several) (c `specs), z, lit sumF, lit sumW,
      lit F.x, lit F.y])
    let t₃ ← IO.monoMsNow
    return (mkAppN (mkConst ``Backward.stages_sound) #[pass, circuit, fmt, names, N, b, X, Z, n, lit F.x, lit F.y, z, lit sumF, lit sumW,
      accs, c `specs, c `masks, c `read, c `legs, c `paid, c `chain, c `sum], s!"pass {t₁ - t₀}, results {t₂ - t₁}, windows {t₃ - t₂}")
  if !F.slabs.isEmpty then
    let arc := mkConst ``Trellis.Arc
    let arcs := mkApp (mkConst ``List [0]) arc
    let layersTy := mkApp (mkConst ``List [0]) arcs
    let nats := mkApp (mkConst ``List [0]) nat
    let pair (α β a b : Expr) : Expr := mkApp4 (mkConst ``Prod.mk [0, 0]) α β a b
    let gap := mkApp2 (mkConst ``Prod [0, 0]) nat nats
    let gaps := mkApp (mkConst ``List [0]) gap
    let key := mkApp2 (mkConst ``Prod [0, 0]) nats gaps
    let w := mkApp (mkConst ``Backward.w) pass
    let total := mkApp (mkConst ``Backward.total) pass
    let front := #[den, w, names, total]
    let most := F.slabs.foldl (fun m B => max m (B.layers.foldl (fun n A => n + A.size) 0)) 0
    let M := lit most
    let one := mkConst ``Trellis.Slab
    -- each slab: its terms, and what it hands on
    let mut slot := 0
    let mut sumF := 0
    let mut sumW := 0
    let mut parts : Array (Array Expr) := #[]
    let mut links : Array (Expr × Expr × Expr × Nat × Nat × Nat) := #[]
    for i in [0:F.slabs.size] do
      let B := F.slabs[i]!
      -- the layers, with the slots in their order; and for each layer the nodes where it begins
      let first := slot
      let mut layers := #[]
      let mut keys := #[]
      let mut here := #[B.start]
      let mut quiet := 1
      for A in B.layers do
        let mut l := #[]
        let mut next := #[]
        for (t, h) in A do
          l := l.push (mkApp3 (mkConst ``Trellis.Arc.mk) (lit slot) (lit t) (lit h))
          quiet := quiet * (C.den - (R.total >>> (R.w * (2 * slot + 1))) % 2 ^ R.w)
          slot := slot + 1
          unless next.contains h do next := next.push h
        layers := layers.push (listOf arc l.toList)
        let to (w : Nat) : List Nat := w :: (List.range B.pots.size).filter fun u => B.reach[w]!.testBit u
        keys := keys.push (pair nats gaps (natList here.toList) (listOf gap (here.toList.map fun w => pair nat nats (lit w) (natList (to w)))))
        here := next
      define (item sub "keys" i) (mkApp (mkConst ``List [0]) key) (listOf key keys.toList)
      define (item sub "potentials" i) (mkConst ``Bin) (binExpr (B.pots.push 0 |>.map lit) 0 (B.pots.size + 1))
      define (item sub "reach" i) (mkConst ``Bin) (binExpr (B.reach.push 0 |>.map lit) 0 (B.reach.size + 1))
      define (item sub "nodes" i) nats (natList (List.range B.pots.size))
      let mine (a : String) := mkConst (item sub a i)
      let rest (a : Expr) := #[mine "potentials", mine "reach", mine "nodes", lit B.start, lit B.fin, a, mine "keys", lit B.theta,
        lit B.capn, lit B.low, lit B.c, lit B.k]
      match B.claim with
      | none =>
        define (item sub "layers" i) layersTy (listOf arcs layers.toList)
        parts := parts.push (rest (mine "layers"))
      | some (value, mass) =>
        -- the layers one by one, and the lists of the layers behind each of them
        let behind (l : Nat) := mkConst (item (item sub "layers" i) "from" l)
        define (behind layers.size).constName! layersTy (nil arcs)
        for l in (List.range layers.size).reverse do
          define (item (item sub "layers" i) "at" l) arcs layers[l]!
          define (behind l).constName! layersTy
            (mkApp3 (mkConst ``List.cons [0]) arcs (mkConst (item (item sub "layers" i) "at" l)) (behind (l + 1)))
        define (item sub "slab" i) one (mkAppN (mkConst ``Trellis.Slab.mk) (rest (behind 0)))
        let rate := mkApp3 (mkConst ``Trellis.Slab.rate) w total (mine "slab")
        let mut paths := mkApp2 (mkConst ``Trellis.allOk_nil) rate (lit B.capn)
        for l in (List.range layers.size).reverse do
          let A := mkConst (item (item sub "layers" i) "at" l)
          evaluate (item (item sub "paths" i) "at" l) (mkApp4 (mkConst ``Trellis.layerOk) rate (lit B.capn) A (behind (l + 1)))
          paths := mkAppN (mkConst ``Trellis.allOk_cons) #[rate, lit B.capn, A, behind (l + 1),
            mkConst (item (item sub "paths" i) "at" l), paths]
        let size := slot - first
        let F₁ := sumF + quiet * value * C.den ^ (2 * most - (size + B.c))
        let W₁ := sumW + mass * C.den ^ (most - size)
        evaluate (item sub "step" i) (mkAppN (mkConst ``Trellis.slabStep) (front ++ #[M, mine "slab", lit first, lit sumF, lit sumW,
          mkApp3 (mkConst ``Trellis.reached) (lit slot) (lit F₁) (lit W₁)]))
        links := links.push (mine "slab", paths, mine "step", first, sumF, sumW)
        sumF := F₁
        sumW := W₁
    if h : parts.size = 1 then
      let more := parts[0]
      evaluate (sub ++ `slab) (mkAppN (mkConst ``Trellis.slabOk) (front ++ more ++ #[lit F.x, lit F.y]))
      let t₃ ← IO.monoMsNow
      return (mkAppN (mkConst ``Backward.slab_sound) (#[pass, circuit, names, N, b, X, Z, n, lit F.x, lit F.y, accs] ++ more ++
        #[c `masks, c `read, c `legs, c `paid, c `slab]), s!"pass {t₁ - t₀}, results {t₂ - t₁}, slab {t₃ - t₂}")
    -- the chain of the slabs, from the last one
    let mut chain := mkAppN (mkConst ``Trellis.Chain.done) (front ++ #[M, lit slot, lit sumF, lit sumW])
    let mut after := nil one
    let mut s₁ := slot
    let mut F₁ := sumF
    let mut W₁ := sumW
    for (sp, paths, step, s, F', W') in links.reverse do
      chain := mkAppN (mkConst ``Trellis.Chain.more) (front ++ #[M, sp, after, lit s, lit F', lit W', lit s₁, lit F₁, lit W₁,
        lit sumF, lit sumW, paths, step, chain])
      after := mkApp3 (mkConst ``List.cons [0]) one sp after
      s₁ := s; F₁ := F'; W₁ := W'
    define (sub ++ `slabs) (mkApp (mkConst ``List [0]) one) after
    prove (sub ++ `chain) (mkAppN (mkConst ``Trellis.Chain) (front ++ #[M, c `slabs, lit 0, lit 0, lit 0, lit sumF, lit sumW])) chain
    evaluate (sub ++ `sum) (mkAppN (mkConst ``Trellis.sumOk) #[den, M, lit sumF, lit sumW, lit F.x, lit F.y])
    let t₃ ← IO.monoMsNow
    return (mkAppN (mkConst ``Backward.chain_sound) #[pass, circuit, names, N, b, X, Z, n, M, lit F.x, lit F.y, lit sumF, lit sumW,
      accs, c `slabs, c `masks, c `read, c `legs, c `paid, c `chain, c `sum], s!"pass {t₁ - t₀}, results {t₂ - t₁}, slabs {t₃ - t₂}")
  let spec := mkConst ``Line.Spec
  let specs := mkConst (sub ++ `specs)
  define (sub ++ `specs) (mkApp (mkConst ``List [0]) spec)
    (listOf spec (F.lines.map fun sp => mkApp4 (mkConst ``Line.Spec.mk) (lit sp.n) (lit sp.h) (lit sp.cap) (lit sp.low)).toList)
  let M := lit (F.lines.foldl (fun m sp => max m sp.n) 0)
  evaluate (sub ++ `lines) (mkAppN (mkConst ``Line.floorOk)
    #[den, mkApp (mkConst ``Backward.w) pass, names, mkApp (mkConst ``Backward.total) pass, M, specs, lit F.x, lit F.y])
  let t₃ ← IO.monoMsNow
  return (mkAppN (mkConst ``Backward.floor_sound) #[pass, circuit, names, N, b, X, Z, n, M, lit F.x, lit F.y, accs, specs,
    c `masks, c `read, c `legs, c `paid, c `lines], s!"pass {t₁ - t₀}, results {t₂ - t₁}, lines {t₃ - t₂}")

/-- `circuit_floor name "circuit.stim" "floor.txt"` proves `name.floor`: every decoder of the circuit fails at least as often as
the certificate says.  If the certificate has a mask, it proves `name.floor_strip` instead: every decoder that reads only
the detectors of the mask `name.strip` fails at least that often.  If the certificate is refused, nothing is left of it. -/
elab "circuit_floor " name:ident stim:str path:str : command => atomically <| withLargeProofs do
  let base := (← getCurrNamespace) ++ name.getId
  let start ← IO.monoMsNow
  let C ← match Stim.readStim (← IO.FS.readFile stim.getString) with
    | .ok C => pure C
    | .error e => throwErrorAt stim "{stim}: {e}"
  let F ← match readFloor (← IO.FS.readFile path.getString) with
    | .ok F => pure F
    | .error e => throwErrorAt path "{path}: {e}"
  let sub := base ++ (if F.strip.isSome then `stripWindow else `window)
  -- with a mask, the certificate is checked against the circuit in which the other detectors never fire
  let seen := match F.strip with
    | some mask => C.keep mask
    | none => C
  let R ← match findFloor seen F with
    | .ok R => pure R
    | .error e => throwErrorAt path "{path}: {e}"
  let read ← IO.monoMsNow
  loadOps base C
  let circuit ← match F.strip with
    | some mask =>
      if mask ≥ 2 ^ C.detectors.length then throwErrorAt path "{path}: the mask names a detector that is not there"
      define (base ++ `strip) nat (lit mask)
      define (sub ++ `circuit) (mkConst ``Circuit)
        (mkApp2 (mkConst ``Circuit.keep) (mkConst (base ++ `circuit)) (mkConst (base ++ `strip)))
      pure (mkConst (sub ++ `circuit))
    | none => pure (mkConst (base ++ `circuit))
  let (proof, times) ← loadFloor base sub seen circuit F R
  prove (sub ++ `proved) (← liftTermElabM (Meta.inferType proof)) proof
  let id (a : Name) := mkIdent (`_root_ ++ a)
  let whom ← match F.strip with
    | some mask =>
      elabCommand <| ← `(/-- Every decoder of the circuit that reads only the detectors of the mask fails at least this often. -/
        theorem $(id (base ++ `floor_strip)) (D : Nat → Nat) (reads : ∀ s, D s = D (s &&& $(id (base ++ `strip)))) :
            ($(Syntax.mkNatLit F.x) : Rat) / $(Syntax.mkNatLit F.y) ≤ Circuit.ler $(id (base ++ `circuit)) D :=
          Circuit.floor_strip (C := $(id (base ++ `circuit))) (mask := $(id (base ++ `strip))) $(id (sub ++ `proved)) D reads)
      let kept := (List.range C.detectors.length).filter mask.testBit
      pure s!"for every decoder that reads only {kept.length} of the {C.detectors.length} detectors, the mask {base ++ `strip}"
    | none =>
      elabCommand <| ← `(/-- Every decoder of the circuit fails at least this often. -/
        theorem $(id (base ++ `floor)) (D : Nat → Nat) :
            ($(Syntax.mkNatLit F.x) : Rat) / $(Syntax.mkNatLit F.y) ≤ Circuit.ler $(id (base ++ `circuit)) D :=
          $(id (sub ++ `proved)) D)
      pure "for every decoder"
  let nodes := F.slabs.foldl (fun n B => n + B.pots.size) 0
  let what := match F.slabs.size with
    | 0 => if !F.runs.isEmpty then s!"windows of runs and gaps, {F.runs.size} in number, with {""
      }{F.runs.foldl (fun n w => n + w.pots.size) 0} nodes" else s!"{F.lines.size} lines"
    | 1 => s!"a slab of {F.slabs[0]!.layers.size} layers and {nodes} nodes"
    | k => s!"{k} slabs with {nodes} nodes"
  let what := if F.slabs.any (·.claim.isSome) then what ++ ", checked in pieces," else what
  logInfo m!"logical error rate at least {F.x}/{F.y} {whom}; {what} with {if F.runs.isEmpty then F.names.size else F.runs.foldl (fun n w => n + w.layers.foldl (· + ·.size) 0) 0} slots, {""
    }{F.listed.size} listed operations of {C.ops.length} in {R.legs.size} stretches, lanes of {R.K} bits; {""
    }milliseconds: files {read - start}, {times}"

end LerProof.Load
