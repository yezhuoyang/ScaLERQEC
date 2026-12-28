import LerProof.LoadBackward
import LerProof.LocalCircuit
/-!
# Certificates for matching decoders

The command `circuit_certificate name "circuit.stim" "file"` reads a Stim circuit and a certificate.  It ends with theorems
about `name.circuit`, the operations of the Stim file, and `name.graph`, the graph of the decoder:

* `name.bound`: a decoder within the contract has at most this logical error rate;
* `name.weaker`: how the bound falls when the noise becomes weaker and the decoder keeps its weights;
* `name.corrects`: so many faults never cause a failure.

The command `chain_certificate name "file"` does the same for a detector error model `name.dem` in the file, with the theorems
`name.bound` and `name.below`, which is about all models with the same mechanisms, none of them more likely.

A certificate file holds the statement, the links and the potentials.  The potentials have few digits, so that the file
stays small.  Everything else is computed here from the links: the neighbourhoods with their distances and the prices of
runs.  The kernel then checks the tables node by node.  Nothing in this file is trusted.

**Large certificates.**  The tables of a node are numbers with a lane for every node, so all tables together grow with the
square of the circuit, and the kernel needs them as they are.  They do not have to be in the memory of one process.  The
command is a sequence of steps, and it leaves out every step whose results are in the environment already.  With
two numbers after the file names, megabytes and seconds, it does only as many steps as this memory and this time allow, and
says whether steps are left.  So the certificate can be checked by a chain of files, each of which imports the one before:

    circuit_certificate run "circuit.stim" "certificate.txt" 1000 400     -- in `ProofPart1.lean`, `ProofPart2.lean`, …
    circuit_certificate run "circuit.stim" "certificate.txt"              -- in `Proof.lean`, which imports the last part

What an imported file has defined is in memory only as far as the kernel reads it, and the checks at a node read the tables
of the nodes around it and no others.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command

/-- The numbers that describe the layout of the local tables. -/
structure Layout where
  W : Nat
  ρ : Nat
  kd : Nat
  kr : Nat
  s : Nat
  k : Nat
  z : Nat
  B : Nat
  G : Nat

/-- Thresholds for each number of faults below `t`, with one entry for each node, shifted by `G`. -/
structure Counting where
  after : Array (Array Nat)
  before : Array (Array Nat)

def Counting.t (O : Counting) : Nat := O.after.size

/-- A certificate file.  `F` has the statement, and for each node its detector and its links.  `text` has the line with
the two potentials of each node as it is in the file; a line that is not needed any more is empty. -/
structure LocalFile where
  F : File
  S : Layout
  e : Array Nat
  f : Array Nat
  stop : Array Nat
  text : Array String
  count : Option Counting

/-- Apply `f` to all entries of an array, on several threads. -/
def mapAll {α β : Type} (f : Nat → α → β) (a : Array α) : Array β :=
  let size := (a.size + 63) / 64
  let tasks := (Array.range 64).map fun j =>
    Task.spawn fun _ => (a.extract (j * size) ((j + 1) * size)).mapIdx fun i x => f (j * size + i) x
  tasks.foldl (fun out t => out ++ t.get) (Array.mkEmpty a.size)

/-- An edge is given by its weight, a mask for its observables, and its detectors. -/
def shortEdge : List Nat → Option Edge
  | w :: obs :: dets => some { w, D := dets, L := bitsOf obs }
  | _ => none

/-- Six hexadecimal digits stand for one entry of a potential, two for the exponent and four for the mantissa. -/
partial def unpack (k count packed : Nat) : Nat :=
  if count ≤ 1 then (packed % 65536) <<< (packed >>> 16) else
    let half := count / 2
    unpack k half (packed % 2 ^ (24 * half)) + unpack k (count - half) (packed >>> (24 * half)) <<< (k * half)

/-- A file that is read line by line.  A certificate is large and most of it is the potentials, which few steps need: so
the file is never in memory as a whole.  `ready` has the lines that were read and not used yet, `rest` the beginning of the
line after them. -/
structure Lines where
  handle : IO.FS.Handle
  ready : IO.Ref (List String)
  rest : IO.Ref String
  ended : IO.Ref Bool

def Lines.of (path : String) : IO Lines :=
  return { handle := ← IO.FS.Handle.mk path .read, ready := ← IO.mkRef [], rest := ← IO.mkRef "", ended := ← IO.mkRef false }

/-- The next line, or an empty one after the end of the file. -/
partial def Lines.next (L : Lines) : IO String := do
  match ← L.ready.get with
  | l :: ls =>
    L.ready.set ls
    return l
  | [] =>
    if ← L.ended.get then return ""
    let piece ← L.handle.read 4194304
    if piece.isEmpty then
      L.ended.set true
      return ← L.rest.modifyGet fun l => (l, "")
    let some text := String.fromUTF8? piece | throw <| IO.userError "the certificate is not plain text"
    let lines := ((← L.rest.modifyGet fun l => (l, "")) ++ text).splitOn "\n"
    L.rest.set (lines.getLast?.getD "")
    L.ready.set lines.dropLast
    L.next

abbrev Pull := ReaderT Lines IO

/-- The next line that is no remark. -/
partial def Pull.next : Pull String := do
  let l ← (← read).next
  if l.startsWith "#" then Pull.next else return l

def Pull.line : Pull (List Nat) := return nums (← Pull.next)

def Pull.block {α : Type} (f : List Nat → Option α) : Pull (Array α) := do
  let [c] ← Pull.line | throw <| IO.userError "a count is expected"
  let mut out := Array.mkEmpty c
  for _ in [0:c] do
    let some a := f (← Pull.line) | throw <| IO.userError "bad entry"
    out := out.push a
  return out

/-- Read a certificate.  The edges of the graph are many, and only the steps for the circuit need them: without `edges`
they are left out.  So are the potentials of the nodes before `first n`, where `n` is the number of nodes; those of the last
node are always read. -/
def localFile (edges : Bool := true) (first : Nat → Nat := fun _ => 0) : Pull LocalFile := do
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
  let [n, m, δ, κ, t, W, ρ, kd, kr, s, k, z, B, G] ← line | throw <| IO.userError "bad shape"
  let mut links : Array Link := #[]
  let mut adj : Array (Array Nat) := Array.replicate (n + 2) #[]
  for i in [0:m] do
    let [u, v, w, q] ← line | throw <| IO.userError "bad link"
    links := links.push { u, v, w, q }
    adj := (adj.modify u (·.push i)).modify v (·.push i)
  let mut rows : Array Row := #[]
  let mut e : Array Nat := #[]
  let mut f : Array Nat := #[]
  let mut stop : Array Nat := #[]
  for a in [0:n + 2] do
    let [det, e', f', stop'] ← line | throw <| IO.userError "bad node"
    rows := rows.push { det, adj := adj[a]!.toList, e := 0, col := 0, run := 0, x := 0, y := 0 }
    e := e.push e'
    f := f.push f'
    stop := stop.push stop'
  let from' := first n
  let mut text := Array.mkEmpty (n + 2)
  for a in [0:n + 2] do
    let l ← next
    text := text.push (if a ≥ from' || a = n + 1 then l else "")
  if text.back!.isEmpty then throw <| IO.userError "potentials are missing"
  let mut count := none
  let after ← next
  unless after.trimAscii.toString.isEmpty do
    let [t] := nums after | throw <| IO.userError "bad number of faults"
    let mut after := #[]
    let mut before := #[]
    for _ in [0:t] do
      after := after.push ((← line).toArray.map (min (B + 2 * G)))
      before := before.push ((← line).toArray.map (min (B + 2 * G)))
    count := some { after, before }
  let bits (v : Nat) : Nat := if v = 0 then 0 else v.log2 + 1
  let shape : Shape := { n, m, δ, κ, kd := bits W + 3, kr := t + 3, k := 2 * bits (n + 2) + t + 3, t, s := 0, z := 0, B := 0, G := 0 }
  return { F := { den, mechs, part, rest, mask, gauge, counts := counts.toArray, forest, shape, links, rows, order := none },
           S := { W, ρ, kd, kr, s, k, z, B, G }, e, f, stop, text, count }

/-- The two potentials of node `a`, with all their lanes. -/
def LocalFile.potentials (C : LocalFile) (a : Nat) : Option (Nat × Nat) :=
  let S := C.S
  let δ := C.F.shape.δ
  let lo := S.z - (C.e[a]! + C.F.shape.κ) / δ
  let c := S.z + (C.e[a]! + (δ - 1)) / δ
  let full (packed : Nat) : Nat :=
    let part := unpack S.k (c + 1 - lo) packed
    part <<< (S.k * lo) + repeated S.k (part >>> (S.k * (c - lo))) (S.B + S.G - c - 1) <<< (S.k * (c + 1))
  match nums C.text[a]! with
  | [x, y] => some (full x, full y)
  | _ => none

/-! ## Tables -/

/-- In each lane `x - y`, or zero if `y` is larger. -/
def saturated (k H x y : Nat) : Nat :=
  let d := (x ||| H) - y
  let m := (d &&& H) >>> (k - 1)
  d &&& (m <<< (k - 1) - m)

/-- In each lane the larger one of two numbers. -/
def larger (k H x y : Nat) : Nat :=
  let m := (((x ||| H) - y) &&& H) >>> (k - 1)
  y ^^^ ((x ^^^ y) &&& (m <<< (k - 1) - m))

/-- Repeat `step` at the nodes of `start`, and at the nodes of `to b` for every node `b` whose entry has changed, until
nothing changes.  If `step` only makes entries larger, the result is the least solution above `init`.  Also returns the nodes
whose entries have changed. -/
def spread (to : Nat → Array Nat) (init : Array Nat) (start : Array Nat) (step : Array Nat → Nat → Nat) :
    Array Nat × Array Nat := Id.run do
  let mut out := init
  let mut waits := Array.replicate init.size false
  let mut changed := Array.replicate init.size false
  let mut list := #[]
  let mut queue := #[]
  for b in start do
    unless waits[b]! do
      waits := waits.set! b true
      queue := queue.push b
  let mut i := 0
  while i < queue.size do
    let b := queue[i]!
    i := i + 1
    waits := waits.set! b false
    let new := step out b
    if new ≠ out[b]! then
      out := out.set! b new
      unless changed[b]! do
        changed := changed.set! b true
        list := list.push b
      for a in to b do
        unless waits[a]! do
          waits := waits.set! a true
          queue := queue.push a
  return (out, list)

/-- The node at the other end of each link at `b`, with the link. -/
def neighbours (C : LocalFile) : Array (Array (Nat × Link)) :=
  C.F.rows.mapIdx fun b r => (r.adj.map fun i => (Tables.other C.F.links[i]! b, C.F.links[i]!)).toArray

/-- The number `v` in lane `b`, if this is one of the `count` lanes from `lo` on. -/
def inLane (k lo count b v : Nat) : Nat := if lo ≤ b && b < lo + count then v <<< (k * (b - lo)) else 0

/-- The links and what follows from them for all tables.  The tables are computed for a few lanes at a time, which are the lanes
of a block of nodes; `to[b]` has the nodes whose entries depend on that of `b`. -/
structure Web where
  C : LocalFile
  adj : Array (Array (Nat × Link))
  to : Array (Array Nat)
  /-- A node that no run has reached keeps the price one in every lane.  This holds if the links at each node are cheap. -/
  quiet : Bool

/-- Number of lanes that are computed together. -/
def blockSize : Nat := 128

def Web.of (C : LocalFile) : Web :=
  let n := C.F.shape.n
  let adj := neighbours C
  let to := adj.mapIdx fun b l => if b = n then #[] else (l.map (·.1)).filter (· ≤ n)
  let quiet := (adj.extract 0 (n + 1)).all fun l =>
    l.foldl (fun s (a, l) => if a ≥ n then s else s + l.q) 0 < 2 ^ C.F.shape.t
  { C, adj, to, quiet }

/-- For each node, the radius minus the distances from the nodes `lo … lo + count - 1` to it, one lane for each of them.  Also
returns the nodes that are reached from elsewhere. -/
def Web.colBlock (N : Web) (lo count : Nat) : Array Nat × Array Nat :=
  let n := N.C.F.shape.n
  let k := N.C.S.kd
  let H := repeated k (2 ^ (k - 1)) count
  let ones := repeated k 1 count
  let own (b : Nat) : Nat := inLane k lo count b N.C.S.ρ
  let init : Array Nat := Id.run do
    let mut a := Array.replicate (n + 2) 0
    for b in [lo:lo + count] do a := a.set! b (own b)
    return a
  let start : Array Nat := Id.run do
    let mut s := #[]
    for b in [lo:lo + count] do
      for (a, _) in N.adj[b]! do
        if a ≤ n then s := s.push a
    return s
  spread (N.to[·]!) init start fun out b =>
    N.adj[b]!.foldl (init := out[b]!) fun c (a, l) =>
      if a = n then c else
        let v := if a = n + 1 then own a else out[a]!
        if v = 0 then c else larger k H c (saturated k H v (l.w * ones))

/-- For each node up to the far side, the prices of the runs from the nodes `lo … lo + count - 1` to it, one lane for each of
them.  Also returns the nodes that these runs reach, and the price one in every lane, which all other nodes have. -/
def Web.runBlock (N : Web) (lo count : Nat) : Array Nat × Array Nat × Nat :=
  let n := N.C.F.shape.n
  let k := N.C.S.kr
  let t := N.C.F.shape.t
  let ones := repeated k 1 count
  let mask := repeated k (2 ^ (k - t) - 1) count
  let init := (Array.replicate (n + 1) ones).push (inLane k lo count (n + 1) (2 ^ t))
  let start : Array Nat := Id.run do
    unless N.quiet do return Array.range (n + 1)
    let mut s := #[]
    for b in [lo:lo + count] do
      if b ≤ n then s := s.push b else
        for (a, _) in N.adj[b]! do
          if a ≤ n then s := s.push a
    return s
  let (out, list) := spread (N.to[·]!) init start fun out b =>
    ((N.adj[b]!.foldl (init := inLane k lo count b (2 ^ (2 * t))) fun s (a, l) => if a = n then s else s + l.q * out[a]!) >>> t
      &&& mask) + ones
  (out, list, ones)

/-- For each node that reaches one of the nodes `lo … lo + count - 1` with fewer than `t` faults, a lane for each of them
with `t` minus the least number of faults, or with the number of rounds in which it is reached. -/
def Web.hopBlock (N : Web) (t lo count : Nat) : Array (Nat × Nat) := Id.run do
  let n := N.C.F.shape.n
  let k := N.C.S.kd
  -- a one in the lane of each node that can be reached so far, their sum over the rounds up to `last`, and the last change
  let mut there := Array.replicate (n + 2) 0
  let mut sum := Array.replicate (n + 2) 0
  let mut last := Array.replicate (n + 2) 0
  let mut stamp := Array.replicate (n + 2) 0
  let mut reached := #[]
  let mut front := #[]
  for a in [lo:lo + count] do
    let v := 1 <<< (k * (a - lo))
    there := there.set! a v
    sum := sum.set! a v
    reached := reached.push a
    front := front.push a
  for r in [1:t] do
    let mut next := #[]
    for c in front do
      if c ≠ n + 1 then
        for (a, _) in N.adj[c]! do
          if a ≠ n && stamp[a]! ≠ r then
            stamp := stamp.set! a r
            next := next.push a
    let now := there
    front := #[]
    for a in next do
      let v := N.adj[a]!.foldl (fun v (b, _) => if b = n + 1 then v else v ||| now[b]!) now[a]!
      if v ≠ now[a]! then
        if now[a]! = 0 then reached := reached.push a
        sum := sum.set! a (sum[a]! + now[a]! * (r - 1 - last[a]!) + v)
        last := last.set! a r
        there := there.set! a v
        front := front.push a
  return reached.map fun a => (a, sum[a]! + there[a]! * (t - 1 - last[a]!))

/-- A number from the lanes of some blocks: each piece is the first lane of a block with the lanes of this block.  The pieces
are in ascending order. -/
def joinPieces (k : Nat) (p : Array (Nat × Nat)) : Nat :=
  if p.isEmpty then 0 else
    let (acc, lo) := p.foldr (fun (lo, v) (acc, hi) => (acc <<< (k * (hi - lo)) + v, lo)) (0, p.back!.1)
    acc <<< (k * lo)

/-- The size of a number in bytes. -/
def bytesOf (v : Nat) : Nat := if v = 0 then 8 else v.log2 / 8 + 9

/-- What the links say in the lanes of one block, which begins at `first`.  For each node with an entry in one of these lanes:
its number, its distances, the prices of the runs to it without the one that every lane has, and the numbers of rounds in which
the ways from it reach the nodes of the block.  The nodes are in ascending order.  `far` has the distances to the far side. -/
structure Flood where
  first : Nat
  entries : Array (Nat × Nat × Nat × Nat)
  far : Nat

def Web.flood (N : Web) (j : Nat) : Flood := Id.run do
  let C := N.C
  let n := C.F.shape.n
  let first := j * blockSize
  let count := min blockSize (n + 2 - first)
  let mut col := Array.replicate (n + 2) 0
  let mut run := Array.replicate (n + 2) 0
  let mut hop := Array.replicate (n + 2) 0
  let (out, list) := N.colBlock first count
  for b in list do col := col.set! b out[b]!
  for b in [first:first + count] do col := col.set! b out[b]!
  let far := out[n]!
  let (out, list, one) := N.runBlock first count
  for b in list do run := run.set! b (out[b]! - one)
  if let some O := C.count then
    for (a, v) in N.hopBlock O.t first count do hop := hop.set! a v
  let mut entries := #[]
  for b in [0:n + 2] do
    if col[b]! ≠ 0 || run[b]! ≠ 0 || hop[b]! ≠ 0 then entries := entries.push (b, col[b]!, run[b]!, hop[b]!)
  return { first, entries, far }

/-- The lanes of the blocks `j … j + count - 1`, each on a thread of its own. -/
def Web.floods (N : Web) (j count : Nat) : Array Flood :=
  ((Array.range count).map fun i => Task.spawn fun _ => N.flood (j + i)).map Task.get

/-- Number of blocks whose lanes are computed at the same time. -/
def floodsAtOnce : Nat := 4

def Flood.bytes (F : Flood) : Nat :=
  F.entries.foldl (fun t (_, c, r, h) => t + bytesOf c + bytesOf r + bytesOf h + 150) 100

/-- What the links say about the nodes `lo … hi - 1`, as lanes of blocks: the distances to each node, the prices of the runs to
it without the one that every lane has, and the numbers of rounds in which the ways from it reach other nodes.  `far` has the
distances to the far side for every block, and `fromNear` those from the near side to each node. -/
structure Pieces where
  lo : Nat
  hi : Nat
  col : Array (Array (Nat × Nat))
  run : Array (Array (Nat × Nat))
  hop : Array (Array (Nat × Nat))
  far : Array (Nat × Nat)
  fromNear : Array Nat

def Pieces.empty (lo hi : Nat) : Pieces :=
  { lo, hi, col := Array.replicate (hi - lo) #[], run := Array.replicate (hi - lo) #[], hop := Array.replicate (hi - lo) #[],
    far := #[], fromNear := #[] }

/-- Add the entries of the next block, of which only those of the nodes `lo … hi - 1` are kept.  `all` says that no entry of
the block has been left out, which matters for the block with the near side. -/
def Pieces.add (P : Pieces) (C : LocalFile) (first : Nat) (entries : Array (Nat × Nat × Nat × Nat)) (far : Nat) (all : Bool) :
    Pieces := Id.run do
  let n := C.F.shape.n
  let kd := C.S.kd
  let mut col := P.col
  let mut run := P.run
  let mut hop := P.hop
  for (b, c, r, h) in entries do
    if P.lo ≤ b && b < P.hi then
      let i := b - P.lo
      if c ≠ 0 then col := col.modify i (·.push (first, c))
      if r ≠ 0 then run := run.modify i (·.push (first, r))
      if h ≠ 0 then hop := hop.modify i (·.push (first, h))
  let mut fromNear := P.fromNear
  if all && first ≤ n + 1 && n + 1 < first + blockSize && P.lo ≤ n + 1 && n + 1 < P.hi then
    fromNear := Array.replicate (n + 1) 0
    for (b, c, _, _) in entries do
      if b ≤ n then fromNear := fromNear.set! b (c >>> (kd * (n + 1 - first)) % 2 ^ kd)
  return { P with col, run, hop, far := P.far.push (first, far), fromNear }

/-- All blocks of lanes are computed, and only the entries of the nodes `lo … hi - 1` are kept. -/
def Web.pieces (N : Web) (lo hi : Nat) : Pieces := Id.run do
  let mut P := Pieces.empty lo hi
  let blocks := (N.C.F.shape.n + 2 + blockSize - 1) / blockSize
  for i in [0:(blocks + floodsAtOnce - 1) / floodsAtOnce] do
    for F in N.floods (i * floodsAtOnce) (min floodsAtOnce (blocks - i * floodsAtOnce)) do
      P := P.add N.C F.first F.entries F.far true
  return P

/-- The tables of node `b` that follow from the links, with all their lanes: distances, prices of runs, numbers of faults. -/
def Pieces.at (P : Pieces) (C : LocalFile) (b : Nat) : Nat × Nat × Nat :=
  let n := C.F.shape.n
  let kd := C.S.kd
  let kr := C.S.kr
  let i := b - P.lo
  let farAt (b : Nat) : Nat := P.far[b / blockSize]!.2 >>> (kd * (b % blockSize)) % 2 ^ kd
  let col :=
    if b = n then joinPieces kd (P.far.filter (·.2 ≠ 0))
    else if b = n + 1 then lanesOf kd (P.fromNear.push C.S.ρ)
    else joinPieces kd P.col[i]! + farAt b <<< (kd * n)
  let run := if b = n + 1 then 2 ^ C.F.shape.t <<< (kr * (n + 1)) else repeated kr 1 (n + 2) + joinPieces kr P.run[i]!
  let hop := match C.count with
    | some O => O.t * repeated kd 1 (n + 2) - joinPieces kd P.hop[i]!
    | none => 0
  (col, run, hop)

/-- The lanes that are not zero among the `n` lowest ones, from the highest to the lowest. -/
partial def entries (k n x : Nat) (from' : Nat := 0) (out : Array (Nat × Nat) := #[]) : Array (Nat × Nat) :=
  if x = 0 then out else if n ≤ 1 then out.push (from', x) else
    let half := n / 2
    let high := x >>> (k * half)
    entries k half (x ^^^ high <<< (k * half)) from' (entries k (n - half) high (from' + half) out)

/-- A number from some of its lanes, given from the highest to the lowest. -/
partial def sparse (k : Nat) (l : Array (Nat × Nat)) : Nat :=
  if l.isEmpty then 0 else go 0 l.size <<< (k * l.back!.1)
where
  go (lo hi : Nat) : Nat :=
    if hi = lo + 1 then l[lo]!.2 else
      let mid := (lo + hi) / 2
      go lo mid <<< (k * (l[mid - 1]!.1 - l[hi - 1]!.1)) + go mid hi

/-- The nodes around `b`, by its distances `col`: those where no way can leave the neighbourhood, and the others. -/
def aroundBy (C : LocalFile) (b col : Nat) : Array Nat × Array Nat :=
  let n := C.F.shape.n
  let others := ((entries C.S.kd (n + 2) col).filter fun (a, _) => a < n && a ≠ b).reverse
  ((others.filter fun (_, v) => v > C.S.W).map (·.1), (others.filter fun (_, v) => v ≤ C.S.W).map (·.1))

/-- The tables of node `b`, from its distances, the prices of its runs, the numbers of faults, and its potentials. -/
def siteOf (C : LocalFile) (b col run hop x y : Nat) : Site :=
  let n := C.F.shape.n
  let δ := C.F.shape.δ
  let k := C.S.kd
  let ρ := C.S.ρ
  let near := entries k (n + 2) col
  let up (v : Nat) : Nat := (v + (δ - 1)) / δ
  { e := C.e[b]!, f := C.f[b]!, stop := C.stop[b]!, col, run,
    gap := sparse k (near.map fun (a, v) => (a, (ρ - v) / δ)),
    gain := sparse k (near.map fun (a, v) => (a, up (min (ρ - v) (C.e[a]! + C.e[b]!)))),
    x, y, both := x + y, hop }

/-- The tables of the nodes `lo … hi - 1`, which are among those of `P`. -/
def sitesOf (C : LocalFile) (P : Pieces) (lo hi : Nat) : Except String (Array Site) := do
  let sites := mapAll (fun _ b => (C.potentials b).map fun (x, y) =>
    let (col, run, hop) := P.at C b
    siteOf C b col run hop x y) ((Array.range (hi - lo)).map (· + lo))
  let some sites := sites.mapM id | throw "bad potential"
  return sites

/-! ## Terms -/

def siteExpr (s : Site) : Expr :=
  mkAppN (mkConst ``Site.mk) (#[s.e, s.f, s.stop, s.col, s.run, s.gap, s.gain, s.x, s.y, s.both, s.hop].map lit)

def sizeOfSite (s : Site) : Nat :=
  [s.col, s.run, s.gap, s.gain, s.x, s.y, s.both, s.hop].foldl (fun t v => t + bytesOf v) 200

/-- Define the tables of the nodes `lo … lo + sites.size - 1`. -/
def defineSites (base : Name) (lo : Nat) (sites : Array Site) : CommandElabM Unit := do
  for h : i in [0:sites.size] do define (item base "site" (lo + i)) (mkConst ``Site) (siteExpr sites[i])

/-! The lanes of all blocks are needed for the tables of every node, and to find them takes long.  When a certificate is
checked in parts, they are therefore kept as definitions, which the later parts read.  No theorem refers to them.  The entries
of block `j` for the nodes of chunk `c` are the list `flood{j}_{c}` with four numbers for each node, as in `Flood.entries`; a
chunk without entries has no definition.  `flood{j}` has the distances to the far side, and it is defined last. -/

/-- Number of nodes whose entries from one block of lanes are kept together. -/
def chunkSize : Nat := 256

def floodName (base : Name) (j c : Nat) : Name := base ++ Name.mkSimple s!"flood{j}_{c}"

def defineFlood (base : Name) (n j : Nat) (F : Flood) : CommandElabM Unit := do
  for c in [0:(n + 2 + chunkSize - 1) / chunkSize] do
    let here := F.entries.filter fun (b, _) => b / chunkSize = c
    unless here.isEmpty do
      define (floodName base j c) (mkApp (mkConst ``List [0]) nat)
        (natList (here.foldr (fun (b, x, r, h) l => b :: x :: r :: h :: l) []))
  define (item base "flood" j) nat (lit F.far)

/-- The numbers of a list as `natList` makes it. -/
partial def natsOf (e : Expr) (out : Array Nat := #[]) : Array Nat :=
  if e.isAppOfArity ``List.cons 3 then
    match e.appFn!.appArg!.rawNatLit? with
    | some v => natsOf e.appArg! (out.push v)
    | none => out
  else out

/-- The pieces for the nodes `lo … hi - 1` from the definitions of an earlier step, and the bytes that were read for them. -/
def readPieces (base : Name) (C : LocalFile) (lo hi : Nat) : CommandElabM (Pieces × Nat) := do
  let n := C.F.shape.n
  let env ← getEnv
  let near := lo ≤ n + 1 && n + 1 < hi
  let mut P := Pieces.empty lo hi
  let mut bytes := 0
  for j in [0:(n + 2 + blockSize - 1) / blockSize] do
    let first := j * blockSize
    let all := near && first ≤ n + 1 && n + 1 < first + blockSize
    let mut entries := #[]
    for c in [0:(n + 2 + chunkSize - 1) / chunkSize] do
      if all || (c * chunkSize < hi && lo < (c + 1) * chunkSize) then
        if let some info := env.find? (floodName base j c) then
          let l := natsOf (info.value?.getD (lit 0))
          entries := entries ++ (Array.range (l.size / 4)).map fun i => (l[4 * i]!, l[4 * i + 1]!, l[4 * i + 2]!, l[4 * i + 3]!)
    bytes := entries.foldl (fun t (_, c, r, h) => t + bytesOf c + bytesOf r + bytesOf h + 150) bytes
    let some far := ((env.find? (item base "flood" j)).bind (·.value?)).bind (·.rawNatLit?)
      | throwError "the lanes of block {j} are missing"
    P := P.add C first entries far all
  return (P, bytes)

/-- The distances to node `b`, as an earlier step has defined them. -/
def colOf (base : Name) (b : Nat) : CommandElabM Nat := do
  let some info := (← getEnv).find? (item base "site" b) | throwError "the tables of node {b} are missing"
  let some col := (info.value?.map (·.getAppArgs)).bind fun a => a[3]?.bind (·.rawNatLit?)
    | throwError "the tables of node {b} are not as this command defines them"
  return col

/-- The tree of all sites, as a term. -/
def siteTree (base : Name) (n : Nat) : Expr :=
  treeOf (mkConst ``Site) ((Array.range (n + 2)).map fun a => mkConst (item base "site" a)) 0 (n + 2)

/-- For each node, a proof that its site is the entry of the tables.  The theorems that this needs are added if `add` is
set. -/
def siteProofs (base : Name) (n : Nat) (add : Bool) : CommandElabM (Array Expr) :=
  allEntries (base ++ `siteAt) (mkConst ``Site) (mkConst ``instInhabitedSite) (mkConst (base ++ `sites)) (siteTree base n) (n + 2) add

/-- Define the tables of the search, once all sites are defined, and check their sizes. -/
def loadSearch (base : Name) (C : LocalFile) : CommandElabM Unit := do
  let n := C.F.shape.n
  let S := C.S
  let site := mkConst ``Site
  define (base ++ `sites) (mkApp (mkConst ``Tree) site) (siteTree base n)
  define (base ++ `guard₁) nat (lit (repeated S.kd (2 ^ (S.kd - 1)) (n + 2)))
  define (base ++ `guard₂) nat (lit (repeated S.kr (2 ^ (S.kr - 1)) (n + 2)))
  define (base ++ `guard₃) nat (lit (repeated S.k (2 ^ (S.k - 1)) (S.B + S.G)))
  define (base ++ `ones₁) nat (lit (repeated S.kd 1 (n + 2)))
  define (base ++ `ones₃) nat (lit (repeated S.k 1 (S.B + S.G)))
  define (base ++ `search) (mkConst ``LocalTables) (mkAppN (mkConst ``LocalTables.mk)
    (#[mkConst (base ++ `tables), mkConst (base ++ `sites), lit (lanesOf S.kd C.e), lit S.W, lit S.ρ, lit S.kd, lit S.kr,
      lit S.k, lit S.s, lit S.z, lit S.B, lit S.G] ++
      #[`guard₁, `guard₂, `guard₃, `ones₁, `ones₃].map fun a => mkConst (base ++ a)))
  discard <| siteProofs base n true
  evaluate (base ++ `room) (mkApp (mkConst ``LocalTables.sizesOk) (mkConst (base ++ `search)))

/-- Define a reference to each of the nodes `lo … hi - 1`.  `there` comes from `siteProofs`. -/
def loadRefs (base : Name) (C : LocalFile) (there : Array Expr) (lo hi : Nat) : CommandElabM Unit := do
  let n := C.F.shape.n
  let S := C.S
  let T := mkConst (base ++ `search)
  for a in [lo:hi] do
    let bit := lit (S.kd * a)
    let mark := lit (1 <<< (S.kd * a) + 1 <<< (S.kd * (n + 2)))
    let s := mkConst (item base "site" a)
    let same (e : Expr) := mkApp2 (mkConst ``Eq.refl [1]) nat e
    define (item base "ref" a) (mkApp (mkConst ``LocalTables.Ref) T) (mkAppN (mkConst ``LocalTables.Ref.mk)
      #[T, lit a, bit, mark, s, same bit, same mark, there[a]!])

/-- Define the tables that describe the links, and the frame of the statement. -/
def loadLinks (base : Name) (F : File) : CommandElabM Unit := do
  let S := F.shape
  let link := mkConst ``Link
  let row := mkConst ``Row
  for h : i in [0:F.links.size] do define (item base "link" i) link (linkExpr F.links[i])
  for h : a in [0:F.rows.size] do define (item base "row" a) row (rowExpr F.rows[a])
  define (base ++ `shape) (mkConst ``Shape) (shapeExpr S)
  define (base ++ `links) (mkApp (mkConst ``Tree) link) (treeOf link (F.links.mapIdx fun i _ => mkConst (item base "link" i)) 0 S.m)
  define (base ++ `rows) (mkApp (mkConst ``Tree) row) (treeOf row (F.rows.mapIdx fun a _ => mkConst (item base "row" a)) 0 (S.n + 2))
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

/-- For each node its row, and for each link its value, with proofs that they are the entries of the tables.  The theorems
about the rows are added if `rows` is set, and those about the links if `links` is set; otherwise they are in the environment. -/
def loadEntries (base : Name) (F : File) (rows links : Bool) : CommandElabM (Array Expr × Array Expr) := do
  let S := F.shape
  let row := mkConst ``Row
  let link := mkConst ``Link
  let rows ← allEntries (base ++ `rowAt) row (mkConst ``instInhabitedRow) (mkConst (base ++ `rows))
    (treeOf row (F.rows.mapIdx fun a _ => mkConst (item base "row" a)) 0 (S.n + 2)) (S.n + 2) rows
  let mut named := #[]
  if links then
    let links ← allEntries (base ++ `linkAt) link (mkConst ``instInhabitedLink) (mkConst (base ++ `links))
      (treeOf link (F.links.mapIdx fun i _ => mkConst (item base "link" i)) 0 S.m) S.m
    for i in [0:F.links.size] do
      prove (item base "link_eq" i) (mkApp3 (mkConst ``Eq [1]) link (mkApp2 (mkConst ``Tables.link) (mkConst (base ++ `tables)) (lit i))
        (mkConst (item base "link" i))) links[i]!
  for i in [0:F.links.size] do named := named.push (mkConst (item base "link_eq" i))
  return (rows, named)

/-- Check the tables of the search at node `b`, whose neighbourhood is `inner` and `rim`. -/
def loadNode (base : Name) (C : LocalFile) (b : Nat) (inner rim : Array Nat) : CommandElabM Unit := do
  let n := C.F.shape.n
  let T := mkConst (base ++ `search)
  let ref := mkApp (mkConst ``LocalTables.Ref) T
  let arm := mkApp (mkConst ``LocalTables.Arm) T
  let refAt (a : Nat) : Expr := mkConst (item base "ref" a)
  let arms := (C.F.rows[b]!.adj.map fun i => mkAppN (mkConst ``LocalTables.Arm.mk)
    #[T, lit i, mkConst (item base "link" i), refAt (Tables.other C.F.links[i]! b), mkConst (item base "link_eq" i)])
  define (item base "arms" b) (mkApp (mkConst ``List [0]) arm) (listOf arm arms)
  define (item base "inner" b) (mkApp (mkConst ``List [0]) ref) (listOf ref (inner.map refAt).toList)
  define (item base "rim" b) (mkApp (mkConst ``List [0]) ref) (listOf ref (rim.map refAt).toList)
  evaluate (item base "node" b) (mkAppN (mkConst ``LocalTables.siteOk) #[T, refAt (n + 1), refAt n, refAt b,
    mkConst (item base "arms" b), mkConst (item base "inner" b), mkConst (item base "rim" b)])

/-- All nodes have passed the checks. -/
def loadAllSites (base : Name) (C : LocalFile) : CommandElabM Unit := do
  let n := C.F.shape.n
  let T := mkConst (base ++ `search)
  let refAt (a : Nat) : Expr := mkConst (item base "ref" a)
  let near := refAt (n + 1)
  let far := refAt n
  let checked (b : Nat) : Expr := mkAppN (mkConst ``LocalTables.Checked.mk) #[T, near, far, refAt b,
    mkConst (item base "arms" b), mkConst (item base "inner" b), mkConst (item base "rim" b), mkConst (item base "node" b)]
  let eq (a : Nat) := mkApp2 (mkConst ``Eq.refl [1]) nat (lit a)
  prove (base ++ `nodes) (mkApp3 (mkConst ``LocalTables.Sites) T near far) (mkAppN (mkConst ``LocalTables.sites_of)
    #[T, near, far, lit (n + 2), eq (n + 2), mkConst (base ++ `sizes), mkConst (base ++ `joined), mkConst (base ++ `room),
      eq (n + 1), eq n, allOf (mkApp3 (mkConst ``LocalTables.Checked) T near far) checked 0 (n + 2)])

/-- The terms that the checks of the thresholds share. -/
structure Counts where
  T : Expr
  near : Expr
  far : Expr
  caps : Expr
  levels : Expr

def Counts.of (base : Name) (n : Nat) : Counts :=
  { T := mkConst (base ++ `search), near := mkConst (item base "ref" (n + 1)), far := mkConst (item base "ref" n),
    caps := mkConst (base ++ `caps), levels := mkConst (base ++ `levels) }

/-- Define the thresholds for the number of faults, and check their sizes. -/
def loadLevels (base : Name) (C : LocalFile) (O : Counting) : CommandElabM Unit := do
  let n := C.F.shape.n
  let S := C.S
  let level := mkConst ``Level
  let K := Counts.of base n
  let cap (a : Nat) : Nat := S.z + (C.e[a]! + (C.F.shape.δ - 1)) / C.F.shape.δ
  define (base ++ `caps) nat (lit (lanesOf S.kd ((Array.range (n + 2)).map (cap · + S.G + 1))))
  let high (a v : Nat) : Nat := if v > cap a + S.G then S.B + 2 * S.G else v
  for k in [0:O.t] do
    let after := O.after[k]!
    let before := O.before[k]!
    let least := (Array.range (n + 2)).map fun a =>
      if a = n then high a after[a]! else min (high a after[a]!) (high a before[a]!)
    define (item base "level" k) level (mkAppN (mkConst ``Level.mk) (#[after, before, least].map (lit <| lanesOf S.kd ·)))
  define (base ++ `levels) (mkApp (mkConst ``List [0]) level)
    (listOf level ((List.range O.t).reverse.map fun k => mkConst (item base "level" k)))
  evaluate (base ++ `leveled) (mkAppN (mkConst ``LocalTables.levelsOk) #[K.T, K.near, K.far, K.caps, K.levels])

/-- Check the thresholds at node `b`. -/
def loadCount (base : Name) (n b : Nat) : CommandElabM Unit :=
  let K := Counts.of base n
  evaluate (item base "count" b) (mkAppN (mkConst ``LocalTables.countOk)
    #[K.T, K.near, K.far, mkConst (item base "ref" b), mkConst (item base "arms" b), K.caps, K.levels])

/-- The thresholds have passed the checks at all nodes. -/
def loadCounted (base : Name) (n : Nat) : CommandElabM Unit := do
  let K := Counts.of base n
  let numbered (b : Nat) : Expr := mkAppN (mkConst ``LocalTables.Numbered.mk) #[K.T, K.near, K.far, K.caps, K.levels,
    mkConst (item base "ref" b), mkConst (item base "arms" b), mkConst (item base "inner" b), mkConst (item base "rim" b),
    mkConst (item base "node" b), mkConst (item base "count" b)]
  prove (base ++ `counted) (mkAppN (mkConst ``LocalTables.Counted) #[K.T, K.near, K.far, K.caps, K.levels])
    (mkAppN (mkConst ``LocalTables.counted_of) #[K.T, K.near, K.far, K.caps, K.levels, lit (n + 2),
      mkApp2 (mkConst ``Eq.refl [1]) nat (lit (n + 2)), mkConst (base ++ `nodes), mkConst (base ++ `leveled),
      allOf (mkAppN (mkConst ``LocalTables.Numbered) #[K.T, K.near, K.far, K.caps, K.levels]) numbered 0 (n + 2)])

/-- The bound, rounded up, and the contract, as terms.  The bound is `value / 2 ^ s`, and `κ` is the tolerance. -/
def claimTerms (base : Name) (value s κ : Nat) : CommandElabM ((Nat × Nat) × TSyntax `term × TSyntax `ident × TSyntax `term) := do
  let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
  let (top, ten) := roundUp value (2 ^ s)
  let hi ← `(($(Syntax.mkNatLit top) : Rat) / $(Syntax.mkNatLit ten))
  let D := mkIdent `D
  let spec ← if κ = 0 then `(MinWeight $(id `graph) $D) else `(MinWeight $(id `graph) $D $(Syntax.mkNatLit κ))
  return ((top, ten), hi, D, spec)

/-- The bound of the certificate, scaled by `2 ^ s`. -/
def LocalFile.value (C : LocalFile) : CommandElabM Nat := do
  let some (x, _) := C.potentials (C.F.shape.n + 1) | throwError "bad potential"
  return x >>> (C.S.k * C.S.z) % 2 ^ C.S.k

/-- State the claim about the circuit.  `bound` is the theorem that gives the obligations. -/
def circuitClaim (base bound : Name) (value s κ : Nat) : CommandElabM (Nat × Nat) := do
  let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
  let (value, hi, D, spec) ← claimTerms base value s κ
  elabCommand <| ← `(/-- The proof obligations for the circuit, filled by the certificate. -/
    noncomputable def $(id `obligations) : Circuit.Obligations $(id `circuit) (fun $D => $spec) 0 $hi :=
      $(mkCIdent bound) $(id `nodes) $(id `checked) (by decide) (by decide) (Circuit.below_self (by decide +kernel))
        (by decide +kernel))
  elabCommand <| ← `(/-- Upper bound for the circuit. -/
    theorem $(id `bound) {$D : Nat → Nat} (h : $spec) : Circuit.ler $(id `circuit) $D ≤ $hi :=
      ($(id `obligations)).sound h |>.2)
  return value

/-- State how the bound scales with the noise, by the theorem `power`. -/
def scaledClaim (base power : Name) (value s κ t : Nat) : CommandElabM Unit := do
  let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
  let (_, hi, D, spec) ← claimTerms base value s κ
  elabCommand <| ← `(/-- The proof obligations for a circuit with weaker noise: no fault is more than `r` times as likely.  The decoder
    keeps the weights for the circuit of the certificate, and the bound falls by a power of `r`. -/
    noncomputable def $(id `scaled) {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {C : Circuit}
        (weak : Circuit.Below C r $(id `circuit)) :
        Circuit.Obligations C (fun $D => $spec) 0 (r ^ $(Syntax.mkNatLit t) * $hi) :=
      $(mkCIdent power) $(id `counted) rfl $(id `checked) h₀ h₁ weak (by decide +kernel))
  elabCommand <| ← `(/-- Upper bound for all circuits with weaker noise. -/
    theorem $(id `weaker) {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {C : Circuit} (weak : Circuit.Below C r $(id `circuit))
        {$D : Nat → Nat} (h : $spec) : Circuit.ler C $D ≤ r ^ $(Syntax.mkNatLit t) * $hi :=
      ($(id `scaled) h₀ h₁ weak).sound h |>.2)
  elabCommand <| ← `(/-- No combination of so few faults causes a failure. -/
    theorem $(id `corrects) {$D : Nat → Nat} (h : $spec) :
        Circuit.Corrects $(id `circuit) $D $(Syntax.mkNatLit (t - 1)) :=
      Circuit.corrects_of_weaker (hi := $hi) (by decide +kernel) (by decide +kernel)
        (fun h₀ h₁ _ weak => $(id `weaker) h₀ h₁ weak h) (by decide))

/-- State the claim about the error model, by the theorem `bound`. -/
def modelClaim (base bound : Name) (value s κ : Nat) : CommandElabM (Nat × Nat) := do
  let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
  let (value, hi, D, spec) ← claimTerms base value s κ
  elabCommand <| ← `(/-- Upper bound for the model and for all weaker noise. -/
    theorem $(id `below) {M : Dem} (weak : M.Below $(id `dem)) {$D : Nat → Nat} (h : $spec) : ler M $D ≤ $hi :=
      $(mkCIdent bound) $(id `nodes) $(id `framed) $(id `pieces) (by decide +kernel) weak h)
  elabCommand <| ← `(/-- Upper bound for the model. -/
    theorem $(id `bound) {$D : Nat → Nat} (h : $spec) : ler $(id `dem) $D ≤ $hi :=
      $(id `below) (Tables.frame_self $(id `framed)) h)
  return value

def readLocal (path : String) (edges : Bool := true) (first : Nat → Nat := fun _ => 0) : IO LocalFile := do
  (localFile edges first).run (← Lines.of path)

/-- Milliseconds since the last call. -/
def lap (clock : IO.Ref Nat) : CommandElabM Nat := do
  let now ← IO.monoMsNow
  let before ← clock.get
  clock.set now
  return now - before

/-- Have each theorem checked before the next one is made.  Otherwise the terms of all theorems that wait for the kernel are in
memory at the same time. -/
def inTurn (act : CommandElabM Unit) : CommandElabM Unit :=
  withScope (fun s => { s with opts := Elab.async.set s.opts false }) act

/-! ## Steps

A step defines a few constants.  Its last one tells whether the step has been done, by this command or in an imported file. -/

/-- How much one part may do: an estimate of the memory in bytes, and the time in milliseconds. -/
structure Limit where
  bytes : Nat
  ms : Nat

/-- What a part has used so far: the size of what it has defined, and of what the kernel has read from imported files. -/
structure Meter where
  limit : Option Limit
  start : Nat
  own : IO.Ref Nat
  read : IO.Ref Nat
  steps : IO.Ref Nat
  /-- Milliseconds for each kind of step. -/
  times : IO.Ref (Array (String × Nat))
  /-- When the steps began, in milliseconds after the start. -/
  marks : IO.Ref (Array (String × Nat))

def Meter.new (limit : Option Limit) : IO Meter :=
  return { limit, start := ← IO.monoMsNow, own := ← IO.mkRef 0, read := ← IO.mkRef 0, steps := ← IO.mkRef 0,
           times := ← IO.mkRef #[], marks := ← IO.mkRef #[] }

def Meter.mark (m : Meter) (step : String) : IO Unit := do
  let now := (← IO.monoMsNow) - m.start
  m.marks.modify (·.push (step, now))

/-- The memory in bytes for new definitions of the size `own`, and for `read` bytes of imported definitions that the kernel
reads.  New definitions are in the environment, with what their numbers need beyond their digits and with what was needed to
make them: about one and a half times their size, by measurement.  When the compiled file is written, they are once more in a
buffer, which is doubled when it is full, and the smaller buffers before it have been in memory too: between two and three times
their size.  Many small definitions need about twice as much as that, in the environment and when the file is written, so
the steps count them as twice as large as they are. -/
def needs (own read : Nat) : Nat := 4 * own + read

/-- May a step be done that defines `own` bytes, has the kernel read `read` bytes for the first time, and needs `more` bytes
while the kernel checks it?  If so, it is counted.  The first step is always done. -/
def Meter.take (m : Meter) (own : Nat) (read : Nat := 0) (more : Nat := 0) : IO Bool := do
  let first := (← m.steps.get) = 0
  if let some l := m.limit then
    unless first do
      if (← IO.monoMsNow) - m.start > l.ms then return false
      if needs ((← m.own.get) + own) ((← m.read.get) + read) + more > l.bytes then return false
  m.own.modify (· + own)
  m.read.modify (· + read)
  m.steps.modify (· + 1)
  return true

/-- How many definitions of `each` bytes are within the limit, if there is one. -/
def Meter.fit (m : Meter) (each : Nat) : IO (Option Nat) := do
  let some l := m.limit | return none
  let own ← m.own.get
  let read ← m.read.get
  let mut c := 0
  for i in [0:24] do
    let more := 2 ^ (23 - i)
    if needs (own + (c + more) * each) read ≤ l.bytes then c := c + more
  return some c

/-- Find a value and note the time under `kind`. -/
def Meter.find {α : Type} (m : Meter) (kind : String) (f : Unit → α) : CommandElabM α := do
  let t ← IO.monoMsNow
  -- `let a := f ()` would be moved behind the second reading of the clock
  let a ← IO.lazyPure f
  let d := (← IO.monoMsNow) - t
  m.times.modify fun l => match l.findIdx? (·.1 = kind) with
    | some i => l.modify i fun (k, v) => (k, v + d)
    | none => l.push (kind, d)
  return a

/-- Do a step and note the time under `kind`. -/
def Meter.timed {α : Type} (m : Meter) (kind : String) (act : CommandElabM α) : CommandElabM α := do
  let t ← IO.monoMsNow
  let a ← act
  let d := (← IO.monoMsNow) - t
  m.times.modify fun l => match l.findIdx? (·.1 = kind) with
    | some i => l.modify i fun (k, v) => (k, v + d)
    | none => l.push (kind, d)
  return a

/-- The memory for one operation of a circuit that was read, on average. -/
def opBytes : Nat := 600

/-- An upper bound for the size of the tables of one node.  The checks at another node read all of them. -/
def LocalFile.siteBytes (C : LocalFile) : Nat :=
  ((C.F.shape.n + 2) * (4 * C.S.kd + C.S.kr) + 3 * (C.S.B + C.S.G) * C.S.k) / 8 + 400

/-- The first number from `lo` on for which no constant `stem…` exists, or `hi`. -/
def firstMissing (base : Name) (stem : String) (lo hi : Nat) : CommandElabM Nat := do
  let env ← getEnv
  let mut a := lo
  while a < hi && env.contains (item base stem a) do a := a + 1
  return a

/-- The steps that a circuit and a model share.  Each of them returns false if the limit of the part was reached before it was
done. -/
structure Steps where
  base : Name
  meter : Meter
  C : LocalFile

def Steps.has (s : Steps) (a : Name) : CommandElabM Bool := return (← getEnv).contains (s.base ++ a)

/-- The tables of the links, then the theorems about their entries: first for the links, then for the rows. -/
def Steps.links (s : Steps) (F : CommandElabM File) : CommandElabM Bool := do
  if ← s.has `sizes then return true
  let n := s.C.F.shape.n
  let m := s.C.F.shape.m
  unless ← s.has `frame do
    unless ← s.meter.take (1000 * m + 600 * n) do return false
    s.meter.timed "tables" do loadLinks s.base (← F)
  unless m = 0 || (← s.has (item .anonymous "link_eq" (m - 1))) do
    unless ← s.meter.take (2600 * m) do return false
    s.meter.timed "tables" do discard <| loadEntries s.base (← F) false true
  unless ← s.meter.take (2600 * n) do return false
  s.meter.timed "tables" do
    discard <| loadEntries s.base (← F) true false
    evaluate (s.base ++ `sizes) (mkApp (mkConst ``Tables.sizesOk) (mkConst (s.base ++ `tables)))
  return true

/-- The lanes of all blocks, as definitions for the later parts.  This step is for a certificate that is checked in parts. -/
def Steps.flood (s : Steps) : CommandElabM Bool := do
  let C := s.C
  let n := C.F.shape.n
  if (← firstMissing s.base "site" 0 (n + 2)) = n + 2 then return true
  let blocks := (n + 2 + blockSize - 1) / blockSize
  let mut j ← firstMissing s.base "flood" 0 blocks
  if j = blocks then return true
  let N := Web.of C
  while j < blocks do
    unless ← s.meter.take 0 do return false
    let from' := j
    for F in ← s.meter.find "neighbourhoods" fun _ => N.floods from' (min floodsAtOnce (blocks - from')) do
      unless ← s.meter.take F.bytes do return false
      s.meter.timed "tables" (defineFlood s.base n j F)
      j := j + 1
  return true

/-- The tables of the nodes.  They are large, so they are made for a few nodes at a time. -/
def Steps.sites (s : Steps) : CommandElabM Bool := do
  let C := s.C
  let n := C.F.shape.n
  let mut lo ← firstMissing s.base "site" 0 (n + 2)
  if lo = n + 2 then return true
  -- a part that began before the lanes were made has not read the potentials: the next part goes on
  if C.text[lo]!.isEmpty then return false
  -- the lanes of all blocks are definitions if a part before has made them
  let blocks := (n + 2 + blockSize - 1) / blockSize
  let kept := (← firstMissing s.base "flood" 0 blocks) = blocks
  let N := Web.of C
  while lo < n + 2 do
    -- the bound for the size of a site is generous, so look at some more nodes than fit by it
    let count := match ← s.meter.fit C.siteBytes with
      | some c => min (n + 2 - lo) (max 16 (c + c / 2))
      | none => n + 2 - lo
    let P ← if kept then
        let (P, bytes) ← s.meter.timed "neighbourhoods" (readPieces s.base C lo (lo + count))
        s.meter.read.modify (· + bytes)
        pure P
      else s.meter.find "neighbourhoods" fun _ => N.pieces lo (lo + count)
    let mut a := lo
    while a < lo + count do
      let hi := min (lo + count) (a + 32)
      let sites ← match ← s.meter.find "neighbourhoods" fun _ => sitesOf C P a hi with
        | .ok sites => pure sites
        | .error e => throwError e
      unless ← s.meter.take (sites.foldl (fun t x => t + sizeOfSite x) 0) do return false
      s.meter.timed "tables" (defineSites s.base a sites)
      a := hi
    lo := lo + count
  return true

/-- The tables of the search and the references to the nodes. -/
def Steps.search (s : Steps) : CommandElabM Bool := do
  let n := s.C.F.shape.n
  let S := s.C.S
  unless ← s.has `room do
    unless ← s.meter.take (600 * n + (n + 2) * S.kd / 4) do return false
    s.meter.timed "tables" (loadSearch s.base s.C)
  let mut lo ← firstMissing s.base "ref" 0 (n + 2)
  if lo = n + 2 then return true
  let there ← siteProofs s.base n false
  let each := (n + 2) * S.kd / 8 + 600
  while lo < n + 2 do
    let count := match ← s.meter.fit each with
      | some c => min (n + 2 - lo) (max 16 c)
      | none => n + 2 - lo
    unless ← s.meter.take (count * each) do return false
    s.meter.timed "tables" (loadRefs s.base s.C there lo (lo + count))
    lo := lo + count
  return true

/-- The checks at the nodes, and the thresholds for the number of faults.  The tables of a node that an imported file has
defined come into memory when a check reads them for the first time. -/
def Steps.nodes (s : Steps) : CommandElabM Bool := do
  let C := s.C
  let n := C.F.shape.n
  if let some O := C.count then
    unless ← s.has `leveled do
      unless ← s.meter.take (3 * (O.t + 1) * (n + 2) * C.S.kd / 8) do return false
      s.meter.timed "counts" (loadLevels s.base C O)
  let last := if C.count.isSome then "count" else "node"
  let mut b ← firstMissing s.base last 0 (n + 2)
  if b = n + 2 then return true
  -- the sites that this process has defined are in memory already; the others count when they are read
  let env ← getEnv
  let mine (a : Nat) : Bool := (env.getModuleIdxFor? (item s.base "site" a)).isNone
  let mut read : Std.HashSet Nat := {}
  for a in [n, n + 1] do
    unless mine a do
      s.meter.read.modify (· + C.siteBytes)
      read := read.insert a
  while b < n + 2 do
    let (inner, rim) := aroundBy C b (← colOf s.base b)
    let ends := C.F.rows[b]!.adj.map fun i => Tables.other C.F.links[i]! b
    let mut new := #[]
    for a in #[b] ++ inner ++ rim ++ ends.toArray do
      unless mine a || read.contains a || new.contains a do new := new.push a
    unless ← s.meter.take (150 * (inner.size + rim.size + ends.length) + 1500) (new.size * C.siteBytes) (4 * C.siteBytes) do
      return false
    read := read.insertMany new
    unless ← s.has (item .anonymous "node" b) do
      s.meter.timed "nodes" (loadNode s.base C b inner rim)
    if C.count.isSome then s.meter.timed "counts" (loadCount s.base n b)
    b := b + 1
  return true

/-- The times of the steps, for the message at the end. -/
def Meter.report (m : Meter) : IO String := do
  let times := (← m.times.get).map fun (k, v) => s!"{k} {v}"
  let marks := (← m.marks.get).map fun (k, v) => s!"{k} {v}"
  let own ← m.own.get
  let read ← m.read.get
  return s!"{", ".intercalate times.toList}; megabytes: {own / 1000000} defined, {read / 1000000} read, {needs own read / 1000000} needed; {""
    }steps began at {", ".intercalate marks.toList}"

/-- Where the pass through the circuit has paused before stretch `hi - 1`, if an earlier part says so: the state there, and the
width of the sets and the span of the edges of the whole pass. -/
def pauseOf (base : Name) (hi : Nat) : CommandElabM (Option (Array Nat × Nat × Nat)) := do
  let env ← getEnv
  let some state := (env.find? (item base "pause" hi)).bind (·.value?) | return none
  let some pass := (env.find? (base ++ `pass)).bind (·.value?) | return none
  let a := pass.getAppArgs
  match a[1]?.bind (·.rawNatLit?), a[8]?.bind (·.rawNatLit?) with
  | some K, some span => return some (natsOf state, K, span)
  | _, _ => return none

/-- The steps for a circuit that come before the search: the tables of the links, the graph, and the passes through the circuit.
`circuit` keeps the circuit once a step has read it. -/
def Steps.circuit (s : Steps) (stim : StrLit) (circuit : IO.Ref (Option Circuit)) : CommandElabM Bool := do
  let { base, meter, C } := s
  let limit := meter.limit
  let n := C.F.shape.n
  let getCircuit : CommandElabM Circuit := do
    if let some c ← circuit.get then return c
    let text ← IO.FS.readFile stim.getString
    let c ← match ← meter.find "files" fun _ => Stim.readStim text with
      | .ok c => pure c
      | .error e => throwError "{stim}: {e}"
    circuit.set (some c)
    -- the operations stay in memory
    meter.read.modify (· + opBytes * c.ops.length)
    return c
  -- the denominator of the probabilities is in the frame, once that is defined
  let getFile : CommandElabM File := do
    match ((← getEnv).find? (base ++ `frame)).bind (·.value?) |>.bind (·.getAppArgs[0]?) |>.bind (·.rawNatLit?) with
    | some den => return { C.F with den }
    | none => return { C.F with den := (← getCircuit).den }
  let route (to : Nat) (fits : Nat → Nat → Bool) (resume : Option (Array Nat × Nat × Nat)) (force : Bool) :
      CommandElabM Route := do
    let c ← getCircuit
    let F := C.F
    let reach : Nat := F.forest.foldl (fun R f => if f = 0 then R else R ||| 1 <<< (f - 1)) 0
    let all := 2 ^ c.detectors.length - 1
    match ← meter.find "pass" fun _ => findRoute c (F.mask ||| (all ^^^ (all &&& reach))) F.part to fits resume force with
    | .ok R => pure R
    | .error e => throwError "{stim}: {e}"
  meter.mark "links"
  unless ← s.links getFile do return false
  -- the circuit, the graph, and the stretches of the circuit from the last one to the first one
  meter.mark "graph"
  unless ← s.has `checked do
    unless ← s.has `circuit do
      let c ← getCircuit
      unless ← meter.take (opBytes / 4 * c.ops.length) do return false
      meter.timed "circuit" (loadOps base c)
    -- the graph, in four steps.  The first one needs a pass through the whole circuit.  Without a limit the pass keeps all
    -- sets for the stretches; with a limit it keeps none, and a pass for the stretches goes on from its beginning.
    let mut whole : Option Route := none
    unless ← s.has `kept do
      unless ← meter.take (400 * (C.F.part.size + C.F.rest.size)) do return false
      let c ← getCircuit
      let top := (stretchesOf c).size
      let R ← route top (fun _ _ => limit.isNone) none false
      meter.timed "circuit" (loadGraphPass base (← getFile) c R)
      -- for the steps that need no more than these two numbers of the circuit
      define (base ++ `tally) (mkApp (mkConst ``List [0]) nat) (natList [resultCount c, top])
      if limit.isNone then whole := some R
      else unless R.pause.isEmpty do
        define (item base "pause" top) (mkApp (mkConst ``List [0]) nat) (natList R.pause.toList)
    unless ← s.has (item .anonymous "spot" (n + 1)) do
      unless ← meter.take (1000 * n) do return false
      let F ← getFile
      let (rows, _) ← loadEntries base F false false
      meter.timed "circuit" (loadSpots base F rows)
    unless ← s.has `lines do
      let links := (Array.range C.F.shape.m).map fun i => mkConst (item base "link_eq" i)
      unless ← meter.timed "circuit" (loadLines base (← getFile) links fun bytes => meter.take bytes) do return false
    unless ← s.has `others do
      unless ← meter.take (350 * C.F.rest.size) do return false
      meter.timed "circuit" (loadOthers base (← getFile))
    -- the stretches of the circuit, from the last one to the first one
    meter.mark "stretches"
    let env ← getEnv
    let (results, top) ← match ((env.find? (base ++ `tally)).bind (·.value?)).map natsOf with
      | some #[results, top] => pure (results, top)
      | _ => do
        let c ← getCircuit
        pure (resultCount c, (stretchesOf c).size)
    let mut hi := top
    while hi > 0 && env.contains (item base "same" (hi - 1)) do hi := hi - 1
    if hi > 0 then
      let c ← getCircuit
      -- a pass keeps the sets of as many stretches as fit, and a later part goes on where it has paused.
      -- The kernel makes new sets of all qubits for most operations of a stretch.
      let own ← meter.own.get
      let read ← meter.read.get
      let fits (cost most : Nat) : Bool := limit.all fun l => needs (own + cost) read + most * stretchSize * 8 / 5 ≤ l.bytes
      let R ← match whole with
        | some R => pure R
        | none => route hi fits (← pauseOf base hi) ((← meter.steps.get) = 0)
      for j in (List.range (hi - R.from')).reverse.map (· + R.from') do
        discard <| meter.take (R.sizes[j]! + codeBytes * R.legs[j]!.codes.size)
        meter.timed "circuit" (loadStretch base base c R j)
      if R.from' > 0 then
        unless R.pause.isEmpty || (← getEnv).contains (item base "pause" R.from') do
          define (item base "pause" R.from') (mkApp (mkConst ``List [0]) nat) (natList R.pause.toList)
        return false
    -- the kernel goes through all stretches at once: by measurement it needs this much for each of them, and for the
    -- accounts it keeps a number with a lane for every edge of the part for each of them
    unless ← meter.take 0 (150000 * top + 6 * top * C.F.part.size) do return false
    meter.timed "circuit" (loadChecked base (← getFile) results top)
  unless ← s.has `joined do
    let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
    elabCommand <| ← `(theorem $(id `joined) : Tables.linksOk $(id `tables) = true :=
      Backward.Checked.links (Tables.sizes_sound $(id `sizes)) $(id `checked))
  return true

/-- The message at the end of a part. -/
def Meter.stop (m : Meter) (done : Bool) : CommandElabM Unit := do
  logInfo m!"certificate part: {if done then "complete" else "continue"}; milliseconds: {← m.report}"

/-- Load a certificate for a circuit, or as much of it as the limit allows. -/
def loadLocalCircuit (name : Ident) (stim path : StrLit) (limit : Option Limit) : CommandElabM Unit := inTurn do
  let base := (← getCurrNamespace) ++ name.getId
  let meter ← Meter.new limit
  let env ← getEnv
  -- the potentials are needed where sites are missing, and at the near side for the claim.  A part defines sites only
  -- if the parts before it have made all lanes.
  let first (n : Nat) : Nat :=
    let blocks := (n + 2 + blockSize - 1) / blockSize
    if limit.isSome && !env.contains (item base "flood" (blocks - 1)) then n + 2 else Id.run do
      let mut a := 0
      while a < n + 2 && env.contains (item base "site" a) do a := a + 1
      return a
  let C ← meter.timed "files" (readLocal path.getString (!env.contains (base ++ `checked)) first)
  let n := C.F.shape.n
  meter.read.set (C.text.foldl (fun t l => t + l.utf8ByteSize) 0)
  let s : Steps := { base, meter, C }
  let circuit ← IO.mkRef none
  unless ← s.circuit stim circuit do return ← meter.stop false
  if limit.isSome then
    meter.mark "lanes"
    unless ← s.flood do return ← meter.stop false
  meter.mark "sites"
  unless ← s.sites do return ← meter.stop false
  meter.mark "search"
  unless ← s.search do return ← meter.stop false
  meter.mark "nodes"
  unless ← s.nodes do return ← meter.stop false
  meter.mark "end"
  -- a part leaves the claim to the command without a limit
  if limit.isSome then return ← meter.stop true
  meter.timed "claim" do
    unless ← s.has `nodes do loadAllSites base C
    if C.count.isSome then
      unless ← s.has `counted do loadCounted base n
  let value ← C.value
  let κ := C.F.shape.κ
  let (top, ten) ← meter.timed "claim" (circuitClaim base ``LocalTables.circuit_bound value C.S.s κ)
  if let some O := C.count then meter.timed "claim" (scaledClaim base ``LocalTables.circuit_scaled value C.S.s κ O.t)
  let faults := match C.count with
    | some O => s!"at least {O.t} faults in a failure; "
    | none => ""
  let size := match ← circuit.get with
    | some c => s!"{c.ops.length} operations; "
    | none => ""
  logInfo m!"logical error rate at most {top}/{ten}; {faults}{size}milliseconds: {← meter.report}"

/-- Load a certificate for a detector error model. -/
def loadLocalModel (name : Ident) (path : StrLit) : CommandElabM Unit := inTurn do
  let base := (← getCurrNamespace) ++ name.getId
  let meter ← Meter.new none
  let C ← meter.timed "files" (readLocal path.getString)
  let s : Steps := { base, meter, C }
  discard <| s.links (pure C.F)
  meter.timed "statement" (loadStatement base C.F)
  evaluate (base ++ `joined) (mkApp (mkConst ``Tables.linksOk) (mkConst (base ++ `tables)))
  discard <| s.sites
  discard <| s.search
  discard <| s.nodes
  loadAllSites base C
  let (top, ten) ← meter.timed "claim" (modelClaim base ``LocalTables.ler_le (← C.value) C.S.s C.F.shape.κ)
  logInfo m!"logical error rate at most {top}/{ten}; milliseconds: {← meter.report}"

/-- The first line of a certificate names its format. -/
def formatOf (path : StrLit) : CommandElabM String :=
  return (← (← IO.FS.Handle.mk path.getString .read).getLine).trimAscii.toString

def isLocal (path : StrLit) : CommandElabM Bool := return (← formatOf path) == "chain 4"

/-- Megabytes and seconds for one part. -/
syntax partLimit := ppSpace num ppSpace num

def readLimit (limit : Option (TSyntax ``partLimit)) : Option Limit := limit.bind fun l =>
  match l.raw.getArgs.filterMap (·.isNatLit?) with
  | #[mb, s] => some { bytes := mb * 1000000, ms := s * 1000 }
  | _ => none

/-- With two numbers after the file names, megabytes and seconds, the command does only the steps for which this memory and this
time are enough. -/
elab "circuit_certificate " name:ident stim:str path:str limit:(partLimit)? : command => atomically do
  let limit := readLimit limit
  withLargeProofs do
    if ← isLocal path then loadLocalCircuit name stim path limit
    else if limit.isSome then throwError "only a certificate with local tables can be checked in parts"
    else loadDenseCircuit name stim path

elab "chain_certificate " name:ident path:str : command => atomically do
  withLargeProofs do if ← isLocal path then loadLocalModel name path else loadDenseModel name path

end LerProof.Load
