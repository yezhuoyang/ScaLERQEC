import LerProof.LoadCircuit
import LerProof.Backward
/-!
# Loading a circuit for the backward pass

This file finds what the checks of `LerProof.Backward` need: the sets of all qubits after each stretch, the edge that each fault
flips, and the accounts.  The kernel then repeats the pass.  Nothing in this file is trusted.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command

deriving instance Inhabited for Code

/-! ## Proofs for the entries of large tables -/

/-- Below this size, a part of a table gets no theorem of its own. -/
def withinSize : Nat := 8

/-- For each entry of the table `t`, a proof that it is there.  The tree `s` is the part of `t` with the entries `lo … hi - 1`, and
`h` proves this.  The theorems about the parts of the table are added, unless an earlier command or an imported file has done it
(`add` is false).  Their statements contain whole parts of the table.  The names begin with `_`, which marks them as auxiliary:
when Lean writes the file, it indexes the statements of all other theorems for its suggestions, at a cost that grows with their
size. -/
partial def entryProofs (add : Bool) (base : Name) (α inst t s : Expr) (lo hi : Nat) (h : Expr) (out : Array Expr) :
    CommandElabM (Array Expr) := do
  if hi ≤ lo then return out
  let args := s.getAppArgs
  let i := (lo + hi) / 2
  let from' (rule : Name) : Expr := mkAppN (mkConst rule) #[α, inst, t, args[1]!, args[4]!, lit lo, lit hi, lit i, args[3]!, h]
  let step (rule : Name) (lo hi : Nat) (s : Expr) : CommandElabM Expr := do
    if hi - lo ≤ withinSize then return from' rule
    let name := base ++ Name.mkSimple s!"_within{lo}_{hi}"
    if add then prove name (mkAppN (mkConst ``Tree.Within) #[α, inst, t, lit lo, lit hi, s]) (from' rule)
    return mkConst name
  let out ← entryProofs add base α inst t args[1]! lo i (← step ``Tree.Within.left lo i args[1]!) out
  entryProofs add base α inst t args[4]! (i + 1) hi (← step ``Tree.Within.right (i + 1) hi args[4]!)
    (out.push (from' ``Tree.Within.entry))

/-- The same for a whole table with `n` entries.  The constant `t` is defined as the tree `s`. -/
def allEntries (base : Name) (α inst t s : Expr) (n : Nat) (add : Bool := true) : CommandElabM (Array Expr) := do
  if add then
    evaluate (base ++ `filled) (mkAppN (mkConst ``Tree.fills) #[α, t, lit 0, lit n])
    prove (base ++ `_within) (mkAppN (mkConst ``Tree.Within) #[α, inst, t, lit 0, lit n, s])
      (mkAppN (mkConst ``Tree.Within.root) #[α, inst, t, lit 0, lit n, mkConst (base ++ `filled)])
  entryProofs add base α inst t s 0 n (mkConst (base ++ `_within)) #[]

/-! ## The pass -/

/-- The fingerprint of bit `i` of a set in its plain form.  The multiples of a constant would not do: two pairs of detectors with the
same distance can then have the same fingerprint.  So the bits are mixed, as the generator SplitMix64 does. -/
def print (i : Nat) : Nat :=
  let z := (i + 1) * 0x9e3779b97f4a7c15 % 2 ^ 64
  let z := (z ^^^ z >>> 30) * 0xbf58476d1ce4e5b9 % 2 ^ 64
  let z := (z ^^^ z >>> 27) * 0x94d049bb133111eb % 2 ^ 64
  z ^^^ z >>> 31

/-- A set with the listed bits of the plain form, as the kernel sees it if the sets begin at the first detector. -/
def setOf (bits : List Nat) : Nat := bits.foldl (fun v i => v ^^^ (2 ^ (i + 64) + print i)) 0

/-- The same set if the sets begin at detector `b`. -/
def fromDetector (b v : Nat) : Nat := if b = 0 then v else v % 2 ^ 66 + (v >>> (66 + b)) <<< 66

def codeOf (op : Op) : Code := match op with
  | .noise [⟨p, [q], [], []⟩] => .flipX p q
  | .noise [⟨p, [], [q], []⟩] => .flipZ p q
  | .noise [⟨p, [q], [], []⟩, _, _] => if op = .depolarize1 p q then .one p q else .gate op
  | .noise (⟨p, [b], [], []⟩ :: _ :: _ :: ⟨_, [a], [], []⟩ :: _) => if op = .depolarize2 p a b then .two p a b else .gate op
  | _ => .gate op

def codeExpr (c : Code) : Expr := match c with
  | .gate op => mkApp (mkConst ``Code.gate) (opExpr op)
  | .flipX p q => mkApp2 (mkConst ``Code.flipX) (lit p) (lit q)
  | .flipZ p q => mkApp2 (mkConst ``Code.flipZ) (lit p) (lit q)
  | .one p q => mkApp2 (mkConst ``Code.one) (lit p) (lit q)
  | .two p a b => mkApp3 (mkConst ``Code.two) (lit p) (lit a) (lit b)

/-- A hint is the number of an edge, or what a measurement result flips. -/
inductive Hint where
  | edge (i : Nat)
  | set (v : Nat)

/-- State of the pass.  Sets are recognised by their fingerprints. -/
structure Track where
  X : Array Nat
  Z : Array Nat
  hints : Array Hint := #[]
  accounts : Std.HashMap Nat Nat := {}
  /-- All results that were read. -/
  seen : Nat := 0
  /-- A set that is not what an edge flips. -/
  lost : Option Nat := none
deriving Inhabited

abbrev Prints := Std.HashMap UInt64 Nat

def Track.pay (s : Track) (names : Prints) (v p : Nat) : Track :=
  if v >>> 64 = 0 then s else match names[v.toUInt64]? with
    | some i => { s with hints := s.hints.push (.edge i), accounts := s.accounts.alter i fun a => some (a.getD 0 + p) }
    | none => { s with lost := some v }

def Track.mixed (s : Track) (names : Prints) : List Nat → Nat → Nat → Track
  | [], v, p => s.pay names v p
  | g :: sets, v, p => if g = 0 then s.mixed names sets v (p + p) else (s.mixed names sets v p).mixed names sets (v ^^^ g) p

/-- One operation, backwards. -/
def Track.back (s : Track) (names : Prints) (results : Array Nat) (c : Code) : Track := match c with
  | .flipX p q => s.mixed names [s.X[q]!] 0 p
  | .flipZ p q => s.mixed names [s.Z[q]!] 0 p
  | .one p q => s.mixed names [s.Z[q]!, s.X[q]!] 0 p
  | .two p a b => s.mixed names [s.Z[a]!, s.Z[b]!, s.X[a]!, s.X[b]!] 0 p
  | .gate op => match op with
    | .H q => { s with X := s.X.set! q s.Z[q]!, Z := s.Z.set! q s.X[q]! }
    | .S q => { s with X := xorAt s.X q s.Z[q]! }
    | .CX a b => { s with X := xorAt s.X a s.X[b]!, Z := xorAt s.Z b s.Z[a]! }
    | .CZ a b => { s with X := xorAt (xorAt s.X a s.Z[b]!) b s.Z[a]! }
    | .R q => { s with X := s.X.set! q 0, Z := s.Z.set! q 0 }
    | .M q i =>
      let v := results[i]!
      { s with X := xorAt s.X q v, hints := s.hints.push (.set v), seen := s.seen ||| v >>> 66 }
    | .noise l => l.foldl (fun s a => s.pay names (a.m.foldl (fun v i => v ^^^ results[i]!) (a.z.foldl (fun v q => v ^^^ s.Z[q]!)
        (a.x.foldl (fun v q => v ^^^ s.X[q]!) 0))) a.p) s

/-- A stretch of the circuit, with the sets before it.  They begin `s` detectors earlier than those after it, which begin at `b`. -/
structure Leg where
  codes : Array Code
  b : Nat
  s : Nat
  lo : Nat
  names : Nat
  X : Nat
  Z : Nat
  hints : List Nat
  account : Nat
deriving Inhabited

structure Route where
  qubits : Nat
  K : Nat
  w : Nat
  total : Nat
  span : Nat
  keep : Nat
  results : Array Nat
  edges : Nat
  legs : Array Leg
  /-- For each stretch, the size in bytes of the sets before it. -/
  sizes : Array Nat
  /-- The first stretch whose sets were kept. -/
  from' : Nat
  /-- The state of the pass before the stretch below that one, if there is one: the first detector that matters, the last
  one, and the sets of the qubits.  Another pass can go on from there. -/
  pause : Array Nat

def lowest (x : Nat) : Nat := (x ^^^ (x - 1)).log2

/-- The bits of the plain form for each edge. -/
def plainBits (g : Edge) : List Nat := (if g.L.isEmpty then [] else [0]) ++ g.D.map (· + 2)

/-- The name of an edge in 33 bits. -/
def nameOf (g : Edge) : Except String Nat := do
  let o := if g.L.isEmpty then 0 else 2 ^ 32
  match g.D with
  | [d] => return o + (d + 1) <<< 16 + (d + 1)
  | [d, d'] => return o + (d' + 2) <<< 16 + (d + 2)
  | _ => throw "an edge does not have one or two detectors"

/-- Bytes that the definitions for one operation count as, for the memory that a stretch needs. -/
def codeBytes : Nat := 350

/-- Bytes for an edge of the part in the step that shows it to be a link. -/
def lineBytes : Nat := 1350

/-- The number of results that the circuit refers to. -/
def resultCount (C : Circuit) : Nat :=
  1 + C.ops.foldl (fun t op => max t (match op with
    | .M _ i => i
    | .noise l => (l.map fun a => a.m.foldl max 0).foldl max 0
    | _ => 0)) 0

/-- Go backwards through the circuit.  The detectors in `mask` and the observable are followed.  The sets of the qubits are
large, so they are kept only for the stretches before `to`, and from the last of them down only as long as `fits` says so for
the bytes of the sets so far and the largest of them; the other stretches get zero there.  With `force`, the sets of stretch
`to - 1` are kept in any case.

With `resume`, the pass goes on where an earlier one has paused, which was before stretch `to - 1`: it is given the state there,
and the width of the sets and the span of the edges that the whole pass has found.  It ends below the stretches that it keeps,
and what it returns about the other stretches and about the whole circuit means nothing. -/
def findRoute (C : Circuit) (mask : Nat) (part : Array Edge) (to : Nat := 2 ^ 62) (fits : Nat → Nat → Bool := fun _ _ => true)
    (resume : Option (Array Nat × Nat × Nat) := none) (force : Bool := true) : Except String Route := do
  let w := (C.ops.length * C.den).log2 + 1
  let most (l : List Nat) : Nat := l.foldl max 0
  let top (f : Op → Nat) : Nat := C.ops.foldl (fun t op => max t (f op)) 0
  let qubits := 1 + top fun
    | .H q | .S q | .R q | .M q _ => q
    | .CX a b | .CZ a b => max a b
    | .noise l => most (l.map fun a => max (most a.x) (most a.z))
  let count := resultCount C
  let keep := mask <<< 2 + 1
  let mut results := Array.replicate count 0
  let mut bit := 0
  for l in C.observables ++ [] :: C.detectors do
    if keep.testBit bit then for i in l do results := xorAt results i (setOf [bit])
    bit := bit + 1
  let mut names : Prints := {}
  let mut list := #[]
  for h : i in [0:part.size] do
    let mark := (setOf (plainBits part[i])).toUInt64
    if names.contains mark then throw s!"edge {i} of the graph has the same fingerprint as another one"
    names := names.insert mark i
    list := list.push (← nameOf part[i])
  let edges := lanesOf 33 list
  -- first the sets with all detectors
  let none := Array.replicate qubits 0
  let mut s : Track := { X := none, Z := none }
  let mut found : Array (Array Code × Track) := #[]
  let within (s : Track) : Nat := s.Z.foldl (fun a v => a ||| v >>> 66) (s.X.foldl (fun a v => a ||| v >>> 66) s.seen)
  let mut spans := #[]
  let mut first := C.detectors.length
  let mut high := 0
  let mut K := 66
  -- the number of lanes that the sets before each stretch need
  let used (a : Array Nat) : Nat := a.size - ((a.reverse.findIdx? (· ≠ 0)).getD a.size)
  let mut tops := #[]
  let cut := stretchesOf C
  let top' := min to cut.size
  let mut from' := top'
  let mut cost := 0
  let mut most := 0
  let mut open' := true
  let mut pause := #[]
  let mut done := false
  let blank : Array Code × Track := (#[], { X := #[], Z := #[] })
  if let some (state, K₀, _) := resume then
    unless state.size = 2 + 2 * qubits do throw "the state of the paused pass does not fit the circuit"
    first := state[0]!
    high := state[1]!
    K := K₀
    s := { X := state.extract 2 (2 + qubits), Z := state.extract (2 + qubits) (2 + 2 * qubits) }
    found := Array.replicate (cut.size - top') blank
    spans := Array.replicate (cut.size - top') first
    tops := Array.replicate (cut.size - top') 0
  for j in (List.range (if resume.isSome then top' else cut.size)).reverse do
    unless done do
      let codes := (cut[j]!.map codeOf).toArray
      s := { s with hints := #[], accounts := {}, seen := 0 }
      let before := s
      let before' := #[first, high]
      s := codes.foldr (fun c s => s.back names results c) s
      if let some v := s.lost then
        throw s!"a fault does what no edge of the graph does: it flips the detectors {(bitsOf (v >>> 66))}{""
          } and {if v.testBit 64 then "" else "not "}the observable"
      let all := within { before with seen := s.seen }
      if all ≠ 0 then
        first := min first (lowest all)
        high := all.log2 + 1
      K := max K (66 + (high - min first high))
      spans := spans.push first
      tops := tops.push (used s.X + used s.Z)
      let size := (used s.X + used s.Z) * K / 8 + 100
      let mut kept := false
      if j < to && open' then
        if (force && j + 1 = top') || fits (cost + size + codeBytes * codes.size) (max most size) then
          kept := true
          from' := j
          cost := cost + size + codeBytes * codes.size
          most := max most size
        else
          open' := false
          pause := before' ++ before.X ++ before.Z
          -- a pass that goes on from a pause needs this stretch only for the first detector that matters before it
          done := resume.isSome
      found := found.push (codes, if kept then s else { s with X := #[], Z := #[] })
  let left := cut.size - found.size
  found := found ++ Array.replicate left blank
  spans := spans ++ Array.replicate left first
  tops := tops ++ Array.replicate left 0
  let last := within { s with seen := 0 }
  spans := spans.push (if last = 0 then first else min first (lowest last))
  K := max K (66 + (last.log2 + 1 - spans.back!))
  if let some (_, K₀, _) := resume then K := K₀
  -- then relative to the first detector that matters
  let mut span := 1
  let mut legs := #[]
  let mut total := Array.replicate part.size 0
  for h : j in [0:found.size] do
    let (codes, t) := found[j]
    let b := spans[j]!
    let b' := spans[j + 1]!
    let used := t.accounts.toArray.qsort fun x y => x.1 < y.1
    let lo := if used.isEmpty then 0 else used[0]!.1
    if !used.isEmpty then span := max span (used.back!.1 + 1 - lo)
    for (i, p) in used do total := total.modify i (· + p)
    let hints := t.hints.toList.map fun | .edge i => i - lo | .set v => fromDetector b v
    let account := used.foldl (fun a (i, p) => a + p <<< (w * (i - lo))) 0
    let short (a : Array Nat) : Nat := if a.isEmpty then 0 else lanesOf K (a.map (fromDetector b'))
    legs := legs.push { codes, b, s := b - b', lo, names := 0, X := short t.X, Z := short t.Z, hints, account }
  if let some (_, _, span₀) := resume then span := span₀
  let window := 2 ^ (33 * span) - 1
  legs := legs.map fun l => { l with names := (edges >>> (33 * l.lo)) &&& window }
  return { qubits, K, w, total := lanesOf w total, span, keep, results := results.map fun v => v >>> 64, edges, legs := legs.reverse,
           sizes := (tops.map fun c => c * K / 8 + 100).reverse, from', pause }

/-! ## Terms -/

partial def binExpr (a : Array Expr) (lo hi : Nat) : Expr :=
  if hi ≤ lo + 1 then mkApp (mkConst ``Bin.leaf) a[lo]! else
    let mid := (lo + hi) / 2
    mkApp3 (mkConst ``Bin.node) (lit mid) (binExpr a lo mid) (binExpr a mid hi)

/-- Define `sub.pass`. -/
def definePass (sub : Name) (C : Circuit) (R : Route) : CommandElabM Unit :=
  define (sub ++ `pass) (mkConst ``Backward) (mkAppN (mkConst ``Backward.mk) #[lit R.qubits, lit R.K, lit (2 ^ R.K - 1),
    lit (repeated R.K 1 R.qubits), lit C.detectors.length, lit R.keep, binExpr (R.results.push 0 |>.map lit) 0 (R.results.size + 1),
    lit R.edges, lit R.span, lit (2 ^ (33 * R.span) - 1), lit R.w, lit R.total])

/-- The numbers that describe stretch `j`, as terms: where its sets begin before and after it, and the first edge it refers to. -/
def legArgs (l : Leg) : Array Expr := #[lit l.b, lit l.s, lit (l.b - l.s), lit l.lo]

/-- The sets of the qubits after stretch `j`, which are those before the next one. -/
def setsAfter (sub : Name) (R : Route) (j : Nat) : Expr × Expr :=
  if j + 1 < R.legs.size then (mkConst (item sub "bits" (j + 1)), mkConst (item sub "phases" (j + 1))) else (lit 0, lit 0)

/-- Have the kernel repeat stretch `j` of the pass.  The circuit is `base.circuit`, all other names are below `sub`.  The sets of
the qubits before the stretch become constants, and so do its hints. -/
def loadStretch (base sub : Name) (C : Circuit) (R : Route) (j : Nat) : CommandElabM Unit := do
  let pass := mkConst (sub ++ `pass)
  let den := lit C.den
  let op := mkConst ``Op
  let code := mkConst ``Code
  let l := R.legs[j]!
  let mine := mkConst (item base "ops" j)
  let codes := mkConst (item sub "codes" j)
  define (item sub "codes" j) (mkApp (mkConst ``List [0]) code) (listOf code (l.codes.map codeExpr).toList)
  define (item sub "account" j) nat (lit l.account)
  define (item sub "hints" j) (mkApp (mkConst ``List [0]) nat) (natList l.hints)
  define (item sub "names" j) nat (lit l.names)
  define (item sub "bits" j) nat (lit l.X)
  define (item sub "phases" j) nat (lit l.Z)
  let (X, Z) := setsAfter sub R j
  let args := legArgs l ++ #[mkConst (item sub "names" j), X, Z, mkConst (item sub "bits" j), mkConst (item sub "phases" j)]
  evaluate (item sub "stretch" j) (mkAppN (mkConst ``Backward.stretchOk) (#[pass, den, codes, lit l.codes.size] ++ args ++
    #[mkConst (item sub "hints" j), mkConst (item sub "account" j)]))
  prove (item sub "same" j) (mkApp3 (mkConst ``Eq [1]) (mkApp (mkConst ``List [0]) op)
    (mkApp4 (mkConst ``List.map [0, 0]) code op (mkConst ``Code.op) codes) mine)
    (mkApp2 (mkConst ``Eq.refl [1]) (mkApp (mkConst ``List [0]) op) mine)

/-- The numbers of stretch `j` as `loadStretch` has stated them: its length, where its sets begin after it, by how many
detectors they begin earlier before it, and the first edge it refers to. -/
def legOf (sub : Name) (j : Nat) : CommandElabM (Nat × Nat × Nat × Nat) := do
  let some info := (← getEnv).find? (item sub "stretch" j) | throwError "stretch {j} of the circuit has not been checked"
  let a := (info.type.getAppArgs[1]?.getD (lit 0)).getAppArgs
  match a[3]?.bind (·.rawNatLit?), a[4]?.bind (·.rawNatLit?), a[5]?.bind (·.rawNatLit?), a[7]?.bind (·.rawNatLit?) with
  | some size, some b, some s, some lo => return (size, b, s, lo)
  | _, _, _, _ => throwError "{item sub "stretch" j} is not as this command states it"

/-- All `count` stretches together, once `loadStretch` has checked each of them.  Returns the last arguments of `Passes` and
the proof.  `den` is the denominator of the circuit.  With `later`, the theorem `passes` is not added: `provePasses` does that. -/
def loadPasses (base sub : Name) (den : Nat) (count : Nat) (later : Bool := false) : CommandElabM (Array Expr × Expr) := do
  let pass := mkConst (sub ++ `pass)
  let den := lit den
  let op := mkConst ``Op
  let legs ← (Array.range count).mapM (legOf sub)
  let mut b := lit (legs.back?.map (·.2.1) |>.getD 0)
  let mut proof := mkApp3 (mkConst ``Backward.Passes.done) pass den b
  let mut ops := nil op
  let mut accs := nil nat
  let mut n := lit 0
  let mut X := lit 0
  let mut Z := lit 0
  for j in (List.range count).reverse do
    let (size, after, less, lo) := legs[j]!
    let mine := mkConst (item base "ops" j)
    let codes := mkConst (item sub "codes" j)
    let c := lit size
    let acc := mkConst (item sub "account" j)
    let hints := mkConst (item sub "hints" j)
    let X' := mkConst (item sub "bits" j)
    let Z' := mkConst (item sub "phases" j)
    let args := #[lit after, lit less, lit (after - less), lit lo, mkConst (item sub "names" j), X, Z, X', Z']
    proof := mkAppN (mkConst ``Backward.Passes.more) (#[pass, den, codes, mine, ops, c] ++ args ++
      #[acc, n, hints, accs, mkConst (item sub "stretch" j), mkConst (item sub "same" j), proof])
    ops := append op mine ops
    accs := mkApp3 (mkConst ``List.cons [0]) nat (mkApp2 (mkConst ``Nat.shiftLeft) acc
      (mkApp2 (mkConst ``Nat.mul) (mkApp (mkConst ``Backward.w) pass) (lit lo))) accs
    n := mkApp2 (mkConst ``Nat.add) c n
    X := X'; Z := Z'; b := lit (after - less)
  let args := #[b, X, Z, accs, n]
  let type := mkAppN (mkConst ``Backward.Passes) (#[pass, den, mkConst (base ++ `ops)] ++ args)
  if later then return (#[b, X, Z, n, accs, type], proof)
  prove (sub ++ `passes) type proof
  return (#[b, X, Z, n, accs], mkConst (sub ++ `passes))

/-- What the edges have to know about node `a`. -/
def spotExpr (T frame rowEq : Expr) (F : File) (a : Nat) : Expr :=
  let n := F.shape.n
  let r := F.rows[a]!
  let odd := if a = n + 1 || (a < n && F.gauge.testBit a) then 1 else 0
  mkAppN (mkConst ``Backward.Spot.mk) #[T, frame, lit a, rowExpr r, lit (if a < n then r.det + 1 else 0), lit odd, rowEq,
    mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) (mkConst ``Bool.true)]

/-- The detectors that can be flipped one at a time, after all edges of the part: bit `d + 1` stands for detector `d`. -/
def reachedByPart (F : File) : Nat :=
  (F.forest.toArray.extract 0 F.part.size).foldl (fun R f => if f = 0 then R else R ||| 1 <<< f) 1

/-! The circuit and the graph belong together: the graph has the links of the tables, with prices that cover the accounts of
the edges.  This is loaded in four steps, which a certificate in parts may do in different files. -/

/-- The first step: define the circuit, the pass and the graph, and check how the pass is laid out. -/
def loadGraphPass (base : Name) (F : File) (C : Circuit) (R : Route) : CommandElabM Unit := do
  let T := mkConst (base ++ `tables)
  let frame := mkConst (base ++ `frame)
  let edge := mkConst ``Edge
  loadOps base C
  definePass base C R
  let pass := mkConst (base ++ `pass)
  let (_, part) ← pieces base "part" edge (F.part.map edgeExpr) pieceSize
  let (_, rest) ← pieces base "rest" edge (F.rest.map edgeExpr) longSize
  define (base ++ `part) (mkConst ``Graph) part
  define (base ++ `rest) (mkConst ``Graph) rest
  define (base ++ `graph) (mkConst ``Graph) (append edge (mkConst (base ++ `part)) (mkConst (base ++ `rest)))
  evaluate (base ++ `layout) (mkApp3 (mkConst ``Backward.layoutOk) pass T frame)
  evaluate (base ++ `kept) (mkApp2 (mkConst ``Backward.keepOk) pass frame)

/-- The second step: what the edges have to know about each node. -/
def loadSpots (base : Name) (F : File) (rowEq : Array Expr) : CommandElabM Unit := do
  let T := mkConst (base ++ `tables)
  let frame := mkConst (base ++ `frame)
  let spot := mkApp2 (mkConst ``Backward.Spot) T frame
  for a in [0:F.shape.n + 2] do define (item base "spot" a) spot (spotExpr T frame rowEq[a]! F a)

/-- The detectors that can be flipped one at a time, before each piece of the part and before each of the other pieces. -/
def reachedBefore (F : File) : Array Nat × Array Nat := Id.run do
  let forest := F.forest.toArray
  let extend (R lo hi : Nat) : Nat := (forest.extract lo hi).foldl (fun R f => if f = 0 then R else R ||| 1 <<< f) R
  let m := F.part.size
  let mut reached := #[1]
  for j in [0:(m + pieceSize - 1) / pieceSize] do
    reached := reached.push (extend reached.back! (j * pieceSize) (min m ((j + 1) * pieceSize)))
  let mut beyond := #[reached.back!]
  for j in [0:(F.rest.size + longSize - 1) / longSize] do
    beyond := beyond.push (extend beyond.back! (m + j * longSize) (m + min F.rest.size ((j + 1) * longSize)))
  return (reached, beyond)

/-- The third step: the edges of the part are the links, piece by piece from the last one.  The pieces that are in the
environment are left out.  Before each other piece, `take` is asked whether so many bytes may still be defined; if not, the
result is false and a later command goes on.  `linkEq` comes from `loadEntries`, and `F.den` is the denominator of the circuit. -/
def loadLines (base : Name) (F : File) (linkEq : Array Expr) (take : Nat → CommandElabM Bool := fun _ => pure true) :
    CommandElabM Bool := do
  let T := mkConst (base ++ `tables)
  let frame := mkConst (base ++ `frame)
  let pass := mkConst (base ++ `pass)
  let edge := mkConst ``Edge
  let forest := F.forest.toArray
  let m := F.part.size
  let (reached, beyond) := reachedBefore F
  let join := mkApp2 (mkConst ``Backward.Join) T frame
  let Rₘ := lit beyond[0]!
  let den := lit F.den
  let mut lines := mkAppN (mkConst ``Backward.Lines.done) #[pass, T, frame, den, Rₘ]
  let mut tail := nil edge
  for j in (List.range ((m + pieceSize - 1) / pieceSize)).reverse do
    let lo := j * pieceSize
    let hi := min m (lo + pieceSize)
    let Js := mkConst (item base "joins" j)
    let piece := mkConst (item base "part" j)
    let args := #[lit lo, lit hi, lit reached[j]!, lit reached[j + 1]!, piece]
    unless (← getEnv).contains (item base "line" j) do
      unless ← take (lineBytes * (hi - lo)) do return false
      let Js := (List.range (hi - lo)).map fun k =>
        let l := F.links[lo + k]!
        mkAppN (mkConst ``Backward.Join.mk) #[T, frame, lit (lo + k), linkExpr l, mkConst (item base "spot" l.u),
          mkConst (item base "spot" l.v), lit forest[lo + k]!, linkEq[lo + k]!]
      define (item base "joins" j) (mkApp (mkConst ``List [0]) join) (listOf join Js)
      evaluate (item base "line" j) (mkAppN (mkConst ``Backward.pieceOk) (#[pass, T, frame, den] ++ args ++ #[mkConst (item base "joins" j)]))
    lines := mkAppN (mkConst ``Backward.Lines.more) (#[pass, T, frame, den, Rₘ] ++ args ++ #[tail, Js, mkConst (item base "line" j), lines])
    tail := append edge piece tail
  prove (base ++ `lines) (mkAppN (mkConst ``Backward.Lines) #[pass, T, frame, den, Rₘ, lit 0, lit 1, mkConst (base ++ `part)]) lines
  return true

/-- The fourth step: the other edges of the graph. -/
def loadOthers (base : Name) (F : File) : CommandElabM Unit := do
  let frame := mkConst (base ++ `frame)
  let edge := mkConst ``Edge
  let forest := F.forest.toArray
  let m := F.part.size
  let (_, beyond) := reachedBefore F
  let mut others := mkApp (mkConst ``Backward.Others.done) frame
  let mut tail := nil edge
  for j in (List.range ((F.rest.size + longSize - 1) / longSize)).reverse do
    let lo := j * longSize
    let piece := mkConst (item base "rest" j)
    let adds := natList (forest.extract (m + lo) (m + min F.rest.size (lo + longSize))).toList
    evaluate (item base "other" j) (mkAppN (mkConst ``Backward.othersOk) #[frame, lit (beyond[j + 1]! >>> 1), piece, adds, lit (beyond[j]! >>> 1)])
    others := mkAppN (mkConst ``Backward.Others.more) #[frame, lit (beyond[j]! >>> 1), lit (beyond[j + 1]! >>> 1), piece, tail, adds,
      mkConst (item base "other" j), others]
    tail := append edge piece tail
  prove (base ++ `others) (mkApp3 (mkConst ``Backward.Others) frame (lit (beyond[0]! >>> 1)) (mkConst (base ++ `rest))) others

/-- All stretches have been checked: the circuit and the graph belong together.  `F.den` is the denominator of the circuit,
which has `results` measurement results and `count` stretches.

The kernel adds up the accounts of all stretches for `paid`, and it keeps every sum until it is done: these are large numbers
that are given back afterwards.  The proof about all stretches is large too, and what it needed stays with the process.  So
`paid` comes first. -/
def loadChecked (base : Name) (F : File) (results count : Nat) : CommandElabM Unit := do
  let T := mkConst (base ++ `tables)
  let frame := mkConst (base ++ `frame)
  let pass := mkConst (base ++ `pass)
  let (args, proof) ← loadPasses base base F.den count true
  let type := args.back!
  let args := args.pop
  let N := lit results
  evaluate (base ++ `paid) (mkAppN (mkConst ``Backward.paidOk) #[pass, lit F.den, args[3]!, args[4]!])
  evaluate (base ++ `read) (mkApp3 (mkConst ``Backward.resultsOk) pass N (mkConst (base ++ `circuit)))
  prove (base ++ `passes) type proof
  let passes := mkConst (base ++ `passes)
  prove (base ++ `checked) (mkAppN (mkConst ``Backward.Checked) #[pass, T, frame, mkConst (base ++ `part), mkConst (base ++ `rest),
      mkConst (base ++ `circuit)])
    (mkAppN (mkConst ``Backward.Checked.mk) (#[pass, T, frame, mkConst (base ++ `part), mkConst (base ++ `rest),
      mkConst (base ++ `circuit), lit (reachedByPart F), N] ++ args ++ #[`layout, `kept, `lines, `others, `read].map (fun a => mkConst (base ++ a))
        ++ #[passes, mkConst (base ++ `paid)]))

end LerProof.Load
