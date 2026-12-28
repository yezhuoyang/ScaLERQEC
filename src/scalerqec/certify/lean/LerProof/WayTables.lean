import LerProof.StripTables
/-!
# The table of a lower end, computed from the ways

`Way.stops` makes the doors from the ways of a file, `formsOf` the terms for each form of a gap and of a run, and `rowsOf` the rows of a door
from those of the next doors.  A row is the smallest number that the check of the kernel allows, up to the order of the roundings.

As in `StripTables`, nothing is proved here.  If one of these numbers were too small, then a check would fail.
-/
namespace LerProof.Load
open DecoderProof Grid

/-! ## The doors -/

/-- A run of a file: its edges, the lane, and the two weights. -/
structure Way where
  edges : List Nat
  turn : Nat
  lo : Nat
  hi : Nat

/-- A door of a file.  For each next door there are the classes of the gap there and here, and the runs. -/
structure Doorway where
  place : Nat
  back : Nat
  ahead : Nat
  hold : Nat
  exp : Nat
  fans : Array (Nat × Nat × Nat × Array Way) := #[]
deriving Inhabited

instance someState : Inhabited Grid.Op := ⟨.many 0⟩
instance someLot : Inhabited Lot := ⟨⟨[], 0, 0, 0, 0, 0⟩⟩

namespace Strip
variable (S : Strip)

/-- The runs from a place: up to three arcs with at most one sideways, none if `wait`, and no more of them than the ends need. -/
def runs (x : Nat) (wait : Bool) : Array (List Arc) := Id.run do
  let mut out := #[]
  let mut todo : Array (Array Arc × Nat) := #[(#[], 0)]
  for _ in [0:3] do
    let mut next := #[]
    for (path, flat) in todo do
      let y := (path.back?.map (·.head)).getD x
      if y ≠ S.n then
        for a in S.outs[y]! do
          let up := S.rises a
          if up || flat = 0 && !wait then
            let flat := if up then flat else flat + 1
            next := next.push (path.push a, flat)
            if S.need x a.head = flat then out := out.push (path.push a).toList
    todo := next
  return out

/-- The sums of the odds of the runs from a place with a hold, by the places where they stop. -/
def norms (odds : Array Nat) : Array (Array (Nat × Nat)) := Id.run do
  let mut out := Array.replicate (3 * (S.n + 2)) #[]
  for x in S.starts do
    for hold in (if x = S.n then [] else if x = S.n + 1 then [0] else [0, 1, 2]) do
      if hold = 2 then out := out.set! (3 * x + 2) out[3 * x + 1]!
      else
        let mut sums : Array (Nat × Nat) := #[]
        for l in S.runs x (hold ≠ 0) do
          let z := (l.getLast?.map (·.head)).getD 0
          let v := Route.prod (odds[·]!) S.κ l
          match sums.findIdx? (·.1 = z) with
          | some i => sums := sums.modify i fun (z, s) => (z, s + v)
          | none => sums := sums.push (z, v)
        out := out.set! (3 * x + hold) ((sums.map fun (z, v) => (z, upDiv v (2 ^ (2 * S.κ)))).qsort fun a b => a.1 < b.1)
  return out

/-- The norm of a gap from the place `x` to an arc between `u` and `v`. -/
def norm (norms : Array (Array (Nat × Nat))) (x hold u v : Nat) : Nat :=
  let row := norms[3 * x + hold]!
  let look (z : Nat) := ((row.find? (·.1 = z)).map (·.2)).getD 0
  (if u = x || v = x then 2 ^ S.κ else 0) + look u + (if u = v then 0 else look v) + 1

/-- The norm of the empty gaps inside a run. -/
def inner (norms : Array (Array (Nat × Nat))) (hold : Nat) : List Arc → Nat → Nat
  | a :: b :: l, x =>
    let hold := if S.rises a then hold else 2
    inner norms hold (b :: l) (x * S.norm norms b.tail hold b.tail (if S.rises b then b.tail else b.head))
  | _, x => x

/-- The run of a file. -/
def lot (norms : Array (Array (Nat × Nat))) (d : Doorway) (w : Way) : Lot := Id.run do
  let mut x := d.place
  let mut path : Array Arc := #[]
  for e in w.edges do
    let (a, b) := S.ends[e]!
    let y := if x = a then b else a
    path := path.push ⟨e, x, y⟩
    x := y
  let arcs := path.toList
  let own := upDiv (S.inner norms (d.hold - 1) arcs (2 ^ S.κ)) (2 ^ (S.κ * (arcs.length - 1)))
  return ⟨arcs, own, w.turn, w.lo, w.hi, 0⟩

end Strip

/-- Entries with the same number, in the order in which the numbers come. -/
def grouped (l : Array ((Nat × Nat) × Nat)) : List (List (Nat × Nat)) := Id.run do
  let mut out : Array (Array (Nat × Nat)) := Array.replicate (l.foldl (fun m x => max m (x.2 + 1)) 0) #[]
  for (gap, k) in l do
    unless out[k]!.contains gap do out := out.modify k (·.push gap)
  return (out.map (·.toList)).toList

/-- The numbers in order, without repetitions. -/
def ordered (l : Array Nat) : Array Nat :=
  (l.qsort (· < ·)).foldl (fun out x => if out.back? = some x then out else out.push x) #[]

/-- The doors, the teams and the norms. -/
def stopsOf (S : Strip) (doors : Array Doorway) : Array Stop × Array Team × Array (Array (Nat × Nat)) := Id.run do
  let norms := S.norms (S.price.map fun q => upDiv (q <<< S.κ) (2 ^ S.κ - q))
  let code (d : Doorway) := (d.place * 2 ^ 20 + d.back) * 4 + d.hold
  let codes := ordered (doors.map code)
  let team (d : Doorway) := (codes.findIdx? (· = code d)).getD 0
  let teams := doors.map team
  let mut slots : Array (Array Nat) := Array.replicate codes.size #[]
  let mut starts : Array (Array ((Nat × Nat) × Nat)) := Array.replicate doors.size #[]
  for h : i in [0:doors.size] do
    let d := doors[i]
    slots := slots.modify teams[i]! (· ++ d.fans.map fun (j, _, _, _) => let t := doors[j]!; t.place * 2 ^ 20 + t.ahead)
    for (j, kin, _, _) in d.fans do starts := starts.modify j (·.push ((d.place, d.back), kin))
  slots := slots.map ordered
  let mut tails : Array (Array (Arc × Arc)) := Array.replicate doors.size #[]
  let mut stops : Array Stop := #[]
  for h : i in [0:doors.size] do
    let d := doors[i]
    let mut fans : Array Fan := #[]
    for (j, kin, kout, ways) in d.fans do
      let t := doors[j]!
      let mut lots := #[]
      for w in ways do
        let l := S.lot norms d w
        match l.arcs.reverse with
        | b :: a :: _ =>
          let known := tails[j]!
          match known.findIdx? (· = (a, b)) with
          | some k => lots := lots.push { l with tail := k }
          | none =>
            lots := lots.push { l with tail := known.size }
            tails := tails.set! j (known.push (a, b))
        | _ => lots := lots.push l
      let flat := (lots[0]!.arcs.filter fun a => !S.rises a).length
      let slot := (slots[teams[i]!]!.findIdx? (· = t.place * 2 ^ 20 + t.ahead)).getD 0
      fans := fans.push { next := j, flat, norm := S.norm norms d.place d.hold t.place t.ahead, slot, form := 0, run := 0, kin, kout,
                          lots := lots.toList }
    let outs := if fans.isEmpty then [[(S.n, S.n)]] else
      grouped (d.fans.map fun (j, _, kout, _) => ((doors[j]!.place, doors[j]!.ahead), kout))
    let ins := if i + 1 = doors.size then [[(S.n + 1, S.n + 1)]] else grouped starts[i]!
    stops := stops.push { place := d.place, back := d.back, ahead := d.ahead, hold := d.hold, team := teams[i]!, exp := d.exp,
                          fans := fans.toList, ins, outs, tails := .leaf, tailCount := 0 }
  let teams := codes.mapIdx fun k c =>
    { place := c / 2 ^ 22, back := c / 4 % 2 ^ 20, hold := c % 4,
      members := (List.range doors.size).filter (teams[·]! = k),
      slots := (slots[k]!.map fun x => (x / 2 ^ 20, x % 2 ^ 20)).toList }
  return (stops.mapIdx fun i s => { s with tails := treeFrom tails[i]!, tailCount := tails[i]!.size }, teams, norms)

/-! ## What a window pays at each form of a gap or a run -/

/-- What the forms depend on. -/
structure Fee where
  κ : Nat
  fine : Nat
  limits : Limits
  states : Array Grid.Op

namespace Fee
variable (F : Fee)

def pts (up : Bool) : Nat := if up then 8 else 1
/-- The empty gap between two arcs of a run. -/
def joint (up then_ : Bool) (level : Nat) : Form := ⟨false, false, if up then 1 else 2, if then_ then 1 else 2, 0, 0, level⟩

/-- The state after one more own arc and the gap behind it. -/
def next (σ : Grid.Op) (up : Bool) (g : Form) : Grid.Op :=
  let b := (points.find? (· ≤ σ.pts + pts up - 6 * (σ.miss + g.need))).getD 1
  if σ.near then .side b else .many b

def factor (σ : Grid.Op) (up : Bool) (g : Form) : Nat := if σ.near then 1 else 3 ^ (up.toNat + g.lev)
def column (points missing : Nat) : Nat := points + 12 - 6 * missing

/-- What a window pays that ends in the gap, after one more own arc. -/
def shut (σ : Grid.Op) (up : Bool) (g : Form) : Nat :=
  let i := column (σ.pts + pts up) (σ.miss + g.need)
  if σ.near then g.stops * F.limits.window true g.far σ.least g.top i
  else g.stops * F.limits.panel.look σ.least g.far.toNat i * factor σ up g

/-- What the window pays that is only this gap. -/
def alone (g : Form) : Nat := g.starts * g.stops * F.limits.window g.near g.far 2 g.lev (column 0 g.need)
def weight (g : Form) : Nat := if g.near then 1 else g.starts * 3 ^ g.lev

def index (σ : Grid.Op) : Nat := (F.states.findIdx? (· = σ)).getD 0
def rounded (l : List (Nat × Nat)) : List (Nat × Nat) := l.map fun (i, c) => (i, upDiv c (2 ^ (F.κ - F.fine)))

def gapRow (g : Form) : GapRow where
  form := g
  alone := upDiv (F.alone g) (2 ^ (F.κ - F.fine))
  start := 2 + F.index (.fresh g.near g.need)
  weight := weight g <<< F.fine
  steps := F.states.toList.flatMap fun σ => [false, true].map fun up => F.rounded <|
    (0, F.shut σ up g) :: if g.far then [] else [(2 + F.index (next σ up g), factor σ up g * 2 ^ F.κ)]

/-- What a window with this state pays along a run, `times` as often. -/
def along (σ : Grid.Op) (times paid : Nat) : List Bool → Nat → List (Nat × Nat)
  | up :: then_ :: ups, level =>
    let g := joint up then_ level
    along (next σ up g) (times * factor σ up g) (paid + times * F.shut σ up g) (then_ :: ups) (level + then_.toNat)
  | [up], _ => [(0, paid), (2 + 2 * F.index σ + up.toNat, times * 2 ^ F.κ)]
  | [], _ => []

/-- The windows that start in the run. -/
def middle : List Bool → Nat → List (Nat × Nat)
  | up :: then_ :: ups, level =>
    let g := joint up then_ level
    (0, F.alone g) :: F.along (.fresh false 0) (weight g) 0 (then_ :: ups) (level + then_.toNat) ++ middle (then_ :: ups) (level + then_.toNat)
  | _, _ => []

def runRow (ups : List Bool) (level : Nat) : RunRow :=
  ⟨ups, level, F.rounded (F.middle ups level), F.states.toList.map fun σ => F.rounded (F.along σ 1 0 ups level)⟩

/-- A number for the order of the states. -/
def code : Grid.Op → Nat
  | .fresh near m => near.toNat * 2 ^ 10 + m
  | .many b => 2 ^ 20 + b
  | .side b => 2 ^ 21 + b

/-- All states that can occur. -/
partial def statesOf (gaps : Array Form) (runs : Array (List Bool × Nat)) : Array Grid.Op := Id.run do
  let mut out : Array Grid.Op := #[.fresh false 0, .fresh true 0]
  for g in gaps do
    unless out.contains (.fresh g.near g.need) do out := out.push (.fresh g.near g.need)
  let mut i := 0
  while i < out.size do
    let σ := out[i]!
    let mut new := #[]
    for g in gaps do new := new.push (next σ false g) |>.push (next σ true g)
    for (ups, level) in runs do
      let mut (τ, at_) := (σ, level)
      for (up, then_) in ups.zip (ups.drop 1) do
        τ := next τ up (joint up then_ at_)
        at_ := at_ + then_.toNat
        new := new.push τ
    for τ in new do unless out.contains τ do out := out.push τ
    i := i + 1
  return out.qsort fun a b => code a < code b

end Fee

/-- The number of an entry, which is added if it is new. -/
def numberOf {α : Type} [BEq α] (known : Array α) (a : α) : Nat × Array α :=
  match known.findIdx? (· == a) with
  | some i => (i, known)
  | none => (known.size, known.push a)

/-- The table of all forms, and the doors with the numbers of their forms.  The last form is that of the gap at the far side. -/
def formsOf (S : Strip) (L : Limits) (fine : Nat) (stops : Array Stop) : Forms × Nat × Array Stop := Id.run do
  let mut gaps : Array Form := #[]
  let mut runs : Array (List Bool × Nat) := #[]
  let mut out := #[]
  for s in stops do
    let mut fans : Array Fan := #[]
    for f in s.fans do
      let t := stops[f.next]!
      let g : Form := ⟨s.place = S.n + 1, t.place = S.n, if s.place = s.back then 1 else 2, if t.place = t.ahead then 1 else 2,
        S.need s.place t.place, S.level t.place - S.level s.place, S.level t.place⟩
      let arcs := (f.lots.head?.map (·.arcs)).getD []
      let shape := (arcs.map S.rises, match arcs with | a :: _ :: _ => S.level a.head | _ => 0)
      let (i, gaps') := numberOf gaps g
      let (j, runs') := numberOf runs shape
      gaps := gaps'; runs := runs'
      fans := fans.push { f with form := i, run := j }
    out := out.push { s with fans := fans.toList }
  let (last, gaps') := numberOf gaps ⟨false, true, 1, 1, 0, 0, S.top⟩
  let F : Fee := { κ := S.κ, fine, limits := L, states := Fee.statesOf gaps' runs }
  return (⟨F.states.toList, treeFrom (gaps'.map F.gapRow), gaps'.size, treeFrom (runs.map fun (u, l) => F.runRow u l), runs.size⟩, last, out)

/-! ## The rows of the doors -/

/-- The values of the lanes at the far side, a little below `2 ^ exp * (den / num) ^ |j - mid|`. -/
def lastsOf (num den mid exp : Nat) : Array Nat := (Array.range (2 * mid + 1)).map fun j =>
  let k := (j - mid) + (mid - j)
  den ^ k * 2 ^ exp * (10 ^ 12 - 1) / (num ^ k * 10 ^ 12)

/-- The rows of a door: for the reading that the next run belongs to and for the other one, what the walks weigh, rounded down, and the rows
of the ruler for the gaps that start there. -/
structure Rows where
  own : Array Nat
  gap : Array Nat
  ownLow : Nat
  gapLow : Nat
  behind : Array Nat
deriving Inhabited

/-- What the rows of the doors depend on. -/
structure Table where
  Q : Ruler
  froms : Array Nat
  tos : Array Nat
  mid : Nat
  base : Nat
  wide : Nat
  /-- The bits of a lane. -/
  width : Nat
  /-- One in each lane. -/
  ones : Nat
  gaps : Array GapRow
  runs : Array RunRow
  states : Nat
  last : Nat
  stops : Array Stop
  lasts : Array Nat

namespace Table
variable (T : Table)

/-- For each run its weights in two neighbouring lanes, and the bits by which they are shifted. -/
abbrev Copies := List (Nat × Nat)

def span : Nat := 2 * T.mid + 1
def block : Nat := T.width * T.span
def copies (own : Bool) (l : Lot) : Nat × Nat :=
  if own then (l.lo + l.hi <<< T.width, T.width * l.turn) else (l.hi + l.lo <<< T.width, T.width * (2 * T.mid - l.turn))
def spread (c : Copies) (x : Nat) : Nat := c.foldl (fun s (w, b) => s + (x * w) <<< b) 0

/-- Each lane divided by `2 ^ bits`, rounded up or down. -/
def up (x bits : Nat) : Nat :=
  (x % 2 ^ T.block + T.ones * (2 ^ bits - 1)) >>> bits &&& T.ones * (2 ^ (T.width - bits) - 1)
def down (x bits : Nat) : Nat := (x % 2 ^ T.block) >>> bits &&& T.ones * (2 ^ (T.width - bits) - 1)

/-- Without the lanes that a row does not have. -/
def moved (own : Bool) (x : Nat) : Nat := x >>> (T.width * (if own then T.mid else T.mid + 1))

/-- The sum of some rows with their factors. -/
def mix (rows : Array Nat) (ts : List (Nat × Nat)) : Nat := ts.foldl (fun s (i, c) => s + c * rows[i]!) 0

def finish (own : Bool) (sum : Nat) : Nat := T.up (T.moved own sum) (T.base + T.Q.fine)

/-! ### Single rivals -/

def need (x y : Nat) : Nat := if x = T.Q.sheet.n + 1 || y = T.Q.sheet.n then 0 else (T.Q.sheet.pos x).need (T.Q.sheet.pos y)
def tails (g : Gap) : Nat := T.Q.low T.froms[g.start]! T.froms[g.back]!
def heads (g : Gap) : Nat := T.Q.low T.tos[g.stop]! T.tos[g.ahead]!
def shut (g : Gap) : Nat := T.Q.cmp (T.tails g + T.heads g) (T.need g.start g.stop * T.Q.ones + T.Q.lifts)
def early (g : Gap) : Nat := T.tails g + (2 - T.need g.start g.stop) * T.Q.ones + 8 * T.shut g
def late (g : Gap) : Nat := T.heads g + (1 - T.need g.start g.stop) * T.Q.ones + 8 * T.shut g

/-- Up to which sum each edge beats an own arc. -/
def limit (e : Arc) : Nat :=
  let Q := T.Q
  let near := Q.cmp (T.froms[e.tail]! + T.tos[e.head]!) (T.need e.tail e.head * Q.ones + Q.lifts)
  (if Q.sheet.flats ≤ e.edge then (2 * Q.ones + Q.cmp (Tables.cut 40 Q.sheet.keys e.edge * Q.ones) Q.keys) &&& (2 ^ Q.wide - 1) * Q.lifts
    else 3 * Q.ones + Q.lifts) &&& (2 ^ Q.wide - 1) * (Q.ones - near)

/-- The empty gap between two arcs of a run. -/
def joint (a b : Arc) : Gap :=
  ⟨a.head, if T.Q.sheet.flats ≤ a.edge then a.head else a.tail, a.head, if T.Q.sheet.flats ≤ b.edge then a.head else b.head⟩

/-- The smallest number in each lane. -/
def least : List Nat → Nat
  | [] => 0
  | x :: l => l.foldl T.Q.low x

/-! ### One door -/

/-- The rows for the gaps that start at a door. -/
def behindOf (s : Stop) : Array Nat := (s.outs.map fun same => T.least (same.map fun (z, v) => T.late ⟨s.place, s.back, z, v⟩)).toArray

/-- For the last arc of the longer runs to a door, the walks behind it times the price of its single rivals. -/
def ends (s : Stop) (rows behind : Array Nat) : Array Nat := (arrayFrom s.tails).map fun (a, b) =>
  let (before, limit) := (T.early (T.joint a b), T.limit b)
  T.up ((List.range behind.size).foldl (fun sum k => sum + T.Q.wins (before + behind[k]!) limit * rows[2 + 2 * T.states + k]!) 0) T.Q.fine

/-- A door at the far side. -/
def far (s : Stop) : Rows :=
  let g := T.gaps[T.last]!
  let row := packed T.width T.lasts
  let paid := (g.alone :: g.steps.map fun ts => (ts.filter (·.1 = 0)).foldl (fun s t => s + t.2) 0).toArray
  let rows := #[row] ++ paid.map (fun c => T.up (row * c) T.Q.fine) ++ #[row]
  let behind := T.behindOf s
  ⟨#[row] ++ Array.replicate (1 + T.states + s.ins.length) 0, rows ++ T.ends s rows behind, row, row, behind⟩

/-- Any other door, from the rows of the next doors. -/
def door (s : Stop) (next : Array Rows) : Rows := Id.run do
  let one := 2 ^ T.Q.fine
  let masses := 2 + 2 * T.states
  let fans := s.fans.toArray.mapIdx fun i f => (f, next[i]!, f.lots.map (T.copies true), f.lots.map (T.copies false))
  let sum (g : Fan → Rows → Copies → Copies → Nat) := fans.foldl (fun x (f, r, c, c') => x + g f r c c') 0
  -- the reading that the next run belongs to
  let own (ts : Fan → List (Nat × Nat)) := T.finish true (sum fun f r c _ => spread c (mix r.gap (ts f)))
  let mut inside := 0
  for (f, r, _, _) in fans do
    for l in f.lots do
      if l.arcs.length > 1 then
        let more := match l.arcs with
          | [a, b, c] => T.Q.wins (T.early (T.joint a b) + T.late (T.joint b c)) (T.limit b) * r.gap[0]!
          | _ => 0
        inside := inside + spread [T.copies true l] (r.gap[masses + r.behind.size + l.tail]! * one + more)
  let run (f : Fan) := T.runs[f.run]!
  let mut mine := #[own fun _ => [(0, one)],
    T.finish true (sum (fun f r c _ => spread c (mix r.gap ((1, one) :: (run f).mids))) + inside)]
  let steps := fans.map fun (f, _) => (run f).steps.toArray
  for q in [0:T.states] do
    let mut x := 0
    for h : i in [0:fans.size] do
      let (_, r, c, _) := fans[i]
      x := x + spread c (mix r.gap steps[i]![q]!)
    mine := mine.push (T.finish true x)
  for same in s.ins do
    let before := T.least (same.map fun (x, w) => T.early ⟨x, w, s.place, s.ahead⟩)
    let mut x := 0
    for (f, r, _, _) in fans do
      for l in f.lots do
        let y := match l.arcs with
          | [a] =>
            let limit := T.limit a
            (List.range r.behind.size).foldl (fun y k => y + T.Q.wins (before + r.behind[k]!) limit * r.gap[masses + k]!) 0
          | a :: b :: _ => T.Q.wins (before + T.late (T.joint a b)) (T.limit a) * r.gap[0]!
          | [] => 0
        x := x + spread [T.copies true l] y
    mine := mine.push (T.finish true x)
  -- the other reading
  let gap (f : Fan) := T.gaps[f.form]!
  let other (ts : Fan → List (Nat × Nat)) := T.finish false (sum fun f r _ c => spread c (mix r.own (ts f)))
  let mut rest := #[other fun _ => [(0, one)],
    other fun f => [(0, (gap f).alone), (2 + T.states + f.kin, one), ((gap f).start, (gap f).weight), (1, one)]]
  let steps := fans.map fun (f, _) => (gap f).steps.toArray
  for q in [0:2 * T.states] do
    let mut x := 0
    for h : i in [0:fans.size] do
      let (_, r, _, c) := fans[i]
      x := x + spread c (mix r.own steps[i]![q]!)
    rest := rest.push (T.finish false x)
  for k in [0:s.outs.length] do rest := rest.push (other fun f => if f.kout = k then [(0, one)] else [])
  let behind := T.behindOf s
  return { own := mine, gap := rest ++ T.ends s rest behind, behind
           ownLow := T.down (T.moved true (sum fun _ r c _ => spread c r.gapLow)) T.base
           gapLow := T.down (T.moved false (sum fun _ r _ c => spread c r.ownLow)) T.base }

/-- The rows in one number.  Those of the two kinds take turns. -/
def page (r : Rows) : Nat := packed (2 * T.block) r.own + packed (2 * T.block) r.gap <<< T.block
def low (r : Rows) : Nat := r.ownLow + r.gapLow <<< T.block

/-- The rows again. -/
def rowsFrom (s : Stop) (page low : Nat) : Rows := Id.run do
  let own := 2 + T.states + s.ins.length
  let gap := 2 + 2 * T.states + s.outs.length + s.tailCount
  let rows := unpacked T.block (2 * max own gap) page
  return { own := (Array.range own).map fun i => rows[2 * i]!, gap := (Array.range gap).map fun i => rows[2 * i + 1]!
           ownLow := low % 2 ^ T.block, gapLow := low >>> T.block, behind := T.behindOf s }

end Table
end LerProof.Load
