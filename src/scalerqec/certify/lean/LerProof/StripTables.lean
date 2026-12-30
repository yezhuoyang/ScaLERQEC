import LerProof.Balance
import LerProof.Blocks
import LerProof.Load
/-!
# The tables of a strip, computed

A lower end is a small file: the places and edges of a strip, and the ways through it with their weights.  All other numbers of the
certificate follow from these with sums, shifts and comparisons of whole numbers.  This file computes what belongs to the strip: `Sheet`,
the numbers of `Blocks`, and `Ruler`.  `WayTables` goes on with the ways.

These are ordinary programs.  Nothing is proved about them, and nothing has to be: the kernel compares the finished numbers.
-/
namespace LerProof.Load
open DecoderProof Grid

instance somePos : Inhabited Pos := ⟨⟨0, 0, 0⟩⟩
instance somePanel : Inhabited Panel := ⟨⟨0, 0, 0, 0⟩⟩
instance someTree {α : Type} : Inhabited (Tree α) := ⟨.leaf⟩

/-! ## Numbers with lanes -/

def upDiv (a b : Nat) : Nat := (a + b - 1) / b
def bitsIn (x : Nat) : Nat := if x = 0 then 0 else x.log2 + 1

/-- One number with `w` bits for each entry, the first entry in the lowest bits. -/
partial def packed (w : Nat) (a : Array Nat) (lo : Nat := 0) (hi : Nat := a.size) : Nat :=
  if hi ≤ lo then 0 else if hi = lo + 1 then a[lo]! else
    let mid := (lo + hi) / 2
    packed w a lo mid + packed w a mid hi <<< (w * (mid - lo))

/-- The entries again. -/
partial def unpacked (w n x : Nat) (out : Array Nat := #[]) : Array Nat :=
  if n = 0 then out else if n = 1 then out.push x else
    let half := n / 2
    unpacked w (n - half) (x >>> (w * half)) (unpacked w half (x % 2 ^ (w * half)) out)

def laneAt (w x i : Nat) : Nat := x >>> (w * i) % 2 ^ w

/-! ## The strip -/

/-- A strip.  The places are numbered in their order; then come the far side `n` and the near side `n + 1`.  The sideways edges come
first. -/
structure Strip where
  n : Nat
  top : Nat
  flats : Nat
  κ : Nat
  places : Array Pos
  ends : Array (Nat × Nat)
  price : Array Nat
  keys : Array Nat
  /-- The arcs that leave a place, by their heads. -/
  outs : Array (List Arc)
deriving Inhabited

namespace Strip
variable (S : Strip)

def level (x : Nat) : Nat := if x = S.n then S.top else (S.places[x]?.map (·.l)).getD 0
def rises (a : Arc) : Bool := S.flats ≤ a.edge
def starts : List Nat := (S.n + 1) :: List.range S.n

/-- The least number of sideways arcs from `x` to `y`. -/
def need (x y : Nat) : Nat :=
  if x = S.n + 1 || y = S.n then 0 else if h : x < S.places.size ∧ y < S.places.size then S.places[x].need S.places[y] else 1000000

/-- The order of the arcs that rise: first by the level, from both sides to the middle, then by the place. -/
def keyOf (places : Array Pos) (top flats e : Nat) (a b : Nat) : Nat :=
  if e < flats then 0 else
    let n := places.size
    let base := 4 * places.foldl (fun m p => max m (max p.a p.b)) 0 + 4
    let p := places[if a = n + 1 then b else a]!
    let q := places[if b = n then a else b]!
    let low := if a = n + 1 then 0 else p.l
    let layer := if 2 * low ≤ top - 1 then 2 * low else 2 * (top - 1 - low) + 1
    ((layer * base + p.a + q.a) * base) + p.b + q.b

def of (κ : Nat) (places : Array Pos) (edges : Array (Nat × Nat × Nat)) : Strip := Id.run do
  let n := places.size
  let top := places.foldl (fun m p => max m p.l) 0 + 1
  let level (x : Nat) := if x = n then top else (places[x]?.map (·.l)).getD 0
  let flats := (edges.filter fun (a, b, _) => level a = level b).size
  let mut outs : Array (Array Arc) := Array.replicate (n + 2) #[]
  for h : e in [0:edges.size] do
    let (a, b, _) := edges[e]
    outs := outs.modify a (·.push ⟨e, a, b⟩)
    if e < flats then outs := outs.modify b (·.push ⟨e, b, a⟩)
  return { n, top, flats, κ, places, ends := edges.map fun (a, b, _) => (a, b), price := edges.map (·.2.2),
           keys := edges.mapIdx fun e (a, b, _) => keyOf places top flats e a b,
           outs := outs.map fun l => (l.qsort fun x y => x.head < y.head).toList }

end Strip

/-! ## What all rivals between two places cost -/

/-- The numbers of `Blocks`. -/
structure Sums where
  shift : Nat
  deep : Nat
  thin : Nat
  wide : Nat
  lanes : Nat
  first : Array Nat
  size : Array Nat
  masks : Array Nat
  units : Array Nat
  sides : Array (List Arc)
  ups : Array (List Arc)
  under : Array Groups
  beside : Array Groups
  rest : Array (List Nat)
  low : Array Nat := #[]
  all : Array Nat := #[]
  empty : Array Nat := #[]
  last : Array Nat := #[]
  twice : Array Nat := #[]
  rising : Array Nat := #[]
deriving Inhabited

namespace Sums

/-- Each block moved by some lanes.  What leaves its block is dropped. -/
def move (T : Sums) (x s : Nat) : Nat := (x &&& T.masks[s]!) <<< (T.wide * s)

/-- The numbers of some places, each moved to the stop. -/
def gather (T : Sums) (F : Array Nat) (gs : Groups) (less : Nat := 0) : Nat :=
  gs.foldl (fun sum (lost, xs) => sum + T.move (xs.foldl (fun s x => s + F[x]!) 0) (lost - less)) 0

/-- The lists with two arcs or more. -/
def two (T : Sums) (y : Nat) : Nat := T.gather T.twice T.under[y]! + T.gather T.twice T.beside[y]!

/-- The sizes and the groups, without the sums. -/
def frame (S : Strip) : Sums := Id.run do
  let n := S.n
  let mut sides : Array (Array Arc) := Array.replicate (n + 1) #[]
  let mut ups := sides
  for l in S.outs do
    for a in l do
      if S.rises a then ups := ups.modify a.head (·.push a) else sides := sides.modify a.head (·.push a)
  let shift := 17 + bitsIn (2 ^ S.κ / S.price.foldl max 1)
  let rate (a : Arc) := S.price[a.edge]! >>> (S.κ - shift) + 1
  let mut first := Array.replicate (n + 2) 0
  let mut size := first
  let mut lanes := 0
  for x in S.starts do
    let s := 9 * (S.top - S.level x) + 13
    first := first.set! x lanes
    size := size.set! x s
    lanes := lanes + s + 1
  -- no sum is larger than the price of all lists together
  let mut most := 1
  let mut below := 1
  for l in [1:S.top + 1] do
    for into in [ups, sides] do
      let mut sum := 2 ^ S.κ
      for y in [0:n + 1] do
        if S.level y = l then for a in into[y]! do sum := sum + S.price[a.edge]!
      most := most * sum
      below := below * 2 ^ S.κ
  let deep := S.κ + bitsIn (most / below) + 1
  let weight := (List.range (n + 1)).foldl (fun m y =>
    max m (ups[y]!.foldl (fun s a => s + rate a) (sides[y]!.foldl (fun s a => s + rate a) 0))) 0
  let wide := deep + bitsIn (max (2 * weight) (n + 2))
  let mut mask := 0
  let mut units := Array.replicate (n + 2) 0
  for x in S.starts do
    mask := mask + (2 ^ (wide * size[x]!) - 1) <<< (wide * first[x]!)
    units := units.set! x (repeated wide (2 ^ S.κ) size[x]! <<< (wide * first[x]!))
  let count := 9 * S.top + 14
  let mut masks := #[mask]
  for _ in [1:count] do
    mask := mask &&& mask >>> wide
    masks := masks.push mask
  let mut under := #[]
  let mut beside := #[]
  let mut rest := #[]
  for y in [0:n + 1] do
    let mut a : Array (Array Nat) := Array.replicate count #[]
    let mut b := a
    let mut far := #[]
    for x in [0:n + 1] do
      let lost := 6 * S.need x y + 9 * (S.level y - S.level x)
      if count ≤ lost then far := far.push x
      else if S.level x < S.level y then a := a.modify lost (·.push x)
      else b := b.modify lost (·.push x)
    let some (l : Array (Array Nat)) : Groups :=
      (l.mapIdx fun lost xs => (lost, xs.toList)).toList.filter fun g => !g.2.isEmpty
    under := under.push (some a)
    beside := beside.push (some b)
    rest := rest.push far.toList
  return { shift, deep, thin := min deep (wide - shift - 1), wide, lanes, first, size, masks, units, under, beside, rest,
           sides := sides.map (·.toList), ups := ups.map (·.toList) }

/-- The sums, level by level. -/
def of (S : Strip) : Sums := Id.run do
  let mut T := frame S
  let n := S.n
  let near := n + 1
  let zero := Array.replicate (n + 2) 0
  let rate := S.price.map fun q => q >>> (S.κ - T.shift) + 1
  let push (F : Array Nat) (l : List Arc) := l.foldl (fun s a => s + rate[a.edge]! * F[a.tail]!) 0
  let ones := repeated T.wide 1 T.lanes
  let spare := (2 ^ T.shift - 1) * ones
  let whole := (2 ^ (T.wide - T.shift) - 1) * ones
  let up (x : Nat) := (x + spare) >>> T.shift &&& whole
  T := { T with low := zero, all := zero, last := zero, twice := zero, rising := zero, empty := zero.set! near T.units[near]! }
  for l in [1:S.top + 1] do
    let here := (List.range (n + 1)).filter fun y => S.level y = l
    for y in here do
      let empty := T.move (push T.empty T.ups[y]!) 1
      T := { T with rising := T.rising.set! y (up (push T.all T.ups[y]! + empty)) }
      let empty := T.gather T.units T.under[y]! + T.gather T.units T.beside[y]! + T.move T.units[near]! (9 * l)
      T := { T with empty := T.empty.set! y empty }
    for y in here do
      T := { T with low := T.low.set! y (T.gather T.rising T.beside[y]! + T.gather T.last T.under[y]! 1) }
    for y in here do
      let more := push T.low T.sides[y]! + T.move (push T.all T.ups[y]!) 1
      let empty := push T.empty T.sides[y]! + T.move (push T.empty T.ups[y]!) 2
      T := { T with twice := T.twice.set! y (up more), last := T.last.set! y (up (more + empty)) }
    for y in here do
      T := { T with all := T.all.set! y (T.gather T.last T.under[y]! + T.gather T.last T.beside[y]!) }
  return T

end Sums

/-! ## The limits for all windows of one form -/

/-- The numbers of points that an open window can have. -/
def points : List Nat := [32, 26, 25, 24, 18, 17, 16, 11, 10, 9, 8, 4, 3, 2, 1]
def cols : Nat := 54

structure Limits where
  wide : Nat
  /-- The largest sums of the windows of each form: `rowOf near far k rise`. -/
  rows : Array Nat
  panel : Panel
  /-- For each level the largest sums of its places, for one arc or more and for two or more. -/
  bars : Array Nat
deriving Inhabited

namespace Limits

def rowOf (near far : Bool) (k rise : Nat) : Nat := 8 * rise + 4 * (k - 1) + 2 * far.toNat + near.toNat

/-- The limit for `k` rivals or more in a window over so many levels with `i - 12` points or more. -/
def window (L : Limits) (near far : Bool) (k rise i : Nat) : Nat :=
  if k = 0 || 9 * rise + 13 < i then 0 else laneAt L.wide (L.rows[rowOf near far k rise]?.getD 0) (9 * rise + 13 - i)

def of (S : Strip) (T : Sums) : Limits := Id.run do
  let w := T.wide
  let count := 9 * S.top + 14
  let ones := repeated w 1 count
  let high := 2 ^ (w - 1) * ones
  let more (x y : Nat) := x + y - lanesMin w count high ones x y
  let mut rows := Array.replicate (8 * (S.top + 1)) 0
  for y in [0:S.n + 1] do
    for (k, x') in [(1, T.all[y]!), (2, T.two y)] do
      for x in S.starts do
        if S.level x ≤ S.level y then
          let block := x' >>> (w * T.first[x]!) % 2 ^ (w * T.size[x]!)
          rows := rows.modify (rowOf (x = S.n + 1) (y = S.n) k (S.level y - S.level x)) (more block)
  let L : Limits := { wide := w, rows, panel := ⟨0, 0, 0, 0⟩, bars := #[] }
  let mut table := #[]
  for k in [0:3] do
    for far in [false, true] do
      for i in [0:cols] do
        table := table.push ((List.range (S.top + 1)).foldl (fun m j => max m (upDiv (L.window false far k j i) (3 ^ j))) 0)
  let width := bitsIn (table.foldl max 0) + 1
  let mut bars := #[]
  for l in [0:S.top + 1] do
    for k in [1, 2] do
      let mut total := 0
      for x in S.starts do
        if S.level x ≤ l then
          let row := rows[rowOf (x = S.n + 1) (l = S.top) k (l - S.level x)]!
          total := total + (row % 2 ^ (w * T.size[x]!)) <<< (w * T.first[x]!)
      bars := bars.push total
  return { L with panel := ⟨width, 2, cols, packed width table⟩, bars }

end Limits

/-! ## The tables as the kernel reads them -/

/-- A tree with the entries of an array. -/
partial def treeFrom {α : Type} [Inhabited α] (a : Array α) (lo : Nat := 0) (hi : Nat := a.size) : Tree α :=
  if hi ≤ lo then .leaf else let i := (lo + hi) / 2; .node (treeFrom a lo i) i a[i]! (treeFrom a (i + 1) hi)

partial def arrayFrom {α : Type} (t : Tree α) (out : Array α := #[]) : Array α :=
  match t with
  | .leaf => out
  | .node l _ a r => arrayFrom r ((arrayFrom l out).push a)

def sheetOf (S : Strip) (L : Limits) : Sheet where
  n := S.n
  top := S.top
  m := S.ends.size
  flats := S.flats
  spots := packed 48 (S.places.map fun p => p.l + p.a <<< 16 + p.b <<< 32)
  outs := treeFrom S.outs
  pairs := packed 40 (S.ends.map fun (a, b) => a + b <<< 20)
  keys := packed 40 S.keys
  prices := packed (S.κ + 1) S.price
  odds := packed (S.κ + 1) (S.price.map fun q => upDiv (q <<< S.κ) (2 ^ S.κ - q))
  book := ⟨S.κ, L.wide, treeFrom L.rows, L.panel, 3, points⟩

/-- The ruler, with one row for each place. -/
def rulerOf (S : Strip) (sheet : Sheet) (fine : Nat) : Ruler × Array Nat × Array Nat :=
  let wide := 32
  let arcs : Array Arc := S.ends.mapIdx (fun e (a, b) => ⟨e, a, b⟩) ++ (S.ends.extract 0 S.flats).mapIdx fun e (a, b) => ⟨e, b, a⟩
  let tails := arcs.map fun a => S.places[a.tail]?.getD ⟨0, 0, 0⟩
  let heads := arcs.map fun a => S.places[a.head]?.getD ⟨S.top, 0, 0⟩
  let row (f : Arc → Nat) := packed wide (arcs.map f)
  let ones := repeated wide 1 arcs.size
  let Q : Ruler := {
    sheet, wide, ones, fine
    lifts := packed wide (arcs.mapIdx fun i _ => if S.flats ≤ i && i < S.ends.size then 1 else 0)
    keys := row fun a => S.keys[a.edge]!
    cost := row fun a => upDiv S.price[a.edge]! (2 ^ (S.κ - fine))
    tl := packed wide (tails.map (·.l)), ta := packed wide (tails.map (·.a)), tb := packed wide (tails.map (·.b))
    hl := packed wide (heads.map (·.l)), ha := packed wide (heads.map (·.a)), hb := packed wide (heads.map (·.b))
    froms := .leaf, tos := .leaf }
  (Q, S.places.map Q.fromRow ++ #[8 * ones, 0], S.places.map Q.toRow ++ #[0, 8 * ones])

end LerProof.Load
