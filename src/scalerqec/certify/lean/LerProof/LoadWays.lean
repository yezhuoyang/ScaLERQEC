import LerProof.Stored
import LerProof.WayTables
/-!
# A lower end from a small file

The file has the places and edges of a strip and the ways through it with their weights; its first lines say how it is written.  Four
commands make all definitions of the certificate from it, so that no file with the large numbers is needed:

* `strip_tables B "ways.txt"`: the strip `B.sheet`, what rivals cost, `B.blocks`, and `B.ruler`;
* `door_tables B "ways.txt"`: the doors, `B.route`, `B.forms`, and all else that the file has;
* `door_rows B 0 100`: the rows `B.page0`, …, `B.page99`.  Another file can go on with the next doors;
* `door_account B`: `B.account` and `B.balance`.

Nothing here is trusted.  The numbers are only data, and the kernel compares each of them with those that it follows from.
-/
namespace LerProof.Load
open DecoderProof Grid
open Lean Elab Command

/-- The content of a file. -/
structure Ways where
  strip : Strip
  num : Nat
  den : Nat
  mid : Nat
  base : Nat
  bits : Nat
  fine : Nat
  width : Nat
  doors : Array Doorway := #[]
  /-- Lines with finished values, for `addValue`.  A lower end for every decoder has its doors in this form. -/
  rest : Array String := #[]
deriving Inhabited

def words (line : String) : List String := (line.trimAscii.toString.splitOn " ").filter (· ≠ "")
def dotted (word : String) : List Nat := (word.splitOn ".").map hex
def place : List Nat → Option Pos
  | [l, a, b] => some ⟨l, a, b⟩
  | _ => none
def link : List Nat → Option (Nat × Nat × Nat)
  | [a, b, q] => some (a, b, q)
  | _ => none
def way (word : String) : Option Way := match (word.splitOn ":").map dotted with
  | [edges, [turn, lo, hi]] => some ⟨edges, turn, lo, hi⟩
  | _ => none

/-- Read a file. -/
def readWays (path : String) : IO Ways := do
  let bad {α : Type} (what : String) : IO α := throw <| IO.userError s!"{path}: {what}"
  let all := (← IO.FS.lines path).filter fun line => !(line.startsWith "#" || line.isEmpty)
  let (lines, rest) := (all.extract 4 all.size).partition fun line => line.startsWith "door " || line.startsWith "to "
  let #["strip" :: _ :: [κ], "places" :: places, "edges" :: edges, "lanes" :: sizes] := (all.extract 0 4).map words
    | bad "the first lines are strip, places, edges and lanes"
  let some places := places.mapM (place ∘ dotted) | bad "a place"
  let some edges := edges.mapM (link ∘ dotted) | bad "an edge"
  let [num, den, mid, base, bits, fine, width] := sizes.map hex | bad "the sizes of the lanes"
  let mut doors := #[]
  for line in lines do
    match words line with
    | ["door", door, exp] =>
      let [place, back, ahead, hold] := dotted door | bad "a door"
      doors := doors.push { place, back, ahead, hold, exp := hex exp }
    | "to" :: next :: kin :: kout :: runs =>
      let some ways := runs.mapM way | bad "a run"
      doors := doors.modify (doors.size - 1) fun d => { d with fans := d.fans.push (hex next, hex kin, hex kout, ways.toArray) }
    | _ => bad s!"the line {line}"
  return { strip := Strip.of (hex κ) places.toArray edges.toArray, num, den, mid, base, bits, fine, width, doors, rest }

/-- Define the numbers `stem0`, `stem1`, …, and return the tree of them. -/
def storeAll (base : Name) (stem : String) (a : Array Nat) : CommandElabM Expr := do
  for h : i in [0:a.size] do store (item base stem i) a[i]
  return named Nat base stem a.size

elab "strip_tables " name:ident path:str : command => atomically do
  let base := (← getCurrNamespace) ++ name.getId
  let W ← readWays path.getString
  let S := W.strip
  let T := Sums.of S
  let L := Limits.of S T
  let sheet := sheetOf S L
  store (base ++ `sheet) sheet
  let mut trees := #[]
  for (stem, a) in [("low", T.low), ("all", T.all), ("empty", T.empty), ("last", T.last), ("twice", T.twice), ("rising", T.rising),
      ("bars", L.bars)] do
    trees := trees.push (← storeAll base s!"rivals_{stem}" a)
  let masks ← storeAll base "rivals_masks" T.masks
  let units ← storeAll base "rivals_units" T.units
  define (base ++ `blocks) (mkConst ``Blocks) <| mkAppN (mkConst ``Blocks.mk) <| #[mkConst (base ++ `sheet), lit T.shift, lit T.deep,
    lit T.thin, lit T.lanes, lit (repeated T.wide 1 T.lanes), lit (packed 24 T.first), masks, units, put (treeFrom T.sides),
    put (treeFrom T.ups), put (treeFrom T.under), put (treeFrom T.beside), put (treeFrom T.rest)] ++ trees
  let (Q, froms, tos) := rulerOf S sheet W.fine
  let froms ← storeAll base "from" froms
  let tos ← storeAll base "to" tos
  define (base ++ `ruler) (mkConst ``Ruler) <| mkAppN (mkConst ``Ruler.mk) <| #[mkConst (base ++ `sheet)] ++
    (#[Q.wide, Q.ones, Q.lifts, Q.keys, Q.fine, Q.cost, Q.tl, Q.ta, Q.tb, Q.hl, Q.ha, Q.hb].map lit) ++ #[froms, tos]

elab "door_tables " name:ident path:str : command => atomically do
  let base := (← getCurrNamespace) ++ name.getId
  let W ← readWays path.getString
  let S := W.strip
  let sheet ← fetch Sheet (base ++ `sheet)
  let mut known := {}
  let (given, rest) := W.rest.partition (·.startsWith "stop")
  for line in given do known ← addValue base known line
  let (stops, teams, norms) ← if given.isEmpty then pure (stopsOf S W.doors) else
    pure (← (Array.range given.size).mapM fun i => fetch Stop (item base "stop" i), #[], #[])
  let L : Limits := { wide := sheet.book.wide, rows := arrayFrom sheet.book.rows, panel := sheet.book.C, bars := #[] }
  let (forms, last, stops) := formsOf S L W.fine stops
  if given.isEmpty then for h : i in [0:stops.size] do store (item base "stop" i) stops[i]
  for h : i in [0:teams.size] do store (item base "team" i) teams[i]
  let norms := norms.map fun (l : Array (Nat × Nat)) => someOf nat (l.map fun (z, v) => (z, lit v)) 0 l.size
  let tree := Stored.type (Tree Nat)
  define (base ++ `norms) (mkApp (mkConst ``Tree) tree) (treeOf tree norms 0 norms.size)
  define (base ++ `route) (mkConst ``Route) <| mkAppN (mkConst ``Route.mk) #[mkConst (base ++ `ruler), named Stop base "stop" stops.size,
    lit stops.size, named Team base "team" teams.size, lit teams.size, mkConst (base ++ `norms), lit W.num, lit W.den, lit W.mid,
    lit W.base, lit W.bits, lit (packed W.bits (lastsOf W.num W.den W.mid stops[0]!.exp))]
  store (base ++ `forms) forms
  store (base ++ `last) last
  store (base ++ `width) W.width
  for line in rest do known ← addValue base known line

/-- What the rows of the doors depend on, from the definitions. -/
def tableOf (base : Name) : CommandElabM Table := do
  let R ← fetch Route (base ++ `route)
  let F ← fetch Forms (base ++ `forms)
  let width ← fetch Nat (base ++ `width)
  let stops := arrayFrom R.stops
  return { Q := R.ruler, froms := arrayFrom R.ruler.froms, tos := arrayFrom R.ruler.tos, mid := R.mid, base := R.base, wide := R.wide,
           width, ones := repeated width 1 (2 * R.mid + 1), gaps := arrayFrom F.gaps, runs := arrayFrom F.runs, states := F.ops.length,
           last := ← fetch Nat (base ++ `last), stops, lasts := unpacked R.wide (2 * R.mid + 1) R.lasts }

elab "door_rows " name:ident lo:num hi:num : command => atomically do
  let base := (← getCurrNamespace) ++ name.getId
  let T ← tableOf base
  let hi := min hi.getNat T.stops.size
  -- the rows of a door are kept until the last door that leads to it
  let mut uses := Array.replicate T.stops.size 0
  for h : i in [0:T.stops.size] do
    for f in T.stops[i].fans do uses := uses.set! f.next i
  let mut known : Std.HashMap Nat Rows := {}
  let mut ended : Std.HashMap Nat (List Nat) := {}
  for i in [lo.getNat:hi] do
    let s := T.stops[i]!
    let mut next := #[]
    for f in s.fans do
      let j := f.next
      unless known.contains j do
        known := known.insert j (T.rowsFrom T.stops[j]! (← fetch Nat (item base "page" j)) (← fetch Nat (item base "low" j)))
        ended := ended.alter uses[j]! fun l => some (j :: l.getD [])
      next := next.push known[j]!
    let rows := if s.fans.isEmpty then T.far s else T.door s next
    store (item base "page" i) (T.page rows)
    store (item base "low" i) (T.low rows)
    known := known.insert i rows
    ended := ended.alter uses[i]! fun l => some (i :: l.getD [])
    for j in ended.getD i [] do known := known.erase j

elab "door_account " name:ident : command => atomically do
  let base := (← getCurrNamespace) ++ name.getId
  let R ← fetch Route (base ++ `route)
  define (base ++ `account) (mkConst ``Account) <| mkAppN (mkConst ``Account.mk) #[mkConst (base ++ `route), mkConst (base ++ `forms),
    put (← fetch Nat (base ++ `width)), lit R.wide, named Nat base "page" R.count, put (← fetch Nat (base ++ `last))]
  define (base ++ `balance) (mkConst ``Balance) <| mkAppN (mkConst ``Balance.mk) #[mkConst (base ++ `account),
    named Nat base "low" R.count, lit (R.count - 1)]

end LerProof.Load
