import LerProof.LoadCluster
import LerProof.SoundFloor
import LerProof.SoundAbove
import LerProof.SoundTies
/-!
# Loading classes of half logical operators

The command `cluster_halves name "file.cert" "halves.txt"` comes after `cluster_certificate name "circuit.stim" "file.cert"`
(or after `cluster_marks`, which does only what the floor needs).  It reads a sorted list of classes of patterns, has the
kernel check it piece by piece (`Halves.classesOk`), and proves

    theorem name.checked : Halves.Checked name.graph h win T 0 hi name.halves every cheapest pairs count
    theorem name.law : Independent name.circuit name.dets name.obs name.price
    theorem name.floor (D : Nat → Nat) : lo ≤ name.circuit.ler D
    theorem name.classes {D : Nat → Nat} (h : MinWeight name.graph D) : name.circuit.ler D ≤ hi
    theorem name.majority {D : Nat → Nat} (h : Majority name.graph D) : name.circuit.ler D ≤ hi'
    theorem name.interval {D : Nat → Nat} (h : MinWeight name.graph D) : lo ≤ name.circuit.ler D ∧ name.circuit.ler D ≤ hi
    theorem name.intervalMajority {D : Nat → Nat} (h : Majority name.graph D) :
        lo ≤ name.circuit.ler D ∧ name.circuit.ler D ≤ hi'

and `name.classesScaled`, `name.majorityScaled` for all weaker noise.  The law needs a circuit in which each noisy operation
has one fault (`lawOk`); without it there is no floor.  The bounds from above need the counts of `cluster_certificate`, an
even distance `2 * h`, and as many pairs of patterns in different groups of one class as the logical operators with `2 * h`
symptoms have halves; then the list is complete (`Graph.Classes.complete`).

## The file

All numbers are hexadecimal.  The first line is `h T n a b`: the patterns have `h` symptoms, there are `T` windows of `n`
symptoms each, and the symptoms in the windows have the probability `a / b`.  The second line has the window of each
symptom; a number from `T` on says that the symptom is in no window.  The third line is `x y`: every decoder fails at least
with the probability `x / y`.  The fourth line is empty, or it is `top x₁ y₁ xc yc xm ym`: logical operators with more than
`2 * h` and at most `top` symptoms are counted one by one, which gives the bound `x₁ / y₁` for them and all larger ones, and
the logical error rate is at most `xc / yc` for decoders that explain each syndrome with the fewest symptoms, and at most
`xm / ym` if they break ties by majority.  Three more numbers `top' xt yt` in this line, or alone in it, claim the union
bound that counts a tie once (`name.ties`, see `Ties`; also the command `cluster_ties name top' xt yt`).  Then there is a
line for each class, `g c₁ … c_g` and then the symptoms of all patterns: the class has `g` groups with `c₁ … c_g` patterns.
The classes are in the order of their syndromes, the groups of a class in the order of their observables, and the patterns of
a group in the order of their largest symptoms, then of the second largest, etc.  The symptoms of a pattern are in ascending
order.

## The other theorems and commands

If the fourth line claims it, and the circuit has the law, `cluster_halves` also proves the union bound that counts a tie
once: `theorem name.ties {D : Nat → Nat} (h : MinWeight name.graph D) : name.circuit.ler D ≤ xt / yt`.  The command
`cluster_ties name top' xt yt` proves the same without any list of classes.

A long list can be checked in several files, so that no run of Lean is long or needs much memory: one file has
`cluster_certificate` and `cluster_halves_begin name "file.cert" "halves.txt"`; `K` files import it, and file `k` has
`cluster_halves_part name "file.cert" "halves.txt" k K`, which checks the classes of part `k` (the parts have equally many
classes, and each begins where the one before ends: `name.pass.part{k}.done`); a last file imports them all, and there
`cluster_halves name "file.cert" "halves.txt"` joins the parts instead of reading the classes again.  The kernel checks that
each part begins at the syndrome at which the part before has ended.
-/
namespace LerProof.LoadHalves
open DecoderProof
open Load LoadCluster Lean Elab Command

/-- What the loader needs from the certificate of the graph: the numbers of detectors and of symptoms, and what each symptom
flips. -/
structure Marks where
  m : Nat
  own : Nat
  mark : Array Nat

/-- Read the first lines of a certificate for `cluster_certificate`. -/
def readMarks (path : String) : IO Marks := do
  let file ← IO.FS.Handle.mk path .read
  let [m, k, _, own, _, _, _, _] := nums (← file.getLine)
    | throw <| IO.userError "the first line of the certificate should have eight numbers"
  let mut mark := #[]
  for j in [0:own] do
    match readEdge m k j (nums (← file.getLine)) with
    | .ok g => mark := mark.push (g.dets ||| g.obs <<< m)
    | .error e => throw <| IO.userError e
  return { m, own, mark }

/-- The first three lines of the file with the classes. -/
structure Head where
  h : Nat
  T : Nat
  size : Nat
  a : Nat
  den : Nat
  win : Array Nat
  x : Nat
  y : Nat
  /-- the claims from above: `top x₁ y₁ xc yc xm ym`, or nothing -/
  above : List Nat

/-- The four numbers of a list of classes. -/
structure Tally where
  e : Nat := 0
  c : Nat := 0
  p : Nat := 0
  t : Nat := 0

def Tally.add (a b : Tally) : Tally := { e := a.e + b.e, c := a.c + b.c, p := a.p + b.p, t := a.t + b.t }

/-- The type of a list of classes of patterns. -/
def listType : Expr :=
  mkApp (mkConst ``List [0]) (mkApp (mkConst ``List [0]) (mkApp (mkConst ``List [0]) (mkApp (mkConst ``List [0]) nat)))

/-- The constants that the terms of the classes are made of. -/
structure Frame where
  names : LoadCluster.Names
  marks : Marks
  head : Head
  /-- a piece ends after so many patterns -/
  per : Nat
  G : Expr
  mark : Expr
  win : Expr
  /-- the types of bundles, patterns, groups and classes -/
  bundle : Expr
  pattern : Expr
  group : Expr
  cls : Expr
  /-- the mask of the lanes -/
  E : Expr
  /-- the prefix of the names of bundles and pieces: another one for each part of the classes -/
  own : Name
  /-- the classes with syndromes from `start` up to `stop` are checked -/
  start : Nat
  stop : Nat

/-- The classes of one piece, which lie in one window, with the syndrome of the first one. -/
structure Part where
  classes : Array Expr := #[]
  window : Nat := 0
  first : Nat := 0
  patterns : Nat := 0
  tally : Tally := {}
  line : Nat := 0

/-- What has been loaded: the bundles, the number of pieces, their four numbers, the list of all classes so far, the proof
that it has been checked, and where it ends. -/
structure Loaded where
  bundles : Std.HashMap Nat Expr := {}
  pieces : Nat := 0
  tally : Tally := {}
  all : Expr
  proof : Expr
  hi : Nat
  classes : Nat := 0
  /-- milliseconds for the bundles, for the definitions of the pieces, for their checks, and for joining them -/
  times : Array Nat := #[0, 0, 0, 0]

def Frame.n (S : Frame) : Expr := lit S.marks.own
def Frame.T (S : Frame) : Expr := lit S.head.T

/-- The bundle of the symptoms `F`, as a constant that is defined when it is needed first. -/
def bundleOf (S : Frame) (F : List Nat) (P : Loaded) : CommandElabM (Expr × Loaded) := do
  let n := S.marks.own
  let code := F.foldl (fun x i => x * (n + 1) + i + 1) 0
  if let some b := P.bundles[code]? then return (b, P)
  let x := F.foldl (fun x i => x ^^^ S.marks.mark[i]!) 0
  let y := F.foldl (fun y i => y + 1 <<< (4 * i) + 1 <<< (4 * (n + S.head.win[i]!)) + 1 <<< (4 * (n + S.head.T))) 0
  let name := S.own ++ Name.mkSimple ("b" ++ "_".intercalate (F.map toString))
  let start ← IO.monoMsNow
  let b ← introduce name S.bundle (mkAppN (mkConst ``Halves.Bundle.mk)
    #[S.mark, S.win, S.n, S.T, natList F, lit x, lit y, yes, refl nat (lit x), refl nat (lit y)])
  return (b, { P with bundles := P.bundles.insert code b, times := P.times.modify 0 (· + ((← IO.monoMsNow) - start)) })

/-- The bundles of a pattern: pairs of symptoms, and a single one at the end if their number is odd. -/
def patternOf (S : Frame) (F : List Nat) (P : Loaded) : CommandElabM (Expr × Loaded) := do
  let mut P := P
  let mut out := #[]
  let mut rest := F
  while !rest.isEmpty do
    let (b, P') ← bundleOf S (rest.take 2) P
    P := P'
    out := out.push b
    rest := rest.drop 2
  return (listOf S.bundle out.toList, P)

/-- Read the line of a class.  Returns its term, its syndrome, its window, and the numbers that it adds. -/
def classOf (S : Frame) (line : Nat) (l : Array Nat) (P : Loaded) : CommandElabM (Expr × Nat × Nat × Tally × Loaded) := do
  let h := S.head.h
  let g := l[0]!
  let sizes := l.extract 1 (g + 1)
  let total := sizes.foldl (· + ·) 0
  unless 0 < g && l.size = 1 + g + h * total do throwError "line {line} of the classes has a wrong length"
  unless (l.extract (1 + g) l.size).all (· < S.marks.own) do throwError "line {line} has a symptom that does not exist"
  let mut P := P
  let mut pos := 1 + g
  let mut groups := #[]
  let mut syndrome := 0
  for c in sizes do
    let mut patterns := #[]
    let mut key := 0
    for _ in [0:c] do
      let F := (l.extract pos (pos + h)).toList
      key := F.foldl (fun x i => x ^^^ S.marks.mark[i]!) 0
      let (p, P') ← patternOf S F P
      P := P'
      patterns := patterns.push p
      pos := pos + h
    syndrome := key % 2 ^ S.marks.m
    groups := groups.push (mkApp3 (mkConst ``Halves.Group.mk) S.bundle (lit key) (listOf S.pattern patterns.toList))
  let tally : Tally := { e := total - sizes.foldl max 0, c := total - sizes.foldl min total
                         p := total * total - sizes.foldl (fun s c => s + c * c) 0, t := total }
  let cl := mkApp3 (mkConst ``Halves.Class.mk) S.bundle (lit syndrome) (listOf S.group groups.toList)
  return (cl, syndrome, S.head.win[l[1 + g]!]!, tally, P)

/-- The kernel checks the numbers of the window `w`, when it is needed first. -/
def windowOf (S : Frame) (w : Nat) : CommandElabM (Array Expr × Expr) := do
  let (h, T, n, m) := (S.head.h, S.head.T, S.marks.own, S.marks.m)
  let numbers := #[lit (2 ^ m), S.E, lit (4 * n), lit (h <<< (4 * w) + h <<< (4 * T))]
  let name := item S.own "window" w
  unless (← getEnv).contains name do
    check name (mkAppN (mkConst ``Halves.constsOk) (#[lit h, lit m, S.n, S.T, lit w] ++ numbers))
      s!"the window {w} does not exist, or patterns have more than 15 symptoms"
  return (numbers, mkConst name)

/-- Define a piece, have the kernel check it, and add it to what has been loaded.  The piece ends before the syndrome `hi`.
-/
def flush (S : Frame) (piece : Part) (hi : Nat) (P : Loaded) : CommandElabM Loaded := do
  let sub := S.own
  let j := P.pieces
  let (numbers, consts) ← windowOf S piece.window
  let lo := P.hi
  let t := piece.tally
  let four := #[t.e, t.c, t.p, t.t].map lit
  let t₀ ← IO.monoMsNow
  let list ← introduce (item sub "half" j) (mkApp (mkConst ``List [0]) S.cls) (listOf S.cls piece.classes.toList)
  let t₁ ← IO.monoMsNow
  let ok := item sub "halfOk" j
  check ok (mkAppN (mkConst ``Halves.classesOk) (#[S.mark, S.win, S.n, S.T] ++ numbers ++ #[lit hi] ++ four
      ++ #[list, lit lo, lit 0, lit 0, lit 0, lit 0]))
    s!"the classes in the lines {piece.line} to {piece.line + piece.classes.size - 1} are wrong"
  let t₂ ← IO.monoMsNow
  let (h, T) := (lit S.head.h, S.T)
  let checked := mkAppN (mkConst ``Halves.Checked.piece) (#[S.G, S.mark, S.win, h, lit S.marks.m, S.n, T, lit piece.window]
    ++ numbers ++ #[lit lo, lit hi] ++ four ++ #[list, S.names.own `markedOwn, consts, mkConst ok])
  let type := listType
  let meaning := mkAppN (mkConst ``Halves.meaning) #[S.mark, S.win, S.n, S.T, list]
  let joined := mkAppN (mkConst ``HAppend.hAppend [0, 0, 0]) #[type, type, type,
    mkApp2 (mkConst ``instHAppendOfAppend [0]) type (mkApp (mkConst ``List.instAppend [0]) type.appArg!), P.all, meaning]
  let all ← introduce (item sub "halves" j) type joined
  let sum := P.tally.add t
  let before := #[P.tally.e, P.tally.c, P.tally.p, P.tally.t].map lit
  let after := #[sum.e, sum.c, sum.p, sum.t].map lit
  let name := item sub "upto" j
  prove name (mkAppN (mkConst ``Halves.Checked) (#[S.G, h, S.win, T, lit S.start, lit hi, all] ++ after))
    (mkAppN (mkConst ``Halves.Checked.append) (#[S.G, h, S.win, T, lit S.start, lit lo, lit hi, P.all,
        meaning] ++ before ++ four
      ++ #[P.proof, checked]))
  let t₃ ← IO.monoMsNow
  let times := #[P.times[0]!, P.times[1]! + (t₁ - t₀), P.times[2]! + (t₂ - t₁), P.times[3]! + (t₃ - t₂)]
  return { P with pieces := j + 1, tally := sum, all, proof := mkConst name, hi, classes :=
      P.classes + piece.classes.size, times }

/-- Read the head of the file. -/
def readHead (file : IO.FS.Handle) (own : Nat) : IO Head := do
  let [h, T, size, a, den] := nums (← file.getLine) | throw <| IO.userError "the first line should have five numbers"
  let win := numbers (← file.getLine)
  unless win.size = own do throw <| IO.userError s!"the second line should have the windows of {own} symptoms"
  let [x, y] := nums (← file.getLine) | throw <| IO.userError "the third line should have two numbers"
  let above := nums (← file.getLine)
  if h = 0 || h > 15 then throw <| IO.userError s!"patterns of {h} symptoms, and between 1 and 15 are possible"
  if T = 0 then throw <| IO.userError "there is no window"
  unless [0, 3, 7, 10].contains above.length do
    throw <| IO.userError "the fourth line should have no numbers, or three, seven or ten"
  return { h, T, size, a, den, win, x, y, above }

/-- The syndrome of the class in a line, from its first pattern. -/
def syndromeOf (S : Frame) (line : Nat) (l : Array Nat) : CommandElabM Nat := do
  let g := l[0]!
  unless 1 + g + S.head.h ≤ l.size && (l.extract (1 + g) (1 + g + S.head.h)).all (· < S.marks.own) do
    throwError "line {line} of the classes has a wrong length, or a symptom that does not exist"
  return (l.extract (1 + g) (1 + g + S.head.h)).foldl (fun x i => x ^^^ S.marks.mark[i]!) 0 % 2 ^ S.marks.m

/-- Nothing has been loaded yet. -/
def Frame.nothing (S : Frame) : Loaded :=
  { all := nil listType.appArg!, hi := S.start
    proof := mkAppN (mkConst ``Halves.Checked.nil) #[S.G, lit S.head.h, S.win, S.T, lit S.start] }

/-- A line with a number. -/
def written (text : String) : Bool := text.any fun (c : Char) => c.toNat > 32

/-- Load the classes, piece by piece, or with `part = (first, last)` only those with the numbers from `first` up to `last`.
Returns what has been loaded.  A part of the classes ends with a piece that reaches the end of the range of syndromes of the
frame, also if it is empty. -/
def loadClasses (S : Frame) (file : IO.FS.Handle) (part : Option (Nat × Nat) := none) : CommandElabM Loaded := do
  let mut P := S.nothing
  let mut piece : Part := {}
  let mut line := 4
  let mut index := 0
  let mut last : Option Nat := none
  repeat
    let text ← file.getLine
    if text.isEmpty then break
    line := line + 1
    unless written text do continue
    index := index + 1
    if let some (first, stop) := part then
      if index ≤ first then continue
      if stop < index then break
    let l := numbers text
    let (cl, syndrome, window, tally, P') ← classOf S line l P
    P := P'
    if last.any (syndrome ≤ ·) then throwError "the classes are not in the order of their syndromes, see line {line}"
    last := some syndrome
    if !piece.classes.isEmpty && (window ≠ piece.window || piece.patterns ≥ S.per) then
      P ← flush S piece syndrome P
      piece := {}
    if piece.classes.isEmpty then piece := { piece with window, first := syndrome, line }
    piece := { piece with classes := piece.classes.push cl, patterns := piece.patterns + tally.t,
                          tally := piece.tally.add tally }
  if !piece.classes.isEmpty || part.isSome then P ← flush S piece S.stop P
  return P

/-- Read the certificate of the graph and the head of the file with the classes, and define the windows, if this has not
been done.  With `part = k` the frame is for the part `k` of the classes, which has names of its own. -/
def frameOf (name : TSyntax `ident) (cert : StrLit) (file : IO.FS.Handle) (per : Nat) (part : Option Nat := none) :
    CommandElabM Frame := do
  let names : LoadCluster.Names := { base := (← getCurrNamespace) ++ name.getId }
  unless (← getEnv).contains (names.sub ++ `markedOwn) do
    throwErrorAt name "{name.getId} has no graph yet: use cluster_certificate or cluster_marks first"
  let marks ← readMarks cert.getString
  let head ← readHead file marks.own
  unless (← getEnv).contains (names.sub ++ `lanes) do
    define (names.sub ++ `windows) (mkConst ``Symmetry.Index) (indexExpr head.win 0 head.win.size)
    let _ ← defineFun (names.sub ++ `win) (mkApp (mkConst ``Symmetry.Index.get) (names.own `windows))
    define (names.sub ++ `lanes) nat (lit (repeated 4 14 marks.own))
  let (win, E) := (names.own `win, names.own `lanes)
  let mark := names.own `mark
  let bundle := mkApp4 (mkConst ``Halves.Bundle) mark win (lit marks.own) (lit head.T)
  let list := mkApp (mkConst ``List [0])
  let own := match part with
    | some k => item names.sub "part" k
    | none => names.sub
  let (start, stop) := (0, 2 ^ marks.m)
  return { names, marks, head, per, G := names.top `graph, mark, win, bundle, pattern := list bundle
           group := mkApp (mkConst ``Halves.Group) bundle, cls := mkApp (mkConst ``Halves.Class) bundle, E,
               own, start, stop }

/-- The part `k` of `K` parts: the syndromes at which it begins and ends, and the numbers of its first class and of the
first class after it.  Each part has the same number of classes; the first one begins at the syndrome zero, and each other
one at the syndrome of its first class. -/
def rangeOf (S : Frame) (path : String) (k K : Nat) : CommandElabM ((Nat × Nat) × (Nat × Nat)) := do
  let file ← IO.FS.Handle.mk path .read
  for _ in [0:4] do let _ ← file.getLine
  let mut N := 0
  repeat
    let text ← file.getLine
    if text.isEmpty then break
    if written text then N := N + 1
  let (first, last) := (k * N / K, (k + 1) * N / K)
  let file ← IO.FS.Handle.mk path .read
  for _ in [0:4] do let _ ← file.getLine
  let mut index := 0
  let mut line := 4
  let mut start := 0
  let mut stop := 2 ^ S.marks.m
  repeat
    let text ← file.getLine
    if text.isEmpty then break
    line := line + 1
    unless written text do continue
    if index = first && 0 < first then start ← syndromeOf S line (numbers text)
    if index = last then
      stop ← syndromeOf S line (numbers text)
      break
    index := index + 1
  return ((start, stop), (first, last))

/-- What a part of the classes leaves for `cluster_halves`: the theorem `done` about its list, and the number of its classes
and pieces. -/
def finishPart (S : Frame) (P : Loaded) : CommandElabM Unit := do
  let t := P.tally
  prove (S.own ++ `done) (mkAppN (mkConst ``Halves.Checked) (#[S.G, lit S.head.h, S.win, S.T, lit S.start, lit P.hi, P.all]
    ++ #[t.e, t.c, t.p, t.t].map lit)) P.proof
  define (S.own ++ `classes) nat (lit P.classes)
  define (S.own ++ `pieces) nat (lit P.pieces)

/-- The value of a constant that is defined as a number. -/
def valueOf (name : Name) : CommandElabM Nat := do
  let some (.defnInfo d) := (← getEnv).find? name | throwError "{name} is not defined"
  let some n := d.value.nat? <|> d.value.rawNatLit? | throwError "{name} is no number"
  return n

/-- Join the parts of the classes that have been checked in other files: the parts `0`, `1`, ... as far as they are there.
-/
def joinParts (S : Frame) : CommandElabM Loaded := do
  let mut P := S.nothing
  let mut k := 0
  let (h, T) := (lit S.head.h, S.T)
  repeat
    let part := item S.names.sub "part" k
    let some done := (← getEnv).find? (part ++ `done) | break
    let args := done.type.getAppArgs
    let some numbers := (#[4, 5, 7, 8, 9, 10].mapM fun i => args[i]?.bind fun e => e.nat? <|> e.rawNatLit?)
      | throwError "the statement of part {k} was not understood"
    let (lo, hi, t) := (numbers[0]!, numbers[1]!, ({ e := numbers[2]!, c := numbers[3]!, p := numbers[4]!, t :=
        numbers[5]! } : Tally))
    unless lo = P.hi do throwError "part {k} of the classes begins at another syndrome than the part before it ends"
    let list := args[6]!
    let joined := mkAppN (mkConst ``HAppend.hAppend [0, 0, 0]) #[listType, listType, listType,
      mkApp2 (mkConst ``instHAppendOfAppend [0]) listType (mkApp (mkConst ``List.instAppend [0])
          listType.appArg!), P.all, list]
    let all ← introduce (item S.names.sub "joined" k) listType joined
    let sum := P.tally.add t
    let name := item S.names.sub "through" k
    prove name (mkAppN (mkConst ``Halves.Checked) (#[S.G, h, S.win, T, lit 0, lit hi, all] ++ #[sum.e, sum.c, sum.p,
        sum.t].map lit))
      (mkAppN (mkConst ``Halves.Checked.append) (#[S.G, h, S.win, T, lit 0, lit lo, lit hi, P.all, list]
        ++ #[P.tally.e, P.tally.c, P.tally.p, P.tally.t].map lit ++ #[t.e, t.c, t.p, t.t].map lit ++ #[P.proof,
            mkConst (part ++ `done)]))
    P := { P with pieces := P.pieces + (← valueOf (part ++ `pieces)), tally := sum, all, proof := mkConst name, hi
                  classes := P.classes + (← valueOf (part ++ `classes)) }
    k := k + 1
  return P

/-- A number in a statement. -/
def numberIn (e : Expr) : Option Nat := e.nat? <|> e.rawNatLit?

/-- Prove that the symptoms of the circuit are independent, if this has not been done yet.  It needs a circuit in which each
noisy operation has one fault. -/
def ensureLaw (names : LoadCluster.Names) : CommandElabM Bool := do
  let sub := names.sub
  let id (a : Name) := mkIdent (`_root_ ++ names.base ++ a)
  let of (a : Name) := mkIdent (`_root_ ++ sub ++ a)
  if (← getEnv).contains (names.base ++ `law) then return true
  unless (← getEnv).contains (sub ++ `stretches) do return false
  let lawful ← try
      check (sub ++ `lawful) (mkApp2 (mkConst ``lawOk) (mkApp (mkConst ``Circuit.ops) (names.top `circuit))
        (names.top `symptoms)) "a noisy operation has several faults"
      pure true
    catch _ => pure false
  unless lawful do return false
  elabCommand <| ← `(/-- The symptoms of the circuit are independent. -/
    theorem $(id `law) : Independent $(id `circuit) $(id `dets) $(id `obs) $(id `price) :=
      Sweep.independent $(of `read) $(of `rows) $(of `accounts) $(of `stretches) $(of `lawful))
  return true

/-- Prove the union bound that counts a tie once, if the symptoms are independent and the logical operators have been
counted.  Logical operators with at most `top` symptoms are counted one by one. -/
def loadTies (names : LoadCluster.Names) (top x y : Nat) : CommandElabM String := do
  let sub := names.sub
  let id (a : Name) := mkIdent (`_root_ ++ names.base ++ a)
  let of (a : Name) := mkIdent (`_root_ ++ sub ++ a)
  let num (n : Nat) := Syntax.mkNatLit n
  let some counted := (← getEnv).find? (sub ++ `counted)
    | return "the logical operators have not been counted, so there is no bound with ties"
  let args := counted.type.getAppArgs
  let (some a, some s) := (args[4]?.bind numberIn, args[5]?.bind numberIn)
    | throwError "the statements of the certificate of the graph were not understood"
  unless ← ensureLaw names do return "no bound with ties, since a noisy operation of the circuit has several faults"
  let whole ← liftTermElabM do Meta.whnf (mkApp (mkConst ``Circuit.den) (names.top `circuit))
  let some den := numberIn whole | throwError "the denominator of the circuit was not found"
  check (sub ++ `tiesOk) (mkAppN (mkConst ``Halves.tiesOk) #[lit a, lit den, lit s, lit top,
      names.top `number, lit x, lit y])
    s!"the bound {x}/{y} with ties is too small"
  let D := mkIdent `D
  elabCommand <| ← `(/-- Upper bound for every decoder that explains each syndrome with the fewest symptoms, where half of a
    logical operator counts once and not twice.  This needs independent symptoms. -/
    theorem $(id `ties) {$D : Nat → Nat} (h : MinWeight $(id `graph) $D) :
        Circuit.ler $(id `circuit) $D ≤ ($(num x) : Rat) / $(num y) :=
      Halves.ties_of_counted (den := $(num den)) (top := $(num top)) $(of `counted) $(id `law) h $(of `tiesOk))
  return s!"at most {x}/{y} with the fewest symptoms if a tie counts once"

/-- State what has been checked, and prove the floor if the circuit has independent symptoms.  Returns a message, and whether
there is a floor. -/
def loadFloor (S : Frame) (P : Loaded) : CommandElabM (String × Bool) := do
  let sub := S.names.sub
  let H := S.head
  let id (a : Name) := mkIdent (`_root_ ++ S.names.base ++ a)
  let of (a : Name) := mkIdent (`_root_ ++ sub ++ a)
  let num (n : Nat) := Syntax.mkNatLit n
  define (S.names.base ++ `halves) listType P.all
  let t := P.tally
  prove (S.names.base ++ `checked) (mkAppN (mkConst ``Halves.Checked) (#[S.G, lit H.h, S.win, S.T, lit 0, lit P.hi,
    S.names.top `halves] ++ #[t.e, t.c, t.p, t.t].map lit)) P.proof
  let sizes := s!"{P.classes} classes with {t.t} patterns of {H.h} symptoms in {P.pieces} pieces: every decoder is {""
    }wrong on {t.e} of them, a cheapest one on at most {t.c}; {t.p} pairs"
  unless (← getEnv).contains (sub ++ `stretches) do return (s!"{sizes}; no circuit, so no floor", false)
  unless ← ensureLaw S.names do
    return (s!"{sizes}; no floor, since a noisy operation of the circuit has several faults", false)
  let whole ← liftTermElabM do Meta.whnf (mkApp (mkConst ``Circuit.den) (S.names.top `circuit))
  let some den := whole.rawNatLit? <|> whole.nat? | throwError "the denominator of the circuit was not found"
  unless H.a * den % H.den = 0 do
    return (s!"{sizes}; no floor, since {H.a}/{H.den} is no multiple of 1/{den}, the unit of the probabilities of the {""
      }circuit", false)
  let a := H.a * den / H.den
  check (sub ++ `uniform) (mkApp5 (mkConst ``Halves.uniformOk) S.win S.T (lit a) (S.names.top `symptoms) (lit 0))
    s!"a symptom in a window has another probability than {H.a}/{H.den}"
  check (sub ++ `sizes) (mkApp4 (mkConst ``Halves.sizesOk) S.win S.n S.T (lit H.size))
    s!"a window has another number of symptoms than {H.size}"
  check (sub ++ `floorOk) (mkAppN (mkConst ``Halves.floorOk) (#[a, den, H.h, H.size, H.T, t.e, t.t, H.x, H.y].map lit))
    s!"the floor {H.x}/{H.y} is too large"
  let lo ← `(($(num H.x) : Rat) / $(num H.y))
  elabCommand <| ← `(/-- Lower bound for every decoder. -/
    theorem $(id `floor) ($(mkIdent `D) : Nat → Nat) : $lo ≤ Circuit.ler $(id `circuit) $(mkIdent `D) :=
      Halves.Checked.floor (S := $(id `symptoms)) (den := $(num den)) $(id `law) rfl $(id `same) $(id `checked)
        $(of `uniform) $(of `lengthOwn) $(of `sizes) $(of `floorOk) $(mkIdent `D))
  return (s!"logical error rate at least {H.x}/{H.y} for every decoder; {sizes}", true)

/-- Prove the upper bounds from the classes, if the logical operators of the graph have been counted and the file has the
claims.  With a floor, the two ends are also stated together. -/
def loadAbove (S : Frame) (P : Loaded) (floor : Bool) : CommandElabM String := do
  let sub := S.names.sub
  let H := S.head
  let [top, x₁, y₁, xc, yc, xm, ym] := (if H.above.length < 7 then [] else H.above.take 7)
    | return "no claims from the classes from above"
  let env ← getEnv
  let (some counted, some distance) := (env.find? (sub ++ `counted), env.find? (S.names.base ++ `distance))
    | return "the logical operators have not been counted, so there are no bounds from above"
  let args := counted.type.getAppArgs
  let (some a, some s, some d) := (args[4]?.bind numberIn, args[5]?.bind numberIn,
      distance.type.bindingBody!.bindingBody!.getAppArgs[2]?.bind numberIn)
    | throwError "the statements of the certificate of the graph were not understood"
  unless d = 2 * H.h do
    return s!"the logical operators have at least {d} symptoms and not {2 * H.h}, so there are no bounds from above"
  let whole ← liftTermElabM do Meta.whnf (mkApp (mkConst ``Circuit.den) (S.names.top `circuit))
  let some den := numberIn whole | throwError "the denominator of the circuit was not found"
  let t := P.tally
  let number := S.names.top `number
  let double := mkApp2 (mkConst ``Nat.mul) (lit 2) (lit H.h)
  check (sub ++ `allPairs) (mkApp2 (mkConst ``Nat.beq) (lit t.p) (mkApp2 (mkConst ``Nat.mul) (mkApp number double)
      (mkApp2 (mkConst ``binomial) double (lit H.h))))
    s!"the classes do not have as many pairs as the logical operators with {d} symptoms have halves"
  check (sub ++ `tail) (mkAppN (mkConst ``unionOk) #[lit a, lit den, lit s, lit top,
      mkApp2 (mkConst ``Halves.larger) (lit H.h) number, lit x₁, lit y₁])
    s!"the bound {x₁}/{y₁} for the larger logical operators is too small"
  check (sub ++ `aboveFewest) (mkAppN (mkConst ``Halves.aboveOk) (#[t.c, t.t, a, den, s, H.h, x₁, y₁, xc, yc].map lit))
    s!"the bound {xc}/{yc} is too small"
  check (sub ++ `aboveMajority) (mkAppN (mkConst ``Halves.aboveOk) (#[t.e, t.t, a, den, s, H.h, x₁, y₁, xm, ym].map lit))
    s!"the bound {xm}/{ym} for ties by majority is too small"
  let id (a : Name) := mkIdent (`_root_ ++ S.names.base ++ a)
  let of (a : Name) := mkIdent (`_root_ ++ sub ++ a)
  let num (n : Nat) := Syntax.mkNatLit n
  let D := mkIdent `D
  let hic ← `(($(num xc) : Rat) / $(num yc))
  let him ← `(($(num xm) : Rat) / $(num ym))
  let lo ← `(($(num H.x) : Rat) / $(num H.y))
  elabCommand <| ← `(/-- Upper bound for every decoder that explains each syndrome with the fewest symptoms, from the
    classes of the halves of the smallest logical operators. -/
    theorem $(id `classes) {$D : Nat → Nat} (h : MinWeight $(id `graph) $D) : Circuit.ler $(id `circuit) $D ≤ $hic :=
      Halves.Checked.own (top := $(num top)) $(id `checked) $(of `counted) @$(id `distance) rfl $(of `allPairs)
        $(id `noise) h $(of `tail) $(of `aboveFewest))
  elabCommand <| ← `(/-- Upper bound for every decoder that breaks ties by majority. -/
    theorem $(id `majority) {$D : Nat → Nat} (h : Majority $(id `graph) $D) : Circuit.ler $(id `circuit) $D ≤ $him :=
      Halves.Checked.ownMajority (top := $(num top)) $(id `checked) $(of `counted) @$(id `distance) rfl $(of `allPairs)
        $(id `noise) h $(of `tail) $(of `aboveMajority))
  elabCommand <| ← `(/-- How the upper bound from the classes depends on the strength of the noise. -/
    theorem $(id `classesScaled) {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {$D : Nat → Nat} (h : MinWeight $(id `graph) $D)
        {$(mkIdent `C) : Circuit} (weak : Circuit.Below $(mkIdent `C) r $(id `circuit)) (top : Nat) :
        Circuit.ler $(mkIdent `C) $D ≤ Halves.classBound (r * (($(num a) : Nat) / ($(num den) : Nat)))
          (r * (($(num s) : Nat) / ($(num den) : Nat))) $(num H.h) $(num t.c) $(num t.t) top $(id `number) :=
      Halves.Checked.scaled $(id `checked) $(of `counted) @$(id `distance) rfl $(of `allPairs) h₀ ($(id `weaker) h₀ h₁ weak)
        h top)
  elabCommand <| ← `(/-- The same for ties by majority. -/
    theorem $(id `majorityScaled) {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {$D : Nat → Nat} (h : Majority $(id `graph) $D)
        {$(mkIdent `C) : Circuit} (weak : Circuit.Below $(mkIdent `C) r $(id `circuit)) (top : Nat) :
        Circuit.ler $(mkIdent `C) $D ≤ Halves.classBound (r * (($(num a) : Nat) / ($(num den) : Nat)))
          (r * (($(num s) : Nat) / ($(num den) : Nat))) $(num H.h) $(num t.e) $(num t.t) top $(id `number) :=
      Halves.Checked.scaledMajority $(id `checked) $(of `counted) @$(id `distance) rfl $(of `allPairs) h₀
        ($(id `weaker) h₀ h₁ weak) h top)
  if floor then
    elabCommand <| ← `(/-- The logical error rate of every decoder that explains each syndrome with the fewest symptoms. -/
      theorem $(id `interval) {$D : Nat → Nat} (h : MinWeight $(id `graph) $D) :
          $lo ≤ Circuit.ler $(id `circuit) $D ∧ Circuit.ler $(id `circuit) $D ≤ $hic := ⟨$(id `floor) $D, $(id `classes) h⟩)
    elabCommand <| ← `(/-- The logical error rate of every decoder that breaks ties by majority. -/
      theorem $(id `intervalMajority) {$D : Nat → Nat} (h : Majority $(id `graph) $D) :
          $lo ≤ Circuit.ler $(id `circuit) $D ∧ Circuit.ler $(id `circuit) $D ≤ $him :=
        ⟨$(id `floor) $D, $(id `majority) h⟩)
  return s!"at most {xc}/{yc} with the fewest symptoms, at most {xm}/{ym} with ties by majority"

/-- The graph and the circuit of a certificate for `cluster_certificate`, without the searches: this is all that the floor
of `cluster_halves` needs. -/
elab "cluster_marks " name:ident stim:str path:str : command => atomically do
  withCertificate name path fun S step => do
    let _ ← step "circuit" do loadGraph S; loadCircuit S stim path
    step "marks" (loadMarks S)
    return sizeOf S.file

/-- After `cluster_certificate`: the union bound that counts a tie once, `name.ties`, where logical operators with at most
`top` symptoms are counted one by one and the bound is `x / y`.  It needs a circuit with independent symptoms. -/
elab "cluster_ties " name:ident top:num x:num y:num : command => atomically do
  let result ← loadTies ⟨name.getId⟩ top.getNat x.getNat y.getNat
  if (← get).messages.hasErrors then throwErrorAt name "the claim does not follow from the checks"
  unless (← getEnv).contains (name.getId ++ `ties) do throwErrorAt name "{result}"
  logInfo m!"{result}"

/-- Before `cluster_halves_part`: define the windows of the file with the classes, which all parts share. -/
elab "cluster_halves_begin " name:ident cert:str path:str : command => atomically do
  let file ← IO.FS.Handle.mk path.getString .read
  let _ ← try frameOf name cert file 0 catch err => throwErrorAt path "{← firstLine err}"

/-- Check the part `k` of `K` parts of the classes, which all have the same number of classes.
Each part can be checked in a file of its own that imports the file with `cluster_certificate` and `cluster_halves_begin`.
A file that imports all parts joins them with `cluster_halves`.  The optional number says after how many patterns a piece
ends.
-/
elab "cluster_halves_part " name:ident cert:str path:str k:num K:num per:(num)? : command => atomically do
  let start ← IO.monoMsNow
  unless k.getNat < K.getNat do throwErrorAt k "the parts have the numbers 0 to {K.getNat - 1}"
  let file ← IO.FS.Handle.mk path.getString .read
  let S ← try frameOf name cert file ((per.map (·.getNat)).getD 100) (some k.getNat)
    catch err => throwErrorAt path "{← firstLine err}"
  let ((first, last), range) ← try rangeOf S path.getString k.getNat K.getNat
    catch err => throwErrorAt path "{← firstLine err}"
  let S := { S with start := first, stop := last }
  withLargeProofs do
    let P ← try loadClasses S file (some range) catch err => throwErrorAt path "{← firstLine err}"
    finishPart S P
    if (← get).messages.hasErrors then throwErrorAt name "the classes of this part are wrong"
    logInfo m!"part {k.getNat} of {K.getNat}: {P.classes} classes with {P.tally.t} patterns in {P.pieces} pieces; {""
      }milliseconds: {(← IO.monoMsNow) - start} ({P.bundles.size} bundles {P.times[0]!}, pieces {P.times[1]!}, {""
      }checks {P.times[2]!}, joining {P.times[3]!})"

/-- Check classes of half logical operators, and prove the floor for every decoder, see the beginning of this file.  The
optional number says after how many patterns a piece ends. -/
elab "cluster_halves " name:ident cert:str path:str per:(num)? : command => atomically do
  let start ← IO.monoMsNow
  let file ← IO.FS.Handle.mk path.getString .read
  let S ← try frameOf name cert file ((per.map (·.getNat)).getD 100) catch err => throwErrorAt path "{← firstLine err}"
  withLargeProofs do
    let parts := (← getEnv).contains (item S.names.sub "part" 0 ++ `done)
    let P ← try (if parts then joinParts S else loadClasses S file) catch err => throwErrorAt path "{← firstLine err}"
    let H := S.head
    let classes ← IO.monoMsNow
    let (below, floor) ← loadFloor S P
    let above ← loadAbove S P floor
    let ties ← match (if H.above.length < 7 then H.above else H.above.drop 7) with
      | [top, x, y] => loadTies S.names top x y
      | _ => pure "no claim with ties"
    let result := s!"{below}; {above}; {ties}"
    if (← get).messages.hasErrors then throwErrorAt name "the claims do not follow from the checks"
    logInfo m!"{result}; milliseconds: classes {classes - start} ({P.bundles.size} bundles {P.times[0]!}, pieces {""
      }{P.times[1]!}, checks {P.times[2]!}, joining {P.times[3]!}), claims {(← IO.monoMsNow) - classes}"

end LerProof.LoadHalves
