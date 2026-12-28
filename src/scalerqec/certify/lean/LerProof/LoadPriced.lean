import LerProof.LoadCluster
import LerProof.Listed
/-!
# Loading lists of logical operators

After `cluster_certificate name "circuit.stim" "file.cert"`, which counts the logical operators, the command

    cluster_prices name "lists.txt"

reads lists of all irreducible logical operators with up to `W` symptoms, has the kernel check them (`Listed.listOk`), and
proves a union bound in which each of these operators pays the own prices of its symptoms:

    theorem name.listed : ∀ w ≤ W, name.graph.Listed w (Listed.owned n (name.pass.priced.operators w))
    theorem name.prices {D : Nat → Nat} (h : MinWeight name.graph D) : name.circuit.ler D ≤ x₁ / y₁ + x₂ / y₂

The graph has `n` symptoms, and `name.pass.priced.operators w` is the list for the size `w`.  `x₁ / y₁` is the cost of the
listed operators.  `x₂ / y₂` covers the larger ones: those with at most `top` symptoms are
counted, as in `name.bound`, and pay the largest price.

    cluster_weights name "lists.txt"

is for a decoder whose weights follow the noise.  The file also has a weight for each symptom, and the command defines

* `name.weights : List Nat` and `name.weighted : Graph`, the graph `name.graph` with these weights (`Graph.reweigh`),

and proves, for the tolerance `κ` in the file,

    theorem name.cover {D : Nat → Nat} (h : MinWeight name.weighted D κ) : name.circuit.ler D ≤ x₁ / y₁ + x₂ / y₂

Here a listed operator pays for the sets of its symptoms that weigh at least `⌈(weight - κ) / 2⌉` (`Graph.cost`), and
`x₂ / y₂` is the probability that `K` symptoms occur at once, which every larger operator needs.

## The file

All numbers are hexadecimal.  The first line is `W top x₁ y₁ x₂ y₂` for `cluster_prices` and `W K x₁ y₁ x₂ y₂ κ lo hi` for
`cluster_weights`, where the weights lie between `lo` and `hi`.  The second line has the numerators of the prices of the
symptoms, in the order of the graph.  For `cluster_weights` a line with the weights of the symptoms follows.  Then there is a
line for each size `w = 0 … W`: a number `s`, and then the edges of all irreducible logical operators with `w` edges of the
graph *with the extra edges*, one operator after the other.  The edges of an operator are in ascending order, and the
operators are in the order of their largest edges, then of the second largest, etc.  The operators without extra edges cost
`s / den ^ w` together, where `den` is the denominator of the circuit.

The kernel checks a long list in parts (`Listed.partOk`), since it keeps what it has computed until a check is finished; the
command computes the states between the parts, and the kernel checks them too.

Nothing is trusted in this file: a list that is not complete, an entry that is no irreducible logical operator, a wrong price
or weight, and a wrong sum all make a check of the kernel fail.

## After a rejection

A command does all or nothing.  If the file is rejected, for whatever reason (it cannot be read, a check of the kernel
fails, a number does not follow from the checks), the command reports the error and restores the environment as it was before
the command: no constant `name.prices`, `name.listed`, `name.cover`, `name.weights`, `name.weighted` and nothing under
`name.pass.priced` or `name.pass.weighted` is left, so nothing after the command can use them.  What `cluster_certificate` has
defined stays.  (Without this, Lean would keep a theorem whose proof failed, as one that depends on `sorryAx`.)
-/
namespace LerProof.LoadPriced
open DecoderProof
open Load LoadCluster Lean Elab Command

/-- The numbers in the file. -/
structure Lists where
  W : Nat
  top : Nat
  x₁ : Nat
  y₁ : Nat
  x₂ : Nat
  y₂ : Nat
  κ : Nat := 0
  lo : Nat := 1
  hi : Nat := 1
  prices : Array Nat
  weights : Array Nat := #[]
  sums : Array Nat
  ops : Array (Array (List Nat))

/-- Cut a list into lists with `w` entries. -/
partial def cut (w : Nat) (l : List Nat) : List (List Nat) := if l.isEmpty then [] else l.take w :: cut w (l.drop w)

/-- Read the file. -/
def readLists (text : String) (weighted : Bool) : Except String Lists := do
  let lines := ((text.splitOn "\n").filter (·.trimAscii.toString ≠ "")).toArray
  let head := numbers (lines[0]?.getD "")
  let first := if weighted then 3 else 2
  unless head.size = (if weighted then 9 else 6) do
    throw s!"the first line should have {if weighted then 9 else 6} numbers"
  let W := head[0]!
  unless lines.size = first + W + 1 do throw s!"there should be {first + W + 1} lines"
  let mut sums := #[]
  let mut ops := #[]
  for w in [0:W + 1] do
    let row := numbers lines[first + w]!
    unless 0 < row.size && (if w = 0 then row.size = 1 else (row.size - 1) % w = 0) do
      throw s!"the line for the size {w} has a wrong length"
    sums := sums.push row[0]!
    ops := ops.push (cut w (row.toList.drop 1)).toArray
  return { W, top := head[1]!, x₁ := head[2]!, y₁ := head[3]!, x₂ := head[4]!, y₂ := head[5]!
           κ := head[6]?.getD 0, lo := head[7]?.getD 1, hi := head[8]?.getD 1
           prices := numbers lines[1]!, weights := if weighted then numbers lines[2]! else #[], sums, ops }

/-- A table of numbers as a function, stored as a search tree. -/
def table (sub : Name) (stem : String) (a : Array Nat) : CommandElabM Expr := do
  define (sub ++ .mkSimple (stem ++ "Tree")) (mkConst ``Symmetry.Index) (indexExpr a 0 a.size)
  defineFun (sub ++ .mkSimple stem) (mkApp (mkConst ``Symmetry.Index.get) (mkConst (sub ++ .mkSimple (stem ++ "Tree"))))

/-- The type `List (List Nat)`. -/
def listList : Expr := mkApp (mkConst ``List [0]) (mkApp (mkConst ``List [0]) nat)

/-- Prove `n : type` with a term that is written out. -/
def proveBy (n : Name) (type : Expr) (term : TSyntax `term) : CommandElabM Unit := do
  let proof ← liftTermElabM do
    let proof ← Term.elabTermEnsuringType term (some type)
    Term.synthesizeSyntheticMVarsNoPostponing
    instantiateMVars proof
  -- an error in the term was reported, and the term then has `sorryAx` in place of the part that failed
  if (← get).messages.hasErrors then throwError "{n} does not follow from the checks"
  prove n type proof

/-- So many entries of the tables of costs are computed in one check of the kernel, at most. -/
def partWork : Nat := 6000

/-- What one operator costs, times the denominator to the power of its size: `Listed.termOf`, for the states between the
parts of a list.  Without weights each symptom weighs one. -/
def termOf (a wt : Array Nat) (den κ N : Nat) (F : List Nat) : Nat :=
  if F.any (· ≥ N) then 0 else
    let weight (i : Nat) := if wt.isEmpty then 1 else wt[i]!
    let θ := ((F.map weight).sum - κ + 1) / 2
    let first := (Array.range (θ + 1)).map fun t => if t = 0 then 1 else 0
    let row := F.foldr (fun i (old : Array Nat) => (Array.range (θ + 1)).map fun t =>
      if t = 0 then den * old[0]! else a[i]! * old[t - weight i]! + den * old[t]!) first
    row[θ]!

/-- The work of both commands.  It must run inside `Load.atomically`: it adds constants before all checks have passed, and
Lean keeps a theorem whose proof term could not be elaborated (with `sorryAx`). -/
def load (name : TSyntax `ident) (path : StrLit) (weighted : Bool) : CommandElabM Unit := do
  let base := (← getCurrNamespace) ++ name.getId
  let sub := base ++ `pass
  let own := sub ++ (if weighted then `weighted else `priced)
  unless (← getEnv).contains (sub ++ `counted) do
    throwErrorAt name "first use cluster_certificate {name} with the circuit and the certificate of the graph"
  let L ← match readLists (← IO.FS.readFile path.getString) weighted with
    | .ok L => pure L
    | .error e => throwErrorAt path "{path}: {e}"
  let start ← IO.monoMsNow
  let c (a : Name) := mkConst (base ++ a)
  let H (a : Name) := mkConst (sub ++ a)
  let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
  let of (a : Name) := mkIdent (`_root_ ++ sub ++ a)
  let mine (a : Name) := mkIdent (`_root_ ++ own ++ a)
  let num (n : Nat) := Syntax.mkNatLit n
  let typeOf (n : Name) : CommandElabM Expr := do return (← getConstInfo n).type
  -- the numbers of the certificate of the graph, as they stand in its theorems
  let marked := (← typeOf (sub ++ `marked)).getAppArgs[1]!.getAppArgs
  let (n, m) := (marked[1]!, marked[0]!.getAppArgs[1]!)
  let size := (← typeOf (sub ++ `lengthOwn)).getAppArgs[2]!
  let counted := (← typeOf (sub ++ `counted)).getAppArgs
  let (amax, total) := (counted[4]!, counted[5]!)
  let den := (← getConstInfo (base ++ `price)).value!.appArg!
  let some denNat := den.rawNatLit? <|> den.nat? | throwErrorAt name "the denominator of the prices is no literal"
  let bool := mkConst ``Bool
  let holds (e : Expr) := mkApp3 (mkConst ``Eq [1]) bool e (mkConst ``Bool.true)
  withLargeProofs do
    unless L.prices.size > 0 do throwErrorAt path "there are no prices"
    -- the setting
    proveBy (own ++ `setting) (mkAppN (mkConst ``Listed.Setting) #[H `layout, c `graph, c `extra, m, n, H `mark, c `starts])
      (← `(⟨$(of `marked), $(of `orbits), ⟨_, $(of `searches)⟩, ⟨_, _, $(of `ways)⟩, ⟨_, $(of `degree)⟩⟩))
    -- the tables
    let a ← table own "price" L.prices
    check (own ++ `prices) (mkApp3 (mkConst ``Listed.tableOk) a (c `symptoms) (lit 0))
      "the prices in the file are not those of the symptoms"
    let mut wt := Expr.lam `i nat (lit 1) .default
    if weighted then
      unless L.weights.size = L.prices.size do throwErrorAt path "there should be a weight for each symptom"
      let (_, weights) ← pieces own "weights" nat (L.weights.map lit) longSize
      define (base ++ `weights) (mkApp (mkConst ``List [0]) nat) weights
      define (base ++ `weighted) (mkConst ``Graph) (mkApp2 (mkConst ``Graph.reweigh) (c `graph) (c `weights))
      wt ← table own "weight" L.weights
      check (own ++ `weights) (mkApp3 (mkConst ``Listed.tableOk) wt (c `weighted) (lit 0))
        "the table of the weights is wrong"
      check (own ++ `between) (mkApp3 (mkConst ``Listed.betweenOk) (lit L.lo) (lit L.hi) (c `weighted))
        s!"a weight is not between {L.lo} and {L.hi}"
    -- the lists, each in parts: the kernel keeps what it has computed until a check is finished
    let some N := size.rawNatLit? <|> size.nat? | throwErrorAt name "the number of the own edges is no literal"
    let fixed (w : Nat) : Array Expr := #[H `mark, m, n, lit w, a, wt, den, lit L.κ, size]
    let listNat := mkApp (mkConst ``List [0]) nat
    let mut times := #[]
    let mut lists := #[]
    for w in [0:L.W + 1] do
      let before ← IO.monoMsNow
      let all := L.ops[w]!
      let entries := max 1 w * ((if weighted then L.hi * w + 1 else w + 1) / 2 + 1)
      let per := max 1 (min longSize (partWork / entries))
      let count := max 1 ((all.size + per - 1) / per)
      let named (stem : String) (j : Nat) : Name := own ++ .mkSimple s!"{stem}{w}_{j}"
      -- the states between the parts
      let mut states : Array (Nat × Nat × Nat) := #[(0, 0, 0)]
      for j in [0:count] do
        let mut (key, hist, sum) := states[j]!
        for F in all.extract (j * per) ((j + 1) * per) do
          key := F.foldl (fun k i => k ^^^ 2 ^ i) 0
          hist := F.foldl (fun h i => h + 2 ^ (32 * i)) hist
          sum := sum + termOf L.prices L.weights denNat L.κ N F
        states := states.push (key, hist, sum)
      let (_, hist, sum) := states[count]!
      unless sum = L.sums[w]! do
        throwErrorAt path "the logical operators with {w} edges do not cost {L.sums[w]!} (over the denominator to the power {w})"
      let state (j : Nat) : Array Expr := let (k, h, s) := states[j]!; #[lit k, lit h, lit s]
      -- the parts, and the list from each part on
      let mut rest := nil listNat
      let mut run := mkConst ``True.intro
      for i in [0:count] do
        let j := count - 1 - i
        let part ← introduce (named "ops" j) listList
          (listOf listNat ((all.extract (j * per) ((j + 1) * per)).map natList).toList)
        check (named "part" j) (mkAppN (mkConst ``Listed.partOk) (fixed w ++ #[part] ++ state j ++ state (j + 1)))
          s!"an entry of the list for {w} edges is no irreducible logical operator, or the entries are not in order"
        let one := mkAppN (mkConst ``Listed.part_of_ok)
          (fixed w ++ #[part] ++ state j ++ state (j + 1) ++ #[mkConst (named "part" j)])
        if i = 0 then
          rest := part
          run := one
        else
          let both := mkAppN (mkConst ``Listed.Part.append)
            (fixed w ++ #[part, rest] ++ state j ++ state (j + 1) ++ state count ++ #[one, run])
          rest ← introduce (named "from" j) listList (append listNat part rest)
          prove (named "run" j) (mkAppN (mkConst ``Listed.Part) (fixed w ++ #[rest] ++ state j ++ state count)) both
          run := mkConst (named "run" j)
      let ops ← introduce (own ++ .mkSimple s!"ops{w}") listList rest
      lists := lists.push ops
      check (own ++ .mkSimple s!"few{w}") (mkApp2 (mkConst ``Nat.ble)
        (mkApp (mkConst ``Nat.succ) (mkApp2 (mkConst ``Nat.mul) (mkApp2 (mkConst ``Listed.count) listNat ops) (lit w)))
        (mkApp2 (mkConst ``Nat.pow) (lit 2) (lit 32)))
        s!"there are too many logical operators with {w} edges"
      check (own ++ .mkSimple s!"edges{w}") (mkAppN (mkConst ``Listed.edgesOk) #[c `starts, lit w, lit hist, n])
        s!"the list of the logical operators with {w} edges is not complete"
      prove (own ++ .mkSimple s!"list{w}") (mkApp2 (mkConst ``And)
          (holds (mkAppN (mkConst ``Listed.listOk) #[H `mark, m, n, c `starts, lit w, ops]))
          (mkApp3 (mkConst ``Eq [1]) nat (mkAppN (mkConst ``Listed.sumOf) #[a, wt, den, lit L.κ, size, ops, lit 0]) (lit sum)))
        (mkAppN (mkConst ``Listed.Part.whole) (fixed w ++ #[c `starts, ops] ++ state count ++
          #[run, mkConst (own ++ .mkSimple s!"few{w}"), mkConst (own ++ .mkSimple s!"edges{w}")]))
      times := times.push ((← IO.monoMsNow) - before)
    let operators ← introduce (own ++ `operators) (.forallE `w nat listList .default)
      (.lam `w nat (mkApp4 (mkConst ``List.getD [0]) listList (listOf listList lists.toList) (.bvar 0) (nil
        (mkApp (mkConst ``List [0]) nat))) .default)
    let sums ← defineFun (own ++ `sums)
      (.lam `w nat (mkApp4 (mkConst ``List.getD [0]) nat (natList L.sums.toList) (.bvar 0) (lit 0)) .default)
    -- all sizes together
    let left (w : Expr) := holds (mkAppN (mkConst ``Listed.listOk) #[H `mark, m, n, c `starts, w, mkApp operators w])
    let right (w : Expr) := mkApp3 (mkConst ``Eq [1]) nat
      (mkAppN (mkConst ``Listed.sumOf) #[a, wt, den, lit L.κ, size, mkApp operators w, lit 0]) (mkApp sums w)
    let P := Expr.lam `w nat (mkApp2 (mkConst ``And) (left (.bvar 0)) (right (.bvar 0))) .default
    let both (w : Nat) := mkConst (own ++ .mkSimple s!"list{w}")
    let mut all := mkApp2 (mkConst ``Listed.upto_zero) P (both 0)
    for w in [1:L.W + 1] do
      all := mkApp4 (mkConst ``Listed.upto_succ) P (lit (w - 1)) all (both w)
    prove (own ++ `lists) (mkApp2 (mkConst ``Listed.Upto) P (lit L.W)) all
    -- what the lists are
    proveBy ((if weighted then own else base) ++ `listed) (.forallE `w nat (.forallE `h (mkApp4 (mkConst ``LE.le [0]) nat (mkConst ``instLENat) (.bvar 0)
        (lit L.W)) (mkApp3 (mkConst ``Graph.Listed) (c `graph) (.bvar 1) (mkApp2 (mkConst ``Listed.owned) size
          (mkApp operators (.bvar 1)))) .default) .default)
      (← `(Listed.own_listed $(mine `setting) $(of `lengthOwn) (by decide) $(mine `lists)))
    -- the numbers
    check (own ++ `frac) (mkAppN (mkConst ``Listed.fracOk) #[den, sums, lit L.W, lit L.x₁, lit L.y₁])
      s!"the listed logical operators cost more than {L.x₁}/{L.y₁}"
    let hi₁ ← `(($(num L.x₁) : Rat) / $(num L.y₁) + ($(num L.x₂) : Rat) / $(num L.y₂))
    if weighted then
      check (own ++ `tail) (mkAppN (mkConst ``unionOk)
        #[lit 0, den, total, lit (2 * L.top - 2), .lam `w nat (lit 0) .default, lit L.x₂, lit L.y₂])
        s!"{L.top} symptoms at once are more likely than {L.x₂}/{L.y₂}"
      elabCommand <| ← `(/-- Upper bound for a decoder that returns an explanation of least weight, up to `κ`, with the
        weights `weights`. -/
        theorem $(id `cover) {$(mkIdent `D) : Nat → Nat}
            (h : MinWeight $(id `weighted) $(mkIdent `D) $(num L.κ)) : Circuit.ler $(id `circuit) $(mkIdent `D) ≤ $hi₁ :=
          Listed.bound_weights (K := $(num L.top)) $(mine `setting) $(of `counted) $(id `noise) $(mine `prices)
            $(of `lengthOwn) (by decide) (Graph.reweigh_alike (by decide +kernel)) $(mine `weights) $(mine `between)
            (by decide +kernel) (by decide +kernel) $(mine `lists) $(mine `frac) $(mine `tail) h)
    else
      check (own ++ `union) (mkAppN (mkConst ``unionOk)
        #[amax, den, total, lit L.top, mkApp2 (mkConst ``Listed.above) (lit L.W) (c `number), lit L.x₂, lit L.y₂])
        s!"the larger logical operators cost more than {L.x₂}/{L.y₂}"
      elabCommand <| ← `(/-- Upper bound for a decoder that explains each syndrome with the fewest symptoms: the listed logical
        operators pay the own prices of their symptoms. -/
        theorem $(id `prices) {$(mkIdent `D) : Nat → Nat} (h : MinWeight $(id `graph) $(mkIdent `D)) :
            Circuit.ler $(id `circuit) $(mkIdent `D) ≤ $hi₁ :=
          Listed.bound_ones $(mine `setting) $(of `counted) $(id `noise) $(mine `prices) $(of `lengthOwn) (by decide)
            (by decide) $(mine `lists) $(mine `frac) $(mine `union) h)
    if (← get).messages.hasErrors then throwErrorAt name "the claims do not follow from the checks"
    let counts := ", ".intercalate ((List.range (L.W + 1)).filterMap fun w =>
      if L.ops[w]!.isEmpty then none else some s!"{L.ops[w]!.size} with {w}")
    logInfo m!"logical error rate at most {L.x₁}/{L.y₁} + {L.x₂}/{L.y₂}; listed logical operators: {counts}; milliseconds: {
      (← IO.monoMsNow) - start}, for each size {times.toList}"

/-- Prove a union bound with the own prices of the listed logical operators, see the beginning of this file. -/
elab "cluster_prices " name:ident path:str : command => atomically (load name path false)

/-- Prove a union bound for weights that follow the noise, see the beginning of this file. -/
elab "cluster_weights " name:ident path:str : command => atomically (load name path true)

end LerProof.LoadPriced
