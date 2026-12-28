import LerProof.LoadCircuit
import LerProof.Several
/-!
# Loading small models

`exact_circuit name "circuit.stim" "file"` computes the distribution of what a decoder sees that looks at a few detectors
of the circuit, and has the kernel repeat the computation in stages.  These commands then produce theorems:

* `exact_matching name κ`: bounds for every decoder within the matching contract with the tolerance `κ`;
* `exact_contract name decoder κ`: the decoder keeps this contract, for a table or a program.  Comes after `exact_matching`;
* `exact_floor name`: a bound that no decoder beats that looks at these detectors only.  If these are all detectors of the
  circuit, it holds for every decoder;
* `exact_table name decoder "file"`: bounds for a decoder that is given by its table;
* `exact_program name decoder`: bounds and the running time for a program that was loaded with `word_decoder`.

The file contains the detectors to look at, the lane widths and scales, and the matching graph, which may be empty.  All
tables are computed here.  If the circuit has several observables, all but the last one are counted as detectors (see
`Several`), and the table of a decoder has a line for each observable.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command
open LerProof.Exact

/-! ## Numbers -/

/-- Pack the last bits of `2^n` lanes of `k` bits. -/
partial def packLanes (k n v : Nat) : Nat :=
  if n = 0 then v % 2 else
    let half := k * 2 ^ (n - 1)
    packLanes k (n - 1) (v % 2 ^ half) + packLanes k (n - 1) (v >>> half) <<< 2 ^ (n - 1)

/-- The smaller number in each lane. -/
def smaller (k N H a b : Nat) : Nat := b ^^^ ((a ^^^ b) &&& (lanesCmp k N H a b * (2 ^ k - 1)))

/-- The fractions `a / ten ≤ low / S` and `high / S ≤ b / ten`, where `a` has about six digits. -/
def around (low high S : Nat) : Nat × Nat × Nat := Id.run do
  let mut ten := 1
  while low * ten < 100000 * S && ten < 10 ^ 40 do ten := 10 * ten
  return (low * ten / S, (high * ten + S - 1) / S, ten)

/-! ## The file -/

/-- What later commands need to know about a small model. -/
structure SmallData where
  layout : Layout
  P : Nat
  part : Array Edge
  /-- Lane width of the weight table. -/
  width : Nat
  count : Nat
  /-- The detectors that the decoder looks at, and the number of observables after the first one. -/
  sel : List Nat
  more : Nat
  circuit : Circuit
  sweep : Sweep

initialize smallData : SimplePersistentEnvExtension (Name × SmallData) (NameMap SmallData) ←
  registerSimplePersistentEnvExtension {
    addEntryFn := fun m (n, S) => m.insert n S
    addImportedFn := fun files => files.foldl (fun m l => l.foldl (fun m (n, S) => m.insert n S) m) {} }

structure SmallFile where
  layout : Layout
  width : Nat
  part : Array Edge
  rest : Array Edge
  forest : List Nat

def smallFile : Reader SmallFile := do
  let sel ← line
  let [k, s, r, width] ← line | throw <| IO.userError "bad layout"
  let part ← block edge
  let rest ← block edge
  return { layout := { sel, n := sel.length, k, s, r }, width, part, rest, forest := (← line) }

def layoutExpr (L : Layout) : Expr :=
  mkAppN (mkConst ``Layout.mk) #[natList L.sel, lit L.n, lit L.k, lit L.s, lit L.r]

/-- One gate, backwards, as `Sweep.back` does it. -/
def gateBack (W : Sweep) (X Z : Nat) (op : Op) : Nat × Nat :=
  let K := W.K
  let cut := Tables.cut K
  let mix := Sweep.mix K
  match op with
  | .H q => let d := cut X q ^^^ cut Z q; (mix X q d, mix Z q d)
  | .S q => (mix X q (cut Z q), Z)
  | .CX a b => (mix X a (cut X b), mix Z b (cut Z a))
  | .CZ a b => (mix (mix X a (cut Z b)) b (cut Z a), Z)
  | .R q => (mix X q (cut X q), mix Z q (cut Z q))
  | .M q i => (mix X q (cut W.results i), Z)
  | .noise _ => (X, Z)

/-- Find the data of a small model. -/
def findSmall (name : Ident) : CommandElabM (Name × SmallData) := do
  let base := (← getCurrNamespace) ++ name.getId
  let some S := (smallData.getState (← getEnv)).find? base | throwErrorAt name "no small model with this name"
  return (base, S)

/-- `a / ten ≤ rate ∧ rate ≤ b / ten`. -/
def twoSided (rate : Term) (a b ten : Nat) : CommandElabM Term := do
  let ten' := Syntax.mkNatLit ten
  `(($(Syntax.mkNatLit a) : Rat) / $ten' ≤ $rate ∧ $rate ≤ ($(Syntax.mkNatLit b) : Rat) / $ten')

def rooted (n : Name) : Ident := mkIdent (`_root_ ++ n)

/-! ## The distribution -/

elab "exact_circuit " name:ident stim:str path:str : command => atomically do
  let base := (← getCurrNamespace) ++ name.getId
  let start ← IO.monoMsNow
  let C ← match Stim.readStim (← IO.FS.readFile stim.getString) with
    | .ok C => pure C
    | .error e => throwError "{stim}: {e}"
  let F ← ((smallFile.run' 1).run ((← IO.FS.readFile path.getString).splitOn "\n").toArray : IO SmallFile)
  let sel := F.layout.sel
  let count := C.detectors.length
  let more := C.observables.length - 1
  let whole := C
  let C := C.fold
  let L := { F.layout with sel := foldSel sel count more, n := sel.length + more }
  let K := L.n + 1
  let results := nameAll K (fun _ => 2 ^ L.n) C.observables 0 (nameAll K (fun d => select L.sel (1 <<< d)) C.detectors 0 0)
  let W : Sweep := { K, w := 0, count := C.detectors.length, keep := 0, results, edges := .leaf, guard := 0 }
  let edge := mkConst ``Edge
  let op := mkConst ``Op
  let c (a : Name) := mkConst (base ++ a)
  let at' (stem : String) (j : Nat) := mkConst (item base stem j)
  define (base ++ `sel) (mkApp (mkConst ``List [0]) nat) (natList sel)
  define (base ++ `layout) (mkConst ``Layout) (layoutExpr L)
  define (base ++ `sweep) (mkConst ``Sweep) (mkAppN (mkConst ``Sweep.mk) #[lit K, lit 0, lit C.detectors.length, lit 0,
    lit results, mkApp (mkConst ``Tree.leaf) nat, lit 0])
  -- cut the circuit into stages, so that the numbers of one stage fit into memory
  let bytes := L.k * 2 ^ K / 8
  let room := 400000000 / bytes
  let mut ops := nil op
  let mut proof := mkApp3 (mkConst ``Joined.done) (c `sweep) (c `layout) (lit C.den)
  let mut X := 0
  let mut Z := 0
  let mut P := 2 ^ L.s
  define (item base "table" 0) nat (lit P)
  let mut Xs := lit 0
  let mut Zs := lit 0
  let mut j := 0
  let mut stretch : List Op := []
  let mut work := 0
  let all := C.ops.toArray
  for i in [0:all.size] do
    let o := all[all.size - 1 - i]!
    stretch := o :: stretch
    if let .noise l := o then
      let es := effects W X Z l
      P := settle L (mixed L C.den P es C.den)
      work := es.foldl (fun t e => t + 5 * (bitsBelow e.1 K).length + 2) (work + 4)
    (X, Z) := gateBack W X Z o
    if work ≥ room || i + 1 = all.size then
      let mine := at' "ops" j
      define (item base "ops" j) (mkApp (mkConst ``List [0]) op) (listOf op (stretch.map opExpr))
      define (item base "table" (j + 1)) nat (lit P)
      let args := #[c `sweep, c `layout, lit C.den, mine, Xs, Zs, at' "table" j, lit X, lit Z, at' "table" (j + 1)]
      evaluate (item base "stage" j) (mkAppN (mkConst ``joinOk) args)
      proof := mkAppN (mkConst ``Joined.more) #[c `sweep, c `layout, lit C.den, mine, ops, Xs, Zs, at' "table" j, lit X,
        lit Z, at' "table" (j + 1), at' "stage" j, proof]
      ops := append op mine ops
      Xs := lit X; Zs := lit Z
      j := j + 1; stretch := []; work := 0
  define (base ++ `ops) (mkApp (mkConst ``List [0]) op) ops
  let sets (l : List (List Nat)) := listOf (mkApp (mkConst ``List [0]) nat) (l.map natList)
  let circuit := mkConst ``Circuit
  define (base ++ `circuit) circuit (mkAppN (mkConst ``Circuit.mk)
    #[lit C.den, c `ops, sets whole.detectors, sets whole.observables])
  let folded := if more = 0 then base ++ `circuit else base ++ `folded
  if more ≠ 0 then
    define folded circuit (mkAppN (mkConst ``Circuit.mk) #[lit C.den, c `ops, sets C.detectors, sets C.observables])
    let fold := mkApp (mkConst ``Circuit.fold) (c `circuit)
    prove (base ++ `folding) (mkApp3 (mkConst ``Eq [1]) circuit (mkConst folded) fold) (mkApp2 (mkConst ``Eq.refl [1]) circuit fold)
  prove (base ++ `joined) (mkAppN (mkConst ``Joined) #[c `sweep, c `layout, lit C.den, c `ops, Xs, Zs, at' "table" j]) proof
  evaluate (base ++ `proper) (mkApp (mkConst ``Circuit.properOk) (mkConst folded))
  evaluate (base ++ `valid) (mkApp (mkConst ``layoutOk) (c `layout))
  evaluate (base ++ `views) (mkAppN (mkConst ``viewsOk) #[mkConst folded, c `sweep, c `layout])
  let id (a : Name) := rooted (base ++ a)
  let last := rooted (item base "table" j)
  if more = 0 then
    elabCommand <| ← `(theorem $(id `small) :
      Exact.Small (Circuit.expect $(id `circuit)) (Circuit.Occurs $(id `circuit)) $(id `layout) $last :=
        Exact.Small.circuit $(id `proper) $(id `valid) $(id `views) $(id `joined))
  else
    let motive ← `(fun C => Exact.Small (Circuit.expect C) (Circuit.Occurs C) $(id `layout) $last)
    elabCommand <| ← `(theorem $(id `small) : Exact.Small (Circuit.expect (Circuit.fold $(id `circuit)))
      (Circuit.Occurs (Circuit.fold $(id `circuit))) $(id `layout) $last :=
        Eq.subst (motive := $motive) $(id `folding)
          (Exact.Small.circuit $(id `proper) $(id `valid) $(id `views) $(id `joined)))
  if more = 0 && !F.part.isEmpty then
    let (_, part) ← pieces base "part" edge (F.part.map edgeExpr) longSize
    let (_, rest) ← pieces base "rest" edge (F.rest.map edgeExpr) longSize
    define (base ++ `part) (mkConst ``Graph) part
    define (base ++ `rest) (mkConst ``Graph) rest
    define (base ++ `graph) (mkConst ``Graph) (append edge (c `part) (c `rest))
    -- no edge ends at these detectors, so no fault may flip them
    let dead := (List.range count).filter fun d => !F.forest.contains (d + 1)
    define (base ++ `dead) (mkApp (mkConst ``List [0]) nat) (natList dead)
    evaluate (base ++ `silent) (mkApp2 (mkConst ``quietOk) (c `circuit) (c `dead))
    evaluate (base ++ `spanned) (mkAppN (mkConst ``reachOk) #[c `graph, natList F.forest, c `dead, lit count])
    elabCommand <| ← `(theorem $(id `reached) :
      ∀ s l, Circuit.Quietly $(id `circuit) $(id `dead) s l → Reaches $(id `graph) s :=
        Exact.reachOk_sound $(id `spanned))
  let data : SmallData :=
    { layout := L, P, part := F.part, width := F.width, count, sel, more, circuit := whole, sweep := W }
  modifyEnv (smallData.addEntry · (base, data))
  define (base ++ `table) nat (at' "table" j)
  logInfo m!"{sel.length} of {count} detectors, {more + 1} observables, {all.size} operations in {j} stages, rounding lost {
    2 ^ L.s - Vec.total L.k P} of 2^{L.s}, {(← IO.monoMsNow) - start} ms"

/-! ## Decoders -/

/-- Bounds for marks. -/
def boundsOf (S : SmallData) (F R : Nat) : Nat × Nat × Nat :=
  let L := S.layout
  let total (T : Nat) := Vec.total L.k (Vec.keep L.k (L.n + 1) T S.P)
  around (total F) (2 ^ L.s - total R) (2 ^ L.s)

elab "exact_table " name:ident decoder:ident path:str : command => atomically do
  let (base, S) ← findSmall name
  let L := S.layout
  let lines := ((← IO.FS.readFile path.getString).splitOn "\n").filter (·.trimAscii.toString ≠ "")
  unless lines.length = S.more + 1 do throwErrorAt path "the file needs a table for each observable"
  let Ts := lines.map fun l => hex l.trimAscii.toString
  let sub := base ++ decoder.getId
  let id (a : Name) := rooted (base ++ a)
  if S.more = 0 then
    let T := Ts[0]!
    let (a, b, ten) := boundsOf S (misses L.n T) (meets L.n T)
    define (sub ++ `table) nat (lit T)
    let table := rooted (sub ++ `table)
    let claim ← twoSided (← `(Circuit.ler $(id `circuit) (Exact.look (Exact.Layout.sel $(id `layout)) $table))) a b ten
    elabCommand <| ← `(theorem $(rooted (sub ++ `ler)) : $claim := by
      rw [Exact.ler_circuit]
      exact Exact.Small.table $(id `small) (T := $table) (by decide +kernel) (by decide +kernel))
    logInfo m!"logical error rate between {a}/{ten} and {b}/{ten}"
  else
    let F := wrongs S.sel.length Ts 0 0
    let (a, b, ten) := boundsOf S F (other (L.n + 1) F)
    define (sub ++ `tables) (mkApp (mkConst ``List [0]) nat) (natList Ts)
    let claim ← twoSided (← `(Circuit.ler $(id `circuit) (Exact.lookAll $(id `sel) $(rooted (sub ++ `tables))))) a b ten
    elabCommand <| ← `(theorem $(rooted (sub ++ `ler)) : $claim :=
      Exact.Small.tables $(id `small) (by decide +kernel) (by decide +kernel))
    logInfo m!"logical error rate between {a}/{ten} and {b}/{ten}"

elab "exact_program " name:ident decoder:ident : command => atomically do
  let (base, S) ← findSmall name
  let L := S.layout
  let prog := (← getCurrNamespace) ++ decoder.getId
  let env ← getEnv
  let number (a : Name) := ((env.find? (prog ++ a)).bind (·.value?)).bind (·.rawNatLit?)
  let some T := number `table | throwErrorAt decoder "no program with this name"
  let some time := number `time | throwErrorAt decoder "no running time"
  unless S.more = 0 do throwErrorAt decoder "programs answer one observable"
  let (a, b, ten) := boundsOf S (misses L.n T) (meets L.n T)
  let id (a : Name) := rooted (base ++ a)
  let of (a : Name) := rooted (prog ++ a)
  let claim ← twoSided (← `(Circuit.ler $(id `circuit)
    (Word.decoder (Exact.Layout.sel $(id `layout)) $(of `program) $(of `out)))) a b ten
  elabCommand <| ← `(theorem $(rooted (base ++ decoder.getId ++ `ler)) :
    ($claim) ∧ Word.time $(of `program) = $(Syntax.mkNatLit time) := by
      rw [Exact.ler_circuit]
      exact Exact.Small.program $(id `small) (T := $(of `table)) (by decide +kernel) (by decide +kernel) $(of `sound))
  logInfo m!"logical error rate between {a}/{ten} and {b}/{ten}, running time {time}"

/-- Lower bounds for the probability of all answers but the most likely one. -/
def leastWrong (k n j P : Nat) : Nat := Id.run do
  let N := 2 ^ n
  let H := rep k (2 ^ (k - 1)) n
  let block (a : Nat) := (P >>> (k * (N * a))) % 2 ^ (k * N)
  let mut top := block 0
  for a in [1:2 ^ j] do
    let B := block a
    top := top + B - smaller k N H top B
  return gather k n j P - top

elab "exact_floor " name:ident : command => atomically do
  let (base, S) ← findSmall name
  let L := S.layout
  let Q := leastWrong L.k S.sel.length (S.more + 1) S.P
  let (a, _, ten) := around (Vec.total L.k Q) 0 (2 ^ L.s)
  define (base ++ `best) nat (lit Q)
  let id (a : Name) := rooted (base ++ a)
  let low ← `(($(Syntax.mkNatLit a) : Rat) / $(Syntax.mkNatLit ten))
  let D := mkIdent `D
  let all := Nat.beq (Nat.land (2 ^ S.count - 1) (scope S.sel)) (2 ^ S.count - 1)
  if S.more = 0 then
    elabCommand <| ← `(/-- No decoder that looks at these detectors only does better. -/
      theorem $(id `floor) {$D : Nat → Nat} (h : ∀ s s', select (Exact.Layout.sel $(id `layout)) s =
        select (Exact.Layout.sel $(id `layout)) s' → $D s = $D s') : $low ≤ Circuit.ler $(id `circuit) $D := by
          rw [Exact.ler_circuit]
          exact Exact.Small.floor $(id `small) (Q := $(id `best)) (by decide +kernel) (by decide +kernel) h)
    if all then
      elabCommand <| ← `(/-- No decoder at all does better. -/
        theorem $(id `every) ($D : Nat → Nat) : $low ≤ Circuit.ler $(id `circuit) $D := by
          rw [Exact.ler_circuit]
          exact Exact.Small.every $(id `small) (Q := $(id `best)) (by decide +kernel) (by decide +kernel)
            (fun _ _ h => h.1) (by decide +kernel) $D)
  else
    let sel ← S.sel.mapM fun d => pure (Syntax.mkNatLit d)
    let sel ← `([$(sel.toArray),*])
    let more := Syntax.mkNatLit S.more
    elabCommand <| ← `(/-- No decoder that looks at these detectors only does better. -/
      theorem $(id `floor) {$D : Nat → Nat} (h : ∀ s s', select $sel s = select $sel s' → $D s = $D s') :
        $low ≤ Circuit.ler $(id `circuit) $D :=
          Exact.Small.floors $(id `small) (m := $more) (Q := $(id `best)) (by decide +kernel) (by decide +kernel)
            (by decide +kernel) h)
    if all then
      elabCommand <| ← `(/-- No decoder at all does better. -/
        theorem $(id `every) ($D : Nat → Nat) : $low ≤ Circuit.ler $(id `circuit) $D :=
          Exact.Small.anyone $(id `small) (sel := $sel) (m := $more) (Q := $(id `best)) (by decide +kernel)
            (by decide +kernel) (by decide +kernel) (by decide +kernel) $D)
  let which := if all then "" else " that looks at these detectors only"
  logInfo m!"no decoder{which} has a logical error rate below {a}/{ten}"

/-- Weights of lightest corrections for all views. -/
partial def relaxed (n k N H one : Nat) (es : List Weigh.Step) (W : Nat) : Nat :=
  let W' := es.foldl (fun U e => smaller k N H (Vec.perm k (n + 1) e.bits U + e.w * one) U) W
  if W' = W then W else relaxed n k N H one es W'

elab "exact_matching " name:ident tolerance:num : command => atomically do
  let (base, S) ← findSmall name
  let start ← IO.monoMsNow
  let L := S.layout
  let n := L.n
  let k := S.width
  let κ := tolerance.getNat
  if S.more ≠ 0 || S.part.isEmpty then throwErrorAt name "no matching graph for one observable"
  let N := 2 ^ (n + 1)
  let H := rep k (2 ^ (k - 1)) (n + 1)
  let one := rep k 1 (n + 1)
  let es := S.part.map fun g =>
    let bits := g.D.map L.sel.idxOf ++ (if g.L.isEmpty then [] else [n])
    ({ w := g.w, bits } : Weigh.Step)
  let W := relaxed n k N H one es.toList (2 ^ (k - 2) * (one - 1))
  let F := packLanes k (n + 1) (lanesCmp k N H (Vec.flip k (n + 1) n W + (κ + 1) * one) W)
  let (a, b, ten) := boundsOf S F (Weigh.swap n F)
  let sub := base ++ Name.mkSimple s!"matching{κ}"
  let c (a : Name) := mkConst (sub ++ a)
  let at' (stem : String) (j : Nat) := mkConst (item sub stem j)
  let step := mkConst ``Weigh.Step
  define (sub ++ `weights) nat (lit W)
  define (sub ++ `marks) nat (lit F)
  let size := max 1 (300000000 / (30 * (k * N / 8)))
  let mut A := 0
  define (item sub "sum" 0) nat (lit 0)
  let mut proof := mkApp3 (mkConst ``Weigh.Reached.nil) (lit n) (lit k) (c `weights)
  let mut steps := nil step
  for j in [0:(es.size + size - 1) / size] do
    let mine := es.extract (j * size) ((j + 1) * size)
    let some A' := Weigh.reach n k H one W mine.toList A | throwError "the weights are wrong"
    A := A'
    define (item sub "steps" j) (mkApp (mkConst ``List [0]) step) (listOf step (mine.toList.map fun e =>
      mkApp2 (mkConst ``Weigh.Step.mk) (natList e.bits) (lit e.w)))
    define (item sub "sum" (j + 1)) nat (lit A)
    evaluate (item sub "stage" j) (mkAppN (mkConst ``Weigh.reachOk)
      #[lit n, lit k, c `weights, at' "steps" j, at' "sum" j, at' "sum" (j + 1)])
    proof := mkAppN (mkConst ``Weigh.Reached.stage) #[lit n, lit k, c `weights, steps, at' "steps" j, at' "sum" j,
      at' "sum" (j + 1), proof, at' "stage" j]
    steps := append step steps (at' "steps" j)
  let last := at' "sum" ((es.size + size - 1) / size)
  define (sub ++ `steps) (mkApp (mkConst ``List [0]) step) steps
  prove (sub ++ `reached) (mkAppN (mkConst ``Weigh.Reached) #[lit n, lit k, c `weights, c `steps, last]) proof
  let id (a : Name) := rooted (base ++ a)
  let of (a : Name) := rooted (sub ++ a)
  let D := mkIdent `D
  let claim ← twoSided (← `(Circuit.ler $(id `circuit) $D)) a b ten
  let spec ← if κ = 0 then `(MinWeight $(id `graph) $D) else `(MinWeight $(id `graph) $D $(Syntax.mkNatLit κ))
  elabCommand <| ← `(/-- Every decoder within the contract. -/
    theorem $(of `ler) {$D : Nat → Nat} (h : $spec) : $claim := by
      rw [Exact.ler_circuit]
      exact Exact.Small.matching (Exact.Small.quiet $(id `small) $(id `proper) $(id `silent)) (by decide +kernel) (by decide +kernel) (by decide +kernel) $(of `reached)
        (F := $(of `marks)) (by decide +kernel) (by decide +kernel) $(id `reached) (by decide +kernel) h)
  logInfo m!"logical error rate between {a}/{ten} and {b}/{ten}, {(← IO.monoMsNow) - start} ms"

elab "exact_contract " name:ident decoder:ident tolerance:num : command => atomically do
  let (base, S) ← findSmall name
  let κ := tolerance.getNat
  let env ← getEnv
  let number (a : Name) := ((env.find? a).bind (·.value?)).bind (·.rawNatLit?)
  let sub := base ++ Name.mkSimple s!"matching{κ}"
  let some F := number (sub ++ `marks) | throwErrorAt tolerance "use exact_matching with this tolerance first"
  let id (a : Name) := rooted (base ++ a)
  let of (a : Name) := rooted (sub ++ a)
  -- a table that was loaded with `exact_table`, or else a program
  let own := base ++ decoder.getId ++ `table
  let prog := (← getCurrNamespace) ++ decoder.getId
  let isTable := env.contains own
  let table := if isTable then own else prog ++ `table
  let some T := number table | throwErrorAt decoder "no decoder with this name"
  unless F &&& meets S.layout.n T = 0 do throwErrorAt decoder "the decoder leaves the contract"
  let T := rooted table
  let spec (D : Term) : CommandElabM Term :=
    if κ = 0 then `(MinWeight $(id `graph) $D) else `(MinWeight $(id `graph) $D $(Syntax.mkNatLit κ))
  let proof ← `(Weigh.table_keeps (sel := Exact.Layout.sel $(id `layout)) (n := Exact.Layout.n $(id `layout)) (T := $T)
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) $(of `reached) (F := $(of `marks))
    (Nat.blt_eq.mp (by decide +kernel)) (by decide +kernel) (Nat.blt_eq.mp (by decide +kernel)) (by decide +kernel))
  let sel ← `(Exact.Layout.sel $(id `layout))
  if isTable then
    elabCommand <| ← `(/-- The decoder keeps the contract. -/
      theorem $(rooted (base ++ decoder.getId ++ `contract)) : $(← spec (← `(Exact.look $sel $T))) := $proof)
  else
    let program ← `(Word.decoder $sel $(rooted (prog ++ `program)) $(rooted (prog ++ `out)))
    elabCommand <| ← `(/-- The program keeps the contract. -/
      theorem $(rooted (base ++ decoder.getId ++ `contract)) : $(← spec program) := by
        have same : $program = Exact.look $sel $T := ($(rooted (prog ++ `sound)) (by decide +kernel)).1
        rw [same]
        exact $proof)
  logInfo m!"the decoder keeps the contract"

end LerProof.Load
