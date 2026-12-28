import LerProof.Hidden
import LerProof.LoadStrata
import LerProof.LoadSymptoms
/-!
# Leaving out the faults that change nothing

The command

    circuit_hidden full "full.stim" from sample "visible.stim"

compares two Stim circuits.  Both have the same operations, but `visible.stim` lacks some faults of `full.stim`.  The command
checks that these faults flip no detector and no observable, and proves

    theorem full.same (D : Nat → Nat) : full.circuit.ler D = sample.circuit.ler D

In `sample.circuit` the missing faults are still listed, but their probability is zero.  The other faults must be as likely
in both files.  A file has decimal numbers, so a third of a probability is rounded there.  Therefore both circuits get the
exact numbers of `full.stim`, if those in `visible.stim` agree with them up to a relative error of `10⁻¹²`.

Samples of runs with many faults (`LoadStrata`) can then be drawn without the hidden faults:

    stratified_certificate full "full.stim" from sample "visible.stim" from run "circuit.stim" t shots failures "δ"

Here the samples were drawn from `visible.stim`.  This does the same as the command without `full` in `LoadStrata`, and then
it proves `full.same` and

    theorem full.stratified {D : Nat → Nat} (h : …) (large : hi < full.circuit.ler D) :
        atMost (sample.circuit.rateFrom D t) shots failures ≤ δ

with the condition `h` on the decoder and the same end as in `sample.stratified`, which is about `sample.circuit`.

How the proof is found: `full.hidden.circuit` has the gates of both circuits and nothing but hidden faults.  Its list of
symptoms is empty, see `LoadSymptoms`.  The definitions `full.steps0`, `full.steps1`, … tell the kernel how the operations of
the three circuits belong together (`Steps`), and `full.pattern0`, `full.pattern1`, … are the patterns that they follow.
-/
namespace LerProof
open DecoderProof
open Lean Elab Command

deriving instance Hashable for Fault
deriving instance Hashable for Op

namespace Load

/-! ## Reading -/

/-- A fault for a message: its Pauli operators in the notation of Stim, and the measurement results that it inverts. -/
def faultText (a : Fault) : String :=
  let paulis := a.x.map (fun q => (if a.z.contains q then "Y" else "X") ++ toString q) ++
    (a.z.filter fun q => !a.x.contains q).map fun q => "Z" ++ toString q
  " ".intercalate (paulis ++ a.m.map fun i => s!"(wrong result {i})")

/-- Whether the fault `a'` with the probability `a'.p / n'` is the fault `a` with the probability `a.p / n`, up to a rounding
error: the probabilities may differ by a factor of `1 ± 10⁻¹²`. -/
def isFault (n' n : Nat) (a' a : Fault) : Bool :=
  let (p, p') := (a.p * n', a'.p * n)
  a'.x = a.x && a'.z = a.z && a'.m = a.m && 10 ^ 12 * (max p p' - min p p') ≤ p

/-- The faults `l`, where those that `l'` lacks get the probability zero.  Fails if `l'` has another fault.  Each fault is
compared with the next ones until it fits.  This finds a way to put the lists together if there is one. -/
def keepFaults (fits : Fault → Fault → Bool) : List Fault → List Fault → Option (List Fault)
  | [], l => some (l.map fun a => { a with p := 0 })
  | _ :: _, [] => none
  | a' :: l', a :: l =>
    if fits a' a then (a :: ·) <$> keepFaults fits l' l else ({ a with p := 0 } :: ·) <$> keepFaults fits (a' :: l') l

/-- The same for all operations. -/
def keepOps (fits : Fault → Fault → Bool) (ops' ops : List Op) : Option (List Op) := Id.run do
  let mut rest := ops'
  let mut out := #[]
  for op in ops do
    if let .noise l := op then
      let kept := if let .noise l' :: _ := rest then keepFaults fits l' l else none
      if kept.isSome then rest := rest.tail
      out := out.push (.noise (kept.getD (l.map fun a => { a with p := 0 })))
    else
      unless rest.head? = some op do return none
      rest := rest.tail
      out := out.push op
  return if rest.isEmpty then some out.toList else none

/-- Read a circuit that has the operations of `F`, but lacks some of the faults.  They get the probability zero.  All others
must have the same probability as in `F`, up to a rounding error, and the result has the exact numbers of `F`. -/
def readPart (F : Circuit) (file : TSyntax `str) : CommandElabM Circuit := do
  let V ← readCircuit file
  let fits := isFault V.den F.den
  if let some ops := keepOps fits V.ops F.ops then
    if V.detectors = F.detectors && V.observables = F.observables then return { F with ops }
  -- what is wrong?
  for ((op, op'), i) in (F.ops.zip (← readOther F file).ops).zipIdx do
    if let (.noise l, .noise l') := (op, op') then
      if let some (a, a') := (l.zip l').find? fun (a, a') => a'.p ≠ 0 && !fits a' a then
        let (p', p) := (mkRat a'.p V.den, mkRat a.p F.den)
        throwErrorAt file "{file}: the fault {faultText a} at operation {i} has the probability {p'} instead of {p}"
  throwErrorAt file "{file}: this is not a part of the other circuit"

/-- Give `C'` the operations of `C`.  The faults that it lacks get the probability zero. -/
def fitTo (C C' : Circuit) : CommandElabM Circuit := do
  unless C'.detectors = C.detectors && C'.observables = C.observables do
    throwError "the circuits have different detectors or observables"
  match align 0 C'.ops C.ops with
  | .ok ops => return { C' with ops }
  | .error e => throwError e

/-! ## The circuit with the hidden faults -/

/-- Choose some of these faults that do together what `a` does.  The answer tells for each of them whether it is chosen.  The
last one in the list occurs first.  The lists of qubits and results of the chosen faults must be the pieces of those of `a`,
from the first to the last one, because the kernel compares the lists entry by entry (`Remains.hide`). -/
def choose : List Fault → Fault → Option (List Bool)
  | [], a => if a.x.isEmpty && a.z.isEmpty && a.m.isEmpty then some [] else none
  | g :: l, a =>
    if g.x.isPrefixOf a.x && g.z.isPrefixOf a.z && g.m.isPrefixOf a.m then
      (true :: ·) <$> choose l { a with x := a.x.drop g.x.length, z := a.z.drop g.z.length, m := a.m.drop g.m.length }
    else (false :: ·) <$> choose l a

/-- Some of the faults from which `choose` makes all others.  The faults are tried from the smallest to the largest one, and
only those are taken that cannot be made from the ones before.  The answer has the last one first. -/
def generators (l : List Fault) : List Fault :=
  let size (a : Fault) := a.x.length + a.z.length + a.m.length
  (l.mergeSort fun a b => size a ≤ size b).foldl (init := []) fun found a =>
    if (choose found a).isSome then found else { a with p := 1 } :: found

/-- The faults of an operation of `F` that have the probability zero in `V`. -/
def hiddenOf : Op → Op → List Fault
  | .noise l, .noise l' => (l.zip l').filterMap fun (a, a') => if a'.p = 0 && a.p ≠ 0 then some a else none
  | _, _ => []

/-- What the third circuit has for an operation with the hidden faults `found` (see `generators`). -/
def thirdOf (op : Op) (found : List Fault) : List Op := match op with
  | .noise _ => found.reverse.map fun a => .noise [a]
  | _ => [op]

/-! ## Patterns -/

/-- The numbers of qubits and results in an operation. -/
def placesOf (op : Op) : List Nat := List.eraseDups <| match op with
  | .H q | .S q | .R q => [q]
  | .CX a b | .CZ a b | .M a b => [a, b]
  | .noise l => l.flatMap fun a => a.x ++ a.z ++ a.m

/-- The operation at other places. -/
def movedTo (f : Nat → Nat) : Op → Op
  | .H q => .H (f q)
  | .S q => .S (f q)
  | .CX a b => .CX (f a) (f b)
  | .CZ a b => .CZ (f a) (f b)
  | .R q => .R (f q)
  | .M q i => .M (f q) (f i)
  | .noise l => .noise (l.map fun a => { a with x := a.x.map f, z := a.z.map f, m := a.m.map f })

/-- `Runs ops .none k (PauliFrame.none.hit a)`, where the operations are `found`, one fault after the other, and those that
`choose` has chosen occur. -/
def runExpr (found : List Fault) (chosen : List Bool) (a : Fault) : Expr :=
  let op := mkConst ``Op
  let hit (s : Expr) (a : Fault) := mkApp2 (mkConst ``PauliFrame.hit) s (faultExpr a)
  let last := hit (mkConst ``PauliFrame.none) a
  let rec go (s : Expr) : List (Fault × Bool) → Expr × Expr × Nat
    | [] => (nil op, mkApp (mkConst ``Runs.done) s, 0)
    | (g, chosen) :: rest =>
      let (ops, run, k) := go (if chosen then hit s g else s) rest
      let l := listOf (mkConst ``Fault) [faultExpr g]
      let here := mkApp (mkConst ``Op.noise) l
      let ops' := mkApp3 (mkConst ``List.cons [0]) op here ops
      if chosen then
        let listed := mkApp3 (mkConst ``List.Mem.head [0]) (mkConst ``Fault) (faultExpr g) (nil (mkConst ``Fault))
        let possible := mkConst ``Nat.one_pos
        (ops', mkAppN (mkConst ``Runs.fault) #[l, ops, s, last, lit k, faultExpr g, listed, possible, run], k + 1)
      else (ops', mkAppN (mkConst ``Runs.step) #[here, ops, s, last, lit k, run], k)
  (go (mkConst ``PauliFrame.none) (found.zip chosen).reverse).2.1

/-- `Remains h l l'` for the noise `l` of the full circuit and `l'` of the visible one, where `h` has the faults `found`. -/
def remainsExpr (found : List Fault) (l l' : List Fault) (h : Expr) : Expr :=
  let list (l : List Fault) := listOf (mkConst ``Fault) (l.map faultExpr)
  match l, l' with
  | a :: l, a' :: l' =>
    let rest := remainsExpr found l l' h
    if a = a' then mkAppN (mkConst ``Remains.keep) #[h, faultExpr a, list l, list l', rest] else
      let chosen := (choose found a).getD []
      mkAppN (mkConst ``Remains.hide) #[h, faultExpr a, faultExpr a', list l, list l', lit (chosen.count true),
        mkApp2 (mkConst ``Eq.refl [1]) nat (lit 0), runExpr found chosen a, rest]
  | _, _ => mkApp (mkConst ``Remains.done) h

/-- The pattern for the operation `f` of the full circuit and `v` of the visible one.  The numbers `A` and `B` stand for the
places. -/
def patternExpr (A B : Nat) (f v : Op) (found : List Fault) : Expr :=
  let op := mkConst ``Op
  let fault := mkConst ``Fault
  let ops := mkApp (mkConst ``List [0]) op
  -- turn the places into variables, with `n` more variables inside of them
  let inside (n : Nat) (e : Expr) : Expr := e.replace fun e =>
    if e == lit A then some (.bvar (n + 1)) else if e == lit B then some (.bvar n) else none
  let places (e : Expr) : Expr := .lam `a nat (.lam `b nat e .default) .default
  let third := (thirdOf f found).foldr (fun g rest => mkApp3 (mkConst ``List.cons [0]) op (opExpr g) rest)
  let lists := #[.bvar 3, .bvar 2, .bvar 1]
  let proof := match f, v with
    | .noise l, .noise l' =>
      let list (l : List Fault) := listOf fault (l.map faultExpr)
      if l = l' then mkAppN (mkConst ``Split.keep) (#[list l] ++ lists ++ #[.bvar 0]) else
        let set := mkApp (mkConst ``List [0]) fault
        let h := listOf set (found.reverse.map fun g => list [g])
        let remains := remainsExpr found l l' (mkApp4 (mkConst ``List.map [0, 0]) set op (mkConst ``Op.noise) h)
        mkAppN (mkConst ``Split.noise) (#[list l, list l', h] ++ lists ++ #[remains, .bvar 0])
    | _, _ => mkAppN (mkConst ``Split.same) (#[opExpr f] ++ lists ++ #[.bvar 0])
  mkAppN (mkConst ``Pattern.mk) #[places (inside 0 (opExpr f)), places (inside 0 (opExpr v)),
    places (.lam `H ops (inside 1 (third (.bvar 0))) .default),
    places (.lam `F ops (.lam `V ops (.lam `H ops (.lam `rest (mkApp3 (mkConst ``Split) (.bvar 2) (.bvar 1) (.bvar 0))
      (inside 4 proof) .default) .implicit) .implicit) .implicit)]

/-- The circuit with the hidden faults, as `loadSteps` finds it, and some numbers for the messages. -/
structure Plan where
  /-- The operations of the circuit with the hidden faults, cut into stretches like the other two circuits. -/
  cut : Array (List Op) := #[]
  /-- For each of these operations, the number of the operation of the full circuit from which it comes. -/
  origin : Array Nat := #[]
  /-- Number of different patterns, and of hidden faults. -/
  patterns : Nat := 0
  hidden : Nat := 0

/-- Define the patterns `full.pattern0`, `full.pattern1`, …, and the steps `full.steps0`, `full.steps1`, … of the stretches.
-/
def loadSteps (full : Name) (F V : Circuit) : CommandElabM Plan := do
  -- two numbers that do not occur in the circuit
  let A := F.ops.foldl (fun t op => (placesOf op).foldl max t) F.den + 1
  let B := A + 1
  let mut known : Std.HashMap (Op × Op) (Nat × List Fault) := {}
  let mut plan : Plan := {}
  let mut rest := F.ops.zip V.ops
  let mut n := 0
  for part in stretchesOf F do
    let mut mine := #[]
    let mut third := #[]
    for (f, v) in rest.take part.length do
      let places := placesOf f
      let few := places.length ≤ 2
      let (a, b) := if few then (places.getD 0 0, places.getD 1 0) else (0, 0)
      let there (op : Op) := if few then movedTo (fun q => if q = a then A else B) op else op
      let back (op : Op) := if few then movedTo (fun q => if q = A then a else b) op else op
      let key := (there f, there v)
      let (i, found) ← match known[key]? with
        | some old => pure old
        | none =>
          let found := generators (hiddenOf key.1 key.2)
          define (item full "pattern" known.size) (mkConst ``Pattern) (patternExpr A B key.1 key.2 found)
          let new := (known.size, found)
          known := known.insert key new
          pure new
      mine := mine.push (mkApp3 (mkConst ``Steps.step) (mkConst (item full "pattern" i)) (lit a) (lit b))
      for op in thirdOf key.1 found do
        third := third.push (back op)
        plan := { plan with origin := plan.origin.push n }
      plan := { plan with hidden := plan.hidden + (hiddenOf f v).length }
      n := n + 1
    rest := rest.drop part.length
    define (item full "steps" plan.cut.size) (mkConst ``Steps) (mine.foldr mkApp (mkConst ``Steps.done))
    plan := { plan with cut := plan.cut.push third.toList }
  return { plan with patterns := known.size }

/-! ## The theorems -/

/-- Why the faults of `H` are not hidden: the last one that flips something, and what it flips. -/
def blame (H : Circuit) (plan : Plan) : Except String String := do
  let count := H.detectors.length
  let look (cut : Array (List Op)) :=
    findStretches { H with ops := cut.toList.flatten } 8 (2 ^ (count + H.observables.length) - 1) #[] true cut
  let last (R : Found) (n : Nat) := ((List.range n).reverse.find? fun j => !R.stretches[j]!.hints.isEmpty).getD 0
  let j := last (← look plan.cut) plan.cut.size
  let mine := plan.cut[j]!
  -- the same for the operations of this stretch
  let tail := (plan.cut.extract (j + 1) plan.cut.size).toList.flatten
  let R ← look ((mine.map ([·])).toArray.push tail)
  let i := last R mine.length
  let e := R.edges[R.stretches[i]!.hints.headD 0]!
  let (obs, dets) := (bitsOf (e >>> 64)).partition (· ≥ count)
  let names (kind : String) (l : List Nat) := l.map fun d => s!"{kind} {d}"
  let flips := ", ".intercalate (names "detector" dets ++ names "observable" (obs.map (· - count)))
  let before := (plan.cut.extract 0 j).foldl (fun n l => n + l.length) 0
  let fault := match mine[i]! with | .noise [a] => faultText a | op => reprStr op
  return s!"the fault {fault} at operation {plan.origin[before + i]!} is left out, but it flips {flips}"

/-- Prove `full.same`.  The circuit `F` and its visible part `V` have the same operations, detectors and observables.  The
answer is a summary. -/
def loadHidden (full sample : Name) (F V : Circuit) : CommandElabM String := do
  let start ← IO.monoMsNow
  loadOps full F
  loadOps sample V
  let plan ← loadSteps full F V
  let steps ← IO.monoMsNow
  let H := { F with den := 1, ops := plan.cut.toList.flatten }
  let third := full ++ `hidden
  let rows ← loadSymptomsOf third H #[] plan.cut
  unless rows.isEmpty do throwError match blame H plan with | .ok why => why | .error e => e
  let quiet ← IO.monoMsNow
  -- the operations of the three circuits
  let op := mkConst ``Op
  let names := #[full, sample, third]
  let split (lists : Array Expr) := mkAppN (mkConst ``Split) lists
  let mut proof := mkConst ``Split.done
  let mut rest := names.map fun _ => nil op
  for j in (List.range plan.cut.size).reverse do
    let parts := names.map fun n => mkConst (item n "ops" j)
    let mine := item full "split" j
    prove mine (split parts) (mkApp (mkConst ``Steps.split) (mkConst (item full "steps" j)))
    proof := mkAppN (mkConst ``Split.append) (parts ++ rest ++ #[mkConst mine, proof])
    rest := (parts.zip rest).map fun (l, l') => append op l l'
  prove (full ++ `split) (split (names.map fun n => mkConst (n ++ `ops))) proof
  -- the circuits
  let id (n : Name) := mkIdent (`_root_ ++ n)
  elabCommand <| ← `(/-- The faults that were left out flip nothing, not even together. -/
    theorem $(id (full ++ `quiet)) : Circuit.Quiet $(id (third ++ `circuit)) :=
      Circuit.quiet_of_symptoms (price := fun r i => r * $(id (third ++ `price)) i) (by decide) $(id (third ++ `weaker)))
  let circuits := names.map fun n => mkConst (n ++ `circuit)
  let sets := mkApp (mkConst ``List [0]) (mkApp (mkConst ``List [0]) nat)
  let refl (ty : Expr) (f : Name) := mkApp2 (mkConst ``Eq.refl [1]) ty (mkApp (mkConst f) circuits[0]!)
  let same := refl sets ``Circuit.detectors
  let same' := refl sets ``Circuit.observables
  let rate (C : Expr) := mkApp2 (mkConst ``Circuit.ler) C (.bvar 0)
  prove (full ++ `same) (.forallE `D (.forallE `s nat nat .default)
      (mkApp3 (mkConst ``Eq [1]) (mkConst ``Rat) (rate circuits[0]!) (rate circuits[1]!)) .default)
    (mkAppN (mkConst ``Circuit.ler_hidden) (circuits ++ #[mkConst (full ++ `split), mkConst (full ++ `quiet),
      refl nat ``Circuit.den, same, same', same, same']))
  liftCoreM <| addDocStringCore (full ++ `same)
    "Leaving out the faults that flip nothing does not change the logical error rate."
  let why := if plan.hidden = 0 then s!"{sample} has all faults of {full}" else
    s!"the {plan.hidden} faults that {sample} lacks flip nothing"
  return s!"{why}, so both have the same logical error rate; {plan.patterns} patterns of operations, {""
    }{plan.cut.size} stretches; milliseconds: operations {steps - start}, hidden faults {quiet - steps}, {""
    }comparison {(← IO.monoMsNow) - quiet}"

/-- Prove `full.stratified` from `sample.stratified`. -/
def carryBack (full sample : Name) : CommandElabM Unit := liftTermElabM do
  let known := sample ++ `stratified
  Meta.forallTelescope (← getConstInfo known).type fun xs _ => do
    -- the last assumption says that the logical error rate of the visible circuit is large
    let some large := xs.back? | throwError "{known} has another form than expected"
    let xs := xs.pop
    let some (_, _, _, rate) := (← Meta.inferType large).app4? ``LT.lt | throwError "{known} has another form than expected"
    let (``Circuit.ler, #[_, D]) := rate.getAppFnArgs | throwError "{known} has another form than expected"
    let proof ← Meta.mkAppM ``Circuit.of_same #[mkApp (mkConst (full ++ `same)) D, mkAppN (mkConst known) xs]
    let type ← instantiateMVars (← Meta.mkForallFVars xs (← Meta.inferType proof))
    let value ← instantiateMVars (← Meta.mkLambdaFVars xs proof)
    addDecl <| .thmDecl { name := full ++ `stratified, levelParams := [], type, value }
  addDocStringCore (full ++ `stratified)
    "If the logical error rate were larger, so few failures in so many runs with many faults would be unlikely."

/-- Prove that leaving out some faults does not change the logical error rate: `full.same`. -/
elab "circuit_hidden " full:ident stim:str " from " sample:ident visible:str : command => atomically <| withLargeProofs do
  let ns ← getCurrNamespace
  let F ← readCircuit stim
  logInfo (← loadHidden (ns ++ full.getId) (ns ++ sample.getId) F (← readPart F visible))

/-- The same for the circuit of some samples, and a limit for the logical error rate of the full one: `full.stratified`. -/
elab "stratified_certificate " full:ident stim':str " from " sample:ident visible:str " from " run:ident stim:str
    t:num shots:num failures:num δ:str : command => atomically <| withLargeProofs do
  let ns ← getCurrNamespace
  let C ← readCircuit stim
  let own ← readCircuit stim'
  let V ← fitTo C (← readPart own visible)
  loadStrata sample (fun _ => return V) run stim t.getNat shots.getNat failures.getNat δ
  logInfo (← loadHidden (ns ++ full.getId) (ns ++ sample.getId) (← fitTo C own) V)
  carryBack (ns ++ full.getId) (ns ++ sample.getId)

end Load
end LerProof
