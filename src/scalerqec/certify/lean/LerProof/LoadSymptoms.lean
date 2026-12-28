import LerProof.LoadCircuit
import LerProof.SoundSymptoms
/-!
# The symptoms of a circuit

The command `circuit_symptoms name "circuit.stim"` lists the different effects that single faults of the circuit have, adds
up the probabilities behind each of them, and has the kernel check the list:

* `name.symptoms : Graph` has a row for each symptom: a numerator, the detectors and the observables.  The numerator is the
  sum of the probabilities of all faults with this symptom, times the denominator of the circuit;
* `name.dets`, `name.obs` and `name.price` are the same data as masks and as fractions.  The price of a symptom is an upper
  bound for its probability, and it can be larger than one;
* `name.noise : Symptoms name.circuit name.dets name.obs name.price` says that they describe the circuit;
* `name.weaker` says the same about circuits with weaker noise: if no fault is more than `r` times as likely, the prices are
  `r * name.price i`.

The circuit `name.circuit` is defined unless `stim_circuit` or `circuit_certificate` has done it with the same file.

If `name.graph` has been defined by `matching_graph name "graph.txt"`, then `circuit_symptoms name "circuit.stim"
"graph.txt"` connects the symptoms with its edges.  The first symptoms are the edges of the graph, in the same order, and the
kernel checks of which edges the others are made:

* `name.made : Made name.graph name.parts name.dets name.obs`, see `Rules`;
* `name.same : name.dets = name.graph.map Edge.dets ∧ name.obs = name.graph.map Edge.obs` if there are no others.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command

deriving instance Inhabited for Edge

/-- Numbers between bars. -/
def fields (l : String) : Option (List (List Nat)) :=
  (l.splitOn "|").mapM fun f => ((f.trimAscii.toString.splitOn " ").filter (· ≠ "")).mapM (·.toNat?)

/-- The edges in a file with one line `weight | detectors | observables` for each. -/
def readGraph (path : StrLit) : CommandElabM (Array Edge) := do
  let mut out := #[]
  for l in (← IO.FS.readFile path.getString).splitOn "\n" do
    if l.trimAscii.toString ≠ "" then
      let some [[w], D, L] := fields l | throwErrorAt path "bad edge {l}"
      out := out.push { w, D, L }
  return out

/-- Edges that flip the detectors `D` and the observables `O` together, such that no two of them share a detector.  The list
`near[d]` has the edges at detector `d`, and the last list those without a detector. -/
partial def splitUp (near : Array (List Nat)) (G : Array Edge) (D O : Nat) : Option (List Nat) :=
  match bitsOf D with
  | [] => if O = 0 then some [] else (near.back!.find? fun j => G[j]!.obs = O).map ([·])
  | d :: _ => near[d]!.findSome? fun j =>
    let g := G[j]!
    if g.dets &&& D = g.dets then (splitUp near G (D ^^^ g.dets) (O ^^^ g.obs)).map (j :: ·) else none

/-- Have the kernel put the names of these sets, numbered from `d` on, into the lanes of their results.  The numbers with all
lanes are large, and the kernel keeps every number that it meets, so each theorem changes at most `most` lanes.  Returns the
number at the end, the lanes, and the proof of `Collected`. -/
def loadCollected (sub : Name) (stem : String) (K most : Nat) (sets : List (List Nat)) (d : Nat) (R : Expr)
    (lanes : Array Nat) : CommandElabM (Expr × Array Nat × Expr) := do
  let mut groups := #[#[]]
  let mut changes := 0
  for l in sets do
    if changes + l.length > most && !groups.back!.isEmpty then
      groups := groups.push #[]
      changes := 0
    groups := groups.modify (groups.size - 1) (·.push l)
    changes := changes + l.length
  let sweep := mkConst (sub ++ `sweep)
  let set := mkApp (mkConst ``List [0]) nat
  let mut (d, R, lanes, steps) := (d, R, lanes, #[])
  for h : j in [0:groups.size] do
    let before := #[lit d, R]
    for l in groups[j] do
      for i in l do lanes := xorAt lanes i (mark d)
      d := d + 1
    let mine := item sub stem j
    define mine (mkApp (mkConst ``List [0]) set) (listOf set (groups[j].map natList).toList)
    define (mine ++ `lanes) nat (lit (lanesOf K lanes))
    R := mkConst (mine ++ `lanes)
    evaluate (mine ++ `read) (mkAppN (mkConst ``Sweep.collectOk) (#[sweep, mkConst mine] ++ before ++ #[lit d, R]))
    steps := steps.push (mine, before ++ #[lit d, R])
  let last := #[lit d, R]
  let mut proof := mkAppN (mkConst ``Sweep.Collected.done) (#[sweep] ++ last)
  let mut rest := nil set
  for (mine, numbers) in steps.reverse do
    proof := mkAppN (mkConst ``Sweep.Collected.more)
      (#[sweep, mkConst mine, rest] ++ numbers ++ last ++ #[mkConst (mine ++ `read), proof])
    rest := append set (mkConst mine) rest
  return (R, lanes, proof)

/-- Define `base.circuit`, list its symptoms, and prove `base.noise` and `base.weaker`.  The first symptoms are the `edges`,
in the same order, whether some fault flips them or not.  Returns the list `base.symptoms`.  The operations are cut into
stretches as in `cut`. -/
def loadSymptomsOf (base : Name) (C : Circuit) (edges : Array Edge) (cut : Array (List Op) := stretchesOf C) :
    CommandElabM (Array Edge) := do
  let count := C.detectors.length
  let w := ((C.ops.length + 1) * C.den).log2 / 8 * 8 + 8
  let codes := edges.map fun g => namesOf g.D ^^^ namesOf (g.L.map (count + ·))
  let R ← match findStretches C w (2 ^ (count + C.observables.length) - 1) codes true cut with
    | .ok R => pure R
    | .error e => throwError e
  let sub := base ++ `pass
  let c (a : Name) := mkConst (base ++ a)
  let sweep := mkConst (sub ++ `sweep)
  let edge := mkConst ``Edge
  define (sub ++ `sweep) (mkConst ``Sweep) (mkAppN (mkConst ``Sweep.mk) #[lit R.K, lit R.w, lit count, lit R.keep,
    lit R.results, treeOf nat (R.edges.map lit) 0 R.edges.size, lit 0])
  let (accs, n) ← loadStretches base sub C R cut
  -- the results of the measurements
  let most := 2 ^ 31 / (R.results.log2 + 1) + 1
  let results := 1 + (C.detectors ++ C.observables).foldl (fun t l => l.foldl max t) 0
  let (R₁, lanes, first) ← loadCollected sub "detectors" R.K most C.detectors 0 (lit 0) (Array.replicate results 0)
  let (_, _, second) ← loadCollected sub "observables" R.K most C.observables count R₁ lanes
  evaluate (sub ++ `wide) (mkApp2 (mkConst ``Sweep.wideOk) sweep (c `circuit))
  prove (sub ++ `read) (mkApp2 (mkConst ``Sweep.Read) sweep (c `circuit)) (mkAppN (mkConst ``Sweep.Read.intro)
    #[sweep, c `circuit, R₁, lit (count + C.observables.length), mkConst (sub ++ `wide), first, second])
  -- the list
  let rows : Array Edge := R.edges.mapIdx fun i e =>
    let (L, D) := (bitsOf (e >>> 64)).partition (· ≥ count)
    { w := R.accounts[i]!, D, L := L.map (· - count) }
  let (parts, all) ← pieces sub "symptoms" edge (rows.map edgeExpr) longSize
  define (base ++ `symptoms) (mkConst ``Graph) all
  let G := c `symptoms
  let m := lit rows.size
  define (sub ++ `sum) nat (lit (lanesOf R.w R.accounts))
  let A := mkConst (sub ++ `sum)
  let mut proof := mkApp3 (mkConst ``Sweep.Rows.done) sweep A m
  let mut tail := nil edge
  for j in (List.range parts.size).reverse do
    let lo := lit (j * longSize)
    let hi := lit (min rows.size ((j + 1) * longSize))
    evaluate (item sub "rows" j) (mkAppN (mkConst ``Sweep.rowsOk) #[sweep, A, hi, parts[j]!, lo])
    proof := mkAppN (mkConst ``Sweep.Rows.more)
      #[sweep, A, m, lo, hi, parts[j]!, tail, mkConst (item sub "rows" j), proof]
    tail := append edge parts[j]! tail
  prove (sub ++ `rows) (mkAppN (mkConst ``Sweep.Rows) #[sweep, A, m, lit 0, G]) proof
  evaluate (sub ++ `accounts) (mkAppN (mkConst ``Sweep.accountsOk) #[sweep, A, m, lit C.den, n, accs])
  -- what it means
  let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
  let of (a : Name) := mkIdent (`_root_ ++ sub ++ a)
  let masks (f : Name) := mkApp4 (mkConst ``List.map [0, 0]) edge nat (mkConst f) G
  define (base ++ `dets) (mkApp (mkConst ``List [0]) nat) (masks ``Edge.dets)
  define (base ++ `obs) (mkApp (mkConst ``List [0]) nat) (masks ``Edge.obs)
  define (base ++ `price) (.forallE `i nat (mkConst ``Rat) .default) (mkApp2 (mkConst ``priceOf) G (lit C.den))
  elabCommand <| ← `(/-- The symptoms describe all circuits with weaker noise. -/
    theorem $(id `weaker) {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {C : Circuit} (weak : Circuit.Below C r $(id `circuit)) :
        Symptoms C $(id `dets) $(id `obs) (fun i => r * $(id `price) i) :=
      Sweep.symptoms $(of `read) $(of `rows) $(of `accounts) $(of `stretches) h₀ h₁ weak)
  elabCommand <| ← `(/-- The symptoms describe the circuit. -/
    theorem $(id `noise) : Symptoms $(id `circuit) $(id `dets) $(id `obs) $(id `price) :=
      Circuit.Coupling.weaken ($(id `weaker) (by decide) (by decide) (Circuit.below_self (by decide +kernel)))
        (fun _ _ _ shows => shows) fun i => by rw [Rat.one_mul]; exact Rat.le_refl)
  return rows

/-- `loadSymptomsOf` for a Stim file.  Returns the circuit and the list `base.symptoms`. -/
def loadSymptoms (base : Name) (stim : StrLit) (edges : Array Edge) : CommandElabM (Circuit × Array Edge) := do
  match Stim.readStim (← IO.FS.readFile stim.getString) with
  | .ok C => return (C, ← loadSymptomsOf base C edges)
  | .error e => throwError "{stim}: {e}"

/-- After `loadSymptoms` with the `edges` of `base.graph`, find out of which edges the other symptoms are made.  This proves
`base.made`, and `base.same` if there are no others. -/
def loadMade (base : Name) (C : Circuit) (edges rows : Array Edge) : CommandElabM Unit := do
  let sub := base ++ `pass
  let c (a : Name) := mkConst (base ++ a)
  let H (a : Name) := mkConst (sub ++ a)
  let count := C.detectors.length
  let mut near := Array.replicate (count + 1) []
  for h : j in [0:edges.size] do
    for d in (if edges[j].D.isEmpty then [count] else edges[j].D) do near := near.modify d (j :: ·)
  let mut more := #[]
  for g in rows.extract edges.size rows.size do
    let some l := splitUp near edges g.dets g.obs
      | throwError "no edges of the graph flip together the detectors {g.D} and the observables {g.L}, as some fault does"
    more := more.push (natList l)
  let n := lit edges.size
  let m := lit rows.size
  let list := mkApp (mkConst ``List [0]) nat
  define (sub ++ `more) (mkApp (mkConst ``List [0]) list) (listOf list more.toList)
  evaluate (sub ++ `edges) (mkAppN (mkConst ``Sweep.edgesOk) #[H `sweep, n, c `graph, lit 0])
  evaluate (sub ++ `parts) (mkAppN (mkConst ``Sweep.partsOk) #[H `sweep, n, m, H `more, n])
  define (base ++ `parts) list (mkApp2 (mkConst ``Sweep.partsOf) n (H `more))
  prove (base ++ `made) (mkAppN (mkConst ``Made) #[c `graph, c `parts, c `dets, c `obs]) (mkAppN (mkConst ``Sweep.made)
    #[H `sweep, H `sum, n, m, c `symptoms, c `graph, H `more, H `rows, H `edges, H `parts])
  if more.isEmpty then
    let equal (a : Name) (f : Name) := mkApp3 (mkConst ``Eq [1]) list (c a)
      (mkApp4 (mkConst ``List.map [0, 0]) (mkConst ``Edge) nat (mkConst f) (c `graph))
    prove (base ++ `same) (mkApp2 (mkConst ``And) (equal `dets ``Edge.dets) (equal `obs ``Edge.obs))
      (mkAppN (mkConst ``Sweep.same) #[H `sweep, H `sum, m, c `symptoms, c `graph, H `rows, H `edges])

elab "circuit_symptoms " name:ident stim:str graph:(ppSpace str)? : command => atomically do
  let base := (← getCurrNamespace) ++ name.getId
  let start ← IO.monoMsNow
  let edges ← match graph with
    | some path => readGraph path
    | none => pure #[]
  let (C, rows) ← loadSymptoms base stim edges
  if let some path := graph then
    unless (← getEnv).contains (base ++ `graph) do throwErrorAt path "first use matching_graph {name} {path}"
    loadMade base C edges rows
  let link := if graph.isNone then "" else s!", made of the {edges.size} edges of the graph"
  logInfo m!"{rows.size} symptoms of {C.ops.length} operations{link}, {(← IO.monoMsNow) - start} ms"

end LerProof.Load
