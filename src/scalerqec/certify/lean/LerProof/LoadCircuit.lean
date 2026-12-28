import LerProof.Load
import LerProof.Stim
import LerProof.SoundOrder
import LerProof.Faults
/-!
# Loading a circuit

This file goes backwards through a Stim circuit, finds what each fault flips, and has the kernel repeat this pass.  The
symptoms of a circuit (`LoadSymptoms`) and the exact results for small circuits (`LoadExact`) are based on it.

`loadDenseCircuit` uses it for certificates with complete tables, which have an entry for every pair of nodes.  This is the
older format.  Certificates with local tables serve much larger circuits, see `LoadLocal`.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command

deriving instance Inhabited for Op

/-- XOR of the names in a list. -/
def namesOf (l : List Nat) : Nat := l.foldl (fun x d => x ^^^ mark d) 0

def lanesOf (K : Nat) (a : Array Nat) : Nat := joined a 0 a.size
where
  /-- Lanes `lo … hi-1`, combined in halves. -/
  joined (a : Array Nat) (lo hi : Nat) : Nat :=
    if hi ≤ lo then 0 else if hi = lo + 1 then a[lo]! else
      let mid := (lo + hi) / 2
      joined a lo mid + joined a mid hi <<< (K * (mid - lo))
  termination_by hi - lo

/-- State of the backward pass, with a number for each qubit. -/
structure Pass where
  X : Array Nat
  Z : Array Nat
  /-- What the edges flip, and the number of the edge that does this. -/
  names : Array Nat
  numbers : Std.HashMap Nat Nat
  hints : List Nat := []
  accounts : Array Nat

def xorAt (a : Array Nat) (i v : Nat) : Array Nat := a.modify i (· ^^^ v)

/-- One operation, backwards.  A fault must do what some edge does, unless new edges are welcome. -/
def Pass.back (results : Array Nat) (grow : Bool) (op : Op) (s : Pass) : Except String Pass := do
  match op with
  | .H q => return { s with X := s.X.set! q s.Z[q]!, Z := s.Z.set! q s.X[q]! }
  | .S q => return { s with X := xorAt s.X q s.Z[q]! }
  | .CX a b => return { s with X := xorAt s.X a s.X[b]!, Z := xorAt s.Z b s.Z[a]! }
  | .CZ a b => return { s with X := xorAt (xorAt s.X a s.Z[b]!) b s.Z[a]! }
  | .R q => return { s with X := s.X.set! q 0, Z := s.Z.set! q 0 }
  | .M q i => return { s with X := xorAt s.X q results[i]! }
  | .noise faults =>
    let mut s := s
    for a in faults do
      let e := a.m.foldl (fun v i => v ^^^ results[i]!) (a.z.foldl (fun v q => v ^^^ s.Z[q]!)
        (a.x.foldl (fun v q => v ^^^ s.X[q]!) 0))
      if e ≠ 0 then
        if !s.numbers.contains e then
          unless grow do throw s!"a fault does what no edge of the graph does: {repr a}"
          s := { s with names := s.names.push e, numbers := s.numbers.insert e s.names.size, accounts := s.accounts.push 0 }
        let i := s.numbers[e]!
        s := { s with accounts := s.accounts.modify i (· + a.p), hints := i :: s.hints }
    return s

def faultExpr (a : Fault) : Expr := mkAppN (mkConst ``Fault.mk) #[lit a.p, natList a.x, natList a.z, natList a.m]

/-- An operation as a term, with the names for common noise. -/
def opExpr (op : Op) : Expr :=
  let two (c : Name) (a b : Nat) : Expr := mkApp2 (mkConst c) (lit a) (lit b)
  let plain (l : List Fault) : Expr := mkApp (mkConst ``Op.noise) (listOf (mkConst ``Fault) (l.map faultExpr))
  match op with
  | .H q => mkApp (mkConst ``Op.H) (lit q)
  | .S q => mkApp (mkConst ``Op.S) (lit q)
  | .CX a b => two ``Op.CX a b
  | .CZ a b => two ``Op.CZ a b
  | .R q => mkApp (mkConst ``Op.R) (lit q)
  | .M q i => two ``Op.M q i
  | .noise l => match l with
    | [⟨p, [q], [], []⟩] => two ``Op.flipX p q
    | [⟨p, [], [q], []⟩] => two ``Op.flipZ p q
    | [⟨p, [], [], [i]⟩] => two ``Op.flipM p i
    | [⟨p, [q], [], []⟩, _, _] => if op = .depolarize1 p q then two ``Op.depolarize1 p q else plain l
    | ⟨p, [b], [], []⟩ :: _ :: _ :: ⟨_, [a], [], []⟩ :: _ =>
      if op = .depolarize2 p a b then mkApp3 (mkConst ``Op.depolarize2) (lit p) (lit a) (lit b) else plain l
    | _ => plain l

/-- Number of faults in one stretch of the circuit. -/
def stretchSize : Nat := 600

/-- Cut a circuit into stretches, starting from its end. -/
def stretchesOf (C : Circuit) : Array (List Op) := Id.run do
  let mut out := #[]
  let mut ops := []
  let mut size := 0
  for op in C.ops.reverse do
    ops := op :: ops
    size := size + (match op with | .noise l => l.length | _ => 1)
    if size ≥ stretchSize then
      out := out.push ops
      ops := []; size := 0
  return (if ops.isEmpty then out else out.push ops).reverse

/-- Define `name.circuit` and its stretches `name.ops0`, `name.ops1`, …, unless an earlier command has done it for the same
circuit.  The operations are cut into stretches as in `cut`. -/
def loadOps (base : Name) (C : Circuit) (cut : Array (List Op) := stretchesOf C) : CommandElabM Unit := do
  let op := mkConst ``Op
  let ops := mkApp (mkConst ``List [0]) op
  let parts := cut.mapIdx fun j l => (item base "ops" j, ops, listOf op (l.map opExpr))
  let sets (l : List (List Nat)) := listOf (mkApp (mkConst ``List [0]) nat) (l.map natList)
  let all := parts ++ #[(base ++ `ops, ops, parts.foldr (fun p l => append op (mkConst p.1) l) (nil op)),
    (base ++ `circuit, mkConst ``Circuit, mkAppN (mkConst ``Circuit.mk)
      #[lit C.den, mkConst (base ++ `ops), sets C.detectors, sets C.observables])]
  let env ← getEnv
  if env.contains (base ++ `circuit) then
    for (n, _, v) in all do
      unless ((env.find? n).bind (·.value?)) == some v do
        throwError "{base ++ `circuit} is another circuit, or another command has read it in another way: use a new name"
  else for (n, t, v) in all do define n t v

/-- A stretch of the circuit with the sets before it. -/
structure Stretch where
  size : Nat
  X : Nat
  Z : Nat
  hints : List Nat
  account : Nat
deriving Inhabited

/-- What the backward pass finds. -/
structure Found where
  K : Nat
  w : Nat
  keep : Nat
  results : Nat
  edges : Array Nat
  accounts : Array Nat
  stretches : Array Stretch

/-- Go backwards through the circuit.  The accounts are `w` bits wide, and `keep` tells which detectors are followed.  The
stretches are returned in the order of the circuit, and `cut` has their operations. -/
def findStretches (C : Circuit) (w keep : Nat) (edges : Array Nat) (grow : Bool)
    (cut : Array (List Op) := stretchesOf C) : Except String Found := do
  let all := C.detectors ++ C.observables
  let K := (all.length + 64 + 7) / 8 * 8
  let top (f : Op → Nat) : Nat := C.ops.foldl (fun t op => max t (f op)) 0
  let most (l : List Nat) : Nat := l.foldl max 0
  let qubits := 1 + top fun
    | .H q | .S q | .R q | .M q _ => q
    | .CX a b | .CZ a b => max a b
    | .noise l => most (l.map fun a => max (most a.x) (most a.z))
  let results := 1 + top fun
    | .M _ i => i
    | .noise l => most (l.map fun a => most a.m)
    | _ => 0
  let mut sets := Array.replicate results 0
  let mut d := 0
  for l in all do
    if keep.testBit d then for i in l do sets := xorAt sets i (mark d)
    d := d + 1
  let mut numbers : Std.HashMap Nat Nat := {}
  for h : i in [0:edges.size] do numbers := numbers.insert edges[i] i
  let none := Array.replicate qubits 0
  let mut s : Pass := { X := none, Z := none, names := edges, numbers, accounts := Array.replicate edges.size 0 }
  let mut total := s.accounts
  let mut out : Array Stretch := #[]
  for ops in cut.reverse do
    for op in ops.reverse do s ← s.back sets grow op
    out := out.push { size := ops.length, X := lanesOf K s.X, Z := lanesOf K s.Z, hints := s.hints.reverse,
                      account := lanesOf w s.accounts }
    total := s.accounts.mapIdx fun i p => total.getD i 0 + p
    s := { s with hints := [], accounts := Array.replicate s.names.size 0 }
  return { K, w, keep, results := lanesOf K sets, edges := s.names, accounts := total, stretches := out.reverse }

/-- Have the kernel repeat the pass.  The circuit is `base.circuit`, all other names are below `sub`.  Returns the accounts
of the stretches and the number of operations.  `R` comes from `findStretches` with the same `cut`. -/
def loadStretches (base sub : Name) (C : Circuit) (R : Found) (cut : Array (List Op) := stretchesOf C) :
    CommandElabM (Expr × Expr) := do
  loadOps base C cut
  let sweep := mkConst (sub ++ `sweep)
  let den := lit C.den
  let op := mkConst ``Op
  let mut proof := mkApp2 (mkConst ``Sweep.Stretches.done) sweep den
  let mut ops := nil op
  let mut accs := nil nat
  let mut n := lit 0
  let mut X := lit 0
  let mut Z := lit 0
  for j in (List.range R.stretches.size).reverse do
    let s := R.stretches[j]!
    let mine := mkConst (item base "ops" j)
    let c := lit s.size
    let acc := mkConst (item sub "account" j)
    define (item sub "account" j) nat (lit s.account)
    let hints := natList s.hints
    let X' := mkConst (item sub "bits" j)
    let Z' := mkConst (item sub "phases" j)
    define (item sub "bits" j) nat (lit s.X)
    define (item sub "phases" j) nat (lit s.Z)
    evaluate (item sub "stretch" j)
      (mkAppN (mkConst ``Sweep.stretchOk) #[sweep, den, mine, c, X, Z, X', Z', hints, acc])
    proof := mkAppN (mkConst ``Sweep.Stretches.more)
      #[sweep, den, mine, ops, c, X, Z, X', Z', acc, n, hints, accs, mkConst (item sub "stretch" j), proof]
    ops := append op mine ops
    accs := mkApp3 (mkConst ``List.cons [0]) nat acc accs
    n := mkApp2 (mkConst ``Nat.add) c n
    X := X'; Z := Z'
  prove (sub ++ `stretches) (mkAppN (mkConst ``Sweep.Stretches) #[sweep, den, mkConst (base ++ `ops), X, Z, accs, n]) proof
  return (accs, n)

/-- Define the circuit and the graph, and check the backward pass. -/
def loadCircuit (base : Name) (F : File) (C : Circuit) (R : Found) : CommandElabM Unit := do
  let T := mkConst (base ++ `tables)
  let frame := mkConst (base ++ `frame)
  let sweep := mkConst (base ++ `sweep)
  let edge := mkConst ``Edge
  define (base ++ `sweep) (mkConst ``Sweep) (mkAppN (mkConst ``Sweep.mk) #[lit R.K, lit R.w, lit C.detectors.length,
    lit R.keep, lit R.results, treeOf nat (R.edges.map lit) 0 R.edges.size,
    lit (repeated R.w (2 ^ (R.w - 1)) F.shape.m)])
  -- the graph
  let (parts, part) ← pieces base "part" edge (F.part.map edgeExpr) pieceSize
  let (_, rest) ← pieces base "rest" edge (F.rest.map edgeExpr) longSize
  define (base ++ `part) (mkConst ``Graph) part
  define (base ++ `rest) (mkConst ``Graph) rest
  define (base ++ `graph) (mkConst ``Graph) (append edge (mkConst (base ++ `part)) (mkConst (base ++ `rest)))
  evaluate (base ++ `framed) (mkAppN (mkConst ``Tables.frameOk)
    #[T, frame, mkConst (base ++ `part), mkConst (base ++ `rest), natList F.forest])
  evaluate (base ++ `kept) (mkApp2 (mkConst ``Tables.keepOk) frame sweep)
  let mut lines := mkApp3 (mkConst ``Tables.Lines.done) T frame sweep
  let mut tail := nil edge
  for j in (List.range parts.size).reverse do
    let lo := j * pieceSize
    let hi := min F.part.size (lo + pieceSize)
    evaluate (item base "line" j) (mkAppN (mkConst ``Tables.linesOk) #[T, frame, sweep, lit hi, parts[j]!, lit lo])
    lines := mkAppN (mkConst ``Tables.Lines.more)
      #[T, frame, sweep, lit lo, lit hi, parts[j]!, tail, mkConst (item base "line" j), lines]
    tail := append edge parts[j]! tail
  prove (base ++ `lines) (mkAppN (mkConst ``Tables.Lines) #[T, frame, sweep, lit 0, mkConst (base ++ `part)]) lines
  -- the circuit
  let (accs, n) ← loadStretches base base C R
  evaluate (base ++ `read) (mkApp2 (mkConst ``Sweep.resultsOk) sweep (mkConst (base ++ `circuit)))
  evaluate (base ++ `paid) (mkAppN (mkConst ``Tables.pricesOk) #[T, sweep, lit C.den, n, accs])

/-- Check the thresholds, and state how the bound `hi` scales with the noise. -/
def claimScaled (base : Name) (F : File) (O : Thresholds) (hi : TSyntax `term) : CommandElabM Unit := do
  let n := F.shape.n + 2
  let T := mkConst (base ++ `tables)
  let own := mkConst (base ++ `order)
  define (base ++ `order) (mkConst ``Order) (mkAppN (mkConst ``Order.mk)
    #[lit O.t, lit O.shift, lit O.edge, natList O.after, natList O.before, treeOf nat (O.hops.map lit) 0 n])
  evaluate (base ++ `ranked) (mkApp2 (mkConst ``Tables.rankSizes) T own)
  for a in [0:n] do evaluate (item base "rank" a) (mkApp3 (mkConst ``Tables.rankOk) T own (lit a))
  let holds := fun a => mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool) (mkApp3 (mkConst ``Tables.rankOk) T own a) (mkConst ``Bool.true)
  let all := allOf (.lam `a nat (holds (.bvar 0)) .default) (fun a => mkConst (item base "rank" a)) 0 n
  let some := mkAppN (mkConst ``Tables.ranks_of) #[T, own, lit n, mkApp2 (mkConst ``Eq.refl [1]) nat (lit n), all]
  prove (base ++ `ranks) (← liftTermElabM (Meta.inferType some)) some
  let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
  let near := mkIdent (`_root_ ++ item base "row" (F.shape.n + 1))
  let D := mkIdent `D
  let κ := F.shape.κ
  let spec ← if κ = 0 then `(MinWeight $(id `graph) $D) else `(MinWeight $(id `graph) $D $(Syntax.mkNatLit κ))
  elabCommand <| ← `(/-- The proof obligations for a circuit with weaker noise: no fault is more than `r` times as likely.  The decoder
    keeps the weights for the circuit of the certificate, and the bound falls by a power of `r`. -/
    noncomputable def $(id `scaled) {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {C : Circuit}
        (weak : Circuit.Below C r $(id `circuit)) :
        Circuit.Obligations C (fun $D => $spec) 0 (r ^ $(Syntax.mkNatLit O.t) * $hi) :=
      Tables.circuit_scaled (O := $(id `order)) $(id `nodes) $(id `framed) $(id `lines) $(id `kept) $(id `read)
        $(id `stretches) $(id `paid) (near := $near) rfl (by decide +kernel) $(id `ranked) $(id `ranks) h₀ h₁ weak)
  elabCommand <| ← `(/-- Upper bound for all circuits with weaker noise. -/
    theorem $(id `weaker) {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {C : Circuit} (weak : Circuit.Below C r $(id `circuit))
        {$D : Nat → Nat} (h : $spec) : Circuit.ler C $D ≤ r ^ $(Syntax.mkNatLit O.t) * $hi :=
      ($(id `scaled) h₀ h₁ weak).sound h |>.2)
  elabCommand <| ← `(/-- No combination of so few faults causes a failure. -/
    theorem $(id `corrects) {$D : Nat → Nat} (h : $spec) :
        Circuit.Corrects $(id `circuit) $D $(Syntax.mkNatLit (O.t - 1)) :=
      Circuit.corrects_of_weaker (hi := $hi) (by decide +kernel) (by decide +kernel)
        (fun h₀ h₁ _ weak => $(id `weaker) h₀ h₁ weak h) (by decide))

/-- State the claim about the circuit. -/
def claimCircuit (base : Name) (F : File) : CommandElabM (Nat × Nat) := do
  let S := F.shape
  let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
  let near := mkIdent (`_root_ ++ item base "row" (S.n + 1))
  let (top, ten) := roundUp (F.rows[S.n + 1]!.x >>> (S.k * S.z) % 2 ^ S.k) (2 ^ S.s)
  let hi ← `(($(Syntax.mkNatLit top) : Rat) / $(Syntax.mkNatLit ten))
  let D := mkIdent `D
  let spec ← if S.κ = 0 then `(MinWeight $(id `graph) $D) else `(MinWeight $(id `graph) $D $(Syntax.mkNatLit S.κ))
  elabCommand <| ← `(/-- The proof obligations for the circuit, filled by the certificate. -/
    noncomputable def $(id `obligations) : Circuit.Obligations $(id `circuit) (fun $D => $spec) 0 $hi :=
      Tables.circuit_bound $(id `nodes) $(id `framed) $(id `lines) $(id `kept) $(id `read) $(id `stretches) $(id `paid)
        (by decide) (by decide) (Circuit.below_self (by decide +kernel)) (near := $near) rfl (by decide +kernel))
  elabCommand <| ← `(/-- Upper bound for the circuit. -/
    theorem $(id `bound) {$D : Nat → Nat} (h : $spec) : Circuit.ler $(id `circuit) $D ≤ $hi :=
      ($(id `obligations)).sound h |>.2)
  if let some O := F.order then claimScaled base F O hi
  return (top, ten)

/-- Load a certificate for a circuit with complete tables: each node has an entry for every other node. -/
def loadDenseCircuit (name : Ident) (stim path : StrLit) : CommandElabM Unit := do
  let base := (← getCurrNamespace) ++ name.getId
  let start ← IO.monoMsNow
  let C ← match Stim.readStim (← IO.FS.readFile stim.getString) with
    | .ok C => pure C
    | .error e => throwError "{stim}: {e}"
  let F ← ((file.run' 1).run ((← IO.FS.readFile path.getString).splitOn "\n").toArray : IO File)
  let F := { F with den := C.den }
  let reach : Nat := F.forest.foldl (fun R f => if f = 0 then R else R ||| 1 <<< (f - 1)) 0
  let count := C.detectors.length
  let all := 2 ^ count - 1
  let codes := F.part.map fun g => namesOf g.D ^^^ (if g.L.isEmpty then 0 else mark count)
  let w := ((C.ops.length + 1) * C.den * 2 ^ (F.shape.t + 1)).log2 / 8 * 8 + 8
  let R ← match findStretches C w (F.mask ||| 2 ^ count ||| (all ^^^ (all &&& reach))) codes false with
    | .ok R => pure R
    | .error e => throwError "{stim}: {e}"
  let read ← IO.monoMsNow
  loadTables base F
  let tables ← IO.monoMsNow
  loadCircuit base F C R
  let circuit ← IO.monoMsNow
  loadAllNodes base F
  let nodes ← IO.monoMsNow
  let (top, ten) ← claimCircuit base F
  let faults := match F.order with
    | some O => s!"at least {O.t} faults in a failure; "
    | none => ""
  logInfo m!"logical error rate at most {top}/{ten}; {faults}{C.ops.length} operations in {R.stretches.size} stretches; {""
    }milliseconds: files {read - start}, tables {tables - read}, circuit {circuit - tables}, nodes {nodes - circuit}, {""
    }claim {(← IO.monoMsNow) - nodes}"

end LerProof.Load
