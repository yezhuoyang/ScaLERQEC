import LerProof.LoadCircuit
import LerProof.Weaker
/-!
# A second circuit

The command `circuit_weaker other "other.stim" name "circuit.stim"` compares two Stim circuits with the same operations,
where `name` comes from the command `circuit_certificate`.  It finds the least number `r` such that no fault of the first
one is more than `r` times as likely as in the second one, and proves

    theorem other.below : Circuit.Below other.circuit r name.circuit

So `name.weaker` applies to `other.circuit`.  A fault that only `name.circuit` has gets the probability zero in
`other.circuit`.  `LoadStrata` uses the same comparison for noise that may also be stronger.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command

/-- The faults of `l` with the probabilities that they have in `l'`.  Fails if there is another fault in `l'`. -/
def alignFaults : List Fault → List Fault → Option (List Fault)
  | [], l => some (l.map fun a => { a with p := 0 })
  | _ :: _, [] => none
  | a' :: l', a :: l =>
    if a'.x = a.x ∧ a'.z = a.z ∧ a'.m = a.m then (a' :: ·) <$> alignFaults l' l
    else ({ a with p := 0 } :: ·) <$> alignFaults (a' :: l') l

/-- Insert the faults that the first circuit leaves out. -/
partial def align (n : Nat) : List Op → List Op → Except String (List Op)
  | [], [] => return []
  | ops', .noise l :: ops => do
    if let .noise l' :: more := ops' then
      if let some l' := alignFaults l' l then return .noise l' :: (← align (n + 1) more ops)
    return .noise (l.map fun a => { a with p := 0 }) :: (← align (n + 1) ops' ops)
  | op' :: ops', op :: ops => do
    if op' = op then return op :: (← align (n + 1) ops' ops)
    throw s!"the circuits differ at operation {n}: {repr op'} instead of {repr op}"
  | _, _ => throw s!"the circuits differ at operation {n}, where one of them ends"

/-- The largest quotient of two probabilities, as a fraction. -/
def largestRatio (C' C : Circuit) : Nat × Nat := Id.run do
  let mut a := 0
  let mut b := 1
  for (op', op) in C'.ops.zip C.ops do
    if let (.noise l', .noise l) := (op', op) then
      for (f', f) in l'.zip l do
        if f'.p * b > a * f.p then
          a := f'.p; b := f.p
  -- so far without the denominators of the circuits
  let (x, y) := (a * C.den, b * C'.den)
  return (x / x.gcd y, y / x.gcd y)

/-- Read a Stim circuit. -/
def readCircuit (file : TSyntax `str) : CommandElabM Circuit := do
  match Stim.readStim (← IO.FS.readFile file.getString) with
  | .ok C => return C
  | .error e => throwError "{file}: {e}"

/-- Read a second circuit, which must have the operations of `C` but can have other noise. -/
def readOther (C : Circuit) (file : TSyntax `str) : CommandElabM Circuit := do
  let C' ← readCircuit file
  let C' ← match align 0 C'.ops C.ops with
    | .ok ops => pure { C' with ops }
    | .error e => throwError e
  unless C'.detectors = C.detectors && C'.observables = C.observables do
    throwError "the circuits have different detectors or observables"
  return C'

/-- The short form of an operation in two circuits, which `align` has made similar. -/
def twinOf (op' op : Op) : Twin := match op', op with
  | .noise l', .noise l =>
    let (p', p) := ((l'.map Fault.p).headD 0, (l.map Fault.p).headD 0)
    let common (make : Nat → Op) (t : Twin) : Twin := if make p' = op' && make p = op then t else .noise l' l
    match l with
    | [⟨_, [q], [], []⟩] => common (.flipX · q) (.flipX p' p q)
    | [⟨_, [], [q], []⟩] => common (.flipZ · q) (.flipZ p' p q)
    | [⟨_, [], [], [i]⟩] => common (.flipM · i) (.flipM p' p i)
    | [⟨_, [q], [], []⟩, _, _] => common (.depolarize1 · q) (.one p' p q)
    | ⟨_, [b], [], []⟩ :: _ :: _ :: ⟨_, [a], [], []⟩ :: _ => common (.depolarize2 · a b) (.two p' p a b)
    | _ => .noise l' l
  | _, _ => .gate op

def twinExpr (t : Twin) : Expr := match t with
  | .gate op => mkApp (mkConst ``Twin.gate) (opExpr op)
  | .flipX p' p q => mkApp3 (mkConst ``Twin.flipX) (lit p') (lit p) (lit q)
  | .flipZ p' p q => mkApp3 (mkConst ``Twin.flipZ) (lit p') (lit p) (lit q)
  | .flipM p' p i => mkApp3 (mkConst ``Twin.flipM) (lit p') (lit p) (lit i)
  | .one p' p q => mkApp3 (mkConst ``Twin.one) (lit p') (lit p) (lit q)
  | .two p' p a b => mkApp4 (mkConst ``Twin.two) (lit p') (lit p) (lit a) (lit b)
  | .noise l' l =>
    let faults (l : List Fault) := listOf (mkConst ``Fault) (l.map faultExpr)
    mkApp2 (mkConst ``Twin.noise) (faults l') (faults l)

/-- Define both circuits and their operations in pairs, `new.twins0`, `new.twins1`, … for the stretches, where `new.first0`,
`new.first1`, … say that the first operations are those of `new.circuit`.  Then prove `new.below`: no fault of `new.circuit`
is more than `a / b` times as likely as in `base.circuit`. -/
def proveBelow (new base : Name) (C' C : Circuit) (a b : Nat) : CommandElabM Unit := do
  loadOps base C
  loadOps new C'
  let (u, v) := (b * C.den, a * C'.den)
  let op := mkConst ``Op
  let twin := mkConst ``Twin
  let mut mine' := nil op
  let mut mine := nil op
  let refl := mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) (mkConst ``Bool.true)
  let mut proof := refl
  let mut rest := C'.ops.zip C.ops
  let sizes := (stretchesOf C).map List.length
  for h : j in [0:sizes.size] do
    let part' := mkConst (item new "ops" j)
    let part := mkConst (item base "ops" j)
    let twins := mkConst (item new "twins" j)
    let list := mkApp (mkConst ``List [0]) op
    let same (side : Name) := mkApp4 (mkConst ``List.map [0, 0]) twin op (mkConst side) twins
    define (item new "twins" j) (mkApp (mkConst ``List [0]) twin)
      (listOf twin ((rest.take sizes[j]).map fun (op', op) => twinExpr (twinOf op' op)))
    rest := rest.drop sizes[j]
    prove (item new "first" j) (mkApp3 (mkConst ``Eq [1]) list (same ``Twin.first) part')
      (mkApp2 (mkConst ``Eq.refl [1]) list part')
    prove (item new "compared" j) (mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool)
        (mkAppN (mkConst ``Op.belowOk) #[lit u, lit v, part', part]) (mkConst ``Bool.true))
      (mkAppN (mkConst ``Twin.allOk_sound) #[lit u, lit v, twins, part', part, refl, mkConst (item new "first" j),
        mkApp2 (mkConst ``Eq.refl [1]) list part])
  for j in (List.range sizes.size).reverse do
    let part' := mkConst (item new "ops" j)
    let part := mkConst (item base "ops" j)
    proof := mkAppN (mkConst ``Op.belowOk_append)
      #[lit u, lit v, part', part, mine', mine, mkConst (item new "compared" j), proof]
    mine' := append op part' mine'
    mine := append op part mine
  prove (new ++ `compared) (mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool)
    (mkAppN (mkConst ``Op.belowOk) #[lit u, lit v, mkConst (new ++ `ops), mkConst (base ++ `ops)]) (mkConst ``Bool.true)) proof
  let id (a : Name) := mkIdent (`_root_ ++ a)
  let num (n : Nat) := Syntax.mkNatLit n
  elabCommand <| ← `(/-- The same operations, and no fault is more than so many times as likely. -/
    theorem $(id (new ++ `below)) :
        Circuit.Below $(id (new ++ `circuit)) (($(num a) : Rat) / $(num b)) $(id (base ++ `circuit)) :=
      Circuit.below_of_ok (a := $(num a)) (b := $(num b)) (u := $(num u)) (v := $(num v)) (by decide +kernel)
        (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel)
        $(id (new ++ `compared)) rfl rfl)

elab "circuit_weaker " other:ident stim':str name:ident stim:str : command => atomically do
  let ns ← getCurrNamespace
  let C ← readCircuit stim
  let C' ← readOther C stim'
  let (a, b) := largestRatio C' C
  if a > b then throwError "a fault is {a}/{b} times as likely as in {name}, and the theorem is about weaker noise"
  proveBelow (ns ++ other.getId) (ns ++ name.getId) C' C a b
  logInfo m!"no fault is more than {a}/{b} times as likely as in {name}"

end LerProof.Load
