import LerProof.LoadExact
import LerProof.Approx
import LerProof.FewFaults
/-!
# Loading the intervals of specifications

These commands come after `exact_circuit name …`.

* `exact_interval name demands`: the interval of the logical error rates of all decoders that meet the demands.  Both ends
  are enclosed from both sides.  The demands are `anything`, or `cheapest κ` for the matching contract with the tolerance
  `κ`, or `approx a b` for a correction that weighs at most `a / b` times as much as the lightest one, or `corrects t` for
  the right answer after every run with at most `t` faults.  The last one can follow one of the two before it.  Alone, it
  is about decoders that always answer with a bit (`Spec.bits 1`): other answers after more faults would be wrong for sure,
  and the upper end would be larger.  If the demands contradict each other, the theorem says that no decoder meets them;
* `exact_interval name just decoder`: the same for a single decoder, which was loaded with `exact_table` or `exact_program`;
* `exact_tolerance name decoder κ`: the decoder keeps the matching contract with the tolerance `κ`, and with no smaller one;
* `exact_factor name decoder a b`: the same for the factor `a / b`, and for no smaller one with the denominator `b`.

All detectors of the circuit have to be looked at, since a decoder that sees more may do better.  To speak about decoders
that see a part of the detectors, declare only these detectors in the circuit.

If Lean rejects a step, the command reports the error, announces no result, and leaves nothing behind.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command
open LerProof.Exact

/-! ## Finding the ends -/

/-- The decoders that choose the most and the least likely of the allowed answers, as tables.  `wrong` and `right` are the
probabilities, view by view, with which every allowed answer is wrong or right at least. -/
structure Choices where
  best : Nat
  worst : Nat
  wrong : Nat
  right : Nat

/-- Settle each view on its own.  There is no result if some view has no allowed answer. -/
def choices (L : Layout) (P A : Nat) : Option Choices :=
  let N := 2 ^ L.n
  let H := rep L.k (2 ^ (L.k - 1)) L.n
  let not (T : Nat) := (2 ^ N - 1) ^^^ T
  let (A₀, A₁) := (A % 2 ^ N, A >>> N)
  let (P₀, P₁) := (P % 2 ^ (L.k * N), P >>> (L.k * N))
  let le (X Y : Nat) := packLanes L.k L.n (lanesCmp L.k N H X Y)
  let keep := Vec.keep L.k L.n
  let best := A₁ &&& (not A₀ ||| not (le P₁ P₀))
  let worst := A₁ &&& (not A₀ ||| not (le P₀ P₁))
  if A₀ ||| A₁ ≠ 2 ^ N - 1 then none else some
    { best, worst, wrong := keep (not best) P₁ + keep best P₀, right := keep worst P₁ + keep (not worst) P₀ }

/-- The ends of an interval as fractions of `ten`: `a ≤ lo ≤ a'` and `b' ≤ hi ≤ b`. -/
structure Ends where
  a : Nat
  a' : Nat
  b' : Nat
  b : Nat
  ten : Nat

/-- A power of ten that leaves as many digits as the rounding of the table allows, but at most ten for the value `low`. -/
def digits (L : Layout) (P low : Nat) : Nat := Id.run do
  let lost := 2 ^ L.s - Vec.total L.k P
  let mut ten := 1
  while lost * ten * 10 ≤ 2 ^ L.s && low * ten < 10 ^ 9 * 2 ^ L.s && ten < 10 ^ 40 do ten := 10 * ten
  return ten

/-- The probability of the marked views, and what it leaves of one, as fractions of `ten` that are rounded outwards. -/
def massOf (L : Layout) (P ten F : Nat) : Nat × Nat :=
  let mass := Vec.total L.k (Vec.keep L.k (L.n + 1) F P)
  (mass * ten / 2 ^ L.s, ((2 ^ L.s - mass) * ten + 2 ^ L.s - 1) / 2 ^ L.s)

/-- Read off the ends. -/
def endsOf (L : Layout) (P : Nat) (C : Choices) : Ends :=
  let low := Vec.total L.k C.wrong
  let ten := digits L P low
  { a := low * ten / 2 ^ L.s, a' := (massOf L P ten (meets L.n C.best)).2, b' := (massOf L P ten (misses L.n C.worst)).1,
    b := ten - Vec.total L.k C.right * ten / 2 ^ L.s, ten }

/-- The views that at most `t` faults lead to, computed as `fewOk` does it. -/
def fewViews (C : Circuit) (W : Sweep) (m t : Nat) : Nat := Id.run do
  let mut X := 0
  let mut Z := 0
  let mut K := 1
  for op in C.ops.reverse do
    if let .noise l := op then K := onceMore W.K m K (possible W X Z l)
    (X, Z) := gateBack W X Z op
  return upTo W.K K t

/-! ## The demands -/

/-- One demand on a decoder. -/
declare_syntax_cat demand (behavior := both)
syntax &"anything" : demand
syntax &"cheapest" num : demand
syntax &"approx" num num : demand
syntax &"corrects" num : demand

/-- A rung of the ladder: a specification, a table of its allowed answers, and terms that prove that the table is right and
that syndromes which do not occur have an allowed answer, too. -/
structure Rung where
  label : String
  spec : Term
  allowed : Nat
  table : Expr
  allows : Term
  rest : Term

/-- How heavy a correction may be: by `κ` heavier than the lightest one, or `a / b` times as heavy. -/
inductive Slack where
  | plus (κ : Nat)
  | times (a b : Nat)

/-- A part of the names of theorems about it. -/
def Slack.label : Slack → String
  | .plus κ => s!"cheapest{κ}"
  | .times a b => s!"approx{a}_{b}"

/-- The specification with this slack. -/
def Slack.spec (base : Name) (slack : Slack) : CommandElabM Term := do
  let G := rooted (base ++ `graph)
  match slack with
  | .plus 0 => `(Spec.cheapest $G)
  | .plus κ => `(Spec.cheapest $G $(Syntax.mkNatLit κ))
  | .times a b => `(Spec.approx $G $(Syntax.mkNatLit a) $(Syntax.mkNatLit b))

/-- It always allows some answer. -/
def Slack.rest : Slack → CommandElabM Term
  | .plus _ => `(fun s _ => Spec.cheapest_total _ _ s)
  | .times _ _ => `(fun s _ => Spec.approx_total (by decide) s)

/-- The value of a definition that is a number. -/
def valueOf (env : Environment) (n : Name) : Option Nat := ((env.find? n).bind (·.value?)).bind (·.rawNatLit?)

/-- Some detector is never flipped, and no edge ends at it. -/
def hasDead (env : Environment) (base : Name) : Bool :=
  ((env.find? (base ++ `dead)).bind (·.value?)).any fun e => !e.isAppOfArity ``List.nil 1

/-- Run a command, and stop if it reports an error.  Lean itself would go on after an error in a proof, with a theorem that
depends on `sorryAx`.  Without `loud`, other messages than errors are dropped. -/
def strictly (command : Syntax) (loud : Bool := true) : CommandElabM Unit := do
  let before := (← get).messages
  modify fun s => { s with messages := {} }
  try withScope (fun s => { s with opts := Elab.async.set s.opts false }) (elabCommand command) finally
    let mine := (← get).messages
    let errors := { mine with unreported := mine.unreported.filter (·.severity == .error) }
    modify fun s => { s with messages := before ++ if loud then mine else errors }
    if mine.hasErrors then throwAbortCommand

/-- The namespace of a table of least weights, see `exact_matching`, which is called unless there is such a table already. -/
def weightsOf (name : Ident) (base : Name) (κ : Nat) : CommandElabM Name := do
  let env ← getEnv
  let own := base ++ Name.mkSimple s!"matching{κ}"
  if env.contains (own ++ `reached) then return own
  let known := env.constants.foldStage2 (fun found n _ => match n with
    | .str (.str b m) "reached" => if b = base && m.startsWith "matching" then some (b.str m) else found
    | _ => found) none
  if let some sub := known then return sub
  strictly (loud := false) <| ← `(exact_matching $name $(Syntax.mkNatLit κ))
  return own

/-- Find the allowed answers, and prove for all syndromes with an explanation that they are right.  Returns the marks of the
other answers and the name of the theorem. -/
def allowedOf (name : Ident) (base : Name) (S : SmallData) (slack : Slack) : CommandElabM (Nat × Name) := do
  if S.part.isEmpty then throwErrorAt name "the file of the small model has no matching graph"
  let sub := base ++ Name.mkSimple slack.label
  if let some F := valueOf (← getEnv) (sub ++ `marks) then return (F, sub ++ `explained)
  if let .plus κ := slack then
    if 2 ^ (S.width - 2) ≤ κ + 1 then throwErrorAt name "the lanes of the weights are too narrow for this tolerance"
  let weights ← weightsOf name base (if let .plus κ := slack then κ else 0)
  let some W := valueOf (← getEnv) (weights ++ `weights) | throwErrorAt name "there is no table of weights"
  let n := S.layout.n
  let k := S.width
  let one := rep k 1 (n + 1)
  let H := rep k (2 ^ (k - 1)) (n + 1)
  -- each entry against the one with the other observable
  let (heavy, W') := match slack with
    | .plus κ => (Vec.flip k (n + 1) n W + κ * one, W)
    | .times a b => (a * Vec.flip k (n + 1) n W, b * W)
  let F := packLanes k (n + 1) (lanesCmp k (2 ^ (n + 1)) H (heavy + one) W')
  define (sub ++ `marks) nat (lit F)
  let id (a : Name) := rooted (base ++ a)
  let marks := rooted (sub ++ `marks)
  let reached := rooted (weights ++ `reached)
  let proof ← match slack with
    | .plus _ => `(Exact.Allows.cheapest (F := $marks) (by decide +kernel) (by decide +kernel) (by decide +kernel)
        (by decide +kernel) $reached (by decide +kernel) (by decide +kernel) fun _ _ h => h)
    | .times a b => do
      unless seesAll S.layout S.count do throwErrorAt name "a factor needs a decoder that looks at all detectors"
      let some j := (List.range (k - 1)).find? fun j => lanesLe k (2 ^ (n + 1)) H W (rep k (2 ^ j) (n + 1))
        | throwErrorAt name "the weights are too large"
      if b = 0 || a < b then throwErrorAt name "the factor should be one or more"
      if 2 ^ (k - 1) ≤ a * 2 ^ j + 1 then throwErrorAt name "the lanes of the weights are too narrow for this factor"
      `(Exact.Allows.approx (F := $marks) (top := $(Syntax.mkNatLit (2 ^ j))) (by decide +kernel) (by decide +kernel) rfl
        (by decide +kernel) $reached (by decide +kernel) (by decide +kernel) fun _ _ h => h)
  strictly <| ← `(/-- Which answers to syndromes with an explanation are allowed. -/
    theorem $(rooted (sub ++ `explained)) : Exact.Allows (Exact.Layout.sel $(id `layout))
      (fun s _ => Reaches $(id `graph) s) $(← slack.spec base) (Exact.other $(Syntax.mkNatLit (n + 1)) $marks) := $proof)
  return (F, sub ++ `explained)

/-- The answers with this slack.  The table of least weights needs an explanation for each view, so every detector has to be
at the end of some edge. -/
def slackRung (name : Ident) (base : Name) (S : SmallData) (slack : Slack) : CommandElabM Rung := do
  if hasDead (← getEnv) base then throwErrorAt name "some detectors never fire; declare the others only"
  let (F, explained) ← allowedOf name base S slack
  let n := S.layout.n
  let id (a : Name) := rooted (base ++ a)
  let reached ← `(fun s l h => $(id `reached) s l ⟨h, rfl⟩)
  return {
    label := slack.label
    spec := ← slack.spec base
    allowed := other (n + 1) F
    table := mkApp2 (mkConst ``other) (lit (n + 1)) (mkConst (base ++ Name.mkSimple slack.label ++ `marks))
    allows := ← `(Exact.Allows.mono $(rooted explained) $reached)
    rest := ← slack.rest }

/-- Any answer that is a bit. -/
def bitsRung (S : SmallData) : CommandElabM Rung := do
  let n := S.layout.n
  return {
    label := "anything"
    spec := ← `(Spec.bits 1)
    allowed := other (n + 1) 0
    table := mkApp2 (mkConst ``other) (lit (n + 1)) (lit 0)
    allows := ← `(Exact.Allows.bits (by decide +kernel))
    rest := ← `(fun s _ => Spec.bits_total 1 s) }

/-- The syndrome for which a decoder sees the detectors in `x`. -/
def syndromeOf (L : Layout) (x : Nat) : Nat :=
  (List.range L.n).foldl (fun s j => if x.testBit j then s ||| 1 <<< L.sel[j]! else s) 0

/-- Some view without an allowed answer. -/
def stuck (L : Layout) (A : Nat) : Option Nat :=
  let none := (2 ^ 2 ^ L.n - 1) ^^^ (A % 2 ^ 2 ^ L.n ||| A >>> 2 ^ L.n)
  if none = 0 then .none else some none.log2

/-- If `t` faults can cause a syndrome with both values of the observable, prove that no decoder corrects `t` faults. -/
def tooMany (base : Name) (S : SmallData) (R : Rung) (t : Nat) : CommandElabM Bool := do
  let L := S.layout
  let some y := stuck L R.allowed | return false
  let s := Syntax.mkNatLit (syndromeOf L y)
  let id (a : Name) := rooted (base ++ a)
  let of (a : Name) := rooted (base ++ Name.mkSimple R.label ++ a)
  strictly <| ← `(/-- Too many faults for every decoder. -/
    theorem $(of `impossible) : ¬∃ D, Circuit.Corrects $(id `circuit) D $(Syntax.mkNatLit t) :=
      Exact.none_corrects (s := $s) $(id `proper) $(id `valid) $(id `views) $(of `counted) (by decide +kernel)
        (by decide +kernel) (by decide +kernel))
  logInfo m!"no decoder meets the demands of {R.label}"
  return true

/-- Demand in addition that the answer is right after every run with at most `t` faults. -/
def correctsRung (base : Name) (S : SmallData) (R : Rung) (t : Nat) : CommandElabM Rung := do
  let n := S.layout.n
  let id (a : Name) := rooted (base ++ a)
  let few := base ++ Name.mkSimple s!"corrects{t}" ++ `views
  let counted := base ++ Name.mkSimple s!"corrects{t}" ++ `counted
  let m := Nat.log2 (2 * t + 1)
  let U := fewViews S.circuit S.sweep m t
  unless (← getEnv).contains few do
    define few nat (lit U)
    evaluate counted (mkAppN (mkConst ``fewOk)
      #[mkConst (base ++ `circuit), mkConst (base ++ `sweep), lit m, lit t, mkConst few])
  return {
    label := if R.label = "anything" then s!"corrects{t}" else s!"{R.label}_corrects{t}"
    spec := ← `(Spec.both $(R.spec) (Spec.corrects $(id `circuit) $(Syntax.mkNatLit t)))
    allowed := spared n R.allowed U
    table := mkApp3 (mkConst ``spared) (lit n) R.table (mkConst few)
    allows := ← `(Exact.Allows.corrects $(id `proper) $(id `valid) $(id `views) $(rooted counted) (by decide +kernel)
      $(R.allows))
    rest := ← `(fun s h => Exact.corrects_rest ($(R.rest) s h) h) }

/-! ## The commands -/

/-- Define the tables of a rung, and prove the bounds.  If no decoder meets the demands, prove this, and return nothing. -/
def climb (base : Name) (S : SmallData) (R : Rung) : CommandElabM (Option Ends) := do
  let L := S.layout
  unless seesAll L S.count do throwError "the interval needs a decoder that looks at all detectors of the circuit"
  let sub := base ++ Name.mkSimple R.label
  define (sub ++ `allowed) nat R.table
  let id (a : Name) := rooted (base ++ a)
  let of (a : Name) := rooted (sub ++ a)
  let dead := hasDead (← getEnv) base
  let small ← if dead then `(Exact.Small.quiet $(id `small) $(id `proper) $(id `silent)) else `($(id `small))
  let occurs ← if dead then `(Circuit.Quietly $(id `circuit) $(id `dead)) else `(Circuit.Occurs $(id `circuit))
  let below ← if dead then `(fun _ _ h => h.1.1) else `(fun _ _ h => h.1)
  strictly <| ← `(/-- Which answers are allowed. -/
    theorem $(of `allows) : Exact.Allows (Exact.Layout.sel $(id `layout)) $occurs $(R.spec) $(of `allowed) := $(R.allows))
  let some C := choices L S.P R.allowed | do
    let some y := stuck L R.allowed | throwError "no allowed answers"
    let s := Syntax.mkNatLit (syndromeOf L y)
    strictly <| ← `(/-- The demands contradict each other for some syndrome. -/
      theorem $(of `impossible) : ¬∃ D, Spec.Kept $(R.spec) D :=
        Exact.Allows.none (s := $s) (l := 0) $(of `allows) ⟨by decide +kernel, by decide⟩ (by decide +kernel)
          (by decide +kernel))
    return none
  let e := endsOf L S.P C
  for (stem, value) in [(`best, C.best), (`worst, C.worst), (`wrong, C.wrong), (`right, C.right)] do
    define (sub ++ stem) nat (lit value)
  let (lo, hi) := (mkIdent `lo, mkIdent `hi)
  let ends ← `(($(← twoSided lo e.a e.a' e.ten)) ∧ $(← twoSided hi e.b' e.b e.ten))
  let free := R.label = "anything"
  strictly <| ← `(/-- The interval of the logical error rates. -/
    theorem $(of (if free then `bits else `interval)) :
      ∃ $lo:ident $hi:ident, Range (Circuit.expect $(id `circuit)) $(R.spec) $lo $hi ∧ $ends :=
        Exact.Small.interval (T₁ := $(of `best)) (T₂ := $(of `worst)) (Q₁ := $(of `wrong)) (Q₂ := $(of `right)) $small
          $below (by decide +kernel) $(of `allows) (Circuit.range (Circuit.proper_of_properOk $(id `proper))) $(R.rest)
          (by decide +kernel) (by decide +kernel) (by decide +kernel) (by decide +kernel))
  if free then
    let E ← `(Circuit.expect $(id `circuit))
    strictly <| ← `(/-- The intervals of all decoders, of those that answer with a bit, and of the best ones. -/
      theorem $(of `interval) : ∃ $lo:ident, (Range $E Spec.anything $lo 1 ∧ Range $E (Spec.bits 1) $lo (1 - $lo) ∧
        Range $E (Spec.likeliest $E) $lo $lo) ∧ $(← twoSided lo e.a e.a' e.ten) :=
          Exact.free_ranges $(id `proper) $(of `bits))
  return some e

elab "exact_interval " name:ident demands:(ppSpace demand)+ : command => atomically do
  let start ← IO.monoMsNow
  let (base, S) ← findSmall name
  if S.more ≠ 0 then throwErrorAt name "this needs a circuit with one observable"
  let R ← match demands.toList with
    | [d] => match d with
      | `(demand| anything) => bitsRung S
      | `(demand| cheapest $κ) => slackRung name base S (.plus κ.getNat)
      | `(demand| approx $a $b) => slackRung name base S (.times a.getNat b.getNat)
      | `(demand| corrects $t) => do
        let R ← correctsRung base S (← bitsRung S) t.getNat
        if ← tooMany base S R t.getNat then return
        if hasDead (← getEnv) base then throwErrorAt name "some detectors never fire; declare the others only"
        pure R
      | _ => throwUnsupportedSyntax
    | [d, d'] => match d, d' with
      | `(demand| cheapest $κ), `(demand| corrects $t) => do
        correctsRung base S (← slackRung name base S (.plus κ.getNat)) t.getNat
      | `(demand| approx $a $b), `(demand| corrects $t) => do
        correctsRung base S (← slackRung name base S (.times a.getNat b.getNat)) t.getNat
      | _, _ => throwErrorAt d "only corrects t can follow another demand, cheapest κ or approx a b"
    | _ => throwErrorAt name "too many demands"
  let some e ← climb base S R | logInfo m!"no decoder meets the demands of {R.label}"
  let e := if R.label = "anything" then { e with b' := e.ten, b := e.ten } else e  -- a decoder can always be wrong
  logInfo m!"interval of {R.label}: lower end between {e.a}/{e.ten} and {e.a'}/{e.ten}, upper end between {
    e.b'}/{e.ten} and {e.b}/{e.ten}, {(← IO.monoMsNow) - start} ms"

/-- A decoder that was loaded with `exact_table` or `exact_program`. -/
structure Loaded where
  /-- The namespace for theorems about it. -/
  own : Name
  /-- The name of its table. -/
  table : Name
  value : Nat
  answers : Term
  /-- If it is a program, a proof that its answers are those of the table. -/
  same : Option Term

/-- Find a decoder. -/
def loaded (base : Name) (decoder : Ident) : CommandElabM Loaded := do
  let env ← getEnv
  let own := base ++ decoder.getId
  let sel ← `(Exact.Layout.sel $(rooted (base ++ `layout)))
  if let some value := valueOf env (own ++ `table) then
    return { own, table := own ++ `table, value, same := none, answers := ← `(Exact.look $sel $(rooted (own ++ `table))) }
  let prog := (← getCurrNamespace) ++ decoder.getId
  let some value := valueOf env (prog ++ `table) | throwErrorAt decoder "no decoder with this name"
  let of (a : Name) := rooted (prog ++ a)
  return { own, table := prog ++ `table, value, same := ← `(($(of `sound) (by decide +kernel)).1)
           answers := ← `(Word.decoder $sel $(of `program) $(of `out)) }

elab "exact_interval " name:ident &"just " decoder:ident : command => atomically do
  let (base, S) ← findSmall name
  if S.more ≠ 0 then throwErrorAt name "this needs a circuit with one observable"
  let D ← loaded base decoder
  let L := S.layout
  let table := rooted D.table
  let wrong := Vec.total L.k (Vec.keep L.k (L.n + 1) (misses L.n D.value) S.P)
  let ten := digits L S.P wrong
  let a := (massOf L S.P ten (misses L.n D.value)).1
  let b := (massOf L S.P ten (meets L.n D.value)).2
  let id (a : Name) := rooted (base ++ a)
  let sel ← `(Exact.Layout.sel $(id `layout))
  let circuit := id `circuit
  let answers := D.answers
  let rate ← `(Circuit.ler $circuit $answers)
  let spec ← `(Spec.just (Circuit.Yields $circuit) $answers)
  let statement ← `(Range (Circuit.expect $circuit) $spec $rate $rate ∧ $(← twoSided rate a b ten))
  let same ← match D.same with
    | none => `(rfl)
    | some same => pure same
  strictly <| ← `(/-- The interval of a single decoder is its logical error rate. -/
    theorem $(rooted (D.own ++ `interval)) : $statement := by
      have same : $answers = Exact.look $sel $table := $same
      rw [same]
      refine ⟨Exact.just_ler $(id `proper) _, ?_⟩
      rw [Exact.ler_circuit]
      exact Exact.Small.table $(id `small) (T := $table) (by decide +kernel) (by decide +kernel))
  logInfo m!"interval of just {decoder.getId}: lower end between {a}/{ten} and {b}/{ten}, upper end between {a}/{ten} and {
    b}/{ten}"

/-- Prove that the decoder keeps the specification `slack`, but not the stricter one `less`, and conclude which of the
specifications `spec κ` it keeps.  Without `less` it keeps all of them.  The term `weaker` proves that they get weaker. -/
def leastSlack (name decoder : Ident) (slack : Slack) (less : Option Slack) (stem : Name)
    (claim : Term → CommandElabM Term) (all least : Term → CommandElabM Term) : CommandElabM Unit := do
  let (base, S) ← findSmall name
  let D ← loaded base decoder
  let L := S.layout
  let (F, explained) ← allowedOf name base S slack
  let answers := meets L.n D.value
  unless F &&& answers = 0 do throwErrorAt decoder "the decoder needs more than this"
  let stricter ← less.mapM (allowedOf name base S ·)
  if stricter.any (·.1 &&& answers = 0) then throwErrorAt decoder "the decoder needs less than this"
  let table ← `(Exact.look (Exact.Layout.sel $(rooted (base ++ `layout))) $(rooted D.table))
  let own := D.own ++ stem
  strictly <| ← `(/-- The decoder keeps this specification. -/
    theorem $(rooted (own ++ `keeps)) : Spec.Kept $(← slack.spec base) $table := fun s h =>
      Exact.Allows.table (n := Exact.Layout.n $(rooted (base ++ `layout))) $(rooted explained) (by decide +kernel)
        (by decide +kernel) (by decide +kernel) s ⟨0, h⟩ h)
  let keeps := rooted (own ++ `keeps)
  let proof ← match less, stricter with
    | some less, some (F, explained) => do
      let s := Syntax.mkNatLit (syndromeOf L (F &&& answers).log2)
      strictly <| ← `(/-- The decoder does not keep this specification. -/
        theorem $(rooted (own ++ `leaves)) : ¬Spec.Kept $(← less.spec base) $table :=
          Exact.Allows.table_leaves $(rooted explained) (s := $s) (l := 0)
            ($(rooted (base ++ `reached)) $s 0 ⟨⟨by decide +kernel, by decide⟩, by decide +kernel⟩) (by decide +kernel))
      least (← `(⟨$keeps, $(rooted (own ++ `leaves))⟩))
    | _, _ => all keeps
  let result := rooted own
  match D.same with
  | none => strictly <| ← `(/-- How much slack the decoder needs. -/
      theorem $result : $(← claim table) := $proof)
  | some same => strictly <| ← `(/-- How much slack the program needs. -/
      theorem $result : $(← claim D.answers) := (show $(D.answers) = $table from $same) ▸ $proof)

elab "exact_tolerance " name:ident decoder:ident tolerance:num : command => atomically do
  let κ := tolerance.getNat
  let (base, _) ← findSmall name
  let G := rooted (base ++ `graph)
  let κ' := mkIdent `κ
  leastSlack name decoder (.plus κ) (if κ = 0 then none else some (.plus (κ - 1))) `tolerance
    (fun D => `(∀ $κ':ident, Spec.Kept (Spec.cheapest $G $κ') $D ↔ $tolerance ≤ $κ'))
    (fun keeps => `(fun κ => ⟨fun _ => Nat.zero_le κ, fun le s => Spec.cheapest_mono le s _ ($keeps s)⟩))
    (fun both => `(Exact.least_iff Spec.cheapest_mono (And.left $both) (And.right $both)))
  logInfo m!"the decoder keeps the contract with the tolerance {κ}, and with no smaller one"

elab "exact_factor " name:ident decoder:ident a:num b:num : command => atomically do
  let (base, _) ← findSmall name
  let G := rooted (base ++ `graph)
  let a' := mkIdent `a
  leastSlack name decoder (.times a.getNat b.getNat)
    (if a.getNat ≤ b.getNat then none else some (.times (a.getNat - 1) b.getNat)) `factor
    (fun D => `(∀ $a':ident, $b ≤ $a' → (Spec.Kept (Spec.approx $G $a' $b) $D ↔ $a ≤ $a')))
    (fun keeps => `(fun _ least => ⟨fun _ => least,
      fun le s => Spec.approx_mono (by decide) (Nat.mul_le_mul_right _ le) s _ ($keeps s)⟩))
    (fun both => `(fun a _ => Exact.least_iff (Q := (Spec.approx $G · $b))
      (fun le => Spec.approx_mono (by decide) (Nat.mul_le_mul_right _ le)) (And.left $both) (And.right $both) a))
  logInfo m!"the decoder keeps the contract with the factor {a.getNat}/{b.getNat}, and with no smaller one"

end LerProof.Load
