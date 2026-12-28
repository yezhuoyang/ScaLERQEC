import LerProof.DrawnDecoder
import LerProof.LoadLocal
/-!
# From draws to a theorem

The command `drawn_certificate name from run "draws.txt"` is for draws that were made elsewhere from the certificate `run`,
which the command `circuit_certificate` has loaded.  The file has five lines, and some more that may be left out:

    draws 10000
    sure 8919
    possible 8919
    bound 17 1000000
    confidence 0.999

So many draws were made, on so many of them the draw was accepted and all decoders within the contract fail, on so many it
was accepted and one of them may fail, and so sure the two limits are to be.  The command defines

* `name.draw`: the law of one draw, for the circuit and the sets of edges and the prices of the certificate;
* `name.unlikely`: the statement that independent draws have only a small probability to give so many sure failures, or so
  few possible ones;

and proves

    theorem name.drawn {D : Nat → Nat} (h : MinWeight run.graph D) :
        (lo ≤ run.circuit.ler D ∧ run.circuit.ler D ≤ hi) ∨ name.unlikely

The theorem `name.proper` says that `name.draw` is a law: its numbers are probabilities.  The theorem `name.confidence` tells what this is worth.  Limits that are computed in this way are wrong with a probability of
at most `1 - confidence`, no matter how the guesses for them are made.

That the draws were independent and had the law `name.draw`, and that the numbers in the file are the right ones, cannot be
proved here.  These two facts come from the program that made the draws.

The law contains the bound `U` of the certificate.  The line `bound x y` says with which bound the draws were made; it must be
`U`, or the file is refused.  The doc text of the theorems names `U`.  A file without draws is refused, and so are numbers that
lead to a lower limit above one.  An upper limit is at most the bound, which is at most one in this route.  If something
fails, the command adds nothing.

A line `least 4711` is for the decoder `Graph.least`, which answers each syndrome with the least observables of its lightest
explanations: on so many draws the draw was accepted and this decoder is wrong.  Then there is a theorem without a hypothesis
on a decoder, and `name.least_confidence`:

    theorem name.least : (lo ≤ run.circuit.ler run.graph.least ∧ run.circuit.ler run.graph.least ≤ hi) ∨
        name.draw.Unlikely n k k (Drawn.Wrong run.part run.part.least) (Drawn.Wrong run.part run.part.least) δ

A line `wrong 8919` is for another decoder: on so many draws the draw was accepted and this decoder is wrong on the
syndrome of the pattern.  Then there are three more theorems, about every decoder `D` that reads only the detectors of the
part of the certificate (`reads : ∀ s, D s = D (s &&& run.part.touched)`):

    theorem name.decoder {D : Nat → Nat} (reads) (h : MinWeight run.graph D) :
        (lo ≤ run.circuit.ler D ∧ run.circuit.ler D ≤ hi) ∨
          name.draw.Unlikely n a a (Drawn.Wrong run.part D) (Drawn.Wrong run.part D) δ
    theorem name.decoder_lower {D : Nat → Nat} (reads) : lo ≤ run.circuit.ler D ∨ …

and `name.decoder_confidence`.  The first one rests on an identity: the logical error rate of a decoder within the contract
is the bound times the probability that a draw is accepted and the decoder is wrong (`LocalTables.draw_decoder`).  The
second one needs no contract.  That the decoder whose mistakes were counted is the function `D` cannot be proved here.

With `… from run "draws.txt" for other` the theorems are about `other.circuit`, a circuit with weaker noise that the command
`circuit_weaker` has compared with `run.circuit`.  If no fault is more than `r` times as likely there, and each set of the
certificate has at least `t` edges, then the law has prices that are `r` times as large, and a bound that is `r ^ t` times as
large.  So one certificate can serve for a whole curve.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command

/-- The numbers in a file of draws. -/
structure Draws where
  n : Nat
  sure : Nat
  possible : Nat
  /-- The probability that is allowed for each of the two limits to be wrong, as a fraction. -/
  d₁ : Nat
  d₂ : Nat
  /-- On how many draws the draw was accepted and one decoder is wrong, if this was counted. -/
  wrong : Option Nat := none
  /-- On how many draws the draw was accepted and `Graph.least` is wrong, if this was counted. -/
  least : Option Nat := none
  /-- The bound that the draws were made with, as a fraction. -/
  bound : Nat × Nat

/-- Read a file with a name and a number in each line. -/
def readDraws (text : String) : Except String Draws := do
  let mut found : List (String × List String) := []
  let names := ["draws", "sure", "possible", "bound", "confidence"]
  for line in text.splitOn "\n" do
    match (line.trimAscii.toString.splitOn " ").filter (· ≠ "") with
    | [] => pure ()
    | name :: values =>
      unless (names ++ ["wrong", "least"]).contains name do throw s!"there is no line with the name {name}"
      if (found.lookup name).isSome then throw s!"there are two lines with the name {name}"
      unless values.length = (if name = "bound" then 2 else 1) do
        throw s!"{name} is followed by {if name = "bound" then "two numbers" else "one number"}, unlike in {line}"
      found := (name, values) :: found
  unless names.all fun a => (found.lookup a).isSome do
    throw s!"five lines are expected, with the names {", ".intercalate names}, and at most two more: wrong, least"
  let numbers (name : String) : Except String (List Nat) := ((found.lookup name).getD []).mapM fun v =>
    match v.toNat? with
    | some n => pure n
    | none => throw s!"{name} is not a number"
  let number (name : String) : Except String Nat := do return (← numbers name).headD 0
  let n ← number "draws"
  let sure ← number "sure"
  let possible ← number "possible"
  if n = 0 then throw "there are no draws"
  if possible < sure then throw s!"{sure} sure failures are more than {possible} possible ones"
  if n < possible then throw s!"{possible} accepted draws are more than {n} draws"
  -- a decoder within the contract fails on all sure failures and only on possible ones
  let mistakes (name what : String) : Except String (Option Nat) := do
    if (found.lookup name).isNone then return none
    let k ← number name
    if k < sure then throw s!"{what} is wrong on {k} draws, but {sure} draws are sure failures"
    if possible < k then throw s!"{what} is wrong on {k} draws, but only {possible} draws are possible failures"
    return some k
  let wrong ← mistakes "wrong" "the decoder"
  let least ← mistakes "least" "the decoder Graph.least"
  let [x, y] ← numbers "bound" | throw "bound is followed by two numbers"
  if x = 0 || y = 0 then throw "the bound is not a positive fraction"
  let c ← Stim.decimal ((((found.lookup "confidence").getD []).headD ""))
  unless 0 < c.m && c.m < 10 ^ c.k do throw "the confidence is not a probability between zero and one"
  let (d₁, d₂) := (10 ^ c.k - c.m, 2 * 10 ^ c.k)
  return { n, sure, possible, d₁ := d₁ / d₁.gcd d₂, d₂ := d₂ / d₁.gcd d₂, wrong, least, bound := (x, y) }

/-- Search for the least fraction `u / v` with `atMost (u / v) n k ≤ d₁ / d₂` by bisection.  It has seven digits more than
`count / n`.  The result fails the check if there is no such fraction. -/
def findGuess (n d₁ d₂ k count : Nat) : Chance.Guess := Id.run do
  let v := 10 ^ (8 + (n / (count + 1)).log2 / 3)
  -- between 8 and 16 standard deviations, and some more
  let spread := 8 * 2 ^ ((k * (n - k) / n).log2 / 2 + 1) + 40
  let guess (u : Nat) : Chance.Guess := { u, v, down := min k spread, up := min (n - k) spread }
  let ok (u : Nat) : Bool := let g := guess u; nearOk n k g.u g.v d₁ d₂ g.down g.up
  let mut low := k * v / n
  let mut high := v - 1
  unless ok high do return guess v
  while low + 1 < high do
    let mid := (low + high) / 2
    if ok mid then high := mid else low := mid
  return guess high

/-- The largest fraction with a power of ten below that is at most `x / y` and has five digits. -/
def roundDown (x y : Nat) : Nat × Nat := Id.run do
  if x = 0 then return (0, 1)
  let mut ten := 1
  while x * ten < 10000 * y do ten := 10 * ten
  return (x * ten / y, ten)

/-- The value of a term for a number that was defined by a certificate. -/
private def valueOf (e : Expr) : CommandElabM Nat := liftTermElabM do
  let v ← Meta.whnf e
  let some n := v.rawNatLit? | throwError "{e} is not a number"
  return n

/-- How many items a list has that was defined by a certificate. -/
partial def lengthOf (l : Expr) : CommandElabM Nat := do
  match (← liftTermElabM (Meta.whnf l)).getAppFnArgs with
  | (``List.cons, #[_, _, rest]) => return (← lengthOf rest) + 1
  | (``List.nil, _) => return 0
  | _ => throwError "{l} is not a list"

/-- The number `r` in the theorem `other.below` from the command `circuit_weaker`, as a fraction. -/
def ratioOf (below : Name) : CommandElabM (Nat × Nat) := do
  let some info := (← getEnv).find? below | throwError "{below} is missing: the command circuit_weaker comes first"
  let number (e : Option Expr) : Option Nat := do (← (← e).getAppArgs[1]?).rawNatLit?
  let some r := info.type.getAppArgs[1]? | throwError "{below} does not compare two circuits"
  let (some a, some b) := (number r.getAppArgs[4]?, number r.getAppArgs[5]?) | throwError "{r} is not a fraction"
  if a = 0 then throwError "{below}: there is no noise, so nothing can be drawn"
  return (a, b)

/-- How many nodes the search of a certificate has. -/
def countNodes (run : Name) : CommandElabM Nat := do
  let env ← getEnv
  let mut n := 0
  while env.contains (item run "node" n) do n := n + 1
  if n < 2 || !env.contains (run ++ `checked) then
    throwError "{run} does not come from the command circuit_certificate, or its certificate has the older format"
  return n

/-- A rate is at most one, so a lower limit above one says that something is wrong with the numbers. -/
def refuseAboveOne (what : String) (lo : Nat × Nat) : CommandElabM Unit := do
  if lo.2 < lo.1 then
    throwError "{what}: the lower limit {lo.1}/{lo.2} is above one, so the numbers do not belong to this bound"

/-- An upper limit above one says nothing about a probability: then the limit is one. -/
def atMostOne (hi : Nat × Nat) : Nat × Nat := if hi.2 < hi.1 then (1, 1) else hi

/-- A rate that has an upper limit, or something was unlikely, also has the upper limit one. -/
theorem capped {x lo hi : Rat} {unlikely : Prop} (h : (lo ≤ x ∧ x ≤ hi) ∨ unlikely) (one : x ≤ 1) :
    (lo ≤ x ∧ x ≤ (1 : Rat) / 1) ∨ unlikely :=
  h.imp_left fun l => ⟨l.1, Rat.le_trans one (by decide +kernel)⟩

/-- The last check before the message with the results: Lean's own commands go on after an error in a proof. -/
def allProved (at' : Syntax) : CommandElabM Unit := do
  if (← get).messages.hasErrors then throwErrorAt at' "the claims do not follow from the checks"

/-- Read the numbers, find the limits, and prove the theorems. -/
def loadDrawn (name run : Ident) (path : StrLit) (other : Option Ident) : CommandElabM Unit := inTurn do
  let ns ← getCurrNamespace
  let base := ns ++ name.getId
  let old := ns ++ run.getId
  let new := ns ++ (other.getD run).getId
  let clock ← IO.mkRef (← IO.monoMsNow)
  let S ← match readDraws (← IO.FS.readFile path.getString) with
    | .ok S => pure S
    | .error e => throwError "{path}: {e}"
  let N ← countNodes old
  -- the bound of the certificate, without rounding
  let T := mkConst (old ++ `search)
  let field (f : Name) : CommandElabM Nat := valueOf (mkApp (mkConst f) T)
  let x ← valueOf (mkApp (mkConst ``Site.x) (mkConst (item old "site" (N - 1))))
  let k ← field ``LocalTables.k
  let U₁ := x >>> (k * (← field ``LocalTables.z)) % 2 ^ k
  let U₂ := 2 ^ (← field ``LocalTables.s)
  -- for weaker noise the prices are smaller, and so is the bound
  let (r₁, r₂) ← if other.isSome then ratioOf (new ++ `below) else pure (1, 1)
  let t ← if other.isSome then lengthOf (mkConst (old ++ `levels)) else pure 0
  let (U₁, U₂) := (U₁ * r₁ ^ t, U₂ * r₂ ^ t)
  let (U₁, U₂) := (U₁ / U₁.gcd U₂, U₂ / U₁.gcd U₂)
  unless S.bound.1 * U₂ = U₁ * S.bound.2 do
    throwErrorAt path "the draws were made with the bound {S.bound.1}/{S.bound.2}, but the certificate has the bound {U₁}/{U₂}"
  let κ ← valueOf (mkApp (mkConst ``Shape.κ) (mkConst (old ++ `shape)))
  -- the limits
  let low := findGuess S.n S.d₁ S.d₂ (S.n - S.sure) S.sure
  let high := findGuess S.n S.d₁ S.d₂ S.possible S.possible
  let someLow := low.u < low.v
  let someHigh := high.u < high.v
  let (lo₁, lo₂) := if someLow then roundDown (U₁ * (low.v - low.u)) (U₂ * low.v) else (0, 1)
  let (hi₁, hi₂) := if someHigh then roundUp (U₁ * high.u) (U₂ * high.v) else roundUp U₁ U₂
  refuseAboveOne "all decoders within the contract" (lo₁, lo₂)
  let found ← lap clock
  -- no two edges flip the same
  let near := mkConst (item old "ref" (N - 1))
  let far := mkConst (item old "ref" (N - 2))
  for b in [0:N] do
    evaluate (item base "apart" b) (mkApp3 (mkConst ``LocalTables.apartOk) T (mkConst (item old "arms" b)) (lit 0))
  let apart (b : Nat) : Expr := mkAppN (mkConst ``LocalTables.Apart.mk) (#[T, near, far] ++
    #["ref", "arms", "inner", "rim", "node"].map (fun s => mkConst (item old s b)) ++ #[mkConst (item base "apart" b)])
  let property := mkApp3 (mkConst ``LocalTables.Apart) T near far
  prove (base ++ `apart_all) (mkApp3 (mkConst ``All) property (lit 0) (lit N)) (allOf property apart 0 N)
  let edges ← lap clock
  -- the theorems
  let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
  let of (a : Name) := mkIdent (`_root_ ++ old ++ a)
  let num (n : Nat) := Syntax.mkNatLit n
  let ratio (a b : Nat) : CommandElabM (TSyntax `term) := `((($(num a) : Rat) / $(num b)))
  let circuit := mkIdent (`_root_ ++ new ++ `circuit)
  let U ← ratio U₁ U₂
  let r ← if other.isSome then ratio r₁ r₂ else `((1 : Rat))
  let δ ← ratio S.d₁ S.d₂
  let D := mkIdent `D
  let spec ← if κ = 0 then `(MinWeight $(of `graph) $D) else `(MinWeight $(of `graph) $D $(num κ))
  elabCommand <| ← `(/-- One draw: a set of edges from the search of the certificate, faults that flip them, and the noise
    of all other operations.  The result is `none` if the draw is void or not accepted. -/
    noncomputable def $(id `draw) : Chance (Option Drawn.Tally) := LocalTables.draw $(of `search) $(of `part) $r $U $circuit)
  addDocStringCore (base ++ `draw) (s!"One draw: a set of edges from the search of the certificate, faults that flip them, "
    ++ s!"and the noise of all other operations of the circuit ({new}.circuit.channels {old}.part).  The result is `none` if "
    ++ s!"the draw is void or not accepted.  The bound of this law is U = {U₁}/{U₂}: the numbers in the file must come from "
    ++ "draws that were made with this U.")
  elabCommand <| ← `(/-- So many draws on which all decoders within the contract fail, or so few on which one of them may
    fail, have a small probability. -/
    def $(id `unlikely) : Prop :=
      Chance.Pr (shots $(id `draw) $(num S.n)) (fun l =>
        $(num S.sure) ≤ Chance.number (Drawn.Sure $(of `part) $(num κ)) l) ≤ $δ ∨
      Chance.Pr (shots $(id `draw) $(num S.n)) (fun l =>
        Chance.number (Drawn.Maybe $(of `part) $(num κ)) l ≤ $(num S.possible)) ≤ $δ)
  let from_ := s!"  The numbers come from {S.n} draws with the bound U = {U₁}/{U₂}."
  let guess (g : Chance.Guess) : CommandElabM (TSyntax `term) := `(⟨$(num g.u), $(num g.v), $(num g.down), $(num g.up)⟩)
  let test (a : Name) (k : Nat) (g : Chance.Guess) : CommandElabM Unit :=
    evaluate (base ++ a) (mkAppN (mkConst ``nearOk) (#[S.n, k, g.u, g.v, S.d₁, S.d₂, g.down, g.up].map lit))
  let positive ← `((by decide +kernel : 0 ≤ $U))
  let lower ← if someLow then
      test `low (S.n - S.sure) low
      `(Chance.lowerLimit_of (n := $(num S.n)) (a := $(num S.sure)) (d₁ := $(num S.d₁)) (d₂ := $(num S.d₂)) $positive
        $(← guess low) $(id `low) (by decide +kernel))
    else `(Chance.lowerLimit_zero $positive)
  let upper ← if someHigh then
      test `high S.possible high
      `(Chance.upperLimit_of (n := $(num S.n)) (b := $(num S.possible)) (d₁ := $(num S.d₁)) (d₂ := $(num S.d₂)) $positive
        $(← guess high) $(id `high) (by decide +kernel))
    else `(Chance.upperLimit_all $positive (by decide +kernel))
  let limits ← lap clock
  let below ← if other.isSome then `($(mkIdent (`_root_ ++ new ++ `below))) else `(Circuit.below_self (by decide +kernel))
  let order ← if other.isSome then `(LocalTables.sets_order $(of `counted) (t := $(num t)) rfl)
    else `(fun _ _ => Nat.zero_le _)
  let lo ← if lo₁ = 0 then `((0 : Rat)) else ratio lo₁ lo₂
  let hi ← ratio hi₁ hi₂
  elabCommand <| ← `(/-- The law of one draw is a law: no probability in it is negative, and they add up to one. -/
    theorem $(id `proper) : Chance.Proper $(id `draw) :=
      LocalTables.draw_proper (U := $U) (r := $r) (t := $(num t)) $(of `nodes) (LocalTables.apart_of rfl $(id `apart_all))
        $(of `checked) (by decide +kernel) (by decide +kernel) $below $order (by decide +kernel))
  elabCommand <| ← `(/-- Limits from both sides, or the numbers of draws were unlikely. -/
    theorem $(id `drawn) {$D : Nat → Nat} (h : $spec) :
        ($lo ≤ Circuit.ler $circuit $D ∧ Circuit.ler $circuit $D ≤ $hi) ∨ $(id `unlikely) :=
      LocalTables.drawn (U := $U) (n := $(num S.n)) (a := $(num S.sure)) (b := $(num S.possible)) (δ := $δ) (lo := $lo)
        (hi := $hi) (r := $r) (t := $(num t)) $(of `nodes) (LocalTables.apart_of rfl $(id `apart_all)) $(of `checked)
        (by decide +kernel) (by decide +kernel) $below $order (by decide +kernel) (by decide +kernel) $lower $upper h)
  let g := Nat.gcd (2 * S.d₁) S.d₂
  elabCommand <| ← `(/-- What this is worth.  A rule guesses limits for all numbers of draws, and a guess that does not pass
    the check is replaced by a trivial limit.  Then some decoder within the contract violates the limits that result from
    independent draws with at most this probability. -/
    theorem $(id `confidence) (guess₁ guess₂ : Nat → Chance.Guess) :
        Chance.Pr (shots $(id `draw) $(num S.n)) (fun l => ∃ $D:ident : Nat → Nat, $spec ∧
          ¬ (Chance.lowerOf $U $(num S.n) $(num S.d₁) $(num S.d₂) guess₁
                (Chance.number (Drawn.Sure $(of `part) $(num κ)) l) ≤ Circuit.ler $circuit $D ∧
              Circuit.ler $circuit $D ≤ Chance.upperOf $U $(num S.n) $(num S.d₁) $(num S.d₂) guess₂
                (Chance.number (Drawn.Maybe $(of `part) $(num κ)) l))) ≤ $(← ratio (2 * S.d₁ / g) (S.d₂ / g)) :=
      Rat.le_trans (LocalTables.drawn_confidence (r := $r) (t := $(num t)) $(of `nodes)
        (LocalTables.apart_of rfl $(id `apart_all)) $(of `checked) (by decide +kernel) (by decide +kernel) $below $order
        (by decide +kernel) (by decide +kernel) (by decide +kernel)
        (fun a _ => Chance.lowerOf_limit $positive _ _ _ guess₁ a)
        (fun b _ => Chance.upperOf_limit $positive _ _ _ guess₂ b))
        (by decide +kernel))
  addDocStringCore (base ++ `drawn) ("Limits from both sides, or the numbers of draws were unlikely." ++ from_)
  -- one decoder
  let limitsOf (what low' high' : String) (k : Nat) : CommandElabM (TSyntax `term × TSyntax `term × TSyntax `term ×
      TSyntax `term × String) := do
    let low := findGuess S.n S.d₁ S.d₂ (S.n - k) k
    let high := findGuess S.n S.d₁ S.d₂ k k
    let (lo₁, lo₂) := if low.u < low.v then roundDown (U₁ * (low.v - low.u)) (U₂ * low.v) else (0, 1)
    let (hi₁, hi₂) := if high.u < high.v then roundUp (U₁ * high.u) (U₂ * high.v) else roundUp U₁ U₂
    refuseAboveOne what (lo₁, lo₂)
    let (low', high') := (Name.mkSimple low', Name.mkSimple high')
    let lower ← if low.u < low.v then
        test low' (S.n - k) low
        `(Chance.lowerLimit_of (n := $(num S.n)) (a := $(num k)) (d₁ := $(num S.d₁)) (d₂ := $(num S.d₂)) $positive
          $(← guess low) $(id low') (by decide +kernel))
      else `(Chance.lowerLimit_zero $positive)
    let upper ← if high.u < high.v then
        test high' k high
        `(Chance.upperLimit_of (n := $(num S.n)) (b := $(num k)) (d₁ := $(num S.d₁)) (d₂ := $(num S.d₂)) $positive
          $(← guess high) $(id high') (by decide +kernel))
      else `(Chance.upperLimit_all $positive (by decide +kernel))
    let lo ← if lo₁ = 0 then `((0 : Rat)) else ratio lo₁ lo₂
    return (lower, upper, lo, ← ratio hi₁ hi₂, s!"at least {lo₁}/{lo₂} and at most {hi₁}/{hi₂}")
  let part := of `part
  let mut decoder := ""
  if let some k := S.least then
    let (lower, upper, lo, hi, said) ← limitsOf "the decoder Graph.least" "leastLow" "leastHigh" k
    let answers ← `(Graph.least $(of `graph))
    elabCommand <| ← `(/-- Limits from both sides for the decoder that answers with the least observables of a lightest
      explanation, or the number of accepted draws on which it is wrong was unlikely. -/
      theorem $(id `least) :
          ($lo ≤ Circuit.ler $circuit $answers ∧ Circuit.ler $circuit $answers ≤ $hi) ∨
            Chance.Unlikely $(id `draw) $(num S.n) $(num k) $(num k) (Drawn.Wrong $part (Graph.least $part))
              (Drawn.Wrong $part (Graph.least $part)) $δ :=
        LocalTables.drawn_least (U := $U) (n := $(num S.n)) (a := $(num k)) (b := $(num k)) (δ := $δ) (lo := $lo)
          (hi := $hi) (r := $r) (t := $(num t)) $(of `nodes) (LocalTables.apart_of rfl $(id `apart_all)) $(of `checked)
          (by decide +kernel) (by decide +kernel) $below (by decide +kernel) $order (by decide +kernel) $lower $upper)
    addDocStringCore (base ++ `least) (s!"Limits from both sides for the decoder that answers each syndrome with the least "
      ++ s!"observables of its lightest explanations, `Graph.least {old}.graph`, or the number of accepted draws on which it "
      ++ s!"is wrong, {k}, was unlikely.  Nothing is assumed about a decoder.{from_}")
    elabCommand <| ← `(/-- What this is worth: the limits that result from independent draws for this decoder are wrong with
      at most this probability. -/
      theorem $(id `least_confidence) (guess₁ guess₂ : Nat → Chance.Guess) :
          Chance.Pr (shots $(id `draw) $(num S.n)) (fun l =>
            ¬ (Chance.lowerOf $U $(num S.n) $(num S.d₁) $(num S.d₂) guess₁
                  (Chance.number (Drawn.Wrong $part (Graph.least $part)) l) ≤ Circuit.ler $circuit $answers ∧
                Circuit.ler $circuit $answers ≤ Chance.upperOf $U $(num S.n) $(num S.d₁) $(num S.d₂) guess₂
                  (Chance.number (Drawn.Wrong $part (Graph.least $part)) l))) ≤ $(← ratio (2 * S.d₁ / g) (S.d₂ / g)) :=
        Rat.le_trans (LocalTables.drawn_least_confidence (r := $r) (t := $(num t)) $(of `nodes)
          (LocalTables.apart_of rfl $(id `apart_all)) $(of `checked) (by decide +kernel) (by decide +kernel) $below
          (by decide +kernel) $order (by decide +kernel) (by decide +kernel)
          (fun a _ => Chance.lowerOf_limit $positive _ _ _ guess₁ a)
          (fun b _ => Chance.upperOf_limit $positive _ _ _ guess₂ b))
          (by decide +kernel))
    decoder := s!"the decoder Graph.least that is wrong on {k} draws: {said}; "
  if let some k := S.wrong then
    let (lower, upper, lo, hi, said) ← limitsOf "the decoder" "decoderLow" "decoderHigh" k
    let reads ← `(∀ s, $D s = $D (s &&& Graph.touched $part))
    elabCommand <| ← `(/-- Limits from both sides for one decoder within the contract that reads only the detectors of the
      part, or the number of accepted draws on which it is wrong was unlikely. -/
      theorem $(id `decoder) {$D : Nat → Nat} (reads : $reads) (h : $spec) :
          ($lo ≤ Circuit.ler $circuit $D ∧ Circuit.ler $circuit $D ≤ $hi) ∨
            Chance.Unlikely $(id `draw) $(num S.n) $(num k) $(num k) (Drawn.Wrong $part $D) (Drawn.Wrong $part $D) $δ :=
        LocalTables.drawn_decoder (U := $U) (n := $(num S.n)) (a := $(num k)) (b := $(num k)) (δ := $δ) (lo := $lo)
          (hi := $hi) (r := $r) (t := $(num t)) $(of `nodes) (LocalTables.apart_of rfl $(id `apart_all)) $(of `checked)
          (by decide +kernel) (by decide +kernel) $below reads (by decide +kernel) $order (by decide +kernel) $lower $upper
          h)
    elabCommand <| ← `(/-- A lower limit for any decoder that reads only the detectors of the part, with or without a
      contract: or so many accepted draws on which it is wrong were unlikely. -/
      theorem $(id `decoder_lower) {$D : Nat → Nat} (reads : $reads) :
          $lo ≤ Circuit.ler $circuit $D ∨ Chance.Pr (shots $(id `draw) $(num S.n))
            (fun l => $(num k) ≤ Chance.number (Drawn.Wrong $part $D) l) ≤ $δ :=
        LocalTables.drawn_decoder_lower (U := $U) (n := $(num S.n)) (a := $(num k)) (δ := $δ) (lo := $lo)
          (r := $r) (t := $(num t)) $(of `nodes) (LocalTables.apart_of rfl $(id `apart_all)) $(of `checked)
          (by decide +kernel) (by decide +kernel) $below (by decide +kernel) $order (by decide +kernel) reads $lower)
    elabCommand <| ← `(/-- What this is worth: the limits that result from independent draws for one such decoder are
      wrong with at most this probability. -/
      theorem $(id `decoder_confidence) (guess₁ guess₂ : Nat → Chance.Guess) {$D : Nat → Nat} (reads : $reads)
          (h : $spec) :
          Chance.Pr (shots $(id `draw) $(num S.n)) (fun l =>
            ¬ (Chance.lowerOf $U $(num S.n) $(num S.d₁) $(num S.d₂) guess₁
                  (Chance.number (Drawn.Wrong $part $D) l) ≤ Circuit.ler $circuit $D ∧
                Circuit.ler $circuit $D ≤ Chance.upperOf $U $(num S.n) $(num S.d₁) $(num S.d₂) guess₂
                  (Chance.number (Drawn.Wrong $part $D) l))) ≤ $(← ratio (2 * S.d₁ / g) (S.d₂ / g)) :=
        Rat.le_trans (LocalTables.drawn_decoder_confidence (r := $r) (t := $(num t)) $(of `nodes)
          (LocalTables.apart_of rfl $(id `apart_all)) $(of `checked) (by decide +kernel) (by decide +kernel) $below reads
          (by decide +kernel) $order (by decide +kernel) (by decide +kernel)
          (fun a _ => Chance.lowerOf_limit $positive _ _ _ guess₁ a)
          (fun b _ => Chance.upperOf_limit $positive _ _ _ guess₂ b) h)
          (by decide +kernel))
    addDocStringCore (base ++ `decoder) (s!"Limits from both sides for one decoder within the contract that reads only the "
      ++ s!"detectors of the part, or the number of accepted draws on which it is wrong, {k}, was unlikely.{from_}")
    decoder := s!"{decoder}the decoder that is wrong on {k} draws: {said}; "
  allProved name
  let smaller := if other.isSome then s!"prices times {r₁}/{r₂}, bound times ({r₁}/{r₂})^{t}; " else ""
  logInfo m!"logical error rate at least {lo₁}/{lo₂} and at most {hi₁}/{hi₂}, or the numbers of draws were unlikely; {""
    }{S.sure} sure and {S.possible} possible failures in {S.n} draws with the bound {U₁}/{U₂}; {decoder}{smaller}milliseconds: search {found}, {""
    }edges {edges}, limits {limits}, claim {← lap clock}"

syntax (name := drawnCertificate) "drawn_certificate " ident " from " ident str (" for " ident)? : command

elab_rules : command
  | `(drawn_certificate $name from $run $path $[for $other]?) => atomically <| withLargeProofs do loadDrawn name run path other

end LerProof.Load
