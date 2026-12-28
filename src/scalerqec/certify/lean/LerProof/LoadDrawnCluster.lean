import LerProof.DrawnListed
import LerProof.LoadCluster
import LerProof.LoadDrawn
/-!
# From draws of the cluster route to a theorem

The command `drawn_cluster_certificate name from run "draws.txt"` is for draws that were made elsewhere from the certificate
`run`, which the command `cluster_certificate` has loaded.  The file has a name and numbers in each line:

    draws 1000000
    sure 12
    possible 3456
    wrong 345 345
    lower plain 300
    top 24
    price 1 1000
    bound 16882 1000000000
    confidence 0.999

* `draws`: so many draws were made;
* `sure`, `possible`: on so many of them the draw was accepted and all decoders within the contract fail, and on so many it
  was accepted and one of them may fail;
* `wrong a b` (optional): the draw was accepted and one decoder within the contract, the one that the limits are for, is
  wrong: on at least `a` draws and on at most `b`.  The two numbers differ by the draws for which this was not found out;
* `lower word k` (optional, any number of lines): on so many draws the draw was accepted and some decoder, with or without
  a contract, is wrong.  This gives a lower limit for it, in a theorem with the name `word`;
* `top`: logical operators with up to so many symptoms are on the list of the draws;
* `price a b`: the price `a / b` of each symptom in the draws.  It must be the largest price of a symptom of the circuit;
* `bound x y`: the number `U = x / y` of the law.  The kernel checks that it is at least the first part of the union bound,
  with the numbers of logical operators that the certificate has proved (`run.counts`), and so at least what the prices of
  the list add up to (`Graph.halves_le`);
* `confidence`: so sure the two limits are to be.

The command defines

* `name.channels := run.circuit.symptomChannels run.graph`, the noisy operations of the circuit: one channel for each noisy
  operation, in the order of the circuit, with one option `(p, i)` for each of its faults.  Here `p / run.circuit.den` is the
  probability of the fault, and `i` is the number of the edge of `run.graph` that flips what this fault alone flips, or
  nothing.  The kernel can evaluate this list, so it can be compared with the operations of a sampler;
* `name.draw rule`, the law of one draw with these channels, for a rule that accepts draws (`Drawn.drawHalf`);
* `name.unlikely rule`;

and it proves

    theorem name.acting : Acting run.circuit run.dets run.obs run.price name.channels

    theorem name.proper (rule) : (name.draw rule).Proper
    theorem name.rule : ∃ rule, run.graph.Chooses 0 top rule
    theorem name.drawn {rule} (chooses : run.graph.Chooses 0 top rule) {D} (h : MinWeight run.graph D) :
        (lo ≤ run.circuit.ler D ∧ run.circuit.ler D ≤ hi) ∨ name.unlikely rule
    theorem name.decoder {rule} (chooses : run.graph.Chooses 0 top rule) {D} (h : MinWeight run.graph D) :
        (lo ≤ run.circuit.ler D ∧ run.circuit.ler D ≤ hi) ∨
          (name.draw rule).Unlikely n a b (Drawn.Wrong run.graph D) (Drawn.Wrong run.graph D) δ
    theorem name.word (D) (rule) : lo ≤ run.circuit.ler D ∨
        Pr (shots (name.draw rule) n) (fun l => k ≤ number (Drawn.Wrong run.graph D) l) ≤ δ

`name.acting` says that the channels act like the noise of the circuit (`Acting`): the faults of one operation exclude each
other, all faults behind a symptom together have at most its price, and the circuit ends with a syndrome and observables
exactly as often as the channels leave symptoms that show them.  For this the kernel checks that no two symptoms flip the
same (`name.apart`).  The theorems about draws hold for every list of channels with these properties (`Cluster.Counted`).

There are also `name.confidence`, `name.decoder_confidence`, which tell what the procedure is worth: limits that are computed in this
way are wrong with a probability of at most `1 - confidence`, no matter how the guesses for them are made.  The upper limits
contain the probability of more than `top / 2` faults, which the command computes.

That the draws were independent and had the law `name.draw rule` for a rule with the property `chooses`, that the numbers in
the file are the right ones, and that the decoder whose mistakes were counted is the function `D` of the theorem, cannot be
proved here.  These facts come from the program that made the draws.

The doc text of the theorems names the bound `U` of the draws.  A file without draws is refused, and so are numbers that lead
to a lower limit above one.  An upper limit above one is replaced by one.  If something fails, the command adds nothing.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command

/-- The numbers in a file of draws for the cluster route. -/
structure ClusterDraws where
  n : Nat
  sure : Nat
  possible : Nat
  /-- On how many draws one decoder is wrong: at least and at most. -/
  wrong : Option (Nat × Nat)
  /-- Numbers of draws on which other decoders are wrong, with names for the theorems. -/
  lower : Array (String × Nat)
  top : Nat
  /-- The price of each symptom, as a fraction. -/
  q₁ : Nat
  q₂ : Nat
  x : Nat
  y : Nat
  /-- The probability that is allowed for each of the two limits to be wrong, as a fraction. -/
  d₁ : Nat
  d₂ : Nat

/-- Read a file with a name and numbers in each line. -/
def readClusterDraws (text : String) : Except String ClusterDraws := do
  let mut found : List (String × List String) := []
  let mut lower : Array (String × Nat) := #[]
  for line in text.splitOn "\n" do
    match (line.trimAscii.toString.splitOn " ").filter (· ≠ "") with
    | [] => pure ()
    | ["lower", word, value] =>
      let some k := value.toNat? | throw s!"{value} is not a number"
      unless word.all Char.isAlpha && !word.isEmpty do throw s!"{word} is not a word of letters"
      if ["draw", "unlikely", "proper", "drawn", "confidence", "rule", "rest", "bound", "low", "high", "channels", "acting",
          "apart"].contains word || word.startsWith "decoder" || word.endsWith "Low" || lower.any (·.1 = word) then
        throw s!"the name {word} is taken"
      lower := lower.push (word, k)
    | name :: values =>
      if (found.lookup name).isSome then throw s!"there are two lines with the name {name}"
      found := (name, values) :: found
  let names := ["draws", "sure", "possible", "top", "price", "bound", "confidence"]
  unless names.all fun a => (found.lookup a).isSome do throw s!"lines with the names {", ".intercalate names} are expected"
  if let some (name, _) := found.find? fun (a, _) => !(a = "wrong" || names.contains a) then
    throw s!"there is no line with the name {name}"
  let numbers (name : String) (count : Nat) : Except String (List Nat) := do
    let values := (found.lookup name).getD []
    unless values.length = count do throw s!"{name} is followed by {count} number{if count = 1 then "" else "s"}"
    values.mapM fun v => match v.toNat? with
      | some n => pure n
      | none => throw s!"{name}: {v} is not a number"
  let number (name : String) : Except String Nat := do return ((← numbers name 1).head?).getD 0
  let n ← number "draws"
  let sure ← number "sure"
  let possible ← number "possible"
  if n = 0 then throw "there are no draws"
  if possible < sure then throw s!"{sure} sure failures are more than {possible} possible ones"
  if n < possible then throw s!"{possible} accepted draws are more than {n} draws"
  let wrong ← match found.lookup "wrong" with
    | none => pure none
    | some _ => do
      let l ← numbers "wrong" 2
      let (a, b) := (l.head!, l.getLast!)
      if b < a then throw s!"wrong: {a} is more than {b}"
      -- a decoder within the contract fails on all sure failures and only on possible ones
      if a < sure then throw s!"the decoder is wrong on at least {a} draws, but {sure} draws are sure failures"
      if possible < b then throw s!"the decoder may be wrong on {b} draws, but only {possible} draws are possible failures"
      pure (some (a, b))
  for (word, k) in lower do
    if n < k then throw s!"{word}: {k} accepted draws are more than {n} draws"
  let top ← number "top"
  let (x, y) := let l := (← numbers "bound" 2); (l.head!, l.getLast!)
  if x = 0 || y = 0 then throw "the bound is not a positive fraction"
  let (q₁, q₂) := let l := (← numbers "price" 2); (l.head!, l.getLast!)
  let [confidence] := (found.lookup "confidence").getD [] | throw "confidence is followed by one number"
  let c ← Stim.decimal confidence
  unless 0 < c.m && c.m < 10 ^ c.k do throw "the confidence is not a probability between zero and one"
  let (d₁, d₂) := (10 ^ c.k - c.m, 2 * 10 ^ c.k)
  return { n, sure, possible, wrong, lower, top, q₁, q₂, x := x / x.gcd y, y := y / x.gcd y, d₁ := d₁ / d₁.gcd d₂, d₂ := d₂ / d₁.gcd d₂ }

/-- A number in the statement of a theorem. -/
private def numberIn (e : Expr) : CommandElabM Nat := liftTermElabM do
  let v ← Meta.whnf e
  let some n := v.rawNatLit? | throwError "{e} is not a number"
  return n

/-- `n! `. -/
private def factorialOf (n : Nat) : Nat := (List.range n).foldl (fun x i => x * (i + 1)) 1

/-- Read the numbers, find the limits, and prove the theorems. -/
def loadDrawnCluster (name run : Ident) (path : StrLit) : CommandElabM Unit := inTurn do
  let ns ← getCurrNamespace
  let base := ns ++ name.getId
  let old := ns ++ run.getId
  let clock ← IO.mkRef (← IO.monoMsNow)
  let S ← match readClusterDraws (← IO.FS.readFile path.getString) with
    | .ok S => pure S
    | .error e => throwErrorAt path "{path}: {e}"
  -- the numbers of the certificate: the largest price, the sum of the prices, and their denominator
  let env ← getEnv
  let (some counted, some price) := (env.find? (old ++ `pass ++ `counted), env.find? (old ++ `price))
    | throwErrorAt run "{run} does not come from the command cluster_certificate"
  let most ← numberIn counted.type.getAppArgs[4]!
  let sum ← numberIn counted.type.getAppArgs[5]!
  let some den := price.value!.getAppArgs[1]!.rawNatLit? | throwErrorAt run "the prices of {run} have another form"
  unless S.q₁ * den = most * S.q₂ && S.q₂ ≠ 0 do
    throwErrorAt path "the draws have the price {S.q₁}/{S.q₂} for each symptom, but the largest price is {most}/{den}"
  -- the bound of the draws is at least the first part of the union bound
  let number := mkConst (old ++ `number)
  LoadCluster.check (base ++ `bound)
    (mkAppN (mkConst ``unionOk) #[lit most, lit den, lit 0, lit S.top, number, lit S.x, lit S.y])
    s!"the bound {S.x}/{S.y} of the draws is less than the first part of the union bound for logical operators up to {S.top}"
  -- the probability of more than `top / 2` faults
  let K := (S.top + 2) / 2
  let (t₁, t₂) := roundUp (sum ^ K) (den ^ K * factorialOf K)
  LoadCluster.check (base ++ `rest) (mkAppN (mkConst ``unionOk) #[lit 0, lit den, lit sum, lit S.top,
    .lam `w nat (lit 0) .default, lit t₁, lit t₂]) s!"more than {S.top / 2} faults may be more likely than {t₁}/{t₂}"
  -- no two symptoms flip the same, so it is known which fault belongs to which symptom
  let modulus := 18446744073709551557
  LoadCluster.check (base ++ `apart) (mkApp2 (mkConst ``Graph.apartOk) (lit modulus) (mkConst (old ++ `symptoms)))
    "two symptoms of the circuit flip the same, or have the same remainder"
  let checked ← lap clock
  -- the terms
  let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
  let of (a : Name) := mkIdent (`_root_ ++ old ++ a)
  let num (n : Nat) := Syntax.mkNatLit n
  let ratio (a b : Nat) : CommandElabM (TSyntax `term) := `((($(num a) : Rat) / $(num b)))
  let value (a b : Nat) : CommandElabM (TSyntax `term) := if a = 0 then `((0 : Rat)) else ratio a b
  let circuit := of `circuit
  let graph := of `graph
  let U ← `((($(num S.x) : Nat) : Rat) / ($(num S.y) : Nat))
  let q ← `((($(num most) : Nat) : Rat) / ($(num den) : Nat))
  let δ ← ratio S.d₁ S.d₂
  let D := mkIdent `D
  let rule := mkIdent `rule
  let spec ← `(MinWeight $graph $D)
  let chooses ← `(Graph.Chooses $graph 0 $(num S.top) $rule)
  let counted := mkIdent (`_root_ ++ old ++ `pass ++ `counted)
  let positive ← `((by decide +kernel : (0 : Rat) ≤ $U))
  let pos ← `((by decide +kernel : (0 : Rat) < $U))
  -- limits from numbers of draws
  let guess (g : Chance.Guess) : CommandElabM (TSyntax `term) := `(⟨$(num g.u), $(num g.v), $(num g.down), $(num g.up)⟩)
  let test (a : Name) (k : Nat) (g : Chance.Guess) : CommandElabM Unit :=
    evaluate (base ++ a) (mkAppN (mkConst ``nearOk) (#[S.n, k, g.u, g.v, S.d₁, S.d₂, g.down, g.up].map lit))
  let lowerOf (tag : Name) (count : Nat) : CommandElabM (TSyntax `term × Nat × Nat) := do
    let g := findGuess S.n S.d₁ S.d₂ (S.n - count) count
    if g.u < g.v then
      test tag (S.n - count) g
      let (lo₁, lo₂) := roundDown (S.x * (g.v - g.u)) (S.y * g.v)
      let proof ← `(Chance.lowerLimit_of (n := $(num S.n)) (a := $(num count)) (d₁ := $(num S.d₁)) (d₂ := $(num S.d₂))
        (lo := $(← value lo₁ lo₂)) $positive $(← guess g) $(id tag) (by decide +kernel))
      return (proof, lo₁, lo₂)
    else return (← `(Chance.lowerLimit_zero $positive), 0, 1)
  -- the upper limit has the rest in it
  let upperOf (tag : Name) (count : Nat) : CommandElabM (TSyntax `term × TSyntax `term × (Nat × Nat)) := do
    let g := findGuess S.n S.d₁ S.d₂ count count
    let (h₁, h₂) := if g.u < g.v then roundUp (S.x * g.u) (S.y * g.v) else roundUp S.x S.y
    let proof ← if g.u < g.v then
        test tag count g
        `(Chance.upperLimit_of (n := $(num S.n)) (b := $(num count)) (d₁ := $(num S.d₁)) (d₂ := $(num S.d₂))
          (hi := $(← ratio h₁ h₂)) $positive $(← guess g) $(id tag) (by decide +kernel))
      else `(Chance.upperLimit_all (hi := $(← ratio h₁ h₂)) $positive (by decide +kernel))
    return (proof, ← ratio h₁ h₂, roundUp (h₁ * t₂ + t₁ * h₂) (h₂ * t₂))
  let rest ← `((($(num t₁) : Nat) : Rat) / ($(num t₂) : Nat))
  let draw ← `($(id `draw) $rule)
  let acting := id `acting
  -- if an upper limit is above one, the theorem has the limit one, because the circuit is proper
  let cap (sum : Nat × Nat) (proof : TSyntax `term) : CommandElabM (TSyntax `term) :=
    if atMostOne sum = sum then pure proof
    else `(capped $proof (Circuit.ler_le_one (Track.Coupled.proper $acting) $D))
  elabCommand <| ← `(/-- The noisy operations of the circuit: one channel for each, in the order of the circuit, with the
    probability of each fault and the number of the edge of the graph that this fault alone flips. -/
    noncomputable def $(id `channels) : List Channel := Circuit.symptomChannels $circuit $graph)
  addDocStringCore (base ++ `channels) (s!"The noisy operations of `{old}.circuit`, computed from it: one channel for each, in "
    ++ s!"the order of the circuit.  A channel has an option `(p, i)` for each fault of the operation: the fault has the "
    ++ s!"probability `p` divided by the denominator of the circuit, and `i` is the number of the edge of `{old}.graph` that "
    ++ "flips the detectors and observables which this fault alone flips, or `none` if it flips nothing.")
  elabCommand <| ← `(/-- These channels act like the noise of the circuit: the faults of one operation exclude each other, all
    faults behind a symptom together have at most its price, and an event of the circuit is as likely as the choices of
    symptoms that show it. -/
    theorem $acting : Acting $circuit $(of `dets) $(of `obs) $(of `price) $(id `channels) :=
      Sweep.acting_graph $(of (`pass ++ `read)) $(of (`pass ++ `rows)) $(of (`pass ++ `accounts))
        $(of (`pass ++ `stretches)) $(id `apart) (by decide +kernel) $(of `same))
  elabCommand <| ← `(/-- One draw: a half of an irreducible logical operator with at most `top` symptoms, faults that flip
    its symptoms, and the noise of all other operations.  The draw is accepted if the rule names this half for the pattern,
    and then with one divided by the number of ways to find the pattern from this half.  The result is `none` if the draw is
    void or not accepted. -/
    noncomputable def $(id `draw) ($rule : Drawn.Tally → Nat) : Chance (Option Drawn.Tally) :=
      Drawn.drawHalf (Circuit.den $circuit) $graph $(num S.top) $q $U $rule $(id `channels))
  addDocStringCore (base ++ `draw) (s!"One draw: a half of an irreducible logical operator with at most {S.top} symptoms, "
    ++ s!"faults that flip its symptoms, and the noise of all other operations (`{base}.channels`).  The draw is accepted if "
    ++ "the rule names this half for the pattern, and then with one divided by the number of ways to find the pattern from "
    ++ "this half.  The result is `none` if the draw is void or not accepted.  "
    ++ s!"The bound of this law is U = {S.x}/{S.y}, and the numbers in the file come from draws with this U.")
  elabCommand <| ← `(/-- The law of one draw is a law: no probability in it is negative, and they add up to one. -/
    theorem $(id `proper) ($rule : Drawn.Tally → Nat) : Chance.Proper $draw :=
      Cluster.Counted.draw_proper $counted $acting $(id `bound) $rule)
  elabCommand <| ← `(/-- There is a rule with the property that the theorems ask for. -/
    theorem $(id `rule) : ∃ $rule:ident : Drawn.Tally → Nat, $chooses :=
      Graph.chooses_exists (Cluster.weight_of_ones $(mkIdent (`_root_ ++ old ++ `pass ++ `ones))) (by decide) $(num S.top))
  elabCommand <| ← `(/-- So many draws on which all decoders within the contract fail, or so few on which one of them may
    fail, have a small probability. -/
    def $(id `unlikely) ($rule : Drawn.Tally → Nat) : Prop :=
      Chance.Unlikely $draw $(num S.n) $(num S.sure) $(num S.possible) (Drawn.Sure $graph 0) (Drawn.Maybe $graph 0) $δ)
  -- the two events of the contract
  let (low, lo₁, lo₂) ← lowerOf `low S.sure
  let (high, raw, sum) ← upperOf `high S.possible
  let (hi₁, hi₂) := atMostOne sum
  refuseAboveOne "all decoders within the contract" (lo₁, lo₂)
  let from_ := s!"  The numbers come from {S.n} draws with the bound U = {S.x}/{S.y}."
  let lo ← value lo₁ lo₂
  let hi ← ratio hi₁ hi₂
  let limits ← cap sum <| ← `(Cluster.Counted.drawn (δ := $δ) (lo := $lo) (hi := $raw) (hi' := $(← ratio sum.1 sum.2))
    $counted $acting $(id `bound) $pos $(id `rest) chooses $low $high (by decide +kernel) h)
  elabCommand <| ← `(/-- Limits from both sides for all decoders within the contract, or the numbers of draws were
    unlikely. -/
    theorem $(id `drawn) {$rule : Drawn.Tally → Nat} (chooses : $chooses) {$D : Nat → Nat} (h : $spec) :
        ($lo ≤ Circuit.ler $circuit $D ∧ Circuit.ler $circuit $D ≤ $hi) ∨ $(id `unlikely) $rule := $limits)
  addDocStringCore (base ++ `drawn)
    ("Limits from both sides for all decoders within the contract, or the numbers of draws were unlikely." ++ from_)
  let g := Nat.gcd (2 * S.d₁) S.d₂
  let twice ← ratio (2 * S.d₁ / g) (S.d₂ / g)
  elabCommand <| ← `(/-- What this is worth.  A rule guesses limits for all numbers of draws, and a guess that does not pass
    the check is replaced by a trivial limit.  Then some decoder within the contract violates the limits that result from
    independent draws with at most this probability. -/
    theorem $(id `confidence) (guess₁ guess₂ : Nat → Chance.Guess) {$rule : Drawn.Tally → Nat} (chooses : $chooses) :
        Chance.Pr (shots $draw $(num S.n)) (fun l => ∃ $D:ident : Nat → Nat, $spec ∧
          ¬ (Chance.lowerOf $U $(num S.n) $(num S.d₁) $(num S.d₂) guess₁
                (Chance.number (Drawn.Sure $graph 0) l) ≤ Circuit.ler $circuit $D ∧
              Circuit.ler $circuit $D ≤ Chance.upperOf $U $(num S.n) $(num S.d₁) $(num S.d₂) guess₂
                (Chance.number (Drawn.Maybe $graph 0) l) + $rest)) ≤ $twice :=
      Rat.le_trans (Cluster.Counted.drawn_confidence $counted $acting $(id `bound) $pos $(id `rest)
        (by decide +kernel) chooses
        (fun a _ => Chance.lowerOf_limit $positive _ _ _ guess₁ a)
        (fun b _ => Chance.upperOf_limit $positive _ _ _ guess₂ b))
        (by decide +kernel))
  let mut texts := #[s!"logical error rate of each decoder within the contract at least {lo₁}/{lo₂} and at most {hi₁}/{hi₂}"]
  -- one decoder within the contract
  if let some (a, b) := S.wrong then
    let (low, lo₁, lo₂) ← lowerOf `decoderLow a
    let (high, raw, sum) ← upperOf `decoderHigh b
    let (hi₁, hi₂) := atMostOne sum
    refuseAboveOne "the decoder" (lo₁, lo₂)
    let lo ← value lo₁ lo₂
    let hi ← ratio hi₁ hi₂
    let limits ← cap sum <| ← `(Cluster.Counted.decoder (δ := $δ) (lo := $lo) (hi := $raw)
      (hi' := $(← ratio sum.1 sum.2)) $counted $acting $(id `bound) $pos $(id `rest) chooses $low $high (by decide +kernel) h)
    elabCommand <| ← `(/-- Limits from both sides for one decoder within the contract, or the numbers of accepted draws on
      which it is wrong were unlikely. -/
      theorem $(id `decoder) {$rule : Drawn.Tally → Nat} (chooses : $chooses) {$D : Nat → Nat} (h : $spec) :
          ($lo ≤ Circuit.ler $circuit $D ∧ Circuit.ler $circuit $D ≤ $hi) ∨
            Chance.Unlikely $draw $(num S.n) $(num a) $(num b) (Drawn.Wrong $graph $D) (Drawn.Wrong $graph $D) $δ := $limits)
    addDocStringCore (base ++ `decoder) ("Limits from both sides for one decoder within the contract, or the numbers of "
      ++ s!"accepted draws on which it is wrong, {a} to {b}, were unlikely.{from_}")
    elabCommand <| ← `(/-- What this is worth: the limits that result from independent draws for one decoder within the
      contract are wrong with at most this probability. -/
      theorem $(id `decoder_confidence) (guess₁ guess₂ : Nat → Chance.Guess) {$rule : Drawn.Tally → Nat}
          (chooses : $chooses) {$D : Nat → Nat} (h : $spec) :
          Chance.Pr (shots $draw $(num S.n)) (fun l =>
            ¬ (Chance.lowerOf $U $(num S.n) $(num S.d₁) $(num S.d₂) guess₁
                  (Chance.number (Drawn.Wrong $graph $D) l) ≤ Circuit.ler $circuit $D ∧
                Circuit.ler $circuit $D ≤ Chance.upperOf $U $(num S.n) $(num S.d₁) $(num S.d₂) guess₂
                  (Chance.number (Drawn.Wrong $graph $D) l) + $rest)) ≤ $twice :=
        Rat.le_trans (Cluster.Counted.decoder_confidence $counted $acting $(id `bound) $pos $(id `rest)
          (by decide +kernel) chooses
          (fun a _ => Chance.lowerOf_limit $positive _ _ _ guess₁ a)
          (fun b _ => Chance.upperOf_limit $positive _ _ _ guess₂ b) h)
          (by decide +kernel))
    texts := texts.push s!"of the decoder that is wrong on {a} to {b} draws at least {lo₁}/{lo₂} and at most {hi₁}/{hi₂}"
  -- any decoder
  for (word, k) in S.lower do
    let (low, lo₁, lo₂) ← lowerOf (.mkSimple (word ++ "Low")) k
    refuseAboveOne word (lo₁, lo₂)
    let lo ← value lo₁ lo₂
    elabCommand <| ← `(/-- A lower limit for any decoder, with or without a contract, and any rule: or so many accepted
      draws on which it is wrong were unlikely. -/
      theorem $(id (.mkSimple word)) ($D : Nat → Nat) ($rule : Drawn.Tally → Nat) :
          $lo ≤ Circuit.ler $circuit $D ∨ Chance.Pr (shots $draw $(num S.n))
            (fun l => $(num k) ≤ Chance.number (Drawn.Wrong $graph $D) l) ≤ $δ :=
        Cluster.Counted.decoder_lower (δ := $δ) (lo := $lo) $counted $acting $(id `bound) $pos $low $D $rule)
    addDocStringCore (base ++ .mkSimple word) ("A lower limit for any decoder, with or without a contract, and any rule: or "
      ++ s!"so many accepted draws on which it is wrong, {k}, were unlikely.{from_}")
    texts := texts.push s!"of a decoder that is wrong on {k} draws ({word}) at least {lo₁}/{lo₂}"
  allProved name
  logInfo m!"{"; ".intercalate texts.toList}; or the numbers of draws were unlikely; {S.sure} sure and {S.possible} {""
    }possible failures in {S.n} draws with the bound {S.x}/{S.y} and the price {most}/{den}; more than {S.top / 2} faults: at most {t₁}/{t₂}; {""
    }milliseconds: checks {checked}, claims {← lap clock}"

syntax (name := drawnClusterCertificate) "drawn_cluster_certificate " ident " from " ident str : command

elab_rules : command
  | `(drawn_cluster_certificate $name from $run $path) => atomically <| withLargeProofs do loadDrawnCluster name run path

end LerProof.Load
