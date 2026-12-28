import LerProof.LoadSampled
import LerProof.LoadWeaker
import LerProof.Show
import LerProof.Strata
/-!
# From a sample with many faults to a theorem

The command

    stratified_certificate sample "other.stim" from run "circuit.stim" t shots failures "δ"

is for a sample of runs in which `t` faults or more occur, see `Strata`: a decoder has failed `failures` times in `shots`
such runs, which were taken elsewhere.

* `run` is the name of a certificate for the circuit in `circuit.stim`.  Its theorem `run.corrects` says that every decoder
  within the contract corrects all combinations of `k` faults or fewer, where `t` is at most `k + 1`.
* The runs were drawn from the circuit in `other.stim`.  It has the same operations, but its faults may be more likely or
  less likely than those in `circuit.stim`.  Both can be the same file.

The command defines `sample.circuit` and proves

    theorem sample.many : sample.circuit.many t ≤ x / y
    theorem sample.stratified {D : Nat → Nat} (h : MinWeight run.graph D) (large : hi < sample.circuit.ler D) :
        atMost (sample.circuit.rateFrom D t) shots failures ≤ δ

with the assumptions that `run.corrects` has.  In words: `t` faults or more occur with a probability of at most `x / y`.  If
the logical error rate of the decoder were larger than `hi`, then so few failures in so many runs with `t` faults or more
would have had a probability of at most `δ`.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command

/-- What the kernel will find after these operations, see `Strata.along`. -/
def limitsAfter (den t : Nat) (ops : List Op) (n V : Nat) : Except String (Nat × Nat) := do
  let one := 2 ^ 120
  let step := Strata.step one 120 248 (one <<< (248 * (t - 1))) (fill 248 (one - 1) t) (fill 248 (2 ^ 128 - 1) t)
  let mut out := (n, V)
  for op in ops do
    if let .noise l := op then
      let p := (l.map Fault.p).sum
      if den < p then throw s!"the probabilities of the faults at one operation add up to {p}/{den}"
      out := (out.1 + 1, step (p * one / den) out.2)
  return out

/-- Have the kernel compute how likely `t` faults or more are in `new.circuit`, one stretch after the other.  This proves
`new.manyOk`, where the limit is the least fraction with five digits.  Returns the limit. -/
def proveMany (new : Name) (C : Circuit) (t : Nat) : CommandElabM (Nat × Nat) := do
  let op := mkConst ``Op
  -- the numbers at the beginning and after each stretch
  let mut marks := #[(0, 0)]
  for ops in stretchesOf C do
    let j := marks.size - 1
    let (n, V) := marks.back!
    let (n', V') ← match limitsAfter C.den t ops n V with
      | .ok r => pure r
      | .error e => throwError e
    evaluate (item new "many" j) (mkAppN (mkConst ``Strata.alongFirst)
      #[lit C.den, lit t, mkApp2 (mkConst ``Strata.same) (lit n') (lit V'), mkConst (item new "twins" j), lit n, lit V])
    marks := marks.push (n', V')
  let (n, V) := marks.back!
  let (x, y) := roundUp (V % 2 ^ 248) (2 ^ 120)
  let last := mkApp2 (mkConst ``Strata.final) (lit x) (lit y)
  evaluate (new ++ `last) (mkAppN (mkConst ``Strata.along) #[lit C.den, lit t, last, nil op, lit n, lit V])
  let mut proof := mkConst (new ++ `last)
  let mut ops := nil op
  for j in (List.range (marks.size - 1)).reverse do
    let ((n, V), (n', V')) := (marks[j]!, marks[j + 1]!)
    let part := mkConst (item new "ops" j)
    proof := mkAppN (mkConst ``Strata.along_append) #[lit C.den, lit t, last, mkConst (item new "twins" j), part, ops,
      lit n, lit V, lit n', lit V', mkConst (item new "first" j), mkConst (item new "many" j), proof]
    ops := append op part ops
  let circuit := mkConst (new ++ `circuit)
  prove (new ++ `manyOk) (mkApp3 (mkConst ``Eq [1]) (mkConst ``Bool)
      (mkAppN (mkConst ``Strata.manyOk) #[circuit, lit t, lit x, lit y]) (mkConst ``Bool.true))
    (mkAppN (mkConst ``Strata.manyOk_of_along) #[circuit, lit t, lit x, lit y,
      mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) (mkConst ``Bool.true), proof])
  return (x, y)

/-- Prove `new.corrects` from `base.corrects`: the decoder corrects all combinations of fewer than `t` faults, and this does
not depend on the noise.  The assumptions about the decoder stay the same, whatever they are. -/
def carryOver (new base : Name) (t : Nat) : CommandElabM Unit := liftTermElabM do
  let corrects := base ++ `corrects
  unless (← getEnv).contains corrects do throwError "{corrects} is missing, so nothing is known about few faults"
  Meta.forallTelescope (← getConstInfo corrects).type fun xs claim => do
    let (``Circuit.Corrects, #[C, D, k]) := claim.getAppFnArgs | throwError "{corrects} has another form than expected"
    unless C == mkConst (base ++ `circuit) do throwError "{corrects} is about another circuit"
    let k ← natOf k
    unless t ≤ k + 1 do throwError "the runs have {t} faults or more, but {corrects} is only about {k} faults"
    let few ← Meta.mkAppM ``Circuit.Below.corrects #[mkConst (new ++ `below), mkAppN (mkConst corrects) xs]
    let less ← Meta.mkDecideProof (← Meta.mkAppM ``LE.le #[mkNatLit (t - 1), mkNatLit k])
    let type := mkApp3 (mkConst ``Circuit.Corrects) (mkConst (new ++ `circuit)) D (mkNatLit (t - 1))
    let value ← instantiateMVars (← Meta.mkLambdaFVars xs (← Meta.mkAppM ``Circuit.Corrects.mono #[few, less]))
    let name := new ++ `corrects
    addDecl <| .thmDecl { name, levelParams := [], type := ← Meta.mkForallFVars xs type, value }

/-- Put everything together: the theorems `new.many` and `new.stratified`.  The numbers are those of `Circuit.stratified`. -/
def claimStrata (new : Name) (t x y n k d₁ d₂ a b : Nat) : CommandElabM Unit := do
  let id (n : Name) := mkIdent (`_root_ ++ new ++ n)
  let num (n : Nat) := Syntax.mkNatLit n
  elabCommand <| ← `(/-- How likely so many faults are. -/
    theorem $(id `many) : Circuit.many $(id `circuit) $(num t) ≤ ($(num x) : Rat) / $(num y) :=
      (Strata.manyOk_sound $(id `manyOk)).2.2)
  liftTermElabM do
    Meta.forallTelescope (← getConstInfo (new ++ `corrects)).type fun xs corrects => do
      let D ← Term.exprToSyntax (corrects.getArg! 1)
      let few ← Term.exprToSyntax (mkAppN (mkConst (new ++ `corrects)) xs)
      let type ← Term.elabTermEnsuringType (← `((large : ($(num a) : Rat) / $(num b) < Circuit.ler $(id `circuit) $D) →
        atMost (Circuit.rateFrom $(id `circuit) $D $(num t)) $(num n) $(num k) ≤ ($(num d₁) : Rat) / $(num d₂))) (mkSort 0)
      let proof ← `(Circuit.stratified $(id `manyOk) $(id `tail) (by decide +kernel) $few)
      let value ← Term.elabTermEnsuringType proof type
      Term.synthesizeSyntheticMVarsNoPostponing
      addDecl <| .thmDecl { name := new ++ `stratified, levelParams := []
                            type := ← instantiateMVars (← Meta.mkForallFVars xs type)
                            value := ← instantiateMVars (← Meta.mkLambdaFVars xs value) }
  liftCoreM <| addDocStringCore (new ++ `stratified)
    "If the logical error rate were larger, so few failures in so many runs with many faults would be unlikely."

/-- Read the files, find the limits, and prove the theorem.  The function `read` gets the circuit of `run` and returns the
circuit of the samples, which must have the same operations. -/
def loadStrata (name : Ident) (read : Circuit → CommandElabM Circuit) (run : Ident) (stim : StrLit) (t n k : Nat)
    (δ : StrLit) : CommandElabM Unit := do
  let ns ← getCurrNamespace
  let (new, base) := (ns ++ name.getId, ns ++ run.getId)
  let clock ← IO.mkRef (← IO.monoMsNow)
  let lap : CommandElabM Nat := do
    let now ← IO.monoMsNow
    return now - (← clock.modifyGet fun before => (before, now))
  let (d₁, d₂) ← match Stim.decimal δ.getString with
    | .ok d => pure (d.m, 10 ^ d.k)
    | .error e => throwError e
  unless 0 < d₁ && d₁ < d₂ do throwError "{δ} is not a probability between zero and one"
  if t = 0 then throwError "every run has zero faults or more, so sampled_certificate is the right command"
  if n < k then throwError "{k} failures are more than {n} shots"
  let some (u₁, u₂) := leastLimit n k d₁ d₂ | throwError "{k} failures in {n} shots exclude no failure rate"
  let search ← lap
  let C ← readCircuit stim
  let C' ← read C
  let (a, b) := largestRatio C' C
  if b = 0 then throwErrorAt name "{name}: a fault has the probability zero in {stim}, so nothing is known about it"
  proveBelow new base C' C a b
  carryOver new base t
  let circuits ← lap
  evaluate (new ++ `tail) (mkAppN (mkConst ``tailOk) (#[n, k, u₁, u₂, d₁, d₂].map lit))
  let tail ← lap
  let (x, y) ← proveMany new C' t
  let (hi, ten) := roundUp (x * u₁) (y * u₂)
  claimStrata new t x y n k d₁ d₂ hi ten
  logInfo m!"the logical error rate is at most {hi}/{ten}, or so few failures ({k} in {n} runs with {t} faults or more) had {""
    }a probability of at most {d₁}/{d₂}; so many faults have a probability of at most {x}/{y}; a fault is up to {a}/{b} {""
    }times as likely as in {run}; {C'.ops.length} operations; milliseconds: search {search}, circuits {circuits}, {""
    }failures {tail}, faults {← lap}"

elab "stratified_certificate " name:ident other:str " from " run:ident stim:str t:num shots:num failures:num δ:str : command => atomically do
  withLargeProofs do loadStrata name (readOther · other) run stim t.getNat shots.getNat failures.getNat δ

end LerProof.Load
