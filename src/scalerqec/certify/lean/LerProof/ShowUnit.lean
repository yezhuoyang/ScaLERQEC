import LerProof.PerRound
import LerProof.ShowBorn
/-!
# The unit of a paper as the last line of a derivation

`rate_per_round new from old 3 9 root 1 1000 bound 7 1000 "file"` takes a theorem `old` that states `Source.Rate S n D B ⋈ q` and proves `new`, which says the same about the
formula of `PerRound.lean` for 3 rounds and 9 copies, with the end `7 / 1000`.  The fraction `1 / 1000` is close to the rate of one round, on the side that makes the proof go through.
Then it writes the lines of `old` to the file, and one more.
-/
namespace LerProof.Load
open Lean Meta Elab Command

/-- What the rule rests on. -/
def unitReason (rounds copies : Nat) : String :=
  let named := (if rounds == 1 then [] else [s!"{rounds} rounds"]) ++ if copies == 1 then [] else [s!"{copies} copies"]
  s!"the formula for {" and ".intercalate named}. It assumes that they fail independently and equally often, which is not proved"

/-- `1 - ((1 + (1 - 2 P) ^ (1 / d)) / 2) ^ k` -/
def unitFormula (P : String) (rounds copies : Nat) : String :=
  if rounds == 1 then s!"1 − (1 − {P})^{copies}"
  else if copies == 1 then s!"(1 − (1 − 2·{P})^(1/{rounds}))/2"
  else s!"1 − ((1 + (1 − 2·{P})^(1/{rounds}))/2)^{copies}"

elab "rate_per_round " new:ident " from " old:ident rounds:num copies:num " root " p:num q:num " bound " a:num b:num path:str : command => atomically do
  let c ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo old
  let name := (← getCurrNamespace) ++ new.getId
  let (rounds, copies) := (rounds.getNat, copies.getNat)
  if rounds == 1 && copies == 1 then throwError "one round and one copy: this is the rate itself"
  let lines ← liftTermElabM do
    let info ← getConstInfo c
    let fraction (x y : TSyntax `num) : TermElabM Expr := do
      instantiateMVars (← Term.elabTermEnsuringType (← `(($x : Rat) / $y)) (mkConst ``Rat))
    let (root, bound) := (← fraction p q, ← fraction a b)
    Term.synthesizeSyntheticMVarsNoPostponing
    let (root, bound) := (← instantiateMVars root, ← instantiateMVars bound)
    let old := mkConst c (info.levelParams.map mkLevelParam)
    let (type, proof) ← forallTelescope info.type fun xs t => do
      let_expr Source.Rate S n D B s v := t | throwError "not a rate of a circuit in a file: {t}"
      let rule ← match_expr s with
        | Sign.ge => pure ``Source.Rate.per_round_ge
        | Sign.le => pure ``Source.Rate.per_round_le
        | _ => throwError "not an end: {s}"
      let mut proof := mkAppN (mkConst rule) #[S, n, D, B, v, bound, mkNatLit rounds, mkNatLit copies, root]
      for _ in [0:4] do
        let .forallE _ p _ _ ← whnf (← inferType proof) | throwError "not a condition"
        proof := mkApp proof (← mkDecideProof p)
      proof := mkApp proof (mkAppN old xs)
      return (← mkForallFVars xs (← instantiateMVars (← inferType proof)), ← mkLambdaFVars xs proof)
    addDecl <| .thmDecl { name, levelParams := info.levelParams, type, value := proof }
    let some v := info.value? (allowOpaque := true) | throwError "{c} has no proof"
    lambdaTelescope v fun xs b => do
      let stated ← instantiateForall info.type xs
      let_expr Source.Rate _ _ _ B s _ := stated | throwError "not a rate of a circuit in a file: {stated}"
      let steps ← bornSteps b stated
      return steps.push (lineOf "H-unit" s!"{unitFormula s!"ℙ[{← resultOf B}]" rounds copies} {← boundOf s bound}" (unitReason rounds copies) #[steps.size - 1])
  IO.FS.writeFile path.getString (linesOf lines)
  logInfo m!"{name}:\n{"\n".intercalate lines.toList}"

end LerProof.Load
