import LerProof.Show
import LerProof.ShowSyndromes
import LerProof.Ends
import LerProof.ToldCircuit
/-!
# The steps of a derivation, read from its proof

`show_derivation name "file"` goes through the proof term of a theorem that states `Derives D X B ⋈ q`, and writes one line for each rule
that the proof uses, from the premises to the end.  So the steps are those that the kernel has checked.  A line has the name of the rule, the
judgement, and what the step rests on, if the proof of a premise uses one of the lemmas that `reasonOf` knows.

The names in the statements are written as formulas.  `T` are the errors, `s` is what the decoder sees of them, `L(T)` what they flip, and `c` is
the answer, or `⊥`.  `E`, `F` and `W` are sets of edges, `C` is a set of edges that corrects `s`, and `∂` are the detectors that such a set flips.
-/
namespace LerProof.Load
open Lean Meta Elab Command

/-- An event as a formula. -/
partial def eventOf (B : Expr) : MetaM String := do
  if B.isLambda then return ← lambdaTelescope B fun _ b => do
    if b.isAppOfArity ``Not 1 && b.appArg!.isAppOf ``Experiment.agree then return other
    if b.isAppOf ``Experiment.apart then return "∀ C, ∂C = s ∧ C is lightest → L(C) ≠ L(T)"
    if b.isAppOf ``Circuit.Chains.within then return "∀ E, ∂E = s ∧ L(E) = L(T) → E contains a chain of the table"
    return toString (← ppExpr b)
  match B.getAppFn.constName? with
  | some ``Experiment.otherAnswer => return "c ≠ ⊥ ∧ c ≠ L(T)"
  | some ``Experiment.noneOrOther => return "c = ⊥ ∨ c ≠ L(T)"
  | some ``Experiment.disagree => return other
  | _ => return toString (← ppExpr B)
where
  other := "∃ C, ∂C = s ∧ C is lightest ∧ L(C) ≠ L(T)"

/-- The program of an experiment with the decoder `D`, which is any function if it is a variable. -/
partial def experimentOf (X D : Expr) : MetaM String := do
  let decoder ← match D.getAppFn with
    | .fvar _ => pure "D(s)   for every function D : s ↦ c, so for every program"
    | f => pure s!"{f.constName?.elim "D" (·.getString!)}(s)"
  let seen ← match X.getAppFn.constName?, X.getAppArgs with
    | some ``Experiment.only, #[_, mask] => pure s!"∂T &&& {← ppExpr mask}"
    | some ``Circuit.withNoise, _ => pure "∂T"
    | _, _ => match ← unfoldDefinition? X with
      | some X => return ← experimentOf X D
      | none => throwError "not a circuit with its noise: {X}"
  return s!"T ← noise ; s := {seen} ; c ← {decoder}"

/-- What a decoder promises, as a triple.  Its text comes from the statement of the triple. -/
def promiseOf (C S spec : Expr) : MetaM String := do
  let name := match C.getAppFn.constName? with
    | some ``matchingProgram => "matching"
    | _ => toString C.getAppFn
  withLocalDeclD `s (mkConst ``Nat) fun s => withLocalDeclD `c (mkApp (mkConst ``Option [0]) (mkConst ``Nat)) fun c => do
    let post := (mkApp2 spec s c).headBeta
    let post ← match post.getAppFn.constName? with
      | some ``lightestOrNone => pure "c = ⊥ ∨ ∃ C, ∂C = s ∧ C is lightest ∧ c = L(C)"
      | some ``lightestAnswer => pure "∃ C, ∂C = s ∧ C is lightest ∧ c = L(C)"
      | _ => return toString (← ppExpr post)
    return s!"\{{← ppExpr (mkApp S s).headBeta}} {name} \{{post}}"

/-- The numerator and the denominator of a closed fraction. -/
def ratioOf (q : Expr) : MetaM (Option (Nat × Nat)) := do
  let_expr HDiv.hDiv _ _ _ _ a b := q | return none
  let some a ← natIn a | return none
  let some b ← natIn b | return none
  return some (a, b)
where
  natIn (e : Expr) : MetaM (Option Nat) := do
    match e.nat? with
    | some n => return some n
    | none => match_expr e with
      | Nat.cast _ _ n => evalNat n
      | _ => return none

/-- `⋈ q` as text. -/
def boundOf (s q : Expr) : MetaM String := do
  let sign := match s.constName? with
    | some ``Sign.le => "≤"
    | some ``Sign.ge => "≥"
    | _ => "="
  match ← ratioOf q with
  | some (a, b) => return s!"{sign} {a}/{b}"
  | none => match q.getAppFn.constName? with
    | some ``Experiment.ℙ => return s!"{sign} the sum of the probabilities of these T"
    | some ``Experiment.Shares.sum => return s!"{sign} the sum of the shares"
    | some ``rsum =>
      if (q.find? (·.isAppOf ``Circuit.Chains.price)).isSome then return s!"{sign} Σ F ∏ e ∈ F, p(e)   for the chains F of the table"
      return s!"{sign} {← ppExpr q}"
    | _ => return s!"{sign} {← ppExpr q}"

/-- The names of the rules.  H-promise and H-differ need one triple for all syndromes. -/
def ruleOf : Name → Option String
  | ``Derives.sum => some "H-sum"
  | ``Derives.promise_spec => some "H-promise"
  | ``Derives.differ_spec => some "H-differ"
  | ``Derives.twins | ``Derives.pairs => some "H-twins"
  | ``Derives.union => some "H-union"
  | ``Derives.minus => some "H-minus"
  | ``Derives.upper | ``Derives.lower => some "H-weaken"
  | ``Derives.both => some "H-both"
  | ``Derives.noise => some "H-noise"
  | _ => none

/-- What the premise `p` of a rule rests on, if its proof uses one of these lemmas. -/
def reasonOf (p : Expr) : MetaM (Option String) := do
  let uses (names : List Name) : Option Expr := p.find? fun e => names.any (e.isAppOf ·)
  if let some e := uses [``Syndromes.Sum.lower, ``Syndromes.Sum.upper] then
    let some (sum : Expr) ← e.getAppArgs.findM? fun a => return (← whnfR (← inferType a)).isAppOf ``Syndromes.Sum | return none
    -- for another order of the edges, the sum is the one for the edges in the order of the table
    let sum := if sum.isAppOfArity ``Syndromes.Sum.perm 8 then sum.appArg! else sum
    let #[_, sel, G, _, _] := (← whnfR (← inferType sum)).getAppArgs | return none
    return ← sumReason sel G (e.isAppOf ``Syndromes.Sum.upper)
  if (uses [``Circuit.Chains.marked_le]).isSome then
    return "the union bound; p(e) is at least the probability of the faults that flip e"
  if let some e := uses [``Circuit.Chains.table] then
    let some t := e.getAppArgs.back? | return none
    let places ← sizeOf (← mkAppM ``Circuit.Chains.places #[t])
    let edges ← sizeOf (← mkAppM ``Circuit.Chains.count #[t])
    return s!"the table: one row of numbers for each of {places} places, {edges} edges; the kernel has checked its inequalities"
  if (uses [``Circuit.Chains.within_of]).isSome then
    return "if C is lightest, ∂E = ∂C and L(E) ≠ L(C), then E contains a chain"
  if (uses [``Gives.shares_total]).isSome then
    let some (e : Expr) := uses [``Grid.Balance.Checked.gives_strip, ``Grid.Balance.Checked.gives_every, ``Grid.Pool.Facts.gives_every] | return none
    let some B ← e.getAppArgs.findM? fun a => return (← inferType a).isConstOf ``Grid.Balance | return none
    let route := mkApp (mkConst ``Grid.Balance.route) B
    let sheet := mkApp (mkConst ``Grid.Route.sheet) route
    let doors ← sizeOf (mkApp (mkConst ``Grid.Route.count) route)
    let places ← sizeOf (mkApp (mkConst ``Grid.Sheet.n) sheet)
    let edges ← sizeOf (mkApp (mkConst ``Grid.Sheet.m) sheet)
    return s!"the table: its walks lead through {doors} doors at {places} places, {edges} edges; the kernel has checked its inequalities"
  if (uses [``Gives.shares]).isSome then
    let sets := "E and E ⊕ W for a walk W of the table, ∂E = ∂(E ⊕ W) and L(E) ≠ L(E ⊕ W); no E gives away more than ℙ[E]"
    if (uses [``Grid.Balance.Checked.gives_strip, ``Grid.Balance.Checked.gives_every]).isSome then return s!"the pairs: sets of edges {sets}"
    if (uses [``Grid.Pool.Facts.gives_every]).isSome then return s!"the pairs: sets of marks {sets}; a mark is an edge with all that its faults flip"
  if (uses [``Circuit.withNoise_law]).isSome then return "only the law of (s, L(T)) matters"
  return none

/-- One step: the proof of a definition or a theorem is put in its place. -/
def openProof (e : Expr) : MetaM Expr := do
  let e := e.consumeMData.headBeta
  if let .letE _ _ v b _ := e then return b.instantiate1 v
  let some c := e.getAppFn.constName? | throwError "the proof has no rule here: {e}"
  let info ← getConstInfo c
  let some v := info.value? (allowOpaque := true) | throwError "{c} has no proof that can be read"
  return (v.instantiateLevelParams info.levelParams e.getAppFn.constLevels!).beta e.getAppArgs

/-- The lines of a proof of `Derives D X B ⋈ q`, where `stated` is its statement. -/
partial def stepsOf (e stated : Expr) (out : Array String) : MetaM (Array String) := do
  let e := e.consumeMData.headBeta
  if e.isAppOf ``Derives.promise || e.isAppOf ``Derives.differ then throwError "the triple is not one for all syndromes"
  let some rule := e.getAppFn.constName? >>= ruleOf | stepsOf (← openProof e) stated out
  let mut out := out
  let mut reason := none
  for a in e.getAppArgs do
    let t := (← instantiateMVars (← inferType a)).headBeta
    if t.isAppOf ``Derives then out ← stepsOf a t out
    else if t.isAppOf ``Promises then
      let #[_, C, S, spec] := t.getAppArgs | throwError "not a triple: {t}"
      let loops := if (a.find? fun e => e.isConstOf ``matching_spec || e.isConstOf ``matching_promises).isSome then ", with invariants for its loops" else ""
      out := out.push s!"H-decoder\t{← promiseOf C S spec}\tproved about the program of the decoder{loops}, for every s"
    else if t.isAppOf ``Experiment.Shares || (← isProof a) then reason := reason <|> (← reasonOf a)
  let #[_, _, B, s, q] := stated.getAppArgs | throwError "not a judgement: {stated}"
  return out.push s!"{rule}\tℙ[{← eventOf B}] {← boundOf s q}{reason.elim "" ("\t" ++ ·)}"

/-- Write the steps of a derivation to a file, and show them. -/
elab "show_derivation " name:ident path:str : command => do
  let c ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo name
  let lines ← liftTermElabM do
    let info ← getConstInfo c
    let some v := info.value? (allowOpaque := true) | throwError "{c} has no proof"
    lambdaTelescope v fun xs b => do
      let stated ← instantiateForall info.type xs
      let #[D, X, _, _, _] := stated.getAppArgs | throwError "not a judgement: {stated}"
      stepsOf b stated #[s!"program\t{← experimentOf X D}"]
  IO.FS.writeFile path.getString (linesOf lines)
  logInfo m!"{c}:\n{"\n".intercalate lines.toList}"

end LerProof.Load
