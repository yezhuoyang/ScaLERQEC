import LerProof.Show
import LerProof.ShowSyndromes
import LerProof.SyndromesGroups
import LerProof.OneEvent
import LerProof.ToldCircuit
/-!
# The steps of a derivation, read from its proof

`show_derivation name "file"` goes through the proof term of a theorem that states `Derives D X B ⋈ q`, and writes one line for each rule
that the proof uses, from the premises to the end.  So the steps are those that the kernel has checked.  Between tabs, a line has the name of the
rule, the judgement, what is to be said about it, and the numbers of the lines that it uses.  The first line has the number 0.  It is the program.

A line with the name `kernel` is no rule.  It is a fact about the errors, or about numbers, that a premise of the next rule rests on, if the proof of
this premise uses one of the lemmas that `factsOf` knows.

The names in the statements are written as formulas.  `T` are the errors, `s` is what the decoder sees of them, `L(T)` what they flip, and `c` is
the answer, or `⊥`.  `C`, `E` and `E'` are sets of edges, and `∂` are the detectors that such a set flips.  `F` ranges over the chains of the table, and `G`
over all sets of so many edges as the line says.
-/
namespace LerProof.Load
open Lean Meta Elab Command

/-- What the decoder gets of `∂T`: a mask, or everything. -/
partial def maskOf (X : Expr) : MetaM (Option Expr) := do
  match X.getAppFn.constName?, X.getAppArgs with
  | some ``Experiment.only, #[_, mask] => return some mask
  | some ``Circuit.withNoise, _ => return none
  | _, _ => match ← unfoldDefinition? X with
    | some X => maskOf X
    | none => throwError "not a circuit with its noise: {X}"

/-- For which syndromes `blossom` has a triple. -/
def light (k w : Expr) : MetaM String := return s!"∃ C, ∂C = s ∧ weight(C) < {← sizeOf w} ∧ |s| ≤ {← sizeOf k}"

/-- An event as a formula. -/
partial def eventOf (X B : Expr) : MetaM String :=
  withLocalDeclD `T (mkApp (mkConst ``Experiment.Error) X) fun T => withLocalDeclD `c (mkApp (mkConst ``Option [0]) (mkConst ``Nat)) fun c =>
    go (mkApp2 B T c).headBeta
where
  other := "∃ C, ∂C = s ∧ C is lightest ∧ L(C) ≠ L(T)"
  go (b : Expr) : MetaM String := do
    match b.getAppFn.constName?, b.getAppArgs with
    | some ``Experiment.otherAnswer, _ => return "c ≠ ⊥ ∧ c ≠ L(T)"
    | some ``Experiment.noneOrOther, _ => return "c = ⊥ ∨ c ≠ L(T)"
    | some ``Experiment.sameAnswer, _ => return "c = L(T)"
    | some ``Experiment.disagree, _ => return other
    | some ``Experiment.apart, _ => return "∀ C, ∂C = s ∧ C is lightest → L(C) ≠ L(T)"
    | some ``Experiment.beyond, #[_, _, _, k, w, _, _] => return s!"¬ ({← light k w})"
    | some ``ofLight, #[_, _, k, w, _] => light k w
    | some ``LT.lt, #[_, _, k, m] => if m.isAppOf ``fired then return s!"|s| > {← sizeOf k}" else return toString (← ppExpr b)
    | some ``Not, #[a] => if a.isAppOf ``Experiment.agree then return other else if a.isAppOf ``ofLight then return s!"¬ ({← go a})" else return toString (← ppExpr b)
    | some ``Or, #[a, b] => return s!"({← go a}) ∨ {← go b}"
    | some ``Circuit.Chains.within, #[_, _, part, _, _, X, _] =>
      let whole ← match ← maskOf X with
        | some mask => isDefEq mask part
        | none => pure false
      let seen ← if whole then pure "s" else pure s!"s &&& {← sizeOf part}"
      return s!"∀ E, ∂E = {seen} ∧ L(E) = L(T) → ∃ F, F ⊆ E"
    | _, _ => return toString (← ppExpr b)

/-- The program of an experiment with the decoder `D`, which is any function if it is a variable. -/
def experimentOf (X D : Expr) : MetaM String := do
  let decoder ← match D.getAppFn with
    | .fvar _ => pure "D(s)   for every function D : s ↦ c, so for every program"
    | f => pure s!"{f.constName?.elim "D" (·.getString!)}(s)"
  let seen ← match ← maskOf X with
    | some mask => pure s!"∂T &&& {← ppExpr mask}"
    | none => pure "∂T"
  return s!"T ← noise ; s := {seen} ; c ← {decoder}"

/-- What a decoder promises, as a triple.  Its text comes from the statement of the triple. -/
def promiseOf (C S spec : Expr) : MetaM String := do
  let name := match C.getAppFn.constName? with
    | some ``matchingProgram => "matching"
    | some ``blossomProgram => "blossom"
    | _ => toString C.getAppFn
  withLocalDeclD `s (mkConst ``Nat) fun s => withLocalDeclD `c (mkApp (mkConst ``Option [0]) (mkConst ``Nat)) fun c => do
    let post := (mkApp2 spec s c).headBeta
    let post ← match post.getAppFn.constName? with
      | some ``lightestOrNone => pure "c = ⊥ ∨ ∃ C, ∂C = s ∧ C is lightest ∧ c = L(C)"
      | some ``lightestAnswer => pure "∃ C, ∂C = s ∧ C is lightest ∧ c = L(C)"
      | some ``nearAnswer =>
        let κ ← sizeOf post.getAppArgs[1]!
        pure s!"∃ C, ∂C = s ∧ C is {if κ = 0 then "lightest" else s!"at most {κ} heavier than a lightest one"} ∧ c = L(C)"
      | _ => pure (toString (← ppExpr post))
    let pre := (mkApp S s).headBeta
    let pre ← match_expr pre with
      | ofLight _ _ k w _ => light k w
      | ofErrors _ _ k _ => pure s!"(∃ E, ∂E = s) ∧ |s| ≤ {← sizeOf k}"
      -- a syndrome is a number with one bit for each detector
      | LT.lt _ _ a b => if a == s && b.isAppOf ``HPow.hPow then pure "any s" else pure (toString (← ppExpr pre))
      | _ => pure (toString (← ppExpr pre))
    return s!"\{ {pre} } {name} \{ {post} }"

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

/-- `q` as text.  A long power of ten is written as a power. -/
def printed (q : Expr) : MetaM String := do
  if let some (a, b) ← ratioOf q then
    let zeros := (toString b).length - 1
    return if zeros > 12 && b == 10 ^ zeros then s!"{a}/10^{zeros}" else s!"{a}/{b}"
  match q.getAppFn.constName? with
  | some ``Experiment.ℙ => return "Σ T, ℙ[T]   for these T"
  | some ``Experiment.Shares.sum => return "Σ {E, E'}, share(E, E')"
  | some ``rsum =>
    if (q.find? (·.isAppOf ``Circuit.Chains.chains)).isSome then return "Σ F, ∏ e ∈ F, p(e)"
    if (q.find? (·.isAppOf ``sets)).isSome then return "Σ G, ∏ e ∈ G, p(e)"
    return (toString (← ppExpr q))
  | _ => return toString (← ppExpr q)

/-- `⋈ q` as text. -/
def boundOf (s q : Expr) : MetaM String := do
  let sign := match s.constName? with
    | some ``Sign.le => "≤"
    | some ``Sign.ge => "≥"
    | _ => "="
  return s!"{sign} {← printed q}"

/-- The names of the rules.  H-promise and H-differ need one triple for all syndromes. -/
def ruleOf : Name → Option String
  | ``Derives.sum => some "H-sum"
  | ``Derives.promise_spec | ``Derives.promise_rest => some "H-promise"
  | ``Derives.differ_spec => some "H-differ"
  | ``Derives.twins | ``Derives.pairs => some "H-twins"
  | ``Derives.union | ``Derives.union_le | ``Derives.union_sets => some "H-union"
  | ``Derives.minus | ``Derives.rest => some "H-minus"
  | ``Syndromes.groups_other | ``Syndromes.groups_same => some "H-groups"
  | ``Derives.upper | ``Derives.lower => some "H-weaken"
  | ``Derives.both => some "H-both"
  | ``Derives.noise => some "H-noise"
  | _ => none

/-- A part of a proof that uses one of these lemmas. -/
def usesOf (p : Expr) (names : List Name) : Option Expr := p.find? fun e => names.any (e.isAppOf ·)

/-- What the kernel has added up: the sum over all syndromes. -/
def sumFact (counts : Bool) (sum : Option Expr) : MetaM (String × String) := do
  let some sum := sum | throwError "no sum over the syndromes"
  -- for another order of the edges, the sum is the one for the edges in the order of the table
  let sum := if sum.isAppOfArity ``Syndromes.Sum.perm 8 then sum.appArg! else sum
  let #[_, sel, G, low, high] := (← whnfR (← inferType sum)).getAppArgs | throwError "not a sum: {sum}"
  let q := if counts then high else low
  return (s!"Σ T, ℙ[T] {if counts then "≤" else "≥"} {← printed q}", ← sumReason sel G counts)

/-- What the kernel has added up: the sum over all groups, from its statement.  `same` says for which of the two events. -/
def groupFact (same : Bool) (sum : Expr) : MetaM (Option (String × String)) := do
  let some (_, sum, _) := sum.eq? | return none
  let (``Syndromes.groups, #[κ, _, _, _, sel, G, K, low, high, unit]) := (sum.getAppFn.constName?.getD .anonymous, sum.getAppArgs) | return none
  let (low, high, unit) := (← sizeOf low, ← sizeOf high, ← sizeOf unit)
  let formula := if same then s!"Σ s, min o, ℙ[s ∧ L(T) = o] ≥ {unit - high}/{unit}" else s!"Σ s, (ℙ[s] − max o, ℙ[s ∧ L(T) = o]) ≥ {low}/{unit}"
  return some (formula, ← groupReason κ sel G K)

/-- The facts that the premise `p` of a rule rests on, if its proof uses one of these lemmas, each with what is to be said about it. -/
def factsOf (p : Expr) : MetaM (Array (String × String)) := do
  let mut out := #[]
  let argument (e : Expr) (name : Name) : MetaM Expr := do
    let info ← getConstInfo e.getAppFn.constName!
    forallTelescope info.type fun xs _ => do
      let mut found := none
      for x in xs, a in e.getAppArgs do if (← x.fvarId!.getUserName) == name then found := some a
      let some a := found | throwError "no argument {name}: {e}"
      return a
  if (usesOf p [``Circuit.Chains.within_of]).isSome then
    out := out.push ("C is lightest ∧ ∂E = ∂C ∧ L(E) ≠ L(C) → ∃ F, F ⊆ E", "from the inequalities of the table")
  if let some e := usesOf p [``Circuit.Chains.table] then
    let some t := e.getAppArgs.back? | throwError "no table: {e}"
    let places ← sizeOf (← mkAppM ``Circuit.Chains.places #[t])
    let edges ← sizeOf (← mkAppM ``Circuit.Chains.count #[t])
    let #[_, _, _, U, _] := (← whnfR (← inferType t)).getAppArgs | throwError "not a table: {t}"
    out := out.push (s!"Σ F, ∏ e ∈ F, p(e) ≤ {← printed U}", s!"from the inequalities of the table, one row of numbers for each of {places} places, {edges} edges")
  if let some e := usesOf p [``beyond_edges] then
    let (k, w) := (← sizeOf (← argument e `k), ← sizeOf (← argument e `w))
    out := out.push (s!"|∂E| > {2 * k} ∨ weight(E) > {k * w} → ∃ G ⊆ E, |G| = {k + 1}", s!"an edge has at most two detectors and weighs at most {w}")
  if let some e := usesOf p [``Circuit.Chains.sets_le] then
    let (k, r, ε) := (← sizeOf (← argument e `k), ← argument e `r, ← argument e `ε)
    out := out.push (s!"Σ G, ∏ e ∈ G, p(e) ≤ (Σ e, p(e))^{k} / {k}! ≤ {← printed ε}", s!"Σ e, p(e) ≤ {← printed r}")
  if let some e := usesOf p [``Syndromes.Sum.lower, ``Syndromes.Sum.upper] then
    out := out.push (← sumFact (e.isAppOf ``Syndromes.Sum.upper) (← e.getAppArgs.findM? fun a => return (← whnfR (← inferType a)).isAppOf ``Syndromes.Sum))
  if (usesOf p [``Gives.shares]).isSome then
    let marks := if (usesOf p [``Grid.Pool.Facts.gives_every]).isSome then
      "here E and E' are sets of marks: a mark is an edge with all that its faults flip" else ""
    out := out.push ("∂E = ∂E' ∧ L(E) ≠ L(E')", marks)
  if let some e := usesOf p [``Gives.shares_total] then
    let some B ← (usesOf p [``Grid.Balance.Checked.gives_strip, ``Grid.Balance.Checked.gives_every, ``Grid.Pool.Facts.gives_every]).bindM fun e =>
      e.getAppArgs.findM? fun a => return (← inferType a).isConstOf ``Grid.Balance | return out
    let route := mkApp (mkConst ``Grid.Balance.route) B
    let sheet := mkApp (mkConst ``Grid.Route.sheet) route
    let doors ← sizeOf (mkApp (mkConst ``Grid.Route.count) route)
    let places ← sizeOf (mkApp (mkConst ``Grid.Sheet.n) sheet)
    let edges ← sizeOf (mkApp (mkConst ``Grid.Sheet.m) sheet)
    out := out.push (s!"Σ \{E, E'}, share(E, E') ≥ {← printed (← argument e `q)}",
      s!"from the inequalities of the table, whose walks lead through {doors} doors at {places} places, {edges} edges")
  return out

/-- What is to be said about a rule, by one of its premises. -/
def reasonOf (p : Expr) : Option String :=
  if (usesOf p [``Circuit.withNoise_law]).isSome then some "only the law of (s, L(T)) matters" else none

/-- One step: the proof of a definition or a theorem is put in its place. -/
def openProof (e : Expr) : MetaM Expr := do
  let e := e.consumeMData.headBeta
  if let .letE _ _ v b _ := e then return b.instantiate1 v
  let some c := e.getAppFn.constName? | throwError "the proof has no rule here: {e}"
  let info ← getConstInfo c
  let some v := info.value? (allowOpaque := true) | throwError "{c} has no proof that can be read"
  return (v.instantiateLevelParams info.levelParams e.getAppFn.constLevels!).beta e.getAppArgs

/-- A line with the numbers of those that it uses. -/
def lineOf (rule formula because : String) (uses : Array Nat) : String :=
  "\t".intercalate [rule, formula, because, " ".intercalate (uses.toList.map toString)]

/-- The lines of a proof of `Derives D X B ⋈ q`, where `stated` is its statement.  The last one is the statement. -/
partial def stepsOf (e stated : Expr) (out : Array String) : MetaM (Array String) := do
  let e := e.consumeMData.headBeta
  if e.isAppOf ``Derives.promise || e.isAppOf ``Derives.differ then throwError "the triple is not one for all syndromes"
  let some rule := e.getAppFn.constName? >>= ruleOf | stepsOf (← openProof e) stated out
  let mut out := out
  let mut (uses, reason, triple) := (#[], none, false)
  for a in e.getAppArgs do
    let t := (← instantiateMVars (← inferType a)).headBeta
    if t.isAppOf ``Derives then
      out ← stepsOf a t out
      uses := uses.push (out.size - 1)
    else if t.isAppOf ``Promises then
      let #[_, C, S, spec] := t.getAppArgs | throwError "not a triple: {t}"
      let named := [``matching_spec, ``matching_promises, ``blossom_spec, ``blossom_always, ``blossom_closed, ``Syndromes.blossom_near]
      let loops := if (a.find? fun e => named.any e.isConstOf).isSome then ", with invariants for its loops" else ""
      uses := uses.push out.size
      out := out.push (lineOf "H-decoder" (← promiseOf C S spec) s!"one derivation about its program, for all s at once{loops}" #[])
      triple := true
    else if t.isAppOf ``Experiment.Shares || (← isProof a) then
      let sum ← if rule == "H-groups" then groupFact (e.isAppOf ``Syndromes.groups_same) t else pure none
      for (fact, because) in sum.toArray ++ (← factsOf a) do
        uses := uses.push out.size
        out := out.push (lineOf "kernel" fact because #[])
      reason := reason <|> reasonOf a
  if rule == "H-promise" || rule == "H-differ" then unless triple do throwError "no triple about the program of the decoder"
  if e.isAppOf ``Derives.rest then reason := some "1 minus the number above"
  if e.isAppOf ``Derives.union_sets then reason := some "p(e) is at least the probability of the faults that flip e"
  let #[_, X, B, s, q] := stated.getAppArgs | throwError "not a judgement: {stated}"
  return out.push (lineOf rule s!"ℙ[{← eventOf X B}] {← boundOf s q}" (reason.getD "") uses)

/-- Write the steps of a derivation to a file, and show them. -/
elab "show_derivation " name:ident path:str : command => do
  let c ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo name
  let lines ← liftTermElabM do
    let info ← getConstInfo c
    let some v := info.value? (allowOpaque := true) | throwError "{c} has no proof"
    lambdaTelescope v fun xs b => do
      let stated ← instantiateForall info.type xs
      let #[D, X, _, _, _] := stated.getAppArgs | throwError "not a judgement: {stated}"
      stepsOf b stated #[lineOf "program" (← experimentOf X D) "" #[]]
  IO.FS.writeFile path.getString (linesOf lines)
  logInfo m!"{c}:\n{"\n".intercalate lines.toList}"

end LerProof.Load
