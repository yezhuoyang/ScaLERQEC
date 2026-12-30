import LerProof.ShowDerivation
import LerProof.DerivesQuantum
/-!
# The steps of a derivation up to Born's rule

`show_born name "file"` writes what `show_derivation` writes, and one line more for H-born. `name` is a theorem that states `Source.Rate S n D B ⋈ q`
or `Source.RateCompared S n D B ⋈ q`, and its proof is the rule H-born with a derivation as its last premise.

The names in the last line come from the statement of the theorem: `m[q]` is `S.m r q`, the last result of qubit `q`, `r[k]` is the result number `k`,
and `x` are the observables, compared with a run without noise. `c` is the answer of the decoder, and `⊥` if it has none.
-/
namespace LerProof.Load
open Lean Meta Elab Command

/-- An XOR of results and of the answer `a`. -/
partial def xorOf (a e : Expr) : MetaM String := do
  if e == a then return "c"
  match_expr e with
  | HXor.hXor _ _ _ _ x y => return s!"{← xorOf a x} ⊕ {← xorOf a y}"
  | Source.m _ _ q => return s!"m[{← numberOf q}]"
  | Bool.toNat b => match b with
    | .app _ k => return s!"r[{← numberOf k}]"
    | _ => throwError "not a result: {e}"
  | _ => if e.isFVar then return "x" else throwError "not a result: {e}"
where
  numberOf (e : Expr) : MetaM Nat := do
    let some n ← (evalNat e).run | throwError "not a number: {e}"
    return n

/-- `a ⊕ b ≠ 0` -/
def oddOf (a e : Expr) : MetaM String := do
  let_expr Ne _ x y := e | throwError "not an inequality: {e}"
  let some 0 ← (evalNat y).run | throwError "not zero: {y}"
  xorOf a x >>= fun x => return s!"{x} ≠ 0"

/-- `∃ a, c = some a ∧ x ⊕ a ≠ 0`, or `∀ a, c = some a → x ⊕ a ≠ 0`. -/
def resultOf (B : Expr) : MetaM String := lambdaTelescope B fun xs b => do
  let some c := xs[1]? | throwError "not an event: {B}"
  let isAnswer (p a : Expr) : MetaM Unit := do
    let_expr Eq _ l r := p | throwError "not an answer: {p}"
    unless l == c && r.isAppOfArity ``Option.some 2 && r.appArg! == a do throwError "not an answer: {p}"
  match_expr b with
  | Exists _ p => lambdaTelescope p fun ys p => do
    let_expr And p₁ p₂ := p | throwError "not an event: {p}"
    let some a := ys[0]? | throwError "not an event: {p}"
    isAnswer p₁ a
    return s!"c ≠ ⊥ ∧ {← oddOf a p₂}"
  | _ => forallTelescope b fun ys p => do
    let #[a, h] := ys | throwError "not an event: {b}"
    isAnswer (← inferType h) a
    return s!"c = ⊥ ∨ {← oddOf a p}"

/-- The lines of the proof `b` of a judgement `stated` about a circuit in a file. Its last rule is H-born. -/
def bornSteps (b stated : Expr) : MetaM (Array String) := do
  let (n, B, s, q, zero) ← match_expr stated with
    | Source.Rate _ n _ B s q => pure (n, B, s, q, true)
    | Source.RateCompared _ n _ B s q => pure (n, B, s, q, false)
    | _ => throwError "not a judgement about a circuit in a file: {stated}"
  let rules := [``Derives.born_other, ``Derives.born_none_or_other, ``Derives.compared_other, ``Derives.compared_none_or_other]
  let b := b.consumeMData
  unless rules.any (b.isAppOf ·) do throwError "the last rule is not H-born: {b.getAppFn}"
  let some h := b.getAppArgs.back? | throwError "no premise"
  let premise ← instantiateMVars (← inferType h)
  let #[D, X, _, _, _] := premise.getAppArgs | throwError "not a judgement: {premise}"
  let steps ← stepsOf h premise #[lineOf "program" (← experimentOf X D) "" #[]]
  let some qubits ← (evalNat (← whnf n)).run | throwError "not a number: {n}"
  let values := if zero then "all detectors and the observable are 0 without noise"
    else "all detectors and the observable x are compared with a run without noise"
  return steps.push (lineOf "H-born" s!"ℙ[{← resultOf B}] {← boundOf s q}" s!"Born's rule for the circuit in the file, on {qubits} qubits; {values}"
    #[steps.size - 1])

/-- Write the steps of a derivation that ends with Born's rule to a file, and show them. -/
elab "show_born " name:ident path:str : command => atomically do
  let c ← liftCoreM <| realizeGlobalConstNoOverloadWithInfo name
  let lines ← liftTermElabM do
    let info ← getConstInfo c
    let some v := info.value? (allowOpaque := true) | throwError "{c} has no proof"
    lambdaTelescope v fun xs b => do bornSteps b (← instantiateForall info.type xs)
  IO.FS.writeFile path.getString (linesOf lines)
  logInfo m!"{c}:\n{"\n".intercalate lines.toList}"

end LerProof.Load
