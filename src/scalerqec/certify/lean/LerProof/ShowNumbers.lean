import Lean
/-!
# The numbers that the kernel finds

Some sums are written as `S k`: they compute some numbers, and give them to `k`, which says what they must satisfy.  `show_numbers S` has the kernel
compute `S k` for an unknown `k`, and prints the numbers that arrive there.  This is how the search for a statement gets them.  It proves nothing: the
statement with these numbers, or with rounded ones, is checked on its own.
-/
namespace LerProof.Show
open Lean Meta Elab Command

private def value (x : Expr) : MetaM Expr := do ofExceptKernelException (Kernel.whnf (← getEnv) (← getLCtx) x)

private partial def nat (x : Expr) (more : Nat := 0) : MetaM Nat := do
  match ← value x with
  | .lit (.natVal n) => return n + more
  | .app (.const ``Nat.succ _) y => nat y (more + 1)
  | .const ``Nat.zero _ => return more
  | y => throwError "not a number: {y}"

private partial def nats (x : Expr) : MetaM (List Nat) := do
  let y ← value x
  if y.isAppOf ``List.nil then return []
  if y.isAppOfArity ``List.cons 3 then return (← nat y.appFn!.appArg!) :: (← nats y.appArg!)
  throwError "not a list: {y}"

elab "show_numbers " s:term : command => liftTermElabM do
  let S ← Term.elabTerm s none
  Term.synthesizeSyntheticMVarsNoPostponing
  let S ← instantiateMVars S
  let .forallE _ K _ _ ← whnf (← inferType S) | throwError "{S} has no use of its numbers"
  withLocalDeclD `k K fun k => do
    let out ← value (S.beta #[k])
    unless out.getAppFn == k do throwError "the sum does not come to its end: {out.getAppFn}"
    let shown ← out.getAppArgs.mapM fun a => do
      if (← whnf (← inferType a)).isAppOf ``List then return toString (← nats a) else return toString (← nat a)
    logInfo m!"[{", ".intercalate shown.toList}]"

end LerProof.Show
