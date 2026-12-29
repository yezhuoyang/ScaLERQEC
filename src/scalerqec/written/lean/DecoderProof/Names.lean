import Lean
/-!
# Which names a part of the program writes

`Name.var 5 ∉ p.writes` can be computed, also if some numbers in the program `p` are variables, such as the limits of `Limits`: they do not matter for the
names.  `decide` refuses a statement with variables.  `names` has the kernel compute it.
-/
namespace DecoderProof.IR.Named
open Lean Meta Elab Tactic

/-- `decide` by the kernel, also for a statement with variables. -/
elab "names" : tactic => withMainContext do
  let goal ← getMainGoal
  let p ← instantiateMVars (← goal.getType)
  let inst ← synthInstance (mkApp (mkConst ``Decidable) p)
  let is := mkApp2 (mkConst ``Decidable.decide) p inst
  let value ← ofExceptKernelException (Kernel.whnf (← getEnv) (← getLCtx) is)
  unless value.isConstOf ``Bool.true do throwError "the kernel does not find that this is true:{indentExpr p}"
  goal.assign (mkApp3 (mkConst ``of_decide_eq_true) p inst (mkApp2 (mkConst ``Eq.refl [1]) (mkConst ``Bool) (mkConst ``Bool.true)))

end DecoderProof.IR.Named
