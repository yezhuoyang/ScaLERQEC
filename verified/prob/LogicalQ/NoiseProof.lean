import LogicalQ.NoiseShort
import Lean.Elab.Tactic
import Mathlib.Tactic.CasesM
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
/-!
# The proof of a model

`prove_noise` proves `M.Promised`: it lets Lean compute the cases of the model, and shows one inequality between real numbers for each case.
Nothing here has to be trusted: Lean's kernel checks the proof that comes out.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open Lean Elab Tactic Meta

deriving instance ToExpr for Qubit
deriving instance ToExpr for Rate
deriving instance ToExpr for Cond
deriving instance ToExpr for Hit
deriving instance ToExpr for Numbers
deriving instance ToExpr for Short

/-- The cases of a model, computed by Lean's evaluator.  The kernel computes them again. -/
elab "numbered_cases" M:term : tactic => do
  let e ← elabTerm M (mkConst ``Model)
  let list := mkApp (mkConst ``Model.numbered) e
  let type ← mkAppM ``List #[mkConst ``Numbers]
  let found ← unsafe evalExpr (List Numbers) type list
  replaceMainGoal (← (← getMainGoal).apply (← mkAppOptM ``Model.promised #[some e, some (toExpr found)]))

/-- The rows with short forms, computed in the same way. -/
elab "numbered_shorts" : tactic => do
  let goal ← getMainGoal
  let type ← instantiateMVars (← goal.getType)
  let found ← unsafe evalExpr (List Short) (← mkAppM ``List #[mkConst ``Short]) (mkApp2 (mkConst ``Model.shorts) (type.getArg! 0) (type.getArg! 1))
  replaceMainGoal (← goal.apply (← mkAppOptM ``Model.short_right #[some (type.getArg! 0), some (type.getArg! 1), some (toExpr found)]))

theorem root_le {a : ℝ} (h : 0 ≤ a) : √a ≤ (1 + a) / 2 := by nlinarith [sq_nonneg (√a - 1), Real.sq_sqrt h]

/-- What is known about the parts of a goal and of what is given: an entry of a table keeps to what holds for all entries, `max a b` is not below `a` and `b`, and
there are some inequalities for `min`, roots and `exp`. -/
elab "parts" : tactic => withMainContext do
  let goal ← instantiateMVars (← getMainTarget)
  let lists ← IO.mkRef (#[] : Array Expr)
  let pairs ← IO.mkRef (#[] : Array (Lean.Name × Expr × Expr))
  let roots ← IO.mkRef (#[] : Array Expr)
  let powers ← IO.mkRef (#[] : Array Expr)
  let mut all := #[goal]
  for d in ← getLCtx do
    unless d.isImplementationDetail do
      let type ← instantiateMVars d.type
      if ← isProp type then all := all.push type
  for e in all do e.forEach fun e => do
    unless e.hasLooseBVars do
      if e.isAppOfArity ``Values.table 3 then lists.modify (·.push (e.getArg! 2))
      if e.isAppOfArity ``Max.max 4 then pairs.modify (· ++ #[(``le_max_left, e.getArg! 2, e.getArg! 3), (``le_max_right, e.getArg! 2, e.getArg! 3)])
      if e.isAppOfArity ``Min.min 4 then pairs.modify (· ++ #[(``min_le_left, e.getArg! 2, e.getArg! 3), (``min_le_right, e.getArg! 2, e.getArg! 3)])
      if e.isAppOfArity ``Real.sqrt 1 then roots.modify (·.push (e.getArg! 0))
      if e.isAppOfArity ``Real.exp 1 then powers.modify (·.push (e.getArg! 0))
  let mut seen : Array Expr := #[]
  for l in ← lists.get do
    unless seen.contains l do seen := seen.push l
  for (h, a, b) in ← pairs.get do
    liftMetaTactic1 fun g => do
      let h ← mkAppM h #[a, b]
      let (_, g) ← (← g.assert `pair (← inferType h) h).intro1
      return g
  for a in ← roots.get do
    let a ← Term.exprToSyntax a
    evalTactic (← `(tactic| try (have h : 0 ≤ $a := by positivity
                                 have := Real.sqrt_nonneg $a; have := Real.sq_sqrt h; have := root_le h)))
  for a in ← powers.get do
    let a ← Term.exprToSyntax a
    evalTactic (← `(tactic| (have := Real.exp_pos $a; have := Real.add_one_le_exp $a)))
    evalTactic (← `(tactic| try (have h : 0 ≤ -$a := by (simp only [neg_div, neg_mul, neg_neg]; positivity)
                                 have := Real.exp_le_one_iff.2 (neg_nonneg.1 h))))
  for d in ← getLCtx do
    if d.isImplementationDetail then continue
    let type ← instantiateMVars d.type
    if let .forallE _ t _ _ := type then
      if t.isAppOfArity ``List 1 && (← isProp type) then
        for l in seen do
          liftMetaTactic1 fun g => do
            let h := mkApp d.toExpr l
            let (_, g) ← (← g.assert `entry (← instantiateForall type #[l]) h).intro1
            return g

/-- Everything but numbers disappears. -/
macro "noise_simp" M:ident loc:(Parser.Tactic.location)? : tactic => `(tactic|
  simp only [$M:ident, Model.numbers, Model.tables, Model.values, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.nil_append, List.cons_append,
    List.foldl_cons, List.foldl_nil, reduceCtorEq, if_true, if_false, or_self, or_true, true_or, or_false, false_or, List.mem_cons, List.not_mem_nil,
    forall_eq_or_imp, forall_eq, false_imp_iff, implies_true, forall_const, and_true, true_and, Rate.at, Cond.at, Qubit.at, Values.let_, Values.bind,
    Sized, Holds, Bool.false_eq_true, false_and, Numbers.sum, Numbers.any, Numbers.silent, Numbers.silentSum, Hit.times, Hit.Valid,
    List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
    List.prod_cons, List.prod_nil, List.lookup, List.zip_cons_cons, List.zip_nil_left, Option.getD, iff_true, iff_false, ne_eq, not_not,
    String.reduceEq, neg_div, neg_mul, pow_zero, pow_one, Real.rpow_ofNat, Real.rpow_one, div_one, one_mul, mul_one, add_zero, Nat.cast_ofNat, Nat.cast_zero, Nat.cast_one] $[$loc]?)

/-- An inequality or an equation between rates. -/
macro "rates" : tactic => `(tactic| (
  parts
  first
    | assumption
    | positivity
    | linarith
    | nlinarith
    | norm_num <;> linarith
    | (field_simp; nlinarith)
    | (simp only [max_def, min_def]; split_ifs <;> first | positivity | linarith | nlinarith | (field_simp; nlinarith))))

/-- One goal for each case. -/
macro "each_case" M:ident : tactic => `(tactic|
  ((repeat' first | exact List.forall_mem_nil _ | refine List.forall_mem_cons.2 ⟨?_, ?_⟩)
   all_goals
    intro qs h
    obtain ⟨hw, hk⟩ := h
    try noise_simp $M at hw
    try noise_simp $M at hk
    try casesm* _ ∧ _))

/-- The numbers of a case, where the number of qubits is known. -/
macro "case_simp" M:ident : tactic => `(tactic| (noise_simp $M; try simp only [*]; try noise_simp $M))

macro "prove_noise" M:ident : tactic => `(tactic|
  (numbered_cases $M
   · decide +kernel
   · intro V hV
     obtain ⟨h₁, h₂, h₃⟩ := hV
     noise_simp $M at h₁ h₂ h₃
     try casesm* _ ∧ _
     each_case $M
     all_goals (try case_simp $M)
     all_goals (try (repeat' apply And.intro))
     all_goals (try trivial)
     all_goals (try rates)
   · intro e he V hV
     obtain ⟨h₁, h₂, h₃⟩ := hV
     noise_simp $M at h₁ h₂ h₃
     try casesm* _ ∧ _
     simp only [$M:ident, List.mem_cons, List.not_mem_nil, reduceCtorEq, or_false, false_or, Promise.each.injEq] at he
     try (repeat' rcases he with rfl | he)
     all_goals try subst he
     all_goals (each_case $M)
     all_goals first
       | (refine .inl ⟨?_, ?_⟩
          · (case_simp $M) <;> rates
          · repeat' first | exact List.forall_mem_nil _ | refine List.forall_mem_cons.2 ⟨⟨rfl, ?_⟩, ?_⟩
            all_goals ((case_simp $M) <;> rates))
       | (refine .inr ?_; (case_simp $M) <;> rates)
   · intro e he V hV
     obtain ⟨h₁, h₂, h₃⟩ := hV
     noise_simp $M at h₁ h₂ h₃
     try casesm* _ ∧ _
     simp only [$M:ident, List.mem_cons, List.not_mem_nil, reduceCtorEq, or_false, false_or, Promise.unreported.injEq] at he
     try (repeat' rcases he with rfl | he)
     all_goals try subst he
     all_goals (each_case $M)
     all_goals first
       | (refine .inl ?_; (case_simp $M) <;> rates)
       | (refine .inr ?_; (case_simp $M) <;> rates)
   · intro zero hz V hV h₀
     obtain ⟨h₁, h₂, h₃⟩ := hV
     noise_simp $M at h₁ h₂ h₃
     try casesm* _ ∧ _
     simp only [$M:ident, List.mem_cons, List.not_mem_nil, reduceCtorEq, or_false, false_or, Promise.ideal.injEq] at hz
     try (repeat' rcases hz with rfl | hz)
     all_goals try subst hz
     all_goals noise_simp $M at h₀
     all_goals (each_case $M)
     all_goals ((case_simp $M) <;> first | norm_num | norm_num [*] | rates)
   · intro e; simp [$M:ident]))

/-- One equation for each row that has a short form. -/
macro "prove_short" M:ident : tactic => `(tactic|
  (numbered_shorts
   · decide +kernel
   · intro V hV
     obtain ⟨h₁, h₂, h₃⟩ := hV
     noise_simp $M at h₁ h₂ h₃
     try casesm* _ ∧ _
     repeat' first | exact List.forall_mem_nil _ | refine List.forall_mem_cons.2 ⟨?_, ?_⟩
     all_goals
       intro qs hw
       try noise_simp $M at hw
       (case_simp $M) <;> first | ring1 | (field_simp; ring1) | (field_simp; done)))

end LogicalQ.Noise
