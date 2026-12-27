import LogicalQ.Gates
/-!
# The checker at work: right lines and wrong lines

Every `example` is computed by Lean's kernel.
-/
namespace LogicalQ.Example
open Circuit Assertion

def XX : Word 2 := (Word.X 0).mul (.X 1)
def ZZ : Word 2 := (Word.Z 0).mul (.Z 1)

/-! Teleportation from qubit 0 to qubit 1.  The results: 0 for the preparation of qubit 1, 1 for `X X`, 2 for `Z`. -/
/-- `X(0) ↦ X(1)`, line by line; `0b010` is the sign `(-1)^(result 1)` -/
def lines (m : ℕ) (p : Word 2) (e : Cond) : Derivation 2 := .lines [
  (.is (.X 0) 0, prepare 1),
  (.is (.X 0) 0, .meas XX),
  (.is (.X 1) 0b010, .meas (.Z 0)),
  (.is p m, fix e (.Z 1)),
  (.is (.X 1) 0, fix (.back 0) (.X 1))] .done
theorem teleport_X : Meets (lines 0b010 (.X 1) (.back 1)).circuit (.X 0) (.is (.X 1) 0) :=
  Derivation.meets _ _ _ rfl rfl (by decide +kernel)
/-! A line with the wrong result, or with a wrong sign. -/
example : ¬(lines 0b100 (.X 1) (.back 1)).ok 0 (.is (.X 1) 0) := by decide +kernel
example : ¬(lines 0b010 (.X 1) (.back 0)).ok 0 (.is (.X 1) 0) := by decide +kernel
example : ¬(lines 0b010 (Word.X 1).neg (.back 1)).ok 0 (.is (.X 1) 0) := by decide +kernel

/-- the same circuit with other last steps -/
def teleport (last : Circuit 2) : Circuit 2 := prepare 1 ;; .meas XX ;; .meas (.Z 0) ;; fix (.sum 0b010) (.Z 1) ;; last
/-- `{ A } c { B }` as one line -/
def one (c : Circuit 2) (A : Word 2) (B : Assertion 2) : Bool := (Derivation.line (.is A 0) c .done).ok 0 B

example : one (teleport (fix (.sum 0b100) (.X 1))) (.Z 0) (.is (.Z 1) 0) := by decide +kernel
/-! Without the last correction the sign is wrong, and right with the sign in the specification. -/
example : ¬one (teleport .skip) (.Z 0) (.is (.Z 1) 0) := by decide +kernel
example : one (teleport .skip) (.Z 0) (.is (.Z 1) 0b100) := by decide +kernel
/-! Conditions that are no sums: `m₂ = (m₂ & m₁) ^ (m₂ & !m₁)`, and a correction for one of the two cases only. -/
def both : Cond := .and (.sum 0b100) (.sum 0b010)
def only : Cond := .and (.sum 0b100) (.not (.sum 0b010))
example : one (teleport (fix (.xor both only) (.X 1))) (.Z 0) (.is (.Z 1) 0) := by decide +kernel
example : one (teleport (fix both (.X 1) ;; fix only (.X 1))) (.Z 0) (.is (.Z 1) 0) := by decide +kernel
example : ¬one (teleport (fix both (.X 1))) (.Z 0) (.is (.Z 1) 0) := by decide +kernel

/-! Repeat until success, at most `k` times, from result number `N` on; after the last failure the shot is discarded. -/
def tries : ℕ → ℕ → Circuit 2
  | 0, _ => .abort
  | k + 1, N => .meas (.X 0) ;; .meas ZZ ;; .ite (.sum (1 <<< (N + 1))) (tries k (N + 2)) .skip
example : one (tries 7 0) .one (.is ZZ 0) := by decide +kernel
example : ¬one (tries 7 0) .one (.is ZZ.neg 0) := by decide +kernel

/-! Branches with different numbers of results.  In the shorter one the missing results are 0, so what follows has fixed numbers. -/
def uneven : Circuit 2 := .meas (.X 0) ;; .ite (.sum 0b1) (.meas (.Z 0) ;; .meas (.X 0)) .skip ;; .meas (.Z 1) ;; fix (.sum 0b1000) (.X 1)
example : uneven.size = 4 := by decide
example : one uneven .one (.is (.Z 1) 0) := by decide +kernel
/-! The sign of `X(0)` is result 2 in the first branch and result 0 in the second one. -/
example : one uneven .one (.cases 0b1 (.is (.X 0) 0b100) (.is (.X 0) 0b1)) := by decide +kernel
example : one uneven .one (.is (.X 0) 0b100) := by decide +kernel
example : ¬one uneven .one (.is (.X 0) 0b1) := by decide +kernel

/-! The lines of the two branches.  In a branch the condition is known, so the sign is written out: `-X(1)` after the result 1. -/
def branches (e : Cond) (yes : Word 2) : Derivation 2 :=
  .line (.is (.X 0) 0) (prepare 1) <| .line (.is (.X 0) 0) (.meas XX) <|
  .cases (.is (.X 1) 0b10) e (.line (.is yes 0) (pauli (.Z 1)) .done) (.line (.is (.X 1) 0) .skip .done) <|
  .line (.is (.X 1) 0) (H 1) .done
theorem branches_right : Meets (branches (.back 0) (Word.X 1).neg).circuit (.X 0) (.is (.Z 1) 0) :=
  Derivation.meets _ _ _ rfl rfl (by decide +kernel)
example : ¬(branches (.back 1) (Word.X 1).neg).ok 0 (.is (.Z 1) 0) := by decide +kernel
example : ¬(branches (.back 0) (.X 1)).ok 0 (.is (.Z 1) 0) := by decide +kernel
example : ¬(branches (.back 0) (Word.X 1).neg).ok 0 (.is (.X 1) 0) := by decide +kernel

/-! A specification that says nothing about some shots is refused by `Derivation.meets`. -/
example : ¬(Assertion.cases 0b1 (.is (.X 0) 0) .any : Assertion 2).definite := by decide
example : ¬(Assertion.fail : Assertion 2).definite := by decide
end LogicalQ.Example
