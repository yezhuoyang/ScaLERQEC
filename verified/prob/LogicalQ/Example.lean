import LogicalQ.Derivation
/-!
# The checker at work: right lines and wrong lines

Every `example` is computed by Lean's kernel.
-/
namespace LogicalQ.Example
open Circuit Assertion

local infixr:60 " ;; " => Circuit.seq
def X (q : ℕ) : Word 2 := ⟨0, .ofNat 2 (1 <<< q), 0⟩
def Z (q : ℕ) : Word 2 := ⟨0, 0, .ofNat 2 (1 <<< q)⟩
def XX := (X 0).mul (X 1)
def ZZ := (Z 0).mul (Z 1)
/-- `p`, if `e` holds: two quarter turns -/
def fix (e : Cond) (p : Word 2) : Circuit 2 := .ite e (.rot p ;; .rot p) .skip

/-! Teleportation from qubit 0 to qubit 1.  The results: 0 for the preparation of qubit 1, 1 for `X X`, 2 for `Z`. -/
def prepare : Circuit 2 := .meas (Z 1) ;; fix (.sum 0b001) (X 1)
/-- `X(0) ↦ X(1)`, line by line; `0b010` is the sign `(-1)^(result 1)` -/
def lines : Derivation 2 := [
  ⟨.is (X 0) 0, prepare⟩,
  ⟨.is (X 0) 0, .meas XX⟩,
  ⟨.is (X 1) 0b010, .meas (Z 0)⟩,
  ⟨.is (X 1) 0b010, fix (.sum 0b010) (Z 1)⟩,
  ⟨.is (X 1) 0, fix (.sum 0b100) (X 1)⟩]
theorem teleport_X : Meets lines.circuit (X 0) (.is (X 1) 0) := lines.meets _ _ rfl rfl (by decide +kernel)

/-- the same circuit with other last steps -/
def teleport (last : Circuit 2) : Circuit 2 := prepare ;; .meas XX ;; .meas (Z 0) ;; fix (.sum 0b010) (Z 1) ;; last
/-- `{ A } c { B }` as one line -/
def one (c : Circuit 2) (A : Word 2) (B : Assertion 2) : Bool := Derivation.ok B [⟨.is A 0, c⟩] 0

example : one (teleport (fix (.sum 0b100) (X 1))) (Z 0) (.is (Z 1) 0) := by decide +kernel
/-! Without the last correction the sign is wrong, and right with the sign in the specification. -/
example : ¬one (teleport .skip) (Z 0) (.is (Z 1) 0) := by decide +kernel
example : one (teleport .skip) (Z 0) (.is (Z 1) 0b100) := by decide +kernel
/-! A line with a wrong sign, or with the wrong result. -/
example : ¬Derivation.ok (.is (X 1) 0) (lines.set 2 ⟨.is (X 1) 0, .meas (Z 0)⟩) 0 := by decide +kernel
example : ¬Derivation.ok (.is (X 1) 0) (lines.set 3 ⟨.is (X 1) 0b010, fix (.sum 0b100) (Z 1)⟩) 0 := by decide +kernel
example : ¬Derivation.ok (.is (X 1) 0) (lines.set 2 ⟨.is (X 1).neg 0b010, .meas (Z 0)⟩) 0 := by decide +kernel

/-! Conditions that are no sums: `m₂ = (m₂ & m₁) ^ (m₂ & !m₁)`, and a correction for one of the two cases only. -/
def both : Cond := .and (.sum 0b100) (.sum 0b010)
def only : Cond := .and (.sum 0b100) (.not (.sum 0b010))
example : one (teleport (fix (.xor both only) (X 1))) (Z 0) (.is (Z 1) 0) := by decide +kernel
example : one (teleport (fix both (X 1) ;; fix only (X 1))) (Z 0) (.is (Z 1) 0) := by decide +kernel
example : ¬one (teleport (fix both (X 1))) (Z 0) (.is (Z 1) 0) := by decide +kernel

/-! Repeat until success, at most `k` times, from result number `N` on; after the last failure the shot is discarded. -/
def tries : ℕ → ℕ → Circuit 2
  | 0, _ => .abort
  | k + 1, N => .meas (X 0) ;; .meas ZZ ;; .ite (.sum (1 <<< (N + 1))) (tries k (N + 2)) .skip
example : one (tries 7 0) .one (.is ZZ 0) := by decide +kernel
example : ¬one (tries 7 0) .one (.is ZZ.neg 0) := by decide +kernel

/-! Branches with different numbers of results.  In the shorter one the missing results are 0, so what follows has fixed numbers. -/
def uneven : Circuit 2 := .meas (X 0) ;; .ite (.sum 0b1) (.meas (Z 0) ;; .meas (X 0)) .skip ;; .meas (Z 1) ;; fix (.sum 0b1000) (X 1)
example : uneven.size = 4 := by decide
example : one uneven .one (.is (Z 1) 0) := by decide +kernel
/-! The sign of `X(0)` is result 2 in the first branch and result 0 in the second one. -/
example : one uneven .one (.cases 0b1 (.is (X 0) 0b100) (.is (X 0) 0b1)) := by decide +kernel
example : one uneven .one (.is (X 0) 0b100) := by decide +kernel
example : ¬one uneven .one (.is (X 0) 0b1) := by decide +kernel

/-! A specification that says nothing about some shots is refused by `Derivation.meets`. -/
example : ¬(Assertion.cases 0b1 (.is (X 0) 0) .any : Assertion 2).definite := by decide
example : ¬(Assertion.fail : Assertion 2).definite := by decide
end LogicalQ.Example
