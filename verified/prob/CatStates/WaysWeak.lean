import CatStates.AdaptiveWeak
import CatStates.Event
/-!
# What the program returns, and each way through it

After the last round, `checks` measures the six checks without noise.  The kernel compares each way with the event of `Event.lean`.
-/
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option linter.dupNamespace false
namespace LogicalQ.Noise.CatStates
open Conditions
open LerProof (Factors.Test Factors.Within)
/-! ## AdaptiveWeak -/
namespace weakWays
/-- The event on way 0 without the second decision -/
def tests0' : List Factors.Test := [(.not (.and (.not (.bit [0])) (.and (.not (.bit [1])) (.and (.not (.bit [2])) (.and (.not (.bit [3])) (.and (.not (.bit [4])) (.not (.bit [5])))))))), (.xor (.bit [18]) (.xor (.not (.and (.not (.not (.and (.not (.bit [9, 15])) (.not (.bit [10, 16]))))) (.not (.bit [11, 17])))) (.bit [11, 17])))]
def tests0 : List Factors.Test := tests0' ++ [.not (.every (same 0 1))]
/-- The same event together with the second decision, in the order of the kernel -/
def both0 : List Factors.Test := [(.not (.and (.not (.bit [0])) (.and (.not (.bit [1])) (.and (.not (.bit [2])) (.and (.not (.bit [3])) (.and (.not (.bit [4])) (.not (.bit [5])))))))), (.not (.bit [0, 6])), (.not (.bit [1, 7])), (.not (.bit [2, 8])), (.not (.bit [3, 9])), (.not (.bit [4, 10])), (.not (.bit [5, 11])), (.xor (.bit [18]) (.xor (.not (.and (.not (.not (.and (.not (.bit [9, 15])) (.not (.bit [10, 16]))))) (.not (.bit [11, 17])))) (.bit [11, 17])))]
theorem order0 : sameAll both0 (tests0' ++ same 0 1) = true := by decide +kernel
def way0 : Straight := (r₀ usual).then ((r₁ usual).then (nothing.then checks))
theorem checked0 : Checked 2 55 way0 := ⟨by decide +kernel, by decide +kernel, show ∀ op ∈ allOps way0.does, op.isFault = false ∧ op.physical 55 from by decide +kernel⟩
def tests1 : List Factors.Test := [(.not (.and (.not (.bit [0])) (.and (.not (.bit [1])) (.and (.not (.bit [2])) (.and (.not (.bit [3])) (.and (.not (.bit [4])) (.not (.bit [5])))))))), (.not (.bit [0, 6])), (.not (.bit [1, 7])), (.not (.bit [2, 8])), (.not (.bit [3, 9])), (.not (.bit [4, 10])), (.not (.bit [5, 11])), (.xor (.xor (.bit [18]) (.xor (.not (.and (.not (.not (.and (.not (.bit [9])) (.not (.bit [10]))))) (.not (.bit [11])))) (.bit [11]))) (.xor (.not (.and (.not (.not (.and (.not (.bit [15])) (.not (.bit [16]))))) (.not (.bit [17])))) (.bit [17])))]
def way1 : Straight := (r₀ usual).then ((r₁ usual).then (nothing.then checks))
theorem checked1 : Checked 2 55 way1 := checked0
def tests2 : List Factors.Test := [(.not (.bit [0])), (.not (.bit [1])), (.not (.bit [2])), (.not (.bit [3])), (.not (.bit [4])), (.not (.bit [5])), (.xor (.bit [12]) (.xor (.not (.and (.not (.not (.and (.not (.bit [3, 9])) (.not (.bit [4, 10]))))) (.not (.bit [5, 11])))) (.bit [5, 11])))]
def way2 : Straight := (r₀ usual).then (nothing.then checks)
theorem checked2 : Checked 1 55 way2 := ⟨by decide +kernel, by decide +kernel, show ∀ op ∈ allOps way2.does, op.isFault = false ∧ op.physical 55 from by decide +kernel⟩
theorem paths : ((weak usual).followed checks).paths = [(way0, [([nonzero 0], true), ([differs 0 1], true)]), (way1, [([nonzero 0], true), ([differs 0 1], false)]), (way2, [([nonzero 0], false)])] := rfl
theorem runs : (Counted.seq Checked.AdaptiveWeak.counted (.run (Checked.Checks.on 55))).Runs 7 (((weak usual).followed checks).run (sums 4)) := Plan.isOfFast_right (by decide +kernel)
/-- The bits `u` that the program returns -/
def u : List LogicalQ.Cond := (port Checked.AdaptiveWeak.program.outputs 1).bits
/-- The calls, and what is returned at each end -/
def tree : Calls := .call "a" (.differ "a" none (.call "b" (.differ "a" (some "b") (.done (some ("u", "0"))) (.done (some ("u", "b"))))) (.done (some ("u", "a"))))
/-- **The program returns what the text says, and the conditions of the sums are the decisions on each way and the event.** -/
theorem right : ∃ o, (Counted.seq Checked.AdaptiveWeak.counted (.run (Checked.Checks.on 55))).returnsOuts 7 (returned u 96) = some o ∧ RateCalls.agrees o 7 roundReads lastReads tree [] [] = true ∧ isWay o [([nonzero 0], true), ([differs 0 1], true)] 2 (((List.range 6).map fun i => Factors.Test.bit []) ++ left 2) tests0 = true ∧ isWay o [([nonzero 0], true), ([differs 0 1], false)] 2 (((List.range 6).map fun i => Factors.Test.bit [6 + i]) ++ left 2) tests1 = true ∧ isWay o [([nonzero 0], false)] 1 (((List.range 6).map fun i => Factors.Test.bit []) ++ left 1) tests2 = true := by
  have h : ((Counted.seq Checked.AdaptiveWeak.counted (.run (Checked.Checks.on 55))).returnsOuts 7 (returned u 96)).any (fun o => RateCalls.agrees o 7 roundReads lastReads tree [] [] && (isWay o [([nonzero 0], true), ([differs 0 1], true)] 2 (((List.range 6).map fun i => Factors.Test.bit []) ++ left 2) tests0 && isWay o [([nonzero 0], true), ([differs 0 1], false)] 2 (((List.range 6).map fun i => Factors.Test.bit [6 + i]) ++ left 2) tests1 && isWay o [([nonzero 0], false)] 1 (((List.range 6).map fun i => Factors.Test.bit []) ++ left 1) tests2)) = true := by decide +kernel
  obtain ⟨o, ho, h⟩ := Option.any_eq_true _ _ |>.1 h
  simp only [Bool.and_eq_true, and_assoc] at h
  exact ⟨o, ho, h⟩
end weakWays
end LogicalQ.Noise.CatStates
