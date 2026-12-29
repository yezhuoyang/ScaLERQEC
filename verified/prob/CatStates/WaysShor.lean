import CatStates.Shor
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
/-! ## Shor -/
namespace shorWays
/-- The event on way 0 without the second decision -/
def tests0' : List Factors.Test := [(.not (.and (.not (.bit [0, 6])) (.and (.not (.bit [1, 7])) (.and (.not (.bit [2, 8])) (.and (.not (.bit [3, 9])) (.and (.not (.bit [4, 10])) (.not (.bit [5, 11])))))))), (.xor (.xor (.bit [30]) (.xor (.not (.and (.not (.not (.and (.not (.bit [21])) (.not (.bit [22]))))) (.not (.bit [23])))) (.bit [23]))) (.xor (.not (.and (.not (.not (.and (.not (.bit [27])) (.not (.bit [28]))))) (.not (.bit [29])))) (.bit [29])))]
def tests0 : List Factors.Test := tests0' ++ [.not (.every (same 1 2))]
/-- The same event together with the second decision, in the order of the kernel -/
def both0 : List Factors.Test := [(.not (.and (.not (.bit [0, 6])) (.and (.not (.bit [1, 7])) (.and (.not (.bit [2, 8])) (.and (.not (.bit [3, 9])) (.and (.not (.bit [4, 10])) (.not (.bit [5, 11])))))))), (.not (.bit [6, 12])), (.not (.bit [7, 13])), (.not (.bit [8, 14])), (.not (.bit [9, 15])), (.not (.bit [10, 16])), (.not (.bit [11, 17])), (.xor (.xor (.bit [30]) (.xor (.not (.and (.not (.not (.and (.not (.bit [21])) (.not (.bit [22]))))) (.not (.bit [23])))) (.bit [23]))) (.xor (.not (.and (.not (.not (.and (.not (.bit [27])) (.not (.bit [28]))))) (.not (.bit [29])))) (.bit [29])))]
theorem order0 : sameAll both0 (tests0' ++ same 1 2) = true := by decide +kernel
def way0 : Straight := ((r₀ usual).then (r₁ usual)).then ((r₂ usual).then ((r₃ usual).then checks))
theorem checked0 : Checked 4 103 way0 := ⟨by decide +kernel, by decide +kernel, show ∀ op ∈ allOps way0.does, op.isFault = false ∧ op.physical 103 from by decide +kernel⟩
def tests1 : List Factors.Test := [(.not (.and (.not (.bit [0, 6])) (.and (.not (.bit [1, 7])) (.and (.not (.bit [2, 8])) (.and (.not (.bit [3, 9])) (.and (.not (.bit [4, 10])) (.not (.bit [5, 11])))))))), (.not (.bit [6, 12])), (.not (.bit [7, 13])), (.not (.bit [8, 14])), (.not (.bit [9, 15])), (.not (.bit [10, 16])), (.not (.bit [11, 17])), (.xor (.xor (.bit [24]) (.xor (.not (.and (.not (.not (.and (.not (.bit [15])) (.not (.bit [16]))))) (.not (.bit [17])))) (.bit [17]))) (.xor (.not (.and (.not (.not (.and (.not (.bit [21])) (.not (.bit [22]))))) (.not (.bit [23])))) (.bit [23])))]
def way1 : Straight := ((r₀ usual).then (r₁ usual)).then ((r₂ usual).then (nothing.then checks))
theorem checked1 : Checked 3 103 way1 := ⟨by decide +kernel, by decide +kernel, show ∀ op ∈ allOps way1.does, op.isFault = false ∧ op.physical 103 from by decide +kernel⟩
def tests2 : List Factors.Test := [(.not (.bit [0, 6])), (.not (.bit [1, 7])), (.not (.bit [2, 8])), (.not (.bit [3, 9])), (.not (.bit [4, 10])), (.not (.bit [5, 11])), (.xor (.xor (.bit [18]) (.xor (.not (.and (.not (.not (.and (.not (.bit [9])) (.not (.bit [10]))))) (.not (.bit [11])))) (.bit [11]))) (.xor (.not (.and (.not (.not (.and (.not (.bit [15])) (.not (.bit [16]))))) (.not (.bit [17])))) (.bit [17])))]
def way2 : Straight := ((r₀ usual).then (r₁ usual)).then (nothing.then checks)
theorem checked2 : Checked 2 103 way2 := ⟨by decide +kernel, by decide +kernel, show ∀ op ∈ allOps way2.does, op.isFault = false ∧ op.physical 103 from by decide +kernel⟩
theorem paths : ((shor usual).followed checks).paths = [(way0, [([differs 0 1], true), ([differs 1 2], true)]), (way1, [([differs 0 1], true), ([differs 1 2], false)]), (way2, [([differs 0 1], false)])] := rfl
theorem runs : (Counted.seq Checked.Shor.counted (.run (Checked.Checks.on 103))).Runs 7 (((shor usual).followed checks).run (sums 4)) := Plan.isOfFast_right (by decide +kernel)
/-- The bits `u` that the program returns -/
def u : List LogicalQ.Cond := (port Checked.Shor.program.outputs 1).bits
/-- The calls, and what is returned at each end -/
def tree : Calls := .call "a" (.call "b" (.differ "a" (some "b") (.call "c" (.differ "b" (some "c") (.call "d" (.done (some ("u", "d")))) (.done (some ("u", "c"))))) (.done (some ("u", "b")))))
/-- **The program returns what the text says, and the conditions of the sums are the decisions on each way and the event.** -/
theorem right : ∃ o, (Counted.seq Checked.Shor.counted (.run (Checked.Checks.on 103))).returnsOuts 7 (returned u 192) = some o ∧ RateCalls.agrees o 7 roundReads lastReads tree [] [] = true ∧ isWay o [([differs 0 1], true), ([differs 1 2], true)] 4 (((List.range 6).map fun i => Factors.Test.bit [18 + i]) ++ left 4) tests0 = true ∧ isWay o [([differs 0 1], true), ([differs 1 2], false)] 3 (((List.range 6).map fun i => Factors.Test.bit [12 + i]) ++ left 3) tests1 = true ∧ isWay o [([differs 0 1], false)] 2 (((List.range 6).map fun i => Factors.Test.bit [6 + i]) ++ left 2) tests2 = true := by
  have h : ((Counted.seq Checked.Shor.counted (.run (Checked.Checks.on 103))).returnsOuts 7 (returned u 192)).any (fun o => RateCalls.agrees o 7 roundReads lastReads tree [] [] && (isWay o [([differs 0 1], true), ([differs 1 2], true)] 4 (((List.range 6).map fun i => Factors.Test.bit [18 + i]) ++ left 4) tests0 && isWay o [([differs 0 1], true), ([differs 1 2], false)] 3 (((List.range 6).map fun i => Factors.Test.bit [12 + i]) ++ left 3) tests1 && isWay o [([differs 0 1], false)] 2 (((List.range 6).map fun i => Factors.Test.bit [6 + i]) ++ left 2) tests2)) = true := by decide +kernel
  obtain ⟨o, ho, h⟩ := Option.any_eq_true _ _ |>.1 h
  simp only [Bool.and_eq_true, and_assoc] at h
  exact ⟨o, ho, h⟩
end shorWays
end LogicalQ.Noise.CatStates
