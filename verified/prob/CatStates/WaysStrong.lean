import CatStates.RunsStrong
import CatStates.Rates
import LogicalQ.QuickTable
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
/-! ## AdaptiveStrong -/
namespace strongWays
def tests0 : List Factors.Test := [(.not (.and (.not (.bit [0, 6])) (.and (.not (.bit [1, 7])) (.and (.not (.bit [2, 8])) (.and (.not (.bit [3, 9])) (.and (.not (.bit [4, 10])) (.not (.bit [5, 11])))))))), (.xor (.xor (.bit [24]) (.xor (.not (.and (.not (.not (.and (.not (.bit [15])) (.not (.bit [16]))))) (.not (.bit [17])))) (.bit [17]))) (.xor (.not (.and (.not (.not (.and (.not (.bit [21])) (.not (.bit [22]))))) (.not (.bit [23])))) (.bit [23])))]
def way0 : Straight := ((r₀ usual).then (r₁ usual)).then ((r₂ usual).then checks)
theorem checked0 : Checked 3 79 way0 := ⟨by decide +kernel, by decide +kernel, show ∀ op ∈ allOps way0.does, op.isFault = false ∧ op.physical 79 from by decide +kernel⟩
theorem table0 : isTableZ 3 79 way0 1 2 (after3 1 2) = true := Asked.quickAs_right (by decide +kernel)
def tests1 : List Factors.Test := [(.not (.bit [0, 6])), (.not (.bit [1, 7])), (.not (.bit [2, 8])), (.not (.bit [3, 9])), (.not (.bit [4, 10])), (.not (.bit [5, 11])), (.xor (.xor (.bit [18]) (.xor (.not (.and (.not (.not (.and (.not (.bit [9])) (.not (.bit [10]))))) (.not (.bit [11])))) (.bit [11]))) (.xor (.not (.and (.not (.not (.and (.not (.bit [15])) (.not (.bit [16]))))) (.not (.bit [17])))) (.bit [17])))]
def way1 : Straight := ((r₀ usual).then (r₁ usual)).then (nothing.then checks)
theorem checked1 : Checked 2 79 way1 := ⟨by decide +kernel, by decide +kernel, show ∀ op ∈ allOps way1.does, op.isFault = false ∧ op.physical 79 from by decide +kernel⟩
theorem table1 : isTableZ 2 79 way1 1 2 (after2 1 2) = true := Asked.quickAs_right (by decide +kernel)
theorem paths : ((strong usual).followed checks).paths = [(way0, [([differs 0 1], true)]), (way1, [([differs 0 1], false)])] := rfl
theorem runs : (Counted.seq Checked.AdaptiveStrong.counted (.run (Checked.Checks.on 79))).Runs 7 (((strong usual).followed checks).run (sums 4)) := Plan.isOfFast_right (by decide +kernel)
/-- The bits `u` that the program returns -/
def u : List LogicalQ.Cond := (port Checked.AdaptiveStrong.program.outputs 1).bits
/-- The calls, and what is returned at each end -/
def tree : Calls := .call "a" (.call "b" (.differ "a" (some "b") (.call "c" (.done (some ("u", "c")))) (.done (some ("u", "b")))))
/-- **The program returns what the text says, and the conditions of the sums are the decisions on each way and the event.** -/
theorem right : ∃ o, (Counted.seq Checked.AdaptiveStrong.counted (.run (Checked.Checks.on 79))).returnsOuts 7 (returned u 144) = some o ∧ RateCalls.agrees o 7 roundReads lastReads tree [] [] = true ∧ isWay o [([differs 0 1], true)] 3 (((List.range 6).map fun i => Factors.Test.bit [12 + i]) ++ left 3) tests0 = true ∧ isWay o [([differs 0 1], false)] 2 (((List.range 6).map fun i => Factors.Test.bit [6 + i]) ++ left 2) tests1 = true := by
  have h : ((Counted.seq Checked.AdaptiveStrong.counted (.run (Checked.Checks.on 79))).returnsOuts 7 (returned u 144)).any (fun o => RateCalls.agrees o 7 roundReads lastReads tree [] [] && (isWay o [([differs 0 1], true)] 3 (((List.range 6).map fun i => Factors.Test.bit [12 + i]) ++ left 3) tests0 && isWay o [([differs 0 1], false)] 2 (((List.range 6).map fun i => Factors.Test.bit [6 + i]) ++ left 2) tests1)) = true := by decide +kernel
  obtain ⟨o, ho, h⟩ := Option.any_eq_true _ _ |>.1 h
  simp only [Bool.and_eq_true] at h
  exact ⟨o, ho, h⟩

theorem on0 : OnWay 79 tree (strong usual) 0 3 way0 rows3 tests0 := by
  obtain ⟨o, ho, agree, w0, w1⟩ := right
  exact ⟨⟨o, _, _, agree, by rw [paths]; rfl, w0⟩, by decide, by decide, checked0, table0⟩

theorem on1 : OnWay 79 tree (strong usual) 1 2 way1 rows2 tests1 := by
  obtain ⟨o, ho, agree, w0, w1⟩ := right
  exact ⟨⟨o, _, _, agree, by rw [paths]; rfl, w1⟩, by decide, by decide, checked1, table1⟩

/-! ## The assertion -/

/-- **The assertion about the rate**, for this range of `p` and with these ends.  `#guard` compares its text in each file with a number. -/
def asks (name : String) (range : List (List Rate)) (ends : List (Sign × Rate)) : RateCalls 31 7 79 where
  name
  numbers := ["p"]
  range
  ends
  calls := "AdaptiveStrong"
  program := Checked.AdaptiveStrong.counted
  round := "ShorRound"
  body := Checked.ShorRound.program
  spec := Checked.ShorRound.spec
  tree
  noise := usual.model
  data := data
  turns := [r₀ usual, r₁ usual, r₂ usual]
  gives := "u"
  returned := u
  after := "Checks"
  left := "s"
  check := Checked.Checks.program
  checkSpec := Checked.Checks.spec
  placed := Checked.Checks.on 79
  ending := checks
  bit := "x"
  input := .is (.zbar none 0) (.sign (.is (.all 1)))
  decoded := "Lookup"
  decoder := Checked.Lookup.tabled
  answers := lookups
  event := (.zbar none 0, .sign (.xor (.xor (.is (.all 1)) (.is (.all 2))) (.is (.all 3))))
/-- The program beside its noise -/
def R : Deciding := ((strong usual).followed checks).run (sums 4)
theorem fine (x : Bool) : R.Right 79 { recs := (startZ x).length } := Plan.fine_right fine_strong
theorem size : Circuit.size Checked.AdaptiveStrong.counted.plain = 144 := by decide +kernel
/-- **From the last line to the assertion**: what does not depend on `p` -/
theorem holds {name : String} {range : List (List Rate)} {ends : List (Sign × Rate)} (fits : (asks name range ends).fits = true) (allows : ∀ V, (asks name range ends).InRange V → gates.InRange V) (some' : ends ≠ [])
    (line : ∀ V, (asks name range ends).InRange V → (asks name range ends).fact roundReads lastReads comparison startZ R V (.rate ends)) : (asks name range ends).Holds := by
  obtain ⟨o, outs, agree, _⟩ := right
  have begins : ∀ x, (asks "" [] []).alone.start [x] = some (startZ x) ∧ (startZ x).length = 7 := by intro x; cases x <;> decide +kernel
  have gives : (asks "" [] []).reads = some roundReads := by decide +kernel
  have gives' : (asks "" [] []).checkReads = some lastReads := by decide +kernel
  have differ : (asks "" [] []).differ = some comparison := by decide +kernel
  have table : AverageCalls.bits 7 roundReads 4 = sums 4 := by decide +kernel
  refine (asks name range ends).holds fits Checked.ShorRound.meets Checked.Checks.meets allows some' (start := startZ) (z := 7) (reads := roundReads) (last := lastReads) (c := comparison) begins gives gives' differ (j := 4) (P := strong usual) rfl table (o := o) ?_ agree runs line
  show (Counted.seq Checked.AdaptiveStrong.counted (.run (Checked.Checks.on _))).returnsOuts 7 (u ++ Checked.Checks.s.map (·.later (Circuit.size Checked.AdaptiveStrong.counted.plain))) = some o
  rw [size]; exact outs
end strongWays
end LogicalQ.Noise.CatStates
