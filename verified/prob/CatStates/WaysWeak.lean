import CatStates.RunsWeak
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
theorem table0 : isTableZ 2 55 way0 1 2 (after2 1 2) = true := Asked.quickAs_right (by decide +kernel)
def tests1 : List Factors.Test := [(.not (.and (.not (.bit [0])) (.and (.not (.bit [1])) (.and (.not (.bit [2])) (.and (.not (.bit [3])) (.and (.not (.bit [4])) (.not (.bit [5])))))))), (.not (.bit [0, 6])), (.not (.bit [1, 7])), (.not (.bit [2, 8])), (.not (.bit [3, 9])), (.not (.bit [4, 10])), (.not (.bit [5, 11])), (.xor (.xor (.bit [18]) (.xor (.not (.and (.not (.not (.and (.not (.bit [9])) (.not (.bit [10]))))) (.not (.bit [11])))) (.bit [11]))) (.xor (.not (.and (.not (.not (.and (.not (.bit [15])) (.not (.bit [16]))))) (.not (.bit [17])))) (.bit [17])))]
def way1 : Straight := (r₀ usual).then ((r₁ usual).then (nothing.then checks))
theorem checked1 : Checked 2 55 way1 := checked0
theorem table1 : isTableZ 2 55 way1 1 2 (after2 1 2) = true := table0
def tests2 : List Factors.Test := [(.not (.bit [0])), (.not (.bit [1])), (.not (.bit [2])), (.not (.bit [3])), (.not (.bit [4])), (.not (.bit [5])), (.xor (.bit [12]) (.xor (.not (.and (.not (.not (.and (.not (.bit [3, 9])) (.not (.bit [4, 10]))))) (.not (.bit [5, 11])))) (.bit [5, 11])))]
def way2 : Straight := (r₀ usual).then (nothing.then checks)
theorem checked2 : Checked 1 55 way2 := ⟨by decide +kernel, by decide +kernel, show ∀ op ∈ allOps way2.does, op.isFault = false ∧ op.physical 55 from by decide +kernel⟩
theorem table2 : isTableZ 1 55 way2 1 2 (after1 1 2) = true := Asked.quickAs_right (by decide +kernel)
theorem paths : ((weak usual).followed checks).paths = [(way0, [([nonzero 0], true), ([differs 0 1], true)]), (way1, [([nonzero 0], true), ([differs 0 1], false)]), (way2, [([nonzero 0], false)])] := rfl
theorem runs : (Counted.seq Checked.AdaptiveWeak.counted (.run (Checked.Checks.on 55))).Runs 7 (((weak usual).followed checks).run (sums 4)) := Plan.isOfFast_right (by decide +kernel)
/-- The bits `u` that the program returns -/
def u : List LogicalQ.Cond := (port Checked.AdaptiveWeak.program.outputs 1).bits
/-- The calls, and what is returned at each end -/
def tree : Calls := .call "a" (.differ "a" none (.call "b" (.differ "a" (some "b") (.done (some ("u", "0"))) (.done (some ("u", "b"))))) (.done (some ("u", "a"))))
/-- **The program returns what the text says, and the conditions of the sums are the decisions on each way and the event.** -/
theorem right : ∃ o, (Counted.seq Checked.AdaptiveWeak.counted (.run (Checked.Checks.on 55))).returnsOuts 7 (returned u 96) = some o ∧ RateCalls.agrees o 7 roundReads lastReads tree [] [] = true ∧ isWay o [([nonzero 0], true), ([differs 0 1], true)] 2 (((List.range 6).map fun _ => Factors.Test.bit []) ++ left 2) tests0 = true ∧ isWay o [([nonzero 0], true), ([differs 0 1], false)] 2 (((List.range 6).map fun i => Factors.Test.bit [6 + i]) ++ left 2) tests1 = true ∧ isWay o [([nonzero 0], false)] 1 (((List.range 6).map fun _ => Factors.Test.bit []) ++ left 1) tests2 = true := by
  have h : ((Counted.seq Checked.AdaptiveWeak.counted (.run (Checked.Checks.on 55))).returnsOuts 7 (returned u 96)).any (fun o => RateCalls.agrees o 7 roundReads lastReads tree [] [] && (isWay o [([nonzero 0], true), ([differs 0 1], true)] 2 (((List.range 6).map fun _ => Factors.Test.bit []) ++ left 2) tests0 && isWay o [([nonzero 0], true), ([differs 0 1], false)] 2 (((List.range 6).map fun i => Factors.Test.bit [6 + i]) ++ left 2) tests1 && isWay o [([nonzero 0], false)] 1 (((List.range 6).map fun _ => Factors.Test.bit []) ++ left 1) tests2)) = true := by decide +kernel
  obtain ⟨o, ho, h⟩ := Option.any_eq_true _ _ |>.1 h
  simp only [Bool.and_eq_true, and_assoc] at h
  exact ⟨o, ho, h⟩

theorem on0 : OnWay 55 tree (weak usual) 0 2 way0 rows2 tests0 := by
  obtain ⟨o, ho, agree, w0, w1, w2⟩ := right
  exact ⟨⟨o, _, _, agree, by rw [paths]; rfl, w0⟩, by decide, by decide, checked0, table0⟩

theorem on1 : OnWay 55 tree (weak usual) 1 2 way1 rows2 tests1 := by
  obtain ⟨o, ho, agree, w0, w1, w2⟩ := right
  exact ⟨⟨o, _, _, agree, by rw [paths]; rfl, w1⟩, by decide, by decide, checked1, table1⟩

theorem on2 : OnWay 55 tree (weak usual) 2 1 way2 rows1 tests2 := by
  obtain ⟨o, ho, agree, w0, w1, w2⟩ := right
  exact ⟨⟨o, _, _, agree, by rw [paths]; rfl, w2⟩, by decide, by decide, checked2, table2⟩

/-- **H-minus**: the event on way 0 is `tests0'` without the runs where the last two rounds agree. -/
theorem rest {C : LerProof.Circuit} {low high low' high' : ℚ} (w : Factors.Within C tests0' low high) (w' : Factors.Within C both0 low' high') : Factors.Within C tests0 (low - high') (high - low') :=
  w.minus (within_order order0 w')

/-! ## The assertion -/

/-- **The assertion about the rate**, for this range of `p` and with these ends.  `#guard` compares its text in each file with a number. -/
def asks (name : String) (range : List (List Rate)) (ends : List (Sign × Rate)) : RateCalls 31 7 55 where
  name
  numbers := ["p"]
  range
  ends
  calls := "AdaptiveWeak"
  program := Checked.AdaptiveWeak.counted
  round := "ShorRound"
  body := Checked.ShorRound.program
  spec := Checked.ShorRound.spec
  tree
  noise := usual.model
  data := data
  turns := [r₀ usual, r₁ usual]
  gives := "u"
  returned := u
  after := "Checks"
  left := "s"
  check := Checked.Checks.program
  checkSpec := Checked.Checks.spec
  placed := Checked.Checks.on 55
  ending := checks
  bit := "x"
  input := .is (.zbar none 0) (.sign (.is (.all 1)))
  decoded := "Lookup"
  decoder := Checked.Lookup.tabled
  answers := lookups
  event := (.zbar none 0, .sign (.xor (.xor (.is (.all 1)) (.is (.all 2))) (.is (.all 3))))
/-- The program beside its noise -/
def R : Deciding := ((weak usual).followed checks).run (sums 4)
theorem fine (x : Bool) : R.Right 55 { recs := (startZ x).length } := Plan.fine_right fine_weak
theorem size : Circuit.size Checked.AdaptiveWeak.counted.plain = 96 := by decide +kernel
/-- **From the last line to the assertion**: what does not depend on `p` -/
theorem holds {name : String} {range : List (List Rate)} {ends : List (Sign × Rate)} (fits : (asks name range ends).fits = true) (allows : ∀ V, (asks name range ends).InRange V → gates.InRange V) (some' : ends ≠ [])
    (line : ∀ V, (asks name range ends).InRange V → (asks name range ends).fact roundReads lastReads comparison startZ R V (.rate ends)) : (asks name range ends).Holds := by
  obtain ⟨o, outs, agree, _⟩ := right
  have begins : ∀ x, (asks "" [] []).alone.start [x] = some (startZ x) ∧ (startZ x).length = 7 := by intro x; cases x <;> decide +kernel
  have gives : (asks "" [] []).reads = some roundReads := by decide +kernel
  have gives' : (asks "" [] []).checkReads = some lastReads := by decide +kernel
  have differ : (asks "" [] []).differ = some comparison := by decide +kernel
  have table : AverageCalls.bits 7 roundReads 4 = sums 4 := by decide +kernel
  refine (asks name range ends).holds fits Checked.ShorRound.meets Checked.Checks.meets allows some' (start := startZ) (z := 7) (reads := roundReads) (last := lastReads) (c := comparison) begins gives gives' differ (j := 4) (P := weak usual) rfl table (o := o) ?_ agree runs line
  show (Counted.seq Checked.AdaptiveWeak.counted (.run (Checked.Checks.on _))).returnsOuts 7 (u ++ Checked.Checks.s.map (·.later (Circuit.size Checked.AdaptiveWeak.counted.plain))) = some o
  rw [size]; exact outs
end weakWays
end LogicalQ.Noise.CatStates
