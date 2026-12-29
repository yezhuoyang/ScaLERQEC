import CatStates.RunsShor
import CatStates.Rates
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

theorem on0 : OnWay 103 tree (shor usual) 0 4 way0 tests0 := by
  obtain ⟨o, ho, agree, w0, w1, w2⟩ := right
  exact ⟨⟨o, _, _, agree, by rw [paths]; rfl, w0⟩, by decide, by decide, checked0⟩

theorem on1 : OnWay 103 tree (shor usual) 1 3 way1 tests1 := by
  obtain ⟨o, ho, agree, w0, w1, w2⟩ := right
  exact ⟨⟨o, _, _, agree, by rw [paths]; rfl, w1⟩, by decide, by decide, checked1⟩

theorem on2 : OnWay 103 tree (shor usual) 2 2 way2 tests2 := by
  obtain ⟨o, ho, agree, w0, w1, w2⟩ := right
  exact ⟨⟨o, _, _, agree, by rw [paths]; rfl, w2⟩, by decide, by decide, checked2⟩

/-- **H-minus**: the event on way 0 is `tests0'` without the runs where the last two rounds agree. -/
theorem rest {C : LerProof.Circuit} {low high low' high' : ℚ} (w : Factors.Within C tests0' low high) (w' : Factors.Within C both0 low' high') : Factors.Within C tests0 (low - high') (high - low') :=
  w.minus (within_order order0 w')

/-! ## The assertion -/

/-- **The assertion about the rate**, for one value `p` and with these ends.  `#guard` compares its text in each file with a number. -/
def asks (name : String) (p : Rate) (ends : List (Sign × Rate)) : RateCalls 31 7 103 where
  name
  numbers := ["p"]
  range := [[p, .name "p", p]]
  ends
  calls := "Shor"
  program := Checked.Shor.counted
  round := "ShorRound"
  body := Checked.ShorRound.program
  spec := Checked.ShorRound.spec
  tree
  noise := usual.model
  data := data
  turns := [r₀ usual, r₁ usual, r₂ usual, r₃ usual]
  gives := "u"
  returned := u
  after := "Checks"
  left := "s"
  check := Checked.Checks.program
  checkSpec := Checked.Checks.spec
  placed := Checked.Checks.on 103
  ending := checks
  bit := "x"
  input := .is (.zbar none 0) (.sign (.is (.all 1)))
  decoded := "Lookup"
  decoder := Checked.Lookup.tabled
  answers := lookups
  event := (.zbar none 0, .sign (.xor (.xor (.is (.all 1)) (.is (.all 2))) (.is (.all 3))))
/-- The program beside its noise -/
def R : Deciding := ((shor usual).followed checks).run (sums 4)
theorem fine (x : Bool) : R.Right 103 { recs := (startZ x).length } := Plan.fine_right fine_shor
theorem size : Circuit.size Checked.Shor.counted.plain = 192 := by decide +kernel
/-- **From the last line to the assertion**: what does not depend on `p` -/
theorem holds {name : String} {p : Rate} {ends : List (Sign × Rate)} (fits : (asks name p ends).fits = true) (allows : ∀ V, (asks name p ends).InRange V → gates.InRange V) (some' : ends ≠ [])
    (line : ∀ V, (asks name p ends).InRange V → (asks name p ends).fact roundReads lastReads comparison startZ R V (.rate ends)) : (asks name p ends).Holds := by
  obtain ⟨o, outs, agree, _⟩ := right
  have begins : ∀ x, (asks "" (.num 0 0) []).alone.start [x] = some (startZ x) ∧ (startZ x).length = 7 := by intro x; cases x <;> decide +kernel
  have gives : (asks "" (.num 0 0) []).reads = some roundReads := by decide +kernel
  have gives' : (asks "" (.num 0 0) []).checkReads = some lastReads := by decide +kernel
  have differ : (asks "" (.num 0 0) []).differ = some comparison := by decide +kernel
  have table : AverageCalls.bits 7 roundReads 4 = sums 4 := by decide +kernel
  refine (asks name p ends).holds fits Checked.ShorRound.meets Checked.Checks.meets allows some' (start := startZ) (z := 7) (reads := roundReads) (last := lastReads) (c := comparison) begins gives gives' differ (j := 4) (P := shor usual) rfl table (o := o) ?_ agree runs line
  show (Counted.seq Checked.Shor.counted (.run (Checked.Checks.on _))).returnsOuts 7 (u ++ Checked.Checks.s.map (·.later (Circuit.size Checked.Shor.counted.plain))) = some o
  rw [size]; exact outs
end shorWays
end LogicalQ.Noise.CatStates
