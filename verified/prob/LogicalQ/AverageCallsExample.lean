import LogicalQ.AverageCalls
import LogicalQ.Block
import LogicalQ.NoiseProof
import LogicalQ.NoiseEquations
/-!
# A third round if two differ, line by line

    @program
    def TwoOrThree(q: Rep3):
        q, a = Checks(q)
        q, b = Checks(q)
        if a ≠ b:
            q, c = Checks(q)

`Checks` measures both checks of the repetition code, and each result is wrong with the probability `p`.  Here is the assertion about the mean number of rounds, as it is printed, and each line
of its derivation with the theorem behind it.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.TwoOrThree
open Circuit
open ScalerCore ScalerCore.Clifford
open AverageCalls (H_way H_calls H_mean)

/-! ## The programs -/

def Rep3 : Rows where
  name := "Rep3"
  k := 3
  S := [⟨0, 0x0#3, 0x3#3⟩, ⟨0, 0x0#3, 0x6#3⟩]
  X := [⟨0, 0x7#3, 0x0#3⟩]
  Z := [⟨0, 0x0#3, 0x7#3⟩]
def both : Circuit 3 := .meas ⟨0, 0x0#3, 0x3#3⟩ ;; .meas ⟨0, 0x0#3, 0x6#3⟩ ;; .skip
def checks : Program 3 where
  circuit := both
  inputs := [{ name := "q", qubits := [0, 1, 2], code := some Rep3 }]
  outputs := [{ name := "q", qubits := [0, 1, 2], code := some Rep3 }, { name := "s", bits := [.sum 0b1, .sum 0b10] }]
def spec : List (Term × Term) := [(.xbar none 0, .xbar none 0), (.zbar none 0, .zbar none 0), (.check 0 0, .sign (.is (.part 1 0))), (.check 1 0, .sign (.is (.part 1 1)))]
/-- `if e { rounds ← rounds + 1 ; q, c ← Checks(q) }` after two rounds -/
def ifRound (e : LogicalQ.Cond) : Counted 3 := .seq (.add 1) (.seq (.run both) (.seq (.add 1) (.seq (.run both) (.ite e (.seq (.add 1) (.run both)) (.run .skip)))))
def TwoOrThree : Counted 3 := ifRound (.or (.xor (.back 3) (.back 1)) (.xor (.back 2) (.back 0)))

def given : List (Word 3) := [⟨0, 0x0#3, 0x3#3⟩, ⟨0, 0x0#3, 0x6#3⟩]
theorem check (p : Word 3) (hp : p ∈ given) : On given both .one (.is p 0b0) := by
  simp only [given, List.mem_cons, List.not_mem_nil, or_false] at hp
  rcases hp with rfl | rfl
  · exact .all <| H_short (A' := ⟨0, 0x0#3, 0x3#3⟩) 0b1 (by decide +kernel) (by decide +kernel)
  · exact .all <| H_short (A' := ⟨0, 0x0#3, 0x6#3⟩) 0b10 (by decide +kernel) (by decide +kernel)
/-- What an operator is after the first measurement, and after both -/
def twoLines (first second : Assertion 3) : Derivation 3 := H_meas first ⟨0, 0x0#3, 0x3#3⟩ <| H_meas second ⟨0, 0x0#3, 0x6#3⟩ <| .done
/-- **Without errors `Checks` measures both checks and changes no logical operator.** -/
theorem checks_right : checks.Meets spec :=
  Program.meets (S := given) (W := given) (products := [1, 2]) (by decide +kernel) (by decide +kernel)
    (List.forall_mem_cons.2 ⟨check _ (by simp [given]), List.forall_mem_cons.2 ⟨check _ (by simp [given]), List.forall_mem_nil _⟩⟩)
    (List.forall_mem_cons.2 ⟨.all <| H_lines (twoLines (.is ⟨0, 0x7#3, 0x0#3⟩ 0b0) (.is ⟨0, 0x7#3, 0x0#3⟩ 0b0)) (A' := ⟨0, 0x7#3, 0x0#3⟩) 0b0 (by decide +kernel) (by decide +kernel),
      List.forall_mem_cons.2 ⟨.all <| H_lines (twoLines (.is ⟨0, 0x0#3, 0x7#3⟩ 0b0) (.is ⟨0, 0x0#3, 0x7#3⟩ 0b0)) (A' := ⟨0, 0x0#3, 0x7#3⟩) 0b0 (by decide +kernel) (by decide +kernel),
      List.forall_mem_cons.2 ⟨.all <| H_lines (twoLines (.is ⟨0, 0x0#3, 0x3#3⟩ 0b0) (.is ⟨0, 0x0#3, 0x0#3⟩ 0b1)) (A' := ⟨0, 0x0#3, 0x3#3⟩) 0b0 (by decide +kernel) (by decide +kernel),
      List.forall_mem_cons.2 ⟨.all <| H_lines (twoLines (.is ⟨0, 0x0#3, 0x6#3⟩ 0b0) (.is ⟨0, 0x0#3, 0x6#3⟩ 0b0)) (A' := ⟨0, 0x0#3, 0x6#3⟩) 0b0 (by decide +kernel) (by decide +kernel),
      List.forall_mem_nil _⟩⟩⟩⟩)
    (List.forall_mem_nil _)

/-! ## Beside the noise -/

/-- Each result is wrong with the probability `p`. -/
def flip : Model where
  name := "FlipResults"
  parameters := [(["p"], .number)]
  promises := [.range (.name "p") (.num 1 0), .independent, .local, .each (.name "p"), .pauli, .ideal ["p"]]
  rules := [⟨.op [.all .joint], [], none, [⟨.wrong (.name "p"), .there, ""⟩]⟩]
theorem flip_promised : flip.Promised := by prove_noise flip
theorem flip_equal : flip.Equal [⟨[.op [.all .joint]], [], .name "p"⟩] := by prove_equal flip flip_promised

def first : Product := [⟨0, false, true⟩, ⟨1, false, true⟩]
def second : Product := [⟨1, false, true⟩, ⟨2, false, true⟩]
/-- One round, where the first measurement can be without noise -/
def roundWith (ideal : Bool) : Straight where
  given := [[.measure false first], [.measure false second]]
  circuit := [if ideal then .line (.op .MPP [[0, 1]] true) else .reads (some (.name "p")) .MPP [[0, 1]] [], .reads (some (.name "p")) .MPP [[1, 2]] []]
  does := [⟨[.measure false first], []⟩, ⟨[.measure false second], []⟩]
  adds := 1
  is := by cases ideal <;> rfl
def round : Straight := roundWith false

/-! ## The assertion -/

/-- `3 − (1 − 2·p·(1 − p))²` -/
def mean : Rate := .sub (.num 3 0) (.pow (.sub (.num 1 0) (.mul (.mul (.num 2 0) (.name "p")) (.sub (.num 1 0) (.name "p")))) (.num 2 0))
/-- The calls, the counter of the program, and the three rounds beside the noise are parts here, so that others can be tried below. -/
def asks (tree : Calls) (program : Counted 3) (turns : List Straight) : AverageCalls 3 3 where
  name := "CheckRounds"
  numbers := ["p"]
  range := [[.num 0 0, .name "p", .num 1 0]]
  ends := [(.eq, mean)]
  calls := "TwoOrThree"
  program
  round := "Checks"
  body := checks
  spec
  tree
  noise := flip
  turns
def tree : Calls := .call "a" (.call "b" (.differ "a" (some "b") (.call "c" .done) .done))
def assertion : AverageCalls 3 3 := asks tree TwoOrThree [round, round, round]

#guard assertion.text = [
  "theorem CheckRounds (p : ℝ)",
  "0 ≤ p ≤ 1",
  "{ q : Rep3, any state of the code }",
  "{ 𝔼[ rounds ] = 3 − (1 − 2·p·(1 − p))² }",
  "rounds ← TwoOrThree(q)",
  "  q, a ← Checks(q)",
  "  q, b ← Checks(q)",
  "  if a ≠ b {",
  "    q, c ← Checks(q)",
  "  }",
  "  rounds counts the calls of Checks",
  "  Checks(q) : (q, s) ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..1}",
  "FlipResults(p)"]
-- Other trees of calls.  A decision without a call is there, too.
#guard assertion.lines (.call "a" <| .differ "a" none (.call "b" <| .differ "a" (some "b") .done .done) .done) = ["q, a ← Checks(q)", "if a ≠ 0 {", "  q, b ← Checks(q)", "  if a ≠ b { … }", "}"]
#guard assertion.lines (.call "a" <| .differ "a" none .done (.call "b" .done)) = ["q, a ← Checks(q)", "if a ≠ 0 {", "  …", "} else {", "  q, b ← Checks(q)", "}"]

/-! ## The derivation -/

/-- What is known at the beginning: both checks are 1. -/
def known : SignSums := [(first, ⟨0, false⟩), (second, ⟨0, false⟩)]
def start : Start := known.at 0 []
/-- The two results of a call -/
def reads : ℕ × List (List ℕ) := (2, [[0], [1]])
/-- The program beside its noise.  `R` has the conditions as functions of the results. -/
def plan : Plan := .decide (round.then round) [AverageCalls.test 2 0 (some 1)] (.ends round) (.ends { is := rfl })
def R : Deciding := plan.run (AverageCalls.bits 2 reads 2)

/-- `1 − (1 − 2·p·(1 − p))²` -/
def differs : Rate := .sub (.num 1 0) (.pow (.sub (.num 1 0) (.mul (.mul (.num 2 0) (.name "p")) (.sub (.num 1 0) (.name "p")))) (.num 2 0))
def fact1 : AverageCalls.Fact := .way 0 [(.eq, differs)]
def fact2 : AverageCalls.Fact := .split
def fact3 : AverageCalls.Fact := .mean [(.eq, mean)]
#guard [fact1, fact2, fact3].map (assertion.line R) = [
  "ℙ[ a ≠ b ] = 1 − (1 − 2·p·(1 − p))²",
  "𝔼[ rounds ] = 2 + ℙ[ a ≠ b ]",
  "𝔼[ rounds ] = 3 − (1 − 2·p·(1 − p))²"]

/-- `a[0] ⊕ b[0]` and `a[1] ⊕ b[1]`.  The results 0 and 1 are what is known at the beginning. -/
def asked : Asked := { bits := [[2, 4], [3, 5]], parts := [], event := .unequal 0 }
theorem word (r : ℕ → Bool) : asked.word r ≠ 0 ↔ (r 2 ^^ r 4) = true ∨ (r 3 ^^ r 5) = true := by
  have : asked.word r = 2 * (r 3 ^^ r 5).toNat + (r 2 ^^ r 4).toNat := by simp [Asked.word, asked, xorOf, Nat.ofBits, Fin.foldr_succ]
  rw [this]; cases r 2 <;> cases r 3 <;> cases r 4 <;> cases r 5 <;> simp

theorem range {V : Values} (h : assertion.InRange V) : 0 ≤ V.number "p" ∧ V.number "p" ≤ 1 := by
  simpa [AverageCalls.InRange, AverageCalls.one, Experiment.InRange, assertion, asks, Rate.at] using h.2

/-- The probability that two rounds differ, for the circuit of both -/
theorem two {V : Values} (h0 : 0 ≤ V.number "p") (h1 : V.number "p" ≤ 1) : flip.Ends (List.range 3) 3 start (round.then round).tick.given (round.then round).tick.circuit V []
    (asked.tells fun d _ => decide (d ≠ 0)) .eq (1 - (1 - 2 * V.number "p" * (1 - V.number "p")) ^ 2) := by
  have table : asked.table 3 start (round.then round).tick.given (round.then round).tick.circuit [] =
      some [⟨[(1, .name "p")], (1, 1)⟩, ⟨[(2, .name "p")], (1, 1)⟩, ⟨[(1, .name "p")], (1, 1)⟩, ⟨[(2, .name "p")], (1, 1)⟩] := by decide +kernel
  have e : (flip.values V).number "p" = V.number "p" := rfl
  refine Model.ends_told (Model.fits_right (by decide +kernel)) table (fun c hc => Asked.known_right (start := known) (k := 0) (x := []) table hc ?_) (by decide) _ (data := {}) ⟨by simp, by simp⟩
    (fun r hr => ?_) ?_
  · obtain rfl := Option.some.inj (((round.then round).tick.is).symm.trans hc)
    decide +kernel
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl | rfl | rfl <;> simp [Fault.Fine, Rate.at, e, h0, h1]
  · simp [Sign.Holds, asked, Asked.reads, Finset.sum_range_succ, weight, Fault.row, Rate.at, e]
    ring

/-- Two rounds differ, as a condition on the bits -/
theorem differ (r : ℕ → Bool) (v : List Bool) : asked.tells (fun d _ => decide (d ≠ 0)) r v ↔ allFor (AverageCalls.bits 2 reads 2) [AverageCalls.test 2 0 (some 1)] r = true := by
  rw [show 2 = reads.2.length from rfl, AverageCalls.test_holds (by decide) (by decide), Asked.tells, decide_eq_true_eq, word]
  simp [AverageCalls.differ, reads, xorOf]

theorem line1 (V : Values) (h : assertion.InRange V) : assertion.fact R start V fact1 :=
  H_way rfl differ (List.forall_mem_cons.2 ⟨by simpa [Rate.at, differs] using two (range h).1 (range h).2, List.forall_mem_nil _⟩)

theorem line2 (V : Values) : assertion.fact R start V fact2 :=
  H_calls (Plan.fine_right (by decide +kernel))

theorem line3 (V : Values) (h : assertion.InRange V) : assertion.fact R start V fact3 :=
  AverageCalls.H_mean (line2 V) (qs := [(differs.at V, differs.at V), (0, 0)]) (fun ψ hψ => .cons (.inr (AverageCalls.equal (line1 V h) rfl hψ)) (.cons (.inl rfl) .nil))
    (List.forall_mem_cons.2 ⟨by
      constructor <;>
      · simp [R, plan, Plan.run, Deciding.visits, Deciding.begins, Straight.then, round, roundWith, differs, mean, Rate.at, Sign.Holds]
        ring, List.forall_mem_nil _⟩)

theorem allows (V : Values) (h : assertion.InRange V) : flip.InRange V := by
  have := range h
  simp [Model.InRange, Model.numbers, Model.tables, flip, Rate.at, this.1, this.2]

/-- **The assertion**, from the last line -/
theorem check_rounds : assertion.Holds :=
  assertion.holds (by decide +kernel) checks_right allows (by simp [assertion, asks]) (start := start) (by decide +kernel) (reads := reads) (by decide +kernel) (k := 2) (P := plan) rfl rfl
    (Plan.isOf_right (by decide +kernel)) (fun V h => line3 V h)

/-! ## What is refused -/

-- Another decision, or none: the text would say another program.
example : plan.isOf (ifRound (.xor (.back 3) (.back 1))) 2 (AverageCalls.bits 2 reads 2) = false := by decide +kernel
example : plan.isOf (ifRound (.sum 0)) 2 (AverageCalls.bits 2 reads 2) = false := by decide +kernel
-- One operation is marked as ideal, or it is not counted.
example : (asks tree TwoOrThree [round, roundWith true, round]).right = false := by decide +kernel
example : (asks tree TwoOrThree [round, { round with adds := 0 }, round]).right = false := by decide +kernel
-- A name for two results, or for none.
#guard ((asks (.call "a" <| .call "a" .done) TwoOrThree [round, round]).run 2).isNone
#guard ((asks (.call "a" <| .differ "a" (some "b") .done .done) TwoOrThree [round, round]).run 2).isNone
#guard ((asks (.call "q" .done) TwoOrThree [round, round]).run 2).isNone
#guard (assertion.run 2).isSome

end LogicalQ.Noise.TwoOrThree
