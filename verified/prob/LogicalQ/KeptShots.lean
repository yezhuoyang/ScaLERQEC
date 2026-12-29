import LogicalQ.SameNoise
import LogicalQ.StepsKept
/-!
# The smallest example of `ℙ[ L ≠ 0 | d = 0 ]`

Three qubits, two checks, and each qubit is flipped with the probability 1/10.  Both checks are 1 if no qubit is flipped or all three are.  By hand:

    ℙ[ d = 0 ] = (9/10)³ + (1/10)³ = 73/100        ℙ[ Z̄(q) ≠ 1 | d = 0 ] = (1/10)³ / (73/100) = 1/730
-/
set_option linter.dupNamespace false
namespace LogicalQ.KeptShots
open Noise

def Rep3 : Rows where
  name := "Rep3"
  k := 3
  S := [⟨0, 0x0#3, 0x3#3⟩, ⟨0, 0x0#3, 0x6#3⟩]
  X := [⟨0, 0x7#3, 0x0#3⟩]
  Z := [⟨0, 0x0#3, 0x7#3⟩]
/-- Both checks are measured. -/
def wait : Program 3 where
  circuit := SameNoise.wait.circuit
  inputs := [{ name := "q", qubits := [0, 1, 2], code := some Rep3 }]
  outputs := [{ name := "q", qubits := [0, 1, 2], code := some Rep3, signs := .any }, { name := "d", bits := [.sum 0b1, .sum 0b10] }]

/-- The lower end of `ℙ[ Z̄(q) ≠ 1 | d = 0 ]` is `low`, and the event is this one.  `v` is the value of `Z̄(q)` at the beginning. -/
def asks (low : Rate) (event : Event := .differ (.zbar none 0) .one) (answer : String × ℕ := ("", 0)) (v : Term := .one) : Experiment 3 where
  name := "KeptShots"
  numbers := ["p"]
  range := [[.div (.num 1 0) (.num 10 0), .name "p", .div (.num 1 0) (.num 10 0)]]
  input := [.is (.zbar none 0) v]
  event
  ends := [(.ge, low), (.le, .num 137 5)]
  runs := [{ calls := [{ returns := [⟨"q", none⟩, ⟨"d", none⟩], calls := "Wait", takes := ["q"], program := wait }] }]
  noise := SameNoise.flip false
  resting := [0, 1, 2]
  circuit := [⟨1, SameNoise.noisy [0, 1, 2]⟩]
  whose := .kept [(.ge, .num 73 2), (.le, .num 7301 4)]
  reads := 1
  answer
def assertion : Experiment 3 := asks (.num 136 5)

#guard assertion.text = [
  "theorem KeptShots (p : ℝ)",
  "p = 1/10",
  "{ q : Rep3, Z̄(q) = 1 }",
  "{ 0.73 ≤ ℙ[ d = 0 ] ≤ 0.7301,",
  "  0.00136 ≤ ℙ[ Z̄(q) ≠ 1 | d = 0 ] ≤ 0.00137 }",
  "q, d ← Wait(q)",
  "Flip(p)",
  "no decoder: only the shots with d = 0 count"]

def found : Found where
  given := SameNoise.given
  asked := { bits := [[3], [4]], parts := [⟨[0], [], []⟩], event := .unequal 0 }
  operators := [[⟨0, false, true⟩, ⟨1, false, true⟩, ⟨2, false, true⟩]]
  places := []
  errors := 1
  parts := 1
  parameter := "p"
  most := (1, 10)
  graph := []
/-- What each qubit flips: two bits of `d`, and `Z̄(q)`. -/
def shares : Shares := [[(5, 1)], [(7, 1)], [(6, 1)]]
theorem rate : LerProof.Kept.Rate (asCircuit 10 2 1 shares) (73000000 / 100000000) (73000001 / 100000000) (136986 / 100000000) (136987 / 100000000) :=
  LerProof.Kept.ok_sound (w := 85) (n := 2) (s := 80) (u := 1) (steps := [.enter 0 5 [0] [5, 0], .errors 10 1 4 [(1, 1)], .enter 1 2 [1] [5, 2], .errors 10 1 3 [(1, 3)],
    .leave 0 [0, 2], .enter 0 4 [0, 2] [4, 2], .errors 10 1 3 [(1, 3)], .leave 1 [4, 0]]) (by decide +kernel)

theorem value {V : Values} (h : assertion.InRange V) : V.number "p" = 1 / 10 := by
  have h := h _ (List.mem_singleton.2 rfl)
  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h
  obtain ⟨⟨a, -⟩, b, -⟩ := h
  revert a b
  values
  exact fun a b => le_antisymm b a

/-- **How often both checks are 1, and how often `Z̄` is flipped then**, by Born's rule. -/
theorem kept_shots : assertion.Holds :=
  assertion.holds_kept found (names := [("p", 1, 1, 1)]) (L := 1) (m := 1) (α := 1) (β := 10) (den := 10) (t := 1 / 10) rfl (by decide +kernel) (by decide +kernel)
    (by decide +kernel) (Model.fitsAll_right (by decide +kernel)) rfl rfl rfl rate (by norm_num) (by norm_num) (by norm_num) (by norm_num)
    (fun V h => by simpa [Terms.Right, assertion, asks] using value h) (by simp) (fun V _ => by simp [Rate.at]; norm_num)
    (fun V _ => by simp [assertion, asks, Rate.at]; norm_num)

/-! ## The other sign -/

/-- `Z̄(q)` is −1 at the beginning, and the event is that it is something else at the end. -/
def minus : Experiment 3 := asks (.num 136 5) (.differ (.zbar none 0) (.neg .one)) (v := .neg .one)
#guard (minus.text.drop 2).take 3 = [
  "{ q : Rep3, Z̄(q) = −1 }",
  "{ 0.73 ≤ ℙ[ d = 0 ] ≤ 0.7301,",
  "  0.00136 ≤ ℙ[ Z̄(q) ≠ −1 | d = 0 ] ≤ 0.00137 }"]
def foundMinus : Found := { found with asked := { found.asked with minus := [0] } }
/-- **The errors flip the same, and without errors `Z̄(q)` is −1.** -/
theorem minus_same : (foundMinus.same minus && foundMinus.walk minus && foundMinus.quiet minus) = true := by decide +kernel
/-- The event `Z̄(q) ≠ 1` happens without errors, and it has no proof. -/
theorem minus_one : let e := asks (.num 136 5) (v := .neg .one); (found.same e, found.walk e, found.quiet e) = (true, false, false) := by decide +kernel

/-! ## What has no proof -/

/-- **An event about an answer**: there is no decoder, so there is no `c`.  Every part of the event has to be without an answer, and here one is not. -/
def answered : Experiment 3 := asks (.num 136 5) (.differ (.zbar none 0) (.sign (.is (.part 2 0)))) ("c", 1)
theorem no_answer : (answered.asked.map fun x => x.1.parts.all (·.answer.isEmpty)) = some false := by decide +kernel

end LogicalQ.KeptShots
