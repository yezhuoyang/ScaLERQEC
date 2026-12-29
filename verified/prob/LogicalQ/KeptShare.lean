import LogicalQ.KeptShots
import LogicalQ.StepsShare
/-!
# The smallest example of `ℙ[ d = 0 ]`

The assertion of `KeptShots` without its rate, and the lines that are left.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise
namespace KeptShare
/-- Three qubits, both checks, each qubit flipped with probability 1/10: `(9/10)³ + (1/10)³ = 0.73` -/
def assertion : Experiment 3 := { KeptShots.assertion with name := "KeptShare", ends := [] }
#guard assertion.shareText = [
  "theorem KeptShare (p : ℝ)",
  "p = 1/10",
  "{ q : Rep3, Z̄(q) = 1 }",
  "{ 0.73 ≤ ℙ[ d = 0 ] ≤ 0.7301 }",
  "q, d ← Wait(q)",
  "Flip(p)",
  "no decoder"]
#guard KeptShots.assertion.shareText = ["?"]
#guard assertion.shareAbout = ["T ≔ the errors that happen", "∂T ≔ the bits of d that T flips"]
def fact1 : KeptFact := .flow
def fact2 : KeptFact := .often .ge (.num 73 2)
def fact3 : KeptFact := .often .le (.num 7301 4)
#guard [fact1, fact2, fact3].map (·.shareText assertion) = [
  "{ q : Rep3, Z̄(q) = 1 } q, d ← Wait(q) with errors T { d = ∂T }",
  "ℙ[ ∂T = 0 ] ≥ 0.73",
  "ℙ[ ∂T = 0 ] ≤ 0.7301"]
theorem line2 (V : Values) : fact2.Holds assertion KeptShots.found KeptShots.circuit V := H_sum_often KeptShots.rate (.inl ⟨rfl, by norm_num [Rate.at]⟩)
theorem line3 (V : Values) : fact3.Holds assertion KeptShots.found KeptShots.circuit V := H_sum_often KeptShots.rate (.inr ⟨rfl, by norm_num [Rate.at]⟩)
theorem holds : assertion.Holds :=
  assertion.holds_share KeptShots.found (names := [("p", 1, 1, 1)]) (L := 1) (m := 1) (α := 1) (β := 10) (W := KeptShots.shares) (den := 10) (t := 1 / 10) rfl rfl
    (by decide +kernel) (by decide +kernel) (by decide +kernel) (Model.fitsAll_right (by decide +kernel)) rfl rfl rfl (by norm_num) (by norm_num) (by norm_num)
    (fun V h => by simpa [Terms.Right, assertion, KeptShots.assertion, KeptShots.asks] using KeptShots.value h) (by simp)
    (fun V _ => List.forall_mem_cons.2 ⟨line2 V, List.forall_mem_cons.2 ⟨line3 V, List.forall_mem_nil _⟩⟩)
end KeptShare
end LogicalQ
