import LogicalQ.StepsKeptExact
import LogicalQ.KeptShots
/-!
# The smallest example of an exact rate of kept shots, for every p

Three qubits, each flipped with probability `p`, and both checks are measured once.  A shot counts only if both results are 0.  Then no qubit or every qubit was flipped:

`{ ℙ[ d = 0 ] = (1 − p)³ + p³, ℙ[ Z̄(q) ≠ 1 | d = 0 ] = p³/((1 − p)³ + p³) }`
-/
namespace LogicalQ.KeptExactly
open Noise Noise.Characters KeptShots

def cubes : Rate := .add (.pow (.sub (.num 1 0) (.name "p")) (.num 3 0)) (.pow (.name "p") (.num 3 0))
def rate : Rate := .div (.pow (.name "p") (.num 3 0)) cubes
def assertion : Experiment 3 := { asks (.num 0 0) with
  name := "KeptExactly"
  range := [[.num 0 0, .name "p", .num 1 0]]
  ends := [(.eq, rate)]
  whose := .kept [(.eq, cubes)] }

#guard assertion.text = [
  "theorem KeptExactly (p : ℝ)",
  "0 ≤ p ≤ 1",
  "{ q : Rep3, Z̄(q) = 1 }",
  "{ ℙ[ d = 0 ] = (1 − p)³ + p³,",
  "  ℙ[ Z̄(q) ≠ 1 | d = 0 ] = p³/((1 − p)³ + p³) }",
  "q, d ← Wait(q)",
  "Flip(p)",
  "no decoder: only the shots with d = 0 count"]

def found : Found := { KeptShots.found with places := [[5], [7], [6]], most := (1, 1) }
theorem checked : found.checked assertion = true := by decide +kernel

def fact1 : CleanFact := .flow
def fact2 : CleanFact := .decided
def fact3 : CleanFact := .words false 1 [(1, 0), (3, 2)]
def fact4 : CleanFact := .none false cubes
def fact5 : CleanFact := .words true 1 [(1, 0), (3, 1), (3, 2), (1, 3)]
def fact6 : CleanFact := .none true (.pow (.sub (.num 1 0) (.name "p")) (.num 3 0))
def fact7 : CleanFact := .given rate

#guard assertion.exactText found = [
  "E ≔ Z̄(q) ≠ 1",
  "T ≔ the errors that happen, out of X(q[0]), X(q[1]), X(q[2]), each with probability p, independent",
  "∂T ≔ the bits of d that T flips",
  "L(T) ≔ 1 if T changes the sign of Z̄(q), otherwise 0",
  "χ·v ≔ the XOR of the bits of v where χ is 1"]
#guard [fact1, fact2, fact3, fact4, fact5, fact6, fact7].map (·.text assertion found) = [
  "{ q : Rep3, Z̄(q) = 1 } q, d ← Wait(q) with errors T { d = ∂T, Z̄(q) = (−1)^L(T) }",
  "∀ T: E ⇔ L(T) = 1",
  "∀ χ ∈ 𝔹²: m places flip χ·∂T, with m = 0 for 1 χ, m = 2 for 3 χ",
  "ℙ[ ∂T = 0 ] = (1 − p)³ + p³",
  "∀ χ ∈ 𝔹³: m places flip χ·(∂T, L(T)), with m = 0 for 1 χ, m = 1 for 3 χ, m = 2 for 3 χ, m = 3 for 1 χ",
  "ℙ[ ∂T = 0 ∧ L(T) = 0 ] = (1 − p)³",
  "ℙ[ L(T) = 1 | ∂T = 0 ] = p³/((1 − p)³ + p³)"]

theorem range {V : Values} (h : assertion.InRange V) : 0 ≤ V.number "p" ∧ V.number "p" ≤ 1 := by
  have h := h _ (List.mem_singleton.2 rfl)
  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h
  obtain ⟨⟨a, -⟩, b, -⟩ := h
  revert a b
  values
  exact fun a b => ⟨a, b⟩

theorem line1 (V : Values) : fact1.Holds assertion found V := H_flow (V := V) checked
theorem line2 (V : Values) : fact2.Holds assertion found V := H_values (by decide +kernel)
theorem line3 (V : Values) : fact3.Holds assertion found V := H_words (by decide +kernel)
theorem line4 (V : Values) : fact4.Holds assertion found V := H_sum_words (line3 V) (by decide +kernel) (by
  rw [show found.outputs false = 2 from rfl, show found.parts = 1 from rfl, show found.parameter = "p" from rfl]; unfold cubes; values; norm_num; ring)
theorem line5 (V : Values) : fact5.Holds assertion found V := H_words (by decide +kernel)
theorem line6 (V : Values) : fact6.Holds assertion found V := H_sum_words (line5 V) (by decide +kernel) (by
  rw [show found.outputs true = 3 from rfl, show found.parts = 1 from rfl, show found.parameter = "p" from rfl]; values; norm_num; ring)
theorem line7 (V : Values) (h : assertion.InRange V) : fact7.Holds assertion found V :=
  have pos : 0 < cubes.at V := by
    obtain ⟨a, b⟩ := range h
    unfold cubes; values
    rcases a.eq_or_lt with a | a
    · rw [← a]; norm_num
    · exact add_pos_of_nonneg_of_pos (pow_nonneg (by linarith) 3) (pow_pos a 3)
  H_minus_kept (line4 V) (line6 V) pos (by
    revert pos; unfold rate cubes; values; intro pos; field_simp; ring)

/-- **The rate of the kept shots**, for every `p` -/
theorem kept_exactly : assertion.Holds :=
  assertion.holds_exactly found rfl rfl checked (Model.fitsAll_right (by decide +kernel)) rfl (by simp [found, KeptShots.found]) (fun _ => rfl)
    (fun _ h => ⟨(range h).1, (range h).2.trans (le_of_eq (by simp [found]))⟩) (fun V _ => line2 V) (fun V _ => line4 V) line7

/-! ### What Lean refuses -/

/-- Another number of places -/
theorem not_two : tallied 3 1 found.places [(1, 0), (3, 1), (4, 2)] = false := by decide +kernel
/-- Another error at a place -/
theorem not_there : ({ found with places := [[5], [7], [2]] } : Found).checked assertion = false := by decide +kernel
end LogicalQ.KeptExactly
