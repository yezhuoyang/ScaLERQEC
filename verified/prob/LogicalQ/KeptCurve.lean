import LogicalQ.CurveShare
import LogicalQ.KeptShare
/-!
# The smallest example of a share for every p

Three qubits with the checks `ZZI` and `IZZ`, and each qubit is flipped with probability p.  A shot is kept if no qubit is flipped, or all of them: `(1 − p)³ + p³`.
The curve says the same as `(1 − p)³·(1 + p³ + 3·p⁴ + 6·p⁵ + …)`.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise Noise.Spectrum.Example
namespace KeptCurve
abbrev kinds : List (ℕ × ℕ × ℕ) := [(1, 1, 3)]
-- `(n, d)` is n/10ᵈ
abbrev low : Rate := .curve "p" kinds [(1, 0), (0, 0), (0, 0), (1, 0)]
abbrev high : Rate := .curve "p" kinds [(1, 0), (0, 0), (0, 0), (1, 0), (4, 0)]
/-- It has no event: `L = L` always holds. -/
def assertion : Experiment 3 := { KeptShare.assertion with
  name := "KeptCurve"
  event := .unequal (.is (.all 0)) (.is (.all 0))
  range := [[.num 0 0, .name "p", .div (.num 1 0) (.num 10 0)]]
  whose := .kept [(.ge, low), (.le, high)] }
def found : Found := { KeptShots.found with
  asked := { bits := [[3], [4]], parts := [⟨[], [], []⟩], event := .unequal 0 }
  operators := [] }
#guard assertion.curveText = [
  "theorem KeptCurve (p : ℝ)",
  "0 ≤ p ≤ 1/10",
  "{ q : Rep3, Z̄(q) = 1 }",
  "{ (1 − p)³·(1 + p³)",
  "  ≤ ℙ[ d = 0 ] ≤",
  "  (1 − p)³·(1 + p³ + 4·p⁴) }",
  "q, d ← Wait(q)",
  "Flip(p)",
  "no decoder"]
def curve : Curved := ⟨"p", 1, 10, kinds, [(1, 3)], places⟩
theorem shared : found.shared assertion [("p", 1, 1, 1)] 1 1 1 10 places = true := by decide +kernel
theorem known : found.known assertion = true := by decide +kernel
/-- The three places are in the order of the steps, so nothing is dealt. -/
theorem sorted : Noise.Spectrum.matched places (first ++ second) [] = true := by decide +kernel

def fact1 : CurveFact := .flow
def fact2 : CurveFact := .numbers [1, 0, 0, 1]
def fact3 : CurveFact := .top (.num 7300011 7)
def fact4 : CurveFact := .often .ge low
def fact5 : CurveFact := .often .le high
#guard assertion.curveAbout curve = ["T ≔ the errors that happen", "∂T ≔ the bits of d that T flips", "P₀ ≔ (1 − p)³"]
#guard [fact1, fact2, fact3, fact4, fact5].map (·.text assertion curve) = [
  "{ q : Rep3, Z̄(q) = 1 } q, d ← Wait(q) with errors T { d = ∂T }",
  "ℙ[ ∂T = 0 ] = P₀·(N₀ + N₁·p + N₂·p² + …),  all Nₖ ≥ 0,  N₀, …, N₃ = 1, 0, 0, 1",
  "ℙ[ ∂T = 0 ] ≤ 0.7300011  for p = 1/10",
  "ℙ[ ∂T = 0 ] ≥ (1 − p)³·(1 + p³)",
  "ℙ[ ∂T = 0 ] ≤ (1 − p)³·(1 + p³ + 4·p⁴)"]
theorem line1 (V : Values) : fact1.Holds assertion found curve V := H_flow_known (V := V) known shared
theorem line2 (V : Values) : fact2.Holds assertion found curve V :=
  H_digits (c := curve) (t := 24) (b := 9) shared sorted (by decide +kernel) (by decide +kernel) rfl (by decide +kernel) (by decide +kernel) (by decide +kernel) digits (by decide +kernel)
theorem line3 (V : Values) : fact3.Holds assertion found curve V :=
  H_top (c := curve) (q := (7300011, 7)) shared sorted rfl (by decide +kernel) Spectrum.Example.value (by decide +kernel)
theorem ends (V : Values) (h : assertion.InRange V) : fact4.Holds assertion found curve V ∧ fact5.Holds assertion found curve V :=
  H_curve (K := 4) (top := (7300011, 7)) (line2 V) (line3 V) (by decide +kernel) ((Experiment.inside rfl V).1 h)
/-- **For every p ≤ 1/10** -/
theorem holds : assertion.Holds :=
  assertion.holds_curve found curve rfl rfl (by decide +kernel) known shared (Model.fitsAll_right (by decide +kernel)) rfl rfl (fun V h => by simpa using (Experiment.inside rfl V).1 h)
    (fun _ _ => rfl) (by simp) (fun V h => List.forall_mem_cons.2 ⟨(ends V h).1, List.forall_mem_cons.2 ⟨(ends V h).2, List.forall_mem_nil _⟩⟩)

/-- One value of p: `0.95³ + 0.05³ = 0.8575` -/
def at_0_05 : Experiment 3 := assertion.with "KeptCurve_0_05" [[.div (.num 1 0) (.num 20 0), .name "p", .div (.num 1 0) (.num 20 0)]] [(.ge, .num 85748 5), (.le, .num 85751 5)]
#guard at_0_05.shareText = [
  "theorem KeptCurve_0_05 (p : ℝ)",
  "p = 1/20",
  "{ q : Rep3, Z̄(q) = 1 }",
  "{ 0.85748 ≤ ℙ[ d = 0 ] ≤ 0.85751 }",
  "q, d ← Wait(q)",
  "Flip(p)",
  "no decoder"]
theorem holds_0_05 : at_0_05.Holds := Experiment.holds_point holds curve rfl rfl rfl (by decide +kernel) (by decide +kernel)
/-- With a lower end that is too large, Lean refuses the point … -/
example : curve.point [(1, 0), (0, 0), (0, 0), (1, 0)] [(1, 0), (0, 0), (0, 0), (1, 0), (4, 0)] 1 20 (85749, 5) (85751, 5) = false := by decide +kernel
/-- … and with 3 as the last number, the curve. -/
example : curve.closes [1, 0, 0, 1] 3 (7300011, 7) [(1, 0), (0, 0), (0, 0), (1, 0)] [(1, 0), (0, 0), (0, 0), (1, 0), (3, 0)] = false := by decide +kernel
#print axioms holds
#print axioms holds_0_05
end KeptCurve
end LogicalQ
