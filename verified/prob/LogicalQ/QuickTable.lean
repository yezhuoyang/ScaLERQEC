import LogicalQ.DecisionNumbers
import LogicalQ.StepsFast
/-!
# The table of a circuit in one walk

`Asked.sameAs` compares the errors of a circuit with a table.  Here the kernel finds what all errors flip in one walk back from the end, so it needs less time and less memory.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerCore ScalerCore.Clifford
open LerProof (sameLaw)

/-- `Asked.sameAs`, with one walk back through the circuit -/
noncomputable def Asked.quickAs (A : Asked) (n : ℕ) (start : Start) (given : List (List Op)) (circuit : List Noisy) (Ps : List Product) (names : Terms) (L m α β den : ℕ) (C : LerProof.Circuit) : Bool :=
  ((A.quick n start given circuit Ps).bind fun T => sharesOf T (A.bits.length + A.parts.length) names L m α β).elim false fun W =>
    C.detectors.length = A.bits.length && sameLaw (asCircuit den A.bits.length A.parts.length W) C
theorem Asked.quickAs_right {A : Asked} {n : ℕ} {start : Start} {given : List (List Op)} {circuit : List Noisy} {Ps : List Product} {names : Terms} {L m α β den : ℕ} {C : LerProof.Circuit}
    (h : A.quickAs n start given circuit Ps names L m α β den C = true) : A.sameAs n start given circuit Ps names L m α β den C = true := by
  unfold Asked.quickAs at h
  unfold Asked.sameAs
  cases e : A.quick n start given circuit Ps with
  | none => simp [e] at h
  | some T => rw [Asked.quick_right e]; rw [e] at h; exact h
end LogicalQ.Noise
