import LogicalQ.AsCircuit
import LogicalQ.Backwards
import LogicalQ.DecisionPaths
import LerProof.Factors
import LerProof.SameLaw
/-!
# From the kernel's sums to a program with decisions

The kernel adds up how likely it is that several conditions on the results hold (`LerProof.Factors`), for a table of errors.  Here the table is that of a circuit of the program with
its noise, and the conditions are those under which a run takes a way through the program.  So the sum is a probability of the final state, by Born's rule.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb ScalerCore ScalerCore.Clifford
open LerProof (Factors.Test Factors.Within sameLaw)

/-- All conditions hold, for the bits `d` and the values `x` of the operators. -/
def allHold (D : ℕ) (tests : List Factors.Test) (d x : ℕ) : Bool := tests.all (·.at_ (d + 2 ^ D * x))

/-- **The errors of the circuit are those of the table `C`.**  The kernel finds what each error of the circuit flips, for every value of the parameters, puts in the numbers, and compares. -/
noncomputable def Asked.sameAs (A : Asked) (n : ℕ) (start : Start) (given : List (List Op)) (circuit : List Noisy) (Ps : List Product) (names : Terms) (L m α β den : ℕ) (C : LerProof.Circuit) : Bool :=
  ((A.table n start given circuit Ps).bind fun T => sharesOf T (A.bits.length + A.parts.length) names L m α β).elim false fun W =>
    C.detectors.length = A.bits.length && sameLaw (asCircuit den A.bits.length A.parts.length W) C

/-- **H-sum**: two ends for the probability that all conditions hold, in the final state of the circuit with its noise. -/
theorem Model.ends_within {M : Model} {data : Data} {resting : List ℕ} {n k : ℕ} {x : List Bool} {start : SignSums} {given : List (List Op)} {circuit : List Noisy}
    {Ps : List Product} {A : Asked} {names : Terms} {L m α β den : ℕ} {t : ℝ} {C : LerProof.Circuit} {tests : List Factors.Test} {low high : ℚ}
    (hM : M.IsNoiseOf data resting circuit) (same : A.sameAs n (start.at k x) given circuit Ps names L m α β den C = true)
    (known : ∀ c, steps given (clean circuit) = some c → A.known start c Ps = true) {V : Values} (hV : data.Fits V)
    (hn : names.Right (M.values V) t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) (within : Factors.Within C tests low high) :
    M.Ends resting n (start.at k x) given circuit V Ps (A.tells (allHold A.bits.length tests)) .ge (low : ℝ) ∧
      M.Ends resting n (start.at k x) given circuit V Ps (A.tells (allHold A.bits.length tests)) .le (high : ℝ) := by
  unfold Asked.sameAs at same
  cases table : A.table n (start.at k x) given circuit Ps with
  | none => simp [table] at same
  | some T =>
    cases shares : sharesOf T (A.bits.length + A.parts.length) names L m α β with
    | none => simp [table, shares] at same
    | some W =>
      simp only [table, shares, Option.bind_some, Option.elim_some, Bool.and_eq_true, decide_eq_true_eq] at same
      have e : ((asCircuit den A.bits.length A.parts.length W).expect fun d x => if allHold A.bits.length tests d x then 1 else 0) = LerProof.Factors.chance C tests := by
        rw [LerProof.Circuit.expect_same same.2, LerProof.Factors.chance, same.1]
        congr 1
        funext d x
        by_cases h : tests.all (·.at_ (d + 2 ^ A.bits.length * x)) = true
        · exact (if_pos h).trans (LerProof.ind_true h).symm
        · exact (if_neg h).trans (LerProof.ind_false h).symm
      have quiet := fun c hc => Asked.known_right table hc (known c hc)
      exact ⟨Model.told_certified hM table quiet shares hV hn h0 h1 unit (by rw [e]; exact Rat.cast_le.2 within.low),
        Model.told_certified hM table quiet shares hV hn h0 h1 unit (by rw [e]; exact Rat.cast_le.2 within.high)⟩

end LogicalQ.Noise
