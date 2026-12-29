import CatStates.Averages
import CatStates.WaysStrong
import CatStates.WaysWeak
import CatStates.WaysShor
/-!
# The logical error rate, for the three rules

From the numbers of the kernel to the assertion about the program: H-if at every decision, and H-minus where a decision was not read.
-/
set_option maxRecDepth 1000000
set_option linter.dupNamespace false
namespace LogicalQ.Noise.CatStates
open ScalerCore ScalerCore.Clifford
open LerProof (Factors.Test Factors.Within)

/-- Whether the two rounds differ does not change the circuit. -/
theorem weakWays.same : weakWays.way1 = weakWays.way0 := rfl
attribute [local irreducible] r₀ r₁ r₂ r₃ checks strongWays.way0 strongWays.way1 weakWays.way0 weakWays.way1 weakWays.way2 shorWays.way0 shorWays.way1 shorWays.way2 sums ending isWay isTableZ Counted.returnsOuts

/-- Conditions in another order -/
theorem Conditions.within_order {C : LerProof.Circuit} {T T' : List Factors.Test} {low high : ℚ} (h : Conditions.sameAll T T' = true) (w : Factors.Within C T low high) : Factors.Within C T' low high := by
  have e : LerProof.Factors.chance C T = LerProof.Factors.chance C T' := by
    unfold LerProof.Factors.chance
    congr 1; funext s l
    have : (T.all fun a => a.at_ (s + 2 ^ C.detectors.length * l)) = T'.all fun a => a.at_ (s + 2 ^ C.detectors.length * l) := by
      simp only [at_eq]; exact Conditions.sameAll_holds _ h
    rw [this]
  exact ⟨e ▸ w.low, e ▸ w.high⟩

/-- **H-if at every decision** for the probability of the event: `o` is what the program returns. -/
theorem rate {n : ℕ} {c : Counted n} {u : List LogicalQ.Cond} {P : Plan} (fine : P.fine n (sums 4) { recs := 7 } = true) (runs : c.Runs 7 (P.run (sums 4))) (three : 3 ≤ n) {o : Outs}
    (returns : c.returnsOuts 7 u = some o) {D : ℕ → Option ℕ} {x : Bool} {a b : ℕ} {qs : List (ℚ × ℚ)}
    (h : ∀ V, at_ a b V → ∀ ψ, (besideZ n x).start.Of n ψ → List.Forall₂ (fun (way : Straight × List (List Factors.Test × Bool)) (q : ℚ × ℚ) =>
      q.1 ≤ (Deciding.ends way.1).chance gates V (List.range n) n (besideZ n x).start ψ operators (fun r v => Plan.decided (sums 4) way.2 r = true ∧ fails D x (o.at r) v) ∧
        (Deciding.ends way.1).chance gates V (List.range n) n (besideZ n x).start ψ operators (fun r v => Plan.decided (sums 4) way.2 r = true ∧ fails D x (o.at r) v) ≤ q.2) P.paths qs) :
    c.Rate u (besideZ n x) (P.run (sums 4)) operators (fails D x) (at_ a b) .ge (fun _ => (((qs.map (·.1)).sum : ℚ) : ℝ)) ∧
      c.Rate u (besideZ n x) (P.run (sums 4)) operators (fails D x) (at_ a b) .le (fun _ => (((qs.map (·.2)).sum : ℚ) : ℝ)) := by
  have small : ∀ P ∈ operators, ∀ a ∈ P, a.qubit < (besideZ n x).qubits := by
    have : ∀ P ∈ operators, ∀ a ∈ P, a.qubit < 3 := by decide
    exact fun P hP q hq => (this P hP q hq).trans_le three
  have both := fun V (hV : at_ a b V) ψ (hψ : (besideZ n x).start.Of n ψ) => Plan.chance_ends (S := besideZ n x) (P := P) (V := V) (ψ := ψ) fine small (φ := fun r v => fails D x (o.at r) v) (h V hV ψ hψ)
  have is : c.returns 7 u = some o.at := by rw [Counted.returns_outs, returns]; rfl
  exact ⟨⟨rfl, rfl, runs, o.at, is, fun V _ hV ψ hψ => (both V hV ψ hψ).1⟩, ⟨rfl, rfl, runs, o.at, is, fun V _ hV ψ hψ => (both V hV ψ hψ).2⟩⟩

variable {D : ℕ → Option ℕ} (hD : Answers D) (x : Bool) {a b : ℕ} (hb : 0 < b) {low₀ high₀ low₁ high₁ low₂ high₂ low₃ high₃ : ℚ}
include hD hb

/-- **The strong rule** -/
theorem strong_rate {C₀ C₁ : LerProof.Circuit} (t₀ : isTableZ 3 79 strongWays.way0 a b C₀ = true) (t₁ : isTableZ 2 79 strongWays.way1 a b C₁ = true)
    (w₀ : Factors.Within C₀ strongWays.tests0 low₀ high₀) (w₁ : Factors.Within C₁ strongWays.tests1 low₁ high₁) :
    (Counted.seq Checked.AdaptiveStrong.counted (.run (Checked.Checks.on 79))).Rate (returned Checked.AdaptiveStrong.u 144) (besideZ 79 x) (((strong usual).followed checks).run (sums 4)) operators (fails D x) (at_ a b) .ge (fun _ => ((low₀ + low₁ : ℚ) : ℝ)) ∧
      (Counted.seq Checked.AdaptiveStrong.counted (.run (Checked.Checks.on 79))).Rate (returned Checked.AdaptiveStrong.u 144) (besideZ 79 x) (((strong usual).followed checks).run (sums 4)) operators (fails D x) (at_ a b) .le (fun _ => ((high₀ + high₁ : ℚ) : ℝ)) := by
  obtain ⟨o, ho, h⟩ := Option.any_eq_true _ _ |>.1 strongWays.returns
  rw [Bool.and_eq_true] at h
  have := rate (x := x) (D := D) (a := a) (b := b) (qs := [(low₀, high₀), (low₁, high₁)]) fine_strong strongWays.runs (by decide) ho fun V hV ψ hψ => by
    rw [strongWays.paths]
    exact .cons (way_ends hD (by decide) hb (by decide) strongWays.checked0 t₀ h.1 w₀ hV hψ) (.cons (way_ends hD (by decide) hb (by decide) strongWays.checked1 t₁ h.2 w₁ hV hψ) .nil)
  simpa using this

/-- **The weak rule**: `w₀ − w₁` is what remains if the two rounds differ. -/
theorem weak_rate {C₀ C₂ : LerProof.Circuit} (t₀ : isTableZ 2 55 weakWays.way0 a b C₀ = true) (t₂ : isTableZ 1 55 weakWays.way2 a b C₂ = true)
    (w₀ : Factors.Within C₀ weakWays.tests0' low₀ high₀) (w₁ : Factors.Within C₀ weakWays.both0 low₁ high₁) (w₂ : Factors.Within C₀ weakWays.tests1 low₂ high₂) (w₃ : Factors.Within C₂ weakWays.tests2 low₃ high₃) :
    (Counted.seq Checked.AdaptiveWeak.counted (.run (Checked.Checks.on 55))).Rate (returned Checked.AdaptiveWeak.u 96) (besideZ 55 x) (((weak usual).followed checks).run (sums 4)) operators (fails D x) (at_ a b) .ge (fun _ => ((low₀ - high₁ + low₂ + low₃ : ℚ) : ℝ)) ∧
      (Counted.seq Checked.AdaptiveWeak.counted (.run (Checked.Checks.on 55))).Rate (returned Checked.AdaptiveWeak.u 96) (besideZ 55 x) (((weak usual).followed checks).run (sums 4)) operators (fails D x) (at_ a b) .le (fun _ => ((high₀ - low₁ + high₂ + high₃ : ℚ) : ℝ)) := by
  obtain ⟨o, ho, h⟩ := Option.any_eq_true _ _ |>.1 weakWays.returns
  rw [Bool.and_eq_true, Bool.and_eq_true] at h
  have minus : Factors.Within C₀ weakWays.tests0 (low₀ - high₁) (high₀ - low₁) := w₀.minus (Conditions.within_order weakWays.order0 w₁)
  have := rate (x := x) (D := D) (a := a) (b := b) (qs := [(low₀ - high₁, high₀ - low₁), (low₂, high₂), (low₃, high₃)]) fine_weak weakWays.runs (by decide) ho fun V hV ψ hψ => by
    rw [weakWays.paths]
    exact .cons (way_ends hD (by decide) hb (by decide) weakWays.checked0 t₀ h.1.1 minus hV hψ) (.cons (way_ends hD (by decide) hb (by decide) weakWays.checked1 (weakWays.same ▸ t₀) h.1.2 w₂ hV hψ)
      (.cons (way_ends hD (by decide) hb (by decide) weakWays.checked2 t₂ h.2 w₃ hV hψ) .nil))
  simpa [add_assoc] using this

/-- **Shor's rule**: `w₀ − w₁` is what remains if rounds 2 and 3 differ. -/
theorem shor_rate {C₀ C₁ C₂ : LerProof.Circuit} (t₀ : isTableZ 4 103 shorWays.way0 a b C₀ = true) (t₁ : isTableZ 3 103 shorWays.way1 a b C₁ = true) (t₂ : isTableZ 2 103 shorWays.way2 a b C₂ = true)
    (w₀ : Factors.Within C₀ shorWays.tests0' low₀ high₀) (w₁ : Factors.Within C₀ shorWays.both0 low₁ high₁) (w₂ : Factors.Within C₁ shorWays.tests1 low₂ high₂) (w₃ : Factors.Within C₂ shorWays.tests2 low₃ high₃) :
    (Counted.seq Checked.Shor.counted (.run (Checked.Checks.on 103))).Rate (returned Checked.Shor.u 192) (besideZ 103 x) (((shor usual).followed checks).run (sums 4)) operators (fails D x) (at_ a b) .ge (fun _ => ((low₀ - high₁ + low₂ + low₃ : ℚ) : ℝ)) ∧
      (Counted.seq Checked.Shor.counted (.run (Checked.Checks.on 103))).Rate (returned Checked.Shor.u 192) (besideZ 103 x) (((shor usual).followed checks).run (sums 4)) operators (fails D x) (at_ a b) .le (fun _ => ((high₀ - low₁ + high₂ + high₃ : ℚ) : ℝ)) := by
  obtain ⟨o, ho, h⟩ := Option.any_eq_true _ _ |>.1 shorWays.returns
  rw [Bool.and_eq_true, Bool.and_eq_true] at h
  have minus : Factors.Within C₀ shorWays.tests0 (low₀ - high₁) (high₀ - low₁) := w₀.minus (Conditions.within_order shorWays.order0 w₁)
  have := rate (x := x) (D := D) (a := a) (b := b) (qs := [(low₀ - high₁, high₀ - low₁), (low₂, high₂), (low₃, high₃)]) fine_shor shorWays.runs (by decide) ho fun V hV ψ hψ => by
    rw [shorWays.paths]
    exact .cons (way_ends hD (by decide) hb (by decide) shorWays.checked0 t₀ h.1.1 minus hV hψ) (.cons (way_ends hD (by decide) hb (by decide) shorWays.checked1 t₁ h.1.2 w₂ hV hψ)
      (.cons (way_ends hD (by decide) hb (by decide) shorWays.checked2 t₂ h.2 w₃ hV hψ) .nil))
  simpa [add_assoc] using this
end LogicalQ.Noise.CatStates
