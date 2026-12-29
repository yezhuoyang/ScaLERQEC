import LogicalQ.Decisions
/-!
# Where a probability is equal to `p`

The probability of an event is a polynomial in the rates of the errors, so it is continuous.  If it is smaller than `p` at one end of an interval and larger at the other
end, then it is equal to `p` somewhere between them.  It says nothing about how often.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerCore ScalerCore.Clifford Set

theorem continuous_sum {A X : Type*} [TopologicalSpace X] {S : Set X} (l : List A) (f : A → X → ℝ) (h : ∀ a ∈ l, ContinuousOn (f a) S) :
    ContinuousOn (fun x => (l.map fun a => f a x).sum) S := by
  induction l with
  | nil => simpa using continuousOn_const
  | cons a l ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    simpa only [List.map_cons, List.sum_cons] using h.1.add (ih h.2)

theorem weight_continuous {V : ℝ → Values} {S : Set ℝ} {T : List Fault} (h : ∀ r ∈ T, ∀ x ∈ r.sets, ContinuousOn (fun p => x.2.at (V p)) S) (v : ℕ) :
    ContinuousOn (fun p => weight (T.map (Fault.row (V p))) v) S := by
  induction T generalizing v with
  | nil => exact continuousOn_const
  | cons r T ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    simp only [List.map_cons, weight, Fault.row, List.map_map, Function.comp_def]
    exact ((continuousOn_const.sub (continuous_sum _ (fun (x : ℕ × Rate) p => x.2.at (V p)) h.1)).mul (ih h.2 v)).add
      (continuous_sum _ (fun (x : ℕ × Rate) p => x.2.at (V p) * weight (T.map (Fault.row (V p))) (v ^^^ x.1)) fun x hx => (h.1 x hx).mul (ih h.2 _))

/-- **The probability of an event is continuous in `p`**, where the rates are, and where they are probabilities. -/
theorem Model.chance_continuous {M : Model} {data : Data} {resting : List ℕ} {n : ℕ} {start : Start} {a : Straight}
    {Ps : List Product} {A : Asked} {T : List Fault} (hM : M.IsNoiseOf data resting a.circuit) (table : A.table n start a.given a.circuit Ps = some T)
    (quiet : A.Quiet n start a.does Ps) (small : ∀ r ∈ T, ∀ x ∈ r.sets, x.1 < 2 ^ (A.bits.length + A.parts.length))
    (φ : ℕ → ℕ → Bool) {V : ℝ → Values} {S : Set ℝ} (hV : ∀ p ∈ S, data.Fits (V p)) (fine : ∀ p ∈ S, ∀ r ∈ T, r.Fine (M.values (V p)))
    (rates : ∀ r ∈ T, ∀ x ∈ r.sets, ContinuousOn (fun p => x.2.at (M.values (V p))) S) {ψ : Clifford.State} (hψ : start.Of n ψ) (results : List Bool) :
    ContinuousOn (fun p => M.chance resting n start a.does a.circuit (V p) Ps ψ results (A.tells φ)) S := by
  have value : ∀ p ∈ S, M.chance resting n start a.does a.circuit (V p) Ps ψ results (A.tells φ) = ∑ v ∈ Finset.range (2 ^ (A.bits.length + A.parts.length)),
      if A.reads φ v then weight (T.map (Fault.row (M.values (V p)))) v else 0 := fun p hp => by
    obtain ⟨c, hc, -, h⟩ := Model.ends_told (s := .eq) hM table (fun c hc => by obtain rfl := Option.some.inj (a.is.symm.trans hc); exact quiet) small φ (hV p hp) (fine p hp) rfl
    obtain rfl := Option.some.inj (a.is.symm.trans hc)
    exact h ψ hψ results
  refine ContinuousOn.congr (continuousOn_finset_sum _ fun v _ => ?_) value
  by_cases h : A.reads φ v = true
  · simp only [h, if_true]; exact weight_continuous rates v
  · simp only [h]; exact continuousOn_const

/-- **A crossing**: `f p₁ < p₁` and `p₂ < f p₂`, and `f` is continuous between them.  Then there is a `p*` between them with `f p* = p*`. -/
theorem crossing {f : ℝ → ℝ} {p₁ p₂ : ℝ} (h : p₁ ≤ p₂) (hf : ContinuousOn f (Icc p₁ p₂)) (below : f p₁ < p₁) (above : p₂ < f p₂) : ∃ p ∈ Icc p₁ p₂, f p = p := by
  obtain ⟨p, hp, h0⟩ := intermediate_value_Icc h (hf.sub continuousOn_id) (show (0 : ℝ) ∈ Icc (f p₁ - p₁) (f p₂ - p₂) from ⟨by linarith, by linarith⟩)
  exact ⟨p, hp, by simpa [sub_eq_zero] using h0⟩

end LogicalQ.Noise
