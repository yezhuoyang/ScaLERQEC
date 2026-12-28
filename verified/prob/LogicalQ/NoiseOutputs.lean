import LogicalQ.NoiseFits
import ScalerProb.Circuit
/-!
# From the noise of a model to detectors and observables

`Model.IsNoiseOf` is about errors between operations.  `ScalerProb.circuit_law` is about the results of a circuit with such errors, as quantum
mechanics predicts them, and about the fault table that is sampled.  This page puts them together: the outputs have the law that the rules of the
model give (`Model.outputs_right`), and the fault table has it as well (`Model.table_outputs`).

`ScalerProb` writes a circuit as a list `c` of operations with one fault for every error that can happen.  `bit f` is the error of the fault with the
number `f`, and `effect b` are the outputs that the error `b` flips alone.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb ScalerCore.Clifford
open scoped ENNReal NNReal

/-- The outputs that all errors flip together: the parity of what each error flips alone.  `all` are the errors that count. -/
def flipped {D : ℕ} (all : Finset Bit) (effect : Bit → Fin D → Bool) (E : Errors) (i : Fin D) : Bool :=
  decide (∑ b ∈ all, (if effect b i then E b else 0) = 1)

/-- The errors of the faults that happen.  Two equal errors are none. -/
def joined {F : ℕ} (bit : Fin F → Bit) (x : Fin F → Bool) : Errors := ∑ f, if x f then Pi.single (bit f) 1 else 0

theorem xorAll_eq {ι : Type*} [Fintype ι] (f : ι → Bool) : xorAll f = decide (∑ i, (if f i then (1 : ZMod 2) else 0) = 1) := by
  classical
  rw [xorAll, Finset.sum_boole]
  exact decide_eq_decide.2 (ZMod.natCast_eq_one_iff_odd).symm

/-- What the faults flip depends only on their errors. -/
theorem flipped_joined {D F : ℕ} {bit : Fin F → Bit} {effect : Bit → Fin D → Bool} {all : Finset Bit} (hall : ∀ f, bit f ∈ all) (x : Fin F → Bool) :
    (fun i => xorAll fun f => x f && effect (bit f) i) = flipped all effect (joined bit x) := by
  funext i
  rw [xorAll_eq, flipped]
  congr 2
  have h : ∀ b, (if effect b i then joined bit x b else 0) = ∑ f, if bit f = b then (if (x f && effect (bit f) i) = true then (1 : ZMod 2) else 0) else 0 := fun b => by
    by_cases he : effect b i = true
    · rw [if_pos he, joined, Finset.sum_apply]
      refine Finset.sum_congr rfl fun f _ => ?_
      by_cases hb : bit f = b
      · subst hb; by_cases hx : x f = true <;> simp [hx, he]
      · by_cases hx : x f = true <;> simp [hx, hb, Ne.symm hb]
    · rw [if_neg he]
      refine (Finset.sum_eq_zero fun f _ => ?_).symm
      by_cases hb : bit f = b
      · subst hb; simp [he]
      · simp [hb]
  simp only [h]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun f _ => by rw [Finset.sum_ite_eq]; simp [hall f]

/-! ## Channels are sources of errors -/

theorem indep_comp {α ι κ : Type*} [Fintype ι] [Fintype κ] (e : ι ≃ κ) (P : κ → PMF α) : (indep fun i => P (e i)).map (fun x k => x (e.symm k)) = indep P := by
  classical
  ext y
  rw [PMF.map_apply, tsum_eq_single fun i => y (e i)]
  · rw [if_pos (by funext k; simp), indep_apply, indep_apply]
    exact e.prod_comp fun k => P k (y k)
  · intro x hx
    refine if_neg fun h => hx ?_
    funext i
    rw [h]; simp

/-- If every channel of `ScalerProb` has the law of one source, then all faults together have the law of all sources. -/
theorem faults_law {J κ : Type*} [Fintype J] [Fintype κ] {F n : ℕ} (e : Fin F ≃ J × κ) (P : J → PMF (κ → Bool)) (bit : Fin F → Bit) (Q : Fin n → PMF Errors)
    (at_ : J ≃ Fin n) (h : ∀ j, (P j).map (fun x => ∑ k, if x k then Pi.single (bit (e.symm (j, k))) 1 else 0) = Q (at_ j)) :
    (faultLaw e P).map (joined bit) = (indep Q).map fun f => ∑ i, f i := by
  rw [faultLaw, PMF.map_comp, ← indep_comp at_ Q, PMF.map_comp]
  simp only [← h]
  rw [← indep_map P fun j x => ∑ k, if x k then Pi.single (bit (e.symm (j, k))) 1 else 0, PMF.map_comp]
  congr 1
  funext x
  simp only [Function.comp_apply, joined]
  rw [← e.symm.sum_comp, Fintype.sum_prod_type, ← at_.symm.sum_comp]
  simp

/-! ## The outputs -/

section Outputs
variable {M : Model} {T : Data} {V : Values} {resting : List ℕ} {circuit : List Noisy} (h : M.IsNoiseOf T resting circuit) (hT : T.Fits V)
variable {J κ : Type*} [Fintype J] [Fintype κ] {c : List Op} {e : Fin (faults c) ≃ J × κ} {P : J → PMF (κ → Bool)} {bit : Fin (faults c) → Bit}
variable {at_ : J ≃ Fin (Noise.sources circuit).length}
  (hP : ∀ j, (P j).map (fun x => ∑ k, if x k then Pi.single (bit (e.symm (j, k))) 1 else 0) = (Noise.sources circuit)[at_ j].law (M.values V))
variable {D : ℕ} {effect : Bit → Fin D → Bool} (he : ∀ f (i : Fin D), symptoms c f i = effect (bit f) i) {all : Finset Bit} (hall : ∀ f, bit f ∈ all)
include h hT hP he hall

/-- What the faults flip has the law of the model. -/
theorem Model.faults_right (results) : (faultLaw e P).map (fun x (i : Fin D) => xorAll fun f => x f && symptoms c f i) =
    (M.noise V (Placed.sites (placed resting (clean circuit))) results).map fun f => flipped all effect (Placed.all _ f) := by
  have h1 := (h.2 V hT).2 results
  have h2 := faults_law e P bit (fun i => (Noise.sources circuit)[i].law (M.values V)) at_ hP
  have h4 : (fun (x : Fin (faults c) → Bool) (i : Fin D) => xorAll fun f => x f && symptoms c f i) = flipped all effect ∘ joined bit := by
    funext x
    simp only [he]
    exact flipped_joined hall x
  rw [h4, ← PMF.map_comp, h2]
  have h3 := congrArg (PMF.map (flipped all effect)) h1
  rw [PMF.map_comp] at h3
  exact h3

/-- **Quantum mechanics of a circuit with the noise of a model.**  The outputs of the circuit are the XOR of three independent parts: what the errors
flip that the rules of the model say, the coins of the certificate, and the outputs `o` of a run without noise. -/
theorem Model.outputs_right {cert : Certificate} (hc : check cert = none) (hi : ideal c = circuitOf cert) {n : ℕ} (hn : ∀ op ∈ c, op.physical n)
    {o : ℕ → Bool} (ho : Possible n (ideal c) o) (results) (y : Fin D → Bool) :
    quantum n D c (faultLaw e P) y = (conv
      ((M.noise V (Placed.sites (placed resting (clean circuit))) results).map fun f => flipped all effect (Placed.all _ f))
      (conv (coins (gaugeCoins cert D)) (PMF.pure fun i : Fin D => o i)) y).toReal := by
  rw [noisy_law hc hi hn ho, Model.faults_right h hT hP he hall results]
end Outputs

/-- **The fault table of a circuit with the noise of a model.**  If `F` is what the compiler makes of the channels, then its columns, coins and constant
flips have the law of the errors that the rules of the model say. -/
theorem Model.table_outputs {M : Model} {T : Data} {V : Values} {resting : List ℕ} {circuit : List Noisy} (h : M.IsNoiseOf T resting circuit) (hT : T.Fits V)
    {ι κ ν : Type*} [Fintype ι] [Fintype κ] [Fintype ν] {C G D : ℕ} {c : List Op} {e : Fin (faults c) ≃ (ι ⊕ Fin G) × κ} {P : ι ⊕ Fin G → PMF (κ → Bool)}
    {bit : Fin (faults c) → Bit} {at_ : ι ⊕ Fin G ≃ Fin (Noise.sources circuit).length}
    (hP : ∀ j, (P j).map (fun x => ∑ k, if x k then Pi.single (bit (e.symm (j, k))) 1 else 0) = (Noise.sources circuit)[at_ j].law (M.values V))
    {effect : Bit → Fin D → Bool} (he : ∀ f (i : Fin D), symptoms c f i = effect (bit f) i) {all : Finset Bit} (hall : ∀ f, bit f ∈ all)
    {F : FaultTable C G (Fin D)} {rate : ι → (Fin D → Bool) → ℝ≥0} {coin : ι → ν → Fin D → Bool} {always : ι ⊕ Fin G → Fin D → Bool}
    (compiled : Compiled e P (fun f i => symptoms c f i) F rate coin always) (results) :
    conv F.law (conv (coins fun a : ι × ν => coin a.1 a.2) (PMF.pure fun i => xorAll fun j => always j i)) =
      (M.noise V (Placed.sites (placed resting (clean circuit))) results).map fun f => flipped all effect (Placed.all _ f) := by
  rw [← channels_law compiled, Model.faults_right h hT hP he hall results]

/-! ## `uniform` in Stim

Stim has no instruction for a Pauli error that comes together with a wrong result.  So a circuit measures one more qubit, which was reset to 0, together
with the others, and an X on it makes the result wrong.  Then each pair of an operator and a right or wrong result is an error of its own. -/

/-- **These errors can be independent.**  On `n` qubits there are `2 * 4 ^ n` pairs, and `uniform(p)` gives each of them the probability
`p / (2 * 4 ^ n)`; one of them is that nothing happens.  Independent errors, one for each pair, with the probability `q = (1 - (1 - p) ^ (1 / 4 ^ n)) / 2`
have the same law.  (A pair is a list of bits: X and Z of every qubit, and whether the result is wrong.) -/
theorem uniform_spread {n : ℕ} {p : ℝ} (h0 : 0 ≤ p) (h1 : p < 1) (P : PMF (Fin (2 * n + 1) → Bool))
    (hP : ∀ x, x ≠ (fun _ => false) → (P x).toReal = p / (2 * 4 ^ n)) {q : ℝ≥0} (hq : (q : ℝ) = (1 - (1 - p) ^ ((1 : ℝ) / 4 ^ n)) / 2) (hq1 : q ≤ 1) :
    noise (fun _ : Fin (2 * n + 1) → Bool => PMF.bernoulli q hq1) (fun b i => b i) = P := by
  have h2 : 1 - 2 * (q : ℝ) = (1 - p) ^ ((1 : ℝ) / 4 ^ n) := by rw [hq]; ring
  have h3 : 0 < 1 - p := by linarith
  have h4 : (2 : ℝ) ^ Fintype.card (Fin (2 * n + 1)) = 2 * 4 ^ n := by
    rw [Fintype.card_fin, pow_succ, pow_mul]; norm_num; ring
  have h5 : 0 ≤ -Real.log (1 - p) / (2 * 4 ^ n) :=
    div_nonneg (neg_nonneg.2 (Real.log_nonpos h3.le (by linarith))) (by positivity)
  obtain ⟨rate, hr⟩ : ∃ rate : ℝ≥0, (rate : ℝ) = -Real.log (1 - p) / (2 * 4 ^ n) := ⟨⟨_, h5⟩, rfl⟩
  have h6 : (rate : ℝ) = -Real.log (1 - 2 * (q : ℝ)) / 2 := by
    rw [h2, Real.log_rpow h3, hr]; field_simp
  have h7 : (0 : ℝ) < 1 - 2 * q := by rw [h2]; exact Real.rpow_pos_of_pos h3 _
  have h8 : flipProb rate = q := NNReal.eq (flipProb_of_rate (by linarith) h6)
  have h9 : flipLaw rate = PMF.bernoulli q hq1 := by unfold flipLaw; simp only [h8]
  rw [← h9]
  refine depolarizing (e := p / (2 * 4 ^ n)) ?_ P hP rate ?_
  · rw [h4, mul_div_cancel₀ _ (by positivity)]; exact h1
  · rw [h4, mul_div_cancel₀ _ (by positivity), hr]

end LogicalQ.Noise
