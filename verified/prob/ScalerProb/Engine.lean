import ScalerProb.Circuit
import ScalerProb.EventSampler
import ScalerProb.Window

/-!
# From quantum mechanics to the printed code

Here the chain is closed:

* `circuit_law`: the fault table of a noisy circuit has the law that quantum mechanics predicts.
* `Sampler.noise_eq`, `LongSampler.noise_eq`, `EventSampler.noise_eq`: the tables of a sampler have the law of the fault table.
* `run_code_law`, `LongSampler.run_code_law`: the printed code has the law of these tables, up to a small error.

One step is left. `circuit_law` numbers the outputs of the circuit without gaps, but in a row of the sampler the observables begin
at a whole byte (`Layout`). So output `j` of the circuit is bit `place j` of a row.
-/

namespace ScalerProb

open Finset ProbabilityTheory ScalerCore ScalerCore.Clifford
open scoped ENNReal NNReal

variable {β β' : Type*} {C G K D D' : ℕ}

/-! ### Outputs in a row -/

/-- What a fault table for the bits of a row says about the outputs. -/
def FaultTable.at (T : FaultTable C G β) (place : β' → β) : FaultTable C G β' :=
  ⟨T.rate, T.group, fun c j => T.flips c (place j)⟩

theorem conv_at (P Q : PMF (β → Bool)) (place : β' → β) :
    (conv P Q).map (fun x j => x (place j)) = conv (P.map fun x j => x (place j)) (Q.map fun x j => x (place j)) := by
  simp only [conv, PMF.map_bind, PMF.bind_map, PMF.map_comp]; rfl

theorem noise_at {ι : Type*} [Fintype ι] (p : ι → PMF Bool) (flips : ι → β → Bool) (place : β' → β) :
    (noise p flips).map (fun x j => x (place j)) = noise p fun c j => flips c (place j) := by
  simp only [noise, PMF.map_comp]; rfl

theorem FaultTable.shot_at (T : FaultTable C G β) (coin : Fin K → β → Bool) (constant : β → Bool) (place : β' → β) :
    (T.shot coin constant).map (fun x j => x (place j)) =
      (T.at place).shot (fun k j => coin k (place j)) fun j => constant (place j) := by
  have h : T.groupLaw.map (fun x j => x (place j)) = (T.at place).groupLaw := by
    simp only [FaultTable.groupLaw, PMF.map_comp]; rfl
  simp only [FaultTable.shot, FaultTable.law, conv_at, coins, noise_at, h, PMF.pure_map]; rfl

/-- **A fault table for the bits of a row describes a noisy circuit**, relative to the reference sample `o`. This is what
`circuit_law` proves about the table `T.at place`. (`μ` is the law of the faults that happen, see `quantum`.) -/
def Describes (T : FaultTable C G (Fin D')) (coin : Fin K → Fin D' → Bool) (constant : Fin D' → Bool) (place : Fin D → Fin D')
    (o : ℕ → Bool) (n : ℕ) (c : List Op) (μ : PMF (Fin (faults c) → Bool)) : Prop :=
  ∀ y, quantum n D c μ y =
    ((T.at place).shot (fun k j => coin k (place j)) (fun j => constant (place j)) fun j => y j ^^ o j).toReal

/-- The outputs of a shot: the bits of its row in their places, relative to the reference sample `o`. -/
def outputsOf (place : Fin D → Fin D') (o : ℕ → Bool) (row : Fin D' → Bool) (j : Fin D) : Bool := row (place j) ^^ o j

section Final

variable {T : FaultTable C G (Fin D')} {coin : Fin K → Fin D' → Bool} {constant : Fin D' → Bool} {place : Fin D → Fin D'}
  {o : ℕ → Bool} {n : ℕ} {c : List Op} {μ : PMF (Fin (faults c) → Bool)} {Q : PMF (Fin D → Bool)}

theorem Describes.prob (h : Describes T coin constant place o n c μ) (y : Fin D → Bool) :
    ((T.shot coin constant).map (outputsOf place o) y).toReal = quantum n D c μ y := by
  rw [show outputsOf place o = (fun (x : Fin D → Bool) j => x j ^^ o j) ∘ fun x j => x (place j) from rfl, ← PMF.map_comp,
    T.shot_at, h, PMF.map_apply, tsum_eq_single fun j => y j ^^ o j]
  · simp
  · exact fun x hx => if_neg fun h => hx (by rw [h]; simp)

/-- The probabilities that quantum mechanics predicts are those of a law `Q`: they add up to 1. -/
theorem Describes.exists_law (h : Describes T coin constant place o n c μ) :
    ∃ Q : PMF (Fin D → Bool), ∀ y, (Q y).toReal = quantum n D c μ y := ⟨_, h.prob⟩

theorem Describes.law (h : Describes T coin constant place o n c μ) (hQ : ∀ y, (Q y).toReal = quantum n D c μ y) :
    (T.shot coin constant).map (outputsOf place o) = Q :=
  PMF.ext fun y => (ENNReal.toReal_eq_toReal_iff' (PMF.apply_ne_top _ _) (PMF.apply_ne_top _ _)).1 ((h.prob y).trans (hQ y).symm)

theorem Describes.run_law (h : Describes T coin constant place o n c μ) (hQ : ∀ y, (Q y).toReal = quantum n D c μ y) (N B : ℕ) :
    (indep fun _ : Fin N => indep fun _ : Fin B => T.shot coin constant).map (fun rows k i => outputsOf place o (rows k i)) =
      indep fun _ => indep fun _ => Q := by
  rw [indep_map (fun _ : Fin N => indep fun _ : Fin B => T.shot coin constant) fun _ rows i => outputsOf place o (rows i),
    indep_map (fun _ : Fin B => T.shot coin constant) fun _ => outputsOf place o, h.law hQ]

/-! ### The main theorems -/

/-- **From quantum mechanics to the C code.** Quantum mechanics predicts the law `Q` for the outputs of a noisy circuit, first the
detectors and then the observables. Let the fault table `T` describe the circuit (`circuit_law`), and let the stages `S` of
`Sampler` have the law of `T` (`Sampler.noise_eq`). The printed code computes `N` chunks of `2^m` rows, chunk `k` from the state
`st k` of its generator. Then for every set `A` of outputs of all shots, for example those in which a decoder fails more often
than so and so many times: the outputs in the rows are in `A` with a probability that exceeds the one for `N · 2^m` independent
runs of the noisy circuit by at most `δ + S.error N`. Here `δ` is what `A` can notice of the generator, see `run_code_law`.
(Apply this to the complement of `A` for a bound in the other direction.) -/
theorem Sampler.quantum_to_code (h : Describes T coin constant place o n c μ) (hQ : ∀ y, (Q y).toReal = quantum n D c μ y)
    {m words : ℕ} (S : Sampler m words) (stages : S.noise D' = T.shot coin constant)
    (hm : m ≤ 12) (hwords : words < 2 ^ 32) (hD : D' ≤ 64 * words) {M N : ℕ} (hM : (S.flips D').depth ≤ M)
    (s : Fin N → Memory) (stamp : ∀ k, ∀ v ∈ (s k).stamp, v.toNat ≤ (s k).epoch.toNat)
    (epoch : ∀ k, (s k).epoch.toNat + S.length * 2 ^ m < 2 ^ 64) (gen : PMF (Fin N → Array UInt64))
    (hgen : ∀ st ∈ gen.support, ∀ k, (st k).size = 4) (A : Set (Fin N → Fin (2 ^ m) → Fin D → Bool)) (δ : ℝ≥0∞)
    (good : (gen.map fun st k (i : Fin M) => (Model.Rng.ofArray (st k)).word i).toOuterMeasure
        ((fun w k i => outputsOf place o (S.pattern D' (w k) i)) ⁻¹' A) ≤
      (indep fun _ : Fin N => uniformWords M).toOuterMeasure ((fun w k i => outputsOf place o (S.pattern D' (w k) i)) ⁻¹' A) + δ) :
    (gen.map fun st k i => outputsOf place o (S.rows D' (s k) (st k) i)).toOuterMeasure A ≤
      (indep fun _ : Fin N => indep fun _ : Fin (2 ^ m) => Q).toOuterMeasure A + (δ + S.error N) := by
  have := run_code_law S hm hwords hD hM s stamp epoch gen hgen ((fun rows k i => outputsOf place o (rows k i)) ⁻¹' A) δ good
  rwa [← PMF.toOuterMeasure_map_apply, ← PMF.toOuterMeasure_map_apply, PMF.map_comp, stages, h.run_law hQ] at this

/-- **From quantum mechanics to the C code, for long shots**, which the sampler fills through a window (`LongSampler`). -/
theorem LongSampler.quantum_to_code (h : Describes T coin constant place o n c μ) (hQ : ∀ y, (Q y).toReal = quantum n D c μ y)
    {m : ℕ} (L : LongSampler m) (steps : L.whole.noise D' = T.shot coin constant)
    (hm : m ≤ 12) (hwindow : L.width + L.tail < 2 ^ 32) (hD : D' ≤ 64 * (L.body + L.tail)) {M N : ℕ}
    (hM : (L.whole.flips D').depth ≤ M) (out : Fin N → Array UInt64) (hout : ∀ k, (out k).size = 2 ^ m * (L.body + L.tail))
    (gen : PMF (Fin N → Array UInt64)) (hgen : ∀ st ∈ gen.support, ∀ k, (st k).size = 4)
    (A : Set (Fin N → Fin (2 ^ m) → Fin D → Bool)) (δ : ℝ≥0∞)
    (good : (gen.map fun st k (i : Fin M) => (Model.Rng.ofArray (st k)).word i).toOuterMeasure
        ((fun w k i => outputsOf place o (L.whole.pattern D' (w k) i)) ⁻¹' A) ≤
      (indep fun _ : Fin N => uniformWords M).toOuterMeasure
        ((fun w k i => outputsOf place o (L.whole.pattern D' (w k) i)) ⁻¹' A) + δ) :
    (gen.map fun st k i => outputsOf place o (L.rows D' (out k) (st k) i)).toOuterMeasure A ≤
      (indep fun _ : Fin N => indep fun _ : Fin (2 ^ m) => Q).toOuterMeasure A + (δ + L.whole.error N) := by
  have := L.run_code_law hm hwindow hD hM out hout gen hgen ((fun rows k i => outputsOf place o (rows k i)) ⁻¹' A) δ good
  rwa [← PMF.toOuterMeasure_map_apply, ← PMF.toOuterMeasure_map_apply, PMF.map_comp, steps, h.run_law hQ] at this

/-- **From quantum mechanics to the strata.** `fails` says for which outputs a shot counts as a failure, for example if the
decoder does not find the values of the observables from those of the detectors. Let the columns of `EventSampler` have the law of
the fault table (`EventSampler.noise_eq`). Then the logical error rate that quantum mechanics predicts is `Σ_n Pois(n; Λ) f_n`,
where `f_n` is the probability that a shot with `n` events fails. (`EventSampler.law_sample`, `.sample_code` and `.failAt_table`
say what the printed code returns for such shots, and `stratified_mean` and `importance_general` how to average.) -/
theorem EventSampler.quantum_to_strata (h : Describes T coin constant place o n c μ) (hQ : ∀ y, (Q y).toReal = quantum n D c μ y)
    {words : ℕ} (e : EventSampler words) (columns : e.noise D' = T.shot coin constant) (fails : (Fin D → Bool) → Bool) :
    Q.map fails true = ∑' n, poissonPMF e.mean n *
      failAt e.columnLaw (fun l => (e.shot D' l).map fun row => fails (outputsOf place o row)) n := by
  rw [← failureRate_eq_tsum, e.failureRate_eq fun row => fails (outputsOf place o row), columns, ← h.law hQ, PMF.map_comp]; rfl

end Final

/-- **The constructor of `EventSampler`.** It keeps the columns of the fault table, with their groups. So the noise model of the
sampler is the law of the fault table. The coins in `background_` are a basis, as in `Sampler.noise_eq`. -/
theorem EventSampler.noise_eq {words : ℕ} (e : EventSampler words) (T : FaultTable C e.groups (Fin D)) (coin : Fin K → Fin D → Bool)
    (constant : Fin D → Bool) (total : ∀ g s, (g = 0 → s ≠ fun _ => false) → (e.table D).total g s = T.total g s)
    (span : (∀ p, ∃ x : Fin K → Bool, e.background.coin D p = fun j => xorAll fun k => x k && coin k j) ∧
      ∀ k, ∃ x : (t : Fin e.background.coins.length) × Fin (e.background.coins.get t).table.k → Bool,
        coin k = fun j => xorAll fun p => x p && e.background.coin D p j)
    (const : ∀ j : Fin D, Model.bit words e.background.constant 0 j = constant j) : e.noise D = T.shot coin constant := by
  have columns : (e.table D).law = T.law := by
    rw [FaultTable.law, FaultTable.law, FaultTable.groupLaw_congr _ _ fun g hg s => total g s fun h => absurd h hg]
    exact congrArg (conv · _) (noise_merge _ _ _ _ fun s hs => by
      rw [FaultTable.sum_rateOf, FaultTable.sum_rateOf]; exact total 0 s fun _ => hs)
  rw [EventSampler.noise, columns, e.background.noise_eq, coins_span _ _ span.1 span.2, funext const]; rfl

end ScalerProb
