import LerProof.EveryLightest
/-!
# A memory of the rotated surface code: one bound for every distance, at each strength of the noise

`memory_matching` and `memory_matching_small` have their constants for `p₀ = 1 / 1000` and `p₀ = 1 / 10000`. Here `p₀` is any number,
and the constants are those that fit to it: `Memory.Gains x μ p₀ K` are a few inequalities between fractions, which the kernel checks at
once.  Each step of the distance gains the factor `μ`, which grows with `1 / p₀`: it is 1.12 at 1/580, 2.41 at 1/1000, 4.05 at 1/2000 and
10.59 at 1/10000.  `memory_matching_at` is about the program `matching`, for all sizes for which its numbers have 32 bits, and
`memory_lightest_at` about every decoder that answers with a lightest set of edges, for all sizes.
-/
namespace LerProof
open DecoderProof

/-- The two inequalities of `Closes` with the prices of a memory with the noise SD6. -/
abbrev Memory.Gains (x μ p₀ K : Rat) : Prop := Closes x μ p₀ (99 / 15) (95 / 15 * μ + 132 / 15 + 91 / 15 * μ⁻¹) K

/-- **For every odd distance and every number of rounds**, for errors of strength `p ≤ p₀`: see `net_bad`. -/
theorem Memory.net_bad_at (d r k : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (hk : 2 * k ≤ d + 1) {x μ p₀ K : Rat} (H : Memory.Gains x μ p₀ K)
    {p : Rat} (p₁ : 0 ≤ p) (p₂ : p ≤ p₀) {Pr : (Choice → Prop) → Rat} (cover : ∀ (𝓕 : List (List Nat)) {A : Choice → Prop},
      (∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) → Pr A ≤ rsum 𝓕 (wgt fun i => p * price d r i)) :
    Pr ((net d r).Bad 0) ≤ (r + 1) * ((d + 1) / 2) * K * (p / p₀) ^ k / μ ^ d := by
  have μ₀ := H.μ_pos
  have := every_gap (net_ok odd (by omega)) (spaced d r odd hd (Rat.mul_inv_cancel _ (Rat.ne_of_gt μ₀)) (Rat.le_of_lt μ₀)
    (Rat.le_of_lt (Rat.inv_pos.2 μ₀))) H (by omega) hk p₁ p₂ cover
  have W : (((r + 1) * (d / 2 + 1) : Nat) : Rat) = (r + 1) * ((d + 1) / 2) := by
    obtain ⟨h, rfl⟩ : ∃ h, d = 2 * h + 1 := ⟨d / 2, by omega⟩
    rw [show (2 * h + 1) / 2 = h by omega]
    simp only [Rat.natCast_add, Rat.natCast_mul, Rat.natCast_ofNat]; grind
  rwa [W] at this

/-- **A memory of the rotated surface code with the noise SD6, decoded by `matching`**, for every odd distance `d ≥ 3` and every
number of rounds `r ≥ 1` that fit into the memory of the program, and for every `p = a / b ≤ p₀`.  The answer is another value than
the flip of `Z̄` with probability at most `(r + 1) (d + 1) / 2 · K (p / p₀) ^ k / μ ^ d`, where `2 k ≤ d + 1`. -/
theorem memory_matching_at {x μ p₀ K : Rat} (H : Memory.Gains x μ p₀ K) (d r a b k long : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r)
    (hk : 2 * k ≤ d + 1) (pos : 0 < b) (small : a ≤ b) (low : (a : Rat) / b ≤ p₀)
    (fits : 39 * (r + 1) * (d * (d + 1)) + 3 * ((r + 1) * (d ^ 2 - 1)) + long + 11 < 2 ^ 30) (propose : Nat → List Nat) :
    Derives (matching (Memory.net d r).graph (Memory.net d r).n long propose)
      ((memory d r a b).withNoise (Memory.memory_proper odd (by omega) hr pos small))
      ((memory d r a b).withNoise (Memory.memory_proper odd (by omega) hr pos small)).otherAnswer .le
      ((r + 1) * ((d + 1) / 2) * K * (a / b / p₀) ^ k / μ ^ d) :=
  Memory.matching_end (w := fun _ => 1) (fun _ => show 2 * 1 < 4294967296 by decide) odd (by omega) hr pos small fits
    (Memory.net_bad_at d r k odd hd hk H (ratio_nonneg a b) low
      fun 𝓕 _ hA => (Memory.memory_coupling odd (by omega) hr pos small).cover 𝓕 hA) propose

/-- **The same for every decoder that answers with a lightest set of edges**, for every odd distance and every number of rounds: no program has
to fit into its memory here.  With `μ > 1` this end is as small as one likes for large distances, so the threshold of all these decoders is at least `p₀`. -/
theorem memory_lightest_at {x μ p₀ K : Rat} (H : Memory.Gains x μ p₀ K) (d r a b k : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r)
    (hk : 2 * k ≤ d + 1) (pos : 0 < b) (small : a ≤ b) (low : (a : Rat) / b ≤ p₀) {D : Nat → Option Nat}
    (hD : Memory.Lightest (Memory.net d r).graph D) :
    ((memory d r a b).expect fun s l => ind (D s ≠ some l)) ≤ (r + 1) * ((d + 1) / 2) * K * (a / b / p₀) ^ k / μ ^ d :=
  Memory.lightest_end (w := fun _ => 1) odd (by omega) hr pos small (Memory.net_bad_at d r k odd hd hk H (ratio_nonneg a b) low
    fun 𝓕 _ hA => (Memory.memory_coupling odd (by omega) hr pos small).cover 𝓕 hA) hD

/-- What one straight row of data qubits in one layer loses, for all rows and layers together. -/
theorem Memory.rows_lose (d r a b k : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r) (hk : d + 1 = 2 * k) (pos : 0 < b) (half : 2 * a ≤ b) :
    Loses (fun f => outcome (memory d r a b).den (fun s => f ((memory d r a b).seen s.m)) (memory d r a b).ops .none) (2 ^ (memory d r a b).detectors.length)
      ((1 - (1 - 2 * (choose d k * ((2 / 3 * (a / b)) ^ k * (1 - 2 / 3 * (a / b)) ^ (k - 1)))) ^ ((r + 1) * d)) / 2) := by
  obtain ⟨F, -, μ, nonneg, one, law⟩ := Memory.memory_shakes (r := r) odd hr pos half
  obtain ⟨p₀, p₁⟩ := Memory.rate_bounds pos half
  have chains := Loses.chains (q := Memory.rate a b) (by rw [Memory.rate_eq pos]; grind) (by rw [Memory.rate_eq pos]; grind) hk
    (css := Memory.chains d r) (Λ := 2 ^ (Memory.places d r).length) fun cs hcs => by
      obtain ⟨t, _, h⟩ := List.mem_flatMap.1 hcs
      obtain ⟨j, _, rfl⟩ := List.mem_map.1 h
      exact ⟨by rw [Memory.chain, List.length_map, List.length_range], Memory.chain_crosses (by omega) t j⟩
  rw [← Memory.layers_chains, Memory.chains_length, Memory.rate_eq pos] at chains
  have size : (memory d r a b).detectors.length = (Memory.places d r).length := List.length_map _
  refine size ▸ ((Loses.zero nonneg _).piece chains ?_ (flipping_one _)).congr (fun f => ?_) ?_
  · simp only [Rat.mul_one, one]
  · refine (law f .none).trans ?_
    have zero : (memory d r a b).seen PauliFrame.none.m = 0 := (memory d r a b).seen_none
    simp only [Sweep.finish_none, zero, Nat.zero_xor, Memory.rate_eq pos]
  · grind

/-- `memory_least` as a derivation that can be printed: the end for every decoder, every odd distance and every number of rounds. -/
theorem memory_least_at (d r a b k : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r) (hk : d + 1 = 2 * k) (pos : 0 < b) (half : 2 * a ≤ b)
    (D : Nat → Option Nat) :
    Derives D ((memory d r a b).withNoise (Memory.memory_proper odd (by omega) hr pos (by omega)))
      ((memory d r a b).withNoise (Memory.memory_proper odd (by omega) hr pos (by omega))).noneOrOther .ge
      ((1 - (1 - 2 * (choose d k * ((2 / 3 * (a / b)) ^ k * (1 - 2 / 3 * (a / b)) ^ (k - 1)))) ^ ((r + 1) * d)) / 2) :=
  Loses.derives _ (Memory.rows_lose d r a b k odd hd hr hk pos half) D

end LerProof
