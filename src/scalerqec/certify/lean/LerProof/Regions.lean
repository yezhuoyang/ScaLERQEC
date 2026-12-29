import LerProof.SyndromesEnds
import LerProof.EveryPieces
/-!
# A lower end for every decoder, from regions of detectors

A region is a set of detectors, for example those of a few checks in a few rounds.  An error is inside of a region if it flips only detectors of the region, and
the observable or not.  Suppose that the decoder is told every error that is inside of no region.  This can only help it.  What is left are the errors inside
of the regions, and the regions are independent of each other.  In one region the decoder sees a pattern `s` and has to choose a value of the observable, so it
loses at least

    A = Σ over all patterns s:  min (ℙ[ s, the observable is not flipped ], ℙ[ s, the observable is flipped ])

and regions that lose `A` and `B` lose `A + (1 - 2 A) · B` together (`Loses.piece`).

| theorem | says |
| --- | --- |
| `Syndromes.lost_sound` | what one region loses, from a table of all its patterns |
| `Syndromes.Lost.none`, `Syndromes.Lost.more` | what regions lose together |
| `Circuit.every_regions` | every decoder that gets the detectors of the circuit gives another value than the observable at least so often |

* It needs one observable, and errors that become independent flips in the list of `shorten`: those of depolarized qubits, of two qubits, and of flipped results.
  An error may flip any number of detectors, so no graph is needed.
* It costs a table with `2 ^ (n + 1)` entries for a region with `n` detectors, and nothing for the size of the circuit.  So `n` is at most 18 or so.
* The smallest example is at the end: three bits, where the sum is the exact rate `3 p² (1 - p) + p³`.
-/
namespace LerProof
open DecoderProof

/-- A decoder that loses `A` loses each smaller number, too. -/
theorem Loses.weaken {E : (Nat → Rat) → Rat} {Λ : Nat} {A B : Rat} (h : Loses E Λ A) (B₀ : 0 ≤ B) (le : B ≤ A) : Loses E Λ B := by
  obtain ⟨T, V, T₀, V₀, weight, is⟩ := h
  by_cases zero : A = 0
  · obtain rfl : B = A := by grind
    exact ⟨T, V, T₀, V₀, weight, is⟩
  have A₀ : 0 < A := by grind
  have inv := Rat.mul_inv_cancel _ zero
  have i₀ := Rat.inv_pos.2 A₀
  obtain ⟨t, t₀, t₁, tA⟩ : ∃ t : Rat, 0 ≤ t ∧ 0 ≤ 1 - t ∧ t * A = B := by
    refine ⟨B * A⁻¹, Rat.mul_nonneg B₀ (Rat.le_of_lt i₀), ?_, by grind⟩
    have := Rat.mul_le_mul_of_nonneg_right le (Rat.le_of_lt i₀); grind
  let keep := T.map fun a => (t * a.1, a.2)
  let one := T.map fun a => ((1 - t) * a.1, a.2)
  let two := T.map fun a => ((1 - t) * a.1, a.2 ^^^ Λ)
  refine ⟨keep, one ++ two ++ V, fun a ha => ?_, fun a ha => ?_, ?_, fun f => ?_⟩
  · obtain ⟨b, hb, rfl⟩ := List.mem_map.1 ha; exact Rat.mul_nonneg t₀ (T₀ b hb)
  · rcases List.mem_append.1 ha with ha | ha
    · rcases List.mem_append.1 ha with ha | ha <;> obtain ⟨b, hb, rfl⟩ := List.mem_map.1 ha <;> exact Rat.mul_nonneg t₁ (T₀ b hb)
    · exact V₀ a ha
  · rw [rsum_map, rsum_mul, weight, tA]
  · rw [is, rsum_append, rsum_append, rsum_map, rsum_map, rsum_map, ← Rat.add_assoc, ← rsum_add, ← rsum_add]
    congr 1
    exact rsum_congr fun a _ => by grind

/-- The same law, if what is flipped has other names.  `h` keeps sums. -/
theorem Loses.moved {E : (Nat → Rat) → Rat} {Λ : Nat} {A : Rat} (loses : Loses E Λ A) {h : Nat → Nat} (linear : ∀ a b, h (a ^^^ b) = h a ^^^ h b) :
    Loses (fun f => E fun v => f (h v)) (h Λ) A := by
  obtain ⟨T, V, T₀, V₀, weight, is⟩ := loses
  refine ⟨T.map fun a => (a.1, h a.2), V.map fun a => (a.1, h a.2), fun a ha => ?_, fun a ha => ?_, by rw [rsum_map]; exact weight, fun f => ?_⟩
  · obtain ⟨b, hb, rfl⟩ := List.mem_map.1 ha; exact T₀ b hb
  · obtain ⟨b, hb, rfl⟩ := List.mem_map.1 ha; exact V₀ b hb
  · show E _ = _
    rw [is, rsum_map, rsum_map]
    congr 1
    exact rsum_congr fun a _ => by rw [linear]

namespace Syndromes
variable {D : Nat}

/-! ## The law of independent errors -/

private theorem part_nonneg (p D : Nat) : (0 : Rat) ≤ (p : Rat) / D := by
  have := Rat.divInt_nonneg (Int.natCast_nonneg p) (Int.natCast_nonneg D)
  rwa [Rat.divInt_eq_div] at this

/-- An expected value is a sum over a list of numbers, each with its probability. -/
theorem mean_list (D₀ : 0 < D) (M : List Kind) (fair : ∀ c ∈ M, mass c ≤ D) :
    ∃ μ : List (Rat × Nat), (∀ a ∈ μ, 0 ≤ a.1) ∧ (∀ n, (∀ c ∈ M, ∀ a ∈ c, a.2 < 2 ^ n) → ∀ a ∈ μ, a.2 < 2 ^ n) ∧
      ∀ g v, mean D M g v = rsum μ fun a => a.1 * g (v ^^^ a.2) := by
  induction M with
  | nil =>
    refine ⟨[(1, 0)], fun a ha => ?_, fun n _ a ha => ?_, fun g v => ?_⟩
    · rw [List.mem_singleton.1 ha]; exact (by decide : (0 : Rat) ≤ 1)
    · rw [List.mem_singleton.1 ha]; exact Nat.two_pow_pos n
    · rw [mean, rsum_cons, rsum_nil, Nat.xor_zero]; grind
  | cons c M ih =>
    obtain ⟨μ, μ₀, small, is⟩ := ih fun d hd => fair d (List.mem_cons_of_mem _ hd)
    let one : List (Rat × Nat) := (1 - (mass c : Rat) / D, 0) :: c.map fun a => ((a.1 : Rat) / D, a.2)
    refine ⟨Loses.plus one μ, Loses.plus_nonneg (fun a ha => ?_) μ₀, fun n hn a ha => ?_, fun g v => ?_⟩
    · rcases List.mem_cons.1 ha with rfl | ha
      · have D' : (0 : Rat) < D := Rat.natCast_pos.2 D₀
        have le : (mass c : Rat) ≤ D := Rat.natCast_le_natCast.2 (fair c (List.mem_cons_self ..))
        have := Rat.mul_le_mul_of_nonneg_right le (Rat.le_of_lt (Rat.inv_pos.2 D'))
        rw [Rat.mul_inv_cancel _ (Rat.ne_of_gt D')] at this
        show 0 ≤ 1 - (mass c : Rat) / D
        rw [Rat.div_def]; grind
      · obtain ⟨b, _, rfl⟩ := List.mem_map.1 ha; exact part_nonneg _ _
    · obtain ⟨b, hb, ha⟩ := List.mem_flatMap.1 ha
      obtain ⟨d, hd, rfl⟩ := List.mem_map.1 ha
      refine Nat.xor_lt_two_pow ?_ (small n (fun d hd => hn d (List.mem_cons_of_mem _ hd)) d hd)
      rcases List.mem_cons.1 hb with rfl | hb
      · exact Nat.two_pow_pos n
      · obtain ⟨e, he, rfl⟩ := List.mem_map.1 hb; exact hn c (List.mem_cons_self ..) e he
    · rw [mean, after_eq, is, Loses.rsum_plus one μ fun x => g (v ^^^ x), rsum_cons, rsum_map]
      congr 1
      · simp only [Nat.zero_xor]
      · exact rsum_congr fun a _ => by rw [is]; simp only [Nat.xor_assoc]

/-- What was flipped before is added. -/
theorem mean_from (D₀ : 0 < D) {M : List Kind} (fair : ∀ c ∈ M, mass c ≤ D) (g : Nat → Rat) (v : Nat) : mean D M g v = mean D M (fun x => g (v ^^^ x)) 0 := by
  obtain ⟨μ, -, -, is⟩ := mean_list D₀ M fair
  rw [is, is]; exact rsum_congr fun a _ => by rw [Nat.zero_xor]

/-- The same errors, if what they flip has other names. -/
theorem mean_moved {h : Nat → Nat} (linear : ∀ a b, h (a ^^^ b) = h a ^^^ h b) (M : List Kind) (g : Nat → Rat) (v : Nat) :
    mean D (M.map fun c => c.map fun a => (a.1, h a.2)) g (h v) = mean D M (fun x => g (h x)) v := by
  induction M generalizing v with
  | nil => rfl
  | cons c M ih =>
    rw [List.map_cons, mean, mean, after, after, rsum_map, ih]
    refine congrArg _ (rsum_congr fun a _ => ?_)
    rw [← linear, ih]

/-! ## One region -/

private theorem halves (M : Nat) (h : Nat → Rat) : rsum (List.range (2 * M)) h = rsum (List.range M) fun u => h (2 * u) + h (2 * u + 1) := by
  induction M with
  | zero => rfl
  | succ M ih =>
    rw [show 2 * (M + 1) = 2 * M + 1 + 1 by omega, List.range_succ, List.range_succ, List.range_succ, rsum_append, rsum_append, rsum_append, ih]
    simp only [rsum_cons, rsum_nil]; grind

private theorem even_xor (u : Nat) : 2 * u ^^^ 1 = 2 * u + 1 := by
  apply Nat.eq_of_testBit_eq; intro j
  cases j with
  | zero => rw [Nat.testBit_xor, Nat.testBit_zero, Nat.testBit_zero, Nat.testBit_zero]; simp [Nat.add_mod]
  | succ j =>
    rw [Nat.testBit_xor, Nat.testBit_succ, Nat.testBit_succ, Nat.testBit_succ, show 2 * u / 2 = u by omega, show (2 * u + 1) / 2 = u by omega, show 1 / 2 = 0 from rfl]
    simp

private theorem only {n o : Nat} (h : o < n) (g : Nat → Rat) : rsum (List.range n) (fun v => ind (o = v) * g v) = g o := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [List.range_succ, rsum_append, rsum_cons, rsum_nil]
    by_cases e : o = n
    · subst e
      rw [rsum_congr (g := fun _ => 0) fun v hv => by rw [ind_false (by have := List.mem_range.1 hv; omega), Rat.zero_mul], rsum_zero, ind_true rfl]; grind
    · rw [ih (by omega), ind_false e]; grind

/-- From a table with numbers that are at most the probabilities, times `r`. -/
theorem loses_of_table (D₀ : 0 < D) {M : List Kind} (fair : ∀ c ∈ M, mass c ≤ D) {n : Nat} (small : ∀ c ∈ M, ∀ a ∈ c, a.2 < 2 ^ (n + 1)) {r : Rat}
    (r₀ : 0 < r) {T : Nat → Nat} (le : ∀ g : Nat → Rat, (∀ v, 0 ≤ g v) → rsum (List.range (2 ^ (n + 1))) (fun v => (T v : Rat) * g v) ≤ r * mean D M g 0) :
    Loses (fun f => mean D M f 0) 1 ((tot (2 ^ (n + 1)) fun v => min (T v) (T (v ^^^ 1)) : Nat) * (r⁻¹ * (1 / 2))) := by
  obtain ⟨μ, μ₀, lt, is⟩ := mean_list D₀ M fair
  have lt := lt _ small
  have i₀ := Rat.le_of_lt (Rat.inv_pos.2 r₀)
  let t : Nat → Rat := fun v => (min (T v) (T (v ^^^ 1)) : Nat) * r⁻¹
  have t₀ (v : Nat) : 0 ≤ t v := Rat.mul_nonneg Rat.natCast_nonneg i₀
  have twin (v : Nat) : t (v ^^^ 1) = t v := by
    simp only [t, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero, Nat.min_comm]
  let p : Nat → Rat := fun v => mean D M (fun x => ind (x = v)) 0
  have tp (v : Nat) (hv : v ∈ List.range (2 ^ (n + 1))) : 0 ≤ p v - t v := by
    have here := le (fun x => ind (x = v)) fun _ => ind_nonneg _
    rw [rsum_congr (g := fun x => ind (v = x) * (T x : Rat)) fun x _ => by
      show (T x : Rat) * ind (x = v) = _; rw [Rat.mul_comm, show (x = v) = (v = x) from propext eq_comm],
      only (List.mem_range.1 hv)] at here
    have less : ((min (T v) (T (v ^^^ 1)) : Nat) : Rat) ≤ T v := Rat.natCast_le_natCast.2 (Nat.min_le_left _ _)
    have := Rat.mul_le_mul_of_nonneg_right (Rat.le_trans less here) i₀
    have inv := Rat.mul_inv_cancel _ (Rat.ne_of_gt r₀)
    have e : r * p v * r⁻¹ = p v := by grind
    have : t v ≤ r * p v * r⁻¹ := this
    rw [e] at this; grind
  have sum (f : Nat → Rat) : mean D M f 0 = rsum (List.range (2 ^ (n + 1))) fun v => p v * f v := by
    rw [is, rsum_congr (g := fun a => rsum (List.range (2 ^ (n + 1))) fun v => ind (a.2 = v) * (a.1 * f v)) fun a ha => by
      show _ = rsum _ fun v => ind (a.2 = v) * (a.1 * f v); rw [only (lt a ha) fun v => a.1 * f v, Nat.zero_xor], rsum_comm]
    refine rsum_congr fun v _ => ?_
    show _ = mean D M _ 0 * f v
    rw [is, Rat.mul_comm, ← rsum_mul]
    exact rsum_congr fun a _ => by rw [Nat.zero_xor]; grind
  have double : (2 : Nat) ^ (n + 1) = 2 * 2 ^ n := by rw [Nat.pow_succ, Nat.mul_comm]
  refine ⟨(List.range (2 ^ n)).map fun u => (t (2 * u), 2 * u), (List.range (2 ^ (n + 1))).map fun v => (p v - t v, v), fun a ha => ?_, fun a ha => ?_, ?_, fun f => ?_⟩
  · obtain ⟨u, _, rfl⟩ := List.mem_map.1 ha; exact t₀ _
  · obtain ⟨v, hv, rfl⟩ := List.mem_map.1 ha; exact tp v hv
  · rw [rsum_map]
    have both : rsum (List.range (2 ^ (n + 1))) t = 2 * rsum (List.range (2 ^ n)) fun u => t (2 * u) := by
      rw [double, halves, ← rsum_mul]
      exact rsum_congr fun u _ => by rw [← even_xor, twin]; grind
    have all : rsum (List.range (2 ^ (n + 1))) t = (tot (2 ^ (n + 1)) fun v => min (T v) (T (v ^^^ 1)) : Nat) * r⁻¹ := by
      rw [← rsum_tot, Rat.mul_comm, ← rsum_mul]
      exact rsum_congr fun v _ => Rat.mul_comm _ _
    rw [all] at both
    show rsum (List.range (2 ^ n)) (fun u => t (2 * u)) = _
    grind
  · show mean D M f 0 = _
    rw [sum, rsum_map, rsum_map]
    have pairs : rsum (List.range (2 ^ n)) (fun u => t (2 * u) * (f (2 * u) + f (2 * u ^^^ 1))) = rsum (List.range (2 ^ (n + 1))) fun v => t v * f v := by
      rw [double, halves]
      exact rsum_congr fun u _ => by rw [← even_xor, twin]; grind
    rw [pairs, ← rsum_add]
    exact rsum_congr fun v _ => by grind

private theorem half_share {low t unit r : Rat} (r₀ : 0 < r) (unit₀ : 0 < unit) (h : low * 2 * r ≤ t * unit) : low / unit ≤ t * (r⁻¹ * (1 / 2)) := by
  have i := Rat.mul_inv_cancel _ (Rat.ne_of_gt r₀)
  have j := Rat.mul_inv_cancel _ (Rat.ne_of_gt unit₀)
  have := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.mul_pos (Rat.inv_pos.2 r₀) (Rat.inv_pos.2 unit₀)))
  rw [show low * 2 * r * (r⁻¹ * unit⁻¹) = 2 * (low * unit⁻¹) by grind, show t * unit * (r⁻¹ * unit⁻¹) = t * r⁻¹ by grind] at this
  rw [Rat.div_def]; grind

/-- **The check for one region** with `n` detectors, bits `1` to `n`, whose errors are the flips `F`: every decoder loses at least `low / unit`. -/
noncomputable def lost (L : Sizes) (n : Nat) (F : Kind) (low unit : Nat) : Bool :=
  force (Nat.succ n) fun N => fits L L.d N &&! Nat.blt 0 unit &&! Nat.blt 0 L.d &&!
    F.all (fun a => Nat.ble a.1 L.d &&! Nat.blt a.2 (Nat.pow 2 N)) &&!
    spread L L.d (F.map fun a => [a]) 0 (Nat.pow 2 L.s) fun m P => if! (Nat.ble m N) then (turn L N 1 P fun Q => least L N P Q fun T =>
      force (Nat.mod T (Nat.sub (Nat.pow 2 L.w) 1)) fun t => force F.length fun k =>
        Nat.ble (Nat.mul (Nat.mul low 2) (Nat.mul (Nat.pow 2 L.s) (Nat.pow (Nat.mul L.c L.d) k))) (Nat.mul (Nat.mul t unit) (Nat.pow 2 (Nat.mul L.r k)))) else false

/-- **What one region loses.** -/
theorem lost_sound {L : Sizes} {n : Nat} {F : Kind} {low unit : Nat} (h : lost L n F low unit = true) :
    0 < L.d ∧ (∀ a ∈ F, a.1 ≤ L.d) ∧ Loses (fun f => mean L.d (F.map fun a => [a]) f 0) 1 ((low : Rat) / unit) := by
  rw [lost, force_true] at h
  obtain ⟨fits, h⟩ := if_true'.1 h
  obtain ⟨unit₀, h⟩ := if_true'.1 h
  obtain ⟨d₀, h⟩ := if_true'.1 h
  obtain ⟨each, h⟩ := if_true'.1 h
  obtain ⟨fits, wide⟩ := fits_sound fits
  have unit₀ : 0 < unit := Nat.blt_eq ▸ unit₀
  have d₀ : 0 < L.d := Nat.blt_eq ▸ d₀
  have each : ∀ a ∈ F, a.1 ≤ L.d ∧ a.2 < 2 ^ (n + 1) := fun a ha => by
    have := if_true'.1 (List.all_eq_true.1 each a ha)
    exact ⟨Nat.ble_eq ▸ this.1, Nat.blt_eq ▸ this.2⟩
  obtain ⟨S, m, P, perm, below, h⟩ := spread_sound fits _ (below_start fits) h
  rw [List.append_nil] at perm
  obtain ⟨hm, h⟩ := if_true'.1 h
  have hm : m ≤ n + 1 := Nat.ble_eq ▸ hm
  have w₀ : 0 < L.w := by have := fits.wide; omega
  have packs : Packs L.w (2 ^ (n + 1)) P (lane L.w P) := packs_self (Nat.lt_of_lt_of_le below.lt
    (Nat.pow_le_pow_right (by decide) (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) hm))))
  obtain ⟨Q, turned, h⟩ := turn_sound w₀ packs (Nat.one_lt_two_pow (by omega)) h
  have half : 2 ^ L.s < 2 ^ (L.w - 1) := Nat.pow_lt_pow_right (by decide) (by have := fits.room; omega)
  have lanes (v : Nat) : lane L.w P v < 2 ^ (L.w - 1) := Nat.lt_of_le_of_lt (below.small v) half
  obtain ⟨T, both, h⟩ := least_sound w₀ packs turned (fun v _ => lanes v) (fun v _ => lanes _) h
  rw [force_true, force_true] at h
  have h := Nat.ble_eq ▸ h
  have r₀ := scale_pos fits F.length
  have mean_same (g : Nat → Rat) : mean L.d S g 0 = mean L.d (F.map fun a => [a]) g 0 := by rw [mean_perm _ perm]
  have length : S.length = F.length := by rw [perm.length_eq, List.length_map]
  have room : tot (2 ^ (n + 1)) (fun v => min (lane L.w P v) (lane L.w P (v ^^^ 1))) < 2 ^ L.w - 1 := by
    have whole := below.le _ hm (fun _ => 1) fun _ => (by decide : (0 : Rat) ≤ 1)
    rw [mean_one, Rat.mul_one, rsum_congr fun v _ => Rat.mul_one _, rsum_tot] at whole
    have whole : tot (2 ^ (n + 1)) (lane L.w P) ≤ 2 ^ L.s := by exact_mod_cast Rat.le_trans whole (scale_le fits _)
    have less : tot (2 ^ (n + 1)) (fun v => min (lane L.w P v) (lane L.w P (v ^^^ 1))) ≤ tot (2 ^ (n + 1)) (lane L.w P) := tot_mono fun v _ => Nat.min_le_left _ _
    have : 2 * 2 ^ (L.w - 1) = 2 ^ L.w := by rw [← Nat.pow_succ', show (L.w - 1).succ = L.w by omega]
    omega
  have sum : Nat.mod T (Nat.sub (Nat.pow 2 L.w) 1) = tot (2 ^ (n + 1)) fun v => min (lane L.w P v) (lane L.w P (v ^^^ 1)) := both.sum w₀ room
  rw [sum] at h
  have table := loses_of_table d₀ (M := F.map fun a => [a]) (fun c hc => by
      obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hc; exact (show mass [a] ≤ L.d from (each a ha).1))
    (fun c hc a ha => by obtain ⟨b, hb, rfl⟩ := List.mem_map.1 hc; rw [List.mem_singleton.1 ha]; exact (each b hb).2) r₀
    (T := lane L.w P) fun g g₀ => by have := below.le _ hm g g₀; rwa [length, mean_same] at this
  refine ⟨d₀, fun a ha => (each a ha).1, table.weaken ?_ ?_⟩
  · exact part_nonneg _ _
  · generalize tot (2 ^ (n + 1)) (fun v => min (lane L.w P v) (lane L.w P (v ^^^ 1))) = t at h ⊢
    have key := scale_eq L L.d F.length
    have two₀ : (0 : Rat) < (2 ^ (L.r * F.length) : Nat) := Rat.natCast_pos.2 (Nat.two_pow_pos _)
    have h : ((low * 2 * (2 ^ L.s * (L.c * L.d) ^ F.length) : Nat) : Rat) ≤ ((t * unit * 2 ^ (L.r * F.length) : Nat) : Rat) := Rat.natCast_le_natCast.2 h
    rw [Rat.natCast_mul _ (2 ^ L.s * _), ← key, Rat.natCast_mul (t * unit), Rat.natCast_mul low, Rat.natCast_mul t] at h
    have unit' : (0 : Rat) < unit := Rat.natCast_pos.2 unit₀
    have h : (low : Rat) * 2 * scale L L.d F.length ≤ t * unit := Rat.le_of_mul_le_mul_right (by rwa [← Rat.mul_assoc] at h) two₀
    generalize scale L L.d F.length = r at h r₀ ⊢
    exact half_share r₀ unit' h

/-! ## Several regions -/

/-- A region: the number of detectors before it, and its errors.  An error `(q, v)` happens with the probability `q / D`.  Bit `0` of `v` is the observable, and the
other bits are the detectors of the region. -/
structure Region where
  first : Nat
  flips : Kind

/-- The bits of a region among those of all detectors. -/
def placed (o v : Nat) : Nat := Nat.add (Nat.mod v 2) (Nat.mul (Nat.pow 2 (Nat.succ o)) (Nat.div v 2))

theorem placed_bit (o v j : Nat) : (placed o v).testBit j = if j = 0 then v.testBit 0 else decide (o < j) && v.testBit (j - o) := by
  have bit : v % 2 < 2 ^ (o + 1) := Nat.lt_of_lt_of_le (Nat.mod_lt _ (by decide)) (Nat.le_trans (by decide : 2 ≤ 2 ^ 1) (Nat.pow_le_pow_right (by decide) (by omega)))
  show (v % 2 + 2 ^ (o + 1) * (v / 2)).testBit j = _
  rw [Nat.add_comm, Nat.testBit_two_pow_mul_add _ bit]
  by_cases h : j = 0
  · subst h; rw [if_pos (Nat.succ_pos _), if_pos rfl, Nat.testBit_zero, Nat.testBit_zero]; simp
  · rw [if_neg h]
    by_cases lt : j < o + 1
    · obtain ⟨i, rfl⟩ : ∃ i, j = i + 1 := ⟨j - 1, by omega⟩
      rw [if_pos lt, Nat.testBit_succ, show v % 2 / 2 = 0 by omega, Nat.zero_testBit, show decide (o < i + 1) = false by simp; omega, Bool.false_and]
    · rw [if_neg lt, show decide (o < j) = true by simp; omega, Bool.true_and, ← Nat.testBit_succ]; congr 1; omega

theorem placed_xor (o a b : Nat) : placed o (a ^^^ b) = placed o a ^^^ placed o b := by
  apply Nat.eq_of_testBit_eq; intro j
  rw [Nat.testBit_xor, placed_bit, placed_bit, placed_bit, Nat.testBit_xor, Nat.testBit_xor]
  split
  · rfl
  · cases decide (o < j) <;> simp

theorem placed_one (o : Nat) : placed o 1 = 1 := by show 1 + 2 ^ (o + 1) * 0 = 1; omega

theorem placed_zero (o : Nat) : placed o 0 = 0 := by show 0 + 2 ^ (o + 1) * 0 = 0; omega

/-- The errors of all regions, with the numbers of all detectors. -/
def flipsOf (R : List Region) : Kind := R.flatMap fun g => g.flips.map fun a => (a.1, placed g.first a.2)

/-- Every decoder loses at least `A` in these regions together. -/
def Lost (D : Nat) (R : List Region) (A : Rat) : Prop :=
  (∀ a ∈ flipsOf R, a.1 ≤ D) ∧ Loses (fun f => mean D ((flipsOf R).map fun a => [a]) f 0) 1 A

theorem Lost.none (D : Nat) : Lost D [] 0 := by
  refine ⟨nofun, (Loses.zero (μ := [(1, 0)]) (fun a ha => by rw [List.mem_singleton.1 ha]; exact (by decide : (0 : Rat) ≤ 1)) 1).congr (fun f => ?_) rfl⟩
  show f 0 = _
  rw [rsum_cons, rsum_nil]; grind

/-- **One region more.** -/
theorem Lost.more {L : Sizes} {n o : Nat} {F : Kind} {low unit : Nat} (one : lost L n F low unit = true) {R : List Region} {B : Rat} (others : Lost L.d R B) :
    Lost L.d (⟨o, F⟩ :: R) ((low : Rat) / unit + (1 - 2 * ((low : Rat) / unit)) * B) := by
  obtain ⟨d₀, fair, loses⟩ := lost_sound one
  have all : ∀ a ∈ flipsOf (⟨o, F⟩ :: R), a.1 ≤ L.d := fun a ha => by
    rcases List.mem_append.1 (show a ∈ (F.map fun a => (a.1, placed o a.2)) ++ flipsOf R from ha) with ha | ha
    · obtain ⟨b, hb, rfl⟩ := List.mem_map.1 ha; exact fair b hb
    · exact others.1 a ha
  have single {F : Kind} (h : ∀ a ∈ F, a.1 ≤ L.d) : ∀ c ∈ F.map (fun a => [a]), mass c ≤ L.d := fun c hc => by
    obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hc; exact (show mass [a] ≤ L.d from h a ha)
  have here := loses.moved (placed_xor o)
  rw [placed_one] at here
  refine ⟨all, (here.piece others.2 ?_ ?_).congr (fun f => ?_) rfl⟩
  · exact congrFun (mean_one _ _) 0
  · exact congrFun (mean_one _ _) 0
  · show mean L.d (((F.map fun a => (a.1, placed o a.2)) ++ flipsOf R).map fun a => [a]) f 0 = _
    rw [List.map_append, mean_append]
    have := mean_moved (D := L.d) (placed_xor o) (F.map fun a => [a]) (mean L.d ((flipsOf R).map fun a => [a]) f) 0
    rw [placed_zero, List.map_map] at this
    rw [List.map_map]
    refine Eq.trans this (congrArg (fun g => mean L.d _ g 0) (funext fun u => ?_))
    exact mean_from d₀ (single others.1) f _

/-- Whether the regions are among these errors -/
noncomputable def within (D den : Nat) (hints : List (List Nat)) (R : List Region) (l : Nat) (S : List Kind) : Bool :=
  shorten D den hints S fun F _ l' => Nat.beq l' l &&! (flipsOf R).isSublist F

/-- **The check for the whole circuit**: the errors of the regions are among its errors.  `sel` has the numbers of the detectors, those of the first region first.
`l / D` is what is lost because the shares of the errors are rounded. -/
noncomputable def holds (D : Nat) (C : Circuit) (hints : List (List Nat)) (sel : List Nat) (R : List Region) (l : Nat) : Bool :=
  Nat.ble 8 D &&! Nat.blt l D &&! Nat.blt 0 C.den &&! Nat.beq C.observables.length 1 &&! Nat.beq (scope sel) (Nat.sub (Nat.pow 2 C.detectors.length) 1) &&!
    pass (Nat.succ sel.length) (turned C sel) C.ops fun _ _ S => within D C.den hints R l S

end Syndromes

open Syndromes in
/-- The same from a list `S` of what the errors of the circuit flip -/
theorem Circuit.every_within {C : Circuit} {D : Nat} {hints : List (List Nat)} {sel : List Nat} {R : List Region} {l : Nat} {S : List Kind}
    (eight : Nat.ble 8 D = true) (loss : Nat.blt l D = true) (den₀ : Nat.blt 0 C.den = true) (one : Nat.beq C.observables.length 1 = true)
    (cover : Nat.beq (scope sel) (Nat.sub (Nat.pow 2 C.detectors.length) 1) = true)
    (listed : ∀ g, outcome C.den (fun s => g (Syndromes.view C sel s.m)) C.ops .none = Syndromes.mean C.den S g 0) (h : within D C.den hints R l S = true)
    {A low : Rat} (lost : Lost D R A) (le : low ≤ (1 - (l : Rat) / D) * A) (decoder : Nat → Option Nat) :
    low ≤ C.expect fun s o => ind (decoder s ≠ some o) := by
  have eight : 8 ≤ D := Nat.ble_eq ▸ eight
  have D₀ : 0 < D := Nat.lt_of_lt_of_le (by decide) eight
  have one := Nat.eq_of_beq_eq_true one
  have cover : scope sel = 2 ^ C.detectors.length - 1 := Nat.eq_of_beq_eq_true cover
  obtain ⟨-, F, O, l', under, h⟩ := shorten_sound D₀ (Nat.blt_eq ▸ den₀) eight S h
  obtain ⟨same, sub⟩ := if_true'.1 h
  obtain rfl : l' = l := Nat.eq_of_beq_eq_true same
  obtain ⟨F', perm⟩ := (List.isSublist_iff_sublist.1 sub).exists_perm_append
  -- the decoder gets the detectors in another order
  let back : Nat → Nat := fun v => open Classical in if h : ∃ s, s < 2 ^ C.detectors.length ∧ select sel s = v then h.choose else 0
  have back_eq {s : Nat} (hs : s < 2 ^ C.detectors.length) : back (select sel s) = s := by
    have h : ∃ t, t < 2 ^ C.detectors.length ∧ select sel t = select sel s := ⟨s, hs, rfl⟩
    have is : back (select sel s) = h.choose := dif_pos h
    rw [is]
    have within {t : Nat} (ht : t < 2 ^ C.detectors.length) : t &&& scope sel = t := by
      rw [cover, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt ht]
    exact select_inj (within h.choose_spec.1) (within hs) h.choose_spec.2
  let g : Nat → Rat := fun v => ind (decoder (back (v / 2)) ≠ some (v % 2))
  have g₀ (v : Nat) : 0 ≤ g v := ind_nonneg _
  have law : C.expect (fun s o => ind (decoder s ≠ some o)) = Syndromes.mean C.den S g 0 := by
    refine Eq.trans ?_ (listed g)
    show outcome _ _ _ _ = outcome _ _ _ _
    congr 1; funext s
    show _ = g (look sel (parities s.m C.detectors) (parities s.m C.observables))
    have lt := one_lt (m := s.m) one
    simp only [g, look_eq]
    rw [show (parities s.m C.observables % 2 + 2 * select sel (parities s.m C.detectors)) / 2 = select sel (parities s.m C.detectors) by omega,
      show (parities s.m C.observables % 2 + 2 * select sel (parities s.m C.detectors)) % 2 = parities s.m C.observables by omega,
      back_eq (Tables.parities_lt _ _)]
  -- what the regions lose, whatever the other errors are
  have fair : ∀ c ∈ F'.map (fun a => [a]) ++ O, Syndromes.mass c ≤ D := fun c hc => by
    rcases List.mem_append.1 hc with hc | hc
    · obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hc
      have := under.flips a (perm.mem_iff.2 (List.mem_append_right _ ha))
      show a.1 + 0 ≤ D; omega
    · exact under.others c hc
  have all : Loses (fun f => Syndromes.mean D (rest F O) f 0) 1 A := by
    obtain ⟨μ, μ₀, -, is⟩ := mean_list D₀ _ fair
    refine (lost.2.piece (Loses.zero μ₀ 1) (congrFun (mean_one _ _) 0) ?_).congr (fun f => ?_) (by grind)
    · have := is (fun _ => 1) 0
      rw [mean_one] at this; exact this.symm
    · show Syndromes.mean D (F.map (fun a => [a]) ++ O) f 0 = _
      rw [mean_perm D ((perm.map _).append_right O), List.map_append, List.append_assoc, mean_append]
      exact congrArg (fun g => Syndromes.mean D _ g 0) (funext fun u => is f u)
  obtain ⟨T, V, T₀, V₀, weight, is⟩ := all
  have more : A ≤ Syndromes.mean D (rest F O) g 0 := by
    have is : Syndromes.mean D (rest F O) g 0 = _ := is g
    rw [is, ← weight]
    refine Rat.le_trans (rsum_le (g := fun a => a.1 * (g a.2 + g (a.2 ^^^ 1))) fun a ha => ?_) ?_
    · have two : 1 ≤ g a.2 + g (a.2 ^^^ 1) := by
        have half : (a.2 ^^^ 1) / 2 = a.2 / 2 := by rw [Nat.xor_div_two]; exact Nat.xor_zero _
        have odd : (a.2 ^^^ 1) % 2 ≠ a.2 % 2 := by
          have : (a.2 ^^^ 1).testBit 0 = !a.2.testBit 0 := by rw [Nat.testBit_xor]; simp
          rw [Nat.testBit_zero, Nat.testBit_zero] at this
          intro e; rw [e] at this; simp at this
        by_cases h : decoder (back (a.2 / 2)) = some (a.2 % 2)
        · have : g (a.2 ^^^ 1) = 1 := ind_true (by rw [half, h]; exact fun e => odd (Option.some.inj e).symm)
          have := g₀ a.2; grind
        · have : g a.2 = 1 := ind_true h
          have := g₀ (a.2 ^^^ 1); grind
      have := Rat.mul_le_mul_of_nonneg_left two (T₀ a ha)
      rwa [Rat.mul_one] at this
    · have := rsum_nonneg fun a ha => Rat.mul_nonneg (V₀ a ha) (g₀ a.2)
      grind
  rw [law]
  refine Rat.le_trans le (Rat.le_trans ?_ (under.le g g₀ 0))
  refine Rat.mul_le_mul_of_nonneg_left more ?_
  have D' : (0 : Rat) < D := Rat.natCast_pos.2 D₀
  have := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 (Nat.le_of_lt (Nat.blt_eq ▸ loss : l' < D))) (Rat.le_of_lt (Rat.inv_pos.2 D'))
  rw [Rat.mul_inv_cancel _ (Rat.ne_of_gt D')] at this
  rw [Rat.div_def]; grind

open Syndromes in
/-- **Every decoder that gets the detectors of the circuit gives another value than the observable, or none, at least so often.** -/
theorem Circuit.every_regions {C : Circuit} {D : Nat} {hints : List (List Nat)} {sel : List Nat} {R : List Region} {l : Nat} (inside : holds D C hints sel R l = true)
    {A low : Rat} (lost : Lost D R A) (le : low ≤ (1 - (l : Rat) / D) * A) (decoder : Nat → Option Nat) :
    low ≤ C.expect fun s o => ind (decoder s ≠ some o) := by
  obtain ⟨eight, h⟩ := if_true'.1 inside
  obtain ⟨loss, h⟩ := if_true'.1 h
  obtain ⟨den₀, h⟩ := if_true'.1 h
  obtain ⟨one, h⟩ := if_true'.1 h
  obtain ⟨cover, h⟩ := if_true'.1 h
  obtain ⟨X, Z, S, seen, h⟩ := pass_sound (turned_views C sel) (fun i => look_lt _ _) C.ops h
  refine every_within eight loss den₀ one cover (fun g => ?_) h lost le decoder
  have := seen.law C.den g .none
  rw [Sweep.finish_none] at this
  exact this.trans (congrArg _ (view_none C sel))

/-! ## An example -/
section
open Syndromes

/-- Three bits that are flipped with the probability `1 / 10` each.  The detectors compare the first two and the last two, and the first bit is the observable. -/
private def three : Circuit where
  den := 10
  ops := [.noise [⟨1, [], [], [0]⟩], .noise [⟨1, [], [], [1]⟩], .noise [⟨1, [], [], [2]⟩]]
  detectors := [[0, 1], [1, 2]]
  observables := [[0]]

/-- One region with both detectors.  The first bit flips detector 0 and the observable, the third one detector 1, and the second one both detectors. -/
private def flips : Kind := [(104857, 0b011), (104857, 0b100), (104857, 0b110)]

/-- No decoder has a smaller rate than `3 · (1/10)² · (9/10) + (1/10)³ = 0.028`. -/
example (decoder : Nat → Option Nat) : 2799 / 100000 ≤ three.expect fun s o => ind (decoder s ≠ some o) :=
  have one : lost ⟨3, 64, 30, 20, 1, 2 ^ 20⟩ 2 flips 27995 1000000 = true := by decide +kernel
  have inside : holds (2 ^ 20) three [] [0, 1] [⟨0, flips⟩] 12 = true := by decide +kernel
  Circuit.every_regions inside (.more one (.none _)) (by decide +kernel) decoder
end

end LerProof
