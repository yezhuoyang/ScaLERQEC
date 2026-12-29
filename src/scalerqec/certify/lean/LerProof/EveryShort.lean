import LerProof.EveryCube
import LerProof.EveryCurve
/-!
# The upper end of a memory without the ways that leave it

`(r + 1) · A(p)` counts each way once for each layer in which it can start, also if it leaves the memory.  `spins` counts the ways that stay inside a memory with `s`
rounds, and `inside_le` says that each further round adds at most `A(p)`.  So the end is `(r + 1) · A(p) - M(p)` for every `r ≥ s`, with one `M` for all of them.
-/
namespace LerProof
open DecoderProof
namespace Memory
variable {W : Weights} {d s : Nat}

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

private theorem one_pow (n : Nat) : (1 : Rat) ^ n = 1 := by
  induction n with
  | zero => exact Rat.pow_zero _
  | succ n ih => rw [Rat.pow_succ, ih, Rat.mul_one]

private theorem ratio_nonneg (a b : Nat) : (0 : Rat) ≤ (a : Rat) / b := by
  rw [Rat.div_def]
  rcases Nat.eq_zero_or_pos b with h | h
  · subst h; rw [show ((0 : Nat) : Rat)⁻¹ = 0 by decide +kernel, Rat.mul_zero]; exact Rat.le_refl
  · exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.2 (by exact_mod_cast h)))

/-! ## What is too much -/

/-- What each number of errors has too much, from `k + 1` errors on: `ms` are its coefficients. -/
def extra : List Rat → Nat → Nat → Rat
  | [], _, _ => 0
  | m :: ms, k, n => (if k = n then m * 15 ^ (k + 1) else 0) + extra ms (k + 1) n

theorem extra_below (ms : List Rat) : ∀ {k n : Nat}, n < k → extra ms k n = 0 := by
  induction ms with
  | nil => exact fun _ => rfl
  | cons m ms ih => intro k n h; rw [extra, if_neg (by omega), ih (by omega), Rat.add_zero]

theorem extra_above (ms : List Rat) : ∀ {k n : Nat}, k + ms.length ≤ n → extra ms k n = 0 := by
  induction ms with
  | nil => exact fun _ => rfl
  | cons m ms ih =>
    intro k n h
    rw [List.length_cons] at h
    rw [extra, if_neg (by omega), ih (by omega), Rat.add_zero]

/-- All that is too much, as a polynomial. -/
theorem extra_sum (p : Rat) (N : Nat) (ms : List Rat) : ∀ k, k + ms.length ≤ N →
    rsum (List.range N) (fun n => (p / 15) ^ (n + 1) * extra ms k n) = p ^ (k + 1) * poly ms p := by
  have same (n : Nat) : (p / 15) ^ n * 15 ^ n = p ^ n := by rw [← mul_pow]; congr 1; grind
  induction ms with
  | nil => intro k _; simp only [extra, poly, Rat.mul_zero, rsum_zero]
  | cons m ms ih =>
    intro k h
    rw [List.length_cons] at h
    have split : ∀ n, (p / 15) ^ (n + 1) * extra (m :: ms) k n = (if k = n then (p / 15) ^ (n + 1) * (m * 15 ^ (n + 1)) else 0) + (p / 15) ^ (n + 1) * extra ms (k + 1) n := fun n => by
      rw [extra]; split
      · next e => subst e; rw [Rat.mul_add]
      · rw [Rat.zero_add, Rat.zero_add]
    rw [funext split, rsum_add, Ways.rsum_one (show k < N by omega) fun n => (p / 15) ^ (n + 1) * (m * 15 ^ (n + 1)), ih (k + 1) (by omega), poly, Rat.pow_succ p (k + 1),
      ← same (k + 1)]
    grind

/-- What the kernel compares: `N` are the ways for each layer in which they start, and `C` those that stay inside `s + 1` layers. -/
noncomputable def Below (s : Nat) (N C : List Nat) : Nat → List Rat → Bool
  | _, [] => true
  | k, m :: ms => decide (m * 15 ^ (k + 1) + (nth k C : Nat) ≤ (s + 1) * (nth k N : Nat)) && Below s N C (k + 1) ms

theorem below_spec {N C : List Nat} (ms : List Rat) : ∀ {k n : Nat}, Below s N C k ms = true → k ≤ n → n < k + ms.length →
    (nth n C : Nat) + extra ms k n ≤ (s + 1) * (nth n N : Nat) := by
  induction ms with
  | nil => intro k n _ h h'; exact absurd h' (by simp only [List.length_nil]; omega)
  | cons m ms ih =>
    intro k n H h h'
    rw [List.length_cons] at h'
    rw [Below, Bool.and_eq_true, decide_eq_true_eq] at H
    by_cases e : k = n
    · subst e; rw [extra, if_pos rfl, extra_below ms (by omega), Rat.add_zero, Rat.add_comm]; exact H.1
    · rw [extra, if_neg e, Rat.zero_add]; exact ih H.2 (by omega) (by omega)

variable (W d s) in
/-- **What the kernel checks for the ways that leave the memory**, with the numbers `N` that it has already.  `M` is how many there are. -/
noncomputable def Fewer (M : Nat) (ms : List Rat) (N : List Nat) : Bool :=
  force ((d + 1) / 2 - 1) fun k => force (k + ms.length) fun K => force (room (Nat.log2 ((s + 1) * nth (K - 1) N) + 1)) fun z =>
    decide (K ≤ M) && ((List.range K).all fun n => Nat.blt ((s + 1) * nth n N + 1) z) && spins W d s K z (K * W.top) fun C => Below s N C k ms

/-- **What the numbers say about a memory with `r + 1` layers**, for every `r ≥ s`. -/
theorem fewer_spec {M : Nat} {ms : List Rat} {N : List Nat} (H : Fewer W d s M ms N = true) (odd : d % 2 = 1) (hd : 3 ≤ d)
    (all : ∀ n < M, ∀ J, crossing W d J (upto ((n + 1) * W.top)) n ≤ (nth n N : Nat)) {r : Nat} (long : s ≤ r) :
    (d + 1) / 2 - 1 + ms.length ≤ M ∧ ∀ n < (d + 1) / 2 - 1 + ms.length,
      (inside W d r (d + r) (fitting ((n + 1) * W.top)) n : Nat) + extra ms ((d + 1) / 2 - 1) n ≤ (r + 1) * (nth n N : Nat) := by
  rw [Fewer, force_eq, force_eq, force_eq, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at H
  obtain ⟨⟨le, large⟩, H⟩ := H
  generalize room _ = z at large H
  have ways_le : ∀ n < (d + 1) / 2 - 1 + ms.length, ways W d (d + r) (fitting ((n + 1) * W.top)) n ≤ nth n N := fun n hn => by
    have := all n (by omega) (d + r)
    rw [fitting_cast, ← ways_cast] at this
    exact Rat.natCast_le_natCast.1 this
  have same : ∀ n, inside W d s (d + r) (fitting ((n + 1) * W.top)) n = held W d s (fitting ((n + 1) * W.top)) n := fun n =>
    inside_held odd (by omega) (by omega) _ n
  have short : ∀ n < (d + 1) / 2 - 1 + ms.length, held W d s (fitting ((n + 1) * W.top)) n ≤ (s + 1) * nth n N := fun n hn => by
    rw [← same]; exact Nat.le_trans (inside_ways ..) (Nat.mul_le_mul_left _ (ways_le n hn))
  have z₀ : 0 < z := by
    have := large 0 (List.mem_range.2 (by omega)); rw [Nat.blt_eq] at this; omega
  rw [spins_eq odd (by omega) z₀ (fun n hn => Nat.mul_le_mul_right _ hn) fun n hn => ?_] at H
  · refine ⟨le, fun n hn => ?_⟩
    have more : (inside W d r (d + r) (fitting ((n + 1) * W.top)) n : Nat) + (s + 1) * nth n N ≤ held W d s (fitting ((n + 1) * W.top)) n + (r + 1) * nth n N := by
      have := inside_le (W := W) (d := d) long (d + r) (fitting ((n + 1) * W.top)) n
      have := Nat.mul_le_mul_left (r - s) (ways_le n hn)
      obtain ⟨k, rfl⟩ : ∃ k, r = s + k := ⟨r - s, by omega⟩
      rw [Nat.add_sub_cancel_left] at *
      rw [same] at *
      rw [show s + k + 1 = s + 1 + k by omega, Nat.add_mul (s + 1) k]; omega
    have more : ((inside W d r (d + r) (fitting ((n + 1) * W.top)) n : Nat) : Rat) + (s + 1) * (nth n N : Nat) ≤
        (held W d s (fitting ((n + 1) * W.top)) n : Nat) + (r + 1) * (nth n N : Nat) := by exact_mod_cast more
    by_cases h : n < (d + 1) / 2 - 1
    · rw [extra_below ms h]
      have : ((held W d s (fitting ((n + 1) * W.top)) n : Nat) : Rat) ≤ (s + 1) * (nth n N : Nat) := by exact_mod_cast short n hn
      grind
    · have := below_spec ms H (by omega) hn
      rw [nth_map _ _ hn] at this
      grind
  · have := large n (List.mem_range.2 hn); rw [Nat.blt_eq] at this; have := short n hn; omega

/-- **The end on the graph without the ways that leave the memory**, for every `r ≥ s`. -/
theorem net_shorter {E F : Reach} {p₀ : Rat} {as ms : List Rat} (H : Counted W d E (Curve E.errors ((d + 1) / 2) (((E.den : Rat) / E.num) ^ W.top) p₀ as) = true)
    (H' : Counted W d F (fun N _ _ => Fewer W d s F.errors ms N) = true)
    (odd : d % 2 = 1) (hd : 3 ≤ d) {r : Nat} (long : s ≤ r) {p : Rat} (pos : 0 < p) (small : p ≤ p₀)
    {Pr : (Choice → Prop) → Rat} (cover : ∀ (𝓕 : List (List Nat)) {A : Choice → Prop},
      (∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) → Pr A ≤ rsum 𝓕 (wgt fun i => p * price d r i)) :
    Pr ((heavy W d r).Bad 0) ≤ p ^ ((d + 1) / 2) * ((r + 1) * poly as p - poly ms p) := by
  have fits := curve_fits H pos small
  obtain ⟨N, -, -, T, checked, all⟩ := Counted.numbers H' odd hd
  obtain ⟨le, less⟩ := fewer_spec checked odd hd (fun n hn J => (all n hn).1 J) long
  obtain ⟨K, sum⟩ := net_inside (r := r) (fits_good fits) odd hd (Rat.le_of_lt pos) cover
  have q₀ : 0 ≤ p / 15 := by rw [Rat.div_def]; exact Rat.mul_nonneg (Rat.le_of_lt pos) (by decide +kernel)
  let L := (d + 1) / 2 - 1 + ms.length
  let way (n : Nat) : Rat := if n < L then (nth n N : Nat) else crossing W d (d + r) (upto ((n + 1) * W.top)) n
  have way₀ : ∀ n, 0 ≤ way n := fun n => by
    simp only [way]; split
    · exact Rat.natCast_nonneg
    · exact crossing_nonneg (upto_nonneg _) n
  have way_le : ∀ n, ∃ J, way n ≤ crossing W d J (upto ((n + 1) * W.top)) n := fun n => by
    simp only [way]; split
    · exact ⟨T, le_of_same (all n (by omega)).2⟩
    · exact ⟨_, Rat.le_refl⟩
  have each : ∀ n, (inside W d r (d + r) (fitting ((n + 1) * W.top)) n : Nat) ≤ (r + 1) * way n - extra ms ((d + 1) / 2 - 1) n := fun n => by
    simp only [way]; split
    · next h => have := less n h; grind
    · next h =>
      rw [extra_above ms (by omega)]
      have : ((inside W d r (d + r) (fitting ((n + 1) * W.top)) n : Nat) : Rat) ≤ (r + 1) * (ways W d (d + r) (fitting ((n + 1) * W.top)) n : Nat) := by
        exact_mod_cast inside_ways (W := W) (d := d) (s := r) (d + r) (fitting ((n + 1) * W.top)) n
      rw [ways_cast, ← fitting_cast] at this
      grind
  have wide : rsum (List.range K) (fun n => (p / 15) ^ (n + 1) * (inside W d r (d + r) (fitting ((n + 1) * W.top)) n : Nat)) ≤
      rsum (List.range (K + L)) fun n => (p / 15) ^ (n + 1) * (inside W d r (d + r) (fitting ((n + 1) * W.top)) n : Nat) :=
    rsum_le_range List.nodup_range (fun a ha => by have := List.mem_range.1 ha; omega) fun n _ => Rat.mul_nonneg (Rat.pow_nonneg q₀) Rat.natCast_nonneg
  have upper := sum_numbers fits odd hd (Rat.le_of_lt pos) Rat.le_refl way₀ way_le (K + L)
  have one : (p / p) ^ ((d + 1) / 2) = 1 := by rw [Rat.div_def, Rat.mul_inv_cancel _ (Rat.ne_of_gt pos), one_pow]
  rw [one, Rat.mul_one] at upper
  have lower := extra_sum p (K + L) ms ((d + 1) / 2 - 1) (by omega)
  rw [show (d + 1) / 2 - 1 + 1 = (d + 1) / 2 by omega] at lower
  have r₀ : (0 : Rat) ≤ r + 1 := by have := Rat.natCast_nonneg (a := r); grind
  have total := rsum_le (l := List.range (K + L)) fun n _ => Rat.mul_le_mul_of_nonneg_left (each n) (Rat.pow_nonneg (n := n + 1) q₀)
  have split : rsum (List.range (K + L)) (fun n => (p / 15) ^ (n + 1) * ((r + 1) * way n - extra ms ((d + 1) / 2 - 1) n)) +
      rsum (List.range (K + L)) (fun n => (p / 15) ^ (n + 1) * extra ms ((d + 1) / 2 - 1) n) = (r + 1) * rsum (List.range (K + L)) fun n => (p / 15) ^ (n + 1) * way n := by
    rw [← rsum_add, ← rsum_mul]; exact rsum_congr fun n _ => by grind
  have upper := Rat.mul_le_mul_of_nonneg_left upper r₀
  grind

/-- **One end for every number of rounds**, also for less than `s`, and for `p = 0`, where nothing happens. -/
theorem net_every {E F : Reach} {p₀ : Rat} {as ms : List Rat} (H : Counted W d E (Curve E.errors ((d + 1) / 2) (((E.den : Rat) / E.num) ^ W.top) p₀ as) = true)
    (H' : Counted W d F (fun N _ _ => Fewer W d s F.errors ms N) = true)
    (odd : d % 2 = 1) (hd : 3 ≤ d) {r : Nat} {p : Rat} (p₁ : 0 ≤ p) (small : p ≤ p₀) (top : 0 < p₀)
    {Pr : (Choice → Prop) → Rat} (cover : ∀ (𝓕 : List (List Nat)) {A : Choice → Prop},
      (∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) → Pr A ≤ rsum 𝓕 (wgt fun i => p * price d r i)) :
    Pr ((heavy W d r).Bad 0) ≤ p ^ ((d + 1) / 2) * ((r + 1) * poly as p - if s ≤ r then poly ms p else 0) := by
  by_cases zero : p = 0
  · have h := net_numbers (curve_fits H top Rat.le_refl) odd hd r p₁ small cover
    have half : (d + 1) / 2 = (d + 1) / 2 - 1 + 1 := by omega
    have none : (p / p₀) ^ ((d + 1) / 2) = 0 := by rw [zero, half, Rat.pow_succ, Rat.div_def, Rat.zero_mul, Rat.mul_zero]
    have none' : p ^ ((d + 1) / 2) = 0 := by rw [zero, half, Rat.pow_succ, Rat.mul_zero]
    exact Rat.le_trans h (le_of_same (by rw [none, none', Rat.zero_mul, Rat.mul_zero]))
  · have pos : 0 < p := by grind
    split
    · next long => exact net_shorter H H' odd hd long pos small cover
    · have h := net_numbers (curve_fits H pos small) odd hd r p₁ Rat.le_refl cover
      have one : (p / p) ^ ((d + 1) / 2) = 1 := by rw [Rat.div_def, Rat.mul_inv_cancel _ zero, one_pow]
      exact Rat.le_trans h (le_of_same (by rw [one]; grind))
end Memory

/-- **A memory of the rotated surface code with the noise SD6, decoded by `matching` with the weights `W`: one curve that knows both ends of the memory.**  For every
number of rounds `r ≥ 1` that fits into the memory of the program and every `p = a / b ≤ p₀`, the answer is another value than the flip of `Z̄` with probability at most
`p ^ h · ((r + 1) · (a₀ + a₁ p + …) - (m₀ + m₁ p + …))` with `h = (d + 1) / 2`.  The second bracket is there from `s` rounds on. -/
theorem memory_curve_inside {W : Memory.Weights} {d s : Nat} {E F : Memory.Reach} {p₀ : Rat} {as ms : List Rat}
    (H : Memory.Counted W d E (Memory.Curve E.errors ((d + 1) / 2) (((E.den : Rat) / E.num) ^ W.top) p₀ as) = true)
    (H' : Memory.Counted W d F (fun N _ _ => Memory.Fewer W d s F.errors ms N) = true) (r a b long : Nat)
    (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r) (pos : 0 < b) (small : a ≤ b) (top : 0 < p₀) (low : (a : Rat) / b ≤ p₀)
    (fits : 39 * (r + 1) * (d * (d + 1)) + 3 * ((r + 1) * (d ^ 2 - 1)) + long + 11 < 2 ^ 30) (propose : Nat → List Nat) :
    Derives (matching (Memory.heavy W d r).graph (Memory.net d r).n long propose)
      ((memory d r a b).withNoise (Memory.memory_proper odd (by omega) hr pos small))
      ((memory d r a b).withNoise (Memory.memory_proper odd (by omega) hr pos small)).otherAnswer .le
      ((a / b) ^ ((d + 1) / 2) * ((r + 1) * Memory.poly as (a / b) - if s ≤ r then Memory.poly ms (a / b) else 0)) := by
  have light := Memory.fits_light (Memory.curve_fits H top Rat.le_refl)
  exact Memory.matching_end (w := fun i => W.weight d ((Memory.steps d r).getD i default))
    (fun i => by have := Memory.weight_le (W := W) (d := d) ((Memory.steps d r).getD i default); (try dsimp only); omega) odd (by omega) hr pos small fits
    (Memory.net_every H H' odd hd (Memory.ratio_nonneg a b) low top fun 𝓕 _ hA => (Memory.memory_coupling odd (by omega) hr pos small).cover 𝓕 hA) propose

end LerProof
