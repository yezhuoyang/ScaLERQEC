import LerProof.HalvesAbove
import LerProof.SoundHalves
import LerProof.SoundCluster
/-!
# The upper bounds from classes as numbers

`Halves.ler_le_classes` and `Halves.ler_le_majority` are upper bounds on the logical error rate from a complete list of
classes of half logical operators.  This file states them for a circuit whose symptoms have been counted (`Cluster.Counted`)
and whose classes the kernel has checked (`Halves.Checked`), and it has the test of the numbers for the kernel (`aboveOk`).
-/
namespace LerProof
open DecoderProof
open scoped LerProof

namespace Halves

/-- The numbers of the logical operators that have more than `2 * h` symptoms. -/
def larger (h : Nat) (N : Nat → Nat) (w : Nat) : Nat := if w ≤ 2 * h then 0 else N w

/-- The bound of `ler_le_classes`: the decoder is wrong on `c` of `t` patterns with `h` symptoms. -/
def classBound (q T : Rat) (h c t top : Nat) (N : Nat → Nat) : Rat :=
  c * q ^ h + t * q ^ h * T + unionBound q T top (larger h N)

/-- **The test of the upper bound**: `c * q ^ h + t * q ^ h * T + x₁ / y₁ ≤ x / y` for `q = a / den` and `T = s / den`. -/
noncomputable def aboveOk (c t a den s h x₁ y₁ x y : Nat) : Bool :=
  Nat.blt 0 den && Nat.blt 0 y₁ && Nat.blt 0 y &&
    Nat.ble (Nat.add (Nat.mul (Nat.mul (Nat.add (Nat.mul (Nat.mul c (Nat.pow a h)) den) (Nat.mul (Nat.mul t
        (Nat.pow a h)) s))
        y₁) y) (Nat.mul (Nat.mul x₁ (Nat.pow den (Nat.succ h))) y))
      (Nat.mul (Nat.mul x (Nat.pow den (Nat.succ h))) y₁)

private theorem ratio_pow (a b k : Nat) : ((a : Rat) / b) ^ k = (a : Rat) ^ k / (b : Rat) ^ k := by
  induction k with
  | zero => simp only [Rat.pow_zero]; grind
  | succ k ih => simp only [Rat.pow_succ, Rat.div_def, Rat.inv_mul_rev]; grind

/-- If the test succeeds, the fraction is at least the bound. -/
theorem aboveOk_sound {c t a den s h x₁ y₁ x y : Nat} (ok : aboveOk c t a den s h x₁ y₁ x y = true) :
    (c : Rat) * ((a : Rat) / den) ^ h + t * ((a : Rat) / den) ^ h * ((s : Rat) / den) + (x₁ : Rat) / y₁ ≤ (x : Rat) / y := by
  simp only [aboveOk, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq] at ok
  obtain ⟨⟨⟨dpos, y₁pos⟩, ypos⟩, ok⟩ := ok
  have ok : (c * a ^ h * den + t * a ^ h * s) * y₁ * y + x₁ * den ^ (h + 1) * y ≤ x * den ^ (h + 1) * y₁ := ok
  have ok := Rat.natCast_le_natCast.2 ok
  simp only [Rat.natCast_mul, Rat.natCast_add, Rat.natCast_pow] at ok
  have d0 : (0 : Rat) < den := Rat.natCast_pos.2 dpos
  have y0 : (0 : Rat) < y := Rat.natCast_pos.2 ypos
  have y1 : (0 : Rat) < y₁ := Rat.natCast_pos.2 y₁pos
  have B0 : (0 : Rat) < (den : Rat) ^ h := Rat.pow_pos d0
  rw [ratio_pow, Rat.pow_succ] at *
  generalize (den : Rat) ^ h = B at *
  generalize (a : Rat) ^ h = A at *
  refine Rat.le_of_mul_le_mul_right (c := B * den * y₁ * y) ?_
    (Rat.mul_pos (Rat.mul_pos (Rat.mul_pos B0 d0) y1) y0)
  have : ((c : Rat) * (A / B) + t * (A / B) * ((s : Rat) / den) + (x₁ : Rat) / y₁) * (B * den * y₁ * y)
      = (c * A * den + t * A * s) * y₁ * y + x₁ * (B * den) * y := by grind
  have : (x : Rat) / y * (B * den * y₁ * y) = x * (B * den) * y₁ := by grind
  grind

section
variable {C : Circuit} {dets obs : List Nat} {S G : Graph} {den a s : Nat} {N : Nat → Nat} {win : Nat → Nat}
  {h T lo hi e c p t top d : Nat} {𝓐 : List (List (List (List Nat)))} {D : Nat → Nat}

private theorem scale_nonneg {r : Rat} (h₀ : 0 ≤ r) (a den : Nat) : 0 ≤ r * ((a : Rat) / den) := by
  refine Rat.mul_nonneg h₀ ?_
  rw [Rat.div_def]
  refine Rat.mul_nonneg Rat.natCast_nonneg ?_
  rcases Nat.eq_zero_or_pos den with rfl | pos
  · simp
  · exact Rat.le_of_lt (Rat.inv_pos.2 (Rat.natCast_pos.2 pos))

/-- **The upper bound from classes for weaker noise.**  The prices are `r` times those of a circuit whose symptoms have been
counted, no logical operator has fewer than `2 * h` symptoms, and the classes have as many pairs as the operators with
`2 * h` symptoms have halves.  The decoder explains each syndrome with the fewest symptoms. -/
theorem Checked.scaled (checked : Checked G h win T lo hi 𝓐 e c p t) (counted : Cluster.Counted dets obs S G a s N)
    (distance : ∀ {z : Choice}, G.Logical z → d ≤ G.size z) (even : d = 2 * h)
    (all : Nat.beq p (Nat.mul (N (Nat.mul 2 h)) (binomial (Nat.mul 2 h) h)) = true) {r : Rat} (h₀ : 0 ≤ r)
    (noise : Symptoms C dets obs fun i => r * priceOf S den i) (hD : MinWeight G D) (top : Nat) :
    C.ler D ≤ classBound (r * ((a : Rat) / den)) (r * ((s : Rat) / den)) h c t top N := by
  have all : pairs 𝓐 = N (2 * h) * choose (2 * h) h := by
    rw [checked.pairs_eq, ← binomial_eq]; exact Nat.eq_of_beq_eq_true all
  have := ler_le_classes noise counted.same (Cluster.weight_of_ones counted.ones) Nat.one_pos (scale_nonneg h₀ a den)
    (fun i _ => Rat.mul_le_mul_of_nonneg_left ((counted.prices_le den).1 i) h₀)
    (by rw [rsum_mul]; exact Rat.mul_le_mul_of_nonneg_left (counted.prices_le den).2 h₀)
    (fun w _ => counted.counts w) checked.classes (fun z hz => even ▸ distance hz) (counted.counts (2 * h)) all hD
    checked.cheapest_le (top := top)
  rwa [checked.count_eq] at this

/-- **The same for ties by majority**, with the number of patterns on which every decoder is wrong. -/
theorem Checked.scaledMajority (checked : Checked G h win T lo hi 𝓐 e c p t) (counted : Cluster.Counted dets obs S G a s N)
    (distance : ∀ {z : Choice}, G.Logical z → d ≤ G.size z) (even : d = 2 * h)
    (all : Nat.beq p (Nat.mul (N (Nat.mul 2 h)) (binomial (Nat.mul 2 h) h)) = true) {r : Rat} (h₀ : 0 ≤ r)
    (noise : Symptoms C dets obs fun i => r * priceOf S den i) (hD : Majority G D) (top : Nat) :
    C.ler D ≤ classBound (r * ((a : Rat) / den)) (r * ((s : Rat) / den)) h e t top N := by
  have all : pairs 𝓐 = N (2 * h) * choose (2 * h) h := by
    rw [checked.pairs_eq, ← binomial_eq]; exact Nat.eq_of_beq_eq_true all
  have := ler_le_majority noise counted.same (Cluster.weight_of_ones counted.ones) Nat.one_pos (scale_nonneg h₀ a den)
    (fun i _ => Rat.mul_le_mul_of_nonneg_left ((counted.prices_le den).1 i) h₀)
    (by rw [rsum_mul]; exact Rat.mul_le_mul_of_nonneg_left (counted.prices_le den).2 h₀)
    (fun w _ => counted.counts w) checked.classes (fun z hz => even ▸ distance hz) (counted.counts (2 * h)) all hD
    (top := top)
  rwa [checked.count_eq, checked.every_eq] at this

/-- The bound as a number `x / y`, for the circuit itself: `x₁ / y₁` is a bound for the larger operators. -/
theorem classBound_le {c t x₁ y₁ x y : Nat} (tail : unionOk a den s top (larger h N) x₁ y₁ = true)
    (ok : aboveOk c t a den s h x₁ y₁ x y = true) :
    classBound ((1 : Rat) * ((a : Rat) / den)) ((1 : Rat) * ((s : Rat) / den)) h c t top N ≤ (x : Rat) / y := by
  have := unionOk_sound tail
  have := aboveOk_sound ok
  rw [classBound, Rat.one_mul, Rat.one_mul]
  grind

/-- **The upper bound from classes for the circuit itself**, as a number. -/
theorem Checked.own (checked : Checked G h win T lo hi 𝓐 e c p t) (counted : Cluster.Counted dets obs S G a s N)
    (distance : ∀ {z : Choice}, G.Logical z → d ≤ G.size z) (even : d = 2 * h)
    (all : Nat.beq p (Nat.mul (N (Nat.mul 2 h)) (binomial (Nat.mul 2 h) h)) = true)
    (noise : Symptoms C dets obs (priceOf S den)) (hD : MinWeight G D) {x₁ y₁ x y : Nat}
    (tail : unionOk a den s top (larger h N) x₁ y₁ = true) (ok : aboveOk c t a den s h x₁ y₁ x y = true) :
    C.ler D ≤ (x : Rat) / y := by
  have noise : Symptoms C dets obs fun i => (1 : Rat) * priceOf S den i := by simpa only [Rat.one_mul] using noise
  exact Rat.le_trans (checked.scaled counted distance even all (by decide) noise hD top) (classBound_le tail ok)

/-- **The upper bound for ties by majority for the circuit itself**, as a number. -/
theorem Checked.ownMajority (checked : Checked G h win T lo hi 𝓐 e c p t) (counted : Cluster.Counted dets obs S G a s N)
    (distance : ∀ {z : Choice}, G.Logical z → d ≤ G.size z) (even : d = 2 * h)
    (all : Nat.beq p (Nat.mul (N (Nat.mul 2 h)) (binomial (Nat.mul 2 h) h)) = true)
    (noise : Symptoms C dets obs (priceOf S den)) (hD : Majority G D) {x₁ y₁ x y : Nat}
    (tail : unionOk a den s top (larger h N) x₁ y₁ = true) (ok : aboveOk e t a den s h x₁ y₁ x y = true) :
    C.ler D ≤ (x : Rat) / y := by
  have noise : Symptoms C dets obs fun i => (1 : Rat) * priceOf S den i := by simpa only [Rat.one_mul] using noise
  exact Rat.le_trans (checked.scaledMajority counted distance even all (by decide) noise hD top) (classBound_le tail ok)

end

end Halves
end LerProof
