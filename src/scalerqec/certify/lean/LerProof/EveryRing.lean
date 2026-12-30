import LerProof.EveryTurn
import LerProof.EveryMask
import LerProof.EveryUnion
/-!
# All arcs at once: one product of two numbers

`look X k m` is a bound for all arcs that lose at most `m`, from a place whose number is `k` modulo `m`: a digit of `X`, if `m` is in a window, and `Λ · σ ^ m` outside of it.
One more error in all possible ways is one product `G · S · X` on the circle (`ring_digits`): `G` has the gaps up to `cut`, `S` the six kinds of steps.  Longer gaps are bounded by a
sum of powers (`turns_window`), and outside the window the powers alone are enough (`turns_all`).
-/
namespace LerProof.Memory
open DecoderProof

variable {W : Weights} {d r : Nat}

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

/-! ## Powers with a sign -/

/-- `σ ^ m`, with `τ = 1 / σ`. -/
def raise (σ τ : Rat) (m : Int) : Rat := if 0 ≤ m then σ ^ m.toNat else τ ^ (-m).toNat

section
variable {σ τ : Rat} (inv : σ * τ = 1)
include inv

theorem raise_succ (m : Int) : raise σ τ (m + 1) = raise σ τ m * σ := by
  unfold raise
  by_cases h : 0 ≤ m
  · rw [if_pos (by omega), if_pos h, show (m + 1).toNat = m.toNat + 1 by omega, Rat.pow_succ]
  · rw [if_neg h, show (-m).toNat = (-(m + 1)).toNat + 1 by omega, Rat.pow_succ, Rat.mul_assoc, Rat.mul_comm τ, inv, Rat.mul_one]
    by_cases h' : 0 ≤ m + 1
    · rw [if_pos h', show (m + 1).toNat = 0 by omega, show (-(m + 1)).toNat = 0 by omega, Rat.pow_zero, Rat.pow_zero]
    · rw [if_neg h']

theorem raise_add (m : Int) (n : Nat) : raise σ τ (m + n) = raise σ τ m * σ ^ n := by
  induction n with
  | zero => rw [Rat.pow_zero, Rat.mul_one]; congr 1; omega
  | succ n ih => rw [show m + ((n + 1 : Nat) : Int) = m + n + 1 by omega, raise_succ inv, ih, Rat.pow_succ, Rat.mul_assoc]

theorem raise_sub (m : Int) (n : Nat) : raise σ τ (m - n) = raise σ τ m * τ ^ n := by
  have := raise_add inv (m - n) n
  rw [show m - n + (n : Int) = m by omega] at this
  have one : σ ^ n * τ ^ n = 1 := by rw [← mul_pow, inv, one_pow']
  rw [this, Rat.mul_assoc, one, Rat.mul_one]

/-- After a gap and an error. -/
theorem raise_step (m : Int) (g w : Nat) : raise σ τ (m - g + w) = raise σ τ m * τ ^ g * σ ^ w := by rw [raise_add inv, raise_sub inv]
end

theorem raise_nonneg {σ τ : Rat} (σ₀ : 0 ≤ σ) (τ₀ : 0 ≤ τ) (m : Int) : 0 ≤ raise σ τ m := by
  unfold raise; split; exact Rat.pow_nonneg σ₀; exact Rat.pow_nonneg τ₀

/-! ## Displacements -/

/-- Displacements up to `D` levels and columns and `Z` layers. -/
def offsets (D Z : Nat) : List (Int × Int × Int) := (List.range (2 * D + 1)).flatMap fun i : Nat => (List.range (2 * D + 1)).flatMap fun j : Nat =>
  (List.range (2 * Z + 1)).map fun l : Nat => ((i : Int) - D, (j : Int) - D, (l : Int) - Z)

theorem rsum_offsets (D Z : Nat) (f : Int × Int × Int → Rat) : rsum (offsets D Z) f = rsum (List.range (2 * D + 1)) fun i : Nat => rsum (List.range (2 * D + 1)) fun j : Nat =>
    rsum (List.range (2 * Z + 1)) fun l : Nat => f ((i : Int) - D, (j : Int) - D, (l : Int) - Z) := by
  rw [offsets, rsum_flatMap]
  refine rsum_congr fun i _ => ?_
  rw [rsum_flatMap]
  exact rsum_congr fun j _ => rsum_map _ _ _

theorem mem_offsets {D Z : Nat} {x y z : Int} (hx : x.natAbs ≤ D) (hy : y.natAbs ≤ D) (hz : z.natAbs ≤ Z) : (x, y, z) ∈ offsets D Z :=
  List.mem_flatMap.2 ⟨(x + D).toNat, List.mem_range.2 (by omega), List.mem_flatMap.2 ⟨(y + D).toNat, List.mem_range.2 (by omega),
    List.mem_map.2 ⟨(z + Z).toNat, List.mem_range.2 (by omega), Prod.ext (by simp only; omega) (Prod.ext (by simp only; omega) (by simp only; omega))⟩⟩⟩

/-- What a displacement weighs. -/
def Weights.gapOf (W : Weights) (v : Int × Int × Int) : Nat := W.gap v.1 v.2.1 v.2.2

theorem pow_down {τ : Rat} (τ₀ : 0 ≤ τ) (τ₁ : τ ≤ 1) {m n : Nat} (h : m ≤ n) : τ ^ n ≤ τ ^ m := by
  obtain ⟨k, rfl⟩ : ∃ k, n = m + k := ⟨n - m, by omega⟩
  clear h
  induction k with
  | zero => exact Rat.le_refl
  | succ k ih =>
    have := Rat.mul_le_mul_of_nonneg_left τ₁ (Rat.pow_nonneg (n := m + k) τ₀)
    rw [← Nat.add_assoc, Rat.pow_succ]; grind

/-- A geometric sum. -/
theorem geometric {t u ω : Rat} (t₀ : 0 ≤ t) (h : u ≤ ω * (1 - t)) (ω₀ : 0 ≤ ω) (n : Nat) : rsum (List.range n) (fun j => u * t ^ j) ≤ ω := by
  have : rsum (List.range n) (fun j => u * t ^ j) + ω * t ^ n ≤ ω := by
    induction n with
    | zero => rw [List.range_zero, rsum_nil, Rat.pow_zero]; grind
    | succ n ih =>
      rw [List.range_succ, rsum_append, rsum_cons, rsum_nil, Rat.add_zero, Rat.pow_succ]
      have := Rat.mul_le_mul_of_nonneg_right h (Rat.pow_nonneg (n := n) t₀)
      grind
  have := Rat.mul_nonneg ω₀ (Rat.pow_nonneg (n := n) t₀)
  grind

/-- **Layers far away** count little. -/
theorem offsets_far {D Z J : Nat} (hZ : Z ≤ J) {f : Int × Int × Int → Rat} {τ ω : Rat} (τ₀ : 0 ≤ τ) (τ₁ : τ ≤ 1) (ω₀ : 0 ≤ ω) (hω : τ ^ (W.time * (Z + 1)) ≤ ω * (1 - τ ^ W.time))
    (small : ∀ v, f v ≤ τ ^ W.gapOf v) : rsum (offsets D J) f ≤ rsum (offsets D Z) f + ((2 * D + 1) * (2 * D + 1) : Nat) * (2 * ω) := by
  have far (x y z : Int) : f (x, y, z) ≤ τ ^ (W.time * z.natAbs) := Rat.le_trans (small _) (pow_down τ₀ τ₁ (Weights.time_gap x y z))
  have tail (x y : Int) (n : Nat) : rsum (List.range n) (fun j : Nat => f (x, y, Z + 1 + j) + f (x, y, -(Z + 1 + j))) ≤ 2 * ω := by
    have one := geometric (t := τ ^ W.time) (u := τ ^ (W.time * (Z + 1))) (ω := ω) (Rat.pow_nonneg τ₀) hω ω₀ n
    have two : rsum (List.range n) (fun j : Nat => f (x, y, Z + 1 + j) + f (x, y, -(Z + 1 + j))) ≤ rsum (List.range n) fun j => 2 * (τ ^ (W.time * (Z + 1)) * (τ ^ W.time) ^ j) := by
      refine rsum_le fun j _ => ?_
      have a := far x y (Z + 1 + j)
      have b := far x y (-(Z + 1 + j))
      have e : τ ^ (W.time * (Z + 1)) * (τ ^ W.time) ^ j = τ ^ (W.time * (Z + 1 + j)) := by rw [← pow_mul', ← pow_add, ← Nat.mul_add]
      rw [e]
      rw [show ((Z : Int) + 1 + j).natAbs = Z + 1 + j by omega] at a
      rw [show (-((Z : Int) + 1 + j)).natAbs = Z + 1 + j by omega] at b
      grind
    rw [rsum_mul] at two; grind
  rw [rsum_offsets, rsum_offsets]
  have count : ∀ (n : Nat) (a : Nat → Rat) (b : Nat → Rat) (c : Rat), (∀ i, a i ≤ b i + c) → rsum (List.range n) a ≤ rsum (List.range n) b + n * c := by
    intro n a b c h
    induction n with
    | zero => rw [List.range_zero, rsum_nil, rsum_nil, show ((0 : Nat) : Rat) = 0 from rfl]; grind
    | succ n ih =>
      rw [List.range_succ, rsum_append, rsum_append, rsum_cons, rsum_cons, rsum_nil, rsum_nil, Rat.natCast_add, show ((1 : Nat) : Rat) = 1 from rfl]
      have := h n; grind
  rw [Rat.natCast_mul, Rat.mul_assoc]
  refine count _ _ _ _ fun i => count _ _ _ _ fun j => ?_
  have := layers_split hZ (h := fun z => f ((i : Int) - D, (j : Int) - D, z))
  rw [this]
  exact Rat.add_le_add_left.2 (tail _ _ _)
where
  pow_mul' {τ : Rat} (a b : Nat) : τ ^ (a * b) = (τ ^ a) ^ b := by
    induction b with
    | zero => rw [Nat.mul_zero, Rat.pow_zero, Rat.pow_zero]
    | succ b ih => rw [Nat.mul_succ, pow_add, ih, Rat.pow_succ]

/-! ## One product for one more error -/

/-- How places are numbered, and how large the numbers are: the place `(l, a, b)` has the number `α l + β a + γ b` modulo `m`; the window has the losses from `-low` on, less than
`size - low`; gaps up to `cut` and `layers` layers are counted one by one. -/
structure Frame where
  bits : Nat
  m : Nat
  α : Nat
  β : Nat
  γ : Nat
  low : Nat
  size : Nat
  cut : Nat
  layers : Nat

namespace Frame
variable (F : Frame)
/-- The digits are in base `2 ^ bits`. -/
def E : Nat := 2 ^ F.bits
/-- So many digits has a row. -/
def len (W : Weights) : Nat := F.cut + F.size + W.top + 1
/-- The number of a displacement. -/
def num (v : Int × Int × Int) : Int := F.α * v.1 + F.β * v.2.1 + F.γ * v.2.2
/-- The number of a place. -/
def spot (P : Point) : Int := phi F.α F.β F.γ P
end Frame

/-- The gaps from `ρ` up to `cut`, each as one term. -/
def gapTerms (W : Weights) (F : Frame) (D ρ : Nat) (f : Nat → Nat) : Nat :=
  nsum (offsets D F.layers) fun v => if ρ ≤ W.gapOf v ∧ W.gapOf v ≤ F.cut then f (pos (F.len W) F.m (F.num v) (W.gapOf v + 1)) else 0

/-- The six kinds of steps in both directions, each with its price. -/
def stepTerms (W : Weights) (F : Frame) (fees : List Nat) (f : Nat → Nat) : Nat :=
  nsum kinds fun δ => feeOf fees δ * (f (pos (F.len W) F.m (-F.spot δ) (W.top - W.kind δ)) + f (pos (F.len W) F.m (F.spot δ) (W.top - W.kind δ)))

theorem nsum_mono {β : Type} {l : List β} {f g : β → Nat} (h : ∀ a ∈ l, f a ≤ g a) : nsum l f ≤ nsum l g := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons a l ih => rw [nsum_cons, nsum_cons]; exact Nat.add_le_add (h a List.mem_cons_self) (ih fun b hb => h b (List.mem_cons_of_mem _ hb))

theorem gapTerms_mono {F : Frame} {D ρ : Nat} {f g : Nat → Nat} (h : ∀ i, f i ≤ g i) : gapTerms W F D ρ f ≤ gapTerms W F D ρ g :=
  nsum_mono fun v _ => by split; exact h _; exact Nat.le_refl _

theorem stepTerms_mono {F : Frame} {fees : List Nat} {f g : Nat → Nat} (h : ∀ i, f i ≤ g i) : stepTerms W F fees f ≤ stepTerms W F fees g :=
  nsum_mono fun _ _ => Nat.mul_le_mul_left _ (Nat.add_le_add (h _) (h _))

/-- One digit of `X`, found at the position that fits. -/
theorem row_fits {E n X p κ j : Nat} (hj : j < n) (h : (κ + j) % n = p) : dig E X j ≤ row E n X fun j => if (κ + j) % n = p then 1 else 0 := by
  have : dig E X j * (if (κ + j) % n = p then 1 else 0) ≤ _ := le_nsum (l := List.range n) (f := fun j => dig E X j * if (κ + j) % n = p then 1 else 0) (List.mem_range.2 hj)
  rwa [if_pos h, Nat.mul_one] at this

/-- **One digit of the product has all ways with one more error.** -/
theorem ring_digits {F : Frame} {fees : List Nat} {D ρ G S X : Nat} (hm : 0 < F.m) (tops : ∀ δ ∈ kinds, W.kind δ ≤ W.top)
    (hG : Over F.E (F.len W * F.m) G (gapTerms W F D ρ)) (hS : Over F.E (F.len W * F.m) S (stepTerms W F fees)) (hX : X < F.E ^ (F.len W * F.m))
    (few : bulk F.E (F.len W * F.m) G * bulk F.E (F.len W * F.m) S + 1 < F.E)
    (few' : bulk F.E (F.len W * F.m) G * bulk F.E (F.len W * F.m) S * bulk F.E (F.len W * F.m) X + 1 < F.E) (k : Int) {i : Nat} (low : F.cut ≤ i) (high : i + W.top + 1 < F.len W) :
    (nsum (offsets D F.layers) fun v => if ρ ≤ W.gapOf v ∧ W.gapOf v ≤ F.cut then nsum kinds fun δ => feeOf fees δ *
        (dig F.E X (pos (F.len W) F.m (k - F.num v + F.spot δ) (i - W.gapOf v + W.kind δ)) + dig F.E X (pos (F.len W) F.m (k - F.num v - F.spot δ) (i - W.gapOf v + W.kind δ))) else 0) ≤
      dig F.E (turnMul F.E (F.len W * F.m) (turnMul F.E (F.len W * F.m) G S) X) (pos (F.len W) F.m k (i + W.top + 1)) := by
  have hlen : 0 < F.len W := by omega
  have hn : 0 < F.len W * F.m := Nat.mul_pos hlen hm
  have one := hG.mul hS few hn fun _ _ h => gapTerms_mono h
  have two := one.mul (Over.refl hX) (by rw [bulk_mul hG.1 hS.1 few]; exact few') hn fun _ _ h => gapTerms_mono fun _ => stepTerms_mono fun _ => h _
  refine Nat.le_trans ?_ (two.digit (pos_lt hm k high))
  refine nsum_mono fun v _ => ?_
  split
  · next g =>
    refine nsum_mono fun δ hδ => Nat.mul_le_mul_left _ ?_
    have := tops δ hδ
    have fit (e : Int) : dig F.E X (pos (F.len W) F.m (k - F.num v + e) (i - W.gapOf v + W.kind δ)) ≤ row F.E (F.len W * F.m) X fun j =>
        if ((pos (F.len W) F.m (F.num v) (W.gapOf v + 1) + pos (F.len W) F.m (-e) (W.top - W.kind δ)) % (F.len W * F.m) + j) % (F.len W * F.m) = pos (F.len W) F.m k (i + W.top + 1) then 1 else 0 := by
      refine row_fits (pos_lt hm _ (by omega)) ?_
      rw [pos_add hm _ _ (by omega), pos_add hm _ _ (by omega)]
      rw [show F.num v + -e + (k - F.num v + e) = k by omega, show W.gapOf v + 1 + (W.top - W.kind δ) + (i - W.gapOf v + W.kind δ) = i + W.top + 1 by omega]
    refine Nat.add_le_add (fit _) ?_
    have := fit (-F.spot δ)
    rwa [Int.neg_neg, ← Int.sub_eq_add_neg] at this
  · exact Nat.le_refl _

/-! ## The bound for all arcs -/

/-- **The bound for the arcs from a place with the number `k` that lose at most `m`**: a digit of `X`, in units of `1 / u`, or a power. -/
def look (W : Weights) (F : Frame) (X : Nat) (u Λ σ τ : Rat) (k : Int) (m : Int) : Rat :=
  if -(F.low : Int) ≤ m ∧ m < F.size - F.low then (dig F.E X (pos (F.len W) F.m k (m + F.low + F.cut).toNat) : Rat) / u else Λ * raise σ τ m

/-- One more error after the displacement `v`. -/
def turn (W : Weights) (F : Frame) (fees : List Nat) (x : Rat) (ψ : Int → Int → Rat) (k m : Int) (v : Int × Int × Int) : Rat :=
  x * rsum kinds fun δ => feeOf fees δ * (ψ (k - F.num v + F.spot δ) (m - W.gapOf v + W.kind δ) + ψ (k - F.num v - F.spot δ) (m - W.gapOf v + W.kind δ))

/-- What all steps together are worth. -/
def allSteps (W : Weights) (fees : List Nat) (σ : Rat) : Rat := rsum kinds fun δ => feeOf fees δ * (σ ^ W.kind δ + σ ^ W.kind δ)

theorem turn_power {F : Frame} {fees : List Nat} {x : Rat} (x₀ : 0 ≤ x) {ψ : Int → Int → Rat} {σ τ Λ : Rat} (inv : σ * τ = 1) (le : ∀ k m, ψ k m ≤ Λ * raise σ τ m) (k m : Int) (v : Int × Int × Int) :
    turn W F fees x ψ k m v ≤ x * allSteps W fees σ * (Λ * raise σ τ m) * τ ^ W.gapOf v := by
  have : rsum kinds (fun δ => (feeOf fees δ : Rat) * (ψ (k - F.num v + F.spot δ) (m - W.gapOf v + W.kind δ) + ψ (k - F.num v - F.spot δ) (m - W.gapOf v + W.kind δ))) ≤
      rsum kinds fun δ => (Λ * raise σ τ m * τ ^ W.gapOf v) * (feeOf fees δ * (σ ^ W.kind δ + σ ^ W.kind δ)) := by
    refine rsum_le fun δ _ => ?_
    have a := le (k - F.num v + F.spot δ) (m - W.gapOf v + W.kind δ)
    have b := le (k - F.num v - F.spot δ) (m - W.gapOf v + W.kind δ)
    rw [raise_step inv] at a b
    have := Rat.mul_le_mul_of_nonneg_left (add_le a b) (Rat.natCast_nonneg (a := feeOf fees δ))
    grind
  rw [rsum_mul] at this
  have := Rat.mul_le_mul_of_nonneg_left this x₀
  rw [turn, allSteps]; grind

/-- **All ways with one more error, outside the window or inside.** -/
theorem turns_all {F : Frame} {fees : List Nat} {x : Rat} (x₀ : 0 ≤ x) {ψ : Int → Int → Rat} {σ τ Λ Γ : Rat} (σ₀ : 0 ≤ σ) (τ₀ : 0 ≤ τ) (Λ₀ : 0 ≤ Λ) (inv : σ * τ = 1) (le : ∀ k m, ψ k m ≤ Λ * raise σ τ m)
    {D J : Nat} (hΓ : rsum (offsets D J) (fun v => τ ^ W.gapOf v) ≤ Γ) (k m : Int) :
    rsum (offsets D J) (turn W F fees x ψ k m) ≤ x * allSteps W fees σ * (Λ * raise σ τ m) * Γ := by
  refine Rat.le_trans (rsum_le fun v _ => turn_power x₀ inv le k m v) ?_
  rw [rsum_mul]
  refine Rat.mul_le_mul_of_nonneg_left hΓ (Rat.mul_nonneg (Rat.mul_nonneg x₀ ?_) (Rat.mul_nonneg Λ₀ (raise_nonneg σ₀ τ₀ m)))
  exact rsum_nonneg fun δ _ => Rat.mul_nonneg Rat.natCast_nonneg (Rat.add_nonneg (Rat.pow_nonneg σ₀) (Rat.pow_nonneg σ₀))

theorem turn_nonneg {F : Frame} {fees : List Nat} {x : Rat} (x₀ : 0 ≤ x) {ψ : Int → Int → Rat} (ψ₀ : ∀ k m, 0 ≤ ψ k m) (k m : Int) (v : Int × Int × Int) : 0 ≤ turn W F fees x ψ k m v :=
  Rat.mul_nonneg x₀ (rsum_nonneg fun _ _ => Rat.mul_nonneg Rat.natCast_nonneg (Rat.add_nonneg (ψ₀ ..) (ψ₀ ..)))

theorem offsets_cut {D Z J : Nat} (hZ : Z ≤ J) {f : Int × Int × Int → Rat} (none : ∀ x y z : Int, Z < z.natAbs → f (x, y, z) = 0) : rsum (offsets D J) f = rsum (offsets D Z) f := by
  rw [rsum_offsets, rsum_offsets]
  refine rsum_congr fun i _ => rsum_congr fun j _ => ?_
  rw [layers_split hZ (h := fun z => f ((i : Int) - D, (j : Int) - D, z)), rsum_congr (l := List.range (J - Z)) (g := fun _ => 0) fun l _ => ?_, rsum_zero, Rat.add_zero]
  rw [none _ _ _ (by omega), none _ _ _ (by omega)]; exact Rat.add_zero _

theorem look_nonneg {F : Frame} {X : Nat} {u Λ σ τ : Rat} (u₀ : 0 < u) (Λ₀ : 0 ≤ Λ) (σ₀ : 0 ≤ σ) (τ₀ : 0 ≤ τ) (k m : Int) : 0 ≤ look W F X u Λ σ τ k m := by
  unfold look; split
  · rw [Rat.div_def]; exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.2 u₀))
  · exact Rat.mul_nonneg Λ₀ (raise_nonneg σ₀ τ₀ m)

/-- Also next to the window a digit is large enough. -/
theorem look_le {F : Frame} {X : Nat} {u Λ σ τ : Rat} (u₀ : 0 < u)
    (band : ∀ (k : Int) (i : Nat), i < F.len W → i < F.cut ∨ F.cut + F.size ≤ i → Λ * raise σ τ ((i : Int) - F.cut - F.low) * u ≤ dig F.E X (pos (F.len W) F.m k i))
    {k m : Int} {i : Nat} (hi : i < F.len W) (hm : (i : Int) = m + F.low + F.cut) : look W F X u Λ σ τ k m ≤ dig F.E X (pos (F.len W) F.m k i) / u := by
  unfold look
  split
  · rw [show (m + F.low + F.cut).toNat = i by omega]; exact Rat.le_refl
  · have := band k i hi (by omega)
    rw [show (i : Int) - F.cut - F.low = m by omega] at this
    rw [Rat.div_def]
    have := Rat.mul_le_mul_of_nonneg_right this (Rat.le_of_lt (Rat.inv_pos.2 u₀))
    rwa [Rat.mul_assoc, Rat.mul_inv_cancel _ (Rat.ne_of_gt u₀), Rat.mul_one] at this

/-- **All ways with one more error, for a loss in the window**: one digit of the product, and little for the long gaps. -/
theorem turns_window {F : Frame} {fees : List Nat} {x : Rat} (x₀ : 0 ≤ x) {X Y ρ D J : Nat} {u Λ Λ' σ τ ε : Rat} (u₀ : 0 < u) (Λ₀ : 0 ≤ Λ) (Λ₁ : 0 ≤ Λ') (σ₀ : 0 ≤ σ) (τ₀ : 0 ≤ τ) (inv : σ * τ = 1)
    (le : ∀ k m, look W F X u Λ σ τ k m ≤ Λ' * raise σ τ m)
    (band : ∀ (k : Int) (i : Nat), i < F.len W → i < F.cut ∨ F.cut + F.size ≤ i → Λ * raise σ τ ((i : Int) - F.cut - F.low) * u ≤ dig F.E X (pos (F.len W) F.m k i))
    (tops : ∀ δ ∈ kinds, W.kind δ ≤ W.top) (hZ : F.layers ≤ J) (wide : F.cut < W.time * (F.layers + 1)) (hε : rsum (offsets D J) (fun v => if F.cut < W.gapOf v then τ ^ W.gapOf v else 0) ≤ ε)
    (digits : ∀ (k : Int) {i : Nat}, F.cut ≤ i → i + W.top + 1 < F.len W →
      (nsum (offsets D F.layers) fun v => if ρ ≤ W.gapOf v ∧ W.gapOf v ≤ F.cut then nsum kinds fun δ => feeOf fees δ *
        (dig F.E X (pos (F.len W) F.m (k - F.num v + F.spot δ) (i - W.gapOf v + W.kind δ)) + dig F.E X (pos (F.len W) F.m (k - F.num v - F.spot δ) (i - W.gapOf v + W.kind δ))) else 0) ≤
      dig F.E Y (pos (F.len W) F.m k (i + W.top + 1)))
    (k : Int) {m : Int} {i : Nat} (hi : (i : Int) = m + F.low + F.cut) (low : F.cut ≤ i) (high : i < F.cut + F.size) :
    rsum (offsets D J) (fun v => if ρ ≤ W.gapOf v then turn W F fees x (look W F X u Λ σ τ) k m v else 0) ≤
      x * (dig F.E Y (pos (F.len W) F.m k (i + W.top + 1)) / u) + x * allSteps W fees σ * (Λ' * raise σ τ m) * ε := by
  have look₀ := look_nonneg (W := W) (F := F) (X := X) u₀ Λ₀ σ₀ τ₀
  have turn₀ := turn_nonneg (W := W) (F := F) (fees := fees) x₀ look₀ k m
  have hlen : F.len W = F.cut + F.size + W.top + 1 := rfl
  have parts : rsum (offsets D J) (fun v => if ρ ≤ W.gapOf v then turn W F fees x (look W F X u Λ σ τ) k m v else 0) ≤
      rsum (offsets D J) (fun v => if ρ ≤ W.gapOf v ∧ W.gapOf v ≤ F.cut then turn W F fees x (look W F X u Λ σ τ) k m v else 0) +
        rsum (offsets D J) fun v => x * allSteps W fees σ * (Λ' * raise σ τ m) * if F.cut < W.gapOf v then τ ^ W.gapOf v else 0 := by
    rw [← rsum_add]
    refine rsum_le fun v _ => ?_
    have big := turn_power (W := W) (F := F) (fees := fees) x₀ inv le k m v
    have := turn₀ v
    by_cases a : ρ ≤ W.gapOf v
    · by_cases b : W.gapOf v ≤ F.cut
      · rw [if_pos a, if_pos ⟨a, b⟩, if_neg (by omega)]; grind
      · rw [if_pos a, if_neg fun h => b h.2, if_pos (by omega)]; grind
    · rw [if_neg a, if_neg fun h => a h.1]
      split
      · grind
      · grind
  refine Rat.le_trans parts (add_le ?_ ?_)
  · rw [offsets_cut hZ fun a b z hz => if_neg fun h => by
      have := Weights.time_gap (W := W) a b z
      have := Nat.mul_le_mul_left W.time (show F.layers + 1 ≤ z.natAbs by omega)
      have : W.gapOf (a, b, z) = W.gap a b z := rfl
      omega]
    have : rsum (offsets D F.layers) (fun v => if ρ ≤ W.gapOf v ∧ W.gapOf v ≤ F.cut then turn W F fees x (look W F X u Λ σ τ) k m v else 0) ≤
        rsum (offsets D F.layers) fun v => x / u * ((if ρ ≤ W.gapOf v ∧ W.gapOf v ≤ F.cut then nsum kinds fun δ => feeOf fees δ *
          (dig F.E X (pos (F.len W) F.m (k - F.num v + F.spot δ) (i - W.gapOf v + W.kind δ)) + dig F.E X (pos (F.len W) F.m (k - F.num v - F.spot δ) (i - W.gapOf v + W.kind δ))) else 0 : Nat) : Rat) := by
      refine rsum_le fun v _ => ?_
      split
      · next g =>
        rw [turn, nsum_cast, Rat.div_def, Rat.mul_assoc]
        refine Rat.mul_le_mul_of_nonneg_left ?_ x₀
        rw [← rsum_mul]
        refine rsum_le fun δ hδ => ?_
        have := tops δ hδ
        have a := look_le u₀ band (k := k - F.num v + F.spot δ) (m := m - W.gapOf v + W.kind δ) (i := i - W.gapOf v + W.kind δ) (by omega) (by omega)
        have b := look_le u₀ band (k := k - F.num v - F.spot δ) (m := m - W.gapOf v + W.kind δ) (i := i - W.gapOf v + W.kind δ) (by omega) (by omega)
        have := Rat.mul_le_mul_of_nonneg_left (add_le a b) (Rat.natCast_nonneg (a := feeOf fees δ))
        rw [Rat.natCast_mul, Rat.natCast_add]
        refine Rat.le_trans this (le_of_same ?_)
        simp only [Rat.div_def]; grind
      · rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.mul_zero]; exact Rat.le_refl
    refine Rat.le_trans this ?_
    rw [rsum_mul, ← nsum_cast]
    have xu : 0 ≤ x / u := by rw [Rat.div_def]; exact Rat.mul_nonneg x₀ (Rat.le_of_lt (Rat.inv_pos.2 u₀))
    refine Rat.le_trans (Rat.mul_le_mul_of_nonneg_left (Rat.natCast_le_natCast.2 (digits k low (by omega))) xu) (le_of_same ?_)
    simp only [Rat.div_def]; grind
  · rw [rsum_mul]
    refine Rat.mul_le_mul_of_nonneg_left hε (Rat.mul_nonneg (Rat.mul_nonneg x₀ ?_) (Rat.mul_nonneg Λ₁ (raise_nonneg σ₀ τ₀ m)))
    exact rsum_nonneg fun δ _ => Rat.mul_nonneg Rat.natCast_nonneg (Rat.add_nonneg (Rat.pow_nonneg σ₀) (Rat.pow_nonneg σ₀))
end LerProof.Memory
