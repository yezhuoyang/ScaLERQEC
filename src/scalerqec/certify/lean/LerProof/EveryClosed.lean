import LerProof.EveryRing
/-!
# When a row of digits is enough

`tours_le` asks for a function `H` that is not smaller than what the goal itself says (`base`) and one more error, followed by `H` again.  Here `H` is `heed X`, and this is a
comparison of digits: `den · base + Y + tail ≤ den · X` with `Y = G · S · X` (`Closed.enough`).  Outside of the window `H` is a power of the loss, `Λ · σ ^ m` with one `σ` for the
negative losses and a smaller one for the others (`cap`), and there it is a comparison of a few numbers (`Slope`).
-/
namespace LerProof.Memory
open DecoderProof

variable {W : Weights}

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

/-- `σ ^ m` for negative `m`, and `σ' ^ m` for the others. -/
def cap (σ τ σ' τ' : Rat) (m : Int) : Rat := if m < 0 then raise σ τ m else raise σ' τ' m

/-- **What the power `Λ · σ ^ m` has to fulfil**, so that one more error is not worth more than before. -/
structure Slope (W : Weights) (F : Frame) (D : Nat) (fees : List Nat) (den : Nat) (c₀ Λ t : Rat) (σ τ Γ ω ε : Rat) : Prop where
  τ₀ : 0 ≤ τ
  σ₁ : 1 ≤ σ
  inv : σ * τ = 1
  /-- What the layers far away count. -/
  ω₀ : 0 ≤ ω
  far : τ ^ (W.time * (F.layers + 1)) ≤ ω * (1 - τ ^ W.time)
  all : rsum (offsets D F.layers) (fun v => τ ^ W.gapOf v) + ((2 * D + 1) * (2 * D + 1) : Nat) * (2 * ω) ≤ Γ
  room : c₀ + 1 / den * allSteps W fees σ * Λ * Γ ≤ Λ
  /-- What the gaps count that are longer than `cut`. -/
  rest : τ ^ (F.cut + 1) * (offsets D F.layers).length + ((2 * D + 1) * (2 * D + 1) : Nat) * (2 * ω) ≤ ε
  long : allSteps W fees σ * ε ≤ t

namespace Slope
variable {F : Frame} {D : Nat} {fees : List Nat} {den : Nat} {c₀ Λ t σ τ Γ ω ε : Rat} (S : Slope W F D fees den c₀ Λ t σ τ Γ ω ε)
include S

theorem σ₀ : 0 ≤ σ := Rat.le_trans (by decide) S.σ₁

theorem τ₁ : τ ≤ 1 := by
  have := Rat.mul_le_mul_of_nonneg_right S.σ₁ S.τ₀
  rw [S.inv] at this; grind

/-- All gaps together. -/
theorem gaps {J : Nat} (hJ : F.layers ≤ J) : rsum (offsets D J) (fun v => τ ^ W.gapOf v) ≤ Γ :=
  Rat.le_trans (offsets_far hJ S.τ₀ S.τ₁ S.ω₀ S.far fun _ => Rat.le_refl) S.all

/-- The gaps that are not counted one by one. -/
theorem others {J : Nat} (hJ : F.layers ≤ J) : rsum (offsets D J) (fun v => if F.cut < W.gapOf v then τ ^ W.gapOf v else 0) ≤ ε := by
  refine Rat.le_trans (Rat.le_trans (offsets_far hJ S.τ₀ S.τ₁ S.ω₀ S.far fun v => ?_) (add_le ?_ Rat.le_refl)) S.rest
  · split; exact Rat.le_refl; exact Rat.pow_nonneg S.τ₀
  · have : ∀ l : List (Int × Int × Int), rsum l (fun v => if F.cut < W.gapOf v then τ ^ W.gapOf v else 0) ≤ τ ^ (F.cut + 1) * l.length := by
      intro l
      induction l with
      | nil => rw [rsum_nil, List.length_nil, show ((0 : Nat) : Rat) = 0 from rfl, Rat.mul_zero]; exact Rat.le_refl
      | cons v l ih =>
        have p₀ : 0 ≤ τ ^ (F.cut + 1) := Rat.pow_nonneg S.τ₀
        have one : (if F.cut < W.gapOf v then τ ^ W.gapOf v else 0) ≤ τ ^ (F.cut + 1) := by
          split
          · next h => exact pow_down S.τ₀ S.τ₁ h
          · exact p₀
        rw [rsum_cons, List.length_cons, Rat.natCast_add, show ((1 : Nat) : Rat) = 1 from rfl]
        grind
    exact this _
end Slope

theorem raise_mono {σ τ σ' τ' : Rat} (le : σ' ≤ σ) (σ₀ : 0 ≤ σ') (τ₀ : 0 ≤ τ) (back : τ ≤ τ') (m : Int) : (0 ≤ m → raise σ' τ' m ≤ raise σ τ m) ∧ (m < 0 → raise σ τ m ≤ raise σ' τ' m) := by
  have pow {a b : Rat} (a₀ : 0 ≤ a) (h : a ≤ b) (n : Nat) : a ^ n ≤ b ^ n := by
    induction n with
    | zero => rw [Rat.pow_zero, Rat.pow_zero]; exact Rat.le_refl
    | succ n ih =>
      rw [Rat.pow_succ, Rat.pow_succ]
      exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_left h (Rat.pow_nonneg a₀)) (Rat.mul_le_mul_of_nonneg_right ih (Rat.le_trans a₀ h))
  constructor <;> intro h <;> unfold raise
  · rw [if_pos h, if_pos h]; exact pow σ₀ le _
  · rw [if_neg (by omega), if_neg (by omega)]; exact pow τ₀ back _

/-- **What the kernel checks of `X`.** `1 / den` is the unit of the prices and `1 / u` the unit of the digits. -/
structure Closed (W : Weights) (F : Frame) (D : Nat) (fees : List Nat) (den u X : Nat) (c₀ Λ t : Rat) (σ τ Γ ω ε σ' τ' Γ' ω' ε' : Rat) (base : Int → Int → Rat) : Prop where
  lower : Slope W F D fees den c₀ Λ t σ τ Γ ω ε
  upper : Slope W F D fees den c₀ Λ t σ' τ' Γ' ω' ε'
  steeper : σ' ≤ σ
  den₀ : 0 < den
  u₀ : 0 < u
  Λ₀ : 0 ≤ Λ
  tops : ∀ δ ∈ kinds, W.kind δ ≤ W.top
  wide : F.cut < W.time * (F.layers + 1)
  outside : ∀ k m, base k m ≤ c₀ * cap σ τ σ' τ' m
  /-- The digits next to the window. -/
  band : ∀ (k : Int) (i : Nat), i < F.len W → i < F.cut ∨ F.cut + F.size ≤ i → Λ * cap σ τ σ' τ' ((i : Int) - F.cut - F.low) * u ≤ dig F.E X (pos (F.len W) F.m k i)
  below : ∀ (k : Int) (i : Nat), F.cut ≤ i → i < F.cut + F.size → (dig F.E X (pos (F.len W) F.m k i) : Rat) ≤ Λ * cap σ τ σ' τ' ((i : Int) - F.cut - F.low) * u

namespace Closed
variable {F : Frame} {D : Nat} {fees : List Nat} {den u X : Nat} {c₀ Λ t σ τ Γ ω ε σ' τ' Γ' ω' ε' : Rat} {base : Int → Int → Rat}
  (C : Closed W F D fees den u X c₀ Λ t σ τ Γ ω ε σ' τ' Γ' ω' ε' base)
include C

theorem uq : (0 : Rat) < u := by exact_mod_cast C.u₀

theorem unit : (0 : Rat) ≤ 1 / den := by rw [Rat.div_def, Rat.one_mul]; exact Rat.le_of_lt (Rat.inv_pos.2 (by exact_mod_cast C.den₀))

theorem cap_le (m : Int) : cap σ τ σ' τ' m ≤ raise σ τ m ∧ cap σ τ σ' τ' m ≤ raise σ' τ' m := by
  have back : τ ≤ τ' := by
    have a := Rat.mul_le_mul_of_nonneg_right C.steeper (Rat.mul_nonneg C.lower.τ₀ C.upper.τ₀)
    have b := C.lower.inv
    have c := C.upper.inv
    rw [show σ' * (τ * τ') = σ' * τ' * τ by grind, show σ * (τ * τ') = σ * τ * τ' by grind, b, c] at a
    grind
  have := raise_mono C.steeper C.upper.σ₀ C.lower.τ₀ back m
  unfold cap
  split
  · next h => exact ⟨Rat.le_refl, this.2 h⟩
  · next h => exact ⟨this.1 (by omega), Rat.le_refl⟩

theorem cap₀ (m : Int) : 0 ≤ cap σ τ σ' τ' m := by
  unfold cap; split
  · exact raise_nonneg C.lower.σ₀ C.lower.τ₀ m
  · exact raise_nonneg C.upper.σ₀ C.upper.τ₀ m

theorem g₀ (m : Int) : 0 ≤ Λ * cap σ τ σ' τ' m := Rat.mul_nonneg C.Λ₀ (C.cap₀ m)

theorem heed_cap (k m : Int) : heed W F X u (fun m => Λ * cap σ τ σ' τ' m) k m ≤ Λ * cap σ τ σ' τ' m := by
  unfold heed
  split
  · next h =>
    have := C.below k (m + F.low + F.cut).toNat (by omega) (by omega)
    rw [show (((m + F.low + F.cut).toNat : Nat) : Int) - F.cut - F.low = m by omega] at this
    have := Rat.mul_le_mul_of_nonneg_right this (Rat.le_of_lt (Rat.inv_pos.2 C.uq))
    rwa [Rat.mul_assoc _ (u : Rat), Rat.mul_inv_cancel _ (Rat.ne_of_gt C.uq), Rat.mul_one, ← Rat.div_def] at this
  · exact Rat.le_refl

theorem look₀ (k m : Int) : 0 ≤ heed W F X u (fun m => Λ * cap σ τ σ' τ' m) k m := heed_nonneg C.uq C.g₀ k m

/-- **One more error, for a loss in the window**: a digit of the product, and little for the long gaps. -/
theorem inside {Y ρ J : Nat} (hJ : F.layers ≤ J)
    (digits : ∀ (k : Int) {i : Nat}, F.cut ≤ i → i + W.top + 1 < F.len W →
      (nsum (offsets D F.layers) fun v => if ρ ≤ W.gapOf v ∧ W.gapOf v ≤ F.cut then nsum kinds fun δ => feeOf fees δ *
        (dig F.E X (pos (F.len W) F.m (k - F.num v + F.spot δ) (i - W.gapOf v + W.kind δ)) + dig F.E X (pos (F.len W) F.m (k - F.num v - F.spot δ) (i - W.gapOf v + W.kind δ))) else 0) ≤
      dig F.E Y (pos (F.len W) F.m k (i + W.top + 1)))
    (k : Int) {m : Int} {i : Nat} (hi : (i : Int) = m + F.low + F.cut) (low : F.cut ≤ i) (high : i < F.cut + F.size) :
    rsum (offsets D J) (fun v => if ρ ≤ W.gapOf v then turn W F fees (1 / den) (heed W F X u fun m => Λ * cap σ τ σ' τ' m) k m v else 0) ≤
      1 / den * (dig F.E Y (pos (F.len W) F.m k (i + W.top + 1)) / u) + 1 / den * (t * (Λ * cap σ τ σ' τ' m)) := by
  have tail {A ε c : Rat} (long : A * ε ≤ t) (c₀ : 0 ≤ Λ * c) : 1 / (den : Rat) * A * (Λ * c) * ε ≤ 1 / den * (t * (Λ * c)) := by
    have := Rat.mul_le_mul_of_nonneg_left (Rat.mul_le_mul_of_nonneg_right long c₀) C.unit
    grind
  by_cases h : m < 0
  · have same : cap σ τ σ' τ' m = raise σ τ m := if_pos h
    have := turns_window (W := W) (F := F) (fees := fees) C.unit (X := X) (Y := Y) (ρ := ρ) (D := D) (J := J) (u := u) (Λ := Λ) (σ := σ) (τ := τ) (ε := ε) C.uq C.g₀ C.Λ₀ C.lower.σ₀ C.lower.τ₀
      C.lower.inv (fun k m => Rat.le_trans (C.heed_cap k m) (Rat.mul_le_mul_of_nonneg_left (C.cap_le m).1 C.Λ₀)) C.band C.tops hJ C.wide (C.lower.others hJ) digits k hi low high
    have g := C.g₀ m
    rw [same] at g ⊢
    exact Rat.le_trans this (add_le Rat.le_refl (tail C.lower.long g))
  · have same : cap σ τ σ' τ' m = raise σ' τ' m := if_neg h
    have := turns_window (W := W) (F := F) (fees := fees) C.unit (X := X) (Y := Y) (ρ := ρ) (D := D) (J := J) (u := u) (Λ := Λ) (σ := σ') (τ := τ') (ε := ε') C.uq C.g₀ C.Λ₀ C.upper.σ₀ C.upper.τ₀
      C.upper.inv (fun k m => Rat.le_trans (C.heed_cap k m) (Rat.mul_le_mul_of_nonneg_left (C.cap_le m).2 C.Λ₀)) C.band C.tops hJ C.wide (C.upper.others hJ) digits k hi low high
    have g := C.g₀ m
    rw [same] at g ⊢
    exact Rat.le_trans this (add_le Rat.le_refl (tail C.upper.long g))

/-- **`heed X` is enough** (`tours_le`), if the digits are. -/
theorem enough {Y J : Nat} (hJ : F.layers ≤ J)
    (digits : ∀ (k : Int) {i : Nat}, F.cut ≤ i → i + W.top + 1 < F.len W →
      (nsum (offsets D F.layers) fun v => if 0 ≤ W.gapOf v ∧ W.gapOf v ≤ F.cut then nsum kinds fun δ => feeOf fees δ *
        (dig F.E X (pos (F.len W) F.m (k - F.num v + F.spot δ) (i - W.gapOf v + W.kind δ)) + dig F.E X (pos (F.len W) F.m (k - F.num v - F.spot δ) (i - W.gapOf v + W.kind δ))) else 0) ≤
      dig F.E Y (pos (F.len W) F.m k (i + W.top + 1)))
    (window : ∀ (k : Int) (i : Nat), F.cut ≤ i → i < F.cut + F.size → base k ((i : Int) - F.cut - F.low) * (den * u) + dig F.E Y (pos (F.len W) F.m k (i + W.top + 1)) +
      t * (Λ * cap σ τ σ' τ' ((i : Int) - F.cut - F.low)) * u ≤ den * dig F.E X (pos (F.len W) F.m k i)) (k m : Int) :
    base k m + rsum (offsets D J) (turn W F fees (1 / den) (heed W F X u fun m => Λ * cap σ τ σ' τ' m) k m) ≤ heed W F X u (fun m => Λ * cap σ τ σ' τ' m) k m := by
  have u₀ := C.uq
  have x₀ := C.unit
  have dq : (0 : Rat) < den := by exact_mod_cast C.den₀
  by_cases h : -(F.low : Int) ≤ m ∧ m < F.size - F.low
  · obtain ⟨i, hi⟩ : ∃ i : Nat, (i : Int) = m + F.low + F.cut := ⟨(m + F.low + F.cut).toNat, by omega⟩
    have here := window k i (by omega) (by omega)
    have turns := C.inside (ρ := 0) hJ digits k hi (by omega) (by omega)
    simp only [Nat.zero_le, if_true] at turns
    rw [show (i : Int) - F.cut - F.low = m by omega] at here
    have goal : heed W F X u (fun m => Λ * cap σ τ σ' τ' m) k m = dig F.E X (pos (F.len W) F.m k i) / u := by
      unfold heed; rw [if_pos h, show (m + F.low + F.cut).toNat = i by omega]
    rw [goal]
    refine Rat.le_trans (Rat.add_le_add_left.2 turns) ?_
    generalize base k m = B at *
    generalize t * (Λ * cap σ τ σ' τ' m) = T at *
    generalize (dig F.E Y (pos (F.len W) F.m k (i + W.top + 1)) : Rat) = y at *
    generalize (dig F.E X (pos (F.len W) F.m k i) : Rat) = z at *
    have scaled := Rat.mul_le_mul_of_nonneg_right here (Rat.mul_nonneg x₀ (Rat.le_of_lt (Rat.inv_pos.2 u₀)))
    have a : (den : Rat) * (1 / den) = 1 := by rw [Rat.div_def, Rat.one_mul]; exact Rat.mul_inv_cancel _ (Rat.ne_of_gt dq)
    have b : (u : Rat) * (u : Rat)⁻¹ = 1 := Rat.mul_inv_cancel _ (Rat.ne_of_gt u₀)
    generalize (1 : Rat) / den = q at *
    simp only [Rat.div_def]
    generalize (u : Rat)⁻¹ = w at *
    have l : (B * (den * u) + y + T * u) * (q * w) = B * (den * q) * (u * w) + q * (y * w) + q * T * (u * w) := by grind
    have r : (den : Rat) * z * (q * w) = z * w * (den * q) := by grind
    rw [l, r, a, b] at scaled
    grind
  · have goal : heed W F X u (fun m => Λ * cap σ τ σ' τ' m) k m = Λ * cap σ τ σ' τ' m := by unfold heed; rw [if_neg h]
    rw [goal]
    have a := C.outside k m
    by_cases h : m < 0
    · have same : cap σ τ σ' τ' m = raise σ τ m := if_pos h
      have b := turns_all (W := W) (F := F) (fees := fees) x₀ C.lower.σ₀ C.lower.τ₀ C.Λ₀ C.lower.inv (fun k m => Rat.le_trans (C.heed_cap k m) (Rat.mul_le_mul_of_nonneg_left (C.cap_le m).1 C.Λ₀)) (C.lower.gaps hJ) k m
      have c := Rat.mul_le_mul_of_nonneg_right C.lower.room (raise_nonneg C.lower.σ₀ C.lower.τ₀ m)
      rw [same] at a ⊢
      refine Rat.le_trans (add_le a b) (Rat.le_trans (le_of_same ?_) c)
      grind
    · have same : cap σ τ σ' τ' m = raise σ' τ' m := if_neg h
      have b := turns_all (W := W) (F := F) (fees := fees) x₀ C.upper.σ₀ C.upper.τ₀ C.Λ₀ C.upper.inv (fun k m => Rat.le_trans (C.heed_cap k m) (Rat.mul_le_mul_of_nonneg_left (C.cap_le m).2 C.Λ₀)) (C.upper.gaps hJ) k m
      have c := Rat.mul_le_mul_of_nonneg_right C.upper.room (raise_nonneg C.upper.σ₀ C.upper.τ₀ m)
      rw [same] at a ⊢
      refine Rat.le_trans (add_le a b) (Rat.le_trans (le_of_same ?_) c)
      grind
end Closed
end LerProof.Memory
