import LerProof.EveryRun
/-!
# The arcs to a place and to a side

`run_ring` knows places only by their numbers.  Here this becomes a bound for the lists `arcs` of the graph (`arcs_ring`), for each goal of which `base` says enough: a place of the curve
(`aim`), or a side (`shore`).  The way to the far side is the way to the near side in a mirror.
-/
namespace LerProof.Memory
open DecoderProof

variable {W : Weights} {d r : Nat}

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

/-! ## In a mirror -/

theorem mirror_row (J : Nat) (h : Int → Rat) : rsum (List.range (2 * J + 1)) (fun j : Nat => h (-(j - J))) = rsum (List.range (2 * J + 1)) fun j : Nat => h (j - J) := by
  rw [layers_split (Nat.zero_le J), layers_split (h := fun z => h (-z)) (Nat.zero_le J)]
  congr 1
  refine rsum_congr fun j _ => ?_
  rw [Int.neg_neg, Rat.add_comm]

theorem mirror_offsets (D J : Nat) (f : Int × Int × Int → Rat) : rsum (offsets D J) (fun v => f (-v.1, -v.2.1, -v.2.2)) = rsum (offsets D J) f := by
  rw [rsum_offsets, rsum_offsets, ← mirror_row D fun x => rsum (List.range (2 * D + 1)) fun j : Nat => rsum (List.range (2 * J + 1)) fun l : Nat => f (x, (j : Int) - D, (l : Int) - J)]
  refine rsum_congr fun i _ => ?_
  rw [← mirror_row D fun y => rsum (List.range (2 * J + 1)) fun l : Nat => f (-((i : Int) - D), y, (l : Int) - J)]
  refine rsum_congr fun j _ => ?_
  exact mirror_row J fun z => f (-((i : Int) - D), -((j : Int) - D), z)

/-- More layers. -/
theorem offsets_more {D Z J : Nat} (hZ : Z ≤ J) {f : Int × Int × Int → Rat} (f₀ : ∀ v, 0 ≤ f v) : rsum (offsets D Z) f ≤ rsum (offsets D J) f := by
  rw [rsum_offsets, rsum_offsets]
  refine rsum_le fun i _ => rsum_le fun j _ => ?_
  rw [layers_split hZ (h := fun z => f ((i : Int) - D, (j : Int) - D, z))]
  have := rsum_nonneg (l := List.range (J - Z)) (f := fun l : Nat => f ((i : Int) - D, (j : Int) - D, Z + 1 + l) + f ((i : Int) - D, (j : Int) - D, -(Z + 1 + l))) fun _ _ => Rat.add_nonneg (f₀ _) (f₀ _)
  grind

/-! ## From numbers to places -/

/-- The number of a place, seen from the goal: forward or in a mirror. -/
def sight (F : Frame) (back : Bool) (c : Int) (P : Point) : Int := if back then c - F.spot P else c + F.spot P

namespace Plan
variable {P : Plan} {fees : List Nat}

section
variable (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) {q : Nat → Rat} (hq : Fees d r q fees (1 / P.den)) (G : Goal Point) (back : Bool) (c : Int)

/-- The errors that end at the goal, if it is a side. -/
def lastly (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) (q : Nat → Rat) (G : Goal Point) (ρ : Nat) (A : Point) (m : Int) : Rat :=
  rsum (G.last.filter fun s => decide (ρ ≤ (sides W d r good odd hd).gap A s.2)) fun s => if ((sides W d r good odd hd).gap A s.2 : Int) - (heavy W d r).w s.1 ≤ m then q s.1 else 0

include hq in
/-- One more error, for a function that knows only the number of a place. -/
theorem further_turn {H : Int → Int → Rat} (H₀ : ∀ k m, 0 ≤ H k m) {A : Point} (hA : Inner d r A) (ρ : Nat) (m : Int) {J : Nat} (hJ : d + r ≤ J) :
    further (sides W d r good odd hd) G q (fun Q m => H (sight P.frame back c Q) m) ρ A m ≤
      lastly (r := r) good odd hd q G ρ A m + rsum (offsets (d - 2) J) fun v => if ρ ≤ W.gapOf v then turn W P.frame fees (1 / P.den) H (sight P.frame back c A) m v else 0 := by
  unfold further lastly
  refine add_le Rat.le_refl ?_
  have turn₀ (v : Int × Int × Int) : 0 ≤ (if ρ ≤ W.gapOf v then turn W P.frame fees (1 / P.den) H (sight P.frame back c A) m v else 0) := by
    split; exact turn_nonneg hq.unit H₀ _ _ _; exact Rat.le_refl
  refine Rat.le_trans ?_ (offsets_more hJ turn₀)
  cases back with
  | false =>
    refine Rat.le_trans (further_le good odd hd hq (α := P.frame.α) (β := P.frame.β) (γ := P.frame.γ) (ψ := fun k m => H (c + k) m) (fun _ _ => H₀ _ _) hA ρ m) ?_
    rw [rsum_offsets]
    refine rsum_le fun i _ => rsum_le fun j _ => rsum_le fun l _ => ?_
    refine le_of_same ?_
    simp only [turn, Weights.gapOf, sight, Frame.num, Frame.spot, Bool.false_eq_true, if_false, Int.add_sub_assoc, Int.add_assoc]
  | true =>
    refine Rat.le_trans (further_le good odd hd hq (α := P.frame.α) (β := P.frame.β) (γ := P.frame.γ) (ψ := fun k m => H (c - k) m) (fun _ _ => H₀ _ _) hA ρ m) ?_
    rw [← mirror_offsets, rsum_offsets]
    refine rsum_le fun i _ => rsum_le fun j _ => rsum_le fun l _ => ?_
    refine le_of_same ?_
    simp only [turn, Weights.gapOf, sight, Frame.num, Frame.spot, if_true, Weights.gap_neg]
    split
    · refine congrArg (_ * ·) (rsum_congr fun δ _ => congrArg (_ * ·) ?_)
      rw [Rat.add_comm]
      congr 2 <;> grind
    · rfl

include hq in
/-- **The arcs from a place**: the errors that end at the goal and a digit of `Y`. -/
theorem arcs_ring {ρ : Nat} {base : Int → Int → Rat} {H : Int → Int → Rat} {Y : Nat} (rings : P.Rings W (d - 2) fees ρ base H Y)
    (starts : ∀ A, Inner d r A → ∀ m : Int, (if G.free A = true ∧ (G.reach A : Int) ≤ m then 1 else 0) + lastly (r := r) good odd hd q G 0 A m ≤ base (sight P.frame back c A) m)
    {A : Point} (hA : Inner d r A) (n : Nat) {i : Nat} (low : P.frame.cut ≤ i) (high : i < P.frame.cut + P.frame.size) :
    upTo q (arcs (sides W d r good odd hd) G ρ n A) (P.lossAt i) * (P.den * (2 ^ P.fine : Nat)) ≤
      lastly (r := r) good odd hd q G ρ A (P.lossAt i) * (P.den * (2 ^ P.fine : Nat)) + (dig P.frame.E Y (pos (P.frame.len W) P.frame.m (sight P.frame back c A) (i + W.top + 1)) + P.tailAt i) := by
  have closed : ∀ Q ∈ (sides W d r good odd hd).board, ∀ s ∈ (sides W d r good odd hd).steps Q, ∀ R, s.2 = some R → Inner d r R := by
    intro Q _ s hs R e
    obtain ⟨δ, hδ, hs⟩ := List.mem_flatMap.1 hs
    rcases List.mem_append.1 hs with hs | hs
    · split at hs
      · next h =>
        obtain rfl := List.mem_singleton.1 hs
        obtain ⟨-, -, -, h₁, h₂, low, -⟩ := (mem_steps odd).1 h.1
        simp only at e
        split at e
        · cases e
        · next far => cases e; exact ⟨h₂, by have := h.2; show 1 ≤ Q.1 + δ.1; omega, Nat.lt_of_le_of_ne h₂.1 far⟩
      · cases hs
    · split at hs
      · next h =>
        obtain rfl := List.mem_singleton.1 hs
        obtain ⟨-, -, -, h₁, h₂, low, -⟩ := (mem_steps odd).1 h.1
        simp only at e
        cases e
        exact ⟨h₁, h.2.1, low⟩
      · cases hs
  let J := max (d + r) P.frame.layers
  have hJ : d + r ≤ J := Nat.le_max_left _ _
  have hJ' : P.frame.layers ≤ J := Nat.le_max_right _ _
  have all := arcs_le (G := G) hq.nonneg (H := fun Q m => H (sight P.frame back c Q) m) (fun _ _ => rings.pos₀ _ _) (Inner d r) closed (fun A hA m => by
    refine Rat.le_trans (Rat.add_le_add_left.2 (further_turn good odd hd hq G back c rings.pos₀ hA 0 m hJ)) ?_
    rw [← Rat.add_assoc]
    refine Rat.le_trans (add_le (starts A hA m) ?_) (rings.enough J hJ' _ m)
    exact rsum_le fun v _ => by rw [if_pos (Nat.zero_le _)]; exact Rat.le_refl) ρ n A (P.lossAt i)
  have scaled := Rat.mul_le_mul_of_nonneg_right (Rat.le_trans all (further_turn good odd hd hq G back c rings.pos₀ hA ρ _ hJ))
    (Rat.mul_nonneg (Rat.natCast_nonneg (a := P.den)) (Rat.natCast_nonneg (a := 2 ^ P.fine)))
  rw [Rat.add_mul] at scaled
  exact Rat.le_trans scaled (Rat.add_le_add_left.2 (rings.first J hJ' _ i low high))
end

/-! ## The digits of a goal -/

/-- Two sums. -/
theorem _root_.LerProof.Over.add {E n X Y : Nat} {s s' : (Nat → Nat) → Nat} (hX : Over E n X s) (hY : Over E n Y s') (few : bulk E n X + bulk E n Y < E) (n₀ : 0 < n) :
    Over E n (X + Y) (fun f => s f + s' f) ∧ bulk E n (X + Y) ≤ bulk E n X + bulk E n Y := by
  have adds : Adds fun f => row E n X f + row E n Y f := .add (row_adds X) (row_adds Y)
  have number : X + Y = row E n X (fun g => E ^ g) + row E n Y fun g => E ^ g := by rw [row_number hX.1, row_number hY.1]
  have out (Z : Nat) : (row E n Z fun g => if n ≤ g then 1 else 0) = 0 := nsum_zero fun i hi => by
    show dig E Z i * (if n ≤ i then 1 else 0) = 0
    rw [if_neg (Nat.not_le.2 (List.mem_range.1 hi)), Nat.mul_zero]
  have none : ((row E n X fun g => if n ≤ g then 1 else 0) + row E n Y fun g => if n ≤ g then 1 else 0) = 0 := by rw [out, out]
  have all := Over.of_sum adds few none (adds.lt few none n₀)
  refine ⟨⟨number ▸ all.1, fun f => ?_⟩, ?_⟩
  · have := all.2 f
    rw [← number] at this
    exact Nat.le_trans (Nat.add_le_add (hX.2 f) (hY.2 f)) this
  · have := adds.bulk few n
    rwa [← number] at this

/-- The terms of a stair in row `t`. -/
def stairTerms (P : Plan) (W : Weights) (n t i₀ c : Nat) (f : Nat → Nat) : Nat := nsum (List.range n) fun j => c * f (pos (P.frame.len W) P.frame.m t (i₀ + j))

theorem stair_over (P : Plan) {n t i₀ c : Nat} (hb : 0 < P.frame.bits) (ht : t < P.frame.m) (short : i₀ + n ≤ P.frame.len W)
    (few : n * c < P.frame.E) : Over P.frame.E (P.frame.len W * P.frame.m) (Nat.mul c (P.stair n (P.frame.len W * t + i₀))) (P.stairTerms W n t i₀ c) ∧
      bulk P.frame.E (P.frame.len W * P.frame.m) (Nat.mul c (P.stair n (P.frame.len W * t + i₀))) ≤ n * c := by
  have adds : Adds (P.stairTerms W n t i₀ c) := .sum _ fun j _ => .times _ (.one _)
  have place (i : Nat) : pos (P.frame.len W) P.frame.m (t : Int) i = P.frame.len W * t + i := by rw [pos_natCast, Nat.mod_eq_of_lt ht]
  by_cases z : n = 0
  · subst z
    have none (f : Nat → Nat) : P.stairTerms W 0 t i₀ c f = 0 := rfl
    have zero : Nat.mul c (P.stair 0 (P.frame.len W * t + i₀)) = 0 := by
      show c * ((2 ^ (P.frame.bits * 0) - 1) / (2 ^ P.frame.bits - 1) * _) = _
      rw [Nat.mul_zero, Nat.pow_zero, Nat.sub_self, Nat.zero_div, Nat.zero_mul, Nat.mul_zero]
    rw [zero]
    refine ⟨⟨Nat.pow_pos (Nat.two_pow_pos _), fun f => by rw [none]; exact Nat.zero_le _⟩, Nat.le_trans (bulk_le (c := 0) fun i => ?_) (Nat.zero_le _)⟩
    rw [dig, Nat.zero_div, Nat.zero_mod]; exact Nat.le_refl _
  have n₀ : 0 < P.frame.len W * P.frame.m := Nat.mul_pos (by omega) (by omega)
  have number : Nat.mul c (P.stair n (P.frame.len W * t + i₀)) = P.stairTerms W n t i₀ c fun g => P.frame.E ^ g := by
    show c * ((2 ^ (P.frame.bits * n) - 1) / (2 ^ P.frame.bits - 1) * 2 ^ (P.frame.bits * (P.frame.len W * t + i₀))) = _
    have := repeated_sum (E := 2 ^ P.frame.bits) (Nat.one_lt_two_pow (by omega)) n 1
    rw [repeated, Nat.mul_one, ← Nat.pow_mul] at this
    rw [this, stairTerms, Nat.mul_comm (nsum _ _), ← nsum_mul, ← nsum_mul]
    refine nsum_congr fun j _ => ?_
    rw [place, Frame.E, Nat.one_mul, ← Nat.pow_mul, ← Nat.pow_mul, ← Nat.pow_add]
    congr 2
    simp only [Nat.mul_add]; omega
  have total : P.stairTerms W n t i₀ c (fun _ => 1) = n * c := by rw [stairTerms, nsum_const, List.length_range, Nat.mul_one]
  have few : P.stairTerms W n t i₀ c (fun _ => 1) < P.frame.E := total ▸ few
  have none : (P.stairTerms W n t i₀ c fun g => if P.frame.len W * P.frame.m ≤ g then 1 else 0) = 0 := by
    rw [stairTerms]
    refine nsum_zero fun j hj => ?_
    have := pos_lt (len := P.frame.len W) (m := P.frame.m) (by omega) t (i := i₀ + j) (by have := List.mem_range.1 hj; omega)
    rw [if_neg (by omega), Nat.mul_zero]
  rw [number, ← total]
  exact ⟨Over.of_sum adds few none (adds.lt few none n₀), adds.bulk few _⟩

/-- **A digit of the goal** counts every gap that ends where it says. -/
theorem beach_dig (P : Plan) {D ρ w t c G : Nat} (small : 0 < P.frame.bits ∧ 0 < P.frame.m) (ht : t < P.frame.m) (order : P.frame.low ≤ P.frame.size)
    (pos₀ : w < P.frame.low + P.frame.cut) (hG : Over P.frame.E (P.frame.len W * P.frame.m) G (gapTerms W P.frame D ρ))
    (few : bulk P.frame.E (P.frame.len W * P.frame.m) G * ((P.frame.size - P.frame.low + w) * c) + 1 < P.frame.E) (few' : (P.frame.size - P.frame.low + w) * c < P.frame.E) :
    ((Over P.frame.E (P.frame.len W * P.frame.m) (P.beach W w t c G)) (row P.frame.E (P.frame.len W * P.frame.m) (P.beach W w t c G)) ∧
      bulk P.frame.E (P.frame.len W * P.frame.m) (P.beach W w t c G) ≤ bulk P.frame.E (P.frame.len W * P.frame.m) G * ((P.frame.size - P.frame.low + w) * c)) ∧
    ∀ (k : Int) {i : Nat}, i < P.frame.cut + P.frame.size → (nsum (offsets D P.frame.layers) fun v => if ρ ≤ W.gapOf v ∧ W.gapOf v ≤ P.frame.cut ∧ (P.frame.num v + t) % P.frame.m = k % P.frame.m ∧ (W.gapOf v : Int) - w ≤ P.lossAt i then c else 0) ≤
      dig P.frame.E (P.beach W w t c G) (pos (P.frame.len W) P.frame.m k i) := by
  have hlen : P.frame.len W = P.frame.cut + P.frame.size + W.top + 1 := rfl
  obtain ⟨stairs, bulk₁⟩ := stair_over (W := W) P (n := P.frame.size - P.frame.low + w) (t := t) (i₀ := P.frame.low + P.frame.cut - 1 - w) (c := c) small.1 ht (by omega) few'
  have less := Nat.lt_of_le_of_lt (Nat.succ_le_succ (Nat.mul_le_mul_left (bulk P.frame.E (P.frame.len W * P.frame.m) G) bulk₁)) few
  have product := hG.mul stairs less (Nat.mul_pos (by omega) small.2) fun _ _ h => gapTerms_mono h
  rw [beach, bend_eq]
  refine ⟨⟨Over.refl product.1, ?_⟩, fun k i high => ?_⟩
  · have := bulk_mul hG.1 stairs.1 less
    exact Nat.le_trans (Nat.le_of_eq this) (Nat.mul_le_mul_left _ bulk₁)
  refine Nat.le_trans ?_ (product.digit (pos_lt small.2 k (by omega)))
  refine nsum_mono fun v _ => ?_
  split
  · next h =>
    obtain ⟨a, b, e, g⟩ := h
    rw [if_pos ⟨a, b⟩]
    unfold lossAt at g
    let j := i - (W.gapOf v + 1 + (P.frame.low + P.frame.cut - 1 - w))
    have := le_nsum (l := List.range (P.frame.size - P.frame.low + w)) (f := fun j => c * (if (pos (P.frame.len W) P.frame.m (P.frame.num v) (W.gapOf v + 1) +
      pos (P.frame.len W) P.frame.m t (P.frame.low + P.frame.cut - 1 - w + j)) % (P.frame.len W * P.frame.m) = pos (P.frame.len W) P.frame.m k i then 1 else 0)) (List.mem_range.2 (show j < _ by omega))
    refine Nat.le_trans (Nat.le_of_eq ?_) this
    try simp only
    rw [if_pos, Nat.mul_one]
    rw [pos_add small.2 _ _ (by omega), show W.gapOf v + 1 + (P.frame.low + P.frame.cut - 1 - w + j) = i by omega]
    exact pos_congr e i
  · exact Nat.zero_le _

/-! ## A place as the goal -/

open Classical in
/-- A place with this number has a gap to the goal that is not shorter than `ρ` and weighs at most `m`. -/
noncomputable def aim (P : Plan) (W : Weights) (D ρ : Nat) (k m : Int) : Rat :=
  if ∃ v : Int × Int × Int, v.1.natAbs ≤ D ∧ v.2.1.natAbs ≤ D ∧ P.frame.num v % P.frame.m = k % P.frame.m ∧ ρ ≤ W.gapOf v ∧ (W.gapOf v : Int) ≤ m then 1 else 0

/-- **The program `reached` says enough about a place.** -/
theorem aim_based {D ρ : Nat} {c₀ : Rat} (small : P.Small W D fees) (firm : P.Firm W D fees c₀) (c₁ : 1 ≤ c₀) (long : ρ ≤ P.frame.cut) (order : P.frame.low ≤ P.frame.size) (size : P.frame.size - P.frame.low ≤ P.frame.cut + 1) (low₀ : 0 < P.frame.low + P.frame.cut)
    (few : (2 * D + 1) * ((2 * D + 1) * (2 * P.frame.layers + 1)) * ((P.frame.size - P.frame.low) * (P.den * 2 ^ P.fine)) + 1 < P.frame.E) :
    P.Based W D c₀ (P.aim W D ρ) (P.reached W ρ) := by
  have hlen : P.frame.len W = P.frame.cut + P.frame.size + W.top + 1 := rfl
  have wide := firm.2.2.2.2.2.2.2
  have short := small.fits.cut
  have m₀ := small.fits.m₀
  have hb := small.bits
  have den₀ := small.den₀
  have pow₀ := Nat.two_pow_pos P.fine
  refine ⟨fun k i _ high => ?_, fun k m => ?_⟩
  · have G₀ := gapNumber_over (W := W) small.fits
    have total : bulk P.frame.E (P.frame.len W * P.frame.m) (gapNumber W P.frame D) ≤ _ := gapNumber_bulk small.fits
    have hG := gaps_from (D := D) (by omega) short long G₀
    have few₁ : bulk P.frame.E (P.frame.len W * P.frame.m) (Nat.land (gapNumber W P.frame D) (comb P.frame.E (P.frame.len W) P.frame.m (ρ + 1) (P.frame.cut + 2))) * ((P.frame.size - P.frame.low + 0) * (P.den * 2 ^ P.fine)) + 1 < P.frame.E :=
      Nat.lt_of_le_of_lt (Nat.succ_le_succ (Nat.mul_le_mul_right _ (Nat.le_trans bulk_land total))) few
    have few₂ : (P.frame.size - P.frame.low + 0) * (P.den * 2 ^ P.fine) < P.frame.E := by
      refine Nat.lt_of_le_of_lt (Nat.le_trans (Nat.le_mul_of_pos_left _ (show 0 < (2 * D + 1) * ((2 * D + 1) * (2 * P.frame.layers + 1)) from ?_)) (Nat.le_succ _)) few
      exact Nat.mul_pos (by omega) (Nat.mul_pos (by omega) (by omega))
    have digit := (beach_dig (W := W) P (w := 0) (t := 0) ⟨by omega, m₀⟩ m₀ order (by omega) hG few₁ few₂).2 k high
    refine Rat.le_trans ?_ (Rat.natCast_le_natCast.2 digit)
    unfold aim
    split
    · next h =>
      obtain ⟨⟨x, y, z⟩, hx, hy, num, far, near⟩ := h
      have g : W.gapOf (x, y, z) ≤ P.frame.cut := by unfold lossAt at near; omega
      have hz : z.natAbs ≤ P.frame.layers := by
        have : W.time * z.natAbs ≤ W.gapOf (x, y, z) := Weights.time_gap x y z
        refine Nat.le_of_not_lt fun c => ?_
        have := Nat.mul_le_mul_left W.time (show P.frame.layers + 1 ≤ z.natAbs from c)
        omega
      have := le_nsum (l := offsets D P.frame.layers) (f := fun v => if ρ ≤ W.gapOf v ∧ W.gapOf v ≤ P.frame.cut ∧ (P.frame.num v + (0 : Nat)) % P.frame.m = k % P.frame.m ∧
        (W.gapOf v : Int) - (0 : Nat) ≤ P.lossAt i then P.den * 2 ^ P.fine else 0) (mem_offsets hx hy hz)
      simp only at this
      rw [if_pos ⟨far, g, by simpa using num, by simpa using near⟩] at this
      have := Rat.natCast_le_natCast.2 this
      rwa [Rat.natCast_mul, ← Rat.one_mul ((P.den : Rat) * _)] at this
    · rw [Rat.zero_mul]; exact Rat.natCast_nonneg
  · unfold aim
    split
    · next h =>
      obtain ⟨v, -, -, -, -, near⟩ := h
      have pos : 0 ≤ m := by omega
      unfold bend₂ cap raise
      rw [if_neg (by omega), if_pos pos]
      have := (ratio firm.2.1.1 firm.2.1.2.1).2.2.1
      have := pow_ge this (Nat.zero_le m.toNat)
      rw [Rat.pow_zero] at this
      have := Rat.mul_le_mul_of_nonneg_left this (Rat.le_trans (by decide : (0 : Rat) ≤ 1) c₁)
      rw [Rat.mul_one] at this
      exact Rat.le_trans c₁ this
    · refine Rat.mul_nonneg (Rat.le_trans (by decide : (0 : Rat) ≤ 1) c₁) ?_
      have a := ratio firm.1.1 firm.1.2.1
      have b := ratio firm.2.1.1 firm.2.1.2.1
      unfold bend₂ cap; split
      · exact raise_nonneg (Rat.le_trans (by decide) a.2.2.1) a.1 m
      · exact raise_nonneg (Rat.le_trans (by decide) b.2.2.1) b.1 m

/-! ## A side as the goal -/

/-- The errors that end at the side, seen from level `k`, with a gap that is not shorter than `ρ`: `n / den` for each place next to the side. -/
def exits (P : Plan) (W : Weights) (D J n ρ : Nat) (k m : Int) : Rat :=
  rsum (offsets D J) fun v => if v.1 = k - 1 ∧ ρ ≤ W.gapOf v ∧ (W.gapOf v : Int) - W.side ≤ m then (n : Rat) / P.den else 0

/-- From level `k` to the side, directly or with one error. -/
def coast (P : Plan) (W : Weights) (d D J n : Nat) (k m : Int) : Rat :=
  if 1 ≤ k ∧ k < d then (if (W.near k.toNat : Int) ≤ m then 1 else 0) + P.exits W D J n 0 k m else 0

/-- The terms of `banks`. -/
def bankTerms (P : Plan) (W : Weights) (c n : Nat) (f : Nat → Nat) : Nat := nsum (List.range n) fun t =>
  P.stairTerms W (P.frame.size - P.frame.low - W.near (t + 1)) (t + 1) (P.frame.low + P.frame.cut + W.near (t + 1)) c f

theorem banks_over (P : Plan) {c : Nat} (small : 0 < P.frame.bits) (order : P.frame.low ≤ P.frame.size) (n : Nat) : n < P.frame.m → n * ((P.frame.size - P.frame.low) * c) < P.frame.E →
    Over P.frame.E (P.frame.len W * P.frame.m) (P.banks W c n) (P.bankTerms W c n) ∧ bulk P.frame.E (P.frame.len W * P.frame.m) (P.banks W c n) ≤ n * ((P.frame.size - P.frame.low) * c) := by
  have hlen : P.frame.len W = P.frame.cut + P.frame.size + W.top + 1 := rfl
  -- the sum in the other order
  have eq (n : Nat) : P.banks W c n = nsum (List.range n) fun t => Nat.mul c (P.stair (P.frame.size - P.frame.low - W.near (t + 1)) (P.frame.len W * (t + 1) + (P.frame.low + P.frame.cut + W.near (t + 1)))) := by
    unfold banks
    generalize List.range n = l
    induction l with
    | nil => rfl
    | cons t l ih => exact congrArg (_ + ·) ih
  simp only [eq]
  clear eq
  unfold bankTerms
  induction n with
  | zero =>
    intro hm _
    refine ⟨⟨Nat.pow_pos (Nat.two_pow_pos _), fun f => Nat.zero_le _⟩, Nat.le_trans (bulk_le (c := 0) fun i => ?_) (Nat.zero_le _)⟩
    show 0 / _ % _ ≤ 0
    rw [Nat.zero_div, Nat.zero_mod]; exact Nat.le_refl _
  | succ n ih =>
    intro hm few
    rw [Nat.succ_mul] at few ⊢
    obtain ⟨over, le⟩ := ih (by omega) (by omega)
    have less : (P.frame.size - P.frame.low - W.near (n + 1)) * c ≤ (P.frame.size - P.frame.low) * c := Nat.mul_le_mul_right _ (Nat.sub_le _ _)
    by_cases reach : W.near (n + 1) ≤ P.frame.size - P.frame.low
    · obtain ⟨one, le'⟩ := stair_over (W := W) P (n := P.frame.size - P.frame.low - W.near (n + 1)) (t := n + 1) (i₀ := P.frame.low + P.frame.cut + W.near (n + 1)) (c := c) small hm (by omega) (by omega)
      have both := over.add one (by omega) (Nat.mul_pos (by omega) (by omega))
      rw [List.range_succ, nsum_append, nsum_cons, nsum_nil, Nat.add_zero]
      refine ⟨⟨both.1.1, fun f => ?_⟩, Nat.le_trans both.2 (by omega)⟩
      show nsum (List.range n ++ [n]) _ ≤ _
      rw [nsum_append, nsum_cons, nsum_nil, Nat.add_zero]; exact both.1.2 f
    · have none : P.frame.size - P.frame.low - W.near (n + 1) = 0 := by omega
      have zero (i : Nat) : Nat.mul c (P.stair 0 i) = 0 := by
        show c * ((2 ^ (P.frame.bits * 0) - 1) / (2 ^ P.frame.bits - 1) * _) = _
        rw [Nat.mul_zero, Nat.pow_zero, Nat.sub_self, Nat.zero_div, Nat.zero_mul, Nat.mul_zero]
      rw [List.range_succ, nsum_append, nsum_cons, nsum_nil, Nat.add_zero, none, zero, Nat.add_zero]
      refine ⟨⟨over.1, fun f => ?_⟩, by omega⟩
      show nsum (List.range n ++ [n]) _ ≤ _
      rw [nsum_append, nsum_cons, nsum_nil, Nat.add_zero, none]; exact over.2 f

/-- What a side costs at most outside of the window. -/
theorem exits_out {D J n ρ : Nat} (hJ : P.frame.layers ≤ J) {c₀ : Rat} (firm : P.Firm W D fees c₀) (sums : P.Summed W D) {b : Rat} (k m : Int)
    (h : (n : Rat) / P.den * ((P.steep : Rat) / P.flat) ^ W.side * P.every W D P.steep P.flat P.lower ≤ b ∧ (n : Rat) / P.den * ((P.rise : Rat) / P.fall) ^ W.side * P.every W D P.rise P.fall P.upper ≤ b) :
    P.exits W D J n ρ k m ≤ b * P.bend₂ m := by
  have n₀ : 0 ≤ (n : Rat) / P.den := ratio_nonneg _ _
  have one {σ τ Γ : Rat} (σ₁ : 1 ≤ σ) (τ₀ : 0 ≤ τ) (inv : σ * τ = 1) (all : rsum (offsets D J) (fun v => τ ^ W.gapOf v) ≤ Γ) (le : (n : Rat) / P.den * σ ^ W.side * Γ ≤ b) :
      P.exits W D J n ρ k m ≤ b * raise σ τ m := by
    have σ₀ : 0 ≤ σ := Rat.le_trans (by decide) σ₁
    have m₀ := raise_nonneg σ₀ τ₀ m
    have a₀ : 0 ≤ (n : Rat) / P.den * σ ^ W.side * raise σ τ m := Rat.mul_nonneg (Rat.mul_nonneg n₀ (Rat.pow_nonneg σ₀)) m₀
    have : P.exits W D J n ρ k m ≤ rsum (offsets D J) fun v => (n : Rat) / P.den * σ ^ W.side * raise σ τ m * τ ^ W.gapOf v := by
      refine rsum_le fun v _ => ?_
      split
      · next h =>
        have up := raise_step inv m (W.gapOf v) W.side
        have : 1 ≤ raise σ τ (m - W.gapOf v + W.side) := by
          unfold raise; rw [if_pos (by omega)]
          have := pow_ge σ₁ (Nat.zero_le (m - W.gapOf v + W.side).toNat); rwa [Rat.pow_zero] at this
        rw [up] at this
        have := Rat.mul_le_mul_of_nonneg_left this n₀
        grind
      · exact Rat.mul_nonneg a₀ (Rat.pow_nonneg τ₀)
    refine Rat.le_trans this ?_
    rw [rsum_mul]
    have x := Rat.mul_le_mul_of_nonneg_left all a₀
    have y := Rat.mul_le_mul_of_nonneg_right le m₀
    grind
  have a := ratio firm.1.1 firm.1.2.1
  have b := ratio firm.2.1.1 firm.2.1.2.1
  unfold bend₂ cap
  split
  · exact one a.2.2.1 a.1 a.2.2.2 (sums.1 J hJ) h.1
  · exact one b.2.2.1 b.1 b.2.2.2 (sums.2 J hJ) h.2

/-- What the numbers of a plan for a side have to fulfil. -/
structure Coastal (P : Plan) (W : Weights) (d D n : Nat) : Prop where
  rows : P.frame.α = 1 ∧ P.frame.β = 0 ∧ P.frame.γ = 0
  wide : d < P.frame.m
  order : P.frame.low ≤ P.frame.size
  size : P.frame.size - P.frame.low + W.side ≤ P.frame.cut + 1
  low : W.side < P.frame.low + P.frame.cut
  few : (2 * D + 1) * ((2 * D + 1) * (2 * P.frame.layers + 1)) * ((P.frame.size - P.frame.low + W.side) * (n * 2 ^ P.fine)) + (d - 1) * ((P.frame.size - P.frame.low) * (P.den * 2 ^ P.fine)) + 1 < P.frame.E

/-- The digits of `beach` count all errors that end at a side. -/
theorem exits_dig {D J n ρ G : Nat} (hd : 1 ≤ d) (hJ : P.frame.layers ≤ J) (C : P.Coastal W d D n) (m₀ : 0 < P.frame.m) (hb : 0 < P.frame.bits) (den₀ : 0 < P.den) (wide : P.frame.cut < W.time * (P.frame.layers + 1))
    (hG : Over P.frame.E (P.frame.len W * P.frame.m) G (gapTerms W P.frame D ρ)) (le : bulk P.frame.E (P.frame.len W * P.frame.m) G ≤ (2 * D + 1) * ((2 * D + 1) * (2 * P.frame.layers + 1)))
    {k : Int} {i : Nat} (high : i < P.frame.cut + P.frame.size) :
    P.exits W D J n ρ k (P.lossAt i) * (P.den * (2 ^ P.fine : Nat)) ≤ dig P.frame.E (P.beach W W.side 1 (Nat.mul n (2 ^ P.fine)) G) (pos (P.frame.len W) P.frame.m k i) := by
  have few₁ : bulk P.frame.E (P.frame.len W * P.frame.m) G * ((P.frame.size - P.frame.low + W.side) * (n * 2 ^ P.fine)) + 1 < P.frame.E :=
    Nat.lt_of_le_of_lt (Nat.le_trans (Nat.succ_le_succ (Nat.mul_le_mul_right _ le)) (by omega)) C.few
  have few₂ : (P.frame.size - P.frame.low + W.side) * (n * 2 ^ P.fine) < P.frame.E := by
    refine Nat.lt_of_le_of_lt (Nat.le_trans (Nat.le_mul_of_pos_left _ (show 0 < (2 * D + 1) * ((2 * D + 1) * (2 * P.frame.layers + 1)) from ?_)) (by omega)) C.few
    exact Nat.mul_pos (by omega) (Nat.mul_pos (by omega) (by omega))
  have digit := (beach_dig (W := W) P (w := W.side) (t := 1) ⟨hb, m₀⟩ (by have := C.wide; omega) C.order C.low hG few₁ few₂).2 k high
  refine Rat.le_trans ?_ (Rat.natCast_le_natCast.2 digit)
  have size := C.size
  have near (v : Int × Int × Int) (h : (W.gapOf v : Int) - W.side ≤ P.lossAt i) : W.gapOf v ≤ P.frame.cut := by unfold lossAt at h; have := C.order; omega
  unfold exits
  rw [offsets_cut hJ fun x y z hz => if_neg fun h => by
    have := near _ h.2.2
    have : W.time * z.natAbs ≤ W.gapOf (x, y, z) := Weights.time_gap x y z
    have := Nat.mul_le_mul_left W.time (show P.frame.layers + 1 ≤ z.natAbs from hz)
    omega]
  rw [Rat.mul_comm, ← rsum_mul, nsum_cast]
  refine rsum_le fun v _ => ?_
  obtain ⟨α, β, γ⟩ := C.rows
  have num : P.frame.num v = v.1 := by unfold Frame.num; rw [α, β, γ]; omega
  by_cases h : v.1 = k - 1 ∧ ρ ≤ W.gapOf v ∧ (W.gapOf v : Int) - W.side ≤ P.lossAt i
  · rw [if_pos h, if_pos ⟨h.2.1, near v h.2.2, by rw [num, h.1]; congr 1; omega, h.2.2⟩]
    have dq : (P.den : Rat) ≠ 0 := by exact_mod_cast Nat.ne_of_gt den₀
    have := Rat.mul_inv_cancel _ dq
    show _ ≤ ((n * 2 ^ P.fine : Nat) : Rat)
    rw [Rat.natCast_mul, Rat.div_def]
    generalize (P.den : Rat)⁻¹ = f at *
    refine le_of_same ?_
    grind
  · rw [if_neg h, Rat.mul_zero]; exact Rat.natCast_nonneg

/-- **The program `ashore` says enough about a side.** -/
theorem coast_based {d D J n : Nat} (hd : 1 ≤ d) (hJ : P.frame.layers ≤ J) {c₀ b : Rat} (small : P.Small W D fees) (firm : P.Firm W D fees c₀) (C : P.Coastal W d D n) (hc : 1 + b ≤ c₀) (b₀ : 0 ≤ b)
    (h : (n : Rat) / P.den * ((P.steep : Rat) / P.flat) ^ W.side * P.every W D P.steep P.flat P.lower ≤ b ∧ (n : Rat) / P.den * ((P.rise : Rat) / P.fall) ^ W.side * P.every W D P.rise P.fall P.upper ≤ b)
    (sums : P.Summed W D) : P.Based W D c₀ (P.coast W d D J n) (P.ashore W d n) := by
  have hlen : P.frame.len W = P.frame.cut + P.frame.size + W.top + 1 := rfl
  have wide := firm.2.2.2.2.2.2.2
  have short := small.fits.cut
  have m₀ := small.fits.m₀
  have hb := small.bits
  have order := C.order
  have hm := C.wide
  refine ⟨fun k i low high => ?_, fun k m => ?_⟩
  · unfold coast
    split
    · next hk =>
      have G₀ := gapNumber_over (W := W) small.fits
      have total : bulk P.frame.E (P.frame.len W * P.frame.m) (gapNumber W P.frame D) ≤ _ := gapNumber_bulk small.fits
      have out := exits_dig hd hJ C m₀ (by omega) small.den₀ wide G₀ total (k := k) high
      obtain ⟨t, rfl⟩ : ∃ t : Nat, k = (t + 1 : Nat) := ⟨k.toNat - 1, by omega⟩
      -- the two parts
      have few := C.few
      have few₁ : bulk P.frame.E (P.frame.len W * P.frame.m) (gapNumber W P.frame D) * ((P.frame.size - P.frame.low + W.side) * (n * 2 ^ P.fine)) + 1 < P.frame.E :=
        Nat.lt_of_le_of_lt (Nat.le_trans (Nat.succ_le_succ (Nat.mul_le_mul_right _ total)) (by omega)) few
      have few₂ : (P.frame.size - P.frame.low + W.side) * (n * 2 ^ P.fine) < P.frame.E := by
        refine Nat.lt_of_le_of_lt (Nat.le_trans (Nat.le_mul_of_pos_left _ (show 0 < (2 * D + 1) * ((2 * D + 1) * (2 * P.frame.layers + 1)) from ?_)) (by omega)) few
        exact Nat.mul_pos (by omega) (Nat.mul_pos (by omega) (by omega))
      have beach := (beach_dig (W := W) P (w := W.side) (t := 1) ⟨by omega, m₀⟩ (by omega) order C.low G₀ few₁ few₂).1
      have bank := banks_over (W := W) P (c := P.den * 2 ^ P.fine) (by omega) order (d - 1) (by omega) (by omega)
      have little : bulk P.frame.E (P.frame.len W * P.frame.m) (P.beach W W.side 1 (n * 2 ^ P.fine) (gapNumber W P.frame D)) ≤ _ := Nat.le_trans beach.2 (Nat.mul_le_mul_right _ total)
      have both := (beach.1.add bank.1 (by have := bank.2; omega) (Nat.mul_pos (by omega) m₀)).1
      have hp := pos_lt m₀ (len := P.frame.len W) ((t + 1 : Nat) : Int) (i := i) (by omega)
      have digit := both.digit hp
      simp only [row_one _ hp] at digit
      -- the rows of the checks
      have here : pos (P.frame.len W) P.frame.m ((t + 1 : Nat) : Int) i = P.frame.len W * (t + 1) + i := by rw [pos_natCast, Nat.mod_eq_of_lt (by omega)]
      have rows : P.frame.len W ≤ P.frame.len W * (t + 1) + i ∧ P.frame.len W * (t + 1) + i < P.frame.len W * d := by
        have a := Nat.mul_le_mul_left (P.frame.len W) (show t + 1 + 1 ≤ d by omega)
        have c := Nat.mul_le_mul_left (P.frame.len W) (show 1 ≤ t + 1 by omega)
        rw [Nat.mul_add, Nat.mul_one] at a
        omega
      have masked : dig P.frame.E (P.ashore W d n (gapNumber W P.frame D)) (pos (P.frame.len W) P.frame.m ((t + 1 : Nat) : Int) i) =
          dig P.frame.E (P.beach W W.side 1 (Nat.mul n (2 ^ P.fine)) (gapNumber W P.frame D) + P.banks W (P.den * 2 ^ P.fine) (d - 1)) (pos (P.frame.len W) P.frame.m ((t + 1 : Nat) : Int) i) := by
        refine dig_full ?_
        show dig (2 ^ P.frame.bits) (2 ^ (P.frame.bits * (P.frame.len W * d)) - 2 ^ (P.frame.bits * P.frame.len W)) _ = _
        rw [Nat.pow_mul 2 P.frame.bits (P.frame.len W * d), Nat.pow_mul 2 P.frame.bits (P.frame.len W), dig_segment (Nat.one_lt_two_pow (by omega)) (Nat.le_mul_of_pos_right _ (by omega)), here, if_pos rows]
      rw [masked]
      refine Rat.le_trans ?_ (Rat.natCast_le_natCast.2 digit)
      rw [Rat.natCast_add, Rat.add_mul, Rat.add_comm]
      refine add_le out ?_
      split
      · next near =>
        rw [Rat.one_mul, ← Rat.natCast_mul]
        refine Rat.natCast_le_natCast.2 ?_
        have near : (W.near (t + 1) : Int) ≤ P.lossAt i := near
        unfold lossAt at near
        have outer := le_nsum (l := List.range (d - 1)) (f := fun t' => P.stairTerms W (P.frame.size - P.frame.low - W.near (t' + 1)) (t' + 1) (P.frame.low + P.frame.cut + W.near (t' + 1)) (P.den * 2 ^ P.fine) fun g =>
          if g = pos (P.frame.len W) P.frame.m ((t + 1 : Nat) : Int) i then 1 else 0) (List.mem_range.2 (show t < d - 1 by omega))
        refine Nat.le_trans ?_ outer
        have inner := le_nsum (l := List.range (P.frame.size - P.frame.low - W.near (t + 1))) (f := fun j => P.den * 2 ^ P.fine * (if pos (P.frame.len W) P.frame.m ((t + 1 : Nat) : Int) (P.frame.low + P.frame.cut + W.near (t + 1) + j) =
          pos (P.frame.len W) P.frame.m ((t + 1 : Nat) : Int) i then 1 else 0)) (List.mem_range.2 (show i - (P.frame.low + P.frame.cut + W.near (t + 1)) < _ by omega))
        refine Nat.le_trans (Nat.le_of_eq ?_) inner
        try simp only
        rw [if_pos (by congr 1; omega), Nat.mul_one]
      · rw [Rat.zero_mul]; exact Rat.natCast_nonneg
    · rw [Rat.zero_mul]; exact Rat.natCast_nonneg
  · have pos : 0 ≤ P.bend₂ m := by
      have a := ratio firm.1.1 firm.1.2.1
      have b := ratio firm.2.1.1 firm.2.1.2.1
      unfold bend₂ cap; split
      · exact raise_nonneg (Rat.le_trans (by decide) a.2.2.1) a.1 m
      · exact raise_nonneg (Rat.le_trans (by decide) b.2.2.1) b.1 m
    have scaled := Rat.mul_le_mul_of_nonneg_right hc pos
    unfold coast
    split
    · have out := exits_out (n := n) (ρ := 0) hJ firm sums k m h
      have first : (if (W.near k.toNat : Int) ≤ m then (1 : Rat) else 0) ≤ P.bend₂ m := by
        split
        · next near =>
          have m₁ : 0 ≤ m := by omega
          unfold bend₂ cap raise
          rw [if_neg (by omega), if_pos m₁]
          have := pow_ge (ratio firm.2.1.1 firm.2.1.2.1).2.2.1 (Nat.zero_le m.toNat)
          rwa [Rat.pow_zero] at this
        · exact pos
      have := add_le first out
      grind
    · exact Rat.le_trans (Rat.mul_nonneg (by grind) pos) scaled
end Plan
end LerProof.Memory
