import LerProof.EveryAlone
import LerProof.EveryCertain
/-!
# What the noise SD6 meets

The lower end with other errors (`alone_le`) asks for the noise only through these facts, which are proved here for SD6 and which another circuit with the same edges has to meet, too:

* `Fees`: an error between two checks is at most as likely as the price of its kind;
* `Banks`: all errors from one check to a side together;
* `sd6Tube`: a number for each level, column and kind of edge, so that `Tube.run` can add them for all edges close to a curve;
* a lower bound for each edge (`edges_bounds`) and the sum over all sets of errors from two counts (`Meets.sets`).
-/
namespace LerProof.Memory.Ways
open DecoderProof

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

variable {W : Weights} {d r : Nat}

/-- The largest prices of the six kinds of steps between two checks, in units of `p / 15`. -/
def dearest (δ : Point) : Nat := [42, 19, 22, 8, 58, 8].getD (kinds.idxOf δ) 0

theorem fifteenths_most {P δ : Point} (hδ : δ ∈ kinds) (low : 1 ≤ P.1) (high : (shift P δ).1 < d) : fifteenths d (P, shift P δ) ≤ dearest δ := by
  obtain ⟨l, u, t⟩ := P
  simp only [kinds, List.mem_cons, List.not_mem_nil, or_false] at hδ
  rcases hδ with rfl | rfl | rfl | rfl | rfl | rfl
  all_goals
    simp only [shift] at low high
    simp only [fifteenths, shift]
    simp only [show dearest (1, 0, 0) = 42 from rfl, show dearest (1, 1, 1) = 19 from rfl, show dearest (1, 1, 0) = 22 from rfl, show dearest (1, 0, 1) = 8 from rfl, show dearest (0, 0, 1) = 58 from rfl, show dearest (0, 1, 0) = 8 from rfl]
    grind

theorem fifteenths_le (e : Point × Point) : fifteenths d e ≤ 58 := by
  unfold fifteenths; grind

/-- From a price per kind of step. -/
private theorem priced {p₀ : Rat} {den n m : Nat} (hden : 0 < den) (few : p₀ * den ≤ 15) (h : n ≤ m) : p₀ * ((n : Rat) / 15) ≤ m * (1 / den) := by
  have D : (0 : Rat) < den := by exact_mod_cast hden
  have inv : (den : Rat) * (den : Rat)⁻¹ = 1 := Rat.mul_inv_cancel _ (Rat.ne_of_gt D)
  have i₀ : 0 < (den : Rat)⁻¹ := Rat.inv_pos.2 D
  have unit : p₀ / 15 ≤ 1 / den := by
    have := Rat.mul_le_mul_of_nonneg_right few (Rat.le_of_lt i₀)
    rw [Rat.mul_assoc, inv, Rat.mul_one] at this
    rw [Rat.div_def 1]; grind
  have a : (n : Rat) ≤ m := Rat.natCast_le_natCast.2 h
  have b := Rat.mul_le_mul_of_nonneg_left unit (Rat.natCast_nonneg (a := n))
  have c := Rat.mul_le_mul_of_nonneg_right a (show (0 : Rat) ≤ 1 / den by rw [Rat.div_def]; grind)
  grind

/-- **SD6 meets `Fees`** at the probability `p₀`, if the prices are at least `dearest` and the unit is at least `p₀ / 15`. -/
theorem sd6_fees {fees : List Nat} (fair : ∀ δ ∈ kinds, dearest δ ≤ feeOf fees δ) {p₀ : Rat} (p₁ : 0 ≤ p₀) {den : Nat} (hden : 0 < den) (few : p₀ * den ≤ 15) :
    Fees d r (fun i => p₀ * price d r i) fees (1 / den) where
  nonneg i := Rat.mul_nonneg p₁ (by unfold price; rw [Rat.div_def]; exact Rat.mul_nonneg Rat.natCast_nonneg (by decide +kernel))
  unit := by rw [Rat.div_def, Rat.one_mul]; exact Rat.le_of_lt (Rat.inv_pos.2 (by exact_mod_cast hden))
  inner P δ hδ he low high := by
    show p₀ * price d r _ ≤ _
    rw [price_index he]
    exact priced hden few (Nat.le_trans (fifteenths_most hδ low high) (fair δ hδ))

/-- **SD6 meets `Banks`**: together at most `99` units. -/
theorem sd6_banks (odd : d % 2 = 1) (hd : 3 ≤ d) {bank : Nat} (enough : 99 ≤ bank) {p₀ : Rat} (p₁ : 0 ≤ p₀) {den : Nat} (hden : 0 < den) (few : p₀ * den ≤ 15) :
    Banks d r (fun i => p₀ * price d r i) ((bank : Rat) / den) := by
  have bound {E : Point → Nat} (sum : nsum kinds E ≤ 99) {L : Point → List Nat} (le : ∀ δ ∈ kinds, rsum (L δ) (fun i => p₀ * price d r i) ≤ p₀ * ((E δ : Rat) / 15)) :
      rsum (kinds.flatMap L) (fun i => p₀ * price d r i) ≤ (bank : Rat) / den := by
    rw [LerProof.rsum_flatMap]
    refine Rat.le_trans (rsum_le le) ?_
    have := priced hden few (Nat.le_trans sum enough)
    rw [rsum_mul, rsum_congr (g := fun δ => (15 : Rat)⁻¹ * (E δ : Rat)) fun δ _ => by rw [Rat.div_def, Rat.mul_comm], rsum_mul, ← nsum_cast]
    rw [Rat.div_def] at this ⊢
    rw [Rat.div_def, Rat.one_mul] at this
    grind
  have zero (n : Nat) : 0 ≤ p₀ * ((n : Rat) / 15) := Rat.mul_nonneg p₁ (by rw [Rat.div_def]; exact Rat.mul_nonneg Rat.natCast_nonneg (by decide +kernel))
  have one {n m : Nat} (h : n ≤ m) : p₀ * ((n : Rat) / 15) ≤ p₀ * ((m : Rat) / 15) := by
    refine Rat.mul_le_mul_of_nonneg_left ?_ p₁
    rw [Rat.div_def, Rat.div_def]
    exact Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 h) (by decide +kernel)
  constructor
  · intro Q
    refine bound (E := fun δ => [48, 19, 28, 4, 0, 0].getD (kinds.idxOf δ) 0) (by decide) fun δ hδ => ?_
    split
    · next h =>
      obtain ⟨he, first, low⟩ := h
      rw [rsum_cons, rsum_nil, Rat.add_zero, price_index he]
      refine one ?_
      have ends := step_ends odd he
      have here := (mem_steps odd).1 he
      obtain ⟨-, -, -, -, here, -⟩ := here
      obtain ⟨l, u, t⟩ := Q
      simp only [Here] at here
      simp only [kinds, List.mem_cons, List.not_mem_nil, or_false] at hδ
      rcases hδ with rfl | rfl | rfl | rfl | rfl | rfl
      all_goals
        simp only [before] at first low ends
        simp only [before, fifteenths]
        first
          | rw [show ([48, 19, 28, 4, 0, 0] : List Nat).getD (kinds.idxOf (1, 0, 0)) 0 = 48 from rfl]
          | rw [show ([48, 19, 28, 4, 0, 0] : List Nat).getD (kinds.idxOf (1, 1, 1)) 0 = 19 from rfl]
          | rw [show ([48, 19, 28, 4, 0, 0] : List Nat).getD (kinds.idxOf (1, 1, 0)) 0 = 28 from rfl]
          | rw [show ([48, 19, 28, 4, 0, 0] : List Nat).getD (kinds.idxOf (1, 0, 1)) 0 = 4 from rfl]
          | skip
        grind
    · exact zero _
  · intro Q
    refine bound (E := fun δ => [38, 25, 18, 14, 0, 0].getD (kinds.idxOf δ) 0) (by decide) fun δ hδ => ?_
    split
    · next h =>
      obtain ⟨he, low, last⟩ := h
      rw [rsum_cons, rsum_nil, Rat.add_zero, price_index he]
      refine one ?_
      have ends := step_ends odd he
      obtain ⟨l, u, t⟩ := Q
      simp only [kinds, List.mem_cons, List.not_mem_nil, or_false] at hδ
      rcases hδ with rfl | rfl | rfl | rfl | rfl | rfl
      all_goals
        simp only [shift] at low last ends
        simp only [shift, fifteenths]
        first
          | rw [show ([38, 25, 18, 14, 0, 0] : List Nat).getD (kinds.idxOf (1, 0, 0)) 0 = 38 from rfl]
          | rw [show ([38, 25, 18, 14, 0, 0] : List Nat).getD (kinds.idxOf (1, 1, 1)) 0 = 25 from rfl]
          | rw [show ([38, 25, 18, 14, 0, 0] : List Nat).getD (kinds.idxOf (1, 1, 0)) 0 = 18 from rfl]
          | rw [show ([38, 25, 18, 14, 0, 0] : List Nat).getD (kinds.idxOf (1, 0, 1)) 0 = 14 from rfl]
          | skip
        grind
    · exact zero _

/-! ## The edges close to a curve -/

/-- The prices as numbers for each level, column and kind of step. -/
def sd6Tube (W : Weights) (d ρ : Nat) : Tube := ⟨d, fun l u κ => fifteenths d ((l, u, 0), (l + κ.1, u + κ.2.1, κ.2.2)), W, ρ⟩

/-- The units of an edge. -/
def unitsAt (d r i : Nat) : Nat := fifteenths d ((steps d r).getD i default)

theorem sd6_units (odd : d % 2 = 1) (ρ : Nat) : ∀ e ∈ steps d r, unitsAt d r (index d r e) = (sd6Tube W d ρ).units e := fun e he => by
  obtain ⟨δ, -, h, -⟩ := (mem_steps odd).1 he
  rw [unitsAt, steps_index he]
  obtain ⟨⟨l, u, t⟩, e₂⟩ := e
  obtain rfl : e₂ = shift (l, u, t) δ := h
  simp only [Tube.units, sd6Tube, Tube.kindOf, shift, Nat.add_sub_cancel_left, fifteenths]
  grind

/-! ## The errors of the edges -/

theorem edges_le (odd : d % 2 = 1) (hd : 2 ≤ d) (hr : 1 ≤ r) {x : Rat} (x₀ : 0 ≤ x) (x₁ : 200 * x ≤ 1) (i : Nat) : (edges d r x).getD i 0 ≤ (if i < (net d r).m then unitsAt d r i else 0 : Nat) * x := by
  by_cases hi : i < (net d r).m
  · obtain ⟨e, he, rfl⟩ := edge_step (d := d) (r := r) hi
    rw [if_pos hi, unitsAt, steps_index he]
    exact (edges_bounds odd hd hr x₀ x₁ he).1
  · rw [if_neg hi, List.getD_eq_getElem?_getD, List.getElem?_eq_none (by rw [edges, edgeOdds_length]; omega)]
    exact Rat.mul_nonneg Rat.natCast_nonneg x₀

theorem edges_ge (odd : d % 2 = 1) (hd : 2 ≤ d) (hr : 1 ≤ r) {x : Rat} (x₀ : 0 ≤ x) (x₁ : 200 * x ≤ 1) : ∀ e ∈ steps d r,
    Memory.share d r (flipsFrom d 0 r) (index d r e) * x * (1 - 58 * x) ≤ (edges d r x).getD (index d r e) 0 := fun e he => by
  refine Rat.le_trans (Rat.mul_le_mul_of_nonneg_left ?_ (Rat.mul_nonneg Rat.natCast_nonneg x₀)) (edges_bounds odd hd hr x₀ x₁ he).2
  have := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 (fifteenths_le (d := d) e)) x₀
  rw [show ((58 : Nat) : Rat) = 58 from rfl] at this
  grind

/-! ## The sum over all sets -/

/-- **Two counts are enough for every unitsAt of rounds.** -/
theorem Meets.sets {s j r : Nat} {u v : Rat} (H : Meets W d s j u v = true) (hd : 3 ≤ d) (hr : s + 1 ≤ r) {p : Rat} (p₀ : 0 ≤ p) :
    p ^ ((d + 1) / 2) * (u * (r + 1) - v) ≤ among d (p / 15) (fun T => ind (Within W d ((d + 1) / 2) j none 0 T)) r := by
  rw [Meets, Bool.and_eq_true, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq, decide_eq_true_eq, certain_eq (by omega), certain_eq (by omega),
    decide_eq_true_eq, firstRound_eq] at H
  obtain ⟨-, more, first⟩ := H
  generalize (d + 1) / 2 = h at *
  have x₀ : 0 ≤ p / 15 := by rw [Rat.div_def]; exact Rat.mul_nonneg p₀ (by decide +kernel)
  have count (s : Nat) : among d (p / 15) (fun T => ind (Within W d h j none 0 T)) s =
      (onward W d (fun g => if g = h then 1 else 0) (floors (flipsFrom d 0 s) 0 d) j none 0 : Nat) * (p / 15) ^ h := by
    have := onward_sets (W := W) (d := d) (x := p / 15) h (floors (flipsFrom d 0 s) 0 d) j none 0
    rwa [Rat.pow_zero, Rat.one_mul] at this
  have sets := grows_on (d := d) (x := p / 15) (f := fun T => ind (Within W d h j none 0 T)) x₀ (fun _ => ind_nonneg _) (fun t T => congrArg ind (propext (within_later h j t T))) s (r - (s + 1))
  rw [show s + 1 + (r - (s + 1)) = r by omega, count (s + 1), count s] at sets
  have fifteen : (p / 15) ^ h * 15 ^ h = p ^ h := by rw [← mul_pow]; congr 1; grind
  have P₀ : 0 ≤ (p / 15) ^ h := Rat.pow_nonneg x₀
  have rounds : ((r - (s + 1) : Nat) : Rat) = r - (s + 1) := by
    have : ((r - (s + 1) : Nat) : Rat) + ((s + 1 : Nat) : Rat) = r := by exact_mod_cast (show r - (s + 1) + (s + 1) = r by omega)
    rw [Rat.natCast_add] at this
    have one : ((1 : Nat) : Rat) = 1 := rfl
    grind
  refine Rat.le_trans ?_ sets
  have n₀ : (0 : Rat) ≤ (r - (s + 1) : Nat) := Rat.natCast_nonneg
  have a := Rat.mul_le_mul_of_nonneg_left first P₀
  have b := Rat.mul_le_mul_of_nonneg_left (Rat.mul_le_mul_of_nonneg_left more P₀) n₀
  rw [rounds] at b ⊢
  rw [← fifteen]
  grind

end LerProof.Memory.Ways
