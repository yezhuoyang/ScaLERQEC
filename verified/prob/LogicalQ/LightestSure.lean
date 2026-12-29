import LerProof.EveryLightest
import LerProof.EveryShort
import LerProof.EveryCertain
/-!
# Two more ends, for every decoder that answers with a lightest set

`memory_meets` is about the program `matching`: `calm(p, r) · p ^ h · (u (r + 1) - v)`.  Here is the same end for every decoder that answers with a lightest set of edges:
`memory_meets_lightest`.  It counts the errors for which every lightest set has another `L`.  And `memory_curve_inside_lightest` is the upper end of `memory_curve_inside`, which
leaves out the ways that leave the memory at its first or last round.
-/
namespace LerProof
open DecoderProof
namespace Memory.Ways
variable {W : Weights} {d r : Nat}

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

/-- What is seen of the errors is, with this probability at least, what is seen of a set of `P`: the part of `memory_sure` that no decoder is in. -/
theorem sure_outcome {a b : Nat} (odd : d % 2 = 1) (hr : 1 ≤ r) (pos : 0 < b) (small : 4 * a ≤ b) (P : List (Point × Point) → Prop) :
    still d r (a / b) * overSets (a / b / 15) (floors (flipsFrom d 0 r) 0 d) (fun T => ind (P T)) ≤
      outcome (memory d r a b).den (fun s => ind (Like d r P ((memory d r a b).seen s.m))) (memory d r a b).ops .none := by
  have b₀ : (0 : Rat) < b := by exact_mod_cast pos
  have unit : (a : Rat) / (15 * b : Nat) = a / b / 15 := by
    rw [Rat.natCast_mul]; have : ((15 : Nat) : Rat) = 15 := rfl
    have := Rat.ne_of_gt b₀; grind
  have p₁ := ratio_nonneg a b
  have p₂ : 4 * ((a : Rat) / b) ≤ 1 := by
    have h : (4 * a : Rat) ≤ b := by exact_mod_cast small
    have := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.inv_pos.2 b₀))
    rw [Rat.mul_inv_cancel _ (Rat.ne_of_gt b₀)] at this; rw [Rat.div_def]; grind
  have calm := memory_calm (d := d) (r := r) pos small odd hr (A := Like d r P)
  have sets := seen_sets_le (d := d) (r := r) (x := a / (15 * b : Nat)) (V := flipsFrom d 0 r) (by rw [unit]; grind) (by rw [unit]; grind) (four_or_ten r 0) (g := fun v => ind (Like d r P v)) fun _ => ind_nonneg _
  have sums : overSets (a / (15 * b : Nat)) (floors (flipsFrom d 0 r) 0 d) (fun T => ind (P T)) ≤ overSets (a / (15 * b : Nat)) (floors (flipsFrom d 0 r) 0 d) fun T => ind (Like d r P (xors (T.map (sign d r)))) := by
    refine overSets_mono (by rw [unit]; grind) fun T hT => ind_mono fun h => ?_
    obtain ⟨rise, all⟩ := picked_floors d hT
    refine ⟨T, fun e he => ?_, rise, h, rfl⟩
    obtain ⟨g, hg, rfl, up, low, -⟩ := all e he
    exact flips_forward odd r 0 (by omega) g hg up (by omega)
  refine Rat.le_trans ?_ calm
  rw [unit] at sets sums ⊢
  have q₀ : 0 ≤ (1 - 4 * ((a : Rat) / b / 15)) ^ seenCount d 4 (flipsFrom d 0 r) * (1 - 10 * ((a : Rat) / b / 15)) ^ seenCount d 10 (flipsFrom d 0 r) :=
    Rat.mul_nonneg (Rat.pow_nonneg (by grind)) (Rat.pow_nonneg (by grind))
  have square : 4 * (4 * ((a : Rat) / b / 15)) * (4 * (a / b / 15)) ≤ 1 := by
    have := Rat.mul_le_mul_of_nonneg_left p₂ p₁; grind
  have κ₀ : 0 ≤ (1 - 4 * (4 * ((a : Rat) / b / 15)) * (4 * (a / b / 15))) ^ (gateCount d * r) * (1 - 15 * ((a : Rat) / b / 15)) ^ (2 * (checksZ d).length * r) *
      (1 - 6 * ((a : Rat) / b / 15)) ^ (2 * (datas d).length) :=
    Rat.mul_nonneg (Rat.mul_nonneg (Rat.pow_nonneg (by grind)) (Rat.pow_nonneg (by grind))) (Rat.pow_nonneg (by grind))
  refine Rat.le_trans (le_of_same ?_) (Rat.mul_le_mul_of_nonneg_left (Rat.le_trans (Rat.mul_le_mul_of_nonneg_left sums q₀) sets) κ₀)
  rw [still, show 1 - (8 * ((a : Rat) / b) / 15) ^ 2 = 1 - 4 * (4 * ((a : Rat) / b / 15)) * (4 * (a / b / 15)) by rw [Rat.pow_succ, Rat.pow_succ, Rat.pow_zero]; grind,
    show 1 - (a : Rat) / b = 1 - 15 * ((a : Rat) / b / 15) by grind, show 1 - 2 * ((a : Rat) / b) / 5 = 1 - 6 * ((a : Rat) / b / 15) by grind,
    show 1 - 4 * ((a : Rat) / b) / 15 = 1 - 4 * ((a : Rat) / b / 15) by grind, show 1 - 2 * ((a : Rat) / b) / 3 = 1 - 10 * ((a : Rat) / b / 15) by grind, Rat.mul_assoc]

/-- What is seen of some steps is seen of a set of edges. -/
theorem like_reaches (odd : d % 2 = 1) (hd : 2 ≤ d) {P : List (Point × Point) → Prop} {v : Nat} (h : Like d r P v) : Reaches (heavy W d r).graph (v % 2 ^ (net d r).n) := by
  obtain ⟨T, all, -, -, rfl⟩ := h
  let c := Net.toggle DecoderProof.quiet (T.map (index d r))
  have seen := (pick_toggle T all).symm.trans (pick_signs odd hd c)
  have marks := heavy_marks (W := W) (d := d) (r := r) c
  have lt : (heavy W d r).graph.syndrome c < 2 ^ (net d r).n := Net.seen_lt (N := heavy W d r) c
  refine ⟨c, ?_⟩
  rw [seen, marks.1, Nat.mul_add_mod, Nat.mod_eq_of_lt lt]

/-- An edge flips `L` or it does not: there is only one bit. -/
theorem flips_one {l : List Nat} {f : Nat → Edge} (h : ∀ i, (f i).obs < 2) : ∀ y, Graph.observables (l.map f) y < 2 := by
  induction l with
  | nil => exact fun _ => Nat.zero_lt_two
  | cons i l ih =>
    intro y
    rw [List.map_cons, Graph.observables]
    refine Nat.xor_lt_two_pow (n := 1) ?_ (ih _)
    split
    · exact h i
    · exact Nat.zero_lt_two
theorem heavy_one (y : Choice) : (heavy W d r).graph.observables y < 2 := flips_one (fun i => by
  show DecoderProof.flips _ < 2
  dsimp only
  split <;> decide) y
end Memory.Ways

open Memory in
/-- **The upper end without the ways that leave the memory**, for every decoder that answers with a lightest set of edges. -/
theorem memory_curve_inside_lightest {W : Weights} {d s : Nat} {E F : Reach} {p₀ : Rat} {as ms : List Rat}
    (H : Counted W d E (Curve E.errors ((d + 1) / 2) (((E.den : Rat) / E.num) ^ W.top) p₀ as) = true) (H' : Counted W d F (fun N _ _ => Fewer W d s F.errors ms N) = true)
    (r a b : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r) (pos : 0 < b) (small : a ≤ b) (top : 0 < p₀) (low : (a : Rat) / b ≤ p₀)
    {D : Nat → Option Nat} (hD : Memory.Lightest (heavy W d r).graph D) :
    ((memory d r a b).expect fun x l => if otherBit l (D x) then 1 else 0) ≤ (a / b) ^ ((d + 1) / 2) * ((r + 1) * poly as (a / b) - if s ≤ r then poly ms (a / b) else 0) := by
  have proper := memory_proper (r := r) (a := a) odd (by omega) hr pos small
  refine Rat.le_trans ?_ (lightest_end (w := fun i => W.weight d ((steps d r).getD i default)) odd (by omega) hr pos small
    (net_every H H' odd hd (ratio_nonneg a b) low top fun 𝓕 _ hA => (memory_coupling odd (by omega) hr pos small).cover 𝓕 hA) hD)
  rw [Circuit.expect_eq, Circuit.expect_eq]
  refine Cmd.E_mono proper.fair (fun q => ?_) _
  generalize parities q.frame.m (memory d r a b).detectors = x
  generalize parities q.frame.m (memory d r a b).observables = l
  show (if otherBit l (D x) then (1 : Rat) else 0) ≤ ind (D x ≠ some l)
  split
  · rename_i h
    refine Ways.le_of_same (ind_true fun e => ?_).symm
    rw [e, otherBit, Bool.xor_self] at h; cases h
  · exact ind_nonneg _

open Memory Memory.Ways in
/-- **A memory of the rotated surface code with the noise SD6: one curve from below for every decoder that answers with a lightest set of edges**, for the weights `W`.  The numbers
are those of `memory_meets`. -/
theorem memory_meets_lightest {W : Weights} {d s j : Nat} {u v : Rat} (H : Meets W d s j u v = true) (r a b : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d)
    (hr : s + 1 ≤ r) (pos : 0 < b) (small : 4 * a ≤ b) {D : Nat → Option Nat} (hD : Memory.Lightest (heavy W d r).graph D) :
    calm d r (a / b) * ((a / b) ^ ((d + 1) / 2) * (u * (r + 1) - v)) ≤ (memory d r a b).expect fun x l => if otherBit l (D x) then 1 else 0 := by
  have hr' : 1 ≤ r := Nat.le_trans (Nat.le_add_left 1 s) hr
  have good := Meets.good H
  let P := Within W d ((d + 1) / 2) j none 0
  refine Rat.le_trans (Meets.sum H hd hr pos small) (Rat.le_trans (sure_outcome odd hr' pos small P) ?_)
  have size : (memory d r a b).detectors.length = (net d r).n := List.length_map _
  have joined : outcome (memory d r a b).den (fun s => ind (Like d r P ((memory d r a b).seen s.m))) (memory d r a b).ops .none =
      (memory d r a b).expect fun x l => ind (Like d r P (2 ^ (net d r).n * l + x)) := by
    show _ = outcome _ _ _ _
    congr 1; funext s
    rw [Circuit.seen, parities_join, size]
    exact congrArg (fun v => ind (Like d r P v)) (Nat.add_comm _ _)
  have proper := memory_proper (r := r) (a := a) odd (by omega) hr' pos (by omega)
  rw [joined, Circuit.expect_eq, Circuit.expect_eq]
  refine Cmd.E_mono proper.fair (fun q => ?_) _
  have xlt : parities q.frame.m (memory d r a b).detectors < 2 ^ (net d r).n := size ▸ Tables.parities_lt _ _
  have llt : parities q.frame.m (memory d r a b).observables < 2 := Tables.parities_lt _ (memory d r a b).observables
  generalize parities q.frame.m (memory d r a b).detectors = x at *
  generalize parities q.frame.m (memory d r a b).observables = l at *
  by_cases like : Like d r P (2 ^ (net d r).n * l + x)
  · rw [ind_true like]
    have reach := like_reaches (W := W) odd (by omega) like
    obtain ⟨T, all, rise, within, e⟩ := like
    rw [Nat.mul_add_mod, Nat.mod_eq_of_lt xlt] at reach
    obtain ⟨y, best, answer⟩ := hD x reach
    have other := sure_other (r := r) good.1 odd (by omega) all rise (within_sure good.2.2 within) (x := y) (by
      rw [← e, Nat.mul_add_mod, Nat.mod_eq_of_lt xlt]; exact best)
    rw [← e, Nat.mul_add_div (Nat.two_pow_pos _), Nat.div_eq_of_lt xlt, Nat.add_zero] at other
    have one := heavy_one (W := W) (d := d) (r := r) y
    rw [answer, if_pos]; · exact Rat.le_refl
    generalize (heavy W d r).graph.observables y = c at *
    rw [otherBit]
    rcases (by omega : l = 0 ∨ l = 1) with rfl | rfl <;> rcases (by omega : c = 0 ∨ c = 1) with rfl | rfl <;> simp_all
  · rw [ind_false like]; split <;> decide
end LerProof
