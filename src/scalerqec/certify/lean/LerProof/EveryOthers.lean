import LerProof.EveryFees
/-!
# The lower end with other errors

`memory_others` is the lower end for `matching` that allows other errors: the sets `T` of `(d + 1) / 2` errors for which every lightest correction has `L(C) ≠ L(T)`, no other error close
to the curve of `T` (`Tube.run` adds the prices of the edges there), and no arcs of other errors that could change the answer (`Store.words` adds how likely they are, for all words).

The numbers of the end are arguments.  What the kernel has to check for them is in the hypotheses `H`, `C`, `checked`, `near` and `words`; `ready`, `plain` and `fair` are decided.  A sharper
count changes only these.
-/
namespace LerProof
open DecoderProof

namespace Memory.Ways

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

/-! ## The numbers of the tables are decided -/

instance (F : Frame) (W : Weights) (D : Nat) : Decidable (F.Fits W D) :=
  decidable_of_iff (0 < F.m ∧ (2 * D + 1) * ((2 * D + 1) * (2 * F.layers + 1)) + 1 < F.E ∧ F.β * (2 * D) + F.γ * (2 * F.layers) < F.m ∧ F.cut + 1 < F.len W)
    ⟨fun ⟨a, b, c, e⟩ => ⟨a, b, c, e⟩, fun ⟨a, b, c, e⟩ => ⟨a, b, c, e⟩⟩

instance (P : Plan) (W : Weights) (D : Nat) (fees : List Nat) : Decidable (P.Small W D fees) :=
  decidable_of_iff (25 ≤ P.frame.bits ∧ P.frame.len W * P.frame.m < 2 ^ 21 ∧ 0 < P.den ∧ P.den < 2 ^ 22 ∧ P.frame.Fits W D ∧ 2 * nsum kinds (feeOf fees) < P.frame.E)
    ⟨fun ⟨a, b, c, e, f, g⟩ => ⟨a, b, c, e, f, g⟩, fun ⟨a, b, c, e, f, g⟩ => ⟨a, b, c, e, f, g⟩⟩

instance (P : Plan) (W : Weights) (d D n : Nat) : Decidable (P.Coastal W d D n) :=
  decidable_of_iff ((P.frame.α = 1 ∧ P.frame.β = 0 ∧ P.frame.γ = 0) ∧ d < P.frame.m ∧ P.frame.low ≤ P.frame.size ∧ P.frame.size - P.frame.low + W.side ≤ P.frame.cut + 1 ∧ W.side < P.frame.low + P.frame.cut ∧
      (2 * D + 1) * ((2 * D + 1) * (2 * P.frame.layers + 1)) * ((P.frame.size - P.frame.low + W.side) * (n * 2 ^ P.fine)) + (d - 1) * ((P.frame.size - P.frame.low) * (P.den * 2 ^ P.fine)) + 1 < P.frame.E)
    ⟨fun ⟨a, b, c, e, f, g⟩ => ⟨a, b, c, e, f, g⟩, fun ⟨a, b, c, e, f, g⟩ => ⟨a, b, c, e, f, g⟩⟩

instance (P : Plan) (W : Weights) (D : Nat) (fees : List Nat) (ρ i n : Nat) : Decidable (P.Spanning W D fees ρ i n) := by unfold Plan.Spanning; infer_instance
instance (P : Plan) (W : Weights) (d : Nat) (fees : List Nat) (N : Nat) (c₀ b : Rat) (ρ i n : Nat) : Decidable (P.Coasting W d fees N c₀ b ρ i n) := by unfold Plan.Coasting; infer_instance

instance (K : Word.Kit) : Decidable K.Ready :=
  decidable_of_iff ((K.o : Int) = Word.total K.y K.d ∧ 2 * K.o < 2 ^ 8 ∧ (0 < K.Ut ∧ 0 < K.Uh) ∧ (K.d + 1) * (K.d + 1) * (4 * (2 ^ K.b * (4 + 6 * K.d * 2 ^ (4 * K.o)))) < 2 ^ K.B)
    ⟨fun ⟨a, b, c, e⟩ => ⟨a, b, c, e⟩, fun ⟨a, b, c, e⟩ => ⟨a, b, c, e⟩⟩

instance (B : Store) (W : Weights) (d : Nat) (fees : List Nat) (ρ : Nat) : Decidable (B.Ready W d fees ρ) :=
  decidable_of_iff ((13 ≤ B.mid.frame.cut + B.mid.frame.low ∧ 13 ≤ B.side.frame.cut + B.side.frame.low) ∧ (0 < B.mid.den ∧ 0 < B.side.den) ∧
      B.mid.Spanning W (d - 2) fees ρ (B.mid.frame.cut + B.mid.frame.low - 13) B.n ∧ B.side.Coasting W d fees B.bank B.c₀ B.b ρ (B.side.frame.cut + B.side.frame.low - 13) B.n ∧ (B.kit W d).Ready ∧ d - 1 ≤ B.mids.length)
    ⟨fun ⟨a, b, c, e, f, g⟩ => ⟨a, b, c, e, f, g⟩, fun ⟨a, b, c, e, f, g⟩ => ⟨a, b, c, e, f, g⟩⟩

/-! ## The sum over all words -/

variable (B : Store) (W : Weights)

/-- The program for part `q` of the words of `h` errors that cost at most `j`. -/
noncomputable def Store.bill (d h k m q : Nat) (sts : List Word.Stat) (ys lv : List Nat) : Bill := ⟨W, d, h, fun mask hop toll => (B.kit W d).count sts ys lv k mask hop toll, k, m, q⟩

/-- **What spoils the words of part `q` together**, in units of `1 / 2 ^ k`, and the words that count as if they always failed: `c` gets both sums. -/
noncomputable def Store.adds {α : Type} (d h j k m q : Nat) (c : Nat → Nat → α) : α :=
  each (B.kit W d).forced (Word.ends d) fun sts => each (fun l k => force (W.ledge d l) k) (List.range d) fun ys => each (fun l k => force l k) (Word.levels d) fun lv =>
    (B.bill W d h k m q sts ys lv).all d 0 j 0 0 c

/-- The two sums of part `q` are at most `G` and `Z`. -/
noncomputable def Store.words (d h j k m q G Z : Nat) : Bool := B.adds W d h j k m q fun x z => Nat.ble x G && Nat.ble z Z

/-- The number of a word. -/
noncomputable def Store.spoils (d k : Nat) (s : Spell) : Nat :=
  (B.kit W d).count ((Word.ends d).map (B.kit W d).stat) ((List.range d).map (W.ledge d)) (Word.levels d) k s.1 s.2.1 s.2.2

/-- The two sums of the first `n` of `m` parts are at most `G` and `Z`. -/
def Store.Upto (d h j k m n G Z : Nat) : Prop := 0 < m ∧ (nsum (List.range n) fun q => trees d W h (inPart m q (good k (B.spoils W d k))) d 0 j) ≤ G ∧
  (nsum (List.range n) fun q => trees d W h (inPart m q (bad k (B.spoils W d k))) d 0 j) ≤ Z

variable {B W}

theorem Store.words_spec {d h j k m q G Z : Nat} (H : B.words W d h j k m q G Z = true) :
    trees d W h (inPart m q (good k (B.spoils W d k))) d 0 j ≤ G ∧ trees d W h (inPart m q (bad k (B.spoils W d k))) d 0 j ≤ Z := by
  unfold Store.words Store.adds at H
  rw [each_eq (g := (B.kit W d).stat) fun e k => Word.forced_eq e k, each_eq (g := W.ledge d) fun _ _ => force_eq _ _, each_eq (f := fun l k => force l k) (g := id) fun _ _ => force_eq _ _, List.map_id, Bill.all_eq, Nat.zero_add, Nat.zero_add,
    Bool.and_eq_true] at H
  exact ⟨Nat.le_of_ble_eq_true H.1, Nat.le_of_ble_eq_true H.2⟩

/-- No part yet. -/
theorem Store.upto_zero {d h j k m : Nat} (pos : 0 < m) : B.Upto W d h j k m 0 0 0 := ⟨pos, Nat.le_refl _, Nat.le_refl _⟩

/-- One part more. -/
theorem Store.Upto.next {d h j k m n G Z G' Z' : Nat} (H : B.Upto W d h j k m n G Z) (more : B.words W d h j k m n G' Z' = true) : B.Upto W d h j k m (n + 1) (G + G') (Z + Z') := by
  obtain ⟨a, b⟩ := Store.words_spec more
  refine ⟨H.1, ?_, ?_⟩ <;> rw [List.range_succ, nsum_append, nsum_cons, nsum_nil, Nat.add_zero]
  · exact Nat.add_le_add H.2.1 a
  · exact Nat.add_le_add H.2.2 b

/-- **All parts are all words.** -/
theorem Store.Upto.all {d h j k m G Z : Nat} (H : B.Upto W d h j k m m G Z) :
    trees d W h (good k (B.spoils W d k)) d 0 j ≤ G ∧ trees d W h (bad k (B.spoils W d k)) d 0 j ≤ Z := by
  obtain ⟨pos, a, b⟩ := H
  exact ⟨by rwa [trees_parts pos], by rwa [trees_parts pos]⟩

/-! ## The numbers of the end -/

/-- **Nothing else close by**: the flips of the gates are not quite independent, and no other error is on the edges close to the curve, which have together `N` units, or on one of the `h`
edges of `T` a second time. -/
def hush (d r h N : Nat) (p : Rat) : Rat :=
  (1 - (8 * p / 15) ^ 2) ^ (4 * d * (d - 1) * r) * (1 - 2 * p ^ 2 / 3) ^ (2 * d ^ 2) * (1 - p / (15 - 58 * p)) ^ N * (1 - 58 * p / 15) ^ h

/-- What the numbers have to fulfil.  The count of all ways from side to side may be for a larger probability `p₁`. -/
def Fair (W : Weights) (B : Store) (fees : List Nat) (d s ρ k G Z : Nat) (u v p₀ p₁ : Rat) (as : List Rat) (c e z : Rat) : Prop :=
  0 < ρ ∧ (∀ δ ∈ kinds, dearest δ ≤ feeOf fees δ) ∧ 99 ≤ B.bank ∧ (0 < p₀ ∧ p₀ ≤ p₁ ∧ 40 * p₀ ≤ 3) ∧ (p₀ * B.mid.den ≤ 15 ∧ p₀ * B.side.den ≤ 15) ∧ (0 ≤ u ∧ v ≤ u * (s + 2)) ∧
    p₀ ^ ((d + 1) / 2) * poly as p₀ ≤ c * p₀ ∧ (G : Rat) ≤ e * p₀ * (2 ^ k : Nat) * 15 ^ ((d + 1) / 2) ∧ (Z : Rat) ≤ z * 15 ^ ((d + 1) / 2) ∧ (sd6Tube W d ρ).Ready

instance (W : Weights) (B : Store) (fees : List Nat) (d s ρ k G Z : Nat) (u v p₀ p₁ : Rat) (as : List Rat) (c e z : Rat) : Decidable (Fair W B fees d s ρ k G Z u v p₀ p₁ as c e z) := by unfold Fair; infer_instance

private theorem product_le {a b c e : Rat} (h : a ≤ b) (h' : c ≤ e) (c₀ : 0 ≤ c) (b₀ : 0 ≤ b) : a * c ≤ b * e :=
  Rat.le_trans (Rat.mul_le_mul_of_nonneg_right h c₀) (Rat.mul_le_mul_of_nonneg_left h' b₀)

private theorem nonneg_left {a b : Rat} (h : 0 ≤ a * b) (b₀ : 0 < b) : 0 ≤ a := by
  have := Rat.mul_nonneg h (Rat.le_of_lt (Rat.inv_pos.2 b₀))
  rwa [Rat.mul_assoc, Rat.mul_inv_cancel _ (Rat.ne_of_gt b₀), Rat.mul_one] at this

variable {d r : Nat}

/-- The factor for the noise that is not independent. -/
theorem lossless_ge {p : Rat} (p₀ : 0 ≤ p) (p₁ : 40 * p ≤ 3) (gates : gateCount d ≤ 4 * d * (d - 1)) (datas : (datas d).length ≤ d ^ 2) :
    0 ≤ (1 - (8 * p / 15) ^ 2) ^ (4 * d * (d - 1) * r) * (1 - 2 * p ^ 2 / 3) ^ (2 * d ^ 2) ∧
      (1 - (8 * p / 15) ^ 2) ^ (4 * d * (d - 1) * r) * (1 - 2 * p ^ 2 / 3) ^ (2 * d ^ 2) ≤ lossless d r (p / 15) := by
  have two : p ^ 2 = p * p := by rw [Rat.pow_succ, Rat.pow_succ, Rat.pow_zero, Rat.one_mul]
  have sq : 0 ≤ p * p := Rat.mul_nonneg p₀ p₀
  have less : 40 * (p * p) ≤ 3 * p := by have := Rat.mul_le_mul_of_nonneg_right p₁ p₀; grind
  have a : (8 * p / 15) ^ 2 = 4 * (4 * (p / 15)) * (4 * (p / 15)) := by rw [Rat.pow_succ, Rat.pow_succ, Rat.pow_zero]; grind
  have b : 2 * p ^ 2 / 3 = 150 * (p / 15) * (p / 15) := by rw [two]; grind
  have a₀ : 0 ≤ 1 - 4 * (4 * (p / 15)) * (4 * (p / 15)) ∧ 1 - 4 * (4 * (p / 15)) * (4 * (p / 15)) ≤ 1 := by constructor <;> grind
  have b₀ : 0 ≤ 1 - 150 * (p / 15) * (p / 15) ∧ 1 - 150 * (p / 15) * (p / 15) ≤ 1 := by constructor <;> grind
  rw [a, b, lossless]
  exact ⟨Rat.mul_nonneg (Rat.pow_nonneg a₀.1) (Rat.pow_nonneg b₀.1),
    product_le (pow_split a₀.1 a₀.2 (Nat.mul_le_mul_right r gates)) (pow_split b₀.1 b₀.2 (Nat.mul_le_mul_left 2 datas)) (Rat.pow_nonneg b₀.1) (Rat.pow_nonneg a₀.1)⟩

theorem Meets.sizes {s j : Nat} {u v : Rat} (H : Meets W d s j u v = true) : gateCount d ≤ 4 * d * (d - 1) ∧ (datas d).length ≤ d ^ 2 := by
  rw [Meets, Bool.and_eq_true, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at H
  exact ⟨H.1.1.2.1, H.1.1.2.2.2⟩

/-- **How likely it is that every lightest correction has `L(C) ≠ L(T)`**, for independent errors on the edges. -/
theorem edges_others {s j : Nat} {u v : Rat} (H : Meets W d s j u v = true) {E : Reach} {p₀ p₁ : Rat} {as : List Rat}
    (C : Counted W d E (Curve E.errors ((d + 1) / 2) (((E.den : Rat) / E.num) ^ W.top) p₁ as) = true) {fees : List Nat} {ρ : Nat} (ready : B.Ready W d fees ρ) (checked : B.Checked W d fees ρ)
    (plain : W.Plain d ((d + 1) / 2) j 4) {N : Nat} (near : (sd6Tube W d ρ).run (fun M => Nat.ble M N) = true) {k m G Z : Nat} (words : B.Upto W d ((d + 1) / 2) j k m m G Z) {c e z : Rat}
    (fair : Fair W B fees d s ρ k G Z u v p₀ p₁ as c e z) (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : s + 1 ≤ r) {p : Rat} (pos : 0 ≤ p) (low : p ≤ p₀) :
    (1 - p / (15 - 58 * p)) ^ N * (1 - 58 * p / 15) ^ ((d + 1) / 2) * (p ^ ((d + 1) / 2) * ((1 - c * (r + 1) * p) * (u * (r + 1) - v) - (r + 1) * (e * p + z))) ≤
      Pr (edges d r (p / 15)) fun y => Differs W d r (pick (signs d r) y) := by
  obtain ⟨hρ, fees_fair, bank, ⟨p₀pos, less, p₀small⟩, ⟨den, den'⟩, ⟨u₀, more⟩, hc, he, hz, tube⟩ := fair
  have p₀nn := Rat.le_of_lt p₀pos
  have inv : p₀ * p₀⁻¹ = 1 := Rat.mul_inv_cancel _ (Rat.ne_of_gt p₀pos)
  have i₀ : 0 < p₀⁻¹ := Rat.inv_pos.2 p₀pos
  have x₀ : 0 ≤ p / 15 := by grind
  have x₁ : 200 * (p / 15) ≤ 1 := by grind
  have law := edges_law (d := d) (r := r) x₀ (by grind)
  have r₀ : (0 : Rat) ≤ r + 1 := by have := Rat.natCast_nonneg (a := r); grind
  let q (i : Nat) : Rat := p₀ * price d r i
  have hr' : 1 ≤ r := by omega
  -- the edges
  have up : ∀ i, (edges d r (p / 15)).getD i 0 ≤ p / p₀ * q i := fun i => by
    refine Rat.le_trans (edges_le odd (by omega) hr' x₀ x₁ i) (le_of_same ?_)
    show _ = p / p₀ * (p₀ * price d r i)
    have same : price d r i = ((if i < (net d r).m then unitsAt d r i else 0 : Nat) : Rat) / 15 := rfl
    rw [same, Rat.div_def p p₀]; grind
  have μ₀ : 0 ≤ p / p₀ := by rw [Rat.div_def]; exact Rat.mul_nonneg pos (Rat.le_of_lt i₀)
  have μ₁ : p / p₀ ≤ 1 := by rw [Rat.div_def, ← inv]; exact Rat.mul_le_mul_of_nonneg_right low (Rat.le_of_lt i₀)
  -- the ways from side to side
  have chains := wholes_le (r := r) C plain.1 odd hd p₀pos less
  have ω₀ := Rat.le_trans (rsum_nonneg fun F _ => wgt_nonneg (q := q) (fun i => (sd6_fees (d := d) (r := r) fees_fair p₀nn ready.dens.1 den).nonneg i) F) chains
  -- the edges close to the curve
  have calm : ∀ {P : Point} {S : List Leg} {X : List Hop} (t : Trail d r 0 P S X) (few : X.length ≤ 1), (1 - p / (15 - 58 * p)) ^ N ≤
      calmly (fun i => (edges d r (p / 15)).getD i 0) ((t.curve W few odd hd).around (sides W d r plain.1 odd hd) ρ) := fun t few => by
    have sum := tube_le (B := sd6Tube W d ρ) tube rfl rfl (good := plain.1) (odd := odd) (hd := hd) (few := few) t (n := unitsAt d r) (sd6_units odd ρ) near
    have y₀ : 0 < 15 - 58 * p := by grind
    have same : p / 15 / (1 - ((58 : Nat) : Rat) * (p / 15)) = p / (15 - 58 * p) := by
      have a : 1 - ((58 : Nat) : Rat) * (p / 15) = (15 - 58 * p) * 15⁻¹ := by rw [show ((58 : Nat) : Rat) = 58 from rfl]; grind
      rw [a]; grind
    have units := calmly_units x₀ (N := 58) (by rw [show ((58 : Nat) : Rat) = 58 from rfl]; grind) (p := fun i => (edges d r (p / 15)).getD i 0) (n := unitsAt d r) ((t.curve W few odd hd).around (sides W d r plain.1 odd hd) ρ)
      (fun i _ => Rat.le_trans (edges_le odd (by omega) hr' x₀ x₁ i) (Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 (by split <;> omega)) x₀)) (fun i _ => fifteenths_le _)
    rw [same] at units
    have i₁ : 0 < (15 - 58 * p)⁻¹ := Rat.inv_pos.2 y₀
    have inv₁ : (15 - 58 * p) * (15 - 58 * p)⁻¹ = 1 := Rat.mul_inv_cancel _ (Rat.ne_of_gt y₀)
    have b₀ : 0 ≤ p / (15 - 58 * p) := by rw [Rat.div_def]; exact Rat.mul_nonneg pos (Rat.le_of_lt i₁)
    have b₁ : p / (15 - 58 * p) ≤ 1 := by
      have := Rat.mul_le_mul_of_nonneg_right (show p ≤ 15 - 58 * p by grind) (Rat.le_of_lt i₁)
      rw [Rat.div_def]; grind
    exact Rat.le_trans (pow_split (by grind) (by grind) sum) units
  have κ₀ : 0 ≤ (1 - p / (15 - 58 * p)) ^ N := by
    have y₀ : 0 < 15 - 58 * p := by grind
    have i₁ : 0 < (15 - 58 * p)⁻¹ := Rat.inv_pos.2 y₀
    have inv₁ : (15 - 58 * p) * (15 - 58 * p)⁻¹ = 1 := Rat.mul_inv_cancel _ (Rat.ne_of_gt y₀)
    have := Rat.mul_le_mul_of_nonneg_right (show p ≤ 15 - 58 * p by grind) (Rat.le_of_lt i₁)
    exact Rat.pow_nonneg (by rw [Rat.div_def]; grind)
  have σ₀ : 0 ≤ 1 - 58 * (p / 15) := by grind
  have main := alone_le (r := r) ready checked hρ odd hd plain (q := q) (sd6_fees fees_fair p₀nn ready.dens.1 den) (sd6_fees fees_fair p₀nn ready.dens.2 den')
    (sd6_banks odd hd bank p₀nn ready.dens.2 den') law μ₀ μ₁ up ω₀ chains x₀ σ₀ (edges_ge odd (by omega) hr' x₀ x₁) κ₀ calm (k := k) (g := B.spoils W d k) fun _ => rfl
  rw [show 1 - 58 * p / 15 = 1 - 58 * (p / 15) by grind]
  have C₀ := Rat.mul_nonneg κ₀ (Rat.pow_nonneg (n := (d + 1) / 2) σ₀)
  have K₀ : (0 : Rat) < ((2 ^ k : Nat) : Rat) := by exact_mod_cast Nat.two_pow_pos k
  have F₀ : (0 : Rat) < 15 ^ ((d + 1) / 2) := Rat.pow_pos (by decide)
  have Q₀ : 0 ≤ p ^ ((d + 1) / 2) := Rat.pow_nonneg pos
  have e₀ : 0 ≤ e := by
    have := Rat.mul_pos (Rat.mul_pos p₀pos K₀) F₀
    refine nonneg_left (b := p₀ * ((2 ^ k : Nat) : Rat) * 15 ^ ((d + 1) / 2)) ?_ this
    have := Rat.natCast_nonneg (a := G); grind
  have z₀ : 0 ≤ z := nonneg_left (Rat.le_trans Rat.natCast_nonneg hz) F₀
  have rows : 0 ≤ u * (r + 1) - v := by
    have : ((s + 1 : Nat) : Rat) ≤ r := Rat.natCast_le_natCast.2 hr
    rw [Rat.natCast_add, show ((1 : Nat) : Rat) = 1 from rfl] at this
    have := Rat.mul_le_mul_of_nonneg_left this u₀
    grind
  have other₀ : 0 ≤ (r + 1) * (e * p + z) := Rat.mul_nonneg r₀ (by have := Rat.mul_nonneg e₀ pos; grind)
  by_cases neg : 1 - c * (r + 1) * p ≤ 0
  · refine Rat.le_trans ?_ (Pr_nonneg law _)
    have a := Rat.mul_nonneg (show 0 ≤ -(1 - c * (r + 1) * p) by grind) rows
    have b := Rat.mul_nonneg C₀ (Rat.mul_nonneg Q₀ (show 0 ≤ -((1 - c * (r + 1) * p) * (u * (r + 1) - v) - (r + 1) * (e * p + z)) by grind))
    grind
  refine Rat.le_trans ?_ main
  refine Rat.mul_le_mul_of_nonneg_left ?_ C₀
  -- the sums
  have sets := Meets.sets (r := r) H hd hr pos
  unfold among at sets
  rw [floors_tiers (flips_forward odd r 0 (Nat.le_of_eq (Nat.zero_add r))) d (i := 0) (by omega)] at sets
  obtain ⟨hG, hZ⟩ := words.all
  have price : ∀ e ∈ steps d r, Memory.share d r (flipsFrom d 0 r) (index d r e) ≤ fifteenths d e := fun e he => Nat.le_trans (share_flips _) (share_le odd (by omega) hr' he)
  have good_le := trees_le (W := W) (h := (d + 1) / 2) (g := good k (B.spoils W d k)) (V := flipsFrom d 0 r) (r := r) odd x₀ price (by omega) d (i := 0) (j := j) (by omega)
  have bad_le := trees_le (W := W) (h := (d + 1) / 2) (g := bad k (B.spoils W d k)) (V := flipsFrom d 0 r) (r := r) odd x₀ price (by omega) d (i := 0) (j := j) (by omega)
  have P₀ : 0 ≤ (p / 15) ^ ((d + 1) / 2) := Rat.pow_nonneg x₀
  have fifteen : (p / 15) ^ ((d + 1) / 2) * 15 ^ ((d + 1) / 2) = p ^ ((d + 1) / 2) := by rw [← mul_pow]; congr 1; grind
  have good_le := Rat.le_trans good_le (Rat.mul_le_mul_of_nonneg_right (Rat.mul_le_mul_of_nonneg_left (Rat.natCast_le_natCast.2 hG) r₀) P₀)
  have bad_le := Rat.le_trans bad_le (Rat.mul_le_mul_of_nonneg_right (Rat.mul_le_mul_of_nonneg_left (Rat.natCast_le_natCast.2 hZ) r₀) P₀)
  generalize goes d (p / 15) W ((d + 1) / 2) (good k (B.spoils W d k)) (flipsFrom d 0 r) r d 0 none j 0 (0, 0, 0) = g₁ at *
  generalize goes d (p / 15) W ((d + 1) / 2) (bad k (B.spoils W d k)) (flipsFrom d 0 r) r d 0 none j 0 (0, 0, 0) = g₂ at *
  generalize (overSets (p / 15) (tiers d r (flipsFrom d 0 r) 0 d) fun T => ind (Within W d ((d + 1) / 2) j none 0 T)) = A at *
  have invK : ((2 ^ k : Nat) : Rat) * ((2 ^ k : Nat) : Rat)⁻¹ = 1 := Rat.mul_inv_cancel _ (Rat.ne_of_gt K₀)
  have iK : 0 < ((2 ^ k : Nat) : Rat)⁻¹ := Rat.inv_pos.2 K₀
  generalize ((2 ^ k : Nat) : Rat) = K at *
  generalize p ^ ((d + 1) / 2) = Q at *
  generalize (p / 15) ^ ((d + 1) / 2) = P at *
  generalize (15 : Rat) ^ ((d + 1) / 2) = F at *
  generalize p₀ ^ ((d + 1) / 2) * poly as p₀ = Y at *
  generalize u * ((r : Rat) + 1) - v = R at *
  have m₀ : 0 ≤ p * p₀⁻¹ := Rat.mul_nonneg pos (Rat.le_of_lt i₀)
  -- the ways from side to side
  have ways : p / p₀ * ((r + 1) * Y) ≤ c * (r + 1) * p := by
    have := Rat.mul_le_mul_of_nonneg_left (Rat.mul_le_mul_of_nonneg_left hc r₀) m₀
    rw [Rat.div_def]
    refine Rat.le_trans this (le_of_same ?_)
    rw [show p * p₀⁻¹ * ((r + 1) * (c * p₀)) = p * (r + 1) * c * (p₀ * p₀⁻¹) by grind, inv]; grind
  have first : Q * ((1 - c * (r + 1) * p) * R) ≤ (1 - p / p₀ * ((r + 1) * Y)) * A := by
    have a := Rat.mul_le_mul_of_nonneg_right (show 1 - c * (r + 1) * p ≤ 1 - p / p₀ * ((r + 1) * Y) by grind) (Rat.mul_nonneg Q₀ rows)
    have b := Rat.mul_le_mul_of_nonneg_left sets (show 0 ≤ 1 - p / p₀ * ((r + 1) * Y) by grind)
    exact Rat.le_trans (le_of_same (by grind)) (Rat.le_trans a b)
  -- the arcs
  have second : p / p₀ / K * g₁ ≤ Q * ((r + 1) * (e * p)) := by
    have mK := Rat.mul_nonneg m₀ (Rat.le_of_lt iK)
    have a := Rat.mul_le_mul_of_nonneg_left good_le mK
    have b := Rat.mul_le_mul_of_nonneg_left (Rat.mul_le_mul_of_nonneg_right (Rat.mul_le_mul_of_nonneg_left he r₀) P₀) mK
    rw [Rat.div_def, Rat.div_def]
    refine Rat.le_trans a (Rat.le_trans b (le_of_same ?_))
    rw [show p * p₀⁻¹ * K⁻¹ * ((r + 1) * (e * p₀ * K * F) * P) = p * (r + 1) * e * (P * F) * (p₀ * p₀⁻¹) * (K * K⁻¹) by grind, inv, invK, fifteen]; grind
  have third : g₂ ≤ Q * ((r + 1) * z) := by
    have b := Rat.mul_le_mul_of_nonneg_right (Rat.mul_le_mul_of_nonneg_left hz r₀) P₀
    refine Rat.le_trans bad_le (Rat.le_trans b (le_of_same ?_))
    rw [show (r + 1) * (z * F) * P = (r + 1) * z * (P * F) by grind, fifteen]; grind
  have split : Q * ((1 - c * (r + 1) * p) * R - (r + 1) * (e * p + z)) = Q * ((1 - c * (r + 1) * p) * R) - Q * ((r + 1) * (e * p)) - Q * ((r + 1) * z) := by grind
  rw [split]
  clear split
  generalize Q * ((1 - c * (r + 1) * p) * R) = a₁ at *
  generalize Q * ((r + 1) * (e * p)) = a₂ at *
  generalize Q * ((r + 1) * z) = a₃ at *
  generalize (1 - p / p₀ * ((r + 1) * Y)) * A = b₁ at *
  generalize p / p₀ / K * g₁ = b₂ at *
  clear main
  grind

end Memory.Ways

open Memory Memory.Ways

/-- **A memory of the rotated surface code with the noise SD6, decoded by `matching` with the weights `W`: a curve from below that allows other errors.**  For every number of rounds
`r ≥ s + 1` that fits into the memory of the program and every `p = a / b ≤ p₀`, the answer is `⊥` or another value than the flip of `Z̄` with probability at least
`hush(p, r) · p ^ h · ((1 - c (r + 1) p) (u (r + 1) - v) - (r + 1) (e p + z))` with `h = (d + 1) / 2`. -/
theorem memory_others {W : Weights} {d s j : Nat} {u v : Rat} (H : Meets W d s j u v = true) {E : Reach} {p₀ p₁ : Rat} {as : List Rat}
    (C : Counted W d E (Memory.Curve E.errors ((d + 1) / 2) (((E.den : Rat) / E.num) ^ W.top) p₁ as) = true) {B : Store} {fees : List Nat} {ρ : Nat} (ready : B.Ready W d fees ρ) (checked : B.Checked W d fees ρ)
    (plain : W.Plain d ((d + 1) / 2) j 4) {N : Nat} (near : (sd6Tube W d ρ).run (fun M => Nat.ble M N) = true) {k m G Z : Nat} (words : B.Upto W d ((d + 1) / 2) j k m m G Z) {c e z : Rat}
    (fair : Fair W B fees d s ρ k G Z u v p₀ p₁ as c e z) (r a b long : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : s + 1 ≤ r) (pos : 0 < b) (small : 4 * a ≤ b) (low : (a : Rat) / b ≤ p₀)
    (fits : 39 * (r + 1) * (d * (d + 1)) + 3 * ((r + 1) * (d ^ 2 - 1)) + long + 11 < 2 ^ 30) (propose : Nat → List Nat) :
    Derives (matching (heavy W d r).graph (net d r).n long propose) ((memory d r a b).withNoise (memory_proper odd (by omega) (by omega) pos (by omega)))
      ((memory d r a b).withNoise (memory_proper odd (by omega) (by omega) pos (by omega))).noneOrOther .ge
      (hush d r ((d + 1) / 2) N (a / b) * ((a / b) ^ ((d + 1) / 2) * ((1 - c * (r + 1) * (a / b)) * (u * (r + 1) - v) - (r + 1) * (e * (a / b) + z)))) := by
  have same {x y : Rat} (h : x = y) : x ≤ y := h ▸ Rat.le_refl
  have b₀ : (0 : Rat) < b := by exact_mod_cast pos
  have unit : (a : Rat) / (15 * b : Nat) = a / b / 15 := by
    rw [Rat.natCast_mul]; have : ((15 : Nat) : Rat) = 15 := rfl
    have := Rat.ne_of_gt b₀; grind
  have light : 2 * W.top < 4294967296 := (Meets.good H).2.1
  refine matching_differs (w := fun i => W.weight d ((steps d r).getD i default)) (fun i => by have := weight_le (W := W) (d := d) ((steps d r).getD i default); (try dsimp only); omega)
    odd (by omega) (by omega) pos (by omega) fits (A := Differs W d r) (fun v h y best => h y best) ?_ propose
  have flips := memory_edges (d := d) (r := r) odd (by omega) (by omega) pos small (A := Differs W d r)
  rw [unit] at flips
  have p₁ := ratio_nonneg a b
  have p₂ : 40 * ((a : Rat) / b) ≤ 3 := by have := fair.2.2.2.1.2.2; grind
  obtain ⟨calm₀, calm⟩ := lossless_ge (d := d) (r := r) p₁ p₂ (Meets.sizes H).1 (Meets.sizes H).2
  have edges := edges_others (r := r) H C ready checked plain near words fair odd hd hr p₁ low
  have Pr₀ := Pr_nonneg (edges_law (d := d) (r := r) (x := (a : Rat) / b / 15) (by grind) (by grind)) fun y => Differs W d r (pick (signs d r) y)
  refine Rat.le_trans ?_ flips
  refine Rat.le_trans (Rat.le_trans (same ?_) (Rat.mul_le_mul_of_nonneg_left edges calm₀)) (Rat.mul_le_mul_of_nonneg_right calm Pr₀)
  unfold hush
  grind

end LerProof
