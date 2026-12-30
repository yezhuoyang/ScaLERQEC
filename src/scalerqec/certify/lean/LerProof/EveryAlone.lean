import LerProof.EveryAnswer
import LerProof.EveryWords
/-!
# The sum over all sets of errors

The sets `T` of `h` errors whose curve is alone exclude each other, and for each of them every lightest correction has `L(C) ≠ L(z)`.  So the probability of a `z` with this property is at
least the sum over all `T` (`alone_le`).  All that is known about the noise is in the hypotheses: how likely an error on an edge is (at most `μ q`, and at least `λ x` times a number `share`).
-/
namespace LerProof.Memory.Ways
open DecoderProof

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

private theorem rsum_minus {α : Type} (l : List α) (f g : α → Rat) : rsum l (fun a => f a - g a) = rsum l f - rsum l g := by
  induction l with
  | nil => rw [rsum_nil, rsum_nil, rsum_nil]; grind
  | cons a l ih => rw [rsum_cons, rsum_cons, rsum_cons, ih]; grind

variable {W : Weights} {d r : Nat}

/-- The likelihood of the errors, from the numbers of their edges. -/
theorem pays_wgt {V : List Entry} {x σ : Rat} (x₀ : 0 ≤ x) (σ₀ : 0 ≤ σ) {q : Nat → Rat} (low : ∀ e ∈ steps d r, Memory.share d r V (index d r e) * x * σ ≤ q (index d r e)) :
    ∀ T : List (Point × Point), (∀ e ∈ T, e ∈ steps d r) → 0 ≤ pays d r x V T ∧ pays d r x V T * σ ^ T.length ≤ wgt q (T.map (index d r)) := by
  intro T
  induction T with
  | nil => exact fun _ => ⟨by show (0 : Rat) ≤ 1; decide, by show (1 : Rat) * _ ≤ 1; rw [List.length_nil, Rat.pow_zero, Rat.one_mul]; exact Rat.le_refl⟩
  | cons e T ih =>
    intro all
    obtain ⟨a, b⟩ := ih fun e he => all e (List.mem_cons_of_mem _ he)
    have one := low e (all e List.mem_cons_self)
    have n₀ : 0 ≤ (Memory.share d r V (index d r e) : Rat) * x := Rat.mul_nonneg Rat.natCast_nonneg x₀
    have s₀ : 0 ≤ pays d r x V T * σ ^ T.length := Rat.mul_nonneg a (Rat.pow_nonneg σ₀)
    refine ⟨Rat.mul_nonneg n₀ a, ?_⟩
    show (_ * x * pays d r x V T) * σ ^ (T.length + 1) ≤ q (index d r e) * wgt q (T.map _)
    rw [Rat.pow_succ]
    refine Rat.le_trans (le_of_same ?_) (Rat.le_trans (Rat.mul_le_mul_of_nonneg_right one s₀) (Rat.mul_le_mul_of_nonneg_left b (Rat.le_trans (Rat.mul_nonneg n₀ σ₀) one)))
    grind

/-- **The sets whose curve is alone.**  An error on an edge is at most as likely as `μ q` says, and at least `σ x` times the number of the edge in `V`.  `κ` is how likely it is that there is
no other error close to a curve, `ω` bounds the ways from side to side, and `g` has for each word how likely it is that arcs spoil its curve, in units of `1 / 2 ^ k`. -/
theorem alone_le {B : Store} {fees : List Nat} {ρ j : Nat} (ready : B.Ready W d fees ρ) (checked : B.Checked W d fees ρ) (hρ : 0 < ρ) (odd : d % 2 = 1) (hd : 3 ≤ d)
    (plain : W.Plain d ((d + 1) / 2) j 4) {q : Nat → Rat} (hq : Fees d r q fees (1 / B.mid.den)) (hq' : Fees d r q fees (1 / B.side.den)) (banks : Banks d r q ((B.bank : Rat) / B.side.den))
    {ps : List Rat} (law : Law ps) {μ : Rat} (μ₀ : 0 ≤ μ) (μ₁ : μ ≤ 1) (hps : ∀ i, ps.getD i 0 ≤ μ * q i) {ω : Rat} (ω₀ : 0 ≤ ω) (chains : rsum (Curve.wholes (sides W d r plain.1 odd hd)) (wgt q) ≤ ω)
    {V : List Entry} {x σ : Rat} (x₀ : 0 ≤ x) (σ₀ : 0 ≤ σ) (low : ∀ e ∈ steps d r, Memory.share d r V (index d r e) * x * σ ≤ ps.getD (index d r e) 0) {κ : Rat} (κ₀ : 0 ≤ κ)
    (calm : ∀ {P : Point} {S : List Leg} {X : List Hop} (t : Trail d r 0 P S X) (few : X.length ≤ 1), κ ≤ calmly (fun i => ps.getD i 0) ((t.curve W few odd hd).around (sides W d r plain.1 odd hd) ρ))
    {k : Nat} {g : Spell → Nat} (hg : ∀ s, g s = (B.kit W d).count ((Word.ends d).map (B.kit W d).stat) ((List.range d).map (W.ledge d)) (Word.levels d) k s.1 s.2.1 s.2.2) :
    κ * σ ^ ((d + 1) / 2) * ((1 - μ * ω) * overSets x (tiers d r V 0 d) (fun T => ind (Within W d ((d + 1) / 2) j none 0 T)) -
      μ / ((2 ^ k : Nat) : Rat) * goes d x W ((d + 1) / 2) (good k g) V r d 0 none j 0 (0, 0, 0) - goes d x W ((d + 1) / 2) (bad k g) V r d 0 none j 0 (0, 0, 0)) ≤
      Pr ps fun z => Differs W d r (pick (signs d r) z) := by
  classical
  have h₀ : 0 < (d + 1) / 2 := by omega
  generalize hh : (d + 1) / 2 = h at *
  let E (T : List (Point × Point)) (z : Choice) : Prop := ∃ (P : Point) (S : List Leg) (X : List Hop) (t : Trail d r 0 P S X) (few : X.length ≤ 1),
    Traced W d r h 4 T (t.curve W few odd hd) ∧ (t.curve W few odd hd).Lonely (sides W d r plain.1 odd hd) ρ 4 (W.ledge d) z
  let 𝓣 := (choices d r 0 d).filter fun T => decide (Within W d h j none 0 T)
  have mem : ∀ T ∈ 𝓣, Rising 0 T ∧ (∀ e ∈ T, e ∈ steps d r) ∧ Within W d h j none 0 T := fun T hT => by
    obtain ⟨a, b⟩ := List.mem_filter.1 hT
    obtain ⟨rise, all⟩ := mem_choices d a
    exact ⟨rise, fun e he => (all e he).1, of_decide_eq_true b⟩
  let lose (T : List (Point × Point)) : Rat := μ / ((2 ^ k : Nat) : Rat) * (good k g (spell W (0, 0, 0) none T) : Rat) + (bad k g (spell W (0, 0, 0) none T) : Rat)
  have C₀ : 0 ≤ κ * σ ^ h := Rat.mul_nonneg κ₀ (Rat.pow_nonneg σ₀)
  -- one set
  have one : ∀ T ∈ 𝓣, κ * σ ^ h * (pays d r x V T * (1 - μ * ω - lose T)) ≤ Pr ps (E T) := fun T hT => by
    obtain ⟨rise, all, within⟩ := mem T hT
    obtain ⟨P, S, X, t, few, traced⟩ := traced (r := r) plain odd hd h₀ all rise within
    have len : T.length = h := by obtain ⟨_, _, _, e⟩ := within; omega
    obtain ⟨pays₀, pays_le⟩ := pays_wgt x₀ σ₀ (q := fun i => ps.getD i 0) low T all
    rw [len] at pays_le
    by_cases neg : 1 - μ * ω - lose T ≤ 0
    · refine Rat.le_trans ?_ (Pr_nonneg law _)
      have := Rat.mul_nonneg C₀ (Rat.mul_nonneg pays₀ (show 0 ≤ -(1 - μ * ω - lose T) by grind))
      grind
    have pos : 0 ≤ 1 - μ * ω - lose T := by grind
    have small : g (spell W (0, 0, 0) none T) ≤ 2 ^ k := by
      apply Classical.byContradiction; intro no
      have b : bad k g (spell W (0, 0, 0) none T) = 1 := if_neg no
      have n : good k g (spell W (0, 0, 0) none T) = 0 := if_neg no
      refine neg ?_
      show 1 - μ * ω - (_ * ((good k g _ : Nat) : Rat) + ((bad k g _ : Nat) : Rat)) ≤ 0
      rw [b, n, show ((0 : Nat) : Rat) = 0 from rfl, show ((1 : Nat) : Rat) = 1 from rfl]
      have := Rat.mul_nonneg μ₀ ω₀
      grind
    have same : lose T = μ * ((g (spell W (0, 0, 0) none T) : Rat) / ((2 ^ k : Nat) : Rat)) := by
      show μ / _ * ((good k g _ : Nat) : Rat) + ((bad k g _ : Nat) : Rat) = _
      rw [good, bad, if_pos small, if_pos small, show ((0 : Nat) : Rat) = 0 from rfl, Rat.div_def, Rat.div_def]
      grind
    have main := Store.lonely_store ready checked hq hq' banks t few traced law μ₀ μ₁ hps chains (k := k) (hg _) (hg _ ▸ small)
    rw [traced.errors] at main
    refine Rat.le_trans ?_ (Rat.le_trans main (Pr_mono law fun z hz => ⟨P, S, X, t, few, traced, hz⟩))
    have near := calm t few
    have w₀ : 0 ≤ pays d r x V T * σ ^ h := Rat.mul_nonneg pays₀ (Rat.pow_nonneg σ₀)
    have both : pays d r x V T * σ ^ h * κ ≤ wgt (fun i => ps.getD i 0) (T.map (index d r)) * calmly (fun i => ps.getD i 0) ((t.curve W few odd hd).around (sides W d r plain.1 odd hd) ρ) :=
      Rat.le_trans (Rat.mul_le_mul_of_nonneg_left near w₀) (Rat.mul_le_mul_of_nonneg_right pays_le (Rat.le_trans κ₀ near))
    have e : 1 - μ * (ω + (g (spell W (0, 0, 0) none T) : Rat) / ((2 ^ k : Nat) : Rat)) = 1 - μ * ω - lose T := by rw [same]; grind
    rw [e]
    exact Rat.le_trans (le_of_same (by grind)) (Rat.mul_le_mul_of_nonneg_right both pos)
  -- all sets
  have sum := alone_sum law (𝓣 := 𝓣) ((choices_nodup d 0).filter _) (E := E) (A := fun z => Differs W d r (pick (signs d r) z))
    (fun T _ z ⟨_, _, _, t, few, traced, alone⟩ => lonely_answer plain odd hd hρ traced alone)
    (fun T hT T' hT' z ⟨_, _, _, t, few, traced, alone⟩ ⟨_, _, _, t', few', traced', alone'⟩ => lonely_once plain odd hd hρ traced traced' (mem T hT).2.1 (mem T' hT').2.1 alone alone')
  refine Rat.le_trans ?_ (Rat.le_trans (rsum_le one) sum)
  rw [rsum_mul]
  refine Rat.mul_le_mul_of_nonneg_left (le_of_same ?_) C₀
  unfold goes
  rw [overSets_choices, overSets_choices, overSets_choices, rsum_where, ← rsum_mul, ← rsum_mul, ← rsum_minus, ← rsum_minus]
  refine rsum_congr fun T _ => ?_
  by_cases c : Within W d h j none 0 T
  · rw [if_pos (decide_eq_true c), ind_true c]
    show _ = pays d r x V T * (1 - μ * ω - (_ * ((good k g _ : Nat) : Rat) + ((bad k g _ : Nat) : Rat)))
    grind
  · rw [if_neg (by rw [decide_eq_false c]; decide), ind_false c]
    grind

end LerProof.Memory.Ways
