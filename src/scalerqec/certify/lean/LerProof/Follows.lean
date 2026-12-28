import LerProof.SoundSymptoms
/-!
# Weights that follow the noise

A specification of decoders that knows the noise is `MinWeight G D κ` (`Spec.cheapest G κ`) for a graph `G` whose weights
come from the probabilities of the faults.  This file says what "come from" means, without logarithms.

* The *odds* of a symptom with the price `p` are `p / (1 - p)`.
* The weights of `G` *follow* the symptoms `S` to the base `β < 1` if each edge of `G` is a symptom, each symptom is an
  edge, and the weight `w` of an edge with the odds `o` is the nearest whole number to `log o / log β`:
  `β ^ (w + 1/2) ≤ o ≤ β ^ (w - 1/2)`, stated for the squares (`Graph.Follows`).  The resolution of the design study is
  `s = 1 / ln (1 / β)`: for `β = 50 / 51` it is 50.5.
* `followsOk` is the test of this with whole numbers, for the kernel, and `follows_of_ok` says that it is right.
* **The slack of the rounding** (`Graph.Rounded.best`): an explanation `x` of a syndrome that is within `κ` of the least
  weight has almost the greatest odds among all explanations `y`:

      odds y * β ^ (κ + (|x| + |y|) / 2) ≤ odds x      (stated for the squares),

  where the odds of a set of symptoms are the product of their odds, and `|x|` is the number of symptoms in `x`.  For
  symptoms that occur independently with exactly these prices, the probability of the set `x` is `odds x` times the
  probability that nothing occurs, so `x` is a most likely explanation up to the factor `β ^ -(κ + (|x| + |y|) / 2)`.
  With equal weights nothing of this kind holds: the odds of two sets with the same number of symptoms can differ by any
  factor.

The symptoms `S` are those of `circuit_symptoms`: a row for each symptom whose weight is the numerator of its price, the
sum of the probabilities of all faults of the circuit with this symptom, over the denominator `den` of the circuit.
-/
namespace LerProof
open DecoderProof

end LerProof
namespace DecoderProof.Graph
open LerProof

/-- The number of chosen edges. -/
def marks : Graph → Choice → Nat
  | [], _ => 0
  | _ :: G, x => (if x 0 then 1 else 0) + marks G fun i => x (i + 1)

/-- The product of the numbers `o g` of the chosen edges: the odds of the choice, if `o g` are the odds of the edge. -/
def odds (o : Edge → Rat) : Graph → Choice → Rat
  | [], _ => 1
  | g :: G, x => (if x 0 then o g else 1) * odds o G fun i => x (i + 1)

/-- The weight of each edge is the logarithm of its odds `o g` to the base `β`, rounded to the nearest whole number.

Nothing here says where the numbers `o g` come from.  They are the odds of the edges only in the model in which each edge
occurs on its own, independently of the others, with exactly the probability `o g / (1 + o g)`. -/
def Rounded (G : Graph) (o : Edge → Rat) (β : Rat) : Prop :=
  ∀ g ∈ G, β ^ (2 * g.w + 1) ≤ o g ^ 2 ∧ o g ^ 2 * β ≤ β ^ (2 * g.w)

/-- The odds of the symptom in the list `S` that flips what the edge `g` flips, if the weights in `S` are the numerators
of prices with the denominator `den`.  Zero if there is no such symptom. -/
def oddsIn (S : Graph) (den : Nat) (g : Edge) : Rat :=
  match S.find? fun s => s.dets == g.dets && s.obs == g.obs with
  | some s => (s.w : Rat) / ((den - s.w : Nat) : Rat)
  | none => 0

/-- **The weights of `G` follow the noise.**  Each edge of `G` is one of the symptoms `S`, with the logarithm of its odds to
the base `β` as its weight, rounded to the nearest whole number, and each symptom is an edge of `G`.

The odds are `p / (1 - p)` for the price `p` of the symptom.  The price is the sum of the probabilities of the faults with
this symptom, an upper bound for the probability that it occurs (`Symptoms`).  So "most likely explanation" below refers to
the model with independent symptoms that occur with exactly these prices, not to the faults of the circuit: there, faults of
one operation exclude each other, and several faults can have the same symptom. -/
structure Follows (G S : Graph) (den : Nat) (β : Rat) : Prop where
  rounded : G.Rounded (oddsIn S den) β
  all : ∀ s ∈ S, ∃ g ∈ G, g.dets = s.dets ∧ g.obs = s.obs

/-- The edges of `G` are the symptoms `S`, whatever their weights are. -/
def Alike (G S : Graph) : Prop :=
  (∀ g ∈ G, ∃ s ∈ S, s.dets = g.dets ∧ s.obs = g.obs) ∧ ∀ s ∈ S, ∃ g ∈ G, g.dets = s.dets ∧ g.obs = s.obs

end DecoderProof.Graph
namespace LerProof
open DecoderProof

/-! ## The slack of the rounding -/

private theorem pow_add' (r : Rat) (a b : Nat) : r ^ (a + b) = r ^ a * r ^ b := by
  induction b with
  | zero => rw [Nat.add_zero, Rat.pow_zero, Rat.mul_one]
  | succ b ih => rw [← Nat.add_assoc, Rat.pow_succ, Rat.pow_succ, ih, Rat.mul_assoc]

private theorem pow_anti {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {t n : Nat} (h : t ≤ n) : r ^ n ≤ r ^ t := by
  induction h with
  | refl => exact Rat.le_refl
  | @step n _ ih => have := Rat.mul_le_mul_of_nonneg_left h₁ (Rat.pow_nonneg h₀ (n := n)); rw [Rat.pow_succ]; grind

private theorem sq (r : Rat) : r ^ 2 = r * r := by
  rw [show (2 : Nat) = 0 + 1 + 1 from rfl, Rat.pow_succ, Rat.pow_succ, Rat.pow_zero, Rat.one_mul]

end LerProof
namespace DecoderProof.Graph
open LerProof
variable {G : Graph} {o : Edge → Rat} {β : Rat}

/-- A set of edges has at least the odds that its weight and its size allow. -/
private theorem Rounded.ge (hβ : 0 ≤ β) (h : G.Rounded o β) (x : Choice) :
    β ^ (2 * G.weight x + G.marks x) ≤ odds o G x ^ 2 := by
  induction G generalizing x with
  | nil => simp [weight, marks, odds, Rat.pow_zero, sq]
  | cons g G ih =>
    have rest := ih (fun a ha => h a (by simp [ha])) fun i => x (i + 1)
    have here := (h g (by simp)).1
    have pos := Rat.pow_nonneg hβ (n := 2 * weight G (fun i => x (i + 1)) + marks G fun i => x (i + 1))
    have pos' := Rat.pow_nonneg hβ (n := 2 * g.w + 1)
    simp only [weight, marks, odds]
    by_cases c : x 0 = true
    · simp only [c, if_true]
      rw [show 2 * (g.w + weight G fun i => x (i + 1)) + (1 + marks G fun i => x (i + 1))
        = (2 * g.w + 1) + (2 * weight G (fun i => x (i + 1)) + marks G fun i => x (i + 1)) by omega, pow_add']
      have step := Rat.mul_le_mul_of_nonneg_left rest pos'
      have step' := Rat.mul_le_mul_of_nonneg_right here (Rat.le_trans pos rest)
      rw [sq] at here rest ⊢
      rw [sq] at step step'
      grind
    · simp only [c, Bool.false_eq_true, if_false, Nat.zero_add, Rat.one_mul]
      exact rest

/-- A set of edges has at most the odds that its weight and its size allow. -/
private theorem Rounded.le (hβ : 0 ≤ β) (h : G.Rounded o β) (x : Choice) :
    odds o G x ^ 2 * β ^ G.marks x ≤ β ^ (2 * G.weight x) := by
  induction G generalizing x with
  | nil => simp [weight, marks, odds, Rat.pow_zero, sq]
  | cons g G ih =>
    have rest := ih (fun a ha => h a (by simp [ha])) fun i => x (i + 1)
    have here := (h g (by simp)).2
    have sq0 : 0 ≤ o g ^ 2 := Rat.le_trans (Rat.pow_nonneg hβ) (h g (by simp)).1
    simp only [weight, marks, odds]
    by_cases c : x 0 = true
    · simp only [c, if_true]
      have e₁ : β ^ (2 * (g.w + weight G fun i => x (i + 1))) = β ^ (2 * g.w) * β ^ (2 * weight G fun i => x (i + 1)) := by
        rw [show 2 * (g.w + weight G fun i => x (i + 1)) = 2 * g.w + 2 * weight G (fun i => x (i + 1)) by omega, pow_add']
      have e₂ : β ^ (1 + marks G fun i => x (i + 1)) = β ^ (marks G fun i => x (i + 1)) * β := by
        rw [show 1 + marks G (fun i => x (i + 1)) = marks G (fun i => x (i + 1)) + 1 by omega, Rat.pow_succ]
      rw [e₁, e₂]
      have step := Rat.mul_le_mul_of_nonneg_left rest (Rat.mul_nonneg sq0 hβ)
      have step' := Rat.mul_le_mul_of_nonneg_right here (Rat.pow_nonneg hβ (n := 2 * weight G fun i => x (i + 1)))
      rw [sq] at here rest ⊢
      rw [sq] at step step'
      grind
    · simp only [c, Bool.false_eq_true, if_false, Nat.zero_add, Rat.one_mul]
      exact rest

/-- **The slack of the rounding.**  If the weights follow the odds `o` to the base `β`, an explanation `x` that is within `κ`
of the least weight has almost the greatest odds: those of another explanation `y` of the same syndrome are larger by the
factor `β ^ -(κ + (|x| + |y|) / 2)` at most.

"Odds" are products of the numbers `o g`.  They are the likelihood of an explanation, up to a common factor, only if the edges
occur independently with exactly the odds `o g`; the theorem says nothing about the probabilities in a circuit. -/
theorem Rounded.best (h₀ : 0 ≤ β) (h₁ : β ≤ 1) (h : G.Rounded o β) {s κ : Nat} {x : Choice} (hx : G.Best s x κ)
    {y : Choice} (hy : G.syndrome y = s) :
    odds o G y ^ 2 * β ^ (2 * κ + G.marks x + G.marks y) ≤ odds o G x ^ 2 := by
  have lower := h.ge h₀ x
  have upper := h.le h₀ y
  have weight := hx.2 y hy
  have anti : β ^ (2 * G.weight y + (2 * κ + G.marks x)) ≤ β ^ (2 * G.weight x + G.marks x) :=
    pow_anti h₀ h₁ (by omega)
  rw [pow_add'] at anti
  have step := Rat.mul_le_mul_of_nonneg_right upper (Rat.pow_nonneg h₀ (n := 2 * κ + G.marks x))
  rw [show 2 * κ + G.marks x + G.marks y = G.marks y + (2 * κ + G.marks x) by omega, pow_add']
  grind

/-- The same for the weights that follow the symptoms `S`. -/
theorem Follows.best {S : Graph} {den : Nat} (h₀ : 0 ≤ β) (h₁ : β ≤ 1) (h : G.Follows S den β) {s κ : Nat} {x : Choice}
    (hx : G.Best s x κ) {y : Choice} (hy : G.syndrome y = s) :
    odds (oddsIn S den) G y ^ 2 * β ^ (2 * κ + G.marks x + G.marks y) ≤ odds (oddsIn S den) G x ^ 2 :=
  h.rounded.best h₀ h₁ hx hy

end DecoderProof.Graph
namespace LerProof
open DecoderProof
variable {G : Graph} {o : Edge → Rat} {β : Rat}

/-! ## The test for the kernel -/

/-- The weight `w` is the logarithm of the odds `n / (den - n)` to the base `u / v`, rounded to the nearest whole number. -/
def roundedOk (u v den w n : Nat) : Bool :=
  Nat.blt n den && Nat.ble (u ^ (2 * w + 1) * (den - n) ^ 2) (n ^ 2 * v ^ (2 * w + 1))
    && Nat.ble (n ^ 2 * v ^ (2 * w) * u) (u ^ (2 * w) * v * (den - n) ^ 2)

/-- **The test**: the weights of `G` follow the symptoms `S`, to the base `u / v`. -/
def followsOk (u v den : Nat) (S G : Graph) : Bool :=
  Nat.blt 0 u && Nat.blt 0 v
    && G.all (fun g => match S.find? fun s => s.dets == g.dets && s.obs == g.obs with
      | some s => roundedOk u v den g.w s.w
      | none => false)
    && S.all fun s => G.any fun g => g.dets == s.dets && g.obs == s.obs

/-- The test that the edges of `G` are the symptoms `S`. -/
def symptomsOk (S G : Graph) : Bool :=
  (G.all fun g => S.any fun s => s.dets == g.dets && s.obs == g.obs)
    && S.all fun s => G.any fun g => g.dets == s.dets && g.obs == s.obs

/-- If the test succeeds, the edges are the symptoms. -/
theorem alike_of_ok {S G : Graph} (h : symptomsOk S G = true) : G.Alike S := by
  simp only [symptomsOk, Bool.and_eq_true, List.all_eq_true, List.any_eq_true, beq_iff_eq] at h
  exact ⟨fun g hg => let ⟨s, hs, e⟩ := h.1 g hg; ⟨s, hs, e⟩, fun s hs => let ⟨g, hg, e⟩ := h.2 s hs; ⟨g, hg, e⟩⟩

private theorem ratio_pow (a b k : Nat) : ((a : Rat) / b) ^ k = (a : Rat) ^ k / (b : Rat) ^ k := by
  induction k with
  | zero => simp only [Rat.pow_zero]; grind
  | succ k ih => simp only [Rat.pow_succ, Rat.div_def, Rat.inv_mul_rev]; grind

/-- Fractions of positive numbers are compared by cross multiplication. -/
private theorem div_le_div {a b c d : Rat} (hb : 0 < b) (hd : 0 < d) (h : a * d ≤ c * b) : a / b ≤ c / d := by
  refine Rat.le_of_mul_le_mul_right (c := b * d) ?_ (Rat.mul_pos hb hd)
  have e₁ : a / b * (b * d) = a * d := by
    rw [Rat.div_def]; have := Rat.inv_mul_cancel b (Rat.ne_of_gt hb); grind
  have e₂ : c / d * (b * d) = c * b := by
    rw [Rat.div_def]; have := Rat.inv_mul_cancel d (Rat.ne_of_gt hd); grind
  rw [e₁, e₂]; exact h

private theorem rounded_sound {u v den w n : Nat} (hu : 0 < u) (hv : 0 < v) (h : roundedOk u v den w n = true) :
    ((u : Rat) / v) ^ (2 * w + 1) ≤ ((n : Rat) / ((den - n : Nat) : Rat)) ^ 2
      ∧ ((n : Rat) / ((den - n : Nat) : Rat)) ^ 2 * ((u : Rat) / v) ≤ ((u : Rat) / v) ^ (2 * w) := by
  simp only [roundedOk, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq] at h
  obtain ⟨⟨lt, lower⟩, upper⟩ := h
  have hm : 0 < den - n := by omega
  generalize den - n = m at *
  have u0 : (0 : Rat) < u := Rat.natCast_pos.2 hu
  have v0 : (0 : Rat) < v := Rat.natCast_pos.2 hv
  have m0 : (0 : Rat) < m := Rat.natCast_pos.2 hm
  have lower := Rat.natCast_le_natCast.2 lower
  have upper := Rat.natCast_le_natCast.2 upper
  simp only [Rat.natCast_mul, Rat.natCast_pow] at lower upper
  rw [ratio_pow, ratio_pow, ratio_pow]
  constructor
  · exact div_le_div (Rat.pow_pos v0) (Rat.pow_pos m0) lower
  · have : (n : Rat) ^ 2 / (m : Rat) ^ 2 * ((u : Rat) / v) = ((n : Rat) ^ 2 * u) / ((m : Rat) ^ 2 * v) := by
      simp only [Rat.div_def, Rat.inv_mul_rev]; grind
    rw [this]
    refine div_le_div (Rat.mul_pos (Rat.pow_pos m0) v0) (Rat.pow_pos v0) ?_
    grind

/-- **If the test succeeds, the weights follow the noise.** -/
theorem follows_of_ok {u v den : Nat} {S G : Graph} (h : followsOk u v den S G = true) :
    G.Follows S den ((u : Rat) / v) := by
  simp only [followsOk, Bool.and_eq_true, Nat.blt_eq, List.all_eq_true, List.any_eq_true, beq_iff_eq] at h
  obtain ⟨⟨⟨hu, hv⟩, edges⟩, all⟩ := h
  refine ⟨fun g hg => ?_, fun s hs => ?_⟩
  · have := edges g hg
    unfold Graph.oddsIn
    split at this
    · exact rounded_sound hu hv this
    · cases this
  · obtain ⟨g, hg, e⟩ := all s hs
    exact ⟨g, hg, e⟩

end LerProof
