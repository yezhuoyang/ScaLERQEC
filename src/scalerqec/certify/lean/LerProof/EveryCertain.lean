import LerProof.EveryTally
/-!
# One curve from below for `matching`

The kernel counts the sets of `EverySure` for two memories, with `s` and with `s + 1` rounds.  By `grows_on` this is enough for every number of rounds `r > s`:

    ℙ[ c = ⊥ ∨ c ≠ L(T) ]  ≥  calm(p, r) · p ^ h · (u (r + 1) - v),    h = (d + 1) / 2,    for every `p ≤ 1 / 4`.

`u p ^ h` is what one more layer adds: the sets with `h` errors for which every lightest `C` has `L(C) ≠ L(T)`.  `v` is what is missing at the two ends in time.
`calm` is how likely it is that nothing else happens.
-/
namespace LerProof
open DecoderProof
namespace Memory.Ways

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

variable {W : Weights} {d : Nat}

theorem seen_later (t n : Nat) (V : List Entry) : seenCount d n (V.map (Entry.later t)) = seenCount d n V := by
  rw [seenCount, List.countP_map]
  refine congrArg (List.countP · V) (funext fun e => ?_)
  obtain ⟨n, _ | e⟩ := e <;> rfl

theorem seen_append (n : Nat) (A B : List Entry) : seenCount d n (A ++ B) = seenCount d n A + seenCount d n B := List.countP_append ..

theorem seen_layers (n r : Nat) : ∀ t, seenCount d n (flipsFrom d t r) = (r + 1) * seenCount d n (dataFlips d 0) + r * seenCount d n (roundFlips d 0) := by
  have data (t : Nat) : seenCount d n (dataFlips d t) = seenCount d n (dataFlips d 0) := by rw [← Nat.zero_add t, dataFlips_later, seen_later]
  have round (t : Nat) : seenCount d n (roundFlips d t) = seenCount d n (roundFlips d 0) := by rw [← Nat.zero_add t, roundFlips_later, seen_later]
  induction r with
  | zero => intro t; rw [flipsFrom, data]; omega
  | succ r ih => intro t; rw [flipsFrom, seen_append, seen_append, data, round, ih]; grind

/-- **How likely it is at least that nothing else happens** in `r` rounds.  The flips have the probability `4 p / 15` or `10 p / 15`, and the first three factors are for
the flips of a gate, which are not quite independent, for the preparation and the measurement of the checks `Z`, and for the first and the last layer. -/
def calm (d r : Nat) (p : Rat) : Rat := (1 - (8 * p / 15) ^ 2) ^ (4 * d * (d - 1) * r) * (1 - p) ^ ((d ^ 2 - 1) * r) * (1 - 2 * p / 5) ^ (2 * d ^ 2) *
  ((1 - 4 * p / 15) ^ ((d - 1) * (11 * d - 1) * r) * (1 - 2 * p / 3) ^ ((d ^ 2 + 6 * d - 2) * r + d ^ 2))

variable (W d) in
/-- **What the kernel computes** for the lower end: the sets with `h` errors that cost at most `j`, for `s + 1` and for `s` rounds. -/
noncomputable def Meets (s j : Nat) (u v : Rat) : Bool :=
  decide (W.Good ∧ 2 * W.top < 4294967296 ∧ j + W.stages d 0 d < W.height d d + (d + 1) / 2 * max (W.side + W.side) (W.steep + W.level)) &&
  decide (gateCount d ≤ 4 * d * (d - 1) ∧ 2 * (checksZ d).length ≤ d ^ 2 - 1 ∧ (datas d).length ≤ d ^ 2) &&
  decide (seenCount d 4 (dataFlips d 0) = 0 ∧ seenCount d 4 (firstRound d) ≤ (d - 1) * (11 * d - 1) ∧ seenCount d 10 (dataFlips d 0) ≤ d ^ 2 ∧
    d ^ 2 + seenCount d 10 (firstRound d) ≤ d ^ 2 + 6 * d - 2) &&
  certain W d (s + 1) j ((d + 1) / 2) fun S' => certain W d s j ((d + 1) / 2) fun S =>
    decide (u * 15 ^ ((d + 1) / 2) + S ≤ S' ∧ (u * (s + 2) - v) * 15 ^ ((d + 1) / 2) ≤ S')

private theorem product_le {a b c e : Rat} (h : a ≤ b) (h' : c ≤ e) (c₀ : 0 ≤ c) (b₀ : 0 ≤ b) : a * c ≤ b * e :=
  Rat.le_trans (Rat.mul_le_mul_of_nonneg_right h c₀) (Rat.mul_le_mul_of_nonneg_left h' b₀)

private theorem factors {p : Rat} (p₀ : 0 ≤ p) (p₁ : 4 * p ≤ 1) : (0 ≤ 1 - (8 * p / 15) ^ 2 ∧ 1 - (8 * p / 15) ^ 2 ≤ 1) ∧ (0 ≤ 1 - p ∧ 1 - p ≤ 1) ∧ (0 ≤ 1 - 2 * p / 5 ∧ 1 - 2 * p / 5 ≤ 1) ∧
    (0 ≤ 1 - 4 * p / 15 ∧ 1 - 4 * p / 15 ≤ 1) ∧ 0 ≤ 1 - 2 * p / 3 ∧ 1 - 2 * p / 3 ≤ 1 := by
  have a : (8 * p / 15) ^ 2 ≤ 1 := by
    have := Rat.mul_le_mul_of_nonneg_left p₁ p₀
    rw [Rat.pow_succ, Rat.pow_succ, Rat.pow_zero]; grind
  have b : 0 ≤ (8 * p / 15) ^ 2 := Rat.pow_nonneg (by grind)
  exact ⟨⟨by grind, by grind⟩, ⟨by grind, by grind⟩, ⟨by grind, by grind⟩, ⟨by grind, by grind⟩, by grind, by grind⟩

theorem calm_nonneg {r : Nat} {p : Rat} (p₀ : 0 ≤ p) (p₁ : 4 * p ≤ 1) : 0 ≤ calm d r p := by
  obtain ⟨a, b, c, e, f⟩ := factors p₀ p₁
  exact Rat.mul_nonneg (Rat.mul_nonneg (Rat.mul_nonneg (Rat.pow_nonneg a.1) (Rat.pow_nonneg b.1)) (Rat.pow_nonneg c.1)) (Rat.mul_nonneg (Rat.pow_nonneg e.1) (Rat.pow_nonneg f.1))

theorem calm_still {r : Nat} {p : Rat} (p₀ : 0 ≤ p) (p₁ : 4 * p ≤ 1) (gates : gateCount d ≤ 4 * d * (d - 1)) (checks : 2 * (checksZ d).length ≤ d ^ 2 - 1)
    (datas : (datas d).length ≤ d ^ 2) (four : seenCount d 4 (dataFlips d 0) = 0) (fourth : seenCount d 4 (roundFlips d 0) ≤ (d - 1) * (11 * d - 1))
    (ten : seenCount d 10 (dataFlips d 0) ≤ d ^ 2) (tenth : d ^ 2 + seenCount d 10 (roundFlips d 0) ≤ d ^ 2 + 6 * d - 2) : calm d r p ≤ still d r p := by
  obtain ⟨a, b, c, e, f⟩ := factors p₀ p₁
  have h₁ := pow_split a.1 a.2 (Nat.mul_le_mul_right r gates)
  have h₂ := pow_split b.1 b.2 (Nat.mul_le_mul_right r checks)
  have h₃ := pow_split c.1 c.2 (Nat.mul_le_mul_left 2 datas)
  have h₄ := pow_split e.1 e.2 (show seenCount d 4 (flipsFrom d 0 r) ≤ (d - 1) * (11 * d - 1) * r by
    rw [seen_layers, four, Nat.mul_zero, Nat.zero_add, Nat.mul_comm]; exact Nat.mul_le_mul_right r fourth)
  have h₅ := pow_split f.1 f.2 (show seenCount d 10 (flipsFrom d 0 r) ≤ (d ^ 2 + 6 * d - 2) * r + d ^ 2 by
    rw [seen_layers, Nat.succ_mul]
    have h := Nat.mul_le_mul_left r tenth
    have := Nat.mul_le_mul_left r ten
    rw [Nat.mul_add, Nat.mul_comm r (d ^ 2 + 6 * d - 2)] at h
    omega)
  have n₁ {q : Rat} (h : 0 ≤ q) (n : Nat) : 0 ≤ q ^ n := Rat.pow_nonneg h
  unfold calm still
  exact product_le (product_le (product_le h₁ h₂ (n₁ b.1 _) (n₁ a.1 _)) h₃ (n₁ c.1 _) (Rat.mul_nonneg (n₁ a.1 _) (n₁ b.1 _)))
    (product_le h₄ h₅ (n₁ f.1 _) (n₁ e.1 _)) (Rat.mul_nonneg (n₁ e.1 _) (n₁ f.1 _)) (Rat.mul_nonneg (Rat.mul_nonneg (n₁ a.1 _) (n₁ b.1 _)) (n₁ c.1 _))

end Memory.Ways

/-- **The weights 3 and 2**: 3 for each step to another level, also at a side, and 2 for all others.  With them the sets of `d / 2` errors, rounded up, that `matching`
does not find are known exactly: both ends of the logical error rate have the same first coefficient. -/
def Memory.balanced : Memory.Weights where
  mid := [3, 3, 3, 3, 2, 2]
  side := 3
  level := 3
  time := 2
  main := [(1, 0), (1, -2), (-1, -2), (-3, 0), (-3, 2), (-1, 2)]
  flat := [(3, -2), (1, 2)]

open Memory Memory.Ways

/-- From an end for `p` to one for `a` and `b`. -/
theorem quarter {a b : Nat} {p₀ : Rat} (pos : 0 < b) (low : (a : Rat) / b ≤ p₀) (most : 4 * p₀ ≤ 1) : 4 * a ≤ b := by
  have b₀ : (0 : Rat) < b := by exact_mod_cast pos
  have := Rat.mul_le_mul_of_nonneg_right (show 4 * ((a : Rat) / b) ≤ 1 by grind) (Rat.le_of_lt b₀)
  rw [Rat.div_def, Rat.one_mul, Rat.mul_assoc, Rat.mul_assoc, Rat.inv_mul_cancel _ (Rat.ne_of_gt b₀), Rat.mul_one] at this
  exact_mod_cast this

theorem Memory.Ways.Meets.good {W : Weights} {d s j : Nat} {u v : Rat} (H : Meets W d s j u v = true) :
    W.Good ∧ 2 * W.top < 4294967296 ∧ j + W.stages d 0 d < W.height d d + (d + 1) / 2 * max (W.side + W.side) (W.steep + W.level) := by
  rw [Meets, Bool.and_eq_true, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_eq] at H
  exact H.1.1.1

/-- **Two counts are enough for every number of rounds.** -/
theorem Memory.Ways.Meets.sum {W : Weights} {d s j r a b : Nat} {u v : Rat} (H : Meets W d s j u v = true) (hd : 3 ≤ d) (hr : s + 1 ≤ r) (pos : 0 < b) (small : 4 * a ≤ b) :
    calm d r (a / b) * ((a / b) ^ ((d + 1) / 2) * (u * (r + 1) - v)) ≤ still d r (a / b) * among d (a / b / 15) (fun T => ind (Within W d ((d + 1) / 2) j none 0 T)) r := by
  rw [Meets, Bool.and_eq_true, Bool.and_eq_true, Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq, decide_eq_true_eq, certain_eq (by omega), certain_eq (by omega),
    decide_eq_true_eq, firstRound_eq] at H
  obtain ⟨⟨⟨-, gates, checks, datas⟩, four, fourth, ten, tenth⟩, more, first⟩ := H
  generalize (d + 1) / 2 = h at *
  have p₀ : 0 ≤ (a : Rat) / b := ratio_nonneg a b
  have p₁ : 4 * ((a : Rat) / b) ≤ 1 := by
    have b₀ : (0 : Rat) < b := by exact_mod_cast pos
    have h : (4 * a : Rat) ≤ b := by exact_mod_cast small
    have := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.inv_pos.2 b₀))
    rw [Rat.mul_inv_cancel _ (Rat.ne_of_gt b₀)] at this
    rw [Rat.div_def]; grind
  generalize (a : Rat) / b = p at *
  have x₀ : 0 ≤ p / 15 := by rw [Rat.div_def]; exact Rat.mul_nonneg p₀ (by decide +kernel)
  -- all sets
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
  have sum : p ^ h * (u * (r + 1) - v) ≤ among d (p / 15) (fun T => ind (Within W d h j none 0 T)) r := by
    refine Rat.le_trans ?_ sets
    have n₀ : (0 : Rat) ≤ (r - (s + 1) : Nat) := Rat.natCast_nonneg
    have a := Rat.mul_le_mul_of_nonneg_left first P₀
    have b := Rat.mul_le_mul_of_nonneg_left (Rat.mul_le_mul_of_nonneg_left more P₀) n₀
    rw [rounds] at b ⊢
    rw [← fifteen]
    grind
  exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_left sum (calm_nonneg p₀ p₁))
    (Rat.mul_le_mul_of_nonneg_right (calm_still p₀ p₁ gates checks datas four fourth ten tenth) (overSets_nonneg x₀ _ fun _ => ind_nonneg _))

/-- **A memory of the rotated surface code with the noise SD6, decoded by `matching` with the weights `W`: one curve from below.**  For every number of rounds
`r ≥ s + 1` that fits into the memory of the program and every `p = a / b ≤ 1 / 4`, the answer is `⊥` or another value than the flip of `Z̄` with probability at least
`calm(p, r) · p ^ h · (u (r + 1) - v)` with `h = (d + 1) / 2`. -/
theorem memory_meets {W : Weights} {d s j : Nat} {u v : Rat} (H : Meets W d s j u v = true) (r a b long : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d)
    (hr : s + 1 ≤ r) (pos : 0 < b) (small : 4 * a ≤ b) (fits : 39 * (r + 1) * (d * (d + 1)) + 3 * ((r + 1) * (d ^ 2 - 1)) + long + 11 < 2 ^ 30)
    (propose : Nat → List Nat) :
    Derives (matching (heavy W d r).graph (net d r).n long propose) ((memory d r a b).withNoise (memory_proper odd (by omega) (by omega) pos (by omega)))
      ((memory d r a b).withNoise (memory_proper odd (by omega) (by omega) pos (by omega))).noneOrOther .ge
      (calm d r (a / b) * ((a / b) ^ ((d + 1) / 2) * (u * (r + 1) - v))) :=
  .lower (s := .ge) (by nofun) (fun _ _ => id) (memory_sure (Meets.good H).1 (Meets.good H).2.1 odd hd (Nat.le_trans (Nat.le_add_left 1 s) hr) pos small fits propose fun _ => within_sure (Meets.good H).2.2)
    (Meets.sum H hd hr pos small)

end LerProof
