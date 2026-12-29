import LogicalQ.WeighsFast
/-!
# The weights of the edges, if the rates have many digits

`rounded k w a b` says that `w` is `k·ln((b − a)/a)`, rounded.  If the rates have twelve digits, `a` and `b` have thousands of them, and the series for the logarithm takes
minutes.  Here `a/b` is cut off after `s` binary digits: the logarithm is between those for the two neighbours.
-/
namespace LogicalQ

theorem lnTerms_mono {z y : ℚ} (h : z ≤ y) : ∀ n, lnTerms z n ≤ lnTerms y n
  | 0 => le_rfl
  | n + 1 => add_le_add (lnTerms_mono h n) (div_le_div_of_nonneg_right ((Odd.strictMono_pow ⟨n, rfl⟩).monotone h) (by positivity))

/-- A larger number has a larger logarithm, and so have both ends, if they come from the same power of 2. -/
theorem lnEnds_mono {a b c d : ℕ} (hc : 0 < c) (large : c ≤ d - c) (le : ((d - c : ℕ) : ℚ) / c ≤ ((b - a : ℕ) : ℚ) / a) (same : ((d - c) / c).log2 = ((b - a) / a).log2) :
    (lnEnds c d).1 ≤ (lnEnds a b).1 ∧ (lnEnds c d).2 ≤ (lnEnds a b).2 := by
  have pow : (2 : ℚ) ^ ((d - c) / c).log2 ≤ ((d - c : ℕ) : ℚ) / c := by
    have : 2 ^ ((d - c) / c).log2 ≤ (d - c) / c := Nat.log2_self_le (Nat.div_pos large hc).ne'
    rw [le_div_iff₀ (by exact_mod_cast hc)]
    exact_mod_cast (Nat.mul_le_mul_right c this).trans (Nat.div_mul_le_self _ c)
  unfold lnEnds
  rw [← same]
  generalize ((d - c) / c).log2 = j at pow
  generalize ((d - c : ℕ) : ℚ) / c = x at pow le
  generalize ((b - a : ℕ) : ℚ) / a = y at le
  have two : (0 : ℚ) < 2 ^ j := by positivity
  have z0 : 0 ≤ (x - 2 ^ j) / (x + 2 ^ j) := div_nonneg (by linarith) (by linarith)
  have zy : (x - 2 ^ j) / (x + 2 ^ j) ≤ (y - 2 ^ j) / (y + 2 ^ j) := by
    rw [div_le_div_iff₀ (by linarith) (by linarith)]; nlinarith
  have y1 : (y - 2 ^ j) / (y + 2 ^ j) < 1 := by rw [div_lt_one (by linarith)]; linarith
  simp only
  generalize (x - 2 ^ j) / (x + 2 ^ j) = z at z0 zy
  generalize (y - 2 ^ j) / (y + 2 ^ j) = u at zy y1
  have terms := lnTerms_mono zy 12
  have rest : z ^ 25 / (1 - z ^ 2) ≤ u ^ 25 / (1 - u ^ 2) :=
    div_le_div₀ (pow_nonneg (z0.trans zy) _) (pow_le_pow_left₀ z0 zy _) (by nlinarith) (by nlinarith)
  constructor <;> linarith

/-- `|w − k·ln((b − a)/a)| ≤ 1/2`, from the first `s` binary digits of `a/b` -/
def roundedShort (s k w a b : ℕ) : Bool :=
  let c := a * 2 ^ s / b
  let j := ((b - a) / a).log2
  Nat.blt 0 a && Nat.blt a b && Nat.ble a (b - a) && Nat.blt 0 c && Nat.ble (c + 1) (2 ^ s - (c + 1)) &&
    decide (((2 ^ s - (c + 1)) / (c + 1)).log2 = j) && decide (((2 ^ s - c) / c).log2 = j) &&
    decide (w ≤ k * (lnEnds (c + 1) (2 ^ s)).1 + 1 / 2) && decide (k * (lnEnds c (2 ^ s)).2 ≤ w + 1 / 2)

theorem rounded_short {s k w a b : ℕ} (h : roundedShort s k w a b = true) : rounded k w a b = true := by
  simp only [roundedShort, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨ha, hab⟩, large⟩, hc⟩, half⟩, up⟩, down⟩, low⟩, high⟩ := h
  have hb : 0 < b := ha.trans hab
  have below : a * 2 ^ s / b * b ≤ a * 2 ^ s := Nat.div_mul_le_self _ _
  have above : a * 2 ^ s < (a * 2 ^ s / b + 1) * b := (Nat.div_lt_iff_lt_mul hb).1 (Nat.lt_succ_self _)
  generalize a * 2 ^ s / b = c at *
  generalize 2 ^ s = q at *
  have aq : (0 : ℚ) < a := by exact_mod_cast ha
  have cq : (0 : ℚ) < c := by exact_mod_cast hc
  have below' : (c * b : ℚ) ≤ a * q := by exact_mod_cast below
  have above' : (a * q : ℚ) < (c + 1) * b := by exact_mod_cast above
  have one := lnEnds_mono (a := a) (b := b) (Nat.succ_pos c) half (by
    rw [Nat.cast_sub (by omega : c + 1 ≤ q), Nat.cast_sub hab.le, div_le_div_iff₀ (by positivity) aq]; push_cast; linarith) up
  have two := lnEnds_mono (a := c) (b := q) ha large (by
    rw [Nat.cast_sub (by omega : c ≤ q), Nat.cast_sub hab.le, div_le_div_iff₀ aq cq]; linarith) down.symm
  have k0 : (0 : ℚ) ≤ k := Nat.cast_nonneg k
  simp only [rounded, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, decide_eq_true_eq]
  exact ⟨⟨⟨ha, hab⟩, large⟩, low.trans (by linarith [mul_le_mul_of_nonneg_left one.1 k0]), (mul_le_mul_of_nonneg_left two.2 k0).trans high⟩

namespace Weighs
variable {den k s : ℕ} {M : Noise.Shares}

/-- `sharpIn` with the first `s` binary digits -/
def shortIn (s den k : ℕ) : (d lo : ℕ) → Noise.Shares → List ℕ → Bool
  | 0, lo, M, l => match l with
    | [] => true
    | a :: _ => let x := products den lo M; roundedShort s k a (x.2 - x.1) (2 * x.2)
  | d + 1, lo, M, l => shortIn s den k d lo (only ((2 ^ 2 ^ d - 1) <<< lo) M) (l.take (2 ^ d)) && shortIn s den k d (lo + 2 ^ d) (only ((2 ^ 2 ^ d - 1) <<< (lo + 2 ^ d)) M) (l.drop (2 ^ d))

theorem shortIn_right : ∀ {d lo : ℕ} {M : Noise.Shares} {l : List ℕ}, shortIn s den k d lo M l = true → sharpIn den k d lo M l = true
  | 0, _, _, [], _ => rfl
  | 0, _, _, _ :: _, h => rounded_short h
  | _ + 1, _, _, _, h => by
    rw [shortIn, Bool.and_eq_true] at h
    rw [sharpIn, Bool.and_eq_true]
    exact ⟨shortIn_right h.1, shortIn_right h.2⟩

/-- The edges with the numbers `j·2^d`, …, `(j + 1)·2^d − 1` -/
def shortAt (s den : ℕ) (M : Noise.Shares) (k : ℕ) (l : List ℕ) (d j : ℕ) : Bool :=
  shortIn s den k d (j * 2 ^ d) (only ((2 ^ 2 ^ d - 1) <<< (j * 2 ^ d)) M) ((l.drop (j * 2 ^ d)).take (2 ^ d))

/-- **All weights**, `2^d` edges at a time, from the first `s` binary digits of the probability of each edge -/
theorem sharp_short (s d : ℕ) {l : List ℕ} (h : ∀ j < l.length / 2 ^ d + 1, shortAt s den M k l d j = true) : sharp den M k l = true :=
  sharp_of d fun j hj => shortIn_right (h j hj)
end Weighs

/-- `2^20·ln 999` -/
example : roundedShort 100 1048576 7242257 1 1000 = true := by decide +kernel
/-- Here the logarithm times `2^20` is `8799585.498919`, and 10 binary digits are too few. -/
example : (roundedShort 100 1048576 8799585 212471251 937500000000, roundedShort 10 1048576 8799585 212471251 937500000000) = (true, false) := by decide +kernel
end LogicalQ
