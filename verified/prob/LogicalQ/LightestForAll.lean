import LogicalQ.FewErrors
/-!
# Lightest sets of edges for all `p` at once

An edge with the probability `P` weighs `ln((1 − P)/P)`.  If its errors have the numbers `K` together, and each error happens with its number times `u`, then `P` is close to `K·u`, and the edge weighs
about `ln(1/u) − ln K`.  So with less noise every edge gets heavier by the same amount, and

* a set with fewer edges than another one gets lighter compared with it;
* two sets with the same number of edges keep their difference, almost.

So a comparison at the largest `u₀` is one for all `u ≤ u₀`, if the lighter set does not have more edges (`only`).  Two whole numbers for each edge stand for its weight at
`u₀`: `low/s ≤ ln((1 − P)/P) − ln(u₀/u) ≤ high/s` for all `u ≤ u₀` (`priced`).
-/
set_option linter.dupNamespace false
namespace LogicalQ.Few
open DecoderProof LerProof LerProof.Syndromes

/-! ## The edges on the side of the observable -/

/-- An edge with both numbers for its weight -/
abbrev Row := Edge × ℕ × ℕ

variable {sel : List ℕ}

/-- What an edge flips, of the detectors that count and of the observable. -/
noncomputable def bitsOf (sel : List ℕ) (g : Edge) : ℕ := look sel g.dets g.obs

/-- The edges that flip something of it, with numbers for their weights. -/
noncomputable def side (sel : List ℕ) (f : ℕ × ℕ → ℕ) : List Row → Kind
  | [] => []
  | r :: R => if bitsOf sel r.1 = 0 then side sel f R else (f r.2, bitsOf sel r.1) :: side sel f R

/-- No edge has detectors on both sides, and an observable is one bit. -/
noncomputable def sided (sel : List ℕ) (R : List Row) : Bool := R.all fun r => Nat.blt r.1.obs 2 && (Nat.beq (Nat.land r.1.dets (scope sel)) r.1.dets || Nat.beq (look sel r.1.dets r.1.obs) 0)

/-- The numbers bound the weights `ω`, where `a` is what all edges have in addition. -/
def Bounds (sel : List ℕ) (a s : ℝ) : List Row → (ℕ → ℝ) → Prop
  | [], _ => True
  | r :: R, ω => (bitsOf sel r.1 ≠ 0 → a + r.2.1 / s ≤ ω 0 ∧ ω 0 ≤ a + r.2.2 / s) ∧ Bounds sel a s R fun i => ω (i + 1)

/-- What a choice of edges weighs. -/
noncomputable def total : List Row → (ℕ → ℝ) → Choice → ℝ
  | [], _, _ => 0
  | _ :: R, ω, x => (if x 0 then ω 0 else 0) + total R (fun i => ω (i + 1)) fun i => x (i + 1)

theorem glance_cons (g : Edge) (G : Graph) (x : Choice) : glance sel (g :: G) x = (if x 0 then bitsOf sel g else 0) ^^^ glance sel G fun i => x (i + 1) := by
  unfold glance bitsOf
  rw [Graph.syndrome, Graph.observables, look_xor]
  split <;> first | rfl | rw [look_zero]

theorem xor_swap (a b c d : ℕ) : a ^^^ b ^^^ (c ^^^ d) = a ^^^ c ^^^ (b ^^^ d) := by
  rw [Nat.xor_assoc, Nat.xor_assoc, ← Nat.xor_assoc b, Nat.xor_comm b c, Nat.xor_assoc]

/-- For the search from above: the higher number, and one more edge. -/
def counted (x : ℕ × ℕ) : ℕ := 256 * x.2 + 1

/-- **A choice of edges in two parts**: those that count for the observable, and the others.  The first part weighs at least what its numbers say.  And it can be replaced by any other set of
such edges, which weighs at most what its numbers say. -/
theorem parts {a s : ℝ} (hs : 0 < s) : ∀ {R : List Row} {ω : ℕ → ℝ}, sided sel R = true → Bounds sel a s R ω → ∀ x : Choice, ∃ (m w : ℕ) (one rest : ℝ),
    Sub (side sel (fun _ => 1) R) (glance sel (R.map (·.1)) x) m ∧ Sub (side sel (·.1) R) (glance sel (R.map (·.1)) x) w ∧ total R ω x = one + rest ∧ m * a + w / s ≤ one ∧
    ∀ v c, Sub (side sel counted R) v c → ∃ (y : Choice) (n W : ℕ), c = 256 * W + n ∧ n ≤ R.length ∧
      (Graph.syndrome (R.map (·.1)) y ^^^ Graph.syndrome (R.map (·.1)) x) &&& scope sel = Graph.syndrome (R.map (·.1)) y ^^^ Graph.syndrome (R.map (·.1)) x ∧
      glance sel (R.map (·.1)) y = v ∧ total R ω y ≤ n * a + W / s + rest
  | [], _, _, _, x => by
    have zero (x : Choice) : glance sel ([] : Graph) x = 0 := look_zero
    refine ⟨0, 0, 0, 0, ?_, ?_, by simp [total], by simp, fun v c h => ?_⟩
    · show Sub [] (glance sel [] x) 0; rw [zero]; exact .nil
    · show Sub [] (glance sel [] x) 0; rw [zero]; exact .nil
    · cases h; exact ⟨x, 0, 0, rfl, le_rfl, by simp [Graph.syndrome], zero x, by simp [total]⟩
  | r :: R, ω, ok, bounds, x => by
    rw [sided, List.all_cons, Bool.and_eq_true] at ok
    obtain ⟨here, ok⟩ := ok
    obtain ⟨b, bounds⟩ := bounds
    simp only [Bool.and_eq_true, Bool.or_eq_true] at here
    obtain ⟨m, w, one, rest, few, low, sum, least, swap⟩ := parts hs ok bounds fun i => x (i + 1)
    have shift (b : Bool) (y : Choice) : (fun i => cons b y (i + 1)) = y := rfl
    -- the syndromes of the two choices
    have inner {b : Bool} {y : Choice} (h : (if b then r.1.dets else 0) ^^^ (if x 0 then r.1.dets else 0) = (if b != x 0 then r.1.dets else 0)) (h' : b = x 0 ∨ r.1.dets &&& scope sel = r.1.dets)
        (is : (Graph.syndrome (R.map (·.1)) y ^^^ Graph.syndrome (R.map (·.1)) fun i => x (i + 1)) &&& scope sel = Graph.syndrome (R.map (·.1)) y ^^^ Graph.syndrome (R.map (·.1)) fun i => x (i + 1)) :
        (Graph.syndrome (r.1 :: R.map (·.1)) (cons b y) ^^^ Graph.syndrome (r.1 :: R.map (·.1)) x) &&& scope sel = Graph.syndrome (r.1 :: R.map (·.1)) (cons b y) ^^^ Graph.syndrome (r.1 :: R.map (·.1)) x := by
      have e : Graph.syndrome (r.1 :: R.map (·.1)) (cons b y) ^^^ Graph.syndrome (r.1 :: R.map (·.1)) x =
          (if b != x 0 then r.1.dets else 0) ^^^ (Graph.syndrome (R.map (·.1)) y ^^^ Graph.syndrome (R.map (·.1)) fun i => x (i + 1)) := by
        rw [← h, xor_swap]; rfl
      rw [e, Nat.and_xor_distrib_right, is]
      congr 1
      rcases h' with rfl | h'
      · simp
      · split <;> [exact h'; exact Nat.zero_and _]
    have flips (b : Bool) : (if b then r.1.dets else 0) ^^^ (if x 0 then r.1.dets else 0) = (if b != x 0 then r.1.dets else 0) := by
      cases b <;> cases x 0 <;> simp
    simp only [List.map_cons, glance_cons, side, total]
    by_cases z : bitsOf sel r.1 = 0
    · -- this edge does not count
      simp only [if_pos z]
      have e : (if x 0 = true then bitsOf sel r.1 else 0) = 0 := by rw [z, ite_self]
      rw [e, Nat.zero_xor]
      refine ⟨m, w, one, (if x 0 = true then ω 0 else 0) + rest, few, low, by rw [sum]; ring, least, fun v c h => ?_⟩
      obtain ⟨y, n, W, hc, hn, is, look, le⟩ := swap v c h
      refine ⟨cons (x 0) y, n, W, hc, by rw [List.length_cons]; omega, inner (flips _) (.inl rfl) is, ?_, ?_⟩
      · rw [z, ite_self, Nat.zero_xor]; exact look
      · show (if x 0 = true then ω 0 else 0) + total R (fun i => ω (i + 1)) y ≤ _; linarith
    · -- this edge counts
      simp only [if_neg z]
      obtain ⟨b₁, b₂⟩ := b z
      have dets : r.1.dets &&& scope sel = r.1.dets := by
        rcases here.2 with h | h
        · exact Nat.eq_of_beq_eq_true h
        · exact absurd (Nat.eq_of_beq_eq_true h) z
      have other : ∀ v c, Sub ((counted r.2, bitsOf sel r.1) :: side sel counted R) v c → ∃ (y : Choice) (n W : ℕ), c = 256 * W + n ∧ n ≤ (r :: R).length ∧
          (Graph.syndrome (r.1 :: R.map (·.1)) y ^^^ Graph.syndrome (r.1 :: R.map (·.1)) x) &&& scope sel = Graph.syndrome (r.1 :: R.map (·.1)) y ^^^ Graph.syndrome (r.1 :: R.map (·.1)) x ∧
          ((if y 0 = true then bitsOf sel r.1 else 0) ^^^ glance sel (R.map (·.1)) fun i => y (i + 1)) = v ∧
          ((if y 0 = true then ω 0 else 0) + total R (fun i => ω (i + 1)) fun i => y (i + 1)) ≤ n * a + W / s + rest := by
        intro v c h
        cases h with
        | skip h =>
          obtain ⟨y, n, W, hc, hn, is, look, le⟩ := swap _ _ h
          refine ⟨cons false y, n, W, hc, by rw [List.length_cons]; omega, inner (flips _) (.inr dets) is, ?_, ?_⟩
          · show (if false = true then _ else 0) ^^^ glance sel (R.map (·.1)) y = _; simpa using look
          · show (if false = true then ω 0 else 0) + total R (fun i => ω (i + 1)) y ≤ _; simpa using le
        | take h =>
          obtain ⟨y, n, W, hc, hn, is, look, le⟩ := swap _ _ h
          refine ⟨cons true y, n + 1, W + r.2.2, by rw [hc]; simp only [counted]; ring, by rw [List.length_cons]; omega, inner (flips _) (.inr dets) is, ?_, ?_⟩
          · show (if true = true then bitsOf sel r.1 else 0) ^^^ glance sel (R.map (·.1)) y = _
            rw [if_pos rfl, look, Nat.xor_comm]
          · show (if true = true then ω 0 else 0) + total R (fun i => ω (i + 1)) y ≤ _
            rw [if_pos rfl]; push_cast; rw [add_div]; linarith
      by_cases h : x 0 = true
      · simp only [if_pos h]
        refine ⟨m + 1, w + r.2.1, ω 0 + one, rest, ?_, ?_, by rw [sum]; ring, ?_, other⟩
        · rw [Nat.xor_comm]; exact few.take
        · rw [Nat.xor_comm]; exact low.take
        · push_cast; rw [add_div]; linarith
      · simp only [if_neg h, Nat.zero_xor, zero_add]
        exact ⟨m, w, one, rest, few.skip, low.skip, sum, least, other⟩

/-- **A set `y` that is lighter at `u₀` than every set with the other value of the observable, and has no more edges than any of them, is lighter for all `u ≤ u₀`.**  Then every set that is
at most `δ` heavier than a lightest one gives the value of `y`. -/
theorem only {a s δ : ℝ} (hs : 0 < s) (ha : 0 ≤ a) {R : List Row} {ω : ℕ → ℝ} (ok : sided sel R = true) (bounds : Bounds sel a s R ω) (short : R.length < 256) {κ : ℕ} (room : δ * s ≤ κ)
    {v c : ℕ} (found : Sub (side sel counted R) v c) (heavier : ∀ w, Sub (side sel (·.1) R) (v ^^^ 1) w → c / 256 + κ < w) (more : ∀ m, Sub (side sel (fun _ => 1) R) (v ^^^ 1) m → c % 256 ≤ m)
    {x : Choice} (close : ∀ y, Graph.syndrome (R.map (·.1)) y = Graph.syndrome (R.map (·.1)) x → total R ω x ≤ total R ω y + δ) (half : glance sel (R.map (·.1)) x / 2 = v / 2) :
    glance sel (R.map (·.1)) x = v := by
  by_contra ne
  obtain ⟨m, w, one, rest, few, low, sum, least, swap⟩ := parts hs ok bounds x
  rw [flip_of half ne] at few low
  obtain ⟨y, n, W, rfl, hn, inner, look, le⟩ := swap v c found
  have h1 : (256 * W + n) / 256 = W := by omega
  have h2 : (256 * W + n) % 256 = n := by omega
  have h3 := heavier w low
  have h4 := more m few
  rw [h1] at h3; rw [h2] at h4
  have h5 := close y (same_of_look inner (by show glance sel _ y / 2 = glance sel _ x / 2; rw [look, half]))
  have h6 : (n : ℝ) * a ≤ m * a := mul_le_mul_of_nonneg_right (by exact_mod_cast h4) ha
  have h7 : δ ≤ κ / s := by rwa [le_div_iff₀ hs]
  have h8 : ((W : ℝ) + κ) / s < w / s := div_lt_div_of_pos_right (by exact_mod_cast h3) hs
  rw [add_div] at h8
  linarith

/-! ## The weight of an edge for every `u` -/

/-- `K·u·(1 − K·u) ≤ P ≤ K·u`, where `P` is the probability of an odd number of errors, and `K` the sum of their numbers. -/
theorem odd_between : ∀ {l : List ℝ}, (∀ q ∈ l, 0 ≤ q ∧ 2 * q ≤ 1) → 1 - 2 * l.sum ≤ (l.map fun q => 1 - 2 * q).prod ∧ (l.map fun q => 1 - 2 * q).prod ≤ 1 - 2 * (l.sum * (1 - l.sum)) ∧ 0 ≤ l.sum ∧
    0 ≤ (l.map fun q => 1 - 2 * q).prod ∧ (l.map fun q => 1 - 2 * q).prod ≤ 1
  | [], _ => by simp
  | q :: l, h => by
    obtain ⟨h1, h2, h3, h4, h5⟩ := odd_between fun q hq => h q (.tail _ hq)
    obtain ⟨q0, q1⟩ := h q (.head _)
    simp only [List.map_cons, List.prod_cons, List.sum_cons]
    refine ⟨?_, ?_, by linarith, mul_nonneg (by linarith) h4, mul_le_one₀ (by linarith) h4 h5⟩
    · nlinarith
    · have : (1 - 2 * q) * (l.map fun q => 1 - 2 * q).prod ≤ (1 - 2 * q) * (1 - 2 * (l.sum * (1 - l.sum))) := mul_le_mul_of_nonneg_left h2 (by linarith)
      nlinarith [mul_nonneg q0 h3, mul_nonneg q0 (mul_nonneg h3 h3), sq_nonneg q]

/-- The two numbers of an edge for the noise `n/d`: `(K·n)^S·2^low ≤ (d − K·n)^S` and `(d²)^S ≤ (K·n·(d − K·n))^S·2^high`.  So the unit is `S` for each factor of two. -/
def pricedRow (S n d K low high : ℕ) : Bool :=
  Nat.blt 0 (K * n) && Nat.blt (2 * (K * n)) d && Nat.ble ((K * n) ^ S * 2 ^ low) ((d - K * n) ^ S) && Nat.ble ((d * d) ^ S) ((K * n * (d - K * n)) ^ S * 2 ^ high)

theorem log_pow_le {x y : ℝ} {S k : ℕ} (hS : 0 < S) (hx : 0 < x) (h : x ^ S * 2 ^ k ≤ y ^ S) (hy : 0 < y) : k / (S / Real.log 2) ≤ Real.log (y / x) := by
  have h2 : 0 < Real.log 2 := Real.log_pos one_lt_two
  have := Real.log_le_log (by positivity) h
  rw [Real.log_mul (by positivity) (by positivity), Real.log_pow, Real.log_pow, Real.log_pow] at this
  have S0 : (0 : ℝ) < S := by exact_mod_cast hS
  rw [Real.log_div hy.ne' hx.ne', div_div_eq_mul_div, div_le_iff₀ S0]
  nlinarith

theorem log_pow_ge {x y : ℝ} {S k : ℕ} (hS : 0 < S) (hx : 0 < x) (h : y ^ S ≤ x ^ S * 2 ^ k) (hy : 0 < y) : Real.log (y / x) ≤ k / (S / Real.log 2) := by
  have h2 : 0 < Real.log 2 := Real.log_pos one_lt_two
  have := Real.log_le_log (by positivity) h
  rw [Real.log_mul (by positivity) (by positivity), Real.log_pow, Real.log_pow, Real.log_pow] at this
  have S0 : (0 : ℝ) < S := by exact_mod_cast hS
  rw [Real.log_div hy.ne' hx.ne', div_div_eq_mul_div, le_div_iff₀ S0]
  nlinarith

/-- **The weight of an edge for all `u ≤ n/d`.** -/
theorem priced {S n d K low high : ℕ} (hS : 0 < S) (h : pricedRow S n d K low high = true) {u P : ℝ} (h0 : 0 < u) (h1 : u ≤ n / d) (least : K * u * (1 - K * u) ≤ P) (most : P ≤ K * u) :
    Real.log (n / d / u) + low / (S / Real.log 2) ≤ Real.log ((1 - P) / P) ∧ Real.log ((1 - P) / P) ≤ Real.log (n / d / u) + high / (S / Real.log 2) := by
  simp only [pricedRow, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq] at h
  obtain ⟨⟨⟨pos, half⟩, first⟩, second⟩ := h
  have hd : (0 : ℝ) < d := by exact_mod_cast (by omega : 0 < d)
  have hK : (0 : ℝ) < K := by exact_mod_cast Nat.pos_of_mul_pos_right pos
  have hn : (0 : ℝ) < n := by exact_mod_cast Nat.pos_of_mul_pos_left pos
  have pos' : (0 : ℝ) < K * n := by positivity
  have half' : 2 * ((K : ℝ) * n) < d := by exact_mod_cast half
  have u₀ : 0 < (n : ℝ) / d := by positivity
  -- `x = K·n/d` at the end of the range, and `K·u` is at most this
  have x1 : K * u ≤ K * n / d := by rw [mul_div_assoc]; exact mul_le_mul_of_nonneg_left h1 hK.le
  have x2 : (K : ℝ) * n / d < 1 / 2 := by rw [div_lt_div_iff₀ hd two_pos]; linarith
  have x0 : 0 < K * u := by positivity
  have P0 : 0 < P := lt_of_lt_of_le (by nlinarith) least
  have P1 : P < 1 := by linarith
  have cast : ((d - K * n : ℕ) : ℝ) = d - K * n := by rw [Nat.cast_sub (by omega)]; push_cast; ring
  have rest : (0 : ℝ) < d - K * n := by linarith
  constructor
  · have first : ((K : ℝ) * n) ^ S * 2 ^ low ≤ (d - K * n) ^ S := by rw [← cast]; exact_mod_cast first
    have := log_pow_le hS pos' first rest
    refine (add_le_add_right this _).trans ?_
    rw [← Real.log_mul (by positivity) (by positivity)]
    refine Real.log_le_log (by positivity) ?_
    rw [le_div_iff₀ P0]
    have e : (n : ℝ) / d / u * ((d - K * n) / (K * n)) * P = (1 - K * n / d) * (P / (K * u)) := by field_simp
    rw [e]
    have : P / (K * u) ≤ 1 := (div_le_one x0).2 most
    nlinarith
  · have second : ((d : ℝ) * d) ^ S ≤ (K * n * (d - K * n)) ^ S * 2 ^ high := by rw [← cast]; exact_mod_cast second
    have := log_pow_ge hS (by positivity) second (by positivity)
    refine le_trans ?_ (add_le_add_right this _)
    rw [← Real.log_mul (by positivity) (by positivity)]
    refine Real.log_le_log (div_pos (by linarith) P0) ?_
    rw [div_le_iff₀ P0]
    have e : (n : ℝ) / d / u * (d * d / (K * n * (d - K * n))) * P = P / (K * u * (1 - K * n / d)) := by field_simp
    have part : 0 < K * u * (1 - K * n / d) := mul_pos x0 (by linarith)
    rw [e, le_div_iff₀ part]
    have h1 : (1 - P) * (K * u * (1 - K * n / d)) ≤ K * u * (1 - K * n / d) := mul_le_of_le_one_left part.le (by linarith)
    have h2 : K * u * (1 - K * n / d) ≤ K * u * (1 - K * u) := mul_le_mul_of_nonneg_left (by linarith) x0.le
    linarith

end LogicalQ.Few
