import LogicalQ.CurveCalls
/-!
# Where a curve passes a line: the pseudothreshold

An error rate `N₂·(p/S)²·(1 − p)ⁿ⁻² + …` that needs two errors is below `c·p` for small `p`, and above it later.  `Holds.crossing` finds this for whole ranges: `ℙ[ … ] ≤ c·p` for all `p ≤ p₁`, and
`ℙ[ … ] ≥ c·p` for all `p` from `p₂` to the end of the range.  So there is one place where the rate passes `c·p`, and it is between `p₁` and `p₂`.

For `p ≤ 1/(n − 1)` the rate divided by `p` can only grow (`rises`).  So one number at `p₁` and one at `p₂` are enough.  For larger `p` the kernel takes a few intervals.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.Signs
open Finset

/-- `xᵃ·(1 − x)ᵇ` grows up to `x = a/(a + b)`. -/
theorem rises {a b : ℕ} {x y : ℝ} (x0 : 0 ≤ x) (xy : x ≤ y) (y1 : y < 1) (small : (a + b) * y ≤ a) : x ^ a * (1 - x) ^ b ≤ y ^ a * (1 - y) ^ b := by
  rcases x0.eq_or_lt with rfl | x0
  · rcases a.eq_zero_or_pos with rfl | ha
    · rcases b.eq_zero_or_pos with rfl | hb
      · simp
      · have : y ≤ 0 := by
          have hb : (0 : ℝ) < b := by exact_mod_cast hb
          simp only [Nat.cast_zero, zero_add] at small
          exact nonpos_of_mul_nonpos_right small hb
        rw [le_antisymm this xy]
    · rw [zero_pow ha.ne', zero_mul]
      exact mul_nonneg (pow_nonneg xy _) (pow_nonneg (by linarith) _)
  · have y0 : 0 < y := x0.trans_le xy
    have z0 : 0 < 1 - y := by linarith
    have h1 : (x / y) ^ a ≤ Real.exp (a * (x / y - 1)) := by
      rw [Real.exp_nat_mul]
      exact pow_le_pow_left₀ (by positivity) (by linarith [Real.add_one_le_exp (x / y - 1)]) a
    have h2 : ((1 - x) / (1 - y)) ^ b ≤ Real.exp (b * ((1 - x) / (1 - y) - 1)) := by
      rw [Real.exp_nat_mul]
      exact pow_le_pow_left₀ (div_nonneg (by linarith) z0.le) (by linarith [Real.add_one_le_exp ((1 - x) / (1 - y) - 1)]) b
    have h3 : a * (x / y - 1) + b * ((1 - x) / (1 - y) - 1) ≤ 0 := by
      have e : a * (x / y - 1) + b * ((1 - x) / (1 - y) - 1) = -((y - x) * (a - (a + b) * y) / (y * (1 - y))) := by field_simp; ring
      rw [e, neg_nonpos]
      exact div_nonneg (mul_nonneg (by linarith) (by linarith)) (by positivity)
    have h := mul_le_mul h1 h2 (pow_nonneg (div_nonneg (by linarith) z0.le) _) (Real.exp_pos _).le
    rw [← Real.exp_add] at h
    have h := h.trans (Real.exp_le_one_iff.2 h3)
    rw [div_pow, div_pow, div_mul_div_comm, div_le_one (by positivity)] at h
    exact h

/-- **The curve divided by `p` can only grow** up to `p = 1/(n − 1)`, if one error is not enough. -/
theorem first_rises {n S M : ℕ} {c : ℕ → ℕ} (none : c 0 = 0 ∧ c 1 = 0) (hS : S ≠ 0) (hM : M ≤ n) {x y : ℝ} (x0 : 0 ≤ x) (xy : x ≤ y) (y1 : y < 1) (small : ((n - 1 : ℕ) : ℝ) * y ≤ 1) :
    Digits.first n S M c (x / S) * y ≤ Digits.first n S M c (y / S) * x := by
  have S0 : (0 : ℝ) < S := by exact_mod_cast Nat.pos_of_ne_zero hS
  rw [Digits.first, Digits.first, sum_mul, sum_mul]
  refine sum_le_sum fun k hk => ?_
  rw [mul_div_cancel₀ _ S0.ne', mul_div_cancel₀ _ S0.ne']
  have hk := mem_range.1 hk
  match k, hk with
  | 0, _ => simp [none.1]
  | 1, _ => simp [none.2]
  | k + 2, hk =>
    have hn : n - 1 = (k + 1) + (n - (k + 2)) := by omega
    have h := rises (a := k + 1) (b := n - (k + 2)) x0 xy y1 (by
      have : (((k + 1 : ℕ) : ℝ) + ((n - (k + 2) : ℕ) : ℝ)) * y ≤ 1 := by rw [← Nat.cast_add, ← hn]; exact small
      refine this.trans ?_
      push_cast; linarith [(Nat.cast_nonneg k : (0 : ℝ) ≤ k)])
    have y0 : 0 ≤ y := x0.trans xy
    have w : 0 ≤ (c (k + 2) : ℝ) / S ^ (k + 2) * (x * y) := by positivity
    calc _ = (c (k + 2) : ℝ) / S ^ (k + 2) * (x * y) * (x ^ (k + 1) * (1 - x) ^ (n - (k + 2))) := by rw [div_pow]; ring
      _ ≤ (c (k + 2) : ℝ) / S ^ (k + 2) * (x * y) * (y ^ (k + 1) * (1 - y) ^ (n - (k + 2))) := mul_le_mul_of_nonneg_left h w
      _ = _ := by rw [div_pow]; ring

/-- `cs` are the cuts `u₀ < u₁ < …` with the denominator `b`: between two of them the lower end is at least `c·p`. -/
def over (n S M : ℕ) (Ns : List ℕ) (c : ℕ × ℕ) (b : ℕ) : List ℕ → Bool
  | u :: v :: us => decide (v ≤ b) && decide (c.1 * v * (S ^ M * b ^ n) ≤ raised n S M u (b - v) 0 Ns * (c.2 * b)) && over n S M Ns c b (v :: us)
  | _ => true
theorem over_right {n S M : ℕ} {Ns : List ℕ} {c : ℕ × ℕ} {b : ℕ} (hS : S ≠ 0) (hb : b ≠ 0) (hc : c.2 ≠ 0) (hM : M ≤ n) (len : Ns.length = M + 1) {p : ℝ} : ∀ {u : ℕ} {us : List ℕ}, over n S M Ns c b (u :: us) = true →
    (u : ℝ) / b ≤ p → p ≤ ((u :: us).getLast (List.cons_ne_nil _ _) : ℕ) / b → us ≠ [] → c.1 / c.2 * p ≤ Digits.first n S M (Ns.getD · 0) (p / S)
  | _, [], _, _, _, h => absurd rfl h
  | u, v :: us, h, low, high, _ => by
    simp only [over, Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨⟨vb, h⟩, more⟩ := h
    have b0 : (0 : ℝ) < b := by exact_mod_cast Nat.pos_of_ne_zero hb
    have S0 : (0 : ℝ) < S := by exact_mod_cast Nat.pos_of_ne_zero hS
    have c0 : (0 : ℝ) < c.2 := by exact_mod_cast Nat.pos_of_ne_zero hc
    by_cases hp : p ≤ v / b
    · have X := raised_is (c := b - v) (a := u) hS hb hM Ns 0 (by omega)
      have h : (c.1 : ℝ) * v * (S ^ M * b ^ n) ≤ raised n S M u (b - v) 0 Ns * (c.2 * b) := by exact_mod_cast h
      rw [X] at h
      have D : (0 : ℝ) < S ^ M * b ^ n := by positivity
      have u0 : (0 : ℝ) ≤ (u : ℝ) / b := by positivity
      have v1 : (v : ℝ) / b ≤ 1 := by rw [div_le_one b0]; exact_mod_cast vb
      have e : (((b - v : ℕ) : ℝ)) / b = 1 - v / b := by rw [Nat.cast_sub vb]; field_simp
      simp only [Nat.zero_add, e] at h
      calc c.1 / c.2 * p ≤ c.1 / c.2 * (v / b) := by gcongr
        _ ≤ ∑ i ∈ range Ns.length, (Ns.getD i 0 : ℝ) * ((u / b : ℝ) / S) ^ i * (1 - v / b) ^ (n - i) := by
          refine le_of_mul_le_mul_right ?_ (mul_pos D (mul_pos c0 b0))
          calc _ = (c.1 : ℝ) * v * (S ^ M * b ^ n) := by field_simp
            _ ≤ _ := h
            _ = _ := by ring
        _ ≤ _ := by
          rw [len, Digits.first]
          refine sum_le_sum fun i _ => ?_
          rw [mul_div_cancel₀ _ S0.ne']
          have : 0 ≤ 1 - (v : ℝ) / b := by linarith
          have p0 : 0 ≤ p := u0.trans low
          gcongr
    · match us, more, high with
      | [], _, high => exact absurd high hp
      | w :: us, more, high => exact over_right hS hb hc hM len more (not_le.1 hp).le high (List.cons_ne_nil _ _)
end LogicalQ.Noise.Signs

namespace LogicalQ
open Noise Noise.Signs ScalerProb
namespace RateCalls
variable {m k n : ℕ} {e : RateCalls m k n} {V : Values}

/-- `2/3·p` -/
def line' (c : ℕ × ℕ) : Rate := .mul (if c.2 = 1 then .num c.1 0 else .div (.num c.1 0) (.num c.2 0)) (.name "p")
theorem line'_at {c : ℕ × ℕ} : (line' c).at V = c.1 / c.2 * V.number "p" := by
  rw [line']; split_ifs with h <;> simp [Rate.at, h]
/-- The same assertion for `x ≤ p ≤ y`, with one end -/
def over (e : RateCalls m k n) (x y : ℕ × ℕ) (s : Sign) (c : ℕ × ℕ) : RateCalls m k n := { e with range := e.numbers.map fun p => [.num x.1 x.2, .name p, .num y.1 y.2], ends := [(s, line' c)] }
def overText (e : RateCalls m k n) (x y : ℕ × ℕ) (s : Sign) (c : ℕ × ℕ) : String :=
  s!"{comma (e.numbers.map fun p => s!"{(Rate.num x.1 x.2).text} ≤ {p} ≤ {(Rate.num y.1 y.2).text}")}: {Experiment.endsOf e.asksRate [(s, line' c)]}"

/-- Values with this `p` -/
def at_ (p : ℝ) : Values := { number := fun _ => p, table := fun _ _ => 0, set := fun _ => ∅, turn := fun _ => 0, qubit := fun _ => 0 }
theorem in_range {x y : ℕ × ℕ} {l : List (List Rate)} (is : l = [[.num x.1 x.2, .name "p", .num y.1 y.2]]) : (∀ r ∈ l, (r.map (·.at V)).Pairwise (· ≤ ·)) ↔ (x.1 : ℝ) / 10 ^ x.2 ≤ V.number "p" ∧ V.number "p" ≤ y.1 / 10 ^ y.2 := by
  subst is
  have e1 : (Rate.name "p").at V = V.number "p" := rfl
  simp only [List.forall_mem_singleton, List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq, e1, Rate.at]
  constructor
  · rintro ⟨⟨h1, -⟩, h2, -⟩; exact ⟨by simpa using h1, by simpa using h2⟩
  · rintro ⟨h1, h2⟩; exact ⟨⟨h1, h1.trans h2⟩, h2, by simp⟩

/-- What the kernel calculates: `ℙ ≤ c·p` at `p₁`, `ℙ ≥ c·p` at `p₂` and in the intervals between the cuts, where the first cut is at most `1/(n − 1)` -/
def crosses (places S M C : ℕ) (Ns : List ℕ) (top c p₁ p₂ low high : ℕ × ℕ) (b : ℕ) (cuts : List ℕ) : Bool :=
  decide (Ns.getD 0 0 = 0 ∧ Ns.getD 1 0 = 0) && decide (0 < c.2 ∧ 0 < b ∧ 0 < p₁.1 ∧ 0 < p₂.1 ∧ 2 ≤ places) && decide (p₁.1 * 10 ^ top.2 ≤ top.1 * 10 ^ p₁.2) &&
    around places S M C Ns p₁.1 (10 ^ p₁.2) (0, 0) high && decide (high.1 * (c.2 * 10 ^ p₁.2) ≤ c.1 * p₁.1 * 10 ^ high.2) && decide ((places - 1) * p₁.1 ≤ 10 ^ p₁.2) &&
    around places S M C Ns p₂.1 (10 ^ p₂.2) low (1, 0) && decide (c.1 * p₂.1 * 10 ^ low.2 ≤ low.1 * (c.2 * 10 ^ p₂.2)) &&
    Signs.over places S M Ns c b cuts && decide (2 ≤ cuts.length ∧ (places - 1) * cuts.headD 0 ≤ b ∧ p₂.1 * b ≤ cuts.headD 0 * 10 ^ p₂.2 ∧ top.1 * b ≤ cuts.getLastD 0 * 10 ^ top.2)

/-- **Where the rate passes `c·p`**: it is at most `c·p` for all `p ≤ p₁`, and at least `c·p` from `p₂` to the end of the range. -/
theorem Holds.crossing (h : e.Holds) {places S M C t d : ℕ} {Ns : List ℕ} {c p₁ p₂ : ℕ × ℕ} (one : e.numbers = ["p"]) (range : e.range = [[.num 0 0, .name "p", .num t d]])
    (ends : e.ends = [(.ge, least places S (.name "p") Ns), (.le, most places S (.name "p") Ns C (M + 1))]) (size : (S ≠ 0 ∧ M ≤ places ∧ t < 10 ^ d) ∧ Ns.length = M + 1)
    (low high : ℕ × ℕ) (b : ℕ) (cuts : List ℕ) (check : crosses places S M C Ns (t, d) c p₁ p₂ low high b cuts = true) : (e.over (0, 0) p₁ .le c).Holds ∧ (e.over p₂ (t, d) .ge c).Holds := by
  generalize htop : (t, d) = top at check
  obtain ⟨rfl, rfl⟩ : t = top.1 ∧ d = top.2 := by subst htop; exact ⟨rfl, rfl⟩
  simp only [crosses, Bool.and_eq_true, decide_eq_true_eq] at check
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨none, c0, b0, p10, p20, two⟩, inside⟩, at1⟩, high1⟩, small1⟩, at2⟩, low2⟩, cover⟩, long, small2, first, final⟩ := check
  obtain ⟨⟨hS, hM, top1⟩, len⟩ := size
  have S0 : (0 : ℝ) < S := by exact_mod_cast Nat.pos_of_ne_zero hS
  have c0' : (0 : ℝ) < c.2 := by exact_mod_cast c0
  have b0' : (0 : ℝ) < b := by exact_mod_cast b0
  have T0 : (0 : ℝ) < 10 ^ top.2 := by positivity
  have top1' : (top.1 : ℝ) / 10 ^ top.2 < 1 := by rw [div_lt_one T0]; exact_mod_cast top1
  set P₁ : ℝ := p₁.1 / 10 ^ p₁.2 with hP₁
  set P₂ : ℝ := p₂.1 / 10 ^ p₂.2 with hP₂
  have P10 : 0 < P₁ := by have : (0 : ℝ) < p₁.1 := by exact_mod_cast p10
                          positivity
  have P20 : 0 < P₂ := by have : (0 : ℝ) < p₂.1 := by exact_mod_cast p20
                          positivity
  have P1top : P₁ ≤ top.1 / 10 ^ top.2 := by rw [hP₁, div_le_div_iff₀ (by positivity) T0]; exact_mod_cast inside
  have full : e.range.length = 1 := by rw [range]; rfl
  have range' (x y : ℕ × ℕ) (s : Sign) : (e.over x y s c).range = [[.num x.1 x.2, .name "p", .num y.1 y.2]] := by show e.numbers.map _ = _; rw [one]; rfl
  obtain ⟨u, us, rfl⟩ : ∃ u us, cuts = u :: us := by cases cuts with | nil => simp at long | cons u us => exact ⟨u, us, rfl⟩
  have hus : us ≠ [] := by rintro rfl; simp at long
  simp only [List.headD_cons] at small2 first
  have U : P₂ ≤ (u : ℝ) / b := by rw [hP₂, div_le_div_iff₀ (by positivity) b0']; exact_mod_cast first
  have Uone : ((places - 1 : ℕ) : ℝ) * (u / b) ≤ 1 := by rw [← mul_div_assoc, div_le_one b0']; exact_mod_cast small2
  have last : (top.1 : ℝ) / 10 ^ top.2 ≤ ((u :: us).getLast (List.cons_ne_nil _ _) : ℕ) / b := by
    rw [div_le_div_iff₀ T0 b0']
    rw [List.getLastD_eq_getLast?, List.getLast?_eq_getLast_of_ne_nil (List.cons_ne_nil _ _), Option.getD_some] at final
    exact_mod_cast final
  constructor
  · refine h.part (name := e.name) (by simp) (fun V hV => ⟨hV.1, ?_⟩) fun V hV q hq => ?_
    · have p := (in_range (V := V) (range' (0, 0) p₁ .le)).1 hV.2
      exact (in_range (x := (0, 0)) (y := top) range).2 ⟨p.1, p.2.trans P1top⟩
    · have p := (in_range (V := V) (range' (0, 0) p₁ .le)).1 hV.2
      have p0 : 0 ≤ V.number "p" := by simpa using p.1
      have p1 : V.number "p" ≤ P₁ := p.2
      rw [ends] at hq
      have up : q ≤ (most places S (.name "p") Ns C (M + 1)).at V := hq _ (List.mem_cons_of_mem _ (List.mem_cons_self ..))
      rw [most_at V hS _ len] at up
      have there := (around_right at1 hS (by positivity) (by exact_mod_cast (div_le_one (by positivity : (0 : ℝ) < 10 ^ p₁.2)).1 (P1top.trans top1'.le)) hM len (V := at_ P₁) (p := .name "p") (by simp [at_, Rate.at, hP₁])).2
      rw [most_at _ hS _ len] at there
      simp only [Rate.at, at_] at there up ⊢
      have grows := first_rises (c := (Ns.getD · 0)) none hS hM p0 p1 (P1top.trans_lt top1') (by rw [hP₁, ← mul_div_assoc, div_le_one (by positivity)]; exact_mod_cast small1)
      have high1 : (high.1 : ℝ) / 10 ^ high.2 ≤ c.1 / c.2 * P₁ := by rw [hP₁, div_mul_div_comm, div_le_div_iff₀ (by positivity) (by positivity)]; exact_mod_cast high1
      have rest : (C : ℝ) * V.number "p" ^ (M + 1) * P₁ ≤ C * P₁ ^ (M + 1) * V.number "p" := by
        have := pow_le_pow_left₀ p0 p1 M
        calc _ = C * (V.number "p" * P₁) * V.number "p" ^ M := by ring
          _ ≤ C * (V.number "p" * P₁) * P₁ ^ M := by gcongr
          _ = _ := by ring
      refine List.forall_mem_singleton.2 ?_
      show q ≤ (line' c).at V
      rw [line'_at]
      refine le_of_mul_le_mul_right ?_ P10
      calc q * P₁ ≤ _ := mul_le_mul_of_nonneg_right up P10.le
        _ ≤ (Digits.first places S M (Ns.getD · 0) (P₁ / S) + C * P₁ ^ (M + 1)) * V.number "p" := by rw [add_mul, add_mul]; exact add_le_add grows rest
        _ ≤ c.1 / c.2 * P₁ * V.number "p" := mul_le_mul_of_nonneg_right (there.trans high1) p0
        _ = _ := by ring
  · refine h.part (name := e.name) (by simp) (fun V hV => ⟨hV.1, ?_⟩) fun V hV q hq => ?_
    · have p := (in_range (V := V) (range' p₂ top .ge)).1 hV.2
      exact (in_range (x := (0, 0)) (y := top) range).2 ⟨by simpa using P20.le.trans p.1, p.2⟩
    · have p := (in_range (V := V) (range' p₂ top .ge)).1 hV.2
      have p2 : P₂ ≤ V.number "p" := p.1
      rw [ends] at hq
      have down : (least places S (.name "p") Ns).at V ≤ q := hq _ (List.mem_cons_self ..)
      rw [least_at V hS _ len] at down
      refine List.forall_mem_singleton.2 ?_
      show (line' c).at V ≤ q
      rw [line'_at]
      refine le_trans ?_ down
      show _ ≤ Digits.first places S M (Ns.getD · 0) (V.number "p" / S)
      by_cases more : V.number "p" ≤ u / b
      · have there := (around_right at2 hS (by positivity) (by exact_mod_cast (div_le_one (by positivity : (0 : ℝ) < 10 ^ p₂.2)).1 (p2.trans (p.2.trans top1'.le))) hM len (V := at_ P₂) (p := .name "p") (by simp [at_, Rate.at, hP₂])).1
        rw [least_at _ hS _ len] at there
        simp only [Rate.at, at_] at there
        have grows := first_rises (c := (Ns.getD · 0)) none hS hM P20.le p2 (p.2.trans_lt top1') ((mul_le_mul_of_nonneg_left more (Nat.cast_nonneg _)).trans Uone)
        have low2 : c.1 / c.2 * P₂ ≤ (low.1 : ℝ) / 10 ^ low.2 := by rw [hP₂, div_mul_div_comm, div_le_div_iff₀ (by positivity) (by positivity)]; exact_mod_cast low2
        refine le_of_mul_le_mul_right ?_ P20
        calc _ = c.1 / c.2 * P₂ * V.number "p" := by ring
          _ ≤ Digits.first places S M (Ns.getD · 0) (P₂ / S) * V.number "p" := mul_le_mul_of_nonneg_right (low2.trans there) (P20.le.trans p2)
          _ ≤ _ := grows
      · exact over_right hS b0.ne' c0.ne' hM len cover (not_le.1 more).le (p.2.trans last) hus
end RateCalls
end LogicalQ
