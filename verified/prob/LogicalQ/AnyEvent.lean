import LogicalQ.CurveLines
import LogicalQ.SpectrumCurve
/-!
# How likely any event is, for every p: the steps begin with a table of the event

`SpectrumDigits` has the probability that no output is flipped.  An event about `m` of the outputs, while all others are 0, needs the same sum with one more factor: `wave m g u = Σ_y ±1` over all `y` with
`g y`.  So the table of the steps begins with these numbers in the place of a 1, and the rest is the same.  With `x = −B` the result has the numbers `N_k` of `CurveLines` as its digits.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.Spectrum
open Finset LerProof LerProof.Syndromes Characters Polynomial Curves

/-! ## The event as a sum of signs -/

/-- `Σ_y (−1)^{u·y}`, over the words `y` of `m` bits with `g y` -/
def wave : ℕ → (ℕ → Bool) → ℕ → ℤ
  | 0, g, _ => if g 0 then 1 else 0
  | m + 1, g, u => wave m g u + (if u.testBit m then -1 else 1) * wave m (fun y => g (2 ^ m + y)) u
/-- The bits of `y` stand at the outputs that `σ` names. -/
def placed (σ : List ℕ) : ℕ → ℕ → ℕ
  | 0, _ => 0
  | m + 1, y => placed σ m y ^^^ if y.testBit m then σ.getD m 0 else 0

variable {D : ℕ}

theorem wave_congr : ∀ {m : ℕ} (g : ℕ → Bool) {u u' : ℕ}, (∀ j < m, u.testBit j = u'.testBit j) → wave m g u = wave m g u'
  | 0, _, _, _, _ => rfl
  | m + 1, g, u, u', h => by
    rw [wave, wave, h m (Nat.lt_succ_self m), wave_congr g fun j hj => h j (Nat.lt_succ_of_lt hj), wave_congr _ fun j hj => h j (Nat.lt_succ_of_lt hj)]
theorem placed_congr (σ : List ℕ) : ∀ {m y y' : ℕ}, (∀ j < m, y.testBit j = y'.testBit j) → placed σ m y = placed σ m y'
  | 0, _, _, _ => rfl
  | m + 1, y, y', h => by rw [placed, placed, h m (Nat.lt_succ_self m), placed_congr σ fun j hj => h j (Nat.lt_succ_of_lt hj)]

theorem wave_is (χ : ℕ) (σ : List ℕ) (u : ℕ) : ∀ (m : ℕ) (g : ℕ → Bool), (∀ j < m, u.testBit j = oddIn D χ (σ.getD j 0)) →
    (wave m g u : ℚ) = ∑ y ∈ range (2 ^ m), if g y then sgn D χ (placed σ m y) else 0
  | 0, g, _ => by rw [pow_zero, sum_range_one, placed, sgn_zero, wave]; split_ifs <;> simp
  | m + 1, g, h => by
    have h' : ∀ j < m, u.testBit j = oddIn D χ (σ.getD j 0) := fun j hj => h j (Nat.lt_succ_of_lt hj)
    rw [wave, pow_succ, mul_two, sum_range_add]
    push_cast
    rw [wave_is χ σ u m g h', wave_is χ σ u m _ h', mul_sum]
    congr 1
    · refine sum_congr rfl fun y hy => ?_
      rw [placed, Nat.testBit_lt_two_pow (mem_range.1 hy)]; simp
    · refine sum_congr rfl fun y hy => ?_
      have top : (2 ^ m + y).testBit m = true := by rw [Nat.testBit_two_pow_add_eq, Nat.testBit_lt_two_pow (mem_range.1 hy)]; rfl
      have low : placed σ m (2 ^ m + y) = placed σ m y := placed_congr σ fun j hj => Nat.testBit_two_pow_add_gt hj y
      rw [placed, top, low, if_pos rfl, sgn_xor, h m (Nat.lt_succ_self m)]
      unfold sgn
      split_ifs <;> simp

/-- **The signs say whether the event happens**: `v` has the bits of a `y` with `g y`. -/
theorem wave_sum (σ : List ℕ) (g : ℕ → Bool) (v : ℕ) : ∑ χ ∈ range (2 ^ D), (wave σ.length g (look D χ σ) : ℚ) * sgn D χ v =
    2 ^ D * ∑ y ∈ range (2 ^ σ.length), if g y = true ∧ (placed σ σ.length y ^^^ v) % 2 ^ D = 0 then 1 else 0 := by
  have : ∀ χ ∈ range (2 ^ D), (wave σ.length g (look D χ σ) : ℚ) * sgn D χ v = ∑ y ∈ range (2 ^ σ.length), if g y then sgn D χ (placed σ σ.length y ^^^ v) else 0 := fun χ _ => by
    rw [wave_is (D := D) χ σ _ _ g fun j _ => look_testBit χ σ j, sum_mul]
    exact sum_congr rfl fun y _ => by rw [sgn_xor]; split_ifs <;> simp
  rw [sum_congr rfl this, sum_comm, mul_sum]
  refine sum_congr rfl fun y _ => ?_
  by_cases h : g y = true
  · simp only [h, if_true, true_and, sum_sgn]; split_ifs <;> simp
  · simp [h]

/-! ## The event about some outputs -/

/-- `ys` are outputs, and all others are 0.  `g` gets the bits of `ys` as a number. -/
def about' (D : ℕ) (ys : List ℕ) (g : ℕ → Bool) (v : ℕ) : Bool := (List.range D).all (fun j => ys.contains j || !v.testBit j) && g (Factors.read (ys.map ([·])) v)

theorem placed_bit {ys : List ℕ} (nodup : ys.Nodup) (y j : ℕ) : ∀ m ≤ ys.length, (placed (ys.map (2 ^ ·)) m y).testBit j = true ↔ ∃ i < m, ys[i]? = .some j ∧ y.testBit i = true
  | 0, _ => by simp [placed]
  | m + 1, h => by
    have ih := placed_bit nodup y j m (by omega)
    have here : (ys.map (2 ^ ·)).getD m 0 = 2 ^ ys[m] := by
      rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem (show m < ys.length by omega)]; rfl
    rw [placed, Nat.testBit_xor, here]
    have one : (if y.testBit m = true then 2 ^ ys[m] else 0).testBit j = (y.testBit m && decide (ys[m] = j)) := by
      split_ifs with b <;> simp [b, Nat.testBit_two_pow]
    rw [one]
    by_cases e : ys[m] = j ∧ y.testBit m = true
    · have none : (placed (ys.map (2 ^ ·)) m y).testBit j = false := by
        by_contra some
        obtain ⟨i, hi, is, _⟩ := ih.1 (by simpa using some)
        have same : ys[i]? = ys[m]? := by rw [is, List.getElem?_eq_getElem (show m < ys.length by omega)]; exact congrArg Option.some e.1.symm
        have := List.getElem?_inj (by omega) nodup same
        omega
      rw [none]
      simp only [e.1, e.2, decide_true, Bool.and_true, Bool.false_xor, true_iff]
      exact ⟨m, Nat.lt_succ_self m, by rw [List.getElem?_eq_getElem (show m < ys.length by omega)]; exact congrArg Option.some e.1, e.2⟩
    · have none : (y.testBit m && decide (ys[m] = j)) = false := by
        by_contra some
        simp only [Bool.not_eq_false, Bool.and_eq_true, decide_eq_true_eq] at some
        exact e ⟨some.2, some.1⟩
      rw [none, Bool.xor_false, ih]
      constructor
      · rintro ⟨i, hi, is⟩; exact ⟨i, by omega, is⟩
      · rintro ⟨i, hi, is, b⟩
        rcases Nat.lt_succ_iff_lt_or_eq.1 hi with hi | rfl
        · exact ⟨i, hi, is, b⟩
        · exact absurd ⟨by rw [List.getElem?_eq_getElem (by omega)] at is; exact Option.some.inj is, b⟩ e

theorem placed_same {ys : List ℕ} (nodup : ys.Nodup) (inside : ∀ j ∈ ys, j < D) (v : ℕ) {y : ℕ} (hy : y < 2 ^ ys.length) :
    (placed (ys.map (2 ^ ·)) ys.length y ^^^ v) % 2 ^ D = 0 ↔ y = Factors.read (ys.map ([·])) v ∧ (List.range D).all (fun j => ys.contains j || !v.testBit j) = true := by
  have bits : (placed (ys.map (2 ^ ·)) ys.length y ^^^ v) % 2 ^ D = 0 ↔ ∀ j < D, (placed (ys.map (2 ^ ·)) ys.length y).testBit j = v.testBit j := by
    constructor
    · intro h j hj
      have := congrArg (·.testBit j) h
      simpa [Nat.testBit_mod_two_pow, hj] using this
    · intro h
      refine Nat.eq_of_testBit_eq fun j => ?_
      rw [Nat.testBit_mod_two_pow, Nat.testBit_xor, Nat.zero_testBit]
      by_cases hj : j < D
      · simp [h j hj]
      · simp [hj]
  have at_ (i : ℕ) (hi : i < ys.length) : (Factors.read (ys.map ([·])) v).testBit i = v.testBit ys[i] := by
    rw [Factors.testBit_read]; simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi, Kept.odd]
  have bit := placed_bit nodup y
  rw [bits, List.all_eq_true]
  constructor
  · intro h
    refine ⟨Nat.eq_of_testBit_eq fun i => ?_, fun j hj => ?_⟩
    · by_cases hi : i < ys.length
      · rw [at_ i hi, ← h _ (inside _ (List.getElem_mem hi)), Bool.eq_iff_iff, bit _ _ le_rfl]
        constructor
        · intro b; exact ⟨i, hi, List.getElem?_eq_getElem hi, b⟩
        · rintro ⟨k, hk, is, b⟩
          have := List.getElem?_inj hk nodup (is.trans (List.getElem?_eq_getElem hi).symm)
          rwa [← this]
      · have big : 2 ^ ys.length ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) (Nat.not_lt.1 hi)
        have small : Factors.read (ys.map ([·])) v < 2 ^ ys.length := by simpa using Factors.read_lt (ys.map ([·])) v
        rw [Nat.testBit_lt_two_pow (hy.trans_le big), Nat.testBit_lt_two_pow (small.trans_le big)]
    · by_cases mem : j ∈ ys
      · simp [mem]
      · have := h j (List.mem_range.1 hj)
        have none : (placed (ys.map (2 ^ ·)) ys.length y).testBit j = false := by
          by_contra some
          obtain ⟨i, _, is, _⟩ := (bit _ _ le_rfl).1 (by simpa using some)
          exact mem (List.mem_of_getElem? is)
        simp [← this, none]
  · rintro ⟨rfl, zero⟩ j hj
    rw [Bool.eq_iff_iff, bit _ _ le_rfl]
    constructor
    · rintro ⟨i, hi, is, b⟩
      rw [at_ i hi] at b
      rw [List.getElem?_eq_getElem hi] at is
      rwa [← Option.some.inj is]
    · intro b
      have mem : j ∈ ys := by simpa [b] using zero j (List.mem_range.2 hj)
      obtain ⟨i, hi, e⟩ := List.mem_iff_getElem.1 mem
      exact ⟨i, hi, by rw [List.getElem?_eq_getElem hi, e], by rw [at_ i hi, e]; exact b⟩

theorem event_sum {ys : List ℕ} (nodup : ys.Nodup) (inside : ∀ j ∈ ys, j < D) (g : ℕ → Bool) (v : ℕ) :
    2 ^ D * (if about' D ys g v then 1 else 0 : ℚ) = ∑ χ ∈ range (2 ^ D), (wave ys.length g (look D χ (ys.map (2 ^ ·))) : ℚ) * sgn D χ v := by
  have := wave_sum (D := D) (ys.map (2 ^ ·)) g v
  rw [List.length_map] at this
  rw [this]
  congr 1
  have small : Factors.read (ys.map ([·])) v < 2 ^ ys.length := by simpa using Factors.read_lt (ys.map ([·])) v
  rw [sum_eq_single (Factors.read (ys.map ([·])) v)]
  · refine if_congr ?_ rfl rfl
    rw [placed_same nodup inside v small, about', Bool.and_eq_true]; tauto
  · intro y hy ne
    rw [if_neg]
    rw [placed_same nodup inside v (mem_range.1 hy)]; tauto
  · intro no; exact absurd (mem_range.2 small) no

/-! ## The sum over all sets, with an event -/

/-- `likely_mean` for any event that is a sum of signs -/
theorem likely_signs {E : ℕ → Bool} {G : ℕ → ℚ} (base : ∀ v, 2 ^ D * (if E v then 1 else 0 : ℚ) = ∑ χ ∈ range (2 ^ D), G χ * sgn D χ v) : ∀ (W : Shares) (v : ℕ),
    2 ^ D * likely E (Polynomial.X : ℚ[X]) W v = ∑ χ ∈ range (2 ^ D), C (G χ * sgn D χ v) * productP D χ (swapped W)
  | [], v => by
    simp only [likely, swapped, List.map_nil, productP, List.prod_nil, mul_one, ← map_sum, ← base]
    split_ifs <;> simp only [mul_one, mul_zero, map_zero, map_pow, map_ofNat]
  | c :: W, v => by
    have ih := likely_signs base W
    have lists : ∀ c : List (ℕ × ℕ), 2 ^ D * (c.map fun a => (a.2 : ℚ[X]) * (likely E Polynomial.X W (v ^^^ a.1) - likely E Polynomial.X W v)).sum =
        ∑ χ ∈ range (2 ^ D), C (G χ * sgn D χ v) * productP D χ (swapped W) * -C (2 * hits (oddIn D χ) (c.map Prod.swap) : ℚ) := by
      intro c
      induction c with
      | nil => simp [hits]
      | cons a c hc =>
        rw [List.map_cons, List.sum_cons, mul_add, hc, mul_left_comm, mul_sub, ih, ih, ← sum_sub_distrib, mul_sum, ← sum_add_distrib]
        refine sum_congr rfl fun χ _ => ?_
        rw [sgn_xor, show hits (oddIn D χ) ((a :: c).map Prod.swap) = (if oddIn D χ a.1 then a.2 else 0) + hits (oddIn D χ) (c.map Prod.swap) by simp [hits],
          show sgn D χ a.1 = 1 - 2 * if oddIn D χ a.1 then 1 else 0 by unfold sgn; split <;> norm_num]
        split_ifs
        · simp only [Nat.cast_add, map_mul, map_add, map_sub, map_one, map_ofNat, map_natCast, mul_one]; ring
        · simp only [Nat.cast_add, Nat.cast_zero, map_mul, map_add, map_sub, map_one, map_zero, map_ofNat, map_natCast, mul_zero]; ring
    rw [likely, mul_add, mul_left_comm, lists, ih, mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun χ _ => ?_
    rw [show productP D χ (swapped (c :: W)) = (1 - C (2 * hits (oddIn D χ) (c.map Prod.swap) : ℚ) * Polynomial.X) * productP D χ (swapped W) by simp [productP, swapped]]
    ring

/-- `shareP_right`, where the steps begin with any table of numbers -/
theorem sumP_right {l : List Step} {σ : List ℕ} {r : List Errors × List ℕ} (h : about l σ = .some r) (hl : ∀ s ∈ l, match s with
      | .next _ _ φ | .drop φ => within D φ
      | _ => True) (f : ℕ → ℚ) : ∑ χ ∈ range (2 ^ D), C (f (look D χ σ)) * productP D χ r.1 = 2 ^ D * (l.foldl (fun y p => exactP p y) (σ.length, fun u => C (f u))).2 0 := by
  refine eq_of_infinite_eval_eq _ _ (Set.Infinite.mono ?_ (Set.infinite_range_of_injective (f := fun n : ℕ => ((n + 1 : ℕ) : ℚ)⁻¹) fun a b h => by simpa using h))
  rintro _ ⟨n, rfl⟩
  have all := total_exact (n + 1) h hl f
  have same := congrArg (fun y : ℕ × (ℕ → ℚ) => y.2 0) (exactP_eval (n + 1) l σ.length fun u => C (f u))
  simp only [eval_C] at same
  show eval _ _ = eval _ _
  rw [eval_finset_sum, eval_mul, eval_pow, eval_ofNat, same]
  simp only [eval_mul, eval_C, productP_eval]
  exact all

/-- **The steps have the probability of the event**, if they begin with its signs and if their places are those of `W` in another order. -/
theorem likely_event {ys : List ℕ} (nodup : ys.Nodup) (inside : ∀ j ∈ ys, j < D) (g : ℕ → Bool) {W : Shares} {l : List Step} {r : List Errors × List ℕ} (h : about l (ys.map (2 ^ ·)) = .some r) (hl : ∀ s ∈ l, match s with
      | .next _ _ φ | .drop φ => within D φ
      | _ => True) (perm : List.Perm (swapped (seen W)) r.1) :
    likely (about' D ys g) (Polynomial.X : ℚ[X]) W 0 = (l.foldl (fun y p => exactP p y) (ys.length, fun u => C (if u < 2 ^ ys.length then (wave ys.length g u : ℚ) else 0))).2 0 := by
  have two : (2 : ℚ[X]) ^ D ≠ 0 := pow_ne_zero _ two_ne_zero
  refine mul_left_cancel₀ two ?_
  have right := sumP_right h hl fun u => if u < 2 ^ ys.length then (wave ys.length g u : ℚ) else 0
  rw [List.length_map] at right
  rw [← likely_seen, likely_signs (event_sum nodup inside g), ← right]
  refine sum_congr rfl fun χ _ => ?_
  have lt : look D χ (ys.map (2 ^ ·)) < 2 ^ ys.length := by simpa using look_lt (D := D) χ (ys.map (2 ^ ·))
  rw [sgn_zero, mul_one, if_pos lt, productP, productP, (perm.map _).prod_eq]

/-! ## The table that the steps begin with -/

/-- `g lo`, …, as signs: the entry `u` is `wave m (fun y => g (lo + y)) u` modulo `2^N`. -/
def signsOf (w N : ℕ) (g : ℕ → Bool) : ℕ → ℕ → ℕ
  | 0, lo => (g lo).toNat
  | m + 1, lo =>
    let A := signsOf w N g m lo
    let B := signsOf w N g m (Nat.add lo (Nat.pow 2 m))
    Nat.add (cutTo w N m (Nat.add A B)) (Nat.shiftLeft (cutTo w N m (Nat.add A (Nat.add (Nat.xor B (rep w (Nat.sub (Nat.pow 2 N) 1) m)) (rep w 1 m)))) (Nat.mul w (Nat.pow 2 m)))

variable {w N B : ℕ}

theorem cutTo_lt (hw : N < w) (n A : ℕ) : cutTo w N n A < 2 ^ (w * 2 ^ n) :=
  Vec.lt_of_lanes (by omega) fun j hj => by rw [lane_cutTo hw.le, if_neg (Nat.not_lt.2 hj)]
theorem xor_ones {a : ℕ} (h : a < 2 ^ N) : a ^^^ (2 ^ N - 1) = 2 ^ N - 1 - a := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [Nat.testBit_xor, Nat.testBit_two_pow_sub_one, Nat.sub_sub, Nat.add_comm 1 a, Nat.testBit_two_pow_sub_succ h]
  by_cases hi : i < N
  · simp [hi]
  · simp [hi, Nat.testBit_lt_two_pow (h.trans_le (Nat.pow_le_pow_right (by decide) (Nat.not_lt.1 hi)))]

theorem signsOf_right (hw : N + 1 < w) (N₀ : 0 < N) (g : ℕ → Bool) : ∀ (m lo : ℕ), signsOf w N g m lo < 2 ^ (w * 2 ^ m) ∧ (∀ u, lane w (signsOf w N g m lo) u < 2 ^ N) ∧
    ∀ u < 2 ^ m, (lane w (signsOf w N g m lo) u : ℤ) ≡ wave m (fun y => g (lo + y)) u [ZMOD 2 ^ N]
  | 0, lo => by
    have one : (g lo).toNat < 2 ^ N := (Bool.toNat_le _).trans_lt (Nat.one_lt_two_pow (by omega))
    have wide : (g lo).toNat < 2 ^ w := one.trans_le (Nat.pow_le_pow_right (by decide) (by omega))
    have lanes (u : ℕ) : lane w (g lo).toNat u = if u = 0 then (g lo).toNat else 0 := by
      have := lane_single wide 0 u
      rwa [Nat.mul_zero, Nat.shiftLeft_zero] at this
    refine ⟨by simpa [signsOf] using wide, fun u => ?_, fun u hu => ?_⟩
    · rw [signsOf, lanes]; split_ifs
      · exact one
      · exact Nat.two_pow_pos N
    · obtain rfl : u = 0 := by simpa using hu
      rw [signsOf, lanes, if_pos rfl, wave, Nat.add_zero]
      cases g lo <;> rfl
  | m + 1, lo => by
    obtain ⟨lt, small, is⟩ := signsOf_right hw N₀ g m lo
    obtain ⟨lt', small', is'⟩ := signsOf_right hw N₀ g m (lo + 2 ^ m)
    have w₀ : 0 < w := by omega
    have pos := Nat.two_pow_pos N
    have four : 2 ^ N * 4 ≤ 2 ^ w := by rw [show 4 = 2 ^ 2 from rfl, ← pow_add]; exact Nat.pow_le_pow_right (by decide) hw
    set A := signsOf w N g m lo with hA
    set B := signsOf w N g m (lo + 2 ^ m) with hB
    set F := cutTo w N m (A + B) with hF
    set G := cutTo w N m (A + ((B ^^^ rep w (2 ^ N - 1) m) + rep w 1 m)) with hG
    have shape : signsOf w N g (m + 1) lo = F + G <<< (w * 2 ^ m) := rfl
    -- both halves
    have first (u : ℕ) (hu : u < 2 ^ m) : lane w F u = (lane w A u + lane w B u) % 2 ^ N := by
      rw [hF, lane_cutTo (by omega), if_pos hu, lane_add fun j => by have := small j; have := small' j; omega]
    have ones (u : ℕ) (hu : u < 2 ^ m) : lane w (B ^^^ rep w (2 ^ N - 1) m) u = 2 ^ N - 1 - lane w B u := by
      rw [lane_xor, rep_eq, lane_fill (by omega), if_pos hu, xor_ones (small' u)]
    have beyond (u : ℕ) (hu : ¬u < 2 ^ m) : lane w (B ^^^ rep w (2 ^ N - 1) m) u = 0 := by
      rw [lane_xor, rep_eq, lane_fill (by omega), if_neg hu, lane_eq_zero lt' (Nat.not_lt.1 hu), Nat.xor_zero]
    have unit (u : ℕ) : lane w (rep w 1 m) u = if u < 2 ^ m then 1 else 0 := by rw [rep_eq, lane_fill (by omega)]
    have negated (u : ℕ) : lane w ((B ^^^ rep w (2 ^ N - 1) m) + rep w 1 m) u = if u < 2 ^ m then 2 ^ N - lane w B u else 0 := by
      have each (j : ℕ) : lane w (B ^^^ rep w (2 ^ N - 1) m) j + lane w (rep w 1 m) j = if j < 2 ^ m then 2 ^ N - lane w B j else 0 := by
        by_cases hj : j < 2 ^ m
        · rw [ones j hj, unit, if_pos hj, if_pos hj]; have := small' j; omega
        · rw [beyond j hj, unit, if_neg hj, if_neg hj]
      rw [lane_add fun j => ?_, each]
      rw [each]; split_ifs <;> omega
    have second (u : ℕ) (hu : u < 2 ^ m) : lane w G u = (lane w A u + (2 ^ N - lane w B u)) % 2 ^ N := by
      rw [hG, lane_cutTo (by omega), if_pos hu, lane_add fun j => ?_, negated, if_pos hu]
      rw [negated]; have := small j; split_ifs <;> omega
    have F₀ (u : ℕ) (hu : ¬u < 2 ^ m) : lane w F u = 0 := by rw [hF, lane_cutTo (by omega), if_neg hu]
    have G₀ (u : ℕ) (hu : ¬u < 2 ^ m) : lane w G u = 0 := by rw [hG, lane_cutTo (by omega), if_neg hu]
    have each (u : ℕ) : lane w F u + lane w (G <<< (w * 2 ^ m)) u = if u < 2 ^ m then lane w F u else lane w G (u - 2 ^ m) := by
      rw [lane_shiftLeft]; split_ifs with hu
      · rfl
      · rw [F₀ u hu, Nat.zero_add]
    have lanes (u : ℕ) : lane w (signsOf w N g (m + 1) lo) u = if u < 2 ^ m then lane w F u else lane w G (u - 2 ^ m) := by
      rw [shape, lane_add fun j => ?_, each]
      rw [each]; split_ifs <;> exact lane_lt _ _ _
    refine ⟨Vec.lt_of_lanes w₀ fun j hj => ?_, fun u => ?_, fun u hu => ?_⟩
    · have hj : 2 ^ m * 2 ≤ j := by rw [← pow_succ]; exact hj
      rw [lanes, if_neg (by omega), G₀ _ (by omega)]
    · rw [lanes]; split_ifs with h
      · rw [first u h]; exact Nat.mod_lt _ pos
      · by_cases h' : u - 2 ^ m < 2 ^ m
        · rw [second _ h']; exact Nat.mod_lt _ pos
        · rw [G₀ _ h']; exact pos
    · have hu : u < 2 ^ m * 2 := by rw [← pow_succ]; exact hu
      have apart : (fun y => g (lo + (2 ^ m + y))) = fun y => g (lo + 2 ^ m + y) := funext fun y => by rw [Nat.add_assoc]
      rw [lanes, wave, apart]
      split_ifs with h h' h'
      · rw [Nat.testBit_lt_two_pow h] at h'; cases h'
      · rw [first u h, one_mul]
        push_cast
        exact (Int.mod_modEq _ _).trans ((is u h).add (is' u h))
      · have h₂ : u - 2 ^ m < 2 ^ m := by omega
        have same : ∀ j < m, u.testBit j = (u - 2 ^ m).testBit j := fun j hj => by
          conv_lhs => rw [show u = 2 ^ m + (u - 2 ^ m) by omega]
          exact Nat.testBit_two_pow_add_gt hj _
        rw [second _ h₂, wave_congr _ same, wave_congr _ same]
        have le := (small' (u - 2 ^ m)).le
        push_cast [Nat.cast_sub le]
        have less : (2 : ℤ) ^ N - lane w B (u - 2 ^ m) ≡ -lane w B (u - 2 ^ m) [ZMOD 2 ^ N] := Int.modEq_iff_dvd.2 ⟨-1, by ring⟩
        rw [neg_one_mul]
        exact (Int.mod_modEq _ _).trans ((is _ h₂).add (less.trans (is' _ h₂).neg))
      · exact absurd (by rw [show u = 2 ^ m + (u - 2 ^ m) by omega, Nat.testBit_two_pow_add_eq, Nat.testBit_lt_two_pow (show u - 2 ^ m < 2 ^ m by omega)]; rfl) h'

/-- `signsOf`, for the kernel -/
noncomputable def signsB (w N : ℕ) (g : ℕ → Bool) : ℕ → ℕ → (ℕ → Bool) → Bool :=
  Nat.rec (fun lo K => force (g lo).toNat K) fun m ih lo K => ih lo fun A => force (Nat.add lo (Nat.pow 2 m)) fun lo => ih lo fun B => force (cutTo w N m (Nat.add A B)) fun F =>
    force (cutTo w N m (Nat.add A (Nat.add (Nat.xor B (rep w (Nat.sub (Nat.pow 2 N) 1) m)) (rep w 1 m)))) fun G => force (Nat.add F (Nat.shiftLeft G (Nat.mul w (Nat.pow 2 m)))) K
theorem signsB_true (w N : ℕ) (g : ℕ → Bool) : ∀ (m lo : ℕ) (K : ℕ → Bool), signsB w N g m lo K = true ↔ K (signsOf w N g m lo) = true
  | 0, lo, K => by show force _ K = true ↔ _; rw [force_true]; rfl
  | m + 1, lo, K => by
    show signsB w N g m lo (fun A => force (Nat.add lo (Nat.pow 2 m)) fun lo => signsB w N g m lo fun B => force (cutTo w N m (Nat.add A B)) fun F =>
      force (cutTo w N m (Nat.add A (Nat.add (Nat.xor B (rep w (Nat.sub (Nat.pow 2 N) 1) m)) (rep w 1 m)))) fun G => force (Nat.add F (Nat.shiftLeft G (Nat.mul w (Nat.pow 2 m)))) K) = true ↔ _
    rw [signsB_true, force_true, signsB_true, force_true, force_true, force_true]; rfl

/-- **The truth table of a condition**: bit `y` says whether it holds for `y`.  The kernel does one operation with long numbers for each part of the condition. -/
def truth (m : ℕ) : Factors.Test → ℕ
  | .bit φ => line 1 m φ
  | .not a => Nat.xor (truth m a) (rep 1 1 m)
  | .and a b => Nat.land (truth m a) (truth m b)
  | .xor a b => Nat.xor (truth m a) (truth m b)
/-- The condition is about the first `m` bits. -/
def upTo (m : ℕ) : Factors.Test → Bool
  | .bit φ => φ.all (Nat.blt · m)
  | .not a => upTo m a
  | .and a b | .xor a b => upTo m a && upTo m b
theorem truth_right {m : ℕ} : ∀ {g : Factors.Test}, upTo m g = true → ∀ y < 2 ^ m, (truth m g).testBit y = g.at_ y
  | .bit φ, h, y, hy => by
    have := (lane_line (w := 1) (n := m) (by decide) (g := φ) fun b hb => Nat.blt_eq.mp (List.all_eq_true.1 h b hb)).2 y hy
    have bit := testBit_lane 1 (line 1 m φ) y 0
    rw [this] at bit
    rw [truth, Factors.Test.at_]
    simp only [Nat.one_mul, Nat.add_zero, Nat.lt_one_iff, decide_true, Bool.true_and] at bit
    rw [← bit]; cases Kept.odd φ y <;> rfl
  | .not a, h, y, hy => by
    have ones : (rep 1 1 m).testBit y = true := by
      have := testBit_lane 1 (rep 1 1 m) y 0
      rw [rep_eq, lane_fill (by decide), if_pos hy, ← rep_eq] at this
      simpa using this.symm
    show (truth m a ^^^ rep 1 1 m).testBit y = !a.at_ y
    rw [Nat.testBit_xor, ones, truth_right (g := a) h y hy]; cases a.at_ y <;> rfl
  | .and a b, h, y, hy => by
    rw [upTo, Bool.and_eq_true] at h
    show (truth m a &&& truth m b).testBit y = (a.at_ y && b.at_ y)
    rw [Nat.testBit_and, truth_right h.1 y hy, truth_right h.2 y hy]
  | .xor a b, h, y, hy => by
    rw [upTo, Bool.and_eq_true] at h
    show (truth m a ^^^ truth m b).testBit y = (a.at_ y ^^ b.at_ y)
    rw [Nat.testBit_xor, truth_right h.1 y hy, truth_right h.2 y hy]
theorem signsOf_congr {w N : ℕ} {g g' : ℕ → Bool} : ∀ {m lo : ℕ}, (∀ y < 2 ^ m, g (lo + y) = g' (lo + y)) → signsOf w N g m lo = signsOf w N g' m lo
  | 0, lo, h => by rw [signsOf, signsOf, ← Nat.add_zero lo, h 0 (by decide)]
  | m + 1, lo, h => by
    rw [pow_succ] at h
    have low : signsOf w N g m lo = signsOf w N g' m lo := signsOf_congr fun y hy => h y (by omega)
    have high : signsOf w N g m (Nat.add lo (Nat.pow 2 m)) = signsOf w N g' m (Nat.add lo (Nat.pow 2 m)) := signsOf_congr fun y hy => by
      have := h (2 ^ m + y) (by omega)
      rw [← Nat.add_assoc] at this; exact this
    rw [signsOf, signsOf, low, high]
/-- The table of the signs, from the truth table -/
theorem signsOf_truth {w N m : ℕ} {g : Factors.Test} (small : upTo m g = true) : signsOf w N g.at_ m 0 = signsOf w N (truth m g).testBit m 0 :=
  signsOf_congr fun y hy => by rw [Nat.zero_add, truth_right small y hy]

/-! ## The run with `x = −B` -/

/-- The two tables are the same at `x = −B`, up to whole multiples of `2^N`, where `h` halves are counted. -/
def Near (N B h : ℕ) (y y' : ℕ × (ℕ → ℚ[X])) : Prop := y.1 = y'.1 ∧ ∀ u, ∃ z : ℤ, 2 ^ h * ((y.2 u).eval (-B : ℚ) - (y'.2 u).eval (-B : ℚ)) = 2 ^ N * z

theorem Near.step {h : ℕ} {y y' : ℕ × (ℕ → ℚ[X])} (near : Near N B h y y') (p : Step) : Near N B (h + halves [p]) (exactP p y) (exactP p y') := by
  obtain ⟨n, f⟩ := y
  obtain ⟨n', f'⟩ := y'
  obtain ⟨rfl, is⟩ := near
  dsimp only at is
  have both {u v : ℕ} : ∃ z : ℤ, 2 ^ (h + 1) * ((C (1 / 2 : ℚ) * (f u + f v)).eval (-B : ℚ) - (C (1 / 2 : ℚ) * (f' u + f' v)).eval (-B : ℚ)) = 2 ^ N * z := by
    obtain ⟨z, hz⟩ := is u
    obtain ⟨z', hz'⟩ := is v
    refine ⟨z + z', ?_⟩
    simp only [eval_mul, eval_add, eval_C]
    push_cast
    linear_combination hz + hz'
  cases p with
  | times c gens places =>
    refine ⟨rfl, fun u => ?_⟩
    obtain ⟨z, hz⟩ := is u
    simp only [exactP, halves, Nat.add_zero]
    cases some gens u with
    | true =>
      refine ⟨z * big B places, ?_⟩
      simp only [if_true, eval_mul]
      rw [← big_eval]; push_cast; rw [← mul_assoc, ← hz]; ring
    | false => exact ⟨z, by simpa using hz⟩
  | next j a φ => exact ⟨rfl, fun u => both⟩
  | grow a => exact ⟨rfl, fun u => is _⟩
  | drop φ => exact ⟨rfl, fun u => both⟩
  | cut => exact ⟨rfl, fun u => is u⟩
theorem Near.all : ∀ {l : List Step} {h : ℕ} {y y' : ℕ × (ℕ → ℚ[X])}, Near N B h y y' → Near N B (h + halves l) (l.foldl (fun y p => exactP p y) y) (l.foldl (fun y p => exactP p y) y')
  | [], _, _, _, near => near
  | p :: l, h, y, y', near => by rw [halves_cons, ← Nat.add_assoc]; exact Near.all (l := l) (near.step p)

/-- **What the run has**, if it begins with the table `A` of `signsOf` -/
theorem run_right {m n Y : ℕ} {g : ℕ → Bool} {l : List Step} (hw : N + 1 < w) (N₀ : 0 < N) (room : roomyAll w N B l m = true) (run : LeadsB w N B l m (signsOf w N g m 0) n Y) (n₀ : n = 0) :
    ∃ z : ℤ, 2 ^ halves l * ((l.foldl (fun y p => exactP p y) (m, fun u => C (if u < 2 ^ m then (wave m g u : ℚ) else 0))).2 0).eval (-B : ℚ) = Y + 2 ^ N * z := by
  subst n₀
  obtain ⟨below, small, is⟩ := signsOf_right hw N₀ g m 0
  simp only [Nat.zero_add] at is
  set A := signsOf w N g m 0
  have has : Has w N B 0 (m, A) (m, fun u => C (lane w A u : ℚ)) := ⟨rfl, below, small, fun u _ => ⟨lane w A u, by simp, rfl⟩⟩
  have has := Has.all (by omega) has room
  rw [show l.foldl (fun x p => goB w N B p x) (m, A) = (0, Y) from run] at has
  obtain ⟨G, value, rest⟩ := has.is 0 (by simp)
  have lt : Y < 2 ^ w := by simpa using has.lt
  rw [lane_zero, Nat.mod_eq_of_lt lt] at rest
  have near : Near N B 0 (m, fun u => C (if u < 2 ^ m then (wave m g u : ℚ) else 0)) (m, fun u => C (lane w A u : ℚ)) := by
    refine ⟨rfl, fun u => ?_⟩
    simp only [eval_C, pow_zero, one_mul]
    split_ifs with h
    · obtain ⟨z, hz⟩ := (is u h).dvd
      exact ⟨z, by exact_mod_cast hz⟩
    · exact ⟨0, by rw [lane_eq_zero below (Nat.not_lt.1 h)]; simp⟩
  obtain ⟨z, hz⟩ := (near.all (l := l)).2 0
  rw [Nat.zero_add] at value hz
  obtain ⟨z', hz'⟩ := (Int.natCast_modEq_iff.2 rest).dvd
  rw [mul_sub, ← value] at hz
  refine ⟨z + z', ?_⟩
  have : (G : ℚ) - Y = 2 ^ N * z' := by exact_mod_cast hz'
  push_cast; linarith

/-! ## The digits -/

/-- `T₀·qⁿ − T₁·B·qⁿ⁻¹ + T₂·B²·qⁿ⁻² − …` as a difference of two numbers -/
def apartOf (B q n : ℕ) : ℕ → List ℕ → ℕ × ℕ
  | _, [] => (0, 0)
  | k, a :: T => (Nat.add (Nat.mul a (Nat.pow q (Nat.sub n k))) (Nat.mul B (apartOf B q n (Nat.succ k) T).2), Nat.mul B (apartOf B q n (Nat.succ k) T).1)
theorem apartOf_eq (B q n : ℕ) : ∀ (T : List ℕ) (k : ℕ), ((apartOf B q n k T).1 : ℤ) - (apartOf B q n k T).2 = ∑ i ∈ range T.length, (T.getD i 0 : ℤ) * (-B) ^ i * q ^ (n - (k + i))
  | [], k => by simp [apartOf]
  | a :: T, k => by
    have ih := apartOf_eq B q n T (k + 1)
    rw [List.length_cons, sum_range_succ']
    have e : ∑ i ∈ range T.length, ((a :: T).getD (i + 1) 0 : ℤ) * (-B) ^ (i + 1) * q ^ (n - (k + (i + 1))) = -B * ∑ i ∈ range T.length, (T.getD i 0 : ℤ) * (-B) ^ i * q ^ (n - (k + 1 + i)) := by
      rw [mul_sum]
      exact sum_congr rfl fun i _ => by rw [List.getD_cons_succ, show k + (i + 1) = k + 1 + i by omega]; ring
    rw [e, ← ih]
    show ((a * q ^ (n - k) + B * (apartOf B q n (k + 1) T).2 : ℕ) : ℤ) - ((B * (apartOf B q n (k + 1) T).1 : ℕ) : ℤ) = _
    push_cast [List.getD_cons_zero, pow_zero, Nat.add_zero]; ring

/-- **The digits are unique**, also with the factors `q^(n − k)`, where `q` and `B` have no common factor. -/
theorem same_digits {a T : ℕ → ℕ} {B n M : ℕ} {q : ℤ} (one : IsCoprime (B : ℤ) q) (MN : M ≤ n) (small : ∀ k ≤ M, a k < B) (small' : ∀ k ≤ M, T k < B)
    (h : (B : ℤ) ^ (M + 1) ∣ ∑ k ∈ range (n + 1), (a k : ℤ) * (-B) ^ k * q ^ (n - k) - ∑ k ∈ range (M + 1), (T k : ℤ) * (-B) ^ k * q ^ (n - k)) : ∀ k ≤ M, a k = T k := by
  intro k hk
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    have B₀ : (B : ℤ) ≠ 0 := by have := small k hk; exact_mod_cast (by omega : B ≠ 0)
    -- all other terms are multiples of B^(k+1)
    have tail (c : ℕ → ℕ) (m : ℕ) (hm : k < m) : (B : ℤ) ^ (k + 1) ∣ ∑ j ∈ range m, (c j : ℤ) * (-B) ^ j * q ^ (n - j) - ∑ j ∈ range (k + 1), (c j : ℤ) * (-B) ^ j * q ^ (n - j) := by
      rw [← sum_range_add_sum_Ico _ (show k + 1 ≤ m by omega), add_sub_cancel_left]
      refine dvd_sum fun j hj => ?_
      have : k + 1 ≤ j := (mem_Ico.1 hj).1
      exact ((pow_dvd_pow _ this).trans ⟨(-1) ^ j, by rw [← mul_pow]; ring⟩ |>.mul_left _).mul_right _
    have less : (B : ℤ) ^ (k + 1) ∣ ∑ j ∈ range (k + 1), (a j : ℤ) * (-B) ^ j * q ^ (n - j) - ∑ j ∈ range (k + 1), (T j : ℤ) * (-B) ^ j * q ^ (n - j) := by
      have h := (pow_dvd_pow (B : ℤ) (show k + 1 ≤ M + 1 by omega)).trans h
      have := (h.sub (tail a (n + 1) (by omega))).add (tail T (M + 1) (by omega))
      refine this.trans (dvd_of_eq (by ring))
    rw [sum_range_succ, sum_range_succ, sum_congr rfl fun j hj => by rw [ih j (mem_range.1 hj) (by have := mem_range.1 hj; omega)], add_sub_add_left_eq_sub] at less
    have : (B : ℤ) ^ k * B ∣ B ^ k * (((a k : ℤ) - T k) * q ^ (n - k)) := by
      rw [← pow_succ]
      refine less.trans ⟨(-1) ^ k, ?_⟩
      rw [neg_pow]
      have : ((-1 : ℤ) ^ k) * (-1) ^ k = 1 := by rw [← mul_pow]; simp
      linear_combination (-(B : ℤ) ^ k * ((a k : ℤ) - T k) * q ^ (n - k)) * this
    have := (one.pow_right (n := n - k)).dvd_of_dvd_mul_right (Int.dvd_of_mul_dvd_mul_left (pow_ne_zero _ B₀) this)
    have h1 := small k hk
    have h2 := small' k hk
    obtain ⟨z, hz⟩ := this
    have : z = 0 := by
      by_contra ne
      have : (B : ℤ) ≤ |(a k : ℤ) - T k| := by rw [hz, abs_mul, abs_of_nonneg (by positivity : (0 : ℤ) ≤ B)]; exact le_mul_of_one_le_right (by positivity) (Int.one_le_abs ne)
      have : |(a k : ℤ) - T k| < B := abs_sub_lt_iff.2 ⟨by omega, by omega⟩
      omega
    rw [this, mul_zero] at hz
    omega

/-! ## The numbers of the event -/

/-- The places of `W`, dealt with `ms`, are those of the steps, which begin with one slot for each output in `ys`. -/
noncomputable def matchedAbout (ys : List ℕ) (W : Shares) (steps : List Step) (ms : List ℕ) : Bool :=
  Option.rec (motive := fun _ => Bool) false (fun r => dealt ms (swapped (seen W)) fun S => same S r.1) (about steps (ys.map (2 ^ ·)))
theorem matchedAbout_right {ys : List ℕ} {W : Shares} {steps : List Step} {ms : List ℕ} (h : matchedAbout ys W steps ms = true) :
    ∃ r, about steps (ys.map (2 ^ ·)) = .some r ∧ List.Perm (swapped (seen W)) r.1 := by
  unfold matchedAbout at h
  revert h
  cases about steps (ys.map (2 ^ ·)) with
  | none => intro h; cases h
  | some r =>
    intro h
    obtain ⟨_, perm, h⟩ := dealt_perm ms _ h
    exact ⟨r, rfl, (same_eq h ▸ perm).symm⟩
/-- The steps are about the first `D` outputs. -/
def withinAll (D : ℕ) (l : List Step) : Bool := l.all fun
  | .next _ _ φ | .drop φ => φ.all (Nat.blt · D)
  | _ => true
theorem withinAll_right {l : List Step} (h : withinAll D l = true) : ∀ s ∈ l, match s with
      | .next _ _ φ | .drop φ => within D φ
      | _ => True := fun s hs => by
  have := List.all_eq_true.1 h s hs
  cases s with
  | next j a φ => exact fun i hi => Nat.blt_eq.mp (List.all_eq_true.1 this i hi)
  | drop φ => exact fun i hi => Nat.blt_eq.mp (List.all_eq_true.1 this i hi)
  | _ => trivial

theorem mean_likely {R : Type*} [CommRing R] (E : ℕ → Bool) (x : R) : ∀ (U : Shares) (v : ℕ), meanOf U x (fun v => if E v = true then 1 else 0) v = likely E x U v
  | [], v => rfl
  | c :: U, v => by
    have ih := mean_likely E x U
    have lists : ∀ c : List (ℕ × ℕ), (c.map fun a => (a.2 : R) * (likely E x U (v ^^^ a.1) - likely E x U v)).sum =
        (c.map fun a => (a.2 : R) * likely E x U (v ^^^ a.1)).sum - (c.map fun a => (a.2 : R)).sum * likely E x U v := by
      intro c
      induction c with
      | nil => simp
      | cons a c h => simp only [List.map_cons, List.sum_cons, h]; ring
    rw [meanOf, likely, lists]; simp only [ih]; ring

/-- The outputs that are not in `ys` -/
def others (D : ℕ) (ys : List ℕ) : List (List ℕ) := ((List.range D).filter fun j => !ys.contains j).map ([·])
theorem asked_about (ys : List ℕ) (g : Factors.Test) (v : ℕ) : (Signs.asked (others D ys) (ys.map ([·])) g).all (·.at_ v) = about' D ys g.at_ v := by
  rw [Signs.asked, List.all_append, about']
  congr 1
  · rw [others, List.map_map, List.all_map, List.all_filter]
    congr 1; funext j
    cases ys.contains j <;> simp [Factors.Test.at_, Kept.odd]
  · simp [Signs.through_at]

/-- **The probability at a whole number `−B`**, from the numbers `N_k`: `Σ_k N_k·(−B)^k·(1 + S·B)^(n − k)` -/
theorem likely_minus {U : Shares} {S M : ℕ} {T : List Factors.Test} {Ns : List ℕ} (h : Signs.Coefficients U D S M T Ns) {E : ℕ → Bool} (is : ∀ v, T.all (·.at_ v) = E v) (B : ℕ) :
    likely E (-B : ℤ) U 0 = ∑ k ∈ range (U.length + 1), ((Digits.polyOf (Signs.whole U) ((range (2 ^ D)).filter fun v => T.all (·.at_ v) = true)).coeff k : ℤ) * (-B) ^ k * (S * B + 1 : ℤ) ^ (U.length - k) := by
  set Q := Digits.polyOf (Signs.whole U) ((range (2 ^ D)).filter fun v => T.all (·.at_ v) = true) with hQ
  have under : Digits.Under Q U.length S := by
    have := Digits.polyOf_under (W := Signs.whole U) (m := S) (by simpa [Signs.whole] using h.full) ((range (2 ^ D)).filter fun v => T.all (·.at_ v) = true)
    rwa [show (Signs.whole U).length = U.length by simp] at this
  have pos : (0 : ℝ) ≤ S * B := by positivity
  have q0 : (1 - S * (-B : ℝ)) ≠ 0 := fun no => by linarith
  have value := Digits.weight_curve (Signs.whole U) ((range (2 ^ D)).filter fun v => T.all (·.at_ v) = true) (x := (-B : ℝ)) q0
  rw [← h.mean_is, show (Signs.whole U).length = U.length by simp, Digits.scaled under.degree q0] at value
  simp only [is] at value
  rw [mean_likely] at value
  have map := likely_map (Int.castRingHom ℝ) E (-B : ℤ) U 0
  simp only [map_neg, map_natCast, eq_intCast] at map
  have : ((likely E (-B : ℤ) U 0 : ℤ) : ℝ) = ((∑ k ∈ range (U.length + 1), (Q.coeff k : ℤ) * (-B) ^ k * (S * B + 1 : ℤ) ^ (U.length - k) : ℤ) : ℝ) := by
    rw [map, value]; push_cast
    exact sum_congr rfl fun k _ => by rw [show (1 - S * (-B : ℝ)) = S * B + 1 by ring]
  exact_mod_cast this

/-- **The digits are the numbers `T`.**  `Y` is the result with `x = −2^b`, and `h` counts the halves. -/
def readsAll (b h S n : ℕ) (T : List ℕ) (Y : ℕ) : Bool :=
  let B := Nat.pow 2 b
  let N := Nat.add h (Nat.mul b T.length)
  let P := apartOf B (Nat.succ (Nat.mul S B)) n 0 T
  Nat.beq (Nat.mod (Nat.add Y (Nat.mul (Nat.pow 2 h) P.2)) (Nat.pow 2 N)) (Nat.mod (Nat.mul (Nat.pow 2 h) P.1) (Nat.pow 2 N))
/-- There is room for the numbers `N₀, …, N_M`. -/
def roomFor (b S n M : ℕ) (T : List ℕ) : Bool := Nat.beq T.length (M + 1) && Nat.ble M n && (List.range (M + 1)).all fun k => Nat.blt (Nat.mul (n.choose k) (Nat.pow S k)) (Nat.pow 2 b) && Nat.blt (T.getD k 0) (Nat.pow 2 b)
end LogicalQ.Noise.Spectrum

namespace LogicalQ.Noise.Signs
open Finset Spectrum LerProof Curves

/-- **H-sum**: the numbers of an event from the steps.  `ys` are the outputs that the event is about, and all others are 0. -/
theorem Coefficients.of_steps {U : Shares} {D S M b w N B n A Y : ℕ} {ys : List ℕ} {g : Factors.Test} {T : List Factors.Test} {Ns : List ℕ} {steps : List Spectrum.Step} {ms : List ℕ}
    (full : (U.all fun l => Nat.beq (l.map (·.2)).sum S) = true) (small : (U.all fun l => l.all fun a => Nat.blt a.1 (2 ^ D)) = true) (outputs : (decide ys.Nodup && ys.all (Nat.blt · D)) = true)
    (places : matchedAbout ys U steps ms = true) (inside : withinAll D steps = true) (count : (Nat.beq U.length n && roomFor b S n M Ns) = true)
    (sizes : (Nat.beq N (Nat.add (halves steps) (Nat.mul b (M + 1))) && Nat.beq B (Nat.pow 2 b) && Nat.blt 0 N && Nat.blt (Nat.succ N) w && roomyAll w N B steps ys.length) = true)
    (about : upTo ys.length g = true) (start : force (truth ys.length g) (fun E => signsB w N E.testBit ys.length 0 (Nat.beq · A)) = true) (digits : LeadsB w N B steps ys.length A 0 Y) (are : readsAll b (halves steps) S n Ns Y = true)
    (is : T = asked (Spectrum.others D ys) (ys.map ([·])) g := by rfl) : Coefficients U D S M T Ns := by
  simp only [List.all_eq_true, Nat.beq_eq, Nat.blt_eq] at full small
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, Nat.blt_eq] at outputs
  simp only [roomFor, Bool.and_eq_true, Nat.beq_eq, Nat.ble_eq, Nat.blt_eq, List.all_eq_true, List.mem_range] at count
  simp only [Bool.and_eq_true, Nat.beq_eq, Nat.blt_eq] at sizes
  obtain ⟨rfl, ⟨len, Mn⟩, fits⟩ := count
  obtain ⟨⟨⟨⟨eN, eB⟩, N₀⟩, hw⟩, room⟩ := sizes
  obtain ⟨r, known, perm⟩ := matchedAbout_right places
  rw [Syndromes.force_true, signsB_true] at start
  obtain rfl := Nat.eq_of_beq_eq_true start
  rw [← signsOf_truth about] at digits
  obtain ⟨z, run⟩ := run_right hw N₀ room digits rfl
  rw [← likely_event outputs.1 outputs.2 g.at_ known (withinAll_right inside) perm] at run
  have one := likely_map (Polynomial.evalRingHom (-B : ℚ)) (about' D ys g.at_) Polynomial.X U 0
  simp only [Polynomial.coe_evalRingHom, Polynomial.eval_X] at one
  have two := likely_map (Int.castRingHom ℚ) (about' D ys g.at_) (-B : ℤ) U 0
  simp only [map_neg, map_natCast, eq_intCast] at two
  rw [one, ← two] at run
  have run : (2 : ℤ) ^ halves steps * likely (about' D ys g.at_) (-B : ℤ) U 0 = Y + 2 ^ N * z := by exact_mod_cast run
  -- the numbers as they are
  let Q := Digits.polyOf (whole U) ((range (2 ^ D)).filter fun v => T.all (·.at_ v) = true)
  have itself : Coefficients U D S M T ((List.range (M + 1)).map Q.coeff) := ⟨full, small, fun k hk => by simp [List.getD_eq_getElem?_getD, Nat.lt_succ_of_le hk, Q]⟩
  have value := likely_minus itself (E := about' D ys g.at_) (fun v => by rw [is, asked_about]) B
  have under : Digits.Under Q U.length S := by
    have := Digits.polyOf_under (W := whole U) (m := S) (by simpa [whole] using full) ((range (2 ^ D)).filter fun v => T.all (·.at_ v) = true)
    rwa [show (Signs.whole U).length = U.length by simp] at this
  have eB : B = 2 ^ b := eB
  have eN : N = halves steps + b * (M + 1) := eN
  refine ⟨full, small, same_digits (B := B) (q := S * B + 1) ⟨-S, 1, by ring⟩ Mn (fun k hk => (under.coeff_le k).trans_lt (by rw [eB]; exact (fits k (by omega)).1)) (fun k hk => by rw [eB]; exact (fits k (by omega)).2) ?_⟩
  -- the equation of the kernel, times 2^h
  have same := Nat.eq_of_beq_eq_true are
  rw [len] at same
  change (Y + 2 ^ halves steps * (apartOf (2 ^ b) (S * 2 ^ b + 1) U.length 0 Ns).2) % 2 ^ (halves steps + b * (M + 1)) = (2 ^ halves steps * (apartOf (2 ^ b) (S * 2 ^ b + 1) U.length 0 Ns).1) % 2 ^ (halves steps + b * (M + 1)) at same
  rw [← eN, ← eB] at same
  obtain ⟨y, hy⟩ := (Int.natCast_modEq_iff.2 (show _ ≡ _ [MOD _] from same)).dvd
  have parts := apartOf_eq B (S * B + 1) U.length Ns 0
  rw [len] at parts
  simp only [Nat.zero_add] at parts
  push_cast at parts hy
  rw [← value, ← parts]
  refine Int.dvd_of_mul_dvd_mul_left (show (2 : ℤ) ^ halves steps ≠ 0 by positivity) ⟨z - y, ?_⟩
  have unit : (2 : ℤ) ^ N = 2 ^ halves steps * (B : ℤ) ^ (M + 1) := by rw [eN, eB]; push_cast; rw [pow_add, pow_mul]
  rw [← unit]
  linear_combination run - hy
end LogicalQ.Noise.Signs
