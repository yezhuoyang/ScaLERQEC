import LogicalQ.ForRange
import LogicalQ.RangeCurve
/-!
# Both ends as formulas in `p`

The kernel counts with whole numbers: `N_k` is about `k` errors, in units of `1/L^k`.  An end in an assertion is a series with decimal numbers,

    a(p) = c₂·p²·(1 − p)^(n − 2) + c₃·p³·(1 − p)^(n − 3) + …

Here is the check that every `c_k` is at most `N_k/L^k`, or at least this for an upper end.  The last number of an upper end stands for all sets of `M + 1` or more errors.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Digits
open Finset

/-- The numbers of a lower end are small enough. -/
def lowEnds (L n M : ℕ) (lo : List ℕ) (k : ℕ) (cs : List (ℕ × ℕ)) : Bool :=
  Nat.ble (k + cs.length) (M + 1) && Nat.ble M n && (cs.zipIdx k).all fun c => Nat.ble (c.1.1 * L ^ c.2) (lo.getD c.2 0 * 10 ^ c.1.2)
/-- The numbers of an upper end are large enough, for `p ≤ α/β`. -/
def highEnds (L n M α β : ℕ) (hi : List ℕ) (k : ℕ) (cs : List (ℕ × ℕ)) : Bool :=
  Nat.beq (k + cs.length) (M + 2) && Nat.ble (M + 1) n && Nat.blt α β && ((List.range k).all fun i => Nat.beq (hi.getD i 0) 0) && Nat.ble k (M + 1) && (cs.zipIdx k).all fun c =>
    if c.2 ≤ M then Nat.ble (hi.getD c.2 0 * 10 ^ c.1.2) (c.1.1 * L ^ c.2)
    else Nat.ble (n.descFactorial (M + 1) * β ^ (n - (M + 1)) * 10 ^ c.1.2) (c.1.1 * (β - α) ^ (n - (M + 1)) * (M + 1).factorial)

theorem sum_series (g : ℕ × ℕ → ℕ → ℝ) (cs : List (ℕ × ℕ)) (k : ℕ) : ((cs.zipIdx k).map fun c => g c.1 c.2).sum = ∑ i ∈ range cs.length, g (cs.getD i (0, 0)) (k + i) := by
  induction cs generalizing k with
  | nil => rfl
  | cons c cs ih =>
    rw [List.zipIdx_cons, List.map_cons, List.sum_cons, ih, List.length_cons, sum_range_succ', add_comm]
    refine congrArg₂ _ (sum_congr rfl fun i _ => ?_) rfl
    rw [List.getD_cons_succ, Nat.add_assoc, Nat.add_comm 1 i]
theorem mem_series (cs : List (ℕ × ℕ)) (k : ℕ) {i : ℕ} (h : i < cs.length) : (cs.getD i (0, 0), k + i) ∈ cs.zipIdx k := by
  rw [List.mem_iff_getElem?]
  exact ⟨i, by rw [List.getElem?_zipIdx, List.getElem?_eq_getElem h, Option.map_some, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h]; rfl⟩

section
variable {L n M : ℕ} {p : ℝ}

theorem lowEnds_right {lo : List ℕ} {k : ℕ} {cs : List (ℕ × ℕ)} (h : lowEnds L n M lo k cs = true) (hL : 0 < L) (p0 : 0 ≤ p) (p1 : p < 1) :
    ((cs.zipIdx k).map fun c => (c.1.1 : ℝ) / 10 ^ c.1.2 * p ^ c.2 * (1 - p) ^ (n - c.2)).sum ≤ (1 - p) ^ n * ∑ i ∈ range (M + 1), (lo.getD i 0 : ℝ) * (p / L / (1 - p)) ^ i := by
  simp only [lowEnds, Bool.and_eq_true, Nat.ble_eq, List.all_eq_true] at h
  obtain ⟨⟨long, most⟩, all⟩ := h
  have q0 : 0 < 1 - p := sub_pos.2 p1
  have hL : (0 : ℝ) < L := by exact_mod_cast hL
  rw [sum_series (fun c i => (c.1 : ℝ) / 10 ^ c.2 * p ^ i * (1 - p) ^ (n - i)), mul_sum]
  have le : ∀ i ∈ range (M + 1), (1 - p) ^ n * ((lo.getD i 0 : ℝ) * (p / L / (1 - p)) ^ i) = (lo.getD i 0 : ℝ) / L ^ i * (p ^ i * (1 - p) ^ (n - i)) := fun i hi => by
    rw [mul_left_comm, shift ((Nat.lt_succ_iff.1 (mem_range.1 hi)).trans most) _ q0.ne', div_pow]; ring
  rw [sum_congr rfl le]
  have part : (range cs.length).image (k + ·) ⊆ range (M + 1) := fun i hi => by obtain ⟨j, hj, rfl⟩ := mem_image.1 hi; exact mem_range.2 (by have := mem_range.1 hj; omega)
  refine le_trans ?_ (sum_le_sum_of_subset_of_nonneg part fun i _ _ => by positivity)
  rw [sum_image fun _ _ _ _ h => Nat.add_left_cancel h]
  refine sum_le_sum fun i hi => ?_
  have := all _ (mem_series cs k (mem_range.1 hi))
  rw [mul_assoc]
  refine mul_le_mul_of_nonneg_right ?_ (by positivity)
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  exact_mod_cast this

theorem highEnds_right {α β : ℕ} {hi : List ℕ} {k : ℕ} {cs : List (ℕ × ℕ)} (h : highEnds L n M α β hi k cs = true) (hL : 0 < L) (p0 : 0 ≤ p) (p1 : p < 1) :
    (1 - p) ^ n * (∑ i ∈ range (M + 1), (hi.getD i 0 : ℝ) * (p / L / (1 - p)) ^ i + n.choose (M + 1) * L ^ (M + 1) / (1 - (α : ℝ) / β) ^ (n - (M + 1)) * (p / L / (1 - p)) ^ (M + 1)) ≤
      ((cs.zipIdx k).map fun c => (c.1.1 : ℝ) / 10 ^ c.1.2 * p ^ c.2 * (1 - p) ^ (n - c.2)).sum := by
  simp only [highEnds, Bool.and_eq_true, Nat.ble_eq, Nat.blt_eq, List.all_eq_true, Nat.beq_eq] at h
  obtain ⟨⟨⟨⟨⟨long, most⟩, less⟩, zero⟩, first⟩, all⟩ := h
  have q0 : 0 < 1 - p := sub_pos.2 p1
  have hL' : (0 : ℝ) < L := by exact_mod_cast hL
  have hβ : (0 : ℝ) < β := by exact_mod_cast Nat.zero_lt_of_lt less
  have hαβ : (0 : ℝ) < β - α := sub_pos.2 (by exact_mod_cast less)
  rw [sum_series (fun c i => (c.1 : ℝ) / 10 ^ c.2 * p ^ i * (1 - p) ^ (n - i)), mul_add, mul_sum]
  -- all numbers of the end in one list
  set U : ℕ → ℝ := fun i => if i ≤ M then (hi.getD i 0 : ℝ) / L ^ i else n.choose (M + 1) / (1 - (α : ℝ) / β) ^ (n - (M + 1)) with hU
  have left : ∑ i ∈ range (M + 1), (1 - p) ^ n * ((hi.getD i 0 : ℝ) * (p / L / (1 - p)) ^ i) + (1 - p) ^ n * (n.choose (M + 1) * L ^ (M + 1) / (1 - (α : ℝ) / β) ^ (n - (M + 1)) * (p / L / (1 - p)) ^ (M + 1)) =
      ∑ i ∈ range (M + 2), U i * (p ^ i * (1 - p) ^ (n - i)) := by
    rw [sum_range_succ _ (M + 1)]
    refine congrArg₂ _ (sum_congr rfl fun i hi => ?_) ?_
    · have := Nat.lt_succ_iff.1 (mem_range.1 hi)
      rw [mul_left_comm, shift (by omega) _ q0.ne', div_pow, hU]; dsimp only; rw [if_pos this]; ring
    · rw [mul_left_comm, shift most _ q0.ne', div_pow, hU]; dsimp only; rw [if_neg (by omega)]; field_simp
  rw [left]
  have part : (range cs.length).image (k + ·) ⊆ range (M + 2) := fun i hi => by obtain ⟨j, hj, rfl⟩ := mem_image.1 hi; exact mem_range.2 (by have := mem_range.1 hj; omega)
  rw [← sum_subset part fun i hi out => ?_, sum_image fun _ _ _ _ h => Nat.add_left_cancel h]
  · refine sum_le_sum fun i hi => ?_
    have := all _ (mem_series cs k (mem_range.1 hi))
    rw [mul_assoc]
    refine mul_le_mul_of_nonneg_right ?_ (by positivity)
    rw [hU]; dsimp only at this ⊢
    split_ifs at this ⊢ with le
    · rw [div_le_div_iff₀ (by positivity) (by positivity)]
      exact_mod_cast Nat.le_of_ble_eq_true this
    · have this := Nat.le_of_ble_eq_true this
      rw [Nat.descFactorial_eq_factorial_mul_choose] at this
      have this : n.choose (M + 1) * β ^ (n - (M + 1)) * 10 ^ (cs.getD i (0, 0)).2 ≤ (cs.getD i (0, 0)).1 * (β - α) ^ (n - (M + 1)) :=
        Nat.le_of_mul_le_mul_left (le_trans (le_of_eq (by ring)) (this.trans (le_of_eq (by ring)))) (Nat.factorial_pos (M + 1))
      have this : (n.choose (M + 1) : ℝ) * β ^ (n - (M + 1)) * 10 ^ (cs.getD i (0, 0)).2 ≤ (cs.getD i (0, 0)).1 * ((β : ℝ) - α) ^ (n - (M + 1)) := by
        rw [← Nat.cast_sub less.le]; exact_mod_cast this
      rw [show 1 - (α : ℝ) / β = (β - α) / β by field_simp, div_pow, div_div_eq_mul_div, div_le_div_iff₀ (by positivity) (by positivity)]
      exact this
  · have lt : i < k := by
      by_contra ge
      exact out (mem_image.2 ⟨i - k, mem_range.2 (by have := mem_range.1 hi; omega), by omega⟩)
    rw [hU]; dsimp only
    rw [if_pos (by omega), zero i (List.mem_range.2 lt)]; simp
end
end LogicalQ.Digits

/-! ## One value of `p` -/
namespace LogicalQ
open Noise

/-- The value of a series for a rational number, for the kernel -/
def Noise.Rate.seriesAt (p : ℚ) (n : ℕ) (cs : List (ℕ × ℕ)) (k : ℕ) : ℚ := ((cs.zipIdx k).map fun c => (c.1.1 : ℚ) / 10 ^ c.1.2 * p ^ c.2 * (1 - p) ^ (n - c.2)).sum
theorem Noise.Rate.seriesAt_right {V : Values} {x : String} {p : ℚ} (is : V.number x = p) (n : ℕ) (cs : List (ℕ × ℕ)) (k : ℕ) : (Rate.series x n cs k).at V = (Rate.seriesAt p n cs k : ℝ) := by
  rw [Rate.series_at, Rate.seriesAt, Rat.cast_list_sum, List.map_map, is]
  exact congrArg _ (List.map_congr_left fun c _ => by simp)

variable {n : ℕ} {e : Experiment n} {like : List (List Rate)}
/-- The assertion for `p = a/b`, with numbers `u/10^d` as ends -/
def Experiment.point (e : Experiment n) (name x : String) (p : ℕ × ℕ) (low high : ℕ × ℕ) : Experiment n :=
  e.within name [[.div (.num p.1 0) (.num p.2 0), .name x, .div (.num p.1 0) (.num p.2 0)]] [(.ge, .num low.1 low.2), (.le, .num high.1 high.2)]

/-- **A published value of `p` from the curve**: the kernel compares numbers, and nothing about the circuit or the decoder is needed again. -/
theorem Experiment.HoldsForRange.point (h : e.HoldsForRange like) {x : String} {N k α β : ℕ} {lows highs : List (ℕ × ℕ)}
    (ends : e.ends = [(.ge, Rate.series x N lows k), (.le, Rate.series x N highs k)]) (range : e.range = [[.num 0 0, .name x, .div (.num α 0) (.num β 0)]]) {name : String} {p low high : ℕ × ℕ}
    (allowed : (e.point name x p low high).allowed = true)
    (ok : ((p.1 / p.2 : ℚ) ≤ α / β ∧ (low.1 / 10 ^ low.2 : ℚ) ≤ Rate.seriesAt (p.1 / p.2) N lows k ∧ Rate.seriesAt (p.1 / p.2) N highs k ≤ (high.1 / 10 ^ high.2 : ℚ))) :
    (e.point name x p low high).HoldsForRange like := by
  obtain ⟨most, ge, le⟩ := ok
  have value (V : Values) (inside : (e.point name x p low high).InRange V) : V.number x = ((p.1 / p.2 : ℚ) : ℝ) := by
    have := inside _ (List.mem_singleton.2 rfl)
    simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq, Rate.at, pow_zero, div_one] at this
    push_cast; exact le_antisymm this.2.1 this.1.1
  refine h.at allowed (fun V inside r hr => ?_) fun V inside b hb => ?_
  · rw [range] at hr
    obtain rfl := List.mem_singleton.1 hr
    have pos : (0 : ℝ) ≤ V.number x := by rw [value V inside]; push_cast; positivity
    have less : V.number x ≤ (α : ℝ) / β := by rw [value V inside]; have := (Rat.cast_le (K := ℝ)).2 most; push_cast at this ⊢; exact this
    simpa [Rate.at] using ⟨⟨pos, pos.trans less⟩, less⟩
  · rw [ends]
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hb
    rcases hb with rfl | rfl
    · refine ⟨_, .head _, .inl ⟨rfl, rfl, ?_⟩⟩
      rw [Rate.seriesAt_right (value V inside)]; simp only [Rate.at]; have := (Rat.cast_le (K := ℝ)).2 ge; push_cast at this ⊢; exact this
    · refine ⟨_, .tail _ (.head _), .inr ⟨rfl, rfl, ?_⟩⟩
      rw [Rate.seriesAt_right (value V inside)]; simp only [Rate.at]; have := (Rat.cast_le (K := ℝ)).2 le; push_cast at this ⊢; exact this
end LogicalQ
