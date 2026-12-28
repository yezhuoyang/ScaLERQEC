import BicycleSix.Upper
import LogicalQ.SharpSum
/-!
# Six rounds of the bicycle code [[72,12,6]]: the upper end, for answers with the fewest errors

`upper_end` puts `sum_half` (all unseen sets), `Upper.fewest` (the cases), `Upper.sharp` (the groups with three sets) and `upper_right` (the polynomial) together, in each logic that
has the rules `Upper` of `SetRules.lean`.  The promise in it is the one of the decoder `Fewest` for 8 errors.  `for_fewest` is the sum over the sets of the 648 places.
-/
set_option maxRecDepth 1000000
namespace LogicalQ.Layers.Bicycle
open Finset Far

/-- A sum over the smallest unseen sets, for numbers `g N` that get smaller. -/
theorem sum_sizes {g : ℕ → ℝ} (pos : ∀ N, 0 ≤ g N) (down : Antitone g) :
    ∑ z ∈ (by classical exact univ.filter fun z : Bits (6 * (72 + 36)) => Smallest₁ checks6 logical6 z ∧ wt z ≤ 16), g (wt z) ≤ ∑ N ∈ range 17, sizes.getD N 0 * g N := by
  classical
  refine le_trans (le_of_eq (sum_congr (by congr) fun _ _ => rfl)) ((sum_places (sparse_right graph).2 pos).trans ((six_rounds pos down).trans (le_of_eq ?_)))
  exact sum_congr rfl fun N h => by rw [sizes_right N (mem_range.1 h)]

/-- **No unseen set has fewer than six errors and flipped results.** -/
theorem no_small (z : Bits (6 * (72 + 36))) (h : Unseen checks6 logical6 z) : 6 ≤ wt z := by
  classical
  by_contra lt
  obtain ⟨u, hu, part⟩ := h.smallest
  have le : wt u ≤ wt z := by have := wt_rest part; omega
  have down : Antitone fun N : ℕ => if N < 6 then (1 : ℝ) else 0 := fun a b ab => by
    dsimp only
    split <;> split
    · exact le_rfl
    · omega
    · exact zero_le_one
    · exact le_rfl
  have pos : ∀ N : ℕ, 0 ≤ if N < 6 then (1 : ℝ) else 0 := fun N => by split <;> norm_num
  have s := sum_sizes pos down
  have one : (1 : ℝ) ≤ ∑ z ∈ univ.filter (fun z : Bits (6 * (72 + 36)) => Smallest₁ checks6 logical6 z ∧ wt z ≤ 16), if wt z < 6 then (1 : ℝ) else 0 := by
    refine le_trans (le_of_eq ?_) (single_le_sum (f := fun z => if wt z < 6 then (1 : ℝ) else 0) (fun z _ => pos (wt z)) (mem_filter.2 ⟨mem_univ u, hu, by omega⟩))
    exact (if_pos (by omega)).symm
  have none : ∑ N ∈ range 17, (sizes.getD N 0 : ℝ) * (if N < 6 then (1 : ℝ) else 0) = 0 := by
    simp [sum_range_succ, sizes]
  have := one.trans (le_trans (le_of_eq (sum_congr (by congr) fun _ _ => rfl)) s)
  rw [none] at this
  linarith

open Classical in
/-- The sum with `15·p⁴` more for each set with six errors. -/
theorem sum_more {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1 / 4) :
    ∑ z ∈ univ.filter (fun z : Bits (6 * (72 + 36)) => Smallest₁ checks6 logical6 z ∧ wt z ≤ 16), (half p (wt z) + if wt z ≤ 6 then 15 * p ^ 4 else 0) ≤ one p + 504 * (15 * p ^ 4) := by
  rw [sum_add_distrib]
  refine add_le_add (sum_half h0 h1) ?_
  have p4 : 0 ≤ 15 * p ^ 4 := by positivity
  have down : Antitone fun N : ℕ => if N ≤ 6 then 15 * p ^ 4 else 0 := fun a b ab => by
    dsimp only
    split <;> split
    · exact le_rfl
    · omega
    · exact p4
    · exact le_rfl
  refine le_trans (le_of_eq (sum_congr (by congr) fun _ _ => rfl)) ((sum_sizes (fun N => by split <;> positivity) down).trans (le_of_eq ?_))
  simp [sum_range_succ, sizes]

/-- The groups with three sets, in all rounds. -/
def triples : Finset (Fin 6 × Fin Bicycle.groups.length) := univ ×ˢ univ.filter fun i => Bicycle.groups[i].length = 3

theorem count_threes : ∀ gs : List (List ℕ), (gs.map fun g => if g.length = 3 then (1 : ℝ) else 0).sum = (gs.countP fun g => Nat.beq g.length 3)
  | [] => by simp
  | g :: gs => by
    rw [List.map_cons, List.sum_cons, count_threes gs, List.countP_cons]
    by_cases h : g.length = 3
    · simp [h, add_comm]
    · have : Nat.beq g.length 3 = false := by rw [Bool.eq_false_iff]; exact fun e => h (Nat.eq_of_beq_eq_true e)
      simp [h, this]

theorem threes96 : (Bicycle.groups.countP fun g => Nat.beq g.length 3) = 96 := by decide +kernel

theorem triples_card : (#triples : ℝ) = 576 := by
  have : (#(univ.filter fun i : Fin Bicycle.groups.length => Bicycle.groups[i].length = 3) : ℝ) = 96 := by
    rw [card_filter, Nat.cast_sum]
    calc _ = ∑ i : Fin Bicycle.groups.length, (fun g : List ℕ => if g.length = 3 then (1 : ℝ) else 0) Bicycle.groups[i] := sum_congr rfl fun i _ => by push_cast; rfl
      _ = _ := (sum_groups Bicycle.groups fun g => if g.length = 3 then (1 : ℝ) else 0).trans (by rw [count_threes, threes96]; norm_num)
  rw [triples, card_product, card_univ, Fintype.card_fin, Nat.cast_mul, this]; norm_num

/-- **The upper end, for answers with the fewest errors**: the answer is not what the errors and flipped results change.  Nothing is promised about more than 8 errors. -/
theorem upper_end {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1 / 4) {most : (Finset (Fin (6 * (72 + 36))) → Option (Bits 12) → Prop) → ℝ → Prop} (U : Far.Upper p (Alike checks6) most)
    (promise : most (fun T c => #T ≤ 8 ∧ ¬ Least checks6 logical6 T c) 0) : most (fun T c => c ≠ some (logical6 (ofSet T))) (upper p) := by
  classical
  have p1 : p ≤ 1 := by linarith
  rcases upper_right h0 h1 with h | h
  · exact U.larger (A := fun _ _ => True) (fun _ _ _ => trivial) (U.sum (fun _ => True) univ fun T => by simp) (by rw [← powerset_univ, chance_all]; exact h)
  · have most := U.sharp (t := 8) (by norm_num) h0 p1 no_small (round.size (R := 6)) (G := triples)
      (fun k hk => by rw [round.many]; exact (mem_filter.1 (mem_product.1 hk).2).2)
      (fun k _ k' _ a ha ha' => round.group_apart ha ha')
      (fun k _ a ha b hb => round.group_alike low ha hb)
    rw [triples_card] at most
    refine U.larger (fun _ _ => id) (U.fewest h0 p1 promise (U.larger (fun _ _ => id) most (add_le_add (sum_more h0 h1) le_rfl))) (le_trans ?_ h)
    have s := sum_half h0 h1
    have s0 : 0 ≤ ∑ z ∈ univ.filter (fun z : Bits (6 * (72 + 36)) => Smallest₁ checks6 logical6 z ∧ wt z ≤ 2 * 8), half p (wt z) := sum_nonneg fun z _ => half_pos h0 _
    exact add_le_add (add_le_add (le_of_eq (by rw [first]; ring)) (pow_le_pow_left₀ (mul_nonneg (by norm_num) s0) (mul_le_mul_of_nonneg_left s (by norm_num)) 2)) le_rfl

open Classical in
/-- **For answers with the fewest errors**: the sets of errors and flipped results for which the answer is not what they change. -/
theorem for_fewest {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1 / 4) (answer : Bits ((6 + 1) * 36) → Option (Bits 12))
    (promise : ∀ T : Finset (Fin (6 * (72 + 36))), #T ≤ 8 → Least checks6 logical6 T (answer (checks6 (ofSet T)))) :
    ∑ T ∈ univ.filter (fun T => answer (checks6 (ofSet T)) ≠ some (logical6 (ofSet T))), chance p univ T ≤ upper p := by
  have p1 : p ≤ 1 := by linarith
  refine le_trans (le_of_eq (sum_congr (by congr) fun _ _ => rfl))
    (upper_end h0 h1 (.of_answer h0 p1 (answer := fun T => answer (checks6 (ofSet T))) fun _ _ e => congrArg answer e) (le_of_eq (sum_eq_zero fun T hT => ?_)))
  simp only [mem_filter, mem_univ, true_and] at hT
  obtain ⟨few, no⟩ := hT
  exact absurd (promise T few) no
end LogicalQ.Layers.Bicycle
