import BicycleSix.Upper
import BicycleSix.Lower
import LogicalQ.SharpSum
/-!
# Six rounds of the bicycle code [[72,12,6]]: the upper end, for answers with the fewest errors

`for_fewest` puts `sum_half` (all unseen sets), `fewest_sum_of` (the cases), `sharp_first` (the groups with three sets) and `upper_right` (the polynomial) together.  The promise in it
is the one of the decoder `Fewest` for 8 errors, said about sets of the 648 places.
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

open Classical in
/-- **For answers with the fewest errors**: the sets of errors and flipped results for which the answer is not what they change.  Nothing is promised about more than 8 errors. -/
theorem for_fewest {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1 / 4) (answer : Bits ((6 + 1) * 36) → Option (Bits 12))
    (promise : ∀ T : Finset (Fin (6 * (72 + 36))), #T ≤ 8 → ∃ C : Finset (Fin (6 * (72 + 36))), answer (checks6 (ofSet T)) = some (logical6 (ofSet C)) ∧
      checks6 (ofSet C) = checks6 (ofSet T) ∧ ∀ T' : Finset (Fin (6 * (72 + 36))), checks6 (ofSet T') = checks6 (ofSet T) → #C ≤ #T') :
    ∑ T ∈ univ.filter (fun T => answer (checks6 (ofSet T)) ≠ some (logical6 (ofSet T))), chance p univ T ≤ upper p := by
  have p1 : p ≤ 1 := by linarith
  rcases upper_right h0 h1 with h | h
  · refine le_trans ?_ h
    rw [← chance_all p (univ : Finset (Fin (6 * (72 + 36)))), powerset_univ]
    exact sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun T _ _ => chance_nonneg h0 p1 _ _
  · have most := sharp_first (t := 8) (by norm_num) h0 p1 answer no_small (round.size (R := 6)) (G := triples)
      (fun k hk => by rw [round.many]; exact (mem_filter.1 (mem_product.1 hk).2).2)
      (fun k _ k' _ a ha ha' => round.group_apart ha ha')
      (fun k _ a ha b hb => round.group_alike low ha hb)
    rw [triples_card] at most
    have most := most.trans (add_le_add (sum_more h0 h1) le_rfl)
    refine (fewest_sum_of h0 p1 answer promise most).trans (le_trans ?_ h)
    have s := sum_half h0 h1
    have s0 : 0 ≤ ∑ z ∈ univ.filter (fun z : Bits (6 * (72 + 36)) => Smallest₁ checks6 logical6 z ∧ wt z ≤ 2 * 8), half p (wt z) := sum_nonneg fun z _ => half_pos h0 _
    exact add_le_add (add_le_add (le_of_eq (by rw [first]; ring)) (pow_le_pow_left₀ (mul_nonneg (by norm_num) s0) (mul_le_mul_of_nonneg_left s (by norm_num)) 2)) le_rfl
end LogicalQ.Layers.Bicycle
