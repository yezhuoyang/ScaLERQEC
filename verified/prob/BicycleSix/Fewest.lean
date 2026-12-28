import BicycleSix.Upper
import LogicalQ.FewestSum
/-!
# Six rounds of the bicycle code [[72,12,6]]: the upper end, for answers with the fewest errors

`for_fewest` puts `sum_half` (all unseen sets), `fewest_sum` (the cases) and `upper_right` (the polynomial) together.  The promise in it is the one of the decoder `Fewest` for 8
errors, said about sets of the 648 places.
-/
set_option maxRecDepth 1000000
namespace LogicalQ.Layers.Bicycle
open Finset Far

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
  · refine (fewest_sum h0 p1 answer promise).trans (le_trans ?_ h)
    have s := sum_half h0 h1
    have s0 : 0 ≤ ∑ z ∈ univ.filter (fun z : Bits (6 * (72 + 36)) => Smallest₁ checks6 logical6 z ∧ wt z ≤ 2 * 8), half p (wt z) := sum_nonneg fun z _ => half_pos h0 _
    exact add_le_add (add_le_add s (pow_le_pow_left₀ (mul_nonneg (by norm_num) s0) (mul_le_mul_of_nonneg_left s (by norm_num)) 2)) le_rfl
end LogicalQ.Layers.Bicycle
