import BicycleSix.Groups
import LogicalQ.FarEnds
/-!
# Six rounds of the bicycle code [[72,12,6]]: the numbers for a lower end

`lower_right`: the probability of all errors in groups is at least `4464·p³ − 110160·p⁴ − 1300000·p⁵`, where each group counts without its most likely set.  4464 = 6 · 744: in each
of the six rounds 648 groups with 1392 sets of three errors.  `for_every_answer` puts it together with `Round.alike`: it holds for every way to answer the checks.
-/
set_option maxRecDepth 1000000
set_option linter.dupNamespace false
namespace LogicalQ.Layers.Bicycle
open Finset Far

/-- The lower end. -/
noncomputable def lower (p : ℝ) : ℝ := 4464 * p ^ 3 - 110160 * p ^ 4 - 1300000 * p ^ 5

theorem low : ∀ q < 72, col q < 2 ^ (12 + 36) := by decide +kernel

theorem shares {p : ℝ} (h0 : 0 ≤ p) : lower p ≤ 0 ∨ lower p ≤ (6 : ℕ) * (kinds.map fun k => share 6 Bicycle.groups.flatten.length p (kind k)).sum := by
  rcases le_total p (3 / 100) with h | h
  · right
    obtain ⟨h1, h2, h3, h4, h5⟩ := how_many
    rw [sum_kinds _ h5, h2, h3, h4, flat_right, h1]
    simp only [share, kind, lower]
    have key : 0 ≤ 953968 - 34129584 * p + 133005888 * p ^ 2 - 216976320 * p ^ 3 := by nlinarith [sq_nonneg (p - 3 / 100), mul_nonneg h0 (sub_nonneg.2 h), mul_nonneg h0 h0]
    have k1 : 0 ≤ p ^ 4 * (210864960 - 138661632 * p) := mul_nonneg (by positivity) (by linarith)
    have k2 : 0 ≤ p ^ 6 * (55645056 - 9296640 * p) := mul_nonneg (by positivity) (by linarith)
    have := mul_nonneg (by positivity : 0 ≤ p ^ 5) (add_nonneg (add_nonneg key k1) k2)
    norm_num
    nlinarith
  · left
    have : 0 ≤ p ^ 3 * (110160 * p + 1300000 * p ^ 2 - 4464) := mul_nonneg (by positivity) (by nlinarith)
    rw [lower]; nlinarith

open Classical in
/-- **All groups of six rounds.**  Each one has the probability of one of its sets as often as it has sets, but one. -/
theorem lower_right {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) :
    lower p ≤ ∑ k, ∑ F ∈ univ.filter (Good (Far.groups (errorAt 72 36 6) Bicycle.groups) k),
      ((#(Far.groups (errorAt 72 36 6) Bicycle.groups k) - 1 : ℕ) : ℝ) *
        (p ^ 3 * (1 - p) ^ (#(places (Far.groups (errorAt 72 36 6) Bicycle.groups) k) - 3) * chance p (places (Far.groups (errorAt 72 36 6) Bicycle.groups) k)ᶜ F) := by
  have q : 0 ≤ 1 - p := by linarith
  refine (shares h0).elim (fun h => h.trans ?_) fun h => h.trans (round.lower h0 h1 lengths look)
  exact sum_nonneg fun k _ => sum_nonneg fun F _ => mul_nonneg (Nat.cast_nonneg _) (mul_nonneg (by positivity) (chance_nonneg h0 h1 _ _))

/-- The changes of the 7 · 36 checks, and the 12 logical operators, for a set of the 648 places. -/
abbrev seenAll (T : Finset (Fin (6 * (72 + 36)))) : Bits ((6 + 1) * 36) := allChecks (6 * (72 + 36)) 36 6 (flipped 72 36 12 6 col) (ofSet T)
abbrev changedAll (T : Finset (Fin (6 * (72 + 36)))) : Bits 12 := allLogical (6 * (72 + 36)) 36 12 6 (flipped 72 36 12 6 col) (ofSet T)

open Classical in
/-- **For every way to answer**: the sets of errors and flipped results for which the answer is not what they change. -/
theorem for_every_answer {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) (answer : Bits ((6 + 1) * 36) → Option (Bits 12)) :
    lower p ≤ ∑ T ∈ univ.filter (fun T => answer (seenAll T) ≠ some (changedAll T)), chance p univ T := by
  have one : ∀ k F, Good (Far.groups (errorAt 72 36 6) Bicycle.groups) k F → ∀ a ∈ Far.groups (errorAt 72 36 6) Bicycle.groups k, ∀ b ∈ Far.groups (errorAt 72 36 6) Bicycle.groups k,
      ¬ answer (seenAll (a ∪ F)) ≠ some (changedAll (a ∪ F)) → ¬ answer (seenAll (b ∪ F)) ≠ some (changedAll (b ∪ F)) → a = b := fun k F good a ha b hb na nb => by
    by_contra ne
    have same := round.alike low good ha hb
    rw [not_not] at na nb
    refine same.2 ne ?_
    have e : some (changedAll (a ∪ F)) = some (changedAll (b ∪ F)) := by rw [← na, ← nb]; exact congrArg answer same.1
    exact Option.some.inj e
  refine (lower_right h0 h1).trans ((Far.ends (E := fun T => answer (seenAll T) ≠ some (changedAll T)) h0 h1 (round.size (R := 6)) one).trans (le_of_eq ?_))
  exact sum_congr (by congr) fun _ _ => rfl
end LogicalQ.Layers.Bicycle
