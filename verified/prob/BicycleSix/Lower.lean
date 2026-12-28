import BicycleSix.Groups
import LogicalQ.FewestSum
import Mathlib.Tactic.IntervalCases
/-!
# Six rounds of the bicycle code [[72,12,6]]: the numbers for a lower end

`lower_right`: the probability of all errors in groups is at least `4464·p³ − 110160·p⁴ − 1300000·p⁵`, where each group counts without its most likely set.  4464 = 6 · 744: in each
of the six rounds 648 groups with 1392 sets of three errors.  `lower_end` puts it together with `Round.alike`, in each logic that has the rules `Lower` of `SetRules.lean`.
It holds for every way to answer the checks: `for_every_answer` is the sum over the sets of the 648 places.
-/
set_option maxRecDepth 1000000
set_option linter.dupNamespace false
namespace LogicalQ.Layers.Bicycle
open Finset Far

/-- The lower end. -/
noncomputable def lower (p : ℝ) : ℝ := 4464 * p ^ 3 - 110160 * p ^ 4 - 1300000 * p ^ 5

/-- The sum over all groups, with three kinds. -/
theorem sum_kinds (f : ℕ → ℝ) : ∀ {ks : List ℕ}, (∀ k ∈ ks, k < 3) → (ks.map f).sum = ks.count 0 * f 0 + ks.count 1 * f 1 + ks.count 2 * f 2 := fun {ks} => by
  induction ks with
  | nil => intro _; simp
  | cons k ks ih =>
    intro h
    simp only [List.mem_cons, forall_eq_or_imp] at h
    rw [List.map_cons, List.sum_cons, ih h.2]
    obtain ⟨h, -⟩ := h
    interval_cases k <;> simp only [List.count_cons, beq_iff_eq] <;> norm_num <;> ring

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

/-- What the 252 changes of the checks say for errors at the 648 places, and which logical operators change. -/
abbrev checks6 := allChecks (6 * (72 + 36)) 36 6 (flipped 72 36 12 6 col)
abbrev logical6 := allLogical (6 * (72 + 36)) 36 12 6 (flipped 72 36 12 6 col)

/-- **The lower end, for every answer**: the answer is not what the errors and flipped results change.  Nothing is known about the decoder. -/
theorem lower_end {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) {least : (Finset (Fin (6 * (72 + 36))) → Option (Bits 12) → Prop) → ℝ → Prop} (L : Far.Lower p (Alike checks6) least) :
    least (fun T c => c ≠ some (logical6 (ofSet T))) (lower p) := by
  classical
  refine L.ends (round.size (R := 6)) (fun k F good a ha b hb => (round.alike low good ha hb).1) (fun k F good c a ha b hb na nb => ?_) fun X hX => ?_
  · by_contra ne
    rw [not_not] at na nb
    exact (round.alike low good ha hb).2 ne (Option.some.inj (na.symm.trans nb))
  · refine (lower_right h0 h1).trans (le_of_eq ?_)
    rw [sum_finset_product X univ (fun k => univ.filter (Good (Far.groups (errorAt 72 36 6) Bicycle.groups) k)) fun x => by simp [hX]]

open Classical in
/-- **For every way to answer**: the sets of errors and flipped results for which the answer is not what they change. -/
theorem for_every_answer {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) (answer : Bits ((6 + 1) * 36) → Option (Bits 12)) :
    lower p ≤ ∑ T ∈ univ.filter (fun T => answer (checks6 (ofSet T)) ≠ some (logical6 (ofSet T))), chance p univ T :=
  (lower_end h0 h1 (.of_answer h0 h1 (answer := fun T => answer (checks6 (ofSet T))) fun _ _ e => congrArg answer e)).trans (le_of_eq (sum_congr (by congr) fun _ _ => rfl))
end LogicalQ.Layers.Bicycle
