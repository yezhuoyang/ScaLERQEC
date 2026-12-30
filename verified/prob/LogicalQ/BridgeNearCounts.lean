import LogicalQ.BridgeNear
/-!
# The numbers in both ends for all weights in some ranges, from files that do not need mathlib

As `Counts.of`, for `CountsNear`.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Every
open LerProof.Memory (Reach Curve CountedNear FewerNear)
open LerProof.Memory.Ways (Windowed Least)
variable {n : ℕ} {M : Every n}

/-- **The numbers in both ends**, where `x`, `p`, `a`, … are the fractions in the files with the counts -/
theorem CountsNear.of {low : List ℕ} {slack : ℕ} {reach : Reach} {spare : ℕ} {x p p' s t f g : ℚ} {a m : List ℚ}
    (odd : M.ends.distance % 2 = 1 ∧ 3 ≤ M.ends.distance ∧ 0 < M.ends.top.1 ∧ 0 < M.ends.top.2 ∧ 4 * M.ends.top.1 ≤ M.ends.top.2)
    (fair : M.weights.Fair low slack) (below : low.length ≤ 6 ∧ ∀ i < 6, low.getD i 0 ≤ M.weights.mid.getD i 0)
    (place : spare + M.weights.stages M.ends.distance 0 M.ends.distance + 2 * slack <
      M.weights.height M.ends.distance M.ends.distance + (M.ends.distance + 1) / 2 * max (M.weights.side + M.weights.side) (M.weights.steep + M.weights.level))
    (same : (x = ((reach.den : ℚ) / reach.num) ^ M.weights.top ∧ p = (M.ends.top.1 : ℚ) / M.ends.top.2 ∧ p' = (M.ends.top.1 : ℚ) / M.ends.top.2) ∧
      (a = M.ends.coefficients.map Short.value ∧ m = M.ends.leaving.map Short.value) ∧
      (s = M.ends.sets.1.value ∧ t = M.ends.sets.2.value) ∧ f = M.ends.first.value ∧ g = M.ends.second.value)
    (upper : CountedNear M.weights M.ends.distance (2 * slack) reach (Curve reach.errors ((M.ends.distance + 1) / 2) x p a) = true)
    (left : CountedNear M.weights M.ends.distance (2 * slack) { reach with errors := (M.ends.distance + 1) / 2 - 1 + M.ends.leaving.length }
      (fun N _ _ => FewerNear M.weights M.ends.distance M.ends.short (2 * slack) ((M.ends.distance + 1) / 2 - 1 + M.ends.leaving.length) m N) = true)
    (sure : LerProof.Memory.Ways.Meets M.weights M.ends.distance (M.ends.distance - 1) spare s t = true)
    (lower : Windowed M.ends.distance M.ends.window (Least M.ends.distance M.ends.four M.ends.ten f g p') = true) : M.CountsNear low slack reach spare := by
  obtain ⟨⟨rfl, rfl, rfl⟩, ⟨rfl, rfl⟩, ⟨rfl, rfl⟩, rfl, rfl⟩ := same
  exact ⟨odd, fair, below, upper, left, sure, place, lower⟩
end LogicalQ.Every
