import LogicalQ.BridgeEvery
/-!
# The numbers in both ends, from files that do not need mathlib

What the kernel counts for the ends of a memory is only about whole numbers and fractions.  So each count can stand in a file of its own that imports only LerProof: this needs about one
gigabyte less, and no time to read mathlib.  Such a file has the fractions as its own definitions, and `Counts.of` takes its theorem if they are those of the memory.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Every
open LerProof.Memory (Reach Counted Curve Fewer)
open LerProof.Memory.Ways (Windowed Least)
variable {n : ℕ} {M : Every n}

/-- **The numbers in both ends**, where `x`, `p`, `a`, … are the fractions in the files with the counts -/
theorem Counts.of {reach : Reach} {spare : ℕ} {x p p' s t f g : ℚ} {a m : List ℚ}
    (odd : M.ends.distance % 2 = 1 ∧ 3 ≤ M.ends.distance ∧ 0 < M.ends.top.1 ∧ 0 < M.ends.top.2 ∧ 4 * M.ends.top.1 ≤ M.ends.top.2)
    (same : (x = ((reach.den : ℚ) / reach.num) ^ M.weights.top ∧ p = (M.ends.top.1 : ℚ) / M.ends.top.2 ∧ p' = (M.ends.top.1 : ℚ) / M.ends.top.2) ∧
      (a = M.ends.coefficients.map Short.value ∧ m = M.ends.leaving.map Short.value) ∧
      (s = M.ends.sets.1.value ∧ t = M.ends.sets.2.value) ∧ f = M.ends.first.value ∧ g = M.ends.second.value)
    (upper : Counted M.weights M.ends.distance reach (Curve reach.errors ((M.ends.distance + 1) / 2) x p a) = true)
    (left : Counted M.weights M.ends.distance { reach with errors := (M.ends.distance + 1) / 2 - 1 + M.ends.leaving.length }
      (fun N _ _ => Fewer M.weights M.ends.distance M.ends.short ((M.ends.distance + 1) / 2 - 1 + M.ends.leaving.length) m N) = true)
    (sure : LerProof.Memory.Ways.Meets M.weights M.ends.distance (M.ends.distance - 1) spare s t = true)
    (lower : Windowed M.ends.distance M.ends.window (Least M.ends.distance M.ends.four M.ends.ten f g p') = true) : M.Counts reach spare := by
  obtain ⟨⟨rfl, rfl, rfl⟩, ⟨rfl, rfl⟩, ⟨rfl, rfl⟩, rfl, rfl⟩ := same
  exact ⟨odd, upper, left, sure, lower⟩
end LogicalQ.Every
