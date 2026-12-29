import CatStates.Rounds
import CatStates.Programs
import CatStates.AdaptiveStrong
/-!
# The program AdaptiveStrong is its circuit beside the noise

The kernel goes through the program, with its decisions and its counter, and compares it with the rounds of `Rounds.lean`.
-/
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option linter.dupNamespace false
namespace LogicalQ.Noise.CatStates
/-- A third round if the first two differ -/
def AdaptiveStrong : Prop := Rule Checked.AdaptiveStrong.program Checked.AdaptiveStrong.spec Checked.AdaptiveStrong.counted Checked.AdaptiveStrong.code1 2 3
theorem adaptiveStrong : AdaptiveStrong := ⟨Checked.AdaptiveStrong.meets, Checked.AdaptiveStrong.counted_right, Checked.AdaptiveStrong.bound1, rfl⟩

theorem strong_runs : ∀ N ∈ both, Checked.AdaptiveStrong.counted.Runs 6 ((strong N).run (bits 3)) := by
  have : ∀ N ∈ both, (strong N).isOfFast Checked.AdaptiveStrong.counted 6 (bits 3) = true := by decide +kernel
  exact fun N hN => Plan.isOfFast_right (this N hN)
end LogicalQ.Noise.CatStates
