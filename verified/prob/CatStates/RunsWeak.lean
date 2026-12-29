import CatStates.Rounds
import CatStates.Programs
import CatStates.AdaptiveWeak
/-!
# The program AdaptiveWeak is its circuit beside the noise

The kernel goes through the program, with its decisions and its counter, and compares it with the rounds of `Rounds.lean`.
-/
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option linter.dupNamespace false
namespace LogicalQ.Noise.CatStates
/-- A second round if a check is violated -/
def AdaptiveWeak : Prop := Rule Checked.AdaptiveWeak.program Checked.AdaptiveWeak.spec Checked.AdaptiveWeak.counted Checked.AdaptiveWeak.code1 1 2
theorem adaptiveWeak : AdaptiveWeak := ⟨Checked.AdaptiveWeak.meets, Checked.AdaptiveWeak.counted_right, Checked.AdaptiveWeak.bound1, rfl⟩

theorem weak_runs : ∀ N ∈ both, Checked.AdaptiveWeak.counted.Runs 6 ((weak N).run (bits 3)) := by
  have : ∀ N ∈ both, (weak N).isOfFast Checked.AdaptiveWeak.counted 6 (bits 3) = true := by decide +kernel
  exact fun N hN => Plan.isOfFast_right (this N hN)
end LogicalQ.Noise.CatStates
