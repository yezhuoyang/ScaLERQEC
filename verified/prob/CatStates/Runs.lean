import CatStates.Rounds
import CatStates.Programs
/-!
# The programs are the circuits beside the noise

The kernel goes through each program, with its decisions and its counter, and compares it with the rounds of `Rounds.lean`.
-/
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option linter.dupNamespace false
namespace LogicalQ.Noise.CatStates
theorem strong_runs : ∀ N ∈ both, Checked.AdaptiveStrong.counted.Runs 6 ((strong N).run (bits 3)) := by
  have : ∀ N ∈ both, (strong N).isOfFast Checked.AdaptiveStrong.counted 6 (bits 3) = true := by decide +kernel
  exact fun N hN => Plan.isOfFast_right (this N hN)
theorem weak_runs : ∀ N ∈ both, Checked.AdaptiveWeak.counted.Runs 6 ((weak N).run (bits 3)) := by
  have : ∀ N ∈ both, (weak N).isOfFast Checked.AdaptiveWeak.counted 6 (bits 3) = true := by decide +kernel
  exact fun N hN => Plan.isOfFast_right (this N hN)
theorem shor_runs : ∀ N ∈ both, Checked.Shor.counted.Runs 6 ((shor N).run (bits 3)) := by
  have : ∀ N ∈ both, (shor N).isOfFast Checked.Shor.counted 6 (bits 3) = true := by decide +kernel
  exact fun N hN => Plan.isOfFast_right (this N hN)
end LogicalQ.Noise.CatStates
