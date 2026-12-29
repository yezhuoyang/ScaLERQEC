import CatStates.Rounds
import CatStates.Programs
import CatStates.Shor
/-!
# The program Shor is its circuit beside the noise

The kernel goes through the program, with its decisions and its counter, and compares it with the rounds of `Rounds.lean`.
-/
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option linter.dupNamespace false
namespace LogicalQ.Noise.CatStates
/-- Until two rounds in a row agree, at most four -/
def Shor : Prop := Rule Checked.Shor.program Checked.Shor.spec Checked.Shor.counted Checked.Shor.code1 2 4
theorem shorRule : Shor := ⟨Checked.Shor.meets, Checked.Shor.counted_right, Checked.Shor.bound1, rfl⟩

theorem shor_runs : ∀ N ∈ both, Checked.Shor.counted.Runs 6 ((shor N).run (bits 3)) := by
  have : ∀ N ∈ both, (shor N).isOfFast Checked.Shor.counted 6 (bits 3) = true := by decide +kernel
  exact fun N hN => Plan.isOfFast_right (this N hN)
end LogicalQ.Noise.CatStates
