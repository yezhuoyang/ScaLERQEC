import CatStates.Rounds
/-!
# The first rounds of each rule

Each operation has the noise of the model, and without errors all checks are 0.
-/
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option linter.dupNamespace false
namespace LogicalQ.Noise.CatStates.Weak1
open ScalerCore ScalerCore.Clifford
def before (N : Cat) : Straight := (r₀ N).tick
theorem noise : ∀ N ∈ both, N.model.fits data (List.range 55) (before N).circuit = true := by decide +kernel
theorem quiet : ∀ N ∈ both, (asked 1).known known (before N).does [] = true := by decide +kernel
end LogicalQ.Noise.CatStates.Weak1

namespace LogicalQ.Noise.CatStates.Strong2
open ScalerCore ScalerCore.Clifford
def before (N : Cat) : Straight := ((r₀ N).then (r₁ N)).tick
theorem noise : ∀ N ∈ both, N.model.fits data (List.range 79) (before N).circuit = true := by decide +kernel
theorem quiet : ∀ N ∈ both, (asked 2).known known (before N).does [] = true := by decide +kernel
end LogicalQ.Noise.CatStates.Strong2

namespace LogicalQ.Noise.CatStates.Shor2
open ScalerCore ScalerCore.Clifford
def before (N : Cat) : Straight := ((r₀ N).then (r₁ N)).tick
theorem noise : ∀ N ∈ both, N.model.fits data (List.range 103) (before N).circuit = true := by decide +kernel
theorem quiet : ∀ N ∈ both, (asked 2).known known (before N).does [] = true := by decide +kernel
end LogicalQ.Noise.CatStates.Shor2

namespace LogicalQ.Noise.CatStates.Shor3
open ScalerCore ScalerCore.Clifford
def before (N : Cat) : Straight := (((r₀ N).then (r₁ N)).then (r₂ N)).tick
theorem noise : ∀ N ∈ both, N.model.fits data (List.range 103) (before N).circuit = true := by decide +kernel
theorem quiet : ∀ N ∈ both, (asked 3).known known (before N).does [] = true := by decide +kernel
end LogicalQ.Noise.CatStates.Shor3
