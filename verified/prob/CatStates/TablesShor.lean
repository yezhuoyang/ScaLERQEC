import CatStates.Rates
import CatStates.Rows4
import LogicalQ.QuickTable
/-!
# The ways through the program of Shor, and their errors

The kernel compares the errors of each way with a table, once for every `p ≤ 1/2`.
-/
set_option maxRecDepth 1000000
set_option maxHeartbeats 0
set_option linter.dupNamespace false
namespace LogicalQ.Noise.CatStates
namespace shorWays
def way0 : Straight := ((r₀ usual).then (r₁ usual)).then ((r₂ usual).then ((r₃ usual).then checks))
theorem table0 : isTableZ 4 103 way0 1 2 (after4 1 2) = true := Asked.quickAs_right (by decide +kernel)
def way1 : Straight := ((r₀ usual).then (r₁ usual)).then ((r₂ usual).then (nothing.then checks))
theorem table1 : isTableZ 3 103 way1 1 2 (after3 1 2) = true := Asked.quickAs_right (by decide +kernel)
def way2 : Straight := ((r₀ usual).then (r₁ usual)).then (nothing.then checks)
theorem table2 : isTableZ 2 103 way2 1 2 (after2 1 2) = true := Asked.quickAs_right (by decide +kernel)
end shorWays
end LogicalQ.Noise.CatStates
