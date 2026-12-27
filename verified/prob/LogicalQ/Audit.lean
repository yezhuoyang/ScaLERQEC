import LogicalQ.Block
import LogicalQ.Example
import LogicalQ.Loop
import LogicalQ.Matrices
import LogicalQ.library.Iceberg
import LogicalQ.library.Surface
import ScalerCore.Audit
/-!
# The axioms behind LogicalQ

`#audit` is an error if a theorem uses more than the three standard axioms of Lean.
-/
namespace LogicalQ
#audit check_sound teleport_right tries_right
#audit Circuit.pull_right Derivation.meets Example.teleport_X Example.branches_right
#audit Circuit.H_is Circuit.S_is Circuit.CX_is Circuit.CZ_is Circuit.X_is Circuit.Y_is Circuit.Z_is Circuit.S_DAG_is Circuit.CY_is Circuit.SWAP_is
#audit Circuit.SQRT_X_is Circuit.SQRT_X_DAG_is Circuit.SQRT_Y_is Circuit.SQRT_Y_DAG_is Circuit.C_XYZ_is Circuit.C_ZYX_is
#audit Circuit.fix_is Circuit.prepare_is
#audit Turn.meets Example.loop_right
#audit Iceberg.valid Surface.valid Surface.xzzx_valid
#audit Sheet.valid Sheet.Far.search Sheet.Far.halves Sheet.Far.cover
#audit Meets.on Meets.whole On.free On.certain
end LogicalQ
