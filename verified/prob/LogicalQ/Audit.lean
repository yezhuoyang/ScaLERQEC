import LogicalQ.Block
import LogicalQ.Certificate
import LogicalQ.Example
import LogicalQ.Loop
import LogicalQ.Matrices
import LogicalQ.NoiseExample
import LogicalQ.NoiseLoops
import LogicalQ.NoiseOutputs
import LogicalQ.NoiseSmall
import LogicalQ.NoiseTable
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
#audit Iceberg.valid Iceberg.css Surface.valid Surface.weight Surface.css Surface.xzzx_valid Surface.xzzx_weight
#audit Sheet.C_commute Sheet.C_count Sheet.C_logical Sheet.C_distance Sheet.C_search Sheet.C_halves Sheet.C_copies Sheet.C_operator
#audit Sheet.C_weight Sheet.C_degree Sheet.C_css
#audit Term.word_right Term.plain_right Program.meets Meets.every Meets.on Meets.whole On.free On.certain
#audit Noise.Model.promised Noise.Model.table_right Noise.Model.short_right Noise.Model.wrong_right Noise.Model.small
#audit Noise.placed_sites Noise.Model.fits_right Noise.Model.fitsAll_right Noise.Model.outputs_right Noise.Model.table_outputs Noise.uniform_spread
#audit Noise.Example.right_promised Noise.Example.wrong_broken Noise.Example.circuit_right
end LogicalQ
