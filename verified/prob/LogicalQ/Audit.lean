import LogicalQ.Block
import LogicalQ.Certificate
import LogicalQ.Example
import LogicalQ.Hoare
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
#audit H_rec Example.loop_right
#audit Derivation.triple Triple.init Triple.meas Triple.pauli Triple.gate Triple.abort Triple.skip Triple.seq Triple.ite Triple.weaken
#audit Triple.cases Triple.never Triple.again
#audit Iceberg.valid Iceberg.css Surface.valid Surface.weight Surface.css Surface.xzzx_valid Surface.xzzx_weight
#audit Sheet.C_commute Sheet.C_count Sheet.C_logical Sheet.C_distance Sheet.C_search Sheet.C_halves Sheet.C_copies Sheet.C_operator
#audit Sheet.C_weight Sheet.C_degree Sheet.C_css
#audit Term.word_right Term.plain_right Program.meets Meets.every On.all H_lines H_short H_cases H_never
end LogicalQ
