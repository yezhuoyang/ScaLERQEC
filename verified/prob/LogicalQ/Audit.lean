import LogicalQ.Example
import LogicalQ.library.Iceberg
import ScalerCore.Audit
/-!
# The axioms behind LogicalQ

`#audit` is an error if a theorem uses more than the three standard axioms of Lean.
-/
namespace LogicalQ
#audit check_sound teleport_right tries_right
#audit Circuit.pull_right Derivation.meets Example.teleport_X
#audit Iceberg.valid
end LogicalQ
