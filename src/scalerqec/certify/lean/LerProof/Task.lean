import LerProof.LoadSymptoms
import LerProof.Show
/-!
# A circuit and a graph on their own

* `stim_circuit name "circuit.stim"`: the circuit `name.circuit`;
* `matching_graph name "file"`: the graph `name.graph`, one line `weight | detectors | observables` for each edge.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command

elab "stim_circuit " name:ident stim:str : command => atomically do
  let base := (← getCurrNamespace) ++ name.getId
  let C ← match Stim.readStim (← IO.FS.readFile stim.getString) with
    | .ok C => pure C
    | .error e => throwError "{stim}: {e}"
  loadOps base C

elab "matching_graph " name:ident path:str : command => atomically do
  let base := (← getCurrNamespace) ++ name.getId
  let (_, graph) ← pieces base "edges" (mkConst ``Edge) ((← readGraph path).map edgeExpr) longSize
  define (base ++ `graph) (mkConst ``Graph) graph

end LerProof.Load
