import LerProof.LoadExact
import LerProof.LoadSymptoms
import LerProof.Show
/-!
# Statements that are still to be proved

Some circuits are not covered by the certificates.  These commands define what a statement about such a circuit needs, so
that a person or an AI agent can write the proof:

* `stim_circuit name "circuit.stim"`: the circuit `name.circuit`;
* `matching_graph name "file"`: the graph `name.graph`, one line `weight | detectors | observables` for each edge;
* `decoder_tables name "file"`: the list `name.tables` with the answers of a decoder, one table for each observable.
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

elab "decoder_tables " name:ident path:str : command => atomically do
  let base := (← getCurrNamespace) ++ name.getId
  let lines := ((← IO.FS.readFile path.getString).splitOn "\n").filter (·.trimAscii.toString ≠ "")
  define (base ++ `tables) (mkApp (mkConst ``List [0]) nat) (natList (lines.map fun l => hex l.trimAscii.toString))

end LerProof.Load
