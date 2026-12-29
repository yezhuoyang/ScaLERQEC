import LerProof.SyndromesEnds
import LerProof.LoadLocal
/-!
# The exact sum over all syndromes: the command

`exact_rate name "circuit.stim" "sum.txt"` defines `name.circuit`, `name.graph` and `name.sel`, and has the kernel do the sum: `name.sum`.  The file has
the edges of the graph, the detectors that are connected with the observable, the widths of the tables, and the two ends.  Nothing in it is trusted.

`exact_rate name of table "sum.txt"` does the same for a `table : Circuit` that is defined in Lean.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command

/-- The sum for `base.circuit`. -/
def exactSum (base : Name) (path : String) : CommandElabM Unit := do
  let start ← IO.monoMsNow
  let file : Pull (Array Edge × List Nat × List Nat × List Nat) := do
    unless (← Pull.next) == "syndromes 1" do throw <| IO.userError "another format"
    return (← Pull.block shortEdge, ← Pull.line, ← Pull.line, ← Pull.line)
  let (edges, sel, sizes, ends) ← file.run (← Lines.of path)
  let [q, w, s, r, c] := sizes | throwError "bad sizes"
  let [low, high, unit] := ends | throwError "bad ends"
  let edge := mkConst ``Edge
  let (_, graph) ← pieces base "edges" edge (edges.map edgeExpr) longSize
  define (base ++ `graph) (mkConst ``Graph) graph
  define (base ++ `sel) (mkApp (mkConst ``List [0]) nat) (natList sel)
  define (base ++ `sizes) (mkConst ``Syndromes.Sizes) (mkAppN (mkConst ``Syndromes.Sizes.mk) #[lit q, lit w, lit s, lit r, lit c])
  evaluate (base ++ `summed) (mkAppN (mkConst ``Syndromes.ok) #[mkConst (base ++ `sizes), mkConst (base ++ `circuit), mkConst (base ++ `sel),
    mkConst (base ++ `graph), lit low, lit high, lit unit])
  let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
  elabCommand <| ← `(/-- The circuit is a circuit with noise. -/
    theorem $(id `proper) : Circuit.Proper $(id `circuit) := Circuit.proper_of_all (by decide +kernel))
  elabCommand <| ← `(/-- **The sum over all syndromes**: how likely it is that every lightest correction flips something else than the errors, and how
    likely it is that some lightest correction does. -/
    theorem $(id `sum) : Syndromes.Sum $(id `circuit) $(id `sel) $(id `graph) ($(Syntax.mkNatLit low) / $(Syntax.mkNatLit unit)) ($(Syntax.mkNatLit high) / $(Syntax.mkNatLit unit)) :=
      Syndromes.ok_sound $(id `proper) $(id `summed))
  logInfo m!"the rate is from {low}/{unit} to {high}/{unit}; {(← IO.monoMsNow) - start} ms"

elab "exact_rate " name:ident stim:str path:str : command => atomically <| withLargeProofs do
  let base := (← getCurrNamespace) ++ name.getId
  let C ← match Stim.readStim (← IO.FS.readFile stim.getString) with
    | .ok c => pure c
    | .error e => throwError "{stim}: {e}"
  loadOps base C
  exactSum base path.getString

elab "exact_rate " name:ident " of " table:ident path:str : command => atomically <| withLargeProofs do
  let base := (← getCurrNamespace) ++ name.getId
  define (base ++ `circuit) (mkConst ``Circuit) (mkConst (← liftCoreM <| realizeGlobalConstNoOverloadWithInfo table))
  exactSum base path.getString

end LerProof.Load
