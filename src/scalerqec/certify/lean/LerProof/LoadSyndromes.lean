import LerProof.SyndromesEnds
import LerProof.LoadLocal
/-!
# The exact sum over all syndromes: the command

`exact_rate name "circuit.stim" "sum.txt"` defines `name.circuit`, `name.graph` and `name.sel`, and has the kernel do the sum: `name.sum`.  The file has
the edges of the graph, the detectors that are connected with the observable, the widths of the tables, and the two ends.  Nothing in it is trusted.

If the line of the ends has a fourth number `κ`, the ends hold for all corrections that weigh at most `κ` more than a lightest one: `name.near`.

`exact_rate name of table "sum.txt"` does the same for a `table : Circuit` that is defined in Lean.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command

/-- The sum for `base.circuit`. -/
def exactSum (base : Name) (path : String) : CommandElabM Unit := do
  let start ← IO.monoMsNow
  let file : Pull (Array Edge × List Nat × List Nat × List Nat × Array (List Nat)) := do
    unless (← Pull.next) == "syndromes 2" do throw <| IO.userError "another format"
    return (← Pull.block shortEdge, ← Pull.line, ← Pull.line, ← Pull.line, ← Pull.block some)
  let (edges, sel, sizes, ends, hints) ← file.run (← Lines.of path)
  let [q, w, s, r, c, d] := sizes | throwError "bad sizes"
  let low :: high :: unit :: near := ends | throwError "bad ends"
  let edge := mkConst ``Edge
  let (_, graph) ← pieces base "edges" edge (edges.map edgeExpr) longSize
  define (base ++ `graph) (mkConst ``Graph) graph
  define (base ++ `sel) (mkApp (mkConst ``List [0]) nat) (natList sel)
  define (base ++ `sizes) (mkConst ``Syndromes.Sizes) (mkAppN (mkConst ``Syndromes.Sizes.mk) #[lit q, lit w, lit s, lit r, lit c, lit d])
  let line := mkApp (mkConst ``List [0]) nat
  define (base ++ `hints) (mkApp (mkConst ``List [0]) line) (hints.toList.foldr (fun x l => mkApp3 (mkConst ``List.cons [0]) line (natList x) l) (mkApp (mkConst ``List.nil [0]) line))
  let check := if let κ :: _ := near then mkApp (mkConst ``Syndromes.close) (lit κ) else mkConst ``Syndromes.ok
  evaluate (base ++ `summed) (mkAppN check #[mkConst (base ++ `sizes), mkConst (base ++ `circuit), mkConst (base ++ `hints), mkConst (base ++ `sel),
    mkConst (base ++ `graph), lit low, lit high, lit unit])
  let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
  elabCommand <| ← `(/-- The circuit is a circuit with noise. -/
    theorem $(id `proper) : Circuit.Proper $(id `circuit) := Circuit.proper_of_all (by decide +kernel))
  if let κ :: _ := near then
    elabCommand <| ← `(/-- **The sum over all syndromes**, for all corrections that weigh at most `κ` more than a lightest one: how likely it is that each of
      them flips something else than the errors, and how likely it is that one of them does. -/
      theorem $(id `near) : Syndromes.Near $(id `circuit) $(id `sel) $(id `graph) $(Syntax.mkNatLit κ) ($(Syntax.mkNatLit low) / $(Syntax.mkNatLit unit))
          ($(Syntax.mkNatLit high) / $(Syntax.mkNatLit unit)) := Syndromes.close_sound $(id `proper) $(id `summed))
  else elabCommand <| ← `(/-- **The sum over all syndromes**: how likely it is that every lightest correction flips something else than the errors, and how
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
