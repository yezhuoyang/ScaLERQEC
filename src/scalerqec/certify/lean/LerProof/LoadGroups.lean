import LerProof.SyndromesGroups
import LerProof.LoadLocal
/-!
# The exact sum over all groups: the command

`exact_groups name "circuit.stim" "groups.txt"` defines `name.circuit` and `name.graph`, and has the kernel do the sum for a decoder that promises one of the
lightest corrections: `name.setting` and `name.grouped`, as `Syndromes.groups_ends` needs them.  The file has the edges of the graph, the detectors that
the table has, the detector that a closed surface does not need, the widths of the tables, and the two ends.  Nothing in it is trusted.

`exact_groups name of table "groups.txt"` does the same for a `table : Circuit` that is defined in Lean.
-/
namespace LerProof.Load
open DecoderProof
open Lean Elab Command

/-- The sum for `base.circuit`. -/
def groupSum (base : Name) (path : String) : CommandElabM Unit := do
  let start ← IO.monoMsNow
  let file : Pull (Array Edge × List (List Nat) × Array (List Nat)) := do
    unless (← Pull.next) == "groups 1" do throw <| IO.userError "another format"
    let edges ← Pull.block shortEdge
    let lines ← (List.range 5).mapM fun _ => Pull.line
    return (edges, lines, ← Pull.block some)
  let (edges, lines, hints) ← file.run (← Lines.of path)
  let [[n, K], sel, spare, [q, w, s, r, c, d], [low, high, unit, κ]] := lines | throwError "bad file"
  unless spare.length ≤ 1 do throwError "one detector at most can be left out"
  let edge := mkConst ``Edge
  let line := mkApp (mkConst ``List [0]) nat
  let numbers (a : Name) (l : List Nat) := define (base ++ a) line (natList l)
  let at_ (a : Name) := mkConst (base ++ a)
  let (_, graph) ← pieces base "edges" edge (edges.map edgeExpr) longSize
  define (base ++ `graph) (mkConst ``Graph) graph
  -- the same graph, where all observables but the first one are detectors
  let first (g : Edge) : Edge := ⟨g.w, g.D.filter (!spare.contains ·) ++ (g.L.filter (0 < ·)).map fun o => n + o - 1, g.L.filter (· = 0)⟩
  let (_, table) ← pieces base "rows" edge (edges.map (edgeExpr ∘ first)) longSize
  define (base ++ `table) (mkConst ``Graph) table
  numbers `sel sel
  numbers `part (spare ++ sel)
  numbers `places ((List.range (K - 1)).map (n + ·) ++ sel)
  define (base ++ `sizes) (mkConst ``Syndromes.Sizes) (mkAppN (mkConst ``Syndromes.Sizes.mk) #[lit q, lit w, lit s, lit r, lit c, lit d])
  define (base ++ `hints) (mkApp (mkConst ``List [0]) line) (listOf line (hints.toList.map natList))
  evaluate (base ++ `grouped) (mkAppN (mkConst ``Syndromes.groups) #[lit κ, at_ `sizes, mkApp (mkConst ``Circuit.first) (at_ `circuit), at_ `hints, at_ `places,
    at_ `table, lit K, lit low, lit high, lit unit])
  let id (a : Name) := mkIdent (`_root_ ++ base ++ a)
  let enough ← match spare with
    | [] => `(Or.inl rfl)
    | d :: _ => `(Or.inr ⟨rfl, $(Syntax.mkNatLit d), rfl⟩)
  elabCommand <| ← `(/-- What the sum is about: the circuit, the graph of the decoder, and the detectors that tell all others. -/
    theorem $(id `setting) : Syndromes.Setting $(id `circuit) $(Syntax.mkNatLit K) $(id `sel) $(id `part) $(mkIdent (if spare.isEmpty then ``false else ``true))
        $(id `places) $(id `table) $(id `graph) where
      proper := Circuit.proper_of_all (by decide +kernel)
      several := rfl
      order := by decide +kernel
      inside := by decide +kernel
      enough := $enough
      graphs := by decide +kernel
      even := by decide +kernel)
  logInfo m!"the rate is from {low}/{unit} to {high}/{unit}; {(← IO.monoMsNow) - start} ms"

elab "exact_groups " name:ident stim:str path:str : command => atomically <| withLargeProofs do
  let base := (← getCurrNamespace) ++ name.getId
  let C ← match Stim.readStim (← IO.FS.readFile stim.getString) with
    | .ok c => pure c
    | .error e => throwError "{stim}: {e}"
  loadOps base C
  groupSum base path.getString

elab "exact_groups " name:ident " of " table:ident path:str : command => atomically <| withLargeProofs do
  let base := (← getCurrNamespace) ++ name.getId
  define (base ++ `circuit) (mkConst ``Circuit) (mkConst (← liftCoreM <| realizeGlobalConstNoOverloadWithInfo table))
  groupSum base path.getString

end LerProof.Load
