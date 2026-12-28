import LerProof.EveryStrip
import LerProof.Derives
import LerProof.Project
/-!
# Independent errors on the edges of a graph, as an experiment

Each edge of a graph is an error with a given probability, independently of the others.  The decoder gets the places where
an odd number of errors ends (`Net.experiment`).  Nothing here knows a circuit or the program of a decoder, so both ends for
every distance can start from this file.
-/
namespace LerProof
open DecoderProof

namespace Net
variable (N : Net)

/-- The graph as a decoder gets it: the places of each edge without the two sides, and observable `0` at the near side. -/
def graph : Graph := (List.range N.m).map fun i =>
  { w := N.w i, D := [N.u i, N.v i].filter (· < N.n), L := if N.inc i N.near then [0] else [] }

/-- **The experiment**: edge `i` is a flip with probability `ps[i]`, independently.  The decoder gets the places where an odd
number of flips ends, and `L(T)` says whether an odd number of them is at the near side. -/
noncomputable def experiment {ps : List Rat} (law : Law ps) : Experiment where
  Error := Choice
  E := Ex ps
  one := Ex_const ps 1
  add := Ex_add ps
  mono := Ex_mono law
  seen := N.graph.syndrome
  flips := N.graph.observables

variable {N}

theorem graph_length : N.graph.length = N.m := by simp [graph]

theorem names : Names N.graph N id fun _ => false where
  count := graph_length.symm
  inj _ _ _ _ := id
  weight i h := by simp [graph]
  dets i h := by
    simp only [graph, List.getElem_map, List.getElem_range, Edge.dets, spot, id, Nat.one_shiftLeft]
    by_cases hu : N.u i < N.n <;> by_cases hv : N.v i < N.n <;> simp [hu, hv, DecoderProof.flips]
  obs i h := by
    simp only [graph, List.getElem_map, List.getElem_range, Edge.obs, Bool.and_false, Bool.xor_false]
    split <;> simp [DecoderProof.flips]

theorem par_none (m : Nat) : (par m fun _ => false) = false := by
  induction m with
  | zero => rfl
  | succ m ih => simp only [par, ih, Bool.xor_false]

theorem seen_lt (e : Choice) : N.graph.syndrome e < 2 ^ N.n := by
  refine Nat.lt_pow_two_of_testBit _ fun k hk => ?_
  rw [Graph.syndrome_eq]
  refine (testBit_pick (c := fun _ => false) fun i hi => ?_).trans (par_none _)
  simp only [graph, List.getElem_map, List.getElem_range, Edge.dets]
  by_cases hu : N.u i < N.n <;> by_cases hv : N.v i < N.n <;>
    simp [hu, hv, DecoderProof.flips, Nat.testBit_xor, Nat.testBit_two_pow] <;> omega

end Net

end LerProof
