import LerProof.EveryStrip
import LerProof.Ends
/-!
# `matching` keeps its promise on these graphs, for every distance

`EveryStrip` bounds a probability for every decoder whose answer comes from a smallest set of flips.  Here this is no
premise any more, but a line of the derivation: `matching_spec` is one triple about the program of `matching`, for every
graph that fits into its memory, and the graphs of the repetition code and of the rotated surface code are such graphs.

    { T ← flips ; s := ∂T } c ← matching(s) { ℙ[ c ≠ ⊥ ∧ c ≠ L(T) ] ≤ … }

The end is a line of the logic of `Derives`: H-sum and H-weaken bound how likely the flips are for which some smallest set
flips another value (`Net.Bad`), and H-promise says that for all others the answer of the program is `⊥` or `L(T)`.

**Not proved here**: that a circuit or a program has these flips `T`, these changes `∂T` and this `L(T)`, see `EveryStrip`.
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

/-- If all edges weigh 1, none joins both sides, and the memory is large enough, then the program is ready for the graph. -/
theorem ready {long : Nat} (unit : ∀ i < N.m, N.w i = 1) (place : ∀ i < N.m, N.u i < N.n ∨ N.v i < N.n)
    (fits : 13 * N.m + 5 * N.n + long + 11 < 2 ^ 30) : Checker.ready N.graph N.n long = true := by
  simp only [Checker.ready, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq, graph_length]
  refine ⟨fun g hg => ?_, by omega⟩
  simp only [graph, List.mem_map, List.mem_range] at hg
  obtain ⟨i, hi, rfl⟩ := hg
  refine ⟨⟨?_, ?_⟩, ?_⟩
  · have := place i hi
    by_cases hu : N.u i < N.n <;> by_cases hv : N.v i < N.n <;> simp [hu, hv] ; omega
  · simp only [unit i hi]; decide
  · simp only [Edge.obs]; split <;> decide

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

/-- **From a bound for the graph to a bound for the program.**  H-promise with the promise of `matching`, H-weaken and
H-sum. -/
theorem matching_end {long : Nat} (ready : Checker.ready N.graph N.n long = true) {ps : List Rat} (law : Law ps)
    {q : Rat} (bound : Pr ps (N.Bad 0) ≤ q) (propose : Nat → List Nat) :
    Derives (matching N.graph N.n long propose) (N.experiment law) (N.experiment law).otherAnswer .le q := by
  refine .promise_spec (A := (N.experiment law).agree N.graph) (matching_computes N.graph N.n long propose) (matching_spec ready)
    (fun T _ => seen_lt T)
    (fun T same c is ⟨answer, other⟩ => is.elim answer fun ⟨x, best, e⟩ => other (e.trans (congrArg _ (same x best)))) ?_
  have bound : (N.experiment law).ℙ (N.Bad 0) ≤ q := bound
  refine .upper (s := .eq) nofun (fun T _ not => ?_) (.sum _) bound
  obtain ⟨x, not⟩ := Classical.not_forall.1 not
  obtain ⟨best, other⟩ := Classical.not_imp.1 not
  exact ambiguous_bad names T ⟨x, best, other⟩

/-- With at least two levels, no edge joins both sides. -/
theorem _root_.LerProof.Leveled.place {d f g b s : Nat} (L : Leveled N d f g b s) (ok : N.Ok) (hd : d ≠ 1) :
    ∀ i < N.m, N.u i < N.n ∨ N.v i < N.n := by
  intro i hi
  have hu := ok.u_le i hi
  have hv := ok.v_le i hi
  have ne := ok.loopless i hi
  have no : N.joins i N.near N.far ≠ true := fun h => hd (L.far ▸ L.first_level _ (L.first_all i N.far h))
  rw [ne_eq, Net.joins_iff] at no
  simp only [near, far] at *
  omega

end Net

/-- **The repetition code with `d` qubits and `r` rounds, decoded by `matching`**, for every `d` and `r` that fit into the
memory of its program (13 places for each flip, 5 for each check in each of the `r + 1` rounds, and `long` for what a
program outside proposes).  Each qubit flips before each round with probability at most `p ≤ 1 / 100`, and so does each
result.  Then the answer is another value than the flip of `Z̄` with probability at most `3/5 r (100 p) ^ k / 3 ^ d`,
where `2 k ≤ d + 1`. -/
theorem repetition_matching (d r k long : Nat) (hd : 2 ≤ d) (hk : 2 * k ≤ d + 1) {p : Rat} (hp : 0 ≤ p) (small : 100 * p ≤ 1)
    {ps : List Rat} (law : Law ps) (hps : ∀ i, ps.getD i 0 ≤ p)
    (fits : 13 * ((2 * d - 1) * r) + 5 * ((d - 1) * (r + 1)) + long + 11 < 2 ^ 30) (propose : Nat → List Nat) :
    Derives (matching (repetition (d - 1) r).graph (repetition (d - 1) r).n long propose) ((repetition (d - 1) r).experiment law)
      ((repetition (d - 1) r).experiment law).otherAnswer .le (3 / 5 * r * (100 * p) ^ k / 3 ^ d) := by
  refine Net.matching_end (Net.ready (fun _ _ => rfl) ((repetitionLevels (d - 1) r).place (repetition_ok (d - 1) r) (by omega)) ?_)
    law (repetition_bad d r k (by omega) hk hp small law hps) propose
  show 13 * ((2 * (d - 1) + 1) * r) + 5 * ((d - 1) * (r + 1)) + long + 11 < 2 ^ 30
  rwa [show 2 * (d - 1) + 1 = 2 * d - 1 by omega]

/-- **The rotated surface code with odd `d` and `r` rounds, decoded by `matching`**, for every `d` and `r` that fit into the
memory of its program.  Each data qubit is flipped by `X` before each round with probability at most `p ≤ 1 / 169`, and so
is each result of a check `Z`.  Then the answer is another value than the flip of `Z̄` with probability at most
`4/13 r d (169 p) ^ k / 2 ^ d`, where `2 k ≤ d + 1`. -/
theorem surface_matching (d r k long : Nat) (hd : 2 ≤ d) (odd : d % 2 = 1) (hk : 2 * k ≤ d + 1) {p : Rat} (hp : 0 ≤ p)
    (small : 169 * p ≤ 1) {ps : List Rat} (law : Law ps) (hps : ∀ i, ps.getD i 0 ≤ p)
    (fits : 13 * ((3 * d ^ 2 - 1) / 2 * r) + 5 * ((d ^ 2 - 1) / 2 * (r + 1)) + long + 11 < 2 ^ 30) (propose : Nat → List Nat) :
    Derives (matching (surface (d / 2) r).graph (surface (d / 2) r).n long propose) ((surface (d / 2) r).experiment law)
      ((surface (d / 2) r).experiment law).otherAnswer .le (4 / 13 * r * d * (169 * p) ^ k / 2 ^ d) := by
  refine Net.matching_end (Net.ready (fun _ _ => rfl) ((surfaceLevels (d / 2) r).place (surface_ok (d / 2) r) (by omega)) ?_)
    law (surface_bad d r k odd hk hp small law hps) propose
  show 13 * (Rotated.block (d / 2) * r) + 5 * (Rotated.checks (d / 2) * (r + 1)) + long + 11 < 2 ^ 30
  obtain ⟨h, rfl⟩ : ∃ h, d = 2 * h + 1 := ⟨d / 2, by omega⟩
  have sq : (2 * h + 1) ^ 2 = 2 * (2 * h * (h + 1)) + 1 := by rw [Nat.pow_two]; grind
  rw [show (2 * h + 1) / 2 = h by omega]
  rwa [sq, show (3 * (2 * (2 * h * (h + 1)) + 1) - 1) / 2 = Rotated.block h by
      simp only [Rotated.block, Rotated.checks, ← Nat.pow_two]; rw [sq]; omega,
    show (2 * (2 * h * (h + 1)) + 1 - 1) / 2 = Rotated.checks h by simp only [Rotated.checks]; omega] at fits

end LerProof
