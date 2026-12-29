import CatStates.Rows4
import LogicalQ.CurveRounds
import CatStates.Curves
/-!
# The rounds of the three programs have the same noise

The table of `k` rounds is `k` times the table of one round: an error changes the results of its own round, and those of the later rounds all in the same way.  The kernel compares this once for each `k`.
After that, all events of a scheme come from one matrix (`CurveRounds.lean`).

The comparison `dᵣ` is the result of round `r` with that of the round before, and `d_k` is the end with the last round.  So `a = b` says that `d₁ = 0`.
-/
set_option maxRecDepth 1000000
set_option linter.dupNamespace false
namespace LogicalQ.Noise.CatStates
open Signs
open LerProof (Factors.Test)

/-- `dᵣ` after `k` rounds, as parities of the outputs of a table -/
def node (k r : ℕ) : List (List ℕ) := (List.range 6).map fun i => if r = 0 then [i] else if r = k then [6 * k + i] else [6 * r + i, 6 * (r - 1) + i]
/-- All comparisons, the last one first -/
def nodes (k : ℕ) : List (List (List ℕ)) := (List.range (k + 1)).reverse.map (node k)
/-- The table of one round -/
abbrev oneRound : Shares := inRound (node 1 1) (node 1 0) [[12]] rows1

theorem same1 : SameRounds rows1 (nodes 1) [[12]] oneRound 15 6 := .of_pieces 72 1 (by decide) (by decide +kernel) (by decide +kernel)
theorem same2 : SameRounds rows2 (nodes 2) [[18]] oneRound 15 6 := .of_pieces 72 2 (by decide) (by decide +kernel) (by decide +kernel)
theorem same3 : SameRounds rows3 (nodes 3) [[24]] oneRound 15 6 := .of_pieces 72 3 (by decide) (by decide +kernel) (by decide +kernel)
theorem same4 : SameRounds rows4 (nodes 4) [[30]] oneRound 15 6 := .of_pieces 72 4 (by decide) (by decide +kernel) (by decide +kernel)

/-- The table of `k` rounds -/
def rowsOf : ℕ → Shares
  | 1 => rows1
  | 2 => rows2
  | 3 => rows3
  | _ => rows4
theorem small_rows {U : Shares} {N : ℕ} (h : (U.all fun l => l.all fun a => decide (a.1 < 2 ^ N)) = true) : ∀ l ∈ U, ∀ a ∈ l, a.1 < 2 ^ N := by simpa only [List.all_eq_true, decide_eq_true_eq] using h
theorem tables : ∀ k ∈ [1, 2, 3, 4], SameRounds (rowsOf k) (nodes k) [[6 * k + 6]] oneRound 15 6 ∧ (∀ l ∈ rowsOf k, ∀ a ∈ l, a.1 < 2 ^ (6 * k + 7)) ∧ (rowsOf k).length = 72 * k :=
  List.forall_mem_cons.2 ⟨⟨same1, small_rows (by decide +kernel), by decide +kernel⟩, List.forall_mem_cons.2 ⟨⟨same2, small_rows (by decide +kernel), by decide +kernel⟩,
    List.forall_mem_cons.2 ⟨⟨same3, small_rows (by decide +kernel), by decide +kernel⟩, List.forall_mem_cons.2 ⟨⟨same4, small_rows (by decide +kernel), by decide +kernel⟩, List.forall_mem_nil _⟩⟩⟩⟩

/-- What the event `Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g)` asks for: `Z̄(q)`, the Z checks of the round `last` that the program returns (`none`: zeros), and what is left at the end -/
def forms (k : ℕ) : Option ℕ → List (List ℕ × ℕ)
  | some last => (List.replicate (k + 1) 0, 1) :: ([8, 16, 32].map fun c => ((List.range (k + 1)).reverse.map fun r => if r ≤ last then c else 0, 0)) ++ [8, 16, 32].map fun c => (c :: List.replicate k 0, 0)
  | none => (List.replicate (k + 1) 0, 1) :: [8, 16, 32].map fun c => (List.replicate (k + 1) c, 0)
/-- The event for the bits of `forms` -/
def wrong : Option ℕ → Factors.Test
  | some _ => .xor (.xor (.bit [0]) (flipsOf (.bit [1]) (.bit [2]) (.bit [3]))) (flipsOf (.bit [4]) (.bit [5]) (.bit [6]))
  | none => .xor (.bit [0]) (flipsOf (.bit [1]) (.bit [2]) (.bit [3]))
/-- **The event after `k` rounds** together with `dᵣ = 0` for the numbers `r` in `zero`, in a table with `n` places -/
def event (n k : ℕ) (zero : List ℕ) (last : Option ℕ) (Ns : List ℕ) : Asks where
  idle := n - 72 * k
  places := n
  nodes := nodes k
  free := (List.range (k + 1)).reverse.map (zero.contains ·)
  forms := forms k last
  g := wrong last
  Ns
/-- The kind of an error: on two qubits, on one qubit, or of a result -/
def kind (l : List (ℕ × ℕ)) : ℕ := if l.length = 15 then 0 else if l.length = 3 then 1 else 2
/-- `dᵣ = 0`, as six conditions -/
def zeroAt (k r : ℕ) : List Factors.Test := (node k r).map fun φ => .not (.bit φ)
/-- The event as a condition on the outputs -/
def failed (k : ℕ) (last : Option ℕ) : Factors.Test := through ((forms k last).map (about (nodes k) [[6 * k + 6]])) (wrong last)
/-- The kernel finds the numbers of all these events. -/
noncomputable def finds (b M : ℕ) (Js : List Asks) : Bool := Signs.rounds rows1 (node 1 1) (node 1 0) [[12]] 15 6 (8, 10, 15) kind b M Js

/-- **H-rounds** for the event number `i` -/
theorem found {b M : ℕ} {Js : List Asks} (h : finds b M Js = true) (i : ℕ) {n k : ℕ} {zero : List ℕ} {last : Option ℕ} {Ns : List ℕ} (which : Js[i]? = some (event n k zero last Ns)) {T : List Factors.Test}
    (is : Conditions.sameAll (Signs.asked (zeros ((List.range (k + 1)).reverse.map (zero.contains ·)) (nodes k)) ((forms k last).map (about (nodes k) [[6 * k + 6]])) (wrong last)) T = true)
    (few : k ∈ [1, 2, 3, 4] := by decide) (size : 72 * k ≤ n := by decide) : Coefficients (idle (n - 72 * k) (rowsOf k)) (6 * k + 7) 15 M T Ns := by
  obtain ⟨h1, h2, h3⟩ := tables k few
  exact .of_rounds h1 h2 h (List.mem_of_getElem? which) (by rw [List.length_append, List.length_replicate, h3]; omega) is
end LogicalQ.Noise.CatStates
