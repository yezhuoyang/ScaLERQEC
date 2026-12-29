import LogicalQ.AverageCalls
import CatStates.Noise
import CatStates.Runs
import CatStates.First
import CatStates.Sums
/-!
# From the sums of the kernel to the mean number of rounds

What the files about `𝔼[ rounds ]` have in common, for each `p = a/b`.
-/
set_option maxRecDepth 1000000
set_option linter.dupNamespace false
namespace LogicalQ.Noise.CatStates
open ScalerCore ScalerCore.Clifford
open LerProof (Factors.Test Factors.Within)

/-- The first `k` bits of a table -/
def first (k : ℕ) (C : LerProof.Circuit) : LerProof.Circuit := { C with detectors := C.detectors.take k, observables := [] }
/-- The table `C` has the errors of this circuit for `p = a/b`. -/
noncomputable def isTable (k n : ℕ) (c : Straight) (a b : ℕ) (C : LerProof.Circuit) : Bool :=
  (asked k).sameAs n (known.at 0 []) c.given c.circuit [] [("p", 1, 1, 1)] (15 * a) 15 a b (15 * b) (first (6 * k) C)
/-- `p = a/b`, and `data` are the seven qubits of the block. -/
def at_ (a b : ℕ) (V : Values) : Prop := data.Fits V ∧ V.number "p" = a / b

theorem ends {N : Cat} {k n a b : ℕ} (hb : 0 < b) {c : Straight} (noise : N.model.fits data (List.range n) c.circuit = true) (quiet : (asked k).known known c.does [] = true) {C : LerProof.Circuit} (table : isTable k n c a b C = true)
    {tests : List Factors.Test} {low high : ℚ} (w : Factors.Within C tests low high) (bits_same : sameBits C (first (6 * k) C) tests = true) (small : within (asked k).bits.length tests = true)
    (three : (bits 3).take (asked k).bits.length = (bits k).take (asked k).bits.length) {V : Values} (hV : at_ a b V) {ψ : Clifford.State} (hψ : (beside N n).start.Of n ψ) :
    low ≤ (Deciding.ends c).chance N.model V (List.range n) n (beside N n).start ψ [] (fun r _ => allFor (bits 3) tests r = true) ∧
      (Deciding.ends c).chance N.model V (List.range n) n (beside N n).start ψ [] (fun r _ => allFor (bits 3) tests r = true) ≤ high := by
  have T : c.Table (beside N n) data known (asked k) [("p", 1, 1, 1)] (15 * a) 15 a b (15 * b) (first (6 * k) C) := ⟨rfl, noise, table, quiet⟩
  have hb' : (b : ℝ) ≠ 0 := by exact_mod_cast hb.ne'
  refine T.chance hV.1 (t := a / b) ?_ (by positivity) le_rfl (by push_cast; field_simp) w bits_same small (Plan.allFor_first small three) hψ
  intro x hx
  obtain rfl := List.mem_singleton.1 hx
  refine ⟨one_pos, ?_⟩
  show V.number "p" = _
  rw [hV.2]; simp

/-- What is known at the beginning: the six checks are 1. -/
abbrev start : Start := known.at 0 []
/-- A round has 24 results, and these four give each check. -/
def roundReads : ℕ × List (List ℕ) := (24, (List.range 6).map fun i => (List.range 4).map fun j => 4 * place i + j)

/-- The assertion says `x ≤ p ≤ x`, and the number `x` is `a/b`. -/
theorem at_right {V : Values} {a b : ℕ} {x : Rate} (sets : data.Fits V) (range : ∀ r ∈ [[x, .name "p", x]], (r.map (·.at V)).Pairwise (· ≤ ·)) (value : x.at V = a / b) : at_ a b V := ⟨sets, by
  have h := range _ (List.mem_singleton.2 rfl)
  simp only [List.map_cons, List.map_nil, List.pairwise_cons, List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq] at h
  have e : (Rate.name "p").at V = V.number "p" := rfl
  rw [e] at h
  exact (le_antisymm h.2.1 h.1.1).trans value⟩

/-- `CatGates` allows p ≤ 3/4. -/
theorem gates_allowed {V : Values} {a b : ℕ} (p : V.number "p" = a / b) (small : (a / b : ℝ) ≤ 3 / 4) : gates.InRange V := by
  have : (0 : ℝ) ≤ a / b := by positivity
  simp [Model.InRange, Model.numbers, Model.tables, gates, Rate.at, p, this, small]
/-- `CatGatesTo1` allows p ≤ 1. -/
theorem one_allowed {V : Values} {a b : ℕ} (p : V.number "p" = a / b) (small : (a / b : ℝ) ≤ 1) : gatesTo1.InRange V := by
  have : (0 : ℝ) ≤ a / b := by positivity
  simp [Model.InRange, Model.numbers, Model.tables, gatesTo1, Rate.at, p, this, small]

end LogicalQ.Noise.CatStates
