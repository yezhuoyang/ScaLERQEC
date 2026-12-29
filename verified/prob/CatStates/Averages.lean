import CatStates.Runs
import CatStates.First
/-!
# The mean number of rounds, for the three rules

From the numbers of the kernel to the assertion about the program.
-/
set_option maxRecDepth 1000000
set_option linter.dupNamespace false
namespace LogicalQ.Noise.CatStates
open ScalerCore ScalerCore.Clifford
open LerProof (Factors.Test Factors.Within)

theorem adds (N : Cat) : (r₀ N).adds = 1 ∧ (r₁ N).adds = 1 ∧ (r₂ N).adds = 1 ∧ (r₃ N).adds = 1 := ⟨rfl, rfl, rfl, rfl⟩
attribute [local irreducible] r₀ r₁ r₂ r₃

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

/-- **The strong rule**: `2 + ℙ[ the first two rounds differ ]` -/
theorem strong_mean {N : Cat} (hN : N ∈ both) {a b : ℕ} (hb : 0 < b) {C : LerProof.Circuit} (table : isTable 2 79 (Strong2.before N) a b C = true) {low high : ℚ} (w : Factors.Within C [differs 0 1] low high)
    (same : sameBits C (first 12 C) [differs 0 1] = true) :
    Checked.AdaptiveStrong.counted.Mean (beside N 79) ((strong N).run (bits 3)) (at_ a b) .ge (fun _ => ((2 + low : ℚ) : ℝ)) ∧
      Checked.AdaptiveStrong.counted.Mean (beside N 79) ((strong N).run (bits 3)) (at_ a b) .le (fun _ => ((2 + high : ℚ) : ℝ)) := by
  have both := fun V (hV : at_ a b V) ψ (hψ : (beside N 79).start.Of 79 ψ) => Plan.mean_ends (S := beside N 79) (P := strong N) (V := V) (strong_fine N hN) hψ (qs := [(low, high), (0, 0)])
    (.cons (.inr (ends hb (Strong2.noise N hN) (Strong2.quiet N hN) table w same (by decide) (by decide) hV hψ)) (.cons (.inl rfl) .nil))
  constructor
  · refine ⟨rfl, rfl, strong_runs N hN, fun V _ hV ψ hψ => le_trans (le_of_eq ?_) (both V hV ψ hψ).1⟩
    congr 1; simp [strong, Plan.begins, Plan.visits, nothing, Straight.then, adds N]; try ring
  · refine ⟨rfl, rfl, strong_runs N hN, fun V _ hV ψ hψ => le_trans (both V hV ψ hψ).2 (le_of_eq ?_)⟩
    congr 1; simp [strong, Plan.begins, Plan.visits, nothing, Straight.then, adds N]; try ring

/-- **The weak rule**: `1 + ℙ[ the first round is not 0 ]` -/
theorem weak_mean {N : Cat} (hN : N ∈ both) {a b : ℕ} (hb : 0 < b) {C : LerProof.Circuit} (table : isTable 1 55 (Weak1.before N) a b C = true) {low high : ℚ} (w : Factors.Within C [nonzero 0] low high)
    (same : sameBits C (first 6 C) [nonzero 0] = true) :
    Checked.AdaptiveWeak.counted.Mean (beside N 55) ((weak N).run (bits 3)) (at_ a b) .ge (fun _ => ((1 + low : ℚ) : ℝ)) ∧
      Checked.AdaptiveWeak.counted.Mean (beside N 55) ((weak N).run (bits 3)) (at_ a b) .le (fun _ => ((1 + high : ℚ) : ℝ)) := by
  have both := fun V (hV : at_ a b V) ψ (hψ : (beside N 55).start.Of 55 ψ) => Plan.mean_ends (S := beside N 55) (P := weak N) (V := V) (weak_fine N hN) hψ (qs := [(low, high), (0, 0), (0, 0), (0, 0)])
    (.cons (.inr (ends hb (Weak1.noise N hN) (Weak1.quiet N hN) table w same (by decide) (by decide) hV hψ)) (.cons (.inl rfl) (.cons (.inl rfl) (.cons (.inl rfl) .nil))))
  constructor
  · refine ⟨rfl, rfl, weak_runs N hN, fun V _ hV ψ hψ => le_trans (le_of_eq ?_) (both V hV ψ hψ).1⟩
    congr 1; simp [weak, Plan.begins, Plan.visits, nothing, Straight.then, adds N]
  · refine ⟨rfl, rfl, weak_runs N hN, fun V _ hV ψ hψ => le_trans (both V hV ψ hψ).2 (le_of_eq ?_)⟩
    congr 1; simp [weak, Plan.begins, Plan.visits, nothing, Straight.then, adds N]

/-- **Shor's rule**: `2 + ℙ[ rounds 1 and 2 differ ] + ℙ[ rounds 1 and 2 differ, and rounds 2 and 3 ]` -/
theorem shor_mean {N : Cat} (hN : N ∈ both) {a b : ℕ} (hb : 0 < b) {C C' : LerProof.Circuit} (table : isTable 2 103 (Shor2.before N) a b C = true) (table' : isTable 3 103 (Shor3.before N) a b C' = true) {low high low' high' : ℚ}
    (w : Factors.Within C [differs 0 1] low high) (w' : Factors.Within C' [differs 0 1, differs 1 2] low' high') (same : sameBits C (first 12 C) [differs 0 1] = true)
    (same' : sameBits C' (first 18 C') [differs 0 1, differs 1 2] = true) :
    Checked.Shor.counted.Mean (beside N 103) ((shor N).run (bits 3)) (at_ a b) .ge (fun _ => ((2 + low + low' : ℚ) : ℝ)) ∧
      Checked.Shor.counted.Mean (beside N 103) ((shor N).run (bits 3)) (at_ a b) .le (fun _ => ((2 + high + high' : ℚ) : ℝ)) := by
  have both := fun V (hV : at_ a b V) ψ (hψ : (beside N 103).start.Of 103 ψ) => Plan.mean_ends (S := beside N 103) (P := shor N) (V := V) (shor_fine N hN) hψ (qs := [(low, high), (low', high'), (0, 0), (0, 0)])
    (.cons (.inr (ends hb (Shor2.noise N hN) (Shor2.quiet N hN) table w same (by decide) (by decide) hV hψ)) (.cons (.inr (ends hb (Shor3.noise N hN) (Shor3.quiet N hN) table' w' same' (by decide) (by decide) hV hψ))
      (.cons (.inl rfl) (.cons (.inl rfl) .nil))))
  constructor
  · refine ⟨rfl, rfl, shor_runs N hN, fun V _ hV ψ hψ => le_trans (le_of_eq ?_) (both V hV ψ hψ).1⟩
    congr 1; simp [shor, Plan.begins, Plan.visits, nothing, Straight.then, adds N]; try ring
  · refine ⟨rfl, rfl, shor_runs N hN, fun V _ hV ψ hψ => le_trans (both V hV ψ hψ).2 (le_of_eq ?_)⟩
    congr 1; simp [shor, Plan.begins, Plan.visits, nothing, Straight.then, adds N]; try ring

end LogicalQ.Noise.CatStates
