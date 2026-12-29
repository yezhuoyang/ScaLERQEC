import CatStates.Averages
import CatStates.Lookup
import CatStates.WaysStrong
import CatStates.WaysWeak
import CatStates.WaysShor
/-!
# From the sums of the kernel to the logical error rate

What the files about `ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ]` have in common, for each `p = a/b`: each way through the program is a line of the derivation, and H-ways adds them up.
-/
set_option maxRecDepth 1000000
set_option linter.dupNamespace false
namespace LogicalQ.Noise.CatStates
open ScalerCore ScalerCore.Clifford
open LerProof (Factors.Test Factors.Within)

/-- `f ← Lookup(u[3..5])` and `g ← Lookup(u[3..5] ⊕ s[3..5])` -/
def lookups : List Decoded := [⟨"f", ["u"], 3, 5⟩, ⟨"g", ["u", "s"], 3, 5⟩]
/-- `Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g)`: the operator `Z₀·Z₁·Z₂` with all three bits -/
def comparison : Compared := ⟨[⟨0, false, true⟩, ⟨1, false, true⟩, ⟨2, false, true⟩], 7, false⟩
/-- What is known at the beginning: the six checks are 1, and `Z̄(q) = (−1)^x`. -/
abbrev startZ (x : Bool) : Start := before.at 1 [x]

theorem word_is (name : String) (takes : List String) (bits : String → List Bool) : Decoded.word ⟨name, takes, 3, 5⟩ bits =
    word ((takes.map fun x => (bits x).getD 3 false).foldr xor false) ((takes.map fun x => (bits x).getD 4 false).foldr xor false) ((takes.map fun x => (bits x).getD 5 false).foldr xor false) := by
  show Nat.ofBits (n := 3) _ = _
  simp [Nat.ofBits, Fin.foldr_succ, word]
  ring
/-- The event of the text is the one that the kernel has. -/
theorem happens_is (D : ℕ → Option ℕ) (x : Bool) (b v : List Bool) : RateCalls.Happens lookups D "u" "s" 6 comparison x b v ↔ fails D x b v := by
  have ones : Experiment.ones 7 3 = [0, 1, 2] := by decide +kernel
  unfold RateCalls.Happens fails lookups
  simp only [List.mapM_cons, List.mapM_nil, word_is, List.map_cons, List.map_nil, List.foldr_cons, List.foldr_nil, Bool.xor_false, if_true, show ("s" = "u") = False by simp, if_false, List.length_cons, List.length_nil,
    comparison, ones, List.getD_eq_getElem?_getD, List.getElem?_take, List.getElem?_drop, show (3 : ℕ) < 6 by decide, show (4 : ℕ) < 6 by decide, show (5 : ℕ) < 6 by decide]
  generalize D (word (b[3]?.getD false) (b[4]?.getD false) (b[5]?.getD false)) = f
  generalize D (word (b[3]?.getD false ^^ b[6 + 3]?.getD false) (b[4]?.getD false ^^ b[6 + 4]?.getD false) (b[5]?.getD false ^^ b[6 + 5]?.getD false)) = g
  cases f with
  | none => simp
  | some f =>
    cases g with
    | none => simp
    | some g => simp; cases v[0]?.getD false <;> cases x <;> cases f.testBit 0 <;> cases g.testBit 0 <;> simp

/-- **H-sum** for one way: from the sum of the kernel to the line of the derivation -/
theorem way_line {n : ℕ} {e : RateCalls 31 7 n} (noise : e.noise = gates) (names : (e.answers, e.gives, e.left) = (lookups, "u", "s")) (hD : Answers e.decoder.decoder) {P : Plan} {i : ℕ} {way : Straight} {K : List (List Factors.Test × Bool)}
    (is : (P.followed checks).paths[i]? = some (way, K)) {o : Outs} (agree : RateCalls.agrees o 7 roundReads lastReads e.tree [] [] = true) {k a b : ℕ} (hk : k ≤ 4) (hb : 0 < b) (hn : 3 ≤ n) (T : Checked k n way)
    {C : LerProof.Circuit} (table : isTableZ k n way a b C = true) {w tests : List Factors.Test} {low high : ℚ} (h : isWay o K k w tests = true) (ends : Factors.Within C tests low high) {V : Values} (hV : at_ a b V)
    {low' high' : Rate} (least : low'.at V ≤ (low : ℝ)) (most : (high : ℝ) ≤ high'.at V) :
    e.fact roundReads lastReads comparison startZ ((P.followed checks).run (sums 4)) V (.way i [(.ge, low'), (.le, high')]) := by
  simp only [Prod.mk.injEq] at names
  refine RateCalls.H_way (way := (way, Plan.decided (sums 4) K)) (by rw [Plan.paths_run, List.getElem?_map, is]; rfl) least most fun x ψ hψ => ?_
  have := way_ends hD hk hb hn T table h ends hV (x := x) hψ
  have same : (fun (r : ℕ → Bool) (v : List Bool) => Plan.decided (sums 4) K r = true ∧ e.Fails roundReads lastReads comparison (startZ x).length x r v) =
      fun r v => Plan.decided (sums 4) K r = true ∧ fails e.decoder.decoder x (o.at r) v := by
    funext r v
    rw [RateCalls.Fails, names.1, names.2.1, names.2.2, ← RateCalls.agrees_right (r := r) (fun _ h => absurd h List.not_mem_nil) agree]
    exact propext (and_congr_right fun _ => happens_is ..)
  rw [RateCalls.chance, noise, same]
  exact this

end LogicalQ.Noise.CatStates
