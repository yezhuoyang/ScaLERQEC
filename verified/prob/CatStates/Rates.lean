import CatStates.Averages
import LogicalQ.EveryRate
import CatStates.Lookup
/-!
# From the sums of the kernel to the logical error rate

What the files about `ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ]` have in common, for each `p = a/b`: each way through the program is a line of the derivation, and H-ways adds them up.
-/
set_option maxRecDepth 1000000
set_option linter.dupNamespace false
namespace LogicalQ.Noise.CatStates
open ScalerCore ScalerCore.Clifford
open LerProof (Factors.Test Factors.Within)

deriving instance DecidableEq for Compared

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

/-- **What the decoder answers** for each of the eight syndromes, from its promise `{ s = ∂T } ↦ { c = L(T) }` for T with at most one error: 100, 010 and 110 are those of the errors that change `Z̄(q)`. -/
theorem lookup_table : ∀ x ∈ ([0, 1, 1, 1, 0, 0, 0, 0] : List ℕ).zipIdx, Checked.Lookup.tabled.decoder x.2 = some x.1 := by
  have h := Checked.Lookup.answers
  intro x hx
  simp only [List.zipIdx_cons, List.zipIdx_nil, List.mem_cons, List.not_mem_nil, or_false] at hx
  rcases hx with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  exacts [h false false false, h true false false, h false true false, h true true false, h false false true, h true false true, h false true true, h true true true]

/-- The decoder in DecoderIR keeps its promise for this code: `∀ T, |T| ≤ 1: { s = ∂T } ↦ { c = L(T) }`. -/
def Lookup : Prop := Checked.Lookup.tabled.promising.Right Checked.Lookup.board.graph (Checked.Lookup.written.corrected 1 Checked.Lookup.board)
theorem lookup : Lookup := Checked.Lookup.corrects_errors (B := Checked.Lookup.board) (turns := 22) (by decide +kernel) (by decide +kernel) Checked.Lookup.sized

/-- The checks at the end measure the six checks of the block. -/
def FinalChecks : Prop := Checked.Checks.program.Meets Checked.Checks.spec
theorem finalChecks : FinalChecks := Checked.Checks.meets

/-- Conditions in another order -/
theorem within_order {C : LerProof.Circuit} {T T' : List Factors.Test} {low high : ℚ} (h : Conditions.sameAll T T' = true) (w : Factors.Within C T low high) : Factors.Within C T' low high := by
  have e : LerProof.Factors.chance C T = LerProof.Factors.chance C T' := by
    unfold LerProof.Factors.chance
    congr 1; funext s l
    have : (T.all fun a => a.at_ (s + 2 ^ C.detectors.length * l)) = T'.all fun a => a.at_ (s + 2 ^ C.detectors.length * l) := by
      simp only [at_eq]; exact Conditions.sameAll_holds _ h
    rw [this]
  exact ⟨e ▸ w.low, e ▸ w.high⟩

/-- **The table for `p = 1/2` is one for every `p ≤ 1/2`.** -/
theorem table_every {k n bits : ℕ} {c : Straight} {rows : List (List (ℕ × ℕ))} (h : isTableZ k n c 1 2 (after bits rows 1 2) = true) {a b : ℕ} (ha : 0 < a) (hab : 2 * a ≤ b) : isTableZ k n c a b (after bits rows a b) = true := by
  have e : (split k (after bits rows 1 2)).scaled a (15 * b) = split k (after bits rows a b) := by
    simp [split, after, LerProof.Circuit.scaled, LerProof.Syndromes.louder, List.map_map, Function.comp_def]
  have every := Asked.sameAs_every h ha hab (d := 15 * b) (by omega)
  rw [e] at every
  exact every

/-- **The way number `i` through the program**: after `k` rounds it is at the end, its circuit is `way`, its errors are those of the table `rows`, and `tests` say for the kernel that a run takes this way and that the event happens. -/
structure OnWay (n : ℕ) (tree : Calls) (P : Plan) (i k : ℕ) (way : Straight) (rows : List (List (ℕ × ℕ))) (tests : List Factors.Test) : Prop where
  is : ∃ o K w, RateCalls.agrees o 7 roundReads lastReads tree [] [] = true ∧ (P.followed checks).paths[i]? = some (way, K) ∧ isWay o K k w tests = true
  few : k ≤ 4
  block : 3 ≤ n
  fits : Checked k n way
  table : isTableZ k n way 1 2 (after (6 * k + 6) rows 1 2) = true

/-- **H-sum** for one way: from the sum of the kernel to the line of the derivation -/
theorem H_way_sum {n : ℕ} {e : RateCalls 31 7 n} {P : Plan} {i k : ℕ} {way : Straight} {rows : List (List (ℕ × ℕ))} {tests : List Factors.Test} {V : Values} (on : OnWay n e.tree P i k way rows tests) (told : e.fact roundReads lastReads comparison startZ ((P.followed checks).run (sums 4)) V (.answers 3 [0, 1, 1, 1, 0, 0, 0, 0]))
    {a b : ℕ} (ha : 0 < a) (hab : 2 * a ≤ b) {C : LerProof.Circuit} {low high : ℚ} (sum : Factors.Within C tests low high) (hV : at_ a b V) {low' high' : Rate} (least : low'.at V ≤ (low : ℝ)) (most : (high : ℝ) ≤ high'.at V)
    (noise : e.noise = gates := by rfl) (names : (e.answers, e.gives, e.left) = (lookups, "u", "s") := by rfl) (errors : C = after (6 * k + 6) rows a b := by rfl) :
    e.fact roundReads lastReads comparison startZ ((P.followed checks).run (sums 4)) V (.way i [(.ge, low'), (.le, high')]) := by
  obtain ⟨⟨o, K, w, agree, is, h⟩, hk, hn, T, table⟩ := on
  subst errors
  have hD : Answers e.decoder.decoder := by
    intro a b c
    have := told.2
    simp only [List.zipIdx_cons, List.zipIdx_nil, List.forall_mem_cons] at this
    obtain ⟨h0, h1, h2, h3, h4, h5, h6, h7, -⟩ := this
    cases a <;> cases b <;> cases c
    exacts [h0, h4, h2, h6, h1, h5, h3, h7]
  simp only [Prod.mk.injEq] at names
  refine RateCalls.H_way (way := (way, Plan.decided (sums 4) K)) (by rw [Plan.paths_run, List.getElem?_map, is]; rfl) least most fun x ψ hψ => ?_
  have := way_ends hD hk (by omega) hn T (table_every table ha hab) h sum hV (x := x) hψ
  have same : (fun (r : ℕ → Bool) (v : List Bool) => Plan.decided (sums 4) K r = true ∧ e.Fails roundReads lastReads comparison (startZ x).length x r v) =
      fun r v => Plan.decided (sums 4) K r = true ∧ fails e.decoder.decoder x (o.at r) v := by
    funext r v
    rw [RateCalls.Fails, names.1, names.2.1, names.2.2, show (startZ x).length = 7 from rfl, ← RateCalls.agrees_right (r := r) (fun _ h => absurd h List.not_mem_nil) agree]
    exact propext (and_congr_right fun _ => happens_is ..)
  rw [RateCalls.chance, noise, same]
  exact this

/-- `Z̄(q)` is about the block. -/
theorem comparison_small {n : ℕ} (h : 3 ≤ n) : ∀ a ∈ comparison.operator, a.qubit < n := by
  have : ∀ a ∈ comparison.operator, a.qubit < 3 := by decide
  exact fun a ha => (this a ha).trans_le h

end LogicalQ.Noise.CatStates
