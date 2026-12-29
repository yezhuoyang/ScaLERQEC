import CatStates.Rounds
import CatStates.Checks
import LogicalQ.DecisionRates
/-!
# The logical error rate of the three rules (arXiv:2208.05601)

The assertion is about three calls:

    (q, u ← Shor(q)) ∥ CatGates(p, data)
    (q, s ← Checks(q)) ∥ nothing
    f ← Lookup(u[3..5]),  g ← Lookup(u[3..5] ⊕ s[3..5])
    ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ]

`u` are the results that count.  As in the paper, the decoder gets once more what is left on the checks after its correction: this needs the checks without noise.  At the beginning `Z̄(q) = (−1)^x`.
-/
set_option maxRecDepth 1000000
set_option linter.dupNamespace false
namespace LogicalQ.Noise.CatStates
open ScalerCore ScalerCore.Clifford
open LerProof (Factors.Test Factors.Within)
open Conditions

/-! ## What has to be read -/

/-- The six checks are 1 at the beginning, and `Z̄(q) = Z₀·Z₁·Z₂` is `(−1)^x`. -/
def before : SignSums := known ++ [([⟨0, false, true⟩, ⟨1, false, true⟩, ⟨2, false, true⟩], ⟨1, false⟩)]
def besideZ (n : ℕ) (x : Bool) : Setting := ⟨gates, List.range n, n, before.at 1 [x]⟩
/-- `Z̄(q)`: the event is about this operator in the final state. -/
def operators : List Product := [[⟨0, false, true⟩, ⟨1, false, true⟩, ⟨2, false, true⟩]]

/-- **`Checks(q) ∥ nothing`**: the same six measurements, each one a line without noise, `MPP[ideal]` -/
def checks : Straight where
  given := known.map fun P => [.measure false P.1]
  circuit := known.map fun P => .line (.op .MPP [P.1.map (·.qubit)] true)
  does := known.map fun P => { first := [.measure false P.1] }
  is := rfl
/-- The plan `P`, and then `a` wherever it ends -/
def _root_.LogicalQ.Plan.followed (a : Straight) : Plan → Plan
  | .ends b => .ends (b.then a)
  | .decide b tests yes no => .decide b tests (yes.followed a) (no.followed a)
/-- What the two programs return together: the bits `u` of the first one, which has `z` results, and then the results `s` of the checks -/
def returned (u : List LogicalQ.Cond) (z : ℕ) : List LogicalQ.Cond := u ++ Checked.Checks.s.map (·.later z)

/-- Three bits as a number, the first one is the lowest -/
def word (a b c : Bool) : ℕ := a.toNat + 2 * b.toNat + 4 * c.toNat
/-- **`Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g)`**, where `f ← D(u[3], u[4], u[5])` and `g ← D(u[3] ⊕ s[3], u[4] ⊕ s[4], u[5] ⊕ s[5])` are the answers of the decoder for the Z checks.
`b` are the bits `u[0..5]`, `s[0..5]` that the program returns, and `v[0]` says whether `Z̄(q)` is −1 in the final state.  Without an answer it counts, too. -/
def fails (D : ℕ → Option ℕ) (x : Bool) (b v : List Bool) : Prop :=
  let u i := b.getD i false
  let s i := b.getD (6 + i) false
  match D (word (u 3) (u 4) (u 5)), D (word (u 3 ^^ s 3) (u 4 ^^ s 4) (u 5 ^^ s 5)) with
  | some f, some g => (v.getD 0 false ^^ x ^^ f.testBit 0 ^^ g.testBit 0) = true
  | _, _ => True

/-- What the decoder answers for each syndrome: the errors on one qubit give all seven of them, and three of them change `Z̄(q)`. -/
def Answers (D : ℕ → Option ℕ) : Prop := ∀ a b c : Bool, D (word a b c) = some ((a || b || c) ^^ c).toNat

/-! ## The event for the kernel -/

def sums (k : ℕ) : List (List ℕ) := (List.range k).flatMap fun r => (List.range 6).map fun i => (List.range 4).map fun j => 7 + 24 * r + 4 * place i + j
/-- After `k` rounds: the checks of each round, those of `Checks` compared with the last round, and `Z̄(q)` in the final state compared with the beginning -/
def ending (k : ℕ) : Asked :=
  { bits := sums k ++ (List.range 6).map fun i => (7 + 24 * k + i) :: (sums k).getD (6 * (k - 1) + i) [], parts := [⟨[0], [6], []⟩], event := .unequal 0 }
/-- What `Checks` returns after `k` rounds, as bits of `ending k` -/
def left (k : ℕ) : List Factors.Test := (List.range 6).map fun i => .bit [6 * k + i, 6 * (k - 1) + i]

def flipsOf (a b c : Factors.Test) : Factors.Test := .xor (.not (.and (.not (.not (.and (.not a) (.not b)))) (.not c))) c
theorem flipsOf_holds (f : ℕ → Bool) (a b c : Factors.Test) : holdsFor f (flipsOf a b c) = ((holdsFor f a || holdsFor f b || holdsFor f c) ^^ holdsFor f c) := by
  simp only [flipsOf, holdsFor]; cases holdsFor f a <;> cases holdsFor f b <;> cases holdsFor f c <;> rfl
/-- The event, where the program returns `w` -/
def failing (k : ℕ) (w : List Factors.Test) : Factors.Test :=
  let U i := w.getD i (.bit [])
  let P i : Factors.Test := .xor (w.getD (6 + i) (.bit [])) (U i)
  .xor (.xor (.bit [6 * k + 6]) (flipsOf (U 3) (U 4) (U 5))) (flipsOf (P 3) (P 4) (P 5))

theorem failing_right {D : ℕ → Option ℕ} (hD : Answers D) {x : Bool} {f : ℕ → Bool} {k : ℕ} {w : List Factors.Test} {v : List Bool} (logical : f (6 * k + 6) = (v.getD 0 false ^^ x)) :
    fails D x (w.map (holdsFor f)) v ↔ holdsFor f (failing k w) = true := by
  have W (i : ℕ) : (w.map (holdsFor f)).getD i false = holdsFor f (w.getD i (.bit [])) := by
    rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_map]
    cases w[i]? <;> rfl
  have P (i : ℕ) : holdsFor f (.xor (w.getD (6 + i) (.bit [])) (w.getD i (.bit []))) = (holdsFor f (w.getD i (.bit [])) ^^ holdsFor f (w.getD (6 + i) (.bit []))) := by
    rw [holdsFor, Bool.xor_comm]
  have Z : holdsFor f (.bit [6 * k + 6]) = (v.getD 0 false ^^ x) := by simp [holdsFor, xorOf, logical]
  have low (b : Bool) : b.toNat.testBit 0 = b := by cases b <;> rfl
  unfold fails failing
  simp only [W, hD _ _ _, low]
  rw [holdsFor, holdsFor, flipsOf_holds, flipsOf_holds, P 3, P 4, P 5, Z]

/-- What the kernel checks for one way through the program: what it returns there (`w`), and that the conditions of the certificate are the decisions on this way and the event. -/
def isWay (o : Outs) (K : List (List Factors.Test × Bool)) (k : ℕ) (w tests : List Factors.Test) : Bool :=
  (o.under (Plan.onRuns (sums 4) K)).any (fun l => l.length = w.length && (l.zip w).all fun x => alike x.1 (folded (onResults (ending k).bits x.2))) &&
    within (6 * k + 6) w && within (6 * k) (Plan.conditions K) && within (6 * k + 7) tests && sameAll (Plan.conditions K ++ [failing k w]) tests

theorem lengths : ∀ k ≤ 4, (ending k).bits.length = 6 * k + 6 ∧ (sums 4).take (6 * k) = (ending k).bits.take (6 * k) := by decide
theorem start_length (n : ℕ) (x : Bool) : (besideZ n x).start.length = 7 := rfl
theorem start_logical (n : ℕ) (x : Bool) : ((besideZ n x).start.map (·.2)).getD 6 false = x := by cases x <;> rfl

theorem ending_logical {k : ℕ} (hk : k ≤ 4) (r : ℕ → Bool) (v : List Bool) : (ending k).bit r v (6 * k + 6) = (v.getD 0 false ^^ r 6) := by
  unfold Asked.bit
  rw [(lengths k hk).1, if_neg (by omega), Nat.sub_self]
  simp [xorOf, ending]

theorem way_right {D : ℕ → Option ℕ} (hD : Answers D) {o : Outs} {K : List (List Factors.Test × Bool)} {k : ℕ} (hk : k ≤ 4) {w tests : List Factors.Test} (h : isWay o K k w tests = true)
    {x : Bool} (r : ℕ → Bool) (hr : r 6 = x) (v : List Bool) :
    (Plan.decided (sums 4) K r = true ∧ fails D x (o.at r) v) ↔ tests.all (holdsFor ((ending k).bit r v)) = true := by
  obtain ⟨len, first⟩ := lengths k hk
  simp only [isWay, Bool.and_eq_true] at h
  obtain ⟨⟨⟨⟨returns, small⟩, small'⟩, -⟩, same⟩ := h
  -- below the final state, a bit of the table is a sum of results
  have low {m : ℕ} (hm : m ≤ 6 * k + 6) {bits : List (List ℕ)} (as : bits.take m = (ending k).bits.take m) {a : Factors.Test} {l : List Factors.Test} (hl : within m l = true) (ha : a ∈ l) :
      holdsFor (fun j => xorOf (bits.getD j []) r) a = holdsFor ((ending k).bit r v) a :=
    holdsFor_congr fun φ hφ j hj => by
      have hj : j < m := by simpa using List.all_eq_true.1 (List.all_eq_true.1 (List.all_eq_true.1 hl a ha) φ hφ) j hj
      rw [Asked.bit, if_pos (by rw [len]; omega), List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD]
      have := congrArg (·[j]?) as
      simp only [List.getElem?_take, if_pos hj] at this
      rw [this]
  rw [← sameAll_holds _ same, List.all_append, Bool.and_eq_true, List.all_cons, List.all_nil, Bool.and_true, ← Plan.conditions_right]
  have e : allFor (sums 4) (Plan.conditions K) r = (Plan.conditions K).all (holdsFor ((ending k).bit r v)) := all_same fun a ha => low (by omega) first small' ha
  rw [← e]
  refine and_congr_right fun hK => ?_
  rw [Plan.conditions_right] at hK
  obtain ⟨l, hl, all⟩ := Option.any_eq_true _ _ |>.1 returns
  rw [Outs.under_right (Plan.onRuns_right hK) hl]
  simp only [Bool.and_eq_true, decide_eq_true_eq] at all
  have : l.map (holdsFor r) = w.map (holdsFor ((ending k).bit r v)) := by
    refine List.ext_getElem (by simp [all.1]) fun i h1 h2 => ?_
    have h1 : i < l.length := by simpa using h1
    have h2 : i < w.length := by simpa using h2
    rw [List.getElem_map, List.getElem_map, alike_holds r (List.all_eq_true.1 all.2 (l[i], w[i]) (List.mem_iff_getElem.2 ⟨i, by simp [h1, h2], by simp⟩)), folded_holds, onResults_holds]
    exact low le_rfl rfl small (List.getElem_mem h2)
  rw [this]
  exact failing_right hD ((ending_logical hk r v).trans (by rw [hr]))

theorem fine_strong : ((strong usual).followed checks).fine 79 (sums 4) { recs := 7 } = true := by decide +kernel
theorem fine_shor : ((shor usual).followed checks).fine 103 (sums 4) { recs := 7 } = true := by decide +kernel
theorem fine_weak : ((weak usual).followed checks).fine 55 (sums 4) { recs := 7 } = true := by decide +kernel

/-- The table `C`, where the last bit is about the final state -/
def split (k : ℕ) (C : LerProof.Circuit) : LerProof.Circuit := { C with detectors := (C.detectors ++ C.observables).take (6 * k + 6), observables := (C.detectors ++ C.observables).drop (6 * k + 6) }
noncomputable def isTableZ (k n : ℕ) (c : Straight) (a b : ℕ) (C : LerProof.Circuit) : Bool :=
  (ending k).sameAs n (before.at 1 [false]) c.given c.circuit operators [("p", 1, 1, 1)] (15 * a) 15 a b (15 * b) (split k C)
/-- What does not depend on `p` -/
structure Checked (k n : ℕ) (c : Straight) : Prop where
  noise : gates.fits data (List.range n) c.circuit = true
  known : (ending k).known before c.does operators = true
  right : c.Right n

/-- **H-sum** for one way through the program -/
theorem way_ends {D : ℕ → Option ℕ} (hD : Answers D) {o : Outs} {K : List (List Factors.Test × Bool)} {k n a b : ℕ} (hk : k ≤ 4) (hb : 0 < b) (hn : 3 ≤ n) {c : Straight} (T : Checked k n c)
    {C : LerProof.Circuit} (table : isTableZ k n c a b C = true) {w tests : List Factors.Test} {low high : ℚ} (h : isWay o K k w tests = true) (ends : Factors.Within C tests low high)
    {V : Values} (hV : data.Fits V ∧ V.number "p" = a / b) {x : Bool} {ψ : Clifford.State} (hψ : (besideZ n x).start.Of n ψ) :
    low ≤ (Deciding.ends c).chance gates V (List.range n) n (besideZ n x).start ψ operators (fun r v => Plan.decided (sums 4) K r = true ∧ fails D x (o.at r) v) ∧
      (Deciding.ends c).chance gates V (List.range n) n (besideZ n x).start ψ operators (fun r v => Plan.decided (sums 4) K r = true ∧ fails D x (o.at r) v) ≤ high := by
  have F : c.Fits (besideZ n x) data before 1 [x] operators (ending k) [("p", 1, 1, 1)] (15 * a) 15 a b (15 * b) (split k C) :=
    ⟨rfl, T.noise, (Asked.sameAs_signs ..).trans table, T.known, T.right⟩
  have hb' : (b : ℝ) ≠ 0 := by exact_mod_cast hb.ne'
  have small : within (6 * k + 7) tests = true := by simp only [isWay, Bool.and_eq_true] at h; exact h.1.2
  refine F.chance rfl ?_ hV.1 (t := a / b) ?_ (by positivity) le_rfl (by push_cast; field_simp) (within_same ?_ ends) ?_ (fun r hr v => way_right hD hk h r ?_ v) hψ
  · intro P hP q hq
    have : ∀ P ∈ operators, ∀ a ∈ P, a.qubit < 3 := by decide
    exact (this P hP q hq).trans_le hn
  · intro y hy
    obtain rfl := List.mem_singleton.1 hy
    refine ⟨one_pos, ?_⟩
    show V.number "p" = _
    rw [hV.2]; simp
  · simp [sameBits, split]
  · rw [(lengths k hk).1]; exact small
  · exact (hr 6 (by rw [start_length]; decide)).trans (start_logical n x)

end LogicalQ.Noise.CatStates
