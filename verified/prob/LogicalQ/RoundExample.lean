import LogicalQ.RoundTriple
import LogicalQ.RoundFast
/-!
# Three qubits, and any number of rounds

    code Rep3 ⊨ ⟦3, 1, 1⟧, X̄ = XXX, Z̄ = ZII ≔ ⟨ZZI, IZZ⟩

Before each round an X can happen on each qubit, then both checks are measured, and each result can be wrong.  `S(t)` are the qubits that flipped an odd number of
times before round `t`.  `invariant` is what a reader can check by hand:

    I(t) ≔ Z̄(q) = (−1)^(x ⊕ S(t)[0])  ∧  S[i](q) = (−1)^(S(t)[i] ⊕ S(t)[i + 1])  ∧  ∀ s < t, a[s, i] = S(s + 1)[i] ⊕ S(s + 1)[i + 1] ⊕ R[s, i]
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.ForRounds.Rep3
open ScalerCore ScalerCore.Clifford ScalerCore.Clifford.Frame

/-- `ZZI`, `IZZ` and `ZII` -/
def check (i : ℕ) : Product := [⟨i, false, true⟩, ⟨i + 1, false, true⟩]
def logical : Product := [⟨0, false, true⟩]

/-- `T[t][q]`: does qubit `q` flip just before round `t`?  And `R[t, i]`: is the result of check `i` in round `t` wrong? -/
def flip (E : Errors) (t q : ℕ) : Bool := decide (E (.x ⟨2 * t + 1, false⟩ q) = 1)
def wrong (E : Errors) (t i : ℕ) : Bool := decide (E (.result (2 * t + 1) i) = 1)

/-- `S(t)[q]` -/
def odd (E : Errors) : ℕ → ℕ → Bool
  | 0, _ => false
  | t + 1, q => odd E t q ^^ flip E t q

/-- The results of the rounds `0, …, t - 1`. -/
def told (E : Errors) : ℕ → List Bool
  | 0 => []
  | t + 1 => told E t ++ [(odd E (t + 1) 0 ^^ odd E (t + 1) 1) ^^ wrong E t 0, (odd E (t + 1) 1 ^^ odd E (t + 1) 2) ^^ wrong E t 1]

/-- What is known at the beginning: the checks are 1, and `Z̄ = (−1)^x`. -/
def known (x : Bool) (P : Product) : Bool := if P = logical then x else false

theorem known_check (x : Bool) (i : ℕ) : known x (check i) = false := by simp [known, check, logical]
theorem check_anti (i : ℕ) (f : Frame) : (check i).anti f = (f.x i ^^ f.x (i + 1)) := by simp [Product.anti, check]
theorem logical_anti (f : Frame) : logical.anti f = f.x 0 := by simp [Product.anti, logical]

/-- **The invariant holds after every number `t` of rounds**, for every state of the beginning with these values, for all errors, and for each course of events
that can happen: this is `{ I(0) } for s ∈ {0..t − 1} { round s } { I(t) }`. -/
theorem invariant {ψ : State} {x : Bool} (h0 : Stabilized (check 0) false ψ) (h1 : Stabilized (check 1) false ψ) (hz : Stabilized logical x ψ) {E : Errors}
    (marks : AtMarks E) (D t : ℕ) (p : Pos) {b : Branch} (hb : b.state = ψ) :
    ∀ b' ∈ Clifford.branches D (loop 3 E (round [check 0, check 1]) t) p b, norm 3 b'.state = 0 ∨
      (Stabilized logical (x ^^ odd E t 0) b'.state ∧ Stabilized (check 0) (odd E t 0 ^^ odd E t 1) b'.state ∧
        Stabilized (check 1) (odd E t 1 ^^ odd E t 2) b'.state ∧ b'.recs = written b.recs p.recs (told E t)) := by
  have f0 : ∀ t q, q < 3 → (before (known x) 3 E (round [check 0, check 1]) t).x q = odd E t q := fun t => by
    induction t with
    | zero => exact fun _ _ => rfl
    | succ t ih => intro q hq; rw [(round_step marks _ t).1, (xor_apply _ _ q).1, ih q hq]; simp [errors, mask, odd, flip, hq]
  have f1 : ∀ t, results (known x) 3 E (round [check 0, check 1]) t = told E t := fun t => by
    induction t with
    | zero => rfl
    | succ t ih =>
      rw [(round_step marks _ t).2, ih, told]
      simp only [List.map_cons, List.map_nil, read, known_check, check_anti, f0 (t + 1) _ (show 0 < 3 by decide), f0 (t + 1) _ (show 1 < 3 by decide),
        f0 (t + 1) _ (show 1 + 1 < 3 by decide), Bool.false_xor, Bool.xor_false, Nat.zero_add]
      rfl
  have hv : ∀ P ∈ [check 0, check 1], Stabilized P (known x P) ψ := fun P hP => by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hP
    rcases hP with rfl | rfl
    · rw [known_check]; exact h0
    · rw [known_check]; exact h1
  have below : ∀ P ∈ [check 0, check 1], ∀ a ∈ P, a.qubit < 3 := by decide
  have start : Inv 3 ψ 0 b.recs b := ⟨1, by
    rw [hb]; funext s; simp only [scale, Frame.act, zero_def, dot, Bool.false_and, Bool.xor_false, sgn_false]; grind, .inr rfl⟩
  intro b' hb'
  have I := (for_triple hv (round_measures below) (p := p) start t).1 b' hb'
  rw [f1] at I
  have v0 := I.value (P := logical) (by decide) hz
  have v1 := I.value (P := check 0) (by decide) h0
  have v2 := I.value (P := check 1) (by decide) h1
  obtain ⟨u, h, h'⟩ := I
  rcases h' with rfl | h'
  · left
    rw [h]
    have : scale 0 ((before (known x) 3 E (round [check 0, check 1]) t).act 3 ψ) = fun _ => 0 := by funext s; simp only [scale]; grind
    rw [this]; rfl
  · right
    refine ⟨?_, ?_, ?_, h'⟩
    · rw [logical_anti, f0 t 0 (by decide)] at v0; exact v0
    · rw [check_anti, f0 t 0 (by decide), f0 t _ (show 0 + 1 < 3 by decide), Bool.false_xor] at v1; exact v1
    · rw [check_anti, f0 t 1 (by decide), f0 t _ (show 1 + 1 < 3 by decide), Bool.false_xor] at v2; exact v2

/-- `a[s, i]`, the result of check `i` in round `s`, as the invariant says it. -/
def result (E : Errors) (s i : ℕ) : Bool := (odd E (s + 1) i ^^ odd E (s + 1) (i + 1)) ^^ wrong E s i

/-- **The changes of the results**, `d = ∂(T, R)`: `d[0] = ∂T[0] ⊕ R[0]`, and `d[s + 1] = ∂T[s + 1] ⊕ R[s] ⊕ R[s + 1]`.  So a change says what happened in its round,
and not what happened before. -/
theorem changes (E : Errors) (i : ℕ) : result E 0 i = ((flip E 0 i ^^ flip E 0 (i + 1)) ^^ wrong E 0 i) ∧
    ∀ s, (result E s i ^^ result E (s + 1) i) = ((flip E (s + 1) i ^^ flip E (s + 1) (i + 1)) ^^ (wrong E s i ^^ wrong E (s + 1) i)) := by
  refine ⟨by simp [result, odd], fun s => ?_⟩
  simp only [result, show ∀ q, odd E (s + 1 + 1) q = (odd E (s + 1) q ^^ flip E (s + 1) q) from fun _ => rfl]
  generalize odd E (s + 1) i = a, odd E (s + 1) (i + 1) = b, flip E (s + 1) i = c, flip E (s + 1) (i + 1) = d, wrong E s i = e, wrong E (s + 1) i = g
  revert a b c d e g; decide

/-! ## The same for the kernel: the table of two rounds from the table of one -/

def lines : List Noisy := [.line (.mark "round" [[0], [1], [2]]), .noise (.X_ERROR (.name "p")) [[0], [1], [2]], .reads (some (.name "p")) .MPP [[0, 1], [1, 2]] []]

/-- Seven outputs: the changes `d[0], d[1], d[2]` with two bits each, and Z̄.  Before the loop there are 3 results: what is known. -/
def turn : Turn where
  width := 7
  detectors := 6
  qubits := 3
  first := ⟨3, 0⟩
  window := 3
  results := 2
  shift := 2
  marks := 0
  start := ⟨33217, 0, 0⟩
  next := ⟨132676, 0, 2694840320⟩
  table := [⟨[(65, .name "p")], (1, 1)⟩, ⟨[(3, .name "p")], (1, 1)⟩, ⟨[(2, .name "p")], (1, 1)⟩, ⟨[(5, .name "p")], (1, 1)⟩, ⟨[(10, .name "p")], (1, 1)⟩]

/-- This line of the derivation is about one round, whatever the number of rounds is. -/
theorem turn_ok : turn.ok lines (round [check 0, check 1]) = true := by decide +kernel

/-- After the loop the checks and Z̄ are measured without noise, and the results are compared. -/
def after : List Op := [check 0, check 1, logical].map (.measure false) ++
  [.detector [7], .detector [6], .detector [5, 7], .detector [4, 6], .detector [3, 5], .detector [2, 4], .observable 0 [1] []]
theorem turn_ends : ((goFlat 7 6 after ⟨7, 0⟩ {}).1 && turn.ends 2 (goFlat 7 6 after ⟨7, 0⟩ {}).2.2) = true := by decide +kernel

/-- What the ten errors flip.  Bit 6 is Z̄. -/
example : (turn.tables 2).map (·.sets.map (·.1)) = [[65], [3], [2], [5], [10], [68], [12], [8], [20], [40]] := by decide +kernel
end LogicalQ.Noise.ForRounds.Rep3
