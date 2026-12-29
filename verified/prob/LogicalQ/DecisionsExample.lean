import LogicalQ.Decisions
import LogicalQ.Backwards
/-!
# A loop: repeat until the check is `1`

    rounds := 0
    repeat { R 0 1; q := MPP Z₀Z₁; rounds := rounds + 1 } while q = −1, at most 3 times

Each reset qubit is flipped with the probability `p`.  Then the mean of `rounds` is `1 + u + u²`, where `u = 2·p·(1 − p)`, for each `p` and each state at the beginning.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.Repeat
open ScalerProb ScalerCore ScalerCore.Clifford

/-- `noise Flip(p) ⊨ independent, local ≔ { reset q -> X at q: p;  MPP: nothing }` -/
def flip : Model where
  name := "Flip"
  parameters := [(["p"], .number)]
  promises := [.range (.name "p") (.num 1 0), .independent, .local]
  rules := [⟨.op [.all .reset], [], none, [⟨.flip (.name "p"), .after, ""⟩]⟩, ⟨.op [.only .MPP], [], none, []⟩]

def zz : Product := [⟨0, false, true⟩, ⟨1, false, true⟩]

/-- One turn: reset both qubits, and measure `Z₀Z₁`. -/
def turn : Straight where
  given := [[], [.measure false zz]]
  circuit := [.line (.op .R [[0], [1]]), .noise (.X_ERROR (.name "p")) [[0], [1]], .line (.op .MPP [[0, 1]])]
  does := [⟨[.reset ⟨0, false, true⟩, .reset ⟨1, false, true⟩], []⟩, ⟨[.measure false zz], []⟩]
  adds := 1
  is := rfl


def one : Asked := { bits := [[1]], parts := [], event := .unequal 0 }
def two : Asked := { bits := [[1], [2]], parts := [], event := .unequal 0 }
def start : Start := [([], false)]

/-- `q = −1` after the turn `j`: the result number 0 is a constant, and then there is one for each turn. -/
def again (j : ℕ) (r : ℕ → Bool) : Bool := r (j + 1)

theorem start_of {ψ : Clifford.State} (h : norm 2 ψ ≠ 0) : start.Of 2 ψ := ⟨h, fun x hx => by
  obtain rfl := List.mem_singleton.1 hx
  show ψ = _; funext s; simp only [sgn, scale]; grind⟩

variable {V : Values} (h0 : 0 ≤ V.number "p") (h1 : V.number "p" ≤ 1)

theorem fine {T : List Fault} (h : ∀ r ∈ T, ∃ v, r = ⟨[(v, .name "p")], (1, 1)⟩) (h0 : 0 ≤ V.number "p") (h1 : V.number "p" ≤ 1) : ∀ r ∈ T, r.Fine (flip.values V) := fun r hr => by
  obtain ⟨v, rfl⟩ := h r hr
  have e : (flip.values V).number "p" = V.number "p" := rfl
  simp [Fault.Fine, Rate.at, e, h0, h1]

include h0 h1

/-- After one turn, the probability of `q = −1` is `2·p·(1 − p)`, from each state. -/
theorem once : flip.Ends [] 2 start turn.tick.given turn.tick.circuit V [] (one.tells fun d _ => decide (d = 1)) .eq (2 * V.number "p" * (1 - V.number "p")) := by
  have table : one.table 2 start turn.tick.given turn.tick.circuit [] = some [⟨[(1, .name "p")], (1, 1)⟩, ⟨[(1, .name "p")], (1, 1)⟩] := by decide +kernel
  refine Model.ends_told (Model.fits_right (by decide +kernel)) table
    (fun c hc => Asked.known_right (start := [([], ⟨0, false⟩)]) (k := 0) (x := []) table hc ?_) (by decide) _ (data := {}) ⟨by simp, by simp⟩ (fine (by simp) h0 h1) ?_
  · obtain rfl := Option.some.inj ((turn.tick.is).symm.trans hc)
    decide +kernel
  · have e : (flip.values V).number "p" = V.number "p" := rfl
    simp [Sign.Holds, one, Asked.reads, Finset.sum_range_succ, weight, Fault.row, Rate.at, e]
    ring

/-- After two turns, the probability that it was `−1` both times is the square of it. -/
theorem twice : flip.Ends [] 2 start (turn.times 1).tick.given (turn.times 1).tick.circuit V [] (two.tells fun d _ => decide (d = 3)) .eq
    ((2 * V.number "p" * (1 - V.number "p")) ^ 2) := by
  have table : two.table 2 start (turn.times 1).tick.given (turn.times 1).tick.circuit [] =
      some [⟨[(1, .name "p")], (1, 1)⟩, ⟨[(1, .name "p")], (1, 1)⟩, ⟨[(2, .name "p")], (1, 1)⟩, ⟨[(2, .name "p")], (1, 1)⟩] := by decide +kernel
  refine Model.ends_told (Model.fits_right (by decide +kernel)) table
    (fun c hc => Asked.known_right (start := [([], ⟨0, false⟩)]) (k := 0) (x := []) table hc ?_) (by decide) _ (data := {}) ⟨by simp, by simp⟩ (fine (by simp) h0 h1) ?_
  · obtain rfl := Option.some.inj (((turn.times 1).tick.is).symm.trans hc)
    decide +kernel
  · have e : (flip.values V).number "p" = V.number "p" := rfl
    simp [Sign.Holds, two, Asked.reads, Finset.sum_range_succ, weight, Fault.row, Rate.at, e]
    ring

omit h0 h1 in
theorem word_one (r : ℕ → Bool) : one.word r = 1 ↔ r 1 = true := by
  have : one.word r = (r 1).toNat := by simp [Asked.word, one, xorOf, Nat.ofBits, Fin.foldr_succ]
  rw [this]; cases r 1 <;> simp

omit h0 h1 in
theorem word_two (r : ℕ → Bool) : two.word r = 3 ↔ r 1 = true ∧ r 2 = true := by
  have : two.word r = 2 * (r 2).toNat + (r 1).toNat := by simp [Asked.word, two, xorOf, Nat.ofBits, Fin.foldr_succ]
  rw [this]; cases r 1 <;> cases r 2 <;> simp

omit h0 h1 in
/-- Each decision is about the result that the turn before it has measured. -/
theorem right : (Deciding.turns turn again 0 2).Right 2 { recs := start.length } := by
  have all : turn.Right 2 := by
    intro op hop
    simp only [allOps, turn, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.mem_append, List.mem_cons, List.not_mem_nil, or_false] at hop
    rcases hop with (rfl | rfl) | rfl
    · exact ⟨rfl, rfl, by decide⟩
    · exact ⟨rfl, rfl, by decide⟩
    · exact ⟨rfl, rfl, by decide⟩
  have none : (Straight.mk [] [] [] 0 rfl).Right 2 := fun op hop => by simp [allOps] at hop
  have reads : ∀ k j, j + 1 < k → About k (again j) := fun k j h r r' same => same _ h
  exact ⟨all, reads _ _ (by decide), ⟨all, reads _ _ (by decide), all, none⟩, none⟩

/-- **The mean of `rounds` is `1 + u + u²`**, where `u ≔ 2·p·(1 − p)`.  After the third turn the loop ends, whatever `q` is. -/
theorem mean_turns {ψ : Clifford.State} (hψ : norm 2 ψ ≠ 0) : (Deciding.turns turn again 0 2).expect flip V [] 2 start ψ (Deciding.turns turn again 0 2).counter =
    1 + 2 * V.number "p" * (1 - V.number "p") + (2 * V.number "p" * (1 - V.number "p")) ^ 2 := by
  rw [Deciding.H_loop rfl hψ right, Finset.sum_range_succ, Finset.sum_range_one, ← add_assoc]
  congr 1
  · congr 1
    rw [Deciding.chance_ends (by simp) _ []]
    obtain ⟨c, hc, -, h⟩ := once h0 h1
    obtain rfl := Option.some.inj ((turn.tick.is).symm.trans hc)
    refine Eq.trans ?_ (h ψ (start_of hψ) [])
    congr 1
    funext r v
    simp only [Asked.tells, decide_eq_true_eq, word_one]; rfl
  · rw [Deciding.chance_ends (by simp) _ []]
    obtain ⟨c, hc, -, h⟩ := twice h0 h1
    obtain rfl := Option.some.inj (((turn.times 1).tick.is).symm.trans hc)
    refine Eq.trans ?_ (h ψ (start_of hψ) [])
    congr 1
    funext r v
    simp only [Asked.tells, decide_eq_true_eq, word_two, Deciding.still, Bool.and_eq_true]; rfl

end LogicalQ.Noise.Repeat
