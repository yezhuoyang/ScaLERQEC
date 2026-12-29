import LogicalQ.BridgeSaid
/-!
# The same checks with less work

The kernel looks at a memory of distance `d` in time `d⁴`.  Here are other forms of the same checks, for larger distances:

* `Laps.quick`: the operator of a check goes back once through each part, and not once for each comparison that has it;
* `all_next`, `Same.next`: a check is cut into pieces, each with a theorem of its own, so that one of them needs little memory.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise (Laps Same)

theorem all_next {α : Type} {p : α → Bool} (c : ℕ) {l : List α} (h : (l.take c).all p = true) (h' : (l.drop c).all p = true) : l.all p = true := by
  rw [← List.take_append_drop c l, List.all_append, h, h']; rfl

namespace Noise
namespace Laps
/-- **What the kernel checks for a check**: `A` is the operator in front of a round that measures the check `m`, `B` the one in front of another round before, and `C` what is left if
two results are compared.  `B` stays the same from round to round, and all of them become 1 before the first part. -/
def quick (l : Laps) (m : ℕ) (ds : List ℕ) : Bool := match l.round.back [m] [] with
  | some (A, false) => decide (l.last.back [m] [] = some (A, false)) && (l.settles A && (match l.round.back [m] A with
    | some (C, false) => decide (l.last.back (m :: ds) [] = some (C, false)) && l.settles C
    | _ => false))
  | _ => false

theorem quick_calm {l : Laps} {m : ℕ} {ds : List ℕ} (h : l.quick m ds = true) : l.calm m ds = true := by
  unfold quick at h
  split at h
  · next A hA =>
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h
    obtain ⟨last, one, h⟩ := h
    split at h
    · next C hC =>
      simp only [Bool.and_eq_true, decide_eq_true_eq] at h
      simp only [calm, h.1, last, hA, again, hC, toOne, one, h.2, Bool.and_self]
    · cases h
  · cases h

theorem quick_all {l : Laps} {cs : List (ℕ × List ℕ)} (h : (cs.all fun x => l.quick x.1 x.2) = true) : (cs.all fun x => l.calm x.1 x.2) = true :=
  List.all_eq_true.2 fun x hx => quick_calm (List.all_eq_true.1 h x hx)
end Laps

/-- The first `i` operations of `P` and the first `j` of `Q`, and then the others -/
theorem Same.next {n m : ℕ} {π μ : ℕ → ℕ} {P Q : List LerProof.Op} (i j : ℕ) (h : Same n m π μ (P.take i) (Q.take j)) (h' : Same n m π μ (P.drop i) (Q.drop j)) : Same n m π μ P Q := by
  rw [← List.take_append_drop i P, ← List.take_append_drop j Q]; exact h.append h'
end Noise
end LogicalQ
