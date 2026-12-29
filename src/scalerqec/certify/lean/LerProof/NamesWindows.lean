import LerProof.SourceWindows
import LerProof.DerivesQuantum
/-!
# The observable by the last results of the qubits, for a large circuit

`seek` of `LerProof.DerivesQuantum` unfolds the number of results back to the last measurement at each instruction. `seekTo` has a number there, and is the same function.
-/
namespace LerProof.Born

/-- Go to the first instruction with `k₀` results before it. -/
noncomputable def seekTo (k₀ : Nat) (lines : List Line) : Nat → (List Line → Bool) → Bool :=
  List.rec (fun _ _ => false)
    (fun l lines ih r go => if! (Nat.beq r k₀) then (go (l :: lines)) else
      (if! (Nat.ble 0 (Nat.add r (counts l))) then (ih (Nat.add r (counts l)) go) else false)) lines

theorem seekTo_eq (k₀ : Nat) (lines : List Line) (r : Nat) (go : List Line → Bool) : seekTo k₀ lines r go = seek k₀ lines r go := by
  induction lines generalizing r with
  | nil => rfl
  | cons l lines ih =>
    show (if! (Nat.beq r k₀) then (go (l :: lines)) else
      (if! (Nat.ble 0 (Nat.add r (counts l))) then (seekTo k₀ lines (Nat.add r (counts l)) go) else false) : Bool) = _
    rw [counts_eq, ih]; rfl

/-- `Source.last_results`, for a large circuit. -/
theorem _root_.LerProof.Source.last_results_to {S : Source} (k₀ : Nat) (qs names : List Nat) {l : List Nat} (one : S.observables = [l])
    (h : seekTo k₀ S.lines 0 (fun rest => lastAre k₀ rest qs l) = true) (perm : qs.Perm names) (r : Nat → Bool) :
    parities r S.observables = xors (names.map (S.m r)) :=
  Source.last_results k₀ qs names one (seekTo_eq k₀ S.lines 0 _ ▸ h) perm r

end LerProof.Born
