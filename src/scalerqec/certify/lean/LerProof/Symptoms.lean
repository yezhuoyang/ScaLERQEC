import LerProof.Couple
/-!
# The symptoms of a circuit

The *symptom* of a fault is the set of detectors and observables that it flips.  The symptoms are the finest marks for a
coupling: the choice of those symptoms that occurred an odd number of times tells everything about a run.  The command
`circuit_symptoms` computes the list of symptoms and has the kernel check that it describes the circuit (`SoundSymptoms`).
-/
namespace LerProof
open DecoderProof

/-- The noise of the circuit `C` in terms of symptoms.  Symptom `i` flips the detectors `dets[i]` and the observables
`obs[i]`, and the faults behind it have a total probability of at most `price i`. -/
abbrev Symptoms (C : Circuit) (dets obs : List Nat) (price : Nat → Rat) : Prop :=
  C.Coupling (fun s l y => s = pick dets y ∧ l = pick obs y) price

/-- A constant is its own expected value. -/
private theorem flipped_const (den : Nat) (k : Rat) (cs : List Channel) (y : Choice) : flipped den (fun _ => k) cs y = k := by
  have one (y : Choice) (c : Channel) (rest : Rat) : oneEdge den (fun _ => k) y c rest = rest * k := by
    induction c generalizing rest with
    | nil => rfl
    | cons a c ih => rw [oneEdge, ih]; grind
  induction cs generalizing y with
  | nil => rfl
  | cons c cs ih => rw [flipped, funext ih, one, Rat.one_mul]

namespace Symptoms
variable {C : Circuit} {dets obs : List Nat} {price : Nat → Rat} (h : Symptoms C dets obs price)
include h

/-- The symptoms determine what happens, so events and choices are equally likely. -/
theorem event_eq (A : Nat → Nat → Prop) : C.expect (fun s l => ind (A s l)) = h.Pr fun y => A (pick dets y) (pick obs y) := by
  have upper := h.event_le (A := A) (B := fun y => A (pick dets y) (pick obs y)) fun s l y shows a => shows.1 ▸ shows.2 ▸ a
  have lower := h.event_le (A := fun s l => ¬ A s l) (B := fun y => ¬ A (pick dets y) (pick obs y))
    fun s l y shows a => shows.1 ▸ shows.2 ▸ a
  have left := C.expect_not A
  have right : h.Pr (fun y => A (pick dets y) (pick obs y)) + h.Pr (fun y => ¬ A (pick dets y) (pick obs y)) = 1 := by
    have sum := flipped_rsum C.den h.channels [true, false]
      (fun a y => ind (if a then A (pick dets y) (pick obs y) else ¬ A (pick dets y) (pick obs y))) quiet
    simp only [rsum_cons, rsum_nil, Rat.add_zero, if_true, Bool.false_eq_true, if_false] at sum
    refine Eq.trans sum.symm (Eq.trans ?_ (flipped_const C.den 1 h.channels quiet))
    congr 1; funext y
    by_cases a : A (pick dets y) (pick obs y)
    · rw [ind_true a, ind_false (not_not_intro a)]; grind
    · rw [ind_false a, ind_true a]; grind
  exact Rat.le_antisymm upper (by grind)

/-- The logical error rate is the probability of the choices on which the decoder errs. -/
theorem ler_eq (D : Nat → Nat) : C.ler D = h.Pr fun y => D (pick dets y) ≠ pick obs y :=
  (C.ler_expect D).trans (h.event_eq fun s l => D s ≠ l)

end Symptoms

/-- **Completeness.**  A true interval for one decoder can always be proved by filling the obligations. -/
def Circuit.Obligations.complete {C : Circuit} {dets obs : List Nat} {price : Nat → Rat} {lo hi : Rat}
    (noise : Symptoms C dets obs price) (D : Nat → Nat) (h₁ : lo ≤ C.ler D) (h₂ : C.ler D ≤ hi) :
    C.Obligations (fun D' => D' = D) lo hi where
  Shows := fun s l y => s = pick dets y ∧ l = pick obs y
  price := price
  noise := noise
  Bad := fun y => D (pick dets y) ≠ pick obs y
  safe := fun _ h _ _ _ shows wrong => h ▸ shows.1 ▸ shows.2 ▸ wrong
  risk := Symptoms.ler_eq noise D ▸ h₂
  floor := fun _ h => h ▸ h₁

end LerProof
