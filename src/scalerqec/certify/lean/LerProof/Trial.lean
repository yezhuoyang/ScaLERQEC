import LerProof.Model
/-!
# Trials

A detector error model and a noisy circuit both describe a random trial that yields a syndrome and the observables that
were flipped.  The exact results for small models use nothing else about them, so they are stated for trials.
-/
namespace LerProof
open DecoderProof

/-- `E f` is the expected value of `f` for the syndrome and the observables of a trial, and all outcomes lie in `S`. -/
structure Trial (E : (Nat → Nat → Rat) → Rat) (S : Nat → Nat → Prop) : Prop where
  mono : ∀ {f g : Nat → Nat → Rat}, (∀ s l, S s l → f s l ≤ g s l) → E f ≤ E g
  other : ∀ f : Nat → Nat → Rat, E (fun s l => 1 - f s l) = 1 - E f

/-- The error rate of the decoder `D` in a trial. -/
def failure (E : (Nat → Nat → Rat) → Rat) (D : Nat → Nat) : Rat := E fun s l => if D s = l then 0 else 1

/-- The outcomes of a detector error model. -/
def Dem.Occurs (M : Dem) (s l : Nat) : Prop := ∃ e, M.syndrome e = s ∧ M.observables e = l

/-- A detector error model describes a trial.  Its logical error rate is the error rate in this trial, by definition. -/
theorem Dem.trial {M : Dem} (hM : M.Proper) : Trial (expect M.den M.mechs) M.Occurs := by
  have view (f : Nat → Nat → Rat) : expect M.den M.mechs f = Ex M.probs fun e => f (M.syndrome e) (M.observables e) :=
    expect_eq ..
  refine ⟨fun h => ?_, fun f => ?_⟩
  · rw [view, view]; exact Ex_mono hM.law fun e => h _ _ ⟨e, rfl, rfl⟩
  · have both := Ex_add M.probs (fun e => f (M.syndrome e) (M.observables e)) fun e =>
      1 - f (M.syndrome e) (M.observables e)
    rw [show (fun e => f (M.syndrome e) (M.observables e) + (1 - f (M.syndrome e) (M.observables e))) = fun _ => 1 from
      funext fun e => by grind, Ex_const] at both
    rw [view, view, both]; grind

/-- XOR of bits is a bit. -/
theorem pick_lt_two {ds : List Nat} (h : ∀ d ∈ ds, d < 2) (e : Choice) : pick ds e < 2 := by
  induction ds generalizing e with
  | nil => exact Nat.zero_lt_two
  | cons d ds ih =>
    rw [List.forall_mem_cons] at h
    show (if e 0 then d else 0) ^^^ pick ds (fun i => e (i + 1)) < 2 ^ 1
    exact Nat.xor_lt_two_pow (by split <;> omega) (ih h.2 _)

/-- The probabilities are proper, the only observable has number zero, and there are at most `c` mechanisms. -/
def Dem.smallOk (M : Dem) (c : Nat) : Bool :=
  Nat.blt 0 M.den && M.mechs.all (fun m => Nat.ble m.p M.den && Nat.ble m.obs 1) && Nat.ble M.mechs.length c

/-- What `smallOk` says. -/
theorem Dem.smallOk_sound {M : Dem} {c : Nat} (h : M.smallOk c = true) :
    M.Proper ∧ (∀ s l, M.Occurs s l → l < 2) ∧ M.mechs.length ≤ c := by
  simp only [smallOk, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq, Nat.ble_eq] at h
  refine ⟨⟨h.1.1, fun m hm => (h.1.2 m hm).1⟩, ?_, h.2⟩
  rintro s l ⟨e, -, rfl⟩
  exact pick_lt_two (List.forall_mem_map.2 fun m hm => Nat.lt_succ_of_le (h.1.2 m hm).2) e

end LerProof
