import LerProof.Explore
/-!
# From the statement to the logic

The statement `ler M D` averages over the mechanisms of the model one by one.  Here it becomes a probability over error
patterns (`ler_eq`), and it becomes the budget of the program "noise, then decode" (`ler_iff_risk`).
-/
namespace LerProof
open DecoderProof

namespace Dem

/-- Probability of each mechanism. -/
def probs (M : Dem) : List Rat := M.mechs.map fun m => (m.p : Rat) / M.den

/-- Detectors flipped by an error pattern. -/
def syndrome (M : Dem) (e : Choice) : Nat := pick (M.mechs.map (·.dets)) e

/-- Observables flipped by an error pattern. -/
def observables (M : Dem) (e : Choice) : Nat := pick (M.mechs.map (·.obs)) e

/-- The numbers in the model are probabilities. -/
def Proper (M : Dem) : Prop := 0 < M.den ∧ ∀ m ∈ M.mechs, m.p ≤ M.den

/-- The decoder answers wrongly on the pattern `e`. -/
def Fails (M : Dem) (D : Nat → Nat) (e : Choice) : Prop := D (M.syndrome e) ≠ M.observables e

end Dem

/-- The recursive expectation of the statement is an expectation over error patterns. -/
theorem expect_eq (den : Nat) (ms : List Mech) (f : Nat → Nat → Rat) :
    expect den ms f = Ex (ms.map fun m => (m.p : Rat) / den) fun e =>
      f (pick (ms.map (·.dets)) e) (pick (ms.map (·.obs)) e) := by
  induction ms generalizing f with
  | nil => rfl
  | cons m ms ih =>
    simp only [expect, List.map_cons, Ex, pick_cons, ih, if_true, Bool.false_eq_true, if_false, Nat.zero_xor]
    simp only [Nat.xor_comm]

theorem ler_eq (M : Dem) (D : Nat → Nat) : ler M D = Pr M.probs (M.Fails D) := by
  simp only [ler, expect_eq, Pr, Dem.probs]
  congr 1; funext e
  by_cases h : D (M.syndrome e) = M.observables e
  · have h' := h
    simp only [Dem.syndrome, Dem.observables] at h'
    rw [if_pos h', ind_false (show ¬ M.Fails D e from fun n => n h)]
  · have h' := h
    simp only [Dem.syndrome, Dem.observables] at h'
    rw [if_neg h', ind_true (show M.Fails D e from h)]

theorem ratio_unit {p den : Nat} (h0 : 0 < den) (h : p ≤ den) : 0 ≤ (p : Rat) / den ∧ (p : Rat) / den ≤ 1 := by
  have hd : (0 : Rat) < den := by exact_mod_cast h0
  have hp : (0 : Rat) ≤ p := by exact_mod_cast Nat.zero_le p
  have hq : (p : Rat) ≤ den := by exact_mod_cast h
  have hi : 0 ≤ (den : Rat)⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 hd)
  have hc : (den : Rat) * (den : Rat)⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
  rw [Rat.div_def]
  exact ⟨Rat.mul_nonneg hp hi, by have := Rat.mul_le_mul_of_nonneg_right hq hi; rwa [hc] at this⟩

theorem Dem.Proper.law {M : Dem} (h : M.Proper) : Law M.probs := by
  intro p hp
  obtain ⟨m, hm, rfl⟩ := List.mem_map.1 hp
  exact ratio_unit h.1 (h.2 m hm)

/-! ## The experiment as a program -/

/-- State of one shot: detectors and observables flipped so far, and the prediction. -/
structure Shot where
  synd : Nat
  flips : Nat
  out : Nat

/-- Each mechanism may flip its detectors and observables. -/
def noise (den : Nat) : List Mech → Cmd Shot
  | [] => .skip
  | m :: ms => .seq
      (.flip ((m.p : Rat) / den) fun s => { s with synd := s.synd ^^^ m.dets, flips := s.flips ^^^ m.obs }) (noise den ms)

/-- Noise, then the decoder. -/
def experiment (M : Dem) (D : Nat → Nat) : Cmd Shot :=
  .seq (noise M.den M.mechs) (.act fun s => { s with out := D s.synd })

theorem noise_E (den : Nat) (ms : List Mech) (ψ : Shot → Rat) (s : Shot) :
    (noise den ms).E ψ s = expect den ms fun a b => ψ { s with synd := s.synd ^^^ a, flips := s.flips ^^^ b } := by
  induction ms generalizing s with
  | nil => simp [noise, Cmd.E, expect]
  | cons m ms ih =>
    simp only [noise, Cmd.E, ih, expect]
    congr 2
    congr 1; funext a b
    simp only [Nat.xor_assoc, Nat.xor_comm m.dets, Nat.xor_comm m.obs]

theorem noise_fair {den : Nat} (h0 : 0 < den) {ms : List Mech} (h : ∀ m ∈ ms, m.p ≤ den) : (noise den ms).Fair := by
  induction ms with
  | nil => trivial
  | cons m ms ih => exact ⟨ratio_unit h0 (h m (by simp)), ih fun k hk => h k (by simp [hk])⟩

/-- A logical error rate is the budget of the program "noise, then decode". -/
theorem ler_iff_risk (M : Dem) (D : Nat → Nat) (ε : Rat) :
    Risk (fun s => s = ⟨0, 0, 0⟩) (experiment M D) (fun s => s.out = s.flips) ε ↔ ler M D ≤ ε := by
  have : (experiment M D).E (fun t => ind (¬ t.out = t.flips)) ⟨0, 0, 0⟩ = ler M D := by
    simp only [experiment, Cmd.E, noise_E, Nat.zero_xor, ler]
    congr 1; funext s l
    by_cases h : D s = l
    · rw [if_pos h, ind_false (fun n => n h)]
    · rw [if_neg h, ind_true h]
  constructor
  · intro h; rw [← this]; exact h _ rfl
  · intro h s hs; subst hs; exact this ▸ h

end LerProof
