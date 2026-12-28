import LerProof.Logic
import LerProof.Circuit
/-!
# A noisy circuit is a program

The operations of a circuit act on the Pauli frame, and a noisy operation is a step where at most one of several faults
happens.  With the decoder as the last command this is a program of `LerProof.Logic`, and the logical error rate of the
circuit is the error budget of the triple

    {no difference}  noisy circuit; out := D (detectors)  {out = observables}
-/
namespace LerProof
open DecoderProof

/-- State of a run: the difference to the run without faults, and the prediction. -/
structure Run where
  frame : PauliFrame
  out : Nat

/-- An operation as a command. -/
def Op.cmd (den : Nat) : Op → Cmd Run
  | .noise faults => .any (faults.map fun a => ((a.p : Rat) / den, fun r => { r with frame := r.frame.hit a }))
  | op => .act fun r => { r with frame := op.spread r.frame }

/-- The operations, one after the other. -/
def program (den : Nat) : List Op → Cmd Run
  | [] => .skip
  | op :: ops => .seq (op.cmd den) (program den ops)

/-- Run the circuit, then the decoder. -/
def Circuit.experiment (C : Circuit) (D : Nat → Nat) : Cmd Run :=
  .seq (program C.den C.ops) (.act fun r => { r with out := D (parities r.frame.m C.detectors) })

private theorem mix_eq (den : Nat) (ψ : Run → Rat) (r : Run) (l : List Fault) (rest : Rat) :
    Cmd.mix ψ r (l.map fun a => ((a.p : Rat) / den, fun r => { r with frame := r.frame.hit a })) rest =
      oneOf den (fun s => ψ { r with frame := s }) r.frame l rest := by
  induction l generalizing rest with
  | nil => rfl
  | cons a l ih => simp only [List.map_cons, Cmd.mix, oneOf, ih]

/-- Both semantics of the operations agree. -/
theorem program_E (den : Nat) (ops : List Op) (ψ : Run → Rat) (r : Run) :
    (program den ops).E ψ r = outcome den (fun s => ψ { r with frame := s }) ops r.frame := by
  induction ops generalizing r with
  | nil => rfl
  | cons op ops ih =>
    cases op
    case noise faults =>
      simp only [program, Cmd.E, Op.cmd, outcome, mix_eq]
      congr 1; funext s; exact ih { r with frame := s }
    all_goals exact ih _

/-- **The logical error rate of a circuit is the error budget of its triple.** -/
theorem Circuit.ler_iff_risk (C : Circuit) (D : Nat → Nat) (ε : Rat) :
    Risk (fun r => r = ⟨.none, 0⟩) (C.experiment D) (fun r => r.out = parities r.frame.m C.observables) ε ↔ C.ler D ≤ ε := by
  have : (C.experiment D).E (fun r => ind (¬ r.out = parities r.frame.m C.observables)) ⟨.none, 0⟩ = C.ler D := by
    simp only [Circuit.experiment, Cmd.E, program_E, Circuit.ler]
    congr 1; funext s
    by_cases h : D (parities s.m C.detectors) = parities s.m C.observables
    · rw [if_pos h, ind_false (fun n => n h)]
    · rw [if_neg h, ind_true h]
  constructor
  · intro h; rw [← this]; exact h _ rfl
  · intro h r hr; subst hr; exact this ▸ h

/-! ## Rules for circuits -/

/-- Expected value of `f` for the detectors and the observables. -/
def Circuit.expect (C : Circuit) (f : Nat → Nat → Rat) : Rat :=
  outcome C.den (fun s => f (parities s.m C.detectors) (parities s.m C.observables)) C.ops .none

/-- The probabilities in the circuit are proper: the faults of a noisy operation have at most the total probability one. -/
def Circuit.Proper (C : Circuit) : Prop := 0 < C.den ∧ ∀ l, .noise l ∈ C.ops → (l.map Fault.p).sum ≤ C.den

private theorem share {den : Nat} (h0 : 0 < den) (l : List Fault) (rest : Rat) (h : ((l.map Fault.p).sum : Nat) / den ≤ rest) :
    Cmd.Share (l.map fun a => ((a.p : Rat) / den, fun r : Run => { r with frame := r.frame.hit a })) rest := by
  have pos (p : Nat) : 0 ≤ (p : Rat) / den :=
    Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.2 (by exact_mod_cast h0)))
  induction l generalizing rest with
  | nil => exact Rat.le_trans (pos 0) h
  | cons a l ih =>
    refine ⟨pos a.p, ih _ ?_⟩
    have split : (((a :: l).map Fault.p).sum : Nat) / (den : Rat) = (a.p : Rat) / den + ((l.map Fault.p).sum : Nat) / den := by
      rw [List.map_cons, List.sum_cons, Rat.natCast_add, Rat.div_def, Rat.add_mul]; rfl
    rw [split] at h; grind

/-- A circuit with proper probabilities is a fair program, so the rules of the logic apply to it. -/
theorem Circuit.Proper.fair {C : Circuit} (h : C.Proper) : (program C.den C.ops).Fair := by
  obtain ⟨h0, h⟩ := h
  generalize C.ops = ops at h
  induction ops with
  | nil => exact trivial
  | cons op ops ih =>
    refine ⟨?_, ih fun l hl => h l (List.mem_cons_of_mem _ hl)⟩
    cases op with
    | noise l =>
      refine share h0 l 1 ?_
      have hd : (0 : Rat) < C.den := by exact_mod_cast h0
      have hs : ((l.map Fault.p).sum : Rat) ≤ C.den := by exact_mod_cast h l List.mem_cons_self
      have := Rat.mul_le_mul_of_nonneg_right hs (Rat.le_of_lt (Rat.inv_pos.2 hd))
      rwa [Rat.mul_inv_cancel _ (by grind), ← Rat.div_def] at this
    | _ => exact trivial

/-- The expected value for a circuit is the expected value for its program. -/
theorem Circuit.expect_eq (C : Circuit) (f : Nat → Nat → Rat) :
    C.expect f = (program C.den C.ops).E (fun r => f (parities r.frame.m C.detectors) (parities r.frame.m C.observables))
      ⟨.none, 0⟩ :=
  (program_E C.den C.ops (fun r => f (parities r.frame.m C.detectors) (parities r.frame.m C.observables)) ⟨.none, 0⟩).symm

/-- An event and its opposite have the total probability one. -/
theorem Circuit.expect_not (C : Circuit) (A : Nat → Nat → Prop) :
    C.expect (fun s l => ind (A s l)) + C.expect (fun s l => ind (¬ A s l)) = 1 := by
  rw [C.expect_eq, C.expect_eq, ← Cmd.E_add]
  have : (fun r : Run => ind (A (parities r.frame.m C.detectors) (parities r.frame.m C.observables)) +
      ind (¬ A (parities r.frame.m C.detectors) (parities r.frame.m C.observables))) = fun _ => 1 := by
    funext r
    by_cases h : A (parities r.frame.m C.detectors) (parities r.frame.m C.observables)
    · rw [ind_true h, ind_false (not_not_intro h)]; grind
    · rw [ind_false h, ind_true h]; grind
  rw [this, Cmd.E_const]

/-- The logical error rate is the probability of an event. -/
theorem Circuit.ler_expect (C : Circuit) (D : Nat → Nat) : C.ler D = C.expect fun s l => ind (D s ≠ l) := by
  rw [Circuit.ler, Circuit.expect]; congr 1; funext s
  by_cases h : D (parities s.m C.detectors) = parities s.m C.observables
  · rw [if_pos h, ind_false (not_not_intro h)]
  · rw [if_neg h, ind_true h]

/-- A logical error rate is not negative. -/
theorem Circuit.ler_nonneg {C : Circuit} (hC : C.Proper) (D : Nat → Nat) : 0 ≤ C.ler D := by
  rw [C.ler_expect, C.expect_eq]
  have := Cmd.E_mono hC.fair (φ := fun _ => 0) (ψ := fun r : Run => ind (D (parities r.frame.m C.detectors) ≠
    parities r.frame.m C.observables)) (fun _ => ind_nonneg _) ⟨.none, 0⟩
  rwa [Cmd.E_const] at this

/-- The probability that two decoders give different answers. -/
def Circuit.differ (C : Circuit) (D D' : Nat → Nat) : Rat :=
  outcome C.den (fun s => if D (parities s.m C.detectors) = D' (parities s.m C.detectors) then 0 else 1) C.ops .none

/-- A decoder fails at most as often as another one, plus the runs in which their answers differ. -/
theorem Circuit.ler_le_add {C : Circuit} (hC : C.Proper) (D D' : Nat → Nat) : C.ler D ≤ C.ler D' + C.differ D D' := by
  have e (f : PauliFrame → Rat) : outcome C.den f C.ops .none = (program C.den C.ops).E (fun r => f r.frame) ⟨.none, 0⟩ :=
    (program_E C.den C.ops (fun r => f r.frame) ⟨.none, 0⟩).symm
  rw [Circuit.ler, Circuit.ler, Circuit.differ, e, e, e, ← Cmd.E_add]
  refine Cmd.E_mono hC.fair (fun r => ?_) _
  split <;> split <;> split <;> grind

/-! ## Weaker noise -/

private theorem below_same {r : Rat} {den' den : Nat} (h : ∀ p : Nat, (p : Rat) / den' ≤ r * ((p : Rat) / den))
    (ops : List Op) : Op.Below r den' den ops ops := by
  have faults (l : List Fault) : Fault.Below r den' den l l := by
    induction l with
    | nil => trivial
    | cons a l ih => exact ⟨⟨rfl, rfl, rfl, h a.p⟩, ih⟩
  induction ops with
  | nil => trivial
  | cons op ops ih =>
    cases op with
    | noise l => exact ⟨faults l, ih⟩
    | _ => exact ⟨rfl, ih⟩

/-- The noise of a circuit is not weaker than itself, by a factor of one. -/
theorem Circuit.below_self {C : Circuit} (pos : 0 < C.den) : C.Below 1 C :=
  ⟨pos, below_same (fun _ => by rw [Rat.one_mul]; exact Rat.le_refl) C.ops, rfl, rfl⟩

/-- With a larger denominator, all faults become less likely by the same factor. -/
theorem Circuit.below_rescale {C : Circuit} (pos : 0 < C.den) {den : Nat} (h : C.den ≤ den) :
    (C.rescale den).Below ((C.den : Rat) / den) C := by
  refine ⟨Nat.lt_of_lt_of_le pos h, below_same (fun p => ?_) C.ops, rfl, rfl⟩
  have unit : (C.den : Rat) * (C.den : Rat)⁻¹ = 1 := Rat.mul_inv_cancel _ (Rat.ne_of_gt (by exact_mod_cast pos))
  have : (C.den : Rat) / den * ((p : Rat) / C.den) = (p : Rat) / den := by
    simp only [Rat.div_def]
    rw [show (C.den : Rat) * (den : Rat)⁻¹ * (p * (C.den : Rat)⁻¹) = C.den * (C.den : Rat)⁻¹ * (p * (den : Rat)⁻¹) by grind, unit,
      Rat.one_mul]
  exact this ▸ Rat.le_refl

end LerProof
