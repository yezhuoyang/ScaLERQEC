import LerProof.Program
import DecoderProof.Certified
/-!
# Decoders that may have no answer

The program that `matching` runs checks a proposal, and refuses it if the check does not hold.  Then there is no answer.  So `A s`
is an answer or nothing, and there are two probabilities, where `x` stands for the observables that were flipped:

* `Circuit.otherAnswer`: `A s` is an answer, and it is not `x`;
* `Circuit.noneOrOther`: `A s` is nothing, or it is not `x`.

A bound for decoders that always answer gives one for each: from above for the first, from below for the second.
-/
namespace LerProof
open DecoderProof

/-- The probability that the decoder has an answer, and that it is not the observables that were flipped. -/
def Circuit.otherAnswer (C : Circuit) (A : Nat → Option Nat) : Rat :=
  outcome C.den (fun s => match A (parities s.m C.detectors) with
    | none => 0
    | some a => if a = parities s.m C.observables then 0 else 1) C.ops .none

/-- The probability that the decoder has no answer, or that it is not the observables that were flipped. -/
def Circuit.noneOrOther (C : Circuit) (A : Nat → Option Nat) : Rat :=
  outcome C.den (fun s => if A (parities s.m C.detectors) = some (parities s.m C.observables) then 0 else 1) C.ops .none

/-- The probabilities of the faults of each operation add up to at most one. -/
def Circuit.properAll (C : Circuit) : Bool :=
  Nat.blt 0 C.den && C.ops.all fun
    | .noise l => Nat.ble (l.map Fault.p).sum C.den
    | _ => true

theorem Circuit.proper_of_all {C : Circuit} (h : C.properAll = true) : C.Proper := by
  simp only [Circuit.properAll, Bool.and_eq_true, Nat.blt_eq, List.all_eq_true] at h
  exact ⟨h.1, fun l hl => Nat.le_of_ble_eq_true (h.2 _ hl)⟩

variable {den : Nat}

private theorem part_nonneg (h0 : 0 < den) (p : Nat) : 0 ≤ (p : Rat) / den :=
  Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.2 (by exact_mod_cast h0)))

private theorem oneOf_mono (h0 : 0 < den) {f g : PauliFrame → Rat} (hf : ∀ s, f s ≤ g s) (s : PauliFrame)
    {l : List Fault} {rest : Rat} (hr : (((l.map Fault.p).sum : Nat) : Rat) / den ≤ rest) :
    oneOf den f s l rest ≤ oneOf den g s l rest := by
  induction l generalizing rest with
  | nil => exact Rat.mul_le_mul_of_nonneg_left (hf s) (Rat.le_trans (part_nonneg h0 0) hr)
  | cons a l ih =>
    have split : (((a :: l).map Fault.p).sum : Nat) / (den : Rat) = (a.p : Rat) / den + ((l.map Fault.p).sum : Nat) / den := by
      rw [List.map_cons, List.sum_cons, Rat.natCast_add, Rat.div_def, Rat.add_mul]; rfl
    have first := Rat.mul_le_mul_of_nonneg_left (hf (s.hit a)) (part_nonneg h0 a.p)
    have others := ih (rest := rest - (a.p : Rat) / den) (by grind)
    exact Rat.le_trans (Rat.add_le_add_right.2 first) (Rat.add_le_add_left.2 others)

private theorem outcome_mono (h0 : 0 < den) {f g : PauliFrame → Rat} (hf : ∀ s, f s ≤ g s) {ops : List Op}
    (hop : ∀ l, .noise l ∈ ops → (l.map Fault.p).sum ≤ den) (s : PauliFrame) : outcome den f ops s ≤ outcome den g ops s := by
  induction ops generalizing s with
  | nil => exact hf s
  | cons op ops ih =>
    have ih := ih fun l hl => hop l (List.mem_cons_of_mem _ hl)
    cases op with
    | noise l =>
      refine oneOf_mono h0 ih s ?_
      have pos : (0 : Rat) < den := by exact_mod_cast h0
      have most : (((l.map Fault.p).sum : Nat) : Rat) ≤ den := by exact_mod_cast hop l List.mem_cons_self
      have := Rat.mul_le_mul_of_nonneg_right most (Rat.le_of_lt (Rat.inv_pos.2 pos))
      rwa [Rat.mul_inv_cancel _ (by grind), ← Rat.div_def] at this
    | _ => exact ih _

/-- **From above.**  `D` is any decoder that agrees with `A` where `A` has an answer. -/
theorem Circuit.otherAnswer_le {C : Circuit} (proper : C.Proper) {A : Nat → Option Nat} {D : Nat → Nat} (same : ∀ s a, A s = some a → D s = a) :
    C.otherAnswer A ≤ C.ler D := by
  refine outcome_mono proper.1 (fun s => ?_) proper.2 _
  cases e : A (parities s.m C.detectors) with
  | none => simp only; split <;> decide
  | some a => rw [same _ _ e]; exact Rat.le_refl

/-- **From below.** -/
theorem Circuit.le_noneOrOther {C : Circuit} (proper : C.Proper) {A : Nat → Option Nat} {D : Nat → Nat} (same : ∀ s a, A s = some a → D s = a) :
    C.ler D ≤ C.noneOrOther A := by
  refine outcome_mono proper.1 (fun s => ?_) proper.2 _
  cases e : A (parities s.m C.detectors) with
  | none => simp only [reduceCtorEq, if_false]; split <;> decide
  | some a => simp only [same _ _ e, Option.some.injEq]; exact Rat.le_refl

/-- A lower end for every decoder that always answers is one for every decoder, for the event that it has no answer or another one. -/
theorem Circuit.every_noneOrOther {C : Circuit} (proper : C.Proper) {L : Rat} (every : ∀ D, L ≤ C.ler D) (A : Nat → Option Nat) :
    L ≤ C.noneOrOther A :=
  Rat.le_trans (every fun s => (A s).getD 0) (C.le_noneOrOther proper fun s a h => by rw [h]; rfl)

/-- The decoder `matching`, the program that runs: it answers if the program accepts what `propose` suggests. -/
noncomputable def matching (G : Graph) (n long : Nat) (propose : Nat → List Nat) (s : Nat) : Option Nat :=
  Checker.verdict Checker.program (Checker.image G n s ((propose s).take long))

theorem matching_certified {G : Graph} {n long : Nat} {propose : Nat → List Nat} (D₀ : Nat → Nat) (s a : Nat)
    (h : matching G n long propose s = some a) : Checker.certified G n long propose D₀ s = a := by
  show (matching G n long propose s).getD (D₀ s) = a
  rw [h]; rfl

end LerProof
