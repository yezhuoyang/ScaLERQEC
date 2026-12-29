import LerProof.Program
import LerProof.Model
/-!
# Runs with few faults

A bound that falls like the power `t` of the noise says more than a number: a decoder that obeys it corrects every
combination of fewer than `t` faults, wherever they occur in the circuit.  Otherwise the rate would fall more slowly.
-/
namespace LerProof
open DecoderProof

/-! ## A run contributes to the expected value -/

/-- Numerator of the probability that something happens. -/
private def total : List Fault → Nat
  | [] => 0
  | a :: l => a.p + total l

private def most : List Op → Nat
  | [] => 0
  | .noise l :: ops => total l + most ops
  | _ :: ops => most ops

private theorem part_nonneg (p den : Nat) : 0 ≤ (p : Rat) / den := by
  have := Rat.divInt_nonneg (Int.natCast_nonneg p) (Int.natCast_nonneg den)
  rwa [Rat.divInt_eq_div] at this

private theorem part_add (p q den : Nat) : ((p + q : Nat) : Rat) / den = (p : Rat) / den + (q : Rat) / den := by
  rw [Rat.natCast_add]; grind

/-- An expected value is at least what the case without a fault and each single fault contribute. -/
private theorem oneOf_ge {den : Nat} {f : PauliFrame → Rat} (hf : ∀ s, 0 ≤ f s) (s : PauliFrame) (l : List Fault)
    (rest : Rat) (h : (total l : Rat) / den ≤ rest) :
    0 ≤ oneOf den f s l rest ∧ (rest - (total l : Rat) / den) * f s ≤ oneOf den f s l rest ∧
      ∀ a ∈ l, (a.p : Rat) / den * f (s.hit a) ≤ oneOf den f s l rest := by
  induction l generalizing rest with
  | nil =>
    have := Rat.mul_nonneg (Rat.le_trans (part_nonneg _ _) h) (hf s)
    have zero : ((total [] : Nat) : Rat) / den = 0 := by simp [total, Rat.zero_mul, Rat.div_def]
    refine ⟨this, ?_, by simp⟩
    rw [zero, oneOf]; grind
  | cons a l ih =>
    rw [total, part_add] at h ⊢
    have now := Rat.mul_nonneg (part_nonneg a.p den) (hf (s.hit a))
    obtain ⟨pos, quiet, others⟩ := ih (rest - (a.p : Rat) / den) (by grind)
    refine ⟨?_, ?_, fun b hb => ?_⟩
    · rw [oneOf]; grind
    · rw [oneOf]; grind
    · rw [oneOf]
      rcases List.mem_cons.1 hb with rfl | hb
      · grind
      · have := others b hb; grind

private theorem part_le {p q den : Nat} (h : p ≤ q) : (p : Rat) / den ≤ (q : Rat) / den := by
  obtain ⟨r, rfl⟩ := Nat.exists_eq_add_of_le h
  have := part_nonneg r den
  rw [part_add]; grind

private theorem part_one {p den : Nat} (h0 : 0 < den) (h : p ≤ den) : (p : Rat) / den ≤ 1 := (ratio_unit h0 h).2

private theorem outcome_nonneg {den : Nat} (h0 : 0 < den) {f : PauliFrame → Rat} (hf : ∀ s, 0 ≤ f s) {ops : List Op}
    (h : most ops ≤ den) (s : PauliFrame) : 0 ≤ outcome den f ops s := by
  induction ops generalizing s with
  | nil => exact hf s
  | cons op ops ih =>
    cases op with
    | noise l =>
      simp only [most] at h
      exact (oneOf_ge (ih (by omega)) s l 1 (part_one h0 (by omega))).1
    | _ => exact ih h _

/-- The probability of a run is a part of the expected value. -/
private theorem run_le {den m : Nat} (h0 : 0 < den) (hm : m ≤ den) {f : PauliFrame → Rat} (hf : ∀ s, 0 ≤ f s)
    {ops : List Op} {s s' : PauliFrame} {k : Nat} (h : Runs ops s k s') (small : most ops ≤ m) (one : 1 ≤ f s') :
    (1 / (den : Rat)) ^ k * (1 - (m : Rat) / den) ^ ops.length ≤ outcome den f ops s := by
  have q₀ : 0 ≤ 1 - (m : Rat) / den := by have := part_one h0 hm; grind
  have q₁ : 1 - (m : Rat) / den ≤ 1 := by have := part_nonneg m den; grind
  have u₀ : 0 ≤ 1 / (den : Rat) := by have := part_nonneg 1 den; simpa using this
  induction h with
  | done s => simpa [outcome, Rat.pow_zero, Rat.one_mul] using one
  | @step op ops s s' k rest ih =>
    have low : 0 ≤ (1 / (den : Rat)) ^ k * (1 - (m : Rat) / den) ^ ops.length :=
      Rat.mul_nonneg (Rat.pow_nonneg u₀) (Rat.pow_nonneg q₀)
    have less : (1 / (den : Rat)) ^ k * (1 - (m : Rat) / den) ^ (op :: ops).length ≤
        (1 - (m : Rat) / den) * ((1 / (den : Rat)) ^ k * (1 - (m : Rat) / den) ^ ops.length) := by
      rw [List.length_cons, Rat.pow_succ]; grind
    have here : (1 - (m : Rat) / den) * ((1 / (den : Rat)) ^ k * (1 - (m : Rat) / den) ^ ops.length) ≤
        (1 / (den : Rat)) ^ k * (1 - (m : Rat) / den) ^ ops.length := by
      have := Rat.mul_le_mul_of_nonneg_right q₁ low; grind
    cases op with
    | noise l =>
      simp only [most] at small
      have ih := ih (by omega) one
      have nn := outcome_nonneg h0 hf (ops := ops) (show most ops ≤ den by omega)
      have quiet := (oneOf_ge nn s l 1 (part_one h0 (by omega))).2.1
      have more : (1 - (m : Rat) / den) * outcome den f ops s ≤ (1 - (total l : Rat) / den) * outcome den f ops s :=
        Rat.mul_le_mul_of_nonneg_right (by have := part_le (den := den) (show total l ≤ m by omega); grind) (nn s)
      exact Rat.le_trans less (Rat.le_trans (Rat.mul_le_mul_of_nonneg_left ih q₀) (Rat.le_trans more quiet))
    | _ => exact Rat.le_trans less (Rat.le_trans here (ih small one))
  | @fault l ops s s' k a listed possible rest ih =>
    simp only [most] at small
    have ih := ih (by omega) one
    have nn := outcome_nonneg h0 hf (ops := ops) (show most ops ≤ den by omega)
    have hit := (oneOf_ge nn s l 1 (part_one h0 (by omega))).2.2 a listed
    have unit : 1 / (den : Rat) ≤ (a.p : Rat) / den := by have := part_le (den := den) possible; simpa using this
    have low : 0 ≤ (1 / (den : Rat)) ^ k * (1 - (m : Rat) / den) ^ ops.length :=
      Rat.mul_nonneg (Rat.pow_nonneg u₀) (Rat.pow_nonneg q₀)
    have less : (1 / (den : Rat)) ^ (k + 1) * (1 - (m : Rat) / den) ^ (Op.noise l :: ops).length ≤
        1 / (den : Rat) * ((1 / (den : Rat)) ^ k * (1 - (m : Rat) / den) ^ ops.length) := by
      have := Rat.mul_le_mul_of_nonneg_left (Rat.mul_le_mul_of_nonneg_right q₁ low) u₀
      rw [List.length_cons, Rat.pow_succ, Rat.pow_succ]; grind
    exact Rat.le_trans less (Rat.le_trans (Rat.mul_le_mul_of_nonneg_left ih u₀)
      (Rat.le_trans (Rat.mul_le_mul_of_nonneg_right unit (nn _)) hit))

/-! ## Letting the noise go to zero -/

/-- Bernoulli's inequality. -/
private theorem one_sub_pow {x : Rat} (h₀ : 0 ≤ x) (h₁ : x ≤ 1) (n : Nat) : 1 - n * x ≤ (1 - x) ^ n := by
  induction n with
  | zero => rw [Rat.pow_zero, show ((0 : Nat) : Rat) = 0 from rfl, Rat.zero_mul]; grind
  | succ n ih =>
    have low := Rat.mul_le_mul_of_nonneg_right ih (show 0 ≤ 1 - x by grind)
    have sq := Rat.mul_nonneg (Rat.mul_nonneg (show (0 : Rat) ≤ n from Rat.natCast_nonneg) h₀) h₀
    rw [Rat.pow_succ, Rat.natCast_add]; grind

/-- **Fault tolerance.**  If the logical error rate falls at least like the power `t` of the noise, the decoder corrects
every combination of fewer than `t` faults. -/
theorem Circuit.corrects_of_weaker {C : Circuit} (h₀ : 0 < C.den) {D : Nat → Nat} {t : Nat} {hi : Rat} (h₁ : hi ≤ 1)
    (weaker : ∀ {r : Rat}, 0 ≤ r → r ≤ 1 → ∀ {C' : Circuit}, C'.Below r C → C'.ler D ≤ r ^ t * hi) {k : Nat}
    (hk : k < t) : C.Corrects D k := by
  intro j hj s run
  apply Classical.byContradiction
  intro wrong
  -- noise so weak that the rate would be below the probability of the run
  obtain ⟨m, all⟩ : ∃ m, m = most C.ops := ⟨_, rfl⟩
  obtain ⟨den, large⟩ : ∃ den, den = 2 * C.den ^ t + 2 * (C.ops.length * m) + m + C.den + 1 := ⟨_, rfl⟩
  have pos : 0 < den := by omega
  have hm : m ≤ den := by omega
  have hd : (0 : Rat) < den := by exact_mod_cast pos
  have unit : (den : Rat) * (1 / den) = 1 := by
    have := Rat.mul_inv_cancel _ (Rat.ne_of_gt hd); rw [Rat.div_def]; grind
  have u₀ : 0 ≤ 1 / (den : Rat) := by have := part_nonneg 1 den; simpa using this
  have u₁ : 1 / (den : Rat) ≤ 1 := by have := part_one pos (show 1 ≤ den from pos); simpa using this
  have scale := ratio_unit pos (show C.den ≤ den by omega)
  have rate := weaker scale.1 scale.2 (Circuit.below_rescale h₀ (show C.den ≤ den by omega))
  have some := run_le (f := fun s => if D (parities s.m C.detectors) = parities s.m C.observables then 0 else 1) pos hm
    (fun s => by show (0 : Rat) ≤ if D (parities s.m C.detectors) = parities s.m C.observables then 0 else 1; split <;> decide) run (Nat.le_of_eq all.symm)
    (by show (1 : Rat) ≤ if D (parities s.m C.detectors) = parities s.m C.observables then 0 else 1; rw [if_neg wrong]; exact Rat.le_refl)
  have below : (1 / (den : Rat)) ^ j * (1 - (m : Rat) / den) ^ C.ops.length ≤ ((C.den : Rat) / den) ^ t * hi :=
    Rat.le_trans some rate
  -- the operations without a fault cost at most a factor of two
  have half : 1 / 2 ≤ (1 - (m : Rat) / den) ^ C.ops.length := by
    refine Rat.le_trans ?_ (one_sub_pow (part_nonneg m den) (part_one pos hm) _)
    have : (C.ops.length : Rat) * ((m : Rat) / den) = ((C.ops.length * m : Nat) : Rat) * (1 / den) := by
      rw [Rat.natCast_mul, Rat.div_def, Rat.div_def]; grind
    rw [this]
    have few : ((2 * (C.ops.length * m) : Nat) : Rat) ≤ den := by exact_mod_cast (show 2 * (C.ops.length * m) ≤ den by omega)
    have := Rat.mul_le_mul_of_nonneg_right few u₀
    rw [unit, Rat.natCast_mul] at this; grind
  have power : ∀ {i n : Nat}, i ≤ n → (1 / (den : Rat)) ^ n ≤ (1 / (den : Rat)) ^ i := fun {i n} h => by
    induction h with
    | refl => exact Rat.le_refl
    | @step n _ ih => have := Rat.mul_le_mul_of_nonneg_left u₁ (Rat.pow_nonneg u₀ (n := n)); rw [Rat.pow_succ]; grind
  obtain ⟨n, rfl⟩ : ∃ n, t = n + 1 := ⟨t - 1, by omega⟩
  have split : ((C.den : Rat) / den) ^ (n + 1) = (C.den : Rat) ^ (n + 1) * (1 / (den : Rat)) ^ (n + 1) := by
    have : ∀ i : Nat, ((C.den : Rat) / den) ^ i = (C.den : Rat) ^ i * (1 / (den : Rat)) ^ i := fun i => by
      induction i with
      | zero => simp [Rat.pow_zero]
      | succ i ih => rw [Rat.pow_succ, ih, Rat.pow_succ, Rat.pow_succ, Rat.div_def, Rat.div_def]; grind
    exact this _
  have c₀ : (0 : Rat) ≤ (C.den : Rat) ^ (n + 1) := Rat.pow_nonneg Rat.natCast_nonneg
  have v₀ : 0 < (1 / (den : Rat)) ^ n := Rat.pow_pos (by rw [Rat.div_def]; simpa [Rat.one_mul] using Rat.inv_pos.2 hd)
  -- cancel the common power
  have left : (1 / (den : Rat)) ^ n * (1 / 2) ≤ (1 / (den : Rat)) ^ j * (1 - (m : Rat) / den) ^ C.ops.length :=
    Rat.le_trans (Rat.mul_le_mul_of_nonneg_right (power (by omega)) (by grind))
      (Rat.mul_le_mul_of_nonneg_left half (Rat.pow_nonneg u₀))
  have right : ((C.den : Rat) / den) ^ (n + 1) * hi ≤ (1 / (den : Rat)) ^ n * ((C.den : Rat) ^ (n + 1) * (1 / den)) := by
    have := Rat.mul_le_mul_of_nonneg_left h₁ (Rat.pow_nonneg (part_nonneg C.den den) (n := n + 1))
    rw [split, Rat.pow_succ (1 / (den : Rat))] at this ⊢; grind
  have less : (1 : Rat) / 2 ≤ (C.den : Rat) ^ (n + 1) * (1 / den) :=
    Rat.le_of_mul_le_mul_left (Rat.le_trans left (Rat.le_trans below right)) v₀
  have much : (den : Rat) ≤ ((2 * C.den ^ (n + 1) : Nat) : Rat) := by
    have := Rat.mul_le_mul_of_nonneg_left less (Rat.le_of_lt hd)
    rw [← Rat.mul_assoc, Rat.mul_comm (den : Rat) (_ ^ _), Rat.mul_assoc, unit, Rat.mul_one] at this
    rw [Rat.natCast_mul, Rat.natCast_pow]; grind
  have : den ≤ 2 * C.den ^ (n + 1) := by exact_mod_cast much
  omega

end LerProof
