import LerProof.SyndromesTables
/-!
# The exact sum over all syndromes: a shorter list of faults

A circuit has hundreds of noisy operations, but they flip only some dozens of different sets.  Two operations that flip the same set are one operation
that flips it with the probability `q₁ + q₂ - 2 q₁ q₂`.  A depolarized pair of qubits flips `a`, `b` or `a ⊕ b`, and this is the same as three
independent flips.  So the table of all probabilities needs a step for each different set, and not for each operation.

The new list has the denominator `D`, and its numbers are rounded.  `Under` says what remains: each nonnegative quantity has at most this expected value
more, by a factor of `1 - l / D`.  This is the side that both ends need.
-/
namespace LerProof.Syndromes
open DecoderProof

/-! ## The expected value after one operation -/

section after
variable {D : Nat}

theorem after_eq (den : Nat) (c : Kind) (g : Nat → Rat) (v : Nat) :
    after den c g v = (1 - (mass c : Rat) / den) * g v + rsum c fun a => (a.1 : Rat) / den * g (v ^^^ a.2) := by
  have h₁ : rsum c (fun a => (a.1 : Rat) / den * (g (v ^^^ a.2) - g v)) = rsum c (fun a => (a.1 : Rat) / den * g (v ^^^ a.2)) - rsum c fun a => (a.1 : Rat) / den * g v := by
    rw [← rsum_sub']; exact rsum_congr fun a _ => by grind
  have h₂ : rsum c (fun a => (a.1 : Rat) / den * g v) = (mass c : Rat) / den * g v := by
    rw [mass_eq, rsum_congr (g := fun a => (g v / den) * (a.1 : Rat)) fun a _ => by rw [Rat.div_def, Rat.div_def]; grind, rsum_mul, Rat.div_def, Rat.div_def]; grind
  rw [after, h₁, h₂]; grind

private theorem share_nonneg (p D : Nat) : (0 : Rat) ≤ (p : Rat) / D := by
  have := Rat.divInt_nonneg (Int.natCast_nonneg p) (Int.natCast_nonneg D)
  rwa [Rat.divInt_eq_div] at this

private theorem cast_sub {p D : Nat} (h : p ≤ D) : ((D - p : Nat) : Rat) = D - p := by
  have : ((D - p + p : Nat) : Rat) = D := by rw [Nat.sub_add_cancel h]
  rw [Rat.natCast_add] at this; grind

private theorem share_le {p D : Nat} (D₀ : 0 < D) (h : p ≤ D) : (p : Rat) / D ≤ 1 := by
  have d₀ : (0 : Rat) < D := Rat.natCast_pos.2 D₀
  refine Rat.le_of_mul_le_mul_right ?_ d₀
  rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ (Rat.ne_of_gt d₀), Rat.mul_one, Rat.one_mul]
  exact_mod_cast h

theorem after_mono {c : Kind} (D₀ : 0 < D) (hc : mass c ≤ D) {g h : Nat → Rat} (le : ∀ v, g v ≤ h v) (v : Nat) : after D c g v ≤ after D c h v := by
  rw [after_eq, after_eq]
  have := share_le D₀ hc
  have h₁ := Rat.mul_le_mul_of_nonneg_left (le v) (show 0 ≤ 1 - (mass c : Rat) / D by grind)
  have h₂ : rsum c (fun a => (a.1 : Rat) / D * g (v ^^^ a.2)) ≤ rsum c fun a => (a.1 : Rat) / D * h (v ^^^ a.2) :=
    rsum_le fun a _ => Rat.mul_le_mul_of_nonneg_left (le _) (share_nonneg ..)
  grind

theorem after_mul (den : Nat) (c : Kind) (t : Rat) (g : Nat → Rat) (v : Nat) : after den c (fun v => t * g v) v = t * after den c g v := by
  rw [after, after, rsum_congr (g := fun a => t * ((a.1 : Rat) / den * (g (v ^^^ a.2) - g v))) fun a _ => by grind, rsum_mul]; grind

theorem after_nonneg {c : Kind} (D₀ : 0 < D) (hc : mass c ≤ D) {g : Nat → Rat} (g₀ : ∀ v, 0 ≤ g v) (v : Nat) : 0 ≤ after D c g v := by
  have := after_mono D₀ hc g₀ v
  have zero := after_mul D c 0 (fun _ => 0) v
  simp only [Rat.zero_mul] at zero
  rwa [zero] at this

theorem mean_nonneg {M : List Kind} (D₀ : 0 < D) (fair : ∀ c ∈ M, mass c ≤ D) {g : Nat → Rat} (g₀ : ∀ v, 0 ≤ g v) (v : Nat) : 0 ≤ mean D M g v := by
  induction M generalizing v with
  | nil => exact g₀ v
  | cons c M ih => exact after_nonneg D₀ (fair c List.mem_cons_self) (ih fun c hc => fair c (List.mem_cons_of_mem _ hc)) v

theorem mean_append (D : Nat) (M M' : List Kind) (g : Nat → Rat) : mean D (M ++ M') g = mean D M (mean D M' g) := by
  induction M with
  | nil => rfl
  | cons c M ih => rw [List.cons_append, mean, mean, ih]

/-- Two losses, one after the other. -/
theorem chain (_ : 0 < D) {s t : Nat} {x y z : Rat} (x₀ : 0 ≤ x) (z₀ : 0 ≤ z) (h₁ : (1 - (s : Rat) / D) * y ≤ z) (h₂ : (1 - (t : Rat) / D) * x ≤ y) :
    (1 - ((s + t : Nat) : Rat) / D) * x ≤ z := by
  have split : ((s + t : Nat) : Rat) / D = (s : Rat) / D + (t : Rat) / D := by rw [Rat.natCast_add, Rat.div_def, Rat.div_def, Rat.div_def]; grind
  have s₀ := share_nonneg s D
  have t₀ := share_nonneg t D
  rw [split]
  by_cases le : (s : Rat) / D ≤ 1
  · have h₃ := Rat.mul_le_mul_of_nonneg_left h₂ (show 0 ≤ 1 - (s : Rat) / D by grind)
    have h₄ := Rat.mul_nonneg (Rat.mul_nonneg s₀ t₀) x₀
    grind
  · have := Rat.mul_nonneg (show 0 ≤ (s : Rat) / D + (t : Rat) / D - 1 by grind) x₀
    grind

end after

/-! ## Rounding and joining -/

section steps
variable {D : Nat} (D₀ : 0 < D)
include D₀

omit D₀ in
/-- A flip that is a bit less likely. -/
private theorem less_likely (D : Nat) {P Q x y : Rat} (P₀ : 0 ≤ P) (PQ : P ≤ Q) (near : Q ≤ P + 1 / D) (half : 2 * P ≤ 1) (x₀ : 0 ≤ x) (y₀ : 0 ≤ y) :
    (1 - ((2 : Nat) : Rat) / D) * ((1 - P) * x + P * y) ≤ (1 - Q) * x + Q * y := by
  have i₀ : (0 : Rat) ≤ 1 / D := by have := share_nonneg 1 D; simpa using this
  have two : ((2 : Nat) : Rat) / D = 2 * (1 / D) := by rw [Rat.div_def, Rat.div_def]; grind
  rw [two]
  generalize (1 : Rat) / D = i at *
  have h₁ := Rat.mul_nonneg (show 0 ≤ i - (Q - P) by grind) x₀
  have h₂ := Rat.mul_nonneg (show 0 ≤ Q - P by grind) y₀
  have h₃ := Rat.mul_nonneg (Rat.mul_nonneg i₀ (show 0 ≤ 1 - 2 * P by grind)) x₀
  have h₄ := Rat.mul_nonneg (Rat.mul_nonneg i₀ P₀) y₀
  grind

omit D₀ in
private theorem near {x y z i d : Rat} (one : i * d = 1) (b : (x * d + y * d) * d ≤ z * d * d + d + 2 * (x * d * (y * d))) :
    (x + y - 2 * (x * y)) * (d * d) ≤ (z + i) * (d * d) := by
  have : i * (d * d) = d := by rw [← Rat.mul_assoc, one, Rat.one_mul]
  grind

/-- Two flips of the same set. -/
private theorem joined {q₁ q₂ : Nat} (h₁ : 2 * q₁ ≤ D) (h₂ : 2 * q₂ ≤ D) :
    let q := Nat.sub (Nat.add q₁ q₂) (Nat.succ (Nat.div (Nat.mul 2 (Nat.mul q₁ q₂)) D))
    let Q := (q₁ : Rat) / D + q₂ / D - 2 * ((q₁ : Rat) / D * (q₂ / D))
    2 * q ≤ D ∧ (q : Rat) / D ≤ Q ∧ Q ≤ (q : Rat) / D + 1 / D := by
  intro q Q
  have d₀ : (0 : Rat) < D := Rat.natCast_pos.2 D₀
  have inv := Rat.mul_inv_cancel _ (Rat.ne_of_gt d₀)
  obtain ⟨m, hm⟩ : ∃ m, m = 2 * (q₁ * q₂) := ⟨_, rfl⟩
  obtain ⟨t, ht⟩ : ∃ t, t = m / D := ⟨_, rfl⟩
  have hq : q = q₁ + q₂ - (t + 1) := by rw [ht, hm]; rfl
  have low : t * D ≤ m := ht ▸ Nat.div_mul_le_self m D
  have high : m < (t + 1) * D := by rw [ht, Nat.add_mul, Nat.one_mul]; exact Nat.lt_div_mul_add D₀
  have small : m ≤ (q₁ + q₂) * D := by
    have : m ≤ D * q₂ := by rw [hm, ← Nat.mul_assoc]; exact Nat.mul_le_mul_right _ h₁
    rw [Nat.add_mul, Nat.mul_comm q₂]; omega
  have a : q * D + m ≤ (q₁ + q₂) * D := by
    rcases Nat.le_total (t + 1) (q₁ + q₂) with le | le
    · have : q * D + (t + 1) * D = (q₁ + q₂) * D := by rw [← Nat.add_mul, hq, Nat.sub_add_cancel le]
      omega
    · rw [hq, Nat.sub_eq_zero_of_le le]; omega
  have b : (q₁ + q₂) * D ≤ q * D + D + m := by
    have : q₁ + q₂ ≤ q + (t + 1) := by omega
    have := Nat.mul_le_mul_right D this
    rw [Nat.add_mul q, Nat.add_mul t] at this; omega
  have e₁ : (q₁ : Rat) = q₁ / D * D := by rw [Rat.div_def, Rat.mul_assoc, Rat.mul_comm _ (D : Rat), inv, Rat.mul_one]
  have e₂ : (q₂ : Rat) = q₂ / D * D := by rw [Rat.div_def, Rat.mul_assoc, Rat.mul_comm _ (D : Rat), inv, Rat.mul_one]
  have e : (q : Rat) = q / D * D := by rw [Rat.div_def, Rat.mul_assoc, Rat.mul_comm _ (D : Rat), inv, Rat.mul_one]
  have one : (1 : Rat) / D * D = 1 := by rw [Rat.div_def, Rat.one_mul, Rat.mul_comm, inv]
  have a : (q : Rat) * D + 2 * (q₁ * q₂) ≤ (q₁ + q₂) * D := by rw [hm] at a; exact_mod_cast a
  have b : ((q₁ : Rat) + q₂) * D ≤ q * D + D + 2 * (q₁ * q₂) := by rw [hm] at b; exact_mod_cast b
  have h₁ : 2 * (q₁ : Rat) ≤ D := by exact_mod_cast h₁
  have h₂ : 2 * (q₂ : Rat) ≤ D := by exact_mod_cast h₂
  have dd : (0 : Rat) < D * D := Rat.mul_pos d₀ d₀
  have first : (q : Rat) / D ≤ Q := by
    refine Rat.le_of_mul_le_mul_right ?_ dd
    show (q : Rat) / D * (D * D) ≤ ((q₁ : Rat) / D + (q₂ : Rat) / D - 2 * ((q₁ : Rat) / D * ((q₂ : Rat) / D))) * (D * D)
    rw [e, e₁, e₂] at a
    generalize (q₁ : Rat) / D = x at *; generalize (q₂ : Rat) / D = y at *; generalize (q : Rat) / D = z at *; generalize (D : Rat) = d at *
    grind
  refine ⟨?_, first, ?_⟩
  · have h₃ : 2 * ((q₁ : Rat) / D) ≤ 1 := by
      refine Rat.le_of_mul_le_mul_right ?_ d₀; rw [Rat.mul_assoc, ← e₁, Rat.one_mul]; exact h₁
    have h₄ : 2 * ((q₂ : Rat) / D) ≤ 1 := by
      refine Rat.le_of_mul_le_mul_right ?_ d₀; rw [Rat.mul_assoc, ← e₂, Rat.one_mul]; exact h₂
    have h₅ := Rat.mul_nonneg (show 0 ≤ 1 - 2 * ((q₁ : Rat) / D) by grind) (show 0 ≤ 1 - 2 * ((q₂ : Rat) / D) by grind)
    have h₆ : 2 * ((q : Rat) / D) ≤ 1 := by grind
    have h₇ := Rat.mul_le_mul_of_nonneg_right h₆ (Rat.le_of_lt d₀)
    rw [Rat.mul_assoc, ← e, Rat.one_mul] at h₇
    exact_mod_cast h₇
  · refine Rat.le_of_mul_le_mul_right ?_ dd
    show ((q₁ : Rat) / D + (q₂ : Rat) / D - 2 * ((q₁ : Rat) / D * ((q₂ : Rat) / D))) * (D * D) ≤ ((q : Rat) / D + 1 / D) * (D * D)
    rw [e, e₁, e₂] at b
    generalize (q₁ : Rat) / D = x at *; generalize (q₂ : Rat) / D = y at *; generalize (q : Rat) / D = z at *; generalize (1 : Rat) / D = i at *; generalize (D : Rat) = d at *
    exact near one b

omit D₀ in
theorem after_flip (q e : Nat) (g : Nat → Rat) (v : Nat) : after D [(q, e)] g v = (1 - (q : Rat) / D) * g v + (q : Rat) / D * g (v ^^^ e) := by
  rw [after]; simp only [rsum_cons, rsum_nil]; grind

/-- What `join` finds. -/
theorem join_sound {q e : Nat} (hq : 2 * q ≤ D) (F : Kind) (hF : ∀ a ∈ F, 2 * a.1 ≤ D) {k : Kind → Bool} (h : join D q e F k = true) :
    ∃ F', k F' = true ∧ (∀ a ∈ F', 2 * a.1 ≤ D) ∧ ∀ g : Nat → Rat, (∀ v, 0 ≤ g v) → ∀ v,
      (1 - ((2 : Nat) : Rat) / D) * mean D (F'.map ([·])) g v ≤ after D [(q, e)] (mean D (F.map ([·])) g) v := by
  have fair {F : Kind} (hF : ∀ a ∈ F, 2 * a.1 ≤ D) : ∀ c ∈ F.map ([·]), mass c ≤ D := fun c hc => by
    obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hc
    have := hF a ha
    show a.1 + 0 ≤ D; omega
  have small {F : Kind} (hF : ∀ a ∈ F, 2 * a.1 ≤ D) : ∀ a ∈ (q, e) :: F, 2 * a.1 ≤ D := fun a ha => by
    rcases List.mem_cons.1 ha with rfl | ha
    · exact hq
    · exact hF a ha
  have here {F : Kind} (hF : ∀ a ∈ F, 2 * a.1 ≤ D) (g : Nat → Rat) (g₀ : ∀ v, 0 ≤ g v) (v : Nat) :
      (1 - ((2 : Nat) : Rat) / D) * mean D (((q, e) :: F).map ([·])) g v ≤ after D [(q, e)] (mean D (F.map ([·])) g) v := by
    have := Rat.mul_nonneg (share_nonneg 2 D) (mean_nonneg D₀ (fair (small hF)) g₀ v)
    show (1 - ((2 : Nat) : Rat) / D) * mean D (((q, e) :: F).map ([·])) g v ≤ mean D (((q, e) :: F).map ([·])) g v
    grind
  induction F generalizing k with
  | nil => exact ⟨_, h, small hF, here hF⟩
  | cons a F ih =>
    have hF' : ∀ b ∈ F, 2 * b.1 ≤ D := fun b hb => hF b (List.mem_cons_of_mem _ hb)
    have ha := hF a List.mem_cons_self
    change @Bool.rec (fun _ => Bool) (@Bool.rec (fun _ => Bool) (join D q e F fun F => k (a :: F)) (k ((q, e) :: a :: F)) (Nat.blt e a.2))
      (force _ fun q => k ((q, a.2) :: F)) (Nat.beq a.2 e) = true at h
    rw [sel_rec] at h
    split at h
    · next same =>
      have same : a.2 = e := Nat.eq_of_beq_eq_true same
      rw [force_true] at h
      obtain ⟨half, less, near⟩ := joined D₀ ha hq
      refine ⟨_, h, fun b hb => ?_, fun g g₀ v => ?_⟩
      · rcases List.mem_cons.1 hb with rfl | hb
        · exact half
        · exact hF' b hb
      · have m₀ := mean_nonneg D₀ (fair hF') g₀
        have both : after D [(q, e)] (mean D ((a :: F).map ([·])) g) v = (1 - ((a.1 : Rat) / D + q / D - 2 * ((a.1 : Rat) / D * (q / D)))) * mean D (F.map ([·])) g v
            + ((a.1 : Rat) / D + q / D - 2 * ((a.1 : Rat) / D * (q / D))) * mean D (F.map ([·])) g (v ^^^ e) := by
          show after D [(q, e)] (after D [(a.1, a.2)] (mean D (F.map ([·])) g)) v = _
          rw [after_flip, after_flip, after_flip, same, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]; grind
        rw [both]
        show (1 - ((2 : Nat) : Rat) / D) * after D [(_, a.2)] (mean D (F.map ([·])) g) v ≤ _
        rw [after_flip, same]
        refine less_likely D (share_nonneg ..) less near ?_ (m₀ _) (m₀ _)
        have d₀ : (0 : Rat) < D := Rat.natCast_pos.2 D₀
        refine Rat.le_of_mul_le_mul_right ?_ d₀
        rw [Rat.mul_assoc, Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ (Rat.ne_of_gt d₀), Rat.mul_one, Rat.one_mul]
        exact_mod_cast half
    · rw [sel_rec] at h
      split at h
      · exact ⟨_, h, small hF, here hF⟩
      · obtain ⟨F', h, hF₁, le⟩ := ih hF' h
        refine ⟨_, h, fun b hb => ?_, fun g g₀ v => ?_⟩
        · rcases List.mem_cons.1 hb with rfl | hb
          · exact ha
          · exact hF₁ b hb
        · have one : mass [a] ≤ D := by show a.1 + 0 ≤ D; omega
          show (1 - ((2 : Nat) : Rat) / D) * after D [a] (mean D (F'.map ([·])) g) v ≤ after D [(q, e)] (after D [a] (mean D (F.map ([·])) g)) v
          rw [after_comm, ← after_mul]
          exact after_mono D₀ one (le g g₀) v

/-! ## One operation, and all of them -/

omit D₀ in
private theorem same_le {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

private theorem unit (q : Nat) : (q : Rat) = q / D * D := by
  rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ (Rat.ne_of_gt (Rat.natCast_pos.2 D₀)), Rat.mul_one]

/-- What `lower` finds: each number is a bit smaller. -/
theorem lower_sound {den : Nat} (den₀ : 0 < den) (c : Kind) {k : Kind → Bool} (h : lower D den c k = true) :
    ∃ c', k c' = true ∧ ((mass c' : Rat) / D ≤ (mass c : Rat) / den) ∧ ∀ g : Nat → Rat, (∀ v, 0 ≤ g v) → ∀ v,
      after D c' g v - (c.length : Rat) * (1 / D) * g v ≤ after den c g v := by
  have i₀ : (0 : Rat) ≤ 1 / D := by have := share_nonneg 1 D; simpa using this
  induction c generalizing k with
  | nil => exact ⟨[], h, by show ((0 : Nat) : Rat) / D ≤ ((0 : Nat) : Rat) / den; simp [Rat.div_def], fun g _ v => by simp only [after, rsum_nil, List.length_nil]; grind⟩
  | cons a c ih =>
    change force (a.1 * D / den) (fun p => lower D den c fun c => k ((p, a.2) :: c)) = true at h
    rw [force_true] at h
    obtain ⟨c', h, small, le⟩ := ih h
    obtain ⟨p, hp⟩ : ∃ p, p = a.1 * D / den := ⟨_, rfl⟩
    rw [← hp] at h
    have d₀ : (0 : Rat) < D := Rat.natCast_pos.2 D₀
    have e₀ : (0 : Rat) < den := Rat.natCast_pos.2 den₀
    have low : (p : Rat) * den ≤ a.1 * D := by exact_mod_cast hp ▸ Nat.div_mul_le_self (a.1 * D) den
    have high : (a.1 : Rat) * D ≤ (p + 1) * den := by
      have : a.1 * D < (p + 1) * den := by rw [hp, Nat.add_mul, Nat.one_mul]; exact Nat.lt_div_mul_add den₀
      exact_mod_cast Nat.le_of_lt this
    have de : (0 : Rat) < D * den := Rat.mul_pos d₀ e₀
    have u₁ := unit D₀ p
    have u₂ := unit den₀ a.1
    have u₃ : (1 : Rat) = 1 / D * D := by simpa using unit D₀ 1
    have P₁ : (p : Rat) / D ≤ a.1 / den := by
      refine Rat.le_of_mul_le_mul_right ?_ de
      rw [u₁, u₂] at low
      generalize (p : Rat) / D = x at *; generalize (a.1 : Rat) / den = y at *; generalize (D : Rat) = d at *; generalize (den : Rat) = e at *
      grind
    have P₂ : (a.1 : Rat) / den ≤ p / D + 1 / D := by
      refine Rat.le_of_mul_le_mul_right ?_ de
      have : (a.1 : Rat) * D ≤ (p + 1 / D * D) * den := by rw [← u₃]; exact high
      rw [u₁, u₂] at this
      generalize (p : Rat) / D = x at *; generalize (a.1 : Rat) / den = y at *; generalize (1 : Rat) / D = i at *; generalize (D : Rat) = d at *; generalize (den : Rat) = e at *
      grind
    refine ⟨(p, a.2) :: c', h, ?_, fun g g₀ v => ?_⟩
    · have s₁ : (mass ((p, a.2) :: c') : Rat) / D = p / D + mass c' / D := by show ((p + mass c' : Nat) : Rat) / D = _; rw [Rat.natCast_add, Rat.div_def, Rat.div_def, Rat.div_def]; grind
      have s₂ : (mass (a :: c) : Rat) / den = a.1 / den + mass c / den := by show ((a.1 + mass c : Nat) : Rat) / den = _; rw [Rat.natCast_add, Rat.div_def, Rat.div_def, Rat.div_def]; grind
      rw [s₁, s₂]; grind
    · have le := le g g₀ v
      have m₁ := Rat.mul_nonneg (show 0 ≤ (a.1 : Rat) / den - p / D by grind) (g₀ (v ^^^ a.2))
      have m₂ := Rat.mul_nonneg (show 0 ≤ (p : Rat) / D + 1 / D - a.1 / den by grind) (g₀ v)
      simp only [after, rsum_cons, List.length_cons, Rat.natCast_add] at le ⊢
      have one : ((1 : Nat) : Rat) = 1 := rfl
      rw [one]
      generalize (p : Rat) / D = x at *; generalize (a.1 : Rat) / den = y at *; generalize (1 : Rat) / D = i at *
      generalize rsum c _ = A at *; generalize rsum c' _ = B at *
      grind

/-- A rounded operation, as a loss. -/
theorem lower_loses {den : Nat} (den₀ : 0 < den) (c : Kind) {k : Kind → Bool} (h : lower D den c k = true) :
    ∃ c', k c' = true ∧ (2 * mass c' ≤ D → ∀ g : Nat → Rat, (∀ v, 0 ≤ g v) → ∀ v,
      (1 - ((2 * c.length : Nat) : Rat) / D) * after D c' g v ≤ after den c g v) := by
  have i₀ : (0 : Rat) ≤ 1 / D := by have := share_nonneg 1 D; simpa using this
  obtain ⟨c', h, _, le⟩ := lower_sound D₀ den₀ c h
  refine ⟨c', h, fun half g g₀ v => Rat.le_trans ?_ (le g g₀ v)⟩
  have n₀ : (0 : Rat) ≤ c.length * (1 / D) := Rat.mul_nonneg Rat.natCast_nonneg i₀
  have e : ((2 * c.length : Nat) : Rat) / D = 2 * (c.length * (1 / D)) := by rw [Rat.natCast_mul, Rat.div_def, Rat.div_def]; grind
  rw [e]
  have half : 2 * ((mass c' : Rat) / D) ≤ 1 := by
    have d₀ : (0 : Rat) < D := Rat.natCast_pos.2 D₀
    refine Rat.le_of_mul_le_mul_right ?_ d₀
    rw [Rat.mul_assoc, ← unit D₀, Rat.one_mul]; exact_mod_cast half
  have more : (1 - (mass c' : Rat) / D) * g v ≤ after D c' g v := by
    have : 0 ≤ rsum c' fun a => (a.1 : Rat) / D * g (v ^^^ a.2) := rsum_nonneg fun a _ => Rat.mul_nonneg (share_nonneg ..) (g₀ _)
    rw [after_eq]; grind
  have h₁ := Rat.mul_le_mul_of_nonneg_left more (show 0 ≤ 2 * ((c.length : Rat) * (1 / D)) by grind)
  have h₂ := Rat.mul_nonneg (Rat.mul_nonneg n₀ (show 0 ≤ 1 - 2 * ((mass c' : Rat) / D) by grind)) (g₀ v)
  generalize (c.length : Rat) * (1 / D) = n at *
  grind

omit D₀ in
private theorem xor_back (v a b : Nat) : v ^^^ a ^^^ (a ^^^ b) = v ^^^ b ∧ v ^^^ b ^^^ (a ^^^ b) = v ^^^ a ∧ v ^^^ a ^^^ b = v ^^^ (a ^^^ b) := by
  refine ⟨?_, ?_, Nat.xor_assoc ..⟩
  · rw [Nat.xor_assoc, ← Nat.xor_assoc a, Nat.xor_self, Nat.zero_xor]
  · rw [Nat.xor_assoc, Nat.xor_comm a, ← Nat.xor_assoc b, Nat.xor_self, Nat.zero_xor]

omit D₀ in
/-- Four numbers with their factors. -/
private theorem four {t x₀ x₁ x₂ x₃ y₀ y₁ y₂ y₃ g₀ g₁ g₂ g₃ : Rat} (p₀ : 0 ≤ g₀) (p₁ : 0 ≤ g₁) (p₂ : 0 ≤ g₂) (p₃ : 0 ≤ g₃)
    (h₀ : t * x₀ ≤ y₀) (h₁ : t * x₁ ≤ y₁) (h₂ : t * x₂ ≤ y₂) (h₃ : t * x₃ ≤ y₃) :
    t * (x₀ * g₀ + x₁ * g₁ + x₂ * g₂ + x₃ * g₃) ≤ y₀ * g₀ + y₁ * g₁ + y₂ * g₂ + y₃ * g₃ := by
  have := Rat.mul_le_mul_of_nonneg_right h₀ p₀
  have := Rat.mul_le_mul_of_nonneg_right h₁ p₁
  have := Rat.mul_le_mul_of_nonneg_right h₂ p₂
  have := Rat.mul_le_mul_of_nonneg_right h₃ p₃
  grind

/-- A depolarized pair of qubits is three independent flips. -/
theorem splits_sound {den x y z p q r a b : Nat} (den₀ : 0 < den) (D₈ : 8 ≤ D) (h : splits D den x y z p q r = true) (g : Nat → Rat) (g₀ : ∀ v, 0 ≤ g v) (v : Nat) :
    (1 - ((8 : Nat) : Rat) / D) * after D [(p, a)] (after D [(q, b)] (after D [(r, a ^^^ b)] g)) v ≤ after den [(x, a), (y, b), (z, a ^^^ b)] g v := by
  simp only [splits, Bool.and_eq_true, Nat.ble_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨hs, hp⟩, hq⟩, hr⟩, h₀⟩, h₁⟩, h₂⟩, h₃⟩ := h
  have d₀ : (0 : Rat) < D := Rat.natCast_pos.2 D₀
  have e₀ : (0 : Rat) < den := Rat.natCast_pos.2 den₀
  have h₀ : ((((D - 8) * ((D - p) * (D - q) * (D - r) + p * q * r) * den : Nat)) : Rat) ≤ (D * D * D * D * (den - (x + y + z)) : Nat) := by exact_mod_cast h₀
  have h₁ : ((((D - 8) * (p * (D - q) * (D - r) + (D - p) * q * r) * den : Nat)) : Rat) ≤ (D * D * D * D * x : Nat) := by exact_mod_cast h₁
  have h₂ : ((((D - 8) * ((D - p) * q * (D - r) + p * (D - q) * r) * den : Nat)) : Rat) ≤ (D * D * D * D * y : Nat) := by exact_mod_cast h₂
  have h₃ : ((((D - 8) * ((D - p) * (D - q) * r + p * q * (D - r)) * den : Nat)) : Rat) ≤ (D * D * D * D * z : Nat) := by exact_mod_cast h₃
  simp only [Rat.natCast_mul, Rat.natCast_add, cast_sub D₈, cast_sub hp, cast_sub hq, cast_sub hr, cast_sub hs] at h₀ h₁ h₂ h₃
  have u₈ := unit D₀ 8
  have up := unit D₀ p
  have uq := unit D₀ q
  have ur := unit D₀ r
  have ux := unit den₀ x
  have uy := unit den₀ y
  have uz := unit den₀ z
  rw [u₈, up, uq, ur] at h₀ h₁ h₂ h₃
  rw [ux, uy, uz] at h₀
  rw [ux] at h₁
  rw [uy] at h₂
  rw [uz] at h₃
  have pos : (0 : Rat) < D * D * D * D * den := Rat.mul_pos (Rat.mul_pos (Rat.mul_pos (Rat.mul_pos d₀ d₀) d₀) d₀) e₀
  obtain ⟨back₁, back₂, both⟩ := xor_back v a b
  have left : after D [(p, a)] (after D [(q, b)] (after D [(r, a ^^^ b)] g)) v =
      ((1 - (p : Rat) / D) * (1 - (q : Rat) / D) * (1 - (r : Rat) / D) + (p : Rat) / D * (q / D) * (r / D)) * g v +
      ((p : Rat) / D * (1 - (q : Rat) / D) * (1 - (r : Rat) / D) + (1 - (p : Rat) / D) * (q / D) * (r / D)) * g (v ^^^ a) +
      ((1 - (p : Rat) / D) * (q / D) * (1 - (r : Rat) / D) + (p : Rat) / D * (1 - (q : Rat) / D) * (r / D)) * g (v ^^^ b) +
      ((1 - (p : Rat) / D) * (1 - (q : Rat) / D) * (r / D) + (p : Rat) / D * (q / D) * (1 - (r : Rat) / D)) * g (v ^^^ (a ^^^ b)) := by
    simp only [after_flip]
    rw [back₁, back₂, both, Nat.xor_assoc v, Nat.xor_self, Nat.xor_zero]; grind
  have right : after den [(x, a), (y, b), (z, a ^^^ b)] g v = (1 - ((x : Rat) / den + y / den + z / den)) * g v + (x : Rat) / den * g (v ^^^ a) +
      (y : Rat) / den * g (v ^^^ b) + (z : Rat) / den * g (v ^^^ (a ^^^ b)) := by
    rw [after]; simp only [rsum_cons, rsum_nil]; grind
  rw [left, right]
  generalize ((8 : Nat) : Rat) / D = t at *
  generalize (p : Rat) / D = P at *; generalize (q : Rat) / D = Q at *; generalize (r : Rat) / D = R at *
  generalize (x : Rat) / den = x' at *; generalize (y : Rat) / den = y' at *; generalize (z : Rat) / den = z' at *
  refine four (g₀ _) (g₀ _) (g₀ _) (g₀ _) ?_ ?_ ?_ ?_ <;> refine Rat.le_of_mul_le_mul_right ?_ pos
  · refine Rat.le_trans (same_le ?_) (Rat.le_trans h₀ (same_le ?_)) <;> grind
  · refine Rat.le_trans (same_le ?_) (Rat.le_trans h₁ (same_le ?_)) <;> grind
  · refine Rat.le_trans (same_le ?_) (Rat.le_trans h₂ (same_le ?_)) <;> grind
  · refine Rat.le_trans (same_le ?_) (Rat.le_trans h₃ (same_le ?_)) <;> grind

/-- What is left after some operations: `F` are flips and `O` are others. -/
def rest (F : Kind) (O : List Kind) : List Kind := F.map ([·]) ++ O

/-- The new list says at most what the old one says, but for the loss `l / D`. -/
structure Under (den : Nat) (S : List Kind) (D : Nat) (F : Kind) (O : List Kind) (l : Nat) : Prop where
  flips : ∀ a ∈ F, 2 * a.1 ≤ D
  others : ∀ c ∈ O, mass c ≤ D
  le : ∀ g : Nat → Rat, (∀ v, 0 ≤ g v) → ∀ v, (1 - (l : Rat) / D) * mean D (rest F O) g v ≤ mean den S g v

/-- What the new list says, from what the old one says. -/
theorem Under.back {den : Nat} {S : List Kind} {F : Kind} {O : List Kind} {l : Nat} (h : Under den S D F O l) (lt : l < D) {g : Nat → Rat} (g₀ : ∀ v, 0 ≤ g v)
    (v : Nat) : mean D (rest F O) g v ≤ D / ((D - l : Nat) : Rat) * mean den S g v := by
  have t₀ : (0 : Rat) < ((D - l : Nat) : Rat) := Rat.natCast_pos.2 (by omega)
  have le := h.le g g₀ v
  have e : ((D - l : Nat) : Rat) = (1 - (l : Rat) / D) * D := by
    have := unit D₀ l
    rw [cast_sub (Nat.le_of_lt lt)]; grind
  refine Rat.le_of_mul_le_mul_right ?_ t₀
  have := Rat.mul_le_mul_of_nonneg_right le (Rat.natCast_nonneg (a := D))
  have inv := Rat.inv_mul_cancel _ (Rat.ne_of_gt t₀)
  rw [Rat.div_def]
  have right : (D : Rat) * ((D - l : Nat) : Rat)⁻¹ * mean den S g v * ((D - l : Nat) : Rat) = mean den S g v * D := by grind
  rw [right, e]; grind

/-- One operation more. -/
private theorem Under.step {den : Nat} (den₀ : 0 < den) {S : List Kind} {F F' : Kind} {O O' : List Kind} {l t : Nat} (h : Under den S D F O l) {c : Kind}
    (hc : mass c ≤ den) (S₀ : ∀ c ∈ S, mass c ≤ den) (flips : ∀ a ∈ F', 2 * a.1 ≤ D) (others : ∀ c ∈ O', mass c ≤ D)
    (one : ∀ g : Nat → Rat, (∀ v, 0 ≤ g v) → ∀ v, (1 - (t : Rat) / D) * mean D (rest F' O') g v ≤ after den c (mean D (rest F O) g) v) :
    Under den (c :: S) D F' O' (l + t) where
  flips := flips
  others := others
  le g g₀ v := by
    have fair : ∀ c ∈ rest F' O', mass c ≤ D := fun c hc => by
      rcases List.mem_append.1 hc with hc | hc
      · obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hc
        have := flips a ha
        show a.1 + 0 ≤ D; omega
      · exact others c hc
    refine chain D₀ (mean_nonneg D₀ fair g₀ v) (after_nonneg den₀ hc (mean_nonneg den₀ S₀ g₀) v) ?_ (one g g₀ v)
    show _ ≤ after den c (mean den S g) v
    rw [← after_mul]
    exact after_mono den₀ hc (fun v => h.le g g₀ v) v

omit D₀ in
theorem if_and {a b : Bool} : (@Bool.rec (fun _ => Bool) false b a) = true ↔ a = true ∧ b = true := if_true'

/-- What `absorb` finds. -/
theorem absorb_sound {den : Nat} (den₀ : 0 < den) (D₈ : 8 ≤ D) {hints : List (List Nat)} {S : List Kind} (S₀ : ∀ c ∈ S, mass c ≤ den) {F : Kind} {O : List Kind} {l : Nat}
    (h : Under den S D F O l) {c : Kind} (hc : mass c ≤ den) {k : Kind → List Kind → Nat → Bool} (ok : absorb D den hints c F O l k = true) :
    ∃ F' O' l', Under den (c :: S) D F' O' l' ∧ k F' O' l' = true := by
  have other (ok : (lower D den c fun c' => Nat.ble (Nat.mul 2 (mass c')) D &&! force (Nat.add l (Nat.mul 2 c.length)) fun l => k F (c' :: O) l) = true) :
      ∃ F' O' l', Under den (c :: S) D F' O' l' ∧ k F' O' l' = true := by
    obtain ⟨c', ok, le⟩ := lower_loses D₀ den₀ c ok
    obtain ⟨half, ok⟩ := if_true'.1 ok
    have half : 2 * mass c' ≤ D := Nat.ble_eq ▸ half
    refine ⟨F, c' :: O, _, h.step D₀ den₀ hc S₀ h.flips (fun d hd => ?_) (fun g g₀ v => ?_), force_true.1 ok⟩
    · rcases List.mem_cons.1 hd with rfl | hd
      · omega
      · exact h.others d hd
    · have : (rest F (c' :: O)).Perm (c' :: rest F O) := List.perm_middle
      rw [mean_perm D this]
      refine le half _ (mean_nonneg D₀ (fun d hd => ?_) g₀) v
      rcases List.mem_append.1 hd with hd | hd
      · obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hd
        have := h.flips a ha
        show a.1 + 0 ≤ D; omega
      · exact h.others d hd
  have O₀ (g : Nat → Rat) (g₀ : ∀ v, 0 ≤ g v) : ∀ v, 0 ≤ mean D O g v := mean_nonneg D₀ h.others g₀
  match c, hc, ok, other with
  | [], hc, ok, _ =>
    refine ⟨F, O, l + 0, h.step D₀ den₀ hc S₀ h.flips h.others fun g g₀ v => ?_, ok⟩
    show (1 - ((0 : Nat) : Rat) / D) * _ ≤ mean D (rest F O) g v + 0
    rw [show ((0 : Nat) : Rat) / D = 0 by simp [Rat.div_def]]; grind
  | [a], hc, ok, _ =>
    change force (a.1 * D / den) (fun p => Nat.ble (Nat.mul 2 p) D &&! join D p a.2 F fun F => force (Nat.add l 4) fun l => k F O l) = true at ok
    rw [force_true] at ok
    obtain ⟨half, ok⟩ := if_true'.1 ok
    have half : 2 * (a.1 * D / den) ≤ D := Nat.ble_eq ▸ half
    obtain ⟨F', ok, small, le⟩ := join_sound D₀ half F h.flips ok
    refine ⟨F', O, l + (2 + 2), h.step D₀ den₀ hc S₀ small h.others fun g g₀ v => ?_, force_true.1 ok⟩
    have M₀ := mean_nonneg D₀ (M := rest F O) (fun d hd => ?_) g₀
    · obtain ⟨c', e, one⟩ := lower_loses D₀ den₀ [a] (k := fun c' => decide (c' = [(a.1 * D / den, a.2)])) (by show force (a.1 * D / den) (fun p => decide ([(p, a.2)] = [(a.1 * D / den, a.2)])) = true; rw [force_true]; exact decide_eq_true rfl)
      obtain rfl := of_decide_eq_true e
      refine chain D₀ (mean_nonneg D₀ (fun d hd => ?_) g₀ v) (after_nonneg den₀ hc M₀ v) (one (by show 2 * (a.1 * D / den + 0) ≤ D; exact half) _ M₀ v) ?_
      · rcases List.mem_append.1 hd with hd | hd
        · obtain ⟨b, hb, rfl⟩ := List.mem_map.1 hd
          have := small b hb
          show b.1 + 0 ≤ D; omega
        · exact h.others d hd
      · have := le (mean D O g) (O₀ g g₀) v
        rwa [← mean_append, ← mean_append] at this
    · rcases List.mem_append.1 hd with hd | hd
      · obtain ⟨b, hb, rfl⟩ := List.mem_map.1 hd
        have := h.flips b hb
        show b.1 + 0 ≤ D; omega
      · exact h.others d hd
  | [a, b, c], hc, ok, other =>
    simp only [absorb] at ok
    split at ok
    · next p q r _ =>
      rw [sel_rec] at ok
      split at ok
      · next same =>
        have same : c.2 = a.2 ^^^ b.2 := Nat.eq_of_beq_eq_true same
        obtain ⟨three, ok⟩ := if_true'.1 ok
        obtain ⟨hp, ok⟩ := if_true'.1 ok
        obtain ⟨hq, ok⟩ := if_true'.1 ok
        obtain ⟨hr, ok⟩ := if_true'.1 ok
        have hp : 2 * p ≤ D := Nat.ble_eq ▸ hp
        have hq : 2 * q ≤ D := Nat.ble_eq ▸ hq
        have hr : 2 * r ≤ D := Nat.ble_eq ▸ hr
        obtain ⟨F₁, ok, s₁, le₁⟩ := join_sound D₀ hr F h.flips ok
        obtain ⟨F₂, ok, s₂, le₂⟩ := join_sound D₀ hq F₁ s₁ ok
        obtain ⟨F₃, ok, s₃, le₃⟩ := join_sound D₀ hp F₂ s₂ ok
        have fair {F : Kind} (small : ∀ a ∈ F, 2 * a.1 ≤ D) : ∀ d ∈ F.map ([·]), mass d ≤ D := fun d hd => by
          obtain ⟨b, hb, rfl⟩ := List.mem_map.1 hd
          have := small b hb
          show b.1 + 0 ≤ D; omega
        have one (x e : Nat) (hx : 2 * x ≤ D) : mass [(x, e)] ≤ D := by show x + 0 ≤ D; omega
        refine ⟨F₃, O, l + (8 + (2 + 2 + 2)), h.step D₀ den₀ hc S₀ s₃ h.others fun g g₀ v => ?_, force_true.1 ok⟩
        have G₀ := O₀ g g₀
        have M := mean_nonneg D₀ (fair h.flips) G₀
        have M₁ := mean_nonneg D₀ (fair s₁) G₀
        have M₂ := mean_nonneg D₀ (fair s₂) G₀
        have M₃ := mean_nonneg D₀ (fair s₃) G₀
        rw [rest, rest, mean_append, mean_append]
        have e : ([a, b, c] : Kind) = [(a.1, a.2), (b.1, b.2), (c.1, a.2 ^^^ b.2)] := by rw [← same]
        rw [e] at hc ⊢
        have A₁ := after_nonneg D₀ (one r c.2 hr) M
        have A₂ := after_nonneg D₀ (one q b.2 hq) A₁
        have A₂' := after_nonneg D₀ (one q b.2 hq) M₁
        have A₃ := after_nonneg D₀ (one p a.2 hp) A₂
        refine chain D₀ (M₃ v) (after_nonneg den₀ hc M v) (splits_sound D₀ den₀ D₈ three _ M v) ?_
        rw [← same]
        -- the flips are joined one after the other, and each time a little is lost
        refine chain D₀ (s := 2 + 2) (t := 2) (M₃ v) (A₃ v) (y := after D [(p, a.2)] (mean D (F₂.map ([·])) (mean D O g)) v) ?_ (le₃ _ G₀ v)
        rw [← after_mul]
        refine after_mono D₀ (one p a.2 hp) (fun v => ?_) v
        refine chain D₀ (M₂ v) (A₂ v) (y := after D [(q, b.2)] (mean D (F₁.map ([·])) (mean D O g)) v) ?_ (le₂ _ G₀ v)
        rw [← after_mul]
        exact after_mono D₀ (one q b.2 hq) (fun v => le₁ _ G₀ v) v
      · exact other ok
    · exact other ok
  | a :: b :: c :: d :: e, _, ok, other => exact other ok
  | [a, b], _, ok, other => exact other ok

/-- **The shorter list says at most what the circuit says**, but for the loss. -/
theorem shorten_sound {den : Nat} (den₀ : 0 < den) (D₈ : 8 ≤ D) {hints : List (List Nat)} (S : List Kind) {k : Kind → List Kind → Nat → Bool}
    (ok : shorten D den hints S k = true) : (∀ c ∈ S, mass c ≤ den) ∧ ∃ F O l, Under den S D F O l ∧ k F O l = true := by
  induction S generalizing k with
  | nil =>
    refine ⟨nofun, [], [], 0, ⟨nofun, nofun, fun g g₀ v => ?_⟩, ok⟩
    show (1 - ((0 : Nat) : Rat) / D) * g v ≤ g v
    rw [show ((0 : Nat) : Rat) / D = 0 by simp [Rat.div_def]]; grind
  | cons c S ih =>
    obtain ⟨S₀, F, O, l, under, ok⟩ := ih ok
    obtain ⟨hc, ok⟩ := if_true'.1 ok
    have hc : mass c ≤ den := Nat.ble_eq ▸ hc
    refine ⟨fun d hd => ?_, absorb_sound D₀ den₀ D₈ S₀ under hc ok⟩
    rcases List.mem_cons.1 hd with rfl | hd
    · exact hc
    · exact S₀ d hd

omit D₀ in
theorem sorted_sound (F : Kind) (O : List Kind) {k : List Kind → Bool} (ok : sorted F O k = true) : ∃ M, M.Perm (rest F O) ∧ k M = true := by
  induction O generalizing k with
  | nil => exact ⟨_, by rw [rest, List.append_nil], ok⟩
  | cons c O ih =>
    obtain ⟨M, perm, ok⟩ := ih ok
    obtain ⟨M', perm', ok⟩ := insert_sound top c M ok
    exact ⟨M', perm'.trans ((perm.cons c).trans List.perm_middle.symm), ok⟩

end steps
end LerProof.Syndromes
