import LerProof.EveryLoads
/-!
# How likely the errors of each step are

Only a few places of an `X` make a given step: for a change of one check in time its five places in a round, for the others
one data qubit at up to four places and a check `X` at up to two.  The sum of their weights is the price of the step in
`EverySteps`.
-/
namespace LerProof.Memory
open DecoderProof Track

variable {d r a t s : Nat} {q : Cell}

/-! ## Who has a gate -/

theorem leads_data (h : Data d q) : Leads d s q ↔ ∃ c, CheckZ d c ∧ q = meetZ s c := by
  constructor
  · rintro ⟨g, hg, rfl⟩
    rcases mem_gates.1 hg with ⟨h₁, -, -⟩ | ⟨h₁, -, h₃⟩
    · exact absurd h (not_data_X h₁)
    · exact ⟨_, h₁, h₃⟩
  · rintro ⟨c, hc, e⟩; exact ⟨(q, c), mem_gates.2 (.inr ⟨hc, h, e⟩), rfl⟩

theorem busy_data (h : Data d q) : Busy d s q ↔ (∃ c, CheckZ d c ∧ q = meetZ s c) ∨ ∃ c, CheckX d c ∧ q = meetX s c := by
  constructor
  · rintro ⟨g, hg, rfl | rfl⟩ <;> rcases mem_gates.1 hg with ⟨h₁, h₂, h₃⟩ | ⟨h₁, h₂, h₃⟩
    · exact absurd h (not_data_X h₁)
    · exact .inl ⟨_, h₁, h₃⟩
    · exact .inr ⟨_, h₁, h₃⟩
    · exact absurd h (not_data_Z h₁)
  · rintro (⟨c, hc, e⟩ | ⟨c, hc, e⟩)
    · exact ⟨(q, c), mem_gates.2 (.inr ⟨hc, h, e⟩), .inl rfl⟩
    · exact ⟨(c, q), mem_gates.2 (.inl ⟨hc, h, e⟩), .inr rfl⟩

theorem leads_Z (h : CheckZ d q) : ¬ Leads d s q := by
  rintro ⟨g, hg, rfl⟩
  rcases mem_gates.1 hg with ⟨h₁, -, -⟩ | ⟨-, h₂, -⟩
  · exact not_Z_X h₁ h
  · exact not_data_Z h h₂

theorem busy_Z (h : CheckZ d q) : Busy d s q ↔ Data d (meetZ s q) := by
  constructor
  · rintro ⟨g, hg, e⟩
    rcases mem_gates.1 hg with ⟨h₁, h₂, -⟩ | ⟨-, h₂, h₃⟩ <;> rcases e with rfl | rfl
    · exact absurd h (not_Z_X h₁)
    · exact absurd h₂ (not_data_Z h)
    · exact absurd h₂ (not_data_Z h)
    · exact h₃ ▸ h₂
  · intro h'; exact ⟨(meetZ s q, q), mem_gates.2 (.inr ⟨h, h', rfl⟩), .inr rfl⟩

theorem leads_X (h : CheckX d q) : Leads d s q ↔ Data d (meetX s q) := by
  constructor
  · rintro ⟨g, hg, rfl⟩
    rcases mem_gates.1 hg with ⟨-, h₂, h₃⟩ | ⟨-, h₂, -⟩
    · exact h₃ ▸ h₂
    · exact absurd h₂ (not_data_X h)
  · intro h'; exact ⟨(q, meetX s q), mem_gates.2 (.inl ⟨h, h', rfl⟩), rfl⟩

theorem busy_X (h : CheckX d q) : Busy d s q ↔ Data d (meetX s q) := by
  constructor
  · rintro ⟨g, hg, e⟩
    rcases mem_gates.1 hg with ⟨-, h₂, h₃⟩ | ⟨h₁, h₂, -⟩ <;> rcases e with rfl | rfl
    · exact h₃ ▸ h₂
    · exact absurd h₂ (not_data_X h)
    · exact absurd h₂ (not_data_X h)
    · exact absurd h₁ (not_Z_X h)
  · intro h'; exact ⟨(q, meetX s q), mem_gates.2 (.inl ⟨h, h', rfl⟩), .inl rfl⟩

/-! ## The weights at each kind of qubit -/

section
variable {x y : Nat}

/-- When a data qubit meets a check `Z`. -/
theorem meets_Z (h : Data d (x, y)) :
    ((∃ c, CheckZ d c ∧ (x, y) = meetZ 0 c) ↔ (x + y) % 4 = 2 ∧ 3 ≤ x) ∧ ((∃ c, CheckZ d c ∧ (x, y) = meetZ 1 c) ↔ (x + y) % 4 = 0 ∧ x + 3 ≤ 2 * d) ∧
    ((∃ c, CheckZ d c ∧ (x, y) = meetZ 2 c) ↔ (x + y) % 4 = 0 ∧ 3 ≤ x) ∧ ((∃ c, CheckZ d c ∧ (x, y) = meetZ 3 c) ↔ (x + y) % 4 = 2 ∧ x + 3 ≤ 2 * d) := by
  unfold Data at h; unfold CheckZ meetZ; simp only [Prod.mk.injEq] at *
  exact ⟨⟨fun ⟨c, h⟩ => by omega, fun h => ⟨(x - 1, y - 1), by simp only; omega⟩⟩, ⟨fun ⟨c, h⟩ => by omega, fun h => ⟨(x + 1, y - 1), by simp only; omega⟩⟩,
    ⟨fun ⟨c, h⟩ => by omega, fun h => ⟨(x - 1, y + 1), by simp only; omega⟩⟩, ⟨fun ⟨c, h⟩ => by omega, fun h => ⟨(x + 1, y + 1), by simp only; omega⟩⟩⟩

/-- When a data qubit meets a check `X`. -/
theorem meets_X (h : Data d (x, y)) :
    ((∃ c, CheckX d c ∧ (x, y) = meetX 0 c) ↔ (x + y) % 4 = 0 ∧ 3 ≤ y) ∧ ((∃ c, CheckX d c ∧ (x, y) = meetX 1 c) ↔ (x + y) % 4 = 2 ∧ y + 3 ≤ 2 * d) ∧
    ((∃ c, CheckX d c ∧ (x, y) = meetX 2 c) ↔ (x + y) % 4 = 2 ∧ 3 ≤ y) ∧ ((∃ c, CheckX d c ∧ (x, y) = meetX 3 c) ↔ (x + y) % 4 = 0 ∧ y + 3 ≤ 2 * d) := by
  unfold Data at h; unfold CheckX meetX; simp only [Prod.mk.injEq] at *
  exact ⟨⟨fun ⟨c, h⟩ => by omega, fun h => ⟨(x - 1, y - 1), by simp only; omega⟩⟩, ⟨fun ⟨c, h⟩ => by omega, fun h => ⟨(x - 1, y + 1), by simp only; omega⟩⟩,
    ⟨fun ⟨c, h⟩ => by omega, fun h => ⟨(x + 1, y - 1), by simp only; omega⟩⟩, ⟨fun ⟨c, h⟩ => by omega, fun h => ⟨(x + 1, y + 1), by simp only; omega⟩⟩⟩

/-- A data qubit where `x + y` is not a multiple of 4: it meets a check `Z` in the steps 0 and 3 and a check `X` in between. -/
theorem weights_A (h : Data d (x, y)) (m : (x + y) % 4 = 2) :
    weight d r a t 0 (x, y) = (if t = 0 then 15 * a else 10 * a) + (if 3 ≤ x then 4 * a else 0) ∧
    weight d r a t 1 (x, y) = (if 3 ≤ x then 4 * a else 10 * a) ∧
    weight d r a t 2 (x, y) = (if y + 3 ≤ 2 * d then 4 * a else 10 * a) ∧
    weight d r a t 3 (x, y) = (if 3 ≤ y then 4 * a else 10 * a) + (if x + 3 ≤ 2 * d then 4 * a else 0) ∧
    weight d r a t 4 (x, y) = (if x + 3 ≤ 2 * d then 4 * a else 10 * a) + (if t + 1 = r then 15 * a else 0) := by
  have z : ¬ CheckZ d (x, y) := fun h' => not_data_Z h' h
  obtain ⟨z₀, z₁, z₂, z₃⟩ := meets_Z h
  obtain ⟨x₀, x₁, x₂, x₃⟩ := meets_X h
  have two : ¬ (2 : Nat) = 0 := by decide
  simp only [weight, fresh, lead, after, last, leads_data h, busy_data h, z₀, z₁, z₂, z₃, x₀, x₁, x₂, x₃, m, z, h, two, true_and, false_and, false_or,
    or_false, if_true, if_false, Nat.add_zero, and_self]

/-- The other data qubits: they meet a check `X` in the steps 0 and 3 and a check `Z` in between. -/
theorem weights_B (h : Data d (x, y)) (m : (x + y) % 4 = 0) :
    weight d r a t 0 (x, y) = (if t = 0 then 15 * a else 10 * a) ∧
    weight d r a t 1 (x, y) = (if 3 ≤ y then 4 * a else 10 * a) + (if x + 3 ≤ 2 * d then 4 * a else 0) ∧
    weight d r a t 2 (x, y) = (if x + 3 ≤ 2 * d then 4 * a else 10 * a) + (if 3 ≤ x then 4 * a else 0) ∧
    weight d r a t 3 (x, y) = (if 3 ≤ x then 4 * a else 10 * a) ∧
    weight d r a t 4 (x, y) = (if y + 3 ≤ 2 * d then 4 * a else 10 * a) + (if t + 1 = r then 15 * a else 0) := by
  have z : ¬ CheckZ d (x, y) := fun h' => not_data_Z h' h
  obtain ⟨z₀, z₁, z₂, z₃⟩ := meets_Z h
  obtain ⟨x₀, x₁, x₂, x₃⟩ := meets_X h
  have two : ¬ (0 : Nat) = 2 := by decide
  simp only [weight, fresh, lead, after, last, leads_data h, busy_data h, z₀, z₁, z₂, z₃, x₀, x₁, x₂, x₃, m, z, h, two, true_and, false_and, false_or,
    or_false, if_true, if_false, Nat.add_zero, and_self]

/-- A check `Z`: never a control. -/
theorem weights_Z (h : CheckZ d (x, y)) :
    weight d r a t 0 (x, y) = 15 * a ∧ weight d r a t 1 (x, y) = (if y + 1 ≤ 2 * d then 4 * a else 10 * a) ∧
    weight d r a t 2 (x, y) = (if y + 1 ≤ 2 * d then 4 * a else 10 * a) ∧ weight d r a t 3 (x, y) = (if 1 ≤ y then 4 * a else 10 * a) ∧
    weight d r a t 4 (x, y) = (if 1 ≤ y then 4 * a else 10 * a) + 15 * a := by
  have h' := h
  unfold CheckZ at h'
  have b₀ : Data d (meetZ 0 (x, y)) ↔ y + 1 ≤ 2 * d := by unfold Data; simp only [meetZ] at *; omega
  have b₁ : Data d (meetZ 1 (x, y)) ↔ y + 1 ≤ 2 * d := by unfold Data; simp only [meetZ] at *; omega
  have b₂ : Data d (meetZ 2 (x, y)) ↔ 1 ≤ y := by unfold Data; simp only [meetZ] at *; omega
  have b₃ : Data d (meetZ 3 (x, y)) ↔ 1 ≤ y := by unfold Data; simp only [meetZ] at *; omega
  simp only [weight, fresh, lead, after, last, leads_Z h, busy_Z h, b₀, b₁, b₂, b₃, h, true_or, if_true, if_false, Nat.add_zero, and_self]

/-- A check `X` in the steps where an `X` on it still spreads. -/
theorem weights_X (h : CheckX d (x, y)) :
    weight d r a t 1 (x, y) = (if x + 1 ≤ 2 * d then 8 * a else 10 * a) ∧
    weight d r a t 2 (x, y) = (if x + 1 ≤ 2 * d then 4 * a else 10 * a) + (if 1 ≤ x then 4 * a else 0) ∧
    weight d r a t 3 (x, y) = (if 1 ≤ x then 8 * a else 10 * a) := by
  have h' := h
  unfold CheckX at h'
  have b₀ : Data d (meetX 0 (x, y)) ↔ x + 1 ≤ 2 * d := by unfold Data; simp only [meetX] at *; omega
  have b₁ : Data d (meetX 1 (x, y)) ↔ x + 1 ≤ 2 * d := by unfold Data; simp only [meetX] at *; omega
  have b₂ : Data d (meetX 2 (x, y)) ↔ 1 ≤ x := by unfold Data; simp only [meetX] at *; omega
  have b₃ : Data d (meetX 3 (x, y)) ↔ 1 ≤ x := by unfold Data; simp only [meetX] at *; omega
  simp only [weight, lead, after, leads_X h, busy_X h, b₀, b₁, b₂, b₃]
  refine ⟨?_, trivial, ?_⟩ <;> split <;> omega

end

/-! ## The places of each kind of step -/

/-- The weights that an edge collects are those of the listed places, if no other place makes this step. -/
theorem total_le {e : Point × Point} (he : e ∈ steps d r) (l : List (Nat × Nat × Cell))
    (only : ∀ t s q, t < r → s < 5 → ends d t s q = some e → (t, s, q) ∈ l) :
    total d r a 0 r (index d r e) ≤ (l.map fun x => weight d r a x.1 x.2.1 x.2.2).sum := by
  refine Nat.le_trans (sum_le_of_mem (l' := l) (spots_nodup 0 r) fun x hx h => ?_) (sum_map_le fun x _ => by unfold hit; split <;> omega)
  have := mem_spots.1 hx
  refine only x.1 x.2.1 x.2.2 (by omega) this.2.1 (mark_index he ?_)
  by_cases e : mark d r x.1 x.2.1 x.2.2 = some (index d r e)
  · exact e
  · exact absurd (if_neg e) h

/-- All ways to make a step from `P` to `Q`. -/
theorem ends_inv {x y : Nat} {P Q : Point} (hs : s < 5) (h : ends d t s (x, y) = some (P, Q)) :
    (Data d (x, y) ∧ (x + y) % 4 = 2 ∧ (s = 0 ∧ P = seen (x - 1) (y - 1) t ∧ Q = seen (x + 1) (y + 1) t ∨
      (s = 1 ∨ s = 2 ∨ s = 3) ∧ P = seen (x - 1) (y - 1) (t + 1) ∧ Q = seen (x + 1) (y + 1) t ∨
      s = 4 ∧ P = seen (x - 1) (y - 1) (t + 1) ∧ Q = seen (x + 1) (y + 1) (t + 1))) ∨
    (Data d (x, y) ∧ (x + y) % 4 = 0 ∧ ((s = 0 ∨ s = 1) ∧ P = seen (x - 1) (y + 1) t ∧ Q = seen (x + 1) (y - 1) t ∨
      s = 2 ∧ P = seen (x - 1) (y + 1) t ∧ Q = seen (x + 1) (y - 1) (t + 1) ∨
      (s = 3 ∨ s = 4) ∧ P = seen (x - 1) (y + 1) (t + 1) ∧ Q = seen (x + 1) (y - 1) (t + 1))) ∨
    (CheckZ d (x, y) ∧ P = seen x y t ∧ Q = seen x y (t + 1)) ∨
    (CheckX d (x, y) ∧ (s = 1 ∧ P = seen x (y + 2) t ∧ Q = seen (x + 2) y t ∨ s = 2 ∧ P = seen x (y - 2) (t + 1) ∧ Q = seen x (y + 2) t ∨
      s = 3 ∧ P = seen (x - 2) y (t + 1) ∧ Q = seen x (y - 2) (t + 1))) := by
  unfold ends at h
  by_cases h₁ : Data d (x, y)
  · rw [if_pos h₁] at h
    rcases data_or h₁ with m | m <;> simp only at m
    · rw [if_pos m] at h
      refine .inl ⟨h₁, m, ?_⟩
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
      obtain rfl | rfl | rfl | rfl | rfl : s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3 ∨ s = 4 := by omega
      all_goals simp
    · rw [if_neg (by omega)] at h
      refine .inr (.inl ⟨h₁, m, ?_⟩)
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
      obtain rfl | rfl | rfl | rfl | rfl : s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3 ∨ s = 4 := by omega
      all_goals simp
  rw [if_neg h₁] at h
  by_cases h₂ : CheckZ d (x, y)
  · rw [if_pos h₂] at h
    obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
    exact .inr (.inr (.inl ⟨h₂, rfl, rfl⟩))
  rw [if_neg h₂] at h
  by_cases h₃ : CheckX d (x, y)
  · rw [if_pos h₃] at h
    refine .inr (.inr (.inr ⟨h₃, ?_⟩))
    obtain rfl | rfl | rfl | rfl | rfl : s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3 ∨ s = 4 := by omega
    · cases h
    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h); exact .inl ⟨rfl, rfl, rfl⟩
    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h); exact .inr (.inl ⟨rfl, rfl, rfl⟩)
    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h); exact .inr (.inr ⟨rfl, rfl, rfl⟩)
    · cases h
  · rw [if_neg h₃] at h; cases h

/-- `A`, `B`: the step begins at the near side, or ends at the far one.  `C`, `D`: the qubit misses one of its two checks `X`. -/
private theorem sum_110 (a : Nat) {A B C D : Prop} [Decidable A] [Decidable B] [Decidable C] [Decidable D] (h : ¬ (A ∧ B)) (h' : ¬ (C ∧ D)) :
    (if ¬ A then 4 * a else 10 * a) + ((if ¬ D then 4 * a else 10 * a) + ((if ¬ C then 4 * a else 10 * a) + if ¬ B then 4 * a else 0)) ≤
      ((if A then 22 else if B then 12 else 16) + if C ∨ D then 6 else 0) * a := by
  by_cases A <;> by_cases B <;> by_cases C <;> by_cases D <;> simp_all <;> omega

section
variable {l p b : Nat} (odd : d % 2 = 1) (hd : 2 ≤ d) (here : Here d r (l, p, b)) (low : l < d)
include odd hd here low

/-- One level and one place along `x + y`, in the same layer: an `X` on a data qubit before both or after both of its checks. -/
private theorem price_111 (he : ((l, p, b), (l + 1, p + 1, b + 1)) ∈ steps d r) (here' : Here d r (l + 1, p + 1, b + 1)) :
    total d r a 0 r (index d r ((l, p, b), (l + 1, p + 1, b + 1))) ≤ fifteenths d ((l, p, b), (l + 1, p + 1, b + 1)) * a := by
  unfold Here at here here'
  simp only at here here'
  have h : Data d (2 * l + 1, 4 * p - 2 * l + 1) := by unfold Data; omega
  refine Nat.le_trans (total_le he ((if b - p < r then [(b - p, 0, (2 * l + 1, 4 * p - 2 * l + 1))] else []) ++
    if p < b then [(b - p - 1, 4, (2 * l + 1, 4 * p - 2 * l + 1))] else []) fun t s ⟨x, y⟩ ht hs h => ?_) ?_
  · rcases ends_inv hs h with ⟨h, m, h'⟩ | ⟨h, m, h'⟩ | ⟨h, h'⟩ | ⟨h, h'⟩ <;> simp only [Data, CheckZ, CheckX] at h <;>
      simp only [seen, Prod.mk.injEq] at h' <;> split <;> split <;>
      simp only [List.mem_append, List.mem_cons, List.not_mem_nil, Prod.mk.injEq, or_false, false_or] <;> omega
  · obtain ⟨w₀, -, -, -, -⟩ := weights_A (r := r) (a := a) (t := b - p) h (by omega)
    obtain ⟨-, -, -, -, w₄⟩ := weights_A (r := r) (a := a) (t := b - p - 1) h (by omega)
    simp only [fifteenths]
    split <;> split <;> simp only [List.append_nil, List.nil_append, List.cons_append, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero, w₀, w₄] <;> grind

/-- The same between the two checks. -/
private theorem price_110 (he : ((l, p, b), (l + 1, p + 1, b)) ∈ steps d r) (here' : Here d r (l + 1, p + 1, b)) :
    total d r a 0 r (index d r ((l, p, b), (l + 1, p + 1, b))) ≤ fifteenths d ((l, p, b), (l + 1, p + 1, b)) * a := by
  unfold Here at here here'
  simp only at here here'
  have h : Data d (2 * l + 1, 4 * p - 2 * l + 1) := by unfold Data; omega
  refine Nat.le_trans (total_le he [(b - p - 1, 1, (2 * l + 1, 4 * p - 2 * l + 1)), (b - p - 1, 2, (2 * l + 1, 4 * p - 2 * l + 1)),
    (b - p - 1, 3, (2 * l + 1, 4 * p - 2 * l + 1))] fun t s ⟨x, y⟩ ht hs h => ?_) ?_
  · rcases ends_inv hs h with ⟨h, m, h'⟩ | ⟨h, m, h'⟩ | ⟨h, h'⟩ | ⟨h, h'⟩ <;> simp only [Data, CheckZ, CheckX] at h <;>
      simp only [seen, Prod.mk.injEq] at h' <;>
      (have k : x = 2 * l + 1 ∧ y = 4 * p - 2 * l + 1 ∧ t = b - p - 1 ∧ (s = 1 ∨ s = 2 ∨ s = 3) := ⟨by omega, by omega, by omega, by omega⟩
       obtain ⟨rfl, rfl, rfl, rfl | rfl | rfl⟩ := k <;> simp)
  · obtain ⟨-, w₁, w₂, w₃, -⟩ := weights_A (r := r) (a := a) (t := b - p - 1) h (by omega)
    simp only [fifteenths, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero, w₁, w₂, w₃]
    simp only [show 3 ≤ 2 * l + 1 ↔ ¬ l = 0 by omega, show 4 * p - 2 * l + 1 + 3 ≤ 2 * d ↔ ¬ 2 * p + 1 = l + d by omega,
      show 3 ≤ 4 * p - 2 * l + 1 ↔ ¬ 2 * p = l by omega, show 2 * l + 1 + 3 ≤ 2 * d ↔ ¬ l + 1 = d by omega]
    rw [if_neg (Nat.ne_of_lt (Nat.lt_succ_self l)), if_neg (Nat.ne_of_lt (Nat.lt_succ_self p)), if_pos trivial]
    exact sum_110 a (A := l = 0) (B := l + 1 = d) (C := 2 * p = l) (D := 2 * p + 1 = l + d) (by omega) (by omega)

/-- One level across `x + y`, in the same layer: an `X` on a data qubit before both or after both of its checks, or on a check `X` that spreads to
such an `X`. -/
private theorem price_100 (he : ((l, p, b), (l + 1, p, b)) ∈ steps d r) (here' : Here d r (l + 1, p, b)) :
    total d r a 0 r (index d r ((l, p, b), (l + 1, p, b))) ≤ fifteenths d ((l, p, b), (l + 1, p, b)) * a := by
  unfold Here at here here'
  simp only at here here'
  have h : Data d (2 * l + 1, 4 * p - 2 * l - 1) := by unfold Data; omega
  refine Nat.le_trans (total_le he ((if b - p < r then [(b - p, 0, (2 * l + 1, 4 * p - 2 * l - 1)), (b - p, 1, (2 * l + 1, 4 * p - 2 * l - 1))] ++
      (if l + 2 ≤ 2 * p then [(b - p, 1, (2 * l, 4 * p - 2 * l - 2))] else []) else []) ++
    if p < b then [(b - p - 1, 3, (2 * l + 1, 4 * p - 2 * l - 1)), (b - p - 1, 4, (2 * l + 1, 4 * p - 2 * l - 1))] ++
      (if 2 * p + 1 ≤ l + d then [(b - p - 1, 3, (2 * l + 2, 4 * p - 2 * l))] else []) else []) fun t s ⟨x, y⟩ ht hs h => ?_) ?_
  · rcases ends_inv hs h with ⟨h, m, h'⟩ | ⟨h, m, h'⟩ | ⟨h, h'⟩ | ⟨h, h'⟩ <;> simp only [Data, CheckZ, CheckX] at h <;>
      simp only [seen, Prod.mk.injEq] at h'
    · omega
    · obtain ⟨rfl, rfl⟩ : x = 2 * l + 1 ∧ y = 4 * p - 2 * l - 1 := ⟨by omega, by omega⟩
      rcases h' with ⟨hs, h'⟩ | ⟨-, h'⟩ | ⟨hs, h'⟩
      · obtain rfl : t = b - p := by omega
        rw [if_pos ht]
        exact List.mem_append_left _ (List.mem_append_left _ (by rcases hs with rfl | rfl <;> simp))
      · omega
      · obtain rfl : t = b - p - 1 := by omega
        refine List.mem_append_right _ ?_
        rw [if_pos (by omega)]
        exact List.mem_append_left _ (by rcases hs with rfl | rfl <;> simp)
    · omega
    · rcases h' with ⟨rfl, h'⟩ | ⟨-, h'⟩ | ⟨rfl, h'⟩
      · obtain ⟨rfl, rfl, rfl⟩ : x = 2 * l ∧ y = 4 * p - 2 * l - 2 ∧ t = b - p := ⟨by omega, by omega, by omega⟩
        rw [if_pos ht, if_pos (show l + 2 ≤ 2 * p by omega)]
        exact List.mem_append_left _ (List.mem_append_right _ (List.mem_singleton_self _))
      · omega
      · obtain ⟨rfl, rfl, rfl⟩ : x = 2 * l + 2 ∧ y = 4 * p - 2 * l ∧ t = b - p - 1 := ⟨by omega, by omega, by omega⟩
        refine List.mem_append_right _ ?_
        rw [if_pos (show p < b by omega), if_pos (show 2 * p + 1 ≤ l + d by omega)]
        exact List.mem_append_right _ (List.mem_singleton_self _)
  · obtain ⟨w₀, w₁, -, -, -⟩ := weights_B (r := r) (a := a) (t := b - p) h (by omega)
    obtain ⟨-, -, -, w₃, w₄⟩ := weights_B (r := r) (a := a) (t := b - p - 1) h (by omega)
    have now : (List.map (fun x => weight d r a x.1 x.2.1 x.2.2) (if b - p < r then [(b - p, 0, (2 * l + 1, 4 * p - 2 * l - 1)), (b - p, 1, (2 * l + 1, 4 * p - 2 * l - 1))] ++
        (if l + 2 ≤ 2 * p then [(b - p, 1, (2 * l, 4 * p - 2 * l - 2))] else []) else [])).sum ≤
          if b - p < r then (if b = p then 27 * a else 22 * a) + (if l + 1 = d then 0 else 4 * a) else 0 := by
      split
      · split
        · have x₁ := (weights_X (d := d) (r := r) (a := a) (t := b - p) (x := 2 * l) (y := 4 * p - 2 * l - 2) (by unfold CheckX; omega)).1
          simp only [List.cons_append, List.nil_append, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, w₀, w₁, x₁]
          clear w₀ w₁ w₃ w₄ x₁ he; grind
        · simp only [List.append_nil, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, w₀, w₁]
          clear w₀ w₁ w₃ w₄ he; grind
      · exact Nat.le_refl _
    have old : (List.map (fun x => weight d r a x.1 x.2.1 x.2.2) (if p < b then [(b - p - 1, 3, (2 * l + 1, 4 * p - 2 * l - 1)), (b - p - 1, 4, (2 * l + 1, 4 * p - 2 * l - 1))] ++
        (if 2 * p + 1 ≤ l + d then [(b - p - 1, 3, (2 * l + 2, 4 * p - 2 * l))] else []) else [])).sum ≤
          if p < b then (if l = 0 then 22 * a else 16 * a) + (if b - p = r then 15 * a else 0) else 0 := by
      split
      · split
        · have x₃ := (weights_X (d := d) (r := r) (a := a) (t := b - p - 1) (x := 2 * l + 2) (y := 4 * p - 2 * l) (by unfold CheckX; omega)).2.2
          simp only [List.cons_append, List.nil_append, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, w₃, w₄, x₃]
          clear w₀ w₁ w₃ w₄ x₃ he now; grind
        · simp only [List.append_nil, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, w₃, w₄]
          clear w₀ w₁ w₃ w₄ he now; grind
      · exact Nat.le_refl _
    rw [List.map_append, List.sum_append]
    refine Nat.le_trans (Nat.add_le_add now old) ?_
    clear w₀ w₁ w₃ w₄ he now old
    simp only [fifteenths]
    grind

/-- One level across `x + y`, between the two checks of a data qubit. -/
private theorem price_101 (he : ((l, p, b), (l + 1, p, b + 1)) ∈ steps d r) (here' : Here d r (l + 1, p, b + 1)) :
    total d r a 0 r (index d r ((l, p, b), (l + 1, p, b + 1))) ≤ fifteenths d ((l, p, b), (l + 1, p, b + 1)) * a := by
  unfold Here at here here'
  simp only at here here'
  have h : Data d (2 * l + 1, 4 * p - 2 * l - 1) := by unfold Data; omega
  refine Nat.le_trans (total_le he [(b - p, 2, (2 * l + 1, 4 * p - 2 * l - 1))] fun t s ⟨x, y⟩ ht hs h => ?_) ?_
  · rcases ends_inv hs h with ⟨h, m, h'⟩ | ⟨h, m, h'⟩ | ⟨h, h'⟩ | ⟨h, h'⟩ <;> simp only [Data, CheckZ, CheckX] at h <;>
      simp only [seen, Prod.mk.injEq] at h' <;>
      (have k : x = 2 * l + 1 ∧ y = 4 * p - 2 * l - 1 ∧ t = b - p ∧ (s = 2) := ⟨by omega, by omega, by omega, by omega⟩
       obtain ⟨rfl, rfl, rfl, rfl⟩ := k <;> simp)
  · obtain ⟨-, -, w₂, -, -⟩ := weights_B (r := r) (a := a) (t := b - p) h (by omega)
    simp only [fifteenths, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero, w₂]
    grind

/-- A check in two layers. -/
private theorem price_001 (he : ((l, p, b), (l, p, b + 1)) ∈ steps d r) (here' : Here d r (l, p, b + 1) ∧ 1 ≤ l) :
    total d r a 0 r (index d r ((l, p, b), (l, p, b + 1))) ≤ fifteenths d ((l, p, b), (l, p, b + 1)) * a := by
  unfold Here at here here'
  simp only at here here'
  have h : CheckZ d (2 * l, 4 * p - 2 * l) := by unfold CheckZ; omega
  refine Nat.le_trans (total_le he [(b - p, 0, (2 * l, 4 * p - 2 * l)), (b - p, 1, (2 * l, 4 * p - 2 * l)),
    (b - p, 2, (2 * l, 4 * p - 2 * l)), (b - p, 3, (2 * l, 4 * p - 2 * l)), (b - p, 4, (2 * l, 4 * p - 2 * l))] fun t s ⟨x, y⟩ ht hs h => ?_) ?_
  · rcases ends_inv hs h with ⟨h, m, h'⟩ | ⟨h, m, h'⟩ | ⟨h, h'⟩ | ⟨h, h'⟩ <;> simp only [Data, CheckZ, CheckX] at h <;>
      simp only [seen, Prod.mk.injEq] at h' <;>
      (have k : x = 2 * l ∧ y = 4 * p - 2 * l ∧ t = b - p ∧ (s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3 ∨ s = 4) := ⟨by omega, by omega, by omega, by omega⟩
       obtain ⟨rfl, rfl, rfl, rfl | rfl | rfl | rfl | rfl⟩ := k <;> simp)
  · obtain ⟨w₀, w₁, w₂, w₃, w₄⟩ := weights_Z (r := r) (a := a) (t := b - p) h
    simp only [fifteenths, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero, w₀, w₁, w₂, w₃, w₄]
    grind

omit hd in
/-- Two checks on one level: an `X` on a check `X` in the middle of a round. -/
private theorem price_010 (he : ((l, p, b), (l, p + 1, b)) ∈ steps d r) (here' : Here d r (l, p + 1, b) ∧ 1 ≤ l) :
    total d r a 0 r (index d r ((l, p, b), (l, p + 1, b))) ≤ fifteenths d ((l, p, b), (l, p + 1, b)) * a := by
  unfold Here at here here'
  simp only at here here'
  have h : CheckX d (2 * l, 4 * p - 2 * l + 2) := by unfold CheckX; omega
  refine Nat.le_trans (total_le he [(b - p - 1, 2, (2 * l, 4 * p - 2 * l + 2))] fun t s ⟨x, y⟩ ht hs h => ?_) ?_
  · rcases ends_inv hs h with ⟨h, m, h'⟩ | ⟨h, m, h'⟩ | ⟨h, h'⟩ | ⟨h, h'⟩ <;> simp only [Data, CheckZ, CheckX] at h <;>
      simp only [seen, Prod.mk.injEq] at h' <;>
      (have k : x = 2 * l ∧ y = 4 * p - 2 * l + 2 ∧ t = b - p - 1 ∧ (s = 2) := ⟨by omega, by omega, by omega, by omega⟩
       obtain ⟨rfl, rfl, rfl, rfl⟩ := k <;> simp)
  · obtain ⟨-, w₂, -⟩ := weights_X (r := r) (a := a) (t := b - p - 1) h
    simp only [fifteenths, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero, w₂]
    grind

end


/-- **The errors of each step are as likely as its price says**: at most `fifteenths d e / 15` times `a / b` together. -/
theorem total_le_price (odd : d % 2 = 1) (hd : 2 ≤ d) {e : Point × Point} (he : e ∈ steps d r) :
    total d r a 0 r (index d r e) ≤ fifteenths d e * a := by
  obtain ⟨⟨l, p, b⟩, Q⟩ := e
  obtain ⟨δ, hδ, h, here, here', low, side⟩ := (mem_steps odd).1 he
  have h : Q = shift (l, p, b) δ := h
  subst h
  simp only [kinds, List.mem_cons, List.not_mem_nil, or_false] at hδ
  rcases hδ with rfl | rfl | rfl | rfl | rfl | rfl
  · exact price_100 odd hd here low he here'
  · exact price_111 odd hd here low he here'
  · exact price_110 odd hd here low he here'
  · exact price_101 odd hd here low he here'
  · exact price_001 odd hd here low he ⟨here', side.resolve_left nofun⟩
  · exact price_010 odd here low he ⟨here', side.resolve_left nofun⟩

end LerProof.Memory
