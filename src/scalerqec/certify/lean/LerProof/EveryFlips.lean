import LerProof.EveryPass
/-!
# What one `X` flips in a memory of the surface code

One `X` on a qubit, between two layers of gates, changes two checks, or one check and a side.  `ends` lists them for every
place, every round and every step.  The rules of `EveryPass` then ask only for this: a gate in step `s` leads from the list
after it to the list before it (`flip_on`, `flip_off`).
-/
namespace LerProof.Memory
open DecoderProof Track

variable {d r t s : Nat}

/-! ## The layers -/

theorem mem_board {q : Cell} : q ∈ board d ↔ q.1 ≤ 2 * d ∧ q.2 ≤ 2 * d := by
  obtain ⟨x, y⟩ := q
  simp only [board, List.mem_flatMap, List.mem_map, List.mem_range, Prod.mk.injEq]
  constructor
  · rintro ⟨y', h, x', h', rfl, rfl⟩; omega
  · intro h; exact ⟨y, by omega, x, by omega, rfl, rfl⟩

theorem board_nodup : (board d).Nodup :=
  nodup_flatMap List.nodup_range (fun _ _ => nodup_map List.nodup_range fun _ _ _ _ h => (Prod.mk.inj h).1) fun y _ y' _ q hq hq' => by
    obtain ⟨_, _, rfl⟩ := List.mem_map.1 hq
    obtain ⟨_, _, h⟩ := List.mem_map.1 hq'
    exact (Prod.mk.inj h).2.symm

theorem mem_datas {q : Cell} : q ∈ datas d ↔ Data d q := by
  rw [datas, List.mem_filter, mem_board, decide_eq_true_eq]; exact ⟨fun h => h.2, fun h => ⟨by unfold Data at h; omega, h⟩⟩
theorem mem_checksZ {q : Cell} : q ∈ checksZ d ↔ CheckZ d q := by
  rw [checksZ, List.mem_filter, mem_board, decide_eq_true_eq]; exact ⟨fun h => h.2, fun h => ⟨by unfold CheckZ at h; omega, h⟩⟩
theorem mem_checksX {q : Cell} : q ∈ checksX d ↔ CheckX d q := by
  rw [checksX, List.mem_filter, mem_board, decide_eq_true_eq]; exact ⟨fun h => h.2, fun h => ⟨by unfold CheckX at h; omega, h⟩⟩

theorem datas_nodup : (datas d).Nodup := board_nodup.filter _
theorem checksZ_nodup : (checksZ d).Nodup := board_nodup.filter _
theorem checksX_nodup : (checksX d).Nodup := board_nodup.filter _

/-- A gate leads from a check `X` to a data qubit, or from a data qubit to a check `Z`. -/
theorem mem_gates {g : Cell × Cell} : g ∈ gates d s ↔
    CheckX d g.1 ∧ Data d g.2 ∧ g.2 = meetX s g.1 ∨ CheckZ d g.2 ∧ Data d g.1 ∧ g.1 = meetZ s g.2 := by
  obtain ⟨c, c'⟩ := g
  simp only [gates, List.mem_append, List.mem_map, List.mem_filter, mem_checksX, mem_checksZ, decide_eq_true_eq, Prod.mk.injEq]
  constructor
  · rintro (⟨q, ⟨h, h'⟩, rfl, rfl⟩ | ⟨q, ⟨h, h'⟩, rfl, rfl⟩)
    · exact .inl ⟨h, h', rfl⟩
    · exact .inr ⟨h, h', rfl⟩
  · rintro (⟨h, h', rfl⟩ | ⟨h, h', rfl⟩)
    · exact .inl ⟨c, ⟨h, h'⟩, rfl, rfl⟩
    · exact .inr ⟨c', ⟨h, h'⟩, rfl, rfl⟩

theorem meetZ_inj {q q' : Cell} (h : Data d (meetZ s q)) (e : meetZ s q = meetZ s q') : q = q' := by
  obtain ⟨x, y⟩ := q; obtain ⟨x', y'⟩ := q'
  unfold meetZ Data at *
  split at h <;> simp only [Prod.mk.injEq] at * <;> omega

theorem meetX_inj {q q' : Cell} (h : Data d (meetX s q)) (e : meetX s q = meetX s q') : q = q' := by
  obtain ⟨x, y⟩ := q; obtain ⟨x', y'⟩ := q'
  unfold meetX Data at *
  split at h <;> simp only [Prod.mk.injEq] at * <;> omega

theorem gates_nodup : (gates d s).Nodup := by
  refine List.nodup_append.2 ⟨nodup_map (checksX_nodup.filter _) fun _ _ _ _ h => (Prod.mk.inj h).1,
    nodup_map (checksZ_nodup.filter _) fun _ _ _ _ h => (Prod.mk.inj h).2, fun g hg g' hg' e => ?_⟩
  subst e
  obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hg
  obtain ⟨q', hq', e⟩ := List.mem_map.1 hg'
  have a := mem_checksX.1 (List.mem_filter.1 hq).1
  have b := of_decide_eq_true (List.mem_filter.1 hq').2
  rw [(Prod.mk.inj e).1] at b
  unfold CheckX Data at *; omega

/-- No qubit has two gates in one step. -/
theorem gates_once : ∀ g ∈ gates d s, ∀ g' ∈ gates d s, g.1 = g'.1 → g = g' := by
  intro g hg g' hg' e
  rcases mem_gates.1 hg with ⟨h₁, h₂, h₃⟩ | ⟨h₁, h₂, h₃⟩ <;> rcases mem_gates.1 hg' with ⟨h₁', h₂', h₃'⟩ | ⟨h₁', h₂', h₃'⟩
  · exact Prod.ext e (by rw [h₃, h₃', e])
  · rw [e] at h₁; unfold CheckX Data at *; omega
  · rw [e] at h₂; unfold CheckX Data at *; omega
  · exact Prod.ext e (meetZ_inj (h₃ ▸ h₂) (h₃ ▸ h₃' ▸ e))

/-- A data qubit does not meet a check `X` and a check `Z` in the same step. -/
private theorem meet_apart {q q' : Cell} (x : CheckX d q) (z : CheckZ d q') (h : Data d (meetX s q)) : meetX s q ≠ meetZ s q' := by
  obtain ⟨x, y⟩ := q; obtain ⟨x', y'⟩ := q'
  intro e
  unfold meetX meetZ CheckX CheckZ Data at *
  split at h <;> simp only [Prod.mk.injEq] at * <;> omega

theorem gates_apart : ∀ g ∈ gates d s, ∀ g' ∈ gates d s, g.2 ≠ g'.1 := by
  intro g hg g' hg' e
  rcases mem_gates.1 hg with ⟨h₁, h₂, h₃⟩ | ⟨h₁, h₂, h₃⟩ <;> rcases mem_gates.1 hg' with ⟨h₁', h₂', h₃'⟩ | ⟨h₁', h₂', h₃'⟩
  · rw [e] at h₂; unfold CheckX Data at *; omega
  · exact meet_apart h₁ h₁' (h₃ ▸ h₂) (h₃ ▸ h₃' ▸ e)
  · rw [e] at h₁; unfold CheckX CheckZ at *; omega
  · rw [e] at h₁; unfold CheckZ Data at *; omega

theorem gates_once' : ∀ g ∈ gates d s, ∀ g' ∈ gates d s, g.2 = g'.2 → g = g' := by
  intro g hg g' hg' e
  rcases mem_gates.1 hg with ⟨h₁, h₂, h₃⟩ | ⟨h₁, h₂, h₃⟩ <;> rcases mem_gates.1 hg' with ⟨h₁', h₂', h₃'⟩ | ⟨h₁', h₂', h₃'⟩
  · exact Prod.ext (meetX_inj (h₃ ▸ h₂) (h₃ ▸ h₃' ▸ e)) e
  · rw [e] at h₂; unfold CheckZ Data at *; omega
  · rw [e] at h₁; unfold CheckZ Data at *; omega
  · exact Prod.ext (by rw [h₃, h₃', e]) e

theorem gates_here : ∀ g ∈ gates d s, g.1.1 ≤ 2 * d ∧ g.2.1 ≤ 2 * d := by
  intro g hg
  rcases mem_gates.1 hg with ⟨h₁, h₂, -⟩ | ⟨h₁, h₂, -⟩ <;> unfold Data at h₂
  · unfold CheckX at h₁; omega
  · unfold CheckZ at h₁; omega

/-! ## Two ends for each `X` -/

/-- The check `Z` at `(x, y)` in layer `t`. -/
def seen (x y t : Nat) : Point := (x / 2, (x + y) / 4, (x + y) / 4 + t)

/-- **What one more `X` on the qubit at `q` changes**, before step `s` of round `t`, where `s = 4` is after the last step.  An
`X` on a data qubit changes its two checks `Z`: in this layer if they have not met it yet, otherwise in the next one.  An `X` on a
check `Z` changes its result.  An `X` on a check `X` spreads to the data qubits which it has not met yet. -/
def ends (d t s : Nat) (q : Cell) : Option (Point × Point) :=
  if Data d q then
    if (q.1 + q.2) % 4 = 2 then
      some (seen (q.1 - 1) (q.2 - 1) (if s = 0 then t else t + 1), seen (q.1 + 1) (q.2 + 1) (if s ≤ 3 then t else t + 1))
    else some (seen (q.1 - 1) (q.2 + 1) (if s ≤ 2 then t else t + 1), seen (q.1 + 1) (q.2 - 1) (if s ≤ 1 then t else t + 1))
  else if CheckZ d q then some (seen q.1 q.2 t, seen q.1 q.2 (t + 1))
  else if CheckX d q then
    if s = 1 then some (seen q.1 (q.2 + 2) t, seen (q.1 + 2) q.2 t)
    else if s = 2 then some (seen q.1 (q.2 - 2) (t + 1), seen q.1 (q.2 + 2) t)
    else if s = 3 then some (seen (q.1 - 2) q.2 (t + 1), seen q.1 (q.2 - 2) (t + 1))
    else none
  else none

variable (d r) in
/-- What is seen of a change at `P`: its own bit for a check, the bit above all checks at the near side, nothing at the far side. -/
def code (P : Point) : Nat :=
  if P.1 = 0 then 2 ^ (places d r).length else if d ≤ P.1 then 0 else 2 ^ (places d r).idxOf P

variable (d r) in
/-- What is seen of one more `X`. -/
def flip (t s : Nat) (q : Cell) : Nat := (ends d t s q).elim 0 fun e => code d r e.1 ^^^ code d r e.2

theorem code_near {y t : Nat} : code d r (seen 0 y t) = 2 ^ (places d r).length := if_pos rfl
theorem code_far {x y t : Nat} (hd : 0 < d) (h : 2 * d ≤ x) : code d r (seen x y t) = 0 := by
  have l : (seen x y t).1 = x / 2 := rfl
  unfold code; rw [if_neg (by omega), if_pos (by omega)]

section
variable {q : Cell}

theorem flip_A (h : Data d q) (m : (q.1 + q.2) % 4 = 2) : flip d r t s q =
    code d r (seen (q.1 - 1) (q.2 - 1) (if s = 0 then t else t + 1)) ^^^ code d r (seen (q.1 + 1) (q.2 + 1) (if s ≤ 3 then t else t + 1)) := by
  simp only [flip, ends, if_pos h, if_pos m, Option.elim_some]

theorem flip_B (h : Data d q) (m : (q.1 + q.2) % 4 = 0) : flip d r t s q =
    code d r (seen (q.1 - 1) (q.2 + 1) (if s ≤ 2 then t else t + 1)) ^^^ code d r (seen (q.1 + 1) (q.2 - 1) (if s ≤ 1 then t else t + 1)) := by
  simp only [flip, ends, if_pos h, if_neg (show ¬ (q.1 + q.2) % 4 = 2 by omega), Option.elim_some]

theorem data_or {q : Cell} (h : Data d q) : (q.1 + q.2) % 4 = 2 ∨ (q.1 + q.2) % 4 = 0 := by unfold Data at h; omega

theorem not_data_Z (h : CheckZ d q) : ¬ Data d q := by unfold CheckZ Data at *; omega
theorem not_data_X (h : CheckX d q) : ¬ Data d q := by unfold CheckX Data at *; omega
theorem not_Z_X (h : CheckX d q) : ¬ CheckZ d q := by unfold CheckX CheckZ at *; omega

theorem flip_Z (h : CheckZ d q) : flip d r t s q = code d r (seen q.1 q.2 t) ^^^ code d r (seen q.1 q.2 (t + 1)) := by
  simp only [flip, ends, if_neg (not_data_Z h), if_pos h, Option.elim_some]

theorem flip_X (h : CheckX d q) : flip d r t 0 q = 0 ∧
    flip d r t 1 q = code d r (seen q.1 (q.2 + 2) t) ^^^ code d r (seen (q.1 + 2) q.2 t) ∧
    flip d r t 2 q = code d r (seen q.1 (q.2 - 2) (t + 1)) ^^^ code d r (seen q.1 (q.2 + 2) t) ∧
    flip d r t 3 q = code d r (seen (q.1 - 2) q.2 (t + 1)) ^^^ code d r (seen q.1 (q.2 - 2) (t + 1)) ∧ flip d r t 4 q = 0 := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> simp [flip, ends, if_neg (not_data_X h), if_neg (not_Z_X h), if_pos h]

theorem flip_none (h₁ : ¬ Data d q) (h₂ : ¬ CheckZ d q) (h₃ : ¬ CheckX d q) : flip d r t s q = 0 := by
  simp only [flip, ends, if_neg h₁, if_neg h₂, if_neg h₃, Option.elim_none]
end

/-- **A gate of step `s`** adds to what its control flips after it what its target flips after it. -/
theorem flip_on (hs : s < 4) : ∀ g ∈ gates d s, flip d r t s g.1 = flip d r t (s + 1) g.1 ^^^ flip d r t (s + 1) g.2 := by
  intro ⟨c, c'⟩ hg
  have second (a b b' : Nat) : a ^^^ b = a ^^^ b' ^^^ (b ^^^ b') := by
    rw [Nat.xor_comm b, Nat.xor_assoc, ← Nat.xor_assoc b', Nat.xor_self, Nat.zero_xor]
  have both (a b c : Nat) : a ^^^ b = c ^^^ a ^^^ (c ^^^ b) := by
    rw [Nat.xor_comm c a, Nat.xor_assoc, ← Nat.xor_assoc c, Nat.xor_self, Nat.zero_xor]
  have first (a a' b : Nat) : a ^^^ b = a' ^^^ b ^^^ (a ^^^ a') := by
    rw [Nat.xor_comm a, Nat.xor_comm a a', Nat.xor_comm a' b]; exact second b a a' ▸ by rw [Nat.xor_comm a a']
  rcases mem_gates.1 hg with ⟨h₁, h₂, h₃⟩ | ⟨h₁, h₂, h₃⟩ <;> simp only at h₁ h₂ h₃ ⊢ <;> subst h₃
  · obtain ⟨x, y⟩ := c
    obtain ⟨f₀, f₁, f₂, f₃, f₄⟩ := flip_X (r := r) (t := t) h₁
    unfold CheckX at h₁; simp only at h₁ f₀ f₁ f₂ f₃ f₄
    obtain rfl | rfl | rfl | rfl : s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3 := by omega
    · rw [f₀, f₁, flip_B h₂ (by simp only [meetX]; omega)]
      simp [meetX]
    · rw [f₁, f₂, flip_A h₂ (by simp only [meetX]; omega)]
      simp only [meetX, Nat.add_sub_cancel, show y - 1 - 1 = y - 2 by omega, show y - 1 + 1 = y by omega]
      exact both _ _ _
    · rw [f₂, f₃, flip_A h₂ (by simp only [meetX] at *; unfold Data at h₂; omega)]
      unfold Data at h₂
      simp only [meetX] at h₂
      simp only [meetX, Nat.add_sub_cancel, show x - 1 - 1 = x - 2 by omega, show x - 1 + 1 = x by omega]
      exact both _ _ _
    · rw [f₃, f₄, flip_B h₂ (by simp only [meetX] at *; unfold Data at h₂; omega)]
      unfold Data at h₂
      simp only [meetX] at h₂
      simp [meetX, show x - 1 - 1 = x - 2 by omega, show x - 1 + 1 = x by omega, show y - 1 - 1 = y - 2 by omega, show y - 1 + 1 = y by omega]
  · obtain ⟨x, y⟩ := c'
    rw [flip_Z (r := r) (t := t) (s := s + 1) h₁]
    unfold CheckZ at h₁; simp only at h₁ ⊢
    obtain rfl | rfl | rfl | rfl : s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3 := by omega
    · rw [flip_A h₂ (by simp only [meetZ]; omega), flip_A h₂ (by simp only [meetZ]; omega)]
      exact first _ _ _
    · rw [flip_B h₂ (by simp only [meetZ]; omega), flip_B h₂ (by simp only [meetZ]; omega)]
      simp only [meetZ, Nat.add_sub_cancel, show x - 1 + 1 = x by omega]
      exact second _ _ _
    · have : Data d (x + 1, y - 1) := h₂
      unfold Data at this; simp only at this
      rw [flip_B h₂ (by simp only [meetZ]; omega), flip_B h₂ (by simp only [meetZ]; omega)]
      simp only [meetZ, Nat.add_sub_cancel, show y - 1 + 1 = y by omega]
      exact first _ _ _
    · have : Data d (x - 1, y - 1) := h₂
      unfold Data at this; simp only at this
      rw [flip_A h₂ (by simp only [meetZ]; omega), flip_A h₂ (by simp only [meetZ]; omega)]
      simp only [meetZ, show x - 1 + 1 = x by omega, show y - 1 + 1 = y by omega]
      exact second _ _ _

/-- What is not the control of a gate in step `s` flips the same before and after it. -/
theorem flip_off (hd : 0 < d) (hs : s < 4) (q : Cell) (off : ∀ g ∈ gates d s, q ≠ g.1) : flip d r t s q = flip d r t (s + 1) q := by
  have far {x y y' t t' : Nat} (h : 2 * d ≤ x) : code d r (seen x y t) = code d r (seen x y' t') := by rw [code_far hd h, code_far hd h]
  have near {x y y' t t' : Nat} (h : x = 0) : code d r (seen x y t) = code d r (seen x y' t') := by rw [h, code_near, code_near]
  by_cases h₁ : Data d q
  · have none (c : Cell) (e : q = meetZ s c) : ¬ CheckZ d c := fun h => off _ (mem_gates.2 (.inr ⟨h, h₁, e⟩) : (q, c) ∈ _) rfl
    obtain ⟨x, y⟩ := q
    have h := h₁
    unfold Data at h; simp only at h
    rcases data_or h₁ with m | m <;> simp only at m
    · rw [flip_A h₁ m, flip_A h₁ m]
      obtain rfl | rfl | rfl | rfl : s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3 := by omega
      · have := none (x - 1, y - 1) (by simp only [meetZ, Prod.mk.injEq]; omega)
        unfold CheckZ at this
        exact congrArg (· ^^^ _) (near (by simp only at this ⊢; omega))
      · rfl
      · rfl
      · have := none (x + 1, y + 1) (by simp only [meetZ, Prod.mk.injEq]; omega)
        unfold CheckZ at this
        exact congrArg (_ ^^^ ·) (far (by simp only at this ⊢; omega))
    · rw [flip_B h₁ m, flip_B h₁ m]
      obtain rfl | rfl | rfl | rfl : s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3 := by omega
      · rfl
      · have := none (x + 1, y - 1) (by simp only [meetZ, Prod.mk.injEq]; omega)
        unfold CheckZ at this
        exact congrArg (_ ^^^ ·) (far (by simp only at this ⊢; omega))
      · have := none (x - 1, y + 1) (by simp only [meetZ, Prod.mk.injEq]; omega)
        unfold CheckZ at this
        exact congrArg (· ^^^ _) (near (by simp only at this ⊢; omega))
      · rfl
  by_cases h₂ : CheckZ d q
  · rw [flip_Z h₂, flip_Z h₂]
  by_cases h₃ : CheckX d q
  · have none : ¬ Data d (meetX s q) := fun h => off _ (mem_gates.2 (.inl ⟨h₃, h, rfl⟩) : (q, meetX s q) ∈ _) rfl
    obtain ⟨f₀, f₁, f₂, f₃, f₄⟩ := flip_X (r := r) (t := t) h₃
    obtain ⟨x, y⟩ := q
    unfold CheckX at h₃; unfold Data at none; simp only at h₃ f₀ f₁ f₂ f₃ f₄
    obtain rfl | rfl | rfl | rfl : s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3 := by omega
    all_goals simp only [meetX] at none
    · rw [f₀, f₁, code_far hd (by omega), code_far hd (by omega)]; rfl
    · rw [f₁, f₂, code_far hd (by omega), code_far hd (by omega), code_far hd (by omega)]
    · obtain rfl : x = 0 := by omega
      rw [f₂, f₃, code_near, code_near, code_near]
    · obtain rfl : x = 0 := by omega
      rw [f₃, f₄, code_near, code_near, Nat.xor_self]
  · rw [flip_none h₁ h₂ h₃, flip_none h₁ h₂ h₃]

/-! ## The errors of the circuit are the steps of the graph -/

variable (d r) in
/-- What is seen of each step. -/
def signs : List Nat := (steps d r).map fun e => code d r e.1 ^^^ code d r e.2

variable (d r) in
/-- The number of the step that one more `X` makes. -/
def mark (t s : Nat) (q : Cell) : Option Nat := (ends d t s q).bind fun e => if e ∈ steps d r then some (index d r e) else none

/-- The two ends are a step, or nothing is seen of them. -/
theorem ends_step (odd : d % 2 = 1) (hd : 2 ≤ d) (ht : t < r) {q : Cell} {e : Point × Point} (h : ends d t s q = some e) :
    e ∈ steps d r ∨ code d r e.1 ^^^ code d r e.2 = 0 := by
  have step (δ : Point) (hδ : δ ∈ kinds) {P Q : Point} (h : Q = shift P δ ∧ Here d r P ∧ Here d r Q ∧ P.1 < d ∧ (δ.1 = 1 ∨ 1 ≤ P.1)) :
      (P, Q) ∈ steps d r := (mem_steps odd).2 ⟨δ, hδ, h⟩
  obtain ⟨x, y⟩ := q
  unfold ends at h
  split at h
  · next h₁ =>
    unfold Data at h₁; simp only at h₁
    left
    split at h <;> cases h
    · by_cases one : 1 ≤ s ∧ s ≤ 3
      · rw [if_neg (by omega), if_pos one.2]
        exact step (1, 1, 0) (by decide) (by simp only [seen, shift, Here, Prod.mk.injEq, true_or, and_true]; omega)
      · refine step (1, 1, 1) (by decide) ?_
        rw [show (if s ≤ 3 then t else t + 1) = if s = 0 then t else t + 1 by split <;> split <;> omega]
        simp only [seen, shift, Here, Prod.mk.injEq, true_or, and_true]
        split <;> omega
    · by_cases two : s = 2
      · rw [if_pos (by omega), if_neg (by omega)]
        exact step (1, 0, 1) (by decide) (by simp only [seen, shift, Here, Prod.mk.injEq, true_or, and_true]; omega)
      · refine step (1, 0, 0) (by decide) ?_
        rw [show (if s ≤ 2 then t else t + 1) = if s ≤ 1 then t else t + 1 by split <;> split <;> omega]
        simp only [seen, shift, Here, Prod.mk.injEq, true_or, and_true]
        split <;> omega
  split at h
  · next h₁ =>
    unfold CheckZ at h₁; simp only at h₁
    cases h
    exact .inl (step (0, 0, 1) (by decide) (by simp only [seen, shift, Here, Prod.mk.injEq]; omega))
  split at h
  · next h₁ =>
    unfold CheckX at h₁; simp only at h₁
    split at h
    · cases h
      by_cases side : x = 2 * d
      · right; rw [code_far (by omega) (by omega), code_far (by omega) (by omega)]; rfl
      · exact .inl (step (1, 0, 0) (by decide) (by simp only [seen, shift, Here, Prod.mk.injEq, true_or, and_true]; omega))
    split at h
    · cases h
      by_cases side : x = 2 * d
      · right; rw [code_far (by omega) (by omega), code_far (by omega) (by omega)]; rfl
      by_cases side' : x = 0
      · right; subst side'; rw [code_near, code_near, Nat.xor_self]
      · exact .inl (step (0, 1, 0) (by decide) (by simp only [seen, shift, Here, Prod.mk.injEq]; omega))
    split at h
    · cases h
      by_cases side' : x = 0
      · right; subst side'
        show code d r (seen 0 y (t + 1)) ^^^ code d r (seen 0 (y - 2) (t + 1)) = 0
        rw [code_near, code_near, Nat.xor_self]
      · exact .inl (step (1, 0, 0) (by decide) (by simp only [seen, shift, Here, Prod.mk.injEq, true_or, and_true]; omega))
    · cases h
  · cases h

/-- **One more `X` flips what is seen of its step.** -/
theorem does (odd : d % 2 = 1) (hd : 2 ≤ d) (ht : t < r) (q : Cell) : Does (signs d r) (flip d r t s q) (mark d r t s q) := by
  unfold flip mark
  cases h : ends d t s q with
  | none => exact .nothing _
  | some e =>
    simp only [Option.elim_some, Option.bind_some]
    split
    · next mem =>
      have at_index : (steps d r)[index d r e]? = some e :=
        (List.getElem?_eq_getElem (index_lt mem)).trans (congrArg some (List.getElem_idxOf (index_lt mem)))
      exact .edge (by rw [signs, List.getElem?_map, at_index]; rfl)
    · next no =>
      rw [(ends_step odd hd ht h).resolve_left no]; exact .nothing _

theorem mark_index {q : Cell} {e : Point × Point} (he : e ∈ steps d r) (h : mark d r t s q = some (index d r e)) : ends d t s q = some e := by
  unfold mark at h
  cases h' : ends d t s q with
  | none => rw [h'] at h; cases h
  | some e' =>
    rw [h', Option.bind_some] at h
    split at h
    · next mem =>
      rw [← steps_index he, ← Option.some.inj h, steps_index mem]
    · cases h

end LerProof.Memory
