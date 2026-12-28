import LerProof.LocalFit
/-!
# Shortest ways

`dist a b` is the length of a shortest walk from `a` to `b`, and `height a` is the least that it costs to join `a` to the
boundary.  Both are whole numbers without rounding.  They serve the proofs only, no program computes them.

Where no walk leads from `a` to `b`, the distance is a number that is not below any other distance.  With this choice the
triangle inequality holds for all nodes.
-/
namespace LerProof.Net
open DecoderProof
open LerProof.Net (edges places)

/-- A walk leads from `a` to `b`. -/
def Reach (N : Net) (a b : Nat) : Prop := ∃ T, N.Walk a T b

theorem exists_least {P : Nat → Prop} (h : ∃ k, P k) : ∃ k, P k ∧ ∀ j, P j → k ≤ j := by
  obtain ⟨k, hk⟩ := h
  induction k using Nat.strongRecOn with
  | ind k ih =>
    by_cases less : ∃ j, j < k ∧ P j
    · obtain ⟨j, hj, pj⟩ := less; exact ih j hj pj
    · exact ⟨k, hk, fun j hj => Nat.le_of_not_lt fun lt => less ⟨j, lt, hj⟩⟩

theorem Walk.append {N : Net} {a b c : Nat} {S T : List Dart} (hS : N.Walk a S b) (hT : N.Walk b T c) :
    N.Walk a (S ++ T) c := by
  induction S generalizing a with
  | nil => cases hS; exact hT
  | cons d S ih => exact ⟨hS.1, hS.2.1, ih hS.2.2⟩

namespace Reach
variable {N : Net} {a b c : Nat}

theorem refl (a : Nat) : N.Reach a a := ⟨[], rfl⟩
theorem trans (h : N.Reach a b) (h' : N.Reach b c) : N.Reach a c := by
  obtain ⟨S, hS⟩ := h; obtain ⟨T, hT⟩ := h'; exact ⟨S ++ T, hS.append hT⟩

/-- No walk enters the near side. -/
theorem to_near (h : N.Reach a N.near) : a = N.near := by
  obtain ⟨T, hT⟩ := h
  induction T generalizing a with
  | nil => exact hT
  | cons d T ih => exact absurd (ih hT.2.2) hT.1.2.2.2

/-- No walk leaves the far side. -/
theorem of_far (h : N.Reach N.far a) : a = N.far := by
  obtain ⟨T, hT⟩ := h
  cases T with
  | nil => exact hT.symm
  | cons d T => exact absurd hT.2.1 hT.1.2.2.1

theorem symm (h : N.Reach a b) (ha : a ≠ N.near) (hb : b ≠ N.far) : N.Reach b a := by
  obtain ⟨T, hT⟩ := h; obtain ⟨T', hT', -⟩ := hT.turn ha hb; exact ⟨T', hT'⟩

end Reach

variable (N : Net)

/-- The length of a shortest walk, if there is a walk. -/
private theorem shortest (a b : Nat) : ∃ k, N.Reach a b → (∃ T, N.Walk a T b ∧ N.len (edges T) = k) ∧
    ∀ T, N.Walk a T b → k ≤ N.len (edges T) := by
  by_cases h : N.Reach a b
  · obtain ⟨T, hT⟩ := h
    obtain ⟨k, hk, least⟩ := exists_least (P := fun k => ∃ T, N.Walk a T b ∧ N.len (edges T) = k) ⟨_, T, hT, rfl⟩
    exact ⟨k, fun _ => ⟨hk, fun T hT => least _ ⟨T, hT, rfl⟩⟩⟩
  · exact ⟨0, fun h' => absurd h' h⟩

private noncomputable def dist₀ (a b : Nat) : Nat := (N.shortest a b).choose

/-- No distance between two nodes is larger. -/
private noncomputable def most : Nat := tot (N.n + 2) fun a => tot (N.n + 2) fun b => N.dist₀ a b

private theorem le_tot {m i : Nat} (hi : i < m) (f : Nat → Nat) : f i ≤ tot m f := by
  induction m with
  | zero => omega
  | succ m ih =>
    rw [tot]
    by_cases e : i = m
    · subst e; exact Nat.le_add_right ..
    · exact Nat.le_trans (ih (by omega)) (Nat.le_add_left ..)

open Classical in
/-- The length of a shortest walk from `a` to `b`. -/
noncomputable def dist (a b : Nat) : Nat := if N.Reach a b then N.dist₀ a b else N.most

/-- Joining `a` to the boundary costs at least this. -/
noncomputable def height (a : Nat) : Nat := min (N.dist N.near a) (N.dist a N.far)

/-- A run from `a` to `b` saves at most this. -/
noncomputable def gain (a b : Nat) : Nat := min (N.dist a b) (N.height a + N.height b)

variable {N}

theorem dist_le {a b : Nat} {T : List Dart} (hT : N.Walk a T b) : N.dist a b ≤ N.len (edges T) := by
  have h : N.Reach a b := ⟨T, hT⟩
  rw [dist, if_pos h]; exact ((N.shortest a b).choose_spec h).2 T hT

theorem dist_walk {a b : Nat} (h : N.Reach a b) : ∃ T, N.Walk a T b ∧ N.len (edges T) = N.dist a b := by
  rw [dist, if_pos h]; exact ((N.shortest a b).choose_spec h).1

private theorem dist_most {a b : Nat} (ha : a ≤ N.near) (hb : b ≤ N.near) : N.dist a b ≤ N.most := by
  rw [dist]
  split
  · exact Nat.le_trans (le_tot (m := N.n + 2) (Nat.lt_succ_of_le hb) (N.dist₀ a))
      (le_tot (m := N.n + 2) (Nat.lt_succ_of_le ha) fun a => tot (N.n + 2) fun b => N.dist₀ a b)
  · exact Nat.le_refl _

private theorem dist_none {a b : Nat} (h : ¬N.Reach a b) : N.dist a b = N.most := by rw [dist, if_neg h]

/-- Where there is no walk, the distance is not below any other. -/
theorem dist_le_none {a b a' b' : Nat} (h : ¬N.Reach a' b') (ha : a ≤ N.near) (hb : b ≤ N.near) :
    N.dist a b ≤ N.dist a' b' := dist_none h ▸ dist_most ha hb

theorem dist_bounded (N : Net) : ∃ M, ∀ a ≤ N.near, ∀ b ≤ N.near, N.dist a b ≤ M :=
  ⟨N.most, fun _ ha _ hb => dist_most ha hb⟩

theorem dist_self (a : Nat) : N.dist a a = 0 := Nat.le_zero.1 (dist_le (T := []) rfl)

theorem dist_tri {a c : Nat} (b : Nat) (ha : a ≤ N.near) (hc : c ≤ N.near) : N.dist a c ≤ N.dist a b + N.dist b c := by
  by_cases h : N.Reach a b
  · by_cases h' : N.Reach b c
    · obtain ⟨S, hS, e⟩ := dist_walk h; obtain ⟨T, hT, e'⟩ := dist_walk h'
      have := dist_le (hS.append hT)
      rw [edges, List.map_append, len_append] at this
      change _ ≤ N.len (edges S) + N.len (edges T) at this
      omega
    · have := dist_most ha hc; have := dist_none h'; omega
  · have := dist_most ha hc; have := dist_none h; omega

theorem dist_symm {a b : Nat} (ha : a < N.n) (hb : b < N.n) : N.dist a b = N.dist b a := by
  have one {a b : Nat} (ha : a < N.n) (hb : b < N.n) : N.dist a b ≤ N.dist b a := by
    by_cases h : N.Reach b a
    · obtain ⟨T, hT, e⟩ := dist_walk h
      obtain ⟨T', hT', e'⟩ := hT.turn (Nat.ne_of_lt (Nat.lt_succ_of_lt hb)) (Nat.ne_of_lt ha)
      have := dist_le hT'; omega
    · rw [dist_none h]; exact dist_most (Nat.le_of_lt (Nat.lt_succ_of_lt ha)) (Nat.le_of_lt (Nat.lt_succ_of_lt hb))
  exact Nat.le_antisymm (one ha hb) (one hb ha)

/-- An edge is a way between its ends. -/
theorem Uses.dist_le {d : Dart} (hd : N.Uses d) : N.dist d.a d.b ≤ N.w d.i := by
  simpa [len] using Net.dist_le (T := [d]) (N := N) ⟨hd, rfl, rfl⟩

theorem Uses.reach {d : Dart} (hd : N.Uses d) : N.Reach d.a d.b := ⟨[d], hd, rfl, rfl⟩

/-! ## Heights -/

@[simp] theorem height_near : N.height N.near = 0 := by rw [height, dist_self]; exact Nat.zero_min _
@[simp] theorem height_far : N.height N.far = 0 := by rw [height, dist_self]; exact Nat.min_zero _

theorem height_le_near (a : Nat) : N.height a ≤ N.dist N.near a := Nat.min_le_left ..
theorem height_le_far (a : Nat) : N.height a ≤ N.dist a N.far := Nat.min_le_right ..

private theorem node_cases {a : Nat} (ha : a ≤ N.near) : a = N.near ∨ a = N.far ∨ a < N.n := by
  change a ≤ N.n + 1 at ha
  change a = N.n + 1 ∨ a = N.n ∨ _
  omega

theorem height_le {a b : Nat} (ha : a ≤ N.near) (hb : b ≤ N.near) : N.height a ≤ N.dist a b + N.height b := by
  have hn : N.near ≤ N.near := Nat.le_refl _
  have hf : N.far ≤ N.near := Nat.le_succ _
  rcases node_cases ha with rfl | rfl | ha'
  · rw [height_near]; exact Nat.zero_le _
  · rw [height_far]; exact Nat.zero_le _
  rcases node_cases hb with rfl | rfl | hb'
  · by_cases h : N.Reach a N.near
    · have := h.to_near; change a = N.n + 1 at this; omega
    · have := dist_none h; have := height_le_near (N := N) a; have := dist_most hn ha; omega
  · have := height_le_far (N := N) a; omega
  · have h₁ := dist_tri b ha hf
    have h₂ := dist_tri b hn ha
    rw [dist_symm hb' ha'] at h₂
    simp only [height] at *; omega

theorem height_le' {a b : Nat} (ha : a ≤ N.near) (hb : b ≤ N.near) : N.height b ≤ N.dist a b + N.height a := by
  have hn : N.near ≤ N.near := Nat.le_refl _
  have hf : N.far ≤ N.near := Nat.le_succ _
  rcases node_cases hb with rfl | rfl | hb'
  · rw [height_near]; exact Nat.zero_le _
  · rw [height_far]; exact Nat.zero_le _
  rcases node_cases ha with rfl | rfl | ha'
  · have := height_le_near (N := N) b; omega
  · by_cases h : N.Reach N.far b
    · have := h.of_far; change b = N.n at this; omega
    · have := dist_none h; have := height_le_near (N := N) b; have := dist_most hn hb; omega
  · rw [dist_symm ha' hb']; exact height_le hb ha

/-! ## Gains -/

theorem gain_le_dist (a b : Nat) : N.gain a b ≤ N.dist a b := Nat.min_le_left ..

theorem height_le_gain {a b : Nat} (ha : a ≤ N.near) (hb : b ≤ N.near) :
    N.height a ≤ N.gain a b + N.height b ∧ N.height b ≤ N.gain a b + N.height a := by
  have := height_le ha hb; have := height_le' ha hb
  simp only [gain]; omega

theorem gain_tri {a b c : Nat} (ha : a ≤ N.near) (hb : b ≤ N.near) (hc : c ≤ N.near) :
    N.gain a c ≤ N.gain a b + N.gain b c := by
  have := dist_tri b ha hc
  have := height_le ha hb; have := height_le' hb hc
  simp only [gain]; omega

end LerProof.Net
