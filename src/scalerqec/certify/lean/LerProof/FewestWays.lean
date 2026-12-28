import LerProof.FewestDist
/-!
# Soundness of the tables of the search for the fewest faults: ways in the graph

A distance below the radius is exact, and so is the distance to the boundary.
-/
namespace LerProof.FewestTables
open DecoderProof
open Net (edges)
variable {C : FewestTables} {near far : C.Ref}

/-! ## No way is shorter than the distance -/

/-- No link shortens a distance, unless it enters the near side or leaves the far side. -/
theorem no_shortcut (h : C.Sites near far) {d : Dart} (hd : C.net.Uses d) {j : Nat} (hj : j < C.n + 2)
    (hn : d.a = C.n + 1 → j = C.n + 1) : C.E j d.a ≤ C.E j d.b + (C.base.link d.i).w ∧ (C.base.link d.i).w ≤ C.W := by
  have hb : d.b ≤ C.n + 1 := Nat.le_succ_of_le (hd.end_le (net_ok h))
  obtain ⟨A, hA, hi, ha⟩ := ((arms_facts h hb).dart h hd).1 rfl
  have arm := (arms_facts h hb).arm A hA
  have near : d.b ≠ C.n + 1 := hd.2.2.2
  rw [← hi]
  refine ⟨?_, arm.w_le⟩
  by_cases e : d.a = C.n + 1
  · rw [hn e, e, (col_facts h (Nat.le_refl _)).refl]
    exact arm.start near (ha.trans e)
  · have := arm.step near (ha ▸ e) (ha ▸ hd.2.2.1) j hj
    rwa [ha] at this

theorem lower (h : C.Sites near far) {j : Nat} (hj : j < C.n + 2) {T : List Dart} {a b : Nat} (hT : C.net.Walk a T b)
    (hn : a = C.n + 1 → j = C.n + 1) : C.E j a ≤ C.E j b + C.net.len (edges T) := by
  induction T generalizing a with
  | nil => cases hT; exact Nat.le_add_right _ _
  | cons d T ih =>
    obtain ⟨hd, rfl, hT⟩ := hT
    have one := (no_shortcut h hd hj hn).1
    have rest := ih hT fun e => absurd e hd.2.2.2
    simp only [edges, List.map_cons, Net.len] at rest ⊢
    change _ ≤ _ + ((C.base.link d.i).w + _)
    omega

/-! ## Distances below the radius are attained -/

theorem path (h : C.Sites near far) {b j : Nat} (hb : b ≤ C.n + 1) (hj : j < C.n + 2) (hf : j ≠ C.n)
    (hn : b = C.n + 1 → j = C.n + 1) (pos : 0 < C.E j b) :
    ∃ T, C.net.Walk j T b ∧ C.net.len (edges T) + C.E j b ≤ C.ρ := by
  by_cases e : j = b
  · subst e; exact ⟨[], rfl, by rw [(col_facts h hb).refl]; simp [Net.len]⟩
  · have near : b ≠ C.n + 1 := fun x => e ((hn x).trans x.symm)
    obtain ⟨A, hA, far', hn', le⟩ := (arms_facts h hb).hits j near pos e hf hj
    have hd := ((arms_facts h hb).arm A hA).back far' near
    have w := (net_ok h).pos A.i hd.1
    change 0 < (C.base.link A.i).w at w
    have ha : A.to.a ≤ C.n + 1 := hd.le (net_ok h)
    have := ((col_facts h ha).col j).1
    change C.E j A.to.a ≤ _ at this
    obtain ⟨T, hT, len⟩ := path h ha hj hf hn' (by omega)
    refine ⟨T ++ [⟨A.i, A.to.a, b⟩], hT.snoc (d := ⟨A.i, A.to.a, b⟩) hd, ?_⟩
    rw [edges, List.map_append, Net.len_append]
    change C.net.len (edges T) + ((C.base.link A.i).w + 0) + _ ≤ _
    omega
termination_by C.ρ - C.E j b
decreasing_by omega

/-- The distance is symmetric. -/
theorem symm (h : C.Sites near far) {a b : Nat} (ha : a ≤ C.n + 1) (hb : b ≤ C.n + 1) : C.E a b = C.E b a := by
  have one {a b : Nat} (ha : a < C.n) (hb : b < C.n) : C.E a b ≤ C.E b a := by
    rcases Nat.eq_zero_or_pos (C.E a b) with e | pos
    · omega
    obtain ⟨T, hT, len⟩ := path h (b := b) (j := a) (by omega) (by omega) (by omega) (by omega) pos
    obtain ⟨T', hT', len'⟩ := hT.turn (Nat.ne_of_lt (Nat.lt_succ_of_lt ha)) (Nat.ne_of_lt hb)
    have := lower h (j := b) (by omega) hT' (by omega)
    rw [(col_facts h (by omega)).refl] at this
    omega
  rcases Nat.lt_trichotomy a C.n with hA | rfl | hA
  · rcases Nat.lt_trichotomy b C.n with hB | rfl | hB
    · exact Nat.le_antisymm (one hA hB) (one hB hA)
    · exact (col_facts h ha).far_symm.symm
    · obtain rfl : b = C.n + 1 := by omega
      exact (col_facts h ha).near_symm.symm
  · exact (col_facts h hb).far_symm
  · obtain rfl : a = C.n + 1 := by omega
    exact (col_facts h hb).near_symm

/-- No way is shorter than the distance in the table. -/
theorem dist_ge (h : C.Sites near far) {a b : Nat} (ha : a ≤ C.n + 1) (hr : C.net.Reach a b) :
    C.ρ ≤ C.net.dist a b + C.E a b := by
  obtain ⟨T, hT, e⟩ := Net.dist_walk hr
  have := lower h (j := a) (by omega) hT id
  rw [(col_facts h ha).refl, e] at this
  omega

/-- A distance below the radius is exact. -/
theorem dist_eq (h : C.Sites near far) {a b : Nat} (ha : a ≤ C.n + 1) (hf : a ≠ C.n) (hb : b ≤ C.n + 1)
    (hn : b = C.n + 1 → a = C.n + 1) (pos : 0 < C.E a b) : C.net.Reach a b ∧ C.net.dist a b + C.E a b = C.ρ := by
  obtain ⟨T, hT, len⟩ := path h hb (Nat.lt_succ_of_le ha) hf hn pos
  have := Net.dist_le hT
  have := dist_ge h ha ⟨T, hT⟩
  exact ⟨⟨T, hT⟩, by omega⟩

theorem _root_.LerProof.Net.Walk.len_pos {N : Net} (hN : N.Ok) {T : List Dart} {a b : Nat} (hT : N.Walk a T b)
    (ne : a ≠ b) : 0 < N.len (edges T) := by
  cases T with
  | nil => exact absurd hT ne
  | cons d T => exact Nat.lt_of_lt_of_le (hN.pos d.i hT.1.1) (Nat.le_add_right _ _)

theorem _root_.LerProof.Net.Reach.dist_pos {N : Net} (hN : N.Ok) {a b : Nat} (hr : N.Reach a b) (ne : a ≠ b) :
    0 < N.dist a b := by
  obtain ⟨T, hT, e⟩ := Net.dist_walk hr
  exact e ▸ hT.len_pos hN ne

theorem E_lt (h : C.Sites near far) {a b : Nat} (ha : a ≤ C.n + 1) (hf : a ≠ C.n) (hb : b ≤ C.n + 1)
    (hn : b = C.n + 1 → a = C.n + 1) (ne : a ≠ b) : C.E a b < C.ρ := by
  have := (sizes_sound h.sizes).W_lt
  rcases Nat.eq_zero_or_pos (C.E a b) with e | pos
  · omega
  · obtain ⟨hr, e⟩ := dist_eq h ha hf hb hn pos
    have := hr.dist_pos (net_ok h) ne
    omega

/-! ## The boundary -/

/-- The distance to the nearer side of the boundary. -/
noncomputable def height (C : FewestTables) (a : Nat) : Nat := (C.spot a).e

/-- A node is as far from the boundary as the table says. -/
theorem join (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) :
    ∃ T, C.net.len (edges T) ≤ C.height a ∧ (C.net.Walk (C.n + 1) T a ∨ C.net.Walk a T C.n) := by
  by_cases e₁ : a = C.n
  · exact ⟨[], Nat.zero_le _, .inr e₁⟩
  by_cases e₂ : a = C.n + 1
  · exact ⟨[], Nat.zero_le _, .inl e₂.symm⟩
  obtain ⟨A, hA, le⟩ := (arms_facts h ha).e_ge (by omega)
  have arm := (arms_facts h ha).arm A hA
  have w := (net_ok h).pos A.i arm.lt
  change 0 < (C.base.link A.i).w at w
  change C.height A.to.a + _ ≤ C.height a at le
  by_cases e₃ : A.to.a = C.n
  · have hd := arm.uses e₁ (by omega)
    refine ⟨[⟨A.i, a, A.to.a⟩], ?_, .inr ⟨hd, rfl, e₃⟩⟩
    change (C.base.link A.i).w + 0 ≤ _; omega
  have back := arm.back e₃ e₂
  by_cases e₄ : A.to.a = C.n + 1
  · refine ⟨[⟨A.i, A.to.a, a⟩], ?_, .inl ⟨back, e₄, rfl⟩⟩
    change (C.base.link A.i).w + 0 ≤ _; omega
  have less : C.height A.to.a < C.height a := by omega
  obtain ⟨T, len, hT | hT⟩ := join h (a := A.to.a) (back.le (net_ok h))
  · refine ⟨T ++ [⟨A.i, A.to.a, a⟩], ?_, .inl (hT.snoc (d := ⟨A.i, A.to.a, a⟩) back)⟩
    rw [edges, List.map_append, Net.len_append]
    change C.net.len (edges T) + ((C.base.link A.i).w + 0) ≤ _
    omega
  · refine ⟨⟨A.i, a, A.to.a⟩ :: T, ?_, .inr ⟨arm.uses e₁ e₄, rfl, hT⟩⟩
    change (C.base.link A.i).w + C.net.len (edges T) ≤ _
    omega
termination_by C.height a
decreasing_by exact less

theorem joined (h : C.Sites near far) : C.net.Joined := fun a ha => by
  obtain ⟨T, -, hT⟩ := join h ha
  exact hT.imp (fun hT => ⟨T, hT⟩) fun hT => ⟨T, hT⟩

/-- Along a way the distance to the boundary changes at most by its length. -/
theorem slope (h : C.Sites near far) {T : List Dart} {a b : Nat} (hT : C.net.Walk a T b) :
    C.height a ≤ C.net.len (edges T) + C.height b ∧ C.height b ≤ C.net.len (edges T) + C.height a := by
  induction T generalizing a with
  | nil => cases hT; exact ⟨Nat.le_add_left _ _, Nat.le_add_left _ _⟩
  | cons d T ih =>
    obtain ⟨hd, rfl, hT⟩ := hT
    have rest := ih hT
    have ha : d.a ≤ C.n + 1 := hd.le (net_ok h)
    have hb : d.b ≤ C.n + 1 := Nat.le_succ_of_le (hd.end_le (net_ok h))
    obtain ⟨A, hA, hi, e⟩ := ((arms_facts h ha).dart h hd).2 rfl
    obtain ⟨B, hB, hi', e'⟩ := ((arms_facts h hb).dart h hd).1 rfl
    have one := ((arms_facts h ha).arm A hA).e_le
    have two := ((arms_facts h hb).arm B hB).e_le
    rw [hi, e] at one; rw [hi', e'] at two
    change C.height d.a ≤ C.height d.b + _ at one
    change C.height d.b ≤ C.height d.a + _ at two
    simp only [edges, List.map_cons, Net.len] at rest ⊢
    change _ ≤ (C.base.link d.i).w + _ + _ ∧ _ ≤ (C.base.link d.i).w + _ + _
    omega

theorem height_near (h : C.Sites near far) : C.height (C.n + 1) = 0 := (arms_facts h (Nat.le_refl _)).e_zero (.inr rfl)
theorem height_far (h : C.Sites near far) : C.height C.n = 0 := (arms_facts h (Nat.le_succ _)).e_zero (.inl rfl)

theorem height_eq (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) : C.net.height a = C.height a := by
  have hn := height_near h; have hf := height_far h
  refine Nat.le_antisymm ?_ ?_
  · obtain ⟨T, len, hT | hT⟩ := join h ha
    · exact Nat.le_trans (Net.height_le_near a) (Nat.le_trans (Net.dist_le hT) len)
    · exact Nat.le_trans (Net.height_le_far a) (Nat.le_trans (Net.dist_le hT) len)
  · have one : C.net.Reach (C.n + 1) a → C.height a ≤ C.net.dist (C.n + 1) a := fun hr => by
      obtain ⟨T, hT, e⟩ := Net.dist_walk hr
      have := (slope h hT).2; omega
    have two : C.net.Reach a C.n → C.height a ≤ C.net.dist a C.n := fun hr => by
      obtain ⟨T, hT, e⟩ := Net.dist_walk hr
      have := (slope h hT).1; omega
    have near_le : C.n + 1 ≤ C.net.near := Nat.le_refl _
    have far_le : C.n ≤ C.net.near := Nat.le_succ _
    refine Nat.le_min.2 ⟨?_, ?_⟩
    · by_cases hr : C.net.Reach (C.n + 1) a
      · exact one hr
      · exact Nat.le_trans (two ((joined h a ha).resolve_left hr)) (Net.dist_le_none hr ha far_le)
    · by_cases hr : C.net.Reach a C.n
      · exact two hr
      · exact Nat.le_trans (one ((joined h a ha).resolve_right hr)) (Net.dist_le_none hr near_le ha)

theorem height_pos (h : C.Sites near far) {a : Nat} (ha : a < C.n) : 0 < C.height a := by
  have hr := joined h a (Nat.le_succ_of_le (Nat.le_of_lt ha))
  obtain ⟨T, len, hT | hT⟩ := join h (a := a) (by omega)
  · have := hT.len_pos (net_ok h) (by omega); omega
  · have := hT.len_pos (net_ok h) (by omega); omega

/-- No way to the far side is shorter than `f`. -/
theorem f_le (h : C.Sites near far) {T : List Dart} {a : Nat} (hT : C.net.Walk a T C.n) :
    (C.spot a).f ≤ C.net.len (edges T) := by
  induction T generalizing a with
  | nil => cases hT; exact Nat.le_of_eq ((arms_facts h (Nat.le_succ _)).f_zero rfl)
  | cons d T ih =>
    obtain ⟨hd, rfl, hT⟩ := hT
    have ha : d.a ≤ C.n + 1 := hd.le (net_ok h)
    obtain ⟨A, hA, hi, hb⟩ := ((arms_facts h ha).dart h hd).2 rfl
    have := ((arms_facts h ha).arm A hA).f_le hd.2.2.1 (hb ▸ hd.2.2.2)
    rw [hi, hb] at this
    have := ih hT
    simp only [edges, List.map_cons, Net.len] at *
    change _ ≤ (C.base.link d.i).w + _
    omega

end LerProof.FewestTables
