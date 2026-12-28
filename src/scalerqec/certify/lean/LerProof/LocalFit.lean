import LerProof.LocalDist
/-!
# The rules read off the tables fit the graph

No link shortens a distance, and a distance below `ρ` is attained by a walk.  Among the detectors a walk can be turned
round, so the column of a node also holds the distances from that node.
-/
namespace LerProof.LocalTables
open DecoderProof
open Net (edges)
variable {C : LocalTables} {near far : C.Ref}

theorem _root_.LerProof.Net.Uses.end_le {N : Net} (hN : N.Ok) {d : Dart} (hd : N.Uses d) : d.b ≤ N.far :=
  hN.dart_le (a := d.a) (d := (d.i, d.b)) (Net.mem_darts.2 hd)

theorem _root_.LerProof.Net.Walk.end_le {N : Net} (hN : N.Ok) {T : List Dart} {a b : Nat} (hT : N.Walk a T b)
    (ha : a ≤ N.near) : b ≤ N.near := by
  induction T generalizing a with
  | nil => exact hT ▸ ha
  | cons d T ih => exact ih hT.2.2 (Nat.le_succ_of_le (hT.1.end_le hN))

/-! ## No walk is shorter than the distance -/

/-- The sum of a column and the weight of a link. -/
private theorem lane_through (h : C.Sites near far) {a b w : Nat} (hb : C.ColFacts b) (hw : w ≤ C.W) (ha : a < C.n + 2) :
    lane C.kd (Nat.add (C.site b).col (Nat.mul w C.ones)) a = C.E a b + w := by
  have hs := sizes_sound h.sizes
  have := hs.width; have := hs.room; have := hs.W_lt
  have scale := hs.lane_scale (c := w) (by omega)
  have := lane_add (k := C.kd) (x := (C.site b).col) (y := w * C.ones)
    (fun j => by rw [scale]; have : lane C.kd (C.site b).col j ≤ C.ρ := hb.small j; split <;> omega) a
  rw [scale, if_pos ha] at this
  exact this

/-- No link shortens a distance, unless it enters the near side or leaves the far side. -/
theorem no_shortcut (h : C.Sites near far) {d : Dart} (hd : C.net.Uses d) {j : Nat} (hj : j < C.n + 2)
    (hn : d.a = C.n + 1 → j = C.n + 1) : C.E j d.a ≤ C.E j d.b + (C.base.link d.i).w ∧ (C.base.link d.i).w ≤ C.W := by
  have hb : d.b ≤ C.n + 1 := Nat.le_succ_of_le (hd.end_le (net_ok h))
  obtain ⟨r, arms, inner, rim, hr, ok⟩ := h.parts hb
  have facts := arms_sound h ok.arms
  have col := col_facts h hb
  obtain ⟨A, hA, hi, ha⟩ := (facts.dart h hd).1 hr.symm
  have arm := facts.arm A hA
  have near : r.a ≠ C.n + 1 := hr ▸ hd.2.2.2
  rw [← hi, ← hr]
  refine ⟨?_, arm.w_le⟩
  by_cases e : d.a = C.n + 1
  · rw [hn e, e, (col_facts h (Nat.le_refl _)).refl]
    exact arm.start near (ha.trans e)
  · have := arm.step near (ha ▸ e) (ha ▸ hd.2.2.1) j hj
    rwa [lane_through h (hr ▸ col) arm.w_le hj, ha] at this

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

/-- The distance from `j` to `b` is attained through the arm `A`. -/
private noncomputable def attains (C : LocalTables) (b j : Nat) (A : C.Arm) : Bool :=
  decide (j < C.n + 2 ∧ A.to.a ≠ C.n ∧ (A.to.a = C.n + 1 → j = C.n + 1) ∧
    C.E j b + (C.base.link A.i).w ≤ C.E j A.to.a)

/-- What one arm adds to `hits`. -/
private theorem lane_hit (h : C.Sites near far) {r : C.Ref} (hr : r.a ≤ C.n + 1) {A : C.Arm}
    (arm : C.ArmFacts near far r A) (hA : A.to.a ≤ C.n + 1) (j : Nat) :
    lane C.kd (hits C near far r [A]) j = if attains C r.a j A then 1 else 0 := by
  have hs := sizes_sound h.sizes
  have := hs.width; have := hs.room; have := hs.W_lt
  have hw := arm.w_le
  have col := col_facts h hr
  have col' := col_facts h hA
  have scale := hs.lane_scale (c := (C.base.link A.i).w) (by omega)
  have sum (j : Nat) : lane C.kd (Nat.add (C.site r.a).col (Nat.mul (C.base.link A.i).w C.ones)) j =
      C.E j r.a + if j < C.n + 2 then (C.base.link A.i).w else 0 := by
    have := lane_add (k := C.kd) (x := (C.site r.a).col) (y := (C.base.link A.i).w * C.ones)
      (fun j => by rw [scale]; have : lane C.kd (C.site r.a).col j ≤ C.ρ := col.small j; split <;> omega) j
    rw [scale] at this
    exact this
  have cmp := hs.lane_cmp (x := Nat.add (C.site r.a).col (Nat.mul (C.base.link A.i).w C.ones)) (y := (C.site A.to.a).col)
    (fun j => by rw [sum]; have := col.small j; split <;> omega)
    (fun j hj => by rw [sum, col.high j hj, if_neg (by omega)])
    (fun j => by have : lane C.kd (C.site A.to.a).col j ≤ C.ρ := col'.small j; omega) j
  rw [sum] at cmp
  simp only [hits, attains, Nat.add_eq, Nat.zero_add, Bool.cond_eq_ite, Nat.beq_eq, Nat.ble_eq, decide_eq_true_eq,
    h.near_eq, h.far_eq, ← A.link_eq, ← A.to.site_eq, ← r.site_eq, Sizes.at_eq]
  by_cases far : A.to.a = C.n
  · simp [far, lane]
  rw [if_neg far]
  by_cases near : A.to.a = C.n + 1
  · rw [if_pos near]
    have own := (col_facts h (Nat.le_refl (C.n + 1))).refl
    have e : lane C.kd (C.site r.a).col (C.n + 1) = C.E (C.n + 1) r.a := rfl
    split
    · rename_i le
      rw [hs.lane_one, h.near_eq]
      by_cases hj : j = C.n + 1
      · subst hj; rw [if_pos rfl, if_pos ⟨by omega, far, fun _ => rfl, by rw [near, own, ← e]; exact le⟩]
      · rw [if_neg hj, if_neg fun x => hj (x.2.2.1 near)]
    · rename_i le
      rw [if_neg fun x => le ?_]
      · simp [lane]
      · have hj := x.2.2.1 near
        have := x.2.2.2
        rw [hj, near, own, ← e] at this
        exact this
  · rw [if_neg near]
    refine cmp.trans ?_
    by_cases hj : j < C.n + 2
    · simp only [hj, if_true, true_and, far, near, not_false_eq_true, ne_eq, false_implies]; rfl
    · simp [hj]

/-- Lane `j` of `hits` counts the arms through which the distance from `j` is attained. -/
private theorem lane_hits (h : C.Sites near far) {r : C.Ref} (hr : r.a ≤ C.n + 1) {arms : List C.Arm}
    (arm : ∀ A ∈ arms, C.ArmFacts near far r A ∧ A.to.a ≤ C.n + 1) (len : arms.length < 2 ^ C.kd) (j : Nat) :
    lane C.kd (hits C near far r arms) j = arms.countP (attains C r.a j) := by
  induction arms generalizing j with
  | nil => simp [hits, lane]
  | cons A arms ih =>
    rw [List.forall_mem_cons] at arm
    rw [List.length_cons] at len
    have ih := ih arm.2 (by omega)
    have split : hits C near far r (A :: arms) = hits C near far r arms + hits C near far r [A] := by simp [hits]
    have one := lane_hit h hr arm.1.1 arm.1.2
    rw [split, lane_add fun j => ?_, ih, one, List.countP_cons]
    have := List.countP_le_length (p := attains C r.a j) (l := arms)
    rw [ih, one]; split <;> omega

theorem ArmFacts.to_le (h : C.Sites near far) {r : C.Ref} {A : C.Arm} (arm : C.ArmFacts near far r A) :
    A.to.a ≤ C.n + 1 := by
  have := Tables.links_sound (Tables.sizes_sound h.base) h.links A.i arm.lt
  rcases arm.ends with e | e
  · exact e.2 ▸ this.v_le
  · exact e.2 ▸ this.u_le

/-- A distance below the radius is attained through a link. -/
theorem reach (h : C.Sites near far) {b j : Nat} (hb : b ≤ C.n) (hj : j < C.n + 2) (hf : j ≠ C.n) (hn : j ≠ b)
    (pos : 0 < C.E j b) : ∃ d, C.net.Uses d ∧ d.b = b ∧ (d.a = C.n + 1 → j = C.n + 1) ∧
      C.E j b + (C.base.link d.i).w ≤ C.E j d.a := by
  have hs := sizes_sound h.sizes
  have := hs.width; have := hs.room; have := hs.W_lt
  obtain ⟨r, arms, inner, rim, rfl, ok⟩ := h.parts (Nat.le_succ_of_le hb)
  have facts := arms_sound h ok.arms
  have col := col_facts h (Nat.le_succ_of_le hb)
  have near : r.a ≠ C.n + 1 := by omega
  have le := (armsOk_split ok.arms).2.2.2.2.2.1
  rw [h.near_eq, if_neg near] at le
  have le := hs.le_sound le.1 j hj
  have ones := hs.lane_cmp (x := C.ones) (y := (C.site r.a).col) (fun j => by rw [hs.lane_ones]; split <;> omega)
    (fun j hj => by rw [hs.lane_ones, if_neg (by omega)])
    (fun j => by have : lane C.kd (C.site r.a).col j ≤ C.ρ := col.small j; omega)
  have small (j : Nat) : lane C.kd (cmp C C.ones (C.site r.a).col) j ≤ 1 := by rw [ones]; split <;> omega
  have once := hs.lane_drop small far
  have small' (j : Nat) : lane C.kd (drop C (cmp C C.ones (C.site r.a).col) far) j ≤ 1 := by
    rw [once]; have := small j; split <;> omega
  rw [← r.site_eq, hs.lane_drop small', once, if_neg hn, h.far_eq, if_neg hf, ones, hs.lane_ones,
    if_pos hj, if_pos ⟨hj, pos⟩, lane_hits h (Nat.le_succ_of_le hb) (fun A hA => ⟨facts.arm A hA, (facts.arm A hA).to_le h⟩)
      (Nat.lt_trans facts.len (by omega))] at le
  obtain ⟨A, hA, hit⟩ := List.countP_pos_iff.1 le
  obtain ⟨-, a, b, c⟩ := of_decide_eq_true hit
  exact ⟨_, (facts.arm A hA).uses a near, rfl, b, c⟩

/-- A distance below the radius is the length of a walk. -/
theorem path (h : C.Sites near far) {b j : Nat} (hb : b ≤ C.n + 1) (hj : j < C.n + 2) (hf : j ≠ C.n)
    (hn : b = C.n + 1 → j = C.n + 1) (pos : 0 < C.E j b) :
    ∃ T, C.net.Walk j T b ∧ C.net.len (edges T) + C.E j b ≤ C.ρ := by
  by_cases e : j = b
  · subst e; exact ⟨[], rfl, by rw [(col_facts h hb).refl]; simp [Net.len]⟩
  · obtain ⟨d, hd, rfl, hn, le⟩ := reach h (by omega) hj hf e pos
    have w := (net_ok h).pos d.i hd.1
    change 0 < (C.base.link d.i).w at w
    have ha : d.a ≤ C.n + 1 := hd.le (net_ok h)
    have := (col_facts h ha).small j
    obtain ⟨T, hT, len⟩ := path h ha hj hf hn (by omega)
    refine ⟨T ++ [d], hT.snoc hd, ?_⟩
    rw [edges, List.map_append, Net.len_append]
    change C.net.len (edges T) + ((C.base.link d.i).w + 0) + _ ≤ _
    omega
termination_by C.ρ - C.E j b
decreasing_by omega

/-! ## Symmetry -/

/-- A walk between detectors can be turned round. -/
theorem _root_.LerProof.Net.Walk.turn {N : Net} {T : List Dart} {a b : Nat} (hT : N.Walk a T b) (ha : a ≠ N.near)
    (hb : b ≠ N.far) : ∃ T', N.Walk b T' a ∧ N.len (edges T') = N.len (edges T) := by
  induction T generalizing a with
  | nil => cases hT; exact ⟨[], rfl, rfl⟩
  | cons d T ih =>
    obtain ⟨hd, rfl, hT⟩ := hT
    obtain ⟨T', hT', len⟩ := ih hT hd.2.2.2
    have far : d.b ≠ N.far := by
      cases T with
      | nil => cases hT; exact hb
      | cons c T => rw [← hT.2.1]; exact hT.1.2.2.1
    refine ⟨T' ++ [⟨d.i, d.b, d.a⟩], hT'.snoc (d := ⟨d.i, d.b, d.a⟩) ⟨hd.1, hd.2.1.symm.imp (fun e => ⟨e.2, e.1⟩) (fun e => ⟨e.2, e.1⟩), far, ha⟩, ?_⟩
    rw [edges, List.map_append, Net.len_append, len]
    simp only [edges, List.map_cons, List.map_nil, Net.len]; omega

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

/-! ## The boundary -/

/-- The entry `e` of a node pays for joining it to the boundary. -/
theorem join (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) :
    ∃ l, (∀ i ∈ l, i < C.net.m) ∧ (∀ b < C.net.n, C.net.bd l b = (a == b)) ∧ C.net.len l ≤ (C.site a).e := by
  by_cases side : a = C.n ∨ a = C.n + 1
  · refine ⟨[], by simp, fun b hb => ?_, Nat.zero_le _⟩
    have : b < C.n := hb
    simp only [Net.bd]; exact (beq_false_of_ne (by omega)).symm
  obtain ⟨r, arms, inner, rim, hr, ok⟩ := h.parts ha
  have le := (armsOk_split ok.arms).2.2.2.2.2.2.1
  rw [h.near_eq, h.far_eq, hr, if_neg side] at le
  obtain ⟨A, hA, le⟩ := le
  rw [← A.link_eq, ← A.to.site_eq, ← r.site_eq, hr] at le
  have arm := (arms_sound h ok.arms).arm A hA
  have w := (net_ok h).pos A.i arm.lt
  change 0 < (C.base.link A.i).w at w
  have less : (C.site A.to.a).e < (C.site a).e := by omega
  obtain ⟨l, h₁, h₂, h₃⟩ := join h (arm.to_le h)
  refine ⟨A.i :: l, by simpa using ⟨arm.lt, h₁⟩, fun c hc => ?_, ?_⟩
  · have ends : ((C.net.u A.i) = r.a ∧ (C.net.v A.i) = A.to.a) ∨ ((C.net.v A.i) = r.a ∧ (C.net.u A.i) = A.to.a) := arm.ends
    rw [hr] at ends
    rw [Net.bd, h₂ c hc, Net.inc]
    rcases ends with ⟨u, v⟩ | ⟨u, v⟩ <;> rw [u, v] <;> cases a == c <;> cases A.to.a == c <;> rfl
  · simp only [Net.len]
    change (C.base.link A.i).w + _ ≤ _
    omega
termination_by (C.site a).e
decreasing_by exact less

/-- No way to the far side is shorter than `f`. -/
theorem f_le (h : C.Sites near far) {T : List Dart} {a : Nat} (hT : C.net.Walk a T C.net.far) :
    (C.site a).f ≤ C.net.len (edges T) := by
  induction T generalizing a with
  | nil =>
    cases hT
    obtain ⟨r, arms, inner, rim, hr, ok⟩ := h.parts (b := C.n) (by omega)
    have := (armsOk_split ok.arms).2.2.2.2.2.2.2 (hr.trans h.far_eq.symm)
    rw [← r.site_eq, hr] at this
    exact Nat.le_of_eq this
  | cons d T ih =>
    obtain ⟨hd, rfl, hT⟩ := hT
    have ha : d.a ≤ C.n + 1 := hd.le (net_ok h)
    obtain ⟨r, arms, inner, rim, hr, ok⟩ := h.parts ha
    have facts := arms_sound h ok.arms
    obtain ⟨A, hA, hi, hb⟩ := (facts.dart h hd).2 hr.symm
    have := (facts.arm A hA).f_le (hr ▸ hd.2.2.1) (hb ▸ hd.2.2.2)
    rw [hr, hi, hb] at this
    have := ih hT
    simp only [edges, List.map_cons, Net.len] at *
    change _ ≤ (C.base.link d.i).w + _
    omega

/-- The search never stops later than where the chain can close. -/
theorem stop_le (h : C.Sites near far) {b : Nat} (hb : b ≤ C.n + 1) :
    C.rules.dip b ≤ C.z ∧ C.rules.last b + C.rules.dip C.n ≤ ((C.site b).f / C.δ : Nat) := by
  have dip {b : Nat} (hb : b ≤ C.n + 1) : C.rules.dip b ≤ C.z := by
    obtain ⟨r, arms, inner, rim, rfl, ok⟩ := h.parts hb
    have ok := ok.pot
    simp only [potOk, Bool.and_eq_true, Nat.ble_eq, dipAt, ← r.site_eq] at ok
    exact ok.1.1.1.1.1.1
  refine ⟨dip hb, ?_⟩
  have far_dip := dip (Nat.le_succ C.n)
  obtain ⟨r, arms, inner, rim, rfl, ok⟩ := h.parts hb
  have ok := ok.pot
  simp only [potOk, Bool.and_eq_true, Nat.ble_eq, closeAt, dipAt, h.far_eq, ← r.site_eq, ← far.site_eq] at ok
  have le : (C.site r.a).stop ≤ C.z - C.rules.dip C.n + (C.site r.a).f / C.δ := ok.1.1.1.1.2
  have : C.rules.last r.a = (C.site r.a).stop - (C.z : Int) := rfl
  omega

/-! ## The rules -/

theorem rules_fit (h : C.Sites near far) : C.rules.Fit C.net C.δ C.base.shape.κ := by
  have hs := sizes_sound h.sizes
  have W_lt := hs.W_lt
  have δ_pos := (Tables.sizes_sound h.base).δ_pos
  have sees {a c : Nat} : C.rules.sees a c = true ↔ a ≠ C.n ∧ c ≤ C.n ∧ 0 < C.E a c := by simp [rules]
  refine ⟨fun g T a hg hT => ?_, fun g hg d hd ha hb => ?_, fun a c ha hc => ?_, fun a ha => ?_, fun g T hg hT => ?_⟩
  · have hg : g ≤ C.n + 1 := hg
    have ha : a ≤ C.n + 1 := hT.end_le (net_ok h) hg
    have gap := (col_facts h hg).gap a (by omega)
    have := lower h (j := g) (by omega) hT id
    rw [(col_facts h hg).refl, symm h hg ha] at this
    change C.δ * lane C.kd (C.site g).gap a ≤ _
    omega
  · have hg : g ≤ C.n + 1 := hg
    have near : d.a = C.n + 1 → g = C.n + 1 := fun e => ha.elim (fun x => x ▸ e) fun x => by
      have := (sees.1 x).2.1; omega
    have hb' : d.b ≤ C.n := hd.end_le (net_ok h)
    have hf : g ≠ C.n := fun e => ha.elim (fun x => hd.2.2.1 (x.trans e)) fun x => (sees.1 x).1 e
    have zero : C.E g d.b = 0 := by
      refine Nat.eq_zero_of_not_pos fun pos => ?_
      rw [sees.2 ⟨hf, hb', pos⟩] at hb; exact Bool.noConfusion hb
    have step := no_shortcut h hd (j := g) (by omega) near
    have ne : d.a ≠ g := fun e => by
      rw [e, (col_facts h hg).refl] at step; omega
    exact .inr ⟨ne, by simp only [rules, decide_eq_true_eq]; exact ⟨hd.2.2.1, by omega⟩⟩
  · obtain ⟨hf, hc', pos⟩ := sees.1 hc
    have ha : a ≤ C.n + 1 := ha
    have sym := symm h ha (Nat.le_succ_of_le hc')
    have col := col_facts h ha
    rcases col.gain c (by omega) (sym ▸ pos) with near | around
    · obtain ⟨T, hT, len⟩ := path h (b := c) (j := a) (by omega) (by omega) hf (by omega) pos
      refine ⟨edges T, hT.lt, fun b hb => hT.bd (net_ok h) hb, ?_⟩
      change _ ≤ C.δ * lane C.kd (C.site a).gain c
      omega
    · obtain ⟨l, h₁, h₂, h₃⟩ := join h ha
      obtain ⟨l', h₁', h₂', h₃'⟩ := join h (a := c) (by omega)
      refine ⟨l ++ l', List.forall_mem_append.2 ⟨h₁, h₁'⟩, fun b hb => by rw [Net.bd_append, h₂ b hb, h₂' b hb], ?_⟩
      rw [Net.len_append]
      rw [(col_facts h (by omega : c ≤ C.n + 1)).edge] at around
      change _ ≤ C.δ * lane C.kd (C.site a).gain c
      omega
  · obtain ⟨l, h₁, h₂, h₃⟩ := join h ha
    refine ⟨l, h₁, h₂, Nat.le_trans h₃ ?_, Nat.lt_of_le_of_lt (Nat.add_le_add_right h₃ _) (Nat.lt_mul_div_succ _ δ_pos)⟩
    have up := Nat.lt_mul_div_succ ((C.site a).e + (C.δ - 1)) δ_pos
    rw [Nat.mul_succ] at up
    have δ_pos : 0 < C.δ := δ_pos
    change _ ≤ C.δ * (((C.site a).e + (C.δ - 1)) / C.δ)
    change _ < C.δ * (((C.site a).e + (C.δ - 1)) / C.δ) + C.δ at up
    omega
  · have f := f_le h hT
    have stop := (stop_le h hg).2
    have e : (C.δ : Int) * (C.rules.last g + C.rules.dip C.n) ≤ C.δ * ((C.site g).f / C.δ : Nat) :=
      Int.mul_le_mul_of_nonneg_left stop (Int.natCast_nonneg _)
    have := Nat.mul_div_le (C.site g).f C.δ
    refine Int.le_trans e ?_
    exact_mod_cast Nat.le_trans this f

end LerProof.LocalTables
