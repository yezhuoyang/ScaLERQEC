import LerProof.FewestRuns
/-!
# Soundness of the tables of the search for the fewest faults: potentials

A gain shifts a potential by as many lanes, and so does a gap.  A potential is constant from the largest slack of its node on,
so the shift has the effect of capping the slack.
-/
namespace LerProof.FewestTables
open DecoderProof
open Net (edges)
open Tables (cut)
variable {C : FewestTables} {near far : C.Ref}

/-! ## The shape of a potential -/

/-- The potential after a run that ended at `a` in class `j`, and before a run from `a` in group `g`. -/
noncomputable def X (C : FewestTables) (a j b : Nat) : Rat := (lane C.k ((C.spot a).x.at (.of j)) b : Rat) / 2 ^ C.s
noncomputable def Y (C : FewestTables) (a g b : Nat) : Rat := (lane C.k ((C.spot a).y.at (.of g)) b : Rat) / 2 ^ C.s

theorem unit_pos : (0 : Rat) < 2 ^ C.s := Rat.pow_pos (by decide)

theorem div_nonneg (x : Nat) : 0 ≤ (x : Rat) / 2 ^ C.s := by
  rw [Rat.div_def]; exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.2 unit_pos))

theorem unit_mul (x : Nat) : 2 ^ C.s * ((x : Rat) / 2 ^ C.s) = x := by
  have := Rat.ne_of_gt (unit_pos (C := C)); grind

/-- Lanes of `n` copies of `v`. -/
private theorem lane_copies {k v : Nat} (hk : 0 < k) (hv : v < 2 ^ k) (n j : Nat) :
    lane k (v * fill k 1 n) j = if j < n then v else 0 := by
  have one := lane_fill (Nat.one_lt_two_pow (Nat.ne_of_gt hk)) n
  rw [lane_mul fun j => by rw [one]; split <;> simp [hv, Nat.two_pow_pos], one]
  split <;> simp

/-- What `shapeOk` says. -/
structure Shape (C : FewestTables) (a x : Nat) : Prop where
  le : ∀ j, lane C.k x j ≤ 2 ^ C.cap
  flat : ∀ j, C.topOf a ≤ j → j < (C.spot a).len → lane C.k x j = lane C.k x (C.topOf a)

theorem Shape.zero {a : Nat} : C.Shape a 0 := by
  constructor <;> simp [lane]

/-- Capping the slack does not change a potential. -/
theorem Shape.capped {a x v : Nat} (hx : C.Shape a x) (hv : v < (C.spot a).len) :
    lane C.k x (min v (C.topOf a)) = lane C.k x v := by
  rcases Nat.le_total v (C.topOf a) with le | le
  · rw [Nat.min_eq_left le]
  · rw [Nat.min_eq_right le, hx.flat v le hv]

/-- What the checks say about the size of the tables of a node. -/
structure RoomFacts (C : FewestTables) (D : C.Data) (a : Nat) : Prop where
  top_lt : C.topOf a < (C.spot a).len
  len_le : (C.spot a).len ≤ C.L
  loads : loads C D.r D.arms D.longs * 2 ^ C.cap < 2 ^ (C.k - 1)
  gaps : (1 + D.inner.list.length + 2 * D.cuts.list.length) * 2 ^ C.cap < 2 ^ (C.k - 1)

theorem room_facts (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) : C.RoomFacts (h.data a) a := by
  have ok := (h.parts ha).room
  simp only [roomOk, and_rec, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, topAt_eq h ha, h.spot_eq ha, Pack.fold_eq] at ok
  obtain ⟨h₁, h₂, -, -, h₃, h₄⟩ := ok
  have count {α : Type} (c z : Nat) (l : List α) : l.foldr (fun _ s => Nat.add s c) z = z + c * l.length := by
    induction l with
    | nil => rfl
    | cons a l ih => rw [List.foldr_cons, ih, List.length_cons, Nat.mul_succ]; exact Nat.add_assoc ..
  rw [count, count, Nat.one_mul] at h₄
  exact ⟨h₁, h₂, h₃, h₄⟩

theorem shape_sound (h : C.Sites near far) {a x : Nat} (ha : a ≤ C.n + 1) (ok : shapeOk C (h.data a).r x = true) :
    C.Shape a x := by
  have hs := sizes_sound h.sizes
  have wide := hs.wide
  have k_pos : 0 < C.k := by omega
  have room := room_facts h ha
  have top_lt := room.top_lt; have len_le := room.len_le
  have ones : ∀ j, lane C.k (C.unit <<< C.cap) j = if j < C.L then 2 ^ C.cap else 0 := fun j => by
    rw [hs.unit, Nat.shiftLeft_eq, Nat.mul_comm, lane_copies k_pos (Nat.pow_lt_pow_right (by omega) (by omega))]
  simp only [shapeOk, and_rec, fitsOk_eq, Bool.and_eq_true, Nat.beq_eq, topAt_eq h ha, h.spot_eq ha] at ok
  obtain ⟨fit, flat⟩ := ok
  rw [hs.H] at fit
  obtain ⟨lt, le⟩ := Tables.fits_sound k_pos len_le fit
  refine ⟨fun j => ?_, fun j hj hj' => ?_⟩
  · by_cases hj : j < (C.spot a).len
    · have := le j hj; change _ ≤ lane C.k (C.unit <<< C.cap) j at this; rwa [ones, if_pos (by omega)] at this
    · rw [lane_eq_zero lt (Nat.le_of_not_lt hj)]; exact Nat.zero_le _
  · have part : Nat.mod C.unit (2 ^ (C.k * ((C.spot a).len - C.topOf a))) = fill C.k 1 ((C.spot a).len - C.topOf a) := by
      rw [hs.unit]; exact fill_mod k_pos (Nat.one_lt_two_pow (Nat.ne_of_gt k_pos)) (by omega)
    have := lane_shiftRight C.k x (C.topOf a) (j - C.topOf a)
    have flat : x >>> (C.k * C.topOf a) = lane C.k x (C.topOf a) *
        Nat.mod C.unit (2 ^ (C.k * ((C.spot a).len - C.topOf a))) := flat
    rw [flat, part, lane_copies k_pos (lane_lt ..), if_pos (by omega), Nat.sub_add_cancel hj] at this
    exact this.symm

theorem x_shape (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) {s : Slot} (hs : s.num < (C.spot a).J) :
    C.Shape a ((C.spot a).x.at s) := by
  have ok := (h.parts ha).leave s (by rw [h.spot_eq ha]; exact hs)
  simp only [leaveOk, and_rec, Bool.and_eq_true] at ok
  have := shape_sound h ha ok.1
  rwa [h.spot_eq ha] at this

theorem y_shape (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) (hf : a ≠ C.n) {g : Slot} (hg : g.num < (C.spot a).G) :
    C.Shape a ((C.spot a).y.at g) := by
  have ok := (h.parts ha).groups (by rw [h.data_eq ha, h.far_eq]; exact hf)
  simp only [groupsOk, and_rec, Bool.and_eq_true] at ok
  have below := below_sound ok.2.2.2.2.2.2 g (by rw [h.spot_eq ha]; exact hg)
  simp only [Bool.and_eq_true] at below
  have := shape_sound h ha below.1
  rwa [h.spot_eq ha] at this

/-- Other numbers stand for no node, and their tables are empty. -/
theorem spot_out (h : C.Sites near far) {a : Nat} (ha : C.n + 2 ≤ a) : C.spot a = default := by
  have fills := (sizes_sound h.sizes).spots
  suffices all : ∀ (t : Tree Spot) lo hi, t.fills lo hi = true → hi ≤ a → t.get a = default from all _ _ _ fills ha
  intro t
  induction t with
  | leaf => intro _ _ _ _; rfl
  | node l k s r _ ih =>
    intro lo hi ok le
    simp only [Tree.fills_node, Bool.and_eq_true] at ok
    have := Tree.fills_le ok.2
    rw [Tree.get_node, if_neg (by omega), if_neg (by omega)]
    exact ih _ _ ok.2 le

/-- The first potentials of any node. -/
theorem first_shapes (h : C.Sites near far) (a : Nat) : C.Shape a (C.spot a).x.a0 ∧ C.Shape a (C.spot a).y.a0 := by
  rcases Nat.lt_or_ge a (C.n + 2) with ha | ha
  · have ha : a ≤ C.n + 1 := by omega
    have J := zero_lt_classes h ha
    refine ⟨x_shape h ha (s := .s0) (by change 0 < _; unfold classes at J; omega), ?_⟩
    by_cases hf : a = C.n
    · have := ((h.parts ha).far_y ((h.data_eq ha).trans (hf.trans h.far_eq.symm))).1
      rw [h.spot_eq ha] at this
      rw [this]; exact .zero
    · have G := zero_lt_groups h ha hf
      exact y_shape h ha hf (g := .s0) (by change 0 < _; unfold groups at G; omega)
  · rw [spot_out h ha]; exact ⟨.zero, .zero⟩

/-! ## After a run -/

/-- Compare two numbers in the first `n` lanes. -/
theorem le_lane (h : C.Sites near far) {n x y : Nat} (hn : n ≤ C.L) (ok : leOk C.k n C.H x y = true) {j : Nat} (hj : j < n) :
    lane C.k x j ≤ lane C.k y j := by
  have hs := sizes_sound h.sizes
  rw [leOk_eq, hs.H] at ok
  exact Tables.le_sound (by have := hs.wide; omega) hn ok j hj

theorem closeAt_eq (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) :
    closeAt C (h.data a).r = C.units ((C.spot a).f + C.height a) := by rw [closeAt, h.spot_eq ha]; rfl

/-- From the slack on with which the chain may end, the potential is at least one. -/
theorem stop_le (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) {s : Slot} (hs : s.num < (C.spot a).J) {b : Nat}
    (hb : b ≤ C.topOf a) (close : C.units ((C.spot a).f + C.height a) ≤ b) : 2 ^ C.s ≤ lane C.k ((C.spot a).x.at s) b := by
  have sizes := sizes_sound h.sizes
  have wide := sizes.wide; have s_le := sizes.s_le
  have k_pos : 0 < C.k := by omega
  have room := room_facts h ha
  have top_lt := room.top_lt; have len_le := room.len_le
  have ok := (h.parts ha).leave s (by rw [h.spot_eq ha]; exact hs)
  simp only [leaveOk, and_rec, or_rec, Bool.and_eq_true, Bool.or_eq_true, Nat.ble_eq, topAt_eq h ha, closeAt_eq h ha,
    h.spot_eq ha] at ok
  have le := ok.2.1.resolve_left (by simp only [Nat.succ_eq_add_one]; omega)
  have le := le_lane h (by simp only [Nat.succ_eq_add_one, Nat.sub_eq]; omega) le
    (j := b - C.units ((C.spot a).f + C.height a)) (by simp only [Nat.succ_eq_add_one, Nat.sub_eq]; omega)
  generalize C.units ((C.spot a).f + C.height a) = d at close le
  have part : Nat.mod C.unit (2 ^ (C.k * (C.topOf a + 1 - d))) = fill C.k 1 (C.topOf a + 1 - d) := by
    rw [sizes.unit]; exact fill_mod k_pos (Nat.one_lt_two_pow (Nat.ne_of_gt k_pos)) (by omega)
  change lane C.k (Nat.mod C.unit (2 ^ (C.k * (C.topOf a + 1 - d))) <<< C.s) _ ≤ lane C.k (_ >>> (C.k * d)) _ at le
  rwa [part, Nat.shiftLeft_eq, Nat.mul_comm, lane_copies k_pos (Nat.pow_lt_pow_right (by omega) (by omega)), if_pos (by omega),
    lane_shiftRight, Nat.sub_add_cancel close] at le

/-- The potential after a gap, if the gap leads to a node that is not hidden. -/
noncomputable def gapTerm (C : FewestTables) (a j : Nat) (p : C.Gap × Bool) : Nat :=
  if (C.spot a).hide.testBit (C.kd * p.1.to.a + j) = true then 0 else
    ((C.spot p.1.to.a).y.at p.1.g + if p.2 then (C.spot p.1.to.a).x.a0 else 0) <<< (C.k * C.cost a p.1.to.a)

theorem gapSum_eq (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) (j : Nat) :
    gapSum C near (h.data a).r (h.data a).inner (h.data a).cuts j =
      (h.data a).gaps.foldr (fun p s => Nat.add s (C.gapTerm a j p)) (if a = C.n + 1 then (C.spot a).y.a0 else 0) := by
  have hidden (r : C.Ref) : hidden C (h.data a).r j r = true ↔ (C.spot a).hide.testBit (C.kd * r.a + j) = true := by
    rw [FewestTables.hidden, h.spot_eq ha, ← r.bit_eq, Nat.beq_eq, Nat.testBit_eq_decide_div_mod_eq, decide_eq_true_eq,
      ← Nat.shiftRight_eq_div_pow]
    exact Iff.rfl
  rw [Data.gaps, List.foldr_append, List.foldr_map, List.foldr_map, gapSum, Pack.fold_eq, Pack.fold_eq]
  simp only [sel_rec, Nat.beq_eq, h.data_eq ha, h.near_eq, h.spot_eq ha, hidden]
  congr 1
  · funext g s
    simp only [gapTerm, cutTerm, gapOf_eq h ha, ← g.to.spot_eq]
    split <;> rfl
  · congr 1
    funext g s
    simp only [gapTerm, innerTerm, gapOf_eq h ha, ← g.to.spot_eq]
    split <;> rfl

theorem gapTerm_le (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) (hf : a ≠ C.n) (j : Nat) {p : C.Gap × Bool}
    (hp : p ∈ (h.data a).gaps) (b : Nat) : lane C.k (C.gapTerm a j p) b ≤ (if p.2 then 2 else 1) * 2 ^ C.cap ∧
      (¬(C.spot a).hide.testBit (C.kd * p.1.to.a + j) = true → C.cost a p.1.to.a ≤ b → lane C.k (C.gapTerm a j p) b =
        lane C.k ((C.spot p.1.to.a).y.at p.1.g) (b - C.cost a p.1.to.a) +
          if p.2 then lane C.k (C.spot p.1.to.a).x.a0 (b - C.cost a p.1.to.a) else 0) := by
  have wide := (sizes_sound h.sizes).wide
  have facts := gap_facts h ha hf
  have lt := facts.lt p hp
  have hx : p.1.to.a ≤ C.n + 1 := by omega
  have small := group_ok h hx (by omega) (Nat.lt_succ_of_le ha) (facts.mem p hp)
  have sy := y_shape h hx (by omega) (g := p.1.g) (by unfold groups at small; omega)
  have sx := (first_shapes h p.1.to.a).1
  have two : 2 * 2 ^ C.cap < 2 ^ C.k := by rw [← Nat.pow_succ']; exact Nat.pow_lt_pow_right (by omega) (by omega)
  have both (b : Nat) : lane C.k ((C.spot p.1.to.a).y.at p.1.g + if p.2 then (C.spot p.1.to.a).x.a0 else 0) b =
      lane C.k ((C.spot p.1.to.a).y.at p.1.g) b + if p.2 then lane C.k (C.spot p.1.to.a).x.a0 b else 0 := by
    have zero : lane C.k 0 b = 0 := by simp [lane]
    split
    · exact lane_add (fun j => by have := sy.le j; have := sx.le j; omega) b
    · rw [Nat.add_zero, Nat.add_zero]
  unfold gapTerm
  split
  · rename_i hide
    exact ⟨by simp [lane], fun x => absurd hide x⟩
  · rw [lane_shiftLeft]
    refine ⟨?_, fun _ le => by rw [if_neg (by omega), both]⟩
    split
    · exact Nat.zero_le _
    · rw [both]
      have := sy.le (b - C.cost a p.1.to.a); have := sx.le (b - C.cost a p.1.to.a)
      split <;> omega

private theorem weights (s : Nat) (l : List (C.Gap × Bool)) (i c : List C.Gap) (e : l = c.map (·, true) ++ i.map (·, false)) :
    (l.map fun p => (if p.2 then 2 else 1) * 2 ^ s).sum = (i.length + 2 * c.length) * 2 ^ s := by
  subst e
  rw [List.map_append, List.sum_append, List.map_map, List.map_map]
  have (c : Nat) (l : List C.Gap) : (l.map fun _ => c).sum = l.length * c := by rw [List.map_const', List.sum_replicate_nat]
  have h₁ := this (2 * 2 ^ s) c
  have h₂ := this (1 * 2 ^ s) i
  change (c.map fun _ => 2 * 2 ^ s).sum + (i.map fun _ => 1 * 2 ^ s).sum = _
  rw [h₁, h₂]; grind

/-- **The potential after a run** covers all gaps to nodes that are not hidden. -/
theorem gaps_le (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) (hf : a ≠ C.n) {j b : Nat} (hj : j < C.classes a)
    (hb : b ≤ C.topOf a) (open_ : b < C.units ((C.spot a).f + C.height a)) :
    rsum ((h.rules.ends C.net a).filter fun x => !h.rules.hide a j x && decide (h.rules.gap a x + h.rules.low x ≤ b)) (fun x =>
      C.Y x (h.rules.group a x) (min (b - h.rules.gap a x) (h.rules.top x)) +
        if h.rules.cut a x then C.X x 0 (min (b - h.rules.gap a x) (h.rules.top x)) else 0) ≤ C.X a j b := by
  have sizes := sizes_sound h.sizes
  have wide := sizes.wide; have s_le := sizes.s_le
  have room := room_facts h ha
  have top_lt := room.top_lt; have len_le := room.len_le
  have small : j < 16 := by unfold classes at hj; omega
  have facts := gap_facts h ha hf
  have pos := unit_pos (C := C)
  have half : 2 ^ (C.k - 1) < 2 ^ C.k := Nat.pow_lt_pow_right (by omega) (by omega)
  have ok := (h.parts ha).leave (.of j) (by rw [h.spot_eq ha, num_of small]; unfold classes at hj; omega)
  simp only [leaveOk, and_rec, or_rec] at ok
  simp only [Bool.and_eq_true, Bool.or_eq_true, Nat.beq_eq, sel_rec, Nat.ble_eq, topAt_eq h ha,
    closeAt_eq h ha, h.data_eq ha, h.far_eq, num_of small, gapSum_eq h ha, h.spot_eq ha] at ok
  have le := le_lane h (by simp only [Nat.succ_eq_add_one]; split <;> omega) (ok.2.2.resolve_left hf) (j := b)
    (by simp only [Nat.succ_eq_add_one]; split <;> omega)
  have base (b : Nat) : lane C.k (if a = C.n + 1 then (C.spot a).y.a0 else 0) b ≤ 2 ^ C.cap := by
    split
    · exact (first_shapes h a).2.le b
    · simp [lane]
  have sum := weights C.cap _ _ _ (rfl : (h.data a).gaps = _)
  have total := (lane_fold (k := C.k) (C.gapTerm a j) (fun p => (if p.2 then 2 else 1) * 2 ^ C.cap) base (l := (h.data a).gaps)
    (fun p hp b => (gapTerm_le h ha hf j hp b).1) (by
      rw [sum]
      have := room.gaps
      rw [Nat.add_assoc, Nat.add_mul, Nat.one_mul] at this; omega) b).2
  refine Rat.le_of_mul_le_mul_left ?_ pos
  rw [X, unit_mul, ← rsum_mul]
  refine Rat.le_trans ?_ (Rat.natCast_le_natCast.2 le)
  let key : Option (C.Gap × Bool) → Nat := fun o => match o with
    | none => C.n + 1
    | some p => p.1.to.a
  let G : Option (C.Gap × Bool) → Rat := fun o => match o with
    | none => (lane C.k (if a = C.n + 1 then (C.spot a).y.a0 else 0) b : Rat)
    | some p => (lane C.k (C.gapTerm a j p) b : Rat)
  have e : rsum (none :: (h.data a).gaps.map some) G = (lane C.k (if a = C.n + 1 then (C.spot a).y.a0 else 0) b : Rat) +
      rsum (h.data a).gaps fun p => (lane C.k (C.gapTerm a j p) b : Rat) := by rw [rsum_cons, rsum_map]
  rw [total, ← e]
  have nodup : (h.rules.ends C.net a).Nodup := by
    refine List.nodup_append.2 ⟨by split <;> simp, List.nodup_range.filter _, fun x hx y hy => ?_⟩
    have hx : x = C.n + 1 := by
      split at hx
      · exact List.mem_singleton.1 hx
      · cases hx
    have hy : y < C.n := List.mem_range.1 (List.mem_filter.1 hy).1
    omega
  refine rsum_match key id (by rw [List.map_id]; exact nodup.filter _) (fun x hx => ?_) fun o _ => by
    cases o <;> exact Rat.natCast_nonneg
  simp only [List.mem_filter, Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq] at hx
  obtain ⟨hx, seen, enough⟩ := hx
  have enough : C.cost a x ≤ b := enough
  obtain ⟨hx', hf', -, -, near', hr, -⟩ := ends_facts h ha hx
  rw [Rat.mul_add]
  rcases mem_ends h hx with ⟨rfl, rfl⟩ | ⟨-, lt, ne, p, hp, find, rfl⟩
  · -- The first run may begin at the near side.
    refine ⟨none, List.mem_cons_self, rfl, ?_⟩
    have group : h.rules.group (C.n + 1) (C.n + 1) = 0 := if_pos rfl
    have cost : h.rules.gap (C.n + 1) (C.n + 1) = 0 := by
      change (C.ρ - C.E (C.n + 1) (C.n + 1) + C.height (C.n + 1) - C.height (C.n + 1)) / C.u = 0
      rw [(col_facts h ha).refl, Nat.sub_self, Nat.zero_add, Nat.sub_self, Nat.zero_div]
    have cut : h.rules.cut (C.n + 1) (C.n + 1) = false := by
      simp only [Sites.rules]
      cases find : (h.data (C.n + 1)).find (C.n + 1) with
      | none => rfl
      | some p => have := find_some h find; have := facts.lt p this.1; omega
    rw [group, cost, cut, Nat.sub_zero, Y, unit_mul]
    simp only [G, Bool.false_eq_true, if_false, if_true, Rat.mul_zero, Rat.add_zero]
    have : min b (h.rules.top (C.n + 1)) = b := Nat.min_eq_left hb
    rw [this]; exact Rat.le_refl
  · refine ⟨some p, List.mem_cons_of_mem _ (List.mem_map.2 ⟨p, hp, rfl⟩), rfl, ?_⟩
    have seen : ¬(C.spot a).hide.testBit (C.kd * p.1.to.a + j) = true := fun hide => by
      have : h.rules.hide a j p.1.to.a = true := by
        simp only [Sites.rules, decide_eq_true_eq]; exact ⟨⟨ha, hf, lt⟩, hide, hr⟩
      rw [this] at seen; cases seen
    have group : h.rules.group a p.1.to.a = p.1.g.num := by
      simp only [Sites.rules, find, if_neg (show ¬p.1.to.a = C.n + 1 by omega)]
    have cut : h.rules.cut a p.1.to.a = p.2 := by simp only [Sites.rules, find]
    have long := facts.len p hp
    have small := group_ok h hx' hf' (Nat.lt_succ_of_le ha) (facts.mem p hp)
    have sy := y_shape h hx' hf' (g := p.1.g) (by unfold groups at small; omega)
    have sx := (first_shapes h p.1.to.a).1
    have capy := sy.capped (v := b - C.cost a p.1.to.a) (by omega)
    have capx := sx.capped (v := b - C.cost a p.1.to.a) (by omega)
    simp only [G]
    rw [(gapTerm_le h ha hf j hp b).2 seen enough, group, cut, Y, X, unit_mul, of_num, Rat.natCast_add]
    change ((lane C.k _ (min (b - C.cost a p.1.to.a) (C.topOf p.1.to.a)) : Nat) : Rat) + _ ≤ _
    rw [capy]
    refine Rat.add_le_add_left.2 ?_
    cases p.2 with
    | false => simp only [Bool.false_eq_true, if_false, Rat.mul_zero]; exact Rat.le_refl
    | true =>
      simp only [if_true]
      rw [unit_mul]
      change ((lane C.k (C.spot p.1.to.a).x.a0 (min (b - C.cost a p.1.to.a) (C.topOf p.1.to.a)) : Nat) : Rat) ≤ _
      rw [capx]; exact Rat.le_refl

end LerProof.FewestTables
