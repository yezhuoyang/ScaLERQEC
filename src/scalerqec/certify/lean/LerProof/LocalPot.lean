import LerProof.LocalRuns
/-!
# Soundness of the local tables

A gain shifts a potential by as many lanes, and so does a gap.  A potential is constant from its cap on, so the shift has
the effect of capping the slack.  Each lane of a sum over the neighbourhood is a sum of lanes.
-/
namespace LerProof.LocalTables
open DecoderProof
open Tables (cut)
variable {C : LocalTables} {near far : C.Ref}

/-! ## The potentials that the tables describe -/

/-- The value of an entry of a potential. -/
noncomputable def val (C : LocalTables) (x : Nat) : Rat := (x : Rat) / 2 ^ C.s

/-- The potential after a run that ended at `h`, and before a run from `a`. -/
noncomputable def X (C : LocalTables) (h : Nat) (b : Int) : Rat := C.val (lane C.k (C.site h).x (b + C.z).toNat)
noncomputable def Y (C : LocalTables) (a : Nat) (b : Int) : Rat := C.val (lane C.k (C.site a).y (b + C.z).toNat)

theorem unit_pos : (0 : Rat) < 2 ^ C.s := Rat.pow_pos (by decide)

theorem val_nonneg (x : Nat) : 0 ≤ C.val x := by
  rw [val, Rat.div_def]
  exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.2 unit_pos))

private theorem val_eq (x : Nat) : C.val x = (2 ^ C.s : Rat)⁻¹ * x := by rw [val, Rat.div_def, Rat.mul_comm]

theorem val_le {x y : Nat} (h : x ≤ y) : C.val x ≤ C.val y := by
  rw [val_eq, val_eq]
  exact Rat.mul_le_mul_of_nonneg_left (Rat.natCast_le_natCast.2 h) (Rat.le_of_lt (Rat.inv_pos.2 unit_pos))

theorem val_add (x y : Nat) : C.val (x + y) = C.val x + C.val y := by
  rw [val_eq, val_eq, val_eq, Rat.natCast_add, Rat.mul_add]

/-- A lane has room for all products. -/
theorem wide (h : C.Sites near far) : C.s + C.base.shape.t + 5 < C.k := by
  obtain ⟨r, arms, inner, rim, hr, ok⟩ := h.parts (Nat.le_refl (C.n + 1))
  have ok := ok.sums
  simp only [sumsOk, Bool.or_eq_true, Bool.and_eq_true, Nat.beq_eq, listsOk, Nat.blt_eq] at ok
  have room := (ok.resolve_left (by rw [hr, h.far_eq]; omega)).1.1.1.1.2
  have : 2 ^ (C.s + C.base.shape.t + 4) < 2 ^ (C.k - 1) := by
    refine Nat.lt_of_le_of_lt ?_ room
    rw [show C.s + C.base.shape.t + 4 = 1 + (C.s + C.base.shape.t + 3) by omega, Nat.pow_add]
    exact Nat.mul_le_mul_right _ (Nat.le_add_left ..)
  have := (Nat.pow_lt_pow_iff_right (Nat.lt_succ_self 1)).1 this
  omega

/-! ## Shape of a potential -/

/-- Lanes of `n` copies of `v`. -/
private theorem lane_copies {k v : Nat} (hk : 0 < k) (hv : v < 2 ^ k) (n j : Nat) :
    lane k (v * fill k 1 n) j = if j < n then v else 0 := by
  have one := lane_fill (Nat.one_lt_two_pow (Nat.ne_of_gt hk)) n
  rw [lane_mul fun j => by rw [one]; split <;> simp [hv, Nat.two_pow_pos], one]
  split <;> simp

/-- What `shapeOk` says. -/
structure Shape (C : LocalTables) (c x : Nat) : Prop where
  le : ∀ j, lane C.k x j ≤ 2 ^ C.s
  flat : ∀ j, c ≤ j → j < C.B + C.G → lane C.k x j = lane C.k x c

private theorem shape_sound (hs : C.Sizes) (hw : C.s < C.k) {c x : Nat} (h : shapeOk C c x = true) : C.Shape c x := by
  have part : Nat.mod C.unit (2 ^ (C.k * (C.B + C.G - c))) = fill C.k 1 (C.B + C.G - c) := by
    rw [hs.unit]; exact fill_mod hs.k_pos (Nat.one_lt_two_pow (Nat.ne_of_gt hs.k_pos)) (Nat.sub_le ..)
  have ones : ∀ j, lane C.k (C.unit <<< C.s) j = if j < C.B + C.G then 2 ^ C.s else 0 := fun j => by
    rw [hs.unit, Nat.shiftLeft_eq, Nat.mul_comm, lane_copies hs.k_pos (Nat.pow_lt_pow_right (by omega) hw)]
  simp only [shapeOk, fitsOk_eq, Bool.and_eq_true, Nat.beq_eq] at h
  obtain ⟨fit, flat⟩ := h
  rw [hs.H] at fit
  obtain ⟨lt, le⟩ := Tables.fits_sound hs.k_pos (Nat.le_refl _) fit
  refine ⟨fun j => ?_, fun j hj hj' => ?_⟩
  · by_cases hj : j < C.B + C.G
    · have := le j hj; change _ ≤ lane C.k (C.unit <<< C.s) j at this; rwa [ones, if_pos hj] at this
    · rw [lane_eq_zero lt (Nat.le_of_not_lt hj)]; exact Nat.zero_le _
  · have := lane_shiftRight C.k x c (j - c)
    have flat : x >>> (C.k * c) = lane C.k x c * Nat.mod C.unit (2 ^ (C.k * (C.B + C.G - c))) := flat
    rw [flat, part, lane_copies hs.k_pos (lane_lt ..), if_pos (by omega), Nat.sub_add_cancel hj] at this
    exact this.symm

/-- What `potOk` says about node `b`. -/
structure PotFacts (C : LocalTables) (b : Nat) : Prop where
  dip_le : C.rules.dip b ≤ C.z
  cap_lt : C.z + C.rules.cap b < C.B
  x : C.Shape (C.z + C.rules.cap b) (C.site b).x
  y : C.Shape (C.z + C.rules.cap b) (C.site b).y
  both : (C.site b).both = (C.site b).x + (C.site b).y
  stop : ∀ j, (C.site b).stop ≤ j → j ≤ C.z + C.rules.cap b → 2 ^ C.s ≤ lane C.k (C.site b).x j

theorem pot_facts (h : C.Sites near far) {b : Nat} (hb : b ≤ C.n + 1) : C.PotFacts b := by
  have hs := sizes_sound h.sizes
  have hw := wide h
  obtain ⟨r, arms, inner, rim, rfl, ok⟩ := h.parts hb
  have cap : capAt C r = C.z + C.rules.cap r.a := by rw [capAt, ← r.site_eq]; rfl
  have dip (r : C.Ref) : dipAt C r = C.rules.dip r.a := by rw [dipAt, ← r.site_eq]; rfl
  have ok := ok.pot
  simp only [potOk, leOk_eq, Bool.and_eq_true, Bool.or_eq_true, Nat.blt_eq, Nat.ble_eq, Nat.beq_eq, cap, dip,
    ← r.site_eq] at ok
  obtain ⟨⟨⟨⟨⟨⟨h₁, h₂⟩, -⟩, h₃⟩, h₄⟩, h₅⟩, h₆⟩ := ok
  refine ⟨h₁, h₂, shape_sound hs (by omega) h₃, shape_sound hs (by omega) h₄, h₅, fun j hj hj' => ?_⟩
  have part : Nat.mod C.unit (2 ^ (C.k * (C.B + C.G - (C.site r.a).stop))) =
      fill C.k 1 (C.B + C.G - (C.site r.a).stop) := by
    rw [hs.unit]; exact fill_mod hs.k_pos (Nat.one_lt_two_pow (Nat.ne_of_gt hs.k_pos)) (Nat.sub_le ..)
  have le := h₆.resolve_left (by omega)
  rw [hs.H] at le
  have := Tables.le_sound hs.k_pos (Nat.sub_le ..) le (j - (C.site r.a).stop) (by
    have : C.z + C.rules.cap r.a < C.B := h₂
    change j - _ < C.B + C.G - _
    omega)
  change lane C.k (Nat.mod C.unit (2 ^ (C.k * (C.B + C.G - (C.site r.a).stop))) <<< C.s) _ ≤
    lane C.k ((C.site r.a).x >>> (C.k * (C.site r.a).stop)) _ at this
  rw [part, Nat.shiftLeft_eq, Nat.mul_comm, lane_copies hs.k_pos (Nat.pow_lt_pow_right (by omega) (by omega)),
    if_pos (by have : C.z + C.rules.cap r.a < C.B := h₂; omega), lane_shiftRight, Nat.sub_add_cancel hj] at this
  exact this

/-- Other numbers stand for no node, and their tables are empty. -/
theorem site_out (h : C.Sites near far) {a : Nat} (ha : C.n + 2 ≤ a) : C.site a = default := by
  have fills := (sizes_sound h.sizes).sites
  suffices all : ∀ (t : Tree Site) lo hi, t.fills lo hi = true → hi ≤ a → t.get a = default from all _ _ _ fills ha
  intro t
  induction t with
  | leaf => intro _ _ _ _; rfl
  | node l k s r _ ih =>
    intro lo hi ok le
    simp only [Tree.fills_node, Bool.and_eq_true] at ok
    have := Tree.fills_le ok.2
    rw [Tree.get_node, if_neg (by omega), if_neg (by omega)]
    exact ih _ _ ok.2 le

/-- Lanes of the potentials of any node. -/
theorem lane_pots (h : C.Sites near far) (a j : Nat) : lane C.k (C.site a).x j ≤ 2 ^ C.s ∧
    lane C.k (C.site a).y j ≤ 2 ^ C.s ∧
    lane C.k (C.site a).both j = lane C.k (C.site a).x j + lane C.k (C.site a).y j := by
  rcases Nat.lt_or_ge a (C.n + 2) with ha | ha
  · have hw := wide h
    have pot := pot_facts h (Nat.le_of_lt_succ ha)
    refine ⟨pot.x.le j, pot.y.le j, ?_⟩
    rw [pot.both, lane_add fun j => ?_]
    have := pot.x.le j; have := pot.y.le j
    have : 2 * 2 ^ C.s < 2 ^ C.k := by rw [← Nat.pow_succ']; exact Nat.pow_lt_pow_right (by omega) (by omega)
    omega
  · rw [site_out h ha]
    have zero : lane C.k 0 j = 0 := by simp [lane]
    exact ⟨zero ▸ Nat.zero_le _, zero ▸ Nat.zero_le _, by change lane C.k 0 j = lane C.k 0 j + lane C.k 0 j; rw [zero]⟩

/-- Capping the slack does not change a potential. -/
theorem capped {c x : Nat} (hx : C.Shape (C.z + c) x) {v : Int} {j : Nat} (hv : v + C.z = j) (hj : j < C.B + C.G) :
    lane C.k x (min v c + C.z).toNat = lane C.k x j := by
  rcases Int.le_total v c with le | le
  · rw [Int.min_eq_left le, hv]; rfl
  · rw [Int.min_eq_right le, hx.flat j (by omega) hj]; congr 1; omega

/-! ## Sums over a neighbourhood -/

/-- Lanes of a sum. -/
theorem lane_sum {α : Type} {k c : Nat} (f : α → Nat) {l : List α} (hc : ∀ r ∈ l, ∀ j, lane k (f r) j ≤ c)
    (room : l.length * c < 2 ^ k) (j : Nat) : lane k (l.foldr (fun r s => s + f r) 0) j ≤ l.length * c ∧
      (lane k (l.foldr (fun r s => s + f r) 0) j : Rat) = rsum l fun r => (lane k (f r) j : Rat) := by
  induction l generalizing j with
  | nil => simp [lane]
  | cons r l ih =>
    rw [List.forall_mem_cons] at hc
    rw [List.length_cons, Nat.succ_mul] at room ⊢
    have ih := ih hc.2 (Nat.lt_of_le_of_lt (Nat.le_add_right _ _) room)
    rw [List.foldr_cons, lane_add fun j => by have := (ih j).1; have := hc.1 j; omega, rsum_cons, ← (ih j).2,
      Rat.natCast_add]
    exact ⟨Nat.add_le_add (ih j).1 (hc.1 j), Rat.add_comm _ _⟩

private theorem lane_mark (hs : C.Sizes) (r : C.Ref) (j : Nat) :
    lane C.kd r.mark j = (if j = r.a then 1 else 0) + if j = C.n + 2 then 1 else 0 := by
  have := hs.width
  have one : 1 < 2 ^ C.kd := Nat.one_lt_two_pow (by omega)
  have mark : r.mark = 1 <<< (C.kd * r.a) + 1 <<< (C.kd * (C.n + 2)) := by rw [← r.mark_eq, ← r.bit_eq]; rfl
  have two : 2 ≤ 2 ^ (C.kd - 1) := Nat.pow_le_pow_right Nat.zero_lt_two (by omega : 1 ≤ C.kd - 1)
  rw [mark, lane_add fun j => ?_, lane_single one, lane_single one]
  rw [lane_single one, lane_single one]; split <;> split <;> omega

/-- The lane above all others is at least the length of the list. -/
private theorem length_le (l : List C.Ref) : l.length ≤ marks C l >>> C.span := by
  induction l with
  | nil => exact Nat.zero_le _
  | cons r l ih =>
    have big : 2 ^ C.span ≤ r.mark := by
      rw [← r.mark_eq]
      exact Nat.le_trans (Nat.le_of_eq (by change _ = 1 <<< C.span; rw [Nat.shiftLeft_eq, Nat.one_mul])) (Nat.le_add_left ..)
    rw [Nat.shiftRight_eq_div_pow] at ih ⊢
    rw [List.length_cons]
    refine Nat.le_trans (Nat.succ_le_succ ih) ?_
    rw [Nat.succ_eq_add_one, ← Nat.add_div_right _ (Nat.two_pow_pos _)]
    exact Nat.div_le_div_right (Nat.add_le_add_left big _)

/-- The other lanes count how often a node is listed. -/
private theorem lane_marks (hs : C.Sizes) {l : List C.Ref} (len : l.length < 2 ^ (C.kd - 1)) (j : Nat) :
    lane C.kd (marks C l) j = l.countP (·.a == j) + if j = C.n + 2 then l.length else 0 := by
  have := hs.width
  induction l generalizing j with
  | nil => simp [marks, lane]
  | cons r l ih =>
    rw [List.length_cons] at len ⊢
    have ih := ih (by omega)
    have cons : marks C (r :: l) = marks C l + r.mark := rfl
    have le (j : Nat) := List.countP_le_length (p := (·.a == j)) (l := l)
    rw [cons, lane_add fun j => ?_, ih, lane_mark hs, List.countP_cons]
    · simp only [beq_iff_eq, eq_comm (a := r.a)]; split <;> split <;> omega
    · rw [ih, lane_mark hs]; have := le j; split <;> split <;> omega

/-- What `sumsOk` says about node `r`. -/
structure SumFacts (C : LocalTables) (near far r : C.Ref) (inner rim : List C.Ref) : Prop where
  /-- Every detector in the neighbourhood is listed, and where a way can leave it, in `rim`. -/
  seen : ∀ a < C.n, a ≠ r.a → 0 < C.E a r.a → (∃ r' ∈ inner, r'.a = a ∧ C.W < C.E a r.a) ∨ ∃ r' ∈ rim, r'.a = a
  room : (inner.length + rim.length + 2) * 2 ^ (C.s + C.base.shape.t + 3) < 2 ^ (C.k - 1)
  gaps : ∀ j, C.z ≤ j + C.rules.dip r.a → j ≤ C.z + C.rules.cap r.a → j < (C.site r.a).stop →
    lane C.k (gapSum C near r inner rim) j ≤ lane C.k (C.site r.a).x j
  runs : ∀ j, C.z ≤ j + C.rules.dip r.a → j ≤ C.z + C.rules.cap r.a →
    lane C.k (runTotal C far r inner rim) j ≤ lane C.k (C.site r.a).y j * 2 ^ C.base.shape.t

theorem sums_sound (h : C.Sites near far) {r : C.Ref} (hr : r.a ≤ C.n + 1) (hf : r.a ≠ C.n) {inner rim : List C.Ref}
    (ok : sumsOk C near far r inner rim = true) : C.SumFacts near far r inner rim := by
  have hs := sizes_sound h.sizes
  have width := hs.width; have room := hs.room; have W_lt := hs.W_lt
  have hw := wide h
  have pot := pot_facts h hr
  have cap : capAt C r = C.z + C.rules.cap r.a := by rw [capAt, ← r.site_eq]; rfl
  have dip (r : C.Ref) : dipAt C r = C.rules.dip r.a := by rw [dipAt, ← r.site_eq]; rfl
  simp only [sumsOk, h.far_eq, Bool.or_eq_true, Bool.and_eq_true, Nat.beq_eq, Bool.cond_eq_ite, Nat.ble_eq, cap, dip,
    ← r.site_eq] at ok
  obtain ⟨⟨lists, gaps⟩, runs⟩ := ok.resolve_left hf
  simp only [listsOk, Bool.and_eq_true, Nat.blt_eq, ← r.site_eq] at lists
  obtain ⟨⟨⟨short, fit⟩, all⟩, deep⟩ := lists
  have cap_lt := pot.cap_lt
  have dip_le := pot.dip_le
  have between {lo hi x y : Nat} (hi_le : hi ≤ C.B + C.G) (ok : between C lo hi x y = true) {j : Nat} (h₁ : lo ≤ j)
      (h₂ : j < hi) : lane C.k x j ≤ lane C.k y j := by
    rw [LocalTables.between, leOk_eq, hs.H] at ok
    have := Tables.le_sound hs.k_pos (Nat.le_trans (Nat.sub_le ..) hi_le) ok (j - lo) (by change _ < hi - lo; omega)
    change lane C.k (x >>> (C.k * lo)) _ ≤ lane C.k (y >>> (C.k * lo)) _ at this
    rwa [lane_shiftRight, lane_shiftRight, Nat.sub_add_cancel h₁] at this
  have short : marks C inner >>> C.span + marks C rim >>> C.span + 3 < 2 ^ (C.kd - 2) := short
  have fit : (marks C inner >>> C.span + marks C rim >>> C.span + 2) * 2 ^ (C.s + C.base.shape.t + 3) < 2 ^ (C.k - 1) := fit
  have half : 2 ^ (C.kd - 1) = 2 * 2 ^ (C.kd - 2) := by rw [← Nat.pow_succ']; congr 1; omega
  have len₁ := length_le inner
  have len₂ := length_le rim
  refine ⟨fun a ha hn pos => ?_, Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ (by omega)) fit, fun j h₁ h₂ h₃ => ?_,
    fun j h₁ h₂ => ?_⟩
  · have col : lane C.kd (C.site r.a).col a = C.E a r.a := rfl
    have col_lt (j : Nat) : lane C.kd (C.site r.a).col j < 2 ^ (C.kd - 1) := by
      have : lane C.kd (C.site r.a).col j ≤ C.ρ := (col_facts h hr).small j
      omega
    have ones := hs.lane_cmp (x := C.ones) (fun j => by rw [hs.lane_ones]; split <;> omega)
      (fun j hj => by rw [hs.lane_ones, if_neg (by omega)]) col_lt a
    have scale := hs.lane_scale (c := C.W + 1) (by omega)
    have far_in := hs.lane_cmp (x := (C.W + 1) * C.ones) (fun j => by rw [scale]; split <;> omega)
      (fun j hj => by rw [scale, if_neg (by omega)]) col_lt a
    have I := lane_marks hs (l := inner) (by omega)
    have R := lane_marks hs (l := rim) (by omega)
    have cI (j : Nat) := List.countP_le_length (p := (·.a == j)) (l := inner)
    have cR (j : Nat) := List.countP_le_length (p := (·.a == j)) (l := rim)
    have all := hs.le_sound all a (by omega)
    have deep := hs.le_sound deep a (by omega)
    change _ ≤ lane C.kd ((marks C inner + marks C rim) + ((one C r + one C near) + one C far)) a at all
    change _ ≤ lane C.kd (cmp C ((C.W + 1) * C.ones) (C.site r.a).col) a at deep
    have few (j : Nat) : lane C.kd ((one C r + one C near) + one C far) j =
        (if j = r.a then 1 else 0) + (if j = near.a then 1 else 0) + if j = far.a then 1 else 0 := by
      have two (j : Nat) : lane C.kd (one C r + one C near) j =
          (if j = r.a then 1 else 0) + if j = near.a then 1 else 0 := by
        rw [lane_add fun j => ?_, hs.lane_one, hs.lane_one]
        rw [hs.lane_one, hs.lane_one]; split <;> split <;> omega
      rw [lane_add fun j => ?_, two, hs.lane_one]
      rw [two, hs.lane_one]; split <;> split <;> split <;> omega
    have both (j : Nat) : lane C.kd (marks C inner + marks C rim) j =
        lane C.kd (marks C inner) j + lane C.kd (marks C rim) j := by
      refine lane_add (fun j => ?_) j
      rw [I, R]; have := cI j; have := cR j; split <;> omega
    have e₁ : ¬a = C.n + 2 := by omega
    have e₂ : ¬a = near.a := by rw [h.near_eq]; omega
    have e₃ : ¬a = far.a := by rw [h.far_eq]; omega
    rw [ones, if_pos ⟨by omega, by rw [hs.lane_ones, if_pos (by omega), col]; exact pos⟩, lane_add fun j => ?_, both, few,
      I, R, if_neg hn, if_neg e₁, if_neg e₁, if_neg e₂, if_neg e₃] at all
    · rw [far_in, I, if_neg e₁, scale, if_pos (show a < C.n + 2 by omega), col] at deep
      by_cases c : 0 < inner.countP (·.a == a)
      · obtain ⟨r', hr', e⟩ := List.countP_pos_iff.1 c
        refine .inl ⟨r', hr', by simpa using e, ?_⟩
        by_cases le : a < C.n + 2 ∧ C.W + 1 ≤ C.E a r.a
        · exact le.2
        · rw [if_neg le] at deep; omega
      · obtain ⟨r', hr', e⟩ := List.countP_pos_iff.1 (show 0 < rim.countP (·.a == a) by omega)
        exact .inr ⟨r', hr', by simpa using e⟩
    · rw [both, few, I, R]; have := cI j; have := cR j; split <;> split <;> split <;> split <;> omega
  · refine between ?_ gaps (Nat.sub_le_iff_le_add.2 h₁) ?_
    · simp only [Nat.succ_eq_add_one]; split <;> omega
    · simp only [Nat.succ_eq_add_one]; split <;> omega
  · have := between (by simp only [Nat.succ_eq_add_one]; omega) runs (Nat.sub_le_iff_le_add.2 h₁) (Nat.lt_succ_of_le h₂)
    change _ ≤ lane C.k ((C.site r.a).y <<< C.base.shape.t) j at this
    rwa [Nat.shiftLeft_eq, Nat.mul_comm, lane_mul fun j => ?_, Nat.mul_comm] at this
    refine Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ (pot.y.le j)) ?_
    rw [← Nat.pow_add]; exact Nat.pow_lt_pow_right (by omega) (by omega)

end LerProof.LocalTables
