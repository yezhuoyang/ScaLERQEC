import LerProof.LocalPot
/-!
# The local tables bound the logical error rate

The potentials satisfy the inequalities that the search asks for, so the potential at the near side bounds the probability
of all patterns on which a decoder with the contract can fail.
-/
namespace LerProof.LocalTables
open DecoderProof
variable {C : LocalTables} {near far : C.Ref}

private theorem val_sum {α : Type} (l : List α) (f : α → Nat) :
    rsum l (fun r => C.val (f r)) = (rsum l fun r => (f r : Rat)) / 2 ^ C.s := by
  simp only [val, Rat.div_def, Rat.mul_comm _ (2 ^ C.s : Rat)⁻¹]; exact rsum_mul ..

private theorem val_zero : C.val 0 = 0 := by rw [val, Rat.div_def]; exact Rat.zero_mul _

private theorem val_mul (c x : Nat) : C.val (c * x) = c * C.val x := by
  rw [val, val, Rat.div_def, Rat.div_def, Rat.natCast_mul, Rat.mul_assoc]

/-- The far side of a comparison between a sum and a potential. -/
private theorem sum_le {l : List (Nat × Nat)} {c v j : Nat} (hc : ∀ e ∈ l, ∀ j, lane C.k e.2 j ≤ c)
    (room : l.length * c < 2 ^ C.k) (le : lane C.k (l.foldr (fun e s => s + e.2) 0) j ≤ v) :
    rsum l (fun e => C.val (lane C.k e.2 j)) ≤ C.val v := by
  rw [val_sum, ← (lane_sum (·.2) hc room j).2]; exact val_le le

/-! ## Gaps -/

/-- The terms of `gapSum`, each with the node where the gap ends. -/
private noncomputable def gapEntries (C : LocalTables) (r : C.Ref) (inner rim : List C.Ref) : List (Nat × Nat) :=
  inner.map (fun r' => (r'.a, gapTerm C r r' (C.site r'.a).y)) ++
    (rim.map (fun r' => (r'.a, gapTerm C r r' (C.site r'.a).both)) ++
      [(C.n + 1, if r.a = C.n + 1 then (C.site r.a).y else 0)])

private theorem gapSum_eq (h : near.a = C.n + 1) (r : C.Ref) (inner rim : List C.Ref) :
    gapSum C near r inner rim = (gapEntries C r inner rim).foldr (fun e s => s + e.2) 0 := by
  simp only [gapEntries, List.foldr_append, List.foldr_map, List.foldr_cons, List.foldr_nil, Nat.zero_add]
  have base : (if r.a = C.n + 1 then (C.site r.a).y else 0) = cond (Nat.beq r.a near.a) r.s.y 0 := by
    simp only [h, Bool.cond_eq_ite, Nat.beq_eq, r.site_eq]
  rw [base]
  have outer : ∀ l : List C.Ref, List.rec (cond (Nat.beq r.a near.a) r.s.y 0)
      (fun r' _ ih => Nat.add ih (gapTerm C r r' r'.s.both)) l =
      l.foldr (fun r' s => s + gapTerm C r r' (C.site r'.a).both) (cond (Nat.beq r.a near.a) r.s.y 0) := by
    intro l; induction l with
    | nil => rfl
    | cons r' l ih => rw [List.foldr_cons, ← ih, r'.site_eq]; rfl
  rw [← outer]
  simp only [gapSum]
  induction inner with
  | nil => rfl
  | cons r' l ih => rw [List.foldr_cons, ← ih, r'.site_eq]; rfl

/-- Shifts are multiples of the width of a lane. -/
private theorem shifts (h : C.Sites near far) {r : C.Ref} (hr : r.a ≤ C.n + 1) (j : Nat) :
    lane C.kd (C.k * (C.site r.a).gap) j = C.k * C.rules.gap r.a j ∧
      lane C.kd (C.k * (C.site r.a).gain) j = C.k * C.rules.gain r.a j := by
  have shift := (sizes_sound h.sizes).shift
  have col := col_facts h hr
  have le {c : Nat} (hc : c ≤ C.G + C.ρ / C.δ) : C.k * c < 2 ^ C.kd := Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ hc) shift
  exact ⟨lane_mul (fun j => le (Nat.le_trans (col.gap_le j) (Nat.le_add_left ..))) j,
    lane_mul (fun j => le (Nat.le_trans (col.gain_le j) (Nat.le_add_right ..))) j⟩

/-- Lanes of a term of `gapSum`. -/
private theorem lane_gapTerm (h : C.Sites near far) {r : C.Ref} (hr : r.a ≤ C.n + 1) (r' : C.Ref) (v j : Nat) :
    lane C.k (gapTerm C r r' v) j =
      if j < C.rules.gap r.a r'.a then 0 else lane C.k v (j - C.rules.gap r.a r'.a) := by
  rw [gapTerm, Sizes.at_eq, ← r.site_eq, Nat.mul_eq, (shifts h hr _).1]; exact lane_shiftLeft ..

/-- No gap leads from a node to itself. -/
private theorem gap_self (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) : C.rules.gap a a = 0 := by
  have := (col_facts h ha).gap a (by omega)
  rw [(col_facts h ha).refl] at this
  have δ_pos : 0 < C.δ := (Tables.sizes_sound h.base).δ_pos
  change lane C.kd (C.site a).gap a = 0
  rcases Nat.eq_zero_or_pos (lane C.kd (C.site a).gap a) with e | pos
  · exact e
  · have := Nat.mul_pos δ_pos pos; omega

private theorem ends_nodup (R : Rules) (N : Net) (g : Nat) : (R.ends N g).Nodup := by
  unfold Rules.ends
  refine List.nodup_append.2 ⟨by split <;> simp, List.nodup_range.sublist List.filter_sublist, fun a ha b hb => ?_⟩
  have := List.mem_range.1 (List.mem_filter.1 hb).1
  split at ha
  · rw [List.mem_singleton] at ha; have : N.near = N.n + 1 := rfl; omega
  · simp at ha

theorem X_ge (h : C.Sites near far) {g : Nat} {b : Int} (hg : g ≤ C.n + 1) (hf : g ≠ C.n) (low : -C.rules.dip g ≤ b)
    (high : b ≤ C.rules.cap g) (small : b < C.rules.last g) :
    rsum ((C.rules.ends C.net g).filter fun a => decide (-C.rules.dip a ≤ b - C.rules.gap g a)) (fun a =>
      C.Y a (min (b - C.rules.gap g a) (C.rules.cap a)) +
        if C.rules.cut g a then C.X a (min (b - C.rules.gap g a) (C.rules.cap a)) else 0) ≤ C.X g b := by
  have hs := sizes_sound h.sizes
  have hw := wide h
  have W_lt := hs.W_lt
  obtain ⟨r, arms, inner, rim, rfl, ok⟩ := h.parts hg
  have sums := sums_sound h hg hf ok.sums
  have pot := pot_facts h hg
  have dip_le := pot.dip_le; have cap_lt := pot.cap_lt
  have last : C.rules.last r.a = (C.site r.a).stop - (C.z : Int) := rfl
  obtain ⟨j, hj⟩ : ∃ j : Nat, b + C.z = j := ⟨(b + C.z).toNat, by omega⟩
  have le := sums.gaps j (by omega) (by omega) (by omega)
  have x_eq : C.X r.a b = C.val (lane C.k (C.site r.a).x j) := by rw [X, hj]; rfl
  rw [gapSum_eq h.near_eq] at le
  have two : 2 ^ (C.s + 1) = 2 * 2 ^ C.s := Nat.pow_succ' ..
  have term (e) (he : e ∈ gapEntries C r inner rim) (j : Nat) : lane C.k e.2 j ≤ 2 ^ (C.s + 1) := by
    simp only [gapEntries, List.mem_append, List.mem_map, List.mem_singleton] at he
    obtain ⟨r', -, rfl⟩ | ⟨r', -, rfl⟩ | rfl := he
    · rw [lane_gapTerm h hg]; split
      · exact Nat.zero_le _
      · have := lane_pots h r'.a (j - C.rules.gap r.a r'.a); omega
    · rw [lane_gapTerm h hg]; split
      · exact Nat.zero_le _
      · have := lane_pots h r'.a (j - C.rules.gap r.a r'.a); omega
    · dsimp only; split
      · have := lane_pots h r.a j; omega
      · simp [lane]
  have room : (gapEntries C r inner rim).length * 2 ^ (C.s + 1) < 2 ^ C.k := by
    have len : (gapEntries C r inner rim).length ≤ inner.length + rim.length + 2 := by simp [gapEntries]; omega
    exact Nat.lt_of_le_of_lt (Nat.mul_le_mul len (Nat.pow_le_pow_right Nat.zero_lt_two (by omega)))
      (Nat.lt_trans sums.room (Nat.two_pow_pred_lt_two_pow hs.k_pos))
  rw [x_eq]
  refine Rat.le_trans (rsum_cover (·.1) ((ends_nodup ..).sublist List.filter_sublist) (fun a ha => ?_)
    fun _ _ => val_nonneg _) (sum_le term room le)
  obtain ⟨ha, dip⟩ := List.mem_filter.1 ha
  have dip := of_decide_eq_true dip
  -- The value of a stage after the gap is an entry of a potential of `a`.
  have at_a (ha : a ≤ C.n + 1) : C.rules.gap r.a a ≤ j ∧
      C.Y a (min (b - C.rules.gap r.a a) (C.rules.cap a)) = C.val (lane C.k (C.site a).y (j - C.rules.gap r.a a)) ∧
      C.X a (min (b - C.rules.gap r.a a) (C.rules.cap a)) = C.val (lane C.k (C.site a).x (j - C.rules.gap r.a a)) := by
    have pot := pot_facts h ha
    have := pot.dip_le
    have le : C.rules.gap r.a a ≤ j := by omega
    refine ⟨le, ?_, ?_⟩
    · rw [Y, capped pot.y (j := j - C.rules.gap r.a a) (by omega) (by omega)]
    · rw [X, capped pot.x (j := j - C.rules.gap r.a a) (by omega) (by omega)]
  rcases List.mem_append.1 ha with ha | ha
  · split at ha
    · rename_i near
      have near : r.a = C.n + 1 := near
      obtain rfl : a = C.n + 1 := List.mem_singleton.1 ha
      obtain ⟨-, y, -⟩ := at_a (Nat.le_refl _)
      refine ⟨_, List.mem_append_right _ (List.mem_append_right _ (List.mem_singleton_self _)), rfl, ?_⟩
      have cut : C.rules.cut r.a (C.n + 1) = false := by
        simp only [rules, near, (col_facts h (Nat.le_refl (C.n + 1))).refl, decide_eq_false_iff_not]; omega
      have none : C.rules.gap r.a (C.n + 1) = 0 := by rw [near]; exact gap_self h (Nat.le_refl _)
      rw [y, cut, none, if_pos near, near]
      simp only [Bool.false_eq_true, if_false, Rat.add_zero]; exact Rat.le_refl
    · simp at ha
  · simp only [List.mem_filter, List.mem_range, Bool.and_eq_true, bne_iff_ne] at ha
    obtain ⟨ha, ne, sees⟩ := ha
    have ha : a < C.n := ha
    have sees : 0 < C.E r.a a := (of_decide_eq_true sees).2.2
    have sym := symm h hg (b := a) (by omega)
    obtain ⟨gap_le, y, x⟩ := at_a (by omega)
    rcases sums.seen a ha ne (sym ▸ sees) with ⟨r', hr', rfl, deep⟩ | ⟨r', hr', rfl⟩
    · refine ⟨_, List.mem_append_left _ (List.mem_map_of_mem hr'), rfl, ?_⟩
      have cut : C.rules.cut r.a r'.a = false := by
        simp only [rules, sym, decide_eq_false_iff_not]; omega
      rw [y, cut, lane_gapTerm h hg, if_neg (Nat.not_lt.2 gap_le)]
      simp only [Bool.false_eq_true, if_false, Rat.add_zero]; exact Rat.le_refl
    · refine ⟨_, List.mem_append_right _ (List.mem_append_left _ (List.mem_map_of_mem hr')), rfl, ?_⟩
      rw [y, x, lane_gapTerm h hg, if_neg (Nat.not_lt.2 gap_le), (lane_pots h ..).2.2, val_add, Rat.add_comm]
      refine Rat.add_le_add_right.2 ?_
      split
      · exact Rat.le_refl
      · exact val_nonneg _

/-! ## Runs -/

/-- The terms of `runTotal`, each with the node where the run ends. -/
private noncomputable def runEntries (C : LocalTables) (far r : C.Ref) (inner rim : List C.Ref) : List (Nat × Nat) :=
  inner.map (fun r' => (r'.a, runTerm C r r' (C.site r'.a).x)) ++
    (rim.map (fun r' => (r'.a, runTerm C r r' (C.site r'.a).both)) ++
      [(C.n, if C.E C.n r.a = 0 then 0 else runTerm C r far (C.site C.n).x)])

private theorem runTotal_eq (h : far.a = C.n) (r : C.Ref) (inner rim : List C.Ref) :
    runTotal C far r inner rim = (runEntries C far r inner rim).foldr (fun e s => s + e.2) 0 := by
  simp only [runEntries, List.foldr_append, List.foldr_map, List.foldr_cons, List.foldr_nil, Nat.zero_add]
  have base : (if C.E C.n r.a = 0 then 0 else runTerm C r far (C.site C.n).x) =
      cond (Nat.beq (at' C r.s.col far) 0) 0 (runTerm C r far far.s.x) := by
    simp only [Sizes.at_eq, Bool.cond_eq_ite, Nat.beq_eq, ← r.site_eq, ← far.site_eq, h]; rfl
  rw [base]
  have outer : ∀ l : List C.Ref, List.rec (cond (Nat.beq (at' C r.s.col far) 0) 0 (runTerm C r far far.s.x))
      (fun r' _ ih => Nat.add ih (runTerm C r r' r'.s.both)) l =
      l.foldr (fun r' s => s + runTerm C r r' (C.site r'.a).both)
        (cond (Nat.beq (at' C r.s.col far) 0) 0 (runTerm C r far far.s.x)) := by
    intro l; induction l with
    | nil => rfl
    | cons r' l ih => rw [List.foldr_cons, ← ih, r'.site_eq]; rfl
  rw [← outer]
  simp only [runTotal]
  induction inner with
  | nil => rfl
  | cons r' l ih => rw [List.foldr_cons, ← ih, r'.site_eq]; rfl

private theorem run_all (h : C.Sites near far) (a j : Nat) : lane C.kr (C.site a).run j ≤ 2 ^ (C.base.shape.t + 1) := by
  rcases Nat.lt_or_ge a (C.n + 2) with ha | ha
  · exact run_le h (Nat.le_of_lt_succ ha) j
  · rw [site_out h ha]; change lane C.kr 0 j ≤ _; simp [lane]

/-- Lanes of a term of `runTotal`. -/
private theorem lane_runTerm (h : C.Sites near far) {r : C.Ref} (hr : r.a ≤ C.n + 1) (r' : C.Ref) {v : Nat} (hv : ∀ j, lane C.k v j ≤ 2 ^ (C.s + 1))
    (j : Nat) : lane C.k (runTerm C r r' v) j =
      lane C.kr (C.site r'.a).run r.a * lane C.k v (j + C.rules.gain r.a r'.a) ∧
    lane C.k (runTerm C r r' v) j ≤ 2 ^ (C.s + C.base.shape.t + 2) := by
  have hw := wide h
  have e : runTerm C r r' v = lane C.kr (C.site r'.a).run r.a * v >>> (C.k * C.rules.gain r.a r'.a) := by
    have shift := (shifts h hr r'.a).2
    change lane C.kd (Nat.mul C.k (C.site r.a).gain) r'.a = _ at shift
    rw [runTerm, Sizes.at_eq, ← r.site_eq, ← r'.site_eq, shift]; rfl
  have le (j : Nat) : lane C.kr (C.site r'.a).run r.a * lane C.k v (j + C.rules.gain r.a r'.a) ≤
      2 ^ (C.s + C.base.shape.t + 2) := by
    refine Nat.le_trans (Nat.mul_le_mul (run_all h _ _) (hv _)) ?_
    rw [← Nat.pow_add]; exact Nat.pow_le_pow_right Nat.zero_lt_two (by omega)
  have lanes : lane C.k (runTerm C r r' v) j =
      lane C.kr (C.site r'.a).run r.a * lane C.k v (j + C.rules.gain r.a r'.a) := by
    rw [e, lane_mul fun j => ?_, lane_shiftRight]
    rw [lane_shiftRight]
    exact Nat.lt_of_le_of_lt (le j) (Nat.pow_lt_pow_right (by omega) (by omega))
  exact ⟨lanes, lanes ▸ le j⟩

theorem Y_ge (h : C.Sites near far) {a : Nat} {b : Int} (ha : a ≤ C.n + 1) (hf : a ≠ C.n) (low : -C.rules.dip a ≤ b)
    (high : b ≤ C.rules.cap a) :
    rsum ((List.range (C.n + 1)).filter fun c => c != a && C.rules.sees a c) (fun c =>
      C.K a c * if -C.rules.dip c ≤ b + C.rules.gain a c then C.X c (min (b + C.rules.gain a c) (C.rules.cap c))
        + (if C.rules.cut a c then C.Y c (min (b + C.rules.gain a c) (C.rules.cap c)) else 0) else 0) ≤ C.Y a b := by
  have hs := sizes_sound h.sizes
  have hw := wide h
  have W_lt := hs.W_lt
  obtain ⟨r, arms, inner, rim, rfl, ok⟩ := h.parts ha
  have sums := sums_sound h ha hf ok.sums
  have pot := pot_facts h ha
  have dip_le := pot.dip_le; have cap_lt := pot.cap_lt
  obtain ⟨j, hj⟩ : ∃ j : Nat, b + C.z = j := ⟨(b + C.z).toNat, by omega⟩
  have le := sums.runs j (by omega) (by omega)
  have y_eq : C.Y r.a b = C.val (lane C.k (C.site r.a).y j) := by rw [Y, hj]; rfl
  rw [runTotal_eq h.far_eq, Nat.mul_comm] at le
  have two : 2 ^ (C.s + 1) = 2 * 2 ^ C.s := Nat.pow_succ' ..
  have small₁ (a j : Nat) : lane C.k (C.site a).x j ≤ 2 ^ (C.s + 1) := by have := lane_pots h a j; omega
  have small₂ (a j : Nat) : lane C.k (C.site a).both j ≤ 2 ^ (C.s + 1) := by have := lane_pots h a j; omega
  have term (e) (he : e ∈ runEntries C far r inner rim) (j : Nat) : lane C.k e.2 j ≤ 2 ^ (C.s + C.base.shape.t + 2) := by
    simp only [runEntries, List.mem_append, List.mem_map, List.mem_singleton] at he
    obtain ⟨r', -, rfl⟩ | ⟨r', -, rfl⟩ | rfl := he
    · exact (lane_runTerm h ha r' (small₁ _) j).2
    · exact (lane_runTerm h ha r' (small₂ _) j).2
    · dsimp only; split
      · simp [lane]
      · exact (lane_runTerm h ha far (small₁ _) j).2
  have room : (runEntries C far r inner rim).length * 2 ^ (C.s + C.base.shape.t + 2) < 2 ^ C.k := by
    have len : (runEntries C far r inner rim).length ≤ inner.length + rim.length + 2 := by simp [runEntries]; omega
    exact Nat.lt_of_le_of_lt (Nat.mul_le_mul len (Nat.pow_le_pow_right Nat.zero_lt_two (by omega)))
      (Nat.lt_trans sums.room (Nat.two_pow_pred_lt_two_pow hs.k_pos))
  have pos : (0 : Rat) < 2 ^ C.base.shape.t := Rat.pow_pos (by decide)
  refine Rat.le_of_mul_le_mul_left ?_ pos
  have total : C.val (2 ^ C.base.shape.t * lane C.k (C.site r.a).y j) = 2 ^ C.base.shape.t * C.Y r.a b := by
    rw [y_eq, val_mul, Rat.natCast_pow]; rfl
  rw [← rsum_mul, ← total]
  refine Rat.le_trans (rsum_cover (·.1) (List.nodup_range.sublist List.filter_sublist) (fun c hc => ?_)
    fun _ _ => val_nonneg _) (sum_le term room le)
  simp only [List.mem_filter, List.mem_range, Bool.and_eq_true, bne_iff_ne] at hc
  obtain ⟨hc, ne, sees⟩ := hc
  have sees : 0 < C.E r.a c := (of_decide_eq_true sees).2.2
  have sym := symm h ha (b := c) (by omega)
  -- The value of a stage after the run is an entry of a potential of `c`.
  have pot' := pot_facts h (b := c) (by omega)
  have gain_le : C.rules.gain r.a c ≤ C.G := (col_facts h ha).gain_le c
  have cancel (x : Rat) : 2 ^ C.base.shape.t * (C.K r.a c * x) = (lane C.kr (C.site c).run r.a : Rat) * x := by
    have := Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)
    rw [K, Rat.div_def]; grind
  rw [cancel]
  have worth : (if -C.rules.dip c ≤ b + C.rules.gain r.a c then C.X c (min (b + C.rules.gain r.a c) (C.rules.cap c)) +
      (if C.rules.cut r.a c then C.Y c (min (b + C.rules.gain r.a c) (C.rules.cap c)) else 0) else 0) ≤
      C.val (lane C.k (C.site c).x (j + C.rules.gain r.a c)) +
        if C.rules.cut r.a c then C.val (lane C.k (C.site c).y (j + C.rules.gain r.a c)) else 0 := by
    split
    · rw [Y, X, capped pot'.x (j := j + C.rules.gain r.a c) (by omega) (by omega),
        capped pot'.y (j := j + C.rules.gain r.a c) (by omega) (by omega)]
      exact Rat.le_refl
    · refine Rat.add_nonneg (val_nonneg _) ?_
      split
      · exact val_nonneg _
      · exact Rat.le_refl
  have worth := Rat.mul_le_mul_of_nonneg_left worth (Rat.natCast_nonneg (a := lane C.kr (C.site c).run r.a))
  have alone (cut : C.rules.cut r.a c = false) (v : Nat) (hv : v = runTerm C r ⟨c, _, _, _, rfl, rfl, rfl⟩ (C.site c).x) :
      (lane C.kr (C.site c).run r.a : Rat) * (C.val (lane C.k (C.site c).x (j + C.rules.gain r.a c)) +
        if C.rules.cut r.a c then C.val (lane C.k (C.site c).y (j + C.rules.gain r.a c)) else 0) ≤ C.val (lane C.k v j) := by
    rw [hv, (lane_runTerm h ha _ (small₁ _) j).1, val_mul, cut]
    simp only [Bool.false_eq_true, if_false, Rat.add_zero]; exact Rat.le_refl
  have same {r' r'' : C.Ref} (e : r'.a = r''.a) (v : Nat) : runTerm C r r' v = runTerm C r r'' v := by
    simp only [runTerm, Sizes.at_eq, ← r'.site_eq, ← r''.site_eq, e]
  by_cases far_c : c = C.n
  · refine ⟨_, List.mem_append_right _ (List.mem_append_right _ (List.mem_singleton_self _)), far_c.symm, ?_⟩
    refine Rat.le_trans worth (alone (by simp [rules, far_c]) _ ?_)
    subst far_c
    rw [if_neg (by rw [← sym]; omega)]
    exact same h.far_eq _
  · rcases sums.seen c (by omega) ne (sym ▸ sees) with ⟨r', hr', rfl, deep⟩ | ⟨r', hr', rfl⟩
    · refine ⟨_, List.mem_append_left _ (List.mem_map_of_mem hr'), rfl, Rat.le_trans worth (alone ?_ _ (same (r' := r') (r'' := ⟨r'.a, _, _, _, rfl, rfl, rfl⟩) rfl _))⟩
      simp only [rules, sym, decide_eq_false_iff_not]; omega
    · refine ⟨_, List.mem_append_right _ (List.mem_append_left _ (List.mem_map_of_mem hr')), rfl, Rat.le_trans worth ?_⟩
      rw [(lane_runTerm h ha r' (small₂ _) j).1, val_mul, (lane_pots h ..).2.2, val_add]
      refine Rat.mul_le_mul_of_nonneg_left (Rat.add_le_add_left.2 ?_) Rat.natCast_nonneg
      split
      · exact Rat.le_refl
      · exact val_nonneg _

/-! ## The bound -/

theorem costs (h : C.Sites near far) : C.rules.Costs C.net C.base.price C.K C.X C.Y where
  q_nonneg := price_nonneg
  K_nonneg := K_nonneg
  X_nonneg _ _ := val_nonneg _
  Y_nonneg _ _ := val_nonneg _
  far_cut a := decide_eq_false fun h => h.1 rfl
  far_last := by
    obtain ⟨r, arms, inner, rim, hr, ok⟩ := h.parts (Nat.le_succ C.n)
    have f := (armsOk_split ok.arms).2.2.2.2.2.2.2 (hr.trans h.far_eq.symm)
    rw [← r.site_eq, hr] at f
    have stop := (stop_le h (Nat.le_succ C.n)).2
    rw [f, Nat.zero_div] at stop
    change C.rules.last C.n ≤ -C.rules.dip C.n
    omega
  K_self _ ha _ := K_self h ha
  K_ge _ _ ha _ hc _ _ := K_ge h ha hc
  X_stop g b hg high low := by
    have pot := pot_facts h hg
    have last : C.rules.last g = (C.site g).stop - (C.z : Int) := rfl
    have le := pot.stop (b + C.z).toNat (by omega) (by omega)
    refine one_le_div unit_pos ?_
    have := Rat.natCast_le_natCast.2 le
    rwa [Rat.natCast_pow] at this
  X_ge _ _ hg hf low high small := X_ge h hg hf low high small
  Y_ge _ _ ha hf low high := Y_ge h ha hf low high

/-- The bound that the tables establish: the potential at the near side for the slack zero. -/
def bound (C : LocalTables) (near : C.Ref) : Rat := (Tables.cut C.k near.s.x C.z : Rat) / 2 ^ C.s

theorem bound_eq (h : C.Sites near far) : C.X C.net.near 0 = C.bound near := by
  have e : C.site (C.n + 1) = near.s := h.near_eq ▸ near.site_eq
  change C.val (lane C.k (C.site (C.n + 1)).x (0 + (C.z : Int)).toNat) = _
  rw [Int.zero_add, e]; rfl

/-- **Local tables.**  Tables that pass the checks bound the probability of all patterns on which some correction that is
lightest up to the tolerance has the wrong observable. -/
theorem flips_le (h : C.Sites near far) {ps : List Rat} (law : Law ps) (hq : ∀ i, ps.getD i 0 ≤ C.base.price i) :
    Pr ps (C.net.Bad C.base.shape.κ) ≤ C.bound near :=
  bound_eq h ▸ (costs h).flips (net_ok h) (rules_fit h) law hq

/-- The same for exclusive faults. -/
theorem channels_le (h : C.Sites near far) {den : Nat} {cs : List Channel} (hc : Exclusive den cs)
    (hq : ∀ i, (LerProof.load i cs : Rat) / den ≤ C.base.price i) :
    flipped den (fun y => ind (C.net.Bad C.base.shape.κ y)) cs quiet ≤ C.bound near :=
  bound_eq h ▸ (costs h).bound (net_ok h) (rules_fit h) hc hq

end LerProof.LocalTables
