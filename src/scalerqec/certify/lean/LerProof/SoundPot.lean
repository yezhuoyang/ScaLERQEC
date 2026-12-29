import LerProof.SoundDist
import LerProof.SoundRuns
/-!
# Soundness of the potentials

The checker adds up whole rows.  `Sizes.room` leaves enough bits for all sums, so each lane of a sum is a sum of lanes.
A gain shifts a potential by as many lanes.  A potential is constant from its cap on, also in the spare lanes, so the
shift has the effect of capping the slack.
-/
namespace LerProof.Tables
open DecoderProof
variable {C : Tables}

theorem shifted_left (a b : Nat) : Nat.shiftLeft a b = a <<< b := rfl
theorem shifted_right (a b : Nat) : Nat.shiftRight a b = a >>> b := rfl

/-- What `potOk` says about the potential after a run that ended at `a`. -/
structure PotFacts (C : Tables) (a : Nat) : Prop where
  dip_le : C.dip a ≤ C.shape.z
  cap_lt : C.shape.z + C.cap a < C.shape.B
  /-- No lane exceeds one. -/
  lane_le : ∀ j, lane C.shape.k (C.row a).x j ≤ 2 ^ C.shape.s
  /-- Above the cap the potential is constant. -/
  flat : ∀ j, C.shape.z + C.cap a ≤ j → j < C.shape.B + C.shape.G →
    lane C.shape.k (C.row a).x j = lane C.shape.k (C.row a).x (C.shape.z + C.cap a)
  /-- The potential is one where chains close. -/
  close : ∀ j, C.shape.z + C.gap a C.shape.n ≤ j + C.dip C.shape.n → j ≤ C.shape.z + C.cap a →
    lane C.shape.k (C.row a).x j = 2 ^ C.shape.s

/-! ## Room in a lane -/

/-- The potentials before a run, added up over all nodes, fit into a lane. -/
private theorem room_sum (hs : C.Sizes) :
    (C.shape.n + 2) * ((C.shape.n + 2) * 2 ^ (C.shape.s + C.shape.t + 1)) < 2 ^ C.shape.k := by
  rw [← Nat.mul_assoc]
  exact Nat.lt_trans hs.room (Nat.two_pow_pred_lt_two_pow hs.k_pos)

/-- A potential before a run fits into a lane. -/
private theorem room_row (hs : C.Sizes) : (C.shape.n + 2) * 2 ^ (C.shape.s + C.shape.t + 1) < 2 ^ C.shape.k :=
  Nat.lt_of_le_of_lt (Nat.le_mul_of_pos_left _ (Nat.succ_pos _)) (room_sum hs)

/-- A potential after a run fits into a lane, at every scale that occurs. -/
private theorem room_one (hs : C.Sizes) {i : Nat} (hi : i ≤ C.shape.s + C.shape.t + 1) : 2 ^ i < 2 ^ C.shape.k :=
  Nat.lt_of_le_of_lt (Nat.le_trans (Nat.pow_le_pow_right Nat.zero_lt_two hi)
    (Nat.le_mul_of_pos_left _ (Nat.succ_pos _))) (room_row hs)

/-! ## After a run -/

/-- Lanes of `n` copies of `v`. -/
private theorem lane_copies {k v : Nat} (hk : 0 < k) (hv : v < 2 ^ k) (n j : Nat) :
    lane k (v * fill k 1 n) j = if j < n then v else 0 := by
  have one := lane_fill (Nat.one_lt_two_pow (Nat.ne_of_gt hk)) n
  rw [lane_mul fun j => by rw [one]; split <;> simp [hv, Nat.two_pow_pos], one]
  split <;> simp

/-- The lane of the cap. -/
private theorem capAt_eq (h : C.Nodes) {a : Nat} (ha : a ≤ C.shape.n + 1) : C.capAt a = C.shape.z + C.cap a := by
  rw [capAt, edge_eq h ha]; rfl

/-- The lowest slack that a segment can recover. -/
private theorem dipAt_eq (h : C.Nodes) {a : Nat} (ha : a ≤ C.shape.n + 1) : C.dipAt a = C.dip a := by
  rw [dipAt, edge_eq h ha]; rfl

/-- Every slack that a segment can recover has a lane. -/
private theorem dip_le (h : C.Nodes) {a : Nat} (ha : a ≤ C.shape.n + 1) : C.dip a ≤ C.shape.z := by
  have ok := h.node a ha
  simp only [nodeOk, potOk, Bool.and_eq_true, Nat.ble_eq] at ok
  exact dipAt_eq h ha ▸ ok.2.1.1.1.1.1

/-- The first lane at which chains close. -/
private theorem closeAt_eq (h : C.Nodes) (a : Nat) :
    C.closeAt a = C.shape.z - C.dip C.shape.n + C.gap a C.shape.n := by
  simp only [closeAt, gap, gapOf, Bool.cond_eq_ite, Nat.beq_eq, dipAt_eq h (Nat.le_succ _)]; rfl

theorem pot_facts (h : C.Nodes) {a : Nat} (ha : a ≤ C.shape.n + 1) : C.PotFacts a := by
  have hs := sizes_sound h.sizes
  have part : ∀ n, Nat.mod (fill C.shape.k 1 (C.shape.B + C.shape.G))
      (2 ^ (C.shape.k * (C.shape.B + C.shape.G - n))) = fill C.shape.k 1 (C.shape.B + C.shape.G - n) := fun n =>
    fill_mod hs.k_pos (Nat.one_lt_two_pow (Nat.ne_of_gt hs.k_pos)) (Nat.sub_le ..)
  have ones : ∀ n j, lane C.shape.k (fill C.shape.k 1 n <<< C.shape.s) j = if j < n then 2 ^ C.shape.s else 0 := by
    intro n j
    rw [Nat.shiftLeft_eq, Nat.mul_comm, lane_copies hs.k_pos (room_one hs (by omega))]
  have ok := h.node a ha
  simp only [nodeOk, potOk, Bool.and_eq_true, Bool.or_eq_true, Nat.blt_eq, Nat.ble_eq, Nat.beq_eq, Nat.add_eq,
    Nat.sub_eq, Nat.mul_eq, Nat.pow_eq, shifted_left, shifted_right, cut_eq, hs.H, hs.unit, part,
    capAt_eq h ha, closeAt_eq h, dipAt_eq h ha] at ok
  obtain ⟨-, ⟨⟨⟨⟨h₁, h₂⟩, -⟩, h₃⟩, h₄⟩, h₅⟩ := ok
  obtain ⟨lt, le⟩ := fits_sound hs.k_pos (Nat.le_refl _) h₃
  have low : ∀ j, lane C.shape.k (C.row a).x j ≤ 2 ^ C.shape.s := fun j => by
    by_cases hj : j < C.shape.B + C.shape.G
    · have := le j hj; rwa [ones, if_pos hj] at this
    · rw [lane_eq_zero lt (Nat.le_of_not_lt hj)]; exact Nat.zero_le _
  refine ⟨h₁, h₂, low, fun j hj hj' => ?_, fun j hj hj' => ?_⟩
  · have := lane_shiftRight C.shape.k (C.row a).x (C.shape.z + C.cap a) (j - (C.shape.z + C.cap a))
    rw [h₄, lane_copies hs.k_pos (lane_lt ..), if_pos (by omega), Nat.sub_add_cancel hj] at this
    exact this.symm
  · have hj : C.shape.z - C.dip C.shape.n + C.gap a C.shape.n ≤ j := by
      have := dip_le h (Nat.le_succ C.shape.n); omega
    have := le_sound hs.k_pos (Nat.sub_le ..) (h₅.resolve_left (by omega))
      (j - (C.shape.z - C.dip C.shape.n + C.gap a C.shape.n)) (by omega)
    rw [ones, if_pos (by omega), lane_shiftRight, Nat.sub_add_cancel hj] at this
    exact Nat.le_antisymm (low j) this

/-! ## Before a run -/

/-- The gain of a run, as the checker computes it, fits into the spare lanes. -/
theorem gain_eq (h : C.Nodes) {a c : Nat} (ha : a ≤ C.shape.n + 1) (ha' : a ≠ C.shape.n) (hc : c ≤ C.shape.n) :
    C.gain a c = up C.shape (min (C.dist a c) ((C.row a).e + (C.row c).e)) ∧ C.gain a c ≤ C.shape.G := by
  have hs := sizes_sound h.sizes
  have half : ∀ b ≤ C.shape.n + 1, 2 * (C.row b).e ≤ C.shape.G * C.shape.δ := fun b hb => by
    have ok := h.node b hb
    simp only [nodeOk, potOk, Bool.and_eq_true, Nat.ble_eq] at ok
    exact ok.2.1.1.1.2
  have e : C.gain a c = up C.shape (min (C.dist a c) ((C.row a).e + (C.row c).e)) := by
    rw [edge_eq h ha, edge_eq h (Nat.le_succ_of_le hc)]
    refine congrArg (fun x => (x + (C.shape.δ - 1)) / C.shape.δ) ?_
    grind [edgeOf, net]
  refine ⟨e, e ▸ Nat.le_of_lt_succ ((Nat.div_lt_iff_lt_mul hs.δ_pos).2 ?_)⟩
  show min _ _ + (C.shape.δ - 1) < _
  have := half a ha; have := half c (Nat.le_succ_of_le hc); have := hs.δ_pos
  rw [Nat.succ_mul]; omega

/-- What the runs from `a` to `c` contribute to a lane is small. -/
private theorem share_le (h : C.Nodes) {a c : Nat} (ha : a ≤ C.shape.n + 1) (ha' : a ≠ C.shape.n)
    (hc : c < C.shape.n + 1) (j : Nat) :
    lane C.shape.kr (C.row a).run c * lane C.shape.k (C.row c).x j ≤ 2 ^ (C.shape.s + C.shape.t + 1) := by
  refine Nat.le_trans (Nat.mul_le_mul ((runs_lane h ha ha').1 c) ((pot_facts h (Nat.le_of_lt hc)).lane_le j)) ?_
  rw [← Nat.pow_add]
  exact Nat.pow_le_pow_right Nat.zero_lt_two (by omega)

/-- So is what all runs from `a` contribute. -/
private theorem shares_le (h : C.Nodes) {a : Nat} (ha : a ≤ C.shape.n + 1) (ha' : a ≠ C.shape.n) (j : Nat → Nat) :
    tot (C.shape.n + 1) (fun c => lane C.shape.kr (C.row a).run c * lane C.shape.k (C.row c).x (j c)) ≤
      (C.shape.n + 2) * 2 ^ (C.shape.s + C.shape.t + 1) :=
  Nat.le_trans (tot_le_mul fun c hc => share_le h ha ha' hc (j c)) (Nat.mul_le_mul_right _ (Nat.le_succ _))

/-- The sum over all runs from `a`.  No run ends at the near side. -/
private theorem run_sum (h : C.Nodes) {a : Nat} (ha : a ≤ C.shape.n + 1) (ha' : a ≠ C.shape.n) :
    C.rows.sum (runTerm C.shape (C.shape.kd * a) (C.row a).e (C.row a).run) = tot (C.shape.n + 1) fun c =>
      lane C.shape.kr (C.row a).run c * (C.row c).x >>> (C.shape.k * C.gain a c) := by
  have sum := Tree.sum_range (runTerm C.shape (C.shape.kd * a) (C.row a).e (C.row a).run) (sizes_sound h.sizes).rows
    (g := fun c => lane C.shape.kr (C.row a).run c * (C.row c).x >>>
      (C.shape.k * up C.shape (min (C.dist a c) ((C.row a).e + (C.row c).e))))
    fun c _ _ => by simp only [runTerm, Bool.cond_eq_ite, Nat.ble_eq, Nat.min_def]; rfl
  rw [tot, tot, (runs_lane h ha ha').2 _ (Nat.lt_succ_self _), Nat.zero_mul, Nat.zero_add, Nat.zero_add] at sum
  rw [← sum]
  exact tot_congr' fun c hc => by rw [(gain_eq h ha ha' (Nat.le_of_lt_succ hc)).1]

/-- Lanes of the potential before a run from `a`; the slack after the run is not capped yet. -/
private theorem y_lane (h : C.Nodes) {a : Nat} (ha : a ≤ C.shape.n + 1) (ha' : a ≠ C.shape.n) (j : Nat) :
    lane C.shape.k (C.row a).y j = if j + C.dip a < C.shape.z ∨ C.shape.B ≤ j then 0 else
      tot (C.shape.n + 1) fun c => lane C.shape.kr (C.row a).run c * lane C.shape.k (C.row c).x (j + C.gain a c) := by
  have hs := sizes_sound h.sizes
  have y : (C.row a).y = ((C.rows.sum (runTerm C.shape (C.shape.kd * a) (C.row a).e (C.row a).run) %
      2 ^ (C.shape.k * C.shape.B)) >>> (C.shape.k * (C.shape.z - C.dip a))) <<<
      (C.shape.k * (C.shape.z - C.dip a)) := by
    have := h.run a ha
    simp only [runPart, Nat.beq_eq, Bool.cond_eq_ite, ha', if_false] at this
    rw [this, ← dipAt_eq h ha]; rfl
  have term : ∀ j, tot (C.shape.n + 1) (fun c => lane C.shape.k (lane C.shape.kr (C.row a).run c *
        (C.row c).x >>> (C.shape.k * C.gain a c)) j) = tot (C.shape.n + 1) fun c =>
      lane C.shape.kr (C.row a).run c * lane C.shape.k (C.row c).x (j + C.gain a c) := fun j =>
    tot_congr' fun c hc => by
      rw [lane_mul fun j => ?_, lane_shiftRight]
      rw [lane_shiftRight]
      exact Nat.lt_of_le_of_lt (share_le h ha ha' hc _) (room_one hs (Nat.le_refl _))
  rw [y, run_sum h ha ha', lane_shiftLeft, lane_shiftRight, lane_mod,
    lane_tot fun j => term j ▸ Nat.lt_of_le_of_lt (shares_le h ha ha' _) (room_row hs), term]
  rcases Nat.lt_or_ge j (C.shape.z - C.dip a) with hj | hj
  · rw [if_pos hj, if_pos (by omega)]
  · rw [if_neg (Nat.not_lt.2 hj), Nat.sub_add_cancel hj]
    split
    · rw [if_neg (by omega)]
    · rw [if_pos (by omega)]

/-- Lanes of the potential before a run from `a`. -/
theorem run_lane (h : C.Nodes) {a : Nat} (ha : a ≤ C.shape.n + 1) (ha' : a ≠ C.shape.n) {j : Nat} (hj : j < C.shape.B) :
    lane C.shape.k (C.row a).y j = if j + C.dip a < C.shape.z then 0 else
      tot (C.shape.n + 1) fun c => lane C.shape.kr (C.row a).run c *
        lane C.shape.k (C.row c).x (min (j + C.gain a c) (C.shape.z + C.cap c)) := by
  simp only [y_lane h ha ha', Nat.not_le.2 hj, or_false]
  congr 1
  refine tot_congr' fun c hc => ?_
  rcases Nat.le_total (j + C.gain a c) (C.shape.z + C.cap c) with le | le
  · rw [Nat.min_eq_left le]
  · rw [Nat.min_eq_right le, (pot_facts h (Nat.le_of_lt hc)).flat _ le
      (Nat.add_lt_add_of_lt_of_le hj (gain_eq h ha ha' (Nat.le_of_lt_succ hc)).2)]

/-- No lane of the potential before a run is too large. -/
theorem run_lane_le (h : C.Nodes) {a : Nat} (ha : a ≤ C.shape.n + 1) (j : Nat) :
    lane C.shape.k (C.row a).y j ≤ (C.shape.n + 2) * 2 ^ (C.shape.s + C.shape.t + 1) := by
  by_cases ha' : a = C.shape.n
  · have y := h.run a ha
    simp only [runPart, Nat.beq_eq, Bool.cond_eq_ite, ha', if_true] at y
    simp [ha', y, lane]
  · rw [y_lane h ha ha']
    split
    · exact Nat.zero_le _
    · exact shares_le h ha ha' _

/-! ## Gaps -/

/-- Lanes of what the gap from `g` to `a` contributes. -/
private theorem gap_term {g a : Nat} (hg' : g ≠ C.shape.n) (ha : a < C.shape.n + 2) (j : Nat) :
    lane C.shape.k (gapTerm C.shape (C.shape.kd * g) (cond (Nat.blt g C.shape.n) g (C.shape.n + 2)) a (C.row a)) j =
      if C.shape.B ≤ C.gap g a ∨ (a = g ∧ g < C.shape.n) ∨ j < C.gap g a then 0 else
        lane C.shape.k (C.row a).y (j - C.gap g a) := by
  have e : down C.shape (Nat.mod (Nat.shiftRight (C.row a).col (C.shape.kd * g)) (Nat.pow 2 C.shape.kd)) = C.gap g a :=
    (if_neg hg').symm
  have skip : (a = if g < C.shape.n then g else C.shape.n + 2) ↔ a = g ∧ g < C.shape.n := by split <;> omega
  simp only [gapTerm, e, Bool.cond_eq_ite, Nat.ble_eq, Nat.beq_eq, Nat.blt_eq, skip]
  by_cases h₁ : C.shape.B ≤ C.gap g a
  · simp [h₁, lane]
  by_cases h₂ : a = g ∧ g < C.shape.n
  · simp [h₂, lane]
  · simp only [h₁, h₂, if_false, false_or]; exact lane_shiftLeft ..

/-- Lanes of the sum over all gaps from `g`. -/
private theorem gap_sum (h : C.Nodes) {g : Nat} (hg' : g ≠ C.shape.n) (j : Nat) :
    lane C.shape.k (C.gapTotal g) j = tot (C.shape.n + 2) fun a =>
      if C.shape.B ≤ C.gap g a ∨ (a = g ∧ g < C.shape.n) ∨ j < C.gap g a then 0 else
        lane C.shape.k (C.row a).y (j - C.gap g a) := by
  have hs := sizes_sound h.sizes
  have sum := Tree.sum_range (gapTerm C.shape (C.shape.kd * g) (cond (Nat.blt g C.shape.n) g (C.shape.n + 2))) hs.rows
    fun _ _ _ => rfl
  rw [tot, Nat.zero_add] at sum
  rw [show C.gapTotal g = _ from sum.symm,
    lane_tot fun j => Nat.lt_of_le_of_lt (tot_le_mul fun a ha => ?_) (room_sum hs)]
  · exact tot_congr' fun a ha => gap_term hg' ha j
  · refine Nat.le_trans (Nat.le_of_eq (gap_term hg' ha j)) ?_
    split
    · exact Nat.zero_le _
    · exact run_lane_le h (Nat.le_of_lt_succ ha) _

/-- Lanes of the potential after a run that ended at `g`. -/
theorem gap_lane (h : C.Nodes) {g : Nat} (hg : g ≤ C.shape.n + 1) (hg' : g ≠ C.shape.n) {j : Nat}
    (hj : j ≤ C.shape.z + C.cap g) (hj' : j + C.dip C.shape.n < C.shape.z + C.gap g C.shape.n) :
    (tot (C.shape.n + 2) fun a => if C.shape.B ≤ C.gap g a ∨ (a = g ∧ g < C.shape.n) ∨ j < C.gap g a then 0 else
      lane C.shape.k (C.row a).y (j - C.gap g a)) ≤ lane C.shape.k (C.row g).x j * 2 ^ C.shape.t := by
  have hs := sizes_sound h.sizes
  have facts := pot_facts h hg
  have top := facts.cap_lt
  have ok := h.gap g hg
  simp only [gapPart, Bool.or_eq_true, Bool.cond_eq_ite, Nat.ble_eq, Nat.beq_eq, ← Nat.min_def, shifted_left,
    hs.H, capAt_eq h hg, closeAt_eq h, hg', false_or] at ok
  have le := le_sound hs.k_pos (by omega) ok j (by omega)
  rw [gap_sum h hg', Nat.shiftLeft_eq, Nat.mul_comm, lane_mul fun j => ?_, Nat.mul_comm] at le
  · exact le
  · refine Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ (facts.lane_le j)) ?_
    rw [← Nat.pow_add]
    exact room_one hs (by omega)

end LerProof.Tables
