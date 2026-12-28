import LerProof.Order
import LerProof.CheckOrder
import LerProof.SoundExtract
/-! # Soundness of the checks that count faults -/
namespace LerProof.Tables
open DecoderProof
variable {C : Tables} {O : Order}

theorem upTo_sound {t : Nat} {p : Nat → Bool} (h : upTo t p = true) : ∀ k < t, p k = true := by
  induction t with
  | zero => intro k hk; omega
  | succ t ih =>
    have h : cond (p t) (upTo t p) false = true := h
    intro k hk
    cases ht : p t
    · simp [ht] at h
    · rcases Nat.lt_succ_iff_lt_or_eq.1 hk with hk | rfl
      · exact ih (by simpa [ht] using h) k hk
      · exact ht

/-! ## What the tables say -/

/-- The threshold after a run that ended at `h`, and before one that begins at `a`. -/
noncomputable def afterOf (C : Tables) (O : Order) (h k : Nat) : Nat := lane C.shape.kd (nth O.after k) h
noncomputable def beforeOf (C : Tables) (O : Order) (a k : Nat) : Nat := lane C.shape.kd (nth O.before k) a

/-- `r` faults may lead from `a` to `c`. -/
def Hops (C : Tables) (O : Order) (r a c : Nat) : Prop :=
  a ≤ C.shape.n + 1 ∧ a ≠ C.shape.n ∧ c ≤ C.shape.n ∧ lane C.shape.kd (O.hops.get c) a ≤ r

/-- A number that fits has small lanes, and none above the last node. -/
private theorem fits_small (hs : C.Sizes) {x c : Nat} (hc : c ≤ 2 ^ (C.shape.kd - 2))
    (h : fits C.shape.kd (C.shape.n + 2) C.Hd x (Nat.mul c C.ones) = true) :
    (∀ j, lane C.shape.kd x j ≤ c) ∧ ∀ j ≥ C.shape.n + 2, lane C.shape.kd x j = 0 := by
  have := room hs
  have kd := hs.kd_ge
  rw [hs.Hd] at h
  obtain ⟨lt, small⟩ := fits_sound (by omega) (Nat.le_refl _) h
  have high : ∀ j ≥ C.shape.n + 2, lane C.shape.kd x j = 0 := fun j hj => lane_eq_zero lt hj
  refine ⟨fun j => ?_, high⟩
  rcases Nat.lt_or_ge j (C.shape.n + 2) with hj | hj
  · have := small j hj
    change _ ≤ lane _ (c * C.ones) j at this
    rwa [lane_scale hs (by omega), if_pos hj] at this
  · rw [high j hj]; exact Nat.zero_le _

/-- What `rankSizes` says. -/
private structure Ranks (C : Tables) (O : Order) : Prop where
  t_lt : O.t < 2 ^ (C.shape.kd - 1)
  edge_le : ∀ j, lane C.shape.kd O.edge j ≤ 2 ^ (C.shape.kd - 3)
  edge_high : ∀ j ≥ C.shape.n + 2, lane C.shape.kd O.edge j = 0
  dip_le : dipAt C C.shape.n ≤ O.shift
  shift_lt : C.shape.δ * O.shift < 2 ^ (C.shape.kd - 2)
  after_lt : ∀ k < O.t, ∀ j, C.shape.δ * afterOf C O j k < 2 ^ (C.shape.kd - 2)
  after_high : ∀ k < O.t, ∀ j ≥ C.shape.n + 2, afterOf C O j k = 0
  before_lt : ∀ k < O.t, ∀ j, C.shape.δ * beforeOf C O j k < 2 ^ (C.shape.kd - 2)
  before_high : ∀ k < O.t, ∀ j ≥ C.shape.n + 2, beforeOf C O j k = 0
  start : O.t = 0 ∨ O.shift < afterOf C O (C.shape.n + 1) (O.t - 1)

private theorem ranks (hs : C.Sizes) (h : rankSizes C O = true) : Ranks C O := by
  have big := room hs
  have kd := hs.kd_ge
  simp only [rankSizes, Bool.and_eq_true, Bool.or_eq_true, Nat.blt_eq, Nat.ble_eq, Nat.beq_eq] at h
  obtain ⟨⟨⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩, h₅⟩, h₆⟩ := h
  have top (x : Nat) (hx : x ≤ topRank C.shape) : C.shape.δ * x < 2 ^ (C.shape.kd - 2) := by
    have := Nat.mul_le_mul_left C.shape.δ hx
    have := Nat.mul_div_le (2 ^ (C.shape.kd - 2) - 1) C.shape.δ
    have e : C.shape.δ * topRank C.shape = C.shape.δ * ((2 ^ (C.shape.kd - 2) - 1) / C.shape.δ) := rfl
    omega
  have low : topRank C.shape ≤ 2 ^ (C.shape.kd - 2) := by
    have := Nat.div_le_self (2 ^ (C.shape.kd - 2) - 1) C.shape.δ
    have e : topRank C.shape = (2 ^ (C.shape.kd - 2) - 1) / C.shape.δ := rfl
    omega
  have edge := fits_small hs (c := 2 ^ (C.shape.kd - 3)) (Nat.pow_le_pow_right Nat.two_pos (by omega)) h₂
  have lists k hk := by
    have := upTo_sound h₅ k hk
    simp only [Bool.and_eq_true] at this
    exact And.intro (fits_small hs low this.1) (fits_small hs low this.2)
  exact ⟨h₁, edge.1, edge.2, h₃, top _ h₄, fun k hk j => top _ ((lists k hk).1.1 j), fun k hk => (lists k hk).1.2,
    fun k hk j => top _ ((lists k hk).2.1 j), fun k hk => (lists k hk).2.2, h₆⟩

/-! ## Gaps -/

/-- The check of the gap to `a`, node by node. -/
private theorem skip_sound (h : C.Nodes) (R : Ranks C O) {a k : Nat} (ha : a < C.shape.n) (hk : k < O.t)
    (ok : skipOk C O a k = true) {g : Nat} (hg : g ≤ C.shape.n + 1) (far : g ≠ C.shape.n) (own : g ≠ a) :
    C.shape.δ * afterOf C O g k ≤ C.dist g a + C.shape.δ * beforeOf C O a k := by
  have hs := sizes_sound h.sizes
  have big := room hs
  have kd := hs.kd_ge
  have col := column h (Nat.le_succ_of_le (Nat.le_of_lt ha))
  have low := R.before_lt k hk a
  simp only [skipOk, Bool.cond_eq_ite, Nat.beq_eq, if_neg (show a ≠ Nat.succ C.shape.n by omega),
    if_neg (show a ≠ C.shape.n by omega), hs.Hd] at ok
  have ok := le_sound (by omega) (Nat.le_refl _) ok g (by omega)
  have left : lane C.shape.kd (C.shape.δ * nth O.after k) g = C.shape.δ * afterOf C O g k :=
    lane_mul (fun j => by have := R.after_lt k hk j; unfold afterOf at this; omega) g
  have one (i j : Nat) : lane C.shape.kd (2 ^ (C.shape.kd - 2) <<< (C.shape.kd * i)) j =
      if j = i then 2 ^ (C.shape.kd - 2) else 0 := lane_single (by omega) i j
  have two (j : Nat) : lane C.shape.kd (2 ^ (C.shape.kd - 2) <<< (C.shape.kd * a)
      + 2 ^ (C.shape.kd - 2) <<< (C.shape.kd * C.shape.n)) j =
      (if j = a then 2 ^ (C.shape.kd - 2) else 0) + if j = C.shape.n then 2 ^ (C.shape.kd - 2) else 0 := by
    rw [lane_add fun j => ?_, one, one]
    rw [one, one]; split <;> split <;> omega
  have move (j : Nat) : lane C.shape.kd ((C.row a).col + C.shape.δ * beforeOf C O a k * C.ones) j =
      C.dist j a + if j < C.shape.n + 2 then C.shape.δ * beforeOf C O a k else 0 := by
    have scale := lane_scale hs (w := C.shape.δ * beforeOf C O a k) (by omega)
    rw [lane_add fun j => ?_, scale]; · rfl
    have := col.small j
    rw [scale]; change C.dist j a + _ < _; split <;> omega
  have right : lane C.shape.kd ((C.row a).col + C.shape.δ * beforeOf C O a k * C.ones
      + (2 ^ (C.shape.kd - 2) <<< (C.shape.kd * a) + 2 ^ (C.shape.kd - 2) <<< (C.shape.kd * C.shape.n))) g =
      C.dist g a + C.shape.δ * beforeOf C O a k := by
    rw [lane_add fun j => ?_, move, two, if_pos (by omega), if_neg own, if_neg far]
    · rfl
    · have := col.small j
      rw [move, two]; split <;> split <;> split <;> omega
  exact left ▸ right ▸ ok

/-- The same at the near side, where only the start needs a check. -/
private theorem near_sound {k : Nat} (ok : skipOk C O (C.shape.n + 1) k = true) :
    afterOf C O (C.shape.n + 1) k ≤ beforeOf C O (C.shape.n + 1) k := by
  simp only [skipOk, Bool.cond_eq_ite, Nat.beq_eq, Nat.succ_eq_add_one, if_true] at ok
  exact Nat.le_of_ble_eq_true ok

/-- The check at the far side. -/
private theorem stop_sound (h : C.Nodes) (R : Ranks C O) {k : Nat} (hk : k < O.t)
    (ok : skipOk C O C.shape.n k = true) {g : Nat} (hg : g ≤ C.shape.n + 1) :
    C.shape.δ * afterOf C O g k ≤ C.dist g C.shape.n + C.shape.δ * (O.shift - dipAt C C.shape.n) := by
  have hs := sizes_sound h.sizes
  have big := room hs
  have kd := hs.kd_ge
  have col := column h (Nat.le_succ C.shape.n)
  have low := R.shift_lt
  have less := Nat.mul_le_mul_left C.shape.δ (Nat.sub_le O.shift (dipAt C C.shape.n))
  simp only [skipOk, Bool.cond_eq_ite, Nat.beq_eq, if_neg (show C.shape.n ≠ Nat.succ C.shape.n by omega),
    if_true, hs.Hd] at ok
  have ok := le_sound (by omega) (Nat.le_refl _) ok g (by omega)
  have left : lane C.shape.kd (C.shape.δ * nth O.after k) g = C.shape.δ * afterOf C O g k :=
    lane_mul (fun j => by have := R.after_lt k hk j; unfold afterOf at this; omega) g
  have right : lane C.shape.kd ((C.row C.shape.n).col + C.shape.δ * (O.shift - dipAt C C.shape.n) * C.ones) g =
      C.dist g C.shape.n + C.shape.δ * (O.shift - dipAt C C.shape.n) := by
    have scale := lane_scale hs (w := C.shape.δ * (O.shift - dipAt C C.shape.n)) (by omega)
    rw [lane_add fun j => ?_, scale, if_pos (by omega)]; · rfl
    have := col.small j
    rw [scale]; change C.dist j C.shape.n + _ < _; split <;> omega
  exact left ▸ right ▸ ok

/-! ## Runs -/

/-- The check of the runs to `c`, start by start. -/
private theorem credit_sound (h : C.Nodes) (R : Ranks C O) {c k j : Nat} (hc : c ≤ C.shape.n) (hk : k < O.t)
    (hj : j < k) (edges : ∀ a ≤ C.shape.n + 1, lane C.shape.kd O.edge a = (C.row a).e)
    (small : (∀ a, lane C.shape.kd (O.hops.get c) a ≤ 2 ^ (C.shape.kd - 2)) ∧
      ∀ a ≥ C.shape.n + 2, lane C.shape.kd (O.hops.get c) a = 0) (ok : creditOk C O c k j = true) :
    O.shift + up C.shape (C.row c).e < afterOf C O c j ∨ ∀ a ≤ C.shape.n + 1, a ≠ C.shape.n →
      lane C.shape.kd (O.hops.get c) a ≤ k - j →
        C.dist a c + C.shape.δ * beforeOf C O a k ≤ C.shape.δ * afterOf C O c j ∨
        (C.row a).e + (C.row c).e + C.shape.δ * beforeOf C O a k ≤ C.shape.δ * afterOf C O c j := by
  have hs := sizes_sound h.sizes
  have big := room hs
  have kd := hs.kd_ge
  have half : 2 ^ (C.shape.kd - 2) = 2 * 2 ^ (C.shape.kd - 3) := by rw [← Nat.pow_succ']; congr 1; omega
  have col := column h (Nat.le_succ_of_le hc)
  have goal := R.after_lt j (Nat.lt_trans hj hk) c
  have t_lt := R.t_lt
  have e_le : (C.row c).e ≤ 2 ^ (C.shape.kd - 3) := edges c (by omega) ▸ R.edge_le c
  simp only [creditOk, Bool.or_eq_true, Nat.blt_eq, Nat.beq_eq, hs.Hd] at ok
  refine ok.imp id fun ok a ha far few => ?_
  have top := lane_scale hs (w := C.shape.δ * afterOf C O c j) (by omega)
  have count := lane_scale hs (w := k - j) (by omega)
  have flat := lane_scale hs (w := (C.row c).e) (by omega)
  have low (i : Nat) : lane C.shape.kd (C.shape.δ * nth O.before k) i = C.shape.δ * beforeOf C O i k :=
    lane_mul (fun j => by have := R.before_lt k hk j; unfold beforeOf at this; omega) i
  have low_lt := R.before_lt k hk
  have low_high (i : Nat) (hi : C.shape.n + 2 ≤ i) : C.shape.δ * beforeOf C O i k = 0 := by
    rw [R.before_high k hk i hi, Nat.mul_zero]
  have direct (i : Nat) : lane C.shape.kd ((C.row c).col + C.shape.δ * nth O.before k) i =
      C.dist i c + C.shape.δ * beforeOf C O i k := by
    rw [lane_add fun i => ?_, low]; · rfl
    have := col.small i; have := low_lt i
    rw [low]; change C.dist i c + _ < _; omega
  have flat_add (i : Nat) : lane C.shape.kd (O.edge + (C.row c).e * C.ones) i =
      lane C.shape.kd O.edge i + if i < C.shape.n + 2 then (C.row c).e else 0 := by
    rw [lane_add fun i => ?_, flat]
    have := R.edge_le i
    rw [flat]; split <;> omega
  have around (i : Nat) : lane C.shape.kd (O.edge + (C.row c).e * C.ones + C.shape.δ * nth O.before k) i =
      lane C.shape.kd O.edge i + (if i < C.shape.n + 2 then (C.row c).e else 0) + C.shape.δ * beforeOf C O i k := by
    rw [lane_add fun i => ?_, low, flat_add]
    have := R.edge_le i; have := low_lt i
    rw [low, flat_add]; split <;> omega
  have some := lanesCmp_sound (k := C.shape.kd) (n := C.shape.n + 2) (x := O.hops.get c) (y := (k - j) * C.ones) (by omega)
    (fun i => by have := small.1 i; omega) small.2 (fun i => by rw [count]; split <;> omega) a
  have yes := lanesCmp_sound (k := C.shape.kd) (n := C.shape.n + 2) (x := (C.row c).col + C.shape.δ * nth O.before k)
    (y := C.shape.δ * afterOf C O c j * C.ones) (by omega)
    (fun i => by have := col.small i; have := low_lt i; rw [direct]; omega)
    (fun i hi => by rw [direct, col.high i hi, low_high i hi]) (fun i => by rw [top]; split <;> omega) a
  have also := lanesCmp_sound (k := C.shape.kd) (n := C.shape.n + 2)
    (x := O.edge + (C.row c).e * C.ones + C.shape.δ * nth O.before k)
    (y := C.shape.δ * afterOf C O c j * C.ones) (by omega)
    (fun i => by have := R.edge_le i; have := low_lt i; rw [around]; split <;> omega)
    (fun i hi => by rw [around, R.edge_high i hi, low_high i hi, if_neg (by omega)])
    (fun i => by rw [top]; split <;> omega) a
  rw [count, if_pos (show a < C.shape.n + 2 by omega), if_pos ⟨by omega, few⟩] at some
  rw [direct, top, if_pos (show a < C.shape.n + 2 by omega)] at yes
  rw [around, top, edges a ha, if_pos (show a < C.shape.n + 2 by omega), if_pos (show a < C.shape.n + 2 by omega)] at also
  have bit := lane_single (k := C.shape.kd) (Nat.one_lt_two_pow (by omega)) C.shape.n a
  rw [if_neg far] at bit
  have all := congrArg (lane C.shape.kd · a) ok
  change lane _ (lanesCmp _ _ _ _ ((k - j) * C.ones) &&& (lanesCmp _ _ _ _ (C.shape.δ * afterOf C O c j * C.ones) |||
    lanesCmp _ _ _ _ (C.shape.δ * afterOf C O c j * C.ones) ||| 1 <<< (C.shape.kd * C.shape.n))) a =
      lane _ (lanesCmp _ _ _ _ ((k - j) * C.ones)) a at all
  rw [lane_and, lane_or, lane_or, some, bit] at all
  rcases Classical.em (C.dist a c + C.shape.δ * beforeOf C O a k ≤ C.shape.δ * afterOf C O c j) with first | first
  · exact .inl first
  rcases Classical.em ((C.row a).e + (C.row c).e + C.shape.δ * beforeOf C O a k ≤ C.shape.δ * afterOf C O c j) with other | other
  · exact .inr other
  · rw [if_neg fun x => first x.2] at yes
    rw [if_neg fun x => other x.2] at also
    erw [yes, also] at all
    simp at all

/-- What `hopOk` says about the runs that end at `c`. -/
private structure Column' (C : Tables) (O : Order) (c : Nat) : Prop where
  small : ∀ a, lane C.shape.kd (O.hops.get c) a ≤ 2 ^ (C.shape.kd - 2)
  high : ∀ a ≥ C.shape.n + 2, lane C.shape.kd (O.hops.get c) a = 0
  link : ∀ i ∈ (C.row c).adj, other (C.link i) c ≠ C.shape.n → lane C.shape.kd (O.hops.get c) (other (C.link i) c) ≤ 1 ∧
    (other (C.link i) c ≠ C.shape.n + 1 → ∀ a < C.shape.n + 2, lane C.shape.kd (O.hops.get c) a ≤
      lane C.shape.kd (O.hops.get (other (C.link i) c) + C.ones) a)

private theorem hop_column (hs : C.Sizes) {c : Nat} (ok : hopOk C O c = true) : Column' C O c := by
  have big := room hs
  have kd := hs.kd_ge
  simp only [hopOk, Bool.and_eq_true, Bool.or_eq_true, List.all_eq_true, Nat.beq_eq, Nat.ble_eq] at ok
  obtain ⟨fit, ok⟩ := ok
  have fit := fits_small hs (c := 2 ^ (C.shape.kd - 2)) (Nat.le_refl _) fit
  refine ⟨fit.1, fit.2, fun i hi far => ?_⟩
  obtain ⟨one, more⟩ := (ok i hi).resolve_left far
  refine ⟨one, fun near => ?_⟩
  have more := more.resolve_left near
  rw [hs.Hd] at more
  exact le_sound (by omega) (Nat.le_refl _) more

/-- **The thresholds are sound.** -/
theorem counts (h : C.Nodes) (sizes : rankSizes C O = true) (nodes : ∀ a ≤ C.shape.n + 1, rankOk C O a = true) :
    Counts C.net C.gap C.gain C.dip C.cap O.shift O.t (afterOf C O) (beforeOf C O) (Hops C O) ∧
      (0 < O.t → O.shift < afterOf C O C.net.near (O.t - 1)) := by
  have hs := sizes_sound h.sizes
  have R := ranks hs sizes
  have δ := hs.δ_pos
  have net := net_ok hs h.links
  have kd := hs.kd_ge
  have big := room hs
  have dist := dist_ok h
  have edge a (ha : a ≤ C.shape.n + 1) : lane C.shape.kd O.edge a = (C.row a).e := by
    have := nodes a ha
    simp only [rankOk, Bool.and_eq_true, Nat.beq_eq] at this
    exact this.1.1
  have skips a (ha : a ≤ C.shape.n + 1) : ∀ k < O.t, skipOk C O a k = true := by
    have := nodes a ha
    simp only [rankOk, Bool.and_eq_true] at this
    exact upTo_sound this.1.2
  have inner c (hc : c ≤ C.shape.n) : Column' C O c ∧ ∀ k < O.t, ∀ j < k, creditOk C O c k j = true := by
    have := nodes c (by omega)
    simp only [rankOk, Bool.and_eq_true, Bool.or_eq_true, Nat.beq_eq] at this
    have := this.2.resolve_left (by omega)
    exact ⟨hop_column hs this.1, fun k hk => upTo_sound (upTo_sound this.2 k hk)⟩
  -- a dart seen from its end
  have back {a : Nat} {d : Nat × Nat} (hd : d ∈ C.net.darts a) :
      a ≤ C.shape.n + 1 ∧ a ≠ C.shape.n ∧ d.2 ≤ C.shape.n ∧ d.1 ∈ (C.row d.2).adj ∧ other (C.link d.1) d.2 = a := by
    have le := net.dart_le hd
    obtain ⟨hi, ends, ha, -⟩ := Net.mem_darts.1 hd
    have l := links_sound hs h.links d.1 hi
    obtain ⟨at_c, same⟩ := (other_iff l.ends).1 ends
    refine ⟨?_, ha, le, ?_, same⟩
    · rcases ends with e | e
      · exact (show (C.link d.1).u = a from e.1) ▸ l.u_le
      · exact (show (C.link d.1).v = a from e.1) ▸ l.v_le
    · rcases at_c with e | e
      · exact (show (C.link d.1).u = d.2 from e) ▸ l.at_u
      · exact (show (C.link d.1).v = d.2 from e) ▸ l.at_v
  refine ⟨⟨fun _ a d hd => ?_, fun r a b _ _ known d hd => ?_, fun r k a c pos small hk known => ?_,
    fun g a k hg far ha hk => ?_, fun g k hg hk => ?_⟩, fun pos => R.start.resolve_left (Nat.ne_of_gt pos)⟩
  · obtain ⟨ha, far, hc, hi, same⟩ := back hd
    exact ⟨ha, far, hc, same ▸ (((inner d.2 hc).1.link d.1 hi) (same.symm ▸ far)).1⟩
  · obtain ⟨-, far, hc, hi, same⟩ := back hd
    obtain ⟨ha, start, hb, few⟩ := known
    have step := (((inner d.2 hc).1.link d.1 hi) (same.symm ▸ far)).2 (by rw [same]; omega) a (by omega)
    rw [same, lane_add fun j => ?_, lane_ones hs, if_pos (by omega)] at step
    · exact ⟨ha, start, hc, by omega⟩
    · have := (inner b hb).1.small j
      rw [lane_ones hs]; split <;> omega
  · obtain ⟨ha, start, hc, few⟩ := known
    obtain ⟨column, credit⟩ := inner c hc
    have cap : C.cap c = up C.shape (C.row c).e := by rw [edge_eq h (by omega)]; rfl
    rcases credit_sound h R hc hk (Nat.sub_lt_of_pos_le pos small) edge ⟨column.small, column.high⟩
      (credit k hk (k - r) (by omega)) with much | all
    · exact .inr (by rw [cap]; exact much)
    · refine .inl ?_
      have all := all a ha start (by omega)
      rw [edge_eq h ha, edge_eq h (show c ≤ C.shape.n + 1 by omega)] at all
      -- the gain is at most either of the two
      have less : (if a < C.net.n ∧ c < C.net.n then
          min (C.dist a c) (edgeOf C.net C.dist a + edgeOf C.net C.dist c)
          else edgeOf C.net C.dist a + edgeOf C.net C.dist c) + C.shape.δ * beforeOf C O a k
          ≤ C.shape.δ * afterOf C O c (k - r) := by
        have around : ¬(a < C.shape.n ∧ c < C.shape.n) →
            edgeOf C.net C.dist a + edgeOf C.net C.dist c ≤ C.dist a c := fun out => by
          change (if a < C.shape.n then min (C.dist a C.shape.n) (C.dist (C.shape.n + 1) a) else 0)
            + (if c < C.shape.n then min (C.dist c C.shape.n) (C.dist (C.shape.n + 1) c) else 0) ≤ _
          rcases Nat.lt_or_ge a C.shape.n with x | x
          · obtain rfl : c = C.shape.n := by omega
            rw [if_pos x, if_neg (Nat.lt_irrefl _)]; omega
          · obtain rfl : a = C.shape.n + 1 := by omega
            rw [if_neg (by omega)]; split <;> omega
        split
        · rcases all with x | x <;> omega
        · rename_i out
          have := around out
          rcases all with x | x <;> omega
      change beforeOf C O a k + (_ + (C.shape.δ - 1)) / C.shape.δ ≤ _
      generalize (if a < C.net.n ∧ c < C.net.n then _ else _ : Nat) = g at less ⊢
      have : (g + (C.shape.δ - 1)) / C.shape.δ < afterOf C O c (k - r) - beforeOf C O a k + 1 := by
        rw [Nat.div_lt_iff_lt_mul δ, Nat.add_mul, Nat.sub_mul, Nat.mul_comm _ C.shape.δ, Nat.mul_comm _ C.shape.δ]
        omega
      have : beforeOf C O a k ≤ afterOf C O c (k - r) := Nat.le_of_mul_le_mul_left (by omega) δ
      omega
  · have hg : g ≤ C.shape.n + 1 := hg
    have far : g ≠ C.shape.n := far
    have start : a ≤ C.shape.n + 1 ∧ a ≠ C.shape.n := tails_start ha
    have e : C.gap g a = C.dist g a / C.shape.δ := if_neg far
    rcases Nat.lt_or_ge a C.shape.n with small | large
    · have own : g ≠ a := by
        rintro rfl
        have ha : g ∈ tails C.shape.n g := ha
        grind [tails]
      have gap := skip_sound h R small hk (skips a start.1 k hk) hg far own
      have : afterOf C O g k - beforeOf C O a k ≤ C.dist g a / C.shape.δ := by
        rw [Nat.le_div_iff_mul_le δ, Nat.sub_mul, Nat.mul_comm _ C.shape.δ, Nat.mul_comm _ C.shape.δ]; omega
      omega
    · have near : a = C.shape.n + 1 := by have := start.2; omega
      subst near
      have same : g = C.shape.n + 1 := by
        have ha : C.shape.n + 1 ∈ tails C.shape.n g := ha
        grind [tails]
      subst same
      exact Nat.le_trans (near_sound (skips _ (Nat.le_refl _) k hk)) (Nat.le_add_left _ _)
  · have hg : g ≤ C.shape.n + 1 := hg
    have stop := stop_sound h R hk (skips _ (Nat.le_succ _) k hk) hg
    have dip : C.dip C.net.far = dipAt C C.shape.n := by
      show (edgeOf C.net C.dist C.shape.n + C.shape.κ) / C.shape.δ = _
      rw [← edge_eq h (Nat.le_succ _)]; rfl
    have gap : C.dist g C.shape.n / C.shape.δ ≤ C.gap g C.net.far := by
      show _ ≤ if g = C.shape.n then 0 else C.dist g C.shape.n / C.shape.δ
      split
      · rename_i e; rw [e, dist.refl C.shape.n (Nat.le_succ _), Nat.zero_div]; exact Nat.le_refl 0
      · exact Nat.le_refl _
    have : afterOf C O g k - (O.shift - dipAt C C.shape.n) ≤ C.dist g C.shape.n / C.shape.δ := by
      rw [Nat.le_div_iff_mul_le δ, Nat.sub_mul, Nat.mul_comm _ C.shape.δ, Nat.mul_comm _ C.shape.δ]; omega
    have := R.dip_le
    rw [dip]; omega

/-- The checks of all nodes, as one statement. -/
theorem ranks_of {n : Nat} (hn : C.shape.n + 2 = n) (all : All (fun a => rankOk C O a = true) 0 n) :
    ∀ a ≤ C.shape.n + 1, rankOk C O a = true := fun a ha => all.get a (Nat.zero_le a) (by omega)

/-! ## Weaker noise -/

/-- **Soundness for circuits with weaker noise.**  If no fault is more than `r ≤ 1` times as likely as in the circuit of the
certificate, the bound falls by `r ^ t`. -/
noncomputable def circuit_scaled {F : Frame} {W : Sweep} {G₁ G₂ : Graph} {forest : List Nat} (h : C.Nodes)
    (hF : C.frameOk F G₁ G₂ forest = true) (hE : C.Lines F W 0 G₁) (hK : keepOk F W = true) {Ci : Circuit}
    (hR : W.resultsOk Ci = true) {X Z n : Nat} {accs : List Nat} (hS : W.Stretches Ci.den Ci.ops X Z accs n)
    (hP : C.pricesOk W Ci.den n accs = true) {near : Row} (hn : C.row (C.shape.n + 1) = near) {hi : Rat}
    (hhi : C.bound near ≤ hi) (hO : rankSizes C O = true) (ranks : ∀ a ≤ C.shape.n + 1, rankOk C O a = true) {r : Rat}
    (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {Ci' : Circuit} (below : Ci'.Below r Ci) :
    Ci'.Obligations (fun D => MinWeight (G₁ ++ G₂) D C.shape.κ) 0 (r ^ O.t * hi) :=
  have order := counts h hO ranks
  circuit_obligations h hF hE hK hR hS hP h₀ h₁ below fun hc paid =>
    Rat.le_trans (Prices.power (net_ok (sizes_sound h.sizes) h.links) (table h) (prices h)
        (order.1.order (net_ok (sizes_sound h.sizes) h.links) order.2) h₀ h₁ hc paid)
      (Rat.mul_le_mul_of_nonneg_left (pot_start C ▸ hn ▸ hhi) (Rat.pow_nonneg h₀))

end LerProof.Tables
