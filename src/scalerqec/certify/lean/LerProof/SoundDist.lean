import LerProof.Eval
/-! # Soundness of the distance checks -/
namespace LerProof.Tables
open DecoderProof
variable {C : Tables}

/-- A lane has room for four of the largest distances. -/
theorem room (hs : C.Sizes) : 0 < 2 ^ (C.shape.kd - 2) ∧
    2 ^ (C.shape.kd - 1) = 2 * 2 ^ (C.shape.kd - 2) ∧ 2 ^ C.shape.kd = 2 * 2 ^ (C.shape.kd - 1) := by
  have := hs.kd_ge
  rw [← Nat.pow_succ', ← Nat.pow_succ']
  exact ⟨Nat.two_pow_pos _, by congr 1; omega, by congr 1; omega⟩

/-- Lanes of `ones`. -/
theorem lane_ones (hs : C.Sizes) (j : Nat) :
    lane C.shape.kd C.ones j = if j < C.shape.n + 2 then 1 else 0 := by
  rw [hs.ones, lane_fill (Nat.one_lt_two_pow (by have := hs.kd_ge; omega))]

/-- Lanes of a multiple of `ones`. -/
theorem lane_scale (hs : C.Sizes) {w : Nat} (hw : w < 2 ^ C.shape.kd) (j : Nat) :
    lane C.shape.kd (w * C.ones) j = if j < C.shape.n + 2 then w else 0 := by
  rw [lane_mul fun j => by rw [lane_ones hs]; split <;> omega, lane_ones hs]
  split <;> simp

/-- What `distOk` says about node `b`. -/
structure Column (C : Tables) (b : Nat) : Prop where
  small : ∀ j, C.dist j b ≤ 2 ^ (C.shape.kd - 2)
  high : ∀ j ≥ C.shape.n + 2, C.dist j b = 0
  own : C.dist b b = 0
  len : (C.row b).adj.length < 2 ^ (C.shape.kd - 1)
  ends : ∀ i ∈ (C.row b).adj, i < C.shape.m ∧ ((C.link i).u = b ∨ (C.link i).v = b)
  step : b ≠ C.shape.n + 1 → ∀ i ∈ (C.row b).adj, other (C.link i) b ≠ C.shape.n → ∀ j < C.shape.n + 2,
    C.dist j b ≤ lane C.shape.kd (C.through b (C.link i)) j
  reach : b ≠ C.shape.n + 1 → ∀ j < C.shape.n + 2,
    lane C.shape.kd (C.aims b) j ≤ lane C.shape.kd (C.hits b (C.row b).adj) j
  e : (C.row b).e = edgeOf C.net C.dist b

/-- The checks of a node, lane by lane. -/
theorem column (h : C.Nodes) {b : Nat} (hb : b ≤ C.shape.n + 1) : C.Column b := by
  have hs := sizes_sound h.sizes
  have := room hs
  have kd := hs.kd_ge
  have h := h.node b hb
  simp only [nodeOk, distOk, stepOk, hs.Hd, Bool.and_eq_true, Bool.or_eq_true, List.all_eq_true, Bool.cond_eq_ite,
    Nat.blt_eq, Nat.beq_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩, h₅⟩, h₆⟩, -⟩, -⟩ := h
  obtain ⟨lt, small⟩ := fits_sound (by omega) (Nat.le_refl _) h₁
  have high : ∀ j ≥ C.shape.n + 2, C.dist j b = 0 := fun j hj => lane_eq_zero lt hj
  refine ⟨fun j => ?_, high, h₂, h₃, fun i hi => (h₄ i hi).1, fun hn i hi ho => ?_, fun hn => ?_, h₆⟩
  · rcases Nat.lt_or_ge j (C.shape.n + 2) with hj | hj
    · have := small j hj
      change _ ≤ lane _ (2 ^ (C.shape.kd - 2) * C.ones) j at this
      rwa [lane_scale hs (by omega), if_pos hj] at this
    · rw [high j hj]; exact Nat.zero_le _
  · have := (h₄ i hi).2
    rw [if_neg (not_or.2 ⟨hn, ho⟩)] at this
    exact le_sound (by omega) (Nat.le_refl _) this
  · exact le_sound (by omega) (Nat.le_refl _) (h₅.resolve_left hn)

/-- The two ends of a link, given one of them. -/
theorem other_iff {l : Link} (hl : l.u ≠ l.v) {a b : Nat} :
    (l.u = a ∧ l.v = b) ∨ (l.v = a ∧ l.u = b) ↔ (l.u = b ∨ l.v = b) ∧ other l b = a := by
  simp only [other, Bool.cond_eq_ite, Nat.beq_eq]
  grind

/-- Lanes of `through` are distances through a link, and small enough to compare. -/
private theorem lane_through (h : C.Nodes) {i : Nat} (hi : i < C.shape.m) (b j : Nat) :
    lane C.shape.kd (C.through b (C.link i)) j < 2 ^ (C.shape.kd - 1) ∧
      lane C.shape.kd (C.through b (C.link i)) j =
        if j < C.shape.n + 2 then C.dist j (other (C.link i) b) + (C.link i).w else 0 := by
  have hs := sizes_sound h.sizes
  have := room hs
  have l := links_sound hs h.links i hi
  have hw := l.w_lt
  have col := column h (b := other (C.link i) b) <| by
    unfold other
    cases Nat.beq (C.link i).u b
    · exact l.u_le
    · exact l.v_le
  have scale := lane_scale hs (w := (C.link i).w) (by omega)
  have low : ∀ j, C.dist j (other (C.link i) b) + lane C.shape.kd ((C.link i).w * C.ones) j < 2 ^ (C.shape.kd - 1) :=
    fun j => by have := col.small j; rw [scale]; split <;> omega
  have sum : lane C.shape.kd (C.through b (C.link i)) j = _ :=
    lane_add (fun j => Nat.lt_of_lt_of_le (low j) (by omega)) j
  refine ⟨sum ▸ low j, sum.trans ?_⟩
  change C.dist j _ + lane _ ((C.link i).w * C.ones) j = _
  rw [scale]
  split
  · rfl
  · exact col.high j (by omega)

/-- The distance from `j` to `b` is attained through link `i`. -/
private noncomputable def attains (C : Tables) (b j i : Nat) : Bool :=
  j < C.shape.n + 2 ∧ other (C.link i) b ≠ C.shape.n ∧ (other (C.link i) b = C.shape.n + 1 → j = C.shape.n + 1) ∧
    C.dist j (other (C.link i) b) + (C.link i).w ≤ C.dist j b

/-- What one link adds to `hits`. -/
private theorem lane_hit (h : C.Nodes) {b : Nat} (hb : b ≤ C.shape.n + 1) {i : Nat} (hi : i < C.shape.m) (j : Nat) :
    lane C.shape.kd (C.hits b [i]) j = if C.attains b j i then 1 else 0 := by
  have hs := sizes_sound h.sizes
  have := room hs
  have kd := hs.kd_ge
  have small := (column h hb).small
  have ht := lane_through h hi b
  have cmp := lanesCmp_sound (n := C.shape.n + 2) (by omega) (fun j => (ht j).1)
    (fun j hj => by rw [(ht j).2, if_neg (Nat.not_lt.2 hj)])
    (fun j => show C.dist j b < _ by have := small j; omega) j
  rw [← hs.Hd, (ht j).2] at cmp
  change _ = if _ ∧ _ ≤ C.dist j b then 1 else 0 at cmp
  have near := lane_and C.shape.kd (lanesCmp C.shape.kd (C.shape.n + 2) C.Hd (C.through b (C.link i)) (C.row b).col)
    (1 <<< (C.shape.kd * (C.shape.n + 1))) j
  rw [cmp, lane_single (Nat.one_lt_two_pow (by omega))] at near
  simp only [hits, attains, Nat.add_eq, Nat.zero_add, Bool.cond_eq_ite, Nat.beq_eq, decide_eq_true_eq]
  split
  · rename_i far; simp [lane, far]
  · split
    · exact near.trans (by grind)
    · exact cmp.trans (by grind)

/-- Lane `j` of `hits` counts the links through which the distance from `j` is attained. -/
private theorem lane_hits (h : C.Nodes) {b : Nat} (hb : b ≤ C.shape.n + 1) {l : List Nat}
    (hl : ∀ i ∈ l, i < C.shape.m) (len : l.length < 2 ^ C.shape.kd) (j : Nat) :
    lane C.shape.kd (C.hits b l) j = l.countP (C.attains b j) := by
  induction l generalizing j with
  | nil => simp [hits, lane]
  | cons i l ih =>
    rw [List.forall_mem_cons] at hl
    rw [List.length_cons] at len
    have ih := ih hl.2 (by omega)
    have split : C.hits b (i :: l) = C.hits b l + C.hits b [i] := by simp [hits]
    rw [split, lane_add fun j => ?_, ih, lane_hit h hb hl.1, List.countP_cons]
    have := List.countP_le_length (p := C.attains b j) (l := l)
    rw [ih, lane_hit h hb hl.1]; split <;> omega

/-- The distance to `b` must be attained from every node except `b` itself and the far side. -/
private theorem lane_aims (hs : C.Sizes) {b j : Nat} (hb : b ≤ C.shape.n + 1) (hj : j < C.shape.n + 2)
    (hf : j ≠ C.shape.n) (hn : j ≠ b) : lane C.shape.kd (C.aims b) j = 1 := by
  have bit := lane_single (k := C.shape.kd) (Nat.one_lt_two_pow (by have := hs.kd_ge; omega))
  simp only [aims, Bool.cond_eq_ite, Nat.beq_eq]
  split
  · change lane _ (C.ones - 1 <<< (C.shape.kd * C.shape.n)) j = 1
    rw [lane_sub fun j => by rw [lane_ones hs, bit]; split <;> split <;> omega, lane_ones hs, bit, if_pos hj, if_neg hf]
  · change lane _ (C.ones - 1 <<< (C.shape.kd * b) - 1 <<< (C.shape.kd * C.shape.n)) j = 1
    have own := lane_sub (k := C.shape.kd) (x := C.ones) (y := 1 <<< (C.shape.kd * b))
      fun j => by rw [lane_ones hs, bit]; split <;> split <;> omega
    rw [lane_sub fun j => by rw [own, lane_ones hs, bit, bit]; split <;> split <;> split <;> omega, own, lane_ones hs,
      bit, bit, if_pos hj, if_neg hf, if_neg hn]

/-- No link shortens a distance, unless it leaves the far side or enters the near side. -/
private theorem no_shortcut (h : C.Nodes) {i a b j : Nat} (hi : i < C.shape.m)
    (ends : ((C.link i).u = a ∧ (C.link i).v = b) ∨ ((C.link i).v = a ∧ (C.link i).u = b)) (ha : a ≠ C.shape.n)
    (hb : b ≠ C.shape.n + 1) (hj : j < C.shape.n + 2) : C.dist j b ≤ C.dist j a + (C.link i).w := by
  have l := links_sound (sizes_sound h.sizes) h.links i hi
  obtain ⟨at_b, rfl⟩ := (other_iff l.ends).1 ends
  have : b ≤ C.shape.n + 1 ∧ i ∈ (C.row b).adj := by
    rcases at_b with rfl | rfl
    · exact ⟨l.u_le, l.at_u⟩
    · exact ⟨l.v_le, l.at_v⟩
  have := (column h this.1).step hb i this.2 ha j hj
  rwa [(lane_through h hi b j).2, if_pos hj] at this

/-- The distance from `j` to `b` is attained through a link, unless `j` is `b` itself or the far side. -/
private theorem attained (h : C.Nodes) {b j : Nat} (hb : b ≤ C.shape.n) (hj : j < C.shape.n + 2)
    (hf : j ≠ C.shape.n) (hn : j ≠ b) : ∃ i ∈ (C.row b).adj, C.attains b j i := by
  have hs := sizes_sound h.sizes
  have := room hs
  have col := column h (Nat.le_succ_of_le hb)
  have := col.len
  have aim := col.reach (by omega) j hj
  rw [lane_aims hs (by omega) hj hf hn, lane_hits h (by omega) (fun i hi => (col.ends i hi).1) (by omega)] at aim
  exact List.countP_pos_iff.1 aim

/-- The columns are distances. -/
theorem dist_ok (h : C.Nodes) : Dist C.net C.dist where
  refl _ ha := (column h ha).own
  step := fun ⟨_, _, _⟩ ⟨hi, ends, ha, hb⟩ _ hj _ => no_shortcut h hi ends ha hb (Nat.lt_succ_of_le hj)
  reach j b hj hf hb hn := by
    obtain ⟨i, hi, hit⟩ := attained h hb (Nat.lt_succ_of_le hj) hf (Ne.symm hn)
    obtain ⟨-, far, near, le⟩ := of_decide_eq_true hit
    obtain ⟨hm, at_b⟩ := (column h (Nat.le_succ_of_le hb)).ends i hi
    have l := links_sound (sizes_sound h.sizes) h.links i hm
    exact ⟨⟨i, other (C.link i) b, b⟩, ⟨hm, (other_iff l.ends).2 ⟨at_b, rfl⟩, far, Nat.ne_of_lt (Nat.lt_succ_of_le hb)⟩,
      rfl, near, le⟩

/-- The entry `e` is the distance to the nearer side of the boundary. -/
theorem edge_eq (h : C.Nodes) {a : Nat} (ha : a ≤ C.shape.n + 1) : (C.row a).e = edgeOf C.net C.dist a :=
  (column h ha).e

end LerProof.Tables
