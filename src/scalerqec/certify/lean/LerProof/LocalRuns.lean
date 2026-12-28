import LerProof.LocalFit
/-! # Prices of runs, read off the local tables -/
namespace LerProof.LocalTables
open DecoderProof
open Tables (fits)
variable {C : LocalTables} {near far : C.Ref}

/-- The price of all runs from `a` to `c`. -/
noncomputable def K (C : LocalTables) (a c : Nat) : Rat := (lane C.kr (C.site c).run a : Rat) / 2 ^ C.base.shape.t

theorem K_nonneg (a c : Nat) : 0 ≤ C.K a c := by
  rw [K, Rat.div_def]
  exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.2 (Rat.pow_pos (by decide))))

theorem price_nonneg (i : Nat) : 0 ≤ C.base.price i := by
  rw [Tables.price, Rat.div_def]
  exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.2 (Rat.pow_pos (by decide))))

/-- No run has a price above two. -/
theorem run_le (h : C.Sites near far) {b : Nat} (hb : b ≤ C.n + 1) (a : Nat) :
    lane C.kr (C.site b).run a ≤ 2 ^ (C.base.shape.t + 1) := by
  have hs := sizes_sound h.sizes
  have hk := hs.kr_ge
  obtain ⟨r, arms, inner, rim, rfl, ok⟩ := h.parts hb
  have fit := (armsOk_split ok.arms).2.2.2.2.1
  rw [← r.site_eq, hs.Hr] at fit
  obtain ⟨lt, le⟩ := Tables.fits_sound (by omega) (Nat.le_refl _) fit
  have top := lane_fill (Nat.two_pow_pred_lt_two_pow (w := C.kr) (by omega)) (C.n + 2)
  rcases Nat.lt_or_ge a (C.n + 2) with ha | ha
  · refine Nat.le_trans (le a ha) (Nat.le_of_eq ?_)
    rw [lane_shiftRight_part (Nat.sub_le _ _) fun j => ?_, top, if_pos ha, Nat.shiftRight_eq_div_pow,
      Nat.pow_div (by omega) Nat.zero_lt_two]
    · congr 1; omega
    · rw [top]; split
      · exact Nat.mod_eq_zero_of_dvd (Nat.pow_dvd_pow 2 (by omega))
      · exact Nat.zero_mod _
  · rw [lane_eq_zero lt ha]; exact Nat.zero_le _

/-- What the runs contribute that end with the arm `A`, in lane `j`. -/
private noncomputable def share (C : LocalTables) (j i a : Nat) : Nat :=
  if a = C.n then 0 else (C.base.link i).q * lane C.kr (C.site a).run j

private theorem share_le (h : C.Sites near far) {i a : Nat} (hi : i < C.base.shape.m) (ha : a ≤ C.n + 1) (j : Nat) :
    share C j i a ≤ 2 ^ (2 * C.base.shape.t + 2) := by
  have link := Tables.links_sound (Tables.sizes_sound h.base) h.links i hi
  unfold share
  split
  · exact Nat.zero_le _
  · refine Nat.le_trans (Nat.mul_le_mul link.q_le (run_le h ha j)) ?_
    rw [← Nat.pow_add]; exact Nat.pow_le_pow_right Nat.zero_lt_two (by omega)

/-- Lanes of `runSum`. -/
private theorem lane_runSum (h : C.Sites near far) {r : C.Ref} {arms : List C.Arm}
    (arm : ∀ A ∈ arms, C.ArmFacts near far r A)
    (room : (arms.length + 1) * 2 ^ (2 * C.base.shape.t + 2) < 2 ^ (C.kr - 1)) (j : Nat) :
    lane C.kr (runSum C far r arms) j ≤ (arms.length + 1) * 2 ^ (2 * C.base.shape.t + 2) ∧
      (lane C.kr (runSum C far r arms) j : Rat) = ((if j = r.a then 2 ^ (2 * C.base.shape.t) else 0 : Nat) : Rat) +
        rsum arms fun A => (share C j A.i A.to.a : Rat) := by
  have hk := (sizes_sound h.sizes).kr_ge
  have half := Nat.two_pow_pred_lt_two_pow (w := C.kr) (by omega)
  induction arms generalizing j with
  | nil =>
    have lt : 2 ^ (2 * C.base.shape.t) < 2 ^ C.kr := by
      refine Nat.lt_of_le_of_lt (Nat.le_trans (Nat.pow_le_pow_right Nat.zero_lt_two (Nat.le_add_right _ 2)) ?_) half
      simpa using Nat.le_of_lt room
    have single : lane C.kr (runSum C far r []) j = if j = r.a then 2 ^ (2 * C.base.shape.t) else 0 := lane_single lt r.a j
    rw [single, rsum_nil, Rat.add_zero]
    refine ⟨?_, rfl⟩
    split
    · simpa using Nat.pow_le_pow_right Nat.zero_lt_two (Nat.le_add_right _ 2)
    · exact Nat.zero_le _
  | cons A arms ih =>
    rw [List.forall_mem_cons] at arm
    rw [List.length_cons, Nat.succ_mul] at room ⊢
    have ih := ih arm.2 (Nat.lt_of_le_of_lt (Nat.le_add_right _ _) room)
    have le := share_le h arm.1.lt (arm.1.to_le h)
    have cons : runSum C far r (A :: arms) = runSum C far r arms +
        if A.to.a = C.n then 0 else (C.base.link A.i).q * (C.site A.to.a).run := by
      simp only [runSum, Bool.cond_eq_ite, Nat.beq_eq, h.far_eq, Nat.add_eq, Nat.mul_eq, A.link_eq, A.to.site_eq]
      split <;> rfl
    have one (j : Nat) : lane C.kr (if A.to.a = C.n then 0 else (C.base.link A.i).q * (C.site A.to.a).run) j =
        share C j A.i A.to.a := by
      unfold share
      split
      · simp [lane]
      · rename_i far
        refine lane_mul (fun j => ?_) j
        have := le j
        rw [share, if_neg far] at this
        omega
    rw [cons, lane_add fun j => by rw [one]; have := (ih j).1; have := le j; omega, one, rsum_cons, Rat.natCast_add,
      (ih j).2]
    refine ⟨Nat.add_le_add (ih j).1 (le j), ?_⟩
    rw [Rat.add_assoc, Rat.add_comm (rsum arms _)]

/-- Each lane of the comparison in `armsOk`. -/
private theorem runSum_le (h : C.Sites near far) {b : Nat} (hb : b ≤ C.n) :
    ∃ arms r, r.a = b ∧ C.ArmsFacts near far r arms ∧ ∀ j < C.n + 2,
      ((if j = b then 2 ^ (2 * C.base.shape.t) else 0 : Nat) : Rat) + rsum arms (fun A => (share C j A.i A.to.a : Rat)) ≤
        (2 ^ C.base.shape.t * lane C.kr (C.site b).run j : Nat) := by
  obtain ⟨r, arms, inner, rim, rfl, ok⟩ := h.parts (Nat.le_succ_of_le hb)
  have hs := sizes_sound h.sizes
  have hk := hs.kr_ge
  have facts := arms_sound h ok.arms
  obtain ⟨-, -, room, -, -, le, -⟩ := armsOk_split ok.arms
  rw [h.near_eq, if_neg (by omega), hs.Hr, ← r.site_eq] at le
  refine ⟨arms, r, rfl, facts, fun j hj => ?_⟩
  have le := lanesLe_sound (by omega) le.2 j hj
  rw [Nat.shiftLeft_eq, Nat.mul_comm, lane_mul fun j => ?_] at le
  · rw [← (lane_runSum h facts.arm room j).2]; exact Rat.natCast_le_natCast.2 le
  · refine Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ (run_le h (Nat.le_succ_of_le hb) j)) ?_
    have : 2 ^ (2 * C.base.shape.t + 2) < 2 ^ (C.kr - 1) :=
      Nat.lt_of_le_of_lt (Nat.le_mul_of_pos_left _ (Nat.succ_pos _)) room
    have := (Nat.pow_lt_pow_iff_right (Nat.lt_succ_self 1)).1 this
    rw [← Nat.pow_add]; exact Nat.pow_lt_pow_right (by omega) (by omega)

private theorem scale_pos : (0 : Rat) < 2 ^ C.base.shape.t := Rat.pow_pos (by decide)

theorem one_le_div {p x : Rat} (hp : 0 < p) (h : p ≤ x) : 1 ≤ x / p := by
  have e : p * (x * p⁻¹) = x := by rw [Rat.mul_comm x, ← Rat.mul_assoc, Rat.mul_inv_cancel p (Rat.ne_of_gt hp), Rat.one_mul]
  refine Rat.le_of_mul_le_mul_left ?_ hp
  rw [Rat.div_def, e, Rat.mul_one]; exact h

/-- The empty run. -/
theorem K_self (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) : 1 ≤ C.K a a := by
  have pos := scale_pos (C := C)
  suffices le : 2 ^ C.base.shape.t ≤ lane C.kr (C.site a).run a by
    have le := Rat.natCast_le_natCast.2 le
    rw [Rat.natCast_pow] at le
    exact one_le_div pos le
  by_cases near : a = C.n + 1
  · have hs := sizes_sound h.sizes
    have hk := hs.kr_ge
    obtain ⟨r, arms, inner, rim, hr, ok⟩ := h.parts ha
    have run := (armsOk_split ok.arms).2.2.2.2.2.1
    rw [if_pos (hr.trans (near.trans h.near_eq.symm)), ← r.site_eq, hr] at run
    rw [run, lane_single (Nat.pow_lt_pow_right (by omega) (by omega)), if_pos rfl]
    exact Nat.le_refl _
  · obtain ⟨arms, r, rfl, -, le⟩ := runSum_le h (b := a) (by omega)
    have le := le r.a (by omega)
    rw [if_pos rfl] at le
    have sum : 0 ≤ rsum arms (fun A => (share C r.a A.i A.to.a : Rat)) := rsum_nonneg fun _ _ => Rat.natCast_nonneg
    have le : ((2 ^ (2 * C.base.shape.t) : Nat) : Rat) ≤ (2 ^ C.base.shape.t * lane C.kr (C.site r.a).run r.a : Nat) := by
      grind
    have le := Rat.natCast_le_natCast.1 le
    rw [Nat.two_mul, Nat.pow_add] at le
    exact Nat.le_of_mul_le_mul_left le (Nat.two_pow_pos _)

/-- A sum over distinct keys is covered by a sum over a list in which every key has an entry. -/
theorem rsum_cover {α : Type} {l : List Nat} {m : List α} (key : α → Nat) {f : Nat → Rat} {g : α → Rat} (hl : l.Nodup)
    (hm : ∀ a ∈ l, ∃ r ∈ m, key r = a ∧ f a ≤ g r) (hg : ∀ r ∈ m, 0 ≤ g r) : rsum l f ≤ rsum m g := by
  induction l generalizing m with
  | nil => exact rsum_nonneg hg
  | cons a l ih =>
    rw [List.nodup_cons] at hl
    rw [List.forall_mem_cons] at hm
    obtain ⟨⟨r, hr, e, le⟩, hm⟩ := hm
    obtain ⟨s, t, rfl⟩ := List.append_of_mem hr
    have := ih hl.2 (m := s ++ t) (fun b hb => by
      obtain ⟨r', hr', e', le'⟩ := hm b hb
      refine ⟨r', ?_, e', le'⟩
      have : r' ≠ r := fun x => hl.1 (by rw [← e, ← x, e']; exact hb)
      simpa [this] using hr') fun r hr => hg r (by simp at hr ⊢; exact hr.imp_right .inr)
    rw [rsum_append] at this
    rw [rsum_cons, rsum_append, rsum_cons]
    grind

/-- Different ways to enter a node follow different edges. -/
theorem _root_.LerProof.Net.into_nodup {N : Net} (hN : N.Ok) (c : Nat) : ((N.into c).map Prod.fst).Nodup := by
  rw [List.Nodup, List.pairwise_map, Net.into, List.pairwise_flatMap]
  refine ⟨fun i hi => ?_, List.nodup_range.imp fun {i j} hij => by grind⟩
  have := hN.loopless i (List.mem_range.1 hi)
  split <;> split <;> simp
  omega

theorem _root_.LerProof.Net.mem_into {N : Net} {c : Nat} {d : Nat × Nat} : d ∈ N.into c ↔ N.Uses ⟨d.1, d.2, c⟩ := by
  obtain ⟨i, b⟩ := d
  simp only [Net.into, Net.Uses, List.mem_flatMap, List.mem_range, List.mem_append, List.mem_ite_nil_right,
    List.mem_singleton, Prod.mk.injEq]
  grind

/-- One more fault at the end of a run. -/
theorem K_ge (h : C.Sites near far) {a c : Nat} (ha : a ≤ C.n + 1) (hc : c ≤ C.n) :
    rsum (C.net.into c) (fun d => C.base.price d.1 * C.K a d.2) ≤ C.K a c := by
  have pos := scale_pos (C := C)
  obtain ⟨arms, r, rfl, facts, le⟩ := runSum_le h hc
  have le := le a (by omega)
  refine Rat.le_of_mul_le_mul_left ?_ (Rat.mul_pos pos pos)
  -- The other end of an edge at `r`.
  let other (i : Nat) : Nat := Tables.other (C.base.link i) r.a
  have ends {i b : Nat} (hi : i < C.base.shape.m) (e : (C.base.link i).u = r.a ∧ (C.base.link i).v = b ∨
      (C.base.link i).v = r.a ∧ (C.base.link i).u = b) : other i = b := by
    have := (Tables.links_sound (Tables.sizes_sound h.base) h.links i hi).ends
    simp only [other, Tables.other, Bool.cond_eq_ite, Nat.beq_eq]; grind
  have term : ∀ d ∈ C.net.into r.a, 2 ^ C.base.shape.t * 2 ^ C.base.shape.t * (C.base.price d.1 * C.K a d.2) =
      (share C a d.1 (other d.1) : Rat) := by
    intro d hd
    have uses := Net.mem_into.1 hd
    have e : other d.1 = d.2 := ends uses.1 (uses.2.1.symm.imp (fun e => ⟨e.2, e.1⟩) (fun e => ⟨e.2, e.1⟩))
    have far : d.2 ≠ C.n := uses.2.2.1
    rw [e, share, if_neg far, Tables.price, K, Rat.natCast_mul]
    grind
  calc
    _ = rsum ((C.net.into r.a).map Prod.fst) fun i => (share C a i (other i) : Rat) := by
      rw [← rsum_mul, rsum_map]; exact rsum_congr term
    _ ≤ rsum arms fun A => (share C a A.i A.to.a : Rat) := by
      refine rsum_cover (·.i) (Net.into_nodup (net_ok h) _) (fun i hi => ?_) fun _ _ => Rat.natCast_nonneg
      obtain ⟨d, hd, rfl⟩ := List.mem_map.1 hi
      obtain ⟨A, hA, hi, -⟩ := (facts.dart h (Net.mem_into.1 hd)).1 rfl
      have hi : A.i = d.1 := hi
      refine ⟨A, hA, hi, ?_⟩
      have arm := facts.arm A hA
      rw [← hi, ends arm.lt arm.ends]; exact Rat.le_refl
    _ ≤ (2 ^ C.base.shape.t * lane C.kr (C.site r.a).run a : Nat) := by
      have : (0 : Rat) ≤ ((if a = r.a then 2 ^ (2 * C.base.shape.t) else 0 : Nat) : Rat) := Rat.natCast_nonneg
      grind
    _ = 2 ^ C.base.shape.t * 2 ^ C.base.shape.t * C.K a r.a := by
      simp only [K, Rat.natCast_mul, Rat.natCast_pow, Rat.natCast_ofNat]; grind

end LerProof.LocalTables
