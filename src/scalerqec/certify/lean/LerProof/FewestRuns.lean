import LerProof.FewestRules
import LerProof.LocalPot
/-!
# Soundness of the tables of the search for the fewest faults: prices of walks

The rows of a node bound the prices of all walks from it, by their first fault.  The search adds faults at the end of a
walk; both ways to sum give the same.
-/
namespace LerProof.FewestTables
open DecoderProof
open Net (edges)
open Tables (cut)
variable {C : FewestTables} {near far : C.Ref}

/-! ## Sums of lanes -/

/-- Lanes of a sum, when no lane overflows. -/
theorem lane_fold {α : Type} {k : Nat} (f : α → Nat) (c : α → Nat) {z B : Nat} (hz : ∀ j, lane k z j ≤ B) {l : List α}
    (hc : ∀ a ∈ l, ∀ j, lane k (f a) j ≤ c a) (room : B + (l.map c).sum < 2 ^ k) (j : Nat) :
    lane k (l.foldr (fun a s => Nat.add s (f a)) z) j ≤ B + (l.map c).sum ∧
      (lane k (l.foldr (fun a s => Nat.add s (f a)) z) j : Rat) = lane k z j + rsum l fun a => (lane k (f a) j : Rat) := by
  induction l generalizing j with
  | nil => exact ⟨hz j, by simp [Rat.add_zero]⟩
  | cons a l ih =>
    rw [List.forall_mem_cons] at hc
    rw [List.map_cons, List.sum_cons] at room ⊢
    have ih := ih hc.2 (by omega)
    have add := lane_add (k := k) (x := l.foldr (fun a s => Nat.add s (f a)) z) (y := f a)
      (fun j => by have := (ih j).1; have := hc.1 j; omega) j
    rw [List.foldr_cons]
    change lane k (_ + f a) j ≤ _ ∧ (lane k (_ + f a) j : Rat) = _
    rw [add, rsum_cons, Rat.natCast_add, (ih j).2]
    exact ⟨by have := (ih j).1; have := hc.1 j; omega, by grind⟩

/-- Lanes of a sum of numbers with the same index. -/
theorem lane_rec {k c : Nat} (f : Nat → Nat) {n : Nat} (hc : ∀ i < n, ∀ j, lane k (f i) j ≤ c) (room : n * c < 2 ^ k)
    (j : Nat) : lane k (Nat.rec (motive := fun _ => Nat) 0 (fun i s => Nat.add s (f i)) n) j ≤ n * c ∧
      (lane k (Nat.rec (motive := fun _ => Nat) 0 (fun i s => Nat.add s (f i)) n) j : Rat) =
        rsum (List.range n) fun i => (lane k (f i) j : Rat) := by
  induction n generalizing j with
  | zero => exact ⟨by change lane k 0 j ≤ _; simp [lane], by change (lane k 0 j : Rat) = _; simp [lane]⟩
  | succ n ih =>
    rw [Nat.succ_mul] at room ⊢
    have ih := ih (fun i hi => hc i (by omega)) (by omega)
    have add := lane_add (k := k) (x := Nat.rec (motive := fun _ => Nat) 0 (fun i s => Nat.add s (f i)) n) (y := f n)
      (fun j => by have := (ih j).1; have := hc n (by omega) j; omega) j
    change lane k (_ + f n) j ≤ _ ∧ (lane k (_ + f n) j : Rat) = _
    rw [add, List.range_succ, rsum_append, rsum_cons, rsum_nil, Rat.natCast_add, (ih j).2]
    exact ⟨by have := (ih j).1; have := hc n (by omega) j; omega, by grind⟩

/-- A sum is covered by a sum over another list, in which every entry has a partner with the same key. -/
theorem rsum_match {α β : Type} {l : List β} {m : List α} (key : α → Nat) (key' : β → Nat) {f : β → Rat} {g : α → Rat}
    (hl : (l.map key').Nodup) (hm : ∀ a ∈ l, ∃ r ∈ m, key r = key' a ∧ f a ≤ g r) (hg : ∀ r ∈ m, 0 ≤ g r) :
    rsum l f ≤ rsum m g := by
  induction l generalizing m with
  | nil => exact rsum_nonneg hg
  | cons a l ih =>
    rw [List.map_cons, List.nodup_cons] at hl
    rw [List.forall_mem_cons] at hm
    obtain ⟨⟨r, hr, e, le⟩, hm⟩ := hm
    obtain ⟨s, t, rfl⟩ := List.append_of_mem hr
    have := ih hl.2 (m := s ++ t) (fun b hb => by
      obtain ⟨r', hr', e', le'⟩ := hm b hb
      refine ⟨r', ?_, e', le'⟩
      have : r' ≠ r := fun x => hl.1 (by rw [← e, ← x, e']; exact List.mem_map.2 ⟨b, hb, rfl⟩)
      simpa [this] using hr') fun r hr => hg r (by simp at hr ⊢; exact hr.imp_right .inr)
    rw [rsum_append] at this
    rw [rsum_cons, rsum_append, rsum_cons]
    grind

/-! ## Walks, by their last and by their first fault -/

/-- The price of all walks from `a` to `c` with `k` faults. -/
noncomputable def through (N : Net) (q : Nat → Rat) (a : Nat) : Nat → Nat → Rat
  | 0, c => if a = c then 1 else 0
  | k + 1, c => rsum (N.into c) fun d => q d.1 * through N q a k d.2

theorem through_nonneg {N : Net} {q : Nat → Rat} (hq : ∀ i, 0 ≤ q i) (a k c : Nat) : 0 ≤ through N q a k c := by
  induction k generalizing c with
  | zero => simp only [through]; split <;> decide
  | succ k ih => exact rsum_nonneg fun d _ => Rat.mul_nonneg (hq _) (ih _)

private theorem rsum_ite {α : Type} (A : Prop) [Decidable A] (a : α) (f : α → Rat) :
    rsum (if A then [a] else []) f = if A then f a else 0 := by
  split <;> simp [Rat.add_zero]

theorem through_first {N : Net} {q : Nat → Rat} (a k c : Nat) :
    through N q a (k + 1) c = rsum (N.darts a) fun d => q d.1 * through N q d.2 k c := by
  induction k generalizing c with
  | zero =>
    simp only [through, Net.into, Net.darts, rsum_flatMap, rsum_append, rsum_ite]
    refine rsum_congr fun i _ => ?_
    by_cases h₁ : a = N.u i <;> by_cases h₂ : a = N.v i <;> by_cases h₃ : N.u i = c <;> by_cases h₄ : N.v i = c <;>
      grind
  | succ k ih =>
    calc
      through N q a (k + 2) c = rsum (N.into c) fun d => q d.1 * rsum (N.darts a) fun e => q e.1 * through N q e.2 k d.2 := by
        rw [through]; exact rsum_congr fun d _ => by rw [ih]
      _ = rsum (N.into c) fun d => rsum (N.darts a) fun e => q d.1 * (q e.1 * through N q e.2 k d.2) := by
        simp only [rsum_mul]
      _ = rsum (N.darts a) fun e => rsum (N.into c) fun d => q d.1 * (q e.1 * through N q e.2 k d.2) := rsum_comm ..
      _ = rsum (N.darts a) fun e => q e.1 * through N q e.2 (k + 1) c := by
        refine rsum_congr fun e _ => ?_
        rw [through, ← rsum_mul]
        exact rsum_congr fun d _ => by grind

/-- Different ways to leave a node follow different edges. -/
theorem _root_.LerProof.Net.darts_nodup {N : Net} (hN : N.Ok) (a : Nat) : ((N.darts a).map Prod.fst).Nodup := by
  rw [List.Nodup, List.pairwise_map, Net.darts, List.pairwise_flatMap]
  refine ⟨fun i hi => ?_, List.nodup_range.imp fun {i j} hij => by grind⟩
  have := hN.loopless i (List.mem_range.1 hi)
  split <;> split <;> simp
  omega

/-! ## Rows -/

/-- The prices of all walks from `a` with `k` faults, one lane for each end. -/
noncomputable def rowOf (C : FewestTables) (a k : Nat) : Nat :=
  if k = 0 then 2 ^ C.t <<< (C.kr * a) else pick (C.spot a).walk (k - 1)

theorem level_eq (r : C.Ref) (k : Nat) : level C r k = C.rowOf r.a k := by
  simp only [level, sel_rec, Nat.beq_eq, ← r.spot_eq]; rfl

theorem upTo_sound {p : Nat → Bool} {K : Nat} (h : upTo p K = true) : ∀ k < K, p k = true := by
  induction K with
  | zero => intro k hk; omega
  | succ K ih =>
    have h : @Bool.rec (fun _ => Bool) false (upTo p K) (p K) = true := h
    rw [and_rec, Bool.and_eq_true] at h
    intro k hk
    rcases Nat.lt_succ_iff_lt_or_eq.1 hk with hk | rfl
    · exact ih h.2 k hk
    · exact h.1

/-- What `walksOk` says. -/
structure WalkFacts (C : FewestTables) (a : Nat) (arms : List C.Arm) : Prop where
  room : (arms.length + 1) * 2 ^ (2 * C.t + 2) < 2 ^ (C.kr - 1)
  small : ∀ k < C.K, ∀ j, lane C.kr (C.rowOf a (k + 1)) j ≤ 2 ^ (C.t + 1)
  step : ∀ k < C.K, ∀ c < C.n + 2, lane C.kr (arms.foldr (fun A s => Nat.add s
    (if A.to.a = C.n + 1 then 0 else (C.base.link A.i).q * C.rowOf A.to.a k)) 0) c ≤ lane C.kr (C.rowOf a (k + 1) <<< C.t) c

theorem walk_facts (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) (hf : a ≠ C.n) :
    C.WalkFacts a (h.data a).arms := by
  have hs := sizes_sound h.sizes
  have kr := hs.kr_ge
  have ok := (h.parts ha).groups (by rw [h.data_eq ha, h.far_eq]; exact hf)
  simp only [groupsOk, and_rec, Bool.and_eq_true] at ok
  have ok := ok.1
  simp only [walksOk, and_rec, Bool.and_eq_true, Nat.blt_eq, count_eq] at ok
  obtain ⟨room, ok⟩ := ok
  have ok := fun k hk => upTo_sound ok k hk
  simp only [Bool.and_eq_true] at ok
  refine ⟨room, fun k hk j => ?_, fun k hk c hc => ?_⟩
  · have fit := (ok k hk).1
    rw [fitsOk_eq, level_eq, h.data_eq ha, hs.Hr] at fit
    obtain ⟨lt, le⟩ := Tables.fits_sound (by omega) (Nat.le_refl _) fit
    have top := lane_fill (Nat.two_pow_pred_lt_two_pow (w := C.kr) (by omega)) (C.n + 2)
    rcases Nat.lt_or_ge j (C.n + 2) with hj | hj
    · refine Nat.le_trans (le j hj) (Nat.le_of_eq ?_)
      change lane C.kr (fill C.kr (2 ^ (C.kr - 1)) (C.n + 2) >>> (C.kr - (C.t + 2))) j = _
      rw [lane_shiftRight_part (Nat.sub_le _ _) fun j => ?_, top, if_pos hj, Nat.shiftRight_eq_div_pow,
        Nat.pow_div (by omega) Nat.zero_lt_two]
      · congr 1; omega
      · rw [top]; split
        · exact Nat.mod_eq_zero_of_dvd (Nat.pow_dvd_pow 2 (by omega))
        · exact Nat.zero_mod _
    · exact Nat.le_trans (Nat.le_of_eq (lane_eq_zero lt hj)) (Nat.zero_le _)
  · have le := (ok k hk).2
    rw [lanesOk_eq, hs.Hr, level_eq, h.data_eq ha] at le
    have le := lanesLe_sound (by omega) le c hc
    have e : stepSum C near (h.data a).arms k = (h.data a).arms.foldr (fun A s => Nat.add s
        (if A.to.a = C.n + 1 then 0 else (C.base.link A.i).q * C.rowOf A.to.a k)) 0 := by
      rw [stepSum, list_rec]
      congr 1; funext A s
      simp only [sel_rec, Nat.beq_eq, level_eq, h.near_eq, ← A.link_eq]
      split <;> rfl
    rw [e] at le; exact le

/-- No row has a large entry. -/
theorem row_le (h : C.Sites near far) {a k : Nat} (ha : a ≤ C.n + 1) (hk : k ≤ C.K) (j : Nat) :
    lane C.kr (C.rowOf a k) j ≤ 2 ^ (C.t + 1) := by
  have kr := (sizes_sound h.sizes).kr_ge
  cases k with
  | zero =>
    have := lane_single (k := C.kr) (Nat.pow_lt_pow_right (by omega) (by omega : C.t < C.kr)) a j
    rw [rowOf, if_pos rfl, this]
    split
    · exact Nat.pow_le_pow_right Nat.two_pos (by omega)
    · exact Nat.zero_le _
  | succ k =>
    by_cases hf : a = C.n
    · have e := (h.parts ha).far_y ((h.data_eq ha).trans (hf.trans h.far_eq.symm))
      have e : (C.spot a).walk = [] := by rw [← h.spot_eq ha]; exact e.2
      have e : C.rowOf a (k + 1) = 0 := by rw [rowOf, if_neg (by omega), e]; rfl
      rw [e]; simp [lane]
    · exact (walk_facts h ha hf).small k (by omega) j

theorem scale_pos : (0 : Rat) < 2 ^ C.t := Rat.pow_pos (by decide)

theorem price_nonneg (i : Nat) : 0 ≤ C.base.price i := by
  rw [Tables.price, Rat.div_def]
  exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.2 (Rat.pow_pos (by decide))))

theorem price_eq (i : Nat) : 2 ^ C.t * C.base.price i = ((C.base.link i).q : Rat) := by
  have := Rat.ne_of_gt (scale_pos (C := C))
  rw [Tables.price]; grind

/-- **The rows bound the prices of walks.** -/
theorem row_ge (h : C.Sites near far) {k a c : Nat} (hk : k ≤ C.K) (ha : a ≤ C.n + 1) (hc : c ≤ C.n + 1) :
    2 ^ C.t * through C.net C.base.price a k c ≤ (lane C.kr (C.rowOf a k) c : Rat) := by
  have hs := sizes_sound h.sizes
  have kr := hs.kr_ge
  have pos := scale_pos (C := C)
  induction k generalizing a with
  | zero =>
    rw [rowOf, if_pos rfl, lane_single (Nat.pow_lt_pow_right (by omega) (by omega : C.t < C.kr)), through]
    by_cases e : a = c
    · rw [if_pos e, if_pos e.symm, Rat.mul_one, Rat.natCast_pow]; exact Rat.le_refl
    · rw [if_neg e, if_neg (Ne.symm e), Rat.mul_zero]; exact Rat.le_refl
  | succ k ih =>
    by_cases hf : a = C.n
    · have none : C.net.darts a = [] := List.eq_nil_iff_forall_not_mem.2 fun d hd => (Net.mem_darts.1 hd).2.2.1 hf
      rw [through_first, none, rsum_nil, Rat.mul_zero]; exact Rat.natCast_nonneg
    have facts := walk_facts h ha hf
    have arms := arms_facts h ha
    have le := facts.step k (by omega) c (by omega)
    have links (i : Nat) (hi : i < C.base.shape.m) := (Tables.links_sound (Tables.sizes_sound h.base) h.links i hi).q_le
    have to_le {A : C.Arm} (hA : A ∈ (h.data a).arms) : A.to.a ≤ C.n + 1 := (arms.arm A hA).to_le h
    have half : 2 ^ (C.kr - 1) < 2 ^ C.kr := Nat.pow_lt_pow_right (by omega) (by omega)
    have double : 2 ^ C.t * 2 ^ (C.t + 1) ≤ 2 ^ (2 * C.t + 2) := by
      rw [← Nat.pow_add]; exact Nat.pow_le_pow_right Nat.two_pos (by omega)
    -- Each lane of a term.
    let f (A : C.Arm) : Nat := if A.to.a = C.n + 1 then 0 else (C.base.link A.i).q * C.rowOf A.to.a k
    have prod {A : C.Arm} (hA : A ∈ (h.data a).arms) (j : Nat) :
        (C.base.link A.i).q * lane C.kr (C.rowOf A.to.a k) j ≤ 2 ^ (2 * C.t + 2) :=
      Nat.le_trans (Nat.mul_le_mul (links A.i (arms.arm A hA).lt) (row_le h (to_le hA) (by omega) j)) double
    have big : 2 ^ (2 * C.t + 2) < 2 ^ (C.kr - 1) :=
      Nat.lt_of_le_of_lt (Nat.le_mul_of_pos_left _ (Nat.succ_pos _)) facts.room
    have term {A : C.Arm} (hA : A ∈ (h.data a).arms) (j : Nat) :
        lane C.kr (f A) j = if A.to.a = C.n + 1 then 0 else (C.base.link A.i).q * lane C.kr (C.rowOf A.to.a k) j := by
      simp only [f]; split
      · simp [lane]
      · exact lane_mul (fun j => by have := prod hA j; omega) j
    have total : ((h.data a).arms.map fun _ => 2 ^ (2 * C.t + 2)).sum = (h.data a).arms.length * 2 ^ (2 * C.t + 2) := by
      rw [List.map_const', List.sum_replicate_nat]
    have sum := (lane_fold (k := C.kr) f (fun _ => 2 ^ (2 * C.t + 2)) (z := 0) (B := 0) (by simp [lane])
      (l := (h.data a).arms) (fun A hA j => by
        rw [term hA]; split
        · exact Nat.zero_le _
        · exact prod hA j)
      (by rw [total]; have := facts.room; rw [Nat.succ_mul] at this; omega) c).2
    have fits (j : Nat) : 2 ^ C.t * lane C.kr (C.rowOf a (k + 1)) j < 2 ^ C.kr :=
      Nat.lt_of_le_of_lt (Nat.le_trans (Nat.mul_le_mul_left _ (facts.small k (by omega) j)) double) (by omega)
    rw [Nat.shiftLeft_eq, Nat.mul_comm (C.rowOf a (k + 1)), lane_mul fits] at le
    refine Rat.le_of_mul_le_mul_left ?_ pos
    calc
      _ = rsum (C.net.darts a) fun d => ((C.base.link d.1).q : Rat) * (2 ^ C.t * through C.net C.base.price d.2 k c) := by
        rw [through_first, ← rsum_mul, ← rsum_mul]
        exact rsum_congr fun d _ => by rw [← price_eq]; grind
      _ ≤ rsum (h.data a).arms fun A => (lane C.kr (f A) c : Rat) := by
        refine rsum_match (·.i) Prod.fst (Net.darts_nodup (net_ok h) a) (fun d hd => ?_) fun _ _ => Rat.natCast_nonneg
        have hu := Net.mem_darts.1 hd
        obtain ⟨A, hA, hi, to⟩ := (arms.dart h hu).2 rfl
        have to : A.to.a = d.2 := to
        have hi : A.i = d.1 := hi
        have ne : ¬A.to.a = C.n + 1 := by rw [to]; exact hu.2.2.2
        refine ⟨A, hA, hi, ?_⟩
        rw [term hA, if_neg ne, Rat.natCast_mul, hi, to]
        exact Rat.mul_le_mul_of_nonneg_left (ih (by omega) (to ▸ to_le hA)) Rat.natCast_nonneg
      _ ≤ (2 ^ C.t * lane C.kr (C.rowOf a (k + 1)) c : Nat) := by
        have zero : lane C.kr 0 c = 0 := by simp [lane]
        rw [zero] at sum
        have := Rat.natCast_le_natCast.2 le
        have e : rsum (h.data a).arms (fun A => (lane C.kr (f A) c : Rat)) = _ := (Rat.zero_add _).symm.trans sum.symm
        rw [e]; exact this
      _ = _ := by rw [Rat.natCast_mul, Rat.natCast_pow]; rfl

end LerProof.FewestTables
