import LerProof.FewestPot
/-!
# Soundness of the tables of the search for the fewest faults: the price of what follows a gap

One fault follows, or a piece of a longer run.  With this the tables satisfy all local inequalities, and the potential at the
near side bounds the probability of a bad pattern.
-/
namespace LerProof.FewestTables
open DecoderProof
open Net (edges)
open Tables (cut)
variable {C : FewestTables} {near far : C.Ref}

/-- A term for one fault, and for the pieces of longer runs that end at `r`. -/
noncomputable def armPart (C : FewestTables) (a : Nat) (p : C.Arm × Option Slot) : Nat :=
  match p.2 with
  | none => 0
  | some s => (C.base.link p.1.i).q * (((C.spot p.1.to.a).x.at s) >>> (C.k * C.saves a p.1.to.a))

/-- Prices of all walks from `a` with two up to `K` faults. -/
noncomputable def manyOf (C : FewestTables) (a : Nat) : Nat :=
  Nat.rec (motive := fun _ => Nat) 0 (fun k s => Nat.add s (C.rowOf a (k + 2))) (C.K - 1)

noncomputable def longPart (C : FewestTables) (a : Nat) (r : C.Ref) : Nat :=
  (lane C.kr (C.manyOf a) r.a * (C.spot r.a).x.a0 + lane C.kr (C.rowOf a C.K) r.a * (C.spot r.a).y.a0) >>>
    (C.k * C.saves a r.a)

theorem armSum_eq (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) (l : Choices) :
    armSum C (h.data a).r (h.data a).arms l =
      (pairs (h.data a).arms l).foldr (fun p s => Nat.add s (C.armPart a p)) 0 := by
  generalize (h.data a).arms = arms
  induction arms generalizing l with
  | nil => cases l <;> rfl
  | cons A arms ih =>
    cases l with
    | nil => rfl
    | drop l => exact ih l
    | take s l =>
      change Nat.add (armSum C (h.data a).r arms l) (armTerm C (h.data a).r A s) = Nat.add _ _
      rw [ih l]
      congr 1
      simp only [armTerm, armPart, gainOf_eq h ha, ← A.link_eq, ← A.to.spot_eq]; rfl

theorem many_eq (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) : many C (h.data a).r = C.manyOf a := by
  simp only [many, manyOf, level_eq, h.data_eq ha]; rfl

theorem longSum_eq (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) :
    longSum C (h.data a).r (h.data a).longs =
      (h.data a).longs.list.foldr (fun r s => Nat.add s (C.longPart a r)) 0 := by
  rw [longSum, Pack.fold_eq]
  congr 1; funext r s
  simp only [longPart, gainOf_eq h ha, many_eq h ha, level_eq, h.data_eq ha, ← r.spot_eq]; rfl

/-- What a longer run costs at its end, and what the checks say about it. -/
structure LongFacts (C : FewestTables) (a : Nat) (longs : List C.Ref) : Prop where
  room : ∀ j, lane C.kr (C.manyOf a) j < 2 ^ C.kr ∧
    (lane C.kr (C.manyOf a) j : Rat) = rsum (List.range (C.K - 1)) fun k => (lane C.kr (C.rowOf a (k + 2)) j : Rat)
  all : ∀ c, c ≠ a → (∀ r ∈ longs, r.a ≠ c) → lane C.kr (C.manyOf a) c = 0
  len : ∀ r ∈ longs, C.topOf a + C.saves a r.a < (C.spot r.a).len

theorem long_facts (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) (hf : a ≠ C.n) :
    C.LongFacts a (h.data a).longs.list := by
  have hs := sizes_sound h.sizes
  have kr := hs.kr_ge
  have half : 2 ^ (C.kr - 1) < 2 ^ C.kr := Nat.pow_lt_pow_right (by omega) (by omega)
  have ok := (h.parts ha).groups (by rw [h.data_eq ha, h.far_eq]; exact hf)
  simp only [groupsOk, and_rec, Bool.and_eq_true] at ok
  have ok := ok.2.2.1
  simp only [longsOk, and_rec, Bool.and_eq_true, Nat.beq_eq, many_eq h ha, Pack.fold_eq, topAt_eq h ha, gainOf_eq h ha] at ok
  obtain ⟨all, len⟩ := ok
  have K := hs.K_ge
  refine ⟨fun j => ?_, fun c hc none => ?_, fun r hr => ?_⟩
  · have most : (C.K - 1) * 2 ^ (C.t + 1) < 2 ^ C.kr :=
      Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ (Nat.sub_le _ _)) (Nat.lt_trans hs.many half)
    exact ⟨lane_lt .., (lane_rec (k := C.kr) (c := 2 ^ (C.t + 1)) (fun k => C.rowOf a (k + 2)) (n := C.K - 1)
      (fun i hi j => row_le h ha (by omega) j) most j).2⟩
  · have all : C.manyOf a &&& lanesAt C (h.data a).r (h.data a).longs = C.manyOf a := Nat.eq_of_beq_eq_true all
    have and := lane_and C.kr (C.manyOf a) (lanesAt C (h.data a).r (h.data a).longs) c
    have zero : lane C.kr (lanesAt C (h.data a).r (h.data a).longs) c = 0 := by
      have single (i : Nat) (hi : i ≠ c) : lane C.kr (Nat.shiftLeft (Nat.sub (Nat.pow 2 C.kr) 1) (Nat.mul C.kr i)) c = 0 := by
        have := lane_single (k := C.kr) (c := 2 ^ C.kr - 1) (by have := Nat.two_pow_pos C.kr; omega) i c
        rw [if_neg (Ne.symm hi)] at this; exact this
      rw [lanesAt, Pack.fold_eq]
      generalize (h.data a).longs.list = l at none
      induction l with
      | nil => exact single _ (by rw [h.data_eq ha]; exact Ne.symm hc)
      | cons r l ih =>
        rw [List.forall_mem_cons] at none
        have := lane_or C.kr (l.foldr (fun r ih => Nat.lor ih (Nat.shiftLeft (Nat.sub (Nat.pow 2 C.kr) 1) (Nat.mul C.kr r.a)))
          (Nat.shiftLeft (Nat.sub (Nat.pow 2 C.kr) 1) (Nat.mul C.kr (h.data a).r.a)))
          (Nat.shiftLeft (Nat.sub (Nat.pow 2 C.kr) 1) (Nat.mul C.kr r.a)) c
        rw [ih none.2, single r.a none.1, Nat.or_zero] at this
        exact this
    rw [all, zero, Nat.and_zero] at and
    exact and
  · have := (fold_zero (fun r : C.Ref => Nat.sub (Nat.succ (Nat.add (C.topOf a) (C.saves a r.a))) r.s.len) 0 _ len).2 r hr
    rw [← r.spot_eq] at this
    change (C.topOf a + C.saves a r.a + 1) - _ = 0 at this
    omega

/-- The weights of the terms. -/
noncomputable def longLoad (C : FewestTables) (a : Nat) (r : C.Ref) : Nat :=
  lane C.kr (C.manyOf a) r.a + lane C.kr (C.rowOf a C.K) r.a

private theorem sum_scale {α : Type} (w : α → Nat) (c : Nat) (l : List α) : (l.map fun a => w a * c).sum = (l.map w).sum * c := by
  induction l with
  | nil => simp
  | cons a l ih => rw [List.map_cons, List.sum_cons, ih, List.map_cons, List.sum_cons, Nat.add_mul]

private theorem fold_sum {α : Type} (w : α → Nat) (z : Nat) (l : List α) :
    l.foldr (fun a s => Nat.add s (w a)) z = z + (l.map w).sum := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.foldr_cons, ih, List.map_cons, List.sum_cons]; change z + _ + w a = _; omega

private theorem le_sum {α : Type} (w : α → Nat) {l : List α} {a : α} (h : a ∈ l) : w a ≤ (l.map w).sum := by
  induction l with
  | nil => cases h
  | cons b l ih =>
    rw [List.map_cons, List.sum_cons]
    rcases List.mem_cons.1 h with rfl | h
    · omega
    · have := ih h; omega

/-- **The potential before a run** covers one fault and the pieces of longer runs. -/
theorem enter_le (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) (hf : a ≠ C.n) {g : Slot} (hg : g.num < (C.spot a).G)
    {b : Nat} (hb : b ≤ C.topOf a) :
    (∀ r ∈ (h.data a).longs.list, lane C.k (C.longPart a r) b =
      lane C.kr (C.manyOf a) r.a * lane C.k (C.spot r.a).x.a0 (b + C.saves a r.a) +
        lane C.kr (C.rowOf a C.K) r.a * lane C.k (C.spot r.a).y.a0 (b + C.saves a r.a)) ∧
    (∀ p ∈ pairs (h.data a).arms ((h.data a).choices.at g), ∀ s, p.2 = some s → lane C.k (C.armPart a p) b =
      (C.base.link p.1.i).q * lane C.k ((C.spot p.1.to.a).x.at s) (b + C.saves a p.1.to.a)) ∧
    rsum (h.data a).longs.list (fun r => (lane C.k (C.longPart a r) b : Rat)) +
      rsum (pairs (h.data a).arms ((h.data a).choices.at g)) (fun p => (lane C.k (C.armPart a p) b : Rat)) ≤
        2 ^ C.t * (lane C.k ((C.spot a).y.at g) b : Rat) := by
  have sizes := sizes_sound h.sizes
  have wide := sizes.wide
  have room := room_facts h ha
  have top_lt := room.top_lt; have len_le := room.len_le
  have half : 2 ^ (C.k - 1) < 2 ^ C.k := Nat.pow_lt_pow_right (by omega) (by omega)
  have facts := group_facts h ha hf hg
  have ok := (h.parts ha).groups (by rw [h.data_eq ha, h.far_eq]; exact hf)
  simp only [groupsOk, and_rec, Bool.and_eq_true] at ok
  have below := below_sound ok.2.2.2.2.2.2 g (by rw [h.spot_eq ha]; exact hg)
  simp only [Bool.and_eq_true] at below
  have enter := below.2.1
  rw [enterOk, longSum_eq h ha, armSum_eq h ha, topAt_eq h ha, h.spot_eq ha] at enter
  -- The weights of all terms together leave room in a lane.
  have loads : loads C (h.data a).r (h.data a).arms (h.data a).longs = ((h.data a).longs.list.map (C.longLoad a)).sum +
      ((pairs (h.data a).arms ((h.data a).choices.at g)).map fun p => (C.base.link p.1.i).q).sum := by
    have e₁ : ((pairs (h.data a).arms ((h.data a).choices.at g)).map fun p => (C.base.link p.1.i).q) =
        (h.data a).arms.map fun A => A.l.q := by
      conv => rhs; rw [← facts.all]
      rw [List.map_map]; exact List.map_congr_left fun p _ => by rw [p.1.link_eq]; rfl
    have e₂ : (fun (r : C.Ref) (s : Nat) => Nat.add s (Nat.add (cut C.kr (many C (h.data a).r) r.a)
        (cut C.kr (level C (h.data a).r C.K) r.a))) = fun r s => Nat.add s (C.longLoad a r) := by
      funext r s; rw [many_eq h ha, level_eq, h.data_eq ha]; rfl
    rw [FewestTables.loads, Pack.fold_eq, list_rec, e₂, fold_sum, fold_sum (fun A : C.Arm => A.l.q), e₁]; omega
  have full := room.loads
  rw [loads, Nat.add_mul] at full
  have goes := facts.goes
  have ends : ∀ p ∈ pairs (h.data a).arms ((h.data a).choices.at g), p.1.to.a ≤ C.n + 1 := fun p hp =>
    ((arms_facts h ha).arm p.1 (facts.all ▸ List.mem_map.2 ⟨p, hp, rfl⟩)).to_le h
  generalize pairs (h.data a).arms ((h.data a).choices.at g) = ps at *
  generalize (h.data a).longs.list = longs at *
  have longs_le {r : C.Ref} (hr : r ∈ longs) : C.longLoad a r * 2 ^ C.cap < 2 ^ (C.k - 1) :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ (le_sum _ hr)) (by omega)
  have arms_le {p : C.Arm × Option Slot} (hp : p ∈ ps) : (C.base.link p.1.i).q * 2 ^ C.cap < 2 ^ (C.k - 1) :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ (le_sum (fun p : C.Arm × Option Slot => (C.base.link p.1.i).q) hp)) (by omega)
  have long {r : C.Ref} (hr : r ∈ longs) (b : Nat) : lane C.k (C.longPart a r) b =
      lane C.kr (C.manyOf a) r.a * lane C.k (C.spot r.a).x.a0 (b + C.saves a r.a) +
        lane C.kr (C.rowOf a C.K) r.a * lane C.k (C.spot r.a).y.a0 (b + C.saves a r.a) := by
    have := longs_le hr
    rw [longLoad, Nat.add_mul] at this
    obtain ⟨sx, sy⟩ := first_shapes h r.a
    have mx (j : Nat) := Nat.mul_le_mul_left (lane C.kr (C.manyOf a) r.a) (sx.le j)
    have my (j : Nat) := Nat.mul_le_mul_left (lane C.kr (C.rowOf a C.K) r.a) (sy.le j)
    have lx := lane_mul (k := C.k) (c := lane C.kr (C.manyOf a) r.a) (x := (C.spot r.a).x.a0) fun j => by have := mx j; omega
    have ly := lane_mul (k := C.k) (c := lane C.kr (C.rowOf a C.K) r.a) (x := (C.spot r.a).y.a0) fun j => by have := my j; omega
    rw [longPart, lane_shiftRight, lane_add fun j => by rw [lx, ly]; have := mx j; have := my j; omega, lx, ly]
  have arm {p : C.Arm × Option Slot} (hp : p ∈ ps) (s : Slot) (e : p.2 = some s) : C.Shape p.1.to.a ((C.spot p.1.to.a).x.at s) ∧
      ∀ b, lane C.k (C.armPart a p) b = (C.base.link p.1.i).q * lane C.k ((C.spot p.1.to.a).x.at s) (b + C.saves a p.1.to.a) := by
    have := arms_le hp
    have sx := x_shape h (ends p hp) (goes p hp s e).1
    refine ⟨sx, fun b => ?_⟩
    have mx (j : Nat) := Nat.mul_le_mul_left (C.base.link p.1.i).q (sx.le j)
    simp only [armPart, e]
    rw [lane_mul (fun j => by rw [lane_shiftRight]; have := mx (j + C.saves a p.1.to.a); omega), lane_shiftRight]
  refine ⟨fun r hr => long hr b, fun p hp s e => (arm hp s e).2 b, ?_⟩
  have few : 2 ^ C.t * 2 ^ C.cap < 2 ^ C.k := by rw [← Nat.pow_add]; exact Nat.pow_lt_pow_right (by omega) (by omega)
  have zero (j : Nat) : lane C.k 0 j = 0 := by simp [lane]
  have T₁ := lane_fold (k := C.k) (C.longPart a) (fun r => C.longLoad a r * 2 ^ C.cap) (z := 0) (B := 0) (by simp [lane])
    (l := longs) (fun r hr j => by
      show _ ≤ C.longLoad a r * 2 ^ C.cap
      rw [long hr, longLoad, Nat.add_mul]
      obtain ⟨sx, sy⟩ := first_shapes h r.a
      exact Nat.add_le_add (Nat.mul_le_mul_left _ (sx.le _)) (Nat.mul_le_mul_left _ (sy.le _)))
    (by rw [sum_scale]; omega)
  have T₂ := lane_fold (k := C.k) (C.armPart a) (fun p => (C.base.link p.1.i).q * 2 ^ C.cap) (z := 0) (B := 0) (by simp [lane])
    (l := ps) (fun p hp j => by
      cases e : p.2 with
      | none => simp [armPart, e, lane]
      | some s => rw [(arm hp s e).2]; exact Nat.mul_le_mul_left _ ((arm hp s e).1.le _))
    (by rw [sum_scale]; omega)
  rw [sum_scale] at T₁ T₂
  have le := le_lane h (by simp only [Nat.succ_eq_add_one]; omega) enter (Nat.lt_succ_of_le hb)
  have add := lane_add (k := C.k) (x := longs.foldr (fun r s => Nat.add s (C.longPart a r)) 0)
    (y := ps.foldr (fun p s => Nat.add s (C.armPart a p)) 0) (fun j => by have := (T₁ j).1; have := (T₂ j).1; omega) b
  have sy := y_shape h ha hf hg
  have shift : lane C.k ((C.spot a).y.at g <<< C.t) b = 2 ^ C.t * lane C.k ((C.spot a).y.at g) b := by
    rw [Nat.shiftLeft_eq, Nat.mul_comm, lane_mul fun j => Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ (sy.le j)) few]
  change lane C.k (_ + _) b ≤ lane C.k ((C.spot a).y.at g <<< C.t) b at le
  rw [add, shift] at le
  have le := Rat.natCast_le_natCast.2 le
  rw [Rat.natCast_add, (T₁ b).2, (T₂ b).2, zero, Rat.natCast_mul, Rat.natCast_pow] at le
  have z : ((0 : Nat) : Rat) = 0 := rfl
  rw [z, Rat.zero_add, Rat.zero_add] at le
  exact le

/-! ## The local inequalities -/

/-- The price of all walks from `a` to `c` with `k` faults. -/
noncomputable def T (C : FewestTables) (k a c : Nat) : Rat := through C.net C.base.price a k c

private theorem rsum_only {α : Type} (l : List α) (p : α → Bool) (f : α → Rat) (h : ∀ a ∈ l, p a = false → f a = 0) :
    rsum l f = rsum (l.filter p) f := by
  rw [rsum_filter]
  refine rsum_congr fun a ha => ?_
  split
  · rfl
  · rename_i e; exact h a ha (by simpa using e)

theorem runs_le (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) (hf : a ≠ C.n) {g b : Nat} (hg : g < C.groups a)
    (hb : b ≤ C.topOf a) :
    rsum (C.net.darts a) (fun d => match h.rules.after a g d.1 with
      | none => 0
      | some j => C.base.price d.1 * C.X d.2 j (h.rules.saved a d.2 b)) +
    rsum ((List.range (C.n + 1)).filter fun c => c != a) (fun c =>
      rsum (List.range (C.K - 1)) (fun k => C.T (k + 2) a c) * C.X c 0 (h.rules.saved a c b) +
        C.T C.K a c * C.Y c 0 (h.rules.saved a c b)) ≤ C.Y a g b := by
  have sizes := sizes_sound h.sizes
  have K := sizes.K_ge
  have small : g < 16 := by unfold groups at hg; omega
  have hg' : (Slot.of g).num < (C.spot a).G := by rw [num_of small]; unfold groups at hg; omega
  obtain ⟨long, arm, le⟩ := enter_le h ha hf hg' hb
  have facts := group_facts h ha hf hg'
  have lf := long_facts h ha hf
  have post := scale_pos (C := C)
  have poss := unit_pos (C := C)
  refine Rat.le_of_mul_le_mul_left ?_ (Rat.mul_pos post poss)
  have rhs : 2 ^ C.t * 2 ^ C.s * C.Y a g b = 2 ^ C.t * (lane C.k ((C.spot a).y.at (.of g)) b : Rat) := by
    rw [Rat.mul_assoc, Y, unit_mul]
  rw [rhs]
  refine Rat.le_trans ?_ le
  rw [Rat.mul_add, Rat.add_comm, ← rsum_mul, ← rsum_mul]
  have add_le {a b c d : Rat} (h : a ≤ b) (h' : c ≤ d) : a + c ≤ b + d := by grind
  refine add_le ?_ ?_
  · -- Longer runs end at one of the listed nodes.
    have none {c : Nat} (hc : c ≤ C.n + 1) (ne : c ≠ a) (out : ∀ r ∈ (h.data a).longs.list, r.a ≠ c) :
        ∀ k < C.K - 1, C.T (k + 2) a c = 0 := fun k hk => by
      have zero := (lf.room c).2
      rw [lf.all c ne out] at zero
      have row := row_ge h (k := k + 2) (by omega) ha hc
      have one : (lane C.kr (C.rowOf a (k + 2)) c : Rat) ≤ rsum (List.range (C.K - 1)) fun k => (lane C.kr (C.rowOf a (k + 2)) c : Rat) := by
        obtain ⟨s, t, e⟩ := List.append_of_mem (List.mem_range.2 hk)
        rw [e, rsum_append, rsum_cons]
        have := rsum_nonneg (l := s) (f := fun k => (lane C.kr (C.rowOf a (k + 2)) c : Rat)) fun _ _ => Rat.natCast_nonneg
        have := rsum_nonneg (l := t) (f := fun k => (lane C.kr (C.rowOf a (k + 2)) c : Rat)) fun _ _ => Rat.natCast_nonneg
        grind
      rw [← zero] at one
      have z : ((0 : Nat) : Rat) = 0 := rfl
      rw [z] at one
      have pos := through_nonneg (N := C.net) (price_nonneg (C := C)) a (k + 2) c
      refine Rat.le_antisymm (Rat.le_of_mul_le_mul_left ?_ post) pos
      rw [Rat.mul_zero]; exact Rat.le_trans row one
    rw [rsum_only _ (fun c => (h.data a).longs.list.any fun r => r.a == c)]
    · refine rsum_match (fun r : C.Ref => r.a) id (by rw [List.map_id]; exact (List.nodup_range.filter _).filter _)
        (fun c hc => ?_) fun _ _ => Rat.natCast_nonneg
      simp only [List.mem_filter, List.mem_range, List.any_eq_true, beq_iff_eq, bne_iff_ne] at hc
      obtain ⟨⟨hc, ne⟩, r, hr, rfl⟩ := hc
      refine ⟨r, hr, rfl, ?_⟩
      have hc : r.a ≤ C.n + 1 := by omega
      have wide := lf.len r hr
      obtain ⟨sx, sy⟩ := first_shapes h r.a
      have capx := sx.capped (v := b + C.saves a r.a) (by omega)
      have capy := sy.capped (v := b + C.saves a r.a) (by omega)
      have hx : 2 ^ C.s * C.X r.a 0 (h.rules.saved a r.a b) = (lane C.k (C.spot r.a).x.a0 (b + C.saves a r.a) : Rat) := by
        rw [X, unit_mul, ← capx]; rfl
      have hy : 2 ^ C.s * C.Y r.a 0 (h.rules.saved a r.a b) = (lane C.k (C.spot r.a).y.a0 (b + C.saves a r.a) : Rat) := by
        rw [Y, unit_mul, ← capy]; rfl
      have rows : 2 ^ C.t * rsum (List.range (C.K - 1)) (fun k => C.T (k + 2) a r.a) ≤ (lane C.kr (C.manyOf a) r.a : Rat) := by
        rw [(lf.room r.a).2, ← rsum_mul]
        exact rsum_le fun k hk => row_ge h (by have := List.mem_range.1 hk; omega) ha hc
      have last : 2 ^ C.t * C.T C.K a r.a ≤ (lane C.kr (C.rowOf a C.K) r.a : Rat) := row_ge h (Nat.le_refl _) ha hc
      rw [long r hr, Rat.natCast_add, Rat.natCast_mul, Rat.natCast_mul, ← hx, ← hy]
      have px : (0 : Rat) ≤ 2 ^ C.s * C.X r.a 0 (h.rules.saved a r.a b) := hx ▸ Rat.natCast_nonneg
      have py : (0 : Rat) ≤ 2 ^ C.s * C.Y r.a 0 (h.rules.saved a r.a b) := hy ▸ Rat.natCast_nonneg
      have := Rat.mul_le_mul_of_nonneg_right rows px
      have := Rat.mul_le_mul_of_nonneg_right last py
      grind
    · intro c hc out
      simp only [List.mem_filter, List.mem_range, bne_iff_ne] at hc
      have out : ∀ r ∈ (h.data a).longs.list, r.a ≠ c := by simpa using out
      have none := none (by omega) hc.2 out
      have last := none (C.K - 2) (by omega)
      rw [show C.K - 2 + 2 = C.K by omega] at last
      rw [rsum_congr (g := fun _ => 0) (fun k hk => none k (List.mem_range.1 hk)), rsum_zero, last]
      simp [Rat.zero_mul, Rat.mul_zero, Rat.add_zero]
  · -- One fault.
    refine rsum_match (·.1.i) Prod.fst (Net.darts_nodup (net_ok h) a) (fun d hd => ?_) fun _ _ => Rat.natCast_nonneg
    obtain ⟨p, hp, hi, to, after, -⟩ := after_arm h ha hf hg (Net.mem_darts.1 hd)
    refine ⟨p, hp, hi, ?_⟩
    rw [after]
    cases e : p.2 with
    | none => simp only [Option.map_none, Rat.mul_zero]; exact Rat.natCast_nonneg
    | some s =>
      have goes := facts.goes p hp s e
      have hc : d.2 ≤ C.n + 1 := Nat.le_succ_of_le ((Net.mem_darts.1 hd).end_le (net_ok h))
      rw [to] at goes
      have cap := (x_shape h hc goes.1).capped (v := b + C.saves a d.2) (by omega)
      have hx : 2 ^ C.s * C.X d.2 s.num (h.rules.saved a d.2 b) = (lane C.k ((C.spot d.2).x.at s) (b + C.saves a d.2) : Rat) := by
        rw [X, unit_mul, ← cap, of_num]; rfl
      simp only [Option.map_some]
      rw [arm p hp s e, Rat.natCast_mul, to, ← hx, hi, ← price_eq]
      have : ∀ a b c d : Rat, a * b * (c * d) = a * c * (b * d) := fun a b c d => by grind
      rw [this]; exact Rat.le_refl

theorem costs (h : C.Sites near far) :
    h.rules.Costs C.net C.K C.base.price C.T C.classes C.groups C.X C.Y := by
  have sizes := sizes_sound h.sizes
  refine ⟨price_nonneg, fun k a c => through_nonneg price_nonneg a k c, fun _ _ _ => div_nonneg _, fun _ _ _ => div_nonneg _,
    fun a ha => zero_lt_classes h ha, fun a ha hf => zero_lt_groups h ha hf,
    fun b x hb _ hx => (ends_facts h hb hx).2.2.2.2.2.2.1, fun a g i c j hu e => ?_, fun a => ?_, fun k a c _ _ _ _ _ => Rat.le_refl,
    ?_, fun a j b ha hj hb close => ?_, fun a j b ha hf hj _ hb open_ => gaps_le h ha hf hj hb open_,
    fun a g b ha hf hg _ hb => runs_le h ha hf hg hb⟩
  · have ha : a ≤ C.n + 1 := hu.le (net_ok h)
    have hc : c ≤ C.n + 1 := Nat.le_succ_of_le (hu.end_le (net_ok h))
    by_cases hg : g < C.groups a
    · obtain ⟨p, hp, hi, rfl, after, facts⟩ := after_arm h ha hu.2.2.1 hg hu
      rw [after] at e
      cases o : p.2 with
      | none => rw [o] at e; cases e
      | some s =>
        rw [o] at e
        obtain rfl : s.num = j := Option.some.inj e
        have := (facts.goes p hp s o).1; have := num_lt s
        unfold classes; omega
    · simp only [Sites.rules, if_neg hg] at e
      obtain rfl : 0 = j := Option.some.inj e
      exact zero_lt_classes h hc
  · change 1 ≤ if a = a then (1 : Rat) else 0
    rw [if_pos rfl]; exact Rat.le_refl
  · have f := (arms_facts h (Nat.le_succ C.n)).f_zero rfl
    have pos : 0 < C.u := (Tables.sizes_sound h.base).δ_pos
    change C.units ((C.spot C.n).f + C.height C.n) ≤ 0
    rw [f, height_far h, units]
    exact Nat.le_of_eq (Nat.div_eq_of_lt (by omega))
  · have small : j < 16 := by unfold classes at hj; omega
    have le := stop_le h ha (s := .of j) (by rw [num_of small]; unfold classes at hj; omega) hb close
    refine Rat.le_of_mul_le_mul_left ?_ (unit_pos (C := C))
    rw [X, unit_mul, Rat.mul_one]
    have := Rat.natCast_le_natCast.2 le
    rwa [Rat.natCast_pow] at this

/-! ## The bound -/

/-- The bound of the certificate. -/
noncomputable def bound (C : FewestTables) (near : C.Ref) : Rat := (cut C.k near.s.x.a0 (topAt C near) : Rat) / 2 ^ C.s

theorem bound_eq (h : C.Sites near far) : C.bound near = C.X (C.n + 1) 0 (C.topOf (C.n + 1)) := by
  have e : C.spot (C.n + 1) = near.s := h.near_eq ▸ near.spot_eq
  rw [bound, X, topOf, height, e]; rfl

theorem start_ok (h : C.Sites near far) : C.height (C.n + 1) + C.κ ≤ C.u * C.topOf (C.n + 1) := by
  have := (units_ge h (2 * C.height (C.n + 1) + C.κ)).1
  rw [height_near h] at *
  unfold topOf; rw [height_near h]; omega

/-- **The matching theorem for the chain with the fewest faults**, for the graph of a certificate and edges that flip
independently. -/
theorem flips_le (h : C.Sites near far) {ps : List Rat} (law : Law ps) (hq : ∀ i, ps.getD i 0 ≤ C.base.price i) :
    Pr ps (C.net.Bad C.κ) ≤ C.bound near := by
  rw [bound_eq h]
  exact (costs h).flips (net_ok h) (joined h) (rules_fit h) (start_ok h) (Nat.le_refl _) law hq

/-- **The matching theorem for the chain with the fewest faults**, for the graph of a certificate and exclusive faults. -/
theorem channels_le (h : C.Sites near far) {den : Nat} {cs : List Channel} (hc : Exclusive den cs)
    (hq : ∀ i, (LerProof.load i cs : Rat) / den ≤ C.base.price i) :
    flipped den (fun y => ind (C.net.Bad C.κ y)) cs quiet ≤ C.bound near := by
  rw [bound_eq h]
  exact (costs h).channels (net_ok h) (joined h) (rules_fit h) (start_ok h) (Nat.le_refl _) hc hq

/-! ## The chains -/

/-- The sets of faults that the search finds from the near side, after so many moves that each bad pattern contains one of them. -/
theorem exists_chains (h : C.Sites near far) : ∃ chains : List (List Nat), (∀ E, C.net.Bad C.κ E → ∃ F ∈ chains, F.Nodup ∧ ∀ i ∈ F, E i = true) ∧
    rsum chains (wgt C.base.price) ≤ C.bound near := by
  have ⟨n, find⟩ := Fewest.cover (net_ok h) (joined h) (rules_fit h) (start_ok h) (Nat.le_refl _)
  refine ⟨_, fun E bad => ?_, bound_eq h ▸ (costs h).start_le (net_ok h) (rules_fit h) (start_ok h) (Nat.le_refl _) n⟩
  have ⟨F, found, once, all⟩ := find E bad
  exact ⟨F, found, once, fun i hi => (all i hi).2⟩

end LerProof.FewestTables
