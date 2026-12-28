import LerProof.Rivals
/-!
# The lower end of a certificate

`Balance` adds a lower limit for the weights of the walks to the table of their prices.  The lower end is what is left of
the weight of all walks from the near side when their prices are paid (`Balance.Facts.table_le`), and the shares of the walks make it
a lower end for a decoder (`Balance.Checked.gives`).
-/
namespace LerProof
open DecoderProof

theorem sum_le_rsum {α : Type} {l : List α} {f : α → Rat} {g : α → Nat} {x : Rat} (h : ∀ a ∈ l, (g a : Rat) * x ≤ f a) :
    ((l.map g).sum : Nat) * x ≤ rsum l f := by
  induction l with
  | nil => simp
  | cons a l ih =>
    have := h a (by simp)
    have := ih fun b hb => h b (by simp [hb])
    rw [rsum_cons, List.map_cons, List.sum_cons, Rat.natCast_add]; grind

private theorem settle {m x y z a b c t : Nat} {p u w e : Rat} (u0 : 0 ≤ u) (one : (t : Rat) * w = 1) (price : p ≤ c * w)
    (nonneg : 0 ≤ e) (floor : m * u - (p * (x * u) + (a * u + (b * u + (y * u + z * u)))) ≤ e) :
    ((m * t - (c * x + (a + b + y + z) * t) : Nat) : Rat) * (u * w) ≤ e := by
  rcases Nat.le_total (c * x + (a + b + y + z) * t) (m * t) with h | h
  · obtain ⟨d, hd⟩ := Nat.exists_eq_add_of_le h
    rw [show m * t - (c * x + (a + b + y + z) * t) = d by omega]
    have hd : (m : Rat) * t = c * x + (a + b + y + z) * t + d := by exact_mod_cast hd
    have pay := Rat.mul_le_mul_of_nonneg_right price (Rat.mul_nonneg (Rat.natCast_nonneg (a := x)) u0)
    have all : (d : Rat) * (u * w) = m * u * (t * w) - (c * w * (x * u) + (a + b + y + z) * u * (t * w)) := by grind
    rw [all, one]
    grind
  · rw [Nat.sub_eq_zero_of_le h, show ((0 : Nat) : Rat) = 0 from rfl, Rat.zero_mul]; exact nonneg

namespace Grid
open Tables (cut)

structure Balance where
  account : Account
  /-- One row for each door and kind of part, for the weights of the walks. -/
  lows : Tree Nat
  /-- The door at the near side. -/
  start : Nat

namespace Balance
variable (B : Balance)

/-- The rows of the weights, in the form of those of the prices. -/
def low : Account := { B.account with pages := B.lows }

abbrev route : Route := B.account.route

def lowTs (_ : Fan) (_ : Lot) : List (Nat × Nat) := [(0, 1)]

/-- The weight of a door is at most the sum over the runs. -/
noncomputable def lowFan (own : Bool) : Fan → Nat
  | ⟨t, _, _, _, _, _, _, _, lots⟩ => B.account.bundle own lots * B.low.row (!own) t 0
noncomputable def lowCap : Fan → Nat
  | ⟨_, _, _, _, _, _, _, _, lots⟩ => B.account.share lots * B.account.cap
noncomputable def lowOk (own : Bool) (s : Nat) : Bool :=
  let A := B.account
  Nat.blt (A.overFans B.lowCap (B.route.stop s).fans) (2 ^ A.width) &&
    lanesLe A.width A.span (2 ^ (A.width - 1) * Grid.ones A.width A.span) (B.low.row own s 0 * 2 ^ B.route.base)
      (A.overFans (B.lowFan own) (B.route.stop s).fans >>> (A.width * bif own then B.route.mid else B.route.mid + 1))

noncomputable def lowLastOk (s : Nat) : Bool :=
  let at_ (own : Bool) (p : Nat) : Nat := cut B.account.width (B.low.row own s 0) p
  Nat.beq (B.route.stop s).exp (B.route.stop 0).exp && (B.route.stop s).fans.isEmpty && (List.range B.account.span).all fun p =>
    Nat.ble (at_ true (2 * B.route.mid - p)) (B.route.lastN p) && Nat.ble (at_ false p) (B.route.lastN p)

noncomputable def lowDoorOk (s : Nat) : Bool :=
  B.low.pageOk s && bif Nat.beq (B.route.stop s).place B.route.sheet.n then B.lowLastOk s else B.lowOk true s && B.lowOk false s

/-- The gap before the first arc of a part that starts at the near side. -/
def sideForm : Form := ⟨true, false, 1, 1, 0, 0, 0⟩

noncomputable def startOk : Bool :=
  let S := B.route.stop B.start
  Nat.blt 0 B.start && Nat.blt B.start B.route.count && Nat.beq S.place (B.route.sheet.n + 1) && Nat.beq S.ahead (B.route.sheet.n + 1) &&
    Route.has S.ins 0 (B.route.sheet.n + 1) (B.route.sheet.n + 1) &&
    B.account.ops.contains (.fresh true 0) && B.route.sheet.book.aloneOk B.route.sheet.top sideForm

/-- The lower end, in units of `2 ^ -unit`. -/
noncomputable def floorN : Nat :=
  let A := B.account
  let x (own : Bool) (i : Nat) : Nat := cut A.width (A.row own B.start i) B.route.mid
  cut A.width (B.low.row true B.start 0) B.route.mid * 2 ^ B.route.sheet.κ -
    (B.route.sheet.book.aloneN sideForm * x true 0 +
      (x true (2 + A.ops.length) + x true (2 + A.ops.idxOf (.fresh true 0)) + x true 1 + x false 1) * 2 ^ B.route.sheet.κ)
noncomputable def unit : Nat := (B.route.stop B.start).exp + B.route.sheet.κ

/-- What the checks say. -/
structure Facts : Prop where
  account : B.account.Facts
  low : ∀ s < B.route.count, B.lowDoorOk s = true
  start : B.startOk = true

variable {B}

section
variable (F : B.Facts)
include F

theorem Facts.low_pages {s : Nat} (hs : s < B.route.count) : B.low.pageOk s = true := by
  have := F.low s hs
  rw [lowDoorOk, Bool.and_eq_true] at this
  exact this.1

omit F in
theorem low_sums (own : Bool) (s : Nat) : B.account.overFans (B.lowFan own) (B.route.stop s).fans = B.low.sums own s lowTs := by
  rw [show B.account.overFans (B.lowFan own) (B.route.stop s).fans = ((B.route.stop s).fans.map (B.lowFan own)).sum from
    list_sum _ _]
  refine congrArg List.sum (List.map_congr_left fun f _ => ?_)
  show B.account.bundle own f.lots * B.low.row (!own) f.next 0 = _
  rw [Account.bundle_eq, Account.sum_mul_right]
  refine congrArg List.sum (List.map_congr_left fun l _ => ?_)
  show _ = _ * dot _ [(0, 1)]
  simp only [dot, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.one_mul, Nat.add_zero]; rfl

omit F in
theorem low_caps (s : Nat) : B.account.overFans B.lowCap (B.route.stop s).fans = B.low.caps s lowTs := by
  rw [show B.account.overFans B.lowCap (B.route.stop s).fans = ((B.route.stop s).fans.map B.lowCap).sum from list_sum _ _]
  refine congrArg List.sum (List.map_congr_left fun f _ => ?_)
  show B.account.share f.lots * B.account.cap = _
  rw [show B.account.share f.lots = (f.lots.map fun a => a.lo + a.hi).sum from list_sum _ _, Account.sum_mul_right]
  refine congrArg List.sum (List.map_congr_left fun l _ => ?_)
  show _ = _ * dot _ [(0, 1)]
  simp only [dot, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.one_mul, Nat.add_zero]; rfl

/-- **The rows are at most the weights of all walks from a door.** -/
theorem Facts.low_le (n : Nat) {s : Nat} (hn : s ≤ n) (hs : s < B.route.count) (own : Bool) {j : Int} (hj : j.natAbs ≤ B.route.mid) :
    (B.low.val own s 0 j : Rat) * unitOf (B.route.stop s).exp ≤
      rsum (B.account.plan.walks B.route.sheet.n n s) fun w => Plan.lane B.route.lanes w j := by
  have A := F.account
  have wide : B.low.Wide := A.wide
  have weights : ∀ s, ∀ r ∈ (B.account.plan s).runs, 0 ≤ r.lo ∧ 0 ≤ r.hi := fun _ _ => Route.weights_nonneg
  have pos (n s : Nat) (j : Int) : 0 ≤ rsum (B.account.plan.walks B.route.sheet.n n s) fun w => Plan.lane B.route.lanes w j :=
    rsum_nonneg fun w hw => Plan.lane_nonneg A.route.lanes_ok (Plan.goes_mem weights (Plan.walks_go hw)) j
  have single {s : Nat} (hs : s < B.route.count) (far : (B.route.stop s).place = B.route.sheet.n) (j : Int) (hj : j.natAbs ≤ B.route.mid)
      (own : Bool) : (B.route.stop s).fans = [] ∧
        (B.low.val own s 0 j : Rat) * unitOf (B.route.stop s).exp ≤ Plan.lane B.route.lanes [] j := by
    have := F.low s hs
    rw [lowDoorOk, far, Nat.beq_refl, cond_true, Bool.and_eq_true] at this
    have := this.2
    simp only [lowLastOk, Bool.and_eq_true, List.all_eq_true, Nat.ble_eq, Nat.beq_eq, List.mem_range] at this
    refine ⟨List.isEmpty_iff.1 this.1.2, ?_⟩
    rw [this.1.1]
    have mid : B.low.route.mid = B.route.mid := rfl
    have mid' : B.account.route.mid = B.route.mid := rfl
    obtain ⟨a, b⟩ := this.2 (j + B.route.mid).toNat (by rw [Account.span]; omega)
    have last : Plan.lane B.route.lanes [] j = B.route.lastN (j + B.route.mid).toNat * unitOf (B.route.stop 0).exp := by
      rw [Plan.lane, if_pos (show j.natAbs ≤ B.route.lanes.reach from hj)]; exact if_pos hj
    rw [last]
    refine Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 ?_) (Rat.le_of_lt (unitOf_pos _))
    rw [Account.val, if_pos (show j.natAbs ≤ B.low.route.mid from hj)]
    cases own with
    | true =>
      refine Nat.le_trans (Nat.le_of_eq ?_) a
      show lane _ _ _ = lane _ _ _
      congr 1; simp only [if_true]; show _ = 2 * B.low.route.mid - _; omega
    | false =>
      refine Nat.le_trans (Nat.le_of_eq ?_) b
      show lane _ _ _ = lane _ _ _
      congr 1; simp only [Bool.false_eq_true, if_false]; show _ = (j + B.low.route.mid).toNat; omega
  induction n generalizing s own j with
  | zero =>
    obtain rfl : s = 0 := by omega
    have : B.account.plan.walks B.route.sheet.n 0 0 = [[]] := if_pos A.route.far
    rw [this, rsum_cons, rsum_nil, Rat.add_zero]; exact (single hs A.route.far j hj own).2
  | succ n ih =>
    rw [Plan.rsum_walks]
    by_cases h : (B.route.stop s).place = B.route.sheet.n
    · rw [ind_true (show (B.account.plan s).place = B.route.sheet.n from h), Rat.one_mul]
      obtain ⟨fans, this⟩ := single hs h j hj own
      have : (B.account.plan s).runs = [] := by
        show (B.route.stop s).fans.flatMap _ = []; rw [fans]; rfl
      rw [this, rsum_nil]
      grind
    · have first : 0 ≤ ind ((B.account.plan s).place = B.route.sheet.n) * Plan.lane B.route.lanes [] j :=
        Rat.mul_nonneg (ind_nonneg _) (Plan.lane_nonneg A.route.lanes_ok (by simp) j)
      refine Rat.le_trans ?_ (show _ ≤ _ by have := first; exact Rat.le_trans (b := rsum (B.account.plan s).runs fun r =>
        rsum (B.account.plan.walks B.route.sheet.n n r.next) fun w => Plan.lane B.route.lanes (r :: w) j) Rat.le_refl (by grind))
      have check := F.low s hs
      rw [lowDoorOk,
          show Nat.beq (B.route.stop s).place B.route.sheet.n = false from Bool.eq_false_iff.2 fun e => h (Nat.eq_of_beq_eq_true e),
          cond_false, Bool.and_eq_true, Bool.and_eq_true] at check
      have check : B.lowOk own s = true := by cases own; exact check.2.2; exact check.2.1
      have page := F.low_pages hs
      simp only [lowOk, Bool.and_eq_true, Nat.blt_eq] at check
      rw [low_sums, low_caps, LerProof.Grid.ones_eq A.wide.1, fill_times] at check
      obtain ⟨small, le⟩ := check
      have turns : ∀ f ∈ (B.route.stop s).fans, ∀ l ∈ f.lots, l.turn + 1 ≤ 2 * B.route.mid := fun f hf l hl =>
        (((A.route.stop s).fans f hf).lots l hl).2.2.1
      have next : ∀ f ∈ (B.route.stop s).fans, f.next < s := fun f hf => ((A.route.stop s).fans f hf).next
      have k := lanesLe_sound wide.1 le _ (Account.spot_lt (A := B.low) (own := own) hj)
      have a := Account.row_lane (A := B.low) (own := own) wide (i := 0) page (Nat.le_add_right _ _) hj
      have b := Account.sums_lane (A := B.low) wide (own := own) small (fun f hf => F.low_pages (Nat.lt_trans (next f hf) hs)) turns hj
      have key : B.low.val own s 0 j * 2 ^ B.route.base ≤ _ := Nat.le_trans (Nat.le_of_eq a.symm) (Nat.le_trans k (Nat.le_of_eq b))
      let u := unitOf (B.route.base + (B.route.stop s).exp)
      have u0 : 0 ≤ u := Rat.le_of_lt (unitOf_pos _)
      have top : (B.low.val own s 0 j : Rat) * unitOf (B.route.stop s).exp = (B.low.val own s 0 j * 2 ^ B.route.base : Nat) * u := by
        have one := unitOf_mul B.route.base
        rw [Rat.natCast_mul, show u = unitOf B.route.base * unitOf (B.route.stop s).exp from Route.unit_mul _ _, Rat.mul_assoc,
          ← Rat.mul_assoc _ (unitOf B.route.base), one, Rat.one_mul]
      rw [top]
      refine Rat.le_trans (Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 key) u0) ?_
      rw [show (B.account.plan s).runs = (B.route.stop s).fans.flatMap fun f => f.lots.map (B.route.leg B.route.calm s f) from rfl,
          rsum_flatMap]
      refine sum_le_rsum fun f hf => ?_
      rw [rsum_map]
      refine sum_le_rsum fun l hl => ?_
      have small : (B.route.stop f.next).exp ≤ B.route.base + (B.route.stop s).exp := ((A.route.stop s).fans f hf).exp
      let r := B.route.leg B.route.calm s f l
      have split : unitOf (B.route.base + (B.route.stop s).exp - (B.route.stop f.next).exp) * unitOf (B.route.stop f.next).exp = u := by
        rw [← Route.unit_mul]; show unitOf _ = unitOf _; congr 1; omega
      have r0 : 0 ≤ r.lo ∧ 0 ≤ r.hi := weights s r (Account.leg_mem hf hl)
      have each (z : Int) : (B.low.val (!own) f.next 0 z : Rat) * unitOf (B.route.stop f.next).exp ≤
          rsum (B.account.plan.walks B.route.sheet.n n f.next) fun w => Plan.lane B.route.lanes w z := by
        by_cases hz : z.natAbs ≤ B.route.mid
        · exact ih (by have := next f hf; omega) (Nat.lt_trans (next f hf) hs) (!own) hz
        · rw [Account.val, if_neg (show ¬ z.natAbs ≤ B.low.route.mid from hz)]
          rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.zero_mul]; exact pos _ _ _
      have lanes : rsum (B.account.plan.walks B.route.sheet.n n f.next) (fun w => Plan.lane B.route.lanes (r :: w) j) =
          r.lo * rsum (B.account.plan.walks B.route.sheet.n n f.next) (fun w => Plan.lane B.route.lanes w (-(j + r.shift))) +
            r.hi * rsum (B.account.plan.walks B.route.sheet.n n f.next) (fun w => Plan.lane B.route.lanes w (-(j + r.shift + 1))) := by
        rw [← rsum_mul, ← rsum_mul, ← rsum_add]
        exact rsum_congr fun w _ => by rw [Plan.lane, if_pos (show j.natAbs ≤ B.route.lanes.reach from hj)]
      show _ ≤ rsum (B.account.plan.walks B.route.sheet.n n f.next) (fun w => Plan.lane B.route.lanes (r :: w) j)
      rw [lanes]
      have x := Rat.mul_le_mul_of_nonneg_left (each (-(j + r.shift))) r0.1
      have y := Rat.mul_le_mul_of_nonneg_left (each (-(j + r.shift + 1))) r0.2
      refine Rat.le_trans ?_ (add_le_add x y)
      show ((dot (B.low.pair own j f l) [(0, 1)] : Nat) : Rat) * u ≤
        (l.lo : Rat) * unitOf (B.route.base + (B.route.stop s).exp - (B.route.stop f.next).exp) * ((B.low.val (!own) f.next 0 (-(j +
            r.shift)) : Nat) * _) +
          (l.hi : Rat) * unitOf (B.route.base + (B.route.stop s).exp - (B.route.stop f.next).exp) * ((B.low.val (!own) f.next 0 (-(j +
              r.shift + 1)) : Nat) * _)
      have e : dot (B.low.pair own j f l) [(0, 1)] = l.lo * B.low.val (!own) f.next 0 (-(j + r.shift)) +
          l.hi * B.low.val (!own) f.next 0 (-(j + r.shift + 1)) := by
        simp only [dot, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.one_mul, Nat.add_zero]; rfl
      rw [e, ← split]
      push_cast; grind

/-- **What is left of the weight of all walks when their prices are paid.** -/
theorem Facts.table_le {e : Rat} (nonneg : 0 ≤ e)
    (sum : rsum (B.account.plan.walks B.route.sheet.n (B.start + 1) B.start) (fun w => Plan.lane B.route.lanes w 0 *
      (1 - B.account.grid.toll B.account.plan ((B.route.sheet.book.fares B.account.grid).meter B.account.grid B.route.sheet.π) B.start w))
        ≤ e) :
    (B.floorN : Rat) * unitOf B.unit ≤ e := by
  have A := F.account
  have ok := F.start
  simp only [startOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq] at ok
  obtain ⟨⟨⟨⟨⟨⟨pos, lt⟩, place⟩, ahead⟩, ins⟩, fresh⟩, alone⟩ := ok
  obtain ⟨insLt, ins⟩ := Route.has_mem ins
  have fresh : (Op.fresh true 0) ∈ B.account.ops := List.contains_iff_mem.1 fresh
  have grid := A.sheet.grid_ok
  have under := A.route.in_under A.sheet A.ruler A.gaps insLt ins
  rw [Route.rowIn, place, ahead] at under
  have enter : B.route.Ends B.start 0 B.account.grid.side := by
    refine ⟨⟨Nat.le_refl _, Nat.le_refl _, Nat.le_refl _, Nat.le_refl _, ?_⟩, insLt, under⟩
    show B.account.grid.need B.account.grid.near B.account.grid.near ≤ 1
    rw [need_self]; exact Nat.zero_le _
  have form : B.account.grid.form B.account.grid.side = sideForm := by
    show Form.mk (decide (B.account.grid.near = B.account.grid.near)) (decide (B.account.grid.near = B.account.grid.far))
      (Gap.ends B.account.grid.near B.account.grid.near).length (Gap.ends B.account.grid.near B.account.grid.near).length
        (B.account.grid.need B.account.grid.near B.account.grid.near)
            (B.account.grid.level B.account.grid.near - B.account.grid.level B.account.grid.near)
          (B.account.grid.level B.account.grid.near) = _
    rw [need_self, Nat.sub_self, level_near, decide_eq_false near_ne_far, decide_eq_true rfl]
    simp only [Gap.ends, if_true]; rfl
  have startOp : B.account.grid.startOp B.account.grid.side = .fresh true 0 := by
    have a : decide (B.account.grid.side.start = B.account.grid.near) = true := congrArg Form.near form
    have b : B.account.grid.gapNeed B.account.grid.side = 0 := congrArg Form.need form
    rw [Grid.startOp, a, b]
  have mass := F.low_le (B.start + 1) (Nat.le_succ _) lt true (j := 0) (Nat.zero_le _)
  have floor := Rat.le_trans (Grid.table_le A.route.lanes_ok (fun _ _ => Route.weights_nonneg) A.fares_ok A.book.coarse_ok
    (A.route.door A.sheet) (A.route.fees_ok A.sheet A.ruler A.gaps) (s := B.start) (γ := 0) place enter (live := B.account.Live)
    A.closed A.holds ⟨trivial, trivial, trivial, insLt, by rw [startOp]; exact fresh⟩ (n := B.start) mass) sum
  have price := Book.alone_le (π := B.route.sheet.π) (g := B.account.grid.side) (by rw [form]; exact alone)
  rw [form] at price
  rw [startOp] at floor
  simp only [Account.X, Account.val_zero, Key.isOwn, rowOf, Nat.add_zero] at floor
  rw [unit, Route.unit_mul]
  exact settle (Rat.le_of_lt (unitOf_pos _)) (unitOf_mul _) price nonneg floor

/-- The same for shares. -/
theorem Facts.table_gives {E : (Choice → Rat) → Rat} (nonneg : ∀ f : Choice → Rat, (∀ y, 0 ≤ f y) → 0 ≤ E f)
    {Twin : Choice → Choice → Prop} (gives : Gives E Twin (rsum (B.account.plan.walks B.route.sheet.n (B.start + 1) B.start) fun w =>
      Plan.lane B.route.lanes w 0 * (1 - B.account.grid.toll B.account.plan
        ((B.route.sheet.book.fares B.account.grid).meter B.account.grid B.route.sheet.π) B.start w))) :
    Gives E Twin ((B.floorN : Rat) * unitOf B.unit) := by
  rcases Rat.le_total (a := 0) (b := rsum (B.account.plan.walks B.route.sheet.n (B.start + 1) B.start) fun w =>
      Plan.lane B.route.lanes w 0 * (1 - B.account.grid.toll B.account.plan
        ((B.route.sheet.book.fares B.account.grid).meter B.account.grid B.route.sheet.π) B.start w)) with h | h
  · exact gives.less (F.table_le h Rat.le_refl)
  · exact (Gives.nothing nonneg).less (F.table_le Rat.le_refl h)

end

/-- What the checks say about the prices and about the shares. -/
structure Checked (B : Balance) : Prop extends B.Facts where
  norms : B.route.Norms B.route.calm

/-- **The shares of the table.**  The two choices of a walk are twins. -/
theorem Checked.gives (F : B.Checked) {E : (Choice → Rat) → Rat} (law : Product E B.route.sheet.π) {Twin : Choice → Choice → Prop}
    (sym : ∀ y z, Twin y z → Twin z y) (twins : ∀ w, B.account.plan.Goes B.route.sheet.n B.start w → ∀ y,
      Twin (Swap.fill (edgesOf (Plan.own w)) (edgesOf (Plan.other w)) y) (Swap.fill (edgesOf (Plan.other w)) (edgesOf (Plan.own w)) y)) :
    Gives E Twin ((B.floorN : Rat) * unitOf B.unit) := by
  have A := F.account
  have M := F.norms
  have ok := F.start
  simp only [startOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq] at ok
  exact F.table_gives (fun f hf => law.nonneg hf) (Weights.gives_walks (M.weights A.route A.sheet (A.route.still A.sheet A.ruler)) law
    A.fares_ok (A.route.door A.sheet) (M.normed A.route A.sheet) ok.1.1.1.1.2 (M.member B.start ok.1.1.1.1.1.2) sym twins B.start)

end Balance
end Grid
end LerProof
