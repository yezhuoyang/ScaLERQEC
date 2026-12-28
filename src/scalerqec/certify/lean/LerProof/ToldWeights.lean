import LerProof.ToldShares
/-!
# What the checks of the marks and weights say

`Pool.Facts.weights`: the walks of a certificate have the shares and the numbers that the lower end for every decoder needs
(`Told.Weights`).  `Pool.Facts.merges`: each run of the route has as weights the sums over the choices of its marks.
-/
namespace LerProof
open DecoderProof
namespace Grid
namespace Pool
open Tables (cut)
variable {P : Pool}

/-! ### The marks of an edge -/

/-- The probability that nothing of a list happens is at least one minus the sum of the probabilities. -/
theorem none_ge {f : Nat → Rat} (unit : ∀ i, 0 ≤ f i ∧ f i ≤ 1) (q : List Nat) :
    1 - rsum q f ≤ wgt (fun i => 1 - f i) q ∧ 0 ≤ wgt (fun i => 1 - f i) q ∧ wgt (fun i => 1 - f i) q ≤ 1 := by
  induction q with
  | nil => exact ⟨by rw [rsum_nil, wgt]; grind, by rw [wgt]; decide, Rat.le_refl⟩
  | cons i q ih =>
    obtain ⟨a, b, c⟩ := ih
    obtain ⟨p, p'⟩ := unit i
    simp only [rsum_cons, wgt]
    have n : 0 ≤ 1 - f i := by grind
    have x := Rat.mul_le_mul_of_nonneg_left c p
    have y := Rat.mul_nonneg p b
    have z := Rat.mul_nonneg n b
    refine ⟨?_, z, ?_⟩ <;> grind

theorem rsum_cast (k : Nat) (g : Nat → Nat) (l : List Nat) : rsum l (fun i => (g i : Rat) * unitOf k) = (l.map g).sum * unitOf k := by
  induction l with
  | nil => exact (Rat.zero_mul _).symm
  | cons i l ih => rw [rsum_cons, ih, List.map_cons, List.sum_cons, Rat.natCast_add, Rat.add_mul]

theorem levelOf_eq (x : Nat) : P.levelOf x = P.sheet.grid.level x := by
  rw [levelOf, Grid.level, show P.sheet.grid.near = P.sheet.n + 1 from rfl, show P.sheet.grid.far = P.sheet.n from rfl]
  cases a : Nat.beq x (P.sheet.n + 1) with
  | true => rw [if_pos (Nat.eq_of_beq_eq_true a)]; rfl
  | false =>
    rw [if_neg (Sheet.beq_false a)]
    cases b : Nat.beq x P.sheet.n with
    | true => rw [if_pos (Nat.eq_of_beq_eq_true b)]; rfl
    | false => rw [if_neg (Sheet.beq_false b)]; rfl

section
variable (F : P.Facts)
include F

/-- What the check of the marks says. -/
theorem Facts.mark (i : Nat) : (P.count ≤ i → P.edgeNo i = 0) ∧ P.edgeNo i ≤ P.sheet.m ∧ P.rate i ≤ 2 ^ P.sheet.κ := by
  have h := F.marks
  simp only [marksOk, Bool.and_eq_true, Nat.beq_eq, Nat.blt_eq, List.all_eq_true, List.mem_range, Nat.ble_eq] at h
  obtain ⟨⟨⟨⟨edges, rates⟩, _⟩, each⟩, _⟩ := h
  have over (hi : P.count ≤ i) : P.edgeNo i = 0 := Sheet.cut_zero edges hi
  refine ⟨over, ?_⟩
  rcases Nat.lt_or_ge i P.count with hi | hi
  · exact each i hi
  · exact ⟨by rw [over hi]; exact Nat.zero_le _, by rw [rate, Sheet.cut_zero rates hi]; exact Nat.zero_le _⟩

theorem Facts.unit (i : Nat) : 0 ≤ P.μ i ∧ P.μ i ≤ 1 := by
  refine ⟨cast_nonneg _ _, ?_⟩
  have := cast_le P.sheet.κ (F.mark i).2.2
  have one : ((2 ^ P.sheet.κ : Nat) : Rat) * unitOf P.sheet.κ = 1 := unitOf_mul _
  rwa [one] at this

omit F in
theorem mem_on {e i : Nat} (over : P.count ≤ i → P.edgeNo i = 0) : i ∈ P.on e ↔ P.edge i = some e := by
  rw [on, List.mem_filter, List.mem_range, edge, named_some, Nat.beq_eq]
  refine ⟨And.right, fun h => ⟨?_, h⟩⟩
  rcases Nat.lt_or_ge i P.count with hi | hi
  · exact hi
  · rw [over hi] at h; omega

/-- The marks of an edge together are not more likely than the edge. -/
theorem Facts.on_le (e : Nat) : ((P.on e).map P.rate).sum ≤ P.sheet.price e := by
  have h := F.marks
  simp only [marksOk, Bool.and_eq_true, Nat.beq_eq, Nat.blt_eq, List.all_eq_true, List.mem_range, Nat.ble_eq] at h
  obtain ⟨⟨⟨_, few⟩, each⟩, sums⟩ := h
  have all : ∀ l : List Nat, (∀ i ∈ l, P.rate i ≤ 2 ^ P.sheet.κ) → (l.map P.rate).sum ≤ l.length * 2 ^ P.sheet.κ := fun l => by
    induction l with
    | nil => exact fun _ => Nat.zero_le _
    | cons a l ih =>
      intro h
      have := ih fun i hi => h i (by simp [hi])
      have := h a (by simp)
      rw [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]; omega
  have small : ((List.range P.count).map P.rate).sum < 2 ^ (P.sheet.κ + 24) := by
    refine Nat.lt_of_le_of_lt (all _ fun i hi => (each i (List.mem_range.1 hi)).2) ?_
    rw [List.length_range, Nat.pow_add, Nat.mul_comm]
    exact (Nat.mul_lt_mul_left (Nat.two_pow_pos _)).2 (Nat.lt_trans few (by decide))
  have eq : ((P.on e).map P.rate).sum = ((List.range P.count).map fun i => if P.edgeNo i = e + 1 then P.rate i else 0).sum := by
    rw [on]
    generalize List.range P.count = l
    induction l with
    | nil => rfl
    | cons a l ih =>
      rw [List.filter_cons, List.map_cons, List.sum_cons]
      by_cases c : P.edgeNo a = e + 1
      · rw [if_pos c, if_pos (by rw [c]; exact Nat.beq_refl _), List.map_cons, List.sum_cons, ih]
      · rw [if_neg c, if_neg fun h => c (Nat.eq_of_beq_eq_true h), ih, Nat.zero_add]
  rcases Nat.lt_or_ge e P.sheet.m with he | he
  · have := sums e he
    rwa [Route.cut_sum small, ← eq] at this
  · rw [eq, show (List.range P.count).map (fun i => if P.edgeNo i = e + 1 then P.rate i else 0) = (List.range P.count).map fun _ => 0 from
      List.map_congr_left fun i _ => if_neg (by have := (F.mark i).2.1; omega), sum_zero]
    exact Nat.zero_le _

theorem Facts.marking : Marking P.edge P.on P.μ P.sheet.π where
  mem _ i := mem_on (F.mark i).1
  total e := by
    show rsum (P.on e) (fun i => (P.rate i : Rat) * unitOf P.sheet.κ) ≤ _
    rw [rsum_cast]; exact cast_le _ (F.on_le e)

/-! ### The marks beside the runs -/

/-- The marks without an edge near a gap. -/
theorem Facts.near_ok {s : Nat} {x : Item} (hx : x ∈ P.items s) : ((P.nearOf s x.fan).marks.map P.rate).sum ≤ (P.nearOf s x.fan).toll ∧
    ∀ m ∈ (P.nearOf s x.fan).marks, P.edgeNo m = 0 ∧ P.sheet.grid.level (P.route.stop s).place ≤ P.level m ∧
      P.level m < P.sheet.grid.level (P.route.stop x.fan.next).place := by
  by_cases held : (P.crew x.fan.next).held = 0
  · obtain ⟨mem, q⟩ := (F.fan_ok hx).1 held
    have h := (F.crew_facts s).near _ mem
    simp only [nearOk, Bool.and_eq_true, List.all_eq_true, Nat.beq_eq, Nat.ble_eq, Nat.blt_eq, levelOf_eq] at h
    refine ⟨h.1, fun m hm => ?_⟩
    obtain ⟨⟨⟨a, b⟩, c⟩, d⟩ := h.2 m hm
    refine ⟨a, (F.gates s).1.code.1 ▸ b, ?_⟩
    rcases q with ⟨e, _⟩ | ⟨_, e⟩
    · exact e ▸ c
    · exact e ▸ d
  · have : P.nearOf s x.fan = ⟨0, 0, [], 0⟩ := by
      rw [nearOf, show Nat.beq (P.crew x.fan.next).held 0 = false from Bool.eq_false_iff.2 fun e => held (Nat.eq_of_beq_eq_true e)]; rfl
    rw [this]; exact ⟨Nat.le_refl _, fun m hm => absurd hm List.not_mem_nil⟩

/-- **The marks beside the runs stay away.** -/
theorem Facts.sited : Told.Sited P.sheet.grid P.told P.edge P.level P.μ where
  held s r hr := by
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hr
    show x.pick.others.filterMap P.edge = (named (P.crew x.fan.next).held).toList
    have h := F.next_held hx
    rcases (F.item hx).partner with ⟨o, _⟩ | ⟨c, o, _⟩ <;> rw [o] at h ⊢ <;> rw [h]
    · rfl
    · show [c].filterMap P.edge = (P.edge c).toList
      cases e : P.edge c <;> simp [e]
  lone s r hr i hi none := by
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hr
    have hi : i ∈ x.pick.others := hi
    have none := named_none.1 none
    rcases (F.item hx).partner with ⟨o, _⟩ | ⟨c, o, _, _, h, _⟩
    · rw [o] at hi; simp at hi
    · rw [o, List.mem_singleton] at hi
      subst hi
      rcases h with ⟨_, _, h⟩ | ⟨ne, _⟩
      · exact h
      · exact absurd none ne
  near s r hr i hi := by
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hr
    obtain ⟨a, b⟩ := (F.near_ok hx).2 i hi
    exact ⟨named_none.2 a, b⟩
  quiet s r hr := by
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hr
    refine ⟨cast_nonneg _ _, ?_⟩
    obtain ⟨hg, hl⟩ := item_mem hx
    have G := (F.route.stop s).fans _ hg
    obtain ⟨_, path, fl, _⟩ := Route.path_ok F.sheet (G.lots _ hl).1
    obtain ⟨u, a, b⟩ := F.ruler.quiet_le F.sheet (F.route.gap_fine F.sheet hg hl) (l := x.lot.arcs) path (G.need.trans fl.symm)
    refine ⟨u ++ edgesOf x.lot.arcs, (u ++ edgesOf x.lot.arcs).flatMap P.on ++ (P.nearOf s x.fan).marks,
      fun c hc f => List.mem_append.2 (a c hc f), fun e he i hi => List.mem_append_left _ (List.mem_flatMap.2 ⟨e, he, ?_⟩),
        fun i hi => List.mem_append_right _ hi, ?_⟩
    · exact (mem_on (F.mark i).1).2 hi
    · obtain ⟨le, pos, _⟩ := none_ge F.unit ((u ++ edgesOf x.lot.arcs).flatMap P.on ++ (P.nearOf s x.fan).marks)
      have sum : rsum ((u ++ edgesOf x.lot.arcs).flatMap P.on ++ (P.nearOf s x.fan).marks) P.μ ≤
          ((P.route.ruler.quiet (Route.gap (P.route.stop s) (P.route.stop x.fan.next)) * 2 ^ (P.sheet.κ - P.route.ruler.fine) +
            (P.nearOf s x.fan).toll : Nat) : Rat) * unitOf P.sheet.κ := by
        show rsum _ (fun i => (P.rate i : Rat) * unitOf P.sheet.κ) ≤ _
        rw [rsum_cast]
        refine cast_le _ ?_
        rw [List.map_append, List.sum_append]
        refine Nat.add_le_add (Nat.le_trans ?_ b) (F.near_ok hx).1
        rw [← List.sum_append, ← List.map_append]
        generalize u ++ edgesOf x.lot.arcs = l
        induction l with
        | nil => exact Nat.zero_le _
        | cons e l ih =>
          rw [List.flatMap_cons, List.map_append, List.sum_append, List.map_cons, List.sum_cons]
          exact Nat.add_le_add (F.on_le e) ih
      show (P.calm s x.fan : Rat) * unitOf P.sheet.κ ≤ _
      rw [calm]
      generalize P.route.ruler.quiet (Route.gap (P.route.stop s) (P.route.stop x.fan.next)) * 2 ^ (P.sheet.κ - P.route.ruler.fine) +
        (P.nearOf s x.fan).toll = z at sum
      rcases Nat.le_total z (2 ^ P.sheet.κ) with h | h
      · rw [cast_sub h]
        refine Rat.le_trans ?_ le
        grind
      · rw [Nat.sub_eq_zero_of_le h]
        exact (Rat.zero_mul _).symm ▸ pos

/-! ### The weights -/

omit F in
theorem le_of_eq {x y : Rat} (h : x = y) : x ≤ y := h ▸ Rat.le_refl

omit F in
/-- One of the two conditions for the weights, in whole numbers. -/
theorem weigh {lo hi g σ k : Nat} {A B K : Rat} (hK : 0 < K)
    (h : ((lo : Rat) * (A * K) + hi * (B * K)) * ((2 ^ k : Nat) : Rat) ≤ g * K * ((2 ^ σ : Nat) : Rat)) :
    (lo : Rat) * unitOf σ * A + hi * unitOf σ * B ≤ g * unitOf k := by
  have h : ((lo * A + hi * B) * ((2 ^ k : Nat) : Rat)) * K ≤ (g * ((2 ^ σ : Nat) : Rat)) * K := by
    have a : ((lo : Rat) * (A * K) + hi * (B * K)) * ((2 ^ k : Nat) : Rat) = ((lo * A + hi * B) * ((2 ^ k : Nat) : Rat)) * K := by grind
    have b : (g : Rat) * K * ((2 ^ σ : Nat) : Rat) = (g * ((2 ^ σ : Nat) : Rat)) * K := by grind
    rwa [a, b] at h
  have h := Route.mul_le_cancel hK h
  have us := unitOf_mul σ
  have ut := unitOf_mul k
  have h := Rat.mul_le_mul_of_nonneg_right h (Rat.mul_nonneg (Rat.le_of_lt (unitOf_pos σ)) (Rat.le_of_lt (unitOf_pos k)))
  generalize ((2 ^ k : Nat) : Rat) = T at *
  generalize ((2 ^ σ : Nat) : Rat) = S at *
  generalize unitOf k = t at *
  generalize unitOf σ = s at *
  have a : (lo * A + hi * B) * T * (s * t) = ((lo : Rat) * s * A + hi * s * B) * (T * t) := by grind
  have b : (g : Rat) * S * (s * t) = g * t * (S * s) := by grind
  rwa [a, b, us, ut, Rat.mul_one, Rat.mul_one] at h

omit F in
/-- The product of the probabilities of up to three marks. -/
theorem prod_eq {ms : List Nat} (few : ms.length ≤ 3) : wgt P.μ ms = P.prod ms * unitOf (3 * P.sheet.κ) := by
  have one := unitOf_mul P.sheet.κ
  have three : unitOf (3 * P.sheet.κ) = unitOf P.sheet.κ * unitOf P.sheet.κ * unitOf P.sheet.κ := by
    rw [show 3 * P.sheet.κ = P.sheet.κ + P.sheet.κ + P.sheet.κ by omega, Route.unit_mul, Route.unit_mul]
  have two : ((2 ^ (2 * P.sheet.κ) : Nat) : Rat) = ((2 ^ P.sheet.κ : Nat) : Rat) * ((2 ^ P.sheet.κ : Nat) : Rat) := by
    rw [show 2 * P.sheet.κ = P.sheet.κ + P.sheet.κ by omega, Nat.pow_add, Rat.natCast_mul]
  match ms, few with
  | [], _ => rw [wgt, prod]; exact (unitOf_mul _).symm
  | [a], _ => simp only [wgt, prod, Rat.natCast_mul, μ]; rw [three, two]; grind
  | [a, b], _ => simp only [wgt, prod, Rat.natCast_mul, μ]; rw [three]; grind
  | [a, b, c], _ => simp only [wgt, prod, Rat.natCast_mul, μ]; rw [three]; grind

omit F in
theorem weighed_of {x G : Rat} (pos : 0 < x) (le : x ≤ G) : 0 < G⁻¹ ∧ x * G⁻¹ ≤ 1 := by
  have g : 0 < G := Std.lt_of_lt_of_le pos le
  have i := Rat.inv_pos.2 g
  refine ⟨i, ?_⟩
  have := Rat.mul_le_mul_of_nonneg_right le (Rat.le_of_lt i)
  rwa [Rat.mul_inv_cancel _ (Rat.ne_of_gt g)] at this

/-- **The weights of the runs are small enough.** -/
theorem Facts.weighed (s : Nat) {r : Step} (hr : r ∈ (P.told s).steps) : Plan.Weighed P.route.lanes (r.leg P.μ) := by
  obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hr
  obtain ⟨hg, hl⟩ := item_mem hx
  have G := (F.route.stop s).fans _ hg
  obtain ⟨_, ⟨_, few⟩, turn, _⟩ := G.lots _ hl
  have I := F.item hx
  have few : x.pick.marks.length ≤ 3 := by
    have := congrArg List.length I.marks
    rw [List.length_map, List.length_map] at this
    split at this
    · omega
    · rw [List.length_tail] at this; omega
  have h := I.weigh
  simp only [weighOk, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq] at h
  obtain ⟨⟨some, gap⟩, own⟩ := h
  have K : (0 : Rat) < (((P.route.num * P.route.den) ^ (2 * P.route.mid) : Nat) : Rat) :=
    Rat.natCast_pos.2 (Nat.pow_pos (Nat.mul_pos F.route.num F.route.den))
  let i : Int := (x.lot.turn : Int) - P.route.mid
  have ok := F.route.lanes_ok
  have u3 : unitOf (3 * P.sheet.κ) = unitOf P.sheet.κ * unitOf P.sheet.κ * unitOf P.sheet.κ := by
    rw [show 3 * P.sheet.κ = P.sheet.κ + P.sheet.κ + P.sheet.κ by omega, Route.unit_mul, Route.unit_mul]
  have u5 : unitOf (5 * P.sheet.κ) = unitOf P.sheet.κ * unitOf (3 * P.sheet.κ) * unitOf P.sheet.κ := by
    rw [show 5 * P.sheet.κ = P.sheet.κ + 3 * P.sheet.κ + P.sheet.κ by omega, Route.unit_mul, Route.unit_mul]
  have other : wgt P.μ x.pick.others = P.twin x.pick.others * unitOf P.sheet.κ := by
    rcases I.partner with ⟨o, _⟩ | ⟨c, o, _⟩ <;> rw [o]
    · rw [wgt]; exact (unitOf_mul _).symm
    · rw [wgt, wgt, Rat.mul_one]; rfl
  -- the two products in whole numbers
  have asGap : (x.pick.lo * unitOf (P.drop s x.fan)) * P.route.ratio ^ i + (x.pick.hi * unitOf (P.drop s x.fan)) * P.route.ratio ^ (i + 1) ≤
      x.pick.gap * unitOf P.sheet.κ * wgt P.μ x.pick.others * (P.calm s x.fan * unitOf P.sheet.κ) := by
    have a := F.route.power_eq (i := P.route.mid + x.lot.turn) (by omega)
    have b := F.route.power_eq (i := P.route.mid + x.lot.turn + 1) (by omega)
    rw [show ((P.route.mid + x.lot.turn : Nat) : Int) - (2 * P.route.mid : Nat) = i by omega] at a
    rw [show ((P.route.mid + x.lot.turn + 1 : Nat) : Int) - (2 * P.route.mid : Nat) = i + 1 by omega] at b
    rw [other]
    generalize P.twin x.pick.others = o at gap ⊢
    have key := weigh (g := x.pick.gap * o * P.calm s x.fan) (k := 3 * P.sheet.κ) (σ := P.drop s x.fan) (lo := x.pick.lo) (hi := x.pick.hi)
      (A := P.route.ratio ^ i) (B := P.route.ratio ^ (i + 1)) K (by
        rw [← a, ← b]
        rw [show x.pick.gap * o * (P.calm s x.fan * (P.route.num * P.route.den) ^ (2 * P.route.mid) * 2 ^ P.drop s x.fan) =
          x.pick.gap * o * P.calm s x.fan * (P.route.num * P.route.den) ^ (2 * P.route.mid) * 2 ^ P.drop s x.fan by
            simp only [Nat.mul_assoc]] at gap
        exact_mod_cast gap)
    refine Rat.le_trans key (le_of_eq ?_)
    rw [Rat.natCast_mul, Rat.natCast_mul, u3]; grind
  have asOwn : (x.pick.lo * unitOf (P.drop s x.fan)) * P.route.ratio ^ (-i) + (x.pick.hi * unitOf (P.drop s x.fan)) *
      P.route.ratio ^ (-(i + 1)) ≤ x.pick.own * unitOf P.sheet.κ * wgt P.μ x.pick.marks * (P.calm s x.fan * unitOf P.sheet.κ) := by
    have a := F.route.power_eq (i := 3 * P.route.mid - x.lot.turn) (by omega)
    have b := F.route.power_eq (i := 3 * P.route.mid - x.lot.turn - 1) (by omega)
    rw [show ((3 * P.route.mid - x.lot.turn : Nat) : Int) - (2 * P.route.mid : Nat) = -i by omega] at a
    rw [show ((3 * P.route.mid - x.lot.turn - 1 : Nat) : Int) - (2 * P.route.mid : Nat) = -(i + 1) by omega] at b
    have key := weigh (g := x.pick.own * P.prod x.pick.marks * P.calm s x.fan) (k := 5 * P.sheet.κ) (σ := P.drop s x.fan)
      (lo := x.pick.lo) (hi := x.pick.hi) (A := P.route.ratio ^ (-i)) (B := P.route.ratio ^ (-(i + 1))) K (by
        rw [← a, ← b]
        rw [show x.pick.own * P.prod x.pick.marks * (P.calm s x.fan * (P.route.num * P.route.den) ^ (2 * P.route.mid) *
          2 ^ P.drop s x.fan) = x.pick.own * P.prod x.pick.marks * P.calm s x.fan * (P.route.num * P.route.den) ^ (2 * P.route.mid) *
            2 ^ P.drop s x.fan by simp only [Nat.mul_assoc]] at own
        exact_mod_cast own)
    refine Rat.le_trans key (le_of_eq ?_)
    rw [Rat.natCast_mul, Rat.natCast_mul, prod_eq few, u5]; grind
  -- the left sides are positive
  have unit := unitOf_pos (P.drop s x.fan)
  have lo : 0 ≤ (x.pick.lo : Rat) * unitOf (P.drop s x.fan) := cast_nonneg _ _
  have hi : 0 ≤ (x.pick.hi : Rat) * unitOf (P.drop s x.fan) := cast_nonneg _ _
  have pos (j j' : Int) : 0 < (x.pick.lo * unitOf (P.drop s x.fan)) * P.route.ratio ^ j +
      (x.pick.hi * unitOf (P.drop s x.fan)) * P.route.ratio ^ j' := by
    have p : 0 < P.route.ratio ^ j := ok.pos j
    have p' : 0 < P.route.ratio ^ j' := ok.pos j'
    have a := Rat.mul_nonneg lo (Rat.le_of_lt p)
    have b := Rat.mul_nonneg hi (Rat.le_of_lt p')
    rcases Nat.eq_zero_or_pos x.pick.lo with z | z
    · have := Rat.mul_pos (Rat.mul_pos (Rat.natCast_pos.2 (show 0 < x.pick.hi by omega)) unit) p'
      exact Std.lt_of_lt_of_le this (by grind)
    · have := Rat.mul_pos (Rat.mul_pos (Rat.natCast_pos.2 z) unit) p
      exact Std.lt_of_lt_of_le this (by grind)
  obtain ⟨a, b⟩ := weighed_of (pos _ _) asGap
  obtain ⟨c, d⟩ := weighed_of (pos _ _) asOwn
  exact ⟨lo, hi, a, c, b, d⟩

/-- **The numbers of a certificate are what the lower end for every decoder needs.** -/
theorem Facts.weights : Told.Weights P.sheet.grid P.told P.edge P.on P.lam P.sib P.level P.μ P.sheet.π P.route.lanes :=
  ⟨F.route.lanes_ok, F.marking, F.shared, F.sited, fun s _ hr => F.weighed s hr⟩

/-! ### One run for all choices of its marks -/

omit F in
theorem rsum_zip {α β : Type} (f : α → Rat) : ∀ (l : List α) (m : List β), l.length = m.length → rsum (l.zip m) (fun x => f x.1) = rsum l f
  | [], _, _ => by simp
  | a :: l, [], h => by simp at h
  | a :: l, b :: m, h => by rw [List.zip_cons_cons, rsum_cons, rsum_cons, rsum_zip f l m (by simpa using h)]

/-- **Each run of the route has as weights the sums over the choices of its marks.** -/
theorem Facts.merges (calm : Nat → Fan → Lot → Nat) : P.told.Merges (P.route.plan calm) := fun s A B => by
  have G := (F.gates s).1
  show rsum ((P.items s).map (P.step s)) _ = rsum ((P.route.stop s).fans.flatMap fun f => f.lots.map (P.route.leg calm s f)) _
  rw [rsum_map, items, rsum_flatMap, rsum_flatMap]
  let U (f : Fan) := unitOf (P.drop s f)
  let V (f : Fan) (l : Lot) : Rat := l.lo * U f * A l.arcs f.next ((l.turn : Int) - P.route.mid) +
    l.hi * U f * B l.arcs f.next ((l.turn : Int) - P.route.mid)
  refine Eq.trans (rsum_congr (g := fun x => rsum x.1.lots (V x.1)) fun x hx => ?_)
    ((rsum_zip (fun f => rsum f.lots (V f)) _ _ G.length).trans (rsum_congr fun f _ => by rw [rsum_map]; rfl))
  have Q := G.fans x hx
  simp only [fanOk, Bool.and_eq_true, List.all_eq_true, Nat.beq_eq] at Q
  obtain ⟨⟨⟨len, _⟩, _⟩, lots⟩ := Q
  rw [rsum_flatMap]
  refine Eq.trans (rsum_congr (g := fun y => V x.1 y.1) fun y hy => ?_) (rsum_zip (V x.1) _ _ len)
  obtain ⟨⟨lo, hi⟩, _⟩ := lots y hy
  rw [rsum_map]
  show rsum y.2 (fun p => p.lo * U x.1 * A y.1.arcs x.1.next ((y.1.turn : Int) - P.route.mid) +
    p.hi * U x.1 * B y.1.arcs x.1.next ((y.1.turn : Int) - P.route.mid)) = _
  simp only [V]
  rw [← lo, ← hi]
  generalize y.2 = l
  induction l with
  | nil => simp only [rsum_nil, List.map_nil, List.sum_nil]; rw [show ((0 : Nat) : Rat) = 0 from rfl]; grind
  | cons p l ih =>
    rw [rsum_cons, ih]
    simp only [List.map_cons, List.sum_cons, Rat.natCast_add]; grind

end

end Pool
end Grid
end LerProof
