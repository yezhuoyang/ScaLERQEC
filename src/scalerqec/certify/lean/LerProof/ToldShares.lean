import LerProof.ToldRoute
/-!
# What the checks of the shares say

`Pool.Facts` collects the checks, and `Pool.Facts.shared` says that the walks of a certificate have shares as the lower end for every
decoder needs them.
-/
namespace LerProof
open DecoderProof
namespace Grid
namespace Pool
open Tables (cut)
variable {P : Pool}

/-! ### Small numbers -/

theorem same_eq : ∀ {l m : List Nat}, same l m = true → l = m
  | [], [], _ => rfl
  | [], _ :: _, h => by simp [same] at h
  | _ :: _, [], h => by simp [same] at h
  | a :: l, b :: m, h => by
    rw [same, Bool.and_eq_true, Nat.beq_eq] at h
    rw [h.1, same_eq h.2]

theorem named_some {h e : Nat} : named h = some e ↔ h = e + 1 := by
  cases h with
  | zero => simp [named]
  | succ h => simp [named]

theorem named_none {h : Nat} : named h = none ↔ h = 0 := by
  cases h with
  | zero => simp [named]
  | succ h => simp [named]

theorem named_inj {h k : Nat} (e : named h = named k) : h = k := by
  cases h <;> cases k <;> simp [named] at e ⊢ <;> exact e

theorem pairKey_comm (u v : Nat) : pairKey u v = pairKey v u := by
  rw [pairKey, pairKey]
  rcases Nat.lt_trichotomy u v with h | h | h
  · rw [show Nat.ble u v = true from Nat.ble_eq_true_of_le (Nat.le_of_lt h),
      show Nat.ble v u = false from Bool.eq_false_iff.2 fun e => Nat.not_lt_of_le (Nat.le_of_ble_eq_true e) h]; rfl
  · rw [h]
  · rw [show Nat.ble v u = true from Nat.ble_eq_true_of_le (Nat.le_of_lt h),
      show Nat.ble u v = false from Bool.eq_false_iff.2 fun e => Nat.not_lt_of_le (Nat.le_of_ble_eq_true e) h]; rfl

/-- Numbers that grow from each one to the next are different. -/
theorem grow_inj {f : Nat → Nat} {n : Nat} (h : ∀ j, j + 1 < n → f j < f (j + 1)) {i j : Nat} (hi : i < n) (hj : j < n) (e : f i = f j) :
    i = j := by
  have less : ∀ k i, i + k + 1 < n → f i < f (i + k + 1) := fun k => by
    induction k with
    | zero => exact fun i hi => h i hi
    | succ k ih => exact fun i hi => Nat.lt_trans (ih i (by omega)) (h (i + k + 1) (by omega))
  rcases Nat.lt_trichotomy i j with lt | eq | lt
  · have := less (j - i - 1) i (by omega)
    rw [show i + (j - i - 1) + 1 = j by omega] at this; omega
  · exact eq
  · have := less (i - j - 1) j (by omega)
    rw [show j + (i - j - 1) + 1 = i by omega] at this; omega

theorem part_le (i : Nat) : P.part i ≤ 2 ^ P.sheet.κ := by
  rw [part]
  cases h : Nat.ble (P.parts.get i) (2 ^ P.sheet.κ) with
  | true => exact Nat.le_of_ble_eq_true h
  | false => exact Nat.le_refl _

theorem cast_nonneg (x k : Nat) : 0 ≤ (x : Rat) * unitOf k := Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (unitOf_pos _))

theorem cast_le {x y : Nat} (k : Nat) (h : x ≤ y) : (x : Rat) * unitOf k ≤ y * unitOf k :=
  Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 h) (Rat.le_of_lt (unitOf_pos _))

theorem cast_sub {κ x : Nat} (h : x ≤ 2 ^ κ) : ((2 ^ κ - x : Nat) : Rat) * unitOf κ = 1 - x * unitOf κ := by
  have one := unitOf_mul κ
  obtain ⟨y, hy⟩ := Nat.exists_eq_add_of_le h
  rw [hy, Rat.natCast_add] at one
  rw [show 2 ^ κ - x = y by omega]; grind

/-! ### The facts of a door -/

/-- What the checks say. -/
structure Facts (P : Pool) : Prop where
  route : P.route.Facts
  sheet : P.sheet.Facts
  ruler : P.route.ruler.Facts
  pos : 0 < P.route.count
  gate : ∀ s < P.route.count, P.gateOk s = true
  crew : ∀ i < P.crewCount, P.crewOk i (P.crews.get i) = true
  bonds : P.bondsOk = true
  marks : P.marksOk = true

/-- What the check of a door says. -/
structure GateFacts (P : Pool) (s : Nat) : Prop where
  crew : (P.route.stop s).team < P.crewCount
  code : (P.crew s).place = (P.route.stop s).place ∧ (P.crew s).back = (P.route.stop s).back ∧ (P.crew s).hold = (P.route.stop s).hold
  last : (P.route.stop s).place = P.sheet.n → (P.crew s).members.length ≤ 1 ∧ (P.crew s).held = 0
  length : (P.route.stop s).fans.length = (P.table s).length
  fans : ∀ x ∈ (P.route.stop s).fans.zip (P.table s), P.fanOk s x = true
  items : ∀ x ∈ P.items s, P.itemOk s x = true

theorem mem_items {s : Nat} {x : Item} : x ∈ P.items s ↔ ∃ L, (x.fan, L) ∈ (P.route.stop s).fans.zip (P.table s) ∧
    ∃ ps, (x.lot, ps) ∈ x.fan.lots.zip L ∧ x.pick ∈ ps := by
  simp only [items, List.mem_flatMap, List.mem_map, Prod.exists]
  constructor
  · rintro ⟨f, L, h, l, ps, h', p, hp, rfl⟩; exact ⟨L, h, ps, h', hp⟩
  · rintro ⟨L, h, ps, h', hp⟩; exact ⟨_, L, h, _, ps, h', _, hp, rfl⟩

theorem item_mem {s : Nat} {x : Item} (h : x ∈ P.items s) : x.fan ∈ (P.route.stop s).fans ∧ x.lot ∈ x.fan.lots := by
  obtain ⟨L, h, ps, h', _⟩ := mem_items.1 h
  exact ⟨(List.of_mem_zip h).1, (List.of_mem_zip h').1⟩

section
variable (F : P.Facts)
include F

theorem Facts.gates (s : Nat) : P.GateFacts s ∧ (s < P.route.count → s ∈ P.sib s) := by
  have good (s : Nat) (hs : s < P.route.count) : P.GateFacts s ∧ s ∈ P.sib s := by
    have h := F.gate s hs
    simp only [gateOk, Bool.and_eq_true, Bool.or_eq_true, Bool.not_eq_true', Nat.beq_eq, Nat.blt_eq, Nat.ble_eq, List.all_eq_true] at h
    obtain ⟨⟨⟨⟨⟨⟨⟨⟨a, b⟩, c⟩, d⟩, m⟩, l⟩, n⟩, f⟩, i⟩ := h
    refine ⟨⟨d, ⟨a, b, c⟩, fun e => ?_, n, f, i⟩, ?_⟩
    · exact l.resolve_left fun h => by rw [e, Nat.beq_refl] at h; exact absurd h (by decide)
    · obtain ⟨x, hx, e⟩ := List.any_eq_true.1 m
      exact (Nat.eq_of_beq_eq_true e).symm ▸ hx
  rcases Nat.lt_or_ge s P.route.count with hs | hs
  · exact ⟨(good s hs).1, fun _ => (good s hs).2⟩
  · refine ⟨?_, fun h => absurd h (Nat.not_lt_of_le hs)⟩
    have G := (good 0 F.pos).1
    have over : Nat.blt s P.route.count = false := Bool.eq_false_iff.2 fun e => by rw [Nat.blt_eq] at e; omega
    have stop : P.route.stop s = P.route.stop 0 := by
      rw [Route.stop, over, cond_false, Route.stop]; cases Nat.blt 0 P.route.count <;> rfl
    have table : P.table s = P.table 0 := by
      rw [table, over, cond_false, table]; cases Nat.blt 0 P.route.count <;> rfl
    have crew : P.crew s = P.crew 0 := by rw [Pool.crew, Pool.crew, stop]
    have fans := F.route.empty s hs
    have none : ∀ x, x ∉ (P.route.stop s).fans.zip (P.table s) := fun x h => by rw [fans] at h; simp at h
    refine ⟨stop ▸ G.crew, by rw [crew, stop]; exact G.code, by rw [crew, stop]; exact G.last, by rw [stop, table]; exact G.length,
      fun x h => absurd h (none x), fun x h => ?_⟩
    obtain ⟨L, h, _⟩ := mem_items.1 h
    exact absurd h (none _)

/-- What the check of a crew says. -/
structure CrewFacts (P : Pool) (i : Nat) (C : Crew) : Prop where
  small : ((P.gang C).map fun x => x.pick.gap).sum < 2 ^ (P.sheet.κ + 12)
  next : i + 1 < P.crewCount → C.code < (P.crews.get (i + 1)).code
  members : ∀ s ∈ C.members, s < P.route.count ∧ (P.route.stop s).team = i
  nears : C.nears.Pairwise fun N N' => pairKey N.one N.two < pairKey N'.one N'.two
  near : ∀ N ∈ C.nears, P.nearOk C N = true
  kinds : ∀ j, j + 1 < C.count → C.kinds.get j < C.kinds.get (j + 1)
  most : ∀ j < C.count, cut (P.sheet.κ + 12)
    ((P.gang C).map fun x => x.pick.gap * 2 ^ ((P.sheet.κ + 12) * x.pick.kind)).sum j ≤ P.most (C.kinds.get j)

theorem Facts.crews {i : Nat} (hi : i < P.crewCount) : P.CrewFacts i (P.crews.get i) := by
  have h := F.crew i hi
  simp only [crewOk, Bool.and_eq_true, Bool.or_eq_true, Nat.beq_eq, Nat.blt_eq, Nat.ble_eq, List.all_eq_true, List.mem_range] at h
  obtain ⟨⟨⟨⟨⟨a, b⟩, c⟩, d⟩, e⟩, f⟩ := h
  exact ⟨a, fun h => b.resolve_left (by omega), c, Route.climbs_pairwise d, e, fun j hj => ((f j (by omega)).1).resolve_left (by omega),
    fun j hj => (f j hj).2⟩

theorem Facts.crew_facts (s : Nat) : P.CrewFacts (P.route.stop s).team (P.crew s) := F.crews (F.gates s).1.crew

/-- The doors of a crew. -/
theorem Facts.sib_same {t s : Nat} (hs : s ∈ P.sib t) : s < P.route.count ∧ P.crew s = P.crew t ∧
    (P.route.stop s).place = (P.route.stop t).place := by
  obtain ⟨lt, e⟩ := (F.crew_facts t).members s hs
  have c : P.crew s = P.crew t := by rw [Pool.crew, e]; rfl
  exact ⟨lt, c, by rw [← (F.gates s).1.code.1, ← (F.gates t).1.code.1, c]⟩

/-- Doors with the same place, turn, hold and edge are of one crew. -/
theorem Facts.crew_unique {s t : Nat} (place : (P.route.stop s).place = (P.route.stop t).place)
    (back : (P.route.stop s).back = (P.route.stop t).back) (hold : (P.route.stop s).hold = (P.route.stop t).hold)
    (held : (P.crew s).held = (P.crew t).held) : P.crew s = P.crew t := by
  have G := (F.gates s).1
  have G' := (F.gates t).1
  have code : (P.crews.get (P.route.stop s).team).code = (P.crews.get (P.route.stop t).team).code := by
    show (P.crew s).code = (P.crew t).code
    rw [Crew.code, Crew.code, G.code.1, G.code.2.1, G.code.2.2, G'.code.1, G'.code.2.1, G'.code.2.2, place, back, hold, held]
  have := grow_inj (f := fun i => (P.crews.get i).code) (n := P.crewCount) (fun j hj => (F.crews (by omega)).next hj) G.crew G'.crew code
  rw [Pool.crew, this]; rfl

end

/-! ### The choices of a run -/

/-- What the check of a choice says. -/
structure ItemFacts (P : Pool) (s : Nat) (x : Item) : Prop where
  marks : x.pick.marks.map P.edge = (if (P.crew s).held = 0 then x.lot.arcs else x.lot.arcs.tail).map fun a => some a.edge
  partner : (x.pick.others = [] ∧ (P.crew x.fan.next).held = 0 ∧ (∀ m ∈ x.pick.marks, P.eventNo m = 0) ∧
      x.pick.own ≤ P.lead (P.crew s).held x.pick.marks) ∨
    ∃ c, x.pick.others = [c] ∧ P.eventNo c ≠ 0 ∧
      (x.pick.marks.map P.eventNo).filter (fun o => !Nat.beq o 0) = [P.eventNo c] ∧
      (P.edgeNo c = 0 ∧ (P.crew x.fan.next).held = 0 ∧ c ∈ (P.nearOf s x.fan).marks ∨
        P.edgeNo c ≠ 0 ∧ (P.crew x.fan.next).held = P.edgeNo c) ∧
      x.pick.link < P.bondCount ∧ (P.bonds.get x.pick.link).key = P.bondKey (Nat.beq (P.crew s).held 0) x.pick.marks ∧
      x.pick.own * 2 ^ P.sheet.κ ≤ shareOf c (P.bonds.get x.pick.link).picks * P.lead (P.crew s).held x.pick.marks
  kind : x.pick.kind < (P.crew s).count ∧
    (P.crew s).kinds.get x.pick.kind = kindKey (P.crew x.fan.next).held (P.route.stop x.fan.next) x.pick.others
  weigh : P.weighOk s x = true

theorem Facts.item (F : P.Facts) {s : Nat} {x : Item} (hx : x ∈ P.items s) : P.ItemFacts s x := by
  have h := (F.gates s).1.items x hx
  simp only [itemOk, Bool.and_eq_true, Nat.beq_eq, Nat.blt_eq] at h
  obtain ⟨⟨⟨⟨names, bond⟩, kind⟩, key⟩, weigh⟩ := h
  refine ⟨?_, ?_, ⟨kind, key⟩, weigh⟩
  · have e := congrArg (List.map named) (same_eq names)
    rw [List.map_map, List.map_map] at e
    have none : ((P.crew s).held = 0) = (Nat.beq (P.crew s).held 0 = true) := by rw [Nat.beq_eq]
    rw [show P.edge = named ∘ P.edgeNo from rfl, e]
    cases c : Nat.beq (P.crew s).held 0 with
    | true => rw [if_pos (none ▸ c)]; rfl
    | false => rw [if_neg (none ▸ by rw [c]; decide)]; rfl
  · simp only [bondOk] at bond
    split at bond
    · next e =>
      simp only [Bool.and_eq_true, Nat.beq_eq, Nat.ble_eq, List.all_eq_true] at bond
      exact Or.inl ⟨e, bond.1.1, bond.1.2, bond.2⟩
    · next c e =>
      simp only [Bool.and_eq_true, Nat.beq_eq, Nat.ble_eq, Nat.blt_eq, Bool.not_eq_true'] at bond
      obtain ⟨⟨⟨⟨⟨event, even⟩, place⟩, link⟩, key'⟩, le⟩ := bond
      refine Or.inr ⟨c, e, Sheet.beq_false event, same_eq even, ?_, link, key', le⟩
      cases h : Nat.beq (P.edgeNo c) 0 with
      | true =>
        rw [h, cond_true, Bool.and_eq_true, Nat.beq_eq] at place
        obtain ⟨m, hm, e⟩ := List.any_eq_true.1 place.2
        exact Or.inl ⟨Nat.eq_of_beq_eq_true h, place.1, (Nat.eq_of_beq_eq_true e).symm ▸ hm⟩
      | false =>
        rw [h, cond_false, Nat.beq_eq] at place
        exact Or.inr ⟨Sheet.beq_false h, place⟩
    · exact absurd bond (by decide)

/-! ### The classes of the gaps -/

theorem sum_map_le {α : Type} {l : List α} {f g : α → Nat} (h : ∀ a ∈ l, f a ≤ g a) : (l.map f).sum ≤ (l.map g).sum := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons a l ih =>
    have := h a (by simp)
    have := ih fun b hb => h b (by simp [hb])
    simp only [List.map_cons, List.sum_cons]; omega

theorem sum_zero {α : Type} (l : List α) : (l.map fun _ => 0).sum = 0 := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.map_cons, List.sum_cons, ih]

/-- The class of the gap of a run. -/
noncomputable def keyOf (P : Pool) (x : Item) : Nat := kindKey (P.crew x.fan.next).held (P.route.stop x.fan.next) x.pick.others

section
variable (F : P.Facts)
include F

theorem Facts.class_le (t key : Nat) :
    ((P.gang (P.crew t)).map fun x => if P.keyOf x = key then x.pick.gap else 0).sum ≤ P.most key := by
  have C := F.crew_facts t
  have kind : ∀ x ∈ P.gang (P.crew t), x.pick.kind < (P.crew t).count ∧ (P.crew t).kinds.get x.pick.kind = P.keyOf x := fun x hx => by
    obtain ⟨s, hs, hx⟩ := List.mem_flatMap.1 hx
    have := (F.item hx).kind
    rwa [(F.sib_same (t := t) hs).2.1] at this
  by_cases ex : ∃ j, j < (P.crew t).count ∧ (P.crew t).kinds.get j = key
  · obtain ⟨j, hj, e⟩ := ex
    have le := C.most j hj
    rw [Route.cut_sum C.small, e] at le
    refine Nat.le_trans (sum_map_le fun x hx => ?_) le
    by_cases k : P.keyOf x = key
    · have : x.pick.kind = j := grow_inj C.kinds (kind x hx).1 hj ((kind x hx).2.trans (k.trans e.symm))
      rw [if_pos k, if_pos this]; exact Nat.le_refl _
    · rw [if_neg k]; exact Nat.zero_le _
  · refine Nat.le_trans (sum_map_le (g := fun _ => 0) fun x hx => ?_) (by rw [sum_zero]; exact Nat.zero_le _)
    rw [if_neg fun k => ex ⟨_, (kind x hx).1, (kind x hx).2.trans k⟩]; exact Nat.le_refl _

/-- The shares in a class, over all runs that leave the doors of a crew. -/
theorem Facts.class_sum (t key : Nat) (g : Step → Rat)
    (h : ∀ s ∈ P.sib t, ∀ x ∈ P.items s, g (P.step s x) ≤ ((if P.keyOf x = key then x.pick.gap else 0 : Nat) : Rat) * unitOf P.sheet.κ) :
    rsum (P.sib t) (fun s => rsum (P.told s).steps g) ≤ P.most key * unitOf P.sheet.κ := by
  have all : rsum (P.gang (P.crew t)) (fun x => ((if P.keyOf x = key then x.pick.gap else 0 : Nat) : Rat) * unitOf P.sheet.κ) ≤ _ :=
    rsum_le_sum fun x _ => Rat.le_refl
  refine Rat.le_trans ?_ (Rat.le_trans all (cast_le _ (F.class_le t key)))
  rw [gang, rsum_flatMap]
  refine rsum_le fun s hs => ?_
  show rsum ((P.items s).map (P.step s)) g ≤ _
  rw [rsum_map]
  exact rsum_le fun x hx => h s hs x hx

/-! ### The next doors -/

omit F in
private theorem pairwise_zip {α β : Type} {R : α → α → Prop} {l : List α} (h : l.Pairwise R) (m : List β) :
    (l.zip m).Pairwise fun a b => R a.1 b.1 := by
  induction l generalizing m with
  | nil => simp
  | cons a l ih => cases m with
    | nil => simp
    | cons b m =>
      obtain ⟨h1, h2⟩ := List.pairwise_cons.1 h
      exact List.pairwise_cons.2 ⟨fun x hx => h1 x.1 (List.of_mem_zip hx).1, ih h2 m⟩

/-- Runs with the same arcs and marks lead to different doors. -/
theorem Facts.apart (s : Nat) : (P.items s).Pairwise fun x y => x.lot.arcs = y.lot.arcs → x.pick.marks = y.pick.marks →
    x.pick.others = y.pick.others → x.fan.next ≠ y.fan.next := by
  have G := (F.gates s).1
  have S := F.route.stop s
  rw [items, List.pairwise_flatMap]
  refine ⟨fun a ha => ?_, ?_⟩
  · have Q := G.fans a ha
    simp only [fanOk, Bool.and_eq_true] at Q
    have order := Route.climbs_pairwise Q.1.2
    have flat : ((a.1.lots.zip a.2).flatMap fun y => y.2.map (⟨a.1, y.1, ·⟩ : Pick → Item)) =
        ((a.1.lots.zip a.2).flatMap fun y => y.2.map fun p => (y.1, p)).map fun y => ⟨a.1, y.1, y.2⟩ := by
      rw [List.map_flatMap]
      exact congrArg (List.flatMap · _) (funext fun y => by rw [List.map_map]; rfl)
    rw [flat, List.pairwise_map]
    refine order.imp fun {p q} lt arcs marks others => ?_
    have : itemCode p = itemCode q := by
      rw [itemCode, itemCode, pickCode, pickCode, show p.1.arcs = q.1.arcs from arcs, show p.2.marks = q.2.marks from marks,
        show p.2.others = q.2.others from others]
    omega
  · refine (pairwise_zip S.apart (P.table s)).imp fun {a b} lt x hx y hy _ _ _ => ?_
    obtain ⟨_, _, hx⟩ := List.mem_flatMap.1 hx
    obtain ⟨_, _, rfl⟩ := List.mem_map.1 hx
    obtain ⟨_, _, hy⟩ := List.mem_flatMap.1 hy
    obtain ⟨_, _, rfl⟩ := List.mem_map.1 hy
    exact Nat.ne_of_lt lt

/-- The edge for which the next door asks is that of the partner. -/
theorem Facts.next_held {s : Nat} {x : Item} (hx : x ∈ P.items s) :
    (P.crew x.fan.next).held = match x.pick.others with
      | [] => 0
      | c :: _ => P.edgeNo c := by
  rcases (F.item hx).partner with ⟨o, h, _⟩ | ⟨c, o, _, _, h, _⟩
  · rw [o, h]
  · rw [o]
    rcases h with ⟨e, h, _⟩ | ⟨_, h⟩
    · rw [h]; exact e.symm
    · exact h

/-- Runs with the same arcs and partner lead to doors of one crew. -/
theorem Facts.next_same {s : Nat} {x y : Item} (hx : x ∈ P.items s) (hy : y ∈ P.items s) (arcs : x.lot.arcs = y.lot.arcs)
    (others : x.pick.others = y.pick.others) : y.fan.next ∈ P.sib x.fan.next := by
  obtain ⟨hf, hl⟩ := item_mem hx
  obtain ⟨hf', hl'⟩ := item_mem hy
  have G := (F.route.stop s).fans _ hf
  have G' := (F.route.stop s).fans _ hf'
  obtain ⟨some, path, fl, _, _, _, back⟩ := Route.path_ok F.sheet (G.lots _ hl).1
  obtain ⟨_, path', fl', _, _, _, back'⟩ := Route.path_ok F.sheet (G'.lots _ hl').1
  rw [← arcs] at path' fl' back'
  have place := path_end path path'
  have turn : (P.route.stop x.fan.next).back = (P.route.stop y.fan.next).back := by
    cases h : x.lot.arcs.getLast? with
    | none => exact absurd (List.getLast?_eq_none_iff.1 h) some
    | some a => exact (back a h).trans (back' a h).symm
  have hold : (P.route.stop x.fan.next).hold = (P.route.stop y.fan.next).hold := by
    have := fl.symm.trans fl'
    rcases G.hold with ⟨z, h⟩ | ⟨z, _, h⟩ <;> rcases G'.hold with ⟨z', h'⟩ | ⟨z', _, h'⟩ <;> omega
  have held : (P.crew x.fan.next).held = (P.crew y.fan.next).held := by rw [F.next_held hx, F.next_held hy, others]
  have crew := F.crew_unique place turn hold held
  show y.fan.next ∈ (P.crew x.fan.next).members
  rw [crew]
  refine (F.gates _).2 (Nat.lt_trans G'.next ?_)
  rcases Nat.lt_or_ge s P.route.count with h | h
  · exact h
  · rw [F.route.empty s h] at hf; exact absurd hf List.not_mem_nil

omit F in
theorem rsum_ite {α : Type} (l : List α) (p : α → Prop) [DecidablePred p] (f : α → Rat) :
    rsum l (fun a => if p a then f a else 0) = rsum (l.filter fun a => decide (p a)) f := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [rsum_cons, ih, List.filter_cons]
    by_cases h : p a
    · rw [if_pos h, if_pos (decide_eq_true h), rsum_cons]
    · rw [if_neg h, if_neg (by simpa using h), Rat.zero_add]

/-- What the runs with the same arcs, marks and partner leave for the rest. -/
theorem Facts.next_le (s : Nat) (p : List Arc) (ms o : List Nat) {V : Nat → Rat} (nonneg : ∀ t, 0 ≤ V t)
    (one : ∀ t, rsum (P.sib t) V ≤ 1) :
    rsum (P.items s) (fun x => if x.lot.arcs = p ∧ x.pick.marks = ms ∧ x.pick.others = o then V x.fan.next else 0) ≤ 1 := by
  rw [rsum_ite]
  let L := (P.items s).filter fun x => decide (x.lot.arcs = p ∧ x.pick.marks = ms ∧ x.pick.others = o)
  show rsum L _ ≤ 1
  have mem : ∀ x ∈ L, x ∈ P.items s ∧ x.lot.arcs = p ∧ x.pick.marks = ms ∧ x.pick.others = o := fun x hx => by
    obtain ⟨a, b⟩ := List.mem_filter.1 hx; exact ⟨a, of_decide_eq_true b⟩
  have nodup : (L.map fun x => x.fan.next).Nodup := by
    rw [List.nodup_iff_pairwise_ne, List.pairwise_map]
    refine List.Pairwise.imp_of_mem (fun {x y} hx hy h => ?_) ((F.apart s).filter _)
    obtain ⟨_, a, b, c⟩ := mem x hx
    obtain ⟨_, a', b', c'⟩ := mem y hy
    exact h (a.trans a'.symm) (b.trans b'.symm) (c.trans c'.symm)
  cases e : L with
  | nil => exact (by decide : (0 : Rat) ≤ 1)
  | cons x₀ _ =>
    have h₀ := mem x₀ (by rw [e]; simp)
    rw [← e]
    refine Rat.le_trans (rsum_image (fun x : Item => x.fan.next) nonneg nodup fun x hx => Or.inr ?_) (one x₀.fan.next)
    have h := mem x hx
    exact F.next_same h₀.1 h.1 (h₀.2.1.trans h.2.1.symm) (h₀.2.2.2.trans h.2.2.2.symm)

/-- What the check of the runs to a door says. -/
theorem Facts.fan_ok {s : Nat} {x : Item} (hx : x ∈ P.items s) :
    ((P.crew x.fan.next).held = 0 → P.nearOf s x.fan ∈ (P.crew s).nears ∧
      ((P.nearOf s x.fan).one = (P.route.stop x.fan.next).place ∧ (P.nearOf s x.fan).two = (P.route.stop x.fan.next).ahead ∨
        (P.nearOf s x.fan).one = (P.route.stop x.fan.next).ahead ∧ (P.nearOf s x.fan).two = (P.route.stop x.fan.next).place)) ∧
      ((P.crew s).held ≠ 0 → ∃ a l, x.lot.arcs = a :: l ∧ a.edge + 1 = (P.crew s).held) := by
  obtain ⟨L, h, ps, h', _⟩ := mem_items.1 hx
  have Q := (F.gates s).1.fans _ h
  simp only [fanOk, Bool.and_eq_true, Bool.or_eq_true, List.all_eq_true, Nat.beq_eq, Nat.blt_eq, Bool.not_eq_true'] at Q
  obtain ⟨⟨⟨_, near⟩, _⟩, lots⟩ := Q
  refine ⟨fun e => ?_, fun ne => ?_⟩
  · obtain ⟨slot, pair⟩ := near.resolve_left fun h => by rw [e] at h; exact absurd h (by decide)
    refine ⟨?_, pair⟩
    rw [nearOf, e, Nat.beq_refl, cond_true, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem slot, Option.getD_some]
    exact List.getElem_mem slot
  · have q := (lots _ h').2.resolve_left ne
    cases c : x.lot.arcs with
    | nil => rw [c] at q; exact absurd q Bool.false_ne_true
    | cons a l => rw [c] at q; exact ⟨a, l, rfl, Nat.eq_of_beq_eq_true q⟩

omit F in
theorem climb_unique {α : Type} {f : α → Nat} {l : List α} (h : l.Pairwise fun a b => f a < f b) {a b : α} (ha : a ∈ l) (hb : b ∈ l)
    (e : f a = f b) : a = b := by
  induction l with
  | nil => simp at ha
  | cons c l ih =>
    obtain ⟨h1, h2⟩ := List.pairwise_cons.1 h
    rcases List.mem_cons.1 ha with p | p <;> rcases List.mem_cons.1 hb with q | q
    · rw [p, q]
    · have := h1 b q; rw [← p] at this; omega
    · have := h1 a p; rw [← q] at this; omega
    · exact ih h2 p q

omit F in
theorem lead_eq (held : Nat) (ms : List Nat) : (P.lead held ms : Rat) * unitOf P.sheet.κ = Told.rest P.lam (named held) ms := by
  have one : ((2 ^ P.sheet.κ : Nat) : Rat) * unitOf P.sheet.κ = 1 := unitOf_mul _
  cases held with
  | zero =>
    rw [Told.rest.eq_def, show named 0 = none from rfl, if_pos rfl, lead.eq_def, Nat.beq_refl, cond_true]
    cases ms with
    | nil => exact one
    | cons m l => exact cast_sub (P.part_le m)
  | succ e =>
    rw [Told.rest.eq_def, if_neg (by simp [named]), lead.eq_def, show Nat.beq (e + 1) 0 = false from rfl, cond_false]
    exact one

omit F in
theorem share_le (c : Nat) (l : List (Nat × Nat)) : (shareOf c l : Rat) ≤ rsum l fun q => if q.1 = c then (q.2 : Rat) else 0 := by
  induction l with
  | nil => exact Rat.le_refl
  | cons q l ih =>
    have pos : 0 ≤ rsum l fun q => if q.1 = c then (q.2 : Rat) else 0 := rsum_nonneg fun q _ => by
      split
      · exact Rat.natCast_nonneg
      · exact Rat.le_refl
    rw [shareOf, rsum_cons]
    cases h : Nat.beq q.1 c with
    | true => rw [cond_true, if_pos (Nat.eq_of_beq_eq_true h)]; grind
    | false => rw [cond_false, if_neg (Sheet.beq_false h)]; grind

omit F in
theorem rsum_snd (l : List (Nat × Nat)) : rsum l (fun q => (q.2 : Rat)) = (l.map Prod.snd).sum := by
  induction l with
  | nil => rfl
  | cons q l ih => rw [rsum_cons, ih, List.map_cons, List.sum_cons, Rat.natCast_add]

omit F in
theorem bond_le {x y z l U V : Rat} (unit : V * U = 1) (pos : 0 ≤ U) (nonneg : 0 ≤ l) (le : x * V ≤ y * l) (up : y ≤ z) :
    x * U ≤ z * (l * U * U) := by
  have a := Rat.mul_le_mul_of_nonneg_right le (Rat.mul_nonneg pos pos)
  have b := Rat.mul_le_mul_of_nonneg_right up (Rat.mul_nonneg (Rat.mul_nonneg nonneg pos) pos)
  rw [show x * V * (U * U) = x * U by grind] at a
  grind

/-- The partners of a mark, with their shares. -/
theorem Facts.bond (s : Nat) (ms : List Nat) : ∃ Q : List (Nat × Nat), (Q.map Prod.snd).sum ≤ 2 ^ P.sheet.κ ∧
    ∀ x ∈ P.items s, x.pick.marks = ms → ∀ c, x.pick.others = [c] →
      x.pick.own * 2 ^ P.sheet.κ ≤ shareOf c Q * P.lead (P.crew s).held ms := by
  have B := F.bonds
  simp only [bondsOk, List.all_eq_true, List.mem_range, Bool.and_eq_true, Bool.or_eq_true, Nat.beq_eq, Nat.blt_eq, Nat.ble_eq] at B
  by_cases ex : ∃ j, j < P.bondCount ∧ (P.bonds.get j).key = P.bondKey (Nat.beq (P.crew s).held 0) ms
  · obtain ⟨j, hj, e⟩ := ex
    refine ⟨_, (B j hj).2, fun x hx m c o => ?_⟩
    rcases (F.item hx).partner with ⟨o', _⟩ | ⟨c', o', _, _, _, link, key, le⟩
    · rw [o] at o'; exact absurd o' (by simp)
    · obtain rfl : c = c' := by rw [o] at o'; simpa using o'
      rw [m] at key le
      rwa [grow_inj (f := fun j => (P.bonds.get j).key) (fun j hj => ((B j (by omega)).1).resolve_left (by omega)) link hj
        (key.trans e.symm)] at le
  · refine ⟨[], Nat.zero_le _, fun x hx m c o => ?_⟩
    rcases (F.item hx).partner with ⟨o', _⟩ | ⟨_, _, _, _, _, link, key, _⟩
    · rw [o] at o'; exact absurd o' (by simp)
    · exact absurd ⟨_, link, m ▸ key⟩ ex

/-- **The shares of a run of its own part.** -/
theorem Facts.split (s : Nat) (p : List Arc) (ms : List Nat) (V : Nat → Rat) (nonneg : ∀ t, 0 ≤ V t) (one : ∀ t, rsum (P.sib t) V ≤ 1) :
    rsum (P.items s) (fun x => if x.lot.arcs = p ∧ x.pick.marks = ms then x.pick.own * unitOf P.sheet.κ * V x.fan.next else 0) ≤
      P.lead (P.crew s).held ms * unitOf P.sheet.κ := by
  let U := unitOf P.sheet.κ
  have U0 : 0 ≤ U := Rat.le_of_lt (unitOf_pos _)
  have L0 := cast_nonneg (P.lead (P.crew s).held ms) P.sheet.κ
  have unit : ((2 ^ P.sheet.κ : Nat) : Rat) * U = 1 := unitOf_mul _
  by_cases z : ∀ m ∈ ms, P.eventNo m = 0
  · refine Rat.le_trans (rsum_le (g := fun x => P.lead (P.crew s).held ms * U *
      if x.lot.arcs = p ∧ x.pick.marks = ms ∧ x.pick.others = [] then V x.fan.next else 0) fun x hx => ?_) ?_
    · show _ ≤ (P.lead (P.crew s).held ms : Rat) * U * if x.lot.arcs = p ∧ x.pick.marks = ms ∧ x.pick.others = [] then V x.fan.next else 0
      by_cases h : x.lot.arcs = p ∧ x.pick.marks = ms
      · rw [if_pos h]
        rcases (F.item hx).partner with ⟨o, _, _, le⟩ | ⟨c, _, ev, even, _⟩
        · rw [if_pos ⟨h.1, h.2, o⟩]
          exact Rat.mul_le_mul_of_nonneg_right (cast_le _ (h.2 ▸ le)) (nonneg _)
        · have : P.eventNo c ∈ (x.pick.marks.map P.eventNo).filter fun o => !Nat.beq o 0 := by rw [even]; simp
          obtain ⟨m, hm, e⟩ := List.mem_map.1 (List.mem_filter.1 this).1
          exact absurd (e ▸ z m (h.2 ▸ hm)) ev
      · rw [if_neg h, if_neg fun q => h ⟨q.1, q.2.1⟩, Rat.mul_zero]; exact Rat.le_refl
    · rw [rsum_mul]
      refine Rat.le_trans (Rat.mul_le_mul_of_nonneg_left (F.next_le s p ms [] nonneg one) L0) ?_
      rw [Rat.mul_one]; exact Rat.le_refl
  · obtain ⟨Q, total, bond⟩ := F.bond s ms
    refine Rat.le_trans (rsum_le (g := fun x => rsum Q fun q => P.lead (P.crew s).held ms * U * (q.2 * U) *
      if x.lot.arcs = p ∧ x.pick.marks = ms ∧ x.pick.others = [q.1] then V x.fan.next else 0) fun x hx => ?_) ?_
    · by_cases h : x.lot.arcs = p ∧ x.pick.marks = ms
      · rw [if_pos h]
        rcases (F.item hx).partner with ⟨_, _, none, _⟩ | ⟨c, o, _⟩
        · exact absurd (h.2 ▸ none) z
        · have le := Rat.natCast_le_natCast.2 (bond x hx h.2 c o)
          rw [Rat.natCast_mul, Rat.natCast_mul] at le
          have own := bond_le unit U0 Rat.natCast_nonneg le (share_le c Q)
          refine Rat.le_trans (Rat.mul_le_mul_of_nonneg_right own (nonneg _)) ?_
          rw [Rat.mul_assoc, Rat.mul_comm, ← rsum_mul]
          refine rsum_le fun q _ => ?_
          by_cases e : q.1 = c
          · rw [if_pos e, if_pos ⟨h.1, h.2, by rw [o, e]⟩]; grind
          · rw [if_neg e, Rat.mul_zero, if_neg fun k => e (by rw [o] at k; simpa using k.2.2.symm), Rat.mul_zero]; exact Rat.le_refl
      · rw [if_neg h]
        refine rsum_nonneg fun q _ => ?_
        rw [if_neg fun q => h ⟨q.1, q.2.1⟩, Rat.mul_zero]; exact Rat.le_refl
    · rw [rsum_comm]
      refine Rat.le_trans (rsum_le (g := fun q => P.lead (P.crew s).held ms * U * U * q.2) fun q _ => ?_) ?_
      · rw [rsum_mul]
        have q0 : (0 : Rat) ≤ P.lead (P.crew s).held ms * U * (q.2 * U) := Rat.mul_nonneg L0 (cast_nonneg _ _)
        have := Rat.mul_le_mul_of_nonneg_left (F.next_le s p ms [q.1] nonneg one) q0
        grind
      · rw [rsum_mul, rsum_snd]
        have := Rat.mul_le_mul_of_nonneg_left (Rat.natCast_le_natCast.2 total) (Rat.mul_nonneg L0 U0)
        rwa [Rat.mul_assoc _ U ((2 ^ P.sheet.κ : Nat) : Rat), Rat.mul_comm U, unit, Rat.mul_one] at this

/-- **The shares are shares.** -/
theorem Facts.shared : Told.Shared P.sheet.grid P.told P.edge P.lam P.sib where
  nonneg s r hr := by
    obtain ⟨x, _, rfl⟩ := List.mem_map.1 hr
    exact ⟨cast_nonneg _ _, cast_nonneg _ _⟩
  unit i := ⟨cast_nonneg _ _, by
    have := cast_le P.sheet.κ (P.part_le i)
    have one : ((2 ^ P.sheet.κ : Nat) : Rat) * unitOf P.sheet.κ = 1 := unitOf_mul _
    rwa [one] at this⟩
  marks s r hr := by
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hr
    show x.pick.marks.map P.edge = (if named (P.crew s).held = none then x.lot.arcs else x.lot.arcs.tail).map _
    rw [(F.item hx).marks]
    by_cases h : (P.crew s).held = 0
    · rw [if_pos h, if_pos (named_none.2 h)]
    · rw [if_neg h, if_neg fun e => h (named_none.1 e)]
  first s e he r hr a ha := by
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hr
    have he := named_some.1 he
    obtain ⟨b, l, arcs, eq⟩ := (F.fan_ok hx).2 (by omega)
    have ha : x.lot.arcs.head? = some a := ha
    rw [arcs, List.head?_cons, Option.some.injEq] at ha
    rw [← ha]; omega
  same t s hs := (F.sib_same hs).2.2
  last t h := ⟨((F.gates t).1.last h).1, named_none.2 ((F.gates t).1.last h).2⟩
  split s p ms V nonneg one := by
    show rsum ((P.items s).map (P.step s)) _ ≤ Told.rest P.lam (named (P.crew s).held) ms
    rw [rsum_map, ← lead_eq]
    exact F.split s p ms V nonneg one
  linked t m := by
    refine Rat.le_trans (F.class_sum t (2 * m + 1) _ fun s _ x hx => ?_) ?_
    · by_cases h : (P.told (P.step s x).next).held ≠ none ∧ (P.step s x).others = [m]
      · have held : (P.crew x.fan.next).held ≠ 0 := fun e => h.1 (named_none.2 e)
        have o : x.pick.others = [m] := h.2
        have key : P.keyOf x = 2 * m + 1 := by
          rw [keyOf, kindKey.eq_def, show Nat.beq (P.crew x.fan.next).held 0 = false from Bool.eq_false_iff.2 fun e =>
            held (Nat.eq_of_beq_eq_true e), cond_false, o]; rfl
        rw [if_pos h, if_pos key]; exact Rat.le_refl
      · rw [if_neg h]; exact cast_nonneg _ _
    · rw [most, show (2 * m + 1) % 2 = 1 by omega, show (2 * m + 1) / 2 = m by omega]; exact Rat.le_refl
  link s r hr e he := by
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hr
    have he : (P.crew x.fan.next).held = e + 1 := named_some.1 he
    rcases (F.item hx).partner with ⟨_, h, _⟩ | ⟨c, o, _, _, h, _⟩
    · omega
    · refine ⟨c, o, ?_⟩
      rcases h with ⟨_, h, _⟩ | ⟨_, h⟩
      · omega
      · exact named_some.2 (h.symm.trans he)
  plain t u v c := by
    have one : ((2 ^ P.sheet.κ : Nat) : Rat) * unitOf P.sheet.κ = 1 := unitOf_mul _
    let key := 2 * (pairKey u v * 2 ^ 20 + otherKey c)
    refine Rat.le_trans (F.class_sum t key _ fun s _ x hx => ?_) ?_
    · split
      · next h =>
        obtain ⟨held, pair, o⟩ := h
        have held : (P.crew x.fan.next).held = 0 := named_none.1 held
        have o : x.pick.others = c := o
        have pair : pairKey (P.route.stop x.fan.next).place (P.route.stop x.fan.next).ahead = pairKey u v := by
          rcases pair with ⟨a, b⟩ | ⟨a, b⟩
          · rw [show (P.route.stop x.fan.next).place = u from a, show (P.route.stop x.fan.next).ahead = v from b]
          · rw [show (P.route.stop x.fan.next).place = v from a, show (P.route.stop x.fan.next).ahead = u from b, pairKey_comm]
        have : P.keyOf x = key := by rw [keyOf, kindKey.eq_def, held, Nat.beq_refl, cond_true, pair, o]
        rw [if_pos this]; exact Rat.le_refl
      · exact cast_nonneg _ _
    · rw [most, show key % 2 = 0 by omega, Nat.beq_refl, cond_true, one]; exact Rat.le_refl
  few s r hr := by
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hr
    show x.pick.others.length ≤ 1
    rcases (F.item hx).partner with ⟨o, _⟩ | ⟨c, o, _⟩ <;> rw [o] <;> simp
  near t s hs s' hs' r hr r' hr' held held' pair i hi := by
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hr
    obtain ⟨x', hx', rfl⟩ := List.mem_map.1 hr'
    have held : (P.crew x.fan.next).held = 0 := named_none.1 held
    have held' : (P.crew x'.fan.next).held = 0 := named_none.1 held'
    obtain ⟨mem, q⟩ := (F.fan_ok hx).1 held
    obtain ⟨mem', q'⟩ := (F.fan_ok hx').1 held'
    have crew := (F.sib_same hs).2.1
    have crew' := (F.sib_same hs').2.1
    have hi : i ∈ x.pick.others := hi
    have key : pairKey (P.nearOf s x.fan).one (P.nearOf s x.fan).two = pairKey (P.nearOf s' x'.fan).one (P.nearOf s' x'.fan).two := by
      have a : pairKey (P.nearOf s x.fan).one (P.nearOf s x.fan).two =
          pairKey (P.route.stop x.fan.next).place (P.route.stop x.fan.next).ahead := by
        rcases q with ⟨a, b⟩ | ⟨a, b⟩ <;> rw [a, b]; exact pairKey_comm _ _
      have b : pairKey (P.nearOf s' x'.fan).one (P.nearOf s' x'.fan).two =
          pairKey (P.route.stop x'.fan.next).place (P.route.stop x'.fan.next).ahead := by
        rcases q' with ⟨a, b⟩ | ⟨a, b⟩ <;> rw [a, b]; exact pairKey_comm _ _
      rw [a, b]
      rcases pair with ⟨a, b⟩ | ⟨a, b⟩
      · rw [show (P.route.stop x.fan.next).place = (P.route.stop x'.fan.next).place from a,
          show (P.route.stop x.fan.next).ahead = (P.route.stop x'.fan.next).ahead from b]
      · rw [show (P.route.stop x.fan.next).place = (P.route.stop x'.fan.next).ahead from a,
          show (P.route.stop x.fan.next).ahead = (P.route.stop x'.fan.next).place from b, pairKey_comm]
    rw [crew] at mem
    rw [crew'] at mem'
    have same := climb_unique (F.crew_facts t).nears mem mem' key
    show i ∈ (P.nearOf s' x'.fan).marks
    rw [← same]
    rcases (F.item hx).partner with ⟨o, _⟩ | ⟨c, o, _, _, h, _⟩
    · rw [o] at hi; simp at hi
    · rw [o, List.mem_singleton] at hi
      rcases h with ⟨_, _, h⟩ | ⟨ne, h⟩
      · exact hi ▸ h
      · exact absurd (h.symm.trans held) ne

end

end Pool
end Grid
end LerProof
