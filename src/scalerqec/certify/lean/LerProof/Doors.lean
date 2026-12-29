import LerProof.Rules
import LerProof.Classes
/-!
# The doors of a certificate

`Route` has the doors and runs of a certificate as data.  `Route.plan` is the plan that they stand for, and the checks here say that it is
one: the runs fit to the doors, the shares have the sum 1, and the weights of the lanes are small enough.
-/
namespace LerProof
open DecoderProof
namespace Grid
open Tables (cut)

/-- A run. -/
structure Lot where
  arcs : List Arc
  /-- The norm for the gaps inside, in units of `2 ^ -κ`. -/
  own : Nat
  /-- The lanes that the run shifts, plus `mid`, and the weights of the two lanes. -/
  turn : Nat
  lo : Nat
  hi : Nat
  /-- The number of its last two arcs among the tails of the next door, if it has more than one. -/
  tail : Nat

/-- The runs from a door to another one. -/
structure Fan where
  next : Nat
  /-- The number of sideways arcs in each run. -/
  flat : Nat
  /-- The norm of the gap, in units of `2 ^ -κ`. -/
  norm : Nat
  /-- The number of the place and turn of the next door among those of the team. -/
  slot : Nat
  /-- The numbers of the forms of the gap and of the runs, for the prices, and that of the gap in `ins` of the next door and in `outs` of
  this one. -/
  form : Nat
  run : Nat
  kin : Nat
  kout : Nat
  lots : List Lot

/-- A door. -/
structure Stop where
  place : Nat
  back : Nat
  ahead : Nat
  hold : Nat
  team : Nat
  /-- The numbers of the door are in units of `2 ^ -exp`. -/
  exp : Nat
  fans : List Fan
  /-- The other ends of the gaps that stop at the door and of those that start there, in classes: a place, and the one that may stand in
  for it. -/
  ins : List (List (Nat × Nat))
  outs : List (List (Nat × Nat))
  /-- The last two arcs of the longer runs to this door. -/
  tails : Tree (Arc × Arc)
  tailCount : Nat
instance : Inhabited Arc := ⟨⟨0, 0, 0⟩⟩
instance : Inhabited Fan := ⟨⟨0, 0, 0, 0, 0, 0, 0, 0, []⟩⟩
instance : Inhabited Stop := ⟨⟨0, 0, 0, 0, 0, 0, [], [], [], .leaf, 0⟩⟩

/-- The doors that differ only by the arc that leaves them. -/
structure Team where
  place : Nat
  back : Nat
  hold : Nat
  members : List Nat
  /-- The places and turns of the next doors. -/
  slots : List (Nat × Nat)
instance : Inhabited Team := ⟨⟨0, 0, 0, [], []⟩⟩

/-- A number for the place, the turn behind it and the hold of a team, in their order. -/
def Team.code (T : Team) : Nat := (T.place * 2 ^ 20 + T.back) * 4 + T.hold

instance : Inhabited (Tree Nat) := ⟨.leaf⟩

structure Route where
  ruler : Ruler
  /-- The doors, each one behind those to which it leads.  The door 0 is at the far side. -/
  stops : Tree Stop
  count : Nat
  teams : Tree Team
  crews : Nat
  /-- The sums of the odds of the runs from a place with a hold (`3 * place + hold`), by the places where they stop. -/
  norms : Tree (Tree Nat)
  /-- The lanes: `ratio = num / den`, shifts between `-mid` and `mid`, and the units of the weights. -/
  num : Nat
  den : Nat
  mid : Nat
  base : Nat
  /-- The values of the lanes at the far side, with `wide` bits each. -/
  wide : Nat
  lasts : Nat

namespace Route
variable (R : Route)

abbrev sheet : Sheet := R.ruler.sheet

noncomputable def stop (s : Nat) : Stop := R.stops.get (bif Nat.blt s R.count then s else 0)
noncomputable def team (t : Nat) : Team := R.teams.get t

/-- The sum of the odds of the runs that stop at `z`. -/
noncomputable def look (z : Nat) (t : Tree Nat) : Nat := t.get z

/-- The norm of a gap from the place `x` with the hold `h` to an arc between `u` and `v`. -/
noncomputable def normN (x h u v : Nat) : Nat :=
  (bif Nat.beq u x || Nat.beq v x then 2 ^ R.sheet.κ else 0) + look u (R.norms.get (3 * x + h)) +
    (bif Nat.beq u v then 0 else look v (R.norms.get (3 * x + h))) + 1

noncomputable def norm (x h u v : Nat) : Rat := R.normN x h u v * unitOf R.sheet.κ

/-- The product of some numbers of the edges, as if there were three of them. -/
def prod (f : Nat → Nat) (κ : Nat) : List Arc → Nat
  | [] => 2 ^ (3 * κ)
  | [a] => f a.edge * 2 ^ (2 * κ)
  | [a, b] => f a.edge * f b.edge * 2 ^ κ
  | a :: b :: c :: _ => f a.edge * f b.edge * f c.edge

/-- The gap between two doors. -/
def gap (s t : Stop) : Gap := ⟨s.place, s.back, t.place, t.ahead⟩

/-- `calm s f` is a limit for the prices of the edges that have to be quiet beside a run. -/
noncomputable def leg (calm : Nat → Fan → Lot → Nat) (s : Nat) (f : Fan) (l : Lot) : Leg where
  arcs := l.arcs
  next := f.next
  gapNorm := f.norm * unitOf R.sheet.κ
  ownNorm := l.own * unitOf R.sheet.κ
  rate := wgt R.sheet.π (edgesOf l.arcs) * ((2 ^ R.sheet.κ - calm s f l : Nat) * unitOf R.sheet.κ)
  shift := (l.turn : Int) - R.mid
  lo := l.lo * unitOf (R.base + (R.stop s).exp - (R.stop f.next).exp)
  hi := l.hi * unitOf (R.base + (R.stop s).exp - (R.stop f.next).exp)

noncomputable def legs (calm : Nat → Fan → Lot → Nat) (s : Nat) : List Leg :=
  (R.stop s).fans.flatMap fun f => f.lots.map (R.leg calm s f)

noncomputable def plan (calm : Nat → Fan → Lot → Nat) : Plan := fun s =>
  ⟨(R.stop s).place, (R.stop s).back, (R.stop s).ahead, (R.stop s).hold, R.legs calm s⟩

/-! ### The checks -/

/-- Does the arc rise? -/
def goesUp (a : Arc) : Bool := Nat.ble R.sheet.flats a.edge

/-- The arcs lead from `x` to `z` with `flat` sideways arcs, start with the turn `ahead`, and leave the turn `back`. -/
def pathOk (z back : Nat) : Nat → Nat → List Arc → Bool
  | _, _, [] => false
  | x, flat, [a] => Nat.blt a.edge R.sheet.m && R.sheet.known a && Nat.beq a.tail x && Nat.beq a.head z &&
      bif R.goesUp a then Nat.beq flat 0 && Nat.beq back a.head else Nat.beq flat 1 && Nat.beq back a.tail
  | x, flat, a :: b :: l => Nat.blt a.edge R.sheet.m && R.sheet.known a && Nat.beq a.tail x &&
      bif R.goesUp a then pathOk z back a.head flat (b :: l) else Nat.beq flat 1 && pathOk z back a.head 0 (b :: l)

/-- The product of the norms between the arcs of a run is small enough. -/
noncomputable def innerOk (h : Nat) (l : Lot) : Bool :=
  let mid (h : Nat) (b : Arc) : Nat := R.normN b.tail h b.tail (bif R.goesUp b then b.tail else b.head)
  let h' (h : Nat) (a : Arc) : Nat := bif R.goesUp a then h else 2
  match l.arcs with
  | [_] => Nat.ble (2 ^ R.sheet.κ) l.own
  | [a, b] => Nat.ble (mid (h' h a) b) l.own
  | [a, b, c] => Nat.ble (mid (h' h a) b * mid (h' (h' h a) b) c) (l.own * 2 ^ R.sheet.κ)
  | _ => false

/-- The weights of the two lanes: `power i` stands for the `i - 2 mid`-th power. -/
def power (i : Nat) : Nat := R.num ^ i * R.den ^ (4 * R.mid - i)

noncomputable def weighOk (calm : Nat → Fan → Lot → Nat) (s : Nat) (f : Fan) (l : Lot) : Bool :=
  let rate := prod R.sheet.price R.sheet.κ l.arcs * (2 ^ R.sheet.κ - calm s f l) * (R.num * R.den) ^ (2 * R.mid) *
    2 ^ (R.base + (R.stop s).exp - (R.stop f.next).exp)
  Nat.ble (l.turn + 1) (2 * R.mid) && Nat.blt 0 l.own &&
    Nat.ble ((l.lo * R.power (R.mid + l.turn) + l.hi * R.power (R.mid + l.turn + 1)) * f.norm * 2 ^ (3 * R.sheet.κ)) rate &&
      Nat.ble ((l.lo * R.power (3 * R.mid - l.turn) + l.hi * R.power (3 * R.mid - l.turn - 1)) * l.own * 2 ^ (3 * R.sheet.κ)) rate

/-- The arcs of a run in one number. -/
def codeOf (l : List Arc) : Nat := l.foldl (fun x a => (x * 2 ^ 20 + a.edge + 1) * 2 ^ 20 + a.head) 0

/-- The numbers grow along the list. -/
def climbs {α : Type} (f : α → Nat) : List α → Bool
  | [] => true
  | [_] => true
  | a :: b :: l => Nat.blt (f a) (f b) && climbs f (b :: l)

/-- The check of the runs from the door `s` to another one, as far as the prices need it.  The runs show that `flat` sideways arcs are
enough. -/
noncomputable def fanFits (s : Nat) (S : Stop) (f : Fan) : Bool :=
  let t := R.stop f.next
  Nat.blt f.next s && Nat.ble t.exp (R.base + S.exp) && !f.lots.isEmpty &&
    (bif Nat.beq f.flat 0 then Nat.beq t.hold (S.hold - 1)
      else Nat.beq S.hold 0 && Nat.beq t.hold 2 && Nat.blt 0 (R.sheet.grid.need S.place t.place)) &&
      f.lots.all fun l => R.pathOk t.place t.back S.place f.flat l.arcs && Nat.ble l.arcs.length 3 && Nat.ble (l.turn + 1) (2 * R.mid) &&
        match l.arcs with
        | [] => false
        | a :: _ => Nat.beq S.ahead (bif R.goesUp a then a.tail else a.head)

/-- The check of their shares. -/
noncomputable def fanNormed (calm : Nat → Fan → Lot → Nat) (s : Nat) (S : Stop) (T : Team) (f : Fan) : Bool :=
  let t := R.stop f.next
  Nat.ble (R.normN S.place S.hold t.place t.ahead) f.norm && climbs (fun l => codeOf l.arcs) f.lots &&
    (match T.slots[f.slot]? with
      | some p => Nat.beq p.1 t.place && Nat.beq p.2 t.ahead
      | none => false) &&
      f.lots.all fun l => R.innerOk (S.hold - 1) l && R.weighOk calm s f l

/-- The sum of the odds of the runs. -/
def oddsOf (S : Sheet) (f : Fan) : Nat := (f.lots.map fun l => prod S.odd S.κ l.arcs).sum

/-- The check of a door, as far as the prices need it. -/
noncomputable def stopFits (s : Nat) (S : Stop) : Bool :=
  let same (x : Nat) : Bool := Nat.beq x S.place ||
    Nat.blt S.place R.sheet.n && Nat.blt x R.sheet.n && Nat.beq (R.sheet.pos x).l (R.sheet.pos S.place).l
  Nat.ble S.place (R.sheet.n + 1) && same S.back && same S.ahead && (Nat.beq S.back S.place || Nat.beq S.hold 2) &&
    (Nat.beq S.ahead S.place || Nat.beq S.hold 0) && climbs Fan.next S.fans && S.fans.all (R.fanFits s S)

/-- The check of a door and of the shares of its runs. -/
noncomputable def stopOk (calm : Nat → Fan → Lot → Nat) (s : Nat) (S : Stop) : Bool :=
  let T := R.team S.team
  R.stopFits s S && (Nat.beq T.place S.place && Nat.beq T.back S.back && Nat.beq T.hold S.hold && Nat.blt S.team R.crews &&
    T.members.any (Nat.beq s) && (bif Nat.beq S.place R.sheet.n then Nat.ble T.members.length 1 else true) &&
      S.fans.all (R.fanNormed calm s S T))

/-- The runs that leave a team. -/
noncomputable def crew (T : Team) : List Fan := T.members.flatMap fun s => (R.stop s).fans

/-- A number for the place and the turn of a door. -/
def slotCode (p : Nat × Nat) : Nat := p.1 * 2 ^ 20 + p.2

/-- The odds in the lanes `j`, `j + 1`, ... of `all` are at most those of the places. -/
noncomputable def slotsOk (W all : Nat) (sums : Tree Nat) : Nat → List (Nat × Nat) → Bool
  | _, [] => true
  | j, p :: l => Nat.ble (cut W all j) (look p.1 sums * 2 ^ (2 * R.sheet.κ)) && force (j + 1) fun j => slotsOk W all sums j l

/-- The shares of the runs behind the doors of a team have the sum 1: `W` bits are enough for the sum of all odds. -/
noncomputable def teamOk (i : Nat) (T : Team) : Bool :=
  let W := 3 * R.sheet.κ + 10
  let all := ((R.crew T).map fun f => oddsOf R.sheet f * 2 ^ (W * f.slot)).sum
  Nat.blt ((R.crew T).map (oddsOf R.sheet)).sum (2 ^ W) && (Nat.beq (i + 1) R.crews || Nat.blt T.code (R.team (i + 1)).code) &&
    T.members.all (fun s => Nat.blt s R.count && Nat.beq (R.stop s).team i) &&
      climbs slotCode T.slots && R.slotsOk W all (R.norms.get (3 * T.place + T.hold)) 0 T.slots

/-- The value of the lane `j` at the far side, where `mid` stands for the lane 0. -/
def lastN (j : Nat) : Nat := cut R.wide R.lasts j

/-- The value is below both powers of the ratio. -/
noncomputable def lastOk (j : Nat) : Bool :=
  let k := (j - R.mid) + (R.mid - j)
  let e := (R.stop 0).exp
  Nat.ble (R.lastN j * R.num ^ k) (R.den ^ k * 2 ^ e) && Nat.ble (R.lastN j * R.den ^ k) (R.num ^ k * 2 ^ e)

/-- What is left to check when each door and each team is right. -/
noncomputable def ringOk : Bool :=
  Nat.blt 0 R.count && Nat.beq (R.stop 0).place R.sheet.n && Nat.blt 0 R.num && Nat.blt 0 R.den &&
    (List.range (2 * R.mid + 1)).all R.lastOk

/-! ### What the checks say -/

variable {R : Route} {calm : Nat → Fan → Lot → Nat}

theorem climbs_pairwise {α : Type} {f : α → Nat} {l : List α} (h : climbs f l = true) : l.Pairwise fun a b => f a < f b := by
  induction l with
  | nil => exact .nil
  | cons a l ih =>
    cases l with
    | nil => simp
    | cons b l =>
      simp only [climbs, Bool.and_eq_true, Nat.blt_eq] at h
      have rest := ih h.2
      refine List.pairwise_cons.2 ⟨fun c hc => ?_, rest⟩
      rcases List.mem_cons.1 hc with rfl | hc
      · exact h.1
      · exact Nat.lt_trans h.1 ((List.pairwise_cons.1 rest).1 c hc)

/-- What the check of the runs to a door says. -/
structure FanFacts (R : Route) (s : Nat) (f : Fan) : Prop where
  next : f.next < s
  exp : (R.stop f.next).exp ≤ R.base + (R.stop s).exp
  need : R.sheet.grid.need (R.stop s).place (R.stop f.next).place = f.flat
  hold : f.flat = 0 ∧ (R.stop f.next).hold = (R.stop s).hold - 1 ∨ f.flat ≠ 0 ∧ (R.stop s).hold = 0 ∧ (R.stop f.next).hold = 2
  lots : ∀ l ∈ f.lots, R.pathOk (R.stop f.next).place (R.stop f.next).back (R.stop s).place f.flat l.arcs = true ∧
    (l.arcs ≠ [] ∧ l.arcs.length ≤ 3) ∧ l.turn + 1 ≤ 2 * R.mid ∧
      ∀ a, l.arcs.head? = some a → (R.stop s).ahead = bif R.goesUp a then a.tail else a.head

/-- What the check of these runs says about the shares. -/
structure FanNorms (R : Route) (calm : Nat → Fan → Lot → Nat) (s : Nat) (f : Fan) : Prop where
  norm : R.normN (R.stop s).place (R.stop s).hold (R.stop f.next).place (R.stop f.next).ahead ≤ f.norm
  apart : f.lots.Pairwise fun l l' => codeOf l.arcs < codeOf l'.arcs
  slot : (R.team (R.stop s).team).slots[f.slot]? = some ((R.stop f.next).place, (R.stop f.next).ahead)
  lots : ∀ l ∈ f.lots, R.innerOk ((R.stop s).hold - 1) l = true ∧ R.weighOk calm s f l = true

/-- What the check of a door says. -/
structure StopFacts (R : Route) (s : Nat) : Prop where
  back : (R.stop s).back = (R.stop s).place ∨ (R.stop s).place < R.sheet.n ∧ (R.stop s).back < R.sheet.n ∧
    (R.sheet.pos (R.stop s).back).l = (R.sheet.pos (R.stop s).place).l
  ahead : (R.stop s).ahead = (R.stop s).place ∨ (R.stop s).place < R.sheet.n ∧ (R.stop s).ahead < R.sheet.n ∧
    (R.sheet.pos (R.stop s).ahead).l = (R.sheet.pos (R.stop s).place).l
  place : (R.stop s).place ≤ R.sheet.n + 1
  still : (R.stop s).back = (R.stop s).place ∨ (R.stop s).hold = 2
  held : (R.stop s).ahead = (R.stop s).place ∨ (R.stop s).hold = 0
  apart : (R.stop s).fans.Pairwise fun f f' => f.next < f'.next
  fans : ∀ f ∈ (R.stop s).fans, FanFacts R s f

/-- What the check of a door says about its team. -/
structure StopNorms (R : Route) (calm : Nat → Fan → Lot → Nat) (s : Nat) : Prop where
  team : (R.stop s).team < R.crews
  code : (R.team (R.stop s).team).place = (R.stop s).place ∧ (R.team (R.stop s).team).back = (R.stop s).back ∧
    (R.team (R.stop s).team).hold = (R.stop s).hold
  last : (R.stop s).place = R.sheet.n → (R.team (R.stop s).team).members.length ≤ 1
  fans : ∀ f ∈ (R.stop s).fans, FanNorms R calm s f

/-- What the checks say about the doors and the runs.  This is all that the prices need. -/
structure Facts (R : Route) : Prop where
  stop : ∀ s, StopFacts R s
  far : (R.stop 0).place = R.sheet.n
  num : 0 < R.num
  den : 0 < R.den
  last : ∀ j < 2 * R.mid + 1, R.lastOk j = true
  empty : ∀ s, R.count ≤ s → (R.stop s).fans = []

/-- What the checks say about the shares of the runs. -/
structure Norms (R : Route) (calm : Nat → Fan → Lot → Nat) : Prop where
  stop : ∀ s, StopNorms R calm s
  member : ∀ s < R.count, s ∈ (R.team (R.stop s).team).members
  team : ∀ i < R.crews, R.teamOk i (R.team i) = true

theorem path_ok (f : R.sheet.Facts) {z back : Nat} : ∀ {l : List Arc} {x flat : Nat}, R.pathOk z back x flat l = true →
    l ≠ [] ∧ R.sheet.grid.Path x l z ∧ R.sheet.grid.flats l = flat ∧ flat ≤ 1 ∧ (∀ a ∈ l, a.edge < R.sheet.m) ∧
      (∀ a ∈ l, R.sheet.grid.rises a = R.goesUp a) ∧ ∀ e, l.getLast? = some e → back = R.sheet.grid.rear e
  | [], _, _, h => by simp [pathOk] at h
  | [a], x, flat, h => by
    simp only [pathOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq] at h
    obtain ⟨⟨⟨⟨e, k⟩, t⟩, hd⟩, r⟩ := h
    obtain ⟨mem, up⟩ := f.known e k
    have up : R.sheet.grid.rises a = R.goesUp a := by rw [up, goesUp, Bool.eq_iff_iff]; simp
    refine ⟨by simp, ⟨mem, t, hd⟩, ?_, ?_, by simpa using e, by simpa using up, fun e' he' => ?_⟩
    · rw [Grid.flats, List.countP_cons, List.countP_nil, up]
      cases c : R.goesUp a <;> rw [c] at r <;> simp at r <;> simp [r]
    · cases c : R.goesUp a <;> rw [c] at r <;> simp at r <;> omega
    · simp only [List.getLast?_singleton, Option.some.injEq] at he'
      rw [← he', rear, up]
      cases c : R.goesUp a <;> rw [c] at r <;> simp at r <;> simp [r]
  | a :: b :: l, x, flat, h => by
    simp only [pathOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq] at h
    obtain ⟨⟨⟨e, k⟩, t⟩, r⟩ := h
    obtain ⟨mem, up⟩ := f.known e k
    have up : R.sheet.grid.rises a = R.goesUp a := by rw [up, goesUp, Bool.eq_iff_iff]; simp
    have one : R.sheet.grid.flats [a] = if R.goesUp a then 0 else 1 := by
      rw [Grid.flats, List.countP_cons, List.countP_nil, up]; cases R.goesUp a <;> rfl
    have done {k : Nat} (h : R.pathOk z back a.head k (b :: l) = true) (sum : (if R.goesUp a then 0 else 1) + k = flat) (small : flat ≤ 1) :
        a :: b :: l ≠ [] ∧ R.sheet.grid.Path x (a :: b :: l) z ∧ R.sheet.grid.flats (a :: b :: l) = flat ∧ flat ≤ 1 ∧
          (∀ c ∈ a :: b :: l, c.edge < R.sheet.m) ∧ (∀ c ∈ a :: b :: l, R.sheet.grid.rises c = R.goesUp c) ∧
            ∀ e, (a :: b :: l).getLast? = some e → back = R.sheet.grid.rear e := by
      obtain ⟨_, p, fl, _, es, us, bk⟩ := path_ok f h
      refine ⟨by simp, ⟨mem, t, p⟩, by rw [Ok.flats_cons, one, fl, sum], small, ?_, ?_, fun e he => bk e (by simpa using he)⟩
      · exact List.forall_mem_cons.2 ⟨e, es⟩
      · exact List.forall_mem_cons.2 ⟨up, us⟩
    cases c : R.goesUp a with
    | true =>
      rw [c, cond_true] at r
      exact done r (by simp [c]) (path_ok f r).2.2.2.1
    | false =>
      simp only [c, cond_false, Bool.and_eq_true, Nat.beq_eq] at r
      exact done r.2 (by simp [c, r.1]) (by omega)

theorem fan_facts (sheet : R.sheet.Facts) {s : Nat} {f : Fan} (h : R.fanFits s (R.stop s) f = true) : FanFacts R s f := by
  simp only [fanFits, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq] at h
  obtain ⟨⟨⟨⟨next, exp⟩, filled⟩, hold⟩, lots⟩ := h
  have each (l : Lot) (hl : l ∈ f.lots) := List.all_eq_true.1 lots l hl
  simp only [Bool.and_eq_true, Nat.ble_eq] at each
  have below : R.sheet.grid.need (R.stop s).place (R.stop f.next).place ≤ f.flat ∧ f.flat ≤ 1 := by
    obtain ⟨l, k, e⟩ : ∃ l k, f.lots = l :: k := by
      cases e : f.lots with
      | nil => rw [e] at filled; cases filled
      | cons l k => exact ⟨l, k, rfl⟩
    obtain ⟨_, path, fl, small, _⟩ := path_ok sheet (each l (by rw [e]; exact List.mem_cons_self)).1.1.1
    exact ⟨fl ▸ sheet.grid_ok.path_need path, small⟩
  have both : R.sheet.grid.need (R.stop s).place (R.stop f.next).place = f.flat ∧
      (f.flat = 0 ∧ (R.stop f.next).hold = (R.stop s).hold - 1 ∨ f.flat ≠ 0 ∧ (R.stop s).hold = 0 ∧ (R.stop f.next).hold = 2) := by
    cases c : Nat.beq f.flat 0 with
    | true =>
      rw [c, cond_true, Nat.beq_eq] at hold
      have := Nat.eq_of_beq_eq_true c
      exact ⟨by omega, Or.inl ⟨this, hold⟩⟩
    | false =>
      simp only [c, cond_false, Bool.and_eq_true, Nat.beq_eq, Nat.blt_eq] at hold
      exact ⟨by omega, Or.inr ⟨Sheet.beq_false c, hold.1⟩⟩
  refine ⟨next, exp, both.1, both.2, fun l hl => ?_⟩
  obtain ⟨⟨⟨p, few⟩, turn⟩, a⟩ := each l hl
  refine ⟨p, ⟨(path_ok sheet p).1, few⟩, turn, fun a' ha' => ?_⟩
  cases e : l.arcs with
  | nil => rw [e] at ha'; simp at ha'
  | cons b k =>
    rw [e] at ha' a
    cases ha'
    exact Nat.eq_of_beq_eq_true a

theorem fan_norms {s : Nat} {f : Fan} (h : R.fanNormed calm s (R.stop s) (R.team (R.stop s).team) f = true) : FanNorms R calm s f := by
  simp only [fanNormed, Bool.and_eq_true, Nat.ble_eq] at h
  obtain ⟨⟨⟨norm, apart⟩, slot⟩, lots⟩ := h
  refine ⟨norm, climbs_pairwise apart, ?_, fun l hl => Bool.and_eq_true_iff.1 (List.all_eq_true.1 lots l hl)⟩
  split at slot
  · rename_i p e
    simp only [Bool.and_eq_true, Nat.beq_eq] at slot
    rw [e]; exact congrArg some (Prod.ext slot.1 slot.2)
  · exact absurd slot (by decide)

theorem stop_facts (sheet : R.sheet.Facts) {s : Nat} (h : R.stopFits s (R.stop s) = true) : StopFacts R s := by
  simp only [stopFits, Bool.and_eq_true, Bool.or_eq_true, Nat.blt_eq, Nat.ble_eq, Nat.beq_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨place, back⟩, ahead⟩, still⟩, calm'⟩, apart⟩, fans⟩ := h
  exact ⟨back.imp id fun b => ⟨b.1.1, b.1.2, b.2⟩, ahead.imp id fun b => ⟨b.1.1, b.1.2, b.2⟩, place, still, calm', climbs_pairwise apart,
    fun f hf => fan_facts sheet (List.all_eq_true.1 fans f hf)⟩

theorem stop_norms {s : Nat} (h : R.stopOk calm s (R.stop s) = true) :
    StopNorms R calm s ∧ s ∈ (R.team (R.stop s).team).members := by
  simp only [stopOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq] at h
  obtain ⟨_, ⟨⟨⟨⟨⟨tp, tb⟩, th⟩, team⟩, mem⟩, last⟩, fans⟩ := h
  refine ⟨⟨team, ⟨tp, tb, th⟩, fun e => ?_, fun f hf => fan_norms (List.all_eq_true.1 fans f hf)⟩, ?_⟩
  · rw [e, Nat.beq_refl, cond_true, Nat.ble_eq] at last; exact last
  · obtain ⟨x, hx, e⟩ := List.any_eq_true.1 mem
    exact (Nat.eq_of_beq_eq_true e).symm ▸ hx

private theorem over {s : Nat} (hs : R.count ≤ s) : R.stop s = R.stop 0 := by
  have : Nat.blt s R.count = false := by
    cases c : Nat.blt s R.count with
    | false => rfl
    | true => have := (show s < R.count by simpa using c); omega
  rw [stop, this, cond_false, stop]; cases Nat.blt 0 R.count <;> rfl

/-- The facts for each number, from those for the doors. -/
theorem facts_of (ring : R.ringOk = true) (stops : ∀ s < R.count, StopFacts R s) : R.Facts := by
  simp only [ringOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq] at ring
  obtain ⟨⟨⟨⟨pos, far⟩, num⟩, den⟩, last⟩ := ring
  have none : (R.stop 0).fans = [] := by
    cases e : (R.stop 0).fans with
    | nil => rfl
    | cons f l => exact absurd ((stops 0 pos).fans f (by rw [e]; simp)).next (Nat.not_lt_zero _)
  refine ⟨fun s => ?_, far, num, den, fun j hj => List.all_eq_true.1 last j (List.mem_range.2 hj), fun s hs => by rw [over hs, none]⟩
  rcases Nat.lt_or_ge s R.count with hs | hs
  · exact stops s hs
  · obtain ⟨a, b, c, d, e, f, _⟩ := stops 0 pos
    have o := over hs
    refine ⟨by rwa [o], by rwa [o], by rwa [o], by rwa [o], by rwa [o], by rwa [o], fun f hf => ?_⟩
    rw [o, none] at hf; exact absurd hf List.not_mem_nil

theorem facts (sheet : R.sheet.Facts) (ring : R.ringOk = true) (stops : ∀ s < R.count, R.stopOk calm s (R.stop s) = true)
    (teams : ∀ i < R.crews, R.teamOk i (R.team i) = true) : R.Facts ∧ R.Norms calm := by
  have good (s : Nat) (hs : s < R.count) := stop_norms (stops s hs)
  have F := facts_of ring fun s hs => stop_facts sheet (Bool.and_eq_true_iff.1 (stops s hs)).1
  have pos : 0 < R.count := by
    simp only [ringOk, Bool.and_eq_true, Nat.blt_eq] at ring; exact ring.1.1.1.1
  refine ⟨F, fun s => ?_, fun s hs => (good s hs).2, teams⟩
  rcases Nat.lt_or_ge s R.count with hs | hs
  · exact (good s hs).1
  · obtain ⟨a, b, c, _⟩ := (good 0 pos).1
    have o := over hs
    refine ⟨by rwa [o], by rwa [o], by rwa [o], fun f hf => ?_⟩
    rw [F.empty s hs] at hf; exact absurd hf List.not_mem_nil

/-! ### The doors -/

theorem mem_legs {s : Nat} {r : Leg} (h : r ∈ R.legs calm s) : ∃ f ∈ (R.stop s).fans, ∃ l ∈ f.lots, r = R.leg calm s f l := by
  obtain ⟨f, hf, h⟩ := List.mem_flatMap.1 h
  obtain ⟨l, hl, e⟩ := List.mem_map.1 h
  exact ⟨f, hf, l, hl, e.symm⟩

theorem weights_nonneg {s : Nat} {r : Leg} (h : r ∈ R.legs calm s) : 0 ≤ r.lo ∧ 0 ≤ r.hi := by
  obtain ⟨f, _, l, _, rfl⟩ := mem_legs h
  have nonneg (x k : Nat) : 0 ≤ (x : Rat) * unitOf k := Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (unitOf_pos _))
  exact ⟨nonneg _ _, nonneg _ _⟩

/-- **The doors are doors.** -/
theorem Facts.door (F : R.Facts) (f : R.sheet.Facts) (s : Nat) : R.sheet.grid.DoorOk (R.plan calm) (R.plan calm s) := by
  have S := F.stop s
  have ends {x y : Nat} (px : x ≤ R.sheet.n + 1) (h : y = x ∨ x < R.sheet.n ∧ y < R.sheet.n ∧ (R.sheet.pos y).l = (R.sheet.pos x).l) :
      x = R.sheet.grid.near ∧ y = R.sheet.grid.near ∨ x = R.sheet.grid.far ∧ y = R.sheet.grid.far ∨
        x < R.sheet.grid.n ∧ y < R.sheet.grid.n ∧ R.sheet.grid.level y = R.sheet.grid.level x := by
    have en : R.sheet.grid.n = R.sheet.n := rfl
    have ef : R.sheet.grid.far = R.sheet.n := rfl
    have er : R.sheet.grid.near = R.sheet.n + 1 := rfl
    rcases h with rfl | ⟨a, b, c⟩
    · rcases Nat.lt_or_ge y R.sheet.n with h | h
      · exact Or.inr (Or.inr ⟨h, h, rfl⟩)
      · omega
    · refine Or.inr (Or.inr ⟨a, b, ?_⟩)
      rw [level_inner (show y < R.sheet.grid.n from b), level_inner (show x < R.sheet.grid.n from a)]; exact c
  refine ⟨ends S.place S.back, ends S.place S.ahead, S.still, S.held, fun r hr => ?_⟩
  obtain ⟨g, hg, l, hl, rfl⟩ := mem_legs hr
  have G := S.fans g hg
  obtain ⟨p, _, _, hd⟩ := G.lots l hl
  obtain ⟨some, path, fl, small, _, ups, back⟩ := path_ok f p
  refine ⟨some, path, G.need.trans fl.symm, ?_, back, fun e he => ?_⟩
  · have a : (R.leg calm s g l).arcs = l.arcs := rfl
    rw [a, fl]
    rcases G.hold with ⟨z, h⟩ | ⟨z, h, h'⟩
    · refine Or.inl ⟨z, ?_⟩
      show (R.stop s).hold ≤ (R.stop g.next).hold + 1
      omega
    · exact Or.inr ⟨by omega, h, h'⟩
  · have := hd e he
    show (R.stop s).ahead = _
    rw [this, front', ups e (List.mem_of_head? he)]
    cases R.goesUp e <;> rfl

/-! ### The norms -/

/-- Numbers in their slots of one big number. -/
theorem cut_sum {α : Type} {W : Nat} {v slot : α → Nat} {l : List α} (h : (l.map v).sum < 2 ^ W) (j : Nat) :
    cut W ((l.map fun x => v x * 2 ^ (W * slot x)).sum) j = (l.map fun x => if slot x = j then v x else 0).sum := by
  have le (l : List α) (j : Nat) : (l.map fun x => if slot x = j then v x else 0).sum ≤ (l.map v).sum := by
    induction l with
    | nil => exact Nat.le_refl _
    | cons a l ih => simp only [List.map_cons, List.sum_cons]; split <;> omega
  show lane W _ j = _
  induction l generalizing j with
  | nil => simp [lane]
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons] at *
    have ih := ih (by omega)
    have one (i : Nat) : lane W (v a * 2 ^ (W * slot a)) i = if slot a = i then v a else 0 := by
      rw [← Nat.shiftLeft_eq, lane_single (by omega)]
      by_cases e : i = slot a
      · rw [if_pos e, if_pos e.symm]
      · rw [if_neg e, if_neg fun x => e x.symm]
    rw [lane_add fun i => ?_, one, ih]
    rw [one, ih]
    have := le l i
    split <;> omega

theorem unit_mul (a b : Nat) : unitOf (a + b) = unitOf a * unitOf b := by
  rw [unitOf, unitOf, unitOf, Nat.pow_add, Rat.natCast_mul, Rat.inv_mul_rev, Rat.mul_comm]

/-- The product of the numbers of up to three edges. -/
theorem prod_wgt (g : Nat → Nat) (κ : Nat) {l : List Arc} (some : l ≠ []) (few : l.length ≤ 3) :
    wgt (fun i => g i * unitOf κ) (edgesOf l) = prod g κ l * unitOf (3 * κ) := by
  have one := unitOf_mul κ
  have three : unitOf (3 * κ) = unitOf κ * unitOf κ * unitOf κ := by rw [show 3 * κ = κ + κ + κ by omega, unit_mul, unit_mul]
  have two : ((2 ^ (2 * κ) : Nat) : Rat) = ((2 ^ κ : Nat) : Rat) * ((2 ^ κ : Nat) : Rat) := by
    rw [show 2 * κ = κ + κ by omega, Nat.pow_add, Rat.natCast_mul]
  match l, some, few with
  | [a], _, _ => simp only [List.map_cons, List.map_nil, wgt, prod, Rat.natCast_mul]; rw [three, two]; grind
  | [a, b], _, _ => simp only [List.map_cons, List.map_nil, wgt, prod, Rat.natCast_mul]; rw [three]; grind
  | [a, b, c], _, _ => simp only [List.map_cons, List.map_nil, wgt, prod, Rat.natCast_mul]; rw [three]; grind
  | _ :: _ :: _ :: _ :: _, _, few => simp at few

theorem inner_few {h : Nat} {l : Lot} (ok : R.innerOk h l = true) : l.arcs ≠ [] ∧ l.arcs.length ≤ 3 := by
  rw [innerOk] at ok
  split at ok
  · rename_i e; rw [e]; simp
  · rename_i e; rw [e]; simp
  · rename_i e; rw [e]; simp
  · exact absurd ok (by decide)

/-- The doors that differ only by the arc that leaves them. -/
noncomputable def sib (R : Route) (t : Nat) : List Nat := (R.team (R.stop t).team).members

theorem norm_pos (x h u v : Nat) : 0 < R.norm x h u v :=
  Rat.mul_pos (Rat.natCast_pos.2 (Nat.succ_pos _)) (unitOf_pos _)

theorem Norms.sib_same (F : R.Norms calm) {t s : Nat} (hs : s ∈ R.sib t) :
    s < R.count ∧ (R.stop s).team = (R.stop t).team ∧ (R.stop s).place = (R.stop t).place ∧ (R.stop s).hold = (R.stop t).hold := by
  have T := F.team _ (F.stop t).team
  simp only [teamOk, Bool.and_eq_true] at T
  have := List.all_eq_true.1 T.1.1.2 s hs
  simp only [Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq] at this
  obtain ⟨lt, e⟩ := this
  have a := (F.stop s).code
  have b := (F.stop t).code
  rw [e] at a
  exact ⟨lt, e, a.1.symm.trans b.1, a.2.2.symm.trans b.2.2⟩

/-- What the check of the slots says. -/
theorem slots_ok {W all : Nat} {sums : Tree Nat} {l : List (Nat × Nat)} : ∀ {j : Nat}, R.slotsOk W all sums j l = true →
    ∀ {i : Nat} {p : Nat × Nat}, l[i]? = some p → cut W all (j + i) ≤ look p.1 sums * 2 ^ (2 * R.sheet.κ) := by
  induction l with
  | nil => intro j _ i p h; simp at h
  | cons q l ih =>
    intro j h i p hp
    rw [slotsOk, force_eq, Bool.and_eq_true, Nat.ble_eq] at h
    cases i with
    | zero => rw [List.getElem?_cons_zero, Option.some.injEq] at hp; exact hp ▸ h.1
    | succ i => rw [show j + (i + 1) = j + 1 + i by omega]; exact ih h.2 hp

/-- The odds of the runs behind a team to the doors at `u` that turn to `v`. -/
theorem Norms.crew_le (F : R.Norms calm) (t u v : Nat) :
    ((R.crew (R.team (R.stop t).team)).map fun f =>
        if (R.stop f.next).place = u ∧ (R.stop f.next).ahead = v then oddsOf R.sheet f else 0).sum
      ≤ look u (R.norms.get (3 * (R.stop t).place + (R.stop t).hold)) * 2 ^ (2 * R.sheet.κ) := by
  have T := F.team _ (F.stop t).team
  simp only [teamOk, Bool.and_eq_true, Nat.blt_eq] at T
  obtain ⟨⟨⟨⟨small, _⟩, _⟩, apart⟩, slots⟩ := T
  have code := (F.stop t).code
  rw [code.1, code.2.2] at slots
  have apart := climbs_pairwise apart
  have slot : ∀ f ∈ R.crew (R.team (R.stop t).team),
      (R.team (R.stop t).team).slots[f.slot]? = some ((R.stop f.next).place, (R.stop f.next).ahead) := fun f hf => by
    obtain ⟨s, hs, hf⟩ := List.mem_flatMap.1 hf
    have := ((F.stop s).fans f hf).slot
    rwa [(F.sib_same hs).2.1] at this
  generalize R.crew (R.team (R.stop t).team) = C at *
  generalize (R.team (R.stop t).team).slots = L at *
  -- the pair is in one slot at most
  by_cases ex : ∃ j : Nat, L[j]? = some (u, v)
  · obtain ⟨j, hj⟩ := ex
    have good := slots_ok slots hj
    rw [Nat.zero_add] at good
    refine Nat.le_trans ?_ good
    rw [cut_sum small]
    have first : ∀ i j' : Nat, i < j' → L[i]? = some (u, v) → L[j']? = some (u, v) → False := fun i j' ij hi hj' => by
      obtain ⟨a, ea⟩ := List.getElem?_eq_some_iff.1 hi
      obtain ⟨b, eb⟩ := List.getElem?_eq_some_iff.1 hj'
      have := List.pairwise_iff_getElem.1 apart i j' a b ij
      rw [ea, eb] at this
      exact Nat.lt_irrefl _ this
    clear small slots good apart
    induction C with
    | nil => exact Nat.le_refl _
    | cons f C ih =>
      have ih := ih fun f' h' => slot f' (List.mem_cons_of_mem _ h')
      have sf := slot f List.mem_cons_self
      simp only [List.map_cons, List.sum_cons]
      refine Nat.add_le_add ?_ ih
      by_cases c : (R.stop f.next).place = u ∧ (R.stop f.next).ahead = v
      · rw [c.1, c.2] at sf
        have : f.slot = j := by
          rcases Nat.lt_trichotomy f.slot j with h | h | h
          · exact absurd (first _ _ h sf hj) id
          · exact h
          · exact absurd (first _ _ h hj sf) id
        rw [if_pos c, if_pos this]; exact Nat.le_refl _
      · rw [if_neg c]; exact Nat.zero_le _
  · refine Nat.le_trans (Nat.le_of_eq ?_) (Nat.zero_le _)
    clear small slots apart
    induction C with
    | nil => rfl
    | cons f C ih =>
      have sf := slot f List.mem_cons_self
      simp only [List.map_cons, List.sum_cons]
      rw [ih fun f' h' => slot f' (List.mem_cons_of_mem _ h'), if_neg fun c => ex ⟨f.slot, by rw [sf, c.1, c.2]⟩]

/-- The shares of the runs behind a door are below its norms. -/
theorem Norms.norm_sum (F : R.Norms calm) (t u v : Nat) :
    (if u = (R.stop t).place ∨ v = (R.stop t).place then (1 : Rat) else 0) + rsum (R.sib t) (fun s => rsum (R.legs calm s) fun r =>
      if At (R.plan calm r.next) u v then wgt R.sheet.o (edgesOf r.arcs) else 0) ≤ R.norm (R.stop t).place (R.stop t).hold u v := by
  -- the sum in whole numbers
  let hit (u v : Nat) (f : Fan) : Nat := if (R.stop f.next).place = u ∧ (R.stop f.next).ahead = v then oddsOf R.sheet f else 0
  let C := R.crew (R.team (R.stop t).team)
  have e0 := Rat.le_of_lt (unitOf_pos (3 * R.sheet.κ))
  have whole : rsum (R.sib t) (fun s => rsum (R.legs calm s) fun r =>
      if At (R.plan calm r.next) u v then wgt R.sheet.o (edgesOf r.arcs) else 0)
        ≤ (((C.map (hit u v)).sum + (if u = v then 0 else (C.map (hit v u)).sum) : Nat) : Rat) * unitOf (3 * R.sheet.κ) := by
    have fan : ∀ s, ∀ f ∈ (R.stop s).fans, rsum (f.lots.map (R.leg calm s f)) (fun r =>
        if At (R.plan calm r.next) u v then wgt R.sheet.o (edgesOf r.arcs) else 0)
          ≤ ((hit u v f + if u = v then 0 else hit v u f : Nat) : Rat) * unitOf (3 * R.sheet.κ) := fun s f hf => by
      have G := (F.stop s).fans f hf
      rw [rsum_map]
      by_cases c : At (R.plan calm f.next) u v
      · have all : rsum f.lots (fun l => if At (R.plan calm (R.leg calm s f l).next) u v
            then wgt R.sheet.o (edgesOf (R.leg calm s f l).arcs) else 0) ≤ (oddsOf R.sheet f : Nat) * unitOf (3 * R.sheet.κ) :=
          rsum_le_sum fun l hl => by
            have few := inner_few (G.lots l hl).1
            show (if At (R.plan calm f.next) u v then wgt R.sheet.o (edgesOf l.arcs) else 0) ≤ _
            rw [if_pos c]
            exact (prod_wgt R.sheet.odd R.sheet.κ few.1 few.2) ▸ Rat.le_refl
        refine Rat.le_trans all (Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 ?_) e0)
        rcases c with c | c
        · exact Nat.le_trans (Nat.le_of_eq (if_pos c).symm) (Nat.le_add_right _ _)
        · by_cases e : u = v
          · subst e; exact Nat.le_trans (Nat.le_of_eq (if_pos c).symm) (Nat.le_add_right _ _)
          · rw [if_neg e]; exact Nat.le_trans (Nat.le_of_eq (if_pos c).symm) (Nat.le_add_left _ _)
      · have none := rsum_zeros (l := f.lots) (f := fun l => if At (R.plan calm (R.leg calm s f l).next) u v
          then wgt R.sheet.o (edgesOf (R.leg calm s f l).arcs) else 0) fun l _ => if_neg c
        rw [none]; exact Rat.mul_nonneg Rat.natCast_nonneg e0
    have split : (C.map (hit u v)).sum + (if u = v then 0 else (C.map (hit v u)).sum)
        = (C.map fun f => hit u v f + if u = v then 0 else hit v u f).sum := by
      generalize C = C
      induction C with
      | nil => simp
      | cons f C ih => simp only [List.map_cons, List.sum_cons]; rw [← ih]; split <;> omega
    rw [split]
    have all : rsum C (fun f => ((hit u v f + if u = v then 0 else hit v u f : Nat) : Rat) * unitOf (3 * R.sheet.κ)) ≤ _ :=
      rsum_le_sum fun f _ => Rat.le_refl
    refine Rat.le_trans ?_ all
    show _ ≤ rsum ((R.sib t).flatMap fun s => (R.stop s).fans) _
    rw [rsum_flatMap]
    refine rsum_le fun s _ => ?_
    rw [legs, rsum_flatMap]
    exact rsum_le fun f hf => fan s f hf
  have a := F.crew_le t u v
  have b := F.crew_le t v u
  have one := unitOf_mul R.sheet.κ
  have e1 := Rat.le_of_lt (unitOf_pos R.sheet.κ)
  have cut3 (x : Nat) : ((x * 2 ^ (2 * R.sheet.κ) : Nat) : Rat) * unitOf (3 * R.sheet.κ) = x * unitOf R.sheet.κ := by
    have := unitOf_mul (2 * R.sheet.κ)
    rw [show 3 * R.sheet.κ = 2 * R.sheet.κ + R.sheet.κ by omega, unit_mul, Rat.natCast_mul]; grind
  let A := look u (R.norms.get (3 * (R.stop t).place + (R.stop t).hold))
  let B := look v (R.norms.get (3 * (R.stop t).place + (R.stop t).hold))
  have le : (C.map (hit u v)).sum + (if u = v then 0 else (C.map (hit v u)).sum) ≤ (A + if u = v then 0 else B) * 2 ^ (2 * R.sheet.κ) := by
    rw [Nat.add_mul]
    refine Nat.add_le_add a ?_
    split
    · exact Nat.zero_le _
    · exact b
  have sum := Rat.le_trans whole (Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 le) e0)
  rw [cut3] at sum
  have near : (if u = (R.stop t).place ∨ v = (R.stop t).place then (1 : Rat) else 0)
      ≤ ((bif Nat.beq u (R.stop t).place || Nat.beq v (R.stop t).place then 2 ^ R.sheet.κ else 0 : Nat) : Rat) * unitOf R.sheet.κ := by
    split
    · rename_i c
      have : (Nat.beq u (R.stop t).place || Nat.beq v (R.stop t).place) = true := by simpa using c
      rw [this, cond_true, one]; exact Rat.le_refl
    · exact Rat.mul_nonneg Rat.natCast_nonneg e1
  refine Rat.le_trans (add_le_add near sum) ?_
  rw [norm, ← Rat.add_mul, ← Rat.natCast_add]
  refine Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 ?_) e1
  rw [normN]
  have : (bif Nat.beq u v then 0 else B) = if u = v then 0 else B := by
    by_cases e : u = v
    · rw [if_pos e, e, Nat.beq_refl, cond_true]
    · rw [if_neg e]
      cases c : Nat.beq u v with
      | true => exact absurd (Nat.eq_of_beq_eq_true c) e
      | false => rfl
  show _ + (A + _) ≤ _ + A + (bif Nat.beq u v then 0 else B) + 1
  rw [this]; omega

/-- **The norms are norms.** -/
theorem Norms.normed (M : R.Norms calm) (F : R.Facts) (f : R.sheet.Facts) :
    R.sheet.grid.Normed (R.plan calm) R.sheet.o R.norm R.sib where
  odds i := (f.odds i).1
  pos := norm_pos
  swap x h u v := by
    rw [norm, norm, normN, normN]
    have : Nat.beq u v = Nat.beq v u := by rw [Bool.eq_iff_iff, Nat.beq_eq, Nat.beq_eq]; exact eq_comm
    rw [Bool.or_comm, this]
    cases c : Nat.beq v u with
    | true => rw [Nat.eq_of_beq_eq_true c]
    | false => simp only [cond_false]; congr 2; omega
  sum := M.norm_sum
  one x h v := by
    have e1 := Rat.le_of_lt (unitOf_pos R.sheet.κ)
    rw [← unitOf_mul R.sheet.κ]
    refine Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 ?_) e1
    rw [normN, Nat.beq_refl, Bool.true_or, cond_true]; omega
  same t s hs := (M.sib_same hs).2.2
  last t h := (M.stop t).last h
  gap s r hr := by
    obtain ⟨g, hg, l, hl, rfl⟩ := mem_legs hr
    exact Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 ((M.stop s).fans g hg).norm) (Rat.le_of_lt (unitOf_pos _))
  own s r hr := by
    obtain ⟨g, hg, l, hl, rfl⟩ := mem_legs hr
    have p := (((F.stop s).fans g hg).lots l hl).1
    have inner := (((M.stop s).fans g hg).lots l hl).1
    obtain ⟨_, _, _, _, _, ups, _⟩ := path_ok f p
    have e1 := Rat.le_of_lt (unitOf_pos R.sheet.κ)
    have one := unitOf_mul R.sheet.κ
    show R.sheet.grid.mids R.norm ((R.stop s).hold - 1) l.arcs 1 (l.arcs.length - 1) ≤ l.own * unitOf R.sheet.κ
    generalize (R.stop s).hold - 1 = h at *
    have held1 {a : Arc} (ha : a ∈ l.arcs) (h : Nat) : R.sheet.grid.held h [a] = bif R.goesUp a then h else 2 := by
      rw [held, Grid.flats, List.countP_cons, List.countP_nil, ups a ha]; cases R.goesUp a <;> rfl
    have held2 {a b : Arc} (ha : a ∈ l.arcs) (hb : b ∈ l.arcs) (h : Nat) :
        R.sheet.grid.held h [a, b] = bif R.goesUp b then (bif R.goesUp a then h else 2) else 2 := by
      rw [held, Grid.flats, List.countP_cons, List.countP_cons, List.countP_nil, ups a ha, ups b hb]
      cases R.goesUp a <;> cases R.goesUp b <;> rfl
    have front {b : Arc} (hb : b ∈ l.arcs) : R.sheet.grid.front' b = bif R.goesUp b then b.tail else b.head := by
      rw [front', ups b hb]; cases R.goesUp b <;> rfl
    rw [innerOk] at inner
    split at inner
    · rename_i a e
      rw [e]
      show (1 : Rat) ≤ _
      rw [← one]
      exact Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 (by simpa using inner)) e1
    · rename_i a b e
      have ha : a ∈ l.arcs := by rw [e]; simp
      have hb : b ∈ l.arcs := by rw [e]; simp
      rw [e]
      show R.norm b.tail (R.sheet.grid.held h [a]) b.tail (R.sheet.grid.front' b) * 1 ≤ _
      rw [held1 ha, front hb, Rat.mul_one]
      exact Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 (by simpa using inner)) e1
    · rename_i a b c e
      have ha : a ∈ l.arcs := by rw [e]; simp
      have hb : b ∈ l.arcs := by rw [e]; simp
      have hc : c ∈ l.arcs := by rw [e]; simp
      rw [e]
      show R.norm b.tail (R.sheet.grid.held h [a]) b.tail (R.sheet.grid.front' b) *
        (R.norm c.tail (R.sheet.grid.held h [a, b]) c.tail (R.sheet.grid.front' c) * 1) ≤ _
      rw [held1 ha, held2 ha hb, front hb, front hc, Rat.mul_one, norm, norm]
      simp only [Nat.ble_eq] at inner
      have := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 inner) (Rat.mul_nonneg e1 e1)
      rw [Rat.natCast_mul, Rat.natCast_mul] at this
      generalize ((R.normN b.tail _ b.tail _ : Nat) : Rat) = x at *
      generalize ((R.normN c.tail _ c.tail _ : Nat) : Rat) = y at *
      generalize unitOf R.sheet.κ = u at *
      have a : x * u * (y * u) = x * y * (u * u) := by grind
      have b : (l.own : Rat) * ((2 ^ R.sheet.κ : Nat) : Rat) * (u * u) = l.own * u := by
        rw [← Rat.mul_assoc, Rat.mul_assoc (l.own : Rat), one, Rat.mul_one]
      rw [a, ← b]; exact this
    · exact absurd inner (by decide)
  hold s r hr := by
    obtain ⟨g, hg, l, hl, rfl⟩ := mem_legs hr
    have G := (F.stop s).fans g hg
    obtain ⟨_, _, fl, _⟩ := path_ok f (G.lots l hl).1
    show (R.stop g.next).hold = R.sheet.grid.held ((R.stop s).hold - 1) l.arcs
    rw [held, fl]
    rcases G.hold with ⟨z, h⟩ | ⟨z, _, h⟩
    · rw [if_pos z, h]
    · rw [if_neg z, h]
  apart s l := by
    have runs : (R.legs calm s).Pairwise fun r r' => r.arcs = r'.arcs → r.next ≠ r'.next := by
      rw [legs, List.pairwise_flatMap]
      refine ⟨fun g hg => ?_, ?_⟩
      · rw [List.pairwise_map]
        exact ((M.stop s).fans g hg).apart.imp fun {a b} lt e => by
          have e : a.arcs = b.arcs := e
          rw [e] at lt; exact absurd lt (Nat.lt_irrefl _)
      · refine (F.stop s).apart.imp fun {a b} lt r hr r' hr' _ => ?_
        obtain ⟨_, _, rfl⟩ := List.mem_map.1 hr
        obtain ⟨_, _, rfl⟩ := List.mem_map.1 hr'
        exact Nat.ne_of_lt lt
    rw [List.nodup_iff_pairwise_ne, List.pairwise_map]
    refine List.Pairwise.imp_of_mem (fun {r r'} hr hr' h => h ?_) (runs.filter _)
    have a := of_decide_eq_true (List.mem_filter.1 hr).2
    have b := of_decide_eq_true (List.mem_filter.1 hr').2
    exact a.trans b.symm
  sibs s r hr r' hr' e := by
    have doors := F.door (calm := calm) f s
    have a := doors.runs r hr
    have b := doors.runs r' hr'
    obtain ⟨g, hg, l, hl, rfl⟩ := mem_legs hr
    obtain ⟨g', hg', l', hl', rfl⟩ := mem_legs hr'
    have G := (F.stop s).fans g hg
    have G' := (F.stop s).fans g' hg'
    have e : l'.arcs = l.arcs := e
    obtain ⟨some, path, fl, _, _, _, back⟩ := path_ok f (G.lots l hl).1
    obtain ⟨_, path', fl', _, _, _, back'⟩ := path_ok f (G'.lots l' hl').1
    rw [e] at path' fl' back'
    -- the same place, turn and hold, so the same team
    have place := path_end path path'
    have turn : (R.stop g.next).back = (R.stop g'.next).back := by
      cases h : l.arcs.getLast? with
      | none => exact absurd (List.getLast?_eq_none_iff.1 h) some
      | some x => exact (back x h).trans (back' x h).symm
    have hold : (R.stop g.next).hold = (R.stop g'.next).hold := by
      have := fl.symm.trans fl'
      rcases G.hold with ⟨z, h⟩ | ⟨z, _, h⟩ <;> rcases G'.hold with ⟨z', h'⟩ | ⟨z', _, h'⟩ <;> omega
    have cd := (M.stop g.next).code
    have cd' := (M.stop g'.next).code
    have same : (R.team (R.stop g.next).team).code = (R.team (R.stop g'.next).team).code := by
      rw [Team.code, Team.code, cd.1, cd.2.1, cd.2.2, cd'.1, cd'.2.1, cd'.2.2, place, turn, hold]
    have next : ∀ i, i + 1 < R.crews → (R.team i).code < (R.team (i + 1)).code := fun i hi => by
      have T := M.team i (by omega)
      simp only [teamOk, Bool.and_eq_true, Bool.or_eq_true, Nat.beq_eq, Nat.blt_eq] at T
      exact T.1.1.1.2.resolve_left (by omega)
    have mono : ∀ j i, i + j + 1 < R.crews → (R.team i).code < (R.team (i + j + 1)).code := fun j => by
      induction j with
      | zero => exact fun i hi => next i hi
      | succ j ih => exact fun i hi => Nat.lt_trans (ih i (by omega)) (next (i + j + 1) (by omega))
    have eq : (R.stop g'.next).team = (R.stop g.next).team := by
      have t := (M.stop g.next).team
      have t' := (M.stop g'.next).team
      rcases Nat.lt_trichotomy (R.stop g'.next).team (R.stop g.next).team with lt | h | lt
      · have := mono ((R.stop g.next).team - (R.stop g'.next).team - 1) (R.stop g'.next).team (by omega)
        rw [show (R.stop g'.next).team + ((R.stop g.next).team - (R.stop g'.next).team - 1) + 1 = (R.stop g.next).team by omega] at this
        omega
      · exact h
      · have := mono ((R.stop g'.next).team - (R.stop g.next).team - 1) (R.stop g.next).team (by omega)
        rw [show (R.stop g.next).team + ((R.stop g'.next).team - (R.stop g.next).team - 1) + 1 = (R.stop g'.next).team by omega] at this
        omega
    show g'.next ∈ (R.team (R.stop g.next).team).members
    rw [← eq]
    refine M.member _ (Nat.lt_trans G'.next ?_)
    rcases Nat.lt_or_ge s R.count with h | h
    · exact h
    · rw [F.empty s h] at hg; exact absurd hg List.not_mem_nil

/-! ### The lanes -/

/-- What one lane is worth. -/
def ratio (R : Route) : Rat := (R.num : Rat) * (R.den : Rat)⁻¹

noncomputable def lanes (R : Route) : Lanes where
  pow i := R.ratio ^ i
  last j := if j.natAbs ≤ R.mid then R.lastN (j + R.mid).toNat * unitOf (R.stop 0).exp else 0
  reach := R.mid

theorem Facts.ratio_pos (F : R.Facts) : 0 < R.ratio :=
  Rat.mul_pos (Rat.natCast_pos.2 F.num) (Rat.inv_pos.2 (Rat.natCast_pos.2 F.den))

theorem Facts.num_pow (F : R.Facts) (i : Nat) : ((R.num ^ i : Nat) : Rat) = R.ratio ^ i * ((R.den ^ i : Nat) : Rat) := by
  have d := Rat.mul_inv_cancel _ (Rat.ne_of_gt (Rat.natCast_pos.2 F.den))
  induction i with
  | zero => simp
  | succ i ih =>
    rw [Nat.pow_succ, Rat.natCast_mul, ih, Rat.pow_succ, Nat.pow_succ, Rat.natCast_mul, ratio]; grind

theorem mul_le_cancel {x y K : Rat} (hK : 0 < K) (h : x * K ≤ y * K) : x ≤ y := by
  have := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.inv_pos.2 hK))
  have k := Rat.mul_inv_cancel K (Rat.ne_of_gt hK)
  rwa [Rat.mul_assoc, k, Rat.mul_one, Rat.mul_assoc, k, Rat.mul_one] at this

/-- The whole numbers for the powers of the ratio. -/
theorem Facts.power_eq (F : R.Facts) {i : Nat} (hi : i ≤ 4 * R.mid) :
    ((R.power i : Nat) : Rat) = R.ratio ^ ((i : Int) - (2 * R.mid : Nat)) * (((R.num * R.den) ^ (2 * R.mid) : Nat) : Rat) := by
  have ne := Rat.ne_of_gt F.ratio_pos
  have e : R.ratio ^ ((i : Int) - (2 * R.mid : Nat)) * R.ratio ^ (2 * R.mid) = R.ratio ^ i := by
    rw [← Rat.zpow_natCast, ← Rat.zpow_natCast, ← Rat.zpow_add ne]; congr 1; omega
  rw [power, Nat.mul_pow, Rat.natCast_mul, Rat.natCast_mul, F.num_pow, F.num_pow, ← e]
  have : ((R.den ^ i : Nat) : Rat) * ((R.den ^ (4 * R.mid - i) : Nat) : Rat)
      = ((R.den ^ (2 * R.mid) : Nat) : Rat) * ((R.den ^ (2 * R.mid) : Nat) : Rat) := by
    rw [← Rat.natCast_mul, ← Rat.natCast_mul, ← Nat.pow_add, ← Nat.pow_add]; congr 2; omega
  grind

theorem Facts.lanes_ok (F : R.Facts) : R.lanes.Ok where
  add := Rat.zpow_add (Rat.ne_of_gt F.ratio_pos)
  pos _ := Rat.zpow_pos F.ratio_pos
  last j := by
    show 0 ≤ (if j.natAbs ≤ R.mid then R.lastN (j + R.mid).toNat * unitOf (R.stop 0).exp else 0) ∧
      (if j.natAbs ≤ R.mid then R.lastN (j + R.mid).toNat * unitOf (R.stop 0).exp else 0) ≤ R.ratio ^ j ∧
      (if j.natAbs ≤ R.mid then R.lastN (j + R.mid).toNat * unitOf (R.stop 0).exp else 0) ≤ R.ratio ^ (-j)
    have pos (i : Int) : 0 ≤ R.ratio ^ i := Rat.le_of_lt (Rat.zpow_pos F.ratio_pos)
    have first {v r d s u : Rat} (one : s * u = 1) (h : v * (r * d) * u ≤ d * s * u) : v * u * r * d ≤ 1 * d := by
      rwa [show v * u * r * d = v * (r * d) * u by grind, show 1 * d = d * s * u by rw [Rat.mul_assoc, one]; grind]
    have second {v r d s u : Rat} (one : s * u = 1) (h : v * d * u ≤ r * d * s * u) : v * u * d ≤ r * d := by
      rwa [show v * u * d = v * d * u by grind, show r * d = r * d * s * u by rw [Rat.mul_assoc _ s, one]; grind]
    split
    · rename_i hj
      have e0 := Rat.le_of_lt (unitOf_pos (R.stop 0).exp)
      have one := unitOf_mul (R.stop 0).exp
      have ok := F.last (j + R.mid).toNat (by omega)
      have ek : (j + R.mid).toNat - R.mid + (R.mid - (j + R.mid).toNat) = j.natAbs := by omega
      simp only [lastOk, ek, Bool.and_eq_true, Nat.ble_eq] at ok
      generalize R.lastN (j + R.mid).toNat = v at *
      generalize hk : j.natAbs = k at *
      have dpos : (0 : Rat) < ((R.den ^ k : Nat) : Rat) := Rat.natCast_pos.2 (Nat.pow_pos F.den)
      have rpos : 0 < R.ratio ^ k := Rat.pow_pos F.ratio_pos
      have a : (v : Rat) * unitOf (R.stop 0).exp * R.ratio ^ k ≤ 1 := by
        refine mul_le_cancel dpos ?_
        have := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 ok.1) e0
        rw [Rat.natCast_mul, Rat.natCast_mul, F.num_pow] at this
        exact first one this
      have b : (v : Rat) * unitOf (R.stop 0).exp ≤ R.ratio ^ k := by
        refine mul_le_cancel dpos ?_
        have := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 ok.2) e0
        rw [Rat.natCast_mul, Rat.natCast_mul, F.num_pow] at this
        exact second one this
      have a' : (v : Rat) * unitOf (R.stop 0).exp ≤ R.ratio ^ (-(k : Int)) := by
        refine mul_le_cancel rpos ?_
        rwa [Rat.zpow_neg, Rat.zpow_natCast, Rat.inv_mul_cancel _ (Rat.ne_of_gt rpos)]
      rw [← Rat.zpow_natCast] at b
      refine ⟨Rat.mul_nonneg Rat.natCast_nonneg e0, ?_⟩
      rcases Int.le_total 0 j with h | h
      · have : j = k := by omega
        rw [this]; exact ⟨b, a'⟩
      · have : j = -(k : Int) := by omega
        rw [this, Int.neg_neg]; exact ⟨a', b⟩
    · exact ⟨Rat.le_refl, pos _, pos _⟩

/-- `calm` is a limit for the prices of the edges that the run keeps quiet. -/
def Still (R : Route) (calm : Nat → Fan → Lot → Nat) : Prop :=
  ∀ s, ∀ f ∈ (R.stop s).fans, ∀ l ∈ f.lots, ∃ q : List Nat,
    (∀ a ∈ R.sheet.grid.arcs, R.sheet.grid.free ((R.plan calm).gap s f.next) a = false → a.edge ∈ q ∨ a.edge ∈ edgesOf l.arcs) ∧
      (q.map R.sheet.price).sum ≤ calm s f l

/-- The probability that no edge has a mark is at least one minus the sum of their prices. -/
theorem quiet_ge (f : R.sheet.Facts) (q : List Nat) :
    1 - ((q.map R.sheet.price).sum : Nat) * unitOf R.sheet.κ ≤ wgt (fun i => 1 - R.sheet.π i) q ∧
      0 ≤ wgt (fun i => 1 - R.sheet.π i) q ∧ wgt (fun i => 1 - R.sheet.π i) q ≤ 1 := by
  induction q with
  | nil =>
    simp only [List.map_nil, List.sum_nil, wgt]
    exact ⟨by rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.zero_mul]; grind, by decide, Rat.le_refl⟩
  | cons i q ih =>
    obtain ⟨a, b, c⟩ := ih
    have p := f.prob i
    simp only [List.map_cons, List.sum_cons, wgt, Rat.natCast_add]
    have e : R.sheet.π i = R.sheet.price i * unitOf R.sheet.κ := rfl
    have n : 0 ≤ 1 - R.sheet.π i := by grind
    have x := Rat.mul_le_mul_of_nonneg_left c p.1
    have y := Rat.mul_nonneg p.1 b
    have z := Rat.mul_nonneg n b
    refine ⟨?_, z, ?_⟩ <;> grind

/-- One of the two conditions for the weights, in whole numbers. -/
theorem weigh {lo hi n p q κ σ : Nat} {P P' K : Rat} (hK : 0 < K)
    (h : ((lo : Rat) * (P * K) + hi * (P' * K)) * n * ((2 ^ (3 * κ) : Nat) : Rat) ≤ p * q * K * ((2 ^ σ : Nat) : Rat)) :
    ((lo : Rat) * unitOf σ * P + hi * unitOf σ * P') * (n * unitOf κ) ≤ p * unitOf (3 * κ) * (q * unitOf κ) := by
  have h : ((lo * P + hi * P') * n * ((2 ^ (3 * κ) : Nat) : Rat)) * K ≤ (p * q * ((2 ^ σ : Nat) : Rat)) * K := by
    have a : ((lo : Rat) * (P * K) + hi * (P' * K)) * n * ((2 ^ (3 * κ) : Nat) : Rat)
        = ((lo * P + hi * P') * n * ((2 ^ (3 * κ) : Nat) : Rat)) * K := by grind
    have b : (p : Rat) * q * K * ((2 ^ σ : Nat) : Rat) = (p * q * ((2 ^ σ : Nat) : Rat)) * K := by grind
    rwa [a, b] at h
  have h := mul_le_cancel hK h
  have us := unitOf_mul σ
  have ut := unitOf_mul (3 * κ)
  have pos (k : Nat) := Rat.le_of_lt (unitOf_pos k)
  have pos := Rat.mul_nonneg (Rat.mul_nonneg (pos σ) (pos κ)) (pos (3 * κ))
  have h := Rat.mul_le_mul_of_nonneg_right h pos
  generalize ((2 ^ (3 * κ) : Nat) : Rat) = T at *
  generalize ((2 ^ σ : Nat) : Rat) = S at *
  generalize unitOf (3 * κ) = t at *
  generalize unitOf σ = s at *
  generalize unitOf κ = u at *
  have a : (lo * P + hi * P') * n * T * (s * u * t) = ((lo : Rat) * s * P + hi * s * P') * (n * u) * (T * t) := by grind
  have b : (p : Rat) * q * S * (s * u * t) = p * t * (q * u) * (S * s) := by grind
  rwa [a, b, us, ut, Rat.mul_one, Rat.mul_one] at h

/-- **The numbers of the runs are what the lower end needs.** -/
theorem Norms.weights (M : R.Norms calm) (F : R.Facts) (f : R.sheet.Facts) (still : R.Still calm) :
    R.sheet.grid.Weights (R.plan calm) R.sheet.π R.sheet.o R.lanes where
  lanes := F.lanes_ok
  prob := f.prob
  odds := f.odds
  runs s r hr := by
    obtain ⟨g, hg, l, hl, rfl⟩ := mem_legs hr
    have G := (M.stop s).fans g hg
    obtain ⟨inner, weigh'⟩ := G.lots l hl
    have few := inner_few inner
    have e1 := unitOf_pos R.sheet.κ
    simp only [weighOk, Bool.and_eq_true, Nat.ble_eq, Nat.blt_eq] at weigh'
    obtain ⟨⟨⟨turn, own⟩, gap⟩, back⟩ := weigh'
    have K : (0 : Rat) < (((R.num * R.den) ^ (2 * R.mid) : Nat) : Rat) := Rat.natCast_pos.2 (Nat.pow_pos (Nat.mul_pos F.num F.den))
    have rate : (R.leg calm s g l).rate = (prod R.sheet.price R.sheet.κ l.arcs : Nat) * unitOf (3 * R.sheet.κ) *
        ((2 ^ R.sheet.κ - calm s g l : Nat) * unitOf R.sheet.κ) := by
      rw [← prod_wgt R.sheet.price R.sheet.κ few.1 few.2]; rfl
    have nonneg (x k : Nat) : 0 ≤ (x : Rat) * unitOf k := Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (unitOf_pos _))
    have norm : 0 < g.norm := Nat.lt_of_lt_of_le (Nat.succ_pos _) G.norm
    refine ⟨⟨nonneg _ _, nonneg _ _, Rat.mul_pos (Rat.natCast_pos.2 norm) e1, Rat.mul_pos (Rat.natCast_pos.2 own) e1, ?_, ?_⟩, ?_⟩
    · rw [rate]
      have a := F.power_eq (i := R.mid + l.turn) (by omega)
      have b := F.power_eq (i := R.mid + l.turn + 1) (by omega)
      rw [show ((R.mid + l.turn : Nat) : Int) - (2 * R.mid : Nat) = (l.turn : Int) - R.mid by omega] at a
      rw [show ((R.mid + l.turn + 1 : Nat) : Int) - (2 * R.mid : Nat) = (l.turn : Int) - R.mid + 1 by omega] at b
      refine weigh (P := R.ratio ^ ((l.turn : Int) - R.mid)) (P' := R.ratio ^ ((l.turn : Int) - R.mid + 1)) K ?_
      rw [← a, ← b]
      exact_mod_cast gap
    · rw [rate]
      have a := F.power_eq (i := 3 * R.mid - l.turn) (by omega)
      have b := F.power_eq (i := 3 * R.mid - l.turn - 1) (by omega)
      rw [show ((3 * R.mid - l.turn : Nat) : Int) - (2 * R.mid : Nat) = -((l.turn : Int) - R.mid) by omega] at a
      rw [show ((3 * R.mid - l.turn - 1 : Nat) : Int) - (2 * R.mid : Nat) = -((l.turn : Int) - R.mid + 1) by omega] at b
      refine weigh (P := R.ratio ^ (-((l.turn : Int) - R.mid))) (P' := R.ratio ^ (-((l.turn : Int) - R.mid + 1))) K ?_
      rw [← a, ← b]
      exact_mod_cast back
    · obtain ⟨q, quiet, sum⟩ := still s g hg l hl
      refine ⟨q, quiet, ?_⟩
      refine Rat.mul_le_mul_of_nonneg_left ?_ (wgt_nonneg (fun i => (f.prob i).1) _)
      obtain ⟨a, b, _⟩ := quiet_ge f q
      rcases Nat.le_total (calm s g l) (2 ^ R.sheet.κ) with h | h
      · refine Rat.le_trans ?_ a
        have one := unitOf_mul R.sheet.κ
        have := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 sum) (Rat.le_of_lt e1)
        obtain ⟨x, hx⟩ := Nat.exists_eq_add_of_le h
        rw [show 2 ^ R.sheet.κ - calm s g l = x by omega]
        rw [hx, Rat.natCast_add] at one
        grind
      · rw [Nat.sub_eq_zero_of_le h]
        simpa using b

end Route
end Grid
end LerProof
