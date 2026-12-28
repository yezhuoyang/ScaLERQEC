import LerProof.ToldMerge
import LerProof.ToldSides
import LerProof.Charges
/-!
# The marks and shares of a certificate

`Pool` has the marks of a circuit as data, and for each run of a route the choices of its marks with their shares.  `Pool.told` are the
walks that they stand for, and the checks here say that the shares are shares (`Told.Shared`), that the marks beside the runs stay away
(`Told.Sited`), and that the weights are small enough.
-/
namespace LerProof
open DecoderProof
namespace Grid
open Tables (cut)

/-- A choice of the marks for the arcs of a run. -/
structure Pick where
  /-- The marks of the arcs, without the first one if the door asks for it. -/
  marks : List Nat
  /-- The partner of the mark with an event. -/
  others : List Nat
  /-- The shares for the part of the run and for the other one, in units of `2 ^ -κ`. -/
  own : Nat
  gap : Nat
  /-- The weights of the two lanes. -/
  lo : Nat
  hi : Nat
  /-- The number of the mark with an event among those that choose a partner. -/
  link : Nat
  /-- The number of the class of the gap among those of the crew. -/
  kind : Nat
instance : Inhabited Pick := ⟨⟨[], [], 0, 0, 0, 0, 0, 0⟩⟩

/-- The marks without an edge near the gaps that stop before an arc between two places. -/
structure Near where
  one : Nat
  two : Nat
  marks : List Nat
  /-- At least the sum of their probabilities. -/
  toll : Nat
instance : Inhabited Near := ⟨⟨0, 0, [], 0⟩⟩

/-- The doors that differ only by the arc that leaves them. -/
structure Crew where
  place : Nat
  back : Nat
  hold : Nat
  /-- The number of the edge for which the doors ask, plus one, or 0. -/
  held : Nat
  members : List Nat
  nears : List Near
  /-- The classes of the gaps that start here, in the order of their numbers. -/
  kinds : Tree Nat
  count : Nat
instance : Inhabited Crew := ⟨⟨0, 0, 0, 0, [], [], .leaf, 0⟩⟩

/-- A number for the place, the turn behind it, the hold and the edge of a crew. -/
def Crew.code (C : Crew) : Nat := ((C.place * 2 ^ 20 + C.back) * 4 + C.hold) * 2 ^ 20 + C.held

/-- How a mark with an event chooses its partner: `picks` has the partners with their shares. -/
structure Bond where
  key : Nat
  picks : List (Nat × Nat)
instance : Inhabited Bond := ⟨⟨0, []⟩⟩

/-- A run with a choice of its marks. -/
structure Item where
  fan : Fan
  lot : Lot
  pick : Pick

structure Pool where
  route : Route
  /-- The number of marks. -/
  count : Nat
  /-- The number of the edge of each mark plus one, or 0, with 20 bits each. -/
  edges : Nat
  /-- The number of the event of each mark, or 0, with 20 bits each. -/
  events : Nat
  /-- The level of each mark without an edge, with 20 bits each. -/
  levels : Nat
  /-- The probabilities of the marks, with `κ + 1` bits each. -/
  rates : Nat
  /-- The share of each mark for the runs that have it as a partner. -/
  parts : Tree Nat
  bonds : Tree Bond
  bondCount : Nat
  crews : Tree Crew
  crewCount : Nat
  /-- The choices for each lot of each fan of a door. -/
  picks : Tree (List (List (List Pick)))

namespace Pool
variable (P : Pool)

abbrev sheet : Sheet := P.route.sheet

def edgeNo (i : Nat) : Nat := cut 20 P.edges i
def eventNo (i : Nat) : Nat := cut 20 P.events i
def level (i : Nat) : Nat := cut 20 P.levels i
def rate (i : Nat) : Nat := cut (P.sheet.κ + 1) P.rates i
noncomputable def part (i : Nat) : Nat := bif Nat.ble (P.parts.get i) (2 ^ P.sheet.κ) then P.parts.get i else 2 ^ P.sheet.κ

/-- The edge with this number, if it is not 0. -/
def named : Nat → Option Nat
  | 0 => none
  | e + 1 => some e

def edge (i : Nat) : Option Nat := named (P.edgeNo i)
noncomputable def lam (i : Nat) : Rat := P.part i * unitOf P.sheet.κ
/-- The probability of a mark. -/
def μ (i : Nat) : Rat := P.rate i * unitOf P.sheet.κ
/-- The marks of an edge. -/
def on (e : Nat) : List Nat := (List.range P.count).filter fun i => Nat.beq (P.edgeNo i) (e + 1)

noncomputable def crew (s : Nat) : Crew := P.crews.get (P.route.stop s).team
noncomputable def table (s : Nat) : List (List (List Pick)) := P.picks.get (bif Nat.blt s P.route.count then s else 0)

noncomputable def items (s : Nat) : List Item :=
  ((P.route.stop s).fans.zip (P.table s)).flatMap fun x => (x.1.lots.zip x.2).flatMap fun y => y.2.map (⟨x.1, y.1, ·⟩)

/-- The marks near the gap of a run.  Before an edge for which a door asks there are none. -/
noncomputable def nearOf (s : Nat) (f : Fan) : Near :=
  bif Nat.beq (P.crew f.next).held 0 then (P.crew s).nears.getD f.slot default else ⟨0, 0, [], 0⟩

/-- At most the probability that all marks beside the run stay away. -/
noncomputable def calm (s : Nat) (f : Fan) : Nat :=
  2 ^ P.sheet.κ - (P.route.ruler.quiet (Route.gap (P.route.stop s) (P.route.stop f.next)) * 2 ^ (P.sheet.κ - P.route.ruler.fine) +
    (P.nearOf s f).toll)

/-- The unit of the weights of a run. -/
noncomputable def drop (s : Nat) (f : Fan) : Nat := P.route.base + (P.route.stop s).exp - (P.route.stop f.next).exp

noncomputable def step (s : Nat) (x : Item) : Step where
  arcs := x.lot.arcs
  next := x.fan.next
  marks := x.pick.marks
  others := x.pick.others
  near := (P.nearOf s x.fan).marks
  own := x.pick.own * unitOf P.sheet.κ
  gap := x.pick.gap * unitOf P.sheet.κ
  calm := P.calm s x.fan * unitOf P.sheet.κ
  shift := (x.lot.turn : Int) - P.route.mid
  lo := x.pick.lo * unitOf (P.drop s x.fan)
  hi := x.pick.hi * unitOf (P.drop s x.fan)

noncomputable def told : Told := fun s =>
  ⟨(P.route.stop s).place, (P.route.stop s).back, (P.route.stop s).ahead, (P.route.stop s).hold, named (P.crew s).held,
    (P.items s).map (P.step s)⟩

noncomputable def sib (t : Nat) : List Nat := (P.crew t).members

/-! ### The checks -/

def same : List Nat → List Nat → Bool
  | [], [] => true
  | a :: l, b :: m => Nat.beq a b && same l m
  | _, _ => false

/-- A number for two places in any order. -/
def pairKey (u v : Nat) : Nat := bif Nat.ble u v then u * 2 ^ 20 + v else v * 2 ^ 20 + u

/-- A number for the partner, or 0. -/
def otherKey : List Nat → Nat
  | [] => 0
  | m :: _ => m + 1

/-- The class of the gap before the door `t` that asks for `held`. -/
def kindKey (held : Nat) (t : Stop) (others : List Nat) : Nat :=
  bif Nat.beq held 0 then 2 * (pairKey t.place t.ahead * 2 ^ 20 + otherKey others) else 2 * others.headD 0 + 1

/-- The mark with an event, and whether it is the first and the last one. -/
def bondKey : Bool → List Nat → Nat
  | _, [] => 0
  | first, m :: l => bif Nat.beq (P.eventNo m) 0 then bondKey false l
      else (2 * m + bif first then 1 else 0) * 2 + bif l.isEmpty then 1 else 0

/-- The share of a partner. -/
def shareOf (c : Nat) : List (Nat × Nat) → Nat
  | [] => 0
  | p :: l => bif Nat.beq p.1 c then p.2 else shareOf c l

/-- What the partners of the first mark leave. -/
noncomputable def lead (held : Nat) (marks : List Nat) : Nat :=
  bif Nat.beq held 0 then match marks with
      | [] => 2 ^ P.sheet.κ
      | m :: _ => 2 ^ P.sheet.κ - P.part m
    else 2 ^ P.sheet.κ

/-- The product of the probabilities of up to three marks, in units of `2 ^ (-3 κ)`. -/
def prod : List Nat → Nat
  | [] => 2 ^ (3 * P.sheet.κ)
  | [a] => P.rate a * 2 ^ (2 * P.sheet.κ)
  | [a, b] => P.rate a * P.rate b * 2 ^ P.sheet.κ
  | a :: b :: c :: _ => P.rate a * P.rate b * P.rate c

/-- The probability of the partner. -/
def twin : List Nat → Nat
  | [] => 2 ^ P.sheet.κ
  | c :: _ => P.rate c

/-- The partner of a run and its own share. -/
noncomputable def bondOk (s : Nat) (x : Item) : Bool :=
  let H := (P.crew s).held
  let next := (P.crew x.fan.next).held
  let lead := P.lead H x.pick.marks
  match x.pick.others with
  | [] => Nat.beq next 0 && x.pick.marks.all (fun m => Nat.beq (P.eventNo m) 0) && Nat.ble x.pick.own lead
  | [c] => !Nat.beq (P.eventNo c) 0 && same ((x.pick.marks.map P.eventNo).filter fun o => !Nat.beq o 0) [P.eventNo c] &&
      (bif Nat.beq (P.edgeNo c) 0 then Nat.beq next 0 && (P.nearOf s x.fan).marks.any (Nat.beq c) else Nat.beq next (P.edgeNo c)) &&
        Nat.blt x.pick.link P.bondCount && Nat.beq (P.bonds.get x.pick.link).key (P.bondKey (Nat.beq H 0) x.pick.marks) &&
          Nat.ble (x.pick.own * 2 ^ P.sheet.κ) (shareOf c (P.bonds.get x.pick.link).picks * lead)
  | _ => false

noncomputable def weighOk (s : Nat) (x : Item) : Bool :=
  let R := P.route
  let all := P.calm s x.fan * (R.num * R.den) ^ (2 * R.mid) * 2 ^ P.drop s x.fan
  Nat.blt 0 (x.pick.lo + x.pick.hi) &&
    Nat.ble ((x.pick.lo * R.power (R.mid + x.lot.turn) + x.pick.hi * R.power (R.mid + x.lot.turn + 1)) * 2 ^ (3 * P.sheet.κ))
      (x.pick.gap * P.twin x.pick.others * all) &&
      Nat.ble ((x.pick.lo * R.power (3 * R.mid - x.lot.turn) + x.pick.hi * R.power (3 * R.mid - x.lot.turn - 1)) * 2 ^ (5 * P.sheet.κ))
        (x.pick.own * P.prod x.pick.marks * all)

noncomputable def itemOk (s : Nat) (x : Item) : Bool :=
  let C := P.crew s
  same (x.pick.marks.map P.edgeNo) ((bif Nat.beq C.held 0 then x.lot.arcs else x.lot.arcs.tail).map fun a => a.edge + 1) &&
    P.bondOk s x && Nat.blt x.pick.kind C.count &&
      Nat.beq (C.kinds.get x.pick.kind) (kindKey (P.crew x.fan.next).held (P.route.stop x.fan.next) x.pick.others) && P.weighOk s x

/-- A number for the marks of a choice and for their partner. -/
def pickCode (p : Pick) : Nat := (p.marks ++ 0 :: p.others).foldl (fun x m => x * 2 ^ 20 + m) 1

/-- A number for a run with its marks and their partner. -/
def itemCode (y : Lot × Pick) : Nat := Route.codeOf y.1.arcs * 2 ^ 120 + pickCode y.2

/-- The choices for the lots of a fan. -/
noncomputable def fanOk (s : Nat) (x : Fan × List (List Pick)) : Bool :=
  let C := P.crew s
  let t := P.route.stop x.1.next
  let N := P.nearOf s x.1
  Nat.beq x.1.lots.length x.2.length &&
    (!Nat.beq (P.crew x.1.next).held 0 || Nat.blt x.1.slot C.nears.length &&
      (Nat.beq N.one t.place && Nat.beq N.two t.ahead || Nat.beq N.one t.ahead && Nat.beq N.two t.place)) &&
      Route.climbs itemCode ((x.1.lots.zip x.2).flatMap fun y => y.2.map fun p => (y.1, p)) &&
        (x.1.lots.zip x.2).all fun y => Nat.beq (y.2.map Pick.lo).sum y.1.lo && Nat.beq (y.2.map Pick.hi).sum y.1.hi &&
          (Nat.beq C.held 0 || match y.1.arcs with
            | [] => false
            | a :: _ => Nat.beq (a.edge + 1) C.held)

/-- **The check of the shares of a door.** -/
noncomputable def gateOk (s : Nat) : Bool :=
  let S := P.route.stop s
  let C := P.crew s
  Nat.beq C.place S.place && Nat.beq C.back S.back && Nat.beq C.hold S.hold && Nat.blt S.team P.crewCount && C.members.any (Nat.beq s) &&
    (!Nat.beq S.place P.sheet.n || Nat.ble C.members.length 1 && Nat.beq C.held 0) && Nat.beq S.fans.length (P.table s).length &&
      (S.fans.zip (P.table s)).all (P.fanOk s) && (P.items s).all (P.itemOk s)

noncomputable def levelOf (x : Nat) : Nat :=
  bif Nat.beq x (P.sheet.n + 1) then 0 else bif Nat.beq x P.sheet.n then P.sheet.top else (P.sheet.pos x).l

noncomputable def nearOk (C : Crew) (N : Near) : Bool :=
  Nat.ble (N.marks.map P.rate).sum N.toll && N.marks.all fun m => Nat.beq (P.edgeNo m) 0 && Nat.ble (P.levelOf C.place) (P.level m) &&
    Nat.blt (P.level m) (P.levelOf N.one) && Nat.blt (P.level m) (P.levelOf N.two)

/-- The largest sum of the shares in a class. -/
noncomputable def most (key : Nat) : Nat := bif Nat.beq (key % 2) 0 then 2 ^ P.sheet.κ else P.part (key / 2)

noncomputable def gang (C : Crew) : List Item := C.members.flatMap P.items

/-- **The check of the classes of a crew**: `W` bits are enough for the sum of all shares. -/
noncomputable def crewOk (i : Nat) (C : Crew) : Bool :=
  let W := P.sheet.κ + 12
  let all := ((P.gang C).map fun x => x.pick.gap * 2 ^ (W * x.pick.kind)).sum
  Nat.blt ((P.gang C).map fun x => x.pick.gap).sum (2 ^ W) &&
    (Nat.beq (i + 1) P.crewCount || Nat.blt C.code (P.crews.get (i + 1)).code) &&
      C.members.all (fun s => Nat.blt s P.route.count && Nat.beq (P.route.stop s).team i) &&
        Route.climbs (fun N => pairKey N.one N.two) C.nears && C.nears.all (P.nearOk C) &&
          (List.range C.count).all fun j => (Nat.beq (j + 1) C.count || Nat.blt (C.kinds.get j) (C.kinds.get (j + 1))) &&
            Nat.ble (cut W all j) (P.most (C.kinds.get j))

/-- The shares of the partners of a mark. -/
noncomputable def bondsOk : Bool := (List.range P.bondCount).all fun j =>
  (Nat.beq (j + 1) P.bondCount || Nat.blt (P.bonds.get j).key (P.bonds.get (j + 1)).key) &&
    Nat.ble ((P.bonds.get j).picks.map Prod.snd).sum (2 ^ P.sheet.κ)

/-- **The check of the marks**: those of an edge together are not more likely than the edge. -/
noncomputable def marksOk : Bool :=
  let W := P.sheet.κ + 24
  let all := ((List.range P.count).map fun i => P.rate i * 2 ^ (W * P.edgeNo i)).sum
  Nat.beq (P.edges >>> (20 * P.count)) 0 && Nat.beq (P.rates >>> ((P.sheet.κ + 1) * P.count)) 0 && Nat.blt P.count (2 ^ 20) &&
    (List.range P.count).all (fun i => Nat.ble (P.edgeNo i) P.sheet.m && Nat.ble (P.rate i) (2 ^ P.sheet.κ)) &&
      (List.range P.sheet.m).all fun e => Nat.ble (cut W all (e + 1)) (P.sheet.price e)

end Pool
end Grid
end LerProof
