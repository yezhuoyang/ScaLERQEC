import LerProof.LocalCheck
import LerProof.FewestPrice
/-!
# The checker for the tables of the search for the fewest faults

The tables give, for each node, the distances to the nodes of its neighbourhood, the prices of short walks that begin there,
and a few potentials: one for each class after a run and one for each group before a run.  What a gap costs and what a run
saves is not in the tables; the checker computes it from the distances.  As in `LerProof.LocalCheck`, the kernel checks one
node at a time, and a number has a lane for every node or for every slack.

The conditions on classes and groups are inclusions between sets of nodes.  A set is a number with a one in the lane of each of
its nodes, so an inclusion takes the kernel two steps.

**Speed.**  An operation on numbers costs the kernel little as long as they are short, and an application of a recursor costs a
few times as much, even if it only takes the next entry of a list.  `cond` and `&&` cost more than that, because the kernel
unfolds them step by step and replaces the universes in them each time.  So the functions below use recursors directly, their
lists have eight entries in one piece (`Pack`), and the potentials of a node are found in one step (`Shelf`).
-/
namespace LerProof
open DecoderProof

/-- `sel% c a b` is `cond c a b`. -/
macro:max "sel% " c:term:max a:term:max b:term:max : term => `(@Bool.rec (fun _ => _) $b $a $c)
syntax:35 term:36 " &&% " term:35 : term
syntax:30 term:31 " ||% " term:30 : term
macro_rules
  | `($a &&% $b) => `(@Bool.rec (fun _ => Bool) false $b $a)
  | `($a ||% $b) => `(@Bool.rec (fun _ => Bool) $b true $a)

/-! ## Lists for the kernel -/

/-- A list. -/
inductive Pack (α : Type) where
  | nil
  | one (a : α) (l : Pack α)
  | eight (a b c d e f g h : α) (l : Pack α)

namespace Pack
variable {α β : Type}

def list : Pack α → List α
  | nil => []
  | one a l => a :: l.list
  | eight a b c d e f g h l => a :: b :: c :: d :: e :: f :: g :: h :: l.list

/-- The same as `List.foldr`. -/
noncomputable def fold (p : α → β → β) (z : β) (l : Pack α) : β :=
  Pack.rec z (fun a _ ih => p a ih) (fun a b c d e f g h _ ih => p a (p b (p c (p d (p e (p f (p g (p h ih)))))))) l

theorem fold_eq (p : α → β → β) (z : β) (l : Pack α) : l.fold p z = l.list.foldr p z := by
  induction l with
  | nil => rfl
  | one a l ih => exact congrArg (p a) ih
  | eight a b c d e f g h l ih => exact congrArg (fun x => p a (p b (p c (p d (p e (p f (p g (p h x)))))))) ih

end Pack

/-- The number of a class or of a group. -/
inductive Slot where
  | s0 | s1 | s2 | s3 | s4 | s5 | s6 | s7 | s8 | s9 | s10 | s11 | s12 | s13 | s14 | s15

/-- An entry for each class, or for each group. -/
structure Shelf (α : Type) where
  (a0 a1 a2 a3 a4 a5 a6 a7 : α)
  (a8 a9 a10 a11 a12 a13 a14 a15 : α)

namespace Slot

noncomputable def num (s : Slot) : Nat := @Slot.rec (fun _ => Nat) 0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 s

/-- `p` holds for the first `J` slots. -/
noncomputable def below (p : Slot → Bool) (J : Nat) : Bool :=
    (Nat.ble J 0 ||% p .s0) &&% (Nat.ble J 1 ||% p .s1) &&% (Nat.ble J 2 ||% p .s2) &&% (Nat.ble J 3 ||% p .s3) &&%
    (Nat.ble J 4 ||% p .s4) &&% (Nat.ble J 5 ||% p .s5) &&% (Nat.ble J 6 ||% p .s6) &&% (Nat.ble J 7 ||% p .s7) &&%
    (Nat.ble J 8 ||% p .s8) &&% (Nat.ble J 9 ||% p .s9) &&% (Nat.ble J 10 ||% p .s10) &&% (Nat.ble J 11 ||% p .s11) &&%
    (Nat.ble J 12 ||% p .s12) &&% (Nat.ble J 13 ||% p .s13) &&% (Nat.ble J 14 ||% p .s14) &&% (Nat.ble J 15 ||% p .s15)

end Slot

/-- The entry in slot `s`. -/
noncomputable def Shelf.at {α : Type} (e : Shelf α) (s : Slot) : α := @Slot.rec (fun _ => α) e.a0 e.a1 e.a2 e.a3 e.a4 e.a5 e.a6 e.a7 e.a8 e.a9 e.a10 e.a11 e.a12 e.a13 e.a14 e.a15 s

/-- What a group of gaps says about the single faults that can follow, in the order of the links at the node: a fault is left out,
or it may follow and leads to a class. -/
inductive Choices where
  | nil
  | drop (l : Choices)
  | take (s : Slot) (l : Choices)

/-! ## Tables -/

/-- The tables that belong to one node, besides its detector and its links.
* `e`: distance to the nearer side of the boundary;
* `f`: no way to the far side is shorter;
* `len`: number of lanes of its potentials;
* `J`, `G`: the number of classes after a run that ended here, and of groups before a run from here;
* `col`: lane `h` is `ρ` minus the distance from `h` to this node, or zero;
* `hide`: bit `j` of lane `a` says that after a run that ended here in class `j` no gap leads to `a`;
* `mem`: bit `g` of lane `h` says that a gap from `h` arrives here in group `g`;
* `x`: for each class a number, whose lane `b` is the potential with slack `b`, scaled by `2^s`;
* `y`: the same for each group;
* `walk`: entry `k - 1` bounds in lane `c` the price of all walks from this node to `c` with `k` faults, scaled by `2^t`.

Class 0 hides no node, and group 0 knows nothing about the way before. -/
structure Spot where
  e : Nat
  f : Nat
  len : Nat
  J : Nat
  G : Nat
  col : Nat
  hide : Nat
  mem : Nat
  x : Shelf Nat
  y : Shelf Nat
  walk : List Nat

instance : Inhabited Spot :=
  let none : Shelf Nat := ⟨0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0⟩
  ⟨⟨0, 0, 0, 0, 0, 0, 0, 0, none, none, []⟩⟩

/-- All tables.  The numbers of nodes and links, the unit of slack, the tolerance `κ` and the scale `t` of the prices are those
of `base`, which describes the links and is shared with the checks of the statement. -/
structure FewestTables where
  base : Tables
  spots : Tree Spot
  /-- No link is heavier than `W`, no node is further than `M` from the boundary, and `ρ` is the radius of the distances. -/
  W : Nat
  M : Nat
  ρ : Nat
  /-- Runs are taken in pieces of at most `K` faults. -/
  K : Nat
  /-- Lane widths of distances, of prices of walks and of potentials, and the scale of the potentials. -/
  kd : Nat
  kr : Nat
  k : Nat
  s : Nat
  /-- No lane of a potential is above `2^cap`.  A sum over many gaps can be larger than one. -/
  cap : Nat
  /-- No potential has more lanes. -/
  L : Nat
  /-- Guard bits for distances, prices and potentials, and a one in each lane for a distance and for a potential. -/
  Hd : Nat
  Hr : Nat
  H : Nat
  ones : Nat
  unit : Nat

namespace FewestTables
open Tables (cut isFill)

/-- Entry number `k` of a list of numbers. -/
noncomputable def pick (l : List Nat) : Nat → Nat :=
  List.rec (fun _ => 0) (fun a _ ih k => sel% (Nat.beq k 0) a (ih (Nat.sub k 1))) l

/-- `p` holds below `K`. -/
noncomputable def upTo (p : Nat → Bool) (K : Nat) : Bool := Nat.rec true (fun k ih => p k &&% ih) K

variable (C : FewestTables)

abbrev n : Nat := C.base.shape.n
abbrev u : Nat := C.base.shape.δ
abbrev κ : Nat := C.base.shape.κ
abbrev t : Nat := C.base.shape.t

noncomputable def spot (a : Nat) : Spot := C.spots.get a

/-- A node with its tables and the first bit of its lane. -/
structure Ref where
  a : Nat
  bit : Nat
  s : Spot
  bit_eq : Nat.mul C.kd a = bit
  spot_eq : C.spot a = s

/-- A link, seen from one of its ends, with the node at the other end. -/
structure Arm where
  i : Nat
  l : Link
  to : C.Ref
  link_eq : C.base.link i = l

/-- A gap to a node, where it arrives in group `g`. -/
structure Gap where
  to : C.Ref
  g : Slot

/-! ## Numbers with a lane for each node -/

/-- The lane of node `r`. -/
def at' (x : Nat) (r : C.Ref) : Nat := Nat.mod (Nat.shiftRight x r.bit) (Nat.pow 2 C.kd)

/-- The set of the node `r`. -/
def one (r : C.Ref) : Nat := Nat.shiftLeft 1 r.bit

/-- Compare the lanes of all nodes. -/
def le (x y : Nat) : Bool := lanesOk C.kd (Nat.add C.n 2) C.Hd x y

/-- Add `c` to the lane of every node. -/
def lift (x c : Nat) : Nat := Nat.add x (Nat.mul c C.ones)

/-- The set of the nodes where `x + c ≤ y + c'`. -/
def above (x c y c' : Nat) : Nat :=
  Nat.shiftRight (Nat.land (Nat.sub (Nat.lor (lift C y c') C.Hd) (lift C x c)) C.Hd) (Nat.sub C.kd 1)

/-- The set of the nodes with a distance below the radius. -/
def seen (col : Nat) : Nat := above C 0 1 col 0

/-- The set of the nodes where bit `j` of the lane is set. -/
def level' (x j : Nat) : Nat := Nat.land (Nat.shiftRight x j) C.ones

/-- Every node of `x` is in `y`. -/
def within (x y : Nat) : Bool := Nat.beq (Nat.land x y) x

/-! ## Slack -/

/-- The number of units that cover `x`. -/
def up (x : Nat) : Nat := Nat.div (Nat.add x (Nat.sub C.u 1)) C.u

/-- The largest slack at a node, and the slack with which a chain may end after a run. -/
def topAt (r : C.Ref) : Nat := up C (Nat.add (Nat.mul 2 r.s.e) C.κ)
def closeAt (r : C.Ref) : Nat := up C (Nat.add r.s.f r.s.e)

section
variable (near far b : C.Ref) (arms : List C.Arm) (inner cuts : Pack C.Gap) (longs : Pack C.Ref)

/-- Units that a gap from `b` to `r` costs. -/
def gapOf (r : C.Ref) : Nat :=
  Nat.div (Nat.sub (Nat.add (Nat.sub C.ρ (at' C b.s.col r)) b.s.e) r.s.e) C.u

/-- Joining `b` and `r` costs at most this, directly or through the boundary. -/
noncomputable def wayOf (r : C.Ref) : Nat :=
  sel% (Nat.beq (at' C b.s.col r) 0 ||% Nat.ble (Nat.add b.s.e r.s.e) (Nat.sub C.ρ (at' C b.s.col r)))
    (Nat.add b.s.e r.s.e) (Nat.sub C.ρ (at' C b.s.col r))

/-- Units that a run from `b` to `r` saves. -/
noncomputable def gainOf (r : C.Ref) : Nat := up C (Nat.sub (Nat.add (wayOf C b r) r.s.e) b.s.e)

/-! ## Links and distances -/

/-- The arm `A` is a link at `b`.  It shortens neither a distance nor the way to the boundary.  A way never leaves the far side
and never enters the near side. -/
noncomputable def armOk (A : C.Arm) : Bool :=
  let w := A.l.w
  let r := A.to
  (Nat.beq A.l.u b.a &&% Nat.beq A.l.v r.a ||% Nat.beq A.l.v b.a &&% Nat.beq A.l.u r.a)
    &&% Nat.blt A.i C.base.shape.m &&% Nat.ble w C.W &&% Nat.ble b.s.e (Nat.add r.s.e w)
    &&% (Nat.beq b.a far.a ||% Nat.beq r.a near.a ||% Nat.ble b.s.f (Nat.add w r.s.f))
    &&% (Nat.beq b.a near.a ||% Nat.beq r.a far.a ||% sel% (Nat.beq r.a near.a)
      (Nat.ble C.ρ (Nat.add (at' C b.s.col near) w)) (le C r.s.col (lift C b.s.col w)))

/-- The arms are the links that are listed at `b`. -/
noncomputable def listed (arms : List C.Arm) : List Nat → Bool :=
  List.rec (fun is => List.rec true (fun _ _ _ => false) is)
    (fun A _ ih is => List.rec false (fun i is _ => Nat.beq A.i i &&% ih is) is) arms

/-- The nodes from which a shortest way to `b` ends with one of the arms. -/
noncomputable def hits (arms : List C.Arm) : Nat :=
  List.rec 0 (fun A _ ih =>
    let w := A.l.w
    let r := A.to
    Nat.lor ih (sel% (Nat.beq r.a far.a) 0 (sel% (Nat.beq r.a near.a)
      (sel% (Nat.ble (Nat.add (at' C b.s.col near) w) C.ρ) (one C near) 0) (above C b.s.col w r.s.col 0)))) arms

/-- Distances to `b` and to the boundary. -/
noncomputable def armsOk : Bool :=
  listed C arms (C.base.row b.a).adj &&% every (armOk C near far b) arms
    &&% (Nat.beq b.a near.a ||% within (seen C b.s.col) (Nat.lor (hits C near far b arms) (Nat.lor (one C b) (one C far))))
    &&% sel% (Nat.beq b.a far.a ||% Nat.beq b.a near.a) (Nat.beq b.s.e 0)
      (among (fun A => Nat.ble (Nat.add A.to.s.e A.l.w) b.s.e) arms)
    &&% (sel% (Nat.beq b.a far.a) (Nat.beq b.s.f 0) true)

/-- The lanes of the distances, which are the same from both sides. -/
noncomputable def colOk : Bool :=
  Nat.beq (at' C b.s.col b) C.ρ &&% fitsOk C.kd (Nat.add C.n 2) C.Hd b.s.col (Nat.mul C.ρ C.ones) &&% Nat.ble b.s.e C.M
    &&% Nat.beq (at' C b.s.col near) (at' C near.s.col b) &&% Nat.beq (at' C b.s.col far) (at' C far.s.col b)

/-! ## Walks -/

/-- Prices of all walks from `r` with `k` faults. -/
noncomputable def level (r : C.Ref) (k : Nat) : Nat :=
  sel% (Nat.beq k 0) (Nat.shiftLeft (Nat.pow 2 C.t) (Nat.mul C.kr r.a)) (pick r.s.walk (Nat.sub k 1))

/-- Prices of all walks from `b` with one more fault, by their first fault. -/
noncomputable def stepSum (k : Nat) : Nat :=
  List.rec 0 (fun A _ ih => sel% (Nat.beq A.to.a near.a) ih (Nat.add ih (Nat.mul A.l.q (level C A.to k)))) arms

noncomputable def walksOk : Bool :=
  Nat.blt (Nat.mul (Nat.succ (count arms)) (Nat.pow 2 (Nat.add (Nat.mul 2 C.t) 2))) (Nat.pow 2 (Nat.sub C.kr 1))
    &&% upTo (fun k =>
      fitsOk C.kr (Nat.add C.n 2) C.Hr (level C b (Nat.succ k)) (Nat.shiftRight C.Hr (Nat.sub C.kr (Nat.add C.t 2)))
      &&% lanesOk C.kr (Nat.add C.n 2) C.Hr (stepSum C near arms k) (Nat.shiftLeft (level C b (Nat.succ k)) C.t)) C.K

/-- Prices of all walks from `b` with two up to `K` faults. -/
noncomputable def many : Nat := Nat.rec 0 (fun k ih => Nat.add ih (level C b (Nat.add k 2))) (Nat.sub C.K 1)

/-- The lanes of `b` and of the nodes in the list. -/
noncomputable def lanesAt : Nat :=
  longs.fold (fun r ih => Nat.lor ih (Nat.shiftLeft (Nat.sub (Nat.pow 2 C.kr) 1) (Nat.mul C.kr r.a)))
    (Nat.shiftLeft (Nat.sub (Nat.pow 2 C.kr) 1) (Nat.mul C.kr b.a))

/-! ## Gaps -/

/-- The nodes where the gaps end. -/
noncomputable def goals : Nat :=
  cuts.fold (fun g ih => Nat.lor ih (one C g.to)) (inner.fold (fun g ih => Nat.lor ih (one C g.to)) 0)

/-- The nodes that are reached from `b` on a shortest way through a node where a gap is cut. -/
noncomputable def covers : Nat :=
  cuts.fold (fun g ih => Nat.lor ih (above C b.s.col (Nat.sub C.ρ (at' C b.s.col g.to)) g.to.s.col 0)) 0

/-- Zero if a gap arrives in the right group, and the potentials there have enough lanes. -/
noncomputable def gapFault (g : C.Gap) : Nat :=
  Nat.add (Nat.sub 1 (Nat.mod (Nat.shiftRight g.to.s.mem (Nat.add b.bit g.g.num)) 2))
    (Nat.sub (Nat.succ (topAt C b)) (Nat.add (gapOf C b g.to) g.to.s.len))

/-- The gaps lead to other nodes, from which no link leaves the radius, and they reach every node, directly or through a cut.
No gap is cut close to its beginning. -/
noncomputable def gapsOk : Bool :=
  let out := Nat.lor (one C b) (Nat.lor (one C near) (one C far))
  Nat.beq (cuts.fold (fun g ih => Nat.add ih (gapFault C b g)) (inner.fold (fun g ih => Nat.add ih (gapFault C b g)) 0)) 0
    &&% Nat.beq (Nat.land (goals C inner cuts) out) 0
    &&% within (goals C inner cuts) (above C 0 (Nat.succ C.W) b.s.col 0)
    &&% within (seen C b.s.col) (Nat.lor (Nat.lor (goals C inner cuts) (covers C b cuts)) out)
    &&% Nat.beq (cuts.fold (fun g ih => Nat.add ih (Nat.sub C.ρ (Nat.mul 4 (Nat.sub C.ρ (at' C b.s.col g.to))))) 0) 0

/-! ## Potentials -/

/-- The number `x` has lanes for all slacks, none of them above the cap, and it is constant from lane `top` on. -/
noncomputable def shapeOk (x : Nat) : Bool :=
  let top := topAt C b
  fitsOk C.k b.s.len C.H x (Nat.shiftLeft C.unit C.cap)
    &&% Nat.beq (Nat.shiftRight x (Nat.mul C.k top))
      (Nat.mul (cut C.k x top) (Nat.mod C.unit (Nat.pow 2 (Nat.mul C.k (Nat.sub b.s.len top)))))

/-- After a run that ended at `b` in class `j`, no gap leads to `r`. -/
def hidden (j : Nat) (r : C.Ref) : Bool := Nat.beq (Nat.mod (Nat.shiftRight b.s.hide (Nat.add r.bit j)) 2) 1

/-- The potential after a gap, without and with that after a cut. -/
noncomputable def innerTerm (g : C.Gap) : Nat := Nat.shiftLeft (g.to.s.y.at g.g) (Nat.mul C.k (gapOf C b g.to))
noncomputable def cutTerm (g : C.Gap) : Nat :=
  Nat.shiftLeft (Nat.add (g.to.s.y.at g.g) g.to.s.x.a0) (Nat.mul C.k (gapOf C b g.to))

/-- Sum over the other end of a gap from `b` to a node that is not hidden. -/
noncomputable def gapSum (j : Nat) : Nat :=
  cuts.fold (fun g ih => sel% (hidden C b j g.to) ih (Nat.add ih (cutTerm C b g)))
    (inner.fold (fun g ih => sel% (hidden C b j g.to) ih (Nat.add ih (innerTerm C b g)))
      (sel% (Nat.beq b.a near.a) b.s.y.a0 0))

/-- A class after a run that ended at `b`. -/
noncomputable def leaveOk (j : Slot) : Bool :=
  let c := Nat.succ (topAt C b)
  let d := closeAt C b
  let x := b.s.x.at j
  shapeOk C b x
    &&% (Nat.ble c d ||% leOk C.k (Nat.sub c d) C.H (Nat.shiftLeft (Nat.mod C.unit (Nat.pow 2 (Nat.mul C.k (Nat.sub c d)))) C.s)
        (Nat.shiftRight x (Nat.mul C.k d)))
    &&% (Nat.beq b.a far.a ||% leOk C.k (sel% (Nat.ble c d) c d) C.H (gapSum C near b inner cuts j.num) x)

/-- The potential after the fault `A` in class `s`, moved down by what the fault saves, times the price of the fault. -/
noncomputable def armTerm (A : C.Arm) (s : Slot) : Nat :=
  Nat.mul A.l.q (Nat.shiftRight (A.to.s.x.at s) (Nat.mul C.k (gainOf C b A.to)))

/-- Sum over the single faults that a group allows. -/
noncomputable def armSum (l : Choices) : Nat :=
  List.rec (fun _ => 0) (fun A _ ih l =>
    @Choices.rec (fun _ => Nat) 0 (fun l _ => ih l) (fun s l _ => Nat.add (ih l) (armTerm C b A s)) l) arms l

/-- Sum over the pieces of longer runs: a run ends there, or it goes on. -/
noncomputable def longSum : Nat :=
  longs.fold (fun r ih => Nat.add ih (Nat.shiftRight
    (Nat.add (Nat.mul (cut C.kr (many C b) r.a) r.s.x.a0) (Nat.mul (cut C.kr (level C b C.K) r.a) r.s.y.a0))
    (Nat.mul C.k (gainOf C b r)))) 0

/-- The list has all nodes where a longer run may end, and their potentials have enough lanes. -/
noncomputable def longsOk : Bool :=
  within (many C b) (lanesAt C b longs)
    &&% Nat.beq (longs.fold (fun r ih => Nat.add ih (Nat.sub (Nat.succ (Nat.add (topAt C b) (gainOf C b r))) r.s.len)) 0) 0

/-- The nodes from which a way to `b` gets shorter without the fault `A`, or when `A` is turned round. -/
noncomputable def without (A : C.Arm) : Nat := above C b.s.col (wayOf C b A.to) A.to.s.col 0
def turned (A : C.Arm) : Nat := Nat.land (above C b.s.col b.s.e A.to.s.col A.to.s.e) (seen C A.to.s.col)

/-- The nodes to which the way from the end of `A` gets shorter without the fault `A`, or when `A` is turned round.  Of two
directions that are as good as each other, the one of the link counts. -/
noncomputable def without' (A : C.Arm) : Nat := above C A.to.s.col (wayOf C b A.to) b.s.col 0
noncomputable def turned' (A : C.Arm) : Nat :=
  Nat.land (above C A.to.s.col (sel% (Nat.beq A.l.u b.a) (Nat.succ A.to.s.e) A.to.s.e) b.s.col b.s.e) (seen C b.s.col)

/-- The class after the fault `A` hides only nodes to which the way is shorter without `A`. -/
noncomputable def aloneOk (A : C.Arm) (s : Slot) : Bool := within (level' C A.to.s.hide s.num) (without' C b A)

/-- Or also nodes to which it is shorter with `A` turned round, if this does not make the way to `b` longer. -/
noncomputable def backOk (mem : Nat) (A : C.Arm) (s : Slot) : Bool :=
  aloneOk C b A s ||% (within mem (turned C b A) &&% sel% (Nat.beq A.to.a far.a) false
    (within (level' C A.to.s.hide s.num) (Nat.lor (without' C b A) (turned' C b A))))

/-- A single fault from `b`, which does not enter the near side, leads to a class that the node has, and the potential there has
enough lanes. -/
noncomputable def goesOk (A : C.Arm) (s : Slot) : Bool :=
  Nat.blt s.num A.to.s.J &&% Nat.blt (Nat.add (topAt C b) (gainOf C b A.to)) A.to.s.len

/-- The choices of the group with the members `mem`: a fault that is left out makes the way to `b` longer. -/
noncomputable def choicesOk (mem : Nat) (l : Choices) : Bool :=
  List.rec (fun l => @Choices.rec (fun _ => Bool) true (fun _ _ => false) (fun _ _ _ => false) l) (fun A _ ih l =>
    @Choices.rec (fun _ => Bool) false (fun l _ => (Nat.beq A.to.a near.a ||% within mem (without C b A)) &&% ih l)
      (fun s l _ => goesOk C b A s &&% backOk C far b mem A s &&% ih l) l) arms l

/-- The choices of the first group: every fault may follow, and nothing is known about the way before. -/
noncomputable def freeOk (l : Choices) : Bool :=
  List.rec (fun l => @Choices.rec (fun _ => Bool) true (fun _ _ => false) (fun _ _ _ => false) l) (fun A _ ih l =>
    @Choices.rec (fun _ => Bool) false (fun l _ => Nat.beq A.to.a near.a &&% ih l)
      (fun s l _ => goesOk C b A s &&% aloneOk C b A s &&% ih l) l) arms l

/-- The potential of a group before a run from `b`. -/
noncomputable def enterOk (y : Nat) (l : Choices) : Bool :=
  leOk C.k (Nat.succ (topAt C b)) C.H (Nat.add (longSum C b longs) (armSum C b arms l)) (Nat.shiftLeft y C.t)

/-- The prices of everything that can follow a gap to `b`. -/
noncomputable def loads : Nat :=
  longs.fold (fun r ih => Nat.add ih (Nat.add (cut C.kr (many C b) r.a) (cut C.kr (level C b C.K) r.a)))
    (List.rec 0 (fun A _ ih => Nat.add ih A.l.q) arms)

/-- Lanes for all slacks, and room for all sums. -/
noncomputable def roomOk : Bool :=
  Nat.blt (topAt C b) b.s.len &&% Nat.ble b.s.len C.L &&% Nat.blt 0 b.s.J
    &&% Nat.beq (level' C b.s.hide 0) 0
    &&% Nat.blt (Nat.mul (loads C b arms longs) (Nat.pow 2 C.cap)) (Nat.pow 2 (Nat.sub C.k 1))
    &&% Nat.blt (Nat.mul (cuts.fold (fun _ ih => Nat.add ih 2) (inner.fold (fun _ ih => Nat.add ih 1) 1)) (Nat.pow 2 C.cap))
      (Nat.pow 2 (Nat.sub C.k 1))

/-- What a node checks before a run: the walks, the gaps, and the groups with their choices. -/
noncomputable def groupsOk (choices : Shelf Choices) : Bool :=
  walksOk C near b arms &&% gapsOk C near far b inner cuts &&% longsOk C b longs
    &&% Nat.blt 0 b.s.G &&% Nat.beq (Nat.land b.s.mem (Nat.mul (Nat.sub (Nat.pow 2 16) (Nat.pow 2 b.s.G)) C.ones)) 0
    &&% freeOk C near b arms choices.a0
    &&% Slot.below (fun g => shapeOk C b (b.s.y.at g) &&% enterOk C b arms longs (b.s.y.at g) (choices.at g)
      &&% (Nat.beq g.num 0 ||% choicesOk C near far b arms (level' C b.s.mem g.num) (choices.at g))) b.s.G

/-- All checks at node `b`.  No way leaves the far side, so its walks have no prices and its group has no potential. -/
noncomputable def spotOk (choices : Shelf Choices) : Bool :=
  armsOk C near far b arms &&% colOk C near far b &&% roomOk C b arms inner cuts longs
    &&% Slot.below (leaveOk C near far b inner cuts) b.s.J
    &&% sel% (Nat.beq b.a far.a) (Nat.beq b.s.y.a0 0 &&% List.rec true (fun _ _ _ => false) b.s.walk)
      (groupsOk C near far b arms inner cuts longs choices)

end

/-- Numbering of the tables, guard constants, and room for all sums. -/
noncomputable def sizesOk : Bool :=
  let N := Nat.add C.n 2
  C.spots.fills 0 N &&% Nat.blt C.W C.ρ &&% Nat.ble 2 C.K &&% Nat.ble 16 C.kd
    &&% Nat.blt (Nat.add (Nat.mul 2 (Nat.add C.ρ C.M)) (Nat.add C.W 1)) (Nat.pow 2 (Nat.sub C.kd 1))
    &&% Nat.ble (Nat.add C.t 3) C.kr &&% Nat.ble C.s C.cap &&% Nat.blt (Nat.add C.cap C.t) (Nat.sub C.k 1)
    &&% Nat.blt (Nat.mul C.K (Nat.pow 2 (Nat.add C.t 1))) (Nat.pow 2 (Nat.sub C.kr 1))
    &&% isFill C.kd (Nat.pow 2 (Nat.sub C.kd 1)) N C.Hd &&% isFill C.kd 1 N C.ones
    &&% isFill C.kr (Nat.pow 2 (Nat.sub C.kr 1)) N C.Hr
    &&% isFill C.k (Nat.pow 2 (Nat.sub C.k 1)) C.L C.H &&% isFill C.k 1 C.L C.unit

/-- Node `b` has passed the checks. -/
inductive Checked (near far : C.Ref) : Nat → Prop
  | mk (b : C.Ref) (arms : List C.Arm) (inner cuts : Pack C.Gap) (longs : Pack C.Ref) (choices : Shelf Choices)
      (h : spotOk C near far b arms inner cuts longs choices = true) : Checked near far b.a

/-- All nodes have passed the checks. -/
structure Sites (near far : C.Ref) : Prop where
  base : C.base.sizesOk = true
  links : C.base.linksOk = true
  sizes : C.sizesOk = true
  near_eq : near.a = C.n + 1
  far_eq : far.a = C.n
  site : ∀ b ≤ C.n + 1, C.Checked near far b

end FewestTables
end LerProof
