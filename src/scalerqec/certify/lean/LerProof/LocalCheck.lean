import LerProof.LocalOrder
import LerProof.Check
/-!
# The checker for local tables

Every node has a neighbourhood, the nodes within a radius `ρ` that is larger than any link.  A certificate lists for each
node its links and the other nodes of its neighbourhood, and gives distances, prices and potentials.  The kernel checks
one node at a time and looks only at the tables of the listed nodes.  So the work grows with the number of nodes, not with
the number of pairs.

A search of the table for each neighbour would take most of the time.  Instead the lists refer to constants, one for each
node, which come with a proof that they are the entries of the table (`Ref`).  Every step of the kernel counts, so the
functions below use `Nat.add` or `Nat.beq` in place of the notation, which the kernel would have to unfold each time.
-/
namespace LerProof
open DecoderProof

/-! ## Fast forms of some functions -/

/-- The same as `lanesLe`. -/
def lanesOk (k n H x y : Nat) : Bool :=
  let x := Nat.mod x (Nat.pow 2 (Nat.mul k n))
  let y := Nat.mod y (Nat.pow 2 (Nat.mul k n))
  Nat.beq (Nat.land x H) 0 && Nat.beq (Nat.land (Nat.sub (Nat.lor y H) x) H) H

/-- The same as `Tables.le`. -/
def leOk (k n H x y : Nat) : Bool := lanesOk k n (Nat.mod H (Nat.pow 2 (Nat.mul k n))) x y

/-- The same as `Tables.fits`. -/
def fitsOk (k n H x top : Nat) : Bool := Nat.blt x (Nat.pow 2 (Nat.mul k n)) && leOk k n H x top

theorem lanesOk_eq (k n H x y : Nat) : lanesOk k n H x y = lanesLe k n H x y := by
  rw [Bool.eq_iff_iff, lanesOk, lanesLe, Bool.and_eq_true, Bool.and_eq_true, Nat.beq_eq, Nat.beq_eq, beq_iff_eq, beq_iff_eq]
  exact Iff.rfl

theorem leOk_eq (k n H x y : Nat) : leOk k n H x y = Tables.le k n H x y := lanesOk_eq ..

theorem fitsOk_eq (k n H x top : Nat) : fitsOk k n H x top = Tables.fits k n H x top := by
  rw [fitsOk, leOk_eq]; rfl

section
variable {α : Type}

/-- The same as `List.all`, `List.any` and `List.length`. -/
noncomputable def every (p : α → Bool) (l : List α) : Bool := List.rec true (fun a _ ih => cond (p a) ih false) l
noncomputable def among (p : α → Bool) (l : List α) : Bool := List.rec false (fun a _ ih => cond (p a) true ih) l
noncomputable def count (l : List α) : Nat := List.rec 0 (fun _ _ ih => Nat.succ ih) l

theorem every_eq (p : α → Bool) (l : List α) : every p l = l.all p := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.all_cons, ← ih]; change cond (p a) (every p l) false = _; cases p a <;> rfl

theorem among_eq (p : α → Bool) (l : List α) : among p l = l.any p := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.any_cons, ← ih]; change cond (p a) true (among p l) = _; cases p a <;> rfl

theorem count_eq (l : List α) : count l = l.length := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.length_cons, ← ih]; rfl

end

/-- The tables that belong to one node, besides its detector and its links.  The nodes are numbered, and a number with one
lane for each node belongs to a fixed one of them.
* `e`: joining the node to the boundary costs at most this;
* `f`: no way to the far side is shorter;
* `stop`: after a run that ended here, the search stops from this lane on;
* `col`: lane `h` is `ρ` minus the distance from `h` to this node, or zero;
* `run`: lane `a` bounds the price of all runs from `a` to this node, scaled by `2^t`;
* `gap`: lane `a` is the least that a gap from this node to `a` costs, in units of `δ`;
* `gain`: lane `c` is the most that a run from this node to `c` saves;
* `x`: lane `j` is the potential after a run that ended here with slack `j - z`, scaled by `2^s`;
* `y`: lane `j` is the potential before a run from here with slack `j - z`, scaled by `2^s`;
* `both`: the sum of `x` and `y`;
* `hop`: lane `c` is at most the number of faults that a run from this node to `c` needs (used only by `LocalCount`). -/
structure Site where
  e : Nat
  f : Nat
  stop : Nat
  col : Nat
  run : Nat
  gap : Nat
  gain : Nat
  x : Nat
  y : Nat
  both : Nat
  hop : Nat
deriving Inhabited

/-- All tables.  The numbers of nodes and links, the unit `δ`, the tolerance `κ` and the scale `t` of the prices are those
of `base`, which describes the links and is shared with the checks of the statement. -/
structure LocalTables where
  base : Tables
  sites : Tree Site
  /-- Lane `a` is the entry `e` of node `a`. -/
  edge : Nat
  /-- No link is heavier than `W`, and `ρ` is the radius of a neighbourhood. -/
  W : Nat
  ρ : Nat
  /-- Lane widths of distances, of run prices and of potentials. -/
  kd : Nat
  kr : Nat
  k : Nat
  /-- Scale of the potentials. -/
  s : Nat
  /-- Lane of slack zero, number of lanes for slacks, and spare lanes above them, enough for the largest gain. -/
  z : Nat
  B : Nat
  G : Nat
  /-- Guard bits for distances, prices and potentials, and a one in each lane for a distance and for a potential. -/
  Hd : Nat
  Hr : Nat
  H : Nat
  ones : Nat
  unit : Nat

namespace LocalTables
open Tables (cut down up isFill)
variable (C : LocalTables)

abbrev n : Nat := C.base.shape.n
abbrev δ : Nat := C.base.shape.δ

noncomputable def site (a : Nat) : Site := C.sites.get a

/-- The number of bits of a number with one lane for each node. -/
def span : Nat := Nat.mul C.kd (Nat.add C.n 2)

/-- A node with its tables and the first bit of its lane.  The number `mark` has a one in the lane of the node, and another
one above all lanes. -/
structure Ref where
  a : Nat
  bit : Nat
  mark : Nat
  s : Site
  bit_eq : Nat.mul C.kd a = bit
  mark_eq : Nat.add (Nat.shiftLeft 1 bit) (Nat.shiftLeft 1 C.span) = mark
  site_eq : C.site a = s

/-- A link, seen from one of its ends, with the node at the other end. -/
structure Arm where
  i : Nat
  l : Link
  to : C.Ref
  link_eq : C.base.link i = l

/-- The lane of node `r` in a number with one lane for each node. -/
def at' (x : Nat) (r : C.Ref) : Nat := Nat.mod (Nat.shiftRight x r.bit) (Nat.pow 2 C.kd)

/-- A one in the lane of node `r`. -/
def one (r : C.Ref) : Nat := Nat.shiftLeft 1 r.bit

/-- Compare the lanes of all nodes. -/
def le (x y : Nat) : Bool := lanesOk C.kd (Nat.add C.n 2) C.Hd x y

/-- One in the lanes where `x ≤ y`. -/
def cmp (x y : Nat) : Nat := Nat.shiftRight (Nat.land (Nat.sub (Nat.lor y C.Hd) x) C.Hd) (Nat.sub C.kd 1)

/-- Clear the lane of `r` in a number whose lanes are zero or one. -/
def drop (x : Nat) (r : C.Ref) : Nat := Nat.sub (Nat.lor x (one C r)) (one C r)

section
variable (near far b : C.Ref) (arms : List C.Arm) (inner rim : List C.Ref)

/-! ## Links -/

/-- The arm `A` is a link at `b`.  It shortens neither a distance nor the way to the far side.  A way never leaves the far
side and never enters the near side. -/
noncomputable def armOk (A : C.Arm) : Bool :=
  let w := A.l.w
  let r := A.to
  (Nat.beq A.l.u b.a && Nat.beq A.l.v r.a || Nat.beq A.l.v b.a && Nat.beq A.l.u r.a)
    && Nat.blt A.i C.base.shape.m && Nat.ble w C.W
    && (Nat.beq b.a far.a || Nat.beq r.a near.a || Nat.ble b.s.f (Nat.add w r.s.f))
    && (Nat.beq b.a near.a || Nat.beq r.a far.a || cond (Nat.beq r.a near.a)
      (Nat.ble C.ρ (Nat.add (at' C b.s.col near) w)) (le C r.s.col (Nat.add b.s.col (Nat.mul w C.ones))))

/-- The arms are the links that are listed at `b`. -/
noncomputable def listed (arms : List C.Arm) : List Nat → Bool :=
  List.rec (fun is => List.rec true (fun _ _ _ => false) is)
    (fun A _ ih is => List.rec false (fun i is _ => Nat.beq A.i i && ih is) is) arms

/-- For each `h`, the number of links through which the distance from `h` to `b` is attained. -/
noncomputable def hits (arms : List C.Arm) : Nat :=
  List.rec 0 (fun A _ ih =>
    let w := A.l.w
    let r := A.to
    Nat.add ih (cond (Nat.beq r.a far.a) 0 (cond (Nat.beq r.a near.a)
      (cond (Nat.ble (Nat.add (at' C b.s.col near) w) C.ρ) (one C near) 0)
      (cmp C (Nat.add b.s.col (Nat.mul w C.ones)) r.s.col)))) arms

/-- Price of all runs to `b`, by their last fault.  The empty run from `b` counts as well. -/
noncomputable def runSum (arms : List C.Arm) : Nat :=
  List.rec (Nat.shiftLeft (Nat.pow 2 (Nat.mul 2 C.base.shape.t)) (Nat.mul C.kr b.a)) (fun A _ ih =>
    cond (Nat.beq A.to.a far.a) ih (Nat.add ih (Nat.mul A.l.q A.to.s.run))) arms

/-- Distances to `b` and prices of the runs to `b`. -/
noncomputable def armsOk : Bool :=
  let t := C.base.shape.t
  listed C arms (C.base.row b.a).adj && every (armOk C near far b) arms
    && Nat.blt (Nat.mul (Nat.succ (count arms)) (Nat.pow 2 (Nat.add (Nat.mul 2 t) 2))) (Nat.pow 2 (Nat.sub C.kr 1))
    && Nat.blt (count arms) (Nat.pow 2 (Nat.sub C.kd 1))
    && fitsOk C.kr (Nat.add C.n 2) C.Hr b.s.run (Nat.shiftRight C.Hr (Nat.sub C.kr (Nat.add t 2)))
    && cond (Nat.beq b.a near.a) (Nat.beq b.s.run (Nat.shiftLeft (Nat.pow 2 t) (Nat.mul C.kr b.a)))
      (le C (drop C (drop C (cmp C C.ones b.s.col) far) b) (hits C near far b arms)
        && lanesOk C.kr (Nat.add C.n 2) C.Hr (runSum C far b arms) (Nat.shiftLeft b.s.run t))
    && cond (Nat.beq b.a far.a || Nat.beq b.a near.a) (Nat.beq b.s.e 0)
      (among (fun A => Nat.ble (Nat.add A.to.s.e A.l.w) b.s.e) arms)
    && cond (Nat.beq b.a far.a) (Nat.beq b.s.f 0) true

/-! ## Distances as seen from `b` -/

/-- The distances from `b`, read from its own column, and what they imply for gaps and runs. -/
noncomputable def colOk : Bool :=
  let ρs := Nat.mul C.ρ C.ones
  let saved := Nat.mul C.δ b.s.gain
  Nat.beq (at' C b.s.col b) C.ρ && fitsOk C.kd (Nat.add C.n 2) C.Hd b.s.col ρs
    && Nat.beq (at' C b.s.col near) (at' C near.s.col b) && Nat.beq (at' C b.s.col far) (at' C far.s.col b)
    && Nat.beq (at' C C.edge b) b.s.e
    && fitsOk C.kd (Nat.add C.n 2) C.Hd b.s.gap (Nat.mul (down C.base.shape C.ρ) C.ones)
    && le C (Nat.add (Nat.mul C.δ b.s.gap) b.s.col) ρs
    && fitsOk C.kd (Nat.add C.n 2) C.Hd b.s.gain (Nat.mul C.G C.ones)
    && le C (cmp C C.ones b.s.col) (Nat.add (cmp C ρs (Nat.add saved b.s.col))
      (cmp C (Nat.add C.edge (Nat.mul b.s.e C.ones)) saved))

/-! ## The neighbourhood -/

/-- Each lane counts how often its node is listed, and the lane above all of them counts the list. -/
noncomputable def marks (l : List C.Ref) : Nat := List.rec 0 (fun r _ ih => Nat.add ih r.mark) l

/-- All nodes of the neighbourhood are listed.  At the nodes of `inner` no way can leave it. -/
noncomputable def listsOk : Bool :=
  let I := marks C inner
  let R := marks C rim
  let len := Nat.add (Nat.shiftRight I C.span) (Nat.shiftRight R C.span)
  Nat.blt (Nat.add len 3) (Nat.pow 2 (Nat.sub C.kd 2))
    && Nat.blt (Nat.mul (Nat.add len 2) (Nat.pow 2 (Nat.add (Nat.add C.s C.base.shape.t) 3))) (Nat.pow 2 (Nat.sub C.k 1))
    && le C (cmp C C.ones b.s.col) (Nat.add (Nat.add I R) (Nat.add (Nat.add (one C b) (one C near)) (one C far)))
    && le C I (cmp C (Nat.mul (Nat.succ C.W) C.ones) b.s.col)

/-! ## Potentials -/

/-- Lane above which the potentials at `b` are constant. -/
def capAt : Nat := Nat.add C.z (up C.base.shape b.s.e)

/-- Slacks below `-dipAt b` cannot be recovered by a segment that ends at `b`. -/
def dipAt : Nat := down C.base.shape (Nat.add b.s.e C.base.shape.κ)

/-- After a run that ended at `b` the chain cannot close below this lane, so the search may stop here, or earlier. -/
def closeAt : Nat := Nat.add (Nat.sub C.z (dipAt C far)) (down C.base.shape b.s.f)

/-- The number `x` has lanes for all slacks, none of them above one, and it is constant from lane `c` on. -/
def shapeOk (c x : Nat) : Bool :=
  let N := Nat.add C.B C.G
  fitsOk C.k N C.H x (Nat.shiftLeft C.unit C.s)
    && Nat.beq (Nat.shiftRight x (Nat.mul C.k c)) (Nat.mul (cut C.k x c) (Nat.mod C.unit (Nat.pow 2 (Nat.mul C.k (Nat.sub N c)))))

/-- `x ≤ y` in the lanes from `lo` up to `hi`. -/
def between (lo hi x y : Nat) : Bool :=
  leOk C.k (Nat.sub hi lo) C.H (Nat.shiftRight x (Nat.mul C.k lo)) (Nat.shiftRight y (Nat.mul C.k lo))

noncomputable def potOk : Bool :=
  let c := capAt C b
  let d := b.s.stop
  let N := Nat.add C.B C.G
  Nat.ble (dipAt C b) C.z && Nat.blt c C.B && Nat.ble d (closeAt C far b) && shapeOk C c b.s.x && shapeOk C c b.s.y
    && Nat.beq b.s.both (Nat.add b.s.x b.s.y)
    && (Nat.blt c d ||
      leOk C.k (Nat.sub N d) C.H (Nat.shiftLeft (Nat.mod C.unit (Nat.pow 2 (Nat.mul C.k (Nat.sub N d)))) C.s)
        (Nat.shiftRight b.s.x (Nat.mul C.k d)))

/-- The potential after a gap from `b` to a node `r`, moved up by the cost of the gap. -/
def gapTerm (r : C.Ref) (v : Nat) : Nat := Nat.shiftLeft v (at' C (Nat.mul C.k b.s.gap) r)

/-- Sum over the other end of a gap from `b`.  A gap that ends at a node of `rim` can also be cut there. -/
noncomputable def gapSum : Nat :=
  let g := Nat.mul C.k b.s.gap
  let top := Nat.pow 2 C.kd
  List.rec (List.rec (cond (Nat.beq b.a near.a) b.s.y 0)
      (fun r _ ih => Nat.add ih (Nat.shiftLeft r.s.both (Nat.mod (Nat.shiftRight g r.bit) top))) rim)
    (fun r _ ih => Nat.add ih (Nat.shiftLeft r.s.y (Nat.mod (Nat.shiftRight g r.bit) top))) inner

/-- The potential after a run from `b` to a node `r`, moved down by what the run saves, times the price of the run. -/
def runTerm (r : C.Ref) (v : Nat) : Nat :=
  Nat.mul (Nat.mod (Nat.shiftRight r.s.run (Nat.mul C.kr b.a)) (Nat.pow 2 C.kr))
    (Nat.shiftRight v (at' C (Nat.mul C.k b.s.gain) r))

/-- Sum over the other end of a run from `b`. -/
noncomputable def runTotal : Nat :=
  let g := Nat.mul C.k b.s.gain
  let top := Nat.pow 2 C.kd
  let own := Nat.mul C.kr b.a
  let topr := Nat.pow 2 C.kr
  List.rec (List.rec (cond (Nat.beq (at' C b.s.col far) 0) 0 (runTerm C b far far.s.x))
      (fun r _ ih => Nat.add ih (Nat.mul (Nat.mod (Nat.shiftRight r.s.run own) topr)
        (Nat.shiftRight r.s.both (Nat.mod (Nat.shiftRight g r.bit) top)))) rim)
    (fun r _ ih => Nat.add ih (Nat.mul (Nat.mod (Nat.shiftRight r.s.run own) topr)
      (Nat.shiftRight r.s.x (Nat.mod (Nat.shiftRight g r.bit) top)))) inner

noncomputable def sumsOk : Bool :=
  let c := Nat.succ (capAt C b)
  let d := b.s.stop
  let lo := Nat.sub C.z (dipAt C b)
  Nat.beq b.a far.a || (listsOk C near far b inner rim
    && between C lo (cond (Nat.ble c d) c d) (gapSum C near b inner rim) b.s.x
    && between C lo c (runTotal C far b inner rim) (Nat.shiftLeft b.s.y C.base.shape.t))

/-- All checks at node `b`. -/
noncomputable def siteOk : Bool :=
  armsOk C near far b arms && colOk C near far b && potOk C far b && sumsOk C near far b inner rim

end

/-- Numbering of the tables, guard constants, and room for all sums. -/
noncomputable def sizesOk : Bool :=
  let N := Nat.add C.n 2
  C.sites.fills 0 N && Nat.blt C.W C.ρ
    && Nat.blt (Nat.add (Nat.mul (Nat.add (Nat.mul 2 C.B) C.G) C.δ) (Nat.mul 2 C.ρ)) (Nat.pow 2 (Nat.sub C.kd 1))
    && Nat.blt (Nat.mul C.k (Nat.add C.G (down C.base.shape C.ρ))) (Nat.pow 2 C.kd)
    && Nat.ble (Nat.add C.base.shape.t 3) C.kr && Nat.blt 0 C.k
    && isFill C.kd (Nat.pow 2 (Nat.sub C.kd 1)) N C.Hd && isFill C.kd 1 N C.ones
    && isFill C.kr (Nat.pow 2 (Nat.sub C.kr 1)) N C.Hr
    && isFill C.k (Nat.pow 2 (Nat.sub C.k 1)) (Nat.add C.B C.G) C.H && isFill C.k 1 (Nat.add C.B C.G) C.unit
    && fitsOk C.kd N C.Hd C.edge (Nat.mul (Nat.mul C.B C.δ) C.ones)

/-- Node `b` has passed the checks. -/
inductive Checked (near far : C.Ref) : Nat → Prop
  | mk (b : C.Ref) (arms : List C.Arm) (inner rim : List C.Ref) (h : siteOk C near far b arms inner rim = true) :
      Checked near far b.a

/-- All nodes have passed the checks. -/
structure Sites (near far : C.Ref) : Prop where
  base : C.base.sizesOk = true
  links : C.base.linksOk = true
  sizes : C.sizesOk = true
  near_eq : near.a = C.n + 1
  far_eq : far.a = C.n
  site : ∀ b ≤ C.n + 1, C.Checked near far b

end LocalTables
end LerProof
