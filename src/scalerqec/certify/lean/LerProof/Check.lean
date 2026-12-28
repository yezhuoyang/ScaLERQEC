import LerProof.Price
import LerProof.Dist
import LerProof.Project
import LerProof.Lanes
/-!
# The chain certificate and its checker

A certificate contains tables that untrusted code computed.  The checker is a group of Boolean functions on natural
numbers for each node of the part, which the Lean kernel evaluates one node at a time.  All arithmetic on tables is done
a row at a time, with the lanes of `LerProof.Lanes`.  Functions that run many times use recursors directly, because the
kernel unfolds them faster.
-/
namespace LerProof
open DecoderProof

/-- A table with numbered entries, stored as a search tree. -/
inductive Tree (α : Type) where
  | leaf
  | node (l : Tree α) (i : Nat) (a : α) (r : Tree α)

namespace Tree
variable {α : Type}

/-- Entry `i`, or a default value. -/
noncomputable def get [Inhabited α] (t : Tree α) (i : Nat) : α :=
  Tree.rec default (fun _ k a _ l r => cond (Nat.beq i k) a (cond (Nat.blt i k) l r)) t

noncomputable def sum (f : Nat → α → Nat) (t : Tree α) : Nat :=
  Tree.rec 0 (fun _ k a _ l r => Nat.add (Nat.add l (f k a)) r) t

noncomputable def all (p : Nat → α → Bool) (t : Tree α) : Bool :=
  Tree.rec true (fun _ k a _ l r => cond l (cond (p k a) r false) false) t

/-- The entries are numbered `lo … hi-1`, from left to right. -/
noncomputable def fills (t : Tree α) : Nat → Nat → Bool :=
  Tree.rec (fun lo hi => Nat.beq lo hi) (fun _ k _ _ l r lo hi => cond (l lo k) (r (Nat.succ k) hi) false) t

end Tree

/-- An edge of the part: its end nodes, its weight, and an upper bound `q / 2^t` on the probability that it flips. -/
structure Link where
  u : Nat
  v : Nat
  w : Nat
  q : Nat
deriving Inhabited

/-- The tables that belong to one node.
* `det`: the detector it stands for;
* `adj`: the links at this node;
* `e`: distance to the nearer side of the boundary;
* `col`: lane `h` is the distance from `h` to this node;
* `run`: lane `c` bounds the price of all runs from this node to `c`, scaled by `2^t`;
* `x`: lane `j` is the potential after a run that ended here with slack `j - z`, scaled by `2^s`;
* `y`: lane `j` is the potential before a run that starts here with slack `j - z`, scaled by `2^(s+t)`. -/
structure Row where
  det : Nat
  adj : List Nat
  e : Nat
  col : Nat
  run : Nat
  x : Nat
  y : Nat
deriving Inhabited

/-- The numbers that describe the layout of the tables. -/
structure Shape where
  /-- Number of detectors in the part. -/
  n : Nat
  /-- Number of links. -/
  m : Nat
  /-- Weight of one unit of slack, and tolerance of the decoder contract. -/
  δ : Nat
  κ : Nat
  /-- Lane widths of distances, of run prices and of potentials. -/
  kd : Nat
  kr : Nat
  k : Nat
  /-- Scales of prices and of potentials. -/
  t : Nat
  s : Nat
  /-- Lane of slack zero, number of lanes for slacks, and spare lanes above them, enough for the largest gain. -/
  z : Nat
  B : Nat
  G : Nat

/-- The tables of all nodes. -/
structure Tables where
  shape : Shape
  links : Tree Link
  /-- Detectors of the part are `0 … n-1`; `n` and `n+1` are the far and the near side of the boundary. -/
  rows : Tree Row
  /-- Guard bits for distances, prices and potentials: `fill k (2^(k-1))` with `n+2`, `n+1` and `B+G` lanes. -/
  Hd : Nat
  Hr : Nat
  H : Nat
  /-- One in each distance lane, and one in each of `B+G` potential lanes. -/
  ones : Nat
  unit : Nat

namespace Tables

/-- Lane `j` of width `w`. -/
def cut (w x j : Nat) : Nat := Nat.mod (Nat.shiftRight x (Nat.mul w j)) (Nat.pow 2 w)

/-- Compare lanes `0 … n-1`; `H` has at least `n` guard bits. -/
def le (k n H x y : Nat) : Bool := lanesLe k n (Nat.mod H (Nat.pow 2 (Nat.mul k n))) x y

/-- `x` has `n` lanes, each at most the lane of `top`. -/
def fits (k n H x top : Nat) : Bool := Nat.blt x (Nat.pow 2 (Nat.mul k n)) && le k n H x top

noncomputable def row (C : Tables) (a : Nat) : Row := C.rows.get a

noncomputable def link (C : Tables) (i : Nat) : Link := C.links.get i

/-- The end of a link that is not `a`. -/
def other (l : Link) (a : Nat) : Nat := cond (Nat.beq l.u a) l.v l.u

/-- `⌊x / δ⌋` and `⌈x / δ⌉`. -/
def down (S : Shape) (x : Nat) : Nat := Nat.div x S.δ
def up (S : Shape) (x : Nat) : Nat := Nat.div (Nat.add x (Nat.sub S.δ 1)) S.δ

section
variable (C : Tables) (a : Nat)

/-! ## Distances -/

/-- Distances to node `a` through the link `l`. -/
noncomputable def through (l : Link) : Nat := Nat.add (C.row (other l a)).col (Nat.mul l.w C.ones)

/-- The links listed at `a` end there, and none of them shortens a distance. -/
noncomputable def stepOk : Bool :=
  let S := C.shape
  (C.row a).adj.all fun i =>
    let l := C.link i
    Nat.blt i S.m && (Nat.beq l.u a || Nat.beq l.v a) &&
      cond (Nat.beq a (Nat.succ S.n) || Nat.beq (other l a) S.n) true (le S.kd (S.n + 2) C.Hd (C.row a).col (through C a l))

/-- For each `h`, the number of links through which the distance from `h` to `a` is attained.  A link from the near side
counts only for `h` the near side. -/
noncomputable def hits : List Nat → Nat
  | [] => 0
  | i :: is =>
    let S := C.shape
    let l := C.link i
    let ok := lanesCmp S.kd (S.n + 2) C.Hd (through C a l) (C.row a).col
    Nat.add (hits is) (cond (Nat.beq (other l a) S.n) 0
      (cond (Nat.beq (other l a) (Nat.succ S.n)) (Nat.land ok (Nat.shiftLeft 1 (Nat.mul S.kd (Nat.succ S.n)))) ok))

/-- Where the distance to `a` must be attained: from every node except `a` itself and the far side. -/
def aims : Nat :=
  let S := C.shape
  let far := Nat.shiftLeft 1 (Nat.mul S.kd S.n)
  cond (Nat.beq a S.n) (Nat.sub C.ones far) (Nat.sub (Nat.sub C.ones (Nat.shiftLeft 1 (Nat.mul S.kd a))) far)

/-- Distances: small numbers, zero to itself, no shortcut, and attained.  The near side is never the end of a walk. -/
noncomputable def distOk : Bool :=
  let S := C.shape
  let r := C.row a
  fits S.kd (S.n + 2) C.Hd r.col (Nat.mul (Nat.pow 2 (Nat.sub S.kd 2)) C.ones)
    && Nat.beq (cut S.kd r.col a) 0 && Nat.blt r.adj.length (Nat.pow 2 (Nat.sub S.kd 1)) && stepOk C a
    && (Nat.beq a (Nat.succ S.n) || le S.kd (S.n + 2) C.Hd (aims C a) (hits C a r.adj))
    && Nat.beq r.e (cond (Nat.blt a S.n) (min (cut S.kd (C.row S.n).col a) (cut S.kd r.col (Nat.succ S.n))) 0)

/-! ## Prices of runs -/

/-- Price of all runs from `a`, by their first fault. -/
noncomputable def runSum : List Nat → Nat
  | [] => 0
  | i :: is =>
    let S := C.shape
    let l := C.link i
    let b := other l a
    Nat.add (runSum is) (cond (Nat.beq b (Nat.succ S.n)) 0
      (Nat.mul l.q (Nat.add (Nat.shiftLeft (Nat.pow 2 S.t) (Nat.mul S.kr b)) (cond (Nat.beq b S.n) 0 (C.row b).run))))

noncomputable def runOk : Bool :=
  let S := C.shape
  let r := C.row a
  Nat.beq a S.n ||
    (fits S.kr (S.n + 1) C.Hr r.run (Nat.shiftRight C.Hr (Nat.sub S.kr (Nat.add S.t 2)))
      && Nat.blt (Nat.mul r.adj.length (Nat.pow 2 (Nat.add (Nat.mul 2 S.t) 2))) (Nat.pow 2 (Nat.sub S.kr 1))
      && le S.kr (S.n + 1) C.Hr (runSum C a r.adj) (Nat.shiftLeft r.run S.t))

/-! ## Potentials -/

/-- Lane above which the potential after a run that ends at `a` is constant. -/
noncomputable def capAt : Nat := Nat.add C.shape.z (up C.shape (C.row a).e)

/-- Slacks below `-dipAt a` cannot be recovered by a segment that ends at `a`. -/
noncomputable def dipAt : Nat := down C.shape (Nat.add (C.row a).e C.shape.κ)

/-- First lane at which a chain may close after a run that ends at `a`. -/
noncomputable def closeAt : Nat :=
  let S := C.shape
  Nat.add (Nat.sub S.z (dipAt C S.n)) (cond (Nat.beq a S.n) 0 (down S (cut S.kd (C.row S.n).col a)))

/-- The layout has room for `a`; the potential is at most one, constant above its cap, and one where chains close. -/
noncomputable def potOk : Bool :=
  let S := C.shape
  let r := C.row a
  let c := capAt C a
  let d := closeAt C a
  let N := Nat.add S.B S.G
  Nat.ble (dipAt C a) S.z && Nat.blt c S.B && Nat.ble (Nat.mul 2 r.e) (Nat.mul S.G S.δ)
    && fits S.k N C.H r.x (Nat.shiftLeft C.unit S.s)
    && Nat.beq (Nat.shiftRight r.x (Nat.mul S.k c))
      (Nat.mul (cut S.k r.x c) (Nat.mod C.unit (Nat.pow 2 (Nat.mul S.k (Nat.sub N c)))))
    && (Nat.blt c d ||
      le S.k (Nat.sub N d) C.H (Nat.shiftLeft (Nat.mod C.unit (Nat.pow 2 (Nat.mul S.k (Nat.sub N d)))) S.s)
        (Nat.shiftRight r.x (Nat.mul S.k d)))

/-- What the runs from `a` to `c` contribute; the distance from `a` starts at bit `ka` of a column. -/
def runTerm (S : Shape) (ka ea run : Nat) (c : Nat) (r : Row) : Nat :=
  let far := Nat.add ea r.e
  let near := Nat.mod (Nat.shiftRight r.col ka) (Nat.pow 2 S.kd)
  Nat.mul (cut S.kr run c) (Nat.shiftRight r.x (Nat.mul S.k (up S (cond (Nat.ble near far) near far))))

/-- Potential before a run from `a`. -/
noncomputable def runTotal : Nat :=
  let S := C.shape
  let r := C.row a
  let lo := Nat.mul S.k (Nat.sub S.z (dipAt C a))
  Nat.shiftLeft (Nat.shiftRight
    (Nat.mod (C.rows.sum (runTerm S (Nat.mul S.kd a) r.e r.run)) (Nat.pow 2 (Nat.mul S.k S.B))) lo) lo

noncomputable def runPart : Bool := Nat.beq (C.row a).y (cond (Nat.beq a C.shape.n) 0 (runTotal C a))

/-- What the gap from `h` to `a` contributes; the distance from `h` starts at bit `kh` of a column. -/
def gapTerm (S : Shape) (kh skip : Nat) (a : Nat) (r : Row) : Nat :=
  let g := down S (Nat.mod (Nat.shiftRight r.col kh) (Nat.pow 2 S.kd))
  cond (Nat.ble S.B g) 0 (cond (Nat.beq a skip) 0 (Nat.shiftLeft r.y (Nat.mul S.k g)))

/-- Potential after a run that ended at `h`: sum over the first node of the next run. -/
noncomputable def gapTotal (h : Nat) : Nat :=
  let S := C.shape
  C.rows.sum (gapTerm S (Nat.mul S.kd h) (cond (Nat.blt h S.n) h (S.n + 2)))

noncomputable def gapPart : Bool :=
  let S := C.shape
  let c := Nat.succ (capAt C a)
  let d := closeAt C a
  Nat.beq a S.n || le S.k (cond (Nat.ble c d) c d) C.H (gapTotal C a) (Nat.shiftLeft (C.row a).x S.t)

/-- The light checks of node `a`. -/
noncomputable def nodeOk : Bool := distOk C a && runOk C a && potOk C a

end

/-! ## Checks that do not belong to a node -/

/-- `H` is `fill k c n`, tested without building it. -/
def isFill (k c n H : Nat) : Bool :=
  Nat.beq (Nat.mul H (Nat.sub (Nat.pow 2 k) 1)) (Nat.mul c (Nat.sub (Nat.pow 2 (Nat.mul k n)) 1))

/-- Numbering of the tables, guard constants, and room for all sums. -/
noncomputable def sizesOk (C : Tables) : Bool :=
  let S := C.shape
  C.rows.fills 0 (S.n + 2) && C.links.fills 0 S.m && Nat.blt 0 S.δ && Nat.ble 3 S.kd && Nat.ble (S.t + 3) S.kr
    && isFill S.kd (Nat.pow 2 (Nat.sub S.kd 1)) (S.n + 2) C.Hd && isFill S.kd 1 (S.n + 2) C.ones
    && isFill S.kr (Nat.pow 2 (Nat.sub S.kr 1)) (S.n + 1) C.Hr
    && isFill S.k (Nat.pow 2 (Nat.sub S.k 1)) (S.B + S.G) C.H && isFill S.k 1 (S.B + S.G) C.unit
    && Nat.blt (Nat.mul (Nat.mul (S.n + 2) (S.n + 2)) (Nat.pow 2 (S.s + S.t + 1))) (Nat.pow 2 (Nat.sub S.k 1))

def mem (i : Nat) (l : List Nat) : Bool := l.any (Nat.beq i)

/-- Each link has two different ends, a small weight and a price at most one, and is listed at both ends. -/
noncomputable def linksOk (C : Tables) : Bool :=
  let S := C.shape
  C.links.all fun i l =>
    Nat.blt l.u (S.n + 2) && Nat.blt l.v (S.n + 2) && !Nat.beq l.u l.v && Nat.blt 0 l.w
      && Nat.blt l.w (Nat.pow 2 (Nat.sub S.kd 2)) && Nat.ble l.q (Nat.pow 2 S.t)
      && mem i (C.row l.u).adj && mem i (C.row l.v).adj

/-! ## The statement and the tables talk about the same part -/

/-- `flips`, in a form that the kernel evaluates faster. -/
noncomputable def mask (l : List Nat) : Nat := List.rec 0 (fun i _ ih => Nat.xor (Nat.shiftLeft 1 i) ih) l

/-- What all checks of the statement refer to: the denominator of the model, the detectors of the part, the detectors that
the edges can flip one at a time, and the detectors at which the observable is counted once more. -/
structure Frame where
  den : Nat
  part : Nat
  reach : Nat
  gauge : Nat

/-- The mask of a node. -/
noncomputable def bit (C : Tables) (a : Nat) : Nat := cond (Nat.blt a C.shape.n) (Nat.shiftLeft 1 (C.row a).det) 0

def side (C : Tables) (gauge a : Nat) : Bool := Nat.blt a C.shape.n && gauge.testBit a

/-- The link `l` describes the edge `g`, which lies inside the part. -/
noncomputable def edgeOk (C : Tables) (F : Frame) (g : Edge) (l : Link) : Bool :=
  Nat.beq g.w l.w && Nat.beq (mask g.D) (Nat.xor (bit C l.u) (bit C l.v))
    && Nat.beq (Nat.land (mask g.D) F.part) (mask g.D)
    && Nat.beq (mask g.L) (cond (((Nat.beq l.u (C.shape.n + 1)) ^^ (Nat.beq l.v (C.shape.n + 1)))
      ^^ (side C F.gauge l.u ^^ side C F.gauge l.v)) 1 0)

/-- Take `c` mechanisms that do to the part what an edge with the masks `D` and `L` does, and pass their total
probability and the mechanisms after them on to `k`. -/
noncomputable def eat (F : Frame) (D L : Nat) (k : Nat → List Mech → Bool) (ms : List Mech) : Nat → Nat → Bool :=
  List.rec (fun c acc => cond (Nat.beq c 0) (k acc []) false)
    (fun m ms ih c acc => cond (Nat.beq c 0) (k acc (m :: ms))
      (cond (Nat.beq (Nat.land (mask m.D) F.part) D && Nat.beq (mask m.L) L
        && Nat.beq (Nat.land (mask m.D) F.reach) (mask m.D)) (ih (Nat.pred c) (Nat.add acc m.p)) false)) ms

/-- The edges `G` are the links from number `i` up to `j`.  The mechanisms `ms` flip them, as many as `counts` tells for
each edge, and the prices of the links cover them. -/
noncomputable def pieceOk (C : Tables) (F : Frame) (j : Nat) : Graph → List Nat → Nat → List Mech → Bool
  | [], [], i, [] => Nat.beq i j
  | g :: G, c :: cs, i, ms =>
    edgeOk C F g (C.link i) && eat F (mask g.D) (mask g.L) (fun p ms => Nat.ble p F.den
      && Nat.ble (Nat.mul p (Nat.pow 2 C.shape.t)) (Nat.mul (C.link i).q F.den) && pieceOk C F j G cs (Nat.succ i) ms) ms c 0
  | _, _, _, _ => false

/-- These mechanisms do not touch the part. -/
noncomputable def outsideOk (F : Frame) (ms : List Mech) : Bool :=
  ms.all fun m => Nat.ble m.p F.den && Nat.beq (Nat.land (mask m.D) F.part) 0 && Nat.beq (mask m.L) 0
    && Nat.beq (Nat.land (mask m.D) F.reach) (mask m.D)

/-- Detector numbers increase along the rows, so different nodes are different detectors. -/
noncomputable def rising (C : Tables) : Bool :=
  C.rows.all fun a r => Nat.ble C.shape.n (Nat.succ a) || Nat.blt r.det (C.row (Nat.succ a)).det

/-- The other edges `G₂` do not touch the part, and `forest` tells how the edges flip single detectors. -/
noncomputable def frameOk (C : Tables) (F : Frame) (G₁ G₂ : Graph) (forest : List Nat) : Bool :=
  Nat.blt 0 F.den && rising C && G₂.all (fun g => Nat.beq (Nat.land (mask g.D) F.part) 0 && Nat.beq (mask g.L) 0)
    && match spread (G₁ ++ G₂) forest 0 with
      | some R => Nat.beq R F.reach
      | none => false

/-- The statement, checked piece by piece.  `G` are the edges of the part from link `i` on, and `ms` are the mechanisms
that flip them, followed by those that do not touch the part. -/
inductive Pieces (C : Tables) (F : Frame) : Nat → Graph → List Mech → Prop
  | done : Pieces C F C.shape.m [] []
  | outside {ms ms' : List Mech} (h : outsideOk F ms = true) (rest : Pieces C F C.shape.m [] ms') :
      Pieces C F C.shape.m [] (ms ++ ms')
  | inside {i j : Nat} {G G' : Graph} {counts : List Nat} {ms ms' : List Mech}
      (h : pieceOk C F j G counts i ms = true) (rest : Pieces C F j G' ms') : Pieces C F i (G ++ G') (ms ++ ms')

end Tables
end LerProof
