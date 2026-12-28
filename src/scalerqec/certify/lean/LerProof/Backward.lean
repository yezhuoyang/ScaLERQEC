import LerProof.Circuit
import LerProof.Fast
import LerProof.LocalCheck
/-!
# From the circuit to the matching graph

The checker goes through the circuit backwards.  For each qubit it keeps what a bit flip would flip from here on, and the same
for a phase flip.  A gate exchanges or adds such sets.  At a noisy operation the effect of each fault can be read off.  It
must be nothing, or what some edge of the matching graph does; a hint names the edge, and the probability of the fault is
booked on the account of this edge.

Only the detectors of the part and the observable are followed, together with those detectors that no edge reaches.

**Sets.**  The *plain* form of a set is a number with bit `0` for the observable and bit `d + 2` for detector `d`; bit `1` is
never used.  At any point of a long circuit only the detectors of a few rounds matter.  So the sets of the qubits are kept
in a short form that begins at some detector `b`: bit `64` is for the observable and bit `66 + j` for detector `b + j`.  The
lowest 64 bits have no meaning.  The kernel finds numbers again by their last 64 bits, and without different values there it
would confuse most sets with each other.  All sets for bit flips form one number with a lane for each qubit, and so do those
for phase flips.

**Edges** are numbered roughly in the order of time.  The name of an edge has 33 bits: the numbers of two bits of the plain form,
and whether the observable is flipped.  An edge with one detector `d` has the number `d + 1` twice, because
`2^(d+1) + 2^(d+1) = 2^(d+2)`.

The circuit is cut into *stretches*.  Each of them is one step for the kernel and refers to the edges from number `lo` on.
-/
namespace LerProof
open DecoderProof

/-- An operation, as the pass reads it.  It has shorter ways for common noise. -/
inductive Code where
  | gate (op : Op)
  | flipX (p q : Nat)
  | flipZ (p q : Nat)
  | one (p q : Nat)
  | two (p a b : Nat)

def Code.op : Code → Op
  | gate op => op
  | flipX p q => .flipX p q
  | flipZ p q => .flipZ p q
  | one p q => .depolarize1 p q
  | two p a b => .depolarize2 p a b

/-- What the backward pass refers to. -/
structure Backward where
  /-- Number of qubits, width of the lane of a qubit, the mask of one lane, and a one in each lane. -/
  q : Nat
  K : Nat
  low : Nat
  ones : Nat
  /-- Number of detectors, and the plain set of everything that is followed. -/
  count : Nat
  keep : Nat
  /-- Entry `i` is what inverting the measurement result `i` flips. -/
  results : Bin
  /-- The names of the edges. -/
  edges : Nat
  /-- How many edges a stretch may refer to, and the mask of that many names. -/
  span : Nat
  window : Nat
  /-- Width of the account of an edge, and the accounts of all edges for the whole circuit. -/
  w : Nat
  total : Nat

namespace Backward
variable (P : Backward)

/-! ## Sets -/

/-- The set of qubit `q`. -/
def part (x q : Nat) : Nat := Nat.land (Nat.shiftRight x (Nat.mul P.K q)) P.low

/-- Add a set to that of qubit `q`. -/
def mix (x q v : Nat) : Nat := Nat.xor x (Nat.shiftLeft v (Nat.mul P.K q))

/-- The plain form of a set that begins at detector `b`. -/
def wide (b v : Nat) : Nat :=
  Nat.xor (Nat.land (Nat.shiftRight v 64) 3) (Nat.shiftLeft (Nat.shiftRight v 66) (Nat.add b 2))

/-- What the edge with this name flips. -/
def ends (name : Nat) : Nat :=
  Nat.add (Nat.shiftRight name 32)
    (Nat.add (Nat.pow 2 (Nat.land name 65535)) (Nat.pow 2 (Nat.land (Nat.shiftRight name 16) 65535)))

/-- What the edge with number `i` in the list `e` of names flips. -/
def edge (e i : Nat) : Nat := ends (Nat.land (Nat.shiftRight e (Nat.mul 33 i)) 8589934591)

/-! ## Faults

The functions below take what is left to do as an argument.  A `Next` gets the hints that have not been used and the accounts,
and a `Step` also the sets of the qubits. -/

abbrev Next := List Nat → Nat → Bool
abbrev Step := Nat → Nat → Next

/-- The hint `r` names the edge that flips the set `E`, so book `p` on its account. -/
noncomputable def settle (e E p : Nat) (k : Next) (acc r : Nat) (hints : List Nat) : Bool :=
  if! (Nat.beq (edge e r) E) then (k hints (Nat.add acc (Nat.shiftLeft p (Nat.mul P.w r)))) else false
noncomputable def owe (e E p : Nat) (k : Next) (hints : List Nat) (acc : Nat) : Bool :=
  List.rec false (fun r hints _ => P.settle e E p k acc r hints) hints

/-- A fault with the effect `E`. -/
noncomputable def pay (e E p : Nat) (k : Next) (hints : List Nat) (acc : Nat) : Bool :=
  if! (Nat.beq E 0) then (k hints acc) else (P.owe e E p k hints acc)

/-- One fault for each choice of some of the `sets`, together with the set `v`.  If a set is empty, two faults do the same. -/
noncomputable def mixed (b e : Nat) (sets : List Nat) : Nat → Nat → Next → Next :=
  List.rec (fun v p k => P.pay e (wide b v) p k)
    (fun g _ ih v p k => if! (Nat.beq g 0) then (ih v (Nat.add p p) k) else (ih v p (ih (Nat.xor v g) p k))) sets

/-- The same without `v`, and without the choice of nothing. -/
noncomputable def fresh (b e : Nat) (sets : List Nat) : Nat → Next → Next :=
  List.rec (fun _ k => k)
    (fun g sets ih p k => if! (Nat.beq g 0) then (ih (Nat.add p p) k) else (ih p (P.mixed b e sets g p k))) sets

/-- Add the sets of the listed qubits to `v`. -/
noncomputable def gather (x : Nat) (l : List Nat) (v : Nat) : Nat := List.rec v (fun q _ ih => Nat.xor (P.part x q) ih) l

/-- What a fault flips, if `X` and `Z` hold the sets after it. -/
noncomputable def effect (b X Z : Nat) (a : Fault) : Nat :=
  Nat.xor (wide b (P.gather X a.x (P.gather Z a.z 0))) (List.rec 0 (fun i _ ih => Nat.xor (P.results.get i) ih) a.m)

/-- The faults of one operation.  `left` is what the faults so far have left of the denominator. -/
noncomputable def faults (b e X Z : Nat) (l : List Fault) : Nat → Next → Next :=
  List.rec (fun _ k => k)
    (fun a _ ih left k hints acc =>
      if! (Nat.ble a.p left) then (P.pay e (P.effect b X Z a) a.p (ih (Nat.sub left a.p) k) hints acc) else false) l

/-! ## Operations, backwards -/

noncomputable def onH (q : Nat) (k : Step) (X Z : Nat) (hints : List Nat) (acc : Nat) : Bool :=
  k (P.mix X q (Nat.xor (P.part X q) (P.part Z q))) (P.mix Z q (Nat.xor (P.part X q) (P.part Z q))) hints acc
noncomputable def onS (q : Nat) (k : Step) (X Z : Nat) (hints : List Nat) (acc : Nat) : Bool :=
  k (P.mix X q (P.part Z q)) Z hints acc
noncomputable def onCX (a b : Nat) (k : Step) (X Z : Nat) (hints : List Nat) (acc : Nat) : Bool :=
  k (P.mix X a (P.part X b)) (P.mix Z b (P.part Z a)) hints acc
noncomputable def onCZ (a b : Nat) (k : Step) (X Z : Nat) (hints : List Nat) (acc : Nat) : Bool :=
  if! (Nat.beq a b) then false else (k (P.mix (P.mix X a (P.part Z b)) b (P.part Z a)) Z hints acc)
noncomputable def onR (q : Nat) (k : Step) (X Z : Nat) (hints : List Nat) (acc : Nat) : Bool :=
  k (P.mix X q (P.part X q)) (P.mix Z q (P.part Z q)) hints acc

/-- A measurement: the hint `v` is the short form of what the result flips. -/
noncomputable def read (b q i : Nat) (k : Step) (X Z : Nat) (acc v : Nat) (hints : List Nat) : Bool :=
  if! (Nat.ble v P.low) then (if! (Nat.beq (P.results.get i) (wide b v)) then (k (P.mix X q v) Z hints acc) else false)
  else false
noncomputable def onM (b q i : Nat) (k : Step) (X Z : Nat) (hints : List Nat) (acc : Nat) : Bool :=
  List.rec false (fun v hints _ => P.read b q i k X Z acc v hints) hints

noncomputable def onFaults (den b e : Nat) (l : List Fault) (k : Step) (X Z : Nat) : Next := P.faults b e X Z l den (k X Z)
noncomputable def onGate (den b e : Nat) (op : Op) : Step → Step :=
  Op.rec P.onH P.onS P.onCX P.onCZ P.onR (P.onM b) (P.onFaults den b e) op

noncomputable def onFlipX (den b e p q : Nat) (k : Step) (X Z : Nat) (hints : List Nat) (acc : Nat) : Bool :=
  if! (Nat.ble p den) then (P.fresh b e [P.part X q] p (k X Z) hints acc) else false
noncomputable def onFlipZ (den b e p q : Nat) (k : Step) (X Z : Nat) (hints : List Nat) (acc : Nat) : Bool :=
  if! (Nat.ble p den) then (P.fresh b e [P.part Z q] p (k X Z) hints acc) else false
noncomputable def onOne (den b e p q : Nat) (k : Step) (X Z : Nat) (hints : List Nat) (acc : Nat) : Bool :=
  if! (Nat.ble (Nat.mul 3 p) den) then (P.fresh b e [P.part Z q, P.part X q] p (k X Z) hints acc) else false
noncomputable def onTwo (den b e p q r : Nat) (k : Step) (X Z : Nat) (hints : List Nat) (acc : Nat) : Bool :=
  if! (Nat.ble (Nat.mul 15 p) den) then
    (P.fresh b e [P.part Z q, P.part Z r, P.part X q, P.part X r] p (k X Z) hints acc) else false

/-- One operation. -/
noncomputable def back (den b e : Nat) (c : Code) : Step → Step :=
  Code.rec (P.onGate den b e) (P.onFlipX den b e) (P.onFlipZ den b e) (P.onOne den b e) (P.onTwo den b e) c

/-- Some operations, from the last to the first. -/
noncomputable def sweep (den b e : Nat) (codes : List Code) : Step → Step :=
  List.rec (fun k => k) (fun c _ ih k => ih (P.back den b e c k)) codes

/-! ## Stretches -/

/-- The lanes of `X` split into the part that stays and the part that moves when the sets begin `s` detectors earlier. -/
def fixed (X : Nat) : Nat := Nat.land X (Nat.mul P.ones 73786976294838206463)
def moved (s X : Nat) : Nat := Nat.xor (P.fixed X) (Nat.shiftLeft (Nat.xor X (P.fixed X)) s)

/-- `X'` has the same sets as `X`, but they begin `s` detectors earlier.  The bits that have to go are clear. -/
noncomputable def moveOk (s X X' : Nat) : Bool :=
  if! (Nat.beq s 0) then (Nat.beq X X') else
    (if! (Nat.ble s P.K) then
      (if! (Nat.blt X (Nat.pow 2 (Nat.mul P.K P.q))) then
        (if! (Nat.beq (Nat.land X (Nat.mul P.ones (Nat.shiftLeft (Nat.sub (Nat.pow 2 s) 1) (Nat.sub P.K s)))) 0) then
          (Nat.beq (P.moved s X) X') else false) else false) else false)

/-- The end of a stretch: the hints led to the accounts `acc` and to the sets `X'`, `Z'`. -/
noncomputable def arrive (s X' Z' acc X Z : Nat) (_ : List Nat) (A : Nat) : Bool :=
  if! (Nat.beq A acc) then (if! (P.moveOk s X X') then (P.moveOk s Z Z') else false) else false

/-- At most `c` operations that take the sets `X`, `Z` after them, which begin at detector `b`, to the sets `X'`, `Z'` before them,
which begin at detector `b'`.  The names of the edges from number `lo` on are `e`, and `acc` has the accounts of these edges. -/
noncomputable def stretchOk (den : Nat) (codes : List Code) (c b s b' lo e X Z X' Z' : Nat) (hints : List Nat) (acc : Nat) : Bool :=
  if! (Nat.beq (Nat.add b' s) b) then
    (if! (Nat.ble (List.rec 0 (fun _ _ ih => Nat.succ ih) codes) c) then
      (if! (Nat.beq (Nat.land (Nat.shiftRight P.edges (Nat.mul 33 lo)) P.window) e) then
        (P.sweep den b e codes (P.arrive s X' Z' acc) X Z hints 0) else false) else false) else false

/-- All operations from some point of the circuit on, stretch by stretch.  The sets there are `X` and `Z` and begin at detector
`b`.  There are at most `n` operations, and `accs` lists their accounts. -/
inductive Passes (den : Nat) : List Op → (b X Z : Nat) → List Nat → (n : Nat) → Prop
  | done (b : Nat) : Passes den [] b 0 0 [] 0
  | more {codes : List Code} {ops ops' : List Op} {c b s b' lo e X Z X' Z' acc n : Nat} {hints accs : List Nat}
      (h : P.stretchOk den codes c b s b' lo e X Z X' Z' hints acc = true) (same : codes.map Code.op = ops)
      (rest : Passes den ops' b X Z accs n) :
      Passes den (ops ++ ops') b' X' Z' (Nat.shiftLeft acc (Nat.mul P.w lo) :: accs) (Nat.add c n)

/-! ## Measurement results -/

/-- Each result in the list flips the set with number `j`, by the table, and none is listed twice.  Goes on with their number. -/
noncomputable def membersOk (j : Nat) (k : Nat → Bool) (l : List Nat) : Nat → Nat → Bool :=
  List.rec (fun _ c => k c)
    (fun i _ ih seen c =>
      if! (Nat.beq (Nat.land (Nat.shiftRight (P.results.get i) j) 1) 1) then
        (if! (Nat.beq (Nat.land (Nat.shiftRight seen i) 1) 0) then (ih (Nat.lor seen (Nat.pow 2 i)) (Nat.succ c)) else false)
      else false) l

/-- Go through the sets with the numbers from `j` on.  `T` adds up `2 ^ j` for each result in a followed set. -/
noncomputable def setsOk (k : Nat → Nat → Bool) (sets : List (List Nat)) : Nat → Nat → Bool :=
  List.rec (fun j T => k j T)
    (fun l _ ih j T =>
      if! (Nat.beq (Nat.land (Nat.shiftRight P.keep j) 1) 1) then
        (P.membersOk j (fun c => if! (Nat.ble 0 (Nat.add T (Nat.shiftLeft c j))) then
          (ih (Nat.succ j) (Nat.add T (Nat.shiftLeft c j))) else false) l 0 0)
      else (ih (Nat.succ j) T)) sets

/-- There is one observable, and `results` is right.  The table has all bits that it needs, and the sum of its entries shows that it
has no others.  It ends with a zero, so that results beyond the table flip nothing. -/
noncomputable def resultsOk (N : Nat) (C : Circuit) : Bool :=
  if! (P.results.fills 0 (Nat.succ N)) then
    (if! (Nat.beq (P.results.get N) 0) then
      (List.rec false (fun O rest _ => List.rec
        (P.setsOk (fun j T => if! (Nat.beq j (Nat.add P.count 2)) then (Nat.beq T P.results.sum) else false)
          (O :: [] :: C.detectors) 0 0)
        (fun _ _ _ => false) rest) C.observables) else false) else false

/-! ## The graph -/

section
open Tables
variable (C : Tables) (F : Frame)

/-- The observable and the part are followed, and so are all detectors that no edge reaches.  The part can be reached. -/
def keepOk : Bool :=
  let N := Nat.pow 2 P.count
  Nat.beq (Nat.land P.keep 3) 1 && Nat.blt F.part N
    && Nat.beq (Nat.land F.part (Nat.shiftRight P.keep 2)) F.part && Nat.beq (Nat.land F.part F.reach) F.part
    && Nat.beq (Nat.land (Nat.lor (Nat.shiftRight P.keep 2) F.reach) (Nat.sub N 1)) (Nat.sub N 1)

/-- `Tables.rising`, in one pass over the rows.  `last` is the detector before, plus one. -/
noncomputable def rises (n : Nat) (t : Tree Row) : Nat → (Nat → Bool) → Bool :=
  Tree.rec (fun last k => k last)
    (fun _ i r _ il ir last k => il last fun last =>
      if! (Nat.blt i n) then (if! (Nat.ble last r.det) then (ir (Nat.succ r.det) k) else false) else (ir last k)) t

/-- The rows are sorted by their detectors.  Masks, a one in each lane, and no names beyond those of the edges.  Names have room for
the numbers of all bits, and lanes have room for the observable. -/
noncomputable def layoutOk : Bool :=
  rises C.shape.n C.rows 0 (fun _ => true) && Nat.beq (Nat.succ P.low) (Nat.pow 2 P.K) && isFill P.K 1 P.q P.ones
    && Nat.beq (Nat.succ P.window) (Nat.pow 2 (Nat.mul 33 P.span)) && Nat.blt P.edges (Nat.pow 2 (Nat.mul 33 C.shape.m))
    && Nat.ble (Nat.add P.count 2) 65536 && Nat.ble 66 P.K && Nat.blt F.gauge (Nat.pow 2 C.shape.n) && Nat.blt 0 F.den

/-! Detectors get another name here: `d + 1` for detector `d`, and `0` for the two sides of the boundary. -/

/-- The row of node `a` is `r`, its detector has the name `c`, and `odd` is one if the node lies beyond the observable. -/
noncomputable def spotOk (a : Nat) (r : Row) (c odd : Nat) : Bool :=
  if! (Nat.beq (if! (Nat.blt a C.shape.n) then (Nat.succ r.det) else 0) c) then
  (if! (Nat.beq (Nat.land (Nat.shiftRight (Nat.add F.gauge (Nat.pow 2 (Nat.succ C.shape.n))) a) 1) odd) then
  (if! (Nat.beq (Nat.land (Nat.shiftRight (Nat.succ (Nat.mul 2 F.part)) c) 1) 1) then (Nat.ble a (Nat.succ C.shape.n))
    else false) else false) else false

/-- What the edges have to know about a node. -/
structure Spot where
  a : Nat
  r : Row
  c : Nat
  odd : Nat
  row_eq : C.row a = r
  ok : spotOk C F a r c odd = true

/-- A link with its two ends.  The hint `add` is the name of a detector that this edge adds to the detectors that can be flipped one
at a time, or `0`. -/
structure Join where
  i : Nat
  l : Link
  u : Spot C F
  v : Spot C F
  add : Nat
  link_eq : C.link i = l

variable {C F}

/-- The list has the detector `c`, and also `c'` unless this is `0`. -/
noncomputable def detsOk (c c' : Nat) (D : List Nat) : Bool :=
  List.rec false (fun d D _ => if! (Nat.beq (Nat.succ d) c) then
    (List.rec (Nat.beq c' 0) (fun d D _ => if! (Nat.beq (Nat.succ d) c') then
      (List.rec true (fun _ _ _ => false) D) else false) D) else false) D

/-- The name of an edge between the detectors `c` and `c'`, or at `c` if `c'` is `0`.  It flips the observable if `o` is one. -/
noncomputable def nameOf (c c' o : Nat) : Nat :=
  Nat.add (Nat.shiftLeft o 32)
    (if! (Nat.beq c' 0) then (Nat.mul c 65537) else (Nat.add (Nat.succ c) (Nat.shiftLeft (Nat.succ c') 16)))

/-- The edge `g` is link number `i`, `name` is its name, and the price covers its account `paid`.  The link is as `Tables.linksOk`
wants it. -/
noncomputable def joinOk (most den i name paid : Nat) (g : Edge) (J : Join C F) : Bool :=
  if! (Nat.beq J.i i) then
  (if! (Nat.beq J.l.u J.u.a) then
  (if! (Nat.beq J.l.v J.v.a) then
  (if! (Nat.beq g.w J.l.w) then
  (if! (detsOk J.u.c J.v.c g.D) then
  (if! (Nat.beq (mask g.L) (Nat.xor J.u.odd J.v.odd)) then
  (if! (Nat.beq name (nameOf J.u.c J.v.c (Nat.xor J.u.odd J.v.odd))) then
  (if! (Nat.beq J.u.c J.v.c) then false else
  (if! (Nat.blt 0 J.l.w) then
  (if! (Nat.blt J.l.w most) then
  (if! (Nat.ble J.l.q (Nat.pow 2 C.shape.t)) then
  (if! (Nat.ble (Nat.mul paid (Nat.pow 2 C.shape.t)) (Nat.mul J.l.q den)) then
  (if! (anyOf (Nat.beq i) J.u.r.adj) then (anyOf (Nat.beq i) J.v.r.adj)
    else false) else false) else false) else false) else false)) else false) else false) else false) else false) else false)
  else false) else false

/-- `R` has a bit for each detector that can be flipped alone, and bit `0`.  An edge can add one of its detectors if the other one is
there, see `Tables.spread`. -/
noncomputable def grow (c c' add R : Nat) (k : Nat → Bool) : Bool :=
  if! (Nat.beq add 0) then (k R) else
    (if! (Nat.beq add c) then
      (if! (Nat.beq (Nat.land (Nat.shiftRight R c') 1) 1) then (k (Nat.lor R (Nat.pow 2 c))) else false) else
      (if! (Nat.beq add c') then
        (if! (Nat.beq (Nat.land (Nat.shiftRight R c) 1) 1) then (k (Nat.lor R (Nat.pow 2 c'))) else false) else false))

/-- The edges `G` are the links from number `i` up to `j`, with the names `e` and the accounts `acc`.  They extend the set `R` to `R'`.
The number `top` is one more than the largest possible account. -/
noncomputable def joinsOk (most den top j R' : Nat) (G : Graph) : List (Join C F) → Nat → Nat → Nat → Nat → Bool :=
  List.rec (fun Js i _ _ R => List.rec (if! (Nat.beq i j) then (Nat.beq R R') else false) (fun _ _ _ => false) Js)
    (fun g _ ih Js i e acc R => List.rec false (fun J Js _ =>
      if! (joinOk most den i (Nat.land e 8589934591) (Nat.mod acc top) g J) then
        (grow J.u.c J.v.c J.add R fun R => ih Js (Nat.succ i) (Nat.shiftRight e 33) (Nat.div acc top) R) else false) Js) G

/-- Lanes `i … j - 1` of width `w`. -/
def lanes (w x i j : Nat) : Nat := Nat.land (Nat.shiftRight x (Nat.mul w i)) (Nat.sub (Nat.pow 2 (Nat.mul w (Nat.sub j i))) 1)

/-- One piece of the part. -/
noncomputable def pieceOk (den i j R R' : Nat) (G : Graph) (Js : List (Join C F)) : Bool :=
  joinsOk (Nat.pow 2 (Nat.sub C.shape.kd 2)) den (Nat.pow 2 P.w) j R' G Js i (lanes 33 P.edges i j) (lanes P.w P.total i j) R

/-- These edges do not touch the part.  They extend the set `R` to `R'`; here bit `d` stands for detector `d`. -/
noncomputable def othersOk (R' : Nat) (G : Graph) : List Nat → Nat → Bool :=
  List.rec (fun adds R => List.rec (Nat.beq R R') (fun _ _ _ => false) adds)
    (fun g _ ih adds R => List.rec false (fun add adds _ =>
      if! (Nat.beq (Nat.land (mask g.D) F.part) 0) then
        (if! (Nat.beq (mask g.L) 0) then
          (if! (Nat.beq add 0) then (ih adds R) else
            (if! (Nat.beq (Nat.land (Nat.shiftRight (mask g.D) (Nat.pred add)) 1) 1) then
              (if! (Nat.beq (Nat.land (Nat.xor (mask g.D) (Nat.pow 2 (Nat.pred add))) R) (Nat.xor (mask g.D) (Nat.pow 2 (Nat.pred add)))) then
                (ih adds (Nat.lor R (Nat.pow 2 (Nat.pred add)))) else false) else false)) else false) else false) adds) G

variable (C F)

/-- All edges of the part, from link `i` on.  They extend the set `R` to `Rₘ`. -/
inductive Lines (den Rₘ : Nat) : (i R : Nat) → Graph → Prop
  | done : Lines den Rₘ C.shape.m Rₘ []
  | more {i j R R' : Nat} {G G' : Graph} {Js : List (Join C F)} (h : P.pieceOk den i j R R' G Js = true)
      (rest : Lines den Rₘ j R' G') : Lines den Rₘ i R (G ++ G')

/-- The edges outside of the part. -/
inductive Others : (R : Nat) → Graph → Prop
  | done : Others F.reach []
  | more {R R' : Nat} {G G' : Graph} {adds : List Nat} (h : othersOk (F := F) R' G adds R = true) (rest : Others R' G') :
      Others R (G ++ G')

/-- The accounts of a circuit with `n` operations add up to `total`, and each fits into its lane. -/
noncomputable def paidOk (den n : Nat) (accs : List Nat) : Bool :=
  Nat.blt 0 den && Nat.blt (Nat.mul n den) (Nat.pow 2 P.w) && Nat.beq (List.rec 0 (fun a _ ih => Nat.add a ih) accs) P.total

/-- **All checks for a circuit.**  The graph `G₁ ++ G₂` belongs to the circuit `Ci`, and the prices of the links cover its noise. -/
inductive Checked (G₁ G₂ : Graph) (Ci : Circuit) : Prop
  | mk {R N b X Z n : Nat} {accs : List Nat} (layout : P.layoutOk C F = true) (keep : P.keepOk F = true)
      (lines : P.Lines C F Ci.den R 0 1 G₁) (others : Others F (Nat.shiftRight R 1) G₂) (read : P.resultsOk N Ci = true)
      (passes : P.Passes Ci.den Ci.ops b X Z accs n) (paid : P.paidOk Ci.den n accs = true)

end
end Backward
end LerProof
