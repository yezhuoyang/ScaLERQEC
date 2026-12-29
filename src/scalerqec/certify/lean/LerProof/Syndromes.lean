import LerProof.Exact
import LerProof.Packed
import LerProof.WindowGeneral
import LerProof.Rules
import LerProof.Bare
/-!
# The exact sum over all syndromes: what the kernel computes

For a circuit whose observable is connected with few detectors, the kernel can add up the probabilities of all syndromes.  It does four things:

* `pass` goes through the circuit backwards.  It lists for each noisy operation how likely its faults are and what each of them flips.
* `shorten` joins the operations that flip the same, so that some dozens of them remain.
* `spread` makes the table of the probabilities `P(v)`, where `v` says which detectors and whether the observable is flipped.  It adds one operation
  after the other and rounds down.
* `light` makes the table of the lightest weights `W(v)`: no set of edges that flips `v` weighs less.

No decoder runs here.  `W` says which observables the lightest corrections of a syndrome flip, and a promise about the decoder says that its answer
is one of these.

All entries of a table are lanes of one number, so an operation on all of them is one step of the kernel.  The noisy operations are sorted by the highest
bit that they flip.  So the tables are small in the beginning and grow with each new bit.
-/
namespace LerProof.Syndromes
open DecoderProof

/-- A list of pairs: how much, and what is flipped.  For a noisy operation these are the numerators of its faults, and for a graph the weights of its
edges. -/
abbrev Kind := List (Nat × Nat)

/-- What is looked at: bit `0` is the observable, and bit `j + 1` is detector `sel[j]`. -/
noncomputable def look (sel : List Nat) (s l : Nat) : Nat := Nat.add (Nat.mod l 2) (Nat.mul 2 (select sel s))

/-- What inverting the result `i` flips. -/
noncomputable def turned (C : Circuit) (sel : List Nat) (i : Nat) : Nat :=
  look sel (parities (fun k => decide (k = i)) C.detectors) (parities (fun k => decide (k = i)) C.observables)

/-- Put an entry in its place in a sorted list. -/
noncomputable def insert {α : Type} (key : α → Nat) (c : α) (S : List α) : (List α → Bool) → Bool :=
  List.rec (fun k => k [c]) (fun d S ih k => if! (Nat.ble (key c) (key d)) then (k (c :: d :: S)) else (ih fun S => k (d :: S))) S

/-! ## The faults -/

section pass
variable (q : Nat) (R : Nat → Nat)

/-- Add a set to that of qubit `i`.  Each qubit has a lane of `q` bits. -/
def mix (X i v : Nat) : Nat := Nat.xor X (Nat.shiftLeft v (Nat.mul q i))

/-- What a bit flip of each qubit changes, before an operation. -/
def bits (X Z : Nat) : Op → Nat
  | .H i => mix q X i (Nat.xor (lane q X i) (lane q Z i))
  | .S i => mix q X i (lane q Z i)
  | .CX a b => mix q X a (lane q X b)
  | .CZ a b => bif Nat.beq a b then mix q X a (lane q Z a) else mix q (mix q X a (lane q Z b)) b (lane q Z a)
  | .R i => mix q X i (lane q X i)
  | .M i j => mix q X i (R j)
  | .noise _ => X

/-- What a phase flip of each qubit changes, before an operation. -/
def phases (X Z : Nat) : Op → Nat
  | .H i => mix q Z i (Nat.xor (lane q X i) (lane q Z i))
  | .CX a b => mix q Z b (lane q Z a)
  | .R i => mix q Z i (lane q Z i)
  | _ => Z

/-- What a fault flips. -/
def effect (X Z : Nat) (a : Fault) : Nat := Track.effect (lane q X) (lane q Z) R a

/-- One more fault with the number `p` that flips `e`. -/
noncomputable def put (p e : Nat) (c : Kind) : (Kind → Bool) → Bool :=
  List.rec (fun k => k [(p, e)]) (fun a c ih k => if! (Nat.beq a.2 e) then (force (Nat.add a.1 p) fun p => k ((p, e) :: c)) else (ih fun c => k (a :: c))) c

/-- The faults of one operation.  Those that flip the same are one, and those that flip nothing are left out. -/
noncomputable def kind (X Z : Nat) (l : List Fault) : (Kind → Bool) → Bool :=
  List.rec (fun k => k []) (fun a _ ih k => ih fun c => force (effect q R X Z a) fun e => if! (Nat.beq e 0) then (k c) else (put a.p e c k)) l

/-- The number of the highest bit that is flipped. -/
noncomputable def top (c : Kind) : Nat := Nat.log2 (List.rec 0 (fun a _ ih => Nat.lor a.2 ih) c)

/-- One operation: `X` and `Z` before it, and its faults if it is noisy. -/
noncomputable def before (op : Op) (X Z : Nat) (S : List Kind) (k : Nat → Nat → List Kind → Bool) : Bool :=
  Op.rec (motive := fun _ => Bool → Bool) (fun _ b => b) (fun _ b => b) (fun _ _ b => b) (fun _ _ b => b) (fun _ b => b) (fun _ _ b => b)
    (fun l _ => kind q R X Z l fun c => insert top c S fun S => k X Z S) op
    (force (bits q R X Z op) fun X' => force (phases q X Z op) fun Z' => k X' Z' S)

/-- All operations, from the last to the first. -/
noncomputable def pass (ops : List Op) : (Nat → Nat → List Kind → Bool) → Bool :=
  List.rec (fun k => k 0 0 []) (fun op _ ih k => ih fun X Z S => before q R op X Z S k) ops

end pass

/-- The edges that flip one of the detectors in `sel`, whose mask is `mask`, sorted by the highest bit.  The other edges may not flip the observable,
and no edge may flip a detector of `sel` together with another one. -/
noncomputable def gather (sel : List Nat) (mask : Nat) (G : Graph) : (Kind → Bool) → Bool :=
  List.rec (fun k => k []) (fun g _ ih k => ih fun E => force (flips g.D) fun d => force (flips g.L) fun l =>
    if! (Nat.beq (Nat.land d mask) d) then (if! (Nat.blt l 2) then (insert (fun a => Nat.log2 a.2) (g.w, look sel d l) E k) else false)
    else (if! (Nat.beq (Nat.land d mask) 0) then (if! (Nat.beq l 0) then (k E) else false) else false)) G

/-- How likely it is that a noisy operation flips anything. -/
noncomputable def mass (c : Kind) : Nat := List.rec 0 (fun a _ ih => Nat.add a.1 ih) c

/-! ## A shorter list of faults -/

section shorter
variable (D : Nat)

/-- Flip `e` once more, with the probability `q / D`.  The list has one entry for each set. -/
noncomputable def join (q e : Nat) (F : Kind) : (Kind → Bool) → Bool :=
  List.rec (fun k => k [(q, e)]) (fun a F ih k =>
    if! (Nat.beq a.2 e) then (force (Nat.sub (Nat.add a.1 q) (Nat.succ (Nat.div (Nat.mul 2 (Nat.mul a.1 q)) D))) fun q => k ((q, a.2) :: F))
    else (if! (Nat.blt e a.2) then (k ((q, e) :: a :: F)) else (ih fun F => k (a :: F)))) F

/-- The shares with the new denominator, rounded down. -/
noncomputable def lower (den : Nat) (c : Kind) : (Kind → Bool) → Bool :=
  List.rec (fun k => k []) (fun a _ ih k => force (Nat.div (Nat.mul a.1 D) den) fun p => ih fun c => k ((p, a.2) :: c)) c

/-- The probabilities `x`, `y`, `z` over `den` of `a`, `b` and `a ⊕ b` are at least those of three independent flips, but for a factor `1 - 8 / D`. -/
def splits (den x y z p q r : Nat) : Bool :=
  let D₄ := D * D * D * D
  Nat.ble (x + y + z) den && Nat.ble p D && Nat.ble q D && Nat.ble r D &&
  Nat.ble ((D - 8) * ((D - p) * (D - q) * (D - r) + p * q * r) * den) (D₄ * (den - (x + y + z))) &&
  Nat.ble ((D - 8) * (p * (D - q) * (D - r) + (D - p) * q * r) * den) (D₄ * x) &&
  Nat.ble ((D - 8) * ((D - p) * q * (D - r) + p * (D - q) * r) * den) (D₄ * y) &&
  Nat.ble ((D - 8) * ((D - p) * (D - q) * r + p * q * (D - r)) * den) (D₄ * z)

/-- The three flips for these shares, if the list has them. -/
def flipsFor (x y z : Nat) : List (List Nat) → Option (Nat × Nat × Nat)
  | [x', y', z', p, q, r] :: hints => bif Nat.beq x x' && Nat.beq y y' && Nat.beq z z' then some (p, q, r) else flipsFor x y z hints
  | _ => none

/-- One operation more.  `F` are flips, `O` are the operations that cannot be split, and `l` is what was lost, over `D`. -/
noncomputable def absorb (den : Nat) (hints : List (List Nat)) (c : Kind) (F : Kind) (O : List Kind) (l : Nat) (k : Kind → List Kind → Nat → Bool) : Bool :=
  let other := lower D den c fun c' => Nat.ble (Nat.mul 2 (mass c')) D &&! force (Nat.add l (Nat.mul 2 c.length)) fun l => k F (c' :: O) l
  match c with
  | [] => k F O l
  | [a] => force (Nat.div (Nat.mul a.1 D) den) fun p => Nat.ble (Nat.mul 2 p) D &&! join D p a.2 F fun F => force (Nat.add l 4) fun l => k F O l
  | [a, b, c] => match flipsFor a.1 b.1 c.1 hints with
    | some (p, q, r) => if! (Nat.beq c.2 (Nat.xor a.2 b.2)) then (splits D den a.1 b.1 c.1 p q r &&! Nat.ble (Nat.mul 2 p) D &&! Nat.ble (Nat.mul 2 q) D &&! Nat.ble (Nat.mul 2 r) D &&!
        join D r c.2 F fun F => join D q b.2 F fun F => join D p a.2 F fun F => force (Nat.add l 14) fun l => k F O l) else other
    | none => other
  | _ => other

/-- All operations. -/
noncomputable def shorten (den : Nat) (hints : List (List Nat)) (S : List Kind) : (Kind → List Kind → Nat → Bool) → Bool :=
  List.rec (fun k => k [] [] 0) (fun c _ ih k => ih fun F O l => Nat.ble (mass c) den &&! absorb D den hints c F O l k) S

/-- One list, sorted by the highest bit. -/
noncomputable def sorted (F : Kind) (O : List Kind) : (List Kind → Bool) → Bool :=
  List.rec (fun k => k (F.map fun a => [a])) (fun c _ ih k => ih fun M => insert top c M k) O

end shorter

/-! ## The tables -/

/-- Widths and scales.  Qubits have lanes of `q` bits and entries of tables lanes of `w` bits.  Probabilities have the denominator `2 ^ s`, and one
operation multiplies them with `c · d / 2 ^ r`, where `d` is the denominator of the shorter list. -/
structure Sizes where
  q : Nat
  w : Nat
  s : Nat
  r : Nat
  c : Nat
  d : Nat

section tables
variable (L : Sizes)

/-- Entry `v` of the new table is entry `v ⊕ e` of the old one. -/
noncomputable def turn (n e : Nat) : Nat → (Nat → Bool) → Bool :=
  Nat.rec (fun P k => k P) (fun b ih P k =>
    if! (Nat.beq (Nat.mod (Nat.shiftRight e b) 2) 0) then (ih P k) else (force (Vec.flip L.w n b P) fun P => ih P k)) n

/-- Add the entries that come from the faults of one operation. -/
noncomputable def shares (n P : Nat) (c : Kind) : Nat → (Nat → Bool) → Bool :=
  List.rec (fun T k => k T) (fun a _ ih T k =>
    if! (Nat.blt a.2 (Nat.pow 2 n)) then (turn L n a.2 P fun Q => force (Nat.add T (Nat.mul (Nat.mul L.c a.1) Q)) fun T => ih T k) else false) c

/-- One operation: the new table of probabilities, rounded down. -/
noncomputable def blur (den n P : Nat) (c : Kind) (k : Nat → Bool) : Bool :=
  if! (Nat.ble (mass c) den) then (shares L n P c (Nat.mul (Nat.mul L.c (Nat.sub den (mass c))) P) fun T =>
    force (Nat.land (Nat.shiftRight T L.r) (rep L.w (Nat.sub (Nat.pow 2 (Nat.sub L.w L.r)) 1) n)) k) else false

/-- The table of all probabilities. -/
noncomputable def spread (den : Nat) (S : List Kind) : Nat → Nat → (Nat → Nat → Bool) → Bool :=
  List.rec (fun n P k => k n P) (fun c _ ih n P k =>
    force (Nat.succ (top c)) fun m => if! (Nat.ble n m) then (blur L den m P c fun P => ih m P k) else false) S

/-- More than the weight of any correction that counts. -/
def far : Nat := 1099511627776

/-- The smaller one of two values, in each lane. -/
noncomputable def least (n x y : Nat) (k : Nat → Bool) : Bool :=
  force (lanesCmp L.w (Nat.pow 2 n) (rep L.w (Nat.pow 2 (Nat.sub L.w 1)) n) x y) fun c =>
    force (Nat.add (Nat.land x (Nat.mul (Nat.sub (Nat.pow 2 L.w) 1) c))
      (Nat.land y (Nat.mul (Nat.sub (Nat.pow 2 L.w) 1) (Nat.sub (rep L.w 1 n) c)))) k

/-- The table of the lightest weights. -/
noncomputable def light (E : Kind) : Nat → Nat → (Nat → Nat → Bool) → Bool :=
  List.rec (fun n W k => k n W) (fun a _ ih n W k =>
    force (Nat.succ (Nat.log2 a.2)) fun m => if! (Nat.ble n m) then (if! (Nat.blt a.1 far) then (
      force (Nat.add W (Nat.sub (rep L.w far m) (rep L.w far n))) fun W => turn L m a.2 W fun U =>
        force (Nat.add U (rep L.w a.1 m)) fun U => least L m W U fun W => ih m W k) else false) else false) E

/-- The sum of the entries of `P` where `y` is smaller than `x`. -/
noncomputable def total (n P x y : Nat) : Nat :=
  Nat.mod (Nat.land P (Nat.mul (Nat.sub (Nat.pow 2 L.w) 1)
    (Nat.sub (rep L.w 1 n) (lanesCmp L.w (Nat.pow 2 n) (rep L.w (Nat.pow 2 (Nat.sub L.w 1)) n) x y)))) (Nat.sub (Nat.pow 2 L.w) 1)
end tables

/-- Room for one multiplication in each lane. -/
noncomputable def fits (L : Sizes) (den n : Nat) : Bool :=
  Nat.blt (Nat.add (Nat.add L.s L.r) 1) L.w &&! Nat.ble 43 L.w &&! Nat.ble (Nat.mul L.c den) (Nat.pow 2 L.r) &&! Nat.blt 0 (Nat.mul L.c den) &&! Nat.ble n L.q

/-- The tables `P` of the probabilities and `W` of the lightest weights, for the `sel.length + 1` bits that are looked at.  The shorter list has `m`
operations, and it has lost `l / d`. -/
noncomputable def tables (κ : Nat) (L : Sizes) (C : Circuit) (hints : List (List Nat)) (sel : List Nat) (G : Graph) (k : Nat → Nat → Nat → Nat → Nat → Bool) : Bool :=
  force (Nat.succ sel.length) fun N => fits L L.d N &&! Nat.blt κ far &&! Nat.ble 8 L.d &&! Nat.blt 0 C.den &&! Nat.beq C.observables.length 1 &&!
    force (scope sel) fun mask => gather sel mask G fun E =>
    pass L.q (turned C sel) C.ops fun _ _ S => shorten L.d C.den hints S fun F O l => Nat.blt l L.d &&! sorted F O fun S =>
    spread L L.d S 0 (Nat.pow 2 L.s) fun n P => light L E 0 0 fun m W =>
      if! (Nat.beq m N) then (if! (Nat.ble n N) then (k N P W l S.length) else false) else false

/-- At least `low / unit` and at most `high / unit`, if `less` and `more` are what the tables add up to, each entry `k` times: `less` for the event and
`more` against it. -/
noncomputable def between (L : Sizes) (l m k less more low high unit : Nat) : Bool :=
  force (Nat.mul k (Nat.mul L.d (Nat.mul (Nat.pow 2 L.s) (Nat.pow (Nat.mul L.c L.d) m)))) fun a =>
  force (Nat.mul (Nat.sub L.d l) (Nat.mul unit (Nat.pow 2 (Nat.mul L.r m)))) fun b =>
    Nat.blt 0 unit &&! Nat.ble (Nat.mul low a) (Nat.mul less b) &&! Nat.ble (Nat.mul (Nat.sub unit high) a) (Nat.mul more b)

/-- **The check, with a tolerance `κ`.**  For at least `low / unit` of the probability, all corrections that weigh at most `κ` more than a lightest one flip
the observable differently from the errors, and for at least `1 - high / unit` all of them flip it as the errors do. -/
noncomputable def close (κ : Nat) (L : Sizes) (C : Circuit) (hints : List (List Nat)) (sel : List Nat) (G : Graph) (low high unit : Nat) : Bool :=
  tables κ L C hints sel G fun N P W l m => turn L N 1 W fun F => force (rep L.w κ N) fun K =>
    force (total L N P W (Nat.add F K)) fun less => force (total L N P F (Nat.add W K)) fun more => between L l m 1 less more low high unit

/-- **The check** for the lightest corrections only. -/
noncomputable def ok : Sizes → Circuit → List (List Nat) → List Nat → Graph → Nat → Nat → Nat → Bool := close 0
end LerProof.Syndromes
