import LerProof.Circuit
import LerProof.Sound
/-!
# From the circuit to the matching graph

The checker goes through the circuit backwards.  For each qubit it keeps the set of detectors that a bit flip would flip
from here on, and the same for a phase flip.  A gate exchanges or adds such sets.  At a noisy operation the effect of each
fault can be read off.  It must be nothing, or what some edge of the matching graph does; a hint names the edge, and the
probability of the fault is booked on the account of this edge.

Only the detectors of the part and the observable are followed, together with those detectors that no edge reaches.  The
sets of all qubits form one number with a lane for each qubit, and so do the accounts of all edges.
-/
namespace LerProof
open DecoderProof

/-- The name of detector `d` in the sets of the backward pass.  A set is the XOR of its names, so its plain mask starts at
bit 64.  The bits below are a fingerprint: the kernel hashes a number by its last 64 bits, and without them most sets
would collide. -/
def mark (d : Nat) : Nat :=
  Nat.add (Nat.pow 2 (Nat.add d 64)) (Nat.mod (Nat.mul (Nat.succ d) 11400714819323198485) 18446744073709551616)

/-- XOR of the names in a list. -/
noncomputable def marks (l : List Nat) : Nat := List.rec 0 (fun d _ ih => Nat.xor (mark d) ih) l

/-- What the backward pass refers to. -/
structure Sweep where
  /-- Width of a set, and width of an account. -/
  K : Nat
  w : Nat
  /-- Number of detectors.  The observable counts as one more detector with this number. -/
  count : Nat
  /-- Mask of the detectors that are followed. -/
  keep : Nat
  /-- Lane `i` is what inverting the measurement result `i` flips. -/
  results : Nat
  /-- What each edge of the part flips. -/
  edges : Tree Nat
  /-- Guard bits for the accounts. -/
  guard : Nat

namespace Sweep
open Tables (cut)
variable (W : Sweep)

/-- XOR `v` into lane `j`. -/
def mix (K x j v : Nat) : Nat := Nat.xor x (Nat.shiftLeft v (Nat.mul K j))

/-- XOR of the listed lanes and `v`. -/
noncomputable def gather (K x v : Nat) (l : List Nat) : Nat := List.rec v (fun j _ ih => Nat.xor (cut K x j) ih) l

/-- `gather` for compiled code, which does not support recursors. -/
def gatherCode (K x v : Nat) : List Nat → Nat
  | [] => v
  | j :: l => Nat.xor (cut K x j) (gatherCode K x v l)

/-- Both forms of `gather` agree. -/
@[csimp] theorem gather_code : @gather = @gatherCode := by
  funext K x v l
  induction l with
  | nil => rfl
  | cons j l ih => rw [gatherCode, ← ih]; rfl

/-- What a fault flips, if `X` and `Z` hold the sets after it. -/
def effect (X Z : Nat) (a : Fault) : Nat :=
  gather W.K X (gather W.K Z (gather W.K W.results 0 a.m) a.z) a.x

/-- Book the faults of one operation.  The hints name an edge for each fault that flips something, `acc` holds the
accounts, and `left` is what the faults so far have left of the denominator. -/
noncomputable def book (X Z : Nat) (k : List Nat → Nat → Bool) (l : List Fault) : List Nat → Nat → Nat → Bool :=
  List.rec (fun hints acc _ => cond (Nat.ble 0 acc) (k hints acc) false)
    (fun a _ ih hints acc left =>
      cond (Nat.ble a.p left)
        (cond (Nat.beq (W.effect X Z a) 0) (ih hints acc (Nat.sub left a.p))
          (List.rec false (fun i hints _ =>
            cond (Nat.beq (W.edges.get i) (W.effect X Z a))
              (ih hints (Nat.add acc (Nat.shiftLeft a.p (Nat.mul W.w i))) (Nat.sub left a.p)) false) hints))
        false) l

/-- One operation, backwards. -/
noncomputable def back (den : Nat) (op : Op) (X Z : Nat) (hints : List Nat) (acc : Nat)
    (k : Nat → Nat → List Nat → Nat → Bool) : Bool :=
  let K := W.K
  Op.rec
    (fun q => let d := Nat.xor (cut K X q) (cut K Z q); k (mix K X q d) (mix K Z q d) hints acc)
    (fun q => k (mix K X q (cut K Z q)) Z hints acc)
    (fun a b => k (mix K X a (cut K X b)) (mix K Z b (cut K Z a)) hints acc)
    (fun a b => cond (Nat.beq a b) false (k (mix K (mix K X a (cut K Z b)) b (cut K Z a)) Z hints acc))
    (fun q => k (mix K X q (cut K X q)) (mix K Z q (cut K Z q)) hints acc)
    (fun q i => k (mix K X q (cut K W.results i)) Z hints acc)
    (fun faults => W.book X Z (k X Z) faults hints acc den) op

/-- All operations, from the last to the first. -/
noncomputable def sweep (den : Nat) (ops : List Op) :
    Nat → Nat → List Nat → Nat → (Nat → Nat → List Nat → Nat → Bool) → Bool :=
  List.rec (fun X Z hints acc k => k X Z hints acc)
    (fun op _ ih X Z hints acc k => ih X Z hints acc fun X Z hints acc => W.back den op X Z hints acc k) ops

/-- At most `c` operations that take the sets `X`, `Z` after them to the sets `X'`, `Z'` before them, with the accounts
`acc`. -/
noncomputable def stretchOk (den : Nat) (ops : List Op) (c X Z X' Z' : Nat) (hints : List Nat) (acc : Nat) : Bool :=
  Nat.ble ops.length c
    && W.sweep den ops X Z hints 0 fun X₁ Z₁ _ A => Nat.beq X₁ X' && Nat.beq Z₁ Z' && Nat.beq A acc

/-- The whole circuit, checked stretch by stretch. -/
inductive Stretches (W : Sweep) (den : Nat) : List Op → Nat → Nat → List Nat → Nat → Prop
  | done : Stretches W den [] 0 0 [] 0
  | more {ops ops' : List Op} {c X Z X' Z' acc n : Nat} {hints accs : List Nat}
      (h : W.stretchOk den ops c X Z X' Z' hints acc = true) (rest : Stretches W den ops' X Z accs n) :
      Stretches W den (ops ++ ops') X' Z' (acc :: accs) (Nat.add c n)

/-- Put the name of each followed set into the lanes of its results.  The sets are numbered from `d` on. -/
noncomputable def collect (K keep : Nat) (sets : List (List Nat)) : Nat → Nat → (Nat → Nat → Bool) → Bool :=
  List.rec (fun d R k => k d R)
    (fun l _ ih d R k => cond (Nat.ble 0 R)
      (ih (Nat.succ d) (cond (keep.testBit d) (List.rec R (fun i _ ih => mix K ih i (mark d)) l) R) k) false) sets

/-- There is one observable, it comes after the detectors, and `W.results` is right. -/
noncomputable def resultsOk (C : Circuit) : Bool :=
  collect W.K W.keep C.detectors 0 0 fun d R => Nat.beq d W.count
    && collect W.K W.keep C.observables d R fun d R => Nat.beq d (Nat.succ W.count) && Nat.beq R W.results

end Sweep

namespace Tables
open Sweep
variable (C : Tables) (F : Frame) (W : Sweep)

/-- The part and the observable are followed, and so are all detectors that no edge reaches. -/
def keepOk : Bool :=
  let N := Nat.pow 2 W.count
  Nat.ble (Nat.add W.count 65) W.K && Nat.blt F.part N && W.keep.testBit W.count
    && Nat.beq (Nat.land F.part W.keep) F.part && Nat.beq (Nat.land F.part F.reach) F.part
    && Nat.beq (Nat.mod (Nat.lor W.keep F.reach) N) (Nat.sub N 1)

/-- The edges are the links from number `i` up to `j`, and `W.edges` tells what they flip. -/
noncomputable def linesOk (j : Nat) : Graph → Nat → Bool
  | [], i => Nat.beq i j
  | g :: G, i => edgeOk C F g (C.link i)
    && Nat.beq (W.edges.get i) (Nat.xor (marks g.D) (cond (Nat.beq (mask g.L) 0) 0 (mark W.count)))
    && linesOk j G (Nat.succ i)

/-- All edges of the part, from link `i` on. -/
inductive Lines (C : Tables) (F : Frame) (W : Sweep) : Nat → Graph → Prop
  | done : Lines C F W C.shape.m []
  | more {i j : Nat} {G G' : Graph} (h : linesOk C F W j G i = true) (rest : Lines C F W j G') : Lines C F W i (G ++ G')

/-- `W.edges` has no entries besides the edges of the part, and the prices of the links cover the accounts of a circuit
with `n` operations. -/
noncomputable def pricesOk (den n : Nat) (accs : List Nat) : Bool :=
  let S := C.shape
  let sum : Nat := List.rec 0 (fun a _ ih => Nat.add a ih) accs
  Nat.blt 0 den && Nat.blt 0 W.w && W.edges.fills 0 S.m && isFill W.w (Nat.pow 2 (Nat.sub W.w 1)) S.m W.guard
    && Nat.blt (Nat.mul (Nat.mul (Nat.succ n) den) (Nat.pow 2 (Nat.succ S.t))) (Nat.pow 2 W.w)
    && lanesLe W.w S.m W.guard (Nat.mul sum (Nat.pow 2 S.t))
      (Nat.mul (C.links.sum fun i l => Nat.shiftLeft l.q (Nat.mul W.w i)) den)

end Tables
end LerProof
