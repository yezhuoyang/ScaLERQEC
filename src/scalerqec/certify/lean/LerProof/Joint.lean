import LerProof.SoundSweep
import LerProof.Marks
import LerProof.Program
/-!
# Exact results for circuits

The distribution of what a decoder sees can also be computed for the noisy circuit itself.  The pass goes backwards as in
`Extract`, but its sets are views, and a noisy operation mixes the table with copies of itself that are shifted by the
effects of the faults.
-/
namespace LerProof
open DecoderProof

/-- The faults of each operation have at most the total probability one, and there is one observable. -/
def Circuit.properOk (C : Circuit) : Bool :=
  Nat.blt 0 C.den && Nat.beq C.observables.length 1 && C.ops.all fun
    | .noise l => Nat.ble (l.foldr (fun a n => Nat.add a.p n) 0) C.den
    | _ => true

namespace Exact
open Sweep

/-! ## The checker -/

/-- The bits of `e` below `n`. -/
def bitsBelow (e : Nat) : Nat → List Nat
  | 0 => []
  | n + 1 => cond (e.testBit n) (n :: bitsBelow e n) (bitsBelow e n)

/-- Add `p` to the probability of the effect `e`. -/
def tally (e p : Nat) : List (Nat × Nat) → List (Nat × Nat)
  | [] => [(e, p)]
  | a :: l => cond (Nat.beq a.1 e) ((e, Nat.add a.2 p) :: l) (a :: tally e p l)

/-- The effects of the faults of one operation, each with its probability. -/
def effects (W : Sweep) (X Z : Nat) : List Fault → List (Nat × Nat)
  | [] => []
  | a :: l => cond (Nat.beq (W.effect X Z a) 0) (effects W X Z l) (tally (W.effect X Z a) a.p (effects W X Z l))

/-- The table `P`, mixed with copies that are shifted by the effects in the list and scaled by `2^r`.  `left` is what these
effects have left of the denominator. -/
def mixed (L : Layout) (den P : Nat) : List (Nat × Nat) → Nat → Nat
  | [], left => Nat.mul (Nat.div (Nat.mul left (Nat.pow 2 L.r)) den) P
  | a :: l, left => Nat.add
      (Nat.mul (Nat.div (Nat.mul a.2 (Nat.pow 2 L.r)) den) (Vec.perm L.k (L.n + 1) (bitsBelow a.1 (L.n + 1)) P))
      (mixed L den P l (Nat.sub left a.2))

/-- Divide each lane by `2^r`, rounding down. -/
def settle (L : Layout) (Q : Nat) : Nat :=
  Nat.land (Nat.shiftRight Q L.r) (rep L.k (Nat.sub (Nat.pow 2 (Nat.sub L.k L.r)) 1) (L.n + 1))

/-- One operation, backwards. -/
noncomputable def joinBack (W : Sweep) (L : Layout) (den : Nat) (op : Op) (X Z P : Nat) (k : Nat → Nat → Nat → Bool) :
    Bool :=
  match op with
  | .noise l =>
    let Q := settle L (mixed L den P (effects W X Z l) den)
    cond (Nat.ble 0 Q) (k X Z Q) false
  | op => W.back den op X Z [] 0 fun X Z _ _ => k X Z P

/-- All operations, from the last to the first. -/
noncomputable def joinAll (W : Sweep) (L : Layout) (den : Nat) (ops : List Op) :
    Nat → Nat → Nat → (Nat → Nat → Nat → Bool) → Bool :=
  List.rec (fun X Z P k => k X Z P)
    (fun op _ ih X Z P k => ih X Z P fun X Z P => joinBack W L den op X Z P k) ops

/-- The operations take the sets `X`, `Z` and the table `P` after them to `X'`, `Z'` and `P'` before them. -/
noncomputable def joinOk (W : Sweep) (L : Layout) (den : Nat) (ops : List Op) (X Z P X' Z' P' : Nat) : Bool :=
  joinAll W L den ops X Z P fun X₁ Z₁ P₁ => Nat.beq X₁ X' && Nat.beq Z₁ Z' && Nat.beq P₁ P'

/-- The whole circuit, checked stretch by stretch. -/
inductive Joined (W : Sweep) (L : Layout) (den : Nat) : List Op → Nat → Nat → Nat → Prop
  | done : Joined W L den [] 0 0 (Nat.pow 2 L.s)
  | more {ops ops' : List Op} {X Z P X' Z' P' : Nat} (h : joinOk W L den ops X Z P X' Z' P' = true)
      (rest : Joined W L den ops' X Z P) : Joined W L den (ops ++ ops') X' Z' P'

/-- Add the name of each set to the lanes of its results.  The sets are numbered from `d` on. -/
def nameAll (K : Nat) (name : Nat → Nat) : List (List Nat) → Nat → Nat → Nat
  | [], _, R => R
  | l :: ls, d, R => nameAll K name ls (d + 1) (l.foldr (fun i R => mix K R i (name d)) R)

/-- `W.results` tells what inverting a measurement result changes in the view. -/
def viewsOk (C : Circuit) (W : Sweep) (L : Layout) : Bool :=
  Nat.beq W.K (L.n + 1) && Nat.beq W.results
    (nameAll W.K (fun _ => Nat.pow 2 L.n) C.observables 0
      (nameAll W.K (fun d => select L.sel (Nat.shiftLeft 1 d)) C.detectors 0 0))

end Exact
end LerProof
