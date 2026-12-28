import LerProof.Check
/-!
# Counting the faults of a chain

These checks establish the thresholds of `LerProof.Order`: every chain names at least `t` faults.  The tables are packed
like the distances, with one lane for each node, so that one comparison treats all nodes at once.
-/
namespace LerProof
open DecoderProof

/-- Thresholds for up to `t` faults.  Item `k` of `after` has the threshold after a run that ended at `h` in lane `h`, if
at most `k` faults follow.  Item `k` of `before` has the threshold before a run that begins at `a` in lane `a`, if this run
and all later ones have at most `k` faults. -/
structure Order where
  t : Nat
  /-- Added to all thresholds, so that they are natural numbers. -/
  shift : Nat
  /-- Lane `a` is the distance from `a` to the nearer side of the boundary. -/
  edge : Nat
  after : List Nat
  before : List Nat
  /-- Entry `c`: no run from `a` to `c` has fewer faults than lane `a` tells. -/
  hops : Tree Nat

namespace Tables

/-- `p` holds for all numbers below `t`. -/
noncomputable def upTo (t : Nat) (p : Nat → Bool) : Bool := Nat.rec true (fun k ih => cond (p k) ih false) t

/-- Item `k` of a list. -/
noncomputable def nth (l : List Nat) : Nat → Nat :=
  List.rec (fun _ => 0) (fun a _ ih k => Nat.rec a (fun j _ => ih j) k) l

variable (C : Tables) (O : Order)

/-- The largest threshold that leaves room in a lane. -/
def topRank (S : Shape) : Nat := Nat.div (Nat.sub (Nat.pow 2 (Nat.sub S.kd 2)) 1) S.δ

/-- All thresholds are small, and the start lies below the last one. -/
noncomputable def rankSizes : Bool :=
  let S := C.shape
  let top := Nat.mul (topRank S) C.ones
  Nat.blt O.t (Nat.pow 2 (Nat.sub S.kd 1)) && fits S.kd (S.n + 2) C.Hd O.edge (Nat.mul (Nat.pow 2 (Nat.sub S.kd 3)) C.ones)
    && Nat.ble (dipAt C S.n) O.shift && Nat.ble O.shift (topRank S)
    && upTo O.t (fun k => fits S.kd (S.n + 2) C.Hd (nth O.after k) top && fits S.kd (S.n + 2) C.Hd (nth O.before k) top)
    && (Nat.beq O.t 0 || Nat.blt O.shift (cut S.kd (nth O.after (Nat.pred O.t)) (Nat.succ S.n)))

/-- The numbers of faults on the runs that end at `a`: one more than up to the last but one node. -/
noncomputable def hopOk (a : Nat) : Bool :=
  let S := C.shape
  let hop := O.hops.get a
  fits S.kd (S.n + 2) C.Hd hop (Nat.mul (Nat.pow 2 (Nat.sub S.kd 2)) C.ones) && (C.row a).adj.all fun i =>
    let b := other (C.link i) a
    Nat.beq b S.n || (Nat.ble (cut S.kd hop b) 1 &&
      (Nat.beq b (Nat.succ S.n) || le S.kd (S.n + 2) C.Hd hop (Nat.add (O.hops.get b) C.ones)))

/-- The gap to `a` from any other node except the far side.  At the far side the search stops instead. -/
noncomputable def skipOk (a k : Nat) : Bool :=
  let S := C.shape
  let after := nth O.after k
  let before := cut S.kd (nth O.before k) a
  cond (Nat.beq a (Nat.succ S.n)) (Nat.ble (cut S.kd after a) before)
    (le S.kd (S.n + 2) C.Hd (Nat.mul S.δ after)
      (cond (Nat.beq a S.n) (Nat.add (C.row a).col (Nat.mul (Nat.mul S.δ (Nat.sub O.shift (dipAt C S.n))) C.ones))
        (Nat.add (Nat.add (C.row a).col (Nat.mul (Nat.mul S.δ before) C.ones)) (Nat.add
          (Nat.shiftLeft (Nat.pow 2 (Nat.sub S.kd 2)) (Nat.mul S.kd a))
          (Nat.shiftLeft (Nat.pow 2 (Nat.sub S.kd 2)) (Nat.mul S.kd S.n))))))

/-- The runs to `c` with `k - j` faults, if `j` faults may follow and there are at most `k` in total. -/
noncomputable def creditOk (c k j : Nat) : Bool :=
  let S := C.shape
  let r := C.row c
  let goal := cut S.kd (nth O.after j) c
  Nat.blt (Nat.add O.shift (up S r.e)) goal ||
    let top := Nat.mul (Nat.mul S.δ goal) C.ones
    let low := Nat.mul S.δ (nth O.before k)
    let some := lanesCmp S.kd (S.n + 2) C.Hd (O.hops.get c) (Nat.mul (Nat.sub k j) C.ones)
    let direct := lanesCmp S.kd (S.n + 2) C.Hd (Nat.add r.col low) top
    let around := lanesCmp S.kd (S.n + 2) C.Hd (Nat.add (Nat.add O.edge (Nat.mul r.e C.ones)) low) top
    Nat.beq (Nat.land some (Nat.lor (Nat.lor direct around) (Nat.shiftLeft 1 (Nat.mul S.kd S.n)))) some

/-- All checks at node `a`. -/
noncomputable def rankOk (a : Nat) : Bool :=
  Nat.beq (cut C.shape.kd O.edge a) (C.row a).e && upTo O.t (skipOk C O a)
    && (Nat.beq a (Nat.succ C.shape.n) || (hopOk C O a && upTo O.t fun k => upTo k (creditOk C O a k)))

end Tables
end LerProof
