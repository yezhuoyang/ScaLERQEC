import LerProof.Cycles
import LerProof.Bare
/-!
# A search for small cycles, as a program for the kernel

A *cycle* is a set of edges that flips no detector.  The search builds cycles edge by edge.  Its state has the edges that are
used, the detectors that they flip (these are *violated*), and the edges that are still free.  It goes on at a violated
detector.  Each cycle that can still be completed has a free edge there.  So the search tries free edges one after the other,
and an edge that has been tried is no longer free.  Three things can happen after an edge was added:

* no detector is violated any more: a cycle is found;
* the free edges cannot repair all violated detectors within the size `W`: the search stops here;
* else it goes on at one of the violated detectors.

The result is one number.  It adds up the values of all cycles and of all states where the search stopped, and the values are
chosen such that the numbers of cycles of each size can be read off.

**The certificate says everything.**  It names each edge that is tried, and the reason for each stop.  So the program never
looks for something.  Only at the end of a list of edges it has to see that nothing was forgotten: the detector has no other
free edge, or one test rejects all of them together.

**When does the search stop?**  An edge with `k` violated detectors repairs at most `k` of them.  If no free edge has more
than `t` of them, then `r` edges repair at most `t r`.  A single addition compares the numbers of all edges with `t` at once,
see `lift`.  The certificate can say more in three ways:

* There may be a few *heavy* edges that have more.  The certificate names them, and each of them counts for the violated
  detectors that it has beyond `t` (`lighter`).
* The search may get *stuck* at a violated detector: all free edges there have fewer than `t` of them, say at most `t - d`.
  One of these edges must be used, so `r` edges repair at most `t r - d` (`stuckAt`).  At the end of a list of edges, the
  same test rejects all edges that are left.
* Often one edge repairs all violated detectors and completes a cycle, and without this edge the search stops.  Then the
  certificate names it, instead of a list for the state (`closeBy`).

**A state is one number.**  From the lowest bit on:

* 16 bits with the number of violated detectors, and 48 bits with a tag, so that different states differ in their low bits;
* one bit for each detector, which tells whether it is violated;
* 8 bits for each observable, which count the used edges that flip it;
* a field of some bits for each edge: the number of its detectors that are violated, plus 8 if it is free.  So an edge can
  have up to seven detectors.

So a detector has a *unit*, the number that is added when it becomes violated.
-/
namespace LerProof
open DecoderProof

namespace Forest

/-- The first edge of a cycle: what is subtracted when it is no longer free, and what is added when it is used. -/
structure Cand where
  flag : Nat
  add : Nat

/-- An entry of the tables. -/
inductive Site where
  /-- A detector.
  * `bit`: the bit that tells whether it is violated;
  * `twice`: twice its unit;
  * `ones`: a one in the field of each edge there;
  * `flags`: the flags of all edges there. -/
  | detector (bit twice ones flags : Nat)
  /-- An edge.
  * `mask`: the bits of its detectors, and its flag;
  * `place`: the number of the lowest bit of its field;
  * `flips`: a one for each observable that it flips;
  * `flag`: what is subtracted when it is no longer free;
  * `add`: what is added when it is used, if none of its detectors is violated. -/
  | edge (mask place flips flag add : Nat)

/-- What the search needs to know at each depth.  With `r` more edges the size `W` is reached; `cycle` is the value of a
cycle that flips an observable, `other` that of any other cycle, and `stop` the value of a state where the search stops. -/
inductive Levels where
  | nil
  | cons (r cycle other stop : Nat) (next : Levels)

/-- Constants of the search.
* `edges`: a two in the field of each edge, so that four times this number has all flags;
* `observables`: a one for each observable;
* `bad`: a value that no search reaches;
* `ones`: a one in the field of each edge;
* `test`: a sixteen in the field of each edge, and `2 ^ 15`;
* `detectors`: the bits of all detectors;
* `count`: the remainder modulo this number counts flags, if there are not too many of them. -/
structure Masks where
  edges : Nat
  observables : Nat
  bad : Nat
  ones : Nat
  test : Nat
  detectors : Nat
  count : Nat

/-- A state whose search has been done elsewhere: how many edges may still follow, the state, its value, and a bound on the
number of cycles and stops behind it. -/
structure Known where
  r : Nat
  state : Nat
  value : Nat
  count : Nat

/-- The certificate for a state, where the search goes on at a detector.  It is the list of the edges `e` that are tried
there, and `rest` always is the part of the list after `e`.  The list `others` has the violated detectors of `e` besides the
one where the search goes on.  The search may also try edges at several detectors, one after the other.  The type `D` has the
detectors and the edges, and `K` the known states, together with proofs that they are right.  Arguments that often repeat
come first, so that terms can share them. -/
inductive Plan (D K : Type) where
  /-- The detector has no other free edge. -/
  | done
  /-- No other free edge can lead to a cycle.  Free edges have at most `t` violated detectors, and at least `more` fewer if
  they are at the detector where the search goes on. -/
  | low (t more : Nat)
  /-- From here on, edges at the violated detector `c` are tried. -/
  | turn (c : D) (rest : Plan D K)
  /-- The search stops after `e`, and `e` has no other violated detector.  Then no free edge has more than `t` of them. -/
  | plain (e : D) (t : Nat) (rest : Plan D K)
  /-- The search stops after `e`.  Then only the free edges in the list `heavy` have more than `t` violated detectors. -/
  | stop (e : D) (t : Nat) (heavy others : List D) (rest : Plan D K)
  /-- The search stops after `e`, because it gets stuck at the detector `c`.  This is violated then, and no free edge there
  can lead to a cycle.  The numbers have the same meaning as in `low`. -/
  | stuck (t more : Nat) (c e : D) (others : List D) (rest : Plan D K)
  /-- There is a cycle that ends with `e`. -/
  | cycle (e : D) (rest : Plan D K)
  /-- After `e` there is a cycle that ends with `f`.  Without `f` the search stops, and then no free edge has more than `t`
  violated detectors. -/
  | close (e : D) (others : List D) (f : D) (t : Nat) (rest : Plan D K)
  /-- After `e` the search goes on at `c`, with the certificate `kids`. -/
  | go (e : D) (others : List D) (c : D) (kids rest : Plan D K)
  /-- After `e` the state `k` is reached. -/
  | known (e : D) (others : List D) (k : K) (rest : Plan D K)

section
variable (M : Masks)

/-- This is added to a state for a test.  A free edge with `k` violated detectors has the number `8 + k` in its field, and
`8 + k + (7 - t)` has the bit with the value 16 if and only if `k > t`.  An edge that is not free never gets this bit.  In
the same way, the number `s` of violated detectors gets the bit with the value `2 ^ 15` if and only if `s > least`. -/
noncomputable def lift (t least : Nat) : Nat := Nat.add (Nat.mul (Nat.sub 7 t) M.ones) (Nat.sub 32767 least)

/-- **The test.**  The value `yes`, if the state `C` has more than `least` violated detectors, and if none of its free edges
has more than `t` of them. -/
noncomputable def dead (t yes least C : Nat) : Nat :=
  if! (Nat.beq (Nat.land (Nat.add C (lift M t least)) M.test) 32768) then yes else M.bad

variable {D K : Type} (site : D → Site) (known : K → Known)

/-- An edge was added, but its violated detectors are counted as if they were not repaired.  Subtract twice the unit of each
detector in the list from the state `C`.  The number `seen` has the bits of the violated detectors, and the flag of the edge.
At the end only the bit `last` and the flag may be left. -/
noncomputable def repair (flag last : Nat) (next : Nat → Nat) (others : List D) : Nat → Nat → Nat :=
  List.rec (fun seen C => if! (Nat.beq seen (Nat.add flag last)) then next C else M.bad)
    (fun d _ go seen C => Site.rec
      (fun bit twice _ _ => if! (Nat.beq (Nat.land seen bit) 0) then M.bad else go (Nat.sub seen bit) (Nat.sub C twice))
      (fun _ _ _ _ _ => M.bad) (site d)) others

/-- **Use the edge** `e` in the state `T`, at the detector with the numbers `bit` and `twice`.  Go on with the state `T`
without the edge, and with the state after it was used. -/
noncomputable def use (bit twice : Nat) (e : D) (others : List D) (T : Nat) (next : Nat → Nat → Nat) : Nat :=
  Site.rec (fun _ _ _ _ => M.bad) (fun mask _ _ flag add => repair M site flag bit (next (Nat.sub T flag)) others
    (Nat.land T mask) (Nat.sub (Nat.add (Nat.sub T flag) add) twice)) (site e)

/-- Take the heavy edges out of the state `C`.  Each of them adds the number of its violated detectors beyond `t` to
`least`. -/
noncomputable def lighter (t : Nat) (next : Nat → Nat → Nat) (heavy : List D) : Nat → Nat → Nat :=
  List.rec next (fun f _ go least C => Site.rec (fun _ _ _ _ => M.bad) (fun _ place _ flag _ =>
    if! (Nat.beq (Nat.land C flag) 0) then M.bad
    else go (Nat.add least (Nat.sub (Nat.land (Nat.shiftRight C place) 7) t)) (Nat.sub C flag)) (site f)) heavy

/-- The value `yes`, if the detector `c` is violated in the state `C`, and none of the free edges there can lead to a cycle
with at most `r` more edges.  Free edges have at most `t` violated detectors, and those at `c` have at least `more` fewer.
The test sees this after `more` was added to the fields of all edges at `c`. -/
noncomputable def stuckAt (t more r yes : Nat) (c : Site) (C : Nat) : Nat :=
  Site.rec (fun bit _ ones _ => if! (Nat.beq (Nat.land C bit) 0) then M.bad else
    dead M t yes (Nat.sub (Nat.mul t r) (Nat.land more 7)) (Nat.add C (Nat.mul (Nat.land more 7) ones)))
    (fun _ _ _ _ _ => M.bad) c

/-- The edge `f` has exactly the detectors that are violated in the state `C`.  So there is a cycle, with the value from the
level after it.  Add the number `yes`, if the search stops without `f`: then more than `least` detectors are violated, and no
other free edge has more than `t` of them. -/
noncomputable def closeBy (t yes least : Nat) (l : Levels) (f : Site) (C : Nat) : Nat :=
  Site.rec (fun _ _ _ _ => M.bad) (fun mask _ flips flag _ => if! (Nat.beq (Nat.land C (Nat.add M.detectors flag)) mask) then
    Nat.add (Levels.rec M.bad (fun _ cycle other _ _ _ =>
      if! (Nat.beq (Nat.land C M.observables) flips) then other else cycle) l) (dead M t yes least (Nat.sub C flag))
    else M.bad) f

/-- The value of a state `T`, for a given depth and a given detector.  The arguments are the fields of `Levels.cons` and of
`Site.detector`, and then the state. -/
abbrev Eval := (r cycle other stop : Nat) → Levels → (bit twice ones flags : Nat) → Nat → Nat

/-- Go on at the detector `c`, which must be violated. -/
noncomputable def goOn (kids : Eval) (l : Levels) (c : Site) (C : Nat) : Nat :=
  Site.rec (fun bit twice ones flags => if! (Nat.beq (Nat.land C bit) 0) then M.bad else
    Levels.rec M.bad (fun r cycle other stop next _ => kids r cycle other stop next bit twice ones flags C) l)
    (fun _ _ _ _ _ => M.bad) c

/-- **The search.**  The value of a state with this certificate. -/
noncomputable def eval (p : Plan D K) : Eval :=
  Plan.rec
    -- done
    (fun _ _ _ _ _ _ _ _ flags T => if! (Nat.beq (Nat.land T flags) 0) then 0 else M.bad)
    -- low
    (fun t more r _ _ stop _ _ _ ones flags T =>
      dead M t (Nat.mul (Nat.mod (Nat.land T flags) M.count) stop) (Nat.sub (Nat.mul t (Nat.succ r)) (Nat.land more 7))
        (Nat.add T (Nat.mul (Nat.land more 7) ones)))
    -- turn
    (fun c _ rest r cycle other stop next _ _ _ _ T => Site.rec (fun bit twice ones flags =>
      if! (Nat.beq (Nat.land T bit) 0) then M.bad else rest r cycle other stop next bit twice ones flags T)
      (fun _ _ _ _ _ => M.bad) (site c))
    -- plain
    (fun e t _ rest r cycle other stop next bit twice ones flags T => Site.rec (fun _ _ _ _ => M.bad)
      (fun mask _ _ flag add => if! (Nat.beq (Nat.land T mask) (Nat.add flag bit)) then
        dead M t (Nat.add stop (rest r cycle other stop next bit twice ones flags (Nat.sub T flag))) (Nat.mul t r)
          (Nat.sub (Nat.add (Nat.sub T flag) add) twice) else M.bad) (site e))
    -- stop
    (fun e t heavy others _ rest r cycle other stop next bit twice ones flags T => use M site bit twice e others T fun T C =>
      lighter M site t (dead M t (Nat.add stop (rest r cycle other stop next bit twice ones flags T))) heavy (Nat.mul t r) C)
    -- stuck
    (fun t more c e others _ rest r cycle other stop next bit twice ones flags T => use M site bit twice e others T
      fun T C => stuckAt M t more r (Nat.add stop (rest r cycle other stop next bit twice ones flags T)) (site c) C)
    -- cycle
    (fun e _ rest r cycle other stop next bit twice ones flags T => Site.rec (fun _ _ _ _ => M.bad)
      (fun mask _ flips flag _ => if! (Nat.beq (Nat.land T (Nat.add M.detectors flag)) mask) then
        Nat.add (if! (Nat.beq (Nat.land T M.observables) flips) then other else cycle)
          (rest r cycle other stop next bit twice ones flags (Nat.sub T flag)) else M.bad) (site e))
    -- close
    (fun e others f t _ rest r cycle other stop next bit twice ones flags T => use M site bit twice e others T fun T C =>
      closeBy M t (Nat.add stop (rest r cycle other stop next bit twice ones flags T)) (Nat.mul t r) next (site f) C)
    -- go
    (fun e others c _ _ kids rest r cycle other stop next bit twice ones flags T => use M site bit twice e others T
      fun T C => Nat.add (goOn M kids next (site c) C) (rest r cycle other stop next bit twice ones flags T))
    -- known
    (fun e others k _ rest r cycle other stop next bit twice ones flags T => use M site bit twice e others T fun T C =>
      if! (Nat.beq C (known k).state) then if! (Nat.beq r (known k).r) then
        Nat.add (known k).value (rest r cycle other stop next bit twice ones flags T) else M.bad else M.bad) p

/-- The value of the state `C`, where the search goes on at `c`. -/
noncomputable def evalAt (c : D) (kids : Plan D K) (l : Levels) (C : Nat) : Nat :=
  Levels.rec M.bad (fun _ _ _ _ next _ => goOn M (eval M site known kids) next (site c) C) l

/-- An upper bound on the number of cycles and stops that a plan can find, if no detector has more than `most` edges. -/
noncomputable def Plan.leaves (most : Nat) (p : Plan D K) : Nat :=
  Plan.rec 0 (fun _ _ => most) (fun _ _ n => n) (fun _ _ _ n => Nat.succ n) (fun _ _ _ _ _ n => Nat.succ n)
    (fun _ _ _ _ _ _ n => Nat.succ n) (fun _ _ n => Nat.succ n) (fun _ _ _ _ _ n => Nat.add n 2)
    (fun _ _ _ _ _ a b => Nat.add a b) (fun _ _ k _ n => Nat.add (known k).count n) p

end
end Forest
end LerProof
