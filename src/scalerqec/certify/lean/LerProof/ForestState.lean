import LerProof.Forest
/-!
# What the numbers of the search mean

`Forest` computes with numbers.  This file says which state a number stands for, when an entry of the tables is right, and
what the value of a state tells.  `SoundForest` proves that the program respects these meanings.
-/
namespace LerProof
open DecoderProof

end LerProof
namespace DecoderProof.Graph
open LerProof

/-- The detectors and the observables that the edge `j` flips, as masks. -/
def detsAt (G : Graph) (j : Nat) : Nat := (G.map (·.dets)).getD j 0
def obsAt (G : Graph) (j : Nat) : Nat := (G.map (·.obs)).getD j 0

end DecoderProof.Graph
namespace LerProof
open DecoderProof

namespace Forest

/-- How a state is stored.  Cycles with at most `W` edges are searched.  There are `m` detectors and `k` observables, `po`
and `pe` are the first bits for the observables and for the edges, the field of an edge has `w` bits, and each detector has a
tag without a meaning. -/
structure Layout where
  W : Nat
  m : Nat
  k : Nat
  po : Nat
  pe : Nat
  w : Nat
  tag : Nat → Nat

namespace Layout
variable (X : Layout) (G : Graph)

/-- The lowest bit of the field of the edge `j`. -/
def place (j : Nat) : Nat := X.pe + X.w * j

/-- A one in the field of each edge at the detector `c`. -/
def onesAt (c : Nat) : Nat := tot G.length fun j => if (G.detsAt j).testBit c then 2 ^ X.place j else 0

/-- The unit of the detector `c`: what is added to a state when `c` becomes violated. -/
def unit (c : Nat) : Nat := 1 + X.tag c * 2 ^ 16 + 2 ^ (64 + c) + X.onesAt G c

/-- The units of all detectors in the mask `V`. -/
def units (V : Nat) : Nat := tot X.m fun c => if V.testBit c then X.unit G c else 0

/-- What is added for the observables that the edge `j` flips. -/
def flips (j : Nat) : Nat := tot X.k fun i => if (G.obsAt j).testBit i then 2 ^ (X.po + 8 * i) else 0

/-- What is added if the edge `j` is free. -/
def flag (j : Nat) : Nat := 8 * 2 ^ X.place j

/-- The number that stands for a state. -/
def code (s : State) : Nat :=
  X.units G (G.syndrome (picked s.used)) + (s.used.map (X.flips G)).sum +
    tot G.length fun j => if s.free j then X.flag j else 0

/-- `T` stands for the state `s`, whose free edges are not used. -/
structure Stores (T : Nat) (s : State) : Prop where
  code : T = X.code G s
  nodup : s.used.Nodup
  used : ∀ i ∈ s.used, i < G.length
  free : ∀ i, s.free i = true → i < G.length ∧ i ∉ s.used

/-- The parts of a number do not run into each other, and an edge has at most seven detectors. -/
structure Room : Prop where
  size : X.W ≤ 80
  tags : ∀ c, X.tag c < 2 ^ 38
  observables : 64 + X.m ≤ X.po
  edges : X.po + 8 * X.k ≤ X.pe
  wide : 5 ≤ X.w
  aligned : (X.pe + 3) % X.w = 0
  dets : ∀ j, G.detsAt j < 2 ^ X.m
  seven : ∀ j, (tot X.m fun c => ((G.detsAt j).testBit c).toNat) ≤ 7
  obs : ∀ j, G.obsAt j < 2 ^ X.k

/-- The masks of the program. -/
structure Masked (M : Masks) : Prop where
  edges : M.edges = 2 * M.ones
  observables : M.observables = tot X.k fun i => 2 ^ (X.po + 8 * i)
  ones : M.ones = tot G.length fun j => 2 ^ X.place j
  test : M.test = 2 ^ 15 + 16 * M.ones
  detectors : M.detectors = 2 ^ 64 * (2 ^ X.m - 1)
  count : M.count = 2 ^ X.w - 1

/-- **What an entry of the tables should say.**  A detector has at most `most` edges, and their number can be read off as a
remainder. -/
inductive Good (most : Nat) : Site → Prop
  | detector (c : Nat) (inside : c < X.m) (few : (tot G.length fun j => ((G.detsAt j).testBit c).toNat) ≤ most)
      (count : most < 2 ^ X.w - 1) :
      Good most (.detector (2 ^ (64 + c)) (2 * X.unit G c) (X.onesAt G c) (8 * X.onesAt G c))
  | edge (j : Nat) (inside : j < G.length) : Good most (.edge (2 ^ 64 * G.detsAt j + X.flag j) (X.place j) (X.flips G j)
      (X.flag j) (X.flips G j + X.units G (G.detsAt j)))

/-- `q` describes the edge `j`, as the first edge of a cycle. -/
structure First (j : Nat) (q : Cand) : Prop where
  inside : j < G.length
  flag : q.flag = X.flag j
  add : q.add = X.flips G j + X.units G (G.detsAt j)

end Layout

/-! ## Values -/

/-- The levels of the program from `r` more edges on, for a search up to size `W`. -/
noncomputable def levels (W : Nat) (cycle other stop : Nat → Nat) (r : Nat) : Levels :=
  Nat.rec (.cons 0 (cycle W) (other W) (stop W) .nil) (fun r next => .cons (Nat.succ r) (cycle (Nat.sub W (Nat.succ r)))
    (other (Nat.sub W (Nat.succ r))) (stop (Nat.sub W (Nat.succ r))) next) r

/-- The number `T` stands for a state from which a search finds things that are worth `v`, and at most `n` of them. -/
def Finds (X : Layout) (G : Graph) (cycle other stop : Nat → Nat) (s : State) (v n : Nat) : Prop :=
  ∃ found stops, Explored G X.W s found stops ∧ worth G cycle other stop found stops = v ∧ found.length + stops.length ≤ n

/-- What is claimed about a known state. -/
def Known.Valid (X : Layout) (G : Graph) (cycle other stop : Nat → Nat) (k : Known) : Prop :=
  ∀ s, X.Stores G k.state s → s.used ≠ [] → s.used.length + k.r = X.W → Finds X G cycle other stop s k.value k.count

/-- The values that are used: each kind of result has its own digit to the base `2 ^ 32`. -/
def cycleAt (u : Nat) : Nat := 2 ^ (32 * u)
def stopAt (W u : Nat) : Nat := 2 ^ (32 * (W + 1 + u))
def otherAt (W u : Nat) : Nat := 2 ^ (32 * (2 * W + 2 + u))

/-- Digit `i` to the base `2 ^ 32`. -/
def digit (v i : Nat) : Nat := v / 2 ^ (32 * i) % 2 ^ 32

/-- The bound on the number of irreducible logical operators with `w` edges, from the value `v` of a search: those that were
found, or for larger sizes those that go through a state where the search stopped. -/
def countOf (W l : Nat) (b : Nat → Nat) (d v w : Nat) : Nat :=
  if w ≤ W then digit v w else tot (W + 1) fun u => digit v (W + 1 + u) * rest l b d (w - u)

/-- The search has found no cycle with fewer than `g` edges. -/
def girthOk (W g v : Nat) : Bool :=
  (List.range g).all fun u => digit v u == 0 && (digit v (2 * W + 2 + u) == 0)

end Forest
end LerProof
