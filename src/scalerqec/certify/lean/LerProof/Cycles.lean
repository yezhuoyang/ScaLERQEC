import LerProof.Rules
/-!
# Counting logical operators

For a graph whose edges have at most two ends, a failure is a chain, and `Chain` bounds the probabilities of all chains
together.  The graphs of quantum LDPC codes have edges with three and more ends.  There, a failure means that at least half of
some irreducible logical operator has occurred (`MinWeight.half`).  If all edges have the same weight, the only thing that
matters about a logical operator is its size.  So it suffices to know how many of them there are of each size (`AtMost`).

A *cycle* is a set of edges that flips no detector.  A search finds all irreducible cycles up to a size `W`, and it also knows
all states in which it stopped, because no cycle of this size could be reached any more (`Explored`).  The cycles with more
than `W` edges go through one of these states, and there are few of them (`rest`).

This file has the definitions.  The other files of this part are

* `SoundCycles`: how a search is put together, and what it says about the numbers of cycles;
* `Symmetry`: with symmetries, it is enough to search the cycles through one edge of each kind;
* `Forest`, `SoundForest`: the search as a program for the kernel;
* `Closings`, `SoundClosings`: better bounds for the cycles with more than `W` edges, from lists of small cycles;
* `Union`: from the numbers of logical operators to the logical error rate.
-/
namespace LerProof
open DecoderProof

/-- The number of ways to choose `k` out of `n` things. -/
def choose : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => choose n k + choose n (k + 1)

end LerProof
namespace DecoderProof.Graph
open LerProof

/-- The number of edges in a choice. -/
def size (G : Graph) (z : Choice) : Nat := tot G.length fun i => (z i).toNat

/-- An irreducible cycle: a set of edges that is not empty and flips no detector, and no other part of it than the empty one
flips no detector.  It may flip observables or not. -/
structure Cycle (G : Graph) (z : Choice) : Prop where
  inside : ∀ i, z i = true → i < G.length
  closed : G.syndrome z = 0
  some : z ≠ quiet
  small : ∀ y : Choice, (∀ i, y i = true → z i = true) → G.syndrome y = 0 → y = quiet ∨ y = z

/-- There are at most `N` irreducible logical operators with `w` edges. -/
def AtMost (G : Graph) (w N : Nat) : Prop :=
  ∃ 𝓛 : List (List Nat), 𝓛.length ≤ N ∧ (∀ F ∈ 𝓛, F.Nodup ∧ F.length = w) ∧
    ∀ z, G.Logical z → G.size z = w → ∃ F ∈ 𝓛, z = picked F

/-- There are at most `N` irreducible logical operators with `w` edges that contain the edge `x`. -/
def Through (G : Graph) (x w N : Nat) : Prop :=
  ∃ 𝓛 : List (List Nat), 𝓛.length ≤ N ∧ (∀ F ∈ 𝓛, F.Nodup ∧ F.length = w) ∧
    ∀ z, G.Logical z → z x = true → G.size z = w → ∃ F ∈ 𝓛, z = picked F

end DecoderProof.Graph
namespace LerProof
open DecoderProof

/-! ## Searches -/

/-- A state of a search: the edges that are used, and those that may still be added. -/
structure State where
  used : List Nat
  free : Nat → Bool

/-- `z` contains the used edges, and all its other edges are free. -/
def State.Allows (s : State) (z : Choice) : Prop :=
  (∀ i ∈ s.used, z i = true) ∧ ∀ i, z i = true → i ∈ s.used ∨ s.free i = true

/-- The result of a search for cycles with at most `W` edges, from the state `s` on.  Each irreducible cycle that `s` allows
is in the list `found`, or it has more than `W` edges and is allowed by one of the states in `stops`. -/
structure Explored (G : Graph) (W : Nat) (s : State) (found : List (List Nat)) (stops : List State) : Prop where
  found_ok : ∀ F ∈ found, F.Nodup ∧ F.length ≤ W
  stops_ok : ∀ t ∈ stops, t.used ≠ [] ∧ t.used.Nodup ∧ t.used.length ≤ W
  all : ∀ z, G.Cycle z → s.Allows z → (∃ F ∈ found, z = picked F) ∨ (W < G.size z ∧ ∃ t ∈ stops, t.Allows z)

open DecoderProof.Graph in
/-- For each nonempty set of edges there are at most `b` irreducible cycles that contain it and have exactly `r` more
edges.  If `2 r` is less than the size of the smallest cycle, there is only one, since two of them would differ by a
small cycle (`Closes.one`).  `Closings` finds good numbers `b` for some larger `r`. -/
def _root_.DecoderProof.Graph.Closes (G : Graph) (r b : Nat) : Prop :=
  ∀ U : List Nat, U ≠ [] → U.Nodup → ∃ 𝓛 : List (List Nat), 𝓛.length ≤ b ∧
    (∀ F ∈ 𝓛, F.Nodup ∧ F.length = U.length + r) ∧
      ∀ z, G.Cycle z → (∀ i ∈ U, z i = true) → G.size z = U.length + r → ∃ F ∈ 𝓛, z = picked F

/-- At most so many irreducible cycles contain a given nonempty set and have `r` more edges, if this number is at most
`b r` for each `r ≤ l`, and if no detector has more than `d + 1` edges.  The first `r - l` edges are added one after the
other.  Each of them must repair a detector that is violated, and there are at most `d` candidates. -/
def rest (l : Nat) (b : Nat → Nat) (d r : Nat) : Nat := d ^ (r - l) * b (r - (r - l))

/-- What a search has found, as one number: `cycle u` for each cycle with `u` edges that flips an observable, `other u` for
each other cycle with `u` edges, and `stop u` for each state with `u` used edges where the search stopped. -/
def worth (G : Graph) (cycle other stop : Nat → Nat) (found : List (List Nat)) (stops : List State) : Nat :=
  (found.map fun F => if G.observables (picked F) = 0 then other F.length else cycle F.length).sum
    + (stops.map fun t => stop t.used.length).sum

end LerProof
