import LerProof.Couple
/-!
# A table of chains

A chain is a set of edges of the matching graph.  Its price is the product of the prices of its edges, and no edge has a lower price than the
faults that flip it have probability.  A table of chains gives an upper end for `matching` in three steps:

1. `marked_le`, the union bound: how likely it is that the edges which the errors flip contain a chain is at most the sum of the prices.
2. `table`: that sum is at most a number.  The kernel has checked this with one row of numbers for each place of the graph.
3. `covers`: if two sets of edges flip the same detectors, a lightest one and one that flips other observables, then the second one contains a chain.

Only the first one is about the noise.  None is about a decoder.
-/
namespace LerProof
open DecoderProof

/-- The edges `E` contain one of the chains, and that chain has no edge twice. -/
def contains (chains : List (List Nat)) (E : Choice) : Prop := ∃ F ∈ chains, F.Nodup ∧ ∀ i ∈ F, E i = true

/-- Every set of edges that flips the detectors `s` and the observables `l` contains a chain. -/
def marked (edges : Graph) (chains : List (List Nat)) (s l : Nat) : Prop :=
  ∀ E, edges.syndrome E = s → edges.observables E = l → contains chains E

/-- A table of chains for the circuit `C` and corrections on the graph `G`, with the total `U`.  Only the detectors in `part` are connected with the
observable. -/
structure Circuit.Chains (C : Circuit) (G : Graph) (part : Nat) (U : Rat) where
  /-- The edges that flip detectors of the part. -/
  edges : Graph
  /-- The chains, as lists of numbers of edges. -/
  chains : List (List Nat)
  /-- The size of the table: its places, and the number of edges. -/
  places : Nat
  count : Nat
  counted : edges.length = count
  /-- What a run of the circuit shows of the edges, and their prices. -/
  Shows : Nat → Nat → Choice → Prop
  price : Nat → Rat
  noise : C.Coupling Shows price
  shows : ∀ {s l E}, Shows s l E → edges.syndrome E = s &&& part ∧ edges.observables E = l
  covers : ∀ {s x E}, G.Best s x 0 → edges.syndrome E = s &&& part → edges.observables E ≠ G.observables x → contains chains E
  table : rsum chains (wgt price) ≤ U

namespace Circuit.Chains
variable {C : Circuit} {G : Graph} {part : Nat} {U : Rat} (t : C.Chains G part U)

/-- **The union bound**: a chain of the table is flipped with at most the probability `Σ F, ∏ i ∈ F, price i`. -/
theorem marked_le : C.expect (fun s l => ind (marked t.edges t.chains (s &&& part) l)) ≤ rsum t.chains (wgt t.price) :=
  Rat.le_trans (t.noise.event_le (B := contains t.chains) fun _ _ E shows all => all E (t.shows shows).1 (t.shows shows).2)
    (t.noise.cover t.chains fun _ h => h)

end Circuit.Chains

/-! ## The order of the edges -/

private theorem swap (a b c : Nat) : a ^^^ (b ^^^ c) = b ^^^ (a ^^^ c) := by
  rw [← Nat.xor_assoc, Nat.xor_comm a, Nat.xor_assoc]

/-- If the edges get another order, each choice of edges has a partner that flips the same at the same weight. -/
private theorem reorder {G G' : Graph} (h : G.Perm G') (x : Choice) : ∃ y, G'.syndrome y = G.syndrome x ∧
    G'.observables y = G.observables x ∧ G'.weight y = G.weight x := by
  induction h generalizing x with
  | nil => exact ⟨x, rfl, rfl, rfl⟩
  | cons g _ ih =>
    obtain ⟨y, s, l, w⟩ := ih fun i => x (i + 1)
    exact ⟨cons (x 0) y, congrArg ((if x 0 then g.dets else 0) ^^^ ·) s, congrArg ((if x 0 then g.obs else 0) ^^^ ·) l,
      congrArg ((if x 0 then g.w else 0) + ·) w⟩
  | swap g k G =>
    exact ⟨cons (x 1) (cons (x 0) fun i => x (i + 2)), swap .., swap .., Nat.add_left_comm ..⟩
  | trans _ _ ih₁ ih₂ =>
    obtain ⟨y, s, l, w⟩ := ih₁ x
    obtain ⟨z, s', l', w'⟩ := ih₂ y
    exact ⟨z, s'.trans s, l'.trans l, w'.trans w⟩

/-- A best correction stays one, whatever the order of the edges. -/
theorem best_perm {G G' : Graph} (h : G.Perm G') {s κ : Nat} {x : Choice} (best : G.Best s x κ) :
    ∃ y, G'.Best s y κ ∧ G.observables x = G'.observables y := by
  obtain ⟨y, ys, yl, yw⟩ := reorder h x
  refine ⟨y, ⟨ys.trans best.1, fun u hu => ?_⟩, yl.symm⟩
  obtain ⟨v, vs, _, vw⟩ := reorder h.symm u
  have := best.2 v (vs.trans hu)
  omega

end LerProof
