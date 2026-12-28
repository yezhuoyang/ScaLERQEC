import LerProof.ForestState
import LerProof.Table
/-!
# Symmetries

The codes of interest look the same from every qubit: translations take edges to edges.  A symmetry takes cycles to cycles
and logical operators to logical operators, so it is enough to search the cycles through one edge of each kind.  This file
says what symmetries do, and it has checks for the kernel.

* `Symmetry`: a permutation of the edges, such that what an edge flips changes by a linear map.  Some power of a permutation
  is the identity, so the inverse is a symmetry as well (`Symmetry.inverse`).
* `Graph.Cycle.move`, `Graph.Logical.move`: a symmetry takes irreducible cycles to irreducible cycles.  So a bound for the
  edge `x` also holds for its image `σ x` (`Graph.Through.move`, `Symmetry.girth`).
* `Graph.atMost_of_through`: bounds for all edges give a bound for the number of all logical operators, since each of them is
  counted once for each of its edges.
* `Symmetry.of_moves`: how the kernel checks, edge by edge, that a table is a symmetry.
* `Orbits`: from a few start edges, the symmetries reach all edges.  The kernel walks along the symmetries to see this.  Then
  searches from the start edges tell the size of the smallest cycles (`Orbits.girth`) and the numbers of logical operators
  (`Orbits.atMost`).

With noisy measurements, the first and the last round differ from the others.  So the graph `G` may be a part of a larger
graph `G ++ extra`, where the extra edges connect the last round with the first one.  Then the translation in time is a
symmetry of the larger graph, and the searches are done there.
-/
namespace LerProof
open DecoderProof
open Graph

open DecoderProof.Graph in
/-- What an edge flips, as one mask: the detectors, and above them the observables. -/
def _root_.DecoderProof.Graph.markAt (G : Graph) (m j : Nat) : Nat := G.detsAt j ||| G.obsAt j <<< m

/-- `f` respects XOR. -/
def Linear (f : Nat → Nat) : Prop := f 0 = 0 ∧ ∀ a b, f (a ^^^ b) = f a ^^^ f b

/-- `σ` is a symmetry of a graph with `m` detectors.  It permutes the edges.  The detectors that an edge flips change by a
linear map, and the observables change by a linear map that may also look at the detectors. -/
structure Symmetry (G : Graph) (m : Nat) (σ : Nat → Nat) : Prop where
  inside : ∀ i < G.length, σ i < G.length
  injective : ∀ i < G.length, ∀ j < G.length, σ i = σ j → i = j
  dets : ∃ f, Linear f ∧ ∀ i < G.length, G.detsAt (σ i) = f (G.detsAt i)
  obs : ∃ f, Linear f ∧ ∀ i < G.length, G.obsAt (σ i) = f (G.markAt m i)

/-! ## Linear maps -/

/-- XOR of the numbers `g i` for all `i` in the list. -/
noncomputable def xorOver (F : List Nat) (g : Nat → Nat) : Nat := List.rec 0 (fun i _ s => Nat.xor (g i) s) F

private theorem xorOver_cons (i : Nat) (F : List Nat) (g : Nat → Nat) : xorOver (i :: F) g = g i ^^^ xorOver F g := rfl

private theorem xorOver_congr {F : List Nat} {f g : Nat → Nat} (h : ∀ i ∈ F, f i = g i) : xorOver F f = xorOver F g := by
  induction F with
  | nil => rfl
  | cons i F ih => rw [xorOver_cons, xorOver_cons, h i (by simp), ih fun j hj => h j (by simp [hj])]

private theorem xorOver_xor (F : List Nat) (f g : Nat → Nat) :
    xorOver F (fun i => f i ^^^ g i) = xorOver F f ^^^ xorOver F g := by
  induction F with
  | nil => exact (Nat.xor_self 0).symm
  | cons i F ih => simp only [xorOver_cons, ih]; ac_rfl

private theorem xorOver_map (F : List Nat) (σ g : Nat → Nat) : xorOver (F.map σ) g = xorOver F fun i => g (σ i) := by
  induction F with
  | nil => rfl
  | cons i F ih => rw [List.map_cons, xorOver_cons, ih, xorOver_cons]

private theorem xorOver_eq (F : List Nat) (g : Nat → Nat) : xorOver F g = F.foldr (fun i s => g i ^^^ s) 0 := by
  induction F with
  | nil => rfl
  | cons i F ih => rw [xorOver_cons, ih]; rfl

namespace Linear
variable {f g : Nat → Nat}

/-- One linear map after the other. -/
theorem comp (hf : Linear f) (hg : Linear g) : Linear fun x => f (g x) :=
  ⟨by simp only [hg.1, hf.1], fun a b => by simp only [hg.2, hf.2]⟩

/-- The sum of two linear maps. -/
theorem xor (hf : Linear f) (hg : Linear g) : Linear fun x => f x ^^^ g x :=
  ⟨by simp only [hf.1, hg.1, Nat.xor_self], fun a b => by simp only [hf.2, hg.2]; ac_rfl⟩

/-- Cutting off the bits from `m` on. -/
theorem mod (m : Nat) : Linear (· % 2 ^ m) := ⟨Nat.zero_mod _, fun _ _ => Nat.xor_mod_two_pow⟩

/-- Moving all bits up by `m` places. -/
theorem left (m : Nat) : Linear (· <<< m) := ⟨Nat.zero_shiftLeft _, fun _ _ => Nat.shiftLeft_xor_distrib⟩

/-- Moving all bits down by `m` places. -/
theorem right (m : Nat) : Linear (· >>> m) := ⟨Nat.zero_shiftRight _, fun _ _ => Nat.shiftRight_xor_distrib⟩

private theorem over (hf : Linear f) (F : List Nat) : xorOver F (fun i => f (g i)) = f (xorOver F g) := by
  induction F with
  | nil => exact hf.1.symm
  | cons i F ih => rw [xorOver_cons, xorOver_cons, hf.2, ih]

end Linear

/-- Masks below `2 ^ m` do not meet masks that are shifted by `m`. -/
private theorem or_shift {m a : Nat} (h : a < 2 ^ m) (b : Nat) : a ||| b <<< m = a ^^^ b <<< m := by
  apply Nat.eq_of_testBit_eq; intro k
  rw [Nat.testBit_or, Nat.testBit_xor, Nat.testBit_shiftLeft]
  by_cases hk : k < m
  · simp [Nat.not_le.2 hk]
  · rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le h (Nat.pow_le_pow_right Nat.two_pos (Nat.le_of_not_lt hk)))]
    simp

/-- The two parts of a mark. -/
private theorem mark_parts {m a : Nat} (h : a < 2 ^ m) (b : Nat) :
    (a ||| b <<< m) % 2 ^ m = a ∧ (a ||| b <<< m) >>> m = b := by
  constructor
  · rw [Nat.or_mod_two_pow, Nat.mod_eq_of_lt h, Nat.shiftLeft_eq, Nat.mul_mod_left, Nat.or_zero]
  · rw [Nat.shiftRight_or_distrib, Nat.shiftRight_eq_div_pow a, Nat.div_eq_of_lt h, Nat.shiftLeft_shiftRight, Nat.zero_or]

/-! ## Permutations of finitely many numbers -/

section
variable {n : Nat} {σ : Nat → Nat} (inside : ∀ i < n, σ i < n) (injective : ∀ i < n, ∀ j < n, σ i = σ j → i = j)
include inside

private theorem repeat_lt (k : Nat) {i : Nat} (hi : i < n) : Nat.repeat σ k i < n := by
  induction k with
  | zero => exact hi
  | succ k ih => exact inside _ ih

include injective

/-- Each number comes back, since there are only finitely many places to go. -/
private theorem comes_back {i : Nat} (hi : i < n) : ∃ p, 0 < p ∧ Nat.repeat σ p i = i := by
  refine Classical.byContradiction fun never => ?_
  have cancel (a p : Nat) (h : Nat.repeat σ a i = Nat.repeat σ (a + p) i) : i = Nat.repeat σ p i := by
    induction a with
    | zero => rwa [Nat.zero_add] at h
    | succ a ih =>
      rw [Nat.succ_add] at h
      exact ih (injective _ (repeat_lt inside _ hi) _ (repeat_lt inside _ hi) h)
  have different : ((List.range (n + 1)).map fun k => Nat.repeat σ k i).Nodup :=
    List.pairwise_map.2 (List.pairwise_lt_range.imp fun {a b} h (e : Nat.repeat σ a i = Nat.repeat σ b i) =>
      never ⟨b - a, by omega, (cancel a (b - a) (by rwa [Nat.add_sub_cancel' (Nat.le_of_lt h)])).symm⟩)
  have := different.length_le_of_subset (l₂ := List.range n) fun j hj => by
    obtain ⟨k, _, rfl⟩ := List.mem_map.1 hj
    exact List.mem_range.2 (repeat_lt inside k hi)
  simp at this; omega

/-- Some power is the identity. -/
private theorem exists_period : ∃ p, 0 < p ∧ ∀ i < n, Nat.repeat σ p i = i := by
  have add (a b i : Nat) : Nat.repeat σ (a + b) i = Nat.repeat σ a (Nat.repeat σ b i) := by
    induction a with
    | zero => rw [Nat.zero_add]; rfl
    | succ a ih => rw [Nat.succ_add]; exact congrArg σ ih
  have often {p i : Nat} (h : Nat.repeat σ p i = i) (k : Nat) : Nat.repeat σ (p * k) i = i := by
    induction k with
    | zero => rfl
    | succ k ih => rw [Nat.mul_succ, add, h, ih]
  have upTo (l : Nat) (hl : l ≤ n) : ∃ p, 0 < p ∧ ∀ i < l, Nat.repeat σ p i = i := by
    induction l with
    | zero => exact ⟨1, Nat.one_pos, by simp⟩
    | succ l ih =>
      obtain ⟨p, hp, all⟩ := ih (Nat.le_of_succ_le hl)
      obtain ⟨q, hq, last⟩ := comes_back inside injective (i := l) hl
      refine ⟨p * q, Nat.mul_pos hp hq, fun i hi => ?_⟩
      rcases Nat.lt_succ_iff_lt_or_eq.1 hi with hi | rfl
      · exact often (all i hi) q
      · rw [Nat.mul_comm]; exact often last p
  exact upTo n (Nat.le_refl n)

end

/-! ## Symmetries can be combined and inverted -/

namespace Symmetry
variable {G : Graph} {m : Nat} {σ τ : Nat → Nat} (hG : ∀ j, G.detsAt j < 2 ^ m)
include hG

/-- Doing nothing is a symmetry. -/
theorem refl : Symmetry G m id where
  inside _ h := h
  injective _ _ _ _ h := h
  dets := ⟨id, ⟨rfl, fun _ _ => rfl⟩, fun _ _ => rfl⟩
  obs := ⟨_, .right m, fun i _ => (mark_parts (hG i) _).2.symm⟩

/-- One symmetry after the other. -/
theorem comp (hσ : Symmetry G m σ) (hτ : Symmetry G m τ) : Symmetry G m fun i => σ (τ i) where
  inside i h := hσ.inside _ (hτ.inside i h)
  injective i hi j hj h := hτ.injective i hi j hj (hσ.injective _ (hτ.inside i hi) _ (hτ.inside j hj) h)
  dets := by
    obtain ⟨f, hf, ef⟩ := hσ.dets
    obtain ⟨g, hg, eg⟩ := hτ.dets
    exact ⟨_, hf.comp hg, fun i hi => by rw [ef _ (hτ.inside i hi), eg i hi]⟩
  obs := by
    obtain ⟨g, hg, eg⟩ := hτ.dets
    obtain ⟨f, hf, ef⟩ := hσ.obs
    obtain ⟨h, hh, eh⟩ := hτ.obs
    refine ⟨_, hf.comp ((hg.comp (.mod m)).xor ((Linear.left m).comp hh)), fun i hi => ?_⟩
    rw [ef _ (hτ.inside i hi), markAt, or_shift (hG _), eg i hi, eh i hi, markAt, (mark_parts (hG i) _).1]

/-- **The inverse of a symmetry is a symmetry**, because it is one of the powers. -/
theorem inverse (hσ : Symmetry G m σ) : ∃ τ, Symmetry G m τ ∧ ∀ i < G.length, τ (σ i) = i ∧ σ (τ i) = i := by
  obtain ⟨p, hp, all⟩ := exists_period hσ.inside hσ.injective
  obtain ⟨k, rfl⟩ : ∃ k, p = k + 1 := ⟨p - 1, by omega⟩
  have power (k : Nat) : Symmetry G m (Nat.repeat σ k) := by
    induction k with
    | zero => exact refl hG
    | succ k ih => exact comp (σ := σ) (τ := Nat.repeat σ k) hG hσ ih
  have swap (k i : Nat) : Nat.repeat σ k (σ i) = σ (Nat.repeat σ k i) := by
    induction k with
    | zero => rfl
    | succ k ih => exact congrArg σ ih
  exact ⟨_, power k, fun i hi => ⟨(swap k i).trans (all i hi), all i hi⟩⟩

end Symmetry

/-! ## What a symmetry does to a set of edges -/

private theorem picked_iff {F : List Nat} {i : Nat} : picked F i = true ↔ i ∈ F := by simp [picked]

end LerProof
namespace DecoderProof.Graph
open LerProof
variable {G : Graph} {m : Nat} {σ τ : Nat → Nat} {z : Choice}

/-- The chosen edges, as a list. -/
def chosen (G : Graph) (z : Choice) : List Nat := (List.range G.length).filter z

private theorem mem_chosen {i : Nat} : i ∈ G.chosen z ↔ i < G.length ∧ z i = true := by simp [chosen]

private theorem nodup_chosen : (G.chosen z).Nodup := List.nodup_range.filter z

private theorem picked_chosen (inside : ∀ i, z i = true → i < G.length) : picked (G.chosen z) = z :=
  funext fun i => by
    rw [Bool.eq_iff_iff, picked_iff, mem_chosen]; exact ⟨And.right, fun h => ⟨inside i h, h⟩⟩

private theorem length_chosen : (G.chosen z).length = G.size z := by
  rw [size, chosen]
  generalize G.length = n
  induction n with
  | zero => rfl
  | succ n ih => rw [tot, ← ih, List.range_succ, List.filter_append]; cases h : z n <;> simp [h]; omega

private theorem syndrome_picked {F : List Nat} (h : F.Nodup) : G.syndrome (picked F) = xorOver F G.detsAt :=
  (syndrome_eq ..).trans ((pick_picked _ h).trans (xorOver_eq ..).symm)

private theorem observables_picked {F : List Nat} (h : F.Nodup) : G.observables (picked F) = xorOver F G.obsAt :=
  (observables_eq ..).trans ((pick_picked _ h).trans (xorOver_eq ..).symm)

/-- The edges in `z`, moved by `σ`. -/
def moved (G : Graph) (σ : Nat → Nat) (z : Choice) : Choice := picked ((G.chosen z).map σ)

theorem moved_iff {j : Nat} : G.moved σ z j = true ↔ ∃ i < G.length, z i = true ∧ σ i = j := by
  simp [moved, picked_iff, mem_chosen, and_assoc]

end DecoderProof.Graph
namespace LerProof
open DecoderProof
open Graph
variable {G : Graph} {m : Nat} {σ τ : Nat → Nat} {z : Choice}

namespace Symmetry
variable {G : Graph} {m : Nat} {σ τ : Nat → Nat} {z : Choice} (h : Symmetry G m σ)
include h

theorem nodup_map {F : List Nat} (nodup : F.Nodup) (inside : ∀ i ∈ F, i < G.length) : (F.map σ).Nodup :=
  List.pairwise_map.2 (nodup.imp_of_mem fun hi hj ne e => ne (h.injective _ (inside _ hi) _ (inside _ hj) e))

/-- A cycle stays closed when it is moved. -/
theorem syndrome_moved (inside : ∀ i, z i = true → i < G.length) (closed : G.syndrome z = 0) :
    G.syndrome (G.moved σ z) = 0 := by
  obtain ⟨f, hf, e⟩ := h.dets
  rw [← picked_chosen inside, syndrome_picked nodup_chosen] at closed
  rw [moved, syndrome_picked (h.nodup_map nodup_chosen fun i hi => (mem_chosen.1 hi).1), xorOver_map,
    xorOver_congr fun i hi => e i (mem_chosen.1 hi).1, hf.over, closed, hf.1]

/-- If a cycle flips no observable, it flips none after it was moved. -/
private theorem observables_moved (hG : ∀ j, G.detsAt j < 2 ^ m) (inside : ∀ i, z i = true → i < G.length)
    (closed : G.syndrome z = 0) (none : G.observables z = 0) : G.observables (G.moved σ z) = 0 := by
  obtain ⟨f, hf, e⟩ := h.obs
  rw [← picked_chosen inside, syndrome_picked nodup_chosen] at closed
  rw [← picked_chosen inside, observables_picked nodup_chosen] at none
  have mark : xorOver (G.chosen z) (G.markAt m) = 0 := by
    rw [xorOver_congr (f := G.markAt m) (g := fun i => G.detsAt i ^^^ G.obsAt i <<< m) fun i _ => or_shift (hG i) _,
      xorOver_xor, (Linear.left m).over, closed, none]
    simp
  rw [moved, observables_picked (h.nodup_map nodup_chosen fun i hi => (mem_chosen.1 hi).1), xorOver_map,
    xorOver_congr fun i hi => e i (mem_chosen.1 hi).1, hf.over, mark, hf.1]

/-- Moving does not change the number of edges. -/
theorem size_moved (z : Choice) : G.size (G.moved σ z) = G.size z := by
  have nodup := h.nodup_map (nodup_chosen (z := z)) fun i hi => (mem_chosen.1 hi).1
  have same : (G.chosen (G.moved σ z)).Perm ((G.chosen z).map σ) := by
    refine (List.perm_ext_iff_of_nodup nodup_chosen nodup).2 fun j => ?_
    rw [mem_chosen, moved, picked_iff]
    refine ⟨And.right, fun hj => ⟨?_, hj⟩⟩
    obtain ⟨i, hi, rfl⟩ := List.mem_map.1 hj
    exact h.inside i (mem_chosen.1 hi).1
  rw [← length_chosen, same.length_eq, List.length_map, length_chosen]

end Symmetry

end LerProof
namespace DecoderProof.Graph
open LerProof
variable {G : Graph} {m : Nat} {σ τ : Nat → Nat} {z : Choice}
variable {G : Graph} {m : Nat} {σ τ : Nat → Nat} {z : Choice}

theorem moved_inside (h : Symmetry G m σ) (i : Nat) (hi : G.moved σ z i = true) : i < G.length := by
  obtain ⟨j, hj, _, rfl⟩ := moved_iff.1 hi
  exact h.inside j hj

private theorem moved_quiet : G.moved σ quiet = quiet :=
  funext fun i => by rw [Bool.eq_iff_iff, moved_iff]; simp [quiet]

/-- Moving there and back. -/
theorem moved_back (h : Symmetry G m σ) (back : ∀ i < G.length, τ (σ i) = i)
    (inside : ∀ i, z i = true → i < G.length) : G.moved τ (G.moved σ z) = z := funext fun i => by
  rw [Bool.eq_iff_iff, moved_iff]
  constructor
  · rintro ⟨_, _, hz, rfl⟩
    obtain ⟨j, hj, hz, rfl⟩ := moved_iff.1 hz
    rwa [back j hj]
  · exact fun hz => ⟨σ i, h.inside i (inside i hz), moved_iff.2 ⟨i, inside i hz, hz, rfl⟩, back i (inside i hz)⟩

/-- **A symmetry takes irreducible cycles to irreducible cycles.** -/
theorem Cycle.move (h : Symmetry G m σ) (hG : ∀ j, G.detsAt j < 2 ^ m) (hz : G.Cycle z) : G.Cycle (G.moved σ z) := by
  obtain ⟨τ, hτ, both⟩ := h.inverse hG
  refine ⟨moved_inside h, h.syndrome_moved hz.inside hz.closed, fun e => hz.some ?_, fun y part hy => ?_⟩
  · rw [← moved_back h (fun i hi => (both i hi).1) hz.inside, e, moved_quiet]
  · have inside (i : Nat) (hi : y i = true) := moved_inside h i (part i hi)
    rw [← moved_back hτ (fun i hi => (both i hi).2) inside]
    refine (hz.small (G.moved τ y) (fun i hi => ?_) (hτ.syndrome_moved inside hy)).imp (fun e => ?_) fun e => ?_
    · obtain ⟨_, _, hj, rfl⟩ := moved_iff.1 hi
      obtain ⟨k, hk, hz, rfl⟩ := moved_iff.1 (part _ hj)
      rwa [(both k hk).1]
    · rw [e, moved_quiet]
    · rw [e]

private theorem logical_iff : G.Logical z ↔ G.Cycle z ∧ G.observables z ≠ 0 := by
  refine ⟨fun h => ⟨⟨h.inside, h.closed, fun e => h.flips ?_, h.small⟩, h.flips⟩,
    fun ⟨h, flips⟩ => ⟨h.inside, h.closed, flips, h.small⟩⟩
  rw [e, observables_eq, pick_quiet]

/-- **A symmetry takes irreducible logical operators to irreducible logical operators.** -/
theorem Logical.move (h : Symmetry G m σ) (hG : ∀ j, G.detsAt j < 2 ^ m) (hz : G.Logical z) : G.Logical (G.moved σ z) := by
  obtain ⟨τ, hτ, both⟩ := h.inverse hG
  obtain ⟨cycle, flips⟩ := logical_iff.1 hz
  have there := cycle.move h hG
  refine logical_iff.2 ⟨there, fun none => flips ?_⟩
  rw [← moved_back h (fun i hi => (both i hi).1) hz.inside]
  exact hτ.observables_moved hG there.inside there.closed none

/-- A symmetry takes the irreducible logical operators through `x` to those through `σ x`. -/
theorem Through.move (h : Symmetry G m σ) (hG : ∀ j, G.detsAt j < 2 ^ m) {x w N : Nat} (hx : x < G.length)
    (ht : G.Through x w N) : G.Through (σ x) w N := by
  obtain ⟨τ, hτ, both⟩ := h.inverse hG
  obtain ⟨𝓛, few, ok, all⟩ := ht
  refine ⟨(𝓛.filter fun F => F.all fun i => decide (i < G.length)).map (·.map σ), ?_, fun F' hF => ?_, fun z hz hzx hw => ?_⟩
  · rw [List.length_map]; exact Nat.le_trans (List.length_filter_le _ _) few
  · obtain ⟨F, kept, rfl⟩ := List.mem_map.1 hF
    obtain ⟨old, inside⟩ := List.mem_filter.1 kept
    exact ⟨h.nodup_map (ok F old).1 (by simpa using inside), by rw [List.length_map, (ok F old).2]⟩
  · have back := moved_back hτ (fun i hi => (both i hi).2) hz.inside
    obtain ⟨F, hF, e⟩ := all (G.moved τ z) (hz.move hτ hG) (moved_iff.2 ⟨σ x, h.inside x hx, hzx, (both x hx).1⟩)
      ((hτ.size_moved z).trans hw)
    have inside (i : Nat) (hi : i ∈ F) : i < G.length := moved_inside hτ i (e ▸ picked_iff.2 hi)
    refine ⟨F.map σ, List.mem_map_of_mem (List.mem_filter.2 ⟨hF, by simpa using inside⟩), ?_⟩
    rw [← back, e]
    funext j
    rw [Bool.eq_iff_iff, moved_iff, picked_iff, List.mem_map]
    exact ⟨fun ⟨i, _, hi, e⟩ => ⟨i, picked_iff.1 hi, e⟩, fun ⟨i, hi, e⟩ => ⟨i, inside i hi, picked_iff.2 hi, e⟩⟩

end DecoderProof.Graph
namespace LerProof
open DecoderProof
open Graph
variable {G : Graph} {m : Nat} {σ τ : Nat → Nat} {z : Choice}
variable {G : Graph} {m : Nat} {σ τ : Nat → Nat} {z : Choice}

/-- A symmetry does not change the sizes of the cycles through an edge. -/
theorem Symmetry.girth {G : Graph} {m : Nat} {σ : Nat → Nat} (h : Symmetry G m σ) (hG : ∀ j, G.detsAt j < 2 ^ m) {x g : Nat}
    (hx : x < G.length) (ht : ∀ z, G.Cycle z → z x = true → g ≤ G.size z) :
    ∀ z, G.Cycle z → z (σ x) = true → g ≤ G.size z := by
  intro z hz hzx
  obtain ⟨τ, hτ, both⟩ := h.inverse hG
  rw [← hτ.size_moved z]
  exact ht _ (hz.move hτ hG) (moved_iff.2 ⟨σ x, h.inside x hx, hzx, (both x hx).1⟩)

/-! ## Counting by edges -/

end LerProof
namespace DecoderProof.Graph
open LerProof
variable {G : Graph} {m : Nat} {σ τ : Nat → Nat} {z : Choice}
variable {G : Graph} {m : Nat} {σ τ : Nat → Nat} {z : Choice}
variable {G extra : Graph} {z : Choice}

private theorem chosen_append (inside : ∀ i, z i = true → i < G.length) : (G ++ extra).chosen z = G.chosen z := by
  rw [chosen, List.length_append, List.range_add, List.filter_append]
  have none : (List.map (fun i => G.length + i) (List.range extra.length)).filter z = [] :=
    List.filter_eq_nil_iff.2 fun i hi hz => by
      obtain ⟨j, _, rfl⟩ := List.mem_map.1 hi
      have := inside _ hz; omega
  rw [none, List.append_nil]; rfl

/-- More edges do not change what the edges of `G` do. -/
private theorem masks_append (inside : ∀ i, z i = true → i < G.length) :
    (G ++ extra).syndrome z = G.syndrome z ∧ (G ++ extra).observables z = G.observables z := by
  have left (f : Edge → Nat) {i : Nat} (hi : i < G.length) : ((G ++ extra).map f).getD i 0 = (G.map f).getD i 0 := by
    simp only [List.map_append, List.getD_eq_getElem?_getD]; rw [List.getElem?_append_left (by simpa using hi)]
  have inside' (i : Nat) (hi : z i = true) : i < (G ++ extra).length := by
    have := inside i hi; rw [List.length_append]; omega
  constructor
  · rw [← picked_chosen inside', syndrome_picked nodup_chosen, chosen_append inside, ← picked_chosen inside,
      syndrome_picked nodup_chosen, picked_chosen inside]
    exact xorOver_congr fun i hi => left _ (mem_chosen.1 hi).1
  · rw [← picked_chosen inside', observables_picked nodup_chosen, chosen_append inside, ← picked_chosen inside,
      observables_picked nodup_chosen, picked_chosen inside]
    exact xorOver_congr fun i hi => left _ (mem_chosen.1 hi).1

/-- An irreducible cycle of `G` is one of each larger graph, with the same size. -/
private theorem Cycle.append (hz : G.Cycle z) : (G ++ extra).Cycle z ∧ (G ++ extra).size z = G.size z := by
  refine ⟨⟨fun i hi => ?_, (masks_append hz.inside).1.trans hz.closed, hz.some, fun y part hy =>
    hz.small y part ((masks_append fun i hi => hz.inside i (part i hi)).1.symm.trans hy)⟩, ?_⟩
  · have := hz.inside i hi; rw [List.length_append]; omega
  · rw [← length_chosen, chosen_append hz.inside, length_chosen]

/-- An irreducible logical operator of `G` is one of each larger graph, with the same size. -/
theorem Logical.append (hz : G.Logical z) : (G ++ extra).Logical z ∧ (G ++ extra).size z = G.size z := by
  have ⟨cycle, flips⟩ := logical_iff.1 hz
  exact ⟨logical_iff.2 ⟨cycle.append.1, by rwa [(masks_append hz.inside).2]⟩, cycle.append.2⟩

/-- The entries with a property, each of them once. -/
private theorem exists_distinct {α : Type} (l : List α) (p : α → Prop) :
    ∃ k : List α, k.Nodup ∧ ∀ a, a ∈ k ↔ a ∈ l ∧ p a := by
  induction l with
  | nil => exact ⟨[], .nil, by simp⟩
  | cons a l ih =>
    obtain ⟨k, nodup, mem⟩ := ih
    by_cases h : p a ∧ a ∉ k
    · refine ⟨a :: k, List.nodup_cons.2 ⟨h.2, nodup⟩, fun b => ?_⟩
      rw [List.mem_cons, List.mem_cons, mem]
      exact ⟨fun o => o.elim (fun e => ⟨.inl e, e ▸ h.1⟩) fun o => ⟨.inr o.1, o.2⟩, fun ⟨o, hb⟩ => o.imp id fun o => ⟨o, hb⟩⟩
    · refine ⟨k, nodup, fun b => ?_⟩
      rw [List.mem_cons, mem]
      refine ⟨fun o => ⟨.inr o.1, o.2⟩, fun ⟨o, hb⟩ => ⟨o.elim (fun e => ?_) id, hb⟩⟩
      subst e
      exact ((mem _).1 (Classical.byContradiction fun out => h ⟨hb, out⟩)).1

private theorem tot_add (n : Nat) (f g : Nat → Nat) : tot n (fun i => f i + g i) = tot n f + tot n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [tot, ih]; omega

private theorem tot_mul (n c : Nat) (f : Nat → Nat) : tot n (fun i => c * f i) = c * tot n f := by
  induction n with
  | zero => rfl
  | succ n ih => rw [tot, tot, ih, Nat.mul_add]

/-- Counting the pairs of a set in the list and an edge in it, in two ways. -/
private theorem count_pairs (D : List Choice) : (D.map G.size).sum = tot G.length fun x => (D.filter (· x)).length := by
  induction D with
  | nil => exact (Nat.le_zero.1 (tot_le_mul (c := 0) fun _ _ => Nat.le_refl 0)).symm
  | cons z D ih =>
    rw [List.map_cons, List.sum_cons, ih, size, ← tot_add]
    exact tot_congr fun x _ => by cases h : z x <;> simp [h]; omega

/-- **Counting by edges.**  Each logical operator with `w` edges is counted `w` times.  The graph may be a part of a larger
graph, which has more symmetries. -/
theorem atMost_of_through {w : Nat} (hw : 0 < w) {N : Nat → Nat}
    (h : ∀ x < G.length, (G ++ extra).Through x w (N x)) : G.AtMost w (tot G.length N / w) := by
  obtain ⟨𝓛, h𝓛⟩ := Classical.axiomOfChoice (r := fun x 𝓛 => x < G.length → (𝓛 : List (List Nat)).length ≤ N x ∧
    ∀ z, (G ++ extra).Logical z → z x = true → (G ++ extra).size z = w → ∃ F ∈ 𝓛, z = picked F) fun x => by
      by_cases hx : x < G.length
      · obtain ⟨𝓛, few, _, all⟩ := h x hx; exact ⟨𝓛, fun _ => ⟨few, all⟩⟩
      · exact ⟨[], fun h => absurd h hx⟩
  have through {z : Choice} (hz : G.Logical z ∧ G.size z = w) {x : Nat} (hx : z x = true) : z ∈ (𝓛 x).map picked := by
    have larger := hz.1.append (extra := extra)
    obtain ⟨F, hF, e⟩ := (h𝓛 x (hz.1.inside x hx)).2 z larger.1 hx (larger.2.trans hz.2)
    exact List.mem_map.2 ⟨F, hF, e.symm⟩
  obtain ⟨D, nodup, mem⟩ := exists_distinct ((List.range G.length).flatMap fun x => (𝓛 x).map picked)
    fun z => G.Logical z ∧ G.size z = w
  refine ⟨D.map G.chosen, ?_, fun F hF => ?_, fun z hz size => ?_⟩
  · have total : (D.map G.size).sum = D.length * w := by
      have all : ∀ z ∈ D, G.size z = w := fun z hz => ((mem z).1 hz).2.2
      clear mem nodup
      induction D with
      | nil => simp
      | cons z D ih =>
        rw [List.map_cons, List.sum_cons, ih fun y hy => all y (by simp [hy]), all z (by simp), List.length_cons,
          Nat.succ_mul, Nat.add_comm]
    rw [List.length_map, Nat.le_div_iff_mul_le hw, ← total, count_pairs]
    refine tot_mono fun x hx => Nat.le_trans ?_ (h𝓛 x hx).1
    rw [← List.length_map (f := picked)]
    refine List.Nodup.length_le_of_subset (nodup.filter _) fun z hz => ?_
    obtain ⟨hz, hzx⟩ := List.mem_filter.1 hz
    exact through ((mem z).1 hz).2 hzx
  · obtain ⟨z, hz, rfl⟩ := List.mem_map.1 hF
    exact ⟨nodup_chosen, by rw [length_chosen, ((mem z).1 hz).2.2]⟩
  · obtain ⟨x, hx⟩ := List.exists_mem_of_length_pos (l := G.chosen z) (by rw [length_chosen, size]; exact hw)
    obtain ⟨hx, hzx⟩ := mem_chosen.1 hx
    refine ⟨G.chosen z, List.mem_map_of_mem ((mem z).2 ⟨List.mem_flatMap.2 ⟨x, List.mem_range.2 hx, ?_⟩, hz, size⟩),
      (picked_chosen hz.inside).symm⟩
    exact through ⟨hz, size⟩ hzx

end DecoderProof.Graph
namespace LerProof
open DecoderProof
open Graph
variable {G : Graph} {m : Nat} {σ τ : Nat → Nat} {z : Choice}
variable {G : Graph} {m : Nat} {σ τ : Nat → Nat} {z : Choice}
variable {G extra : Graph} {z : Choice}

/-! ## Checking a table of a symmetry

The kernel goes through the graph once for each symmetry.  A symmetry is given by the images of the edges, of each single
detector and of each single observable.  These tables are functions here, so the caller can choose how they are stored.
-/

namespace Symmetry

/-- The test `p i g` holds for each edge `g` of the list, where the numbers `i` of the edges go from `lo` to `hi - 1`. -/
noncomputable def eachOk (p : Nat → Edge → Bool) (hi : Nat) (G : Graph) (lo : Nat) : Bool :=
  List.rec (fun i => Nat.beq i hi) (fun g _ rest i => if! (p i g) then rest (Nat.succ i) else false) G lo

private theorem if_eq_and (a b : Bool) : (if! a then b else false) = (a && b) := by cases a <;> rfl

private theorem eachOk_cons (p : Nat → Edge → Bool) (hi : Nat) (g : Edge) (G : Graph) (lo : Nat) :
    eachOk p hi (g :: G) lo = (p lo g && eachOk p hi G (lo + 1)) := if_eq_and ..

/-- The end of the list, where the numbers must agree. -/
theorem eachOk_nil (p : Nat → Edge → Bool) (lo : Nat) : eachOk p lo [] lo = true := Nat.beq_refl lo

/-- A graph can be checked piece by piece. -/
theorem eachOk_append {p : Nat → Edge → Bool} {P Q : Graph} {lo mid hi : Nat} (h₁ : eachOk p mid P lo = true)
    (h₂ : eachOk p hi Q mid = true) : eachOk p hi (P ++ Q) lo = true := by
  induction P generalizing lo with
  | nil => exact Nat.eq_of_beq_eq_true h₁ ▸ h₂
  | cons g P ih =>
    rw [eachOk_cons, Bool.and_eq_true] at h₁
    rw [List.cons_append, eachOk_cons, h₁.1, ih h₁.2]; rfl

private theorem eachOk_sound {p : Nat → Edge → Bool} {G : Graph} {lo hi : Nat} (h : eachOk p hi G lo = true) :
    lo + G.length = hi ∧ ∀ i (hi : i < G.length), p (lo + i) G[i] = true := by
  induction G generalizing lo with
  | nil => exact ⟨Nat.eq_of_beq_eq_true h, fun i hi => absurd hi (Nat.not_lt_zero i)⟩
  | cons g G ih =>
    rw [eachOk_cons, Bool.and_eq_true] at h
    obtain ⟨len, all⟩ := ih h.2
    refine ⟨by rw [List.length_cons]; omega, fun i hi => ?_⟩
    cases i with
    | zero => exact h.1
    | succ i => simpa [Nat.add_assoc, Nat.add_comm 1] using all i (by simpa using hi)

/-- The number of edges has been checked as well. -/
theorem length_of_each {p : Nat → Edge → Bool} {G : Graph} {n : Nat} (h : eachOk p n G 0 = true) : G.length = n :=
  (Nat.zero_add _).symm.trans (eachOk_sound h).1

/-- The entry `i` of the table `mark` is what the edge number `i` flips (`Graph.markAt`), and its detectors are below `m`. -/
noncomputable def markOk (mark : Nat → Nat) (m i : Nat) (g : Edge) : Bool :=
  Edge.rec (fun _ D L =>
    if! (Nat.beq (Nat.shiftRight (xorOver D (Nat.shiftLeft 1)) m) 0) then
      Nat.beq (mark i) (Nat.xor (xorOver D (Nat.shiftLeft 1)) (Nat.shiftLeft (xorOver L (Nat.shiftLeft 1)) m))
    else false) g

/-- The edge number `i` goes to the edge `edge i < n`, and `back` finds the way back, so no two edges go to the same place.
The detector `c` goes to the mask `det c`, which may have observables from bit `m` on, and the observable `c` goes to the
mask `obs c`.  Together, the images of everything that the edge number `i` flips are what the edge `edge i` flips. -/
noncomputable def moveOk (mark : Nat → Nat) (n m : Nat) (edge back det obs : Nat → Nat) (i : Nat) (g : Edge) : Bool :=
  Edge.rec (fun _ D L =>
    if! (Nat.beq (mark (edge i)) (Nat.xor (xorOver D det) (Nat.shiftLeft (xorOver L obs) m))) then
      if! (Nat.beq (back (edge i)) i) then Nat.ble (Nat.succ (edge i)) n else false
    else false) g

private theorem xorOver_flips (l : List Nat) : xorOver l (Nat.shiftLeft 1) = flips l := by
  induction l with
  | nil => rfl
  | cons i l ih => rw [xorOver_cons, ih, flips]; congr 1; exact Nat.one_shiftLeft i

private theorem marks_sound {mark : Nat → Nat} {m n : Nat} {G : Graph} (h : eachOk (markOk mark m) n G 0 = true) :
    ∀ i < G.length, G.detsAt i < 2 ^ m ∧ mark i = G.markAt m i := by
  intro i hi
  have test := (eachOk_sound h).2 i hi
  rw [Nat.zero_add] at test
  have test : (Nat.beq (Nat.shiftRight (xorOver G[i].D (Nat.shiftLeft 1)) m) 0 && Nat.beq (mark i)
      (Nat.xor (xorOver G[i].D (Nat.shiftLeft 1)) (Nat.shiftLeft (xorOver G[i].L (Nat.shiftLeft 1)) m))) = true :=
    (if_eq_and ..).symm.trans test
  rw [xorOver_flips, xorOver_flips, Bool.and_eq_true, Nat.beq_eq, Nat.beq_eq] at test
  have dets : G.detsAt i = flips G[i].D := by simp [detsAt, hi]; rfl
  have obs : G.obsAt i = flips G[i].L := by simp [obsAt, hi]; rfl
  have small : G.detsAt i < 2 ^ m := by
    rw [dets]
    exact (Nat.div_eq_zero_iff_lt (Nat.two_pow_pos m)).1 ((Nat.shiftRight_eq_div_pow _ _).symm.trans test.1)
  exact ⟨small, by rw [markAt, or_shift small, dets, obs]; exact test.2⟩

/-- All detectors are below `m`. -/
theorem small_of_marks {mark : Nat → Nat} {m n : Nat} {G : Graph} (h : eachOk (markOk mark m) n G 0 = true) (j : Nat) :
    G.detsAt j < 2 ^ m := by
  by_cases hj : j < G.length
  · exact (marks_sound h j hj).1
  · simp [detsAt, List.getD_eq_getElem?_getD, List.getElem?_eq_none (Nat.le_of_not_lt hj), Nat.two_pow_pos]

/-- The syndrome of a list of edges can be read from the table. -/
theorem syndrome_of_marks {mark : Nat → Nat} {m n : Nat} {G : Graph} (h : eachOk (markOk mark m) n G 0 = true)
    {F : List Nat} (nodup : F.Nodup) (inside : ∀ i ∈ F, i < G.length) :
    G.syndrome (picked F) = xorOver F mark % 2 ^ m := by
  rw [syndrome_picked nodup, ← (Linear.mod m).over]
  refine xorOver_congr fun i hi => ?_
  obtain ⟨small, e⟩ := marks_sound h i (inside i hi)
  rw [e]; exact (mark_parts small _).1.symm

/-- The observables of a list of edges can be read from the table. -/
theorem observables_of_marks {mark : Nat → Nat} {m n : Nat} {G : Graph} (h : eachOk (markOk mark m) n G 0 = true)
    {F : List Nat} (nodup : F.Nodup) (inside : ∀ i ∈ F, i < G.length) :
    G.observables (picked F) = xorOver F mark >>> m := by
  rw [observables_picked nodup, ← (Linear.right m).over]
  refine xorOver_congr fun i hi => ?_
  obtain ⟨small, e⟩ := marks_sound h i (inside i hi)
  rw [e]; exact (mark_parts small _).2.symm

/-- The linear map that takes each single bit `c < M` to `g c`. -/
private def extend (M : Nat) (g : Nat → Nat) (x : Nat) : Nat := pick ((List.range M).map g) x.testBit

private theorem extend_linear (M : Nat) (g : Nat → Nat) : Linear (extend M g) := ⟨pick_bits_zero _, pick_bits_xor _⟩

private theorem extend_flips {M : Nat} (g : Nat → Nat) {l : List Nat} (h : ∀ c ∈ l, c < M) :
    extend M g (flips l) = xorOver l g := by
  induction l with
  | nil => exact (extend_linear M g).1
  | cons c l ih =>
    have one : (2 ^ c).testBit = only c := funext fun j => by rw [Nat.testBit_two_pow]; simp [only, eq_comm]
    rw [flips, (extend_linear M g).2, ih fun i hi => h i (by simp [hi]), xorOver_cons, extend, one, pick_only]
    simp [List.getD_eq_getElem?_getD, h c (by simp)]

/-- All numbers in the graph are below some limit. -/
private theorem exists_limit (G : Graph) : ∃ M, ∀ g ∈ G, (∀ c ∈ g.D, c < M) ∧ ∀ c ∈ g.L, c < M := by
  have one (l : List Nat) : ∃ M, ∀ c ∈ l, c < M := by
    induction l with
    | nil => exact ⟨0, by simp⟩
    | cons c l ih =>
      obtain ⟨M, h⟩ := ih
      exact ⟨c + 1 + M, fun i hi => (List.mem_cons.1 hi).elim (by omega) fun hi => by have := h i hi; omega⟩
  obtain ⟨M, h⟩ := one (G.flatMap fun g => g.D ++ g.L)
  exact ⟨M, fun g hg => ⟨fun c hc => h c (List.mem_flatMap.2 ⟨g, hg, by simp [hc]⟩),
    fun c hc => h c (List.mem_flatMap.2 ⟨g, hg, by simp [hc]⟩)⟩⟩

/-- **A table that passes the checks is a symmetry.** -/
theorem of_moves {G : Graph} {m n : Nat} {mark edge back det obs : Nat → Nat} (marks : eachOk (markOk mark m) n G 0 = true)
    (moves : eachOk (moveOk mark n m edge back det obs) n G 0 = true) : Symmetry G m edge := by
  obtain ⟨M, limit⟩ := exists_limit G
  have marks' := marks_sound marks
  have move (i : Nat) (hi : i < G.length) : edge i < G.length ∧ back (edge i) = i ∧
      G.markAt m (edge i) = extend M det (G.detsAt i) ^^^ extend M obs (G.obsAt i) <<< m := by
    have test := (eachOk_sound moves).2 i hi
    rw [Nat.zero_add] at test
    have test : (Nat.beq (mark (edge i)) (Nat.xor (xorOver G[i].D det) (Nat.shiftLeft (xorOver G[i].L obs) m))
        && (Nat.beq (back (edge i)) i && Nat.ble (Nat.succ (edge i)) n)) = true := by
      rw [← if_eq_and, ← if_eq_and]; exact test
    rw [Bool.and_eq_true, Bool.and_eq_true, Nat.beq_eq, Nat.beq_eq, Nat.ble_eq, ← length_of_each marks] at test
    have small := limit _ (List.getElem_mem hi)
    have dets : G.detsAt i = flips G[i].D := by simp [detsAt, hi]; rfl
    have obs' : G.obsAt i = flips G[i].L := by simp [obsAt, hi]; rfl
    refine ⟨test.2.2, test.2.1, ?_⟩
    rw [← (marks' _ test.2.2).2, dets, obs', extend_flips _ small.1, extend_flips _ small.2]
    exact test.1
  refine ⟨fun i hi => (move i hi).1, fun i hi j hj e => by rw [← (move i hi).2.1, e, (move j hj).2.1],
    ⟨_, (Linear.mod m).comp (extend_linear M det), fun i hi => ?_⟩,
    ⟨_, ((Linear.right m).comp ((extend_linear M det).comp (.mod m))).xor ((extend_linear M obs).comp (.right m)),
      fun i hi => ?_⟩⟩
  · obtain ⟨inside, _, e⟩ := move i hi
    rw [← (mark_parts (marks' _ inside).1 (G.obsAt (edge i))).1]
    show G.markAt m (edge i) % 2 ^ m = _
    rw [e, Nat.xor_mod_two_pow, Nat.shiftLeft_eq, Nat.mul_mod_left, Nat.xor_zero]
  · obtain ⟨inside, _, e⟩ := move i hi
    obtain ⟨low, high⟩ := mark_parts (marks' i hi).1 (G.obsAt i)
    rw [← (mark_parts (marks' _ inside).1 (G.obsAt (edge i))).2]
    show G.markAt m (edge i) >>> m = _
    rw [e, Nat.shiftRight_xor_distrib, Nat.shiftLeft_shiftRight, markAt, low, high]

/-! ### Tables

A table with short entries is stored as one number.  The marks are long, so they are stored in a search tree.
-/

/-- Entry `i` of a table that is stored as one number, with 16 bits for each entry.  The table for the observables can have
this form if there are at most 16 of them. -/
def entry (T i : Nat) : Nat := Nat.land (Nat.shiftRight T (Nat.mul 16 i)) 65535

/-- The image of the detector `c`: one detector, from the table `D`, and observables, from the table `L`. -/
def image (D L m c : Nat) : Nat := Nat.xor (Nat.shiftLeft 1 (entry D c)) (Nat.shiftLeft (entry L c) m)

/-- A table as a search tree, whose entries are all at the leaves. -/
inductive Index where
  | one (a : Nat)
  | node (k : Nat) (below above : Index)

/-- Entry `i` of a table.  At each node, the entries before the number `k` are on the left side. -/
noncomputable def Index.get (t : Index) : Nat → Nat :=
  Index.rec (fun a _ => a) (fun k _ _ below above i => if! (Nat.ble k i) then above i else below i) t

end Symmetry

/-! ## Orbits

A search from one edge says something about each edge to which a symmetry takes it.  The kernel walks from a start edge along
the symmetries and collects the edges on its way in a mask.  Together, the masks must have all edges.
-/

namespace Orbits

/-- A walk with `n` stops: `x`, `σ x`, `σ (σ x)` and so on.  It collects the edges in the masks `next i` of all stops `i`. -/
noncomputable def walk (σ : Nat → Nat) (n : Nat) (next : Nat → Nat) : Nat → Nat :=
  Nat.rec (fun _ => 0) (fun _ go x => force x fun x => Nat.lor (next x) (go (σ x))) n

/-- Each edge in the mask `f x` is the image of the edge `x` under some symmetry. -/
def Images (G : Graph) (m : Nat) (f : Nat → Nat) : Prop :=
  ∀ x < G.length, ∀ y, (f x).testBit y = true → ∃ τ, Symmetry G m τ ∧ τ x = y

section
variable {G : Graph} {m : Nat} (hG : ∀ j, G.detsAt j < 2 ^ m)
include hG

/-- A walk that stays at `x`. -/
theorem Images.here : Images G m (Nat.shiftLeft 1) := fun x _ y h => by
  rw [show Nat.shiftLeft 1 x = 2 ^ x from Nat.one_shiftLeft x, Nat.testBit_two_pow, decide_eq_true_eq] at h
  exact ⟨id, .refl hG, h⟩

/-- A walk along one more symmetry, that goes on as before from each stop. -/
theorem Images.along {σ next : Nat → Nat} (hσ : Symmetry G m σ) (h : Images G m next) (n : Nat) :
    Images G m (walk σ n next) := by
  induction n with
  | zero => exact fun x _ y hy => absurd (show Nat.testBit 0 y = true from hy) (by simp)
  | succ n ih =>
    intro x hx y hy
    have e : walk σ (n + 1) next x = next x ||| walk σ n next (σ x) :=
      force_eq x fun x => Nat.lor (next x) (walk σ n next (σ x))
    rw [e, Nat.testBit_or, Bool.or_eq_true] at hy
    refine hy.elim (h x hx y) fun hy => ?_
    obtain ⟨τ, hτ, e⟩ := ih (σ x) (hσ.inside x hx) y hy
    exact ⟨_, hτ.comp hG hσ, e⟩

end

/-- The number of bits of `T` that are set, for `T < 2 ^ 2 ^ e`.  Each bit gets a lane of its own, and all lanes are added.
-/
def bitCount (e T : Nat) : Nat := Vec.total (Nat.add e 2) (Vec.widen (Nat.add e 2) e T)

private theorem bitCount_eq {e T : Nat} (h : T < 2 ^ 2 ^ e) : bitCount e T = tot (2 ^ e) fun i => (T.testBit i).toNat := by
  obtain ⟨small, bits⟩ := Vec.lane_widen (k := e + 2) (by omega) h
  have sum : tot (2 ^ e) (lane (e + 2) (Vec.widen (e + 2) e T)) = tot (2 ^ e) fun i => (T.testBit i).toNat :=
    tot_congr fun x hx => by rw [bits x hx]; cases T.testBit x <;> rfl
  refine (Vec.total_eq small ?_).trans sum
  rw [sum]
  have := tot_le_mul (m := 2 ^ e) (c := 1) fun i _ => Bool.toNat_le (T.testBit i)
  have : 2 ^ (e + 2) = 2 ^ e * 4 := by rw [Nat.pow_add]
  have := Nat.two_pow_pos e
  omega

/-- An edge where a search starts.
* `reach`: the edges that are images of this edge, as a mask;
* `count`: how many of them belong to the graph itself, and not to the extra edges;
* `value`: the result of the search.  It is not used here. -/
structure Start where
  edge : Nat
  reach : Nat
  count : Nat
  value : Nat

/-- What must be true for a start edge, if the first `N` edges are those that count. -/
structure Start.Right (G : Graph) (m N : Nat) (s : Start) : Prop where
  inside : s.edge < G.length
  images : ∀ y, s.reach.testBit y = true → ∃ τ, Symmetry G m τ ∧ τ s.edge = y
  count : (tot N fun y => (s.reach.testBit y).toNat) ≤ s.count

/-- The function `f` finds the edges in `reach`.  The graph has `n` edges, and the first `N ≤ 2 ^ e` of them count. -/
noncomputable def startOk (f : Nat → Nat) (n N e : Nat) (s : Start) : Bool :=
  Start.rec (fun edge reach count _ =>
    if! (Nat.beq (f edge) reach) then
      if! (Nat.ble (Nat.succ edge) n) then
        if! (Nat.ble N (Nat.pow 2 e)) then Nat.ble (bitCount e (Nat.land reach (Nat.sub (Nat.pow 2 N) 1))) count
        else false
      else false
    else false) s

/-- A start edge that passes the check is right. -/
theorem Start.right_of_ok {G : Graph} {m n N e : Nat} {f : Nat → Nat} {s : Start} (len : G.length = n) (hf : Images G m f)
    (h : startOk f n N e s = true) : s.Right G m N := by
  have test : (Nat.beq (f s.edge) s.reach && (Nat.ble (Nat.succ s.edge) n && (Nat.ble N (Nat.pow 2 e)
      && Nat.ble (bitCount e (Nat.land s.reach (Nat.sub (Nat.pow 2 N) 1))) s.count))) = true := by
    rw [← Symmetry.if_eq_and, ← Symmetry.if_eq_and, ← Symmetry.if_eq_and]; exact h
  simp only [Bool.and_eq_true, Nat.beq_eq, Nat.ble_eq, ← len] at test
  obtain ⟨reach, inside, few, count⟩ := test
  refine ⟨inside, fun y hy => hf _ inside y (reach ▸ hy), Nat.le_trans ?_ count⟩
  have cut : Nat.land s.reach (Nat.sub (Nat.pow 2 N) 1) = s.reach % 2 ^ N := Nat.and_two_pow_sub_one_eq_mod _ _
  rw [cut, bitCount_eq (Nat.lt_of_lt_of_le (Nat.mod_lt _ (Nat.two_pow_pos N)) (Nat.pow_le_pow_right Nat.two_pos few))]
  have more (a b : Nat) (f : Nat → Nat) : tot a f ≤ tot (a + b) f := by
    induction b with
    | zero => exact Nat.le_refl _
    | succ b ih => rw [← Nat.add_assoc, tot]; omega
  obtain ⟨b, hb⟩ := Nat.exists_eq_add_of_le few
  rw [show 2 ^ e = N + b from hb]
  refine Nat.le_trans (Nat.le_of_eq (tot_congr fun y hy => ?_)) (more N b _)
  rw [Nat.testBit_mod_two_pow, decide_eq_true hy, Bool.true_and]

/-- Together, the start edges reach all `n` edges. -/
noncomputable def coverOk (n : Nat) (starts : List Start) : Bool :=
  Nat.beq (List.rec 0 (fun s _ all => Nat.lor (Start.reach s) all) starts) (Nat.sub (Nat.pow 2 n) 1)

/-- If at most `f s w` logical operators with `w` edges contain the start edge `s`, then there are at most so many of them in
all.  The sum counts each of them once for each of its edges. -/
noncomputable def count (f : Start → Nat → Nat) (starts : List Start) (w : Nat) : Nat :=
  Nat.div (List.rec 0 (fun s _ sum => Nat.add (Nat.mul (Start.count s) (f s w)) sum) starts) w

end Orbits

/-- **An orbit certificate** for a graph `G` that is a part of a graph `G ++ extra` with more symmetries.  There are `m`
detectors.  Each edge of the larger graph is the image of a start edge, and at most `s.count` edges of `G` are images of the
start edge `s`. -/
structure Orbits (G extra : Graph) (m : Nat) (starts : List Orbits.Start) : Prop where
  small : ∀ j, (G ++ extra).detsAt j < 2 ^ m
  right : ∀ s ∈ starts, s.Right (G ++ extra) m G.length
  cover : ∀ y < (G ++ extra).length, ∃ s ∈ starts, s.reach.testBit y = true

namespace Orbits
variable {G extra : Graph} {m n N : Nat} {starts : List Start}

/-- Start edges that are right and reach all edges are an orbit certificate. -/
theorem of_ok (small : ∀ j, (G ++ extra).detsAt j < 2 ^ m) (all : (G ++ extra).length = n) (len : G.length = N)
    (right : ∀ s ∈ starts, s.Right (G ++ extra) m N) (h : coverOk n starts = true) : Orbits G extra m starts := by
  refine ⟨small, len ▸ right, fun y hy => ?_⟩
  have hy : Nat.testBit (List.rec 0 (fun s _ all => Nat.lor (Start.reach s) all) starts) y = true := by
    rw [show List.rec 0 (fun s _ all => Nat.lor (Start.reach s) all) starts = 2 ^ n - 1 from Nat.eq_of_beq_eq_true h,
      Nat.testBit_two_pow_sub_one, ← all]
    exact decide_eq_true hy
  clear h right
  induction starts with
  | nil => simp at hy
  | cons s starts ih =>
    rcases Bool.or_eq_true_iff.1 ((Nat.testBit_or ..).symm.trans hy) with hy | hy
    · exact ⟨s, by simp, hy⟩
    · obtain ⟨t, ht, hy⟩ := ih hy
      exact ⟨t, by simp [ht], hy⟩

/-- **The smallest cycles.**  If all cycles through the start edges have at least `g` edges, then all cycles have. -/
theorem girth (h : Orbits G extra m starts) {g : Nat}
    (all : ∀ s ∈ starts, ∀ z, (G ++ extra).Cycle z → z s.edge = true → g ≤ (G ++ extra).size z) :
    ∀ z, (G ++ extra).Cycle z → g ≤ (G ++ extra).size z := by
  intro z hz
  obtain ⟨y, hy⟩ : ∃ y, z y = true := Classical.byContradiction fun none =>
    hz.some (funext fun y => Bool.eq_false_iff.2 fun hy => none ⟨y, hy⟩)
  obtain ⟨s, hs, reach⟩ := h.cover y (hz.inside y hy)
  obtain ⟨τ, hτ, e⟩ := (h.right s hs).images y reach
  exact hτ.girth h.small (h.right s hs).inside (all s hs) z hz (e ▸ hy)

/-- Each edge gets the bounds of all start edges that reach it. -/
private theorem exists_bound (f : Start → Nat) (few : ∀ s ∈ starts, (tot N fun y => (s.reach.testBit y).toNat) ≤ s.count) :
    ∃ bound : Nat → Nat, (∀ s ∈ starts, ∀ y, s.reach.testBit y = true → f s ≤ bound y) ∧
      tot N bound ≤ List.rec 0 (fun s _ sum => Nat.add (Nat.mul (Start.count s) (f s)) sum) starts := by
  induction starts with
  | nil => exact ⟨fun _ => 0, by simp, tot_le_mul (c := 0) fun _ _ => Nat.le_refl 0⟩
  | cons s starts ih =>
    obtain ⟨bound, le, sum⟩ := ih fun t ht => few t (by simp [ht])
    refine ⟨fun y => f s * (s.reach.testBit y).toNat + bound y, fun t ht y hy => ?_, ?_⟩
    · rcases List.mem_cons.1 ht with rfl | ht
      · simp [hy]
      · exact Nat.le_trans (le t ht y hy) (Nat.le_add_left _ _)
    · rw [tot_add, tot_mul, Nat.mul_comm (f s)]
      exact Nat.add_le_add (Nat.mul_le_mul_right (f s) (few s (by simp))) sum

/-- **The numbers of logical operators** follow from the numbers of those through the start edges, in the larger graph. -/
theorem atMost (h : Orbits G extra m starts) {f : Start → Nat → Nat} {w : Nat}
    (all : ∀ s ∈ starts, (G ++ extra).Through s.edge w (f s w)) : G.AtMost w (count f starts w) := by
  rcases Nat.eq_zero_or_pos w with rfl | hw
  · refine ⟨[], Nat.zero_le _, by simp, fun z hz size => ?_⟩
    rw [← length_chosen, List.length_eq_zero_iff] at size
    exact absurd ((picked_chosen hz.inside).symm.trans (by rw [size]; rfl)) (logical_iff.1 hz).1.some
  · obtain ⟨bound, le, sum⟩ := exists_bound (fun s => f s w) fun s hs => (h.right s hs).count
    have through (y : Nat) (hy : y < G.length) : (G ++ extra).Through y w (bound y) := by
      obtain ⟨s, hs, reach⟩ := h.cover y (by rw [List.length_append]; omega)
      obtain ⟨τ, hτ, rfl⟩ := (h.right s hs).images y reach
      obtain ⟨𝓛, few, rest⟩ := (all s hs).move hτ h.small (h.right s hs).inside
      exact ⟨𝓛, Nat.le_trans few (le s hs _ reach), rest⟩
    obtain ⟨𝓛, few, rest⟩ := atMost_of_through hw through
    exact ⟨𝓛, Nat.le_trans few (Nat.div_le_div_right sum), rest⟩

end Orbits

end LerProof
