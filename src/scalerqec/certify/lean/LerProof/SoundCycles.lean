import LerProof.ForestState
import LerProof.Sums
/-!
# What a search says about the numbers of cycles

This file is about sets of edges, not about the program that searches.  It answers three questions.

* **How is a search put together?**  The used edges are a cycle (`Explored.closed`), or no cycle within the size can be
  reached (`stop`), or no cycle at all (`none`), or the search tries an edge, and each cycle contains it or not (`split`).
* **When may it stop?**  A cycle that contains the used edges repairs all detectors that they violate.  So it has a new edge
  at each of these detectors (`exists_free`), and its new edges together must have all of them (`coverage`).  If this rules
  out all edges at a detector, then the search may stop after each of them (`rejected`).
* **What has it proved?**  Few cycles with `w` edges contain a given set (`extensions`).  So the cycles that were found, and
  the states where the search stopped, bound the number of irreducible logical operators with `w` edges (`Explored.logical`).
  If no small cycle was found, there is none (`Explored.girth`).

The reason for `extensions`: let the cycles have `r` more edges than the given set `U`.  Two of them differ by at most `2 r`
edges, and the difference contains a cycle.  So there is only one if each cycle has more than `2 r` edges
(`Closes.one`).  For larger `r`, take a detector that `U` violates.  `U` has an edge there, and each of the cycles has
another one, for which there are at most `d` candidates.  If this edge is added to `U`, then `r` decreases by one.  This
goes on until `r` is so small that a better number is known.
-/
namespace LerProof
open DecoderProof

/-! ## Sums and sizes -/

/-- The set that a list gives has the members of the list. -/
private theorem picked_iff {F : List Nat} {i : Nat} : picked F i = true ↔ i ∈ F := List.contains_iff_mem

end LerProof
namespace DecoderProof.Graph
open LerProof
variable {G : Graph}

/-- Two sets together have the edges in which they differ, and twice those that they share. -/
theorem size_xor (G : Graph) (x y : Choice) :
    G.size (fun i => x i ^^ y i) + 2 * G.size (fun i => x i && y i) = G.size x + G.size y := by
  simp only [size]
  induction G.length with
  | zero => rfl
  | succ m ih => simp only [tot]; cases x m <;> cases y m <;> simp <;> omega

/-- The size of a set without a part of it. -/
theorem size_without (G : Graph) {x y : Choice} (part : ∀ i, y i = true → x i = true) :
    G.size (fun i => x i ^^ y i) + G.size y = G.size x := by
  have := size_xor G x y
  rw [show (fun i => x i && y i) = y from funext fun i => by have := part i; cases hy : y i <;> simp_all] at this
  omega

/-- A list without repetitions gives a set of the same size. -/
theorem size_picked {F : List Nat} (nodup : F.Nodup) (inside : ∀ i ∈ F, i < G.length) :
    G.size (picked F) = F.length := by
  rw [size, tot_count]
  refine ((List.perm_ext_iff_of_nodup (List.nodup_range.sublist List.filter_sublist) nodup).2 fun i => ?_).length_eq
  simpa [picked_iff] using inside i

/-- Each set of edges is given by a list. -/
theorem exists_picked {x : Choice} (inside : ∀ i, x i = true → i < G.length) :
    ∃ F : List Nat, F.Nodup ∧ F.length = G.size x ∧ x = picked F :=
  ⟨(List.range G.length).filter x, List.nodup_range.sublist List.filter_sublist, (tot_count ..).symm, funext fun i => by
    rw [Bool.eq_iff_iff, picked_iff]; simpa using inside i⟩

/-- Different sets differ by at least one edge. -/
private theorem size_differ {x y : Choice} (hx : ∀ i, x i = true → i < G.length) (hy : ∀ i, y i = true → i < G.length)
    (ne : x ≠ y) : 0 < G.size fun i => x i ^^ y i := by
  refine Nat.pos_of_ne_zero fun none => ne (funext fun i => ?_)
  rw [size, tot_count, List.length_eq_zero_iff, List.filter_eq_nil_iff] at none
  have := hx i; have := hy i; have := none i
  cases a : x i <;> cases b : y i <;> simp_all

/-- A set that flips a detector has an edge there. -/
private theorem exists_edge {x : Choice} {c : Nat} (h : (G.syndrome x).testBit c = true) :
    ∃ j < G.length, x j = true ∧ (G.detsAt j).testBit c = true := by
  rw [syndrome_eq] at h
  obtain ⟨j, hj, hx, hc⟩ := exists_of_pick h
  exact ⟨j, by simpa using hj, hx, hc⟩

/-! ## Cycles -/

/-- An irreducible logical operator is an irreducible cycle. -/
theorem Logical.cycle {z : Choice} (h : G.Logical z) : G.Cycle z :=
  ⟨h.inside, h.closed, fun e => h.flips (by rw [e, observables_eq, pick_quiet]), h.small⟩

/-- A set of edges that is not empty and flips no detector contains an irreducible cycle. -/
theorem exists_cycle {x : Choice} (inside : ∀ i, x i = true → i < G.length) (closed : G.syndrome x = 0)
    (some : x ≠ quiet) : ∃ z, G.Cycle z ∧ ∀ i, z i = true → x i = true := by
  by_cases small : ∀ y : Choice, (∀ i, y i = true → x i = true) → G.syndrome y = 0 → y = quiet ∨ y = x
  · exact ⟨x, ⟨inside, closed, some, small⟩, fun _ h => h⟩
  simp only [Classical.not_forall, not_or] at small
  obtain ⟨y, part, hy, some, proper⟩ := small
  have : G.size y < G.size x := by
    have := size_differ inside (fun i h => inside i (part i h)) (Ne.symm proper)
    have := size_without G part
    omega
  obtain ⟨z, hz, inner⟩ := exists_cycle (fun i h => inside i (part i h)) hy some
  exact ⟨z, hz, fun i h => part i (inner i h)⟩
termination_by G.size x

namespace Cycle
variable {z : Choice} (hz : G.Cycle z)
include hz

/-- If a list gives a cycle, it has the length of the cycle. -/
private theorem size_eq {F : List Nat} (nodup : F.Nodup) (e : z = picked F) : G.size z = F.length := by
  subst e; exact size_picked nodup fun i hi => hz.inside i (picked_iff.2 hi)

/-- An irreducible cycle that contains another cycle `U` is equal to `U`. -/
private theorem eq_picked {U : List Nat} (hU : U ≠ []) (sub : ∀ i ∈ U, z i = true) (closed : G.syndrome (picked U) = 0) :
    z = picked U := by
  rcases hz.small (picked U) (fun i hi => sub i (picked_iff.1 hi)) closed with e | e
  · obtain ⟨i, hi⟩ := List.exists_mem_of_ne_nil U hU
    exact absurd (congrFun e i) (by simp [picked_iff.2 hi, quiet])
  · exact e.symm

/-- Different cycles differ by at least as many edges as the smallest cycle has. -/
private theorem differ {z' : Choice} (hz' : G.Cycle z') (ne : z ≠ z') {g : Nat} (girth : ∀ z, G.Cycle z → g ≤ G.size z) :
    g ≤ G.size fun i => z i ^^ z' i := by
  obtain ⟨y, hy, part⟩ := exists_cycle (G := G) (x := fun i => z i ^^ z' i)
    (fun i h => by
      cases a : z i
      · exact hz'.inside i (by simpa [a] using h)
      · exact hz.inside i a)
    (by rw [syndrome_xor, hz.closed, hz'.closed, Nat.xor_self])
    fun e => ne (funext fun i => by simpa [quiet] using congrFun e i)
  have := girth y hy
  have := size_without G part
  omega

end Cycle
end DecoderProof.Graph
namespace LerProof
open DecoderProof
variable {G : Graph}

open Graph

/-! ## Searches -/

namespace Explored
variable {G : Graph} {W : Nat} {s : State}

set_option linter.unusedVariables false in
/-- The used edges form a cycle: nothing else is found from here. -/
theorem closed (hs : s.used ≠ []) (nodup : s.used.Nodup) (inside : ∀ i ∈ s.used, i < G.length) (len : s.used.length ≤ W)
    (h : G.syndrome (picked s.used) = 0) : Explored G W s [s.used] [] where
  found_ok F hF := by rw [List.mem_singleton.1 hF]; exact ⟨nodup, len⟩
  stops_ok := by simp
  all z hz allowed := .inl ⟨s.used, by simp, hz.eq_picked hs allowed.1 h⟩

/-- No cycle within the size `W` can be reached: the search stops. -/
theorem stop (hs : s.used ≠ []) (nodup : s.used.Nodup) (len : s.used.length ≤ W)
    (h : ∀ z, G.Cycle z → s.Allows z → W < G.size z) : Explored G W s [] [s] where
  found_ok := by simp
  stops_ok t ht := by rw [List.mem_singleton.1 ht]; exact ⟨hs, nodup, len⟩
  all z hz allowed := .inr ⟨h z hz allowed, s, by simp, allowed⟩

/-- No cycle can be reached at all. -/
theorem none (h : ∀ z, G.Cycle z → ¬ s.Allows z) : Explored G W s [] [] where
  found_ok := by simp
  stops_ok := by simp
  all z hz allowed := absurd allowed (h z hz)

/-- Each cycle contains the free edge `j` or not. -/
theorem split {j : Nat} {f₁ f₂ : List (List Nat)} {t₁ t₂ : List State}
    (h₁ : Explored G W ⟨j :: s.used, fun i => s.free i && decide (i ≠ j)⟩ f₁ t₁)
    (h₂ : Explored G W ⟨s.used, fun i => s.free i && decide (i ≠ j)⟩ f₂ t₂) :
    Explored G W s (f₁ ++ f₂) (t₁ ++ t₂) where
  found_ok F hF := (List.mem_append.1 hF).elim (h₁.found_ok F) (h₂.found_ok F)
  stops_ok t ht := (List.mem_append.1 ht).elim (h₁.stops_ok t) (h₂.stops_ok t)
  all z hz allowed := by
    obtain ⟨used, free⟩ := allowed
    cases hj : z j
    · have others (i : Nat) (hi : z i = true) : i ∈ s.used ∨ (s.free i && decide (i ≠ j)) = true := by
        have : i ≠ j := fun e => by simp [e, hj] at hi
        simpa [this] using free i hi
      exact (h₂.all z hz ⟨used, others⟩).imp (fun ⟨F, hF, e⟩ => ⟨F, List.mem_append_right _ hF, e⟩)
        fun ⟨large, t, ht, a⟩ => ⟨large, t, List.mem_append_right _ ht, a⟩
    · have others (i : Nat) (hi : z i = true) : i ∈ j :: s.used ∨ (s.free i && decide (i ≠ j)) = true := by
        by_cases e : i = j
        · simp [e]
        · simpa [e] using free i hi
      exact (h₁.all z hz ⟨List.forall_mem_cons.2 ⟨hj, used⟩, others⟩).imp
        (fun ⟨F, hF, e⟩ => ⟨F, List.mem_append_left _ hF, e⟩)
        fun ⟨large, t, ht, a⟩ => ⟨large, t, List.mem_append_left _ ht, a⟩

/-- **Many edges are rejected at once.**  No cycle within the size `W` can be reached, and each cycle that can be reached at
all contains one of the free edges in the list `L`.  So the search may stop after each of these edges. -/
theorem rejected {L : List Nat} (hL : L.Nodup) (nodup : s.used.Nodup) (len : s.used.length + 1 ≤ W)
    (free : ∀ j ∈ L, s.free j = true ∧ j ∉ s.used) (far : ∀ z, G.Cycle z → s.Allows z → W < G.size z)
    (some : ∀ z, G.Cycle z → s.Allows z → ∃ j ∈ L, z j = true) :
    ∃ stops : List State, stops.length = L.length ∧ (∀ t ∈ stops, t.used.length = s.used.length + 1) ∧
      Explored G W s [] stops := by
  induction L generalizing s with
  | nil => exact ⟨[], rfl, by simp, .none fun z hz allowed => by obtain ⟨j, hj, _⟩ := some z hz allowed; cases hj⟩
  | cons j L ih =>
    obtain ⟨out, hL⟩ := List.nodup_cons.1 hL
    obtain ⟨⟨hj, new⟩, others⟩ := List.forall_mem_cons.1 free
    have weaker {U : List Nat} {z : Choice} (sub : ∀ i ∈ s.used, i ∈ U)
        (h : State.Allows ⟨U, fun i => s.free i && decide (i ≠ j)⟩ z) (hU : ∀ i ∈ U, i ∈ s.used ∨ i = j) : s.Allows z :=
      ⟨fun i hi => h.1 i (sub i hi), fun i hi => (h.2 i hi).elim
        (fun mem => (hU i mem).imp id fun e : i = j => by rw [e, hj]) fun f => .inr (Bool.and_eq_true_iff.1 f).1⟩
    obtain ⟨stops, count, sizes, ex⟩ := ih (s := ⟨s.used, fun i => s.free i && decide (i ≠ j)⟩) hL nodup len
      (fun i hi => ⟨by simpa [(others i hi).1] using fun e : i = j => out (e ▸ hi), (others i hi).2⟩)
      (fun z hz h => far z hz (weaker (fun _ h => h) h fun _ h => .inl h)) fun z hz h => by
        obtain ⟨i, mem, hi⟩ := some z hz (weaker (fun _ h => h) h fun _ h => .inl h)
        rcases List.mem_cons.1 mem with rfl | mem
        · exact absurd (h.2 i hi) (by simp [new])
        · exact ⟨i, mem, hi⟩
    refine ⟨[⟨j :: s.used, fun i => s.free i && decide (i ≠ j)⟩] ++ stops, by simp [count], ?_,
      .split (f₁ := []) (.stop (by simp) (List.nodup_cons.2 ⟨new, nodup⟩) (by simpa using len) fun z hz h => far z hz
        (weaker (fun i hi => List.mem_cons_of_mem j hi) h fun i hi => (List.mem_cons.1 hi).symm)) ex⟩
    simpa using sizes

end Explored

/-! ## The new edges of a cycle -/

/-- The new edges of `z`: those that are not in `U`, if `z` contains `U`. -/
private def beyond (z : Choice) (U : List Nat) : Choice := fun i => z i ^^ picked U i

/-- The new edges of a cycle flip exactly the detectors that `U` violates. -/
private theorem syndrome_beyond {G : Graph} {z : Choice} (hz : G.Cycle z) (U : List Nat) :
    G.syndrome (beyond z U) = G.syndrome (picked U) := by
  unfold beyond; rw [syndrome_xor, hz.closed, Nat.zero_xor]

section
variable {G : Graph} {z : Choice} {U : List Nat} (sub : ∀ i ∈ U, z i = true)
include sub

/-- An edge is new if `z` has it and `U` does not. -/
private theorem beyond_iff (i : Nat) : beyond z U i = true ↔ z i = true ∧ i ∉ U := by
  have := sub i
  rw [← picked_iff] at this ⊢
  rw [beyond]
  cases hz : z i <;> cases hU : picked U i <;> simp [hz, hU] at this ⊢

/-- `z` has the edges of `U` and the new ones. -/
private theorem size_beyond (nodup : U.Nodup) (inside : ∀ i ∈ U, i < G.length) :
    G.size (beyond z U) + U.length = G.size z := by
  rw [← size_picked nodup inside]; exact size_without G fun i hi => sub i (picked_iff.1 hi)

/-- A cycle that contains `U` has a new edge at each detector that `U` violates. -/
private theorem exists_beyond (hz : G.Cycle z) {c : Nat} (hc : (G.syndrome (picked U)).testBit c = true) :
    ∃ j < G.length, z j = true ∧ j ∉ U ∧ (G.detsAt j).testBit c = true := by
  rw [← syndrome_beyond hz] at hc
  obtain ⟨j, hj, new, at_c⟩ := exists_edge hc
  exact ⟨j, hj, ((beyond_iff sub j).1 new).1, ((beyond_iff sub j).1 new).2, at_c⟩

end

/-- The number of the first `m` bits of `x` that are set. -/
def ones (m x : Nat) : Nat := tot m fun i => (x.testBit i).toNat

/-- Zero has no bits. -/
private theorem ones_zero (m : Nat) : ones m 0 = 0 := by
  induction m with
  | zero => rfl
  | succ m ih => simpa [ones, tot] using ih

/-- Each bit of an XOR comes from one of the two numbers. -/
private theorem ones_xor (m a b : Nat) : ones m (a ^^^ b) ≤ ones m a + ones m b := by
  simp only [ones, Nat.testBit_xor]
  induction m with
  | zero => exact Nat.le_refl 0
  | succ m ih => simp only [tot]; cases a.testBit m <;> cases b.testBit m <;> simp <;> omega

/-- Each bit in the XOR of the chosen masks comes from one of these masks.  Only the bits in `S` are counted. -/
private theorem ones_pick (m S : Nat) (ds : List Nat) (y : Choice) :
    ones m (pick ds y &&& S) ≤ tot ds.length fun j => if y j then ones m (ds.getD j 0 &&& S) else 0 := by
  induction ds generalizing y with
  | nil => simp [pick, ones_zero]
  | cons d ds ih =>
    rw [List.length_cons, tot_first, pick, Nat.and_xor_distrib_right]
    refine Nat.le_trans (ones_xor ..) (Nat.add_le_add ?_ (ih _))
    cases y 0 <;> simp [ones_zero]

/-- Each chosen number `k j` is at most `t` plus the part of it that is beyond `t`. -/
private theorem tot_excess {n t : Nat} {x free : Nat → Bool} {k : Nat → Nat} (h : ∀ j, x j = true → free j = true) :
    (tot n fun j => if x j then k j else 0)
      ≤ t * (tot n fun j => (x j).toNat) + tot n fun j => if free j then k j - t else 0 := by
  induction n with
  | zero => simp [tot]
  | succ n ih =>
    have := h n
    simp only [tot, Nat.mul_add]
    cases hx : x n <;> cases hf : free n <;> simp_all <;> omega

set_option linter.unusedVariables false in
/-- **Coverage.**  If a cycle has at most `r` more edges than the used ones, then these edges repair all violated detectors.
One edge repairs at most as many detectors as it has violated ones.  In the bound, each of the `r` edges counts for `t` of
them, and each free edge counts for those that it has beyond `t`. -/
theorem coverage {G : Graph} {m : Nat} (hG : ∀ j, G.detsAt j < 2 ^ m) {s : State} (nodup : s.used.Nodup)
    (inside : ∀ i ∈ s.used, i < G.length) {z : Choice} (hz : G.Cycle z) (h : s.Allows z) {r : Nat}
    (len : G.size z ≤ s.used.length + r) (t : Nat) :
    ones m (G.syndrome (picked s.used)) ≤ t * r
      + tot G.length fun j => if s.free j then ones m (G.detsAt j &&& G.syndrome (picked s.used)) - t else 0 := by
  have few : G.size (beyond z s.used) ≤ r := by have := size_beyond h.1 nodup inside; omega
  have free (j : Nat) (hj : beyond z s.used j = true) : s.free j = true := by
    obtain ⟨hj, new⟩ := (beyond_iff h.1 j).1 hj
    exact (h.2 j hj).resolve_left new
  have repair := ones_pick m (G.syndrome (picked s.used)) (G.map (·.dets)) (beyond z s.used)
  rw [← syndrome_eq, syndrome_beyond hz, Nat.and_self, List.length_map] at repair
  calc
    _ ≤ _ := repair
    _ ≤ _ := tot_excess free
    _ ≤ _ := Nat.add_le_add_right (Nat.mul_le_mul_left t few) _

/-- **Coverage after one more edge.**  The same bound, if the cycle contains the free edge `j` and at most `r` other new
edges.  The detectors that `j` repairs are counted one by one. -/
theorem coverage_at {G : Graph} {m : Nat} {s : State} (nodup : s.used.Nodup) (inside : ∀ i ∈ s.used, i < G.length)
    {z : Choice} (hz : G.Cycle z) (h : s.Allows z) {j r : Nat} (hj : z j = true) (new : j ∉ s.used)
    (len : G.size z ≤ s.used.length + 1 + r) (t : Nat) :
    ones m (G.syndrome (picked s.used)) ≤ ones m (G.detsAt j &&& G.syndrome (picked s.used)) + t * r
      + tot G.length fun i => if s.free i then ones m (G.detsAt i &&& G.syndrome (picked s.used)) - t else 0 := by
  let x : Choice := fun i => beyond z s.used i && decide (i ≠ j)
  have first (f : Nat → Nat) : (tot G.length fun i => if beyond z s.used i then f i else 0)
      = f j + tot G.length fun i => if x i then f i else 0 := by
    rw [← tot_single (hz.inside j hj) f, ← tot_plus]
    refine tot_congr fun i _ => ?_
    by_cases e : i = j
    · subst e; simp [x, (beyond_iff h.1 i).2 ⟨hj, new⟩]
    · simp [x, e]
  have few : G.size x ≤ r := by
    have := first fun _ => 1
    have all (y : Choice) : (tot G.length fun i => if y i then 1 else 0) = G.size y :=
      tot_congr fun i _ => by cases y i <;> rfl
    rw [all, all] at this
    have := size_beyond h.1 nodup inside
    omega
  have free (i : Nat) (hi : x i = true) : s.free i = true := by
    obtain ⟨hi, new⟩ := (beyond_iff h.1 i).1 (Bool.and_eq_true_iff.1 hi).1
    exact (h.2 i hi).resolve_left new
  have repair := ones_pick m (G.syndrome (picked s.used)) (G.map (·.dets)) (beyond z s.used)
  rw [← syndrome_eq, syndrome_beyond hz, Nat.and_self, List.length_map,
    first fun i => ones m ((G.map (·.dets)).getD i 0 &&& G.syndrome (picked s.used))] at repair
  have := tot_excess (n := G.length) (t := t) (k := fun i => ones m (G.detsAt i &&& G.syndrome (picked s.used))) free
  have := Nat.mul_le_mul_left t few
  simp only [detsAt, size] at *
  omega

set_option linter.unusedVariables false in
/-- If the used edges are not closed, each cycle that is allowed contains a free edge at each violated detector. -/
theorem exists_free {G : Graph} {s : State} (nodup : s.used.Nodup) {c : Nat}
    (hc : (G.syndrome (picked s.used)).testBit c = true) {z : Choice} (hz : G.Cycle z) (h : s.Allows z) :
    ∃ j < G.length, z j = true ∧ j ∉ s.used ∧ s.free j = true ∧ (G.detsAt j).testBit c = true := by
  obtain ⟨j, hj, hz, new, at_c⟩ := exists_beyond h.1 hz hc
  exact ⟨j, hj, hz, new, (h.2 j hz).resolve_left new, at_c⟩

/-! ## Few cycles contain a given set -/

/-- A list of at most `N` sets with `w` edges has all sets with the property `P`. -/
private def Listed (w N : Nat) (P : Choice → Prop) : Prop :=
  ∃ 𝓛 : List (List Nat), 𝓛.length ≤ N ∧ (∀ F ∈ 𝓛, F.Nodup ∧ F.length = w) ∧ ∀ z, P z → ∃ F ∈ 𝓛, z = picked F

/-- The lists for several properties, one after the other. -/
private theorem Listed.append {α : Type} {w : Nat} {N : α → Nat} {P : α → Choice → Prop} {l : List α}
    (h : ∀ a ∈ l, Listed w (N a) (P a)) : Listed w (l.map N).sum fun z => ∃ a ∈ l, P a z := by
  induction l with
  | nil => exact ⟨[], by simp, by simp, by simp⟩
  | cons a l ih =>
    obtain ⟨𝓛₁, few₁, ok₁, all₁⟩ := h a (by simp)
    obtain ⟨𝓛₂, few₂, ok₂, all₂⟩ := ih fun b hb => h b (by simp [hb])
    refine ⟨𝓛₁ ++ 𝓛₂, by simp; omega, fun F hF => (List.mem_append.1 hF).elim (ok₁ F) (ok₂ F), fun z ⟨b, hb, hz⟩ => ?_⟩
    rcases List.mem_cons.1 hb with rfl | hb
    · obtain ⟨F, hF, e⟩ := all₁ z hz
      exact ⟨F, List.mem_append_left _ hF, e⟩
    · obtain ⟨F, hF, e⟩ := all₂ z ⟨b, hb, hz⟩
      exact ⟨F, List.mem_append_right _ hF, e⟩

open DecoderProof.Graph in
/-- If each cycle has more than `2 r` edges, then only one irreducible cycle contains a given set and has `r` more
edges: another one would differ from it by at most `2 r` edges. -/
theorem _root_.DecoderProof.Graph.Closes.one {G : Graph} {g r : Nat} (girth : ∀ z, G.Cycle z → g ≤ G.size z) (few : r ≤ (g - 1) / 2) :
    G.Closes r 1 := by
  intro U _ nodup
  by_cases some : ∃ z, G.Cycle z ∧ (∀ i ∈ U, z i = true) ∧ G.size z = U.length + r
  case neg => exact ⟨[], by simp, by simp, fun z hz sub len => absurd ⟨z, hz, sub, len⟩ some⟩
  obtain ⟨z, hz, sub, len⟩ := some
  have sizeU := size_picked nodup fun i hi => hz.inside i (sub i hi)
  obtain ⟨F, nodupF, lenF, e⟩ := exists_picked hz.inside
  refine ⟨[F], by simp, by simp [nodupF, lenF, len], fun z' hz' sub' len' => ?_⟩
  refine ⟨F, by simp, Classical.byContradiction fun ne => ?_⟩
  have ne : z ≠ z' := e ▸ Ne.symm ne
  have total := size_xor G z z'
  have share := size_without G (x := fun i => z i && z' i) (y := picked U) fun i hi => by
    simp [sub i (picked_iff.1 hi), sub' i (picked_iff.1 hi)]
  have := hz.differ hz' ne girth
  have := size_differ hz.inside hz'.inside ne
  omega

section
variable {G : Graph} {l d : Nat} {b : Nat → Nat} (ways : ∀ r ≤ l, G.Closes r (b r))
  (degree : ∀ c, (tot G.length fun j => ((G.detsAt j).testBit c).toNat) ≤ d + 1)

include degree in
/-- A detector that `U` violates has an edge in `U`, and so at most `d` other edges. -/
theorem others_le {U : List Nat} {c : Nat} (hc : (G.syndrome (picked U)).testBit c = true) :
    ((List.range G.length).filter fun j => !picked U j && (G.detsAt j).testBit c).length ≤ d := by
  obtain ⟨i, hi, used, at_c⟩ := exists_edge hc
  have all := degree c
  have fewer : _ < ((List.range G.length).filter fun j => (G.detsAt j).testBit c).length :=
    List.length_filter_lt_length_iff_exists (p := fun j => !picked U j).2 ⟨i, by simp [hi, at_c], by simp [used]⟩
  rw [tot_count] at all
  rw [List.filter_filter] at fewer
  omega

include ways degree

/-- Few irreducible cycles contain a given set and have `r` more edges. -/
theorem extensions (r : Nat) : G.Closes r (rest l b d r) := by
  by_cases small : r ≤ l
  · rw [rest, Nat.sub_eq_zero_of_le small, Nat.pow_zero, Nat.one_mul]; exact ways r small
  obtain ⟨r, rfl⟩ : ∃ n, r = n + 1 := ⟨r - 1, by omega⟩
  intro U hU nodup
  by_cases some : ∃ z, G.Cycle z ∧ (∀ i ∈ U, z i = true) ∧ G.size z = U.length + (r + 1)
  case neg => exact ⟨[], by simp, by simp, fun z hz sub len => absurd ⟨z, hz, sub, len⟩ some⟩
  obtain ⟨z, hz, sub, len⟩ := some
  have sizeU := size_picked nodup fun i hi => hz.inside i (sub i hi)
  -- `U` violates a detector `c`, and each of the cycles contains one of the other edges at `c`
  have violated : G.syndrome (picked U) ≠ 0 := fun closed => by
    rw [hz.eq_picked hU sub closed] at len; omega
  obtain ⟨c, hc⟩ := Nat.exists_testBit_of_ne_zero violated
  obtain ⟨𝓛, bound, ok, all⟩ := Listed.append (w := U.length + (r + 1)) (N := fun _ => rest l b d r)
    (P := fun j z => G.Cycle z ∧ (∀ i ∈ j :: U, z i = true) ∧ G.size z = U.length + (r + 1))
    (l := (List.range G.length).filter fun j => !picked U j && (G.detsAt j).testBit c) fun j hj => by
      obtain ⟨𝓛, few, ok, all⟩ := extensions r (j :: U) (by simp)
        (List.nodup_cons.2 ⟨fun h => by simp [picked_iff.2 h] at hj, nodup⟩)
      have e : (j :: U).length + r = U.length + (r + 1) := by simp; omega
      exact ⟨𝓛, few, e ▸ ok, fun z ⟨hz, sub, len⟩ => all z hz sub (e ▸ len)⟩
  refine ⟨𝓛, Nat.le_trans bound ?_, ok, fun z' hz' sub' len' => ?_⟩
  · rw [List.map_const', List.sum_replicate_nat, rest, rest, Nat.sub_add_comm (by omega), Nat.pow_succ,
      show r + 1 - (r - l + 1) = r - (r - l) by omega, Nat.mul_comm (d ^ (r - l)) d, Nat.mul_assoc]
    exact Nat.mul_le_mul_right _ (others_le degree hc)
  · obtain ⟨j, hj, chosen, new, at_c⟩ := exists_beyond sub' hz' hc
    refine all z' ⟨j, ?_, hz', List.forall_mem_cons.2 ⟨chosen, sub'⟩, len'⟩
    simp [hj, at_c, Bool.eq_false_iff, picked_iff, new]

/-- What a search says about the logical operators that contain the used edges.  Up to the size `W` they are among the cycles
that were found.  Each larger one is allowed by a state where the search stopped. -/
theorem Explored.logical {W : Nat} {s : State} {found : List (List Nat)} {stops : List State}
    (h : Explored G W s found stops) (all : ∀ i < G.length, i ∈ s.used ∨ s.free i = true) (w : Nat) :
    ∃ 𝓛 : List (List Nat), 𝓛.length ≤ (if w ≤ W
        then (found.filter fun F => F.length == w && G.observables (picked F) != 0).length
        else (stops.map fun t => rest l b d (w - t.used.length)).sum) ∧ (∀ F ∈ 𝓛, F.Nodup ∧ F.length = w) ∧
      ∀ z, G.Logical z → (∀ i ∈ s.used, z i = true) → G.size z = w → ∃ F ∈ 𝓛, z = picked F := by
  have search (z : Choice) (hz : G.Logical z) (sub : ∀ i ∈ s.used, z i = true) :=
    h.all z hz.cycle ⟨sub, fun i hi => all i (hz.inside i hi)⟩
  split
  · refine ⟨_, Nat.le_refl _, fun F hF => ?_, fun z hz sub len => ?_⟩
    · simp only [List.mem_filter, Bool.and_eq_true, beq_iff_eq] at hF
      exact ⟨(h.found_ok F hF.1).1, hF.2.1⟩
    · rcases search z hz sub with ⟨F, hF, e⟩ | ⟨large, _⟩
      · have lenF : F.length = w := by rw [← hz.cycle.size_eq (h.found_ok F hF).1 e, len]
        exact ⟨F, by simp [hF, lenF, ← e, hz.flips], e⟩
      · omega
  · obtain ⟨𝓛, few, ok, every⟩ := Listed.append (w := w) (N := fun t => rest l b d (w - t.used.length))
      (P := fun t z => G.Cycle z ∧ (∀ i ∈ t.used, z i = true) ∧ G.size z = w) (l := stops) fun t ht => by
        obtain ⟨ne, nodup, len⟩ := h.stops_ok t ht
        obtain ⟨𝓛, few, ok, all⟩ := extensions ways degree (w - t.used.length) t.used ne nodup
        rw [Nat.add_sub_cancel' (Nat.le_trans len (by omega : W ≤ w))] at ok all
        exact ⟨𝓛, few, ok, fun z ⟨hz, sub, len⟩ => all z hz sub len⟩
    refine ⟨𝓛, few, ok, fun z hz sub len => ?_⟩
    rcases search z hz sub with ⟨F, hF, e⟩ | ⟨_, t, ht, allowed⟩
    · have := hz.cycle.size_eq (h.found_ok F hF).1 e
      have := (h.found_ok F hF).2
      omega
    · exact every z ⟨t, ht, hz.cycle, allowed.1, len⟩

end

/-- If a search from a state that allows the cycle `z` has found no cycle with fewer than `g` edges, then `z` has at least
`g` edges. -/
theorem Explored.girth {G : Graph} {W g : Nat} {s : State} {found : List (List Nat)} {stops : List State}
    (h : Explored G W s found stops) (hW : g ≤ W + 1) (none : ∀ F ∈ found, g ≤ F.length) {z : Choice} (hz : G.Cycle z)
    (allowed : s.Allows z) : g ≤ G.size z := by
  rcases h.all z hz allowed with ⟨F, hF, e⟩ | ⟨large, _⟩
  · rw [hz.size_eq (h.found_ok F hF).1 e]; exact none F hF
  · omega

end LerProof
