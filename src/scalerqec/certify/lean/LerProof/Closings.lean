import LerProof.SoundCycles
import LerProof.Sums
/-!
# Few ways to close a cycle

How many irreducible cycles contain a given set `U` of edges and have exactly `l` more edges?  `extensions` counts `d`
ways for each of the `l` edges, until so few edges are left that there is only one way.  In the graphs of quantum LDPC
codes there are only few ways also for some larger `l`.  This file bounds them by numbers of small cycles, which the
kernel can count.  Let `g` be the size of the smallest cycles, and `l ≤ g`.

* The new edges of such a cycle flip exactly the detectors that `U` violates.  Let `T` be a smallest set that flips
  them, and let it have `h` edges (`exists_smallest`).
* Let `S` be another set that flips them, with `l` edges.  The edges in which `S` and `T` differ are a closed set `D`:
  they flip no detector.  If `D` has `j` edges in `T`, it has `l - h + 2 j ≤ l + h` edges.  If these are fewer than
  `2 g`, then `D` is an irreducible cycle, since two closed parts would have at least `g` edges each (`differ`).
* So we have to count the cycles of a given size that contain exactly `j` edges of `T`.  This is done with the largest
  numbers of cycles that contain the same `j` edges (`Cap`, `fit`, `waysFrom`).  Only *tight* sets of edges matter,
  which have at most half of the edges of each closed set.  Otherwise the other half would do as well, and `T` would not
  be as small as possible.
* If `h = l`, then each of the sets can play the part of `T`.  This makes the number a bit smaller, since the number of
  ordered pairs of sets that differ by a cycle with `2 j` edges is even (`least`).
* What remains is the case `h = l = g`, where `D` may consist of two cycles.  Here we add one edge in one of `d` ways,
  as `extensions` does, and then smallest sets with `g - 1` edges are left.

The result is `Closes.of_caps`.  `SoundClosings` shows how the kernel finds the numbers of `Cap`.
-/
namespace LerProof
open DecoderProof

end LerProof
namespace DecoderProof.Graph
open LerProof
variable {G : Graph}

/-- Of the edges of each set that flips no detector, at most half are in `P`. -/
def Tight (G : Graph) (P : Choice) : Prop :=
  ∀ K : Choice, (∀ i, K i = true → i < G.length) → G.syndrome K = 0 → 2 * G.size (fun i => K i && P i) ≤ G.size K

/-- At most `c` irreducible cycles with `s` edges contain the same `j` edges, if these `j` edges are tight. -/
def Cap (G : Graph) (s j c : Nat) : Prop :=
  ∀ P : List Nat, P.Nodup → P.length = j → G.Tight (picked P) → ∀ 𝓕 : List Choice, 𝓕.Nodup →
    (∀ D ∈ 𝓕, G.Cycle D ∧ G.size D = s ∧ ∀ i ∈ P, D i = true) → 𝓕.length ≤ c

/-- The set `S` has `l` edges, and they flip the detectors `σ`. -/
structure Flips (G : Graph) (σ l : Nat) (S : Choice) : Prop where
  inside : ∀ i, S i = true → i < G.length
  syndrome : G.syndrome S = σ
  size : G.size S = l

/-- Fewer than `l` edges cannot flip the detectors `σ`. -/
def Needs (G : Graph) (σ l : Nat) : Prop := ∀ h T, G.Flips σ h T → l ≤ h

end DecoderProof.Graph
namespace LerProof
open DecoderProof
variable {G : Graph}

/-! ## The numbers -/

/-- Let `c i` be the largest number of cycles that contain the same `i` edges.  Then at most so many cycles contain `i`
given edges of a tight set and exactly `k` of its `r` other edges.  The reason: each of the cycles contains `k` of the
`r` edges, and for those with a certain one of these edges the same bound holds with `i + 1`, `k - 1` and `r - 1`. -/
def fit (c : Nat → Nat) : Nat → Nat → Nat → Nat
  | 0, i, _ => c i
  | k + 1, i, r =>
    let b := r * fit c k (i + 1) (r - 1) / (k + 1)
    if i = 0 then b else min (c i) b

/-- At most so many sets of `l` edges flip the same detectors as a smallest set `T` of `h` edges, if `h < l` and at most
`c s j` cycles with `s` edges contain the same `j` edges.  Each of the sets differs from `T` by a cycle, which has
`j + 1` edges in `T` for some `j`. -/
def waysFrom (c : Nat → Nat → Nat) (l h : Nat) : Nat := tot h fun j => fit (c (l - h + 2 * (j + 1))) (j + 1) 0 h

/-- The largest number `n` from 1 to `k + 1` with `n (n - 1) ≤ p n`, or 1. -/
def largest (p : Nat → Nat) : Nat → Nat
  | 0 => 1
  | k + 1 => if (k + 2) * (k + 1) ≤ p (k + 2) then k + 2 else largest p k

/-- At most so many sets of `l` edges flip the same detectors, if fewer than `l` edges cannot.  For each of the sets, at
most `f j` others differ from it by a cycle with `2 j + 2` edges, as in `waysFrom` with `h = l`.  If there are `n` sets,
this makes at most `n * f j` ordered pairs, and their number is even. -/
def least (c : Nat → Nat → Nat) (l : Nat) : Nat :=
  let f := fun j => fit (c (l - l + 2 * (j + 1))) (j + 1) 0 l
  largest (fun n => tot l fun j => 2 * (n * f j / 2)) (tot l f)

/-! ## Counting -/

private theorem picked_iff {F : List Nat} {i : Nat} : picked F i = true ↔ i ∈ F := by simp [picked]

private theorem picked_left {P R : List Nat} (i : Nat) (h : picked P i = true) : picked (P ++ R) i = true :=
  picked_iff.2 (List.mem_append_left R (picked_iff.1 h))

private theorem picked_congr {F F' : List Nat} (h : ∀ i, i ∈ F ↔ i ∈ F') : picked F = picked F' :=
  funext fun i => by rw [Bool.eq_iff_iff, picked_iff, picked_iff, h]

section
variable {α : Type}

/-- A sum over a list whose members all have a bound. -/
private theorem sum_le {l : List α} {f : α → Nat} {N : Nat} (h : ∀ a ∈ l, f a ≤ N) : (l.map f).sum ≤ l.length * N := by
  induction l with
  | nil => simp
  | cons a l ih =>
    rw [List.forall_mem_cons] at h
    have := ih h.2
    rw [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]; omega

private theorem le_sum {l : List α} {f : α → Nat} {N : Nat} (h : ∀ a ∈ l, N ≤ f a) : l.length * N ≤ (l.map f).sum := by
  induction l with
  | nil => simp
  | cons a l ih =>
    rw [List.forall_mem_cons] at h
    have := ih h.2
    rw [List.map_cons, List.sum_cons, List.length_cons, Nat.succ_mul]; omega

/-- A sum of sums. -/
private theorem sum_tot (l : List α) (n : Nat) (f : α → Nat → Nat) :
    (l.map fun a => tot n (f a)).sum = tot n fun j => (l.map (f · j)).sum := by
  induction l with
  | nil => exact (tot_zero n).symm
  | cons a l ih => simp only [List.map_cons, List.sum_cons, ih, tot_plus]

/-- Counting the related pairs of two lists in two ways. -/
private theorem pairs_swap {β : Type} (R : α → β → Bool) (l : List α) (k : List β) :
    (l.map fun a => (k.filter (R a)).length).sum = (k.map fun b => (l.filter (R · b)).length).sum := by
  induction l with
  | nil =>
    induction k with
    | nil => rfl
    | cons b k ih => simpa using ih
  | cons a l ih =>
    rw [List.map_cons, List.sum_cons, ih]
    clear ih
    induction k with
    | nil => rfl
    | cons b k ih => cases h : R a b <;> simp [h] <;> omega

/-- If nobody is related to himself, then the number of related ordered pairs is even. -/
private theorem even_pairs {R : α → α → Bool} (symm : ∀ a b, R a b = R b a) (self : ∀ a, R a a = false) (l : List α) :
    ∃ k, (l.map fun a => (l.filter (R a)).length).sum = 2 * k := by
  induction l with
  | nil => exact ⟨0, rfl⟩
  | cons a l ih =>
    obtain ⟨k, ih⟩ := ih
    have swap := pairs_swap R l (a :: l)
    rw [List.map_cons, List.sum_cons, ← pairs_swap R l l, ih, show (R · a) = R a from funext fun b => symm b a] at swap
    exact ⟨(l.filter (R a)).length + k, by
      rw [List.map_cons, List.sum_cons, swap, List.filter_cons_of_neg (by simp [self])]; omega⟩

/-- If each member of a list is in one of `n` classes, then the classes together are at least as long as the list. -/
private theorem length_le_classes (p : Nat → α → Bool) {n : Nat} {l : List α} (h : ∀ a ∈ l, ∃ j < n, p j a = true) :
    l.length ≤ tot n fun j => (l.filter (p j)).length := by
  induction l with
  | nil => exact Nat.zero_le _
  | cons a l ih =>
    rw [List.forall_mem_cons] at h
    obtain ⟨⟨j, hj, ha⟩, h⟩ := h
    have more (i : Nat) : (if i = j then 1 else 0) + (l.filter (p i)).length ≤ ((a :: l).filter (p i)).length := by
      by_cases e : i = j
      · simp [e, ha, Nat.add_comm]
      · simpa [e] using ((List.sublist_cons_self a l).filter _).length_le
    have := ih h
    have := tot_mono fun i (_ : i < n) => more i
    rw [tot_plus, tot_single hj] at this
    rw [List.length_cons]; omega

end

/-- If each set in `𝓕` has at least `k` edges in `R`, and each edge of `R` is in at most `N` sets, then `𝓕` is short. -/
private theorem pairs_le {𝓕 : List Choice} {R : List Nat} {k N : Nat} (each : ∀ D ∈ 𝓕, k ≤ (R.filter D).length)
    (few : ∀ e ∈ R, (𝓕.filter (· e)).length ≤ N) : 𝓕.length * k ≤ R.length * N :=
  Nat.le_trans (le_sum each) (pairs_swap (fun (D : Choice) e => D e) 𝓕 R ▸ sum_le few)

private theorem le_largest {p : Nat → Nat} {n k : Nat} (le : n ≤ k + 1) (h : n * (n - 1) ≤ p n) : n ≤ largest p k := by
  induction k with
  | zero => exact le
  | succ k ih =>
    rw [largest]
    split
    · exact le
    · next no => exact ih (Nat.le_of_lt_succ (Nat.lt_of_le_of_ne le fun e => no (by subst e; exact h)))

/-- If each list of different sets with the property `P` has at most `N` members, then one list has all of them. -/
private theorem exists_all {P : Choice → Prop} {N : Nat}
    (few : ∀ 𝓕 : List Choice, 𝓕.Nodup → (∀ z ∈ 𝓕, P z) → 𝓕.length ≤ N) :
    ∃ 𝓕 : List Choice, 𝓕.length ≤ N ∧ (∀ z ∈ 𝓕, P z) ∧ ∀ z, P z → z ∈ 𝓕 := by
  refine Classical.byContradiction fun none => ?_
  have long (n : Nat) : ∃ 𝓕 : List Choice, 𝓕.Nodup ∧ (∀ z ∈ 𝓕, P z) ∧ 𝓕.length = n := by
    induction n with
    | zero => exact ⟨[], .nil, by simp, rfl⟩
    | succ n ih =>
      obtain ⟨𝓕, nodup, all, len⟩ := ih
      obtain ⟨z, hz⟩ := Classical.not_forall.1 fun every => none ⟨𝓕, few 𝓕 nodup all, all, every⟩
      obtain ⟨hz, new⟩ := Classical.not_imp.1 hz
      exact ⟨z :: 𝓕, List.nodup_cons.2 ⟨new, nodup⟩, List.forall_mem_cons.2 ⟨hz, all⟩, by simp [len]⟩
  obtain ⟨𝓕, nodup, all, len⟩ := long (N + 1)
  have := few 𝓕 nodup all
  omega

end LerProof
namespace DecoderProof.Graph
open LerProof
variable {G : Graph}
variable {G : Graph}

/-! ## Tight sets -/

private theorem size_quiet : G.size quiet = 0 := size_picked (F := []) .nil (by simp)

/-- Parts of tight sets are tight. -/
theorem Tight.mono {P Q : Choice} (h : G.Tight Q) (part : ∀ i, P i = true → Q i = true) : G.Tight P := by
  intro K inside closed
  have := h K inside closed
  have := size_without G (x := fun i => K i && Q i) (y := fun i => K i && P i) fun i => by
    have := part i; cases K i <;> simp_all
  omega

/-- The bound `fit` is right: the edges in `P` are given, and the cycles contain exactly `k` edges of `R`. -/
private theorem fit_sound {c : Nat → Nat} {s J : Nat} (caps : ∀ i, 1 ≤ i → i ≤ J → G.Cap s i (c i)) {k : Nat}
    {P R : List Nat} {𝓕 : List Choice} (some : P = [] → 0 < k) (most : P.length + k ≤ J) (nodup : (P ++ R).Nodup)
    (tight : G.Tight (picked (P ++ R))) (distinct : 𝓕.Nodup)
    (all : ∀ D ∈ 𝓕, G.Cycle D ∧ G.size D = s ∧ ∀ i ∈ P, D i = true) (others : ∀ D ∈ 𝓕, (R.filter D).length = k) :
    𝓕.length ≤ fit c k P.length R.length := by
  induction k generalizing P R 𝓕 with
  | zero =>
    have some : 0 < P.length := List.length_pos_iff.2 fun e => absurd (some e) (Nat.lt_irrefl 0)
    exact caps _ some most P (List.nodup_append.1 nodup).1 rfl (tight.mono picked_left) 𝓕 distinct all
  | succ k ih =>
    have step : 𝓕.length ≤ R.length * fit c k (P.length + 1) (R.length - 1) / (k + 1) := by
      rw [Nat.le_div_iff_mul_le (Nat.succ_pos k)]
      refine pairs_le (fun D hD => Nat.le_of_eq (others D hD).symm) fun e he => ?_
      -- the edge `e` of `R` becomes one of the given edges
      obtain ⟨A, B, rfl⟩ := List.append_of_mem he
      have same : (e :: P ++ (A ++ B)).Perm (P ++ (A ++ e :: B)) := by
        simpa using (List.perm_middle (a := e) (l₁ := P ++ A) (l₂ := B)).symm
      have := ih (P := e :: P) (R := A ++ B) (𝓕 := 𝓕.filter (· e)) (by simp) (by simp; omega) (same.nodup_iff.2 nodup)
        (by rwa [picked_congr fun i => same.mem_iff]) (distinct.filter _)
        (fun D hD => by
          obtain ⟨hD, he⟩ := List.mem_filter.1 hD
          exact ⟨(all D hD).1, (all D hD).2.1, List.forall_mem_cons.2 ⟨he, (all D hD).2.2⟩⟩)
        fun D hD => by
          obtain ⟨hD, he⟩ := List.mem_filter.1 hD
          have := others D hD
          simp [he] at this ⊢; omega
      simpa using this
    rw [fit]
    split
    · exact step
    · exact Nat.le_min.2 ⟨caps _ (by omega) (by omega) P (List.nodup_append.1 nodup).1 rfl (tight.mono picked_left) 𝓕
        distinct all, step⟩

/-! ## Smallest sets -/

/-- Some smallest set flips the same detectors. -/
private theorem exists_smallest {σ l : Nat} {S : Choice} (hS : G.Flips σ l S) :
    ∃ h ≤ l, G.Needs σ h ∧ ∃ T, G.Flips σ h T := by
  by_cases needs : G.Needs σ l
  · exact ⟨l, Nat.le_refl l, needs, S, hS⟩
  simp only [Needs, Classical.not_forall, Nat.not_le] at needs
  obtain ⟨k, T, hT, less⟩ := needs
  obtain ⟨h, le, found⟩ := exists_smallest hT
  exact ⟨h, by omega, found⟩
termination_by l

/-- Smallest sets are tight: if they had more than half of a closed set, the other half would do as well. -/
private theorem Needs.tight {σ l : Nat} {T : Choice} (needs : G.Needs σ l) (hT : G.Flips σ l T) : G.Tight T := by
  intro K inside closed
  have := needs _ (fun i => K i ^^ T i) ⟨fun i hi => by
    cases h : K i
    · exact hT.inside i (by simpa [h] using hi)
    · exact inside i h, by rw [syndrome_xor, closed, hT.syndrome, Nat.zero_xor], rfl⟩
  have := size_xor G K T
  have := hT.size
  omega

/-- The set `S` without its edge `e`, or with this edge if it is not in `S`. -/
private def turn (e : Nat) (S : Choice) : Choice := fun i => S i ^^ picked [e] i

private theorem turn_flips {σ l e : Nat} {S : Choice} (hS : G.Flips σ l S) (he : e < G.length) :
    ∃ h ≤ l + 1, G.Flips (σ ^^^ G.syndrome (picked [e])) h (turn e S) ∧ (S e = true → h + 1 = l) := by
  have one : G.size (picked [e]) = 1 := size_picked (by simp) (by simpa using he)
  have := size_xor G S (picked [e])
  have := hS.size
  unfold turn
  refine ⟨_, ?_, ⟨fun i hi => ?_, by rw [syndrome_xor, hS.syndrome], rfl⟩, fun h => ?_⟩
  · omega
  · by_cases same : i = e
    · exact same ▸ he
    · exact hS.inside i (by simpa [picked, same] using hi)
  · have := size_without G (x := S) (y := picked [e]) fun i hi => by
      rw [show i = e by simpa [picked] using hi]; exact h
    omega

section
variable {g : Nat} (girth : ∀ z, G.Cycle z → g ≤ G.size z)
include girth

/-- A set that is not empty and flips no detector is not smaller than the smallest cycles. -/
private theorem size_closed {y : Choice} (inside : ∀ i, y i = true → i < G.length) (closed : G.syndrome y = 0)
    (some : y ≠ quiet) : g ≤ G.size y := by
  obtain ⟨z, hz, part⟩ := exists_cycle inside closed some
  have := girth z hz
  have := size_without G part
  omega

/-- A closed set with fewer than `2 g` edges is an irreducible cycle, if it is not empty. -/
theorem cycle_of_few {z : Choice} (inside : ∀ i, z i = true → i < G.length) (closed : G.syndrome z = 0)
    (some : z ≠ quiet) (few : G.size z < 2 * g) : G.Cycle z := by
  refine ⟨inside, closed, some, fun y part hy => Classical.byContradiction fun proper => ?_⟩
  obtain ⟨some, proper⟩ := not_or.1 proper
  have := size_closed girth (fun i hi => inside i (part i hi)) hy some
  have := size_closed girth (y := fun i => z i ^^ y i)
    (fun i hi => inside i (by have := part i; cases h : z i <;> simp_all))
    (by rw [syndrome_xor, closed, hy]; rfl)
    fun e => proper (funext fun i => by have := congrFun e i; cases h : y i <;> simp_all [quiet])
  have := size_without G part
  omega

section
variable {σ l h : Nat} (hl : h ≤ l) (more : l < g + h) (few : l + h < 2 * g)
include hl more few

/-- **Two repairs.**  If two sets with `l` and `h` edges flip the same detectors, then they are equal, or they differ by
an irreducible cycle that contains an edge of the smaller set. -/
private theorem differ {S T : Choice} (hS : G.Flips σ l S) (hT : G.Flips σ h T) (ne : S ≠ T) :
    G.Cycle (fun i => S i ^^ T i) ∧ ∃ j < h, G.size (fun i => (S i ^^ T i) && T i) = j + 1 ∧
      G.size (fun i => S i ^^ T i) = l - h + 2 * (j + 1) := by
  have inside (i : Nat) (hi : (S i ^^ T i) = true) : i < G.length := by
    cases h : S i
    · exact hT.inside i (by simpa [h] using hi)
    · exact hS.inside i h
  have closed : G.syndrome (fun i => S i ^^ T i) = 0 := by
    rw [syndrome_xor, hS.syndrome, hT.syndrome, Nat.xor_self]
  have some : (fun i => S i ^^ T i) ≠ quiet := fun e => ne (funext fun i => by simpa [quiet] using congrFun e i)
  have total := size_xor G S T
  have inT := size_without G (x := T) (y := fun i => S i && T i) fun i => by cases S i <;> simp
  rw [show (fun i => T i ^^ (S i && T i)) = fun i => (S i ^^ T i) && T i from
    funext fun i => by cases S i <;> cases T i <;> rfl] at inT
  have := size_closed girth inside closed some
  have := hS.size
  have := hT.size
  exact ⟨cycle_of_few girth inside closed some (by omega), G.size (fun i => (S i ^^ T i) && T i) - 1, by omega,
    by omega, by omega⟩

/-- Few of the sets that flip the same detectors as `T` differ from it by a cycle with `j + 1` edges in `T`. -/
private theorem class_le {c : Nat → Nat → Nat} (caps : ∀ s ≤ l + h, ∀ j, 1 ≤ j → j ≤ l → G.Cap s j (c s j))
    {T : Choice} (hT : G.Flips σ h T) (tight : G.Tight T) {𝓢 : List Choice} (distinct : 𝓢.Nodup)
    (all : ∀ S ∈ 𝓢, G.Flips σ l S) {j : Nat} (hj : j < h) :
    (𝓢.filter fun S => G.size (fun i => S i ^^ T i) == l - h + 2 * (j + 1)).length
      ≤ fit (c (l - h + 2 * (j + 1))) (j + 1) 0 h := by
  obtain ⟨F, nodup, len, rfl⟩ := exists_picked hT.inside
  have count (D : Choice) : (F.filter D).length = G.size (fun i => D i && picked F i) := by
    rw [← size_picked (nodup.filter D) fun i hi => hT.inside i (picked_iff.2 (List.mem_filter.1 hi).1)]
    exact congrArg _ (funext fun i => by
      rw [Bool.eq_iff_iff, picked_iff, List.mem_filter, Bool.and_eq_true, picked_iff, and_comm])
  -- the cycle that belongs to each of the sets
  let D (S : Choice) : Choice := fun i => S i ^^ picked F i
  have about (S : Choice) (hS : S ∈ 𝓢.filter fun S => G.size (D S) == l - h + 2 * (j + 1)) :
      G.Cycle (D S) ∧ G.size (D S) = l - h + 2 * (j + 1) ∧ (F.filter (D S)).length = j + 1 := by
    obtain ⟨hS, size⟩ := List.mem_filter.1 hS
    have size := beq_iff_eq.1 size
    have ne : S ≠ picked F := fun e => by
      rw [show D S = quiet from funext fun i => by simp [D, e, quiet], size_quiet] at size; omega
    obtain ⟨cycle, k, _, inT, all⟩ := differ girth hl more few (all S hS) hT ne
    exact ⟨cycle, size, by rw [count, inT]; have : _ = _ := size.symm.trans all; omega⟩
  have := fit_sound (P := []) (R := F) (J := l) (caps _ (by omega)) (fun _ => Nat.succ_pos j) (by simp; omega) nodup
    tight
    (List.pairwise_map.2 ((distinct.filter _).imp fun ne e => ne (funext fun i => by simpa [D] using congrFun e i)))
    (List.forall_mem_map.2 fun S hS => ⟨(about S hS).1, (about S hS).2.1, by simp⟩)
    (List.forall_mem_map.2 fun S hS => (about S hS).2.2)
  rwa [List.length_map, len, hT.size] at this

end

/-- If a smaller set `T` flips the same detectors, then at most `waysFrom c l h` sets with `l` edges do. -/
private theorem repairs_le {σ l h : Nat} (hl : h < l) (more : l < g + h) (few : l + h < 2 * g) {c : Nat → Nat → Nat}
    (caps : ∀ s ≤ l + h, ∀ j, 1 ≤ j → j ≤ l → G.Cap s j (c s j)) (needs : G.Needs σ h) {T : Choice}
    (hT : G.Flips σ h T) {𝓢 : List Choice} (distinct : 𝓢.Nodup) (all : ∀ S ∈ 𝓢, G.Flips σ l S) :
    𝓢.length ≤ waysFrom c l h := by
  have hl := Nat.le_of_lt hl
  refine Nat.le_trans
    (length_le_classes (fun j S => G.size (fun i => S i ^^ T i) == l - h + 2 * (j + 1)) fun S hS => ?_)
    (tot_mono fun j hj => class_le girth hl more few caps hT (needs.tight hT) distinct all hj)
  have ne : S ≠ T := fun e => by have := (all S hS).size; rw [e, hT.size] at this; omega
  obtain ⟨_, j, hj, _, size⟩ := differ girth hl more few (all S hS) hT ne
  exact ⟨j, hj, beq_iff_eq.2 size⟩

/-- If fewer edges cannot flip the same detectors, then at most `least c l` sets with `l` edges do. -/
private theorem least_le {σ l : Nat} (small : l < g) {c : Nat → Nat → Nat}
    (caps : ∀ s ≤ 2 * l, ∀ j, 1 ≤ j → j ≤ l → G.Cap s j (c s j)) (needs : G.Needs σ l) {𝓢 : List Choice}
    (distinct : 𝓢.Nodup) (all : ∀ S ∈ 𝓢, G.Flips σ l S) : 𝓢.length ≤ least c l := by
  let R (j : Nat) (T S : Choice) : Bool := G.size (fun i => S i ^^ T i) == l - l + 2 * (j + 1)
  have each (j : Nat) (hj : j < l) (T : Choice) (hT : T ∈ 𝓢) :
      (𝓢.filter (R j T)).length ≤ fit (c (l - l + 2 * (j + 1))) (j + 1) 0 l :=
    class_le girth (Nat.le_refl l) (by omega) (by omega) (fun s hs => caps s (by omega)) (all T hT)
      (needs.tight (all T hT)) distinct all hj
  -- all others differ from `T` by a cycle
  have others (T : Choice) (hT : T ∈ 𝓢) : 𝓢.length - 1 ≤ tot l fun j => (𝓢.filter (R j T)).length := by
    clear each
    obtain ⟨A, B, rfl⟩ := List.append_of_mem hT
    have sub : (A ++ B).Sublist (A ++ T :: B) := (List.Sublist.refl A).append (List.sublist_cons_self T B)
    have some := length_le_classes (fun j => R j T) (n := l) (l := A ++ B) fun S hS => by
      have ne : S ≠ T := fun e => (List.nodup_cons.1 (List.perm_middle.nodup_iff.1 distinct)).1 (e ▸ hS)
      obtain ⟨_, j, hj, _, size⟩ :=
        differ girth (Nat.le_refl l) (by omega) (by omega) (all S (sub.subset hS)) (all T hT) ne
      exact ⟨j, hj, beq_iff_eq.2 size⟩
    have more := tot_mono fun j (_ : j < l) => (sub.filter (R j T)).length_le
    rw [List.length_append] at some
    rw [List.length_append, List.length_cons]; omega
  refine le_largest ?_ (Nat.le_trans (le_sum others) ?_)
  · match 𝓢 with
    | [] => exact Nat.zero_le _
    | T :: 𝓢 =>
      exact Nat.succ_le_succ (Nat.le_trans (others T (by simp)) (tot_mono fun j hj => each j hj T (by simp)))
  · rw [sum_tot]
    refine tot_mono fun j hj => ?_
    obtain ⟨k, e⟩ := even_pairs (R := R j) (fun T S => by simp only [R, Bool.xor_comm]) (fun T => by
      simp only [R, Bool.xor_self]
      rw [show G.size (fun _ => false) = 0 from size_quiet]; exact beq_false_of_ne (by omega)) 𝓢
    have sum := sum_le (each j hj)
    dsimp only; rw [e] at sum ⊢; omega

end

/-! ## The result -/

/-- Sets of edges, as lists. -/
private theorem exists_lists {w : Nat} {𝓕 : List Choice}
    (h : ∀ z ∈ 𝓕, (∀ i, z i = true → i < G.length) ∧ G.size z = w) :
    ∃ 𝓛 : List (List Nat), 𝓛.length = 𝓕.length ∧ (∀ F ∈ 𝓛, F.Nodup ∧ F.length = w) ∧
      ∀ z ∈ 𝓕, ∃ F ∈ 𝓛, z = picked F := by
  induction 𝓕 with
  | nil => exact ⟨[], rfl, by simp, by simp⟩
  | cons z 𝓕 ih =>
    rw [List.forall_mem_cons] at h
    obtain ⟨𝓛, len, ok, all⟩ := ih h.2
    obtain ⟨F, nodup, size, e⟩ := exists_picked h.1.1
    refine ⟨F :: 𝓛, by simp [len], List.forall_mem_cons.2 ⟨⟨nodup, size.trans h.1.2⟩, ok⟩,
      List.forall_mem_cons.2 ⟨⟨F, by simp, e⟩, fun z hz => ?_⟩⟩
    obtain ⟨F, hF, e⟩ := all z hz
    exact ⟨F, by simp [hF], e⟩

/-- **Few ways to close a cycle.**  No cycle has fewer than `g` edges, no detector has more than `d + 1` edges, and at
most `c s j` cycles with `s < 2 g` edges contain the same tight set of `j` edges.  Then at most `b` irreducible cycles
contain a given set and have exactly `l ≤ g` more edges. -/
theorem Closes.of_caps {g d l b : Nat} {c : Nat → Nat → Nat} (girth : ∀ z, G.Cycle z → g ≤ G.size z)
    (degree : ∀ c, (tot G.length fun j => ((G.detsAt j).testBit c).toNat) ≤ d + 1) (pos : 0 < g) (le : l ≤ g)
    (caps : ∀ s ≤ 2 * l, s < 2 * g → ∀ j, 1 ≤ j → j ≤ l → G.Cap s j (c s j)) (fewer : ∀ h < l, waysFrom c l h ≤ b)
    (equal : (if l < g then least c l else d * least c (l - 1)) ≤ b) : G.Closes l b := by
  intro U hU nodup
  -- the new edges of such a cycle flip the detectors that `U` violates
  let new (z : Choice) : Choice := fun i => z i ^^ picked U i
  let P (z : Choice) : Prop := G.Cycle z ∧ (∀ i ∈ U, z i = true) ∧ G.size z = U.length + l
  have about {z : Choice} (hz : P z) : G.Flips (G.syndrome (picked U)) l (new z) := by
    obtain ⟨hz, sub, len⟩ := hz
    have sub (i : Nat) (hi : picked U i = true) : z i = true := sub i (picked_iff.1 hi)
    have := size_without G sub
    have := size_picked nodup fun i hi => hz.inside i (sub i (picked_iff.2 hi))
    refine ⟨fun i hi => hz.inside i ?_, by rw [syndrome_xor, hz.closed, Nat.zero_xor], by simp only [new]; omega⟩
    have := sub i; cases h : z i <;> simp_all [new]
  have violated {z : Choice} (hz : P z) (some : 0 < l) : G.syndrome (picked U) ≠ 0 := fun closed => by
    obtain ⟨hz, sub, len⟩ := hz
    have := size_picked nodup fun i hi => hz.inside i (sub i hi)
    rcases hz.small (picked U) (fun i hi => sub i (picked_iff.1 hi)) closed with e | e
    · obtain ⟨u, hu⟩ := List.exists_mem_of_ne_nil U hU
      exact absurd (congrFun e u) (by simp [picked_iff.2 hu, quiet])
    · rw [e] at this; omega
  obtain ⟨𝓕, few, ok, all⟩ : ∃ 𝓕 : List Choice, 𝓕.length ≤ b ∧ (∀ z ∈ 𝓕, P z) ∧ ∀ z, P z → z ∈ 𝓕 := by
    refine exists_all fun 𝓕 distinct ok => ?_
    by_cases none : 𝓕 = []
    · simp [none]
    obtain ⟨z, hz⟩ := List.exists_mem_of_ne_nil 𝓕 none
    have hz := ok z hz
    obtain ⟨h, hl, needs, T, hT⟩ := exists_smallest (about hz)
    have distinct : (𝓕.map new).Nodup := List.pairwise_map.2 (distinct.imp fun ne e => ne (funext fun i => by
      have := congrFun e i; simpa [new] using this))
    have all : ∀ S ∈ 𝓕.map new, G.Flips (G.syndrome (picked U)) l S :=
      List.forall_mem_map.2 fun z hz => about (ok z hz)
    rw [← List.length_map new]
    by_cases less : h < l
    · have some : 0 < h := Nat.pos_of_ne_zero fun e => violated hz (by omega) (by
        obtain ⟨F, _, len, rfl⟩ := exists_picked hT.inside
        rw [hT.size, e, List.length_eq_zero_iff] at len
        rw [← hT.syndrome, len, syndrome_eq]; exact pick_quiet _)
      exact Nat.le_trans (repairs_le girth less (by omega) (by omega) (fun s hs => caps s (by omega) (by omega)) needs
        hT distinct all) (fewer h less)
    obtain rfl : h = l := by omega
    refine Nat.le_trans ?_ equal
    split
    · next small => exact least_le girth small (fun s hs => caps s hs (by omega)) needs distinct all
    next large =>
      -- each of the sets has one of at most `d` edges at some violated detector
      obtain ⟨r, hr⟩ := Nat.exists_testBit_of_ne_zero (violated hz (by omega))
      refine Nat.le_trans ?_ (Nat.mul_le_mul_right _ (others_le degree hr))
      rw [← Nat.mul_one (𝓕.map new).length]
      refine pairs_le (List.forall_mem_map.2 fun z hz => ?_) fun e he => ?_
      · obtain ⟨j, hj, chosen, unused, _, at_r⟩ := exists_free (s := ⟨U, fun _ => true⟩) nodup hr (ok z hz).1
          ⟨(ok z hz).2.1, fun _ _ => .inr rfl⟩
        have unused : picked U j = false := Bool.eq_false_iff.2 fun h => unused (picked_iff.1 h)
        refine List.length_pos_of_mem (a := j) (List.mem_filter.2 ⟨List.mem_filter.2 ⟨List.mem_range.2 hj, ?_⟩, ?_⟩)
        · simp [unused, at_r]
        · simp [new, chosen, unused]
      -- without this edge, they are smallest sets again
      have he : e < G.length := List.mem_range.1 (List.mem_filter.1 he).1
      rw [← List.length_map (turn e)]
      refine least_le girth (σ := G.syndrome (picked U) ^^^ G.syndrome (picked [e])) (by omega)
        (fun s hs j hj hjl => caps s (by omega) (by omega) j hj (by omega)) (fun k R hR => ?_)
        (List.pairwise_map.2 ((distinct.filter _).imp fun ne e' => ne (funext fun i => by
          simpa [turn] using congrFun e' i))) (List.forall_mem_map.2 fun S hS => ?_)
      · obtain ⟨k', le, hk, _⟩ := turn_flips hR he
        rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] at hk
        have := needs k' _ hk
        omega
      · obtain ⟨hS, has⟩ := List.mem_filter.1 hS
        obtain ⟨k, _, hk, len⟩ := turn_flips (all S hS) he
        rwa [show h - 1 = k by have := len has; omega]
  obtain ⟨𝓛, len, right, every⟩ := exists_lists fun z hz => ⟨(ok z hz).1.inside, (ok z hz).2.2⟩
  exact ⟨𝓛, len ▸ few, right, fun z hz sub len => every z (all z ⟨hz, sub, len⟩)⟩

end DecoderProof.Graph
namespace LerProof
open DecoderProof
variable {G : Graph}
variable {G : Graph}
end LerProof
