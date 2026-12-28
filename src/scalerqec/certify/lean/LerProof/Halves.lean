import LerProof.Product
import LerProof.Union
import LerProof.SoundCycles
/-!
# Classes of half logical operators

The lightest logical operators of a quantum LDPC code with even distance `2 * h` consist of two halves with `h` symptoms
each.  The two halves have the same syndrome, so no decoder can tell them apart, and they have different observables, so a
decoder is wrong on one of them.  This file is about lists of such halves.

A *pattern* is a list of symptoms (marks).  A *group* is a list of patterns with the same observables, and a *class* is a
list of groups with the same syndrome.  `Graph.Classes` says what a sorted list of classes is.  A class with groups of the
sizes `c₁ … cₖ` and `t = c₁ + … + cₖ` adds

* `t - max cᵢ` to `every`: whatever a decoder answers for the syndrome of the class, it is wrong on so many patterns;
* `t - min cᵢ` to `cheapest`: a decoder that answers with the observables of one of the groups is wrong on at most so many;
* `t ^ 2 - (c₁ ^ 2 + … + cₖ ^ 2)` to `pairs`: the number of pairs of patterns of the class in different groups;
* `t` to `count`.

This file has the definitions and the lower bound for all decoders (`Graph.Classes.floor`).  `HalvesAbove` has the upper
bounds, and `SoundHalves` the test for the kernel.
-/
namespace LerProof
open DecoderProof

namespace Halves

/-- The number of patterns of a class. -/
def total (K : List (List (List Nat))) : Nat := (K.map List.length).sum

/-- The size of the largest group of a class. -/
def largest (K : List (List (List Nat))) : Nat := (K.map List.length).foldr max 0

/-- The size of the smallest group of a class. -/
def smallest (K : List (List (List Nat))) : Nat := (K.map List.length).foldr min (total K)

/-- Each decoder is wrong on at least so many of the patterns. -/
def every (𝓐 : List (List (List (List Nat)))) : Nat := (𝓐.map fun K => total K - largest K).sum

/-- A decoder that answers with the observables of some pattern of the class is wrong on at most so many of the patterns. -/
def cheapest (𝓐 : List (List (List (List Nat)))) : Nat := (𝓐.map fun K => total K - smallest K).sum

/-- The number of pairs of patterns of one class in different groups. -/
def pairs (𝓐 : List (List (List (List Nat)))) : Nat :=
  (𝓐.map fun K => total K ^ 2 - (K.map fun g => g.length ^ 2).sum).sum

/-- The number of patterns. -/
def count (𝓐 : List (List (List (List Nat)))) : Nat := (𝓐.map total).sum

/-- All patterns, in one list. -/
def flat (𝓐 : List (List (List (List Nat)))) : List (List Nat) := 𝓐.flatMap fun K => K.flatMap fun g => g

/-- The marks below `m` that belong to the window `t`. -/
def window (win : Nat → Nat) (m t : Nat) : List Nat := (List.range m).filter fun i => win i == t

end Halves

/-- **A sorted list of classes of patterns with `h` symptoms.**  The syndromes of the classes rise and lie between `lo` and
`hi`.  The groups of a class have different observables, and the patterns of a group are different.  The symptoms are
divided into windows by the labels `win`, and each class lies in one of the windows `0 … T - 1`. -/
structure _root_.DecoderProof.Graph.Classes (G : Graph) (h : Nat) (win : Nat → Nat) (T lo hi : Nat) (𝓐 : List (List (List (List Nat)))) :
    Prop where
  shape : ∀ K ∈ 𝓐, ∀ g ∈ K, ∀ a ∈ g, a.Nodup ∧ a.length = h ∧ ∀ i ∈ a, i < G.length
  window : ∀ K ∈ 𝓐, ∃ t < T, ∀ g ∈ K, ∀ a ∈ g, ∀ i ∈ a, win i = t
  range : ∀ K ∈ 𝓐, ∀ g ∈ K, ∀ a ∈ g, lo ≤ G.syndrome (picked a) ∧ G.syndrome (picked a) < hi
  rising : 𝓐.Pairwise fun K K' => ∀ g ∈ K, ∀ a ∈ g, ∀ g' ∈ K', ∀ b ∈ g', G.syndrome (picked a) < G.syndrome (picked b)
  same : ∀ K ∈ 𝓐, ∀ g ∈ K, ∀ a ∈ g, ∀ g' ∈ K, ∀ b ∈ g', G.syndrome (picked a) = G.syndrome (picked b)
  groups : ∀ K ∈ 𝓐, K.Pairwise fun g g' => ∀ a ∈ g, ∀ b ∈ g', G.observables (picked a) ≠ G.observables (picked b)
  alike : ∀ K ∈ 𝓐, ∀ g ∈ K, ∀ a ∈ g, ∀ b ∈ g, G.observables (picked a) = G.observables (picked b)
  different : ∀ K ∈ 𝓐, ∀ g ∈ K, g.Pairwise fun a b => picked a ≠ picked b

namespace Halves

/-! ## Sums over lists -/

/-- All pairs of an earlier and a later entry of a list. -/
def opairs {α : Type} : List α → List (α × α)
  | [] => []
  | a :: l => l.map (a, ·) ++ opairs l

theorem mem_opairs {α : Type} {l : List α} {p : α × α} (h : p ∈ opairs l) : p.1 ∈ l ∧ p.2 ∈ l := by
  induction l with
  | nil => cases h
  | cons a l ih =>
    rw [opairs, List.mem_append, List.mem_map] at h
    rcases h with ⟨b, hb, rfl⟩ | h
    · exact ⟨List.mem_cons_self, List.mem_cons_of_mem a hb⟩
    · exact ⟨List.mem_cons_of_mem a (ih h).1, List.mem_cons_of_mem a (ih h).2⟩

theorem opairs_of_pairwise {α : Type} {R : α → α → Prop} {l : List α} (h : l.Pairwise R) : ∀ p ∈ opairs l, R p.1 p.2 := by
  induction l with
  | nil => exact nofun
  | cons a l ih =>
    obtain ⟨first, rest⟩ := List.pairwise_cons.1 h
    intro p hp
    rw [opairs, List.mem_append, List.mem_map] at hp
    rcases hp with ⟨b, hb, rfl⟩ | hp
    · exact first b hb
    · exact ih rest p hp

theorem length_opairs {α : Type} (l : List α) : 2 * (opairs l).length + l.length = l.length * l.length := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    simp only [opairs, List.length_append, List.length_map, List.length_cons, Nat.add_mul, Nat.mul_add, Nat.mul_one,
      Nat.one_mul]
    generalize l.length * l.length = s at *
    omega

/-- A sum of at most `n` terms that are at most `c`. -/
theorem rsum_le_length {α : Type} {l : List α} {f : α → Rat} {c : Rat} (h : ∀ a ∈ l, f a ≤ c) :
    rsum l f ≤ (l.length : Rat) * c := by
  induction l with
  | nil => simp [Rat.zero_mul]
  | cons a l ih =>
    have := h a (by simp)
    have := ih fun b hb => h b (by simp [hb])
    rw [rsum_cons, List.length_cons, Rat.natCast_add]; grind

/-- A sum of whole numbers. -/
theorem rsum_natCast {α : Type} (l : List α) (f : α → Nat) : rsum l (fun a => (f a : Rat)) = ((l.map f).sum : Nat) := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [rsum_cons, ih, List.map_cons, List.sum_cons, Rat.natCast_add]

/-- The number of entries with a property, as a sum. -/
theorem rsum_ind {α : Type} (l : List α) (p : α → Bool) :
    rsum l (fun a => ind (p a = true)) = ((l.filter p).length : Nat) := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [rsum_cons, ih, List.filter_cons]
    cases h : p a
    · rw [ind_false (by simp)]; simp [Rat.zero_add]
    · rw [ind_true rfl]; simp only [if_true, List.length_cons, Rat.natCast_add]; grind

/-- **Inclusion and exclusion.**  If one of the numbers `x a`, which are zero or one, is one, then one is at least their sum
less the sum of the products of pairs. -/
private theorem bonferroni {α : Type} (l : List α) (x : α → Rat) (h : ∀ a ∈ l, x a = 0 ∨ x a = 1) :
    0 ≤ rsum (opairs l) (fun p => x p.1 * x p.2) ∧ rsum l x - rsum (opairs l) (fun p => x p.1 * x p.2) ≤ 1 := by
  induction l with
  | nil => exact ⟨Rat.le_refl, by simp only [opairs, rsum_nil]; grind⟩
  | cons a l ih =>
    obtain ⟨pos, le⟩ := ih fun b hb => h b (List.mem_cons_of_mem a hb)
    have sum : 0 ≤ rsum l x := rsum_nonneg fun b hb => by
      rcases h b (List.mem_cons_of_mem a hb) with e | e <;> rw [e] <;> decide
    have split : rsum (opairs (a :: l)) (fun p => x p.1 * x p.2) = x a * rsum l x + rsum (opairs l) fun p =>
        x p.1 * x p.2 := by
      rw [opairs, rsum_append, rsum_map, ← rsum_mul]
    rw [split, rsum_cons]
    rcases h a List.mem_cons_self with e | e <;> rw [e] <;> constructor <;> grind

/-! ## What a class costs each decoder -/

theorem total_cons (g : List (List Nat)) (K : List (List (List Nat))) : total (g :: K) = g.length + total K := by
  simp [total]

theorem total_eq_zero {K : List (List (List Nat))} (h : ∀ g ∈ K, g = []) : total K = 0 := by
  induction K with
  | nil => rfl
  | cons g K ih => rw [total_cons, ih fun g' hg' => h g' (List.mem_cons_of_mem g hg'), h g List.mem_cons_self]; rfl

theorem largest_cons (g : List (List Nat)) (K : List (List (List Nat))) : largest (g :: K) = max g.length (largest K) := by
  simp [largest]

theorem length_le_largest {g : List (List Nat)} {K : List (List (List Nat))} (h : g ∈ K) : g.length ≤ largest K := by
  induction K with
  | nil => cases h
  | cons g' K ih =>
    rw [largest_cons]
    rcases List.mem_cons.1 h with rfl | h
    · exact Nat.le_max_left ..
    · exact Nat.le_trans (ih h) (Nat.le_max_right ..)

/-- **The loss of a class.**  The groups have different values `o`.  Whatever the value `v` is, all patterns but those of
one group have another value. -/
theorem total_le_loss {o : List Nat → Nat} (v : Nat) {K : List (List (List Nat))}
    (groups : K.Pairwise fun g g' => ∀ a ∈ g, ∀ b ∈ g', o a ≠ o b) (alike : ∀ g ∈ K, ∀ a ∈ g, ∀ b ∈ g, o a = o b) :
    total K ≤ (K.map fun g => (g.filter fun a => decide (o a ≠ v)).length).sum + largest K := by
  induction K with
  | nil => exact Nat.zero_le _
  | cons g K ih =>
    obtain ⟨first, rest⟩ := List.pairwise_cons.1 groups
    have ih := ih rest fun g' hg' => alike g' (List.mem_cons_of_mem g hg')
    rw [total_cons, largest_cons, List.map_cons, List.sum_cons]
    by_cases hit : ∃ a ∈ g, o a = v
    · obtain ⟨a, ha, e⟩ := hit
      -- no other group has this value
      have all : (K.map fun g => (g.filter fun a => decide (o a ≠ v)).length).sum = total K := by
        rw [total]
        congr 1
        refine List.map_congr_left fun g' hg' => ?_
        rw [List.filter_eq_self.2 fun b hb => by simpa using fun e' => first g' hg' a ha b hb (e.trans e'.symm)]
      have := Nat.le_max_left g.length (largest K)
      omega
    · have all : (g.filter fun a => decide (o a ≠ v)).length = g.length := by
        rw [List.filter_eq_self.2 fun b hb => by simpa using fun e => hit ⟨b, hb, e⟩]
      have := Nat.le_max_right g.length (largest K)
      omega

/-! ## The floor: what each decoder loses

The symptoms are independent.  Look at one pattern `a` and at the window `Γ` in which it lies.  The event "the symptoms of
`Γ` that have occurred are exactly those of `a`" has a probability that is a product, and it is independent of what happens
outside of `Γ`.  If the symptoms outside are fixed, the decoder sees the same syndrome for all patterns of one class, so it
is wrong on all its groups but one.  Events for different windows can occur together; inclusion and exclusion takes care of
this.
-/

section floor
variable {G : Graph} {h T lo hi : Nat} {win : Nat → Nat} {𝓐 : List (List (List (List Nat)))}

theorem mem_window {win : Nat → Nat} {m t i : Nat} : i ∈ window win m t ↔ i < m ∧ win i = t := by simp [window]

theorem nodup_window (win : Nat → Nat) (m t : Nat) : (window win m t).Nodup := List.nodup_range.sublist List.filter_sublist

/-- The marks of a choice outside of the window `t`. -/
def off (win : Nat → Nat) (t : Nat) (y : Choice) : Choice := fun i => y i && !(win i == t)

/-- The symptoms in the window of the pattern `a` that have occurred are exactly those of `a`. -/
private noncomputable def seen (win : Nat → Nat) (m : Nat) (a : List Nat) (y : Choice) : Rat :=
  ind (∀ i ∈ window win m (win (a.headD 0)), y i = picked a i)

/-- The decoder is wrong if the pattern `a` occurs in its window, together with the symptoms of `y` outside of it. -/
private noncomputable def wrong (G : Graph) (win : Nat → Nat) (D : Nat → Nat) (a : List Nat) (y : Choice) : Rat :=
  ind (D (G.syndrome (picked a) ^^^ G.syndrome (off win (win (a.headD 0)) y))
    ≠ G.observables (picked a) ^^^ G.observables (off win (win (a.headD 0)) y))

private theorem picked_iff {F : List Nat} {i : Nat} : picked F i = true ↔ i ∈ F := List.contains_iff_mem

/-- What is known about each pattern of the list. -/
private theorem fact (H : G.Classes h win T lo hi 𝓐) (pos : 0 < h) {a : List Nat} (ha : a ∈ flat 𝓐) :
    a.Nodup ∧ a.length = h ∧ (∀ i ∈ a, i < G.length ∧ win i = win (a.headD 0)) ∧ win (a.headD 0) < T := by
  simp only [flat, List.mem_flatMap] at ha
  obtain ⟨K, hK, g, hg, ha⟩ := ha
  obtain ⟨nodup, len, inside⟩ := H.shape K hK g hg a ha
  obtain ⟨t, ht, all⟩ := H.window K hK
  have all := all g hg a ha
  cases a with
  | nil => exact absurd len (by simpa using Nat.ne_of_lt pos)
  | cons i a =>
    have first : win i = t := all i List.mem_cons_self
    exact ⟨nodup, len, fun j hj => ⟨inside j hj, (all j hj).trans first.symm⟩, by simpa [first] using ht⟩

/-- The product of the probabilities for a pattern in a window in which all symptoms have the probability `p`. -/
private theorem wgt_window {π : Nat → Rat} {p : Rat} {L a : List Nat} (uniform : ∀ i ∈ L, π i = p) (hL : L.Nodup)
    (nodup : a.Nodup) (inside : ∀ i ∈ a, i ∈ L) :
    wgt (fun i => if picked a i then π i else 1 - π i) L = p ^ a.length * (1 - p) ^ (L.length - a.length) := by
  have two : ∀ L : List Nat, (∀ i ∈ L, π i = p) → wgt (fun i => if picked a i then π i else 1 - π i) L
      = p ^ (L.filter (picked a)).length * (1 - p) ^ (L.length - (L.filter (picked a)).length) := by
    intro L uniform
    induction L with
    | nil => simp [wgt, Rat.pow_zero, Rat.mul_one]
    | cons i L ih =>
      have ih := ih fun j hj => uniform j (List.mem_cons_of_mem i hj)
      have le := List.length_filter_le (picked a) L
      rw [wgt, ih, uniform i List.mem_cons_self, List.filter_cons]
      cases picked a i
      · rw [if_neg (by simp), if_neg (by simp), List.length_cons, show L.length + 1 - (L.filter (picked a)).length
          = L.length - (L.filter (picked a)).length + 1 by omega, Rat.pow_succ]
        grind
      · rw [if_pos rfl, if_pos rfl, List.length_cons, List.length_cons, Nat.add_sub_add_right, Rat.pow_succ]
        grind
  have same : (L.filter (picked a)).length = a.length :=
    ((List.perm_ext_iff_of_nodup (hL.sublist List.filter_sublist) nodup).2 fun i => by
      rw [List.mem_filter, picked_iff]; exact ⟨fun h => h.2, fun h => ⟨inside i h, h⟩⟩).length_eq
  rw [two L uniform, same]

/-- If a pattern is seen in its window, the syndrome and the observables are those of the pattern and of the rest. -/
private theorem split_of_seen {a : List Nat} {t : Nat} {y : Choice} (inside : ∀ i ∈ a, i < G.length ∧ win i = t)
    (shows : ∀ i ∈ window win G.length t, y i = picked a i) :
    G.syndrome y = G.syndrome (picked a) ^^^ G.syndrome (off win t y) ∧
      G.observables y = G.observables (picked a) ^^^ G.observables (off win t y) := by
  have agree : ∀ i < G.length, y i = (picked a i ^^ off win t y i) := by
    intro i hi
    by_cases e : win i = t
    · rw [shows i (mem_window.2 ⟨hi, e⟩)]; simp [off, e]
    · have : picked a i = false := Bool.eq_false_iff.2 fun h => e (inside i (picked_iff.1 h)).2
      simp [off, e, this]
  rw [← Graph.syndrome_xor, ← Graph.observables_xor, Graph.syndrome_eq, Graph.syndrome_eq, Graph.observables_eq,
    Graph.observables_eq]
  exact ⟨pick_congr fun i hi => agree i (by simpa using hi), pick_congr fun i hi => agree i (by simpa using hi)⟩

private theorem seen_wrong {a : List Nat} (inside : ∀ i ∈ a, i < G.length ∧ win i = win (a.headD 0)) (D : Nat → Nat)
    (y : Choice) : seen win G.length a y * ind (D (G.syndrome y) ≠ G.observables y)
      = seen win G.length a y * wrong G win D a y := by
  by_cases shows : ∀ i ∈ window win G.length (win (a.headD 0)), y i = picked a i
  · obtain ⟨e₁, e₂⟩ := split_of_seen inside shows
    rw [wrong, e₁, e₂]
  · rw [seen, ind_false shows, Rat.zero_mul, Rat.zero_mul]

/-- Two different patterns in the same window are not seen together. -/
private theorem seen_seen {a b : List Nat} {m : Nat} (ha : ∀ i ∈ a, i < m ∧ win i = win (a.headD 0))
    (hb : ∀ i ∈ b, i < m ∧ win i = win (b.headD 0)) (same : win (a.headD 0) = win (b.headD 0))
    (ne : picked a ≠ picked b) (y : Choice) : seen win m a y * seen win m b y = 0 := by
  by_cases both : (∀ i ∈ window win m (win (a.headD 0)), y i = picked a i) ∧
      ∀ i ∈ window win m (win (b.headD 0)), y i = picked b i
  · refine absurd (funext fun i => ?_) ne
    by_cases hi : i ∈ window win m (win (a.headD 0))
    · rw [← both.1 i hi, both.2 i (same ▸ hi)]
    · have na : picked a i = false := Bool.eq_false_iff.2 fun h => hi (mem_window.2 (ha i (picked_iff.1 h)))
      have nb : picked b i = false :=
        Bool.eq_false_iff.2 fun h => hi (mem_window.2 (same ▸ hb i (picked_iff.1 h)))
      rw [na, nb]
  · rw [seen, seen]
    rcases Classical.not_and_iff_not_or_not.1 both with h | h <;> rw [ind_false h] <;> simp [Rat.zero_mul, Rat.mul_zero]

private theorem off_put {t i : Nat} (hi : win i = t) (y : Choice) (c : Bool) : off win t (put y i c) = off win t y :=
  funext fun j => by
    by_cases e : j = i
    · subst e; simp [off, hi]
    · simp [off, put, e]

section law
variable {E : (Choice → Rat) → Rat} {π : Nat → Rat} (law : Product E π) {p : Rat} {n : Nat}
  (uniform : ∀ i < G.length, win i < T → π i = p) (sizes : ∀ t < T, (window win G.length t).length = n)
include law uniform sizes

omit law in
private theorem weight_eq {a : List Nat} (nodup : a.Nodup) (inside : ∀ i ∈ a, i < G.length ∧ win i = win (a.headD 0))
    (small : win (a.headD 0) < T) :
    wgt (fun i => if picked a i then π i else 1 - π i) (window win G.length (win (a.headD 0)))
      = p ^ a.length * (1 - p) ^ (n - a.length) := by
  have same : ∀ i ∈ window win G.length (win (a.headD 0)), π i = p := fun i hi => by
    obtain ⟨lt, e⟩ := mem_window.1 hi
    exact uniform i lt (by rw [e]; exact small)
  rw [wgt_window same (nodup_window ..) nodup fun i hi => mem_window.2 (inside i hi), sizes _ small]

private theorem E_seen_wrong {a : List Nat} (nodup : a.Nodup) (inside : ∀ i ∈ a, i < G.length ∧ win i = win (a.headD 0))
    (small : win (a.headD 0) < T) (D : Nat → Nat) :
    E (fun y => seen win G.length a y * wrong G win D a y) = p ^ a.length * (1 - p) ^ (n - a.length) * E
        (wrong G win D a) := by
  rw [← weight_eq uniform sizes nodup inside small]
  exact law.exactly (nodup_window ..) (picked a) fun i hi y c => by
    rw [wrong, wrong, off_put (mem_window.1 hi).2]

private theorem E_seen {a : List Nat} (nodup : a.Nodup) (inside : ∀ i ∈ a, i < G.length ∧ win i = win (a.headD 0))
    (small : win (a.headD 0) < T) : E (seen win G.length a) = p ^ a.length * (1 - p) ^ (n - a.length) := by
  have := law.exactly (nodup_window win G.length (win (a.headD 0))) (picked a) (G := fun _ => 1) fun _ _ _ _ => rfl
  rw [law.one, Rat.mul_one, weight_eq uniform sizes nodup inside small] at this
  rw [← this]
  exact congrArg E (funext fun y => (Rat.mul_one _).symm)

private theorem E_seen_seen {a b : List Nat} (na : a.Nodup) (ha : ∀ i ∈ a, i < G.length ∧ win i = win (a.headD 0))
    (sa : win (a.headD 0) < T) (nb : b.Nodup) (hb : ∀ i ∈ b, i < G.length ∧ win i = win (b.headD 0))
    (sb : win (b.headD 0) < T) (ne : win (a.headD 0) ≠ win (b.headD 0)) :
    E (fun y => seen win G.length a y * seen win G.length b y)
      = p ^ a.length * (1 - p) ^ (n - a.length) * (p ^ b.length * (1 - p) ^ (n - b.length)) := by
  rw [← weight_eq uniform sizes na ha sa, ← E_seen law uniform sizes nb hb sb]
  refine law.exactly (nodup_window ..) (picked a) fun i hi y c => ?_
  rw [seen, seen]
  refine congrArg ind (propext (forall_congr' fun j => forall_congr' fun hj => ?_))
  have : j ≠ i := fun e => ne ((mem_window.1 hi).2.symm.trans (e ▸ (mem_window.1 hj).2))
  simp [put, this]

end law

private theorem ne_xor_iff (d o l : Nat) : d ≠ o ^^^ l ↔ o ≠ d ^^^ l := by
  constructor <;> intro h e <;> refine h ?_ <;> rw [e, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

/-- Whatever happens, the decoder would be wrong on so many of the patterns. -/
private theorem every_le_wrong (H : G.Classes h win T lo hi 𝓐) (pos : 0 < h) (D : Nat → Nat) (y : Choice) :
    ((every 𝓐 : Nat) : Rat) ≤ rsum (flat 𝓐) fun a => wrong G win D a y := by
  rw [flat, rsum_flatMap, every, ← rsum_natCast]
  refine rsum_le fun K hK => ?_
  rw [rsum_flatMap]
  by_cases some : ∃ g ∈ K, ∃ a, a ∈ g
  · obtain ⟨g₀, hg₀, a₀, ha₀⟩ := some
    obtain ⟨t, -, window⟩ := H.window K hK
    -- the window of each pattern of the class
    have label : ∀ g ∈ K, ∀ a ∈ g, win (a.headD 0) = t := by
      intro g hg a ha
      have len := (H.shape K hK g hg a ha).2.1
      cases a with
      | nil => exact absurd len (by simpa using Nat.ne_of_lt pos)
      | cons i a => exact window g hg _ ha i List.mem_cons_self
    let v := D (G.syndrome (picked a₀) ^^^ G.syndrome (off win t y)) ^^^ G.observables (off win t y)
    have one : ∀ g ∈ K, rsum g (fun a => wrong G win D a y)
        = (((g.filter fun a => decide (G.observables (picked a) ≠ v)).length : Nat) : Rat) := by
      intro g hg
      rw [← rsum_ind]
      refine rsum_congr fun a ha => ?_
      rw [wrong, label g hg a ha, H.same K hK g hg a ha g₀ hg₀ a₀ ha₀]
      exact congrArg ind (propext ((ne_xor_iff ..).trans (by simp [v])))
    rw [rsum_congr one, rsum_natCast]
    have := total_le_loss v (H.groups K hK) (H.alike K hK)
    exact Rat.natCast_le_natCast.2 (by omega)
  · have none : total K = 0 := total_eq_zero fun g hg => by
      cases g with
      | nil => rfl
      | cons a g => exact absurd ⟨_, hg, a, List.mem_cons_self⟩ some
    rw [none, Nat.zero_sub]
    exact rsum_nonneg fun g _ => rsum_nonneg fun a _ => ind_nonneg _

/-- Different patterns of the list are different sets. -/
theorem flat_pairwise (H : G.Classes h win T lo hi 𝓐) : (flat 𝓐).Pairwise fun a b => picked a ≠ picked b := by
  rw [flat, List.pairwise_flatMap]
  refine ⟨fun K hK => ?_, H.rising.imp fun {K K'} lt a ha b hb e => ?_⟩
  · rw [List.pairwise_flatMap]
    exact ⟨H.different K hK, (H.groups K hK).imp fun {g g'} ne a ha b hb e => ne a ha b hb (by rw [e])⟩
  · obtain ⟨g, hg, ha⟩ := List.mem_flatMap.1 ha
    obtain ⟨g', hg', hb⟩ := List.mem_flatMap.1 hb
    exact Nat.ne_of_lt (lt g hg a ha g' hg' b hb) (by rw [e])

theorem length_flat (𝓐 : List (List (List (List Nat)))) : (flat 𝓐).length = count 𝓐 := by
  simp only [flat, count, List.length_flatMap]; rfl

open DecoderProof.Graph in
/-- **The floor for every decoder.**  The symptoms are independent (`Product`), all symptoms in the windows have the same
probability `p`, and all windows have `n` symptoms.  The patterns of the list have `h` symptoms, and each class lies in one
window.  Then every decoder fails at least with the probability that one of the patterns occurs in its window, and the
decoder is wrong for it, which is `p ^ h * (1 - p) ^ (n - h)` for `every 𝓐` patterns, less the probability that two patterns
occur in different windows. -/
theorem _root_.DecoderProof.Graph.Classes.floor (H : G.Classes h win T lo hi 𝓐) (pos : 0 < h) {E : (Choice → Rat) → Rat}
    {π : Nat → Rat} (law : Product E π) {p : Rat} {n : Nat} (hp₀ : 0 ≤ p) (hp₁ : p ≤ 1)
    (uniform : ∀ i < G.length, win i < T → π i = p) (sizes : ∀ t < T, (window win G.length t).length = n) (D : Nat → Nat) :
    p ^ h * (1 - p) ^ (n - h) * every 𝓐 - (if T ≤ 1 then 0 else (p ^ h * (1 - p) ^ (n - h) * count 𝓐) ^ 2 / 2)
      ≤ E fun y => ind (D (G.syndrome y) ≠ G.observables y) := by
  generalize hω : p ^ h * (1 - p) ^ (n - h) = ω
  have ω0 : 0 ≤ ω := hω ▸ Rat.mul_nonneg (Rat.pow_nonneg hp₀) (Rat.pow_nonneg (by grind))
  have fact := fun a ha => fact H pos (a := a) ha
  -- what happens for one choice of symptoms
  have point (y : Choice) : rsum (flat 𝓐) (fun a => seen win G.length a y * wrong G win D a y)
      - rsum (opairs (flat 𝓐)) (fun p => if win (p.1.headD 0) = win (p.2.headD 0) then 0
          else seen win G.length p.1 y * seen win G.length p.2 y) ≤ ind (D (G.syndrome y) ≠ G.observables y) := by
    let x (a : List Nat) : Rat := seen win G.length a y * ind (D (G.syndrome y) ≠ G.observables y)
    have first : rsum (flat 𝓐) (fun a => seen win G.length a y * wrong G win D a y) = rsum (flat 𝓐) x :=
      rsum_congr fun a ha => (seen_wrong (fact a ha).2.2.1 D y).symm
    have zero_one (a : List Nat) : x a = 0 ∨ x a = 1 := by
      show seen win G.length a y * ind _ = 0 ∨ seen win G.length a y * ind _ = 1
      rw [seen, ind, ind]; split <;> split <;> simp [Rat.mul_zero, Rat.mul_one]
    have second : rsum (opairs (flat 𝓐)) (fun p => x p.1 * x p.2) ≤ rsum (opairs (flat 𝓐))
        (fun p => if win (p.1.headD 0) = win (p.2.headD 0) then 0 else seen win G.length p.1 y * seen win
            G.length p.2 y) := by
      refine rsum_le fun p hp => ?_
      obtain ⟨h₁, h₂⟩ := mem_opairs hp
      have s₁ : 0 ≤ seen win G.length p.1 y := ind_nonneg _
      have s₂ : 0 ≤ seen win G.length p.2 y := ind_nonneg _
      have i₀ := ind_nonneg (D (G.syndrome y) ≠ G.observables y)
      have i₁ := ind_le_one (D (G.syndrome y) ≠ G.observables y)
      have both : seen win G.length p.1 y * ind (D (G.syndrome y) ≠ G.observables y)
          * (seen win G.length p.2 y * ind (D (G.syndrome y) ≠ G.observables y))
          ≤ seen win G.length p.1 y * seen win G.length p.2 y := by
        have a := Rat.mul_le_mul_of_nonneg_left i₁ s₁
        have b := Rat.mul_le_mul_of_nonneg_left i₁ s₂
        have c := Rat.mul_le_mul_of_nonneg_left b (Rat.mul_nonneg s₁ i₀)
        have d := Rat.mul_le_mul_of_nonneg_right a s₂
        grind
      split
      · next same =>
        rw [← seen_seen (fact _ h₁).2.2.1 (fact _ h₂).2.2.1 same (opairs_of_pairwise (flat_pairwise H) p hp) y]
        exact both
      · exact both
    obtain ⟨pos, le⟩ := bonferroni (flat 𝓐) x fun a _ => zero_one a
    rw [first]
    by_cases err : D (G.syndrome y) ≠ G.observables y
    · rw [ind_true err]; grind
    · have none : rsum (flat 𝓐) x = 0 := by
        rw [← rsum_zero (flat 𝓐)]
        exact rsum_congr fun a _ => by show seen win G.length a y * ind _ = 0; rw [ind_false err, Rat.mul_zero]
      rw [ind_false err, none]; grind
  have main := law.mono point
  rw [law.sub, law.sum, law.sum] at main
  -- the first sum
  have first : rsum (flat 𝓐) (fun a => E fun y => seen win G.length a y * wrong G win D a y)
      = ω * E fun y => rsum (flat 𝓐) fun a => wrong G win D a y := by
    rw [law.sum, ← rsum_mul]
    refine rsum_congr fun a ha => ?_
    obtain ⟨nodup, len, inside, small⟩ := fact a ha
    rw [E_seen_wrong law uniform sizes nodup inside small, len, hω]
  have low : ω * every 𝓐 ≤ ω * E fun y => rsum (flat 𝓐) fun a => wrong G win D a y := by
    have := law.mono (every_le_wrong H pos D)
    rw [law.const] at this
    exact Rat.mul_le_mul_of_nonneg_left this ω0
  -- the second sum
  have term : ∀ p ∈ opairs (flat 𝓐), (E fun y => if win (p.1.headD 0) = win (p.2.headD 0) then 0
      else seen win G.length p.1 y * seen win G.length p.2 y) = if win (p.1.headD 0) = win (p.2.headD 0) then
          0 else ω * ω := by
    intro p hp
    obtain ⟨h₁, h₂⟩ := mem_opairs hp
    obtain ⟨n₁, l₁, i₁, s₁⟩ := fact _ h₁
    obtain ⟨n₂, l₂, i₂, s₂⟩ := fact _ h₂
    split
    · exact law.zero
    · next ne => rw [E_seen_seen law uniform sizes n₁ i₁ s₁ n₂ i₂ s₂ ne, l₁, l₂, hω]
  have second : rsum (opairs (flat 𝓐)) (fun p => E fun y => if win (p.1.headD 0) = win (p.2.headD 0) then 0
      else seen win G.length p.1 y * seen win G.length p.2 y) ≤ if T ≤ 1 then 0 else (ω * count 𝓐) ^ 2 / 2 := by
    rw [rsum_congr term]
    split
    · next one =>
      have zero : rsum (opairs (flat 𝓐)) (fun p => if win (p.1.headD 0) = win (p.2.headD 0) then 0 else ω * ω) = 0 := by
        refine (rsum_congr fun p hp => ?_).trans (rsum_zero _)
        obtain ⟨h₁, h₂⟩ := mem_opairs hp
        have := (fact _ h₁).2.2.2
        have := (fact _ h₂).2.2.2
        exact if_pos (by omega)
      rw [zero]; exact Rat.le_refl
    · have sq : 0 ≤ ω * ω := Rat.mul_nonneg ω0 ω0
      have most := rsum_le_length (l := opairs (flat 𝓐)) (c := ω * ω)
        (f := fun p => if win (p.1.headD 0) = win (p.2.headD 0) then 0 else ω * ω) fun p _ => by split <;> grind
      have len : (2 : Rat) * ((opairs (flat 𝓐)).length : Nat) ≤ ((count 𝓐 : Nat) : Rat) * (count 𝓐 : Nat) := by
        have := length_opairs (flat 𝓐)
        rw [length_flat] at this
        rw [← Rat.natCast_mul, show (2 : Rat) = ((2 : Nat) : Rat) from rfl, ← Rat.natCast_mul]
        exact Rat.natCast_le_natCast.2 (by omega)
      have := Rat.mul_le_mul_of_nonneg_right len sq
      rw [Rat.pow_succ, Rat.pow_succ, Rat.pow_zero, Rat.one_mul]
      grind
  grind

end floor

end Halves
end LerProof
