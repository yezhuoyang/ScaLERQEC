import LerProof.SoundCycles
import LerProof.Sums
/-!
# What the value of a search means

The result of a search is one number.  Each cycle that was found and each state where the search stopped adds a power of
`2 ^ 32` to it, and the exponent depends on the kind and the size of the result.  As long as there are fewer than `2 ^ 32` of
them no digit overflows, so the digits to the base `2 ^ 32` are the numbers of the results of each kind and size (`digits`).

Two things follow from these digits.  If there is no cycle with fewer than `g` edges among the results, then the graph has
none.  And the numbers of irreducible logical operators of each size are bounded by `countOf`: up to the size `W` the search
has found all of them, and a larger one continues a state where the search stopped.  The theorems at the end say this for a
search for all cycles, and for a search for the cycles through a given edge.
-/
namespace LerProof
open DecoderProof
open Graph
namespace Forest

/-! ## Digits -/

/-- A digit is a field of 32 bits. -/
private theorem digit_eq (v i : Nat) : digit v i = lane 32 v i := by rw [digit, lane, Nat.shiftRight_eq_div_pow]

/-- Digit `i` of a sum of powers tells how often the exponent `i` occurs, if there are not too many summands. -/
private theorem digit_powers {l : List Nat} (few : l.length < 2 ^ 32) (i : Nat) :
    digit (l.map fun j => 2 ^ (32 * j)).sum i = l.count i := by
  rw [digit_eq]
  induction l generalizing i with
  | nil => simp [lane]
  | cons j l ih =>
    have ih (i : Nat) := ih (by simp at few; omega) i
    have one (i : Nat) : lane 32 (2 ^ (32 * j)) i = if j = i then 1 else 0 := by
      have := lane_single (k := 32) (c := 1) (by decide) j i
      rw [Nat.shiftLeft_eq, Nat.one_mul] at this
      simp only [this, eq_comm]
    have sum (i : Nat) : lane 32 (2 ^ (32 * j)) i + lane 32 (l.map fun j => 2 ^ (32 * j)).sum i = (j :: l).count i := by
      rw [one, ih, List.count_cons, Nat.add_comm]; simp
    rw [List.map_cons, List.sum_cons, lane_add fun i => ?_, sum]
    rw [sum]; exact Nat.lt_of_le_of_lt List.count_le_length few

/-- The digits of a value are the numbers of the things that were found: first the cycles that flip an observable, then the
states where the search stopped, and last the other cycles. -/
theorem digits {G : Graph} {W : Nat} {s : State} {found : List (List Nat)} {stops : List State}
    (h : Explored G W s found stops) {v : Nat} (hv : worth G cycleAt (otherAt W) (stopAt W) found stops = v)
    (few : found.length + stops.length < 2 ^ 32) :
    (∀ w ≤ W, digit v w = (found.filter fun F => F.length == w && G.observables (picked F) != 0).length) ∧
    (∀ u ≤ W, digit v (W + 1 + u) = (stops.filter fun t => t.used.length == u).length) ∧
    (∀ w ≤ W, digit v (2 * W + 2 + w) = (found.filter fun F => F.length == w && G.observables (picked F) == 0).length) := by
  -- the digit at which each result is counted
  let a (F : List Nat) : Nat := if G.observables (picked F) = 0 then 2 * W + 2 + F.length else F.length
  let b (t : State) : Nat := W + 1 + t.used.length
  have value : v = ((found.map a ++ stops.map b).map fun j => 2 ^ (32 * j)).sum := by
    rw [← hv, worth, List.map_append, List.sum_append, List.map_map, List.map_map]
    congr 2
    exact List.map_congr_left fun F _ => by simp only [a, Function.comp]; split <;> rfl
  have all (i : Nat) : digit v i = (found.filter (a · == i)).length + (stops.filter (b · == i)).length := by
    rw [value, digit_powers (by simpa using few), List.count_append, List.count_eq_length_filter,
      List.count_eq_length_filter, List.filter_map, List.filter_map, List.length_map, List.length_map]; rfl
  have none₁ {i : Nat} (hi : ∀ F ∈ found, a F ≠ i) : (found.filter (a · == i)).length = 0 := by simpa using hi
  have none₂ {i : Nat} (hi : ∀ t ∈ stops, b t ≠ i) : (stops.filter (b · == i)).length = 0 := by simpa using hi
  refine ⟨fun w hw => ?_, fun u hu => ?_, fun w hw => ?_⟩
  · rw [all, none₂ fun t _ => by simp only [b]; omega, Nat.add_zero]
    congr 1
    refine List.filter_congr fun F hF => ?_
    have := (h.found_ok F hF).2
    by_cases o : G.observables (picked F) = 0 <;> rw [Bool.eq_iff_iff] <;> simp [a, o] <;> omega
  · rw [all, none₁ fun F hF => by have := (h.found_ok F hF).2; simp only [a]; split <;> omega, Nat.zero_add]
    congr 1
    exact List.filter_congr fun t _ => by simp only [b]; rw [Bool.eq_iff_iff]; simp
  · rw [all, none₂ fun t ht => by have := (h.stops_ok t ht).2.2; simp only [b]; omega, Nat.add_zero]
    congr 1
    refine List.filter_congr fun F hF => ?_
    have := (h.found_ok F hF).2
    by_cases o : G.observables (picked F) = 0 <;> rw [Bool.eq_iff_iff] <;> simp [a, o] <;> omega

/-! ## What follows from the digits -/

/-- A sum over a list, sorted by the sizes of its members. -/
private theorem sum_by_size {α : Type} (size : α → Nat) (f : Nat → Nat) {n : Nat} {l : List α} (h : ∀ a ∈ l, size a < n) :
    (l.map fun a => f (size a)).sum = tot n fun u => (l.filter fun a => size a == u).length * f u := by
  induction l with
  | nil => simp [tot_zero]
  | cons a l ih =>
    rw [List.forall_mem_cons] at h
    have one (u : Nat) : ((a :: l).filter fun a => size a == u).length * f u
        = (if u = size a then f u else 0) + (l.filter fun a => size a == u).length * f u := by
      by_cases e : u = size a
      · simp [e, Nat.add_mul, Nat.add_comm]
      · simp [e, Ne.symm e]
    rw [List.map_cons, List.sum_cons, ih h.2, funext one, tot_plus, tot_single h.1]

section
variable {X : Layout} {G : Graph} {s : State} {v n g : Nat}
  (h : Finds X G cycleAt (otherAt X.W) (stopAt X.W) s v n) (hn : n < 2 ^ 32)
include h hn

/-- If the value counts no cycle with fewer than `g` edges, then the state `s` allows none. -/
private theorem Finds.girth (hg : g ≤ X.W + 1) (none : girthOk X.W g v = true) {z : Choice} (hz : G.Cycle z)
    (allowed : s.Allows z) : g ≤ G.size z := by
  obtain ⟨found, stops, ex, value, len⟩ := h
  obtain ⟨cycles, _, others⟩ := digits ex value (by omega)
  refine ex.girth hg (fun F hF => Nat.le_of_not_lt fun lt => ?_) hz allowed
  simp only [girthOk, List.all_eq_true, List.mem_range, Bool.and_eq_true, beq_iff_eq] at none
  obtain ⟨none₁, none₂⟩ := none _ lt
  rw [cycles _ (by omega), List.length_eq_zero_iff, List.filter_eq_nil_iff] at none₁
  rw [others _ (by omega), List.length_eq_zero_iff, List.filter_eq_nil_iff] at none₂
  have := none₁ F hF
  have := none₂ F hF
  simp_all

/-- What the value tells about the irreducible logical operators that contain the used edges, if all other edges are free. -/
private theorem Finds.logical {l d : Nat} {b : Nat → Nat} (ways : ∀ r ≤ l, G.Closes r (b r))
    (degree : ∀ c, (tot G.length fun j => ((G.detsAt j).testBit c).toNat) ≤ d + 1)
    (all : ∀ i < G.length, i ∈ s.used ∨ s.free i = true) (w : Nat) :
    ∃ 𝓛 : List (List Nat), 𝓛.length ≤ countOf X.W l b d v w ∧ (∀ F ∈ 𝓛, F.Nodup ∧ F.length = w) ∧
      ∀ z, G.Logical z → (∀ i ∈ s.used, z i = true) → G.size z = w → ∃ F ∈ 𝓛, z = picked F := by
  obtain ⟨found, stops, ex, value, len⟩ := h
  obtain ⟨cycles, stopped, _⟩ := digits ex value (by omega)
  obtain ⟨𝓛, short, ok, mem⟩ := ex.logical ways degree all w
  refine ⟨𝓛, Nat.le_trans short (Nat.le_of_eq ?_), ok, mem⟩
  rw [countOf]
  split
  · rw [cycles w ‹_›]
  · rw [sum_by_size (fun t : State => t.used.length) (fun u => rest l b d (w - u))
      fun t ht => Nat.lt_succ_of_le (ex.stops_ok t ht).2.2]
    exact tot_congr fun u hu => by rw [stopped u (Nat.le_of_lt_succ hu)]

end

/-- What the value of a search for all cycles tells. -/
theorem atMost_of_search {X : Layout} {G : Graph} {v n g d : Nat}
    (h : Finds X G cycleAt (otherAt X.W) (stopAt X.W) ⟨[], fun i => decide (i < G.length)⟩ v n) (hn : n < 2 ^ 32)
    (hg : g ≤ X.W + 1) (girth : girthOk X.W g v = true)
    (degree : ∀ c, (tot G.length fun j => ((G.detsAt j).testBit c).toNat) ≤ d + 1) (w : Nat) :
    G.AtMost w (countOf X.W ((g - 1) / 2) (fun _ => 1) d v w) := by
  have girth (z : Choice) (hz : G.Cycle z) : g ≤ G.size z :=
    h.girth hn hg girth hz ⟨by simp, fun i hi => .inr (decide_eq_true (hz.inside i hi))⟩
  obtain ⟨𝓛, short, ok, mem⟩ := h.logical hn (fun _ => .one girth) degree (fun i hi => .inr (decide_eq_true hi)) w
  exact ⟨𝓛, short, ok, fun z hz hw => mem z hz (by simp) hw⟩

/-- What the value of a search from the edge `x` tells about the cycles through this edge. -/
theorem girth_of_search {X : Layout} {G : Graph} {x v n g : Nat}
    (h : Finds X G cycleAt (otherAt X.W) (stopAt X.W) ⟨[x], fun i => decide (i < G.length) && decide (i ≠ x)⟩ v n)
    (hn : n < 2 ^ 32) (hg : g ≤ X.W + 1) (girth : girthOk X.W g v = true) {z : Choice} (hz : G.Cycle z) (hx : z x = true) :
    g ≤ G.size z :=
  h.girth hn hg girth hz ⟨by simpa using hx, fun i hi => by have := hz.inside i hi; simp [this]; omega⟩

/-- What the value of a search from the edge `x` tells about the irreducible logical operators through this edge. -/
theorem through_of_search {X : Layout} {G : Graph} {x v n l d : Nat} {b : Nat → Nat}
    (h : Finds X G cycleAt (otherAt X.W) (stopAt X.W) ⟨[x], fun i => decide (i < G.length) && decide (i ≠ x)⟩ v n)
    (hn : n < 2 ^ 32) (ways : ∀ r ≤ l, G.Closes r (b r))
    (degree : ∀ c, (tot G.length fun j => ((G.detsAt j).testBit c).toNat) ≤ d + 1) (w : Nat) :
    G.Through x w (countOf X.W l b d v w) := by
  obtain ⟨𝓛, short, ok, mem⟩ := h.logical hn ways degree (fun i hi => by simp [hi]; omega) w
  exact ⟨𝓛, short, ok, fun z hz hx hw => mem z hz (by simpa using hx) hw⟩

end Forest
end LerProof
