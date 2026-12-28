import DecoderProof.Eliminate
/-!
# The steps of a search with a stack

What each turn of the one loop of `Fewest(K, q)` does to its invariants.  At level `j` the edges `e[j + 1], …, e[m]` are chosen, so `j` more may come.  `x` is
the set of the chosen edges, and `t` is what is left of the syndrome `s`.  `v[j]` is the detector whose edges are tried, and `nx[j]` is the first one that
has not been tried.  A turn puts an edge in (`push`), takes one out (`pop`), or starts again with one edge more (`pass`).

Nothing here depends on how many errors there are: `m`, `j` and the number of levels `k` are variables.
-/
namespace DecoderProof.IR.Named.Levels
open Table BitRows Eliminate

variable {B : Board} {x t s : Nat → Bool} {e v nx todo : Nat → Nat} {T : Choice} {at' a b c d g h i j k m n p r u q K E D W most rest : Nat}

/-! ## Sums -/

section
variable {l : List Nat} {f g : Nat → Nat}

theorem sum_zero (h : ∀ d ∈ l, f d = 0) : sumAll l f = 0 := by
  induction l with
  | nil => rfl
  | cons d l ih => rw [sumAll_cons, h d (.head _), ih fun e i => h e (.tail _ i)]

theorem sum_congr (h : ∀ d ∈ l, f d = g d) : sumAll l f = sumAll l g := by
  induction l with
  | nil => rfl
  | cons d l ih => rw [sumAll_cons, sumAll_cons, h d (.head _), ih fun e i => h e (.tail _ i)]

theorem sum_mono (h : ∀ d ∈ l, f d ≤ g d) : sumAll l f ≤ sumAll l g := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons d l ih => rw [sumAll_cons, sumAll_cons]; exact Nat.add_le_add (h d (.head _)) (ih fun e i => h e (.tail _ i))

theorem sum_plus : (sumAll l fun d => f d + g d) = sumAll l f + sumAll l g := by
  induction l with
  | nil => rfl
  | cons d l ih => rw [sumAll_cons, sumAll_cons, sumAll_cons, ih]; omega

theorem sum_times : (sumAll l fun d => k * f d) = k * sumAll l f := by
  induction l with
  | nil => rfl
  | cons d l ih => rw [sumAll_cons, sumAll_cons, ih, Nat.mul_add]

theorem sum_swap {f : Nat → Nat → Nat} (l m : List Nat) : (sumAll l fun i => sumAll m (f i)) = sumAll m fun j => sumAll l fun i => f i j := by
  induction l with
  | nil => exact (sum_zero fun _ _ => rfl).symm
  | cons d l ih => simp only [sumAll_cons, ih, sum_plus]

theorem sum_filter {p : Nat → Bool} : sumAll (l.filter p) f = sumAll l fun d => if p d then f d else 0 := by
  induction l with
  | nil => rfl
  | cons d l ih => rw [List.filter_cons]; split <;> rename_i h <;> simp [h, ih]

theorem sum_has (mem : d ∈ l) : f d ≤ sumAll l f := by
  induction l with
  | nil => cases mem
  | cons b l ih =>
    rw [sumAll_cons]
    rcases List.mem_cons.1 mem with rfl | mem
    · exact Nat.le_add_right ..
    · exact Nat.le_trans (ih mem) (Nat.le_add_left ..)

theorem sum_ones (l : List Nat) : (sumAll l fun _ => 1) = l.length := by
  induction l with
  | nil => rfl
  | cons _ l ih => rw [sumAll_cons, ih, List.length_cons, Nat.add_comm]

/-- One term changes. -/
theorem sum_change (ha : a < n) (same : ∀ d, d < n → d ≠ a → g d = f d) : sumAll (between 0 n) g + f a = sumAll (between 0 n) f + g a := by
  induction n with
  | zero => exact absurd ha (Nat.not_lt_zero a)
  | succ n ih =>
    rw [sum_next, sum_next]
    by_cases k : a = n
    · subst k
      rw [sumAll_in (g := f) fun d _ l => same d (by omega) (by omega)]; omega
    · have := ih (by omega) fun d l => same d (by omega)
      rw [same n (by omega) (by omega)]; omega

/-- How many members a list has, if none is there twice. -/
theorem members (nodup : l.Nodup) (low : ∀ d ∈ l, d < n) : (sumAll (between 0 n) fun d => if d ∈ l then 1 else 0) = sumAll l fun _ => 1 := by
  induction l with
  | nil => exact sum_zero fun d _ => if_neg List.not_mem_nil
  | cons d l ih =>
    have ⟨out, nodup⟩ := List.nodup_cons.1 nodup
    have now := sum_change (f := fun i => if i ∈ l then 1 else 0) (g := fun i => if i ∈ d :: l then 1 else 0) (low d (.head _)) fun i _ ne => by simp [ne]
    rw [ih nodup fun i m => low i (.tail _ m)] at now
    simp only [List.mem_cons_self, if_true, if_neg out, Nat.add_zero] at now
    rw [sumAll_cons, now, Nat.add_comm]

theorem members_le (nodup : l.Nodup) (low : ∀ d ∈ l, d < n) : (sumAll l fun _ => 1) ≤ n := by
  rw [← members nodup low]
  have : ∀ n, (sumAll (between 0 n) fun d => if d ∈ l then 1 else 0) ≤ n := by
    intro n
    induction n with
    | zero => exact Nat.le_refl _
    | succ n ih => rw [sum_next]; split <;> omega
  exact this n

end

theorem sum_none {f : Nat → Bool} (none : ∀ i, i < n → f i = false) : (sumAll (between 0 n) fun i => (f i).toNat) = 0 := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sum_next, ih fun i hi => none i (by omega), none n (by omega)]; rfl

/-- The number of edges in a set, as in a promise. -/
theorem count_sum {x : Choice} : ∀ n, (sumAll (between 0 n) fun i => (x i).toNat) = ((List.range n).filter x).length := by
  intro n
  induction n with
  | zero => rfl
  | succ n ih => rw [sum_next, ih, List.range_succ, List.filter_append, List.length_append]; cases l : x n <;> simp [l]

theorem bits_le {f : Nat → Bool} : (sumAll (between 0 n) fun i => (f i).toNat) ≤ n := by
  induction n with
  | zero => exact Nat.le_refl _
  | succ n ih => rw [sum_next]; have := Bool.toNat_le (f n); omega

/-- If no bit is counted, there is none. -/
theorem bits_none {f : Nat → Bool} (none : (sumAll (between 0 n) fun i => (f i).toNat) = 0) (hi : i < n) : f i = false := by
  have := sum_has (f := fun i => (f i).toNat) (mem_between.2 ⟨Nat.zero_le i, hi⟩)
  rw [none] at this
  cases h : f i with
  | false => rfl
  | true => simp only [h, Bool.toNat_true] at this; omega

theorem xor_le_sum {f : Nat → Bool} {l : List Nat} : (xorAll l fun i => (f i).toNat) ≤ sumAll l fun i => (f i).toNat := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons d l ih =>
    rw [xorAll_cons, sumAll_cons]
    cases f d with
    | false => rw [Bool.toNat_false, Nat.zero_xor, Nat.zero_add]; exact ih
    | true =>
      have low : (xorAll l fun i => (f i).toNat) < 2 ^ 1 := xorAll_lt fun i _ => by cases f i <;> decide
      have := Nat.xor_lt_two_pow (by decide : 1 < 2 ^ 1) low
      rw [Bool.toNat_true]; omega

/-- Some detectors change. `t` has a bit for each, and `l` are those that change. -/
theorem flipped {l : List Nat} (nodup : l.Nodup) (low : ∀ d ∈ l, d < n) :
    (sumAll (between 0 n) fun d => (t d).toNat ^^^ if d ∈ l then 1 else 0) + 2 * (sumAll l fun d => (t d).toNat) =
      (sumAll (between 0 n) fun d => (t d).toNat) + sumAll l fun _ => 1 := by
  induction l with
  | nil => simp only [List.not_mem_nil, if_false, Nat.xor_zero, sumAll_nil]
  | cons d l ih =>
    have ⟨out, nodup⟩ := List.nodup_cons.1 nodup
    have now := sum_change (f := fun i => (t i).toNat ^^^ if i ∈ l then 1 else 0) (g := fun i => (t i).toNat ^^^ if i ∈ d :: l then 1 else 0) (low d (.head _))
      fun i _ ne => by simp [ne]
    have ih := ih nodup fun i m => low i (.tail _ m)
    simp only [List.mem_cons_self, if_true, if_neg out, Nat.xor_zero] at now
    rw [sumAll_cons, sumAll_cons]
    cases o : t d <;> simp only [o, Bool.toNat_false, Bool.toNat_true, Nat.zero_xor, Nat.xor_self] at now ⊢ <;> omega

/-! ## How many detectors a set of edges can light -/

/-- `T` has the syndrome. -/
abbrev Happened (B : Board) (s : Nat → Bool) (T : Choice) : Prop := ∀ d, d < B.detectors → (s d).toNat = xorAll (B.near d) fun i => (T i).toNat

/-- **A set of edges lights at most `most` detectors for each edge**, if no edge has more ends. -/
theorem few_lit [good : B.Good] {S : Nat → Bool} (small : ∀ i, i < B.graph.length → (sumAll (B.ends i) fun _ => 1) ≤ most) :
    (sumAll (between 0 B.detectors) fun d => xorAll (B.near d) fun i => (S i).toNat) ≤ most * sumAll (between 0 B.graph.length) fun i => (S i).toNat := by
  refine Nat.le_trans (sum_mono (g := fun d => sumAll (between 0 B.graph.length) fun i => if d ∈ B.ends i then (S i).toNat else 0) fun d _ => ?_) ?_
  · refine Nat.le_trans xor_le_sum (Nat.le_of_eq ?_)
    rw [Board.near, sum_filter, between_zero]
    exact sum_congr fun i _ => by simp only [List.contains_iff_mem]
  · rw [sum_swap, ← sum_times]
    refine sum_mono fun i mem => ?_
    cases S i with
    | false => rw [sum_zero fun d _ => by rw [Bool.toNat_false, ite_self]]; exact Nat.zero_le _
    | true =>
      rw [Bool.toNat_true, members (good.nodup_ends i) fun d => good.ends_lt, Nat.mul_one]
      exact small i (mem_between.1 mem).2

/-- The detectors that are lit after one more edge. -/
theorem lit_after [good : B.Good] : (sumAll (between 0 B.detectors) fun d => (t d).toNat ^^^ has B h d) + 2 * (sumAll (B.ends h) fun d => (t d).toNat) =
    (sumAll (between 0 B.detectors) fun d => (t d).toNat) + sumAll (B.ends h) fun _ => 1 := by
  rw [← flipped (good.nodup_ends h) fun d => good.ends_lt]
  exact congrArg (· + _) (sum_congr fun d _ => by rw [has_eq])

/-- The set with the edge `h`. -/
theorem put_in [B.Good] (hh : h < B.graph.length) (no : x h = false) :
    (xorAll (B.near d) fun i => (if i = h then true else x i).toNat) = (xorAll (B.near d) fun i => (x i).toNat) ^^^ has B h d := by
  rw [← near_one hh, ← xorAll_xor]
  refine xorAll_congr fun i _ => ?_
  by_cases l : i = h
  · rw [if_pos l, if_pos l, l, no]; rfl
  · rw [if_neg l, if_neg l, Nat.xor_zero]

theorem sum_one (hh : h < n) : (sumAll (between 0 n) fun i => if i = h then 1 else 0) = 1 := by
  have now := sum_change (f := fun _ => 0) (g := fun i => if i = h then 1 else 0) hh fun d _ ne => if_neg ne
  rw [sum_zero fun _ _ => rfl] at now
  simpa using now

/-- **An edge of `T` passes the test**: `T` has the syndrome and at most `m` edges, `x` is in it, and `h` is in it but not in `x`.  Then the `j − 1` other
edges put out what `h` leaves lit. -/
theorem enough [good : B.Good] (small : ∀ i, i < B.graph.length → (sumAll (B.ends i) fun _ => 1) ≤ most)
    (left : ∀ d, d < B.detectors → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat) (happened : Happened B s T)
    (sub : ∀ i, i < B.graph.length → x i = true → T i = true) (few : (sumAll (between 0 B.graph.length) fun i => (T i).toNat) ≤ m)
    (size : (sumAll (between 0 B.graph.length) fun i => (x i).toNat) + j = m) (hh : h < B.graph.length) (yes : T h = true) (no : x h = false) :
    0 < j ∧ (sumAll (between 0 B.detectors) fun d => (t d).toNat) + (sumAll (B.ends h) fun _ => 1) + most ≤ most * j + 2 * sumAll (B.ends h) fun d => (t d).toNat := by
  let S : Nat → Bool := fun i => (T i ^^ x i) ^^ decide (i = h)
  have sizes : (sumAll (between 0 B.graph.length) fun i => (S i).toNat) + (sumAll (between 0 B.graph.length) fun i => (x i).toNat) + 1 =
      sumAll (between 0 B.graph.length) fun i => (T i).toNat := by
    rw [← sum_one hh, ← sum_plus, ← sum_plus]
    refine sum_congr fun i mem => ?_
    have hi := (mem_between.1 mem).2
    show ((T i ^^ x i) ^^ decide (i = h)).toNat + (x i).toNat + (if i = h then 1 else 0) = (T i).toNat
    by_cases l : i = h
    · subst l; rw [yes, no]; simp
    · cases o : x i with
      | false => cases T i <;> simp [l]
      | true => rw [sub i hi o]; simp [l]
  have lit : (sumAll (between 0 B.detectors) fun d => (t d).toNat ^^^ has B h d) ≤ most * sumAll (between 0 B.graph.length) fun i => (S i).toNat := by
    refine Nat.le_trans (Nat.le_of_eq (sum_congr fun d mem => ?_)) (few_lit small)
    rw [left d (mem_between.1 mem).2, happened d (mem_between.1 mem).2, ← near_one hh, ← xorAll_xor, ← xorAll_xor]
    refine xorAll_congr fun i _ => ?_
    show (T i).toNat ^^^ (x i).toNat ^^^ (if i = h then 1 else 0) = ((T i ^^ x i) ^^ decide (i = h)).toNat
    by_cases l : i = h <;> cases T i <;> cases x i <;> simp [l]
  have after := lit_after (B := B) (t := t) (h := h)
  have hj : (sumAll (between 0 B.graph.length) fun i => (S i).toNat) + 1 ≤ j := by omega
  have := Nat.mul_le_mul_left most hj
  rw [Nat.mul_add, Nat.mul_one] at this
  exact ⟨by omega, by omega⟩

/-- **The last edge**: if one more may come and it passes the test, then nothing is left of the syndrome. -/
theorem last_explains [B.Good] (left : ∀ d, d < B.detectors → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat)
    (hh : h < B.graph.length) (no : x h = false)
    (test : (sumAll (between 0 B.detectors) fun d => (t d).toNat) + (sumAll (B.ends h) fun _ => 1) + most ≤ most * 1 + 2 * sumAll (B.ends h) fun d => (t d).toNat)
    (hd : d < B.detectors) : (s d).toNat = xorAll (B.near d) fun i => (if i = h then true else x i).toNat := by
  have after := lit_after (B := B) (t := t) (h := h)
  have zero : (t d).toNat ^^^ has B h d = 0 := by
    have : (t d).toNat ^^^ has B h d ≤ sumAll (between 0 B.detectors) fun d => (t d).toNat ^^^ has B h d :=
      sum_has (f := fun d => (t d).toNat ^^^ has B h d) (mem_between.2 ⟨Nat.zero_le d, hd⟩)
    omega
  rw [put_in hh no]
  rw [left d hd, Nat.xor_assoc] at zero
  have now := congrArg (· ^^^ ((xorAll (B.near d) fun i => (x i).toNat) ^^^ has B h d)) zero
  simpa [Nat.xor_assoc] using now

/-! ## What is left of the syndrome -/

/-- An edge has been put in, and its detectors still have to change. -/
theorem next_in (left : ∀ d, d < D → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat) (no : x h = false) (hd : d < D) :
    (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (if i = h then true else x i).toNat ^^^ if i = h then 1 else 0 := by
  rw [left d hd]
  refine congrArg _ (xorAll_congr fun i _ => ?_)
  by_cases l : i = h
  · rw [if_pos l, if_pos l, l, no]; rfl
  · rw [if_neg l, if_neg l, Nat.xor_zero]

/-- The same, if it has been taken out. -/
theorem next_out (left : ∀ d, d < D → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat) (yes : x h = true) (hd : d < D) :
    (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (if i = h then false else x i).toNat ^^^ if i = h then 1 else 0 := by
  rw [left d hd]
  refine congrArg _ (xorAll_congr fun i _ => ?_)
  by_cases l : i = h
  · rw [if_pos l, if_pos l, l, yes]; rfl
  · rw [if_neg l, if_neg l, Nat.xor_zero]

/-- No edge has moved. -/
theorem next_none (left : ∀ d, d < D → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat) (none : B.graph.length ≤ h) (hd : d < D) :
    (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat ^^^ if i = h then 1 else 0 := by
  rw [left d hd]
  exact congrArg _ (xorAll_congr fun i mem => by rw [if_neg fun l => absurd (Board.mem_near.1 mem).1 (by omega), Nat.xor_zero])

/-- Before the detectors of an edge that has moved. -/
theorem moved [B.Good] (left : ∀ d, d < D → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat ^^^ if i = h then 1 else 0)
    (hh : h < B.graph.length) (hd : d < D) :
    (t d).toNat = (s d).toNat ^^^ (xorAll (B.near d) fun i => (x i).toNat) ^^^ xorAll (B.ends h) fun b => if b = d then 1 else 0 := by
  rw [left d hd, xorAll_xor, near_one hh, Nat.xor_assoc]

/-- If no edge has moved, all is as before. -/
theorem not_moved (left : ∀ d, d < D → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat ^^^ if i = h then 1 else 0)
    (none : B.graph.length ≤ h) (hd : d < D) : (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat := by
  rw [left d hd]
  exact congrArg _ (xorAll_congr fun i mem => by rw [if_neg fun l => absurd (Board.mem_near.1 mem).1 (by omega), Nat.xor_zero])

/-- One detector of the edge changes. -/
theorem ends_next {l : List Nat} {f : Nat → Nat} (before : ∀ d, d < D → (t d).toNat = f d ^^^ ((if p = d then 1 else 0) ^^^ xorAll l fun v => if v = d then 1 else 0)) (hd : d < D) :
    (if d = p then t p ^^ true else t d).toNat = f d ^^^ xorAll l fun v => if v = d then 1 else 0 := by
  have now := before d hd
  by_cases k : d = p
  · subst k
    rw [if_pos rfl] at now
    rw [if_pos rfl, show (t d ^^ true).toNat = (t d).toNat ^^^ 1 by cases t d <;> rfl, now, Nat.xor_comm 1, ← Nat.xor_assoc, Nat.xor_assoc _ 1,
      Nat.xor_self, Nat.xor_zero]
  · rw [if_neg fun l => k l.symm, Nat.zero_xor] at now
    rw [if_neg k, now]

/-- If no detector is lit, the set has the syndrome. -/
theorem explained_now (left : ∀ d, d < D → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat)
    (none : (sumAll (between 0 D) fun d => (t d).toNat) = 0) (hd : d < D) : (s d).toNat = xorAll (B.near d) fun i => (x i).toNat := by
  have now := left d hd
  rw [bits_none none hd] at now
  have now := congrArg (· ^^^ xorAll (B.near d) fun i => (x i).toNat) now
  simpa [Nat.xor_assoc] using now.symm

/-- If the set has the syndrome, no detector is lit. -/
theorem lit_zero (left : ∀ d, d < D → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat)
    (has' : ∀ d, d < D → (s d).toNat = xorAll (B.near d) fun i => (x i).toNat) : (sumAll (between 0 D) fun d => (t d).toNat) = 0 :=
  sum_zero fun d mem => by rw [left d (mem_between.1 mem).2, has' d (mem_between.1 mem).2, Nat.xor_self]

/-! ## The edges on the stack -/

/-- Each chosen edge is on the stack. -/
abbrev Listed (x : Nat → Bool) (e : Nat → Nat) (E k j m : Nat) : Prop := ∀ i, i < E → x i = true → ∃ a, a < k ∧ (j < a ∧ a ≤ m) ∧ e a = i

/-- Each edge on the stack is chosen, and none is there twice. -/
abbrev Apart (x : Nat → Bool) (e : Nat → Nat) (E k j m : Nat) : Prop :=
  ∀ a, a < k → j < a → a ≤ m → (e a < E ∧ x (e a) = true) ∧ ∀ b, b < a → j < b → ¬e b = e a

theorem push_listed (list : Listed x e E k (j + 1) m) (jk : j + 1 < k) (jm : j + 1 ≤ m) :
    Listed (fun i => if i = h then true else x i) (fun a => if a = j + 1 then h else e a) E k j m := by
  intro i hi one
  dsimp only at one ⊢
  by_cases l : i = h
  · exact ⟨j + 1, jk, ⟨by omega, jm⟩, by rw [if_pos rfl, l]⟩
  · obtain ⟨a, ha, ⟨gt, le⟩, is⟩ := list i hi (by rw [← one, if_neg l])
    exact ⟨a, ha, ⟨by omega, le⟩, by rw [if_neg (by omega), is]⟩

theorem push_apart (apart : Apart x e E k (j + 1) m) (hh : h < E) (no : x h = false) :
    Apart (fun i => if i = h then true else x i) (fun a => if a = j + 1 then h else e a) E k j m := by
  intro a ha gt le
  dsimp only
  by_cases l : a = j + 1
  · subst l
    exact ⟨⟨by rw [if_pos rfl]; exact hh, by rw [if_pos rfl, if_pos rfl]⟩, fun b lt gt => by omega⟩
  · have ⟨⟨low, one⟩, other⟩ := apart a ha (by omega) le
    refine ⟨⟨by rw [if_neg l]; exact low, ?_⟩, fun b lt gt => ?_⟩
    · rw [if_neg l]; split
      · rfl
      · exact one
    · rw [if_neg l]
      by_cases o : b = j + 1
      · rw [if_pos o]; intro is; rw [is, one] at no; cases no
      · rw [if_neg o]; exact other b lt (by omega)

theorem pop_listed (list : Listed x e E k j m) : Listed (fun i => if i = e (j + 1) then false else x i) e E k (j + 1) m := by
  intro i hi one
  dsimp only at one ⊢
  by_cases l : i = e (j + 1)
  · rw [if_pos l] at one; cases one
  · rw [if_neg l] at one
    obtain ⟨a, ha, ⟨gt, le⟩, is⟩ := list i hi one
    refine ⟨a, ha, ⟨?_, le⟩, is⟩
    rcases Nat.lt_or_eq_of_le gt with o | o
    · exact o
    · exact absurd (by rw [← is, ← o]) l

theorem pop_apart (apart : Apart x e E k j m) : Apart (fun i => if i = e (j + 1) then false else x i) e E k (j + 1) m := by
  intro a ha gt le
  dsimp only
  have ⟨⟨low, one⟩, other⟩ := apart a ha (by omega) le
  exact ⟨⟨low, by rw [if_neg fun is => other (j + 1) gt (by omega) is.symm]; exact one⟩, fun b lt gt => other b lt (by omega)⟩

theorem pass_listed (list : Listed x e E k m m) : Listed x e E k (m + 1) (m + 1) := by
  intro i hi one
  obtain ⟨a, _, ⟨gt, le⟩, _⟩ := list i hi one
  omega

theorem pass_apart : Apart x e E k (m + 1) (m + 1) := fun a _ gt le => by omega

theorem size_out {x : Nat → Bool} (hh : h < E) (yes : x h = true) :
    (sumAll (between 0 E) fun i => (if i = h then false else x i).toNat) + 1 = sumAll (between 0 E) fun i => (x i).toNat := by
  have now := sum_change (f := fun i => (x i).toNat) (g := fun i => (if i = h then false else x i).toNat) hh fun d _ ne => by simp only [if_neg ne]
  simpa [yes] using now

/-! ## `T` is still to come -/

/-- All edges on the stack above `a` are in `T`. -/
abbrev Above (T : Choice) (e : Nat → Nat) (E k a m : Nat) : Prop := ∀ b, b < k → a < b → b ≤ m → e b < E ∧ T (e b) = true

/-- At some level all edges above are in `T`, and an edge of `T` has not been tried there. -/
abbrev Coming (B : Board) (T : Choice) (e v nx : Nat → Nat) (k j m : Nat) : Prop :=
  ∃ a, a < k ∧ ((j ≤ a ∧ a ≤ m) ∧ Above T e B.graph.length k a m) ∧
    (nx a = 0 ∨ v a < B.detectors ∧ ∃ h, h ∈ B.near (v a) ∧ (nx a ≤ h ∧ T h = true) ∧ ∀ b, b < k → a < b → b ≤ m → ¬e b = h)

/-- An edge of `T` that can be tried now. -/
abbrev Candidate (B : Board) (T : Choice) (x : Nat → Bool) (nx : Nat → Nat) (j at' : Nat) : Prop :=
  ∃ h, h ∈ B.near at' ∧ nx j ≤ h ∧ T h = true ∧ x h = false

/-- The chosen edges are in `T`, if those on the stack are. -/
theorem inside (list : Listed x e E k j m) (above : Above T e E k j m) (hi : i < E) (one : x i = true) : T i = true := by
  obtain ⟨a, ha, ⟨gt, le⟩, is⟩ := list i hi one
  rw [← is]; exact (above a ha gt le).2

/-- Either `T` comes at a level above, or an edge of it can be tried now. -/
theorem now_or_later [B.Good] (come : Coming B T e v nx k j m) (list : Listed x e B.graph.length k j m) 
    (left : ∀ d, d < B.detectors → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat) (happened : Happened B s T)
    (hat : at' < B.detectors) (here : nx j = 0 ∧ t at' = true ∨ ¬nx j = 0 ∧ at' = v j) :
    Coming B T e v nx k (j + 1) m ∨ Above T e B.graph.length k j m ∧ Candidate B T x nx j at' := by
  obtain ⟨a, ha, ⟨⟨ge, le⟩, above⟩, some⟩ := come
  rcases Nat.lt_or_eq_of_le ge with l | rfl
  · exact .inl ⟨a, ha, ⟨⟨l, le⟩, above⟩, some⟩
  refine .inr ⟨above, ?_⟩
  rcases here with ⟨zero, one⟩ | ⟨some', is⟩
  · -- the detector is lit: `T` has an edge there that is not chosen
    apply Classical.byContradiction
    intro no
    have same : ∀ i ∈ B.near at', (T i).toNat = (x i).toNat := fun i mem => by
      cases l : x i with
      | true => rw [inside list above (Board.mem_near.1 mem).1 l]
      | false => cases o : T i with
        | false => rfl
        | true => exact absurd ⟨i, mem, by omega, o, l⟩ no
    have now := left at' hat
    rw [happened at' hat, xorAll_congr same, Nat.xor_self, one] at now
    cases now
  · rcases some with zero | ⟨_, h, mem, ⟨first, yes⟩, new⟩
    · exact absurd zero some'
    · subst is
      refine ⟨h, mem, first, yes, ?_⟩
      cases o : x h with
      | false => rfl
      | true =>
        obtain ⟨b, hb, ⟨gt, le⟩, is⟩ := list h (Board.mem_near.1 mem).1 o
        exact absurd is (new b hb gt le)

/-- **An edge `p` is put in**, and `h` is in `T` with `p ≤ h`.  If it is `h`, then `T` comes below, and otherwise later at this level. -/
theorem push_first (above : Above T e B.graph.length k (j + 1) m) (apart : Apart x e B.graph.length k (j + 1) m) (jk : j + 1 < k) (jm : j + 1 ≤ m)
    (hat : at' < B.detectors) (mem : h ∈ B.near at') (yes : T h = true) (no : x h = false) (le : p ≤ h) :
    Coming B T (fun a => if a = j + 1 then p else e a) (fun a => if a = j + 1 then at' else v a) (fun a => if a = j then 0 else if a = j + 1 then p + 1 else nx a) k j m := by
  have hh := (Board.mem_near.1 mem).1
  rcases Nat.lt_or_eq_of_le le with l | rfl
  · refine ⟨j + 1, jk, ⟨⟨by omega, jm⟩, fun b hb gt le => ?_⟩, .inr ⟨?_, h, ?_, ⟨?_, yes⟩, fun b hb gt le => ?_⟩⟩
    · dsimp only; rw [if_neg (by omega)]; exact above b hb gt le
    · dsimp only; rw [if_pos rfl]; exact hat
    · dsimp only; rw [if_pos rfl]; exact mem
    · dsimp only; rw [if_neg (by omega), if_pos rfl]; exact l
    · dsimp only; rw [if_neg (by omega)]; intro is
      have := (apart b hb gt le).1.2
      rw [is, no] at this; cases this
  · refine ⟨j, by omega, ⟨⟨Nat.le_refl j, by omega⟩, fun b hb gt le => ?_⟩, .inl (if_pos rfl)⟩
    dsimp only; by_cases o : b = j + 1
    · rw [if_pos o]; exact ⟨hh, yes⟩
    · rw [if_neg o]; exact above b hb (by omega) le

/-- `T` comes at a level above: what is written at this level and below does not matter. -/
theorem push_later {e' v' nx' : Nat → Nat} (come : Coming B T e v nx k (j + 2) m) (same : ∀ a, j + 1 < a → e' a = e a ∧ v' a = v a ∧ nx' a = nx a) :
    Coming B T e' v' nx' k j m := by
  obtain ⟨a, ha, ⟨⟨ge, le⟩, above⟩, some⟩ := come
  have ⟨_, is, is'⟩ := same a (by omega)
  refine ⟨a, ha, ⟨⟨by omega, le⟩, fun b hb gt le => ?_⟩, ?_⟩
  · rw [(same b (by omega)).1]; exact above b hb gt le
  · rw [is, is']
    rcases some with zero | ⟨low, h, mem, first, new⟩
    · exact .inl zero
    · exact .inr ⟨low, h, mem, first, fun b hb gt le => by rw [(same b (by omega)).1]; exact new b hb gt le⟩

/-- `T` cannot come above the last level. -/
theorem too_late (come : Coming B T e v nx k (m + 1) m) : False := by
  obtain ⟨a, _, ⟨⟨ge, le⟩, _⟩, _⟩ := come
  omega

/-- A new pass: `T` can come at its first level. -/
theorem pass_coming (hk : m < k) (zero : nx m = 0) : Coming B T e v nx k m m :=
  ⟨m, hk, ⟨⟨Nat.le_refl m, Nat.le_refl m⟩, fun b _ gt le => by omega⟩, .inl zero⟩

/-! ## The list of edges to try, and the choice -/

/-- The test that an edge passes. -/
abbrev Passes (B : Board) (t : Nat → Bool) (most j c h : Nat) : Prop :=
  c + (sumAll (B.ends h) fun _ => 1) + most ≤ most * j + 2 * sumAll (B.ends h) fun d => (t d).toNat

/-- The choice is not behind an edge of `T` that can be tried. -/
theorem chosen [B.Good] {list : Nat → Nat} (small : ∀ i, i < B.graph.length → (sumAll (B.ends i) fun _ => 1) ≤ most)
    (left : ∀ d, d < B.detectors → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat) (happened : Happened B s T)
    (on : Listed x e B.graph.length k j m) (above : Above T e B.graph.length k j m)
    (few : (sumAll (between 0 B.graph.length) fun i => (T i).toNat) ≤ m) (size : (sumAll (between 0 B.graph.length) fun i => (x i).toNat) + j = m)
    (count : c = sumAll (between 0 B.detectors) fun d => (t d).toNat)
    (whole : ∀ h ∈ B.near at', nx j ≤ h → x h = false → ∃ i, i < W ∧ i < n ∧ list i = h)
    (tried : ∀ b, b < W → b < n → 0 < j → list b < B.graph.length ∧ (Passes B t most j c (list b) → p ≤ list b))
    (some : Candidate B T x nx j at') : 0 < j ∧ ∃ h, h ∈ B.near at' ∧ T h = true ∧ x h = false ∧ p ≤ h := by
  obtain ⟨h, mem, first, yes, no⟩ := some
  have ⟨pos, test⟩ := enough small left happened (fun i => inside on above) few size (Board.mem_near.1 mem).1 yes no
  obtain ⟨i, hi, lt, is⟩ := whole h mem first no
  have := (tried i hi lt pos).2 (by rw [is, count]; exact test)
  exact ⟨pos, h, mem, yes, no, by rw [← is]; exact this⟩

/-! ## The turns -/

/-- `(2 << q·i) >> q`: 0, then 2, 2·2^q, 2·4^q, … -/
abbrev step (q i : Nat) : Nat := (2 <<< (q * i)) >>> q

/-- How many turns a search below level `a` takes at most for one edge. -/
abbrev below (q a : Nat) : Nat := sumAll (between 0 a) (step q)

theorem step_first (hq : 2 ≤ q) : step q 0 = 0 := by
  show (2 <<< (q * 0)) >>> q = 0
  rw [Nat.mul_zero, Nat.shiftLeft_zero, Nat.shiftRight_eq_div_pow]
  exact Nat.div_eq_of_lt (Nat.lt_of_lt_of_le (by decide : 2 < 2 ^ 2) (Nat.pow_le_pow_right (by decide) hq))

theorem step_next : step q (i + 1) = 2 * 2 ^ (q * i) := by
  show (2 <<< (q * (i + 1))) >>> q = _
  rw [Nat.shiftLeft_eq, Nat.shiftRight_eq_div_pow, Nat.mul_succ, Nat.pow_add, ← Nat.mul_assoc]
  exact Nat.mul_div_cancel _ (Nat.two_pow_pos q)

theorem below_one' (hq : 2 ≤ q) : below q 1 = 0 := by
  show sumAll (between 0 (0 + 1)) (step q) = 0
  rw [sum_next, step_first hq]; rfl

theorem below_next (hq : 2 ≤ q) : ∀ a, below q (a + 2) = 2 ^ q * below q (a + 1) + 2 := by
  intro a
  induction a with
  | zero =>
    show sumAll (between 0 (1 + 1)) (step q) = _
    rw [sum_next, below_one' hq]
    have := below_one' hq
    show below q 1 + step q (0 + 1) = _
    rw [this, step_next, Nat.mul_zero]; rfl
  | succ a ih =>
    show sumAll (between 0 (a + 2 + 1)) (step q) = 2 ^ q * sumAll (between 0 (a + 1 + 1)) (step q) + 2
    rw [sum_next, sum_next (n := a + 1), Nat.mul_add]
    have next : step q (a + 2) = 2 ^ q * step q (a + 1) := by
      rw [step_next, step_next, Nat.mul_succ, Nat.pow_add]; ac_rfl
    have ih : sumAll (between 0 (a + 2)) (step q) = 2 ^ q * sumAll (between 0 (a + 1)) (step q) + 2 := ih
    have both : sumAll (between 0 (a + 2)) (step q) = sumAll (between 0 (a + 1)) (step q) + step q (a + 1) := sum_next
    rw [next]; omega

/-- What the levels that are open now can still take. -/
abbrev opened (todo : Nat → Nat) (q j m K : Nat) : Nat :=
  sumAll (between 0 (K + 1)) fun a => (if j < a + 1 then 1 else 0) * (if a < m + 1 then 1 else 0) * (todo a * below q a + 1)

/-- What the passes with more edges can take. -/
abbrev passes (W q m K : Nat) : Nat := sumAll (between 0 (K + 1)) fun a => (if m < a then 1 else 0) * (W * below q a + 1)

/-- All turns that the loop can take, and one more. -/
abbrev total (K q : Nat) : Nat := 1 + sumAll (between 0 (K + 1)) fun a => 2 ^ q * below q a + 1

/-- **An edge is put in**, and more than one may come: a turn less is left. -/
theorem push_turns (hq : 2 ≤ q) (jm : j + 2 ≤ m) (mK : m ≤ K) (pos : 0 < todo (j + 2)) :
    opened (fun a => if a = j + 1 then 2 ^ q else if a = j + 2 then todo (j + 2) - 1 else todo a) q (j + 1) m K + 1 ≤ opened todo q (j + 2) m K := by
  let F : Nat → Nat := fun a => (if j + 2 < a + 1 then 1 else 0) * (if a < m + 1 then 1 else 0) * (todo a * below q a + 1)
  let H : Nat → Nat := fun a => if a = j + 2 then (todo (j + 2) - 1) * below q (j + 2) + 1 else F a
  let G : Nat → Nat := fun a => (if j + 1 < a + 1 then 1 else 0) * (if a < m + 1 then 1 else 0) *
    ((if a = j + 1 then 2 ^ q else if a = j + 2 then todo (j + 2) - 1 else todo a) * below q a + 1)
  have one := sum_change (n := K + 1) (a := j + 2) (f := F) (g := H) (by omega) fun d _ ne => if_neg ne
  have two := sum_change (n := K + 1) (a := j + 1) (f := H) (g := G) (by omega) fun d _ ne => by
    show (if j + 1 < d + 1 then 1 else 0) * (if d < m + 1 then 1 else 0) * ((if d = j + 1 then 2 ^ q else if d = j + 2 then todo (j + 2) - 1 else todo d) * below q d + 1) =
      if d = j + 2 then (todo (j + 2) - 1) * below q (j + 2) + 1 else (if j + 2 < d + 1 then 1 else 0) * (if d < m + 1 then 1 else 0) * (todo d * below q d + 1)
    by_cases l : d = j + 2
    · subst l; rw [if_pos (by omega), if_pos (by omega), if_neg (by omega), if_pos rfl, if_pos rfl, Nat.one_mul]
    · rw [if_neg ne, if_neg l, if_neg l]
      by_cases o : j + 2 < d + 1
      · rw [if_pos o, if_pos (by omega)]
      · rw [if_neg o, if_neg (by omega)]
  have Fj : F (j + 2) = todo (j + 2) * below q (j + 2) + 1 := by
    show (if j + 2 < j + 2 + 1 then 1 else 0) * (if j + 2 < m + 1 then 1 else 0) * _ = _
    rw [if_pos (by omega), if_pos (by omega), Nat.one_mul]
  have Hj : H (j + 2) = (todo (j + 2) - 1) * below q (j + 2) + 1 := if_pos rfl
  have Hj' : H (j + 1) = 0 := by
    show (if j + 1 = j + 2 then _ else (if j + 2 < j + 1 + 1 then 1 else 0) * (if j + 1 < m + 1 then 1 else 0) * _) = 0
    rw [if_neg (by omega), if_neg (by omega), Nat.zero_mul, Nat.zero_mul]
  have Gj : G (j + 1) = 2 ^ q * below q (j + 1) + 1 := by
    show (if j + 1 < j + 1 + 1 then 1 else 0) * (if j + 1 < m + 1 then 1 else 0) * ((if j + 1 = j + 1 then 2 ^ q else _) * _ + 1) = _
    rw [if_pos (by omega), if_pos (by omega), if_pos rfl, Nat.one_mul]
  have less : todo (j + 2) * below q (j + 2) = (todo (j + 2) - 1) * below q (j + 2) + below q (j + 2) := by
    rw [← Nat.succ_mul, Nat.succ_eq_add_one, Nat.sub_add_cancel pos]
  have next := below_next hq j
  show sumAll (between 0 (K + 1)) G + 1 ≤ sumAll (between 0 (K + 1)) F
  omega

/-- Each level that is open can take a turn. -/
theorem open_turn (jm : j ≤ m) (mK : m ≤ K) : 0 < opened todo q j m K := by
  refine Nat.lt_of_lt_of_le ?_ (sum_has (f := fun a => (if j < a + 1 then 1 else 0) * (if a < m + 1 then 1 else 0) * (todo a * below q a + 1)) (mem_between.2 ⟨Nat.zero_le j, by omega⟩))
  show 0 < (if j < j + 1 then 1 else 0) * (if j < m + 1 then 1 else 0) * (todo j * below q j + 1)
  rw [if_pos (by omega), if_pos (by omega), Nat.one_mul]; exact Nat.succ_pos _

/-- **An edge is taken out**: a turn less is left. -/
theorem pop_turns (jm : j + 1 ≤ m) (mK : m ≤ K) : opened todo q (j + 1) m K + 1 ≤ opened todo q j m K := by
  have now := sum_change (n := K + 1) (a := j) (f := fun a => (if j < a + 1 then 1 else 0) * (if a < m + 1 then 1 else 0) * (todo a * below q a + 1))
    (g := fun a => (if j + 1 < a + 1 then 1 else 0) * (if a < m + 1 then 1 else 0) * (todo a * below q a + 1)) (by omega) fun d _ ne => by
      by_cases o : j < d + 1
      · simp only [if_pos o, if_pos (by omega : j + 1 < d + 1)]
      · simp only [if_neg o, if_neg (by omega : ¬j + 1 < d + 1)]
  simp only [Nat.lt_irrefl, if_false, Nat.zero_mul, Nat.add_zero, if_pos (Nat.lt_succ_self j), if_pos (by omega : j < m + 1), Nat.one_mul] at now
  have now : opened todo q (j + 1) m K + (todo j * below q j + 1) = opened todo q j m K := now
  omega

/-- **A new pass**: a turn less is left. -/
theorem pass_turns (mK : m ≤ K) :
    opened (fun a => if a = m + 1 then 2 ^ q else todo a) q (m + 1) (m + 1) K + passes (2 ^ q) q (m + 1) K + 1 ≤ opened todo q m m K + passes (2 ^ q) q m K := by
  unfold opened passes
  rw [← sum_plus, ← sum_plus]
  have now := sum_change (n := K + 1) (a := m)
    (f := fun a => (if m < a + 1 then 1 else 0) * (if a < m + 1 then 1 else 0) * (todo a * below q a + 1) + (if m < a then 1 else 0) * (2 ^ q * below q a + 1))
    (g := fun a => (if m + 1 < a + 1 then 1 else 0) * (if a < m + 1 + 1 then 1 else 0) * ((if a = m + 1 then 2 ^ q else todo a) * below q a + 1) +
      (if m + 1 < a then 1 else 0) * (2 ^ q * below q a + 1)) (by omega) fun d _ ne => by
      rcases Nat.lt_trichotomy d (m + 1) with l | rfl | l
      · simp only [if_neg (by omega : ¬m + 1 < d + 1), if_neg (by omega : ¬m < d + 1), if_neg (by omega : ¬m + 1 < d), if_neg (by omega : ¬m < d), Nat.zero_mul]
      · simp only [if_pos (by omega : m + 1 < m + 1 + 1), if_neg (by omega : ¬m + 1 < m + 1), if_pos (by omega : m < m + 1), if_true, Nat.zero_mul, Nat.mul_zero, Nat.one_mul,
          Nat.zero_add, Nat.add_zero]
      · simp only [if_neg (by omega : ¬d < m + 1 + 1), if_neg (by omega : ¬d < m + 1), if_pos (by omega : m + 1 < d), if_pos (by omega : m < d), Nat.mul_zero, Nat.zero_mul]
  simp only [Nat.lt_irrefl, if_false, if_neg (by omega : ¬m + 1 < m), if_pos (Nat.lt_succ_self m), Nat.zero_mul, Nat.add_zero, Nat.one_mul] at now
  dsimp only
  omega

/-- Before the first turn. -/
theorem first_turns : opened (fun a => if a = 0 then 2 ^ q else todo a) q 0 0 K + passes (2 ^ q) q 0 K < total K q := by
  unfold opened passes total
  rw [← sum_plus, Nat.add_comm 1]
  refine Nat.lt_succ_of_le (Nat.le_of_eq (sum_congr fun a _ => ?_))
  by_cases l : a = 0
  · subst l; simp
  · simp only [if_neg l, if_neg (by omega : ¬a < 0 + 1), if_pos (by omega : 0 < a), Nat.mul_zero, Nat.zero_mul, Nat.zero_add, Nat.one_mul]

/-! ## How many edges a level can still try -/

/-- `todo[a]` is not less than the number of edges that level `a` can still try. -/
abbrev Counted (B : Board) (todo nx v : Nat → Nat) (W k j m : Nat) : Prop :=
  ∀ a, a < k → j ≤ a → a ≤ m → todo a ≤ W ∧ (nx a = 0 ∧ todo a = W ∨ (0 < nx a ∧ v a < B.detectors) ∧ (sumAll (B.near (v a)) fun h => if nx a < h + 1 then 1 else 0) ≤ todo a)

theorem count_drop {l : List Nat} (mem : p ∈ l) (le : r ≤ p) :
    (sumAll l fun h => if p + 1 < h + 1 then 1 else 0) + 1 ≤ sumAll l fun h => if r < h + 1 then 1 else 0 := by
  have mono (l : List Nat) : (sumAll l fun h => if p + 1 < h + 1 then 1 else 0) ≤ sumAll l fun h => if r < h + 1 then 1 else 0 :=
    sum_mono fun h _ => by
      by_cases o : p + 1 < h + 1
      · rw [if_pos o, if_pos (by omega)]; exact Nat.le_refl 1
      · rw [if_neg o]; exact Nat.zero_le _
  induction l with
  | nil => cases mem
  | cons d l ih =>
    rw [sumAll_cons, sumAll_cons]
    rcases List.mem_cons.1 mem with rfl | mem
    · rw [if_neg (Nat.lt_irrefl _), if_pos (by omega)]; have := mono l; omega
    · have := ih mem
      have : (if p + 1 < d + 1 then 1 else 0) ≤ if r < d + 1 then 1 else 0 := by
        by_cases o : p + 1 < d + 1
        · rw [if_pos o, if_pos (by omega)]; exact Nat.le_refl 1
        · rw [if_neg o]; exact Nat.zero_le _
      omega

/-- After an edge `p` has been tried at the detector `at'`, there is one less. -/
theorem tried_one (few : ∀ d, d < B.detectors → (sumAll (B.near d) fun _ => 1) ≤ W) (hat : at' < B.detectors)
    (count : todo j ≤ W ∧ (nx j = 0 ∧ todo j = W ∨ (0 < nx j ∧ v j < B.detectors) ∧ (sumAll (B.near (v j)) fun h => if nx j < h + 1 then 1 else 0) ≤ todo j))
    (here : nx j = 0 ∨ at' = v j) (mem : p ∈ B.near at') (le : nx j ≤ p) :
    (sumAll (B.near at') fun h => if p + 1 < h + 1 then 1 else 0) + 1 ≤ todo j := by
  have now := count_drop mem le
  rcases count.2 with ⟨zero, is⟩ | ⟨⟨pos, _⟩, le'⟩
  · have all := few at' hat
    rw [is]
    refine Nat.le_trans now (Nat.le_trans (Nat.le_of_eq ?_) all)
    exact sum_congr fun h _ => if_pos (by omega)
  · rcases here with zero | is
    · omega
    · rw [is] at now ⊢; exact Nat.le_trans now le'

/-! ## The loops of a turn -/

/-- One more lit detector. -/
theorem lit_more (count : c = sumAll (between 0 d) fun u => (t u).toNat) (yes : t d = true) : c + 1 = sumAll (between 0 (d + 1)) fun u => (t u).toNat := by
  rw [sum_next, yes, count]; rfl

theorem lit_same (count : c = sumAll (between 0 d) fun u => (t u).toNat) (no : t d = false) : c = sumAll (between 0 (d + 1)) fun u => (t u).toNat := by
  rw [sum_next, no, count]; rfl

theorem lit_low (count : c = sumAll (between 0 d) fun u => (t u).toNat) : c ≤ d := by rw [count]; exact bits_le

/-- An edge goes to the end of the list. -/
theorem list_yes {P : Nat → Prop} {list : Nat → Nat} (before : ∀ i, i < W → i < n → P (list i)) (now : P h) (hi : i < W) (lt : i < n + 1) : P (if i = n then h else list i) := by
  by_cases l : i = n
  · rw [if_pos l]; exact now
  · rw [if_neg l]; exact before i hi (by omega)

/-- Every edge that can be tried is in the list, or it comes later. -/
abbrev Whole (l rest : List Nat) (P : Nat → Prop) (list : Nat → Nat) (W n : Nat) : Prop := ∀ h ∈ l, P h → (∃ i, i < W ∧ i < n ∧ list i = h) ∨ ∃ i, i ∈ rest ∧ i = h

theorem whole_yes {l rest : List Nat} {P : Nat → Prop} {list : Nat → Nat} (before : Whole l (p :: rest) P list W n) (hn : n < W) :
    Whole l rest P (fun i => if i = n then p else list i) W (n + 1) := by
  intro h mem is
  rcases before h mem is with ⟨i, hi, lt, one⟩ | ⟨i, mem, one⟩
  · exact .inl ⟨i, hi, by omega, by dsimp only; rw [if_neg (by omega)]; exact one⟩
  · rcases List.mem_cons.1 mem with l | mem
    · exact .inl ⟨n, hn, Nat.lt_succ_self n, by dsimp only; rw [if_pos rfl, ← l]; exact one⟩
    · exact .inr ⟨i, mem, one⟩

theorem whole_no {l rest : List Nat} {P : Nat → Prop} {list : Nat → Nat} (before : Whole l (p :: rest) P list W n) (no : ¬P p) : Whole l rest P list W n := by
  intro h mem is
  rcases before h mem is with one | ⟨i, mem, one⟩
  · exact .inl one
  · rcases List.mem_cons.1 mem with l | mem
    · exact absurd (by rw [← l, one]; exact is) no
    · exact .inr ⟨i, mem, one⟩

theorem whole_last {l : List Nat} {P : Nat → Prop} {list : Nat → Nat} (last : Whole l [] P list W n) : ∀ h ∈ l, P h → ∃ i, i < W ∧ i < n ∧ list i = h := by
  intro h mem is
  rcases last h mem is with one | ⟨i, mem, _⟩
  · exact one
  · cases mem

/-- The test in the program counts the ends that are lit and those that are not. -/
theorem passes_iff {on off : Nat} (lit : on = sumAll (B.ends h) fun d => (t d).toNat) (all : on + off = sumAll (B.ends h) fun _ => 1) :
    c + off + most ≤ most * j + on ↔ Passes B t most j c h := by
  show _ ↔ c + (sumAll (B.ends h) fun _ => 1) + most ≤ most * j + 2 * sumAll (B.ends h) fun d => (t d).toNat
  omega

/-- The choice before `i` edges of the list have been looked at: no edge that passes is before it. -/
abbrev First (B : Board) (t : Nat → Bool) (list : Nat → Nat) (most j c n i p : Nat) : Prop :=
  ∀ b, b < i → b < n → 0 < j → list b < B.graph.length ∧ (Passes B t most j c (list b) → p ≤ list b)

theorem first_yes {list : Nat → Nat} (before : First B t list most j c n i p) (low : list i < B.graph.length) (lt : list i < p) : First B t list most j c n (i + 1) (list i) := by
  intro b hb hn pos
  rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hb) with l | rfl
  · have ⟨low, le⟩ := before b l hn pos
    exact ⟨low, fun test => Nat.le_trans (Nat.le_of_lt lt) (le test)⟩
  · exact ⟨low, fun _ => Nat.le_refl _⟩

theorem first_no {list : Nat → Nat} (before : First B t list most j c n i p) (low : i < n → list i < B.graph.length)
    (no : i < n → 0 < j → Passes B t most j c (list i) → p ≤ list i) : First B t list most j c n (i + 1) p := by
  intro b hb hn pos
  rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hb) with l | rfl
  · exact before b l hn pos
  · exact ⟨low hn, no hn pos⟩

/-! ## The answer -/

theorem read_yes {x : Nat → Bool} {f : Nat → Nat} {z : Nat} (before : z = xorAll (between 0 r) fun d => (x d).toNat * f d) (yes : x r = true) :
    z ^^^ f r = xorAll (between 0 (r + 1)) fun d => (x d).toNat * f d := by rw [xor_next, yes, before, Bool.toNat_true, Nat.one_mul]

theorem read_no {x : Nat → Bool} {f : Nat → Nat} {z : Nat} (before : z = xorAll (between 0 r) fun d => (x d).toNat * f d) (no : x r = false) :
    z = xorAll (between 0 (r + 1)) fun d => (x d).toNat * f d := by rw [xor_next, no, before, Bool.toNat_false, Nat.zero_mul, Nat.xor_zero]

/-- If no answer has been found after the pass with `K` edges, then `T` has more. -/
theorem sure_found {found : Nat} (least : Happened B s T → m ≤ sumAll (between 0 B.graph.length) fun i => (T i).toNat) (ended : found = 0 → K < m)
    (happened : Happened B s T) (few : B.graph.count T ≤ K) : ¬found = 0 := by
  intro zero
  have := least happened
  rw [count_sum] at this
  have := ended zero
  have : ((List.range B.graph.length).filter T).length ≤ K := few
  omega

/-- **At the end** the chosen edges have the syndrome, the answer is what they flip, and no other set with this syndrome has fewer edges. -/
theorem finished [good : B.Good] {z out : Nat} {x : Choice} (known : z < 2 ^ B.detectors) (same : ∀ d, d < B.detectors → s d = z.testBit d)
    (explains : ∀ r, r < B.detectors → (s r).toNat = xorAll (B.near r) fun i => (x i).toNat)
    (size : (sumAll (between 0 B.graph.length) fun i => (x i).toNat) + j = m)
    (least : Happened B s T → m ≤ sumAll (between 0 B.graph.length) fun i => (T i).toNat)
    (flips : out = xorAll (between 0 h) fun d => (x d).toNat * B.flips d) (le : h ≤ B.graph.length) (ge : B.graph.length ≤ h) :
    B.graph.syndrome x = z ∧ B.graph.observables x = out ∧ (B.graph.syndrome T = z → B.graph.count x ≤ B.graph.count T) := by
  obtain rfl : h = B.graph.length := Nat.le_antisymm le ge
  refine ⟨Nat.eq_of_testBit_eq fun r => ?_, by rw [flips_sum, flips], fun is => ?_⟩
  · have bit := good.syndrome x r
    by_cases hr : r < B.detectors
    · rw [← explains r hr, same r hr] at bit
      revert bit; cases (B.graph.syndrome x).testBit r <;> cases z.testBit r <;> simp
    · have pos : 2 ^ B.detectors ≤ 2 ^ r := Nat.pow_le_pow_right (by decide) (by omega)
      rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (syndrome_low x) pos), Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le known pos)]
  · have := Nat.le_trans (Nat.le.intro size) (least (bits_near same is))
    rwa [count_sum, count_sum] at this

end DecoderProof.IR.Named.Levels
