import LerProof.Levels
/-!
# What all rivals between two places cost

A sequence from a place to a level has at most 9 points for each level that it rises, and one more on the last one.  So we count the
points that are *missing* to this number.  The last arc of a sequence and the gap behind it only change this count, and what comes
before the arc is a sequence to the place where the arc starts.  `Sums` has numbers for the sequences from one start, by the place
where they stop and by the missing points, and `Sums.Ok` says that they follow from each other in this way.  Then they are limits for
what the sequences cost (`Sums.Ok.one`, `Sums.Ok.two`).
-/
namespace LerProof
open DecoderProof
namespace Grid
variable {𝓖 : Grid} {π : Nat → Rat}

/-- The sequences from `x` to `h` with `b` points and `k` arcs or more.  Their arcs have ranks below `R`, and not less than the level
of `x` allows. -/
def Upto (𝓖 : Grid) (x h R : Nat) (b : Int) (k : Nat) (G : List Arc) : Prop :=
  𝓖.plain.Seq G ∧ (∀ g ∈ G, 2 * 𝓖.level x ≤ 𝓖.rank g ∧ 𝓖.rank g < R) ∧ b ≤ 𝓖.plain.span x G h ∧ k ≤ G.length

/-- How many levels an arc rises. -/
def up (𝓖 : Grid) (g : Arc) : Nat := if 𝓖.rises g then 1 else 0

/-- The last arc of a sequence. -/
theorem Upto.last {x h R : Nat} {b : Int} {k : Nat} {G : List Arc} (u : 𝓖.Upto x h R b (k + 1) G) :
    ∃ g ∈ 𝓖.arcs.filter fun g => 2 * 𝓖.level x ≤ 𝓖.rank g ∧ 𝓖.rank g < R, ∃ G', G = G' ++ [g] ∧
      𝓖.Upto x g.tail (𝓖.rank g) (b - 𝓖.plain.gain g + 6 * 𝓖.need g.head h) k G' := by
  obtain ⟨s, ranks, pts, len⟩ := u
  have some : G ≠ [] := by rintro rfl; simp at len
  obtain ⟨G', g, rfl⟩ : ∃ G' g, G = G' ++ [g] := ⟨_, _, (List.dropLast_concat_getLast some).symm⟩
  have hg := ranks g (by simp)
  have sorted := List.pairwise_append.1 s.2
  refine ⟨g, List.mem_filter.2 ⟨s.1 g (by simp), by simpa using hg⟩, G', rfl, ⟨fun a ha => s.1 a (by simp [ha]), sorted.1⟩, fun a ha =>
    ⟨(ranks a (by simp [ha])).1, sorted.2.2 a ha g (by simp)⟩, ?_, by simpa using len⟩
  rw [Rule.span_append] at pts
  have l : 𝓖.plain.loss g.head h = 6 * 𝓖.need g.head h := rfl
  rw [Rule.span, l] at pts; omega

theorem Ok.level_pos (ok : 𝓖.Ok) (top : 1 ≤ 𝓖.top) {z : Nat} (h : z ≤ 𝓖.n) : 1 ≤ 𝓖.level z := by
  by_cases e : z < 𝓖.n
  · rw [level_inner e]; exact (ok.level z e).1
  · rw [show z = 𝓖.far by simp only [far]; omega, level_far]; exact top

/-- Where the arcs of a window can start and stop. -/
theorem Ok.arc_ends (ok : 𝓖.Ok) {g : Arc} (hg : g ∈ 𝓖.arcs) {x : Nat} (low : 2 * 𝓖.level x ≤ 𝓖.rank g) :
    g.tail ≤ 𝓖.near ∧ g.head ≤ 𝓖.n ∧ 𝓖.level x ≤ 𝓖.level g.tail ∧ 1 ≤ 𝓖.level g.head ∧ 𝓖.rank g = 2 * 𝓖.level g.tail + 𝓖.up g ∧
      𝓖.level g.head = 𝓖.level g.tail + 𝓖.up g ∧ 𝓖.plain.gain g = 9 * (𝓖.level g.head : Int) + 1 - (9 * 𝓖.level g.tail + 2 * 𝓖.up g) ∧
        𝓖.up g ≤ 1 := by
  have r := ok.ranks hg
  have g1 : 𝓖.plain.gain g = if 𝓖.rises g then (8 : Int) else 1 := rfl
  have ends := ok.ends_le hg
  have top : 1 ≤ 𝓖.level g.head := by
    rcases (ok.arc hg).1 with ⟨_, h, l⟩ | ⟨t, h, l⟩ | ⟨_, h, _⟩ | ⟨_, h, _, _⟩
    · rw [level_inner h]; omega
    · rw [h, level_far]; omega
    · rw [level_inner h]; exact (ok.level _ h).1
    · rw [level_inner h]; exact (ok.level _ h).1
  have head : g.head ≤ 𝓖.n := by
    rcases (ok.arc hg).1 with ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _⟩ | ⟨_, h, _, _⟩
    · exact Nat.le_of_lt h
    · exact Nat.le_of_eq h
    · exact Nat.le_of_lt h
    · exact Nat.le_of_lt h
  rw [g1]
  simp only [rank, up] at *
  rcases r with ⟨p, r, l⟩ | ⟨p, r, l⟩
  · rw [r]; simp only [if_true]; omega
  · rw [r]; simp only [Bool.false_eq_true, if_false]; omega

/-- **No sequence has more points.** -/
theorem Ok.upto_most (ok : 𝓖.Ok) {x h f : Nat} {b : Int} {k : Nat} {G : List Arc} (le : 𝓖.level x ≤ 𝓖.level h) (hf : f ≤ 1)
    (u : 𝓖.Upto x h (2 * 𝓖.level h + f) b k G) : b ≤ 9 * ((𝓖.level h : Int) - 𝓖.level x) + f := by
  obtain ⟨m, hm⟩ : ∃ m, m = G.length := ⟨_, rfl⟩
  induction m generalizing h f b k G with
  | zero =>
    obtain rfl := List.length_eq_zero_iff.1 hm.symm
    have := u.2.2.1
    have l : 𝓖.plain.loss x h = 6 * 𝓖.need x h := rfl
    rw [Rule.span, l] at this; omega
  | succ m ih =>
    obtain ⟨g, hg, G', rfl, u'⟩ := Upto.last (k := 0) ⟨u.1, u.2.1, u.2.2.1, by omega⟩
    obtain ⟨hg, r⟩ := List.mem_filter.1 hg
    simp only [Bool.decide_and, Bool.and_eq_true, decide_eq_true_eq] at r
    obtain ⟨_, _, lt, _, e, l, gain, u1⟩ := ok.arc_ends hg r.1
    rw [e] at u'
    have := ih lt u1 u' (by simpa using hm)
    rw [gain] at this
    omega

/-- A function, some steps later. -/
def late (f : Nat → Rat) (k j : Nat) : Rat := if k ≤ j then f (j - k) else 0

/-- Numbers for the sequences from one start, by the place where they stop and by the missing points. -/
structure Sums where
  /-- With one arc or more: `some 0` without the sideways arcs on the last level, and `some 1` with them. -/
  some : Nat → Nat → Nat → Rat
  /-- For the sequence without arcs. -/
  empty : Nat → Nat → Rat
  /-- With one arc or more, and with two or more, where the last arc leads to the place. -/
  last : Nat → Nat → Rat
  twice : Nat → Nat → Rat
  /-- The same with one arc or more, if the last one is an arc up. -/
  rising : Nat → Nat → Rat

/-- The sideways arcs that lead to a place, and the arcs up. -/
def sidesTo (𝓖 : Grid) (z : Nat) : List Arc := 𝓖.arcs.filter fun g => g.head = z && !𝓖.rises g
def upsTo (𝓖 : Grid) (z : Nat) : List Arc := 𝓖.arcs.filter fun g => g.head = z && 𝓖.rises g

/-- The points that are lost between a place and the stop. -/
def lost (𝓖 : Grid) (z h : Nat) : Nat := 6 * 𝓖.need z h + 9 * (𝓖.level h - 𝓖.level z)

/-- The places on the level of `h`, and the ones below it. -/
def beside (𝓖 : Grid) (h : Nat) : List Nat := (List.range (𝓖.n + 1)).filter fun z => 𝓖.level z = 𝓖.level h
def under (𝓖 : Grid) (h : Nat) : List Nat := (List.range (𝓖.n + 1)).filter fun z => 𝓖.level z < 𝓖.level h

/-- The numbers follow from each other, for less than `m` missing points. -/
structure Sums.Ok (𝓢 : Sums) (𝓖 : Grid) (π : Nat → Rat) (x m : Nat) : Prop where
  some_nonneg : ∀ f h j, 0 ≤ 𝓢.some f h j
  empty_nonneg : ∀ h j, 0 ≤ 𝓢.empty h j
  last_nonneg : ∀ h j, 0 ≤ 𝓢.last h j
  twice_nonneg : ∀ h j, 0 ≤ 𝓢.twice h j
  rising_nonneg : ∀ h j, 0 ≤ 𝓢.rising h j
  start : ∀ h ≤ 𝓖.near, 𝓖.level x ≤ 𝓖.level h → ∀ j < m, 𝓖.lost x h ≤ j → 1 ≤ 𝓢.empty h j
  rise : ∀ z ≤ 𝓖.n, 1 ≤ 𝓖.level z → ∀ j < m,
    rsum (𝓖.upsTo z) (fun g => π g.edge * (𝓢.some 1 g.tail j + late (𝓢.empty g.tail) 1 j)) ≤ 𝓢.rising z j
  once : ∀ z ≤ 𝓖.n, 1 ≤ 𝓖.level z → ∀ j < m, rsum (𝓖.sidesTo z) (fun g => π g.edge * (𝓢.some 0 g.tail j + 𝓢.empty g.tail j)) +
    rsum (𝓖.upsTo z) (fun g => π g.edge * (late (𝓢.some 1 g.tail) 1 j + late (𝓢.empty g.tail) 2 j)) ≤ 𝓢.last z j
  more : ∀ z ≤ 𝓖.n, 1 ≤ 𝓖.level z → ∀ j < m, rsum (𝓖.sidesTo z) (fun g => π g.edge * 𝓢.some 0 g.tail j) +
    rsum (𝓖.upsTo z) (fun g => π g.edge * late (𝓢.some 1 g.tail) 1 j) ≤ 𝓢.twice z j
  low : ∀ h ≤ 𝓖.n, 1 ≤ 𝓖.level h → ∀ j < m, rsum (𝓖.under h) (fun z => late (𝓢.last z) (𝓖.lost z h - 1) j) +
    rsum (𝓖.beside h) (fun z => late (𝓢.rising z) (𝓖.lost z h) j) ≤ 𝓢.some 0 h j
  all : ∀ h ≤ 𝓖.n, 1 ≤ 𝓖.level h → ∀ j < m, rsum (𝓖.under h ++ 𝓖.beside h) (fun z => late (𝓢.last z) (𝓖.lost z h) j) ≤ 𝓢.some 1 h j

theorem late_nonneg {f : Nat → Rat} (nonneg : ∀ j, 0 ≤ f j) (k j : Nat) : 0 ≤ late f k j := by
  rw [late]; split
  · exact nonneg _
  · exact Rat.le_refl

theorem late_late (f : Nat → Rat) (k l j : Nat) : late (late f k) l j = late f (l + k) j := by
  simp only [late]
  by_cases h : l + k ≤ j
  · rw [if_pos (by omega), if_pos (by omega), if_pos h, Nat.sub_sub]
  · rw [if_neg h]; split
    · rw [if_neg (by omega)]
    · rfl

theorem late_add (f g : Nat → Rat) (k j : Nat) : late (fun j => f j + g j) k j = late f k j + late g k j := by
  simp only [late]; split
  · rfl
  · exact (Rat.add_zero 0).symm

theorem late_sum {α : Type} (l : List α) (f : α → Nat → Rat) (k j : Nat) :
    late (fun j => rsum l fun a => f a j) k j = rsum l fun a => late (f a) k j := by
  simp only [late]; split
  · rfl
  · exact (rsum_zero l).symm

theorem late_mul (c : Rat) (f : Nat → Rat) (k j : Nat) : late (fun j => c * f j) k j = c * late f k j := by
  simp only [late]; split
  · rfl
  · exact (Rat.mul_zero c).symm

/-- A sum over arcs, by the places where they end. -/
theorem rsum_heads {X : List Arc} {L : List Nat} {F : Arc → Rat} (nonneg : ∀ g ∈ X, 0 ≤ F g) (mem : ∀ g ∈ X, g.head ∈ L) :
    rsum X F ≤ rsum L fun z => rsum (X.filter fun g => g.head = z) F := by
  induction X with
  | nil => exact rsum_nonneg fun z _ => Rat.le_refl
  | cons g X ih =>
    replace ih := ih (fun a ha => nonneg a (by simp [ha])) fun a ha => mem a (by simp [ha])
    have g0 := nonneg g (by simp)
    have cut : rsum L (fun z => rsum ((g :: X).filter fun g => g.head = z) F) =
        rsum L (fun z => if g.head = z then F g else 0) + rsum L fun z => rsum (X.filter fun g => g.head = z) F := by
      rw [← rsum_add]
      refine rsum_congr fun z _ => ?_
      rw [List.filter_cons]
      by_cases h : g.head = z
      · simp [h]
      · simp [h, Rat.zero_add]
    have one : F g ≤ rsum L fun z => if g.head = z then F g else 0 := by
      have hg := mem g (by simp)
      clear ih cut mem nonneg
      induction L with
      | nil => simp at hg
      | cons z L ih =>
        rw [rsum_cons]
        have rest : 0 ≤ rsum L fun z => if g.head = z then F g else 0 := rsum_nonneg fun z _ => by
          split
          · exact g0
          · exact Rat.le_refl
        by_cases h : g.head = z
        · rw [if_pos h]; grind
        · rw [if_neg h, Rat.zero_add]; exact ih ((List.mem_cons.1 hg).resolve_left h)
    rw [cut, rsum_cons]; grind

theorem rsum_filter_two {α : Type} (l : List α) (p : α → Bool) (f : α → Rat) :
    rsum l f = rsum (l.filter fun a => !p a) f + rsum (l.filter p) f := by
  induction l with
  | nil => exact (Rat.add_zero 0).symm
  | cons a l ih => simp only [List.filter_cons]; cases p a <;> simp [ih] <;> grind

private theorem of_eq {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

namespace Sums
variable {𝓢 : Sums} {x m : Nat}

/-- What the sequences before the arc `g` cost, for those with one arc or more there, and for all. -/
def tail (𝓢 : Sums) (𝓖 : Grid) (one : Bool) (g : Arc) (j : Nat) : Rat :=
  𝓢.some (𝓖.up g) g.tail j + if one then 0 else late (𝓢.empty g.tail) (𝓖.up g) j

theorem Ok.tail_nonneg (s : 𝓢.Ok 𝓖 π x m) (one : Bool) (g : Arc) (j : Nat) : 0 ≤ 𝓢.tail 𝓖 one g j := by
  rw [tail]
  have := s.some_nonneg (𝓖.up g) g.tail j
  have := late_nonneg (s.empty_nonneg g.tail) (𝓖.up g) j
  split <;> grind

/-- The numbers for the last arc: with one arc or more before it, or with any number. -/
def ends (𝓢 : Sums) (one : Bool) (z : Nat) : Nat → Rat := if one then 𝓢.twice z else 𝓢.last z

/-- All arcs that lead to a place. -/
theorem Ok.arcs_to (s : 𝓢.Ok 𝓖 π x m) (one : Bool) {z j : Nat} (hz : z ≤ 𝓖.n) (hz1 : 1 ≤ 𝓖.level z) (hj : j < m) (t : Nat) :
    rsum (𝓖.sidesTo z) (fun g => π g.edge * late (𝓢.tail 𝓖 one g) t j) +
      rsum (𝓖.upsTo z) (fun g => π g.edge * late (𝓢.tail 𝓖 one g) (t + 1) j) ≤ late (𝓢.ends one z) t j := by
  have side : ∀ g ∈ 𝓖.sidesTo z, 𝓖.up g = 0 := fun g hg => by
    have := (List.mem_filter.1 hg).2
    simp only [Bool.and_eq_true, Bool.not_eq_true'] at this
    rw [up, this.2]; rfl
  have rise : ∀ g ∈ 𝓖.upsTo z, 𝓖.up g = 1 := fun g hg => by
    have := (List.mem_filter.1 hg).2
    simp only [Bool.and_eq_true] at this
    rw [up, this.2]; rfl
  by_cases le : t ≤ j
  · have a : rsum (𝓖.sidesTo z) (fun g => π g.edge * late (𝓢.tail 𝓖 one g) t j) =
        rsum (𝓖.sidesTo z) fun g => π g.edge * (𝓢.some 0 g.tail (j - t) + if one then 0 else 𝓢.empty g.tail (j - t)) :=
      rsum_congr fun g hg => by rw [late, if_pos le, tail, side g hg]; simp only [late, Nat.zero_le, if_true, Nat.sub_zero]
    have b : rsum (𝓖.upsTo z) (fun g => π g.edge * late (𝓢.tail 𝓖 one g) (t + 1) j) = rsum (𝓖.upsTo z) fun g =>
        π g.edge * (late (𝓢.some 1 g.tail) 1 (j - t) + if one then 0 else late (𝓢.empty g.tail) 2 (j - t)) :=
      rsum_congr fun g hg => by
        have e : (fun j => 𝓢.tail 𝓖 one g j) = fun j => 𝓢.some 1 g.tail j + if one then 0 else late (𝓢.empty g.tail) 1 j := by
          funext j; rw [tail, rise g hg]
        have := late_late (𝓢.tail 𝓖 one g) 1 t j
        rw [← this, late, if_pos le, show 𝓢.tail 𝓖 one g = _ from e, late_add]
        cases one
        · simp only [Bool.false_eq_true, if_false]; rw [show late (fun j => late (𝓢.empty g.tail) 1 j) 1 (j - t) = _ from late_late _ 1 1 _]
        · simp only [if_true]; rw [show late (fun _ => (0 : Rat)) 1 (j - t) = 0 by rw [late]; split <;> rfl]
    rw [a, b, late, if_pos le, ends]
    cases one
    · exact s.once z hz hz1 _ (by omega)
    · simp only [if_true, Rat.add_zero]; exact s.more z hz hz1 _ (by omega)
  · have zero (X : List Arc) (f : Arc → Nat → Rat) {u : Nat} (h : ¬ u ≤ j) : rsum X (fun g => π g.edge * late (f g) u j) = 0 := by
      rw [← rsum_zero X]; exact rsum_congr fun g _ => by rw [late, if_neg h, Rat.mul_zero]
    rw [zero _ _ le, zero _ _ (by omega), late, if_neg le, Rat.add_zero]; exact Rat.le_refl

/-- The arcs up that lead to a place. -/
theorem Ok.ups_to (s : 𝓢.Ok 𝓖 π x m) {z j : Nat} (hz : z ≤ 𝓖.n) (hz1 : 1 ≤ 𝓖.level z) (hj : j < m) (t : Nat) :
    rsum (𝓖.upsTo z) (fun g => π g.edge * late (𝓢.tail 𝓖 false g) t j) ≤ late (𝓢.rising z) t j := by
  by_cases le : t ≤ j
  · rw [late, if_pos le]
    refine Rat.le_trans (rsum_le fun g hg => ?_) (s.rise z hz hz1 _ (show j - t < m by omega))
    have := (List.mem_filter.1 hg).2
    simp only [Bool.and_eq_true] at this
    rw [late, if_pos le, tail, up, this.2]
    simp only [if_true, Bool.false_eq_true, if_false]; exact Rat.le_refl
  · rw [late, if_neg le, ← rsum_zero (𝓖.upsTo z)]
    exact rsum_le fun g _ => by rw [late, if_neg le, Rat.mul_zero]; exact Rat.le_refl

/-- What the sequences to `h` with one arc or more cost: the ones that come from below, and the ones on its level. -/
def total (𝓢 : Sums) (𝓖 : Grid) (one : Bool) (f h j : Nat) : Rat :=
  rsum (𝓖.under h) (fun z => late (𝓢.ends one z) (𝓖.lost z h + f - 1) j) +
    rsum (𝓖.beside h) fun z => late (if f = 0 then 𝓢.rising z else 𝓢.ends one z) (𝓖.lost z h) j

/-- **One more arc.** -/
theorem Ok.step (s : 𝓢.Ok 𝓖 π x m) (ok : 𝓖.Ok) (top : 1 ≤ 𝓖.top) (nonneg : ∀ i, 0 ≤ π i) (one : Bool) {h f : Nat}
    (hf : f = 1 ∨ f = 0 ∧ one = false)
    (before : ∀ g ∈ 𝓖.arcs, 2 * 𝓖.level x ≤ 𝓖.rank g → 𝓖.rank g < 2 * 𝓖.level h + f → ∀ j < m, Cost π
      (𝓖.Upto x g.tail (𝓖.rank g) (9 * ((𝓖.level g.tail : Int) - 𝓖.level x) + 𝓖.up g - j) (if one then 1 else 0)) (𝓢.tail 𝓖 one g j))
    {j : Nat} (hj : j < m) :
    Cost π (𝓖.Upto x h (2 * 𝓖.level h + f) (9 * ((𝓖.level h : Int) - 𝓖.level x) + f - j) ((if one then 1 else 0) + 1))
      (𝓢.total 𝓖 one f h j) := by
  let X := 𝓖.arcs.filter fun g => 2 * 𝓖.level x ≤ 𝓖.rank g ∧ 𝓖.rank g < 2 * 𝓖.level h + f
  let F (g : Arc) : Rat := late (𝓢.tail 𝓖 one g) (𝓖.lost g.head h + f + 𝓖.up g - 1) j
  have mem : ∀ g ∈ X, g ∈ 𝓖.arcs ∧ 2 * 𝓖.level x ≤ 𝓖.rank g ∧ 𝓖.rank g < 2 * 𝓖.level h + f := fun g hg => by
    have := List.mem_filter.1 hg
    simpa only [Bool.decide_and, Bool.and_eq_true, decide_eq_true_eq] using this
  have F0 : ∀ g, 0 ≤ F g := fun g => late_nonneg (s.tail_nonneg one g) _ _
  refine (Cost.snoc nonneg (X := X) (f := F) (fun g hg => ?_) fun G u => Upto.last u).mono (fun _ p => p) ?_
  · -- the sequences before the arc `g`
    obtain ⟨hg, lo, hi⟩ := mem g hg
    obtain ⟨_, _, lt, _, e, l, gain, u1⟩ := ok.arc_ends hg lo
    have pos : 1 ≤ 𝓖.lost g.head h + f + 𝓖.up g := by rw [lost]; omega
    by_cases le : 𝓖.lost g.head h + f + 𝓖.up g - 1 ≤ j
    · simp only [F, late, if_pos le]
      refine (before g hg lo hi (j - (𝓖.lost g.head h + f + 𝓖.up g - 1)) (by omega)).mono (fun G u => ?_) Rat.le_refl
      obtain ⟨a, b, c, d⟩ := u
      refine ⟨a, b, Int.le_trans ?_ c, d⟩
      rw [gain]; simp only [lost] at *; omega
    · simp only [F, late, if_neg le]
      refine Cost.none fun G u => ?_
      rw [e] at u
      have := ok.upto_most lt u1 u
      rw [gain] at this
      simp only [lost] at *; omega
  · -- the sum over all last arcs
    have heads : ∀ g ∈ X, g.head ∈ 𝓖.under h ++ 𝓖.beside h := fun g hg => by
      obtain ⟨hg, lo, hi⟩ := mem g hg
      obtain ⟨_, hn, _, _, e, l, _, _⟩ := ok.arc_ends hg lo
      rw [List.mem_append, under, beside, List.mem_filter, List.mem_filter, List.mem_range, decide_eq_true_eq, decide_eq_true_eq]
      omega
    refine Rat.le_trans (rsum_heads (L := 𝓖.under h ++ 𝓖.beside h) (fun g _ => Rat.mul_nonneg (nonneg _) (F0 g)) heads) ?_
    rw [rsum_append, total]
    have parts (z : Nat) (t : Nat) (hz : z ≤ 𝓖.n) (l1 : 1 ≤ 𝓖.level z) (ht : t + 1 = 𝓖.lost z h + f) :
        rsum (X.filter fun g => g.head = z) (fun g => π g.edge * F g) ≤ late (𝓢.ends one z) t j := by
      refine Rat.le_trans ?_ (s.arcs_to one hz l1 hj t)
      rw [rsum_filter_two _ 𝓖.rises]
      have cut (p : Arc → Bool) (u : Nat) (hp : ∀ g, g.head = z → p g = true → 𝓖.lost g.head h + f + 𝓖.up g - 1 = u) :
          rsum ((X.filter fun g => g.head = z).filter p) (fun g => π g.edge * F g) ≤
            rsum (𝓖.arcs.filter fun g => g.head = z && p g) fun g => π g.edge * late (𝓢.tail 𝓖 one g) u j := by
        rw [List.filter_filter, List.filter_filter]
        refine Rat.le_trans
          (rsum_filter_mono (q := fun g => g.head = z && p g) (fun g _ => Rat.mul_nonneg (nonneg _) (F0 g)) fun g _ c => ?_)
          (of_eq (rsum_congr fun g hg => ?_))
        · simp only [Bool.and_eq_true] at c ⊢; exact ⟨c.1.2, c.1.1⟩
        · have := (List.mem_filter.1 hg).2
          simp only [Bool.and_eq_true, decide_eq_true_eq] at this
          simp only [F, hp g this.1 this.2]
      refine add_le_add (cut (fun a => !𝓖.rises a) t fun g e r => ?_) (cut 𝓖.rises (t + 1) fun g e r => ?_)
      · have : 𝓖.up g = 0 := by rw [up]; simp at r; rw [r]; rfl
        rw [e, this]; omega
      · have : 𝓖.up g = 1 := by rw [up, r]; rfl
        rw [e, this]; omega
    refine add_le_add ?_ (rsum_le fun z hz => ?_)
    · refine rsum_le fun z hz => ?_
      have hz := List.mem_filter.1 hz
      simp only [List.mem_range, decide_eq_true_eq] at hz
      exact parts z _ (by omega) (ok.level_pos top (by omega)) (by rw [lost]; omega)
    · have hz := List.mem_filter.1 hz
      simp only [List.mem_range, decide_eq_true_eq] at hz
      have l1 : 1 ≤ 𝓖.level z := ok.level_pos top (by omega)
      rcases hf with rfl | ⟨rfl, rfl⟩
      · rw [if_neg (by decide)]; exact parts z _ (by omega) l1 rfl
      · -- the sideways arcs on the last level come too late
        rw [if_pos rfl]
        refine Rat.le_trans ?_ (s.ups_to (by omega) l1 hj _)
        rw [List.filter_filter]
        have only : ∀ g ∈ 𝓖.arcs, (decide (g.head = z) && decide (2 * 𝓖.level x ≤ 𝓖.rank g ∧ 𝓖.rank g < 2 * 𝓖.level h + 0)) = true →
            (decide (g.head = z) && 𝓖.rises g) = true := fun g hg c => by
          simp only [Bool.and_eq_true, decide_eq_true_eq] at c ⊢
          refine ⟨c.1, ?_⟩
          rcases ok.ranks hg with ⟨_, r, _⟩ | ⟨_, _, l⟩
          · exact r
          · have := c.2.2; rw [rank] at this; rw [c.1] at l this; omega
        refine Rat.le_trans (rsum_filter_mono (fun g _ => Rat.mul_nonneg (nonneg _) (F0 g)) only) (of_eq (rsum_congr fun g hg => ?_))
        have := (List.mem_filter.1 hg).2
        simp only [Bool.and_eq_true, decide_eq_true_eq] at this
        simp only [F, up, this.1, this.2, if_true, Nat.add_zero, Nat.add_sub_cancel]

theorem Ok.total_le (s : 𝓢.Ok 𝓖 π x m) (ok : 𝓖.Ok) (top : 1 ≤ 𝓖.top) {h f j : Nat} (hh : h ≤ 𝓖.n) (hf : f ≤ 1) (hj : j < m) :
    𝓢.total 𝓖 false f h j ≤ 𝓢.some f h j := by
  have h1 := ok.level_pos top hh
  rcases Nat.le_one_iff_eq_zero_or_eq_one.1 hf with rfl | rfl
  · exact s.low h hh h1 j hj
  · have := s.all h hh h1 j hj
    rwa [rsum_append] at this

/-- **The numbers are limits**: for the sequences to `h` with one arc or more, and for all of them. -/
theorem Ok.limits (s : 𝓢.Ok 𝓖 π x m) (ok : 𝓖.Ok) (top : 1 ≤ 𝓖.top) (nonneg : ∀ i, 0 ≤ π i) (R : Nat) :
    ∀ h ≤ 𝓖.near, 𝓖.level x ≤ 𝓖.level h → ∀ f ≤ 1, 2 * 𝓖.level h + f = R → ∀ j < m,
      Cost π (𝓖.Upto x h R (9 * ((𝓖.level h : Int) - 𝓖.level x) + f - j) 1) (𝓢.some f h j) ∧
        Cost π (𝓖.Upto x h R (9 * ((𝓖.level h : Int) - 𝓖.level x) + f - j) 0) (𝓢.some f h j + late (𝓢.empty h) f j) := by
  induction R using Nat.strongRecOn with
  | ind R ih =>
  intro h hh le f hf e j hj
  have one : Cost π (𝓖.Upto x h R (9 * ((𝓖.level h : Int) - 𝓖.level x) + f - j) 1) (𝓢.some f h j) := by
    by_cases hn : h ≤ 𝓖.n
    · subst e
      refine (s.step ok top nonneg false ((Nat.le_one_iff_eq_zero_or_eq_one.1 hf).symm.imp_right fun h => ⟨h, rfl⟩)
        (fun g hg lo hi j hj => ?_) hj).mono (fun _ p => p) (s.total_le ok top hn hf hj)
      obtain ⟨tn, _, lt, _, e, _, _, u1⟩ := ok.arc_ends hg lo
      have := (ih (𝓖.rank g) hi g.tail tn lt (𝓖.up g) u1 e.symm j hj).2
      simpa [tail] using this
    · -- no arc leads to the near side
      have l0 : 𝓖.level h = 0 := by rw [show h = 𝓖.near by simp only [near] at *; omega, level_near]
      refine (Cost.none fun G u => ?_).mono (fun _ p => p) (s.some_nonneg _ _ _)
      obtain ⟨g, hg, _⟩ := Upto.last (k := 0) u
      obtain ⟨hg, r⟩ := List.mem_filter.1 hg
      simp only [Bool.decide_and, Bool.and_eq_true, decide_eq_true_eq] at r
      obtain ⟨_, _, _, _, e', l, _, _⟩ := ok.arc_ends hg r.1
      omega
  refine ⟨one, ((Cost.nil (π := π) (A := 𝓖.lost x h + f ≤ j)).or one).mono (fun G u => ?_) ?_⟩
  · cases G with
    | cons g G => exact Or.inr ⟨u.1, u.2.1, u.2.2.1, by simp⟩
    | nil =>
      have := u.2.2.1
      have l : 𝓖.plain.loss x h = 6 * 𝓖.need x h := rfl
      rw [Rule.span, l] at this
      exact Or.inl ⟨rfl, by rw [lost]; omega⟩
  · have := late_nonneg (s.empty_nonneg h) f j
    by_cases c : 𝓖.lost x h + f ≤ j
    · rw [ind_true c, late, if_pos (by omega)]
      have := s.start h hh le (j - f) (by omega) (by omega)
      grind
    · rw [ind_false c]; grind

/-- **A window with one arc or more.** -/
theorem Ok.one (s : 𝓢.Ok 𝓖 π x m) (ok : 𝓖.Ok) (top : 1 ≤ 𝓖.top) (nonneg : ∀ i, 0 ≤ π i) {h j : Nat} (hh : h ≤ 𝓖.n)
    (le : 𝓖.level x ≤ 𝓖.level h) (hj : j < m) :
    Cost π (𝓖.Between x h (9 * ((𝓖.level h : Int) - 𝓖.level x) + 1 - j) 1) (𝓢.some 1 h j) :=
  (s.limits ok top nonneg _ h (Nat.le_succ_of_le hh) le 1 (Nat.le_refl _) rfl j hj).1.mono
    (fun _ p => ⟨p.1, fun g hg => ⟨(p.2.1 g hg).1, Nat.lt_succ_of_le (p.2.1 g hg).2⟩, p.2.2.1, p.2.2.2⟩) Rat.le_refl

/-- **A window with two arcs or more.** -/
theorem Ok.two (s : 𝓢.Ok 𝓖 π x m) (ok : 𝓖.Ok) (top : 1 ≤ 𝓖.top) (nonneg : ∀ i, 0 ≤ π i) {h j : Nat} (hj : j < m) :
    Cost π (𝓖.Between x h (9 * ((𝓖.level h : Int) - 𝓖.level x) + 1 - j) 2)
      (rsum (𝓖.under h ++ 𝓖.beside h) fun z => late (𝓢.twice z) (𝓖.lost z h) j) := by
  refine (s.step ok top nonneg true (Or.inl rfl) (fun g hg lo hi j hj => ?_) hj).mono
    (fun _ p => ⟨p.1, fun g hg => ⟨(p.2.1 g hg).1, Nat.lt_succ_of_le (p.2.1 g hg).2⟩, p.2.2.1, p.2.2.2⟩) ?_
  · obtain ⟨tn, _, lt, _, e, _, _, u1⟩ := ok.arc_ends hg lo
    have := (s.limits ok top nonneg _ g.tail tn lt (𝓖.up g) u1 e.symm j hj).1
    simpa [tail, Rat.add_zero] using this
  · rw [rsum_append]; exact Rat.le_refl

end Sums
end Grid
end LerProof
