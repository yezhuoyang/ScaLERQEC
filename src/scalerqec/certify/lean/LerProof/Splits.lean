import LerProof.Reading
/-!
# A lower end from ways that are split into two readings

A *split* is a way across the strip whose arcs are divided into two sequences `F` and `A`.  The marks `F` with some marks
elsewhere, and the marks `A` with the same marks elsewhere, have the same syndrome and different observables.  Both patterns
give a share to the split if `F` and `A` are their readings.  A pattern has only one reading (`Rule.Best.unique`), so its shares
add up to at most 1 if the shares of all splits with the same reading do (`Rule.floor_splits`).

`Rule.calm_split` is the lower limit of the probability that both are readings: some edges `N` stay without a mark, and no set of
the list `𝓡` is marked, where `N` and `𝓡` have something in each window of `F` and of `A`.
-/
namespace LerProof
open DecoderProof

/-- The edges of a list of arcs. -/
abbrev edgesOf (S : List Arc) : List Nat := S.map Arc.edge

/-- A way whose arcs are divided into two sequences, with the shares that it takes from the two patterns. -/
structure SplitWay where
  F : List Arc
  A : List Arc
  first : Rat
  second : Rat

namespace Rule
variable {R : Rule}

/-- Both parts of the split are readings, for the marks of `y` outside of the way. -/
def Both (R : Rule) (w : SplitWay) (y : Choice) : Prop :=
  R.Best w.F (Swap.fill (edgesOf w.F) (edgesOf w.A) y) ∧ R.Best w.A (Swap.fill (edgesOf w.A) (edgesOf w.F) y)

/-- What a split has to satisfy, if `wrong` is the set of patterns for which a decoder errs. -/
structure SplitOk (R : Rule) (π : Nat → Rat) (wrong : Choice → Prop) (w : SplitWay) (mass : Rat) : Prop where
  seqF : R.Seq w.F
  seqA : R.Seq w.A
  nodup : (edgesOf w.F ++ edgesOf w.A).Nodup
  errs : ∀ y, wrong (Swap.fill (edgesOf w.F) (edgesOf w.A) y) ∨ wrong (Swap.fill (edgesOf w.A) (edgesOf w.F) y)
  first_nonneg : 0 ≤ w.first
  second_nonneg : 0 ≤ w.second
  mass_nonneg : 0 ≤ mass
  below_first : mass ≤ w.first * Swap.chance π (edgesOf w.F) (edgesOf w.A)
  below_second : mass ≤ w.second * Swap.chance π (edgesOf w.A) (edgesOf w.F)

/-- The shares that one pattern gives away: only splits with its reading count. -/
private theorem shares_le {ws : List (SplitWay × Rat)} {y : Choice} {part : SplitWay → List Arc} {share : SplitWay → Rat}
    {on : SplitWay → Prop} (nonneg : ∀ w ∈ ws, 0 ≤ share w.1)
    (reading : ∀ w ∈ ws, on w.1 → R.Best (part w.1) y ∧ R.Seq (part w.1) ∧ ∀ a ∈ part w.1, y a.edge = true)
    (once : ∀ es, rsum ws (fun w => share w.1 * ind (edgesOf (part w.1) = es)) ≤ 1) :
    rsum ws (fun w => share w.1 * ind (on w.1)) ≤ 1 := by
  by_cases some : ∃ w ∈ ws, on w.1
  · obtain ⟨w₀, h₀, o₀⟩ := some
    obtain ⟨b₀, s₀, m₀⟩ := reading w₀ h₀ o₀
    refine Rat.le_trans (rsum_le fun w hw => ?_) (once (edgesOf (part w₀.1)))
    refine Rat.mul_le_mul_of_nonneg_left (ind_mono fun o => ?_) (nonneg w hw)
    obtain ⟨b, s, m⟩ := reading w hw o
    exact b.unique b₀ s s₀ m m₀
  · rw [rsum_congr (g := fun _ => 0) fun w hw => by rw [ind_false fun o => some ⟨w, hw, o⟩, Rat.mul_zero], rsum_zero]
    decide

variable {E : (Choice → Rat) → Rat} {π : Nat → Rat}

/-- **The lower end for every decoder.**  If the shares of the splits with the same first part add up to at most 1, and those with
the same second part too, then twice the probability to be wrong is at least the sum of the masses times the probability that
both parts are readings. -/
theorem floor_splits (law : Product E π) {wrong : Choice → Prop} {ws : List (SplitWay × Rat)}
    (ok : ∀ w ∈ ws, R.SplitOk π wrong w.1 w.2)
    (once : ∀ es, rsum ws (fun w => w.1.first * ind (edgesOf w.1.F = es)) ≤ 1)
    (twice : ∀ es, rsum ws (fun w => w.1.second * ind (edgesOf w.1.A = es)) ≤ 1) :
    rsum ws (fun w => w.2 * E fun y => ind (R.Both w.1 y)) ≤ 2 * E fun y => ind (wrong y) := by
  let swap (w : SplitWay) : Swap := ⟨edgesOf w.F, edgesOf w.A, w.first, w.second, R.Both w⟩
  have key := law.floor_swaps (wrong := wrong) (ws := ws.map fun w => (swap w.1, w.2)) (by
      intro v hv
      obtain ⟨w, hw, rfl⟩ := List.mem_map.1 hv
      have o := ok w hw
      refine ⟨o.nodup, fun i hi y b => ?_, o.errs, o.mass_nonneg, o.below_first, o.below_second⟩
      show Both R w.1 (put y i b) = Both R w.1 y
      rw [Both, Both, Swap.fill_put _ _ hi, Swap.fill_put _ _ (List.mem_append.2 (List.mem_append.1 hi).symm)])
    (by
      intro y
      rw [rsum_map]
      refine shares_le (R := R) (y := y) (part := SplitWay.F) (share := SplitWay.first) (on := fun w => (swap w).One y)
        (fun w hw => (ok w hw).first_nonneg) (fun w hw o => ?_) once
      refine ⟨?_, (ok w hw).seqF, fun a ha => o.1 _ (List.mem_map_of_mem ha)⟩
      have := o.2.2.1
      rwa [Swap.fill_self o.1 o.2.1] at this)
    (by
      intro y
      rw [rsum_map]
      refine shares_le (R := R) (y := y) (part := SplitWay.A) (share := SplitWay.second) (on := fun w => (swap w).Two y)
        (fun w hw => (ok w hw).second_nonneg) (fun w hw o => ?_) twice
      refine ⟨?_, (ok w hw).seqA, fun a ha => o.1 _ (List.mem_map_of_mem ha)⟩
      have := o.2.2.2
      rwa [Swap.fill_self o.1 o.2.1] at this)
  rwa [rsum_map] at key

/-- The quiet edges `N` and the sets `𝓡` have something in each window of `F`, if the other part of the way has no marks. -/
def Covers (R : Rule) (F A : List Arc) (N : List Nat) (𝓡 : List (List Nat)) : Prop :=
  ∀ P M Q h z G, R.Window F P M Q h z G → (∀ g ∈ G, g.edge ∉ edgesOf A) → (∃ g ∈ G, g.edge ∈ N) ∨ edgesOf G ∈ 𝓡

private theorem best_fill (sound : Sound R) {F A : List Arc} (tight : R.Tight F) (seq : R.Seq F) {N : List Nat}
    {𝓡 : List (List Nat)} (covers : R.Covers F A N 𝓡) {y : Choice} (quiet : ∀ i ∈ N, y i = false)
    (none : ∀ J ∈ 𝓡, ¬ ∀ i ∈ J, y i = true) : R.Best F (Swap.fill (edgesOf F) (edgesOf A) y) := by
  refine best_of sound tight seq fun P M Q h z G w marks => ?_
  have outside (g : Arc) (hg : g ∈ G) : g.edge ∉ edgesOf A ∧ y g.edge = true := by
    have m := marks g hg
    rw [Swap.fill, if_neg (w.other g hg)] at m
    by_cases a : g.edge ∈ edgesOf A
    · rw [if_pos a] at m; exact absurd m (by decide)
    · rw [if_neg a] at m; exact ⟨a, m⟩
  rcases covers P M Q h z G w fun g hg => (outside g hg).1 with ⟨g, hg, n⟩ | r
  · have := (outside g hg).2
    rw [quiet _ n] at this; exact absurd this (by decide)
  · refine none _ r fun i hi => ?_
    obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hi
    exact (outside g hg).2

/-- **The probability that both parts are readings.** -/
theorem calm_split (law : Product E π) (sound : Sound R) {w : SplitWay} (tF : R.Tight w.F) (tA : R.Tight w.A) (sF : R.Seq w.F)
    (sA : R.Seq w.A) {N : List Nat} (nodup : N.Nodup) {𝓡 : List (List Nat)} (sets : ∀ J ∈ 𝓡, J.Nodup ∧ ∀ i ∈ J, i ∉ N)
    (cF : R.Covers w.F w.A N 𝓡) (cA : R.Covers w.A w.F N 𝓡) :
    wgt (fun i => 1 - π i) N * (1 - rsum 𝓡 (wgt π)) ≤ E fun y => ind (R.Both w y) :=
  Rat.le_trans (law.calm nodup sets) <| law.mono fun _ => ind_mono fun ⟨quiet, free⟩ =>
    ⟨best_fill sound tF sF cF quiet free, best_fill sound tA sA cA quiet free⟩

end Rule
end LerProof
