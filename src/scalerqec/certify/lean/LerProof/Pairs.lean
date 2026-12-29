import LerProof.Twins
/-!
# Pairs of patterns: a lower end for every decoder

Take a pattern of marks and flip the marks of a chain that no detector sees and that changes the observables.  The new
pattern has the same syndrome and other observables, so the two are twins (`Gives`).  A *swap* is such a chain
together with the marks that the first pattern has on it (`F`) and those that the second one has (`A`).  It takes a share of
each of the two patterns, and it asks for something elsewhere (`calm`).

If no pattern gives away more than itself (`once`, `twice`), then the pairs get shares with the total

    1/2 * sum over the swaps of  mass * (probability of `calm`),

where `mass` is at most the smaller one of the two products "share times probability of the marks on the chain"
(`Product.gives_swaps`).  Nothing here depends on where the swaps come from.
-/
namespace LerProof
open DecoderProof

/-- A chain along which two patterns are exchanged. -/
structure Swap where
  /-- The marks of the chain that the first pattern has. -/
  F : List Nat
  /-- The marks of the chain that the second pattern has. -/
  A : List Nat
  /-- The share that the swap takes of the first pattern. -/
  first : Rat
  /-- The share that it takes of the second pattern. -/
  second : Rat
  /-- What both patterns have to satisfy outside of the chain. -/
  calm : Choice → Prop

namespace Swap

/-- The pattern is a first one for the swap. -/
def One (w : Swap) (y : Choice) : Prop := (∀ i ∈ w.F, y i = true) ∧ (∀ i ∈ w.A, y i = false) ∧ w.calm y

/-- The pattern is a second one for the swap. -/
def Two (w : Swap) (y : Choice) : Prop := (∀ i ∈ w.A, y i = true) ∧ (∀ i ∈ w.F, y i = false) ∧ w.calm y

/-- The marks of the first set are there, those of the second one are not, and the others are as in `y`. -/
def fill (T S : List Nat) (y : Choice) : Choice := fun i => if i ∈ T then true else if i ∈ S then false else y i

/-- The mass of a swap: marks of `T` occur, those of `S` do not. -/
def chance (π : Nat → Rat) (T S : List Nat) : Rat := wgt π T * wgt (fun i => 1 - π i) S

/-- What a swap has to satisfy, if `Twin` says which patterns are twins. -/
structure Ok (π : Nat → Rat) (Twin : Choice → Choice → Prop) (w : Swap) (mass : Rat) : Prop where
  nodup : (w.F ++ w.A).Nodup
  apart : ∀ i ∈ w.F ++ w.A, ∀ y b, w.calm (put y i b) = w.calm y
  twins : ∀ y, Twin (fill w.F w.A y) (fill w.A w.F y)
  mass_nonneg : 0 ≤ mass
  below_first : mass ≤ w.first * chance π w.F w.A
  below_second : mass ≤ w.second * chance π w.A w.F

theorem fill_put (T S : List Nat) {i : Nat} (hi : i ∈ T ++ S) (y : Choice) (b : Bool) : fill T S (put y i b) = fill T S y := by
  funext j
  unfold fill
  by_cases t : j ∈ T
  · rw [if_pos t, if_pos t]
  · by_cases s : j ∈ S
    · rw [if_neg t, if_neg t, if_pos s, if_pos s]
    · have ne : j ≠ i := fun e => by rcases List.mem_append.1 (e ▸ hi) with h | h <;> contradiction
      simp only [if_neg t, if_neg s, put, if_neg ne]

/-- A pattern that has the marks `T` and not the marks `S` is its own filling. -/
theorem fill_self {T S : List Nat} {y : Choice} (t : ∀ i ∈ T, y i = true) (s : ∀ i ∈ S, y i = false) : fill T S y = y := by
  funext j
  unfold fill
  by_cases ht : j ∈ T
  · rw [if_pos ht, t j ht]
  · by_cases hs : j ∈ S
    · rw [if_neg ht, if_pos hs, s j hs]
    · rw [if_neg ht, if_neg hs]

end Swap

/-- The weights of a list depend only on the numbers at its positions. -/
private theorem wgt_agree {p q : Nat → Rat} {F : List Nat} (h : ∀ i ∈ F, p i = q i) : wgt p F = wgt q F := by
  induction F with
  | nil => rfl
  | cons i F ih => rw [wgt, wgt, h i (by simp), ih fun j hj => h j (by simp [hj])]

namespace Product
variable {E : (Choice → Rat) → Rat} {π : Nat → Rat} (h : Product E π)
include h

/-- The marks of `T` occur, those of `S` do not, and a quantity does not look at them. -/
theorem occurs {T S : List Nat} (nodup : (T ++ S).Nodup) {G : Choice → Rat}
    (hG : ∀ i ∈ T ++ S, ∀ y b, G (put y i b) = G y) :
    E (fun y => ind ((∀ i ∈ T, y i = true) ∧ ∀ i ∈ S, y i = false) * G y) = Swap.chance π T S * E G := by
  have disjoint := (List.nodup_append.1 nodup).2.2
  have pattern (y : Choice) :
      ((∀ i ∈ T, y i = true) ∧ ∀ i ∈ S, y i = false) = ∀ i ∈ T ++ S, y i = T.contains i := by
    apply propext
    constructor
    · intro ⟨t, s⟩ i hi
      by_cases ht : i ∈ T
      · rw [t i ht]; simp [ht]
      · rw [s i ((List.mem_append.1 hi).resolve_left ht)]; simp [ht]
    · intro all
      refine ⟨fun i hi => ?_, fun i hi => ?_⟩
      · rw [all i (List.mem_append_left _ hi)]; simp [hi]
      · have ht : i ∉ T := fun ht => disjoint i ht i hi rfl
        rw [all i (List.mem_append_right _ hi)]; simp [ht]
  have key := h.exactly nodup (fun i => T.contains i) hG
  simp only [pattern]
  rw [key, wgt_append, Swap.chance]
  congr 2
  · exact wgt_agree fun i hi => by simp [hi]
  · exact wgt_agree fun i hi => by
      have ht : i ∉ T := fun ht => disjoint i ht i hi rfl
      simp [ht]

/-- One swap: what a quantity `f` has on the two patterns together, times the mass, is at most what they lose of it. -/
theorem swap_loses {Twin : Choice → Choice → Prop} {w : Swap} {mass : Rat} (ok : w.Ok π Twin mass) {f : Choice → Rat} (hf : ∀ y, 0 ≤ f y) :
    mass * E (fun y => ind (w.calm y) * (f (Swap.fill w.F w.A y) + f (Swap.fill w.A w.F y))) ≤
      E (fun y => w.first * ind (w.One y) * f y) + E (fun y => w.second * ind (w.Two y) * f y) := by
  -- the pattern on the chain, times what does not look at the chain
  have part {T S : List Nat} (nodup : (T ++ S).Nodup) (sub : ∀ i ∈ T ++ S, i ∈ w.F ++ w.A) (share : Rat) :
      E (fun y => share * ind ((∀ i ∈ T, y i = true) ∧ (∀ i ∈ S, y i = false) ∧ w.calm y) * f y)
        = share * (Swap.chance π T S * E fun y => ind (w.calm y) * f (Swap.fill T S y)) := by
    rw [← h.occurs nodup fun i hi y b => by rw [ok.apart i (sub i hi), Swap.fill_put T S hi], ← h.mul]
    congr 1; funext y
    rw [Rat.mul_assoc]; congr 1
    by_cases on : (∀ i ∈ T, y i = true) ∧ ∀ i ∈ S, y i = false
    · rw [ind_true on, Rat.one_mul, Swap.fill_self on.1 on.2]
      by_cases c : w.calm y
      · rw [ind_true ⟨on.1, on.2, c⟩, ind_true c]
      · rw [ind_false fun a => c a.2.2, ind_false c]
    · rw [ind_false on, ind_false fun a => on ⟨a.1, a.2.1⟩, Rat.zero_mul, Rat.zero_mul]
  have swapped : (w.A ++ w.F).Nodup := (List.perm_append_comm.nodup_iff).1 ok.nodup
  have one := part ok.nodup (fun _ hi => hi) w.first
  have two := part swapped (fun i hi => by simpa [or_comm] using hi) w.second
  have g1 := h.nonneg fun y => Rat.mul_nonneg (ind_nonneg (w.calm y)) (hf (Swap.fill w.F w.A y))
  have g2 := h.nonneg fun y => Rat.mul_nonneg (ind_nonneg (w.calm y)) (hf (Swap.fill w.A w.F y))
  have both : E (fun y => ind (w.calm y) * (f (Swap.fill w.F w.A y) + f (Swap.fill w.A w.F y)))
      = E (fun y => ind (w.calm y) * f (Swap.fill w.F w.A y)) + E (fun y => ind (w.calm y) * f (Swap.fill w.A w.F y)) := by
    rw [← h.add]; congr 1; funext y; exact Rat.mul_add _ _ _
  show _ ≤ E (fun y => w.first * ind ((∀ i ∈ w.F, y i = true) ∧ (∀ i ∈ w.A, y i = false) ∧ w.calm y) * f y)
    + E (fun y => w.second * ind ((∀ i ∈ w.A, y i = true) ∧ (∀ i ∈ w.F, y i = false) ∧ w.calm y) * f y)
  rw [one, two, both, ← Rat.mul_assoc, ← Rat.mul_assoc]
  have m1 := Rat.mul_le_mul_of_nonneg_right ok.below_first g1
  have m2 := Rat.mul_le_mul_of_nonneg_right ok.below_second g2
  grind

/-- **The shares of the swaps.**  The pair of a swap gets half of the mass, times the probability of `calm`.  If no pattern gives away more
than itself, neither as a first nor as a second pattern, these are shares of twins. -/
theorem gives_swaps {Twin : Choice → Choice → Prop} {ws : List (Swap × Rat)} (ok : ∀ w ∈ ws, w.1.Ok π Twin w.2)
    (once : ∀ y, rsum ws (fun w => w.1.first * ind (w.1.One y)) ≤ 1)
    (twice : ∀ y, rsum ws (fun w => w.1.second * ind (w.1.Two y)) ≤ 1) :
    Gives E Twin (1 / 2 * rsum ws fun w => w.2 * E fun y => ind (w.1.calm y)) := by
  refine ⟨fun Φ => 1 / 2 * rsum ws fun w => w.2 * E fun y => ind (w.1.calm y) * Φ (Swap.fill w.1.F w.1.A y) (Swap.fill w.1.A w.1.F y),
    fun Φ Ψ => ?_, fun Φ Ψ le => ?_, fun f hf => ?_, ?_⟩
  · simp only [Rat.mul_add, h.add, rsum_add]
  · refine Rat.mul_le_mul_of_nonneg_left (rsum_le fun w hw => Rat.mul_le_mul_of_nonneg_left (h.mono fun y => ?_) (ok w hw).mass_nonneg)
      (by grind)
    exact Rat.mul_le_mul_of_nonneg_left (le _ _ ((ok w hw).twins y)) (ind_nonneg _)
  · have below (g : Swap × Rat → Choice → Rat) (le : ∀ y, rsum ws (fun w => g w y) ≤ 1) :
        rsum ws (fun w => E fun y => g w y * f y) ≤ E f := by
      rw [← h.sum]
      refine h.mono fun y => ?_
      have : rsum ws (fun w => g w y * f y) = rsum ws (fun w => g w y) * f y := by
        rw [Rat.mul_comm, ← rsum_mul]; congr 1; funext w; exact Rat.mul_comm _ _
      rw [this]
      have := Rat.mul_le_mul_of_nonneg_right (le y) (hf y)
      rwa [Rat.one_mul] at this
    have one := below (fun w y => w.1.first * ind (w.1.One y)) once
    have two := below (fun w y => w.1.second * ind (w.1.Two y)) twice
    have all := rsum_le fun w hw => h.swap_loses (ok w hw) hf
    rw [rsum_add] at all
    grind
  · simp only [Rat.mul_one]; exact Rat.le_refl

/-- **The probability of quiet surroundings.**  No mark of `N` occurs, and no set of the list `𝓡` occurs as a whole.  The marks
of `N` are independent of the others, so only the sets of the list need a sum. -/
theorem calm {N : List Nat} (nodup : N.Nodup) {𝓡 : List (List Nat)} (sets : ∀ J ∈ 𝓡, J.Nodup ∧ ∀ i ∈ J, i ∉ N) :
    wgt (fun i => 1 - π i) N * (1 - rsum 𝓡 (wgt π)) ≤
      E fun y => ind ((∀ i ∈ N, y i = false) ∧ ∀ J ∈ 𝓡, ¬ ∀ i ∈ J, y i = true) := by
  have free : ∀ i ∈ [] ++ N, ∀ (y : Choice) (b : Bool),
      ind (∀ J ∈ 𝓡, ¬ ∀ j ∈ J, put y i b j = true) = ind (∀ J ∈ 𝓡, ¬ ∀ i ∈ J, y i = true) := by
    intro i hi y b
    congr 1; apply propext
    have hi : i ∈ N := by simpa using hi
    have same (J : List Nat) (hJ : J ∈ 𝓡) : (∀ j ∈ J, put y i b j = true) ↔ ∀ j ∈ J, y j = true := by
      constructor <;> intro on j hj <;> have ne : j ≠ i := (fun e => (sets J hJ).2 j hj (e ▸ hi)) <;>
        have := on j hj <;> simpa [put, ne] using this
    exact ⟨fun all J hJ on => all J hJ ((same J hJ).2 on), fun all J hJ on => all J hJ ((same J hJ).1 on)⟩
  have key := h.occurs (T := []) (S := N) (by simpa using nodup) (G := fun y => ind (∀ J ∈ 𝓡, ¬ ∀ i ∈ J, y i = true)) free
  have rest : 1 - rsum 𝓡 (wgt π) ≤ E fun y => ind (∀ J ∈ 𝓡, ¬ ∀ i ∈ J, y i = true) := by
    have one (J : List Nat) (hJ : J ∈ 𝓡) : E (fun y => ind (∀ i ∈ J, y i = true)) = wgt π J := by
      have := h.occurs (T := J) (S := []) (by simpa using (sets J hJ).1) (G := fun _ => 1) (fun _ _ _ _ => rfl)
      simp only [h.one, Swap.chance, wgt, Rat.mul_one] at this
      rw [← this]; congr 1; funext y; congr 1; simp
    have sum : rsum 𝓡 (wgt π) = E fun y => rsum 𝓡 fun J => ind (∀ i ∈ J, y i = true) := by
      rw [h.sum]
      exact Rat.le_antisymm (rsum_le fun J hJ => (one J hJ) ▸ Rat.le_refl) (rsum_le fun J hJ => (one J hJ) ▸ Rat.le_refl)
    rw [sum, ← h.one, ← h.sub]
    refine h.mono fun y => ?_
    have pos (𝓢 : List (List Nat)) : 0 ≤ rsum 𝓢 fun J => ind (∀ i ∈ J, y i = true) := rsum_nonneg fun J _ => ind_nonneg _
    by_cases all : ∀ J ∈ 𝓡, ¬ ∀ i ∈ J, y i = true
    · rw [ind_true all]; have := pos 𝓡; grind
    · rw [ind_false all]
      have ⟨J, hJ, on⟩ : ∃ J ∈ 𝓡, ∀ i ∈ J, y i = true := by
        refine Classical.byContradiction fun none => all fun J hJ on => none ⟨J, hJ, on⟩
      have : ind (∀ i ∈ J, y i = true) ≤ rsum 𝓡 fun J => ind (∀ i ∈ J, y i = true) := le_rsum (fun J _ => ind_nonneg _) hJ
      rw [ind_true on] at this
      grind
  have pos : 0 ≤ wgt (fun i => 1 - π i) N := wgt_nonneg (fun i => by have := h.prob_le_one i; grind) N
  have := Rat.mul_le_mul_of_nonneg_left rest pos
  refine Rat.le_trans this ?_
  simp only [Swap.chance, wgt, Rat.one_mul] at key
  rw [← key]
  refine h.mono fun y => ?_
  by_cases n : ∀ i ∈ N, y i = false
  · by_cases r : ∀ J ∈ 𝓡, ¬ ∀ i ∈ J, y i = true
    · rw [ind_true (A := _ ∧ _) ⟨n, r⟩, ind_true r, ind_true ⟨by simp, n⟩, Rat.one_mul]; exact Rat.le_refl
    · rw [ind_false r, Rat.mul_zero]; exact ind_nonneg _
  · rw [ind_false (A := _ ∧ _) fun a => n a.2, Rat.zero_mul]; exact ind_nonneg _

end Product

end LerProof
