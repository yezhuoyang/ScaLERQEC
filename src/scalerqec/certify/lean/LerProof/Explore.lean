import LerProof.Logic
/-!
# The exploration rule

A failure of a decoder is explained by a set of faults that did occur.  A `Search` enumerates such sets step by step.
If a function `Φ` on search states is a *super-invariant* (it is at least one where the search may stop, and elsewhere it
is at least the price-weighted sum over the moves), then `Φ start` bounds the probability that the noise contains any set
the search finds.  This is Park induction for the union bound: the set of explanations may be astronomically large, but
the proof only has to check one local inequality for each state.
-/
namespace LerProof
open DecoderProof

/-- From a state the search may stop, or move on, naming at most one more fault. -/
structure Search (σ : Type) where
  stop : σ → Bool
  next : σ → List (Option Nat × σ)

variable {σ : Type}

/-- The fault sets found within `n` moves. -/
def Search.sets (A : Search σ) : Nat → σ → List (List Nat)
  | 0, s => if A.stop s then [[]] else []
  | n + 1, s =>
    if A.stop s then [[]] else (A.next s).flatMap fun m => (A.sets n m.2).map fun F => m.1.toList ++ F

/-- Price of a move: the price of the fault it names. -/
def fee (q : Nat → Rat) : Option Nat → Rat
  | none => 1
  | some i => q i

/-- `Φ` is a super-invariant on the states that satisfy `I`. -/
structure Super (A : Search σ) (q : Nat → Rat) (I : σ → Prop) (Φ : σ → Rat) : Prop where
  nonneg : ∀ s, I s → 0 ≤ Φ s
  stay : ∀ s, I s → A.stop s = false → ∀ m ∈ A.next s, I m.2
  stop : ∀ s, I s → A.stop s = true → 1 ≤ Φ s
  step : ∀ s, I s → A.stop s = false → rsum (A.next s) (fun m => fee q m.1 * Φ m.2) ≤ Φ s

theorem fee_nonneg {q : Nat → Rat} (hq : ∀ i, 0 ≤ q i) (o : Option Nat) : 0 ≤ fee q o := by
  cases o with
  | none => simp [fee]; decide
  | some i => exact hq i

theorem wgt_move (q : Nat → Rat) (o : Option Nat) (F : List Nat) : wgt q (o.toList ++ F) = fee q o * wgt q F := by
  cases o <;> simp [fee, wgt, Rat.one_mul]

/-- The sets found from a state weigh at most the super-invariant there. -/
theorem Super.sets_le {A : Search σ} {q : Nat → Rat} {I : σ → Prop} {Φ : σ → Rat} (h : Super A q I Φ)
    (hq : ∀ i, 0 ≤ q i) (n : Nat) (s : σ) (hs : I s) : rsum (A.sets n s) (wgt q) ≤ Φ s := by
  induction n generalizing s with
  | zero =>
    simp only [Search.sets]
    cases hst : A.stop s
    · simpa using h.nonneg s hs
    · have := h.stop s hs hst; simpa [wgt, Rat.add_zero] using this
  | succ n ih =>
    simp only [Search.sets]
    cases hst : A.stop s
    · simp only [Bool.false_eq_true, if_false, rsum_flatMap, rsum_map]
      refine Rat.le_trans (rsum_le fun m hm => ?_) (h.step s hs hst)
      have : (fun F => wgt q (m.1.toList ++ F)) = fun F => fee q m.1 * wgt q F := by
        funext F; exact wgt_move q m.1 F
      rw [this, rsum_mul]
      exact Rat.mul_le_mul_of_nonneg_left (ih m.2 (h.stay s hs hst m hm)) (fee_nonneg hq m.1)
    · have := h.stop s hs hst; simpa [wgt, Rat.add_zero] using this

/-- **Exploration rule.**  If every bad pattern contains, without repetition, a fault set the search finds, a
super-invariant bounds the probability of the bad patterns. -/
theorem explore {ps : List Rat} (law : Law ps) {q : Nat → Rat} (hq : ∀ i, ps.getD i 0 ≤ q i) {A : Search σ}
    {I : σ → Prop} {Φ : σ → Rat} (h : Super A q I Φ) (n : Nat) (start : σ) (hs : I start) {Bad : Choice → Prop}
    (cover : ∀ e, Bad e → ∃ F ∈ A.sets n start, F.Nodup ∧ ∀ i ∈ F, e i = true) : Pr ps Bad ≤ Φ start :=
  Rat.le_trans (Pr_cover law hq _ cover) (h.sets_le (fun i => Rat.le_trans (law.getD_nonneg i) (hq i)) n start hs)

/-- More moves find at least the same sets. -/
theorem Search.sets_mono (A : Search σ) {n k : Nat} (h : n ≤ k) {s : σ} {F : List Nat} (hF : F ∈ A.sets n s) :
    F ∈ A.sets k s := by
  induction n generalizing s F k with
  | zero =>
    simp only [Search.sets] at hF
    split at hF
    · rename_i hst; cases k <;> simpa [Search.sets, hst] using hF
    · simp at hF
  | succ n ih =>
    obtain ⟨k, rfl⟩ : ∃ j, k = j + 1 := ⟨k - 1, by omega⟩
    simp only [Search.sets] at hF ⊢
    split at hF
    · rename_i hst; simpa [hst] using hF
    · rename_i hst
      rw [if_neg hst]
      simp only [List.mem_flatMap, List.mem_map] at hF ⊢
      obtain ⟨m, hm, G, hG, rfl⟩ := hF
      exact ⟨m, hm, G, ih (by omega) hG, rfl⟩

end LerProof
