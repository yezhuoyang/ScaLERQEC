import LogicalQ.FarErrors
import Mathlib.Tactic.IntervalCases
/-!
# Whatever is answered, all sets of a group but one end in the event

`ends`: the groups `{h ∪ F : h ∈ Y k}` of `FarErrors.lean` have no set in common, so their parts may be added.  In each group the event is false for one set at most.
-/
namespace LogicalQ.Layers.Far
open Finset

/-- The sum over all groups, with three kinds. -/
theorem sum_kinds (f : ℕ → ℝ) : ∀ {ks : List ℕ}, (∀ k ∈ ks, k < 3) → (ks.map f).sum = ks.count 0 * f 0 + ks.count 1 * f 1 + ks.count 2 * f 2 := fun {ks} => by
  induction ks with
  | nil => intro _; simp
  | cons k ks ih =>
    intro h
    simp only [List.mem_cons, forall_eq_or_imp] at h
    rw [List.map_cons, List.sum_cons, ih h.2]
    obtain ⟨h, -⟩ := h
    interval_cases k <;> simp only [List.count_cons, beq_iff_eq] <;> norm_num <;> ring

open Classical in
/-- **Whatever is answered.**  If `E` is false for one set of a group at most, always with the same errors far away, then `E` is as likely as the sum in `Round.lower`. -/
theorem ends {ι κ : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] {Y : κ → Finset (Finset ι)} {c : ℕ} {E : Finset ι → Prop} {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1)
    (size : ∀ k, ∀ h ∈ Y k, #h = c) (one : ∀ k F, Good Y k F → ∀ a ∈ Y k, ∀ b ∈ Y k, ¬ E (a ∪ F) → ¬ E (b ∪ F) → a = b) :
    ∑ k, ∑ F ∈ univ.filter (Good Y k), ((#(Y k) - 1 : ℕ) : ℝ) * (p ^ c * (1 - p) ^ (#(places Y k) - c) * chance p (places Y k)ᶜ F) ≤ ∑ T ∈ univ.filter E, chance p univ T := by
  set X : Finset (Σ _ : κ, Σ _ : Finset ι, Finset ι) := univ.sigma fun k => (univ.filter (Good Y k)).sigma fun F => (Y k).filter fun h => E (h ∪ F) with hX
  have mem : ∀ x ∈ X, Good Y x.1 x.2.1 ∧ x.2.2 ∈ Y x.1 ∧ E (x.2.2 ∪ x.2.1) := fun x hx => by
    simpa [hX, mem_sigma, mem_filter] using hx
  have inj : Set.InjOn (fun x : Σ _ : κ, Σ _ : Finset ι, Finset ι => x.2.2 ∪ x.2.1) X := fun x hx y hy e => by
    obtain ⟨g1, m1, -⟩ := mem x hx; obtain ⟨g2, m2, -⟩ := mem y hy
    obtain ⟨a, b, c⟩ := Good.once size g1 g2 m1 m2 e
    obtain ⟨k, F, h⟩ := x; obtain ⟨k', F', h'⟩ := y
    dsimp only at a b c; subst a; subst b; subst c; rfl
  calc _ ≤ ∑ x ∈ X, chance p univ (x.2.2 ∪ x.2.1) := ?_
    _ = ∑ T ∈ X.image fun x => x.2.2 ∪ x.2.1, chance p univ T := (sum_image inj).symm
    _ ≤ _ := sum_le_sum_of_subset_of_nonneg (fun T hT => by obtain ⟨x, hx, rfl⟩ := mem_image.1 hT; exact mem_filter.2 ⟨mem_univ _, (mem x hx).2.2⟩) fun T _ _ => chance_nonneg h0 h1 _ _
  rw [hX, sum_sigma]
  refine sum_le_sum fun k _ => ?_
  rw [sum_sigma]
  refine sum_le_sum fun F hF => ?_
  have g : Good Y k F := (mem_filter.1 hF).2
  rw [sum_congr rfl fun h hh => chance_group p size (mem_filter.1 hh).1 g.apart, sum_const, nsmul_eq_mul]
  have q : 0 ≤ 1 - p := by linarith
  refine mul_le_mul_of_nonneg_right (Nat.cast_le.2 ?_) (mul_nonneg (by positivity) (chance_nonneg h0 h1 _ _))
  have rest : #((Y k).filter fun h => ¬ E (h ∪ F)) ≤ 1 := card_le_one.2 fun a ha b hb => one k F g a (mem_filter.1 ha).1 b (mem_filter.1 hb).1 (mem_filter.1 ha).2 (mem_filter.1 hb).2
  have := card_filter_add_card_filter_not (s := Y k) fun h => E (h ∪ F)
  omega
end LogicalQ.Layers.Far
