import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Real.Basic
import Mathlib.Tactic.Ring
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.Positivity
/-!
# A lower end that knows nothing about errors far away

`Y k` is a group of sets with `c` errors each that have one syndrome and different logical operators: a decoder has one answer for all of them, so all but one end in the event.  The
same is true for the group `{h ∪ F : h ∈ Y k}`, for all errors `F` outside of the places of `Y k`.  Such an `F` is `Good` if no set of another group is in `h ∪ F`.

* `Good.once`: then each set of errors is in one group at most.  So all these groups may be used together (H-groups).
* `far`: their sum is at least `Σ_k (|Y k| − 1)·p^c·(1 − p)^(|W| − c)·(1 − Σ p^|h' \ W|)`, where `W` are the places of `Y k`.  Here `h'`
  are those sets of the other groups whose places in `W` are all in one set of `Y k` (`Near`): no other one can be in `h ∪ F`.

So nobody has to look at the errors `F`.
-/
namespace LogicalQ.Layers.Far
open Finset
variable {ι κ : Type*} [Fintype ι] [DecidableEq ι]

/-- The probability that exactly the errors `F` happen at the places `S`. -/
noncomputable def chance (p : ℝ) (S F : Finset ι) : ℝ := p ^ #F * (1 - p) ^ (#S - #F)

theorem chance_nonneg {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) (S F : Finset ι) : 0 ≤ chance p S F := mul_nonneg (pow_nonneg h0 _) (pow_nonneg (by linarith) _)

theorem chance_all (p : ℝ) (S : Finset ι) : ∑ F ∈ S.powerset, chance p S F = 1 := by
  have := Finset.sum_pow_mul_eq_add_pow p (1 - p) S
  rw [show p + (1 - p) = 1 by ring, one_pow] at this
  exact this

/-- All errors of `A` happen, and perhaps others. -/
theorem chance_above (p : ℝ) {A S : Finset ι} (h : A ⊆ S) : ∑ F ∈ S.powerset.filter (A ⊆ ·), chance p S F = p ^ #A := by
  rw [← mul_one (p ^ #A), ← chance_all p (S \ A), mul_sum]
  refine sum_nbij' (fun F => F \ A) (fun F => A ∪ F) (fun F hF => ?_) (fun F hF => ?_) (fun F hF => ?_) (fun F hF => ?_) fun F hF => ?_
  · simp only [mem_filter, mem_powerset] at hF ⊢; exact sdiff_subset_sdiff hF.1 (Subset.refl _)
  · simp only [mem_filter, mem_powerset] at hF ⊢; exact ⟨union_subset h (hF.trans sdiff_subset), subset_union_left⟩
  · simp only [mem_filter, mem_powerset] at hF; exact union_sdiff_of_subset hF.2
  · simp only [mem_powerset] at hF
    show (A ∪ F) \ A = F
    rw [union_sdiff_left]; exact sdiff_eq_self_of_disjoint (disjoint_left.2 fun i hi => (mem_sdiff.1 (hF hi)).2)
  · simp only [mem_filter, mem_powerset] at hF
    have e1 := card_sdiff_add_card_eq_card hF.2
    have e2 := card_sdiff_add_card_eq_card h
    have e3 := card_le_card hF.1
    show chance p S F = p ^ #A * chance p (S \ A) (F \ A)
    rw [chance, chance, ← mul_assoc, ← pow_add]
    congr 2 <;> omega

/-- H-union for sums. -/
theorem sum_union_le {α : Type*} [DecidableEq α] {f : α → ℝ} (pos : ∀ a, 0 ≤ f a) (A B : Finset α) : ∑ a ∈ A ∪ B, f a ≤ ∑ a ∈ A, f a + ∑ a ∈ B, f a := by
  rw [← sum_union_inter]; exact le_add_of_nonneg_right (sum_nonneg fun a _ => pos a)
theorem sum_all_le {α β : Type*} [DecidableEq α] {f : α → ℝ} (pos : ∀ a, 0 ≤ f a) (s : Finset β) (g : β → Finset α) : ∑ a ∈ s.biUnion g, f a ≤ ∑ b ∈ s, ∑ a ∈ g b, f a := by
  classical
  induction s using Finset.induction_on with
  | empty => simp
  | insert b s hb ih => rw [biUnion_insert, sum_insert hb]; exact (sum_union_le pos _ _).trans (add_le_add le_rfl ih)

variable (Y : κ → Finset (Finset ι))

/-- All places of a group. -/
def places (k : κ) : Finset ι := (Y k).biUnion id

/-- Errors outside of the places of the group, with which no set of another group comes in. -/
structure Good (k : κ) (F : Finset ι) : Prop where
  apart : F ⊆ (places Y k)ᶜ
  alone : ∀ k', ∀ h' ∈ Y k', ∀ h ∈ Y k, h' ⊆ h ∪ F → k' = k

/-- Only these sets of other groups can be in `h ∪ F`. -/
def Near (k : κ) (h' : Finset ι) : Prop := ∃ h ∈ Y k, h' ⊆ h ∪ (places Y k)ᶜ

variable {Y} {c : ℕ} {k k' : κ} {h h' F F' : Finset ι}

theorem mem_places (hh : h ∈ Y k) : h ⊆ places Y k := fun _ hi => mem_biUnion.2 ⟨h, hh, hi⟩

theorem apart_of (hh : h ∈ Y k) (hF : F ⊆ (places Y k)ᶜ) : Disjoint h F := disjoint_left.2 fun i hi hi' => mem_compl.1 (hF hi') (mem_places hh hi)

/-- **Each set of errors is in one group at most, and only once.** -/
theorem Good.once (size : ∀ k, ∀ h ∈ Y k, #h = c) (g : Good Y k F) (g' : Good Y k' F') (hh : h ∈ Y k) (hh' : h' ∈ Y k') (e : h ∪ F = h' ∪ F') :
    k = k' ∧ h = h' ∧ F = F' := by
  obtain rfl : k' = k := g.alone k' h' hh' h hh (e ▸ subset_union_left)
  have inner : ∀ {h F}, h ∈ Y k' → F ⊆ (places Y k')ᶜ → (h ∪ F) ∩ places Y k' = h ∧ (h ∪ F) \ places Y k' = F := fun {h F} hh hF => by
    refine ⟨ext fun i => ?_, ext fun i => ?_⟩
    · simp only [mem_inter, mem_union]
      exact ⟨fun ⟨a, b⟩ => a.resolve_right fun f => mem_compl.1 (hF f) b, fun a => ⟨.inl a, mem_places hh a⟩⟩
    · simp only [mem_sdiff, mem_union]
      exact ⟨fun ⟨a, b⟩ => a.resolve_left fun f => b (mem_places hh f), fun a => ⟨.inr a, mem_compl.1 (hF a)⟩⟩
  have i1 := inner hh g.apart
  have i2 := inner hh' g'.apart
  rw [e] at i1
  exact ⟨rfl, i1.1.symm.trans i2.1, i1.2.symm.trans i2.2⟩

/-- The probability of the errors `h ∪ F`, for each `h` of the group. -/
theorem chance_group (p : ℝ) (size : ∀ k, ∀ h ∈ Y k, #h = c) (hh : h ∈ Y k) (hF : F ⊆ (places Y k)ᶜ) :
    chance p univ (h ∪ F) = p ^ c * (1 - p) ^ (#(places Y k) - c) * chance p (places Y k)ᶜ F := by
  have e1 := card_union_of_disjoint (apart_of hh hF)
  have e2 := card_le_card (mem_places hh)
  have e3 := card_le_card hF
  have e4 := card_add_card_compl (places Y k)
  have e5 := size k h hh
  have e6 : #(univ : Finset ι) = Fintype.card ι := rfl
  rw [chance, chance, e1, e5]
  calc p ^ (c + #F) * (1 - p) ^ (#univ - (c + #F)) = p ^ (c + #F) * (1 - p) ^ ((#(places Y k) - c) + (#(places Y k)ᶜ - #F)) := by congr 2; omega
    _ = _ := by rw [pow_add, pow_add]; ring

variable [Fintype κ]

open Classical in
/-- **How likely good errors are.**  Nothing about the errors `F` is computed. -/
theorem good_sum {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) (k : κ) :
    1 - ∑ k' ∈ univ.erase k, ∑ h' ∈ (Y k').filter (Near Y k), p ^ #(h' \ places Y k) ≤ ∑ F ∈ univ.filter (Good Y k), chance p (places Y k)ᶜ F := by
  set W := places Y k with hW
  rw [sub_le_iff_le_add, ← chance_all p Wᶜ]
  -- an error that is not good has all errors of `h' \ W`
  have cover : Wᶜ.powerset ⊆ univ.filter (Good Y k) ∪ (univ.erase k).biUnion fun k' => ((Y k').filter (Near Y k)).biUnion fun h' => Wᶜ.powerset.filter ((h' \ W) ⊆ ·) := fun F hF => by
    rw [mem_powerset] at hF
    by_cases g : Good Y k F
    · exact mem_union_left _ (mem_filter.2 ⟨mem_univ _, g⟩)
    · refine mem_union_right _ ?_
      have : ∃ k', ∃ h' ∈ Y k', ∃ h ∈ Y k, h' ⊆ h ∪ F ∧ k' ≠ k := by
        by_contra no
        push Not at no
        exact g ⟨hF, no⟩
      obtain ⟨k', h', hh', h, hh, sub, ne⟩ := this
      refine mem_biUnion.2 ⟨k', mem_erase.2 ⟨ne, mem_univ _⟩, mem_biUnion.2 ⟨h', mem_filter.2 ⟨hh', h, hh, sub.trans (union_subset_union_right hF)⟩, mem_filter.2 ⟨mem_powerset.2 hF, fun i hi => ?_⟩⟩⟩
      obtain ⟨a, b⟩ := mem_sdiff.1 hi
      exact (mem_union.1 (sub a)).resolve_left fun f => b (mem_places hh f)
  have pos : ∀ F, 0 ≤ chance p Wᶜ F := chance_nonneg h0 h1 _
  refine (sum_le_sum_of_subset_of_nonneg cover fun F _ _ => pos F).trans ?_
  refine (sum_union_le pos _ _).trans (add_le_add le_rfl ?_)
  refine (sum_all_le pos _ _).trans (sum_le_sum fun k' _ => ?_)
  refine (sum_all_le pos _ _).trans (sum_le_sum fun h' _ => le_of_eq ?_)
  exact chance_above p fun i hi => mem_compl.2 (mem_sdiff.1 hi).2

open Classical in
/-- **The lower end.**  On the right are all groups `{h ∪ F : h ∈ Y k}` with good `F`, each with the probability of one of its sets and `|Y k| − 1` times. -/
theorem far {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) :
    ∑ k, ((#(Y k) - 1 : ℕ) : ℝ) * (p ^ c * (1 - p) ^ (#(places Y k) - c) * (1 - ∑ k' ∈ univ.erase k, ∑ h' ∈ (Y k').filter (Near Y k), p ^ #(h' \ places Y k))) ≤
      ∑ k, ∑ F ∈ univ.filter (Good Y k), ((#(Y k) - 1 : ℕ) : ℝ) * (p ^ c * (1 - p) ^ (#(places Y k) - c) * chance p (places Y k)ᶜ F) := by
  refine sum_le_sum fun k _ => ?_
  rw [← mul_sum, ← mul_sum]
  have q : 0 ≤ 1 - p := by linarith
  exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (good_sum h0 h1 k) (by positivity)) (by positivity)
end LogicalQ.Layers.Far
