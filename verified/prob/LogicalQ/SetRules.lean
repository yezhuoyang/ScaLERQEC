import LogicalQ.HalfSum
/-!
# What an upper end and a lower end may use

An event `B T c` is about the places `T` with an error and the answer `c`.  The place `i` has an error with the probability `r i`.  `Upper` lists the four rules for `ℙ[B] ≤ q`, and `Lower` the two for `ℙ[B] ≥ q`:

* `sum` (H-sum): an event about `T` alone is as likely as all its `T` together,
* `either` (H-union), `larger` and `smaller` (H-weaken),
* `groups` (H-groups): the sets of a group have the same checks, so they have one answer, and with each answer `B` holds for so many of them.

Everything about halves of unseen sets follows from these rules (`Upper.tie`, `Upper.both_halves`, `Upper.group_of_three`), so it is a derivation in each logic that has them.
`Upper.of_answer` and `Lower.of_answer`: the sums over all `T`, for one way to answer.
-/
namespace LogicalQ.Layers.Far
open Finset
variable {ι : Type} [Fintype ι] [DecidableEq ι] {C : Type*} {r : ι → ℝ} {p : ℝ}

/-- The rules for `ℙ[B] ≤ q`. -/
structure Upper (r : ι → ℝ) (same : Finset ι → Finset ι → Prop) (most : (Finset ι → C → Prop) → ℝ → Prop) : Prop where
  sum : ∀ (A : Finset ι → Prop) (X : Finset (Finset ι)), (∀ T, T ∈ X ↔ A T) → most (fun T _ => A T) (∑ T ∈ X, chance r univ T)
  larger : ∀ {A B : Finset ι → C → Prop} {a b : ℝ}, (∀ T c, B T c → A T c) → most A a → a ≤ b → most B b
  either : ∀ {A B : Finset ι → C → Prop} {a b : ℝ}, most A a → most B b → most (fun T c => A T c ∨ B T c) (a + b)
  groups : ∀ {κ : Type} (X : Finset κ) (Y : κ → Finset (Finset ι)) (w : κ → ℝ) (k : ℕ) {B : Finset ι → C → Prop}, (∀ x ∈ X, 0 ≤ w x) → (∀ x ∈ X, ∀ T ∈ Y x, chance r univ T = w x) →
    (∀ x ∈ X, ∀ x' ∈ X, ∀ T ∈ Y x, T ∈ Y x' → x = x') → (∀ x ∈ X, ∀ T ∈ Y x, ∀ S ∈ Y x, same T S) →
    (∀ x ∈ X, ∀ c, ∀ Z ⊆ Y x, (∀ T ∈ Z, B T c) → #Z ≤ k) → most (fun T c => (∃ x ∈ X, T ∈ Y x) ∧ B T c) (k * ∑ x ∈ X, w x)

/-- The rules for `ℙ[B] ≥ q`. -/
structure Lower (r : ι → ℝ) (same : Finset ι → Finset ι → Prop) (least : (Finset ι → C → Prop) → ℝ → Prop) : Prop where
  smaller : ∀ {A B : Finset ι → C → Prop} {a b : ℝ}, (∀ T c, A T c → B T c) → least A a → b ≤ a → least B b
  groups : ∀ {κ : Type} (X : Finset κ) (Y : κ → Finset (Finset ι)) (w : κ → ℝ) (k : κ → ℕ) {B : Finset ι → C → Prop}, (∀ x ∈ X, ∀ T ∈ Y x, chance r univ T = w x) →
    (∀ x ∈ X, ∀ x' ∈ X, ∀ T ∈ Y x, T ∈ Y x' → x = x') → (∀ x ∈ X, ∀ T ∈ Y x, ∀ S ∈ Y x, same T S) →
    (∀ x ∈ X, ∀ c, ∃ Z ⊆ Y x, (∀ T ∈ Z, B T c) ∧ k x ≤ #Z) → least B (∑ x ∈ X, k x * w x)

namespace Upper
variable {same : Finset ι → Finset ι → Prop} {most : (Finset ι → C → Prop) → ℝ → Prop} (U : Upper r same most)
include U

theorem none {B : Finset ι → C → Prop} (h : ∀ T c, ¬ B T c) {q : ℝ} (le : 0 ≤ q) : most B q :=
  U.larger (A := fun _ _ => False) h (U.sum (fun _ => False) ∅ fun T => by simp) (by simpa using le)

/-- One of many events. -/
theorem any {α : Type*} (S : Finset α) {B : α → Finset ι → C → Prop} {f : α → ℝ} (h : ∀ s ∈ S, most (B s) (f s)) : most (fun T c => ∃ s ∈ S, B s T c) (∑ s ∈ S, f s) := by
  classical
  induction S using Finset.induction_on with
  | empty => exact U.none (fun T c => by simp) (by simp)
  | insert s S no ih =>
    rw [sum_insert no]
    refine U.larger (fun T c h => ?_) (U.either (h s (mem_insert_self _ _)) (ih fun s hs => h s (mem_insert_of_mem hs))) le_rfl
    obtain ⟨s', hs, b⟩ := h
    rcases mem_insert.1 hs with rfl | hs
    · exact .inl b
    · exact .inr ⟨s', hs, b⟩

/-- **At least half of `z`, and an answer that fits one of two halves.** -/
theorem tie (h0 : ∀ i, 0 ≤ r i) (h1 : ∀ i, r i ≤ 1) {z : Finset ι} (rate : ∀ i ∈ z, r i = p) (closed : ∀ T, same T (symmDiff T z) ∧ same (symmDiff T z) T ∧ same T T) {Q : Finset ι → C → Prop}
    (one : ∀ T c, Q T c → ¬ Q (symmDiff T z) c) : most (fun T c => #z ≤ 2 * #(T ∩ z) ∧ Q T c) (half p #z) := by
  classical
  have pos : ∀ T, 0 ≤ chance r (univ : Finset ι) T := chance_nonneg h0 h1 _
  rcases Nat.even_or_odd' #z with ⟨h, e | e⟩
  · rcases z.eq_empty_or_nonempty with rfl | ⟨a, ha⟩
    · refine U.larger (A := fun _ _ => True) (fun _ _ _ => trivial) (U.sum (fun _ => True) univ fun T => by simp) (le_of_eq ?_)
      rw [card_empty, show half p 0 = 1 by simp [half], ← chance_all r (univ : Finset ι), powerset_univ]
    have less : #(z.erase a) = 2 * h - 1 := by rw [card_erase_of_mem ha, e]
    have goal := hit (ι := ι) (z := z.erase a) (k := h) h0 h1
    rw [hits_same fun i hi => rate i (mem_of_mem_erase hi), less] at goal
    have value : half p #z = (2 * h - 1).choose h * p ^ h := by rw [half, e, show (2 * h + 1) / 2 = h by omega]
    have wo : ∀ T : Finset ι, #(T ∩ z.erase a) + (if a ∈ T then 1 else 0) = #(T ∩ z) := fun T => by
      rw [inter_erase]
      split
      · rename_i t; exact card_erase_add_one (mem_inter.2 ⟨t, ha⟩)
      · rename_i t; rw [erase_eq_of_notMem fun x => t (mem_inter.1 x).1, add_zero]
    have meet : ∀ T : Finset ι, #(symmDiff T z ∩ z) + #(T ∩ z) = 2 * h := fun T => by
      have : symmDiff T z ∩ z = z \ T := by ext i; simp only [mem_inter, mem_symmDiff, mem_sdiff]; tauto
      rw [this, inter_comm, ← e]; exact card_sdiff_add_card_inter z T
    have all : ∀ T : Finset ι, #(T ∩ z) = h → chance r univ (symmDiff T z) = chance r univ T := fun T c =>
      chance_alike rate (by ext i; simp only [mem_symmDiff, mem_sdiff]; tauto) (by have := meet T; omega)
    have flip : ∀ T : Finset ι, a ∈ symmDiff T z ↔ a ∉ T := fun T => by simp only [mem_symmDiff]; tauto
    have back : ∀ T : Finset ι, symmDiff (symmDiff T z) z = T := fun T => symmDiff_symmDiff_cancel_right z T
    set X : Finset (Finset ι) := univ.filter fun T => #(T ∩ z) = h ∧ a ∉ T with hX
    -- the pairs of halves, and more than half
    have pairs := U.groups X (fun T => {T, symmDiff T z}) (chance r univ) 1 (B := Q) (fun x _ => pos x)
      (fun x hx T hT => by
        rcases mem_insert.1 hT with rfl | hT
        · rfl
        · rw [mem_singleton.1 hT, all x (mem_filter.1 hx).2.1])
      (fun x hx x' hx' T hT hT' => by
        have a1 := (mem_filter.1 hx).2.2; have a2 := (mem_filter.1 hx').2.2
        simp only [mem_insert, mem_singleton] at hT hT'
        rcases hT with rfl | rfl <;> rcases hT' with r | r
        · exact r
        · exact absurd ((flip x').2 a2) (r ▸ a1)
        · exact absurd ((flip x).2 a1) (r ▸ a2)
        · exact symmDiff_left_injective z r)
      (fun x _ T hT S hS => by
        simp only [mem_insert, mem_singleton] at hT hS
        rcases hT with rfl | rfl <;> rcases hS with rfl | rfl
        · exact (closed _).2.2
        · exact (closed _).1
        · exact (closed _).2.1
        · exact (closed _).2.2)
      (fun x _ c Z hZ hQ => card_le_one.2 fun S hS T hT => by
        have a1 := hZ hS; have a2 := hZ hT
        simp only [mem_insert, mem_singleton] at a1 a2
        rcases a1 with rfl | rfl <;> rcases a2 with rfl | rfl
        · rfl
        · exact absurd (hQ _ hT) (one _ c (hQ _ hS))
        · exact absurd (hQ _ hS) (one _ c (hQ _ hT))
        · rfl)
    refine U.larger (fun T c h' => ?_) (U.either (U.sum (fun T => h + 1 ≤ #(T ∩ z)) (univ.filter fun T => h + 1 ≤ #(T ∩ z)) fun T => by simp) pairs) ?_
    · obtain ⟨t1, t2⟩ := h'
      by_cases more : h + 1 ≤ #(T ∩ z)
      · exact .inl more
      · refine .inr ⟨?_, t2⟩
        by_cases t : a ∈ T
        · exact ⟨symmDiff T z, mem_filter.2 ⟨mem_univ _, by have := meet T; omega, fun x => (flip T).1 x t⟩, by simp [back]⟩
        · exact ⟨T, mem_filter.2 ⟨mem_univ _, by omega, t⟩, by simp⟩
    · rw [value, Nat.cast_one, one_mul]
      refine le_trans (le_of_eq (sum_union (disjoint_left.2 fun T a1 a2 => ?_)).symm) (le_trans (sum_le_sum_of_subset_of_nonneg (fun T hT => ?_) fun T _ _ => pos T) goal)
      · have := (mem_filter.1 a1).2; have := (mem_filter.1 a2).2.1; omega
      · refine mem_filter.2 ⟨mem_univ _, ?_⟩
        have := wo T
        rcases mem_union.1 hT with t | t
        · have := (mem_filter.1 t).2; split at * <;> omega
        · obtain ⟨-, t1, t2⟩ := mem_filter.1 t
          rw [if_neg t2] at this; omega
  · have goal := hit (ι := ι) (z := z) (k := h + 1) h0 h1
    rw [hits_same rate, e] at goal
    rw [half, e, show (2 * h + 1 + 1) / 2 = h + 1 by omega, show 2 * (h + 1) - 1 = 2 * h + 1 by omega]
    exact U.larger (fun T c a => by have := a.1; omega) (U.sum (fun T => h + 1 ≤ #(T ∩ z)) (univ.filter fun T => h + 1 ≤ #(T ∩ z)) fun T => by simp) goal

/-- **The errors in `z` are `h`, or the other half**, and an answer that fits one of the two. -/
theorem both_halves (h0 : ∀ i, 0 ≤ r i) (h1 : ∀ i, r i ≤ 1) {z h : Finset ι} (rate : ∀ i ∈ z, r i = p) (sub : h ⊆ z) (half : 2 * #h = #z) (closed : ∀ T, same T (symmDiff T z) ∧ same (symmDiff T z) T ∧ same T T)
    {Q : Finset ι → C → Prop} (one : ∀ T c, Q T c → ¬ Q (symmDiff T z) c) : most (fun T c => (T ∩ z = h ∨ T ∩ z = z \ h) ∧ Q T c) (p ^ #h) := by
  classical
  have pos : ∀ T, 0 ≤ chance r (univ : Finset ι) T := chance_nonneg h0 h1 _
  have other : #(z \ h) = #h := by have := card_sdiff_add_card_eq_card sub; omega
  have back : ∀ T : Finset ι, symmDiff (symmDiff T z) z = T := fun T => symmDiff_symmDiff_cancel_right z T
  have turned : ∀ T : Finset ι, symmDiff T z ∩ z = z \ (T ∩ z) := fun T => by ext i; simp only [mem_inter, mem_symmDiff, mem_sdiff]; tauto
  have size : ∀ T : Finset ι, T ∩ z = h → chance r univ (symmDiff T z) = chance r univ T := fun T e =>
    chance_alike rate (by ext i; simp only [mem_symmDiff, mem_sdiff]; tauto) (by rw [turned, e, other])
  have apart : h = z \ h → z = ∅ := fun e => by
    have : h = ∅ := eq_empty_of_forall_notMem fun i hi => by have hi' := hi; rw [e] at hi'; exact (mem_sdiff.1 hi').2 hi
    rw [← card_eq_zero, ← half, this]; rfl
  have pairs := U.groups (univ.filter fun T => T ∩ z = h) (fun T => {T, symmDiff T z}) (chance r univ) 1 (B := Q) (fun x _ => pos x)
    (fun x hx T hT => by
      rcases mem_insert.1 hT with rfl | hT
      · rfl
      · rw [mem_singleton.1 hT, size x (mem_filter.1 hx).2])
    (fun x hx x' hx' T hT hT' => by
      have a1 := (mem_filter.1 hx).2; have a2 := (mem_filter.1 hx').2
      simp only [mem_insert, mem_singleton] at hT hT'
      rcases hT with rfl | rfl <;> rcases hT' with r | r
      · exact r
      · have := turned x'; rw [← r, a1, a2] at this; rw [r, apart this, ← bot_eq_empty, symmDiff_bot]
      · have := turned x; rw [r, a1, a2] at this; rw [← r, apart this, ← bot_eq_empty, symmDiff_bot]
      · exact symmDiff_left_injective z r)
    (fun x _ T hT S hS => by
      simp only [mem_insert, mem_singleton] at hT hS
      rcases hT with rfl | rfl <;> rcases hS with rfl | rfl
      · exact (closed _).2.2
      · exact (closed _).1
      · exact (closed _).2.1
      · exact (closed _).2.2)
    (fun x _ c Z hZ hQ => card_le_one.2 fun S hS T hT => by
      have a1 := hZ hS; have a2 := hZ hT
      simp only [mem_insert, mem_singleton] at a1 a2
      rcases a1 with rfl | rfl <;> rcases a2 with rfl | rfl
      · rfl
      · exact absurd (hQ _ hT) (one _ c (hQ _ hS))
      · exact absurd (hQ _ hS) (one _ c (hQ _ hT))
      · rfl)
  refine U.larger (fun T c a => ?_) pairs ?_
  · refine ⟨?_, a.2⟩
    rcases a.1 with e | e
    · exact ⟨T, mem_filter.2 ⟨mem_univ _, e⟩, by simp⟩
    · exact ⟨symmDiff T z, mem_filter.2 ⟨mem_univ _, by rw [turned, e, Finset.sdiff_sdiff_eq_self sub]⟩, by simp [back]⟩
  · rw [Nat.cast_one, one_mul, ← prod_const, ← prod_congr rfl fun i hi => rate i (sub hi), ← chance_above r (subset_univ h)]
    exact sum_le_sum_of_subset_of_nonneg (fun T hT => mem_filter.2 ⟨mem_powerset.2 (subset_univ _), by rw [← (mem_filter.1 hT).2]; exact inter_subset_left⟩) fun T _ _ => pos T

/-- **A group of three.**  For the errors `F` outside, and each answer, the event is false for one of the three. -/
theorem group_of_three {κ : Type*} (h0 : ∀ i, 0 ≤ r i) (h1 : ∀ i, r i ≤ 1) (p0 : 0 ≤ p) (p1 : p ≤ 1) {Y : κ → Finset (Finset ι)} (size : ∀ k, ∀ h ∈ Y k, #h = 3) {k : κ} (rate : ∀ i ∈ places Y k, r i = p) (three : #(Y k) = 3)
    (alike : ∀ F, F ⊆ (places Y k)ᶜ → ∀ h ∈ Y k, ∀ h' ∈ Y k, same (h ∪ F) (h' ∪ F)) {E : Finset ι → Finset ι → C → Prop}
    (one : ∀ F, F ⊆ (places Y k)ᶜ → ∀ c, ∃ h ∈ Y k, ¬ E h F c) : most (fun T c => T ∩ places Y k ∈ Y k ∧ E (T ∩ places Y k) (T \ places Y k) c) (2 * p ^ 3) := by
  classical
  set W := places Y k with hW
  have q : 0 ≤ 1 - p := by linarith
  have cut : ∀ h ∈ Y k, ∀ F, F ⊆ Wᶜ → (h ∪ F) ∩ W = h ∧ (h ∪ F) \ W = F := fun h hh F hF => by
    have a := mem_places (Y := Y) hh
    constructor <;> ext i <;> simp only [mem_inter, mem_union, mem_sdiff] <;> constructor
    · rintro ⟨x | x, y⟩
      · exact x
      · exact absurd y (mem_compl.1 (hF x))
    · exact fun x => ⟨.inl x, a x⟩
    · rintro ⟨x | x, y⟩
      · exact absurd (a x) y
      · exact x
    · exact fun x => ⟨.inr x, mem_compl.1 (hF x)⟩
  have all := U.groups Wᶜ.powerset (fun F => (Y k).image (· ∪ F)) (fun F => p ^ 3 * (1 - p) ^ (#W - 3) * chance r Wᶜ F) 2 (B := fun T c => E (T ∩ W) (T \ W) c)
    (fun F _ => mul_nonneg (mul_nonneg (by positivity) (pow_nonneg q _)) (chance_nonneg h0 h1 _ _))
    (fun F hF T hT => by obtain ⟨h, hh, rfl⟩ := mem_image.1 hT; exact chance_group rate size hh (mem_powerset.1 hF))
    (fun F hF F' hF' T hT hT' => by
      obtain ⟨h, hh, rfl⟩ := mem_image.1 hT
      obtain ⟨h', hh', e⟩ := mem_image.1 hT'
      rw [← (cut h hh F (mem_powerset.1 hF)).2, ← (cut h' hh' F' (mem_powerset.1 hF')).2, e])
    (fun F hF T hT S hS => by
      obtain ⟨h, hh, rfl⟩ := mem_image.1 hT
      obtain ⟨h', hh', rfl⟩ := mem_image.1 hS
      exact alike F (mem_powerset.1 hF) h hh h' hh')
    (fun F hF c Z hZ hE => by
      obtain ⟨h, hh, no⟩ := one F (mem_powerset.1 hF) c
      have less : Z ⊆ ((Y k).image (· ∪ F)).erase (h ∪ F) := fun T hT => mem_erase.2 ⟨fun e => no (by
        have := hE T hT
        rwa [e, (cut h hh F (mem_powerset.1 hF)).1, (cut h hh F (mem_powerset.1 hF)).2] at this), hZ hT⟩
      have := card_le_card less
      rw [card_erase_of_mem (mem_image_of_mem _ hh)] at this
      have := card_image_le (s := Y k) (f := (· ∪ F))
      omega)
  refine U.larger (fun T c a => ⟨⟨T \ W, mem_powerset.2 fun i hi => mem_compl.2 (mem_sdiff.1 hi).2, mem_image.2 ⟨T ∩ W, a.1, by rw [union_comm]; exact sdiff_union_inter T W⟩⟩, a.2⟩) all ?_
  rw [← mul_sum, chance_all, mul_one]
  push_cast
  have : p ^ 3 * (1 - p) ^ (#W - 3) ≤ p ^ 3 := mul_le_of_le_one_right (by positivity) (pow_le_one₀ q (by linarith))
  linarith
end Upper

/-! ## The groups of a lower end -/

/-- **Whatever is answered.**  If `B` is false for one set of a group at most, always with the same errors far away, then `B` is as likely as all sets of all groups but one in each. -/
theorem Lower.ends {same : Finset ι → Finset ι → Prop} {least : (Finset ι → C → Prop) → ℝ → Prop} (L : Lower r same least) {κ : Type} [Fintype κ] {Y : κ → Finset (Finset ι)}
    {c : ℕ} {B : Finset ι → C → Prop} (rate : ∀ k, ∀ i ∈ places Y k, r i = p) (size : ∀ k, ∀ h ∈ Y k, #h = c) (alike : ∀ k F, Good Y k F → ∀ a ∈ Y k, ∀ b ∈ Y k, same (a ∪ F) (b ∪ F))
    (one : ∀ k F, Good Y k F → ∀ o, ∀ a ∈ Y k, ∀ b ∈ Y k, ¬ B (a ∪ F) o → ¬ B (b ∪ F) o → a = b) {q : ℝ}
    (le : ∀ X : Finset (κ × Finset ι), (∀ x, x ∈ X ↔ Good Y x.1 x.2) →
      q ≤ ∑ x ∈ X, ((#(Y x.1) - 1 : ℕ) : ℝ) * (p ^ c * (1 - p) ^ (#(places Y x.1) - c) * chance r (places Y x.1)ᶜ x.2)) : least B q := by
  classical
  refine L.smaller (fun _ _ => id) (L.groups (univ.filter fun x : κ × Finset ι => Good Y x.1 x.2) (fun x => (Y x.1).image (· ∪ x.2))
    (fun x => p ^ c * (1 - p) ^ (#(places Y x.1) - c) * chance r (places Y x.1)ᶜ x.2) (fun x => #(Y x.1) - 1) (B := B) (fun x hx T hT => ?_) (fun x hx x' hx' T hT hT' => ?_)
    (fun x hx T hT S hS => ?_) fun x hx o => ?_) (le _ fun x => by simp)
  · obtain ⟨h, hh, rfl⟩ := mem_image.1 hT
    exact chance_group (rate _) size hh (mem_filter.1 hx).2.apart
  · obtain ⟨h, hh, rfl⟩ := mem_image.1 hT
    obtain ⟨h', hh', e⟩ := mem_image.1 hT'
    obtain ⟨a, -, b⟩ := Good.once size (mem_filter.1 hx).2 (mem_filter.1 hx').2 hh hh' e.symm
    exact Prod.ext a b
  · obtain ⟨h, hh, rfl⟩ := mem_image.1 hT
    obtain ⟨h', hh', rfl⟩ := mem_image.1 hS
    exact alike _ _ (mem_filter.1 hx).2 h hh h' hh'
  · have g := (mem_filter.1 hx).2
    refine ⟨((Y x.1).filter fun h => B (h ∪ x.2) o).image (· ∪ x.2), image_subset_image (filter_subset _ _), fun T hT => ?_, ?_⟩
    · obtain ⟨h, hh, rfl⟩ := mem_image.1 hT; exact (mem_filter.1 hh).2
    · rw [card_image_of_injOn fun a ha b hb e => (Good.once size g g (mem_filter.1 ha).1 (mem_filter.1 hb).1 e).2.1]
      have rest : #((Y x.1).filter fun h => ¬ B (h ∪ x.2) o) ≤ 1 := card_le_one.2 fun a ha b hb => one _ _ g o a (mem_filter.1 ha).1 b (mem_filter.1 hb).1 (mem_filter.1 ha).2 (mem_filter.1 hb).2
      have := card_filter_add_card_filter_not (s := Y x.1) fun h => B (h ∪ x.2) o
      show #(Y x.1) - 1 ≤ _
      omega

/-! ## The sums, for one way to answer -/
section
variable {same : Finset ι → Finset ι → Prop} (h0 : ∀ i, 0 ≤ r i) (h1 : ∀ i, r i ≤ 1) {answer : Finset ι → C} (alike : ∀ T S, same T S → answer T = answer S)
include h0 h1 alike

open Classical in
theorem Upper.of_answer : Upper r same fun (B : Finset ι → C → Prop) q => ∑ T ∈ univ.filter (fun T => B T (answer T)), chance r univ T ≤ q := by
  have pos : ∀ T, 0 ≤ chance r (univ : Finset ι) T := chance_nonneg h0 h1 _
  refine ⟨fun A X h => sum_le_sum_of_subset_of_nonneg (fun T hT => (h T).2 (mem_filter.1 hT).2) fun T _ _ => pos T, fun imp h le => ?_, fun {A B a b} h g => ?_, fun {κ} X Y w k {B} pw weight _ sames few => ?_⟩
  · exact (sum_le_sum_of_subset_of_nonneg (fun T hT => mem_filter.2 ⟨mem_univ _, imp _ _ (mem_filter.1 hT).2⟩) fun T _ _ => pos T).trans (h.trans le)
  · refine (sum_le_sum_of_subset_of_nonneg (t := univ.filter (fun T => A T (answer T)) ∪ univ.filter fun T => B T (answer T)) (fun T hT => ?_) fun T _ _ => pos T).trans
      ((sum_union_le pos _ _).trans (add_le_add h g))
    simp only [mem_filter, mem_univ, true_and] at hT
    exact mem_union.2 (hT.imp (fun a => mem_filter.2 ⟨mem_univ _, a⟩) fun a => mem_filter.2 ⟨mem_univ _, a⟩)
  · refine (sum_le_sum_of_subset_of_nonneg (t := X.biUnion fun x => (Y x).filter fun T => B T (answer T)) (fun T hT => ?_) fun T _ _ => pos T).trans ((sum_all_le pos _ _).trans ?_)
    · simp only [mem_filter, mem_univ, true_and] at hT
      obtain ⟨⟨x, hx, hT⟩, b⟩ := hT
      exact mem_biUnion.2 ⟨x, hx, mem_filter.2 ⟨hT, b⟩⟩
    · rw [mul_sum]
      refine sum_le_sum fun x hx => ?_
      rw [sum_congr rfl fun T hT => weight x hx T (mem_filter.1 hT).1, sum_const, nsmul_eq_mul]
      refine mul_le_mul_of_nonneg_right (Nat.cast_le.2 ?_) (pw x hx)
      rcases (Y x).eq_empty_or_nonempty with e | ⟨S, hS⟩
      · simp [e]
      · exact few x hx (answer S) _ (filter_subset _ _) fun T hT => by rw [← alike T S (sames x hx T (mem_filter.1 hT).1 S hS)]; exact (mem_filter.1 hT).2

open Classical in
theorem Lower.of_answer : Lower r same fun (B : Finset ι → C → Prop) q => q ≤ ∑ T ∈ univ.filter (fun T => B T (answer T)), chance r univ T := by
  have pos : ∀ T, 0 ≤ chance r (univ : Finset ι) T := chance_nonneg h0 h1 _
  refine ⟨fun imp h le => ?_, fun {κ} X Y w k {B} weight apart sames many => ?_⟩
  · exact (le.trans h).trans (sum_le_sum_of_subset_of_nonneg (fun T hT => mem_filter.2 ⟨mem_univ _, imp _ _ (mem_filter.1 hT).2⟩) fun T _ _ => pos T)
  · refine le_trans (sum_le_sum fun x hx => ?_) ((sum_biUnion (s := X) (t := fun x => (Y x).filter fun T => B T (answer T)) (f := chance r univ) fun x hx x' hx' ne => ?_).symm.trans_le
      (sum_le_sum_of_subset_of_nonneg (fun T hT => ?_) fun T _ _ => pos T))
    · rw [sum_congr rfl fun T hT => weight x hx T (mem_filter.1 hT).1, sum_const, nsmul_eq_mul]
      rcases (Y x).eq_empty_or_nonempty with e | ⟨S, hS⟩
      · obtain ⟨Z, hZ, -, le⟩ := many x hx (answer univ)
        rw [e, subset_empty] at hZ
        rw [hZ, card_empty] at le
        simp [e, Nat.le_zero.1 le]
      · obtain ⟨Z, hZ, b, le⟩ := many x hx (answer S)
        refine mul_le_mul_of_nonneg_right (Nat.cast_le.2 (le.trans (card_le_card fun T hT => mem_filter.2 ⟨hZ hT, ?_⟩))) (by rw [← weight x hx S hS]; exact pos S)
        rw [alike T S (sames x hx T (hZ hT) S hS)]; exact b T hT
    · exact disjoint_left.2 fun T a b => ne (apart x hx x' hx' T (mem_filter.1 a).1 (mem_filter.1 b).1)
    · obtain ⟨x, -, h⟩ := mem_biUnion.1 hT
      exact mem_filter.2 ⟨mem_univ _, (mem_filter.1 h).2⟩
end
end LogicalQ.Layers.Far
