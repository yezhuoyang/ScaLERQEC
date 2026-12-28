import LogicalQ.HalfSum
/-!
# Sets with six errors, and groups of three halves

`tie` counts each pair of halves of `z` once: ten pairs for a set `z` with six errors.  If three halves `a`, `b`, `c` have the same checks and different logical operators, then
`a ∪ b`, `a ∪ c` and `b ∪ c` are three sets, and each has one of its pairs here.  But an answer fits one of the three, so only two of them end in the event, and not three.
`halves_sum` says what this saves: `p³` for each such group.  The price is `15·p⁴` for each `z` and `18·p⁴` for each group.
-/
namespace LogicalQ.Layers.Far
open Finset
variable {ι κ : Type*} [Fintype ι] [DecidableEq ι] {p : ℝ}

open Classical in
/-- **The errors in `z` are `h`, or the other half**, and `Q`, which holds for one of the two at most. -/
theorem both_halves (h0 : 0 ≤ p) (h1 : p ≤ 1) {z h : Finset ι} (sub : h ⊆ z) (half : 2 * #h = #z) {Q : Finset ι → Prop} (one : ∀ T, Q T → ¬ Q (symmDiff T z)) :
    ∑ T ∈ univ.filter (fun T : Finset ι => T ∩ z = h ∧ Q T), chance p univ T + ∑ T ∈ univ.filter (fun T : Finset ι => T ∩ z = z \ h ∧ Q T), chance p univ T ≤ p ^ #h := by
  have pos : ∀ T, 0 ≤ chance p (univ : Finset ι) T := chance_nonneg h0 h1 _
  have other : #(z \ h) = #h := by have := card_sdiff_add_card_eq_card sub; omega
  have size : ∀ T : Finset ι, T ∩ z = z \ h → #(symmDiff T z) = #T := fun T e => by
    have a1 : #(symmDiff T z) = #(T \ z) + #(z \ T) := card_union_of_disjoint disjoint_sdiff_sdiff
    have a2 := card_sdiff_add_card_inter T z
    have a3 := card_sdiff_add_card_inter z T
    rw [inter_comm z T] at a3
    rw [e] at a2 a3
    omega
  have moved : ∑ T ∈ univ.filter (fun T : Finset ι => T ∩ z = z \ h ∧ Q T), chance p univ T = ∑ T ∈ (univ.filter fun T : Finset ι => T ∩ z = z \ h ∧ Q T).image (symmDiff · z), chance p univ T := by
    rw [sum_image fun S _ T _ e => symmDiff_left_injective z e]
    exact sum_congr rfl fun T hT => by rw [chance, chance, size T (mem_filter.1 hT).2.1]
  have apart : Disjoint (univ.filter fun T : Finset ι => T ∩ z = h ∧ Q T) ((univ.filter fun T : Finset ι => T ∩ z = z \ h ∧ Q T).image (symmDiff · z)) := disjoint_left.2 fun T a b => by
    obtain ⟨S, hS, rfl⟩ := mem_image.1 b
    exact one S (mem_filter.1 hS).2.2 (mem_filter.1 a).2.2
  rw [moved, ← sum_union apart, ← chance_above p (subset_univ h)]
  refine sum_le_sum_of_subset_of_nonneg (fun T hT => ?_) fun T _ _ => pos T
  refine mem_filter.2 ⟨mem_powerset.2 (subset_univ _), ?_⟩
  rcases mem_union.1 hT with hT | hT
  · rw [← (mem_filter.1 hT).2.1]; exact inter_subset_left
  · obtain ⟨S, hS, rfl⟩ := mem_image.1 hT
    have e := (mem_filter.1 hS).2.1
    intro i hi
    have : i ∉ S := fun iS => (mem_sdiff.1 (e ▸ mem_inter.2 ⟨iS, sub hi⟩)).2 hi
    exact mem_symmDiff.2 (.inr ⟨sub hi, this⟩)

open Classical in
/-- **A group of three.**  For the errors `F` outside, the event is false for one of the three. -/
theorem group_of_three (h0 : 0 ≤ p) (h1 : p ≤ 1) {Y : κ → Finset (Finset ι)} (size : ∀ k, ∀ h ∈ Y k, #h = 3) {k : κ} (three : #(Y k) = 3) {E : Finset ι → Finset ι → Prop}
    (one : ∀ F, F ⊆ (places Y k)ᶜ → ∃ h ∈ Y k, ¬ E h F) :
    ∑ T ∈ univ.filter (fun T : Finset ι => T ∩ places Y k ∈ Y k ∧ E (T ∩ places Y k) (T \ places Y k)), chance p univ T ≤ 2 * p ^ 3 := by
  set W := places Y k with hW
  have pos : ∀ T, 0 ≤ chance p (univ : Finset ι) T := chance_nonneg h0 h1 _
  have q : 0 ≤ 1 - p := by linarith
  have cover : univ.filter (fun T : Finset ι => T ∩ W ∈ Y k ∧ E (T ∩ W) (T \ W)) ⊆ Wᶜ.powerset.biUnion fun F => ((Y k).filter fun h => E h F).biUnion fun h => {h ∪ F} := fun T hT => by
    obtain ⟨-, a, b⟩ := mem_filter.1 hT
    exact mem_biUnion.2 ⟨T \ W, mem_powerset.2 fun i hi => mem_compl.2 (mem_sdiff.1 hi).2, mem_biUnion.2 ⟨T ∩ W, mem_filter.2 ⟨a, b⟩, mem_singleton.2 (by rw [union_comm]; exact (sdiff_union_inter T W).symm)⟩⟩
  refine (sum_le_sum_of_subset_of_nonneg cover fun T _ _ => pos T).trans ((sum_all_le pos _ _).trans ?_)
  calc _ ≤ ∑ F ∈ Wᶜ.powerset, 2 * p ^ 3 * chance p Wᶜ F := sum_le_sum fun F hF => ?_
    _ = 2 * p ^ 3 := by rw [← mul_sum, chance_all, mul_one]
  refine (sum_all_le pos _ _).trans ?_
  rw [sum_congr rfl fun h hh => by rw [sum_singleton, chance_group p size (mem_filter.1 hh).1 (mem_powerset.1 hF)], sum_const, nsmul_eq_mul]
  obtain ⟨h, hh, no⟩ := one F (mem_powerset.1 hF)
  have two : #((Y k).filter fun h => E h F) ≤ 2 := by
    have : (Y k).filter (fun h => E h F) ⊆ (Y k).erase h := fun h' h'' => mem_erase.2 ⟨fun e => no (e ▸ (mem_filter.1 h'').2), (mem_filter.1 h'').1⟩
    have := card_le_card this
    rw [card_erase_of_mem hh] at this; omega
  have c0 : 0 ≤ chance p Wᶜ F := chance_nonneg h0 h1 _ _
  have small : p ^ 3 * (1 - p) ^ (#W - 3) ≤ p ^ 3 := mul_le_of_le_one_right (by positivity) (pow_le_one₀ q (by linarith))
  calc _ ≤ (2 : ℝ) * (p ^ 3 * chance p Wᶜ F) := mul_le_mul (by exact_mod_cast two) (mul_le_mul_of_nonneg_right small c0) (mul_nonneg (mul_nonneg (by positivity) (pow_nonneg q _)) c0) (by norm_num)
    _ = _ := by ring

open Classical in
/-- **Sets with six errors**, with the groups `K` of three halves. -/
theorem halves_sum (h0 : 0 ≤ p) (h1 : p ≤ 1) {S : Finset (Finset ι)} (six : ∀ z ∈ S, #z = 6) {Y : κ → Finset (Finset ι)} (size : ∀ k, ∀ h ∈ Y k, #h = 3) {K : Finset κ}
    (three : ∀ k ∈ K, #(Y k) = 3) (disjoint : ∀ k ∈ K, ∀ h ∈ Y k, ∀ h' ∈ Y k, h ≠ h' → Disjoint h h') (whole : ∀ k ∈ K, ∀ h ∈ Y k, ∀ h' ∈ Y k, h ≠ h' → h ∪ h' ∈ S)
    (apart : ∀ k ∈ K, ∀ k' ∈ K, ∀ h ∈ Y k, h ∈ Y k' → k = k') {Q : Finset ι → Finset ι → Prop} (one : ∀ z ∈ S, ∀ T, Q z T → ¬ Q z (symmDiff T z))
    (fits : ∀ k ∈ K, ∀ F, F ⊆ (places Y k)ᶜ → ∃ h ∈ Y k, ∀ h' ∈ Y k, h' ≠ h → ¬ Q (h ∪ h') (h ∪ F)) :
    ∑ T ∈ univ.filter (fun T : Finset ι => ∃ z ∈ S, #z ≤ 2 * #(T ∩ z) ∧ Q z T), chance p univ T ≤ #S * (10 * p ^ 3 + 15 * p ^ 4) + #K * (18 * p ^ 4 - p ^ 3) := by
  have pos : ∀ T, 0 ≤ chance p (univ : Finset ι) T := chance_nonneg h0 h1 _
  -- all halves, and those in a group of three
  set O : Finset (Finset ι × Finset ι) := S.biUnion fun z => (z.powersetCard 3).image fun h => (z, h) with hO
  set I : Finset (Σ _ : κ, Finset ι × Finset ι) := K.sigma fun k => (Y k).offDiag with hI
  set G : Finset (Finset ι × Finset ι) := I.image fun x => (x.2.1 ∪ x.2.2, x.2.1) with hG
  have memO : ∀ z h, (z, h) ∈ O ↔ z ∈ S ∧ h ⊆ z ∧ #h = 3 := fun z h => by
    simp only [hO, mem_biUnion, mem_image, mem_powersetCard, Prod.mk.injEq]
    exact ⟨fun ⟨z', hz, h', ⟨a, b⟩, e1, e2⟩ => by subst e1; subst e2; exact ⟨hz, a, b⟩, fun ⟨a, b, c⟩ => ⟨z, a, h, ⟨b, c⟩, rfl, rfl⟩⟩
  have memG : ∀ z h, (z, h) ∈ G ↔ ∃ k ∈ K, h ∈ Y k ∧ ∃ h' ∈ Y k, h ≠ h' ∧ h ∪ h' = z := fun z h => by
    simp only [hG, hI, mem_image, mem_sigma, mem_offDiag, Prod.mk.injEq]
    constructor
    · rintro ⟨⟨k, a, b⟩, ⟨hk, ha, hb, ne⟩, e1, e2⟩
      dsimp only at hk ha hb ne e1 e2
      subst e2
      exact ⟨k, hk, ha, b, hb, ne, e1⟩
    · rintro ⟨k, hk, ha, h', hb, ne, e⟩
      exact ⟨⟨k, h, h'⟩, ⟨hk, ha, hb, ne⟩, e, rfl⟩
  have inside : G ⊆ O := by
    rintro ⟨z, h⟩ hx
    obtain ⟨k, hk, ha, h', hb, ne, rfl⟩ := (memG z h).1 hx
    exact (memO _ _).2 ⟨whole k hk h ha h' hb ne, subset_union_left, size k h ha⟩
  have cO : #O = 20 * #S := by
    rw [hO, card_biUnion fun a _ b _ ne => disjoint_left.2 fun x hx hy => by
      obtain ⟨_, _, rfl⟩ := mem_image.1 hx
      obtain ⟨_, _, e⟩ := mem_image.1 hy
      exact ne (congrArg Prod.fst e).symm]
    rw [sum_congr rfl fun z hz => by rw [card_image_of_injective _ fun a b e => congrArg Prod.snd e, card_powersetCard, six z hz], sum_const, smul_eq_mul, mul_comm]; rfl
  have cG : #G = 6 * #K := by
    rw [hG, card_image_of_injOn, hI, card_sigma, sum_congr rfl fun k hk => by rw [offDiag_card, three k hk], sum_const, smul_eq_mul, mul_comm]
    rintro ⟨k, a, b⟩ hx ⟨k', a', b'⟩ hy e
    simp only [hI, coe_sigma, Set.mem_sigma_iff, mem_coe, mem_offDiag] at hx hy
    obtain ⟨hk, ha, hb, ne⟩ := hx
    obtain ⟨hk', ha', hb', ne'⟩ := hy
    simp only [Prod.mk.injEq] at e
    obtain ⟨e, rfl⟩ := e
    obtain rfl := apart k hk k' hk' a ha ha'
    have : b = b' := by
      have d1 := disjoint k hk a ha b hb ne
      have d2 := disjoint k hk a ha b' hb' ne'
      rw [← union_sdiff_cancel_left d1, e, union_sdiff_cancel_left d2]
    subst this; rfl
  -- the two halves of a pair are both in it, or none
  have turn : ∀ x ∈ O \ G, (x.1, x.1 \ x.2) ∈ O \ G := fun ⟨z, h⟩ hx => by
    obtain ⟨a, b⟩ := mem_sdiff.1 hx
    obtain ⟨hz, sub, c⟩ := (memO _ _).1 a
    have c' : #(z \ h) = 3 := by have := card_sdiff_add_card_eq_card sub; rw [six z hz] at this; omega
    show (z, z \ h) ∈ O \ G
    refine mem_sdiff.2 ⟨(memO _ _).2 ⟨hz, sdiff_subset, c'⟩, fun g => b ((memG _ _).2 ?_)⟩
    obtain ⟨k, hk, ha, h', hb, ne, e⟩ := (memG _ _).1 g
    have : h = h' := by
      have d := disjoint k hk _ ha h' hb ne
      calc h = z \ (z \ h) := (Finset.sdiff_sdiff_eq_self sub).symm
        _ = (z \ h ∪ h') \ (z \ h) := by rw [e]
        _ = h' := union_sdiff_cancel_left d
    subst this
    exact ⟨k, hk, hb, z \ h, ha, ne.symm, union_sdiff_of_subset sub⟩
  have back : ∀ x ∈ O \ G, x.1 \ (x.1 \ x.2) = x.2 := fun ⟨z, h⟩ hx => Finset.sdiff_sdiff_eq_self ((memO _ _).1 (mem_sdiff.1 hx).1).2.1
  set f : Finset ι × Finset ι → ℝ := fun x => ∑ T ∈ univ.filter (fun T : Finset ι => T ∩ x.1 = x.2 ∧ Q x.1 T), chance p univ T with hf
  have pairs : ∑ x ∈ O \ G, f x ≤ (10 * #S - 3 * #K) * p ^ 3 := by
    have same : ∑ x ∈ O \ G, f x = ∑ x ∈ O \ G, f (x.1, x.1 \ x.2) :=
      sum_nbij' (fun x => (x.1, x.1 \ x.2)) (fun x => (x.1, x.1 \ x.2)) turn turn (fun x hx => Prod.ext rfl (back x hx)) (fun x hx => Prod.ext rfl (back x hx)) fun x hx => by rw [back x hx]
    have each : ∑ x ∈ O \ G, (f x + f (x.1, x.1 \ x.2)) ≤ ∑ x ∈ O \ G, p ^ 3 := sum_le_sum fun ⟨z, h⟩ hx => by
      obtain ⟨hz, sub, c⟩ := (memO _ _).1 (mem_sdiff.1 hx).1
      have := both_halves h0 h1 sub (by rw [c, six z hz]) (Q := Q z) (one z hz)
      rwa [c] at this
    rw [sum_add_distrib, ← same, sum_const, nsmul_eq_mul, card_sdiff_of_subset inside, Nat.cast_sub (card_le_card inside), cO, cG] at each
    push_cast at each
    linarith
  -- the cases
  have cover : univ.filter (fun T : Finset ι => ∃ z ∈ S, #z ≤ 2 * #(T ∩ z) ∧ Q z T) ⊆
      ((S.biUnion fun z => univ.filter fun T : Finset ι => 4 ≤ #(T ∩ z)) ∪ (O \ G).biUnion fun x => univ.filter fun T : Finset ι => T ∩ x.1 = x.2 ∧ Q x.1 T) ∪
        ((K.biUnion fun k => univ.filter fun T : Finset ι => T ∩ places Y k ∈ Y k ∧ ∃ h' ∈ Y k, h' ≠ T ∩ places Y k ∧ Q (T ∩ places Y k ∪ h') (T ∩ places Y k ∪ T \ places Y k)) ∪
          K.biUnion fun k => (Y k).biUnion fun h => (places Y k \ h).biUnion fun w => univ.powerset.filter (insert w h ⊆ ·)) := fun T hT => by
    obtain ⟨-, z, hz, c, hQ⟩ := mem_filter.1 hT
    rw [six z hz] at c
    by_cases four : 4 ≤ #(T ∩ z)
    · exact mem_union_left _ (mem_union_left _ (mem_biUnion.2 ⟨z, hz, mem_filter.2 ⟨mem_univ _, four⟩⟩))
    have hO' : (z, T ∩ z) ∈ O := (memO _ _).2 ⟨hz, inter_subset_right, by omega⟩
    by_cases g : (z, T ∩ z) ∈ G
    · refine mem_union_right _ ?_
      obtain ⟨k, hk, ha, h', hb, ne, e⟩ := (memG _ _).1 g
      have sub : T ∩ z ⊆ T ∩ places Y k := fun i hi => mem_inter.2 ⟨(mem_inter.1 hi).1, mem_places ha hi⟩
      by_cases same : T ∩ places Y k = T ∩ z
      · refine mem_union_left _ (mem_biUnion.2 ⟨k, hk, mem_filter.2 ⟨mem_univ _, by rw [same]; exact ha, h', hb, by rw [same]; exact ne.symm, ?_⟩⟩)
        rw [union_comm (T ∩ places Y k) (T \ places Y k), sdiff_union_inter, same, e]; exact hQ
      · obtain ⟨w, hw, no⟩ := exists_of_ssubset (ssubset_of_subset_of_ne sub (Ne.symm same))
        refine mem_union_right _ (mem_biUnion.2 ⟨k, hk, mem_biUnion.2 ⟨_, ha, mem_biUnion.2 ⟨w, mem_sdiff.2 ⟨(mem_inter.1 hw).2, no⟩, mem_filter.2 ⟨by simp, ?_⟩⟩⟩⟩)
        exact insert_subset (mem_inter.1 hw).1 inter_subset_left
    · exact mem_union_left _ (mem_union_right _ (mem_biUnion.2 ⟨_, mem_sdiff.2 ⟨hO', g⟩, mem_filter.2 ⟨mem_univ _, rfl, hQ⟩⟩))
  refine (sum_le_sum_of_subset_of_nonneg cover fun T _ _ => pos T).trans ((sum_union_le pos _ _).trans (add_le_add ((sum_union_le pos _ _).trans (add_le_add ((sum_all_le pos _ _).trans
    (sum_le_sum (g := fun _ => 15 * p ^ 4) fun z hz => ?_)) ((sum_all_le pos _ _).trans pairs))) ((sum_union_le pos _ _).trans (add_le_add ((sum_all_le pos _ _).trans
      (sum_le_sum (g := fun _ => 2 * p ^ 3) fun k hk => ?_)) ((sum_all_le pos _ _).trans (sum_le_sum (g := fun _ => 18 * p ^ 4) fun k hk => ?_))))) |>.trans (le_of_eq ?_))
  · have := hit (z := z) (k := 4) h0 h1
    rw [six z hz] at this
    exact this.trans (le_of_eq (by norm_num [Nat.choose]))
  · refine le_trans (le_of_eq (sum_congr (by congr) fun _ _ => rfl)) (group_of_three h0 h1 size (three k hk) (E := fun h F => ∃ h' ∈ Y k, h' ≠ h ∧ Q (h ∪ h') (h ∪ F)) fun F hF => ?_)
    obtain ⟨h, hh, no⟩ := fits k hk F hF
    exact ⟨h, hh, fun ⟨h', a, b, c⟩ => no h' a b c⟩
  · have nine : #(places Y k) ≤ 9 := (card_biUnion_le).trans (by show ∑ a ∈ Y k, #a ≤ 9; rw [sum_congr rfl fun a ha => size k a ha, sum_const, three k hk]; norm_num)
    have four : ∀ h ∈ Y k, ∀ w ∈ places Y k \ h, ∑ T ∈ (univ : Finset ι).powerset.filter (insert w h ⊆ ·), chance p univ T = p ^ 4 := fun h hh w hw => by
      rw [chance_above p (subset_univ _), card_insert_of_notMem (mem_sdiff.1 hw).2, size k h hh]
    calc _ ≤ ∑ h ∈ Y k, ∑ w ∈ places Y k \ h, p ^ 4 := (sum_all_le pos _ _).trans (sum_le_sum fun h hh => (sum_all_le pos _ _).trans (sum_le_sum fun w hw => (four h hh w hw).le))
      _ ≤ ∑ h ∈ Y k, 6 * p ^ 4 := sum_le_sum fun h hh => by
          rw [sum_const, nsmul_eq_mul]
          have := card_sdiff_add_card_eq_card (mem_places (Y := Y) hh)
          rw [size k h hh] at this
          exact mul_le_mul_of_nonneg_right (by exact_mod_cast (by omega : #(places Y k \ h) ≤ 6)) (by positivity)
      _ = _ := by rw [sum_const, three k hk, nsmul_eq_mul]; push_cast; ring
  · simp only [sum_const, nsmul_eq_mul]; ring
end LogicalQ.Layers.Far
