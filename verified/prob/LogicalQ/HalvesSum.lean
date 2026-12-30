import LogicalQ.SetRules
/-!
# Sets with six errors, and groups of three halves

`Upper.tie` counts each pair of halves of `z` once: ten pairs for a set `z` with six errors.  If three halves `a`, `b`, `c` have the same checks and different logical operators, then
`a ∪ b`, `a ∪ c` and `b ∪ c` are three sets, and each has one of its pairs here.  But an answer fits one of the three, so only two of them end in the event, and not three.
`Upper.halves` says what this saves: `p³` for each such group.  The price is `15·p⁴` for each `z` and `18·p⁴` for each group.
-/
namespace LogicalQ.Layers.Far
open Finset
variable {ι : Type} [Fintype ι] [DecidableEq ι] {κ C : Type*} {r : ι → ℝ} {p : ℝ} {same : Finset ι → Finset ι → Prop} {most : (Finset ι → C → Prop) → ℝ → Prop}

/-- **Sets with six errors**, with the groups `K` of three halves.  `Q z T c` says that the answer `c` is that of the errors `T` without `z`. -/
theorem Upper.halves (U : Upper r same most) (h0 : ∀ i, 0 ≤ r i) (h1 : ∀ i, r i ≤ 1) (p0 : 0 ≤ p) (p1 : p ≤ 1) {S : Finset (Finset ι)} (rate : ∀ z ∈ S, ∀ i ∈ z, r i = p) (six : ∀ z ∈ S, #z = 6) {Y : κ → Finset (Finset ι)} (size : ∀ k, ∀ h ∈ Y k, #h = 3)
    {K : Finset κ} (three : ∀ k ∈ K, #(Y k) = 3) (disjoint : ∀ k ∈ K, ∀ h ∈ Y k, ∀ h' ∈ Y k, h ≠ h' → Disjoint h h')
    (whole : ∀ k ∈ K, ∀ h ∈ Y k, ∀ h' ∈ Y k, h ≠ h' → h ∪ h' ∈ S) (apart : ∀ k ∈ K, ∀ k' ∈ K, ∀ h ∈ Y k, h ∈ Y k' → k = k') {Q : Finset ι → Finset ι → C → Prop}
    (closed : ∀ z ∈ S, ∀ T, same T (symmDiff T z) ∧ same (symmDiff T z) T ∧ same T T) (one : ∀ z ∈ S, ∀ T c, Q z T c → ¬ Q z (symmDiff T z) c)
    (alike : ∀ k ∈ K, ∀ F, F ⊆ (places Y k)ᶜ → ∀ h ∈ Y k, ∀ h' ∈ Y k, same (h ∪ F) (h' ∪ F))
    (fits : ∀ k ∈ K, ∀ F, F ⊆ (places Y k)ᶜ → ∀ c, ∃ h ∈ Y k, ∀ h' ∈ Y k, h' ≠ h → ¬ Q (h ∪ h') (h ∪ F) c) :
    most (fun T c => ∃ z ∈ S, #z ≤ 2 * #(T ∩ z) ∧ Q z T c) (#S * (10 * p ^ 3 + 15 * p ^ 4) + #K * (18 * p ^ 4 - p ^ 3)) := by
  classical
  have rates : ∀ k ∈ K, ∀ i ∈ places Y k, r i = p := fun k hk i hi => by
    obtain ⟨h, hh, hi⟩ := mem_biUnion.1 hi
    obtain ⟨h', hh', ne⟩ := exists_mem_ne (by rw [three k hk]; norm_num : 1 < #(Y k)) h
    exact rate _ (whole k hk h hh h' hh' ne.symm) i (mem_union_left _ hi)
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
  -- one of the two halves of each pair: the one with the place `a z`
  have some_place : ∀ z ∈ S, ∃ a : Finset ι, ∀ h ⊆ z, (a ⊆ z \ h ↔ ¬ a ⊆ h) := fun z hz => by
    obtain ⟨i, hi⟩ := card_pos.1 (by rw [six z hz]; norm_num : 0 < #z)
    exact ⟨{i}, fun h _ => by simp [hi]⟩
  choose! a ha using some_place
  set R := (O \ G).filter fun x => a x.1 ⊆ x.2 with hR
  have cR : (#R : ℝ) = 10 * #S - 3 * #K := by
    have half : #R = #((O \ G).filter fun x => ¬ a x.1 ⊆ x.2) := card_nbij' (fun x => (x.1, x.1 \ x.2)) (fun x => (x.1, x.1 \ x.2))
      (fun x hx => by
        obtain ⟨hx, y⟩ := mem_filter.1 hx
        obtain ⟨hz, sub, -⟩ := (memO _ _).1 (mem_sdiff.1 hx).1
        exact mem_filter.2 ⟨turn x hx, fun y' => (ha _ hz _ sub).1 y' y⟩)
      (fun x hx => by
        obtain ⟨hx, y⟩ := mem_filter.1 hx
        obtain ⟨hz, sub, -⟩ := (memO _ _).1 (mem_sdiff.1 hx).1
        exact mem_filter.2 ⟨turn x hx, (ha _ hz _ sub).2 y⟩)
      (fun x hx => Prod.ext rfl (back x (mem_filter.1 hx).1)) fun x hx => Prod.ext rfl (back x (mem_filter.1 hx).1)
    have both := card_filter_add_card_filter_not (s := O \ G) fun x => a x.1 ⊆ x.2
    rw [← hR, ← half, card_sdiff_of_subset inside, cO, cG] at both
    have le := card_le_card inside
    rw [cO, cG] at le
    have : #R + 3 * #K = 10 * #S := by omega
    have := congrArg (Nat.cast (R := ℝ)) this
    push_cast at this
    linarith
  -- the cases
  have c1 : most (fun T c => ∃ z ∈ S, 4 ≤ #(T ∩ z)) (∑ z ∈ S, 15 * p ^ 4) := U.any S fun z hz =>
    U.larger (fun _ _ => id) (U.sum (fun T => 4 ≤ #(T ∩ z)) (univ.filter fun T => 4 ≤ #(T ∩ z)) fun T => by simp) (by
      have := hit (z := z) (k := 4) h0 h1
      rw [hits_same (rate z hz), six z hz] at this
      exact this.trans (le_of_eq (by norm_num [Nat.choose])))
  have c2 : most (fun T c => ∃ x ∈ R, (T ∩ x.1 = x.2 ∨ T ∩ x.1 = x.1 \ x.2) ∧ Q x.1 T c) (∑ x ∈ R, p ^ 3) := U.any R fun x hx => by
    obtain ⟨hz, sub, c⟩ := (memO _ _).1 (mem_sdiff.1 (mem_filter.1 hx).1).1
    have := U.both_halves h0 h1 (rate _ hz) sub (by rw [c, six _ hz]) (closed _ hz) (one _ hz)
    rwa [c] at this
  have c3 : most (fun T c => ∃ k ∈ K, T ∩ places Y k ∈ Y k ∧ ∃ h' ∈ Y k, h' ≠ T ∩ places Y k ∧ Q (T ∩ places Y k ∪ h') (T ∩ places Y k ∪ T \ places Y k) c) (∑ k ∈ K, 2 * p ^ 3) := U.any K fun k hk =>
    U.group_of_three h0 h1 p0 p1 size (rates k hk) (three k hk) (alike k hk) (E := fun h F c => ∃ h' ∈ Y k, h' ≠ h ∧ Q (h ∪ h') (h ∪ F) c) fun F hF c => by
      obtain ⟨h, hh, no⟩ := fits k hk F hF c
      exact ⟨h, hh, fun ⟨h', a, b, c⟩ => no h' a b c⟩
  have c4 : most (fun T c => ∃ k ∈ K, ∃ h ∈ Y k, ∃ w ∈ places Y k \ h, insert w h ⊆ T) (∑ k ∈ K, 18 * p ^ 4) := U.any K fun k hk => by
    have nine : #(places Y k) ≤ 9 := (card_biUnion_le).trans (by show ∑ a ∈ Y k, #a ≤ 9; rw [sum_congr rfl fun a ha => size k a ha, sum_const, three k hk]; norm_num)
    refine U.larger (fun _ _ => id) (U.any (Y k) (B := fun h T _ => ∃ w ∈ places Y k \ h, insert w h ⊆ T) (f := fun _ => 6 * p ^ 4) fun h hh => ?_)
      (le_of_eq (by rw [sum_const, three k hk, nsmul_eq_mul]; push_cast; ring))
    refine U.larger (fun _ _ => id) (U.any (places Y k \ h) (B := fun w T _ => insert w h ⊆ T) (f := fun _ => p ^ 4) fun w hw => ?_) ?_
    · refine U.larger (fun _ _ => id) (U.sum (fun T => insert w h ⊆ T) ((univ : Finset ι).powerset.filter (insert w h ⊆ ·)) fun T => by simp) (le_of_eq ?_)
      rw [chance_above r (subset_univ _), prod_congr rfl fun i hi => rates k hk i ((insert_subset (mem_sdiff.1 hw).1 (mem_places hh)) hi), prod_const,
        card_insert_of_notMem (mem_sdiff.1 hw).2, size k h hh]
    · rw [sum_const, nsmul_eq_mul]
      have := card_sdiff_add_card_eq_card (mem_places (Y := Y) hh)
      rw [size k h hh] at this
      exact mul_le_mul_of_nonneg_right (by exact_mod_cast (by omega : #(places Y k \ h) ≤ 6)) (by positivity)
  refine U.larger (fun T c hT => ?_) (U.either (U.either c1 c2) (U.either c3 c4)) (le_of_eq ?_)
  · obtain ⟨z, hz, c, hQ⟩ := hT
    rw [six z hz] at c
    by_cases four : 4 ≤ #(T ∩ z)
    · exact .inl (.inl ⟨z, hz, four⟩)
    have hO' : (z, T ∩ z) ∈ O := (memO _ _).2 ⟨hz, inter_subset_right, by omega⟩
    by_cases g : (z, T ∩ z) ∈ G
    · refine .inr ?_
      obtain ⟨k, hk, ha, h', hb, ne, e⟩ := (memG _ _).1 g
      have sub : T ∩ z ⊆ T ∩ places Y k := fun i hi => mem_inter.2 ⟨(mem_inter.1 hi).1, mem_places ha hi⟩
      by_cases same : T ∩ places Y k = T ∩ z
      · refine .inl ⟨k, hk, by rw [same]; exact ha, h', hb, by rw [same]; exact ne.symm, ?_⟩
        rw [union_comm (T ∩ places Y k) (T \ places Y k), sdiff_union_inter, same, e]; exact hQ
      · obtain ⟨w, hw, no⟩ := exists_of_ssubset (ssubset_of_subset_of_ne sub (Ne.symm same))
        exact .inr ⟨k, hk, _, ha, w, mem_sdiff.2 ⟨(mem_inter.1 hw).2, no⟩, insert_subset (mem_inter.1 hw).1 inter_subset_left⟩
    · have x := mem_sdiff.2 ⟨hO', g⟩
      refine .inl (.inr ?_)
      by_cases y : a z ⊆ T ∩ z
      · exact ⟨(z, T ∩ z), mem_filter.2 ⟨x, y⟩, .inl rfl, hQ⟩
      · exact ⟨(z, z \ (T ∩ z)), mem_filter.2 ⟨turn _ x, (ha z hz _ inter_subset_right).2 y⟩, .inr (back _ x).symm, hQ⟩
  · simp only [sum_const, nsmul_eq_mul, cR]; ring
end LogicalQ.Layers.Far
