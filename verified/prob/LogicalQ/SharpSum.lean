import LogicalQ.FewestSum
import LogicalQ.HalvesSum
/-!
# The sum of the upper end, with the groups of three

`sharp_first` is another bound for the first case of `fewest_sum_of`.  `G` are groups of three sets with three errors each, with the same checks and different logical operators.
Each such group takes `p³` away, and so the first term of the upper end can be that of the lower end.
-/
namespace LogicalQ.Layers.Far
open Finset
variable {N m K : ℕ} {κ : Type*} {d : Bits N →+ Bits m} {l : Bits N →+ Bits K}

/-- The places of the bits of a set are the set. -/
theorem support_ofSet (s : Finset (Fin N)) : support (ofSet s) = s := by ext q; by_cases h : q ∈ s <;> simp [support, ofSet, h]

/-- Two halves without a common place are a smallest unseen set, if no unseen set is smaller. -/
theorem two_halves (least : ∀ z, Unseen d l z → 6 ≤ wt z) {a b : Finset (Fin N)} (ca : #a = 3) (cb : #b = 3) (apart : Disjoint a b) (same : d (ofSet a) = d (ofSet b))
    (ne : l (ofSet a) ≠ l (ofSet b)) : Smallest₁ d l (ofSet (a ∪ b)) := by
  have un : Unseen d l (ofSet (a ∪ b)) := by
    rw [ofSet_union apart]
    exact ⟨by rw [map_add, same, twice], fun e => ne (by rw [map_add] at e; have := congrArg (· + l (ofSet b)) e; simpa [add_assoc, twice] using this)⟩
  exact ⟨un, fun y part hy => part.whole (by rw [wt_ofSet, card_union_of_disjoint apart, ca, cb]; exact least y hy)⟩

/-- Two sets of a group have no place in common, if no unseen set has fewer than six errors: without the common places they would be one. -/
theorem halves_apart (least : ∀ z, Unseen d l z → 6 ≤ wt z) {a b : Finset (Fin N)} (ca : #a = 3) (cb : #b = 3) (same : d (ofSet a) = d (ofSet b)) (ne : l (ofSet a) ≠ l (ofSet b)) :
    Disjoint a b := by
  rw [disjoint_iff_inter_eq_empty, ← card_eq_zero]
  have e : ofSet (symmDiff a b) = ofSet a + ofSet b := by have := ofSet_symmDiff a (ofSet b); rwa [support_ofSet] at this
  have un : Unseen d l (ofSet (symmDiff a b)) := by
    rw [e]
    exact ⟨by rw [map_add, same, twice], fun h => ne (by rw [map_add] at h; have := congrArg (· + l (ofSet b)) h; simpa [add_assoc, twice] using this)⟩
  have w := least _ un
  have a1 : #(symmDiff a b) = #(a \ b) + #(b \ a) := card_union_of_disjoint disjoint_sdiff_sdiff
  have a2 := card_sdiff_add_card_inter a b
  have a3 := card_sdiff_add_card_inter b a
  rw [inter_comm b a] at a3
  rw [wt_ofSet, a1] at w
  omega

open Classical in
/-- The smallest unseen sets with six errors. -/
noncomputable def sixes (d : Bits N →+ Bits m) (l : Bits N →+ Bits K) : Finset (Finset (Fin N)) := univ.filter fun s => Smallest₁ d l (ofSet s) ∧ #s = 6

theorem mem_sixes (s : Finset (Fin N)) : s ∈ sixes d l ↔ Smallest₁ d l (ofSet s) ∧ #s = 6 := by classical exact ⟨fun h => (mem_filter.1 h).2, fun h => mem_filter.2 ⟨mem_univ _, h⟩⟩

/-- **An answer fits one of the halves of a group.**  For the errors `F` outside there is a half `h`, for which the answer is not that of `h` with another half. -/
theorem fits_one {Y : Finset (Finset (Fin N))} (some_half : Y.Nonempty) (disjoint : ∀ h ∈ Y, ∀ h' ∈ Y, h ≠ h' → Disjoint h h')
    (same : ∀ h ∈ Y, ∀ h' ∈ Y, d (ofSet h) = d (ofSet h') ∧ (h ≠ h' → l (ofSet h) ≠ l (ofSet h'))) {F : Finset (Fin N)} (away : ∀ h ∈ Y, Disjoint h F) (answer : Bits m → Option (Bits K)) :
    ∃ h ∈ Y, ∀ h' ∈ Y, h' ≠ h → ¬ answer (d (ofSet (h ∪ F))) = some (l (ofSet (h ∪ F)) + l (ofSet (h ∪ h'))) := by
  have other : ∀ h ∈ Y, ∀ h' ∈ Y, h ≠ h' → l (ofSet (h ∪ F)) + l (ofSet (h ∪ h')) = l (ofSet (h' ∪ F)) := fun h hh h' hh' ne => by
    rw [ofSet_union (away h' hh'), ofSet_union (away h hh), ofSet_union (disjoint h hh h' hh' ne), map_add, map_add, map_add]
    calc _ = (l (ofSet h) + l (ofSet h)) + l (ofSet h') + l (ofSet F) := by abel
      _ = _ := by rw [twice, zero_add]
  have seen : ∀ h ∈ Y, ∀ h' ∈ Y, d (ofSet (h ∪ F)) = d (ofSet (h' ∪ F)) := fun h hh h' hh' => by
    rw [ofSet_union (away h hh), ofSet_union (away h' hh'), map_add, map_add, (same h hh h' hh').1]
  by_cases ex : ∃ h ∈ Y, answer (d (ofSet (h ∪ F))) = some (l (ofSet (h ∪ F)))
  · obtain ⟨h, hh, e⟩ := ex
    refine ⟨h, hh, fun h' hh' ne e' => (same h hh h' hh').2 ne.symm ?_⟩
    rw [other h hh h' hh' ne.symm, e] at e'
    have e'' := Option.some.inj e'
    rw [ofSet_union (away h hh), ofSet_union (away h' hh'), map_add, map_add] at e''
    exact add_right_cancel e''
  · obtain ⟨h, hh⟩ := some_half
    refine ⟨h, hh, fun h' hh' ne e' => ex ⟨h', hh', ?_⟩⟩
    rw [other h hh h' hh' ne.symm, seen h hh h' hh'] at e'
    exact e'

open Classical in
/-- The part of the smallest unseen sets with six errors. -/
theorem sixes_sum {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) (answer : Bits m → Option (Bits K)) (least : ∀ z, Unseen d l z → 6 ≤ wt z)
    {Y : κ → Finset (Finset (Fin N))} (size : ∀ k, ∀ h ∈ Y k, #h = 3) {G : Finset κ} (three : ∀ k ∈ G, #(Y k) = 3)
    (apart : ∀ k ∈ G, ∀ k' ∈ G, ∀ h ∈ Y k, h ∈ Y k' → k = k')
    (same : ∀ k ∈ G, ∀ h ∈ Y k, ∀ h' ∈ Y k, d (ofSet h) = d (ofSet h') ∧ (h ≠ h' → l (ofSet h) ≠ l (ofSet h'))) :
    ∑ T ∈ univ.filter (fun T : Finset (Fin N) => ∃ z ∈ sixes d l, #z ≤ 2 * #(T ∩ z) ∧ answer (d (ofSet T)) = some (l (ofSet T) + l (ofSet z))), chance p univ T ≤
      #(sixes d l) * (10 * p ^ 3 + 15 * p ^ 4) + #G * (18 * p ^ 4 - p ^ 3) :=
  have disjoint : ∀ k ∈ G, ∀ h ∈ Y k, ∀ h' ∈ Y k, h ≠ h' → Disjoint h h' := fun k hk h hh h' hh' ne =>
    halves_apart least (size k h hh) (size k h' hh') (same k hk h hh h' hh').1 ((same k hk h hh h' hh').2 ne)
  le_trans (le_of_eq (sum_congr (by congr) fun _ _ => rfl)) (halves_sum h0 h1 (S := sixes d l) (fun z hz => ((mem_sixes z).1 hz).2) size three disjoint
    (fun k hk h hh h' hh' ne => (mem_sixes _).2 ⟨two_halves least (size k h hh) (size k h' hh') (disjoint k hk h hh h' hh' ne) (same k hk h hh h' hh').1 ((same k hk h hh h' hh').2 ne),
      by rw [card_union_of_disjoint (disjoint k hk h hh h' hh' ne), size k h hh, size k h' hh']⟩) apart
    (Q := fun z T => answer (d (ofSet T)) = some (l (ofSet T) + l (ofSet z)))
    (fun z hz T a => by
      have := other_half answer ((mem_sixes z).1 hz).1.toUnseen T a
      rwa [support_ofSet] at this)
    (fun k hk F hF => fits_one (card_pos.1 (by rw [three k hk]; norm_num)) (disjoint k hk) (same k hk) (fun h hh => apart_of hh hF) answer))

open Classical in
/-- The part of the others, each for itself. -/
theorem others_sum {t : ℕ} {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) (answer : Bits m → Option (Bits K)) {S : Finset (Bits N)} (small : ∀ z ∈ S, Unseen d l z) :
    ∑ T ∈ S.biUnion (fun z => univ.filter fun T : Finset (Fin N) => #(support z) ≤ 2 * #(T ∩ support z) ∧ answer (d (ofSet T)) = some (l (ofSet T) + l z)), chance p univ T ≤
      ∑ z ∈ S, half p (wt z) :=
  (sum_all_le (chance_nonneg h0 h1 _) _ _).trans (sum_le_sum fun z hz => le_trans (le_of_eq (sum_congr (by congr) fun _ _ => rfl))
    (tie (z := support z) (Q := fun T => answer (d (ofSet T)) = some (l (ofSet T) + l z)) h0 h1 fun T a => other_half answer (small z hz) T a))

open Classical in
theorem sixes_card (f : ℕ → ℝ) {t : ℕ} (ht : 3 ≤ t) :
    #(sixes d l) * f 6 = ∑ z ∈ (univ.filter fun z => Smallest₁ d l z ∧ wt z ≤ 2 * t).filter (fun z => wt z = 6), f (wt z) := by
  have e : sixes d l = ((univ.filter fun z => Smallest₁ d l z ∧ wt z ≤ 2 * t).filter fun z => wt z = 6).image support := by
    ext s
    rw [mem_sixes, mem_image]
    constructor
    · rintro ⟨a, c⟩
      exact ⟨ofSet s, mem_filter.2 ⟨mem_filter.2 ⟨mem_univ _, a, by rw [wt_ofSet]; omega⟩, by rw [wt_ofSet]; exact c⟩, support_ofSet s⟩
    · rintro ⟨z, hz, rfl⟩
      obtain ⟨a, c⟩ := mem_filter.1 hz
      exact ⟨by rw [ofSet_support]; exact (mem_filter.1 a).2.1, c⟩
  rw [e, card_image_of_injective _ fun a b h => by rw [← ofSet_support a, ← ofSet_support b, h], ← nsmul_eq_mul, ← sum_const]
  exact sum_congr rfl fun z hz => by rw [(mem_filter.1 hz).2]

open Classical in
/-- **The first case, with the groups of three.** -/
theorem sharp_first {t : ℕ} (ht : 3 ≤ t) {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) (answer : Bits m → Option (Bits K)) (least : ∀ z, Unseen d l z → 6 ≤ wt z)
    {Y : κ → Finset (Finset (Fin N))} (size : ∀ k, ∀ h ∈ Y k, #h = 3) {G : Finset κ} (three : ∀ k ∈ G, #(Y k) = 3)
    (apart : ∀ k ∈ G, ∀ k' ∈ G, ∀ h ∈ Y k, h ∈ Y k' → k = k')
    (same : ∀ k ∈ G, ∀ h ∈ Y k, ∀ h' ∈ Y k, d (ofSet h) = d (ofSet h') ∧ (h ≠ h' → l (ofSet h) ≠ l (ofSet h'))) :
    ∑ T ∈ univ.filter (fun T : Finset (Fin N) => ∃ z, (Smallest₁ d l z ∧ wt z ≤ 2 * t) ∧ #(support z) ≤ 2 * #(T ∩ support z) ∧ answer (d (ofSet T)) = some (l (ofSet T) + l z)),
      chance p univ T ≤ ∑ z ∈ univ.filter (fun z => Smallest₁ d l z ∧ wt z ≤ 2 * t), (half p (wt z) + if wt z ≤ 6 then 15 * p ^ 4 else 0) + #G * (18 * p ^ 4 - p ^ 3) := by
  have pos : ∀ T, 0 ≤ chance p (univ : Finset (Fin N)) T := chance_nonneg h0 h1 _
  have count := sixes_card (d := d) (l := l) (fun n => half p n + if n ≤ 6 then 15 * p ^ 4 else 0) ht
  have h6 : (half p 6 + if 6 ≤ 6 then 15 * p ^ 4 else 0) = 10 * p ^ 3 + 15 * p ^ 4 := by rw [if_pos le_rfl, half]; norm_num [Nat.choose]
  dsimp only at count
  rw [h6] at count
  have six := sixes_sum h0 h1 answer least size three apart same
  rw [count] at six
  set S := univ.filter fun z : Bits N => Smallest₁ d l z ∧ wt z ≤ 2 * t with hS
  have rest := others_sum (t := t) (d := d) (l := l) h0 h1 answer (S := S.filter fun z => ¬ wt z = 6) fun z hz => (mem_filter.1 (mem_filter.1 hz).1).2.1.toUnseen
  have more : ∑ z ∈ S.filter (fun z => ¬ wt z = 6), half p (wt z) ≤ ∑ z ∈ S.filter (fun z => ¬ wt z = 6), (half p (wt z) + if wt z ≤ 6 then 15 * p ^ 4 else 0) :=
    sum_le_sum fun z _ => le_add_of_nonneg_right (by split <;> positivity)
  refine (sum_le_sum_of_subset_of_nonneg (fun T hT => ?_) fun T _ _ => pos T).trans ((sum_union_le pos _ _).trans ((add_le_add (rest.trans more) six).trans (le_of_eq ?_)))
  · obtain ⟨-, z, hz, a, b⟩ := mem_filter.1 hT
    have hz' : z ∈ S := mem_filter.2 ⟨mem_univ _, hz⟩
    by_cases c : wt z = 6
    · refine mem_union_right _ (mem_filter.2 ⟨mem_univ _, support z, (mem_sixes _).2 ⟨by rw [ofSet_support]; exact hz.1, c⟩, a, ?_⟩)
      rw [ofSet_support]; exact b
    · exact mem_union_left _ (mem_biUnion.2 ⟨z, mem_filter.2 ⟨hz', c⟩, mem_filter.2 ⟨mem_univ _, a, b⟩⟩)
  · rw [← sum_filter_add_sum_filter_not S fun z => wt z = 6]; ring

/-! ## The groups of all rounds -/
section
variable {n M L R : ℕ} {col : ℕ → ℕ} {gs : List (List ℕ)}

/-- A set belongs to one group, in one round. -/
theorem Round.group_apart (r : Round n M L col gs) {k k' : Fin R × Fin gs.length} {a : Finset (Fin (R * (n + M)))} (ha : a ∈ groups (errorAt n M R) gs k)
    (ha' : a ∈ groups (errorAt n M R) gs k') : k = k' := by
  have three := r.size k a ha
  obtain ⟨h, hh, e⟩ := mem_groups.1 ha
  obtain ⟨h', hh', e'⟩ := mem_groups.1 ha'
  obtain ⟨i, hi⟩ : a.Nonempty := card_pos.1 (by rw [three]; norm_num)
  have hi' := hi
  rw [← e] at hi; rw [← e'] at hi'
  obtain ⟨q, hq, rfl⟩ := mem_map.1 hi
  have t := ((mem_inRound (errorAt n M R)).1 hi').1
  obtain ⟨t1, i1⟩ := k; obtain ⟨t2, i2⟩ := k'
  dsimp only at t e e' hh hh'
  subst t
  have s := inRound_inj (errorAt n M R) (e.trans e'.symm)
  have hs := same_set (r.threes _ (List.getElem_mem _) h hh).low (r.threes _ (List.getElem_mem _) h' hh').low s
  subst hs
  exact Prod.ext rfl (r.apart i1 i2 h hh hh')

/-- The sets of a group have the same checks and different logical operators. -/
theorem Round.group_alike (r : Round n M L col gs) (low : ∀ q < n, col q < 2 ^ (L + M)) {k : Fin R × Fin gs.length} {a b : Finset (Fin (R * (n + M)))}
    (ha : a ∈ groups (errorAt n M R) gs k) (hb : b ∈ groups (errorAt n M R) gs k) :
    allChecks (R * (n + M)) M R (flipped n M L R col) (ofSet a) = allChecks (R * (n + M)) M R (flipped n M L R col) (ofSet b) ∧
      (a ≠ b → allLogical (R * (n + M)) M L R (flipped n M L R col) (ofSet a) ≠ allLogical (R * (n + M)) M L R (flipped n M L R col) (ofSet b)) := by
  have mem : gs[k.2] ∈ gs := List.getElem_mem _
  obtain ⟨h, hh, rfl⟩ := mem_groups.1 ha
  obtain ⟨h', hh', rfl⟩ := mem_groups.1 hb
  refine ⟨inRound_checks low k.1 (r.checks _ mem h hh h' hh'), fun ne e => ?_⟩
  rw [inRound_logical low, inRound_logical low] at e
  exact r.logical _ mem h hh h' hh' (fun i => ne (by rw [i])) e
end
end LogicalQ.Layers.Far
