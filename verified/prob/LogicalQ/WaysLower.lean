import LogicalQ.WaysShared
import LogicalQ.Independent
import LogicalQ.Every
/-!
# The lower end from the ways to lose

`Part`: what the kernel has found about some of the groups, with their sums.  Parts are put together with `Part.append`.  `lower_sum`: the lower end, as a sum over all errors.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Ways
open Finset
open LogicalQ.Layers.Far (chance Shares)
open LogicalQ.Noise (happenedAt)

/-- Groups with syndromes from `lo` to `hi`.  Together `A` parts are lost with each answer, `B` is the same with the shares of all places of the group, and `N` is the number of all parts. -/
structure Part (t : Table) (n D : ℕ) (p : Pairs) (cap lo hi : ℕ) (gs : List (List (List ℕ))) (A B N : ℕ) : Prop where
  le : lo ≤ hi
  groups : ∀ g ∈ gs, Group t n D g ∧ lo ≤ syndromeOf t D g ∧ syndromeOf t D g < hi
  apart : gs.Pairwise fun g g' => syndromeOf t D g < syndromeOf t D g'
  near : ∀ g ∈ gs, nearOf g ≤ cap
  cover : ∀ g ∈ gs, ∀ e ∈ g.flatten, covered p e = true
  lost : (gs.map lostOf).sum = A
  lostNear : (gs.map fun g => lostOf g * nearOf g).sum = B
  all : (gs.map allParts).sum = N

/-- The checks for one part. -/
noncomputable def partOk (t : Table) (n D : ℕ) (p : Pairs) (cap lo hi : ℕ) (gs : List (List (List ℕ))) (A B N : ℕ) : Bool :=
  Bool.and (waysOk t n D hi gs lo) (Bool.and (allOf (fun g => Nat.ble (nearOf g) cap) gs) (Bool.and (allOf (allOf (allOf (covered p))) gs)
    (Bool.and (Nat.beq (sumOf lostOf gs) A) (Bool.and (Nat.beq (sumOf (fun g => Nat.mul (lostOf g) (nearOf g)) gs) B) (Nat.beq (sumOf allParts gs) N)))))

section
variable {t : Table} {n D : ℕ} {p : Pairs} {cap lo hi : ℕ} {gs : List (List (List ℕ))} {A B N : ℕ}

theorem partOk_right (h : partOk t n D p cap lo hi gs A B N = true) : Part t n D p cap lo hi gs A B N := by
  simp only [partOk, Bool.and_eq_true, Nat.beq_eq, sumOf_eq] at h
  obtain ⟨h1, h2, h3, h4, h5, h6⟩ := h
  obtain ⟨a, b, c⟩ := waysOk_right h1
  refine ⟨a, b, c, fun g hg => Nat.le_of_ble_eq_true (allOf_right _ h2 g hg), fun g hg e he => ?_, h4, h5, h6⟩
  obtain ⟨l, hl, he⟩ := List.mem_flatten.1 he
  exact allOf_right _ (allOf_right _ (allOf_right _ h3 g hg) l hl) e he

theorem Part.append {mid : ℕ} {gs' : List (List (List ℕ))} {A' B' N' : ℕ} (P : Part t n D p cap lo mid gs A B N) (P' : Part t n D p cap mid hi gs' A' B' N') :
    Part t n D p cap lo hi (gs ++ gs') (A + A') (B + B') (N + N') where
  le := P.le.trans P'.le
  groups g hg := by
    rcases List.mem_append.1 hg with h | h
    · exact ⟨(P.groups g h).1, (P.groups g h).2.1, (P.groups g h).2.2.trans_le P'.le⟩
    · exact ⟨(P'.groups g h).1, P.le.trans (P'.groups g h).2.1, (P'.groups g h).2.2⟩
  apart := List.pairwise_append.2 ⟨P.apart, P'.apart, fun g hg g' hg' => (P.groups g hg).2.2.trans_le (P'.groups g' hg').2.1⟩
  near g hg := (List.mem_append.1 hg).elim (P.near g) (P'.near g)
  cover g hg := (List.mem_append.1 hg).elim (P.cover g) (P'.cover g)
  lost := by rw [List.map_append, List.sum_append, P.lost, P'.lost]
  lostNear := by rw [List.map_append, List.sum_append, P.lostNear, P'.lostNear]
  all := by rw [List.map_append, List.sum_append, P.all, P'.all]

/-- No groups at all. -/
theorem Part.start : Part t n D p cap hi hi [] 0 0 0 := ⟨le_rfl, by simp, List.Pairwise.nil, by simp, by simp, rfl, rfl, rfl⟩

theorem Part.cast {gs' : List (List (List ℕ))} {hi' A' B' N' : ℕ} (P : Part t n D p cap lo hi gs A B N) (h : hi = hi') (g : gs = gs') (a : A = A') (b : B = B') (c : N = N') :
    Part t n D p cap lo hi' gs' A' B' N' := by subst h g a b c; exact P

theorem flips_mod (x y : ℕ) : (x ^^^ y) % 2 ^ D = x % 2 ^ D ^^^ y % 2 ^ D := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [Nat.testBit_xor, Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow, Nat.testBit_xor]
  by_cases h : i < D <;> simp [h]

theorem flips_div (x y : ℕ) : (x ^^^ y) / 2 ^ D = x / 2 ^ D ^^^ y / 2 ^ D := by
  simp only [← Nat.shiftRight_eq_div_pow, Nat.shiftRight_xor_distrib]

variable (P : Part t n D p cap 0 hi gs A B N)
include P

theorem Part.way {e : ℕ} (he : e ∈ gs.flatten.flatten) : Way t n e := by
  rw [List.flatten_flatten] at he
  obtain ⟨l, hl, he⟩ := List.mem_flatten.1 he
  obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hl
  exact (P.groups g hg).1.way he

theorem Part.once : gs.flatten.flatten.Nodup := by
  rw [List.flatten_flatten]
  refine List.nodup_flatten.2 ⟨fun l hl => ?_, List.pairwise_map.2 (P.apart.imp_of_mem fun {g g'} hg hg' less => ?_)⟩
  · obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hl; exact (P.groups g hg).1.once
  · exact fun e he he' => less.ne (((P.groups g hg).1.syndrome he).symm.trans ((P.groups g' hg').1.syndrome he'))

/-- **The lower end**, as a sum over all errors: with every table of answers so much is lost.  `bad x c`: the errors flip `x` together, and the answer `c` is about other observables. -/
theorem lower_sum (small : n ≤ 4096) {most two : ℕ} (sum : (gs.flatten.flatten.map tallySum).sum < 2 ^ 40) (under : lanesUnder (gs.flatten.flatten.map tallyOf).sum most 256 = true) (pairs : p.sum ≤ two)
    {r : Fin n → ℝ} {u U : ℝ} (s : Shares r (fun i => shareAt t i) u U) (few : cap * U ≤ 1) {C : Type*} (answer : ℕ → C) {bad : ℕ → C → Prop}
    (twin : ∀ x y c, x / 2 ^ D ≠ y / 2 ^ D → bad x c ∨ bad y c) :
    (A : ℝ) * u ^ 3 - (B : ℝ) * u ^ 3 * U - 1 / 2 * ((two : ℝ) * U ^ 4 + ((3 * most * N : ℕ) : ℝ) * U ^ 5 + (N : ℝ) ^ 2 * U ^ 6) ≤
      ∑ T, open Classical in if bad (flipsIn t n T) (answer (flipsIn t n T % 2 ^ D)) then chance r univ T else 0 := by
  classical
  set L := gs.flatten.flatten with hL
  set Y : Fin gs.length → Finset (Finset (Fin n)) := fun k => setsOf n gs[k].flatten with hY
  have G : ∀ k : Fin gs.length, Group t n D gs[k] := fun k => (P.groups _ (List.getElem_mem _)).1
  have U0 : 0 ≤ U := s.pos.trans s.more
  have size : ∀ k, ∀ h ∈ Y k, #h = 3 := fun k h hh => by obtain ⟨e, he, rfl⟩ := mem_setsOf.1 hh; exact ((G k).way he).card
  have whole : univ.biUnion Y = setsOf n L := by
    ext h
    simp only [mem_biUnion, mem_univ, true_and, hY, mem_setsOf, hL]
    constructor
    · rintro ⟨k, e, he, rfl⟩
      exact ⟨e, by rw [List.flatten_flatten]; exact List.mem_flatten.2 ⟨_, List.mem_map.2 ⟨_, List.getElem_mem k.2, rfl⟩, he⟩, rfl⟩
    · rintro ⟨e, he, rfl⟩
      rw [List.flatten_flatten] at he
      obtain ⟨l, hl, he⟩ := List.mem_flatten.1 he
      obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hl
      obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.1 hg
      exact ⟨⟨i, hi⟩, e, he, rfl⟩
  have syn : ∀ k, ∀ h ∈ Y k, flipsIn t n h % 2 ^ D = syndromeOf t D gs[k] := fun k h hh => by
    obtain ⟨e, he, rfl⟩ := mem_setsOf.1 hh; rw [((G k).way he).flips, (G k).syndrome he]
  have apart : ∀ k k', k ≠ k' → Disjoint (Y k) (Y k') := fun k k' ne => disjoint_left.2 fun h a b => by
    have e := (syn k h a).symm.trans (syn k' h b)
    have less := List.pairwise_iff_getElem.1 P.apart
    rcases lt_or_gt_of_ne (fun e => ne (Fin.ext e) : k.1 ≠ k'.1) with l | l
    · exact (less k.1 k'.1 k.2 k'.2 l).ne e
    · exact (less k'.1 k.1 k'.2 k.2 l).ne e.symm
  have outside : ∀ k, ∀ F ⊆ ((Y k).biUnion id)ᶜ, ∀ h ∈ Y k, flipsIn t n (h ∪ F) = flipsIn t n h ^^^ flipsIn t n F := fun k F hF h hh =>
    flipsIn_union (disjoint_left.2 fun i hi hi' => mem_compl.1 (hF hi') (mem_biUnion.2 ⟨h, hh, hi⟩))
  have parts : ∑ h ∈ setsOf n L, ∏ i ∈ h, shareAt t i = N := by
    rw [sum_sets (fun e he => P.way he) P.once fun h => ∏ i ∈ h, shareAt t i, ← P.all, List.flatten_flatten, List.map_flatten, List.sum_flatten, List.map_map, List.map_map]
    refine congrArg List.sum (List.map_congr_left fun g hg => ?_)
    rw [allParts_eq]
    exact congrArg List.sum (List.map_congr_left fun e he => ((P.groups g hg).1.way he).parts)
  have shared : ∑ h ∈ setsOf n L, ∑ h' ∈ setsOf n L with #(h ∩ h') = 2, ∏ i ∈ h ∪ h', shareAt t i ≤ two := by
    refine (pairs_most small (fun e he => P.way he) fun e he => ?_).trans pairs
    rw [List.flatten_flatten] at he
    obtain ⟨l, hl, he⟩ := List.mem_flatten.1 he
    obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hl
    exact P.cover g hg e he
  have a1 : ∑ k : Fin gs.length, lostOf gs[k] = A := (Fin.sum_univ_fun_getElem gs lostOf).trans P.lost
  have a2 : ∑ k : Fin gs.length, lostOf gs[k] * nearOf gs[k] = B := (Fin.sum_univ_fun_getElem gs fun g => lostOf g * nearOf g).trans P.lostNear
  have main := Layers.Far.groups_least s size apart (near := fun k => nearOf gs[k]) (A := fun k => lostOf gs[k]) (fun k => (G k).near)
    (fun k => (mul_le_mul_of_nonneg_right (by exact_mod_cast P.near _ (List.getElem_mem _)) U0).trans few)
    (class_ := fun T => flipsIn t n T / 2 ^ D) (fun k => (G k).lost_all) (fun k h' _ => (G k).lost _) (seen := fun T => flipsIn t n T % 2 ^ D) answer
    (bad := fun T c => bad (flipsIn t n T) c) (fun T T' c ne => twin _ _ c ne)
    (fun k F hF h hh h' hh' => by simp only; rw [outside k F hF h hh, outside k F hF h' hh', flips_mod, flips_mod, syn k h hh, syn k h' hh'])
    (fun k F hF h hh h' hh' ne e => ne (by
      simp only at e ⊢
      rw [outside k F hF h hh, outside k F hF h' hh', flips_div, flips_div] at e
      have := congrArg (· ^^^ flipsIn t n F / 2 ^ D) e
      simpa only [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] using this))
    (two := two) (one := 3 * most * N) (all := N) (by rw [whole]; exact shared)
    (by rw [whole, ← parts]; exact Layers.Far.share_one (fun h hh => by obtain ⟨e, he, rfl⟩ := mem_setsOf.1 hh; exact (P.way he).card) (fun i : Fin n => shareAt t i) (one_most (fun e he => P.way he) P.once sum under)) (by rw [whole, parts])
  rw [a1, a2] at main
  exact main
end
end LogicalQ.Ways
