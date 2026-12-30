import LogicalQ.FarCount
import LogicalQ.RoundPlaces
/-!
# The groups of one round are groups of all rounds

The kernel looks at the sets of one round (`Round`): three errors each, in a group the same checks and different logical operators, and no two groups with the same checks.  Then
the groups `{h ∪ F : h ∈ Y}` of `R` rounds have the same checks and different logical operators, too, for every set `F` of errors and flipped results outside of the places of `Y`
(`Round.alike`), and `Round.lower` is their sum.
-/
namespace LogicalQ.Layers.Far
open Finset
variable {n m K R : ℕ} {col : ℕ → ℕ}

/-- The places of the errors, without the results. -/
def errorAt (n m R : ℕ) : Fin R × Fin n ↪ Fin (R * (n + m)) := ⟨fun x => place n m R (x.1, .inl x.2), fun a b h => by
  have := (place n m R).injective h
  simp only [Prod.mk.injEq, Sum.inl.injEq] at this
  exact Prod.ext this.1 this.2⟩

/-- A set as a row of bits. -/
def ofSet {N : ℕ} (T : Finset (Fin N)) : Bits N := fun j => if j ∈ T then 1 else 0

theorem ofSet_union {N : ℕ} {A B : Finset (Fin N)} (h : Disjoint A B) : ofSet (A ∪ B) = ofSet A + ofSet B := by
  funext j
  have : j ∈ A → j ∉ B := fun x => disjoint_left.1 h x
  by_cases a : j ∈ A <;> by_cases b : j ∈ B <;> simp_all [ofSet]

theorem act_ofSet {k : ℕ} (M : Fin n → Bits k) (T : Finset (Fin n)) (i : Fin k) : act M (ofSet T) i = ∑ q ∈ T, M q i := by
  show ∑ q, ofSet T q * M q i = _
  simp [ofSet, ite_mul, sum_ite_mem]

theorem split_inRound (t : Fin R) (h : Finset (Fin n)) : split (ofSet (inRound (errorAt n m R) t h)) = (fun t' => if t' = t then ofSet h else 0, 0) := by
  refine Prod.ext (funext fun t' => funext fun q => ?_) (funext fun t' => funext fun i => ?_)
  · show (if errorAt n m R (t', q) ∈ inRound (errorAt n m R) t h then (1 : ZMod 2) else 0) = _
    simp only [mem_inRound]
    by_cases a : t' = t <;> simp [a, ofSet]
  · show (if place n m R (t', .inr i) ∈ inRound (errorAt n m R) t h then (1 : ZMod 2) else 0) = 0
    refine if_neg fun no => ?_
    obtain ⟨q, _, e⟩ := mem_map.1 no
    have := (place n m R).injective e
    simp at this

/-- What the errors `h` of round `t` flip is known from one round. -/
theorem inRound_checks (low : ∀ q < n, col q < 2 ^ (K + m)) (t : Fin R) {h h' : Finset (Fin n)} (e : act (lights K m col) (ofSet h) = act (lights K m col) (ofSet h')) :
    allChecks (R * (n + m)) m R (flipped n m K R col) (ofSet (inRound (errorAt n m R) t h)) = allChecks (R * (n + m)) m R (flipped n m K R col) (ofSet (inRound (errorAt n m R) t h')) := by
  funext j
  have pos : 0 < m := Nat.pos_of_ne_zero fun h => by have := j.isLt; simp [h] at this
  have ej : j = ⟨j.val / m * m + (⟨j.val % m, Nat.mod_lt _ pos⟩ : Fin m).val, by rw [Nat.div_add_mod']; exact j.isLt⟩ := Fin.ext (Nat.div_add_mod' _ _).symm
  have le : j.val / m ≤ R := Nat.lt_succ_iff.1 (Nat.div_lt_of_lt_mul (lt_of_lt_of_eq j.isLt (mul_comm _ _)))
  have key : ∀ s, act (lights K m col) (at_ (fun t' : Fin R => if t' = t then ofSet h else 0) s) = act (lights K m col) (at_ (fun t' : Fin R => if t' = t then ofSet h' else 0) s) := fun s => by
    rw [at_, at_]
    split
    · split
      · exact e
      · rfl
    · rfl
  rw [ej, all_checks low _ le, all_checks low _ le, split_inRound, split_inRound]
  cases j.val / m <;> simp only [changed, key]

theorem inRound_logical (low : ∀ q < n, col q < 2 ^ (K + m)) (t : Fin R) (h : Finset (Fin n)) :
    allLogical (R * (n + m)) m K R (flipped n m K R col) (ofSet (inRound (errorAt n m R) t h)) = act (changes K col) (ofSet h) := by
  rw [all_logical low, split_inRound]
  simp

/-! ## What the kernel looks at -/

/-- The three errors of a number. -/
def parts (h : ℕ) : ℕ × ℕ × ℕ := let c := h.log2; let r := h - 2 ^ c; let b := r.log2; ((r - 2 ^ b).log2, b, c)
/-- What they flip. -/
def flip (col : ℕ → ℕ) (h : ℕ) : ℕ := let t := parts h; (col t.1 ^^^ col t.2.1) ^^^ col t.2.2
/-- Three errors, and not more. -/
def three (n h : ℕ) : Bool := let t := parts h; decide (t.1 < t.2.1) && (decide (t.2.1 < t.2.2) && (decide (t.2.2 < n) && Nat.beq ((2 ^ t.1 ||| 2 ^ t.2.1) ||| 2 ^ t.2.2) h))

theorem three_set {h : ℕ} (ok : three n h = true) : ∃ a b c : Fin n, a ≠ b ∧ a ≠ c ∧ b ≠ c ∧ setOf n h = {a, b, c} ∧ flip col h = (col a ^^^ col b) ^^^ col c := by
  simp only [three, Bool.and_eq_true, decide_eq_true_eq, Nat.beq_eq] at ok
  obtain ⟨h1, h2, h3, h4⟩ := ok
  refine ⟨⟨(parts h).1, by omega⟩, ⟨(parts h).2.1, by omega⟩, ⟨(parts h).2.2, h3⟩, fun e => ?_, fun e => ?_, fun e => ?_, ?_, rfl⟩
  · have := congrArg Fin.val e; dsimp only at this; omega
  · have := congrArg Fin.val e; dsimp only at this; omega
  · have := congrArg Fin.val e; dsimp only at this; omega
  · ext q
    have e : h.testBit q = ((decide ((parts h).1 = q.val) || decide ((parts h).2.1 = q.val)) || decide ((parts h).2.2 = q.val)) := by
      conv_lhs => rw [← h4]
      rw [Nat.testBit_or, Nat.testBit_or, Nat.testBit_two_pow, Nat.testBit_two_pow, Nat.testBit_two_pow]
    rw [mem_setOf, e]
    simp only [Bool.or_eq_true, decide_eq_true_eq, mem_insert, mem_singleton, Fin.ext_iff]
    omega

theorem three_low {h : ℕ} (ok : three n h = true) : h < 2 ^ n := by
  simp only [three, Bool.and_eq_true, decide_eq_true_eq, Nat.beq_eq] at ok
  obtain ⟨h1, h2, h3, h4⟩ := ok
  have up : ∀ {a}, a < n → 2 ^ a < 2 ^ n := fun h => Nat.pow_lt_pow_right (by omega) h
  have := Nat.or_lt_two_pow (Nat.or_lt_two_pow (up (by omega : (parts h).1 < n)) (up (by omega : (parts h).2.1 < n))) (up h3)
  rwa [h4] at this

theorem three_right {h : ℕ} (ok : three n h = true) : Three n h := by
  obtain ⟨a, b, c, h1, h2, h3, e, -⟩ := three_set (col := fun _ => 0) ok
  exact ⟨three_low ok, by rw [e]; exact card_eq_three.2 ⟨a, b, c, h1, h2, h3, rfl⟩⟩

theorem bit3 (a b c : Bool) : (if a = true then 1 else 0 : ZMod 2) + ((if b = true then 1 else 0) + if c = true then 1 else 0) = if ((a ^^ b) ^^ c) = true then 1 else 0 := by
  revert a b c; decide

theorem flip_checks {h : ℕ} (ok : three n h = true) (i : Fin m) : act (lights K m col) (ofSet (setOf n h)) i = if (flip col h).testBit (K + i) then 1 else 0 := by
  obtain ⟨a, b, c, h1, h2, h3, e, f⟩ := three_set (col := col) ok
  rw [act_ofSet, e, f, sum_insert (by simp [h1, h2]), sum_insert (by simp [h3]), sum_singleton, Nat.testBit_xor, Nat.testBit_xor]
  exact bit3 _ _ _
theorem flip_logical {h : ℕ} (ok : three n h = true) (j : Fin K) : act (changes K col) (ofSet (setOf n h)) j = if (flip col h).testBit j then 1 else 0 := by
  obtain ⟨a, b, c, h1, h2, h3, e, f⟩ := three_set (col := col) ok
  rw [act_ofSet, e, f, sum_insert (by simp [h1, h2]), sum_insert (by simp [h3]), sum_singleton, Nat.testBit_xor, Nat.testBit_xor]
  exact bit3 _ _ _

/-- The checks of a group. -/
def seen (K : ℕ) (col : ℕ → ℕ) (g : List ℕ) : ℕ := flip col (g.headD 0) >>> K
/-- One group: three errors in each set, the same checks, and different logical operators. -/
def goodGroup (n K : ℕ) (col : ℕ → ℕ) (g : List ℕ) : Bool :=
  let s := seen K col g
  g.all fun h => three n h && (Nat.beq (flip col h >>> K) s && g.all fun h' => Nat.beq h h' || !Nat.beq (flip col h % 2 ^ K) (flip col h' % 2 ^ K))
/-- Each number is larger than the one before. -/
def rising : List ℕ → Bool
  | [] => true
  | a :: l => match l with
    | [] => true
    | b :: _ => decide (a < b) && rising l

theorem rising_right : ∀ {l : List ℕ}, rising l = true → l.Pairwise (· < ·)
  | [], _ => .nil
  | [a], _ => List.pairwise_singleton _ _
  | a :: b :: l, h => by
    rw [rising, Bool.and_eq_true, decide_eq_true_eq] at h
    have r := rising_right h.2
    refine List.pairwise_cons.2 ⟨fun c hc => ?_, r⟩
    rcases List.mem_cons.1 hc with rfl | hc
    · exact h.1
    · exact h.1.trans (List.rel_of_pairwise_cons r hc)

/-- What is known about the groups of one round. -/
structure Round (n m K : ℕ) (col : ℕ → ℕ) (gs : List (List ℕ)) : Prop where
  threes : ∀ g ∈ gs, ∀ h ∈ g, Three n h
  once : ∀ g ∈ gs, g.Nodup
  apart : ∀ i i' : Fin gs.length, ∀ h ∈ gs[i], h ∈ gs[i'] → i = i'
  checks : ∀ g ∈ gs, ∀ h ∈ g, ∀ h' ∈ g, act (lights K m col) (ofSet (setOf n h)) = act (lights K m col) (ofSet (setOf n h'))
  logical : ∀ g ∈ gs, ∀ h ∈ g, ∀ h' ∈ g, h ≠ h' → act (changes K col) (ofSet (setOf n h)) ≠ act (changes K col) (ofSet (setOf n h'))

theorem Round.of {gs : List (List ℕ)} (good : gs.all (goodGroup n K col) = true) (once : gs.all rising = true) (apart : rising (gs.map (seen K col)) = true) : Round n m K col gs := by
  have g1 : ∀ g ∈ gs, ∀ h ∈ g, three n h = true ∧ flip col h >>> K = seen K col g ∧ ∀ h' ∈ g, h = h' ∨ flip col h % 2 ^ K ≠ flip col h' % 2 ^ K := fun g hg h hh => by
    have := List.all_eq_true.1 (List.all_eq_true.1 good g hg) h hh
    simp only [Bool.and_eq_true, Nat.beq_eq, List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true'] at this
    exact ⟨this.1, this.2.1, fun h' hh' => (this.2.2 h' hh').imp id fun ne e => by rw [e, Nat.beq_refl] at ne; cases ne⟩
  refine ⟨fun g hg h hh => three_right (g1 g hg h hh).1, fun g hg => (rising_right (List.all_eq_true.1 once g hg)).imp fun h => h.ne, fun i i' h hi hi' => ?_, fun g hg h hh h' hh' => ?_, fun g hg h hh h' hh' ne e => ?_⟩
  · have e : seen K col gs[i] = seen K col gs[i'] := (g1 _ (List.getElem_mem _) h hi).2.1.symm.trans (g1 _ (List.getElem_mem _) h hi').2.1
    have r := List.pairwise_iff_getElem.1 (rising_right apart)
    refine Fin.ext (le_antisymm (Nat.le_of_not_lt fun lt => ?_) (Nat.le_of_not_lt fun lt => ?_))
    · have := r i' i (by simp) (by simp) lt
      rw [List.getElem_map, List.getElem_map] at this
      exact this.ne e.symm
    · have := r i i' (by simp) (by simp) lt
      rw [List.getElem_map, List.getElem_map] at this
      exact this.ne e
  · funext i
    have a := g1 g hg h hh; have b := g1 g hg h' hh'
    rw [flip_checks a.1, flip_checks b.1, ← Nat.testBit_shiftRight, ← Nat.testBit_shiftRight, a.2.1, b.2.1]
  · have a := g1 g hg h hh; have b := g1 g hg h' hh'
    refine (a.2.2 h' hh').elim ne fun no => no (Nat.eq_of_testBit_eq fun j => ?_)
    rw [Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow]
    by_cases hj : j < K
    · have := congrFun e ⟨j, hj⟩
      rw [flip_logical a.1, flip_logical b.1] at this
      dsimp only at this
      cases x : (flip col h).testBit j <;> cases y : (flip col h').testBit j <;> simp [x, y] at this ⊢
    · rw [decide_eq_false hj, Bool.false_and, Bool.false_and]

/-! ## All rounds -/
section
variable {gs : List (List ℕ)}

theorem Round.size (r : Round n m K col gs) (k : Fin R × Fin gs.length) : ∀ a ∈ groups (errorAt n m R) gs k, #a = 3 := fun a ha => by
  obtain ⟨h, hh, rfl⟩ := mem_groups.1 ha
  rw [inRound, card_map]
  exact (r.threes _ (List.getElem_mem _) h hh).card

theorem Round.many (r : Round n m K col gs) (k : Fin R × Fin gs.length) : #(groups (errorAt n m R) gs k) = gs[k.2].length := by
  have mem : gs[k.2] ∈ gs := List.getElem_mem _
  rw [groups, card_image_of_injective _ (inRound_inj _), card_image_of_injOn, List.toFinset_card_of_nodup (r.once _ mem)]
  intro h hh h' hh' e
  exact same_set (r.threes _ mem h (List.mem_toFinset.1 hh)).low (r.threes _ mem h' (List.mem_toFinset.1 hh')).low e

/-- **With the same errors far away, the sets of a group have the same checks and different logical operators.** -/
theorem Round.alike (r : Round n m K col gs) (low : ∀ q < n, col q < 2 ^ (K + m)) {k : Fin R × Fin gs.length} {F : Finset (Fin (R * (n + m)))}
    (good : Good (groups (errorAt n m R) gs) k F) {a b : Finset (Fin (R * (n + m)))} (ha : a ∈ groups (errorAt n m R) gs k) (hb : b ∈ groups (errorAt n m R) gs k) :
    allChecks (R * (n + m)) m R (flipped n m K R col) (ofSet (a ∪ F)) = allChecks (R * (n + m)) m R (flipped n m K R col) (ofSet (b ∪ F)) ∧
      (a ≠ b → allLogical (R * (n + m)) m K R (flipped n m K R col) (ofSet (a ∪ F)) ≠ allLogical (R * (n + m)) m K R (flipped n m K R col) (ofSet (b ∪ F))) := by
  rw [ofSet_union (apart_of ha good.apart), ofSet_union (apart_of hb good.apart), map_add, map_add, map_add, map_add]
  have mem : gs[k.2] ∈ gs := List.getElem_mem _
  obtain ⟨h, hh, rfl⟩ := mem_groups.1 ha
  obtain ⟨h', hh', rfl⟩ := mem_groups.1 hb
  refine ⟨congrArg (· + _) (inRound_checks low k.1 (r.checks _ mem h hh h' hh')), fun ne e => ?_⟩
  have e := add_right_cancel e
  rw [inRound_logical low, inRound_logical low] at e
  exact r.logical _ mem h hh h' hh' (fun i => ne (by rw [i])) e

/-- The part of one group in the sum: `A`, `B` and `C` sets of other groups have one, two and three errors outside of its places. -/
noncomputable def share (R H : ℕ) (p : ℝ) (x : ℕ × ℕ × ℕ × ℕ) : ℝ :=
  ((x.1 - 1 : ℕ) : ℝ) * (p ^ 3 * (1 - p) ^ (3 * x.1 - 3) * (1 - (x.2.1 * p + x.2.2.1 * p ^ 2 + (x.2.2.2 + (R - 1 : ℕ) * H) * p ^ 3)))

/-- One group after the other, with the numbers of its kind. -/
noncomputable def scans (kind : ℕ → ℕ × ℕ × ℕ × ℕ) (H : List ℕ) (gs : List (List ℕ)) (ks : List ℕ) : Bool :=
  (gs.zip ks).all fun x => Nat.beq x.1.length (kind x.2).1 && forceB (whole x.1) fun W => scan x.1 W (kind x.2).2.1 (kind x.2).2.2.1 (kind x.2).2.2.2 H 0 0 0

theorem scans_append {kind : ℕ → ℕ × ℕ × ℕ × ℕ} {H : List ℕ} {gs gs' : List (List ℕ)} {ks ks' : List ℕ} (len : gs.length = ks.length)
    (h : scans kind H gs ks = true) (h' : scans kind H gs' ks' = true) : scans kind H (gs ++ gs') (ks ++ ks') = true := by
  rw [scans, List.zip_append len, List.all_append, Bool.and_eq_true]; exact ⟨h, h'⟩

open Classical in
/-- **The lower end.**  On the right are all groups of `R` rounds with errors far away, each with the probability of one of its sets and as often as it has sets, but one. -/
theorem Round.lower (r : Round n m K col gs) {s : Fin (R * (n + m)) → ℝ} {p : ℝ} (s0 : ∀ i, 0 ≤ s i) (s1 : ∀ i, s i ≤ 1) (h0 : 0 ≤ p) (h1 : p ≤ 1)
    (rate : ∀ k, ∀ i ∈ places (groups (errorAt n m R) gs) k, s i = p) {kind : ℕ → ℕ × ℕ × ℕ × ℕ} {ks : List ℕ} (len : gs.length = ks.length)
    (look : scans kind gs.flatten gs ks = true) :
    R * (ks.map fun k => share R gs.flatten.length p (kind k)).sum ≤
      ∑ k, ∑ F ∈ univ.filter (Good (groups (errorAt n m R) gs) k),
        ((#(groups (errorAt n m R) gs k) - 1 : ℕ) : ℝ) * (p ^ 3 * (1 - p) ^ (#(places (groups (errorAt n m R) gs) k) - 3) * chance s (places (groups (errorAt n m R) gs) k)ᶜ F) := by
  have q : 0 ≤ 1 - p := by linarith
  have q1 : 1 - p ≤ 1 := by linarith
  have e : (R : ℝ) * (ks.map fun k => share R gs.flatten.length p (kind k)).sum = ∑ k : Fin R × Fin gs.length, share R gs.flatten.length p (kind (ks[k.2.val]'(len ▸ k.2.isLt))) := by
    rw [Fintype.sum_prod_type]
    show _ = ∑ _ : Fin R, ∑ i : Fin gs.length, share R gs.flatten.length p (kind (ks[i.val]'(len ▸ i.isLt)))
    rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, ← Fin.sum_univ_getElem (ks.map _)]
    congr 1
    exact Fintype.sum_equiv (finCongr (by rw [List.length_map, len])) _ _ fun i => by simp
  rw [e]
  refine sum_le_sum fun k _ => ?_
  obtain ⟨t, i⟩ := k
  have hi : i.val < ks.length := len ▸ i.isLt
  have mem : (gs[i], ks[i.val]) ∈ gs.zip ks := by
    have hz : i.val < (gs.zip ks).length := by rw [List.length_zip]; omega
    have := List.getElem_mem hz
    rwa [List.getElem_zip] at this
  have := List.all_eq_true.1 look _ mem
  rw [Bool.and_eq_true, Nat.beq_eq, forceB_eq] at this
  obtain ⟨l1, l2⟩ := this
  dsimp only at l1 l2 ⊢
  rw [← mul_sum, ← mul_sum, r.many, share, ← l1]
  refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)
  -- there are at most three places for each set
  have few : #(places (groups (errorAt n m R) gs) (t, i)) ≤ 3 * gs[i].length := by
    refine (card_biUnion_le).trans ((sum_le_card_nsmul _ _ 3 fun a ha => (r.size (t, i) a ha).le).trans ?_)
    rw [r.many, smul_eq_mul, mul_comm]
  have far : 1 - ((kind ks[i.val]).2.1 * p + (kind ks[i.val]).2.2.1 * p ^ 2 + ((kind ks[i.val]).2.2.2 + (R - 1 : ℕ) * gs.flatten.length) * p ^ 3) ≤
      ∑ F ∈ univ.filter (Good (groups (errorAt n m R) gs) (t, i)), chance s (places (groups (errorAt n m R) gs) (t, i))ᶜ F := by
    refine le_trans (sub_le_sub_left ?_ 1) (good_sum s0 s1 rate (Y := groups (errorAt n m R) gs) (t, i))
    convert rounds_sum (e := errorAt n m R) h0 h1 r.threes r.apart t i l2
  have pos : 0 ≤ ∑ F ∈ univ.filter (Good (groups (errorAt n m R) gs) (t, i)), chance s (places (groups (errorAt n m R) gs) (t, i))ᶜ F := sum_nonneg fun F _ => chance_nonneg s0 s1 _ _
  refine (mul_le_mul_of_nonneg_left far (by positivity)).trans (mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left ?_ (by positivity)) pos)
  exact pow_le_pow_of_le_one q q1 (by omega)
end
end LogicalQ.Layers.Far
