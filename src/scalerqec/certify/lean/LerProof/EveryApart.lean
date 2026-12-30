import LerProof.Prob
/-!
# Sets of errors with a quiet neighbourhood

A set `T` of errors decides what happens, if nothing happens on the other places near it (`K`), and if none of certain ways `G` through the rest is there.
Errors are independent, so this has at least the probability

    Π { p i | i ∈ T } · Π { 1 - p i | i ∈ K } · (1 - Σ { Π p i | G })                (`alone_le`)

and if two different sets are never like this at the same time, the probabilities of all these sets add up (`alone_sum`).
-/
namespace LerProof
open DecoderProof

/-- How likely it is that nothing happens on the places of a list. -/
def calmly (p : Nat → Rat) (K : List Nat) : Rat := K.foldr (fun i c => (1 - p i) * c) 1

theorem calmly_nonneg {p : Nat → Rat} (h : ∀ i, p i ≤ 1) (K : List Nat) : 0 ≤ calmly p K := by
  induction K with
  | nil => exact (by decide : (0 : Rat) ≤ 1)
  | cons i K ih => exact Rat.mul_nonneg (by have := h i; grind) ih

theorem Law.getD_le_one {ps : List Rat} (h : Law ps) (i : Nat) : ps.getD i 0 ≤ 1 := by
  by_cases hi : i < ps.length
  · rw [← List.getElem_eq_getD (h := hi)]; exact (h _ (List.getElem_mem hi)).2
  · simp [List.getD_eq_getElem?_getD, List.getElem?_eq_none (Nat.le_of_not_lt hi)]; decide

/-- All errors of `F` and none of `K`. -/
theorem Pr_off (ps : List Rat) {K : List Nat} : ∀ {F : List Nat}, (F ++ K).Nodup →
    Pr ps (fun e => (∀ i ∈ F, e i = true) ∧ ∀ i ∈ K, e i = false) = wgt (fun i => ps.getD i 0) F * calmly (fun i => ps.getD i 0) K := by
  induction K with
  | nil =>
    intro F h
    rw [List.append_nil] at h
    show _ = _ * (1 : Rat)
    rw [Rat.mul_one, ← Pr_all ps h]
    exact congrArg (Ex ps) (funext fun e => congrArg ind (propext ⟨And.left, fun h => ⟨h, nofun⟩⟩))
  | cons i K ih =>
    intro F h
    have more : (i :: F ++ K).Nodup := (List.perm_middle.nodup_iff).1 h
    have less : (F ++ K).Nodup := (List.nodup_cons.1 more).2
    have a := ih less
    have b := ih more
    have split : (fun e : Choice => ind ((∀ j ∈ F, e j = true) ∧ ∀ j ∈ i :: K, e j = false)) = fun e =>
        ind ((∀ j ∈ F, e j = true) ∧ ∀ j ∈ K, e j = false) + -1 * ind ((∀ j ∈ i :: F, e j = true) ∧ ∀ j ∈ K, e j = false) := by
      funext e
      by_cases on : e i = true
      · rw [ind_false (A := _ ∧ ∀ j ∈ i :: K, e j = false) (fun h => Bool.false_ne_true ((h.2 i List.mem_cons_self).symm.trans on)),
          show ((∀ j ∈ i :: F, e j = true) ∧ ∀ j ∈ K, e j = false) = ((∀ j ∈ F, e j = true) ∧ ∀ j ∈ K, e j = false) from
            propext (and_congr_left' (by rw [List.forall_mem_cons]; exact and_iff_right on))]
        grind
      · rw [ind_false (A := (∀ j ∈ i :: F, e j = true) ∧ _) fun h => on (h.1 i List.mem_cons_self),
          show ((∀ j ∈ F, e j = true) ∧ ∀ j ∈ i :: K, e j = false) = ((∀ j ∈ F, e j = true) ∧ ∀ j ∈ K, e j = false) from
            propext (and_congr_right' (by rw [List.forall_mem_cons]; exact and_iff_right (Bool.eq_false_iff.2 on)))]
        grind
    unfold Pr at a b ⊢
    rw [split, Ex_add, Ex_mul, a, b]
    simp only [wgt, calmly, List.foldr_cons]
    grind

/-- The errors of `T`, nothing on `K`, and none of the ways `𝓑` through the rest. -/
def Alone (T K : List Nat) (𝓑 : List (List Nat)) (e : Choice) : Prop :=
  ((∀ i ∈ T, e i = true) ∧ ∀ i ∈ K, e i = false) ∧ ∀ G ∈ 𝓑, G.Nodup → (∀ i ∈ G, i ∉ T ∧ i ∉ K) → ¬ ∀ i ∈ G, e i = true

theorem alone_le {ps : List Rat} (law : Law ps) {T K : List Nat} (h : (T ++ K).Nodup) {q : Nat → Rat} (hq : ∀ i, ps.getD i 0 ≤ q i) (𝓑 : List (List Nat)) :
    wgt (fun i => ps.getD i 0) T * calmly (fun i => ps.getD i 0) K * (1 - rsum 𝓑 (wgt q)) ≤ Pr ps (Alone T K 𝓑) := by
  have c₀ := calmly_nonneg law.getD_le_one K
  have w₀ := wgt_nonneg law.getD_nonneg T
  -- one of the ways, together with `T` and nothing on `K`
  have one : ∀ G : List Nat, Pr ps (fun e => ((∀ i ∈ T, e i = true) ∧ ∀ i ∈ K, e i = false) ∧ G.Nodup ∧ (∀ i ∈ G, i ∉ T ∧ i ∉ K) ∧ ∀ i ∈ G, e i = true) ≤
      wgt (fun i => ps.getD i 0) T * calmly (fun i => ps.getD i 0) K * wgt q G := by
    intro G
    by_cases fine : G.Nodup ∧ ∀ i ∈ G, i ∉ T ∧ i ∉ K
    · have : (T ++ G ++ K).Nodup := by
        obtain ⟨a, b, c⟩ := List.nodup_append.1 h
        refine List.nodup_append.2 ⟨List.nodup_append.2 ⟨a, fine.1, fun i hi j hj e => (fine.2 j hj).1 (e ▸ hi)⟩, b, fun i hi j hj e => ?_⟩
        rcases List.mem_append.1 hi with hi | hi
        · exact c i hi j hj e
        · exact (fine.2 i hi).2 (e ▸ hj)
      refine Rat.le_trans (Pr_mono law (B := fun e => (∀ i ∈ T ++ G, e i = true) ∧ ∀ i ∈ K, e i = false) fun e a => ⟨fun i hi => ?_, a.1.2⟩) ?_
      · exact (List.mem_append.1 hi).elim (a.1.1 i) (a.2.2.2 i)
      · rw [Pr_off ps this, wgt_append]
        have := Rat.mul_le_mul_of_nonneg_left (wgt_mono law.getD_nonneg hq G) (Rat.mul_nonneg w₀ c₀)
        grind
    · refine Rat.le_trans (Pr_mono law (B := fun _ => False) fun e a => fine ⟨a.2.1, a.2.2.1⟩) ?_
      have : (fun _ : Choice => ind False) = fun _ => 0 := by funext e; exact ind_false id
      simp only [Pr, this, Ex_const]
      exact Rat.mul_nonneg (Rat.mul_nonneg w₀ c₀) (wgt_nonneg (fun i => Rat.le_trans (law.getD_nonneg i) (hq i)) G)
  have all := rsum_le (l := 𝓑) fun G _ => one G
  rw [rsum_mul] at all
  have base := Pr_off ps h
  -- all of them
  have whole : Pr ps (fun e => (∀ i ∈ T, e i = true) ∧ ∀ i ∈ K, e i = false) ≤ Pr ps (Alone T K 𝓑) +
      rsum 𝓑 fun G => Pr ps fun e => ((∀ i ∈ T, e i = true) ∧ ∀ i ∈ K, e i = false) ∧ G.Nodup ∧ (∀ i ∈ G, i ∉ T ∧ i ∉ K) ∧ ∀ i ∈ G, e i = true := by
    unfold Pr
    rw [← Ex_rsum, ← Ex_add]
    refine Ex_mono law fun e => ?_
    have s₀ := rsum_nonneg (l := 𝓑) (f := fun G => ind (((∀ i ∈ T, e i = true) ∧ ∀ i ∈ K, e i = false) ∧ G.Nodup ∧ (∀ i ∈ G, i ∉ T ∧ i ∉ K) ∧ ∀ i ∈ G, e i = true))
      fun G _ => ind_nonneg _
    by_cases a : (∀ i ∈ T, e i = true) ∧ ∀ i ∈ K, e i = false
    · by_cases b : Alone T K 𝓑 e
      · rw [ind_true a, ind_true b]; grind
      · obtain ⟨G, hG, n, o, on⟩ : ∃ G ∈ 𝓑, G.Nodup ∧ (∀ i ∈ G, i ∉ T ∧ i ∉ K) ∧ ∀ i ∈ G, e i = true := by
          refine Classical.byContradiction fun none => b ⟨a, fun G hG n o on => none ⟨G, hG, n, o, on⟩⟩
        have := le_rsum (l := 𝓑) (f := fun G => ind (((∀ i ∈ T, e i = true) ∧ ∀ i ∈ K, e i = false) ∧ G.Nodup ∧ (∀ i ∈ G, i ∉ T ∧ i ∉ K) ∧ ∀ i ∈ G, e i = true))
          (fun G _ => ind_nonneg _) hG
        have here : ind (((∀ i ∈ T, e i = true) ∧ ∀ i ∈ K, e i = false) ∧ G.Nodup ∧ (∀ i ∈ G, i ∉ T ∧ i ∉ K) ∧ ∀ i ∈ G, e i = true) = 1 := ind_true ⟨a, n, o, on⟩
        simp only [here] at this
        rw [ind_true a, ind_false b]; grind
    · rw [ind_false a]; have := ind_nonneg (Alone T K 𝓑 e); grind
  rw [base] at whole
  grind

/-- **Different sets are never alone at the same time**: then their probabilities add up. -/
theorem alone_sum {ps : List Rat} (law : Law ps) {α : Type} {𝓣 : List α} (nodup : 𝓣.Nodup) {E : α → Choice → Prop} {A : Choice → Prop}
    (sure : ∀ t ∈ 𝓣, ∀ e, E t e → A e) (once : ∀ t ∈ 𝓣, ∀ t' ∈ 𝓣, ∀ e, E t e → E t' e → t = t') : rsum 𝓣 (fun t => Pr ps (E t)) ≤ Pr ps A := by
  unfold Pr
  rw [← Ex_rsum]
  refine Ex_mono law fun e => ?_
  have none : ∀ {l : List α}, (∀ t ∈ l, ¬ E t e) → rsum l (fun t => ind (E t e)) = 0 := fun h => by
    rw [rsum_congr (g := fun _ => 0) fun t ht => ind_false (h t ht), rsum_zero]
  by_cases some : ∃ t ∈ 𝓣, E t e
  · obtain ⟨t, ht, h⟩ := some
    rw [ind_true (sure t ht e h)]
    obtain ⟨s, l, rfl⟩ := List.append_of_mem ht
    have other : ∀ t' ∈ s ++ l, ¬ E t' e := fun t' ht' h' => by
      have mem : t' ∈ s ++ t :: l := by simp only [List.mem_append, List.mem_cons] at ht' ⊢; exact ht'.imp id .inr
      obtain rfl := once t ht t' mem e h h'
      exact (List.nodup_cons.1 ((List.perm_middle.nodup_iff).1 nodup)).1 ht'
    rw [rsum_append, rsum_cons, none fun t' h => other t' (List.mem_append_left _ h), none fun t' h => other t' (List.mem_append_right _ h), ind_true h]
    grind
  · rw [none fun t ht h => some ⟨t, ht, h⟩]; exact ind_nonneg _

/-- Rates up to `n x` with `n ≤ N`: each unit is worth a factor `1 - x / (1 - N x)`. -/
theorem unit_calm {x : Rat} (x₀ : 0 ≤ x) {N : Nat} (small : ((N : Rat) + 1) * x ≤ 1) (n : Nat) (hn : n ≤ N) : (1 - x / (1 - N * x)) ^ n ≤ 1 - n * x := by
  have N₀ : (0 : Rat) ≤ N := Rat.natCast_nonneg
  have Nx := Rat.mul_nonneg N₀ x₀
  by_cases z : x = 0
  · subst z
    have one : ∀ n : Nat, (1 : Rat) ^ n = 1 := fun n => by
      induction n with
      | zero => rfl
      | succ n ih => rw [Rat.pow_succ, ih, Rat.mul_one]
    rw [Rat.div_def, Rat.zero_mul, Rat.mul_zero, show (1 - 0 : Rat) = 1 by grind, one]; exact Rat.le_refl
  have pos : 0 < x := by have := Rat.lt_of_le_of_ne x₀ (Ne.symm z); exact this
  have D : 0 < 1 - N * x := by grind
  have y₀ : 0 ≤ x / (1 - N * x) := by rw [Rat.div_def]; exact Rat.mul_nonneg x₀ (Rat.le_of_lt (Rat.inv_pos.2 D))
  have y₁ : x / (1 - N * x) * (1 - N * x) = x := Rat.div_mul_cancel (Rat.ne_of_gt D)
  generalize x / (1 - N * x) = y at *
  have y₂ : y ≤ 1 := by
    refine Rat.le_of_mul_le_mul_right (c := 1 - N * x) ?_ D
    rw [y₁]; grind
  induction n with
  | zero => rw [Rat.pow_zero, show ((0 : Nat) : Rat) = 0 from rfl]; grind
  | succ n ih =>
    have := Rat.mul_le_mul_of_nonneg_right (ih (by omega)) (show 0 ≤ 1 - y by grind)
    rw [Rat.pow_succ]
    refine Rat.le_trans this ?_
    have le : (n : Rat) ≤ N := by exact_mod_cast (show n ≤ N by omega)
    have a := Rat.mul_nonneg (show 0 ≤ (N : Rat) - n by grind) (Rat.mul_nonneg y₀ x₀)
    rw [Rat.natCast_add, show ((1 : Nat) : Rat) = 1 from rfl]
    grind

/-- **Nothing happens** on places with together at most `S` units. -/
theorem calmly_units {x : Rat} (x₀ : 0 ≤ x) {N : Nat} (small : ((N : Rat) + 1) * x ≤ 1) {p : Nat → Rat} {n : Nat → Nat} (K : List Nat) (hp : ∀ i ∈ K, p i ≤ n i * x)
    (hn : ∀ i ∈ K, n i ≤ N) : (1 - x / (1 - N * x)) ^ (K.map n).sum ≤ calmly p K := by
  have b₀ : 0 ≤ 1 - x / (1 - N * x) := by
    have N₀ : (0 : Rat) ≤ N := Rat.natCast_nonneg
    have Nx := Rat.mul_nonneg N₀ x₀
    by_cases z : x = 0
    · subst z; rw [Rat.div_def, Rat.zero_mul]; grind
    have pos : 0 < x := Rat.lt_of_le_of_ne x₀ (Ne.symm z)
    have D : 0 < 1 - N * x := by grind
    have y₁ : x / (1 - N * x) * (1 - N * x) = x := Rat.div_mul_cancel (Rat.ne_of_gt D)
    have : x / (1 - N * x) ≤ 1 := by
      refine Rat.le_of_mul_le_mul_right (c := 1 - N * x) ?_ D
      rw [y₁]; grind
    grind
  induction K with
  | nil => rw [List.map_nil, List.sum_nil, Rat.pow_zero]; exact Rat.le_refl
  | cons i K ih =>
    obtain ⟨p₁, hp⟩ := List.forall_mem_cons.1 hp
    obtain ⟨n₁, hn⟩ := List.forall_mem_cons.1 hn
    have a := unit_calm x₀ small (n i) n₁
    have b := ih hp hn
    have split : ∀ (y : Rat) (m n : Nat), y ^ (m + n) = y ^ m * y ^ n := fun y m n => by
      induction n with
      | zero => rw [Nat.add_zero, Rat.pow_zero, Rat.mul_one]
      | succ n ih => rw [← Nat.add_assoc, Rat.pow_succ, Rat.pow_succ, ih, Rat.mul_assoc]
    rw [List.map_cons, List.sum_cons, split]
    have c := Rat.mul_le_mul_of_nonneg_left b (Rat.pow_nonneg (n := n i) b₀)
    have e : 0 ≤ calmly p K := Rat.le_trans (Rat.pow_nonneg b₀) b
    have f := Rat.mul_le_mul_of_nonneg_right (Rat.le_trans a (show 1 - n i * x ≤ 1 - p i by grind)) e
    exact Rat.le_trans c f

end LerProof
