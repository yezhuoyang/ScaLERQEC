import LogicalQ.FarErrors
import LogicalQ.PieceTree
/-!
# The groups of one round, for the kernel, and the same groups in every round

A group of one round is a list of numbers: bit `q` says that error `q` is in the set.  `scan` goes through the sets of all groups and counts those that can get in the way of one
group (`Near`), by how many errors they have outside of its places `W`: `A` have one, `B` have two, `C` have three.

`rounds_sum`: if the same groups are taken in each of `R` rounds, then what is taken away in `far` for a group is at most `A·p + B·p² + (C + (R − 1)·H)·p³`, where `H` is the number
of all sets of one round.  So the kernel only looks at one round.
-/
namespace LogicalQ.Layers.Far
open Finset

/-- The errors of a number. -/
def setOf (n h : ℕ) : Finset (Fin n) := univ.filter fun q => h.testBit q = true

theorem mem_setOf {n h : ℕ} {q : Fin n} : q ∈ setOf n h ↔ h.testBit q = true := by simp [setOf]
theorem setOf_land {n h k : ℕ} : setOf n (Nat.land h k) = setOf n h ∩ setOf n k := by
  ext q; rw [mem_inter, mem_setOf, mem_setOf, mem_setOf]; show (h &&& k).testBit q = true ↔ _; rw [Nat.testBit_and, Bool.and_eq_true]
theorem setOf_lor {n h k : ℕ} : setOf n (Nat.lor h k) = setOf n h ∪ setOf n k := by
  ext q; rw [mem_union, mem_setOf, mem_setOf, mem_setOf]; show (h ||| k).testBit q = true ↔ _; rw [Nat.testBit_or, Bool.or_eq_true]

/-- Three errors. -/
structure Three (n h : ℕ) : Prop where
  low : h < 2 ^ n
  card : #(setOf n h) = 3

/-- All places of a group. -/
noncomputable def whole (g : List ℕ) : ℕ := List.rec 0 (fun h _ r => Nat.lor h r) g

theorem setOf_whole {n : ℕ} (g : List ℕ) (q : Fin n) : q ∈ setOf n (whole g) ↔ ∃ h ∈ g, q ∈ setOf n h := by
  induction g with
  | nil => simp [whole, mem_setOf]
  | cons h g ih =>
    have e : whole (h :: g) = Nat.lor h (whole g) := rfl
    rw [e, setOf_lor, mem_union, ih]; simp

/-- Its value is found first, and used many times. -/
noncomputable def forceB (x : ℕ) (f : ℕ → Bool) : Bool := Nat.rec (f 0) (fun n _ => f (Nat.succ n)) x
theorem forceB_eq (x : ℕ) (f : ℕ → Bool) : forceB x f = f x := by cases x <;> rfl

/-- `x` is in a set of the group, and `h` is another one. -/
noncomputable def near (h x : ℕ) (g : List ℕ) : Bool := List.rec false (fun k _ r => Bool.rec r (Bool.rec true r (Nat.beq h k)) (Nat.beq (Nat.land x k) x)) g

/-- One set after the other: how many errors does it have outside of `W`? -/
noncomputable def scan (g : List ℕ) (W A B C : ℕ) (H : List ℕ) : ℕ → ℕ → ℕ → Bool :=
  List.rec (fun a b c => Bool.rec false (Bool.rec false (Nat.beq c C) (Nat.beq b B)) (Nat.beq a A)) (fun h _ r a b c => forceB (Nat.land h W) fun x =>
    Bool.rec (Bool.rec (Bool.rec (r a b c) (forceB (Nat.succ a) fun a => r a b c) (near h x g)) (forceB (Nat.succ b) fun b => r a b c) (Nat.beq x (Nat.pow 2 (Nat.log2 x))))
      (forceB (Nat.succ c) fun c => r a b c) (Nat.beq x 0)) H

theorem near_right {h x k : ℕ} : ∀ {g : List ℕ}, k ∈ g → Nat.land x k = x → h ≠ k → near h x g = true := fun {g} => by
  induction g with
  | nil => intro h; simp at h
  | cons k' g ih =>
    intro hk e ne
    have r : near h x (k' :: g) = Bool.rec (near h x g) (Bool.rec true (near h x g) (Nat.beq h k')) (Nat.beq (Nat.land x k') x) := rfl
    rw [r]
    rcases List.mem_cons.1 hk with rfl | hk
    · rw [e, Nat.beq_refl]
      have : Nat.beq h k = false := by rw [beq_eq]; exact decide_eq_false ne
      rw [this]
    · rw [ih hk e ne]; cases Nat.beq (Nat.land x k') x <;> cases Nat.beq h k' <;> rfl

section
variable {n : ℕ} {g : List ℕ} {p : ℝ}

/-- `h'` can be in `h ∪ F` for a set `h` of the group and errors `F` outside of its places. -/
def Close (n : ℕ) (g : List ℕ) (h' : ℕ) : Prop := ∃ h ∈ g, setOf n h' ⊆ setOf n h ∪ (setOf n (whole g))ᶜ

open Classical in
/-- What it takes away. -/
noncomputable def takes (n : ℕ) (g : List ℕ) (p : ℝ) (h' : ℕ) : ℝ := if h' ∉ g ∧ Close n g h' then p ^ #(setOf n h' \ setOf n (whole g)) else 0

theorem takes_nonneg (h0 : 0 ≤ p) (h' : ℕ) : 0 ≤ takes n g p h' := by rw [takes]; split <;> positivity

theorem same_set {h k : ℕ} (hh : h < 2 ^ n) (hk : k < 2 ^ n) (e : setOf n h = setOf n k) : h = k := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  by_cases hi : i < n
  · have := congrArg ((⟨i, hi⟩ : Fin n) ∈ ·) e
    simp only [mem_setOf, eq_iff_iff] at this
    exact Bool.eq_iff_iff.2 this
  · have : 2 ^ n ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) (by omega)
    rw [Nat.testBit_lt_two_pow (hh.trans_le this), Nat.testBit_lt_two_pow (hk.trans_le this)]

/-- **The kernel's count is enough.** -/
theorem scan_right (h0 : 0 ≤ p) (h1 : p ≤ 1) (threes : ∀ h ∈ g, Three n h) {A B C : ℕ} : ∀ {H : List ℕ} {a b c : ℕ}, (∀ h ∈ H, Three n h) →
    scan g (whole g) A B C H a b c = true → (H.map (takes n g p)).sum + (a * p + b * p ^ 2 + c * p ^ 3) ≤ A * p + B * p ^ 2 + C * p ^ 3 := fun {H} => by
  induction H with
  | nil =>
    intro a b c _ h
    have r : scan g (whole g) A B C [] a b c = Bool.rec false (Bool.rec false (Nat.beq c C) (Nat.beq b B)) (Nat.beq a A) := rfl
    rw [r, beq_eq, beq_eq, beq_eq] at h
    by_cases h1 : a = A <;> by_cases h2 : b = B <;> by_cases h3 : c = C <;> simp [h1, h2, h3] at h ⊢
  | cons h' H ih =>
    intro a b c hH h
    simp only [List.mem_cons, forall_eq_or_imp] at hH
    obtain ⟨t, hH⟩ := hH
    set x := Nat.land h' (whole g) with hx
    have r : scan g (whole g) A B C (h' :: H) a b c = forceB x fun x =>
      Bool.rec (Bool.rec (Bool.rec (scan g (whole g) A B C H a b c) (forceB (Nat.succ a) fun a => scan g (whole g) A B C H a b c) (near h' x g))
        (forceB (Nat.succ b) fun b => scan g (whole g) A B C H a b c) (Nat.beq x (Nat.pow 2 (Nat.log2 x)))) (forceB (Nat.succ c) fun c => scan g (whole g) A B C H a b c)
          (Nat.beq x 0) := rfl
    rw [r] at h
    simp only [forceB_eq] at h
    have inter : setOf n x = setOf n h' ∩ setOf n (whole g) := setOf_land
    have card := card_sdiff_add_card_inter (setOf n h') (setOf n (whole g))
    rw [← inter, t.card] at card
    rw [List.map_cons, List.sum_cons]
    have le : ∀ {i j : ℕ}, i ≤ j → p ^ j ≤ p ^ i := fun h => pow_le_pow_of_le_one h0 h1 h
    -- `takes` is at most the power that is counted
    have most : ∀ i, (Close n g h' → h' ∉ g → i ≤ #(setOf n h' \ setOf n (whole g))) → takes n g p h' ≤ p ^ i := fun i hi => by
      rw [takes]; split
      · rename_i c; exact le (hi c.2 c.1)
      · positivity
    -- a set with all errors in `W` is a set of the group
    have own : Close n g h' → h' ∉ g → 1 ≤ #(setOf n h' \ setOf n (whole g)) := fun ⟨k, hk, sub⟩ no => by
      by_contra none
      have none : setOf n h' \ setOf n (whole g) = ∅ := card_eq_zero.1 (by omega)
      have : setOf n h' ⊆ setOf n k := fun q hq => (mem_union.1 (sub hq)).resolve_right fun c => by
        have : q ∈ setOf n h' \ setOf n (whole g) := mem_sdiff.2 ⟨hq, mem_compl.1 c⟩
        rw [none] at this; simp at this
      have := eq_of_subset_of_card_le this (by rw [t.card, (threes k hk).card])
      exact no (same_set t.low (threes k hk).low this ▸ hk)
    cases e : Nat.beq x 0 with
    | true =>
      rw [e] at h
      have := ih hH h
      have zero : setOf n x = ∅ := by
        rw [Nat.eq_of_beq_eq_true e]; ext q; simp [mem_setOf]
      rw [zero, card_empty] at card
      have := most 3 fun _ _ => by omega
      push_cast at *; linarith
    | false =>
      rw [e] at h
      cases f : Nat.beq x (Nat.pow 2 (Nat.log2 x)) with
      | true =>
        rw [f] at h
        have := ih hH h
        have one : #(setOf n x) ≤ 1 := by
          refine card_le_one.2 fun i hi j hj => ?_
          rw [mem_setOf, Nat.eq_of_beq_eq_true f] at hi hj
          have hi : (2 ^ Nat.log2 x).testBit i = true := hi
          have hj : (2 ^ Nat.log2 x).testBit j = true := hj
          rw [Nat.testBit_two_pow, decide_eq_true_eq] at hi hj
          exact Fin.ext (hi.symm.trans hj)
        have := most 2 fun _ _ => by omega
        push_cast at *; linarith
      | false =>
        rw [f] at h
        cases u : near h' x g with
        | true =>
          rw [u] at h
          have := ih hH h
          have := most 1 own
          push_cast at *; linarith
        | false =>
          rw [u] at h
          have := ih hH h
          have zero : takes n g p h' = 0 := by
            rw [takes, if_neg]
            rintro ⟨no, k, hk, sub⟩
            refine Bool.false_ne_true (u.symm.trans (near_right hk ?_ fun e => no (e ▸ hk)))
            refine Nat.eq_of_testBit_eq fun i => ?_
            show (x &&& k).testBit i = x.testBit i
            have ex : x.testBit i = (h'.testBit i && (whole g).testBit i) := Nat.testBit_and ..
            rw [Nat.testBit_and, ex]
            cases b1 : h'.testBit i with
            | false => rfl
            | true =>
              cases b2 : (whole g).testBit i with
              | false => rfl
              | true =>
                have hi : i < n := by
                  by_contra ge
                  rw [Nat.testBit_lt_two_pow (t.low.trans_le (Nat.pow_le_pow_right (by decide) (by omega)))] at b1
                  exact Bool.false_ne_true b1
                have := (mem_union.1 (sub (mem_setOf.2 b1 : (⟨i, hi⟩ : Fin n) ∈ setOf n h'))).resolve_right fun c => mem_compl.1 c (mem_setOf.2 b2)
                exact mem_setOf.1 this
          rw [zero]; linarith
end

/-! ## Every round has the same groups -/

section
variable {ι : Type*} [Fintype ι] [DecidableEq ι] {n R : ℕ} (e : Fin R × Fin n ↪ ι)

/-- The errors `h` of one round, in round `t`. -/
def inRound (t : Fin R) (h : Finset (Fin n)) : Finset ι := h.map ⟨fun q => e (t, q), fun _ _ i => congrArg Prod.snd (e.injective i)⟩

theorem mem_inRound {t t' : Fin R} {q : Fin n} {h : Finset (Fin n)} : e (t', q) ∈ inRound e t h ↔ t' = t ∧ q ∈ h := by
  rw [inRound, mem_map]
  constructor
  · rintro ⟨q', hq', i⟩
    have := e.injective i
    simp only [Prod.mk.injEq] at this
    exact ⟨this.1.symm, this.2 ▸ hq'⟩
  · rintro ⟨rfl, hq⟩; exact ⟨q, hq, rfl⟩

theorem inRound_inj {t : Fin R} : Function.Injective (inRound e t) := fun _ _ h => map_injective _ h

/-- Group `i` of round `t`. -/
def groups (gs : List (List ℕ)) (k : Fin R × Fin gs.length) : Finset (Finset ι) := (gs[k.2].toFinset.image fun h => setOf n h).image (inRound e k.1)

variable {e} {gs : List (List ℕ)}

theorem mem_groups {k : Fin R × Fin gs.length} {a : Finset ι} : a ∈ groups e gs k ↔ ∃ h ∈ gs[k.2], inRound e k.1 (setOf n h) = a := by simp [groups]

theorem places_groups (k : Fin R × Fin gs.length) : places (groups e gs) k = inRound e k.1 (setOf n (whole gs[k.2])) := by
  ext i
  constructor
  · intro hi
    obtain ⟨a, ha, hi⟩ := mem_biUnion.1 hi
    obtain ⟨h, hh, rfl⟩ := mem_groups.1 ha
    obtain ⟨q, hq, rfl⟩ := mem_map.1 hi
    exact mem_map.2 ⟨q, (setOf_whole _ q).2 ⟨h, hh, hq⟩, rfl⟩
  · intro hi
    obtain ⟨q, hq, rfl⟩ := mem_map.1 hi
    obtain ⟨h, hh, hq⟩ := (setOf_whole _ q).1 hq
    exact mem_biUnion.2 ⟨_, mem_groups.2 ⟨h, hh, rfl⟩, mem_map.2 ⟨q, hq, rfl⟩⟩

theorem out_same (t : Fin R) (h w : Finset (Fin n)) : #(inRound e t h \ inRound e t w) = #(h \ w) := by
  have : inRound e t h \ inRound e t w = inRound e t (h \ w) := by rw [inRound, inRound, inRound, map_sdiff]
  rw [this]; exact card_map _

theorem out_other {t t' : Fin R} (ne : t' ≠ t) (h w : Finset (Fin n)) : #(inRound e t' h \ inRound e t w) = #h := by
  have : Disjoint (inRound e t' h) (inRound e t w) := disjoint_left.2 fun i hi hi' => by
    obtain ⟨q, _, rfl⟩ := mem_map.1 hi
    exact ne ((mem_inRound e).1 hi').1
  rw [sdiff_eq_self_of_disjoint this]; exact card_map _

open Classical in
/-- A set of group `i'` of the same round: this is what `takes` says. -/
theorem same_round {p : ℝ} (h0 : 0 ≤ p) (apart : ∀ i i' : Fin gs.length, ∀ h ∈ gs[i], h ∈ gs[i'] → i = i') {t : Fin R} {i i' : Fin gs.length} (ne : i' ≠ i) :
    ∑ a ∈ (groups e gs (t, i')).filter (Near (groups e gs) (t, i)), p ^ #(a \ places (groups e gs) (t, i)) ≤ (gs[i'].map (takes n gs[i] p)).sum := by
  have list : ∀ l : List ℕ, ∑ h ∈ l.toFinset, takes n gs[i] p h ≤ (l.map (takes n gs[i] p)).sum := fun l => by
    induction l with
    | nil => simp
    | cons h l ih =>
      rw [List.toFinset_cons, List.map_cons, List.sum_cons]
      have := takes_nonneg (n := n) (g := gs[i]) h0 h
      by_cases mem : h ∈ l.toFinset
      · rw [insert_eq_of_mem mem]; linarith
      · rw [sum_insert mem]; linarith
  refine le_trans ?_ (list _)
  have cover : (groups e gs (t, i')).filter (Near (groups e gs) (t, i)) ⊆ (gs[i'].toFinset.filter fun h => Close n gs[i] h).image fun h => inRound e t (setOf n h) := fun a ha => by
    obtain ⟨ha, b, hb, sub⟩ := mem_filter.1 ha
    obtain ⟨h, hh, rfl⟩ := mem_groups.1 ha
    obtain ⟨k, hk, rfl⟩ := mem_groups.1 hb
    refine mem_image.2 ⟨h, mem_filter.2 ⟨List.mem_toFinset.2 hh, k, hk, fun q hq => ?_⟩, rfl⟩
    rw [places_groups] at sub
    rcases mem_union.1 (sub ((mem_inRound e).2 ⟨rfl, hq⟩)) with c | c
    · exact mem_union_left _ ((mem_inRound e).1 c).2
    · exact mem_union_right _ (mem_compl.2 fun w => mem_compl.1 c ((mem_inRound e).2 ⟨rfl, w⟩))
  have pos : ∀ a : Finset ι, 0 ≤ p ^ #(a \ places (groups e gs) (t, i)) := fun a => by positivity
  refine (sum_le_sum_of_subset_of_nonneg cover fun a _ _ => pos a).trans ?_
  refine (sum_image_le_of_nonneg fun h _ => pos _).trans ?_
  rw [sum_filter]
  refine sum_le_sum fun h hh => ?_
  rw [takes, places_groups, out_same]
  have no : h ∉ gs[i] := fun m => ne (apart i' i h (List.mem_toFinset.1 hh) m)
  by_cases c : Close n gs[i] h
  · rw [if_pos c, if_pos ⟨no, c⟩]
  · rw [if_neg c, if_neg fun x => c x.2]

open Classical in
/-- A set of another round has all of its three errors outside. -/
theorem other_round {p : ℝ} (h0 : 0 ≤ p) (threes : ∀ g ∈ gs, ∀ h ∈ g, Three n h) {t t' : Fin R} (ne : t' ≠ t) (i i' : Fin gs.length) :
    ∑ a ∈ (groups e gs (t', i')).filter (Near (groups e gs) (t, i)), p ^ #(a \ places (groups e gs) (t, i)) ≤ gs[i'].length * p ^ 3 := by
  have q : 0 ≤ p ^ 3 := by positivity
  calc _ ≤ ∑ a ∈ groups e gs (t', i'), p ^ #(a \ places (groups e gs) (t, i)) := sum_le_sum_of_subset_of_nonneg (filter_subset _ _) fun a _ _ => by positivity
    _ = ∑ a ∈ groups e gs (t', i'), p ^ 3 := sum_congr rfl fun a ha => by
        obtain ⟨h, hh, rfl⟩ := mem_groups.1 ha
        rw [places_groups, out_other ne, (threes _ (List.getElem_mem _) h hh).card]
    _ = #(groups e gs (t', i')) * p ^ 3 := by rw [sum_const, nsmul_eq_mul]
    _ ≤ _ := by
        refine mul_le_mul_of_nonneg_right (Nat.cast_le.2 ?_) q
        exact card_image_le.trans (card_image_le.trans (List.toFinset_card_le _))

theorem sum_groups (gs : List (List ℕ)) (f : List ℕ → ℝ) : ∑ i : Fin gs.length, f gs[i] = (gs.map f).sum := by
  rw [← Fin.sum_univ_getElem (gs.map f)]
  exact Fintype.sum_equiv (finCongr (List.length_map _).symm) _ _ fun i => by simp

theorem sum_sizes (gs : List (List ℕ)) : ∑ i : Fin gs.length, (gs[i].length : ℝ) = gs.flatten.length := by
  rw [sum_groups gs fun g => (g.length : ℝ), List.length_flatten, Nat.cast_list_sum, List.map_map]; rfl

theorem sum_takes (gs : List (List ℕ)) (f : ℕ → ℝ) : ∑ i : Fin gs.length, (gs[i].map f).sum = (gs.flatten.map f).sum := by
  rw [sum_groups gs fun g => (g.map f).sum, List.map_flatten, List.sum_flatten, List.map_map]; rfl

/-- One group is left out. -/
theorem sum_without {κ : Type*} [Fintype κ] [DecidableEq κ] (S : Fin R × κ → ℝ) (t : Fin R) (i : κ) :
    ∑ k' ∈ univ.erase (t, i), S k' = ∑ i' ∈ univ.erase i, S (t, i') + ∑ t' ∈ univ.erase t, ∑ i', S (t', i') := by
  have a1 := sum_erase_eq_sub (f := S) (mem_univ (t, i))
  have a2 := sum_erase_eq_sub (f := fun i' => S (t, i')) (mem_univ i)
  have a3 := sum_erase_eq_sub (f := fun t' => ∑ i', S (t', i')) (mem_univ t)
  rw [a1, a2, a3, Fintype.sum_prod_type]; ring

open Classical in
/-- **What is taken away for one group, in all rounds.** -/
theorem rounds_sum {p : ℝ} (h0 : 0 ≤ p) (h1 : p ≤ 1) (threes : ∀ g ∈ gs, ∀ h ∈ g, Three n h) (apart : ∀ i i' : Fin gs.length, ∀ h ∈ gs[i], h ∈ gs[i'] → i = i')
    (t : Fin R) (i : Fin gs.length) {A B C : ℕ} (look : scan gs[i] (whole gs[i]) A B C gs.flatten 0 0 0 = true) :
    ∑ k' ∈ univ.erase (t, i), ∑ a ∈ (groups e gs k').filter (Near (groups e gs) (t, i)), p ^ #(a \ places (groups e gs) (t, i)) ≤
      A * p + B * p ^ 2 + (C + (R - 1 : ℕ) * gs.flatten.length) * p ^ 3 := by
  rw [sum_without fun k' => ∑ a ∈ (groups e gs k').filter (Near (groups e gs) (t, i)), p ^ #(a \ places (groups e gs) (t, i))]
  have here : ∑ i' ∈ univ.erase i, ∑ a ∈ (groups e gs (t, i')).filter (Near (groups e gs) (t, i)), p ^ #(a \ places (groups e gs) (t, i)) ≤
      A * p + B * p ^ 2 + C * p ^ 3 := by
    refine (sum_le_sum fun i' hi' => same_round (e := e) h0 apart (ne_of_mem_erase hi')).trans ?_
    refine (sum_le_sum_of_subset_of_nonneg (erase_subset _ _) fun i' _ _ =>
      List.sum_nonneg fun x hx => by obtain ⟨h, _, rfl⟩ := List.mem_map.1 hx; exact takes_nonneg h0 h).trans ?_
    rw [sum_takes]
    have := scan_right (a := 0) (b := 0) (c := 0) h0 h1 (threes _ (List.getElem_mem _)) (fun h hh => by
      obtain ⟨g, hg, hh⟩ := List.mem_flatten.1 hh; exact threes g hg h hh) look
    simpa using this
  have there : ∑ t' ∈ univ.erase t, ∑ i' : Fin gs.length, ∑ a ∈ (groups e gs (t', i')).filter (Near (groups e gs) (t, i)), p ^ #(a \ places (groups e gs) (t, i)) ≤
      ∑ t' ∈ univ.erase t, gs.flatten.length * p ^ 3 := by
    refine sum_le_sum fun t' ht' => (sum_le_sum fun i' _ => other_round (e := e) h0 threes (ne_of_mem_erase ht') i i').trans (le_of_eq ?_)
    rw [← sum_mul, sum_sizes]
  rw [sum_const, card_erase_of_mem (mem_univ t), card_univ, Fintype.card_fin, nsmul_eq_mul] at there
  linarith
end
end LogicalQ.Layers.Far
