import Mathlib.Data.Nat.Choose.Central
import LogicalQ.SyndromeEnds
/-!
# How many sets of `k` errors are lost, from the small sets that no check sees

`z` is a set of errors that no check sees and that flips a logical operator, and `T` is a set of `k` errors.

* `prob_hits`: how likely it is that `T` has `a` errors in `z` and `k` together.
* `Derives.pairs`: H-twins for pairs of errors that are equally likely. In at least half of the cases the event happens.
* `Cycles`: small sets `z`, so that each other small one is one of them and errors that flip nothing. `Cycles.of_search`: the kernel finds and counts them.
* `Smallest.cycle`: if a decoder takes a smallest set and is not right about `T`, then at least half of some `z` is in `T`.
* `Derives.cycles_least`, `Derives.cycles_most`: so many sets of `k` errors are lost, at least and at most.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open DecoderProof (Graph)
open BySyndrome

variable {u : ℝ} {m l a b k n i : ℕ}

/-! ## How many errors are in `z` -/

/-- `C(m, a)·uᵃ·(1 − u)ᵐ⁻ᵃ` -/
noncomputable def binomialAt (u : ℝ) (m a : ℕ) : ℝ := m.choose a * (u ^ a * (1 - u) ^ (m - a))

theorem binomialAt_zero : binomialAt u (m + 1) 0 = (1 - u) * binomialAt u m 0 := by
  simp only [binomialAt, Nat.choose_zero_right, Nat.cast_one, pow_zero, one_mul, Nat.sub_zero, pow_succ]; ring

theorem binomialAt_succ : binomialAt u (m + 1) (a + 1) = (1 - u) * binomialAt u m (a + 1) + u * binomialAt u m a := by
  unfold binomialAt
  rw [Nat.choose_succ_succ, Nat.cast_add]
  rcases Nat.lt_or_ge a m with h | h
  · obtain ⟨d, rfl⟩ := Nat.exists_eq_add_of_lt h
    rw [show a + d + 1 + 1 - (a + 1) = d + 1 by omega, show a + d + 1 - (a + 1) = d by omega, show a + d + 1 - a = d + 1 by omega]
    ring
  · rw [Nat.choose_eq_zero_of_lt (show m < a + 1 by omega), show m + 1 - (a + 1) = m - a by omega]
    push_cast; ring

theorem binomialAt_mul : binomialAt u m a * binomialAt u l b = (m.choose a * l.choose b : ℕ) * (u ^ (a + b) * (1 - u) ^ (m + l - (a + b))) := by
  unfold binomialAt
  rcases Nat.lt_or_ge m a with h | h
  · rw [Nat.choose_eq_zero_of_lt h]; simp
  rcases Nat.lt_or_ge l b with h' | h'
  · rw [Nat.choose_eq_zero_of_lt h']; simp
  rw [show m + l - (a + b) = (m - a) + (l - b) by omega, pow_add, pow_add]; push_cast; ring

open Classical in
theorem hits_from {z z' : ℕ → Bool} (other : ∀ j, z' j = !z j) {V : List ℕ} : ∀ i a b,
    ((everyError i (same u (single V))).map fun c => if c.1.hits z = a ∧ c.1.hits z' = b then c.2 else 0).sum =
      binomialAt u (many V.length fun j => z (i + j)) a * binomialAt u (many V.length fun j => z' (i + j)) b := by
  induction V with
  | nil => intro i a b; cases a <;> cases b <;> simp [same, single, everyError, Happened.hits, many, binomialAt]
  | cons v V ih =>
    intro i a b
    have e : same u (single (v :: V)) = [(v, u)] :: same u (single V) := rfl
    have next (z : ℕ → Bool) : (fun j => z (i + 1 + j)) = fun j => z (i + (j + 1)) := by funext j; rw [Nat.add_assoc, Nat.add_comm 1]
    have hits (z : ℕ → Bool) (c : Happened) : (c.add i 0 v).hits z = c.hits z + (z i).toNat := by cases h : z i <;> simp [Happened.hits, Happened.add, h]
    have scaled (r : ℝ) (P : Happened → Prop) [DecidablePred P] (L : List (Happened × ℝ)) :
        (L.map fun c => if P c.1 then r * c.2 else 0).sum = r * (L.map fun c => if P c.1 then c.2 else 0).sum := by
      rw [← List.sum_map_mul_left]; congr 1; exact List.map_congr_left fun c _ => by split_ifs <;> simp
    have none (P : Happened → Prop) [DecidablePred P] (no : ∀ c, ¬ P c) (L : List (Happened × ℝ)) : (L.map fun c => if P c.1 then c.2 else 0).sum = 0 := by
      refine List.sum_eq_zero fun x hx => ?_
      obtain ⟨c, -, rfl⟩ := List.mem_map.1 hx
      exact if_neg (no _)
    simp only [e, everyError, List.map_append, List.sum_append, List.map_map, Function.comp_def, List.zipIdx_singleton, List.flatMap_cons, List.flatMap_nil,
      List.append_nil, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, hits]
    have s1 := scaled (1 - u) (fun c => c.hits z = a ∧ c.hits z' = b) (everyError (i + 1) (same u (single V)))
    have s2 := scaled u (fun c => c.hits z + (z i).toNat = a ∧ c.hits z' + (z' i).toNat = b) (everyError (i + 1) (same u (single V)))
    simp only at s1 s2
    rw [s1, s2, ih (i + 1) a b, List.length_cons, many, many, ← next, ← next, Nat.add_zero]
    have o := other i
    cases h : z i
    · rw [h] at o
      simp only [o, Bool.not_false, Bool.toNat_false, Bool.toNat_true, Nat.add_zero, Nat.zero_add]
      cases b with
      | zero =>
        rw [none (fun c => c.hits z = a ∧ c.hits z' + 1 = 0) (fun c h => by omega), Nat.add_comm 1, binomialAt_zero]; ring
      | succ b =>
        simp only [Nat.add_right_cancel_iff]
        rw [ih (i + 1) a b, Nat.add_comm 1, binomialAt_succ]; ring
    · rw [h] at o
      simp only [o, Bool.not_true, Bool.toNat_false, Bool.toNat_true, Nat.add_zero, Nat.zero_add]
      cases a with
      | zero =>
        rw [none (fun c => c.hits z + 1 = 0 ∧ c.hits z' = b) (fun c h => by omega), Nat.add_comm 1, binomialAt_zero]; ring
      | succ a =>
        simp only [Nat.add_right_cancel_iff]
        rw [ih (i + 1) a b, Nat.add_comm 1, binomialAt_succ]; ring

/-- The errors in `z` and the others -/
theorem hits_parts (T : Happened) (z : ℕ → Bool) : T.hits z + T.hits (fun j => !z j) = T.count := by
  unfold Happened.hits Happened.count
  induction T.list with
  | nil => rfl
  | cons e L ih =>
    simp only [List.countP_cons, List.length_cons] at ih ⊢
    cases z e.1 <;> simp <;> omega

/-- If two sets have no error in common, `T` has not more errors in both than it has. -/
theorem hits_apart (T : Happened) {z z' : ℕ → Bool} (apart : ∀ j, z j = true → z' j = false) : T.hits z + T.hits z' ≤ T.count := by
  unfold Happened.hits Happened.count
  induction T.list with
  | nil => exact le_rfl
  | cons e L ih =>
    simp only [List.countP_cons, List.length_cons]
    cases h : z e.1
    · cases z' e.1 <;> simp <;> omega
    · rw [apart _ h]; simp; omega

/-- **H-sum**: `a` errors in `z`, and `k` together -/
theorem prob_hits (z : ℕ → Bool) {V : List ℕ} (le : a ≤ k) : ℙ (same u (single V)) (fun T => T.hits z = a ∧ T.count = k) =
    ((many V.length z).choose a * (V.length - many V.length z).choose (k - a) : ℕ) * (u ^ k * (1 - u) ^ (V.length - k)) := by
  classical
  have parts := @size_not V.length z
  have rule := hits_from (u := u) (z := z) (z' := fun j => !z j) (fun _ => rfl) (V := V) 0 a (k - a)
  simp only [Nat.zero_add] at rule
  rw [binomialAt_mul, parts, Nat.add_sub_cancel' le, show many V.length (fun j => !z j) = V.length - many V.length z by omega] at rule
  rw [← rule, prob_congr (B := fun T => T.hits z = a ∧ T.hits (fun j => !z j) = k - a) fun T _ => by have := hits_parts T z; omega]
  unfold ℙ; congr!

/-! ## Pairs -/

section
variable {W : Sources} {D : ℕ} {X : Type} {C : DecoderProof.IR.Decoder X} {words : X}

/-- **H-twins**, if each error in `A` has a twin in `A` that is as likely: the event happens for one of the two. -/
theorem Derives.pairs (fair : Fair W) {A : Happened → Prop} {B : Run → Prop} (π : Happened → Happened)
    (twin : ∀ T, Possible W T → A T → Possible W (π T) ∧ A (π T) ∧ π (π T) = T ∧ (π T).syndrome D = T.syndrome D ∧ ℙ W (· = π T) = ℙ W (· = T) ∧ ∀ c, B ⟨T, c⟩ ∨ B ⟨π T, c⟩) :
    Derives W D C words B .ge (ℙ W A / 2) := by
  classical
  have nonneg : ∀ T, 0 ≤ ℙ W (· = T) / 2 := fun T => div_nonneg (ℙ_nonneg fair _) (by norm_num)
  have rule := Derives.twins (D := D) (C := C) (words := words) (W := W) (B := B) (fun T S => if Possible W T ∧ A T ∧ π T = S then ℙ W (· = T) / 2 else 0)
    (fun T S => by dsimp only; split_ifs; exacts [nonneg T, le_rfl])
    (fun T S h => by
      have h := (ite_ne_right_iff.1 h).1
      obtain ⟨-, -, -, s, -, t⟩ := twin T h.1 h.2.1
      exact h.2.2 ▸ ⟨s, t⟩)
    fun E hE => by
      dsimp only
      by_cases a : A E
      · obtain ⟨p1, p2, p3, -, p5, -⟩ := twin E hE a
        have out : ∑ S ∈ possible W, (if Possible W E ∧ A E ∧ π E = S then ℙ W (· = E) / 2 else 0) = ℙ W (· = E) / 2 := by
          simp only [hE, a, true_and, Finset.sum_ite_eq, mem_possible, p1, if_true]
        have into : ∑ T ∈ possible W, (if Possible W T ∧ A T ∧ π T = E then ℙ W (· = T) / 2 else 0) = ℙ W (· = E) / 2 := by
          rw [Finset.sum_eq_single (π E)]
          · rw [if_pos ⟨p1, p2, p3⟩, p5]
          · rintro T hT ne
            refine if_neg ?_
            rintro ⟨h1, h2, rfl⟩
            exact ne (twin T h1 h2).2.2.1.symm
          · intro no; exact absurd (mem_possible.2 p1) no
        rw [out, into]; linarith
      · have out : ∑ S ∈ possible W, (if Possible W E ∧ A E ∧ π E = S then ℙ W (· = E) / 2 else 0) = 0 :=
          Finset.sum_eq_zero fun S _ => if_neg (by rintro ⟨-, h, -⟩; exact a h)
        have into : ∑ T ∈ possible W, (if Possible W T ∧ A T ∧ π T = E then ℙ W (· = T) / 2 else 0) = 0 :=
          Finset.sum_eq_zero fun T _ => if_neg (by rintro ⟨h1, h2, rfl⟩; exact a (twin T h1 h2).2.1)
        rw [out, into, add_zero]; exact ℙ_nonneg fair _
  refine .lower (by simp) (fun _ => id) rule (le_of_eq ?_)
  rw [prob_finset A, div_eq_mul_inv, Finset.sum_mul]
  refine Finset.sum_congr rfl fun T hT => ?_
  have hT := mem_possible.1 hT
  by_cases a : A T
  · simp only [hT, a, true_and, Finset.sum_ite_eq, mem_possible, (twin T hT a).1, if_true, div_eq_mul_inv]
  · simp [a]

/-- **H-minus** twice: two events that do not happen together, each at least so likely -/
theorem Derives.add {A B : Run → Prop} {a b : ℝ} (apart : ∀ r, A r → ¬ B r) (h : Derives W D C words A .ge a) (g : Derives W D C words B .ge b) :
    Derives W D C words (fun r => A r ∨ B r) .ge (a + b) := by
  have top : Derives W D C words (fun _ => True) .le (ℙ W fun _ => True) := .upper (s := .eq) (by simp) (fun _ => id) (.sum fun _ => True) le_rfl
  have one : Derives W D C words (fun r => True ∧ ¬ A r) .le ((ℙ W fun _ => True) - a) :=
    .minus top (.lower (by simp) (fun r x => ⟨trivial, not_not.2 x⟩) h le_rfl)
  have two : Derives W D C words (fun r => (True ∧ ¬ A r) ∧ ¬ B r) .le ((ℙ W fun _ => True) - a - b) :=
    .minus one (.lower (by simp) (fun r x => ⟨⟨trivial, fun y => apart r y x⟩, not_not.2 x⟩) g le_rfl)
  have low : Derives W D C words (fun _ => True) .ge (ℙ W fun _ => True) := .lower (s := .eq) (by simp) (fun _ => id) (.sum fun _ => True) le_rfl
  have both : Rules W D C words (fun r => True ∧ (A r ∨ B r)) .least ((ℙ W fun _ => True) - ((ℙ W fun _ => True) - a - b)) :=
    Rules.minus (s := .least) low (show Derives W D C words (fun r => True ∧ ¬ (A r ∨ B r)) .le _ from
      .upper (by simp) (fun r x => ⟨⟨trivial, fun y => x.2 (.inl y)⟩, fun y => x.2 (.inr y)⟩) two le_rfl)
  exact .lower (s := .ge) (by simp) (fun _ => And.right) both (by linarith)

/-- The same for the members of a list -/
theorem Derives.any_least {α : Type*} {E : α → Run → Prop} {f : α → ℝ} : ∀ {l : List α}, l.Nodup → (∀ a ∈ l, ∀ b ∈ l, ∀ r, E a r → E b r → a = b) →
    (∀ a ∈ l, Derives W D C words (E a) .ge (f a)) → Derives W D C words (fun r => ∃ a ∈ l, E a r) .ge (l.map f).sum
  | [], _, _, _ => .lower (A := fun _ => False) (s := .eq) (by simp) (by simp) (.sum fun _ => False) (by simp [ℙ])
  | a :: l, once, only, each => by
    obtain ⟨new, once⟩ := List.nodup_cons.1 once
    have rest := Derives.any_least once (fun x hx y hy => only x (List.mem_cons_of_mem _ hx) y (List.mem_cons_of_mem _ hy)) fun x hx => each x (List.mem_cons_of_mem _ hx)
    refine .lower (by simp) (fun r h => ?_) (.add (fun r h => ?_) (each a List.mem_cons_self) rest) (by simp)
    · rcases h with h | ⟨b, hb, h⟩
      · exact ⟨a, List.mem_cons_self, h⟩
      · exact ⟨b, List.mem_cons_of_mem _ hb, h⟩
    · rintro ⟨b, hb, h'⟩
      exact new (only a List.mem_cons_self b (List.mem_cons_of_mem _ hb) r h h' ▸ hb)

/-- The probabilities of events, of which only one can happen, add up. -/
theorem prob_exclusive {α : Type*} {E : α → Happened → Prop} : ∀ {l : List α}, l.Nodup → (∀ a ∈ l, ∀ b ∈ l, ∀ T, Possible W T → E a T → E b T → a = b) →
    ℙ W (fun T => ∃ a ∈ l, E a T) = (l.map fun a => ℙ W (E a)).sum
  | [], _, _ => by simp [ℙ]
  | a :: l, once, only => by
    obtain ⟨new, once⟩ := List.nodup_cons.1 once
    have rest := prob_exclusive once fun x hx y hy => only x (List.mem_cons_of_mem _ hx) y (List.mem_cons_of_mem _ hy)
    rw [List.map_cons, List.sum_cons, ← rest, ← prob_split (fun T => ∃ b ∈ a :: l, E b T) (E a)]
    congr 1
    · exact prob_congr fun T _ => ⟨And.right, fun h => ⟨⟨a, List.mem_cons_self, h⟩, h⟩⟩
    · refine prob_congr fun T hT => ⟨?_, ?_⟩
      · rintro ⟨⟨b, hb, h⟩, no⟩
        rcases List.mem_cons.1 hb with rfl | hb
        · exact absurd h no
        · exact ⟨b, hb, h⟩
      · rintro ⟨b, hb, h⟩
        exact ⟨⟨b, List.mem_cons_of_mem _ hb, h⟩, fun h' => new (only a List.mem_cons_self b (List.mem_cons_of_mem _ hb) T hT h' h ▸ hb)⟩
end

/-! ## The errors `T ⊕ z` -/

section
variable {D : ℕ} {V : List ℕ} {z : ℕ → Bool} {o h : ℕ} {T : Happened}

theorem turned_twice (hT : Possible (same u (single V)) T) : turned V z (turned V z T) = T := by
  conv_rhs => rw [hT.form]
  exact chosen_congr fun j hj => by
    have := chosen_at (i := 0) (x := fun j => T.at j ^^ z j) hj
    rw [Nat.zero_add] at this
    rw [turned, this, Bool.xor_assoc, Bool.xor_self, Bool.xor_false]

/-- If half of `z` is in `T`, the other half is in `T ⊕ z`, and both have the same number of errors. -/
theorem turned_half (closed : flipsAt V z = 2 ^ D * o) (even : many V.length z = 2 * h) (hT : Possible (same u (single V)) T) (half : T.hits z = h) :
    Possible (same u (single V)) (turned V z T) ∧ (turned V z T).syndrome D = T.syndrome D ∧ (turned V z T).logical D = T.logical D ^^^ o ∧
      (turned V z T).hits z = h ∧ (turned V z T).count = T.count ∧ ℙ (same u (single V)) (· = turned V z T) = ℙ (same u (single V)) (· = T) := by
  obtain ⟨h1, h2, h3, h4, h5⟩ := turned_right (D := D) closed even hT
  have same' : (turned V z T).count = T.count := by omega
  exact ⟨h1, h2, h3, by omega, same', by rw [prob_this single_size hT, prob_this single_size h1, same']⟩

theorem xor_ne {a : ℕ} (ne : o ≠ 0) : a ≠ a ^^^ o := fun e => ne (by
  have e := congrArg (a ^^^ ·) e
  simpa only [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor] using e.symm)
end

/-! ## Small sets that no check sees -/

/-- So many sets of `k` errors have half of `z` and are lost, if `z` has `2·h` of the `n` errors: of `T` and `T ⊕ z` only one -/
def halved (n h k : ℕ) : ℕ := if h ≤ k then (2 * h).choose h / 2 * (n - 2 * h).choose (k - h) else 0
/-- So many have more than half of `z`. -/
def larger (n h k : ℕ) : ℕ := (((List.range (k + 1)).filter fun j => Nat.blt h j).map fun j => (2 * h).choose j * (n - 2 * h).choose (k - j)).sum
/-- Together -/
def ways (n h k : ℕ) : ℕ := halved n h k + larger n h k

theorem two_halves {h : ℕ} (pos : 0 < h) : 2 * ((2 * h).choose h / 2) = (2 * h).choose h :=
  Nat.mul_div_cancel' (Nat.two_dvd_centralBinom_of_one_le (n := h) pos)

/-- `F` are sets of errors that no check sees and that flip a logical operator. Each small set like that has one of them as a part, and the rest of it flips nothing. `many i` of them have `2·(first + i)` errors. -/
structure Cycles (G : Graph) (K first : ℕ) (many' : List ℕ) (F : List ℕ) : Prop where
  all : ∀ x : ℕ → Bool, G.syndrome x = 0 → G.observables x ≠ 0 → many G.length x ≤ 2 * K → ∃ z ∈ F, (∀ j < G.length, z.testBit j = true → x j = true) ∧ G.observables z.testBit = G.observables x
  each : ∀ z ∈ F, G.syndrome z.testBit = 0 ∧ G.observables z.testBit ≠ 0 ∧ many G.length z.testBit = 2 * middle G.length z ∧ 0 < middle G.length z
  sizes : ∀ f : ℕ → ℕ, (F.map fun z => f (middle G.length z)).sum = ((List.range many'.length).map fun i => many'.getD i 0 * f (first + i)).sum

section
variable {D K first h c : ℕ} {many' : List ℕ} {G : Graph} {F : List ℕ} {T : Happened} {X : Type} {C : DecoderProof.IR.Decoder X} {words : X}

/-- What `z` flips, as one number -/
theorem flips_closed (dets : ∀ e ∈ G, e.dets < 2 ^ D) {z : ℕ → Bool} (closed : G.syndrome z = 0) : flipsAt (outputs G D) z = 2 ^ D * G.observables z := by
  have ⟨h1, h2⟩ := outputs_flip (x := z) dets
  have := Nat.mod_add_div (flipsAt (outputs G D) z) (2 ^ D)
  rw [h1, h2, closed, Nat.zero_add] at this; exact this.symm

/-- **If a smallest set flips something else than `T`, at least half of some `z` is in `T`.** -/
theorem BySyndrome.Smallest.cycle (dets : ∀ e ∈ G, e.dets < 2 ^ D) (S : Cycles G K first many' F) (hT : Possible (same u (single (outputs G D))) T) (few : T.count ≤ K)
    (h : Smallest G (T.syndrome D) c) : c = T.logical D ∨ ∃ z ∈ F, Tie G D z ⟨T, some c⟩ := by
  have len : (outputs G D).length = G.length := List.length_map _
  have flips := hT.flips
  have ⟨h1, h2⟩ := outputs_flip (x := T.at) dets
  have syndrome : T.syndrome D = G.syndrome T.at := by rw [Happened.syndrome, flips, h1]
  have logical : T.logical D = G.observables T.at := by rw [Happened.logical, flips, h2]
  have count : many G.length T.at = T.count := by rw [hT.count, len]
  obtain ⟨y, same', obs, least⟩ := h
  refine or_iff_not_imp_left.2 fun other => ?_
  have closed : G.syndrome (fun i => y i ^^ T.at i) = 0 := by rw [Graph.syndrome_xor, same', syndrome, Nat.xor_self]
  have flip : c = G.observables T.at ^^^ G.observables (fun i => y i ^^ T.at i) := by
    rw [Graph.observables_xor, obs, Nat.xor_comm c, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
  have ne : G.observables (fun i => y i ^^ T.at i) ≠ 0 := fun h => other (by rw [flip, h, Nat.xor_zero, ← logical])
  have most := least T.at syndrome.symm
  rw [count_size, count_size] at most
  obtain ⟨s1, s2⟩ := size_xor (n := G.length) (x := y) (z := T.at)
  obtain ⟨z, hz, part, obs'⟩ := S.all _ closed ne (by omega)
  refine ⟨z, hz, ?_, by show some _ = some _; rw [logical, obs', ← flip]⟩
  -- `y ⊕ z` has the same syndrome, so it is not smaller than `y`
  have again := least (fun i => y i ^^ z.testBit i) (by rw [Graph.syndrome_xor, (S.each z hz).1, Nat.xor_zero, same'])
  rw [count_size, count_size] at again
  have t1 := (size_xor (n := G.length) (x := y) (z := z.testBit)).1
  -- each error of `z` is in one of `y` and `T`
  have t2 : many G.length (fun i => y i && z.testBit i) + many G.length (fun i => T.at i && z.testBit i) = many G.length z.testBit := by
    have both := (size_xor (n := G.length) (x := fun i => y i && z.testBit i) (z := fun i => T.at i && z.testBit i)).1
    have e1 : many G.length (fun i => (y i && z.testBit i) ^^ (T.at i && z.testBit i)) = many G.length z.testBit := size_congr fun j hj => by
      have := part j hj
      cases hz : z.testBit j
      · simp
      · have := this hz; revert this; cases y j <;> cases T.at j <;> simp
    have e2 : many G.length (fun i => (y i && z.testBit i) && (T.at i && z.testBit i)) = 0 := by
      rw [size_congr (y := fun _ => false) fun j hj => ?_, size_none]
      have := part j hj
      cases hz : z.testBit j
      · simp
      · have := this hz; revert this; cases y j <;> cases T.at j <;> simp
    omega
  have t3 : T.hits z.testBit = many G.length (fun i => T.at i && z.testBit i) := by rw [hT.hits, len]
  show middle G.length z ≤ T.hits z.testBit
  rw [middle, t3]; omega

/-- **H-ties for `k` errors**, for every decoder: how likely it is that `T` has `k` errors and at least half of `z`, and the answer is `L(T ⊕ z)` -/
theorem Derives.tie_at (dets : ∀ e ∈ G, e.dets < 2 ^ D) {z : ℕ} (closed : G.syndrome z.testBit = 0) (ne : G.observables z.testBit ≠ 0) (size : many G.length z.testBit = 2 * h)
    (pos : 0 < h) (hu : 0 ≤ u) (le : u ≤ 1) :
    Derives (same u (single (outputs G D))) D C words (fun r => Tie G D z r ∧ r.errors.count = k) .le (ways G.length h k * (u ^ k * (1 - u) ^ (G.length - k))) := by
  classical
  have len : (outputs G D).length = G.length := List.length_map _
  have fair : Fair (same u (single (outputs G D))) := same_fair single_size hu (by push_cast; linarith)
  have flips := flips_closed dets closed
  have even : many (outputs G D).length z.testBit = 2 * h := by rw [len, size]
  have m : middle G.length z = h := by rw [middle, size, Nat.mul_div_cancel_left _ (by decide)]
  set q := u ^ k * (1 - u) ^ (G.length - k) with hq
  have q0 : 0 ≤ q := mul_nonneg (pow_nonneg hu _) (pow_nonneg (sub_nonneg.2 le) _)
  have hits (a : ℕ) (hk : a ≤ k) : ℙ (same u (single (outputs G D))) (fun T => T.hits z.testBit = a ∧ T.count = k) = ((2 * h).choose a * (G.length - 2 * h).choose (k - a) : ℕ) * q := by
    rw [prob_hits z.testBit hk, len, size]
  -- more than half
  have more : Derives (same u (single (outputs G D))) D C words (fun r => ∃ j ∈ (List.range (k + 1)).filter fun j => Nat.blt h j, r.errors.hits z.testBit = j ∧ r.errors.count = k) .le (larger G.length h k * q) := by
    refine .upper (by simp) (fun _ => id) (.any (f := fun j => ((2 * h).choose j * (G.length - 2 * h).choose (k - j) : ℕ) * q) fun j hj => ?_) (le_of_eq ?_)
    · have hj : j ≤ k := Nat.lt_succ_iff.1 (List.mem_range.1 (List.mem_filter.1 hj).1)
      exact .upper (s := .eq) (by simp) (fun _ => id) (.sum fun T => T.hits z.testBit = j ∧ T.count = k) (le_of_eq (hits j hj))
    · rw [larger, Nat.cast_list_sum, List.map_map, ← List.sum_map_mul_right]; rfl
  by_cases enough : h ≤ k
  · -- just half
    have just : Derives (same u (single (outputs G D))) D C words (fun r => (r.errors.hits z.testBit = h ∧ r.errors.count = k) ∧ r.out = some (r.errors.logical D ^^^ G.observables z.testBit)) .le
        (halved G.length h k * q) := by
      have top : Derives (same u (single (outputs G D))) D C words (fun r => r.errors.hits z.testBit = h ∧ r.errors.count = k) .le (ℙ (same u (single (outputs G D))) fun T => T.hits z.testBit = h ∧ T.count = k) :=
        .upper (s := .eq) (by simp) (fun _ => id) (.sum fun T => T.hits z.testBit = h ∧ T.count = k) le_rfl
      refine .upper (by simp) (fun _ => id) (.minus top (.pairs fair (A := fun T => T.hits z.testBit = h ∧ T.count = k) (turned (outputs G D) z.testBit) fun T hT is => ?_)) (le_of_eq ?_)
      · obtain ⟨h1, h2, h3, h4, h5, h6⟩ := turned_half (D := D) flips even hT is.1
        refine ⟨h1, ⟨h4, h5.trans is.2⟩, turned_twice hT, h2, h6, fun c => ?_⟩
        by_cases hc : c = some (T.logical D ^^^ G.observables z.testBit)
        · refine .inr ⟨⟨h4, h5.trans is.2⟩, fun e => ?_⟩
          have e : c = some ((turned (outputs G D) z.testBit T).logical D ^^^ G.observables z.testBit) := e
          rw [hc, h3] at e
          exact xor_ne ne (Option.some.inj e)
        · exact .inl ⟨is, hc⟩
      · have two : ((2 * h).choose h : ℝ) = 2 * ((2 * h).choose h / 2 : ℕ) := by exact_mod_cast (two_halves pos).symm
        rw [hits h enough, halved, if_pos enough, Nat.cast_mul, Nat.cast_mul, two]
        ring
    refine .upper (by simp) (fun r ⟨tie, hk⟩ => ?_) (.union just more) (by rw [ways]; push_cast; exact le_of_eq (by ring))
    have half : h ≤ r.errors.hits z.testBit := m ▸ tie.1
    have most : r.errors.hits z.testBit ≤ r.errors.count := List.countP_le_length
    rcases Nat.eq_or_lt_of_le half with e | less
    · exact .inl ⟨⟨e.symm, hk⟩, tie.2⟩
    · exact .inr ⟨_, List.mem_filter.2 ⟨List.mem_range.2 (by omega), by rw [Nat.blt_eq]; exact less⟩, rfl, hk⟩
  · refine .upper (by simp) (fun r ⟨tie, hk⟩ => ?_) more (by rw [ways]; push_cast; nlinarith [Nat.cast_nonneg (α := ℝ) (halved G.length h k)])
    have half : h ≤ r.errors.hits z.testBit := m ▸ tie.1
    have most : r.errors.hits z.testBit ≤ r.errors.count := List.countP_le_length
    omega

/-- **H-union** over all `z` -/
theorem Cycles.tie_at (S : Cycles G K first many' F) (dets : ∀ e ∈ G, e.dets < 2 ^ D) (hu : 0 ≤ u) (le : u ≤ 1) :
    Derives (same u (single (outputs G D))) D C words (fun r => (∃ z ∈ F, Tie G D z r) ∧ r.errors.count = k) .le
      (((List.range many'.length).map fun i => many'.getD i 0 * ways G.length (first + i) k).sum * (u ^ k * (1 - u) ^ (G.length - k))) := by
  rw [← S.sizes fun h => ways G.length h k]
  refine .upper (by simp) (A := fun r => ∃ z ∈ F, Tie G D z r ∧ r.errors.count = k) (fun r ⟨⟨z, hz, tie⟩, hk⟩ => ⟨z, hz, tie, hk⟩) (.any (f := fun z => (ways G.length (middle G.length z) k : ℝ) * (u ^ k * (1 - u) ^ (G.length - k))) fun z hz => ?_) (le_of_eq ?_)
  · obtain ⟨a, b, c, d⟩ := S.each z hz
    exact .tie_at dets a b c d hu le
  · rw [Nat.cast_list_sum, List.map_map, ← List.sum_map_mul_right]; rfl

/-- **H-promise and H-union, at most**: a decoder of a smallest set, and `k` errors -/
theorem Derives.cycles_most (answer : ∀ T, Possible (same u (single (outputs G D))) T → T.count = k → Answer D C words T (Smallest G (T.syndrome D)))
    (dets : ∀ e ∈ G, e.dets < 2 ^ D) (S : Cycles G K first many' F) (few : k ≤ K) (hu : 0 ≤ u) (le : u ≤ 1) {B : Run → Prop} (same' : ∀ T c, c = T.logical D → ¬ B ⟨T, some c⟩) :
    Derives (same u (single (outputs G D))) D C words (fun r => B r ∧ r.errors.count = k) .le
      (((List.range many'.length).map fun i => many'.getD i 0 * ways G.length (first + i) k).sum * (u ^ k * (1 - u) ^ (G.length - k))) := by
  have outside : Derives (same u (single (outputs G D))) D C words (fun r => r.errors.count = k ∧ ¬ (¬ B r ∨ ∃ z ∈ F, Tie G D z r)) .le 0 :=
    .sure (A := fun T => T.count = k) (B := fun r => ¬ B r ∨ ∃ z ∈ F, Tie G D z r) fun T hT size => (answer T hT size).weaken fun c h =>
      (Smallest.cycle dets S hT (size.trans_le few) h).imp_left (same' T c)
  refine .upper (by simp) (fun r ⟨hb, size⟩ => ?_) (.union (S.tie_at (k := k) dets hu le) outside) (add_zero _).le
  by_cases t : ∃ z ∈ F, Tie G D z r
  · exact .inl ⟨t, size⟩
  · exact .inr ⟨size, fun h => h.elim (· hb) t⟩

/-- **H-twins, at least**: for every decoder, if the sets `z` of the list have `2·h` errors and none in common, and `T` has less than `2·h` errors. So it has half of at most one of them. -/
theorem Derives.cycles_least (dets : ∀ e ∈ G, e.dets < 2 ^ D) {Z : List ℕ} (each : ∀ z ∈ Z, G.syndrome z.testBit = 0 ∧ G.observables z.testBit ≠ 0 ∧ many G.length z.testBit = 2 * h)
    (once : Z.Nodup) (apart : ∀ y ∈ Z, ∀ z ∈ Z, y ≠ z → y &&& z = 0) (enough : h ≤ k) (less : k < 2 * h) (hu : 0 ≤ u) (le : u ≤ 1) {B : Run → Prop}
    (twin : ∀ T S, Possible (same u (single (outputs G D))) T → Possible (same u (single (outputs G D))) S → T.logical D ≠ S.logical D → ∀ c, B ⟨T, c⟩ ∨ B ⟨S, c⟩) :
    Derives (same u (single (outputs G D))) D C words (fun r => B r ∧ r.errors.count = k) .ge ((Z.length * halved G.length h k : ℕ) * (u ^ k * (1 - u) ^ (G.length - k))) := by
  classical
  have len : (outputs G D).length = G.length := List.length_map _
  have fair : Fair (same u (single (outputs G D))) := same_fair single_size hu (by push_cast; linarith)
  have only (T : Happened) (hk : T.count = k) (y : ℕ) (hy : y ∈ Z) (z : ℕ) (hz : z ∈ Z) (a : T.hits y.testBit = h) (b : T.hits z.testBit = h) : y = z := by
    by_contra ne
    have := hits_apart T (z := y.testBit) (z' := z.testBit) fun j hj => by
      have := congrArg (Nat.testBit · j) (apart y hy z hz ne)
      simpa [Nat.testBit_and, hj] using this
    omega
  let π (T : Happened) : Happened := if some : ∃ z ∈ Z, T.hits z.testBit = h then turned (outputs G D) some.choose.testBit T else T
  have turn (T : Happened) (hk : T.count = k) (z : ℕ) (hz : z ∈ Z) (half : T.hits z.testBit = h) : π T = turned (outputs G D) z.testBit T := by
    have some : ∃ z ∈ Z, T.hits z.testBit = h := ⟨z, hz, half⟩
    show (if some : ∃ z ∈ Z, T.hits z.testBit = h then turned (outputs G D) some.choose.testBit T else T) = _
    rw [dif_pos some, only T hk _ some.choose_spec.1 z hz some.choose_spec.2 half]
  have rule : Derives (same u (single (outputs G D))) D C words (fun r => B r ∧ r.errors.count = k) .ge (ℙ (same u (single (outputs G D))) (fun T => ∃ z ∈ Z, T.hits z.testBit = h ∧ T.count = k) / 2) := by
    refine .pairs fair π fun T hT ⟨z, hz, half, hk⟩ => ?_
    obtain ⟨closed, ne, size⟩ := each z hz
    obtain ⟨h1, h2, h3, h4, h5, h6⟩ := turned_half (D := D) (flips_closed dets closed) (by rw [len, size]) hT half
    have now := h5.trans hk
    rw [turn T hk z hz half]
    refine ⟨h1, ⟨z, hz, h4, now⟩, by rw [turn _ now z hz h4]; exact turned_twice hT, h2, h6, fun c => ?_⟩
    exact (twin _ _ hT h1 (by rw [h3]; exact xor_ne ne) c).imp (⟨·, hk⟩) (⟨·, now⟩)
  refine .lower (by simp) (fun _ => id) rule (le_of_eq ?_)
  rw [prob_exclusive once fun y hy z hz T _ a b => only T a.2 y hy z hz a.1 b.1]
  have pos : 0 < h := by omega
  have value : ∀ z ∈ Z, ℙ (same u (single (outputs G D))) (fun T => T.hits z.testBit = h ∧ T.count = k) = 2 * (halved G.length h k : ℝ) * (u ^ k * (1 - u) ^ (G.length - k)) := fun z hz => by
    have two : ((2 * h).choose h : ℝ) = 2 * ((2 * h).choose h / 2 : ℕ) := by exact_mod_cast (two_halves pos).symm
    rw [prob_hits z.testBit enough, len, (each z hz).2.2, halved, if_pos enough, Nat.cast_mul, Nat.cast_mul, two]
    ring
  rw [List.map_congr_left value, List.map_const', List.sum_replicate, nsmul_eq_mul]
  push_cast; ring

/-! ## The kernel finds them -/

/-- **A part that flips a logical operator** is in the list of the search. -/
theorem closed_flips {near : List (List ℕ)} (dets : ∀ e ∈ G, e.dets < 2 ^ D) (table : Near near G G.length D = true) (small : ∀ x, G.syndrome x < 2 ^ D) :
    ∀ (N : ℕ) (x : ℕ → Bool), many G.length x ≤ N → G.syndrome x = 0 → many G.length x ≤ k + 1 → G.observables x ≠ 0 →
      ∃ y ∈ closedSets near G G.length k, G.observables y.testBit ≠ 0 ∧ G.syndrome y.testBit = 0 ∧ ∀ j < G.length, y.testBit j = true → x j = true := by
  have len : (outputs G D).length = G.length := List.length_map _
  have same {x y : ℕ → Bool} (h : ∀ j < G.length, x j = y j) : G.observables x = G.observables y ∧ G.syndrome x = G.syndrome y := by
    rw [← (outputs_flip (x := x) dets).2, ← (outputs_flip (x := y) dets).2, ← (outputs_flip (x := x) dets).1, ← (outputs_flip (x := y) dets).1,
      flipsAt_congr fun j hj => h j (by rwa [len] at hj)]
    exact ⟨rfl, rfl⟩
  have zero {x : ℕ → Bool} (h : ∀ j < G.length, x j = false) : G.observables x = 0 := by
    rw [← (outputs_flip (x := x) dets).2, flipsAt_congr (y := fun _ => false) fun j hj => h j (by rwa [len] at hj), flipsAt_none, Nat.zero_div]
  intro N
  induction N with
  | zero => intro x size _ _ ne; exact absurd (zero (size_zero (Nat.le_zero.1 size))) ne
  | succ N ih =>
    intro x size closed short ne
    have some : ∃ i < G.length, x i = true := by
      by_contra none
      push Not at none
      exact ne (zero fun j hj => by simpa using none j hj)
    obtain ⟨y, hy, w, rfl, h2, h3, i, hi, h4⟩ := closed_part table small closed short some
    have low : ∀ j < G.length, (state G w).testBit j = w j := fun j hj => state_low hj
    by_cases flips : G.observables w = 0
    · -- this part flips nothing, so the rest does
      have rest : many G.length (fun j => x j ^^ w j) + many G.length w = many G.length x := by
        have := (@size_xor G.length x w).1
        have e : many G.length (fun j => x j && w j) = many G.length w := size_congr fun j hj => by
          have := h3 j hj
          cases hw : w j <;> cases hz : x j <;> simp_all
        omega
      have one : 1 ≤ many G.length w := by have := size_without (n := G.length) (x := w) hi h4; omega
      obtain ⟨y', hy', a, b, part⟩ := ih (fun j => x j ^^ w j) (by omega) (by rw [Graph.syndrome_xor, closed, h2]; rfl) (by omega)
        (by rw [Graph.observables_xor, flips, Nat.xor_zero]; exact ne)
      refine ⟨y', hy', a, b, fun j hj is => ?_⟩
      have := part j hj is
      have := h3 j hj
      cases hw : w j <;> cases hz : x j <;> simp_all
    · exact ⟨_, hy, by rwa [(same low).1], by rw [(same low).2, h2], fun j hj is => h3 j hj (by rwa [low j hj] at is)⟩

/-- What a set of errors is: 0 if it flips nothing, `i + 1` if it flips a logical operator and no check and has `2·(first + i)` errors, and `s + 1` for all others -/
def kindAt (V : List ℕ) (D first s y : ℕ) : ℕ :=
  if flipBits V y = 0 then 0 else if flipBits V y % 2 ^ D = 0 ∧ manyBits V.length y = 2 * (manyBits V.length y / 2) ∧ first ≤ manyBits V.length y / 2 ∧ manyBits V.length y / 2 < first + s
    then manyBits V.length y / 2 - first + 1 else s + 1
/-- One number for all of them: the kinds are the digits. -/
def digitAt (B kind : ℕ) : ℕ := match kind with | 0 => 0 | i + 1 => B ^ i

/-- The digits of a number -/
theorem digits_unique {B : ℕ} : ∀ {s : ℕ} {c m : ℕ → ℕ}, (∀ i < s, c i < B) → (∀ i < s, m i < B) → ∑ i ∈ Finset.range s, c i * B ^ i = ∑ i ∈ Finset.range s, m i * B ^ i →
    ∀ i < s, c i = m i := by
  intro s
  induction s with
  | zero => intro c m _ _ _ i hi; omega
  | succ s ih =>
    intro c m hc hm sum i hi
    have e (c : ℕ → ℕ) : ∑ i ∈ Finset.range (s + 1), c i * B ^ i = B * (∑ i ∈ Finset.range s, c (i + 1) * B ^ i) + c 0 := by
      rw [Finset.sum_range_succ', Finset.mul_sum, pow_zero, Nat.mul_one]
      congr 1
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [e, e] at sum
    have pos : 0 < B := (Nat.zero_le _).trans_lt (hc 0 (Nat.succ_pos s))
    have first : c 0 = m 0 := by
      have := congrArg (· % B) sum
      simpa only [Nat.mul_add_mod, Nat.mod_eq_of_lt (hc 0 (Nat.succ_pos s)), Nat.mod_eq_of_lt (hm 0 (Nat.succ_pos s))] using this
    have rest := Nat.eq_of_mul_eq_mul_left pos (Nat.add_right_cancel (first ▸ sum))
    cases i with
    | zero => exact first
    | succ i => exact ih (c := fun i => c (i + 1)) (m := fun i => m (i + 1)) (fun i hi => hc _ (by omega)) (fun i hi => hm _ (by omega)) rest i (by omega)

theorem sum_digits {B s : ℕ} {kind : ℕ → ℕ} : ∀ {l : List ℕ}, (∀ y ∈ l, kind y ≤ s + 1) →
    (l.map fun y => digitAt B (kind y)).sum = ∑ i ∈ Finset.range (s + 1), l.countP (fun y => kind y == i + 1) * B ^ i := by
  intro l
  induction l with
  | nil => intro _; simp
  | cons y l ih =>
    intro most
    rw [List.map_cons, List.sum_cons, ih fun x hx => most x (List.mem_cons_of_mem _ hx)]
    simp only [List.countP_cons, Nat.add_mul, Finset.sum_add_distrib]
    rw [Nat.add_comm]
    congr 1
    have := most y List.mem_cons_self
    cases h : kind y with
    | zero => rw [digitAt]; exact (Finset.sum_eq_zero fun i _ => by simp).symm
    | succ j =>
      rw [digitAt, Finset.sum_eq_single j]
      · simp
      · intro i _ ne; simp [Ne.symm ne]
      · intro no; exact absurd (Finset.mem_range.2 (by omega)) no

/-- The kinds of all sets that the kernel has found -/
theorem sums_by_kind {s : ℕ} {kind : ℕ → ℕ} (f : ℕ → ℕ) : ∀ (l : List ℕ), (∀ y ∈ l, kind y ≤ s) →
    ((l.filter fun y => kind y != 0).map fun y => f (kind y - 1)).sum = ((List.range s).map fun i => l.countP (fun y => kind y == i + 1) * f i).sum := by
  intro l
  induction l with
  | nil => intro _; simp
  | cons y l ih =>
    intro most
    have rest := ih fun x hx => most x (List.mem_cons_of_mem _ hx)
    have := most y List.mem_cons_self
    simp only [List.countP_cons, Nat.add_mul, List.sum_map_add]
    rw [← rest]
    cases h : kind y with
    | zero => simp [h]
    | succ j =>
      have one : ((List.range s).map fun i => (if (j + 1 == i + 1) = true then 1 else 0) * f i).sum = f j := by
        rw [← list_sum' s, Finset.sum_eq_single j]
        · simp
        · intro i _ ne; simp [Ne.symm ne]
        · intro no; exact absurd (Finset.mem_range.2 (by omega)) no
      rw [one, List.filter_cons, if_pos (by rw [h]; rfl), List.map_cons, List.sum_cons, h, Nat.add_sub_cancel, Nat.add_comm]
  where list_sum' (n : ℕ) {f : ℕ → ℕ} : ∑ i ∈ Finset.range n, f i = ((List.range n).map f).sum := (list_sum n f).symm

/-- **All small sets, counted by the kernel** -/
theorem Cycles.of_search {near : List (List ℕ)} {V : List ℕ} (is : V = outputs G D) (dets : ∀ e ∈ G, e.dets < 2 ^ D) (table : Near near G G.length D = true) (hk : k + 1 = 2 * K)
    (room : K < 2 * first) (pos : 0 < first) {B w r : ℕ} (li : light near G.length D w r = true) (r0 : 0 < r) (short : G.length * r ^ k < B) (digits : (many'.all fun a => Nat.blt a B) = true)
    (sum : Portion near G G.length k (fun y => digitAt B (kindAt V D first many'.length y)) 0 G.length ((List.range many'.length).map fun i => many'.getD i 0 * B ^ i).sum) :
    Cycles G K first many' ((closedSets near G G.length k).filter fun y => kindAt V D first many'.length y != 0) := by
  subst is
  have len : (outputs G D).length = G.length := List.length_map _
  set l := closedSets near G G.length k with hl
  set s := many'.length with hs
  set kind := kindAt (outputs G D) D first s with hkind
  have le : ∀ y, kind y ≤ s + 1 := fun y => by rw [hkind]; unfold kindAt; split_ifs <;> omega
  -- the list is not long
  have few : l.length < B := by
    have : ∀ l : List ℕ, (l.flatMap fun i => search near G.length k (mark G G.length i) (2 ^ (i + 1) - 1)).length ≤ l.length * r ^ k := by
      intro l
      induction l with
      | nil => simp
      | cons i l ih =>
        rw [List.flatMap_cons, List.length_append, List.length_cons, Nat.add_mul, Nat.one_mul]
        have := search_short (n := G.length) (light_rows li).2 r0 k (mark G G.length i) (2 ^ (i + 1) - 1)
        omega
    exact (this _).trans_lt (by rwa [List.length_range])
  have total : (l.map fun y => digitAt B (kind y)).sum = ((List.range s).map fun i => many'.getD i 0 * B ^ i).sum := by
    have sum := sum
    unfold Portion at sum
    rw [Nat.sub_zero, ← List.range_eq_range'] at sum
    exact sum
  have B0 : 0 < B := (Nat.zero_le _).trans_lt few
  -- its digits
  have counts := digits_unique (B := B) (s := s + 1) (c := fun i => l.countP fun y => kind y == i + 1) (m := fun i => many'.getD i 0) (fun i _ => List.countP_le_length.trans_lt few)
    (fun i _ => by
      show many'.getD i 0 < B
      rw [List.getD_eq_getElem?_getD]
      cases h : many'[i]? with
      | none => exact B0
      | some a => simpa using List.all_eq_true.1 digits a (List.mem_of_getElem? h))
    (by
      rw [← sum_digits fun y _ => le y, total, list_sum, Finset.sum_range_succ]
      simp [hs])
  have good : ∀ y ∈ l, kind y ≤ s := fun y hy => by
    by_contra no
    have e : kind y = s + 1 := by have := le y; omega
    have zero := counts s (Nat.lt_succ_self s)
    simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_none (show many'.length ≤ s from le_rfl), Option.getD_none] at zero
    have := List.countP_eq_zero.1 zero y hy
    exact this (by rw [e]; exact beq_self_eq_true _)
  -- what a set of the list is
  have what : ∀ y ∈ l, kind y ≠ 0 → G.syndrome y.testBit = 0 ∧ G.observables y.testBit ≠ 0 ∧ many G.length y.testBit = 2 * middle G.length y ∧ first ≤ middle G.length y ∧
      kind y - 1 = middle G.length y - first := fun y hy ne => by
    have most := good y hy
    have ⟨e1, e2⟩ := outputs_flip (x := y.testBit) dets
    revert most ne
    rw [hkind]
    simp only [kindAt, flipBits_eq, manyBits_eq, len, middle]
    split_ifs with h1 h2
    · intro h _; exact absurd rfl h
    · intro _ _
      obtain ⟨a, b, c, d⟩ := h2
      rw [e1] at a
      refine ⟨a, fun zero => h1 ?_, b, c, by omega⟩
      have := Nat.mod_add_div (flipsAt (outputs G D) y.testBit) (2 ^ D)
      rw [e1, e2, a, zero] at this; simpa using this.symm
    · intro _ h; omega
  have flips : ∀ y ∈ l, G.observables y.testBit ≠ 0 → kind y ≠ 0 := fun y _ ne zero => ne (by
    revert zero
    rw [hkind]
    simp only [kindAt, flipBits_eq]
    split_ifs with h1 h2
    · intro _; rw [← (outputs_flip (x := y.testBit) dets).2, h1, Nat.zero_div]
    · exact False.elim
    · exact False.elim)
  have low : ∀ x, G.syndrome x < 2 ^ D := fun x => by rw [← (outputs_flip (x := x) dets).1]; exact Nat.mod_lt _ (by positivity)
  refine ⟨fun x closed ne small => ?_, fun z hz => ?_, fun f => ?_⟩
  · obtain ⟨y, hy, a, b, part⟩ := closed_flips (k := k) dets table low _ x le_rfl closed (by omega) ne
    refine ⟨y, List.mem_filter.2 ⟨hy, by simpa using flips y hy a⟩, part, ?_⟩
    -- the rest has no room for another one
    by_contra other
    have ne' : G.observables (fun j => x j ^^ y.testBit j) ≠ 0 := fun h => other (by
      rw [Graph.observables_xor] at h
      have e := congrArg (G.observables x ^^^ ·) h
      simpa only [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor, Nat.xor_zero] using e)
    have rest : many G.length (fun j => x j ^^ y.testBit j) + many G.length y.testBit = many G.length x := by
      have := (@size_xor G.length x y.testBit).1
      have e : many G.length (fun j => x j && y.testBit j) = many G.length y.testBit := size_congr fun j hj => by
        have := part j hj
        cases hw : y.testBit j <;> cases hz : x j <;> simp_all
      omega
    obtain ⟨y', hy', a', b', part'⟩ := closed_flips (k := k) dets table low _ (fun j => x j ^^ y.testBit j) le_rfl (by rw [Graph.syndrome_xor, closed, b]; rfl) (by omega) ne'
    obtain ⟨-, -, c, d, -⟩ := what y hy (flips y hy a)
    obtain ⟨-, -, c', d', -⟩ := what y' hy' (flips y' hy' a')
    have := size_mono part'
    omega
  · obtain ⟨hz, kind0⟩ := List.mem_filter.1 hz
    obtain ⟨a, b, c, d, -⟩ := what z hz (by simpa using kind0)
    exact ⟨a, b, c, by omega⟩
  · have e : (l.filter fun y => kind y != 0).map (fun z => f (middle G.length z)) = (l.filter fun y => kind y != 0).map fun y => f (first + (kind y - 1)) := List.map_congr_left fun y hy => by
      obtain ⟨hy, kind0⟩ := List.mem_filter.1 hy
      obtain ⟨-, -, -, d, e⟩ := what y hy (by simpa using kind0)
      rw [e, Nat.add_sub_cancel' d]
    rw [e, sums_by_kind (s := s) (fun i => f (first + i)) l good]
    refine congrArg List.sum (List.map_congr_left fun i hi => ?_)
    exact congrArg (· * f (first + i)) (counts i (by have := List.mem_range.1 hi; omega))

/-- `Z` are sets of `2·first` errors that no check sees and that flip a logical operator, and no two of them have an error in common. -/
structure Apart (G : Graph) (first : ℕ) (Z : List ℕ) : Prop where
  each : ∀ z ∈ Z, G.syndrome z.testBit = 0 ∧ G.observables z.testBit ≠ 0 ∧ many G.length z.testBit = 2 * first
  once : Z.Nodup
  none : ∀ y ∈ Z, ∀ z ∈ Z, y ≠ z → y &&& z = 0

/-- No two numbers of the list have a bit in common, and none has one of `seen`. -/
def noneShared : List ℕ → ℕ → Bool
  | [], _ => true
  | z :: l, seen => Nat.beq (Nat.land z seen) 0 && noneShared l (Nat.lor z seen)

theorem noneShared_right : ∀ {l : List ℕ} {seen : ℕ}, noneShared l seen = true → (∀ z ∈ l, z &&& seen = 0) ∧ l.Pairwise fun y z => y &&& z = 0
  | [], _, _ => ⟨by simp, .nil⟩
  | z :: l, seen, h => by
    simp only [noneShared, Bool.and_eq_true, Nat.beq_eq] at h
    obtain ⟨h1, h2⟩ := noneShared_right h.2
    have h1 (y : ℕ) (hy : y ∈ l) : y &&& z = 0 ∧ y &&& seen = 0 := by
      have h : y &&& (z ||| seen) = 0 := h1 y hy
      rw [Nat.and_or_distrib_left] at h
      refine ⟨Nat.eq_of_testBit_eq fun i => ?_, Nat.eq_of_testBit_eq fun i => ?_⟩ <;>
        · have := congrArg (Nat.testBit · i) h
          simp only [Nat.testBit_or, Nat.zero_testBit, Bool.or_eq_false_iff] at this
          simp only [Nat.zero_testBit, this]
    refine ⟨fun y hy => ?_, List.pairwise_cons.2 ⟨fun y hy => by rw [Nat.and_comm]; exact (h1 y hy).1, h2⟩⟩
    rcases List.mem_cons.1 hy with rfl | hy
    · exact h.1
    · exact (h1 y hy).2

/-- What the kernel looks at -/
def disjoint (V : List ℕ) (D first : ℕ) (Z : List ℕ) : Bool :=
  Z.all (fun z => Nat.beq (flipBits V z % 2 ^ D) 0 && (Nat.blt 0 (flipBits V z) && Nat.beq (manyBits V.length z) (2 * first))) && noneShared Z 0

theorem Apart.of {D first : ℕ} {G : Graph} {Z : List ℕ} (dets : ∀ e ∈ G, e.dets < 2 ^ D) (h : disjoint (outputs G D) D first Z = true) : Apart G first Z := by
  have len : (outputs G D).length = G.length := List.length_map _
  simp only [disjoint, Bool.and_eq_true, List.all_eq_true, Nat.beq_eq, Nat.blt_eq, flipBits_eq, manyBits_eq, len] at h
  obtain ⟨each, shared⟩ := h
  obtain ⟨-, pairs⟩ := noneShared_right shared
  have each' : ∀ z ∈ Z, G.syndrome z.testBit = 0 ∧ G.observables z.testBit ≠ 0 ∧ many G.length z.testBit = 2 * first := fun z hz => by
    obtain ⟨a, b, c⟩ := each z hz
    have ⟨h1, h2⟩ := outputs_flip (x := z.testBit) dets
    rw [h1] at a
    refine ⟨a, fun zero => ?_, c⟩
    have := Nat.mod_add_div (flipsAt (outputs G D) z.testBit) (2 ^ D)
    rw [h1, h2, a, zero] at this
    omega
  have nonzero : ∀ z ∈ Z, z ≠ 0 := by
    rintro z hz rfl
    have := (each 0 hz).2.1
    rw [show (0 : ℕ).testBit = fun _ => false from funext Nat.zero_testBit, flipsAt_none] at this
    exact absurd this (Nat.lt_irrefl 0)
  refine ⟨each', pairs.imp_of_mem fun {y z} hy _ e eq => nonzero y hy (by rw [← eq, Nat.and_self] at e; exact e), fun y hy z hz ne => ?_⟩
  exact List.Pairwise.forall (R := fun a b : ℕ => a &&& b = 0) (fun a b (h : a &&& b = 0) => show b &&& a = 0 by rw [Nat.and_comm]; exact h) pairs hy hz ne
end
end LogicalQ.Noise
