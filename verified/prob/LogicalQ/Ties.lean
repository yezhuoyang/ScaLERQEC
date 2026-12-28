import LogicalQ.Places
import DecoderProof.Fewer
/-!
# Half of a set that flips no detector

Two sets of errors with the same syndrome differ by a set `z` that flips no detector.  A decoder that finds the fewest errors answers `L(T) ⊕ L(z)`
only if at least half of `z` has happened (`Fewest.half` in the library of the decoders).

* `Derives.meets`: at least `k` of the errors in `z` happen with a probability of at most `(|z| choose k)·u^k`.
* `Derives.tie`: at least half of `z` happens, and the answer is `L(T) ⊕ L(z)`.  If just half of it happens, the other half is as likely and has the same
  syndrome, and for one of the two the answer is another one.  So this costs only `(2h − 1 choose h)·u^h` for `|z| = 2·h`, by H-twins and H-minus.
* `Derives.fewest`: the sum over all `z` with at most `2·K` errors, for a decoder that has an answer for `K` errors.  Nothing is run.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open DecoderProof (Graph)

/-! ## Errors at chosen places -/

/-- What the errors at the places `x` flip together. -/
def together : List ℕ → (ℕ → Bool) → ℕ
  | [], _ => 0
  | v :: V, x => (if x 0 then v else 0) ^^^ together V fun j => x (j + 1)

/-- How many of the first `n` places are in `x`. -/
def many : ℕ → (ℕ → Bool) → ℕ
  | 0, _ => 0
  | n + 1, x => (x 0).toNat + many n fun j => x (j + 1)

/-- The errors at the places `x`, where the first place has the number `i`. -/
def chosen : ℕ → List ℕ → (ℕ → Bool) → Happened
  | _, [], _ => {}
  | i, v :: V, x => if x 0 then (chosen (i + 1) V fun j => x (j + 1)).add i 0 v else chosen (i + 1) V fun j => x (j + 1)

/-- Whether an error has happened at this place. -/
def Happened.at (T : Happened) (i : ℕ) : Bool := T.list.any fun e => e.1 == i

/-- How many errors have happened at the places `z`. -/
def Happened.hits (T : Happened) (z : ℕ → Bool) : ℕ := T.list.countP fun e => z e.1

section
variable {V : List ℕ} {x y z : ℕ → Bool} {n i j k : ℕ} {u : ℝ}

theorem xor_four (a b c d : ℕ) : a ^^^ b ^^^ (c ^^^ d) = a ^^^ c ^^^ (b ^^^ d) := Nat.eq_of_testBit_eq fun i => by
  simp only [Nat.testBit_xor]
  cases a.testBit i <;> cases b.testBit i <;> cases c.testBit i <;> cases d.testBit i <;> rfl

theorem together_xor : ∀ {V : List ℕ} {x y : ℕ → Bool}, together V (fun j => x j ^^ y j) = together V x ^^^ together V y := by
  intro V
  induction V with
  | nil => intro x y; simp [together]
  | cons v V ih =>
    intro x y
    have here : (if (x 0 ^^ y 0) = true then v else 0) = (if x 0 = true then v else 0) ^^^ if y 0 = true then v else 0 := by
      cases x 0 <;> cases y 0 <;> simp
    rw [together, together, together, here, ih, xor_four]

theorem together_none : ∀ {V : List ℕ}, together V (fun _ => false) = 0 := by
  intro V
  induction V with
  | nil => rfl
  | cons v V ih => simpa [together] using ih

theorem together_congr : ∀ {V : List ℕ} {x y : ℕ → Bool}, (∀ j < V.length, x j = y j) → together V x = together V y := by
  intro V
  induction V with
  | nil => intro x y _; rfl
  | cons v V ih =>
    intro x y h
    rw [together, together, h 0 (by simp), ih fun j hj => h (j + 1) (by simpa using hj)]

theorem size_congr : ∀ {n : ℕ} {x y : ℕ → Bool}, (∀ j < n, x j = y j) → many n x = many n y := by
  intro n
  induction n with
  | zero => intro x y _; rfl
  | succ n ih => intro x y h; rw [many, many, h 0 (by omega), ih fun j hj => h (j + 1) (by omega)]

theorem size_xor : ∀ {n : ℕ} {x z : ℕ → Bool}, many n (fun j => x j ^^ z j) + 2 * many n (fun j => x j && z j) = many n x + many n z ∧
    many n (fun j => (x j ^^ z j) && z j) + many n (fun j => x j && z j) = many n z := by
  intro n
  induction n with
  | zero => intro x z; exact ⟨rfl, rfl⟩
  | succ n ih =>
    intro x z
    have := @ih (fun j => x (j + 1)) fun j => z (j + 1)
    simp only [many]
    cases x 0 <;> cases z 0 <;> simp <;> omega

/-- Without one of its places a set has one place less. -/
theorem size_without : ∀ {n : ℕ} {x : ℕ → Bool} {a : ℕ}, a < n → x a = true → many n (fun j => x j && !(j == a)) + 1 = many n x := by
  intro n
  induction n with
  | zero => intro x a h; omega
  | succ n ih =>
    intro x a h yes
    cases a with
    | zero => simp [many, yes, Nat.add_comm]
    | succ a =>
      have := @ih (fun j => x (j + 1)) a (by omega) yes
      simp only [many, Nat.reduceBeqDiff] at this ⊢
      simp only [Bool.not_false, Bool.and_true]
      omega

theorem chosen_flips : ∀ {V : List ℕ} {i : ℕ} {x : ℕ → Bool}, (chosen i V x).flips = together V x := by
  intro V
  induction V with
  | nil => intro i x; rfl
  | cons v V ih => intro i x; rw [chosen, together, ← ih (i := i + 1)]; split <;> simp [Happened.add]

theorem chosen_hits : ∀ {V : List ℕ} {i : ℕ} {x z : ℕ → Bool}, (chosen i V x).hits z = many V.length fun j => x j && z (i + j) := by
  intro V
  induction V with
  | nil => intro i x z; rfl
  | cons v V ih =>
    intro i x z
    have next : (fun j => x (j + 1) && z (i + 1 + j)) = fun j => x (j + 1) && z (i + (j + 1)) := by funext j; rw [Nat.add_assoc, Nat.add_comm 1]
    rw [chosen, List.length_cons, many, ← next, ← ih]
    cases h : x 0
    · simp
    · cases l : z i <;> simp [Happened.hits, Happened.add, l, Nat.add_comm]

theorem hits_all {T : Happened} : T.hits (fun _ => true) = T.count := by simp [Happened.hits, Happened.count]

theorem chosen_count : (chosen i V x).count = many V.length x := by rw [← hits_all, chosen_hits]; simp

theorem chosen_congr : ∀ {V : List ℕ} {i : ℕ} {x y : ℕ → Bool}, (∀ j < V.length, x j = y j) → chosen i V x = chosen i V y := by
  intro V
  induction V with
  | nil => intro i x y _; rfl
  | cons v V ih =>
    intro i x y h
    rw [chosen, chosen, h 0 (by simp), ih fun j hj => h (j + 1) (by simpa using hj)]

theorem possible_chosen : ∀ {V : List ℕ} {i : ℕ} {x : ℕ → Bool}, ∃ q, (chosen i V x, q) ∈ everyError i (same u (single V)) := by
  intro V
  induction V with
  | nil => intro i x; exact ⟨1, by simp [chosen, same, single, everyError]⟩
  | cons v V ih =>
    intro i x
    refine mem_single.2 ?_
    rw [chosen]; split
    · exact .inr ⟨_, ih, rfl⟩
    · exact .inl ih

/-- Everything that can happen is a choice of places. -/
theorem chosen_of : ∀ {V : List ℕ} {i : ℕ} {T : Happened}, (∃ q, (T, q) ∈ everyError i (same u (single V))) → ∃ x, T = chosen i V x := by
  intro V
  induction V with
  | nil =>
    rintro i T ⟨q, h⟩
    simp only [same, single, List.map_nil, everyError, List.mem_singleton, Prod.mk.injEq] at h
    exact ⟨fun _ => false, h.1⟩
  | cons v V ih =>
    intro i T h
    rcases mem_single.1 h with h' | ⟨S, h', rfl⟩
    · obtain ⟨x, rfl⟩ := ih h'
      exact ⟨fun j => match j with | 0 => false | j + 1 => x j, rfl⟩
    · obtain ⟨x, rfl⟩ := ih h'
      exact ⟨fun j => match j with | 0 => true | j + 1 => x j, rfl⟩

theorem chosen_at : ∀ {V : List ℕ} {i : ℕ} {x : ℕ → Bool} {j : ℕ}, j < V.length → (chosen i V x).at (i + j) = x j := by
  intro V
  induction V with
  | nil => intro i x j h; simp at h
  | cons v V ih =>
    intro i x j h
    have later : ∀ y : ℕ → Bool, (chosen (i + 1) V y).at i = false := fun y => by
      obtain ⟨q, h⟩ := possible_chosen (u := 0) (V := V) (i := i + 1) (x := y)
      refine List.any_eq_false.2 fun e he => ?_
      have := everyError_first (i + 1) _ h e he
      simp only [beq_iff_eq]; omega
    rw [chosen]
    cases j with
    | zero =>
      cases hx : x 0
      · simpa using later _
      · simp [Happened.at, Happened.add]
    | succ j =>
      have : _ = x (j + 1) := @ih (i + 1) (fun j => x (j + 1)) j (by simpa using h)
      rw [Nat.add_assoc, Nat.add_comm 1] at this
      cases hx : x 0
      · simpa using this
      · rw [if_pos rfl]; exact Eq.trans (by simp [Happened.at, Happened.add]) this

/-- What can happen is the choice of its places. -/
theorem Possible.form {T : Happened} (hT : Possible (same u (single V)) T) : T = chosen 0 V T.at := by
  obtain ⟨x, rfl⟩ := chosen_of hT
  exact chosen_congr fun j hj => by simpa using (chosen_at (i := 0) hj).symm

theorem Possible.hits {T : Happened} (hT : Possible (same u (single V)) T) (z : ℕ → Bool) : T.hits z = many V.length fun j => T.at j && z j := by
  conv_lhs => rw [hT.form, chosen_hits]
  simp only [Nat.zero_add]

theorem Possible.count {T : Happened} (hT : Possible (same u (single V)) T) : T.count = many V.length T.at := by
  conv_lhs => rw [hT.form, chosen_count]

theorem Possible.flips {T : Happened} (hT : Possible (same u (single V)) T) : T.flips = together V T.at := by
  conv_lhs => rw [hT.form, chosen_flips]
end

/-! ## At least `k` of these errors -/

open Classical in
theorem meets_from {u : ℝ} (hu : 0 ≤ u) (le : u ≤ 1) (z : ℕ → Bool) {V : List ℕ} : ∀ i k,
    ((everyError i (same u (single V))).map fun c => if k ≤ c.1.hits z then c.2 else 0).sum ≤ (many V.length fun j => z (i + j)).choose k * u ^ k := by
  induction V with
  | nil => intro i k; cases k <;> simp [same, single, everyError, Happened.hits, many]
  | cons v V ih =>
    intro i k
    have e : same u (single (v :: V)) = [(v, u)] :: same u (single V) := rfl
    have next : (fun j => z (i + 1 + j)) = fun j => z (i + (j + 1)) := by funext j; rw [Nat.add_assoc, Nat.add_comm 1]
    have hits (c : Happened) : (c.add i 0 v).hits z = c.hits z + (z i).toNat := by cases h : z i <;> simp [Happened.hits, Happened.add, h]
    have scaled (r : ℝ) (P : Happened → Prop) [DecidablePred P] (L : List (Happened × ℝ)) :
        (L.map fun c => if P c.1 then r * c.2 else 0).sum = r * (L.map fun c => if P c.1 then c.2 else 0).sum := by
      rw [← List.sum_map_mul_left]; congr 1; exact List.map_congr_left fun c _ => by split_ifs <;> simp
    simp only [e, everyError, List.map_append, List.sum_append, List.map_map, Function.comp_def, List.zipIdx_singleton, List.flatMap_cons, List.flatMap_nil,
      List.append_nil, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero, hits]
    have s1 := scaled (1 - u) (fun c => k ≤ c.hits z) (everyError (i + 1) (same u (single V)))
    have s2 := scaled u (fun c => k ≤ c.hits z + (z i).toNat) (everyError (i + 1) (same u (single V)))
    simp only at s1 s2
    rw [s1, s2, List.length_cons, many, ← next, Nat.add_zero]
    have here := ih (i + 1)
    have hq : 0 ≤ 1 - u := sub_nonneg.2 le
    have first := mul_le_mul_of_nonneg_left (here k) hq
    cases h : z i
    · simp only [Bool.toNat_false, Nat.add_zero, Nat.zero_add]
      have both : ∀ s : ℝ, (1 - u) * s + u * s = s := fun s => by ring
      refine le_trans (le_of_eq (Eq.trans ?_ (both _))) (here k)
      congr!
    · simp only [Bool.toNat_true]
      cases k with
      | zero =>
        have := mul_le_mul_of_nonneg_left (here 0) hu
        simp only [Nat.zero_le, if_true, Nat.choose_zero_right, Nat.cast_one, pow_zero, mul_one] at this first ⊢
        linarith
      | succ k =>
        have := mul_le_mul_of_nonneg_left (here k) hu
        simp only [Nat.add_le_add_iff_right]
        rw [Nat.add_comm 1, Nat.choose_succ_succ, Nat.cast_add]
        have pos : 0 ≤ u * (((many V.length fun j => z (i + 1 + j)).choose (k + 1) : ℝ) * u ^ (k + 1)) := by positivity
        calc _ ≤ (1 - u) * (((many V.length fun j => z (i + 1 + j)).choose (k + 1) : ℝ) * u ^ (k + 1)) +
              u * (((many V.length fun j => z (i + 1 + j)).choose k : ℝ) * u ^ k) := add_le_add first this
          _ ≤ _ := by rw [pow_succ] at pos ⊢; nlinarith

/-- At least `k` of the errors at the places `z` happen. -/
theorem prob_meets {u : ℝ} (hu : 0 ≤ u) (le : u ≤ 1) (z : ℕ → Bool) {V : List ℕ} (k : ℕ) :
    ℙ (same u (single V)) (fun T => k ≤ T.hits z) ≤ (many V.length z).choose k * u ^ k := by
  have := meets_from hu le z (V := V) 0 k
  simp only [Nat.zero_add] at this
  unfold ℙ; convert this

section
variable {D : ℕ} {X : Type} {C : DecoderProof.IR.Decoder X} {words : X} {V : List ℕ} {u : ℝ}

/-- H-sum and H-weaken: at least `k` errors at the places `z`. -/
theorem Derives.meets (hu : 0 ≤ u) (le : u ≤ 1) (z : ℕ → Bool) (k : ℕ) :
    Derives (same u (single V)) D C words (fun r => k ≤ r.errors.hits z) .le ((many V.length z).choose k * u ^ k) :=
  .upper (by simp) (fun _ => id) (.sum fun T => k ≤ T.hits z) (prob_meets hu le z k)

/-- H-union for the members of a list. -/
theorem Derives.any {W : Sources} {α : Type*} {E : α → Run → Prop} {f : α → ℝ} : ∀ {l : List α}, (∀ a ∈ l, Derives W D C words (E a) .le (f a)) →
    Derives W D C words (fun r => ∃ a ∈ l, E a r) .le (l.map f).sum := by
  intro l
  induction l with
  | nil => intro _; exact .upper (A := fun _ => False) (by simp) (by simp) (.sum fun _ => False) (by simp [ℙ])
  | cons a l ih =>
    intro each
    refine .upper (by simp) (fun r h => ?_) (.union (each a (by simp)) (ih fun b hb => each b (by simp [hb]))) (by simp)
    obtain ⟨b, hb, h⟩ := h
    rcases List.mem_cons.1 hb with rfl | hb
    · exact .inl h
    · exact .inr ⟨b, hb, h⟩

/-- The errors `T ⊕ z`. -/
def turned (V : List ℕ) (z : ℕ → Bool) (T : Happened) : Happened := chosen 0 V fun j => T.at j ^^ z j

/-- **H-ties**: `z` has `2·h` errors, and flips an observable and no detector.  At least half of it happens, and the answer is `L(T) ⊕ L(z)`. -/
theorem Derives.tie {z : ℕ → Bool} {o h : ℕ} (closed : together V z = 2 ^ D * o) (ne : o ≠ 0) (even : many V.length z = 2 * h) {a : ℕ}
    (ha : a < V.length) (za : z a = true) (hu : 0 ≤ u) (le : u ≤ 1) :
    Derives (same u (single V)) D C words (fun r => h ≤ r.errors.hits z ∧ r.out = some (r.errors.logical D ^^^ o)) .le ((2 * h - 1).choose h * u ^ h) := by
  have fair : Fair (same u (single V)) := same_fair single_size hu (by push_cast; linarith)
  -- what `T ⊕ z` is
  have can (T : Happened) : Possible (same u (single V)) (turned V z T) := possible_chosen
  have twice {T : Happened} (hT : Possible (same u (single V)) T) : turned V z (turned V z T) = T := by
    conv_rhs => rw [hT.form]
    exact chosen_congr fun j hj => by
      have := chosen_at (i := 0) (x := fun j => T.at j ^^ z j) hj
      rw [Nat.zero_add] at this
      rw [turned, this, Bool.xor_assoc, Bool.xor_self, Bool.xor_false]
  have flips {T : Happened} (hT : Possible (same u (single V)) T) : (turned V z T).flips = T.flips ^^^ 2 ^ D * o := by
    rw [hT.flips, turned, chosen_flips, together_xor, closed]
  have hits {T : Happened} (hT : Possible (same u (single V)) T) : (turned V z T).hits z + T.hits z = 2 * h ∧
      (turned V z T).count + 2 * T.hits z = T.count + 2 * h := by
    have := @size_xor V.length T.at z
    rw [hT.hits, hT.count, turned, chosen_hits, chosen_count, ← even]
    simp only [Nat.zero_add]
    omega
  -- half of it, and the other half
  have top : Derives (same u (single V)) D C words (fun r => h ≤ r.errors.hits z) .le (ℙ (same u (single V)) fun T => h ≤ T.hits z) :=
    .upper (s := .eq) (by simp) (fun _ => id) (.sum fun T => h ≤ T.hits z) le_rfl
  have twins : Derives (same u (single V)) D C words
      (fun r => h ≤ r.errors.hits z ∧ ¬ (r.out = some (r.errors.logical D ^^^ o) ∨ h < r.errors.hits z)) .ge
      (ℙ (same u (single V)) fun T => T.hits z = h ∧ T.at a = true) := by
    refine .partner fair (turned V z) (fun T hT half => ⟨?_, can T, ?_, fun c => ?_⟩) fun S hS => ?_
    · have : (turned V z T).at a = (T.at a ^^ z a) := by simpa using chosen_at (i := 0) (x := fun j => T.at j ^^ z j) ha
      rintro ⟨-, h⟩
      rw [this, half.2, za] at h
      cases h
    · rw [Happened.syndrome, flips hT, Nat.xor_mod_two_pow, Nat.mul_mod_right, Nat.xor_zero]; rfl
    · have := hits hT
      have l : (turned V z T).logical D = T.logical D ^^^ o := by
        rw [Happened.logical, flips hT, Nat.xor_div_two_pow, Nat.mul_div_cancel_left _ (by positivity)]; rfl
      have other : T.logical D ^^^ o ≠ T.logical D ^^^ o ^^^ o := fun e => ne (by
        rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] at e
        have e := congrArg (T.logical D ^^^ ·) e
        simpa only [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor] using e)
      by_cases hc : c = some (T.logical D ^^^ o)
      · refine .inr ⟨by show h ≤ (turned V z T).hits z; omega, ?_⟩
        rintro (e | e)
        · have e : c = some ((turned V z T).logical D ^^^ o) := e
          rw [hc, l] at e
          exact other (Option.some.inj e)
        · have e : h < (turned V z T).hits z := e
          omega
      · exact .inl ⟨half.1.ge, by rintro (e | e); exacts [hc e, absurd e (by show ¬ h < T.hits z; omega)]⟩
    · by_cases some : ∃ T, Possible (same u (single V)) T ∧ (T.hits z = h ∧ T.at a = true) ∧ turned V z T = S
      · obtain ⟨T, hT, half, rfl⟩ := some
        refine (prob_mono fair (B := (· = T)) fun R hR e => by rw [← twice hR, e.2, twice hT]).trans (le_of_eq ?_)
        rw [prob_this single_size hT, prob_this single_size (can T)]
        have := (hits hT).2
        congr 1; omega
      · have zero : ℙ (same u (single V)) (fun _ => False) = 0 := by simp [ℙ]
        refine (prob_mono fair (B := fun _ => False) fun T hT e => some ⟨T, hT, e⟩).trans (zero.le.trans ?_)
        rw [← zero]; exact prob_mono fair fun _ _ => False.elim
  refine .upper (by simp) (fun r hr => ⟨hr.1, .inl hr.2⟩) (.minus top twins) ?_
  -- the numbers: without `a` there are `2·h − 1` places
  have less := prob_meets hu le (fun j => z j && !(j == a)) (V := V) h
  rw [show many V.length (fun j => z j && !(j == a)) = 2 * h - 1 by have := size_without ha za; omega] at less
  have parts : ℙ (same u (single V)) (fun T => h ≤ T.hits z) ≤ ℙ (same u (single V)) (fun T => T.hits z = h ∧ T.at a = true) +
      ℙ (same u (single V)) fun T => h ≤ T.hits fun j => z j && !(j == a) := by
    refine (prob_mono fair fun T hT some => ?_).trans (prob_or fair _ _)
    by_cases here : T.at a = true
    · have : many V.length (fun j => (T.at j && z j) && !(j == a)) + 1 = many V.length fun j => T.at j && z j := size_without ha (by simp [here, za])
      have e : T.hits (fun j => z j && !(j == a)) + 1 = T.hits z := by
        rw [hT.hits, hT.hits, ← this]
        congr 2; funext j; exact (Bool.and_assoc ..).symm
      by_cases just : T.hits z = h
      · exact .inl ⟨just, here⟩
      · exact .inr (by omega)
    · refine .inr (some.trans (le_of_eq ?_))
      rw [hT.hits, hT.hits]
      refine size_congr fun j _ => ?_
      by_cases l : j = a
      · rw [l, Bool.eq_false_iff.2 here]; rfl
      · show (T.at j && z j) = (T.at j && (z j && !(j == a)))
        rw [beq_eq_false_iff_ne.2 l]; simp only [Bool.not_false, Bool.and_true]
  linarith
end
end LogicalQ.Noise
