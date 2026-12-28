import LogicalQ.Risk
import LogicalQ.Decoded
/-!
# The same noise at every place

The rules of `Risk.lean` for noise that is the same at `n` places: at each of them one of `m` errors happens, each with the probability `u`, or nothing.

* `Answer.of_right`: the promise of a decoder about the errors of its graph gives the triples that H-promise asks for.
* `Derives.partner`, `Derives.half`, `Derives.groups`: H-twins, if every error has one twin, such as the errors at all other places.
* `Model.SeesWith.derived`: by Born's rule, what is derived is true for the logical error rate of the circuit.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open DecoderProof (Graph)

/-- At each place one of these errors, each with the probability `u`, or nothing. -/
def same (u : ℝ) (U : List (List ℕ)) : Sources := U.map fun l => l.map fun v => (v, u)

theorem same_fair {u : ℝ} {U : List (List ℕ)} {m : ℕ} (size : ∀ l ∈ U, l.length = m) (hu : 0 ≤ u) (hq : 0 ≤ 1 - m * u) : Fair (same u U) := by
  intro l hl
  obtain ⟨l, h, rfl⟩ := List.mem_map.1 hl
  refine ⟨fun x hx => by obtain ⟨v, -, rfl⟩ := List.mem_map.1 hx; exact hu, ?_⟩
  simp only [List.map_map, Function.comp_def, List.map_const', List.sum_replicate, size l h, nsmul_eq_mul]
  linarith

/-- How many errors there are and what they flip, and how likely this is: the cases of `everyCase`. -/
theorem everyError_same (u : ℝ) {m : ℕ} {U : List (List ℕ)} (size : ∀ l ∈ U, l.length = m) : ∀ i,
    (everyError i (same u U)).map (fun c => ((c.1.count, c.1.flips), c.2)) = (everyCase U).map fun c => (c, chance u (1 - m * u) U.length c.1) := by
  induction U with
  | nil => intro i; simp [same, everyError, everyCase, chance, Happened.count]
  | cons l U ih =>
    intro i
    simp only [List.mem_cons, forall_eq_or_imp] at size
    have ih := ih size.2 (i + 1)
    have le := everyCase_le (U := U)
    have total : ((l.map fun v => (v, u)).map (·.2)).sum = m * u := by simp [Function.comp_def, size.1]
    have e : same u (l :: U) = (l.map fun v => (v, u)) :: same u U := rfl
    rw [e, everyError, total, everyCase, List.map_append, List.map_append]
    congr 1
    · have := congrArg (List.map fun x : (ℕ × ℕ) × ℝ => (x.1, (1 - m * u) * x.2)) ih
      simp only [List.map_map, Function.comp_def] at this ⊢
      rw [this]
      refine List.map_congr_left fun c hc => ?_
      rw [chance, chance, List.length_cons, Nat.succ_sub (le c hc), pow_succ]; congr 1; ring
    · rw [List.map_flatMap, List.map_flatMap, List.zipIdx_map, List.flatMap_map]
      conv_rhs => rw [← List.zipIdx_map_fst 0 l, List.flatMap_map]
      refine List.flatMap_congr fun x _ => ?_
      have := congrArg (List.map fun y : (ℕ × ℕ) × ℝ => ((y.1.1 + 1, y.1.2 ^^^ x.1), u * y.2)) ih
      simp only [List.map_map, Function.comp_def] at this ⊢
      have count (c : Happened) : (c.add i x.2 x.1).count = c.count + 1 := by simp [Happened.count, Happened.add]
      simp only [Prod.map_fst, Prod.map_snd, id, count]
      refine Eq.trans (List.map_congr_left fun c _ => ?_) (this.trans (List.map_congr_left fun c _ => ?_))
      · simp [Happened.add, Nat.xor_comm]
      · rw [chance, chance, List.length_cons, Nat.add_sub_add_right, pow_succ]; congr 1; ring

section
variable {u : ℝ} {m : ℕ} {U : List (List ℕ)} (size : ∀ l ∈ U, l.length = m)
include size

theorem Possible.case {T : Happened} (h : Possible (same u U) T) : (T.count, T.flips) ∈ everyCase U := by
  obtain ⟨q, h⟩ := h
  have := List.mem_map_of_mem (f := fun c : Happened × ℝ => ((c.1.count, c.1.flips), c.2)) h
  rw [everyError_same u size] at this
  obtain ⟨c, hc, e⟩ := List.mem_map.1 this
  have e : c = (T.count, T.flips) := congrArg Prod.fst e
  exact e ▸ hc

theorem possible_of {c : ℕ × ℕ} (h : c ∈ everyCase U) : ∃ T, Possible (same u U) T ∧ T.count = c.1 ∧ T.flips = c.2 := by
  have := List.mem_map_of_mem (f := fun c => (c, chance u (1 - m * u) U.length c.1)) h
  rw [← everyError_same u size 0] at this
  obtain ⟨d, hd, e⟩ := List.mem_map.1 this
  have e := congrArg Prod.fst e
  exact ⟨d.1, ⟨d.2, hd⟩, congrArg Prod.fst e, congrArg Prod.snd e⟩

open Classical in
theorem prob_same (A : ℕ × ℕ → Prop) : ℙ (same u U) (fun T => A (T.count, T.flips)) =
    ((everyCase U).map fun c => if A c then chance u (1 - m * u) U.length c.1 else 0).sum := by
  have := congrArg (fun l => (l.map fun x : (ℕ × ℕ) × ℝ => if A x.1 then x.2 else 0).sum) (everyError_same u size 0)
  simpa only [List.map_map, Function.comp_def] using this

/-- **H-sum**: how likely errors at just `k` places are. -/
theorem prob_at (k : ℕ) : ℙ (same u U) (fun T => T.count = k) = U.length.choose k * (m * u) ^ k * (1 - m * u) ^ (U.length - k) := by
  classical
  rw [prob_same size fun c => c.1 = k, ← sum_at u (1 - m * u) size k]
  congr 1; exact List.map_congr_left fun c _ => by split_ifs <;> simp

/-- **H-sum**: how likely errors at more than `t` places are. -/
theorem prob_more (t : ℕ) : ℙ (same u U) (fun T => t < T.count) =
    ∑ k ∈ Finset.Icc (t + 1) U.length, U.length.choose k * (m * u) ^ k * (1 - m * u) ^ (U.length - k) := by
  classical
  rw [prob_same size fun c => t < c.1]
  simp only [← sum_at u (1 - m * u) size]
  have le := everyCase_le (U := U)
  generalize everyCase U = C at le
  induction C with
  | nil => simp
  | cons c C ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at le
    simp only [List.map_cons, List.sum_cons, Finset.sum_add_distrib, ih le.2]
    congr 1
    split_ifs with h
    · rw [Finset.sum_eq_single c.1 (fun k _ hk => by rw [if_neg hk.symm, mul_zero]) fun hk => absurd (Finset.mem_Icc.2 ⟨h, le.1⟩) hk, if_pos rfl, mul_one]
    · exact (Finset.sum_eq_zero fun k hk => by rw [if_neg (by rintro rfl; exact h (Finset.mem_Icc.1 hk).1), mul_zero]).symm
end

/-! ## H-promise -/

/-- What is true for each part of a list with at most `t` errors is true for every choice of them, because an error that is there twice does nothing. -/
theorem lists_of_parts {P : ℕ × ℕ → Prop} {errors : List (ℕ × ℕ)} {t : ℕ} (h : ∀ S : List (ℕ × ℕ), S.Sublist errors → S.length ≤ t → P (flippedBy S)) :
    ∀ (k : ℕ) (S : List (ℕ × ℕ)), S.length = k → k ≤ t → (∀ e ∈ S, e = (0, 0) ∨ e ∈ errors) → P (flippedBy S) := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro S hk ht hS
    by_cases h0 : (0, 0) ∈ S
    · have p := List.perm_cons_erase h0
      have e : flippedBy S = flippedBy (S.erase (0, 0)) := by rw [flippedBy_perm p, flippedBy]; simp
      have len : (S.erase (0, 0)).length + 1 = k := by rw [← hk, p.length_eq, List.length_cons]
      rw [e]
      exact ih _ (by omega) _ rfl (by omega) fun x hx => hS x (List.mem_of_mem_erase hx)
    · by_cases hd : S.Nodup
      · obtain ⟨S', p, s⟩ := (List.subperm_of_subset hd fun e he => (hS e he).resolve_left fun e0 => h0 (e0 ▸ he) : S.Subperm errors)
        rw [← flippedBy_perm p]
        exact h S' s (by rw [p.length_eq, hk]; exact ht)
      · obtain ⟨a, ha⟩ := List.exists_duplicate_iff_not_nodup.2 hd
        obtain ⟨l, p⟩ := (List.duplicate_iff_sublist.1 ha).exists_perm_append
        have e : flippedBy S = flippedBy l := by
          rw [flippedBy_perm p]; simp only [List.cons_append, List.nil_append, flippedBy]
          ext <;> simp only [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
        have len : l.length + 2 = k := by rw [← hk, p.length_eq]; simp
        rw [e]
        exact ih _ (by omega) _ rfl (by omega) fun x hx => hS x (p.mem_iff.2 (by simp [hx]))

section
variable {D : ℕ} {X : Type} {C : DecoderProof.IR.Decoder X} {words : X} {decoder : ℕ → Option ℕ}

/-- **From the promise of a decoder to the premise of H-promise.**  `corrects T | P T` is about the edges of the graph of the decoder.  If each error of the
circuit is one of these edges, then the triple holds for errors at up to `t` places. -/
theorem Answer.of_right {G : Graph} {P : DecoderProof.Choice → Prop} (right : C.Right G P) {t : ℕ} (enough : ∀ x, G.count x ≤ t → P x) {u : ℝ} {m : ℕ}
    {U : List (List ℕ)} (size : ∀ l ∈ U, l.length = m)
    (known : ∀ l ∈ U, ∀ v ∈ l, v = 0 ∨ (v % 2 ^ D, v / 2 ^ D) ∈ G.map fun g => (g.dets, g.obs)) :
    ∀ T, Possible (same u U) T → T.count ≤ t → Answer D C words T (· = T.logical D) := by
  intro T hT few
  obtain ⟨S, h1, h2, h3⟩ := everyCase_from D _ (hT.case size)
  obtain ⟨x, hx, e⟩ := lists_of_parts (P := fun e => ∃ x : DecoderProof.Choice, G.count x ≤ t ∧ e = (G.syndrome x, G.observables x))
    (fun S part len => (choice_of G part).imp fun x h => ⟨h.1.trans_le len, h.2⟩) _
    (S.map fun v => (v % 2 ^ D, v / 2 ^ D)) rfl (by rw [List.length_map, h1]; exact few) fun e he => by
      obtain ⟨v, hv, rfl⟩ := List.mem_map.1 he
      obtain ⟨l, hl, hv⟩ := h2 v hv
      exact (known l hl v hv).imp (by rintro rfl; simp) id
  rw [h3, Prod.mk.injEq] at e
  unfold Answer Happened.syndrome Happened.logical
  rw [e.1, e.2]
  exact C.right_iff.1 right x (enough x hx) words

/-! ## H-twins -/

/-- H-twins, if every error in `A` has one twin, `π T`, which is not in `A`. -/
theorem Derives.partner {W : Sources} (fair : Fair W) {A : Happened → Prop} (π : Happened → Happened)
    (twin : ∀ T, Possible W T → A T → ¬ A (π T) ∧ Possible W (π T) ∧ (π T).syndrome D = T.syndrome D ∧ (π T).logical D ≠ T.logical D)
    (own : ∀ S, Possible W S → ℙ W (fun T => A T ∧ π T = S) ≤ ℙ W (· = S)) : Derives W D C words (Fails D) .ge (ℙ W A) := by
  classical
  have nonneg : ∀ T, 0 ≤ ℙ W (· = T) := fun T => List.sum_nonneg fun x hx => by
    obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hx
    have := everyError_pos fair 0 c hc
    dsimp only; split_ifs <;> simp [this]
  have rule := Derives.twins (D := D) (C := C) (words := words) (W := W) (fun T S => if Possible W T ∧ A T ∧ π T = S then ℙ W (· = T) else 0)
    (fun T S => by dsimp only; split_ifs <;> simp [nonneg])
    (fun T S h => by
      have h := (ite_ne_right_iff.1 h).1
      obtain ⟨-, -, t⟩ := twin T h.1 h.2.1
      exact h.2.2 ▸ t)
    fun E hE => by
      by_cases a : A E
      · have none : ∑ T ∈ possible W, (if Possible W T ∧ A T ∧ π T = E then ℙ W (· = T) else 0) = 0 :=
          Finset.sum_eq_zero fun T _ => if_neg (by rintro ⟨h1, h2, rfl⟩; exact (twin T h1 h2).1 a)
        rw [none, add_zero]
        simp only [hE, a, true_and, Finset.sum_ite_eq]
        split_ifs <;> simp [nonneg]
      · have none : ∑ S ∈ possible W, (if Possible W E ∧ A E ∧ π E = S then ℙ W (· = E) else 0) = 0 :=
          Finset.sum_eq_zero fun S _ => if_neg (by rintro ⟨-, h, -⟩; exact a h)
        rw [none, zero_add]
        refine le_trans (le_of_eq ?_) (own E hE)
        rw [prob_finset]
        refine Finset.sum_congr rfl fun T hT => ?_
        have hT := mem_possible.1 hT
        dsimp only
        by_cases h : A T ∧ π T = E
        · rw [if_pos h, if_pos ⟨hT, h⟩]
        · rw [if_neg h, if_neg (by rintro ⟨-, x⟩; exact h x)]
  refine .lower (by simp) (fun _ => id) rule (le_of_eq ?_)
  rw [prob_finset A]
  refine Finset.sum_congr rfl fun T hT => ?_
  have hT := mem_possible.1 hT
  by_cases a : A T
  · simp [a, hT, mem_possible, (twin T hT a).2.1]
  · simp [a]

/-- The number of a source in the errors of the sources from `i` on is at least `i`. -/
theorem everyError_first {W : Sources} : ∀ i, ∀ c ∈ everyError i W, ∀ e ∈ c.1.list, i ≤ e.1 := by
  induction W with
  | nil => intro i c hc; simp only [everyError, List.mem_singleton] at hc; subst hc; simp
  | cons l W ih =>
    intro i c hc e he
    simp only [everyError, List.mem_append, List.mem_map, List.mem_flatMap] at hc
    rcases hc with ⟨d, hd, rfl⟩ | ⟨x, -, d, hd, rfl⟩
    · exact (Nat.le_succ i).trans (ih (i + 1) d hd e he)
    · rcases List.mem_cons.1 he with rfl | he
      · exact le_rfl
      · exact (Nat.le_succ i).trans (ih (i + 1) d hd e he)

/-- Each set of errors stands only once in the list of all of them. -/
theorem everyError_once {W : Sources} : ∀ i, ((everyError i W).map (·.1)).Nodup := by
  induction W with
  | nil => intro i; simp [everyError]
  | cons l W ih =>
    intro i
    have ih := ih (i + 1)
    have first := everyError_first (W := W) (i + 1)
    rw [everyError, List.map_append, List.map_map, List.map_flatMap]
    refine List.nodup_append.2 ⟨ih, List.nodup_flatMap.2 ⟨fun x _ => ?_, ?_⟩, ?_⟩
    · rw [List.map_map]
      have : ((fun c : Happened × ℝ => c.1) ∘ fun c : Happened × ℝ => (c.1.add i x.2 x.1.1, x.1.2 * c.2)) = (Happened.add i x.2 x.1.1) ∘ (·.1) := rfl
      rw [this, ← List.map_map]
      refine ih.map fun S T h => ?_
      simp only [Happened.add, Happened.mk.injEq, List.cons.injEq, true_and] at h
      refine Happened.ext h.1 ?_
      simpa [← Nat.xor_assoc] using congrArg (x.1.1 ^^^ ·) h.2
    · have : (l.zipIdx.map (·.2)).Pairwise (· ≠ ·) := by rw [List.zipIdx_map_snd]; exact List.nodup_range'
      refine (List.pairwise_map.1 this).imp fun {x y} h => ?_
      rw [Function.onFun, List.disjoint_left]
      simp only [List.map_map, List.mem_map, Function.comp_apply]
      rintro T ⟨c, -, rfl⟩ ⟨d, -, e⟩
      simp only [Happened.add, Happened.mk.injEq, List.cons.injEq, Prod.mk.injEq, true_and] at e
      exact h e.1.1.symm
    · intro S hS T hT e
      subst e
      simp only [List.mem_map, Function.comp_apply] at hS
      obtain ⟨c, hc, rfl⟩ := hS
      simp only [List.mem_flatMap, List.map_map, List.mem_map, Function.comp_apply] at hT
      obtain ⟨x, -, d, -, e⟩ := hT
      have := first c hc (i, x.2) (by rw [← e]; exact List.mem_cons_self)
      exact absurd this (by simp)

open Classical in
theorem sum_once {L : List (Happened × ℝ)} (once : (L.map (·.1)).Nodup) {T : Happened} {q : ℝ} (h : (T, q) ∈ L) :
    (L.map fun c => if c.1 = T then c.2 else 0).sum = q := by
  induction L with
  | nil => simp at h
  | cons c L ih =>
    rw [List.map_cons, List.nodup_cons] at once
    rw [List.map_cons, List.sum_cons]
    rcases List.mem_cons.1 h with rfl | h
    · rw [if_pos rfl, List.sum_eq_zero, add_zero]
      intro x hx
      obtain ⟨d, hd, rfl⟩ := List.mem_map.1 hx
      exact if_neg fun e => once.1 (by rw [← e]; exact List.mem_map_of_mem (f := (·.1)) hd)
    · rw [ih once.2 h, if_neg fun e => once.1 (by rw [e]; exact List.mem_map_of_mem (f := (·.1)) h), zero_add]

/-- How likely it is that just these errors happen. -/
theorem prob_this {u : ℝ} {m : ℕ} {U : List (List ℕ)} (size : ∀ l ∈ U, l.length = m) {T : Happened} (h : Possible (same u U) T) :
    ℙ (same u U) (· = T) = chance u (1 - m * u) U.length T.count := by
  obtain ⟨q, h⟩ := h
  have := List.mem_map_of_mem (f := fun c : Happened × ℝ => ((c.1.count, c.1.flips), c.2)) h
  rw [everyError_same u size] at this
  obtain ⟨c, -, e⟩ := List.mem_map.1 this
  simp only [Prod.mk.injEq] at e
  have := sum_once (everyError_once 0) h
  rw [ℙ, this, ← e.2, e.1]

/-- Errors at more places are less likely. -/
theorem chance_le {u q : ℝ} (hu : 0 ≤ u) (less : u ≤ q) {n j k : ℕ} (h : j ≤ k) (hk : j + k = n) : chance u q n k ≤ chance u q n j := by
  have hq := hu.trans less
  rw [chance, chance, ← hk, Nat.add_sub_cancel, Nat.add_sub_cancel_left]
  obtain ⟨i, rfl⟩ := Nat.exists_eq_add_of_le h
  have := mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hu less i) (mul_nonneg (pow_nonneg hu j) (pow_nonneg hq j))
  calc _ = u ^ j * q ^ j * u ^ i := by ring
    _ ≤ _ := this
    _ = _ := by ring

/-- One error at each of the places from `i` to `i + n - 1` that have none in this list. -/
def others : ℕ → ℕ → List (ℕ × ℕ) → List (ℕ × ℕ)
  | _, 0, _ => []
  | i, n + 1, T => if T.head? = some (i, 0) then others (i + 1) n T.tail else (i, 0) :: others (i + 1) n T

/-- Errors at all other places instead. -/
def other (V : List ℕ) (T : Happened) : Happened := ⟨others 0 V.length T.list, T.flips ^^^ all V⟩

theorem mem_single {u : ℝ} {v : ℕ} {V : List ℕ} {i : ℕ} {T : Happened} : (∃ q, (T, q) ∈ everyError i (same u (single (v :: V)))) ↔
    (∃ q, (T, q) ∈ everyError (i + 1) (same u (single V))) ∨ ∃ S, (∃ q, (S, q) ∈ everyError (i + 1) (same u (single V))) ∧ T = S.add i 0 v := by
  have e : same u (single (v :: V)) = [(v, u)] :: same u (single V) := rfl
  rw [e]
  simp only [everyError, List.mem_append, List.mem_map, List.zipIdx_singleton, List.flatMap_cons, List.flatMap_nil, List.append_nil, Prod.mk.injEq,
    Prod.exists]
  constructor
  · rintro ⟨q, ⟨S, p, h, rfl, -⟩ | ⟨S, p, h, rfl, -⟩⟩
    · exact .inl ⟨p, h⟩
    · exact .inr ⟨S, ⟨p, h⟩, rfl⟩
  · rintro (⟨p, h⟩ | ⟨S, ⟨p, h⟩, rfl⟩)
    · exact ⟨_, .inl ⟨T, p, h, rfl, rfl⟩⟩
    · exact ⟨_, .inr ⟨S, p, h, rfl, rfl⟩⟩

theorem others_right {u : ℝ} {V : List ℕ} : ∀ (i : ℕ) (T : Happened), (∃ q, (T, q) ∈ everyError i (same u (single V))) →
    (∃ q, ((⟨others i V.length T.list, T.flips ^^^ all V⟩ : Happened), q) ∈ everyError i (same u (single V))) ∧
      others i V.length (others i V.length T.list) = T.list ∧ T.list.length + (others i V.length T.list).length = V.length := by
  induction V with
  | nil =>
    rintro i T ⟨q, h⟩
    simp only [same, single, List.map_nil, everyError, List.mem_singleton, Prod.mk.injEq] at h
    obtain ⟨rfl, -⟩ := h
    refine ⟨⟨1, ?_⟩, rfl, rfl⟩
    simp [others, all, same, single, everyError]
  | cons v V ih =>
    have away {i : ℕ} {T : Happened} (h : ∃ q, (T, q) ∈ everyError (i + 1) (same u (single V))) : T.list.head? ≠ some (i, 0) := by
      obtain ⟨q, h⟩ := h
      intro e
      exact absurd (everyError_first (i + 1) _ h _ (List.mem_of_mem_head? e)) (by simp)
    intro i T h
    rcases mem_single.1 h with h' | ⟨S, h', rfl⟩ <;> clear h <;> have h := h'
    · obtain ⟨h1, h2, h3⟩ := ih (i + 1) T h
      have e : others i (v :: V).length T.list = (i, 0) :: others (i + 1) V.length T.list := by rw [List.length_cons, others, if_neg (away h)]
      rw [e]
      refine ⟨mem_single.2 (.inr ⟨_, h1, ?_⟩), ?_, by simp only [List.length_cons]; omega⟩
      · refine Happened.ext rfl ?_
        show T.flips ^^^ (v ^^^ all V) = v ^^^ (T.flips ^^^ all V)
        rw [← Nat.xor_assoc, Nat.xor_comm T.flips v, Nat.xor_assoc]
      · rw [List.length_cons, others, if_pos (by rfl)]; exact h2
    · obtain ⟨h1, h2, h3⟩ := ih (i + 1) S h
      have e : others i (v :: V).length (S.add i 0 v).list = others (i + 1) V.length S.list := by rw [List.length_cons, others, if_pos (by rfl)]; rfl
      rw [e]
      refine ⟨mem_single.2 (.inl ?_), ?_, by simp only [Happened.add, List.length_cons]; omega⟩
      · have : (v ^^^ S.flips) ^^^ (v ^^^ all V) = S.flips ^^^ all V := by
          rw [Nat.xor_comm v S.flips, Nat.xor_assoc, ← Nat.xor_assoc v, Nat.xor_self, Nat.zero_xor]
        show ∃ q, ((⟨_, (v ^^^ S.flips) ^^^ (v ^^^ all V)⟩ : Happened), q) ∈ _
        rw [this]; exact h1
      · rw [List.length_cons, others, if_neg (away h1), h2]; rfl

theorem single_size {V : List ℕ} : ∀ l ∈ single V, l.length = 1 := by simp [single]
theorem single_length {V : List ℕ} : (single V).length = V.length := by simp [single]

/-- **H-twins, for a logical operator.**  Errors at all places flip an observable and no detector.  Then errors at more than half of the places, and the errors
at all other places, are twins. -/
theorem Derives.half {V : List ℕ} {o : ℕ} (logical : all V = 2 ^ D * o) (ne : o ≠ 0) {u : ℝ} (hu : 0 ≤ u) (less : u ≤ 1 / 2) :
    Derives (same u (single V)) D C words (Fails D) .ge (ℙ (same u (single V)) fun T => V.length / 2 < T.count) := by
  have fair : Fair (same u (single V)) := same_fair single_size hu (by push_cast; linarith)
  have count {T : Happened} (h : Possible (same u (single V)) T) : T.count + (other V T).count = V.length := (others_right 0 T h).2.2
  have twice {T : Happened} (h : Possible (same u (single V)) T) : other V (other V T) = T :=
    Happened.ext (others_right 0 T h).2.1 (by simp [other, Nat.xor_assoc])
  refine .partner fair (other V) (fun T h a => ⟨?_, (others_right 0 T h).1, ?_, ?_⟩) fun S hS => ?_
  · have := count h; omega
  · show (T.flips ^^^ all V) % 2 ^ D = T.flips % 2 ^ D
    rw [logical, Nat.xor_mod_two_pow, Nat.mul_mod_right, Nat.xor_zero]
  · show (T.flips ^^^ all V) / 2 ^ D ≠ T.flips / 2 ^ D
    rw [logical, Nat.xor_div_two_pow, Nat.mul_div_cancel_left _ (by positivity)]
    intro e
    exact ne (by simpa [← Nat.xor_assoc] using congrArg (T.flips / 2 ^ D ^^^ ·) e)
  · have hO : Possible (same u (single V)) (other V S) := (others_right 0 S hS).1
    by_cases a : V.length / 2 < (other V S).count
    · refine (prob_mono fair (B := (· = other V S)) fun T hT h => by rw [← h.2, twice hT]).trans ?_
      have c := count hS
      rw [prob_this single_size hS, prob_this single_size hO, single_length]
      exact chance_le hu (by push_cast; linarith) (by omega) c
    · have zero : ℙ (same u (single V)) (fun _ => False) = 0 := by simp [ℙ]
      refine (prob_mono fair (B := fun _ => False) fun T hT h => a ?_).trans (zero.le.trans ?_)
      · rw [← h.2, twice hT]; exact h.1
      · rw [← zero]; exact prob_mono fair fun _ _ => False.elim

/-- Each case with errors at `more` places has the syndrome of one with errors at `few` places that flips other observables, and at most `m` of them have the
same syndrome. -/
def inGroups (D few more m : ℕ) (C : List (ℕ × ℕ)) : Bool :=
  let A := C.filter fun c => decide (c.1 = more)
  let B := C.filter fun c => decide (c.1 = few)
  A.all fun a => (B.any fun b => decide (b.2 % 2 ^ D = a.2 % 2 ^ D) && decide (b.2 / 2 ^ D ≠ a.2 / 2 ^ D)) &&
    decide ((A.countP fun c => decide (c.2 % 2 ^ D = a.2 % 2 ^ D)) ≤ m)

open Classical in
theorem sum_same (f : ℕ → ℝ) (more s : ℕ) (g : ℕ → ℕ) (C : List (ℕ × ℕ)) : (C.map fun c => if c.1 = more ∧ g c.2 = s then f c.1 else 0).sum =
    (C.countP fun c => decide (g c.2 = s) && decide (c.1 = more)) * f more := by
  induction C with
  | nil => simp
  | cons c C ih =>
    rw [List.map_cons, List.sum_cons, ih, List.countP_cons]
    by_cases h1 : c.1 = more <;> by_cases h2 : g c.2 = s <;> simp [h1, h2]
    ring

open Classical in
/-- **H-twins, for groups.**  `m` errors at `more` places share one twin with errors at `few` places, and it is as likely as all of them. -/
theorem Derives.groups {u : ℝ} {e : ℕ} {U : List (List ℕ)} (size : ∀ l ∈ U, l.length = e) {few more m : ℕ}
    (check : inGroups D few more m (everyCase U) = true) (ne : few ≠ more) (hu : 0 ≤ u) (hq : 0 ≤ 1 - e * u)
    (less : m * chance u (1 - e * u) U.length more ≤ chance u (1 - e * u) U.length few) :
    Derives (same u U) D C words (Fails D) .ge (ℙ (same u U) fun T => T.count = more) := by
  have fair := same_fair size hu hq
  simp only [inGroups, List.all_eq_true, List.mem_filter, Bool.and_eq_true, decide_eq_true_eq, List.any_eq_true, and_imp] at check
  let Twin (T S : Happened) : Prop := Possible (same u U) S ∧ S.count = few ∧ S.syndrome D = T.syndrome D ∧ S.logical D ≠ T.logical D
  let π (T : Happened) : Happened := if h : ∃ S, Twin T S then h.choose else T
  have twin (T : Happened) (h : Possible (same u U) T) (a : T.count = more) : Twin T (π T) := by
    obtain ⟨⟨b, ⟨hb, b1⟩, b2, b3⟩, -⟩ := check _ (h.case size) a
    obtain ⟨S, hS, h1, h2⟩ := possible_of size hb
    have some : ∃ S, Twin T S := ⟨S, hS, h1.trans b1, by rw [Happened.syndrome, h2]; exact b2, by rw [Happened.logical, h2]; exact b3⟩
    show Twin T (if h : ∃ S, Twin T S then h.choose else T)
    rw [dif_pos some]; exact some.choose_spec
  refine .partner fair π (fun T h a => ?_) fun S hS => ?_
  · obtain ⟨h1, h2, h3, h4⟩ := twin T h a
    exact ⟨fun e => ne (h2.symm.trans e), h1, h3, h4⟩
  · by_cases h : ∃ T, Possible (same u U) T ∧ T.count = more ∧ π T = S
    · obtain ⟨T, hT, a, rfl⟩ := h
      obtain ⟨-, h2, h3, -⟩ := twin T hT a
      rw [prob_this size hS, h2]
      refine le_trans ?_ less
      refine (prob_mono fair (B := fun R => R.count = more ∧ R.flips % 2 ^ D = T.flips % 2 ^ D) fun R hR h => ⟨h.1, ?_⟩).trans ?_
      · have := (twin R hR h.1).2.2.1
        rw [h.2, h3] at this; exact this.symm
      · have most := (check _ (hT.case size) a).2
        rw [prob_same size fun c => c.1 = more ∧ c.2 % 2 ^ D = T.flips % 2 ^ D]
        have pos : 0 ≤ chance u (1 - e * u) U.length more := mul_nonneg (pow_nonneg hu _) (pow_nonneg hq _)
        refine le_trans (le_of_eq ?_) (mul_le_mul_of_nonneg_right (Nat.cast_le.2 most) pos)
        rw [List.countP_filter]
        refine Eq.trans (congrArg List.sum (List.map_congr_left fun c _ => ?_)) (sum_same (chance u (1 - e * u) U.length) more (T.flips % 2 ^ D) (· % 2 ^ D) _)
        congr
    · have zero : ℙ (same u U) (fun _ => False) = 0 := by simp [ℙ]
      refine (prob_mono fair (B := fun _ => False) fun T hT a => h ⟨T, hT, a⟩).trans (zero.le.trans ?_)
      rw [← zero]; exact prob_mono fair fun _ _ => False.elim

/-! ## For a circuit with noise -/

open ScalerCore.Clifford (Op) in
/-- **By Born's rule**, what is derived is true for the logical error rate of the circuit. -/
theorem Model.SeesWith.derived {M : Model} {data : Data} {resting : List ℕ} {n : ℕ} {given : List (List Op)} {circuit : List Noisy}
    {set : List (ℕ × List Op)} {T : List Fault} (sees : M.SeesWith data resting n given circuit set T) {K : ℕ} {names : Terms} {L m α β : ℕ}
    {U : List (List ℕ)} (is : alike given circuit set T D K names L m α β U = true) (computes : Computes C words decoder) {V : Values} (hV : data.Fits V)
    {t : ℝ} (hn : names.Right (M.values V) t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) {s : Sign} {q : ℝ}
    (derived : Derives (same (t / L) U) D C words (Fails D) s q) {r : ℝ} (rate : M.ErrorRate resting n given circuit set D K decoder V r) : s.Holds r q := by
  classical
  have cases := sees.rate_cases decoder is hV hn h0 h1
  simp only [alike, Bool.and_eq_true, decide_eq_true_eq, List.isEmpty_iff, List.all_eq_true] at is
  obtain ⟨⟨⟨-, hL, hβ, i4⟩, -⟩, i6⟩ := is
  obtain ⟨hu, hq⟩ := alike_pos hL hβ i4 h0 h1
  have size : ∀ l ∈ U, l.length = m := fun l hl => (i6 l hl).1
  have := derived.sound computes (same_fair size hu hq)
  rw [risk_sum] at this
  have value : ℙ (same (t / L) U) (fun T => Fails D ⟨T, decoder (T.syndrome D)⟩) =
      ((everyCase U).map fun c => chance (t / L) (1 - m * (t / L)) U.length c.1 * if fails decoder D c.2 then 1 else 0).sum := by
    refine (prob_same size fun c => decoder (c.2 % 2 ^ D) ≠ some (c.2 / 2 ^ D)).trans (congrArg List.sum (List.map_congr_left fun c _ => ?_))
    by_cases h : decoder (c.2 % 2 ^ D) = some (c.2 / 2 ^ D) <;> simp [fails, h]
  rw [rate.unique cases, ← value]; exact this
end
end LogicalQ.Noise
