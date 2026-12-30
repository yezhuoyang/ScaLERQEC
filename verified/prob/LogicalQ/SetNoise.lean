import LogicalQ.Ties
import LogicalQ.SetRules
/-!
# The logic of `Risk.lean`, for events about sets of places

At each place `q` of `V` the error `V[q]` happens with the probability `u`, or nothing.  Then the errors are a set `T` of places (`placesIn`, `happenedAt`), and
`ℙ[A] = Σ_{T ∈ A} chance u univ T` (`prob_sets`).  `upper_rules` and `lower_rules`: the judgement of the logic has all rules that `SetRules.lean` asks for.  So what is proved there
for each logic is a derivation here, for each decoder.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open Finset Layers.Far
variable {V : List ℕ} {u : ℝ} {r : ℕ → ℝ} {N : ℕ}

/-- The places with an error. -/
def placesIn (N : ℕ) (T : Happened) : Finset (Fin N) := univ.filter fun i => T.at i = true

/-- The choice of the places `T`. -/
def isIn (T : Finset (Fin N)) (j : ℕ) : Bool := decide (∃ h : j < N, (⟨j, h⟩ : Fin N) ∈ T)

/-- The errors at the places `T`. -/
def happenedAt (V : List ℕ) (T : Finset (Fin N)) : Happened := chosen 0 V (isIn T)

theorem isIn_fin (T : Finset (Fin N)) (i : Fin N) : isIn T i = true ↔ i ∈ T := by simp [isIn]

theorem placesIn_happenedAt (hV : V.length = N) (T : Finset (Fin N)) : placesIn N (happenedAt V T) = T := by
  subst hV
  ext i
  have := chosen_at (i := 0) (x := isIn T) i.isLt
  rw [Nat.zero_add] at this
  rw [placesIn, mem_filter, happenedAt, this, isIn_fin]
  simp

theorem happenedAt_inj (hV : V.length = N) : Function.Injective (happenedAt V (N := N)) := fun S T e => by rw [← placesIn_happenedAt hV S, e, placesIn_happenedAt hV]

theorem happenedAt_placesIn (hV : V.length = N) {T : Happened} (h : Possible (same u (single V)) T) : happenedAt V (placesIn N T) = T := by
  subst hV
  conv_rhs => rw [h.form]
  exact chosen_congr fun j hj => by
    have := isIn_fin (placesIn V.length T) ⟨j, hj⟩
    rw [placesIn, mem_filter, and_iff_right (mem_univ _)] at this
    exact Bool.eq_iff_iff.2 this

theorem possible_happenedAt (T : Finset (Fin N)) : Possible (same u (single V)) (happenedAt V T) := possible_chosen

theorem many_card : ∀ {n : ℕ} {x : ℕ → Bool}, many n x = #(univ.filter fun i : Fin n => x i = true) := by
  intro n
  induction n with
  | zero => intro x; simp [many]
  | succ n ih =>
    intro x
    rw [many, ih, Fin.card_filter_univ_succ]
    cases h : x 0 <;> simp [h, Nat.add_comm] <;> congr

/-- One error at each place, and the place `j` has its own probability `r j`. -/
def own : List ℕ → (ℕ → ℝ) → Sources
  | [], _ => []
  | v :: V, r => [(v, r 0)] :: own V fun j => r (j + 1)

theorem own_same (u : ℝ) : ∀ V : List ℕ, own V (fun _ => u) = same u (single V)
  | [] => rfl
  | v :: V => congrArg ([(v, u)] :: ·) (own_same u V)

theorem own_fair : ∀ {V : List ℕ} {r : ℕ → ℝ}, (∀ j < V.length, 0 ≤ r j) → (∀ j < V.length, r j ≤ 1) → Fair (own V r)
  | [], _, _, _ => fun l hl => by cases hl
  | v :: V, r, h0, h1 => fun l hl => by
    rcases List.mem_cons.1 hl with rfl | hl
    · exact ⟨fun x hx => by rw [List.mem_singleton.1 hx]; exact h0 0 (by simp), by simpa using h1 0 (by simp)⟩
    · exact own_fair (fun j hj => h0 (j + 1) (by simpa using hj)) (fun j hj => h1 (j + 1) (by simpa using hj)) l hl

/-- What can happen does not depend on the probabilities. -/
theorem own_errors {r r' : ℕ → ℝ} : ∀ {V : List ℕ} {i : ℕ}, (everyError i (own V r)).map Prod.fst = (everyError i (own V r')).map Prod.fst := by
  intro V
  induction V generalizing r r' with
  | nil => intro i; rfl
  | cons v V ih =>
    intro i
    have := ih (r := fun j => r (j + 1)) (r' := fun j => r' (j + 1)) (i := i + 1)
    simp only [own, everyError, List.map_append, List.zipIdx_singleton, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.map_map, Function.comp_def] at this ⊢
    rw [this]
    congr 1
    simpa only [List.map_map, Function.comp_def] using congrArg (List.map fun T : Happened => T.add i 0 v) this

theorem possible_own {V : List ℕ} {r : ℕ → ℝ} {T : Happened} : Possible (own V r) T ↔ Possible (same 0 (single V)) T := by
  have mem : ∀ r : ℕ → ℝ, Possible (own V r) T ↔ T ∈ (everyError 0 (own V r)).map Prod.fst := fun r => by simp [Possible]
  rw [← own_same, mem, mem, own_errors]

open Classical in
/-- How likely it is that just these errors happen. -/
theorem chosen_once : ∀ {V : List ℕ} {r : ℕ → ℝ} {i : ℕ} {x : ℕ → Bool},
    ((everyError i (own V r)).map fun c => if c.1 = chosen i V x then c.2 else 0).sum = ∏ j : Fin V.length, if x j = true then r j else 1 - r j := by
  intro V
  induction V with
  | nil => intro r i x; simp [own, everyError, chosen]
  | cons v V ih =>
    intro r i x
    have scaled (s : ℝ) (P : Happened → Prop) (L : List (Happened × ℝ)) : (L.map fun c => if P c.1 then s * c.2 else 0).sum = s * (L.map fun c => if P c.1 then c.2 else 0).sum := by
      rw [← List.sum_map_mul_left]; congr 1; exact List.map_congr_left fun c _ => by split_ifs <;> simp
    have ih := @ih (fun j => r (j + 1)) (i + 1) fun j => x (j + 1)
    set W := own V fun j => r (j + 1)
    -- no later error has the number `i`
    have later : ∀ c ∈ everyError (i + 1) W, ∀ S : Happened, c.1 ≠ S.add i 0 v := fun c hc S h => by
      have := everyError_first (i + 1) c hc (i, 0) (by rw [h]; simp [Happened.add])
      dsimp only at this; omega
    have cancel : ∀ S S' : Happened, S.add i 0 v = S'.add i 0 v ↔ S = S' := fun S S' => by
      constructor
      · intro h
        have a := congrArg Happened.list h; have b := congrArg Happened.flips h
        simp only [Happened.add, List.cons.injEq, true_and] at a b
        have b := congrArg (v ^^^ ·) b
        simp only [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor] at b
        exact Happened.ext a b
      · rintro rfl; rfl
    rw [show own (v :: V) r = [(v, r 0)] :: W from rfl]
    refine Eq.trans ?_ (Fin.prod_univ_succ (n := V.length) fun j => if x j = true then r j else 1 - r j).symm
    simp only [Fin.val_zero, Fin.val_succ, ← ih]
    simp only [everyError, List.map_append, List.sum_append, List.zipIdx_singleton, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.map_map, Function.comp_def, List.map_cons,
      List.map_nil, List.sum_cons, List.sum_nil, add_zero, chosen]
    cases h : x 0
    · have none : ∀ c ∈ everyError (i + 1) W, ¬ c.1.add i 0 v = chosen (i + 1) V fun j => x (j + 1) := fun c hc h => by
        obtain ⟨q, hq⟩ := possible_chosen (u := 0) (V := V) (i := i + 1) (x := fun j => x (j + 1))
        have mem := List.mem_map_of_mem (f := Prod.fst) hq
        rw [← own_same, own_errors (r' := fun j => r (j + 1))] at mem
        obtain ⟨c', hc', e⟩ := List.mem_map.1 mem
        exact later c' hc' c.1 (by rw [e, h])
      have zero : ((everyError (i + 1) W).map fun c => if c.1.add i 0 v = chosen (i + 1) V fun j => x (j + 1) then r 0 * c.2 else 0).sum = 0 :=
        List.sum_eq_zero fun y hy => by obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hy; exact if_neg (none c hc)
      simp only [Bool.false_eq_true, if_false]
      rw [zero, scaled (1 - r 0) (fun T => T = chosen (i + 1) V fun j => x (j + 1)), add_zero]
    · have zero : ((everyError (i + 1) W).map fun c => if c.1 = (chosen (i + 1) V fun j => x (j + 1)).add i 0 v then (1 - r 0) * c.2 else 0).sum = 0 :=
        List.sum_eq_zero fun y hy => by obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hy; exact if_neg (later c hc _)
      simp only [if_true, cancel]
      rw [zero, scaled (r 0) (fun T => T = chosen (i + 1) V fun j => x (j + 1)), zero_add]

theorem count_places (hV : V.length = N) {T : Happened} (h : Possible (own V r) T) : T.count = #(placesIn N T) := by
  subst hV
  rw [(possible_own.1 h).count, many_card]; rfl

theorem prob_one (hV : V.length = N) (T : Finset (Fin N)) : ℙ (own V r) (· = happenedAt V T) = Layers.Far.chance (fun i : Fin N => r i) univ T := by
  subst hV
  have := chosen_once (r := r) (V := V) (i := 0) (x := isIn T)
  rw [prod_ite, show (univ.filter fun i : Fin V.length => isIn T i = true) = T by ext i; simp [isIn_fin],
    show (univ.filter fun i : Fin V.length => ¬ isIn T i = true) = univ \ T by ext i; simp [isIn_fin]] at this
  rw [Layers.Far.chance, ← this]
  rfl

/-- **H-sum**: the probability of an event about the errors, as a sum over sets of places. -/
theorem prob_sets (hV : V.length = N) (A : Finset (Fin N) → Prop) (X : Finset (Finset (Fin N))) (h : ∀ T, T ∈ X ↔ A T) :
    ℙ (own V r) (fun T => A (placesIn N T)) = ∑ T ∈ X, Layers.Far.chance (fun i : Fin N => r i) univ T := by
  classical
  have e : possible (own V r) = univ.image (happenedAt V (N := N)) := by
    ext T
    rw [mem_possible, mem_image]
    exact ⟨fun hT => ⟨_, mem_univ _, happenedAt_placesIn hV (possible_own.1 hT)⟩, fun ⟨S, _, hS⟩ => hS ▸ possible_own.2 (possible_happenedAt S)⟩
  rw [prob_finset, e, sum_image fun S _ T _ e => happenedAt_inj hV e, ← Finset.sum_filter]
  refine sum_congr ?_ fun T _ => prob_one hV T
  ext T
  rw [mem_filter, placesIn_happenedAt hV, h, and_iff_right (mem_univ _)]

/-! ## The rules -/
section
variable {D : ℕ} {W : Type} {decoder : DecoderProof.IR.Decoder W} {words : W} {C : Type*} (read : Option ℕ → C) {alike : Finset (Fin N) → Finset (Fin N) → Prop}

/-- The judgement for an event `B T c` about the places `T` and what the answer `c` says. -/
def Says (V : List ℕ) (N : ℕ) (r : ℕ → ℝ) (D : ℕ) (decoder : DecoderProof.IR.Decoder W) (words : W) (read : Option ℕ → C) (s : Direction) (B : Finset (Fin N) → C → Prop) (q : ℝ) : Prop :=
  Rules (own V r) D decoder words (fun r => B (placesIn N r.errors) (read r.out)) s q

variable {read} (hV : V.length = N) (h0 : ∀ i : Fin N, 0 ≤ r i) (h1 : ∀ i : Fin N, r i ≤ 1) (seen : ∀ S T, alike S T → (happenedAt V S).syndrome D = (happenedAt V T).syndrome D)
include hV h0 h1 seen

/-- **H-groups**, for sets of places. -/
theorem lower_rules : Lower (fun i : Fin N => r i) alike (Says V N r D decoder words read .least) := by
  classical
  have pos : ∀ T, 0 ≤ Layers.Far.chance (fun i : Fin N => r i) (univ : Finset (Fin N)) T := chance_nonneg h0 h1 _
  refine ⟨fun imp h le => h.smaller (fun r a => imp _ _ a) le, fun {κ} X Y w k {B} weight apart sames many => ?_⟩
  -- groups without a set give nothing
  set w' : κ → ℝ := fun x => if (Y x).Nonempty then w x else 0 with hw
  have pw : ∀ x ∈ X, 0 ≤ w' x := fun x hx => by
    simp only [hw]; split
    · rename_i n; obtain ⟨T, hT⟩ := n; rw [← weight x hx T hT]; exact pos T
    · exact le_rfl
  have howmany : ∀ x c, howMany (fun r => B (placesIn N r.errors) (read r.out)) ((Y x).toList.map (happenedAt V)) c = #((Y x).filter fun T => B T (read c)) := fun x c => by
    rw [howMany, List.countP_map, List.countP_eq_length_filter, ← List.toFinset_card_of_nodup ((nodup_toList _).filter _)]
    congr 1
    ext T
    simp [placesIn_happenedAt hV]
  refine .group (X.toList.map fun x => (w' x, k x, (Y x).toList.map (happenedAt V))) (fun _ => ⟨fun y hy => ?_, fun y hy => ?_, fun E => ?_⟩) (le_of_eq ?_)
  · obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy; exact pw x (mem_toList.1 hx)
  · obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
    have hx := mem_toList.1 hx
    refine ⟨fun T hT S hS => ?_, .inl fun c => ?_⟩
    · obtain ⟨T', hT', rfl⟩ := List.mem_map.1 hT
      obtain ⟨S', hS', rfl⟩ := List.mem_map.1 hS
      exact seen _ _ (sames x hx S' (mem_toList.1 hS') T' (mem_toList.1 hT'))
    · obtain ⟨Z, hZ, b, le⟩ := many x hx (read c)
      show k x ≤ _
      rw [howmany]
      exact le.trans (card_le_card fun T hT => mem_filter.2 ⟨hZ hT, b T hT⟩)
  · rw [List.map_map, Finset.sum_map_toList]
    have count : ∀ x, (((Y x).toList.map (happenedAt V)).count E : ℝ) = if ∃ T ∈ Y x, happenedAt V T = E then 1 else 0 := fun x => by
      rw [List.Nodup.count ((nodup_toList _).map (happenedAt_inj hV))]
      simp only [List.mem_map, mem_toList]
      split <;> simp
    simp only [Function.comp_def, count]
    by_cases ex : ∃ x ∈ X, ∃ T ∈ Y x, happenedAt V T = E
    · obtain ⟨x, hx, T, hT, rfl⟩ := ex
      rw [Finset.sum_eq_single x (fun x' hx' ne => ?_) (fun no => absurd hx no), if_pos ⟨T, hT, rfl⟩, mul_one, prob_one hV]
      · simp only [hw]; rw [if_pos ⟨T, hT⟩, weight x hx T hT]
      · rw [if_neg, mul_zero]
        rintro ⟨S, hS, e⟩
        rw [happenedAt_inj hV e] at hS
        exact ne (apart x' hx' x hx T hS hT)
    · rw [Finset.sum_eq_zero fun x hx => by rw [if_neg fun h => ex ⟨x, hx, h⟩, mul_zero]]
      exact ℙ_nonneg (own_fair (fun j hj => h0 ⟨j, hV ▸ hj⟩) fun j hj => h1 ⟨j, hV ▸ hj⟩) _
  · rw [List.map_map, Finset.sum_map_toList]
    refine sum_congr rfl fun x hx => ?_
    simp only [Function.comp_def, hw]
    split
    · exact mul_comm _ _
    · rename_i n
      obtain ⟨Z, hZ, -, le⟩ := many x hx (read none)
      rw [not_nonempty_iff_eq_empty.1 n, subset_empty] at hZ
      rw [hZ, card_empty] at le
      simp [Nat.le_zero.1 le]

/-- **H-sum, H-weaken, H-union and H-groups**, for sets of places. -/
theorem upper_rules : Upper (fun i : Fin N => r i) alike (Says V N r D decoder words read .most) := by
  classical
  refine ⟨fun A X h => ?_, fun imp h le => h.larger (fun r a => imp _ _ a) le, fun h g => h.either g, fun {κ} X Y w k {B} pw weight apart sames few => ?_⟩
  · have := Rules.sum (W := own V r) (D := D) (C := decoder) (words := words) (fun T => A (placesIn N T)) .most
    rwa [prob_sets hV A X h] at this
  -- all sets of the groups, without those for which `B` is false
  have all := Rules.sum (W := own V r) (D := D) (C := decoder) (words := words) (fun T => ∃ x ∈ X, placesIn N T ∈ Y x) .most
  rw [prob_sets hV (fun T => ∃ x ∈ X, T ∈ Y x) (X.biUnion Y) fun T => by simp] at all
  have others := (lower_rules (decoder := decoder) (words := words) (read := read) hV h0 h1 seen).groups X Y w (fun x => #(Y x) - k) (B := fun T c => (∃ x ∈ X, T ∈ Y x) ∧ ¬ B T c) weight apart sames
    fun x hx c => ⟨(Y x).filter fun T => ¬ B T c, filter_subset _ _, fun T hT => ⟨⟨x, hx, (mem_filter.1 hT).1⟩, (mem_filter.1 hT).2⟩, by
      have a := card_filter_add_card_filter_not (s := Y x) fun T => B T c
      have b := few x hx c ((Y x).filter fun T => B T c) (filter_subset _ _) fun T hT => (mem_filter.1 hT).2
      show #(Y x) - k ≤ _
      omega⟩
  refine Rules.larger (fun _ => id) (Rules.minus (B := fun r => B (placesIn N r.errors) (read r.out)) all others) ?_
  rw [sum_biUnion fun x hx x' hx' ne => disjoint_left.2 fun T a b => ne (apart x hx x' hx' T a b), ← sum_sub_distrib, mul_sum]
  refine sum_le_sum fun x hx => ?_
  rw [sum_congr rfl fun T hT => weight x hx T hT, sum_const, nsmul_eq_mul, ← sub_mul]
  refine mul_le_mul_of_nonneg_right ?_ (pw x hx)
  have : (#(Y x) : ℝ) ≤ ((#(Y x) - k : ℕ) : ℝ) + k := by exact_mod_cast (by omega : #(Y x) ≤ #(Y x) - k + k)
  linarith
end

/-! ## What can happen -/
section
variable {D : ℕ} {W : Type} {decoder : DecoderProof.IR.Decoder W} {words : W} {X : Sources}

/-- What cannot happen counts for nothing. -/
theorem Rules.impossible (B : Run → Prop) : Rules X D decoder words (fun r => B r ∧ ¬ Possible X r.errors) .most 0 := by
  have none : ℙ X (fun T => ¬ Possible X T) = 0 := by
    classical
    rw [prob_finset]
    exact sum_eq_zero fun T hT => if_neg (not_not.2 (mem_possible.1 hT))
  exact (Rules.sum (fun T => ¬ Possible X T) .most).larger (fun _ => And.right) none.le

theorem Rules.larger_possible {A B : Run → Prop} {q : ℝ} (h : Rules X D decoder words A .most q) (imp : ∀ r, Possible X r.errors → B r → A r) : Rules X D decoder words B .most q :=
  (h.either (.impossible B)).larger (fun r b => (Classical.em (Possible X r.errors)).imp (fun p => imp r p b) fun p => ⟨b, p⟩) (by simp)

theorem Rules.smaller_possible {A B : Run → Prop} {q : ℝ} (h : Rules X D decoder words A .least q) (imp : ∀ r, Possible X r.errors → A r → B r) : Rules X D decoder words B .least q :=
  (Rules.minus (B := fun r => Possible X r.errors) h (.impossible A)).smaller (fun r a => imp r a.2 a.1) (by simp)
end
end LogicalQ.Noise
