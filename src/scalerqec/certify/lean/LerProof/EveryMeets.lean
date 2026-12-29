import LerProof.EveryCalm
import LerProof.EveryBridge
import LerProof.EveryLeast
/-!
# A lower end for `matching` itself

The flips of a memory that lead from a level to the next one, at most one for each level, and no other flip: such a set `T` has the probability
`quiet · Π price`, and different sets exclude each other.  For some of them every lightest `C` has `L(C) ≠ L(T)` (`Weights.sure`), so

    ℙ[ c = ⊥ ∨ c ≠ L(T) ]  ≥  κ · quiet · Σ { Π price | every lightest C has L(C) ≠ L(T) }        (`memory_sure`)

for the program of `matching` with the weights `W`.  The sum is over all sets of the whole memory (`overSets`).
-/
namespace LerProof.Memory.Ways
open DecoderProof

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

variable {W : Weights} {d r : Nat} {x : Rat}

/-! ## Sums over sets with at most one flip of each level -/

/-- The sum of `f` over all lists with at most one flip of each level, each with the product of the rates. -/
def overSets (x : Rat) : List (List (Rung Point)) → (List (Point × Point) → Rat) → Rat
  | [], f => f []
  | L :: Ls, f => overSets x Ls f + rsum L fun e => e.1 * x * overSets x Ls fun T => f (e.2 :: T)

/-- Such a list. -/
inductive Picked : List (List (Rung Point)) → List (Point × Point) → Prop
  | nil : Picked [] []
  | skip {L : List (Rung Point)} {Ls : List (List (Rung Point))} {T : List (Point × Point)} : Picked Ls T → Picked (L :: Ls) T
  | take {L : List (Rung Point)} {Ls : List (List (Rung Point))} {T : List (Point × Point)} {e : Rung Point} : e ∈ L → Picked Ls T → Picked (L :: Ls) (e.2 :: T)

theorem chosen_overSets (Ls : List (List (Rung Point))) : ∀ g : Nat → Rat, chosen (code d r) x Ls g = overSets x Ls fun T => g (xors (T.map (sign d r))) := by
  induction Ls with
  | nil => exact fun _ => rfl
  | cons L Ls ih => intro g; rw [chosen, overSets, ih]; congr 1; exact rsum_congr fun e _ => by rw [ih]; rfl

private theorem unit_nonneg (x₀ : 0 ≤ x) (n : Nat) : 0 ≤ (n : Rat) * x := Rat.mul_nonneg Rat.natCast_nonneg x₀

theorem overSets_mono (x₀ : 0 ≤ x) {Ls : List (List (Rung Point))} : ∀ {f g : List (Point × Point) → Rat}, (∀ T, Picked Ls T → f T ≤ g T) → overSets x Ls f ≤ overSets x Ls g := by
  induction Ls with
  | nil => exact fun h => h _ .nil
  | cons L Ls ih =>
    intro f g h
    exact add_le (ih fun T hT => h T hT.skip) (rsum_le fun e he => Rat.mul_le_mul_of_nonneg_left (ih fun T hT => h _ (.take he hT)) (unit_nonneg x₀ _))

theorem overSets_nonneg (x₀ : 0 ≤ x) (Ls : List (List (Rung Point))) : ∀ {f : List (Point × Point) → Rat}, (∀ T, 0 ≤ f T) → 0 ≤ overSets x Ls f := by
  induction Ls with
  | nil => exact fun h => h _
  | cons L Ls ih => exact fun h => Rat.add_nonneg (ih h) (rsum_nonneg fun e _ => Rat.mul_nonneg (unit_nonneg x₀ _) (ih fun _ => h _))

/-! ## The flips of a memory -/

/-- A flip with its rate and its two ends. -/
def _root_.LerProof.Memory.Entry.pair (e : Entry) : Rung Point := (e.1, e.start, e.stop)

/-- The flips from the levels `i`, …, `i + n - 1` to the next ones. -/
def floors (V : List Entry) (i n : Nat) : List (List (Rung Point)) := (List.range' i n).map fun i => (level V i).map Entry.pair

theorem floors_succ (V : List Entry) (i n : Nat) : floors V i (n + 1) = (level V i).map Entry.pair :: floors V (i + 1) n := rfl

theorem picked_floors {V : List Entry} (n : Nat) : ∀ {i : Nat} {T : List (Point × Point)}, Picked (floors V i n) T →
    Rising i T ∧ ∀ e ∈ T, ∃ g ∈ V, e = (g.start, g.stop) ∧ g.stop.1 = g.start.1 + 1 ∧ g.start.1 < i + n ∧ g.key = g.start.1 + 1 := by
  induction n with
  | zero => intro i T h; cases h; exact ⟨trivial, nofun⟩
  | succ n ih =>
    have lower : ∀ {T : List (Point × Point)} {i j : Nat}, i ≤ j → Rising j T → Rising i T := fun {T} => by
      cases T with
      | nil => exact fun _ _ => trivial
      | cons e T => exact fun le h => ⟨Nat.le_trans le h.1, h.2⟩
    intro i T h
    rw [floors_succ] at h
    cases h with
    | skip h =>
      obtain ⟨rise, all⟩ := ih h
      refine ⟨lower (Nat.le_succ i) rise, fun e he => ?_⟩
      obtain ⟨g, hg, is, up, lt, key⟩ := all e he
      exact ⟨g, hg, is, up, by omega, key⟩
    | take he h =>
      obtain ⟨rise, all⟩ := ih h
      obtain ⟨g, hg, rfl⟩ := List.mem_map.1 he
      obtain ⟨mem, a, b⟩ := level_key hg
      have key : g.key = i + 1 := of_decide_eq_true (List.mem_filter.1 hg).2
      refine ⟨⟨Nat.le_of_eq a.symm, b.trans (a ▸ rfl), show Rising g.stop.1 _ from b ▸ rise⟩, List.forall_mem_cons.2 ⟨⟨g, mem, rfl, by omega, by omega, by omega⟩, fun e he => ?_⟩⟩
      obtain ⟨g', hg', is, up, lt, key'⟩ := all e he
      exact ⟨g', hg', is, up, by omega, key'⟩

/-- A flip that leads from a level to the next one is a step. -/
private theorem ends_forward (odd : d % 2 = 1) {t s : Nat} {q : Cell} {e : Point × Point} (ht : t + 1 ≤ r ∨ s = 0 ∧ t ≤ r ∧ Data d q) (h : ends d t s q = some e)
    (up : e.2.1 = e.1.1 + 1) (low : e.1.1 < d) : e ∈ steps d r := by
  have step (δ : Point) (hδ : δ ∈ kinds) {P Q : Point} (h : Q = shift P δ ∧ Here d r P ∧ Here d r Q ∧ P.1 < d ∧ (δ.1 = 1 ∨ 1 ≤ P.1)) :
      (P, Q) ∈ steps d r := (mem_steps odd).2 ⟨δ, hδ, h⟩
  obtain ⟨u, v⟩ := q
  unfold ends at h
  split at h
  · next h₁ =>
    unfold Data at h₁; simp only at h₁
    have ht : t + 1 ≤ r ∨ s = 0 ∧ t ≤ r := ht.imp id fun h => ⟨h.1, h.2.1⟩
    split at h <;> cases h
    · by_cases one : 1 ≤ s ∧ s ≤ 3
      · rw [if_neg (by omega), if_pos one.2]
        exact step (1, 1, 0) (by decide) (by simp only [seen, shift, Here, Prod.mk.injEq, true_or, and_true]; omega)
      · refine step (1, 1, 1) (by decide) ?_
        rw [show (if s ≤ 3 then t else t + 1) = if s = 0 then t else t + 1 by split <;> split <;> omega]
        simp only [seen, shift, Here, Prod.mk.injEq, true_or, and_true]
        split <;> omega
    · by_cases two : s = 2
      · rw [if_pos (by omega), if_neg (by omega)]
        exact step (1, 0, 1) (by decide) (by simp only [seen, shift, Here, Prod.mk.injEq, true_or, and_true]; omega)
      · refine step (1, 0, 0) (by decide) ?_
        rw [show (if s ≤ 2 then t else t + 1) = if s ≤ 1 then t else t + 1 by split <;> split <;> omega]
        simp only [seen, shift, Here, Prod.mk.injEq, true_or, and_true]
        split <;> omega
  · next no =>
    have ht : t + 1 ≤ r := ht.resolve_right fun h => no h.2.2
    split at h
    · next h₁ => cases h; simp only [seen] at up; omega
    · split at h
      · next h₁ =>
        unfold CheckX at h₁; simp only at h₁
        split at h
        · cases h
          simp only [seen] at low
          exact step (1, 0, 0) (by decide) (by simp only [seen, shift, Here, Prod.mk.injEq, true_or, and_true]; omega)
        · split at h
          · cases h; simp only [seen] at up; omega
          · split at h
            · cases h
              simp only [seen] at up low
              exact step (1, 0, 0) (by decide) (by simp only [seen, shift, Here, Prod.mk.injEq, true_or, and_true]; omega)
            · cases h
      · cases h

theorem flips_forward (odd : d % 2 = 1) (n : Nat) : ∀ t, t + n ≤ r → ∀ e ∈ flipsFrom d t n, e.stop.1 = e.start.1 + 1 → e.start.1 < d → (e.start, e.stop) ∈ steps d r := by
  have of {t s : Nat} {q : Cell} {c : Nat} (ht : t + 1 ≤ r ∨ s = 0 ∧ t ≤ r ∧ Data d q) :
      let e : Entry := (c, ends d t s q); e.stop.1 = e.start.1 + 1 → e.start.1 < d → (e.start, e.stop) ∈ steps d r := by
    intro e up low
    match h : ends d t s q with
    | none => simp only [e, Entry.start, Entry.stop, h, Option.getD_none] at up; omega
    | some p => simp only [e, Entry.start, Entry.stop, h, Option.getD_some] at up low ⊢; exact ends_forward odd ht h up low
  have data (t : Nat) (ht : t ≤ r) : ∀ e ∈ dataFlips d t, e.stop.1 = e.start.1 + 1 → e.start.1 < d → (e.start, e.stop) ∈ steps d r := fun e he => by
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 he; exact of (.inr ⟨rfl, ht, mem_datas.1 hq⟩)
  have step (t u : Nat) (ht : t + 1 ≤ r) : ∀ e ∈ stepFlips d t u, e.stop.1 = e.start.1 + 1 → e.start.1 < d → (e.start, e.stop) ∈ steps d r := fun e he => by
    rcases List.mem_append.1 he with he | he
    · obtain ⟨g, _, he⟩ := List.mem_flatMap.1 he
      simp only [List.mem_cons, List.not_mem_nil, or_false] at he
      rcases he with rfl | rfl | rfl <;> exact of (.inl ht)
    · obtain ⟨q, _, rfl⟩ := List.mem_map.1 he; exact of (.inl ht)
  induction n with
  | zero => exact fun t ht => data t ht
  | succ n ih =>
    intro t ht e he
    simp only [flipsFrom, roundFlips, List.mem_append] at he
    rcases he with he | (he | he | he | he) | he
    · exact data _ (by omega) e he
    all_goals first | exact step _ _ (by omega) e he | exact ih _ (by omega) e he

/-! ## No other flip -/

variable (d) in
/-- Nothing is seen of such a flip: it has no ends, or both are on the same side. -/
def _root_.LerProof.Memory.Entry.unseen (e : Entry) : Bool := e.2.elim true fun p => decide (p.1.1 = 0 ∧ p.2.1 = 0 ∨ 0 < d ∧ d ≤ p.1.1 ∧ d ≤ p.2.1)

theorem unseen_flip {e : Entry} (h : e.unseen d = true) : (e.flip d r x).2 = 0 := by
  match e, h with
  | (_, none), _ => rfl
  | (_, some p), h =>
    show code d r p.1 ^^^ code d r p.2 = 0
    rcases of_decide_eq_true h with ⟨a, b⟩ | ⟨pos, a, b⟩
    · rw [code, code, if_pos a, if_pos b, Nat.xor_self]
    · rw [code, code, if_neg (show ¬p.1.1 = 0 by omega), if_neg (show ¬p.2.1 = 0 by omega), if_pos a, if_pos b]; rfl

theorem flipping_seen (V : List Entry) : ∀ g : Nat → Rat, flipping ((V.filter fun e => !e.unseen d).map (Entry.flip d r x)) g = flipping (V.map (Entry.flip d r x)) g := by
  induction V with
  | nil => exact fun _ => rfl
  | cons e V ih =>
    intro g
    rw [List.filter_cons]
    cases h : e.unseen d with
    | false => rw [if_pos (by decide), List.map_cons, List.map_cons, flipping, flipping, ih, ih]
    | true =>
      rw [if_neg (by decide), ih, List.map_cons, flipping, unseen_flip h]
      simp only [Nat.zero_xor]; grind

/-- None of these flips happens. -/
theorem quiet_le (x₀ : 0 ≤ x) {V : List Entry} (rates : ∀ e ∈ V, (e.1 : Rat) * x ≤ 1) : ∀ {g : Nat → Rat}, (∀ u, 0 ≤ g u) →
    quiet x (V.map Entry.pair) * g 0 ≤ flipping (V.map (Entry.flip d r x)) g := by
  induction V with
  | nil => intro g _; exact le_of_same (Rat.one_mul _)
  | cons e V ih =>
    intro g h
    obtain ⟨p₁, rates⟩ := List.forall_mem_cons.1 rates
    have p₀ := unit_nonneg x₀ e.1
    have a := Rat.mul_le_mul_of_nonneg_left (ih rates h) (show 0 ≤ 1 - e.1 * x by grind)
    have b := Rat.mul_nonneg p₀ (flipping_nonneg (l := V.map (Entry.flip d r x)) (fun a ha => by
      obtain ⟨e, he, rfl⟩ := List.mem_map.1 ha; exact ⟨unit_nonneg x₀ _, rates e he⟩) (f := fun v => g ((e.flip d r x).2 ^^^ v)) fun _ => h _)
    rw [List.map_cons, List.map_cons, flipping]
    show (1 - e.1 * x) * quiet x (V.map Entry.pair) * g 0 ≤ e.1 * x * _ + (1 - e.1 * x) * _
    grind

theorem quiet_perm {l m : List (Rung Point)} (h : l.Perm m) : quiet x l = quiet x m := by
  induction h with
  | nil => rfl
  | cons a _ ih => show (1 - a.1 * x) * quiet x _ = (1 - a.1 * x) * quiet x _; rw [ih]
  | swap a b l => show (1 - b.1 * x) * ((1 - a.1 * x) * quiet x l) = (1 - a.1 * x) * ((1 - b.1 * x) * quiet x l); grind
  | trans _ _ h₁ h₂ => exact h₁.trans h₂

/-- **At most one flip of each level and no other flip**, for every event about what is seen. -/
theorem sets_le (x₀ : 0 ≤ x) {V : List Entry} (rates : ∀ e ∈ V, (e.1 : Rat) * x ≤ 1) {g : Nat → Rat} (g₀ : ∀ u, 0 ≤ g u) :
    quiet x (V.map Entry.pair) * overSets x (floors V 0 d) (fun T => g (xors (T.map (sign d r)))) ≤ flipping (V.map (Entry.flip d r x)) g := by
  have order := sorted V d
  let rest := V.filter fun e => e.key = 0 ∨ d < e.key
  have flat : (floors V 0 d).flatten = ((List.range' 0 d).flatMap (level V)).map Entry.pair := by
    rw [floors, List.flatten_eq_flatMap, List.flatMap_map, List.map_flatMap]; rfl
  have inner : ∀ L ∈ floors V 0 d, ∀ e ∈ L, (e.1 : Rat) * x ≤ 1 := fun L hL e he => by
    obtain ⟨i, _, rfl⟩ := List.mem_map.1 hL
    obtain ⟨e', he', rfl⟩ := List.mem_map.1 he
    exact rates e' (level_key he').1
  have out : ∀ e ∈ rest, (e.1 : Rat) * x ≤ 1 := fun e he => rates e (List.mem_filter.1 he).1
  have q₀ : 0 ≤ quiet x (rest.map Entry.pair) := quiet_nonneg fun e he => by
    obtain ⟨e', he', rfl⟩ := List.mem_map.1 he; exact out e' he'
  rw [← flipping_perm (order.map _), ← quiet_perm (order.map _), List.map_append, List.map_append, quiet_append, flipping_append, ← flat, ← chosen_overSets]
  -- first the flips between two levels
  have first := chosen_le (c := code d r) x₀ inner (f := fun u => quiet x (rest.map Entry.pair) * g u) fun u => Rat.mul_nonneg q₀ (g₀ u)
  have scale : ∀ (Ls : List (List (Rung Point))) (f : Nat → Rat) (k : Rat), chosen (code d r) x Ls (fun u => k * f u) = k * chosen (code d r) x Ls f := by
    intro Ls
    induction Ls with
    | nil => exact fun _ _ => rfl
    | cons L Ls ih => intro f k; simp only [chosen, ih]; rw [Rat.mul_add, ← rsum_mul]; congr 1; exact rsum_congr fun e _ => by grind
  rw [scale] at first
  have same : (floors V 0 d).flatten.map (fun e => (e.1 * x, e.bits (code d r))) = ((List.range' 0 d).flatMap (level V)).map (Entry.flip d r x) := by
    rw [flat, List.map_map]
    refine List.map_congr_left fun e he => ?_
    obtain ⟨i, _, he⟩ := List.mem_flatMap.1 he
    have key : e.key = i + 1 := of_decide_eq_true (List.mem_filter.1 he).2
    match e, key with
    | (_, none), key => simp [Entry.key] at key
    | (_, some p), _ => rfl
  rw [same] at first
  refine Rat.le_trans (le_of_same (by grind)) (Rat.le_trans first (flipping_mono (fun a ha => ?_) fun u => ?_))
  · obtain ⟨e, he, rfl⟩ := List.mem_map.1 ha
    obtain ⟨i, _, he⟩ := List.mem_flatMap.1 he
    exact ⟨unit_nonneg x₀ _, rates e (level_key he).1⟩
  · have : quiet x (rest.map Entry.pair) * g (u ^^^ 0) ≤ flipping (rest.map (Entry.flip d r x)) fun v => g (u ^^^ v) := quiet_le x₀ out fun _ => g₀ _
    rwa [Nat.xor_zero] at this

/-- So many flips of the list have the rate `n` and are seen. -/
def seenCount (d n : Nat) (V : List Entry) : Nat := V.countP fun e => !e.unseen d && e.1 == n

theorem quiet_seen {V : List Entry} (rates : ∀ e ∈ V, e.1 = 4 ∨ e.1 = 10) :
    quiet x ((V.filter fun e => !e.unseen d).map Entry.pair) = (1 - 4 * x) ^ seenCount d 4 V * (1 - 10 * x) ^ seenCount d 10 V := by
  unfold seenCount
  induction V with
  | nil => simp only [List.filter_nil, List.map_nil, quiet, List.foldr_nil, List.countP_nil, Rat.pow_zero, Rat.mul_one]
  | cons e V ih =>
    obtain ⟨h, rates⟩ := List.forall_mem_cons.1 rates
    have ih := ih rates
    rw [List.filter_cons, List.countP_cons, List.countP_cons]
    have f : ((4 : Nat) : Rat) = 4 := rfl
    have t : ((10 : Nat) : Rat) = 10 := rfl
    cases e.unseen d with
    | true => simpa using ih
    | false =>
      rw [if_pos (by decide), List.map_cons]
      show (1 - e.1 * x) * quiet x _ = _
      rw [ih]
      rcases h with h | h <;> simp only [h, f, t, Bool.not_false, Bool.true_and, Nat.reduceBEq, if_true, Bool.false_eq_true, if_false, Nat.add_zero, Rat.pow_succ] <;> grind

/-- **At most one flip of each level and no other flip that is seen.** -/
theorem seen_sets_le (x₀ : 0 ≤ x) (x₁ : 10 * x ≤ 1) {V : List Entry} (rates : ∀ e ∈ V, e.1 = 4 ∨ e.1 = 10) {g : Nat → Rat} (g₀ : ∀ u, 0 ≤ g u) :
    (1 - 4 * x) ^ seenCount d 4 V * (1 - 10 * x) ^ seenCount d 10 V * overSets x (floors V 0 d) (fun T => g (xors (T.map (sign d r)))) ≤
      flipping (V.map (Entry.flip d r x)) g := by
  have small : ∀ e ∈ V.filter fun e => !e.unseen d, (e.1 : Rat) * x ≤ 1 := fun e he => by
    rcases rates e (List.mem_filter.1 he).1 with h | h <;> rw [h]
    · rw [show ((4 : Nat) : Rat) = 4 from rfl]; grind
    · rw [show ((10 : Nat) : Rat) = 10 from rfl]; exact x₁
  have := sets_le (d := d) (r := r) x₀ small g₀
  rw [flipping_seen, quiet_seen rates] at this
  -- the flips between two levels are seen
  have same : floors (V.filter fun e => !e.unseen d) 0 d = floors V 0 d := by
    refine List.map_congr_left fun i hi => ?_
    have lt : i < d := by have := List.mem_range'_1.1 hi; omega
    rw [level, level, List.filter_filter]
    congr 1
    refine List.filter_congr fun e _ => ?_
    by_cases key : e.key = i + 1
    · rw [decide_eq_true key, Bool.true_and]
      match e, key with
      | (_, none), key => simp [Entry.key] at key
      | (_, some p), key =>
        simp only [Entry.key, Option.elim_some] at key
        simp only [Entry.unseen, Option.elim_some, Bool.not_eq_true', decide_eq_false_iff_not]
        split at key <;> omega
    · rw [decide_eq_false key, Bool.false_and]
  rwa [same] at this

/-! ## The answer of `matching` -/

/-- **H-differ for a memory**: `A` is about what is seen of the errors, the changes and above them `L(T)`.  If every lightest correction for errors in `A` has another
`L`, then the answer of `matching` is `⊥` or another value than `L(T)` at least as often as the errors are in `A`. -/
theorem matching_differs {w : Nat → Nat} (light : ∀ i, 2 * w i < 4294967296) {a b long : Nat} (odd : d % 2 = 1) (hd : 2 ≤ d) (hr : 1 ≤ r) (pos : 0 < b) (small : a ≤ b)
    (fits : 39 * (r + 1) * (d * (d + 1)) + 3 * ((r + 1) * (d ^ 2 - 1)) + long + 11 < 2 ^ 30) {A : Nat → Prop}
    (other : ∀ v, A v → ∀ y, (Net.graph { net d r with w := w }).Best (v % 2 ^ (net d r).n) y → (Net.graph { net d r with w := w }).observables y ≠ v / 2 ^ (net d r).n) {q : Rat}
    (le : q ≤ outcome (memory d r a b).den (fun s => ind (A ((memory d r a b).seen s.m))) (memory d r a b).ops .none) (propose : Nat → List Nat) :
    Derives (matching (Net.graph { net d r with w := w }) (net d r).n long propose) ((memory d r a b).withNoise (memory_proper odd hd hr pos small))
      ((memory d r a b).withNoise (memory_proper odd hd hr pos small)).noneOrOther .ge q := by
  have places := places_length (r := r) odd
  have steps := steps_length (r := r) odd
  let G := Net.graph { net d r with w := w }
  have ready : Checker.ready G (net d r).n long = true := by
    refine Net.ready (N := { net d r with w := w }) (fun i _ => light i) (fun i hi => ?_) ?_
    · obtain ⟨e, he, rfl⟩ := edge_step hi
      obtain ⟨h, -, -, -, h', -⟩ := ends_cases (r := r) odd hd he
      show (net d r).u _ < (net d r).n ∨ (net d r).v _ < (net d r).n
      rw [net_u he, net_v he, h, h']
      have := (step_ends odd he); omega
    · show 13 * (Memory.steps d r).length + 5 * (Memory.places d r).length + long + 11 < _
      generalize (r + 1) * (d ^ 2 - 1) = A at *
      rw [show 39 * (r + 1) * (d * (d + 1)) = 13 * (3 * (r + 1) * (d * (d + 1))) by grind] at fits
      omega
  let X := (memory d r a b).withNoise (memory_proper odd hd hr pos small)
  have size : (memory d r a b).detectors.length = (net d r).n := List.length_map _
  have few : ∀ T, X.seen T < 2 ^ (net d r).n := fun T => size ▸ Nat.mod_lt _ (Nat.two_pow_pos _)
  -- how likely the errors are in `A`
  have likely : X.ℙ (fun T => A (2 ^ (net d r).n * X.flips T + X.seen T)) = outcome (memory d r a b).den (fun s => ind (A ((memory d r a b).seen s.m))) (memory d r a b).ops .none := by
    refine (Circuit.withNoise_law (memory_proper odd hd hr pos small) fun s l => ind (A (2 ^ (net d r).n * l + s))).trans ?_
    show outcome _ _ _ _ = _
    congr 1; funext s
    rw [Circuit.seen, parities_join, size]
    exact congrArg (fun v => ind (A v)) (Nat.add_comm _ _)
  refine .differ_spec (A := fun T => A (2 ^ (net d r).n * X.flips T + X.seen T)) (matching_computes _ _ long propose) (matching_spec ready) (fun T _ => few T) (fun T h c is => ?_)
    (.lower (s := .eq) nofun (fun _ _ => id) (.sum _) (likely ▸ le))
  rcases is with rfl | ⟨y, best, rfl⟩
  · exact nofun
  · intro e
    have := other _ h y (by rw [Nat.mul_add_mod, Nat.mod_eq_of_lt (few T)]; exact best)
    rw [Nat.mul_add_div (Nat.two_pow_pos _), Nat.div_eq_of_lt (few T), Nat.add_zero] at this
    exact this (Option.some.inj e)

variable (d r) in
/-- **How likely it is that nothing else is seen**: the three flips of a gate are not quite independent, no preparation or measurement of a check `Z` fails, the first and
the last layer of the data qubits, and all flips of the gates and of the qubits that wait. -/
def still (p : Rat) : Rat := (1 - (8 * p / 15) ^ 2) ^ (gateCount d * r) * (1 - p) ^ (2 * (checksZ d).length * r) * (1 - 2 * p / 5) ^ (2 * (datas d).length) *
  ((1 - 4 * p / 15) ^ seenCount d 4 (flipsFrom d 0 r) * (1 - 2 * p / 3) ^ seenCount d 10 (flipsFrom d 0 r))

variable (d r) in
/-- What is seen, the changes and above them `L(T)`, is the same as for a set of `P` with at most one step from each level to the next one. -/
def Like (P : List (Point × Point) → Prop) (v : Nat) : Prop := ∃ T, (∀ e ∈ T, e ∈ steps d r) ∧ Rising 0 T ∧ P T ∧ v = xors (T.map (sign d r))

/-- **A lower end for `matching`**: the probability of the sets of flips for which every lightest `C` has `L(C) ≠ L(T)`, or of some of them (`P`). -/
theorem memory_sure (good : W.Good) (light : 2 * W.top < 4294967296) {a b long : Nat} (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r) (pos : 0 < b) (small : 4 * a ≤ b)
    (fits : 39 * (r + 1) * (d * (d + 1)) + 3 * ((r + 1) * (d ^ 2 - 1)) + long + 11 < 2 ^ 30) (propose : Nat → List Nat) {P : List (Point × Point) → Prop} (sure : ∀ T, P T → W.sure d T) :
    Derives (matching (heavy W d r).graph (net d r).n long propose) ((memory d r a b).withNoise (memory_proper odd (by omega) hr pos (by omega)))
      ((memory d r a b).withNoise (memory_proper odd (by omega) hr pos (by omega))).noneOrOther .ge
      (still d r (a / b) * overSets (a / b / 15) (floors (flipsFrom d 0 r) 0 d) fun T => ind (P T)) := by
  have b₀ : (0 : Rat) < b := by exact_mod_cast pos
  have unit : (a : Rat) / (15 * b : Nat) = a / b / 15 := by
    rw [Rat.natCast_mul]; have : ((15 : Nat) : Rat) = 15 := rfl
    have := Rat.ne_of_gt b₀; grind
  have p₁ := ratio_nonneg a b
  have p₂ : 4 * ((a : Rat) / b) ≤ 1 := by
    have h : (4 * a : Rat) ≤ b := by exact_mod_cast small
    have := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.inv_pos.2 b₀))
    rw [Rat.mul_inv_cancel _ (Rat.ne_of_gt b₀)] at this; rw [Rat.div_def]; grind
  refine matching_differs (w := fun i => W.weight d ((steps d r).getD i default)) (fun i => by have := weight_le (W := W) (d := d) ((steps d r).getD i default); (try dsimp only); omega)
    odd (by omega) hr pos (by omega) fits (A := Like d r P) (fun v ⟨T, all, rise, h, e⟩ y best => by subst e; exact sure_other good odd (by omega) all rise (sure T h) best) ?_ propose
  have calm := memory_calm (d := d) (r := r) pos small odd hr (A := Like d r P)
  have sets := seen_sets_le (d := d) (r := r) (x := a / (15 * b : Nat)) (V := flipsFrom d 0 r) (by rw [unit]; grind) (by rw [unit]; grind) (four_or_ten r 0) (g := fun v => ind (Like d r P v)) fun _ => ind_nonneg _
  have sums : overSets (a / (15 * b : Nat)) (floors (flipsFrom d 0 r) 0 d) (fun T => ind (P T)) ≤ overSets (a / (15 * b : Nat)) (floors (flipsFrom d 0 r) 0 d) fun T => ind (Like d r P (xors (T.map (sign d r)))) := by
    refine overSets_mono (by rw [unit]; grind) fun T hT => ind_mono fun h => ?_
    obtain ⟨rise, all⟩ := picked_floors d hT
    refine ⟨T, fun e he => ?_, rise, h, rfl⟩
    obtain ⟨g, hg, rfl, up, low, -⟩ := all e he
    exact flips_forward odd r 0 (by omega) g hg up (by omega)
  refine Rat.le_trans ?_ calm
  rw [unit] at sets sums ⊢
  have q₀ : 0 ≤ (1 - 4 * ((a : Rat) / b / 15)) ^ seenCount d 4 (flipsFrom d 0 r) * (1 - 10 * ((a : Rat) / b / 15)) ^ seenCount d 10 (flipsFrom d 0 r) :=
    Rat.mul_nonneg (Rat.pow_nonneg (by grind)) (Rat.pow_nonneg (by grind))
  have square : 4 * (4 * ((a : Rat) / b / 15)) * (4 * (a / b / 15)) ≤ 1 := by
    have := Rat.mul_le_mul_of_nonneg_left p₂ p₁; grind
  have κ₀ : 0 ≤ (1 - 4 * (4 * ((a : Rat) / b / 15)) * (4 * (a / b / 15))) ^ (gateCount d * r) * (1 - 15 * ((a : Rat) / b / 15)) ^ (2 * (checksZ d).length * r) *
      (1 - 6 * ((a : Rat) / b / 15)) ^ (2 * (datas d).length) :=
    Rat.mul_nonneg (Rat.mul_nonneg (Rat.pow_nonneg (by grind)) (Rat.pow_nonneg (by grind))) (Rat.pow_nonneg (by grind))
  refine Rat.le_trans (le_of_same ?_) (Rat.mul_le_mul_of_nonneg_left (Rat.le_trans (Rat.mul_le_mul_of_nonneg_left sums q₀) sets) κ₀)
  rw [still, show 1 - (8 * ((a : Rat) / b) / 15) ^ 2 = 1 - 4 * (4 * ((a : Rat) / b / 15)) * (4 * (a / b / 15)) by rw [Rat.pow_succ, Rat.pow_succ, Rat.pow_zero]; grind,
    show 1 - (a : Rat) / b = 1 - 15 * ((a : Rat) / b / 15) by grind, show 1 - 2 * ((a : Rat) / b) / 5 = 1 - 6 * ((a : Rat) / b / 15) by grind,
    show 1 - 4 * ((a : Rat) / b) / 15 = 1 - 4 * ((a : Rat) / b / 15) by grind, show 1 - 2 * ((a : Rat) / b) / 3 = 1 - 10 * ((a : Rat) / b / 15) by grind, Rat.mul_assoc]

end LerProof.Memory.Ways
