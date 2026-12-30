import LerProof.EveryEdges
import LerProof.EveryCertain
import LerProof.EveryUnion
/-!
# Sets of errors, one level after the other

Several flips of the noise lead from a place to the same next one.  Together they are one edge with one price (`share`).  So the sum over all sets with at most one flip for each level
(`overSets`) is a sum over sets of edges (`choices`), each with the product of its prices.
-/
namespace LerProof.Memory.Ways
open DecoderProof

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

/-- Different members of a larger list. -/
theorem rsum_into {α : Type} {f : α → Rat} : ∀ {l m : List α}, l.Nodup → (∀ a ∈ l, a ∈ m) → (∀ a ∈ m, 0 ≤ f a) → rsum l f ≤ rsum m f := by
  classical
  intro l
  induction l with
  | nil => intro m _ _ f₀; exact rsum_nonneg f₀
  | cons a l ih =>
    intro m nodup sub f₀
    obtain ⟨new, nodup⟩ := List.nodup_cons.1 nodup
    have perm := List.perm_cons_erase (sub a List.mem_cons_self)
    rw [rsum_perm perm, rsum_cons, rsum_cons]
    refine add_le Rat.le_refl (ih nodup (fun b hb => ?_) fun b hb => f₀ b (List.mem_of_mem_erase hb))
    exact (List.mem_erase_of_ne (by rintro rfl; exact new hb)).2 (sub b (List.mem_cons_of_mem _ hb))

variable {d r : Nat} {x : Rat}

/-! ## The steps of one level -/

variable (d r) in
/-- The steps from level `i` to the next one. -/
def tier (i : Nat) : List (Point × Point) := (steps d r).filter fun e => decide (e.1.1 = i ∧ e.2.1 = i + 1)

theorem mem_tier {i : Nat} {e : Point × Point} : e ∈ tier d r i ↔ e ∈ steps d r ∧ e.1.1 = i ∧ e.2.1 = i + 1 := by
  simp only [tier, List.mem_filter, decide_eq_true_eq]

theorem tier_nodup (i : Nat) : (tier d r i).Nodup := steps_nodup.filter _

variable (d r) in
/-- The steps of the levels `i`, …, `i + n - 1`, each with what its flips have together. -/
def tiers (V : List Entry) (i n : Nat) : List (List (Rung Point)) := (List.range' i n).map fun i => (tier d r i).map fun e => (Memory.share d r V (index d r e), e)

theorem index_inj {e e' : Point × Point} (h : e ∈ steps d r) (h' : e' ∈ steps d r) (is : index d r e = index d r e') : e = e' := by
  rw [← steps_index h, is, steps_index h']

private theorem rsum_only {α : Type} [DecidableEq α] {l : List α} (nodup : l.Nodup) {a : α} (h : a ∈ l) (f : α → Rat) : (rsum l fun b => if b = a then f b else 0) = f a := by
  induction l with
  | nil => cases h
  | cons b l ih =>
    obtain ⟨new, nodup⟩ := List.nodup_cons.1 nodup
    rw [rsum_cons]
    by_cases e : b = a
    · subst e
      rw [if_pos rfl, rsum_congr (g := fun _ => 0) fun c hc => if_neg (by rintro rfl; exact new hc), rsum_zero, Rat.add_zero]
    · rw [if_neg e, Rat.zero_add, ih nodup (by rcases List.mem_cons.1 h with h | h; exact absurd h.symm e; exact h)]

/-- **A sum over the flips of a level is a sum over its steps.** -/
theorem level_tier {V : List Entry} (forward : ∀ e ∈ V, e.stop.1 = e.start.1 + 1 → e.start.1 < d → (e.start, e.stop) ∈ steps d r) {i : Nat} (hi : i < d) (H : Point × Point → Rat) :
    (rsum ((level V i).map Entry.pair) fun e => (e.1 : Rat) * H e.2) = rsum (tier d r i) fun s => (Memory.share d r V (index d r s) : Rat) * H s := by
  -- one flip
  have one : ∀ e ∈ V, (rsum (tier d r i) fun s => (hit e.1 (e.mark d r) (index d r s) : Rat) * H s) = if e.key = i + 1 then (e.1 : Rat) * H (e.start, e.stop) else 0 := by
    intro e he
    by_cases key : e.key = i + 1
    · obtain ⟨-, h₁, h₂⟩ := level_key (W := V) (i := i) (e := e) (List.mem_filter.2 ⟨he, decide_eq_true key⟩)
      have step := forward e he (by omega) (by omega)
      have mark : e.mark d r = some (index d r (e.start, e.stop)) := by
        match e, key, step with
        | (_, none), key, _ => simp [Entry.key] at key
        | (_, some p), _, step => exact if_pos step
      rw [if_pos key, ← rsum_only (tier_nodup (d := d) (r := r) i) (mem_tier.2 ⟨step, h₁, h₂⟩) fun s => (e.1 : Rat) * H s]
      refine rsum_congr fun s hs => ?_
      unfold hit
      rw [mark]
      by_cases same : s = (e.start, e.stop)
      · rw [if_pos same, same, if_pos rfl]
      · rw [if_neg same, if_neg fun h => same (index_inj (mem_tier.1 hs).1 step (Option.some.inj h).symm)]; exact Rat.zero_mul _
    · rw [if_neg key, rsum_congr (g := fun _ => 0) fun s hs => ?_, rsum_zero]
      unfold hit
      rw [if_neg, show ((0 : Nat) : Rat) = 0 from rfl, Rat.zero_mul]
      intro mark
      obtain ⟨step, h₁, h₂⟩ := mem_tier.1 hs
      match e, key, mark with
      | (_, none), _, mark => cases mark
      | (_, some p), key, mark =>
        simp only [Entry.mark, Option.bind_some] at mark
        split at mark
        · next hp =>
          obtain rfl := index_inj hp step (Option.some.inj mark)
          exact key (by simp only [Entry.key, Option.elim_some]; rw [if_pos (by omega)]; omega)
        · cases mark
  have all : (rsum (tier d r i) fun s => (Memory.share d r V (index d r s) : Rat) * H s) = rsum V fun e => rsum (tier d r i) fun s => (hit e.1 (e.mark d r) (index d r s) : Rat) * H s := by
    rw [← rsum_comm]
    refine rsum_congr fun s _ => ?_
    rw [show Memory.share d r V (index d r s) = nsum V fun e => hit e.1 (e.mark d r) (index d r s) from rfl, nsum_cast, Rat.mul_comm, ← rsum_mul]
    exact rsum_congr fun e _ => Rat.mul_comm _ _
  rw [all, rsum_congr one, rsum_map, level, Curve.rsum_kept]
  exact rsum_congr fun e _ => by simp only [decide_eq_true_eq]; rfl

/-- No step from this level, or one of them. -/
theorem tiers_step (V : List Entry) (i n : Nat) (f : List (Point × Point) → Rat) : overSets x (tiers d r V i (n + 1)) f = overSets x (tiers d r V (i + 1) n) f +
    rsum (tier d r i) fun e => (Memory.share d r V (index d r e) : Rat) * x * overSets x (tiers d r V (i + 1) n) fun T => f (e :: T) := by
  show _ + rsum ((tier d r i).map _) _ = _
  rw [rsum_map]; rfl

theorem floors_step (V : List Entry) (i n : Nat) (f : List (Point × Point) → Rat) : overSets x (floors V i (n + 1)) f = overSets x (floors V (i + 1) n) f +
    rsum ((level V i).map Entry.pair) fun e => (e.1 : Rat) * (x * overSets x (floors V (i + 1) n) fun T => f (e.2 :: T)) := by
  show _ + rsum _ _ = _
  congr 1; exact rsum_congr fun e _ => Rat.mul_assoc _ _ _

/-- **Flips together, or one step for all flips on it**: the sum over all sets is the same. -/
theorem floors_tiers {V : List Entry} (forward : ∀ e ∈ V, e.stop.1 = e.start.1 + 1 → e.start.1 < d → (e.start, e.stop) ∈ steps d r) (n : Nat) :
    ∀ {i : Nat}, i + n ≤ d → ∀ f : List (Point × Point) → Rat, overSets x (floors V i n) f = overSets x (tiers d r V i n) f := by
  induction n with
  | zero => exact fun _ _ => rfl
  | succ n ih =>
    intro i hi f
    rw [floors_step, tiers_step, ih (i := i + 1) (by omega), rsum_congr fun e _ => by rw [ih (i := i + 1) (by omega)],
      level_tier forward (show i < d by omega) fun s => x * overSets x (tiers d r V (i + 1) n) fun T => f (s :: T)]
    congr 1
    exact rsum_congr fun s _ => by rw [Rat.mul_assoc]

/-! ## All sets of steps -/

/-- All lists with at most one of the steps for each level. -/
def choices (d r : Nat) : Nat → Nat → List (List (Point × Point))
  | _, 0 => [[]]
  | i, n + 1 => choices d r (i + 1) n ++ (tier d r i).flatMap fun e => (choices d r (i + 1) n).map (e :: ·)

/-- The product of the prices. -/
def pays (d r : Nat) (x : Rat) (V : List Entry) (T : List (Point × Point)) : Rat := T.foldr (fun e z => (Memory.share d r V (index d r e) : Rat) * x * z) 1

theorem overSets_choices (V : List Entry) (n : Nat) : ∀ (i : Nat) (f : List (Point × Point) → Rat), overSets x (tiers d r V i n) f = rsum (choices d r i n) fun T => pays d r x V T * f T := by
  induction n with
  | zero => intro i f; exact (by rw [choices, rsum_cons, rsum_nil, pays, List.foldr_nil, Rat.one_mul, Rat.add_zero]; rfl)
  | succ n ih =>
    intro i f
    rw [tiers_step, choices, rsum_append, ih, rsum_flatMap]
    congr 1
    refine rsum_congr fun e _ => ?_
    rw [ih, ← rsum_mul, rsum_map]
    refine rsum_congr fun T _ => ?_
    show _ * (pays d r x V T * _) = (_ * x * pays d r x V T) * _
    rw [Rat.mul_assoc _ (pays d r x V T)]

theorem mem_choices (n : Nat) : ∀ {i : Nat} {T : List (Point × Point)}, T ∈ choices d r i n → Rising i T ∧ ∀ e ∈ T, e ∈ steps d r ∧ i ≤ e.1.1 ∧ e.1.1 < i + n ∧ e.2.1 = e.1.1 + 1 := by
  have lower : ∀ {T : List (Point × Point)} {i j : Nat}, i ≤ j → Rising j T → Rising i T := fun {T} => by
    cases T with
    | nil => exact fun _ _ => trivial
    | cons e T => exact fun le h => ⟨Nat.le_trans le h.1, h.2⟩
  induction n with
  | zero => intro i T h; obtain rfl := List.mem_singleton.1 h; exact ⟨trivial, nofun⟩
  | succ n ih =>
    intro i T h
    rcases List.mem_append.1 h with h | h
    · obtain ⟨a, b⟩ := ih h
      exact ⟨lower (Nat.le_succ i) a, fun e he => by have := b e he; exact ⟨this.1, by omega, by omega, this.2.2.2⟩⟩
    · obtain ⟨e, he, h⟩ := List.mem_flatMap.1 h
      obtain ⟨T, hT, rfl⟩ := List.mem_map.1 h
      obtain ⟨a, b⟩ := ih hT
      obtain ⟨step, h₁, h₂⟩ := mem_tier.1 he
      refine ⟨⟨by omega, by omega, by rw [h₂]; exact a⟩, List.forall_mem_cons.2 ⟨⟨step, by omega, by omega, by omega⟩, fun e he => ?_⟩⟩
      have := b e he; exact ⟨this.1, by omega, by omega, this.2.2.2⟩

theorem choices_nodup (n : Nat) : ∀ i, (choices d r i n).Nodup := by
  induction n with
  | zero => intro i; exact List.pairwise_singleton _ _
  | succ n ih =>
    intro i
    have first {e : Point × Point} {T : List (Point × Point)} (he : e ∈ tier d r i) (h : e :: T ∈ choices d r (i + 1) n) : False := by
      have := ((mem_choices n h).2 e List.mem_cons_self).2.1
      have := (mem_tier.1 he).2.1; omega
    refine List.nodup_append.2 ⟨ih _, ?_, fun T hT T' hT' e => ?_⟩
    · refine nodup_flatMap (tier_nodup i) (fun e _ => nodup_map (ih _) fun T _ T' _ h => (List.cons.inj h).2) fun e _ e' _ T hT hT' => ?_
      obtain ⟨_, _, rfl⟩ := List.mem_map.1 hT
      obtain ⟨_, _, h⟩ := List.mem_map.1 hT'
      exact (List.cons.inj h).1.symm
    · subst e
      obtain ⟨e, he, h⟩ := List.mem_flatMap.1 hT'
      obtain ⟨T', _, rfl⟩ := List.mem_map.1 h
      exact first he hT

end LerProof.Memory.Ways
