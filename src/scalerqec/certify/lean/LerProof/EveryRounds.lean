import LerProof.EveryMeets
/-!
# A sum over sets of errors grows with each round at least as much as with the round before

`F n` is the sum of `f` over the sets with at most one flip of each level in a memory of `n` rounds.  The memory of `n + 2` rounds has two memories of `n + 1` rounds in it,
the first one and the last one, and both have the `n` rounds in the middle.  So `F (n + 1) + F (n + 1) ≤ F (n + 2) + F n`, if `f` is the same in every layer (`grows`), and

    F (s + n) ≥ F s + n · (F s - F (s - 1))        (`grows_on`)

Two memories, with `s` and with `s - 1` rounds, are enough for every number of rounds.
-/
namespace LerProof.Memory.Ways
open DecoderProof

variable {W : Weights} {d : Nat} {x : Rat} {f : List (Point × Point) → Rat}

theorem level_append (A B : List Entry) (i : Nat) : level (A ++ B) i = level A i ++ level B i := List.filter_append ..

private theorem term_mono (x₀ : 0 ≤ x) {Ls Ks : List (List (Rung Point))} (l : List (Rung Point)) {g h : Rung Point → List (Point × Point) → Rat}
    (le : ∀ e, overSets x Ls (g e) ≤ overSets x Ks (h e)) : (rsum l fun e => e.1 * x * overSets x Ls (g e)) ≤ rsum l fun e => e.1 * x * overSets x Ks (h e) :=
  rsum_le fun e _ => Rat.mul_le_mul_of_nonneg_left (le e) (Rat.mul_nonneg Rat.natCast_nonneg x₀)

/-- More flips, a larger sum. -/
theorem overSets_more (x₀ : 0 ≤ x) (A B C : List Entry) (n : Nat) : ∀ (i : Nat) {f : List (Point × Point) → Rat}, (∀ T, 0 ≤ f T) →
    overSets x (floors B i n) f ≤ overSets x (floors (A ++ (B ++ C)) i n) f := by
  induction n with
  | zero => exact fun _ _ _ => Rat.le_refl
  | succ n ih =>
    intro i f f₀
    have rest (l : List Entry) : 0 ≤ rsum ((level l i).map Entry.pair) fun e => e.1 * x * overSets x (floors (A ++ (B ++ C)) (i + 1) n) fun T => f (e.2 :: T) :=
      rsum_nonneg fun e _ => Rat.mul_nonneg (Rat.mul_nonneg Rat.natCast_nonneg x₀) (overSets_nonneg x₀ _ fun _ => f₀ _)
    have one := ih (i + 1) f₀
    have two := term_mono x₀ ((level B i).map Entry.pair) fun e => ih (i + 1) (f := fun T => f (e.2 :: T)) fun _ => f₀ _
    have := rest A; have := rest C
    rw [floors_succ, floors_succ, overSets, overSets, level_append, level_append, List.map_append, List.map_append, rsum_append, rsum_append]
    grind

/-- **What two lists of flips have in common counts twice, once for each.** -/
theorem overSets_cross (x₀ : 0 ≤ x) (A B C : List Entry) (n : Nat) : ∀ (i : Nat) {f : List (Point × Point) → Rat}, (∀ T, 0 ≤ f T) →
    overSets x (floors (A ++ B) i n) f + overSets x (floors (B ++ C) i n) f ≤ overSets x (floors (A ++ (B ++ C)) i n) f + overSets x (floors B i n) f := by
  induction n with
  | zero => exact fun _ _ _ => Rat.le_refl
  | succ n ih =>
    intro i f f₀
    have one := ih (i + 1) f₀
    have left := term_mono x₀ ((level A i).map Entry.pair) fun e => overSets_more x₀ [] (A ++ B) C n (i + 1) (f := fun T => f (e.2 :: T)) fun _ => f₀ _
    have right := term_mono x₀ ((level C i).map Entry.pair) fun e => overSets_more x₀ A (B ++ C) [] n (i + 1) (f := fun T => f (e.2 :: T)) fun _ => f₀ _
    have both : (rsum ((level B i).map Entry.pair) fun e => e.1 * x * overSets x (floors (A ++ B) (i + 1) n) fun T => f (e.2 :: T)) +
        (rsum ((level B i).map Entry.pair) fun e => e.1 * x * overSets x (floors (B ++ C) (i + 1) n) fun T => f (e.2 :: T)) ≤
        (rsum ((level B i).map Entry.pair) fun e => e.1 * x * overSets x (floors (A ++ (B ++ C)) (i + 1) n) fun T => f (e.2 :: T)) +
        (rsum ((level B i).map Entry.pair) fun e => e.1 * x * overSets x (floors B (i + 1) n) fun T => f (e.2 :: T)) := by
      rw [← rsum_add, ← rsum_add]
      refine rsum_le fun e _ => ?_
      rw [← Rat.mul_add, ← Rat.mul_add]
      exact Rat.mul_le_mul_of_nonneg_left (ih (i + 1) fun _ => f₀ _) (Rat.mul_nonneg Rat.natCast_nonneg x₀)
    rw [List.append_nil] at right
    rw [List.nil_append, List.append_assoc] at left
    simp only [floors_succ, overSets, level_append, List.map_append, rsum_append]
    grind

/-- The same errors `t` layers later. -/
def moved (t : Nat) (T : List (Point × Point)) : List (Point × Point) := T.map fun e => (later t e.1, later t e.2)

theorem overSets_later (t : Nat) (V : List Entry) (n : Nat) : ∀ (i : Nat) (f : List (Point × Point) → Rat),
    overSets x (floors (V.map (Entry.later t)) i n) f = overSets x (floors V i n) fun T => f (moved t T) := by
  have key (e : Entry) : (e.later t).key = e.key := by obtain ⟨n, _ | e⟩ := e <;> rfl
  induction n with
  | zero => exact fun _ _ => rfl
  | succ n ih =>
    intro i f
    rw [floors_succ, floors_succ, overSets, overSets, ih]
    refine congrArg _ ?_
    rw [show level (V.map (Entry.later t)) i = (level V i).map (Entry.later t) by
      rw [level, List.filter_map, level]; exact congrArg _ (List.filter_congr fun e _ => by simp only [Function.comp, key]), rsum_map, rsum_map, rsum_map]
    refine rsum_congr fun e he => ?_
    have is := of_decide_eq_true (List.mem_filter.1 he).2
    obtain ⟨n, _ | e⟩ := e
    · cases is
    · rw [ih]; rfl

variable (d x f) in
/-- The sum over the sets of a memory with `n` rounds. -/
def among (n : Nat) : Rat := overSets x (floors (flipsFrom d 0 n) 0 d) f

theorem grows (x₀ : 0 ≤ x) (f₀ : ∀ T, 0 ≤ f T) (same : ∀ t T, f (moved t T) = f T) (n : Nat) : among d x f (n + 1) + among d x f (n + 1) ≤ among d x f (n + 2) + among d x f n := by
  have shift (m : Nat) : overSets x (floors (flipsFrom d 1 m) 0 d) f = among d x f m := by
    rw [show flipsFrom d 1 m = (flipsFrom d 0 m).map (Entry.later 1) by rw [← flipsFrom_later], overSets_later]
    simp only [same]; rfl
  have split : flipsFrom d 1 (n + 1) = flipsFrom d 1 n ++ (roundFlips d (1 + n) ++ flipsFrom d (1 + n + 1) 0) := flipsFrom_split n 0 1
  have := overSets_cross x₀ (dataFlips d 0 ++ roundFlips d 0) (flipsFrom d 1 n) (roundFlips d (1 + n) ++ flipsFrom d (1 + n + 1) 0) d 0 f₀
  rw [← split, shift, shift] at this
  simpa only [among, flipsFrom, List.append_assoc] using this

/-- **Two memories for every number of rounds.** -/
theorem grows_on (x₀ : 0 ≤ x) (f₀ : ∀ T, 0 ≤ f T) (same : ∀ t T, f (moved t T) = f T) (s n : Nat) :
    among d x f (s + 1) + n * (among d x f (s + 1) - among d x f s) ≤ among d x f (s + 1 + n) := by
  have more (n : Nat) : among d x f (s + 1) - among d x f s ≤ among d x f (s + 1 + n) - among d x f (s + n) := by
    induction n with
    | zero => exact Rat.le_refl
    | succ n ih =>
      have := grows (d := d) x₀ f₀ same (s + n)
      rw [show s + 1 + (n + 1) = s + n + 2 by omega, show s + (n + 1) = s + n + 1 by omega]
      rw [show s + 1 + n = s + n + 1 by omega] at ih
      grind
  induction n with
  | zero => rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.zero_mul, Rat.add_zero]; exact Rat.le_refl
  | succ n ih =>
    have := more (n + 1)
    rw [show s + (n + 1) = s + 1 + n by omega] at this
    rw [Rat.natCast_add, show ((1 : Nat) : Rat) = 1 from rfl]
    grind

/-! ## What is the same in every layer -/

theorem bridge_later (t : Nat) (P Q : Point) : W.bridge (later t P) (later t Q) = W.bridge P Q := by
  obtain ⟨l, a, b⟩ := P
  obtain ⟨l', a', b'⟩ := Q
  simp only [Weights.bridge, later]
  have a : (b + t ≤ b' + t ∧ b' + t ≤ b + t + (l' - l)) ↔ (b ≤ b' ∧ b' ≤ b + (l' - l)) := by omega
  have b : (b' + t + 1 = b + t ∨ b' + t = b + t + (l' - l) + 1) ↔ (b' + 1 = b ∨ b' = b + (l' - l) + 1) := by omega
  simp only [a, b]

theorem gaps_later (t : Nat) (T : List (Point × Point)) : ∀ o : Option Point, W.gaps (o.map (later t)) (moved t T) = W.gaps o T := by
  induction T with
  | nil => intro o; rfl
  | cons e T ih =>
    intro o
    have := ih (some e.2)
    rw [Option.map_some] at this
    rw [moved, List.map_cons, Weights.gaps, Weights.gaps, ← moved, this]
    cases o with
    | none => rfl
    | some P => simp only [Option.map_some, Option.elim_some, bridge_later]

theorem taken_later (t : Nat) (T : List (Point × Point)) : W.taken d (moved t T) = W.taken d T := by
  rw [Weights.taken, Weights.taken, moved, List.map_map]; rfl

theorem sure_later (t : Nat) (T : List (Point × Point)) : W.sure d (moved t T) ↔ W.sure d T := by
  have := gaps_later (W := W) t T none
  rw [Option.map_none] at this
  rw [Weights.sure, Weights.sure, this, taken_later]

end LerProof.Memory.Ways
