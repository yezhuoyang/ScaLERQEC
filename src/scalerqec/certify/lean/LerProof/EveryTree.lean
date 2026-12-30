import LerProof.EveryTiers
import LerProof.EveryScore
/-!
# The sum over all sets of errors, word for word

What can spoil a set of errors depends only on its word: the levels of the errors, and level and weight of the additional step.  So the sum over all sets is a sum over words
(`tree`): for each word the sum of the products of the prices, times a number `g` of the word.  The errors are chosen from the near side to the far one.  What counts of the errors
chosen so far is the column where the last one ends: `m u` is at least the sum over all of them that end in column `u` of one layer.  All layers are alike, so `tree` is the sum for one
layer, and `trees_le` has the factor `r + 1`.
-/
namespace LerProof.Memory.Ways
open DecoderProof

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

private theorem rsum_same {α : Type} (l : List α) (c : Rat) : rsum l (fun _ => c) = l.length * c := by
  induction l with
  | nil => exact (Rat.zero_mul c).symm
  | cons a l ih =>
    rw [rsum_cons, ih, List.length_cons, Rat.natCast_add, show ((1 : Nat) : Rat) = 1 from rfl]; grind

/-! ## Places of one level -/

/-- The columns of a level. -/
def cols (d a : Nat) : List Nat := List.range' ((a + 1) / 2) ((d + 1) / 2)

/-- The places of a level. -/
def rank (d r a : Nat) : List Point := (cols d a).flatMap fun u => (List.range (r + 1)).map fun t => (a, u, u + t)

variable {d r : Nat} {x : Rat}

theorem mem_rank (odd : d % 2 = 1) {a : Nat} (ha : a ≤ d) {P : Point} : P ∈ rank d r a ↔ Here d r P ∧ P.1 = a := by
  obtain ⟨l, u, v⟩ := P
  simp only [rank, cols, List.mem_flatMap, List.mem_map, List.mem_range, List.mem_range'_1, Here, Prod.mk.injEq]
  constructor
  · rintro ⟨c, hc, t, ht, rfl, rfl, rfl⟩; omega
  · intro h; exact ⟨u, by omega, v - u, by omega, by omega, rfl, by omega⟩

theorem rsum_rank (a : Nat) (f : Nat → Rat) : rsum (rank d r a) (fun P => f P.2.1) = ((r : Rat) + 1) * rsum (cols d a) f := by
  rw [rank, rsum_flatMap, ← rsum_mul]
  refine rsum_congr fun u _ => ?_
  rw [rsum_map]
  show rsum (List.range (r + 1)) (fun _ => f u) = _
  rw [rsum_same, List.length_range, Rat.natCast_add]; rfl

/-- At most as many members have a property as a list has members. -/
theorem few_have {α : Type} {l m : List α} (nodup : l.Nodup) (p : α → Prop) [DecidablePred p] (h : ∀ a ∈ l, p a → a ∈ m) : (rsum l fun a => if p a then (1 : Rat) else 0) ≤ m.length := by
  have := Curve.rsum_kept l (fun a => decide (p a)) fun _ => (1 : Rat)
  simp only [decide_eq_true_eq] at this
  rw [← this]
  refine Rat.le_trans (rsum_into (nodup.filter _) (m := m) (fun a ha => ?_) fun _ _ => by decide) (le_of_same (by rw [rsum_same, Rat.mul_one]))
  obtain ⟨h₁, h₂⟩ := List.mem_filter.1 ha
  exact h a h₁ (of_decide_eq_true h₂)

/-! ## The three kinds of gaps -/

/-- What an additional step costs: none, one in time, one sideways. -/
def toll (W : Weights) : Nat → Nat
  | 0 => 0
  | 1 => W.kind (0, 0, 1)
  | _ => W.kind (0, 1, 0)

/-- The gap from `P` to `Q` is of this kind. -/
def Turn : Nat → Point → Point → Prop
  | 0, P, Q => (P.2.1 ≤ Q.2.1 ∧ Q.2.1 ≤ P.2.1 + (Q.1 - P.1)) ∧ P.2.2 ≤ Q.2.2 ∧ Q.2.2 ≤ P.2.2 + (Q.1 - P.1)
  | 1, P, Q => (P.2.1 ≤ Q.2.1 ∧ Q.2.1 ≤ P.2.1 + (Q.1 - P.1)) ∧ (Q.2.2 + 1 = P.2.2 ∨ Q.2.2 = P.2.2 + (Q.1 - P.1) + 1)
  | _, P, Q => (Q.2.1 + 1 = P.2.1 ∨ Q.2.1 = P.2.1 + (Q.1 - P.1) + 1) ∧ P.2.2 ≤ Q.2.2 ∧ Q.2.2 ≤ P.2.2 + (Q.1 - P.1)

instance (τ : Nat) (P Q : Point) : Decidable (Turn τ P Q) := by unfold Turn; split <;> infer_instance

theorem bridge_turn {W : Weights} {P Q : Point} {F : Nat → Rat} (F₀ : ∀ z, 0 ≤ F z) : (W.bridge P Q).elim 0 F ≤ rsum [0, 1, 2] fun τ => if Turn τ P Q then F (toll W τ) else 0 := by
  have pos (τ : Nat) : 0 ≤ if Turn τ P Q then F (toll W τ) else 0 := by split; exact F₀ _; exact Rat.le_refl
  have a := pos 0
  have b := pos 1
  have c := pos 2
  simp only [rsum_cons, rsum_nil]
  unfold Weights.bridge
  split
  · next h =>
    split
    · next h' => rw [if_pos (show Turn 0 P Q from ⟨h, h'⟩)] at a ⊢; simp only [Option.elim_some]; show F (toll W 0) ≤ _; grind
    split
    · next h' => rw [if_pos (show Turn 1 P Q from ⟨h, h'⟩)] at b ⊢; simp only [Option.elim_some]; show F (toll W 1) ≤ _; grind
    · simp only [Option.elim_none]; grind
  split
  · next h => rw [if_pos (show Turn 2 P Q from h)] at c ⊢; simp only [Option.elim_some]; show F (toll W 2) ≤ _; grind
  · simp only [Option.elim_none]; grind

/-- The sum over the places of one level with such a gap to a place in column `u`, `n` levels above, for each number `m` of their columns. -/
def window (τ : Nat) (cs : List Nat) (n : Nat) (m : Nat → Nat) (u : Nat) : Nat :=
  match τ with
  | 0 => (n + 1) * nsum cs fun c => if c ≤ u ∧ u ≤ c + n then m c else 0
  | 1 => 2 * nsum cs fun c => if c ≤ u ∧ u ≤ c + n then m c else 0
  | _ => (n + 1) * nsum cs fun c => if u + 1 = c ∨ u = c + n + 1 then m c else 0

theorem window_le (τ a : Nat) (m : Nat → Nat) (Q : Point) : (rsum (rank d r a) fun P => (m P.2.1 : Rat) * if Turn τ P Q then 1 else 0) ≤ window τ (cols d a) (Q.1 - a) m Q.2.1 := by
  -- one column
  have column {c : Nat} {A : Prop} [Decidable A] {B : Nat → Prop} [DecidablePred B] {C : Nat → Prop} [DecidablePred C] {l : Nat → List Nat} (h : ∀ u t, C (u + t) → t ∈ l u) (len : ∀ u, (l u).length = c) (u : Nat)
      (is : ∀ t, B t ↔ A ∧ C (u + t)) : (rsum (List.range (r + 1)) fun t => (m u : Rat) * if B t then 1 else 0) ≤ (c : Rat) * ((if A then m u else 0 : Nat) : Rat) := by
    by_cases hA : A
    · have := few_have (l := List.range (r + 1)) (m := l u) List.nodup_range B fun t _ ht => h u t ((is t).1 ht).2
      rw [len] at this
      rw [rsum_mul, if_pos hA, Rat.mul_comm (c : Rat)]
      exact Rat.mul_le_mul_of_nonneg_left this Rat.natCast_nonneg
    · rw [if_neg hA, rsum_congr (g := fun _ => 0) fun t _ => by rw [if_neg fun h => hA ((is t).1 h).1, Rat.mul_zero], rsum_zero]
      exact le_of_same (Rat.mul_zero _).symm
  have all {c : Nat} {f : Nat → Nat} (h : ∀ u ∈ cols d a, (rsum (List.range (r + 1)) fun t => (m u : Rat) * if Turn τ (a, u, u + t) Q then 1 else 0) ≤ (c : Rat) * (f u : Rat)) :
      (rsum (rank d r a) fun P => (m P.2.1 : Rat) * if Turn τ P Q then 1 else 0) ≤ ((c * nsum (cols d a) f : Nat) : Rat) := by
    rw [rank, rsum_flatMap, Rat.natCast_mul, nsum_cast, ← rsum_mul]
    exact rsum_le fun u hu => by rw [rsum_map]; exact h u hu
  have near : ∀ u t, u + t ≤ Q.2.2 ∧ Q.2.2 ≤ u + t + (Q.1 - a) → t ∈ (List.range (Q.1 - a + 1)).map fun k => Q.2.2 - u - k := fun u t h =>
    List.mem_map.2 ⟨Q.2.2 - (u + t), List.mem_range.2 (by omega), by omega⟩
  have two : ∀ u t, Q.2.2 + 1 = u + t ∨ Q.2.2 = u + t + (Q.1 - a) + 1 → t ∈ [Q.2.2 + 1 - u, Q.2.2 - (Q.1 - a) - 1 - u] := fun u t h => by
    simp only [List.mem_cons, List.not_mem_nil, or_false]; omega
  match τ with
  | 0 => exact all fun u _ => column (C := fun v => v ≤ Q.2.2 ∧ Q.2.2 ≤ v + (Q.1 - a)) near (fun _ => by rw [List.length_map, List.length_range]) u fun t => Iff.rfl
  | 1 => exact all fun u _ => column (C := fun v => Q.2.2 + 1 = v ∨ Q.2.2 = v + (Q.1 - a) + 1) two (fun _ => rfl) u fun t => Iff.rfl
  | _ + 2 => exact all fun u _ => column (C := fun v => v ≤ Q.2.2 ∧ Q.2.2 ≤ v + (Q.1 - a)) near (fun _ => by rw [List.length_map, List.length_range]) u fun t => Iff.rfl

/-! ## The steps to one level -/

variable (d) in
/-- The price of a step from level `i`, column `u`. -/
def pay (i u α β : Nat) : Nat := fifteenths d ((i, u, 0), (i + 1, u + α, β))

variable (d) in
/-- `F` for the columns of level `i`, and zero for all others. -/
def onLevel (i : Nat) (F : Nat → Nat) (u : Nat) : Nat := bif Nat.ble i (2 * u) && Nat.ble (2 * u) (i + d) then F u else 0

theorem onLevel_eq {i u : Nat} (F : Nat → Nat) (h : i ≤ 2 * u ∧ 2 * u ≤ i + d) : onLevel d i F u = F u := by
  rw [onLevel, Nat.ble_eq_true_of_le h.1, Nat.ble_eq_true_of_le h.2]; rfl

variable (d) in
/-- The prices of all steps to column `u` of level `i + 1`, each with the number of its column. -/
def paidAll (i : Nat) (F : Nat → Nat) (u : Nat) : Nat := nsum [0, 1] fun α => (pay d i (u - α) α 0 + pay d i (u - α) α 1) * F (u - α)

private theorem tier_all (odd : d % 2 = 1) {i : Nat} (hi : i < d) (F : Nat → Nat) {O : Point → Rat} (O₀ : ∀ Q, 0 ≤ O Q) :
    (rsum (tier d r i) fun e => (fifteenths d e : Rat) * F e.1.2.1 * O e.2) ≤ rsum (rank d r (i + 1)) fun Q => (paidAll d i F Q.2.1 : Rat) * O Q := by
  let back (Q : Point) (δ : Nat × Nat) : Point × Point := ((i, Q.2.1 - δ.1, Q.2.2 - δ.2), Q)
  have pos (e : Point × Point) : 0 ≤ (fifteenths d e : Rat) * F e.1.2.1 * O e.2 := Rat.mul_nonneg (Rat.mul_nonneg Rat.natCast_nonneg Rat.natCast_nonneg) (O₀ _)
  refine Rat.le_trans (rsum_into (tier_nodup i) (m := (rank d r (i + 1)).flatMap fun Q => [(0, 0), (0, 1), (1, 0), (1, 1)].map (back Q)) (fun e he => ?_) fun e _ => pos e) (le_of_same ?_)
  · obtain ⟨step, h₁, h₂⟩ := mem_tier.1 he
    obtain ⟨δ, hδ, is, here, here', -⟩ := (mem_steps odd).1 step
    refine List.mem_flatMap.2 ⟨e.2, (mem_rank odd (by omega)).2 ⟨here', h₂⟩, List.mem_map.2 ⟨δ.2, ?_, ?_⟩⟩
    · have : e.2.1 = e.1.1 + δ.1 := by rw [is]; rfl
      simp only [kinds, List.mem_cons, List.not_mem_nil, or_false] at hδ
      rcases hδ with rfl | rfl | rfl | rfl | rfl | rfl <;> first | (simp; done) | (simp only at this; omega)
    · obtain ⟨⟨l, u, v⟩, Q⟩ := e
      simp only at is h₁; subst is
      simp only [back, shift, Prod.mk.injEq, and_true]; omega
  · rw [rsum_flatMap]
    refine rsum_congr fun Q hQ => ?_
    obtain ⟨here, level⟩ := (mem_rank odd (by omega)).1 hQ
    unfold Here at here
    have fee {α β : Nat} (hα : α ≤ 1) (hβ : β ≤ 1) : fifteenths d (back Q (α, β)) = pay d i (Q.2.1 - α) α β := by
      unfold pay fifteenths
      simp only [back, level, Nat.sub_add_cancel (show α ≤ Q.2.1 by omega)]
      have a : (Q.2.2 - β = Q.2.2) = (0 = β) := by simp only [eq_iff_iff]; omega
      simp only [a]
    simp only [List.map_cons, List.map_nil, rsum_cons, rsum_nil, paidAll, nsum_cons, nsum_nil]
    rw [fee (by omega) (by omega), fee (by omega) (by omega), fee (by omega) (by omega), fee (by omega) (by omega)]
    simp only [back, Rat.natCast_add, Rat.natCast_mul, Nat.sub_zero]
    have z : ((0 : Nat) : Rat) = 0 := rfl
    rw [z]
    generalize (F Q.2.1 : Rat) = f, (F (Q.2.1 - 1) : Rat) = f', (pay d i Q.2.1 0 0 : Rat) = a, (pay d i Q.2.1 0 1 : Rat) = b, (pay d i (Q.2.1 - 1) 1 0 : Rat) = c, (pay d i (Q.2.1 - 1) 1 1 : Rat) = e
    grind

variable (d) in
/-- The same, only with the columns of level `i`. -/
def paid (i : Nat) (F : Nat → Nat) : Nat → Nat := paidAll d i (onLevel d i F)

theorem tier_into (odd : d % 2 = 1) {i : Nat} (hi : i < d) (F : Nat → Nat) {O : Point → Rat} (O₀ : ∀ Q, 0 ≤ O Q) :
    (rsum (tier d r i) fun e => (fifteenths d e : Rat) * F e.1.2.1 * O e.2) ≤ rsum (rank d r (i + 1)) fun Q => (paid d i F Q.2.1 : Rat) * O Q := by
  refine Rat.le_trans (le_of_same (rsum_congr fun e he => ?_)) (tier_all odd hi (onLevel d i F) O₀)
  obtain ⟨step, h₁, -⟩ := mem_tier.1 he
  obtain ⟨-, -, -, here, -⟩ := (mem_steps odd).1 step
  unfold Here at here
  rw [onLevel_eq F (by omega)]

/-! ## Words -/

/-- The word of some errors: the sum of `2 ^ l` over their levels, and level and weight of the additional step. -/
abbrev Spell := Nat × Nat × Nat

/-- One more error, from level `i`, after a gap from level `a` with an additional step of the weight `z`. -/
def noted (s : Spell) (a z i : Nat) : Spell := (s.1 + 2 ^ i, if z = 0 then s.2 else (a, z))

/-- The word of the errors `T` that go on from `o`. -/
def spell (W : Weights) : Spell → Option Point → List (Point × Point) → Spell
  | s, _, [] => s
  | s, o, e :: T => spell W (noted s (o.elim 0 (·.1)) ((W.hop o e.1).getD 0) e.1.1) (some e.2) T

variable (W : Weights) (d) (h : Nat) (g : Spell → Nat)

/-- The columns where one more error may end, after a gap of this kind, each with the sum of all products. -/
def carry (τ a i : Nat) (m : Nat → Nat) : Nat → Nat := paid d i (window τ (cols d a) (i - a) m)

/-- **The sum over all sets that go on from level `a`**, for one layer: `k` levels from `i` on are left, the gaps may cost at most `j`, and there are `n` errors with the word `s`. -/
def tree : Nat → Nat → Nat → Nat → Nat → Spell → (Nat → Nat) → Nat
  | 0, _, a, _, n, s, m => if n = h then nsum (cols d a) m * g s else 0
  | k + 1, i, a, j, n, s, m => tree k (i + 1) a j n s m + nsum [0, 1, 2] fun τ =>
      if toll W τ + W.loss d i ≤ j then tree k (i + 1) (i + 1) (j - toll W τ - W.loss d i) (n + 1) (noted s a (toll W τ) i) (carry d τ a i m) else 0

/-- **The sum over all sets**, for one layer: no error up to level `i`. -/
def trees : Nat → Nat → Nat → Nat
  | 0, _, _ => 0
  | k + 1, i, j => trees k (i + 1) j + if W.loss d i ≤ j then tree d W h g k (i + 1) (i + 1) (j - W.loss d i) 1 (2 ^ i, 0, 0) (paid d i fun _ => 1) else 0

variable {W d h g}

theorem overSets_zero (Ls : List (List (Rung Point))) {f : List (Point × Point) → Rat} (h : ∀ T, f T = 0) : overSets x Ls f = 0 := by
  rw [show f = fun _ => 0 from funext h]
  clear h
  induction Ls with
  | nil => rfl
  | cons L Ls ih => rw [overSets, ih, rsum_congr (g := fun _ => 0) fun e _ => Rat.mul_zero _, rsum_zero, Rat.add_zero]

variable (W d h g x) in
/-- What the sets add that go on from `o`. -/
noncomputable def goes (V : List Entry) (r k i : Nat) (o : Option Point) (j n : Nat) (s : Spell) : Rat :=
  overSets x (tiers d r V i k) fun T => ind (Within W d h j o n T) * g (spell W s o T)

variable {V : List Entry}

theorem goes_nonneg (x₀ : 0 ≤ x) (k i : Nat) (o : Option Point) (j n : Nat) (s : Spell) : 0 ≤ goes d x W h g V r k i o j n s :=
  overSets_nonneg x₀ _ fun _ => Rat.mul_nonneg (ind_nonneg _) Rat.natCast_nonneg

/-- One of the errors is the next one. -/
theorem goes_cons (k i : Nat) (o : Option Point) (j n : Nat) (s : Spell) (e : Point × Point) :
    (overSets x (tiers d r V i k) fun T => ind (Within W d h j o n (e :: T)) * g (spell W s o (e :: T))) =
      (W.hop o e.1).elim 0 fun z => if z + W.loss d e.1.1 ≤ j then goes d x W h g V r k i (some e.2) (j - z - W.loss d e.1.1) (n + 1) (noted s (o.elim 0 (·.1)) z e.1.1) else 0 := by
  cases hop : W.hop o e.1 with
  | none =>
    rw [Option.elim_none]
    refine overSets_zero _ fun T => ?_
    rw [ind_false, Rat.zero_mul]
    rintro ⟨z, h, _⟩
    unfold Weights.hop at hop
    rw [Weights.gaps, hop] at h; cases h
  | some z =>
    rw [Option.elim_some]
    have cons (T : List (Point × Point)) : Within W d h j o n (e :: T) ↔ z + W.loss d e.1.1 ≤ j ∧ Within W d h (j - z - W.loss d e.1.1) (some e.2) (n + 1) T := by
      unfold Weights.hop at hop
      simp only [Within, Weights.gaps, hop, Option.bind_some, Option.map_eq_some_iff, List.map_cons, List.sum_cons, List.length_cons]
      constructor
      · rintro ⟨_, ⟨x, g, rfl⟩, le, len⟩; exact ⟨by omega, x, g, by omega, by omega⟩
      · rintro ⟨le, x, g, le', len⟩; exact ⟨_, ⟨x, g, rfl⟩, by omega, by omega⟩
    split
    · next le =>
      unfold goes
      congr 1; funext T
      rw [show ind (Within W d h j o n (e :: T)) = ind (Within W d h (j - z - W.loss d e.1.1) (some e.2) (n + 1) T) from congrArg ind (propext ((cons T).trans (and_iff_right le))), spell, hop]; rfl
    · next le => exact overSets_zero _ fun T => by rw [ind_false fun h => le ((cons T).1 h).1, Rat.zero_mul]

theorem goes_succ (k i : Nat) (o : Option Point) (j n : Nat) (s : Spell) : goes d x W h g V r (k + 1) i o j n s = goes d x W h g V r k (i + 1) o j n s +
    rsum (tier d r i) fun e => (Memory.share d r V (index d r e) : Rat) * x * (W.hop o e.1).elim 0 fun z =>
      if z + W.loss d i ≤ j then goes d x W h g V r k (i + 1) (some e.2) (j - z - W.loss d i) (n + 1) (noted s (o.elim 0 (·.1)) z i) else 0 := by
  rw [goes, tiers_step]
  congr 1
  refine rsum_congr fun e he => ?_
  rw [goes_cons, (mem_tier.1 he).2.1]

/-- The order of three sums. -/
theorem exchange {α β γ : Type} (R : List α) (E : List β) (L : List γ) (m : α → Rat) (c : β → Rat) (t : γ → α → β → Prop) [∀ τ P e, Decidable (t τ P e)] (O : γ → β → Rat) :
    (rsum R fun P => m P * rsum E fun e => c e * rsum L fun τ => if t τ P e then O τ e else 0) = rsum L fun τ => rsum E fun e => c e * (rsum R fun P => m P * if t τ P e then 1 else 0) * O τ e := by
  rw [rsum_congr (g := fun P => rsum L fun τ => rsum E fun e => m P * (c e * if t τ P e then O τ e else 0)) fun P _ => ?_, rsum_comm]
  · refine rsum_congr fun τ _ => ?_
    rw [rsum_comm]
    refine rsum_congr fun e _ => ?_
    rw [Rat.mul_assoc, Rat.mul_comm (rsum _ _), ← rsum_mul, ← rsum_mul]
    refine rsum_congr fun P _ => ?_
    split <;> grind
  · show _ = rsum L fun τ => rsum E fun e => _
    rw [rsum_comm L E, ← rsum_mul]
    refine rsum_congr fun e _ => ?_
    rw [← rsum_mul, ← rsum_mul]

private theorem tidy (a b c z : Rat) : a * b * c + a * c * z = a * (b + z) * c := by grind

theorem nat_ite (p : Prop) [Decidable p] (n : Nat) : ((if p then n else 0 : Nat) : Rat) = if p then (n : Rat) else 0 := by split <;> rfl

/-- **The sum over all sets that go on from one level.** -/
theorem tree_le (odd : d % 2 = 1) (x₀ : 0 ≤ x) (price : ∀ e ∈ steps d r, Memory.share d r V (index d r e) ≤ fifteenths d e) (k : Nat) : ∀ {i a j n : Nat} {s : Spell} {m : Nat → Nat}, a ≤ i → i + k = d →
    x ^ n * rsum (rank d r a) (fun P => (m P.2.1 : Rat) * goes d x W h g V r k i (some P) j n s) ≤ ((r : Rat) + 1) * (tree d W h g k i a j n s m : Rat) * x ^ h := by
  induction k with
  | zero =>
    intro i a j n s m ha hi
    have leaf (P : Point) : goes d x W h g V r 0 i (some P) j n s = if n = h then (g s : Rat) else 0 := by
      show ind (Within W d h j (some P) n []) * (g s : Rat) = _
      by_cases e : n = h
      · rw [if_pos e, ind_true ⟨0, rfl, Nat.zero_le _, e⟩, Rat.one_mul]
      · rw [if_neg e, ind_false fun ⟨_, _, _, h⟩ => e h, Rat.zero_mul]
    simp only [leaf, tree]
    by_cases e : n = h
    · subst e
      simp only [if_pos]
      rw [rsum_congr (g := fun P : Point => (g s : Rat) * (m P.2.1 : Rat)) fun P _ => Rat.mul_comm _ _, rsum_mul, rsum_rank a fun u => (m u : Rat), ← nsum_cast, Rat.natCast_mul]
      exact le_of_same (by grind)
    · simp only [if_neg e, Rat.mul_zero, rsum_zero]
      exact le_of_same (by rw [show ((0 : Nat) : Rat) = 0 from rfl]; grind)
  | succ k ih =>
    intro i a j n s m ha hi
    let O (τ : Nat) (Q : Point) : Rat := if toll W τ + W.loss d i ≤ j then goes d x W h g V r k (i + 1) (some Q) (j - toll W τ - W.loss d i) (n + 1) (noted s a (toll W τ) i) else 0
    have O₀ (τ : Nat) (Q : Point) : 0 ≤ O τ Q := by simp only [O]; split; exact goes_nonneg x₀ ..; exact Rat.le_refl
    have xn := Rat.pow_nonneg (n := n) x₀
    -- one place, and the next error
    have one : ∀ P ∈ rank d r a, goes d x W h g V r (k + 1) i (some P) j n s ≤ goes d x W h g V r k (i + 1) (some P) j n s +
        rsum (tier d r i) fun e => (fifteenths d e : Rat) * x * rsum [0, 1, 2] fun τ => if Turn τ P e.1 then O τ e.2 else 0 := by
      intro P hP
      have level := ((mem_rank odd (by omega)).1 hP).2
      rw [goes_succ]
      refine add_le Rat.le_refl (rsum_le fun e he => ?_)
      have z₀ (z : Nat) : 0 ≤ if z + W.loss d i ≤ j then goes d x W h g V r k (i + 1) (some e.2) (j - z - W.loss d i) (n + 1) (noted s P.1 z i) else 0 := by
        split; exact goes_nonneg x₀ ..; exact Rat.le_refl
      have turn := bridge_turn (W := W) (P := P) (Q := e.1) z₀
      rw [level] at turn
      have share : (Memory.share d r V (index d r e) : Rat) * x ≤ fifteenths d e * x :=
        Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 (price e (mem_tier.1 he).1)) x₀
      refine Rat.le_trans (Rat.mul_le_mul_of_nonneg_left (Rat.le_trans (le_of_same ?_) turn) (Rat.mul_nonneg Rat.natCast_nonneg x₀)) (Rat.mul_le_mul_of_nonneg_right share (rsum_nonneg fun τ _ => ?_))
      · show (W.bridge P e.1).elim 0 _ = (W.bridge P e.1).elim 0 _
        simp only [Option.elim_some, level]
      · split; exact O₀ _ _; exact Rat.le_refl
    have m₀ (P : Point) : (0 : Rat) ≤ m P.2.1 := Rat.natCast_nonneg
    have all := rsum_le (l := rank d r a) fun P hP => Rat.mul_le_mul_of_nonneg_left (one P hP) (m₀ P)
    rw [rsum_congr fun P _ => Rat.mul_add _ _ _, rsum_add, exchange] at all
    -- one kind of gap
    have kind (τ : Nat) : x ^ n * (rsum (tier d r i) fun e => (fifteenths d e : Rat) * x * (rsum (rank d r a) fun P => (m P.2.1 : Rat) * if Turn τ P e.1 then 1 else 0) * O τ e.2) ≤
        ((r : Rat) + 1) * ((if toll W τ + W.loss d i ≤ j then tree d W h g k (i + 1) (i + 1) (j - toll W τ - W.loss d i) (n + 1) (noted s a (toll W τ) i) (carry d τ a i m) else 0 : Nat) : Rat) * x ^ h := by
      have into := tier_into (d := d) (r := r) odd (show i < d by omega) (window τ (cols d a) (i - a) m) (O₀ τ)
      have sums : (rsum (tier d r i) fun e => (fifteenths d e : Rat) * x * (rsum (rank d r a) fun P => (m P.2.1 : Rat) * if Turn τ P e.1 then 1 else 0) * O τ e.2) ≤
          x * rsum (rank d r (i + 1)) fun Q => (carry d τ a i m Q.2.1 : Rat) * O τ Q := by
        refine Rat.le_trans ?_ (Rat.mul_le_mul_of_nonneg_left into x₀)
        rw [← rsum_mul]
        refine rsum_le fun e he => ?_
        have := window_le (d := d) (r := r) τ a m e.1
        rw [(mem_tier.1 he).2.1] at this
        have := Rat.mul_le_mul_of_nonneg_right (Rat.mul_le_mul_of_nonneg_left this (Rat.mul_nonneg (Rat.natCast_nonneg (a := fifteenths d e)) x₀)) (O₀ τ e.2)
        refine Rat.le_trans this (le_of_same ?_); grind
      refine Rat.le_trans (Rat.mul_le_mul_of_nonneg_left sums xn) ?_
      rw [← Rat.mul_assoc, ← Rat.pow_succ]
      by_cases le : toll W τ + W.loss d i ≤ j
      · simp only [O, if_pos le]
        exact ih (Nat.le_refl _) (by omega)
      · simp only [O, if_neg le, Rat.mul_zero, rsum_zero]
        exact le_of_same (by rw [show ((0 : Nat) : Rat) = 0 from rfl]; grind)
    have next := ih (i := i + 1) (a := a) (j := j) (n := n) (s := s) (m := m) (by omega) (by omega)
    refine Rat.le_trans (Rat.mul_le_mul_of_nonneg_left all xn) ?_
    rw [Rat.mul_add, tree, Rat.natCast_add, nsum_cast]
    have rest : x ^ n * (rsum [0, 1, 2] fun τ => rsum (tier d r i) fun e => (fifteenths d e : Rat) * x * (rsum (rank d r a) fun P => (m P.2.1 : Rat) * if Turn τ P e.1 then 1 else 0) * O τ e.2) ≤
        ((r : Rat) + 1) * x ^ h * rsum [0, 1, 2] fun τ =>
          ((if toll W τ + W.loss d i ≤ j then tree d W h g k (i + 1) (i + 1) (j - toll W τ - W.loss d i) (n + 1) (noted s a (toll W τ) i) (carry d τ a i m) else 0 : Nat) : Rat) := by
      rw [← rsum_mul, ← rsum_mul]
      exact rsum_le fun τ _ => Rat.le_trans (kind τ) (le_of_same (by rw [Rat.mul_assoc, Rat.mul_comm _ (x ^ h), ← Rat.mul_assoc]))
    exact Rat.le_trans (add_le next rest) (le_of_same (tidy _ _ _ _))

/-- **The sum over all sets is at most the sum over all words**, for `r + 1` layers. -/
theorem trees_le (odd : d % 2 = 1) (x₀ : 0 ≤ x) (price : ∀ e ∈ steps d r, Memory.share d r V (index d r e) ≤ fifteenths d e) (h₀ : 0 < h) (k : Nat) : ∀ {i j : Nat}, i + k = d →
    goes d x W h g V r k i none j 0 (0, 0, 0) ≤ ((r : Rat) + 1) * (trees d W h g k i j : Rat) * x ^ h := by
  induction k with
  | zero =>
    intro i j _
    show ind (Within W d h j none 0 []) * _ ≤ _
    rw [ind_false fun ⟨_, _, _, e⟩ => by rw [List.length_nil] at e; omega, Rat.zero_mul]
    exact le_of_same (by show _ = _ * ((0 : Nat) : Rat) * _; rw [show ((0 : Nat) : Rat) = 0 from rfl]; grind)
  | succ k ih =>
    intro i j hi
    rw [goes_succ, trees, Rat.natCast_add, Rat.mul_add, Rat.add_mul]
    refine add_le (ih (by omega)) ?_
    let O (Q : Point) : Rat := if W.loss d i ≤ j then goes d x W h g V r k (i + 1) (some Q) (j - W.loss d i) 1 (2 ^ i, 0, 0) else 0
    have O₀ (Q : Point) : 0 ≤ O Q := by simp only [O]; split; exact goes_nonneg x₀ ..; exact Rat.le_refl
    have into := tier_into (d := d) (r := r) odd (show i < d by omega) (fun _ => 1) O₀
    refine Rat.le_trans (rsum_le (g := fun e => x * ((fifteenths d e : Rat) * ((1 : Nat) : Rat) * O e.2)) fun e he => ?_) ?_
    · have share : (Memory.share d r V (index d r e) : Rat) * x ≤ fifteenths d e * x :=
        Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 (price e (mem_tier.1 he).1)) x₀
      have same : ((W.hop none e.1).elim 0 fun z => if z + W.loss d i ≤ j then goes d x W h g V r k (i + 1) (some e.2) (j - z - W.loss d i) (0 + 1) (noted (0, 0, 0) ((none : Option Point).elim 0 (·.1)) z i) else 0) = O e.2 := by
        show (if 0 + W.loss d i ≤ j then goes d x W h g V r k (i + 1) (some e.2) (j - 0 - W.loss d i) (0 + 1) (0 + 2 ^ i, 0, 0) else 0) = _
        simp only [Nat.zero_add, Nat.sub_zero, O]
      rw [same]
      refine Rat.le_trans (Rat.mul_le_mul_of_nonneg_right share (O₀ _)) (le_of_same ?_)
      rw [show ((1 : Nat) : Rat) = 1 from rfl]; grind
    · rw [rsum_mul]
      refine Rat.le_trans (Rat.mul_le_mul_of_nonneg_left into x₀) ?_
      by_cases le : W.loss d i ≤ j
      · simp only [O, if_pos le]
        have := tree_le (W := W) (h := h) (g := g) (V := V) (r := r) odd x₀ price k (i := i + 1) (a := i + 1) (j := j - W.loss d i) (n := 1) (s := (2 ^ i, 0, 0)) (m := paid d i fun _ => 1) (Nat.le_refl _) (by omega)
        rwa [Rat.pow_succ, Rat.pow_zero, Rat.one_mul] at this
      · simp only [O, if_neg le, Rat.mul_zero, rsum_zero]
        exact le_of_same (by rw [show ((0 : Nat) : Rat) = 0 from rfl]; grind)
end LerProof.Memory.Ways
