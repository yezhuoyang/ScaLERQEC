import LerProof.EveryRounds
/-!
# How many sets of errors are certain

`EveryBridge` has a condition in numbers: the errors `T`, one for some of the levels, have gaps between them, a gap costs nothing, one step in time or one step
sideways, and together the gaps may cost a certain amount.  `onward` counts these sets, each with the product of its rates, from the near side to the far one.

The kernel does this with large numbers.  The errors that start on one level are the digits of one number, one digit for each place, and the
places that a gap reaches are a square, with its edges for the gaps that cost something: the sum over a square is the product with a fixed number (`Weights.tolls`).
All layers of the memory have the same flips, so a row of digits is moved at once (`segment`).
-/
namespace LerProof

/-! ## Digits of a sum -/

section
variable {s : (Nat → Nat) → Nat} {E : Nat}

/-- **A digit of a sum of powers** is the sum of the numbers in front of this power. -/
theorem Adds.digit (h : Adds s) (small : s (fun _ => 1) < E) (p : Nat) : s (fun g => E ^ g) / E ^ p % E = s fun g => if g = p then 1 else 0 := by
  obtain ⟨l, h⟩ := h
  rw [h] at small ⊢; rw [h]
  have pos : 0 < E := by omega
  have split : (nsum l fun x => x.1 * E ^ x.2) = (nsum l fun x => if x.2 < p then x.1 * E ^ x.2 else 0) +
      E ^ p * ((nsum l fun x => x.1 * if x.2 = p then 1 else 0) + E * nsum l fun x => if p < x.2 then x.1 * E ^ (x.2 - p - 1) else 0) := by
    clear small h
    induction l with
    | nil => simp [nsum]
    | cons x l ih =>
      simp only [nsum_cons]
      rw [ih]
      rcases Nat.lt_trichotomy x.2 p with h | h | h
      · rw [if_pos h, if_neg (by omega), if_neg (by omega)]; simp only [Nat.mul_zero, Nat.zero_add]; omega
      · rw [if_neg (by omega), if_pos h, if_neg (by omega), h]; simp only [Nat.mul_one, Nat.zero_add, Nat.mul_add]
        generalize E ^ p * _ = a, E ^ p * (E * _) = b
        rw [Nat.mul_comm x.1]; omega
      · rw [if_neg (by omega), if_neg (by omega), if_pos h, show E ^ x.2 = E ^ p * (E * E ^ (x.2 - p - 1)) by
          rw [← Nat.pow_succ', ← Nat.pow_add]; congr 1; omega]
        simp only [Nat.mul_zero, Nat.zero_add, Nat.mul_add]
        rw [show x.1 * (E ^ p * (E * E ^ (x.2 - p - 1))) = E ^ p * (E * (x.1 * E ^ (x.2 - p - 1))) by ac_rfl]
        omega
  have low : (nsum l fun x => if x.2 < p then x.1 * E ^ x.2 else 0) < E ^ p := by
    refine Nat.lt_of_mul_lt_mul_left (a := E) (Nat.lt_of_le_of_lt (m := E ^ p * nsum l fun x => x.1 * 1) ?_ ?_)
    · rw [← nsum_mul, ← nsum_mul]
      refine Memory.Ways.nsum_le fun x _ => ?_
      split
      · next h =>
        rw [show E * (x.1 * E ^ x.2) = x.1 * E ^ (x.2 + 1) by rw [Nat.pow_succ]; ac_rfl, Nat.mul_one, Nat.mul_comm (E ^ p)]
        exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_right pos h)
      · exact Nat.zero_le _
    · rw [Nat.mul_comm E]; exact Nat.mul_lt_mul_of_pos_left small (Nat.pow_pos pos)
  have few : (nsum l fun x => x.1 * if x.2 = p then 1 else 0) < E :=
    Nat.lt_of_le_of_lt (Memory.Ways.nsum_le fun x _ => Nat.mul_le_mul_left _ (by split <;> omega)) small
  rw [split, Nat.add_mul_div_left _ _ (Nat.pow_pos pos), Nat.div_eq_of_lt low, Nat.zero_add, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt few]

/-- A row of digits. -/
theorem Adds.segment (h : Adds s) (small : s (fun _ => 1) < E) (p n : Nat) :
    s (fun g => E ^ g) / E ^ p % E ^ n = nsum (List.range n) fun t => (s fun g => if g = p + t then 1 else 0) * E ^ t := by
  induction n with
  | zero => rw [Nat.pow_zero, Nat.mod_one]; rfl
  | succ n ih =>
    rw [Nat.mod_pow_succ, ih, List.range_succ, nsum_append, Nat.div_div_eq_div_mul, ← Nat.pow_add, h.digit small, nsum_cons, nsum_nil,
      Nat.add_zero, Nat.mul_comm (E ^ n)]

/-- The sum of all digits. -/
theorem Adds.all (h : Adds s) (small : s (fun _ => 1) + 1 < E) : s (fun g => E ^ g) % (E - 1) = s fun _ => 1 := by
  obtain ⟨l, h⟩ := h
  rw [h] at small ⊢; rw [h]
  obtain ⟨y, rfl⟩ : ∃ y, E = y + 1 := ⟨E - 1, by omega⟩
  rw [Nat.add_sub_cancel]
  rw [← Nat.mod_eq_of_lt (a := nsum l fun x => x.1 * 1) (b := y) (by omega)]
  refine Memory.nsum_mod fun x _ => Memory.mul_mod_right _ ?_
  rw [Nat.pow_mod, Nat.add_mod_left, ← Nat.pow_mod, Nat.one_pow]
end

namespace Memory.Ways
open DecoderProof

variable (W : Weights) (d : Nat)

/-! ## The sets, one level after the other -/

/-- What a step over level `l` costs less than the most expensive one. -/
def _root_.LerProof.Memory.Weights.loss (l : Nat) : Nat := max (W.side + W.side) (W.steep + W.level) - W.stage d l

/-- What the gap from `o` to the start of the next error costs. -/
def _root_.LerProof.Memory.Weights.hop (o : Option Point) (P : Point) : Option Nat := o.elim (some 0) fun O => W.bridge O P

/-- **The sets that go on from `o`**, with at most one error for each of the levels, if their gaps and levels cost at most `j`: the sum of the products of their rates,
times `f` of the number of errors. -/
def onward (f : Nat → Nat) : List (List (Rung Point)) → Nat → Option Point → Nat → Nat
  | [], _, _, n => f n
  | L :: Ls, j, o, n => onward f Ls j o n + nsum L fun e => (W.hop o e.2.1).elim 0 fun x =>
      if x + W.loss d e.2.1.1 ≤ j then e.1 * onward f Ls (j - x - W.loss d e.2.1.1) (some e.2.2) (n + 1) else 0

/-- The errors `T` after `o` cost at most `j`, and with `n` others they are `h`. -/
def Within (h j : Nat) (o : Option Point) (n : Nat) (T : List (Point × Point)) : Prop :=
  ∃ x, W.gaps o T = some x ∧ x + (T.map fun e => W.loss d e.1.1).sum ≤ j ∧ n + T.length = h

variable {W d} {f : Nat → Nat} {x : Rat}

private theorem adds_ite {s : (Nat → Nat) → Nat} (p : Prop) [Decidable p] (h : Adds s) : Adds fun f => if p then s f else 0 := by
  split
  · exact h
  · exact .zero

theorem onward_adds (Ls : List (List (Rung Point))) : ∀ j o n, Adds fun f => onward W d f Ls j o n := by
  induction Ls with
  | nil => exact fun _ _ n => .one n
  | cons L Ls ih =>
    intro j o n
    refine (ih ..).add (.sum _ fun e _ => ?_)
    cases W.hop o e.2.1 with
    | none => exact .zero
    | some x => exact adds_ite _ ((ih ..).times _)

theorem onward_pow (y : Nat) (Ls : List (List (Rung Point))) : ∀ j o n, onward W d (fun n => y ^ n) Ls j o n = y ^ n * onward W d (fun n => y ^ n) Ls j o 0 := by
  induction Ls with
  | nil => intro j o n; exact (Nat.mul_one _).symm
  | cons L Ls ih =>
    intro j o n
    rw [onward, onward, ih, Nat.mul_add, ← nsum_mul]
    refine congrArg _ (nsum_congr fun e _ => ?_)
    cases W.hop o e.2.1 with
    | none => rfl
    | some x =>
      simp only [Option.elim_some]
      split
      · rw [ih _ _ (n + 1), ih _ _ (0 + 1), Nat.pow_succ, Nat.zero_add, Nat.pow_one]; ac_rfl
      · rfl

private theorem natCast_ite (p : Prop) [Decidable p] (n : Nat) : ((if p then n else 0 : Nat) : Rat) = if p then (n : Rat) else 0 := by split <;> rfl

/-- **`onward` is the sum over the sets** with `h` errors. -/
theorem onward_sets (h : Nat) (Ls : List (List (Rung Point))) : ∀ j o n,
    x ^ n * overSets x Ls (fun T => ind (Within W d h j o n T)) = (onward W d (fun g => if g = h then 1 else 0) Ls j o n : Nat) * x ^ h := by
  induction Ls with
  | nil =>
    intro j o n
    rw [overSets, onward]
    by_cases e : n = h
    · rw [if_pos e, ind_true ⟨0, rfl, Nat.zero_le _, e⟩, e]; exact Rat.mul_comm _ _
    · rw [if_neg e, ind_false fun ⟨_, _, _, h⟩ => e h, Rat.mul_zero]; exact (Rat.zero_mul _).symm
  | cons L Ls ih =>
    intro j o n
    rw [overSets, onward, Rat.mul_add, ih, Rat.natCast_add, Rat.add_mul, nsum_cast, ← rsum_mul, Rat.mul_comm (rsum _ _), ← rsum_mul]
    congr 1
    refine rsum_congr fun e _ => ?_
    have none (h' : ∀ T, ¬Within W d h j o n (e.2 :: T)) : overSets x Ls (fun T => ind (Within W d h j o n (e.2 :: T))) = 0 := by
      have zero : (fun T => ind (Within W d h j o n (e.2 :: T))) = fun _ => 0 := funext fun T => ind_false (h' T)
      rw [zero]
      clear ih zero h'
      induction Ls with
      | nil => rfl
      | cons L Ls ih => rw [overSets, ih, rsum_congr (g := fun _ => 0) fun e _ => Rat.mul_zero _, rsum_zero, Rat.add_zero]
    cases hop : W.hop o e.2.1 with
    | none =>
      rw [none fun T ⟨z, g, _⟩ => ?_]
      · simp only [Option.elim_none, Rat.mul_zero]; exact (Rat.mul_zero _).symm
      · unfold Weights.hop at hop
        rw [Weights.gaps, hop] at g; cases g
    | some z =>
      have cons (T : List (Point × Point)) : Within W d h j o n (e.2 :: T) ↔ z + W.loss d e.2.1.1 ≤ j ∧ Within W d h (j - z - W.loss d e.2.1.1) (some e.2.2) (n + 1) T := by
        unfold Weights.hop at hop
        simp only [Within, Weights.gaps, hop, Option.bind_some, Option.map_eq_some_iff, List.map_cons, List.sum_cons, List.length_cons]
        constructor
        · rintro ⟨_, ⟨x, g, rfl⟩, le, len⟩; exact ⟨by omega, x, g, by omega, by omega⟩
        · rintro ⟨le, x, g, le', len⟩; exact ⟨_, ⟨x, g, rfl⟩, by omega, by omega⟩
      simp only [Option.elim_some]
      split
      · next le =>
        have := ih (j - z - W.loss d e.2.1.1) (some e.2.2) (n + 1)
        rw [show (fun T => ind (Within W d h j o n (e.2 :: T))) = fun T => ind (Within W d h (j - z - W.loss d e.2.1.1) (some e.2.2) (n + 1) T) from
          funext fun T => congrArg ind (propext ((cons T).trans (and_iff_right le))), Rat.natCast_mul]
        rw [Rat.pow_succ] at this
        grind
      · next le => rw [none fun T h => le ((cons T).1 h).1, Rat.mul_zero, Rat.mul_zero]; exact (Rat.mul_zero _).symm

theorem within_later (h j t : Nat) (T : List (Point × Point)) : Within W d h j none 0 (moved t T) ↔ Within W d h j none 0 T := by
  have := gaps_later (W := W) t T none
  rw [Option.map_none] at this
  rw [Within, Within, this, moved, List.map_map, List.length_map]; rfl

/-- **They are certain**, if `j` is small enough. -/
theorem within_sure {h j : Nat} (fits : j + W.stages d 0 d < W.height d d + h * max (W.side + W.side) (W.steep + W.level)) {T : List (Point × Point)}
    (is : Within W d h j none 0 T) : W.sure d T := by
  obtain ⟨x, g, le, rfl⟩ := is
  refine ⟨x, g, ?_⟩
  have : ∀ T : List (Point × Point), W.taken d T + (T.map fun e => W.loss d e.1.1).sum = T.length * max (W.side + W.side) (W.steep + W.level) := by
    intro T
    induction T with
    | nil => simp [Weights.taken]
    | cons e T ih =>
      have : W.stage d e.1.1 ≤ max (W.side + W.side) (W.steep + W.level) := by unfold Weights.stage; split <;> omega
      rw [Weights.taken] at ih ⊢
      rw [List.map_cons, List.map_cons, List.sum_cons, List.sum_cons, List.length_cons, Nat.succ_mul, ← ih, Weights.loss]; omega
  have := this T
  rw [Nat.zero_add] at fits
  omega

end Memory.Ways
end LerProof
