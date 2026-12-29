import LerProof.EverySure
/-!
# The places that a gap reaches are a square

From a place, `m` levels further, a gap that costs nothing leads to a square of `m + 1` times `m + 1` places, and a gap with one more step to the places at its edges.
Each place is a power `E ^ pos` of a large number `E`.  So the sum over a square is a digit of a product (`spread_digit`): one factor has all places of a
level (`stack`), the other one is the square (`board`).
-/
namespace LerProof.Memory.Ways
open DecoderProof

variable (W : Weights) (d y E A : Nat)

/-- The number of a place in its level. -/
def pos (P : Point) : Nat := P.2.1 * A + P.2.2

/-- So far a square is moved. -/
def far : Nat := (d + 1) * A + (d + 1)

def inside (m : Nat) : List Nat := List.range' 1 (m + 1)
def edge (m : Nat) : List Nat := [0, m + 2]

/-- What the gaps cost, and where they lead: a square and its edges. -/
def _root_.LerProof.Memory.Weights.tolls (m : Nat) : List (Nat × List Nat × List Nat) :=
  [(0, inside m, inside m), (W.kind (0, 0, 1), inside m, edge m), (W.kind (0, 1, 0), edge m, inside m)]

/-- An error with everything that can follow it, if both cost at most `j`. -/
def gain (Ls : List (List (Rung Point))) (j : Nat) (e : Rung Point) : Nat :=
  if W.loss d e.2.1.1 ≤ j then e.1 * y * onward W d (fun n => y ^ n) Ls (j - W.loss d e.2.1.1) (some e.2.2) 0 else 0

/-- All that is `m` levels and more away, each with a power for its place. -/
def spread (f : Nat → Nat) : List (List (Rung Point)) → Nat → Nat → Nat
  | [], _, _ => 0
  | L :: Ls, m, j => spread f Ls (m + 1) j + nsum (W.tolls m) fun t => if t.1 ≤ j then nsum t.2.1 fun u => nsum t.2.2 fun v => nsum L fun e =>
      gain W d y Ls (j - t.1) e * f (pos A e.2.1 + ((u + (d - m)) * A + (v + (d - m)))) else 0

/-- The errors of one level as one number. -/
def stack (Ls : List (List (Rung Point))) (L : List (Rung Point)) (j : Nat) : Nat := nsum L fun e => gain W d y Ls j e * E ^ pos A e.2.1

/-- A square, or its edges, as one number. -/
def board (m : Nat) (t : Nat × List Nat × List Nat) : Nat := (nsum t.2.1 fun u => E ^ ((u + (d - m)) * A)) * nsum t.2.2 fun v => E ^ (v + (d - m))

/-- The errors are on the levels from `i` on, and no place is too far. -/
def Placed : List (List (Rung Point)) → Nat → Prop
  | [], _ => True
  | L :: Ls, i => (∀ e ∈ L, (e.2.1.1 = i ∧ e.2.2.1 = i + 1) ∧ e.2.1.2.2 + d + 2 < A ∧ e.2.2.2.2 + d + 2 < A) ∧ Placed Ls (i + 1)

/-- A limit for all sums. -/
def most' : List (List (Rung Point)) → Nat
  | [] => 1
  | L :: Ls => (1 + y * nsum L (·.1)) * most' Ls

variable {W d y E A}

theorem spread_adds (Ls : List (List (Rung Point))) : ∀ m j, Adds fun f => spread W d y A f Ls m j := by
  have ite {s : (Nat → Nat) → Nat} (p : Prop) [Decidable p] (h : Adds s) : Adds fun f => if p then s f else 0 := by
    split
    · exact h
    · exact .zero
  induction Ls with
  | nil => exact fun _ _ => .zero
  | cons L Ls ih => intro m j; exact (ih ..).add (.sum _ fun t _ => ite _ (.sum _ fun u _ => .sum _ fun v _ => .sum _ fun e _ => (Adds.one _).times _))

/-- The first factor has the errors, the second one the square. -/
theorem spread_pow (L : List (Rung Point)) (Ls : List (List (Rung Point))) (m j : Nat) : spread W d y A (fun g => E ^ g) (L :: Ls) m j =
    spread W d y A (fun g => E ^ g) Ls (m + 1) j + nsum (W.tolls m) fun t => if t.1 ≤ j then stack W d y E A Ls L (j - t.1) * board d E A m t else 0 := by
  rw [spread]
  refine congrArg _ (nsum_congr fun t _ => ?_)
  split
  · rw [board, Nat.mul_comm (nsum t.2.1 _), ← Nat.mul_assoc, ← nsum_mul]
    refine nsum_congr fun u _ => ?_
    rw [Nat.mul_right_comm, ← nsum_mul]
    refine nsum_congr fun v _ => ?_
    rw [Nat.mul_assoc, stack, Nat.mul_comm (nsum L _), ← nsum_mul]
    refine nsum_congr fun e _ => ?_
    rw [Nat.pow_add, Nat.pow_add]; ac_rfl
  · rfl

/-! ## One digit is all that follows a place -/

private theorem pick {l : List Nat} (once : l.Nodup) (a α z : Nat) : (nsum l fun i => if a + i = α then z else 0) = if a ≤ α ∧ α - a ∈ l then z else 0 := by
  induction l with
  | nil => simp [nsum]
  | cons b l ih =>
    obtain ⟨out, once⟩ := List.nodup_cons.1 once
    rw [nsum_cons, ih once]
    by_cases h : a + b = α
    · subst h
      have no : ¬(a ≤ a + b ∧ a + b - a ∈ l) := fun h => out (by have := h.2; rwa [Nat.add_sub_cancel_left] at this)
      rw [if_pos rfl, if_neg no, if_pos ⟨by omega, by simp⟩]; rfl
    · rw [if_neg h, Nat.zero_add]
      congr 1
      rw [List.mem_cons, eq_iff_iff]
      constructor
      · exact fun h => ⟨h.1, .inr h.2⟩
      · rintro ⟨le, rfl | h'⟩
        · omega
        · exact ⟨le, h'⟩

private theorem place_iff {a a' b b' i j m : Nat} (hm : m ≤ d) (small : b + d + 2 < A) (small' : b' + d + 2 < A) (hj : j ≤ m + 2) :
    a' * A + b' + ((i + (d - m)) * A + (j + (d - m))) = a * A + b + far d A ↔ a' + i = a + m + 1 ∧ b' + j = b + m + 1 := by
  rw [far, show a' * A + b' + ((i + (d - m)) * A + (j + (d - m))) = (a' + i + (d - m)) * A + (b' + j + (d - m)) by rw [Nat.add_mul (a' + i), Nat.add_mul a', Nat.add_mul i]; omega,
    show a * A + b + ((d + 1) * A + (d + 1)) = (a + (d + 1)) * A + (b + (d + 1)) by rw [Nat.add_mul a]; omega]
  constructor
  · intro h
    have r := congrArg (· % A) h
    have q := congrArg (· / A) h
    simp only [Nat.mul_add_mod_self_right] at r
    rw [Nat.mod_eq_of_lt (by omega), Nat.mod_eq_of_lt (by omega)] at r
    simp only [Nat.mul_comm _ A] at q
    rw [Nat.mul_add_div (by omega), Nat.mul_add_div (by omega), Nat.div_eq_of_lt (by omega), Nat.div_eq_of_lt (by omega)] at q
    omega
  · rintro ⟨h, h'⟩
    rw [show a' + i + (d - m) = a + (d + 1) by omega, show b' + j + (d - m) = b + (d + 1) by omega]

/-- **The square of a gap**: `u` is `m` levels further than `v`. -/
theorem tolls_bridge {m : Nat} (hm : m ≤ d) {u v : Point} (up : u.1 = v.1 + m) (small : v.2.2 + d + 2 < A) (small' : u.2.2 + d + 2 < A) (g : Nat → Nat) :
    (nsum (W.tolls m) fun t => nsum t.2.1 fun i => nsum t.2.2 fun j => if pos A u + ((i + (d - m)) * A + (j + (d - m))) = pos A v + far d A then g t.1 else 0) =
      (W.bridge v u).elim 0 g := by
  obtain ⟨l, a, b⟩ := v
  obtain ⟨l', a', b'⟩ := u
  simp only at up small small'
  have one {I J : List Nat} (hI : I.Nodup) (hJ : J.Nodup) (le : ∀ j ∈ J, j ≤ m + 2) (z : Nat) :
      (nsum I fun i => nsum J fun j => if pos A (l', a', b') + ((i + (d - m)) * A + (j + (d - m))) = pos A (l, a, b) + far d A then z else 0) =
        if (a' ≤ a + m + 1 ∧ a + m + 1 - a' ∈ I) ∧ (b' ≤ b + m + 1 ∧ b + m + 1 - b' ∈ J) then z else 0 := by
    rw [nsum_congr (g := fun i => if a' + i = a + m + 1 then (if b' ≤ b + m + 1 ∧ b + m + 1 - b' ∈ J then z else 0) else 0) fun i _ => ?_, pick hI]
    · by_cases h : a' ≤ a + m + 1 ∧ a + m + 1 - a' ∈ I <;> by_cases h' : b' ≤ b + m + 1 ∧ b + m + 1 - b' ∈ J <;> simp [h, h']
    · rw [nsum_congr (g := fun j => if b' + j = b + m + 1 then (if a' + i = a + m + 1 then z else 0) else 0) fun j hj => ?_, pick hJ]
      · by_cases h : a' + i = a + m + 1 <;> by_cases h' : b' ≤ b + m + 1 ∧ b + m + 1 - b' ∈ J <;> simp [h, h']
      · have := place_iff (a := a) (a' := a') (i := i) hm small small' (le j hj)
        simp only [pos]
        by_cases h : a' + i = a + m + 1 <;> by_cases h' : b' + j = b + m + 1 <;> simp [this, h, h']
  have in₁ : (inside m).Nodup := List.nodup_range'
  have in₂ : (edge m).Nodup := by simp [edge]
  have le₁ : ∀ j ∈ inside m, j ≤ m + 2 := fun j hj => by have := List.mem_range'_1.1 hj; omega
  have le₂ : ∀ j ∈ edge m, j ≤ m + 2 := fun j hj => by simp only [edge, List.mem_cons, List.not_mem_nil, or_false] at hj; omega
  simp only [Weights.tolls, nsum_cons, nsum_nil, one in₁ in₁ le₁, one in₁ in₂ le₂, one in₂ in₁ le₁]
  have m₁ (k : Nat) : k ∈ inside m ↔ 1 ≤ k ∧ k < 1 + (m + 1) := List.mem_range'_1
  have m₂ (k : Nat) : k ∈ edge m ↔ k = 0 ∨ k = m + 2 := by simp [edge]
  simp only [m₁, m₂, Weights.bridge]
  rw [show l' - l = m by omega]
  by_cases h₁ : a ≤ a' ∧ a' ≤ a + m
  · rw [if_pos h₁, if_neg (c := (a' ≤ a + m + 1 ∧ (a + m + 1 - a' = 0 ∨ a + m + 1 - a' = m + 2)) ∧ _) (by omega)]
    by_cases h₂ : b ≤ b' ∧ b' ≤ b + m
    · rw [if_pos h₂, if_pos (by omega), if_neg (by omega)]; rfl
    · rw [if_neg h₂, if_neg (by omega)]
      by_cases h₃ : b' + 1 = b ∨ b' = b + m + 1
      · rw [if_pos h₃, if_pos (by omega)]; simp
      · rw [if_neg h₃, if_neg (by omega)]; rfl
  · rw [if_neg h₁, if_neg (by omega), if_neg (by omega)]
    by_cases h₂ : (a' + 1 = a ∨ a' = a + m + 1) ∧ b ≤ b' ∧ b' ≤ b + m
    · rw [if_pos h₂, if_pos (by omega)]; simp
    · rw [if_neg h₂, if_neg (by omega)]; rfl

/-- **One digit has all that follows the place `v`.** -/
theorem spread_digit (Ls : List (List (Rung Point))) : ∀ {m j : Nat} {v : Point}, m + Ls.length ≤ d → Placed d A Ls (v.1 + m) → v.2.2 + d + 2 < A →
    1 + spread W d y A (fun g => if g = pos A v + far d A then 1 else 0) Ls m j = onward W d (fun n => y ^ n) Ls j (some v) 0 := by
  induction Ls with
  | nil => exact fun _ _ _ => rfl
  | cons L Ls ih =>
    intro m j v short placed small
    obtain ⟨here, rest⟩ := placed
    rw [List.length_cons] at short
    rw [spread, onward, ← Nat.add_assoc, ih (m := m + 1) (by omega) (by rwa [show v.1 + (m + 1) = v.1 + m + 1 by omega]) small]
    refine congrArg _ ?_
    have swap (t : Nat × List Nat × List Nat) : (if t.1 ≤ j then nsum t.2.1 fun u => nsum t.2.2 fun w => nsum L fun e => gain W d y Ls (j - t.1) e *
        (if pos A e.2.1 + ((u + (d - m)) * A + (w + (d - m))) = pos A v + far d A then 1 else 0) else 0) =
        nsum L fun e => nsum t.2.1 fun u => nsum t.2.2 fun w => if pos A e.2.1 + ((u + (d - m)) * A + (w + (d - m))) = pos A v + far d A then
          (if t.1 ≤ j then gain W d y Ls (j - t.1) e else 0) else 0 := by
      split
      · rw [nsum_comm L]
        refine nsum_congr fun u _ => ?_
        rw [nsum_comm L]
        refine nsum_congr fun w _ => nsum_congr fun e _ => ?_
        split <;> simp
      · refine (nsum_zero fun e _ => nsum_zero fun u _ => nsum_zero fun w _ => ?_).symm
        split <;> rfl
    rw [nsum_congr fun t _ => swap t, nsum_comm]
    refine nsum_congr fun e he => ?_
    obtain ⟨⟨a, _⟩, b, _⟩ := here e he
    rw [tolls_bridge (by omega) a small b fun x => if x ≤ j then gain W d y Ls (j - x) e else 0]
    show (W.bridge v e.2.1).elim 0 _ = (W.bridge v e.2.1).elim 0 _
    cases W.bridge v e.2.1 with
    | none => rfl
    | some x =>
      simp only [Option.elim_some, gain]
      by_cases h : x + W.loss d e.2.1.1 ≤ j
      · rw [if_pos (by omega), if_pos (by omega), if_pos h, onward_pow _ _ _ _ (0 + 1), Nat.zero_add, Nat.pow_one, Nat.mul_assoc]
      · rw [if_neg h]; split
        · rw [if_neg (by omega)]
        · rfl

/-- From the near side every place is free. -/
theorem onward_near (Ls : List (List (Rung Point))) (j : Nat) : onward W d (fun n => y ^ n) Ls j none 0 =
    match Ls with
    | [] => 1
    | L :: Ls => onward W d (fun n => y ^ n) Ls j none 0 + nsum L fun e => gain W d y Ls j e := by
  cases Ls with
  | nil => rfl
  | cons L Ls =>
    simp only [onward]
    refine congrArg _ (nsum_congr fun e _ => ?_)
    simp only [Weights.hop, Option.elim_none, Option.elim_some, gain, Nat.zero_add, Nat.sub_zero]
    split
    · rw [onward_pow _ _ _ _ 1, Nat.pow_one, Nat.mul_assoc]
    · rfl

/-! ## No digit is too large -/

theorem most_pos (Ls : List (List (Rung Point))) : 1 ≤ most' y Ls := by
  induction Ls with
  | nil => exact Nat.le_refl _
  | cons L Ls ih => exact Nat.mul_pos (by omega) ih

theorem onward_most (Ls : List (List (Rung Point))) : ∀ j o, onward W d (fun n => y ^ n) Ls j o 0 ≤ most' y Ls := by
  induction Ls with
  | nil => exact fun _ _ => Nat.le_refl _
  | cons L Ls ih =>
    intro j o
    rw [onward, most', Nat.add_mul, Nat.one_mul]
    refine Nat.add_le_add (ih j o) ?_
    rw [Nat.mul_assoc, Nat.mul_comm (nsum L _), Nat.mul_left_comm, ← nsum_mul, ← nsum_mul]
    refine nsum_le fun e _ => ?_
    cases W.hop o e.2.1 with
    | none => exact Nat.zero_le _
    | some x =>
      simp only [Option.elim_some]
      split
      · rw [onward_pow, Nat.zero_add, Nat.pow_one]
        have := Nat.mul_le_mul_left (e.1 * y) (ih (j - x - W.loss d e.2.1.1) (some e.2.2))
        rw [show most' y Ls * (y * e.1) = e.1 * y * most' y Ls by ac_rfl, ← Nat.mul_assoc]; exact this
      · exact Nat.zero_le _

theorem gain_most (Ls : List (List (Rung Point))) (L : List (Rung Point)) (j : Nat) : (nsum L fun e => gain W d y Ls j e) + most' y Ls ≤ most' y (L :: Ls) := by
  rw [most', Nat.add_mul, Nat.one_mul, Nat.add_comm]
  refine Nat.add_le_add_left ?_ _
  rw [Nat.mul_assoc, Nat.mul_comm (nsum L _), Nat.mul_left_comm, ← nsum_mul, ← nsum_mul]
  refine nsum_le fun e _ => ?_
  rw [gain]
  split
  · have := Nat.mul_le_mul_left (e.1 * y) (onward_most (W := W) (d := d) (y := y) Ls (j - W.loss d e.2.1.1) (some e.2.2))
    rw [show most' y Ls * (y * e.1) = e.1 * y * most' y Ls by ac_rfl]; exact this
  · exact Nat.zero_le _

theorem spread_most (Ls : List (List (Rung Point))) : ∀ {m j : Nat}, m + Ls.length ≤ d →
    spread W d y A (fun _ => 1) Ls m j + (d + 3) ^ 2 ≤ (d + 3) ^ 2 * most' y Ls := by
  induction Ls with
  | nil => intro m j _; rw [spread, most']; omega
  | cons L Ls ih =>
    intro m j short
    rw [List.length_cons] at short
    have rest := ih (m := m + 1) (j := j) (by omega)
    have cells : (nsum (W.tolls m) fun t => t.2.1.length * t.2.2.length) ≤ (d + 3) ^ 2 := by
      simp only [Weights.tolls, nsum_cons, nsum_nil, inside, edge, List.length_range', List.length_cons, List.length_nil]
      refine Nat.le_trans ?_ (Nat.pow_le_pow_left (show m + 3 ≤ d + 3 by omega) 2)
      grind
    have now : (nsum (W.tolls m) fun t => if t.1 ≤ j then nsum t.2.1 fun u => nsum t.2.2 fun v => nsum L fun e => gain W d y Ls (j - t.1) e * 1 else 0) + (d + 3) ^ 2 * most' y Ls ≤
        (d + 3) ^ 2 * most' y (L :: Ls) := by
      obtain ⟨c, hc⟩ : ∃ c, most' y (L :: Ls) = c + most' y Ls := ⟨most' y (L :: Ls) - most' y Ls, by have := gain_most (W := W) (d := d) Ls L 0 (y := y); omega⟩
      rw [hc, Nat.mul_add]
      refine Nat.add_le_add_right (Nat.le_trans ?_ (Nat.mul_le_mul_right c cells)) _
      rw [Nat.mul_comm, ← nsum_mul]
      refine nsum_le fun t _ => ?_
      split
      · have const {α : Type} (l : List α) (z : Nat) : (nsum l fun _ => z) = l.length * z := by
          induction l with
          | nil => simp [nsum]
          | cons a l ih => rw [nsum_cons, ih, List.length_cons, Nat.succ_mul, Nat.add_comm]
        simp only [Nat.mul_one, const]
        have := gain_most (W := W) (d := d) (y := y) Ls L (j - t.1)
        rw [← Nat.mul_assoc, Nat.mul_comm]
        exact Nat.mul_le_mul_right _ (by omega)
      · exact Nat.zero_le _
    rw [spread]; omega

theorem stack_adds (Ls : List (List (Rung Point))) (L : List (Rung Point)) (j : Nat) : Adds fun f => nsum L fun e => gain W d y Ls j e * f (pos A e.2.1) :=
  .sum _ fun _ _ => (Adds.one _).times _

end LerProof.Memory.Ways
