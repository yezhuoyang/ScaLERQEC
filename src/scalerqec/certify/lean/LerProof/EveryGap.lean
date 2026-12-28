import LerProof.EveryDistance
/-!
# One bound for every distance, with gaps

Here the places of a matching graph have three numbers, a level and two more, and an edge changes them by one of twelve
steps.  A chain from side to side is cut into errors and *gaps*, the pieces between them whose edges belong to the smallest
set.  A gap is counted by its two ends only: however it goes, it has at least as many edges as its ends are apart
(`Point.apart`).  This leaves fewer things to count than `every_distance`, where each edge of a gap is counted, too, and
`every_gap` closes for the noise of a circuit at `p = 1 / 1000`.

An error with probability `p q` costs `c q`, an edge of a gap costs `1 / x`.  Since a chain has at least as many errors as
edges in gaps, the product is not smaller than the probability of its errors.
-/
namespace LerProof
open DecoderProof

/-! ## Two sums -/

/-- How far `c` is outside of the numbers between `0` and `L`. -/
def beyond (L c : Int) : Nat := (c.natAbs + (c - L).natAbs - L.natAbs) / 2

theorem beyond_two (L c : Int) : 2 * beyond L c + L.natAbs = c.natAbs + (c - L).natAbs := by
  unfold beyond; omega

/-- All numbers `a`, each with a factor `y` for each step outside. -/
theorem beyond_sum {y s : Rat} (y₀ : 0 ≤ y) (y₁ : y ≤ 1) (s₀ : 0 ≤ s) (hs : s = y * (s + 1)) (L a₀ : Int) (A : Nat) :
    rsum (List.range A) (fun a => y ^ beyond L (a - a₀)) ≤ L.natAbs + (1 + 2 * s) := by
  -- the sum up to `A`, for `A` before, between and behind the ends
  let g : Nat → Rat := fun A =>
    if (A : Int) ≤ min a₀ (a₀ + L) then s * y ^ (min a₀ (a₀ + L) - A).toNat
    else if (A : Int) ≤ max a₀ (a₀ + L) + 1 then s + ((A - min a₀ (a₀ + L)).toNat : Nat)
    else L.natAbs + 1 + 2 * s - s * y ^ (A - max a₀ (a₀ + L) - 1).toNat
  have pow₀ : ∀ n, 0 ≤ y ^ n := fun n => Rat.pow_nonneg y₀
  have pow₁ : ∀ n, s * y ^ n ≤ s := fun n => by
    have := Rat.mul_le_mul_of_nonneg_left (pow_le_one y₀ y₁ n) s₀; rwa [Rat.mul_one] at this
  have cast₀ : ∀ n : Nat, (0 : Rat) ≤ n := fun n => by exact_mod_cast Nat.zero_le n
  have sum : ∀ A, rsum (List.range A) (fun a => y ^ beyond L (a - a₀)) ≤ g A := by
    intro A
    induction A with
    | zero =>
      show 0 ≤ g 0
      have := cast₀ L.natAbs
      simp only [g]; split
      · exact Rat.mul_nonneg s₀ (pow₀ _)
      split
      · exact Rat.add_nonneg s₀ (cast₀ _)
      · have := pow₁ (((0 : Nat) : Int) - max a₀ (a₀ + L) - 1).toNat
        generalize s * y ^ (((0 : Nat) : Int) - max a₀ (a₀ + L) - 1).toNat = q at *
        grind
    | succ A ih =>
      rw [List.range_succ, rsum_append, rsum_cons, rsum_nil, Rat.add_zero]
      refine Rat.le_trans (Rat.add_le_add_right.2 ih) ?_
      simp only [g]
      by_cases h₁ : ((A + 1 : Nat) : Int) ≤ min a₀ (a₀ + L)
      · rw [if_pos (by omega), if_pos h₁]
        have e : beyond L (A - a₀) = (min a₀ (a₀ + L) - A).toNat := by unfold beyond; omega
        have e' : (min a₀ (a₀ + L) - A).toNat = (min a₀ (a₀ + L) - (A + 1 : Nat)).toNat + 1 := by omega
        rw [e, e', Rat.pow_succ]
        generalize y ^ (min a₀ (a₀ + L) - (A + 1 : Nat)).toNat = q
        have : s * (q * y) + q * y = q * (y * (s + 1)) := by grind
        rw [this, ← hs]; grind
      by_cases h₂ : ((A + 1 : Nat) : Int) ≤ max a₀ (a₀ + L) + 1
      · have e : beyond L (A - a₀) = 0 := by unfold beyond; omega
        rw [if_neg h₁, if_pos h₂, e, Rat.pow_zero]
        by_cases h₃ : (A : Int) ≤ min a₀ (a₀ + L)
        · rw [if_pos h₃, show (((A + 1 : Nat) : Int) - min a₀ (a₀ + L)).toNat = 1 by omega]
          have := pow₁ (min a₀ (a₀ + L) - A).toNat
          grind
        · rw [if_neg h₃, if_pos (by omega),
            show (((A + 1 : Nat) : Int) - min a₀ (a₀ + L)).toNat = (A - min a₀ (a₀ + L)).toNat + 1 by omega, Rat.natCast_add]
          grind
      · rw [if_neg h₁, if_neg h₂]
        have e : beyond L (A - a₀) = (A - max a₀ (a₀ + L)).toNat := by unfold beyond; omega
        by_cases h₃ : (A : Int) ≤ max a₀ (a₀ + L) + 1
        · -- the first number behind the ends
          rw [if_neg (by omega), if_pos h₃, e, show (A - min a₀ (a₀ + L)).toNat = L.natAbs + 1 by omega,
            show ((A : Int) - max a₀ (a₀ + L)).toNat = 1 by omega,
            show (((A + 1 : Nat) : Int) - max a₀ (a₀ + L) - 1).toNat = 1 by omega, Rat.natCast_add, Rat.pow_succ, Rat.pow_zero]
          grind
        · rw [if_neg (by omega), if_neg h₃, e,
            show (((A + 1 : Nat) : Int) - max a₀ (a₀ + L) - 1).toNat = (A - max a₀ (a₀ + L) - 1).toNat + 1 by omega,
            show ((A : Int) - max a₀ (a₀ + L)).toNat = (A - max a₀ (a₀ + L) - 1).toNat + 1 by omega, Rat.pow_succ]
          generalize y ^ (A - max a₀ (a₀ + L) - 1).toNat = q
          have : s * q = q * (y * (s + 1)) := by rw [← hs]; grind
          grind
  refine Rat.le_trans (sum A) ?_
  have := cast₀ L.natAbs
  simp only [g]; split
  · have := pow₁ (min a₀ (a₀ + L) - A).toNat; grind
  split
  · have : (((A - min a₀ (a₀ + L)).toNat : Nat) : Rat) ≤ (L.natAbs + 1 : Nat) := by
      exact_mod_cast (by omega : (A - min a₀ (a₀ + L)).toNat ≤ L.natAbs + 1)
    rw [Rat.natCast_add] at this; grind
  · have := Rat.mul_nonneg s₀ (pow₀ (A - max a₀ (a₀ + L) - 1).toNat); grind

theorem one_pow' (n : Nat) : (1 : Rat) ^ n = 1 := by
  induction n with
  | zero => exact Rat.pow_zero _
  | succ n ih => rw [Rat.pow_succ, ih, Rat.mul_one]

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

/-- `(n + κ)² + z (n + 1 + κ)² + z² (n + 2 + κ)² + …` -/
def squares (z κ n : Rat) : Rat :=
  (n + κ) ^ 2 * (1 - z)⁻¹ + 2 * (n + κ) * z * (1 - z)⁻¹ ^ 2 + z * (1 + z) * (1 - z)⁻¹ ^ 3

theorem squares_step {z : Rat} (hz : z < 1) (κ n : Rat) : squares z κ n = (n + κ) ^ 2 + z * squares z κ (n + 1) := by
  have : (1 - z) * (1 - z)⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
  unfold squares; generalize (1 - z)⁻¹ = i at *; grind

theorem squares_nonneg {z κ n : Rat} (z₀ : 0 ≤ z) (hz : z < 1) (h : 0 ≤ n + κ) : 0 ≤ squares z κ n := by
  have i₀ : 0 ≤ (1 - z)⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 (by grind))
  have a := Rat.mul_nonneg (Rat.pow_nonneg (n := 2) h) i₀
  have b := Rat.mul_nonneg (Rat.mul_nonneg (Rat.mul_nonneg (show (0 : Rat) ≤ 2 by decide) h) z₀) (Rat.pow_nonneg (n := 2) i₀)
  have c := Rat.mul_nonneg (Rat.mul_nonneg z₀ (show 0 ≤ 1 + z by grind)) (Rat.pow_nonneg (n := 3) i₀)
  unfold squares; grind

section
variable {μ ν y κ : Rat} (inv : μ * ν = 1) (μ₀ : 0 ≤ μ) (ν₀ : 0 ≤ ν) (y₀ : 0 ≤ y) (κ₀ : 0 ≤ κ) (z₁ : μ * y < 1) (z₂ : ν * y < 1)

/-- The weight of level `l`, seen from level `l₀`. -/
def layer (μ y κ : Rat) (l₀ l : Nat) : Rat :=
  μ ^ l * (y ^ ((l : Int) - l₀).natAbs * (((l : Int) - l₀).natAbs + κ) ^ 2)

include inv μ₀ ν₀ y₀ κ₀ z₂ in
private theorem below_sum (l₀ : Nat) : ∀ m A, A + m = l₀ →
    rsum (List.range A) (layer μ y κ l₀) ≤ μ ^ l₀ * (ν * y) ^ m * (ν * y * squares (ν * y) κ (m + 1)) := by
  have z₀ : 0 ≤ ν * y := Rat.mul_nonneg ν₀ y₀
  have cast₀ : ∀ n : Nat, (0 : Rat) ≤ n := fun n => by exact_mod_cast Nat.zero_le n
  intro m A
  induction A generalizing m with
  | zero =>
    intro _
    exact Rat.mul_nonneg (Rat.mul_nonneg (Rat.pow_nonneg μ₀) (Rat.pow_nonneg z₀))
      (Rat.mul_nonneg z₀ (squares_nonneg z₀ z₂ (by have := cast₀ m; grind)))
  | succ A ih =>
    intro h
    have ih := ih (m + 1) (by omega)
    rw [List.range_succ, rsum_append, rsum_cons, rsum_nil, Rat.add_zero]
    have e : layer μ y κ l₀ A = μ ^ l₀ * (ν * y) ^ (m + 1) * ((m + 1 : Nat) + κ) ^ 2 := by
      have p : μ ^ A = μ ^ l₀ * ν ^ (m + 1) := by
        rw [← h, show A + 1 + m = A + (m + 1) by omega, pow_add, Rat.mul_assoc, ← mul_pow, inv]
        rw [one_pow', Rat.mul_one]
      rw [layer, show ((A : Int) - l₀).natAbs = m + 1 by omega, p, mul_pow]
      grind
    have s := squares_step z₂ κ ((m + 1 : Nat) : Rat)
    rw [e]
    refine Rat.le_trans (Rat.add_le_add_right.2 ih) (le_of_same ?_)
    rw [Rat.pow_succ (ν * y) m, show ((m : Rat) + 1) = ((m + 1 : Nat) : Rat) by rw [Rat.natCast_add]; rfl, s]
    grind

include inv μ₀ ν₀ y₀ κ₀ z₁ z₂ in
/-- All levels before `l₀ + n`, seen from `l₀`. -/
private theorem level_sum (l₀ n : Nat) : rsum (List.range (l₀ + n)) (layer μ y κ l₀) ≤
    μ ^ l₀ * (ν * y * squares (ν * y) κ 1 + squares (μ * y) κ 0 - (μ * y) ^ n * squares (μ * y) κ n) := by
  induction n with
  | zero =>
    have := below_sum inv μ₀ ν₀ y₀ κ₀ z₂ l₀ 0 l₀ rfl
    rw [Rat.pow_zero, Rat.mul_one, show ((0 : Nat) : Rat) = 0 from rfl, Rat.zero_add] at this
    rw [Rat.pow_zero, show ((0 : Nat) : Rat) = 0 from rfl, Nat.add_zero]
    grind
  | succ n ih =>
    rw [← Nat.add_assoc, List.range_succ, rsum_append, rsum_cons, rsum_nil, Rat.add_zero]
    refine Rat.le_trans (Rat.add_le_add_right.2 ih) (le_of_same ?_)
    have s := squares_step z₁ κ (n : Rat)
    rw [s, layer, show (((l₀ + n : Nat) : Int) - l₀).natAbs = n by omega, pow_add, Rat.pow_succ (μ * y) n, Rat.natCast_add,
      show ((1 : Nat) : Rat) = 1 from rfl, mul_pow]
    grind

end

/-! ## Places in space -/

/-- A level, and two numbers for the place on it. -/
abbrev Point := Nat × Nat × Nat

/-- How many steps two places are apart, at least. -/
def Point.apart (P Q : Point) : Nat :=
  ((Q.1 : Int) - P.1).natAbs + beyond (Q.1 - P.1) (Q.2.1 - P.2.1) + beyond (Q.1 - P.1) (Q.2.2 - P.2.2)

theorem Point.apart_self (P : Point) : P.apart P = 0 := by simp [Point.apart, beyond]

theorem Point.level_le (P Q : Point) : ((Q.1 : Int) - P.1).natAbs ≤ P.apart Q := by unfold Point.apart; omega

/-- With twice the distance the two numbers do not depend on each other. -/
theorem Point.two_apart (P Q : Point) : 2 * P.apart Q =
    (((Q.2.1 : Int) - P.2.1).natAbs + ((Q.2.1 - P.2.1 : Int) - (Q.1 - P.1)).natAbs) +
      (((Q.2.2 : Int) - P.2.2).natAbs + ((Q.2.2 - P.2.2 : Int) - (Q.1 - P.1)).natAbs) := by
  have := beyond_two (Q.1 - P.1) (Q.2.1 - P.2.1)
  have := beyond_two (Q.1 - P.1) (Q.2.2 - P.2.2)
  unfold Point.apart; omega

theorem Point.apart_le (P Q R : Point) : P.apart R ≤ P.apart Q + Q.apart R := by
  have a : ((R.2.1 : Int) - P.2.1).natAbs ≤ ((Q.2.1 : Int) - P.2.1).natAbs + ((R.2.1 : Int) - Q.2.1).natAbs := by omega
  have b : ((R.2.2 : Int) - P.2.2).natAbs ≤ ((Q.2.2 : Int) - P.2.2).natAbs + ((R.2.2 : Int) - Q.2.2).natAbs := by omega
  have c : ((R.2.1 - P.2.1 : Int) - (R.1 - P.1)).natAbs ≤
      ((Q.2.1 - P.2.1 : Int) - (Q.1 - P.1)).natAbs + ((R.2.1 - Q.2.1 : Int) - (R.1 - Q.1)).natAbs := by omega
  have e : ((R.2.2 - P.2.2 : Int) - (R.1 - P.1)).natAbs ≤
      ((Q.2.2 - P.2.2 : Int) - (Q.1 - P.1)).natAbs + ((R.2.2 - Q.2.2 : Int) - (R.1 - Q.1)).natAbs := by omega
  refine Nat.le_of_mul_le_mul_left (c := 2) ?_ (by decide)
  rw [Nat.mul_add, Point.two_apart P Q, Point.two_apart Q R, Point.two_apart P R]
  refine Nat.le_trans (Nat.add_le_add (Nat.add_le_add a c) (Nat.add_le_add b e)) (Nat.le_of_eq ?_)
  ac_rfl

/-- All places on the levels below `d` with numbers below `A` and `B`. -/
def box (d A B : Nat) : List Point :=
  (List.range d).flatMap fun l => (List.range A).flatMap fun a => (List.range B).map fun b => (l, a, b)

theorem mem_box {d A B : Nat} {P : Point} : P ∈ box d A B ↔ P.1 < d ∧ P.2.1 < A ∧ P.2.2 < B := by
  obtain ⟨l, a, b⟩ := P
  simp only [box, List.mem_flatMap, List.mem_map, List.mem_range, Prod.mk.injEq]
  constructor
  · rintro ⟨l', hl, a', ha, b', hb, rfl, rfl, rfl⟩; exact ⟨hl, ha, hb⟩
  · rintro ⟨hl, ha, hb⟩; exact ⟨l, hl, a, ha, b, hb, rfl, rfl, rfl⟩

/-- **All gaps from one place.**  A gap costs `y` for each step that its ends are apart, and what follows on level `l` is
worth `μ ^ l`. -/
theorem box_sum {μ y s : Rat} (μ₀ : 0 ≤ μ) (y₀ : 0 ≤ y) (y₁ : y ≤ 1) (s₀ : 0 ≤ s) (hs : s = y * (s + 1)) (d A B : Nat)
    (P : Point) : rsum (box d A B) (fun Q => y ^ P.apart Q * μ ^ Q.1) ≤ rsum (List.range d) (layer μ y (1 + 2 * s) P.1) := by
  have pow₀ : ∀ n, 0 ≤ y ^ n := fun n => Rat.pow_nonneg y₀
  rw [box, rsum_flatMap]
  refine rsum_le fun l _ => ?_
  have a := beyond_sum y₀ y₁ s₀ hs (l - P.1) P.2.1 A
  have b := beyond_sum y₀ y₁ s₀ hs (l - P.1) P.2.2 B
  have k₀ : 0 ≤ μ ^ l * y ^ ((l : Int) - P.1).natAbs := Rat.mul_nonneg (Rat.pow_nonneg μ₀) (pow₀ _)
  have b₀ : 0 ≤ rsum (List.range B) (fun b => y ^ beyond (l - P.1) (b - P.2.2)) := rsum_nonneg fun _ _ => pow₀ _
  have split : rsum ((List.range A).flatMap fun a => (List.range B).map fun b => ((l, a, b) : Point))
      (fun Q => y ^ P.apart Q * μ ^ Q.1) = μ ^ l * y ^ ((l : Int) - P.1).natAbs *
        (rsum (List.range A) (fun a => y ^ beyond (l - P.1) (a - P.2.1)) *
          rsum (List.range B) (fun b => y ^ beyond (l - P.1) (b - P.2.2))) := by
    rw [rsum_flatMap, Rat.mul_comm (rsum _ _), ← rsum_mul, ← rsum_mul]
    refine rsum_congr fun a _ => ?_
    rw [rsum_map, Rat.mul_comm (rsum _ _), ← rsum_mul, ← rsum_mul]
    refine rsum_congr fun b _ => ?_
    show y ^ (((l : Int) - P.1).natAbs + beyond (l - P.1) (a - P.2.1) + beyond (l - P.1) (b - P.2.2)) * μ ^ l = _
    rw [pow_add, pow_add]; grind
  rw [split, layer]
  have ab := Rat.le_trans (Rat.mul_le_mul_of_nonneg_right a b₀)
    (Rat.mul_le_mul_of_nonneg_left b (Rat.le_trans (rsum_nonneg fun _ _ => pow₀ _) a))
  have := Rat.mul_le_mul_of_nonneg_left ab k₀
  rw [Rat.pow_succ, Rat.pow_succ, Rat.pow_zero]
  grind

/-- Places in space for a graph.  `steps P` lists the edges at the place `P` that do not lead to the near side, each with its
other end (`none` is the far side); `first` lists the edges at the near side, and `row l` the places on level `l`.  The
prices of the edges at one place, each with `μ ^ level` of its other end, are at most `error` together. -/
structure Spaced (N : Net) (d A B W : Nat) (μ : Rat) (price : Nat → Rat) (side error : Rat) where
  spot : Nat → Point
  steps : Point → List (Nat × Option Point)
  first : List (Nat × Point)
  row : Nat → List Point
  inside : ∀ a < N.n, 1 ≤ (spot a).1 ∧ spot a ∈ box d A B
  one : ∀ a < N.n, ∀ c < N.n, ∀ i, N.joins i a c = true → (spot a).apart (spot c) ≤ 1
  first_all : ∀ i c, N.joins i N.near c = true → c < N.n ∧ (i, spot c) ∈ first
  far_last : ∀ i, ∀ a < N.n, N.joins i a N.far = true → (spot a).1 + 1 = d ∧ (i, none) ∈ steps (spot a)
  all : ∀ i, ∀ a < N.n, ∀ c < N.n, N.joins i a c = true → (i, some (spot c)) ∈ steps (spot a)
  row_all : ∀ a < N.n, spot a ∈ row (spot a).1
  row_le : ∀ l, (row l).length ≤ W
  row_level : ∀ l, ∀ P ∈ row l, P.1 = l
  first_level : ∀ s ∈ first, s.2.1 = 1
  steps_level : ∀ P, ∀ s ∈ steps P, ∀ Q, s.2 = some Q → Q.1 < d
  price_nonneg : ∀ i, 0 ≤ price i
  first_price : rsum first (fun s => price s.1) ≤ W * side
  steps_price : ∀ P, rsum (steps P) (fun s => price s.1 * μ ^ (s.2.elim d (·.1))) ≤ error * μ ^ P.1

namespace Spaced
variable {N : Net} {d A B W : Nat} {μ : Rat} {price : Nat → Rat} {side error : Rat} (S : Spaced N d A B W μ price side error)

/-- What may follow after an error that ends at a place: the other errors up to the far side, at most `n`, and how many steps
the gaps between them have, at least. -/
def legs : Nat → Option Point → List (List Nat × Nat)
  | _, none => [([], 0)]
  | 0, some _ => []
  | n + 1, some P => ([], d - P.1) :: (box d A B).flatMap fun Q =>
      (S.steps Q).flatMap fun s => (legs n s.2).map fun w => (s.1 :: w.1, P.apart Q + w.2)

/-- The same from the near side. -/
def starts (n : Nat) : List (List Nat × Nat) :=
  (S.first.flatMap fun s => (S.legs n (some s.2)).map fun w => (s.1 :: w.1, w.2)) ++
    (List.range d).flatMap fun l => (S.row (l + 1)).flatMap fun Q =>
      (S.steps Q).flatMap fun s => (S.legs n s.2).map fun w => (s.1 :: w.1, l + 1 + w.2)

/-- An error costs `c` times its price, and a step in a gap costs `y`. -/
def worth (price : Nat → Rat) (c y : Rat) (w : List Nat × Nat) : Rat := wgt (fun i => c * price i) w.1 * y ^ w.2

theorem worth_cons (price : Nat → Rat) (c y : Rat) (i g : Nat) (w : List Nat × Nat) :
    worth price c y (i :: w.1, g + w.2) = c * price i * y ^ g * worth price c y w := by
  simp only [worth, wgt, pow_add]; grind

section
variable {S} {ν y s c : Rat} (inv : μ * ν = 1) (μ₀ : 0 ≤ μ) (ν₀ : 0 ≤ ν) (y₀ : 0 ≤ y) (y₁ : y ≤ 1) (s₀ : 0 ≤ s)
  (hs : s = y * (s + 1)) (c₀ : 0 ≤ c) (e₀ : 0 ≤ error) (z₁ : μ * y < 1) (z₂ : ν * y < 1)
  (close : c * error * (ν * y * squares (ν * y) (1 + 2 * s) 1 + squares (μ * y) (1 + 2 * s) 0) ≤ 1)
  (far : 1 ≤ c * error * (2 + 2 * s) ^ 2)

include y₀ c₀ in
/-- One error at the place `Q` and what follows. -/
private theorem error_le {n g : Nat} {Q : Point}
    (ih : ∀ o : Option Point, (∀ P, o = some P → P.1 < d) → rsum (S.legs n o) (worth price c y) * μ ^ d ≤ μ ^ (o.elim d (·.1))) :
    rsum ((S.steps Q).flatMap fun s => (S.legs n s.2).map fun w => (s.1 :: w.1, g + w.2)) (worth price c y) * μ ^ d ≤
      y ^ g * (c * error * μ ^ Q.1) := by
  have k₀ : 0 ≤ y ^ g * c := Rat.mul_nonneg (Rat.pow_nonneg y₀) c₀
  rw [rsum_flatMap, Rat.mul_comm, ← rsum_mul]
  have each : ∀ s ∈ S.steps Q, μ ^ d * rsum ((S.legs n s.2).map fun w => (s.1 :: w.1, g + w.2)) (worth price c y) ≤
      y ^ g * c * (price s.1 * μ ^ (s.2.elim d (·.1))) := fun s hs => by
    rw [rsum_map, rsum_congr fun w _ => worth_cons price c y s.1 g w, rsum_mul]
    have := Rat.mul_le_mul_of_nonneg_left (ih s.2 (S.steps_level Q s hs)) (Rat.mul_nonneg k₀ (S.price_nonneg s.1))
    grind
  refine Rat.le_trans (rsum_le each) ?_
  rw [rsum_mul]
  have := Rat.mul_le_mul_of_nonneg_left (S.steps_price Q) k₀
  grind

include inv μ₀ ν₀ y₀ y₁ s₀ hs c₀ e₀ z₁ z₂ close far in
/-- **The invariant**: what may follow after an error that ends on level `i` costs at most `μ ^ i / μ ^ d`. -/
theorem legs_le (n : Nat) : ∀ o : Option Point, (∀ P, o = some P → P.1 < d) →
    rsum (S.legs n o) (worth price c y) * μ ^ d ≤ μ ^ (o.elim d (·.1)) := by
  induction n with
  | zero =>
    intro o _
    cases o with
    | none => simp [legs, worth, wgt, Rat.pow_zero, Rat.add_zero, Rat.one_mul]
    | some P => rw [legs, rsum_nil, Rat.zero_mul]; exact Rat.pow_nonneg μ₀
  | succ n ih =>
    intro o ho
    cases o with
    | none => simp [legs, worth, wgt, Rat.pow_zero, Rat.add_zero, Rat.one_mul]
    | some P =>
      have hP : P.1 < d := ho P rfl
      have z₀ : 0 ≤ μ * y := Rat.mul_nonneg μ₀ y₀
      have E₀ : 0 ≤ c * error := Rat.mul_nonneg c₀ e₀
      obtain ⟨m, hm⟩ : ∃ m, d = P.1 + (m + 1) := ⟨d - P.1 - 1, by omega⟩
      rw [legs, rsum_cons, rsum_flatMap, Rat.add_mul]
      have gaps : rsum (box d A B) (fun Q => rsum ((S.steps Q).flatMap fun s => (S.legs n s.2).map fun w =>
          (s.1 :: w.1, P.apart Q + w.2)) (worth price c y)) * μ ^ d ≤ c * error * rsum (List.range d) (layer μ y (1 + 2 * s) P.1) := by
        rw [Rat.mul_comm, ← rsum_mul]
        refine Rat.le_trans (rsum_le fun Q _ => ?_)
          (Rat.le_trans (by rw [rsum_mul]; exact Rat.le_refl) (Rat.mul_le_mul_of_nonneg_left (box_sum μ₀ y₀ y₁ s₀ hs d A B P) E₀))
        have := error_le (S := S) (Q := Q) (g := P.apart Q) y₀ c₀ ih
        grind
      have levels := level_sum (κ := 1 + 2 * s) inv μ₀ ν₀ y₀ (by grind) z₁ z₂ P.1 (m + 1)
      rw [← hm] at levels
      -- the gap to the far side is paid by the levels behind it
      have enough : 1 ≤ c * error * squares (μ * y) (1 + 2 * s) ((m + 1 : Nat) : Rat) := by
        have m₀ : (0 : Rat) ≤ m := by exact_mod_cast Nat.zero_le m
        have a : (2 + 2 * s) ^ 2 ≤ squares (μ * y) (1 + 2 * s) ((m + 1 : Nat) : Rat) := by
          rw [squares_step z₁]
          have := Rat.mul_nonneg z₀ (squares_nonneg (κ := 1 + 2 * s) (n := ((m + 1 : Nat) : Rat) + 1) z₀ z₁ (by
            rw [Rat.natCast_add, show ((1 : Nat) : Rat) = 1 from rfl]; grind))
          have sq : (2 + 2 * s) ^ 2 ≤ (((m + 1 : Nat) : Rat) + (1 + 2 * s)) ^ 2 := by
            rw [Rat.natCast_add, show ((1 : Nat) : Rat) = 1 from rfl]
            have := Rat.mul_nonneg m₀ m₀
            have := Rat.mul_nonneg m₀ s₀
            simp only [Rat.pow_succ, Rat.pow_zero]; grind
          grind
        exact Rat.le_trans far (Rat.mul_le_mul_of_nonneg_left a E₀)
      have last : worth price c y ([], d - P.1) * μ ^ d = μ ^ P.1 * (μ * y) ^ (m + 1) := by
        rw [worth, wgt, Rat.one_mul, show d - P.1 = m + 1 by omega, hm, pow_add, mul_pow]; grind
      have p₀ : 0 ≤ μ ^ P.1 := Rat.pow_nonneg μ₀
      have q₀ : 0 ≤ μ ^ P.1 * (μ * y) ^ (m + 1) := Rat.mul_nonneg p₀ (Rat.pow_nonneg z₀)
      have h₁ := Rat.mul_le_mul_of_nonneg_left levels E₀
      have h₂ := Rat.mul_le_mul_of_nonneg_left enough q₀
      have h₃ := Rat.mul_le_mul_of_nonneg_left close p₀
      rw [last]
      show _ ≤ μ ^ P.1
      generalize squares (μ * y) (1 + 2 * s) ((m + 1 : Nat) : Rat) = q at *
      generalize squares (μ * y) (1 + 2 * s) 0 = q' at *
      generalize squares (ν * y) (1 + 2 * s) 1 = q'' at *
      grind

private theorem powers_le {z : Rat} (z₀ : 0 ≤ z) (z₁ : z < 1) (n : Nat) :
    rsum (List.range n) (fun l => z ^ (l + 1)) ≤ z * (1 - z)⁻¹ := by
  have one : (1 - z) * (1 - z)⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
  have i₀ : 0 ≤ (1 - z)⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 (by grind))
  have sum : rsum (List.range n) (fun l => z ^ (l + 1)) = z * (1 - z)⁻¹ - z ^ (n + 1) * (1 - z)⁻¹ := by
    induction n with
    | zero => rw [List.range_zero, rsum_nil, Rat.pow_succ, Rat.pow_zero]; grind
    | succ n ih =>
      rw [List.range_succ, rsum_append, rsum_cons, rsum_nil, ih, Rat.pow_succ z (n + 1)]
      grind
  have := Rat.mul_nonneg (Rat.pow_nonneg (n := n + 1) z₀) i₀
  rw [sum]; grind

include inv μ₀ ν₀ y₀ y₁ s₀ hs c₀ e₀ z₁ z₂ close far in
/-- All lists of errors with their gaps, from the near side to the far side. -/
theorem starts_le (hd : 2 ≤ d) (n : Nat) : rsum (S.starts n) (worth price c y) * μ ^ d ≤
    W * (c * side * μ + c * error * (μ * y * (1 - μ * y)⁻¹)) := by
  have legs := legs_le (S := S) inv μ₀ ν₀ y₀ y₁ s₀ hs c₀ e₀ z₁ z₂ close far n
  rw [starts, rsum_append, Rat.add_mul, rsum_flatMap, rsum_flatMap]
  have a : rsum S.first (fun s => rsum ((S.legs n (some s.2)).map fun w => (s.1 :: w.1, w.2)) (worth price c y)) * μ ^ d ≤
      W * (c * side * μ) := by
    rw [Rat.mul_comm, ← rsum_mul]
    have each : ∀ s ∈ S.first, μ ^ d * rsum ((S.legs n (some s.2)).map fun w => (s.1 :: w.1, w.2)) (worth price c y) ≤
        c * μ * price s.1 := fun s hs => by
      have one := S.first_level s hs
      have := legs (some s.2) fun P e => by cases e; omega
      rw [Option.elim_some, one, Rat.pow_succ, Rat.pow_zero, Rat.one_mul] at this
      have := Rat.mul_le_mul_of_nonneg_left this (Rat.mul_nonneg c₀ (S.price_nonneg s.1))
      have e : ∀ w : List Nat × Nat, worth price c y (s.1 :: w.1, w.2) = c * price s.1 * worth price c y w := fun w => by
        have := worth_cons price c y s.1 0 w
        rwa [Nat.zero_add, Rat.pow_zero, Rat.mul_one] at this
      rw [rsum_map, rsum_congr fun w _ => e w, rsum_mul]
      grind
    refine Rat.le_trans (rsum_le each) ?_
    rw [rsum_mul]
    have := Rat.mul_le_mul_of_nonneg_left S.first_price (Rat.mul_nonneg c₀ μ₀)
    grind
  have b : rsum (List.range d) (fun l => rsum ((S.row (l + 1)).flatMap fun Q => (S.steps Q).flatMap fun s =>
      (S.legs n s.2).map fun w => (s.1 :: w.1, l + 1 + w.2)) (worth price c y)) * μ ^ d ≤
        W * (c * error * (μ * y * (1 - μ * y)⁻¹)) := by
    have E₀ : 0 ≤ c * error := Rat.mul_nonneg c₀ e₀
    have W₀ : (0 : Rat) ≤ W := by exact_mod_cast Nat.zero_le W
    rw [Rat.mul_comm, ← rsum_mul]
    have each : ∀ l ∈ List.range d, μ ^ d * rsum ((S.row (l + 1)).flatMap fun Q => (S.steps Q).flatMap fun s =>
        (S.legs n s.2).map fun w => (s.1 :: w.1, l + 1 + w.2)) (worth price c y) ≤ W * (c * error) * (μ * y) ^ (l + 1) :=
      fun l _ => by
        rw [rsum_flatMap, ← rsum_mul]
        refine Rat.le_trans (rsum_le_length (B := c * error * (μ * y) ^ (l + 1)) fun Q hQ => ?_) ?_
        · have := error_le (S := S) (Q := Q) (g := l + 1) y₀ c₀ legs
          rw [S.row_level (l + 1) Q hQ] at this
          rw [mul_pow]; grind
        · have : ((S.row (l + 1)).length : Rat) ≤ W := by exact_mod_cast S.row_le (l + 1)
          have := Rat.mul_le_mul_of_nonneg_right this
            (Rat.mul_nonneg E₀ (Rat.pow_nonneg (n := l + 1) (Rat.mul_nonneg μ₀ y₀)))
          grind
    refine Rat.le_trans (rsum_le each) ?_
    rw [rsum_mul]
    have := Rat.mul_le_mul_of_nonneg_left (powers_le (Rat.mul_nonneg μ₀ y₀) z₁ d) (Rat.mul_nonneg W₀ E₀)
    grind
  grind

end

/-! ## Each chain is one of the lists -/

open Net (edges)

/-- How many of the edges belong to the smallest set. -/
abbrev rest (e : Choice) (T : List Dart) : Nat := ((edges T).filter fun i => !e i).length

theorem ends (hN : N.Ok) {t : Dart} (use : N.Uses t) : t.b = N.far ∨ t.b < N.n := by
  have := Leveled.inside hN (Net.joins_symm ▸ use.joins)
  have := use.2.2.2
  simp only [Net.far, Net.near] at *; omega

/-- A chain from a place `a` that is reached by `j` steps of a gap from `P`. -/
theorem walk_legs (hN : N.Ok) (e : Choice) (T : List Dart) : ∀ (n a : Nat) (P : Point) (j : Nat), N.Walk a T N.far → T.length < n →
    (a = N.far ∧ d ≤ P.1 + j ∨ a < N.n ∧ P.apart (S.spot a) ≤ j) →
    ∃ w ∈ S.legs n (some P), w.1 = (edges T).filter e ∧ w.2 ≤ j + rest e T := by
  induction T with
  | nil =>
    intro n a P j hT hn h
    obtain ⟨n, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by simp at hn; omega⟩
    cases hT
    rcases h with ⟨_, h⟩ | ⟨h, _⟩
    · exact ⟨_, List.mem_cons_self, rfl, by simp only; omega⟩
    · exact absurd h (Nat.lt_irrefl _)
  | cons t T ih =>
    intro n a P j hT hn h
    obtain ⟨use, rfl, more⟩ := hT
    obtain ⟨n, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
    rw [List.length_cons] at hn
    obtain ⟨ha, h⟩ := h.resolve_left fun h => use.2.2.1 h.1
    have join := use.joins
    cases c : e t.i with
    | false =>
      -- one more step of the gap
      have next : t.b = N.far ∧ d ≤ P.1 + (j + 1) ∨ t.b < N.n ∧ P.apart (S.spot t.b) ≤ j + 1 := by
        rcases ends hN use with far | near
        · have := (S.far_last t.i t.a ha (far ▸ join)).1
          have := Point.level_le P (S.spot t.a)
          exact .inl ⟨far, by omega⟩
        · have := S.one t.a ha t.b near t.i join
          have := Point.apart_le P (S.spot t.a) (S.spot t.b)
          exact .inr ⟨near, by omega⟩
      obtain ⟨w, hw, h₁, h₂⟩ := ih (n + 1) t.b P (j + 1) more (by omega) next
      refine ⟨w, hw, ?_, ?_⟩
      · rw [h₁]; simp [c]
      · simp only [rest, edges, List.map_cons, List.filter_cons, c, Bool.not_false, if_true, List.length_cons] at h₂ ⊢; omega
    | true =>
      -- an error ends the gap
      have after : ∃ s ∈ S.steps (S.spot t.a), s.1 = t.i ∧ ∃ w ∈ S.legs n s.2, w.1 = (edges T).filter e ∧ w.2 ≤ rest e T := by
        rcases ends hN use with far | near
        · refine ⟨_, (S.far_last t.i t.a ha (far ▸ join)).2, rfl, ([], 0), by cases n <;> simp [legs], ?_, Nat.zero_le _⟩
          cases T with
          | nil => rfl
          | cons t' T => exact absurd (more.2.1.trans far) more.1.2.2.1
        · obtain ⟨w, hw, h₁, h₂⟩ := ih n t.b (S.spot t.b) 0 more (by omega) (.inr ⟨near, by rw [Point.apart_self]; exact Nat.le_refl 0⟩)
          exact ⟨_, S.all t.i t.a ha t.b near join, rfl, w, hw, h₁, by omega⟩
      obtain ⟨s, hs, e₁, w, hw, h₁, h₂⟩ := after
      refine ⟨(s.1 :: w.1, P.apart (S.spot t.a) + w.2), List.mem_cons_of_mem _ (List.mem_flatMap.2 ⟨_, (S.inside t.a ha).2,
        List.mem_flatMap.2 ⟨s, hs, List.mem_map.2 ⟨w, hw, rfl⟩⟩⟩), ?_, ?_⟩
      · simp [e₁, h₁, c]
      · simp only [rest, edges, List.map_cons, List.filter_cons, c, Bool.not_true, Bool.false_eq_true, if_false] at h₂ ⊢; omega

/-- A chain that begins with a gap at the near side, and has come to the place `a` by `j` steps. -/
theorem walk_gap (hN : N.Ok) (e : Choice) (T : List Dart) : ∀ (n a j : Nat), N.Walk a T N.far → T.length ≤ n → a < N.n →
    (S.spot a).1 ≤ j → (edges T).filter e = [] ∨ ∃ w ∈ S.starts n, w.1 = (edges T).filter e ∧ w.2 ≤ j + rest e T := by
  induction T with
  | nil => exact fun _ _ _ _ _ _ _ => .inl rfl
  | cons t T ih =>
    intro n a j hT hn ha h
    obtain ⟨use, rfl, more⟩ := hT
    rw [List.length_cons] at hn
    have join := use.joins
    cases c : e t.i with
    | false =>
      rcases ends hN use with far | near
      · refine .inl ?_
        cases T with
        | nil => simp [c]
        | cons t' T => exact absurd (more.2.1.trans far) more.1.2.2.1
      · have := S.one t.a ha t.b near t.i join
        have := Point.level_le (S.spot t.a) (S.spot t.b)
        rcases ih n t.b (j + 1) more (by omega) near (by omega) with none | ⟨w, hw, h₁, h₂⟩
        · exact .inl (by simp only [edges, List.map_cons, List.filter_cons, c]; exact none)
        · refine .inr ⟨w, hw, ?_, ?_⟩
          · rw [h₁]; simp [c]
          · simp only [rest, edges, List.map_cons, List.filter_cons, c, Bool.not_false, if_true, List.length_cons] at h₂ ⊢; omega
    | true =>
      have after : ∃ s ∈ S.steps (S.spot t.a), s.1 = t.i ∧ ∃ w ∈ S.legs n s.2, w.1 = (edges T).filter e ∧ w.2 ≤ rest e T := by
        rcases ends hN use with far | near
        · refine ⟨_, (S.far_last t.i t.a ha (far ▸ join)).2, rfl, ([], 0), by cases n <;> simp [legs], ?_, Nat.zero_le _⟩
          cases T with
          | nil => rfl
          | cons t' T => exact absurd (more.2.1.trans far) more.1.2.2.1
        · obtain ⟨w, hw, h₁, h₂⟩ := walk_legs S hN e T n t.b (S.spot t.b) 0 more (by omega)
            (.inr ⟨near, by rw [Point.apart_self]; exact Nat.le_refl 0⟩)
          exact ⟨_, S.all t.i t.a ha t.b near join, rfl, w, hw, h₁, by omega⟩
      obtain ⟨s, hs, e₁, w, hw, h₁, h₂⟩ := after
      obtain ⟨pos, inside⟩ := S.inside t.a ha
      have low := (mem_box.1 inside).1
      obtain ⟨l, hl⟩ : ∃ l, (S.spot t.a).1 = l + 1 := ⟨(S.spot t.a).1 - 1, by omega⟩
      refine .inr ⟨(s.1 :: w.1, l + 1 + w.2), List.mem_append_right _ (List.mem_flatMap.2 ⟨l, List.mem_range.2 (by omega),
        List.mem_flatMap.2 ⟨_, hl ▸ S.row_all t.a ha, List.mem_flatMap.2 ⟨s, hs, List.mem_map.2 ⟨w, hw, rfl⟩⟩⟩⟩), ?_, ?_⟩
      · simp [e₁, h₁, c]
      · simp only [rest, edges, List.map_cons, List.filter_cons, c, Bool.not_true, Bool.false_eq_true, if_false] at h₂ ⊢; omega

/-- Every chain from side to side: its errors are one of the lists, with at most as many steps in gaps as there are other
edges in the chain. -/
theorem walk_starts (hN : N.Ok) (e : Choice) {T : List Dart} {n : Nat} (hT : N.Walk N.near T N.far) (hn : T.length ≤ n) :
    (edges T).filter e = [] ∨ ∃ w ∈ S.starts n, w.1 = (edges T).filter e ∧ w.2 ≤ rest e T := by
  cases T with
  | nil => exact (Nat.succ_ne_self N.n hT).elim
  | cons t T =>
    obtain ⟨use, ha, more⟩ := hT
    rw [List.length_cons] at hn
    obtain ⟨hb, first⟩ := S.first_all t.i t.b (ha ▸ use.joins)
    have one := S.first_level _ first
    cases c : e t.i with
    | false =>
      rcases walk_gap S hN e T n t.b 1 more (by omega) hb (Nat.le_of_eq one) with none | ⟨w, hw, h₁, h₂⟩
      · exact .inl (by simp only [edges, List.map_cons, List.filter_cons, c]; exact none)
      · refine .inr ⟨w, hw, ?_, ?_⟩
        · rw [h₁]; simp [c]
        · simp only [rest, edges, List.map_cons, List.filter_cons, c, Bool.not_false, if_true, List.length_cons] at h₂ ⊢; omega
    | true =>
      obtain ⟨w, hw, h₁, h₂⟩ := walk_legs S hN e T n t.b (S.spot t.b) 0 more (by omega)
        (.inr ⟨hb, by rw [Point.apart_self]; exact Nat.le_refl 0⟩)
      refine .inr ⟨(t.i :: w.1, w.2), List.mem_append_left _ (List.mem_flatMap.2 ⟨_, first, List.mem_map.2 ⟨w, hw, rfl⟩⟩), ?_, ?_⟩
      · simp [h₁, c]
      · simp only [rest, edges, List.map_cons, List.filter_cons, c, Bool.not_true, Bool.false_eq_true, if_false] at h₂ ⊢; omega

/-- A chain has at least `d` steps. -/
theorem length_ge (hN : N.Ok) (T : List Dart) : ∀ a < N.n, N.Walk a T N.far → d ≤ (S.spot a).1 + T.length := by
  induction T with
  | nil => intro a ha hT; cases hT; exact absurd ha (Nat.lt_irrefl _)
  | cons t T ih =>
    intro a ha hT
    obtain ⟨use, rfl, more⟩ := hT
    rw [List.length_cons]
    rcases ends hN use with far | near
    · have := (S.far_last t.i t.a ha (far ▸ use.joins)).1; omega
    · have := S.one t.a ha t.b near t.i use.joins
      have := Point.level_le (S.spot t.a) (S.spot t.b)
      have := ih t.b near more
      omega

include S in
theorem length_ge_near (hN : N.Ok) {T : List Dart} (hT : N.Walk N.near T N.far) : d ≤ T.length := by
  cases T with
  | nil => exact (Nat.succ_ne_self N.n hT).elim
  | cons t T =>
    obtain ⟨use, ha, more⟩ := hT
    obtain ⟨hb, first⟩ := S.first_all t.i t.b (ha ▸ use.joins)
    have := S.length_ge hN T t.b hb more
    have one := S.first_level _ first
    rw [List.length_cons]; simp only at one; omega

end Spaced

/-! ## The theorem -/

/-- **The two inequalities between numbers.**  At `p₀` an error costs `p₀ x` times its price, and a step in a gap costs
`1 / x`.  All gaps from one place and one error behind them cost at most 1, with a factor `μ` for each level. -/
structure Closes (x μ p₀ side error K : Rat) : Prop where
  p_pos : 0 < p₀
  μ_pos : 0 < μ
  x_large : 1 < x
  x_large' : 1 < μ * x
  μ_lt : μ < x
  error_nonneg : 0 ≤ error
  close : p₀ * x * error * (μ⁻¹ * x⁻¹ * squares (μ⁻¹ * x⁻¹) (1 + 2 * (x - 1)⁻¹) 1 + squares (μ * x⁻¹) (1 + 2 * (x - 1)⁻¹) 0) ≤ 1
  far : 1 ≤ p₀ * x * error * (2 + 2 * (x - 1)⁻¹) ^ 2
  constant : p₀ * x * side * μ + p₀ * x * error * (μ * x⁻¹ * (1 - μ * x⁻¹)⁻¹) ≤ K

theorem wgt_scaled (r : Rat) (q : Nat → Rat) (F : List Nat) : wgt (fun i => r * q i) F = r ^ F.length * wgt q F := by
  induction F with
  | nil => simp [wgt, Rat.pow_zero]
  | cons i F ih => rw [wgt, wgt, ih, List.length_cons, Rat.pow_succ]; grind

theorem rsum_filter_le' {α : Type} (l : List α) (p : α → Bool) {f : α → Rat} (h : ∀ a, 0 ≤ f a) :
    rsum (l.filter p) f ≤ rsum l f := by
  induction l with
  | nil => exact Rat.le_refl
  | cons a l ih =>
    have := h a
    cases c : p a <;> simp only [List.filter_cons, c, if_true, Bool.false_eq_true, if_false, rsum_cons] <;> grind

/-- Does a list have at least `k` errors, and at most as many steps in gaps as errors? -/
def enough (k : Nat) (w : List Nat × Nat) : Bool := decide (w.2 ≤ w.1.length) && decide (k ≤ w.1.length)

/-- If a smallest set with the same ends differs from the errors at the near side, then the errors contain one of the lists with
at least `k` errors. -/
theorem Spaced.bad_listed {N : Net} (hN : N.Ok) (unit : ∀ i < N.m, N.w i = 1) {d A B W : Nat} {μ : Rat} {price : Nat → Rat}
    {side error : Rat} (S : Spaced N d A B W μ price side error) {k : Nat} (k₁ : 1 ≤ k) (hk : 2 * k ≤ d + 1) {e : Choice}
    (he : N.Bad 0 e) : ∃ F ∈ ((S.starts N.m).filter (enough k)).map (·.1), F.Nodup ∧ ∀ i ∈ F, e i = true := by
  obtain ⟨T, hT, hn, hl, half⟩ := covers_half hN unit he
  have long := S.length_ge_near hN hT
  have len : (Net.edges T).length = T.length := List.length_map ..
  have two := length_split e (Net.edges T)
  rcases S.walk_starts hN e hT hl with none | ⟨w, hw, h₁, h₂⟩
  · rw [none, List.length_nil] at half; omega
  · refine ⟨w.1, List.mem_map.2 ⟨w, List.mem_filter.2 ⟨hw, ?_⟩, rfl⟩, h₁ ▸ hn.sublist List.filter_sublist,
      fun i hi => (List.mem_filter.1 (h₁ ▸ hi)).2⟩
    simp only [enough, Bool.and_eq_true, decide_eq_true_eq, h₁]
    simp only [Spaced.rest] at h₂
    omega

/-- All lists with at least `k` errors, for any `k`. -/
theorem Spaced.enough_le {N : Net} {d A B W : Nat} {μ : Rat} {price : Nat → Rat}
    {side error : Rat} (S : Spaced N d A B W μ price side error) {x p₀ K : Rat} (H : Closes x μ p₀ side error K)
    (hd : 2 ≤ d) (k : Nat) {p : Rat} (p₁ : 0 ≤ p) (p₂ : p ≤ p₀) :
    rsum ((S.starts N.m).filter (enough k)) (fun w => wgt (fun i => p * price i) w.1) ≤ W * K * (p / p₀) ^ k / μ ^ d := by
  have x₀ : 0 < x := by have := H.x_large; grind
  have p₀' := H.p_pos
  have μ₀ := H.μ_pos
  have y₀ : 0 < x⁻¹ := Rat.inv_pos.2 x₀
  have ν₀ : 0 < μ⁻¹ := Rat.inv_pos.2 μ₀
  have xy : x * x⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
  have inv : μ * μ⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
  have pinv : p₀ * p₀⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
  have p₀i : 0 < p₀⁻¹ := Rat.inv_pos.2 p₀'
  have s₀ : 0 < (x - 1)⁻¹ := Rat.inv_pos.2 (by have := H.x_large; grind)
  have xs : (x - 1) * (x - 1)⁻¹ = 1 := Rat.mul_inv_cancel _ (by have := H.x_large; grind)
  have y₁ : x⁻¹ ≤ 1 := by have := Rat.mul_le_mul_of_nonneg_right (Rat.le_of_lt H.x_large) (Rat.le_of_lt y₀); grind
  have z₁ : μ * x⁻¹ < 1 := by have := Rat.mul_lt_mul_of_pos_right H.μ_lt y₀; grind
  have z₂ : μ⁻¹ * x⁻¹ < 1 := by
    have := Rat.mul_lt_mul_of_pos_right H.x_large' (Rat.mul_pos ν₀ y₀)
    have e : μ * x * (μ⁻¹ * x⁻¹) = μ * μ⁻¹ * (x * x⁻¹) := by grind
    rwa [e, inv, xy, Rat.one_mul, Rat.one_mul] at this
  have hs : (x - 1)⁻¹ = x⁻¹ * ((x - 1)⁻¹ + 1) := by grind
  have c₀ : 0 ≤ p₀ * x := Rat.le_of_lt (Rat.mul_pos p₀' x₀)
  have t₀ : 0 ≤ p / p₀ := by rw [Rat.div_def]; exact Rat.mul_nonneg p₁ (Rat.le_of_lt p₀i)
  have t₁ : p / p₀ ≤ 1 := by
    have := Rat.mul_le_mul_of_nonneg_right p₂ (Rat.le_of_lt p₀i); rw [Rat.div_def]; grind
  have pt : ∀ i, p * price i = p / p₀ * x⁻¹ * (p₀ * x * price i) := fun i => by rw [Rat.div_def]; grind
  have all := Spaced.starts_le (S := S) inv (Rat.le_of_lt μ₀) (Rat.le_of_lt ν₀) (Rat.le_of_lt y₀) y₁ (Rat.le_of_lt s₀) hs c₀
    H.error_nonneg z₁ z₂ H.close H.far hd N.m
  have worth₀ : ∀ w, 0 ≤ Spaced.worth price (p₀ * x) x⁻¹ w := fun w =>
    Rat.mul_nonneg (wgt_nonneg (fun i => Rat.mul_nonneg c₀ (S.price_nonneg i)) _) (Rat.pow_nonneg (Rat.le_of_lt y₀))
  have tk : 0 ≤ (p / p₀) ^ k := Rat.pow_nonneg t₀
  have each : ∀ w ∈ (S.starts N.m).filter (enough k), wgt (fun i => p * price i) w.1 ≤
      (p / p₀) ^ k * Spaced.worth price (p₀ * x) x⁻¹ w := fun w hw => by
    have hw := (List.mem_filter.1 hw).2
    simp only [enough, Bool.and_eq_true, decide_eq_true_eq] at hw
    rw [funext pt, wgt_scaled, mul_pow, Spaced.worth]
    have a := pow_anti t₀ t₁ hw.2
    have b := pow_anti (Rat.le_of_lt y₀) y₁ hw.1
    have w₀ := wgt_nonneg (fun i => Rat.mul_nonneg c₀ (S.price_nonneg i)) w.1
    have ab := Rat.le_trans (Rat.mul_le_mul_of_nonneg_right a (Rat.pow_nonneg (n := w.1.length) (Rat.le_of_lt y₀)))
      (Rat.mul_le_mul_of_nonneg_left b tk)
    have := Rat.mul_le_mul_of_nonneg_right ab w₀
    grind
  refine Rat.le_trans (rsum_le each) ?_
  rw [rsum_mul]
  have pow : 0 < μ ^ d := Rat.pow_pos μ₀
  have minv : μ ^ d * (μ ^ d)⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
  have mi₀ : 0 ≤ (μ ^ d)⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 pow)
  have W₀ : (0 : Rat) ≤ W := by exact_mod_cast Nat.zero_le W
  have h₁ := Rat.le_trans (Rat.le_trans (Rat.mul_le_mul_of_nonneg_right
    (rsum_filter_le' (S.starts N.m) (enough k) worth₀) (Rat.le_of_lt pow)) all) (Rat.mul_le_mul_of_nonneg_left H.constant W₀)
  have h₂ := Rat.mul_le_mul_of_nonneg_left (Rat.mul_le_mul_of_nonneg_right h₁ mi₀) tk
  rw [Rat.mul_assoc _ (μ ^ d), minv, Rat.mul_one] at h₂
  refine Rat.le_trans h₂ (le_of_same ?_)
  rw [Rat.div_def (_ * _)]
  rw [← Rat.mul_assoc, Rat.mul_comm (_ ^ k)]

/-- **The bound for every distance, with gaps.**  Let the places of the graph `N` be placed in space, with levels up to `d`
and at most `W` places on each level, and let the numbers close at `p₀`.  Edge `i` has the price `price i`: any set of
edges is hit with probability at most the product of its prices times `p`, for one `p ≤ p₀` (`cover`; the edges need not be
independent).  Then the probability that a smallest set with the same ends differs from the errors at the near side is at
most `W K (p / p₀) ^ k / μ ^ d`, where `2 k ≤ d + 1`. -/
theorem every_gap {N : Net} (hN : N.Ok) (unit : ∀ i < N.m, N.w i = 1) {d A B W : Nat} {μ : Rat} {price : Nat → Rat}
    {side error : Rat} (S : Spaced N d A B W μ price side error) {x p₀ K : Rat} (H : Closes x μ p₀ side error K)
    (hd : 2 ≤ d) {k : Nat} (k₁ : 1 ≤ k) (hk : 2 * k ≤ d + 1) {p : Rat} (p₁ : 0 ≤ p) (p₂ : p ≤ p₀) {Pr : (Choice → Prop) → Rat}
    (cover : ∀ (𝓕 : List (List Nat)) {A : Choice → Prop}, (∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) →
      Pr A ≤ rsum 𝓕 (wgt fun i => p * price i)) :
    Pr (N.Bad 0) ≤ W * K * (p / p₀) ^ k / μ ^ d := by
  refine Rat.le_trans (cover _ fun e he => S.bad_listed hN unit k₁ hk he) ?_
  rw [rsum_map]
  exact S.enough_le H hd k p₁ p₂

end LerProof
