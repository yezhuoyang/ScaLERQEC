import LerProof.Tolls
import LerProof.Eval
/-!
# The prices of windows, as whole numbers

A `Book` has the limits for all windows in units of `2 ^ -κ`: a row of lanes for each kind of window, by the points that are missing to the
largest number there.  `Reach` checks the rows.  For a window that has forgotten where it started there is one limit for all numbers of
levels, with a factor for each of them.
-/
namespace LerProof
open DecoderProof

theorem rsum_zeros {α : Type} {l : List α} {f : α → Rat} (h : ∀ a ∈ l, f a = 0) : rsum l f = 0 :=
  (rsum_congr (g := fun _ => 0) h).trans (rsum_zero l)

theorem rsum_le_sum {α : Type} {l : List α} {f : α → Rat} {g : α → Nat} {x : Rat} (h : ∀ a ∈ l, f a ≤ g a * x) :
    rsum l f ≤ ((l.map g).sum : Nat) * x := by
  induction l with
  | nil => simp
  | cons a l ih =>
    have := h a (by simp)
    have := ih fun b hb => h b (by simp [hb])
    rw [rsum_cons, List.map_cons, List.sum_cons, Rat.natCast_add]; grind

namespace Grid

/-- The largest value of a function on `0 … n`, and at least 0. -/
def peak (f : Nat → Rat) : Nat → Rat
  | 0 => if f 0 ≤ 0 then 0 else f 0
  | n + 1 => if f (n + 1) ≤ peak f n then peak f n else f (n + 1)

theorem peak_nonneg (f : Nat → Rat) (n : Nat) : 0 ≤ peak f n := by
  induction n with
  | zero => rw [peak]; split <;> grind
  | succ n ih => rw [peak]; split <;> grind

theorem le_peak (f : Nat → Rat) {j n : Nat} (h : j ≤ n) : f j ≤ peak f n := by
  induction n with
  | zero => rw [show j = 0 by omega, peak]; split <;> grind
  | succ n ih =>
    rw [peak]
    by_cases e : j = n + 1
    · rw [e]; split <;> grind
    · have := ih (by omega); split <;> grind

theorem peak_le {f : Nat → Rat} {n : Nat} {c : Rat} (h0 : 0 ≤ c) (h : ∀ j ≤ n, f j ≤ c) : peak f n ≤ c := by
  induction n with
  | zero => rw [peak]; split; exact h0; exact h 0 (Nat.le_refl _)
  | succ n ih => rw [peak]; split; exact ih fun j hj => h j (by omega); exact h _ (Nat.le_refl _)

/-- A limit with a power of `r` for each level: the smallest one. -/
def perLevel (r : Rat) (n : Nat) (f : Nat → Rat) : Rat := peak (fun j => f j * (r ^ j)⁻¹) n

theorem le_perLevel {r : Rat} (hr : 0 < r) (f : Nat → Rat) {j n : Nat} (h : j ≤ n) : f j ≤ perLevel r n f * r ^ j := by
  have := Rat.mul_le_mul_of_nonneg_right (le_peak (fun j => f j * (r ^ j)⁻¹) h) (Rat.le_of_lt (Rat.pow_pos (n := j) hr))
  rwa [Rat.mul_assoc, Rat.inv_mul_cancel _ (Rat.ne_of_gt (Rat.pow_pos hr)), Rat.mul_one] at this

/-- A table of whole numbers with three indices, in one number: `look k R i`. -/
structure Panel where
  width : Nat
  /-- The number of values of `R` and of `i`. -/
  ranks : Nat
  cols : Nat
  data : Nat

def Panel.look (P : Panel) (k R i : Nat) : Nat := Tables.cut P.width P.data ((k * P.ranks + R) * P.cols + i)

/-- A price in units of `2 ^ -κ`. -/
def unitOf (κ : Nat) : Rat := ((2 ^ κ : Nat) : Rat)⁻¹

theorem unitOf_pos (κ : Nat) : 0 < unitOf κ := Rat.inv_pos.2 (by exact_mod_cast Nat.two_pow_pos κ)

theorem unitOf_mul (κ : Nat) : ((2 ^ κ : Nat) : Rat) * unitOf κ = 1 :=
  Rat.mul_inv_cancel _ (Rat.ne_of_gt (by exact_mod_cast Nat.two_pow_pos κ))

/-- The tables of a certificate for the prices of windows. -/
structure Book where
  κ : Nat
  /-- The bits of a lane. -/
  wide : Nat
  /-- For each kind of window the limits by the number of missing points. -/
  rows : Tree Nat
  /-- For `Fares.inner`, `Fares.outer` and `Coarse`, where the second index says if the window stops at the far side; the column `i` is for
  `i - 12` points. -/
  C : Panel
  r : Nat
  /-- The states of open windows, the largest one first. -/
  keys : List Nat

/-- The points `b` of a window have the number `b + spare`. -/
def Book.spare : Nat := 12

namespace Book
variable (B : Book) (𝓖 : Grid)

def floor (b : Nat) : Nat := (B.keys.find? fun k => Nat.ble k b).getD 1

noncomputable def row (near far : Bool) (k J : Nat) : Nat :=
  B.rows.get (Nat.add (Nat.mul 4 (Nat.add (Nat.mul 2 J) (Nat.sub k 1))) (Nat.add (bif far then 2 else 0) (bif near then 1 else 0)))

/-- The limit of a window with `i - 12` points.  It can have `9 * J + 1` points. -/
noncomputable def window (near far : Bool) (k J i : Nat) : Nat :=
  bif Nat.ble i (Nat.add (Nat.mul 9 J) 13) then Tables.cut B.wide (B.row near far k J) (Nat.sub (Nat.add (Nat.mul 9 J) 13) i) else 0

/-- The same as a price. -/
noncomputable def price (near far : Bool) (k J : Nat) (b : Int) : Rat := B.window near far k J (b + 12).toNat * unitOf B.κ

noncomputable def fares : Fares where
  window := B.price
  r := B.r
  inner b := perLevel B.r 𝓖.top fun j => B.price false false 1 j b
  outer b := perLevel B.r 𝓖.top fun j => B.price false true 1 j b
  floor := B.floor

noncomputable def coarse : Coarse where
  inner b := perLevel B.r 𝓖.top fun j => B.price false false 2 j b
  outer b := perLevel B.r 𝓖.top fun j => B.price false true 2 j b

/-- Limits with a power of `r` for each level. -/
noncomputable def levelsOk (j : Nat) : Bool := (List.range' 1 2).all fun k => (List.range B.C.cols).all fun i =>
  Nat.ble (B.window false false k j i) (B.C.look k 0 i * B.r ^ j) && Nat.ble (B.window false true k j i) (B.C.look k 1 i * B.r ^ j)
def shapeOk : Bool := Nat.ble 1 B.r && B.keys.all fun k => Nat.ble 1 k

/-- The prices are limits for all rivals between two places. -/
def Covers (π : Nat → Rat) : Prop := ∀ h z, h = 𝓖.near ∨ h < 𝓖.n → z ≤ 𝓖.n → 𝓖.level h ≤ 𝓖.level z → ∀ b : Int, -12 < b →
  ∀ k, 1 ≤ k → k ≤ 2 → Cost π (𝓖.Between h z b k) (B.price (decide (h = 𝓖.near)) (decide (z = 𝓖.far)) k (𝓖.level z - 𝓖.level h) b)

structure Ok (top : Nat) : Prop where
  shape : B.shapeOk = true
  levels : ∀ j ≤ top, B.levelsOk j = true

variable {B 𝓖}

theorem price_nonneg (near far : Bool) (k J : Nat) (b : Int) : 0 ≤ B.price near far k J b :=
  Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (unitOf_pos _))

theorem price_eq (near far : Bool) (k J i : Nat) : B.price near far k J ((i : Int) - spare) = B.window near far k J i * unitOf B.κ := by
  rw [price, show ((i : Int) - spare + 12).toNat = i by simp only [spare]; omega]

section
variable {top : Nat} (ok : B.Ok top)
include ok

theorem Ok.parts : 1 ≤ B.r ∧ ∀ k ∈ B.keys, 1 ≤ k := by
  have h := ok.shape
  simpa only [shapeOk, Bool.and_eq_true, List.all_eq_true, Nat.ble_eq] using h

/-- The limits with a power for each level. -/
theorem Ok.perLevel_le {k i : Nat} (hk : 1 ≤ k ∧ k ≤ 2) (hi : i < B.C.cols) (far : Bool) :
    perLevel B.r top (fun j => B.price false far k j ((i : Int) - spare)) ≤ B.C.look k (bif far then 1 else 0) i * unitOf B.κ := by
  have r0 : (0 : Rat) < B.r := by exact_mod_cast ok.parts.1
  have e0 := Rat.le_of_lt (unitOf_pos B.κ)
  refine peak_le (Rat.mul_nonneg Rat.natCast_nonneg e0) fun j hj => ?_
  have h := ok.levels j hj
  simp only [levelsOk, Bool.and_eq_true, List.all_eq_true, Nat.ble_eq] at h
  have := h k (List.mem_range'.2 ⟨k - 1, by omega, by omega⟩) i (List.mem_range.2 hi)
  have b : B.window false far k j i ≤ B.C.look k (bif far then 1 else 0) i * B.r ^ j := by cases far; exact this.1; exact this.2
  have p := Rat.pow_pos (n := j) r0
  have b' : (B.window false far k j i : Rat) ≤ B.C.look k (bif far then 1 else 0) i * (B.r : Rat) ^ j := by exact_mod_cast b
  have := Rat.mul_le_mul_of_nonneg_right (Rat.mul_le_mul_of_nonneg_right b' e0) (Rat.le_of_lt (Rat.inv_pos.2 p))
  have one := Rat.mul_inv_cancel _ (Rat.ne_of_gt p)
  show B.price false far k j ((i : Int) - spare) * _ ≤ _
  rw [price_eq]
  rwa [show (B.C.look k (bif far then 1 else 0) i : Rat) * (B.r : Rat) ^ j * unitOf B.κ * ((B.r : Rat) ^ j)⁻¹ =
    B.C.look k (bif far then 1 else 0) i * unitOf B.κ * ((B.r : Rat) ^ j * ((B.r : Rat) ^ j)⁻¹) by grind, one, Rat.mul_one] at this

/-- The limits hold, if the prices of the windows are limits. -/
theorem Ok.fares_ok {π : Nat → Rat} (grid : 𝓖.Ok) (levels : 1 ≤ 𝓖.top ∧ 𝓖.top ≤ 100000) (nonneg : ∀ i, 0 ≤ π i) (cost : B.Covers 𝓖 π) :
    (B.fares 𝓖).Ok 𝓖 π where
  grid := grid
  levels := levels
  nonneg := nonneg
  window_nonneg := price_nonneg
  cost := cost
  r := by show (1 : Rat) ≤ B.r; exact_mod_cast ok.parts.1
  inner b _ _ hj := le_perLevel (show (0 : Rat) < B.r by exact_mod_cast ok.parts.1) (fun j => B.price false false 1 j b) hj
  outer b _ _ hj := le_perLevel (show (0 : Rat) < B.r by exact_mod_cast ok.parts.1) (fun j => B.price false true 1 j b) hj
  inner_nonneg _ := peak_nonneg _ _
  outer_nonneg _ := peak_nonneg _ _
  floor b hb := by
    show 1 ≤ B.floor b ∧ B.floor b ≤ b
    rw [floor]
    cases h : B.keys.find? fun k => Nat.ble k b with
    | none => exact ⟨Nat.le_refl _, hb⟩
    | some k =>
      exact ⟨ok.parts.2 k (List.mem_of_find?_eq_some h), Nat.le_of_ble_eq_true (List.find?_some (p := fun k => Nat.ble k b) h)⟩

theorem Ok.coarse_ok : (B.coarse 𝓖).Ok (B.fares 𝓖) 𝓖 where
  inner b _ _ hj := le_perLevel (show (0 : Rat) < B.r by exact_mod_cast ok.parts.1) (fun j => B.price false false 2 j b) hj
  outer b _ _ hj := le_perLevel (show (0 : Rat) < B.r by exact_mod_cast ok.parts.1) (fun j => B.price false true 2 j b) hj

end
end Book
end Grid
end LerProof
