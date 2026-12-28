import LerProof.Charges
/-!
# Sums of rows

A row is a number with one lane for each lane of the walks.  `Fits` says what the lanes of a number are, as long as a limit for them is
small enough.  The limit of a sum is the sum of the limits, so that one comparison at the end is enough for all steps.
-/
namespace LerProof
open DecoderProof

/-- The lanes of `x` are the values of `f`, if the limit `b` of these fits into a lane. -/
structure Fits (w x : Nat) (f : Nat → Nat) (b : Nat) : Prop where
  le : ∀ q, f q ≤ b
  lanes : b < 2 ^ w → ∀ q, lane w x q = f q

namespace Fits
variable {w x y b c : Nat} {f g : Nat → Nat}

theorem self (h : ∀ q, lane w x q ≤ b) : Fits w x (lane w x) b := ⟨h, fun _ _ => rfl⟩

theorem zero : Fits w 0 (fun _ => 0) 0 := ⟨fun _ => Nat.le_refl _, fun _ q => by simp [lane]⟩

theorem add (hx : Fits w x f b) (hy : Fits w y g c) : Fits w (x + y) (fun q => f q + g q) (b + c) where
  le q := Nat.add_le_add (hx.le q) (hy.le q)
  lanes h q := by
    have a := hx.lanes (by omega)
    have b := hy.lanes (by omega)
    rw [lane_add fun j => ?_, a, b]
    rw [a, b]; exact Nat.lt_of_le_of_lt (Nat.add_le_add (hx.le j) (hy.le j)) h

theorem mul (hx : Fits w x f b) (n : Nat) : Fits w (n * x) (fun q => n * f q) (n * b) where
  le q := Nat.mul_le_mul_left n (hx.le q)
  lanes h q := by
    rcases Nat.eq_zero_or_pos n with rfl | hn
    · simp [lane]
    · have a := hx.lanes (Nat.lt_of_le_of_lt (Nat.le_mul_of_pos_left b hn) h)
      rw [lane_mul fun j => ?_, a]
      rw [a]; exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_left n (hx.le j)) h

/-- `f`, moved up by `a` lanes. -/
def up (f : Nat → Nat) (a q : Nat) : Nat := if q < a then 0 else f (q - a)

theorem shift (hx : Fits w x f b) (a : Nat) : Fits w (2 ^ (w * a) * x) (up f a) b where
  le q := by rw [up]; split; exact Nat.zero_le _; exact hx.le _
  lanes h q := by
    rw [Nat.mul_comm, ← Nat.shiftLeft_eq, lane_shiftLeft, up]
    split
    · rfl
    · exact hx.lanes h _

/-- The two shifted copies of a row that a run needs. -/
theorem two (hx : Fits w x f b) (lo hi a a' : Nat) :
    Fits w ((lo * 2 ^ (w * a) + hi * 2 ^ (w * a')) * x) (fun q => lo * up f a q + hi * up f a' q) ((lo + hi) * b) := by
  have := ((hx.shift a).mul lo).add ((hx.shift a').mul hi)
  rwa [← Nat.mul_assoc, ← Nat.mul_assoc, ← Nat.add_mul, ← Nat.add_mul] at this

theorem sum {α : Type} {l : List α} {x : α → Nat} {f : α → Nat → Nat} {b : α → Nat} (h : ∀ a ∈ l, Fits w (x a) (f a) (b a)) :
    Fits w (l.map x).sum (fun q => (l.map fun a => f a q).sum) (l.map b).sum := by
  induction l with
  | nil => exact zero
  | cons a l ih =>
    simp only [List.map_cons, List.sum_cons]
    exact (h a (by simp)).add (ih fun a ha => h a (by simp [ha]))

end Fits

namespace Grid

/-- Some rows, each with its factor. -/
def dot (row : Nat → Nat) (ts : List (Nat × Nat)) : Nat := (ts.map fun t => t.2 * row t.1).sum

theorem up_dot (x : Nat → Nat → Nat) (a q : Nat) (l : List (Nat × Nat)) :
    Fits.up (fun q => dot (fun i => x i q) l) a q = dot (fun i => Fits.up (x i) a q) l := by
  rw [Fits.up]; split
  · rename_i lt
    induction l with
    | nil => rfl
    | cons t l ih =>
      simp only [dot, List.map_cons, List.sum_cons] at *
      rw [← ih, Fits.up, if_pos lt, Nat.mul_zero]
  · rename_i lt
    rw [dot, dot]; congr 1
    exact List.map_congr_left fun t _ => by rw [Fits.up, if_neg lt]

theorem dot_two (c d : Nat) (x y : Nat → Nat) (l : List (Nat × Nat)) : c * dot x l + d * dot y l = dot (fun i => c * x i + d * y i) l := by
  induction l with
  | nil => rfl
  | cons t l ih =>
    simp only [dot, List.map_cons, List.sum_cons] at *
    rw [← ih]; grind

theorem Fits.dot {w cap : Nat} {row : Nat → Nat} (h : ∀ i q, lane w (row i) q ≤ cap) (ts : List (Nat × Nat)) :
    Fits w (dot row ts) (fun q => Grid.dot (fun i => lane w (row i) q) ts) (Grid.dot (fun _ => cap) ts) :=
  Fits.sum fun t _ => (Fits.self (h t.1)).mul t.2

end Grid
end LerProof
