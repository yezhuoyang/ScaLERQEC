import LerProof.Classes
/-!
# The prices of single rivals for many gaps at once

`Ruler.race` compares the rows of many gaps with the row of one gap on the other side of an arc.  The result has one block for each of
these gaps, with the price of all single rivals.
-/
namespace LerProof
open DecoderProof
namespace Grid
namespace Ruler
variable (Q : Ruler) (room n : Nat)

/-- The lanes of a frame: those of a row, and more, such that a frame has more than `room` bits. -/
def lanes : Nat := Q.size + (room / Q.wide + 1)
/-- The bits of a frame. -/
def frame : Nat := Q.wide * Q.lanes room

noncomputable def signs : Nat := 2 ^ (Q.wide - 1) * Grid.ones Q.wide (Q.lanes room * n)

/-- The first rows and the limits of all frames, as `race` needs them. -/
noncomputable def ahead (limits rows : Nat) : Nat := (limits ||| Q.signs room n) - rows

/-- In each frame the price of the arcs that win between two gaps. -/
noncomputable def race (a y : Nat) : Nat :=
  Grid.race Q.wide (Q.frame room) (Q.signs room n) (spread (Q.frame room) n Q.cost) (spread (Q.frame room) n (2 ^ Q.wide - 1)) a
    (spread (Q.frame room) n y)

variable {Q room n}

theorem size_lt : Q.size < Q.lanes room := by
  have := Nat.zero_le (room / Q.wide)
  show Q.size < Q.size + (room / Q.wide + 1)
  generalize room / Q.wide = a
  generalize Q.size = b
  omega
theorem lanes_pos : 0 < Q.lanes room := Nat.lt_of_le_of_lt (Nat.zero_le _) size_lt

theorem room_le (wide : 0 < Q.wide) : room ≤ Q.frame room := by
  have := Nat.div_add_mod room Q.wide
  have := Nat.mod_lt room wide
  rw [frame, lanes, Nat.mul_add, Nat.mul_succ]
  omega

/-- A row as one of a frame. -/
theorem pad {x : Nat} {f : Nat → Nat} (h : Packs Q.wide Q.size x f) :
    Packs Q.wide (Q.lanes room) x fun i => if i < Q.size then f i else 0 := fun i => by
  rw [h i]
  by_cases c : i < Q.size
  · have := Nat.lt_trans c (size_lt (room := room))
    simp only [c, this, if_true]
  · simp only [c, if_false, ite_self]

theorem frame_pos (wide : 0 < Q.wide) : 0 < Q.frame room := Nat.mul_pos wide lanes_pos

/-- A row is smaller than a frame. -/
theorem row_lt (wide : 0 < Q.wide) {x : Nat} {f : Nat → Nat} (h : Packs Q.wide Q.size x f) : x < 2 ^ Q.frame room :=
  Vec.lt_of_lanes wide fun j hj => by rw [h j, if_neg (Nat.not_lt.2 (Nat.le_trans (Nat.le_of_lt size_lt) hj))]

variable (F : Q.Facts) (f : Q.sheet.Facts)
include F

theorem Facts.total_eq : Q.total = tot Q.size fun i => LerProof.lane Q.wide Q.cost i :=
  Packs.sum (by have := F.wide; omega) (F.packs (x := Q.cost) (by simp) fun _ _ => rfl) F.sum

include f

/-- **All prices with one comparison.** -/
theorem Facts.race_eq {x : Nat → Nat} {e : Nat → Arc} {y : Nat} (hx : ∀ γ < n, ∃ r, Q.Row (x γ) r) (he : ∀ γ < n, e γ ∈ Q.sheet.grid.arcs)
    (hy : ∃ r, Q.Row y r) (small : n * Q.total < 2 ^ Q.wide - 1) :
    Q.race room n (Q.ahead room n (stack (Q.frame room) ((List.range n).map fun γ => Q.limit (e γ)))
      (stack (Q.frame room) ((List.range n).map x))) y =
        stack (Q.frame room) ((List.range n).map fun γ => Q.wins (x γ + y) (Q.limit (e γ))) := by
  classical
  have w := F.wide
  have hw : 0 < Q.wide := by omega
  have pow := F.pow
  have hc : 0 < Q.lanes room := lanes_pos
  have hb : 0 < Q.frame room := Nat.mul_pos hw hc
  have up : 2 ^ Q.wide ≤ 2 ^ Q.frame room := Nat.pow_le_pow_right (by decide) (Nat.le_mul_of_pos_right _ hc)
  obtain ⟨r, hr⟩ : ∃ r : Nat → Nat → Nat, ∀ γ < n, Q.Row (x γ) (r γ) :=
    ⟨fun γ => if h : γ < n then (hx γ h).choose else fun _ => 0, fun γ h => by simp only [dif_pos h]; exact (hx γ h).choose_spec⟩
  obtain ⟨r', hr'⟩ := hy
  have cost : Packs Q.wide Q.size Q.cost fun i => LerProof.lane Q.wide Q.cost i := F.packs (by simp) fun _ _ => rfl
  have key := Grid.race_eq (n := n) hw hc (Packs.stack hw hc fun γ h => pad (room := room) (hr γ h).1) (Packs.fill hw hc (pad hr'.1))
    (Packs.stack hw hc fun γ h => pad (F.limit_ok f (he γ h))) (Packs.fill hw hc (pad cost))
    (fun i hi => by
      have at_ : i / Q.lanes room < n := by rw [Nat.div_lt_iff_lt_mul hc, Nat.mul_comm]; exact hi
      by_cases h : i % Q.lanes room < Q.size
      · have := (hr _ at_).2 _ h
        have := hr'.2 _ h
        simp only [if_pos h]; omega
      · simp only [if_neg h]; omega)
    (fun i hi => by
      have := bar_le (Q := Q) (e (i / Q.lanes room)) (Q.arc (i % Q.lanes room))
      split <;> omega)
    (by
      rw [tot_frames (Q.lanes room) n fun i => if i < Q.size then LerProof.lane Q.wide Q.cost i else 0, lanes, tot_pad, ← F.total_eq]
      exact small)
  rw [Ruler.race, ahead, signs, Grid.ones_eq hw, spread_eq hb (row_lt hw cost), spread_eq hb (by omega), spread_eq hb (row_lt hw hr'.1)]
  refine Eq.trans key (congrArg _ (List.map_congr_left fun γ h => ?_))
  have h := List.mem_range.1 h
  rw [F.wins_eq f (hr γ h) hr' (he γ h), ← tot_pad Q.size (room / Q.wide + 1)]
  refine tot_congr fun j hj => ?_
  have a : (Q.lanes room * γ + j) / Q.lanes room = γ := by rw [Nat.mul_add_div hc, Nat.div_eq_of_lt hj, Nat.add_zero]
  have b : (Q.lanes room * γ + j) % Q.lanes room = j := by rw [Nat.mul_add_mod, Nat.mod_eq_of_lt hj]
  simp only [a, b]
  by_cases c : j < Q.size <;> simp [c]

/-- The same for one arc. -/
theorem Facts.race_one {x : Nat → Nat} {e : Arc} {y : Nat} (hx : ∀ γ < n, ∃ r, Q.Row (x γ) r) (he : e ∈ Q.sheet.grid.arcs)
    (hy : ∃ r, Q.Row y r) (small : n * Q.total < 2 ^ Q.wide - 1) :
    Q.race room n (Q.ahead room n (spread (Q.frame room) n (Q.limit e)) (stack (Q.frame room) ((List.range n).map x))) y =
      stack (Q.frame room) ((List.range n).map fun γ => Q.wins (x γ + y) (Q.limit e)) := by
  have hw : 0 < Q.wide := by have := F.wide; omega
  have := F.race_eq f (room := room) hx (e := fun _ => e) (fun _ _ => he) hy small
  rwa [stack_const (frame_pos hw) (row_lt hw (F.limit_ok f he)), ← spread_eq (frame_pos hw) (row_lt hw (F.limit_ok f he))] at this

end Ruler
end Grid
end LerProof
