import LerProof.Frames
/-!
# Classes of gaps

Gaps with similar rows share the prices of their single rivals: the row of a class has in each lane the least number of the rows of its
gaps.  A smaller number lets more arcs win, so the price for the class is a limit for each of its gaps.
-/
namespace LerProof
open DecoderProof
namespace Grid
namespace Ruler
variable (Q : Ruler)

/-- The least number in each lane among some rows. -/
noncomputable def least (g : Nat × Nat → Nat) (l : List (Nat × Nat)) : Nat :=
  List.rec 0 (fun p l r => List.rec (g p) (fun _ _ _ => Q.low (g p) r) l) l

/-- `x` is a row with small numbers. -/
def Row (x : Nat) (f : Nat → Nat) : Prop := Packs Q.wide Q.size x f ∧ ∀ i < Q.size, f i ≤ 40

/-- The row `x` is at most the row `y` in each lane. -/
def Under (x y : Nat) : Prop := ∃ f g, Q.Row x f ∧ Q.Row y g ∧ ∀ i < Q.size, f i ≤ g i

variable {Q}

theorem Row.eq {x : Nat} {f g : Nat → Nat} (a : Q.Row x f) (b : Q.Row x g) : ∀ i < Q.size, f i = g i := fun i hi => by
  have := a.1 i; rw [b.1 i, if_pos hi, if_pos hi] at this; exact this.symm

theorem Under.left {x y : Nat} (h : Q.Under x y) : ∃ f, Q.Row x f := let ⟨f, _, a, _⟩ := h; ⟨f, a⟩

section
variable (F : Q.Facts)
include F

theorem Facts.least_ok {g : Nat × Nat → Nat} :
    ∀ {l : List (Nat × Nat)}, (∀ p ∈ l, ∃ f, Q.Row (g p) f) → ∀ p ∈ l, Q.Under (Q.least g l) (g p)
  | [], _, _, h => absurd h List.not_mem_nil
  | [q], all, p, h => by
    obtain rfl := List.mem_singleton.1 h
    obtain ⟨f, hf⟩ := all p h
    exact ⟨f, f, hf, hf, fun _ _ => Nat.le_refl _⟩
  | q :: q' :: l, all, p, h => by
    have pow := F.pow
    obtain ⟨f, hf⟩ := all q (by simp)
    have ih := Facts.least_ok (g := g) (l := q' :: l) fun p hp => all p (List.mem_cons_of_mem _ hp)
    obtain ⟨r, hr⟩ := (ih q' (by simp)).left
    have low : Q.Row (Q.least g (q :: q' :: l)) fun i => min (f i) (r i) :=
      ⟨F.low hf.1 hr.1 (fun i hi => by have := hf.2 i hi; omega) (fun i hi => by have := hr.2 i hi; omega), fun i hi => by
        have := hf.2 i hi; show min (f i) (r i) ≤ 40; omega⟩
    rcases List.mem_cons.1 h with rfl | h
    · exact ⟨_, f, low, hf, fun _ _ => Nat.min_le_left _ _⟩
    · obtain ⟨r', k, a, b, le⟩ := ih p h
      exact ⟨_, k, low, b, fun i hi => Nat.le_trans (Nat.min_le_right _ _) (by rw [hr.eq a i hi]; exact le i hi)⟩

variable (f : Q.sheet.Facts)
include f

theorem Facts.early_row {g : Gap} (h : Q.Fine g) : ∃ r, Q.Row (Q.early g) r :=
  ⟨_, F.early_ok f h, fun i _ => by show _ + _ + 8 * (if _ then 0 else 1) ≤ 40; split <;> omega⟩

theorem Facts.late_row {g : Gap} (h : Q.Fine g) : ∃ r, Q.Row (Q.late g) r :=
  ⟨_, F.late_ok f h, fun i _ => by show _ + _ + 8 * (if _ then 0 else 1) ≤ 40; split <;> omega⟩

omit F f in
theorem bar_le (e a : Arc) : Q.bar e a ≤ 4 := by
  have := lift_le (𝓖 := Q.sheet.grid) a
  rw [bar]
  repeat' split
  all_goals omega

/-- The price of the winners, lane by lane. -/
theorem Facts.wins_eq {x y : Nat} {r r' : Nat → Nat} (hx : Q.Row x r) (hy : Q.Row y r') {e : Arc} (he : e ∈ Q.sheet.grid.arcs) :
    Q.wins (x + y) (Q.limit e) = tot Q.size fun i => if r i + r' i ≤ Q.bar e (Q.arc i) then LerProof.lane Q.wide Q.cost i else 0 := by
  have pow := F.pow
  have small (i : Nat) (hi : i < Q.size) : r i + r' i ≤ 80 := by have := hx.2 i hi; have := hy.2 i hi; omega
  have row := F.cmp (hx.1.add hy.1 fun i hi => by have := small i hi; omega) (F.limit_ok f he)
    (fun i hi => by have := small i hi; omega) fun i _ => by have := bar_le (Q := Q) e (Q.arc i); omega
  rw [wins, F.cost_sum row fun _ _ => flag_le _]
  exact tot_congr fun i _ => by by_cases h : r i + r' i ≤ Q.bar e (Q.arc i) <;> simp [h]

/-- Smaller rows have larger prices. -/
theorem Facts.wins_anti {x y x' y' : Nat} (hx : Q.Under x x') (hy : Q.Under y y') {e : Arc} (he : e ∈ Q.sheet.grid.arcs) :
    Q.wins (x' + y') (Q.limit e) ≤ Q.wins (x + y) (Q.limit e) := by
  obtain ⟨r, r', a, a', le⟩ := hx
  obtain ⟨k, k', b, b', le'⟩ := hy
  rw [F.wins_eq f a b he, F.wins_eq f a' b' he]
  refine tot_mono fun i hi => ?_
  have := le i hi
  have := le' i hi
  by_cases h : r' i + k' i ≤ Q.bar e (Q.arc i)
  · rw [if_pos h, if_pos (by omega)]; exact Nat.le_refl _
  · rw [if_neg h]; exact Nat.zero_le _

end
end Ruler
end Grid
end LerProof
