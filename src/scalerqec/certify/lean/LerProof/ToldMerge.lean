import LerProof.ToldMass
import LerProof.Bounds
/-!
# Several choices of marks for one run

The prices of the rivals depend only on the edges of a walk.  So a table for the prices needs each run only once, with the sum of the
weights of all choices of its marks (`Told.merge`).
-/
namespace LerProof
open DecoderProof

/-- What the prices see of a run. -/
def Leg.bare (r : Leg) : Leg := ⟨r.arcs, r.next, 0, 0, 0, 0, 0, 0⟩

namespace Grid
variable {𝓖 : Grid} {D D' : Plan} {σ : Type}

/-- The gaps and arcs of a walk depend only on the places of its doors and on the arcs of its runs. -/
theorem bare_parts (same : ∀ s, (D' s).place = (D s).place ∧ (D' s).back = (D s).back ∧ (D' s).ahead = (D s).ahead) (s : Nat)
    (w : List Leg) : D'.between 𝓖 s (w.map Leg.bare) = D.between 𝓖 s w ∧ D'.along 𝓖 s (w.map Leg.bare) = D.along 𝓖 s w := by
  induction w generalizing s with
  | nil => simp only [List.map_nil, Plan.between, Plan.along, (same s).1, (same s).2.1, and_self]
  | cons r w ih =>
    obtain ⟨a, b⟩ := ih r.next
    have gap : D'.gap s r.next = D.gap s r.next := by
      simp only [Plan.gap, (same s).1, (same s).2.1, (same r.next).1, (same r.next).2.2]
    exact ⟨show (D'.gap s r.next, D'.along 𝓖 r.next (w.map Leg.bare)) = _ by rw [gap, b]; rfl,
      show 𝓖.joint r.arcs (D'.between 𝓖 r.next (w.map Leg.bare)).1 (D'.between 𝓖 r.next (w.map Leg.bare)).2 = _ by rw [a]; rfl⟩

theorem toll_bare (same : ∀ s, (D' s).place = (D s).place ∧ (D' s).back = (D s).back ∧ (D' s).ahead = (D s).ahead) (𝓜 : Meter σ) (s : Nat)
    (w : List Leg) : 𝓖.toll D' 𝓜 s (w.map Leg.bare) = 𝓖.toll D 𝓜 s w := by
  rw [toll, toll, (bare_parts same s w).1, (bare_parts same s w).2]

end Grid

namespace Told
variable {T : Told} {D : Plan} {μ : Nat → Rat} {Λ : Lanes}

/-- The weights of each run of `D` are the sums over its choices of marks in `T`. -/
def Merges (T : Told) (D : Plan) : Prop := ∀ s, ∀ A B : List Arc → Nat → Int → Rat,
  rsum (T s).steps (fun r => r.lo * A r.arcs r.next r.shift + r.hi * B r.arcs r.next r.shift) =
    rsum (D s).runs fun r => r.lo * A r.arcs r.next r.shift + r.hi * B r.arcs r.next r.shift

/-- **One run for all choices of its marks.** -/
theorem merge (place : ∀ s, (T s).place = (D s).place) (same : T.Merges D) (z n s : Nat) (j : Int) (G : List Leg → Rat) :
    rsum (T.walks z n s) (fun w => Plan.lane Λ (w.map (Step.leg μ)) j * G ((w.map (Step.leg μ)).map Leg.bare)) =
      rsum (D.walks z n s) fun w => Plan.lane Λ w j * G (w.map Leg.bare) := by
  induction n generalizing s j G with
  | zero =>
    rw [walks, Plan.walks, place]
    split <;> rfl
  | succ n ih =>
    rw [rsum_walks, Plan.rsum_walks, place]
    congr 1
    by_cases h : j.natAbs ≤ Λ.reach
    · let A (a : List Arc) (t : Nat) (i : Int) : Rat :=
        rsum (D.walks z n t) fun w => Plan.lane Λ w (-(j + i)) * G (⟨a, t, 0, 0, 0, 0, 0, 0⟩ :: w.map Leg.bare)
      let B (a : List Arc) (t : Nat) (i : Int) : Rat :=
        rsum (D.walks z n t) fun w => Plan.lane Λ w (-(j + i + 1)) * G (⟨a, t, 0, 0, 0, 0, 0, 0⟩ :: w.map Leg.bare)
      have coarse (r : Leg) : rsum (D.walks z n r.next) (fun w => Plan.lane Λ (r :: w) j * G ((r :: w).map Leg.bare)) =
          r.lo * A r.arcs r.next r.shift + r.hi * B r.arcs r.next r.shift := by
        rw [← rsum_mul, ← rsum_mul, ← rsum_add]
        refine rsum_congr fun w _ => ?_
        rw [Plan.lane, if_pos h]
        show (_ : Rat) * G (_ :: w.map Leg.bare) = r.lo * (_ * G (_ :: w.map Leg.bare)) + r.hi * (_ * G (_ :: w.map Leg.bare))
        rw [Leg.bare]; grind
      have fine (r : Step) : rsum (T.walks z n r.next) (fun w => Plan.lane Λ ((r :: w).map (Step.leg μ)) j *
          G (((r :: w).map (Step.leg μ)).map Leg.bare)) = r.lo * A r.arcs r.next r.shift + r.hi * B r.arcs r.next r.shift := by
        rw [show A r.arcs r.next r.shift = _ from (ih r.next (-(j + r.shift)) fun l => G (⟨r.arcs, r.next, 0, 0, 0, 0, 0, 0⟩ :: l)).symm,
          show B r.arcs r.next r.shift = _ from (ih r.next (-(j + r.shift + 1)) fun l => G (⟨r.arcs, r.next, 0, 0, 0, 0, 0, 0⟩ :: l)).symm,
          ← rsum_mul, ← rsum_mul, ← rsum_add]
        refine rsum_congr fun w _ => ?_
        rw [List.map_cons, Plan.lane, if_pos h]
        change (r.lo * Plan.lane Λ (w.map (Step.leg μ)) (-(j + r.shift)) + r.hi * Plan.lane Λ (w.map (Step.leg μ)) (-(j + r.shift + 1))) *
          G (⟨r.arcs, r.next, 0, 0, 0, 0, 0, 0⟩ :: (w.map (Step.leg μ)).map Leg.bare) = _
        grind
      rw [rsum_congr fun r _ => fine r, rsum_congr fun r _ => coarse r]
      exact same s A B
    · have none (w : List Leg) (r : Leg) (c : Rat) : Plan.lane Λ (r :: w) j * c = 0 := by rw [Plan.lane, if_neg h, Rat.zero_mul]
      exact (rsum_zeros fun r _ => rsum_zeros fun w _ => none _ _ _).trans (rsum_zeros fun r _ => rsum_zeros fun w _ => none _ _ _).symm

/-- The sum over the walks of the table is the one over the walks with marks. -/
theorem merge_toll {𝓖 : Grid} {σ : Type} (𝓜 : Meter σ)
    (doors : ∀ s, (T s).place = (D s).place ∧ (T s).back = (D s).back ∧ (T s).ahead = (D s).ahead)
    (same : T.Merges D) (z n s : Nat) (j : Int) :
    rsum (D.walks z n s) (fun w => Plan.lane Λ w j * (1 - 𝓖.toll D 𝓜 s w)) =
      rsum (T.walks z n s) fun w => Plan.lane Λ (w.map (Step.leg μ)) j * (1 - 𝓖.toll (T.plan μ) 𝓜 s (w.map (Step.leg μ))) := by
  have key := merge (T := T) (D := D) (μ := μ) (Λ := Λ) (fun s => (doors s).1) same z n s j fun w => 1 - 𝓖.toll D 𝓜 s w
  rw [rsum_congr fun w _ => by rw [Grid.toll_bare (D := T.plan μ) (D' := D) (fun s => by
      obtain ⟨a, b, c⟩ := doors s; exact ⟨a.symm, b.symm, c.symm⟩)],
    rsum_congr (l := D.walks z n s) fun w _ => by rw [Grid.toll_bare (D := D) (D' := D) fun s => ⟨rfl, rfl, rfl⟩]] at key
  exact key.symm

end Told
end LerProof
