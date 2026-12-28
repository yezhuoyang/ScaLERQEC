import LerProof.Masses
/-!
# The price of all walks, in a table

The lower end is a sum over walks, each with its weight times one minus its price.  The price of a walk is a sum over windows, but it can
be computed run by run: `Key` names the numbers that a rest of a walk needs to know, and `Key.next` says how each of them follows from
those of the rest behind the first run.  A table with one entry for each door, key and lane that satisfies the same relations as
inequalities is an upper limit of the sums over all walks (`Ledger.bound`).
-/
namespace LerProof
open DecoderProof

theorem Plan.lane_nonneg {Λ : Lanes} (ok : Λ.Ok) {w : List Leg} (h : ∀ r ∈ w, 0 ≤ r.lo ∧ 0 ≤ r.hi) (j : Int) : 0 ≤ Plan.lane Λ w j := by
  induction w generalizing j with
  | nil => rw [Plan.lane]; split; exact (ok.last j).1; exact Rat.le_refl
  | cons r w ih =>
    have ih := ih fun r' h' => h r' (by simp [h'])
    obtain ⟨a, b⟩ := h r (by simp)
    rw [Plan.lane]; split
    · exact Rat.add_nonneg (Rat.mul_nonneg a (ih _)) (Rat.mul_nonneg b (ih _))
    · exact Rat.le_refl

/-- Numbers for the rests of the walks that follow from each other. -/
structure Ledger (κ : Type) where
  /-- The number for a walk from a door. -/
  value : κ → Nat → List Leg → Rat
  /-- Its limit for the empty walk at the far side. -/
  stop : κ → Rat
  /-- Its parts behind the first run, with weights. -/
  next : κ → Nat → Leg → List (κ × Rat)

namespace Ledger
variable {κ : Type} (𝓥 : Ledger κ)

/-- `live k s` says that the number `k` is needed at the door `s`. -/
structure Ok (D : Plan) (z : Nat) (live : κ → Nat → Prop) : Prop where
  stop : ∀ k s, live k s → (D s).place = z → 𝓥.value k s [] ≤ 𝓥.stop k
  next : ∀ k s r w, live k s → D.Goes z s (r :: w) → 𝓥.value k s (r :: w) ≤ rsum (𝓥.next k s r) fun t => t.2 * 𝓥.value t.1 r.next w
  live : ∀ k s, live k s → ∀ r ∈ (D s).runs, ∀ t ∈ 𝓥.next k s r, 0 ≤ t.2 ∧ live t.1 r.next

/-- What a table has to satisfy at the door `s` for the number `k`. -/
def Holds (D : Plan) (Λ : Lanes) (z : Nat) (X : κ → Nat → Int → Rat) (k : κ) (s : Nat) : Prop :=
  ∀ j : Int, 0 ≤ X k s j ∧ (j.natAbs ≤ Λ.reach → (if (D s).place = z then Λ.last j * 𝓥.stop k else 0) + (rsum (D s).runs fun r =>
    rsum (𝓥.next k s r) fun t => t.2 * (r.lo * X t.1 r.next (-(j + r.shift)) + r.hi * X t.1 r.next (-(j + r.shift + 1)))) ≤ X k s j)

variable {𝓥} {D : Plan} {Λ : Lanes} {z : Nat} {live : κ → Nat → Prop} {X : κ → Nat → Int → Rat}

/-- **The table is a limit of the sums over the walks.** -/
theorem bound (ok : 𝓥.Ok D z live) (lanes : Λ.Ok) (weights : ∀ s, ∀ r ∈ (D s).runs, 0 ≤ r.lo ∧ 0 ≤ r.hi)
    (holds : ∀ k s, live k s → 𝓥.Holds D Λ z X k s) (n : Nat) {k : κ} {s : Nat} (h : live k s) (j : Int) :
    rsum (D.walks z n s) (fun w => Plan.lane Λ w j * 𝓥.value k s w) ≤ X k s j := by
  have stopped {k : κ} {s : Nat} (h : live k s) (j : Int) (hj : j.natAbs ≤ Λ.reach) :
      ind ((D s).place = z) * (Plan.lane Λ [] j * 𝓥.value k s []) ≤ if (D s).place = z then Λ.last j * 𝓥.stop k else 0 := by
    rw [Plan.lane, if_pos hj]
    by_cases f : (D s).place = z
    · rw [ind_true f, if_pos f, Rat.one_mul]; exact Rat.mul_le_mul_of_nonneg_left (ok.stop k s h f) (lanes.last j).1
    · rw [ind_false f, if_neg f, Rat.zero_mul]; exact Rat.le_refl
  have outside (w : List Leg) {j : Int} (hj : ¬ j.natAbs ≤ Λ.reach) : Plan.lane Λ w j = 0 := by
    cases w <;> rw [Plan.lane, if_neg hj]
  have rows (k : κ) (s : Nat) (h : live k s) (j : Int) : 0 ≤ rsum (D s).runs fun r =>
      rsum (𝓥.next k s r) fun t => t.2 * (r.lo * X t.1 r.next (-(j + r.shift)) + r.hi * X t.1 r.next (-(j + r.shift + 1))) :=
    rsum_nonneg fun r hr => rsum_nonneg fun t ht => by
      obtain ⟨c, l⟩ := ok.live k s h r hr t ht
      obtain ⟨a, b⟩ := weights s r hr
      exact Rat.mul_nonneg c (Rat.add_nonneg (Rat.mul_nonneg a (holds _ _ l _).1) (Rat.mul_nonneg b (holds _ _ l _).1))
  induction n generalizing k s j with
  | zero =>
    by_cases hj : j.natAbs ≤ Λ.reach
    · have a := (holds k s h j).2 hj
      have b := rows k s h j
      have c := stopped h j hj
      have e : rsum (D.walks z 0 s) (fun w => Plan.lane Λ w j * 𝓥.value k s w)
          = ind ((D s).place = z) * (Plan.lane Λ [] j * 𝓥.value k s []) := by
        rw [Plan.walks]
        by_cases f : (D s).place = z
        · rw [if_pos f, ind_true f, rsum_cons, rsum_nil, Rat.one_mul, Rat.add_zero]
        · rw [if_neg f, ind_false f, rsum_nil, Rat.zero_mul]
      rw [e]; grind
    · rw [rsum_congr (g := fun _ => 0) fun w _ => by rw [outside w hj, Rat.zero_mul], rsum_zero]; exact (holds k s h j).1
  | succ n ih =>
    by_cases hj : j.natAbs ≤ Λ.reach
    · refine Rat.le_trans ?_ ((holds k s h j).2 hj)
      rw [Plan.rsum_walks]
      have rest : rsum (D s).runs (fun r => rsum (D.walks z n r.next) fun w => Plan.lane Λ (r :: w) j * 𝓥.value k s (r :: w)) ≤
          rsum (D s).runs fun r => rsum (𝓥.next k s r) fun t =>
            t.2 * (r.lo * X t.1 r.next (-(j + r.shift)) + r.hi * X t.1 r.next (-(j + r.shift + 1))) := by
        refine rsum_le fun r hr => ?_
        obtain ⟨lo, hi⟩ := weights s r hr
        let a := -(j + r.shift)
        let b := -(j + r.shift + 1)
        have each : ∀ w ∈ D.walks z n r.next, Plan.lane Λ (r :: w) j * 𝓥.value k s (r :: w) ≤ rsum (𝓥.next k s r) fun t =>
            t.2 * (r.lo * (Plan.lane Λ w a * 𝓥.value t.1 r.next w) + r.hi * (Plan.lane Λ w b * 𝓥.value t.1 r.next w)) := fun w hw => by
          have go := Plan.walks_go hw
          have pos := Plan.goes_mem weights go
          have la := Plan.lane_nonneg lanes pos a
          have lb := Plan.lane_nonneg lanes pos b
          have := Rat.mul_le_mul_of_nonneg_left (ok.next k s r w h ⟨hr, go⟩)
            (Rat.add_nonneg (Rat.mul_nonneg lo la) (Rat.mul_nonneg hi lb))
          rw [Plan.lane, if_pos hj]
          refine Rat.le_trans this ?_
          rw [← rsum_mul]
          exact rsum_le fun t _ => by simp only [a, b]; grind
        refine Rat.le_trans (rsum_le each) ?_
        rw [rsum_comm]
        refine rsum_le fun t ht => ?_
        obtain ⟨c, l⟩ := ok.live k s h r hr t ht
        rw [rsum_mul, rsum_add, rsum_mul, rsum_mul]
        have x := Rat.mul_le_mul_of_nonneg_left (ih l a) lo
        have y := Rat.mul_le_mul_of_nonneg_left (ih l b) hi
        exact Rat.mul_le_mul_of_nonneg_left (by simp only [a, b] at *; grind) c
      have := stopped h j hj
      grind
    · rw [rsum_congr (g := fun _ => 0) fun w _ => by rw [outside w hj, Rat.zero_mul], rsum_zero]; exact (holds k s h j).1

end Ledger
end LerProof
