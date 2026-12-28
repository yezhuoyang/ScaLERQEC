import LerProof.Drawn
/-!
# Draws that are accepted by a rule

In `Drawn` a draw is accepted with the probability `1 / many`, where `many` is the number of ways in which its pattern can
be found.  That needs the whole list.  If the list is too long to be written down, as the list of all halves of all logical
operators up to some size, there is another way with the same law: a *rule* names one item of the list for each pattern, and
the draw is accepted if it came from this item, and then with the probability `1 / ways`, where `ways` is the number of ways
to give the marks of this one item to different operations that have flipped them.  (A program can instead name one of
these ways and accept the draw if it came this way.  Each of them is equally likely, so that is the same.)

The items are numbered `0 … m - 1`.  Item `j` is the set of marks `F j`, and its marks are bought at the prices `q j`, which
may differ from item to item.  The same set may occur several times.

* `drawBy_law`: the probability that a draw is accepted and has a property `A` is the probability of `A` in the circuit,
  divided by `U`, if the rule names, for each pattern with the property, an item that the pattern contains.
* `drawBy_le`: without this condition it is at most that.
* `drawBy_proper`: all numbers are probabilities if `U` is at least the sum of the products of the prices.
* `Proper.limits_tail`: what the numbers of accepted draws prove if the events cover the value only up to a rest.
-/
namespace LerProof
open DecoderProof

namespace Drawn
open Chance

variable {den m : Nat} {F : Nat → List Nat} {q : Nat → Nat → Rat} {U : Rat} {rule : Tally → Nat} {cs : List Channel}

/-- **One draw with a rule.**  Step 1 chooses item `j` with the product of its prices, divided by `U`, as the probability.
Steps 2 and 3 are those of `Drawn.draw`.  Step 4 accepts the pattern if the rule names item `j` for it, and then with one
divided by the number of ways to find the pattern from this item.  The result is `none` if the draw is void or not
accepted. -/
def drawBy (den m : Nat) (F : Nat → List Nat) (q : Nat → Nat → Rat) (U : Rat) (rule : Tally → Nat) (cs : List Channel) :
    Chance (Option Tally) := do
  let some j ← choose (List.range m) fun j => wgt (q j) (F j) / U | return none
  let some n ← forced den (q j) (F j) cs | return none
  let some _ ← choose [()] fun _ => if rule n = j then 1 / (ways (F j) n : Rat) else 0 | return none
  return some n

/-- Of the numbers below `m` only `k` counts. -/
private theorem rsum_single (m k : Nat) (f : Nat → Rat) :
    rsum (List.range m) (fun j => if k = j then f j else 0) = if k < m then f k else 0 := by
  induction m with
  | zero => rfl
  | succ m ih =>
    rw [List.range_succ, rsum_append, ih, rsum_cons, rsum_nil, Rat.add_zero]
    by_cases h : k < m
    · rw [if_pos h, if_neg (Nat.ne_of_lt h), if_pos (Nat.lt_succ_of_lt h), Rat.add_zero]
    · by_cases e : k = m
      · subst e; rw [if_neg h, if_pos rfl, if_pos (Nat.lt_succ_self _), Rat.zero_add]
      · rw [if_neg h, if_neg e, if_neg (by omega), Rat.add_zero]

/-- The expected value for one draw, if a void draw counts nothing: only patterns count for which the rule names an item
that they contain. -/
theorem drawBy_eq (hq : ∀ j i, (load i cs : Rat) / den ≤ q j i) {g : Option Tally → Rat} (hg : g none = 0) :
    drawBy den m F q U rule cs g =
      (noise den cs fun n => if rule n < m ∧ ways (F (rule n)) n ≠ 0 then g (some n) else 0) / U := by
  -- step 4
  let part (j : Nat) (n : Tally) : Rat := if rule n = j then 1 / (ways (F j) n : Rat) else 0
  let accept (j : Nat) (r : Option Tally) : Rat := r.elim 0 fun n => part j n * g (some n)
  have expand : drawBy den m F q U rule cs g =
      rsum (List.range m) (fun j => wgt (q j) (F j) / U * forced den (q j) (F j) cs (accept j)) +
        (1 - rsum (List.range m) fun j => wgt (q j) (F j) / U) * g none := by
    have (j : Nat) : forced den (q j) (F j) cs (accept j) = forced den (q j) (F j) cs fun r => (match r with
        | some n => do
          let some _ ← choose [()] fun _ => if rule n = j then 1 / (ways (F j) n : Rat) else 0 | return none
          return some n
        | _ => pure none : Chance (Option Tally)) g := by
      congr 1; funext r
      cases r with
      | none => exact hg.symm
      | some n =>
        show _ = rsum [()] (fun _ => part j n * g (some n)) + (1 - rsum [()] fun _ => part j n) * g none
        rw [hg]; simp only [rsum_cons, rsum_nil, accept, Option.elim_some]; grind
    simp only [this]; rfl
  have (j : Nat) : wgt (q j) (F j) / U * forced den (q j) (F j) cs (accept j) =
      1 / U * noise den cs fun n => ways (F j) n * accept j (some n) := by
    rw [← forced_eq (hq j) (F j) rfl]; grind
  rw [expand, hg, Rat.mul_zero, Rat.add_zero]
  simp only [this, rsum_mul]
  rw [← (noise_linear den cs).rsum]
  have (n : Tally) : rsum (List.range m) (fun j => (ways (F j) n : Rat) * accept j (some n)) =
      if rule n < m ∧ ways (F (rule n)) n ≠ 0 then g (some n) else 0 := by
    have (j : Nat) : (ways (F j) n : Rat) * accept j (some n) =
        if rule n = j then (ways (F j) n : Rat) * (1 / (ways (F j) n : Rat) * g (some n)) else 0 := by
      show (ways (F j) n : Rat) * (part j n * g (some n)) = _
      by_cases e : rule n = j
      · simp only [part, if_pos e]
      · simp only [part, if_neg e, Rat.zero_mul, Rat.mul_zero]
    simp only [this]
    rw [rsum_single]
    by_cases lt : rule n < m
    · by_cases none : ways (F (rule n)) n = 0
      · rw [if_pos lt, if_neg (fun h => h.2 none), none]; exact Rat.zero_mul _
      · have : (ways (F (rule n)) n : Rat) ≠ 0 := by exact_mod_cast none
        rw [if_pos lt, if_pos ⟨lt, none⟩, ← Rat.mul_assoc, Rat.mul_comm _ (1 / _), Rat.div_mul_cancel this]
        exact Rat.one_mul _
    · rw [if_neg lt, if_neg fun h => lt h.1]
  simp only [this]
  grind

/-- **The law of one draw with a rule.**  Let the prices cover the faults that flip each mark, and let the rule name, for
every pattern with the property `A`, an item of the list that has no mark twice and whose marks were all flipped.  Then the
probability that a draw is accepted and has the property `A` is the probability of `A` in the circuit, divided by `U`. -/
theorem drawBy_law (hq : ∀ j i, (load i cs : Rat) / den ≤ q j i) {A : Tally → Prop}
    (hA : ∀ n, A n → rule n < m ∧ (F (rule n)).Nodup ∧ ∀ i ∈ F (rule n), 0 < n i) :
    (drawBy den m F q U rule cs).Pr (Accepted A) = (noise den cs).Pr A / U := by
  show drawBy den m F q U rule cs (fun r => ind (Accepted A r)) = noise den cs (fun n => ind (A n)) / U
  rw [drawBy_eq hq (ind_false id)]
  congr 2; funext n
  split
  · rfl
  · rename_i none
    refine (ind_false fun a => none ?_).symm
    obtain ⟨lt, nodup, all⟩ := hA n a
    exact ⟨lt, Nat.ne_of_gt (ways_pos nodup all)⟩

/-- Without a condition on the rule, a draw is accepted at most as often. -/
theorem drawBy_le (hc : Exclusive den cs) (hq : ∀ j i, (load i cs : Rat) / den ≤ q j i) (hU : 0 ≤ U) (A : Tally → Prop) :
    (drawBy den m F q U rule cs).Pr (Accepted A) ≤ (noise den cs).Pr A / U := by
  show drawBy den m F q U rule cs (fun r => ind (Accepted A r)) ≤ noise den cs (fun n => ind (A n)) / U
  rw [drawBy_eq hq (ind_false id), Rat.div_def, Rat.div_def]
  refine Rat.mul_le_mul_of_nonneg_right ((noise_proper hc).mono fun n => ?_) ?_
  · split
    · exact Rat.le_refl
    · exact ind_nonneg _
  · by_cases h : U = 0
    · rw [h, Rat.inv_zero]; exact Rat.le_refl
    · exact Rat.le_of_lt (Rat.inv_pos.2 (Rat.lt_of_le_of_ne hU (Ne.symm h)))

/-- All numbers in the law of a draw with a rule are probabilities, if the prices cover the faults and `U` covers the
list. -/
theorem drawBy_proper (hc : Exclusive den cs) (hq : ∀ j i, (load i cs : Rat) / den ≤ q j i)
    (hU : rsum (List.range m) (fun j => wgt (q j) (F j)) ≤ U) : (drawBy den m F q U rule cs).Proper := by
  have q₀ (j i : Nat) : 0 ≤ q j i := Rat.le_trans (ratio_nonneg _ _) (hq j i)
  have total : rsum (List.range m) (fun j => wgt (q j) (F j) / U) = rsum (List.range m) (fun j => wgt (q j) (F j)) / U := by
    simp only [Rat.div_def, fun j => Rat.mul_comm (wgt (q j) (F j)) U⁻¹, rsum_mul]; exact Rat.mul_comm _ _
  have each (j : Nat) (hj : j ∈ List.range m) : 0 ≤ wgt (q j) (F j) := wgt_nonneg (q₀ j) _
  refine bind_proper (choose_proper (fun j hj => ?_) ?_) fun j => ?_
  · exact (part_unit (each j hj) (Rat.le_trans (le_rsum (f := fun j => wgt (q j) (F j)) each hj) hU)).1
  · exact total ▸ (part_unit (rsum_nonneg each) hU).2
  · cases j with
    | none => exact pure_proper _
    | some j =>
      refine bind_proper (forced_proper hc (hq j) (F j)) fun n => ?_
      cases n with
      | none => exact pure_proper _
      | some n =>
        have unit : 0 ≤ (if rule n = j then 1 / (ways (F j) n : Rat) else 0) ∧
            (if rule n = j then 1 / (ways (F j) n : Rat) else 0) ≤ 1 := by
          split
          · rcases Nat.eq_zero_or_pos (ways (F j) n) with h | h
            · rw [h, Rat.div_def, show (((0 : Nat) : Rat))⁻¹ = 0 from Rat.inv_zero, Rat.mul_zero]
              exact ⟨Rat.le_refl, by decide⟩
            · exact part_unit (by decide) (by exact_mod_cast h)
          · exact ⟨Rat.le_refl, by decide⟩
        refine bind_proper (choose_proper (fun _ _ => unit.1) ?_) fun a => ?_
        · simp only [rsum_cons, rsum_nil, Rat.add_zero]; exact unit.2
        · cases a <;> exact pure_proper _

end Drawn

namespace Chance
variable {α : Type} {x : Chance α}

/-- **What the numbers of draws prove, with a rest.**  Let `value` be at least `U` times the probability of one event, and
at most `U` times the probability of another one plus a rest.  Then it lies between the lower limit and the upper limit plus
the rest, or the numbers of draws are unlikely. -/
theorem Proper.limits_tail (h : x.Proper) {A B : α → Prop} {U value rest lo hi δ : Rat} {n a b : Nat}
    (below : U * x.Pr A ≤ value) (above : value ≤ U * x.Pr B + rest) (h₁ : LowerLimit U n a δ lo)
    (h₂ : UpperLimit U n b δ hi) : (lo ≤ value ∧ value ≤ hi + rest) ∨ x.Unlikely n a b A B δ := by
  by_cases low : lo ≤ value
  · by_cases high : value ≤ hi + rest
    · exact .inl ⟨low, high⟩
    · refine .inr (.inr (atMost_number h B n b ▸ h₂ _ (h.pr_nonneg B) (h.pr_le_one B) ?_))
      have := Rat.not_le.1 high
      grind
  · refine .inr (.inl (Rat.le_trans (atLeast_number h A n a) (h₁ _ (h.pr_nonneg A) (h.pr_le_one A) ?_)))
    exact Std.lt_of_le_of_lt below (Rat.not_le.1 low)

end Chance

end LerProof
