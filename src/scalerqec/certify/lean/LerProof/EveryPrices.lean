import LerProof.EveryRates
/-!
# How likely the errors of each step are, for any rates

`Rates.price d e` says how likely the errors of the step `e` are, in units of `1 / unit`, as `fifteenths` does for SD6.  With

* `one` for a gate on one of its two qubits (4 of its 15 errors), and `still` for a qubit without a gate,
* `rest` for the data qubits that wait for the checks,

each price is a sum over the few places where an `X` makes this step (`totalOf_le_price`).  A step at the first or at the last layer has other places than one in the middle,
so the price is the largest of three sums.
-/
namespace LerProof
open DecoderProof
namespace Rates
variable (N : Rates)

/-- An `X` on one of the two qubits of a gate, and not on the other. -/
def one : Nat := 4 * N.gate
/-- An `X` on a qubit without a gate. -/
def still : Nat := 2 * N.idle
/-- An `X` on a data qubit that waits. -/
def rest : Nat := 2 * N.waits.sum
/-- An `X` from a check `X` that spreads, or from a qubit at the side that waits instead. -/
def spread : Nat := max (3 * N.one) N.still

/-- The price of a step in the same layer across `x + y`. -/
def aslant (near far : Prop) [Decidable near] [Decidable far] : Nat :=
  let x := N.spread + if far then 0 else N.one
  let y := N.spread + if near then N.still else N.one
  max (N.reset + x) (max (y + N.measure) (N.rest + x + y))
/-- The price of a step in the same layer along `x + y`. -/
def along (near far : Prop) [Decidable near] [Decidable far] : Nat :=
  let x := if near then 0 else N.one
  let y := if far then N.still else N.one
  max (N.reset + x) (max (y + N.measure) (N.rest + x + y))
/-- The price of a step to an earlier layer. -/
def back (near far miss : Prop) [Decidable near] [Decidable far] [Decidable miss] : Nat :=
  (if near then N.still else N.one) + (if far then 0 else N.one) + (N.one + if miss then N.still else N.one)
/-- The price of a step to a later layer. -/
def forth (near far : Prop) [Decidable near] [Decidable far] : Nat := (if near then 0 else N.one) + if far then N.still else N.one
/-- The price of a check in two layers. -/
def twice (side : Prop) [Decidable side] : Nat := N.reset + N.measure + (2 * N.one + if side then 2 * N.still else 2 * N.one)

/-- **How likely the errors of a step are**, in units of `1 / unit`. -/
def price (d : Nat) (e : Point × Point) : Nat :=
  if e.1.1 = e.2.1 then if e.1.2.1 = e.2.2.1 then N.twice (2 * e.1.2.1 = e.1.1 ∨ 2 * e.1.2.1 = e.1.1 + d) else 2 * N.one
  else if e.1.2.1 = e.2.2.1 then
    if e.1.2.2 = e.2.2.2 then N.aslant (e.1.1 = 0) (e.2.1 = d) else N.forth (e.1.1 = 0) (e.2.1 = d)
  else if e.1.2.2 = e.2.2.2 then N.back (e.1.1 = 0) (e.2.1 = d) (2 * e.1.2.1 = e.1.1 ∨ 2 * e.1.2.1 + 1 = e.1.1 + d)
  else N.along (e.1.1 = 0) (e.2.1 = d)

end Rates

namespace Memory
open Track

variable {N : Rates} {d r t s : Nat} {q : Cell}

/-! ## The weights at each kind of qubit -/

section
variable {x y : Nat}

theorem weightsOf_A (h : Data d (x, y)) (m : (x + y) % 4 = 2) :
    weightOf N d r t 0 (x, y) = (if t = 0 then N.reset else N.rest) + (if 3 ≤ x then N.one else 0) ∧
    weightOf N d r t 1 (x, y) = (if 3 ≤ x then N.one else N.still) ∧
    weightOf N d r t 2 (x, y) = (if y + 3 ≤ 2 * d then N.one else N.still) ∧
    weightOf N d r t 3 (x, y) = (if 3 ≤ y then N.one else N.still) + (if x + 3 ≤ 2 * d then N.one else 0) ∧
    weightOf N d r t 4 (x, y) = (if x + 3 ≤ 2 * d then N.one else N.still) + (if t + 1 = r then N.measure else 0) := by
  have z : ¬ CheckZ d (x, y) := fun h' => not_data_Z h' h
  obtain ⟨z₀, z₁, z₂, z₃⟩ := meets_Z h
  obtain ⟨x₀, x₁, x₂, x₃⟩ := meets_X h
  have two : ¬ (2 : Nat) = 0 := by decide
  simp only [Rates.one, Rates.still, Rates.rest, weightOf, freshOf, leadOf, afterOf, lastOf, leads_data h, busy_data h, z₀, z₁, z₂, z₃, x₀, x₁, x₂, x₃, m, z, h, two,
    true_and, false_and, false_or, or_false, if_true, if_false, Nat.add_zero, and_self]

theorem weightsOf_B (h : Data d (x, y)) (m : (x + y) % 4 = 0) :
    weightOf N d r t 0 (x, y) = (if t = 0 then N.reset else N.rest) ∧
    weightOf N d r t 1 (x, y) = (if 3 ≤ y then N.one else N.still) + (if x + 3 ≤ 2 * d then N.one else 0) ∧
    weightOf N d r t 2 (x, y) = (if x + 3 ≤ 2 * d then N.one else N.still) + (if 3 ≤ x then N.one else 0) ∧
    weightOf N d r t 3 (x, y) = (if 3 ≤ x then N.one else N.still) ∧
    weightOf N d r t 4 (x, y) = (if y + 3 ≤ 2 * d then N.one else N.still) + (if t + 1 = r then N.measure else 0) := by
  have z : ¬ CheckZ d (x, y) := fun h' => not_data_Z h' h
  obtain ⟨z₀, z₁, z₂, z₃⟩ := meets_Z h
  obtain ⟨x₀, x₁, x₂, x₃⟩ := meets_X h
  have two : ¬ (0 : Nat) = 2 := by decide
  simp only [Rates.one, Rates.still, Rates.rest, weightOf, freshOf, leadOf, afterOf, lastOf, leads_data h, busy_data h, z₀, z₁, z₂, z₃, x₀, x₁, x₂, x₃, m, z, h, two,
    true_and, false_and, false_or, or_false, if_true, if_false, Nat.add_zero, and_self]

theorem weightsOf_Z (h : CheckZ d (x, y)) :
    weightOf N d r t 0 (x, y) = N.reset ∧ weightOf N d r t 1 (x, y) = (if y + 1 ≤ 2 * d then N.one else N.still) ∧
    weightOf N d r t 2 (x, y) = (if y + 1 ≤ 2 * d then N.one else N.still) ∧ weightOf N d r t 3 (x, y) = (if 1 ≤ y then N.one else N.still) ∧
    weightOf N d r t 4 (x, y) = (if 1 ≤ y then N.one else N.still) + N.measure := by
  have h' := h
  unfold CheckZ at h'
  have b₀ : Data d (meetZ 0 (x, y)) ↔ y + 1 ≤ 2 * d := by unfold Data; simp only [meetZ] at *; omega
  have b₁ : Data d (meetZ 1 (x, y)) ↔ y + 1 ≤ 2 * d := by unfold Data; simp only [meetZ] at *; omega
  have b₂ : Data d (meetZ 2 (x, y)) ↔ 1 ≤ y := by unfold Data; simp only [meetZ] at *; omega
  have b₃ : Data d (meetZ 3 (x, y)) ↔ 1 ≤ y := by unfold Data; simp only [meetZ] at *; omega
  simp only [Rates.one, Rates.still, weightOf, freshOf, leadOf, afterOf, lastOf, leads_Z h, busy_Z h, b₀, b₁, b₂, b₃, h, true_or, if_true, if_false, Nat.add_zero, and_self]

theorem weightsOf_X (h : CheckX d (x, y)) :
    weightOf N d r t 1 (x, y) = (if x + 1 ≤ 2 * d then 2 * N.one else N.still) ∧
    weightOf N d r t 2 (x, y) = (if x + 1 ≤ 2 * d then N.one else N.still) + (if 1 ≤ x then N.one else 0) ∧
    weightOf N d r t 3 (x, y) = (if 1 ≤ x then 2 * N.one else N.still) := by
  have h' := h
  unfold CheckX at h'
  have b₀ : Data d (meetX 0 (x, y)) ↔ x + 1 ≤ 2 * d := by unfold Data; simp only [meetX] at *; omega
  have b₁ : Data d (meetX 1 (x, y)) ↔ x + 1 ≤ 2 * d := by unfold Data; simp only [meetX] at *; omega
  have b₂ : Data d (meetX 2 (x, y)) ↔ 1 ≤ x := by unfold Data; simp only [meetX] at *; omega
  have b₃ : Data d (meetX 3 (x, y)) ↔ 1 ≤ x := by unfold Data; simp only [meetX] at *; omega
  simp only [Rates.one, Rates.still, weightOf, leadOf, afterOf, leads_X h, busy_X h, b₀, b₁, b₂, b₃]
  refine ⟨?_, trivial, ?_⟩ <;> split <;> omega
end

/-! ## The places of each kind of step -/

/-- The weights that an edge collects are those of the listed places, if no other place makes this step. -/
theorem totalOf_le {e : Point × Point} (he : e ∈ steps d r) (l : List (Nat × Nat × Cell))
    (only : ∀ t s q, t < r → s < 5 → ends d t s q = some e → (t, s, q) ∈ l) :
    totalOf N d r 0 r (index d r e) ≤ (l.map fun x => weightOf N d r x.1 x.2.1 x.2.2).sum := by
  refine Nat.le_trans (sum_le_of_mem (l' := l) (spots_nodup 0 r) fun x hx h => ?_) (sum_map_le fun x _ => by unfold hit; split <;> omega)
  have := mem_spots.1 hx
  refine only x.1 x.2.1 x.2.2 (by omega) this.2.1 (mark_index he ?_)
  by_cases e : mark d r x.1 x.2.1 x.2.2 = some (index d r e)
  · exact e
  · exact absurd (if_neg e) h

section
variable {l p b : Nat} (odd : d % 2 = 1) (hd : 2 ≤ d) (here : Here d r (l, p, b)) (low : l < d)
include odd hd here low

omit hd in
/-- One level and one place along `x + y`, in the same layer: an `X` on a data qubit before both or after both of its checks. -/
private theorem priceOf_111 (he : ((l, p, b), (l + 1, p + 1, b + 1)) ∈ steps d r) (here' : Here d r (l + 1, p + 1, b + 1)) :
    totalOf N d r 0 r (index d r ((l, p, b), (l + 1, p + 1, b + 1))) ≤ N.along (l = 0) (l + 1 = d) := by
  unfold Here at here here'
  simp only at here here'
  have h : Data d (2 * l + 1, 4 * p - 2 * l + 1) := by unfold Data; omega
  refine Nat.le_trans (totalOf_le he ((if b - p < r then [(b - p, 0, (2 * l + 1, 4 * p - 2 * l + 1))] else []) ++
    if p < b then [(b - p - 1, 4, (2 * l + 1, 4 * p - 2 * l + 1))] else []) fun t s ⟨x, y⟩ ht hs h => ?_) ?_
  · rcases ends_inv hs h with ⟨h, m, h'⟩ | ⟨h, m, h'⟩ | ⟨h, h'⟩ | ⟨h, h'⟩ <;> simp only [Data, CheckZ, CheckX] at h <;>
      simp only [seen, Prod.mk.injEq] at h' <;> split <;> split <;>
      simp only [List.mem_append, List.mem_cons, List.not_mem_nil, Prod.mk.injEq, or_false, false_or] <;> omega
  · obtain ⟨w₀, -, -, -, -⟩ := weightsOf_A (N := N) (r := r) (t := b - p) h (by omega)
    obtain ⟨-, -, -, -, w₄⟩ := weightsOf_A (N := N) (r := r) (t := b - p - 1) h (by omega)
    simp only [show 3 ≤ 2 * l + 1 ↔ ¬ l = 0 by omega, show 2 * l + 1 + 3 ≤ 2 * d ↔ ¬ l + 1 = d by omega, ite_not] at w₀ w₄
    simp only [Rates.along]
    generalize N.one = G, N.still = I, N.rest = W, N.reset = S, N.measure = M at *
    clear he h
    have now : (List.map (fun x => weightOf N d r x.1 x.2.1 x.2.2) (if b - p < r then [(b - p, 0, (2 * l + 1, 4 * p - 2 * l + 1))] else [])).sum =
        if b - p < r then (if b - p = 0 then S else W) + (if l = 0 then 0 else G) else 0 := by
      split <;> simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero, w₀]
    have old : (List.map (fun x => weightOf N d r x.1 x.2.1 x.2.2) (if p < b then [(b - p - 1, 4, (2 * l + 1, 4 * p - 2 * l + 1))] else [])).sum =
        if p < b then (if l + 1 = d then I else G) + (if b - p - 1 + 1 = r then M else 0) else 0 := by
      split <;> simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero, w₄]
    rw [List.map_append, List.sum_append, now, old]
    clear now old w₀ w₄
    generalize (if l = 0 then 0 else G) = x, (if l + 1 = d then I else G) = y
    by_cases b - p < r <;> by_cases p < b <;> by_cases b - p = 0 <;> by_cases b - p - 1 + 1 = r <;> simp only [*, if_true, if_false] <;> (repeat split) <;> omega

/-- The same between the two checks. -/
private theorem priceOf_110 (he : ((l, p, b), (l + 1, p + 1, b)) ∈ steps d r) (here' : Here d r (l + 1, p + 1, b)) :
    totalOf N d r 0 r (index d r ((l, p, b), (l + 1, p + 1, b))) ≤ N.back (l = 0) (l + 1 = d) (2 * p = l ∨ 2 * p + 1 = l + d) := by
  unfold Here at here here'
  simp only at here here'
  have h : Data d (2 * l + 1, 4 * p - 2 * l + 1) := by unfold Data; omega
  refine Nat.le_trans (totalOf_le he [(b - p - 1, 1, (2 * l + 1, 4 * p - 2 * l + 1)), (b - p - 1, 2, (2 * l + 1, 4 * p - 2 * l + 1)),
    (b - p - 1, 3, (2 * l + 1, 4 * p - 2 * l + 1))] fun t s ⟨x, y⟩ ht hs h => ?_) ?_
  · rcases ends_inv hs h with ⟨h, m, h'⟩ | ⟨h, m, h'⟩ | ⟨h, h'⟩ | ⟨h, h'⟩ <;> simp only [Data, CheckZ, CheckX] at h <;>
      simp only [seen, Prod.mk.injEq] at h' <;>
      (have k : x = 2 * l + 1 ∧ y = 4 * p - 2 * l + 1 ∧ t = b - p - 1 ∧ (s = 1 ∨ s = 2 ∨ s = 3) := ⟨by omega, by omega, by omega, by omega⟩
       obtain ⟨rfl, rfl, rfl, rfl | rfl | rfl⟩ := k <;> simp)
  · obtain ⟨-, w₁, w₂, w₃, -⟩ := weightsOf_A (N := N) (r := r) (t := b - p - 1) h (by omega)
    simp only [Rates.back, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero, w₁, w₂, w₃]
    simp only [show 3 ≤ 2 * l + 1 ↔ ¬ l = 0 by omega, show 4 * p - 2 * l + 1 + 3 ≤ 2 * d ↔ ¬ 2 * p + 1 = l + d by omega,
      show 3 ≤ 4 * p - 2 * l + 1 ↔ ¬ 2 * p = l by omega, show 2 * l + 1 + 3 ≤ 2 * d ↔ ¬ l + 1 = d by omega]
    simp only [ite_not]
    generalize N.one = G, N.still = I
    clear he h w₁ w₂ w₃
    (repeat' split) <;> omega

omit hd in
/-- One level across `x + y`, in the same layer: an `X` on a data qubit before both or after both of its checks, or on a check `X` that spreads to such an `X`. -/
private theorem priceOf_100 (he : ((l, p, b), (l + 1, p, b)) ∈ steps d r) (here' : Here d r (l + 1, p, b)) :
    totalOf N d r 0 r (index d r ((l, p, b), (l + 1, p, b))) ≤ N.aslant (l = 0) (l + 1 = d) := by
  unfold Here at here here'
  simp only at here here'
  have h : Data d (2 * l + 1, 4 * p - 2 * l - 1) := by unfold Data; omega
  refine Nat.le_trans (totalOf_le he ((if b - p < r then [(b - p, 0, (2 * l + 1, 4 * p - 2 * l - 1)), (b - p, 1, (2 * l + 1, 4 * p - 2 * l - 1))] ++
      (if l + 2 ≤ 2 * p then [(b - p, 1, (2 * l, 4 * p - 2 * l - 2))] else []) else []) ++
    if p < b then [(b - p - 1, 3, (2 * l + 1, 4 * p - 2 * l - 1)), (b - p - 1, 4, (2 * l + 1, 4 * p - 2 * l - 1))] ++
      (if 2 * p + 1 ≤ l + d then [(b - p - 1, 3, (2 * l + 2, 4 * p - 2 * l))] else []) else []) fun t s ⟨x, y⟩ ht hs h => ?_) ?_
  · rcases ends_inv hs h with ⟨h, m, h'⟩ | ⟨h, m, h'⟩ | ⟨h, h'⟩ | ⟨h, h'⟩ <;> simp only [Data, CheckZ, CheckX] at h <;>
      simp only [seen, Prod.mk.injEq] at h'
    · omega
    · obtain ⟨rfl, rfl⟩ : x = 2 * l + 1 ∧ y = 4 * p - 2 * l - 1 := ⟨by omega, by omega⟩
      rcases h' with ⟨hs, h'⟩ | ⟨-, h'⟩ | ⟨hs, h'⟩
      · obtain rfl : t = b - p := by omega
        rw [if_pos ht]
        exact List.mem_append_left _ (List.mem_append_left _ (by rcases hs with rfl | rfl <;> simp))
      · omega
      · obtain rfl : t = b - p - 1 := by omega
        refine List.mem_append_right _ ?_
        rw [if_pos (by omega)]
        exact List.mem_append_left _ (by rcases hs with rfl | rfl <;> simp)
    · omega
    · rcases h' with ⟨rfl, h'⟩ | ⟨-, h'⟩ | ⟨rfl, h'⟩
      · obtain ⟨rfl, rfl, rfl⟩ : x = 2 * l ∧ y = 4 * p - 2 * l - 2 ∧ t = b - p := ⟨by omega, by omega, by omega⟩
        rw [if_pos ht, if_pos (show l + 2 ≤ 2 * p by omega)]
        exact List.mem_append_left _ (List.mem_append_right _ (List.mem_singleton_self _))
      · omega
      · obtain ⟨rfl, rfl, rfl⟩ : x = 2 * l + 2 ∧ y = 4 * p - 2 * l ∧ t = b - p - 1 := ⟨by omega, by omega, by omega⟩
        refine List.mem_append_right _ ?_
        rw [if_pos (show p < b by omega), if_pos (show 2 * p + 1 ≤ l + d by omega)]
        exact List.mem_append_right _ (List.mem_singleton_self _)
  · obtain ⟨w₀, w₁, -, -, -⟩ := weightsOf_B (N := N) (r := r) (t := b - p) h (by omega)
    obtain ⟨-, -, -, w₃, w₄⟩ := weightsOf_B (N := N) (r := r) (t := b - p - 1) h (by omega)
    simp only [show 3 ≤ 4 * p - 2 * l - 1 ↔ l + 2 ≤ 2 * p by omega, show 2 * l + 1 + 3 ≤ 2 * d ↔ ¬ l + 1 = d by omega,
      show 3 ≤ 2 * l + 1 ↔ ¬ l = 0 by omega, show 4 * p - 2 * l - 1 + 3 ≤ 2 * d ↔ 2 * p + 1 ≤ l + d by omega] at w₀ w₁ w₃ w₄
    have big : 3 * N.one ≤ N.spread ∧ N.still ≤ N.spread := ⟨Nat.le_max_left _ _, Nat.le_max_right _ _⟩
    have now : (List.map (fun x => weightOf N d r x.1 x.2.1 x.2.2) (if b - p < r then [(b - p, 0, (2 * l + 1, 4 * p - 2 * l - 1)), (b - p, 1, (2 * l + 1, 4 * p - 2 * l - 1))] ++
        (if l + 2 ≤ 2 * p then [(b - p, 1, (2 * l, 4 * p - 2 * l - 2))] else []) else [])).sum ≤
          if b - p < r then (if b - p = 0 then N.reset else N.rest) + (N.spread + if l + 1 = d then 0 else N.one) else 0 := by
      split
      · split
        · next side =>
          have x₁ := (weightsOf_X (N := N) (d := d) (r := r) (t := b - p) (x := 2 * l) (y := 4 * p - 2 * l - 2) (by unfold CheckX; omega)).1
          rw [if_pos (by omega)] at x₁
          rw [if_pos side] at w₁
          simp only [List.cons_append, List.nil_append, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, w₀, w₁, x₁]
          clear w₀ w₁ w₃ w₄ x₁ he
          generalize N.one = G, N.still = I, N.rest = W, N.reset = S, N.measure = M, N.spread = Q at *
          by_cases b - p = 0 <;> by_cases l + 1 = d <;> simp only [*, if_true, if_false, not_true, not_false_iff] <;> omega
        · next side =>
          rw [if_neg side] at w₁
          simp only [List.append_nil, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, w₀, w₁]
          clear w₀ w₁ w₃ w₄ he
          generalize N.one = G, N.still = I, N.rest = W, N.reset = S, N.measure = M, N.spread = Q at *
          by_cases b - p = 0 <;> by_cases l + 1 = d <;> simp only [*, if_true, if_false, not_true, not_false_iff] <;> omega
      · exact Nat.le_refl _
    have old : (List.map (fun x => weightOf N d r x.1 x.2.1 x.2.2) (if p < b then [(b - p - 1, 3, (2 * l + 1, 4 * p - 2 * l - 1)), (b - p - 1, 4, (2 * l + 1, 4 * p - 2 * l - 1))] ++
        (if 2 * p + 1 ≤ l + d then [(b - p - 1, 3, (2 * l + 2, 4 * p - 2 * l))] else []) else [])).sum ≤
          if p < b then (N.spread + if l = 0 then N.still else N.one) + (if b - p - 1 + 1 = r then N.measure else 0) else 0 := by
      split
      · split
        · next side =>
          have x₃ := (weightsOf_X (N := N) (d := d) (r := r) (t := b - p - 1) (x := 2 * l + 2) (y := 4 * p - 2 * l) (by unfold CheckX; omega)).2.2
          rw [if_pos (by omega)] at x₃
          rw [if_pos side] at w₄
          simp only [List.cons_append, List.nil_append, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, w₃, w₄, x₃]
          clear w₀ w₁ w₃ w₄ x₃ he now
          generalize N.one = G, N.still = I, N.rest = W, N.reset = S, N.measure = M, N.spread = Q at *
          by_cases l = 0 <;> by_cases b - p - 1 + 1 = r <;> simp only [*, if_true, if_false, not_true, not_false_iff] <;> omega
        · next side =>
          rw [if_neg side] at w₄
          simp only [List.append_nil, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, w₃, w₄]
          clear w₀ w₁ w₃ w₄ he now
          generalize N.one = G, N.still = I, N.rest = W, N.reset = S, N.measure = M, N.spread = Q at *
          by_cases l = 0 <;> by_cases b - p - 1 + 1 = r <;> simp only [*, if_true, if_false, not_true, not_false_iff] <;> omega
      · exact Nat.le_refl _
    rw [List.map_append, List.sum_append]
    refine Nat.le_trans (Nat.add_le_add now old) ?_
    clear w₀ w₁ w₃ w₄ he now old big
    simp only [Rates.aslant]
    generalize N.one = G, N.still = I, N.rest = W, N.reset = S, N.measure = M, N.spread = Q at *
    generalize (Q + if l + 1 = d then 0 else G) = x, (Q + if l = 0 then I else G) = y
    by_cases b - p < r <;> by_cases p < b <;> by_cases b - p = 0 <;> by_cases b - p - 1 + 1 = r <;> simp only [*, if_true, if_false] <;> (repeat split) <;> omega

omit hd in
/-- One level across `x + y`, between the two checks of a data qubit. -/
private theorem priceOf_101 (he : ((l, p, b), (l + 1, p, b + 1)) ∈ steps d r) (here' : Here d r (l + 1, p, b + 1)) :
    totalOf N d r 0 r (index d r ((l, p, b), (l + 1, p, b + 1))) ≤ N.forth (l = 0) (l + 1 = d) := by
  unfold Here at here here'
  simp only at here here'
  have h : Data d (2 * l + 1, 4 * p - 2 * l - 1) := by unfold Data; omega
  refine Nat.le_trans (totalOf_le he [(b - p, 2, (2 * l + 1, 4 * p - 2 * l - 1))] fun t s ⟨x, y⟩ ht hs h => ?_) ?_
  · rcases ends_inv hs h with ⟨h, m, h'⟩ | ⟨h, m, h'⟩ | ⟨h, h'⟩ | ⟨h, h'⟩ <;> simp only [Data, CheckZ, CheckX] at h <;>
      simp only [seen, Prod.mk.injEq] at h' <;>
      (have k : x = 2 * l + 1 ∧ y = 4 * p - 2 * l - 1 ∧ t = b - p ∧ (s = 2) := ⟨by omega, by omega, by omega, by omega⟩
       obtain ⟨rfl, rfl, rfl, rfl⟩ := k <;> simp)
  · obtain ⟨-, -, w₂, -, -⟩ := weightsOf_B (N := N) (r := r) (t := b - p) h (by omega)
    simp only [show 3 ≤ 2 * l + 1 ↔ ¬ l = 0 by omega, show 2 * l + 1 + 3 ≤ 2 * d ↔ ¬ l + 1 = d by omega] at w₂
    simp only [Rates.forth, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero, w₂, ite_not]
    omega

omit hd in
/-- A check in two layers. -/
private theorem priceOf_001 (he : ((l, p, b), (l, p, b + 1)) ∈ steps d r) (here' : Here d r (l, p, b + 1) ∧ 1 ≤ l) :
    totalOf N d r 0 r (index d r ((l, p, b), (l, p, b + 1))) ≤ N.twice (2 * p = l ∨ 2 * p = l + d) := by
  unfold Here at here here'
  simp only at here here'
  have h : CheckZ d (2 * l, 4 * p - 2 * l) := by unfold CheckZ; omega
  refine Nat.le_trans (totalOf_le he [(b - p, 0, (2 * l, 4 * p - 2 * l)), (b - p, 1, (2 * l, 4 * p - 2 * l)),
    (b - p, 2, (2 * l, 4 * p - 2 * l)), (b - p, 3, (2 * l, 4 * p - 2 * l)), (b - p, 4, (2 * l, 4 * p - 2 * l))] fun t s ⟨x, y⟩ ht hs h => ?_) ?_
  · rcases ends_inv hs h with ⟨h, m, h'⟩ | ⟨h, m, h'⟩ | ⟨h, h'⟩ | ⟨h, h'⟩ <;> simp only [Data, CheckZ, CheckX] at h <;>
      simp only [seen, Prod.mk.injEq] at h' <;>
      (have k : x = 2 * l ∧ y = 4 * p - 2 * l ∧ t = b - p ∧ (s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3 ∨ s = 4) := ⟨by omega, by omega, by omega, by omega⟩
       obtain ⟨rfl, rfl, rfl, rfl | rfl | rfl | rfl | rfl⟩ := k <;> simp)
  · obtain ⟨w₀, w₁, w₂, w₃, w₄⟩ := weightsOf_Z (N := N) (r := r) (t := b - p) h
    simp only [show 4 * p - 2 * l + 1 ≤ 2 * d ↔ ¬ 2 * p = l + d by omega, show 1 ≤ 4 * p - 2 * l ↔ ¬ 2 * p = l by omega] at w₁ w₂ w₃ w₄
    simp only [Rates.twice, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero, w₀, w₁, w₂, w₃, w₄]
    simp only [ite_not]
    generalize N.one = G, N.still = I, N.reset = S, N.measure = M
    clear he h w₀ w₁ w₂ w₃ w₄
    (repeat' split) <;> omega

omit hd in
/-- Two checks on one level: an `X` on a check `X` in the middle of a round. -/
private theorem priceOf_010 (he : ((l, p, b), (l, p + 1, b)) ∈ steps d r) (here' : Here d r (l, p + 1, b) ∧ 1 ≤ l) :
    totalOf N d r 0 r (index d r ((l, p, b), (l, p + 1, b))) ≤ 2 * N.one := by
  unfold Here at here here'
  simp only at here here'
  have h : CheckX d (2 * l, 4 * p - 2 * l + 2) := by unfold CheckX; omega
  refine Nat.le_trans (totalOf_le he [(b - p - 1, 2, (2 * l, 4 * p - 2 * l + 2))] fun t s ⟨x, y⟩ ht hs h => ?_) ?_
  · rcases ends_inv hs h with ⟨h, m, h'⟩ | ⟨h, m, h'⟩ | ⟨h, h'⟩ | ⟨h, h'⟩ <;> simp only [Data, CheckZ, CheckX] at h <;>
      simp only [seen, Prod.mk.injEq] at h' <;>
      (have k : x = 2 * l ∧ y = 4 * p - 2 * l + 2 ∧ t = b - p - 1 ∧ (s = 2) := ⟨by omega, by omega, by omega, by omega⟩
       obtain ⟨rfl, rfl, rfl, rfl⟩ := k <;> simp)
  · obtain ⟨-, w₂, -⟩ := weightsOf_X (N := N) (r := r) (t := b - p - 1) h
    rw [if_pos (by omega), if_pos (by omega)] at w₂
    simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero, w₂]
    omega

end

/-- **The errors of each step are as likely as its price says.** -/
theorem totalOf_le_price (odd : d % 2 = 1) (hd : 2 ≤ d) {e : Point × Point} (he : e ∈ steps d r) : totalOf N d r 0 r (index d r e) ≤ N.price d e := by
  obtain ⟨⟨l, p, b⟩, Q⟩ := e
  obtain ⟨δ, hδ, h, here, here', low, side⟩ := (mem_steps odd).1 he
  have h : Q = shift (l, p, b) δ := h
  subst h
  have up (n : Nat) : ¬ n = n + 1 := Nat.ne_of_lt (Nat.lt_succ_self n)
  simp only [kinds, List.mem_cons, List.not_mem_nil, or_false] at hδ
  rcases hδ with rfl | rfl | rfl | rfl | rfl | rfl
  · exact Nat.le_trans (priceOf_100 odd here low he here') (Nat.le_of_eq (by simp only [Rates.price, shift, Nat.add_zero, up, if_true, if_false]; congr))
  · exact Nat.le_trans (priceOf_111 odd here low he here') (Nat.le_of_eq (by simp only [Rates.price, shift, up, if_false]; congr))
  · exact Nat.le_trans (priceOf_110 odd hd here low he here') (Nat.le_of_eq (by simp only [Rates.price, shift, Nat.add_zero, up, if_true, if_false]; congr))
  · exact Nat.le_trans (priceOf_101 odd here low he here') (Nat.le_of_eq (by simp only [Rates.price, shift, Nat.add_zero, up, if_true, if_false]; congr))
  · exact Nat.le_trans (priceOf_001 odd here low he ⟨here', side.resolve_left nofun⟩) (Nat.le_of_eq (by simp only [Rates.price, shift, Nat.add_zero, if_true]))
  · exact Nat.le_trans (priceOf_010 odd here low he ⟨here', side.resolve_left nofun⟩) (Nat.le_of_eq (by simp only [Rates.price, shift, Nat.add_zero, up, if_true, if_false]))

/-- SD6 has the prices that `memory` has. -/
theorem sd6_price (a b d : Nat) (e : Point × Point) (one : ¬ (e.1.1 = 0 ∧ e.2.1 = d)) : (Rates.sd6.times a b).price d e = fifteenths d e * a := by
  simp only [Rates.price, Rates.twice, Rates.aslant, Rates.along, Rates.back, Rates.forth, Rates.spread, Rates.one, Rates.still, Rates.rest, Rates.times, Rates.sd6, fifteenths,
    List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]
  (repeat' split) <;> omega

end Memory
end LerProof
