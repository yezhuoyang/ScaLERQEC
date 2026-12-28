import LerProof.Merge
import LerProof.Rules
/-!
# One symptom as several independent marks

The walks of the lower end for every decoder tell the marks of one symptom apart, for example by the level of the gap that they fill.  A
symptom of a circuit can be seen as the parity of several independent marks that all flip the same detectors: `Ex_merged` has the
probabilities, `pick_gather` the detectors, and `merged_le` says that the symptom is not more likely than its marks together.  So shares
for the marks are shares for the circuit (`Sweep.gives_split`).
-/
namespace LerProof
open DecoderProof

/-- The probabilities of the symptoms `0 ... m - 1` if each mark `(r, j)` of the list flips the symptom `j` with the probability `r`. -/
def merged (m : Nat) : List (Rat × Nat) → List Rat
  | [] => List.replicate m 0
  | a :: l => (merged m l).set a.2 ((merged m l).getD a.2 0 * (1 - a.1) + (1 - (merged m l).getD a.2 0) * a.1)

/-- The symptoms that the marks of a pattern flip together. -/
def gather : List (Rat × Nat) → Choice → Choice
  | [], _ => quiet
  | a :: l, y => toggle (gather l fun i => y (i + 1)) (if y 0 then some a.2 else none)

theorem merged_length (m : Nat) (l : List (Rat × Nat)) : (merged m l).length = m := by
  induction l with
  | nil => exact List.length_replicate
  | cons a l ih => rw [merged, List.length_set, ih]

private theorem getD_set_self {l : List Rat} {j : Nat} (h : j < l.length) (x : Rat) : (l.set j x).getD j 0 = x := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_set_self h]; rfl

private theorem set_getD_self {l : List Rat} {j : Nat} (h : j < l.length) : l.set j (l.getD j 0) = l := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h]; exact List.set_getElem_self h

/-- **The symptoms are independent, too.** -/
theorem Ex_merged {m : Nat} {l : List (Rat × Nat)} (inside : ∀ a ∈ l, a.2 < m) (F : Choice → Rat) :
    Ex (merged m l) F = Ex (l.map (·.1)) fun y => F (gather l y) := by
  induction l generalizing F with
  | nil => exact Ex_none (fun i => by rw [merged, List.getD_eq_getElem?_getD, List.getElem?_replicate]; split <;> rfl) F
  | cons a l ih =>
    obtain ⟨r, j⟩ := a
    have hj : j < (merged m l).length := by rw [merged_length]; exact inside _ List.mem_cons_self
    rw [merged, Ex_split (j := j) (p' := (merged m l).getD j 0) (r := r) (getD_set_self hj _)
      (Or.inl (by rw [List.length_set]; exact hj)) F, List.set_set, set_getD_self hj, ih (fun a ha => inside a (List.mem_cons_of_mem _ ha)),
      Ex_add, Ex_mul, Ex_mul]
    rfl

private theorem toggle_picked (z : Choice) (j : Nat) : toggle z (some j) = fun i => z i ^^ picked [j] i := by
  funext i
  by_cases e : i = j
  · subst e; simp [toggle, put, picked]
  · simp [toggle, put, picked, e]

/-- The marks flip what their symptoms flip. -/
theorem pick_gather (ds : List Nat) (l : List (Rat × Nat)) (y : Choice) : pick ds (gather l y) = pick (l.map fun a => ds.getD a.2 0) y := by
  induction l generalizing y with
  | nil => exact pick_quiet ds
  | cons a l ih =>
    rw [gather, List.map_cons, pick, ← ih]
    cases y 0 with
    | true =>
      rw [if_pos rfl, if_pos rfl, toggle_picked, pick_xor, pick_picked ds (by simp), Nat.xor_comm]
      show (ds.getD a.2 0 ^^^ 0) ^^^ _ = _
      rw [Nat.xor_zero]
    | false =>
      rw [if_neg (by decide), if_neg (by decide), Nat.zero_xor]; rfl

/-- The sum of the probabilities of the marks of a symptom. -/
def amountOf (l : List (Rat × Nat)) (i : Nat) : Rat := rsum l fun a => if a.2 = i then a.1 else 0

/-- A symptom is not more likely than its marks together. -/
theorem merged_le {m : Nat} {l : List (Rat × Nat)} (unit : ∀ a ∈ l, 0 ≤ a.1 ∧ a.1 ≤ 1) (i : Nat) :
    0 ≤ (merged m l).getD i 0 ∧ (merged m l).getD i 0 ≤ 1 ∧ (merged m l).getD i 0 ≤ amountOf l i := by
  induction l with
  | nil =>
    have : (merged m []).getD i 0 = 0 := by rw [merged, List.getD_eq_getElem?_getD, List.getElem?_replicate]; split <;> rfl
    rw [this]; exact ⟨Rat.le_refl, by decide, Rat.le_refl⟩
  | cons a l ih =>
    obtain ⟨p0, p1, le⟩ := ih fun a ha => unit a (List.mem_cons_of_mem _ ha)
    obtain ⟨r0, r1⟩ := unit a List.mem_cons_self
    rw [amountOf, rsum_cons, ← amountOf, merged]
    by_cases e : a.2 = i
    · rw [e, if_pos rfl]
      by_cases h : i < (merged m l).length
      · rw [getD_set_self h]
        generalize (merged m l).getD i 0 = p at *
        have x := Rat.mul_nonneg p0 (show 0 ≤ 1 - a.1 by grind)
        have y := Rat.mul_nonneg (show 0 ≤ 1 - p by grind) r0
        have z := Rat.mul_nonneg (show 0 ≤ 1 - p by grind) (show 0 ≤ 1 - a.1 by grind)
        have w := Rat.mul_nonneg p0 r0
        exact ⟨by grind, by grind, by grind⟩
      · rw [List.set_eq_of_length_le (Nat.le_of_not_lt h)]
        exact ⟨p0, p1, by grind⟩
    · rw [if_neg e, List.getD_eq_getElem?_getD, List.getElem?_set_ne e, ← List.getD_eq_getElem?_getD, Rat.zero_add]
      exact ⟨p0, p1, le⟩

namespace Sweep
variable {W : Sweep}

/-- **Shares for a circuit from independent marks**, where a symptom can have several marks `(r, j)`, with `r` for the probability and `j`
for the number of the symptom. -/
theorem gives_split {C : Circuit} {G : Graph} {A m n X Z : Nat} {accs : List Nat} (h₁ : W.Read C) (h₂ : W.Rows A m 0 G)
    (h₃ : W.accountsOk A m C.den n accs = true) (h₄ : W.Stretches C.den C.ops X Z accs n) (single : C.ops.all Op.single = true)
    {l : List (Rat × Nat)} (unit : ∀ a ∈ l, 0 ≤ a.1 ∧ a.1 ≤ 1) (inside : ∀ a ∈ l, a.2 < G.length) (half : ∀ i, priceOf G C.den i ≤ 1 / 2)
    (le : ∀ i, amountOf l i ≤ priceOf G C.den i * (1 - priceOf G C.den i)) {q : Rat} {dets obs : List Nat}
    (hd : (l.map fun a => (G.map (·.dets)).getD a.2 0) = dets) (ho : (l.map fun a => (G.map (·.obs)).getD a.2 0) = obs)
    (gives : Gives (Ex (l.map (·.1))) (fun y z => Twinned (shown dets obs y) (shown dets obs z)) q) : Gives (C.sees id) Twinned q := by
  subst hd ho
  refine gives_flips h₁ h₂ h₃ h₄ single (ps := merged G.length l) (fun i => (merged_le unit i).1) half
    (fun i => Rat.le_trans (merged_le unit i).2.2 (le i)) (gives.map (LerProof.gather l) (Ex_merged inside) fun y z t => ?_)
  rw [shown, shown, pick_gather, pick_gather, pick_gather, pick_gather]
  exact t

end Sweep
end LerProof
