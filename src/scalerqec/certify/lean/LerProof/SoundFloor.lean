import LerProof.SoundHalves
import LerProof.SoundLaw
/-!
# The floor as a number

`Graph.Classes.floor` is a lower bound on the logical error rate of every decoder, for independent symptoms that have the
same probability in all windows.  This file has the remaining tests for the kernel: the symptoms in the windows have the same
numerator (`uniformOk`), the windows have the same size (`sizesOk`), and a fraction is at most the bound (`floorOk`).
`Checked.floor` puts everything together for a circuit.
-/
namespace LerProof
open DecoderProof
open scoped LerProof

namespace Halves

/-- The symptoms of `S` with a window below `T` have the numerator `a`. -/
noncomputable def uniformOk (win : Nat → Nat) (T a : Nat) (S : Graph) : Nat → Bool :=
  List.rec (fun _ => true)
    (fun g _ rest i => if! (Nat.blt (win i) T) then (if! (Nat.beq g.w a) then rest (Nat.succ i) else false)
      else rest (Nat.succ i)) S

/-- Each of the windows `0 … T - 1` has `n` of the symptoms below `m`. -/
def sizesOk (win : Nat → Nat) (m T n : Nat) : Bool := (List.range T).all fun t => Nat.beq (window win m t).length n

/-- **The test of the floor**: `x / y` is at most the bound of `Graph.Classes.floor` for the probability `a / den`, patterns
of `h` symptoms, windows of `n` symptoms, and the numbers `e = every` and `t = count`. -/
noncomputable def floorOk (a den h n T e t x y : Nat) : Bool :=
  let A := Nat.mul (Nat.pow a h) (Nat.pow (Nat.sub den a) (Nat.sub n h))
  let B := Nat.pow den n
  Nat.blt 0 h && Nat.ble h n && Nat.ble a den && Nat.blt 0 den && Nat.blt 0 y &&
    (if! (Nat.ble T 1) then Nat.ble (Nat.mul x B) (Nat.mul y (Nat.mul A e))
      else Nat.ble (Nat.add (Nat.mul 2 (Nat.mul x (Nat.mul B B))) (Nat.mul y (Nat.mul (Nat.mul A t) (Nat.mul A t))))
        (Nat.mul 2 (Nat.mul y (Nat.mul (Nat.mul A e) B))))

private theorem and_true {a b : Bool} (h : (if! a then b else false) = true) : a = true ∧ b = true := by
  cases a
  · cases h
  · exact ⟨rfl, h⟩

private theorem uniform_sound {win : Nat → Nat} {T a : Nat} {S : Graph} {lo : Nat} (h : uniformOk win T a S lo = true) :
    ∀ i (hi : i < S.length), win (lo + i) < T → S[i].w = a := by
  induction S generalizing lo with
  | nil => intro i hi; exact absurd hi (Nat.not_lt_zero i)
  | cons g S ih =>
    have step : uniformOk win T a (g :: S) lo = if! (Nat.blt (win lo) T) then
        (if! (Nat.beq g.w a) then uniformOk win T a S (lo + 1) else false) else uniformOk win T a S (lo + 1) := rfl
    rw [step] at h
    intro i hi inside
    cases i with
    | zero =>
      have here : Nat.blt (win lo) T = true := by rw [Nat.blt_eq]; exact inside
      rw [here] at h
      exact Nat.eq_of_beq_eq_true (and_true h).1
    | succ i =>
      have rest : uniformOk win T a S (lo + 1) = true := by
        cases e : Nat.blt (win lo) T
        · rw [e] at h; exact h
        · rw [e] at h; exact (and_true h).2
      have := ih rest i (by simpa using hi) (by rw [show lo + 1 + i = lo + (i + 1) by omega]; exact inside)
      simpa using this

/-- The symptoms in the windows have the probability `a / den`. -/
theorem price_of_uniform {win : Nat → Nat} {T a : Nat} {S : Graph} (h : uniformOk win T a S 0 = true) (den : Nat) {i : Nat}
    (hi : i < S.length) (inside : win i < T) : priceOf S den i = (a : Rat) / den := by
  have := uniform_sound h i hi (by rwa [Nat.zero_add])
  rw [priceOf, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem hi, Option.map_some,
    Option.getD_some, this]

theorem sizes_sound {win : Nat → Nat} {m T n : Nat} (h : sizesOk win m T n = true) :
    ∀ t < T, (window win m t).length = n :=
  fun t ht => Nat.eq_of_beq_eq_true (List.all_eq_true.1 h t (List.mem_range.2 ht))

private theorem ratio_pow (a b k : Nat) : ((a : Rat) / b) ^ k = (a : Rat) ^ k / (b : Rat) ^ k := by
  induction k with
  | zero => simp only [Rat.pow_zero]; grind
  | succ k ih => simp only [Rat.pow_succ, Rat.div_def, Rat.inv_mul_rev]; grind

/-- The probability of one pattern in its window, as a fraction. -/
private theorem weight_ratio {a den h n : Nat} (pos : 0 < den) (le : a ≤ den) (hn : h ≤ n) :
    ((a : Rat) / den) ^ h * (1 - (a : Rat) / den) ^ (n - h)
      = ((a ^ h * (den - a) ^ (n - h) : Nat) : Rat) / ((den ^ n : Nat) : Rat) := by
  have d0 : (den : Rat) ≠ 0 := Rat.ne_of_gt (Rat.natCast_pos.2 pos)
  have sub : 1 - (a : Rat) / den = ((den - a : Nat) : Rat) / den := by
    have : ((den - a : Nat) : Rat) + a = den := by rw [← Rat.natCast_add, Nat.sub_add_cancel le]
    grind
  have pw (k : Nat) : (den : Rat) ^ k ≠ 0 := Rat.ne_of_gt (Rat.pow_pos (Rat.natCast_pos.2 pos))
  have split : (den : Rat) ^ n = (den : Rat) ^ h * (den : Rat) ^ (n - h) := by
    rw [← Rat.natCast_pow, ← Rat.natCast_pow, ← Rat.natCast_pow, ← Rat.natCast_mul, ← Nat.pow_add, Nat.add_sub_cancel' hn]
  have p₁ := pw h
  have p₂ := pw (n - h)
  rw [sub, ratio_pow, ratio_pow]
  simp only [Rat.natCast_mul, Rat.natCast_pow]
  rw [split]
  generalize (den : Rat) ^ h = B₁ at *
  generalize (den : Rat) ^ (n - h) = B₂ at *
  grind

/-- If the test succeeds, the fraction is at most the bound. -/
theorem floorOk_sound {a den h n T e t x y : Nat} (ok : floorOk a den h n T e t x y = true) :
    0 < h ∧ (0 : Rat) ≤ (a : Rat) / den ∧ (a : Rat) / den ≤ 1 ∧
      (x : Rat) / y ≤ ((a : Rat) / den) ^ h * (1 - (a : Rat) / den) ^ (n - h) * (e : Nat)
        - (if T ≤ 1 then 0 else (((a : Rat) / den) ^ h * (1 - (a : Rat) / den) ^ (n - h) * (t : Nat)) ^ 2 / 2) := by
  simp only [floorOk, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq] at ok
  obtain ⟨⟨⟨⟨⟨pos, hn⟩, le⟩, dpos⟩, ypos⟩, ok⟩ := ok
  have d0 : (0 : Rat) < den := Rat.natCast_pos.2 dpos
  have y0 : (0 : Rat) < y := Rat.natCast_pos.2 ypos
  have B0 : (0 : Rat) < ((den ^ n : Nat) : Rat) := Rat.natCast_pos.2 (Nat.pow_pos dpos)
  have a0 : (0 : Rat) ≤ a := Rat.natCast_nonneg
  have p0 : (0 : Rat) ≤ (a : Rat) / den := by rw [Rat.div_def]; exact Rat.mul_nonneg a0 (Rat.le_of_lt (Rat.inv_pos.2 d0))
  have p1 : (a : Rat) / den ≤ 1 := by
    have := Rat.natCast_le_natCast.2 le
    refine Rat.le_of_mul_le_mul_right (c := den) ?_ d0
    have : (a : Rat) / den * den = a := by grind
    grind
  refine ⟨pos, p0, p1, ?_⟩
  rw [weight_ratio dpos le hn]
  have ok : (if! (Nat.ble T 1) then Nat.ble (x * den ^ n) (y * (a ^ h * (den - a) ^ (n - h) * e))
      else Nat.ble (2 * (x * (den ^ n * den ^ n)) + y * (a ^ h * (den - a) ^ (n - h) * t * (a ^ h *
          (den - a) ^ (n - h) * t)))
        (2 * (y * (a ^ h * (den - a) ^ (n - h) * e * den ^ n)))) = true := ok
  generalize a ^ h * (den - a) ^ (n - h) = A at *
  generalize den ^ n = B at *
  by_cases hT : T ≤ 1
  · rw [Nat.ble_eq_true_of_le hT] at ok
    have ok := Rat.natCast_le_natCast.2 (Nat.le_of_ble_eq_true ok)
    simp only [Rat.natCast_mul] at ok
    rw [if_pos hT]
    refine Rat.le_of_mul_le_mul_right (c := y * B) ?_ (Rat.mul_pos y0 B0)
    have : (x : Rat) / y * (y * B) = x * B := by grind
    have : ((A : Rat) / B * e - 0) * (y * B) = y * (A * e) := by grind
    grind
  · have no : Nat.ble T 1 = false := Bool.eq_false_iff.2 fun t => hT (Nat.le_of_ble_eq_true t)
    rw [no] at ok
    have ok := Rat.natCast_le_natCast.2 (Nat.le_of_ble_eq_true ok)
    simp only [Rat.natCast_mul, Rat.natCast_add] at ok
    rw [if_neg hT]
    refine Rat.le_of_mul_le_mul_right (c := 2 * (y * (B * B))) ?_ (Rat.mul_pos (by decide) (Rat.mul_pos y0
        (Rat.mul_pos B0 B0)))
    have : (x : Rat) / y * (2 * (y * (B * B))) = 2 * (x * (B * B)) := by grind
    have : ((A : Rat) / B * e - ((A : Rat) / B * t) ^ 2 / 2) * (2 * (y * (B * B)))
        = 2 * (y * (A * e * B)) - y * (A * t * (A * t)) := by grind
    have two : ((2 : Nat) : Rat) = 2 := rfl
    grind

/-- **The floor for a circuit.**  The symptoms of the circuit `C` are independent, they are the edges of the graph `G`, and
those in the windows have the probability `a / den`.  The kernel has checked a list of classes of patterns.  Then every
decoder fails at least with the probability `x / y`. -/
theorem Checked.floor {C : Circuit} {dets obs : List Nat} {S G : Graph} {win : Nat → Nat}
    {den a h T lo hi m n e c p t x y : Nat} {𝓐 : List (List (List (List Nat)))}
    (law : Independent C dets obs (priceOf S den)) (symptoms : dets = S.map (·.dets))
    (same : dets = G.map (·.dets) ∧ obs = G.map (·.obs)) (checked : Checked G h win T lo hi 𝓐 e c p t)
    (uniform : uniformOk win T a S 0 = true) (length : G.length = m) (sizes : sizesOk win m T n = true)
    (ok : floorOk a den h n T e t x y = true) (D : Nat → Nat) : (x : Rat) / y ≤ C.ler D := by
  obtain ⟨E, product, eq⟩ := law.ler_eq
  obtain ⟨pos, p0, p1, le⟩ := floorOk_sound ok
  have len : S.length = G.length := by
    have := congrArg List.length (symptoms.symm.trans same.1)
    simpa using this
  have := checked.classes.floor pos product p0 p1
    (fun i hi inside => price_of_uniform uniform den (len ▸ hi) inside) (length ▸ sizes_sound sizes) D
  have e : (fun y => ind (D (pick dets y) ≠ pick obs y)) = fun y => ind (D (G.syndrome y) ≠ G.observables y) :=
    funext fun y => by rw [Graph.syndrome_eq, Graph.observables_eq, same.1, same.2]
  rw [eq D, e]
  rw [checked.every_eq, checked.count_eq] at this
  exact Rat.le_trans le this

end Halves
end LerProof
