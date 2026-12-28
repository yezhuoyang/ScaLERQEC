import LerProof.SoundLaw
/-!
# Several faults that flip the same mark

In a circuit whose noisy operations have one fault each, many operations flip the same mark.  The mark is there if an odd
number of these faults have occurred, so the marks are independent, but their probabilities are not the sums of those of the
faults.  A lower end only needs marks that are independent and not more likely than in the circuit: what is left of the
noise can be told to the decoder, and it does not help (`flipped_low`).

If `S` is the sum of the probabilities of the faults that flip a mark, any probability up to `S (1 - S)` will do.
`Sweep.floor_flips` says this for a circuit.
-/
namespace LerProof
open DecoderProof

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

private theorem getD_set {α : Type} (d : α) (l : List α) (j i : Nat) (x : α) :
    (l.set j x).getD i d = if i = j ∧ j < l.length then x else l.getD i d := by
  induction l generalizing j i with
  | nil => simp
  | cons a l ih => cases j with
    | zero => cases i <;> simp
    | succ j => cases i with
      | zero => simp
      | succ i => rw [List.set_cons_succ, List.getD_cons_succ, List.getD_cons_succ, ih]; simp

private theorem toggle_cons_zero (b : Bool) (y : Choice) : toggle (cons b y) (some 0) = cons (!b) y := by
  rw [toggle, put_cons_zero]; rfl

private theorem toggle_cons_succ (b : Bool) (y : Choice) (j : Nat) : toggle (cons b y) (some (j + 1)) = cons b (toggle y (some j)) := by
  rw [toggle, toggle, cons_put]; rfl

/-- **A flip can be split into two.**  A mark with the probability `p' (1 - r) + (1 - p') r` is a mark with the probability
`p'` that is flipped once more with the probability `r`. -/
theorem Ex_split {ps : List Rat} {j : Nat} {p' r : Rat} (split : ps.getD j 0 = p' * (1 - r) + (1 - p') * r)
    (inside : j < ps.length ∨ r = 0) (F : Choice → Rat) :
    Ex ps F = Ex (ps.set j p') fun y => (1 - r) * F y + r * F (toggle y (some j)) := by
  induction ps generalizing j F with
  | nil =>
    have r0 : r = 0 := inside.resolve_left (by simp)
    simp only [Ex, List.set_nil, r0]; grind
  | cons p ps ih =>
    cases j with
    | zero =>
      have split : p = p' * (1 - r) + (1 - p') * r := split
      simp only [List.set_cons_zero, Ex, Ex_add, Ex_mul, toggle_cons_zero, Bool.not_false, Bool.not_true]
      generalize Ex ps (fun e => F (cons false e)) = a
      generalize Ex ps (fun e => F (cons true e)) = b
      rw [split]; grind
    | succ j =>
      have inside : j < ps.length ∨ r = 0 := inside.imp_left Nat.lt_of_succ_lt_succ
      simp only [List.set_cons_succ, Ex, toggle_cons_succ]
      rw [ih split inside fun e => F (cons false e), ih split inside fun e => F (cons true e)]

theorem Ex_none {ps : List Rat} (none : ∀ i, ps.getD i 0 = 0) (F : Choice → Rat) : Ex ps F = F quiet := by
  induction ps generalizing F with
  | nil => rfl
  | cons p ps ih =>
    have p0 : p = 0 := none 0
    have e : cons false quiet = quiet := funext fun i => by cases i <;> rfl
    rw [Ex, p0, ih (fun i => none (i + 1)), ih (fun i => none (i + 1)), e]; grind

private theorem toggle_comm (y : Choice) (e : Option Nat) (j : Nat) : toggle (toggle y (some j)) e = toggle (toggle y e) (some j) := by
  cases e with
  | none => rfl
  | some i => funext k; simp only [toggle, put]; grind

private theorem toggle_twice (y : Choice) (j : Nat) : toggle (toggle y (some j)) (some j) = y := by
  funext k; simp only [toggle, put]; grind

private theorem toggle_xor (x y : Choice) (j : Nat) :
    toggle (fun i => x i ^^ y i) (some j) = fun i => x i ^^ toggle y (some j) i := by
  funext k
  by_cases e : k = j
  · subst e; simp [toggle, put]
  · simp [toggle, put, e]

/-- A mark can be flipped before the operations or after them. -/
private theorem flipped_toggle (den : Nat) (g : Choice → Rat) (cs : List Channel) (j : Nat) (y : Choice) :
    flipped den (fun y => g (toggle y (some j))) cs y = flipped den g cs (toggle y (some j)) := by
  have one (H : Choice → Rat) (y : Choice) (c : Channel) (rest : Rat) :
      oneEdge den (fun y => H (toggle y (some j))) y c rest = oneEdge den H (toggle y (some j)) c rest := by
    induction c generalizing rest with
    | nil => rfl
    | cons a c ih => rw [oneEdge, oneEdge, ih, toggle_comm]
  induction cs generalizing y with
  | nil => rfl
  | cons c cs ih => rw [flipped, flipped, funext ih, one]

/-- More of a flip lies between less of it and what is seen from the other side. -/
private theorem between {a b r q L : Rat} (rq : r ≤ q) (sum : q + r ≤ 1) (one : L ≤ (1 - r) * a + r * b)
    (two : L ≤ (1 - r) * b + r * a) : L ≤ (1 - q) * a + q * b := by
  rcases Rat.le_total (a := a) (b := b) with h | h
  · have := Rat.mul_nonneg ((Rat.le_iff_sub_nonneg _ _).1 rq) ((Rat.le_iff_sub_nonneg _ _).1 h); grind
  · have := Rat.mul_nonneg ((Rat.le_iff_sub_nonneg _ _).1 sum) ((Rat.le_iff_sub_nonneg _ _).1 h); grind

/-- What is left of a flip with the probability `p` if a smaller one is taken out. -/
private theorem rest_of {p s q : Rat} (p0 : 0 ≤ p) (s0 : 0 ≤ s) (q0 : 0 ≤ q) (half : s + q ≤ 1 / 2) (le : p ≤ (s + q) * (1 - (s + q))) :
    ∃ p' r : Rat, 0 ≤ p' ∧ p' ≤ p ∧ p' ≤ s * (1 - s) ∧ 0 ≤ r ∧ r ≤ q ∧ (p = 0 → r = 0) ∧ p = p' * (1 - r) + (1 - p') * r := by
  by_cases small : p ≤ s * (1 - s)
  · exact ⟨p, 0, p0, Rat.le_refl, small, Rat.le_refl, q0, fun _ => rfl, by grind⟩
  · have big : s * (1 - s) ≤ p := by grind
    have s1 : 0 ≤ 1 - s := by grind
    have t0 : 0 ≤ s * (1 - s) := Rat.mul_nonneg s0 s1
    have sq : 0 ≤ s * s := Rat.mul_nonneg s0 s0
    have d0 : 0 < 1 - 2 * (s * (1 - s)) := by
      have h : (0 : Rat) ≤ 1 / 2 - s := by grind
      have := Rat.mul_nonneg h h
      grind
    have r0 : 0 ≤ (p - s * (1 - s)) / (1 - 2 * (s * (1 - s))) := by
      rw [Rat.div_def]; exact Rat.mul_nonneg (by grind) (Rat.le_of_lt (Rat.inv_pos.2 d0))
    have inv : (1 - 2 * (s * (1 - s))) * (1 - 2 * (s * (1 - s)))⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
    have e : (p - s * (1 - s)) / (1 - 2 * (s * (1 - s))) * (1 - 2 * (s * (1 - s))) = p - s * (1 - s) := by
      rw [Rat.div_def]; grind
    refine ⟨s * (1 - s), _, t0, big, Rat.le_refl, r0, ?_, fun e0 => ?_, by grind⟩
    · refine Rat.le_of_mul_le_mul_right ?_ d0
      rw [e]
      have a := Rat.mul_nonneg q0 q0
      have b := Rat.mul_nonneg q0 sq
      grind
    · have : p - s * (1 - s) = 0 := by grind
      rw [this, Rat.div_def, Rat.zero_mul]

/-- **Independent marks that are less likely are a lower end.**  Each of the operations `cs` flips one mark, or nothing, and
`ps` has for each mark at most `S (1 - S)`, where `S` is the total probability of the faults that flip it.  If `g` has at
least the mean `L` for independent marks with these probabilities, whatever is flipped before, it has at least the mean `L`
after the operations. -/
theorem flipped_low {den : Nat} {cs : List Channel} (one : ∀ c ∈ cs, ∃ j, OneMark c j) {ps : List Rat} (nonneg : ∀ i, 0 ≤ ps.getD i 0)
    (half : ∀ i, (load i cs : Rat) / den ≤ 1 / 2)
    (le : ∀ i, ps.getD i 0 ≤ (load i cs : Rat) / den * (1 - (load i cs : Rat) / den)) {g : Choice → Rat} {L : Rat}
    (low : ∀ x : Choice, L ≤ Ex ps fun y => g fun i => x i ^^ y i) (x : Choice) : L ≤ flipped den g cs x := by
  induction cs generalizing ps g x with
  | nil =>
    have none (i : Nat) : ps.getD i 0 = 0 := by
      have := le i
      rw [load, show ((0 : Nat) : Rat) = 0 from rfl, Rat.div_def, Rat.zero_mul, Rat.zero_mul] at this
      exact Rat.le_antisymm this (nonneg i)
    have := low x
    rw [Ex_none none] at this
    simpa [quiet, flipped] using this
  | cons c cs ih =>
    obtain ⟨j, hj⟩ := one c List.mem_cons_self
    have sum (i : Nat) : (load i (c :: cs) : Rat) / den = (load i cs : Rat) / den + (share i c : Rat) / den := by
      rw [load, Rat.natCast_add, Rat.div_def, Rat.div_def, Rat.div_def]; grind
    have at_ := le j
    have h2 := half j
    rw [sum] at at_ h2
    obtain ⟨p', r, p0, pp, ps', r0, rq, zero, split⟩ := rest_of (nonneg j) (ratio_nonneg _ den) (ratio_nonneg _ den) h2 at_
    have inside : j < ps.length ∨ r = 0 := by
      by_cases h : j < ps.length
      · exact Or.inl h
      · refine Or.inr (zero ?_)
        rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none (Nat.le_of_not_lt h)]; rfl
    have small := ih (fun c hc => one c (List.mem_cons_of_mem _ hc)) (ps := ps.set j p')
      (g := fun y => (1 - r) * g y + r * g (toggle y (some j)))
      (fun i => by
        rw [getD_set]
        split
        · exact p0
        · exact nonneg i)
      (fun i => by have := half i; have := ratio_nonneg (share i c) den; rw [sum] at *; grind)
      (fun i => by
        rw [getD_set]
        split
        · next h => rw [h.1]; exact ps'
        · next h =>
          by_cases e : i = j
          · subst e
            have z : ps.getD i 0 = 0 := by
              rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none (Nat.le_of_not_lt fun l => h ⟨rfl, l⟩)]; rfl
            rw [z]; exact Rat.le_trans p0 ps'
          · have := le i
            rwa [load, share_other hj e, Nat.zero_add] at this)
      (fun x => by
        have := low x
        rw [Ex_split split inside] at this
        simpa only [toggle_xor] using this)
    have both (x : Choice) : L ≤ (1 - r) * flipped den g cs x + r * flipped den g cs (toggle x (some j)) := by
      have := small x
      rwa [flipped_add, flipped_mul, flipped_mul, flipped_toggle] at this
    have other := both (toggle x (some j))
    rw [toggle_twice] at other
    have here := both x
    rw [flipped, oneEdge_one hj]
    have := ratio_nonneg (load j cs) den
    have := between (q := (share j c : Rat) / den) rq (by grind) here other
    grind

namespace Sweep
variable {W : Sweep}

/-- **A floor for a circuit in which each noisy operation has one fault.**  It is enough that every decoder is wrong with at
least the probability `L` for independent symptoms with the probabilities `ps`. -/
theorem floor_flips {C : Circuit} {G : Graph} {A m n X Z : Nat} {accs : List Nat} (h₁ : W.Read C) (h₂ : W.Rows A m 0 G)
    (h₃ : W.accountsOk A m C.den n accs = true) (h₄ : W.Stretches C.den C.ops X Z accs n) (single : C.ops.all Op.single = true)
    {ps : List Rat} (nonneg : ∀ i, 0 ≤ ps.getD i 0) (half : ∀ i, priceOf G C.den i ≤ 1 / 2)
    (le : ∀ i, ps.getD i 0 ≤ priceOf G C.den i * (1 - priceOf G C.den i)) {L : Rat}
    (low : ∀ D : Nat → Nat, L ≤ Ex ps fun y => ind (D (pick (G.map (·.dets)) y) ≠ pick (G.map (·.obs)) y)) (D : Nat → Nat) :
    L ≤ C.ler D := by
  obtain ⟨names, cs, pos, booked, -, -, loads, same⟩ := exact h₁ h₂ h₃ h₄
  have e (i : Nat) : (load i cs : Rat) / C.den = priceOf G C.den i := by rw [loads i]; rfl
  rw [C.ler_expect D, same fun s l => D s ≠ l]
  refine flipped_low (booked_single booked single).2 nonneg (fun i => (e i).symm ▸ half i) (fun i => (e i).symm ▸ le i) (fun x => ?_) quiet
  refine Rat.le_trans (low fun s => D (pick (G.map (·.dets)) x ^^^ s) ^^^ pick (G.map (·.obs)) x) (le_of_same ?_)
  congr 1; funext y; congr 1; apply propext
  rw [pick_xor, pick_xor]
  refine not_congr ⟨fun h => ?_, fun h => ?_⟩
  · rw [← h, Nat.xor_comm (D _), ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
  · rw [h, Nat.xor_comm (pick _ x), Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

end Sweep
end LerProof
