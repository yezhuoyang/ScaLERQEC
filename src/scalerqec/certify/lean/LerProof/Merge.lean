import LerProof.SoundLaw
import LerProof.Twins
/-!
# Several faults that flip the same mark

In a circuit whose noisy operations have one fault each, many operations flip the same mark.  The mark is there if an odd
number of these faults have occurred, so the marks are independent, but their probabilities are not the sums of those of the
faults.  A lower end only needs marks that are independent and not more likely than in the circuit: what is left of the
noise is a pattern that is drawn first (`flipped_mixed`), and it moves twins to twins.

If `S` is the sum of the probabilities of the faults that flip a mark, any probability up to `S (1 - S)` will do.
`Sweep.gives_flips` says this for a circuit.
-/
namespace LerProof
open DecoderProof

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
private theorem between {r q : Rat} (rq : r ≤ q) (sum : q + r ≤ 1) :
    ∃ v : Rat, 0 ≤ v ∧ 0 ≤ 1 - v ∧ v * (1 - r) + (1 - v) * r = 1 - q := by
  by_cases e : 1 - 2 * r = 0
  · exact ⟨1, by decide, by grind, by grind⟩
  · have pos : 0 < 1 - 2 * r := by grind
    have inv := Rat.mul_inv_cancel _ (Rat.ne_of_gt pos)
    have i0 := Rat.le_of_lt (Rat.inv_pos.2 pos)
    have a := Rat.mul_nonneg (show 0 ≤ 1 - q - r by grind) i0
    have b := Rat.mul_nonneg (show 0 ≤ q - r by grind) i0
    exact ⟨(1 - q - r) * (1 - 2 * r)⁻¹, a, by grind, by grind⟩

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

/-- The mean over a list of patterns that are flipped before the marks. -/
private def drawn (ps : List Rat) (μ : List (Rat × Choice)) (g : Choice → Rat) : Rat :=
  rsum μ fun a => a.1 * Ex ps fun y => g fun i => a.2 i ^^ y i

/-- **The operations are independent marks and something more.**  Each of the operations `cs` flips one mark, or nothing, and
`ps` has for each mark at most `S (1 - S)`, where `S` is the total probability of the faults that flip it.  Then the operations do
what a pattern from a list `μ` does together with independent marks of these probabilities. -/
theorem flipped_mixed {den : Nat} {cs : List Channel} (one : ∀ c ∈ cs, ∃ j, OneMark c j) {ps : List Rat} (nonneg : ∀ i, 0 ≤ ps.getD i 0)
    (half : ∀ i, (load i cs : Rat) / den ≤ 1 / 2)
    (le : ∀ i, ps.getD i 0 ≤ (load i cs : Rat) / den * (1 - (load i cs : Rat) / den)) (x : Choice) :
    ∃ μ : List (Rat × Choice), (∀ a ∈ μ, 0 ≤ a.1) ∧ rsum μ (·.1) = 1 ∧
      ∀ g : Choice → Rat, flipped den g cs x = rsum μ fun a => a.1 * Ex ps fun y => g fun i => a.2 i ^^ y i := by
  induction cs generalizing ps x with
  | nil =>
    have none (i : Nat) : ps.getD i 0 = 0 := by
      have := le i
      rw [load, show ((0 : Nat) : Rat) = 0 from rfl, Rat.div_def, Rat.zero_mul, Rat.zero_mul] at this
      exact Rat.le_antisymm this (nonneg i)
    refine ⟨[(1, x)], fun a ha => by rw [List.mem_singleton.1 ha]; exact (by decide : (0 : Rat) ≤ 1), Rat.add_zero _, fun g => ?_⟩
    rw [rsum_cons, rsum_nil, Ex_none none]
    simp [quiet, flipped, Rat.one_mul, Rat.add_zero]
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
    -- the marks with the probabilities `ps` are those of the other operations, flipped once more with the probability `r`
    have both (x : Choice) (μ : List (Rat × Choice)) (law : ∀ g : Choice → Rat, flipped den g cs x = drawn (ps.set j p') μ g)
        (g : Choice → Rat) : drawn ps μ g = (1 - r) * flipped den g cs x + r * flipped den g cs (toggle x (some j)) := by
      have := law fun y => (1 - r) * g y + r * g (toggle y (some j))
      rw [flipped_add, flipped_mul, flipped_mul, flipped_toggle] at this
      rw [this, drawn, drawn]
      refine rsum_congr fun a _ => ?_
      rw [Ex_split split inside]
      simp only [toggle_xor]
    obtain ⟨μ, pos, unit, law⟩ := small x
    obtain ⟨ν, pos', unit', law'⟩ := small (toggle x (some j))
    have here := both x μ law
    have other := both _ ν law'
    rw [toggle_twice] at other
    obtain ⟨v, v0, v1, mean⟩ := between (q := (share j c : Rat) / den) rq (by have := ratio_nonneg (load j cs) den; grind)
    refine ⟨(μ.map fun a => (v * a.1, a.2)) ++ ν.map fun a => ((1 - v) * a.1, a.2), fun a ha => ?_, ?_, fun g => ?_⟩
    · rcases List.mem_append.1 ha with h | h <;> obtain ⟨b, hb, rfl⟩ := List.mem_map.1 h
      · exact Rat.mul_nonneg v0 (pos b hb)
      · exact Rat.mul_nonneg v1 (pos' b hb)
    · rw [rsum_append, rsum_map, rsum_map, rsum_mul, rsum_mul, unit, unit']; grind
    · have here := here g
      have other := other g
      rw [drawn] at here other
      rw [flipped, oneEdge_one hj, rsum_append, rsum_map, rsum_map]
      simp only [Rat.mul_assoc]
      rw [rsum_mul, rsum_mul, here, other]
      generalize flipped den g cs x = a
      generalize flipped den g cs (toggle x (some j)) = b
      have : (share j c : Rat) / den = 1 - (v * (1 - r) + (1 - v) * r) := by rw [mean]; grind
      rw [this]; grind

namespace Sweep
variable {W : Sweep}

/-- **Shares for a circuit in which each noisy operation has one fault.**  Shares for independent symptoms with the probabilities `ps`
are enough. -/
theorem gives_flips {C : Circuit} {G : Graph} {A m n X Z : Nat} {accs : List Nat} (h₁ : W.Read C) (h₂ : W.Rows A m 0 G)
    (h₃ : W.accountsOk A m C.den n accs = true) (h₄ : W.Stretches C.den C.ops X Z accs n) (single : C.ops.all Op.single = true)
    {ps : List Rat} (nonneg : ∀ i, 0 ≤ ps.getD i 0) (half : ∀ i, priceOf G C.den i ≤ 1 / 2)
    (le : ∀ i, ps.getD i 0 ≤ priceOf G C.den i * (1 - priceOf G C.den i)) {q : Rat}
    (gives : Gives (Ex ps) (fun y z => Twinned (shown (G.map (·.dets)) (G.map (·.obs)) y) (shown (G.map (·.dets)) (G.map (·.obs)) z)) q) :
    Gives (C.sees id) Twinned q := by
  obtain ⟨names, cs, pos, booked, -, -, loads, same⟩ := exact h₁ h₂ h₃ h₄
  have e (i : Nat) : (load i cs : Rat) / C.den = priceOf G C.den i := by rw [loads i]; rfl
  obtain ⟨μ, pos, one, law⟩ := flipped_mixed (booked_single booked single).2 nonneg (fun i => (e i).symm ▸ half i)
    (fun i => (e i).symm ▸ le i) quiet
  refine gives.mix μ (fun x y => (pick (G.map (·.dets)) x ^^^ pick (G.map (·.dets)) y, pick (G.map (·.obs)) x ^^^ pick (G.map (·.obs)) y))
    pos one (fun f => ?_) fun x y z t => t.xor _ _
  rw [Circuit.sees, same, law]
  refine rsum_congr fun a _ => ?_
  simp only [pick_xor, id]

end Sweep
end LerProof
