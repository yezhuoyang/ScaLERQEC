import LerProof.EveryNumbers
/-!
# The ways inside the memory

`ways` starts in one layer and may leave the memory at both ends, so `(r + 1) · ways` counts too much.  Here each way has its layers:

* `Move` is an error at a check with its change of the layer.  `inside r` is the sum over the ways that stay in the layers `0, …, r`.
* `starts_inside`: all lists of errors from side to side are counted by `inside r`.
* `inside_succ`: **one more layer adds at most `ways`**.  So `inside r ≤ inside s + (r - s) · ways` for every `r ≥ s`, and one sum for a short memory is
  good for all longer ones.
-/
namespace LerProof
open DecoderProof

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

private theorem all_zero {α : Type} {l : List α} {f : α → Rat} (h : ∀ a ∈ l, f a = 0) : rsum l f = 0 := by
  rw [rsum_congr h, rsum_zero]

/-! ## Four numbers -/

/-- What `a` has more than `b`, `c` has more than `d`, and `c` is the largest one. -/
def Quad (a b c d : Nat) : Prop := a ≤ c ∧ d ≤ c ∧ a + d ≤ b + c

theorem Quad.zero : Quad 0 0 0 0 := by unfold Quad; omega

theorem Quad.same (x : Nat) : Quad x x x x := by unfold Quad; omega

theorem Quad.add {a b c d a' b' c' d' : Nat} (h : Quad a b c d) (h' : Quad a' b' c' d') : Quad (a + a') (b + b') (c + c') (d + d') := by
  unfold Quad at *; omega

private theorem Quad.split {a b c d : Nat} (h : Quad a b c d) : ∃ m x y u v, a = m + x ∧ d = m + y ∧ c = m + x + y + u ∧ b = m + v := by
  unfold Quad at h; exact ⟨a + d - c, a - (a + d - c), d - (a + d - c), c - (a + d - (a + d - c)), b - (a + d - c), by omega⟩

theorem Quad.mul {a b c d a' b' c' d' : Nat} (h : Quad a b c d) (h' : Quad a' b' c' d') : Quad (a * a') (b * b') (c * c') (d * d') := by
  refine ⟨Nat.mul_le_mul h.1 h'.1, Nat.mul_le_mul h.2.1 h'.2.1, ?_⟩
  obtain ⟨m, x, y, u, v, rfl, rfl, rfl, rfl⟩ := h.split
  obtain ⟨m', x', y', u', v', rfl, rfl, rfl, rfl⟩ := h'.split
  simp only [Nat.mul_add, Nat.add_mul]; omega

theorem Quad.sum {α : Type} {a b c d : α → Nat} {l : List α} (h : ∀ x ∈ l, Quad (a x) (b x) (c x) (d x)) :
    Quad (nsum l a) (nsum l b) (nsum l c) (nsum l d) := by
  induction l with
  | nil => exact .zero
  | cons x l ih => exact (h x List.mem_cons_self).add (ih fun y hy => h y (List.mem_cons_of_mem _ hy))

namespace Memory
variable (W : Weights) (d : Nat) {r : Nat}

/-! ## The errors with their layers -/

/-- An error at a check: its price in units of `p / 15`, what it weighs less than the heaviest step, one more than the layers that it goes on, and the check
where it ends, or `none` for the far side. -/
structure Move where
  fee : Nat
  spare : Nat
  up : Nat
  to : Option Check

/-- **The errors at a check**, as in `errors`, with the change of the layer. -/
def moves (Q : Check) : List Move := kinds.flatMap fun δ =>
  (if Column d (Q.1 + δ.1) (Q.2 + δ.2.1) then
    [⟨fee d Q δ, W.top - W.heft d Q.1 δ, 1 + δ.2.2 - δ.2.1, if Q.1 + δ.1 = d then none else some (Q.1 + δ.1, Q.2 + δ.2.1)⟩] else []) ++
  if δ.1 < Q.1 ∧ δ.2.1 ≤ Q.2 ∧ Column d (Q.1 - δ.1) (Q.2 - δ.2.1) then
    [⟨fee d (Q.1 - δ.1, Q.2 - δ.2.1) δ, W.top - W.heft d (Q.1 - δ.1) δ, 1 + δ.2.1 - δ.2.2, some (Q.1 - δ.1, Q.2 - δ.2.1)⟩] else []

/-- The errors at the near side, seen from the check where they end. -/
def nearMoves : List Move := (List.range (d / 2 + 1)).flatMap fun j => kinds.flatMap fun δ =>
  if δ.1 = 1 ∧ δ.2.1 ≤ j + 1 ∧ Column d 0 (j + 1 - δ.2.1) then [⟨fee d (0, j + 1 - δ.2.1) δ, W.top - W.side, 1 + δ.2.1 - δ.2.2, some (1, j + 1)⟩] else []

variable {W d}

theorem errors_moves (Q : Check) : errors W d Q = (moves W d Q).map fun m => (m.fee, m.spare, m.to) := by
  rw [errors, moves, List.map_flatMap]
  refine congrArg (List.flatMap · kinds) (funext fun δ => ?_)
  rw [List.map_append]
  congr 1 <;> split <;> rfl

theorem near_moves : (nearErrors W d).map (fun e => (e.1, e.2.1, some e.2.2)) = (nearMoves W d).map fun m => (m.fee, m.spare, m.to) := by
  rw [nearErrors, nearMoves, List.map_flatMap, List.map_flatMap]
  refine congrArg (List.flatMap · _) (funext fun j => ?_)
  rw [List.map_flatMap, List.map_flatMap]
  refine congrArg (List.flatMap · kinds) (funext fun δ => ?_)
  split <;> rfl

/-! ## The ways with their layers -/

section
variable (W d) (ρ : Int → Move → Nat) (J : Nat) (f : Nat → Nat)

/-- **All ways on**, as in `follow`, from a check in a layer.  An error `m` at a check in the layer `t` counts `ρ t m`. -/
def stay : Nat → Nat → Option (Check × Int) → Nat
  | 0, g, none => f g
  | 0, g, some P => f (g + W.far d P.1.1)
  | _ + 1, _, none => 0
  | n + 1, g, some P => nsum (checks d) fun Q => nsum (moves W d Q) fun m => nsum (List.range (2 * J + 1)) fun j =>
      ρ (P.2 + ((j : Int) - J) - ((Q.2 : Int) - P.1.2)) m *
        stay n (g + W.gap ((Q.1 : Int) - P.1.1) ((Q.2 : Int) - P.1.2) (j - J) + m.spare)
          (m.to.map fun R => (R, P.2 + ((j : Int) - J) - ((Q.2 : Int) - P.1.2) + m.up - 1))

/-- The ways from side to side with `n + 1` errors, of which the first one is at a check in the layer `t`. -/
def departs (n : Nat) (t : Int) : Nat :=
  nsum (nearMoves W d) (fun m => ρ t m * stay W d ρ J f n m.spare (m.to.map fun R => (R, t))) +
    nsum (checks d) fun Q => nsum (moves W d Q) fun m => ρ t m * stay W d ρ J f n (W.near Q.1 + m.spare) (m.to.map fun R => (R, t + m.up - 1))
end

section
variable {ρ ρ' ρa ρb ρc ρd : Int → Move → Nat} {J : Nat} {f : Nat → Nat}

theorem stay_quad (h : ∀ t m, Quad (ρa t m) (ρb t m) (ρc t m) (ρd t m)) (n : Nat) : ∀ g o,
    Quad (stay W d ρa J f n g o) (stay W d ρb J f n g o) (stay W d ρc J f n g o) (stay W d ρd J f n g o) := by
  induction n with
  | zero => intro g o; cases o <;> exact .same _
  | succ n ih =>
    intro g o
    cases o with
    | none => exact .zero
    | some P => exact .sum fun Q _ => .sum fun m _ => .sum fun j _ => (h _ _).mul (ih _ _)

theorem departs_quad (h : ∀ t m, Quad (ρa t m) (ρb t m) (ρc t m) (ρd t m)) (n : Nat) (t : Int) :
    Quad (departs W d ρa J f n t) (departs W d ρb J f n t) (departs W d ρc J f n t) (departs W d ρd J f n t) :=
  .add (.sum fun _ _ => (h _ _).mul (stay_quad h ..)) (.sum fun _ _ => .sum fun _ _ => (h _ _).mul (stay_quad h ..))

/-- Prices that are the same one layer later. -/
theorem stay_shift (h : ∀ t m, ρ' (t + 1) m = ρ t m) (n : Nat) : ∀ g o,
    stay W d ρ' J f n g (o.map fun P => (P.1, P.2 + 1)) = stay W d ρ J f n g o := by
  induction n with
  | zero => intro g o; cases o <;> rfl
  | succ n ih =>
    intro g o
    cases o with
    | none => rfl
    | some P =>
      simp only [Option.map_some, stay]
      refine nsum_congr fun Q _ => nsum_congr fun m _ => nsum_congr fun j _ => ?_
      rw [show P.2 + 1 + ((j : Int) - J) - ((Q.2 : Int) - P.1.2) = P.2 + ((j : Int) - J) - ((Q.2 : Int) - P.1.2) + 1 by omega, h, ← ih, Option.map_map]
      refine congrArg _ (congrArg _ (congrArg (Option.map · _) (funext fun R => ?_)))
      simp only [Function.comp_def, Prod.mk.injEq, true_and]; omega

theorem departs_shift (h : ∀ t m, ρ' (t + 1) m = ρ t m) (n : Nat) (t : Int) : departs W d ρ' J f n (t + 1) = departs W d ρ J f n t := by
  have next (o : Option Check) (g : Nat) (u : Int) : stay W d ρ' J f n g (o.map fun R => (R, u + 1)) = stay W d ρ J f n g (o.map fun R => (R, u)) := by
    rw [← stay_shift h, Option.map_map]; rfl
  simp only [departs, h, next]
  refine congrArg _ (nsum_congr fun Q _ => nsum_congr fun m _ => ?_)
  rw [show t + 1 + (m.up : Int) - 1 = t + m.up - 1 + 1 by omega, next]

theorem nsum_map' {α β : Type} (l : List α) (g : α → β) (f : β → Nat) : nsum (l.map g) f = nsum l fun a => f (g a) := by
  simp only [nsum, List.map_map]; rfl

private theorem nsum_le' {α : Type} {l : List α} {f g : α → Nat} (h : ∀ a ∈ l, f a ≤ g a) : nsum l f ≤ nsum l g := by
  induction l with
  | nil => exact Nat.le_refl _
  | cons a l ih => rw [nsum_cons, nsum_cons]; exact Nat.add_le_add (h a (.head _)) (ih fun b hb => h b (.tail _ hb))

/-- Without the layers, each error counts its price. -/
theorem stay_follow (h : ∀ t m, ρ t m ≤ m.fee) (n : Nat) : ∀ g o, stay W d ρ J f n g o ≤ follow W d J f n g (o.map (·.1)) := by
  induction n with
  | zero => intro g o; cases o <;> exact Nat.le_refl _
  | succ n ih =>
    intro g o
    cases o with
    | none => exact Nat.le_refl _
    | some P =>
      simp only [Option.map_some, stay, follow, errors_moves, nsum_map']
      refine nsum_le' fun Q _ => nsum_le' fun m _ => ?_
      rw [← nsum_mul]
      refine nsum_le' fun j _ => Nat.mul_le_mul (h _ _) (Nat.le_trans (ih _ _) (Nat.le_of_eq ?_))
      rw [Option.map_map]; refine congrArg _ ?_
      cases m.to <;> rfl

theorem departs_ways (h : ∀ t m, ρ t m ≤ m.fee) (n : Nat) (t : Int) : departs W d ρ J f n t ≤ ways W d J f n := by
  have one : nsum (nearErrors W d) (fun e => e.1 * follow W d J f n e.2.1 (some e.2.2)) = nsum (nearMoves W d) fun m => m.fee * follow W d J f n m.spare m.to := by
    have := congrArg (nsum · fun e => e.1 * follow W d J f n e.2.1 e.2.2) (near_moves (W := W) (d := d))
    simpa only [nsum_map'] using this
  have flat (o : Option Check) (u : Int) : (o.map fun R => (R, u)).map (·.1) = o := by cases o <;> rfl
  simp only [ways, one, departs, errors_moves, nsum_map']
  refine Nat.add_le_add (nsum_le' fun m _ => Nat.mul_le_mul (h _ _) ?_) (nsum_le' fun Q _ => nsum_le' fun m _ => Nat.mul_le_mul (h _ _) ?_)
  · have := stay_follow (W := W) (d := d) (J := J) (f := f) h n m.spare (m.to.map fun R => (R, t)); rwa [flat] at this
  · have := stay_follow (W := W) (d := d) (J := J) (f := f) h n (W.near Q.1 + m.spare) (m.to.map fun R => (R, t + m.up - 1)); rwa [flat] at this
end

/-! ## One more layer -/

/-- An error counts its price if both of its ends are in the layers `0, …, r`. -/
def within (r : Nat) (t : Int) (m : Move) : Nat := if (0 ≤ t ∧ t ≤ r) ∧ 0 ≤ t + m.up - 1 ∧ t + m.up - 1 ≤ r then m.fee else 0

/-- The same without a first layer. -/
private def below (r : Nat) (t : Int) (m : Move) : Nat := if t ≤ r ∧ t + m.up - 1 ≤ r then m.fee else 0

variable (W d) in
/-- **The ways from side to side in the layers `0, …, r`** with `n + 1` errors. -/
def inside (r J : Nat) (f : Nat → Nat) (n : Nat) : Nat := nsum (List.range (r + 1)) fun t : Nat => departs W d (within r) J f n t

private theorem range_last (f : Nat → Nat) (n : Nat) : nsum (List.range (n + 1)) f = nsum (List.range n) f + f n := by
  rw [List.range_succ, nsum_append, nsum_cons, nsum_nil, Nat.add_zero]

private theorem steps_down (u : Nat → Nat) : ∀ n, nsum (List.range n) (fun t => u (t + 1)) + u 0 = nsum (List.range n) u + u n := by
  intro n
  induction n with
  | zero => rfl
  | succ n ih => rw [range_last, range_last]; omega

/-- **One more layer** adds at most the ways that start in one given layer. -/
theorem inside_succ (r J : Nat) (f : Nat → Nat) (n : Nat) : inside W d (r + 1) J f n ≤ inside W d r J f n + ways W d J f n := by
  have four : ∀ t m, Quad (within (r + 1) t m) (within r t m) (below (r + 1) t m) (below r t m) := fun t m => by
    simp only [within, below, Quad]; repeat' split <;> try omega
  have later : ∀ t m, below (r + 1) (t + 1) m = below r t m := fun t m => by
    simp only [below]; congr 1; simp only [eq_iff_iff]; omega
  let u (t : Nat) : Nat := departs W d (below (r + 1)) J f n t
  have sum := (Quad.sum (l := List.range (r + 2)) fun (t : Nat) _ => departs_quad (W := W) (d := d) (J := J) (f := f) four n t).2.2
  have move : nsum (List.range (r + 2)) (fun t : Nat => departs W d (below r) J f n t) = nsum (List.range (r + 2)) fun t => u (t + 1) :=
    nsum_congr fun t _ => by
      show _ = departs W d (below (r + 1)) J f n ((t + 1 : Nat) : Int)
      rw [Int.natCast_add]; exact (departs_shift later n t).symm
  have down := steps_down u (r + 2)
  have first : u 0 ≤ ways W d J f n := departs_ways (fun t m => by simp only [below]; split <;> omega) n _
  have last : departs W d (within r) J f n ((r + 1 : Nat) : Int) = 0 := by
    have none : ∀ m, within r ((r + 1 : Nat) : Int) m = 0 := fun m => if_neg (by omega)
    simp only [departs, none, Nat.zero_mul]
    rw [nsum_zero fun _ _ => rfl, nsum_zero fun _ _ => nsum_zero fun _ _ => rfl]
  rw [move, range_last (fun t : Nat => departs W d (within r) J f n t), last] at sum
  show nsum (List.range (r + 2)) _ ≤ nsum (List.range (r + 1)) _ + _
  have : nsum (List.range (r + 2)) u = nsum (List.range (r + 2)) fun t : Nat => departs W d (below (r + 1)) J f n t := rfl
  omega

/-- **One sum for a short memory is good for every longer one.** -/
theorem inside_le {s : Nat} (h : s ≤ r) (J : Nat) (f : Nat → Nat) (n : Nat) : inside W d r J f n ≤ inside W d s J f n + (r - s) * ways W d J f n := by
  obtain ⟨k, rfl⟩ : ∃ k, r = s + k := ⟨r - s, by omega⟩
  rw [Nat.add_sub_cancel_left]
  induction k with
  | zero => exact Nat.le_add_right ..
  | succ k ih =>
    have := inside_succ (W := W) (d := d) (s + k) J f n
    have := ih (by omega)
    rw [Nat.succ_mul]; show inside W d (s + k + 1) J f n ≤ _; omega

/-! ## The lists of errors -/

/-- A place as a check and its layer. -/
def lay (P : Point) : Check × Int := (flat P, (P.2.2 : Int) - P.2.1)

private theorem option_sum {α β : Type} {A B : Prop} [Decidable A] [Decidable B] {x : α} {y : β} {f : α → Rat} {g : β → Rat} (h : A → B ∧ f x = g y)
    (h₀ : 0 ≤ g y) : rsum (if A then [x] else []) f ≤ rsum (if B then [y] else []) g := by
  by_cases a : A
  · rw [if_pos a, if_pos (h a).1, rsum_cons, rsum_cons, (h a).2]; exact Rat.le_refl
  · rw [if_neg a, rsum_nil]; split
    · rw [rsum_cons, rsum_nil, Rat.add_zero]; exact h₀
    · exact Rat.le_refl

private theorem few : ∀ δ ∈ kinds, δ.1 ≤ 1 ∧ δ.2.1 ≤ 1 ∧ δ.2.2 ≤ 1 := by decide

private theorem within_fee {t : Int} {m : Move} (h : (0 ≤ t ∧ t ≤ r) ∧ 0 ≤ t + m.up - 1 ∧ t + m.up - 1 ≤ r) : within r t m = m.fee := if_pos h

/-- The errors at a place are those at its check that stay in the memory. -/
theorem around_moves (odd : d % 2 = 1) (P : Point) {F : Nat → Option (Check × Int) → Rat} (F₀ : ∀ g o, 0 ≤ F g o) :
    rsum (around d r P) (fun s => units d r s.1 * F (spare W d r s.1) (s.2.map lay)) ≤
      if flat P ∈ checks d then rsum (moves W d (flat P)) fun m =>
        (within r (lay P).2 m : Rat) * F m.spare (m.to.map fun R => (R, (lay P).2 + m.up - 1)) else 0 := by
  have pos : ∀ (c g : Nat) o, 0 ≤ (c : Rat) * F g o := fun c g o => Rat.mul_nonneg Rat.natCast_nonneg (F₀ g o)
  split
  · next hP =>
    rw [around, moves, rsum_flatMap, rsum_flatMap]
    refine rsum_le fun δ hδ => ?_
    have small := few δ hδ
    rw [rsum_append, rsum_append]
    refine add_le (option_sum (fun h => ?_) (pos _ _ _)) (option_sum (fun h => ?_) (pos _ _ _))
    · obtain ⟨δ', hδ', e, h₁, h₂, h₃, _⟩ := (mem_steps odd).1 h.1
      refine ⟨by simp only [Here, shift, Column, flat] at h₂ ⊢; omega, ?_⟩
      rw [within_fee (by simp only [Here, shift, lay] at h₁ h₂ ⊢; omega)]
      simp only [units_index h.1, fee_shift, spare_index h.1]
      have : Option.map lay (if (shift P δ).1 = d then none else some (shift P δ)) =
          (if (flat P).1 + δ.1 = d then none else some ((flat P).1 + δ.1, (flat P).2 + δ.2.1)).map
            fun R => (R, (lay P).2 + ((1 + δ.2.2 - δ.2.1 : Nat) : Int) - 1) := by
        by_cases far : P.1 + δ.1 = d
        · rw [if_pos (show (shift P δ).1 = d from far), if_pos (show (flat P).1 + δ.1 = d from far)]; rfl
        · rw [if_neg (show ¬ (shift P δ).1 = d from far), if_neg (show ¬ (flat P).1 + δ.1 = d from far)]
          simp only [Option.map_some, lay, flat, shift, Option.some.injEq, Prod.mk.injEq, true_and]; omega
      rw [this]; rfl
    · have back := shift_before odd hδ h.1 (.inl h.2.1)
      obtain ⟨δ', hδ', e, h₁, h₂, h₃, _⟩ := (mem_steps odd).1 h.1
      have eqs : P.1 - δ.1 + δ.1 = P.1 ∧ P.2.1 - δ.2.1 + δ.2.1 = P.2.1 ∧ P.2.2 - δ.2.2 + δ.2.2 = P.2.2 :=
        ⟨congrArg Prod.fst back, congrArg (·.2.1) back, congrArg (·.2.2) back⟩
      rw [within_fee (by simp only [Here, before, lay] at h₁ h₂ ⊢; omega)]
      refine ⟨by simp only [Here, before, Column, flat] at h₁ h₂ h ⊢; omega, ?_⟩
      have fees := fee_shift (d := d) (before P δ) δ
      have spares := spare_index (W := W) (d := d) (r := r) (P := before P δ) (δ := δ) (by rw [back]; exact h.1)
      rw [back] at fees spares
      have : Option.map lay (some (before P δ)) = (some ((flat P).1 - δ.1, (flat P).2 - δ.2.1)).map
          fun R => (R, (lay P).2 + ((1 + δ.2.1 - δ.2.2 : Nat) : Int) - 1) := by
        simp only [Option.map_some, lay, flat, before, Option.some.injEq, Prod.mk.injEq, true_and]; omega
      simp only [units_index h.1, fees, spares, this]; rfl
  · next hP =>
    refine le_of_same (all_zero fun s hs => absurd ?_ hP)
    obtain ⟨δ, _, hs⟩ := List.mem_flatMap.1 hs
    rcases List.mem_append.1 hs with hs | hs <;> split at hs
    · next h =>
      obtain ⟨δ', _, _, h₁, h₂, h₃, _⟩ := (mem_steps odd).1 h.1
      exact mem_checks.2 (by simp only [Here, Column, flat] at *; omega)
    · cases hs
    · next h =>
      obtain ⟨δ', _, _, h₁, h₂, h₃, _⟩ := (mem_steps odd).1 h.1
      refine mem_checks.2 ?_
      have := h.2; simp only [Here, Column, flat, before] at *; omega
    · cases hs

/-- The sum over a list of all levels and columns, if only the checks count. -/
private theorem board_sum (F : Check → Rat) :
    rsum ((List.range d).flatMap fun l => (List.range (d + 1)).map fun a => ((l, a) : Check)) (fun Q => if Q ∈ checks d then F Q else 0) ≤
      rsum (checks d) F := by
  have : ∀ l : List Check, (∀ Q ∈ l, Q ∈ checks d ↔ 1 ≤ Q.1 ∧ Column d Q.1 Q.2) → rsum l (fun Q => if Q ∈ checks d then F Q else 0) =
      rsum (l.filter fun Q => decide (1 ≤ Q.1 ∧ Column d Q.1 Q.2)) F := by
    intro l h
    induction l with
    | nil => rfl
    | cons Q l ih =>
      have := h Q List.mem_cons_self
      rw [rsum_cons, ih fun Q hQ => h Q (List.mem_cons_of_mem _ hQ), List.filter_cons]
      by_cases c : 1 ≤ Q.1 ∧ Column d Q.1 Q.2
      · simp only [this.2 c, c, and_self, decide_true, if_true, rsum_cons]
      · rw [if_neg fun x => c (this.1 x), if_neg (by simpa using c), Rat.zero_add]
  rw [this _ fun Q hQ => ?_]
  · exact Rat.le_refl
  · simp only [List.mem_flatMap, List.mem_map, List.mem_range] at hQ
    obtain ⟨l, hl, a, _, rfl⟩ := hQ
    exact mem_checks.trans ⟨fun h => ⟨h.1, h.2.2⟩, fun h => ⟨h.1, hl, h.2⟩⟩

private theorem around_layer (odd : d % 2 = 1) {Q P : Point} {s : Nat × Option Point} (hs : s ∈ around d r Q) (h : s.2 = some P) : P.2.2 ≤ d + r := by
  obtain ⟨δ, _, hs⟩ := List.mem_flatMap.1 hs
  rcases List.mem_append.1 hs with hs | hs <;> split at hs
  · next c =>
    obtain ⟨_, _, _, _, h₂, _⟩ := (mem_steps odd).1 c.1
    cases List.mem_singleton.1 hs
    simp only at h
    split at h
    · cases h
    · cases h; simp only [Here] at h₂; omega
  · cases hs
  · next c =>
    obtain ⟨_, _, _, h₁, _⟩ := (mem_steps odd).1 c.1
    cases List.mem_singleton.1 hs
    cases h; simp only [Here] at h₁; omega
  · cases hs

section
variable {J : Nat} {f : Nat → Nat} (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d)

private theorem nat_nonneg (n g : Nat) (o : Option (Check × Int)) : (0 : Rat) ≤ (stay W d (within r) J f n g o : Nat) := Rat.natCast_nonneg

/-- One error at `Q` after a gap that weighs `h`, and what follows. -/
private theorem error_stay {n g h N : Nat} {Q : Point}
    (ih : ∀ g (o : Option Point), (∀ P, o = some P → P.2.2 ≤ J) →
      rsum ((sides W d r good odd hd).legs N o) (carries W d r (fun g => (f g : Rat)) n g) ≤ (stay W d (within r) J f n g (o.map lay) : Nat)) (hJ : d + r ≤ J) :
    rsum ((around d r Q).flatMap fun s => ((sides W d r good odd hd).legs N s.2).map fun w => (s.1 :: w.1, h + w.2))
        (carries W d r (fun g => (f g : Rat)) (n + 1) g) ≤
      if flat Q ∈ checks d then rsum (moves W d (flat Q)) fun m => (within r (lay Q).2 m : Rat) *
        (stay W d (within r) J f n (g + h + m.spare) (m.to.map fun R => (R, (lay Q).2 + m.up - 1)) : Nat) else 0 := by
  rw [rsum_flatMap]
  refine Rat.le_trans (rsum_le fun s hs => ?_) (around_moves odd Q (F := fun i o => (stay W d (within r) J f n (g + h + i) o : Nat)) fun _ _ => nat_nonneg ..)
  rw [rsum_map, rsum_congr fun w _ => carries_cons n g s.1 h w, rsum_mul]
  exact Rat.mul_le_mul_of_nonneg_left (ih _ _ fun P hP => Nat.le_trans (around_layer odd hs hP) hJ) (units_nonneg _)

/-- **What may follow after an error is counted by `stay`.** -/
theorem legs_stay (hJ : d + r ≤ J) (n : Nat) : ∀ N g (o : Option Point), (∀ P, o = some P → P.2.2 ≤ J) →
    rsum ((sides W d r good odd hd).legs N o) (carries W d r (fun g => (f g : Rat)) n g) ≤ (stay W d (within r) J f n g (o.map lay) : Nat) := by
  induction n with
  | zero =>
    intro N g o ho
    match N, o with
    | _, none => rw [Ways.legs_none, rsum_cons, rsum_nil, Rat.add_zero]; simp [carries, stay, wgt]
    | 0, some P => exact nat_nonneg ..
    | N + 1, some P =>
      rw [Ways.legs, rsum_cons, all_zero, Rat.add_zero]
      · simp [carries, stay, lay, flat, wgt, sides]
      · intro w hw
        obtain ⟨Q, _, hw⟩ := List.mem_flatMap.1 hw
        obtain ⟨s, _, hw⟩ := List.mem_flatMap.1 hw
        obtain ⟨w', _, rfl⟩ := List.mem_map.1 hw
        exact carries_error ..
  | succ n ih =>
    intro N g o ho
    match N, o with
    | _, none => rw [Ways.legs_none, rsum_cons, rsum_nil, Rat.add_zero]; simp [carries, stay]
    | 0, some P => exact nat_nonneg ..
    | N + 1, some P =>
      rw [Ways.legs, rsum_cons, show carries W d r (fun g => (f g : Rat)) (n + 1) g ([], (sides W d r good odd hd).far P) = 0 by simp [carries], Rat.zero_add, rsum_flatMap]
      let gap (l a : Nat) (z : Int) : Nat := W.gap ((l : Int) - P.1) ((a : Int) - P.2.1) z
      let layer (a : Nat) (z : Int) : Int := (lay P).2 + z - ((a : Int) - P.2.1)
      let F (Q : Check) (m : Move) (z : Int) : Rat := (within r (layer Q.2 z) m : Rat) *
        (stay W d (within r) J f n (g + gap Q.1 Q.2 z + m.spare) (m.to.map fun R => (R, layer Q.2 z + m.up - 1)) : Nat)
      have F₀ : ∀ Q m z, 0 ≤ F Q m z := fun Q m z => Rat.mul_nonneg Rat.natCast_nonneg Rat.natCast_nonneg
      refine Rat.le_trans (rsum_le fun Q _ => error_stay good odd hd (Q := Q) (h := (sides W d r good odd hd).gap P Q) (ih N) hJ) ?_
      show rsum (box d (d + 1) (d + r + 1)) _ ≤ _
      rw [box, rsum_flatMap]
      have split : ∀ l a, rsum ((List.range (d + r + 1)).map fun b => ((l, a, b) : Point)) (fun Q => if flat Q ∈ checks d then
          rsum (moves W d (flat Q)) fun m => (within r (lay Q).2 m : Rat) *
            (stay W d (within r) J f n (g + (sides W d r good odd hd).gap P Q + m.spare) (m.to.map fun R => (R, (lay Q).2 + m.up - 1)) : Nat) else 0) ≤
          if ((l, a) : Check) ∈ checks d then rsum (moves W d (l, a)) fun m => rsum (List.range (2 * J + 1)) fun j : Nat => F (l, a) m (j - J) else 0 := fun l a => by
        rw [rsum_map]
        by_cases hQ : ((l, a) : Check) ∈ checks d
        · simp only [show ∀ b, flat (l, a, b) = (l, a) from fun _ => rfl, hQ, if_true]
          rw [rsum_comm]
          refine rsum_le fun m _ => ?_
          refine Rat.le_trans (le_of_same (rsum_congr fun b _ => ?_)) (times_sum (A := d + r + 1) (J := J) (b₀ := P.2.2) (by omega) (ho P rfl) (h := F (l, a) m) fun _ => F₀ ..)
          have same : (lay (l, a, b)).2 = layer a (b - P.2.2) := by simp only [lay, layer]; omega
          rw [same]; rfl
        · simp only [show ∀ b, flat (l, a, b) = (l, a) from fun _ => rfl, hQ, if_false]
          rw [rsum_zero]; exact Rat.le_refl
      have all := board_sum (d := d) (fun Q => rsum (moves W d Q) fun m => rsum (List.range (2 * J + 1)) fun j : Nat => F Q m (j - J))
      rw [rsum_flatMap] at all
      rw [Option.map_some, stay]
      simp only [nsum_cast, Rat.natCast_mul]
      refine Rat.le_trans (rsum_le fun l _ => ?_) all
      rw [rsum_flatMap, rsum_map]
      exact rsum_le fun a _ => split l a

/-- The errors at the near side, layer by layer. -/
private theorem first_moves (odd : d % 2 = 1) {F : Nat → Option (Check × Int) → Rat} (F₀ : ∀ g o, 0 ≤ F g o) :
    rsum (first d r) (fun s => units d r s.1 * F (spare W d r s.1) (some (lay s.2))) ≤
      rsum (List.range (r + 1)) fun t : Nat => rsum (nearMoves W d) fun m => (within r t m : Rat) * F m.spare (m.to.map fun R => (R, (t : Int))) := by
  have pos : ∀ (c g : Nat) o, 0 ≤ (c : Rat) * F g o := fun c g o => Rat.mul_nonneg Rat.natCast_nonneg (F₀ g o)
  rw [first, grid, List.flatMap_assoc, rsum_flatMap]
  refine rsum_le fun t ht => ?_
  have ht := List.mem_range.1 ht
  rw [show List.range 1 = [0] from rfl, List.flatMap_cons, List.flatMap_nil, List.append_nil, nearMoves, rsum_flatMap, rsum_flatMap, rsum_map]
  refine rsum_le fun j hj => ?_
  rw [rsum_flatMap, rsum_flatMap]
  refine rsum_le fun δ hδ => option_sum (fun h => ?_) (pos _ _ _)
  have small := few δ hδ
  have back := shift_before odd hδ h.1 (.inr (by simp [spot]))
  obtain ⟨δ', _, _, h₁, h₂, _, _⟩ := (mem_steps odd).1 h.1
  have eqs : j + 1 - δ.2.1 + δ.2.1 = j + 1 ∧ j + 1 + t - δ.2.2 + δ.2.2 = j + 1 + t := ⟨congrArg (·.2.1) back, congrArg (·.2.2) back⟩
  refine ⟨?_, ?_⟩
  · have := List.mem_range.1 hj
    have := h.2
    simp only [Here, shift, before, spot, Column, Prod.mk.injEq] at *; omega
  · have fees := fee_shift (d := d) (before (spot t (1 + 0) j) δ) δ
    have spares := spare_index (W := W) (d := d) (r := r) (P := before (spot t (1 + 0) j) δ) (δ := δ) (by rw [back]; exact h.1)
    rw [Weights.heft, if_pos (.inl h.2)] at spares
    rw [back] at fees spares
    have inner : (0 ≤ (t : Int) ∧ (t : Int) ≤ r) ∧ 0 ≤ (t : Int) + ((1 + δ.2.1 - δ.2.2 : Nat) : Int) - 1 ∧ (t : Int) + ((1 + δ.2.1 - δ.2.2 : Nat) : Int) - 1 ≤ r := by
      simp only [Here, before, spot, Nat.add_zero, Nat.reduceAdd, Nat.reduceDiv] at h₁ h₂ ⊢; omega
    rw [within_fee inner]
    have : some (lay (spot t (1 + 0) j)) = (some ((1, j + 1) : Check)).map fun R => (R, (t : Int)) := by
      simp only [Option.map_some, lay, flat, spot, Option.some.injEq, Prod.mk.injEq, Nat.add_zero, Nat.reduceAdd, Nat.reduceDiv, true_and]; omega
    simp only [units_index h.1, fees, spares, this, flat, h.2]; rfl

/-- All checks on one level, layer by layer. -/
private theorem row_layers (odd : d % 2 = 1) {l : Nat} (hl : l ≤ d) {F : Check × Int → Rat} (F₀ : ∀ Q, 0 ≤ F Q) :
    rsum (grid d r l 1) (fun Q => if flat Q ∈ checks d then F (lay Q) else 0) ≤
      rsum (List.range (r + 1)) fun t : Nat => rsum (List.range (d + 1)) fun a => if ((l, a) : Check) ∈ checks d then F ((l, a), t) else 0 := by
  rw [grid, rsum_flatMap]
  refine rsum_le fun t _ => ?_
  rw [show List.range 1 = [0] from rfl, List.flatMap_cons, List.flatMap_nil, List.append_nil, rsum_map]
  have := rsum_le_range (l := (List.range (d / 2 + 1)).map fun j => j + (l + 1) / 2) (n := d + 1)
    (f := fun a => if ((l, a) : Check) ∈ checks d then F ((l, a), t) else 0) (nodup_map List.nodup_range fun j _ j' _ h => by omega)
    (fun a ha => by obtain ⟨j, hj, rfl⟩ := List.mem_map.1 ha; have := List.mem_range.1 hj; omega)
    fun a _ => by
      show 0 ≤ if (l, a) ∈ checks d then F ((l, a), t) else 0
      split
      · exact F₀ _
      · exact Rat.le_refl
  rw [rsum_map] at this
  refine Rat.le_trans (le_of_same (rsum_congr fun j _ => ?_)) this
  have same : lay (spot t (l + 0) j) = ((l, j + (l + 1) / 2), (t : Int)) := by
    simp only [lay, flat, spot, Nat.add_zero, Prod.mk.injEq, true_and]; omega
  rw [same]; rfl

/-- **All lists of errors from side to side are counted by `inside`.** -/
theorem starts_inside (hJ : d + r ≤ J) (n N : Nat) :
    rsum ((sides W d r good odd hd).starts N) (carries W d r (fun g => (f g : Rat)) (n + 1) 0) ≤ (inside W d r J f n : Nat) := by
  have legs := legs_stay (r := r) (f := f) good odd hd hJ n
  have both : ((inside W d r J f n : Nat) : Rat) = rsum (List.range (r + 1)) (fun t : Nat => rsum (nearMoves W d) fun m =>
        (within r t m : Rat) * (stay W d (within r) J f n m.spare (m.to.map fun R => (R, (t : Int))) : Nat)) +
      rsum (List.range (r + 1)) fun t : Nat => rsum (checks d) fun Q => rsum (moves W d Q) fun m =>
        (within r t m : Rat) * (stay W d (within r) J f n (W.near Q.1 + m.spare) (m.to.map fun R => (R, (t : Int) + m.up - 1)) : Nat) := by
    rw [← rsum_add]; simp only [inside, departs, nsum_cast, Rat.natCast_add, Rat.natCast_mul]
  rw [Ways.starts, rsum_append, both]
  refine add_le ?_ ?_
  · rw [rsum_flatMap]
    refine Rat.le_trans (rsum_le fun s hs => ?_) (first_moves odd (F := fun i o => (stay W d (within r) J f n i o : Nat)) fun _ _ => nat_nonneg ..)
    rw [rsum_map, rsum_congr (g := fun w => units d r s.1 * carries W d r (fun g => (f g : Rat)) n (spare W d r s.1) w) fun w _ => ?_, rsum_mul]
    · refine Rat.mul_le_mul_of_nonneg_left (legs N _ (some s.2) fun P hP => ?_) (units_nonneg _)
      cases hP
      obtain ⟨Q, hQ, hs⟩ := List.mem_flatMap.1 hs
      obtain ⟨δ, _, hs⟩ := List.mem_flatMap.1 hs
      have := ((mem_grid odd (by omega)).1 hQ).1
      split at hs
      · cases List.mem_singleton.1 hs; simp only [Here] at this ⊢; omega
      · cases hs
    · have := carries_cons (W := W) (d := d) (r := r) (f := fun g => (f g : Rat)) n 0 s.1 0 w
      simpa only [Nat.zero_add] using this
  · let F (Q : Check × Int) : Rat := rsum (moves W d Q.1) fun m => (within r Q.2 m : Rat) *
      (stay W d (within r) J f n (W.near Q.1.1 + m.spare) (m.to.map fun R => (R, Q.2 + m.up - 1)) : Nat)
    have F₀ : ∀ Q, 0 ≤ F Q := fun Q => rsum_nonneg fun m _ => Rat.mul_nonneg Rat.natCast_nonneg Rat.natCast_nonneg
    let g (t l : Nat) : Rat := rsum (List.range (d + 1)) fun a => if ((l, a) : Check) ∈ checks d then F ((l, a), t) else 0
    have move (t : Nat) : rsum (List.range d) (fun l => g t (l + 1)) = rsum (List.range d) (g t) := by
      have zero : ∀ l, l = 0 ∨ l = d → g t l = 0 := fun l hl => all_zero fun a _ => if_neg fun h => by
        have := mem_checks.1 h; simp only at this; omega
      have a : rsum (List.range (d + 1)) (g t) = rsum (List.range d) (g t) := by
        rw [List.range_succ, rsum_append, rsum_cons, rsum_nil, zero d (.inr rfl)]; grind
      have b : rsum (List.range (d + 1)) (g t) = rsum (List.range d) fun l => g t (l + 1) := by
        rw [List.range_succ_eq_map, rsum_cons, rsum_map, zero 0 (.inl rfl)]; grind
      rw [← a, b]
    show rsum (((List.range d).flatMap fun l => grid d r (l + 1) 1).flatMap _) _ ≤ rsum (List.range (r + 1)) fun t : Nat => rsum (checks d) fun Q => F (Q, t)
    rw [rsum_flatMap, rsum_flatMap]
    refine Rat.le_trans (rsum_le (g := fun l => rsum (List.range (r + 1)) fun t => g t (l + 1)) fun l hl => ?_) ?_
    · have hl := List.mem_range.1 hl
      refine Rat.le_trans (rsum_le fun Q hQ => ?_) (row_layers odd hl F₀)
      have := error_stay good odd hd (n := n) (g := 0) (h := W.near Q.1) (N := N) (Q := Q) (legs N) hJ
      simp only [Nat.zero_add] at this
      exact this
    · rw [rsum_comm]
      refine rsum_le fun t _ => ?_
      rw [move]
      have all := board_sum (d := d) fun Q => F (Q, t)
      rw [rsum_flatMap] at all
      refine Rat.le_trans (le_of_same (rsum_congr fun l _ => ?_)) all
      rw [rsum_map]
end

/-- One for a load of at most `m`, else zero. -/
def fitting (m g : Nat) : Nat := if g ≤ m then 1 else 0

theorem fitting_cast (m : Nat) : upto m = fun g => (fitting m g : Rat) := by
  funext g; simp only [upto, fitting]; split <;> rfl

/-- **The upper end as a count that knows the layers.** -/
theorem net_inside (good : W.Good) (odd : d % 2 = 1) (hd : 3 ≤ d) {p : Rat} (p₀ : 0 ≤ p)
    {Pr : (Choice → Prop) → Rat} (cover : ∀ (𝓕 : List (List Nat)) {A : Choice → Prop},
      (∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) → Pr A ≤ rsum 𝓕 (wgt fun i => p * price d r i)) :
    ∃ K, Pr ((heavy W d r).Bad 0) ≤ rsum (List.range K) fun n => (p / 15) ^ (n + 1) * (inside W d r (d + r) (fitting ((n + 1) * W.top)) n : Nat) := by
  obtain ⟨K, h⟩ := net_lists (r := r) good odd hd p₀ cover
  have q₀ : 0 ≤ p / 15 := by rw [Rat.div_def]; exact Rat.mul_nonneg p₀ (by decide +kernel)
  refine ⟨K, Rat.le_trans h (rsum_le fun n _ => Rat.mul_le_mul_of_nonneg_left ?_ (Rat.pow_nonneg q₀))⟩
  rw [fitting_cast]
  exact starts_inside good odd hd (Nat.le_refl _) n _

end Memory
end LerProof
