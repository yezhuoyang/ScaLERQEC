import LerProof.EveryCut
/-!
# Errors for which every lightest `C` has `L(C) ≠ L(T)`

`T` are errors that lead from a level to the next one, at most one for each level.  Each gap between two of them is closed by one step for each level between them,
and if that is not enough, by one more step on the same level (`Weights.bridge`).  All these steps `C'` and `T` together lead from side to side, so `∂C' = ∂T` and
`L(C') ≠ L(T)`:

    near ── T ──●──── C' ────●── T ──●── C' ── far

By `cut_steps` every lightest correction is on the side of `C'`, if `C'` weighs and climbs less than the whole height.  This is a condition on numbers only
(`Weights.sure`): what the steps of `C'` cost on the levels that `T` leaves out, and what the additional steps cost.
-/
namespace LerProof.Memory
open DecoderProof

variable {W : Weights} {d r : Nat}

/-! ## Steps between two places -/

/-- What the heaviest step to another level weighs. -/
def Weights.steep (W : Weights) : Nat := max (W.kind (1, 0, 0)) (max (W.kind (1, 1, 1)) (max (W.kind (1, 1, 0)) (W.kind (1, 0, 1))))

/-- What a step from level `l` to the next one weighs and climbs at most. -/
def Weights.stage (W : Weights) (d l : Nat) : Nat := if l = 0 ∨ l + 1 = d then W.side + W.side else W.steep + W.level

/-- What one step for each of the levels `l`, …, `l + m - 1` costs at most. -/
def Weights.stages (W : Weights) (d : Nat) : Nat → Nat → Nat
  | _, 0 => 0
  | l, m + 1 => W.stage d l + W.stages d (l + 1) m

theorem stages_add (l m n : Nat) : W.stages d l (m + n) = W.stages d l m + W.stages d (l + m) n := by
  induction m generalizing l with
  | zero => simp [Weights.stages]
  | succ m ih => rw [show m + 1 + n = (m + n) + 1 by omega, Weights.stages, Weights.stages, ih, show l + 1 + m = l + (m + 1) by omega, Nat.add_assoc]

/-- Steps that cost at most `c` lead from what is seen as `A` to what is seen as `B`. -/
def Joined (W : Weights) (d r c A B : Nat) : Prop :=
  ∃ k : List (Point × Point), (∀ e ∈ k, e ∈ steps d r) ∧ xors (k.map (sign d r)) = A ^^^ B ∧ (k.map (W.cost d)).sum ≤ c

namespace Joined

theorem refl (A : Nat) : Joined W d r 0 A A := ⟨[], nofun, by rw [List.map_nil, xors_nil, Nat.xor_self], Nat.le_refl _⟩

theorem trans {c c' A B C : Nat} (h : Joined W d r c A B) (h' : Joined W d r c' B C) : Joined W d r (c + c') A C := by
  obtain ⟨k, hk, x, w⟩ := h
  obtain ⟨k', hk', x', w'⟩ := h'
  refine ⟨k ++ k', fun e he => (List.mem_append.1 he).elim (hk e) (hk' e), ?_, ?_⟩
  · rw [List.map_append, xors_append, x, x', Nat.xor_assoc, ← Nat.xor_assoc B, Nat.xor_self, Nat.zero_xor]
  · rw [List.map_append, List.sum_append]; omega

theorem symm {c A B : Nat} (h : Joined W d r c A B) : Joined W d r c B A := by
  obtain ⟨k, hk, x, w⟩ := h; exact ⟨k, hk, by rw [x, Nat.xor_comm], w⟩

theorem more {c c' A B : Nat} (h : Joined W d r c A B) (le : c ≤ c') : Joined W d r c' A B := by
  obtain ⟨k, hk, x, w⟩ := h; exact ⟨k, hk, x, Nat.le_trans w le⟩

theorem step {e : Point × Point} (he : e ∈ steps d r) : Joined W d r (W.cost d e) (code d r e.1) (code d r e.2) :=
  ⟨[e], fun e' he' => by rw [List.mem_singleton.1 he']; exact he, by simp only [List.map_cons, List.map_nil, xors_cons, xors_nil, Nat.xor_zero]; rfl,
    by simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; omega⟩

/-- A step to the next level. -/
theorem forward (odd : d % 2 = 1) {P δ : Point} (hδ : δ ∈ kinds) (one : δ.1 = 1) (h : Here d r P) (h' : Here d r (shift P δ)) (low : P.1 < d) :
    Joined W d r (W.stage d P.1) (code d r P) (code d r (shift P δ)) := by
  refine (step (e := (P, shift P δ)) ((mem_steps odd).2 ⟨δ, hδ, rfl, h, h', low, .inl one⟩)).more ?_
  have up : (shift P δ).1 = P.1 + 1 := by show P.1 + δ.1 = _; rw [one]
  rw [Weights.cost, weight_shift, if_neg (by simp only [up]; omega)]
  simp only [Weights.heft, Weights.stage, Weights.ledge, one]
  split
  · exact Nat.le_refl _
  · refine Nat.add_le_add_right ?_ _
    unfold Weights.steep
    simp only [kinds, List.mem_cons, List.not_mem_nil, or_false] at hδ
    rcases hδ with rfl | rfl | rfl | rfl | rfl | rfl
    all_goals first | omega | cases one

/-- A step on the same level. -/
theorem aside (odd : d % 2 = 1) {P δ : Point} (hδ : δ ∈ kinds) (zero : δ.1 = 0) (h : Here d r P) (h' : Here d r (shift P δ)) (pos : 1 ≤ P.1) (low : P.1 < d) :
    Joined W d r (W.kind δ) (code d r P) (code d r (shift P δ)) := by
  refine (step (e := (P, shift P δ)) ((mem_steps odd).2 ⟨δ, hδ, rfl, h, h', low, .inr pos⟩)).more (Nat.le_of_eq ?_)
  have same : (shift P δ).1 = P.1 := by show P.1 + δ.1 = _; rw [zero, Nat.add_zero]
  rw [Weights.cost, weight_shift, if_pos (by simp only [same]), Weights.heft, zero, if_neg (by omega), Nat.add_zero]

/-- **One step for each level** leads to every place that is not too far. -/
theorem up (odd : d % 2 = 1) (m : Nat) : ∀ {P Q : Point}, Here d r P → Here d r Q → Q.1 = P.1 + m → P.2.1 ≤ Q.2.1 → Q.2.1 ≤ P.2.1 + m →
    P.2.2 ≤ Q.2.2 → Q.2.2 ≤ P.2.2 + m → Joined W d r (W.stages d P.1 m) (code d r P) (code d r Q) := by
  induction m with
  | zero =>
    intro P Q _ _ h a a' b b'
    have : Q = P := Prod.ext (by omega) (Prod.ext (by omega) (by omega))
    rw [this]; exact refl _
  | succ m ih =>
    intro P Q hP hQ h a a' b b'
    obtain ⟨l, x, y⟩ := P
    obtain ⟨l', x', y'⟩ := Q
    simp only [Here] at *
    -- the first step
    let α := if x' = x then 0 else if x' = x + m + 1 then 1 else if 2 * x = l then 1 else 0
    let β := if y' = y then 0 else if y' = y + m + 1 then 1 else α
    have hα : α = 0 ∨ α = 1 := by simp only [α]; split <;> (try split) <;> (try split) <;> simp
    have hβ : β = 0 ∨ β = 1 := by simp only [β]; split <;> (try split) <;> simp_all
    have kind : ((1, α, β) : Point) ∈ kinds := by rcases hα with h | h <;> rcases hβ with h' | h' <;> rw [h, h'] <;> decide
    have here : Here d r (l + 1, x + α, y + β) ∧ x + α ≤ x' ∧ x' ≤ x + α + m ∧ y + β ≤ y' ∧ y' ≤ y + β + m := by
      simp only [Here, β, α]
      split <;> (try split) <;> (try split) <;> (try split) <;> (try split) <;> (try split) <;> omega
    have first := forward (W := W) (r := r) odd kind rfl (P := (l, x, y)) (by simp only [Here]; omega) here.1 (by simp only; omega)
    exact first.trans (ih (P := (l + 1, x + α, y + β)) here.1 (by simp only; omega) (by simp only; omega) here.2.1 here.2.2.1 here.2.2.2.1 here.2.2.2.2)

/-- From the near side. -/
theorem near (odd : d % 2 = 1) {Q : Point} (h : Here d r Q) : Joined W d r (W.stages d 0 Q.1) (2 ^ (places d r).length) (code d r Q) := by
  obtain ⟨l, x, y⟩ := Q
  simp only [Here] at h
  exact up odd l (P := (0, x - (l + 1) / 2, y - (l + 1) / 2)) (Q := (l, x, y)) (by simp only [Here]; omega) (by simp only [Here]; omega) (by simp only; omega)
    (by simp only; omega) (by simp only; omega) (by simp only; omega) (by simp only; omega)

/-- To the far side. -/
theorem far (odd : d % 2 = 1) {P : Point} (h : Here d r P) : Joined W d r (W.stages d P.1 (d - P.1)) (code d r P) 0 := by
  obtain ⟨l, x, y⟩ := P
  simp only [Here] at h
  have := up (W := W) odd (d - l) (P := (l, x, y)) (Q := (d, x + (d - l + 1) / 2, y + (d - l + 1) / 2)) (by simp only [Here]; omega) (by simp only [Here]; omega) (by simp only; omega)
    (by simp only; omega) (by simp only; omega) (by simp only; omega) (by simp only; omega)
  rwa [show code d r (d, x + (d - l + 1) / 2, y + (d - l + 1) / 2) = 0 by rw [code, if_neg (by simp only; omega), if_pos (Nat.le_refl _)]] at this

end Joined

/-- **The gap from `P` to `Q`**: what it costs besides one step for each level.  Nothing, one step in time, or one step sideways; other gaps are not used. -/
def Weights.bridge (W : Weights) (P Q : Point) : Option Nat :=
  if P.2.1 ≤ Q.2.1 ∧ Q.2.1 ≤ P.2.1 + (Q.1 - P.1) then
    if P.2.2 ≤ Q.2.2 ∧ Q.2.2 ≤ P.2.2 + (Q.1 - P.1) then some 0
    else if Q.2.2 + 1 = P.2.2 ∨ Q.2.2 = P.2.2 + (Q.1 - P.1) + 1 then some (W.kind (0, 0, 1)) else none
  else if (Q.2.1 + 1 = P.2.1 ∨ Q.2.1 = P.2.1 + (Q.1 - P.1) + 1) ∧ P.2.2 ≤ Q.2.2 ∧ Q.2.2 ≤ P.2.2 + (Q.1 - P.1) then some (W.kind (0, 1, 0)) else none

theorem bridge_joins (odd : d % 2 = 1) {P Q : Point} (hP : Here d r P) (hQ : Here d r Q) (pos : 1 ≤ P.1) (low : P.1 < d) (le : P.1 ≤ Q.1) {x : Nat}
    (h : W.bridge P Q = some x) : Joined W d r (x + W.stages d P.1 (Q.1 - P.1)) (code d r P) (code d r Q) := by
  obtain ⟨l, a, b⟩ := P
  obtain ⟨l', a', b'⟩ := Q
  unfold Weights.bridge at h
  simp only at h pos low le ⊢
  obtain ⟨m, rfl⟩ : ∃ m, l' = l + m := ⟨l' - l, by omega⟩
  rw [Nat.add_sub_cancel_left] at h ⊢
  simp only [Here] at hP hQ
  -- one more step, and then up
  have go (R : Point) (z : Nat) (first : Joined W d r z (code d r (l, a, b)) (code d r (l, R.2.1, R.2.2))) (hR : Here d r (l, R.2.1, R.2.2))
      (h₁ : R.2.1 ≤ a') (h₂ : a' ≤ R.2.1 + m) (h₃ : R.2.2 ≤ b') (h₄ : b' ≤ R.2.2 + m) : Joined W d r (z + W.stages d l m) (code d r (l, a, b)) (code d r (l + m, a', b')) :=
    first.trans (Joined.up odd m (P := (l, R.2.1, R.2.2)) hR (by simp only [Here]; omega) rfl h₁ h₂ h₃ h₄)
  split at h
  · next ha =>
    split at h
    · next hb => cases h; exact go (l, a, b) 0 (.refl _) (by simp only [Here]; omega) ha.1 ha.2 hb.1 hb.2
    split at h
    · next hb =>
      cases h
      rcases hb with hb | hb
      · obtain rfl : b = b' + 1 := by omega
        have := Joined.aside (W := W) (r := r) odd (δ := (0, 0, 1)) (by decide) rfl (P := (l, a, b')) (by simp only [Here]; omega) (by simp only [shift, Here]; omega) pos low
        exact go (l, a, b') _ this.symm (by simp only [Here]; omega) ha.1 ha.2 (by simp only; omega) (by simp only; omega)
      · have := Joined.aside (W := W) (r := r) odd (δ := (0, 0, 1)) (by decide) rfl (P := (l, a, b)) (by simp only [Here]; omega) (by simp only [shift, Here]; omega) pos low
        exact go (l, a, b + 1) _ this (by simp only [Here]; omega) ha.1 ha.2 (by simp only; omega) (by simp only; omega)
    · cases h
  split at h
  · next ha hb =>
    cases h
    obtain ⟨hb, h₁, h₂⟩ := hb
    rcases hb with hb | hb
    · obtain rfl : a = a' + 1 := by omega
      have := Joined.aside (W := W) (r := r) odd (δ := (0, 1, 0)) (by decide) rfl (P := (l, a', b)) (by simp only [Here]; omega) (by simp only [shift, Here]; omega) pos low
      exact go (l, a', b) _ this.symm (by simp only [Here]; omega) (by simp only; omega) (by simp only; omega) h₁ h₂
    · have := Joined.aside (W := W) (r := r) odd (δ := (0, 1, 0)) (by decide) rfl (P := (l, a, b)) (by simp only [Here]; omega) (by simp only [shift, Here]; omega) pos low
      exact go (l, a + 1, b) _ this (by simp only [Here]; omega) (by simp only; omega) (by simp only; omega) h₁ h₂
  · cases h

/-! ## All gaps -/

/-- What the additional steps cost in all gaps after a place, or after the near side. -/
def Weights.gaps (W : Weights) : Option Point → List (Point × Point) → Option Nat
  | _, [] => some 0
  | o, e :: T => (o.elim (some 0) fun P => W.bridge P e.1).bind fun x => (W.gaps (some e.2) T).map (x + ·)

/-- The errors lead from a level to the next one, and each begins where the one before it ended, or on a higher level. -/
def Rising : Nat → List (Point × Point) → Prop
  | _, [] => True
  | l, e :: T => l ≤ e.1.1 ∧ e.2.1 = e.1.1 + 1 ∧ Rising e.2.1 T

/-- What the steps of `C'` cost on the levels of the errors, if they were not there. -/
def Weights.taken (W : Weights) (d : Nat) (T : List (Point × Point)) : Nat := (T.map fun e => W.stage d e.1.1).sum

/-- **For the errors `T` every lightest `C` has `L(C) ≠ L(T)`** (`sure_other`): the steps in the gaps weigh and climb less than the whole height. -/
def Weights.sure (W : Weights) (d : Nat) (T : List (Point × Point)) : Prop := ∃ x, W.gaps none T = some x ∧ x + W.stages d 0 d < W.height d d + W.taken d T

theorem gaps_joined (odd : d % 2 = 1) : ∀ {T : List (Point × Point)} {o : Option Point} {l x : Nat}, (∀ e ∈ T, e ∈ steps d r) → Rising l T →
    (∀ P ∈ o, Here d r P ∧ P.1 = l ∧ 1 ≤ l) → (o = none → l = 0) → l ≤ d → W.gaps o T = some x →
    ∃ c, Joined W d r c (o.elim (2 ^ (places d r).length) (code d r)) (xors (T.map (sign d r))) ∧ c + W.taken d T ≤ x + W.stages d l (d - l) := by
  intro T
  induction T with
  | nil =>
    intro o l x _ _ ho hn hl h
    refine ⟨W.stages d l (d - l), ?_, by simp [Weights.taken]⟩
    cases o with
    | none =>
      obtain rfl := hn rfl
      have here : Here d r (d, (d + 1) / 2, (d + 1) / 2) := by simp only [Here]; omega
      have := Joined.near (W := W) (r := r) odd here
      rwa [show code d r (d, (d + 1) / 2, (d + 1) / 2) = 0 by rw [code, if_neg (by simp only; omega), if_pos (Nat.le_refl _)]] at this
    | some P =>
      obtain ⟨here, rfl, _⟩ := ho P rfl
      exact Joined.far odd here
  | cons e T ih =>
    intro o l x all rise ho hn hl h
    obtain ⟨le, up, rise⟩ := rise
    obtain ⟨he, all⟩ := List.forall_mem_cons.1 all
    obtain ⟨δ, -, -, h₁, h₂, low, -⟩ := (mem_steps odd).1 he
    simp only [Weights.gaps, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
    obtain ⟨y, hy, z, hz, rfl⟩ := h
    obtain ⟨c, joined, small⟩ := ih (o := some e.2) (l := e.2.1) all rise (fun P hP => by cases hP; exact ⟨h₂, rfl, by omega⟩) nofun (by omega) hz
    -- the first gap
    have first : Joined W d r (y + W.stages d l (e.1.1 - l)) (o.elim (2 ^ (places d r).length) (code d r)) (code d r e.1) := by
      cases o with
      | none =>
        obtain rfl := hn rfl
        obtain rfl : 0 = y := Option.some.inj hy
        rw [Nat.zero_add]; exact Joined.near odd h₁
      | some P =>
        obtain ⟨here, rfl, pos⟩ := ho P rfl
        exact bridge_joins odd here h₁ pos (by omega) le hy
    refine ⟨y + W.stages d l (e.1.1 - l) + c, ?_, ?_⟩
    · -- the error itself is not one of the steps
      obtain ⟨k, hk, a, b⟩ := first
      obtain ⟨k', hk', a', b'⟩ := joined
      refine ⟨k ++ k', fun g hg => (List.mem_append.1 hg).elim (hk g) (hk' g), ?_, by rw [List.map_append, List.sum_append]; omega⟩
      rw [List.map_append, xors_append, a, a', List.map_cons, xors_cons]
      simp only [Option.elim_some, sign]
      generalize xors _ = t
      simp only [Nat.xor_assoc]
    · have whole : W.stages d l (d - l) = W.stages d l (e.1.1 - l) + (W.stage d e.1.1 + W.stages d e.2.1 (d - e.2.1)) := by
        rw [show d - l = (e.1.1 - l) + ((d - e.2.1) + 1) by omega, stages_add, show l + (e.1.1 - l) = e.1.1 by omega, Weights.stages, up]
      rw [whole]
      simp only [Weights.taken, List.map_cons, List.sum_cons] at small ⊢; omega

/-- **Every lightest correction of such errors has `L(C) ≠ L(T)`.** -/
theorem sure_other (good : W.Good) (odd : d % 2 = 1) (hd : 2 ≤ d) {T : List (Point × Point)} (all : ∀ e ∈ T, e ∈ steps d r) (rise : Rising 0 T) (sure : W.sure d T)
    {x : Choice} (best : (heavy W d r).graph.Best (xors (T.map (sign d r)) % 2 ^ (net d r).n) x) :
    (heavy W d r).graph.observables x ≠ xors (T.map (sign d r)) / 2 ^ (net d r).n := by
  obtain ⟨y, h, small⟩ := sure
  obtain ⟨c, ⟨k, hk, seen, cost⟩, le⟩ := gaps_joined (r := r) (o := none) odd all rise nofun (fun _ => rfl) (Nat.zero_le _) h
  exact cut_steps good odd hd hk (by rw [Nat.sub_zero] at le; omega) (seen.trans (Nat.xor_comm _ _)) best

end LerProof.Memory
