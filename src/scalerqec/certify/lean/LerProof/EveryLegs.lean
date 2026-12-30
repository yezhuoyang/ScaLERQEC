import LerProof.EveryBridge
import LerProof.EveryWords
/-!
# From a set of errors to its curve

The errors `T` go up, one level each, and each gap between two of them is closed by one step for each level and at most one additional step, which comes directly after an error.
Together these are a `Trail` from side to side.  Here it is made from `T` (`trail_of`).
-/
namespace LerProof.Memory.Ways
open DecoderProof

variable {W : Weights} {d r : Nat}

/-! ## Trails -/

/-- One step up: its two ends, and whether it is an error. -/
abbrev Leg := Point × Point × Bool
/-- An additional step: its level and its two ends. -/
abbrev Hop := Nat × Point × Point

/-- Two places are the ends of a step, in one of the two orders. -/
def Beside (d r : Nat) (P Q : Point) : Prop := (P, Q) ∈ steps d r ∨ (Q, P) ∈ steps d r

/-- The number of the step between two places. -/
def link (d r : Nat) (P Q : Point) : Nat := if (P, Q) ∈ steps d r then index d r (P, Q) else index d r (Q, P)

/-- **A way from the place `P` on level `l` to the far side**: `S` has one step for each level, and `X` the additional steps. -/
inductive Trail (d r : Nat) : Nat → Point → List Leg → List Hop → Prop
  | stop {l : Nat} {P : Point} : l = d → Trail d r l P [] []
  | up {l : Nat} {P Q : Point} {b : Bool} {S : List Leg} {X : List Hop} : (P, Q) ∈ steps d r → P.1 = l → Q.1 = l + 1 → Trail d r (l + 1) Q S X → Trail d r l P ((P, Q, b) :: S) X
  | turn {l : Nat} {P R Q : Point} {b : Bool} {S : List Leg} {X : List Hop} : 1 ≤ l → P.1 = l → Beside d r P R → R.1 = l → (R, Q) ∈ steps d r → Q.1 = l + 1 →
      Trail d r (l + 1) Q S X → Trail d r l P ((R, Q, b) :: S) ((l, P, R) :: X)

/-- The errors of a trail. -/
def marked (S : List Leg) : List (Point × Point) := (S.filter (·.2.2)).map fun s => (s.1, s.2.1)

namespace Trail
variable {l : Nat} {P : Point} {S : List Leg} {X : List Hop}

theorem length (t : Trail d r l P S X) : S.length + l = d := by
  induction t with
  | stop h => simpa using h
  | up _ _ _ _ ih => rw [List.length_cons]; omega
  | turn _ _ _ _ _ _ _ ih => rw [List.length_cons]; omega

private theorem next {k l : Nat} (h : l + 1 ≤ k) (a : Leg) (S : List Leg) : (a :: S).getD (k - l) default = S.getD (k - (l + 1)) default := by
  rw [show k - l = k - (l + 1) + 1 by omega, List.getD_cons_succ]

/-- The step over each level. -/
theorem step_at (t : Trail d r l P S X) : ∀ k, l ≤ k → k < d →
    ((S.getD (k - l) default).1, (S.getD (k - l) default).2.1) ∈ steps d r ∧ (S.getD (k - l) default).1.1 = k ∧ (S.getD (k - l) default).2.1.1 = k + 1 := by
  induction t with
  | stop h => intro k h₁ h₂; omega
  | @up l P Q b S X mem low high _ ih =>
    intro k h₁ h₂
    by_cases e : k = l
    · subst e; rw [Nat.sub_self, List.getD_cons_zero]; exact ⟨mem, low, high⟩
    · rw [next (by omega)]; exact ih k (by omega) h₂
  | @turn l P R Q b S X _ _ _ low mem high _ ih =>
    intro k h₁ h₂
    by_cases e : k = l
    · subst e; rw [Nat.sub_self, List.getD_cons_zero]; exact ⟨mem, low, high⟩
    · rw [next (by omega)]; exact ih k (by omega) h₂

/-- The additional steps. -/
theorem hops (t : Trail d r l P S X) : ∀ x ∈ X, l ≤ x.1 ∧ 1 ≤ x.1 ∧ x.1 < d ∧ x.2.1.1 = x.1 ∧ x.2.2.1 = x.1 ∧ Beside d r x.2.1 x.2.2 ∧ x.2.2 = (S.getD (x.1 - l) default).1 ∧
    (x.1 = l → x.2.1 = P) ∧ (l < x.1 → x.2.1 = (S.getD (x.1 - 1 - l) default).2.1) := by
  induction t with
  | stop h => nofun
  | @up l P Q b S X mem low high t ih =>
    intro x hx
    obtain ⟨a, b, c, e, f, g, h, i, j⟩ := ih x hx
    refine ⟨by omega, b, c, e, f, g, by rw [next (by omega)]; exact h, fun e => by omega, fun _ => ?_⟩
    by_cases e : x.1 = l + 1
    · rw [i e, e, Nat.add_sub_cancel, Nat.sub_self, List.getD_cons_zero]
    · rw [next (by omega)]; exact j (by omega)
  | @turn l P R Q b S X pos at₁ beside at₂ mem high t ih =>
    intro x hx
    rcases List.mem_cons.1 hx with rfl | hx
    · have := t.length
      exact ⟨Nat.le_refl _, pos, by simp only; omega, at₁, at₂, beside, by simp, fun _ => rfl, fun h => absurd h (Nat.lt_irrefl _)⟩
    obtain ⟨a, b, c, e, f, g, h, i, j⟩ := ih x hx
    refine ⟨by omega, b, c, e, f, g, by rw [next (by omega)]; exact h, fun e => by omega, fun _ => ?_⟩
    by_cases e : x.1 = l + 1
    · rw [i e, e, Nat.add_sub_cancel, Nat.sub_self, List.getD_cons_zero]
    · rw [next (by omega)]; exact j (by omega)

theorem start (t : Trail d r l P S X) (hl : l < d) : P = (S.getD 0 default).1 ∨ (l, P, (S.getD 0 default).1) ∈ X := by
  cases t with
  | stop h => omega
  | up => exact .inl rfl
  | turn => exact .inr List.mem_cons_self

/-- Each step begins where the one before it ends, or after an additional step. -/
theorem joined (t : Trail d r l P S X) : ∀ k, l ≤ k → k + 1 < d → (S.getD (k - l) default).2.1 = (S.getD (k + 1 - l) default).1 ∨
    (k + 1, (S.getD (k - l) default).2.1, (S.getD (k + 1 - l) default).1) ∈ X := by
  induction t with
  | stop h => intro k h₁ h₂; omega
  | @up l P Q b S X mem low high t ih =>
    intro k h₁ h₂
    rw [next (show l + 1 ≤ k + 1 by omega)]
    by_cases e : k = l
    · subst e; rw [Nat.sub_self, List.getD_cons_zero, Nat.sub_self]; exact t.start h₂
    · rw [next (show l + 1 ≤ k by omega)]; exact ih k (by omega) h₂
  | @turn l P R Q b S X _ _ _ low mem high t ih =>
    intro k h₁ h₂
    rw [next (show l + 1 ≤ k + 1 by omega)]
    by_cases e : k = l
    · subst e; rw [Nat.sub_self, List.getD_cons_zero, Nat.sub_self]; exact (t.start h₂).imp id (List.mem_cons_of_mem _)
    · rw [next (show l + 1 ≤ k by omega)]; exact (ih k (by omega) h₂).imp id (List.mem_cons_of_mem _)

/-- The errors, level for level. -/
theorem marked_eq (t : Trail d r l P S X) : marked S = ((List.range' l (d - l)).filter fun k => (S.getD (k - l) default).2.2).map fun k => ((S.getD (k - l) default).1, (S.getD (k - l) default).2.1) := by
  have cons {l : Nat} (hl : l < d) (s : Leg) (S : List Leg)
      (ih : marked S = ((List.range' (l + 1) (d - (l + 1))).filter fun k => (S.getD (k - (l + 1)) default).2.2).map fun k => ((S.getD (k - (l + 1)) default).1, (S.getD (k - (l + 1)) default).2.1)) :
      marked (s :: S) = ((List.range' l (d - l)).filter fun k => ((s :: S).getD (k - l) default).2.2).map fun k => (((s :: S).getD (k - l) default).1, ((s :: S).getD (k - l) default).2.1) := by
    have rest : ((List.range' (l + 1) (d - (l + 1))).filter fun k => ((s :: S).getD (k - l) default).2.2).map (fun k => (((s :: S).getD (k - l) default).1, ((s :: S).getD (k - l) default).2.1)) = marked S := by
      rw [ih, List.filter_congr (q := fun k => (S.getD (k - (l + 1)) default).2.2) fun k hk => by rw [next (List.mem_range'_1.1 hk).1]]
      exact List.map_congr_left fun k hk => by rw [next (List.mem_range'_1.1 (List.mem_filter.1 hk).1).1]
    rw [show d - l = d - (l + 1) + 1 by omega, List.range'_succ, List.filter_cons, Nat.sub_self, List.getD_cons_zero]
    unfold marked at rest ⊢
    rw [List.filter_cons]
    split
    · rw [List.map_cons, List.map_cons, rest, Nat.sub_self, List.getD_cons_zero]
    · rw [rest]
  induction t with
  | stop h => subst h; rw [Nat.sub_self]; rfl
  | up _ _ _ t ih => have := t.length; exact cons (by omega) _ _ ih
  | turn _ _ _ _ _ _ t ih => have := t.length; exact cons (by omega) _ _ ih

/-- The sum of `2 ^ l` over the levels of the errors knows which levels these are. -/
theorem mask_bit (t : Trail d r l P S X) : ∃ m, nsum (marked S) (fun e => 2 ^ e.1.1) = 2 ^ l * m ∧ ∀ i, m.testBit i = (S.getD i default).2.2 := by
  have cons {l : Nat} {R Q : Point} {b : Bool} {S : List Leg} (low : R.1 = l) (ih : ∃ m, nsum (marked S) (fun e => 2 ^ e.1.1) = 2 ^ (l + 1) * m ∧ ∀ i, m.testBit i = (S.getD i default).2.2) :
      ∃ m, nsum (marked ((R, Q, b) :: S)) (fun e => 2 ^ e.1.1) = 2 ^ l * m ∧ ∀ i, m.testBit i = (((R, Q, b) :: S).getD i default).2.2 := by
    obtain ⟨m, sum, bits⟩ := ih
    have value : nsum (marked ((R, Q, b) :: S)) (fun e => 2 ^ e.1.1) = 2 ^ l * (b.toNat + 2 * m) := by
      unfold marked at sum ⊢
      rw [List.filter_cons]
      cases b with
      | true => simp only [if_true, List.map_cons, nsum_cons, sum, low, Bool.toNat_true, Nat.mul_add, Nat.pow_succ]; grind
      | false => simp only [Bool.false_eq_true, if_false, sum, Bool.toNat_false, Nat.zero_add, Nat.pow_succ]; grind
    refine ⟨_, value, fun i => ?_⟩
    cases i with
    | zero => rw [List.getD_cons_zero, Nat.testBit_zero]; cases b <;> simp <;> omega
    | succ i => rw [List.getD_cons_succ, ← bits i, Nat.testBit_succ]; congr 1; cases b <;> simp <;> omega
  induction t with
  | stop h => exact ⟨0, by simp [marked], fun i => by rw [Nat.zero_testBit, List.getD_nil]; rfl⟩
  | up _ low _ _ ih => exact cons low ih
  | turn _ _ _ low _ _ _ ih => exact cons low ih

/-- An additional step first, if there is none on this level. -/
theorem beside (t : Trail d r l P S X) (hl : l < d) (pos : 1 ≤ l) (none : ∀ x ∈ X, x.1 ≠ l) {R : Point} (hR : R.1 = l) (h : Beside d r R P) : Trail d r l R S ((l, R, P) :: X) := by
  cases t with
  | stop h => omega
  | up mem low high t => exact .turn pos hR h low mem high t
  | turn => exact absurd rfl (none _ List.mem_cons_self)
end Trail

/-! ## The trail of a set of errors -/

theorem step_up (odd : d % 2 = 1) {P : Point} {α β : Nat} (hα : α ≤ 1) (hβ : β ≤ 1) (h : Here d r P) (h' : Here d r (P.1 + 1, P.2.1 + α, P.2.2 + β)) (low : P.1 < d) :
    (P, ((P.1 + 1, P.2.1 + α, P.2.2 + β) : Point)) ∈ steps d r := by
  refine (mem_steps odd).2 ⟨(1, α, β), ?_, rfl, h, h', low, .inl rfl⟩
  have a : α = 0 ∨ α = 1 := by omega
  have b : β = 0 ∨ β = 1 := by omega
  rcases a with rfl | rfl <;> rcases b with rfl | rfl <;> decide

/-- **One step for each level** leads to every place that is not too far. -/
theorem ascend (odd : d % 2 = 1) (m : Nat) : ∀ {P Q : Point} {S : List Leg} {X : List Hop}, Here d r P → Here d r Q → Q.1 = P.1 + m → P.2.1 ≤ Q.2.1 → Q.2.1 ≤ P.2.1 + m →
    P.2.2 ≤ Q.2.2 → Q.2.2 ≤ P.2.2 + m → Trail d r Q.1 Q S X → ∃ S', Trail d r P.1 P S' X ∧ marked S' = marked S := by
  induction m with
  | zero =>
    intro P Q S X _ _ h a a' b b' t
    have : Q = P := Prod.ext (by omega) (Prod.ext (by omega) (by omega))
    subst this; exact ⟨S, t, rfl⟩
  | succ m ih =>
    intro P Q S X hP hQ h a a' b b' t
    obtain ⟨l, x, y⟩ := P
    obtain ⟨l', x', y'⟩ := Q
    simp only [Here] at *
    -- the first step
    let α := if x' = x then 0 else if x' = x + m + 1 then 1 else if 2 * x = l then 1 else 0
    let β := if y' = y then 0 else if y' = y + m + 1 then 1 else α
    have hα : α ≤ 1 := by simp only [α]; split <;> (try split) <;> (try split) <;> omega
    have hβ : β ≤ 1 := by simp only [β]; split <;> (try split) <;> omega
    have here : Here d r (l + 1, x + α, y + β) ∧ x + α ≤ x' ∧ x' ≤ x + α + m ∧ y + β ≤ y' ∧ y' ≤ y + β + m := by
      simp only [Here, β, α]
      split <;> (try split) <;> (try split) <;> (try split) <;> (try split) <;> (try split) <;> omega
    have first := step_up (r := r) odd hα hβ (P := (l, x, y)) (by simp only [Here]; omega) here.1 (by simp only; omega)
    obtain ⟨S', t', same⟩ := ih (P := (l + 1, x + α, y + β)) (Q := (l', x', y')) here.1 (by simp only; omega) (by simp only; omega) here.2.1 here.2.2.1 here.2.2.2.1 here.2.2.2.2 t
    exact ⟨_, .up (b := false) first rfl rfl t', by unfold marked at same ⊢; simpa using same⟩

theorem beside_time (odd : d % 2 = 1) {l u v : Nat} (h : Here d r (l, u, v)) (h' : Here d r (l, u, v + 1)) (pos : 1 ≤ l) (low : l < d) : (((l, u, v) : Point), ((l, u, v + 1) : Point)) ∈ steps d r :=
  (mem_steps odd).2 ⟨(0, 0, 1), by decide, rfl, h, h', low, .inr pos⟩

theorem beside_aside (odd : d % 2 = 1) {l u v : Nat} (h : Here d r (l, u, v)) (h' : Here d r (l, u + 1, v)) (pos : 1 ≤ l) (low : l < d) : (((l, u, v) : Point), ((l, u + 1, v) : Point)) ∈ steps d r :=
  (mem_steps odd).2 ⟨(0, 1, 0), by decide, rfl, h, h', low, .inr pos⟩

/-- What an additional step weighs. -/
def _root_.LerProof.Memory.Weights.extra (W : Weights) (P Q : Point) : Nat := if P.2.1 = Q.2.1 then W.kind (0, 0, 1) else W.kind (0, 1, 0)

/-- **The gap between two places as a trail.** -/
theorem bridge_trail (odd : d % 2 = 1) {P Q : Point} (hP : Here d r P) (hQ : Here d r Q) (pos : 1 ≤ P.1) (low : P.1 < d) (le : P.1 ≤ Q.1) {y : Nat} (h : W.bridge P Q = some y)
    {S : List Leg} {X : List Hop} (t : Trail d r Q.1 Q S X) (none : ∀ x ∈ X, Q.1 < x.1) :
    ∃ S' X', Trail d r P.1 P S' X' ∧ marked S' = marked S ∧ (y = 0 ∧ X' = X ∨ ∃ R, X' = (P.1, P, R) :: X ∧ W.extra P R = y) := by
  obtain ⟨l, a, b⟩ := P
  obtain ⟨l', a', b'⟩ := Q
  unfold Weights.bridge at h
  simp only at h pos low le ⊢
  obtain ⟨m, rfl⟩ : ∃ m, l' = l + m := ⟨l' - l, by omega⟩
  rw [Nat.add_sub_cancel_left] at h
  simp only [Here] at hP hQ
  -- one more step, and then up
  have go (R : Point) (first : Beside d r (l, a, b) R) (hR : Here d r R) (at_ : R.1 = l) (h₁ : R.2.1 ≤ a') (h₂ : a' ≤ R.2.1 + m) (h₃ : R.2.2 ≤ b') (h₄ : b' ≤ R.2.2 + m) :
      ∃ S', Trail d r l (l, a, b) S' ((l, (l, a, b), R) :: X) ∧ marked S' = marked S := by
    obtain ⟨S', t', same⟩ := ascend odd m hR (Q := (l + m, a', b')) (by simp only [Here]; omega) (by simp only; omega) h₁ h₂ h₃ h₄ t
    subst at_
    exact ⟨S', t'.beside low pos (fun x hx => by have := none x hx; simp only at this; omega) rfl first, same⟩
  split at h
  · next ha =>
    split at h
    · next hb =>
      cases h
      obtain ⟨S', t', same⟩ := ascend (P := (l, a, b)) odd m (by simp only [Here]; omega) (Q := (l + m, a', b')) (by simp only [Here]; omega) rfl ha.1 ha.2 hb.1 hb.2 t
      exact ⟨S', X, t', same, .inl ⟨rfl, rfl⟩⟩
    split at h
    · next hb =>
      cases h
      rcases hb with hb | hb
      · obtain rfl : b = b' + 1 := by omega
        obtain ⟨S', t', same⟩ := go (l, a, b') (.inr (beside_time odd (by simp only [Here]; omega) (by simp only [Here]; omega) pos low)) (by simp only [Here]; omega) rfl ha.1 ha.2 (by simp only; omega) (by simp only; omega)
        exact ⟨S', _, t', same, .inr ⟨_, rfl, if_pos rfl⟩⟩
      · obtain ⟨S', t', same⟩ := go (l, a, b + 1) (.inl (beside_time odd (by simp only [Here]; omega) (by simp only [Here]; omega) pos low)) (by simp only [Here]; omega) rfl ha.1 ha.2 (by simp only; omega) (by simp only; omega)
        exact ⟨S', _, t', same, .inr ⟨_, rfl, if_pos rfl⟩⟩
    · cases h
  split at h
  · next ha hb =>
    cases h
    obtain ⟨hb, h₁, h₂⟩ := hb
    rcases hb with hb | hb
    · obtain rfl : a = a' + 1 := by omega
      obtain ⟨S', t', same⟩ := go (l, a', b) (.inr (beside_aside odd (by simp only [Here]; omega) (by simp only [Here]; omega) pos low)) (by simp only [Here]; omega) rfl (by simp only; omega) (by simp only; omega) h₁ h₂
      exact ⟨S', _, t', same, .inr ⟨_, rfl, if_neg (by simp only; omega)⟩⟩
    · obtain ⟨S', t', same⟩ := go (l, a + 1, b) (.inl (beside_aside odd (by simp only [Here]; omega) (by simp only [Here]; omega) pos low)) (by simp only [Here]; omega) rfl (by simp only; omega) (by simp only; omega) h₁ h₂
      exact ⟨S', _, t', same, .inr ⟨_, rfl, if_neg (by simp only; omega)⟩⟩
  · cases h

/-- The last of the additional steps, or what was there. -/
def lastHop (W : Weights) (s : Nat × Nat) (X : List Hop) : Nat × Nat := X.foldl (fun _ x => (x.1, W.extra x.2.1 x.2.2)) s

/-- **Errors that go on from a place** have a trail. -/
theorem trail_from (odd : d % 2 = 1) (some₀ : 0 < W.kind (0, 0, 1) ∧ 0 < W.kind (0, 1, 0)) : ∀ {T : List (Point × Point)} {P : Point} {x : Nat} (s : Spell), (∀ e ∈ T, e ∈ steps d r) → Rising P.1 T → Here d r P → 1 ≤ P.1 →
    W.gaps (some P) T = some x → ∃ S X, Trail d r P.1 P S X ∧ marked S = T ∧ nsum X (fun x => W.extra x.2.1 x.2.2) = x ∧ (spell W s (some P) T).2 = lastHop W s.2 X := by
  intro T
  induction T with
  | nil =>
    intro P x s _ _ here _ h
    obtain rfl : 0 = x := Option.some.inj h
    obtain ⟨l, a, b⟩ := P
    simp only [Here] at here
    obtain ⟨S, t, same⟩ := ascend (r := r) odd (d - l) (P := (l, a, b)) (Q := (d, a + (d - l + 1) / 2, b + (d - l + 1) / 2)) (by simp only [Here]; omega) (by simp only [Here]; omega) (by simp only; omega)
      (by simp only; omega) (by simp only; omega) (by simp only; omega) (by simp only; omega) (.stop rfl)
    exact ⟨S, [], t, same, rfl, rfl⟩
  | cons e T ih =>
    intro P x s all rise here pos h
    obtain ⟨le, up, rise⟩ := rise
    obtain ⟨he, all⟩ := List.forall_mem_cons.1 all
    obtain ⟨δ, -, -, h₁, h₂, low, -⟩ := (mem_steps odd).1 he
    simp only [Weights.gaps, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
    obtain ⟨y, hy, z, hz, rfl⟩ := h
    have hop : W.hop (some P) e.1 = some y := hy
    obtain ⟨S, X, t, same, sum, last⟩ := ih (P := e.2) (noted s P.1 y e.1.1) all rise h₂ (by omega) hz
    rw [up] at t
    have t := Trail.up (b := true) he rfl up t
    obtain ⟨S', X', t', same', turn⟩ := bridge_trail odd here h₁ pos (by omega) le hy t fun x hx => by have := (Trail.hops ‹Trail d r (e.1.1 + 1) e.2 S X› x hx).1; omega
    refine ⟨S', X', t', same'.trans ?_, ?_, ?_⟩
    · unfold marked at same ⊢; simpa using same
    · rcases turn with ⟨rfl, rfl⟩ | ⟨R, rfl, rfl⟩
      · rw [sum, Nat.zero_add]
      · rw [nsum_cons, sum]
    · rw [spell, hop]
      simp only [Option.elim_some, Option.getD_some]
      rw [last]
      rcases turn with ⟨rfl, rfl⟩ | ⟨R, rfl, rfl⟩
      · rw [noted, if_pos rfl]
      · have : W.extra P R ≠ 0 := by unfold Weights.extra; split <;> omega
        rw [noted, if_neg this]; rfl

/-- **A set of errors as a trail from side to side.** -/
theorem trail_of (odd : d % 2 = 1) (some₀ : 0 < W.kind (0, 0, 1) ∧ 0 < W.kind (0, 1, 0)) {T : List (Point × Point)} (ne : T ≠ []) {x : Nat} (all : ∀ e ∈ T, e ∈ steps d r) (rise : Rising 0 T)
    (h : W.gaps none T = some x) : ∃ P S X, Trail d r 0 P S X ∧ marked S = T ∧ nsum X (fun x => W.extra x.2.1 x.2.2) = x ∧ (spell W (0, 0, 0) none T).2 = lastHop W (0, 0) X := by
  cases T with
  | nil => exact absurd rfl ne
  | cons e T =>
    obtain ⟨-, up, rise⟩ := rise
    obtain ⟨he, all⟩ := List.forall_mem_cons.1 all
    obtain ⟨δ, -, -, h₁, h₂, low, -⟩ := (mem_steps odd).1 he
    simp only [Weights.gaps, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
    obtain ⟨y, hy, z, hz, rfl⟩ := h
    obtain rfl : 0 = y := Option.some.inj hy
    obtain ⟨S, X, t, same, sum, last⟩ := trail_from (W := W) odd some₀ (P := e.2) (2 ^ e.1.1, 0, 0) all rise h₂ (by omega) hz
    rw [up] at t
    have t := Trail.up (b := true) he rfl up t
    obtain ⟨⟨l, a, b⟩, Q⟩ := e
    simp only [Here] at h₁
    obtain ⟨S', t', same'⟩ := ascend (r := r) odd l (P := (0, a - (l + 1) / 2, b - (l + 1) / 2)) (Q := (l, a, b)) (by simp only [Here]; omega) (by simp only [Here]; omega) (by simp only; omega)
      (by simp only; omega) (by simp only; omega) (by simp only; omega) (by simp only; omega) t
    refine ⟨_, S', X, t', same'.trans ?_, by rw [sum, Nat.zero_add], ?_⟩
    · unfold marked at same ⊢; simpa using same
    · rw [← last]
      show (spell W (noted (0, 0, 0) 0 0 l) (some Q) T).2 = _
      rw [noted, if_pos rfl, Nat.zero_add]

/-- The levels of the errors in the word. -/
theorem spell_mask : ∀ (T : List (Point × Point)) (s : Spell) (o : Option Point), (spell W s o T).1 = s.1 + nsum T fun e => 2 ^ e.1.1
  | [], _, _ => rfl
  | e :: T, s, o => by rw [spell, spell_mask T, nsum_cons, noted]; simp only; omega

end LerProof.Memory.Ways
