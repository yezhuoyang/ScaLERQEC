import LerProof.EveryTrace
import LerProof.EveryShore
/-!
# The places of a curve

Two places of a trail are displaced from each other by at most one column and one layer for each level between them, but for the additional step (`Stands.apart`).
-/
namespace LerProof.Memory.Ways
open DecoderProof

variable {W : Weights} {d r : Nat} {P : Point} {S : List Leg} {X : List Hop}

/-- A place of the trail on level `l`: where the step from it begins, or where the step to it ends. -/
def Stands (S : List Leg) (l : Nat) (Q : Point) : Prop := Q = (S.getD l default).1 ∨ Q = (S.getD (l - 1) default).2.1

namespace Trail

/-- The way of a trail: `v` is the level of the additional step and `J` where it goes, `m` and `m'` how far the steps up go. -/
theorem drift (t : Trail d r 0 P S X) (few : X.length ≤ 1) (odd : d % 2 = 1) : ∃ (v : Nat) (J J' : Int), (J = 0 ∧ -1 ≤ J' ∧ J' ≤ 1 ∨ J' = 0 ∧ -1 ≤ J ∧ J ≤ 1) ∧
    (∀ l, 1 ≤ l → l < d → ((S.getD l default).1.2.1 : Int) = (S.getD (l - 1) default).2.1.2.1 + (if l = v then J else 0) ∧
      ((S.getD l default).1.2.2 : Int) = (S.getD (l - 1) default).2.1.2.2 + if l = v then J' else 0) ∧
    ∀ a n, a + n < d → ∃ m m' : Nat, m ≤ n ∧ m' ≤ n ∧ ((S.getD (a + n) default).1.2.1 : Int) = (S.getD a default).1.2.1 + m + (if a < v ∧ v ≤ a + n then J else 0) ∧
      ((S.getD (a + n) default).1.2.2 : Int) = (S.getD a default).1.2.2 + m' + if a < v ∧ v ≤ a + n then J' else 0 := by
  -- the additional step
  obtain ⟨v, J, J', small, jump⟩ : ∃ (v : Nat) (J J' : Int), (J = 0 ∧ -1 ≤ J' ∧ J' ≤ 1 ∨ J' = 0 ∧ -1 ≤ J ∧ J ≤ 1) ∧
      ∀ l, 1 ≤ l → l < d → ((S.getD l default).1.2.1 : Int) = (S.getD (l - 1) default).2.1.2.1 + (if l = v then J else 0) ∧
        ((S.getD l default).1.2.2 : Int) = (S.getD (l - 1) default).2.1.2.2 + if l = v then J' else 0 := by
    have link (l : Nat) (h₁ : 1 ≤ l) (h₂ : l < d) : (S.getD (l - 1) default).2.1 = (S.getD l default).1 ∨ (l, (S.getD (l - 1) default).2.1, (S.getD l default).1) ∈ X := by
      have := t.joined (l - 1) (Nat.zero_le _) (by omega)
      simpa only [Nat.sub_zero, Nat.sub_add_cancel h₁] using this
    match X, few with
    | [], _ =>
      refine ⟨0, 0, 0, by omega, fun l h₁ h₂ => ?_⟩
      rcases link l h₁ h₂ with e | mem
      · rw [e]; simp
      · cases mem
    | [x], _ =>
      obtain ⟨-, pos, low, one, two, beside, second, -, first⟩ := t.hops x List.mem_cons_self
      have first := first (by omega)
      simp only [Nat.sub_zero] at first second
      have jump : ∃ J J' : Int, (J = 0 ∧ -1 ≤ J' ∧ J' ≤ 1 ∨ J' = 0 ∧ -1 ≤ J ∧ J ≤ 1) ∧ (x.2.2.2.1 : Int) = x.2.1.2.1 + J ∧ (x.2.2.2.2 : Int) = x.2.1.2.2 + J' := by
        have go {Q R : Point} (h : (Q, R) ∈ steps d r) (same : Q.1 = R.1) : (R.2.1 = Q.2.1 ∧ R.2.2 = Q.2.2 + 1) ∨ (R.2.1 = Q.2.1 + 1 ∧ R.2.2 = Q.2.2) := by
          obtain ⟨δ, hδ, h, _⟩ := (mem_steps odd).1 h
          simp only at h
          subst h
          simp only [shift] at same ⊢
          have zero : δ.1 = 0 := by omega
          simp only [kinds, List.mem_cons, List.not_mem_nil, or_false] at hδ
          rcases hδ with rfl | rfl | rfl | rfl | rfl | rfl <;> first | (exact absurd zero (by decide)) | simp
        refine ⟨(x.2.2.2.1 : Int) - x.2.1.2.1, (x.2.2.2.2 : Int) - x.2.1.2.2, ?_, by omega, by omega⟩
        rcases beside with h | h
        · have := go h (one.trans two.symm); omega
        · have := go h (two.trans one.symm); omega
      obtain ⟨J, J', small, e, e'⟩ := jump
      refine ⟨x.1, J, J', small, fun l h₁ h₂ => ?_⟩
      by_cases h : l = x.1
      · subst h; rw [if_pos rfl, if_pos rfl, ← first, ← second]; exact ⟨e, e'⟩
      · rw [if_neg h, if_neg h]
        rcases link l h₁ h₂ with e | mem
        · rw [e]; simp
        · exact absurd (congrArg Prod.fst (List.mem_singleton.1 mem)) h
    | _ :: _ :: _, few => exact absurd few (by simp)
  refine ⟨v, J, J', small, jump, fun a n => ?_⟩
  induction n with
  | zero => intro _; exact ⟨0, 0, by omega, by omega, by rw [Nat.add_zero, if_neg (by omega)]; simp, by rw [Nat.add_zero, if_neg (by omega)]; simp⟩
  | succ n ih =>
    intro hn
    obtain ⟨m, m', le, le', e, e'⟩ := ih (by omega)
    obtain ⟨up, _, _⟩ := t.first_level (show a + n < d by omega)
    obtain ⟨g, g'⟩ := jump (a + n + 1) (by omega) hn
    rw [Nat.add_sub_cancel] at g g'
    obtain ⟨δ, hδ, h, _⟩ := (mem_steps odd).1 up
    have h₁ : (S.getD (a + n) default).2.1.2.1 = (S.getD (a + n) default).1.2.1 + δ.2.1 := congrArg (·.2.1) h
    have h₂ : (S.getD (a + n) default).2.1.2.2 = (S.getD (a + n) default).1.2.2 + δ.2.2 := congrArg (·.2.2) h
    have one := (by decide : ∀ δ ∈ kinds, δ.2.1 ≤ 1 ∧ δ.2.2 ≤ 1) δ hδ
    refine ⟨m + δ.2.1, m' + δ.2.2, by omega, by omega, ?_, ?_⟩
    · rw [← Nat.add_assoc, g, h₁]
      by_cases c : a + n + 1 = v
      · rw [if_pos c, if_pos (by omega)]; rw [if_neg (by omega)] at e; omega
      · rw [if_neg c]
        by_cases c' : a < v ∧ v ≤ a + n
        · rw [if_pos (by omega)]; rw [if_pos c'] at e; omega
        · rw [if_neg (by omega)]; rw [if_neg c'] at e; omega
    · rw [← Nat.add_assoc, g', h₂]
      by_cases c : a + n + 1 = v
      · rw [if_pos c, if_pos (by omega)]; rw [if_neg (by omega)] at e'; omega
      · rw [if_neg c]
        by_cases c' : a < v ∧ v ≤ a + n
        · rw [if_pos (by omega)]; rw [if_pos c'] at e'; omega
        · rw [if_neg (by omega)]; rw [if_neg c'] at e'; omega

/-- **Two places of a trail.** -/
theorem apart (t : Trail d r 0 P S X) (few : X.length ≤ 1) (odd : d % 2 = 1) {a n : Nat} (ha : 1 ≤ a) (hn : a + n < d) {Q R : Point} (hQ : Stands S a Q) (hR : Stands S (a + n) R) :
    Plan.Apart n ((R.2.1 : Int) - Q.2.1) ((R.2.2 : Int) - Q.2.2) := by
  obtain ⟨v, J, J', small, jump, go⟩ := t.drift few odd
  obtain ⟨m, m', le, le', e, e'⟩ := go a n hn
  obtain ⟨g₁, g₂⟩ := jump a ha (by omega)
  obtain ⟨g₃, g₄⟩ := jump (a + n) (by omega) hn
  unfold Plan.Apart
  rcases hQ with rfl | rfl <;> rcases hR with rfl | rfl <;> by_cases c : a = v <;> by_cases c' : a + n = v <;> by_cases c'' : a < v ∧ v ≤ a + n <;>
    simp only [c, c', c'', if_true, if_false] at * <;> omega

variable {t : Trail d r 0 P S X} {few : X.length ≤ 1} {odd : d % 2 = 1} {hd : 3 ≤ d}

/-- The places of the curve are the places of the trail. -/
theorem stands {a : Nat} (h : (t.curve W few odd hd).Place a) (lt : a < (net d r).n) : ∃ l, 1 ≤ l ∧ l < d ∧ Stands S l (place d r a) ∧ (place d r a).1 = l ∧ Inner d r (place d r a) := by
  obtain ⟨l, hl, h | h⟩ := h
  · obtain ⟨he, zero, -⟩ := t.first_level hl
    obtain ⟨h₁, -, -, h₄, -⟩ := ends_cases (r := r) odd (by omega) he
    have h : a = Memory.number d r (S.getD l default).1 := h
    subst h
    have pos := h₁.1 lt
    simp only at pos zero h₄
    obtain ⟨-, -, -, here, -⟩ := (mem_steps odd).1 he
    rw [h₄ lt]
    exact ⟨l, by omega, hl, .inl rfl, zero, here, by omega, by omega⟩
  · obtain ⟨he, -, one⟩ := t.first_level hl
    obtain ⟨-, -, -, -, h₅, -, -, h₈⟩ := ends_cases (r := r) odd (by omega) he
    have h : a = Memory.number d r (S.getD l default).2.1 := h
    subst h
    have low := h₅.1 lt
    simp only at low one h₈
    obtain ⟨-, -, -, -, here, -⟩ := (mem_steps odd).1 he
    rw [h₈ lt]
    exact ⟨l + 1, by omega, by omega, .inr (by rw [Nat.add_sub_cancel]), one, here, by omega, by omega⟩

/-- **The places of the curve are between the sides, and not far from each other.** -/
theorem places_apart {a b : Nat} (ha : a ∈ (t.curve W few odd hd).places) (hb : b ∈ (t.curve W few odd hd).places) (le : nodeLevel d r a ≤ nodeLevel d r b) :
    Inner d r (place d r a) ∧ Inner d r (place d r b) ∧ (place d r b).1 = (place d r a).1 + (nodeLevel d r b - nodeLevel d r a) ∧
      Plan.Apart (nodeLevel d r b - nodeLevel d r a) (((place d r b).2.1 : Int) - (place d r a).2.1) (((place d r b).2.2 : Int) - (place d r a).2.2) := by
  obtain ⟨a₁, -, -, a₂⟩ := Curve.places_inner ha
  obtain ⟨b₁, -, -, b₂⟩ := Curve.places_inner hb
  obtain ⟨l, l₁, l₂, hQ, level, inner⟩ := stands a₂ a₁
  obtain ⟨k, k₁, k₂, hR, level', inner'⟩ := stands b₂ b₁
  rw [level_inner a₁, level_inner b₁, level, level'] at le ⊢
  obtain ⟨n, rfl⟩ : ∃ n, k = l + n := ⟨k - l, by omega⟩
  rw [Nat.add_sub_cancel_left]
  exact ⟨inner, inner', by omega, t.apart few odd l₁ k₂ hQ hR⟩
end Trail
end LerProof.Memory.Ways
