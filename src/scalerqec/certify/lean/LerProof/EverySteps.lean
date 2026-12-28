import LerProof.EveryGap
/-!
# The graph of a memory of the rotated surface code with the noise SD6, for every distance

A place is a check `Z` in a layer of changes.  It has three numbers `(l, a, b)`: its level `l` between the sides, and `a`
and `b`, from which its column `2 a - l` and its layer `b - a` follow.  An error leads from one place to another by one of
six steps (`kinds`) or back, or to a side.  `price` is how likely all errors of one step are, as a multiple of `p`.  This
file is about the graph only; that the errors of a circuit are these steps with these prices is `EveryCircuit`.
-/
namespace LerProof.Memory
open DecoderProof

/-- The place `P` after the step `δ`. -/
def shift (P δ : Point) : Point := (P.1 + δ.1, P.2.1 + δ.2.1, P.2.2 + δ.2.2)

/-- The six steps: four forward and two on the same level. -/
def kinds : List Point := [(1, 0, 0), (1, 1, 1), (1, 1, 0), (1, 0, 1), (0, 0, 1), (0, 1, 0)]

variable (d r : Nat)

/-- Between the sides, or on one of them: level, column and layer are not too large. -/
def Here (P : Point) : Prop := P.1 ≤ d ∧ P.1 ≤ 2 * P.2.1 ∧ 2 * P.2.1 ≤ P.1 + d ∧ P.2.1 ≤ P.2.2 ∧ P.2.2 ≤ P.2.1 + r

instance (P : Point) : Decidable (Here d r P) := by unfold Here; infer_instance

/-- The place on level `l` in layer `t`, number `j` on its row. -/
def spot (t l j : Nat) : Point := (l, j + (l + 1) / 2, j + (l + 1) / 2 + t)

/-- The places on the levels `s, …, s + n - 1`. -/
def grid (s n : Nat) : List Point :=
  (List.range (r + 1)).flatMap fun t => (List.range n).flatMap fun i => (List.range (d / 2 + 1)).map fun j => spot t (s + i) j

/-- The checks in the layers `0, …, r`. -/
def places : List Point := grid d r 1 (d - 1)

/-- The steps, each as a pair of ends.  Level `0` is the near side, level `d` the far side. -/
def steps : List (Point × Point) := kinds.flatMap fun δ =>
  ((grid d r 0 d).filter fun P => decide (Here d r (shift P δ) ∧ (δ.1 = 1 ∨ 1 ≤ P.1))).map fun P => (P, shift P δ)

/-- The number of a place, or of the side that it stands for. -/
def number (P : Point) : Nat :=
  if P.1 = 0 then (places d r).length + 1 else if P.1 = d then (places d r).length else (places d r).idxOf P

/-- **The graph**: its nodes are the checks in each layer, its edges the steps, all with weight 1. -/
def net : Net where
  n := (places d r).length
  m := (steps d r).length
  u i := number d r ((steps d r).getD i default).1
  v i := number d r ((steps d r).getD i default).2
  w _ := 1

/-- How likely the errors of a step are, as a multiple of `p / 15`. -/
def fifteenths (e : Point × Point) : Nat :=
  if e.1.1 = e.2.1 then if e.1.2.1 = e.2.2.1 then 58 else 8
  else if e.1.2.1 = e.2.2.1 then
    if e.1.2.2 = e.2.2.2 then if e.1.1 = 0 then 48 else if e.2.1 = d then 38 else 42
    else if e.1.1 = 0 then 4 else if e.2.1 = d then 14 else 8
  else if e.1.2.2 = e.2.2.2 then if e.1.1 = 0 then 28 else if e.2.1 = d then 18 else 22
  else if e.1.1 = 0 then 19 else if e.2.1 = d then 25 else 19

def price (i : Nat) : Rat := (if i < (steps d r).length then fifteenths d ((steps d r).getD i default) else 0 : Nat) / 15

variable {d r}

/-! ## Lists without repetitions -/

theorem nodup_flatMap {α β : Type} {l : List α} {f : α → List β} (hl : l.Nodup) (each : ∀ a ∈ l, (f a).Nodup)
    (apart : ∀ a ∈ l, ∀ a' ∈ l, ∀ x ∈ f a, x ∈ f a' → a = a') : (l.flatMap f).Nodup := by
  refine List.pairwise_flatMap.2 ⟨each, ?_⟩
  induction l with
  | nil => exact .nil
  | cons a l ih =>
    obtain ⟨ha, hl⟩ := List.nodup_cons.1 hl
    refine List.pairwise_cons.2 ⟨fun a' ha' x hx y hy e => ?_, ih hl (fun b hb => each b (by simp [hb]))
      fun b hb b' hb' => apart b (by simp [hb]) b' (by simp [hb'])⟩
    subst e
    exact ha (apart a (by simp) a' (by simp [ha']) x hx hy ▸ ha')

theorem nodup_map {α β : Type} {l : List α} {f : α → β} (hl : l.Nodup) (inj : ∀ a ∈ l, ∀ a' ∈ l, f a = f a' → a = a') :
    (l.map f).Nodup := by
  induction l with
  | nil => exact .nil
  | cons a l ih =>
    obtain ⟨ha, hl⟩ := List.nodup_cons.1 hl
    rw [List.map_cons, List.nodup_cons]
    refine ⟨fun h => ?_, ih hl fun b hb b' hb' => inj b (by simp [hb]) b' (by simp [hb'])⟩
    obtain ⟨a', ha', e⟩ := List.mem_map.1 h
    exact ha (inj a' (by simp [ha']) a (by simp) e ▸ ha')

/-! ## Places -/

theorem mem_grid {s n : Nat} (odd : d % 2 = 1) (hs : s + n ≤ d + 1) {P : Point} :
    P ∈ grid d r s n ↔ Here d r P ∧ s ≤ P.1 ∧ P.1 < s + n := by
  obtain ⟨l, a, b⟩ := P
  simp only [grid, spot, Here, List.mem_flatMap, List.mem_map, List.mem_range, Prod.mk.injEq]
  constructor
  · rintro ⟨t, ht, i, hi, j, hj, rfl, rfl, rfl⟩; omega
  · intro h
    exact ⟨b - a, by omega, l - s, by omega, a - (l + 1) / 2, by omega, by omega, by omega, by omega⟩

theorem grid_nodup (s n : Nat) : (grid d r s n).Nodup := by
  have eq : ∀ {t t' i i' j j' : Nat}, spot t (s + i) j = spot t' (s + i') j' → t = t' ∧ i = i' ∧ j = j' := by
    intro t t' i i' j j' h
    simp only [spot, Prod.mk.injEq] at h
    obtain ⟨h₁, h₂, h₃⟩ := h
    obtain rfl : i = i' := by omega
    omega
  refine nodup_flatMap List.nodup_range (fun t _ => nodup_flatMap List.nodup_range
    (fun i _ => nodup_map List.nodup_range fun j _ j' _ h => (eq h).2.2) fun i _ i' _ x hx hx' => ?_) fun t _ t' _ x hx hx' => ?_
  · obtain ⟨j, _, rfl⟩ := List.mem_map.1 hx
    obtain ⟨j', _, h⟩ := List.mem_map.1 hx'
    exact (eq h).2.1.symm
  · obtain ⟨i, _, hx⟩ := List.mem_flatMap.1 hx
    obtain ⟨j, _, rfl⟩ := List.mem_map.1 hx
    obtain ⟨i', _, hx'⟩ := List.mem_flatMap.1 hx'
    obtain ⟨j', _, h⟩ := List.mem_map.1 hx'
    exact (eq h).1.symm

theorem places_nodup : (places d r).Nodup := grid_nodup 1 (d - 1)

theorem mem_places (odd : d % 2 = 1) {P : Point} : P ∈ places d r ↔ Here d r P ∧ 1 ≤ P.1 ∧ P.1 < d := by
  rw [places, mem_grid odd (by omega)]
  constructor <;> rintro ⟨h, h₁, h₂⟩ <;> exact ⟨h, h₁, by omega⟩

/-- A step: both ends are here, and one that stays on its level is not at a side. -/
def Step (d r : Nat) (e : Point × Point) : Prop :=
  ∃ δ ∈ kinds, e.2 = shift e.1 δ ∧ Here d r e.1 ∧ Here d r e.2 ∧ e.1.1 < d ∧ (δ.1 = 1 ∨ 1 ≤ e.1.1)

theorem mem_steps (odd : d % 2 = 1) {e : Point × Point} : e ∈ steps d r ↔ Step d r e := by
  obtain ⟨P, Q⟩ := e
  simp only [steps, Step, List.mem_flatMap, List.mem_map, List.mem_filter, mem_grid odd (show 0 + d ≤ d + 1 by omega),
    decide_eq_true_eq, Prod.mk.injEq]
  constructor
  · rintro ⟨δ, hδ, P', ⟨⟨h₁, h₂⟩, h₃⟩, rfl, rfl⟩
    exact ⟨δ, hδ, rfl, h₁, h₃.1, by omega, h₃.2⟩
  · rintro ⟨δ, hδ, rfl, h₁, h₂, h₃, h₄⟩
    exact ⟨δ, hδ, P, ⟨⟨h₁, Nat.zero_le _, by omega⟩, h₂, h₄⟩, rfl, rfl⟩

theorem steps_nodup : (steps d r).Nodup := by
  have back : ∀ {P δ δ' : Point}, shift P δ = shift P δ' → δ = δ' := by
    rintro ⟨_, _, _⟩ ⟨_, _, _⟩ ⟨_, _, _⟩ h
    simp only [shift, Prod.mk.injEq] at h ⊢; omega
  refine nodup_flatMap (by decide) (fun δ _ => nodup_map (.filter _ (grid_nodup 0 d)) fun P _ P' _ h => (Prod.mk.inj h).1)
    fun δ _ δ' _ x hx hx' => ?_
  obtain ⟨P, _, rfl⟩ := List.mem_map.1 hx
  obtain ⟨P', _, h⟩ := List.mem_map.1 hx'
  obtain ⟨rfl, h⟩ := Prod.mk.inj h
  exact (back h).symm

/-! ## Numbers of places and steps -/

/-- The number of a step. -/
def index (d r : Nat) (e : Point × Point) : Nat := (steps d r).idxOf e

theorem index_lt {e : Point × Point} (h : e ∈ steps d r) : index d r e < (net d r).m := List.idxOf_lt_length_iff.2 h

theorem steps_index {e : Point × Point} (h : e ∈ steps d r) : (steps d r).getD (index d r e) default = e := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (index_lt h)]
  exact List.getElem_idxOf (index_lt h)

/-- Every edge is a step, and has its number. -/
theorem edge_step {i : Nat} (hi : i < (net d r).m) : ∃ e ∈ steps d r, i = index d r e := by
  have hi : i < (steps d r).length := hi
  exact ⟨(steps d r)[i], List.getElem_mem hi, (steps_nodup.idxOf_getElem i hi).symm⟩

theorem price_index {e : Point × Point} (h : e ∈ steps d r) : price d r (index d r e) = (fifteenths d e : Nat) / 15 := by
  rw [price, if_pos (show index d r e < (steps d r).length from index_lt h), steps_index h]

/-- The place with a number. -/
def place (d r a : Nat) : Point := (places d r).getD a default

theorem number_lt {P : Point} (h : P ∈ places d r) (h₁ : 1 ≤ P.1) (h₂ : P.1 < d) :
    number d r P < (net d r).n ∧ place d r (number d r P) = P := by
  have lt := List.idxOf_lt_length_iff.2 h
  rw [number, if_neg (by omega), if_neg (by omega), place, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem lt]
  exact ⟨lt, List.getElem_idxOf lt⟩

theorem place_mem {a : Nat} (ha : a < (net d r).n) : place d r a ∈ places d r := by
  have ha : a < (places d r).length := ha
  rw [place, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem ha]; exact List.getElem_mem ha

/-- The two ends of a step: a check or the near side, and a check or the far side. -/
theorem step_ends (odd : d % 2 = 1) {e : Point × Point} (h : e ∈ steps d r) :
    (e.1.1 = 0 ∧ e.2.1 = 1 ∨ 1 ≤ e.1.1 ∧ e.1 ∈ places d r) ∧ e.1.1 < d ∧ (e.2.1 = d ∧ e.1.1 + 1 = d ∨ e.2.1 < d ∧ e.2 ∈ places d r) ∧
      1 ≤ e.2.1 ∧ (e.1.1 ≤ e.2.1 ∧ e.2.1 ≤ e.1.1 + 1) := by
  obtain ⟨δ, hδ, he, h₁, h₂, h₃, h₄⟩ := (mem_steps odd).1 h
  have l : e.2.1 = e.1.1 + δ.1 := by rw [he]; rfl
  have one := (by decide : ∀ δ ∈ kinds, δ.1 = 0 ∨ δ.1 = 1) δ hδ
  have := h₂.1
  rw [mem_places odd, mem_places odd]
  refine ⟨?_, h₃, ?_, by omega, by omega⟩
  · by_cases z : e.1.1 = 0
    · exact .inl ⟨z, by omega⟩
    · exact .inr ⟨by omega, h₁, by omega, h₃⟩
  · by_cases z : e.2.1 = d
    · exact .inl ⟨z, by omega⟩
    · exact .inr ⟨by omega, h₂, by omega, by omega⟩

theorem number_near {P : Point} (h : P.1 = 0) : number d r P = (net d r).n + 1 := if_pos h
theorem number_far {P : Point} (h : P.1 = d) (hd : 0 < d) : number d r P = (net d r).n := by
  rw [number, if_neg (by omega), if_pos h]; rfl

/-- The ends of edge `index e` in the graph. -/
theorem net_u {e : Point × Point} (h : e ∈ steps d r) : (net d r).u (index d r e) = number d r e.1 := by
  show number d r ((steps d r).getD _ default).1 = _; rw [steps_index h]
theorem net_v {e : Point × Point} (h : e ∈ steps d r) : (net d r).v (index d r e) = number d r e.2 := by
  show number d r ((steps d r).getD _ default).2 = _; rw [steps_index h]

theorem net_ok (odd : d % 2 = 1) (hd : 2 ≤ d) : (net d r).Ok := by
  have le : ∀ P : Point, (P.1 = 0 ∨ P.1 = d ∨ 1 ≤ P.1 ∧ P.1 < d ∧ P ∈ places d r) → number d r P ≤ (net d r).near := by
    rintro P (h | h | ⟨h₁, h₂, h⟩)
    · rw [number_near h]; exact Nat.le_refl _
    · rw [number_far h (by omega)]; exact Nat.le_succ _
    · have := (number_lt h h₁ h₂).1; simp only [Net.near]; omega
  constructor
  · intro i hi
    obtain ⟨e, he, rfl⟩ := edge_step hi
    rw [net_u he]
    obtain ⟨h₁, h₂, _⟩ := step_ends odd he
    exact le _ (h₁.elim (fun h => .inl h.1) fun h => .inr (.inr ⟨h.1, h₂, h.2⟩))
  · intro i hi
    obtain ⟨e, he, rfl⟩ := edge_step hi
    rw [net_v he]
    obtain ⟨_, _, h₁, h₂, _⟩ := step_ends odd he
    exact le _ (h₁.elim (fun h => .inr (.inl h.1)) fun h => .inr (.inr ⟨h₂, h.1, h.2⟩))
  · intro i hi same
    obtain ⟨e, he, rfl⟩ := edge_step hi
    rw [net_u he, net_v he] at same
    have ne : e.1 ≠ e.2 := by
      obtain ⟨δ, hδ, h, _⟩ := (mem_steps odd).1 he
      intro same
      rw [h] at same
      have : δ = (0, 0, 0) := by
        obtain ⟨_, _, _⟩ := δ
        have := congrArg Prod.fst same
        have := congrArg (·.2.1) same
        have := congrArg (·.2.2) same
        simp only [shift, Prod.mk.injEq] at *; omega
      subst this; revert hδ; decide
    obtain ⟨h₁, h₂, h₃, h₄, h₅⟩ := step_ends odd he
    rcases h₁ with ⟨z, one⟩ | ⟨h₁, m₁⟩ <;> rcases h₃ with ⟨far, last⟩ | ⟨h₃, m₃⟩
    · omega
    · rw [number_near z] at same; have := (number_lt m₃ h₄ h₃).1; omega
    · rw [number_far far (by omega)] at same; have := (number_lt m₁ h₁ h₂).1; omega
    · exact ne ((number_lt m₁ h₁ h₂).2.symm.trans (same ▸ (number_lt m₃ h₄ h₃).2))
  · intro i _; exact Nat.one_pos

/-! ## The steps at one place -/

/-- The place `P` before the step `δ`. -/
def before (P δ : Point) : Point := (P.1 - δ.1, P.2.1 - δ.2.1, P.2.2 - δ.2.2)

theorem before_shift (P δ : Point) : before (shift P δ) δ = P := by
  simp only [before, shift, Nat.add_sub_cancel]

/-- A check has a place before each step that ends there. -/
theorem shift_before (odd : d % 2 = 1) {P δ : Point} (hδ : δ ∈ kinds) (h : (before P δ, P) ∈ steps d r) (pos : 1 ≤ (before P δ).1 ∨ 1 ≤ P.1) :
    shift (before P δ) δ = P := by
  obtain ⟨δ', hδ', h', _, h₂, _⟩ := (mem_steps odd).1 h
  have small := (by decide : ∀ δ ∈ kinds, δ.1 ≤ 1 ∧ δ.2.1 ≤ 1 ∧ δ.2.2 ≤ 1) δ hδ
  have a := congrArg Prod.fst h'
  obtain ⟨P₁, P₂, P₃⟩ := P
  simp only [shift, before, Here, Prod.mk.injEq] at a h₂ pos ⊢
  omega

theorem before_of {P Q δ : Point} (h : Q = shift P δ) : before Q δ = P := h ▸ before_shift P δ

variable (d r) in
/-- The steps at a check that do not lead to the near side, each with its other end. -/
def around (P : Point) : List (Nat × Option Point) := kinds.flatMap fun δ =>
  (if (P, shift P δ) ∈ steps d r ∧ 1 ≤ P.1 then
    [(index d r (P, shift P δ), if (shift P δ).1 = d then none else some (shift P δ))] else []) ++
  if (before P δ, P) ∈ steps d r ∧ 1 ≤ (before P δ).1 ∧ P.1 < d then
    [(index d r (before P δ, P), some (before P δ))] else []

variable (d r) in
/-- The steps from the near side. -/
def first : List (Nat × Point) := (grid d r 1 1).flatMap fun Q => kinds.flatMap fun δ =>
  if (before Q δ, Q) ∈ steps d r ∧ (before Q δ).1 = 0 then [(index d r (before Q δ, Q), Q)] else []

theorem option_le {α : Type} {c : Prop} [Decidable c] {x : α} {f : α → Rat} {B : Rat} (h : c → f x ≤ B) (h₀ : 0 ≤ B) :
    rsum (if c then [x] else []) f ≤ B := by
  split
  · rw [rsum_cons, rsum_nil, Rat.add_zero]; exact h ‹_›
  · exact h₀

theorem fifteenth_le {c c' : Nat} (h : c ≤ c') : (c : Rat) / 15 ≤ c' / 15 := by
  have : (c : Rat) ≤ c' := by exact_mod_cast h
  grind

theorem fifteenth_nonneg (c : Nat) : 0 ≤ (c : Rat) / 15 := by
  have : (0 : Rat) ≤ c := by exact_mod_cast Nat.zero_le c
  grind

theorem add_le {a b c e : Rat} (h : a ≤ b) (h' : c ≤ e) : a + c ≤ b + e := by grind

section
variable {μ ν : Rat} (inv : μ * ν = 1) (μ₀ : 0 ≤ μ) (ν₀ : 0 ≤ ν) (P : Point)

/-- What a step is worth together with the level where it ends. -/
def value (d r : Nat) (μ : Rat) (s : Nat × Option Point) : Rat := price d r s.1 * μ ^ (s.2.elim d (·.1))

include μ₀ in
private theorem up_le (δ : Point) (c : Nat) (hc : 1 ≤ P.1 → fifteenths d (P, shift P δ) ≤ c) :
    rsum (if (P, shift P δ) ∈ steps d r ∧ 1 ≤ P.1 then
      [(index d r (P, shift P δ), if (shift P δ).1 = d then none else some (shift P δ))] else []) (value d r μ) ≤
        c / 15 * μ ^ δ.1 * μ ^ P.1 := by
  have M : 0 ≤ μ ^ δ.1 * μ ^ P.1 := Rat.mul_nonneg (Rat.pow_nonneg μ₀) (Rat.pow_nonneg μ₀)
  rw [Rat.mul_assoc]
  refine option_le (fun h => ?_) (Rat.mul_nonneg (fifteenth_nonneg c) M)
  have level : (if (shift P δ).1 = d then none else some (shift P δ)).elim d (·.1) = δ.1 + P.1 := by
    split
    · next far => exact far.symm.trans (Nat.add_comm _ _)
    · exact Nat.add_comm _ _
  simp only [value, level]
  rw [price_index h.1, pow_add]
  exact Rat.mul_le_mul_of_nonneg_right (fifteenth_le (hc h.2)) M

include inv μ₀ ν₀ in
private theorem down_le (odd : d % 2 = 1) {δ : Point} (hδ : δ ∈ kinds) (c : Nat)
    (hc : 1 ≤ (before P δ).1 → P.1 < d → shift (before P δ) δ = P → fifteenths d (before P δ, P) ≤ c) :
    rsum (if (before P δ, P) ∈ steps d r ∧ 1 ≤ (before P δ).1 ∧ P.1 < d then
      [(index d r (before P δ, P), some (before P δ))] else []) (value d r μ) ≤ c / 15 * ν ^ δ.1 * μ ^ P.1 := by
  have M : 0 ≤ ν ^ δ.1 * μ ^ P.1 := Rat.mul_nonneg (Rat.pow_nonneg ν₀) (Rat.pow_nonneg μ₀)
  rw [Rat.mul_assoc]
  refine option_le (fun h => ?_) (Rat.mul_nonneg (fifteenth_nonneg c) M)
  have back := shift_before odd hδ h.1 (.inl h.2.1)
  have level : μ ^ (before P δ).1 = ν ^ δ.1 * μ ^ P.1 := by
    have a : P.1 = δ.1 + (before P δ).1 := (congrArg Prod.fst back).symm.trans (Nat.add_comm _ _)
    rw [a, pow_add, ← Rat.mul_assoc, ← mul_pow, Rat.mul_comm ν, inv, one_pow', Rat.one_mul]
  simp only [value, Option.elim_some, level]
  rw [price_index h.1]
  exact Rat.mul_le_mul_of_nonneg_right (fifteenth_le (hc h.2.1 h.2.2 back)) M

include inv μ₀ ν₀ in
/-- One kind of steps at a check. -/
private theorem kind_le (odd : d % 2 = 1) {δ : Point} (hδ : δ ∈ kinds) (c c' : Nat)
    (hc : 1 ≤ P.1 → fifteenths d (P, shift P δ) ≤ c)
    (hc' : 1 ≤ (before P δ).1 → P.1 < d → shift (before P δ) δ = P → fifteenths d (before P δ, P) ≤ c') {B : Rat}
    (hB : c / 15 * μ ^ δ.1 + c' / 15 * ν ^ δ.1 = B) :
    rsum ((if (P, shift P δ) ∈ steps d r ∧ 1 ≤ P.1 then
      [(index d r (P, shift P δ), if (shift P δ).1 = d then none else some (shift P δ))] else []) ++
      if (before P δ, P) ∈ steps d r ∧ 1 ≤ (before P δ).1 ∧ P.1 < d then
        [(index d r (before P δ, P), some (before P δ))] else []) (value d r μ) ≤ B * μ ^ P.1 := by
  rw [rsum_append, ← hB, Rat.add_mul]
  exact add_le (up_le μ₀ P δ c hc) (down_le inv μ₀ ν₀ P odd hδ c' hc')

private theorem up_inner {P : Point} (h : P.1 + 1 ≠ d) :
    (1 ≤ P.1 → fifteenths d (P, shift P (1, 0, 0)) ≤ 42) ∧
    (1 ≤ P.1 → fifteenths d (P, shift P (1, 1, 1)) ≤ 19) ∧
    (1 ≤ P.1 → fifteenths d (P, shift P (1, 1, 0)) ≤ 22) ∧
    (1 ≤ P.1 → fifteenths d (P, shift P (1, 0, 1)) ≤ 8) ∧
    (1 ≤ P.1 → fifteenths d (P, shift P (0, 0, 1)) ≤ 58) ∧
    (1 ≤ P.1 → fifteenths d (P, shift P (0, 1, 0)) ≤ 8) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> intro pos <;> simp only [fifteenths, shift] <;> grind

private theorem up_far {P : Point} (h : P.1 + 1 = d) :
    (1 ≤ P.1 → fifteenths d (P, shift P (1, 0, 0)) ≤ 38) ∧
    (1 ≤ P.1 → fifteenths d (P, shift P (1, 1, 1)) ≤ 25) ∧
    (1 ≤ P.1 → fifteenths d (P, shift P (1, 1, 0)) ≤ 18) ∧
    (1 ≤ P.1 → fifteenths d (P, shift P (1, 0, 1)) ≤ 14) ∧
    (1 ≤ P.1 → fifteenths d (P, shift P (0, 0, 1)) ≤ 58) ∧
    (1 ≤ P.1 → fifteenths d (P, shift P (0, 1, 0)) ≤ 8) := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> intro pos <;> simp only [fifteenths, shift] <;> grind

private theorem down_inner {P : Point} :
    (1 ≤ (before P (1, 0, 0)).1 → P.1 < d → shift (before P (1, 0, 0)) (1, 0, 0) = P → fifteenths d (before P (1, 0, 0), P) ≤ 42) ∧
    (1 ≤ (before P (1, 1, 1)).1 → P.1 < d → shift (before P (1, 1, 1)) (1, 1, 1) = P → fifteenths d (before P (1, 1, 1), P) ≤ 19) ∧
    (1 ≤ (before P (1, 1, 0)).1 → P.1 < d → shift (before P (1, 1, 0)) (1, 1, 0) = P → fifteenths d (before P (1, 1, 0), P) ≤ 22) ∧
    (1 ≤ (before P (1, 0, 1)).1 → P.1 < d → shift (before P (1, 0, 1)) (1, 0, 1) = P → fifteenths d (before P (1, 0, 1), P) ≤ 8) ∧
    (1 ≤ (before P (0, 0, 1)).1 → P.1 < d → shift (before P (0, 0, 1)) (0, 0, 1) = P → fifteenths d (before P (0, 0, 1), P) ≤ 58) ∧
    (1 ≤ (before P (0, 1, 0)).1 → P.1 < d → shift (before P (0, 1, 0)) (0, 1, 0) = P → fifteenths d (before P (0, 1, 0), P) ≤ 8) := by
  obtain ⟨P₁, P₂, P₃⟩ := P
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> intro pos low back <;> simp only [fifteenths, shift, before, Prod.mk.injEq] at * <;> grind

include inv μ₀ ν₀ in
/-- **All steps at a check**, each with `μ ^ level` of its other end: 91 forward or 95 to the far side, 132 on the level, 91
back. -/
theorem around_le (odd : d % 2 = 1) :
    rsum (around d r P) (value d r μ) ≤ (95 / 15 * μ + 132 / 15 + 91 / 15 * ν) * μ ^ P.1 := by
  have M : 0 ≤ μ ^ P.1 := Rat.pow_nonneg μ₀
  have sum : ∀ {a₁ a₂ a₃ a₄ a₅ a₆ : Rat} (B : Rat), a₁ + (a₂ + (a₃ + (a₄ + (a₅ + a₆)))) ≤ B →
      a₁ * μ ^ P.1 + (a₂ * μ ^ P.1 + (a₃ * μ ^ P.1 + (a₄ * μ ^ P.1 + (a₅ * μ ^ P.1 + a₆ * μ ^ P.1)))) ≤ B * μ ^ P.1 := fun B h => by
    simp only [← Rat.add_mul]; exact Rat.mul_le_mul_of_nonneg_right h M
  have w := down_inner (d := d) (P := P)
  simp only [around, kinds, List.flatMap_cons, List.flatMap_nil, List.append_nil]
  simp only [rsum_append (α := Nat × Option Point) (_ ++ _)]
  by_cases last : P.1 + 1 = d
  · have u := up_far last
    refine Rat.le_trans (add_le (kind_le inv μ₀ ν₀ P (δ := (1, 0, 0)) odd (by decide) 38 42 u.1 w.1 rfl)
      (add_le (kind_le inv μ₀ ν₀ P (δ := (1, 1, 1)) odd (by decide) 25 19 u.2.1 w.2.1 rfl)
      (add_le (kind_le inv μ₀ ν₀ P (δ := (1, 1, 0)) odd (by decide) 18 22 u.2.2.1 w.2.2.1 rfl)
      (add_le (kind_le inv μ₀ ν₀ P (δ := (1, 0, 1)) odd (by decide) 14 8 u.2.2.2.1 w.2.2.2.1 rfl)
      (add_le (kind_le inv μ₀ ν₀ P (δ := (0, 0, 1)) odd (by decide) 58 58 u.2.2.2.2.1 w.2.2.2.2.1 rfl)
      (kind_le inv μ₀ ν₀ P (δ := (0, 1, 0)) odd (by decide) 8 8 u.2.2.2.2.2 w.2.2.2.2.2 rfl)))))) ?_
    exact sum _ (by simp only [Rat.pow_zero, Rat.pow_succ, Rat.one_mul, Rat.mul_one, Rat.natCast_ofNat]; grind)
  · have u := up_inner last
    refine Rat.le_trans (add_le (kind_le inv μ₀ ν₀ P (δ := (1, 0, 0)) odd (by decide) 42 42 u.1 w.1 rfl)
      (add_le (kind_le inv μ₀ ν₀ P (δ := (1, 1, 1)) odd (by decide) 19 19 u.2.1 w.2.1 rfl)
      (add_le (kind_le inv μ₀ ν₀ P (δ := (1, 1, 0)) odd (by decide) 22 22 u.2.2.1 w.2.2.1 rfl)
      (add_le (kind_le inv μ₀ ν₀ P (δ := (1, 0, 1)) odd (by decide) 8 8 u.2.2.2.1 w.2.2.2.1 rfl)
      (add_le (kind_le inv μ₀ ν₀ P (δ := (0, 0, 1)) odd (by decide) 58 58 u.2.2.2.2.1 w.2.2.2.2.1 rfl)
      (kind_le inv μ₀ ν₀ P (δ := (0, 1, 0)) odd (by decide) 8 8 u.2.2.2.2.2 w.2.2.2.2.2 rfl)))))) ?_
    exact sum _ (by simp only [Rat.pow_zero, Rat.pow_succ, Rat.one_mul, Rat.mul_one, Rat.natCast_ofNat]; grind)

end

/-- The steps from the near side, for each check on level 1. -/
theorem first_le (odd : d % 2 = 1) : rsum (first d r) (fun s => price d r s.1) ≤
    ((r + 1) * (d / 2 + 1) : Nat) * (99 / 15) := by
  rw [first, rsum_flatMap]
  have len : (grid d r 1 1).length = (r + 1) * (d / 2 + 1) := by
    simp [grid, List.length_flatMap, List.map_const', List.sum_replicate_nat]
  rw [← len]
  refine rsum_le_length fun Q hQ => ?_
  have one : Q.1 = 1 := by
    simp only [grid, spot, List.mem_flatMap, List.mem_map, List.mem_range] at hQ
    obtain ⟨t, _, i, hi, j, _, rfl⟩ := hQ; simp only; omega
  have down : ∀ δ ∈ kinds, ∀ c : Nat, ((before Q δ).1 = 0 → shift (before Q δ) δ = Q → fifteenths d (before Q δ, Q) ≤ c) →
      rsum (if (before Q δ, Q) ∈ steps d r ∧ (before Q δ).1 = 0 then [(index d r (before Q δ, Q), Q)] else [])
        (fun s => price d r s.1) ≤ c / 15 := fun δ hδ c hc => by
    refine option_le (fun h => ?_) (fifteenth_nonneg c)
    simp only
    rw [price_index h.1]
    exact fifteenth_le (hc h.2 (shift_before odd hδ h.1 (.inr (by omega))))
  simp only [kinds, List.flatMap_cons, List.flatMap_nil, List.append_nil, rsum_append]
  have d₁ := down (1, 0, 0) (by decide) 48 (by simp only [fifteenths, shift, before]; grind)
  have d₂ := down (1, 1, 1) (by decide) 19 (by simp only [fifteenths, shift, before]; grind)
  have d₃ := down (1, 1, 0) (by decide) 28 (by simp only [fifteenths, shift, before]; grind)
  have d₄ := down (1, 0, 1) (by decide) 4 (by simp only [fifteenths, shift, before]; grind)
  have d₅ := down (0, 0, 1) (by decide) 0 (by simp only [before]; omega)
  have d₆ := down (0, 1, 0) (by decide) 0 (by simp only [before]; omega)
  have all := add_le d₁ (add_le d₂ (add_le d₃ (add_le d₄ (add_le d₅ d₆))))
  exact Rat.le_trans all (by decide +kernel)

/-! ## The places in space -/

theorem apart_shift {P δ : Point} (hδ : δ ∈ kinds) : P.apart (shift P δ) ≤ 1 ∧ (shift P δ).apart P ≤ 1 := by
  obtain ⟨l, a, b⟩ := P
  simp only [kinds, List.mem_cons, List.not_mem_nil, or_false] at hδ
  rcases hδ with rfl | rfl | rfl | rfl | rfl | rfl <;> simp only [Point.apart, shift, beyond] <;> omega

theorem steps_apart (odd : d % 2 = 1) {e : Point × Point} (h : e ∈ steps d r) : e.1.apart e.2 ≤ 1 ∧ e.2.apart e.1 ≤ 1 := by
  obtain ⟨δ, hδ, he, _⟩ := (mem_steps odd).1 h
  rw [he]; exact apart_shift hδ

/-- An edge between `a` and `c` is a step with these ends, in one of the two directions. -/
theorem joins_step {i a c : Nat} (h : (net d r).joins i a c = true) : ∃ e ∈ steps d r, i = index d r e ∧
    (number d r e.1 = a ∧ number d r e.2 = c ∨ number d r e.2 = a ∧ number d r e.1 = c) := by
  simp only [Net.joins, Bool.and_eq_true, decide_eq_true_eq, Bool.or_eq_true, beq_iff_eq] at h
  obtain ⟨hi, h⟩ := h
  obtain ⟨e, he, rfl⟩ := edge_step hi
  rw [net_u he, net_v he] at h
  exact ⟨e, he, rfl, h⟩

/-- The number tells which end it is. -/
theorem number_cases (odd : d % 2 = 1) (hd : 2 ≤ d) {P : Point} (h : P.1 = 0 ∨ P.1 = d ∨ 1 ≤ P.1 ∧ P.1 < d ∧ P ∈ places d r) :
    (number d r P < (net d r).n ↔ 1 ≤ P.1 ∧ P.1 < d ∧ P ∈ places d r) ∧ (number d r P = (net d r).far ↔ P.1 = d) ∧
      (number d r P = (net d r).near ↔ P.1 = 0) ∧ (number d r P < (net d r).n → place d r (number d r P) = P) := by
  simp only [Net.far, Net.near]
  rcases h with h | h | ⟨h₁, h₂, h⟩
  · rw [number_near h]; omega
  · rw [number_far h (by omega)]; omega
  · have := number_lt h h₁ h₂; grind

/-- What is known about the numbers of the ends of a step. -/
theorem ends_cases (odd : d % 2 = 1) (hd : 2 ≤ d) {e : Point × Point} (he : e ∈ steps d r) :
    (number d r e.1 < (net d r).n ↔ 1 ≤ e.1.1) ∧ number d r e.1 ≠ (net d r).far ∧ (number d r e.1 = (net d r).near ↔ e.1.1 = 0) ∧
      (number d r e.1 < (net d r).n → place d r (number d r e.1) = e.1) ∧
    (number d r e.2 < (net d r).n ↔ e.2.1 < d) ∧ number d r e.2 ≠ (net d r).near ∧ (number d r e.2 = (net d r).far ↔ e.2.1 = d) ∧
      (number d r e.2 < (net d r).n → place d r (number d r e.2) = e.2) := by
  obtain ⟨k₁, k₂, k₃, k₄, _⟩ := step_ends odd he
  have h₁ := number_cases (r := r) odd hd (P := e.1) (by grind)
  have h₂ := number_cases (r := r) odd hd (P := e.2) (by grind)
  refine ⟨by grind, fun h => ?_, h₁.2.2.1, h₁.2.2.2, by grind, fun h => ?_, h₂.2.1, h₂.2.2.2⟩
  · have := h₁.2.1.1 h; omega
  · have := h₂.2.2.1.1 h; omega

theorem mem_around_up {e : Point × Point} (odd : d % 2 = 1) (he : e ∈ steps d r) (pos : 1 ≤ e.1.1) :
    (index d r e, if e.2.1 = d then none else some e.2) ∈ around d r e.1 := by
  obtain ⟨δ, hδ, h, _⟩ := (mem_steps odd).1 he
  obtain ⟨P, Q⟩ := e
  have h : Q = shift P δ := h
  subst h
  refine List.mem_flatMap.2 ⟨δ, hδ, List.mem_append_left _ ?_⟩
  rw [if_pos ⟨he, pos⟩]; exact List.mem_singleton_self _

theorem mem_around_down {e : Point × Point} (odd : d % 2 = 1) (he : e ∈ steps d r) (pos : 1 ≤ e.1.1) (low : e.2.1 < d) :
    (index d r e, some e.1) ∈ around d r e.2 := by
  obtain ⟨δ, hδ, h, _⟩ := (mem_steps odd).1 he
  obtain ⟨P, Q⟩ := e
  have h : before Q δ = P := before_of h
  subst h
  refine List.mem_flatMap.2 ⟨δ, hδ, List.mem_append_right _ ?_⟩
  rw [if_pos ⟨he, pos, low⟩]; exact List.mem_singleton_self _

variable (d r) in
/-- **The graph in space**: `(r + 1) (d + 1) / 2` checks on each level. -/
def spaced (odd : d % 2 = 1) (hd : 3 ≤ d) {μ ν : Rat} (inv : μ * ν = 1) (μ₀ : 0 ≤ μ) (ν₀ : 0 ≤ ν) :
    Spaced (net d r) d (d + 1) (d + r + 1) ((r + 1) * (d / 2 + 1)) μ (price d r) (99 / 15) (95 / 15 * μ + 132 / 15 + 91 / 15 * ν) where
  spot := place d r
  steps := around d r
  first := first d r
  row l := grid d r l 1
  inside a ha := by
    have h := (mem_places odd).1 (place_mem ha)
    refine ⟨h.2.1, mem_box.2 ?_⟩
    have := h.1; simp only [Here] at this; omega
  one a ha c hc i joins := by
    obtain ⟨e, he, rfl, h⟩ := joins_step joins
    obtain ⟨_, _, _, k₁, _, _, _, k₂⟩ := ends_cases (r := r) odd (by omega) he
    rcases h with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · rw [k₁ ha, k₂ hc]; exact (steps_apart odd he).1
    · rw [k₁ hc, k₂ ha]; exact (steps_apart odd he).2
  first_all i c joins := by
    obtain ⟨e, he, rfl, h⟩ := joins_step joins
    obtain ⟨_, _, zero, _, less, side, _, k₂⟩ := ends_cases (r := r) odd (by omega) he
    rcases h with ⟨h, rfl⟩ | ⟨h, _⟩
    · have z := zero.1 h
      have one : e.2.1 = 1 := by have := (step_ends odd he).1; omega
      have lt := less.2 (by omega)
      obtain ⟨δ, hδ, h, _, here, _⟩ := (mem_steps odd).1 he
      have b : before e.2 δ = e.1 := before_of h
      refine ⟨lt, List.mem_flatMap.2 ⟨e.2, (mem_grid odd (by omega)).2 ⟨here, by omega, by omega⟩, List.mem_flatMap.2 ⟨δ, hδ, ?_⟩⟩⟩
      rw [b, if_pos ⟨he, z⟩, k₂ lt]; exact List.mem_singleton_self _
    · exact absurd h side
  far_last i a ha joins := by
    obtain ⟨e, he, rfl, h⟩ := joins_step joins
    obtain ⟨pos, side, _, k₁, _, _, last, _⟩ := ends_cases (r := r) odd (by omega) he
    rcases h with ⟨rfl, h⟩ | ⟨_, h⟩
    · have far := last.1 h
      have mem := mem_around_up odd he (pos.1 ha)
      rw [if_pos far] at mem
      rw [k₁ ha]
      exact ⟨by have := (step_ends odd he).2.2.1; omega, mem⟩
    · exact absurd h side
  all i a ha c hc joins := by
    obtain ⟨e, he, rfl, h⟩ := joins_step joins
    obtain ⟨pos, _, _, k₁, less, _, _, k₂⟩ := ends_cases (r := r) odd (by omega) he
    rcases h with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · have mem := mem_around_up odd he (pos.1 ha)
      have := less.1 hc
      rw [if_neg (by omega)] at mem
      rwa [k₁ ha, k₂ hc]
    · rw [k₁ hc, k₂ ha]; exact mem_around_down odd he (pos.1 hc) (less.1 ha)
  row_all a ha := by
    have h := (mem_places odd).1 (place_mem ha)
    exact (mem_grid odd (by omega)).2 ⟨h.1, Nat.le_refl _, Nat.lt_succ_self _⟩
  row_le l := by simp [grid, List.length_flatMap, List.map_const', List.sum_replicate_nat]
  row_level l P hP := by
    simp only [grid, spot, List.mem_flatMap, List.mem_map, List.mem_range] at hP
    obtain ⟨t, _, i, hi, j, _, rfl⟩ := hP; simp only; omega
  first_level s hs := by
    obtain ⟨Q, hQ, hs⟩ := List.mem_flatMap.1 hs
    obtain ⟨δ, _, hs⟩ := List.mem_flatMap.1 hs
    have := (mem_grid odd (by omega)).1 hQ
    split at hs
    · cases List.mem_singleton.1 hs; simp only; omega
    · cases hs
  steps_level P s hs Q hQ := by
    obtain ⟨δ, _, hs⟩ := List.mem_flatMap.1 hs
    rcases List.mem_append.1 hs with hs | hs <;> split at hs
    · next h =>
      cases List.mem_singleton.1 hs
      have := (step_ends odd h.1).2.2.1
      simp only at hQ this
      split at hQ
      · cases hQ
      · cases hQ; omega
    · cases hs
    · next h =>
      cases List.mem_singleton.1 hs
      cases hQ
      exact (step_ends odd h.1).2.1
    · cases hs
  price_nonneg i := fifteenth_nonneg _
  first_price := first_le odd
  steps_price P := around_le inv μ₀ ν₀ P odd

/-- **For every odd distance and every number of rounds**: if any set of steps is hit with probability at most the product of
their prices times `p ≤ 1 / 1000`, a smallest set with the same ends differs from the errors at the near side with
probability at most `(r + 1) (d + 1) / 11 · (1000 p) ^ k / 2 ^ d`. -/
theorem net_bad (d r k : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (k₁ : 1 ≤ k) (hk : 2 * k ≤ d + 1) {p : Rat} (p₁ : 0 ≤ p)
    (p₂ : 1000 * p ≤ 1) {Pr : (Choice → Prop) → Rat} (cover : ∀ (𝓕 : List (List Nat)) {A : Choice → Prop},
      (∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) → Pr A ≤ rsum 𝓕 (wgt fun i => p * price d r i)) :
    Pr ((net d r).Bad 0) ≤ (r + 1) * (d + 1) / 11 * (1000 * p) ^ k / 2 ^ d := by
  have H : Closes 8 2 (1 / 1000) (99 / 15) (95 / 15 * 2 + 132 / 15 + 91 / 15 * (1 / 2)) (2 / 11) := by constructor <;> decide +kernel
  have := every_gap (net_ok odd (by omega)) (fun _ _ => rfl) (spaced d r odd hd (by decide +kernel) (by decide) (by decide +kernel)) H
    (by omega) k₁ hk p₁ (by grind) cover
  have W : (((r + 1) * (d / 2 + 1) : Nat) : Rat) * (2 / 11) = (r + 1) * (d + 1) / 11 := by
    obtain ⟨h, rfl⟩ : ∃ h, d = 2 * h + 1 := ⟨d / 2, by omega⟩
    rw [show (2 * h + 1) / 2 = h by omega]
    simp only [Rat.natCast_add, Rat.natCast_mul, Rat.natCast_ofNat]; grind
  rwa [W, show p / (1 / 1000) = 1000 * p by grind] at this

/-- The same for `p ≤ 1 / 10000`, where each step of the distance gains a factor of ten. -/
theorem net_bad_small (d r k : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (k₁ : 1 ≤ k) (hk : 2 * k ≤ d + 1) {p : Rat} (p₁ : 0 ≤ p)
    (p₂ : 10000 * p ≤ 1) {Pr : (Choice → Prop) → Rat} (cover : ∀ (𝓕 : List (List Nat)) {A : Choice → Prop},
      (∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) → Pr A ≤ rsum 𝓕 (wgt fun i => p * price d r i)) :
    Pr ((net d r).Bad 0) ≤ (r + 1) * (d + 1) / 5 * (10000 * p) ^ k / 10 ^ d := by
  have H : Closes 40 10 (1 / 10000) (99 / 15) (95 / 15 * 10 + 132 / 15 + 91 / 15 * (1 / 10)) (2 / 5) := by constructor <;> decide +kernel
  have := every_gap (net_ok odd (by omega)) (fun _ _ => rfl) (spaced d r odd hd (by decide +kernel) (by decide) (by decide +kernel)) H
    (by omega) k₁ hk p₁ (by grind) cover
  have W : (((r + 1) * (d / 2 + 1) : Nat) : Rat) * (2 / 5) = (r + 1) * (d + 1) / 5 := by
    obtain ⟨h, rfl⟩ : ∃ h, d = 2 * h + 1 := ⟨d / 2, by omega⟩
    rw [show (2 * h + 1) / 2 = h by omega]
    simp only [Rat.natCast_add, Rat.natCast_mul, Rat.natCast_ofNat]; grind
  rwa [W, show p / (1 / 10000) = 10000 * p by grind] at this

end LerProof.Memory
