import LerProof.EveryWord
import LerProof.EveryTable
/-!
# How much can spoil a word, as a program

`Word.harm` has sums over all arcs, for one arc and for two.  All these sums are digits of one number (`Word.packed`): each arc is a multiple of a few fixed numbers, one for each kind
of sum.  `Word.count` is the program for one word, and `count_spec` says that its answer is large enough.  An answer above `2 ^ K` says nothing: such a word counts as if it always
failed.
-/
namespace LerProof
open DecoderProof
open Memory (add_le raise raise_nonneg raise_sum)

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

namespace Word

/-! ## All sums as digits of one number -/

section
variable (d : Nat)

/-- The places of an arc in the sums over one arc. -/
def spots₀ (e : Nat × Nat) (f : Nat → Nat) : Nat := (if e.2 < d then f 1 else 0) + ((if 1 ≤ e.1 then f 2 else 0) + if 1 ≤ e.1 ∧ e.2 < d then f 3 else 0)
/-- The places in the sums `before`, `after` and `around`, for each level. -/
def spots₁ (e : Nat × Nat) (f : Nat → Nat) : Nat := nsum (levels d) fun v => (if e.2 ≤ v then f (6 * v) else 0) + ((if e.1 = v then f (6 * v + 1) else 0) + if e.1 ≤ v ∧ v ≤ e.2 then f (6 * v + 2) else 0)
/-- The places in the sums `over`. -/
def spots₂ (e : Nat × Nat) (f : Nat → Nat) : Nat := nsum (levels d) fun v => if e.1 < v ∧ v < e.2 ∧ e.2 < d then f (6 * v + 3) else 0
/-- The place in the sums `across`. -/
def spots₃ (e : Nat × Nat) (f : Nat → Nat) : Nat := nsum (levels d) fun v => if e.1 = v then f (6 * v + 4) else 0
/-- The place in the sums `within`. -/
def spots₄ (e : Nat × Nat) (f : Nat → Nat) : Nat := nsum (levels d) fun v => if e.1 = v ∧ e.2 < d then f (6 * v + 5) else 0

/-- What one arc adds: `m` is how often it is there, `t` and `h` are its numbers. -/
def entry (e : Nat × Nat) (m t h x₁ x₂ x₃ x₄ : Nat) (f : Nat → Nat) : Nat :=
  m * (t * f 0 + h * (spots₀ d e f + (2 ^ x₁ * spots₁ d e f + (2 ^ x₂ * spots₂ d e f + (2 ^ x₃ * spots₃ d e f + 2 ^ x₄ * spots₄ d e f)))))
end

variable {d : Nat}

private theorem adds_if (p : Prop) [Decidable p] (g : Nat) : Adds fun f => if p then f g else 0 := by
  split
  · exact .one g
  · exact .zero

theorem entry_adds (e : Nat × Nat) (m t h x₁ x₂ x₃ x₄ : Nat) : Adds (entry d e m t h x₁ x₂ x₃ x₄) :=
  .times _ (.add (.times _ (.one 0)) (.times _ (.add (.add (adds_if _ _) (.add (adds_if _ _) (adds_if _ _)))
    (.add (.times _ (.sum _ fun _ _ => .add (adds_if _ _) (.add (adds_if _ _) (adds_if _ _)))) (.add (.times _ (.sum _ fun _ _ => adds_if _ _))
      (.add (.times _ (.sum _ fun _ _ => adds_if _ _)) (.times _ (.sum _ fun _ _ => adds_if _ _))))))))

theorem nsum_levels {v : Nat} (hv : v ∈ levels d) (g : Nat → Nat) : (nsum (levels d) fun u => if u = v then g u else 0) = g v := by
  have : ∀ (n s : Nat), s ≤ v → v < s + n → (nsum (List.range' s n) fun u => if u = v then g u else 0) = g v := by
    intro n
    induction n with
    | zero => intro s h h'; omega
    | succ n ih =>
      intro s h h'
      rw [List.range'_succ, nsum_cons]
      by_cases e : s = v
      · subst e
        rw [if_pos rfl, nsum_zero fun u hu => if_neg (by have := List.mem_range'_1.1 hu; omega), Nat.add_zero]
      · rw [if_neg e, Nat.zero_add, ih (s + 1) (by omega) (by omega)]
  have h := (mem_levels d).1 hv
  exact this _ _ h.1 (by omega)

/-- **The digits of what one arc adds.** -/
theorem entry_digits (e : Nat × Nat) (m t h x₁ x₂ x₃ x₄ : Nat) :
    let s := entry d e m t h x₁ x₂ x₃ x₄
    (s fun g => if g = 0 then 1 else 0) = m * t ∧ (s fun g => if g = 1 then 1 else 0) = m * (h * if e.2 < d then 1 else 0) ∧ (s fun g => if g = 2 then 1 else 0) = m * (h * if 1 ≤ e.1 then 1 else 0) ∧
    (s fun g => if g = 3 then 1 else 0) = m * (h * if 1 ≤ e.1 ∧ e.2 < d then 1 else 0) ∧
    ∀ v ∈ levels d, (s fun g => if g = 6 * v then 1 else 0) = m * (h * (2 ^ x₁ * if e.2 ≤ v then 1 else 0)) ∧ (s fun g => if g = 6 * v + 1 then 1 else 0) = m * (h * (2 ^ x₁ * if e.1 = v then 1 else 0)) ∧
      (s fun g => if g = 6 * v + 2 then 1 else 0) = m * (h * (2 ^ x₁ * if e.1 ≤ v ∧ v ≤ e.2 then 1 else 0)) ∧ (s fun g => if g = 6 * v + 3 then 1 else 0) = m * (h * (2 ^ x₂ * if e.1 < v ∧ v < e.2 ∧ e.2 < d then 1 else 0)) ∧
      (s fun g => if g = 6 * v + 4 then 1 else 0) = m * (h * (2 ^ x₃ * if e.1 = v then 1 else 0)) ∧ (s fun g => if g = 6 * v + 5 then 1 else 0) = m * (h * (2 ^ x₄ * if e.1 = v ∧ e.2 < d then 1 else 0)) := by
  -- one sum over the levels
  have low {c : Nat} (hc : c < 6) : spots₁ d e (fun g => if g = c then 1 else 0) = 0 ∧ spots₂ d e (fun g => if g = c then 1 else 0) = 0 ∧ spots₃ d e (fun g => if g = c then 1 else 0) = 0 ∧
      spots₄ d e (fun g => if g = c then 1 else 0) = 0 := by
    have none {F : Nat → Nat} (h : ∀ u, 1 ≤ u → F u = 0) : nsum (levels d) F = 0 := nsum_zero fun u hu => h u ((mem_levels d).1 hu).1
    refine ⟨none fun u hu => ?_, none fun u hu => ?_, none fun u hu => ?_, none fun u hu => ?_⟩ <;> dsimp only
    · rw [if_neg (show ¬6 * u = c by omega), if_neg (show ¬6 * u + 1 = c by omega), if_neg (show ¬6 * u + 2 = c by omega)]; simp
    · rw [if_neg (show ¬6 * u + 3 = c by omega)]; simp
    · rw [if_neg (show ¬6 * u + 4 = c by omega)]; simp
    · rw [if_neg (show ¬6 * u + 5 = c by omega)]; simp
  have high {v : Nat} (hv : v ∈ levels d) (k : Nat) : spots₀ d e (fun g => if g = 6 * v + k then 1 else 0) = 0 := by
    have := ((mem_levels d).1 hv).1
    unfold spots₀; dsimp only
    rw [if_neg (show ¬1 = 6 * v + k by omega), if_neg (show ¬2 = 6 * v + k by omega), if_neg (show ¬3 = 6 * v + k by omega)]; simp
  have at_ {v : Nat} (hv : v ∈ levels d) {F : Nat → Nat} {p : Prop} [Decidable p] (h : ∀ u, F u = if u = v then (if p then 1 else 0) else 0) : nsum (levels d) F = if p then 1 else 0 :=
    (nsum_congr fun u _ => h u).trans (nsum_levels hv _)
  have nil {F : Nat → Nat} (h : ∀ u, F u = 0) : nsum (levels d) F = 0 := nsum_zero fun u _ => h u
  intro s
  refine ⟨?_, ?_, ?_, ?_, fun v hv => ⟨?_, ?_, ?_, ?_, ?_, ?_⟩⟩
  · obtain ⟨a, b, c, g⟩ := low (c := 0) (by decide)
    simp only [s, entry, a, b, c, g, spots₀]; simp
  · obtain ⟨a, b, c, g⟩ := low (c := 1) (by decide)
    simp only [s, entry, a, b, c, g, spots₀]; simp
  · obtain ⟨a, b, c, g⟩ := low (c := 2) (by decide)
    simp only [s, entry, a, b, c, g, spots₀]; simp
  · obtain ⟨a, b, c, g⟩ := low (c := 3) (by decide)
    simp only [s, entry, a, b, c, g, spots₀]; simp
  · have v₁ := ((mem_levels d).1 hv).1
    have a := high hv 0
    have b : spots₁ d e (fun g => if g = 6 * v then 1 else 0) = if e.2 ≤ v then 1 else 0 := at_ hv fun u => by
      dsimp only; rw [if_neg (show ¬6 * u + 1 = 6 * v by omega), if_neg (show ¬6 * u + 2 = 6 * v by omega)]
      by_cases h : u = v
      · subst h; simp
      · rw [if_neg (show ¬6 * u = 6 * v by omega), if_neg h]; simp
    have c : spots₂ d e (fun g => if g = 6 * v then 1 else 0) = 0 := nil fun u => by dsimp only; rw [if_neg (show ¬6 * u + 3 = 6 * v by omega)]; simp
    have f : spots₃ d e (fun g => if g = 6 * v then 1 else 0) = 0 := nil fun u => by dsimp only; rw [if_neg (show ¬6 * u + 4 = 6 * v by omega)]; simp
    have g : spots₄ d e (fun g => if g = 6 * v then 1 else 0) = 0 := nil fun u => by dsimp only; rw [if_neg (show ¬6 * u + 5 = 6 * v by omega)]; simp
    simp only [Nat.add_zero] at a
    simp only [s, entry, a, b, c, f, g]; rw [if_neg (show ¬0 = 6 * v by omega)]; simp
  · have a := high hv 1
    have b : spots₁ d e (fun g => if g = 6 * v + 1 then 1 else 0) = if e.1 = v then 1 else 0 := at_ hv fun u => by
      dsimp only; rw [if_neg (show ¬6 * u = 6 * v + 1 by omega), if_neg (show ¬6 * u + 2 = 6 * v + 1 by omega)]
      by_cases h : u = v
      · subst h; simp
      · rw [if_neg (show ¬6 * u + 1 = 6 * v + 1 by omega), if_neg h]; simp
    have c : spots₂ d e (fun g => if g = 6 * v + 1 then 1 else 0) = 0 := nil fun u => by dsimp only; rw [if_neg (show ¬6 * u + 3 = 6 * v + 1 by omega)]; simp
    have f : spots₃ d e (fun g => if g = 6 * v + 1 then 1 else 0) = 0 := nil fun u => by dsimp only; rw [if_neg (show ¬6 * u + 4 = 6 * v + 1 by omega)]; simp
    have g : spots₄ d e (fun g => if g = 6 * v + 1 then 1 else 0) = 0 := nil fun u => by dsimp only; rw [if_neg (show ¬6 * u + 5 = 6 * v + 1 by omega)]; simp
    simp only [s, entry, a, b, c, f, g]; rw [if_neg (show ¬0 = 6 * v + 1 by omega)]; simp
  · have a := high hv 2
    have b : spots₁ d e (fun g => if g = 6 * v + 2 then 1 else 0) = if e.1 ≤ v ∧ v ≤ e.2 then 1 else 0 := at_ hv fun u => by
      dsimp only; rw [if_neg (show ¬6 * u = 6 * v + 2 by omega), if_neg (show ¬6 * u + 1 = 6 * v + 2 by omega)]
      by_cases h : u = v
      · subst h; simp
      · rw [if_neg (show ¬6 * u + 2 = 6 * v + 2 by omega), if_neg h]; simp
    have c : spots₂ d e (fun g => if g = 6 * v + 2 then 1 else 0) = 0 := nil fun u => by dsimp only; rw [if_neg (show ¬6 * u + 3 = 6 * v + 2 by omega)]; simp
    have f : spots₃ d e (fun g => if g = 6 * v + 2 then 1 else 0) = 0 := nil fun u => by dsimp only; rw [if_neg (show ¬6 * u + 4 = 6 * v + 2 by omega)]; simp
    have g : spots₄ d e (fun g => if g = 6 * v + 2 then 1 else 0) = 0 := nil fun u => by dsimp only; rw [if_neg (show ¬6 * u + 5 = 6 * v + 2 by omega)]; simp
    simp only [s, entry, a, b, c, f, g]; rw [if_neg (show ¬0 = 6 * v + 2 by omega)]; simp
  · have a := high hv 3
    have b : spots₁ d e (fun g => if g = 6 * v + 3 then 1 else 0) = 0 := nil fun u => by
      dsimp only; rw [if_neg (show ¬6 * u = 6 * v + 3 by omega), if_neg (show ¬6 * u + 1 = 6 * v + 3 by omega), if_neg (show ¬6 * u + 2 = 6 * v + 3 by omega)]; simp
    have c : spots₂ d e (fun g => if g = 6 * v + 3 then 1 else 0) = if e.1 < v ∧ v < e.2 ∧ e.2 < d then 1 else 0 := at_ hv fun u => by
      dsimp only
      by_cases h : u = v
      · subst h; simp
      · rw [if_neg (show ¬6 * u + 3 = 6 * v + 3 by omega), if_neg h]; simp
    have f : spots₃ d e (fun g => if g = 6 * v + 3 then 1 else 0) = 0 := nil fun u => by dsimp only; rw [if_neg (show ¬6 * u + 4 = 6 * v + 3 by omega)]; simp
    have g : spots₄ d e (fun g => if g = 6 * v + 3 then 1 else 0) = 0 := nil fun u => by dsimp only; rw [if_neg (show ¬6 * u + 5 = 6 * v + 3 by omega)]; simp
    simp only [s, entry, a, b, c, f, g]; rw [if_neg (show ¬0 = 6 * v + 3 by omega)]; simp
  · have a := high hv 4
    have b : spots₁ d e (fun g => if g = 6 * v + 4 then 1 else 0) = 0 := nil fun u => by
      dsimp only; rw [if_neg (show ¬6 * u = 6 * v + 4 by omega), if_neg (show ¬6 * u + 1 = 6 * v + 4 by omega), if_neg (show ¬6 * u + 2 = 6 * v + 4 by omega)]; simp
    have c : spots₂ d e (fun g => if g = 6 * v + 4 then 1 else 0) = 0 := nil fun u => by dsimp only; rw [if_neg (show ¬6 * u + 3 = 6 * v + 4 by omega)]; simp
    have f : spots₃ d e (fun g => if g = 6 * v + 4 then 1 else 0) = if e.1 = v then 1 else 0 := at_ hv fun u => by
      dsimp only
      by_cases h : u = v
      · subst h; simp
      · rw [if_neg (show ¬6 * u + 4 = 6 * v + 4 by omega), if_neg h]; simp
    have g : spots₄ d e (fun g => if g = 6 * v + 4 then 1 else 0) = 0 := nil fun u => by dsimp only; rw [if_neg (show ¬6 * u + 5 = 6 * v + 4 by omega)]; simp
    simp only [s, entry, a, b, c, f, g]; rw [if_neg (show ¬0 = 6 * v + 4 by omega)]; simp
  · have a := high hv 5
    have b : spots₁ d e (fun g => if g = 6 * v + 5 then 1 else 0) = 0 := nil fun u => by
      dsimp only; rw [if_neg (show ¬6 * u = 6 * v + 5 by omega), if_neg (show ¬6 * u + 1 = 6 * v + 5 by omega), if_neg (show ¬6 * u + 2 = 6 * v + 5 by omega)]; simp
    have c : spots₂ d e (fun g => if g = 6 * v + 5 then 1 else 0) = 0 := nil fun u => by dsimp only; rw [if_neg (show ¬6 * u + 3 = 6 * v + 5 by omega)]; simp
    have f : spots₃ d e (fun g => if g = 6 * v + 5 then 1 else 0) = 0 := nil fun u => by dsimp only; rw [if_neg (show ¬6 * u + 4 = 6 * v + 5 by omega)]; simp
    have g : spots₄ d e (fun g => if g = 6 * v + 5 then 1 else 0) = if e.1 = v ∧ e.2 < d then 1 else 0 := at_ hv fun u => by
      dsimp only
      by_cases h : u = v
      · subst h; simp
      · rw [if_neg (show ¬6 * u + 5 = 6 * v + 5 by omega), if_neg h]; simp
    simp only [s, entry, a, b, c, f, g]; rw [if_neg (show ¬0 = 6 * v + 5 by omega)]; simp

/-! ## The sums -/

theorem le_over {a b c : Rat} (hc : 0 < c) (h : a * c ≤ b) : a ≤ b / c := by
  have := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.inv_pos.2 hc))
  rwa [Rat.mul_assoc, Rat.mul_inv_cancel _ (Rat.ne_of_gt hc), Rat.mul_one] at this

/-- A power of two is at least the factor. -/
theorem raise_two {m : Int} {k n : Nat} (h : m + n ≤ k) : raise 2 (1 / 2) m ≤ ((2 ^ k : Nat) : Rat) / ((2 ^ n : Nat) : Rat) := by
  have pos (j : Nat) : (0 : Rat) < ((2 ^ j : Nat) : Rat) := by exact_mod_cast Nat.two_pow_pos j
  have cast (j : Nat) : ((2 ^ j : Nat) : Rat) = (2 : Rat) ^ j := by rw [Rat.natCast_pow]; rfl
  refine le_over (pos n) ?_
  unfold raise
  split
  · next h₀ =>
    rw [cast, cast, ← LerProof.pow_add, ← cast, ← cast]
    exact Rat.natCast_le_natCast.2 (Nat.pow_le_pow_right (by omega) (by omega))
  · next h₀ =>
    by_cases le : (-m).toNat ≤ n
    · have : (2 : Rat) ^ n = 2 ^ (-m).toNat * 2 ^ (n - (-m).toNat) := by rw [← LerProof.pow_add]; congr 1; omega
      rw [cast, this, ← Rat.mul_assoc, ← LerProof.mul_pow, show (1 : Rat) / 2 * 2 = 1 by grind, LerProof.one_pow', Rat.one_mul, ← cast]
      exact Rat.natCast_le_natCast.2 (Nat.pow_le_pow_right (by omega) (by omega))
    · have : (1 / 2 : Rat) ^ (-m).toNat * ((2 ^ n : Nat) : Rat) = (1 / 2) ^ ((-m).toNat - n) := by
        rw [cast, show (-m).toNat = ((-m).toNat - n) + n by omega, LerProof.pow_add, Rat.mul_assoc, ← LerProof.mul_pow, show (1 : Rat) / 2 * 2 = 1 by grind, LerProof.one_pow', Rat.mul_one,
          Nat.add_sub_cancel]
      rw [this]
      have one (j : Nat) : (1 / 2 : Rat) ^ j ≤ 1 := by
        induction j with
        | zero => rw [Rat.pow_zero]; exact Rat.le_refl
        | succ j ih => rw [Rat.pow_succ]; have := Rat.pow_nonneg (n := j) (show (0 : Rat) ≤ 1 / 2 by grind); grind
      refine Rat.le_trans (one _) ?_
      exact_mod_cast (Nat.two_pow_pos k)

section
variable (w : Word) (d o : Nat) (Φ : Nat → Nat) (T H : Nat × Nat → Nat)

/-- What an arc adds to the sums: `Φ v` is `o` more than what the levels below `v` weigh. -/
def item (e : Nat × Nat) : (Nat → Nat) → Nat :=
  entry d e (w.twice e.1 * w.twice e.2) (T e) (H e) (Φ e.2 + o - Φ e.1) (4 * o - Φ e.1 - Φ e.2) (Φ e.1 + Φ e.2) (Φ e.1 + o - Φ e.2)

/-- All arcs together. -/
def packed (f : Nat → Nat) : Nat := nsum (ends d) fun e => w.item d o Φ T H e f

theorem packed_adds : Adds (w.packed d o Φ T H) := .sum _ fun _ _ => entry_adds ..

/-- One of the sums. -/
def row (p : Nat) : Nat := w.packed d o Φ T H fun g => if g = p then 1 else 0
end

variable {w : Word} {d o : Nat} {y : Nat → Nat} {Φ : Nat → Nat} {T H : Nat × Nat → Nat} {t h : Nat × Nat → Rat} {Ut Uh : Nat}

theorem packed_dig {E : Nat} (small : w.packed d o Φ T H (fun _ => 1) < E) (p : Nat) : dig E (w.packed d o Φ T H fun g => E ^ g) p = w.row d o Φ T H p :=
  (packed_adds w d o Φ T H).digit small p

/-- One of the sums over all arcs, each with a factor `f`. -/
theorem all_le {u c : Rat} (c₀ : 0 ≤ c) (h₀ : ∀ e, 0 ≤ h e) (hh : ∀ e ∈ ends d, h e ≤ H e * u) {f : Nat × Nat → Rat} {F : Nat × Nat → Nat} (hf : ∀ e ∈ ends d, f e ≤ F e * c) {p : Nat}
    (is : ∀ e ∈ ends d, w.item d o Φ T H e (fun g => if g = p then 1 else 0) = (w.twice e.1 * w.twice e.2) * (H e * F e)) :
    w.all d h f ≤ w.row d o Φ T H p * (c * u) := by
  unfold all row packed
  rw [nsum_cast, Rat.mul_comm (rsum _ _), ← rsum_mul]
  refine rsum_le fun e he => ?_
  rw [is e he, often, Rat.natCast_mul (w.twice e.1 * w.twice e.2), Rat.natCast_mul (H e)]
  have m₀ : (0 : Rat) ≤ ((w.twice e.1 * w.twice e.2 : Nat) : Rat) := Rat.natCast_nonneg
  have F₀ : (0 : Rat) ≤ F e * c := Rat.mul_nonneg Rat.natCast_nonneg c₀
  generalize ((w.twice e.1 * w.twice e.2 : Nat) : Rat) = m at *
  refine Rat.le_trans (Rat.mul_le_mul_of_nonneg_right (hf e he) (Rat.mul_nonneg m₀ (h₀ e))) ?_
  refine Rat.le_trans (Rat.mul_le_mul_of_nonneg_left (Rat.mul_le_mul_of_nonneg_left (hh e he) m₀) F₀) (le_of_same ?_)
  grind

theorem all_nonneg (h₀ : ∀ e, 0 ≤ h e) {f : Nat × Nat → Rat} (f₀ : ∀ e, 0 ≤ f e) : 0 ≤ w.all d h f := rsum_nonneg fun e _ => Rat.mul_nonneg (f₀ e) (often_nonneg h₀ e)

theorem ends_le {e : Nat × Nat} (he : e ∈ ends d) : e.1 ≤ d ∧ e.2 ≤ d := by
  rcases List.mem_append.1 he with he | he
  · have := mem_nears he; omega
  rcases List.mem_append.1 he with he | he
  · have := mem_fars he; omega
  · have := mem_mids he; omega

private theorem mul_le {a b a' b' : Rat} (a₀ : 0 ≤ a) (b₀ : 0 ≤ b) (h : a ≤ a') (h' : b ≤ b') : a * b ≤ a' * b' :=
  Rat.le_trans (Rat.mul_le_mul_of_nonneg_left h' a₀) (Rat.mul_le_mul_of_nonneg_right h (Rat.le_trans b₀ h'))

/-- All pairs of arcs, from the sums over one. -/
theorem both_le {u i : Rat} (i₀ : 0 ≤ i) (hi : ((2 ^ o : Nat) : Rat) * i = 1) (h₀ : ∀ e, 0 ≤ h e) (hh : ∀ e ∈ ends d, h e ≤ H e * u) (hΦ : ∀ v ≤ d, (Φ v : Int) = o + w.rise y v) :
    let R := w.row d o Φ T H
    w.both d y h 2 (1 / 2) ≤ (nsum (levels d) fun v => (R (6 * v) * R (6 * v + 1) + R (6 * v + 2) * R (6 * v + 5)) * 2 ^ (2 * o) + R (6 * v + 3) * R (6 * v + 4) : Nat) * (i * i * (i * i) * (u * u)) := by
  intro R
  have digits (e : Nat × Nat) := entry_digits (d := d) e (w.twice e.1 * w.twice e.2) (T e) (H e) (Φ e.2 + o - Φ e.1) (4 * o - Φ e.1 - Φ e.2) (Φ e.1 + Φ e.2) (Φ e.1 + o - Φ e.2)
  have half₀ : (0 : Rat) ≤ 1 / 2 := by grind
  have r₀ (m : Int) : 0 ≤ raise 2 (1 / 2) m := raise_nonneg (by grind) half₀ m
  have ii₀ := Rat.mul_nonneg i₀ i₀
  -- the factors
  have pow₁ {m : Int} {k : Nat} (h : m + o ≤ k) : raise 2 (1 / 2) m ≤ (2 ^ k : Nat) * i := by
    refine Rat.le_trans (raise_two h) (le_of_same ?_)
    rw [Rat.div_def, show ((2 ^ o : Nat) : Rat)⁻¹ = i by
      have p₀ : (0 : Rat) < ((2 ^ o : Nat) : Rat) := by exact_mod_cast Nat.two_pow_pos o
      have := Rat.mul_inv_cancel _ (Rat.ne_of_gt p₀); grind]
  have pow₂ {m : Int} {k : Nat} (h : m + 2 * o ≤ k) : raise 2 (1 / 2) m ≤ (2 ^ k : Nat) * (i * i) := by
    refine Rat.le_trans (raise_two (m := m) (k := k) (n := 2 * o) (by omega)) (le_of_same ?_)
    rw [Rat.div_def, show ((2 ^ (2 * o) : Nat) : Rat)⁻¹ = i * i by
      have p₀ : (0 : Rat) < ((2 ^ (2 * o) : Nat) : Rat) := by exact_mod_cast Nat.two_pow_pos _
      have a := Rat.mul_inv_cancel _ (Rat.ne_of_gt p₀)
      have b : ((2 ^ (2 * o) : Nat) : Rat) = (2 ^ o : Nat) * (2 ^ o : Nat) := by rw [← Rat.natCast_mul, ← Nat.pow_add]; congr 2; omega
      generalize ((2 ^ (2 * o) : Nat) : Rat)⁻¹ = z at *
      rw [b] at a; grind]
  have pick {p : Prop} [Decidable p] {x c : Rat} {k : Nat} (h : p → x ≤ (2 ^ k : Nat) * c) : (if p then x else 0) ≤ ((2 ^ k * if p then 1 else 0 : Nat) : Rat) * c := by
    by_cases hp : p
    · rw [if_pos hp, if_pos hp, Nat.mul_one]; exact h hp
    · rw [if_neg hp, if_neg hp, Nat.mul_zero]; exact le_of_same (Rat.zero_mul _).symm
  unfold both
  rw [nsum_cast, Rat.mul_comm (rsum _ _), ← rsum_mul]
  refine rsum_le fun v hv => ?_
  have k {e : Nat × Nat} (he : e ∈ ends d) : (Φ e.1 : Int) = o + w.rise y e.1 ∧ (Φ e.2 : Int) = o + w.rise y e.2 := ⟨hΦ _ (ends_le he).1, hΦ _ (ends_le he).2⟩
  have n₁ : 0 ≤ w.all d h (w.before y 2 (1 / 2) v) := all_nonneg h₀ fun e => by unfold before; split; exact r₀ _; exact Rat.le_refl
  have n₂ : 0 ≤ w.all d h (w.after y 2 (1 / 2) v) := all_nonneg h₀ fun e => by unfold after; split; exact r₀ _; exact Rat.le_refl
  have n₃ : 0 ≤ w.all d h (w.over d y 2 (1 / 2) v) := all_nonneg h₀ fun e => by unfold over; split; exact r₀ _; exact Rat.le_refl
  have n₄ : 0 ≤ w.all d h (w.across y 2 (1 / 2) v) := all_nonneg h₀ fun e => by unfold across; split; exact r₀ _; exact Rat.le_refl
  have n₅ : 0 ≤ w.all d h (w.around y 2 (1 / 2) v) := all_nonneg h₀ fun e => by unfold around; split; exact r₀ _; exact Rat.le_refl
  have n₆ : 0 ≤ w.all d h (w.within d y 2 (1 / 2) v) := all_nonneg h₀ fun e => by unfold within; split; exact r₀ _; exact Rat.le_refl
  have a₁ : w.all d h (w.before y 2 (1 / 2) v) ≤ R (6 * v) * (i * u) := all_le i₀ h₀ hh (fun e he => pick fun _ => pow₁ (by have := k he; omega)) fun e _ => ((digits e).2.2.2.2 v hv).1
  have a₂ : w.all d h (w.after y 2 (1 / 2) v) ≤ R (6 * v + 1) * (i * u) := all_le i₀ h₀ hh (fun e he => pick fun _ => pow₁ (by have := k he; omega)) fun e _ => ((digits e).2.2.2.2 v hv).2.1
  have a₃ : w.all d h (w.over d y 2 (1 / 2) v) ≤ R (6 * v + 3) * (i * i * u) := all_le ii₀ h₀ hh (fun e he => pick fun _ => pow₂ (by have := k he; omega)) fun e _ => ((digits e).2.2.2.2 v hv).2.2.2.1
  have a₄ : w.all d h (w.across y 2 (1 / 2) v) ≤ R (6 * v + 4) * (i * i * u) := all_le ii₀ h₀ hh (fun e he => pick fun _ => pow₂ (by have := k he; omega)) fun e _ => ((digits e).2.2.2.2 v hv).2.2.2.2.1
  have a₅ : w.all d h (w.around y 2 (1 / 2) v) ≤ R (6 * v + 2) * (i * u) := all_le i₀ h₀ hh (fun e he => pick fun _ => pow₁ (by have := k he; omega)) fun e _ => ((digits e).2.2.2.2 v hv).2.2.1
  have a₆ : w.all d h (w.within d y 2 (1 / 2) v) ≤ R (6 * v + 5) * (i * u) := all_le i₀ h₀ hh (fun e he => pick fun _ => pow₁ (by have := k he; omega)) fun e _ => ((digits e).2.2.2.2 v hv).2.2.2.2.2
  refine Rat.le_trans (add_le (mul_le n₁ n₂ a₁ a₂) (add_le (mul_le n₃ n₄ a₃ a₄) (mul_le n₅ n₆ a₅ a₆))) (le_of_same ?_)
  have two : ((2 ^ (2 * o) : Nat) : Rat) = (2 ^ o : Nat) * (2 ^ o : Nat) := by rw [← Rat.natCast_mul, ← Nat.pow_add]; congr 2; omega
  rw [Rat.natCast_add, Rat.natCast_mul (_ + _), Rat.natCast_add, Rat.natCast_mul, Rat.natCast_mul, Rat.natCast_mul, two]
  generalize ((2 ^ o : Nat) : Rat) = P at *
  clear a₁ a₂ a₃ a₄ a₅ a₆ n₁ n₂ n₃ n₄ n₅ n₆ pick pow₁ pow₂ two digits
  generalize (R (6 * v) : Rat) = b₁, (R (6 * v + 1) : Rat) = b₂, (R (6 * v + 2) : Rat) = b₃, (R (6 * v + 3) : Rat) = b₄, (R (6 * v + 4) : Rat) = b₅, (R (6 * v + 5) : Rat) = b₆
  have : P * P * (i * i * (i * i)) = i * i := by grind
  grind

/-- **What can spoil a word, as a fraction.** -/
theorem harm_le (Ut₀ : 0 < Ut) (Uh₀ : 0 < Uh) (h₀ : ∀ e, 0 ≤ h e) (ht : ∀ e ∈ ends d, t e ≤ (T e : Rat) / Ut) (hh : ∀ e ∈ ends d, h e ≤ (H e : Rat) / Uh)
    (hΦ : ∀ v ≤ d, (Φ v : Int) = o + w.rise y v) {s m : Nat} (hs : (s : Int) ≤ w.slack d y) (hm : w.heavy d y ≤ m) :
    let R := w.row d o Φ T H
    let Q := nsum (levels d) fun v => (R (6 * v) * R (6 * v + 1) + R (6 * v + 2) * R (6 * v + 5)) * 2 ^ (2 * o) + R (6 * v + 3) * R (6 * v + 4)
    w.harm d y h 2 (1 / 2) (17 / 16) t ≤ ((R 0 * (16 * 2 ^ (4 * o + s) * Uh ^ 3) + Q * (32 * Ut * Uh) + 17 * Ut * (R 1 * R 2 * R 3) * 2 ^ (4 * o + m) : Nat) : Rat) /
      ((Ut * (16 * 2 ^ (4 * o + s) * Uh ^ 3) : Nat) : Rat) := by
  intro R Q
  obtain ⟨u, u₀, hu⟩ : ∃ u : Rat, 0 ≤ u ∧ (Uh : Rat) * u = 1 := by
    have p₀ : (0 : Rat) < Uh := by exact_mod_cast Uh₀
    exact ⟨_, Rat.le_of_lt (Rat.inv_pos.2 p₀), Rat.mul_inv_cancel _ (Rat.ne_of_gt p₀)⟩
  obtain ⟨z, z₀, hz⟩ : ∃ u : Rat, 0 ≤ u ∧ (Ut : Rat) * u = 1 := by
    have p₀ : (0 : Rat) < Ut := by exact_mod_cast Ut₀
    exact ⟨_, Rat.le_of_lt (Rat.inv_pos.2 p₀), Rat.mul_inv_cancel _ (Rat.ne_of_gt p₀)⟩
  have two (n : Nat) : ∃ i : Rat, 0 ≤ i ∧ ((2 ^ n : Nat) : Rat) * i = 1 := by
    have p₀ : (0 : Rat) < ((2 ^ n : Nat) : Rat) := by exact_mod_cast Nat.two_pow_pos n
    exact ⟨_, Rat.le_of_lt (Rat.inv_pos.2 p₀), Rat.mul_inv_cancel _ (Rat.ne_of_gt p₀)⟩
  obtain ⟨i, i₀, hi⟩ := two o
  obtain ⟨j, j₀, hj⟩ := two s
  have frac {a c n : Rat} (h : c * n = 1) : a / c = a * n := by
    have : c ≠ 0 := by rintro rfl; rw [Rat.zero_mul] at h; exact absurd h (by decide)
    have := Rat.mul_inv_cancel _ this
    rw [Rat.div_def]; grind
  have hh' : ∀ e ∈ ends d, h e ≤ H e * u := fun e he => by have := hh e he; rwa [frac hu] at this
  have ht' : ∀ e ∈ ends d, t e ≤ T e * z := fun e he => by have := ht e he; rwa [frac hz] at this
  have digits (e : Nat × Nat) := entry_digits (d := d) e (w.twice e.1 * w.twice e.2) (T e) (H e) (Φ e.2 + o - Φ e.1) (4 * o - Φ e.1 - Φ e.2) (Φ e.1 + Φ e.2) (Φ e.1 + o - Φ e.2)
  have half₀ : (0 : Rat) ≤ 1 / 2 := by grind
  have r₀ (m : Int) : 0 ≤ raise 2 (1 / 2) m := raise_nonneg (by grind) half₀ m
  have o₀ := often_nonneg (w := w) h₀
  -- the sums over one arc
  have one : rsum (ends d) (w.often t) ≤ R 0 * z := by
    show _ ≤ ((w.packed d o Φ T H _ : Nat) : Rat) * z
    rw [packed, nsum_cast, Rat.mul_comm, ← rsum_mul]
    refine rsum_le fun e he => ?_
    rw [show w.item d o Φ T H e (fun g => if g = 0 then 1 else 0) = _ from (digits e).1, often, Rat.natCast_mul (w.twice e.1 * w.twice e.2)]
    have := Rat.mul_le_mul_of_nonneg_left (ht' e he) (show (0 : Rat) ≤ ((w.twice e.1 * w.twice e.2 : Nat) : Rat) from Rat.natCast_nonneg)
    grind
  have some (p : Nat × Nat → Prop) [DecidablePred p] {q : Nat} (is : ∀ e ∈ ends d, w.item d o Φ T H e (fun g => if g = q then 1 else 0) = (w.twice e.1 * w.twice e.2) * (H e * if p e then 1 else 0)) :
      (rsum (ends d) fun e => (if p e then 1 else 0) * w.often h e) ≤ R q * u := by
    have := all_le (c := 1) (by decide) h₀ hh' (f := fun e => if p e then 1 else 0) (F := fun e => if p e then 1 else 0) (fun e _ => by (try dsimp only); split <;> grind) is
    rwa [Rat.one_mul] at this
  have none {l : List (Nat × Nat)} {p : Nat × Nat → Prop} [DecidablePred p] (h' : ∀ e ∈ l, ¬p e) : (rsum l fun e => (if p e then (1 : Rat) else 0) * w.often h e) = 0 := by
    rw [rsum_congr (g := fun _ => 0) fun e he => by rw [if_neg (h' e he)]; exact Rat.zero_mul _, rsum_zero]
  have all {l : List (Nat × Nat)} {p : Nat × Nat → Prop} [DecidablePred p] (h' : ∀ e ∈ l, p e) : (rsum l fun e => (if p e then (1 : Rat) else 0) * w.often h e) = rsum l (w.often h) :=
    rsum_congr fun e he => by rw [if_pos (h' e he)]; exact Rat.one_mul _
  have x₁ : rsum (toNears d ++ toMids d) (w.often h) ≤ R 1 * u := by
    refine Rat.le_trans (le_of_same ?_) (some (fun e => e.2 < d) fun e _ => (digits e).2.1)
    rw [ends, rsum_append, rsum_append, rsum_append, all (l := toNears d) fun e he => (mem_nears he).2.2, none (l := toFars d) fun e he => by have := mem_fars he; omega,
      all (l := toMids d) fun e he => (mem_mids he).2.2, Rat.zero_add]
  have x₂ : rsum (toMids d ++ toFars d) (w.often h) ≤ R 2 * u := by
    refine Rat.le_trans (le_of_same ?_) (some (fun e => 1 ≤ e.1) fun e _ => (digits e).2.2.1)
    rw [ends, rsum_append, rsum_append, rsum_append, none (l := toNears d) fun e he => by have := mem_nears he; omega, all (l := toFars d) fun e he => (mem_fars he).1,
      all (l := toMids d) fun e he => (mem_mids he).1, Rat.zero_add, Rat.add_comm]
  have x₃ : rsum (toMids d) (w.often h) ≤ R 3 * u := by
    refine Rat.le_trans (le_of_same ?_) (some (fun e => 1 ≤ e.1 ∧ e.2 < d) fun e _ => (digits e).2.2.2.1)
    rw [ends, rsum_append, rsum_append, none (l := toNears d) fun e he => by have := mem_nears he; omega, none (l := toFars d) fun e he => by have := mem_fars he; omega,
      all (l := toMids d) fun e he => ⟨(mem_mids he).1, (mem_mids he).2.2⟩, Rat.zero_add, Rat.zero_add]
  have two := both_le (w := w) (d := d) (y := y) (Φ := Φ) (T := T) (H := H) i₀ hi h₀ hh' hΦ
  have sum₀ (l : List (Nat × Nat)) : 0 ≤ rsum l (w.often h) := rsum_nonneg fun e _ => o₀ e
  -- the factors in front
  have f₁ : raise 2 (1 / 2) (-w.slack d y) ≤ j := by
    have := raise_two (m := -w.slack d y) (n := s) (k := 0) (by omega)
    rw [frac hj] at this; rw [Nat.pow_zero] at this; grind
  have f₂ : raise 2 (1 / 2) (w.heavy d y - w.slack d y) ≤ ((2 ^ m : Nat) : Rat) * j := by
    have := raise_two (m := w.heavy d y - w.slack d y) (n := s) (k := m) (by omega)
    rwa [frac hj] at this
  have b₀ : 0 ≤ 2 * w.both d y h 2 (1 / 2) := by
    refine Rat.mul_nonneg (by decide) (rsum_nonneg fun v _ => ?_)
    refine Rat.add_nonneg (Rat.mul_nonneg (all_nonneg h₀ fun e => ?_) (all_nonneg h₀ fun e => ?_)) (Rat.add_nonneg (Rat.mul_nonneg (all_nonneg h₀ fun e => ?_) (all_nonneg h₀ fun e => ?_))
      (Rat.mul_nonneg (all_nonneg h₀ fun e => ?_) (all_nonneg h₀ fun e => ?_)))
    · unfold before; split; exact r₀ _; exact Rat.le_refl
    · unfold after; split; exact r₀ _; exact Rat.le_refl
    · unfold over; split; exact r₀ _; exact Rat.le_refl
    · unfold across; split; exact r₀ _; exact Rat.le_refl
    · unfold around; split; exact r₀ _; exact Rat.le_refl
    · unfold within; split; exact r₀ _; exact Rat.le_refl
  have κ₀ : (0 : Rat) ≤ 17 / 16 := by grind
  unfold harm
  refine Rat.le_trans (add_le one (add_le (mul_le (r₀ _) b₀ f₁ (Rat.mul_le_mul_of_nonneg_left two (by decide)))
    (mul_le (r₀ _) (Rat.mul_nonneg (Rat.mul_nonneg (sum₀ _) (sum₀ _)) (Rat.mul_nonneg (sum₀ _) κ₀)) f₂ (mul_le (Rat.mul_nonneg (sum₀ _) (sum₀ _)) (Rat.mul_nonneg (sum₀ _) κ₀)
      (mul_le (sum₀ _) (sum₀ _) x₁ x₂) (Rat.mul_le_mul_of_nonneg_right x₃ κ₀))))) ?_
  -- one fraction
  have den : ((Ut * (16 * 2 ^ (4 * o + s) * Uh ^ 3) : Nat) : Rat) * (z * (1 / 16) * (i * i * (i * i) * j) * (u * u * u)) = 1 := by
    have p : ((2 ^ (4 * o + s) : Nat) : Rat) = (2 ^ o : Nat) * (2 ^ o : Nat) * ((2 ^ o : Nat) * (2 ^ o : Nat)) * (2 ^ s : Nat) := by
      simp only [← Rat.natCast_mul, ← Nat.pow_add]; congr 2; omega
    have c : ((Uh ^ 3 : Nat) : Rat) = Uh * Uh * Uh := by rw [← Rat.natCast_mul, ← Rat.natCast_mul]; congr 1; simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
    rw [Rat.natCast_mul Ut, Rat.natCast_mul (16 * 2 ^ (4 * o + s)), Rat.natCast_mul 16, p, c, show ((16 : Nat) : Rat) = 16 from rfl]
    generalize ((2 ^ o : Nat) : Rat) = P at *
    generalize ((2 ^ s : Nat) : Rat) = P' at *
    have e₁ : P * P * (P * P) * (i * i * (i * i)) = 1 := by
      rw [show P * P * (P * P) * (i * i * (i * i)) = (P * i) * (P * i) * ((P * i) * (P * i)) by grind, hi]; grind
    have e₂ : (Uh : Rat) * Uh * Uh * (u * u * u) = 1 := by
      rw [show (Uh : Rat) * Uh * Uh * (u * u * u) = (Uh * u) * (Uh * u) * (Uh * u) by grind, hu]; grind
    rw [show (Ut : Rat) * (16 * (P * P * (P * P) * P') * (Uh * Uh * Uh)) * (z * (1 / 16) * (i * i * (i * i) * j) * (u * u * u)) = (Ut * z) * (P' * j) * (P * P * (P * P) * (i * i * (i * i))) *
      ((Uh : Rat) * Uh * Uh * (u * u * u)) by grind, hz, hj, e₁, e₂]; grind
  rw [frac den]
  have p : ((2 ^ (4 * o + s) : Nat) : Rat) = (2 ^ o : Nat) * (2 ^ o : Nat) * ((2 ^ o : Nat) * (2 ^ o : Nat)) * (2 ^ s : Nat) := by
    simp only [← Rat.natCast_mul, ← Nat.pow_add]; congr 2; omega
  have p' : ((2 ^ (4 * o + m) : Nat) : Rat) = (2 ^ o : Nat) * (2 ^ o : Nat) * ((2 ^ o : Nat) * (2 ^ o : Nat)) * (2 ^ m : Nat) := by
    simp only [← Rat.natCast_mul, ← Nat.pow_add]; congr 2; omega
  have c : ((Uh ^ 3 : Nat) : Rat) = Uh * Uh * Uh := by rw [← Rat.natCast_mul, ← Rat.natCast_mul]; congr 1; simp only [Nat.pow_succ, Nat.pow_zero, Nat.one_mul]
  clear den one some none all x₁ x₂ x₃ two b₀ f₁ f₂ digits hh hh' ht ht' sum₀ o₀ frac
  show _ + (j * (2 * ((Q : Nat) * _)) + _) ≤ _
  refine le_of_same ?_
  rw [Rat.natCast_add, Rat.natCast_add, Rat.natCast_mul (R 0), Rat.natCast_mul (16 * 2 ^ (4 * o + s)), Rat.natCast_mul 16, Rat.natCast_mul Q, Rat.natCast_mul (32 * Ut), Rat.natCast_mul 32,
    Rat.natCast_mul (17 * Ut * (R 1 * R 2 * R 3)), Rat.natCast_mul (17 * Ut), Rat.natCast_mul 17, Rat.natCast_mul (R 1 * R 2), Rat.natCast_mul (R 1), p, p', c, show ((16 : Nat) : Rat) = 16 from rfl,
    show ((32 : Nat) : Rat) = 32 from rfl, show ((17 : Nat) : Rat) = 17 from rfl]
  generalize ((2 ^ o : Nat) : Rat) = P at *
  generalize ((2 ^ s : Nat) : Rat) = P' at *
  generalize ((2 ^ m : Nat) : Rat) = M at *
  generalize (R 0 : Rat) = a₀, (R 1 : Rat) = a₁, (R 2 : Rat) = a₂, (R 3 : Rat) = a₃, (Q : Rat) = q, (Ut : Rat) = A, (Uh : Rat) = B at *
  have e₁ : P * P * (P * P) * (i * i * (i * i)) = 1 := by
    rw [show P * P * (P * P) * (i * i * (i * i)) = (P * i) * (P * i) * ((P * i) * (P * i)) by grind, hi]; grind
  have e₂ : B * B * B * (u * u * u) = 1 := by
    rw [show B * B * B * (u * u * u) = (B * u) * (B * u) * (B * u) by grind, hu]; grind
  have t₁ : a₀ * (16 * (P * P * (P * P) * P') * (B * B * B)) * (z * (1 / 16) * (i * i * (i * i) * j) * (u * u * u)) = a₀ * z := by
    rw [show a₀ * (16 * (P * P * (P * P) * P') * (B * B * B)) * (z * (1 / 16) * (i * i * (i * i) * j) * (u * u * u)) = a₀ * z * (P * P * (P * P) * (i * i * (i * i))) * (P' * j) * (B * B * B * (u * u * u)) by grind,
      e₁, hj, e₂]; grind
  have t₂ : q * (32 * A * B) * (z * (1 / 16) * (i * i * (i * i) * j) * (u * u * u)) = j * (2 * (q * (i * i * (i * i) * (u * u)))) := by
    rw [show q * (32 * A * B) * (z * (1 / 16) * (i * i * (i * i) * j) * (u * u * u)) = j * (2 * (q * (i * i * (i * i) * (u * u)))) * (A * z) * (B * u) by grind, hz, hu]; grind
  have t₃ : 17 * A * (a₁ * a₂ * a₃) * (P * P * (P * P) * M) * (z * (1 / 16) * (i * i * (i * i) * j) * (u * u * u)) = M * j * (a₁ * u * (a₂ * u) * (a₃ * u * (17 / 16))) := by
    rw [show 17 * A * (a₁ * a₂ * a₃) * (P * P * (P * P) * M) * (z * (1 / 16) * (i * i * (i * i) * j) * (u * u * u)) = M * j * (a₁ * u * (a₂ * u) * (a₃ * u * (17 / 16))) * (A * z) *
      (P * P * (P * P) * (i * i * (i * i))) by grind, hz, e₁]; grind
  rw [Rat.add_mul, Rat.add_mul, t₁, t₂, t₃, Rat.add_assoc]

/-- The arcs between two places alone. -/
theorem mids_le (Uh₀ : 0 < Uh) (h₀ : ∀ e, 0 ≤ h e) (hh : ∀ e ∈ ends d, h e ≤ (H e : Rat) / Uh) : rsum (toMids d) (w.often h) ≤ (w.row d o Φ T H 3 : Rat) / Uh := by
  have p₀ : (0 : Rat) < Uh := by exact_mod_cast Uh₀
  rw [Rat.div_def]
  have digits (e : Nat × Nat) := entry_digits (d := d) e (w.twice e.1 * w.twice e.2) (T e) (H e) (Φ e.2 + o - Φ e.1) (4 * o - Φ e.1 - Φ e.2) (Φ e.1 + Φ e.2) (Φ e.1 + o - Φ e.2)
  have := all_le (w := w) (d := d) (o := o) (Φ := Φ) (T := T) (H := H) (p := 3) (u := (Uh : Rat)⁻¹) (c := 1) (by decide) h₀ (fun e he => by have := hh e he; rwa [Rat.div_def] at this)
    (f := fun e => if 1 ≤ e.1 ∧ e.2 < d then 1 else 0) (F := fun e => if 1 ≤ e.1 ∧ e.2 < d then 1 else 0) (fun e _ => by (try dsimp only); split <;> grind) fun e _ => (digits e).2.2.2.1
  rw [Rat.one_mul] at this
  refine Rat.le_trans ?_ this
  have none {l : List (Nat × Nat)} (h' : ∀ e ∈ l, ¬(1 ≤ e.1 ∧ e.2 < d)) : (rsum l fun e => (if 1 ≤ e.1 ∧ e.2 < d then (1 : Rat) else 0) * w.often h e) = 0 := by
    rw [rsum_congr (g := fun _ => 0) fun e he => by rw [if_neg (h' e he)]; exact Rat.zero_mul _, rsum_zero]
  unfold all ends
  rw [rsum_append, rsum_append, none fun e he => by have := mem_nears he; omega, none fun e he => by have := mem_fars he; omega, Rat.zero_add, Rat.zero_add]
  exact le_of_same (rsum_congr fun e he => by (try dsimp only); rw [if_pos ⟨(mem_mids he).1, (mem_mids he).2.2⟩, Rat.one_mul])

end Word
end LerProof
