import LerProof.EveryHarm
import LerProof.EveryNumbers
/-!
# How much can spoil a word, as a program

`Word.harm_le` has all sums over arcs as digits of one number (`Word.packed`).  `Kit.count` is the program for one word, and `count_spec` says that its answer is large enough.  What is
the same for all words is calculated once (`Kit.forced`): each arc is a multiple of a few fixed numbers, one for each kind of sum.
-/
namespace LerProof
open DecoderProof
open Memory (add_le raise raise_nonneg raise_sum larger larger_eq)

namespace Word

/-! ## The program -/

/-- What the program has for an arc: its levels, `2 ^ (b - a)`, what its levels weigh (and `9`), the places in the sums, and its row of the tables. -/
structure Stat where
  a : Nat
  b : Nat
  cut : Nat
  gap : Nat
  M₀ : Nat
  M₁ : Nat
  M₂ : Nat
  M₃ : Nat
  M₄ : Nat
  R : Nat

/-- **What is the same for all words**: the distance `d` and the weights `y` of the levels, what they weigh together, and the tables, one number for each arc: its digits of `2 b` bits are for the
losses `-13`, `-12`, …, the lower half for one arc in units of `1 / Ut` and the upper half for several in units of `1 / Uh`.  The sums have digits of `B` bits. -/
structure Kit where
  d : Nat
  y : Nat → Nat
  o : Nat
  b : Nat
  B : Nat
  Ut : Nat
  Uh : Nat
  R : Nat × Nat → Nat

/-- The heights that a word has after each level, `8` bits for each. -/
noncomputable def climb (ys : List Nat) : Nat → Nat → Nat :=
  ys.rec (fun _ φ => φ) fun y _ more mask φ => φ + (force (bif Nat.beq (mask % 2) 1 then φ + y else φ - y) fun φ' => force (mask / 2) fun mask' => more mask' φ') * 2 ^ 8

variable (K : Kit)

/-- The digit for one arc, and the one for several. -/
def Kit.tee (e : Nat × Nat) (i : Nat) : Nat := K.R e / 2 ^ (2 * K.b * i) % 2 ^ K.b
def Kit.aitch (e : Nat × Nat) (i : Nat) : Nat := K.R e / 2 ^ (2 * K.b * i) / 2 ^ K.b % 2 ^ K.b

noncomputable def Kit.stat (e : Nat × Nat) : Stat :=
  ⟨e.1, e.2, 2 ^ (e.2 - e.1), if e.1 < e.2 ∧ e.2 < K.d then (total K.y e.2 + 9 - total K.y e.1).toNat else 0, spots₀ K.d e ((2 ^ K.B) ^ ·), spots₁ K.d e ((2 ^ K.B) ^ ·), spots₂ K.d e ((2 ^ K.B) ^ ·),
    spots₃ K.d e ((2 ^ K.B) ^ ·), spots₄ K.d e ((2 ^ K.B) ^ ·), K.R e⟩

/-- The same, but each number is calculated first. -/
noncomputable def Kit.forced {α : Type} (e : Nat × Nat) (k : Stat → α) : α :=
  force e.1 fun a => force e.2 fun b => force (2 ^ (b - a)) fun cut => force (if a < b ∧ b < K.d then (total K.y b + 9 - total K.y a).toNat else 0) fun gap =>
    force (spots₀ K.d e ((2 ^ K.B) ^ ·)) fun M₀ => force (spots₁ K.d e ((2 ^ K.B) ^ ·)) fun M₁ => force (spots₂ K.d e ((2 ^ K.B) ^ ·)) fun M₂ => force (spots₃ K.d e ((2 ^ K.B) ^ ·)) fun M₃ =>
      force (spots₄ K.d e ((2 ^ K.B) ^ ·)) fun M₄ => force (K.R e) fun R => k ⟨a, b, cut, gap, M₀, M₁, M₂, M₃, M₄, R⟩

/-- What an arc may lose, and `13`. -/
noncomputable def loses (d mask hop toll s fa fb : Nat) (st : Stat) : Nat :=
  larger (fb + 13 - (fa + s)) (bif Nat.beq ((2 * mask + 1) / 2 ^ st.a % 2) 1 && Nat.beq ((mask + 2 ^ d) / 2 ^ st.b % 2) 1 then
    (bif Nat.beq (mask / 2 ^ st.a % st.cut) 0 then st.gap else fa + 13 + (bif Nat.ble st.a hop && Nat.ble hop st.b then toll else 0) - fb) else 0)

/-- How often an arc is there, from one of its ends. -/
noncomputable def double (hop v : Nat) : Nat := bif Nat.beq v hop then (bif Nat.beq v 0 then 1 else 2) else 1

/-- What an arc adds to all sums. -/
noncomputable def Kit.term (P s mask hop toll : Nat) (st : Stat) : Nat :=
  force (P / 2 ^ (8 * st.a) % 2 ^ 8) fun fa => force (P / 2 ^ (8 * st.b) % 2 ^ 8) fun fb => force (loses K.d mask hop toll s fa fb st) fun i => force (st.R / 2 ^ (2 * K.b * i)) fun q =>
    double hop st.a * double hop st.b * (q % 2 ^ K.b + q / 2 ^ K.b % 2 ^ K.b *
      (st.M₀ + (2 ^ (fb + K.o - fa) * st.M₁ + (2 ^ (4 * K.o - fa - fb) * st.M₂ + (2 ^ (fa + fb) * st.M₃ + 2 ^ (fa + K.o - fb) * st.M₄)))))

/-- All pairs of arcs, from the digits of all sums. -/
noncomputable def Kit.twos (N v : Nat) : Nat :=
  force (dig ((2 ^ K.B) ^ 6) N v) fun q => (dig (2 ^ K.B) q 0 * dig (2 ^ K.B) q 1 + dig (2 ^ K.B) q 2 * dig (2 ^ K.B) q 5) * 2 ^ (2 * K.o) + dig (2 ^ K.B) q 3 * dig (2 ^ K.B) q 4

/-- **What can spoil a word**, in units of `1 / 2 ^ k`: the levels of its errors are the digits of `mask`.  It is more than `2 ^ k` if the arcs between two places are too many. -/
noncomputable def Kit.count (sts : List Stat) (ys lv : List Nat) (k mask hop toll : Nat) : Nat :=
  force (climb ys mask K.o) fun P => force (P / 2 ^ (8 * K.d) % 2 ^ 8) fun f => force (f - K.o - toll) fun s => force (nsum sts (K.term P s mask hop toll)) fun N =>
    force (nsum lv (K.twos N)) fun Q => force (16 * 2 ^ (4 * K.o + s) * K.Uh ^ 3) fun D =>
      bif Nat.ble (17 * dig (2 ^ K.B) N 3) K.Uh then
        (dig (2 ^ K.B) N 0 * D + Q * (32 * K.Ut * K.Uh) + 17 * K.Ut * (dig (2 ^ K.B) N 1 * dig (2 ^ K.B) N 2 * dig (2 ^ K.B) N 3) * 2 ^ (4 * K.o + f / 2)) * 2 ^ k / (K.Ut * D) + 1
      else 2 ^ k + 1

/-- The word with these errors. -/
def of (mask hop toll : Nat) : Word := ⟨mask.testBit, hop, toll⟩


/-! ## What the program calculates -/

theorem double_eq (mask hop toll v : Nat) : double hop v = (of mask hop toll).twice v := by
  unfold double twice of
  by_cases h : v = hop
  · subst h
    have e : Nat.beq v v = true := Nat.beq_refl v
    rw [e]
    by_cases h' : v = 0
    · subst h'; rfl
    · have : Nat.beq v 0 = false := by cases v with | zero => exact absurd rfl h' | succ v => rfl
      rw [this]; simp [h']
  · have : Nat.beq v hop = false := by
      cases e : Nat.beq v hop with
      | false => rfl
      | true => exact absurd (Nat.eq_of_beq_eq_true e) h
    rw [this]; simp [h]

variable {K}

theorem forced_eq {α : Type} (e : Nat × Nat) (k : Stat → α) : K.forced e k = k (K.stat e) := by
  unfold Kit.forced Kit.stat; simp only [force_eq]

section
variable {mask hop toll : Nat}

/-- The height before level `v`, and `o` more. -/
def height (y : Nat → Nat) (o mask v : Nat) : Nat := ((o : Int) + (of mask 0 0).rise y v).toNat

theorem total_le {y : Nat → Nat} {a b : Nat} (h : a ≤ b) : total y a ≤ total y b := by
  induction h with
  | refl => exact Int.le_refl _
  | step _ ih => refine Int.le_trans ih ?_; show _ ≤ total y _ + (y _ : Int); omega

theorem rise_total (w : Word) (y : Nat → Nat) (v : Nat) : -total y v ≤ w.rise y v ∧ w.rise y v ≤ total y v := by
  induction v with
  | zero => exact ⟨Int.le_refl _, Int.le_refl _⟩
  | succ v ih =>
    show -(total y v + (y v : Int)) ≤ w.rise y v + (if w.err v then (y v : Int) else -(y v : Int)) ∧ w.rise y v + (if w.err v then (y v : Int) else -(y v : Int)) ≤ total y v + (y v : Int)
    split <;> omega

variable {y : Nat → Nat} {d o : Nat} (ho : (o : Int) = total y d)
include ho

theorem height_eq {v : Nat} (hv : v ≤ d) : (height y o mask v : Int) = o + (of mask hop toll).rise y v := by
  have := rise_total (of mask hop toll) y v
  have := total_le (y := y) hv
  show (((o : Int) + (of mask hop toll).rise y v).toNat : Int) = _
  omega

theorem height_le {v : Nat} (hv : v ≤ d) : height y o mask v ≤ 2 * o := by
  have a := rise_total (of mask 0 0) y v
  have b := total_le (y := y) hv
  have := height_eq (mask := mask) (hop := 0) (toll := 0) ho hv
  omega

theorem climb_dig (small : 2 * o < 2 ^ 8) {v : Nat} (hv : v ≤ d) : dig (2 ^ 8) (climb ((List.range d).map y) mask o) v = height y o mask v := by
  -- the same for a part of the levels
  have key : ∀ (n l m φ : Nat), l + n = d → φ = height y o mask l → (∀ i, m.testBit i = mask.testBit (l + i)) →
      climb ((List.range' l n).map y) m φ = value 8 ((List.range' l (n + 1)).map (height y o mask)) := by
    intro n
    induction n with
    | zero =>
      intro l m φ _ h _
      rw [h]
      show _ = height y o mask l + 0 <<< 8
      rw [Nat.zero_shiftLeft]; rfl
    | succ n ih =>
      intro l m φ hl hφ hm
      rw [List.range'_succ (n := n + 1), List.map_cons, value_cons, List.range'_succ (n := n), List.map_cons]
      have step : climb (y l :: (List.range' (l + 1) n).map y) m φ = φ + climb ((List.range' (l + 1) n).map y) (m / 2) (bif Nat.beq (m % 2) 1 then φ + y l else φ - y l) * 2 ^ 8 := by
        show φ + force _ _ * 2 ^ 8 = _
        rw [force_eq, force_eq]; rfl
      rw [step]
      have here := height_eq (mask := mask) (hop := 0) (toll := 0) ho (show l ≤ d by omega)
      have next := height_eq (mask := mask) (hop := 0) (toll := 0) ho (show l + 1 ≤ d by omega)
      have up : (of mask 0 0).rise y (l + 1) = (of mask 0 0).rise y l + if mask.testBit l then (y l : Int) else -(y l : Int) := rfl
      have bit : Nat.beq (m % 2) 1 = mask.testBit l := by
        rw [← Nat.add_zero l, ← hm 0, Nat.testBit_zero]
        cases e : Nat.beq (m % 2) 1 with
        | true => rw [Nat.eq_of_beq_eq_true e]; rfl
        | false => rw [decide_eq_false fun h => by rw [h] at e; cases e]
      rw [ih (l + 1) (m / 2) _ (by omega) ?_ fun i => ?_, hφ]
      · rw [bit, hφ]
        cases h : mask.testBit l with
        | true => rw [h, if_pos rfl] at up; show height y o mask l + y l = _; omega
        | false => rw [h, if_neg Bool.false_ne_true] at up; show height y o mask l - y l = _; omega
      · rw [← Nat.testBit_succ, hm]; congr 1; omega
  have := key d 0 mask o (by omega) (by show o = ((o : Int) + 0).toNat; omega) fun i => by rw [Nat.zero_add]
  rw [List.range_eq_range', this, (value_dig fun a ha => ?_).2 v]
  · rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range' (by omega)]; simp
  · obtain ⟨v, hv, rfl⟩ := List.mem_map.1 ha
    have := height_le (mask := mask) ho (show v ≤ d by have := List.mem_range'_1.1 hv; omega)
    omega
end

private theorem beq_decide (a b : Nat) : Nat.beq a b = decide (a = b) := by
  cases h : Nat.beq a b with
  | true => rw [Nat.eq_of_beq_eq_true h]; simp
  | false => rw [decide_eq_false]; rintro rfl; rw [Nat.beq_refl] at h; cases h

private theorem ble_decide (a b : Nat) : Nat.ble a b = decide (a ≤ b) := by
  cases h : Nat.ble a b with
  | true => rw [decide_eq_true (Nat.le_of_ble_eq_true h)]
  | false => rw [decide_eq_false]; intro h'; rw [Nat.ble_eq_true_of_le h'] at h; cases h

private theorem both_sides {fa fb s t : Nat} {o ra rb sl : Int} (ha : (fa : Int) = o + ra) (hb : (fb : Int) = o + rb) (hs : (s : Int) = sl) :
    ((max (fb + 13 - (fa + s)) (fa + 13 + t - fb) : Nat) : Int) = max (max (rb - ra - sl) (ra - rb + t)) (-12 - 1) + 13 := by omega

private theorem only_level {fa fb s : Nat} {o ra rb sl ta tb : Int} (ha : (fa : Int) = o + ra) (hb : (fb : Int) = o + rb) (hs : (s : Int) = sl) (le : ta ≤ tb) :
    ((max (fb + 13 - (fa + s)) (tb + 9 - ta).toNat : Nat) : Int) = max (max (rb - ra - sl) (tb - ta - 4)) (-12 - 1) + 13 := by omega

/-- **What an arc may lose, and `13`.** -/
theorem loses_eq {mask hop toll s : Nat} (ho : (K.o : Int) = total K.y K.d) (few : mask < 2 ^ K.d) (hs : (s : Int) = (of mask hop toll).slack K.d K.y) {e : Nat × Nat} (he : e ∈ ends K.d) :
    (loses K.d mask hop toll s (height K.y K.o mask e.1) (height K.y K.o mask e.2) (K.stat e) : Int) = max ((of mask hop toll).limit K.d K.y 4 e.1 e.2) (-12 - 1) + 13 := by
  classical
  obtain ⟨a, b⟩ := e
  have le := ends_le he
  have ab : a ≤ b ∧ (1 ≤ a ∨ b < K.d) := by
    rcases List.mem_append.1 he with he | he
    · have := mem_nears he; simp only at this ⊢; omega
    rcases List.mem_append.1 he with he | he
    · have := mem_fars he; simp only at this ⊢; omega
    · have := mem_mids he; simp only at this ⊢; omega
  simp only at le ab ⊢
  have ha := height_eq (mask := mask) (hop := hop) (toll := toll) ho le.1
  have hb := height_eq (mask := mask) (hop := hop) (toll := toll) ho le.2
  have start : Nat.beq ((2 * mask + 1) / 2 ^ a % 2) 1 = decide (a = 0 ∨ mask.testBit (a - 1) = true) := by
    rw [beq_decide, ← Nat.testBit_eq_decide_div_mod_eq]
    cases a with
    | zero => simp [Nat.testBit_zero, Nat.add_mod]
    | succ a => rw [Nat.testBit_succ, show (2 * mask + 1) / 2 = mask by omega]; simp
  have stop : Nat.beq ((mask + 2 ^ K.d) / 2 ^ b % 2) 1 = decide (b = K.d ∨ mask.testBit b = true) := by
    rw [beq_decide, ← Nat.testBit_eq_decide_div_mod_eq, Nat.add_comm]
    by_cases h : b = K.d
    · subst h; rw [Nat.testBit_two_pow_add_eq, Nat.testBit_lt_two_pow few]; simp
    · rw [Nat.testBit_two_pow_add_gt (by omega)]; simp [h]
  have between : Nat.beq (mask / 2 ^ a % 2 ^ (b - a)) 0 = !decide (∃ l < K.d, a ≤ l ∧ l < b ∧ mask.testBit l = true) := by
    rw [beq_decide]
    by_cases h : ∃ l < K.d, a ≤ l ∧ l < b ∧ mask.testBit l = true
    · rw [decide_eq_true h, decide_eq_false]; · rfl
      intro zero
      obtain ⟨l, _, h₁, h₂, bit⟩ := h
      have : (mask / 2 ^ a % 2 ^ (b - a)).testBit (l - a) = true := by
        rw [Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow, decide_eq_true (by omega), show l - a + a = l by omega, bit]; rfl
      rw [zero, Nat.zero_testBit] at this; cases this
    · rw [decide_eq_false h, decide_eq_true]; · rfl
      refine Nat.eq_of_testBit_eq fun i => ?_
      rw [Nat.zero_testBit, Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow]
      by_cases hi : i < b - a
      · rw [decide_eq_true hi, Bool.true_and, Bool.eq_false_iff]
        exact fun bit => h ⟨i + a, by omega, by omega, by omega, bit⟩
      · rw [decide_eq_false hi, Bool.false_and]
  have first : ((height K.y K.o mask b + 13 - (height K.y K.o mask a + s) : Nat) : Int) = max ((of mask hop toll).rise K.y b - (of mask hop toll).rise K.y a - (of mask hop toll).slack K.d K.y) (-12 - 1) + 13 := by omega
  have slack₀ := hs ▸ Int.natCast_nonneg s
  unfold loses Word.limit Kit.stat
  simp only
  rw [larger_eq, start, stop, between, ble_decide, ble_decide]
  by_cases tied : (of mask hop toll).Tied K.d a b
  · obtain ⟨lt, t₁, t₂, t₃⟩ := id tied
    rw [if_pos tied, decide_eq_true (show a = 0 ∨ mask.testBit (a - 1) = true from t₁), decide_eq_true (show b = K.d ∨ mask.testBit b = true from t₂), Bool.true_and, cond_true]
    by_cases h : ∃ l < K.d, a ≤ l ∧ l < b ∧ mask.testBit l = true
    · rw [decide_eq_true h, Bool.not_true, cond_false, if_pos (show ∃ l < K.d, a ≤ l ∧ l < b ∧ (of mask hop toll).err l = true from h)]
      show _ = max (max _ (_ - _ + if a ≤ hop ∧ hop ≤ b then (toll : Int) else 0)) _ + 13
      by_cases i : a ≤ hop ∧ hop ≤ b
      · rw [if_pos i, decide_eq_true i.1, decide_eq_true i.2, Bool.true_and, cond_true]; exact both_sides ha hb hs
      · rw [if_neg i, show (decide (a ≤ hop) && decide (hop ≤ b)) = false by rw [← Bool.decide_and, decide_eq_false i], cond_false]; exact both_sides (t := 0) ha hb hs
    · have hb' : b < K.d := by
        refine Nat.lt_of_le_of_ne le.2 fun e => ?_
        obtain ⟨l, h₁, h₂, h₃⟩ := t₃ e
        exact h ⟨l, h₁, h₂, by omega, h₃⟩
      rw [decide_eq_false h, Bool.not_false, cond_true, if_neg (show ¬∃ l < K.d, a ≤ l ∧ l < b ∧ (of mask hop toll).err l = true from h), if_pos ⟨lt, hb'⟩]
      exact only_level ha hb hs (total_le ab.1)
  · rw [if_neg tied]
    have zero : (bif decide (a = 0 ∨ mask.testBit (a - 1) = true) && decide (b = K.d ∨ mask.testBit b = true) then
        (bif !decide (∃ l < K.d, a ≤ l ∧ l < b ∧ mask.testBit l = true) then (if a < b ∧ b < K.d then (total K.y b + 9 - total K.y a).toNat else 0)
          else height K.y K.o mask a + 13 + (bif decide (a ≤ hop) && decide (hop ≤ b) then toll else 0) - height K.y K.o mask b) else 0) = 0 := by
      by_cases t : (a = 0 ∨ mask.testBit (a - 1) = true) ∧ (b = K.d ∨ mask.testBit b = true)
      · have no : ¬(a < b ∧ (b = K.d → ∃ l < K.d, a ≤ l ∧ mask.testBit l = true)) := fun h => tied ⟨h.1, t.1, t.2, h.2⟩
        rw [decide_eq_true t.1, decide_eq_true t.2, Bool.true_and, cond_true, decide_eq_false (p := ∃ l < K.d, a ≤ l ∧ l < b ∧ mask.testBit l = true), Bool.not_false, cond_true, if_neg]
        · rintro ⟨h₁, h₂⟩; exact no ⟨h₁, fun e => by omega⟩
        · rintro ⟨l, h₁, h₂, h₃, h₄⟩; exact no ⟨by omega, fun _ => ⟨l, h₁, h₂, h₄⟩⟩
      · rw [show (decide (a = 0 ∨ mask.testBit (a - 1) = true) && decide (b = K.d ∨ mask.testBit b = true)) = false by rw [← Bool.decide_and, decide_eq_false t], cond_false]
    rw [zero, Nat.max_zero]; exact first

/-! ## The answer -/

theorem heavy_twice (w : Word) (y : Nat → Nat) (d : Nat) : total y d + w.rise y d = 2 * w.heavy d y := by
  unfold total rise heavy
  rw [← lsum_add, Int.two_mul, ← lsum_add]
  exact lsum_congr fun l _ => by split <;> omega

/-- **What the numbers have to be**, checked once: `8` bits are enough for the heights, and `B` bits for the sums. -/
structure Kit.Ready (K : Kit) : Prop where
  sum : (K.o : Int) = total K.y K.d
  short : 2 * K.o < 2 ^ 8
  units : 0 < K.Ut ∧ 0 < K.Uh
  wide : (K.d + 1) * (K.d + 1) * (4 * (2 ^ K.b * (4 + 6 * K.d * 2 ^ (4 * K.o)))) < 2 ^ K.B

theorem sum_few {l : List Nat} {f : Nat → Nat} {c : Nat} (h : ∀ v ∈ l, f v ≤ c) : nsum l f ≤ l.length * c := by
  induction l with
  | nil => exact Nat.zero_le _
  | cons a l ih =>
    have := h a List.mem_cons_self
    have := ih fun v hv => h v (List.mem_cons_of_mem _ hv)
    rw [nsum_cons, List.length_cons, Nat.succ_mul]; omega

theorem ends_length (d : Nat) : (ends d).length ≤ (d + 1) * (d + 1) := by
  have l : (levels d).length = d - 1 := by rw [levels, List.length_range']
  have mids : (toMids d).length ≤ (d - 1) * (d - 1) := by
    have : ∀ k : List Nat, (k.flatMap fun a => ((levels d).filter fun b => decide (a ≤ b)).map (a, ·)).length ≤ k.length * (d - 1) := by
      intro k
      induction k with
      | nil => exact Nat.zero_le _
      | cons a k ih =>
        have := List.length_filter_le (fun b => decide (a ≤ b)) (levels d)
        rw [List.flatMap_cons, List.length_append, List.length_map, List.length_cons, Nat.succ_mul]; omega
    have := this (levels d); rwa [l] at this
  rw [ends, List.length_append, List.length_append, toNears, toFars, List.length_map, List.length_map, l]
  obtain _ | d := d
  · simp [toMids, levels]
  · rw [Nat.add_sub_cancel] at mids ⊢
    have : (d + 1 + 1) * (d + 1 + 1) = d * d + 4 * d + 4 := by grind
    omega

theorem twice_le (w : Word) (v : Nat) : w.twice v ≤ 2 := by unfold twice; split <;> omega

/-- The digits have no carry. -/
theorem packed_small {w : Word} {d o b : Nat} {Φ : Nat → Nat} {T H : Nat × Nat → Nat} (hΦ : ∀ v ≤ d, Φ v ≤ 2 * o) (hT : ∀ e, T e < 2 ^ b) (hH : ∀ e, H e < 2 ^ b) :
    w.packed d o Φ T H (fun _ => 1) ≤ (d + 1) * (d + 1) * (4 * (2 ^ b * (4 + 6 * d * 2 ^ (4 * o)))) := by
  have L : (levels d).length ≤ d := by rw [levels, List.length_range']; omega
  have pow {k : Nat} (h : k ≤ 4 * o) : 2 ^ k ≤ 2 ^ (4 * o) := Nat.pow_le_pow_right (by omega) h
  have one {l : List (Nat × Nat)} {f : Nat × Nat → Nat} {c : Nat} (h : ∀ e ∈ l, f e ≤ c) : nsum l f ≤ l.length * c := by
    induction l with
    | nil => exact Nat.zero_le _
    | cons a l ih =>
      have := h a List.mem_cons_self
      have := ih fun v hv => h v (List.mem_cons_of_mem _ hv)
      rw [nsum_cons, List.length_cons, Nat.succ_mul]; omega
  refine Nat.le_trans (one (c := 4 * (2 ^ b * (4 + 6 * d * 2 ^ (4 * o)))) fun e he => ?_) (Nat.mul_le_mul_right _ (ends_length d))
  have a := hΦ _ (ends_le he).1
  have b' := hΦ _ (ends_le he).2
  have m : w.twice e.1 * w.twice e.2 ≤ 4 := Nat.mul_le_mul (twice_le w _) (twice_le w _)
  have s₀ : spots₀ d e (fun _ => 1) ≤ 3 := by unfold spots₀; dsimp only; split <;> split <;> split <;> omega
  have s₁ : spots₁ d e (fun _ => 1) ≤ 3 * d := Nat.le_trans (sum_few (c := 3) fun v _ => by dsimp only; split <;> split <;> split <;> omega) (by omega)
  have s₂ : spots₂ d e (fun _ => 1) ≤ d := Nat.le_trans (sum_few (c := 1) fun v _ => by dsimp only; split <;> omega) (by omega)
  have s₃ : spots₃ d e (fun _ => 1) ≤ d := Nat.le_trans (sum_few (c := 1) fun v _ => by dsimp only; split <;> omega) (by omega)
  have s₄ : spots₄ d e (fun _ => 1) ≤ d := Nat.le_trans (sum_few (c := 1) fun v _ => by dsimp only; split <;> omega) (by omega)
  unfold item entry
  refine Nat.mul_le_mul m ?_
  have p₁ := Nat.mul_le_mul (pow (show Φ e.2 + o - Φ e.1 ≤ 4 * o by omega)) s₁
  have p₂ := Nat.mul_le_mul (pow (show 4 * o - Φ e.1 - Φ e.2 ≤ 4 * o by omega)) s₂
  have p₃ := Nat.mul_le_mul (pow (show Φ e.1 + Φ e.2 ≤ 4 * o by omega)) s₃
  have p₄ := Nat.mul_le_mul (pow (show Φ e.1 + o - Φ e.2 ≤ 4 * o by omega)) s₄
  have t := Nat.le_of_lt (hT e)
  have h := hH e
  refine Nat.le_trans (Nat.add_le_add (Nat.mul_le_mul_right 1 t) (Nat.mul_le_mul (Nat.le_of_lt h) (Nat.add_le_add s₀ (Nat.add_le_add p₁ (Nat.add_le_add p₂ (Nat.add_le_add p₃ p₄)))))) ?_
  rw [← Nat.mul_add]
  refine Nat.mul_le_mul_left _ ?_
  rw [show 6 * d * 2 ^ (4 * o) = 2 ^ (4 * o) * (3 * d) + (2 ^ (4 * o) * d + (2 ^ (4 * o) * d + 2 ^ (4 * o) * d)) by grind]; omega

/-- A fraction in units of `1 / P`. -/
theorem rounded {n D P : Nat} (D₀ : 0 < D) (P₀ : 0 < P) : (n : Rat) / (D : Nat) ≤ ((n * P / D + 1 : Nat) : Rat) / (P : Nat) := by
  have d₀ : (0 : Rat) < D := by exact_mod_cast D₀
  have p₀ : (0 : Rat) < P := by exact_mod_cast P₀
  refine le_over p₀ ?_
  have : n * P ≤ (n * P / D + 1) * D := by have := Nat.lt_div_mul_add (a := n * P) D₀; rw [Nat.succ_mul]; omega
  have : (n : Rat) * P ≤ ((n * P / D + 1 : Nat) : Rat) * D := by exact_mod_cast this
  have u₀ := Rat.inv_pos.2 d₀
  have := Rat.mul_le_mul_of_nonneg_right this (Rat.le_of_lt u₀)
  rw [Rat.mul_assoc ((n * P / D + 1 : Nat) : Rat), Rat.mul_inv_cancel _ (Rat.ne_of_gt d₀), Rat.mul_one] at this
  rw [Rat.div_def]; refine Rat.le_trans ?_ this
  rw [Rat.mul_assoc, Rat.mul_comm _ (P : Rat), ← Rat.mul_assoc]; exact Rat.le_refl

/-- **The answer of the program is large enough**, if it is at most `2 ^ k` and if the tables are: `t` is for one arc between two levels, and `h` for several. -/
theorem count_spec (ready : K.Ready) {mask hop toll : Nat} (few : mask < 2 ^ K.d) (slack₀ : 0 ≤ (of mask hop toll).slack K.d K.y) {t h : Nat × Nat → Rat} (h₀ : ∀ e, 0 ≤ h e)
    (ht : ∀ e ∈ ends K.d, ∀ i : Nat, (i : Int) = max ((of mask hop toll).limit K.d K.y 4 e.1 e.2) (-12 - 1) + 13 → t e ≤ (K.tee e i : Rat) / K.Ut)
    (hh : ∀ e ∈ ends K.d, ∀ i : Nat, (i : Int) = max ((of mask hop toll).limit K.d K.y 4 e.1 e.2) (-12 - 1) + 13 → h e ≤ (K.aitch e i : Rat) / K.Uh) {k : Nat}
    (good : K.count ((ends K.d).map K.stat) ((List.range K.d).map K.y) (levels K.d) k mask hop toll ≤ 2 ^ k) :
    (of mask hop toll).harm K.d K.y h 2 (1 / 2) (17 / 16) t ≤
      (K.count ((ends K.d).map K.stat) ((List.range K.d).map K.y) (levels K.d) k mask hop toll : Rat) / ((2 ^ k : Nat) : Rat) ∧ 17 * rsum (toMids K.d) ((of mask hop toll).often h) ≤ 1 := by
  obtain ⟨sum, short, ⟨Ut₀, Uh₀⟩, wide⟩ := ready
  let w := of mask hop toll
  let Φ := height K.y K.o mask
  let s := Φ K.d - K.o - toll
  let I (e : Nat × Nat) := loses K.d mask hop toll s (Φ e.1) (Φ e.2) (K.stat e)
  let T (e : Nat × Nat) := K.tee e (I e)
  let H (e : Nat × Nat) := K.aitch e (I e)
  have hΦ : ∀ v ≤ K.d, (Φ v : Int) = K.o + w.rise K.y v := fun v hv => height_eq sum hv
  have top := hΦ K.d (Nat.le_refl _)
  have hs : (s : Int) = w.slack K.d K.y := by
    have : w.slack K.d K.y = w.rise K.y K.d - (toll : Int) := rfl
    have : 0 ≤ w.slack K.d K.y := slack₀
    omega
  have hm : w.heavy K.d K.y ≤ (Φ K.d / 2 : Nat) := by have := heavy_twice w K.y K.d; omega
  have index := fun e he => loses_eq (hop := hop) (toll := toll) sum few hs (e := e) he
  have dT (e : Nat × Nat) : T e < 2 ^ K.b := Nat.mod_lt _ (Nat.two_pow_pos _)
  have dH (e : Nat × Nat) : H e < 2 ^ K.b := Nat.mod_lt _ (Nat.two_pow_pos _)
  have small := Nat.lt_of_le_of_lt (packed_small (w := w) (T := T) (H := H) (fun v hv => height_le (mask := mask) sum hv) dT dH) wide
  have mids := mids_le (w := w) (d := K.d) (o := K.o) (Φ := Φ) (T := T) (H := H) Uh₀ h₀ fun e he => hh e he _ (index e he)
  have le := harm_le (w := w) (d := K.d) (o := K.o) (y := K.y) (Φ := Φ) (T := T) (H := H) (t := t) Ut₀ Uh₀ h₀ (fun e he => ht e he _ (index e he)) (fun e he => hh e he _ (index e he)) hΦ
    (Int.le_of_eq hs) hm
  -- the sums of the program
  have dig₈ {v : Nat} (hv : v ≤ K.d) : climb ((List.range K.d).map K.y) mask K.o / 2 ^ (8 * v) % 2 ^ 8 = Φ v := by
    rw [Nat.pow_mul]; exact climb_dig sum short hv
  have one : ∀ e ∈ ends K.d, K.term (climb ((List.range K.d).map K.y) mask K.o) s mask hop toll (K.stat e) = w.item K.d K.o Φ T H e ((2 ^ K.B) ^ ·) := fun e he => by
    unfold Kit.term item entry
    simp only [force_eq]
    rw [show (K.stat e).a = e.1 from rfl, show (K.stat e).b = e.2 from rfl, dig₈ (ends_le he).1, dig₈ (ends_le he).2, double_eq mask hop toll, double_eq mask hop toll, Nat.pow_zero, Nat.mul_one]
    rfl
  have packed : nsum ((ends K.d).map K.stat) (K.term (climb ((List.range K.d).map K.y) mask K.o) s mask hop toll) = w.packed K.d K.o Φ T H ((2 ^ K.B) ^ ·) := by
    rw [Memory.nsum_map]; exact nsum_congr one
  have digits (p : Nat) : dig (2 ^ K.B) (w.packed K.d K.o Φ T H ((2 ^ K.B) ^ ·)) p = w.row K.d K.o Φ T H p := packed_dig small p
  have pairs (v : Nat) : K.twos (w.packed K.d K.o Φ T H ((2 ^ K.B) ^ ·)) v = (w.row K.d K.o Φ T H (6 * v) * w.row K.d K.o Φ T H (6 * v + 1) + w.row K.d K.o Φ T H (6 * v + 2) * w.row K.d K.o Φ T H (6 * v + 5)) *
      2 ^ (2 * K.o) + w.row K.d K.o Φ T H (6 * v + 3) * w.row K.d K.o Φ T H (6 * v + 4) := by
    unfold Kit.twos
    rw [force_eq]
    simp only [dig_dig _ _ (show 0 < 6 by omega), dig_dig _ _ (show 1 < 6 by omega), dig_dig _ _ (show 2 < 6 by omega), dig_dig _ _ (show 3 < 6 by omega), dig_dig _ _ (show 4 < 6 by omega),
      dig_dig _ _ (show 5 < 6 by omega), digits, Nat.add_zero]
  unfold Kit.count at good ⊢
  simp only [force_eq] at good ⊢
  rw [dig₈ (Nat.le_refl _), show Φ K.d - K.o - toll = s from rfl, packed, nsum_congr (l := levels K.d) fun v _ => pairs v] at good ⊢
  simp only [digits] at good ⊢
  cases few : Nat.ble (17 * w.row K.d K.o Φ T H 3) K.Uh with
  | false => rw [few, cond_false] at good; exact absurd good (by omega)
  | true =>
    rw [cond_true]
    refine ⟨Rat.le_trans le (rounded (Nat.mul_pos Ut₀ (Nat.mul_pos (Nat.mul_pos (by decide) (Nat.two_pow_pos _)) (Nat.pow_pos Uh₀))) (Nat.two_pow_pos k)), ?_⟩
    have few : ((17 * w.row K.d K.o Φ T H 3 : Nat) : Rat) ≤ K.Uh := Rat.natCast_le_natCast.2 (Nat.le_of_ble_eq_true few)
    have u₀ : (0 : Rat) < K.Uh := by exact_mod_cast Uh₀
    have a := Rat.mul_le_mul_of_nonneg_left mids (show (0 : Rat) ≤ 17 by decide)
    have i₀ := Rat.inv_pos.2 u₀
    have b := Rat.mul_le_mul_of_nonneg_right few (Rat.le_of_lt i₀)
    rw [Rat.mul_inv_cancel _ (Rat.ne_of_gt u₀), Rat.natCast_mul, Rat.mul_assoc] at b
    rw [Rat.div_def] at a
    exact Rat.le_trans a b

end Word
end LerProof
