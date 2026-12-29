import LerProof.SyndromesTables
import LerProof.SameLaw
import LerProof.Mixture
/-!
# Shots that are kept only if no detector fires

Some experiments have no decoder: a shot counts only if no detector fires.  Then two probabilities say everything, `ℙ[∂T = 0]` and
`ℙ[∂T = 0 ∧ L(T) ≠ 0]`, and the rate is one divided by the other.

The kernel goes through the places of errors, one after the other, with a table: entry `v` is how likely it is that the errors so far flip exactly `v`.  The table has
slots, and each slot stands for a set of results.  A set gets a slot when an error needs it for the first time (`Step.enter`), and when no later error needs it any
more, only the entries without it are kept (`Step.leave`) and the slot is free again.  So the table has a bit for each set that is open, and not for each
detector.  All entries are lanes of one number.  They are rounded down after each place, and `δ` counts how much an entry may have lost.
-/
namespace LerProof
open DecoderProof

namespace Kept
open Syndromes

/-- One step.  `slots` are the sets of results that the slots of the table stand for, and `0` for a slot that is free. -/
inductive Step
  /-- Slot `i` gets the set `a`.  It shares an odd number of results with `φ`, and no set that has entered before does. -/
  | enter (i a : Nat) (φ : List Nat) (slots : List Nat)
  /-- The errors at one place: numerators for the denominator `d`, and the slots that are flipped.  `k` is what the denominator was divided by, and the
  entries are divided by `2 ^ r` afterwards. -/
  | errors (d k r : Nat) (c : Kind)
  /-- No later error needs slot `i`. -/
  | leave (i : Nat) (slots : List Nat)

/-- Only slots that are taken. -/
def within : List Nat → Nat → Bool
  | [], u => Nat.beq u 0
  | a :: m, u => (Nat.beq (u % 2) 0 || !Nat.beq a 0) && within m (u / 2)

/-- The results that belong to an entry of the table. -/
def spread : List Nat → Nat → Nat
  | [], _ => 0
  | a :: m, u => (if u % 2 = 1 then a else 0) ^^^ spread m (u / 2)

/-- The errors of a step, as results. -/
def told (m : List Nat) (k : Nat) (c : Kind) : Kind := c.map fun a => (a.1 * k, spread m a.2)

/-- If `v` has an odd number of the bits in `φ`. -/
def odd (φ : List Nat) (v : Nat) : Bool := φ.foldr (fun j b => v.testBit j ^^ b) false

/-- The places of errors that the steps are about, and the slots at the end.  `t` are the sets that have entered. -/
def places (den : Nat) : List Step → List Nat → List Nat → Option (List Nat × List Kind)
  | [], m, _ => some (m, [])
  | .enter i a φ m' :: l, m, t => if m[i]? = some 0 ∧ t.all (fun b => !odd φ b) = true ∧ odd φ a = true ∧ m' = m.set i a then places den l m' (a :: t) else none
  | .errors d k _ c :: l, m, t => if d * k = den ∧ c.all (fun a => within m a.2) = true then
      (places den l m t).map fun r => (r.1, told m k c :: r.2) else none
  | .leave i m' :: l, m, t => if m' = m.set i 0 then places den l m' t else none

section table
variable (w n : Nat)

/-- The widths, for `shares`. -/
def sizes : Sizes := ⟨0, w, 0, 0, 1, 0⟩

/-- What is known about a table: its entries are probabilities times `W / 2 ^ R`, rounded down, they are at most `B`, and they have lost at most `δ`. -/
structure Notes where
  W : Nat
  R : Nat
  B : Nat
  δ : Nat

/-- One step for the table `A`. -/
noncomputable def step (s : Step) (N : Notes) (A : Nat) (k : Notes → Nat → Bool) : Bool :=
  Step.rec (motive := fun _ => Bool) (fun _ _ _ _ => k N A)
    (fun d _ r c => if! (Nat.ble (Syndromes.mass c) d) then (if! (Nat.blt r w) then (if! (Nat.blt 0 d) then (if! (Nat.blt (Nat.mul N.B d) (Nat.pow 2 w)) then
      (shares (sizes w) n A c (Nat.mul (Nat.sub d (Syndromes.mass c)) A) fun A =>
        force (Nat.land (Nat.shiftRight A r) (rep w (Nat.sub (Nat.pow 2 (Nat.sub w r)) 1) n)) fun A =>
        force (Nat.mul N.W d) fun W => force (Nat.add N.R r) fun R => force (Nat.div (Nat.mul N.B d) (Nat.pow 2 r)) fun B =>
        force (Nat.add (Nat.div (Nat.mul N.δ d) (Nat.pow 2 r)) 2) fun δ => k ⟨W, R, B, δ⟩ A) else false) else false) else false) else false)
    (fun i _ => if! (Nat.blt i n) then (force (Nat.land A (Vec.evens w n i)) fun A => k N A) else false) s

/-- All steps. -/
noncomputable def table (l : List Step) : Notes → Nat → (Notes → Nat → Bool) → Bool :=
  List.rec (fun N A k => k N A) (fun s _ ih N A k => step w n s N A fun N A => ih N A k) l
end table

/-! ## The slots -/

private theorem odd_xor (u e : Nat) : ((u ^^^ e) % 2 = 1) = ¬(u % 2 = 1 ↔ e % 2 = 1) := by
  rw [Nat.xor_mod_two_eq_one]

private theorem left_comm (a b c : Nat) : a ^^^ (b ^^^ c) = b ^^^ (a ^^^ c) := by
  rw [← Nat.xor_assoc, Nat.xor_comm a b, Nat.xor_assoc]

theorem spread_xor (m : List Nat) (u e : Nat) : spread m (u ^^^ e) = spread m u ^^^ spread m e := by
  induction m generalizing u e with
  | nil => exact (Nat.xor_self 0).symm
  | cons a m ih =>
    simp only [spread, Nat.xor_div_two, ih, odd_xor]
    by_cases hu : u % 2 = 1 <;> by_cases he : e % 2 = 1 <;> simp only [hu, he, if_true, if_false, iff_true, iff_false, not_true, not_false_iff, Nat.zero_xor]
    · rw [Nat.xor_assoc, left_comm _ a, ← Nat.xor_assoc a a, Nat.xor_self, Nat.zero_xor]
    · rw [Nat.xor_assoc]
    · rw [left_comm]

theorem within_xor {m : List Nat} {e : Nat} (he : within m e = true) (u : Nat) : within m (u ^^^ e) = within m u := by
  induction m generalizing u e with
  | nil => obtain rfl : e = 0 := Nat.eq_of_beq_eq_true he; rw [Nat.xor_zero]
  | cons a m ih =>
    simp only [within, Bool.and_eq_true] at he ⊢
    rw [Nat.xor_div_two, ih he.2]
    congr 1
    by_cases ha : a = 0
    · subst ha
      have even : e % 2 = 0 := by simpa using he.1
      have := odd_xor u e
      have : (u ^^^ e) % 2 = u % 2 := by
        rcases Nat.mod_two_eq_zero_or_one u with h | h <;> rcases Nat.mod_two_eq_zero_or_one (u ^^^ e) with h' | h' <;> simp_all
      rw [this]
    · have : Nat.beq a 0 = false := Bool.eq_false_iff.2 fun h => ha (Nat.eq_of_beq_eq_true h)
      simp [this]

/-- A slot that an entry does not use can be given away. -/
theorem set_clear (m : List Nat) (i b : Nat) {u : Nat} (h : u.testBit i = false) : within (m.set i b) u = within m u ∧ spread (m.set i b) u = spread m u := by
  induction m generalizing i u with
  | nil => exact ⟨rfl, rfl⟩
  | cons a m ih =>
    cases i with
    | zero =>
      have even : u % 2 = 0 := by rw [Nat.testBit_zero] at h; have := of_decide_eq_false h; omega
      simp [within, spread, even]
    | succ i =>
      rw [Nat.testBit_succ] at h
      obtain ⟨h₁, h₂⟩ := ih i h
      exact ⟨by simp only [List.set_cons_succ, within, h₁], by simp only [List.set_cons_succ, spread, h₂]⟩

/-- An entry that uses a free slot. -/
theorem free_slot {m : List Nat} {i u : Nat} (free : m[i]? = some 0) (h : u.testBit i = true) : within m u = false := by
  induction m generalizing i u with
  | nil => cases free
  | cons a m ih =>
    cases i with
    | zero =>
      obtain rfl : a = 0 := Option.some.inj free
      rw [Nat.testBit_zero] at h
      have odd : u % 2 = 1 := of_decide_eq_true h
      simp [within, odd]
    | succ i => rw [Nat.testBit_succ] at h; simp only [within, ih free h, Bool.and_false]

theorem odd_zero (φ : List Nat) : odd φ 0 = false := by
  induction φ with
  | nil => rfl
  | cons j φ ih => rw [odd, List.foldr_cons, Nat.zero_testBit, Bool.false_xor]; exact ih

theorem odd_xor' (φ : List Nat) (u v : Nat) : odd φ (u ^^^ v) = (odd φ u ^^ odd φ v) := by
  induction φ with
  | nil => rfl
  | cons j φ ih =>
    show ((u ^^^ v).testBit j ^^ odd φ (u ^^^ v)) = ((u.testBit j ^^ odd φ u) ^^ (v.testBit j ^^ odd φ v))
    rw [ih, Nat.testBit_xor]
    cases u.testBit j <;> cases v.testBit j <;> cases odd φ u <;> cases odd φ v <;> rfl

/-- No entry is odd if no slot is. -/
theorem even_spread {φ m : List Nat} (h : ∀ a ∈ m, odd φ a = false) (u : Nat) : odd φ (spread m u) = false := by
  induction m generalizing u with
  | nil => exact odd_zero φ
  | cons a m ih =>
    rw [spread, odd_xor', ih fun a ha => h a (List.mem_cons_of_mem _ ha)]
    split
    · rw [h a List.mem_cons_self]; rfl
    · rw [odd_zero]; rfl

/-- An entry that uses the only odd slot is odd. -/
theorem odd_slot {φ m : List Nat} {i a u : Nat} (hi : i < m.length) (even : ∀ a ∈ m, odd φ a = false) (new : odd φ a = true) (h : u.testBit i = true) :
    odd φ (spread (m.set i a) u) = true := by
  induction m generalizing i u with
  | nil => exact absurd hi (Nat.not_lt_zero _)
  | cons b m ih =>
    cases i with
    | zero =>
      rw [Nat.testBit_zero] at h
      rw [List.set_cons_zero, spread, odd_xor', even_spread (fun a ha => even a (List.mem_cons_of_mem _ ha)), if_pos (of_decide_eq_true h), new]
      rfl
    | succ i =>
      rw [Nat.testBit_succ] at h
      rw [List.set_cons_succ, spread, odd_xor', ih (Nat.lt_of_succ_lt_succ hi) (fun a ha => even a (List.mem_cons_of_mem _ ha)) h]
      split
      · rw [even b List.mem_cons_self]; rfl
      · rw [odd_zero]; rfl

theorem spread_zero (m : List Nat) : within m 0 = true ∧ spread m 0 = 0 := by
  induction m with
  | nil => exact ⟨rfl, rfl⟩
  | cons a m ih => exact ⟨by simp [within, ih.1], by simp [spread, ih.2]⟩

theorem all_free (n u : Nat) (hu : u < 2 ^ n) : within (List.replicate n 0) u = decide (u = 0) := by
  induction n generalizing u with
  | zero =>
    obtain rfl : u = 0 := Nat.lt_one_iff.1 hu
    rfl
  | succ n ih =>
    rw [List.replicate_succ, within, ih (u / 2) (by rw [Nat.pow_succ] at hu; omega)]
    by_cases e : u = 0
    · subst e; rfl
    · have : ¬ (u % 2 = 0 ∧ u / 2 = 0) := by omega
      by_cases h : u % 2 = 0 <;> simp_all

/-! ## What the table holds -/

/-- `1` if nothing is flipped. -/
noncomputable def nothing (v : Nat) : Rat := ind (v = 0)

private theorem add_le_add {a b c d : Rat} (h : a ≤ b) (h' : c ≤ d) : a + c ≤ b + d := by grind
private theorem mul_right_comm (a b c : Rat) : a * b * c = a * c * b := by grind

private theorem collect (d m x y δ : Rat) : (d - m) * (x + δ) + (y + δ * m) = (d - m) * x + y + d * δ := by grind

private theorem pow_add (a b : Nat) : (2 : Rat) ^ (a + b) = 2 ^ a * 2 ^ b := by
  induction b with
  | zero => rw [Nat.add_zero, Rat.pow_zero, Rat.mul_one]
  | succ b ih => rw [← Nat.add_assoc, Rat.pow_succ, Rat.pow_succ, ih, Rat.mul_assoc]

/-- The factor between an entry and a probability. -/
def Notes.factor (N : Notes) : Rat := N.W / 2 ^ N.R

/-- After the places `S`: entry `u` belongs to the probability that they flip exactly `spread m u`. -/
structure Holds (w n den : Nat) (m t : List Nat) (S : List Kind) (N : Notes) (A : Nat) : Prop where
  len : m.length = n
  inside : ∀ a ∈ m, a = 0 ∨ a ∈ t
  lt : A < 2 ^ (w * 2 ^ n)
  small : ∀ u, lane w A u ≤ N.B
  pos : 0 < N.W
  none : ∀ u < 2 ^ n, within m u = false → lane w A u = 0
  below : ∀ u < 2 ^ n, within m u = true → (lane w A u : Rat) ≤ N.factor * mean den S nothing (spread m u)
  above : ∀ u < 2 ^ n, within m u = true → N.factor * mean den S nothing (spread m u) ≤ lane w A u + N.δ
  out : ∀ φ, (∀ b ∈ t, odd φ b = false) → ∀ v, odd φ v = true → mean den S nothing v = 0

theorem even_slots {m t φ : List Nat} (inside : ∀ a ∈ m, a = 0 ∨ a ∈ t) (even : ∀ b ∈ t, odd φ b = false) : ∀ a ∈ m, odd φ a = false := fun a ha => by
  rcases inside a ha with rfl | ha
  · exact odd_zero φ
  · exact even a ha

theorem Notes.factor_pos {N : Notes} (h : 0 < N.W) : 0 < N.factor := by
  rw [Notes.factor, Rat.div_def]; exact Rat.mul_pos (Rat.natCast_pos.2 h) (Rat.inv_pos.2 (Rat.pow_pos (by decide)))

variable {w n den : Nat} {m t : List Nat} {S : List Kind} {N : Notes} {A : Nat}

theorem Holds.start {w s : Nat} (hs : s < w) (n den : Nat) : Holds w n den (List.replicate n 0) [] [] ⟨2 ^ s, 0, 2 ^ s, 0⟩ (2 ^ s) := by
  have hw : 0 < w := Nat.lt_of_le_of_lt (Nat.zero_le _) hs
  have one (u : Nat) : lane w (2 ^ s) u = if u = 0 then 2 ^ s else 0 := by
    have := lane_single (Nat.pow_lt_pow_right (by decide) hs) 0 u
    rwa [Nat.mul_zero, Nat.shiftLeft_zero] at this
  have factor : Notes.factor ⟨2 ^ s, 0, 2 ^ s, 0⟩ = ((2 ^ s : Nat) : Rat) := by
    rw [Notes.factor, Rat.pow_zero, Rat.div_def]; grind
  have same (u : Nat) (hu : u < 2 ^ n) (h : within (List.replicate n 0) u = true) :
      Notes.factor ⟨2 ^ s, 0, 2 ^ s, 0⟩ * mean den [] nothing (spread (List.replicate n 0) u) = lane w (2 ^ s) u := by
    rw [all_free n u hu] at h
    obtain rfl := of_decide_eq_true h
    rw [factor, one, if_pos rfl, (spread_zero _).2]
    show _ * ind (0 = 0) = _
    rw [ind_true rfl, Rat.mul_one]
  exact {
    len := List.length_replicate
    inside := fun a ha => .inl (List.mem_replicate.1 ha).2
    lt := Nat.lt_of_lt_of_le (Nat.pow_lt_pow_right (by decide) hs) (Nat.pow_le_pow_right (by decide) (Nat.le_mul_of_pos_right _ (Nat.two_pow_pos n)))
    small := fun u => by
      rw [one]; split
      · exact Nat.le_refl _
      · exact Nat.zero_le _
    pos := Nat.two_pow_pos s
    none := fun u hu h => by
      rw [all_free n u hu] at h
      rw [one, if_neg (of_decide_eq_false h)]
    below := fun u hu h => (same u hu h) ▸ Rat.le_refl
    above := fun u hu h => by rw [same u hu h]; exact (Rat.add_zero _).symm ▸ Rat.le_refl
    out := fun φ _ v hv => ind_false fun e => by rw [e, odd_zero] at hv; cases hv }

theorem Holds.enter (h : Holds w n den m t S N A) {i a : Nat} {φ : List Nat} (free : m[i]? = some 0) (even : ∀ b ∈ t, odd φ b = false)
    (new : odd φ a = true) : Holds w n den (m.set i a) (a :: t) S N A := by
  have hi : i < m.length := (List.getElem?_eq_some_iff.1 free).1
  -- an entry that uses the new slot
  have fresh {u : Nat} (hu : u < 2 ^ n) (b : u.testBit i = true) : lane w A u = 0 ∧ mean den S nothing (spread (m.set i a) u) = 0 := by
    exact ⟨h.none u hu (free_slot free b), h.out φ even _ (odd_slot hi (even_slots h.inside even) new b)⟩
  refine ⟨by rw [List.length_set, h.len], fun c ha => ?_, h.lt, h.small, h.pos, fun u hu f => ?_, fun u hu f => ?_, fun u hu f => ?_, fun ψ hψ => h.out ψ fun b hb => hψ b (List.mem_cons_of_mem _ hb)⟩
  · rcases List.mem_or_eq_of_mem_set ha with ha | rfl
    · exact (h.inside _ ha).imp_right (List.mem_cons_of_mem _)
    · exact .inr List.mem_cons_self
  · cases b : u.testBit i with
    | false => exact h.none u hu ((set_clear m i a b).1 ▸ f)
    | true => exact (fresh hu b).1
  · cases b : u.testBit i with
    | false => obtain ⟨e₁, e₂⟩ := set_clear m i a b; rw [e₂]; exact h.below u hu (e₁ ▸ f)
    | true => rw [(fresh hu b).1, (fresh hu b).2, Rat.mul_zero]; exact Rat.le_refl
  · cases b : u.testBit i with
    | false => obtain ⟨e₁, e₂⟩ := set_clear m i a b; rw [e₂]; exact h.above u hu (e₁ ▸ f)
    | true => rw [(fresh hu b).2, Rat.mul_zero]; exact Rat.add_nonneg Rat.natCast_nonneg Rat.natCast_nonneg

theorem Holds.leave (h : Holds w n den m t S N A) (hw : 0 < w) {i : Nat} (hi : i < n) :
    Holds w n den (m.set i 0) t S N (A &&& Vec.evens w n i) := by
  have lanes := Vec.lane_and_evens hw hi h.lt
  have gone {u : Nat} (b : u.testBit i = true) : within (m.set i 0) u = false := free_slot (by rw [List.getElem?_set_self (h.len ▸ hi)]) b
  have keep {u : Nat} (b : u.testBit i = false) : lane w (A &&& Vec.evens w n i) u = lane w A u := by rw [lanes, b, if_neg (by decide)]
  refine ⟨by rw [List.length_set, h.len], fun a ha => ?_, Nat.lt_of_le_of_lt Nat.and_le_left h.lt, fun u => ?_, h.pos, fun u hu f => ?_, fun u hu f => ?_,
    fun u hu f => ?_, h.out⟩
  · rcases List.mem_or_eq_of_mem_set ha with ha | rfl
    · exact h.inside a ha
    · exact .inl rfl
  · rw [lanes]; split
    · exact Nat.zero_le _
    · exact h.small u
  · cases b : u.testBit i with
    | false => rw [keep b]; exact h.none u hu ((set_clear m i 0 b).1 ▸ f)
    | true => rw [lanes, b, if_pos rfl]
  all_goals
    cases b : u.testBit i with
    | false =>
      obtain ⟨e₁, e₂⟩ := set_clear m i 0 b
      rw [e₂, keep b]
      first | exact h.below u hu (e₁ ▸ f) | exact h.above u hu (e₁ ▸ f)
    | true => rw [gone b] at f; cases f

/-- A place of errors, as results. -/
theorem after_told {d k : Nat} (hd : 0 < d) (hk : 0 < k) (m : List Nat) (c : Kind) (g : Nat → Rat) (v : Nat) :
    (d : Rat) * after (d * k) (told m k c) g v = ((d : Rat) - Syndromes.mass c) * g v + rsum c fun a => (a.1 : Rat) * g (v ^^^ spread m a.2) := by
  have hd' : (d : Rat) ≠ 0 := Rat.ne_of_gt (Rat.natCast_pos.2 hd)
  have hk' : (k : Rat) ≠ 0 := Rat.ne_of_gt (Rat.natCast_pos.2 hk)
  have one (a : Nat) : (d : Rat) * (((a * k : Nat) : Rat) / ((d * k : Nat) : Rat)) = a := by
    have both := Rat.mul_inv_cancel _ (Rat.ne_of_gt (Rat.mul_pos (Rat.natCast_pos.2 hd) (Rat.natCast_pos.2 hk)))
    rw [Rat.natCast_mul, Rat.natCast_mul, Rat.div_def]
    generalize ((d : Rat) * k)⁻¹ = j at both ⊢
    calc (d : Rat) * (a * k * j) = a * (d * k * j) := by grind
      _ = a := by rw [both, Rat.mul_one]
  rw [after, told, rsum_map, Rat.mul_add, ← rsum_mul, Syndromes.mass_eq, rsum_congr (g := fun a => (a.1 : Rat) * g (v ^^^ spread m a.2) - g v * a.1) fun a _ => by
    rw [← Rat.mul_assoc, one]; grind, rsum_sub', rsum_mul]
  grind

theorem Holds.errors (h : Holds w n den m t S N A) {d k r : Nat} {c : Kind} (is : d * k = den) (den₀ : 0 < den) (d₀ : 0 < d) (hr : r < w)
    (inside : c.all (fun a => within m a.2) = true) (fits : Syndromes.mass c ≤ d) (room : N.B * d < 2 ^ w) {K : Nat → Bool}
    (ok : shares (sizes w) n A c (Nat.mul (Nat.sub d (Syndromes.mass c)) A) K = true) :
    ∃ A', K A' = true ∧ Holds w n den m t (told m k c :: S) ⟨N.W * d, N.R + r, N.B * d / 2 ^ r, N.δ * d / 2 ^ r + 2⟩ ((A' >>> r) &&& rep w (2 ^ (w - r) - 1) n) := by
  subst is
  have hw : 0 < w := Nat.lt_of_le_of_lt (Nat.zero_le _) hr
  have k₀ : 0 < k := Nat.pos_of_ne_zero fun e => by rw [e, Nat.mul_zero] at den₀; exact absurd den₀ (Nat.lt_irrefl 0)
  have hA := packs_self h.lt
  have first (v : Nat) : (d - Syndromes.mass c) * lane w A v ≤ (d - Syndromes.mass c) * N.B := Nat.mul_le_mul_left _ (h.small v)
  have total : (d - Syndromes.mass c) * N.B + Syndromes.mass c * N.B = N.B * d := by rw [← Nat.add_mul, Nat.sub_add_cancel fits, Nat.mul_comm]
  obtain ⟨lt, B, hB, ok⟩ := shares_sound (L := sizes w) hw hA h.small c (hA.mul (c := d - Syndromes.mass c) fun j _ => by have := first j; show _ < 2 ^ w; omega) first
    (by show (d - Syndromes.mass c) * N.B + 1 * (Syndromes.mass c * N.B) < 2 ^ w; omega) ok
  refine ⟨B, ok, ?_⟩
  let f (v : Nat) : Nat := (d - Syndromes.mass c) * lane w A v + brought (lane w A) c v
  have bound (v : Nat) : f v ≤ N.B * d := by have := first v; have := brought_le h.small c v; show _ + _ ≤ _; omega
  have lanes (v : Nat) : lane w ((B >>> r) &&& rep w (2 ^ (w - r) - 1) n) v = if v < 2 ^ n then f v / 2 ^ r else 0 := by
    rw [rep_eq]
    refine (Exact.lane_shift_mask (Nat.le_of_lt hr) _ _ v).trans ?_
    split
    · next hv => rw [show lane w B v = _ from hB v, if_pos hv]; show ((d - Syndromes.mass c) * lane w A v + 1 * brought (lane w A) c v) / _ = _; rw [Nat.one_mul]
    · rfl
  have less : ((d - Syndromes.mass c : Nat) : Rat) = (d : Rat) - Syndromes.mass c := by
    have : ((d - Syndromes.mass c + Syndromes.mass c : Nat) : Rat) = d := by rw [Nat.sub_add_cancel fits]
    rw [Rat.natCast_add] at this; grind
  have big (v : Nat) : ((f v : Nat) : Rat) = ((d - Syndromes.mass c : Nat) : Rat) * lane w A v + rsum c fun a => (a.1 : Rat) * lane w A (v ^^^ a.2) := by
    show (((d - Syndromes.mass c) * lane w A v + brought (lane w A) c v : Nat) : Rat) = _
    rw [Rat.natCast_add, Rat.natCast_mul, brought_eq]
  have two : (0 : Rat) < 2 ^ r := Rat.pow_pos (by decide)
  have factor : Notes.factor ⟨N.W * d, N.R + r, N.B * d / 2 ^ r, N.δ * d / 2 ^ r + 2⟩ * 2 ^ r = N.factor * d := by
    show ((N.W * d : Nat) : Rat) / 2 ^ (N.R + r) * 2 ^ r = N.W / 2 ^ N.R * d
    have a : (2 : Rat) ^ N.R ≠ 0 := Rat.ne_of_gt (Rat.pow_pos (by decide))
    have b : (2 : Rat) ^ r ≠ 0 := Rat.ne_of_gt two
    have e : ((N.W * d : Nat) : Rat) / 2 ^ (N.R + r) * 2 ^ (N.R + r) = (N.W * d : Nat) := Rat.div_mul_cancel (Rat.ne_of_gt (Rat.pow_pos (by decide)))
    have e' : (N.W : Rat) / 2 ^ N.R * 2 ^ N.R = N.W := Rat.div_mul_cancel a
    generalize ((N.W * d : Nat) : Rat) / 2 ^ (N.R + r) = x at e ⊢
    generalize (N.W : Rat) / 2 ^ N.R = y at e' ⊢
    have : (x * 2 ^ r) * 2 ^ N.R = (y * d) * 2 ^ N.R := by
      rw [pow_add, Rat.natCast_mul, ← e'] at e; grind
    have cancel := congrArg (· * (2 ^ N.R : Rat)⁻¹) this
    simpa only [Rat.mul_assoc, Rat.mul_inv_cancel _ a, Rat.mul_one] using cancel
  -- the new value before the division
  have value (u : Nat) (hu : u < 2 ^ n) (hm : within m u = true) :
      (f u : Rat) ≤ N.factor * d * mean (d * k) (told m k c :: S) nothing (spread m u) ∧
      N.factor * d * mean (d * k) (told m k c :: S) nothing (spread m u) ≤ f u + d * N.δ := by
    have exact_ : N.factor * d * mean (d * k) (told m k c :: S) nothing (spread m u) = ((d - Syndromes.mass c : Nat) : Rat) * (N.factor * mean (d * k) S nothing (spread m u))
        + rsum c fun a => (a.1 : Rat) * (N.factor * mean (d * k) S nothing (spread m (u ^^^ a.2))) := by
      have := after_told d₀ k₀ m c (mean (d * k) S nothing) (spread m u)
      rw [mean, Rat.mul_assoc, this, less, Rat.mul_add, ← rsum_mul]
      congr 1
      · grind
      · exact rsum_congr fun a _ => by rw [spread_xor]; grind
    have near (a : Nat × Nat) (ha : a ∈ c) := within_xor (List.all_eq_true.1 inside a ha) u
    have small' (a : Nat × Nat) (ha : a ∈ c) : u ^^^ a.2 < 2 ^ n := Nat.xor_lt_two_pow hu (lt a ha)
    rw [exact_, big]
    constructor
    · refine add_le_add (Rat.mul_le_mul_of_nonneg_left (h.below u hu hm) Rat.natCast_nonneg) (rsum_le fun a ha => ?_)
      exact Rat.mul_le_mul_of_nonneg_left (h.below _ (small' a ha) (by rw [near a ha, hm])) Rat.natCast_nonneg
    · have one := Rat.mul_le_mul_of_nonneg_left (h.above u hu hm) (Rat.natCast_nonneg (a := d - Syndromes.mass c))
      have many := rsum_le (l := c) (f := fun a => (a.1 : Rat) * (N.factor * mean (d * k) S nothing (spread m (u ^^^ a.2)))) (g := fun a => (a.1 : Rat) * lane w A (u ^^^ a.2) + N.δ * a.1)
        fun a ha => by
          have := Rat.mul_le_mul_of_nonneg_left (h.above _ (small' a ha) (by rw [near a ha, hm])) (Rat.natCast_nonneg (a := a.1))
          rwa [Rat.mul_add, Rat.mul_comm (a.1 : Rat) N.δ] at this
      rw [rsum_add, rsum_mul, ← Syndromes.mass_eq] at many
      refine Rat.le_trans (add_le_add one many) ?_
      rw [less, collect]; exact Rat.le_refl
  refine ⟨h.len, h.inside, Vec.lt_of_lanes hw fun j hj => by rw [lanes, if_neg (Nat.not_lt.2 hj)], fun u => ?_, Nat.mul_pos h.pos d₀, fun u hu hm => ?_, fun u hu hm => ?_,
    fun u hu hm => ?_, fun φ even v hv => ?_⟩
  · rw [lanes]; split
    · exact Nat.div_le_div_right (bound u)
    · exact Nat.zero_le _
  · rw [lanes, if_pos hu]
    have : f u = 0 := by
      refine Rat.natCast_inj.1 ?_
      rw [big, h.none u hu hm, rsum_congr (g := fun _ => 0) fun a ha => ?_, rsum_zero]
      · grind
      · rw [h.none _ (Nat.xor_lt_two_pow hu (lt a ha)) (by rw [within_xor (List.all_eq_true.1 inside a ha), hm])]; exact Rat.mul_zero _
    rw [this, Nat.zero_div]
  · refine Rat.le_of_mul_le_mul_right ?_ two
    have down : ((f u / 2 ^ r : Nat) : Rat) * 2 ^ r ≤ f u := by exact_mod_cast Nat.div_mul_le_self (f u) (2 ^ r)
    rw [lanes, if_pos hu, mul_right_comm, factor]
    exact Rat.le_trans down (value u hu hm).1
  · refine Rat.le_of_mul_le_mul_right ?_ two
    rw [lanes, if_pos hu, mul_right_comm, factor]
    refine Rat.le_trans (value u hu hm).2 ?_
    have up : f u + d * N.δ ≤ (f u / 2 ^ r + (N.δ * d / 2 ^ r + 2)) * 2 ^ r := by
      have a := Nat.lt_div_mul_add (a := f u) (Nat.two_pow_pos r)
      have b := Nat.lt_div_mul_add (a := N.δ * d) (Nat.two_pow_pos r)
      rw [Nat.add_mul, Nat.add_mul, Nat.mul_comm d]; omega
    exact_mod_cast up
  · have zero := h.out φ even v hv
    show after (d * k) _ _ v = 0
    rw [after, zero, rsum_congr (g := fun _ => 0) fun a ha => ?_, rsum_zero]
    · exact Rat.add_zero 0
    · obtain ⟨b, hb, rfl⟩ := List.mem_map.1 ha
      dsimp only
      rw [h.out φ even (v ^^^ spread m b.2) (by rw [odd_xor', hv, even_spread (even_slots h.inside even)]; rfl)]
      grind

/-- **The steps compute the table.** -/
theorem table_sound (den₀ : 0 < den) (hw : 0 < w) {l : List Step} {R : List Nat × List Kind} (h : Holds w n den m t S N A) (known : places den l m t = some R)
    {K : Notes → Nat → Bool} (ok : table w n l N A K = true) :
    ∃ t' S' N' A', S'.Perm (R.2 ++ S) ∧ Holds w n den R.1 t' S' N' A' ∧ K N' A' = true := by
  induction l generalizing m t S N A R with
  | nil =>
    obtain rfl := Option.some.inj known
    exact ⟨t, S, N, A, .refl _, h, ok⟩
  | cons s l ih =>
    change step w n s N A (fun N A => table w n l N A K) = true at ok
    cases s with
    | enter i a φ m' =>
      rw [places] at known
      split at known
      · next c =>
        refine ih (c.2.2.2 ▸ h.enter c.1 (fun b hb => ?_) c.2.2.1) known ok
        have := List.all_eq_true.1 c.2.1 b hb
        rwa [Bool.not_eq_true'] at this
      · cases known
    | leave i m' =>
      rw [places] at known
      split at known
      · next c =>
        obtain ⟨hi, ok⟩ := if_true'.1 ok
        exact ih (c ▸ h.leave hw (Nat.blt_eq ▸ hi)) known (force_true.1 ok)
      · cases known
    | errors d k r c =>
      rw [places] at known
      split at known
      · next e =>
        obtain ⟨R', known', rfl⟩ := Option.map_eq_some_iff.1 known
        obtain ⟨fits, ok⟩ := if_true'.1 ok
        obtain ⟨hr, ok⟩ := if_true'.1 ok
        obtain ⟨d₀, ok⟩ := if_true'.1 ok
        obtain ⟨room, ok⟩ := if_true'.1 ok
        obtain ⟨A', ok, h'⟩ := h.errors e.1 den₀ (Nat.blt_eq ▸ d₀) (Nat.blt_eq ▸ hr) e.2 (Nat.ble_eq ▸ fits) (Nat.blt_eq ▸ room) ok
        rw [force_true, force_true, force_true, force_true, force_true] at ok
        obtain ⟨t', S', N', A'', perm, h', ok⟩ := ih h' known' ok
        exact ⟨t', S', N', A'', perm.trans List.perm_middle, h', ok⟩
      · cases known

/-! ## The two probabilities -/

private theorem xor_zero {a b : Nat} : a ^^^ b = 0 ↔ a = b := by
  constructor
  · intro h; rw [← Nat.xor_zero a, ← Nat.xor_self b, ← Nat.xor_assoc, h, Nat.zero_xor]
  · rintro rfl; exact Nat.xor_self a

theorem mean_shift (den : Nat) (S : List Kind) (g : Nat → Rat) (a v : Nat) : mean den S (fun x => g (x ^^^ a)) v = mean den S g (v ^^^ a) := by
  induction S generalizing v with
  | nil => rfl
  | cons c S ih =>
    simp only [mean, after, ih]
    refine congrArg _ (rsum_congr fun b _ => ?_)
    rw [Nat.xor_assoc, Nat.xor_comm b.2, ← Nat.xor_assoc]

/-- Places without an effect. -/
theorem mean_filter (den : Nat) (S : List Kind) (g : Nat → Rat) : mean den (S.filter fun c => !c.isEmpty) g = mean den S g := by
  induction S with
  | nil => rfl
  | cons c S ih =>
    cases c with
    | nil =>
      rw [List.filter_cons_of_neg (by simp), ih]
      funext v; show _ = mean den S g v + 0; rw [Rat.add_zero]
    | cons a c => rw [List.filter_cons_of_pos (by simp), mean, mean, ih]

private theorem natCast_sub' {a b : Nat} (h : a ≤ b) : ((b - a : Nat) : Rat) = (b : Rat) - a := by
  have : ((b - a + a : Nat) : Rat) = b := by rw [Nat.sub_add_cancel h]
  rw [Rat.natCast_add] at this; grind

/-- From the entries to the probabilities `F` and `G`: without and with the observable. -/
private theorem ends {σ T W F G y x δ few many low high unit : Rat} (σ₀ : 0 < σ) (T₀ : 0 < T) (unit₀ : 0 < unit) (is : σ * T = W)
    (hF : y ≤ σ * F ∧ σ * F ≤ y + δ) (hG : x ≤ σ * G ∧ σ * G ≤ x + δ) (low₀ : 0 ≤ low) (low₁ : low ≤ unit) (high₀ : 0 ≤ high) (high₁ : high ≤ unit)
    (h₁ : few * W ≤ (y + x) * T * unit) (h₂ : (y + x + 2 * δ) * T * unit ≤ many * W) (h₃ : low * (y + δ) ≤ (unit - low) * x) (h₄ : (unit - high) * (x + δ) ≤ high * y) :
    few / unit ≤ F + G ∧ F + G ≤ many / unit ∧ low / unit * (F + G) ≤ G ∧ G ≤ high / unit * (F + G) := by
  have frac (a : Rat) : a / unit * unit = a := Rat.div_mul_cancel (Rat.ne_of_gt unit₀)
  have M₀ : 0 < σ * T * unit := Rat.mul_pos (Rat.mul_pos σ₀ T₀) unit₀
  have m₀ : 0 < σ * unit := Rat.mul_pos σ₀ unit₀
  have Tu : 0 ≤ T * unit := Rat.le_of_lt (Rat.mul_pos T₀ unit₀)
  have sumLow := Rat.mul_le_mul_of_nonneg_right (add_le_add hF.1 hG.1) Tu
  have sumHigh := Rat.mul_le_mul_of_nonneg_right (add_le_add hF.2 hG.2) Tu
  refine ⟨Rat.le_of_mul_le_mul_left ?_ M₀, Rat.le_of_mul_le_mul_left ?_ M₀, Rat.le_of_mul_le_mul_left ?_ m₀, Rat.le_of_mul_le_mul_left ?_ m₀⟩
  · have := frac few; generalize few / unit = q at this ⊢; subst this; subst is; grind
  · have := frac many; generalize many / unit = q at this ⊢; subst this; subst is; grind
  · have a := Rat.mul_le_mul_of_nonneg_left hF.2 low₀
    have b := Rat.mul_le_mul_of_nonneg_left hG.1 (show 0 ≤ unit - low by grind)
    have := frac low; generalize low / unit = q at this ⊢; subst this; grind
  · have a := Rat.mul_le_mul_of_nonneg_left hF.1 high₀
    have b := Rat.mul_le_mul_of_nonneg_left hG.2 (show 0 ≤ unit - high by grind)
    have := frac high; generalize high / unit = q at this ⊢; subst this; grind

/-- **What the check means**: how likely it is that no detector fires, and that the observable is flipped if none does. -/
structure Rate (C : Circuit) (few many low high : Rat) : Prop where
  few : few ≤ C.expect fun s _ => ind (s = 0)
  many : C.expect (fun s _ => ind (s = 0)) ≤ many
  low : low * C.expect (fun s _ => ind (s = 0)) ≤ C.expect fun s l => ind (s = 0 ∧ l ≠ 0)
  high : C.expect (fun s l => ind (s = 0 ∧ l ≠ 0)) ≤ high * C.expect fun s _ => ind (s = 0)

/-- **The rate of the shots that are kept**: the probability that the observable is flipped, given that no detector fires. -/
theorem Rate.given {C : Circuit} {few many low high : Rat} (h : Rate C few many low high) (some : 0 < few) :
    low ≤ C.expect (fun s l => ind (s = 0 ∧ l ≠ 0)) / C.expect (fun s _ => ind (s = 0)) ∧
      C.expect (fun s l => ind (s = 0 ∧ l ≠ 0)) / C.expect (fun s _ => ind (s = 0)) ≤ high := by
  have pos : 0 < C.expect fun s _ => ind (s = 0) := Std.lt_of_lt_of_le some h.few
  have is := Rat.div_mul_cancel (a := C.expect fun s l => ind (s = 0 ∧ l ≠ 0)) (Rat.ne_of_gt pos)
  exact ⟨Rat.le_of_mul_le_mul_right (is.symm ▸ h.low) pos, Rat.le_of_mul_le_mul_right (is.symm ▸ h.high) pos⟩

/-- **The check.**  The probabilities start as `2 ^ s`.  Entry `0` of the last table is for no detector and no observable, and entry `u` for the observable
alone.  `few`, `many`, `low` and `high` have the denominator `unit`. -/
noncomputable def ok (w n s : Nat) (C : Circuit) (steps : List Step) (u few many low high unit : Nat) : Bool :=
  Nat.blt s w &&! Nat.blt 0 C.den &&! Nat.blt 0 unit &&! Nat.ble low unit &&! Nat.ble high unit &&! Nat.beq C.observables.length 1 &&! Nat.blt u (Nat.pow 2 n) &&!
    force (Nat.add C.detectors.length C.observables.length) fun q => pass q C.turns C.ops fun _ _ S =>
      Option.rec (motive := fun _ => Bool) false (fun R => (S.filter fun c => !c.isEmpty).isPerm R.2 &&! within R.1 u &&! Nat.beq (spread R.1 u) (Nat.pow 2 C.detectors.length) &&!
        force (Nat.pow 2 s) fun o => table w n steps ⟨o, 0, o, 0⟩ o fun N A => force (lane w A 0) fun y => force (lane w A u) fun x =>
          force (Nat.mul (Nat.pow 2 N.R) unit) fun T =>
          Nat.ble (Nat.mul few N.W) (Nat.mul (Nat.add y x) T) &&! Nat.ble (Nat.mul (Nat.add (Nat.add y x) (Nat.mul 2 N.δ)) T) (Nat.mul many N.W) &&!
          Nat.ble (Nat.mul low (Nat.add y N.δ)) (Nat.mul (Nat.sub unit low) x) &&! Nat.ble (Nat.mul (Nat.sub unit high) (Nat.add x N.δ)) (Nat.mul high y))
        (places C.den steps (List.replicate n 0) [])

theorem ok_sound {w n s : Nat} {C : Circuit} {steps : List Step} {u few many low high unit : Nat} (h : ok w n s C steps u few many low high unit = true) :
    Rate C (few / unit) (many / unit) (low / unit) (high / unit) := by
  obtain ⟨hs, h⟩ := if_true'.1 h
  obtain ⟨den₀, h⟩ := if_true'.1 h
  obtain ⟨unit₀, h⟩ := if_true'.1 h
  obtain ⟨low₁, h⟩ := if_true'.1 h
  obtain ⟨high₁, h⟩ := if_true'.1 h
  obtain ⟨one, h⟩ := if_true'.1 h
  obtain ⟨hu, h⟩ := if_true'.1 h
  have hs : s < w := Nat.blt_eq ▸ hs
  have den₀ : 0 < C.den := Nat.blt_eq ▸ den₀
  have unit₀ : 0 < unit := Nat.blt_eq ▸ unit₀
  have low₁ : low ≤ unit := Nat.ble_eq ▸ low₁
  have high₁ : high ≤ unit := Nat.ble_eq ▸ high₁
  have one : C.observables.length = 1 := Nat.eq_of_beq_eq_true one
  have hu : u < 2 ^ n := Nat.blt_eq ▸ hu
  obtain ⟨_, _, S, law, h⟩ := C.expect_mean (force_true.1 h)
  revert h
  cases known : places C.den steps (List.replicate n 0) [] with
  | none => intro h; cases h
  | some R =>
  intro h
  obtain ⟨perm, h⟩ := if_true'.1 h
  obtain ⟨inside, h⟩ := if_true'.1 h
  obtain ⟨is, h⟩ := if_true'.1 h
  have is : spread R.1 u = 2 ^ C.detectors.length := Nat.eq_of_beq_eq_true is
  obtain ⟨t, S', N, A, perm', holds, h⟩ := table_sound den₀ (Nat.lt_of_le_of_lt (Nat.zero_le _) hs) (.start hs n C.den) known (force_true.1 h)
  rw [List.append_nil] at perm'
  rw [force_true, force_true, force_true] at h
  obtain ⟨h₁, h⟩ := if_true'.1 h
  obtain ⟨h₂, h⟩ := if_true'.1 h
  obtain ⟨h₃, h₄⟩ := if_true'.1 h
  have h₁ : few * N.W ≤ (lane w A 0 + lane w A u) * (2 ^ N.R * unit) := Nat.ble_eq ▸ h₁
  have h₂ : (lane w A 0 + lane w A u + 2 * N.δ) * (2 ^ N.R * unit) ≤ many * N.W := Nat.ble_eq ▸ h₂
  have h₃ : low * (lane w A 0 + N.δ) ≤ (unit - low) * lane w A u := Nat.ble_eq ▸ h₃
  have h₄ : (unit - high) * (lane w A u + N.δ) ≤ high * lane w A 0 := Nat.ble_eq ▸ h₄
  have same : mean C.den S nothing = mean C.den S' nothing := by
    rw [← mean_filter, mean_perm _ (List.isPerm_iff.1 perm), mean_perm _ perm']
  -- the two entries
  have entry (o : Nat) : C.expect (fun s l => ind (s = 0 ∧ l = o)) = mean C.den S' nothing (o * 2 ^ C.detectors.length) := by
    rw [law, ← same]
    have : (fun v => ind (v % 2 ^ C.detectors.length = 0 ∧ v / 2 ^ C.detectors.length = o)) = fun v => nothing (v ^^^ o * 2 ^ C.detectors.length) := by
      funext v
      refine congrArg ind (propext ?_)
      rw [show (v ^^^ o * 2 ^ C.detectors.length = 0) = (v = o * 2 ^ C.detectors.length) from propext xor_zero]
      have := Nat.div_add_mod v (2 ^ C.detectors.length)
      constructor
      · rintro ⟨a, b⟩; rw [a, b, Nat.mul_comm] at this; omega
      · rintro rfl; exact ⟨Nat.mul_mod_left _ _, Nat.mul_div_cancel _ (Nat.two_pow_pos _)⟩
    rw [this, mean_shift, Nat.zero_xor]
  have e₀ : (lane w A 0 : Rat) ≤ N.factor * C.expect (fun s l => ind (s = 0 ∧ l = 0)) ∧ N.factor * C.expect (fun s l => ind (s = 0 ∧ l = 0)) ≤ lane w A 0 + N.δ := by
    have a := holds.below 0 (Nat.two_pow_pos n) (spread_zero _).1
    have b := holds.above 0 (Nat.two_pow_pos n) (spread_zero _).1
    rw [(spread_zero _).2] at a b
    rw [entry, Nat.zero_mul]; exact ⟨a, b⟩
  have e₁ : (lane w A u : Rat) ≤ N.factor * C.expect (fun s l => ind (s = 0 ∧ l = 1)) ∧ N.factor * C.expect (fun s l => ind (s = 0 ∧ l = 1)) ≤ lane w A u + N.δ := by
    have a := holds.below u hu inside
    have b := holds.above u hu inside
    rw [is] at a b
    rw [entry, Nat.one_mul]; exact ⟨a, b⟩
  -- the observable is a bit
  have bit (s : PauliFrame) : parities s.m C.observables < 2 := by have := Tables.parities_lt s.m C.observables; rwa [one] at this
  have flipped : C.expect (fun s l => ind (s = 0 ∧ l ≠ 0)) = C.expect fun s l => ind (s = 0 ∧ l = 1) := by
    show outcome _ _ _ _ = outcome _ _ _ _
    congr 1; funext s
    refine congrArg ind (propext (and_congr_right fun _ => ?_))
    have := bit s; omega
  have all : C.expect (fun s _ => ind (s = 0)) = C.expect (fun s l => ind (s = 0 ∧ l = 0)) + C.expect fun s l => ind (s = 0 ∧ l = 1) := by
    show outcome _ _ _ _ = outcome _ _ _ _ + outcome _ _ _ _
    rw [← congrFun (outcome_add ..) _]
    congr 1; funext s
    have := bit s
    dsimp only
    by_cases z : parities s.m C.detectors = 0
    · rcases (by omega : parities s.m C.observables = 0 ∨ parities s.m C.observables = 1) with o | o
      · rw [ind_true z, ind_true ⟨z, o⟩, ind_false fun h => by omega, Rat.add_zero]
      · rw [ind_true z, ind_false fun h => by omega, ind_true ⟨z, o⟩, Rat.zero_add]
    · rw [ind_false z, ind_false fun h => z h.1, ind_false fun h => z h.1, Rat.add_zero]
  have T₀ : (0 : Rat) < 2 ^ N.R := Rat.pow_pos (by decide)
  obtain ⟨r₁, r₂, r₃, r₄⟩ := ends (few := few) (many := many) (low := low) (high := high) (N.factor_pos holds.pos) T₀ (Rat.natCast_pos.2 unit₀)
    (Rat.div_mul_cancel (Rat.ne_of_gt T₀)) e₀ e₁ Rat.natCast_nonneg (Rat.natCast_le_natCast.2 low₁) Rat.natCast_nonneg (Rat.natCast_le_natCast.2 high₁)
    (by rw [Rat.mul_assoc]; exact_mod_cast h₁) (by rw [Rat.mul_assoc]; exact_mod_cast h₂)
    (by have := Rat.natCast_le_natCast.2 h₃; rwa [Rat.natCast_mul, Rat.natCast_mul, Rat.natCast_add, natCast_sub' low₁] at this)
    (by have := Rat.natCast_le_natCast.2 h₄; rwa [Rat.natCast_mul, Rat.natCast_mul, Rat.natCast_add, natCast_sub' high₁] at this)
  exact ⟨all ▸ r₁, all ▸ r₂, by rw [flipped, all]; exact r₃, by rw [flipped, all]; exact r₄⟩

end Kept
end LerProof
