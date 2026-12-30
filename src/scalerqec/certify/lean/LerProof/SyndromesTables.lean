import LerProof.SyndromesLaw
/-!
# The exact sum over all syndromes: what the tables say

`Below` is about the table of probabilities: no expected value is smaller than the sum over its entries.  `Least` is about the table of the lightest
weights: each set of edges weighs at least the entry of what it flips, and an entry below `far` is attained.
-/
namespace LerProof.Syndromes
open DecoderProof

section
variable {L : Sizes}

/-- What the widths allow. -/
structure Fits (L : Sizes) (den : Nat) : Prop where
  room : L.s + L.r + 1 < L.w
  wide : 43 ≤ L.w
  step : L.c * den ≤ 2 ^ L.r
  pos : 0 < L.c * den

/-! ## Exchanging entries -/

/-- The lowest bits of `e`, with one more of them. -/
theorem mod_succ (e b : Nat) : e % 2 ^ (b + 1) = if (e >>> b) % 2 = 0 then e % 2 ^ b else e % 2 ^ b ^^^ 2 ^ b := by
  have bit : e.testBit b = decide ((e >>> b) % 2 = 1) := by rw [Nat.testBit_eq_decide_div_mod_eq, Nat.shiftRight_eq_div_pow]
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_mod_two_pow]
  rcases Nat.mod_two_eq_zero_or_one (e >>> b) with h | h <;> rw [h] at bit ⊢ <;> simp only [if_pos, if_neg, Nat.one_ne_zero, not_false_eq_true,
    Nat.testBit_xor, Nat.testBit_mod_two_pow, Nat.testBit_two_pow] <;> by_cases e : i = b
  · subst e; simp [bit]
  · simp [show i < b + 1 ↔ i < b by omega]
  · subst e; simp [bit]
  · simp [show i < b + 1 ↔ i < b by omega, Ne.symm e]

theorem lt_of_packs {w n x : Nat} {f : Nat → Nat} (hw : 0 < w) (h : Packs w n x f) : x < 2 ^ (w * n) :=
  Vec.lt_of_lanes hw fun j hj => by rw [h j, if_neg (Nat.not_lt.2 hj)]

/-- The table with exchanged entries. -/
theorem turn_sound {n e P : Nat} {T : Nat → Nat} (hw : 0 < L.w) (h : Packs L.w (2 ^ n) P T) (he : e < 2 ^ n) {k : Nat → Bool}
    (ok : turn L n e P k = true) : ∃ Q, Packs L.w (2 ^ n) Q (fun v => T (v ^^^ e)) ∧ k Q = true := by
  have main : ∀ m ≤ n, ∀ {P : Nat} {T : Nat → Nat}, Packs L.w (2 ^ n) P T →
      (Nat.rec (motive := fun _ => Nat → (Nat → Bool) → Bool) (fun P k => k P) (fun b ih P k =>
        if! (Nat.beq (Nat.mod (Nat.shiftRight e b) 2) 0) then (ih P k) else (force (Vec.flip L.w n b P) fun P => ih P k)) m P k) = true →
      ∃ Q, Packs L.w (2 ^ n) Q (fun v => T (v ^^^ e % 2 ^ m)) ∧ k Q = true := by
    intro m
    induction m with
    | zero => intro _ P T h ok; exact ⟨P, h.congr fun j _ => by rw [Nat.pow_zero, Nat.mod_one, Nat.xor_zero], ok⟩
    | succ b ih =>
      intro hb P T h ok
      dsimp only at ok
      rw [sel_rec] at ok
      rw [mod_succ]
      split at ok
      · next zero => rw [if_pos (show e >>> b % 2 = 0 from Nat.eq_of_beq_eq_true zero)]; exact ih (by omega) h ok
      · next one =>
        rw [if_neg fun h : e >>> b % 2 = 0 => one (Nat.beq_eq.symm ▸ h)]
        rw [force_true] at ok
        obtain ⟨lt, lanes⟩ := Vec.lane_flip hw (show b < n by omega) (lt_of_packs hw h)
        have h' : Packs L.w (2 ^ n) (Vec.flip L.w n b P) fun v => T (v ^^^ 2 ^ b) := fun j => by
          split
          · next hj => rw [lanes j hj, h, if_pos (Nat.xor_lt_two_pow hj (Nat.pow_lt_pow_right (by decide) hb))]
          · next hj => exact lane_eq_zero lt (Nat.le_of_not_lt hj)
        obtain ⟨Q, hQ, ok⟩ := ih (by omega) h' ok
        exact ⟨Q, hQ.congr fun j _ => by rw [Nat.xor_assoc], ok⟩
  have := main n (Nat.le_refl n) h ok
  rwa [Nat.mod_eq_of_lt he] at this

/-! ## Probabilities -/

/-- The factor between an entry and a probability, after `k` operations. -/
def scale (L : Sizes) (den : Nat) : Nat → Rat
  | 0 => 2 ^ L.s
  | k + 1 => scale L den k * ((L.c * den : Nat) / 2 ^ L.r)

/-- No expected value after the operations `S` is smaller than the sum over the entries of `P`. -/
structure Below (L : Sizes) (den : Nat) (S : List Kind) (n P : Nat) : Prop where
  lt : P < 2 ^ (L.w * 2 ^ n)
  small : ∀ v, lane L.w P v ≤ 2 ^ L.s
  le : ∀ m ≥ n, ∀ g : Nat → Rat, (∀ v, 0 ≤ g v) → rsum (List.range (2 ^ m)) (fun v => (lane L.w P v : Rat) * g v) ≤ scale L den S.length * mean den S g 0

theorem mass_eq (c : Kind) : ((mass c : Nat) : Rat) = rsum c fun a => (a.1 : Rat) := by
  induction c with
  | nil => rfl
  | cons a c ih => rw [rsum_cons, ← ih, ← Rat.natCast_add]; rfl

/-- What `shares` adds: for each fault the entries that it brings here. -/
def brought (T : Nat → Nat) (c : Kind) (v : Nat) : Nat := c.foldr (fun a s => a.1 * T (v ^^^ a.2) + s) 0

theorem brought_eq (T : Nat → Nat) (c : Kind) (v : Nat) : (brought T c v : Rat) = rsum c fun a => (a.1 : Rat) * T (v ^^^ a.2) := by
  induction c with
  | nil => rfl
  | cons a c ih => rw [rsum_cons, ← ih, ← Rat.natCast_mul, ← Rat.natCast_add]; rfl

theorem brought_le {T : Nat → Nat} {b : Nat} (h : ∀ v, T v ≤ b) (c : Kind) (v : Nat) : brought T c v ≤ mass c * b := by
  induction c with
  | nil => exact Nat.zero_le _
  | cons a c ih =>
    show a.1 * T (v ^^^ a.2) + brought T c v ≤ (a.1 + mass c) * b
    rw [Nat.add_mul]; exact Nat.add_le_add (Nat.mul_le_mul_left _ (h _)) ih

theorem shares_sound {n P : Nat} {T : Nat → Nat} (hw : 0 < L.w) (h : Packs L.w (2 ^ n) P T) {b : Nat} (hT : ∀ v, T v ≤ b) (c : Kind) {A : Nat}
    {f : Nat → Nat} (hA : Packs L.w (2 ^ n) A f) {u : Nat} (hf : ∀ v, f v ≤ u) (room : u + L.c * (mass c * b) < 2 ^ L.w) {k : Nat → Bool}
    (ok : shares L n P c A k = true) :
    (∀ a ∈ c, a.2 < 2 ^ n) ∧ ∃ B, Packs L.w (2 ^ n) B (fun v => f v + L.c * brought T c v) ∧ k B = true := by
  induction c generalizing A f u with
  | nil => exact ⟨nofun, A, hA, ok⟩
  | cons a c ih =>
    change @Bool.rec (fun _ => Bool) false (turn L n a.2 P fun Q => force (Nat.add A (Nat.mul (Nat.mul L.c a.1) Q)) fun T => shares L n P c T k)
      (Nat.blt a.2 (Nat.pow 2 n)) = true at ok
    obtain ⟨lt, ok⟩ := if_true'.1 ok
    have lt : a.2 < 2 ^ n := Nat.blt_eq ▸ lt
    obtain ⟨Q, hQ, ok⟩ := turn_sound hw h lt ok
    have mass_cons : mass (a :: c) = a.1 + mass c := rfl
    have room' : u + L.c * a.1 * b + L.c * (mass c * b) < 2 ^ L.w := by
      rw [mass_cons, Nat.add_mul, Nat.mul_add, ← Nat.mul_assoc, ← Nat.add_assoc] at room; exact room
    have one (v : Nat) : L.c * a.1 * T (v ^^^ a.2) ≤ L.c * a.1 * b := Nat.mul_le_mul_left _ (hT _)
    have hA' := hA.add (hQ.mul (c := L.c * a.1) fun j _ => by have := one j; omega) fun j _ => by have := one j; have := hf j; omega
    obtain ⟨all, B, hB, ok⟩ := ih hA' (fun v => Nat.add_le_add (hf v) (one v)) room' (force_true.1 ok)
    refine ⟨List.forall_mem_cons.2 ⟨lt, all⟩, B, hB.congr fun j _ => ?_, ok⟩
    show _ = f j + L.c * (a.1 * T (j ^^^ a.2) + brought T c j)
    rw [Nat.mul_add, ← Nat.mul_assoc, Nat.add_assoc]

private theorem pow_pos (n : Nat) : (0 : Rat) < 2 ^ n := Rat.pow_pos (by decide)

theorem scale_pos {den : Nat} (fits : Fits L den) : ∀ k, 0 < scale L den k
  | 0 => pow_pos _
  | k + 1 => Rat.mul_pos (scale_pos fits k) (by
      rw [Rat.div_def]; exact Rat.mul_pos (Rat.natCast_pos.2 fits.pos) (Rat.inv_pos.2 (pow_pos _)))

theorem scale_le {den : Nat} (fits : Fits L den) : ∀ k, scale L den k ≤ 2 ^ L.s
  | 0 => Rat.le_refl
  | k + 1 => by
    have step : ((L.c * den : Nat) : Rat) / 2 ^ L.r ≤ 1 := by
      rw [Rat.div_def]
      have := Rat.mul_le_mul_of_nonneg_right (show ((L.c * den : Nat) : Rat) ≤ 2 ^ L.r by exact_mod_cast fits.step) (Rat.le_of_lt (Rat.inv_pos.2 (pow_pos L.r)))
      rwa [Rat.mul_inv_cancel _ (Rat.ne_of_gt (pow_pos _))] at this
    have := Rat.mul_le_mul_of_nonneg_left step (Rat.le_of_lt (scale_pos fits k))
    rw [Rat.mul_one] at this
    exact Rat.le_trans this (scale_le fits k)

/-- Packs of a number that is small enough. -/
theorem packs_self {w n P : Nat} (h : P < 2 ^ (w * 2 ^ n)) : Packs w (2 ^ n) P (lane w P) := fun j => by
  split
  · rfl
  · exact lane_eq_zero h (Nat.le_of_not_lt ‹_›)

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl
private theorem move_in (t x y z : Rat) : t * (x * (y - z)) = x * (t * y - t * z) := by grind
private theorem move_out (x t y : Rat) : x * (t * y) = y * (x * t) := by grind
private theorem spread_out (c d t z y : Rat) : c * (d * t + z) * y = c * (d * (t * y) + y * z) := by grind

/-- One more operation. -/
theorem blur_sound {den n m P : Nat} (fits : Fits L den) {S : List Kind} {c : Kind} (h : Below L den S n P) (hn : n ≤ m) {k : Nat → Bool}
    (ok : blur L den m P c k = true) : ∃ Q, Below L den (c :: S) m Q ∧ k Q = true := by
  have hw : 0 < L.w := Nat.lt_of_lt_of_le (by decide) fits.wide
  obtain ⟨mass_le, ok⟩ := if_true'.1 ok
  have mass_le : mass c ≤ den := Nat.ble_eq ▸ mass_le
  have wide : P < 2 ^ (L.w * 2 ^ m) :=
    Nat.lt_of_lt_of_le h.lt (Nat.pow_le_pow_right (by decide) (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by decide) hn)))
  have hP := packs_self wide
  have total : L.c * (den - mass c) * 2 ^ L.s + L.c * (mass c * 2 ^ L.s) = L.c * den * 2 ^ L.s := by
    rw [← Nat.mul_assoc, ← Nat.add_mul, ← Nat.mul_add, Nat.sub_add_cancel mass_le]
  have full : L.c * den * 2 ^ L.s < 2 ^ L.w :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ fits.step) (by rw [← Nat.pow_add]; exact Nat.pow_lt_pow_right (by decide) (by have := fits.room; omega))
  have first (v : Nat) : L.c * (den - mass c) * lane L.w P v ≤ L.c * (den - mass c) * 2 ^ L.s := Nat.mul_le_mul_left _ (h.small v)
  obtain ⟨lt, B, hB, ok⟩ := shares_sound hw hP h.small c (hP.mul (c := L.c * (den - mass c)) fun j _ => by have := first j; omega) first (by omega) ok
  rw [force_true] at ok
  refine ⟨_, ?_, ok⟩
  have small := h.small
  generalize hT : lane L.w P = T at *
  let f (v : Nat) : Nat := L.c * (den - mass c) * T v + L.c * brought T c v
  have hf (v : Nat) : f v ≤ L.c * den * 2 ^ L.s :=
    total ▸ Nat.add_le_add (first v) (Nat.mul_le_mul_left _ (brought_le small c v))
  have lanes (v : Nat) : lane L.w (Nat.land (Nat.shiftRight B L.r) (rep L.w (Nat.sub (Nat.pow 2 (Nat.sub L.w L.r)) 1) m)) v
      = if v < 2 ^ m then f v / 2 ^ L.r else 0 := by
    rw [rep_eq]
    refine (Exact.lane_shift_mask (by have := fits.room; omega) _ _ v).trans ?_
    split
    · next hv => rw [hB, if_pos hv]
    · rfl
  refine ⟨Vec.lt_of_lanes hw fun j hj => by rw [lanes, if_neg (Nat.not_lt.2 hj)], fun v => ?_, fun M hM g g₀ => ?_⟩
  · rw [lanes]; split
    · refine Nat.div_le_of_le_mul (Nat.le_trans (hf v) ?_); exact Nat.mul_le_mul_right _ fits.step
    · exact Nat.zero_le _
  · have rpos := pow_pos L.r
    -- one entry
    have entry (v : Nat) : ((lane L.w (Nat.land (Nat.shiftRight B L.r) (rep L.w (Nat.sub (Nat.pow 2 (Nat.sub L.w L.r)) 1) m)) v : Nat) : Rat) * 2 ^ L.r
        ≤ (L.c : Rat) * (((den : Rat) - mass c) * T v + rsum c fun a => (a.1 : Rat) * T (v ^^^ a.2)) := by
      have big : ((f v : Nat) : Rat) = (L.c : Rat) * (((den : Rat) - mass c) * T v + rsum c fun a => (a.1 : Rat) * T (v ^^^ a.2)) := by
        rw [← brought_eq]
        have : ((den - mass c : Nat) : Rat) = (den : Rat) - mass c := by
          have : ((den - mass c + mass c : Nat) : Rat) = den := by rw [Nat.sub_add_cancel mass_le]
          rw [Rat.natCast_add] at this; grind
        rw [← this]
        show ((L.c * (den - mass c) * T v + L.c * brought T c v : Nat) : Rat) = _
        rw [Rat.natCast_add, Rat.natCast_mul, Rat.natCast_mul, Rat.natCast_mul]; grind
      rw [← big, lanes]
      split
      · exact_mod_cast Nat.div_mul_le_self (f v) (2 ^ L.r)
      · rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.zero_mul]; exact Rat.natCast_nonneg
    have T₀ (v : Nat) : (0 : Rat) ≤ T v := Rat.natCast_nonneg
    let V := List.range (2 ^ M)
    -- all entries, with the exchange done to `g`
    have sum : rsum V (fun v => (L.c : Rat) * (((den : Rat) - mass c) * T v + rsum c fun a => (a.1 : Rat) * T (v ^^^ a.2)) * g v)
        = (L.c * den : Nat) * rsum V fun v => (T v : Rat) * after den c g v := by
      have den₀ : (den : Rat) ≠ 0 := by
        have := fits.pos
        have : den ≠ 0 := fun e => by rw [e, Nat.mul_zero] at this; exact absurd this (Nat.lt_irrefl 0)
        exact_mod_cast this
      have move (a : Nat × Nat) (ha : a ∈ c) : rsum V (fun v => (T (v ^^^ a.2) : Rat) * g v) = rsum V fun v => (T v : Rat) * g (v ^^^ a.2) := by
        have := Vec.rsum_xor (n := M) (d := a.2) (Nat.lt_of_lt_of_le (lt a ha) (Nat.pow_le_pow_right (by decide) hM))
          (f := fun v => (T v : Rat) * g (v ^^^ a.2)) fun v => Rat.mul_nonneg (T₀ v) (g₀ _)
        simpa only [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] using this
      have left : rsum V (fun v => (L.c : Rat) * (((den : Rat) - mass c) * T v + rsum c fun a => (a.1 : Rat) * T (v ^^^ a.2)) * g v)
          = L.c * (((den : Rat) - mass c) * rsum V (fun v => (T v : Rat) * g v) + rsum c fun a => (a.1 : Rat) * rsum V fun v => (T v : Rat) * g (v ^^^ a.2)) := by
        rw [rsum_congr (g := fun v => (L.c : Rat) * (((den : Rat) - mass c) * ((T v : Rat) * g v) + rsum c fun a => (a.1 : Rat) * ((T (v ^^^ a.2) : Rat) * g v))) fun v _ => ?_,
          rsum_mul, rsum_add, rsum_mul, rsum_comm]
        · congr 2
          exact rsum_congr fun a ha => by rw [rsum_mul, move a ha]
        · have out : rsum c (fun a => (a.1 : Rat) * ((T (v ^^^ a.2) : Rat) * g v)) = g v * rsum c fun a => (a.1 : Rat) * T (v ^^^ a.2) := by
            rw [← rsum_mul]; exact rsum_congr fun a _ => move_out ..
          show _ = (L.c : Rat) * (((den : Rat) - mass c) * ((T v : Rat) * g v) + rsum c fun a => (a.1 : Rat) * ((T (v ^^^ a.2) : Rat) * g v))
          rw [out]; exact spread_out ..
      have right : rsum V (fun v => (T v : Rat) * after den c g v)
          = rsum V (fun v => (T v : Rat) * g v) + rsum c fun a => (a.1 : Rat) / den * (rsum V (fun v => (T v : Rat) * g (v ^^^ a.2)) - rsum V fun v => (T v : Rat) * g v) := by
        rw [rsum_congr (g := fun v => (T v : Rat) * g v + rsum c fun a => (a.1 : Rat) / den * ((T v : Rat) * g (v ^^^ a.2) - (T v : Rat) * g v)) fun v _ => ?_, rsum_add, rsum_comm]
        · congr 1
          refine rsum_congr fun a _ => ?_
          rw [rsum_mul]; congr 1
          have := rsum_add V (fun v => (T v : Rat) * g (v ^^^ a.2) - (T v : Rat) * g v) fun v => (T v : Rat) * g v
          rw [rsum_congr (g := fun v => (T v : Rat) * g (v ^^^ a.2)) fun v _ => by grind] at this
          grind
        · rw [after, Rat.mul_add, ← rsum_mul]; congr 1; exact rsum_congr fun a _ => move_in ..
      rw [left, right, mass_eq, Rat.natCast_mul]
      generalize rsum V (fun v => (T v : Rat) * g v) = x
      have : rsum c (fun a => (a.1 : Rat) / den * (rsum V (fun v => (T v : Rat) * g (v ^^^ a.2)) - x))
          = (den : Rat)⁻¹ * (rsum c (fun a => (a.1 : Rat) * rsum V fun v => (T v : Rat) * g (v ^^^ a.2)) - x * rsum c fun a => (a.1 : Rat)) := by
        rw [← rsum_mul c x, ← rsum_sub', ← rsum_mul]; exact rsum_congr fun a _ => by rw [Rat.div_def]; grind
      rw [this]
      generalize rsum c (fun a => (a.1 : Rat) * rsum V fun v => (T v : Rat) * g (v ^^^ a.2)) = y
      generalize rsum c (fun a => (a.1 : Rat)) = z
      have inv := Rat.mul_inv_cancel _ den₀
      grind
    have := h.le M (Nat.le_trans hn hM) (after den c g) fun v => ?_
    · rw [hT] at this
      rw [List.length_cons, scale, mean_last]
      refine Rat.le_of_mul_le_mul_right (c := 2 ^ L.r) ?_ rpos
      rw [Rat.mul_comm _ (2 ^ L.r : Rat), ← rsum_mul]
      refine Rat.le_trans (rsum_le (g := fun v => (L.c : Rat) * (((den : Rat) - mass c) * T v + rsum c fun a => (a.1 : Rat) * T (v ^^^ a.2)) * g v) fun v _ => ?_) ?_
      · have := Rat.mul_le_mul_of_nonneg_right (entry v) (g₀ v); grind
      · rw [sum]
        have := Rat.mul_le_mul_of_nonneg_left this (c := (L.c * den : Nat)) Rat.natCast_nonneg
        refine Rat.le_trans this (le_of_same ?_)
        rw [Rat.div_def]
        have inv := Rat.inv_mul_cancel _ (Rat.ne_of_gt rpos)
        grind
    · -- the expected value is not negative
      have den_pos : (0 : Rat) ≤ (den : Rat)⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 (Rat.natCast_pos.2 (Nat.pos_of_ne_zero fun e => by
        have := fits.pos; rw [e, Nat.mul_zero] at this; exact absurd this (Nat.lt_irrefl 0))))
      rw [after]
      have : rsum c (fun a => (a.1 : Rat) / den * (g (v ^^^ a.2) - g v)) = rsum c (fun a => (a.1 : Rat) / den * g (v ^^^ a.2)) - (mass c : Rat) / den * g v := by
        rw [mass_eq, rsum_congr (g := fun a => (a.1 : Rat) / den * g (v ^^^ a.2) - (den : Rat)⁻¹ * g v * (a.1 : Rat)) fun a _ => by rw [Rat.div_def]; grind, rsum_sub', rsum_mul,
          Rat.div_def]; grind
      rw [this]
      have a₀ : 0 ≤ rsum c (fun a => (a.1 : Rat) / den * g (v ^^^ a.2)) :=
        rsum_nonneg fun a _ => Rat.mul_nonneg (Rat.div_def .. ▸ Rat.mul_nonneg Rat.natCast_nonneg den_pos) (g₀ _)
      have m₁ : (mass c : Rat) / den ≤ 1 := by
        rw [Rat.div_def]
        have den₀ : (den : Rat) ≠ 0 := by
          have := fits.pos
          have : den ≠ 0 := fun e => by rw [e, Nat.mul_zero] at this; exact absurd this (Nat.lt_irrefl 0)
          exact_mod_cast this
        have := Rat.mul_le_mul_of_nonneg_right (show (mass c : Rat) ≤ den by exact_mod_cast mass_le) den_pos
        rwa [Rat.mul_inv_cancel _ den₀] at this
      have := Rat.mul_le_mul_of_nonneg_right m₁ (g₀ v)
      grind

/-- **The table of probabilities.** -/
theorem spread_sound {den : Nat} (fits : Fits L den) (S : List Kind) {S₀ : List Kind} {n P : Nat} (h : Below L den S₀ n P) {k : Nat → Nat → Bool}
    (ok : spread L den S n P k = true) : ∃ S' n' P', S'.Perm (S ++ S₀) ∧ Below L den S' n' P' ∧ k n' P' = true := by
  induction S generalizing S₀ n P with
  | nil => exact ⟨S₀, n, P, .refl _, h, ok⟩
  | cons c S ih =>
    change (force (Nat.succ (top c)) fun m => if! (Nat.ble n m) then (blur L den m P c fun P => spread L den S m P k) else false) = true at ok
    obtain ⟨le, ok⟩ := if_true'.1 (force_true.1 ok)
    obtain ⟨Q, hQ, ok⟩ := blur_sound fits h (Nat.ble_eq ▸ le) ok
    obtain ⟨S', n', P', perm, h', ok⟩ := ih hQ ok
    exact ⟨S', n', P', perm.trans List.perm_middle, h', ok⟩

/-- Before the first operation nothing is flipped. -/
theorem below_start {den : Nat} (fits : Fits L den) : Below L den [] 0 (2 ^ L.s) := by
  have lanes (x : Nat) : lane L.w (2 ^ L.s) x = if x = 0 then 2 ^ L.s else 0 := by
    simpa using lane_single (Nat.pow_lt_pow_right (by decide) (by have := fits.room; omega) : 2 ^ L.s < 2 ^ L.w) 0 x
  refine ⟨?_, fun v => ?_, fun m _ g _ => ?_⟩
  · rw [Nat.pow_zero, Nat.mul_one]; exact Nat.pow_lt_pow_right (by decide) (by have := fits.room; omega)
  · rw [lanes]; split
    · exact Nat.le_refl _
    · exact Nat.zero_le _
  · obtain ⟨M, hM⟩ : ∃ M, 2 ^ m = M + 1 := ⟨2 ^ m - 1, by have := Nat.two_pow_pos m; omega⟩
    rw [hM, List.range_succ_eq_map, rsum_cons, rsum_map, rsum_congr (g := fun _ => 0) fun x _ => ?_, rsum_zero, lanes, if_pos rfl, Rat.add_zero]
    · show _ ≤ (2 : Rat) ^ L.s * g 0
      rw [Rat.natCast_pow]; exact Rat.le_refl
    · rw [lanes, if_neg x.succ_ne_zero]; exact Rat.zero_mul _
end
end LerProof.Syndromes
