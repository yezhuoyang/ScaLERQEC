import LogicalQ.library.Surface
/-!
# The checks of a large surface code as numbers

`sheet.code = Surface.code d` compares every qubit of every check, and that is d⁴ comparisons.  Here a check is one number, the bits of its rows and columns, and so the kernel compares
d² numbers.
-/
namespace LogicalQ.Surface
variable {a b d : ℕ}

/-- The bits number `r − 1` and number `r` below `m` -/
def twoBits (m r : ℕ) : ℕ := Nat.lor (if Nat.blt r m then Nat.shiftLeft 1 r else 0) (if Nat.ble 1 r && Nat.ble r m then Nat.shiftLeft 1 (Nat.sub r 1) else 0)
/-- These bits in the rows `r − 1` and `r` of `a` rows, where a row has `b` bits -/
def twoRows (a b r v : ℕ) : ℕ := Nat.lor (if Nat.blt r a then Nat.shiftLeft v (Nat.mul b r) else 0) (if Nat.ble 1 r && Nat.ble r a then Nat.shiftLeft v (Nat.mul b (Nat.sub r 1)) else 0)
/-- The same bits in every row -/
def everyRow (b v : ℕ) : ℕ → ℕ
  | 0 => 0
  | a + 1 => Nat.lor (Nat.shiftLeft (everyRow b v a) b) v

theorem twoBits_bit (m r i : ℕ) : (twoBits m r).testBit i = decide (i < m ∧ (i = r ∨ i + 1 = r)) := by
  have one (k : ℕ) : (Nat.shiftLeft 1 k).testBit i = decide (i = k) := by
    show (1 <<< k).testBit i = _
    rw [Nat.one_shiftLeft, Nat.testBit_two_pow]; simp [eq_comm]
  rw [twoBits, show ∀ x y, Nat.lor x y = x ||| y from fun _ _ => rfl]
  rw [Nat.testBit_or, apply_ite (Nat.testBit · i), apply_ite (Nat.testBit · i), one, one, Bool.eq_iff_iff]
  simp only [Nat.zero_testBit, Bool.or_eq_true, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, decide_eq_true_eq]
  show (if r < m then decide (i = r) else false) = true ∨ (if 1 ≤ r ∧ r ≤ m then decide (i = r - 1) else false) = true ↔ _
  split_ifs <;> simp <;> omega

theorem row_bit {v b : ℕ} (small : v < 2 ^ b) (k i : ℕ) : (Nat.shiftLeft v (Nat.mul b k)).testBit i = (decide (i / b = k) && v.testBit (i % b)) := by
  show (v <<< (b * k)).testBit i = _
  rw [Nat.testBit_shiftLeft]
  rcases Nat.eq_zero_or_pos b with rfl | b₀
  · obtain rfl : v = 0 := by simpa using small
    simp
  by_cases h : i / b = k
  · subst h
    have := Nat.div_add_mod i b
    rw [show i - b * (i / b) = i % b by omega]
    simp [Nat.mul_div_le i b]
  · simp only [h, decide_false, Bool.false_and, Bool.and_eq_false_iff, decide_eq_false_iff_not, not_le]
    by_cases l : i < b * k
    · exact .inl l
    · refine .inr (Nat.testBit_lt_two_pow (small.trans_le (Nat.pow_le_pow_right (by decide) ?_)))
      have : k + 1 ≤ i / b := by
        have : k ≤ i / b := (Nat.le_div_iff_mul_le b₀).2 (by rw [mul_comm]; omega)
        omega
      have := (Nat.le_div_iff_mul_le b₀).1 this
      have : (k + 1) * b = b * k + b := by ring
      omega

theorem twoRows_bit {v b : ℕ} (small : v < 2 ^ b) (a r i : ℕ) : (twoRows a b r v).testBit i = (decide (i / b < a ∧ (i / b = r ∨ i / b + 1 = r)) && v.testBit (i % b)) := by
  rw [twoRows, show ∀ x y, Nat.lor x y = x ||| y from fun _ _ => rfl]
  rw [Nat.testBit_or, apply_ite (Nat.testBit · i), apply_ite (Nat.testBit · i), row_bit small, row_bit small, Bool.eq_iff_iff]
  simp only [Nat.zero_testBit, Bool.or_eq_true, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, decide_eq_true_eq]
  show (if r < a then decide (i / b = r) && v.testBit (i % b) else false) = true ∨ (if 1 ≤ r ∧ r ≤ a then decide (i / b = r - 1) && v.testBit (i % b) else false) = true ↔ _
  generalize i / b = j
  cases v.testBit (i % b) <;> split_ifs <;> simp <;> omega

theorem everyRow_bit {v b : ℕ} (small : v < 2 ^ b) : ∀ a i : ℕ, (everyRow b v a).testBit i = (decide (i / b < a) && v.testBit (i % b))
  | 0, i => by simp [everyRow]
  | a + 1, i => by
    show ((everyRow b v a <<< b) ||| v).testBit i = _
    rw [Nat.testBit_or, Nat.testBit_shiftLeft, everyRow_bit small a]
    rcases Nat.eq_zero_or_pos b with rfl | b₀
    · obtain rfl : v = 0 := by simpa using small
      simp
    by_cases h : i < b
    · simp [Nat.not_le.2 h, Nat.div_eq_of_lt h, Nat.mod_eq_of_lt h]
    · have h := Nat.not_lt.1 h
      have e : i / b = (i - b) / b + 1 := by rw [← Nat.add_div_right _ b₀, Nat.sub_add_cancel h]
      rw [Nat.testBit_lt_two_pow (small.trans_le (Nat.pow_le_pow_right (by decide) h)), Bool.or_false, ← Nat.mod_eq_sub_mod h, e]
      simp [h]

theorem twoBits_small (m r : ℕ) : twoBits m r < 2 ^ m := Nat.lt_pow_two_of_testBit _ fun i hi => by rw [twoBits_bit]; simp; omega

/-- The check at the corner `p` -/
def tileWord (a b n : ℕ) (p : ℕ × ℕ) : Word n :=
  let v := BitVec.ofNat n (twoRows a b p.1 (twoBits b p.2))
  if Nat.beq (Nat.mod (Nat.add p.1 p.2) 2) 1 then ⟨0, v, 0⟩ else ⟨0, 0, v⟩
/-- X̄ is the first row, and Z̄ is the first column. -/
def words (a b : ℕ) : Sheet (a * b) 1 where
  S := (places a b).map (tileWord a b (a * b))
  X := [⟨0, BitVec.ofNat _ (Nat.sub (Nat.pow 2 b) 1), 0⟩]
  Z := [⟨0, 0, BitVec.ofNat _ (everyRow b 1 a)⟩]

theorem bits_ofNat {n v : ℕ} (q : Fin n) : bits (BitVec.ofNat n v) q = if v.testBit q then 1 else 0 := by
  rw [bits, BitVec.toNat_ofNat, Nat.testBit_mod_two_pow]; simp [q.2]

theorem tile_word (a b : ℕ) (p : ℕ × ℕ) : (tileWord a b (a * b) p).pauli = tile a b p := by
  have both : bits (BitVec.ofNat (a * b) (twoRows a b p.1 (twoBits b p.2))) = grid a b (two p.1) (two p.2) := by
    funext q
    have b₀ : 0 < b := Nat.pos_of_ne_zero fun h => by have := q.2; simp [h] at this
    have i₀ : q.val / b < a := Nat.div_lt_of_lt_mul (lt_of_lt_of_eq q.2 (Nat.mul_comm a b))
    have j₀ : q.val % b < b := Nat.mod_lt _ b₀
    rw [bits_ofNat, twoRows_bit (twoBits_small _ _), twoBits_bit, grid, two, two]
    simp only [i₀, j₀, true_and, Bool.and_eq_true, decide_eq_true_eq]
    split_ifs <;> simp_all
  have none : bits (0 : BitVec (a * b)) = 0 := by funext q; simp [bits]
  unfold tileWord tile
  by_cases h : (p.1 + p.2) % 2 = 1
  · rw [if_pos h, if_pos (by simpa using h)]; simp only [Word.pauli, both, none]
  · rw [if_neg h, if_neg (show ¬Nat.beq (Nat.mod (Nat.add p.1 p.2) 2) 1 = true from fun e => h (Nat.eq_of_beq_eq_true e))]; simp only [Word.pauli, both, none]

theorem words_code (a b : ℕ) : (words a b).code = rectangle a b := by
  have none : bits (0 : BitVec (a * b)) = 0 := by funext q; simp [bits]
  have first : bits (BitVec.ofNat (a * b) (Nat.sub (Nat.pow 2 b) 1)) = grid a b (one 0) 1 := by
    funext q
    have b₀ : 0 < b := Nat.pos_of_ne_zero fun h => by have := q.2; simp [h] at this
    rw [bits_ofNat]
    show (if (2 ^ b - 1).testBit q then _ else _) = _
    rw [Nat.testBit_two_pow_sub_one, grid, one]
    simp [Nat.div_eq_zero_iff, b₀.ne']
  have column : bits (BitVec.ofNat (a * b) (everyRow b 1 a)) = grid a b 1 (one 0) := by
    funext q
    have b₀ : 0 < b := Nat.pos_of_ne_zero fun h => by have := q.2; simp [h] at this
    have i₀ : q.val / b < a := Nat.div_lt_of_lt_mul (lt_of_lt_of_eq q.2 (Nat.mul_comm a b))
    rw [bits_ofNat, everyRow_bit (Nat.one_lt_two_pow b₀.ne'), grid, one]
    simp [i₀, Nat.testBit_one_eq_true_iff_self_eq_zero]
  unfold Sheet.code rectangle Code.list words
  congr 1
  · funext i
    show (((places a b).map (tileWord a b (a * b))).getD i ⟨0, 0, 0⟩).pauli = ((places a b).map (tile a b)).getD i .one
    rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_map]
    cases (places a b)[(i : ℕ)]? with
    | none => simp only [Option.map_none, Option.getD_none, Word.pauli, none]; rfl
    | some p => exact tile_word a b p
  · funext j
    obtain rfl : j = 0 := Subsingleton.elim _ _
    show (⟨0, bits (BitVec.ofNat (a * b) (Nat.sub (Nat.pow 2 b) 1)), bits 0⟩ : Pauli (a * b)) = _
    rw [first, none]
  · funext j
    obtain rfl : j = 0 := Subsingleton.elim _ _
    show (⟨0, bits 0, bits (BitVec.ofNat (a * b) (everyRow b 1 a))⟩ : Pauli (a * b)) = _
    rw [column, none]

/-- **A sheet with these numbers is the surface code.** -/
theorem code_of_words {c : Sheet (d * d) 1} (h : decide (c = words d d) = true) : c.code = code d := by
  rw [of_decide_eq_true h]; exact words_code d d

example : (words 3 3).S.length = 8 := by decide +kernel
end LogicalQ.Surface
