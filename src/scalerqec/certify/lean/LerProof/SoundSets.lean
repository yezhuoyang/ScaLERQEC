import LerProof.Backward
import LerProof.Track
/-!
# Soundness of the backward pass: sets

The pass keeps the sets of all qubits in one number and counts the detectors from a moving first one.  Here the sets are
read off in their plain form.  Adding a set to a lane adds it in this form as well, and a move of the first detector
changes nothing.
-/
namespace LerProof
open DecoderProof

/-- A test in the form of a bare recursor. -/
theorem test_iff {c a : Bool} : (if! c then a else false : Bool) = true ↔ c = true ∧ a = true := by cases c <;> simp

/-- A choice in the form of a bare recursor. -/
theorem choose_eq {α : Type} (c : Bool) (a b : α) : (if! c then a else b : α) = if c then a else b := by cases c <;> rfl

namespace Backward
variable {P : Backward}

/-- What the pass presumes about its masks.  A lane has room for a set, and the numbers `low`, `ones` and `window` are
what their names say. -/
structure Masks (P : Backward) : Prop where
  low : P.low + 1 = 2 ^ P.K
  room : 66 ≤ P.K
  ones : P.ones = fill P.K 1 P.q
  window : P.window + 1 = 2 ^ (33 * P.span)

/-- Masking the low bits. -/
theorem land_mask {x mask n : Nat} (h : mask + 1 = 2 ^ n) : Nat.land x mask = x % 2 ^ n := by
  rw [← Nat.and_two_pow_sub_one_eq_mod, ← h]; rfl

/-- The set of a qubit is a lane. -/
theorem part_eq (hP : P.Masks) (x q : Nat) : P.part x q = lane P.K x q := land_mask hP.low

/-! ## The plain form -/

/-- Bits of the plain form. -/
theorem testBit_wide (b v i : Nat) : (wide b v).testBit i =
    ((decide (i < 2) && v.testBit (64 + i)) ^^ (decide (b + 2 ≤ i) && v.testBit (66 + (i - (b + 2))))) := by
  show ((v >>> 64 &&& 2 ^ 2 - 1) ^^^ (v >>> 66) <<< (b + 2)).testBit i = _
  simp only [Nat.testBit_xor, Nat.testBit_and, Nat.testBit_shiftRight, Nat.testBit_shiftLeft, Nat.testBit_two_pow_sub_one,
    Bool.and_comm, ge_iff_le]

/-- The plain form of an XOR. -/
theorem wide_xor (b u v : Nat) : wide b (u ^^^ v) = wide b u ^^^ wide b v := by
  show ((u ^^^ v) >>> 64 &&& 3) ^^^ ((u ^^^ v) >>> 66) <<< (b + 2) = _
  simp only [Nat.shiftRight_xor_distrib, Nat.and_xor_distrib_right, Nat.shiftLeft_xor_distrib]
  show _ = ((u >>> 64 &&& 3) ^^^ (u >>> 66) <<< (b + 2)) ^^^ ((v >>> 64 &&& 3) ^^^ (v >>> 66) <<< (b + 2))
  ac_rfl

/-- The plain form of the empty set. -/
theorem wide_zero (b : Nat) : wide b 0 = 0 := by
  apply Nat.eq_of_testBit_eq; intro i; simp [testBit_wide]

/-- The plain sets of all qubits. -/
def sets (P : Backward) (b x q : Nat) : Nat := wide b (P.part x q)

/-- All sets are empty at the end of the circuit. -/
theorem sets_zero (hP : P.Masks) (b : Nat) : P.sets b 0 = fun _ => 0 := by
  funext q; rw [sets, part_eq hP]; simp [lane, wide_zero]

/-- Numbers that fit into a lane. -/
theorem Masks.le_low (hP : P.Masks) {v : Nat} : v ≤ P.low ↔ v < 2 ^ P.K := by rw [← hP.low]; exact Nat.lt_succ_iff.symm

/-- The set of a qubit fits into its lane. -/
theorem part_lt (hP : P.Masks) (x q : Nat) : P.part x q < 2 ^ P.K := hP.le_low.1 Nat.and_le_right

/-- Add a set to that of a qubit. -/
theorem sets_mix (hP : P.Masks) {v : Nat} (h : v < 2 ^ P.K) (b x q : Nat) :
    P.sets b (P.mix x q v) = fun j => if j = q then P.sets b x q ^^^ wide b v else P.sets b x j := by
  funext j
  rw [sets, part_eq hP, show P.mix x q v = x ^^^ v <<< (P.K * q) from rfl, Sweep.lane_xor, lane_single h, ← part_eq hP]
  split
  · subst j; exact wide_xor ..
  · rw [Nat.xor_zero]; rfl

/-! ## A move of the first detector -/

/-- A multiple of the number with a one in each lane. -/
private theorem fill_mul (k c n : Nat) : fill k 1 n * c = fill k c n := by
  induction n with
  | zero => simp [fill]
  | succ n ih => rw [fill, fill, ← ih, Nat.shiftLeft_eq, Nat.shiftLeft_eq, Nat.add_mul, Nat.one_mul, Nat.mul_right_comm]

/-- The lowest 66 bits stay where they are, and the other ones move up by `s`.  This compensates for `s` more detectors
in front. -/
private theorem wide_moved (b s v : Nat) : wide b (v % 2 ^ 66 ^^^ (v ^^^ v % 2 ^ 66) <<< s) = wide (b + s) v := by
  have high (j : Nat) : (v ^^^ v % 2 ^ 66).testBit j = (decide (66 ≤ j) && v.testBit j) := by
    rw [Nat.testBit_xor, Nat.testBit_mod_two_pow]; by_cases h : j < 66 <;> simp [h, Nat.not_le.2, Nat.le_of_not_lt]
  apply Nat.eq_of_testBit_eq; intro i
  simp only [testBit_wide, Nat.testBit_xor, Nat.testBit_shiftLeft, Nat.testBit_mod_two_pow, high]
  by_cases low : i < 2
  · simp [low, show ¬ b + 2 ≤ i by omega, show ¬ b + s + 2 ≤ i by omega, show 64 + i < 66 by omega,
      show ¬ 66 ≤ 64 + i - s by omega]
  obtain ⟨j, hj⟩ : ∃ j, j = i - (b + 2) := ⟨_, rfl⟩
  have none : ¬ 66 + j < 66 := by omega
  by_cases h : b + 2 ≤ i <;> by_cases h' : s ≤ j
  · simp [low, ← hj, none, h, show b + s + 2 ≤ i by omega, show s ≤ 66 + j by omega,
      show 66 + j - s = 66 + (i - (b + s + 2)) by omega]
  · simp [low, ← hj, none, h, show ¬ b + s + 2 ≤ i by omega, show ¬ 66 ≤ 66 + j - s by omega]
  all_goals simp [low, h, show ¬ b + s + 2 ≤ i by omega]

/-- What `moveOk` says: the sets are the same as before. -/
theorem move_sound (hP : P.Masks) {s X X' b b' : Nat} (h : P.moveOk s X X' = true) (hb : b' + s = b) :
    P.sets b' X' = P.sets b X := by
  rw [moveOk, choose_eq] at h
  split at h
  · rename_i hs
    rw [Nat.beq_eq] at hs h
    subst hs h hb; rfl
  · simp only [test_iff, Nat.beq_eq, Nat.ble_eq, Nat.blt_eq] at h
    obtain ⟨hs, hX, clear, rfl⟩ := h
    have top : X &&& fill P.K (2 ^ P.K - 2 ^ (P.K - s)) P.q = 0 := by
      have : (2 ^ s - 1) <<< (P.K - s) = 2 ^ P.K - 2 ^ (P.K - s) := by
        rw [Nat.shiftLeft_eq, Nat.sub_mul, ← Nat.pow_add, Nat.one_mul, show s + (P.K - s) = P.K by omega]
      rw [← this, ← fill_mul, ← hP.ones]; exact clear
    have small := lane_lt_of_mask (Nat.sub_le P.K s) hX top
    have full : 2 ^ 66 ≤ 2 ^ P.K := Nat.pow_le_pow_right Nat.two_pos hP.room
    have fixed (q : Nat) : lane P.K (P.fixed X) q = lane P.K X q % 2 ^ 66 := by
      show lane P.K (X &&& P.ones * (2 ^ 66 - 1)) q = _
      rw [hP.ones, fill_mul, lane_and, lane_fill (by omega)]
      split
      · exact Nat.and_two_pow_sub_one_eq_mod _ _
      · rw [lane_eq_zero hX (by omega)]; rfl
    have rest (q : Nat) : lane P.K (X ^^^ P.fixed X) q < 2 ^ (P.K - s) := by
      rw [Sweep.lane_xor, fixed]
      exact Nat.xor_lt_two_pow (small q) (Nat.lt_of_le_of_lt (Nat.mod_le _ _) (small q))
    have room (q : Nat) : 2 ^ s * lane P.K (X ^^^ P.fixed X) q < 2 ^ P.K := by
      have := Nat.mul_lt_mul_of_pos_left (rest q) (Nat.two_pow_pos s)
      rwa [← Nat.pow_add, show s + (P.K - s) = P.K by omega] at this
    funext q
    rw [sets, sets, part_eq hP, part_eq hP, ← hb, ← wide_moved]
    show wide b' (lane P.K (P.fixed X ^^^ (X ^^^ P.fixed X) <<< s) q) = _
    rw [Sweep.lane_xor, Nat.shiftLeft_eq, Nat.mul_comm _ (2 ^ s), lane_mul room, Sweep.lane_xor, fixed, Nat.shiftLeft_eq,
      Nat.mul_comm _ (2 ^ s)]

end Backward
end LerProof
