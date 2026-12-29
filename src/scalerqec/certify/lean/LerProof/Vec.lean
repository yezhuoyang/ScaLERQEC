import LerProof.Lanes
/-!
# Tables over all syndromes

A function on the numbers below `2^n` is stored as one number with `2^n` lanes.  Exchanging all lanes whose numbers
differ by a fixed mask, adding up all lanes and selecting lanes by a bit table each take a few operations on that
number, so the kernel can handle every syndrome of a small model at once.
-/
namespace LerProof

/-- `fill k c (2^n)`, computed by doubling. -/
def rep (k c : Nat) : Nat → Nat
  | 0 => c
  | n + 1 => let x := rep k c n; Nat.add x (Nat.shiftLeft x (Nat.mul k (Nat.pow 2 n)))

/-- A fill is a shorter one followed by another one. -/
private theorem fill_add (k c a b : Nat) : fill k c (a + b) = fill k c a + fill k c b <<< (k * a) := by
  induction a with
  | zero => simp [fill]
  | succ a ih =>
    rw [Nat.succ_add, fill, fill, ih, Nat.mul_succ, Nat.shiftLeft_add]
    simp only [Nat.shiftLeft_eq]
    rw [Nat.add_mul, Nat.add_right_comm]

theorem rep_eq (k c n : Nat) : rep k c n = fill k c (2 ^ n) := by
  induction n with
  | zero => simp [rep, fill]
  | succ n ih => rw [Nat.two_pow_succ, fill_add, ← ih]; rfl

namespace Vec

/-- All bits set in the lanes whose number has bit `b` clear, among `2^n` lanes. -/
def evens (k n b : Nat) : Nat :=
  rep (Nat.mul k (Nat.pow 2 (Nat.succ b))) (Nat.sub (Nat.shiftLeft 1 (Nat.mul k (Nat.pow 2 b))) 1) (Nat.sub n (Nat.succ b))

/-- A lane inside a lane that is `m` times as wide. -/
theorem lane_lane {m r : Nat} (k y q : Nat) (hr : r < m) :
    lane k (lane (k * m) y q) r = lane k y (m * q + r) := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [testBit_lane, testBit_lane, testBit_lane, Nat.mul_add, Nat.mul_assoc, Nat.add_assoc]
  by_cases hi : i < k
  · have := Nat.mul_le_mul_left k (Nat.succ_le_of_lt hr)
    rw [Nat.mul_succ] at this
    simp [show k * r + i < k * m by omega]
  · simp [hi]

/-- Bit `b` is clear if the remainder modulo `2^(b+1)` is in the lower half. -/
private theorem mod_lt_iff (x b : Nat) : x % 2 ^ (b + 1) < 2 ^ b ↔ x.testBit b = false := by
  have := Nat.mod_lt x (Nat.two_pow_pos b)
  rw [Nat.pow_succ, Nat.mod_mul, Nat.testBit_eq_decide_div_mod_eq]
  rcases Nat.mod_two_eq_zero_or_one (x / 2 ^ b) with h | h <;> simp [h, this]

theorem lane_evens {k n b : Nat} (hk : 0 < k) (hb : b < n) (x : Nat) :
    lane k (evens k n b) x = if x < 2 ^ n ∧ x.testBit b = false then 2 ^ k - 1 else 0 := by
  have e : evens k n b = fill (k * 2 ^ (b + 1)) (2 ^ (k * 2 ^ b) - 1) (2 ^ (n - (b + 1))) :=
    (rep_eq ..).trans (by show fill _ (1 <<< (k * 2 ^ b) - 1) _ = _; rw [Nat.one_shiftLeft]; rfl)
  have lt : 2 ^ (k * 2 ^ b) - 1 < 2 ^ (k * 2 ^ (b + 1)) :=
    Nat.lt_of_lt_of_le (Nat.sub_lt (Nat.two_pow_pos _) Nat.one_pos)
      (Nat.pow_le_pow_right Nat.two_pos (Nat.mul_le_mul_left k (Nat.pow_le_pow_right Nat.two_pos b.le_succ)))
  have hq : x / 2 ^ (b + 1) < 2 ^ (n - (b + 1)) ↔ x < 2 ^ n := by
    rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos _), ← Nat.pow_add, Nat.sub_add_cancel hb]
  have wide := lane_lane k (evens k n b) (x / 2 ^ (b + 1)) (Nat.mod_lt x (Nat.two_pow_pos (b + 1)))
  rw [Nat.div_add_mod] at wide
  rw [← wide, e, lane_fill lt]
  simp only [hq, ← mod_lt_iff]
  by_cases hx : x < 2 ^ n
  · simp only [hx, if_true, true_and]
    rw [eq_fill hk (Nat.mul_comm (2 ^ (k * 2 ^ b) - 1) _), lane_fill (Nat.sub_lt (Nat.two_pow_pos k) Nat.one_pos)]
  · simp [hx, lane]

/-- Exchange each lane with the one whose number differs in bit `b`. -/
def flip (k n b P : Nat) : Nat :=
  let M := evens k n b
  let d := Nat.mul k (Nat.pow 2 b)
  Nat.lor (Nat.shiftLeft (Nat.land P M) d) (Nat.land (Nat.shiftRight P d) M)

/-- Masking with `evens` clears the lanes whose number has bit `b` set and keeps the others. -/
private theorem lane_and_evens {k n b P : Nat} (hk : 0 < k) (hb : b < n) (hP : P < 2 ^ (k * 2 ^ n)) (x : Nat) :
    lane k (P &&& evens k n b) x = if x.testBit b then 0 else lane k P x := by
  rw [lane_and, lane_evens hk hb]
  by_cases hx : x < 2 ^ n
  · cases x.testBit b
    · simpa [hx] using Nat.and_two_pow_sub_one_of_lt_two_pow (lane_lt k P x)
    · simp
  · simp [lane_eq_zero hP (Nat.le_of_not_lt hx)]

/-- Flipping a clear bit adds it. -/
private theorem xor_clear {x b : Nat} (h : x.testBit b = false) : x ^^^ 2 ^ b = x + 2 ^ b := by
  induction b generalizing x with
  | zero =>
    have even := Nat.mod_two_eq_zero_iff_testBit_zero.2 h
    have last := Nat.xor_mod_two_eq_one (a := x) (b := 1)
    have rest := Nat.xor_div_two (a := x) (b := 1)
    rw [show 1 / 2 = 0 from rfl, Nat.xor_zero] at rest
    rw [Nat.pow_zero]; omega
  | succ b ih =>
    have last := Nat.xor_mod_two_eq_one (a := x) (b := 2 ^ b * 2)
    have rest := Nat.xor_div_two (a := x) (b := 2 ^ b * 2)
    rw [Nat.mul_div_cancel _ Nat.two_pos, ih (by rwa [← Nat.testBit_succ])] at rest
    rw [Nat.pow_succ]; omega

/-- Flipping the same bits twice changes nothing. -/
private theorem xor_twice (x d : Nat) : x ^^^ d ^^^ d = x := by rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

/-- Flipping a set bit clears it, so it takes the bit away. -/
private theorem xor_set {x b : Nat} (h : x.testBit b = true) :
    (x ^^^ 2 ^ b).testBit b = false ∧ (x ^^^ 2 ^ b) + 2 ^ b = x := by
  have off : (x ^^^ 2 ^ b).testBit b = false := by rw [Nat.testBit_xor, h, Nat.testBit_two_pow_self]; rfl
  exact ⟨off, by rw [← xor_clear off, xor_twice]⟩

/-- A number is small if its lanes from `n` on are zero. -/
theorem lt_of_lanes {k n x : Nat} (hk : 0 < k) (h : ∀ j ≥ n, lane k x j = 0) : x < 2 ^ (k * n) := by
  have : x % 2 ^ (k * n) = x := lane_ext hk fun j => by
    rw [lane_mod]; split
    · rfl
    · exact (h j (by omega)).symm
  rw [← this]; exact Nat.mod_lt _ (Nat.two_pow_pos _)

theorem lane_flip {k n b P : Nat} (hk : 0 < k) (hb : b < n) (hP : P < 2 ^ (k * 2 ^ n)) :
    flip k n b P < 2 ^ (k * 2 ^ n) ∧ ∀ x < 2 ^ n, lane k (flip k n b P) x = lane k P (x ^^^ 2 ^ b) := by
  have lanes (x : Nat) : lane k (flip k n b P) x = lane k P (x ^^^ 2 ^ b) := by
    show lane k ((P &&& evens k n b) <<< (k * 2 ^ b) ||| P >>> (k * 2 ^ b) &&& evens k n b) x = _
    rw [lane_or, lane_shiftLeft, lane_and_evens hk hb hP,
      lane_and_evens hk hb (Nat.lt_of_le_of_lt (Nat.shiftRight_le _ _) hP), lane_shiftRight]
    cases h : x.testBit b with
    | false =>
      rw [xor_clear h]
      by_cases hx : x < 2 ^ b
      · simp [hx]
      · rw [← Nat.add_sub_cancel' (Nat.le_of_not_lt hx), Nat.testBit_two_pow_add_eq, Bool.not_eq_false'] at h
        simp [hx, h]
    | true =>
      obtain ⟨off, sum⟩ := xor_set h
      rw [if_neg (by omega), show x - 2 ^ b = x ^^^ 2 ^ b by omega, off]
      simp
  refine ⟨lt_of_lanes hk fun x hx => ?_, fun x _ => lanes x⟩
  rw [lanes, lane_eq_zero hP]
  refine Nat.le_of_not_lt fun h => ?_
  have := Nat.xor_lt_two_pow h (Nat.pow_lt_pow_right (by decide) hb)
  rw [xor_twice] at this
  omega

/-- Exchange lanes along several bits. -/
def perm (k n : Nat) : List Nat → Nat → Nat
  | [], P => P
  | b :: bs, P => perm k n bs (flip k n b P)

/-- The mask with the listed bits. -/
def mask : List Nat → Nat
  | [] => 0
  | b :: bs => Nat.xor (Nat.pow 2 b) (mask bs)

/-- A mask of bits below `n` is the number of a lane. -/
theorem mask_lt_two_pow {n : Nat} {bs : List Nat} (hb : ∀ b ∈ bs, b < n) : mask bs < 2 ^ n := by
  induction bs with
  | nil => exact Nat.two_pow_pos n
  | cons b bs ih =>
    rw [List.forall_mem_cons] at hb
    exact Nat.xor_lt_two_pow (Nat.pow_lt_pow_right (by decide) hb.1) (ih hb.2)

theorem lane_perm {k n P : Nat} {bs : List Nat} (hk : 0 < k) (hb : ∀ b ∈ bs, b < n) (hP : P < 2 ^ (k * 2 ^ n)) :
    perm k n bs P < 2 ^ (k * 2 ^ n) ∧ ∀ x < 2 ^ n, lane k (perm k n bs P) x = lane k P (x ^^^ mask bs) := by
  induction bs generalizing P with
  | nil => exact ⟨hP, fun x _ => by rw [perm, mask, Nat.xor_zero]⟩
  | cons b bs ih =>
    rw [List.forall_mem_cons] at hb
    obtain ⟨lt, one⟩ := lane_flip hk hb.1 hP
    obtain ⟨lt', rest⟩ := ih hb.2 lt
    refine ⟨lt', fun x hx => ?_⟩
    show lane k (perm k n bs (flip k n b P)) x = lane k P (x ^^^ (2 ^ b ^^^ mask bs))
    rw [rest x hx, one _ (Nat.xor_lt_two_pow hx (mask_lt_two_pow hb.2)), Nat.xor_assoc, Nat.xor_comm (mask bs)]

end Vec
end LerProof
