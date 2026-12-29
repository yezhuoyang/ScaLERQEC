/-!
# Many small numbers in one big number

The Lean kernel evaluates arithmetic on large natural numbers with GMP.  A row of a table is stored as one number whose
base-`2^k` digits are the entries (*lanes*), so one kernel step adds, scales, shifts or compares a whole row.
-/
namespace LerProof

/-- Lane `j` of `x`: digit `j` in base `2^k`. -/
def lane (k x j : Nat) : Nat := x >>> (k * j) % 2 ^ k

theorem lane_lt (k x j : Nat) : lane k x j < 2 ^ k := Nat.mod_lt _ (Nat.two_pow_pos k)

theorem lane_zero (k x : Nat) : lane k x 0 = x % 2 ^ k := by simp [lane]

theorem lane_succ (k x j : Nat) : lane k x (j + 1) = lane k (x / 2 ^ k) j := by
  rw [lane, lane, Nat.mul_succ, Nat.add_comm, Nat.shiftRight_add, Nat.shiftRight_eq_div_pow x k]

theorem testBit_lane (k x j i : Nat) : (lane k x j).testBit i = (decide (i < k) && x.testBit (k * j + i)) := by
  simp [lane]

theorem lane_add {k x y : Nat} (h : ∀ j, lane k x j + lane k y j < 2 ^ k) (j : Nat) :
    lane k (x + y) j = lane k x j + lane k y j := by
  have h₀ := h 0
  rw [lane_zero, lane_zero] at h₀
  cases j with
  | zero => rw [lane_zero, lane_zero, lane_zero, Nat.add_mod, Nat.mod_eq_of_lt h₀]
  | succ j =>
    rw [lane_succ, lane_succ, lane_succ, Nat.add_div (Nat.two_pow_pos k), if_neg (Nat.not_le.2 h₀), Nat.add_zero]
    exact lane_add (fun i => by simpa only [lane_succ] using h (i + 1)) j

theorem lane_mul {k c x : Nat} (h : ∀ j, c * lane k x j < 2 ^ k) (j : Nat) : lane k (c * x) j = c * lane k x j := by
  induction c generalizing j with
  | zero => simp [lane]
  | succ c ih =>
    simp only [Nat.succ_mul] at h ⊢
    have ih := ih fun j => Nat.lt_of_le_of_lt (Nat.le_add_right _ _) (h j)
    rw [lane_add fun i => by rw [ih]; exact h i, ih]

/-- A number is at most another one if each of its lanes is. -/
theorem le_of_lane_le {k x y : Nat} (hk : 0 < k) (h : ∀ j, lane k x j ≤ lane k y j) : x ≤ y := by
  induction x using Nat.strongRecOn generalizing y with
  | ind x ih =>
    rcases Nat.eq_zero_or_pos x with rfl | hx
    · exact Nat.zero_le y
    have h₀ := h 0
    rw [lane_zero, lane_zero] at h₀
    have := Nat.mul_le_mul_left (2 ^ k) <| ih (x / 2 ^ k) (Nat.div_lt_self hx (Nat.one_lt_two_pow (by omega)))
      (y := y / 2 ^ k) fun j => by simpa only [lane_succ] using h (j + 1)
    have := Nat.div_add_mod x (2 ^ k)
    have := Nat.div_add_mod y (2 ^ k)
    omega

/-- Numbers with the same lanes are equal. -/
theorem lane_ext {k x y : Nat} (hk : 0 < k) (h : ∀ j, lane k x j = lane k y j) : x = y :=
  Nat.le_antisymm (le_of_lane_le hk fun j => Nat.le_of_eq (h j)) (le_of_lane_le hk fun j => Nat.le_of_eq (h j).symm)

theorem lane_sub {k x y : Nat} (h : ∀ j, lane k y j ≤ lane k x j) (j : Nat) :
    lane k (x - y) j = lane k x j - lane k y j := by
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · simp [lane, Nat.mod_one]
  have h₀ := h 0
  rw [lane_zero, lane_zero] at h₀
  have e : x - y = 2 ^ k * (x / 2 ^ k - y / 2 ^ k) + (x % 2 ^ k - y % 2 ^ k) := by
    have := Nat.mul_le_mul_left (2 ^ k) (Nat.div_le_div_right (c := 2 ^ k) (le_of_lane_le hk h))
    have := Nat.div_add_mod x (2 ^ k)
    have := Nat.div_add_mod y (2 ^ k)
    rw [Nat.mul_sub]; omega
  have lt : x % 2 ^ k - y % 2 ^ k < 2 ^ k := Nat.lt_of_le_of_lt (Nat.sub_le _ _) (Nat.mod_lt _ (Nat.two_pow_pos k))
  cases j with
  | zero => rw [lane_zero, lane_zero, lane_zero, e, Nat.mul_add_mod, Nat.mod_eq_of_lt lt]
  | succ j =>
    rw [lane_succ, lane_succ, lane_succ, e, Nat.mul_add_div (Nat.two_pow_pos k), Nat.div_eq_of_lt lt, Nat.add_zero]
    exact lane_sub (fun i => by simpa only [lane_succ] using h (i + 1)) j

theorem lane_and (k x y j : Nat) : lane k (x &&& y) j = lane k x j &&& lane k y j := by
  simp only [lane, Nat.shiftRight_and_distrib, Nat.and_mod_two_pow]

theorem lane_or (k x y j : Nat) : lane k (x ||| y) j = lane k x j ||| lane k y j := by
  simp only [lane, Nat.shiftRight_or_distrib, Nat.or_mod_two_pow]

theorem lane_shiftLeft (k x i j : Nat) : lane k (x <<< (k * i)) j = if j < i then 0 else lane k x (j - i) := by
  split
  · rename_i h
    obtain ⟨d, rfl⟩ : ∃ d, i = j + (d + 1) := ⟨i - j - 1, by omega⟩
    rw [lane, Nat.mul_add, Nat.add_comm, Nat.shiftLeft_add, Nat.shiftLeft_shiftRight, Nat.shiftLeft_eq, Nat.mul_succ,
      Nat.pow_add, ← Nat.mul_assoc, Nat.mul_mod_left]
  · rename_i h
    obtain ⟨d, rfl⟩ : ∃ d, j = i + d := ⟨j - i, by omega⟩
    rw [lane, lane, Nat.mul_add, Nat.shiftRight_add, Nat.shiftLeft_shiftRight, Nat.add_sub_cancel_left]

theorem lane_shiftRight (k x i j : Nat) : lane k (x >>> (k * i)) j = lane k x (j + i) := by
  rw [lane, lane, ← Nat.shiftRight_add, Nat.mul_add, Nat.add_comm]

/-- A shift by part of a lane stays within the lanes if the bits it drops are clear. -/
theorem lane_shiftRight_part {k c x : Nat} (hc : c ≤ k) (h : ∀ j, lane k x j % 2 ^ c = 0) (j : Nat) :
    lane k (x >>> c) j = lane k x j >>> c := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_shiftRight, testBit_lane, testBit_lane, Nat.testBit_shiftRight, Nat.add_left_comm c]
  by_cases hi : i < k ∧ k ≤ c + i
  · have := congrArg (Nat.testBit · (c + i - k)) (h (j + 1))
    simp only [Nat.testBit_mod_two_pow, testBit_lane, Nat.zero_testBit, Nat.mul_succ] at this
    rw [show k * j + k + (c + i - k) = k * j + (c + i) by omega] at this
    simpa [hi, show c + i - k < c by omega, show c + i - k < k by omega, Nat.not_lt.2 hi.2] using this
  · simp [show i < k ↔ c + i < k by omega]

theorem lane_mod (k x n j : Nat) : lane k (x % 2 ^ (k * n)) j = if j < n then lane k x j else 0 := by
  apply Nat.eq_of_testBit_eq; intro i
  rw [testBit_lane, Nat.testBit_mod_two_pow]
  split
  · rename_i h
    have := Nat.mul_le_mul_left k (Nat.succ_le_of_lt h)
    grind [testBit_lane]
  · rename_i h
    have := Nat.mul_le_mul_left k (Nat.le_of_not_lt h)
    grind

theorem lane_eq_zero {k x n j : Nat} (h : x < 2 ^ (k * n)) (hj : n ≤ j) : lane k x j = 0 := by
  rw [← Nat.mod_eq_of_lt h, lane_mod, if_neg (Nat.not_lt.2 hj)]

/-- A number with one lane. -/
theorem lane_single {k c : Nat} (h : c < 2 ^ k) (i j : Nat) : lane k (c <<< (k * i)) j = if j = i then c else 0 := by
  rw [lane_shiftLeft]
  rcases Nat.lt_trichotomy j i with hj | rfl | hj
  · rw [if_pos hj, if_neg (Nat.ne_of_lt hj)]
  · rw [if_neg (Nat.lt_irrefl j), if_pos rfl, Nat.sub_self, lane_zero, Nat.mod_eq_of_lt h]
  · rw [if_neg (Nat.lt_asymm hj), if_neg (Nat.ne_of_gt hj), lane_eq_zero (n := 1) (by rwa [Nat.mul_one]) (by omega)]

/-- The number whose lanes `0 … n-1` are all `c`. -/
def fill (k c : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => fill k c n <<< k + c

theorem lane_fill {k c : Nat} (h : c < 2 ^ k) (n j : Nat) : lane k (fill k c n) j = if j < n then c else 0 := by
  induction n generalizing j with
  | zero => simp [fill, lane]
  | succ n ih =>
    rw [fill, Nat.shiftLeft_eq, Nat.mul_comm]
    cases j with
    | zero => rw [lane_zero, Nat.mul_add_mod, Nat.mod_eq_of_lt h, if_pos n.succ_pos]
    | succ j =>
      rw [lane_succ, Nat.mul_add_div (Nat.two_pow_pos k), Nat.div_eq_of_lt h, Nat.add_zero, ih]
      simp only [Nat.succ_lt_succ_iff]

theorem fill_mod {k c m n : Nat} (hk : 0 < k) (h : c < 2 ^ k) (hn : n ≤ m) : fill k c m % 2 ^ (k * n) = fill k c n :=
  lane_ext hk fun j => by
    rw [lane_mod, lane_fill h, lane_fill h]
    split
    · rw [if_pos (by omega)]
    · rfl

/-- The geometric sum recognises `fill` without building it. -/
theorem eq_fill {k c n x : Nat} (hk : 0 < k) (h : x * (2 ^ k - 1) = c * (2 ^ (k * n) - 1)) : x = fill k c n := by
  have sum : ∀ n, fill k c n * (2 ^ k - 1) = c * (2 ^ (k * n) - 1) := by
    intro n
    induction n with
    | zero => simp [fill]
    | succ n ih =>
      have := Nat.two_pow_pos k
      have := Nat.le_mul_of_pos_left (2 ^ k) (Nat.two_pow_pos (k * n))
      rw [fill, Nat.shiftLeft_eq, Nat.add_mul, Nat.mul_right_comm, ih, Nat.mul_assoc, ← Nat.mul_add, Nat.sub_mul,
        Nat.one_mul, Nat.mul_succ, Nat.pow_add]
      congr 1; omega
  exact Nat.eq_of_mul_eq_mul_right (Nat.sub_pos_of_lt (Nat.one_lt_two_pow (Nat.ne_of_gt hk))) (h.trans (sum n).symm)

/-- All lanes stay below `2^c` if a mask of the higher bits finds nothing. -/
theorem lane_lt_of_mask {k c n x : Nat} (hc : c ≤ k) (hx : x < 2 ^ (k * n))
    (h : x &&& fill k (2 ^ k - 2 ^ c) n = 0) (j : Nat) : lane k x j < 2 ^ c := by
  have pos := Nat.two_pow_pos c
  by_cases hj : j < n
  · have hm := lane_and k x (fill k (2 ^ k - 2 ^ c) n) j
    rw [h, lane_fill (Nat.sub_lt (Nat.two_pow_pos k) pos), if_pos hj] at hm
    apply Nat.lt_pow_two_of_testBit; intro i hi
    have bit : (2 ^ k - 2 ^ c).testBit i = decide (i < k) := by
      have := Nat.pow_le_pow_right Nat.zero_lt_two hc
      rw [← Nat.sub_add_cancel pos, Nat.testBit_two_pow_sub_succ (by omega)]
      simp [Nat.not_lt.2 hi]
    have := congrArg (Nat.testBit · i) hm
    grind [testBit_lane]
  · rw [lane_eq_zero hx (Nat.le_of_not_lt hj)]; exact pos

/-- `x ≤ y` in each of the lanes `0 … n-1`, given `H = fill k (2^(k-1)) n`.  Both numbers must keep the top bit of each
of these lanes clear; higher lanes are ignored. -/
def lanesLe (k n H x y : Nat) : Bool :=
  let x := x % 2 ^ (k * n)
  let y := y % 2 ^ (k * n)
  (x &&& H == 0) && ((y ||| H) - x) &&& H == H

/-- Masking with the top bit of a lane. -/
private theorem and_top {k v : Nat} (hk : 0 < k) (h : v < 2 ^ k) :
    v &&& 2 ^ (k - 1) = if 2 ^ (k - 1) ≤ v then 2 ^ (k - 1) else 0 := by
  have top : v.testBit (k - 1) = decide (2 ^ (k - 1) ≤ v) := by
    by_cases hv : 2 ^ (k - 1) ≤ v
    · simp [hv, Nat.testBit_of_two_pow_le_and_two_pow_add_one_gt hv (by rwa [Nat.sub_add_cancel hk])]
    · simp [hv, Nat.testBit_lt_two_pow (Nat.lt_of_not_le hv)]
  apply Nat.eq_of_testBit_eq; intro i
  rw [Nat.testBit_and, Nat.testBit_two_pow]
  by_cases hi : k - 1 = i
  · subst hi; rw [top]; split <;> simp [*]
  · split <;> simp [hi]

/-- A free bit is added. -/
private theorem or_top {a n : Nat} (h : a < 2 ^ n) : a ||| 2 ^ n = a + 2 ^ n := by
  have := Nat.two_pow_add_eq_or_of_lt h 1
  rw [Nat.mul_one] at this
  rw [Nat.or_comm, ← this, Nat.add_comm]

/-- With the top bits of `y` set, subtracting `x` borrows from no lane, and a top bit survives where `x ≤ y`. -/
private theorem lane_test {k n x : Nat} (hk : 0 < k) (hx : ∀ j, lane k x j < 2 ^ (k - 1))
    (hx' : ∀ j ≥ n, lane k x j = 0) (y j : Nat) :
    lane k (((y ||| fill k (2 ^ (k - 1)) n) - x) &&& fill k (2 ^ (k - 1)) n) j =
      if j < n ∧ lane k x j + 2 ^ (k - 1) ≤ lane k y j ||| 2 ^ (k - 1) then 2 ^ (k - 1) else 0 := by
  have hH := lane_fill (Nat.two_pow_pred_lt_two_pow hk) n
  have le : ∀ i, lane k x i ≤ lane k (y ||| fill k (2 ^ (k - 1)) n) i := by
    intro i; rw [lane_or, hH]
    split
    · exact Nat.le_trans (Nat.le_of_lt (hx i)) Nat.right_le_or
    · rw [hx' i (by omega)]; exact Nat.zero_le _
  rw [lane_and, lane_sub le, lane_or, hH]
  by_cases hj : j < n
  · have := Nat.or_lt_two_pow (lane_lt k y j) (Nat.two_pow_pred_lt_two_pow hk)
    have := Nat.two_pow_pos (k - 1)
    simp only [hj, if_true, true_and]
    rw [and_top hk (by omega)]
    congr 1; apply propext; omega
  · simp [hj]

theorem lanesLe_sound {k n x y : Nat} (hk : 0 < k) (h : lanesLe k n (fill k (2 ^ (k - 1)) n) x y = true) :
    ∀ j < n, lane k x j ≤ lane k y j := by
  intro j hj
  simp only [lanesLe, Bool.and_eq_true, beq_iff_eq] at h
  have hx := lane_lt_of_mask (Nat.sub_le k 1) (Nat.mod_lt x (Nat.two_pow_pos (k * n)))
    (by rw [Nat.two_pow_sub_two_pow_pred hk]; exact h.1)
  have test := lane_test hk hx (fun i hi => by rw [lane_mod, if_neg (Nat.not_lt.2 hi)]) (y % 2 ^ (k * n)) j
  have pos := Nat.two_pow_pos (k - 1)
  have hxj := hx j
  rw [h.2, lane_fill (Nat.two_pow_pred_lt_two_pow hk)] at test
  simp only [lane_mod, hj, if_true, true_and] at test hxj
  rcases Nat.lt_or_ge (lane k y j) (2 ^ (k - 1)) with hy | hy
  · rw [or_top hy] at test
    split at test <;> omega
  · omega

set_option linter.unusedVariables false in
/-- One in each of the lanes `0 … n-1` where `x ≤ y`, zero in the others.  Lanes of `x` and `y` must stay below
`2^(k-1)`. -/
def lanesCmp (k n H x y : Nat) : Nat := (((y ||| H) - x) &&& H) >>> (k - 1)

theorem lanesCmp_sound {k n x y : Nat} (hk : 0 < k) (hx : ∀ j, lane k x j < 2 ^ (k - 1))
    (hx' : ∀ j ≥ n, lane k x j = 0) (hy : ∀ j, lane k y j < 2 ^ (k - 1)) (j : Nat) :
    lane k (lanesCmp k n (fill k (2 ^ (k - 1)) n) x y) j = if j < n ∧ lane k x j ≤ lane k y j then 1 else 0 := by
  have test := lane_test hk hx hx' y
  simp only [or_top (hy _), Nat.add_le_add_iff_right] at test
  rw [lanesCmp, lane_shiftRight_part (Nat.sub_le k 1) (fun j => by rw [test]; split <;> simp), test]
  split <;> simp [Nat.shiftRight_eq_div_pow, Nat.div_self (Nat.two_pow_pos _)]

end LerProof
