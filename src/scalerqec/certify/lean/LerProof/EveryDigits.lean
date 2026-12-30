import LerProof.EverySure
/-!
# Many numbers in one

A large number in base `E = 2 ^ b` is a list of numbers, its digits (`dig`).  A product of two of them has all sums `Σ x i · y j` with `i + j = k` as its digits, if no digit is
too large, and the remainder by `E ^ n - 1` has the same sums for the places on a circle of length `n` (`Adds.wrapped`).  Two rows of digits are compared at once (`dig_le`).
-/
namespace LerProof

/-- Digit `i` of the number `X` in base `E`. -/
def dig (E X i : Nat) : Nat := X / E ^ i % E

section
variable {E : Nat}

theorem dig_lt (pos : 0 < E) (X i : Nat) : dig E X i < E := Nat.mod_lt _ pos

private theorem next (X i : Nat) : X / E ^ (i + 1) = X / E ^ i / E := by rw [Nat.pow_succ, Nat.div_div_eq_div_mul]

/-- No carries: the digits of a sum. -/
theorem dig_add {A B : Nat} (small : ∀ i, dig E A i + dig E B i < E) (i : Nat) : dig E (A + B) i = dig E A i + dig E B i := by
  have parts : ∀ i, (A + B) / E ^ i = A / E ^ i + B / E ^ i := by
    intro i
    induction i with
    | zero => simp
    | succ i ih =>
      have s := small i
      unfold dig at s
      rw [next, next, next, ih]
      have pos : 0 < E := by omega
      have a := Nat.div_add_mod (A / E ^ i) E
      have b := Nat.div_add_mod (B / E ^ i) E
      rw [show A / E ^ i + B / E ^ i = E * (A / E ^ i / E + B / E ^ i / E) + (A / E ^ i % E + B / E ^ i % E) by rw [Nat.mul_add]; omega, Nat.mul_add_div pos,
        Nat.div_eq_of_lt s, Nat.add_zero]
  have s := small i
  unfold dig at s ⊢
  rw [parts, Nat.add_mod, Nat.mod_eq_of_lt s]

/-- No carries: the digits of a multiple. -/
theorem dig_times {A c : Nat} (small : ∀ i, c * dig E A i < E) (i : Nat) : dig E (c * A) i = c * dig E A i := by
  have parts : ∀ i, c * A / E ^ i = c * (A / E ^ i) := by
    intro i
    induction i with
    | zero => simp
    | succ i ih =>
      have s := small i
      unfold dig at s
      have pos : 0 < E := by omega
      rw [next, next, ih]
      have a := Nat.div_add_mod (A / E ^ i) E
      have : c * (A / E ^ i) = E * (c * (A / E ^ i / E)) + c * (A / E ^ i % E) := by
        rw [← Nat.mul_assoc, Nat.mul_comm E c, Nat.mul_assoc, ← Nat.mul_add, a]
      rw [this, Nat.mul_add_div pos, Nat.div_eq_of_lt s, Nat.add_zero]
  have s := small i
  unfold dig at s ⊢
  rw [parts, ← Nat.mul_mod_mod, Nat.mod_eq_of_lt s]

/-- Above its length a number has no digits. -/
theorem dig_none {X n i : Nat} (h : X < E ^ n) (hi : n ≤ i) : dig E X i = 0 := by
  have pos : 0 < E ^ n := Nat.lt_of_le_of_lt (Nat.zero_le _) h
  by_cases z : E = 0
  · subst z
    cases n with
    | zero => rw [Nat.pow_zero] at h; rw [show X = 0 by omega, dig, Nat.zero_div, Nat.zero_mod]
    | succ n => rw [Nat.zero_pow (Nat.succ_pos n)] at h; omega
  rw [dig, Nat.div_eq_of_lt (Nat.lt_of_lt_of_le h (Nat.pow_le_pow_right (Nat.pos_of_ne_zero z) hi)), Nat.zero_mod]

/-- **A number is the sum of its digits.** -/
theorem dig_sum {X : Nat} (n : Nat) (h : X < E ^ n) : X = nsum (List.range n) fun i => dig E X i * E ^ i := by
  have low : ∀ n, X % E ^ n = nsum (List.range n) fun i => dig E X i * E ^ i := by
    intro n
    induction n with
    | zero => rw [Nat.pow_zero, Nat.mod_one]; rfl
    | succ n ih => rw [Nat.mod_pow_succ, ih, List.range_succ, nsum_append, nsum_cons, nsum_nil, Nat.add_zero, dig, Nat.mul_comm (E ^ n)]
  rw [← low, Nat.mod_eq_of_lt h]

/-! ## Digits of bits -/

theorem dig_and {b : Nat} (X Y i : Nat) : dig (2 ^ b) (Nat.land X Y) i = Nat.land (dig (2 ^ b) X i) (dig (2 ^ b) Y i) := by
  show (X &&& Y) / (2 ^ b) ^ i % 2 ^ b = (X / (2 ^ b) ^ i % 2 ^ b) &&& (Y / (2 ^ b) ^ i % 2 ^ b)
  rw [← Nat.pow_mul]
  refine Nat.eq_of_testBit_eq fun j => ?_
  simp only [Nat.testBit_and, Nat.testBit_mod_two_pow, Nat.testBit_div_two_pow]
  cases decide (j < b) <;> simp

theorem dig_full {b : Nat} {X Y i : Nat} (h : dig (2 ^ b) Y i = 2 ^ b - 1) : dig (2 ^ b) (Nat.land X Y) i = dig (2 ^ b) X i := by
  rw [dig_and, h]
  show dig (2 ^ b) X i &&& (2 ^ b - 1) = _
  rw [Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt (dig_lt (Nat.two_pow_pos b) _ _)]

/-- The upper bits of a digit are not used. -/
theorem dig_small {b c : Nat} {X Y i : Nat} (hc : c ≤ b) (h : dig (2 ^ b) Y i = 2 ^ b - 2 ^ c) (zero : Nat.land X Y = 0) : dig (2 ^ b) X i < 2 ^ c := by
  have lt := dig_lt (Nat.two_pow_pos b) X i
  have none : dig (2 ^ b) X i &&& (2 ^ b - 2 ^ c) = 0 := by
    have := dig_and (b := b) X Y i
    rw [zero, h] at this
    simpa [dig] using this.symm
  generalize dig (2 ^ b) X i = x at *
  refine Nat.lt_pow_two_of_testBit _ fun j hj => ?_
  by_cases hb : j < b
  · have bit : (x &&& (2 ^ b - 2 ^ c)).testBit j = false := by rw [none, Nat.zero_testBit]
    rw [Nat.testBit_and] at bit
    have on : (2 ^ b - 2 ^ c).testBit j = true := by
      rw [show 2 ^ b - 2 ^ c = 2 ^ c * (2 ^ (b - c) - 1) by rw [Nat.mul_sub, ← Nat.pow_add, Nat.mul_one, Nat.add_sub_cancel' hc], Nat.testBit_two_pow_mul, Nat.testBit_two_pow_sub_one]
      simp; omega
    rw [on, Bool.and_true] at bit; exact bit
  · exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le lt (Nat.pow_le_pow_right (by decide) (by omega)))

end

/-! ## Sums and products -/

section
variable {s s' : (Nat → Nat) → Nat} {E : Nat}

theorem Adds.comp (h : Adds s) (r : Nat → Nat) : Adds fun f => s fun g => f (r g) := by
  obtain ⟨l, h⟩ := h
  exact ⟨l.map fun x => (x.1, r x.2), fun f => by show s _ = _; rw [h]; simp only [nsum, List.map_map, Function.comp_def]⟩

theorem Adds.linear (h : Adds s) (c : Nat) (f : Nat → Nat) : s (fun g => c * f g) = c * s f := by
  obtain ⟨l, h⟩ := h
  rw [h, h, ← nsum_mul]; exact nsum_congr fun x _ => by rw [Nat.mul_left_comm]

theorem Adds.mul (h : Adds s) (h' : Adds s') : Adds fun f => s fun i => s' fun j => f (i + j) := by
  obtain ⟨l, h⟩ := h
  have := Adds.sum l (s := fun x f => x.1 * s' fun j => f (x.2 + j)) fun x _ => (h'.comp (x.2 + ·)).times _
  obtain ⟨l', h''⟩ := this
  exact ⟨l', fun f => by rw [← h'']; exact h _⟩

theorem Adds.product (h : Adds s) (h' : Adds s') : s (fun g => E ^ g) * s' (fun g => E ^ g) = s fun i => s' fun j => E ^ (i + j) := by
  have : ∀ i, (s' fun j => E ^ (i + j)) = s' (fun g => E ^ g) * E ^ i := fun i => by
    rw [Nat.mul_comm, ← h'.linear]; congr 1; funext j; rw [Nat.pow_add]
  simp only [this]
  rw [h.linear, Nat.mul_comm]

theorem Adds.mono (h : Adds s) {f g : Nat → Nat} (le : ∀ i, f i ≤ g i) : s f ≤ s g := by
  obtain ⟨l, h⟩ := h
  rw [h, h]; exact Memory.Ways.nsum_le fun x _ => Nat.mul_le_mul_left _ (le _)

/-- The digits of a number as such a sum. -/
theorem adds_dig (X n : Nat) : Adds fun f => nsum (List.range n) fun i => dig E X i * f i := .sum _ fun i _ => .times _ (.one i)

/-- **On a circle**: the remainder by `E ^ n - 1`. -/
theorem Adds.wrapped (h : Adds s) (few : s (fun _ => 1) + 1 < E) {n : Nat} (pos : 0 < n) : s (fun g => E ^ g) % (E ^ n - 1) = s fun g => E ^ (g % n) := by
  have E₀ : 0 < E := by omega
  have large : 1 ≤ E ^ n := Nat.pow_pos E₀
  have small : (s fun g => E ^ (g % n)) < E ^ n - 1 := by
    have a : (s fun g => E ^ (g % n)) ≤ s (fun _ => 1) * E ^ (n - 1) := by
      rw [Nat.mul_comm, ← h.linear]
      exact h.mono fun g => by rw [Nat.mul_one]; exact Nat.pow_le_pow_right E₀ (by have := Nat.mod_lt g pos; omega)
    have b : (s (fun _ => 1) + 1) * E ^ (n - 1) < E * E ^ (n - 1) := Nat.mul_lt_mul_of_pos_right few (Nat.pow_pos E₀)
    rw [← Nat.pow_succ', show (n - 1).succ = n by omega, Nat.add_mul, Nat.one_mul] at b
    have : 1 ≤ E ^ (n - 1) := Nat.pow_pos E₀
    omega
  obtain ⟨l, h⟩ := h
  rw [← Nat.mod_eq_of_lt small, h, h]
  refine Memory.nsum_mod fun x _ => Memory.mul_mod_right _ ?_
  have one : E ^ n % (E ^ n - 1) = 1 % (E ^ n - 1) := by
    rw [show E ^ n = E ^ n - 1 + 1 by omega, Nat.add_sub_cancel, Nat.add_mod_left]
  have split : E ^ x.2 = (E ^ n) ^ (x.2 / n) * E ^ (x.2 % n) := by rw [← Nat.pow_mul, ← Nat.pow_add, Nat.div_add_mod]
  rw [split, Nat.mul_mod, Nat.pow_mod, one, ← Nat.pow_mod, Nat.one_pow, ← Nat.mul_mod, Nat.one_mul]

/-- A digit of the remainder. -/
theorem Adds.wrapped_digit (h : Adds s) (few : s (fun _ => 1) + 1 < E) {n : Nat} (pos : 0 < n) (p : Nat) :
    dig E (s (fun g => E ^ g) % (E ^ n - 1)) p = s fun g => if g % n = p then 1 else 0 := by
  rw [h.wrapped few pos, dig]
  exact (h.comp (· % n)).digit (Nat.lt_of_succ_lt few) p
end

/-! ## Two rows at once -/

/-- **Each digit of `A` is at most the one of `C`**, if the difference has only small digits. -/
theorem dig_le {b n : Nat} (hb : 0 < b) {A C H : Nat} (small : ∀ i, dig (2 ^ b) A i < 2 ^ (b - 1)) (le : A ≤ C) (short : C < (2 ^ b) ^ n)
    (high : ∀ i < n, dig (2 ^ b) H i = 2 ^ b - 2 ^ (b - 1)) (zero : Nat.land (C - A) H = 0) (i : Nat) : dig (2 ^ b) A i ≤ dig (2 ^ b) C i := by
  have half : 2 ^ (b - 1) + 2 ^ (b - 1) = 2 ^ b := by rw [← Nat.two_mul, ← Nat.pow_succ']; congr 1; omega
  have rest : ∀ i, dig (2 ^ b) (C - A) i < 2 ^ (b - 1) := fun i => by
    by_cases hi : i < n
    · exact dig_small (by omega) (high i hi) zero
    · rw [dig_none (Nat.lt_of_le_of_lt (Nat.sub_le _ _) short) (by omega)]; exact Nat.two_pow_pos _
  have := dig_add (E := 2 ^ b) (A := A) (B := C - A) (fun i => by have := small i; have := rest i; omega) i
  rw [Nat.add_sub_cancel' le] at this
  omega

/-- The same digit `n` times. -/
def repeated (E n c : Nat) : Nat := (E ^ n - 1) / (E - 1) * c

theorem repeated_sum {E : Nat} (large : 1 < E) (n c : Nat) : repeated E n c = nsum (List.range n) fun i => c * E ^ i := by
  have sum : ∀ n, (nsum (List.range n) fun i => E ^ i) * (E - 1) + 1 = E ^ n := by
    intro n
    induction n with
    | zero => rw [Nat.pow_zero, List.range_zero, nsum_nil, Nat.zero_mul]
    | succ n ih =>
      have : E ^ n * (E - 1) + E ^ n = E ^ n * E := by rw [← Nat.mul_succ]; congr 1; omega
      rw [List.range_succ, nsum_append, nsum_cons, nsum_nil, Nat.add_zero, Nat.add_mul, Nat.pow_succ, ← this]
      generalize E ^ n * (E - 1) = z at *
      omega
  rw [repeated, ← sum n, Nat.add_sub_cancel, Nat.mul_div_cancel _ (by omega), Nat.mul_comm, ← nsum_mul]

theorem repeated_dig {E n c : Nat} (hc : c < E) {i : Nat} (hi : i < n) : dig E (repeated E n c) i = c := by
  by_cases large : 1 < E
  · rw [repeated_sum large]
    have : ∀ n i, i < n → dig E (nsum (List.range n) fun i => c * E ^ i) i = c := by
      intro n
      induction n with
      | zero => intro i hi; omega
      | succ n ih =>
        intro i hi
        rw [List.range_succ_eq_map, nsum_cons, nsum, List.map_map]
        have shift : (((List.range n).map ((fun i => c * E ^ i) ∘ Nat.succ)).sum) = E * nsum (List.range n) fun i => c * E ^ i := by
          rw [← nsum_mul]; exact congrArg List.sum (List.map_congr_left fun i _ => by simp only [Function.comp, Nat.pow_succ]; ac_rfl)
        rw [shift, Nat.pow_zero, Nat.mul_one]
        cases i with
        | zero => rw [dig, Nat.pow_zero, Nat.div_one, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hc]
        | succ i =>
          rw [dig, Nat.pow_succ', ← Nat.div_div_eq_div_mul, Nat.add_mul_div_left _ _ (by omega), Nat.div_eq_of_lt hc, Nat.zero_add]
          exact ih i (by omega)
    exact this n i hi
  · obtain rfl : c = 0 := by omega
    rw [repeated, Nat.mul_zero, dig, Nat.zero_div, Nat.zero_mod]
end LerProof
