import LogicalQ.Circuit
import Mathlib.Data.List.GetD
/-!
# Rows of bits as numbers

Lean's kernel computes with long numbers in one step, but it has to be asked well.

* It has a fast way for `+`, `*`, `/`, `^`, `gcd` and the operations on bits, but not for `log2`: this needs a step for every bit.  The lowest one of
  a number `v < 2^k` is `gcd v (2^k)`, as a power of two.
* A check of a code is on few qubits.  So its number has few ones, and `powers` needs one step for each of them.
* Many short numbers are kept in a long one, side by side (`packed`), because a place in a long number is found in one step, and one in a list is not.
* The kernel finds what it has computed before by the lowest 64 bits of a number.  A loop that shifts a long number to the right makes many numbers
  whose lowest bits are all 0, and then looks at all of them again and again.

Nobody has to read this file.
-/
namespace LogicalQ

/-! ## Sums over the first `k` places -/

/-- The product (XOR) of what happens on the first `k` qubits. -/
def total (b : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | k + 1 => b k ^^^ total b k
theorem total_xor (b c : ℕ → ℕ) : ∀ k, total (fun q => b q ^^^ c q) k = total b k ^^^ total c k
  | 0 => (Nat.xor_self 0).symm
  | k + 1 => by simp only [total, total_xor b c k]; ac_rfl
theorem total_same {b c : ℕ → ℕ} : ∀ {k}, (∀ q < k, b q = c q) → total b k = total c k
  | 0, _ => rfl
  | k + 1, h => by rw [total, total, h k (by omega), total_same fun q l => h q (by omega)]
theorem total_none : ∀ k, total (fun _ => 0) k = 0
  | 0 => rfl
  | k + 1 => by rw [total, total_none k]; rfl
theorem total_one (a l : ℕ) : ∀ k, total (fun q => if q = l then a else 0) k = if l < k then a else 0
  | 0 => rfl
  | k + 1 => by
    rw [total, total_one a l k]
    rcases lt_trichotomy k l with h | h | h
    · simp [h.ne, show ¬ l < k by omega, show ¬ l < k + 1 by omega]
    · simp [h]
    · simp [h.ne', h, show l < k + 1 by omega]

/-- Short numbers side by side: `g 0` in the lowest `w` bits, then `g 1`, … -/
def packed (w : ℕ) (g : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | k + 1 => packed w g k + g k * 2 ^ (k * w)
theorem packed_less {w : ℕ} {g : ℕ → ℕ} : ∀ {k}, (∀ q < k, g q < 2 ^ w) → packed w g k < 2 ^ (k * w)
  | 0, _ => by simp [packed]
  | k + 1, h => by
    have ih := packed_less (k := k) fun q l => h q (by omega)
    have := Nat.mul_le_mul_right (2 ^ (k * w)) (h k (by omega))
    rw [packed, Nat.succ_mul k w, add_comm (k * w), pow_add]; rw [Nat.succ_eq_add_one, Nat.succ_mul] at this; omega
theorem packed_digit {w : ℕ} {g : ℕ → ℕ} : ∀ {k}, (∀ q < k, g q < 2 ^ w) → ∀ q < k, packed w g k >>> (q * w) % 2 ^ w = g q
  | 0, _, _, l => absurd l (Nat.not_lt_zero _)
  | k + 1, h, q, l => by
    have h' : ∀ q < k, g q < 2 ^ w := fun q l => h q (by omega)
    rw [packed, Nat.shiftRight_eq_div_pow]
    rcases Nat.lt_or_eq_of_le (Nat.lt_succ_iff.1 l) with l | rfl
    · obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_lt l
      have e : g (q + m + 1) * 2 ^ ((q + m + 1) * w) = 2 ^ (q * w) * (2 ^ w * (g (q + m + 1) * 2 ^ (m * w))) := by
        rw [show (q + m + 1) * w = q * w + (w + m * w) by ring, pow_add, pow_add]; ring
      rw [e, Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.add_mul_mod_self_left, ← Nat.shiftRight_eq_div_pow]
      exact packed_digit h' q (by omega)
    · rw [Nat.add_mul_div_right _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt (packed_less h'), Nat.zero_add, Nat.mod_eq_of_lt (h q l)]
theorem packed_same {w : ℕ} {b c : ℕ → ℕ} : ∀ {k}, (∀ q < k, b q = c q) → packed w b k = packed w c k
  | 0, _ => rfl
  | k + 1, h => by rw [packed, packed, h k (by omega), packed_same fun q l => h q (by omega)]
theorem packed_front (w : ℕ) (g : ℕ → ℕ) : ∀ k, packed w g (k + 1) = g 0 + 2 ^ w * packed w (fun q => g (q + 1)) k
  | 0 => by simp [packed]
  | k + 1 => by rw [packed, packed_front w g k, packed, Nat.succ_mul k w, pow_add]; ring
theorem packed_add (w : ℕ) (b c : ℕ → ℕ) : ∀ k, packed w (fun q => b q + c q) k = packed w b k + packed w c k
  | 0 => rfl
  | k + 1 => by simp only [packed, packed_add w b c k]; ring
theorem packed_mul (w a : ℕ) (b : ℕ → ℕ) : ∀ k, packed w (fun q => a * b q) k = a * packed w b k
  | 0 => rfl
  | k + 1 => by simp only [packed, packed_mul w a b k]; ring
theorem packed_none (w : ℕ) : ∀ k, packed w (fun _ => 0) k = 0
  | 0 => rfl
  | k + 1 => by rw [packed, packed_none w k]; simp
theorem packed_one (w a l : ℕ) : ∀ k, packed w (fun q => if q = l then a else 0) k = if l < k then a * 2 ^ (l * w) else 0
  | 0 => rfl
  | k + 1 => by
    rw [packed, packed_one w a l k]
    rcases lt_trichotomy k l with h | h | h
    · simp [h.ne, show ¬ l < k by omega, show ¬ l < k + 1 by omega]
    · simp [h]
    · simp [h.ne', h, show l < k + 1 by omega]

/-- One of the numbers in a long one. -/
def digit (c w q : ℕ) : ℕ := Nat.mod (Nat.shiftRight c (Nat.mul q w)) (Nat.pow 2 w)
/-- The same, where `b` is `2 ^ q`. -/
def digit' (c w b : ℕ) : ℕ := Nat.mod (Nat.div c (Nat.pow b w)) (Nat.pow 2 w)
theorem digit_eq (c w q : ℕ) : digit' c w (2 ^ q) = digit c w q := by
  change c / (2 ^ q) ^ w % 2 ^ w = c >>> (q * w) % 2 ^ w
  rw [← pow_mul, Nat.shiftRight_eq_div_pow]
/-- The numbers of a list side by side. -/
def side (w : ℕ) (l : List ℕ) : ℕ := List.rec (motive := fun _ => ℕ) 0 (fun a _ r => Nat.add a (Nat.mul (Nat.pow 2 w) r)) l
theorem side_eq (w : ℕ) : ∀ l : List ℕ, side w l = packed w (fun q => l.getD q 0) l.length
  | [] => rfl
  | a :: l => by rw [show side w (a :: l) = a + 2 ^ w * side w l from rfl, side_eq w l, List.length_cons, packed_front]; simp
theorem side_digit {w q : ℕ} {l : List ℕ} (h : ∀ a ∈ l, a < 2 ^ w) (hq : q < l.length) : digit (side w l) w q = l.getD q 0 := by
  rw [side_eq]; exact packed_digit (fun q hq => by rw [List.getD_eq_getElem _ _ hq]; exact h _ (List.getElem_mem hq)) q hq

/-- `f a`, where the number `a` is computed first. -/
def hold {α : Type} (a : ℕ) (f : ℕ → α) : α := Nat.rec (motive := fun _ => α) (f 0) (fun k _ => f (Nat.succ k)) a
theorem hold_eq {α : Type} (a : ℕ) (f : ℕ → α) : hold a f = f a := by cases a <;> rfl

/-! ## The ones of a number -/

theorem lowest {k v : ℕ} (h : v ≠ 0) (l : v < 2 ^ k) : ∃ q < k, Nat.gcd v (2 ^ k) = 2 ^ q ∧ v.testBit q = true ∧ ∀ i < q, v.testBit i = false := by
  obtain ⟨q, le, e⟩ := (Nat.dvd_prime_pow Nat.prime_two).1 (Nat.gcd_dvd_right v (2 ^ k))
  obtain ⟨u, hu⟩ : 2 ^ q ∣ v := e ▸ Nat.gcd_dvd_left v (2 ^ k)
  have small : q < k := (Nat.pow_lt_pow_iff_right (by norm_num)).1 ((Nat.le_of_dvd (Nat.pos_of_ne_zero h) ⟨u, hu⟩).trans_lt l)
  refine ⟨q, small, e, ?_, fun i hi => ?_⟩
  · rw [hu, Nat.testBit_two_pow_mul]
    simp only [ge_iff_le, le_refl, decide_true, Nat.sub_self, Bool.true_and]
    by_contra c
    have two : 2 ∣ u := by rw [Nat.testBit_zero] at c; exact Nat.dvd_of_mod_eq_zero (by simpa using c)
    have : 2 ^ (q + 1) ∣ Nat.gcd v (2 ^ k) := Nat.dvd_gcd (by rw [hu, pow_succ]; exact Nat.mul_dvd_mul_left _ two) (pow_dvd_pow 2 small)
    rw [e] at this; have := Nat.le_of_dvd (Nat.two_pow_pos q) this; rw [pow_succ] at this; have := Nat.two_pow_pos q; omega
  · rw [hu, Nat.testBit_two_pow_mul]; simp [hi]

/-- The ones of `v`, the lowest first, as powers of two.  `K` is `2 ^ n` for a number with `n` bits, and `k` is not smaller than the number of ones. -/
def powers (K : ℕ) : ℕ → ℕ → List ℕ :=
  Nat.rec (motive := fun _ => ℕ → List ℕ) (fun _ => []) fun _ r v => Nat.rec (motive := fun _ => List ℕ) []
    (fun u _ => hold (Nat.gcd (Nat.succ u) K) fun b => b :: r (Nat.xor (Nat.succ u) b)) v
theorem powers_none (K k : ℕ) : powers K k 0 = [] := by cases k <;> rfl
theorem powers_more {v : ℕ} (K k : ℕ) (h : v ≠ 0) : powers K (k + 1) v = Nat.gcd v K :: powers K k (v ^^^ Nat.gcd v K) := by
  obtain ⟨u, rfl⟩ := Nat.exists_eq_succ_of_ne_zero h
  change hold (Nat.gcd u.succ K) (fun b => b :: powers K k (Nat.xor u.succ b)) = _
  rw [hold_eq]; rfl

theorem powers_places {n : ℕ} : ∀ {k v : ℕ}, v < 2 ^ n → (∀ i, i + k < n → v.testBit i = false) →
    ∃ l : List ℕ, powers (2 ^ n) k v = l.map (2 ^ ·) ∧ l.Nodup ∧ ∀ q, q ∈ l ↔ v.testBit q = true
  | 0, v, l, z => by
    have : v = 0 := Nat.eq_of_testBit_eq fun i => by
      rw [Nat.zero_testBit]
      by_cases h : i < n
      · exact z i h
      · exact Nat.testBit_lt_two_pow (l.trans_le (Nat.pow_le_pow_right two_pos (not_lt.1 h)))
    exact ⟨[], by rw [this, powers_none]; rfl, List.nodup_nil, fun q => by simp [this]⟩
  | k + 1, v, l, z => by
    by_cases h : v = 0
    · exact ⟨[], by rw [h, powers_none]; rfl, List.nodup_nil, fun q => by simp [h]⟩
    · obtain ⟨q, hq, e, one, low⟩ := lowest h l
      have bit : ∀ i, (v ^^^ 2 ^ q).testBit i = (v.testBit i && !decide (i = q)) := fun i => by
        rw [Nat.testBit_xor, Nat.testBit_two_pow]
        by_cases c : i = q
        · simp [c, one]
        · simp [c, Ne.symm c]
      obtain ⟨m, em, two, mem⟩ := powers_places (k := k) (Nat.xor_lt_two_pow l (Nat.pow_lt_pow_right (by norm_num) hq)) fun i hi => by
        rw [bit]
        rcases lt_trichotomy i q with c | c | c
        · simp [low i c]
        · simp [c]
        · exact absurd one (by rw [z q (by omega)]; exact Bool.false_ne_true)
      refine ⟨q :: m, by rw [powers_more _ _ h, e, em, List.map_cons], List.nodup_cons.2 ⟨fun c => ?_, two⟩, fun i => ?_⟩
      · rw [mem, bit] at c; simp at c
      · rw [List.mem_cons, mem, bit]
        by_cases c : i = q
        · simp [c, one]
        · simp [c]
theorem powers_right {n v : ℕ} (l : v < 2 ^ n) : ∃ p : List ℕ, powers (2 ^ n) n v = p.map (2 ^ ·) ∧ p.Nodup ∧ (∀ q, q ∈ p ↔ v.testBit q = true) ∧ ∀ q ∈ p, q < n := by
  obtain ⟨p, e, two, mem⟩ := powers_places (k := n) l fun i h => absurd h (by omega)
  refine ⟨p, e, two, mem, fun q m => ?_⟩
  by_contra g; rw [mem, Nat.testBit_lt_two_pow (l.trans_le (Nat.pow_le_pow_right two_pos (not_lt.1 g)))] at m; cases m
/-- How many ones has a number? -/
theorem powers_length {n v : ℕ} (l : v < 2 ^ n) : (powers (2 ^ n) n v).length = (List.range n).countP fun q => v.testBit q := by
  obtain ⟨p, e, two, mem, small⟩ := powers_right l
  rw [e, List.length_map, List.countP_eq_length_filter]
  refine ((List.perm_ext_iff_of_nodup two (List.nodup_range.filter _)).2 fun q => ?_).length_eq
  rw [mem, List.mem_filter, List.mem_range]; exact ⟨fun h => ⟨small q ((mem q).2 h), h⟩, fun h => h.2⟩

/-- `g`, added in binary for all members of a list. -/
def over (l : List ℕ) (g : ℕ → ℕ) : ℕ := List.rec (motive := fun _ => ℕ) 0 (fun q _ r => Nat.xor (g q) r) l
theorem over_places (g h : ℕ → ℕ) (k : ℕ) (e : ∀ q, g (2 ^ q) = h q) : ∀ {p : List ℕ}, p.Nodup → (∀ q ∈ p, q < k) →
    over (p.map (2 ^ ·)) g = total (fun q => if q ∈ p then h q else 0) k
  | [], _, _ => by simp [over, total_none]
  | a :: p, two, small => by
    rw [List.nodup_cons] at two
    have one := total_one (h a) a k; rw [if_pos (small a List.mem_cons_self)] at one
    rw [show over ((a :: p).map (2 ^ ·)) g = g (2 ^ a) ^^^ over (p.map (2 ^ ·)) g from rfl, e,
      over_places g h k e two.2 fun q m => small q (List.mem_cons_of_mem a m), ← one, ← total_xor]
    refine total_same fun q _ => ?_
    by_cases c : q = a
    · simp [c, two.1]
    · simp [c]
theorem over_ones (g h : ℕ → ℕ) (e : ∀ q, g (2 ^ q) = h q) {n v : ℕ} (l : v < 2 ^ n) :
    over (powers (2 ^ n) n v) g = total (fun q => if v.testBit q then h q else 0) n := by
  obtain ⟨p, eq, two, mem, small⟩ := powers_right l
  rw [eq, over_places g h n e two small]; exact total_same fun q _ => by simp only [mem]

/-- The bits of a number, each one with `w` places. -/
def wide (w : ℕ) (l : List ℕ) : ℕ := List.rec (motive := fun _ => ℕ) 0 (fun b _ r => Nat.add (Nat.pow b w) r) l
theorem wide_places (w k : ℕ) : ∀ {p : List ℕ}, p.Nodup → (∀ q ∈ p, q < k) → wide w (p.map (2 ^ ·)) = packed w (fun q => if q ∈ p then 1 else 0) k
  | [], _, _ => by simp [wide, packed_none]
  | a :: p, two, small => by
    rw [List.nodup_cons] at two
    have one := packed_one w 1 a k; rw [if_pos (small a List.mem_cons_self), Nat.one_mul] at one
    rw [show wide w ((a :: p).map (2 ^ ·)) = (2 ^ a) ^ w + wide w (p.map (2 ^ ·)) from rfl, ← pow_mul,
      wide_places w k two.2 fun q m => small q (List.mem_cons_of_mem a m), ← one, ← packed_add]
    refine packed_same fun q _ => ?_
    by_cases c : q = a
    · simp [c, two.1]
    · simp [c]
theorem wide_ones (w : ℕ) {n v : ℕ} (l : v < 2 ^ n) : wide w (powers (2 ^ n) n v) = packed w (fun q => (v.testBit q).toNat) n := by
  obtain ⟨p, eq, two, mem, small⟩ := powers_right l
  rw [eq, wide_places w n two small]; exact packed_same fun q _ => by simp only [mem]; cases v.testBit q <;> rfl

/-! ## Columns of a table -/

/-- Column `q` of a table whose rows are numbers in binary. -/
def column : List ℕ → ℕ → ℕ
  | [], _ => 0
  | v :: l, q => Nat.bit (v.testBit q) (column l q)
theorem column_bit (q : ℕ) : ∀ (l : List ℕ) (i : ℕ), (column l q).testBit i = (l.getD i 0).testBit q
  | [], i => by simp [column]
  | v :: l, 0 => by simp [column]
  | v :: l, i + 1 => by simp [column, Nat.testBit_bit_succ, column_bit q l i]
theorem column_less (q : ℕ) (l : List ℕ) {w : ℕ} (h : l.length ≤ w) : column l q < 2 ^ w :=
  Nat.lt_pow_two_of_testBit _ fun i le => by rw [column_bit, List.getD_eq_default _ _ (h.trans le), Nat.zero_testBit]

/-- All columns of a table with `n` columns, packed. -/
def columns (n w : ℕ) (l : List ℕ) : ℕ := List.rec (motive := fun _ => ℕ) 0 (fun x _ r => Nat.add (wide w (powers (Nat.pow 2 n) n x)) (Nat.mul 2 r)) l
theorem columns_eq (n w : ℕ) : ∀ {l : List ℕ}, (∀ x ∈ l, x < 2 ^ n) → columns n w l = packed w (column l) n
  | [], _ => (packed_none w n).symm
  | x :: l, h => by
    rw [show columns n w (x :: l) = wide w (powers (2 ^ n) n x) + 2 * columns n w l from rfl, columns_eq n w fun y m => h y (List.mem_cons_of_mem x m),
      wide_ones w (h x List.mem_cons_self), ← packed_mul, ← packed_add]
    refine packed_same fun q _ => ?_
    rw [column, Nat.bit_val, add_comm]
theorem columns_digit {n w q : ℕ} {l : List ℕ} (h : ∀ x ∈ l, x < 2 ^ n) (le : l.length ≤ w) (hq : q < n) : digit (columns n w l) w q = column l q := by
  rw [columns_eq n w h]; exact packed_digit (fun q _ => column_less q l le) q hq

/-- How many rows have a one in a column, for all columns. -/
def load (n w : ℕ) (l : List ℕ) : ℕ := List.rec (motive := fun _ => ℕ) 0 (fun x _ r => Nat.add (wide w (powers (Nat.pow 2 n) n x)) r) l
theorem load_eq (n w : ℕ) : ∀ {l : List ℕ}, (∀ x ∈ l, x < 2 ^ n) → load n w l = packed w (fun q => l.countP fun x => x.testBit q) n
  | [], _ => (packed_none w n).symm
  | x :: l, h => by
    rw [show load n w (x :: l) = wide w (powers (2 ^ n) n x) + load n w l from rfl, load_eq n w fun y m => h y (List.mem_cons_of_mem x m),
      wide_ones w (h x List.mem_cons_self), ← packed_add]
    refine packed_same fun q _ => ?_
    rw [List.countP_cons, add_comm]; cases x.testBit q <;> rfl
theorem load_digit {n w q : ℕ} {l : List ℕ} (h : ∀ x ∈ l, x < 2 ^ n) (le : l.length < 2 ^ w) (hq : q < n) :
    digit (load n w l) w q = l.countP fun x => x.testBit q := by
  rw [load_eq n w h]; exact packed_digit (fun q _ => List.countP_le_length.trans_lt le) q hq
end LogicalQ
