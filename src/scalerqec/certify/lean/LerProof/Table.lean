import LerProof.Eval
import LerProof.Vec
/-!
# Sums and selections

Adding up all lanes of a table, and selecting lanes by a bit table.
-/
namespace LerProof
open DecoderProof
namespace Vec

/-- Sum of all lanes, if it fits into one lane. -/
def total (k P : Nat) : Nat := Nat.mod P (Nat.sub (Nat.pow 2 k) 1)

/-- A sum that starts with index `0` instead of the last one. -/
private theorem tot_head (n : Nat) (f : Nat → Nat) : tot (n + 1) f = f 0 + tot n fun i => f (i + 1) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [tot, ih, tot]; omega

/-- A number and the sum of its digits in base `2^k` agree modulo `2^k - 1`. -/
private theorem mod_tot {k n P : Nat} (hP : P < 2 ^ (k * n)) : P % (2 ^ k - 1) = tot n (lane k P) % (2 ^ k - 1) := by
  induction n generalizing P with
  | zero => rw [Nat.mul_zero, Nat.pow_zero, Nat.lt_one_iff] at hP; rw [hP]; rfl
  | succ n ih =>
    have ih := ih (P := P / 2 ^ k) (Nat.div_lt_of_lt_mul (by rwa [← Nat.pow_add, Nat.add_comm, ← Nat.mul_succ]))
    have split : P = (2 ^ k - 1) * (P / 2 ^ k) + (P % 2 ^ k + P / 2 ^ k) := by
      have := Nat.div_add_mod P (2 ^ k)
      have := Nat.le_mul_of_pos_left (P / 2 ^ k) (Nat.two_pow_pos k)
      rw [Nat.sub_one_mul]; omega
    rw [tot_head, lane_zero, funext (lane_succ k P), Nat.add_mod, ← ih, ← Nat.add_mod]
    conv => lhs; rw [split, Nat.mul_add_mod]

/-- `total` does not exceed the sum of all lanes, whether that fits into one lane or not. -/
theorem total_le {k n P : Nat} (hP : P < 2 ^ (k * n)) : total k P ≤ tot n (lane k P) :=
  Nat.le_trans (Nat.le_of_eq (mod_tot hP)) (Nat.mod_le _ _)

theorem total_eq {k n P : Nat} (hP : P < 2 ^ (k * n)) (h : tot n (lane k P) < 2 ^ k - 1) :
    total k P = tot n (lane k P) :=
  (mod_tot hP).trans (Nat.mod_eq_of_lt h)

/-- Move the blocks of `2^i` bits apart, for `i` from `i - 1` down to `0`. -/
def widenFrom (k n : Nat) : Nat → Nat → Nat
  | 0, T => T
  | i + 1, T => widenFrom k n i
      (Nat.land (Nat.lor T (Nat.shiftLeft T (Nat.mul (Nat.sub k 1) (Nat.pow 2 i))))
        (rep (Nat.mul k (Nat.pow 2 i)) (Nat.sub (Nat.pow 2 (Nat.pow 2 i)) 1) (Nat.sub n i)))

/-- Write bit `x` of `T` into lane `x`, for `x < 2^n`. -/
def widen (k n T : Nat) : Nat := widenFrom k n n T

/-- One step.  If the lanes of width `2(d+b)` of `X` hold the blocks of `2b` bits of `T`, then the lanes of width `d+b`
of `X ||| X <<< d` hold the blocks of `b` bits, below some leftovers. -/
private theorem lane_split {b d X T : Nat} (hb : 0 < b) (hd : d = 0 ∨ b ≤ d)
    (h : ∀ q, lane (2 * (d + b)) X q = lane (2 * b) T q) (q : Nat) :
    lane (d + b) (X ||| X <<< d) q % 2 ^ b = lane b T q := by
  rcases hd with rfl | hd
  · rw [Nat.zero_add] at h ⊢
    rw [lane_ext (by omega) h, Nat.shiftLeft_zero, Nat.or_self, Nat.mod_eq_of_lt (lane_lt b T q)]
  have bit (p r : Nat) (hr : r < 2 * (d + b)) :
      X.testBit (2 * ((d + b) * p) + r) = (decide (r < 2 * b) && T.testBit (2 * (b * p) + r)) := by
    simpa [testBit_lane, hr, Nat.mul_assoc] using congrArg (Nat.testBit · r) (h p)
  have full (p r : Nat) (hr : r < 2 * b) : X.testBit (2 * ((d + b) * p) + r) = T.testBit (2 * (b * p) + r) := by
    rw [bit p r (by omega), decide_eq_true hr, Bool.true_and]
  have free (p r : Nat) (hr : 2 * b ≤ r ∧ r < 2 * (d + b)) : X.testBit (2 * ((d + b) * p) + r) = false := by
    rw [bit p r hr.2, decide_eq_false (by omega), Bool.false_and]
  apply Nat.eq_of_testBit_eq; intro r
  rw [Nat.testBit_mod_two_pow, testBit_lane, testBit_lane, Nat.testBit_or, Nat.testBit_shiftLeft]
  by_cases hr : r < b
  · simp only [hr, show r < d + b by omega, decide_true, Bool.true_and]
    obtain ⟨p, rfl | rfl⟩ : ∃ p, q = 2 * p ∨ q = 2 * p + 1 := ⟨q / 2, by omega⟩
    · rw [Nat.mul_left_comm, Nat.mul_left_comm b, full p r (by omega)]
      cases p with
      | zero => simp [show ¬ d ≤ r by omega]
      | succ p =>
        have e : 2 * ((d + b) * p + (d + b)) + r - d = 2 * ((d + b) * p) + (d + 2 * b + r) := by omega
        rw [Nat.mul_succ (d + b), e, free p _ (by omega), Bool.and_false, Bool.or_false]
    · have e : 2 * ((d + b) * p) + (d + b + r) - d = 2 * ((d + b) * p) + (b + r) := by omega
      rw [Nat.mul_succ, Nat.mul_succ, Nat.mul_left_comm, Nat.mul_left_comm b, Nat.add_assoc, e, free p _ (by omega),
        full p _ (by omega), decide_eq_true (by omega), Bool.true_and, Bool.false_or, Nat.add_assoc]
  · simp [hr]

/-- A block fits into its lane. -/
private theorem block_le {k : Nat} (hk : 0 < k) (i : Nat) : 2 ^ 2 ^ i ≤ 2 ^ (k * 2 ^ i) :=
  Nat.pow_le_pow_right Nat.zero_lt_two (Nat.le_mul_of_pos_left _ hk)

/-- If lane `q` of width `k * 2^i` holds block `q` of `2^i` bits of `T`, then the steps from `i` on leave bit `q` of `T`
in lane `q`. -/
private theorem lane_widenFrom {k n i T X : Nat} (hk : 0 < k) (hT : T < 2 ^ 2 ^ n) (hi : i ≤ n)
    (h : ∀ q, lane (k * 2 ^ i) X q = lane (2 ^ i) T q) (q : Nat) : lane k (widenFrom k n i X) q = lane 1 T q := by
  induction i generalizing X with
  | zero => simpa [widenFrom] using h q
  | succ i ih =>
    refine ih (by omega) fun q => ?_
    show lane (k * 2 ^ i) ((X ||| X <<< ((k - 1) * 2 ^ i)) &&& rep (k * 2 ^ i) (2 ^ 2 ^ i - 1) (n - i)) q = _
    rw [rep_eq, lane_and, lane_fill (Nat.sub_one_lt_of_le (Nat.two_pow_pos _) (block_le hk i))]
    split
    · have e : (k - 1) * 2 ^ i + 2 ^ i = k * 2 ^ i := by rw [← Nat.succ_mul, Nat.succ_eq_add_one, Nat.sub_add_cancel hk]
      have hd : (k - 1) * 2 ^ i = 0 ∨ 2 ^ i ≤ (k - 1) * 2 ^ i :=
        (Nat.eq_zero_or_pos (k - 1)).imp (fun z => by rw [z, Nat.zero_mul]) (Nat.le_mul_of_pos_left _)
      rw [Nat.and_two_pow_sub_one_eq_mod, ← e]
      exact lane_split (Nat.two_pow_pos i) hd (fun q => by rw [e, Nat.mul_left_comm, ← Nat.pow_succ']; exact h q) q
    · have hT : T < 2 ^ (2 ^ i * 2 ^ (n - i)) := by rwa [← Nat.pow_add, Nat.add_sub_cancel' (by omega)]
      rw [Nat.and_zero, lane_eq_zero hT (by omega)]

/-- A lane of width one is a bit. -/
private theorem lane_one (T q : Nat) : lane 1 T q = if T.testBit q then 1 else 0 := by
  rw [lane, Nat.one_mul, Nat.pow_one, Nat.shiftRight_eq_div_pow, ← Nat.toNat_testBit]
  cases T.testBit q <;> rfl

theorem lane_widen {k n T : Nat} (hk : 0 < k) (hT : T < 2 ^ 2 ^ n) :
    widen k n T < 2 ^ (k * 2 ^ n) ∧ ∀ x < 2 ^ n, lane k (widen k n T) x = if T.testBit x then 1 else 0 := by
  have hT' := Nat.lt_of_lt_of_le hT (block_le hk n)
  have start (q : Nat) : lane (k * 2 ^ n) T q = lane (2 ^ n) T q := by
    cases q with
    | zero => rw [lane_zero, lane_zero, Nat.mod_eq_of_lt hT, Nat.mod_eq_of_lt hT']
    | succ q => rw [lane_succ, lane_succ, Nat.div_eq_of_lt hT, Nat.div_eq_of_lt hT', lane, lane]; simp
  have bit (x : Nat) : lane k (widen k n T) x = if T.testBit x then 1 else 0 :=
    (lane_widenFrom hk hT (Nat.le_refl n) start x).trans (lane_one T x)
  refine ⟨lt_of_lanes hk fun j hj => ?_, fun x _ => bit x⟩
  rw [bit, Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hT (Nat.pow_le_pow_right Nat.zero_lt_two hj))]; rfl

/-- Keep the lanes selected by the bits of `T`. -/
def keep (k n T P : Nat) : Nat := Nat.land P (Nat.mul (widen k n T) (Nat.sub (Nat.pow 2 k) 1))

theorem lane_keep {k n T P : Nat} (hk : 0 < k) (hT : T < 2 ^ 2 ^ n) (hP : P < 2 ^ (k * 2 ^ n)) :
    keep k n T P < 2 ^ (k * 2 ^ n) ∧ ∀ x < 2 ^ n, lane k (keep k n T P) x = if T.testBit x then lane k P x else 0 := by
  obtain ⟨lt, bit⟩ := lane_widen hk hT
  have small (j : Nat) : (2 ^ k - 1) * lane k (widen k n T) j < 2 ^ k := by
    have := Nat.two_pow_pos k
    by_cases hj : j < 2 ^ n
    · rw [bit j hj]; split <;> omega
    · rw [lane_eq_zero lt (Nat.le_of_not_lt hj)]; omega
  refine ⟨Nat.lt_of_le_of_lt Nat.and_le_left hP, fun x hx => ?_⟩
  show lane k (P &&& widen k n T * (2 ^ k - 1)) x = _
  rw [lane_and, Nat.mul_comm, lane_mul small, bit x hx]
  split
  · rw [Nat.mul_one, Nat.and_two_pow_sub_one_of_lt_two_pow (lane_lt k P x)]
  · rw [Nat.mul_zero, Nat.and_zero]

/-- Applying a mask twice changes nothing. -/
private theorem xor_twice (x d : Nat) : x ^^^ d ^^^ d = x := by rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

/-- The shifted masks are distinct masks, so they contribute at most the full sum. -/
private theorem rsum_xor_le {n d : Nat} (hd : d < 2 ^ n) {f : Nat → Rat} (hf : ∀ x, 0 ≤ f x) :
    rsum (List.range (2 ^ n)) (fun x => f (x ^^^ d)) ≤ rsum (List.range (2 ^ n)) f := by
  have distinct (x y : Nat) (h : x ≠ y) : x ^^^ d ≠ y ^^^ d := fun e => h (by rw [← xor_twice x d, e, xor_twice])
  rw [← rsum_map (· ^^^ d)]
  refine rsum_le_range (List.pairwise_map.2 (List.nodup_range.imp (distinct _ _))) (fun a ha => ?_) fun x _ => hf x
  obtain ⟨x, hx, rfl⟩ := List.mem_map.1 ha
  exact Nat.xor_lt_two_pow (List.mem_range.1 hx) hd

/-- A sum over all masks does not change if every mask is shifted by `d`. -/
theorem rsum_xor {n d : Nat} (hd : d < 2 ^ n) {f : Nat → Rat} (hf : ∀ x, 0 ≤ f x) :
    rsum (List.range (2 ^ n)) (fun x => f (x ^^^ d)) = rsum (List.range (2 ^ n)) f := by
  have back := rsum_xor_le hd fun x => hf (x ^^^ d)
  simp only [xor_twice] at back
  exact Rat.le_antisymm (rsum_xor_le hd hf) back

end Vec
end LerProof
