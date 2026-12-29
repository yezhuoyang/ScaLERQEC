import LerProof.Vec
import LogicalQ.FirstSets
/-!
# Sums over all sets of errors

For a code with few checks but many qubits there are too many sets of errors for a list.  What a set flips is a number `v < 2^m`, for the detectors and the logical operators,
and one more error with the column `c` turns `v` into `v ⊕ c`.  So the kernel keeps one long number that has a lane for each `v`, as in `LerProof/Vec.lean`.

* `turn_lane`: `turn B m c N` has at `v` the lane that `N` has at `v ⊕ c`.
* `near_bit`: `near V m t` has the bit `v` if at most `t` errors flip `v`.
* `surely_bit`, `perhaps_bit`: fewer errors, or not more, have the same detectors and other logical operators.
* `counted_right`: the kernel counts the sets with `0, 1, 2, …` errors that take `0` to a bit of a given number.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open LerProof (lane lane_add lane_mul lane_mod lane_zero lane_eq_zero lane_shiftLeft testBit_lane)
open LerProof

/-- The lanes at `v` and at `v ⊕ c` change places. -/
def turn (B m c N : ℕ) : ℕ := Vec.perm B m ((List.range m).filter c.testBit) N

section
variable {B m c N : ℕ}

theorem mask_append : ∀ {a b : List ℕ}, Vec.mask (a ++ b) = Vec.mask a ^^^ Vec.mask b
  | [], b => by simp [Vec.mask]
  | x :: a, b => by
    show 2 ^ x ^^^ Vec.mask (a ++ b) = 2 ^ x ^^^ Vec.mask a ^^^ Vec.mask b
    rw [mask_append, Nat.xor_assoc]

theorem mask_bits : ∀ m, Vec.mask ((List.range m).filter c.testBit) = c % 2 ^ m
  | 0 => by simp [Vec.mask, Nat.mod_one]
  | i + 1 => by
    rw [List.range_succ, List.filter_append, mask_append, mask_bits i]
    apply Nat.eq_of_testBit_eq; intro j
    have last : Vec.mask ([i].filter c.testBit) = if c.testBit i then 2 ^ i else 0 := by
      cases h : c.testBit i
      · simp [h, Vec.mask]
      · simp only [List.filter_cons, h, if_true, List.filter_nil]; exact Nat.xor_zero _
    rw [last, Nat.testBit_xor, Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow, apply_ite (Nat.testBit · j), Nat.testBit_two_pow, Nat.zero_testBit]
    rcases lt_trichotomy j i with h | rfl | h
    · simp [h, Nat.lt_succ_of_lt h, Nat.ne_of_gt h]
    · cases c.testBit j <;> simp
    · simp [show ¬ j < i + 1 by omega, show ¬ j < i by omega, Nat.ne_of_lt h]

/-- **The lane at `v` is the one that was at `v ⊕ c`.** -/
theorem turn_lane (pos : 0 < B) (hc : c < 2 ^ m) (low : N < 2 ^ (B * 2 ^ m)) : turn B m c N < 2 ^ (B * 2 ^ m) ∧ ∀ v < 2 ^ m, lane B (turn B m c N) v = lane B N (v ^^^ c) := by
  have := Vec.lane_perm (bs := (List.range m).filter c.testBit) pos (fun b hb => List.mem_range.1 (List.mem_of_mem_filter hb)) low
  rwa [mask_bits, Nat.mod_eq_of_lt hc] at this
end

/-! ## What at most `t` errors flip -/

/-- At most `t` errors flip `v`. -/
def Within (V : List ℕ) (t v : ℕ) : Prop := ∃ x : ℕ → Bool, many V.length x ≤ t ∧ flipsAt V x = v

/-- The bit `v` is one if at most `t` errors flip `v`. -/
def near (V : List ℕ) (m : ℕ) : ℕ → ℕ
  | 0 => 1
  | t + 1 => V.foldl (fun A c => Nat.lor A (turn 1 m c (near V m t))) (near V m t)

section
variable {V : List ℕ} {m t v c j n : ℕ}

theorem size_one : ∀ {n j : ℕ}, j < n → many n (fun i => decide (i = j)) = 1
  | n + 1, 0, _ => by
    have : many n (fun i => decide (i + 1 = 0)) = many n fun _ => false := size_congr fun i _ => by simp
    rw [many, this]
    have none : ∀ n, many n (fun _ => false) = 0 := fun n => by induction n with
      | zero => rfl
      | succ n ih => simpa [many] using ih
    simp [none]
  | n + 1, j + 1, h => by
    have : many n (fun i => decide (i + 1 = j + 1)) = many n fun i => decide (i = j) := size_congr fun i _ => by simp
    rw [many, this, size_one (by omega)]; simp

theorem some_place : ∀ {n : ℕ} {x : ℕ → Bool}, 0 < many n x → ∃ j < n, x j = true
  | 0, _, h => by simp [many] at h
  | n + 1, x, h => by
    cases h0 : x 0 with
    | true => exact ⟨0, by omega, h0⟩
    | false =>
      rw [many, h0] at h
      obtain ⟨j, hj, is⟩ := some_place (n := n) (x := fun j => x (j + 1)) (by simpa using h)
      exact ⟨j + 1, by omega, is⟩

/-- One more error: it adds its column. -/
theorem within_succ : Within V (t + 1) v ↔ Within V t v ∨ ∃ c ∈ V, Within V t (v ^^^ c) := by
  have one {j} (hj : j < V.length) : flipsAt V (fun i => decide (i = j)) = V[j] := Flips.flipsAt_one (List.getElem?_eq_getElem hj)
  constructor
  · rintro ⟨x, few, rfl⟩
    by_cases le : many V.length x ≤ t
    · exact .inl ⟨x, le, rfl⟩
    obtain ⟨j, hj, on⟩ := some_place (n := V.length) (x := x) (by omega)
    refine .inr ⟨V[j], List.getElem_mem hj, fun i => x i ^^ decide (i = j), ?_, by rw [flipsAt_xor, one hj]⟩
    have := (size_xor (n := V.length) (x := x) (z := fun i => decide (i = j))).1
    have both : many V.length (fun i => x i && decide (i = j)) = many V.length fun i => decide (i = j) := size_congr fun i _ => by
      by_cases e : i = j
      · subst e; simp [on]
      · simp [e]
    rw [both, size_one hj] at this
    omega
  · rintro (⟨x, few, h⟩ | ⟨c, hc, x, few, h⟩)
    · exact ⟨x, by omega, h⟩
    · obtain ⟨j, hj, rfl⟩ := List.getElem_of_mem hc
      refine ⟨fun i => x i ^^ decide (i = j), ?_, by rw [flipsAt_xor, one hj, h, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]⟩
      have := (size_xor (n := V.length) (x := x) (z := fun i => decide (i = j))).1
      rw [size_one hj] at this
      omega

theorem turn_one {N : ℕ} (hc : c < 2 ^ m) (low : N < 2 ^ 2 ^ m) : turn 1 m c N < 2 ^ 2 ^ m ∧ (turn 1 m c N).testBit v = N.testBit (v ^^^ c) := by
  have bit (N v : ℕ) : N.testBit v = (lane 1 N v).testBit 0 := by rw [testBit_lane]; simp
  have := turn_lane (B := 1) one_pos hc (by rwa [Nat.one_mul])
  rw [Nat.one_mul] at this
  refine ⟨this.1, ?_⟩
  by_cases hv : v < 2 ^ m
  · rw [bit, this.2 v hv, ← bit]
  · have far : ¬ v ^^^ c < 2 ^ m := fun h => hv (by have := Nat.xor_lt_two_pow h hc; rwa [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] at this)
    rw [Nat.testBit_lt_two_pow (this.1.trans_le (Nat.pow_le_pow_right (by omega) (not_lt.1 hv))), Nat.testBit_lt_two_pow (low.trans_le (Nat.pow_le_pow_right (by omega) (not_lt.1 far)))]

theorem fold_or {α : Type} {f : α → ℕ} {M : ℕ} : ∀ {l : List α} {A : ℕ}, A < 2 ^ M → (∀ a ∈ l, f a < 2 ^ M) →
    l.foldl (fun A a => Nat.lor A (f a)) A < 2 ^ M ∧ ((l.foldl (fun A a => Nat.lor A (f a)) A).testBit v = true ↔ A.testBit v = true ∨ ∃ a ∈ l, (f a).testBit v = true)
  | [], A, hA, _ => ⟨hA, by simp⟩
  | a :: l, A, hA, h => by
    obtain ⟨h1, h2⟩ := fold_or (l := l) (A := Nat.lor A (f a)) (Nat.or_lt_two_pow hA (h a List.mem_cons_self)) fun b hb => h b (List.mem_cons_of_mem _ hb)
    refine ⟨h1, h2.trans ?_⟩
    show (A ||| f a).testBit v = true ∨ _ ↔ _
    rw [Nat.testBit_or, Bool.or_eq_true, List.exists_mem_cons_iff, or_assoc]

/-- **The bits of `near`** are what at most `t` errors flip. -/
theorem near_bit (low : ∀ c ∈ V, c < 2 ^ m) : ∀ {t : ℕ}, near V m t < 2 ^ 2 ^ m ∧ ∀ v, (near V m t).testBit v = true ↔ Within V t v
  | 0 => by
    refine ⟨Nat.one_lt_two_pow (Nat.pos_iff_ne_zero.1 (Nat.two_pow_pos m)), fun v => ?_⟩
    rw [near, show (1 : ℕ) = 2 ^ 0 from rfl, Nat.testBit_two_pow, decide_eq_true_eq]
    constructor
    · rintro rfl; exact ⟨fun _ => false, by
        have : many V.length (fun _ => false) ≤ 0 := by
          by_contra h
          obtain ⟨_, _, h⟩ := some_place (n := V.length) (x := fun _ => false) (by omega)
          simp at h
        exact this, flipsAt_none⟩
    · rintro ⟨x, few, rfl⟩
      rw [flipsAt_congr (y := fun _ => false), flipsAt_none]
      intro j hj
      by_contra on
      have := (size_xor (n := V.length) (x := x) (z := fun i => decide (i = j))).1
      have both : many V.length (fun i => x i && decide (i = j)) = many V.length fun i => decide (i = j) := size_congr fun i _ => by
        by_cases e : i = j
        · subst e; simpa using on
        · simp [e]
      rw [both, size_one hj] at this
      omega
  | t + 1 => by
    obtain ⟨h1, h2⟩ := near_bit low (t := t)
    have all (v : ℕ) := fold_or (v := v) (f := fun c => turn 1 m c (near V m t)) (l := V) h1 fun c hc => (turn_one (v := 0) (low c hc) h1).1
    refine ⟨(all 0).1, fun v => (all v).2.trans ?_⟩
    rw [within_succ, h2]
    refine or_congr_right (exists_congr fun c => and_congr_right fun hc => ?_)
    rw [(turn_one (low c hc) h1).2, h2]
end

/-! ## Where a smaller set of errors flips something else -/

/-- The bit `v` is one if at most `t` errors flip the same detectors as `v`, but not the same logical operators. -/
def elsewhere (V : List ℕ) (D L t : ℕ) : ℕ :=
  (List.range (Nat.sub (Nat.pow 2 L) 1)).foldl (fun A o => Nat.lor A (turn 1 (D + L) (Nat.mul (Nat.pow 2 D) (o + 1)) (near V (D + L) t))) 0

/-- The bits of `A` that are not in `B` -/
def apart (A B : ℕ) : ℕ := Nat.xor A (Nat.land A B)

/-- The bit `v` is one if fewer errors than those that flip `v` have the same detectors and other logical operators. -/
def surely (V : List ℕ) (D L K : ℕ) : ℕ := (List.range (K + 1)).foldl (fun A t => Nat.lor A (apart (elsewhere V D L t) (near V (D + L) t))) 0
/-- The same if not more errors do it. -/
def perhaps (V : List ℕ) (D L K : ℕ) : ℕ := (List.range (K + 1)).foldl (fun A t => Nat.lor A (apart (elsewhere V D L t) (match t with | 0 => 0 | t + 1 => near V (D + L) t))) 0

section
variable {V : List ℕ} {D L K t v : ℕ}

theorem apart_bit {A B : ℕ} : (apart A B).testBit v = (A.testBit v && !B.testBit v) := by
  show (A ^^^ (A &&& B)).testBit v = _
  rw [Nat.testBit_xor, Nat.testBit_and]
  cases A.testBit v <;> cases B.testBit v <;> rfl
theorem apart_lt {A B M : ℕ} (h : A < 2 ^ M) : apart A B < 2 ^ M := Nat.xor_lt_two_pow h (lt_of_le_of_lt Nat.and_le_left h)

theorem elsewhere_bit (low : ∀ c ∈ V, c < 2 ^ (D + L)) : elsewhere V D L t < 2 ^ 2 ^ (D + L) ∧
    ((elsewhere V D L t).testBit v = true ↔ ∃ o < 2 ^ L, o ≠ 0 ∧ Within V t (v ^^^ 2 ^ D * o)) := by
  obtain ⟨h1, h2⟩ := near_bit low (t := t)
  have small {o} (h : o < 2 ^ L) : 2 ^ D * o < 2 ^ (D + L) := by rw [pow_add]; exact Nat.mul_lt_mul_of_pos_left h (Nat.two_pow_pos D)
  have mem {o} (h : o ∈ List.range (Nat.sub (Nat.pow 2 L) 1)) : o + 1 < 2 ^ L := by have : o < 2 ^ L - 1 := List.mem_range.1 h; omega
  obtain ⟨a, b⟩ := fold_or (v := v) (f := fun o => turn 1 (D + L) (Nat.mul (Nat.pow 2 D) (o + 1)) (near V (D + L) t)) (A := 0) (M := 2 ^ (D + L)) (Nat.two_pow_pos _) fun o ho =>
    (turn_one (v := 0) (small (mem ho)) h1).1
  refine ⟨a, b.trans ?_⟩
  rw [Nat.zero_testBit]
  constructor
  · rintro (h | ⟨o, ho, h⟩)
    · simp at h
    · have := (turn_one (v := v) (small (mem ho)) h1).2.symm.trans h
      exact ⟨o + 1, mem ho, by omega, (h2 _).1 this⟩
  · rintro ⟨o, ho, no, h⟩
    refine .inr ⟨o - 1, List.mem_range.2 (show o - 1 < 2 ^ L - 1 by omega), ?_⟩
    rw [Nat.sub_add_cancel (by omega)]
    exact (turn_one (v := v) (small ho) h1).2.trans ((h2 _).2 h)

theorem surely_bit (low : ∀ c ∈ V, c < 2 ^ (D + L)) :
    (surely V D L K).testBit v = true ↔ ∃ t ≤ K, (∃ o < 2 ^ L, o ≠ 0 ∧ Within V t (v ^^^ 2 ^ D * o)) ∧ ¬ Within V t v := by
  refine (fold_or (v := v) (A := 0) (M := 2 ^ (D + L)) (Nat.two_pow_pos _) fun t _ => apart_lt (elsewhere_bit (v := 0) low).1).2.trans ?_
  simp only [Nat.zero_testBit, Bool.false_eq_true, false_or, List.mem_range, Nat.lt_succ_iff, apart_bit, Bool.and_eq_true, Bool.not_eq_true', ← Bool.not_eq_true, (near_bit low).2,
    (elsewhere_bit low).2]

theorem perhaps_bit (low : ∀ c ∈ V, c < 2 ^ (D + L)) :
    (perhaps V D L K).testBit v = true ↔ ∃ t ≤ K, (∃ o < 2 ^ L, o ≠ 0 ∧ Within V t (v ^^^ 2 ^ D * o)) ∧ ∀ s < t, ¬ Within V s v := by
  refine (fold_or (v := v) (A := 0) (M := 2 ^ (D + L)) (Nat.two_pow_pos _) fun t _ => apart_lt (elsewhere_bit (v := 0) low).1).2.trans ?_
  simp only [Nat.zero_testBit, Bool.false_eq_true, false_or, List.mem_range, Nat.lt_succ_iff, apart_bit, Bool.and_eq_true, Bool.not_eq_true', (elsewhere_bit low).2]
  refine exists_congr fun t => and_congr_right fun _ => and_congr_right fun _ => ?_
  cases t with
  | zero => simp
  | succ t =>
    rw [← Bool.not_eq_true, (near_bit low).2]
    exact ⟨fun h s hs ⟨x, a, b⟩ => h ⟨x, by omega, b⟩, fun h => h t (Nat.lt_succ_self t)⟩
end

/-! ## Other names for what is flipped -/

section
variable {P Q V : List ℕ} {x y m a : ℕ}

theorem flipBits_xor : flipBits P (x ^^^ y) = flipBits P x ^^^ flipBits P y := by
  have : (x ^^^ y).testBit = fun j => x.testBit j ^^ y.testBit j := by funext j; exact Nat.testBit_xor ..
  rw [flipBits_eq, flipBits_eq, flipBits_eq, this, flipsAt_xor]

theorem flipBits_none : flipBits P 0 = 0 := by
  have := flipBits_xor (P := P) (x := 0) (y := 0)
  rwa [Nat.xor_self, Nat.xor_self] at this

/-- `flipBits P` keeps `⊕`, so it can come before or after a sum. -/
theorem flipsAt_map : ∀ {V : List ℕ} {x : ℕ → Bool}, flipsAt (V.map (flipBits P)) x = flipBits P (flipsAt V x)
  | [], _ => flipBits_none.symm
  | v :: V, x => by
    rw [List.map_cons, flipsAt, flipsAt, flipBits_xor, flipsAt_map]
    split_ifs
    · rfl
    · rw [flipBits_none]

theorem flipBits_map : flipBits (V.map (flipBits P)) x = flipBits P (flipBits V x) := by
  rw [flipBits_eq (V := V.map _), flipsAt_map, ← flipBits_eq]

/-- The bits one by one give the number again. -/
theorem flipBits_bits : ∀ {m a x : ℕ}, flipBits ((List.range' a m).map (2 ^ ·)) x = 2 ^ a * (x % 2 ^ m)
  | 0, a, x => by simp [flipBits, Nat.mod_one]
  | m + 1, a, x => by
    rw [List.range'_succ, List.map_cons, flipBits, flipBits_bits, pow_succ 2 a, Nat.mul_assoc]
    have two : x % 2 ^ (m + 1) = x % 2 ^^^ 2 * (x / 2 % 2 ^ m) := by
      rw [pow_succ, Nat.mul_comm, Nat.mod_mul]
      have := Nat.two_pow_add_eq_or_of_lt (i := 1) (b := x % 2) (by omega) (x / 2 % 2 ^ m)
      rw [pow_one] at this
      apply Nat.eq_of_testBit_eq; intro j
      rw [Nat.add_comm, this, Nat.testBit_or, Nat.testBit_xor]
      cases j with
      | zero => simp
      | succ j => rw [Nat.testBit_lt_two_pow (x := x % 2) (i := j + 1) (by rw [pow_succ]; have := Nat.two_pow_pos j; omega)]; simp
    have shift (b c : ℕ) : 2 ^ a * b ^^^ 2 ^ a * c = 2 ^ a * (b ^^^ c) := by
      apply Nat.eq_of_testBit_eq; intro i
      simp only [Nat.testBit_xor, Nat.testBit_two_pow_mul, Bool.and_xor_distrib_left]
    rw [two, ← shift]
    congr 1
    rcases Nat.mod_two_eq_zero_or_one x with h | h <;> simp [h]

/-- If `Q` takes back `P` for each bit, then for each number. -/
theorem flipBits_back (h : P.map (flipBits Q) = (List.range' 0 m).map (2 ^ ·)) (hx : x < 2 ^ m) : flipBits Q (flipBits P x) = x := by
  rw [← flipBits_map, h, flipBits_bits, pow_zero, Nat.one_mul, Nat.mod_eq_of_lt hx]

theorem flipsAt_lt : ∀ {V : List ℕ} {x : ℕ → Bool}, (∀ v ∈ V, v < 2 ^ m) → flipsAt V x < 2 ^ m
  | [], _, _ => Nat.two_pow_pos _
  | v :: V, x, h => by
    refine Nat.xor_lt_two_pow ?_ (flipsAt_lt fun w hw => h w (List.mem_cons_of_mem _ hw))
    split_ifs
    · exact h v List.mem_cons_self
    · exact Nat.two_pow_pos _
end

/-! ## The sum over all sets -/

/-- `Σ 2^(E·|x|)` over the sets `x` of errors that take `v` to a `w` with `κ w` -/
def weighed (E : ℕ) (κ : ℕ → Bool) : List ℕ → ℕ → ℕ
  | [], v => (κ v).toNat
  | c :: V, v => weighed E κ V v + weighed E κ V (v ^^^ c) * 2 ^ E

/-- The bits `a, …, a + 2^m − 1` of `N` as digits of `B` bits -/
def widened (B N : ℕ) : ℕ → ℕ → ℕ
  | 0, a => Nat.mod (Nat.shiftRight N a) 2
  | m + 1, a => Nat.add (widened B N m a) (Nat.shiftLeft (widened B N m (Nat.add a (Nat.pow 2 m))) (Nat.mul B (Nat.pow 2 m)))

/-- `weighed` for all `v < 2^m`, as the digits of one number.  Only the last columns need all `v`. -/
def tally (B E N : ℕ) : List ℕ → ℕ → ℕ
  | [], m => widened B N m 0
  | c :: V, m => let k := Nat.max m (Nat.succ (Nat.log2 c))
    Nat.mod (Nat.add (tally B E N V k) (Nat.shiftLeft (turn B k c (tally B E N V k)) E)) (Nat.shiftLeft 1 (Nat.mul B (Nat.pow 2 m)))

section
variable {V W : List ℕ} {B E N m v a n : ℕ} {κ : ℕ → Bool}

theorem weighed_perm (h : V.Perm W) : ∀ v, weighed E κ V v = weighed E κ W v := by
  induction h with
  | nil => exact fun _ => rfl
  | cons c _ ih => intro v; rw [weighed, weighed, ih, ih]
  | swap a b V => intro v; simp only [weighed, Nat.xor_assoc, Nat.xor_comm a b]; ring
  | trans _ _ h1 h2 => exact fun v => (h1 v).trans (h2 v)

theorem weighed_le : ∀ {V : List ℕ} {v : ℕ}, weighed E κ V v ≤ (1 + 2 ^ E) ^ V.length
  | [], v => by rw [weighed]; exact Bool.toNat_le _
  | c :: V, v => by
    have h1 := weighed_le (V := V) (v := v)
    have h2 := weighed_le (V := V) (v := v ^^^ c)
    rw [weighed, List.length_cons, pow_succ]
    nlinarith [Nat.mul_le_mul_right (2 ^ E) h2]

theorem widened_lane (pos : 0 < B) : ∀ {m a : ℕ} (v : ℕ), lane B (widened B N m a) v = if v < 2 ^ m then (N.testBit (a + v)).toNat else 0
  | 0, a, v => by
    have small : (N.testBit a).toNat < 2 ^ (B * 1) := lt_of_le_of_lt (Bool.toNat_le _) (Nat.one_lt_two_pow (by omega))
    show lane B ((N >>> a) % 2) v = _
    rw [Nat.shiftRight_eq_div_pow, ← Nat.toNat_testBit]
    by_cases h : v = 0
    · subst h; rw [lane_zero, Nat.mod_eq_of_lt (by rwa [Nat.mul_one] at small)]; simp
    · rw [lane_eq_zero small (by omega), if_neg (by simpa using h)]
  | m + 1, a, v => by
    have one : ∀ j, lane B (widened B N m a) j ≤ 1 := fun j => by rw [widened_lane pos]; split_ifs; exacts [Bool.toNat_le _, Nat.zero_le _]
    have each : ∀ j, lane B (widened B N m a) j + lane B ((widened B N m (a + 2 ^ m)) <<< (B * 2 ^ m)) j = if j < 2 ^ (m + 1) then (N.testBit (a + j)).toNat else 0 := fun j => by
      rw [lane_shiftLeft, widened_lane pos, widened_lane pos, pow_succ]
      by_cases h : j < 2 ^ m
      · rw [if_pos h, if_pos h, if_pos (by omega), Nat.add_zero]
      · rw [if_neg h, if_neg h, Nat.zero_add]
        by_cases h' : j < 2 ^ m * 2
        · rw [if_pos (by omega), if_pos h', show a + 2 ^ m + (j - 2 ^ m) = a + j by omega]
        · rw [if_neg (by omega), if_neg h']
    show lane B (widened B N m a + (widened B N m (a + 2 ^ m)) <<< (B * 2 ^ m)) v = _
    rw [lane_add (fun j => ?_), each]
    rw [each]
    refine lt_of_le_of_lt (b := 1) ?_ (Nat.one_lt_two_pow (by omega))
    split_ifs; exacts [Bool.toNat_le _, Nat.zero_le _]

/-- **The kernel's long number** -/
theorem tally_lane (pos : 0 < B) : ∀ {V : List ℕ} {m : ℕ}, (1 + 2 ^ E) ^ V.length < 2 ^ B →
    ∀ v, lane B (tally B E N V m) v = if v < 2 ^ m then weighed E N.testBit V v else 0
  | [], m, _, v => by rw [tally, widened_lane pos, Nat.zero_add]; rfl
  | c :: V, m, big, v => by
    have big' : (1 + 2 ^ E) ^ V.length < 2 ^ B := lt_of_le_of_lt (Nat.pow_le_pow_right (Nat.add_pos_left one_pos _) (by simp)) big
    set k := Nat.max m (Nat.succ (Nat.log2 c)) with hk
    have hm : 2 ^ m ≤ 2 ^ k := Nat.pow_le_pow_right (by omega) (Nat.le_max_left _ _)
    have hc : c < 2 ^ k := lt_of_lt_of_le Nat.lt_log2_self (Nat.pow_le_pow_right (by omega) (Nat.le_max_right _ _))
    have first := tally_lane (m := k) pos big'
    have low : tally B E N V k < 2 ^ (B * 2 ^ k) := Vec.lt_of_lanes pos fun j hj => by rw [first, if_neg (not_lt.2 hj)]
    obtain ⟨low', turned⟩ := turn_lane pos hc low
    have second : ∀ j, lane B (turn B k c (tally B E N V k)) j = if j < 2 ^ k then weighed E N.testBit V (j ^^^ c) else 0 := fun j => by
      by_cases hj : j < 2 ^ k
      · rw [turned j hj, first, if_pos (Nat.xor_lt_two_pow hj hc), if_pos hj]
      · rw [lane_eq_zero low' (not_lt.1 hj), if_neg hj]
    have whole : ∀ j, weighed E N.testBit V j + 2 ^ E * weighed E N.testBit V (j ^^^ c) < 2 ^ B := fun j => by
      have := (weighed_le (E := E) (κ := N.testBit) (V := c :: V) (v := j)).trans_lt big
      rwa [weighed, Nat.mul_comm] at this
    have times : ∀ j, lane B (2 ^ E * turn B k c (tally B E N V k)) j = 2 ^ E * lane B (turn B k c (tally B E N V k)) j := lane_mul fun j => by
      rw [second]; split_ifs
      · exact lt_of_le_of_lt (Nat.le_add_left _ _) (whole j)
      · simp
    have both : ∀ j, lane B (tally B E N V k) j + lane B (2 ^ E * turn B k c (tally B E N V k)) j < 2 ^ B := fun j => by
      rw [times, first, second]; split_ifs
      · exact whole j
      · simp
    show lane B ((tally B E N V k + (turn B k c (tally B E N V k)) <<< E) % (1 <<< (B * 2 ^ m))) v = _
    rw [Nat.one_shiftLeft, lane_mod, Nat.shiftLeft_eq, Nat.mul_comm (turn _ _ _ _), lane_add both, times, first, second]
    by_cases hv : v < 2 ^ m
    · rw [if_pos hv, if_pos hv, if_pos (hv.trans_le hm), if_pos (hv.trans_le hm), weighed, Nat.mul_comm (2 ^ E)]
    · rw [if_neg hv, if_neg hv]

theorem sum_halves (f : ℕ → ℕ) (n : ℕ) : ∑ x ∈ Finset.range (2 * n), f x = ∑ y ∈ Finset.range n, (f (2 * y) + f (2 * y + 1)) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [Nat.mul_succ, Finset.sum_range_succ, Finset.sum_range_succ, ih, Finset.sum_range_succ, Nat.add_assoc]

theorem weighed_sum : ∀ {V : List ℕ} {v : ℕ}, weighed E κ V v = ∑ x ∈ Finset.range (2 ^ V.length), if κ (v ^^^ flipBits V x) = true then 2 ^ (E * manyBits V.length x) else 0
  | [], v => by simp [weighed, flipBits, manyBits, Bool.toNat, Bool.cond_eq_ite]
  | c :: V, v => by
    rw [List.length_cons, pow_succ, Nat.mul_comm, sum_halves, weighed, weighed_sum, weighed_sum, Finset.sum_mul, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun y _ => ?_
    have e1 : (2 * y) % 2 = 0 := by omega
    have e2 : (2 * y) / 2 = y := by omega
    have e3 : (2 * y + 1) % 2 = 1 := by omega
    have e4 : (2 * y + 1) / 2 = y := by omega
    simp only [flipBits, manyBits, e1, e2, e3, e4, if_true, Nat.zero_ne_one, if_false, Nat.zero_xor, Nat.zero_add, Nat.xor_assoc, ite_mul, Nat.zero_mul, Nat.mul_add, Nat.mul_one, pow_add]
    congr 1
    split_ifs <;> ring

/-- The numbers `f 0, …, f (s − 1)` as the digits of one, with `B` bits each -/
def digits (B : ℕ) (f : ℕ → ℕ) : ℕ → ℕ
  | 0 => 0
  | s + 1 => digits B f s + f s * 2 ^ (B * s)

theorem digits_lt {s : ℕ} {f : ℕ → ℕ} (h : ∀ v < s, f v < 2 ^ B) : digits B f s < 2 ^ (B * s) := by
  induction s with
  | zero => simp [digits]
  | succ s ih =>
    have := ih fun v hv => h v (by omega)
    have top := h s (by omega)
    rw [digits, Nat.mul_succ, pow_add]
    nlinarith [Nat.mul_le_mul_right (2 ^ (B * s)) (Nat.succ_le_of_lt top)]

/-- So many sets with `k` errors have the property. -/
def setsWith (V : List ℕ) (κ : ℕ → Bool) (k : ℕ) : ℕ := (List.range (2 ^ V.length)).countP fun x => manyBits V.length x == k && κ (flipBits V x)

theorem digits_sum : ∀ {s : ℕ} {f : ℕ → ℕ}, digits B f s = ∑ k ∈ Finset.range s, f k * 2 ^ (B * k)
  | 0, _ => rfl
  | s + 1, f => by rw [digits, digits_sum, Finset.sum_range_succ]

theorem sum_count (c : ℕ) (p : ℕ → Bool) : ∀ n : ℕ, (∑ x ∈ Finset.range n, if p x = true then c else 0) = (List.range n).countP p * c
  | 0 => by simp
  | n + 1 => by
    rw [Finset.sum_range_succ, sum_count c p n, List.range_succ, List.countP_append, Nat.add_mul, List.countP_singleton]
    congr 1
    split_ifs <;> simp

/-- The digits of `weighed` are the numbers of sets. -/
theorem weighed_digits : weighed E κ V 0 = digits E (setsWith V κ) (V.length + 1) := by
  rw [weighed_sum, digits_sum]
  have each : ∀ x ∈ Finset.range (2 ^ V.length), (if κ (0 ^^^ flipBits V x) = true then 2 ^ (E * manyBits V.length x) else 0) =
      ∑ k ∈ Finset.range (V.length + 1), if (manyBits V.length x == k && κ (flipBits V x)) = true then 2 ^ (E * k) else 0 := by
    intro x _
    rw [Finset.sum_eq_single_of_mem (manyBits V.length x) (Finset.mem_range.2 (Nat.lt_succ_of_le manyBits_le)) fun k _ ne => by simp [ne.symm]]
    simp only [beq_self_eq_true, Bool.true_and, Nat.zero_xor]
  rw [Finset.sum_congr rfl each, Finset.sum_comm]
  exact Finset.sum_congr rfl fun k _ => sum_count _ _ _

theorem digits_inj {f g : ℕ → ℕ} {s : ℕ} (hf : ∀ v < s, f v < 2 ^ B) (hg : ∀ v < s, g v < 2 ^ B) (h : digits B f s = digits B g s) : ∀ v < s, f v = g v := by
  induction s with
  | zero => intro v hv; omega
  | succ s ih =>
    have f' := digits_lt fun v hv => hf v (Nat.lt_succ_of_lt hv)
    have g' := digits_lt fun v hv => hg v (Nat.lt_succ_of_lt hv)
    have low := congrArg (· % 2 ^ (B * s)) h
    have high := congrArg (· / 2 ^ (B * s)) h
    simp only [digits, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt f', Nat.mod_eq_of_lt g'] at low
    simp only [digits, Nat.add_mul_div_right _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt f', Nat.div_eq_of_lt g', Nat.zero_add] at high
    intro v hv
    rcases Nat.lt_succ_iff_lt_or_eq.1 hv with h | rfl
    · exact ih (fun v hv => hf v (Nat.lt_succ_of_lt hv)) (fun v hv => hg v (Nat.lt_succ_of_lt hv)) low v h
    · exact high

/-- **The kernel counts the sets with `0, 1, 2, …` errors.**  `W` are the columns in another order. -/
def countedIs (W : List ℕ) (N : ℕ) (counts : List ℕ) : Bool :=
  let n := W.length
  let B := (n + 2) * n + 1
  counts.all (fun a => Nat.blt a (2 ^ (n + 1))) && Nat.beq (tally B (n + 1) N W 0) (digits (n + 1) (fun k => counts.getD k 0) (n + 1))

theorem counted_right {counts : List ℕ} (perm : V.Perm W) (h : countedIs W N counts = true) : ∀ k ≤ V.length, setsWith V N.testBit k = counts.getD k 0 := by
  simp only [countedIs, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq, Nat.beq_eq] at h
  obtain ⟨small, same⟩ := h
  have len := perm.length_eq
  set n := W.length with hn
  have big : (1 + 2 ^ (n + 1)) ^ W.length < 2 ^ ((n + 2) * n + 1) := by
    have : 1 + 2 ^ (n + 1) ≤ 2 ^ (n + 2) := by rw [pow_succ 2 (n + 1)]; have := Nat.one_le_two_pow (n := n + 1); omega
    calc _ ≤ (2 ^ (n + 2)) ^ n := Nat.pow_le_pow_left this _
      _ = 2 ^ ((n + 2) * n) := (pow_mul _ _ _).symm
      _ < _ := Nat.pow_lt_pow_right (by omega) (Nat.lt_succ_self _)
  have lanes := tally_lane (N := N) (m := 0) (Nat.succ_pos ((n + 2) * n)) big
  have small' : tally ((n + 2) * n + 1) (n + 1) N W 0 < 2 ^ ((n + 2) * n + 1) := by
    have := Vec.lt_of_lanes (n := 1) (Nat.succ_pos ((n + 2) * n)) fun j hj => by rw [lanes, if_neg (by rw [pow_zero]; omega)]
    rwa [Nat.mul_one] at this
  have whole := lanes 0
  rw [lane_zero, Nat.mod_eq_of_lt small', if_pos (by simp), same, ← weighed_perm perm, weighed_digits, len] at whole
  intro k hk
  refine digits_inj (fun k _ => ?_) (fun k _ => ?_) whole.symm k (by omega)
  · refine lt_of_le_of_lt (List.countP_le_length) ?_
    rw [List.length_range, len]; exact Nat.pow_lt_pow_right (by omega) (by omega)
  · rw [List.getD_eq_getElem?_getD]
    cases e : counts[k]? with
    | none => simp
    | some a => exact small a (List.mem_of_getElem? e)
end
end LogicalQ.Noise
