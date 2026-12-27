import Batteries.Data.Nat.Bitwise
import LogicalQ.Certificate
import Mathlib.Data.Finset.Fold
import Mathlib.Data.Finset.Max
/-!
# The distance of larger codes: a search that ends early

Written by an AI agent.  Nobody has to read this file: it ends with the rule `Sheet.C_branch`, which speaks only of things from `Certificate.lean`.

A table of all errors on half of `d` qubits gets too long for codes like `⟦144, 12, 12⟧`.  Here is a shorter way.  Look for a smallest error
that no check sees and that changes a logical qubit.

* Some check is violated by the part that was already chosen.  So one of the few qubits of this check has to be chosen, too.  They are tried
  one after the other, and a qubit that was tried is forbidden from then on.
* One qubit is in at most `c` checks.  So if more than `c · k` checks are violated, then `k` more qubits are not enough.
* If no check is violated, then the search ends: the chosen part would be a smaller error of this kind, or do nothing, and then so does the rest.
* Where the code has a symmetry, one qubit of each orbit is enough for the first one.

`go` is this search.  It counts with numbers in binary, and is written with recursors, because Lean's kernel is faster with them.  It can be
cut into parts (`plan`), and each part is a theorem of its own.
-/
namespace LogicalQ
namespace Branch
open Finset

/-! ## Sets of errors

`col q` says in binary what an error on the qubit `q` does: the lowest `m` bits are the checks that see it, the others are logical operators. -/

/-- What the errors in `R` do together. -/
def val (col : ℕ → ℕ) (R : Finset ℕ) : ℕ := R.fold (· ^^^ ·) 0 col

variable {col col' : ℕ → ℕ} {N m d : ℕ} {R : Finset ℕ}

theorem val_none : val col ∅ = 0 := rfl
theorem val_insert {q : ℕ} (h : q ∉ R) : val col (insert q R) = col q ^^^ val col R := fold_insert h
theorem val_erase {q : ℕ} (h : q ∈ R) : val col R = col q ^^^ val col (R.erase q) := by
  rw [← val_insert (notMem_erase q R), insert_erase h]
theorem val_parts {A : Finset ℕ} (h : A ⊆ R) : val col R = val col A ^^^ val col (R \ A) := by
  induction A using Finset.induction_on with
  | empty => simp [val_none]
  | insert q A n ih =>
    have qR := h (mem_insert_self q A)
    rw [ih fun x k => h (mem_insert_of_mem k), val_insert n, val_erase (R := R \ A) (mem_sdiff.2 ⟨qR, n⟩), sdiff_insert]; ac_rfl
theorem val_congr (h : ∀ q ∈ R, col q = col' q) : val col R = val col' R := fold_congr h
theorem val_bit {i : ℕ} (h : ∀ q ∈ R, (col q).testBit i = false) : (val col R).testBit i = false := by
  induction R using Finset.induction_on with
  | empty => simp [val_none]
  | insert q R n ih =>
    rw [val_insert n, Nat.testBit_xor, h q (mem_insert_self q R), ih fun x k => h x (mem_insert_of_mem k)]; rfl

/-- **No error on fewer than `d` of the `N` places, that no check sees, does anything.** -/
def Tight (col : ℕ → ℕ) (N m d : ℕ) : Prop := ∀ R ⊆ range N, R.card < d → val col R % 2 ^ m = 0 → val col R = 0

theorem Tight.congr (t : Tight col N m d) (h : ∀ q < N, col q = col' q) : Tight col' N m d := fun R s c z => by
  have e : val col R = val col' R := val_congr fun q k => h q (mem_range.1 (s k))
  rw [← e] at z ⊢; exact t R s c z

/-! ## How many checks are violated? -/

/-- The number of ones in the lowest `k` bits. -/
def ones : ℕ → ℕ → ℕ
  | 0, _ => 0
  | k + 1, x => x % 2 + ones k (x / 2)
theorem ones_zero : ∀ k, ones k 0 = 0
  | 0 => rfl
  | k + 1 => by rw [ones, Nat.zero_div, ones_zero k]
theorem ones_xor : ∀ k x y, ones k (x ^^^ y) ≤ ones k x + ones k y
  | 0, _, _ => le_rfl
  | k + 1, x, y => by
    have ih := ones_xor k (x / 2) (y / 2)
    have b : (x ^^^ y) % 2 ≤ x % 2 + y % 2 := by
      have := Nat.xor_mod_two_pow (a := x) (b := y) (n := 1); rw [pow_one] at this; rw [this]
      rcases Nat.mod_two_eq_zero_or_one x with a | a <;> rcases Nat.mod_two_eq_zero_or_one y with c | c <;> rw [a, c] <;> decide
    simp only [ones, Nat.xor_div_two]; omega
theorem ones_add : ∀ a b x, ones (a + b) x = ones a x + ones b (x / 2 ^ a)
  | 0, b, x => by simp [ones]
  | a + 1, b, x => by rw [Nat.succ_add, ones, ones_add a b, ones, Nat.div_div_eq_div_mul, pow_succ', add_assoc]
theorem ones_mod : ∀ k x, ones k (x % 2 ^ k) = ones k x
  | 0, _ => rfl
  | k + 1, x => by
    rw [ones, ones, ← ones_mod k (x / 2), pow_succ', Nat.mod_mul_right_div_self, Nat.mod_mul_right_mod]
theorem ones_val {c : ℕ} (h : ∀ q ∈ R, ones m (col q) ≤ c) : ones m (val col R) ≤ c * R.card := by
  induction R using Finset.induction_on with
  | empty => simp [val_none, ones_zero]
  | insert q R n ih =>
    have := ones_xor m (col q) (val col R)
    have a := h q (mem_insert_self q R); have b := ih fun x k => h x (mem_insert_of_mem k)
    rw [val_insert n, card_insert_of_notMem n, Nat.mul_succ]; omega

/-- `j` bytes, each of them `a`. -/
def mask (a : ℕ) : ℕ → ℕ
  | 0 => 0
  | j + 1 => 2 ^ 8 * mask a j + a
/-- Neighbors are added. -/
def fold (a t x : ℕ) : ℕ := (x &&& a) + ((x >>> t) &&& a)
def bytes (j x : ℕ) : ℕ := fold (mask 15 j) 4 (fold (mask 51 j) 2 (fold (mask 85 j) 1 x))

theorem fold_byte {a t : ℕ} (h : a * 2 ^ t < 2 ^ 8) (j x : ℕ) :
    fold (mask a (j + 1)) t x = 2 ^ 8 * fold (mask a j) t (x / 2 ^ 8) + fold a t (x % 2 ^ 8) := by
  have a8 : a < 2 ^ 8 := lt_of_le_of_lt (Nat.le_mul_of_pos_right a (Nat.two_pow_pos t)) h
  have hi : ∀ i, a.testBit i = true → i + t < 8 := fun i b => by
    by_contra k
    have : 2 ^ i ≤ a := Nat.ge_two_pow_of_testBit b
    have : 2 ^ 8 ≤ a * 2 ^ t := (Nat.pow_le_pow_right (by norm_num) (not_lt.1 k)).trans (by rw [pow_add]; exact Nat.mul_le_mul_right _ this)
    omega
  have one : ∀ u, u ≤ t → (x >>> u) &&& mask a (j + 1) = 2 ^ 8 * (((x / 2 ^ 8) >>> u) &&& mask a j) + (((x % 2 ^ 8) >>> u) &&& a) := fun u l => by
    refine Nat.eq_of_testBit_eq fun i => ?_
    rw [Nat.testBit_two_pow_mul_add _ (lt_of_le_of_lt Nat.and_le_right a8), Nat.testBit_and, mask, Nat.testBit_two_pow_mul_add _ a8]
    split
    · rename_i i8
      rw [Nat.testBit_and, Nat.testBit_shiftRight, Nat.testBit_shiftRight, Nat.testBit_mod_two_pow]
      cases b : a.testBit i
      · simp
      · have := hi i b; simp [show u + i < 8 by omega]
    · rename_i i8
      rw [Nat.testBit_and, Nat.testBit_shiftRight, Nat.testBit_shiftRight, Nat.testBit_div_two_pow, show u + (i - 8) + 8 = u + i by omega]
  have z := one 0 (Nat.zero_le t); have s := one t le_rfl
  simp only [Nat.shiftRight_zero] at z
  rw [fold, z, s, fold, fold]; ring

theorem fold_less {a t x : ℕ} (h : a + a < 2 ^ 8) : fold a t x < 2 ^ 8 :=
  lt_of_le_of_lt (Nat.add_le_add Nat.and_le_right Nat.and_le_right) h

theorem bytes_right : ∀ j x, bytes j x % 255 = ones (8 * j) x % 255
  | 0, x => by simp [bytes, mask, fold, ones]
  | j + 1, x => by
    have s : bytes (j + 1) x = 2 ^ 8 * bytes j (x / 2 ^ 8) + fold 15 4 (fold 51 2 (fold 85 1 (x % 2 ^ 8))) := by
      have split : ∀ u v, v < 2 ^ 8 → (2 ^ 8 * u + v) / 2 ^ 8 = u ∧ (2 ^ 8 * u + v) % 2 ^ 8 = v := fun u v l => by omega
      rw [bytes, fold_byte (by norm_num), fold_byte (by norm_num), (split _ _ (fold_less (by norm_num))).1, (split _ _ (fold_less (by norm_num))).2,
        fold_byte (by norm_num), (split _ _ (fold_less (by norm_num))).1, (split _ _ (fold_less (by norm_num))).2, bytes]
    have b : ∀ r < 2 ^ 8, fold 15 4 (fold 51 2 (fold 85 1 r)) = ones 8 r := by decide +kernel
    rw [s, b _ (Nat.mod_lt _ (by norm_num)), ones_mod 8, Nat.mul_succ, add_comm (8 * j), ones_add]
    have := bytes_right j (x / 2 ^ 8); omega

/-! ## The search -/

/-- The numbers for the search.  `P = 2^m`; column `q` has `w` bits from `w · q` on, `W = 2^w`; the `r` qubits of check `i` are the digits to the
base `b` of the `u` bits from `u · i` on, `U = 2^u`; a qubit is in at most `c` checks; `A`, `B`, `C` are masks. -/
structure Data where
  (P w W cols r b u U adj c A B C : ℕ)

/-- `f s`, where the number `s` is computed first. -/
def first {α : Type} (s : ℕ) (f : ℕ → α) : α := Nat.rec (motive := fun _ => α) (f 0) (fun k _ => f (Nat.succ k)) s
theorem first_eq {α : Type} (s : ℕ) (f : ℕ → α) : first s f = f s := by cases s <;> rfl

/-- What an error on the qubit `q` does. -/
def look (w W cols q : ℕ) : ℕ := Nat.mod (Nat.shiftRight cols (Nat.mul w q)) W
/-- The qubits of a check.  `b` is `2 ^ i` for the check number `i`. -/
def near (u U adj b : ℕ) : ℕ := Nat.mod (Nat.div adj (Nat.pow b u)) U
/-- Is bit `q` set? -/
def has (f q : ℕ) : Bool := Nat.beq (Nat.land (Nat.shiftRight f q) 1) 1
theorem has_eq (f q : ℕ) : has f q = f.testBit q := by
  have e : has f q = Nat.beq ((f >>> q) &&& 1) 1 := rfl
  rw [e, Nat.and_one_is_mod, Nat.shiftRight_eq_div_pow, Nat.testBit_eq_decide_div_mod_eq, Bool.eq_iff_iff]; simp [Nat.beq_eq]

/-- One qubit after the other: `g v f` is asked for each one that is allowed. -/
def tries (g : ℕ → ℕ → Bool) (w W cols b v : ℕ) : ℕ → ℕ → ℕ → Bool :=
  Nat.rec (motive := fun _ => ℕ → ℕ → Bool) (fun _ _ => true) fun _ more a f =>
    first (Nat.mod a b) fun q => first (Nat.div a b) fun a' =>
      cond (has f q) (more a' f) (first (Nat.lor f (Nat.shiftLeft 1 q)) fun f' =>
        first (Nat.xor v (look w W cols q)) fun v' => cond (g v' f') (more a' f') false)

def search (P w W cols r b u U adj c A B C : ℕ) : ℕ → ℕ → ℕ → Bool :=
  Nat.rec (motive := fun _ => ℕ → ℕ → Bool) (fun v _ => cond (Nat.beq (Nat.mod v P) 0) (Nat.beq v 0) true) fun k more v f =>
    first (Nat.mod v P) fun s => cond (Nat.beq s 0) (Nat.beq v 0)
      (first (Nat.add (Nat.land s A) (Nat.land (Nat.shiftRight s 1) A)) fun x =>
       first (Nat.add (Nat.land x B) (Nat.land (Nat.shiftRight x 2) B)) fun y =>
       first (Nat.mod (Nat.add (Nat.land y C) (Nat.land (Nat.shiftRight y 4) C)) 255) fun z =>
        cond (Nat.ble z (Nat.mul c (Nat.succ k)))
          (first (near u U adj (Nat.gcd s P)) fun a => tries more w W cols b v r a f) true)

/-- The search with `k` more qubits, if the chosen ones do `v`.  The qubits in `f` are forbidden. -/
noncomputable def Data.go (t : Data) : ℕ → ℕ → ℕ → Bool := Data.rec (motive := fun _ => ℕ → ℕ → ℕ → Bool) search t

/-! ### The same with one number

`v` and `f` are the parts of one number `s = W · f + v`.  This is shorter, and there is another reason.  The kernel finds what it knows already by the
lowest 64 bits of a number.  Sets of forbidden qubits often differ only above these, and then it has to look at very many.  What the checks see
differs almost always. -/

def tries' (g : ℕ → Bool) (w W cols b : ℕ) : ℕ → ℕ → ℕ → Bool :=
  Nat.rec (motive := fun _ => ℕ → ℕ → Bool) (fun _ _ => true) fun _ more a s =>
    first (Nat.mod a b) fun q => first (Nat.div a b) fun a' => first (Nat.pow 2 (Nat.add w q)) fun e =>
      cond (Nat.beq (Nat.land s e) 0) (first (Nat.lor s e) fun s' => cond (g (Nat.xor s' (look w W cols q))) (more a' s') false) (more a' s)
def search' (P w W cols r b u U adj c A B C : ℕ) : ℕ → ℕ → Bool :=
  Nat.rec (motive := fun _ => ℕ → Bool) (fun s => cond (Nat.beq (Nat.mod s P) 0) (Nat.beq (Nat.mod s W) 0) true) fun k more s =>
    first s fun s => first (Nat.mod s P) fun v => cond (Nat.beq v 0) (Nat.beq (Nat.mod s W) 0)
      (first (Nat.add (Nat.land v A) (Nat.land (Nat.shiftRight v 1) A)) fun x =>
       first (Nat.add (Nat.land x B) (Nat.land (Nat.shiftRight x 2) B)) fun y =>
       first (Nat.mod (Nat.add (Nat.land y C) (Nat.land (Nat.shiftRight y 4) C)) 255) fun z =>
        cond (Nat.ble z (Nat.mul c (Nat.succ k)))
          (first (near u U adj (Nat.gcd v P)) fun a => tries' more w W cols b r a s) true)

/-- The search with `k` more qubits.  `v` has to fit into its place. -/
noncomputable def Data.run (t : Data) (x : ℕ × ℕ × ℕ) : Bool :=
  Nat.blt x.2.1 t.W && Data.rec (motive := fun _ => ℕ → ℕ → Bool) search' t x.1 (Nat.add (Nat.mul t.W x.2.2) x.2.1)

section
variable {w v f : ℕ} (h : v < 2 ^ w)
include h
theorem both_has (q : ℕ) : Nat.beq ((2 ^ w * f + v) &&& 2 ^ (w + q)) 0 = !has f q := by
  have b : ∀ i, ((2 ^ w * f + v) &&& 2 ^ (w + q)).testBit i = (f.testBit q && decide (w + q = i)) := fun i => by
    rw [Nat.testBit_and, Nat.testBit_two_pow]
    by_cases e : w + q = i
    · subst e; rw [Nat.testBit_two_pow_mul_add _ h, if_neg (by omega), Nat.add_sub_cancel_left]
    · simp [e]
  rw [has_eq]
  cases c : f.testBit q
  · rw [show (2 ^ w * f + v) &&& 2 ^ (w + q) = 0 from Nat.eq_of_testBit_eq fun i => by rw [b, c]; simp]; rfl
  · rw [Bool.not_true, Bool.eq_false_iff]; intro e
    have := b (w + q); rw [Nat.eq_of_beq_eq_true e, c] at this; simp at this
theorem both_add (q : ℕ) : (2 ^ w * f + v) ||| 2 ^ (w + q) = 2 ^ w * (f ||| 1 <<< q) + v := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [Nat.testBit_or, Nat.testBit_two_pow_mul_add _ h, Nat.testBit_two_pow_mul_add _ h, Nat.testBit_two_pow]
  split
  · simp [show ¬ w + q = i by omega]
  · rw [Nat.testBit_or, Nat.one_shiftLeft, Nat.testBit_two_pow, show decide (w + q = i) = decide (q = i - w) from decide_eq_decide.2 (by omega)]
theorem both_does {a : ℕ} (l : a < 2 ^ w) : (2 ^ w * f + v) ^^^ a = 2 ^ w * f + (v ^^^ a) := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [Nat.testBit_xor, Nat.testBit_two_pow_mul_add _ h, Nat.testBit_two_pow_mul_add _ (Nat.xor_lt_two_pow h l)]
  split
  · rw [Nat.testBit_xor]
  · rw [Nat.testBit_lt_two_pow (l.trans_le (Nat.pow_le_pow_right two_pos (by omega))), Bool.xor_false]
theorem both_low {m : ℕ} (l : m ≤ w) : (2 ^ w * f + v) % 2 ^ m = v % 2 ^ m := by
  obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le l
  rw [pow_add, Nat.mul_assoc, Nat.mul_add_mod]
end

theorem tries_eq {g : ℕ → ℕ → Bool} {g' : ℕ → Bool} {w cols b v : ℕ} (hg : ∀ v f, v < 2 ^ w → g' (2 ^ w * f + v) = g v f) (h : v < 2 ^ w) :
    ∀ r a f, tries' g' w (2 ^ w) cols b r a (2 ^ w * f + v) = tries g w (2 ^ w) cols b v r a f
  | 0, _, _ => rfl
  | r + 1, a, f => by
    have e : tries' g' w (2 ^ w) cols b (r + 1) a (2 ^ w * f + v) = first (a % b) fun q => first (a / b) fun a' => first (2 ^ (w + q)) fun e =>
      cond (Nat.beq ((2 ^ w * f + v) &&& e) 0) (first ((2 ^ w * f + v) ||| e) fun s' => cond (g' (s' ^^^ look w (2 ^ w) cols q))
        (tries' g' w (2 ^ w) cols b r a' s') false) (tries' g' w (2 ^ w) cols b r a' (2 ^ w * f + v)) := rfl
    have e' : tries g w (2 ^ w) cols b v (r + 1) a f = first (a % b) fun q => first (a / b) fun a' =>
      cond (has f q) (tries g w (2 ^ w) cols b v r a' f) (first (f ||| 1 <<< q) fun f' =>
        first (v ^^^ look w (2 ^ w) cols q) fun v' => cond (g v' f') (tries g w (2 ^ w) cols b v r a' f') false) := rfl
    have l : look w (2 ^ w) cols (a % b) < 2 ^ w := Nat.mod_lt _ (Nat.two_pow_pos w)
    rw [e, e']; simp only [first_eq]
    rw [both_has h, both_add h, both_does h l, hg _ _ (Nat.xor_lt_two_pow h l), tries_eq hg h r, tries_eq hg h r]
    cases has f (a % b) <;> rfl
theorem run_go {t : Data} {m : ℕ} (hP : t.P = 2 ^ m) (hW : t.W = 2 ^ t.w) (hm : m ≤ t.w) {x : ℕ × ℕ × ℕ} (h : t.run x = true) : t.go x.1 x.2.1 x.2.2 = true := by
  have all : ∀ k v f, v < 2 ^ t.w → search' t.P t.w t.W t.cols t.r t.b t.u t.U t.adj t.c t.A t.B t.C k (2 ^ t.w * f + v) = t.go k v f := by
    intro k
    induction k with
    | zero =>
      intro v f l
      change cond (Nat.beq ((2 ^ t.w * f + v) % t.P) 0) (Nat.beq ((2 ^ t.w * f + v) % t.W) 0) true = cond (Nat.beq (v % t.P) 0) (Nat.beq v 0) true
      rw [hP, hW, both_low l hm, both_low l le_rfl, Nat.mod_eq_of_lt l]
    | succ k ih =>
      intro v f l
      have e : search' t.P t.w t.W t.cols t.r t.b t.u t.U t.adj t.c t.A t.B t.C (k + 1) (2 ^ t.w * f + v) =
        first (2 ^ t.w * f + v) fun s => first (s % t.P) fun v => cond (Nat.beq v 0) (Nat.beq (s % t.W) 0)
          (first ((v &&& t.A) + ((v >>> 1) &&& t.A)) fun x => first ((x &&& t.B) + ((x >>> 2) &&& t.B)) fun y =>
            first (((y &&& t.C) + ((y >>> 4) &&& t.C)) % 255) fun z => cond (Nat.ble z (t.c * (k + 1)))
              (first (near t.u t.U t.adj (Nat.gcd v t.P)) fun a =>
                tries' (search' t.P t.w t.W t.cols t.r t.b t.u t.U t.adj t.c t.A t.B t.C k) t.w t.W t.cols t.b t.r a s) true) := rfl
      have e' : t.go (k + 1) v f = first (v % t.P) fun s => cond (Nat.beq s 0) (Nat.beq v 0)
          (first ((s &&& t.A) + ((s >>> 1) &&& t.A)) fun x => first ((x &&& t.B) + ((x >>> 2) &&& t.B)) fun y =>
            first (((y &&& t.C) + ((y >>> 4) &&& t.C)) % 255) fun z => cond (Nat.ble z (t.c * (k + 1)))
              (first (near t.u t.U t.adj (Nat.gcd s t.P)) fun a => tries (t.go k) t.w t.W t.cols t.b v t.r a f) true) := rfl
      rw [e, e']; simp only [first_eq]
      rw [hP, hW, both_low l hm, both_low l le_rfl, Nat.mod_eq_of_lt l, ← hP, ← hW]
      rw [hW] at ih ⊢; rw [tries_eq ih l]
  have h : (Nat.blt x.2.1 t.W && search' t.P t.w t.W t.cols t.r t.b t.u t.U t.adj t.c t.A t.B t.C x.1 (t.W * x.2.2 + x.2.1)) = true := h
  rw [Bool.and_eq_true, Nat.blt_eq, hW] at h
  rw [← all _ _ _ h.1, hW]; exact h.2

/-- The same, but only `t` steps: what remains to be done. -/
def split (g : ℕ → ℕ → List (ℕ × ℕ × ℕ)) (w W cols b v : ℕ) : ℕ → ℕ → ℕ → List (ℕ × ℕ × ℕ) :=
  Nat.rec (motive := fun _ => ℕ → ℕ → List (ℕ × ℕ × ℕ)) (fun _ _ => []) fun _ more a f =>
    first (Nat.mod a b) fun q => first (Nat.div a b) fun a' =>
      cond (has f q) (more a' f) (first (Nat.lor f (Nat.shiftLeft 1 q)) fun f' =>
        first (Nat.xor v (look w W cols q)) fun v' => g v' f' ++ more a' f')
def Data.plan (t : Data) : ℕ → ℕ → ℕ → ℕ → List (ℕ × ℕ × ℕ)
  | 0, k, v, f => [(k, v, f)]
  | _ + 1, 0, v, f => [(0, v, f)]
  | h + 1, k + 1, v, f => cond (Nat.beq (Nat.mod v t.P) 0) [(k + 1, v, f)]
      (split (t.plan h k) t.w t.W t.cols t.b v t.r (near t.u t.U t.adj (Nat.gcd (Nat.mod v t.P) t.P)) f)

/-- The digits of `a`. -/
def digits (b : ℕ) : ℕ → ℕ → List ℕ
  | 0, _ => []
  | r + 1, a => a % b :: digits b r (a / b)

def Data.does (t : Data) (q : ℕ) : ℕ := look t.w t.W t.cols q

/-- Do the numbers belong to the checks `h` and the logical operators `l`? -/
def Data.ok (t : Data) (N j : ℕ) (h l : List ℕ) : Bool :=
  Nat.beq t.P (2 ^ h.length) && Nat.beq t.W (2 ^ t.w) && Nat.ble h.length t.w && decide (h.length ≤ 8 * j) && Nat.beq t.A (mask 85 j) && Nat.beq t.B (mask 51 j) && Nat.beq t.C (mask 15 j) &&
  ((List.range N).all fun q => first (t.does q) fun v => Nat.beq v (column (h ++ l) q) && Nat.ble (ones h.length v) t.c) &&
  h.zipIdx.all fun p => first ((digits t.b t.r (near t.u t.U t.adj (Nat.pow 2 p.2))).foldr (fun q s => Nat.lor (Nat.shiftLeft 1 q) s) 0) fun s => Nat.beq (Nat.lor p.1 s) s

/-- What the search shows. -/
def Good (col : ℕ → ℕ) (N m k v f : ℕ) : Prop := ∀ R ⊆ range N, (∀ q ∈ R, f.testBit q = false) → R.card ≤ k → (v ^^^ val col R) % 2 ^ m = 0 →
  (∀ T ⊂ R, (v ^^^ val col T) % 2 ^ m ≠ 0) → v ^^^ val col R = 0
/-- The same, if one of the qubits in `L` is needed. -/
def Next (col : ℕ → ℕ) (N m k v : ℕ) (L : List ℕ) (f : ℕ) : Prop := ∀ R ⊆ range N, (∀ q ∈ R, f.testBit q = false) → R.card ≤ k + 1 →
  (v ^^^ val col R) % 2 ^ m = 0 → (∀ T ⊂ R, (v ^^^ val col T) % 2 ^ m ≠ 0) → (∃ q ∈ L, q ∈ R) → v ^^^ val col R = 0

theorem Good.closed {k v f : ℕ} (z : v % 2 ^ m = 0) (h : v = 0) : Good col N m k v f := fun R _ _ _ _ least => by
  rcases R.eq_empty_or_nonempty with rfl | n
  · rw [val_none, h]; rfl
  · exact absurd (by rw [val_none, Nat.xor_zero]; exact z) (least ∅ (empty_ssubset.2 n))

theorem bit_add {f q x : ℕ} : (f ||| 1 <<< q).testBit x = (f.testBit x || decide (q = x)) := by
  rw [Nat.testBit_or, Nat.one_shiftLeft, Nat.testBit_two_pow]

theorem Next.none {k v f : ℕ} : Next col N m k v [] f := fun _ _ _ _ _ _ ⟨_, h, _⟩ => absurd h List.not_mem_nil
theorem Next.skip {k v f q : ℕ} {L : List ℕ} (h : f.testBit q = true) (n : Next col N m k v L f) : Next col N m k v (q :: L) f :=
  fun R s a c z least ⟨x, i, j⟩ => n R s a c z least (by
    rcases List.mem_cons.1 i with rfl | i
    · rw [a x j] at h; cases h
    · exact ⟨x, i, j⟩)
theorem Next.take {k v f q : ℕ} {L : List ℕ} (g : Good col N m k (v ^^^ col q) (f ||| 1 <<< q)) (n : Next col N m k v L (f ||| 1 <<< q)) :
    Next col N m k v (q :: L) f := fun R s a c z least ⟨x, i, j⟩ => by
  by_cases h : q ∈ R
  · have e : ∀ T, q ∉ T → (v ^^^ col q) ^^^ val col T = v ^^^ val col (insert q T) := fun T k => by rw [val_insert k, Nat.xor_assoc]
    have eR := e _ (notMem_erase q R); rw [insert_erase h] at eR
    rw [← eR]
    refine g (R.erase q) ((erase_subset _ _).trans s) (fun y k => ?_) (by rw [card_erase_of_mem h]; omega) (by rw [eR]; exact z) fun T t => ?_
    · rw [bit_add, a y (mem_of_mem_erase k)]; simpa using (ne_of_mem_erase k).symm
    · have nT : q ∉ T := fun k => notMem_erase q R (t.1 k)
      rw [e T nT]; refine least _ ⟨insert_subset h (t.1.trans (erase_subset _ _)), fun b => t.2 fun y k => ?_⟩
      exact (mem_insert.1 (b (mem_of_mem_erase k))).resolve_left (ne_of_mem_erase k)
  · refine n R s (fun y k => ?_) c z least ⟨x, (List.mem_cons.1 i).resolve_left fun k => h (k ▸ j), j⟩
    rw [bit_add, a y k]; simpa using fun k' : q = y => h (k' ▸ k)

section
variable {t : Data} {j : ℕ} {h l : List ℕ}

theorem Data.ok_width (o : t.ok N j h l = true) : t.P = 2 ^ h.length := by
  simp only [Data.ok, Bool.and_eq_true] at o; exact Nat.eq_of_beq_eq_true o.1.1.1.1.1.1.1.1
theorem Data.ok_place (o : t.ok N j h l = true) : t.W = 2 ^ t.w ∧ h.length ≤ t.w := by
  simp only [Data.ok, Bool.and_eq_true] at o; exact ⟨Nat.eq_of_beq_eq_true o.1.1.1.1.1.1.1.2, Nat.le_of_ble_eq_true o.1.1.1.1.1.1.2⟩
theorem Data.ok_column (o : t.ok N j h l = true) {q : ℕ} (k : q < N) : t.does q = column (h ++ l) q := by
  simp only [Data.ok, Bool.and_eq_true, List.all_eq_true, List.mem_range, first_eq] at o; exact Nat.eq_of_beq_eq_true (o.1.2 q k).1
theorem Data.ok_few (o : t.ok N j h l = true) {q : ℕ} (k : q < N) : ones h.length (t.does q) ≤ t.c := by
  simp only [Data.ok, Bool.and_eq_true, List.all_eq_true, List.mem_range, first_eq] at o; exact Nat.le_of_ble_eq_true (o.1.2 q k).2
theorem Data.ok_count (o : t.ok N j h l = true) (s : ℕ) :
    ((fold t.C 4 (fold t.B 2 (fold t.A 1 (s % 2 ^ h.length)))) % 255) ≤ ones h.length s := by
  simp only [Data.ok, Bool.and_eq_true, decide_eq_true_eq] at o
  obtain ⟨⟨⟨⟨⟨⟨_, hj⟩, a⟩, b⟩, c⟩, _⟩, _⟩ := o
  rw [Nat.eq_of_beq_eq_true a, Nat.eq_of_beq_eq_true b, Nat.eq_of_beq_eq_true c]
  have e : ones (8 * j) (s % 2 ^ h.length) = ones h.length s := by
    conv_lhs => rw [show 8 * j = h.length + (8 * j - h.length) by omega, ones_add, Nat.mod_div_self, ones_zero, ones_mod]
    rfl
  exact (bytes_right j _).trans_le (e ▸ Nat.mod_le _ _)

theorem foldr_bit (L : List ℕ) (x : ℕ) : (L.foldr (fun q s => Nat.lor (Nat.shiftLeft 1 q) s) 0).testBit x = decide (x ∈ L) := by
  induction L with
  | nil => simp
  | cons q L ih =>
    change ((1 <<< q) ||| _).testBit x = _
    rw [Nat.testBit_or, ih, Nat.one_shiftLeft, Nat.testBit_two_pow, Bool.eq_iff_iff]; simp only [Bool.or_eq_true, decide_eq_true_eq, List.mem_cons]; exact or_congr_left eq_comm
theorem Data.ok_near (o : t.ok N j h l = true) {i q : ℕ} (hi : i < h.length) (k : q < N) (b : (t.does q).testBit i = true) :
    q ∈ digits t.b t.r (near t.u t.U t.adj (2 ^ i)) := by
  rw [Data.ok_column o k, column_bit, List.getD_eq_getElem _ _ (by rw [List.length_append]; omega), List.getElem_append_left hi] at b
  simp only [Data.ok, Bool.and_eq_true, List.all_eq_true, first_eq] at o
  have e := Nat.eq_of_beq_eq_true (o.2 (h[i], i) (List.mk_mem_zipIdx_iff_getElem?.2 (List.getElem?_eq_getElem hi)))
  have := congrArg (Nat.testBit · q) e
  change (h[i] ||| _).testBit q = _ at this
  rw [Nat.testBit_or, b, Bool.true_or] at this
  simpa only [foldr_bit, decide_eq_true_eq] using this.symm

theorem tries_right {g : ℕ → ℕ → Bool} {k v : ℕ} (hg : ∀ v f, g v f = true → Good t.does N m k v f) :
    ∀ r a f, tries g t.w t.W t.cols t.b v r a f = true → Next t.does N m k v (digits t.b r a) f
  | 0, _, _, _ => Next.none
  | r + 1, a, f, s => by
    have e : tries g t.w t.W t.cols t.b v (r + 1) a f = first (a % t.b) fun q => first (a / t.b) fun a' =>
      cond (has f q) (tries g t.w t.W t.cols t.b v r a' f) (first (f ||| 1 <<< q) fun f' =>
        first (v ^^^ t.does q) fun v' => cond (g v' f') (tries g t.w t.W t.cols t.b v r a' f') false) := rfl
    simp only [e, first_eq, has_eq] at s
    rw [digits]
    cases b : f.testBit (a % t.b)
    · rw [b, cond_false] at s
      cases c : g (v ^^^ t.does (a % t.b)) (f ||| 1 <<< (a % t.b))
      · rw [c, cond_false] at s; cases s
      · rw [c, cond_true] at s; exact Next.take (hg _ _ c) (tries_right hg r _ _ s)
    · rw [b, cond_true] at s; exact Next.skip b (tries_right hg r _ _ s)

/-- A violated check needs one of its qubits. -/
theorem Good.next (o : t.ok N j h l = true) {k v f : ℕ} (s : v % 2 ^ h.length ≠ 0)
    (n : Next t.does N h.length k v (digits t.b t.r (Branch.near t.u t.U t.adj (Nat.gcd (v % 2 ^ h.length) (2 ^ h.length)))) f) : Good t.does N h.length (k + 1) v f :=
  fun R r a c z least => n R r a c z least (by
    obtain ⟨i, -, e, b, -⟩ := lowest s (Nat.mod_lt _ (Nat.two_pow_pos _))
    rw [e]
    rw [Nat.testBit_mod_two_pow, Bool.and_eq_true, decide_eq_true_eq] at b
    by_contra no; push Not at no
    have x : (val t.does R).testBit i = false := val_bit fun q k => by
      by_contra y; rw [Bool.not_eq_false] at y
      exact no q (Data.ok_near o b.1 (mem_range.1 (r k)) y) k
    have y := congrArg (Nat.testBit · i) z
    simp only [Nat.testBit_mod_two_pow, Nat.testBit_xor, b.1, b.2, x, Nat.zero_testBit] at y; simp at y)

theorem go_right (o : t.ok N j h l = true) : ∀ k v f, t.go k v f = true → Good t.does N h.length k v f
  | 0, v, f, s => by
    have e : t.go 0 v f = cond (Nat.beq (v % t.P) 0) (Nat.beq v 0) true := rfl
    rw [e, Data.ok_width o] at s
    by_cases z : v % 2 ^ h.length = 0
    · rw [z] at s; exact Good.closed z (Nat.eq_of_beq_eq_true s)
    · intro R _ _ c y _
      rw [card_eq_zero.1 (Nat.le_zero.1 c), val_none, Nat.xor_zero] at y; exact absurd y z
  | k + 1, v, f, s => by
    have e : t.go (k + 1) v f = first (v % t.P) fun s => cond (Nat.beq s 0) (Nat.beq v 0)
      (first ((s &&& t.A) + ((s >>> 1) &&& t.A)) fun x => first ((x &&& t.B) + ((x >>> 2) &&& t.B)) fun y =>
       first (((y &&& t.C) + ((y >>> 4) &&& t.C)) % 255) fun z => cond (Nat.ble z (t.c * (k + 1)))
          (first (Branch.near t.u t.U t.adj (Nat.gcd s t.P)) fun a => tries (t.go k) t.w t.W t.cols t.b v t.r a f) true) := rfl
    simp only [e, first_eq, Data.ok_width o] at s
    by_cases z : v % 2 ^ h.length = 0
    · rw [z] at s; exact Good.closed z (Nat.eq_of_beq_eq_true s)
    · rw [show Nat.beq (v % 2 ^ h.length) 0 = false by rw [Bool.eq_false_iff]; exact fun y => z (Nat.eq_of_beq_eq_true y), cond_false] at s
      have c := Data.ok_count o v; simp only [fold] at c
      generalize (_ : ℕ) % 255 = x at s c
      cases b : Nat.ble x (t.c * (k + 1))
      · -- too many checks are violated
        intro R r _ cR y _
        have same : v % 2 ^ h.length = val t.does R % 2 ^ h.length := by
          rw [Nat.xor_mod_two_pow] at y; exact Nat.xor_eq_zero_iff.1 y
        have most := ones_val (m := h.length) (R := R) fun q k => Data.ok_few o (mem_range.1 (r k))
        rw [← ones_mod, ← same, ones_mod] at most
        have : t.c * R.card ≤ t.c * (k + 1) := Nat.mul_le_mul_left _ cR
        exact absurd (Nat.ble_eq_true_of_le (c.trans (most.trans this))) (by rw [b]; exact Bool.false_ne_true)
      · rw [b, cond_true] at s
        exact Good.next o z (tries_right (go_right o k) _ _ _ s)

theorem split_right {g : ℕ → ℕ → List (ℕ × ℕ × ℕ)} {k v : ℕ} (hg : ∀ v f, (∀ x ∈ g v f, Good t.does N m x.1 x.2.1 x.2.2) → Good t.does N m k v f) :
    ∀ r a f, (∀ x ∈ split g t.w t.W t.cols t.b v r a f, Good t.does N m x.1 x.2.1 x.2.2) → Next t.does N m k v (digits t.b r a) f
  | 0, _, _, _ => Next.none
  | r + 1, a, f, s => by
    have e : split g t.w t.W t.cols t.b v (r + 1) a f = first (a % t.b) fun q => first (a / t.b) fun a' =>
      cond (has f q) (split g t.w t.W t.cols t.b v r a' f) (first (f ||| 1 <<< q) fun f' =>
        first (v ^^^ t.does q) fun v' => g v' f' ++ split g t.w t.W t.cols t.b v r a' f') := rfl
    simp only [e, first_eq, has_eq] at s
    rw [digits]
    cases b : f.testBit (a % t.b)
    · rw [b, cond_false] at s
      exact Next.take (hg _ _ fun x i => s x (List.mem_append_left _ i)) (split_right hg r _ _ fun x i => s x (List.mem_append_right _ i))
    · rw [b, cond_true] at s; exact Next.skip b (split_right hg r _ _ s)

theorem plan_right (o : t.ok N j h l = true) : ∀ i k v f, (∀ x ∈ t.plan i k v f, Good t.does N h.length x.1 x.2.1 x.2.2) → Good t.does N h.length k v f
  | 0, k, v, f, s => s (k, v, f) (List.mem_singleton_self _)
  | _ + 1, 0, v, f, s => s (0, v, f) (List.mem_singleton_self _)
  | i + 1, k + 1, v, f, s => by
    rw [Data.plan, Data.ok_width o] at s
    by_cases z : v % 2 ^ h.length = 0
    · change ∀ x ∈ cond (Nat.beq (v % 2 ^ h.length) 0) _ _, _ at s
      rw [z] at s; exact s (k + 1, v, f) (List.mem_singleton_self _)
    · change ∀ x ∈ cond (Nat.beq (v % 2 ^ h.length) 0) _ (split _ _ _ _ _ _ _ (Branch.near _ _ _ (Nat.gcd (v % 2 ^ h.length) (2 ^ h.length))) _), _ at s
      rw [show Nat.beq (v % 2 ^ h.length) 0 = false by rw [Bool.eq_false_iff]; exact fun y => z (Nat.eq_of_beq_eq_true y), cond_false] at s
      exact Good.next o z (split_right (plan_right o i k) _ _ _ s)
end

/-! ## Symmetries -/

/-- The numbers `a` whose bit is set in `v`, added in binary. -/
def apply : List ℕ → ℕ → ℕ
  | [], _ => 0
  | a :: l, v => cond (Nat.beq (v % 2) 1) a 0 ^^^ apply l (v / 2)
theorem apply_even {a v : ℕ} {l : List ℕ} (h : v % 2 = 0) : apply (a :: l) v = apply l (v / 2) := by rw [apply, h]; exact Nat.zero_xor _
theorem apply_one {a v : ℕ} {l : List ℕ} (h : v % 2 = 1) : apply (a :: l) v = a ^^^ apply l (v / 2) := by rw [apply, h]; rfl
theorem apply_zero : ∀ l, apply l 0 = 0
  | [] => rfl
  | a :: l => by rw [apply_even (Nat.zero_mod 2), Nat.zero_div, apply_zero l]
theorem apply_xor : ∀ l u v, apply l (u ^^^ v) = apply l u ^^^ apply l v
  | [], _, _ => by simp [apply]
  | a :: l, u, v => by
    have b := Nat.xor_mod_two_pow (a := u) (b := v) (n := 1); rw [pow_one] at b
    rcases Nat.mod_two_eq_zero_or_one u with x | x <;> rcases Nat.mod_two_eq_zero_or_one v with y | y
    · rw [apply_even (by simp [b, x, y]), apply_even x, apply_even y, Nat.xor_div_two, apply_xor l]
    · rw [apply_one (by simp [b, x, y]), apply_even x, apply_one y, Nat.xor_div_two, apply_xor l]; ac_rfl
    · rw [apply_one (by simp [b, x, y]), apply_one x, apply_even y, Nat.xor_div_two, apply_xor l]; ac_rfl
    · rw [apply_even (by simp [b, x, y]), apply_one x, apply_one y, Nat.xor_div_two, apply_xor l,
        show a ^^^ apply l (u / 2) ^^^ (a ^^^ apply l (v / 2)) = (a ^^^ a) ^^^ (apply l (u / 2) ^^^ apply l (v / 2)) by ac_rfl, Nat.xor_self, Nat.zero_xor]
theorem apply_low {m : ℕ} : ∀ (k : ℕ) (l : List ℕ) (v : ℕ), (∀ a ∈ l.drop k, a % 2 ^ m = 0) → v % 2 ^ k = 0 → apply l v % 2 ^ m = 0
  | _, [], _, _, _ => Nat.zero_mod _
  | 0, a :: l, v, h, _ => by
    rw [apply, Nat.xor_mod_two_pow, apply_low 0 l (v / 2) (fun b i => h b (List.mem_cons_of_mem a i)) (Nat.mod_one _), Nat.xor_zero]
    cases Nat.beq (v % 2) 1
    · exact Nat.zero_mod _
    · exact h a List.mem_cons_self
  | k + 1, a :: l, v, h, z => by
    have two : v % 2 = 0 := by rw [pow_succ', Nat.mod_mul] at z; omega
    have half : v / 2 % 2 ^ k = 0 := by rw [pow_succ', Nat.mod_mul] at z; have := Nat.two_pow_pos k; omega
    rw [apply_even two]; exact apply_low k l (v / 2) h half

/-- The qubits move to other places, and what the errors do changes with them, by two matrices. -/
structure Move where
  (there back A B : List ℕ)
def Move.ok (g : Move) (col col' : ℕ → ℕ) (N m : ℕ) : Bool :=
  ((List.range N).all fun q => first (g.there.getD q 0) fun p => Nat.blt p N && Nat.beq (g.back.getD p 0) q &&
    Nat.beq (apply g.A (col q)) (col' p) && Nat.beq (apply g.B (col' p)) (col q)) && (g.A.drop m).all fun a => Nat.beq (a % 2 ^ m) 0

theorem Move.right {g : Move} (o : g.ok col col' N m = true) (s : R ⊆ range N) : ∃ R' ⊆ range N, R'.card = R.card ∧
    (∀ q ∈ R, g.there.getD q 0 ∈ R') ∧ (∀ p ∈ R', ∃ q ∈ R, g.there.getD q 0 = p) ∧ (val col R % 2 ^ m = 0 → val col' R' % 2 ^ m = 0) ∧
    (val col' R' = 0 → val col R = 0) := by
  simp only [Move.ok, Bool.and_eq_true, List.all_eq_true, List.mem_range, first_eq] at o
  obtain ⟨o, low⟩ := o
  have inj : Set.InjOn (fun q => g.there.getD q 0) (range N : Finset ℕ) := fun x hx y hy e => by
    have a := Nat.eq_of_beq_eq_true (o x (mem_range.1 hx)).1.1.2; have b := Nat.eq_of_beq_eq_true (o y (mem_range.1 hy)).1.1.2
    dsimp only at e; rw [← a, ← b, e]
  have v : ∀ T ⊆ range N, val col' (T.image fun q => g.there.getD q 0) = apply g.A (val col T) ∧
      apply g.B (val col' (T.image fun q => g.there.getD q 0)) = val col T := by
    intro T
    induction T using Finset.induction_on with
    | empty => intro _; simp [val_none, apply_zero]
    | insert q T n ih =>
      intro s
      have qN := s (mem_insert_self q T); have ih := ih fun x k => s (mem_insert_of_mem k)
      have fresh : g.there.getD q 0 ∉ T.image fun q => g.there.getD q 0 := fun k => by
        obtain ⟨x, i, e⟩ := mem_image.1 k; exact n (inj (s (mem_insert_of_mem i)) qN e ▸ i)
      have := o q (mem_range.1 qN)
      rw [image_insert, val_insert fresh, val_insert n, apply_xor, apply_xor, ih.2, ← ih.1, Nat.eq_of_beq_eq_true this.1.2, Nat.eq_of_beq_eq_true this.2]
      exact ⟨rfl, rfl⟩
  refine ⟨R.image fun q => g.there.getD q 0, fun p k => ?_, card_image_of_injOn (inj.mono (by exact_mod_cast s)), fun q k => mem_image_of_mem _ k,
    fun p k => mem_image.1 k, fun z => ?_, fun z => ?_⟩
  · obtain ⟨q, i, rfl⟩ := mem_image.1 k
    exact mem_range.2 (by simpa [Nat.blt_eq] using (o q (mem_range.1 (s i))).1.1.1)
  · rw [(v R s).1]; exact apply_low m _ _ (fun a i => Nat.eq_of_beq_eq_true (low a i)) z
  · rw [← (v R s).2, z, apply_zero]

/-- X errors and Z errors of many codes are the same up to the places. -/
theorem Tight.move {g : Move} (t : Tight col' N m d) (o : g.ok col col' N m = true) : Tight col N m d := fun R s c z => by
  obtain ⟨R', s', c', _, _, a, b⟩ := g.right o s; exact b (t R' s' (c' ▸ c) (a z))

/-- A smallest error has no part that no check sees. -/
theorem Tight.least (h : ∀ R ⊆ range N, R.Nonempty → R.card < d → val col R % 2 ^ m = 0 →
    (∀ S ⊆ range N, S.card < R.card → val col S % 2 ^ m = 0 → val col S = 0) → val col R = 0) : Tight col N m d := by
  have : ∀ c, ∀ R ⊆ range N, R.card = c → R.card < d → val col R % 2 ^ m = 0 → val col R = 0 := by
    intro c
    induction c using Nat.strong_induction_on with
    | _ c ih =>
      intro R s e l z
      rcases R.eq_empty_or_nonempty with rfl | n
      · rfl
      · exact h R s n l z fun S sS cS zS => ih S.card (e ▸ cS) S sS rfl (cS.trans l) zS
  exact fun R s l z => this _ R s rfl l z

/-- With `lab q` for the orbit of `q`, and for each orbit a first qubit and the forbidden ones: is all of this right? -/
def orbits (gens : List Move) (lab : List ℕ) (starts : List (ℕ × ℕ)) (N : ℕ) : Bool :=
  (List.range N).all fun q => first (lab.getD q 0) fun o => Nat.blt o starts.length &&
    (Nat.beq (starts.getD o (0, 0)).1 q || gens.any fun g => Nat.blt (g.there.getD q 0) q) &&
    (gens.all fun g => Nat.beq (lab.getD (g.there.getD q 0) 0) o) &&
    starts.zipIdx.all fun p => !has p.1.2 q || Nat.beq q p.1.1 || Nat.blt o p.2

theorem Tight.search {gens : List Move} {lab : List ℕ} {starts : List (ℕ × ℕ)} (hg : (gens.all fun g => g.ok col col N m) = true)
    (ho : orbits gens lab starts N = true) (good : ∀ p ∈ starts, Good col N m (d - 2) (col p.1) p.2) : Tight col N m d := by
  simp only [List.all_eq_true] at hg
  simp only [orbits, List.all_eq_true, List.mem_range, first_eq, Bool.and_eq_true, Bool.or_eq_true, List.any_eq_true, Bool.not_eq_true', has_eq] at ho
  -- the qubit `q` can be moved to the first one of its orbit
  have move : ∀ q < N, ∀ R ⊆ range N, q ∈ R → val col R % 2 ^ m = 0 → ∃ R' ⊆ range N, R'.card = R.card ∧ (starts.getD (lab.getD q 0) (0, 0)).1 ∈ R' ∧
      (∀ p ∈ R', ∃ x ∈ R, lab.getD x 0 = lab.getD p 0) ∧ val col R' % 2 ^ m = 0 ∧ (val col R' = 0 → val col R = 0) := by
    intro q
    induction q using Nat.strong_induction_on with
    | _ q ih =>
      intro l R s i z
      rcases (ho q l).1.1.2 with e | ⟨g, k, e⟩
      · exact ⟨R, s, rfl, by rw [Nat.eq_of_beq_eq_true e]; exact i, fun p k => ⟨p, k, rfl⟩, z, id⟩
      · obtain ⟨R₁, s₁, c₁, a₁, b₁, z₁, v₁⟩ := g.right (hg g k) s
        have less : g.there.getD q 0 < q := by simpa [Nat.blt_eq] using e
        obtain ⟨R₂, s₂, c₂, a₂, b₂, z₂, v₂⟩ := ih _ less (less.trans l) R₁ s₁ (a₁ q i) (z₁ z)
        rw [Nat.eq_of_beq_eq_true ((ho q l).1.2 g k)] at a₂
        refine ⟨R₂, s₂, c₂.trans c₁, a₂, fun p k' => ?_, z₂, fun h => v₁ (v₂ h)⟩
        obtain ⟨x, hx, ex⟩ := b₂ p k'; obtain ⟨y, hy, ey⟩ := b₁ x hx
        exact ⟨y, hy, by rw [← ex, ← ey]; exact (Nat.eq_of_beq_eq_true ((ho y (mem_range.1 (s hy))).1.2 g k)).symm⟩
  refine Tight.least fun R s n c z small => ?_
  obtain ⟨q, i, least⟩ := exists_min_image R (fun q => lab.getD q 0) n
  obtain ⟨R', s', c', a, b, z', v⟩ := move q (mem_range.1 (s i)) R s i z
  refine v ?_
  -- a part that no check sees does nothing, and then the rest is a smaller error
  by_cases part : ∃ S ⊂ R', S.Nonempty ∧ val col S % 2 ^ m = 0
  · obtain ⟨S, t, n, w⟩ := part
    have e := val_parts (col := col) t.1
    have w' : val col (R' \ S) % 2 ^ m = 0 := by rw [e, Nat.xor_mod_two_pow, w, Nat.zero_xor] at z'; exact z'
    rw [e, small S (t.1.trans s') (c' ▸ card_lt_card t) w, small (R' \ S) (sdiff_subset.trans s') (by
      rw [← c', card_sdiff_of_subset t.1]; have := card_pos.2 n; have := card_le_card t.1; omega) w']; rfl
  · push Not at part
    set o := lab.getD q 0 with ho'
    set p := starts.getD o (0, 0) with hp
    have pN := mem_range.1 (s' a)
    have len : o < starts.length := by simpa [Nat.blt_eq] using (ho q (mem_range.1 (s i))).1.1.1
    have pm : p ∈ starts := by rw [hp, List.getD_eq_getElem _ _ len]; exact List.getElem_mem len
    have pi : (p, o) ∈ starts.zipIdx := List.mk_mem_zipIdx_iff_getElem?.2 (by rw [hp, List.getD_eq_getElem _ _ len]; exact List.getElem?_eq_getElem len)
    have e := val_erase (col := col) a
    rw [e]
    refine good p pm (R'.erase p.1) ((erase_subset _ _).trans s') (fun x k => ?_) (by rw [card_erase_of_mem a]; omega) (by rw [← e]; exact z') fun T t => ?_
    · have xR := mem_of_mem_erase k
      rcases (ho x (mem_range.1 (s' xR))).2 (p, o) pi with (y | y) | y
      · exact y
      · exact absurd (Nat.eq_of_beq_eq_true y) (ne_of_mem_erase k)
      · obtain ⟨w, hw, ew⟩ := b x xR
        have := least w hw; rw [ew] at this
        have : lab.getD x 0 < o := by simpa [Nat.blt_eq] using y
        omega
    · have nT : p.1 ∉ T := fun k => notMem_erase _ _ (t.1 k)
      rw [← val_insert nT]
      refine part _ ⟨insert_subset a (t.1.trans (erase_subset _ _)), fun h => t.2 fun y k => ?_⟩ (insert_nonempty _ _)
      exact (mem_insert.1 (h (mem_of_mem_erase k))).resolve_left (ne_of_mem_erase k)

/-- If the search ends well in each part of the plan, then the distance is right. -/
theorem Tight.parts {t : Data} {j : ℕ} {h l : List ℕ} {gens : List Move} {lab : List ℕ} {starts : List (ℕ × ℕ)} (i : ℕ) (o : t.ok N j h l = true)
    (hg : (gens.all fun g => g.ok t.does t.does N h.length) = true) (ho : orbits gens lab starts N = true)
    (f : ((starts.flatMap fun p => t.plan i (d - 2) (t.does p.1) p.2).all t.run) = true) :
    Tight (column (h ++ l)) N h.length d := by
  simp only [List.all_eq_true, List.mem_flatMap] at f
  exact (Tight.search hg ho fun p k => plan_right o i _ _ _ fun x m => go_right o _ _ _ (run_go (Data.ok_width o) (Data.ok_place o).1 (Data.ok_place o).2 (f x ⟨p, k, m⟩))).congr fun q k => Data.ok_column o k
/-- A long list, one part after the other. -/
theorem cut {α : Type} {l : List α} {p : α → Bool} (a b c : ℕ) (e : a + b = c) (x : ((l.drop a).take b).all p = true)
    (y : (l.drop c).all p = true) : (l.drop a).all p = true := by
  rw [← List.take_append_drop b (l.drop a), List.all_append, x, List.drop_drop, e, y]; rfl
end Branch

/-! ## The code -/
namespace Sheet
open Branch Finset
variable {n k : ℕ} {c : Sheet n k}

theorem total_val (l : List ℕ) (e : ℕ) : ∀ k, total (touch l e) k = val (column l) ((range k).filter fun q => e.testBit q = true)
  | 0 => rfl
  | k + 1 => by
    rw [total, total_val l e k, range_add_one, filter_insert, touch]
    by_cases h : e.testBit k = true
    · rw [if_pos h, if_pos h, val_insert (by simp)]
    · rw [if_neg h, if_neg h, Nat.zero_xor]

theorem apply_odd {e : ℕ} : ∀ {l : List ℕ}, (∀ a ∈ l, odd n (a &&& e) = false) → ∀ v, odd n (apply l v &&& e) = false
  | [], _, _ => by simp [apply, odd_zero]
  | a :: l, h, v => by
    rw [apply, Nat.and_xor_distrib_right, odd_xor, apply_odd (fun b i => h b (List.mem_cons_of_mem a i))]
    cases Nat.beq (v % 2) 1
    · simp [odd_zero]
    · simpa using h a List.mem_cons_self

/-- One of the two kinds of errors.  The search may use products `u` of the checks `s`, too. -/
theorem one_kind {d e : ℕ} {h l s u : List ℕ} (t : Tight (column (h ++ l)) n h.length d) (hs : h = u.map (apply s))
    (small : ((range n).filter fun q => e.testBit q = true).card < d) (z : ∀ a ∈ s, odd n (a &&& e) = false) {p : ℕ} (hp : p ∈ l) :
    odd n (p &&& e) = false := by
  have row : ∀ i, (val (column (h ++ l)) ((range n).filter fun q => e.testBit q = true)).testBit i = odd n ((h ++ l).getD i 0 &&& e) := fun i => by
    rw [← total_val, touch_bit]
  have v := t _ (filter_subset _ _) small (by
    refine Nat.eq_of_testBit_eq fun i => ?_
    rw [Nat.testBit_mod_two_pow, row, Nat.zero_testBit]
    by_cases k : i < h.length
    · have m : (h ++ l).getD i 0 ∈ h := by
        rw [List.getD_eq_getElem _ _ (by rw [List.length_append]; omega), List.getElem_append_left k]; exact List.getElem_mem k
      rw [hs] at m; obtain ⟨a, _, e'⟩ := List.mem_map.1 m
      rw [hs, ← e', apply_odd z, Bool.and_false]
    · simp [k])
  obtain ⟨i, k, e'⟩ := List.getElem_of_mem (List.mem_append_right h hp)
  have := row i; rw [v, Nat.zero_testBit, List.getD_eq_getElem _ _ k, e'] at this; exact this.symm

/-- C-branch: every check has only X or only Z, and for each kind of errors the search has ended well. -/
theorem C_branch {d : ℕ} (h l u h' l' u' : List ℕ) (pure : (c.S.all fun s => s.x == 0 || s.z == 0) = true)
    (f : (h == u.map (apply (c.S.map (·.z.toNat))) && h' == u'.map (apply (c.S.map (·.x.toNat))) &&
      c.logical.all fun p => (p.z.toNat == 0 || l.contains p.z.toNat) && (p.x.toNat == 0 || l'.contains p.x.toNat)) = true)
    (tx : Tight (column (h ++ l)) n h.length d) (tz : Tight (column (h' ++ l')) n h'.length d) : c.Far d := by
  intro w hw hs p hp
  simp only [Bool.and_eq_true, beq_iff_eq, List.all_eq_true, Bool.or_eq_true, List.contains_iff_mem] at f pure
  obtain ⟨⟨eh, eh'⟩, log⟩ := f
  have half : ∀ s ∈ c.S, meet s.z w.x = false ∧ meet s.x w.z = false := by
    intro s m; have a := hs s m; rw [Word.comm, beq_iff_eq, meet_swap w.z] at a
    rcases pure s m with e | e
    · rw [e, meet_none] at a ⊢; exact ⟨a, rfl⟩
    · rw [e, meet_none] at a ⊢; exact ⟨rfl, a.symm⟩
  have less : ∀ e : BitVec n, (∀ q : ℕ, e.toNat.testBit q = true → w.x.toNat.testBit q = true ∨ w.z.toNat.testBit q = true) →
      ((range n).filter fun q => e.toNat.testBit q = true).card < d := fun e a => by
    refine lt_of_le_of_lt ?_ hw
    rw [weight_eq, ← card_map Fin.valEmbedding]
    refine card_le_card fun q m => ?_
    obtain ⟨l, b⟩ := mem_filter.1 m
    exact mem_map.2 ⟨⟨q, mem_range.1 l⟩, by simpa [places] using a q b, rfl⟩
  have x : meet p.z w.x = false := by
    rw [meet_eq, BitVec.toNat_and]
    rcases (log p hp).1 with e | e
    · rw [e]; simp [odd_zero]
    · refine one_kind tx eh (less w.x fun q => .inl) (fun a m => ?_) e
      obtain ⟨s, i, rfl⟩ := List.mem_map.1 m; have := (half s i).1; rwa [meet_eq, BitVec.toNat_and] at this
  have z : meet p.x w.z = false := by
    rw [meet_eq, BitVec.toNat_and]
    rcases (log p hp).2 with e | e
    · rw [e]; simp [odd_zero]
    · refine one_kind tz eh' (less w.z fun q => .inr) (fun a m => ?_) e
      obtain ⟨s, i, rfl⟩ := List.mem_map.1 m; have := (half s i).2; rwa [meet_eq, BitVec.toNat_and] at this
  rw [Word.comm, meet_swap w.z, x, z]; rfl
end Sheet
end LogicalQ
