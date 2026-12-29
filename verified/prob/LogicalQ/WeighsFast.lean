import LogicalQ.StepsSum
/-!
# The edges of a large circuit, for the kernel

`Weighs.fits` and `Weighs.sharp` go through all errors for each edge.  Here the kernel splits the edges into halves, again and again, and takes along only the errors with
one of them.  What an error flips comes from one large number that holds all edges.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise.Back (now now_is)
namespace Weighs
variable {w : Weighs} {den k : ℕ} {M : Noise.Shares}

/-! ## The weights -/

/-- The errors with one of the edges in `m` -/
def only (m : ℕ) (M : Noise.Shares) : Noise.Shares := (M.map fun r => r.filter fun a => !Nat.beq (a.1 &&& m) 0).filter fun r => !r.isEmpty

theorem products_only {i m : ℕ} (hm : m.testBit i = true) : products den i (only m M) = products den i M := by
  have row (r : List (ℕ × ℕ)) : ((r.filter fun a => !Nat.beq (a.1 &&& m) 0).map fun a => if a.1.testBit i then a.2 else 0).sum = (r.map fun a => if a.1.testBit i then a.2 else 0).sum := by
    induction r with
    | nil => rfl
    | cons a r ih =>
      rw [List.filter_cons]
      split
      · rw [List.map_cons, List.sum_cons, ih, List.map_cons, List.sum_cons]
      · rename_i h
        have none : a.1.testBit i = false := by
          have := congrArg (·.testBit i) (by simpa using h : a.1 &&& m = 0)
          simpa [hm] using this
        rw [ih, List.map_cons, List.sum_cons, none]; simp
  induction M with
  | nil => rfl
  | cons r M ih =>
    have step (r : List (ℕ × ℕ)) (M : Noise.Shares) : products den i (r :: M) = if (r.map fun a => if a.1.testBit i then a.2 else 0).sum = 0 then products den i M else
      ((den - 2 * (r.map fun a => if a.1.testBit i then a.2 else 0).sum) * (products den i M).1, den * (products den i M).2) := rfl
    rw [step, ← row, ← ih]
    unfold only
    rw [List.map_cons, List.filter_cons]
    split
    · rw [step]
    · rename_i h
      rw [(by simpa using h : (r.filter fun a => !Nat.beq (a.1 &&& m) 0) = [])]; simp

/-- The edges `lo`, …, `lo + 2^d − 1`; `l` has the weights from `lo` on. -/
def sharpIn (den k : ℕ) : (d lo : ℕ) → Noise.Shares → List ℕ → Bool
  | 0, lo, M, l => match l with
    | [] => true
    | a :: _ => let x := products den lo M; rounded k a (x.2 - x.1) (2 * x.2)
  | d + 1, lo, M, l => sharpIn den k d lo (only ((2 ^ 2 ^ d - 1) <<< lo) M) (l.take (2 ^ d)) && sharpIn den k d (lo + 2 ^ d) (only ((2 ^ 2 ^ d - 1) <<< (lo + 2 ^ d)) M) (l.drop (2 ^ d))
/-- The edges with the numbers `j·2^d`, …, `(j + 1)·2^d − 1` -/
def sharpAt (den : ℕ) (M : Noise.Shares) (k : ℕ) (l : List ℕ) (d j : ℕ) : Bool := sharpIn den k d (j * 2 ^ d) (only ((2 ^ 2 ^ d - 1) <<< (j * 2 ^ d)) M) ((l.drop (j * 2 ^ d)).take (2 ^ d))

theorem sharpIn_right : ∀ {d lo : ℕ} {M : Noise.Shares} {l : List ℕ}, sharpIn den k d lo M l = true → ∀ i a, i < 2 ^ d → l[i]? = some a →
    rounded k a ((products den (lo + i) M).2 - (products den (lo + i) M).1) (2 * (products den (lo + i) M).2) = true
  | 0, lo, M, l, h, i, a, hi, ha => by
    obtain rfl : i = 0 := by simpa using hi
    cases l with
    | nil => cases ha
    | cons b l => cases ha; exact h
  | d + 1, lo, M, l, h, i, a, hi, ha => by
    have inside (from' j : ℕ) (hj : j < 2 ^ d) : ((2 ^ 2 ^ d - 1) <<< from').testBit (from' + j) = true := by
      rw [Nat.testBit_shiftLeft, Nat.testBit_two_pow_sub_one]; simp [hj]
    rw [sharpIn, Bool.and_eq_true] at h
    rw [pow_succ] at hi
    by_cases low : i < 2 ^ d
    · have := sharpIn_right h.1 i a low (by rw [List.getElem?_take, if_pos low, ha])
      rwa [products_only (inside _ _ low)] at this
    · have := sharpIn_right h.2 (i - 2 ^ d) a (by omega) (by rw [List.getElem?_drop, show 2 ^ d + (i - 2 ^ d) = i by omega, ha])
      rwa [products_only (inside _ _ (by omega)), show lo + 2 ^ d + (i - 2 ^ d) = lo + i by omega] at this

/-- **All weights**, `2^d` edges at a time -/
theorem sharp_of (d : ℕ) {l : List ℕ} (h : ∀ j < l.length / 2 ^ d + 1, sharpAt den M k l d j = true) : sharp den M k l = true := by
  refine List.all_eq_true.2 fun e he => ?_
  obtain ⟨a, i⟩ := e
  have hi := List.mem_zipIdx_iff_getElem?.1 he
  have pos : 0 < 2 ^ d := Nat.two_pow_pos d
  have low := Nat.mod_lt i pos
  have split := Nat.div_add_mod' i (2 ^ d)
  have less : i < l.length := (List.getElem?_eq_some_iff.1 hi).1
  have := sharpIn_right (h (i / 2 ^ d) (Nat.lt_succ_of_le (Nat.div_le_div_right less.le))) (i % 2 ^ d) a low (by
    rw [List.getElem?_take, if_pos low, List.getElem?_drop, split, hi])
  rw [products_only (by rw [Nat.testBit_shiftLeft, Nat.testBit_two_pow_sub_one]; simp [low]), split] at this
  exact this

/-! ## The edges -/

/-- These numbers, with `b` bits each, in one number -/
def packed (b : ℕ) : List ℕ → ℕ
  | [] => 0
  | v :: l => v ||| packed b l <<< b
/-- The XOR of the numbers in `E` whose bits are in `m`, one bit after the other.  `none`: `m` has more bits than this. -/
def pick (b E : ℕ) : ℕ → ℕ → ℕ → Option ℕ
  | 0, _, _ => none
  | n + 1, m, v => if m = 0 then some v else pick b E n (m ^^^ 1 <<< m.log2) (v ^^^ Noise.got b E m.log2)

theorem got_packed {b : ℕ} : ∀ {l : List ℕ}, (∀ v ∈ l, v < 2 ^ b) → ∀ i, Noise.got b (packed b l) i = l.getD i 0
  | [], _, i => by simp [packed, Noise.got]
  | v :: l, h, i => by
    rw [List.forall_mem_cons] at h
    refine Nat.eq_of_testBit_eq fun j => ?_
    have high : b ≤ j → v.testBit j = false := fun hj => Nat.testBit_lt_two_pow (h.1.trans_le (Nat.pow_le_pow_right (by decide) hj))
    rw [Noise.testBit_got, packed, Nat.testBit_or, Nat.testBit_shiftLeft]
    cases i with
    | zero =>
      rw [List.getD_cons_zero, Nat.zero_mul, Nat.zero_add]
      by_cases hj : j < b
      · simp [hj]
      · simp [hj, high (by omega)]
    | succ i =>
      rw [List.getD_cons_succ, ← got_packed h.2 i, Noise.testBit_got, Nat.succ_mul]
      have big : v.testBit (i * b + b + j) = false := Nat.testBit_lt_two_pow (h.1.trans_le (Nat.pow_le_pow_right (by decide) (by omega)))
      rw [big, Bool.false_or, show i * b + b + j - b = i * b + j by omega, decide_eq_true (show i * b + b + j ≥ b by omega), Bool.true_and]

/-- What the numbers whose bits are in `m` flip together. -/
private def all (l : List ℕ) (o m : ℕ) : ℕ := ((l.zipIdx o).map fun e => if m.testBit e.2 then e.1 else 0).foldr (· ^^^ ·) 0
private theorem all_xor (m m' : ℕ) : ∀ (l : List ℕ) (o : ℕ), all l o (m ^^^ m') = all l o m ^^^ all l o m'
  | [], _ => by simp [all]
  | v :: l, o => by
    show (if (m ^^^ m').testBit o then v else 0) ^^^ all l (o + 1) (m ^^^ m') = ((if m.testBit o then v else 0) ^^^ all l (o + 1) m) ^^^ ((if m'.testBit o then v else 0) ^^^ all l (o + 1) m')
    rw [all_xor m m' l, Nat.testBit_xor]
    have key : ∀ x y : ℕ, (if (m.testBit o ^^ m'.testBit o) then v else 0) ^^^ (x ^^^ y) = ((if m.testBit o then v else 0) ^^^ x) ^^^ ((if m'.testBit o then v else 0) ^^^ y) := fun x y => by
      refine Nat.eq_of_testBit_eq fun i => ?_
      cases m.testBit o <;> cases m'.testBit o <;> simp <;> cases v.testBit i <;> cases x.testBit i <;> cases y.testBit i <;> rfl
    exact key _ _
private theorem all_none (m : ℕ) : ∀ (l : List ℕ) (o : ℕ), (∀ j < l.length, m.testBit (o + j) = false) → all l o m = 0
  | [], _, _ => rfl
  | v :: l, o, h => by
    show (if m.testBit o then v else 0) ^^^ all l (o + 1) m = 0
    rw [all_none m l (o + 1) fun j hj => by rw [show o + 1 + j = o + (j + 1) by omega]; exact h (j + 1) (by simpa using hj), (by simpa using h 0 (by simp) : m.testBit o = false)]; simp
private theorem all_one : ∀ (l : List ℕ) (o i : ℕ), all l o (1 <<< (o + i)) = l.getD i 0
  | [], _, _ => by simp [all]
  | v :: l, o, 0 => by
    show (if (1 <<< o).testBit o then v else 0) ^^^ all l (o + 1) (1 <<< o) = v
    rw [all_none _ l (o + 1) fun j _ => by rw [Nat.one_shiftLeft, Nat.testBit_two_pow]; simp; omega, Nat.one_shiftLeft, Nat.testBit_two_pow]; simp
  | v :: l, o, i + 1 => by
    show (if (1 <<< (o + (i + 1))).testBit o then v else 0) ^^^ all l (o + 1) (1 <<< (o + (i + 1))) = _
    rw [show o + (i + 1) = o + 1 + i by omega, all_one l (o + 1) i, Nat.one_shiftLeft, Nat.testBit_two_pow, decide_eq_false (by omega), List.getD_cons_succ]; simp

theorem pick_right {b E : ℕ} {l : List ℕ} (hE : ∀ i, Noise.got b E i = l.getD i 0) : ∀ {n m v r : ℕ}, pick b E n m v = some r → v ^^^ all l 0 m = r
  | 0, _, _, _, h => by cases h
  | n + 1, m, v, r, h => by
    rw [pick] at h
    split at h
    · rename_i z; cases h; rw [z, all_none 0 l 0 fun j _ => Nat.zero_testBit _, Nat.xor_zero]
    · rw [← pick_right hE h, all_xor, hE, ← all_one l 0 m.log2, Nat.zero_add]
      rw [Nat.xor_assoc, Nat.xor_comm (all l 0 m), ← Nat.xor_assoc (all l 0 (1 <<< m.log2)), Nat.xor_self, Nat.zero_xor]

/-- `Weighs.fits`, where the kernel looks only at the edges of each error.  An edge flips less than `2^b`. -/
def quick (w : Weighs) (den D b : ℕ) (W M : Noise.Shares) : Bool :=
  let l := w.graph.map fun g => g.dets ||| g.obs <<< D
  (Nat.blt 0 den && decide (w.within W = M) && l.all (Nat.blt · (2 ^ b))) && ((decide (W.length = w.split.length) && now (packed b l) fun E =>
    (W.zip w.split).all fun r => decide (r.1.length = r.2.length) && (r.1.zip r.2).all fun x => decide (pick b E 64 x.2 0 = some x.1.1)) &&
  M.all fun r => Nat.ble (2 * (r.map (·.2)).sum) den)
theorem fits_of {D : ℕ} (b : ℕ) {W : Noise.Shares} (h : w.quick den D b W M = true) : w.fits den D W M = true := by
  simp only [quick, now_is, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, Nat.blt_eq] at h
  obtain ⟨⟨⟨h1, h2⟩, h3⟩, ⟨h4, h5⟩, h6⟩ := h
  simp only [fits, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq, Nat.blt_eq]
  refine ⟨⟨⟨h1, h2⟩, h4, fun r hr => ⟨(h5 r hr).1, fun x hx => ?_⟩⟩, h6⟩
  have := pick_right (got_packed h3) ((h5 r hr).2 x hx)
  rw [Nat.zero_xor] at this
  rw [← this, all, flips, List.zipIdx_map, List.map_map]; rfl
end Weighs
end LogicalQ
