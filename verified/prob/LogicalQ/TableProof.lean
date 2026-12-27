import LogicalQ.Tables
/-!
# Matrices, computed quickly

`Tables.lean` says for each sign what every entry is.  Here the same matrices are computed row by row, each row as one number, and it is proved
that this gives the same.  For a formula such as `a ⊗ 1 + b`, Python writes the value of every part, and one rule for each sign compares it.

Nobody has to read this file.
-/
namespace LogicalQ.Table

/-! ## Rows as numbers -/

theorem digits_eq {f : ℕ → Bool} {x c : ℕ} (h : ∀ j < c, f j = x.testBit j) (s : x < 2 ^ c) : digits f c = x := by
  refine Nat.eq_of_testBit_eq fun j => ?_
  rw [digits_at]
  by_cases l : j < c
  · simp [l, h j l]
  · simp [l, Nat.testBit_lt_two_pow (s.trans_le (Nat.pow_le_pow_right two_pos (not_lt.1 l)))]
theorem of_eq {r c : ℕ} {f : ℕ → ℕ → Bool} {g : ℕ → ℕ} (h : ∀ i < r, ∀ j < c, f i j = (g i).testBit j) (s : ∀ i < r, g i < 2 ^ c) :
    of r c f = ⟨c, (List.range r).map g⟩ := by
  rw [of]; congr 1
  exact List.map_congr_left fun i m => digits_eq (h i (List.mem_range.1 m)) (s i (List.mem_range.1 m))
theorem rows_eq (l : List ℕ) : (List.range l.length).map (fun i => l.getD i 0) = l := by
  refine List.ext_getElem (by simp) fun i a b => ?_
  rw [List.getElem_map, List.getElem_range, List.getD_eq_getElem _ _ b]
theorem map_rows {α : Type} (l : List ℕ) (f : ℕ → α) : (List.range l.length).map (fun i => f (l.getD i 0)) = l.map f := by
  conv_rhs => rw [← rows_eq l, List.map_map]
  rfl

/-! ## One rule for each sign

`a` and `b` are the values of the parts.  The last argument is a computation. -/

theorem C_one {n : ℕ} {R : List ℕ} (h : ((List.range n).map fun i => 2 ^ i) = R) : one n = ⟨n, R⟩ := by
  rw [one, of_eq (g := fun i => 2 ^ i) (fun i _ j _ => by rw [Nat.testBit_two_pow]) fun i l => Nat.pow_lt_pow_right (by norm_num) l, h]
theorem C_shift {n : ℕ} {R : List ℕ} (h : ((List.range n).map fun i => 2 ^ ((i + 1) % n)) = R) : shift n = ⟨n, R⟩ := by
  rw [shift, of_eq (g := fun i => 2 ^ ((i + 1) % n)) (fun i _ j _ => by rw [Nat.testBit_two_pow]; exact decide_eq_decide.2 eq_comm)
    fun i l => Nat.pow_lt_pow_right (by norm_num) (Nat.mod_lt _ (by omega)), h]

/-- Are all rows on the first `c` places? -/
def fits (l : List ℕ) (c : ℕ) : Bool := l.all fun a => Nat.blt a (Nat.pow 2 c)
theorem fits_right {l : List ℕ} {c : ℕ} (h : fits l c = true) : ∀ a ∈ l, a < 2 ^ c := fun a m => by
  simp only [fits, List.all_eq_true] at h; exact Nat.blt_eq.mp (h a m)

theorem C_transposed {A A' : Table} {R : List ℕ} (a : A = A') (h : (fits A'.rows A'.cols && hold (columns A'.cols A'.rows.length A'.rows) fun c =>
      decide ((List.range A'.cols).map (digit c A'.rows.length) = R)) = true) : A.turned = ⟨A'.rows.length, R⟩ := by
  subst a
  rw [Bool.and_eq_true, hold_eq, decide_eq_true_eq] at h
  obtain ⟨s, h⟩ := h
  change of A.cols A.rows.length _ = _
  rw [of_eq (g := column A.rows) (fun i _ j _ => by rw [column_bit]; rfl) fun i _ => column_less i _ le_rfl, ← h]
  congr 1
  exact List.map_congr_left fun q m => (columns_digit (fits_right s) le_rfl (List.mem_range.1 m)).symm

theorem C_plus {A A' B B' : Table} {R : List ℕ} (a : A = A') (b : B = B')
    (h : (decide (A'.rows.length = B'.rows.length) && decide (List.zipWith (fun a b => (a ^^^ b) % 2 ^ A'.cols) A'.rows B'.rows = R)) = true) :
    A.plus B = ⟨A'.cols, R⟩ := by
  subst a b
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨l, rfl⟩ := h
  rw [plus, of_eq (g := fun i => (A.rows.getD i 0 ^^^ B.rows.getD i 0) % 2 ^ A.cols) (fun i _ j hj => by simp [entry, Nat.testBit_mod_two_pow, hj])
    fun i _ => Nat.mod_lt _ (Nat.two_pow_pos _)]
  congr 1
  refine List.ext_getElem (by simp [height, l]) fun i x y => ?_
  have x' : i < A.rows.length := by simpa [height] using x
  rw [List.getElem_map, List.getElem_range, List.getElem_zipWith, List.getD_eq_getElem _ _ x', List.getD_eq_getElem _ _ (l ▸ x')]

theorem C_beside {A A' B B' : Table} {R : List ℕ} (a : A = A') (b : B = B') (h : (decide (A'.rows.length = B'.rows.length) &&
      decide (List.zipWith (fun a b => 2 ^ A'.cols * (b % 2 ^ B'.cols) + a % 2 ^ A'.cols) A'.rows B'.rows = R)) = true) :
    A.beside B = ⟨A'.cols + B'.cols, R⟩ := by
  subst a b
  simp only [Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨l, rfl⟩ := h
  rw [beside, of_eq (g := fun i => 2 ^ A.cols * (B.rows.getD i 0 % 2 ^ B.cols) + A.rows.getD i 0 % 2 ^ A.cols) (fun i _ j hj => ?_) fun i _ => ?_]
  · congr 1
    refine List.ext_getElem (by simp [height, l]) fun i x y => ?_
    have x' : i < A.rows.length := by simpa [height] using x
    rw [List.getElem_map, List.getElem_range, List.getElem_zipWith, List.getD_eq_getElem _ _ x', List.getD_eq_getElem _ _ (l ▸ x')]
  · rw [Nat.testBit_two_pow_mul_add _ (Nat.mod_lt _ (Nat.two_pow_pos _))]
    split
    · rename_i s; simp [entry, Nat.testBit_mod_two_pow, s]
    · rename_i s; simp [entry, Nat.testBit_mod_two_pow, show j - A.cols < B.cols by omega]
  · have x := Nat.mod_lt (A.rows.getD i 0) (Nat.two_pow_pos A.cols); have y := Nat.mod_lt (B.rows.getD i 0) (Nat.two_pow_pos B.cols)
    calc _ < 2 ^ A.cols * (B.rows.getD i 0 % 2 ^ B.cols) + 2 ^ A.cols := Nat.add_lt_add_left x _
      _ = 2 ^ A.cols * (B.rows.getD i 0 % 2 ^ B.cols + 1) := by ring
      _ ≤ 2 ^ A.cols * 2 ^ B.cols := Nat.mul_le_mul_left _ y
      _ = _ := (pow_add ..).symm

theorem C_above {A A' B B' : Table} {R : List ℕ} (a : A = A') (b : B = B')
    (h : (A'.rows.map (· % 2 ^ A'.cols) ++ B'.rows.map (· % 2 ^ A'.cols)) = R) : A.above B = ⟨A'.cols, R⟩ := by
  subst a b
  rw [above, of_eq (g := fun i => (if i < A.height then A.rows.getD i 0 else B.rows.getD (i - A.height) 0) % 2 ^ A.cols)
    (fun i _ j hj => by split <;> rename_i s <;> simp [entry, s, Nat.testBit_mod_two_pow, hj]) fun i _ => Nat.mod_lt _ (Nat.two_pow_pos _), ← h]
  congr 1
  rw [List.range_add, List.map_append, List.map_map, ← map_rows A.rows, ← map_rows B.rows]
  congr 1
  · exact List.map_congr_left fun i m => by have := List.mem_range.1 m; simp only [height] at this ⊢; rw [if_pos this]
  · exact List.map_congr_left fun i m => by simp [height]

/-- The digits of `a` in the places `0`, `w`, `2·w`, …: this number times `b` has a copy of `b` for every 1 of `a`. -/
def spread (w : ℕ) : ℕ → ℕ → ℕ
  | 0, _ => 0
  | c + 1, a => a % 2 + 2 ^ w * spread w c (a / 2)
theorem spread_less {w b : ℕ} (h : b < 2 ^ w) : ∀ c a, spread w c a * b < 2 ^ (c * w)
  | 0, _ => by simp [spread]
  | c + 1, a => by
    have ih := spread_less h c (a / 2)
    have two : a % 2 * b < 2 ^ w := lt_of_le_of_lt ((Nat.mul_le_mul_right b (show a % 2 ≤ 1 by omega)).trans (Nat.one_mul b).le) h
    calc spread w (c + 1) a * b = a % 2 * b + 2 ^ w * (spread w c (a / 2) * b) := by rw [spread]; ring
      _ < 2 ^ w + 2 ^ w * (spread w c (a / 2) * b) := Nat.add_lt_add_right two _
      _ = 2 ^ w * (spread w c (a / 2) * b + 1) := by ring
      _ ≤ 2 ^ w * 2 ^ (c * w) := Nat.mul_le_mul_left _ ih
      _ = _ := by rw [← pow_add]; congr 1; ring
theorem spread_bit {w b : ℕ} (h : b < 2 ^ w) : ∀ c a j, j < c * w → (spread w c a * b).testBit j = (a.testBit (j / w) && b.testBit (j % w))
  | 0, _, _, l => by simp at l
  | c + 1, a, j, l => by
    have w0 : 0 < w := by rcases Nat.eq_zero_or_pos w with e | p; · simp [e] at l
                          · exact p
    have two : a % 2 * b < 2 ^ w := lt_of_le_of_lt ((Nat.mul_le_mul_right b (show a % 2 ≤ 1 by omega)).trans (Nat.one_mul b).le) h
    rw [show spread w (c + 1) a * b = 2 ^ w * (spread w c (a / 2) * b) + a % 2 * b by rw [spread]; ring, Nat.testBit_two_pow_mul_add _ two]
    split
    · rename_i s
      rw [Nat.div_eq_of_lt s, Nat.mod_eq_of_lt s, Nat.testBit_zero]
      rcases Nat.mod_two_eq_zero_or_one a with e | e <;> simp [e]
    · rename_i s
      have s := not_lt.1 s
      rw [spread_bit h c (a / 2) (j - w) (by rw [Nat.succ_mul] at l; omega), Nat.testBit_div_two, ← Nat.mod_eq_sub_mod s]
      congr 2
      have := Nat.div_eq_sub_div w0 s; omega

theorem range_mul {α : Type} (r : ℕ) (f : ℕ → α) : ∀ m, (List.range (m * r)).map f = (List.range m).flatMap fun i => (List.range r).map fun j => f (i * r + j)
  | 0 => by simp
  | m + 1 => by
    rw [Nat.succ_mul, List.range_add, List.map_append, range_mul r f m, List.range_succ, List.flatMap_append, List.map_map]; simp [Function.comp_def]

theorem C_kron {A A' B B' : Table} {R : List ℕ} (a : A = A') (b : B = B')
    (h : (A'.rows.flatMap fun a => hold (spread B'.cols A'.cols a) fun s => B'.rows.map fun b => s * (b % 2 ^ B'.cols)) = R) :
    A.kron B = ⟨A'.cols * B'.cols, R⟩ := by
  subst a b
  rw [kron, of_eq (g := fun i => spread B.cols A.cols (A.rows.getD (i / B.height) 0) * (B.rows.getD (i % B.height) 0 % 2 ^ B.cols)) (fun i _ j hj => ?_) fun i _ => ?_]
  · congr 1
    rw [range_mul, ← h]
    simp only [hold_eq]
    have e : ∀ i, (List.range B.height).map (fun j => spread B.cols A.cols (A.rows.getD ((i * B.height + j) / B.height) 0) *
        (B.rows.getD ((i * B.height + j) % B.height) 0 % 2 ^ B.cols)) = B.rows.map fun b => spread B.cols A.cols (A.rows.getD i 0) * (b % 2 ^ B.cols) := fun i => by
      rw [← map_rows B.rows fun b => spread B.cols A.cols (A.rows.getD i 0) * (b % 2 ^ B.cols)]
      refine List.map_congr_left fun j m => ?_
      have l : j < B.height := List.mem_range.1 m
      rw [mul_comm i, Nat.mul_add_div (by omega), Nat.div_eq_of_lt l, add_zero, Nat.mul_add_mod, Nat.mod_eq_of_lt l]
    simp only [e]
    conv_rhs => rw [← rows_eq A.rows, List.flatMap_map]
    rfl
  · have s : B.rows.getD (i % B.height) 0 % 2 ^ B.cols < 2 ^ B.cols := Nat.mod_lt _ (Nat.two_pow_pos _)
    have p : 0 < B.cols := by rcases Nat.eq_zero_or_pos B.cols with e | p; · simp [e] at hj
                              · exact p
    rw [spread_bit s _ _ _ hj, Nat.testBit_mod_two_pow]; simp [entry, Nat.mod_lt _ p]
  · exact spread_less (Nat.mod_lt _ (Nat.two_pow_pos _)) _ _

theorem sum_eq : ∀ (l : List ℕ) (a : ℕ), sum l a = total (fun q => if a.testBit q then l.getD q 0 else 0) l.length
  | [], _ => rfl
  | b :: l, a => by
    have front : ∀ (g : ℕ → ℕ) (k : ℕ), total g (k + 1) = g 0 ^^^ total (fun q => g (q + 1)) k := fun g k => by
      induction k with
      | zero => simp [total]
      | succ k ih => rw [total, ih, total]; ac_rfl
    rw [sum, sum_eq l, List.length_cons, front]
    simp only [List.getD_cons_zero, List.getD_cons_succ, Nat.testBit_succ]
/-- The rows of a product. -/
def product (A B : List ℕ) (c : ℕ) (R : List ℕ) : Bool :=
  fits A B.length && fits B c && hold (side c B) fun b => decide (A.map (fun a => over (powers (Nat.pow 2 B.length) B.length a) (digit' b c)) = R)
theorem C_times {A A' B B' : Table} {R : List ℕ} (a : A = A') (b : B = B') (h : product A'.rows B'.rows B'.cols R = true) : A.times B = ⟨B'.cols, R⟩ := by
  subst a b
  rw [product, Bool.and_eq_true, Bool.and_eq_true, hold_eq, decide_eq_true_eq] at h
  obtain ⟨⟨sa, sb⟩, h⟩ := h
  rw [times, ← h]; congr 1
  refine List.map_congr_left fun x m => ?_
  rw [sum_eq]; refine Eq.trans ?_ (over_ones _ _ (digit_eq _ _) (fits_right sa x m)).symm
  exact total_same fun q hq => by rw [side_digit (fits_right sb) hq]
theorem C_none {A A' : Table} {R : List ℕ} (a : A = A') (h : ((List.range A'.cols).map fun i => 2 ^ i) = R) : A.power 0 = ⟨A'.cols, R⟩ := by
  subst a; exact C_one h
theorem C_power {A A' P : Table} {R : List ℕ} {m : ℕ} (p : A.power m = P) (a : A = A') (h : product P.rows A'.rows A'.cols R = true) :
    A.power (m + 1) = ⟨A'.cols, R⟩ := C_times p a h
end LogicalQ.Table

/-- C-rows, with the values of both matrices. -/
theorem LogicalQ.Sheet.C_values {n k : ℕ} (c : Sheet n k) {A A' B B' : Table} (a : A = A') (b : B = B') (g : List Bool) (h : c.ofRows A' B' g = true) :
    c.code.Rows A B := by
  subst a b; exact c.C_rows _ _ g h
