import ScalerCore.Model

/-!
# The kernels bit by bit

`Model.lean` describes the kernels as folds that XOR masks into an array of 64-bit words. For the
probability theory only one fact about them matters: **an output bit is the parity of the events that
flip it**. This file proves that for `flip` (one event), `scatter` (events in random rows) and `apply`
(events listed shot by shot).

The hypotheses are about the row and the bit that are read, and about the table of columns:

* `cols.Fits words`: every column touches only words inside a row;
* `b < 64 * words` and `(row + 1) * words ≤ out.size`: the bit exists.
-/

namespace ScalerCore.Model

/-! ### XOR folds -/

/-- The start value of an XOR fold can be taken out. -/
theorem foldl_xor_init {α : Type _} (f : α → Bool) (l : List α) (p : Bool) :
    l.foldl (fun p x => p ^^ f x) p = (p ^^ l.foldl (fun p x => p ^^ f x) false) := by
  induction l generalizing p with
  | nil => simp
  | cons a l ih => rw [List.foldl_cons, ih, List.foldl_cons, ih (false ^^ f a)]; simp

/-- Two XOR folds over the same list can be merged. -/
theorem foldl_xor_and {α : Type _} (q : Bool) (f : α → Bool) (l : List α) :
    l.foldl (fun p x => p ^^ (q && f x)) false = (q && l.foldl (fun p x => p ^^ f x) false) := by
  cases q with
  | true => simp
  | false => induction l <;> simp_all

/-- If every step XORs `f x` into the bit that we look at, the whole fold XORs the parity of `f`. -/
theorem bit_foldl {α : Type _} {words row b : Nat} (step : Array UInt64 → α → Array UInt64) (f : α → Bool)
    (size : ∀ o x, (step o x).size = o.size) (l : List α) (out : Array UInt64)
    (h : ∀ o x, x ∈ l → o.size = out.size → bit words (step o x) row b = (bit words o row b ^^ f x)) :
    bit words (l.foldl step out) row b =
      (bit words out row b ^^ l.foldl (fun p x => p ^^ f x) false) := by
  induction l generalizing out with
  | nil => simp
  | cons a l ih =>
    rw [List.foldl_cons, ih _ fun o x hx ho => h o x (List.mem_cons_of_mem a hx) (ho.trans (size out a)),
      h out a List.mem_cons_self rfl, List.foldl_cons, foldl_xor_init f l (false ^^ f a)]
    simp

/-! ### Sizes -/

@[simp] theorem size_xorAt (out : Array UInt64) (w : Nat) (m : UInt64) : (xorAt out w m).size = out.size := by
  simp [xorAt]

theorem size_foldl {α : Type _} (step : Array UInt64 → α → Array UInt64)
    (size : ∀ o x, (step o x).size = o.size) (l : List α) (out : Array UInt64) :
    (l.foldl step out).size = out.size := by
  induction l generalizing out with
  | nil => rfl
  | cons a l ih => rw [List.foldl_cons, ih, size]

@[simp] theorem size_flip (cols : Columns) (base c : Nat) (out : Array UInt64) :
    (flip cols base c out).size = out.size :=
  size_foldl _ (fun _ _ => size_xorAt ..) _ _

@[simp] theorem size_scatter (ctab : Array UInt64) (cshift lo : UInt64) (tab : Array UInt64)
    (shift smask : UInt64) (words : Nat) (cols : Columns) (word : Nat → UInt64) (out : Array UInt64) :
    (scatter ctab cshift lo tab shift smask words cols word out).size = out.size :=
  size_foldl _ (fun _ _ => size_flip ..) _ _

@[simp] theorem size_apply (cnt ev : Array UInt64) (cols : Columns) (shots words : Nat) (out : Array UInt64) :
    (apply cnt ev cols shots words out).size = out.size :=
  size_foldl _ (fun _ _ => size_foldl _ (fun _ _ => size_flip ..) _ _) _ _

/-! ### One word, one column -/

theorem bit_xorAt {words row b : Nat} {out : Array UInt64} (h : row * words + b / 64 < out.size) (w : Nat)
    (m : UInt64) : bit words (xorAt out w m) row b =
      (bit words out row b ^^ (w == row * words + b / 64 && m.toNat.testBit (b % 64))) := by
  unfold bit xorAt
  by_cases hw : w = row * words + b / 64
  · subst hw; simp [Array.getD_eq_getD_getElem?, h, Nat.testBit_xor]
  · simp [Array.getD_eq_getD_getElem?, hw, beq_eq_false_iff_ne.2 hw]

/-- Word `w` of row `r` is word `w'` of row `r'` only if both agree. -/
theorem row_word_inj {words r r' w w' : Nat} (hw : w < words) (hw' : w' < words)
    (h : r * words + w = r' * words + w') : r = r' ∧ w = w' := by
  have hr : r = r' := by
    have := congrArg (· / words) h
    simpa [Nat.add_comm _ w, Nat.add_comm _ w', Nat.add_mul_div_right _ _ (Nat.zero_lt_of_lt hw),
      Nat.div_eq_of_lt hw, Nat.div_eq_of_lt hw'] using this
  subst hr; exact ⟨rfl, by omega⟩

/-- **One event** in row `r` changes bit `b` of row `row` iff it is the same row and its column flips `b`. -/
theorem bit_flip {words row b : Nat} {cols : Columns} {out : Array UInt64} (fits : cols.Fits words)
    (hb : b < 64 * words) (hrow : (row + 1) * words ≤ out.size) (r c : Nat) :
    bit words (flip cols (r * words) c out) row b = (bit words out row b ^^ (r == row && cols.flips c b)) := by
  have hb' : b / 64 < words := Nat.div_lt_of_lt_mul hb
  have hin : row * words + b / 64 < out.size := by rw [Nat.succ_mul] at hrow; omega
  unfold flip Columns.flips
  rw [← foldl_xor_and]
  refine bit_foldl _ _ (fun _ _ => size_xorAt ..) _ _ fun o j _ ho => ?_
  rw [bit_xorAt (ho ▸ hin)]
  congr 1
  have hw : (cols.word.getD (c * cols.stride + j) 0).toNat < words := by
    rw [Array.getD_eq_getD_getElem?]
    rcases h : cols.word[c * cols.stride + j]? with _ | w
    · simpa using Nat.zero_lt_of_lt hb'
    · exact fits w (Array.mem_of_getElem? h)
  generalize (cols.word.getD (c * cols.stride + j) 0).toNat = w at hw ⊢
  rw [← Bool.and_assoc]
  congr 1
  rw [Bool.eq_iff_iff]
  simp only [beq_iff_eq, Bool.and_eq_true]
  exact ⟨fun h => row_word_inj hw hb' h, fun ⟨h, h'⟩ => by rw [h, h']⟩

/-! ### The kernels -/

/-- **`scatter`**: bit `b` of row `row` is flipped by the parity of the number of events that hit this
row with a column that flips `b`. The number of events is `lo` plus the outcome of the count table for
word 0; event `i` is drawn with word `i + 1`. -/
theorem bit_scatter {ctab : Array UInt64} {cshift lo : UInt64} {tab : Array UInt64} {shift smask : UInt64}
    {words : Nat} {cols : Columns} {word : Nat → UInt64} {out : Array UInt64} {row b : Nat}
    (fits : cols.Fits words) (hb : b < 64 * words) (hrow : (row + 1) * words ≤ out.size) :
    bit words (scatter ctab cshift lo tab shift smask words cols word out) row b =
      (bit words out row b ^^ (List.range (lo + pick ctab cshift (word 0)).toNat).foldl (fun p i =>
        let e := event tab shift smask (word (i + 1)); p ^^ (e.1 == row && cols.flips e.2 b)) false) :=
  bit_foldl _ _ (fun _ _ => size_flip ..) _ _ fun _ _ _ ho => bit_flip fits hb (ho ▸ hrow) _ _

/-- **`apply`**: bit `b` of row `row` is flipped by the parity of the number of events of shot `row`
whose column flips `b`. -/
theorem bit_apply {cnt ev : Array UInt64} {cols : Columns} {shots words : Nat} {out : Array UInt64} {row b : Nat}
    (fits : cols.Fits words) (hb : b < 64 * words) (hrow : row < shots) (hout : shots * words ≤ out.size) :
    bit words (apply cnt ev cols shots words out) row b =
      (bit words out row b ^^ (eventsOf cnt ev row).foldl (fun p c => p ^^ cols.flips c b) false) := by
  have hrow' : (row + 1) * words ≤ out.size := Nat.le_trans (Nat.mul_le_mul_right _ hrow) hout
  unfold apply
  rw [bit_foldl (f := fun i => i == row && (eventsOf cnt ev i).foldl (fun p c => p ^^ cols.flips c b) false) _
    (fun _ _ => size_foldl _ (fun _ _ => size_flip ..) _ _)]
  · congr 1
    -- Only shot `row` contributes to the fold over all shots.
    have key : ∀ (g : Nat → Bool) (n : Nat),
        (List.range n).foldl (fun p i => p ^^ (i == row && g i)) false = (decide (row < n) && g row) := by
      intro g n
      induction n with
      | zero => simp
      | succ n ih =>
        rw [List.range_succ, List.foldl_append, ih]
        by_cases h : n = row
        · subst h; simp
        · have : (row < n + 1) = (row < n) := by simp; omega
          simp [beq_eq_false_iff_ne.2 h, this]
    rw [key]; simp [hrow]
  · intro o i _ ho
    rw [bit_foldl (f := fun c => i == row && cols.flips c b) _ (fun _ _ => size_flip ..), foldl_xor_and]
    exact fun o' c _ ho' => bit_flip fits hb (by rw [ho', ho]; exact hrow') _ _

end ScalerCore.Model
