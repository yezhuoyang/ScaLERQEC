import DecoderProof.Table
/-!
# Sums of rows of bits

Gaussian elimination keeps some rows of bits, and each of them is the syndrome of a set of edges.  The rows have a triangular form: before its place
`d` the row `d` has only zeros.  `spent` is the reason why elimination finds an answer: if the columns of all edges in `T` are sums of rows, and the
syndrome of `T` has been reduced with all rows, then nothing is left of it.
-/
namespace DecoderProof.IR.Named.BitRows
open Table
variable {B : Board}

/-! ## Sums over one bit -/

theorem xorAll_xor {f g : Nat → Nat} (l : List Nat) : (xorAll l fun d => f d ^^^ g d) = xorAll l f ^^^ xorAll l g := by
  induction l with
  | nil => exact (Nat.xor_self 0).symm
  | cons d l ih => rw [xorAll_cons, xorAll_cons, xorAll_cons, ih]; ac_rfl

theorem xorAll_swap {f : Nat → Nat → Nat} (l m : List Nat) : (xorAll l fun i => xorAll m (f i)) = xorAll m fun j => xorAll l fun i => f i j := by
  induction l with
  | nil => exact (xorAll_zero fun _ _ => rfl).symm
  | cons d l ih => simp only [xorAll_cons, ih, xorAll_xor]

theorem bit_xor (b : Bool) (x y : Nat) : b.toNat * (x ^^^ y) = b.toNat * x ^^^ b.toNat * y := by cases b <;> simp

theorem bit_sum (b : Bool) (l : List Nat) (f : Nat → Nat) : b.toNat * xorAll l f = xorAll l fun d => b.toNat * f d := by
  cases b with
  | false => simp only [Bool.toNat_false, Nat.zero_mul]; exact (xorAll_zero fun _ _ => rfl).symm
  | true => simp only [Bool.toNat_true, Nat.one_mul]

theorem sum_bit (b : Bool) (l : List Nat) (f : Nat → Nat) : xorAll l f * b.toNat = xorAll l fun d => f d * b.toNat := by
  rw [Nat.mul_comm, bit_sum]; exact xorAll_congr fun d _ => Nat.mul_comm ..

/-- 1 if the edge `e` is at the detector `r`. -/
abbrev has (B : Board) (e r : Nat) : Nat := xorAll (B.ends e) fun v => if v = r then 1 else 0

theorem has_eq [good : B.Good] {e r : Nat} : has B e r = if r ∈ B.ends e then 1 else 0 := xorAll_one (good.nodup_ends e)

/-- A sum over the edges at a detector is a sum over all edges. -/
theorem near_sum [B.Good] {r : Nat} {f : Nat → Nat} : xorAll (B.near r) f = xorAll (between 0 B.graph.length) fun i => has B i r * f i := by
  rw [Board.near, xorAll_filter, between_zero]
  refine xorAll_congr fun i _ => ?_
  rw [has_eq]
  by_cases h : r ∈ B.ends i <;> simp [h]

/-- The syndrome of one edge. -/
theorem near_one [B.Good] {e r : Nat} (he : e < B.graph.length) : (xorAll (B.near r) fun i => if i = e then 1 else 0) = has B e r := by
  rw [near_sum, ← xorAll_congr (f := fun i => if i = e then has B e r else 0) fun i _ => by by_cases h : i = e <;> simp [h],
    xorAll_one (nodup_between _ _), if_pos (mem_between.2 ⟨Nat.zero_le _, he⟩)]

/-! ## Rows -/

variable {a k t s done b : Nat → Bool} {T : Choice} {W D E : Nat}

/-- Rows in a triangular form: a sum of them is zero if it is zero wherever a row begins. -/
theorem zero_rows {κ u : Nat → Nat} (low : ∀ d, d < D → ∀ r, r < d → a (d * W + r) = false)
    (none : ∀ d, d < D → a (d * W + d) = false → ∀ r, r < D → a (d * W + r) = false) (free : ∀ d, d < D → a (d * W + d) = true → u d = 0)
    (is : ∀ r, r < D → u r = xorAll (between 0 D) fun d => κ d * (a (d * W + r)).toNat) : ∀ r, r < D → u r = 0 := by
  have all : ∀ d, d < D → ∀ r, r < D → κ d * (a (d * W + r)).toNat = 0 := by
    intro d
    induction d using Nat.strongRecOn with
    | ind d ih =>
      intro hd r hr
      cases one : a (d * W + d) with
      | false => rw [none d hd one r hr, Bool.toNat_false, Nat.mul_zero]
      | true =>
        have : κ d = 0 := by
          rw [← free d hd one, is d hd, xorAll_congr (g := fun v => if v = d then κ d else 0) fun v m => ?_, xorAll_one (nodup_between _ _),
            if_pos (mem_between.2 ⟨Nat.zero_le _, hd⟩)]
          have hv := (mem_between.1 m).2
          show κ v * (a (v * W + d)).toNat = if v = d then κ d else 0
          by_cases e : v = d
          · rw [if_pos e, e, one, Bool.toNat_true, Nat.mul_one]
          · rw [if_neg e]
            rcases Nat.lt_or_gt_of_ne e with l | l
            · exact ih v l hv d hd
            · rw [low v hv d l, Bool.toNat_false, Nat.mul_zero]
        rw [this, Nat.zero_mul]
  intro r hr
  rw [is r hr]
  exact xorAll_zero fun d m => all d (mem_between.1 m).2 r hr

/-- The edge `i` flips a sum of rows. -/
abbrev Spanned (B : Board) (k a : Nat → Bool) (W i : Nat) : Prop :=
  ∀ r, r < B.detectors → has B i r = xorAll (between 0 B.detectors) fun d => (k (i * B.detectors + d)).toNat * (a (d * W + r)).toNat

theorem spanned [B.Good] {X : Choice} (all : ∀ i, i < B.graph.length → X i = true → Spanned B k a W i) {r : Nat} (hr : r < B.detectors) :
    (xorAll (B.near r) fun i => (X i).toNat) = xorAll (between 0 B.detectors) fun d =>
      (xorAll (between 0 B.graph.length) fun i => (X i).toNat * (k (i * B.detectors + d)).toNat) * (a (d * W + r)).toNat := by
  simp only [sum_bit]
  rw [near_sum, ← xorAll_swap]
  refine xorAll_congr fun i m => ?_
  cases h : X i with
  | false => rw [Bool.toNat_false, Nat.mul_zero]; exact (xorAll_zero fun d _ => by rw [Nat.zero_mul, Nat.zero_mul]).symm
  | true =>
    rw [Bool.toNat_true, Nat.mul_one, all i (mem_between.1 m).2 h r hr]
    exact xorAll_congr fun d _ => by rw [Nat.one_mul]

/-- **Nothing is left**: `t` is what is left of the syndrome of `T` after the edges in the second part of `t`, and all these edges flip sums of rows. -/
theorem spent [B.Good] (low : ∀ d, d < B.detectors → ∀ r, r < d → a (d * W + r) = false)
    (none : ∀ d, d < B.detectors → a (d * W + d) = false → ∀ r, r < B.detectors → a (d * W + r) = false)
    (free : ∀ d, d < B.detectors → a (d * W + d) = true → t d = false)
    (left : ∀ r, r < B.detectors → (s r).toNat = (t r).toNat ^^^ xorAll (B.near r) fun i => (t (B.detectors + i)).toNat)
    (happened : ∀ r, r < B.detectors → (s r).toNat = xorAll (B.near r) fun i => (T i).toNat)
    (first : ∀ i, i < B.graph.length → T i = true → Spanned B k a W i) (second : ∀ i, i < B.graph.length → t (B.detectors + i) = true → Spanned B k a W i)
    {r : Nat} (hr : r < B.detectors) : t r = false := by
  suffices (t r).toNat = 0 by cases h : t r <;> simp_all
  revert r
  suffices ∀ r, r < B.detectors → (t r).toNat = 0 from fun {r} => this r
  refine zero_rows (κ := fun d => xorAll (between 0 B.graph.length) fun i => (T i ^^ t (B.detectors + i)).toNat * (k (i * B.detectors + d)).toNat)
    (u := fun r => (t r).toNat) low none (fun d hd h => by show (t d).toNat = 0; rw [free d hd h]; rfl) fun r hr => ?_
  have sum := spanned (a := a) (k := k) (W := W) (X := fun i => T i ^^ t (B.detectors + i)) (fun i hi h => ?_) hr
  · have both : (xorAll (B.near r) fun i => (T i ^^ t (B.detectors + i)).toNat) =
        (xorAll (B.near r) fun i => (T i).toNat) ^^^ xorAll (B.near r) fun i => (t (B.detectors + i)).toNat := by
      rw [← xorAll_xor]; exact xorAll_congr fun i _ => by cases T i <;> cases t (B.detectors + i) <;> rfl
    rw [← sum, both, ← happened r hr, left r hr, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
  · cases h' : T i with
    | true => exact first i hi h'
    | false =>
      have h : (T i ^^ t (B.detectors + i)) = true := h
      rw [h', Bool.false_xor] at h; exact second i hi h

/-! ## One entry more of a sum of two rows -/

/-- `x ← x ⊕ y` entry by entry: the entries up to `r` have the sum, and the others will get it. -/
theorem half_step {x y : Nat → Bool} {u r : Nat} : (if u = r then x r ^^ y r else x u).toNat ^^^ (if u < r + 1 then 1 else 0) * (y u).toNat =
    (x u).toNat ^^^ (if u < r then 1 else 0) * (y u).toNat := by
  by_cases h : u = r
  · subst h; simp; cases x u <;> cases y u <;> rfl
  · have : u < r + 1 ↔ u < r := by omega
    simp only [h, this, if_false]

/-- One more row in a sum of rows. -/
theorem more_rows {i d D : Nat} {f : Nat → Bool} (hd : d < D) (new : k (i * D + d) = false) :
    (xorAll (between 0 D) fun v => (if v = d then true else k (i * D + v)).toNat * (f v).toNat) =
      (f d).toNat ^^^ xorAll (between 0 D) fun v => (k (i * D + v)).toNat * (f v).toNat := by
  have : (xorAll (between 0 D) fun v => if v = d then (f d).toNat else 0) = (f d).toNat := by
    rw [xorAll_one (nodup_between _ _), if_pos (mem_between.2 ⟨Nat.zero_le _, hd⟩)]
  conv => rhs; rw [← this]
  rw [← xorAll_xor]
  refine xorAll_congr fun v _ => ?_
  by_cases h : v = d
  · subst h; simp [new]
  · simp [h]

theorem sum_more {n e : Nat} (he : e < n) (new : done e = false) :
    (sumAll (between 0 n) fun i => (if i = e then true else done i).toNat) = (sumAll (between 0 n) fun i => (done i).toNat) + 1 := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [sum_next, sum_next]
    by_cases h : n = e
    · subst h
      rw [if_pos rfl, new, sumAll_in (g := fun i => (done i).toNat) fun d _ hd => by rw [if_neg (by omega)]]; rfl
    · rw [if_neg h, ih (by omega)]; omega

theorem sum_full {n : Nat} (h : ∀ i, i < n → done i = true) : (sumAll (between 0 n) fun i => (done i).toNat) = n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [sum_next, ih fun i hi => h i (by omega), h n (by omega)]; rfl

/-- If as many edges are done as there are, then all of them. -/
theorem all_done {n : Nat} (h : (sumAll (between 0 n) fun i => (done i).toNat) = n) : ∀ i, i < n → done i = true := by
  suffices ∀ i, i < n → (done i).toNat = 1 from fun i hi => by have := this i hi; cases h : done i <;> simp_all
  have most : ∀ n, (sumAll (between 0 n) fun i => (done i).toNat) ≤ n := by
    intro n
    induction n with
    | zero => exact Nat.le_refl _
    | succ n ih => rw [sum_next]; have := Bool.toNat_le (done n); omega
  induction n with
  | zero => exact fun i hi => absurd hi (Nat.not_lt_zero i)
  | succ n ih =>
    rw [sum_next] at h
    have := Bool.toNat_le (done n)
    have := most n
    intro i hi
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with l | rfl
    · exact ih (by omega) i l
    · omega

end DecoderProof.IR.Named.BitRows
