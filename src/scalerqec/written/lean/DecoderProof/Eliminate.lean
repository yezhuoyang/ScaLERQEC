import DecoderProof.BitRows
/-!
# The steps of Gaussian elimination

What each turn of a loop does to the invariants of an elimination.  `a` are the rows, one after the other with `W` bits each: the first `D` bits are a
syndrome, and the others say which edges have it.  `t` is what is left of the syndrome of a shot, in the same form, `b` is the row that is being made,
`k[i, d]` says whether the row `d` is in the sum for the edge `i`, and `done[i]` whether the edge `i` has been taken.
-/
namespace DecoderProof.IR.Named.Eliminate
open Table BitRows

/-! ## Bits and places in registers -/

theorem put_xor {a b : Bool} : ((a.toNat ^^^ b.toNat) % 2 == 1) = (a ^^ b) := by cases a <;> cases b <;> rfl
theorem put_bit {a : Bool} : (a.toNat % 2 == 1) = a := by cases a <;> rfl
theorem put_not {a : Bool} : ((a.toNat ^^^ 1) % 2 == 1) = (a ^^ true) := by cases a <;> rfl
theorem put_if {c : Prop} [Decidable c] : ((if c then 1 else 0) % 2 == 1) = decide c := by by_cases h : c <;> simp [h]
theorem is_one {a : Bool} : (a.toNat = 1) = (a = true) := by cases a <;> simp
theorem is_zero {a : Bool} : (a.toNat = 0) = (a = false) := by cases a <;> simp
theorem below_one {a : Bool} : (a.toNat < 1) = (a = false) := by cases a <;> simp
theorem no_zero {a : Bool} : (¬a = false) = (a = true) := by cases a <;> simp
theorem same_bit {a b : Bool} : (a.toNat = b.toNat) = (a = b) := by cases a <;> cases b <;> simp

/-- The numbers of the places are words. -/
theorem places {D E : Nat} (fits : (D + 1) * (D + E) < 1073741824) :
    D * (D + E) < 1073741824 ∧ E * D < 1073741824 ∧ D + E < 1073741824 ∧ D < 1073741824 ∧ E < 1073741824 := by
  rw [Nat.add_mul, Nat.one_mul] at fits
  have : E * D ≤ D * (D + E) := by rw [Nat.mul_comm]; exact Nat.mul_le_mul_left _ (Nat.le_add_left ..)
  omega

/-- A place in a row, in registers. -/
theorem place {d r D W : Nat} (small : D * W < 1073741824) (hd : d < D) (hr : r < W) :
    (d * W % 4294967296 + r) % 4294967296 = d * W + r ∧ d * W + r < D * W := by
  have := (rows (N := W) hd).1
  omega

theorem in_word {D e E : Nat} (small : D + E < 1073741824) (he : e < E) : (D + e) % 4294967296 = D + e := Nat.mod_eq_of_lt (by omega)

theorem same_place {d d' r r' W : Nat} (hr : r < W) (hr' : r' < W) : (d * W + r = d' * W + r') = (d = d' ∧ r = r') := by
  refine propext ⟨fun h => ?_, fun ⟨a, b⟩ => by rw [a, b]⟩
  have e : d = d' := by
    rcases Nat.lt_trichotomy d d' with l | l | l
    · have := (rows (N := W) l).1; omega
    · exact l
    · have := (rows (N := W) l).1; omega
  subst e; exact ⟨rfl, by omega⟩

theorem equal_words {a b : Nat} : decide (a ^^^ b < 1) = decide (a = b) := by
  refine decide_eq_decide.2 ⟨fun h => ?_, fun h => by rw [h, Nat.xor_self]; decide⟩
  have := congrArg (· ^^^ b) (Nat.lt_one_iff.1 h)
  simpa [Nat.xor_assoc] using this

theorem other_place {α : Type} {d u p r W : Nat} {x y : α} (hu : u < W) (hr : r < W) (ne : ¬d = p) : (if d * W + u = p * W + r then x else y) = y :=
  if_neg fun h => ne ((same_place hu hr).mp h).1

variable {B : Board} {a b t s k done : Nat → Bool} {T : Choice} {w : Nat → Nat} {W D E d e i j p r u n o : Nat}

/-! ## Before the first edge -/

theorem start_more {x : Bool} (same : ∀ d, d < r → t d = s d) (hd : d < r + 1) (is : x = s r) : (if d = r then x else t d) = s d := by
  split
  · rename_i e; rw [e, is]
  · exact same d (by omega)

theorem start_rest {x : Bool} (rest : ∀ v, r ≤ v → v < n → t v = false) (ge : r + 1 ≤ d) (lt : d < n) : (if d = r then x else t d) = false := by
  rw [if_neg (by omega)]; exact rest d (by omega) lt

theorem start_open (none : o = 0 → ∀ v, v < r → s v = false) (zero : o = 0) (now : s r = false) (hd : d < r + 1) : s d = false := by
  rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hd) with l | rfl
  · exact none zero d l
  · exact now

theorem start_row [B.Good] (zero : ∀ d, d < D → ∀ r, r < D + B.graph.length → a (d * (D + B.graph.length) + r) = false) (hd : d < D) (hr : r < D) :
    (a (d * (D + B.graph.length) + r)).toNat = xorAll (B.near r) fun i => (a (d * (D + B.graph.length) + (D + i))).toNat := by
  rw [zero d hd r (by omega), xorAll_zero fun i m => by rw [zero d hd (D + i) (Nat.add_lt_add_left (Board.mem_near.1 m).1 D)]; rfl]; rfl

theorem start_left [B.Good] (same : ∀ d, d < p → t d = s d) (rest : ∀ v, p ≤ v → v < D + B.graph.length → t v = false) (le : p ≤ D) (ge : D ≤ p) (hr : r < D) :
    (s r).toNat = (t r).toNat ^^^ xorAll (B.near r) fun i => (t (D + i)).toNat := by
  rw [same r (by omega), xorAll_zero fun i m => by rw [rest (D + i) (by omega) (Nat.add_lt_add_left (Board.mem_near.1 m).1 D)]; rfl, Nat.xor_zero]

theorem none_done (none : ∀ i, i < E → done i = false ∧ ∀ d, d < D → k (i * D + d) = false) : (sumAll (between 0 E) fun i => (done i).toNat) = 0 := by
  have (l : List Nat) (h : ∀ i ∈ l, i < E) : (sumAll l fun i => (done i).toNat) = 0 := by
    induction l with
    | nil => rfl
    | cons i l ih => rw [sumAll_cons, ih fun d m => h d (.tail _ m), (none i (h i (.head _))).1]; rfl
  exact this _ fun i m => (mem_between.1 m).2

theorem start_zero (zero : ∀ d, d < D → ∀ r, r < D + n → a (d * (D + n) + r) = false) (hd : d < D) (hr : r < D) : a (d * (D + n) + r) = false :=
  zero d hd r (by omega)

theorem start_low (zero : ∀ d, d < D → ∀ r, r < D + n → a (d * (D + n) + r) = false) (hd : d < D) (hr : r < d) : a (d * (D + n) + r) = false :=
  zero d hd r (by omega)

theorem start_edge (zero : ∀ d, d < D → ∀ r, r < D + n → a (d * (D + n) + r) = false) (hd : d < D) (hi : i < n) : a (d * (D + n) + (D + i)) = false :=
  zero d hd (D + i) (by omega)

theorem start_behind (rest : ∀ v, r ≤ v → v < D + n → t v = false) (le : r ≤ D) (hi : i < n) : t (D + i) = false := rest _ (by omega) (by omega)

theorem start_empty (same : ∀ d, d < p → t d = s d) (none : o = 0 → ∀ v, v < p → s v = false) (zero : o = 0) (ge : D ≤ p) (hr : r < D) : t r = false := by
  rw [same r (by omega), none zero r (by omega)]

theorem start_by (none : ∀ i, i < n → done i = false ∧ ∀ d, d < D → k (i * D + d) = false) (hi : i < n) (hd : d < D) : k (i * D + d) = false := (none i hi).2 d hd

/-- Before the first edge no edge is done, no row has a one, and nothing is in the correction. -/
theorem not_done {P : Prop} (none : ∀ i, i < n → done i = false ∧ ∀ d, d < D → k (i * D + d) = false) (one : done i = true) (hi : i < n) : P := by
  rw [(none i hi).1] at one; cases one

theorem not_by {P : Prop} (none : ∀ i, i < n → done i = false ∧ ∀ d, d < D → k (i * D + d) = false) (hi : i < n) (hd : d < D) (one : k (i * D + d) = true) : P := by
  rw [(none i hi).2 d hd] at one; cases one

theorem not_row {P : Prop} (zero : ∀ d, d < D → ∀ r, r < D + n → a (d * (D + n) + r) = false) (hd : d < D) (one : a (d * (D + n) + d) = true) : P := by
  rw [zero d hd d (by omega)] at one; cases one

theorem not_left {P : Prop} (rest : ∀ v, r ≤ v → v < D + n → t v = false) (le : r ≤ D) (hi : i < n) (one : t (D + i) = true) : P := by
  rw [rest _ (by omega) (by omega)] at one; cases one

/-! ## The edge with the least weight among the others -/

/-- `e` has the least weight among the edges before `i` that are not done, and `m` is this weight. -/
abbrev Least (w : Nat → Nat) (done : Nat → Bool) (i e m : Nat) : Prop :=
  ((∀ j, j < i → done j = true) ∧ e = 0) ∧ m = 4294967295 ∨ ((e < i ∧ done e = false) ∧ m = w e) ∧ ∀ j, j < i → done j = false → w e ≤ w j

theorem least_new {m : Nat} (before : Least w done i e m) (yes : ¬((if done i = false then 1 else 0) &&& ((if m < w i then 1 else 0) ^^^ 1)) = 0) :
    ((∀ j, j < i + 1 → done j = true) ∧ i = 0) ∧ w i = 4294967295 ∨ (i < i + 1 ∧ done i = false) ∧ ∀ j, j < i + 1 → done j = false → w i ≤ w j := by
  by_cases h : done i = false <;> by_cases l : m < w i <;> simp [h, l] at yes
  refine .inr ⟨⟨Nat.lt_succ_self i, h⟩, fun j hj free => ?_⟩
  rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hj) with lt | rfl
  · rcases before with ⟨⟨all, _⟩, _⟩ | ⟨⟨_, rfl⟩, best⟩
    · rw [all j lt] at free; cases free
    · exact Nat.le_trans (Nat.not_lt.1 l) (best j lt free)
  · exact Nat.le_refl _

theorem least_old {m : Nat} (light : w i < 4294967296) (before : Least w done i e m)
    (no : ((if done i = false then 1 else 0) &&& ((if m < w i then 1 else 0) ^^^ 1)) = 0) : Least w done (i + 1) e m := by
  have either : done i = true ∨ m < w i := by
    by_cases h : done i = false <;> by_cases l : m < w i <;> simp [h, l] at no ⊢
  rcases before with ⟨⟨all, zero⟩, most⟩ | ⟨⟨⟨lt, free⟩, is⟩, best⟩
  · refine .inl ⟨⟨fun j hj => ?_, zero⟩, most⟩
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hj) with l | rfl
    · exact all j l
    · rcases either with h | h
      · exact h
      · omega
  · refine .inr ⟨⟨⟨Nat.lt_succ_of_lt lt, free⟩, is⟩, fun j hj free => ?_⟩
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hj) with l | rfl
    · exact best j l free
    · rcases either with h | h
      · rw [h] at free; cases free
      · omega

/-- As long as not all edges are done, there is such an edge. -/
theorem least_last {o m : Nat} (last : Least w done i e m) (full : n ≤ i) (count : ¬o = 0 → (sumAll (between 0 n) fun d => (done d).toNat) = r) (opened : ¬o = 0)
    (more : r < n) : done e = false ∧ ∀ j, j < n → done j = false → w e ≤ w j := by
  rcases last with ⟨⟨all, _⟩, _⟩ | ⟨⟨⟨_, free⟩, _⟩, best⟩
  · have := sum_full fun j hj => all j (Nat.lt_of_lt_of_le hj full)
    have := count opened; omega
  · exact ⟨free, fun j hj => best j (Nat.lt_of_lt_of_le hj full)⟩

theorem was_free (h : (if d = e then true else done d) = false) : ¬d = e ∧ done d = false := by
  by_cases l : d = e
  · rw [if_pos l] at h; cases h
  · rw [if_neg l] at h; exact ⟨l, h⟩

theorem was_done (h : (if d = e then true else done d) = true) : d = e ∨ ¬d = e ∧ done d = true := by
  by_cases l : d = e
  · exact .inl l
  · rw [if_neg l] at h; exact .inr ⟨l, h⟩

/-- What is known of the edges that are not done: nothing has them. -/
abbrev New (D n m : Nat) (done t a k : Nat → Bool) : Prop :=
  ∀ i, i < n → done i = false → t (D + i) = false ∧ ∀ d, d < D → a (d * m + (D + i)) = false ∧ k (i * D + d) = false

variable {m : Nat}

theorem left_free (new : New D n m done t a k) (hi : i < n) (h : done i = false) : t (D + i) = false := (new i hi h).1
theorem row_free (new : New D n m done t a k) (hi : i < n) (h : done i = false) (hd : d < D) : a (d * m + (D + i)) = false := ((new i hi h).2 d hd).1
theorem by_free (new : New D n m done t a k) (hi : i < n) (h : done i = false) (hd : d < D) : k (i * D + d) = false := ((new i hi h).2 d hd).2

theorem new_done {f : Nat → Bool} (one : ∀ i, i < n → f i = true → done i = true) (hi : i < n) (h : done i = false) : f i = false := by
  cases l : f i with
  | false => rfl
  | true => rw [one i hi l] at h; cases h

/-- The sums of the other edges stay as they are. -/
theorem span_same (span : ¬o = 0 → ∀ i, i < n → done i = true → ∀ u, u < D → has B i u = xorAll (between 0 D) fun d => (k (i * D + d)).toNat * (a (d * m + u)).toNat)
    (opened : ¬o = 0) (hi : i < n) (one : (if i = e then true else done i) = true) (ne : ¬i = e) (hu : u < D) :
    has B i u = xorAll (between 0 D) fun d => (k (i * D + d)).toNat * (a (d * m + u)).toNat := by
  rw [if_neg ne] at one; exact span opened i hi one u hu

theorem count_more {x : Nat} (count : ¬o = 0 → (sumAll (between 0 n) fun d => (done d).toNat) = x) (opened : ¬o = 0) (he : e < n) (new : done e = false) :
    (sumAll (between 0 n) fun d => (if d = e then true else done d).toNat) = x + 1 := by rw [sum_more he new, count opened]

/-- All edges that are done weigh at most as much as `e`, and the others at least as much. -/
theorem order_more (order : ∀ i, i < n → ∀ j, j < n → done i = true → done j = false → w i ≤ w j) (chosen : done e = false ∧ ∀ j, j < n → done j = false → w e ≤ w j)
    (hi : i < n) (hj : j < n) (one : (if i = e then true else done i) = true) (zero : (if j = e then true else done j) = false) : w i ≤ w j := by
  rcases was_done one with rfl | ⟨_, h⟩
  · exact chosen.2 j hj (was_free zero).2
  · exact order i hi j hj h (was_free zero).2

theorem order_chosen (order : ∀ i, i < n → ∀ j, j < n → done i = true → done j = false → w i ≤ w j) (chosen : done e = false ∧ ∀ j, j < n → done j = false → w e ≤ w j)
    (hi : i < n) (he : e < n) (one : (if i = e then true else done i) = true) : w i ≤ w e := by
  rcases was_done one with rfl | ⟨_, h⟩
  · exact Nat.le_refl _
  · exact order i hi e he h chosen.1

/-! ## The new row -/

theorem row_first (upto : ∀ d, d < r → (b d).toNat = if d = D + e then 1 else 0) (hd : d < r + 1) :
    (if d = r then decide (r = D + e) else b d).toNat = if d = D + e then 1 else 0 := by
  by_cases h : d = r
  · subst h; by_cases l : d = D + e <;> simp [l]
  · rw [if_neg h]; exact upto d (by omega)

theorem edge_first (upto : ∀ d, d < r → (b d).toNat = if d = D + e then 1 else 0) (full : D + n ≤ r) (hi : i < n) : (b (D + i)).toNat = if i = e then 1 else 0 := by
  rw [upto _ (by omega)]; by_cases h : i = e <;> simp [h]

theorem none_first {x : Nat} (upto : ∀ d, d < r → (b d).toNat = if d = D + e then 1 else 0) (full : D + n ≤ r) (hd : d < D) : (b d).toNat ^^^ x = x := by
  rw [upto _ (by omega), if_neg (by omega), Nat.zero_xor]

theorem edge_end {x : Bool} (edge : ∀ i, i < n → (b (D + i)).toNat = if i = e then 1 else 0) (hv : p < D) (hi : i < n) :
    (if D + i = p then x else b (D + i)).toNat = if i = e then 1 else 0 := by
  rw [if_neg (by omega)]; exact edge i hi

theorem ends_step {l l' : List Nat} (before : ∀ d, d < D → (b d).toNat ^^^ ((if p = d then 1 else 0) ^^^ xorAll l fun v => if v = d then 1 else 0) = xorAll l' fun v => if v = d then 1 else 0)
    (hd : d < D) : (if d = p then b p ^^ true else b d).toNat ^^^ (xorAll l fun v => if v = d then 1 else 0) = xorAll l' fun v => if v = d then 1 else 0 := by
  rw [← before d hd, ← Nat.xor_assoc]
  by_cases h : d = p
  · subst h; rw [if_pos rfl, if_pos rfl]; cases b d <;> rfl
  · rw [if_neg h, if_neg fun e => h e.symm, Nat.xor_zero]

theorem edge_done (edge : ∀ i, i < n → (b (D + i)).toNat = if i = e then 1 else 0) (he : done e = true) (hi : i < n) (one : b (D + i) = true) : done i = true := by
  have := edge i hi
  rw [one] at this
  by_cases h : i = e
  · rw [h, he]
  · rw [if_neg h] at this; cases this

/-- A row that is a sum of edges is still one after the sum: no row has been added yet. -/
theorem own_first {f : Nat → Nat → Bool} (none : ∀ d, d < D → k (e * D + d) = false) (is : ∀ r, r < D → (b r).toNat = has B e r) (hr : r < D) :
    has B e r = (b r).toNat ^^^ xorAll (between 0 D) fun d => (k (e * D + d)).toNat * (f d r).toNat := by
  rw [xorAll_zero fun d m => by rw [none d (mem_between.1 m).2, Bool.toNat_false, Nat.zero_mul], Nat.xor_zero, is r hr]

theorem both_ways {P : Prop} {x : Bool} (h : x = false) (h' : x = true) : P := by rw [h] at h'; cases h'

theorem by_next (none : ∀ v, d ≤ v → v < D → k (e * D + v) = false) (ge : d + 1 ≤ j) (lt : j < D) : k (e * D + j) = false := none j (by omega) lt

theorem before_more (before : ∀ v, v < d → a (v * m + v) = true → b v = false) (now : b d = false ∨ a (d * m + d) = false) (hv : j < d + 1) (one : a (j * m + j) = true) :
    b j = false := by
  rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hv) with l | rfl
  · exact before j l one
  · rcases now with h | h
    · exact h
    · rw [h] at one; cases one


/-- The row begins as the edge `e` itself. -/
theorem new_row [good : B.Good] (he : e < B.graph.length) (hr : r < B.detectors) (edge : ∀ d, d < B.graph.length → (b (B.detectors + d)).toNat = if d = e then 1 else 0)
    (is : ∀ d, d < B.detectors → (b d).toNat = xorAll (B.ends e) fun v => if v = d then 1 else 0) :
    (b r).toNat = xorAll (B.near r) fun d => (b (B.detectors + d)).toNat := by
  exact (is r hr).trans ((near_one he).symm.trans (xorAll_congr fun d m => edge d (Board.mem_near.1 m).1).symm)

theorem cancel {x y z : Nat} (h : x ^^^ z = y ^^^ z) : x = y := by
  have := congrArg (· ^^^ z) h
  simpa [Nat.xor_assoc] using this

/-- `half_step` in a formula. -/
theorem half_bit {x : Nat → Bool} {u r : Nat} : (if u = r then x r ^^ true else x u).toNat ^^^ (if u < r + 1 then 1 else 0) =
    (x u).toNat ^^^ (if u < r then 1 else 0) := by
  have := half_step (x := x) (y := fun _ => true) (u := u) (r := r)
  simpa using this

theorem half_one {x y : Nat → Bool} (one : y p = true) : (if p = r then x r ^^ y r else x p).toNat ^^^ (if p < r + 1 then 1 else 0) =
    (x p).toNat ^^^ (if p < r then 1 else 0) := by
  have := half_step (x := x) (y := y) (u := p) (r := r)
  rw [one, Bool.toNat_true, Nat.mul_one, Nat.mul_one] at this
  exact this

theorem half_none {x y : Nat → Bool} (hx : x u = false) (hy : y u = false) : (if u = r then x r ^^ y r else x u) = false := by
  split
  · rename_i e; rw [← e, hx, hy]; rfl
  · exact hx

theorem half_some {x y : Nat → Bool} (h : (if u = r then x r ^^ y r else x u) = true) : x u = true ∨ y u = true := by
  split at h
  · rename_i e; rw [← e] at h; cases hx : x u <;> cases hy : y u <;> simp_all
  · exact .inl h

/-- At the end the place of the new row is empty. -/
theorem half_last (h : (t p).toNat ^^^ (if p < r then 1 else 0) = 1) (all : D + n ≤ r) (hp : p < D) : t p = false := by
  rw [if_pos (by omega)] at h
  cases l : t p <;> simp_all

theorem half_near {x y : Nat → Bool} {l : List Nat} : (xorAll l fun i => (if D + i = r then x r ^^ y r else x (D + i)).toNat ^^^ (if D + i < r + 1 then 1 else 0) * (y (D + i)).toNat) =
    xorAll l fun i => (x (D + i)).toNat ^^^ (if D + i < r then 1 else 0) * (y (D + i)).toNat :=
  xorAll_congr fun _ _ => half_step

theorem row_step (h : ∀ u, u < D → (b u).toNat ^^^ (if u < r then 1 else 0) * (a (d * m + u)).toNat =
      xorAll (B.near u) fun i => (b (D + i)).toNat ^^^ (if D + i < r then 1 else 0) * (a (d * m + (D + i))).toNat) (hu : u < D) :
    (if u = r then b r ^^ a (d * m + r) else b u).toNat ^^^ (if u < r + 1 then 1 else 0) * (a (d * m + u)).toNat =
      xorAll (B.near u) fun i => (if D + i = r then b r ^^ a (d * m + r) else b (D + i)).toNat ^^^ (if D + i < r + 1 then 1 else 0) * (a (d * m + (D + i))).toNat := by
  rw [half_near (x := b) (y := fun u => a (d * m + u)), half_step (x := b) (y := fun u => a (d * m + u))]; exact h u hu

theorem edge_step (one : ∀ i, i < n → b (D + i) = true → done i = true) (new : New D n m done t a k) (hd : d < D) (hi : i < n)
    (h : (if D + i = r then b r ^^ a (d * m + r) else b (D + i)) = true) : done i = true := by
  rcases half_some (x := b) (y := fun u => a (d * m + u)) h with h | h
  · exact one i hi h
  · cases l : done i with
    | true => rfl
    | false => have h : a (d * m + (D + i)) = true := h; rw [((new i hi l).2 d hd).1] at h; cases h

theorem low_step (before : ∀ v, v < d → a (v * m + v) = true → b v = false) (low : ∀ d, d < D → ∀ r, r < d → a (d * m + r) = false) (hd : d < D) (hv : u < d)
    (one : a (u * m + u) = true) : (if u = r then b r ^^ a (d * m + r) else b u) = false :=
  half_none (x := b) (y := fun u => a (d * m + u)) (before u hv one) (low d hd u hv)

theorem sum_step {c f : Nat → Nat} (h : ∀ u, u < D → c u = (b u).toNat ^^^ (if u < r then 1 else 0) * (a (d * m + u)).toNat ^^^ f u) (hu : u < D) :
    c u = (if u = r then b r ^^ a (d * m + r) else b u).toNat ^^^ (if u < r + 1 then 1 else 0) * (a (d * m + u)).toNat ^^^ f u := by
  rw [half_step (x := b) (y := fun u => a (d * m + u))]; exact h u hu

theorem place_step (h : (b d).toNat ^^^ (if d < r then 1 else 0) = 1) (one : a (d * m + d) = true) :
    (if d = r then b r ^^ a (d * m + r) else b d).toNat ^^^ (if d < r + 1 then 1 else 0) = 1 := by
  rw [half_one (x := b) (y := fun u => a (d * m + u)) one]; exact h

/-- After the last entry the whole row has been added. -/
theorem full_step {x y : Nat → Bool} {c : Nat → Nat} (hu : r < D) (all : D + B.graph.length ≤ p)
    (h : ∀ u, u < D → c u ^^^ (if u < p then 1 else 0) * (y u).toNat = xorAll (B.near u) fun d => (x (D + d)).toNat ^^^ (if D + d < p then 1 else 0) * (y (D + d)).toNat) :
    c r ^^^ (y r).toNat = (xorAll (B.near r) fun d => (x (D + d)).toNat) ^^^ xorAll (B.near r) fun d => (y (D + d)).toNat := by
  have := h r hu
  rw [if_pos (by omega), Nat.one_mul] at this
  rw [this, ← xorAll_xor]
  refine xorAll_congr fun d m => ?_
  have := (Board.mem_near.1 m).1
  rw [if_pos (by omega), Nat.one_mul]

theorem row_added (hu : r < D) (all : D + B.graph.length ≤ p)
    (h : ∀ u, u < D → (b u).toNat ^^^ (if u < p then 1 else 0) * (a (d * W + u)).toNat =
      xorAll (B.near u) fun i => (b (D + i)).toNat ^^^ (if D + i < p then 1 else 0) * (a (d * W + (D + i))).toNat) (hd : d < D)
    (row : ∀ d, d < D → ∀ u, u < D → (a (d * W + u)).toNat = xorAll (B.near u) fun i => (a (d * W + (D + i))).toNat) :
    (b r).toNat = xorAll (B.near r) fun i => (b (D + i)).toNat := by
  have := full_step (x := b) (y := fun u => a (d * W + u)) (c := fun u => (b u).toNat) hu all h
  rw [← row d hd r hu] at this
  exact cancel this

/-- The sum for the edge `e` has the row `d` now, too. -/
theorem sum_added (hu : r < D) (all : D + n ≤ p) (hd : d < D) (new : k (e * D + d) = false)
    (h : ∀ u, u < D → (xorAll (B.ends e) fun v => if v = u then 1 else 0) = (b u).toNat ^^^ (if u < p then 1 else 0) * (a (d * W + u)).toNat ^^^
      xorAll (between 0 D) fun v => (k (e * D + v)).toNat * (a (v * W + u)).toNat) :
    (xorAll (B.ends e) fun v => if v = r then 1 else 0) =
      (b r).toNat ^^^ xorAll (between 0 D) fun v => (if v = d then true else k (e * D + v)).toNat * (a (v * W + r)).toNat := by
  rw [h r hu, if_pos (by omega), Nat.one_mul, more_rows (k := k) (f := fun v => a (v * W + r)) hd new, Nat.xor_assoc]

/-! ## The first one in the new row -/

/-- `p` is the first place with a one before `r`, if there is one. -/
abbrev First (b : Nat → Bool) (D r p : Nat) : Prop := (p = D ∧ ∀ d, d < r → b d = false) ∨ (p < r ∧ b p = true) ∧ ∀ d, d < p → b d = false

theorem first_old (before : First b D r p) (hr : r < D) (either : ((b r).toNat &&& if p ^^^ D < 1 then 1 else 0) = 0) : First b D (r + 1) p := by
  have no : b r = false ∨ ¬p = D := by
    by_cases h : p = D
    · subst h; cases l : b r with
      | false => exact .inl rfl
      | true => rw [l, Nat.xor_self] at either; cases either
    · exact .inr h
  rcases before with ⟨rfl, none⟩ | ⟨⟨lt, one⟩, none⟩
  · refine .inl ⟨rfl, fun d hd => ?_⟩
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hd) with l | rfl
    · exact none d l
    · exact no.resolve_right fun h => h rfl
  · exact .inr ⟨⟨Nat.lt_succ_of_lt lt, one⟩, none⟩

theorem first_new (before : First b D r p) (hr : r < D) (both : ¬((b r).toNat &&& if p ^^^ D < 1 then 1 else 0) = 0) :
    (r = D ∧ ∀ d, d < r + 1 → b d = false) ∨ (r < r + 1 ∧ b r = true) ∧ ∀ d, d < r → b d = false := by
  have one : b r = true := by
    cases l : b r with
    | true => rfl
    | false => rw [l, Bool.toNat_false, Nat.zero_and] at both; exact absurd rfl both
  have yes : p = D := by
    by_cases h : p ^^^ D < 1
    · have h := decide_eq_true h; rw [equal_words] at h; exact of_decide_eq_true h
    · rw [if_neg h, Nat.and_zero] at both; exact absurd rfl both
  rcases before with ⟨_, none⟩ | ⟨⟨lt, _⟩, _⟩
  · exact .inr ⟨⟨Nat.lt_succ_self r, one⟩, none⟩
  · omega

theorem first_last (last : First b D r p) (hp : p < D) : b p = true ∧ ∀ d, d < p → b d = false := by
  rcases last with ⟨h, _⟩ | ⟨⟨_, one⟩, none⟩
  · omega
  · exact ⟨one, none⟩

theorem first_none (last : First b D r p) (hr : r ≤ D) (full : D ≤ r) (no : D ≤ p) : ∀ d, d < D → b d = false := by
  rcases last with ⟨_, none⟩ | ⟨⟨lt, _⟩, _⟩
  · exact fun d hd => none d (Nat.lt_of_lt_of_le hd full)
  · omega

/-! ## What is left of the syndrome -/

theorem left_step (h : ∀ u, u < D → (s u).toNat = (t u).toNat ^^^ (if u < r then 1 else 0) * (b u).toNat ^^^
      xorAll (B.near u) fun i => (t (D + i)).toNat ^^^ (if D + i < r then 1 else 0) * (b (D + i)).toNat) (hu : u < D) :
    (s u).toNat = (if u = r then t r ^^ b r else t u).toNat ^^^ (if u < r + 1 then 1 else 0) * (b u).toNat ^^^
      xorAll (B.near u) fun i => (if D + i = r then t r ^^ b r else t (D + i)).toNat ^^^ (if D + i < r + 1 then 1 else 0) * (b (D + i)).toNat := by
  rw [half_near, half_step]; exact h u hu

theorem take_step (h : (t p).toNat ^^^ (if p < r then 1 else 0) = 1) (one : b p = true) :
    (if p = r then t r ^^ b r else t p).toNat ^^^ (if p < r + 1 then 1 else 0) = 1 := by rw [half_one one]; exact h

theorem free_step (free : ∀ d, d < D → a (d * m + d) = true → t d = false) (before : ∀ v, v < d → a (v * m + v) = true → b v = false) (all : D ≤ d) (hi : i < D)
    (one : a (i * m + i) = true) : (if i = r then t r ^^ b r else t i) = false := half_none (free i hi one) (before i (by omega) one)

theorem left_new (new : New D n m done t a k) (one : ∀ i, i < n → b (D + i) = true → done i = true) (hi : i < n) (h : done i = false) :
    (if D + i = r then t r ^^ b r else t (D + i)) = false := half_none (new i hi h).1 (new_done (f := fun i => b (D + i)) one hi h)

theorem stop_all (none : o = 0 → ∀ v, v < r → t v = false) (zero : o = 0) (full : D ≤ r) (hd : d < D) : t d = false := none zero d (by omega)

theorem left_last (h : ∀ u, u < D → (s u).toNat = (t u).toNat ^^^ (if u < p then 1 else 0) * (b u).toNat ^^^
      xorAll (B.near u) fun i => (t (D + i)).toNat ^^^ (if D + i < p then 1 else 0) * (b (D + i)).toNat) (all : D + B.graph.length ≤ p)
    (row : ∀ u, u < D → (b u).toNat = xorAll (B.near u) fun i => (b (D + i)).toNat) (hr : r < D) :
    (s r).toNat = (t r).toNat ^^^ xorAll (B.near r) fun i => (t (D + i)).toNat := by
  have both : (xorAll (B.near r) fun i => (t (D + i)).toNat ^^^ (if D + i < p then 1 else 0) * (b (D + i)).toNat) =
      (xorAll (B.near r) fun i => (t (D + i)).toNat) ^^^ (b r).toNat := by
    rw [row r hr, ← xorAll_xor]
    refine xorAll_congr fun i m => ?_
    have := (Board.mem_near.1 m).1
    rw [if_pos (by omega), Nat.one_mul]
  rw [h r hr, both, if_pos (by omega), Nat.one_mul]
  rw [Nat.xor_assoc, Nat.xor_comm (b r).toNat, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

theorem edge_left {P : Prop} (light : P → ∀ i, i < n → t (D + i) = true → ∃ j, j < n ∧ T j = true ∧ w i ≤ w j) (heavy : P → ∃ j, j < n ∧ T j = true ∧ w e ≤ w j)
    (one : ∀ i, i < n → b (D + i) = true → done i = true) (order : ∀ i, i < n → (done i = true → w i ≤ w e) ∧ (done i = false → w e ≤ w i)) (hP : P) (hi : i < n)
    (h : (if D + i = r then t r ^^ b r else t (D + i)) = true) : ∃ j, j < n ∧ T j = true ∧ w i ≤ w j := by
  rcases half_some h with h | h
  · exact light hP i hi h
  · obtain ⟨j, hj, hT, le⟩ := heavy hP
    exact ⟨j, hj, hT, Nat.le_trans ((order i hi).1 (one i hi h)) le⟩

/-- The place of the new row is in no sum yet: otherwise the new row would be zero there. -/
theorem unused (first : First b D r p) (hp : p < D) (on : ∀ i, i < n → ∀ d, d < D → k (i * D + d) = true → a (d * m + d) = true)
    (before : ∀ v, v < d → a (v * m + v) = true → b v = false) (all : D ≤ d) (hi : i < n) : k (i * D + p) = false := by
  cases h : k (i * D + p) with
  | false => rfl
  | true => have := before p (by omega) (on i hi p hp h); rw [(first_last first hp).1] at this; cases this

/-- If the first `n` edges are done, and `T` has the syndrome, then nothing is left. -/
theorem nothing [B.Good] (low : ∀ d, d < B.detectors → ∀ r, r < d → a (d * p + r) = false)
    (none : ∀ d, d < B.detectors → a (d * p + d) = false → ∀ r, r < B.detectors → a (d * p + r) = false)
    (free : ∀ d, d < B.detectors → a (d * p + d) = true → t d = false)
    (left : ∀ r, r < B.detectors → (s r).toNat = (t r).toNat ^^^ xorAll (B.near r) fun i => (t (B.detectors + i)).toNat)
    (stop : o = 0 → ∀ r, r < B.detectors → t r = false) (count : ¬o = 0 → (sumAll (between 0 B.graph.length) fun i => (done i).toNat) = n)
    (span : ¬o = 0 → ∀ i, i < B.graph.length → done i = true → ∀ r, r < B.detectors →
      has B i r = xorAll (between 0 B.detectors) fun d => (k (i * B.detectors + d)).toNat * (a (d * p + r)).toNat)
    (le : n ≤ B.graph.length) (ge : B.graph.length ≤ n) (happened : ∀ r, r < B.detectors → (s r).toNat = xorAll (B.near r) fun i => (T i).toNat)
    (hr : r < B.detectors) : t r = false := by
  by_cases h : o = 0
  · exact stop h r hr
  · have all := all_done (n := B.graph.length) (done := done) (by rw [count h]; omega)
    exact spent (k := k) (W := p) low none free left happened (fun i hi _ => span h i hi (all i hi)) (fun i hi _ => span h i hi (all i hi)) hr

/-- **If something is left, then `T` has an edge that is not done, or `e` itself.** -/
theorem heavier [B.Good] (low : ∀ d, d < B.detectors → ∀ r, r < d → a (d * p + r) = false)
    (none : ∀ d, d < B.detectors → a (d * p + d) = false → ∀ r, r < B.detectors → a (d * p + r) = false)
    (free : ∀ d, d < B.detectors → a (d * p + d) = true → t d = false)
    (left : ∀ r, r < B.detectors → (s r).toNat = (t r).toNat ^^^ xorAll (B.near r) fun i => (t (B.detectors + i)).toNat)
    (new : ∀ i, i < B.graph.length → done i = false → t (B.detectors + i) = false ∧ ∀ d, d < B.detectors → a (d * p + (B.detectors + i)) = false ∧ k (i * B.detectors + d) = false)
    (order : ∀ i, i < B.graph.length → (done i = true → w i ≤ w e) ∧ (done i = false → w e ≤ w i)) (empty : t (B.detectors + e) = false)
    (span : ∀ i, i < B.graph.length → done i = true → ¬i = e → ∀ r, r < B.detectors →
      has B i r = xorAll (between 0 B.detectors) fun d => (k (i * B.detectors + d)).toNat * (a (d * p + r)).toNat)
    (happened : ∀ r, r < B.detectors → (s r).toNat = xorAll (B.near r) fun i => (T i).toNat) (hr : r < B.detectors) (some : t r = true) :
    ∃ i, i < B.graph.length ∧ T i = true ∧ w e ≤ w i := by
  refine Classical.byContradiction fun no => ?_
  have := spent (k := k) (W := p) (r := r) low none free left happened (fun i hi h => ?_) (fun i hi h => ?_) hr
  · rw [some] at this; cases this
  · have less : ¬w e ≤ w i := fun l => no ⟨i, hi, h, l⟩
    refine span i hi ?_ fun e => less (by rw [e]; exact Nat.le_refl _)
    cases d : done i with
    | true => rfl
    | false => exact absurd ((order i hi).2 d) less
  · refine span i hi ?_ fun e => by rw [e, empty] at h; cases h
    cases d : done i with
    | true => rfl
    | false => rw [(new i hi d).1] at h; cases h

/-! ## The new row is written -/

/-- A row that is in no sum can change. -/
theorem unused_row {m : Nat} {x : Bool} (unused : k (i * D + p) = false) (hu : u < m) (hr : r < m) :
    (xorAll (between 0 D) fun d => (k (i * D + d)).toNat * (if d * m + u = p * m + r then x else a (d * m + u)).toNat) =
      xorAll (between 0 D) fun d => (k (i * D + d)).toNat * (a (d * m + u)).toNat := by
  refine xorAll_congr fun d _ => ?_
  by_cases h : d = p
  · rw [h, unused, Bool.toNat_false, Nat.zero_mul, Nat.zero_mul]
  · rw [other_place hu hr h]

/-- The row `d` is in no sum of an edge other than `e` that it was not in before. -/
theorem other_sum {f : Nat → Nat} (ne : ¬i = e) (hp : p < D) :
    (xorAll (between 0 D) fun d => (if i * D + d = e * D + p then true else k (i * D + d)).toNat * f d) = xorAll (between 0 D) fun d => (k (i * D + d)).toNat * f d :=
  xorAll_congr fun d m => by rw [other_place (mem_between.1 m).2 hp ne]

theorem same_sum {f : Nat → Nat} : (xorAll (between 0 D) fun d => (if e * D + d = e * D + p then true else k (e * D + d)).toNat * f d) =
    xorAll (between 0 D) fun d => (if d = p then true else k (e * D + d)).toNat * f d := by
  simp only [Nat.add_left_cancel_iff]

theorem own_added (hu : r < D) (all : D + n ≤ p) (hd : d < D) (none : ∀ v, d ≤ v → v < D → k (e * D + v) = false)
    (h : ∀ u, u < D → has B e u = (b u).toNat ^^^ (if u < p then 1 else 0) * (a (d * W + u)).toNat ^^^
      xorAll (between 0 D) fun v => (k (e * D + v)).toNat * (a (v * W + u)).toNat) :
    has B e r = (b r).toNat ^^^ xorAll (between 0 D) fun v => (if e * D + v = e * D + d then true else k (e * D + v)).toNat * (a (v * W + r)).toNat := by
  rw [same_sum]; exact sum_added hu all hd (none d (Nat.le_refl d) hd) h

theorem span_other {x : Bool} (span : ∀ i, i < n → done i = true → ¬i = e → ∀ u, u < D → has B i u = xorAll (between 0 D) fun d => (k (i * D + d)).toNat * (a (d * m + u)).toNat)
    (hi : i < n) (one : done i = true) (ne : ¬i = e) (hp : p < D) (hu : u < D) :
    has B i u = xorAll (between 0 D) fun d => (if i * D + d = e * D + p then x else k (i * D + d)).toNat * (a (d * m + u)).toNat := by
  rw [span i hi one ne u hu]; exact xorAll_congr fun d l => by rw [other_place (mem_between.1 l).2 hp ne]

theorem span_write {x : Bool} (span : ∀ i, i < n → done i = true → ¬i = e → ∀ u, u < D → has B i u = xorAll (between 0 D) fun d => (k (i * D + d)).toNat * (a (d * m + u)).toNat)
    (unused : ∀ i, i < n → k (i * D + p) = false) (all : D ≤ m) (hr : r < m) (hi : i < n) (one : done i = true) (ne : ¬i = e) (hu : u < D) :
    has B i u = xorAll (between 0 D) fun d => (k (i * D + d)).toNat * (if d * m + u = p * m + r then x else a (d * m + u)).toNat := by
  rw [unused_row (unused i hi) (by omega) hr]; exact span i hi one ne u hu

theorem own_write {x : Bool} (own : ∀ u, u < D → has B e u = (b u).toNat ^^^ xorAll (between 0 D) fun d => (k (e * D + d)).toNat * (a (d * m + u)).toNat)
    (unused : ∀ i, i < n → k (i * D + p) = false) (all : D ≤ m) (hr : r < m) (he : e < n) (hu : u < D) :
    has B e u = (b u).toNat ^^^ xorAll (between 0 D) fun d => (k (e * D + d)).toNat * (if d * m + u = p * m + r then x else a (d * m + u)).toNat := by
  rw [unused_row (unused e he) (by omega) hr]; exact own u hu

theorem written (upto : ∀ u, u < r → a (p * m + u) = b u) (all : D + n ≤ r) (hp : p < D) (one : b p = true) : a (p * m + p) = true := by rw [upto p (by omega), one]

theorem by_other {x : Bool} (new : New D n m done t a k) (he : done e = true) (hi : i < n) (h : done i = false) (hd : d < D) (hp : p < D) :
    (if i * D + d = e * D + p then x else k (i * D + d)) = false := by
  rw [other_place hd hp fun e' => by rw [e', he] at h; cases h]; exact ((new i hi h).2 d hd).2

theorem by_later {x : Bool} (none : ∀ v, d ≤ v → v < D → k (e * D + v) = false) (ge : d + 1 ≤ j) (lt : j < D) : (if e * D + j = e * D + d then x else k (e * D + j)) = false := by
  rw [if_neg (by omega)]; exact none j (by omega) lt

theorem by_on (on : ∀ i, i < n → ∀ d, d < D → k (i * D + d) = true → a (d * m + d) = true) (h : (if i * D + d = e * D + p then true else k (i * D + d)) = true)
    (now : a (p * m + p) = true) (hi : i < n) (hd : d < D) (hp : p < D) : a (d * m + d) = true := by
  by_cases l : d = p
  · rw [l]; exact now
  · refine on i hi d hd ?_
    rwa [if_neg fun e => l ((same_place hd hp).mp e).2] at h

theorem write_same (upto : ∀ u, u < r → a (p * m + u) = b u) (hu : u < r + 1) : (if p * m + u = p * m + r then b r else a (p * m + u)) = b u := by
  by_cases h : u = r
  · rw [if_pos (by rw [h]), h]
  · rw [if_neg (by omega)]; exact upto u (by omega)

theorem write_row {x : Bool} (row : ∀ d, d < D → ¬d = p → ∀ u, u < D → (a (d * (D + B.graph.length) + u)).toNat = xorAll (B.near u) fun i => (a (d * (D + B.graph.length) + (D + i))).toNat)
    (hr : r < D + B.graph.length) (hd : d < D) (ne : ¬d = p) (hu : u < D) :
    (if d * (D + B.graph.length) + u = p * (D + B.graph.length) + r then x else a (d * (D + B.graph.length) + u)).toNat =
      xorAll (B.near u) fun i => (if d * (D + B.graph.length) + (D + i) = p * (D + B.graph.length) + r then x else a (d * (D + B.graph.length) + (D + i))).toNat := by
  rw [other_place (by omega) hr ne, row d hd ne u hu]
  exact xorAll_congr fun i l => by rw [other_place (Nat.add_lt_add_left (Board.mem_near.1 l).1 D) hr ne]

theorem write_low (low : ∀ d, d < D → ∀ u, u < d → a (d * (D + n) + u) = false) (first : ∀ d, d < p → b d = false) (hr : r < D + n) (hd : d < D) (hu : u < d) :
    (if d * (D + n) + u = p * (D + n) + r then b r else a (d * (D + n) + u)) = false := by
  split
  · rename_i h
    obtain ⟨e, e'⟩ := (same_place (by omega) hr).mp h
    rw [← e']; exact first u (e ▸ hu)
  · exact low d hd u hu

theorem write_none {x : Bool} (none : ∀ d, d < D → ¬d = p → a (d * (D + n) + d) = false → ∀ u, u < D → a (d * (D + n) + u) = false) (hr : r < D + n) (hd : d < D) (ne : ¬d = p)
    (zero : (if d * (D + n) + d = p * (D + n) + r then x else a (d * (D + n) + d)) = false) (hu : u < D) :
    (if d * (D + n) + u = p * (D + n) + r then x else a (d * (D + n) + u)) = false := by
  rw [other_place (by omega) hr ne] at zero ⊢; exact none d hd ne zero u hu

theorem write_free {x : Bool} (free : ∀ d, d < D → a (d * (D + n) + d) = true → t d = false) (empty : t p = false) (hr : r < D + n) (hd : d < D)
    (one : (if d * (D + n) + d = p * (D + n) + r then x else a (d * (D + n) + d)) = true) : t d = false := by
  by_cases h : d = p
  · rw [h, empty]
  · rw [other_place (by omega) hr h] at one; exact free d hd one

theorem write_new (new : New D n (D + n) done t a k) (one : ∀ i, i < n → b (D + i) = true → done i = true) (hr : r < D + n) (hi : i < n) (zero : done i = false) (hd : d < D) :
    (if d * (D + n) + (D + i) = p * (D + n) + r then b r else a (d * (D + n) + (D + i))) = false := by
  split
  · rename_i h
    rw [← ((same_place (by omega) hr).mp h).2]; exact new_done (f := fun i => b (D + i)) one hi zero
  · exact ((new i hi zero).2 d hd).1

theorem write_on (on : ∀ i, i < n → ∀ d, d < D → k (i * D + d) = true → a (d * (D + n) + d) = true) (one : b p = true) (hr : r < D + n) (hi : i < n) (hd : d < D)
    (h : k (i * D + d) = true) : (if d * (D + n) + d = p * (D + n) + r then b r else a (d * (D + n) + d)) = true := by
  split
  · rename_i l
    obtain ⟨e, e'⟩ := (same_place (by omega) hr).mp l
    rw [← e', e, one]
  · exact on i hi d hd h

/-! ## After the edge -/

theorem row_last (row : ∀ d, d < D → ¬d = p → ∀ u, u < D → (a (d * (D + B.graph.length) + u)).toNat = xorAll (B.near u) fun i => (a (d * (D + B.graph.length) + (D + i))).toNat)
    (upto : ∀ u, u < r → a (p * (D + B.graph.length) + u) = b u) (all : D + B.graph.length ≤ r)
    (new : ∀ u, u < D → (b u).toNat = xorAll (B.near u) fun i => (b (D + i)).toNat) (hd : d < D) (hu : u < D) :
    (a (d * (D + B.graph.length) + u)).toNat = xorAll (B.near u) fun i => (a (d * (D + B.graph.length) + (D + i))).toNat := by
  by_cases h : d = p
  · rw [h, upto u (by omega), new u hu]
    refine xorAll_congr fun i l => ?_
    have := (Board.mem_near.1 l).1
    rw [upto (D + i) (by omega)]
  · exact row d hd h u hu

theorem none_last (none : ∀ d, d < D → ¬d = p → a (d * m + d) = false → ∀ u, u < D → a (d * m + u) = false) (upto : ∀ u, u < r → a (p * m + u) = b u) (all : D + n ≤ r)
    (one : b p = true) (hd : d < D) (zero : a (d * m + d) = false) (hu : u < D) : a (d * m + u) = false := by
  by_cases h : d = p
  · rw [h, upto p (by omega), one] at zero; cases zero
  · exact none d hd h zero u hu

/-- The new row is in the sum for the edge `e`, and the other sums are as before. -/
theorem span_last (span : ∀ i, i < n → done i = true → ¬i = e → ∀ u, u < D → has B i u = xorAll (between 0 D) fun d => (k (i * D + d)).toNat * (a (d * m + u)).toNat)
    (own : ∀ u, u < D → has B e u = (b u).toNat ^^^ xorAll (between 0 D) fun d => (k (e * D + d)).toNat * (a (d * m + u)).toNat)
    (upto : ∀ u, u < r → a (p * m + u) = b u) (all : D ≤ r) (unused : ∀ i, i < n → k (i * D + p) = false) (he : e < n) (hp : p < D) (hi : i < n) (one : done i = true)
    (hu : u < D) : has B i u = xorAll (between 0 D) fun d => (if i * D + d = e * D + p then true else k (i * D + d)).toNat * (a (d * m + u)).toNat := by
  by_cases h : i = e
  · rw [h, same_sum, more_rows (k := k) (f := fun d => a (d * m + u)) hp (unused e he), upto u (by omega)]; exact own u hu
  · rw [other_sum h hp]; exact span i hi one h u hu

/-- Without a new row the edge `e` is a sum of the rows that are there. -/
theorem span_none (span : ∀ i, i < n → done i = true → ¬i = e → ∀ u, u < D → has B i u = xorAll (between 0 D) fun d => (k (i * D + d)).toNat * (a (d * m + u)).toNat)
    (own : ∀ u, u < D → has B e u = (b u).toNat ^^^ xorAll (between 0 D) fun d => (k (e * D + d)).toNat * (a (d * m + u)).toNat)
    (none : ∀ u, u < D → b u = false) (hi : i < n) (one : done i = true) (hu : u < D) :
    has B i u = xorAll (between 0 D) fun d => (k (i * D + d)).toNat * (a (d * m + u)).toNat := by
  by_cases h : i = e
  · rw [h, own u hu, none u hu, Bool.toNat_false, Nat.zero_xor]
  · exact span i hi one h u hu

/-! ## The answer -/

theorem stop_more (before : ∀ d, d < r → t d = false) (now : t r = false) (hd : d < r + 1) : t d = false := by
  rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hd) with l | rfl
  · exact before d l
  · exact now

theorem read_more {x : Nat → Bool} {y : Bool} (upto : ∀ d, d < r → x d = t (D + d)) (now : t (D + r) = y) (hd : d < r + 1) : (if d = r then y else x d) = t (D + d) := by
  by_cases h : d = r
  · rw [if_pos h, h, now]
  · rw [if_neg h]; exact upto d (by omega)

theorem read_flips {x : Nat → Bool} {f : Nat → Nat} {y : Bool} {z : Nat} (before : z = xorAll (between 0 r) fun d => (x d).toNat * f d) :
    z ^^^ y.toNat * f r = xorAll (between 0 (r + 1)) fun d => (if d = r then y else x d).toNat * f d := by
  rw [xor_next, if_pos rfl, before]
  exact congrArg (· ^^^ _) (xorAll_in fun d _ l => by rw [if_neg (by omega)])

theorem read_none {x : Nat → Bool} {f : Nat → Nat} {z : Nat} (before : z = xorAll (between 0 r) fun d => (x d).toNat * f d) :
    z = xorAll (between 0 (r + 1)) fun d => (if d = r then false else x d).toNat * f d := by
  rw [← read_flips before, Bool.toNat_false, Nat.zero_mul, Nat.xor_zero]

/-- If `T` has the syndrome, then every bit of it is a sum over the edges near this detector. -/
theorem bits_near [good : B.Good] {z : Nat} (same : ∀ d, d < B.detectors → s d = z.testBit d) (is : B.graph.syndrome T = z) (r : Nat) (hr : r < B.detectors) :
    (s r).toNat = xorAll (B.near r) fun i => (T i).toNat := by rw [same r hr, ← is]; exact good.syndrome T r

/-- **At the end** the correction has the syndrome, and the answer is what it flips. -/
theorem finished [good : B.Good] {z out : Nat} {x : Choice} (known : z < 2 ^ B.detectors) (same : ∀ d, d < B.detectors → s d = z.testBit d)
    (left : ∀ r, r < B.detectors → (s r).toNat = (t r).toNat ^^^ xorAll (B.near r) fun i => (t (B.detectors + i)).toNat)
    (read : ∀ i, i < n → x i = t (B.detectors + i)) (flips : out = xorAll (between 0 n) fun d => (x d).toNat * B.flips d) (le : n ≤ B.graph.length) (ge : B.graph.length ≤ n)
    (empty : ∀ r, r < p → t r = false) (full : B.detectors ≤ p)
    (light : (∀ d, d < B.detectors → (s d).toNat = xorAll (B.near d) fun d => (T d).toNat) →
      ∀ i, i < B.graph.length → t (B.detectors + i) = true → ∃ j, j < B.graph.length ∧ T j = true ∧ w i ≤ w j) :
    B.graph.syndrome x = z ∧ B.graph.observables x = out ∧
      (B.graph.syndrome T = z → ∀ i, i < B.graph.length → x i = true → ∃ j, j < B.graph.length ∧ T j = true ∧ w i ≤ w j) := by
  obtain rfl : n = B.graph.length := Nat.le_antisymm le ge
  refine ⟨Nat.eq_of_testBit_eq fun r => ?_, by rw [flips_sum, flips], fun is i hi one => light (bits_near same is) i hi (by rw [← read i hi, one])⟩
  have bit := good.syndrome x r
  by_cases hr : r < B.detectors
  · have now := left r hr
    rw [empty r (by omega), Bool.toNat_false, Nat.zero_xor, same r hr] at now
    rw [xorAll_congr fun i m => by rw [read i (Board.mem_near.1 m).1], ← now] at bit
    revert bit
    cases (B.graph.syndrome x).testBit r <;> cases z.testBit r <;> decide
  · rw [xorAll_zero fun i m => absurd (good.ends_lt (Board.mem_near.1 m).2) hr] at bit
    rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le known (Nat.pow_le_pow_right (by decide) (Nat.not_lt.1 hr)))]
    revert bit
    cases (B.graph.syndrome x).testBit r <;> decide

end DecoderProof.IR.Named.Eliminate
