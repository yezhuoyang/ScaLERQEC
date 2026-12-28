import LogicalQ.Closed
/-!
# The same search, for the kernel of Lean

`closedSets` is a list.  Here is the sum of a number for each of its members, without the list, in the form that the kernel evaluates fast: each number is evaluated
before it is used (`force`), and a set is given up if more detectors are lit than its last edges can put out.  `counts_right` says that it is the sum over the list, and
`sum_counts` that it counts three kinds at once.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open DecoderProof (Graph)

/-- `f x`, where `x` is evaluated first. -/
noncomputable def force (x : ℕ) (f : ℕ → ℕ) : ℕ := Nat.rec (f 0) (fun n _ => f (Nat.succ n)) x

theorem force_eq (x : ℕ) (f : ℕ → ℕ) : force x f = f x := by cases x <;> rfl

/-- The edges at a detector: the bit of each edge, the edge as a state, the number of its detectors, and the bits of its other detectors. -/
inductive Around
  | done : Around
  | more (bit mark ends : ℕ) (others : List ℕ) (l : Around) : Around

/-- To find the last detector that is lit: states below `t` are on the left side. -/
inductive Turns
  | row (l : Around) : Turns
  | at (t : ℕ) (left right : Turns) : Turns

def Around.marks : Around → List ℕ
  | .done => []
  | .more _ m _ _ l => m :: l.marks

/-- What is said about each edge at the detector `d` is true. -/
def Around.fits (n D d : ℕ) : Around → Bool
  | .done => true
  | .more b m a o l => b == m % 2 ^ n && decide (m < 2 ^ (n + D)) && a == o.length + 1 && o.all (fun r => r == 2 ^ r.log2) &&
      decide (((n + d) :: o.map Nat.log2).Nodup) && ((n + d) :: o.map Nat.log2).all (fun r => decide (n ≤ r ∧ r < n + D)) &&
      m == ((n + d) :: o.map Nat.log2).foldr (fun r s => 2 ^ r ^^^ s) b && l.fits n D d

/-- The rows of the detectors from `lo` to `hi - 1`. -/
def Turns.fits (near : List (List ℕ)) (n D : ℕ) : Turns → ℕ → ℕ → Bool
  | .row l, lo, hi => hi == lo + 1 && l.marks == near.getD lo [] && l.fits n D lo
  | .at t a b, lo, hi => t == 2 ^ (n + (t.log2 - n)) && a.fits near n D lo (t.log2 - n) && b.fits near n D (t.log2 - n) hi

noncomputable def rowOf (T : Turns) (y : ℕ) : Around := Turns.rec (fun l => l) (fun t _ _ a b => Bool.rec a b (Nat.ble t y)) T

/-- How many of an edge's detectors are lit, if its first one is. -/
noncomputable def lits (y : ℕ) (o : List ℕ) : ℕ := List.rec 1 (fun r _ c => Bool.rec (Nat.succ c) c (Nat.beq (Nat.land y r) 0)) o

/-- `l` detectors are lit, and `most` may be lit after the next edge. -/
noncomputable def addUp (go : ℕ → ℕ → ℕ → ℕ) (most y l : ℕ) (row : Around) : ℕ → ℕ :=
  Around.rec (fun _ => 0) (fun b m a o _ rest g => Bool.rec (rest g)
    (force (Nat.lor g b) fun g' => Nat.add
      (force (Nat.sub (Nat.add l a) (Nat.mul 2 (lits y o))) fun l' => Bool.rec 0 (force (Nat.xor y m) fun y' => go y' l' g') (Nat.ble l' most)) (rest g'))
    (Nat.beq (Nat.land g b) 0)) row

/-- The sum of `code` over all sets with up to `k` more edges. -/
noncomputable def counts (code : ℕ → ℕ) (T : Turns) (w k : ℕ) : ℕ → ℕ → ℕ → ℕ :=
  Nat.rec (fun y l _ => Bool.rec 0 (code y) (Nat.beq l 0))
    (fun k go y l g => Bool.rec (addUp go (Nat.mul w k) y l (rowOf T y) g) (code y) (Nat.beq l 0)) k

/-! ## The detectors that are lit -/

/-- How many detectors are lit. -/
def lit (n D y : ℕ) : ℕ := many D fun j => y.testBit (n + j)

section
variable {near : List (List ℕ)} {n D w k d : ℕ} {code : ℕ → ℕ} {T : Turns}

theorem ble_eq (a b : ℕ) : Nat.ble a b = decide (a ≤ b) := by
  by_cases l : a ≤ b
  · rw [decide_eq_true l]; exact Nat.ble_eq_true_of_le l
  · rw [decide_eq_false l, Bool.eq_false_iff]; exact fun h => l (Nat.le_of_ble_eq_true h)

theorem beq_eq (a b : ℕ) : Nat.beq a b = decide (a = b) := by
  by_cases l : a = b
  · rw [decide_eq_true l, l]; exact Nat.beq_refl b
  · rw [decide_eq_false l, Bool.eq_false_iff]; exact fun h => l (Nat.eq_of_beq_eq_true h)

theorem size_none : ∀ {n : ℕ}, many n (fun _ => false) = 0 := by
  intro n; induction n with
  | zero => rfl
  | succ n ih => rw [many, ih]; rfl

theorem lit_xor (y m : ℕ) : lit n D (y ^^^ m) + 2 * (many D fun j => y.testBit (n + j) && m.testBit (n + j)) = lit n D y + lit n D m := by
  have h := @size_xor D (fun j => y.testBit (n + j)) fun j => m.testBit (n + j)
  have e : lit n D (y ^^^ m) = many D fun j => y.testBit (n + j) ^^ m.testBit (n + j) := size_congr fun j _ => Nat.testBit_xor ..
  rw [e]; simp only [lit]; omega

theorem lit_zero {y : ℕ} (small : y < 2 ^ (n + D)) : lit n D y = 0 ↔ y < 2 ^ n := by
  constructor
  · intro h
    refine Nat.lt_pow_two_of_testBit _ fun i hi => ?_
    by_cases l : i < n + D
    · have := size_zero h (i - n) (by omega)
      rwa [show n + (i - n) = i by omega] at this
    · exact Nat.testBit_lt_two_pow (small.trans_le (Nat.pow_le_pow_right (by decide) (Nat.not_lt.1 l)))
  · intro h
    refine Nat.le_zero.1 ((size_mono (y := fun _ => false) fun j _ t => ?_).trans (le_of_eq size_none))
    rw [Nat.testBit_lt_two_pow (h.trans_le (Nat.pow_le_pow_right (by decide) (by omega)))] at t
    cases t

/-- Counting along a list of places. -/
theorem many_list {x : ℕ → Bool} : ∀ {L : List ℕ}, L.Nodup → (∀ r ∈ L, n ≤ r ∧ r < n + D) →
    many D (fun j => x (n + j) && L.contains (n + j)) = (L.map fun r => (x r).toNat).sum := by
  intro L
  induction L with
  | nil => intro _ _; exact Nat.le_zero.1 ((size_mono (y := fun _ => false) fun j _ t => by simp at t).trans (le_of_eq size_none))
  | cons e L ih =>
    intro nodup inside
    obtain ⟨no, nodup⟩ := List.nodup_cons.1 nodup
    have i1 := ih nodup fun r hr => inside r (List.mem_cons_of_mem _ hr)
    have he := inside e List.mem_cons_self
    rw [List.map_cons, List.sum_cons, ← i1]
    have ne (j : ℕ) (h : j = e - n) : L.contains (n + j) = false := by
      rw [h, show n + (e - n) = e by omega]; simpa using no
    cases hx : x e with
    | false =>
      rw [Bool.toNat_false, Nat.zero_add]
      refine size_congr fun j hj => ?_
      by_cases l : j = e - n
      · rw [ne j l, l, show n + (e - n) = e by omega, hx]; rfl
      · rw [List.contains_cons, beq_eq_false_iff_ne.2 (by omega : n + j ≠ e), Bool.false_or]
    | true =>
      have := size_without (n := D) (a := e - n) (x := fun j => x (n + j) && (e :: L).contains (n + j)) (by omega) (by
        show (x (n + (e - n)) && (e :: L).contains (n + (e - n))) = true
        rw [show n + (e - n) = e by omega, hx]; simp)
      rw [← this, Bool.toNat_true, Nat.add_comm]
      congr 1
      refine size_congr fun j hj => ?_
      by_cases l : j = e - n
      · rw [ne j l, l]; simp
      · show ((x (n + j) && (e :: L).contains (n + j)) && !(j == e - n)) = _
        rw [List.contains_cons, beq_eq_false_iff_ne.2 (by omega : n + j ≠ e), Bool.false_or, beq_eq_false_iff_ne.2 l]; simp

/-- The bits of an edge are those of its detectors. -/
theorem fold_bits {b i : ℕ} (hb : b.testBit i = false) : ∀ {L : List ℕ}, L.Nodup → (L.foldr (fun r s => 2 ^ r ^^^ s) b).testBit i = L.contains i := by
  intro L
  induction L with
  | nil => intro _; exact hb
  | cons r L ih =>
    intro nodup
    obtain ⟨no, nodup⟩ := List.nodup_cons.1 nodup
    rw [List.foldr_cons, Nat.testBit_xor, ih nodup, Nat.testBit_two_pow, List.contains_cons]
    by_cases l : r = i
    · have : L.contains i = false := by rw [← l]; simpa using no
      rw [this, l]; simp
    · rw [decide_eq_false l, beq_eq_false_iff_ne.2 (Ne.symm l), Bool.false_xor, Bool.false_or]

theorem lits_right (y : ℕ) : ∀ {o : List ℕ}, (∀ r ∈ o, r = 2 ^ r.log2) → lits y o = 1 + ((o.map Nat.log2).map fun r => (y.testBit r).toNat).sum := by
  intro o
  induction o with
  | nil => intro _; rfl
  | cons r o ih =>
    intro h
    have e : lits y (r :: o) = Bool.rec (Nat.succ (lits y o)) (lits y o) (Nat.beq (Nat.land y r) 0) := rfl
    have hr := h r List.mem_cons_self
    rw [e, ih fun r hr => h r (List.mem_cons_of_mem _ hr), List.map_cons, List.map_cons, List.sum_cons, beq_eq]
    have bit : Nat.land y r = 0 ↔ y.testBit r.log2 = false := by
      have := @and_bit y r.log2
      rwa [← hr] at this
    by_cases l : y.testBit r.log2 = false
    · rw [decide_eq_true (bit.2 l), l]; simp
    · rw [decide_eq_false fun h => l (bit.1 h), Bool.eq_true_of_not_eq_false l]
      show Nat.succ _ = _
      rw [Bool.toNat_true]; omega

/-- What `fits` says about one edge. -/
structure Edge (n D d b m a : ℕ) (o : List ℕ) : Prop where
  bit : b = m % 2 ^ n
  small : m < 2 ^ (n + D)
  after : ∀ y, y.testBit (n + d) = true → Nat.sub (Nat.add (lit n D y) a) (Nat.mul 2 (lits y o)) = lit n D (y ^^^ m)

theorem Around.edge {b m a : ℕ} {o : List ℕ} {l : Around} (h : (Around.more b m a o l).fits n D d = true) : Edge n D d b m a o ∧ l.fits n D d = true := by
  simp only [Around.fits, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨h1, h2⟩, h3⟩, h5⟩, h6⟩, h7⟩, h0⟩, h9⟩ := h
  have h8 (j : ℕ) (_ : j < D) : m.testBit (n + j) = ((n + d) :: o.map Nat.log2).contains (n + j) := by
    refine (congrArg (·.testBit (n + j)) h0).trans (fold_bits ?_ h6)
    rw [h1, Nat.testBit_mod_two_pow, decide_eq_false (by omega), Bool.false_and]
  have own : lit n D m = a := by
    have := many_list (x := fun _ => true) h6 h7
    rw [h3, lit, size_congr fun j hj => (h8 j hj).trans (Bool.true_and _).symm, this]
    simp [Function.comp_def, Nat.add_comm]
  refine ⟨⟨h1, h2, fun y hy => ?_⟩, h9⟩
  have both : (many D fun j => y.testBit (n + j) && m.testBit (n + j)) = lits y o := by
    rw [size_congr fun j hj => by rw [h8 j hj], many_list (x := y.testBit) h6 h7, lits_right y h5, List.map_cons, List.sum_cons, hy]; rfl
  have := lit_xor (n := n) (D := D) y m
  rw [both, own] at this
  show lit n D y + a - 2 * lits y o = _
  omega

theorem rowOf_right : ∀ {T : Turns} {lo hi : ℕ}, T.fits near n D lo hi = true → ∀ {y : ℕ}, 2 ^ (n + lo) ≤ y → y < 2 ^ (n + hi) →
    (rowOf T y).marks = near.getD (y.log2 - n) [] ∧ (rowOf T y).fits n D (y.log2 - n) = true := by
  intro T
  induction T with
  | row l =>
    intro lo hi h y ge lt
    simp only [Turns.fits, Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨⟨rfl, h1⟩, h2⟩ := h
    have ne : y ≠ 0 := fun h => by rw [h] at ge; exact absurd ge (Nat.not_le.2 (by positivity))
    have e : y.log2 = n + lo := (Nat.log2_eq_iff ne).2 ⟨ge, by rwa [Nat.add_assoc]⟩
    rw [e, Nat.add_sub_cancel_left]
    exact ⟨h1, h2⟩
  | «at» t a b iha ihb =>
    intro lo hi h y ge lt
    simp only [Turns.fits, Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨⟨ht, ha⟩, hb⟩ := h
    have e : rowOf (.at t a b) y = Bool.rec (rowOf a y) (rowOf b y) (Nat.ble t y) := rfl
    rw [e, ble_eq]
    by_cases l : t ≤ y
    · rw [decide_eq_true l]
      exact ihb hb (by rw [← ht]; exact l) lt
    · rw [decide_eq_false l]
      exact iha ha ge (by rw [← ht]; exact Nat.not_le.1 l)

/-! ## It is the same sum -/

theorem spread_none {go : ℕ → ℕ → List ℕ} {y : ℕ} : ∀ {l : List ℕ}, (∀ m ∈ l, ∀ g, go (y ^^^ m) g = []) → ∀ g, spread n go l y g = [] := by
  intro l
  induction l with
  | nil => intro _ g; rfl
  | cons m l ih =>
    intro h g
    have i := ih fun m hm => h m (List.mem_cons_of_mem _ hm)
    rw [spread]; split
    · rw [h m List.mem_cons_self, i]; rfl
    · exact i g

/-- Each edge in the table is a state with at most `w` detectors. -/
def Light (near : List (List ℕ)) (n D w : ℕ) : Prop := ∀ d, ∀ m ∈ near.getD d [], m < 2 ^ (n + D) ∧ lit n D m ≤ w

/-- **Nothing is given up that could be finished.** -/
theorem search_none (light : Light near n D w) : ∀ k y g, y < 2 ^ (n + D) → w * k < lit n D y → search near n k y g = [] := by
  intro k
  induction k with
  | zero =>
    intro y g small l
    rw [search, if_neg]
    intro h; have := (lit_zero small).2 h; omega
  | succ k ih =>
    intro y g small l
    rw [search, if_neg fun h => by have := (lit_zero small).2 h; omega]
    refine spread_none (fun m hm g => ?_) g
    obtain ⟨h1, h2⟩ := light _ m hm
    refine ih _ g (Nat.xor_lt_two_pow small h1) ?_
    have h := lit_xor (n := n) (D := D) y m
    have : (many D fun j => y.testBit (n + j) && m.testBit (n + j)) ≤ lit n D m := size_mono fun j _ h => (Bool.and_eq_true _ _ ▸ h).2
    rw [Nat.mul_succ] at l
    omega

theorem addUp_right {go : ℕ → ℕ → ℕ → ℕ} {list : ℕ → ℕ → List ℕ} {most y : ℕ} (small : y < 2 ^ (n + D)) (is : y.testBit (n + d) = true)
    (same : ∀ y g, y < 2 ^ (n + D) → go y (lit n D y) g = ((list y g).map code).sum) (none : ∀ y g, y < 2 ^ (n + D) → most < lit n D y → list y g = []) :
    ∀ {l : Around}, l.fits n D d = true → ∀ g, addUp go most y (lit n D y) l g = ((spread n list l.marks y g).map code).sum := by
  intro l
  induction l with
  | done => intro _ g; rfl
  | more b m a o l ih =>
    intro h g
    obtain ⟨edge, h⟩ := Around.edge h
    have e : addUp go most y (lit n D y) (.more b m a o l) g = Bool.rec (addUp go most y (lit n D y) l g)
      (force (Nat.lor g b) fun g' => Nat.add (force (Nat.sub (Nat.add (lit n D y) a) (Nat.mul 2 (lits y o))) fun l' =>
        Bool.rec 0 (force (Nat.xor y m) fun y' => go y' l' g') (Nat.ble l' most)) (addUp go most y (lit n D y) l g')) (Nat.beq (Nat.land g b) 0) := rfl
    have next := Nat.xor_lt_two_pow small edge.small
    rw [e, Around.marks, spread, edge.bit, beq_eq]
    by_cases z : g &&& m % 2 ^ n = 0
    · rw [decide_eq_true (show Nat.land g (m % 2 ^ n) = 0 from z), if_pos z, List.map_append, List.sum_append]
      simp only [force_eq, edge.after y is, ble_eq]
      rw [ih h, show Nat.lor g (m % 2 ^ n) = g ||| m % 2 ^ n from rfl]
      show (_ : ℕ) + _ = _
      congr 1
      by_cases l' : lit n D (y ^^^ m) ≤ most
      · rw [decide_eq_true l', ← same _ _ next]; rfl
      · rw [decide_eq_false l', none _ _ next (Nat.not_le.1 l')]; rfl
    · rw [decide_eq_false (show ¬ Nat.land g (m % 2 ^ n) = 0 from z), if_neg z]
      exact ih h g

/-- **It is the sum over the list.** -/
theorem counts_right (fits : T.fits near n D 0 D = true) (light : Light near n D w) :
    ∀ k y g, y < 2 ^ (n + D) → counts code T w k y (lit n D y) g = ((search near n k y g).map code).sum := by
  intro k
  induction k with
  | zero =>
    intro y g small
    show Bool.rec (motive := fun _ => ℕ) 0 (code y) (Nat.beq (lit n D y) 0) = _
    rw [beq_eq, search]
    by_cases l : y < 2 ^ n
    · rw [decide_eq_true ((lit_zero small).2 l), if_pos l]; simp
    · rw [decide_eq_false fun h => l ((lit_zero small).1 h), if_neg l]; rfl
  | succ k ih =>
    intro y g small
    show Bool.rec (motive := fun _ => ℕ) (addUp (counts code T w k) (Nat.mul w k) y (lit n D y) (rowOf T y) g) (code y) (Nat.beq (lit n D y) 0) = _
    rw [beq_eq, search]
    by_cases l : y < 2 ^ n
    · rw [decide_eq_true ((lit_zero small).2 l), if_pos l]; simp
    · rw [decide_eq_false fun h => l ((lit_zero small).1 h), if_neg l]
      have ne : y ≠ 0 := fun h => l (by rw [h]; positivity)
      obtain ⟨h1, h2⟩ := rowOf_right fits (y := y) (by simpa using l) small
      have le : n ≤ y.log2 := (Nat.le_log2 ne).2 (Nat.not_lt.1 l)
      show addUp (counts code T w k) (w * k) y (lit n D y) (rowOf T y) g = _
      rw [addUp_right small (by rw [Nat.add_sub_cancel' le]; exact Nat.testBit_log2 ne) ih (search_none light k) h2, h1]
end

/-! ## Three kinds at once -/

/-- One number for each kind: `0`, `1`, `B` and `B²`. -/
def digit (B kind : ℕ) : ℕ := match kind with | 0 => 0 | 1 => 1 | 2 => B | _ => B * B

/-- `a` members of the list are of the kind 1, `b` of the kind 2, and all others of the kind 0. -/
structure Tally (kind : ℕ → ℕ) (l : List ℕ) (a b : ℕ) : Prop where
  most : ∀ y ∈ l, kind y ≤ 2
  one : (l.filter fun y => kind y == 1).length = a
  two : (l.filter fun y => kind y == 2).length = b

theorem sum_counts {kind : ℕ → ℕ} {B a b : ℕ} (ha : a < B) (hb : b < B) {l : List ℕ} (short : l.length < B) (sum : (l.map fun y => digit B (kind y)).sum = a + B * b) :
    Tally kind l a b := by
  have key : ∀ l : List ℕ, ∃ c, (l.map fun y => digit B (kind y)).sum =
      (l.filter fun y => kind y == 1).length + B * ((l.filter fun y => kind y == 2).length + B * c) ∧ (c = 0 → ∀ y ∈ l, kind y ≤ 2) := by
    intro l
    induction l with
    | nil => exact ⟨0, by simp⟩
    | cons y l ih =>
      obtain ⟨c, h1, h2⟩ := ih
      rcases (by omega : kind y = 0 ∨ kind y = 1 ∨ kind y = 2 ∨ 3 ≤ kind y) with h | h | h | h
      · exact ⟨c, by rw [List.map_cons, List.sum_cons, h1, h]; simp [h, digit], fun h0 => by simpa [h] using h2 h0⟩
      · exact ⟨c, by rw [List.map_cons, List.sum_cons, h1, h]; simp [h, digit]; ring, fun h0 => by simpa [h] using h2 h0⟩
      · exact ⟨c, by rw [List.map_cons, List.sum_cons, h1, h]; simp [h, digit]; ring, fun h0 => by simpa [h] using h2 h0⟩
      · refine ⟨c + 1, ?_, fun h0 => by omega⟩
        have d : digit B (kind y) = B * B := by unfold digit; split <;> omega
        rw [List.map_cons, List.sum_cons, d, h1, List.filter_cons, List.filter_cons, if_neg (by simp; omega), if_neg (by simp; omega)]; ring
  obtain ⟨c, h1, h2⟩ := key l
  have few : (l.filter fun y => kind y == 1).length < B := (List.length_filter_le _ _).trans_lt short
  rw [sum] at h1
  have e1 := congrArg (· % B) h1
  have e2 := congrArg (· / B) h1
  simp only [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt few, Nat.add_mul_div_left _ _ (by omega : 0 < B), Nat.div_eq_of_lt ha,
    Nat.div_eq_of_lt few, Nat.zero_add] at e1 e2
  have c0 : c = 0 := by
    by_contra h
    have : B * 1 ≤ B * c := Nat.mul_le_mul_left _ (Nat.one_le_iff_ne_zero.2 h)
    omega
  exact ⟨h2 c0, e1.symm, by rw [e2, c0]; simp⟩

section
variable {near : List (List ℕ)} {n r : ℕ}

theorem spread_short {go : ℕ → ℕ → List ℕ} {M : ℕ} (h : ∀ y g, (go y g).length ≤ M) : ∀ (l : List ℕ) (y g : ℕ), (spread n go l y g).length ≤ l.length * M := by
  intro l
  induction l with
  | nil => intro y g; simp [spread]
  | cons m l ih =>
    intro y g
    rw [spread, List.length_cons, Nat.add_mul, Nat.one_mul]
    split
    · rw [List.length_append]; have := h (y ^^^ m) (g ||| m % 2 ^ n); have := ih y (g ||| m % 2 ^ n); omega
    · have := ih y g; omega

theorem search_short (rows : ∀ d, (near.getD d []).length ≤ r) (pos : 0 < r) : ∀ k y g, (search near n k y g).length ≤ r ^ k := by
  intro k
  induction k with
  | zero => intro y g; rw [search]; split <;> simp
  | succ k ih =>
    intro y g
    rw [search]
    split
    · exact Nat.one_le_pow _ _ pos
    · refine (spread_short ih _ _ _).trans ?_
      rw [Nat.pow_succ, Nat.mul_comm]; exact Nat.mul_le_mul_left _ (rows _)
end

/-- The sum for one first edge after the other.  `g` has the bits of the edges up to the first one. -/
noncomputable def countFrom (code : ℕ → ℕ) (T : Turns) (n D w k : ℕ) (l : List ℕ) : ℕ → ℕ :=
  List.rec (fun _ => 0) (fun m _ rest g => Nat.add (force m fun m => force (lit n D m) fun l => force g fun g' => counts code T w k m l g')
    (force (Nat.add (Nat.mul 2 g) 1) rest)) l

/-- The sum over the sets whose first edge is one of `lo`, …, `hi - 1` is `v`. -/
def Portion (near : List (List ℕ)) (G : Graph) (n k : ℕ) (code : ℕ → ℕ) (lo hi v : ℕ) : Prop :=
  (((List.range' lo (hi - lo)).flatMap fun i => search near n k (mark G n i) (2 ^ (i + 1) - 1)).map code).sum = v

/-- No row is longer than `r`, and each edge in it is a state with at most `w` detectors. -/
def light (near : List (List ℕ)) (n D w r : ℕ) : Bool :=
  near.all fun l => decide (l.length ≤ r) && l.all fun m => decide (m < 2 ^ (n + D)) && decide (lit n D m ≤ w)

section
variable {near : List (List ℕ)} {G : Graph} {n D w k r B a b v u lo mid hi : ℕ} {code kind : ℕ → ℕ} {T : Turns}

theorem light_rows (h : light near n D w r = true) : Light near n D w ∧ ∀ d, (near.getD d []).length ≤ r := by
  simp only [light, List.all_eq_true, Bool.and_eq_true, decide_eq_true_eq] at h
  have row (d : ℕ) : near.getD d [] ∈ near ∨ near.getD d [] = [] := by
    by_cases l : d < near.length
    · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem l]; exact .inl (List.getElem_mem l)
    · rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none (by omega)]; exact .inr rfl
  constructor
  · intro d m hm
    rcases row d with h1 | h1
    · exact (h _ h1).2 m hm
    · rw [h1] at hm; cases hm
  · intro d
    rcases row d with h1 | h1
    · exact (h _ h1).1
    · rw [h1]; exact Nat.zero_le _

theorem mark_lt (dets : ∀ e ∈ G, e.dets < 2 ^ D) {i : ℕ} (hi : i < n) : mark G n i < 2 ^ (n + D) := by
  have h1 : 2 ^ i < 2 ^ n := Nat.pow_lt_pow_right (by decide) hi
  have h2 : G[i]?.elim 0 DecoderProof.Edge.dets + 1 ≤ 2 ^ D := by
    cases h : G[i]? with
    | none => exact Nat.one_le_two_pow
    | some e => exact dets e (List.mem_of_getElem? h)
  have := Nat.mul_le_mul_left (2 ^ n) h2
  rw [mark, Nat.pow_add]; rw [Nat.mul_add, Nat.mul_one] at this; omega

theorem countFrom_right (fits : T.fits near n D 0 D = true) (li : Light near n D w) (dets : ∀ e ∈ G, e.dets < 2 ^ D) : ∀ (m lo : ℕ), lo + m ≤ n →
    countFrom code T n D w k ((List.range' lo m).map (mark G n)) (2 ^ (lo + 1) - 1) =
      (((List.range' lo m).flatMap fun i => search near n k (mark G n i) (2 ^ (i + 1) - 1)).map code).sum := by
  intro m
  induction m with
  | zero => intro lo _; rfl
  | succ m ih =>
    intro lo le
    rw [List.range'_succ, List.map_cons, List.flatMap_cons, List.map_append, List.sum_append, ← ih (lo + 1) (by omega), ← counts_right fits li _ _ _ (mark_lt dets (by omega))]
    have e (m g : ℕ) (l : List ℕ) : countFrom code T n D w k (m :: l) g = Nat.add (force m fun m => force (lit n D m) fun l => force g fun g' => counts code T w k m l g')
      (force (Nat.add (Nat.mul 2 g) 1) (countFrom code T n D w k l)) := rfl
    simp only [force_eq] at e
    have next : Nat.add (Nat.mul 2 (2 ^ (lo + 1) - 1)) 1 = 2 ^ (lo + 1 + 1) - 1 := by
      show 2 * (2 ^ (lo + 1) - 1) + 1 = _
      have : 0 < 2 ^ (lo + 1) := by positivity
      rw [Nat.pow_succ 2 (lo + 1)]; omega
    rw [e, next]; rfl

/-- The kernel of Lean evaluates one part. -/
theorem Portion.look (fits : T.fits near n D 0 D = true) (li : light near n D w r = true) (dets : ∀ e ∈ G, e.dets < 2 ^ D) (inside : lo ≤ hi ∧ hi ≤ n)
    (sum : Nat.beq (countFrom code T n D w k ((List.range' lo (hi - lo)).map (mark G n)) (2 ^ (lo + 1) - 1)) v = true) : Portion near G n k code lo hi v := by
  rw [countFrom_right fits (light_rows li).1 dets _ _ (by omega)] at sum
  exact Nat.eq_of_beq_eq_true sum

theorem Portion.join (h1 : Portion near G n k code lo mid v) (h2 : Portion near G n k code mid hi u) (inside : lo ≤ mid ∧ mid ≤ hi) : Portion near G n k code lo hi (v + u) := by
  have : List.range' lo (hi - lo) = List.range' lo (mid - lo) ++ List.range' mid (hi - mid) := by
    have := List.range'_append_1 (s := lo) (m := mid - lo) (n := hi - mid)
    rw [show lo + (mid - lo) = mid by omega, show mid - lo + (hi - mid) = hi - lo by omega] at this
    exact this.symm
  rw [Portion, this, List.flatMap_append, List.map_append, List.sum_append, h1, h2]

/-- **The three kinds are counted.** -/
theorem Tally.of_sum (all : Portion near G n k (fun y => digit B (kind y)) 0 n (a + B * b)) (li : light near n D w r = true) (pos : 0 < r)
    (short : n * r ^ k < B) (ha : a < B) (hb : b < B) : Tally kind (closedSets near G n k) a b := by
  have len : ∀ l : List ℕ, (l.flatMap fun i => search near n k (mark G n i) (2 ^ (i + 1) - 1)).length ≤ l.length * r ^ k := by
    intro l
    induction l with
    | nil => simp
    | cons i l ih =>
      rw [List.flatMap_cons, List.length_append, List.length_cons, Nat.add_mul, Nat.one_mul]
      have := search_short (n := n) (light_rows li).2 pos k (mark G n i) (2 ^ (i + 1) - 1)
      omega
  refine sum_counts ha hb ((len _).trans_lt (by rwa [List.length_range])) ?_
  have : closedSets near G n k = (List.range' 0 (n - 0)).flatMap fun i => search near n k (mark G n i) (2 ^ (i + 1) - 1) := by
    rw [Nat.sub_zero, ← List.range_eq_range']; rfl
  rw [this]; exact all
end
end LogicalQ.Noise
