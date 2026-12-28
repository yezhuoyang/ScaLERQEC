import LogicalQ.PieceWays
/-!
# The pieces of one round, counted by the kernel of Lean

A tree: take some errors, look at a lit check, and go on with each error there.  A node stops when nothing is lit.  It can also stop at any other place, with the bound of
`PieceWays.lean` for the ways to go on.  So the numbers that come out are at least those of the pieces, and sets with many errors need no search.  Which check a node looks at, and
where it stops, comes from numbers that need no proof.

Several numbers are counted at once, one for each class: sets of `w` errors, or only those that change a logical operator.  They stand in one number, as its digits.
-/
namespace LogicalQ.Layers
open Finset
variable {n m K : ℕ}

/-! ## The search, for the kernel -/

/-- `f x`, where `x` is evaluated first. -/
noncomputable def force (x : ℕ) (f : ℕ → ℕ) : ℕ := Nat.rec (f 0) (fun n _ => f (Nat.succ n)) x
theorem force_eq (x : ℕ) (f : ℕ → ℕ) : force x f = f x := by cases x <;> rfl

/-- The errors at a check: the bit of the error, what it flips, a number for `pick`, and the bits of the two other checks. -/
inductive Row
  | done : Row
  | more (bit mark inc r₁ r₂ : ℕ) (rest : Row) : Row

/-- The rows of all checks: those below `t` are on the left side. -/
inductive Rows
  | row (l : Row) : Rows
  | at (t : ℕ) (left right : Rows) : Rows

/-- For each number of errors: from how many lit checks on the search stops, the bounds for each number of lit checks, and what counts if nothing is flipped. -/
inductive Levels
  | last (bounds : ℕ) : Levels
  | more (stop bounds none : ℕ) (next : Levels) : Levels

noncomputable def Rows.get (T : Rows) (v : ℕ) : Row := Rows.rec (fun l => l) (fun t _ _ a b => Bool.rec a b (Nat.ble t v)) T

/-- Entry `l` of a list of numbers with 1024 bits each. -/
noncomputable def entry (E l : ℕ) : ℕ := Nat.mod (Nat.shiftRight E (Nat.mul 1024 l)) (Nat.pow 2 1024)

/-- The lit check with the fewest errors that are left.  `c` counts for each check those that are gone, in 4 bits.  Nothing has to be proved about it. -/
noncomputable def pick (K c y l : ℕ) : ℕ :=
  Nat.rec (fun _ best _ => best) (fun _ go rest best most => force (Nat.log2 rest) fun v => force (Nat.land (Nat.shiftRight c (Nat.mul 4 v)) 15) fun a =>
    force (Nat.sub rest (Nat.pow 2 v)) fun rest' => Bool.rec (go rest' best most) (go rest' v a) (Nat.ble most a)) l (Nat.shiftRight y K) 0 0

/-- Two less if this check is lit. -/
noncomputable def less (y r l : ℕ) : ℕ := Bool.rec (Nat.sub l 2) l (Nat.beq (Nat.land y r) 0)

/-- One error of the row after the other. -/
noncomputable def expand (go : ℕ → ℕ → ℕ → ℕ → ℕ) (y l : ℕ) (row : Row) : ℕ → ℕ → ℕ :=
  Row.rec (fun _ _ => 0) (fun b mk inc r₁ r₂ _ rest c g => Bool.rec (rest c g) (force (Nat.lor g b) fun g' => force (Nat.add c inc) fun c' =>
    Nat.add (force (Nat.xor y mk) fun y' => force (less y r₂ (less y r₁ (Nat.succ l))) fun l' => go y' l' c' g') (rest c' g')) (Nat.beq (Nat.land g b) 0)) row

/-- `y` is what is flipped, `l` checks are lit, and `g` are the errors that are taken, or that were looked at before. -/
noncomputable def tree (T : Rows) (K : ℕ) (lv : Levels) : ℕ → ℕ → ℕ → ℕ → ℕ :=
  Levels.rec (fun E _ l _ _ => entry E l) (fun stop E one _ go y l c g => Bool.rec (Bool.rec (force (pick K c y l) fun v =>
    Bool.rec (expand go y l (T.get v) c g) (entry E l) (Nat.beq (Nat.land y (Nat.pow 2 (Nat.add K v))) 0)) (entry E l) (Nat.ble stop l)) one (Nat.beq y 0)) lv

theorem beq_eq (a b : ℕ) : Nat.beq a b = decide (a = b) := by
  by_cases l : a = b
  · rw [decide_eq_true l, l]; exact Nat.beq_refl b
  · rw [decide_eq_false l, Bool.eq_false_iff]; exact fun h => l (Nat.eq_of_beq_eq_true h)

theorem land_bit {g i : ℕ} : Nat.land g (2 ^ i) = 0 ↔ g.testBit i = false := by
  show g &&& 2 ^ i = 0 ↔ _
  constructor
  · intro h
    have := congrArg (·.testBit i) h
    simpa [Nat.testBit_and, Nat.testBit_two_pow_self] using this
  · intro h
    refine Nat.eq_of_testBit_eq fun j => ?_
    rw [Nat.testBit_and, Nat.testBit_two_pow, Nat.zero_testBit]
    by_cases l : i = j
    · subst l; rw [h, Bool.false_and]
    · rw [decide_eq_false l, Bool.and_false]

theorem less_eq (y l i : ℕ) : less y (2 ^ i) l = if y.testBit i then l - 2 else l := by
  rw [less, beq_eq]
  by_cases h : y.testBit i = false
  · rw [decide_eq_true (land_bit.2 h), h]; rfl
  · rw [decide_eq_false fun e => h (land_bit.1 e), Bool.eq_true_of_not_eq_false h]; rfl

/-! ## What the numbers mean -/

/-- What error `q` lights, and which logical operators it changes: `col q` has the `K` bits of these, and then a bit for each check. -/
def lights (K m : ℕ) (col : ℕ → ℕ) : Fin n → Bits m := fun q i => if (col q).testBit (K + i) then 1 else 0
def changes (K : ℕ) (col : ℕ → ℕ) : Fin n → Bits K := fun q j => if (col q).testBit j then 1 else 0

section
variable {col : ℕ → ℕ} {x z : Bits n} {y l g s : ℕ}

theorem bit_ne {b : Bool} : (if b then 1 else 0 : ZMod 2) ≠ 0 ↔ b = true := by cases b <;> simp
theorem bit_xor : ∀ a b : ZMod 2, (a + b ≠ 0 ↔ ¬ (a ≠ 0 ↔ b ≠ 0)) := by decide

/-- `y` is what the errors `x` flip. -/
structure Flipped (K m : ℕ) (col : ℕ → ℕ) (x : Bits n) (y : ℕ) : Prop where
  checks : ∀ i : Fin m, act (lights K m col) x i ≠ 0 ↔ y.testBit (K + i) = true
  signs : ∀ j : Fin K, act (changes K col) x j ≠ 0 ↔ y.testBit j = true
  small : y < 2 ^ (K + m)

theorem Flipped.more (h : Flipped K m col x y) {q : Fin n} (low : col q < 2 ^ (K + m)) : Flipped K m col (x + Pi.single q 1) (y ^^^ col q) := by
  refine ⟨fun i => ?_, fun j => ?_, Nat.xor_lt_two_pow h.small low⟩
  · rw [map_add, act_one, Pi.add_apply, bit_xor, h.checks, lights, bit_ne, Nat.testBit_xor]
    cases y.testBit (K + i) <;> cases (col q).testBit (K + i) <;> simp
  · rw [map_add, act_one, Pi.add_apply, bit_xor, h.signs, changes, bit_ne, Nat.testBit_xor]
    cases y.testBit j <;> cases (col q).testBit j <;> simp

theorem Flipped.zero (h : Flipped K m col x 0) : act (lights K m col) x = 0 ∧ act (changes K col) x = 0 :=
  ⟨funext fun i => not_not.1 fun no => by simpa using (h.checks i).1 no, funext fun j => not_not.1 fun no => by simpa using (h.signs j).1 no⟩

/-- A node of the tree. -/
structure Node (K m : ℕ) (col : ℕ → ℕ) (x : Bits n) (y l g s : ℕ) : Prop where
  some : x ≠ 0
  flipped : Flipped K m col x y
  lit : wt (act (lights K m col) x) = l
  size : wt x = s
  taken : ∀ q : Fin n, x q ≠ 0 → g.testBit q = true

/-- The sets of `c.1` errors, and if `c.2`, only those that change a logical operator. -/
def InClass (K : ℕ) (col : ℕ → ℕ) (c : ℕ × Bool) (z : Bits n) : Prop := wt z = c.1 ∧ (c.2 = true → act (changes K col) z ≠ 0)

open Classical in
/-- The pieces of a class that go on from here: with the errors `x`, and without the other ones in `g`. -/
noncomputable def below (K m : ℕ) (col : ℕ → ℕ) (x : Bits n) (g : ℕ) (c : ℕ × Bool) : Finset (Bits n) :=
  univ.filter fun z => Piece (act (lights K m col)) z ∧ Part x z ∧ (∀ q : Fin n, g.testBit q = true → z q ≠ 0 → x q ≠ 0) ∧ InClass K col c z

/-- Several numbers as the digits of one. -/
def pack (B : ℕ) : List ℕ → ℕ
  | [] => 0
  | a :: l => a + B * pack B l

theorem pack_add {ι : Type*} (B : ℕ) (t t' : ι → ℕ) : ∀ C : List ι, pack B (C.map fun c => t c + t' c) = pack B (C.map t) + pack B (C.map t')
  | [] => rfl
  | c :: C => by simp only [List.map_cons, pack]; rw [pack_add B t t' C]; ring

theorem pack_zero {ι : Type*} (B : ℕ) : ∀ C : List ι, pack B (C.map fun _ => 0) = 0
  | [] => rfl
  | c :: C => by simp only [List.map_cons, pack]; rw [pack_zero B C, Nat.mul_zero]

theorem pack_inj {B : ℕ} : ∀ {l l' : List ℕ}, l.length = l'.length → (∀ a ∈ l, a < B) → (∀ a ∈ l', a < B) → pack B l = pack B l' → l = l'
  | [], [], _, _, _, _ => rfl
  | a :: l, a' :: l', h, h1, h2, e => by
    have pos : 0 < B := (Nat.zero_le _).trans_lt (h1 a List.mem_cons_self)
    simp only [pack] at e
    have e1 := congrArg (· % B) e
    have e2 := congrArg (· / B) e
    simp only [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (h1 a List.mem_cons_self), Nat.mod_eq_of_lt (h2 a' List.mem_cons_self), Nat.add_mul_div_left _ _ pos,
      Nat.div_eq_of_lt (h1 a List.mem_cons_self), Nat.div_eq_of_lt (h2 a' List.mem_cons_self), Nat.zero_add] at e1 e2
    rw [e1, pack_inj (Nat.succ_inj.1 h) (fun b hb => h1 b (List.mem_cons_of_mem _ hb)) (fun b hb => h2 b (List.mem_cons_of_mem _ hb)) e2]

/-- `v` bounds the sizes of the sets `S c`, one digit for each class, and no number is larger than `M`. -/
def Bounds (B : ℕ) (C : List (ℕ × Bool)) (S : ℕ × Bool → Finset (Bits n)) (M v : ℕ) : Prop := ∃ t : ℕ × Bool → ℕ, (∀ c, (S c).card ≤ t c) ∧ (∀ c, t c ≤ M) ∧ v = pack B (C.map t)

theorem Bounds.none {B M : ℕ} {C : List (ℕ × Bool)} {S : ℕ × Bool → Finset (Bits n)} (h : ∀ c, S c = ∅) : Bounds B C S M 0 :=
  ⟨fun _ => 0, fun c => by rw [h c, card_empty], fun _ => Nat.zero_le _, (pack_zero B C).symm⟩

theorem Bounds.add {B M M' v v' : ℕ} {C : List (ℕ × Bool)} {S S₁ S₂ : ℕ × Bool → Finset (Bits n)} (h₁ : Bounds B C S₁ M v) (h₂ : Bounds B C S₂ M' v')
    (cover : ∀ c, ∀ z ∈ S c, z ∈ S₁ c ∨ z ∈ S₂ c) : Bounds B C S (M + M') (v + v') := by
  classical
  obtain ⟨t, h1, h2, rfl⟩ := h₁
  obtain ⟨t', h3, h4, rfl⟩ := h₂
  exact ⟨fun c => t c + t' c, fun c => (card_le_card fun z hz => mem_union.2 (cover c z hz)).trans ((card_union_le _ _).trans (Nat.add_le_add (h1 c) (h3 c))),
    fun c => Nat.add_le_add (h2 c) (h4 c), (pack_add B t t' C).symm⟩

theorem Bounds.mono {B M M' v : ℕ} {C : List (ℕ × Bool)} {S S' : ℕ × Bool → Finset (Bits n)} (h : Bounds B C S M v) (le : M ≤ M') (sub : ∀ c, S' c ⊆ S c) : Bounds B C S' M' v := by
  obtain ⟨t, h1, h2, h3⟩ := h
  exact ⟨t, fun c => (card_le_card (sub c)).trans (h1 c), fun c => (h2 c).trans le, h3⟩
end

/-! ## The checks of the tables -/

/-- The bounds of a node with `s` errors and `l` lit checks. -/
def rest (F : ℕ → ℕ → ℕ) (s l : ℕ) (c : ℕ × Bool) : ℕ := if s ≤ c.1 then F (c.1 - s) l else 0
/-- What counts if nothing is flipped. -/
def single (s : ℕ) (c : ℕ × Bool) : ℕ := if c = (s, false) then 1 else 0

def Levels.fits (B m : ℕ) (C : List (ℕ × Bool)) (F : ℕ → ℕ → ℕ) : Levels → ℕ → Prop
  | .last E, s => ∀ l ≤ m, entry E l = pack B (C.map (rest F s l))
  | .more _ E one next, s => (∀ l ≤ m, entry E l = pack B (C.map (rest F s l))) ∧ one = pack B (C.map (single s)) ∧ next.fits B m C F (s + 1)

def Levels.depth : Levels → ℕ
  | .last _ => 0
  | .more _ _ _ next => next.depth + 1

/-- The errors of a row. -/
def Row.errors : Row → List ℕ
  | .done => []
  | .more b _ _ _ _ later => b.log2 :: later.errors

/-- What a row says about its errors is true. -/
def Row.fits (n K m : ℕ) (col : ℕ → ℕ) (v : ℕ) : Row → Bool
  | .done => true
  | .more b w _ r₁ r₂ later => (b == 2 ^ b.log2 && (decide (b.log2 < n) && (w == col b.log2 && (r₁ == 2 ^ (K + (r₁.log2 - K)) && (r₂ == 2 ^ (K + (r₂.log2 - K)) &&
      (decide (v ≠ r₁.log2 - K ∧ v ≠ r₂.log2 - K ∧ r₁.log2 - K ≠ r₂.log2 - K ∧ r₁.log2 - K < m ∧ r₂.log2 - K < m) &&
        (List.range m).all fun i => (col b.log2).testBit (K + i) == (i == v || (i == r₁.log2 - K || i == r₂.log2 - K)))))))) && later.fits n K m col v

/-- The rows of the checks `lo`, …, `hi - 1` have all errors there. -/
def Rows.fits (n K m : ℕ) (col : ℕ → ℕ) : Rows → ℕ → ℕ → Bool
  | .row l, lo, hi => hi == lo + 1 && (l.errors == (List.range n).filter (fun q => (col q).testBit (K + lo)) && l.fits n K m col lo)
  | .at t a b, lo, hi => a.fits n K m col lo t && b.fits n K m col t hi

theorem Rows.get_right {col : ℕ → ℕ} : ∀ {T : Rows} {lo hi : ℕ}, T.fits n K m col lo hi = true → ∀ {v : ℕ}, lo ≤ v → v < hi →
    (T.get v).errors = (List.range n).filter (fun q => (col q).testBit (K + v)) ∧ (T.get v).fits n K m col v = true := by
  intro T
  induction T with
  | row l =>
    intro lo hi h v h1 h2
    simp only [Rows.fits, Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨rfl, h3, h4⟩ := h
    obtain rfl : v = lo := by omega
    exact ⟨h3, h4⟩
  | «at» t a b iha ihb =>
    intro lo hi h v h1 h2
    simp only [Rows.fits, Bool.and_eq_true] at h
    have e : (Rows.at t a b).get v = Bool.rec (a.get v) (b.get v) (Nat.ble t v) := rfl
    rw [e]
    by_cases l : t ≤ v
    · rw [Nat.ble_eq_true_of_le l]; exact ihb h.2 l h2
    · rw [Bool.eq_false_iff.2 fun h => l (Nat.le_of_ble_eq_true h)]; exact iha h.1 h1 (Nat.not_le.1 l)

/-! ## The tree counts every piece -/

section
variable {col : ℕ → ℕ} {F : ℕ → ℕ → ℕ} {r N B M : ℕ} {C : List (ℕ × Bool)}

/-- What all theorems need: the graph, the table, and no piece with more than `N` errors is counted. -/
structure Setting (n K m r N M : ℕ) (col : ℕ → ℕ) (F : ℕ → ℕ → ℕ) : Prop where
  table : Table r N F
  sparse : Sparse r (lights K m col : Fin n → Bits m)
  low : ∀ q < n, col q < 2 ^ (K + m)
  most : ∀ k ≤ N, ∀ l ≤ m, F k l ≤ M
  pos : 1 ≤ M ∧ 1 ≤ r

/-- A node that stops. -/
theorem Node.stops (H : Setting n K m r N M col F) (small : ∀ c ∈ C, c.1 ≤ N) {x : Bits n} {y l g s : ℕ} (h : Node K m col x y l g s) :
    Bounds B C (fun c => if c.1 ≤ N then below K m col x g c else ∅) M (pack B (C.map (rest F s l))) := by
  classical
  have hl : l ≤ m := by rw [← h.lit]; exact (card_le_univ _).trans (by simp)
  refine ⟨fun c => if c.1 ≤ N then rest F s l c else 0, fun c => ?_, fun c => ?_, congrArg _ (List.map_congr_left fun c hc => by rw [if_pos (small c hc)])⟩
  · dsimp only; split
    · rename_i hc
      rw [rest]
      split
      · rename_i le
        have := close H.table H.sparse (c.1 - s) (by omega) x h.some
        rw [h.lit] at this
        refine (card_le_card fun z hz => ?_).trans this
        obtain ⟨-, h1, h2, -, h3⟩ := mem_filter.1 hz
        exact mem_filter.2 ⟨mem_univ z, h1, h2, by rw [h.size, h3.1]; omega⟩
      · rename_i no
        rw [Nat.le_zero, card_eq_zero, below, filter_eq_empty_iff]
        rintro z - ⟨-, h2, -, h3⟩
        have := wt_rest h2
        rw [h.size, h3.1] at this; omega
    · simp
  · dsimp only; split
    · rename_i hc
      rw [rest]
      split
      · exact H.most _ (by omega) l hl
      · exact Nat.zero_le _
    · exact Nat.zero_le _

/-- A node where nothing is flipped. -/
theorem Node.ends (H : Setting n K m r N M col F) {x : Bits n} {l g s : ℕ} (h : Node K m col x 0 l g s) :
    Bounds B C (fun c => if c.1 ≤ N then below K m col x g c else ∅) M (pack B (C.map (single s))) := by
  classical
  obtain ⟨closed, same⟩ := h.flipped.zero
  have only : ∀ c, ∀ z ∈ below K m col x g c, z = x ∧ c = (s, false) := fun c z hz => by
    obtain ⟨-, h1, h2, -, h3, h4⟩ := mem_filter.1 hz
    rcases h1.one x h2 closed with e | e
    · exact absurd e h.some
    · subst e
      refine ⟨rfl, Prod.ext (by rw [← h3, h.size]) (Bool.eq_false_iff.2 fun yes => h4 yes same)⟩
  refine ⟨single s, fun c => ?_, fun c => ?_, rfl⟩
  · dsimp only; split
    · rw [single]
      split
      · exact card_le_one.2 fun z hz z' hz' => by rw [(only c z hz).1, (only c z' hz').1]
      · rename_i no
        rw [Nat.le_zero, card_eq_zero, eq_empty_iff_forall_notMem]
        exact fun z hz => no (only c z hz).2
    · simp
  · rw [single]; split
    · exact H.pos.1
    · exact Nat.zero_le _

open Classical in
/-- Those that go on with one of these errors. -/
noncomputable def through (K m : ℕ) (col : ℕ → ℕ) (x : Bits n) (g : ℕ) (L : List ℕ) (c : ℕ × Bool) : Finset (Bits n) :=
  (below K m col x g c).filter fun z => ∃ q : Fin n, q.val ∈ L ∧ x q = 0 ∧ z q ≠ 0

/-- **One error after the other.** -/
theorem expand_right (H : Setting n K m r N M col F) {go : ℕ → ℕ → ℕ → ℕ → ℕ} {M' : ℕ} {x : Bits n} {y l s v : ℕ} (hv : v < m)
    (is : Flipped K m col x y) (lit : wt (act (lights K m col) x) = l) (size : wt x = s) (here : y.testBit (K + v) = true)
    (each : ∀ (x' : Bits n) (y' l' c' g' : ℕ), Node K m col x' y' l' g' (s + 1) → Bounds B C (fun c => if c.1 ≤ N then below K m col x' g' c else ∅) M' (go y' l' c' g')) :
    ∀ {row : Row}, row.fits n K m col v = true → ∀ (c' g : ℕ), (∀ q : Fin n, x q ≠ 0 → g.testBit q = true) →
      Bounds B C (fun c => if c.1 ≤ N then through K m col x g row.errors c else ∅) (row.errors.length * M') (expand go y l row c' g) := by
  classical
  intro row
  induction row with
  | done =>
    intro _ c' g _
    exact Bounds.none fun c => by
      split
      · rw [through, filter_eq_empty_iff]; rintro z - ⟨q, hq, -⟩; simp [Row.errors] at hq
      · rfl
  | more b mk inc r₁ r₂ rest ih =>
    intro fits c' g taken
    simp only [Row.fits, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.all_eq_true, List.mem_range] at fits
    obtain ⟨⟨hb, hq, hmk, h1, h2, ⟨n1, n2, n3, m1, m2⟩, bits⟩, fits⟩ := fits
    set q : Fin n := ⟨b.log2, hq⟩ with hqq
    have e : expand go y l (.more b mk inc r₁ r₂ rest) c' g = Bool.rec (expand go y l rest c' g) (force (Nat.lor g b) fun g' => force (Nat.add c' inc) fun c' =>
      Nat.add (force (Nat.xor y mk) fun y' => force (less y r₂ (less y r₁ (Nat.succ l))) fun l' => go y' l' c' g') (expand go y l rest c' g')) (Nat.beq (Nat.land g b) 0) := rfl
    rw [e, beq_eq]
    simp only [force_eq]
    by_cases gone : g.testBit q = true
    · -- it was looked at before
      rw [decide_eq_false (by rw [hb, land_bit]; simpa using gone)]
      refine (ih fits c' g taken).mono (Nat.mul_le_mul_right _ (by simp [Row.errors])) fun c => ?_
      split
      · intro z hz
        obtain ⟨hz, q', q1, q2, q3⟩ := mem_filter.1 hz
        refine mem_filter.2 ⟨hz, q', ?_, q2, q3⟩
        rcases List.mem_cons.1 q1 with i | i
        · obtain rfl : q' = q := Fin.ext i
          exact absurd q2 ((mem_filter.1 hz).2.2.2.1 _ gone q3)
        · exact i
      · exact Subset.refl _
    · have gone := Bool.eq_false_iff.2 gone
      have no : x q = 0 := not_not.1 fun h => by rw [taken q h] at gone; cases gone
      rw [decide_eq_true (by rw [hb, land_bit]; exact gone)]
      have g'_bit : ∀ j, (Nat.lor g b).testBit j = (g.testBit j || decide (b.log2 = j)) := fun j => by
        show (g ||| b).testBit j = _
        rw [Nat.testBit_or]; congr 1; rw [hb, Nat.testBit_two_pow, Nat.log2_two_pow]
      -- the checks of this error
      have support : (univ.filter fun i : Fin m => act (lights K m col) x i ≠ 0 ∧ (lights K m col q : Bits m) i ≠ 0) =
          ({⟨v, hv⟩, ⟨r₁.log2 - K, m1⟩, ⟨r₂.log2 - K, m2⟩} : Finset (Fin m)).filter fun i : Fin m => y.testBit (K + i.val) = true := by
        ext i
        have own : (col q.val).testBit (K + i) = true ↔ i.val = v ∨ i.val = r₁.log2 - K ∨ i.val = r₂.log2 - K := by
          rw [show col q.val = col b.log2 from rfl, bits i i.isLt]; simp only [Bool.or_eq_true, beq_iff_eq]
        simp only [mem_filter, mem_univ, true_and, mem_insert, mem_singleton, is.checks, lights, bit_ne, Fin.ext_iff, own]
        exact and_comm
      have lit' : wt (act (lights K m col) (x + Pi.single q 1)) = less y r₂ (less y r₁ (Nat.succ l)) := by
        have h := wt_more (act (lights K m col) x) (lights K m col q)
        rw [support, lit, H.sparse.three, filter_insert, filter_insert, filter_singleton, if_pos here] at h
        rw [map_add, act_one, h1, h2, less_eq, less_eq]
        have a1 : (⟨v, hv⟩ : Fin m) ≠ ⟨r₁.log2 - K, m1⟩ := fun h => n1 (Fin.ext_iff.1 h)
        have a2 : (⟨v, hv⟩ : Fin m) ≠ ⟨r₂.log2 - K, m2⟩ := fun h => n2 (Fin.ext_iff.1 h)
        have a3 : (⟨r₁.log2 - K, m1⟩ : Fin m) ≠ ⟨r₂.log2 - K, m2⟩ := fun h => n3 (Fin.ext_iff.1 h)
        by_cases c1 : y.testBit (K + (r₁.log2 - K)) = true <;> by_cases c2 : y.testBit (K + (r₂.log2 - K)) = true <;> simp [c1, c2, a1, a2, a3] at h ⊢ <;> omega
      have first : Bounds B C (fun c => if c.1 ≤ N then (below K m col x g c).filter fun z => z q ≠ 0 else ∅) M'
          (go (Nat.xor y mk) (less y r₂ (less y r₁ (Nat.succ l))) (Nat.add c' inc) (Nat.lor g b)) := by
        have some : x + Pi.single q 1 ≠ 0 ∧ wt (x + Pi.single q 1) = wt x + 1 := by
          have := part_more (x := x) (z := fun _ => 1) (q := q) (fun _ _ => by simp) no (by simp)
          exact ⟨this.2.2, this.2.1⟩
        refine (each (x + Pi.single q 1) _ _ _ _ ⟨some.1, by rw [hmk]; exact is.more (H.low q q.isLt), lit', by rw [some.2, size], fun q' h => ?_⟩).mono le_rfl fun c => ?_
        · rw [g'_bit]
          by_cases e : q' = q
          · subst e; simp [hqq]
          · rw [Pi.add_apply, Pi.single_eq_of_ne e, add_zero] at h; rw [taken q' h, Bool.true_or]
        · split
          · intro z hz
            obtain ⟨hz, yes⟩ := mem_filter.1 hz
            obtain ⟨-, p1, p2, p3, p4⟩ := mem_filter.1 hz
            refine mem_filter.2 ⟨mem_univ z, p1, (part_more p2 no yes).1, fun q' h1 h2 => ?_, p4⟩
            by_cases e : q' = q
            · rw [e, Pi.add_apply, no, Pi.single_eq_same, zero_add]; exact one_ne_zero
            · rw [Pi.add_apply, Pi.single_eq_of_ne e, add_zero]
              refine p3 q' ?_ h2
              rw [g'_bit, Bool.or_eq_true, decide_eq_true_eq] at h1
              exact h1.resolve_right fun h => e (Fin.ext h.symm)
          · exact Subset.refl _
      have later := ih fits (Nat.add c' inc) (Nat.lor g b) fun q' h => by rw [g'_bit, taken q' h, Bool.true_or]
      refine (first.add later fun c z hz => ?_).mono (by simp only [Row.errors, List.length_cons]; rw [Nat.succ_mul, Nat.add_comm]) fun c => Subset.refl _
      dsimp only at hz ⊢
      split at hz
      · rename_i hc
        rw [if_pos hc, if_pos hc]
        obtain ⟨hz, q', q1, q2, q3⟩ := mem_filter.1 hz
        by_cases yes : z q ≠ 0
        · exact .inl (mem_filter.2 ⟨hz, yes⟩)
        · have yes := not_not.1 yes
          obtain ⟨-, p1, p2, p3, p4⟩ := mem_filter.1 hz
          refine .inr (mem_filter.2 ⟨mem_filter.2 ⟨mem_univ z, p1, p2, fun q'' h1 h2 => ?_, p4⟩, q', ?_, q2, q3⟩)
          · rw [g'_bit, Bool.or_eq_true, decide_eq_true_eq] at h1
            rcases h1 with h1 | h1
            · exact p3 q'' h1 h2
            · obtain rfl : q'' = q := Fin.ext h1.symm
              exact absurd yes h2
          · rcases List.mem_cons.1 q1 with i | i
            · obtain rfl : q' = q := Fin.ext i
              exact absurd yes q3
            · exact i
      · simp at hz

/-- **The tree**: its digits bound the pieces that go on from a node. -/
theorem tree_right (H : Setting n K m r N M col F) (small : ∀ c ∈ C, c.1 ≤ N) {T : Rows} (rows : T.fits n K m col 0 m = true) : ∀ {lv : Levels} {s : ℕ}, lv.fits B m C F s →
    ∀ (x : Bits n) (y l c' g : ℕ), Node K m col x y l g s → Bounds B C (fun c => if c.1 ≤ N then below K m col x g c else ∅) (r ^ lv.depth * M) (tree T K lv y l c' g) := by
  classical
  intro lv
  induction lv with
  | last E =>
    intro s fits x y l c' g h
    have hl : l ≤ m := by rw [← h.lit]; exact (card_le_univ _).trans (by simp)
    show Bounds B C _ _ (entry E l)
    rw [fits l hl, Levels.depth, Nat.pow_zero, Nat.one_mul]; exact h.stops H small
  | more stop E one next ih =>
    intro s fits x y l c' g h
    obtain ⟨f1, f2, f3⟩ := fits
    have hl : l ≤ m := by rw [← h.lit]; exact (card_le_univ _).trans (by simp)
    have large : M ≤ r ^ (Levels.more stop E one next).depth * M := Nat.le_mul_of_pos_left _ (Nat.pow_pos H.pos.2)
    have stops : Bounds B C (fun c => if c.1 ≤ N then below K m col x g c else ∅) (r ^ (Levels.more stop E one next).depth * M) (entry E l) := by
      rw [f1 l hl]; exact (h.stops H small).mono large fun _ => Subset.refl _
    have e : tree T K (.more stop E one next) y l c' g = Bool.rec (Bool.rec (force (pick K c' y l) fun v =>
      Bool.rec (expand (tree T K next) y l (T.get v) c' g) (entry E l) (Nat.beq (Nat.land y (Nat.pow 2 (Nat.add K v))) 0)) (entry E l) (Nat.ble stop l)) one (Nat.beq y 0) := rfl
    rw [e, beq_eq, force_eq, beq_eq]
    by_cases zero : y = 0
    · subst zero
      rw [decide_eq_true rfl]
      show Bounds B C _ _ one
      rw [f2]; exact (h.ends H).mono large fun _ => Subset.refl _
    rw [decide_eq_false zero]
    cases Nat.ble stop l with
    | true => exact stops
    | false =>
      set v := pick K c' y l
      by_cases bit : y.testBit (K + v) = false
      · rw [decide_eq_true (show Nat.land y (Nat.pow 2 (Nat.add K v)) = 0 from land_bit.2 bit)]; exact stops
      · rw [decide_eq_false (show ¬ Nat.land y (Nat.pow 2 (Nat.add K v)) = 0 from fun h => bit (land_bit.1 h))]
        have bit := Bool.eq_true_of_not_eq_false bit
        have hv : v < m := by
          by_contra no
          rw [Nat.testBit_lt_two_pow (h.flipped.small.trans_le (Nat.pow_le_pow_right (by decide) (by omega)))] at bit; cases bit
        obtain ⟨r1, r2⟩ := Rows.get_right rows (Nat.zero_le v) hv
        have short : (T.get v).errors.length ≤ r := by
          rw [r1]
          refine le_trans (le_of_eq ?_) (H.sparse.few ⟨v, hv⟩)
          rw [← List.toFinset_card_of_nodup (List.nodup_range.filter _), ← card_map Fin.valEmbedding]
          congr 1; ext q
          simp only [List.mem_toFinset, List.mem_filter, List.mem_range, mem_map, mem_filter, mem_univ, true_and, Fin.valEmbedding_apply, lights, bit_ne]
          exact ⟨fun ⟨a, b⟩ => ⟨⟨q, a⟩, b, rfl⟩, fun ⟨q', b, e⟩ => e ▸ ⟨q'.isLt, b⟩⟩
        refine (expand_right H hv h.flipped h.lit h.size bit (fun x' y' l' c' g' h' => ih f3 x' y' l' c' g' h') r2 c' g h.taken).mono ?_ fun c => ?_
        · rw [Levels.depth, Nat.pow_succ, Nat.mul_comm (r ^ _) r, Nat.mul_assoc]; exact Nat.mul_le_mul_right _ short
        · split
          · intro z hz
            obtain ⟨-, p1, p2, -⟩ := mem_filter.1 hz
            obtain ⟨q, q1, q2, q3⟩ := missing p1.closed p2 ((h.flipped.checks ⟨v, hv⟩).2 bit)
            refine mem_filter.2 ⟨hz, q, ?_, q2, q3⟩
            rw [r1]; exact List.mem_filter.2 ⟨List.mem_range.2 q.isLt, by simpa [lights, bit_ne] using q1⟩
          · exact Subset.refl _
end
end LogicalQ.Layers
