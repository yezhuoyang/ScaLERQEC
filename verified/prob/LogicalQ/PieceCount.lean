import LogicalQ.PieceTree
/-!
# One round, and then all rounds

`Round` has the numbers about one round, and `Round.fits` is what the kernel of Lean checks: the graph, the relations of the checks, the table of ways, and the rows.
`Portion` is the tree from some first errors on.  Then `Round.sum` is the sum over all smallest unseen sets of any number of rounds.
-/
namespace LogicalQ.Layers
open Finset
variable {n m K : ℕ}

theorem card_range (m : ℕ) (p : ℕ → Bool) : (univ.filter fun i : Fin m => p i = true).card = ((List.range m).filter p).length := by
  rw [← List.toFinset_card_of_nodup (List.nodup_range.filter _), ← card_map Fin.valEmbedding]
  congr 1; ext q
  simp only [List.mem_toFinset, List.mem_filter, List.mem_range, mem_map, mem_filter, mem_univ, true_and, Fin.valEmbedding_apply]
  exact ⟨fun ⟨q', b, e⟩ => e ▸ ⟨q'.isLt, b⟩, fun ⟨a, b⟩ => ⟨⟨q, a⟩, b, rfl⟩⟩

/-! ## The graph -/

def sparse (n K m r : ℕ) (col : ℕ → ℕ) : Bool :=
  (List.range n).all (fun q => Nat.blt (col q) (2 ^ (K + m)) && ((List.range m).filter fun i => (col q).testBit (K + i)).length == 3) &&
    ((List.range m).all (fun v => Nat.ble ((List.range n).filter fun q => (col q).testBit (K + v)).length r) &&
      (List.range n).all fun q => (List.range q).all fun q' => let w := (col q &&& col q') >>> K; w == 0 || w == 2 ^ w.log2)

theorem sparse_right {r : ℕ} {col : ℕ → ℕ} (h : sparse n K m r col = true) : Sparse r (lights K m col : Fin n → Bits m) ∧ ∀ q < n, col q < 2 ^ (K + m) := by
  simp only [sparse, Bool.and_eq_true, List.all_eq_true, List.mem_range, beq_iff_eq, Nat.ble_eq, Bool.or_eq_true, Nat.blt_eq] at h
  obtain ⟨h1, h2, h3⟩ := h
  have apart : ∀ q q' : Fin n, q'.val < q.val → ∀ v u : Fin m, v ≠ u → (col q).testBit (K + v) = true → (col q).testBit (K + u) = true → (col q').testBit (K + v) = true →
      (col q').testBit (K + u) = true → False := fun q q' lt v u ne a1 a2 a3 a4 => by
    have b : ∀ i : Fin m, (col q).testBit (K + i) = true → (col q').testBit (K + i) = true → ((col q &&& col q') >>> K).testBit i = true := fun i a b => by
      rw [Nat.testBit_shiftRight, Nat.testBit_and, a, b]; rfl
    rcases h3 q q.isLt q' lt with z | z
    · have := b v a1 a3; rw [z] at this; simp at this
    · have e1 := b v a1 a3
      have e2 := b u a2 a4
      rw [z, Nat.testBit_two_pow, decide_eq_true_eq] at e1 e2
      exact ne (Fin.ext (e1.symm.trans e2))
  refine ⟨⟨fun q => ?_, fun v => ?_, fun q q' ne v u ne' a1 a2 a3 => ?_⟩, fun q hq => (h1 q hq).1⟩
  · simp only [wt, lights, bit_ne]
    rw [card_range m fun i => (col q).testBit (K + i)]; exact (h1 q q.isLt).2
  · simp only [lights, bit_ne]
    rw [card_range n fun q => (col q).testBit (K + v)]; exact h2 v v.isLt
  · by_contra a4
    simp only [lights, bit_ne] at a1 a2 a3 a4
    rcases Nat.lt_or_gt_of_ne fun h => ne (Fin.ext h) with lt | lt
    · exact apart q' q lt v u ne' a3 a4 a1 a2
    · exact apart q q' lt v u ne' a1 a2 a3 a4

theorem sum_wt (v : Bits n) : ∑ i, v i = (wt v : ZMod 2) := by
  have bit : ∀ a : ZMod 2, a = if a ≠ 0 then 1 else 0 := by decide
  rw [wt, card_filter, Nat.cast_sum]
  exact sum_congr rfl fun i _ => by rw [Nat.cast_ite]; simpa using bit (v i)

/-- If each error lights three checks, a set that lights no check has an even number of errors. -/
theorem even_closed {r : ℕ} {M : Fin n → Bits m} (G : Sparse r M) {z : Bits n} (closed : act M z = 0) : wt z % 2 = 0 := by
  have h : ∑ i, act M z i = ∑ q, z q := by
    show ∑ i, ∑ q, z q * M q i = _
    rw [sum_comm]
    refine sum_congr rfl fun q _ => ?_
    rw [← mul_sum, sum_wt, G.three, show ((3 : ℕ) : ZMod 2) = 1 from rfl, mul_one]
  have : ((wt z : ℕ) : ZMod 2) = 0 := by rw [← sum_wt, ← h, closed]; simp
  exact Nat.dvd_iff_mod_eq_zero.1 ((ZMod.natCast_eq_zero_iff _ _).1 this)

/-! ## Three checks or none -/

/-- `rel i` says in which relations the check `i` is.  No error of one round breaks one. -/
def related (n K m b : ℕ) (col rel : ℕ → ℕ) : Bool :=
  (List.range n).all (fun q => ((List.range m).foldr (fun i s => (if (col q).testBit (K + i) then rel i else 0) ^^^ s) 0) == 0) &&
    ((List.range m).all fun i => Nat.blt (rel i) (2 ^ b) && (rel i != 0 && (List.range i).all fun j => rel i != rel j))

theorem act_act {b : ℕ} (M : Fin n → Bits m) (ρ : Fin m → Bits b) (h : ∀ q, act ρ (M q) = 0) (y : Bits n) : act ρ (act M y) = 0 := by
  funext j
  show ∑ i, (∑ q, y q * M q i) * ρ i j = 0
  simp only [sum_mul]
  rw [sum_comm]
  refine sum_eq_zero fun q _ => ?_
  have := congrFun (h q) j
  simp only [mul_assoc, ← mul_sum]
  rw [show ∑ i, M q i * ρ i j = 0 from this, mul_zero]

theorem three_or_none {b : ℕ} {col rel : ℕ → ℕ} (h : related n K m b col rel = true) (y : Bits n) : act (lights K m col) y = 0 ∨ 3 ≤ wt (act (lights K m col) y) := by
  classical
  simp only [related, Bool.and_eq_true, List.all_eq_true, List.mem_range, beq_iff_eq, bne_iff_ne, ne_eq, Nat.blt_eq] at h
  obtain ⟨h1, h2⟩ := h
  set ρ : Fin m → Bits b := changes b rel with hρ
  have inj : ∀ i j : Fin m, ρ i = ρ j → rel i = rel j := fun i j e => by
    refine Nat.eq_of_testBit_eq fun k => ?_
    by_cases hk : k < b
    · have := congrFun e ⟨k, hk⟩
      simp only [hρ, changes] at this
      cases h1 : (rel i).testBit k <;> cases h2 : (rel j).testBit k <;> simp_all
    · rw [Nat.testBit_lt_two_pow ((h2 i i.isLt).1.trans_le (Nat.pow_le_pow_right (by decide) (by omega))),
        Nat.testBit_lt_two_pow ((h2 j j.isLt).1.trans_le (Nat.pow_le_pow_right (by decide) (by omega)))]
  have none : ∀ i, ρ i ≠ 0 := fun i e => (h2 i i.isLt).2.1 (by
    refine Nat.eq_of_testBit_eq fun k => ?_
    rw [Nat.zero_testBit]
    by_cases hk : k < b
    · have := congrFun e ⟨k, hk⟩
      simp only [hρ, changes, Pi.zero_apply] at this
      cases h : (rel i).testBit k
      · rfl
      · rw [h] at this; simp at this
    · exact Nat.testBit_lt_two_pow ((h2 i i.isLt).1.trans_le (Nat.pow_le_pow_right (by decide) (by omega))))
  have keeps : ∀ q, act ρ (lights K m col q : Bits m) = 0 := fun q => by
    funext j
    have fold : ∀ (L : List ℕ), ((L.foldr (fun i s => (if (col q).testBit (K + i) then rel i else 0) ^^^ s) 0).testBit j = true ↔
        ((L.map fun i => (if (col q).testBit (K + i) then 1 else 0 : ZMod 2) * if (rel i).testBit j then 1 else 0).sum ≠ 0)) := fun L => by
      induction L with
      | nil => simp
      | cons i L ih =>
        rw [List.foldr_cons, Nat.testBit_xor, List.map_cons, List.sum_cons, bit_xor, ← ih]
        cases (col q).testBit (K + i) <;> cases h : (rel i).testBit j <;>
          cases (L.foldr (fun i s => (if (col q).testBit (K + i) then rel i else 0) ^^^ s) 0).testBit j <;> simp [h]
    have := not_congr (fold (List.range m))
    rw [h1 q q.isLt] at this
    have z := not_not.1 (this.1 (by simp))
    show ∑ i : Fin m, (lights K m col q : Bits m) i * ρ i j = 0
    let f : ℕ → ZMod 2 := fun i => (if (col q).testBit (K + i) then 1 else 0) * if (rel i).testBit j then 1 else 0
    have e1 : ∑ i : Fin m, (lights K m col q : Bits m) i * ρ i j = ∑ i ∈ range m, f i := (Finset.sum_range f).symm
    have e2 : ∑ i ∈ range m, f i = ((List.range m).map f).sum := by rw [← List.toFinset_range]; exact List.sum_toFinset f List.nodup_range
    exact e1.trans (e2.trans z)
  have zero := act_act _ ρ keeps y
  set v := act (lights K m col) y
  refine or_iff_not_imp_left.2 fun ne => ?_
  have pos := wt_pos ne
  by_contra few
  -- `v` is one check, or two
  have sums : ∀ s : Finset (Fin m), (univ.filter fun i => v i ≠ 0) = s → act ρ v = ∑ i ∈ s, ρ i := fun s hs => by
    funext j
    have bit : ∀ a c : ZMod 2, a * c = if a ≠ 0 then c else 0 := by decide
    rw [Finset.sum_apply, ← hs, sum_filter]
    show ∑ i : Fin m, v i * ρ i j = ∑ i : Fin m, if v i ≠ 0 then ρ i j else 0
    exact sum_congr rfl fun i _ => bit _ _
  rcases (by omega : wt v = 1 ∨ wt v = 2) with one | two
  · obtain ⟨i, hi⟩ := card_eq_one.1 one
    have := sums _ hi
    rw [zero, sum_singleton] at this; exact none i this.symm
  · obtain ⟨i, j, ij, hi⟩ := card_eq_two.1 two
    have := sums _ hi
    rw [zero, sum_pair ij] at this
    have same : ρ i = ρ j := by
      funext k
      have h := congrFun this k
      have bit : ∀ a c : ZMod 2, 0 = a + c → a = c := by decide
      exact bit _ _ h
    have same := inj i j same
    rcases Nat.lt_or_gt_of_ne fun h => ij (Fin.ext h) with lt | lt
    · exact (h2 j j.isLt).2.2 i lt same.symm
    · exact (h2 i i.isLt).2.2 j lt same

theorem Smallest₁.piece {Λ : Type*} [AddCommGroup Λ] {d : Bits n →+ Bits m} {l : Bits n →+ Λ} {y : Bits n} (h : Smallest₁ d l y) : Piece d y := by
  refine ⟨h.closed, fun e => h.logical (by rw [e, map_zero]), fun w sub closed => ?_⟩
  by_cases flips : l w = 0
  · left
    have := h.least (y - w) sub.rest ⟨by rw [map_sub, h.closed, closed, sub_zero], by rw [map_sub, flips, sub_zero]; exact h.logical⟩
    simpa using this
  · exact .inr (h.least w sub ⟨closed, flips⟩)

/-! ## From the first errors on -/

/-- One first error after the other: what it flips, and its number for `pick`. -/
noncomputable def roots (T : Rows) (K : ℕ) (lv : Levels) (L : List (ℕ × ℕ)) : ℕ → ℕ → ℕ :=
  List.rec (fun _ _ => 0) (fun e _ go c g => force (Nat.add c e.2) fun c' => force (Nat.add (Nat.mul 2 g) 1) fun g' => Nat.add (force e.1 fun y => tree T K lv y 3 c' g') (go c' g')) L

open Classical in
/-- The pieces of a class whose first error is one of `lo`, …, `hi - 1`. -/
noncomputable def firsts (n K m : ℕ) (col : ℕ → ℕ) (lo hi : ℕ) (c : ℕ × Bool) : Finset (Bits n) :=
  univ.filter fun z => (Piece (act (lights K m col)) z ∧ InClass K col c z) ∧ ∃ i : Fin n, lo ≤ i.val ∧ i.val < hi ∧ z i ≠ 0 ∧ ∀ j < i, z j = 0

section
variable {col inc : ℕ → ℕ} {F : ℕ → ℕ → ℕ} {r N B M lo mid hi v u : ℕ} {C : List (ℕ × Bool)} {T : Rows} {lv : Levels}

/-- The digits of `v` bound the pieces with these first errors. -/
def Portion (n K m : ℕ) (col : ℕ → ℕ) (N B : ℕ) (C : List (ℕ × Bool)) (Q lo hi v : ℕ) : Prop :=
  Bounds B C (fun c => if c.1 ≤ N then firsts n K m col lo hi c else ∅) ((hi - lo) * Q) v

theorem roots_right (H : Setting n K m r N M col F) (small : ∀ c ∈ C, c.1 ≤ N) (rows : T.fits n K m col 0 m = true) (levels : lv.fits B m C F 1) :
    ∀ (k lo c : ℕ), lo + k ≤ n → Portion n K m col N B C (r ^ lv.depth * M) lo (lo + k) (roots T K lv ((List.range' lo k).map fun i => (col i, inc i)) c (2 ^ lo - 1)) := by
  classical
  intro k
  induction k with
  | zero =>
    intro lo c _
    refine Bounds.none fun c => ?_
    split
    · rw [firsts, filter_eq_empty_iff]; rintro z - ⟨-, i, h1, h2, -⟩; omega
    · rfl
  | succ k ih =>
    intro lo c le
    rw [List.range'_succ, List.map_cons]
    have e (e : ℕ × ℕ) (L : List (ℕ × ℕ)) (c g : ℕ) : roots T K lv (e :: L) c g = force (Nat.add c e.2) fun c' => force (Nat.add (Nat.mul 2 g) 1) fun g' =>
      Nat.add (force e.1 fun y => tree T K lv y 3 c' g') (roots T K lv L c' g') := rfl
    have next : Nat.add (Nat.mul 2 (2 ^ lo - 1)) 1 = 2 ^ (lo + 1) - 1 := by
      show 2 * (2 ^ lo - 1) + 1 = _
      have : 0 < 2 ^ lo := by positivity
      rw [Nat.pow_succ]; omega
    rw [e]
    simp only [force_eq]
    rw [next]
    set i : Fin n := ⟨lo, by omega⟩ with hi
    have node : Node K m col (Pi.single i 1 : Bits n) (col lo) 3 (2 ^ (lo + 1) - 1) 1 := by
      have zero : Flipped K m col (0 : Bits n) 0 := ⟨fun i => by simp, fun j => by simp, by positivity⟩
      have one := zero.more (q := i) (H.low lo (by omega))
      rw [zero_add, Nat.zero_xor] at one
      refine ⟨fun h => ?_, one, by rw [act_one, H.sparse.three], ?_, fun q h => ?_⟩
      · have := congrFun h i; rw [Pi.single_eq_same] at this; exact absurd (show (1 : ZMod 2) = 0 from this) (by decide)
      · have := part_more (x := (0 : Bits n)) (z := fun _ => 1) (q := i) .none rfl (by simp)
        rw [zero_add, wt_zero] at this; exact this.2.1
      · by_cases e : q = i
        · rw [e, Nat.testBit_two_pow_sub_one]; simp [hi]
        · rw [Pi.single_eq_of_ne e] at h; exact absurd rfl h
    refine Bounds.mono (Bounds.add (tree_right H small rows levels _ _ _ (Nat.add c (inc lo)) _ node) (ih (lo + 1) (Nat.add c (inc lo)) (by omega)) (S := fun c =>
      if c.1 ≤ N then firsts n K m col lo (lo + (k + 1)) c else ∅) fun c z hz => ?_) (le_of_eq ?_) fun c => Subset.refl _
    · dsimp only at hz ⊢
      split at hz
      · rename_i hc
        rw [if_pos hc, if_pos hc]
        obtain ⟨-, ⟨p1, p2⟩, q, q1, q2, q3, q4⟩ := mem_filter.1 hz
        by_cases e : q = i
        · subst e
          refine .inl (mem_filter.2 ⟨mem_univ z, p1, fun q' h => ?_, fun q' h1 h2 => ?_, p2⟩)
          · by_cases e : q' = i
            · rw [e]; exact q3
            · rw [Pi.single_eq_of_ne e] at h; exact absurd rfl h
          · rw [Nat.testBit_two_pow_sub_one, decide_eq_true_eq] at h1
            have : q' = i := by
              by_contra e
              exact h2 (q4 q' (Fin.lt_def.2 (by have : q'.val ≠ lo := fun h => e (Fin.ext h); show q'.val < lo; omega)))
            rw [this, Pi.single_eq_same]; exact one_ne_zero
        · have : q.val ≠ lo := fun h => e (Fin.ext h)
          exact .inr (mem_filter.2 ⟨mem_univ z, ⟨p1, p2⟩, q, by omega, by omega, q3, q4⟩)
      · simp at hz
    · rw [show lo + (k + 1) - lo = k + 1 by omega, show lo + 1 + k - (lo + 1) = k by omega]; ring

/-- The kernel of Lean evaluates one part. -/
theorem Portion.look (H : Setting n K m r N M col F) (small : ∀ c ∈ C, c.1 ≤ N) (rows : T.fits n K m col 0 m = true) (levels : lv.fits B m C F 1) (c : ℕ)
    (inside : lo ≤ hi ∧ hi ≤ n) (sum : Nat.beq (roots T K lv ((List.range' lo (hi - lo)).map fun i => (col i, inc i)) c (2 ^ lo - 1)) v = true) :
    Portion n K m col N B C (r ^ lv.depth * M) lo hi v := by
  have := roots_right (inc := inc) H small rows levels (hi - lo) lo c (by omega)
  rwa [Nat.add_sub_cancel' inside.1, Nat.eq_of_beq_eq_true sum] at this

/-! ### A node with too much work for one theorem is cut into its next nodes -/

/-- The next nodes of a row: what is flipped, how many checks are lit, the numbers for `pick`, and the errors that are gone. -/
noncomputable def nexts (y l : ℕ) (row : Row) : ℕ → ℕ → List (ℕ × ℕ × ℕ × ℕ) :=
  Row.rec (fun _ _ => []) (fun b mk inc r₁ r₂ _ rest c g => Bool.rec (rest c g)
    ((Nat.xor y mk, less y r₂ (less y r₁ (Nat.succ l)), Nat.add c inc, Nat.lor g b) :: rest (Nat.add c inc) (Nat.lor g b)) (Nat.beq (Nat.land g b) 0)) row

theorem expand_nexts (go : ℕ → ℕ → ℕ → ℕ → ℕ) (y l : ℕ) (row : Row) : ∀ c g, expand go y l row c g = ((nexts y l row c g).map fun v => go v.1 v.2.1 v.2.2.1 v.2.2.2).sum := by
  induction row with
  | done => intro c g; rfl
  | more b mk inc r₁ r₂ rest ih =>
    intro c g
    have e1 : expand go y l (.more b mk inc r₁ r₂ rest) c g = Bool.rec (expand go y l rest c g) (force (Nat.lor g b) fun g' => force (Nat.add c inc) fun c' =>
      Nat.add (force (Nat.xor y mk) fun y' => force (less y r₂ (less y r₁ (Nat.succ l))) fun l' => go y' l' c' g') (expand go y l rest c' g')) (Nat.beq (Nat.land g b) 0) := rfl
    have e2 : nexts y l (.more b mk inc r₁ r₂ rest) c g = Bool.rec (nexts y l rest c g)
      ((Nat.xor y mk, less y r₂ (less y r₁ (Nat.succ l)), Nat.add c inc, Nat.lor g b) :: nexts y l rest (Nat.add c inc) (Nat.lor g b)) (Nat.beq (Nat.land g b) 0) := rfl
    rw [e1, e2]
    cases Nat.beq (Nat.land g b) 0 with
    | false => exact ih c g
    | true => simp only [force_eq, List.map_cons, List.sum_cons]; rw [ih]; rfl

/-- This node goes on. -/
noncomputable def goes (K stop y l c : ℕ) : Bool := !Nat.beq y 0 && (!Nat.ble stop l && !Nat.beq (Nat.land y (Nat.pow 2 (Nat.add K (pick K c y l)))) 0)

/-- What the tree finds below a node is the sum of what it finds below the next nodes. -/
theorem tree_cut {stop E one y l c g : ℕ} {next : List (ℕ × ℕ × ℕ × ℕ)} {vs : List ℕ}
    (h : (goes K stop y l c && (nexts y l (T.get (pick K c y l)) c g == next)) = true)
    (each : (next.map fun v => tree T K lv v.1 v.2.1 v.2.2.1 v.2.2.2) = vs) : tree T K (.more stop E one lv) y l c g = vs.sum := by
  rw [Bool.and_eq_true, beq_iff_eq, goes, Bool.and_eq_true, Bool.and_eq_true, Bool.not_eq_true', Bool.not_eq_true', Bool.not_eq_true'] at h
  obtain ⟨⟨h1, h2, h3⟩, h4⟩ := h
  have e : tree T K (.more stop E one lv) y l c g = Bool.rec (Bool.rec (force (pick K c y l) fun v =>
    Bool.rec (expand (tree T K lv) y l (T.get v) c g) (entry E l) (Nat.beq (Nat.land y (Nat.pow 2 (Nat.add K v))) 0)) (entry E l) (Nat.ble stop l)) one (Nat.beq y 0) := rfl
  rw [e, force_eq, h1, h2, h3]
  show expand (tree T K lv) y l (T.get (pick K c y l)) c g = _
  rw [expand_nexts, h4, each]

/-- One first error whose node was cut. -/
theorem roots_one {y j c g v c' g' : ℕ} (e : (Nat.beq (Nat.add c j) c' && Nat.beq (Nat.add (Nat.mul 2 g) 1) g') = true) (h : tree T K lv y 3 c' g' = v) :
    Nat.beq (roots T K lv [(y, j)] c g) v = true := by
  rw [Bool.and_eq_true] at e
  have r : roots T K lv [(y, j)] c g = force (Nat.add c j) fun c' => force (Nat.add (Nat.mul 2 g) 1) fun g' => Nat.add (force y fun y => tree T K lv y 3 c' g') 0 := rfl
  rw [r]
  simp only [force_eq]
  rw [Nat.eq_of_beq_eq_true e.1, Nat.eq_of_beq_eq_true e.2, h]
  exact Nat.beq_refl v

/-- One first error whose node was cut.  All numbers are given, so that nothing has to be unfolded. -/
theorem Portion.look_one (H : Setting n K m r N M col F) (small : ∀ c ∈ C, c.1 ≤ N) (rows : T.fits n K m col 0 m = true) (levels : lv.fits B m C F 1) (c : ℕ) {y c' g' : ℕ}
    (inside : lo < n) (e : (Nat.beq (col lo) y && (Nat.beq (Nat.add c (inc lo)) c' && Nat.beq (Nat.add (Nat.mul 2 (2 ^ lo - 1)) 1) g')) = true) (h : tree T K lv y 3 c' g' = v) :
    Portion n K m col N B C (r ^ lv.depth * M) lo (lo + 1) v := by
  rw [Bool.and_eq_true] at e
  have one := roots_right (inc := inc) H small rows levels 1 lo c (by omega)
  have l : (List.range' lo 1).map (fun i => (col i, inc i)) = [(y, inc lo)] := by rw [← Nat.eq_of_beq_eq_true e.1]; rfl
  rw [l, Nat.eq_of_beq_eq_true (roots_one e.2 h)] at one
  exact one

/-- The same number, written in another way. -/
theorem Portion.is {Q : ℕ} (h : Portion n K m col N B C Q lo hi v) (e : Nat.beq v u = true) : Portion n K m col N B C Q lo hi u := Nat.eq_of_beq_eq_true e ▸ h

theorem Portion.join {Q : ℕ} (h1 : Portion n K m col N B C Q lo mid v) (h2 : Portion n K m col N B C Q mid hi u) (inside : lo ≤ mid ∧ mid ≤ hi) :
    Portion n K m col N B C Q lo hi (v + u) := by
  classical
  refine Bounds.mono (Bounds.add h1 h2 (S := fun c => if c.1 ≤ N then firsts n K m col lo hi c else ∅) fun c z hz => ?_)
    (le_of_eq (by rw [← Nat.add_mul]; congr 1; omega)) fun c => Subset.refl _
  dsimp only at hz ⊢
  split at hz
  · rename_i hc
    rw [if_pos hc, if_pos hc]
    obtain ⟨-, p, q, q1, q2, q3⟩ := mem_filter.1 hz
    by_cases lt : q.val < mid
    · exact .inl (mem_filter.2 ⟨mem_univ z, p, q, q1, lt, q3⟩)
    · exact .inr (mem_filter.2 ⟨mem_univ z, p, q, by omega, q2, q3⟩)
  · simp at hz

open Classical in
/-- **The digits are the numbers.** -/
theorem Portion.counts {Q : ℕ} {A : List ℕ} (h : Portion n K m col N B C Q 0 n (pack B A)) (room : n * Q < B) (len : A.length = C.length) (low : ∀ a ∈ A, a < B)
    (small : ∀ c ∈ C, c.1 ≤ N) : ∀ p ∈ C.zip A, (univ.filter fun z : Bits n => Piece (act (lights K m col)) z ∧ InClass K col p.1 z).card ≤ p.2 := by
  obtain ⟨t, h1, h2, h3⟩ := h
  have same : C.map t = A := pack_inj (by rw [List.length_map, len]) (fun a ha => by
    obtain ⟨c, -, rfl⟩ := List.mem_map.1 ha
    exact (h2 c).trans_lt (by simpa using room)) low h3.symm
  intro p hp
  subst same
  obtain ⟨i, hi, e⟩ := List.mem_iff_getElem.1 hp
  rw [List.getElem_zip, List.getElem_map] at e
  subst e
  have := h1 (C[i]'(by simpa using hi))
  dsimp only at this ⊢
  rw [if_pos (small _ (List.getElem_mem _))] at this
  refine (card_le_card fun z hz => ?_).trans this
  obtain ⟨-, p1, p2⟩ := mem_filter.1 hz
  have some : (univ.filter fun q => z q ≠ 0).Nonempty := card_pos.1 (wt_pos p1.some)
  refine mem_filter.2 ⟨mem_univ z, ⟨p1, p2⟩, (univ.filter fun q => z q ≠ 0).min' some, Nat.zero_le _, Fin.isLt _, (mem_filter.1 (min'_mem _ some)).2, fun j lt => ?_⟩
  by_contra no
  exact absurd (min'_le _ j (mem_filter.2 ⟨mem_univ j, no⟩)) (not_le.2 lt)
end

/-! ## All rounds -/

/-- The bounds in the levels are those of the table. -/
noncomputable def Levels.check (B m : ℕ) (C : List (ℕ × Bool)) (F : ℕ → ℕ → ℕ) : Levels → ℕ → Bool
  | .last E, s => (List.range (m + 1)).all fun l => Nat.beq (entry E l) (pack B (C.map (rest F s l)))
  | .more _ E one next, s => (List.range (m + 1)).all (fun l => Nat.beq (entry E l) (pack B (C.map (rest F s l)))) && (Nat.beq one (pack B (C.map (single s))) && next.check B m C F (s + 1))

theorem Levels.check_right {B m : ℕ} {C : List (ℕ × Bool)} {F : ℕ → ℕ → ℕ} : ∀ {lv : Levels} {s : ℕ}, lv.check B m C F s = true → lv.fits B m C F s
  | .last E, s, h => fun l hl => by
    simp only [check, List.all_eq_true, List.mem_range] at h; exact Nat.eq_of_beq_eq_true (h l (by omega))
  | .more _ E one next, s, h => by
    simp only [check, Bool.and_eq_true, List.all_eq_true, List.mem_range] at h
    exact ⟨fun l hl => Nat.eq_of_beq_eq_true (h.1 l (by omega)), Nat.eq_of_beq_eq_true h.2.1, check_right h.2.2⟩

/-- For each size there is a class, and the lists `a` and `e` have at least its number.  Odd sizes need none. -/
def covers (C : List (ℕ × Bool)) (A a e : List ℕ) (W δ : ℕ) : Bool := decide (δ ≤ W + 1) && ((List.range δ).all (fun i => e.getD i 0 == 0) && (List.range (W + 1)).all fun i =>
  i % 2 == 1 || (i == 0 || ((C.zip A).any (fun p => p.1.1 == i && Nat.ble p.2 (a.getD i 0)) && (C.zip A).any fun p => p.1 == (i, false) && Nat.ble p.2 (e.getD i 0))))

open Classical in
/-- **The sum over all smallest unseen sets of `R` rounds**, for a graph whose pieces are counted. -/
theorem sum_all {R r μ W δ : ℕ} {col : ℕ → ℕ} {C : List (ℕ × Bool)} {A a e : List ℕ} {g : ℕ → ℝ} (pos : ∀ N, 0 ≤ g N) (down : Antitone g) (G : Sparse r (lights K m col : Fin n → Bits m))
    (hμ : ∀ y : Bits n, act (lights K m col) y = 0 ∨ μ ≤ wt (act (lights K m col) y))
    (counts : ∀ p ∈ C.zip A, (univ.filter fun z : Bits n => Piece (act (lights K m col)) z ∧ InClass K col p.1 z).card ≤ p.2) (h : covers C A a e W δ = true) (three : W < 3 * δ + μ) :
    ∑ x ∈ univ.filter (fun x : Fin R → Bits n => Smallest (act (lights K m col)) (act (changes K col)) x ∧ cost (act (lights K m col)) x ≤ W), g (cost (act (lights K m col)) x) ≤
      ∑ N ∈ range (W + 1), allRounds n R μ a e N * g N := by
  simp only [covers, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range, Bool.or_eq_true, beq_iff_eq, List.any_eq_true, Nat.ble_eq] at h
  obtain ⟨le, zeros, h⟩ := h
  have never : ∀ i, i % 2 = 1 ∨ i = 0 → (univ.filter fun w : Bits n => Piece (act (lights K m col)) w ∧ wt w = i).card = 0 := fun i hi => by
    rw [card_eq_zero, filter_eq_empty_iff]
    rintro w - ⟨h1, h2⟩
    have := even_closed G h1.closed
    have := wt_pos h1.some
    omega
  have few' : ∀ j ≤ W, (univ.filter fun w : Bits n => Piece (act (lights K m col)) w ∧ wt w = j).card ≤ e.getD j 0 := fun j hj => by
    rcases h j (by omega) with odd | zero | ⟨-, p, hp, e1, e2⟩
    · rw [never j (.inl odd)]; exact Nat.zero_le _
    · rw [never j (.inr zero)]; exact Nat.zero_le _
    · refine (card_le_card fun w hw => ?_).trans ((counts p hp).trans e2)
      obtain ⟨-, h1, h2⟩ := mem_filter.1 hw
      exact mem_filter.2 ⟨mem_univ w, h1, by rw [e1]; exact ⟨h2, fun h => by cases h⟩⟩
  refine sum_rounds (δ := δ) pos down hμ (fun w hw => ?_) three (fun i hi => ?_) fun j hj => few' j (by omega)
  · by_contra lt
    have := few' (wt w) (by omega)
    rw [zeros _ (by omega), Nat.le_zero, card_eq_zero, filter_eq_empty_iff] at this
    exact this (mem_univ w) ⟨hw, rfl⟩
  · have all : ∀ y : Bits n, Smallest₁ (act (lights K m col)) (act (changes K col)) y → Piece (act (lights K m col)) y := fun y hy => hy.piece
    rcases h i (by omega) with odd | zero | ⟨⟨p, hp, e1, e2⟩, -⟩
    · refine ((card_le_card fun y hy => ?_).trans (never i (.inl odd)).le).trans (Nat.zero_le _)
      obtain ⟨-, h1, h2⟩ := mem_filter.1 hy
      exact mem_filter.2 ⟨mem_univ y, all y h1, h2⟩
    · refine ((card_le_card fun y hy => ?_).trans (never i (.inr zero)).le).trans (Nat.zero_le _)
      obtain ⟨-, h1, h2⟩ := mem_filter.1 hy
      exact mem_filter.2 ⟨mem_univ y, all y h1, h2⟩
    · refine (card_le_card fun y hy => ?_).trans ((counts p hp).trans e2)
      obtain ⟨-, h1, h2⟩ := mem_filter.1 hy
      exact mem_filter.2 ⟨mem_univ y, all y h1, h2.trans e1.symm, fun _ => h1.logical⟩
end LogicalQ.Layers
