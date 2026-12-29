import DecoderProof.ColorPaths
/-!
# All lightest sets of edges for one syndrome

A lightest set for a syndrome `t` has an edge at each node of `t`, and without this edge it is a lightest set for the rest.  So a search that goes on from one node
each time finds all of them (`seek_best`).  `reach` looks for one set.  Both are for the kernel: `forced` lets it compute a number once, and a tree of
nodes tells which edges to try.
-/
namespace DecoderProof.IR.Named
open Net

namespace Board
variable {B : Board} [good : B.Good]

/-- The sum of the numbers `val e` for the edges of a set, bit by bit. -/
def sum (B : Board) (val : Nat → Nat) (x : Choice) : Nat := xorAll (List.range B.graph.length) fun e => if x e then val e else 0

private theorem all_xor {f g : Nat → Nat} : ∀ l : List Nat, (xorAll l fun e => f e ^^^ g e) = xorAll l f ^^^ xorAll l g
  | [] => (Nat.xor_self 0).symm
  | e :: l => by rw [xorAll_cons, xorAll_cons, xorAll_cons, all_xor l]; ac_rfl

omit good in
theorem sum_xor {val : Nat → Nat} {x y : Choice} : B.sum val (fun e => x e ^^ y e) = B.sum val x ^^^ B.sum val y := by
  unfold sum; rw [← all_xor]
  exact xorAll_congr fun e _ => by show (if x e ^^ y e then val e else 0) = _; cases x e <;> cases y e <;> simp

omit good in
theorem sum_only {val : Nat → Nat} {e : Nat} (h : e < B.graph.length) : B.sum val (only e) = val e := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [sum, xorAll_testBit]
  have := par_pick (n := B.graph.length) (v := e) h (S := fun j => (val j).testBit i)
  rw [← this]
  exact par_congr fun j _ => by unfold only; by_cases q : e = j <;> simp [q]

omit good in
theorem sum_none {val : Nat → Nat} {x : Choice} (h : ∀ e < B.graph.length, x e = false) : B.sum val x = 0 :=
  xorAll_zero fun e he => by rw [h e (List.mem_range.1 he)]; rfl

/-- What an edge adds to the syndrome. -/
def turns (B : Board) (e : Nat) : Nat := DecoderProof.flips (B.ends e)

omit good in
theorem syndrome_sum' {x : Choice} : B.graph.syndrome x = B.sum B.turns x := by
  have all : ∀ (G : Graph) (x : Choice), G.syndrome x = xorAll (List.range G.length) fun e => if x e then DecoderProof.flips ((G[e]?.map Edge.D).getD []) else 0 := by
    intro G
    induction G with
    | nil => exact fun _ => rfl
    | cons g G ih =>
      intro x
      rw [Graph.syndrome, ih, List.length_cons, List.range_succ_eq_map, xorAll_cons]
      congr 1
      unfold xorAll; rw [List.foldr_map]; rfl
  exact all _ _

omit good in
theorem observables_sum {x : Choice} : B.graph.observables x = B.sum B.flips x := by
  have all : ∀ (G : Graph) (x : Choice), G.observables x = xorAll (List.range G.length) fun e => if x e then (G[e]?.map Edge.obs).getD 0 else 0 := by
    intro G
    induction G with
    | nil => exact fun _ => rfl
    | cons g G ih =>
      intro x
      rw [Graph.observables, ih, List.length_cons, List.range_succ_eq_map, xorAll_cons]
      congr 1
      unfold xorAll; rw [List.foldr_map]; rfl
  exact all _ _

/-- What a search knows of an edge: its weight, what it adds to the syndrome, and a number. -/
abbrev Item := Nat × Nat × Nat

/-- The item of an edge. -/
def item (B : Board) (val : Nat → Nat) (e : Nat) : Item := (B.weight e, B.turns e, val e)

/-- The items of the edges at the node `v`. -/
def around (B : Board) (val : Nat → Nat) (v : Nat) : List Item := ((List.range B.graph.length).map (B.item val)).filter fun i => i.2.1.testBit v
end Board

/-- `f n`, but the kernel computes the number `n` first. -/
noncomputable def forced {α : Type} (n : Nat) (f : Nat → α) : α := Nat.rec (f 0) (fun m _ => f (Nat.succ m)) n

theorem forced_eq {α : Type} (n : Nat) (f : Nat → α) : forced n f = f n := by cases n <;> rfl

/-- Each leaf has a node and the items of its edges.  The nodes of `high` are not below `h`, with `t = 2 ^ v`. -/
inductive Finder where
  | leaf (v : Nat) (l : List Board.Item)
  | fork (h : Nat) (low high : Finder)

namespace Finder

/-- Goes on with the leaf of the last node of `t`. -/
noncomputable def find (T : Finder) (t : Nat) (k : Nat → List Board.Item → Bool) : Bool := Finder.rec k (fun h _ _ low high => Bool.rec low high (Nat.ble h t)) T

def leaves : Finder → List (Nat × List Board.Item)
  | leaf v l => [(v, l)]
  | fork _ low high => low.leaves ++ high.leaves

theorem find_leaf {t : Nat} {k : Nat → List Board.Item → Bool} : ∀ T : Finder, ∃ r ∈ T.leaves, T.find t k = k r.1 r.2
  | leaf v l => ⟨(v, l), .head _, rfl⟩
  | fork h low high => by
    show ∃ r ∈ _, (Bool.rec (low.find t k) (high.find t k) (Nat.ble h t) : Bool) = _
    cases Nat.ble h t with
    | false => obtain ⟨r, m, e⟩ := find_leaf (t := t) (k := k) low; exact ⟨r, List.mem_append_left _ m, e⟩
    | true => obtain ⟨r, m, e⟩ := find_leaf (t := t) (k := k) high; exact ⟨r, List.mem_append_right _ m, e⟩

/-- Each leaf has the items of all edges at its node. -/
def Right (B : Board) (val : Nat → Nat) (T : Finder) : Prop := ∀ r ∈ T.leaves, r.2 = B.around val r.1

end Finder

/-- **The search**: `k` holds for the weight and the sum of each set of edges for `t` that weighs at most `b`, and that is found from one node of `t` after the other.
`w` and `c` are what the edges before weigh and add, no edge weighs less than `m`, and there are at most `n` edges. -/
noncomputable def seek (T : Finder) (m : Nat) : Nat → Nat → Nat → Nat → Nat → (Nat → Nat → Bool) → Bool :=
  Nat.rec (fun t _ w c k => Bool.rec true (k w c) (Nat.beq t 0)) fun _ ih t b w c k =>
    Bool.rec (Bool.rec (T.find t fun v l => Bool.rec false (List.rec true (fun i _ r => Bool.rec r (Bool.rec false r (forced (Nat.xor t i.2.1) fun t => forced (Nat.sub b i.1) fun b =>
      forced (Nat.add w i.1) fun w => forced (Nat.xor c i.2.2) fun c => ih t b w c k)) (Nat.ble i.1 b)) l) (Nat.testBit t v)) true (Nat.blt b m)) (k w c) (Nat.beq t 0)

/-- Is there a set of edges for `t` that weighs at most `b`? -/
noncomputable def reach (T : Finder) (m : Nat) : Nat → Nat → Nat → Bool :=
  Nat.rec (fun t _ => Nat.beq t 0) fun _ ih t b =>
    Bool.rec (Bool.rec (T.find t fun _ l => List.rec false (fun i _ r => Bool.rec r (Bool.rec r true (forced (Nat.xor t i.2.1) fun t => forced (Nat.sub b i.1) fun b => ih t b))
      (Nat.ble i.1 b)) l) false (Nat.blt b m)) true (Nat.beq t 0)

private theorem all_items {f : Board.Item → Bool} {b : Nat} : ∀ {l : List Board.Item},
    (List.rec true (fun i _ r => Bool.rec r (Bool.rec false r (f i)) (Nat.ble i.1 b)) l : Bool) = true → ∀ i ∈ l, i.1 ≤ b → f i = true
  | [], _, _, m, _ => nomatch m
  | i :: l, h, j, m, le => by
    have h : (Bool.rec (List.rec true (fun i _ r => Bool.rec r (Bool.rec false r (f i)) (Nat.ble i.1 b)) l) (Bool.rec false (List.rec true (fun i _ r => Bool.rec r (Bool.rec false r (f i)) (Nat.ble i.1 b)) l) (f i))
      (Nat.ble i.1 b) : Bool) = true := h
    rcases List.mem_cons.1 m with rfl | m
    · rw [Nat.ble_eq_true_of_le le] at h
      cases q : f j with
      | true => rfl
      | false => rw [q] at h; exact nomatch h
    · refine all_items (l := l) ?_ j m le
      cases q : Nat.ble i.1 b with
      | false => rw [q] at h; exact h
      | true =>
        rw [q] at h
        cases q' : f i with
        | false => rw [q'] at h; exact nomatch h
        | true => rw [q'] at h; exact h

private theorem some_item {f : Board.Item → Bool} {b : Nat} : ∀ {l : List Board.Item},
    (List.rec false (fun i _ r => Bool.rec r (Bool.rec r true (f i)) (Nat.ble i.1 b)) l : Bool) = true → ∃ i ∈ l, i.1 ≤ b ∧ f i = true
  | [], h => nomatch h
  | i :: l, h => by
    have h : (Bool.rec (List.rec false (fun i _ r => Bool.rec r (Bool.rec r true (f i)) (Nat.ble i.1 b)) l) (Bool.rec (List.rec false (fun i _ r => Bool.rec r (Bool.rec r true (f i)) (Nat.ble i.1 b)) l) true (f i))
      (Nat.ble i.1 b) : Bool) = true := h
    have rest (h : (List.rec false (fun i _ r => Bool.rec r (Bool.rec r true (f i)) (Nat.ble i.1 b)) l : Bool) = true) : ∃ j ∈ i :: l, j.1 ≤ b ∧ f j = true := by
      obtain ⟨j, m, p⟩ := some_item h; exact ⟨j, .tail _ m, p⟩
    cases q : Nat.ble i.1 b with
    | false => rw [q] at h; exact rest h
    | true =>
      rw [q] at h
      cases q' : f i with
      | false => rw [q'] at h; exact rest h
      | true => exact ⟨i, .head _, Nat.le_of_ble_eq_true q, q'⟩

theorem beq_zero {t : Nat} (h : t ≠ 0) : Nat.beq t 0 = false := Bool.eq_false_iff.2 fun q => h (Nat.eq_of_beq_eq_true q)

namespace Board
variable {B : Board} [good : B.Good] {val : Nat → Nat} {T : Finder} {m : Nat}

omit good in
private theorem mem_around {v : Nat} {i : Item} : i ∈ B.around val v ↔ ∃ e < B.graph.length, (B.turns e).testBit v = true ∧ i = B.item val e := by
  unfold around
  rw [List.mem_filter, List.mem_map]
  constructor
  · rintro ⟨⟨e, he, rfl⟩, t⟩; exact ⟨e, List.mem_range.1 he, t, rfl⟩
  · rintro ⟨e, he, t, rfl⟩; exact ⟨⟨e, List.mem_range.2 he, rfl⟩, t⟩

/-- **`k` holds for each lightest set** that weighs at most `b`, if the search says so. -/
theorem seek_best (right : T.Right B val) (pos : 0 < m) (least : ∀ e < B.graph.length, m ≤ B.weight e) {k : Nat → Nat → Bool} : ∀ {n t b w c : Nat} {x : Choice}, B.graph.Best t x →
    B.graph.weight x ≤ b → B.graph.weight x ≤ n * m → seek T m n t b w c k = true → k (w + B.graph.weight x) (c ^^^ B.sum val x) = true := by
  -- the empty set
  have empty {x : Choice} (h : B.graph.Best 0 x) : B.graph.weight x = 0 ∧ B.sum val x = 0 := by
    have none : B.graph.weight quiet = 0 := by rw [weight_length]; exact (tot_congr fun _ _ => rfl).trans tot_none
    have zero : B.graph.syndrome quiet = 0 := by rw [syndrome_sum', sum_none (x := quiet) fun _ _ => rfl]
    have w : B.graph.weight x = 0 := by have := h.2 quiet zero; omega
    refine ⟨w, sum_none fun e he => ?_⟩
    cases q : x e with
    | false => rfl
    | true => have := weight_without he q; have := least e he; omega
  intro n
  induction n with
  | zero =>
    intro t b w c x best le few h
    have zero : B.graph.weight x = 0 := by omega
    have : B.sum B.turns x = 0 := sum_none fun e he => by
      cases q : x e with
      | false => rfl
      | true => have := weight_without he q; have := least e he; omega
    have z : t = 0 := by rw [← best.1, syndrome_sum', this]
    subst z
    rw [(empty best).1, (empty best).2, Nat.xor_zero]; exact h
  | succ n ih =>
    intro t b w c x best le few h
    by_cases z : t = 0
    · subst z
      rw [(empty best).1, (empty best).2, Nat.xor_zero]; exact h
    have h : (Bool.rec (Bool.rec (T.find t fun v l => Bool.rec false (List.rec true (fun i _ r => Bool.rec r (Bool.rec false r (forced (Nat.xor t i.2.1) fun t => forced (Nat.sub b i.1) fun b =>
      forced (Nat.add w i.1) fun w => forced (Nat.xor c i.2.2) fun c => seek T m n t b w c k)) (Nat.ble i.1 b)) l) (Nat.testBit t v)) true (Nat.blt b m)) (k w c) (Nat.beq t 0) : Bool) = true := h
    rw [beq_zero z] at h
    obtain ⟨r, leaf, eq⟩ := T.find_leaf (t := t) (k := fun v l => Bool.rec false (List.rec true (fun i _ r => Bool.rec r (Bool.rec false r (forced (Nat.xor t i.2.1) fun t => forced (Nat.sub b i.1) fun b =>
      forced (Nat.add w i.1) fun w => forced (Nat.xor c i.2.2) fun c => seek T m n t b w c k)) (Nat.ble i.1 b)) l) (Nat.testBit t v))
    -- there is an edge, so `b` is at least `m`
    have edge {v : Nat} (on : t.testBit v = true) : ∃ e < B.graph.length, x e = true ∧ (B.turns e).testBit v = true := by
      have odd : (B.sum B.turns x).testBit v = true := by rw [← syndrome_sum', best.1]; exact on
      rw [sum, xorAll_testBit] at odd
      obtain ⟨e, he, on⟩ := par_true odd
      have xe : x e = true := by cases q : x e; rw [q, if_neg (by decide), Nat.zero_testBit] at on; exact on; rfl
      rw [xe, if_pos rfl] at on
      exact ⟨e, he, xe, on⟩
    have more : Nat.blt b m = false := by
      obtain ⟨v, on⟩ := Nat.exists_testBit_of_ne_zero z
      obtain ⟨e, he, xe, _⟩ := edge on
      have := weight_without he xe; have := least e he
      refine Bool.eq_false_iff.2 fun q => ?_
      rw [Nat.blt_eq] at q; omega
    rw [more] at h
    have h := eq.symm.trans h
    cases on : Nat.testBit t r.1 with
    | false => rw [on] at h; exact nomatch h
    | true =>
      rw [on] at h
      obtain ⟨e, he, xe, on⟩ := edge on
      have w' := weight_without he xe
      have big := least e he
      have h := all_items (f := fun i => forced (Nat.xor t i.2.1) fun t => forced (Nat.sub b i.1) fun b => forced (Nat.add w i.1) fun w => forced (Nat.xor c i.2.2) fun c => seek T m n t b w c k) h
        (B.item val e) (by rw [right r leaf]; exact mem_around.2 ⟨e, he, on, rfl⟩) (by show B.weight e ≤ b; omega)
      simp only [forced_eq] at h
      have rest : B.graph.Best (t ^^^ B.turns e) fun i => x i ^^ only e i := by
        refine ⟨by rw [syndrome_sum', sum_xor, sum_only he, ← syndrome_sum', best.1], fun y hy => ?_⟩
        have := best.2 (fun i => y i ^^ only e i) (by rw [syndrome_sum', sum_xor, sum_only he, ← syndrome_sum', hy, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero])
        have := B.graph.weight_xor (x := y) (y := only e)
        rw [weight_only he] at this
        omega
      rw [Nat.add_mul, Nat.one_mul] at few
      have found := ih (w := w + B.weight e) (c := c ^^^ val e) rest (b := b - B.weight e) (by omega) (by omega) h
      rw [sum_xor, sum_only he] at found
      rw [show w + B.graph.weight x = w + B.weight e + B.graph.weight (fun i => x i ^^ only e i) by omega,
        show c ^^^ B.sum val x = c ^^^ val e ^^^ (B.sum val x ^^^ val e) by rw [Nat.xor_comm (B.sum val x), ← Nat.xor_assoc, Nat.xor_assoc c, Nat.xor_self, Nat.xor_zero]]
      exact found

/-- **There is a set** that weighs at most `b`, if this search says so. -/
theorem reach_some (right : T.Right B val) : ∀ {n t b : Nat}, reach T m n t b = true → ∃ x, B.graph.syndrome x = t ∧ B.graph.weight x ≤ b := by
  have empty {b : Nat} : ∃ x, B.graph.syndrome x = 0 ∧ B.graph.weight x ≤ b :=
    ⟨quiet, by rw [syndrome_sum', sum_none (x := quiet) fun _ _ => rfl], by rw [weight_length]; exact Nat.le_trans (Nat.le_of_eq ((tot_congr fun _ _ => rfl).trans tot_none)) (Nat.zero_le _)⟩
  intro n
  induction n with
  | zero => intro t b h; obtain rfl := Nat.eq_of_beq_eq_true h; exact empty
  | succ n ih =>
    intro t b h
    by_cases z : t = 0
    · subst z; exact empty
    have h : (Bool.rec (Bool.rec (T.find t fun _ l => List.rec false (fun i _ r => Bool.rec r (Bool.rec r true (forced (Nat.xor t i.2.1) fun t => forced (Nat.sub b i.1) fun b => reach T m n t b))
      (Nat.ble i.1 b)) l) false (Nat.blt b m)) true (Nat.beq t 0) : Bool) = true := h
    rw [beq_zero z] at h
    cases q : Nat.blt b m with
    | true => rw [q] at h; exact nomatch h
    | false =>
      rw [q] at h
      obtain ⟨r, leaf, eq⟩ := T.find_leaf (t := t) (k := fun _ l => List.rec false (fun i _ r => Bool.rec r (Bool.rec r true (forced (Nat.xor t i.2.1) fun t => forced (Nat.sub b i.1) fun b => reach T m n t b))
        (Nat.ble i.1 b)) l)
      obtain ⟨i, mem, le, h⟩ := some_item (f := fun i => forced (Nat.xor t i.2.1) fun t => forced (Nat.sub b i.1) fun b => reach T m n t b) (eq.symm.trans h)
      simp only [forced_eq] at h
      rw [right r leaf] at mem
      obtain ⟨e, he, _, rfl⟩ := mem_around.1 mem
      obtain ⟨x, s, w⟩ := ih h
      have s : B.graph.syndrome x = t ^^^ B.turns e := s
      have w : B.graph.weight x ≤ b - B.weight e := w
      have le : B.weight e ≤ b := le
      refine ⟨fun i => x i ^^ only e i, by rw [syndrome_sum', sum_xor, sum_only he, ← syndrome_sum', s, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero], ?_⟩
      have := B.graph.weight_xor (x := x) (y := only e)
      rw [weight_only he] at this
      omega

end Board

namespace Blossom
variable {B : Board}

theorem ones_xor {a b : Nat} : ones B (a ^^^ b) ≤ ones B a + ones B b := by
  unfold ones; rw [← tot_add]
  exact tot_le_tot fun i _ => by rw [Nat.testBit_xor]; cases a.testBit i <;> cases b.testBit i <;> decide

/-- A set of edges has at most two nodes for each edge. -/
theorem ones_weight [B.Good] (pairs : B.Pairs) {m : Nat} (least : ∀ e < B.graph.length, m ≤ B.weight e) (x : Choice) : ones B (B.graph.syndrome x) * m ≤ 2 * B.graph.weight x := by
  have zero : ones B 0 = 0 := (tot_congr fun i _ => by rw [Nat.zero_testBit]; rfl).trans tot_none
  have one {d : Nat} : ones B (2 ^ d) ≤ 1 := by
    unfold ones
    by_cases h : d < B.detectors
    · exact Nat.le_trans (Nat.le_of_eq ((tot_congr fun i _ => by rw [Nat.testBit_two_pow]; by_cases e : d = i <;> simp [e]).trans (tot_one' h (f := fun _ => 1)))) (Nat.le_refl 1)
    · refine Nat.le_trans (Nat.le_of_eq ((tot_congr fun i hi => ?_).trans tot_none)) (Nat.zero_le _)
      rw [Nat.testBit_two_pow, decide_eq_false (by omega)]; rfl
  have two : ∀ l : List Nat, ones B (DecoderProof.flips l) ≤ l.length := by
    intro l
    induction l with
    | nil => exact Nat.le_of_eq zero
    | cons d l ih =>
      have := @one d; have := ones_xor (B := B) (a := 2 ^ d) (b := DecoderProof.flips l)
      rw [DecoderProof.flips, List.length_cons]; omega
  rw [Board.syndrome_sum', Board.weight_length, Board.sum]
  have all : ∀ n ≤ B.graph.length, ones B (xorAll (List.range n) fun e => if x e then B.turns e else 0) * m ≤ 2 * tot n fun e => if x e then B.weight e else 0 := by
    intro n
    induction n with
    | zero => intro _; show ones B 0 * m ≤ _; rw [zero, Nat.zero_mul]; exact Nat.zero_le _
    | succ n ih =>
      intro hn
      have ih := ih (by omega)
      rw [xorAll_range, tot]
      have xor := Nat.mul_le_mul_right m (ones_xor (B := B) (a := if x n then B.turns n else 0) (b := xorAll (List.range n) fun e => if x e then B.turns e else 0))
      rw [Nat.add_mul] at xor
      have new : ones B (if x n then B.turns n else 0) * m ≤ 2 * if x n then B.weight n else 0 := by
        cases x n with
        | false => show ones B 0 * m ≤ _; rw [zero, Nat.zero_mul]; exact Nat.zero_le _
        | true => exact Nat.mul_le_mul (Nat.le_trans (two _) (pairs n)) (least n (by omega))
      omega
  exact all _ (Nat.le_refl _)
end Blossom
end DecoderProof.IR.Named
