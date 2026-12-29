import DecoderProof.ColorPaths
/-!
# The loops of the decoder for color codes that are not in `Blossom`

What is to be matched in a layer, and the edges of the paths between partners.
-/
namespace DecoderProof.IR.Named
open Net Rows

namespace Color
variable [Limits] {B : Board} [good : B.Good] {σ : State} {Q : State → Prop}
open Blossom

/-! ## What is to be matched -/

/-- The numbers `v < n` with `v % 8 = c`, as bits. -/
def mask (c : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => mask c n ||| if n % 8 = c then 2 ^ n else 0

omit [Limits] in
theorem mask_bit {c n v : Nat} : (mask c n).testBit v = (decide (v < n) && decide (v % 8 = c)) := by
  induction n with
  | zero => simp [mask]
  | succ n ih =>
    rw [mask, Nat.testBit_or, ih]
    by_cases e : n = v
    · subst e
      by_cases q : n % 8 = c
      · rw [if_pos q, Nat.testBit_two_pow]; simp [q]
      · rw [if_neg q, Nat.zero_testBit]; simp [q]
    · have : (if n % 8 = c then 2 ^ n else 0).testBit v = false := by
        split
        · rw [Nat.testBit_two_pow]; exact decide_eq_false e
        · exact Nat.zero_testBit v
      rw [this, Bool.or_false]
      have : (v < n + 1) = (v < n) := propext (by omega)
      simp only [this]

/-- The part of the syndrome in the layer `l` of the color `a`. -/
def part (B : Board) (l a s : Nat) : Nat := s &&& mask (4 * l + a) B.detectors

/-- The nodes that stand for these edges: that with the number `g.flips[e]` for the edge `e`. -/
def pairs (B : Board) (x : Choice) : Nat := xorAll (List.range B.graph.length) fun e => if x e = true ∧ B.flips e < B.detectors then 2 ^ B.flips e else 0

omit [Limits] good in
theorem part_bit {l a s v : Nat} : (part B l a s).testBit v = (decide (v < B.detectors) && (s.testBit v && decide (v % 8 = 4 * l + a))) := by
  rw [part, Nat.testBit_and, mask_bit]
  cases s.testBit v <;> simp

omit [Limits] good in
theorem pairs_bit {x : Choice} {v : Nat} : (pairs B x).testBit v = (decide (v < B.detectors) && par B.graph.length fun e => x e && decide (B.flips e = v)) := by
  rw [pairs, xorAll_testBit, ← par_and]
  refine par_congr fun e _ => ?_
  by_cases q : x e = true ∧ B.flips e < B.detectors
  · rw [if_pos q, Nat.testBit_two_pow, q.1]
    by_cases r : B.flips e = v
    · subst r; simp [q.2]
    · simp [r]
  · rw [if_neg q, Nat.zero_testBit]
    by_cases r : B.flips e = v
    · subst r
      cases h : x e with
      | false => simp
      | true => rw [decide_eq_false fun l => q ⟨h, l⟩]; rfl
    · simp [r]

omit [Limits] good in
theorem low {t : Nat} (h : ∀ v, B.detectors ≤ v → t.testBit v = false) : t < 2 ^ B.detectors := Nat.lt_pow_two_of_testBit _ h

omit [Limits] good in
theorem wipe_right {sure : Bool} (suits : Suits B) (zero : σ.var 16 = 0) (enough : sure = true → B.graph.length ≤ σ.turns)
    (h : ∀ τ, But wipe.writes σ τ → (∀ e < B.graph.length, τ.bit 16 e = false) → (sure = true → σ.turns ≤ τ.turns + B.graph.length) → Q τ) : wlp B sure wipe Q σ := by
  have := suits.edges
  have sz : size = 4294967296 := rfl
  refine times (n := B.graph.length) (fun j τ => ∀ e < j, τ.bit 16 e = false) 0 (fun _ => rfl) zero (fun _ h => nomatch h) (fun s => by have := enough s; fit)
    (fun j τ hj _ eq inv _ => ?_) fun τ same inv left => h τ same inv fun s => by have := left s; fit
  run_if wipe.body
  simp only [eq]
  small
  refine ⟨trivial, fun e he => ?_, fun _ => by fit⟩
  by_cases q : e = j
  · rw [if_pos q]; rfl
  · rw [if_neg q]; exact inv e (by fit)

omit [Limits] good in
private theorem and_bit {a : Bool} {p : Prop} [Decidable p] : ((a.toNat &&& if p then 1 else 0) % 2 == 1) = (a && decide p) := by
  cases a <;> by_cases h : p <;> simp [h]

omit [Limits] good in
theorem not_bit {a : Bool} : ((1 + (size - a.toNat)) % size % 2 == 1) = !a := by cases a <;> decide

omit good in
theorem fire_right {sure : Bool} {l a : Nat} (suits : Suits B) (hl : l < 2) (ha : a < 3) (vl : σ.var 19 = l) (va : σ.var 15 = a) (zero : σ.var 20 = 0)
    (enough : sure = true → B.detectors ≤ σ.turns)
    (h : ∀ τ, But fire.writes σ τ → (∀ v, τ.bit 15 v = if v < B.detectors then (σ.bit 17 v && decide (v % 8 = 4 * l + a)) else σ.bit 15 v) →
      (sure = true → σ.turns ≤ τ.turns + B.detectors) → Q τ) : wlp B sure fire Q σ := by
  have := suits.detectors
  have sz : size = 4294967296 := rfl
  refine times (n := B.detectors) (fun j τ => ∀ v, τ.bit 15 v = if v < j then (σ.bit 17 v && decide (v % 8 = 4 * l + a)) else σ.bit 15 v) 0 (fun _ => rfl) zero
    (fun v => by simp) (fun s => by have := enough s; fit) (fun j τ hj same eq inv _ => ?_) fun τ same inv left => h τ same inv fun s => by have := left s; fit
  have e1 := (same.var 19 (by free)).trans vl
  have e2 := (same.var 15 (by free)).trans va
  have e3 := same.bit 17 (by free)
  have e4 : j &&& 7 = j % 8 := Nat.and_two_pow_sub_one_eq_mod j 3
  run_if fire.body
  simp only [eq, e1, e2, e3, e4]
  small
  refine ⟨trivial, fun v => ?_, fun _ => by fit⟩
  by_cases q : v = j
  · subst q; rw [if_pos rfl, if_pos (Nat.lt_succ_self v), and_bit]
  · rw [if_neg q, inv v]
    have : (v < j + 1) = (v < j) := propext (by fit)
    simp only [this]

omit [Limits] good in
theorem toggle_right {sure : Bool} (suits : Suits B) (zero : σ.var 23 = 0) (enough : sure = true → B.graph.length ≤ σ.turns)
    (h : ∀ τ, But toggle.writes σ τ → (∀ v, τ.bit 15 v = (σ.bit 15 v ^^ (pairs B (σ.bit 16)).testBit v)) →
      (sure = true → σ.turns ≤ τ.turns + B.graph.length) → Q τ) : wlp B sure toggle Q σ := by
  have := suits.edges
  have sz : size = 4294967296 := rfl
  refine times (n := B.graph.length) (fun j τ => ∀ v, τ.bit 15 v = (σ.bit 15 v ^^ (decide (v < B.detectors) && par j fun e => σ.bit 16 e && decide (B.flips e = v)))) 0
    (fun _ => rfl) zero (fun v => by simp [par]) (fun s => by have := enough s; fit) (fun j τ hj same eq inv _ => ?_)
    fun τ same inv left => h τ same (fun v => by rw [inv, pairs_bit]) fun s => by have := left s; fit
  have e1 := same.bit 16 (by free)
  run_if toggle.body
  simp only [eq, e1, bit_ne, bit_eq, not_bit]
  small
  refine ⟨fun u => ⟨fun lt _ _ => ⟨trivial, fun v => ?_, fun _ => by fit⟩, fun ge => ⟨trivial, fun v => ?_, fun _ => by fit⟩⟩, fun u => ⟨trivial, fun v => ?_, fun _ => by fit⟩⟩
  · rw [par]
    by_cases q : v = B.flips j
    · subst q; rw [if_pos rfl, inv, u, decide_eq_true lt, decide_eq_true rfl]
      generalize par j _ = i; cases σ.bit 15 (B.flips j) <;> cases i <;> rfl
    · rw [if_neg q, inv, decide_eq_false (Ne.symm q), Bool.and_false, Bool.false_xor]
  · rw [par, inv]
    by_cases q : B.flips j = v
    · subst q; rw [decide_eq_false ge, Bool.false_and, Bool.false_and]
    · rw [decide_eq_false q, Bool.and_false, Bool.false_xor]
  · rw [par, inv, u, Bool.false_and, Bool.false_xor]

omit good in
theorem empty_right {sure : Bool} (zero : σ.var 27 = 0) (enough : sure = true → cap * cap ≤ σ.turns)
    (h : ∀ τ, But empty.writes σ τ → (∀ i < cap * cap, τ.word 8 i = 0 ∧ τ.word 9 i = 0 ∧ τ.word 10 i = 0) →
      (sure = true → σ.turns ≤ τ.turns + cap * cap) → Q τ) : wlp B sure empty Q σ := by
  have := bounds
  have sz : size = 4294967296 := rfl
  refine times (n := cap * cap) (fun j τ => ∀ i < j, τ.word 8 i = 0 ∧ τ.word 9 i = 0 ∧ τ.word 10 i = 0) 0 (fun _ => rfl) zero (fun _ h => nomatch h)
    (fun s => by have := enough s; fit) (fun j τ hj _ eq inv _ => ?_) fun τ same inv left => h τ same inv fun s => by have := left s; fit
  run_if empty.body
  simp only [eq]
  small
  refine ⟨trivial, fun i hi => ?_, fun _ => by fit⟩
  by_cases q : i = j
  · simp only [if_pos q, and_self]
  · simp only [if_neg q]; exact inv i (by fit)

/-- The turns of the loops before a matching. -/
def ready (B : Board) : Nat := B.detectors + B.graph.length + cap * cap

omit good in
/-- **What is to be matched** in the layer `l` of the color `a`: its part of the syndrome, and the nodes of the edges that are used. -/
theorem nodes_right {sure : Bool} {s l a : Nat} (suits : Suits B) (hl : l < 2) (ha : a < 3) :
    Counted B sure (ready B) (fun σ => σ.var 19 = l ∧ σ.var 15 = a ∧ σ.bit 17 = s.testBit ∧ ∀ v, B.detectors ≤ v → σ.bit 15 v = false) nodes
      fun σ => Given (part B l a s ^^^ pairs B (σ.bit 16)) (inner.sees σ) := by
  intro σ ⟨vl, va, b, beyond⟩ enough
  unfold ready at *
  refine step_seqs.2 (step_set.2 (step_seqs.2 (fire_right suits hl ha vl va rfl (fun s => by have := enough s; show _ ≤ σ.turns; fit) fun τ1 s1 c1 l1 =>
    step_seqs.2 (step_set.2 (step_seqs.2 (toggle_right suits rfl (fun s => by have := enough s; have := l1 s; have l1 : σ.turns ≤ τ1.turns + _ := l1 s; show _ ≤ τ1.turns; fit)
      fun τ2 s2 c2 l2 => step_seqs.2 (step_set.2 (step_one.2 (empty_right rfl (fun s => ?_) fun τ3 s3 c3 l3 => ⟨⟨funext fun v => ?_, c3⟩, fun s => ?_⟩)))))))))
  · have := enough s; have l1 : σ.turns ≤ τ1.turns + _ := l1 s; have l2 : τ1.turns ≤ τ2.turns + _ := l2 s
    show _ ≤ τ2.turns; fit
  · have u : τ3.bit 16 = τ1.bit 16 := (s3.bit 16 (by free)).trans (s2.bit 16 (by free))
    show τ3.bit 15 v = _
    rw [s3.bit 15 (by free)]
    show τ2.bit 15 v = _
    rw [c2, u, Nat.testBit_xor]
    show (τ1.bit 15 v ^^ _) = _
    rw [c1, part_bit]
    show ((if v < B.detectors then (σ.bit 17 v && _) else σ.bit 15 v) ^^ (pairs B (τ1.bit 16)).testBit v) = _
    by_cases q : v < B.detectors
    · rw [if_pos q, b, decide_eq_true q, Bool.true_and]
    · rw [if_neg q, beyond v (by fit), decide_eq_false q, Bool.false_and]
  · have := enough s; have l1 : σ.turns ≤ τ1.turns + _ := l1 s; have l2 : τ1.turns ≤ τ2.turns + _ := l2 s; have l3 : τ2.turns ≤ τ3.turns + _ := l3 s
    fit

/-! ## The nodes of the detectors -/

/-- Detector `i` has the color `i % 3`, and it stands at three nodes: `8·i + 4 + own` for its own color, and `8·i + a` for each other color `a`. -/
def standing (s v : Nat) : Bool := s.testBit (v / 8) && decide (if v % 8 < 3 then v % 8 ≠ v / 8 % 3 else v % 8 = v / 8 % 3 + 4)

/-- **The nodes of the detectors `s`**, below `n`. -/
def stands (s : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => stands s n ||| bif standing s n then 2 ^ n else 0

omit [Limits] in
theorem stands_bit {s n v : Nat} : (stands s n).testBit v = (decide (v < n) && standing s v) := by
  induction n with
  | zero => simp [stands]
  | succ n ih =>
    rw [stands, Nat.testBit_or, ih]
    by_cases e : v = n
    · subst e
      cases standing s v
      · simp
      · simp [Nat.testBit_two_pow]
    · have : (bif standing s n then 2 ^ n else 0).testBit v = false := by
        cases standing s n
        · exact Nat.zero_testBit v
        · show (2 ^ n).testBit v = false
          rw [Nat.testBit_two_pow]; exact decide_eq_false (Ne.symm e)
      rw [this, Bool.or_false]
      have : (v < n + 1) = (v < n) := propext (by omega)
      simp only [this]

omit [Limits] in
private theorem set_bit {f g c : Nat → Bool} {j : Nat} {b : Bool} (inv : ∀ v, f v = if v < j then c v else g v) (h : b = c j) (v : Nat) :
    (if v = j then b else f v) = if v < j + 1 then c v else g v := by
  by_cases q : v = j
  · subst q; rw [if_pos rfl, if_pos (Nat.lt_succ_self v), h]
  · rw [if_neg q, inv]
    have : (v < j + 1) = (v < j) := propext (by omega)
    simp only [this]

omit good in
theorem spots_right {sure : Bool} (suits : Suits B) (zero5 : σ.var 5 = 0) (zero6 : σ.var 6 = 0) (zero : σ.var 7 = 0) (enough : sure = true → B.detectors ≤ σ.turns)
    (h : ∀ τ, But spots.writes σ τ → (∀ v, τ.bit 17 v = if v < B.detectors then (σ.bit 0 (v / 8) && decide (if v % 8 < 3 then v % 8 ≠ v / 8 % 3 else v % 8 = v / 8 % 3 + 4)) else σ.bit 17 v) →
      (sure = true → σ.turns ≤ τ.turns + B.detectors) → Q τ) : wlp B sure spots Q σ := by
  have := suits.detectors
  have sz : size = 4294967296 := rfl
  refine times (n := B.detectors) (fun j τ => τ.var 5 = j / 8 ∧ τ.var 6 = j / 8 % 3 ∧
      ∀ v, τ.bit 17 v = if v < j then (σ.bit 0 (v / 8) && decide (if v % 8 < 3 then v % 8 ≠ v / 8 % 3 else v % 8 = v / 8 % 3 + 4)) else σ.bit 17 v) 0 (fun _ => rfl) zero
    ⟨zero5, zero6, fun v => by simp⟩ (fun s => by have := enough s; fit) (fun j τ hj same eq ⟨v5, v6, inv⟩ _ => ?_) fun τ same inv left => h τ same inv.2.2 fun s => by have := left s; fit
  have e3 := same.bit 0 (by free)
  have e4 : j &&& 7 = j % 8 := Nat.and_two_pow_sub_one_eq_mod j 3
  have here : j / 8 < B.detectors := by omega
  run_if spots.body
  simp only [eq, v5, v6, e3, e4]
  small
  have own (lt : j % 8 < 3) := set_bit (c := fun v => σ.bit 0 (v / 8) && decide (if v % 8 < 3 then v % 8 ≠ v / 8 % 3 else v % 8 = v / 8 % 3 + 4)) inv
    (b := ((σ.bit 0 (j / 8)).toNat &&& if j % 8 ≠ j / 8 % 3 then 1 else 0) % 2 == 1) (by rw [and_bit]; simp only [lt, if_true])
  have other (lt : ¬ j % 8 < 3) := set_bit (c := fun v => σ.bit 0 (v / 8) && decide (if v % 8 < 3 then v % 8 ≠ v / 8 % 3 else v % 8 = v / 8 % 3 + 4)) inv
    (b := ((σ.bit 0 (j / 8)).toNat &&& if j % 8 = j / 8 % 3 + 4 then 1 else 0) % 2 == 1) (by rw [and_bit]; simp only [lt, if_false])
  have more {v : Nat} : sure = true → τ.turns ≤ τ.turns + v := fun _ => Nat.le_add_right _ _
  exact ⟨fun _ => here, fun _ => ⟨fun lt _ => ⟨fun last => ⟨fun three => ⟨trivial, ⟨by omega, by omega, own lt⟩, more⟩, fun three => ⟨trivial, ⟨by omega, by omega, own lt⟩, more⟩⟩,
      fun last => ⟨trivial, ⟨by omega, by omega, own lt⟩, more⟩⟩,
    fun lt _ => ⟨fun last => ⟨fun three => ⟨trivial, ⟨by omega, by omega, other lt⟩, more⟩, fun three => ⟨trivial, ⟨by omega, by omega, other lt⟩, more⟩⟩,
      fun last => ⟨trivial, ⟨by omega, by omega, other lt⟩, more⟩⟩⟩⟩

/-! ## Back to the start of a path -/

theorem edge_right {sure : Bool} {v : Nat} (suits : Suits B) (hv : v ≤ B.detectors) (vv : σ.var 160 = v) (zero : σ.var 163 = 0) (none : σ.var 161 = B.graph.length)
    (w12 : Blossom.Ends B σ) (small' : ∀ u ≤ B.detectors, σ.word 4 u ≤ long) (enough : sure = true → B.graph.length ≤ σ.turns)
    (h : ∀ τ, But edge.writes σ τ → (τ.var 161 = B.graph.length ∧ ∀ e < B.graph.length, ∀ b, ¬ B.Tight (σ.word 4) e v b) ∨
        (τ.var 161 < B.graph.length ∧ B.Tight (σ.word 4) (τ.var 161) v (τ.var 162)) →
      (sure = true → σ.turns ≤ τ.turns + B.graph.length) → Q τ) : wlp B sure edge Q σ := by
  have := suits.edges; have := suits.detectors; have := bounds
  have sz : size = 4294967296 := rfl
  refine times (n := B.graph.length) (fun j τ => (τ.var 161 = B.graph.length ∧ ∀ e < j, ∀ b, ¬ B.Tight (σ.word 4) e v b) ∨
      (τ.var 161 < B.graph.length ∧ B.Tight (σ.word 4) (τ.var 161) v (τ.var 162))) 0 (fun _ => rfl) zero (.inl ⟨none, fun _ h => nomatch h⟩)
    (fun s => by have := enough s; fit) (fun j τ hj same eq inv _ => ?_) fun τ same inv left => h τ same inv fun s => by have := left s; fit
  have e1 : τ.word 1 j = B.one j := by rw [same.word 1 (by free)]; exact (w12 j hj).1
  have e2 : τ.word 2 j = B.two j := by rw [same.word 2 (by free)]; exact (w12 j hj).2
  have e3 := (same.var 160 (by free)).trans vv
  have e4 := same.word 4 (by free)
  have h1 := good.one_le j; have h2 := good.two_le j
  have lv := small' v hv
  have dv : v < B.detectors + 1 := by omega
  -- the edge `j` from `v` to `b` is taken if it is tight
  have take {b : Nat} (ends : B.Ends j v b) (lt : σ.word 4 b < σ.word 4 v) (w : B.weight j = σ.word 4 v - σ.word 4 b) :
      (j = B.graph.length ∧ ∀ e < j + 1, ∀ b, ¬ B.Tight (σ.word 4) e v b) ∨ (j < B.graph.length ∧ B.Tight (σ.word 4) j v b) := .inr ⟨hj, ends, lt, w⟩
  -- and nothing changes if it is not
  have leave (not : ∀ b, ¬ B.Tight (σ.word 4) j v b) :
      (τ.var 161 = B.graph.length ∧ ∀ e < j + 1, ∀ b, ¬ B.Tight (σ.word 4) e v b) ∨ (τ.var 161 < B.graph.length ∧ B.Tight (σ.word 4) (τ.var 161) v (τ.var 162)) :=
    inv.imp (fun ⟨n, all⟩ => ⟨n, fun e he c T => if q : e = j then not c (q ▸ T) else all e (by omega) c T⟩) id
  -- what an edge between `v` and `b` does
  have both {b : Nat} (hb : b ≤ B.detectors) (ends : B.Ends j v b) (only : ∀ c, B.Ends j v c → c = b) :
      ((σ.word 4 b < σ.word 4 v ∧ B.weight j = σ.word 4 v - σ.word 4 b) ∨ ∀ c, ¬ B.Tight (σ.word 4) j v c) ∧
      (σ.word 4 b < σ.word 4 v → (σ.word 4 v + (4294967296 - σ.word 4 b)) % 4294967296 = σ.word 4 v - σ.word 4 b) := by
    have lb := small' b hb
    refine ⟨?_, fun lt => by omega⟩
    by_cases t : σ.word 4 b < σ.word 4 v ∧ B.weight j = σ.word 4 v - σ.word 4 b
    · exact .inl t
    · exact .inr fun c T => t (only c T.1 ▸ T.2)
  by_cases c : B.two j = v
  · obtain ⟨t, sub⟩ := both h1 (.inr ⟨c.symm, rfl⟩) fun u E => E.elim (fun ⟨p, q⟩ => by rw [q, c, p]) fun ⟨_, q⟩ => q
    have d := Nat.lt_succ_of_le h1
    run_if edge.body
    simp only [eq, e1, e2, e3, e4, c, bit_eq, bit_ne]
    small
    rcases t with ⟨lt, w⟩ | not
    · have T := take (.inr ⟨c.symm, rfl⟩) lt w
      simp only [sub lt, w, lt, dv, d, T]; simp
    · have L := leave not
      by_cases lt : σ.word 4 (B.one j) < σ.word 4 v
      · have w : ¬ B.weight j = σ.word 4 v - σ.word 4 (B.one j) := fun w => not _ ⟨.inr ⟨c.symm, rfl⟩, lt, w⟩
        simp only [sub lt, w, lt, dv, d, L]; simp
      · simp only [lt, dv, d, L]; simp
  · have only : ∀ u, B.Ends j v u → B.one j = v ∧ u = B.two j := fun u E => E.elim (fun ⟨p, q⟩ => ⟨p.symm, q⟩) fun ⟨p, _⟩ => absurd p.symm c
    run_if edge.body
    simp only [eq, e1, e2, e3, e4, c, bit_eq, bit_ne]
    small
    by_cases a : B.one j = v
    · obtain ⟨t, sub⟩ := both h2 (.inl ⟨a.symm, rfl⟩) fun u E => (only u E).2
      have d := Nat.lt_succ_of_le h2
      rcases t with ⟨lt, w⟩ | not
      · have T := take (.inl ⟨a.symm, rfl⟩) lt w
        simp only [a, sub lt, w, lt, dv, d, T]; simp
      · have L := leave not
        by_cases lt : σ.word 4 (B.two j) < σ.word 4 v
        · have w : ¬ B.weight j = σ.word 4 v - σ.word 4 (B.two j) := fun w => not _ ⟨.inl ⟨a.symm, rfl⟩, lt, w⟩
          simp only [a, sub lt, w, lt, dv, d, L]; simp
        · simp only [a, lt, dv, d, L]; simp
    · have := leave fun u T => a (only u T.1).1
      simp [a, this]

end Color
end DecoderProof.IR.Named
