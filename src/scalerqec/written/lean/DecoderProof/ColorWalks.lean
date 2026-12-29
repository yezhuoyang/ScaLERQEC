import DecoderProof.ColorLoops
/-!
# The edges of a lightest matching

`walks_right`: the paths between all partners, taken together, are a lightest set of edges.  `sums_right`: what such a set weighs and flips.
-/
namespace DecoderProof.IR.Named
open Net Rows

namespace Board
variable {B : Board} [good : B.Good]

/-- `Board.join` for given edges `z` of a path. -/
theorem join_with {k : Nat} {M : Map k} (MM : ∀ v, M (M v) = v) {node : Nat → Nat} (one : ∀ i j, i < k → j < k → node i = node j → i = j) {d : Fin k → Fin k → Nat}
    (sym : ∀ u v, d u v = d v u) {x z : Choice} {j : Fin k} (lt : j < M j)
    (s : ∀ v ≤ B.detectors, B.net.sees z v = (decide (node j = v) ^^ decide (node (M j) = v))) (l : B.graph.weight z ≤ d j (M j))
    (odd : ∀ v ≤ B.detectors, B.net.sees x v = true ↔ ∃ i : Fin k, (i < j ∨ M i < j) ∧ node i = v)
    (le : (2 * B.graph.weight x : Int) ≤ total fun v => if v < j ∨ M v < j then (d v (M v) : Int) else 0) :
    (∀ v ≤ B.detectors, B.net.sees (fun e => x e ^^ z e) v = true ↔ ∃ i : Fin k, (i.val < j + 1 ∨ (M i).val < j + 1) ∧ node i = v) ∧
      (2 * B.graph.weight (fun e => x e ^^ z e) : Int) ≤ total fun v => if v.val < j + 1 ∨ (M v).val < j + 1 then (d v (M v) : Int) else 0 := by
  have ne : node j ≠ node (M j) := fun e => by have := one _ _ j.isLt (M j).isLt e; omega
  have jM := MM j
  refine ⟨fun v hv => ?_, ?_⟩
  · rw [sees_xor, s v hv]
    have := odd v hv
    by_cases a : node j = v
    · have no : ¬ B.net.sees x v = true := fun h => by
        obtain ⟨i, lt', e⟩ := this.1 h
        have : i = j := Fin.ext (one _ _ i.isLt j.isLt (e.trans a.symm))
        subst this; omega
      have b : ¬ node (M j) = v := fun b => ne (a.trans b.symm)
      simp only [a, b, Bool.eq_false_iff.2 no]
      exact ⟨fun _ => ⟨j, .inl (Nat.lt_succ_self _), a⟩, fun _ => by simp⟩
    · by_cases b : node (M j) = v
      · have no : ¬ B.net.sees x v = true := fun h => by
          obtain ⟨i, lt', e⟩ := this.1 h
          have : i = M j := Fin.ext (one _ _ i.isLt (M j).isLt (e.trans b.symm))
          subst this; rw [MM] at lt'; omega
        simp only [a, b, Bool.eq_false_iff.2 no]
        exact ⟨fun _ => ⟨M j, .inr (by rw [MM]; exact Nat.lt_succ_self _), b⟩, fun _ => by simp⟩
      · simp only [a, b, decide_false, Bool.xor_false, this]
        refine ⟨fun ⟨i, h, e⟩ => ⟨i, by omega, e⟩, fun ⟨i, h, e⟩ => ⟨i, ?_, e⟩⟩
        have h1 : i.val ≠ j := fun q => a (by rw [← q]; exact e)
        have h2 : (M i).val ≠ j := fun q => b (by rw [← Fin.ext q, MM]; exact e)
        omega
  · have := B.graph.weight_xor (x := x) (y := z)
    have more : total (fun v => (if v < j ∨ M v < j then (d v (M v) : Int) else 0) + ((if v = j then (d j (M j) : Int) else 0) + if v = M j then (d j (M j) : Int) else 0)) ≤
        total fun v => if v.val < j + 1 ∨ (M v).val < j + 1 then (d v (M v) : Int) else 0 := total_le fun v => by
      have pos : (0 : Int) ≤ d v (M v) := Int.natCast_nonneg _
      by_cases a : v = j
      · subst a
        rw [if_neg (by omega), if_pos rfl, if_neg (by omega), if_pos (.inl (Nat.lt_succ_self _))]; omega
      · by_cases b : v = M j
        · subst b
          rw [if_neg (by rw [MM]; omega), if_neg a, if_pos rfl, if_pos (.inr (by rw [MM]; exact Nat.lt_succ_self _)), MM, sym]; omega
        · rw [if_neg a, if_neg b]
          split
          · rw [if_pos (by omega)]; omega
          · split <;> omega
    rw [total_add, total_add, total_at, total_at] at more
    omega
end Board

namespace Color
variable [Limits] {B : Board} [good : B.Good] {σ : State} {Q : State → Prop}
open Blossom

/-- A path back to its start takes at most so many turns. -/
def stepping (B : Board) : Nat := (B.detectors + 1) * (B.graph.length + 1)

private theorem less_one {a : Nat} (h : a ≠ 0) (l : a < size) : Op.eval .sub a 1 = a - 1 := by
  have sz : size = 4294967296 := rfl
  rw [op_sub, sz]; rw [sz] at l; omega

/-- **From the end of a shortest path to its start**: the edges on the way are added to `used`. -/
theorem back_right {sure : Bool} {i p q : Nat} (suits : Suits B) (hp : p ≤ B.detectors) (hi : i < cap) (vi : σ.var 149 = i) (ep : σ.word 3 i = p) (vq : σ.var 160 = q)
    (hq : q ≤ B.detectors) (w12 : Blossom.Ends B σ) (N : B.Near long p (σ.word 4) (σ.word 5)) (slow : B.Slow (σ.word 4)) (lt : σ.word 4 q < long)
    (cnt : σ.var 170 = B.detectors + 1) (go : σ.var 171 = if q ≠ p then 1 else 0) (pos : sure = true → ∀ e < B.graph.length, 0 < B.weight e)
    (enough : sure = true → stepping B ≤ σ.turns)
    (h : ∀ τ, But back.writes σ τ → (∃ z : Choice, (∀ e, τ.bit 16 e = (σ.bit 16 e ^^ z e)) ∧ (∀ u ≤ B.detectors, B.net.sees z u = (decide (p = u) ^^ decide (q = u))) ∧
      B.graph.weight z ≤ σ.word 4 q) → (sure = true → σ.turns ≤ τ.turns + stepping B) → Q τ) : wlp B sure back Q σ := by
  have := suits.edges; have := suits.detectors; have := bounds
  have sz : size = 4294967296 := rfl
  have pay {n m : Nat} (l : n < m) : n * (B.graph.length + 1) + (B.graph.length + 1) ≤ m * (B.graph.length + 1) := by
    have := Nat.mul_le_mul_right (B.graph.length + 1) l; rwa [Nat.succ_mul] at this
  unfold stepping at *
  refine whiles_if (fun τ => ∃ v ≤ B.detectors, τ.var 160 = v ∧ σ.word 4 v < long ∧ τ.var 171 = (if v ≠ p then 1 else 0) ∧
      (∃ z : Choice, (∀ e, τ.bit 16 e = (σ.bit 16 e ^^ z e)) ∧ (∀ u ≤ B.detectors, B.net.sees z u = (decide (v = u) ^^ decide (q = u))) ∧
        B.graph.weight z + σ.word 4 v ≤ σ.word 4 q) ∧
      (sure = true → B.nearer (σ.word 4) v + 1 ≤ τ.var 170 ∧ τ.var 170 ≤ B.detectors + 1 ∧
        σ.turns + τ.var 170 * (B.graph.length + 1) ≤ τ.turns + (B.detectors + 1) * (B.graph.length + 1)))
    ⟨q, hq, vq, lt, go, ⟨quiet, fun e => (Bool.xor_false _).symm, fun u _ => by rw [sees_none, Bool.xor_self], ?_⟩, fun _ => ?_⟩
    (fun τ same ⟨v, hv, vv, lv, g, ⟨z, uses, seen, weighs⟩, left⟩ going => ?_) fun τ same ⟨v, hv, vv, lv, g, ⟨z, uses, seen, weighs⟩, left⟩ stop => ?_
  · have : B.graph.weight quiet = 0 := by rw [Board.weight_length]; exact (tot_congr fun _ _ => rfl).trans tot_none
    fit
  · have := Board.nearer_le (f := σ.word 4) hq
    rw [cnt]; exact ⟨by fit, Nat.le_refl _, Nat.le_refl _⟩
  · have ne : v ≠ p := by
      intro e; rw [if_neg (fun h => h e)] at g; exact going g
    have e1 := (same.var 149 (by free)).trans vi
    have e3 := same.word 3 (by free)
    have e4 := same.word 4 (by free)
    refine ⟨fun s => ?_, ?_⟩
    · obtain ⟨a, b, c⟩ := left s; have := enough s; have := pay (show 0 < τ.var 170 by fit); fit
    refine step_seqs.2 (step_check_if.2 ⟨fun s => ?_, fun some => step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2
      (step_seqs.2 (edge_right suits hv ?_ rfl rfl ?_ ?_ (fun s => ?_) fun ω s2 found l2 => ?_)))))))))⟩)
    · have := left s; show τ.var 170 ≠ 0; fit
    · exact vv
    · intro e he; show τ.word 1 e = _ ∧ τ.word 2 e = _; rw [same.word 1 (by free), same.word 2 (by free)]; exact w12 e he
    · show ∀ u ≤ B.detectors, τ.word 4 u ≤ long; rw [e4]; exact N.low
    · obtain ⟨a, b, c⟩ := left s; have := enough s; have := pay (show 0 < τ.var 170 by fit); show _ ≤ τ.turns - 1; fit
    have some : τ.var 170 ≠ 0 := some
    have found : (ω.var 161 = B.graph.length ∧ ∀ e < B.graph.length, ∀ b, ¬ B.Tight (τ.word 4) e v b) ∨
      (ω.var 161 < B.graph.length ∧ B.Tight (τ.word 4) (ω.var 161) v (ω.var 162)) := found
    rw [e4] at found
    have o1 : ω.var 149 = i := (s2.var 149 (by free)).trans e1
    have o3 : ω.word 3 = σ.word 3 := (s2.word 3 (by free)).trans e3
    have o16 : ω.bit 16 = τ.bit 16 := s2.bit 16 (by free)
    have o162 (s : sure = true) : ω.var 170 = τ.var 170 - 1 := by
      refine (s2.var 170 (by free)).trans ?_
      -- the kernel must not compute with `size` here
      rw [show (Val.op .sub (.var 170) (.num 1)).val B τ.tick = τ.var 170 - 1 from
        less_one (a := (Val.var 170).val B τ.tick) some (by have := left s; show τ.var 170 < size; omega)]; rfl
    refine step_seqs.2 (step_check_if.2 ⟨fun s => yes.2 ?_, fun picked => ?_⟩)
    · show ω.var 161 < B.graph.length
      rcases found with ⟨_, all⟩ | ⟨l, _⟩
      · obtain ⟨e, he, b, t⟩ := N.back slow (pos s) hp hv ne lv
        exact absurd t (all e he b)
      · exact l
    have picked : ω.var 161 < B.graph.length := yes.1 picked
    obtain ⟨ends, nearer, weight⟩ := (found.resolve_left fun h => absurd h.1 (Nat.ne_of_lt picked)).2
    have hb := ends.le.2
    refine step_seqs.2 (step_known.2 fun _ => step_seqs.2 (step_known.2 fun _ => step_seqs.2 (step_bit.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_known.2 fun _ =>
      step_one.2 (step_set.2 ⟨ω.var 162, hb, rfl, Nat.lt_trans nearer lv, ?_, ⟨fun e => z e ^^ only (ω.var 161) e, fun e => ?_, fun u hu => ?_, ?_⟩, fun s => ?_⟩))))))))
    · show (if 0 < ω.var 162 ^^^ ω.word 3 (ω.var 149) then 1 else 0) = _
      simp only [is_other, o1, o3, ep]
    · show put ω.bit 16 (ω.var 161) (Op.eval .sub 1 (ω.bit 16 (ω.var 161)).toNat % 2 == 1) 16 e = _
      rw [op_sub, not_bit, o16]
      by_cases q : e = ω.var 161
      · subst q; simp [put, only, uses]
      · simp only [put, only, q, Ne.symm q, and_false, if_false, decide_false, Bool.xor_false]; rw [o16]; exact uses e
    · rw [sees_xor, seen u hu, sees_only picked]
      show (_ ^^ (decide (B.one (ω.var 161) = u) ^^ decide (B.two (ω.var 161) = u))) = _
      rcases ends with ⟨a, b⟩ | ⟨a, b⟩ <;> rw [a, b] <;> generalize decide (q = u) = i <;> generalize decide (B.one _ = u) = j <;>
        generalize decide (B.two _ = u) = k <;> cases i <;> cases j <;> cases k <;> rfl
    · have := B.graph.weight_xor (x := z) (y := only (ω.var 161))
      rw [Board.weight_only picked] at this
      fit
    · obtain ⟨a, b, c⟩ := left s
      have := Board.nearer_lt (B := B) (f := σ.word 4) hb nearer
      have := pay (show τ.var 170 - 1 < τ.var 170 by fit)
      have l2 : τ.turns - 1 ≤ ω.turns + B.graph.length := l2 s
      show _ ≤ ω.var 170 ∧ ω.var 170 ≤ _ ∧ _ + ω.var 170 * _ ≤ ω.turns + _
      rw [o162 s]
      have := pay (show 0 < τ.var 170 by fit)
      exact ⟨by fit, by fit, by fit⟩
  · have e : v = p := Classical.byContradiction fun n => by rw [if_pos n] at g; exact absurd (g.symm.trans stop) (by decide)
    subst e
    refine h τ same ⟨z, uses, seen, by fit⟩ fun s => ?_
    have := left s; fit

/-- The turns for the path between two partners. -/
def trip (B : Board) : Nat := shorter B + stepping B

/-- **The path between two partners.** -/
theorem path_right {sure : Bool} {i j p q c o : Nat} (suits : Suits B) (hi : i < cap) (hj : j < cap) (vi : σ.var 149 = i) (vj : σ.var 152 = j) (ep : σ.word 3 i = p)
    (eq : σ.word 3 j = q) (hp : p ≤ B.detectors) (hq : q ≤ B.detectors) (w12 : Blossom.Ends B σ) (cost : Cost B long p q c o) (few : sure = true → c < long)
    (pos : sure = true → ∀ e < B.graph.length, 0 < B.weight e) (enough : sure = true → trip B ≤ σ.turns)
    (h : ∀ τ, But (seqs path).writes σ τ → (∃ z : Choice, (∀ e, τ.bit 16 e = (σ.bit 16 e ^^ z e)) ∧
      (∀ u ≤ B.detectors, B.net.sees z u = (decide (p = u) ^^ decide (q = u))) ∧ B.graph.weight z ≤ c) → (sure = true → σ.turns ≤ τ.turns + trip B) → Q τ) :
    wlp B sure (seqs path) Q σ := by
  have := suits.detectors; have := bounds
  have sz : size = 4294967296 := rfl
  unfold trip at *
  refine wlp_part ?_
  refine step_seqs.2 (step_known.2 fun _ => step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (wlp_seqs.2 (wlp_mono (fun τ1 ⟨⟨⟨N, slow⟩, l1⟩, s1⟩ => ?_)
    (wlp_frame (Counted.renamed again (short_right (sure := sure) suits hp) _ ⟨?_, rfl, ?_⟩ fun s => ?_))))))))
  · show σ.word 3 (σ.var 149) = p; rw [vi, ep]
  · exact w12
  · have := enough s; show _ ≤ σ.turns; fit
  · have N : B.Near long p (τ1.word 4) (τ1.word 5) := N
    have slow : B.Slow (τ1.word 4) := slow
    have l1 : sure = true → σ.turns ≤ τ1.turns + shorter B := l1
    have x141 : τ1.var 149 = i := (s1.var 149 (by free)).trans vi
    have x144 : τ1.var 152 = j := (s1.var 152 (by free)).trans vj
    have w3 : τ1.word 3 = σ.word 3 := s1.word 3 (by free)
    have w16 : τ1.bit 16 = σ.bit 16 := s1.bit 16 (by free)
    have far : τ1.word 4 q ≤ c := by
      by_cases l : c < long
      · exact (show B.Far long p (τ1.word 4) from ⟨N.root, N.low, slow⟩).path hp hq (cost.way l)
      · exact Nat.le_trans (N.low q hq) (Nat.le_of_not_lt l)
    refine step_seqs.2 (step_check_if.2 ⟨fun _ => yes.2 ?_, fun _ => step_seqs.2 (step_set.2 (step_seqs.2 (step_check_if.2 ⟨fun _ => yes.2 ?_, fun _ => ?_⟩)))⟩)
    · show τ1.var 152 < cap; rw [x144]; exact hj
    · show τ1.word 3 (τ1.var 152) < B.detectors + 1
      rw [x144, w3, eq]; fit
    refine step_seqs.2 (step_check_if.2 ⟨fun s => yes.2 ?_, fun lt => ?_⟩)
    · show τ1.word 4 (τ1.word 3 (τ1.var 152)) < long
      rw [x144, w3, eq]; exact Nat.lt_of_le_of_lt far (few s)
    refine step_seqs.2 (step_set.2 (step_seqs.2 (step_known.2 fun _ => step_seqs.2 (step_set.2 (step_one.2
      (back_right (i := i) (p := p) (q := q) suits hp hi x141 ?_ ?_ hq ?_ N slow ?_ rfl ?_ pos (fun s => ?_) fun τ2 s2 ⟨z, uses, seen, weighs⟩ l2 same => ?_))))))
    · show τ1.word 3 i = p; rw [w3, ep]
    · show τ1.word 3 (τ1.var 152) = q; rw [x144, w3, eq]
    · intro e he; show τ1.word 1 e = _ ∧ τ1.word 2 e = _; rw [s1.word 1 (by free), s1.word 2 (by free)]; exact w12 e he
    · have lt : τ1.word 4 (τ1.word 3 (τ1.var 152)) < long := yes.1 lt
      rwa [x144, w3, eq] at lt
    · show (if 0 < τ1.word 3 (τ1.var 152) ^^^ τ1.word 3 (τ1.var 149) then 1 else 0) = _
      simp only [is_other, x144, x141, w3, eq, ep]
    · have := l1 s; have := enough s; show _ ≤ τ1.turns; fit
    · refine h τ2 same ⟨z, fun e => ?_, seen, Nat.le_trans weighs far⟩ fun s => ?_
      · rw [uses e]; show (τ1.bit 16 e ^^ _) = _; rw [w16]
      · have := l1 s; have := l2 s; have l2 : τ1.turns ≤ τ2.turns + stepping B := this; fit

/-- **The edges of all paths between partners.** -/
theorem walks_right {sure : Bool} {k : Nat} {M : Map k} {node : Nat → Nat} (suits : Suits B) (hk : k ≤ cap) (MM : ∀ v, M (M v) = v) (moved : ∀ v, M v ≠ v)
    (w11 : ∀ v : Fin k, σ.word 11 v = M v) (w3 : ∀ i < k, σ.word 3 i = node i) (low : ∀ i < k, node i ≤ B.detectors) (one : ∀ i j, i < k → j < k → node i = node j → i = j)
    (w12 : Blossom.Ends B σ) (cost : ∀ u v, u < v → v < k → Cost B long (node u) (node v) (σ.word 6 (cap * u + v)) (σ.word 7 (cap * u + v)))
    (zero : σ.var 149 = 0) (to : σ.var 150 = k) (has : σ.var 151 = cap) (none : ∀ e < B.graph.length, σ.bit 16 e = false)
    (few : sure = true → ∀ v, prices k (σ.word 6) v (M v) < long) (pos : sure = true → ∀ e < B.graph.length, 0 < B.weight e)
    (enough : sure = true → k * (trip B + 1) ≤ σ.turns)
    (h : ∀ τ, But walks.writes σ τ → (∀ v ≤ B.detectors, B.net.sees (τ.bit 16) v = true ↔ ∃ i : Fin k, node i = v) →
      (2 * B.graph.weight (τ.bit 16) : Int) ≤ total (fun v => (prices k (σ.word 6) v (M v) : Int)) → (sure = true → σ.turns ≤ τ.turns + k * (trip B + 1)) → Q τ) :
    wlp B sure walks Q σ := by
  refine fors_if (fun j τ => (∀ v ≤ B.detectors, B.net.sees (τ.bit 16) v = true ↔ ∃ i : Fin k, (i.val < j ∨ (M i).val < j) ∧ node i = v) ∧
      (2 * B.graph.weight (τ.bit 16) : Int) ≤ total fun v => if v.val < j ∨ (M v).val < j then (prices k (σ.word 6) v (M v) : Int) else 0) (trip B) zero to has hk (by free)
    enough ⟨fun v hv => ?_, ?_⟩ (fun j τ hj same eq ⟨odd, le⟩ more => ?_)
    fun τ same ⟨odd, le⟩ left => h τ same (fun v hv => (odd v hv).trans ⟨fun ⟨i, _, e⟩ => ⟨i, e⟩, fun ⟨i, e⟩ => ⟨i, .inl i.isLt, e⟩⟩)
      (Int.le_trans le (Int.le_of_eq (total_congr fun v => if_pos (.inl v.isLt)))) left
  · have : B.net.sees (σ.bit 16) v = false := (par_congr fun e he => by rw [none e he, Bool.false_and]).trans par_false
    rw [this]; simp
  · have : B.graph.weight (σ.bit 16) = 0 := by
      rw [Board.weight_length]; exact (tot_congr fun e he => by rw [none e he]; rfl).trans tot_none
    rw [this]
    refine total_nonneg fun v => ?_
    split
    · exact Int.natCast_nonneg _
    · exact Int.le_refl _
  have e3 := same.word 3 (by free)
  obtain ⟨j, rfl⟩ : ∃ i : Fin k, i.val = j := ⟨⟨j, hj⟩, rfl⟩
  have e11 : τ.word 11 j = M j := by rw [same.word 11 (by free)]; exact w11 j
  have hM := (M j).isLt
  have ends : Blossom.Ends B τ := fun e he => by rw [same.word 1 (by free), same.word 2 (by free)]; exact w12 e he
  refine step_seqs.2 (step_check_if.2 ⟨fun _ => yes.2 ?_, fun _ => step_seqs.2 (step_set.2 (step_one.2 (step_ite.2 ⟨fun lt => ?_, fun ge => step_skip.2 ?_⟩)))⟩)
  · show τ.var 149 < cap; rw [eq]; fit
  · have lt : j.val < (M j).val := by
      have := yes.1 (show (if τ.var 149 < τ.word 11 (τ.var 149) then 1 else 0 : Nat) ≠ 0 from lt); rwa [eq, e11] at this
    have price : prices k (σ.word 6) j (M j) = σ.word 6 (cap * j + M j) := if_pos lt
    refine path_right (i := j) (j := M j) (p := node j) (q := node (M j)) suits (by fit) (by fit) eq ?_ ?_ ?_ (low _ hj) (low _ hM) ends (cost j (M j) lt hM)
      (fun s => by rw [← price]; exact few s j) pos more fun υ _ ⟨z, uses, seen, weighs⟩ left => ⟨?_, left⟩
    · show τ.word 11 (τ.var 149) = _; rw [eq, e11]
    · show τ.word 3 j = _; rw [e3, w3 _ hj]
    · show τ.word 3 (M j) = _; rw [e3, w3 _ hM]
    · have : υ.bit 16 = fun e => τ.bit 16 e ^^ z e := funext uses
      show (∀ v, v ≤ B.detectors → (B.net.sees (υ.bit 16) v = true ↔ _)) ∧ 2 * (B.graph.weight (υ.bit 16) : Int) ≤ _
      rw [this]
      exact Board.join_with MM one prices_sym lt seen (by rw [price]; exact weighs) odd le
  · -- the partner has been earlier
    have ge : ¬ j.val < (M j).val := by
      have := no.1 (show (if τ.var 149 < τ.word 11 (τ.var 149) then 1 else 0 : Nat) = 0 from ge); rwa [eq, e11] at this
    have ne : (M j).val ≠ j.val := fun e => moved j (Fin.ext e)
    have same (v : Fin k) : (v.val < j.val + 1 ∨ (M v).val < j.val + 1) = (v.val < j.val ∨ (M v).val < j.val) := propext (by
      by_cases a : v = j
      · subst a; fit
      · have a' : v.val ≠ j.val := fun e => a (Fin.ext e)
        by_cases b : M v = j
        · have : M j = v := by rw [← b, MM]
          rw [this] at ge ne; fit
        · have b' : (M v).val ≠ j.val := fun e => b (Fin.ext e)
          omega)
    exact ⟨⟨fun v hv => by simp only [same]; exact odd v hv, by simp only [same]; exact le⟩, fun _ => by show τ.turns ≤ τ.turns + _; fit⟩

end Color
end DecoderProof.IR.Named
