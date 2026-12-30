import LogicalQ.BridgeFound
/-!
# The checks in another order

A program numbers the checks of a round in the order of its code, and `LerProof.memory` level by level.  Place `i` of a round there is the check `order[i]` here.  The numbers of the
decoder are turned in the same way for each round (`turn`), and so are the ends of the edges (`turnedEdges`).  `Stored.law_ordered` is `Stored.law` for a program with its own order, and
`lightest_turned` says that a decoder that answers with a lightest set for the turned graph is one for the other graph, too.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise (Asked Values Terms Laps ReadsAs Matches Sign xorBits xorBits_one)
open DecoderProof (Graph Edge Choice)
open LerProof (parities)
variable {n : ℕ}

/-! ## Numbers in another order -/

/-- `order` has each number below `K` once. -/
structure Turned (order : List ℕ) (K : ℕ) : Prop where
  pos : 0 < K
  length : order.length = K
  turns : ∀ i < K, order.getD i 0 < K ∧ order.idxOf i < K ∧ order.idxOf (order.getD i 0) = i ∧ order.getD (order.idxOf i) 0 = i
instance (order : List ℕ) (K : ℕ) : Decidable (Turned order K) :=
  decidable_of_iff (0 < K ∧ order.length = K ∧ ∀ i < K, order.getD i 0 < K ∧ order.idxOf i < K ∧ order.idxOf (order.getD i 0) = i ∧ order.getD (order.idxOf i) 0 = i)
    ⟨fun ⟨a, b, c⟩ => ⟨a, b, c⟩, fun ⟨a, b, c⟩ => ⟨a, b, c⟩⟩

/-- Number `j` of the other circuit is number `turn j` here: the round is the same, and the check another one. -/
def turn (order : List ℕ) (K j : ℕ) : ℕ := j / K * K + order.getD (j % K) 0
def unturn (order : List ℕ) (K j : ℕ) : ℕ := j / K * K + order.idxOf (j % K)
/-- The same for a set of numbers below `N`, as the bits of a number -/
def turnBits (order : List ℕ) (K N x : ℕ) : ℕ := xorBits (fun j => 2 ^ turn order K j) N x

section
variable {order : List ℕ} {K : ℕ} (h : Turned order K)
include h

theorem split_num {a i : ℕ} (hi : i < K) : (a * K + i) / K = a ∧ (a * K + i) % K = i := by
  have := h.pos
  refine ⟨?_, ?_⟩
  · rw [Nat.add_comm, Nat.add_mul_div_right _ _ this, Nat.div_eq_of_lt hi, Nat.zero_add]
  · rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hi]
theorem turn_parts (j : ℕ) : turn order K j / K = j / K ∧ turn order K j % K = order.getD (j % K) 0 := split_num h (h.turns _ (Nat.mod_lt _ h.pos)).1
theorem unturn_parts (j : ℕ) : unturn order K j / K = j / K ∧ unturn order K j % K = order.idxOf (j % K) := split_num h (h.turns _ (Nat.mod_lt _ h.pos)).2.1
theorem turn_unturn (j : ℕ) : turn order K (unturn order K j) = j := by
  obtain ⟨a, b⟩ := unturn_parts h j
  rw [turn, a, b, (h.turns _ (Nat.mod_lt _ h.pos)).2.2.2, Nat.mul_comm, Nat.div_add_mod]
theorem unturn_turn (j : ℕ) : unturn order K (turn order K j) = j := by
  obtain ⟨a, b⟩ := turn_parts h j
  rw [unturn, a, b, (h.turns _ (Nat.mod_lt _ h.pos)).2.2.1, Nat.mul_comm, Nat.div_add_mod]

theorem testBit_turned (N x i : ℕ) : (turnBits order K N x).testBit i = (decide (unturn order K i < N) && x.testBit (unturn order K i)) := by
  have all : ∀ l : List ℕ, l.Nodup → (l.foldr (fun j w => if x.testBit j then 2 ^ turn order K j ^^^ w else w) 0).testBit i = (decide (unturn order K i ∈ l) && x.testBit (unturn order K i)) := by
    intro l
    induction l with
    | nil => intro _; simp
    | cons j l ih =>
      intro nodup
      rw [List.nodup_cons] at nodup
      rw [List.foldr_cons]
      by_cases e : unturn order K i = j
      · have none : decide (unturn order K i ∈ l) = false := by rw [e]; exact decide_eq_false nodup.1
        have i' : turn order K j = i := by rw [← e, turn_unturn h]
        rw [e] at none ih
        rw [e]
        cases hx : x.testBit j with
        | false => simp [ih nodup.2, hx]
        | true => simp [ih nodup.2, i', nodup.1]
      · have ne : turn order K j ≠ i := fun e' => e (by rw [← e', unturn_turn h])
        have : (if x.testBit j then 2 ^ turn order K j ^^^ (l.foldr (fun j w => if x.testBit j then 2 ^ turn order K j ^^^ w else w) 0) else (l.foldr (fun j w => if x.testBit j then 2 ^ turn order K j ^^^ w else w) 0)).testBit i =
            (l.foldr (fun j w => if x.testBit j then 2 ^ turn order K j ^^^ w else w) 0).testBit i := by
          split
          · rw [Nat.testBit_xor, Nat.testBit_two_pow_of_ne ne, Bool.false_xor]
          · rfl
        rw [this, ih nodup.2]; simp [e]
  rw [turnBits, xorBits, all _ List.nodup_range]; simp only [List.mem_range]

theorem turned_xor (N x y : ℕ) : turnBits order K N (x ^^^ y) = turnBits order K N x ^^^ turnBits order K N y := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [Nat.testBit_xor, testBit_turned h, testBit_turned h, testBit_turned h, Nat.testBit_xor]
  cases decide (unturn order K i < N) <;> simp
theorem turned_zero (N : ℕ) : turnBits order K N 0 = 0 := Nat.eq_of_testBit_eq fun i => by rw [testBit_turned h]; simp
omit h in
theorem turned_one {N i : ℕ} (hi : i < N) : turnBits order K N (2 ^ i) = 2 ^ turn order K i := xorBits_one _ hi
theorem turned_inj {N x y : ℕ} (hx : x < 2 ^ N) (hy : y < 2 ^ N) (e : turnBits order K N x = turnBits order K N y) : x = y := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  by_cases hi : i < N
  · have := congrArg (·.testBit (turn order K i)) e
    simpa only [testBit_turned h, unturn_turn h, hi, decide_true, Bool.true_and] using this
  · have le : 2 ^ N ≤ 2 ^ i := Nat.pow_le_pow_right (by omega) (by omega)
    rw [Nat.testBit_lt_two_pow (hx.trans_le le), Nat.testBit_lt_two_pow (hy.trans_le le)]

/-- The changes of two circuits, if one has the results of the other in this order -/
theorem parities_turned (m : ℕ → Bool) {b b' : List (List ℕ)} (same : ∀ j, b'[j]? = b[turn order K j]?) : parities m b = turnBits order K b'.length (parities m b') := by
  refine Nat.eq_of_testBit_eq fun i => ?_
  rw [testBit_turned h, LerProof.Memory.testBit_parities, LerProof.Memory.testBit_parities, same, turn_unturn h]
  by_cases hi : unturn order K i < b'.length
  · rw [decide_eq_true hi, Bool.true_and]
  · have := same (unturn order K i)
    rw [List.getElem?_eq_none (by omega), turn_unturn h] at this
    rw [decide_eq_false hi, ← this]; rfl

/-! ## The graph -/

/-- The graph with the numbers of the program -/
def _root_.LogicalQ.turnedEdges (order : List ℕ) (K : ℕ) (G : Graph) : Graph := G.map fun e => { e with D := e.D.map (turn order K) }

theorem flips_turned {N : ℕ} : ∀ {l : List ℕ}, (∀ i ∈ l, i < N) → DecoderProof.flips (l.map (turn order K)) = turnBits order K N (DecoderProof.flips l)
  | [], _ => (turned_zero h N).symm
  | i :: l, small => by
    rw [List.map_cons, DecoderProof.flips, DecoderProof.flips, turned_xor h, turned_one (small i List.mem_cons_self), flips_turned fun j hj => small j (List.mem_cons_of_mem _ hj)]
theorem syndrome_turned {N : ℕ} : ∀ {G : Graph}, (∀ e ∈ G, ∀ i ∈ e.D, i < N) → ∀ x, (turnedEdges order K G).syndrome x = turnBits order K N (G.syndrome x)
  | [], _, _ => (turned_zero h N).symm
  | e :: G, small, x => by
    have ih := syndrome_turned fun e' he => small e' (List.mem_cons_of_mem _ he)
    rw [turnedEdges] at ih ⊢
    rw [List.map_cons, Graph.syndrome, Graph.syndrome, turned_xor h, ih]
    congr 1
    split
    · exact flips_turned h (small e List.mem_cons_self)
    · exact (turned_zero h N).symm
omit h in
theorem observables_turned : ∀ (G : Graph) (x : Choice), (turnedEdges order K G).observables x = G.observables x
  | [], _ => rfl
  | e :: G, x => by
    have ih := observables_turned G
    rw [turnedEdges] at ih ⊢
    rw [List.map_cons, Graph.observables, Graph.observables, ih]; rfl
omit h in
theorem weight_turned : ∀ (G : Graph) (x : Choice), (turnedEdges order K G).weight x = G.weight x
  | [], _ => rfl
  | e :: G, x => by
    have ih := weight_turned G
    rw [turnedEdges] at ih ⊢
    rw [List.map_cons, Graph.weight, Graph.weight, ih]
omit h in
theorem syndrome_less {N : ℕ} : ∀ {G : Graph}, (∀ e ∈ G, ∀ i ∈ e.D, i < N) → ∀ x, G.syndrome x < 2 ^ N
  | [], _, _ => Nat.two_pow_pos _
  | e :: G, small, x => by
    rw [Graph.syndrome]
    refine Nat.xor_lt_two_pow ?_ (syndrome_less (fun e' he => small e' (List.mem_cons_of_mem _ he)) _)
    split
    · have : ∀ l : List ℕ, (∀ i ∈ l, i < N) → DecoderProof.flips l < 2 ^ N := by
        intro l
        induction l with
        | nil => exact fun _ => Nat.two_pow_pos _
        | cons i l ih => exact fun s => Nat.xor_lt_two_pow (Nat.pow_lt_pow_right (by omega) (s i List.mem_cons_self)) (ih fun j hj => s j (List.mem_cons_of_mem _ hj))
      exact this _ (small e List.mem_cons_self)
    · exact Nat.two_pow_pos _

/-- **A decoder for the turned graph is one for the other graph**, if it gets its numbers turned. -/
theorem lightest_turned {N : ℕ} {G : Graph} (small : ∀ e ∈ G, ∀ i ∈ e.D, i < N) {D : ℕ → Option ℕ} (hD : LerProof.Memory.Lightest (turnedEdges order K G) D) :
    LerProof.Memory.Lightest G fun s => D (turnBits order K N s) := fun s ⟨x, hx⟩ => by
  obtain ⟨y, ⟨sy, least⟩, e⟩ := hD (turnBits order K N s) ⟨x, by rw [syndrome_turned h small, hx]⟩
  rw [syndrome_turned h small] at sy
  refine ⟨y, ⟨turned_inj h (syndrome_less small y) (hx ▸ syndrome_less small x) sy, fun z hz => ?_⟩, ?_⟩
  · have := least z (by rw [syndrome_turned h small, hz])
    rwa [weight_turned, weight_turned] at this
  · show D _ = _
    rw [e, observables_turned]
end

/-! ## What the decoder gets -/

namespace Noise.ReadsAs
/-- These numbers in the order of the other circuit -/
def ordered (w : ReadsAs) (order : List ℕ) : ReadsAs := { w with cs := order.map (w.cs.getD · 0), ds := order.map (w.ds.getD · []) }

/-- Bit `i` of layer `t`, for `k + 1` rounds -/
def cell (w : ReadsAs) (s k t i : ℕ) : List ℕ :=
  if t = 0 then [s + w.cs.getD i 0] else if t ≤ k then [s + (t - 1) * w.b + w.cs.getD i 0, s + t * w.b + w.cs.getD i 0] else (s + k * w.b + w.cs.getD i 0) :: (w.ds.getD i []).map (s + k * w.b + ·)

theorem map_getD {α β : Type} (d : α) (f : α → β) (l : List α) : l.map f = (List.range l.length).map fun i => f (l.getD i d) := by
  refine List.ext_getElem? fun i => ?_
  rw [List.getElem?_map, List.getElem?_map]
  by_cases hi : i < l.length
  · rw [List.getElem?_eq_getElem hi, List.getElem?_range hi]; simp only [Option.map_some, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi, Option.getD_some]
  · rw [List.getElem?_eq_none (by omega), List.getElem?_eq_none (by rw [List.length_range]; omega)]; rfl
theorem zip_getD {α β γ : Type} (d : α) (e : β) (f : α × β → γ) (l : List α) (m : List β) (len : m.length = l.length) : (l.zip m).map f = (List.range l.length).map fun i => f (l.getD i d, m.getD i e) := by
  rw [map_getD (d, e), List.length_zip, len, Nat.min_self]
  refine List.map_congr_left fun i hi => ?_
  have hi := List.mem_range.1 hi
  simp only [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi, List.getElem?_eq_getElem (len ▸ hi : i < m.length), List.getElem?_eq_getElem (by rw [List.length_zip, len, Nat.min_self]; exact hi : i < (l.zip m).length),
    List.getElem_zip, Option.getD_some]

theorem bits_cells {w : ReadsAs} {K : ℕ} (cs : w.cs.length = K) (ds : w.ds.length = K) (s k : ℕ) : w.bits s k = (List.range (k + 2)).flatMap fun t => (List.range K).map (w.cell s k t) := by
  rw [bits, map_getD 0, zip_getD 0 [] _ _ _ (ds.trans cs.symm), cs, show k + 2 = (k + 1) + 1 from rfl, List.range_succ_eq_map, List.flatMap_cons, List.flatMap_map, List.range_succ, List.flatMap_append,
    List.flatMap_cons, List.flatMap_nil, List.append_nil]
  congr 1
  congr 1
  · refine List.flatMap_congr fun t ht => ?_
    have ht := List.mem_range.1 ht
    rw [map_getD 0, cs]
    refine List.map_congr_left fun i _ => ?_
    rw [cell, if_neg (by omega), if_pos (by omega)]; rfl
  · refine List.map_congr_left fun i _ => ?_
    rw [cell, if_neg (by omega), if_neg (by omega)]

theorem cells_at {α : Type} (f : ℕ → ℕ → α) {K : ℕ} (pos : 0 < K) (j : ℕ) : ∀ M, ((List.range M).flatMap fun t => (List.range K).map (f t))[j]? = if j / K < M then some (f (j / K) (j % K)) else none
  | 0 => by simp
  | M + 1 => by
    have len : ∀ M, ((List.range M).flatMap fun t => (List.range K).map (f t)).length = M * K := fun M => by simp [List.length_flatMap]
    rw [List.range_succ, List.flatMap_append, List.flatMap_cons, List.flatMap_nil, List.append_nil]
    by_cases hj : j / K < M
    · have : j < M * K := (Nat.div_lt_iff_lt_mul pos).1 hj
      rw [List.getElem?_append_left (by rw [len]; exact this), cells_at f pos j M, if_pos hj, if_pos (by omega)]
    · have ge : M * K ≤ j := by by_contra lt; exact hj ((Nat.div_lt_iff_lt_mul pos).2 (by omega))
      rw [List.getElem?_append_right (by rw [len]; exact ge), len, List.getElem?_map]
      by_cases hj' : j / K < M + 1
      · have e : j / K = M := by omega
        have := Nat.div_add_mod j K
        rw [e, Nat.mul_comm] at this
        have r : j - M * K = j % K := by omega
        rw [if_pos hj', r, List.getElem?_range (Nat.mod_lt _ pos), e]; rfl
      · have : (M + 1) * K ≤ j := by by_contra lt; exact hj' ((Nat.div_lt_iff_lt_mul pos).2 (by omega))
        rw [Nat.succ_mul] at this
        rw [if_neg hj', List.getElem?_eq_none (by rw [List.length_range]; omega)]; rfl

/-- **The bits in the other order** -/
theorem bits_ordered {w : ReadsAs} {K : ℕ} {order : List ℕ} (h : Turned order K) (cs : w.cs.length = K) (ds : w.ds.length = K) (s k j : ℕ) :
    ((w.ordered order).bits s k)[j]? = (w.bits s k)[turn order K j]? := by
  obtain ⟨a, b⟩ := turn_parts h j
  rw [bits_cells (K := K) (by simp [ordered, h.length]) (by simp [ordered, h.length]), bits_cells cs ds, cells_at _ h.pos, cells_at _ h.pos, a, b]
  have hi : j % K < order.length := h.length.symm ▸ Nat.mod_lt _ h.pos
  have get {α : Type} (d : α) (f : ℕ → α) : (order.map f).getD (j % K) d = f (order.getD (j % K) 0) := by
    rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem hi]; rfl
  split
  · simp only [cell, ordered, get]
  · rfl
theorem ordered_length {w : ReadsAs} {K : ℕ} {order : List ℕ} (h : Turned order K) (s k : ℕ) : ((w.ordered order).bits s k).length = (k + 2) * K := by
  rw [bits_cells (K := K) (by simp [ordered, h.length]) (by simp [ordered, h.length])]; simp [List.length_flatMap]
end Noise.ReadsAs

namespace Stored
variable {S : Stored n} {w : Local} {k : ℕ}

/-- **The bridge for a program with its own order of the checks.**  As `Stored.law`: `φ` gets the numbers of the program. -/
theorem law_ordered (h : S.Fits w) (g : S.Gets w) (r : S.Runs w) (c : S.Calm w) {names : Terms} {d m α β : ℕ} {qubits results order : List ℕ} (turns : Turned order (S.more + 1))
    (same : Matches S.laps names d ((w.reading S.first S.more).ordered order) qubits results) (ok : S.laps.can names 15 m α β = true) (range : 0 < 15 ∧ 0 < β ∧ m * α ≤ β * 15) (pos : 0 < α)
    (noise : S.noise.IsNoiseOf S.data S.resting (Noise.unroll (S.laps.circuit k))) (φ : ℕ → ℕ → Bool) {G : ℝ → ℝ} (hG : Continuous G) {s : Sign}
    (every : ∀ a b : ℕ, 0 < b → (a : ℝ) / b ≤ α / β →
      s.Holds (((LerProof.memory d (k + 1) a b).expect fun x y => if φ (turnBits order (S.more + 1) ((k + 2) * (S.more + 1)) x) y then 1 else 0 : ℚ) : ℝ) (G (a / b)))
    {V : Values} (hV : S.data.Fits V) {t : ℝ} (hn : names.Right (S.noise.values V) t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) :
    S.noise.Ends S.resting n [([], false)] (S.laps.given k) (Noise.unroll (S.laps.circuit k)) V [] ((S.told_ w k).tells φ) s (G t) := by
  obtain ⟨T, table⟩ := table_eq h g r c k
  refine Asked.bridge noise (Laps.steps_right r.right) table (quiet_eq h g r c k) (ok := Laps.can_right ok) range pos hG (fun a b hb le => ?_) hV hn h0 h1
  have zero : w.a.size = 0 := c.sizes.1.symm.trans same.sizes.1
  let R := w.reading S.first S.more
  have cs : R.cs.length = S.more + 1 := by simp [R, Local.reading]
  have ds : R.ds.length = S.more + 1 := by simp [R, Local.reading, g.last]
  have law (f : ℕ → ℕ → ℚ) := same.expect (A := { S.told_ w k with bits := (R.ordered order).bits 1 k }) ok (s := 1) (k := k) rfl (by
    show [(w.row.map (w.at_ k + ·)).map (1 + ·)] = _; rw [value_eq (S := S), zero]; rfl) a b f
  have other (f : ℕ → ℕ → ℚ) : (Asked.circuit (S.told_ w k) names 15 (Noise.unroll (S.laps.circuit k)) (S.laps.does k) 1 a (b * 15)).expect f =
      (Asked.circuit { S.told_ w k with bits := (R.ordered order).bits 1 k } names 15 (Noise.unroll (S.laps.circuit k)) (S.laps.does k) 1 a (b * 15)).expect fun x y =>
        f (turnBits order (S.more + 1) ((k + 2) * (S.more + 1)) x) y := by
    show LerProof.outcome _ _ _ _ = LerProof.outcome _ _ _ _
    congr 1; funext q
    show f (parities q.m (R.bits (1 + w.a.size) k)) _ = f (turnBits _ _ _ (parities q.m ((R.ordered order).bits 1 k))) _
    rw [zero, parities_turned turns q.m (b' := (R.ordered order).bits 1 k) (ReadsAs.bits_ordered turns cs ds 1 k), ReadsAs.ordered_length turns]; rfl
  show s.Holds (((Asked.circuit (S.told_ w k) names 15 (Noise.unroll (S.laps.circuit k)) (S.laps.does k) 1 a (b * 15)).expect _ : ℚ) : ℝ) _
  rw [other, law]
  exact every a b hb le
end Stored
end LogicalQ
