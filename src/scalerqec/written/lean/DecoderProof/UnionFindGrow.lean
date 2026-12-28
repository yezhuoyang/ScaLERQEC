import DecoderProof.CheckerSound
import DecoderProof.UnionFindLoops
/-!
# The clusters of union-find grow until none is odd

`join_right` is one edge that joins two clusters, `fill_right` is the loop that fills all edges by the same length, and `grow_right` is the
whole part `while left > 0`.  Each of its turns joins two clusters or more, so it takes at most as many turns as there are detectors.
Before each turn the arrays say what `Net.Grown` is about (`Holds`).
-/
namespace DecoderProof.IR.Named.UnionFind
open Net
variable {B : Board} [good : B.Good] {σ : State} {Q : State → Prop}
set_option linter.unusedSectionVars false

/-- What the arrays say about the clusters `c`, which of them are odd, and the forest `F`. -/
structure Holds (B : Board) [B.Good] (σ : State) (c odd : Nat → Nat) (F : Choice) : Prop where
  left : σ.var 1 = tot (B.detectors + 1) odd
  cluster : ∀ v ≤ B.detectors, σ.word 3 v = c v
  odd : ∀ v ≤ B.detectors, σ.word 4 v = odd v
  degree : ∀ v ≤ B.detectors, σ.word 7 v = B.net.degree F v
  link : ∀ v ≤ B.detectors, σ.word 8 v = B.net.link F v

variable {O : Nat → Nat → Bool} {E F : Choice} {c odd g : Nat → Nat}

/-- Two terms of a sum change. -/
theorem tot_two {n i j : Nat} (hi : i < n) (hj : j < n) (ne : i ≠ j) {f g : Nat → Nat} (h : ∀ k, k ≠ i → k ≠ j → g k = f k) :
    tot n g + (f i + f j) = tot n f + (g i + g j) := by
  have a := tot_one (m := n) hi (f := f) (g := fun k => if k = i then g i else f k) fun k hk => if_neg hk
  have b := tot_one (m := n) hj (f := fun k => if k = i then g i else f k) (g := g) fun k hk => by
    show g k = if k = i then g i else f k
    split
    · rw [‹k = i›]
    · exact h k ‹_› hk
  simp only [if_true, if_neg ne.symm] at a b
  omega

theorem join_right (fits : Fits B) (grown : B.net.Grown B.weight O E c odd g F) (holds : Holds B σ c odd F) {e rest : Nat} (he : e < B.graph.length)
    (full : g e = 2 * B.weight e) (between : c (B.one e) ≠ c (B.two e)) (v17 : σ.var 17 = e) (v18 : σ.var 18 = B.one e) (v19 : σ.var 19 = B.two e)
    (v20 : σ.var 20 = c (B.one e)) (v21 : σ.var 21 = c (B.two e)) (enough : rest + B.detectors ≤ σ.turns)
    (h : ∀ τ, But join.writes σ τ → ∀ c' odd' F', B.net.Grown B.weight O E c' odd' g F' → B.net.roots c' < B.net.roots c → Holds B τ c' odd' F' →
      rest ≤ τ.turns → Q τ) : wlp B true join Q σ := by
  suffices wlp B true join (fun τ => ∃ c' odd' F', B.net.Grown B.weight O E c' odd' g F' ∧ B.net.roots c' < B.net.roots c ∧ Holds B τ c' odd' F' ∧
      rest ≤ τ.turns) σ from
    wlp_mono (fun τ ⟨⟨c', odd', F', a, b, d, e⟩, same⟩ => h τ same c' odd' F' a b d e) (wlp_frame this)
  have i₁ : B.one e ≤ B.detectors := good.one_le e
  have i₂ : B.two e ≤ B.detectors := good.two_le e
  -- the cluster `i` is not that of the boundary
  obtain ⟨i, j, hi, ends, pick⟩ : ∃ i j, i ≠ B.detectors ∧ ((c (B.one e) = i ∧ c (B.two e) = j) ∨ (c (B.one e) = j ∧ c (B.two e) = i)) ∧
      (if c (B.one e) = B.detectors then i = c (B.two e) ∧ j = B.detectors else i = c (B.one e) ∧ j = c (B.two e)) := by
    by_cases p : c (B.one e) = B.detectors
    · exact ⟨c (B.two e), c (B.one e), fun q => between (p.trans q.symm), .inr ⟨rfl, rfl⟩, by rw [if_pos p]; exact ⟨rfl, p⟩⟩
    · exact ⟨c (B.one e), c (B.two e), p, .inl ⟨rfl, rfl⟩, by rw [if_neg p]; exact ⟨rfl, rfl⟩⟩
  have ne : i ≠ j := by rcases ends with t | t <;> rw [← t.1, ← t.2]; exact between; exact between.symm
  have rooted (v : Nat) (hv : v ≤ B.detectors) : c v ≤ B.detectors ∧ c (c v) = c v := grown.root v hv
  obtain ⟨hin, ri⟩ : i ≤ B.detectors ∧ c i = i := by
    rcases ends with t | t
    · rw [← t.1]; exact rooted _ i₁
    · rw [← t.2]; exact rooted _ i₂
  obtain ⟨hjn, rj⟩ : j ≤ B.detectors ∧ c j = j := by
    rcases ends with t | t
    · rw [← t.2]; exact rooted _ i₂
    · rw [← t.1]; exact rooted _ i₁
  have new : F e = false := by
    cases t : F e with
    | false => rfl
    | true => exact absurd (grown.inside e he t).1 between
  have next := grown.join he full ends ne hi
  have fewer : B.net.roots (fun v => if c v = i then j else c v) + 1 = B.net.roots c :=
    Grown.roots_join (N := B.net) (show i < B.detectors by omega) ri rj ne
  have odd_i := grown.odd_le (k := i) hin
  have odd_j := grown.odd_le (k := j) hjn
  have d₁ := degree_add (N := B.net) (v := B.one e) he new
  have d₂ := degree_add (N := B.net) (v := B.two e) he new
  have big := fits.edges
  have := fits.detectors
  unfold join
  refine wlp_seq.2 (wlp_mono (Q := fun τ => But [.var 20, .var 21] σ τ ∧ τ.var 20 = i ∧ τ.var 21 = j) (fun τ ⟨same, v20, v21⟩ => ?_) ?_)
  · refine wlp_seq.2 (wlp_set.2 (wlp_seq.2 (relabel_right fits (c := c) (i := i) (j := j) (rest := rest) rfl v20 v21 ?_ ?_ ?_ fun υ same' w3 more => ?_)))
    · rw [show c B.detectors = B.detectors from grown.rim]; exact hi.symm
    · intro v hv; show τ.word 3 v = _; rw [same.word 3 (by decide)]; exact holds.cluster v hv
    · show _ ≤ τ.turns; rw [same.turns (by decide)]; exact enough
    · have u17 : υ.var 17 = e := (same'.var 17 (by decide)).trans ((same.var 17 (by decide)).trans v17)
      have u18 : υ.var 18 = B.one e := (same'.var 18 (by decide)).trans ((same.var 18 (by decide)).trans v18)
      have u19 : υ.var 19 = B.two e := (same'.var 19 (by decide)).trans ((same.var 19 (by decide)).trans v19)
      have u20 : υ.var 20 = i := (same'.var 20 (by decide)).trans v20
      have u21 : υ.var 21 = j := (same'.var 21 (by decide)).trans v21
      have u1 : υ.var 1 = tot (B.detectors + 1) odd := (same'.var 1 (by decide)).trans ((same.var 1 (by decide)).trans holds.left)
      have w4 : ∀ v ≤ B.detectors, υ.word 4 v = odd v := fun v hv => by
        rw [same'.word 4 (by decide)]; show τ.word 4 v = _; rw [same.word 4 (by decide)]; exact holds.odd v hv
      have w7 : ∀ v ≤ B.detectors, υ.word 7 v = B.net.degree F v := fun v hv => by
        rw [same'.word 7 (by decide)]; show τ.word 7 v = _; rw [same.word 7 (by decide)]; exact holds.degree v hv
      have w8 : ∀ v ≤ B.detectors, υ.word 8 v = B.net.link F v := fun v hv => by
        rw [same'.word 8 (by decide)]; show τ.word 8 v = _; rw [same.word 8 (by decide)]; exact holds.link v hv
      unfold parity linked; dsimp only [id]
      straight
      simp only [u17, u18, u19, u20, u21, u1, w4 _ hin, w4 _ hjn, w7 _ i₁, w7 _ i₂, w8 _ i₁, w8 _ i₂]
      have sum : (odd i + odd j) % size = odd i + odd j := mod_small (by omega)
      have both : ((odd i + odd j) &&& 1 &&& if j < B.detectors then 1 else 0) = if j < B.detectors then (odd i + odd j) % 2 else 0 := by
        split
        · rw [Nat.and_assoc, Nat.and_self, Nat.and_one_is_mod]
        · exact Nat.and_zero _
      have apart : B.two e ≠ B.one e := fun q => between (by rw [q])
      have old : (B.net.degree F (B.one e) + 1) % size = B.net.degree F (B.one e) + 1 := mod_small (by
        have := degree_le (B := B) (F := add F e) (v := B.one e); rw [d₁, if_pos (.inl rfl)] at this; omega)
      have old' : (B.net.degree F (B.two e) + 1) % size = B.net.degree F (B.two e) + 1 := mod_small (by
        have := degree_le (B := B) (F := add F e) (v := B.two e); rw [d₂, if_pos (.inr rfl)] at this; omega)
      simp only [sum, both, if_neg apart, old, old']
      refine ⟨hin, hjn, fun _ _ _ _ _ _ _ _ _ _ => ⟨_, _, _, next, by omega, ⟨?_, fun v hv => ?_, fun v hv => ?_, fun v hv => ?_, fun v hv => ?_⟩, more⟩⟩
      · have two := tot_two (n := B.detectors + 1) (f := odd) (i := i) (j := j) (by omega) (by omega) ne
          (g := fun k => if k = j then if j < B.net.n then (odd i + odd j) % 2 else 0 else if k = i then 0 else odd k) fun k a b => by
            simp only [if_neg a, if_neg b]
        have most := tot_le_tot (n := B.detectors + 1) (f := odd) (g := fun _ => 1) fun k hk => grown.odd_le (by show k ≤ B.detectors; omega)
        rw [tot_all fun _ _ => rfl] at most
        simp only [if_neg ne, if_true] at two
        have small : (if j < B.net.n then (odd i + odd j) % 2 else 0) ≤ 1 := by split <;> omega
        show (_ % size + _) % size = tot (B.detectors + 1) _
        revert two small
        show (_ + (_ + _) = _ + (0 + if j < B.detectors then _ else _)) → (if j < B.detectors then _ else _) ≤ 1 → _
        generalize (if j < B.detectors then (odd i + odd j) % 2 else 0) = b
        intro two small
        have le : odd i + odd j ≤ tot (B.detectors + 1) odd + b := by omega
        have fit : tot (B.detectors + 1) odd + b < size := by omega
        rw [mod_small fit, sub_small le fit]
        omega
      · simp only [put]; exact w3 v hv
      · simp only [put]
        by_cases a : v = j
        · simp only [a]; rfl
        · by_cases b : v = i
          · simp [b, ne]
          · simp [a, b, w4 v hv]
      · rw [degree_add he new]
        show _ = B.net.degree F v + if B.one e = v ∨ B.two e = v then 1 else 0
        simp only [put]
        by_cases a : v = B.two e
        · simp [a]
        · by_cases b : v = B.one e
          · simp [b, apart.symm]
          · simp [a, b, Ne.symm a, Ne.symm b, w7 v hv]
      · rw [link_add he new]
        show _ = B.net.link F v ^^^ if B.one e = v ∨ B.two e = v then e else 0
        simp only [put]
        by_cases a : v = B.two e
        · simp [a]
        · by_cases b : v = B.one e
          · simp [b, apart.symm]
          · simp [a, b, Ne.symm a, Ne.symm b, w8 v hv]
  · straight
    rw [v20, v21]
    by_cases p : c (B.one e) = B.detectors
    · rw [if_pos p] at pick
      refine ⟨fun _ => ⟨⟨fun x o => ?_, fun _ _ => rfl, fun _ _ => rfl, rfl, fun _ => rfl⟩, pick.1.symm, pick.2.symm⟩, fun q => absurd p q⟩
      simp only [List.mem_cons, Name.var.injEq, List.not_mem_nil, or_false, not_or] at o
      simp [write, o.1, o.2]
    · rw [if_neg p] at pick
      exact ⟨fun q => absurd q p, fun _ => ⟨.rfl, pick.1.symm, pick.2.symm⟩⟩


theorem fill_right (fits : Fits B) {g' r : Nat → Nat} {a e₀ rest : Nat} (grown : B.net.Grown B.weight O E c odd g' F) (holds : Holds B σ c odd F)
    (after : ∀ e, g' e = g e + r e * a) (he₀ : e₀ < B.graph.length) (some : r e₀ ≠ 0) (full : g' e₀ = 2 * B.weight e₀)
    (between : c (B.one e₀) ≠ c (B.two e₀)) (zero : σ.var 17 = 0) (v9 : σ.var 9 = a)
    (w12 : ∀ e < B.graph.length, σ.word 1 e = B.one e ∧ σ.word 2 e = B.two e) (w5 : ∀ e < B.graph.length, σ.word 5 e = g e)
    (w6 : ∀ e < B.graph.length, σ.word 6 e = r e) (enough : rest + B.graph.length + B.detectors * B.net.roots c ≤ σ.turns)
    (h : ∀ τ, But fill.writes σ τ → ∀ c' odd' F', B.net.Grown B.weight O E c' odd' g' F' → B.net.roots c' < B.net.roots c → Holds B τ c' odd' F' →
      (∀ e < B.graph.length, τ.word 5 e = g' e) → rest + B.detectors * B.net.roots c' ≤ τ.turns → Q τ) : wlp B true fill Q σ := by
  refine counts (n := B.graph.length) (fun k τ => ∃ c' odd' F', B.net.Grown B.weight O E c' odd' g' F' ∧ Holds B τ c' odd' F' ∧
      (∀ e < B.graph.length, τ.word 5 e = if e < k then g' e else g e) ∧
      (B.net.roots c' < B.net.roots c ∨ (∀ v ≤ B.detectors, c' v = c v) ∧ B.net.roots c' = B.net.roots c ∧ k ≤ e₀) ∧
      rest + (B.graph.length - k) + B.detectors * B.net.roots c' ≤ τ.turns) rfl zero
    ⟨c, odd, F, grown, holds, fun e he => by rw [w5 e he, if_neg (Nat.not_lt_zero e)], .inr ⟨fun _ _ => rfl, rfl, Nat.zero_le _⟩, enough⟩
    (fun k τ hk same eq ⟨c', odd', F', gr, ho, w5', less, left⟩ => ⟨by omega, ?_⟩) fun τ same ⟨c', odd', F', gr, ho, w5', less, left⟩ => ?_
  · have := fits.edges
    have light := fits.light k
    have i₁ : B.one k ≤ B.detectors := good.one_le k
    have i₂ : B.two k ≤ B.detectors := good.two_le k
    have s₁ : τ.word 1 k = B.one k := by rw [same.word 1 (by decide)]; exact (w12 k hk).1
    have s₂ : τ.word 2 k = B.two k := by rw [same.word 2 (by decide)]; exact (w12 k hk).2
    have s₃ := ho.cluster
    have s₅ : τ.word 5 k = g k := by rw [w5' k hk, if_neg (by omega)]
    have s₆ : τ.word 6 k = r k := by rw [same.word 6 (by decide)]; exact w6 k hk
    have s₉ : τ.var 9 = a := (same.var 9 (by decide)).trans v9
    have fit : g k + r k * a ≤ 2 * B.weight k := by rw [← after k]; exact gr.full k hk
    have twice : 2 * B.weight k % size = 2 * B.weight k := mod_small (by omega)
    have part : r k * a % size = r k * a := mod_small (by omega)
    have sum : (g k + r k * a) % size = g' k := by rw [after k]; exact mod_small (by omega)
    straight
    simp only [eq, s₁, s₂, s₃ _ i₁, s₃ _ i₂, s₅, s₆, s₉, twice, part, sum]
    have step : (k + 1) % size = k + 1 := mod_small (by omega)
    -- the arrays after this turn if no clusters are joined
    have grows : ∀ e < B.graph.length, (if e = k then g' k else τ.word 5 e) = if e < k + 1 then g' e else g e := fun e he => by
      by_cases p : e = k
      · rw [if_pos p, if_pos (by omega), p]
      · rw [if_neg p, w5' e he]; congr 1; exact propext ⟨fun h => by omega, fun h => by omega⟩
    have later (no : (∀ v ≤ B.detectors, c' v = c v) → k ≠ e₀) : B.net.roots c' < B.net.roots c ∨
        (∀ v ≤ B.detectors, c' v = c v) ∧ B.net.roots c' = B.net.roots c ∧ k + 1 ≤ e₀ :=
      less.imp id fun t => ⟨t.1, t.2.1, by have := no t.1; omega⟩
    refine ⟨fun _ => ⟨i₁, i₂, fun ⟨p, q⟩ => ?_, fun no => ?_⟩, fun z => ?_⟩
    · have room : B.detectors * (B.net.roots c' - 1) + B.detectors = B.detectors * B.net.roots c' := by
        rw [← Nat.mul_succ]; congr 1; have := gr.pos_of_between hk q; omega
      refine join_right fits gr ⟨ho.left, ho.cluster, ho.odd, ho.degree, ho.link⟩ hk p q eq rfl rfl rfl rfl
        (rest := rest + (B.graph.length - (k + 1)) + B.detectors * (B.net.roots c' - 1)) ?_ fun υ same' c₂ odd₂ F₂ gr₂ less₂ ho₂ left₂ => ?_
      · show _ ≤ τ.turns - 1
        rw [Nat.add_assoc, room]; omega
      · have : υ.var 17 = k := (same'.var 17 (by decide)).trans eq
        rw [wlp_next, this]
        refine ⟨step, c₂, odd₂, F₂, gr₂, ⟨ho₂.left, ho₂.cluster, ho₂.odd, ho₂.degree, ho₂.link⟩, ?_, .inl (by omega), ?_⟩
        · intro e he
          show υ.word 5 e = _
          rw [same'.word 5 (by decide)]
          simpa only [put, true_and] using grows e he
        · show _ ≤ υ.turns
          have := Nat.mul_le_mul_left B.detectors (show B.net.roots c₂ ≤ B.net.roots c' - 1 by omega)
          omega
    · refine ⟨step, c', odd', F', gr, ⟨ho.left, ho.cluster, ho.odd, ho.degree, ho.link⟩, grows, later fun same e => no ?_, by omega⟩
      subst e
      exact ⟨full, by rw [same _ i₁, same _ i₂]; exact between⟩
    · refine ⟨step, c', odd', F', gr, ⟨ho.left, ho.cluster, ho.odd, ho.degree, ho.link⟩, fun e he => ?_, later fun _ e => some (e ▸ z), by omega⟩
      rw [w5' e he]
      by_cases p : e = k
      · rw [if_neg (by omega), if_pos (by omega), p, after k, z, Nat.zero_mul, Nat.add_zero]
      · congr 1; exact propext ⟨fun h => by omega, fun h => by omega⟩
  · refine h τ same c' odd' F' gr (less.elim id fun t => ?_) ho (fun e he => by rw [w5' e he, if_pos he]) (by omega)
    omega

/-- The clusters grow by the least that fills an edge: no edge gets more than its length, and one is full. -/
theorem fills (grown : B.net.Grown B.weight O E c odd g F) {a : Nat} (le : ∀ e < B.graph.length, B.net.rate c odd e ≠ 0 → a ≤ need B g (B.net.rate c odd) e) :
    (∀ e < B.graph.length, g e + B.net.rate c odd e * a ≤ 2 * B.weight e) ∧
      ∀ e < B.graph.length, B.net.rate c odd e ≠ 0 → a = need B g (B.net.rate c odd) e → g e + B.net.rate c odd e * a = 2 * B.weight e := by
  have cases (e : Nat) (he : e < B.graph.length) : B.net.rate c odd e = 0 ∨ (B.net.rate c odd e = 1 ∧ need B g (B.net.rate c odd) e = 2 * B.weight e - g e) ∨
      (B.net.rate c odd e = 2 ∧ need B g (B.net.rate c odd) e = (2 * B.weight e - g e) / 2) := by
    have := grown.rate_le he
    unfold need
    by_cases p : B.net.rate c odd e = 0
    · exact .inl p
    · by_cases q : B.net.rate c odd e = 1
      · exact .inr (.inl ⟨q, by rw [q]; rfl⟩)
      · have : B.net.rate c odd e = 2 := by omega
        exact .inr (.inr ⟨this, by rw [this]; exact Nat.shiftRight_eq_div_pow _ 1⟩)
  refine ⟨fun e he => ?_, fun e he some eq => ?_⟩
  · have := grown.full e he
    have := le e he
    rcases cases e he with p | ⟨p, q⟩ | ⟨p, q⟩ <;> rw [p] at this ⊢ <;> omega
  · have := grown.full e he
    rcases cases e he with p | ⟨p, q⟩ | ⟨p, q⟩
    · exact absurd p some
    · rw [p]; omega
    · have := grown.two_even he p
      rw [p]; omega


theorem grow_right (fits : Fits B) (grown : B.net.Grown B.weight O E c odd g F) (holds : Holds B σ c odd F) {rest : Nat}
    (w12 : ∀ e < B.graph.length, σ.word 1 e = B.one e ∧ σ.word 2 e = B.two e) (w5 : ∀ e < B.graph.length, σ.word 5 e = g e)
    (v25 : σ.var 25 = B.detectors)
    (enough : rest + B.detectors * (2 * B.graph.length + 1) + B.detectors * B.detectors ≤ σ.turns)
    (h : ∀ τ, But grow.writes σ τ → ∀ c' odd' g' F', B.net.Grown B.weight O E c' odd' g' F' → Holds B τ c' odd' F' → (∀ k ≤ B.detectors, odd' k = 0) →
      rest ≤ τ.turns → Q τ) : wlp B true grow Q σ := by
  have few : B.net.roots c ≤ B.detectors := by have := grown.few; show _ ≤ B.net.n; omega
  refine whiles (fun τ => ∃ c odd g F, B.net.Grown B.weight O E c odd g F ∧ Holds B τ c odd F ∧ (∀ e < B.graph.length, τ.word 5 e = g e) ∧
      B.net.roots c ≤ τ.var 25 ∧ τ.var 25 ≤ B.detectors ∧
      rest + τ.var 25 * (2 * B.graph.length + 1) + B.detectors * B.net.roots c ≤ τ.turns)
    ⟨c, odd, g, F, grown, holds, w5, by omega, by omega, ?_⟩ (fun τ same ⟨c, odd, g, F, gr, ho, w5, count, most, left⟩ go => ?_)
    fun τ same ⟨c, odd, g, F, gr, ho, w5, count, most, left⟩ stop => ?_
  · rw [v25]; have := Nat.mul_le_mul_left B.detectors few; omega
  · have go : 0 < τ.var 1 := ltu_ne.1 go
    rw [ho.left] at go
    obtain ⟨e₁, he₁, some₁⟩ := gr.more (Nat.ne_of_gt go)
    have between {e : Nat} (some : B.net.rate c odd e ≠ 0) : B.net.Between c e := fun p => some (if_pos p)
    have pos := gr.pos_of_between he₁ (between some₁)
    obtain ⟨n, hn⟩ : ∃ n, τ.var 25 = n + 1 := ⟨τ.var 25 - 1, by omega⟩
    rw [hn, Nat.add_mul] at left
    have := fits.detectors
    have t₁ : ∀ e < B.graph.length, τ.word 1 e = B.one e ∧ τ.word 2 e = B.two e := by
      rw [same.word 1 (by decide), same.word 2 (by decide)]; exact w12
    refine ⟨by omega, ?_⟩
    straight
    rw [hn, sub_small (by omega) (by omega)]
    refine ⟨by omega, rates_right fits (rest := rest + n * (2 * B.graph.length + 1) + B.graph.length + B.detectors * B.net.roots c) (c := c) (odd := odd) (g := g)
      (r := B.net.rate c odd) gr.clusters (fun k hk => gr.odd_le hk) gr.full (fun _ => rfl) rfl rfl t₁ ho.cluster ho.odd w5 (by show _ ≤ τ.turns - 1; omega)
      fun υ same' w6 le least left' => ?_⟩
    have least : ∃ e < B.graph.length, B.net.rate c odd e ≠ 0 ∧ υ.var 9 = need B g (B.net.rate c odd) e := least.resolve_left fun p => by
      have := le e₁ he₁ some₁
      have : need B g (B.net.rate c odd) e₁ ≤ 2 * B.weight e₁ := by
        unfold need; exact Nat.le_trans (Nat.shiftRight_le _ _) (Nat.sub_le _ _)
      have := fits.light e₁
      omega
    obtain ⟨e₀, he₀, some, eq⟩ := least
    have ⟨all, one⟩ := fills gr le
    have small : υ.var 9 < 4294967295 := by
      have : need B g (B.net.rate c odd) e₀ ≤ 2 * B.weight e₀ := by
        unfold need; exact Nat.le_trans (Nat.shiftRight_le _ _) (Nat.sub_le _ _)
      have := fits.light e₀
      rw [eq]; exact Nat.lt_of_le_of_lt ‹need B g (B.net.rate c odd) e₀ ≤ _› this
    have u25 : υ.var 25 = n := (same'.var 25 (by decide)).trans rfl
    straight
    refine ⟨small, fill_right fits (rest := rest + n * (2 * B.graph.length + 1)) (g := g) (r := B.net.rate c odd) (a := υ.var 9) (e₀ := e₀) (gr.grow all)
      ⟨(same'.var 1 (by decide)).trans ho.left, ?_, ?_, ?_, ?_⟩ (fun _ => rfl) he₀ some (one e₀ he₀ some eq) (between some) rfl rfl ?_ ?_ w6 ?_
      fun ω same'' c' odd' F' gr' less ho' w5' left'' => ?_⟩
    · exact fun v hv => by show υ.word 3 v = _; rw [same'.word 3 (by decide)]; exact ho.cluster v hv
    · exact fun v hv => by show υ.word 4 v = _; rw [same'.word 4 (by decide)]; exact ho.odd v hv
    · exact fun v hv => by show υ.word 7 v = _; rw [same'.word 7 (by decide)]; exact ho.degree v hv
    · exact fun v hv => by show υ.word 8 v = _; rw [same'.word 8 (by decide)]; exact ho.link v hv
    · show ∀ e < B.graph.length, υ.word 1 e = _ ∧ υ.word 2 e = _
      rw [same'.word 1 (by decide), same'.word 2 (by decide)]; exact t₁
    · show ∀ e < B.graph.length, υ.word 5 e = _
      rw [same'.word 5 (by decide)]; exact w5
    · exact left'
    · have w25 : ω.var 25 = n := (same''.var 25 (by decide)).trans u25
      exact ⟨c', odd', _, F', gr', ho', w5', by omega, by omega, by rw [w25]; exact left''⟩
  · have stop : τ.var 1 ≤ 0 := ltu_eq.1 stop
    refine h τ same c odd g F gr ho (fun k hk => ?_) (by omega)
    rw [ho.left] at stop
    exact Checker.tot_zero (Nat.le_zero.1 stop) k (by omega)

end DecoderProof.IR.Named.UnionFind
