import DecoderProof.BlossomLoops
import DecoderProof.Ways
/-!
# The first loops of the matching decoder

The two ends of each edge, the detectors that fired, and the shortest paths between them.
-/
namespace DecoderProof.IR.Named
open Net

/-- The graph is one for matching, and its numbers fit into words. -/
structure Suits (B : Board) : Prop where
  edges : B.graph.length < size
  detectors : B.detectors + 2 < size
  pairs : B.Pairs

/-- The nodes `node 0`, ..., `node (k - 1)` are the numbers `v < d` with `s v`, one after the other. -/
structure Listed (s : Nat → Bool) (d k : Nat) (node : Nat → Nat) : Prop where
  count : k = tot d fun v => (s v).toNat
  fires : ∀ i < k, node i < d ∧ s (node i) = true
  mono : ∀ i j, i < j → j < k → node i < node j
  all : ∀ v < d, s v = true → ∃ i < k, node i = v

theorem Listed.next {s : Nat → Bool} {d k : Nat} {node node' : Nat → Nat} (L : Listed s d k node) (h : s d = true)
    (hn : ∀ i, node' i = if i = k then d else node i) : Listed s (d + 1) (k + 1) node' := by
  refine ⟨by rw [tot, h, ← L.count]; simp [Nat.add_comm], fun i hi => ?_, fun i j ij hj => ?_, fun v hv sv => ?_⟩
  · rw [hn]; split
    · exact ⟨by omega, h⟩
    · have := L.fires i (by omega); exact ⟨by omega, this.2⟩
  · rw [hn, hn, if_neg (show ¬ i = k by omega)]; split
    · exact (L.fires i (by omega)).1
    · exact L.mono i j ij (by omega)
  · by_cases e : v = d
    · exact ⟨k, by omega, by rw [hn, if_pos rfl, e]⟩
    · obtain ⟨i, hi, q⟩ := L.all v (by omega) sv
      exact ⟨i, by omega, by rw [hn, if_neg (by omega), q]⟩

theorem Listed.skip {s : Nat → Bool} {d k : Nat} {node : Nat → Nat} (L : Listed s d k node) (h : s d = false) : Listed s (d + 1) k node := by
  refine ⟨by rw [tot, h, ← L.count]; simp [Nat.add_comm], fun i hi => ?_, L.mono, fun v hv sv => ?_⟩
  · have := L.fires i hi; exact ⟨by omega, this.2⟩
  · by_cases e : v = d
    · rw [e, h] at sv; cases sv
    · exact L.all v (by omega) sv

theorem tot_mono {f : Nat → Nat} {m n : Nat} (h : m ≤ n) : tot m f ≤ tot n f := by
  induction h with
  | refl => exact Nat.le_refl _
  | step _ ih => exact Nat.le_trans ih (by rw [tot]; omega)

namespace Blossom
variable [Limits]
variable {B : Board} [good : B.Good] {σ : State} {Q : State → Prop}

omit [Limits] good in
theorem ends_right (suits : Suits B) (zero : σ.var 1 = 0) (enough : B.graph.length * 3 ≤ σ.turns)
    (h : ∀ τ, But ends.writes σ τ → (∀ e < B.graph.length, τ.word 1 e = B.one e ∧ τ.word 2 e = B.two e) → σ.turns ≤ τ.turns + B.graph.length * 3 → Q τ) :
    wlp B true ends Q σ := by
  refine upto (n := B.graph.length) (fun k τ => ∀ e < k, τ.word 1 e = B.one e ∧ τ.word 2 e = B.two e) (σ.turns - B.graph.length * 3) 2 rfl zero
    (fun _ h => nomatch h) (by fit) (fun k τ hk _ eq inv left more => ?_) fun τ same inv left => h τ same inv (by fit)
  have := suits.edges
  have sz : size = 4294967296 := rfl
  have few := suits.pairs k
  refine step_seq.2 (step_word.2 (step_seq.2 (step_word.2 (step_seq.2 (wlp_each ?_)))))
  show through B true 2 _ _ (B.ends (τ.var 1)) _
  have o : B.one k = match B.ends k with | [a, _] => a | _ => B.detectors := rfl
  have t : B.two k = match B.ends k with | [a] | [_, a] => a | _ => B.detectors := rfl
  rw [eq]
  have old : ∀ e < k + 1, e ≠ k → τ.word 1 e = B.one e ∧ τ.word 2 e = B.two e := fun e he ne => inv e (by fit)
  revert few o t
  rcases B.ends k with _ | ⟨a, _ | ⟨b, _ | _⟩⟩ <;> intro few o t <;> simp only [List.length] at few
  case cons.cons.cons => omega
  all_goals
    simp only [through]
    run ends.body
    simp only [eq]
    small
  · refine ⟨trivial, fun e he => ?_, by fit⟩
    by_cases p : e = k
    · subst p; simp [o, t]
    · simpa [p] using old e he p
  · refine ⟨by fit, trivial, fun e he => ?_, by fit⟩
    by_cases p : e = k
    · subst p; simp [o, t]
    · simpa [p] using old e he p
  · refine ⟨by fit, by fit, trivial, fun e he => ?_, by fit⟩
    by_cases p : e = k
    · subst p; simp [o, t]
    · simpa [p] using old e he p

omit good in
/-- **The detectors that fired.**  With `sure` it is known that there are at most `cap`. -/
theorem fired_right {sure : Bool} (suits : Suits B) (zero : σ.var 6 = 0) (none : σ.var 5 = 0) (few : sure = true → tot B.detectors (fun v => (σ.bit 0 v).toNat) ≤ cap)
    (enough : sure = true → B.detectors ≤ σ.turns)
    (h : ∀ τ, But fired.writes σ τ → Listed (σ.bit 0) B.detectors (τ.var 5) (τ.word 3) → τ.var 5 ≤ cap → (sure = true → σ.turns ≤ τ.turns + B.detectors) → Q τ) :
    wlp B sure fired Q σ := by
  have := suits.detectors
  have sz : size = 4294967296 := rfl
  refine wlp_mono (Q := fun τ => (Listed (σ.bit 0) B.detectors (τ.var 5) (τ.word 3) ∧ τ.var 5 ≤ cap ∧ (sure = true → σ.turns ≤ τ.turns + B.detectors)) ∧ But fired.writes σ τ)
    (fun τ h' => h τ h'.2 h'.1.1 h'.1.2.1 h'.1.2.2) (wlp_frame ?_)
  refine ⟨fun τ => τ.bit 0 = σ.bit 0 ∧ τ.var 6 ≤ B.detectors ∧ Listed (σ.bit 0) (τ.var 6) (τ.var 5) (τ.word 3) ∧ τ.var 5 ≤ cap ∧
      (sure = true → σ.turns ≤ τ.turns + τ.var 6), ⟨rfl, by fit, ?_, by fit, fun _ => by fit⟩, fun τ ⟨b0, le, L, small', left⟩ => ⟨fun go => ⟨fun s => ?_, ?_⟩, fun stop => ?_⟩⟩
  · rw [zero, none]; exact ⟨rfl, fun _ h => absurd h (Nat.not_lt_zero _), fun _ _ _ h => absurd h (Nat.not_lt_zero _), fun _ h => absurd h (Nat.not_lt_zero _)⟩
  · have lt : τ.var 6 < B.detectors := yes.1 go
    have := left s; have := enough s; fit
  · have lt : τ.var 6 < B.detectors := yes.1 go
    refine ⟨fun f => ⟨fun s => yes.2 ?_, fun lt64 => ?_⟩, fun f => ?_⟩
    · have f : σ.bit 0 (τ.var 6) = true := by
        rw [← b0]; have f : (τ.bit 0 (τ.var 6)).toNat ≠ 0 := f
        cases q : τ.bit 0 (τ.var 6); rw [q] at f; exact absurd rfl f; rfl
      have := few s
      have := tot_mono (f := fun v => (σ.bit 0 v).toNat) (show τ.var 6 + 1 ≤ B.detectors from lt)
      rw [tot, ← L.count, f] at this
      show τ.var 5 < cap
      have one : true.toNat = 1 := rfl
      omega
    · have f : σ.bit 0 (τ.var 6) = true := by
        rw [← b0]; have f : (τ.bit 0 (τ.var 6)).toNat ≠ 0 := f
        cases q : τ.bit 0 (τ.var 6); rw [q] at f; exact absurd rfl f; rfl
      have lt64 : τ.var 5 < cap := yes.1 lt64
      have e1 : Op.eval .add (τ.var 5) 1 = τ.var 5 + 1 := by rw [op_add]; exact Nat.mod_eq_of_lt (by fit)
      have e2 : Op.eval .add (τ.var 6) 1 = τ.var 6 + 1 := by rw [op_add]; exact Nat.mod_eq_of_lt (by fit)
      refine ⟨b0, ?_, ?_, ?_, fun s => ?_⟩
      · show Op.eval .add (τ.var 6) 1 ≤ _; rw [e2]; exact lt
      · show Listed _ (Op.eval .add (τ.var 6) 1) (Op.eval .add (τ.var 5) 1) _
        rw [e1, e2]; exact L.next f fun i => by simp only [State.set, State.setWord, State.tick, Val.val, put, true_and]
      · show Op.eval .add (τ.var 5) 1 ≤ _; rw [e1]; exact lt64
      · have := left s; have := enough s
        show σ.turns ≤ τ.turns - 1 + Op.eval .add (τ.var 6) 1
        rw [e2]; fit
    · have f : σ.bit 0 (τ.var 6) = false := by
        rw [← b0]; have f : (τ.bit 0 (τ.var 6)).toNat = 0 := f
        cases q : τ.bit 0 (τ.var 6); rfl; rw [q] at f; exact absurd f (by free)
      have e2 : Op.eval .add (τ.var 6) 1 = τ.var 6 + 1 := by rw [op_add]; exact Nat.mod_eq_of_lt (by fit)
      refine ⟨b0, ?_, ?_, small', fun s => ?_⟩
      · show Op.eval .add (τ.var 6) 1 ≤ _; rw [e2]; exact lt
      · show Listed _ (Op.eval .add (τ.var 6) 1) (τ.var 5) _
        rw [e2]; exact L.skip f
      · have := left s; have := enough s
        show σ.turns ≤ τ.turns - 1 + Op.eval .add (τ.var 6) 1
        rw [e2]; fit
  · have : τ.var 6 = B.detectors := by have : ¬ τ.var 6 < B.detectors := no.1 stop
                                       omega
    rw [this] at L left
    exact ⟨L, small', left⟩

omit good in
theorem clear_right (suits : Suits B) (zero : σ.var 11 = 0) (enough : B.detectors + 1 ≤ σ.turns)
    (h : ∀ τ, But clear.writes σ τ → (∀ v ≤ B.detectors, τ.word 4 v = long) → σ.turns ≤ τ.turns + (B.detectors + 1) → Q τ) : wlp B true clear Q σ := by
  refine upto (n := B.detectors + 1) (fun j τ => ∀ v < j, τ.word 4 v = long) (σ.turns - (B.detectors + 1)) 0 rfl zero (fun _ h => nomatch h) (by fit)
    (fun j τ hj _ eq inv left more => ?_) fun τ same inv left => h τ same (fun v hv => inv v (by fit)) (by fit)
  have := suits.detectors
  have sz : size = 4294967296 := rfl
  run clear.body
  simp only [eq]
  small
  refine ⟨trivial, fun v hv => ?_, by fit⟩
  split
  · rfl
  · exact inv v (by fit)

variable {D p : Nat} {δ : Nat → Nat}

/-- **One round.** -/
theorem relax_right (suits : Suits B) (Ds : D ≤ long) (d : B.Far D p δ) (greatest : ∀ φ, B.Far D p φ → ∀ v ≤ B.detectors, φ v ≤ δ v)
    (zero : σ.var 13 = 0) (none : σ.var 12 = 0) (w12 : ∀ e < B.graph.length, σ.word 1 e = B.one e ∧ σ.word 2 e = B.two e) (enough : B.graph.length ≤ σ.turns)
    (N : B.Near D p (σ.word 4) (σ.word 5)) (above : ∀ v ≤ B.detectors, δ v ≤ σ.word 4 v)
    (h : ∀ τ, But relax.writes σ τ → B.Near D p (τ.word 4) (τ.word 5) → (∀ v ≤ B.detectors, δ v ≤ τ.word 4 v) →
      (τ.var 12 = 0 ∧ B.Slow (τ.word 4)) ∨ (τ.var 12 = 1 ∧ B.wrong δ (τ.word 4) < B.wrong δ (σ.word 4)) → σ.turns ≤ τ.turns + B.graph.length → Q τ) :
    wlp B true relax Q σ := by
  refine upto (n := B.graph.length) (fun j τ => B.Near D p (τ.word 4) (τ.word 5) ∧ B.Passed δ (σ.word 4) (τ.word 4) j (τ.var 12)) (σ.turns - B.graph.length) 0
    rfl zero ⟨N, none ▸ Board.Passed.start above⟩ (by fit) (fun j τ hj same eq ⟨N', P⟩ left more => ?_)
    fun τ same ⟨N', P⟩ left => h τ same N' P.above (P.last d greatest N) (by fit)
  have := suits.detectors; have := suits.edges
  have sz : size = 4294967296 := rfl
  have e1 : τ.word 1 j = B.one j := by rw [same.word 1 (by free)]; exact (w12 j hj).1
  have e2 : τ.word 2 j = B.two j := by rw [same.word 2 (by free)]; exact (w12 j hj).2
  have h1 := good.one_le j; have h2 := good.two_le j
  -- the two orders of the ends
  have turn {a b : Nat} (ends : B.Ends j a b) (le : τ.word 4 a ≤ τ.word 4 b) :
      (B.weight j < (τ.word 4 b + (size - τ.word 4 a)) % size →
        B.Near D p (put (put τ.word 4 b ((τ.word 4 a + B.weight j) % size)) 5 b (τ.word 5 a ^^^ B.flips j) 4)
            (put (put τ.word 4 b ((τ.word 4 a + B.weight j) % size)) 5 b (τ.word 5 a ^^^ B.flips j) 5) ∧
          B.Passed δ (σ.word 4) (put (put τ.word 4 b ((τ.word 4 a + B.weight j) % size)) 5 b (τ.word 5 a ^^^ B.flips j) 4) (j + 1) 1) ∧
      (¬ B.weight j < (τ.word 4 b + (size - τ.word 4 a)) % size → B.Passed δ (σ.word 4) (τ.word 4) (j + 1) (τ.var 12)) := by
    have lb := N'.low b ends.le.2
    have e : (τ.word 4 b + (size - τ.word 4 a)) % size = τ.word 4 b - τ.word 4 a := by rw [sz]; fit
    rw [e]
    refine ⟨fun lt => ?_, fun no => P.keep ends le no⟩
    have sum : τ.word 4 a + B.weight j < size := by fit
    rw [show (τ.word 4 a + B.weight j) % size = τ.word 4 a + B.weight j from Nat.mod_eq_of_lt sum]
    exact ⟨N'.step hj ends lt (fun v => by simp [put]) fun v => by simp [put], P.step d hj ends lt fun v => by simp [put]⟩
  run relax.body
  simp only [eq, e1, e2]
  have next : (j + 1) % size = j + 1 := Nat.mod_eq_of_lt (by fit)
  refine ⟨by fit, by fit, fun lt => ⟨by fit, by fit, ?_⟩, fun lt => ⟨by fit, by fit, ?_⟩⟩
  · have t := turn (.inr ⟨rfl, rfl⟩) (Nat.le_of_lt lt)
    exact ⟨fun l _ _ _ _ => ⟨next, t.1 l, by fit⟩, fun l => ⟨next, ⟨N', t.2 l⟩, by fit⟩⟩
  · have t := turn (.inl ⟨rfl, rfl⟩) (Nat.le_of_not_lt lt)
    exact ⟨fun l _ _ _ _ => ⟨next, t.1 l, by fit⟩, fun l => ⟨next, ⟨N', t.2 l⟩, by fit⟩⟩

/-- **The rounds end with the distances**, after at most one round for each detector and one more. -/
theorem rounds_right (suits : Suits B) (Ds : D ≤ long) (hp : p ≤ B.detectors) (go : σ.var 12 = 1) (cnt : σ.var 16 = B.detectors + 2)
    (w12 : ∀ e < B.graph.length, σ.word 1 e = B.one e ∧ σ.word 2 e = B.two e) (N : B.Near D p (σ.word 4) (σ.word 5)) (top : ∀ v ≤ B.detectors, v ≠ p → σ.word 4 v = D)
    (enough : (B.detectors + 2) * (B.graph.length + 1) ≤ σ.turns)
    (h : ∀ τ, But rounds.writes σ τ → B.Near D p (τ.word 4) (τ.word 5) → B.Slow (τ.word 4) →
      σ.turns ≤ τ.turns + (B.detectors + 2) * (B.graph.length + 1) → Q τ) : wlp B true rounds Q σ := by
  obtain ⟨δ, d, greatest⟩ := Board.Far.greatest (D := D) hp
  have := suits.detectors
  have sz : size = 4294967296 := rfl
  have pay {n m : Nat} (l : n < m) : n * (B.graph.length + 1) + (B.graph.length + 1) ≤ m * (B.graph.length + 1) := by
    have := Nat.mul_le_mul_right (B.graph.length + 1) l; rwa [Nat.succ_mul] at this
  have start : B.wrong δ (σ.word 4) < B.detectors + 1 := Nat.lt_of_lt_of_le
    (Rows.tally_lt (q := fun _ => True) (a := ⟨p, by fit⟩) (fun _ _ => trivial) trivial fun q => q (N.root.trans d.zero.symm)) (Rows.tally_all _)
  refine whiles (fun τ => B.Near D p (τ.word 4) (τ.word 5) ∧ ((τ.var 12 = 1 ∧ (∀ v ≤ B.detectors, δ v ≤ τ.word 4 v) ∧ B.wrong δ (τ.word 4) + 2 ≤ τ.var 16 ∧
      τ.var 16 ≤ B.detectors + 2 ∧ σ.turns + τ.var 16 * (B.graph.length + 1) ≤ τ.turns + (B.detectors + 2) * (B.graph.length + 1)) ∨
      (τ.var 12 = 0 ∧ B.Slow (τ.word 4) ∧ σ.turns ≤ τ.turns + (B.detectors + 2) * (B.graph.length + 1))))
    ⟨N, .inl ⟨go, fun v hv => ?_, by fit, by fit, by rw [cnt]; fit⟩⟩ (fun τ same ⟨N', inv⟩ going => ?_) fun τ same ⟨N', inv⟩ stop => ?_
  · by_cases q : v = p
    · subst q; rw [d.zero]; exact Nat.zero_le _
    · rw [top v hv q]; exact d.low v hv
  · rcases inv with ⟨_, above, count, most, left⟩ | ⟨z, _⟩
    · have cost := pay (show 0 < τ.var 16 by fit)
      have cv : (τ.var 16 + (size - 1)) % size = τ.var 16 - 1 := by rw [sz]; fit
      refine ⟨by fit, ?_⟩
      run rounds.body
      rw [cv]
      refine ⟨by fit, relax_right suits Ds d greatest rfl rfl (by rw [same.word 1 (by free), same.word 2 (by free)] at *; exact w12)
        (by show _ ≤ τ.turns - 1; fit) N' above fun υ same' N'' above' res left' => ⟨N'', ?_⟩⟩
      have v16 : υ.var 16 = τ.var 16 - 1 := same'.var 16 (by free)
      have left' : τ.turns - 1 ≤ υ.turns + B.graph.length := left'
      have cost' := pay (show τ.var 16 - 1 < τ.var 16 by fit)
      rcases res with ⟨z, slow⟩ | ⟨one, less⟩
      · exact .inr ⟨z, slow, by fit⟩
      · have less : B.wrong δ (υ.word 4) < B.wrong δ (τ.word 4) := less
        exact .inl ⟨one, above', by rw [v16]; fit, by rw [v16]; fit, by rw [v16]; fit⟩
    · exact absurd z going
  · rcases inv with ⟨z, _⟩ | ⟨_, slow, left⟩
    · exact absurd (show τ.var 12 = 0 from stop) (by fit)
    · exact h τ same N' slow left

omit good in
/-- The costs of the pairs of the node `i` with the later nodes. -/
theorem costs_right {k i : Nat} (suits : Suits B) (hk : k ≤ cap) (hi : i < k) (zero : σ.var 17 = 0) (to : σ.var 18 = k) (has : σ.var 19 = cap) (vi : σ.var 7 = i)
    (nodes : ∀ y < k, σ.word 3 y ≤ B.detectors) (low : ∀ v ≤ B.detectors, σ.word 4 v ≤ long) (enough : k ≤ σ.turns)
    (h : ∀ τ, But costs.writes σ τ →
      (∀ x y, y < cap → τ.word 6 (cap * x + y) = if x = i ∧ i < y ∧ y < k then σ.word 4 (σ.word 3 y) else σ.word 6 (cap * x + y)) →
      (∀ x y, y < cap → τ.word 7 (cap * x + y) = if x = i ∧ i < y ∧ y < k then σ.word 5 (σ.word 3 y) else σ.word 7 (cap * x + y)) →
      (∀ x y, y < cap → τ.word 8 (cap * x + y) = if x = i ∧ i < y ∧ y < k then 2 * σ.word 4 (σ.word 3 y) else
        if y = i ∧ i < x ∧ x < k then 2 * σ.word 4 (σ.word 3 x) else σ.word 8 (cap * x + y)) → σ.turns ≤ τ.turns + k → Q τ) : wlp B true costs Q σ := by
  refine fors (fun j τ =>
      (∀ x y, y < cap → τ.word 6 (cap * x + y) = if x = i ∧ i < y ∧ y < j then σ.word 4 (σ.word 3 y) else σ.word 6 (cap * x + y)) ∧
      (∀ x y, y < cap → τ.word 7 (cap * x + y) = if x = i ∧ i < y ∧ y < j then σ.word 5 (σ.word 3 y) else σ.word 7 (cap * x + y)) ∧
      (∀ x y, y < cap → τ.word 8 (cap * x + y) = if x = i ∧ i < y ∧ y < j then 2 * σ.word 4 (σ.word 3 y) else
        if y = i ∧ i < x ∧ x < j then 2 * σ.word 4 (σ.word 3 x) else σ.word 8 (cap * x + y))) 0
    zero to has hk (by free) (by fit) ⟨fun x y _ => by simp, fun x y _ => by simp, fun x y _ => by simp⟩ (fun j τ hj same eq ⟨i6, i7, i8⟩ _ => ?_)
    fun τ same ⟨i6, i7, i8⟩ left => h τ same i6 i7 i8 (by fit)
  have e1 := (same.var 7 (by free)).trans vi
  have e3 := same.word 3 (by free)
  have e4 := same.word 4 (by free)
  have e5 := same.word 5 (by free)
  have node := nodes j hj
  have len := low _ node
  have := suits.detectors
  have sz : size = 4294967296 := rfl
  run costs.body
  simp only [e1, e3, e4, e5, eq]
  small
  refine ⟨fun lt => ⟨by fit, by fit, fun _ => ⟨by fit, by fit, by fit, by fit, by fit, ⟨fun x y hy => ?_, fun x y hy => ?_, fun x y hy => ?_⟩, by fit⟩⟩,
    fun lt => ⟨⟨fun x y hy => ?_, fun x y hy => ?_, fun x y hy => ?_⟩, by fit⟩⟩
  · have := i6 x y hy; grid; grind
  · have := i7 x y hy; grid; grind
  · have a : (cap * x + y = cap * i + j) = (x = i ∧ y = j) := cell_eq (by fit) (by fit)
    have b : (cap * x + y = cap * j + i) = (x = j ∧ y = i) := cell_eq (by fit) (by fit)
    simp only [a, b, i8 x y hy]
    by_cases p : x = i ∧ y = j
    · obtain ⟨rfl, rfl⟩ := p; simp [lt, Nat.ne_of_lt lt]
    · by_cases q : x = j ∧ y = i
      · obtain ⟨rfl, rfl⟩ := q; simp [lt, Nat.ne_of_gt lt]
      · rw [if_neg q, if_neg p]
        have e1 : (x = i ∧ i < y ∧ y < j + 1) = (x = i ∧ i < y ∧ y < j) := propext (by fit)
        have e2 : (y = i ∧ i < x ∧ x < j + 1) = (y = i ∧ i < x ∧ x < j) := propext (by fit)
        simp only [e1, e2]
  · have := i6 x y hy; grid; grind
  · have := i7 x y hy; grid; grind
  · have := i8 x y hy; grid; grind

/-- `c` is what the pair `p`, `q` costs, as far as `D`, and `o` is what a shortest path flips. -/
structure Cost (B : Board) [B.Good] (D p q c o : Nat) : Prop where
  low : c ≤ D
  way : c < D → B.Way p q c o
  far : ∃ φ, B.Far D p φ ∧ φ q = c

/-- The tables of the pairs, once the nodes before `j` have been the start of all paths. -/
structure Priced (B : Board) [B.Good] (k j : Nat) (node C O S H R M : Nat → Nat) : Prop where
  cost : ∀ u v, u < j → u < v → v < k → Cost B long (node u) (node v) (C (cap * u + v)) (O (cap * u + v))
  slack : ∀ u v, u < k → v < k → S (cap * u + v) = if u < v ∧ u < j then 2 * C (cap * u + v) else if v < u ∧ v < j then 2 * C (cap * v + u) else 0
  high : ∀ u v, u < k → v < k → H (cap * u + v) = if u = v ∧ u < j then 1 else 0
  row : ∀ u v, u < k → v < k → R (cap * u + v) = if u = v ∧ u < j then u else 0
  mate : ∀ u, u < j → M u = u

/-- What the paths from a node cost at most. -/
def sweep (B : Board) (k : Nat) : Nat := B.detectors + 1 + (B.detectors + 2) * (B.graph.length + 1) + k

theorem paths_right {k : Nat} (suits : Suits B) (hk : k ≤ cap) (zero : σ.var 7 = 0) (to : σ.var 8 = k) (has : σ.var 9 = cap) (vk : σ.var 5 = k)
    (nodes : ∀ y < k, σ.word 3 y ≤ B.detectors) (w12 : ∀ e < B.graph.length, σ.word 1 e = B.one e ∧ σ.word 2 e = B.two e)
    (none : ∀ i < cap * cap, σ.word 8 i = 0 ∧ σ.word 9 i = 0 ∧ σ.word 10 i = 0) (enough : k * (sweep B k + 1) ≤ σ.turns)
    (h : ∀ τ, But paths.writes σ τ → Priced B k k (σ.word 3) (τ.word 6) (τ.word 7) (τ.word 8) (τ.word 9) (τ.word 10) (τ.word 11) →
      σ.turns ≤ τ.turns + k * (sweep B k + 1) → Q τ) : wlp B true paths Q σ := by
  have here {u v : Nat} (hu : u < k) (hv : v < k) : cap * u + v < cap * cap := cell_lt (Nat.lt_of_lt_of_le hu hk) (Nat.lt_of_lt_of_le hv hk)
  refine fors (fun j τ => Priced B k j (σ.word 3) (τ.word 6) (τ.word 7) (τ.word 8) (τ.word 9) (τ.word 10) (τ.word 11)) (sweep B k)
    zero to has hk (by free) enough ⟨fun _ _ h => absurd h (Nat.not_lt_zero _), fun u v hu hv => by simp [none _ (here hu hv)], fun u v hu hv => by simp [none _ (here hu hv)],
      fun u v hu hv => by simp [none _ (here hu hv)], fun _ h => absurd h (Nat.not_lt_zero _)⟩ (fun i τ hi same eq P more => ?_) h
  have e5 := (same.var 5 (by free)).trans vk
  have e3 := same.word 3 (by free)
  have := suits.detectors
  have sz : size = 4294967296 := rfl
  have node := nodes i hi
  unfold sweep at more ⊢
  run paths.body
  simp only [eq]
  refine ⟨by fit, clear_right suits rfl (by show _ ≤ τ.turns; fit) fun τ1 s1 c1 l1 => ?_⟩
  have x7 : τ1.var 7 = i := (s1.var 7 (by free)).trans eq
  have x10 : τ1.var 10 = σ.word 3 i := (s1.var 10 (by free)).trans (by show τ.word 3 i = _; rw [e3])
  have x5 : τ1.var 5 = k := (s1.var 5 (by free)).trans e5
  have l1 : τ.turns ≤ τ1.turns + (B.detectors + 1) := l1
  run paths.body
  simp only [x10]
  refine ⟨by fit, fun _ => ?_⟩
  refine (?_ : ∀ ω : State, ω.var 5 = k → ω.var 7 = i → ω.var 12 = 1 → ω.var 16 = B.detectors + 2 → (∀ e < B.graph.length, ω.word 1 e = B.one e ∧ ω.word 2 e = B.two e) →
    ω.word 3 = σ.word 3 → (∀ v, ω.word 4 v = if v = σ.word 3 i then 0 else τ1.word 4 v) → (∀ v, ω.word 5 v = if v = σ.word 3 i then 0 else τ1.word 5 v) →
    ω.word 6 = τ.word 6 → ω.word 7 = τ.word 7 → ω.word 8 = τ.word 8 → ω.word 9 = τ.word 9 → ω.word 10 = τ.word 10 → ω.word 11 = τ.word 11 →
    ω.turns = τ1.turns → wlp B true rounds _ ω) _ x5 x7 rfl rfl ?_ ?_ (fun v => by simp [put]) (fun v => by simp [put]) ?_ ?_ ?_ ?_ ?_ ?_ rfl
  · intro ω x5 x7 x12 x16 w12 w3 w4 w5 w6 w7 w8 w9 w10 w11 t
    have N : B.Near long (σ.word 3 i) (ω.word 4) (ω.word 5) := by
      refine ⟨by rw [w4, if_pos rfl], fun v hv => ?_, fun v hv lt => ?_⟩
      · rw [w4]; split
        · exact Nat.zero_le _
        · rw [c1 v hv]; exact Nat.le_refl _
      · by_cases q : v = σ.word 3 i
        · rw [w4, w5, if_pos q, if_pos q, q]; exact .none
        · rw [w4, if_neg q, c1 v hv] at lt; fit
    refine rounds_right suits (Nat.le_refl _) node x12 x16 w12 N (fun v hv q => by rw [w4, if_neg q, c1 v hv]) (by fit) fun τ2 s2 N2 slow l2 => ?_
    have x5 : τ2.var 5 = k := (s2.var 5 (by free)).trans x5
    have x7 : τ2.var 7 = i := (s2.var 7 (by free)).trans x7
    have w3 : τ2.word 3 = σ.word 3 := (s2.word 3 (by free)).trans w3
    have w6 : τ2.word 6 = τ.word 6 := (s2.word 6 (by free)).trans w6
    have w7 : τ2.word 7 = τ.word 7 := (s2.word 7 (by free)).trans w7
    have w8 : τ2.word 8 = τ.word 8 := (s2.word 8 (by free)).trans w8
    have w9 : τ2.word 9 = τ.word 9 := (s2.word 9 (by free)).trans w9
    have w10 : τ2.word 10 = τ.word 10 := (s2.word 10 (by free)).trans w10
    have w11 : τ2.word 11 = τ.word 11 := (s2.word 11 (by free)).trans w11
    run paths.body
    refine costs_right suits hk hi rfl x5 rfl x7 (by show ∀ y < k, τ2.word 3 y ≤ _; rw [w3]; exact nodes) N2.low (by show k ≤ τ2.turns; fit)
      fun τ3 s3 c6 c7 c8 l3 => ?_
    have x7 : τ3.var 7 = i := (s3.var 7 (by free)).trans x7
    have w9 : τ3.word 9 = τ.word 9 := (s3.word 9 (by free)).trans w9
    have w10 : τ3.word 10 = τ.word 10 := (s3.word 10 (by free)).trans w10
    have w11 : τ3.word 11 = τ.word 11 := (s3.word 11 (by free)).trans w11
    have c6 : ∀ x y, y < cap → τ3.word 6 (cap * x + y) = if x = i ∧ i < y ∧ y < k then τ2.word 4 (τ2.word 3 y) else τ2.word 6 (cap * x + y) := c6
    have c7 : ∀ x y, y < cap → τ3.word 7 (cap * x + y) = if x = i ∧ i < y ∧ y < k then τ2.word 5 (τ2.word 3 y) else τ2.word 7 (cap * x + y) := c7
    have c8 : ∀ x y, y < cap → τ3.word 8 (cap * x + y) = if x = i ∧ i < y ∧ y < k then 2 * τ2.word 4 (τ2.word 3 y) else
      if y = i ∧ i < x ∧ x < k then 2 * τ2.word 4 (τ2.word 3 x) else τ2.word 8 (cap * x + y) := c8
    rw [w3] at c6 c7 c8; rw [w6] at c6; rw [w7] at c7; rw [w8] at c8
    have l3 : τ2.turns ≤ τ3.turns + k := l3
    run paths.body
    simp only [x7]
    small
    have here (x y : Nat) (hy : y < k) : (cap * x + y = (cap + 1) * i) = (x = i ∧ y = i) := by rw [diagonal]; exact cell_eq (by fit) (by fit)
    refine fun _ => ⟨by fit, by fit, ⟨fun u v hu uv hv => ?_, fun u v hu hv => ?_, fun u v hu hv => ?_, fun u v hu hv => ?_, fun u hu => ?_⟩, by fit⟩
    · show Cost B _ _ _ (τ3.word 6 (cap * u + v)) (τ3.word 7 (cap * u + v))
      rw [c6 u v (by fit), c7 u v (by fit)]
      by_cases q : u = i
      · subst q; rw [if_pos ⟨rfl, uv, hv⟩, if_pos ⟨rfl, uv, hv⟩]
        exact ⟨N2.low _ (nodes v hv), N2.real _ (nodes v hv), _, ⟨N2.root, N2.low, slow⟩, rfl⟩
      · rw [if_neg fun h => q h.1, if_neg fun h => q h.1]; exact P.cost u v (by fit) uv hv
    · show τ3.word 8 (cap * u + v) = if u < v ∧ u < i + 1 then 2 * τ3.word 6 (cap * u + v) else if v < u ∧ v < i + 1 then 2 * τ3.word 6 (cap * v + u) else 0
      by_cases p : u = i ∧ i < v
      · rw [c8 u v (by fit), if_pos ⟨p.1, p.2, hv⟩, if_pos ⟨by fit, by fit⟩, c6 u v (by fit), if_pos ⟨p.1, p.2, hv⟩]
      · by_cases q : v = i ∧ i < u
        · rw [c8 u v (by fit), if_neg fun h => p ⟨h.1, h.2.1⟩, if_pos ⟨q.1, q.2, hu⟩, if_neg (by fit), if_pos ⟨by fit, by fit⟩, c6 v u (by fit),
            if_pos ⟨q.1, q.2, hu⟩]
        · have a : τ3.word 6 (cap * u + v) = τ.word 6 (cap * u + v) := by rw [c6 u v (by fit), if_neg fun h => p ⟨h.1, h.2.1⟩]
          have b : τ3.word 6 (cap * v + u) = τ.word 6 (cap * v + u) := by rw [c6 v u (by fit), if_neg fun h => q ⟨h.1, h.2.1⟩]
          rw [c8 u v (by fit), if_neg fun h => p ⟨h.1, h.2.1⟩, if_neg fun h => q ⟨h.1, h.2.1⟩, P.slack u v hu hv, a, b]
          have e1 : (u < v ∧ u < i + 1) = (u < v ∧ u < i) := propext (by fit)
          have e2 : (v < u ∧ v < i + 1) = (v < u ∧ v < i) := propext (by fit)
          simp only [e1, e2]
    · show (if 9 = 9 ∧ cap * u + v = (cap + 1) * i then 1 else τ3.word 9 (cap * u + v)) = _
      simp only [here u v hv, true_and]
      have := P.high u v hu hv
      rw [w9, this]; grind
    · show (if 10 = 10 ∧ cap * u + v = (cap + 1) * i then i else τ3.word 10 (cap * u + v)) = _
      simp only [here u v hv, true_and]
      have := P.row u v hu hv
      rw [w10, this]; grind
    · show (if 11 = 11 ∧ u = i then i else τ3.word 11 u) = u
      rw [w11]; split
      · omega
      · exact P.mate u (by fit)
  · show ∀ e < B.graph.length, τ1.word 1 e = _ ∧ τ1.word 2 e = _
    rw [s1.word 1 (by free), s1.word 2 (by free)]
    show ∀ e < B.graph.length, τ.word 1 e = _ ∧ τ.word 2 e = _
    rw [same.word 1 (by free), same.word 2 (by free)]; exact w12
  · exact (s1.word 3 (by free)).trans e3
  · exact s1.word 6 (by free)
  · exact s1.word 7 (by free)
  · exact s1.word 8 (by free)
  · exact s1.word 9 (by free)
  · exact s1.word 10 (by free)
  · exact s1.word 11 (by free)

end Blossom
end DecoderProof.IR.Named
