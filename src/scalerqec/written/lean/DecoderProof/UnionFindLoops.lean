import DecoderProof.Netted
import DecoderProof.UnionFindText
/-!
# The loops of union-find that only fill arrays

For each of them, what it leaves in the arrays, and how many turns it takes: the ends of the edges (`ends_right`), a cluster for each node
(`clusters_right`), the detectors that fired (`fired_right`), how fast each edge grows and by how much all can (`rates_right`), the new
numbers of the nodes in a cluster that joins another one (`relabel_right`), and the detectors of an edge that is taken (`toggle_right`).
-/
namespace DecoderProof.IR.Named

namespace UnionFind
set_option linter.unusedSectionVars false
variable {B : Board} [good : B.Good] {σ : State} {Q : State → Prop}

theorem size_nodes : nodes.val B = B.detectors + 1 := rfl
theorem mod_small {a : Nat} (h : a < size) : a % size = a := Nat.mod_eq_of_lt h
theorem inside_ne {i : Val} : (Val.op .ltu i (.size nodes)).val B σ ≠ 0 ↔ i.val B σ ≤ B.detectors := by
  show (if i.val B σ < B.detectors + 1 then 1 else 0) ≠ 0 ↔ _
  split <;> simp <;> omega

/-- What is known of the graph. -/
structure Fits (B : Board) : Prop where
  edges : B.graph.length < size
  detectors : B.detectors + 2 < size
  pairs : B.Pairs
  light : ∀ e, 2 * B.weight e < size - 1


theorem xor_one {a b : Nat} : a ^^^ b < 1 ↔ a = b := by
  refine ⟨fun h => ?_, fun h => by rw [h, Nat.xor_self]; decide⟩
  have : a ^^^ b ^^^ b = b := by rw [Nat.lt_one_iff.1 h, Nat.zero_xor]
  rwa [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] at this
theorem xor_pos {a b : Nat} : 0 < a ^^^ b ↔ a ≠ b := by have := xor_one (a := a) (b := b); omega
theorem equal_ne {a b : Val} : (equal a b).val B σ ≠ 0 ↔ a.val B σ = b.val B σ := ltu_ne.trans xor_one
theorem equal_eq {a b : Val} : (equal a b).val B σ = 0 ↔ a.val B σ ≠ b.val B σ := by
  have := equal_ne (B := B) (σ := σ) (a := a) (b := b); omega
theorem differ_ne {a b : Val} : (differ a b).val B σ ≠ 0 ↔ a.val B σ ≠ b.val B σ := ltu_ne.trans xor_pos
theorem differ_eq {a b : Val} : (differ a b).val B σ = 0 ↔ a.val B σ = b.val B σ := by
  have := differ_ne (B := B) (σ := σ) (a := a) (b := b); omega

theorem both_ne {a b c d : Val} : (Val.op .and (equal a b) (differ c d)).val B σ ≠ 0 ↔ a.val B σ = b.val B σ ∧ c.val B σ ≠ d.val B σ := by
  show (if a.val B σ ^^^ b.val B σ < 1 then 1 else 0) &&& (if 0 < c.val B σ ^^^ d.val B σ then 1 else 0) ≠ 0 ↔ _
  simp only [xor_one, xor_pos]
  split <;> split <;> simp [*]
theorem both_eq {a b c d : Val} : (Val.op .and (equal a b) (differ c d)).val B σ = 0 ↔ ¬ (a.val B σ = b.val B σ ∧ c.val B σ ≠ d.val B σ) := by
  rw [← both_ne (B := B) (σ := σ), Classical.not_not]

-- These are not proved by `rfl` alone, so the kernel does not try to compute with words.
theorem eval_add {a b : Nat} : Op.eval .add a b = (a + b) % size := by cases a <;> rfl
theorem eval_sub {a b : Nat} : Op.eval .sub a b = (a + (size - b)) % size := by cases a <;> rfl
theorem eval_mul {a b : Nat} : Op.eval .mul a b = a * b % size := by cases a <;> rfl
theorem eval_and {a b : Nat} : Op.eval .and a b = a &&& b := by cases a <;> rfl
theorem eval_xor {a b : Nat} : Op.eval .xor a b = a ^^^ b := by cases a <;> rfl
theorem eval_srl {a b : Nat} : Op.eval .srl a b = a >>> (b % 32) := by cases a <;> rfl
theorem eval_ltu {a b : Nat} : Op.eval .ltu a b = if a < b then 1 else 0 := by cases a <;> rfl

section
variable {sure : Bool} {p q : Cmd} {x : Nat} {i v : Val}
-- `wlp`, one step after the other, also not by `rfl` alone
theorem wlp_skip : wlp B sure .skip Q σ ↔ Q σ := ⟨id, id⟩
theorem wlp_set : wlp B sure (.set x v) Q σ ↔ Q (σ.set x (v.val B σ)) := ⟨id, id⟩
theorem wlp_word : wlp B sure (.word x i v) Q σ ↔ Q (σ.setWord x (i.val B σ) (v.val B σ)) := ⟨id, id⟩
theorem wlp_bit {y z : Nat} : wlp B sure (.bit y z x i v) Q σ ↔ Q (σ.setBit x (i.val B σ) (v.val B σ % 2 == 1)) := ⟨id, id⟩
theorem wlp_seq : wlp B sure (.seq p q) Q σ ↔ wlp B sure p (wlp B sure q Q) σ := ⟨id, id⟩
theorem wlp_ite : wlp B sure (.ite v p q) Q σ ↔ (v.val B σ ≠ 0 → wlp B sure p Q σ) ∧ (v.val B σ = 0 → wlp B sure q Q σ) := ⟨id, id⟩
theorem wlp_check : wlp B true (.check v) Q σ ↔ v.val B σ ≠ 0 ∧ Q σ := ⟨fun h => ⟨h.1 rfl, h.2 (h.1 rfl)⟩, fun h => ⟨fun _ => h.1, fun _ => h.2⟩⟩
theorem wlp_known : wlp B sure (.known v) Q σ ↔ (v.val B σ ≠ 0 → Q σ) := ⟨id, id⟩
theorem wlp_ghost : wlp B sure (.ghost p) Q σ ↔ wlp B sure p Q σ := ⟨id, id⟩
theorem wlp_next : wlp B sure (next x) Q σ ↔ Q (σ.set x ((σ.var x + 1) % size)) := ⟨id, id⟩
theorem wlp_inside : wlp B true (inside i) Q σ ↔ i.val B σ ≤ B.detectors ∧ Q σ := wlp_check.trans (and_congr_left' inside_ne)
theorem wlp_surely : wlp B sure (surely i) Q σ ↔ (i.val B σ ≤ B.detectors → Q σ) := by
  unfold surely; rw [wlp_known, inside_ne]
end

/-- Write a program without loops as what is true of the state before it. -/
macro "straight" : tactic => `(tactic| simp only [through, wlp_skip, wlp_set, wlp_word, wlp_bit, wlp_seq, wlp_ite, wlp_check, wlp_known, wlp_ghost, wlp_next,
  wlp_inside, wlp_surely, ↓both_ne, ↓both_eq, ↓equal_ne, ↓equal_eq, ↓differ_ne, ↓differ_eq, ↓ltu_ne, ↓ltu_eq, State.set, State.setWord, State.setBit, State.tick, Val.val, Size.val, eval_add, eval_sub, eval_mul, eval_and, eval_xor, eval_srl, eval_ltu, put, write, forall_const, reduceCtorEq, Nat.reduceEqDiff,
  if_true, if_false, false_and, and_false, true_and, and_true])

/-- The most ends that an edge has. -/
def wide (B : Board) : Nat := (Size.longest false).val B

private theorem le_max {l : List Nat} : ∀ {a : Nat}, a ≤ l.foldl max a ∧ ∀ i ∈ l, i ≤ l.foldl max a := by
  induction l with
  | nil => exact fun {a} => ⟨Nat.le_refl a, fun _ h => nomatch h⟩
  | cons b l ih =>
    refine fun {a} => ⟨Nat.le_trans (Nat.le_max_left a b) (ih (a := max a b)).1, fun i h => ?_⟩
    rcases List.mem_cons.1 h with h | h
    · subst h; exact Nat.le_trans (Nat.le_max_right a i) (ih (a := max a i)).1
    · exact (ih (a := max a b)).2 i h

theorem ends_wide (B : Board) (e : Nat) : (B.ends e).length ≤ wide B := by
  by_cases h : e < B.graph.length
  · exact le_max.2 _ (List.mem_map.2 ⟨e, List.mem_range.2 h, rfl⟩)
  · have : B.ends e = [] := by unfold Board.ends; rw [List.getElem?_eq_none (Nat.not_lt.1 h)]; rfl
    rw [this]; exact Nat.zero_le _

theorem wide_le {k : Nat} (h : ∀ e < B.graph.length, (B.ends e).length ≤ k) : wide B ≤ k := by
  have (l : List Nat) (all : ∀ i ∈ l, i ≤ k) : ∀ a ≤ k, l.foldl max a ≤ k := by
    induction l with
    | nil => exact fun _ h => h
    | cons b l ih => exact fun a ha => ih (fun i hi => all i (.tail _ hi)) _ (Nat.max_le.2 ⟨ha, all b (.head _)⟩)
  refine this _ (fun i hi => ?_) 0 (Nat.zero_le _)
  obtain ⟨e, he, rfl⟩ := List.mem_map.1 hi
  exact h e (List.mem_range.1 he)

theorem ends_right (fits : Fits B) {rest : Nat} (zero : σ.var 3 = 0) (enough : rest + B.graph.length * (wide B + 1) ≤ σ.turns)
    (h : ∀ τ, But ends.writes σ τ → (∀ e < B.graph.length, τ.word 1 e = B.one e ∧ τ.word 2 e = B.two e) → rest ≤ τ.turns → Q τ) :
    wlp B true ends Q σ := by
  refine upto (n := B.graph.length) (fun k τ => ∀ e < k, τ.word 1 e = B.one e ∧ τ.word 2 e = B.two e) rest (wide B) rfl zero
    (fun _ h => nomatch h) enough (fun k τ hk _ eq inv left more => ?_) h
  have := fits.edges
  have := And.intro (fits.pairs k) (ends_wide B k)
  refine wlp_each (y := 5) (z := 6) ?_
  show through B true 4 _ _ (B.ends (τ.var 3)) _
  have o : B.one k = match B.ends k with | [a, _] => a | _ => B.detectors := rfl
  have t : B.two k = match B.ends k with | [a] | [_, a] => a | _ => B.detectors := rfl
  rw [eq]
  have old : ∀ e < k + 1, e ≠ k → τ.word 1 e = B.one e ∧ τ.word 2 e = B.two e := fun e he ne => inv e (by omega)
  revert this o t
  rcases B.ends k with _ | ⟨a, _ | ⟨b, _ | _⟩⟩ <;> intro few o t <;> simp only [List.length] at few
  case cons.cons.cons => omega
  all_goals
    straight
    simp only [eq]
  · refine ⟨mod_small (by omega), fun e he => ?_, by omega⟩
    by_cases p : e = k
    · subst p; simp [o, t]
    · simpa [p] using old e he p
  · refine ⟨by omega, mod_small (by omega), fun e he => ?_, by omega⟩
    by_cases p : e = k
    · subst p; simp [o, t]
    · simpa [p] using old e he p
  · refine ⟨by omega, by omega, mod_small (by omega), fun e he => ?_, by omega⟩
    by_cases p : e = k
    · subst p; simp [o, t]
    · simpa [p] using old e he p

theorem clusters_right (fits : Fits B) {rest : Nat} (zero : σ.var 7 = 0) (enough : rest + (B.detectors + 1) ≤ σ.turns)
    (h : ∀ τ, But clusters.writes σ τ → (∀ v ≤ B.detectors, τ.word 3 v = v) → rest ≤ τ.turns → Q τ) : wlp B true clusters Q σ := by
  refine upto (n := B.detectors + 1) (fun k τ => ∀ v < k, τ.word 3 v = v) rest 0 rfl zero (fun _ h => nomatch h) (by omega)
    (fun k τ hk _ eq inv left more => ?_) fun τ same inv => h τ same fun v hv => inv v (by omega)
  have := fits.detectors
  straight
  simp only [eq]
  refine ⟨mod_small (by omega), fun v hv => ?_, by omega⟩
  split
  · exact .symm ‹_›
  · exact inv v (by omega)

theorem tot_bits {m : Nat} {f : Nat → Bool} : tot m (fun i => (f i).toNat) ≤ m := by
  induction m with
  | zero => exact Nat.le_refl _
  | succ m ih => simp only [tot]; have := Bool.toNat_le (f m); omega

theorem degree_le {F : Choice} {v : Nat} : B.net.degree F v ≤ B.graph.length := tot_bits

theorem fired_right (fits : Fits B) {rest : Nat} (zero : σ.var 8 = 0) (none : σ.var 1 = 0) (rim : σ.word 4 B.detectors = 0)
    (enough : rest + B.detectors ≤ σ.turns)
    (h : ∀ τ, But fired.writes σ τ → (∀ v < B.detectors, τ.word 4 v = (σ.bit 0 v).toNat) → τ.word 4 B.detectors = 0 →
      τ.var 1 = tot B.detectors (fun v => (σ.bit 0 v).toNat) → rest ≤ τ.turns → Q τ) : wlp B true fired Q σ := by
  refine upto (n := B.detectors) (fun k τ => (∀ v < k, τ.word 4 v = (σ.bit 0 v).toNat) ∧ τ.word 4 B.detectors = 0 ∧
      τ.var 1 = tot k fun v => (σ.bit 0 v).toNat) rest 0 rfl zero ⟨fun _ h => (nomatch h), rim, none⟩ (by omega)
    (fun k τ hk same eq inv left more => ?_) fun τ same inv => h τ same inv.1 inv.2.1 inv.2.2
  have := fits.detectors
  have s := same.bit 0 (by decide)
  have := tot_bits (m := k + 1) (f := σ.bit 0)
  straight
  simp only [eq, s]

  refine ⟨by omega, mod_small (by omega), ⟨fun v hv => ?_, ?_, ?_⟩, by omega⟩
  · split
    · subst v; rfl
    · exact inv.1 v (by omega)
  · rw [if_neg (by omega)]; exact inv.2.1
  · rw [inv.2.2, tot]
    rw [tot] at this
    rw [mod_small (by omega), Nat.add_comm]

/-- How far an edge can grow until it is full. -/
def need (B : Board) (g r : Nat → Nat) (e : Nat) : Nat := (2 * B.weight e - g e) >>> (r e - 1)

theorem sub_small {a b : Nat} (le : b ≤ a) (h : a < size) : (a + (size - b)) % size = a - b := by
  rw [show a + (size - b) = a - b + size by omega, Nat.add_mod_right, mod_small (by omega)]

theorem rates_right (fits : Fits B) {c odd g r : Nat → Nat} {rest : Nat} (cl : ∀ v ≤ B.detectors, c v ≤ B.detectors)
    (few : ∀ k ≤ B.detectors, odd k ≤ 1) (full : ∀ e < B.graph.length, g e ≤ 2 * B.weight e)
    (rate : ∀ e, r e = if c (B.one e) = c (B.two e) then 0 else odd (c (B.one e)) + odd (c (B.two e)))
    (zero : σ.var 10 = 0) (most : σ.var 9 = size - 1) (w12 : ∀ e < B.graph.length, σ.word 1 e = B.one e ∧ σ.word 2 e = B.two e)
    (w3 : ∀ v ≤ B.detectors, σ.word 3 v = c v) (w4 : ∀ v ≤ B.detectors, σ.word 4 v = odd v) (w5 : ∀ e < B.graph.length, σ.word 5 e = g e)
    (enough : rest + B.graph.length ≤ σ.turns)
    (h : ∀ τ, But rates.writes σ τ → (∀ e < B.graph.length, τ.word 6 e = r e) → (∀ e < B.graph.length, r e ≠ 0 → τ.var 9 ≤ need B g r e) →
      (τ.var 9 = size - 1 ∨ ∃ e < B.graph.length, r e ≠ 0 ∧ τ.var 9 = need B g r e) → rest ≤ τ.turns → Q τ) : wlp B true rates Q σ := by
  refine upto (n := B.graph.length) (fun k τ => (∀ e < k, τ.word 6 e = r e) ∧ (∀ e < k, r e ≠ 0 → τ.var 9 ≤ need B g r e) ∧
      (τ.var 9 = size - 1 ∨ ∃ e < k, r e ≠ 0 ∧ τ.var 9 = need B g r e)) rest 0 rfl zero ⟨fun _ h => (nomatch h), fun _ h => (nomatch h), .inl most⟩
    (by omega) (fun k τ hk same eq inv left more => ?_) fun τ same inv => h τ same inv.1 inv.2.1 inv.2.2
  have := fits.edges
  have light := fits.light k
  have := full k hk
  have i₁ : B.one k ≤ B.detectors := good.one_le k
  have i₂ : B.two k ≤ B.detectors := good.two_le k
  have j₁ := few _ (cl _ i₁)
  have j₂ := few _ (cl _ i₂)
  have s₁ : τ.word 1 k = B.one k := by rw [same.word 1 (by decide)]; exact (w12 k hk).1
  have s₂ : τ.word 2 k = B.two k := by rw [same.word 2 (by decide)]; exact (w12 k hk).2
  have s₃ : ∀ v ≤ B.detectors, τ.word 3 v = c v := by rw [same.word 3 (by decide)]; exact w3
  have s₄ : ∀ v ≤ B.detectors, τ.word 4 v = odd v := by rw [same.word 4 (by decide)]; exact w4
  have s₅ : τ.word 5 k = g k := by rw [same.word 5 (by decide)]; exact w5 k hk
  have rk := rate k
  have step (x l : Nat) (hx : x = r k) (hl : l ≤ τ.var 9 ∧ (r k ≠ 0 → l ≤ need B g r k) ∧ (l = τ.var 9 ∨ r k ≠ 0 ∧ l = need B g r k)) :
      (k + 1) % size = k + 1 ∧ ((∀ e < k + 1, (if e = k then x else τ.word 6 e) = r e) ∧ (∀ e < k + 1, r e ≠ 0 → l ≤ need B g r e) ∧
        (l = size - 1 ∨ ∃ e < k + 1, r e ≠ 0 ∧ l = need B g r e)) ∧ left ≤ τ.turns - 1 := by
    refine ⟨mod_small (by omega), ⟨fun e he => ?_, fun e he o => ?_, ?_⟩, by omega⟩
    · split
      · rw [hx, ‹e = k›]
      · exact inv.1 e (by omega)
    · by_cases p : e = k
      · rw [p] at o ⊢; exact hl.2.1 o
      · exact Nat.le_trans hl.1 (inv.2.1 e (by omega) o)
    · rcases hl.2.2 with p | p
      · rcases inv.2.2 with q | ⟨e, he, q⟩
        · exact .inl (p.trans q)
        · exact .inr ⟨e, by omega, q.1, p.trans q.2⟩
      · exact .inr ⟨k, by omega, p⟩
  clear inv
  have two : 2 < size := by decide
  have twice : 2 * B.weight k % size = 2 * B.weight k := mod_small (by omega)
  have left' : (2 * B.weight k + (size - g k)) % size = 2 * B.weight k - g k := sub_small this (by omega)
  straight
  simp only [eq, s₁, s₂, s₃ _ i₁, s₃ _ i₂, s₄ _ (cl _ i₁), s₄ _ (cl _ i₂), s₅, twice, left']
  refine ⟨i₁, i₂, fun ne => ?_, fun same => ?_⟩
  · rw [if_neg ne] at rk
    rw [mod_small (show odd (c (B.one k)) + odd (c (B.two k)) < size by omega), ← rk]
    refine ⟨cl _ i₁, cl _ i₂, fun o => ?_, fun o => ?_⟩
    · have : (r k + (size - 1)) % size % 32 = r k - 1 := by
        rw [sub_small (by omega) (by omega)]; omega
      rw [this]
      exact ⟨fun lt => step _ _ rfl ⟨by unfold need at *; omega, fun _ => Nat.le_refl _, .inr ⟨o, rfl⟩⟩,
        fun le => step _ _ rfl ⟨Nat.le_refl _, fun _ => le, .inl rfl⟩⟩
    · exact step _ _ rfl ⟨Nat.le_refl _, fun h => absurd o h, .inl rfl⟩
  · rw [if_pos same] at rk
    exact ⟨fun h => absurd rfl h, step _ _ rk.symm ⟨Nat.le_refl _, fun h => absurd rk h, .inl rfl⟩⟩

theorem relabel_right (fits : Fits B) {c : Nat → Nat} {i j rest : Nat} (zero : σ.var 22 = 0) (from' : σ.var 20 = i) (to : σ.var 21 = j)
    (rim : c B.detectors ≠ i) (w3 : ∀ v ≤ B.detectors, σ.word 3 v = c v) (enough : rest + B.detectors ≤ σ.turns)
    (h : ∀ τ, But relabel.writes σ τ → (∀ v ≤ B.detectors, τ.word 3 v = if c v = i then j else c v) → rest ≤ τ.turns → Q τ) :
    wlp B true relabel Q σ := by
  refine upto (n := B.detectors) (fun k τ => ∀ v ≤ B.detectors, τ.word 3 v = if v < k ∧ c v = i then j else c v) rest 0 rfl zero
    (fun v hv => by rw [w3 v hv, if_neg (by omega)]) (by omega) (fun k τ hk same eq inv left more => ?_) fun τ same inv => h τ same fun v hv => ?_
  · have := fits.detectors
    have s₁ : τ.var 20 = i := (same.var 20 (by decide)).trans from'
    have s₂ : τ.var 21 = j := (same.var 21 (by decide)).trans to
    have old := inv k (by omega)
    rw [if_neg (by omega)] at old
    straight
    simp only [eq, s₁, s₂, old]
    refine ⟨by omega, fun p => fun _ => ⟨mod_small (by omega), fun v hv => ?_, by omega⟩, fun p => ⟨mod_small (by omega), fun v hv => ?_, by omega⟩⟩
    · by_cases q : v = k
      · rw [if_pos q, if_pos ⟨by omega, by rw [q, p]⟩]
      · rw [if_neg q, inv v hv]
        congr 1; exact propext ⟨fun h => ⟨by omega, h.2⟩, fun h => ⟨by omega, h.2⟩⟩
    · rw [inv v hv]
      by_cases q : v = k
      · rw [if_neg (by omega), if_neg fun h => p (by rw [← q]; exact h.2)]
      · congr 1; exact propext ⟨fun h => ⟨by omega, h.2⟩, fun h => ⟨by omega, h.2⟩⟩
  · rw [inv v hv]
    by_cases q : v = B.detectors
    · rw [if_neg (by omega), if_neg (by rw [q]; exact rim)]
    · congr 1; exact propext ⟨fun h => h.2, fun h => ⟨by omega, h⟩⟩

theorem isLeaf_right (inside : σ.var 30 ≤ B.detectors)
    (h : ∀ τ, But isLeaf.writes σ τ → (τ.var 46 ≠ 0 ↔ σ.var 30 < B.detectors ∧ σ.word 7 (σ.var 30) = 1) → Q τ) : wlp B true isLeaf Q σ := by
  suffices wlp B true isLeaf (fun τ => τ.var 46 ≠ 0 ↔ σ.var 30 < B.detectors ∧ σ.word 7 (σ.var 30) = 1) σ from
    wlp_mono (fun τ ⟨a, same⟩ => h τ same a) (wlp_frame this)
  unfold isLeaf
  straight
  by_cases p : σ.var 30 < B.detectors
  · simp only [if_pos p]
    refine ⟨fun _ => ⟨inside, ?_⟩, fun h => (nomatch h)⟩
    simp [p]
  · simp only [if_neg p]
    exact ⟨fun h => absurd rfl h, fun _ => ⟨fun h => absurd rfl h, fun h => absurd h.1 p⟩⟩

theorem toggles {b : Nat → Bool} {rest : Nat} {l : List Nat} (once : l.Nodup) : ∀ {σ : State}, rest + l.length ≤ σ.turns →
    (∀ v, (σ.bit 0 v ^^ l.contains v) = b v) →
    through B true 36 (.bit 43 44 0 (.var 36) (.op .xor (.bit 0 (.var 36)) (.num 1))) (fun τ => (∀ v, τ.bit 0 v = b v) ∧ rest ≤ τ.turns) l σ := by
  induction l with
  | nil => exact fun more h => ⟨fun v => by simpa using h v, more⟩
  | cons a l ih =>
    intro σ more h
    have ⟨out, once⟩ := List.nodup_cons.1 once
    rw [List.length_cons] at more
    refine ⟨fun _ => by omega, ih once (by show _ ≤ σ.turns - 1; omega) fun v => ?_⟩
    rw [← h v]
    simp only [State.setBit, State.set, State.tick, Val.val, put, write, eval_xor, if_true, true_and]
    by_cases p : v = a
    · subst p
      have : l.contains v = false := by simpa using out
      rw [if_pos rfl, this, List.contains_cons]
      cases σ.bit 0 v <;> simp
    · simp [p]

theorem toggle_right {e rest : Nat} (v32 : σ.var 32 = e) (enough : rest + wide B ≤ σ.turns)
    (h : ∀ τ, But toggle.writes σ τ → (∀ v, τ.bit 0 v = (σ.bit 0 v ^^ (B.ends e).contains v)) → rest ≤ τ.turns → Q τ) : wlp B true toggle Q σ := by
  refine wlp_mono (fun τ ⟨a, same⟩ => h τ same a.1 a.2) (wlp_frame (p := toggle)
    (Q := fun τ => (∀ v, τ.bit 0 v = (σ.bit 0 v ^^ (B.ends e).contains v)) ∧ rest ≤ τ.turns) (wlp_each (y := 37) (z := 38) ?_))
  show through B true 36 _ _ (B.ends (σ.var 32)) _
  rw [v32]
  exact toggles (good.nodup_ends e) (by have := ends_wide B e; omega) fun _ => rfl

end UnionFind
end DecoderProof.IR.Named
