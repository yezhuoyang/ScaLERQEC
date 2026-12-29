import DecoderProof.ColorText
/-!
# Back along shortest paths

An edge is tight for the distances `f` if it is the last one on a shortest path (`Tight`).  Each node but the start has one (`Near.back`), so the edges of a
shortest path can be found from its end to its start.
-/
namespace DecoderProof.IR.Named
open Net Rows

namespace Board
variable {B : Board} [good : B.Good] {D p : Nat} {f w : Nat → Nat}

/-- Numbers that differ by at most the weights are nowhere above the weight of a path. -/
theorem Far.path {φ : Nat → Nat} (d : B.Far D p φ) (hp : p ≤ B.detectors) {q c o : Nat} (hq : q ≤ B.detectors) (w : B.Way p q c o) : φ q ≤ c := by
  by_cases l : c ≤ D
  · by_cases e : q = p
    · rw [e, d.zero]; exact Nat.zero_le _
    have N : B.Near D p (fun v => if v = p then 0 else if v = q then c else D) (fun v => if v = p then 0 else if v = q then o else 0) := by
      refine ⟨if_pos rfl, fun v _ => ?_, fun v _ lt => ?_⟩
      · split
        · exact Nat.zero_le _
        · split
          · exact l
          · exact Nat.le_refl _
      · by_cases a : v = p
        · subst a; rw [if_pos rfl, if_pos rfl]; exact .none
        · by_cases b : v = q
          · subst b; simp only [if_neg a, if_true]; exact w
          · rw [if_neg a, if_neg b] at lt; exact absurd lt (Nat.lt_irrefl _)
    have := N.above hp d q hq
    rwa [if_neg e, if_pos rfl] at this
  · exact Nat.le_trans (d.low q hq) (by omega)

/-- A set of edges without one of them. -/
theorem weight_without {x : Choice} {e : Nat} (he : e < B.graph.length) (h : x e = true) :
    (B.graph.weight fun i => x i ^^ only e i) + B.weight e = B.graph.weight x := by
  rw [← weight_only he, weight_length, weight_length, weight_length]
  show tot _ _ + tot _ _ = tot _ _
  rw [← tot_add]
  refine tot_congr fun i _ => ?_
  by_cases q : e = i
  · subst q; simp [only, h]
  · simp [only, q]

/-- The edge `e` goes from `v` to `b`, and it is the last one of a shortest path to `v`. -/
def Tight (B : Board) (f : Nat → Nat) (e v b : Nat) : Prop := B.Ends e v b ∧ f b < f v ∧ B.weight e = f v - f b

/-- **Each node that has been reached, but the start, has a tight edge**, if all weights are positive. -/
theorem Near.back (N : B.Near D p f w) (slow : B.Slow f) (pos : ∀ e < B.graph.length, 0 < B.weight e) (hp : p ≤ B.detectors) {v : Nat} (hv : v ≤ B.detectors)
    (ne : v ≠ p) (lt : f v < D) : ∃ e < B.graph.length, ∃ b, B.Tight f e v b := by
  obtain ⟨x, seen, weighs, _⟩ := N.real v hv lt
  have odd : B.net.sees x v = true := by rw [seen v hv, decide_eq_false (Ne.symm ne), decide_eq_true rfl]; rfl
  obtain ⟨e, he, t⟩ := par_true odd
  have he : e < B.graph.length := he
  have t : x e = true ∧ (decide (B.one e = v) ^^ decide (B.two e = v)) = true := Bool.and_eq_true_iff.1 t
  obtain ⟨b, ends⟩ : ∃ b, B.Ends e v b := by
    by_cases a : B.one e = v
    · exact ⟨B.two e, .inl ⟨a.symm, rfl⟩⟩
    · by_cases c : B.two e = v
      · exact ⟨B.one e, .inr ⟨c.symm, rfl⟩⟩
      · have := t.2; rw [decide_eq_false a, decide_eq_false c] at this; exact nomatch this
  have way : B.Way p b (B.graph.weight fun i => x i ^^ only e i) (B.graph.observables fun i => x i ^^ only e i) := by
    refine ⟨_, fun u hu => ?_, Nat.le_refl _, rfl⟩
    rw [sees_xor, seen u hu, sees_only he]
    show (_ ^^ (decide (B.one e = u) ^^ decide (B.two e = u))) = _
    rcases ends with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> generalize decide (p = u) = i <;> generalize decide (B.one e = u) = j <;>
      generalize decide (B.two e = u) = k <;> cases i <;> cases j <;> cases k <;> rfl
  have := (show B.Far D p f from ⟨N.root, N.low, slow⟩).path hp ends.le.2 way
  have := weight_without he t.1
  have := pos e he
  have s := slow e he
  have both : f b < f v ∧ B.weight e = f v - f b := by rcases ends with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> omega
  exact ⟨e, he, b, ends, both⟩

/-- How many nodes are nearer. -/
noncomputable def nearer (B : Board) (f : Nat → Nat) (v : Nat) : Nat := tally fun u : Fin (B.detectors + 1) => f u < f v

omit good in
theorem nearer_lt {a b : Nat} (ha : a ≤ B.detectors) (lt : f a < f b) : B.nearer f a < B.nearer f b :=
  tally_lt (a := ⟨a, by omega⟩) (fun _ h => Nat.lt_trans h lt) lt (Nat.lt_irrefl _)

omit good in
theorem nearer_le {a : Nat} (ha : a ≤ B.detectors) : B.nearer f a ≤ B.detectors := by
  have : B.nearer f a < tally fun _ : Fin (B.detectors + 1) => True := tally_lt (a := ⟨a, by omega⟩) (fun _ _ => trivial) trivial (Nat.lt_irrefl _)
  have := tally_all fun _ : Fin (B.detectors + 1) => True
  omega

end Board

variable {B : Board} {σ : State} {Q : State → Prop}

/-- **`for x < n`** where `n` does not change, with an invariant for each turn, which does not speak of the turns that are left. -/
theorem times {sure : Bool} {x n : Nat} {c : Val} {body : List Cmd} (I : Nat → State → Prop) (a : Nat) (val : ∀ τ, c.val B τ = n) (zero : σ.var x = 0) (first : I 0 σ)
    (enough : sure = true → n * (a + 1) ≤ σ.turns)
    (turn : ∀ j τ, j < n → But (.turns :: (seqs body).writes) σ τ → τ.var x = j → I j τ → (sure = true → a ≤ τ.turns) →
      wlp B sure (seqs body) (fun υ => υ.var x = j + 1 ∧ I (j + 1) υ ∧ (sure = true → τ.turns ≤ υ.turns + a)) τ)
    (last : ∀ τ, But (.turns :: (seqs body).writes) σ τ → I n τ → (sure = true → σ.turns ≤ τ.turns + n * (a + 1)) → Q τ)
    (keep : ∀ j τ t, I j τ → I j { τ with turns := t } := by exact fun _ _ _ h => h) :
    wlp B sure (.loop (.op .ltu (.var x) c) (seqs body)) Q σ := by
  have cond (τ : State) : (Val.op .ltu (.var x) c).val B τ = if τ.var x < n then 1 else 0 := by
    show (if τ.var x < c.val B τ then 1 else 0) = _
    rw [val]
  refine whiles_if (fun τ => ∃ j ≤ n, τ.var x = j ∧ I j τ ∧ (sure = true → σ.turns ≤ τ.turns + j * (a + 1))) ⟨0, Nat.zero_le _, zero, first, fun _ => by omega⟩
    (fun τ same ⟨j, le, eq, inv, left⟩ go => ?_) fun τ same ⟨j, le, eq, inv, left⟩ stop => ?_
  · rw [cond, yes, eq] at go
    have more : j * (a + 1) + (a + 1) ≤ n * (a + 1) := by
      have := Nat.mul_le_mul_right (a + 1) (show j + 1 ≤ n from go); rwa [Nat.add_mul, Nat.one_mul] at this
    refine ⟨fun s => by have := left s; have := enough s; omega, ?_⟩
    have same' : But (.turns :: (seqs body).writes) σ τ.tick := same.trans (But.rfl (l := .turns :: (seqs body).writes)).ticked (fun _ m => m) fun _ m => m
    refine wlp_mono (fun υ ⟨e, i, t⟩ => ⟨j + 1, go, e, i, fun s => ?_⟩) (turn j τ.tick go same' eq (keep _ _ _ inv) fun s => ?_)
    · have := left s; have := enough s
      show a ≤ τ.turns - 1; omega
    · have := t s; have := left s; have := enough s
      have t' : τ.tick.turns = τ.turns - 1 := rfl
      rw [Nat.add_mul, Nat.one_mul]; omega
  · rw [cond, no, eq] at stop
    have : j = n := by omega
    subst this
    exact last τ same inv left

namespace Blossom
variable [Limits]
omit [Limits] in
/-- What holds after a part holds after the same part with other names. -/
theorem Counted.renamed {sure : Bool} {n : Nat} {P Q : State → Prop} {p : List Cmd} (r : Renaming) (h : Counted B sure n P p Q) :
    Counted B sure n (fun σ => P (r.sees σ)) (p.map (Cmd.renamed r)) fun σ => Q (r.sees σ) := fun σ i enough => by
  have all : ∀ p : List Cmd, seqs (p.map (Cmd.renamed r)) = (seqs p).renamed r := by
    intro p
    induction p with
    | nil => rfl
    | cons a l ih => cases l with
      | nil => rfl
      | cons b l => exact congrArg (Cmd.seq (a.renamed r)) ih
  rw [all]; exact wlp_renamed (h (r.sees σ) i enough)
end Blossom

namespace Color
variable [Limits] [good : B.Good]
open Blossom

/-! ## The shortest paths again -/

/-- What the paths from a node cost at most. -/
def shorter (B : Board) : Nat := B.detectors + 1 + (B.detectors + 2) * (B.graph.length + 1)

theorem short_right {sure : Bool} {p : Nat} (suits : Suits B) (hp : p ≤ B.detectors) :
    Counted B sure (shorter B) (fun σ => σ.var 10 = p ∧ σ.var 11 = 0 ∧ Blossom.Ends B σ) short fun σ => B.Near long p (σ.word 4) (σ.word 5) ∧ B.Slow (σ.word 4) := by
  intro σ ⟨x10, zero, w12⟩ enough
  refine part (need := shorter B) (fun τ => B.Near long p (τ.word 4) (τ.word 5) ∧ B.Slow (τ.word 4)) (fun _ _ h => h) (fun n hn => ?_) enough fun τ _ h l => ⟨h, l⟩
  have := suits.detectors
  have sz : size = 4294967296 := rfl
  unfold shorter at hn ⊢
  simp only [short, paths.body, List.drop, List.take]
  refine step_seqs.2 (clear_right suits zero (by show _ ≤ n; fit) fun τ1 s1 c1 l1 => ?_)
  have l1 : n ≤ τ1.turns + (B.detectors + 1) := l1
  have x10 : τ1.var 10 = p := (s1.var 10 (by free)).trans x10
  have w12 : Blossom.Ends B τ1 := by unfold Blossom.Ends; rw [s1.word 1 (by free), s1.word 2 (by free)]; exact w12
  refine step_seqs.2 (step_check.2 ⟨?_, ?_⟩)
  · show (if τ1.var 10 < B.detectors + 1 then 1 else 0 : Nat) ≠ 0
    rw [yes]; fit
  refine step_seqs.2 (step_word.2 (step_seqs.2 (step_known.2 fun _ => step_seqs.2 (step_word.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_one.2 ?_)))))))))
  have w4 (v : Nat) : (put τ1.word 4 (τ1.var 10) 0) 4 v = if v = p then 0 else τ1.word 4 v := by simp [put, x10]
  refine rounds_right (D := long) (p := p) suits (Nat.le_refl _) hp rfl rfl w12 ⟨?_, fun v hv => ?_, fun v hv lt => ?_⟩ (fun v hv ne => ?_) (by show _ ≤ τ1.turns; fit)
    fun τ2 s2 N2 slow l2 => ⟨⟨N2, slow⟩, ?_⟩
  · exact (w4 p).trans (if_pos rfl)
  · show put τ1.word 4 (τ1.var 10) 0 4 v ≤ _
    rw [w4]
    split
    · exact Nat.zero_le _
    · rw [c1 v hv]; exact Nat.le_refl _
  · have lt : put τ1.word 4 (τ1.var 10) 0 4 v < long := lt
    rw [w4] at lt
    by_cases q : v = p
    · subst q
      have w5 : put τ1.word 5 (τ1.var 10) 0 5 v = 0 := by simp [put, x10]
      show B.Way v v (put τ1.word 4 (τ1.var 10) 0 4 v) (put τ1.word 5 (τ1.var 10) 0 5 v)
      rw [w4, w5, if_pos rfl]; exact .none
    · rw [if_neg q, c1 v hv] at lt; exact absurd lt (Nat.lt_irrefl _)
  · exact (w4 v).trans ((if_neg ne).trans (c1 v hv))
  · have l2 : τ1.turns ≤ τ2.turns + (B.detectors + 2) * (B.graph.length + 1) := l2
    show n ≤ _; fit

end Color
end DecoderProof.IR.Named
