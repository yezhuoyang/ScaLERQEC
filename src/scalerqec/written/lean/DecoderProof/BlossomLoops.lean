import DecoderProof.BlossomText
import DecoderProof.UnionFindLoops
import DecoderProof.RowsRise
import DecoderProof.Names
/-!
# The loops of the matching decoder that only fill arrays

For each of them, what it leaves in the arrays, in the words of `Rows.lean`, and how many turns it takes at most.
-/
namespace DecoderProof.IR.Named
variable {B : Board} {σ : State} {Q : State → Prop}

-- `wlp`, one step after the other, and the operations; not by `rfl` alone, so the kernel does not try to compute with words
theorem step_skip {sure : Bool} : wlp B sure .skip Q σ ↔ Q σ := ⟨id, id⟩
theorem step_set {sure : Bool} {x : Nat} {v : Val} : wlp B sure (.set x v) Q σ ↔ Q (σ.set x (v.val B σ)) := ⟨id, id⟩
theorem step_word {sure : Bool} {a : Nat} {i v : Val} : wlp B sure (.word a i v) Q σ ↔ Q (σ.setWord a (i.val B σ) (v.val B σ)) := ⟨id, id⟩
theorem step_bit {sure : Bool} {a y z : Nat} {i v : Val} : wlp B sure (.bit y z a i v) Q σ ↔ Q (σ.setBit a (i.val B σ) (v.val B σ % 2 == 1)) := ⟨id, id⟩
theorem step_seq {sure : Bool} {p q : Cmd} : wlp B sure (.seq p q) Q σ ↔ wlp B sure p (wlp B sure q Q) σ := ⟨id, id⟩
theorem step_ite {sure : Bool} {v : Val} {p q : Cmd} : wlp B sure (.ite v p q) Q σ ↔ (v.val B σ ≠ 0 → wlp B sure p Q σ) ∧ (v.val B σ = 0 → wlp B sure q Q σ) := ⟨id, id⟩
theorem step_check {v : Val} : wlp B true (.check v) Q σ ↔ v.val B σ ≠ 0 ∧ Q σ := ⟨fun h => ⟨h.1 rfl, h.2 (h.1 rfl)⟩, fun h => ⟨fun _ => h.1, fun _ => h.2⟩⟩
theorem step_check_if {sure : Bool} {v : Val} : wlp B sure (.check v) Q σ ↔ (sure = true → v.val B σ ≠ 0) ∧ (v.val B σ ≠ 0 → Q σ) := ⟨id, id⟩
theorem step_known {sure : Bool} {v : Val} : wlp B sure (.known v) Q σ ↔ (v.val B σ ≠ 0 → Q σ) := ⟨id, id⟩
theorem step_seqs {sure : Bool} {p q : Cmd} {l : List Cmd} : wlp B sure (seqs (p :: q :: l)) Q σ ↔ wlp B sure p (wlp B sure (seqs (q :: l)) Q) σ := ⟨id, id⟩
theorem step_one {sure : Bool} {p : Cmd} : wlp B sure (seqs [p]) Q σ ↔ wlp B sure p Q σ := ⟨id, id⟩

theorem op_add {a b : Nat} : Op.eval .add a b = (a + b) % size := by cases a <;> rfl
theorem op_sub {a b : Nat} : Op.eval .sub a b = (a + (size - b)) % size := by cases a <;> rfl
theorem op_mul {a b : Nat} : Op.eval .mul a b = a * b % size := by cases a <;> rfl
theorem op_and {a b : Nat} : Op.eval .and a b = a &&& b := by cases a <;> rfl
theorem op_or {a b : Nat} : Op.eval .or a b = a ||| b := by cases a <;> rfl
theorem op_xor {a b : Nat} : Op.eval .xor a b = a ^^^ b := by cases a <;> rfl
theorem op_srl {a b : Nat} : Op.eval .srl a b = a >>> (b % 32) := by cases a <;> rfl
theorem op_ltu {a b : Nat} : Op.eval .ltu a b = if a < b then 1 else 0 := by cases a <;> rfl

theorem is_same {a b : Nat} : a ^^^ b < 1 ↔ a = b := by
  refine ⟨fun h => ?_, fun h => by rw [h, Nat.xor_self]; decide⟩
  have : a ^^^ b ^^^ b = b := by rw [Nat.lt_one_iff.1 h, Nat.zero_xor]
  rwa [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] at this
theorem is_other {a b : Nat} : 0 < a ^^^ b ↔ a ≠ b := by have := is_same (a := a) (b := b); omega
theorem both {p q : Prop} [Decidable p] [Decidable q] : ((if p then 1 else 0) &&& (if q then 1 else 0) : Nat) = if p ∧ q then 1 else 0 := by
  by_cases p <;> by_cases q <;> simp [*]
theorem either {p q : Prop} [Decidable p] [Decidable q] : ((if p then 1 else 0) ||| (if q then 1 else 0) : Nat) = if p ∨ q then 1 else 0 := by
  by_cases p <;> by_cases q <;> simp [*]
theorem isnt {p : Prop} [Decidable p] : ((if p then 1 else 0) ^^^ 1 : Nat) = if p then 0 else 1 := by split <;> rfl
theorem isnt' {p : Prop} [Decidable p] : (if p then 0 else 1 : Nat) = if ¬ p then 1 else 0 := by split <;> simp [*]
theorem yes {p : Prop} [Decidable p] : ((if p then 1 else 0 : Nat) ≠ 0) ↔ p := by split <;> simp [*]
theorem no {p : Prop} [Decidable p] : ((if p then 1 else 0 : Nat) = 0) ↔ ¬ p := by split <;> simp [*]
theorem truth {p : Prop} [Decidable p] : (((if p then 1 else 0 : Nat) % 2 == 1) = true) ↔ p := by split <;> simp [*]

/-- A part of the program without loops as what is true of the state before it. -/
macro "run " d:ident : tactic => `(tactic| simp only [$d:ident, step_skip, step_set, step_word, step_bit, step_seq, step_ite, step_check, step_known, step_seqs, step_one,
  State.set, State.setWord, State.setBit, State.tick, Val.val, Size.val, op_add, op_sub, op_mul, op_and, op_or, op_xor, op_srl, op_ltu, put, write,
  is_same, is_other, both, either, isnt, isnt', yes, no, forall_const, reduceCtorEq, Nat.reduceEqDiff, if_true, if_false, false_and, and_false, true_and, and_true])

/-- The same without `sure`, where a check may fail. -/
macro "run_if " d:ident : tactic => `(tactic| simp only [$d:ident, step_skip, step_set, step_word, step_bit, step_seq, step_ite, step_check_if, step_known, step_seqs,
  step_one, State.set, State.setWord, State.setBit, State.tick, Val.val, Size.val, op_add, op_sub, op_mul, op_and, op_or, op_xor, op_srl, op_ltu, put, write,
  is_same, is_other, both, either, isnt, isnt', yes, no, forall_const, reduceCtorEq, Nat.reduceEqDiff, if_true, if_false, false_and, and_false, true_and, and_true])

/-- A list of commands in two parts. -/
theorem wlp_seqs {sure : Bool} : ∀ {p q : List Cmd} {Q : State → Prop} {σ : State}, wlp B sure (seqs (p ++ q)) Q σ ↔ wlp B sure (seqs p) (wlp B sure (seqs q) Q) σ
  | [], q, Q, σ => .rfl
  | [a], [], Q, σ => .rfl
  | [a], b :: q, Q, σ => .rfl
  | a :: b :: p, q, Q, σ => by
    show wlp B sure a (wlp B sure (seqs ((b :: p) ++ q)) Q) σ ↔ wlp B sure a (wlp B sure (seqs (b :: p)) (wlp B sure (seqs q) Q)) σ
    rw [show wlp B sure (seqs ((b :: p) ++ q)) Q = wlp B sure (seqs (b :: p)) (wlp B sure (seqs q) Q) from funext fun _ => propext wlp_seqs]

/-- While a part runs, the names that it does not write keep their values. -/
theorem wlp_part {sure : Bool} {p : Cmd} (h : wlp B sure p (fun τ => But p.writes σ τ → Q τ) σ) : wlp B sure p Q σ :=
  wlp_mono (fun _ h => h.1 h.2) (wlp_frame h)

theorem wlp_last {sure : Bool} {p : Cmd} : ∀ {l : List Cmd} {Q : State → Prop} {σ : State},
    wlp B sure (seqs l) (wlp B sure p Q) σ → wlp B sure (seqs (l ++ [p])) Q σ
  | [], _, _, h => h
  | [_], _, _, h => h
  | b :: a :: l, _, _, h => wlp_mono (p := b) (fun _ => wlp_last (l := a :: l)) h

theorem writes_last {p : Cmd} : ∀ {l : List Cmd}, ∀ n ∈ (seqs l).writes, n ∈ (seqs (l ++ [p])).writes
  | [], _, h => nomatch h
  | [_], _, h => List.mem_append_left _ h
  | b :: a :: l, n, h => by
    rcases List.mem_append.1 (show n ∈ b.writes ++ (seqs (a :: l)).writes from h) with h | h
    · exact List.mem_append_left _ h
    · exact List.mem_append_right _ (writes_last (l := a :: l) n h)

/-- `whiles` also without `sure`. -/
theorem whiles_if {sure : Bool} {c : Val} {p : Cmd} (I : State → Prop) (first : I σ)
    (turn : ∀ τ, But (.turns :: p.writes) σ τ → I τ → c.val B τ ≠ 0 → (sure = true → 0 < τ.turns) ∧ wlp B sure p I τ.tick)
    (last : ∀ τ, But (.turns :: p.writes) σ τ → I τ → c.val B τ = 0 → Q τ) : wlp B sure (.loop c p) Q σ := by
  refine ⟨fun τ => But (.turns :: p.writes) σ τ ∧ I τ, ⟨.rfl, first⟩, fun τ ⟨same, inv⟩ => ⟨fun go => ?_, last τ same inv⟩⟩
  have body := turn τ same inv go
  refine ⟨body.1, wlp_mono (fun υ h => ⟨?_, h.1⟩) (wlp_frame body.2)⟩
  have t : But (.turns :: p.writes) τ τ.tick := But.rfl.ticked
  exact same.trans (t.trans h.2 (fun _ m => m) fun _ m => .tail _ m) (fun _ m => m) fun _ m => m

/-- **`for x < k max K`**, with an invariant for each number, which speaks neither of this number nor of the turns.  Each turn needs at most `a` turns
of other loops.  Without `sure` the turns do not matter, and a check may fail. -/
theorem fors_if {sure : Bool} {x lim cnt K k : Nat} {body : List Cmd} (I : Nat → State → Prop) (a : Nat) (zero : σ.var x = 0) (to : σ.var lim = k) (has : σ.var cnt = K)
    (le : k ≤ K) (small : K < size) (enough : sure = true → k * (a + 1) ≤ σ.turns) (first : I 0 σ)
    (turn : ∀ j τ, j < k → But (upTo x lim cnt body).writes σ τ → τ.var x = j → I j τ → (sure = true → a ≤ τ.turns) →
      wlp B sure (seqs body) (fun υ => I (j + 1) υ ∧ (sure = true → τ.turns ≤ υ.turns + a)) τ)
    (last : ∀ τ, But (upTo x lim cnt body).writes σ τ → I k τ → (sure = true → σ.turns ≤ τ.turns + k * (a + 1)) → Q τ)
    (fix : ∀ n ∈ [x, lim, cnt], Name.var n ∉ (seqs body).writes := by names) (apart : x ≠ cnt ∧ x ≠ lim ∧ cnt ≠ lim := by decide)
    (keep : ∀ j τ t v, I j τ → I j ({ τ with turns := t }.set cnt v) := by exact fun _ _ _ _ h => h)
    (keep' : ∀ j τ v, I j τ → I j (τ.set x v) := by exact fun _ _ _ h => h) :
    wlp B sure (upTo x lim cnt body) Q σ := by
  have cond (τ : State) : (Val.op .ltu (.var x) (.var lim)).val B τ = if τ.var x < τ.var lim then 1 else 0 := rfl
  refine whiles_if (fun τ => τ.var lim = k ∧ ∃ j ≤ k, τ.var x = j ∧ I j τ ∧ τ.var cnt + j = K ∧ (sure = true → σ.turns ≤ τ.turns + j * (a + 1) ∧ k * (a + 1) ≤ τ.turns + j * (a + 1)))
    ⟨to, 0, Nat.zero_le _, zero, first, by omega, fun s => ⟨by omega, by have := enough s; omega⟩⟩ (fun τ same ⟨lims, j, le', eq, inv, cnts, left⟩ go => ?_)
    fun τ same ⟨lims, j, le', eq, inv, cnts, left⟩ stop => ?_
  · rw [cond, yes, eq, lims] at go
    have more : k * (a + 1) ≥ j * (a + 1) + (a + 1) := by
      have := Nat.mul_le_mul_right (a + 1) (show j + 1 ≤ k from go); rw [Nat.add_mul, Nat.one_mul] at this; exact this
    refine ⟨fun s => by have := left s; omega, ?_⟩
    let υ : State := { τ with turns := τ.turns - 1 }.set cnt (τ.var cnt - 1)
    have step : wlp B sure (seqs (body ++ [.set x (.op .add (.var x) (.num 1))]))
        (fun τ => τ.var lim = k ∧ ∃ j ≤ k, τ.var x = j ∧ I j τ ∧ τ.var cnt + j = K ∧ (sure = true → σ.turns ≤ τ.turns + j * (a + 1) ∧ k * (a + 1) ≤ τ.turns + j * (a + 1))) υ := by
      have xυ : υ.var x = j := (if_neg apart.1).trans eq
      have lυ : υ.var lim = k := (if_neg (Ne.symm apart.2.2)).trans lims
      have cυ : υ.var cnt = τ.var cnt - 1 := if_pos rfl
      have tυ : υ.turns = τ.turns - 1 := rfl
      refine wlp_last (wlp_mono (fun ω h => ?_) (wlp_frame (turn j υ go ?_ xυ (keep _ _ _ _ inv) fun s => by have := left s; omega)))
      · have x' := h.2.var x (fix x (.head _))
        have l' := h.2.var lim (fix lim (.tail _ (.head _)))
        have c' := h.2.var cnt (fix cnt (.tail _ (.tail _ (.head _))))
        have val : (Val.op .add (.var x) (.num 1)).val B ω = j + 1 := by
          show Op.eval .add (ω.var x) 1 = _
          rw [op_add, x', xυ]; exact Nat.mod_eq_of_lt (by omega)
        have t := h.1.2
        refine (show ∀ {v : Val} {R : State → Prop}, R (ω.set x (v.val B ω)) → wlp B sure (.set x v) R ω from fun h => h) ⟨(if_neg (Ne.symm apart.2.1)).trans (l'.trans lυ), j + 1, go, ?_, keep' _ _ _ h.1.1, ?_, fun s => ?_⟩
        · exact (if_pos rfl).trans val
        · show write _ _ _ _ + _ = _
          rw [show write ω.var x _ cnt = ω.var cnt from if_neg (Ne.symm apart.1), c', cυ]; omega
        · have := t s; have := left s
          show _ ≤ ω.turns + _ ∧ _ ≤ ω.turns + _
          rw [Nat.add_mul, Nat.one_mul]; omega
      · refine same.trans (l' := (upTo x lim cnt body).writes) ⟨fun y o => ?_, fun _ _ => rfl, fun _ _ => rfl, rfl, fun o => absurd (.head _) o⟩ (fun _ m => m)
          fun _ m => m
        refine if_neg fun e => o ?_
        subst e; exact .tail _ (.head _)
    refine ⟨fun _ => show τ.var cnt ≠ 0 by omega, fun _ => ?_⟩
    show wlp B sure (seqs (body ++ [.set x (.op .add (.var x) (.num 1))])) _ (τ.tick.set cnt ((Val.op .sub (.var cnt) (.num 1)).val B τ.tick))
    have : (Val.op .sub (.var cnt) (.num 1)).val B τ.tick = τ.var cnt - 1 := by
      show Op.eval .sub (τ.var cnt) 1 = _
      rw [op_sub, show τ.var cnt + (size - 1) = (τ.var cnt - 1) + size by have : 0 < size := by decide
                                                                          omega, Nat.add_mod_right]
      exact Nat.mod_eq_of_lt (by omega)
    rw [this]; exact step
  · rw [cond] at stop
    have : j = k := by
      have : ¬ τ.var x < τ.var lim := fun lt => by rw [if_pos lt] at stop; cases stop
      omega
    subst this
    exact last τ same inv fun s => (left s).1

theorem fors {x lim cnt K k : Nat} {body : List Cmd} (I : Nat → State → Prop) (a : Nat) (zero : σ.var x = 0) (to : σ.var lim = k) (has : σ.var cnt = K)
    (le : k ≤ K) (small : K < size) (enough : k * (a + 1) ≤ σ.turns) (first : I 0 σ)
    (turn : ∀ j τ, j < k → But (upTo x lim cnt body).writes σ τ → τ.var x = j → I j τ → a ≤ τ.turns →
      wlp B true (seqs body) (fun υ => I (j + 1) υ ∧ τ.turns ≤ υ.turns + a) τ)
    (last : ∀ τ, But (upTo x lim cnt body).writes σ τ → I k τ → σ.turns ≤ τ.turns + k * (a + 1) → Q τ)
    (fix : ∀ n ∈ [x, lim, cnt], Name.var n ∉ (seqs body).writes := by names) (apart : x ≠ cnt ∧ x ≠ lim ∧ cnt ≠ lim := by decide)
    (keep : ∀ j τ t v, I j τ → I j ({ τ with turns := t }.set cnt v) := by exact fun _ _ _ _ h => h)
    (keep' : ∀ j τ v, I j τ → I j (τ.set x v) := by exact fun _ _ _ h => h) :
    wlp B true (upTo x lim cnt body) Q σ :=
  fors_if I a zero to has le small (fun _ => enough) first (fun j τ hj same eq inv left => wlp_mono (fun _ h => ⟨h.1, fun _ => h.2⟩) (turn j τ hj same eq inv (left rfl)))
    (fun τ same inv left => last τ same inv (left rfl)) fix apart keep keep'

/-- The same rule, where the turns of the body do not need the same bound each time: `n` is what the other loops may still take together, and each
turn pays its part of it. -/
theorem fors_pay {x lim cnt K k : Nat} {body : List Cmd} (I : Nat → Nat → State → Prop) (N : Nat) (zero : σ.var x = 0) (to : σ.var lim = k) (has : σ.var cnt = K)
    (le : k ≤ K) (small : K < size) (enough : N + k ≤ σ.turns) (first : I 0 N σ)
    (turn : ∀ j n τ, j < k → But (upTo x lim cnt body).writes σ τ → τ.var x = j → I j n τ → n ≤ τ.turns →
      wlp B true (seqs body) (fun υ => ∃ m, I (j + 1) m υ ∧ τ.turns + m ≤ υ.turns + n) τ)
    (last : ∀ n τ, But (upTo x lim cnt body).writes σ τ → I k n τ → σ.turns + n ≤ τ.turns + N + k → Q τ)
    (fix : ∀ n ∈ [x, lim, cnt], Name.var n ∉ (seqs body).writes := by names) (apart : x ≠ cnt ∧ x ≠ lim ∧ cnt ≠ lim := by decide)
    (keep : ∀ j n τ t v, I j n τ → I j n ({ τ with turns := t }.set cnt v) := by exact fun _ _ _ _ _ h => h)
    (keep' : ∀ j n τ v, I j n τ → I j n (τ.set x v) := by exact fun _ _ _ _ h => h) :
    wlp B true (upTo x lim cnt body) Q σ := by
  have cond (τ : State) : (Val.op .ltu (.var x) (.var lim)).val B τ = if τ.var x < τ.var lim then 1 else 0 := rfl
  refine whiles_if (fun τ => τ.var lim = k ∧ ∃ j ≤ k, ∃ n, τ.var x = j ∧ I j n τ ∧ τ.var cnt + j = K ∧ σ.turns + n ≤ τ.turns + N + j)
    ⟨to, 0, Nat.zero_le _, N, zero, first, by omega, by omega⟩ (fun τ same ⟨lims, j, le', n, eq, inv, cnts, left⟩ go => ?_)
    fun τ same ⟨lims, j, le', n, eq, inv, cnts, left⟩ stop => ?_
  · rw [cond, yes, eq, lims] at go
    refine ⟨fun _ => by omega, ?_⟩
    let υ : State := { τ with turns := τ.turns - 1 }.set cnt (τ.var cnt - 1)
    have step : wlp B true (seqs (body ++ [.set x (.op .add (.var x) (.num 1))]))
        (fun τ => τ.var lim = k ∧ ∃ j ≤ k, ∃ n, τ.var x = j ∧ I j n τ ∧ τ.var cnt + j = K ∧ σ.turns + n ≤ τ.turns + N + j) υ := by
      have xυ : υ.var x = j := (if_neg apart.1).trans eq
      have lυ : υ.var lim = k := (if_neg (Ne.symm apart.2.2)).trans lims
      have cυ : υ.var cnt = τ.var cnt - 1 := if_pos rfl
      have tυ : υ.turns = τ.turns - 1 := rfl
      refine wlp_last (wlp_mono (fun ω h => ?_) (wlp_frame (turn j n υ go ?_ xυ (keep _ _ _ _ _ inv) (by omega))))
      · have x' := h.2.var x (fix x (.head _))
        have l' := h.2.var lim (fix lim (.tail _ (.head _)))
        have c' := h.2.var cnt (fix cnt (.tail _ (.tail _ (.head _))))
        have val : (Val.op .add (.var x) (.num 1)).val B ω = j + 1 := by
          show Op.eval .add (ω.var x) 1 = _
          rw [op_add, x', xυ]; exact Nat.mod_eq_of_lt (by omega)
        obtain ⟨m, inv', t⟩ := h.1
        refine (show ∀ {v : Val} {R : State → Prop}, R (ω.set x (v.val B ω)) → wlp B true (.set x v) R ω from fun h => h)
          ⟨(if_neg (Ne.symm apart.2.1)).trans (l'.trans lυ), j + 1, go, m, ?_, keep' _ _ _ _ inv', ?_, ?_⟩
        · exact (if_pos rfl).trans val
        · show write _ _ _ _ + _ = _
          rw [show write ω.var x _ cnt = ω.var cnt from if_neg (Ne.symm apart.1), c', cυ]; omega
        · show _ ≤ ω.turns + _ + _
          omega
      · refine same.trans (l' := (upTo x lim cnt body).writes) ⟨fun y o => ?_, fun _ _ => rfl, fun _ _ => rfl, rfl, fun o => absurd (.head _) o⟩ (fun _ m => m)
          fun _ m => m
        refine if_neg fun e => o ?_
        subst e; exact .tail _ (.head _)
    refine ⟨fun _ => show τ.var cnt ≠ 0 by omega, fun _ => ?_⟩
    show wlp B true (seqs (body ++ [.set x (.op .add (.var x) (.num 1))])) _ (τ.tick.set cnt ((Val.op .sub (.var cnt) (.num 1)).val B τ.tick))
    have : (Val.op .sub (.var cnt) (.num 1)).val B τ.tick = τ.var cnt - 1 := by
      show Op.eval .sub (τ.var cnt) 1 = _
      rw [op_sub, show τ.var cnt + (size - 1) = (τ.var cnt - 1) + size by have : 0 < size := by decide
                                                                          omega, Nat.add_mod_right]
      exact Nat.mod_eq_of_lt (by omega)
    rw [this]; exact step
  · rw [cond] at stop
    have : j = k := by
      have : ¬ τ.var x < τ.var lim := fun lt => by rw [if_pos lt] at stop; cases stop
      omega
    subst this
    exact last n τ same inv left

namespace Blossom
variable [Limits]

/-! ## Pairs of nodes as numbers -/

theorem bounds : 0 < cap ∧ cap % 2 = 0 ∧ cap < 65536 ∧ long ≤ 1073741824 ∧ cap * cap < 4294967296 ∧ 4 * (cap * long) + 2 * long < 4294967296 := by
  have a := Limits.some_cap; have b := Limits.cells; have c := Limits.heights
  refine ⟨a, Limits.even_cap, Nat.lt_of_not_le fun h => ?_, ?_, b, c⟩
  · have := Nat.mul_le_mul h h; omega
  · have := Nat.mul_le_mul_right long (show 1 ≤ cap from a); omega

theorem cap_size : cap < size := by have := bounds; rw [show size = 4294967296 from rfl]; omega

theorem line_le {u : Nat} (h : u < cap) : cap * u + cap ≤ cap * cap := Nat.mul_le_mul_left cap h
theorem cell_lt {u y : Nat} (h : u < cap) (l : y < cap) : cap * u + y < cap * cap := by have := line_le h; omega
theorem cell_low {u y : Nat} (h : u < cap) (l : y < cap) : cap * u + y < 4294967296 := Nat.lt_trans (cell_lt h l) Limits.cells
theorem line_low {u : Nat} (h : u < cap) : cap * u < 4294967296 := by have := line_le h; have := bounds; omega
theorem diagonal {i : Nat} : (cap + 1) * i = cap * i + i := by rw [Nat.add_mul, Nat.one_mul]
theorem diagonal_lt {i : Nat} (h : i < cap) : (cap + 1) * i < cap * cap := by rw [diagonal]; exact cell_lt h h
theorem diagonal_low {i : Nat} (h : i < cap) : (cap + 1) * i < 4294967296 := Nat.lt_trans (diagonal_lt h) Limits.cells

/-- Two pairs have one number only if they are the same. -/
theorem cell_eq {u v x y : Nat} (hx : x < cap) (hy : y < cap) : (cap * u + x = cap * v + y) = (u = v ∧ x = y) := propext <| by
  refine ⟨fun h => ?_, fun h => by rw [h.1, h.2]⟩
  rcases Nat.lt_trichotomy u v with l | l | l
  · have := Nat.mul_le_mul_left cap (show u + 1 ≤ v from l); rw [Nat.mul_add] at this; omega
  · subst l; exact ⟨rfl, by omega⟩
  · have := Nat.mul_le_mul_left cap (show v + 1 ≤ u from l); rw [Nat.mul_add] at this; omega

/-- `omega`, which also knows that the pairs of nodes have numbers below `cap * cap`, and that all of them are words. -/
macro "fit" : tactic => `(tactic|
  first
  | omega
  | exact cap_size
  | exact cell_lt (by omega) (by omega)
  | exact cell_low (by omega) (by omega)
  | exact line_low (by omega)
  | exact diagonal_lt (by omega)
  | exact diagonal_low (by omega)
  | (have := bounds; omega))

/-- Which pairs are the same. -/
macro "grid" : tactic => `(tactic| try simp (disch := fit) only [cell_eq])

macro "free" : tactic => `(tactic| first | names | fit)

/-- Words that are small enough are numbers. -/
macro "small" : tactic => `(tactic| simp (disch := first | assumption | fit) only [show size = 4294967296 from rfl, Nat.mod_eq_of_lt])

/-! ## The start of a search -/

theorem copy_right {k r v : Nat} (hk : k ≤ cap) (hr : r < k) (hv : v < k) (zero : σ.var 37 = 0) (to : σ.var 38 = k) (has : σ.var 39 = cap) (vr : σ.var 30 = r)
    (vv : σ.var 33 = v) (enough : k ≤ σ.turns)
    (h : ∀ τ, But copy.writes σ τ → (∀ u y, y < cap → τ.word 10 (cap * u + y) = if u = v ∧ y < k ∧ σ.word 9 (cap * r + y) = 0 then σ.word 11 y else
      σ.word 10 (cap * u + y)) → σ.turns ≤ τ.turns + k → Q τ) : wlp B true copy Q σ := by
  refine fors (fun j τ => ∀ u y, y < cap → τ.word 10 (cap * u + y) = if u = v ∧ y < j ∧ σ.word 9 (cap * r + y) = 0 then σ.word 11 y else σ.word 10 (cap * u + y)) 0
    zero to has hk (by free) (by fit) (fun u y _ => by simp) (fun j τ hj same eq inv _ => ?_) fun τ same inv left => h τ same inv (by fit)
  have e1 := (same.var 30 (by free)).trans vr
  have e2 := (same.var 33 (by free)).trans vv
  have e3 := same.word 9 (by free)
  have e4 := same.word 11 (by free)
  run copy.body
  simp only [e1, e2, e3, e4, eq]
  small
  refine ⟨by fit, fun z => ⟨by fit, by fit, fun u y hy => ?_, by fit⟩, fun z => ⟨fun u y hy => ?_, by fit⟩⟩
  · have := inv u y hy; grid; grind
  · have := inv u y hy; grid; grind

theorem restart_right {k r : Nat} (hk : k ≤ cap) (hr : r < k) (zero : σ.var 33 = 0) (to : σ.var 34 = k) (has : σ.var 35 = cap) (vr : σ.var 30 = r)
    (vk : σ.var 5 = k) (enough : k * (k + 1) ≤ σ.turns)
    (h : ∀ τ, But restart.writes σ τ → (∀ x < k, τ.word 12 x = if 0 < σ.word 9 (cap * r + x) then r + 2 else 0) →
      (∀ u y, y < cap → τ.word 10 (cap * u + y) = if u < k ∧ 0 < σ.word 9 (cap * r + u) ∧ y < k ∧ σ.word 9 (cap * r + y) = 0 then σ.word 11 y else
        σ.word 10 (cap * u + y)) → σ.turns ≤ τ.turns + k * (k + 1) → Q τ) : wlp B true restart Q σ := by
  refine fors (fun j τ => (∀ x < j, τ.word 12 x = if 0 < σ.word 9 (cap * r + x) then r + 2 else 0) ∧ ∀ u y, y < cap → τ.word 10 (cap * u + y) =
      if u < j ∧ 0 < σ.word 9 (cap * r + u) ∧ y < k ∧ σ.word 9 (cap * r + y) = 0 then σ.word 11 y else σ.word 10 (cap * u + y)) k
    zero to has hk (by free) enough ⟨by simp, by simp⟩ (fun j τ hj same eq ⟨i1, i2⟩ more => ?_) fun τ same inv left => h τ same inv.1 inv.2 left
  have e1 := (same.var 30 (by free)).trans vr
  have e2 := (same.var 5 (by free)).trans vk
  have e3 := same.word 9 (by free)
  have e4 := same.word 11 (by free)
  run restart.body
  simp only [e1, e2, e3, eq]
  small
  refine ⟨by fit, by fit, fun z _ => ?_, fun z => ⟨⟨fun x hx => ?_, fun u y hy => ?_⟩, by fit⟩⟩
  · refine copy_right hk hr hj rfl rfl rfl e1 eq more fun υ same' c1 left => ⟨⟨fun x hx => ?_, fun u y hy => ?_⟩, left⟩
    · rw [same'.word 12 (by free)]
      have := i1 x
      simp only [put]; grind
    · have := i2 u y hy; have := c1 u y hy
      simp only [put, Nat.reduceEqDiff, false_and, if_false, e3, e4] at this; grind
  · have := i1 x; grid; grind
  · have := i2 u y hy; grid; grind

/-! ## How far the heights can change -/

/-- Half of the slack if both nodes are outer. -/
def half (C m : Nat → Nat) (u v : Nat) : Nat := C (cap * u + v) >>> if 1 < m v then 1 else 0

/-- `t` is the least change so far.  `I` and `O` are the pairs that have been looked at: is it a pair in an inner blossom, and does it leave an outer one? -/
structure Scanned (H C m : Nat → Nat) (k : Nat) (I O : Nat → Nat → Prop) (t a b o : Nat) : Prop where
  low : t ≤ 4294967295
  flag : o = 0 ∨ o = 1
  inner : ∀ u v, u < k → v < k → I u v → u ≠ v → m u = 1 → 0 < H (cap * u + v) → t ≤ H (cap * u + v) ∧ (o = 0 → t < H (cap * u + v))
  outer : ∀ u v, u < k → v < k → O u v → 1 < m u → m v ≠ 1 → m v ≠ m u → t ≤ half C m u v
  opens : o = 1 → ∃ u v, u < k ∧ v < k ∧ u ≠ v ∧ m u = 1 ∧ 0 < H (cap * u + v) ∧ H (cap * u + v) = t
  tight : o = 0 → t < 4294967295 → a < k ∧ b < k ∧ 1 < m a ∧ m b ≠ 1 ∧ m b ≠ m a ∧ half C m a b = t

variable {H C m : Nat → Nat} {k t a b o : Nat} {I O I' O' : Nat → Nat → Prop}

theorem Scanned.weak (S : Scanned H C m k I O t a b o) (i : ∀ u v, u < k → v < k → I' u v → I u v) (j : ∀ u v, u < k → v < k → O' u v → O u v) :
    Scanned H C m k I' O' t a b o :=
  ⟨S.low, S.flag, fun u v hu hv q => S.inner u v hu hv (i u v hu hv q), fun u v hu hv q => S.outer u v hu hv (j u v hu hv q), S.opens, S.tight⟩

theorem Scanned.sink (S : Scanned H C m k I O t a b o) {u v : Nat} (hu : u < k) (hv : v < k) (c : m u = 1 ∧ u ≠ v ∧ 0 < H (cap * u + v) ∧ H (cap * u + v) ≤ t) :
    Scanned H C m k (fun x y => I x y ∨ (x = u ∧ y = v)) O (H (cap * u + v)) a b 1 := by
  have := S.low
  refine ⟨by fit, .inr rfl, fun x y hx hy q ne one pos => ⟨?_, by simp⟩, fun x y hx hy q => ?_, fun _ => ⟨u, v, hu, hv, c.2.1, c.1, c.2.2.1, rfl⟩, by simp⟩
  · rcases q with q | ⟨rfl, rfl⟩
    · have := S.inner x y hx hy q ne one pos; fit
    · exact Nat.le_refl _
  · have := S.outer x y hx hy q; grid; grind

theorem Scanned.still (S : Scanned H C m k I O t a b o) {u v : Nat} (c : ¬ (m u = 1 ∧ u ≠ v ∧ 0 < H (cap * u + v) ∧ H (cap * u + v) ≤ t)) :
    Scanned H C m k (fun x y => I x y ∨ (x = u ∧ y = v)) O t a b o := by
  refine ⟨S.low, S.flag, fun x y hx hy q ne one pos => ?_, S.outer, S.opens, S.tight⟩
  rcases q with q | ⟨rfl, rfl⟩
  · exact S.inner x y hx hy q ne one pos
  · have : ¬ H (cap * x + y) ≤ t := fun l => c ⟨one, ne, pos, l⟩
    omega

theorem Scanned.near (S : Scanned H C m k I O t a b o) {u v : Nat} (hu : u < k) (hv : v < k) (c : 1 < m u ∧ m v ≠ 1 ∧ m v ≠ m u) (l : half C m u v < t) :
    Scanned H C m k I (fun x y => O x y ∨ (x = u ∧ y = v)) (half C m u v) u v 0 := by
  have := S.low
  refine ⟨by fit, .inl rfl, fun x y hx hy q ne one pos => ?_, fun x y hx hy q => ?_, by simp, fun _ _ => ⟨hu, hv, c.1, c.2.1, c.2.2, rfl⟩⟩
  · have := S.inner x y hx hy q ne one pos; fit
  · rcases q with q | ⟨rfl, rfl⟩
    · have := S.outer x y hx hy q; grid; grind
    · exact fun _ _ _ => Nat.le_refl _

theorem Scanned.far (S : Scanned H C m k I O t a b o) {u v : Nat} (c : 1 < m u ∧ m v ≠ 1 ∧ m v ≠ m u → t ≤ half C m u v) :
    Scanned H C m k I (fun x y => O x y ∨ (x = u ∧ y = v)) t a b o := by
  refine ⟨S.low, S.flag, S.inner, fun x y hx hy q p1 p2 p3 => ?_, S.opens, S.tight⟩
  rcases q with q | ⟨rfl, rfl⟩
  · exact S.outer x y hx hy q p1 p2 p3
  · exact c ⟨p1, p2, p3⟩

theorem scanRow_right {k u : Nat} (hk : k ≤ cap) (hu : u < k) (zero : σ.var 50 = 0) (to : σ.var 51 = k) (has : σ.var 52 = cap) (vu : σ.var 46 = u)
    (vm : σ.var 49 = σ.word 12 u) (before : Scanned (σ.word 9) (σ.word 8) (σ.word 12) k (fun x _ => x < u) (fun x _ => x < u) (σ.var 43) (σ.var 44) (σ.var 45)
      (σ.var 42)) (enough : k ≤ σ.turns)
    (h : ∀ τ, But scanRow.writes σ τ → Scanned (σ.word 9) (σ.word 8) (σ.word 12) k (fun x _ => x < u + 1) (fun x _ => x < u + 1) (τ.var 43) (τ.var 44)
      (τ.var 45) (τ.var 42) → σ.turns ≤ τ.turns + k → Q τ) : wlp B true scanRow Q σ := by
  refine fors (fun j τ => Scanned (σ.word 9) (σ.word 8) (σ.word 12) k (fun x y => x < u ∨ (x = u ∧ y < j)) (fun x y => x < u ∨ (x = u ∧ y < j))
      (τ.var 43) (τ.var 44) (τ.var 45) (τ.var 42)) 0
    zero to has hk (by free) (by fit) (before.weak (by fit) (by fit)) (fun j τ hj same eq inv _ => ?_)
      fun τ same inv left => h τ same (inv.weak (by fit) (by fit)) (by fit)
  have e1 := (same.var 46 (by free)).trans vu
  have e2 := (same.var 49 (by free)).trans vm
  have e3 := same.word 9 (by free)
  have e4 := same.word 12 (by free)
  have e5 := same.word 8 (by free)
  run scanRow.body
  simp only [e1, e2, e3, e4, e5, eq]
  small
  have grow {t a b o : Nat} : Scanned (σ.word 9) (σ.word 8) (σ.word 12) k (fun x y => (x < u ∨ (x = u ∧ y < j)) ∨ (x = u ∧ y = j))
      (fun x y => (x < u ∨ (x = u ∧ y < j)) ∨ (x = u ∧ y = j)) t a b o → Scanned (σ.word 9) (σ.word 8) (σ.word 12) k (fun x y => x < u ∨ (x = u ∧ y < j + 1))
      (fun x y => x < u ∨ (x = u ∧ y < j + 1)) t a b o := fun S => S.weak (by fit) (by fit)
  have cut {v : Nat} : (if 1 < v then 1 else 0) % 32 = if 1 < v then 1 else 0 := by split <;> rfl
  simp only [cut]
  refine ⟨by fit, by fit, fun c => ?_, fun c => ?_⟩
  · have S := inv.sink hu hj (by fit)
    refine ⟨fun d => ⟨by fit, fun l => ⟨grow (S.near hu hj (by fit) l), by fit⟩, fun l => ⟨grow (S.far fun _ => by unfold half; fit), by fit⟩⟩,
      fun d => ⟨grow (S.far (by fit)), by fit⟩⟩
  · have S := inv.still (u := u) (v := j) (by fit)
    refine ⟨fun d => ⟨by fit, fun l => ⟨grow (S.near hu hj (by fit) l), by fit⟩, fun l => ⟨grow (S.far fun _ => by unfold half; fit), by fit⟩⟩,
      fun d => ⟨grow (S.far (by fit)), by fit⟩⟩

theorem scan_right {k : Nat} (hk : k ≤ cap) (zero : σ.var 46 = 0) (to : σ.var 47 = k) (has : σ.var 48 = cap) (vk : σ.var 5 = k)
    (vt : σ.var 43 = 4294967295) (vo : σ.var 42 = 0) (enough : k * (k + 1) ≤ σ.turns)
    (h : ∀ τ, But scan.writes σ τ → Scanned (σ.word 9) (σ.word 8) (σ.word 12) k (fun _ _ => True) (fun _ _ => True) (τ.var 43) (τ.var 44)
      (τ.var 45) (τ.var 42) → σ.turns ≤ τ.turns + k * (k + 1) → Q τ) : wlp B true scan Q σ := by
  refine fors (fun j τ => Scanned (σ.word 9) (σ.word 8) (σ.word 12) k (fun x _ => x < j) (fun x _ => x < j) (τ.var 43) (τ.var 44) (τ.var 45) (τ.var 42)) k
    zero to has hk (by free) enough ⟨by fit, .inl vo, by simp, by simp, by fit, by fit⟩ (fun j τ hj same eq inv more => ?_)
      fun τ same inv left => h τ same (inv.weak (fun _ _ hu _ _ => hu) (fun _ _ hu _ _ => hu)) left
  have e2 := (same.var 5 (by free)).trans vk
  have e3 := same.word 9 (by free)
  have e4 := same.word 12 (by free)
  have e5 := same.word 8 (by free)
  run scan.body
  simp only [e2, eq]
  refine ⟨by fit, scanRow_right hk hj rfl rfl rfl eq rfl ?_ more fun υ same' S left => ⟨?_, left⟩⟩
  · show Scanned (τ.word 9) (τ.word 8) (τ.word 12) _ _ _ _ _ _ _
    rw [e3, e4, e5]; exact inv
  · rw [show ({ τ with var := _ } : State).word = τ.word from rfl, e3, e4, e5] at S; exact S

/-! ## The heights and the slacks change -/

/-- The new height, as in `Rows.raised`. -/
def higher (H m : Nat → Nat) (t u v : Nat) : Nat :=
  if 0 < H (cap * u + v) ∨ (1 < m u ∧ m u = m v) then
    if 1 < m u then H (cap * u + v) + t else if m u = 1 ∧ u ≠ v then H (cap * u + v) - t else H (cap * u + v) else H (cap * u + v)

/-- The new slack, as in `Rows.eased`. -/
def closer (C H m : Nat → Nat) (t u v : Nat) : Nat :=
  if 0 < H (cap * u + v) ∨ (1 < m u ∧ m u = m v) then C (cap * u + v) else
    C (cap * u + v) + t * ((if m u = 1 then 1 else 0) + if m v = 1 then 1 else 0) - t * ((if 1 < m u then 1 else 0) + if 1 < m v then 1 else 0)

/-- For the pairs of `u`, no word overflows, and nothing gets negative. -/
structure Calm (C H m : Nat → Nat) (t k u : Nat) : Prop where
  high : ∀ v < k, H (cap * u + v) + t < size
  slack : ∀ v < k, C (cap * u + v) + 2 * t < size
  sink : ∀ v < k, m u = 1 → u ≠ v → 0 < H (cap * u + v) → t ≤ H (cap * u + v)
  ease : ∀ v < k, ¬ (0 < H (cap * u + v) ∨ (1 < m u ∧ m u = m v)) →
    t * ((if 1 < m u then 1 else 0) + if 1 < m v then 1 else 0) ≤ C (cap * u + v) + t * ((if m u = 1 then 1 else 0) + if m v = 1 then 1 else 0)

theorem raiseRow_right {k u : Nat} (hk : k ≤ cap) (hu : u < k) (zero : σ.var 62 = 0) (to : σ.var 63 = k) (has : σ.var 64 = cap) (vu : σ.var 58 = u)
    (vm : σ.var 61 = σ.word 12 u) (calm : Calm (σ.word 8) (σ.word 9) (σ.word 12) (σ.var 43) k u) (enough : k ≤ σ.turns)
    (h : ∀ τ, But raiseRow.writes σ τ → (∀ x y, y < cap → τ.word 9 (cap * x + y) = if x = u ∧ y < k then higher (σ.word 9) (σ.word 12) (σ.var 43) u y else
        σ.word 9 (cap * x + y)) → (∀ x y, y < cap → τ.word 8 (cap * x + y) = if x = u ∧ y < k then closer (σ.word 8) (σ.word 9) (σ.word 12) (σ.var 43) u y else
        σ.word 8 (cap * x + y)) → σ.turns ≤ τ.turns + k → Q τ) : wlp B true raiseRow Q σ := by
  refine fors (fun j τ => (∀ x y, y < cap → τ.word 9 (cap * x + y) = if x = u ∧ y < j then higher (σ.word 9) (σ.word 12) (σ.var 43) u y else
        σ.word 9 (cap * x + y)) ∧ ∀ x y, y < cap → τ.word 8 (cap * x + y) = if x = u ∧ y < j then closer (σ.word 8) (σ.word 9) (σ.word 12) (σ.var 43) u y else
        σ.word 8 (cap * x + y)) 0
    zero to has hk (by free) (by fit) (by simp) (fun j τ hj same eq ⟨i1, i2⟩ _ => ?_) fun τ same inv left => h τ same inv.1 inv.2 (by fit)
  have e1 := (same.var 58 (by free)).trans vu
  have e2 := (same.var 61 (by free)).trans vm
  have e3 := same.var 43 (by free)
  have e4 := same.word 12 (by free)
  have h9 : τ.word 9 (cap * u + j) = σ.word 9 (cap * u + j) := by rw [i1 u j (by fit), if_neg (by fit)]
  have h8 : τ.word 8 (cap * u + j) = σ.word 8 (cap * u + j) := by rw [i2 u j (by fit), if_neg (by fit)]
  have c1 := calm.high j hj
  have c2 := calm.slack j hj
  have c3 := calm.sink j hj
  have c4 := calm.ease j hj
  rw [show size = 4294967296 from rfl] at c1 c2
  run raiseRow.body
  simp only [e1, e2, e3, e4, eq]
  small
  simp only [h9, h8]
  have hd : higher (σ.word 9) (σ.word 12) (σ.var 43) u j = if 0 < σ.word 9 (cap * u + j) ∨ (1 < σ.word 12 u ∧ σ.word 12 u = σ.word 12 j) then
    if 1 < σ.word 12 u then σ.word 9 (cap * u + j) + σ.var 43 else if σ.word 12 u = 1 ∧ u ≠ j then σ.word 9 (cap * u + j) - σ.var 43 else
      σ.word 9 (cap * u + j) else σ.word 9 (cap * u + j) := rfl
  have cd : closer (σ.word 8) (σ.word 9) (σ.word 12) (σ.var 43) u j = if 0 < σ.word 9 (cap * u + j) ∨ (1 < σ.word 12 u ∧ σ.word 12 u = σ.word 12 j) then
    σ.word 8 (cap * u + j) else σ.word 8 (cap * u + j) + σ.var 43 * ((if σ.word 12 u = 1 then 1 else 0) + if σ.word 12 j = 1 then 1 else 0) -
      σ.var 43 * ((if 1 < σ.word 12 u then 1 else 0) + if 1 < σ.word 12 j then 1 else 0) := rfl
  have next {f f' : Nat → Nat} {F : Nat → Nat} (i : ∀ x y, y < cap → f (cap * x + y) = if x = u ∧ y < j then F y else f' (cap * x + y)) {w : Nat} (e : w = F j) :
      ∀ x y, y < cap → (if cap * x + y = cap * u + j then w else f (cap * x + y)) = if x = u ∧ y < j + 1 then F y else f' (cap * x + y) := fun x y hy => by
    have := i x y hy; grid; grind
  have stay {f f' : Nat → Nat} {F : Nat → Nat} (i : ∀ x y, y < cap → f (cap * x + y) = if x = u ∧ y < j then F y else f' (cap * x + y))
      (e : f' (cap * u + j) = F j) : ∀ x y, y < cap → f (cap * x + y) = if x = u ∧ y < j + 1 then F y else f' (cap * x + y) := fun x y hy => by
    have := i x y hy; grid; grind
  have sub {a b : Nat} (l : b ≤ a) (s : a < 4294967296) : (a + (4294967296 - b)) % 4294967296 = a - b := by fit
  refine ⟨by fit, by fit, fun c => ⟨fun p _ => ⟨fun q => absurd q.1 (by fit), fun q => ⟨⟨next i1 ?_, stay i2 ?_⟩, by fit⟩⟩,
    fun p => ⟨fun q _ => ⟨⟨next i1 ?_, stay i2 ?_⟩, by fit⟩, fun q => ⟨⟨stay i1 ?_, stay i2 ?_⟩, by fit⟩⟩⟩, fun c _ => ?_⟩
  · rw [hd, if_pos c, if_pos p]
  · rw [cd, if_pos c]
  · rw [hd, if_pos c, if_neg p, if_pos q, sub (c3 q.1 q.2 (by fit)) (by fit)]
  · rw [cd, if_pos c]
  · rw [hd, if_pos c, if_neg p, if_neg q]
  · rw [cd, if_pos c]
  · have c4 := c4 c
    refine fun _ => ⟨⟨stay i1 (by rw [hd, if_neg c]), next i2 ?_⟩, by fit⟩
    rw [cd, if_neg c]
    revert c4
    split <;> split <;> split <;> split <;> intro c4 <;> simp only [Nat.reduceAdd, Nat.reduceMod] <;> omega

theorem raise_right {k : Nat} (hk : k ≤ cap) (zero : σ.var 58 = 0) (to : σ.var 59 = k) (has : σ.var 60 = cap) (vk : σ.var 5 = k)
    (calm : ∀ u < k, Calm (σ.word 8) (σ.word 9) (σ.word 12) (σ.var 43) k u) (enough : k * (k + 1) ≤ σ.turns)
    (h : ∀ τ, But raise.writes σ τ → (∀ x y, x < k → y < k → τ.word 9 (cap * x + y) = higher (σ.word 9) (σ.word 12) (σ.var 43) x y) →
        (∀ x y, x < k → y < k → τ.word 8 (cap * x + y) = closer (σ.word 8) (σ.word 9) (σ.word 12) (σ.var 43) x y) →
        σ.turns ≤ τ.turns + k * (k + 1) → Q τ) : wlp B true raise Q σ := by
  refine fors (fun j τ => (∀ x y, y < cap → τ.word 9 (cap * x + y) = if x < j ∧ y < k then higher (σ.word 9) (σ.word 12) (σ.var 43) x y else
        σ.word 9 (cap * x + y)) ∧ ∀ x y, y < cap → τ.word 8 (cap * x + y) = if x < j ∧ y < k then closer (σ.word 8) (σ.word 9) (σ.word 12) (σ.var 43) x y else
        σ.word 8 (cap * x + y)) k
    zero to has hk (by free) enough (by simp) (fun j τ hj same eq ⟨i1, i2⟩ more => ?_) fun τ same inv left => h τ same
      (fun x y hx hy => by rw [inv.1 x y (by fit), if_pos ⟨hx, hy⟩]) (fun x y hx hy => by rw [inv.2 x y (by fit), if_pos ⟨hx, hy⟩]) left
  have e2 := (same.var 5 (by free)).trans vk
  have e3 := same.var 43 (by free)
  have e4 := same.word 12 (by free)
  have h9 {y : Nat} (hy : y < k) : τ.word 9 (cap * j + y) = σ.word 9 (cap * j + y) := by rw [i1 j y (by fit), if_neg (by fit)]
  have h8 {y : Nat} (hy : y < k) : τ.word 8 (cap * j + y) = σ.word 8 (cap * j + y) := by rw [i2 j y (by fit), if_neg (by fit)]
  run raise.body
  simp only [e2, eq]
  have calm' : Calm (τ.word 8) (τ.word 9) (τ.word 12) (τ.var 43) k j := by
    have c := calm j hj
    refine ⟨fun v hv => ?_, fun v hv => ?_, fun v hv => ?_, fun v hv => ?_⟩
    · rw [h9 hv, e3]; exact c.high v hv
    · rw [h8 hv, e3]; exact c.slack v hv
    · rw [h9 hv, e3, e4]; exact c.sink v hv
    · rw [h8 hv, h9 hv, e3, e4]; exact c.ease v hv
  refine ⟨by fit, raiseRow_right hk hj rfl rfl rfl eq rfl calm' more fun υ same' j1 j2 left => ⟨⟨fun x y hy => ?_, fun x y hy => ?_⟩, left⟩⟩
  · have a := i1 x y hy
    have b : υ.word 9 (cap * x + y) = if x = j ∧ y < k then higher (τ.word 9) (τ.word 12) (τ.var 43) j y else τ.word 9 (cap * x + y) := j1 x y hy
    simp only [higher, e3, e4] at a b ⊢
    rw [b, a]
    by_cases c : x = j ∧ y < k
    · rw [if_pos c, h9 c.2, if_pos (show x < j + 1 ∧ y < k by fit), c.1]
    · rw [if_neg c]; by_cases c' : x < j ∧ y < k
      · rw [if_pos c', if_pos (show x < j + 1 ∧ y < k by fit)]
      · rw [if_neg c', if_neg (show ¬ (x < j + 1 ∧ y < k) by fit)]
  · have a := i2 x y hy
    have b : υ.word 8 (cap * x + y) = if x = j ∧ y < k then closer (τ.word 8) (τ.word 9) (τ.word 12) (τ.var 43) j y else τ.word 8 (cap * x + y) := j2 x y hy
    simp only [closer, e3, e4] at a b ⊢
    rw [b, a]
    by_cases c : x = j ∧ y < k
    · rw [if_pos c, h9 c.2, h8 c.2, if_pos (show x < j + 1 ∧ y < k by fit), c.1]
    · rw [if_neg c]; by_cases c' : x < j ∧ y < k
      · rw [if_pos c', if_pos (show x < j + 1 ∧ y < k by fit)]
      · rw [if_neg c', if_neg (show ¬ (x < j + 1 ∧ y < k) by fit)]

/-! ## Around the cycle -/

omit [Limits] in
theorem bit_truth {p : Prop} [Decidable p] : ((if p then 1 else 0 : Nat) % 2 == 1) = decide p := by split <;> simp [*]
omit [Limits] in
theorem bit_less {a b : Bool} : a.toNat < b.toNat ↔ a = false ∧ b = true := by cases a <;> cases b <;> decide
omit [Limits] in
theorem bit_ne {a : Bool} : a.toNat ≠ 0 ↔ a = true := by cases a <;> decide
omit [Limits] in
theorem bit_eq {a : Bool} : a.toNat = 0 ↔ a = false := by cases a <;> decide

theorem around_right {k b : Nat} (hk : k ≤ cap) (hb : b < k) (zero : σ.var 69 = 0) (to : σ.var 70 = k) (has : σ.var 71 = cap) (vb : σ.var 45 = b)
    (enough : k ≤ σ.turns)
    (h : ∀ τ, But around.writes σ τ → (∀ x < k, τ.bit 13 x = decide (0 < σ.word 9 (cap * b + x) ∨ (0 < σ.var 68 ∧ σ.word 12 x = σ.var 68))) →
      σ.turns ≤ τ.turns + k → Q τ) : wlp B true around Q σ := by
  refine fors (fun j τ => ∀ x < j, τ.bit 13 x = decide (0 < σ.word 9 (cap * b + x) ∨ (0 < σ.var 68 ∧ σ.word 12 x = σ.var 68))) 0
    zero to has hk (by free) (by fit) (by simp) (fun j τ hj same eq inv _ => ?_) fun τ same inv left => h τ same inv (by fit)
  have e1 := (same.var 45 (by free)).trans vb
  have e2 := same.var 68 (by free)
  have e3 := same.word 9 (by free)
  have e4 := same.word 12 (by free)
  run around.body
  simp only [e1, e2, e3, e4, eq]
  small
  refine ⟨by fit, by fit, fun _ => ⟨fun x hx => ?_, by fit⟩⟩
  by_cases c : x = j
  · subst c; rw [if_pos rfl]; exact bit_truth
  · rw [if_neg c]; exact inv x (by fit)

theorem join_right {k a b : Nat} (hk : k ≤ cap) (ha : a < k) (hb : b < k) (zero : σ.var 79 = 0) (to : σ.var 80 = k) (has : σ.var 81 = cap)
    (va : σ.var 44 = a) (vb : σ.var 45 = b) (vc : σ.var 78 = k) (low : ∀ x < k, σ.word 10 (cap * a + x) < k) (enough : k ≤ σ.turns)
    (h : ∀ τ, But join.writes σ τ → (∀ x < k, τ.word 14 x = if σ.bit 13 x = true then σ.word 10 (cap * b + x) else σ.word 10 (cap * a + x)) →
      (τ.var 78 = k ∧ (∀ x < k, σ.bit 13 x = false → σ.bit 13 (σ.word 10 (cap * a + x)) = false) ∨
        τ.var 78 < k ∧ σ.bit 13 (τ.var 78) = false ∧ σ.bit 13 (σ.word 10 (cap * a + τ.var 78)) = true) →
      σ.turns ≤ τ.turns + k → Q τ) : wlp B true join Q σ := by
  refine fors (fun j τ => (∀ x < j, τ.word 14 x = if σ.bit 13 x = true then σ.word 10 (cap * b + x) else σ.word 10 (cap * a + x)) ∧
      (τ.var 78 = k ∧ (∀ x < j, σ.bit 13 x = false → σ.bit 13 (σ.word 10 (cap * a + x)) = false) ∨
        τ.var 78 < k ∧ σ.bit 13 (τ.var 78) = false ∧ σ.bit 13 (σ.word 10 (cap * a + τ.var 78)) = true)) 0
    zero to has hk (by free) (by fit) (by simp [vc]) (fun j τ hj same eq ⟨i1, i2⟩ _ => ?_) fun τ same inv left => h τ same inv.1 inv.2 (by fit)
  have e1 := (same.var 44 (by free)).trans va
  have e2 := (same.var 45 (by free)).trans vb
  have e3 := same.word 10 (by free)
  have e4 := same.bit 13 (by free)
  have l := low j hj
  have new {w : Nat} (e : w = if σ.bit 13 j = true then σ.word 10 (cap * b + j) else σ.word 10 (cap * a + j)) : ∀ x < j + 1,
      (if x = j then w else τ.word 14 x) = if σ.bit 13 x = true then σ.word 10 (cap * b + x) else σ.word 10 (cap * a + x) := fun x hx => by
    by_cases c : x = j
    · subst c; rw [if_pos rfl]; exact e
    · rw [if_neg c]; exact i1 x (by fit)
  run join.body
  simp only [e1, e2, e3, e4, eq, bit_ne, bit_eq]
  small
  refine ⟨by fit, fun s _ => ⟨by fit, ⟨new (by rw [if_pos s]), i2.imp_left fun i => ⟨i.1, fun x hx => ?_⟩⟩, by fit⟩,
    fun s => ⟨by fit, fun _ => ⟨by fit, fun g => ⟨⟨new (by rw [if_neg (by simp [s])]), .inr ⟨hj, s, g⟩⟩, by fit⟩,
      fun g => ⟨⟨new (by rw [if_neg (by simp [s])]), i2.imp_left fun i => ⟨i.1, fun x hx => ?_⟩⟩, by fit⟩⟩⟩⟩
  · by_cases c : x = j
    · subst c; simp [s]
    · exact i.2 x (by fit)
  · by_cases c : x = j
    · subst c; exact fun _ => g
    · exact i.2 x (by fit)

theorem store_right {k : Nat} (hk : k ≤ cap) (zero : σ.var 85 = 0) (to : σ.var 86 = k) (has : σ.var 87 = cap) (enough : k ≤ σ.turns)
    (h : ∀ τ, But store.writes σ τ → (∀ x < k, τ.word 11 x = σ.word 14 x) → σ.turns ≤ τ.turns + k → Q τ) : wlp B true store Q σ := by
  refine fors (fun j τ => ∀ x < j, τ.word 11 x = σ.word 14 x) 0
    zero to has hk (by free) (by fit) (by simp) (fun j τ hj same eq inv _ => ?_) fun τ same inv left => h τ same inv (by fit)
  have e3 := same.word 14 (by free)
  run store.body
  simp only [e3, eq]
  refine ⟨by fit, fun _ => ⟨fun x hx => ?_, by fit⟩⟩
  by_cases c : x = j
  · subst c; rw [if_pos rfl]
  · rw [if_neg c]; exact inv x (by fit)

theorem spreadRow_right {k c v : Nat} (hk : k ≤ cap) (hc : c < k) (hv : v < k) (zero : σ.var 92 = 0) (to : σ.var 93 = k) (has : σ.var 94 = cap)
    (vc : σ.var 78 = c) (vv : σ.var 88 = v) (enough : k ≤ σ.turns)
    (h : ∀ τ, But spreadRow.writes σ τ → (∀ u y, y < cap → τ.word 10 (cap * u + y) = if u = v ∧ y < k ∧ σ.word 9 (cap * c + y) = 0 then σ.word 14 y else
      σ.word 10 (cap * u + y)) → σ.turns ≤ τ.turns + k → Q τ) : wlp B true spreadRow Q σ := by
  refine fors (fun j τ => ∀ u y, y < cap → τ.word 10 (cap * u + y) = if u = v ∧ y < j ∧ σ.word 9 (cap * c + y) = 0 then σ.word 14 y else σ.word 10 (cap * u + y)) 0
    zero to has hk (by free) (by fit) (fun u y _ => by simp) (fun j τ hj same eq inv _ => ?_) fun τ same inv left => h τ same inv (by fit)
  have e1 := (same.var 78 (by free)).trans vc
  have e2 := (same.var 88 (by free)).trans vv
  have e3 := same.word 9 (by free)
  have e4 := same.word 14 (by free)
  run spreadRow.body
  simp only [e1, e2, e3, e4, eq]
  small
  refine ⟨by fit, fun z => ⟨by fit, by fit, fun u y hy => ?_, by fit⟩, fun z => ⟨fun u y hy => ?_, by fit⟩⟩
  · have := inv u y hy; grid; grind
  · have := inv u y hy; grid; grind

theorem spread_right {k c : Nat} (hk : k ≤ cap) (hc : c < k) (zero : σ.var 88 = 0) (to : σ.var 89 = k) (has : σ.var 90 = cap) (vc : σ.var 78 = c)
    (vk : σ.var 5 = k) (enough : k * (k + 1) ≤ σ.turns)
    (h : ∀ τ, But spread.writes σ τ →
      (∀ u y, y < cap → τ.word 10 (cap * u + y) = if u < k ∧ 0 < σ.word 9 (cap * c + u) ∧ y < k ∧ σ.word 9 (cap * c + y) = 0 then σ.word 14 y else
        σ.word 10 (cap * u + y)) → σ.turns ≤ τ.turns + k * (k + 1) → Q τ) : wlp B true spread Q σ := by
  refine fors (fun j τ => ∀ u y, y < cap → τ.word 10 (cap * u + y) =
      if u < j ∧ 0 < σ.word 9 (cap * c + u) ∧ y < k ∧ σ.word 9 (cap * c + y) = 0 then σ.word 14 y else σ.word 10 (cap * u + y)) k
    zero to has hk (by free) enough (by simp) (fun j τ hj same eq inv more => ?_) fun τ same inv left => h τ same inv left
  have e1 := (same.var 78 (by free)).trans vc
  have e2 := (same.var 5 (by free)).trans vk
  have e3 := same.word 9 (by free)
  have e4 := same.word 14 (by free)
  run spread.body
  simp only [e1, e2, e3, eq]
  small
  refine ⟨by fit, fun z => ?_, fun z => ⟨fun u y hy => ?_, by fit⟩⟩
  · refine spreadRow_right hk hc hj rfl rfl rfl e1 eq more fun υ same' c1 left => ⟨fun u y hy => ?_, left⟩
    have := inv u y hy; have := c1 u y hy
    simp only [e3, e4] at this; grind
  · have := inv u y hy; grid; grind

theorem take_right {k c : Nat} (hk : k ≤ cap) (hc : c < k) (zero : σ.var 97 = 0) (to : σ.var 98 = k) (has : σ.var 99 = cap) (vc : σ.var 78 = c)
    (enough : k ≤ σ.turns)
    (h : ∀ τ, But take.writes σ τ → (∀ x < k, τ.bit 13 x = (σ.bit 13 x || decide (0 < σ.word 9 (cap * c + x)))) → σ.turns ≤ τ.turns + k → Q τ) :
    wlp B true take Q σ := by
  refine fors (fun j τ => ∀ x < k, τ.bit 13 x = (σ.bit 13 x || decide (x < j ∧ 0 < σ.word 9 (cap * c + x)))) 0
    zero to has hk (by free) (by fit) (by simp) (fun j τ hj same eq inv _ => ?_) fun τ same inv left => h τ same (fun x hx => by
      rw [inv x hx]; simp [hx]) (by fit)
  have e1 := (same.var 78 (by free)).trans vc
  have e3 := same.word 9 (by free)
  run take.body
  simp only [e1, e3, eq]
  small
  refine ⟨by fit, fun z => ⟨by fit, fun x hx => ?_, by fit⟩, fun z => ⟨fun x hx => ?_, by fit⟩⟩
  · have := inv x hx; grid; grind
  · have := inv x hx; grid; grind

theorem find_right {k b : Nat} (hk : k ≤ cap) (hb : b < k) (zero : σ.var 104 = 0) (to : σ.var 105 = k) (has : σ.var 106 = cap) (vb : σ.var 45 = b)
    (low : ∀ x < k, σ.word 10 (cap * b + x) < k) (enough : k ≤ σ.turns)
    (h : ∀ τ, But find.writes σ τ → (∀ x < k, σ.bit 13 x = false → σ.bit 13 (σ.word 10 (cap * b + x)) = true →
      ∃ y < k, σ.bit 13 y = false ∧ σ.bit 13 (σ.word 10 (cap * b + y)) = true ∧ τ.var 103 = σ.word 12 y) → σ.turns ≤ τ.turns + k → Q τ) :
    wlp B true find Q σ := by
  refine fors (fun j τ => ∀ x < j, σ.bit 13 x = false → σ.bit 13 (σ.word 10 (cap * b + x)) = true →
      ∃ y < k, σ.bit 13 y = false ∧ σ.bit 13 (σ.word 10 (cap * b + y)) = true ∧ τ.var 103 = σ.word 12 y) 0
    zero to has hk (by free) (by fit) (by simp) (fun j τ hj same eq inv _ => ?_) fun τ same inv left => h τ same inv (by fit)
  have e1 := (same.var 45 (by free)).trans vb
  have e2 := same.word 10 (by free)
  have e3 := same.word 12 (by free)
  have e4 := same.bit 13 (by free)
  have l := low j hj
  run find.body
  simp only [e1, e2, e3, e4, eq, bit_less]
  small
  refine ⟨by fit, by fit, by fit, fun z _ => ⟨fun x hx p q => ⟨j, hj, z.1, z.2, rfl⟩, by fit⟩, fun z => ⟨fun x hx p q => ?_, by fit⟩⟩
  by_cases c : x = j
  · subst c; exact absurd ⟨p, q⟩ z
  · exact inv x (by fit) p q

theorem takeNext_right {k : Nat} (hk : k ≤ cap) (zero : σ.var 109 = 0) (to : σ.var 110 = k) (has : σ.var 111 = cap) (enough : k ≤ σ.turns)
    (h : ∀ τ, But takeNext.writes σ τ → (∀ x < k, τ.bit 13 x = (σ.bit 13 x || decide (σ.word 12 x = σ.var 103))) → σ.turns ≤ τ.turns + k → Q τ) :
    wlp B true takeNext Q σ := by
  refine fors (fun j τ => ∀ x < k, τ.bit 13 x = (σ.bit 13 x || decide (x < j ∧ σ.word 12 x = σ.var 103))) 0
    zero to has hk (by free) (by fit) (by simp) (fun j τ hj same eq inv _ => ?_) fun τ same inv left => h τ same (fun x hx => by
      rw [inv x hx]; simp [hx]) (by fit)
  have e1 := same.var 103 (by free)
  have e3 := same.word 12 (by free)
  run takeNext.body
  simp only [e1, e3, eq]
  refine ⟨by fit, fun z _ => ⟨fun x hx => ?_, by fit⟩, fun z => ⟨fun x hx => ?_, by fit⟩⟩
  · have := inv x hx; grid; grind
  · have := inv x hx; grid; grind

theorem close_right {k : Nat} (hk : k ≤ cap) (zero : σ.var 114 = 0) (to : σ.var 115 = k) (has : σ.var 116 = cap) (enough : k ≤ σ.turns)
    (h : ∀ τ, But close.writes σ τ → (∀ x < k, τ.word 12 x = if σ.bit 13 x = true then σ.var 103 else σ.word 12 x) → σ.turns ≤ τ.turns + k → Q τ) :
    wlp B true close Q σ := by
  refine fors (fun j τ => ∀ x < k, τ.word 12 x = if x < j ∧ σ.bit 13 x = true then σ.var 103 else σ.word 12 x) 0
    zero to has hk (by free) (by fit) (by simp) (fun j τ hj same eq inv _ => ?_) fun τ same inv left => h τ same (fun x hx => by
      rw [inv x hx]; simp [hx]) (by fit)
  have e1 := same.var 103 (by free)
  have e3 := same.bit 13 (by free)
  run close.body
  simp only [e1, e3, eq, bit_ne, bit_eq]
  refine ⟨by fit, fun z _ => ⟨fun x hx => ?_, by fit⟩, fun z => ⟨fun x hx => ?_, by fit⟩⟩
  · have := inv x hx; grid; grind
  · have := inv x hx; grid; grind

theorem grow_right {k c : Nat} (hk : k ≤ cap) (hc : c < k) (zero : σ.var 117 = 0) (to : σ.var 118 = k) (has : σ.var 119 = cap) (vc : σ.var 78 = c)
    (enough : k ≤ σ.turns)
    (h : ∀ τ, But grow.writes σ τ → (∀ x < k, τ.word 12 x = if 0 < σ.word 9 (cap * c + x) then c + 2 else if σ.bit 13 x = true then 1 else σ.word 12 x) →
      σ.turns ≤ τ.turns + k → Q τ) : wlp B true grow Q σ := by
  refine fors (fun j τ => ∀ x < k, τ.word 12 x = if x < j then if 0 < σ.word 9 (cap * c + x) then c + 2 else if σ.bit 13 x = true then 1 else σ.word 12 x else
      σ.word 12 x) 0
    zero to has hk (by free) (by fit) (by simp) (fun j τ hj same eq inv _ => ?_) fun τ same inv left => h τ same (fun x hx => by
      rw [inv x hx]; simp [hx]) (by fit)
  have e1 := (same.var 78 (by free)).trans vc
  have e2 := same.word 9 (by free)
  have e3 := same.bit 13 (by free)
  run grow.body
  simp only [e1, e2, e3, eq, bit_ne, bit_eq]
  small
  refine ⟨by fit, fun z _ => ⟨by fit, fun y _ => ⟨fun x hx => ?_, by fit⟩, fun y => ⟨fun x hx => ?_, by fit⟩⟩,
    fun z => ⟨by fit, fun y _ => ⟨fun x hx => ?_, by fit⟩, fun y => ⟨fun x hx => ?_, by fit⟩⟩⟩
  all_goals have := inv x hx; grid; grind

end Blossom
end DecoderProof.IR.Named
