import DecoderProof.OneTurnText
import DecoderProof.Eliminate
import DecoderProof.Lowest
/-!
# One turn of belief propagation, then elimination

All edges have the same probability before the first turn, and so each check sends the same number to all its edges: that an edge is more likely if
the check has fired, and less likely if not.  After one turn the edges are ordered by the number `key` of checks that are quiet, minus those that
have fired.  The program computes this number, and then it is `Elimination` with this order.  The order depends on the syndrome, and so does
what is proved about it: no edge of the correction comes later than all edges of `T`, if both flip the same detectors.
-/
namespace DecoderProof.IR.Named.OneTurn
open Table BitRows Eliminate
variable {B : Board} {σ : State} {b : Nat → Bool} {w : Nat → Nat} {k s e d : Nat} {l : List Nat}

/-- How many of these detectors have fired. -/
def fired (s : Nat) (l : List Nat) : Nat := sumAll l fun d => (s.testBit d).toNat
/-- How many of them have not. -/
def quiet (s : Nat) (l : List Nat) : Nat := sumAll l fun d => if s.testBit d = false then 1 else 0
/-- The place of an edge in the order: the detectors that are quiet minus those that have fired, and `|D|` more, so that no number is negative. -/
def key (B : Board) (s e : Nat) : Nat := B.detectors + quiet s (B.ends e) - fired s (B.ends e)

/-! ## The numbers of the order -/

theorem sum_same {f g : Nat → Nat} (h : ∀ d ∈ l, f d = g d) : sumAll l f = sumAll l g := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [sumAll_cons, sumAll_cons, h a (.head _), ih fun d m => h d (.tail _ m)]

theorem either (b : Nat → Bool) : ∀ l : List Nat, sumAll l (fun d => (b d).toNat) + sumAll l (fun d => if b d = false then 1 else 0) = l.length
  | [] => rfl
  | d :: l => by
    have := either b l
    rw [sumAll_cons, sumAll_cons, List.length_cons]
    cases b d <;> simp only [Bool.toNat_true, Bool.toNat_false, if_true, Bool.true_eq_false, if_false] <;> omega

/-- A list without a number twice is not longer than one that has all its numbers. -/
theorem not_longer {l₁ l₂ : List Nat} (h : l₁.Nodup) (sub : ∀ x ∈ l₁, x ∈ l₂) : l₁.length ≤ l₂.length := by
  induction l₁ generalizing l₂ with
  | nil => exact Nat.zero_le _
  | cons a l ih =>
    have ⟨no, h⟩ := List.nodup_cons.1 h
    have mem := sub a (.head l)
    have less := ih h (l₂ := l₂.erase a) fun x hx => (List.mem_erase_of_ne fun e => no (by subst e; exact hx)).2 (sub x (.tail _ hx))
    rw [List.length_erase_of_mem mem] at less
    have := List.length_pos_of_mem mem
    rw [List.length_cons]; omega

theorem few_ends [good : B.Good] (e : Nat) : (B.ends e).length ≤ B.detectors := by
  have := not_longer (good.nodup_ends e) (l₂ := List.range B.detectors) fun d h => List.mem_range.2 (good.ends_lt h)
  rwa [List.length_range] at this

variable {F Q f q D : Nat}

/-- One more detector of the edge, which has fired. -/
theorem less [good : B.Good] (is : (k + sumAll (B.ends e) fun d => (b d).toNat) + ((if b d = false then 1 else 0) + sumAll l fun d => if b d = false then 1 else 0) =
      (B.detectors + sumAll (B.ends e) fun d => if b d = false then 1 else 0) + ((b d).toNat + sumAll l fun d => (b d).toNat))
    (rest : ((if b d = false then 1 else 0) + sumAll l fun d => if b d = false then 1 else 0) ≤ sumAll (B.ends e) fun d => if b d = false then 1 else 0)
    (rest' : ((b d).toNat + sumAll l fun d => (b d).toNat) ≤ sumAll (B.ends e) fun d => (b d).toNat)
    (small : B.detectors < 1073741824) (one : b d = true) :
    ((k + (4294967296 - 1)) % 4294967296 + sumAll (B.ends e) fun d => (b d).toNat) + (sumAll l fun d => if b d = false then 1 else 0) =
      (B.detectors + sumAll (B.ends e) fun d => if b d = false then 1 else 0) + sumAll l fun d => (b d).toNat := by
  have := either b (B.ends e)
  have := few_ends (B := B) e
  rw [one] at is rest rest'
  simp only [Bool.toNat_true, Bool.true_eq_false, if_false] at is rest rest'
  omega

/-- One more that has not. -/
theorem more [good : B.Good] (is : (k + sumAll (B.ends e) fun d => (b d).toNat) + ((if b d = false then 1 else 0) + sumAll l fun d => if b d = false then 1 else 0) =
      (B.detectors + sumAll (B.ends e) fun d => if b d = false then 1 else 0) + ((b d).toNat + sumAll l fun d => (b d).toNat))
    (rest : ((if b d = false then 1 else 0) + sumAll l fun d => if b d = false then 1 else 0) ≤ sumAll (B.ends e) fun d => if b d = false then 1 else 0)
    (rest' : ((b d).toNat + sumAll l fun d => (b d).toNat) ≤ sumAll (B.ends e) fun d => (b d).toNat)
    (small : B.detectors < 1073741824) (none : b d = false) :
    ((k + 1) % 4294967296 + sumAll (B.ends e) fun d => (b d).toNat) + (sumAll l fun d => if b d = false then 1 else 0) =
      (B.detectors + sumAll (B.ends e) fun d => if b d = false then 1 else 0) + sumAll l fun d => (b d).toNat := by
  have := either b (B.ends e)
  have := few_ends (B := B) e
  rw [none] at is rest rest'
  simp only [Bool.toNat_false, if_true] at is rest rest'
  omega

/-- What the array has before the edge `n`. -/
def Keys (B : Board) (b : Nat → Bool) (w : Nat → Nat) (n : Nat) : Prop :=
  ∀ i, i < n → (w i + sumAll (B.ends i) fun d => (b d).toNat) = B.detectors + sumAll (B.ends i) fun d => if b d = false then 1 else 0

theorem keys_more (before : ∀ i, i < e → (w i + sumAll (B.ends i) fun d => (b d).toNat) = B.detectors + sumAll (B.ends i) fun d => if b d = false then 1 else 0)
    (now : (k + sumAll (B.ends e) fun d => (b d).toNat) = B.detectors + sumAll (B.ends e) fun d => if b d = false then 1 else 0) (h : d < e + 1) :
    ((if d = e then k else w d) + sumAll (B.ends d) fun d => (b d).toNat) = B.detectors + sumAll (B.ends d) fun d => if b d = false then 1 else 0 := by
  by_cases same : d = e
  · subst same; rw [if_pos rfl]; exact now
  · rw [if_neg same]; exact before d (by omega)

/-- It fits into a word. -/
theorem key_word [B.Good] {n : Nat} (all : ∀ i, i < n → (w i + sumAll (B.ends i) fun d => (b d).toNat) = B.detectors + sumAll (B.ends i) fun d => if b d = false then 1 else 0)
    (upto : B.graph.length ≤ n) (small : B.detectors < 1073741824) (h : e < B.graph.length) : w e < 4294967296 := by
  have := all e (Nat.lt_of_lt_of_le h upto)
  have := either b (B.ends e)
  have := few_ends (B := B) e
  omega

/-- It is `key`. -/
theorem key_is [good : B.Good] {n : Nat} (all : ∀ i, i < n → (w i + sumAll (B.ends i) fun d => (b d).toNat) = B.detectors + sumAll (B.ends i) fun d => if b d = false then 1 else 0)
    (upto : B.graph.length ≤ n) (same : ∀ d, d < B.detectors → b d = s.testBit d) (h : e < B.graph.length) : w e = key B s e := by
  have is := all e (Nat.lt_of_lt_of_le h upto)
  have one : (sumAll (B.ends e) fun d => (b d).toNat) = fired s (B.ends e) := sum_same fun d h => by rw [same d (good.ends_lt h)]
  have two : (sumAll (B.ends e) fun d => if b d = false then 1 else 0) = quiet s (B.ends e) := sum_same fun d h => by rw [same d (good.ends_lt h)]
  rw [key, ← one, ← two]; omega

/-! ## The derivation -/

/-- What holds at the end, for any set `T`: the correction `x` has the syndrome, the answer is what it flips, and no edge of it comes later than
all edges of `T`, if `T` has this syndrome, too. -/
def Good (B : Board) (s : Nat) (T : Choice) (σ : State) : Prop :=
  B.graph.syndrome (σ.bit 7) = s ∧ B.graph.observables (σ.bit 7) = σ.var 0 ∧ (B.graph.syndrome T = s → B.graph.Under (key B s) T (σ.bit 7))

theorem by_key {T x : Choice} {S O : Prop} (is : ∀ i, i < B.graph.length → w i = key B s i)
    (h : S ∧ O ∧ (B.graph.syndrome T = s → ∀ i, i < B.graph.length → x i = true → ∃ j, j < B.graph.length ∧ T j = true ∧ w i ≤ w j)) :
    S ∧ O ∧ (B.graph.syndrome T = s → B.graph.Under (key B s) T x) :=
  ⟨h.1, h.2.1, fun same i hi one => have ⟨j, hj, t, le⟩ := h.2.2 same i hi one; ⟨j, hj, t, is i hi ▸ is j hj ▸ le⟩⟩

set_option linter.all false
set_option maxHeartbeats 4000000
theorem right [B.Good] {s : Nat} {T : Choice} {sure : Bool} (known : s < 2 ^ B.detectors)  (happens : sure = true → B.graph.syndrome T = s ∧ (B.detectors + 1) * (B.detectors + B.graph.length) < 1073741824) :
    text.duties B sure (given s T 0) (Good B s T) ∧ text.before B sure (given s T 0) (Good B s T) (start s) := by
  simp (maxSteps := 100000000) only [text, Proof.duties, Proof.before, does, Formula.holds, Term.val, Val.val, Size.val, State.set, State.setBit, State.setWord, start,
    Board.among, Board.list, write, Named.put, ↓ltu_ne, ↓ltu_eq, eval_ltu, eval_add, eval_sub, eval_mul, eval_and, eval_xor,
    xorAll_nil, xorAll_cons, sumAll_nil, sumAll_cons, did_val, given_did, given_bit, size_eq, put_xor, put_bit, put_not, put_if, is_one, is_zero, below_one, no_zero, same_bit, equal_words,
    List.mem_cons, forall_eq_or_imp, List.not_mem_nil, Bool.toNat_true, Bool.toNat_false,
    Nat.zero_le, Nat.zero_mul, Nat.zero_xor, Nat.xor_zero, Nat.zero_add, Nat.reduceEqDiff, Nat.reduceBEq, beq_self_eq_true, Bool.false_eq_true, Nat.not_lt_zero,
    false_implies, true_and, and_true, false_and, if_true, if_false, and_imp, forall_const, implies_true, not_false_eq_true, reduceIte, ne_eq, Nat.not_lt]
  repeat' first | with_reducible exact True.intro | with_reducible assumption | with_reducible apply And.intro | with_reducible intro
  -- places in registers
  all_goals try
    (have all := places (by with_reducible assumption)
     obtain ⟨small, small', edges, edgesD, edgesE⟩ := all)
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 12 < B.graph.length) edgesE] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 2 < B.detectors) edgesD] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 28 < B.graph.length) edgesE] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 57 < B.graph.length) edgesE] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 62 < B.detectors + B.graph.length) edges] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 87 < B.detectors) edgesD] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 106 < B.detectors + B.graph.length) edges] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 121 < B.detectors) edgesD] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 124 < B.detectors + B.graph.length) edges] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 139 < B.detectors) edgesD] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 141 < B.detectors + B.graph.length) edges] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 176 < B.detectors) edgesD] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 179 < B.graph.length) edgesE] at *
  all_goals try simp only [(place small (by with_reducible assumption : State.var _ 87 < B.detectors) (Nat.lt_add_right B.graph.length (by with_reducible assumption : State.var _ 87 < B.detectors))).1] at *
  all_goals try simp only [(place small (by with_reducible assumption : State.var _ 87 < B.detectors) (by with_reducible assumption : State.var _ 106 < B.detectors + B.graph.length)).1] at *
  all_goals try simp only [(place small (by with_reducible assumption : State.var _ 120 < B.detectors) (by with_reducible assumption : State.var _ 141 < B.detectors + B.graph.length)).1] at *
  all_goals try simp only [(place small' (by with_reducible assumption : State.var _ 56 < B.graph.length) (by with_reducible assumption : State.var _ 87 < B.detectors)).1] at *
  all_goals try simp only [(place small' (by with_reducible assumption : State.var _ 56 < B.graph.length) (by with_reducible assumption : State.var _ 120 < B.detectors)).1] at *
  all_goals try simp only [in_word edges (by with_reducible assumption : State.var _ 56 < B.graph.length)] at *
  all_goals try simp only [in_word edges (by with_reducible assumption : State.var _ 179 < B.graph.length)] at *
  all_goals try with_reducible assumption
  all_goals try omega
  -- the syndrome
  · exact start_more (by assumption) (by assumption) rfl
  · apply start_rest <;> assumption
  · exact start_more (by assumption) (by assumption) rfl
  · apply start_rest <;> assumption
  · apply start_open <;> assumption
  -- the order after one turn
  · apply less <;> assumption
  · apply more <;> assumption
  · apply keys_more <;> assumption
  -- before the first edge no row has a one, and no edge is done
  · apply start_row <;> assumption
  · apply start_low <;> assumption
  · apply start_zero <;> assumption
  · apply start_left <;> assumption
  · apply not_row <;> assumption
  · apply start_behind <;> assumption
  · apply start_edge <;> assumption
  · apply start_by <;> assumption
  · apply not_by <;> assumption
  · apply not_done <;> assumption
  · apply not_left <;> assumption
  · apply start_empty <;> assumption
  · exact none_done (by assumption)
  · apply not_done <;> assumption
  · exact .inl trivial
  -- the edge `e` with the least weight among the others
  · exact least_new (by assumption) (by assumption)
  · exact least_old (key_word (by assumption) (by assumption) (by assumption) (by assumption)) (by assumption) (by assumption)
  -- it is done now
  · have chosen := least_last (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
    exact left_free (by assumption) (by assumption) chosen.1
  · have chosen := least_last (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
    exact by_free (by assumption) (by assumption) chosen.1 (by assumption)
  · exact left_free (by assumption) (by assumption) (was_free (by assumption)).2
  · exact row_free (by assumption) (by assumption) (was_free (by assumption)).2 (by assumption)
  · exact by_free (by assumption) (by assumption) (was_free (by assumption)).2 (by assumption)
  · have chosen := least_last (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
    exact order_more (by assumption) chosen (by assumption) (by assumption) (by assumption) (by assumption)
  · have chosen := least_last (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
    exact order_chosen (by assumption) chosen (by assumption) (by assumption) (by assumption)
  · have chosen := least_last (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
    exact chosen.2 _ (by assumption) (was_free (by assumption)).2
  · have chosen := least_last (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
    exact count_more (by assumption) (by assumption) (by assumption) chosen.1
  · apply span_same <;> assumption
  -- the new row begins as the edge `e`
  · exact row_first (by assumption) (by assumption)
  · exact Board.Good.ends_lt inferInstance (by assumption)
  · apply edge_first <;> assumption
  · apply none_first <;> assumption
  · apply edge_end <;> assumption
  · apply ends_step <;> assumption
  · apply new_row <;> assumption
  · apply edge_done <;> assumption
  -- the rows that are there are added, one after the other
  · exact own_first (f := fun d r => State.bit _ 1 (d * (B.detectors + B.graph.length) + r)) (by assumption) (by assumption) (by assumption)
  · exact (place small (by assumption) (by assumption)).2
  · apply by_next <;> assumption
  · exact before_more (by assumption) (.inr (by assumption)) (by assumption) (by assumption)
  · apply both_ways <;> assumption
  · apply by_next <;> assumption
  · exact before_more (by assumption) (.inl (by assumption)) (by assumption) (by assumption)
  · exact (place small (by assumption) (by assumption)).2
  -- one entry more of the sum
  · apply row_step <;> assumption
  · apply edge_step <;> assumption
  · apply low_step <;> assumption
  · exact sum_step (by assumption) (by assumption)
  · apply place_step <;> assumption
  -- the row `d` is in the sum for `e` now
  · exact (place small' (by assumption) (by assumption)).2
  · apply by_later <;> assumption
  · apply left_free <;> assumption
  · apply row_free <;> assumption
  · apply by_other <;> assumption
  · apply by_on <;> assumption
  · apply span_other <;> assumption
  · apply row_added <;> assumption
  · exact before_more (by assumption) (.inl (half_last (by assumption) (by assumption) (by assumption))) (by assumption) (by assumption)
  · apply own_added <;> assumption
  -- the first one in the new row
  · exact .inl trivial
  · exact first_new (by assumption) (by assumption) (by assumption)
  · exact first_old (by assumption) (by assumption) (by assumption)
  -- if something is left there, then `T` has an edge that is at least as heavy as `e`
  · apply heavier <;> assumption
  · apply unused <;> assumption
  · solve_by_elim
  · solve_by_elim
  · exact span_none (by assumption) (by assumption) (first_none (by assumption) (by assumption) (by assumption) (by assumption)) (by assumption) (by assumption) (by assumption)
  -- one entry more of what is left
  · exact left_step (by assumption) (by assumption)
  · apply free_step <;> assumption
  · apply left_new <;> assumption
  · apply row_free <;> assumption
  · apply by_free <;> assumption
  · apply edge_left <;> assumption
  · exact take_step (by assumption) (first_last (by assumption) (by assumption)).1
  -- whether anything is left
  · first | assumption | simpa using (by assumption : _ = 1)
  · first | assumption | simpa using (by assumption : _ = 1)
  · apply start_open <;> assumption
  · first | assumption | simpa using (by assumption : _ = 1)
  -- what is left has no one at the place of the new row
  · apply half_last <;> assumption
  · apply left_last <;> assumption
  · apply unused <;> assumption
  · solve_by_elim
  · solve_by_elim
  · apply stop_all <;> assumption
  -- one entry more of the new row
  · exact (place small (by assumption) (by assumption)).2
  · apply write_same <;> assumption
  · apply write_row <;> assumption
  · exact write_low (by assumption) (first_last (by assumption) (by assumption)).2 (by assumption) (by assumption) (by assumption)
  · apply write_none <;> assumption
  · apply write_free <;> assumption
  · apply left_free <;> assumption
  · apply write_new <;> assumption
  · apply by_free <;> assumption
  · exact write_on (by assumption) (first_last (by assumption) (by assumption)).1 (by assumption) (by assumption) (by assumption) (by assumption)
  · exact span_write (by assumption) (by assumption) (Nat.le_add_right ..) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
  · exact own_write (by assumption) (by assumption) (Nat.le_add_right ..) (by assumption) (by assumption) (by assumption)
  -- after the edge
  · exact (place small' (by assumption) (by assumption)).2
  · apply row_last <;> assumption
  · exact none_last (by assumption) (by assumption) (by assumption) (first_last (by assumption) (by assumption)).1 (by assumption) (by assumption) (by assumption)
  · apply left_free <;> assumption
  · apply row_free <;> assumption
  · apply by_other <;> assumption
  · exact by_on (by assumption) (by assumption) (written (by assumption) (by assumption) (by assumption) (first_last (by assumption) (by assumption)).1) (by assumption) (by assumption) (by assumption)
  · exact span_last (by assumption) (by assumption) (by assumption) (by omega) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
  -- at the end nothing is left, if `T` has happened
  · exact nothing (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (bits_near (by assumption) (happens (by assumption)).1) (by assumption)
  · exact stop_more (by assumption) (by assumption) (by assumption)
  -- the answer
  · rw [none_left, xorAll_nil]
  · exact read_more (by assumption) (by assumption) (by assumption)
  · simpa using read_flips (y := true) (by assumption)
  · exact read_more (by assumption) (by assumption) (by assumption)
  · exact read_none (by assumption)
  · exact by_key (fun i h => key_is (by assumption) (by assumption) (by assumption) h) (finished known (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption))
  · exact (happens (by assumption)).2
  -- the start
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl

/-! ## What the program promises -/

/-- What is known at the end is about the answer and the correction. -/
theorem about (s : Nat) (T : Choice) : About (some [.var 0, .bit 7]) (Good B s T) := by
  rintro _ ⟨⟩ σ τ same h
  have a := same.var 0 (.head _)
  have b := same.bit 7 (.tail _ (.head _))
  rw [Good, a, b]; exact h

variable {M : Plan} {turns : Nat} {p : Stmt}

/-- **`OneTurn ⊨ lowest`**, with the order after one turn: each answer belongs to a correction with the syndrome, and no edge of it comes later
than all edges of any other set with this syndrome.  This is about every graph, and about the instructions that run. -/
theorem lowest [B.Good] (c : Compiles M text.cmd 0 p)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Lowest B.graph B.detectors (key B) := by
  have each := every_set (P := text) (Q := Good B) (l := [.var 0, .bit 7]) c (by decide +kernel) about
    (fun s low T => right low (fun h => nomatch h)) sound sized
  intro s low words o a
  obtain ⟨τ, rfl, all⟩ := each s low words o a
  exact ⟨τ.bit 7, (all fun _ => false).1, (all fun _ => false).2.1, fun x same => (all x).2.2 same⟩

/-- **`OneTurn ⊨ answers T | (g.detectors + 1)·(g.detectors + g.edges) < 2^30`**: if some set of edges has the syndrome, there is an answer,
for each graph whose rows have fewer bits than this. -/
theorem answered [good : B.Good] (c : Compiles M text.cmd 0 p)
    {n : Size} (turning : text.cmd.turning = some n) (enough : n.val B ≤ turns)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Answered B.graph fun _ => (B.detectors + 1) * (B.detectors + B.graph.length) < 1073741824 := by
  intro T fits words
  obtain ⟨o, a, _⟩ := sure_set (P := text) (Q := Good B) (l := [.var 0, .bit 7]) c (by decide +kernel) (by decide +kernel) turning enough (about _ T)
    (right (syndrome_low (B := B) T) fun _ => ⟨rfl, fits⟩) sound sized
  exact ⟨o, a⟩

/-- **`OneTurn ⊨ corrects T | G.Covers T`**, where the order is the one for the syndrome of `T`: if the edges in `T` have happened, there is an
answer, and it is what `T` flips, for each set `T` such that no set of edges under `T` flips an observable silently. -/
theorem corrects [B.Good] (c : Compiles M text.cmd 0 p)
    {n : Size} (turning : text.cmd.turning = some n) (enough : n.val B ≤ turns)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Right B.graph fun T =>
      B.graph.Covers (key B (B.graph.syndrome T)) T ∧ (B.detectors + 1) * (B.detectors + B.graph.length) < 1073741824 :=
  ((answered c turning enough sound sized).mono fun _ h => h.2).covered (lowest c sound sized) syndrome_low fun _ h => h.1

/-! ## One error -/

open Meant
variable {i : Nat} {T : Choice}

theorem all_fired : ∀ {l : List Nat}, (∀ d ∈ l, s.testBit d = true) → fired s l = l.length
  | [], _ => rfl
  | d :: l, h => by
    have := all_fired (l := l) fun d m => h d (.tail _ m)
    unfold fired at this ⊢
    rw [sumAll_cons, this, h d (.head _), List.length_cons, Bool.toNat_true, Nat.add_comm]

theorem fired_filter : ∀ l : List Nat, fired s l = (l.filter s.testBit).length
  | [] => rfl
  | d :: l => by
    have := fired_filter l
    unfold fired at this ⊢
    rw [sumAll_cons, this]
    cases h : s.testBit d
    · rw [List.filter_cons_of_neg (by simp [h])]; simp
    · rw [List.filter_cons_of_pos h, List.length_cons, Bool.toNat_true, Nat.add_comm]

/-- If the detectors of `e` have fired and no others, an edge that does not come later than `e` flips the same detectors. -/
theorem same_ends [good : B.Good] (is : ∀ d, d ∈ B.ends e ↔ s.testBit d = true) (le : key B s i ≤ key B s e) : B.ends i ≐ B.ends e := by
  have all := all_fired fun d m => (is d).1 m
  have whole : fired s (B.ends e) + quiet s (B.ends e) = _ := either s.testBit _
  have parts : fired s (B.ends i) + quiet s (B.ends i) = _ := either s.testBit _
  have few := few_ends (B := B) e
  have few' := few_ends (B := B) i
  have inside : fired s (B.ends i) ≤ (B.ends e).length := by
    rw [fired_filter]
    exact not_longer (List.Pairwise.filter _ (good.nodup_ends i)) fun d m => (is d).2 (List.mem_filter.1 m).2
  unfold key at le
  have full : (B.ends i).filter s.testBit = B.ends i := by
    refine List.filter_eq_self.2 (List.length_filter_eq_length_iff.1 ?_)
    rw [← fired_filter]; omega
  have sub : ∀ d ∈ B.ends i, d ∈ B.ends e := fun d m => (is d).2 (List.mem_filter.1 (full.symm ▸ m)).2
  refine fun d => ⟨sub d, fun m => Classical.byContradiction fun no => ?_⟩
  have := not_longer (List.nodup_cons.2 ⟨no, good.nodup_ends i⟩) (l₂ := B.ends e) fun v m' => by
    rcases List.mem_cons.1 m' with rfl | m'
    · exact m
    · exact sub v m'
  rw [List.length_cons] at this
  omega

/-- **One error**: if each edge flips some detector, and no two edges flip the same ones, then no set of edges under one error flips an
observable silently: there is only the error itself. -/
theorem single [good : B.Good] (few : B.graph.count T ≤ 1) (apart : ∀ e < B.graph.length, ¬ B.ends e ≐ [] ∧ ∀ f < e, ¬ B.ends e ≐ B.ends f) :
    B.graph.Covers (key B (B.graph.syndrome T)) T := by
  intro z silent under
  rw [count_ones] at few
  suffices ∀ i < B.graph.length, z i = false by
    rw [flips_sum]
    exact xorAll_zero fun i m => by rw [this i (mem_between.1 m).2]; exact Nat.zero_mul _
  intro i hi
  cases one : z i with
  | false => rfl
  | true =>
    obtain ⟨e, he, te, le⟩ := under i hi one
    have fires : ∀ d, d ∈ B.ends e ↔ (B.graph.syndrome T).testBit d = true := fun d => by
      have bit := good.syndrome T d
      have only_one : xorAll (B.near d) (fun j => (T j).toNat) = xorAll (B.near d) fun j => if j = e then 1 else 0 := xorAll_congr fun j m => by
        by_cases h : j = e
        · subst h; simp [te]
        · cases tj : T j with
          | false => simp [h]
          | true => exact absurd (only few he (Board.mem_near.1 m).1 te tj) h
      rw [only_one, xorAll_one (Board.nodup_near d)] at bit
      simp only [Board.mem_near, he, true_and] at bit
      by_cases m : d ∈ B.ends e <;> cases h : (B.graph.syndrome T).testBit d <;> simp [m, h] at bit ⊢
    have same_as_e : ∀ j < B.graph.length, z j = true → j = e := fun j hj zj => by
      obtain ⟨e', he', te', le'⟩ := under j hj zj
      obtain rfl := only few he he' te te'
      have same := same_ends fires le'
      rcases Nat.lt_trichotomy j e' with l | h | l
      · exact absurd (fun v => (same v).symm) ((apart e' he).2 j l)
      · exact h
      · exact absurd same ((apart j hj).2 e' l)
    obtain rfl := same_as_e i hi one
    refine absurd (fun d => ⟨fun m => ?_, fun m => nomatch m⟩) (apart i hi).1
    have bit := good.syndrome z d
    have only_one : xorAll (B.near d) (fun j => (z j).toNat) = xorAll (B.near d) fun j => if j = i then 1 else 0 := xorAll_congr fun j m => by
      by_cases h : j = i
      · subst h; simp [one]
      · cases zj : z j with
        | false => simp [h]
        | true => exact absurd (same_as_e j (Board.mem_near.1 m).1 zj) h
    rw [only_one, xorAll_one (Board.nodup_near d), silent] at bit
    simp [Board.mem_near, hi, m] at bit

/-- **`OneTurn ⊨ corrects T | |T| ≤ 1 ∧ …`**: if at most one error has happened, there is an answer, and it is what the error flips, for each graph
where each edge flips some detector and no two edges flip the same ones. -/
theorem one_error [B.Good] (c : Compiles M text.cmd 0 p)
    {n : Size} (turning : text.cmd.turning = some n) (enough : n.val B ≤ turns)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Right B.graph fun T => B.graph.count T ≤ 1 ∧ (B.detectors + 1) * (B.detectors + B.graph.length) < 1073741824 ∧
      ∀ e < B.graph.length, ¬ B.ends e ≐ [] ∧ ∀ f < e, ¬ B.ends e ≐ B.ends f :=
  fun T h => corrects c turning enough sound sized T ⟨single h.1 h.2.2, h.2.1⟩

end DecoderProof.IR.Named.OneTurn
