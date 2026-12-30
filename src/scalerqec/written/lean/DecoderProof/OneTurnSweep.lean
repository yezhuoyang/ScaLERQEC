import DecoderProof.OneTurnSweepText
import DecoderProof.Sweep
import DecoderProof.NoMore
/-!
# One turn of belief propagation, elimination in its order, and a sweep

The program is `OneTurn`, which goes on: elimination looks at every edge, so that it finds a basis, and for each edge outside of the basis a silent set.  Then the
sweep tries the first solution, and the first solution with the silent set of one edge, and keeps the one with the fewest edges.

`right` is the derivation, one step for each line that is left of the invariants.  `sweeps` is what it promises for each graph and each syndrome: the correction has no
more edges than `T`, if at most one edge of `T` is outside of the basis.  `noMore` adds the reason why this is so for few errors, from `OneOutside.lean`: **the errors
of `T` come first, because more of their detectors have fired**.
-/
namespace DecoderProof.IR.Named.OneTurnSweep
open Table BitRows Eliminate OneTurn Outside Sweep
variable {B : Board}

/-- What holds at the end: the correction `x` has the syndrome, the answer is what it flips, and `x` has no more edges than any `T` with this syndrome
that has at most one edge outside of the basis. -/
def Good (B : Board) (s : Nat) (σ : State) : Prop :=
  B.graph.syndrome (σ.bit 8) = s ∧ B.graph.observables (σ.bit 8) = σ.var 0 ∧
    ∃ o, B.Basis s o ∧ ∀ T, B.graph.syndrome T = s → B.Once T o → B.graph.count (σ.bit 8) ≤ B.graph.count T

set_option linter.all false
set_option maxHeartbeats 4000000
theorem right [B.Good] {s : Nat} {T : Choice} {sure : Bool} (known : s < 2 ^ B.detectors)  (happens : sure = true → B.graph.syndrome T = s ∧ (B.detectors + 1) * (B.detectors + B.graph.length) < 1073741824) :
    text.duties B sure (given s T 0) (Good B s) ∧ text.before B sure (given s T 0) (Good B s) (start s) := by
  simp (maxSteps := 100000000) only [text, Proof.duties, Proof.before, does, Formula.holds, Term.val, Val.val, Size.val, State.set, State.setBit, State.setWord, start,
    Board.among, Board.list, write, Named.put, ↓ltu_ne, ↓ltu_eq, eval_ltu, eval_add, eval_sub, eval_mul, eval_and, eval_xor,
    xorAll_nil, xorAll_cons, sumAll_nil, sumAll_cons, given_did, given_bit, size_eq, put_xor, put_bit, put_not, put_if, is_one, is_zero, below_one, no_zero, same_bit, equal_words,
    List.mem_cons, forall_eq_or_imp, List.not_mem_nil, Bool.toNat_true, Bool.toNat_false,
    Nat.zero_le, Nat.zero_mul, Nat.zero_xor, Nat.xor_zero, Nat.zero_add, Nat.reduceEqDiff, Nat.reduceBEq, beq_self_eq_true, Bool.false_eq_true, Nat.not_lt_zero,
    false_implies, true_and, and_true, false_and, if_true, if_false, and_imp, forall_const, implies_true, not_false_eq_true, reduceIte, ne_eq, Nat.not_lt]
  repeat' first | with_reducible exact True.intro | with_reducible assumption | with_reducible apply And.intro | with_reducible intro
  -- places in registers
  all_goals try
    (have all := places (by with_reducible assumption)
     obtain ⟨small, small', edges, edgesD, edgesE⟩ := all)
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 1 < B.detectors) edgesD] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 12 < B.graph.length) edgesE] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 28 < B.graph.length) edgesE] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 64 < B.graph.length) edgesE] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 67 < B.detectors + B.graph.length) edges] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 81 < B.detectors) edgesD] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 106 < B.detectors + B.graph.length) edges] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 121 < B.detectors) edgesD] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 124 < B.detectors + B.graph.length) edges] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 161 < B.detectors + B.graph.length) edges] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 179 < B.detectors) edgesD] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 182 < B.graph.length) edgesE] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 189 < B.graph.length) edgesE] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 197 < B.graph.length) edgesE] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 202 < B.detectors) edgesD] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 206 < B.graph.length) edgesE] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 213 < B.graph.length) edgesE] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 215 < B.graph.length) edgesE] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 220 < B.graph.length) edgesE] at *
  all_goals try simp only [in_word edges (by with_reducible assumption : State.var _ 63 < B.graph.length)] at *
  all_goals try simp only [in_word edges (by with_reducible assumption : State.var _ 182 < B.graph.length)] at *
  all_goals try simp only [in_word edges (by with_reducible assumption : State.var _ 197 < B.graph.length)] at *
  all_goals try simp only [in_word edges (by with_reducible assumption : State.var _ 206 < B.graph.length)] at *
  all_goals try simp only [(place small (by with_reducible assumption : State.var _ 81 < B.detectors) (Nat.lt_add_right B.graph.length (by with_reducible assumption : State.var _ 81 < B.detectors))).1] at *
  all_goals try simp only [(place small (by with_reducible assumption : State.var _ 81 < B.detectors) (by with_reducible assumption : State.var _ 106 < B.detectors + B.graph.length)).1] at *
  all_goals try simp only [(place small (by with_reducible assumption : State.var _ 120 < B.detectors) (by with_reducible assumption : State.var _ 124 < B.detectors + B.graph.length)).1] at *
  all_goals try simp only [(place small (by with_reducible assumption : State.var _ 120 < B.detectors) (by with_reducible assumption : State.var _ 161 < B.detectors + B.graph.length)).1] at *
  all_goals try simp only [(place small' (by with_reducible assumption : State.var _ 63 < B.graph.length) (by with_reducible assumption : State.var _ 81 < B.detectors)).1] at *
  all_goals try simp only [(place small' (by with_reducible assumption : State.var _ 63 < B.graph.length) (by with_reducible assumption : State.var _ 120 < B.detectors)).1] at *
  all_goals try simp only [(place small' (by with_reducible assumption : State.var _ 189 < B.graph.length) (by with_reducible assumption : State.var _ 202 < B.detectors)).1] at *
  all_goals try simp only [(place small (by with_reducible assumption : State.var _ 202 < B.detectors) (Nat.add_lt_add_left (by with_reducible assumption : State.var _ 206 < B.graph.length) B.detectors)).1] at *
  all_goals try with_reducible assumption
  all_goals try omega
  -- the syndrome
  · exact start_more (by assumption) (by assumption) rfl
  · apply start_rest <;> assumption
  -- the order after one turn
  · apply OneTurn.less <;> assumption
  · apply more <;> assumption
  · apply keys_more <;> assumption
  -- before the first edge no row has a one, and no edge is done
  · apply start_row <;> assumption
  · apply start_low <;> assumption
  · apply start_zero <;> assumption
  · apply no_edge <;> assumption
  · apply start_used <;> assumption
  · apply start_used_edge <;> assumption
  · apply not_row <;> assumption
  · apply absent <;> assumption
  · apply absent <;> assumption
  · apply start_by <;> assumption
  · apply not_by <;> assumption
  · apply no_by <;> assumption
  · apply not_done <;> assumption
  · exact none_done (by assumption)
  · apply not_done <;> assumption
  · apply absent <;> assumption
  · exact .inl trivial
  -- the edge `e` with the least weight among the others
  · exact least_new (by assumption) (by assumption)
  · exact least_old (key_word (by assumption) (by assumption) (by assumption) (by assumption)) (by assumption) (by assumption)
  · have least := chosen (by assumption) (by assumption) (by assumption) (by assumption)
    exact least.1
  · have least := chosen (by assumption) (by assumption) (by assumption) (by assumption)
    exact least.2 _ (by assumption) (by assumption)
  -- the new row begins as the edge `e`
  · exact row_first (by assumption) (by assumption)
  · exact Board.Good.ends_lt inferInstance (by assumption)
  · apply whole_first <;> assumption
  · exact whole_step (by assumption) (by assumption)
  · apply by_now <;> assumption
  · apply by_now <;> assumption
  · apply new_whole <;> assumption
  · exact new_only (B := B) (by assumption) (by assumption) (by assumption)
  · apply own_none <;> assumption
  -- the rows that are there are added, one after the other
  · exact (place small (by assumption) (Nat.lt_add_right _ (by assumption))).2
  · apply by_next <;> assumption
  · exact before_more (by assumption) (.inr (by assumption)) (by assumption) (by assumption)
  · apply both_ways <;> assumption
  · apply by_next <;> assumption
  · exact before_more (by assumption) (.inl (by assumption)) (by assumption) (by assumption)
  · exact (place small (by assumption) (by assumption)).2
  -- one entry more of the sum
  · apply row_step <;> assumption
  · apply basis_step <;> assumption
  · apply low_step <;> assumption
  · exact sum_step (by assumption) (by assumption)
  · apply place_step <;> assumption
  -- the row `d` is in the sum for `e` now
  · exact (place small' (by assumption) (by assumption)).2
  · apply by_later <;> assumption
  · apply by_else <;> assumption
  · apply by_on <;> assumption
  · apply light_added <;> assumption
  · apply span_new <;> assumption
  · apply basis_new <;> assumption
  · apply row_added <;> assumption
  · exact before_more (by assumption) (.inl (half_last (by assumption) (by assumption) (by assumption))) (by assumption) (by assumption)
  · apply own_more <;> assumption
  -- the first one in the new row
  · exact .inl trivial
  · exact first_new (by assumption) (by assumption) (by assumption)
  · exact first_old (by assumption) (by assumption) (by assumption)
  -- its row is not in use yet
  · apply unused_sum <;> assumption
  · apply unused <;> assumption
  · solve_by_elim
  · solve_by_elim
  · exact .inr (by solve_by_elim)
  · apply before_last <;> assumption
  · solve_by_elim
  -- without a new row, the rows that are there have the detectors of `e`
  · apply still_done <;> assumption
  · apply by_left <;> assumption
  · exact order_more (by assumption) ⟨(by assumption), (by assumption)⟩ (by assumption) (by assumption) (by assumption) (by assumption)
  · apply count_next <;> assumption
  · exact span_empty (by assumption) (by assumption) (first_none (by assumption) (by assumption) (by assumption) (by assumption)) (by assumption) (by assumption) (by assumption)
  -- one entry more of the new row
  · exact (place small (by assumption) (by assumption)).2
  · apply write_same <;> assumption
  · apply write_row <;> assumption
  · exact write_low (by assumption) (first_last (by assumption) (by assumption)).2 (by assumption) (by assumption) (by assumption)
  · apply write_none <;> assumption
  · apply write_basis <;> assumption
  · exact used_write (by assumption) (by assumption) (Nat.le_add_right ..) (by assumption) (by assumption)
  · apply used_write_edge <;> assumption
  · apply write_left <;> assumption
  · apply write_left <;> assumption
  · apply write_used <;> assumption
  · exact write_on (by assumption) (first_last (by assumption) (by assumption)).1 (by assumption) (by assumption) (by assumption) (by assumption)
  · apply write_light <;> assumption
  · exact write_span (by assumption) (by assumption) (Nat.le_add_right ..) (by assumption) (by assumption) (by assumption) (by assumption)
  · apply write_edges <;> assumption
  · apply write_own <;> assumption
  -- the row is not in the first solution
  · exact (place small' (by assumption) (by assumption)).2
  · apply row_last <;> assumption
  · exact none_last (by assumption) (by assumption) (by assumption) (first_last (by assumption) (by assumption)).1 (by assumption) (by assumption) (by assumption)
  · apply basis_last <;> assumption
  · apply free_last <;> assumption
  · apply basis_done <;> assumption
  · apply by_last <;> assumption
  · exact by_on (by assumption) (by assumption) (written (by assumption) (by assumption) (by assumption) (first_last (by assumption) (by assumption)).1) (by assumption) (by assumption) (by assumption)
  · apply light_new <;> assumption
  · exact order_more (by assumption) ⟨(by assumption), (by assumption)⟩ (by assumption) (by assumption) (by assumption) (by assumption)
  · apply count_next <;> assumption
  · apply span_more <;> assumption
  · apply edges_more <;> assumption
  -- it is: one entry more of the first solution
  · exact (place small (by assumption) (by assumption)).2
  · exact sum_step (by assumption) (by assumption)
  · apply edge_sum_step <;> assumption
  · apply taken_free <;> assumption
  · exact place_step (by assumption) (written (by assumption) (by assumption) (by assumption) (first_last (by assumption) (by assumption)).1)
  · exact (place small' (by assumption) (by assumption)).2
  · apply row_last <;> assumption
  · exact none_last (by assumption) (by assumption) (by assumption) (first_last (by assumption) (by assumption)).1 (by assumption) (by assumption) (by assumption)
  · apply basis_last <;> assumption
  · apply used_more <;> assumption
  · apply used_more_edge <;> assumption
  · exact free_last (by assumption) (half_last (by assumption) (by assumption) (by assumption)) (by assumption) (by assumption)
  · exact used_on (by assumption) (written (by assumption) (by assumption) (by assumption) (first_last (by assumption) (by assumption)).1) (by assumption) (by assumption)
  · apply basis_done <;> assumption
  · apply by_last <;> assumption
  · exact by_on (by assumption) (by assumption) (written (by assumption) (by assumption) (by assumption) (first_last (by assumption) (by assumption)).1) (by assumption) (by assumption) (by assumption)
  · apply light_new <;> assumption
  · exact order_more (by assumption) ⟨(by assumption), (by assumption)⟩ (by assumption) (by assumption) (by assumption) (by assumption)
  · apply count_next <;> assumption
  · apply span_more <;> assumption
  · apply edges_more <;> assumption
  -- after the last edge nothing is left of the syndrome
  · exact nothing_left (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (bits_near (by assumption) (happens (by assumption)).1) (by assumption)
  · exact stop_more (by assumption) (by assumption) (by assumption)
  -- the first solution
  · rfl
  · exact read_more (by assumption) rfl (by assumption)
  · apply count_one <;> assumption
  · exact read_more (by assumption) rfl (by assumption)
  · apply count_none <;> assumption
  · apply start_solution <;> assumption
  · apply count_all <;> assumption
  · apply count_first <;> assumption
  -- the first solution with the silent set of the edge `e`
  · exact try_first (by assumption) (by assumption)
  · apply try_start <;> assumption
  · exact (place small' (by assumption) (by assumption)).2
  · apply try_skip <;> assumption
  · exact (place small (by assumption) (Nat.add_lt_add_left (by assumption) _)).2
  · exact try_step (by assumption) (by assumption)
  · apply try_added <;> assumption
  -- how many edges it has, and whether it is kept
  · rfl
  · apply count_up <;> assumption
  · apply count_same <;> assumption
  · exact best_more (by assumption) (Nat.le_refl _) (by assumption) (by assumption) (try_all (n := B.graph.length) (by assumption) (by assumption) (by assumption)) (by assumption) (by assumption) (by assumption)
  · apply copy_more <;> assumption
  · exact taken_syndrome (fun r hr => tried_syndrome (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) hr) (try_all (n := B.graph.length) (by assumption) (by assumption) (by assumption)) (by assumption) (by assumption) (Nat.le_refl _) (by assumption)
  · apply taken_count <;> assumption
  · exact best_more (by assumption) (Nat.le_of_lt (by assumption)) (Nat.le_refl _) (by assumption) (try_all (n := B.graph.length) (by assumption) (by assumption) (by assumption)) (by assumption) (by assumption) (by assumption)
  -- the answer
  · rfl
  · apply flips_one <;> assumption
  · apply flips_none <;> assumption
  · exact swept known (by assumption) (fun i h => key_is (by assumption) (by assumption) (by assumption) h)
      (Sweep.known (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption))
      (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
  · exact (happens (by assumption)).2
  -- the start
  · exact Bool.false_and _
  · exact Bool.false_and _
  · exact Bool.false_and _
  · exact Bool.false_and _
  · exact Bool.false_and _
  · exact Bool.false_and _
  · exact Bool.true_and _

/-! ## What the program promises -/

/-- What is known at the end is about the answer and the correction. -/
theorem about (s : Nat) : About (some [.var 0, .bit 8]) (Good B s) := by
  rintro _ ⟨⟩ σ τ same h
  have a := same.var 0 (.head _)
  have b := same.bit 8 (.tail _ (.head _))
  rw [Good, a, b]; exact h

variable {M : Plan} {turns : Nat} {p : Stmt}

/-- **For every graph and every syndrome** an answer belongs to errors with this syndrome, and they are no more than any `T` with this syndrome that has at most
one error outside of the basis.  This is about the instructions that run. -/
theorem sweeps [B.Good] (c : Compiles M text.cmd 0 p) (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Sweeps B := by
  have each := every_set (P := text) (Q := fun s _ => Good B s) (l := [.var 0, .bit 8]) c (by decide +kernel) (fun s _ => about s)
    (fun s low T => right low (fun h => nomatch h)) sound sized
  intro s low words o a
  obtain ⟨τ, rfl, all⟩ := each s low words o a
  exact ⟨τ.bit 8, all fun _ => false⟩

/-- **`OneTurnSweep ⊨ answers T | (g.detectors + 1)·(g.detectors + g.edges) < 2^30`**: if some set of edges has the syndrome, there is an answer,
for each graph whose rows have fewer bits than this. -/
theorem answered [good : B.Good] (c : Compiles M text.cmd 0 p) {n : Size} (turning : text.cmd.turning = some n) (enough : n.val B ≤ turns)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Answered B.graph fun _ => (B.detectors + 1) * (B.detectors + B.graph.length) < 1073741824 := by
  intro T fits words
  obtain ⟨o, a, _⟩ := sure_set (P := text) (Q := fun s _ => Good B s) (l := [.var 0, .bit 8]) c (by decide +kernel) (by decide +kernel) turning enough (about _)
    (right (T := T) (syndrome_low (B := B) T) fun _ => ⟨rfl, fits⟩) sound sized
  exact ⟨o, a⟩

/-- **No more errors than those that happened**, for at most three errors, or two if the graph is only `Sparse`: the errors come first, because more of their
detectors have fired. -/
theorem noMore [B.Good] (c : Compiles M text.cmd 0 p) {n : Size} (turning : text.cmd.turning = some n) (enough : n.val B ≤ turns)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) (sparse : B.Sparse)
    (fits : (B.detectors + 1) * (B.detectors + B.graph.length) < 1073741824) :
    (tabled M B turns p).promising.NoMore B.graph fun T => B.graph.count T ≤ 2 ∨ B.graph.count T ≤ 3 ∧ B.Thin :=
  (sweeps c sound sized).noMore (fun T few o basis a la b lb ta tb oa ob => one_outside sparse (by omega) (fun three => (few.resolve_left (by omega)).2) basis la lb ta tb oa ob)
    fun T _ => answered c turning enough sound sized T fits
end DecoderProof.IR.Named.OneTurnSweep
