import DecoderProof.EliminationText
import DecoderProof.Eliminate
import DecoderProof.Lowest
/-!
# Elimination in the order of the weights

The program takes the edges in the order of their weight.  Each edge is a row of bits, first the detectors that it flips, and then the edges in
it.  The rows that are there are added to it, so that it has no one where another row has its first one.  If something is left, it is a new row,
and if the syndrome has a one at the place of its first one, the row is added to the syndrome.  This is ordered statistics decoding of order 0,
and the weights can come from any other decoder.

`right` is the derivation, for any set `T` of edges: no edge of the correction is heavier than all edges of `T`, if both flip the same detectors.
The step of the proof is `Eliminate.heavier`: if something is left of the syndrome before the edge `e`, then `T` has an edge that comes later.
-/
namespace DecoderProof.IR.Named.Elimination
open Table BitRows Eliminate
variable {B : Board} {σ : State}

/-- What holds at the end, for any set `T`: the correction `x` has the syndrome, the answer is what it flips, and no edge of it is heavier than
all edges of `T`, if `T` has this syndrome, too. -/
def Good (B : Board) (s : Nat) (T : Choice) (σ : State) : Prop :=
  B.graph.syndrome (σ.bit 6) = s ∧ B.graph.observables (σ.bit 6) = σ.var 0 ∧ (B.graph.syndrome T = s → B.graph.Under B.weight T (σ.bit 6))

set_option linter.all false
set_option maxHeartbeats 4000000
theorem right [B.Good] {s : Nat} {T : Choice} {sure : Bool} (small : B.detectors * (B.detectors + B.graph.length) < 1073741824)
    (small' : B.graph.length * B.detectors < 1073741824) (edges : B.detectors + B.graph.length < 1073741824) (known : s < 2 ^ B.detectors)
    (light : ∀ i, B.weight i < 4294967296)
    (happens : sure = true → B.graph.syndrome T = s) :
    text.duties B sure (given s T 0) (Good B s T) ∧ text.before B sure (given s T 0) (Good B s T) (start s) := by
  have edgesD : B.detectors < 1073741824 := by omega
  have edgesE : B.graph.length < 1073741824 := by omega
  simp (maxSteps := 100000000) only [text, Proof.duties, Proof.before, does, Formula.holds, Term.val, Val.val, Size.val, State.set, State.setBit, State.setWord, start,
    Board.among, Board.list, write, Named.put, ↓ltu_ne, ↓ltu_eq, eval_ltu, eval_add, eval_sub, eval_mul, eval_and, eval_xor,
    xorAll_nil, xorAll_cons, did_val, given_did, given_bit, size_eq, put_xor, put_bit, put_not, put_if, is_one, is_zero, below_one, no_zero, same_bit, equal_words,
    List.mem_cons, forall_eq_or_imp, List.not_mem_nil, Bool.toNat_true, Bool.toNat_false,
    Nat.zero_le, Nat.zero_mul, Nat.zero_xor, Nat.xor_zero, Nat.zero_add, Nat.reduceEqDiff, Nat.reduceBEq, beq_self_eq_true, Bool.false_eq_true, Nat.not_lt_zero,
    false_implies, true_and, and_true, false_and, if_true, if_false, and_imp, forall_const, implies_true, not_false_eq_true, reduceIte, ne_eq, Nat.not_lt]
  repeat' first | with_reducible exact True.intro | with_reducible assumption | with_reducible apply And.intro | with_reducible intro
  -- places in registers
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 2 < B.detectors) edgesD] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 12 < B.graph.length) edgesE] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 41 < B.graph.length) edgesE] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 46 < B.detectors + B.graph.length) edges] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 71 < B.detectors) edgesD] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 90 < B.detectors + B.graph.length) edges] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 105 < B.detectors) edgesD] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 108 < B.detectors + B.graph.length) edges] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 123 < B.detectors) edgesD] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 125 < B.detectors + B.graph.length) edges] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 160 < B.detectors) edgesD] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 163 < B.graph.length) edgesE] at *
  all_goals try simp only [(place small (by with_reducible assumption : State.var _ 71 < B.detectors) (Nat.lt_add_right B.graph.length (by with_reducible assumption : State.var _ 71 < B.detectors))).1] at *
  all_goals try simp only [(place small (by with_reducible assumption : State.var _ 71 < B.detectors) (by with_reducible assumption : State.var _ 90 < B.detectors + B.graph.length)).1] at *
  all_goals try simp only [(place small (by with_reducible assumption : State.var _ 104 < B.detectors) (by with_reducible assumption : State.var _ 125 < B.detectors + B.graph.length)).1] at *
  all_goals try simp only [(place small' (by with_reducible assumption : State.var _ 40 < B.graph.length) (by with_reducible assumption : State.var _ 71 < B.detectors)).1] at *
  all_goals try simp only [(place small' (by with_reducible assumption : State.var _ 40 < B.graph.length) (by with_reducible assumption : State.var _ 104 < B.detectors)).1] at *
  all_goals try simp only [in_word edges (by with_reducible assumption : State.var _ 40 < B.graph.length)] at *
  all_goals try simp only [in_word edges (by with_reducible assumption : State.var _ 163 < B.graph.length)] at *
  all_goals try with_reducible assumption
  all_goals try omega
  -- the syndrome
  · exact start_more (by assumption) (by assumption) rfl
  · apply start_rest <;> assumption
  · exact start_more (by assumption) (by assumption) rfl
  · apply start_rest <;> assumption
  · apply start_open <;> assumption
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
  · exact least_old light (by assumption) (by assumption)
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
  · exact nothing (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (bits_near (by assumption) (happens (by assumption))) (by assumption)
  · exact stop_more (by assumption) (by assumption) (by assumption)
  -- the answer
  · rw [none_left, xorAll_nil]
  · exact read_more (by assumption) (by assumption) (by assumption)
  · simpa using read_flips (y := true) (by assumption)
  · exact read_more (by assumption) (by assumption) (by assumption)
  · exact read_none (by assumption)
  · exact finished known (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
  -- the start
  · rfl
  · rfl
  · rfl
  · rfl
  · rfl
/-! ## What the program promises -/

/-- What is known at the end is about the answer and the correction. -/
theorem about (s : Nat) (T : Choice) : About (some [.var 0, .bit 6]) (Good B s T) := by
  rintro _ ⟨⟩ σ τ same h
  have a := same.var 0 (.head _)
  have b := same.bit 6 (.tail _ (.head _))
  rw [Good, a, b]; exact h

variable {M : Plan} {turns : Nat} {p : Stmt}

/-- The numbers of the places are words. -/
theorem places (fits : (B.detectors + 1) * (B.detectors + B.graph.length) < 1073741824) :
    B.detectors * (B.detectors + B.graph.length) < 1073741824 ∧ B.graph.length * B.detectors < 1073741824 ∧ B.detectors + B.graph.length < 1073741824 := by
  rw [Nat.add_mul, Nat.one_mul] at fits
  have : B.graph.length * B.detectors ≤ B.detectors * (B.detectors + B.graph.length) := by
    rw [Nat.mul_comm]; exact Nat.mul_le_mul_left _ (Nat.le_add_left ..)
  omega

/-- **`Elimination ⊨ lowest`**: each answer belongs to a correction with the syndrome, and no edge of it is heavier than all edges of any other set
with this syndrome.  This is about every graph with fewer than `2^30` bits in the rows, and about the instructions that run. -/
theorem lowest [B.Good] (c : Compiles M text.cmd 0 p) (used : .weight ∈ M.keys) (fits : (B.detectors + 1) * (B.detectors + B.graph.length) < 1073741824)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Lowest B.graph B.detectors fun _ => B.weight := by
  obtain ⟨small, small', edges⟩ := places fits
  have each := every_set (P := text) (Q := Good B) (l := [.var 0, .bit 6]) c (by decide +kernel) about
    (fun s low T => right small small' edges low (weight_word c.first sized used) (fun h => nomatch h)) sound sized
  intro s low words o a
  obtain ⟨τ, rfl, all⟩ := each s low words o a
  exact ⟨τ.bit 6, (all fun _ => false).1, (all fun _ => false).2.1, fun x same => (all x).2.2 same⟩

/-- **`Elimination ⊨ answers`**: if some set of edges has the syndrome, there is an answer. -/
theorem answered [good : B.Good] (c : Compiles M text.cmd 0 p) (used : .weight ∈ M.keys) (fits : (B.detectors + 1) * (B.detectors + B.graph.length) < 1073741824)
    {n : Size} (turning : text.cmd.turning = some n) (enough : n.val B ≤ turns)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Answered B.graph fun _ => True := by
  obtain ⟨small, small', edges⟩ := places fits
  intro T _ words
  obtain ⟨o, a, _⟩ := sure_set (P := text) (Q := Good B) (l := [.var 0, .bit 6]) c (by decide +kernel) (by decide +kernel) turning enough (about _ T)
    (right small small' edges (syndrome_low (B := B) T) (weight_word c.first sized used) fun _ => rfl) sound sized
  exact ⟨o, a⟩

/-- **`Elimination ⊨ corrects T | G.Covers T`**: if the edges in `T` have happened, there is an answer, and it is what `T` flips, for each set `T`
such that no set of edges under `T` flips an observable silently. -/
theorem corrects [B.Good] (c : Compiles M text.cmd 0 p) (used : .weight ∈ M.keys) (fits : (B.detectors + 1) * (B.detectors + B.graph.length) < 1073741824)
    {n : Size} (turning : text.cmd.turning = some n) (enough : n.val B ≤ turns)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Right B.graph (B.graph.Covers B.weight) :=
  ((answered c used fits turning enough sound sized).mono fun _ _ => trivial).covered (lowest c used fits sound sized) syndrome_low fun _ h => h

end DecoderProof.IR.Named.Elimination
