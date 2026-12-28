import DecoderProof.FewestText
import DecoderProof.Nodes
import DecoderProof.Fewer
/-!
# All sets with few edges, the small ones first

The program numbers the nodes of a tree level by level.  A node is a set of edges, and its children are this set with one more edge: one child for each
edge at a detector that is still lit.  The first node whose set has the syndrome is the answer.

`right` is the derivation, for any set `T` of edges.  As long as nothing is found, a node whose set is in `T` is still to come, and it has as many edges
as its level says.  The step of the proof is `Nodes.opened`: if the set of the node is in `T` and a detector is lit, one of the edges at this detector is
in `T` and not in the set.  So one of the children is in `T`, too.
-/
namespace DecoderProof.IR.Named.Fewest
open Table BitRows Eliminate Nodes
variable {B : Board} {σ : State}

/-- The set of the node that is found. -/
def found (B : Board) (σ : State) : Choice := fun i => σ.bit 2 (σ.var 1 * B.graph.length + i)

/-- What holds at the end, for any set `T`: the set that is found has the syndrome, the answer is what it flips, and it has at most as many edges as `T`,
if `T` has this syndrome, too. -/
def Good (B : Board) (s : Nat) (T : Choice) (σ : State) : Prop :=
  B.graph.syndrome (found B σ) = s ∧ B.graph.observables (found B σ) = σ.var 0 ∧ (B.graph.syndrome T = s → B.graph.count (found B σ) ≤ B.graph.count T)

set_option linter.all false
set_option maxHeartbeats 4000000
theorem right [B.Good] {s : Nat} {T : Choice} {sure : Bool} (known : s < 2 ^ B.detectors) (small : B.detectors < 4294967296)
    (happens : sure = true → B.graph.syndrome T = s ∧ B.graph.count T ≤ 4 ∧ B.graph.length < 1048576 ∧ ∀ d, d < B.detectors → (B.near d).length ≤ 6) :
    text.duties B sure (given s T 0) (Good B s T) ∧ text.before B sure (given s T 0) (Good B s T) (start s) := by
  simp (maxSteps := 100000000) only [text, Proof.duties, Proof.before, does, Formula.holds, Term.val, Val.val, Size.val, State.set, State.setBit, State.setWord, start,
    Board.among, Board.list, write, Named.put, ↓ltu_ne, ↓ltu_eq, eval_ltu, eval_add, eval_sub, eval_mul, eval_and, eval_xor,
    xorAll_nil, xorAll_cons, sumAll_nil, sumAll_cons, did_val, given_did, given_bit, size_eq, put_xor, put_bit, put_not, put_if, is_one, is_zero, below_one, no_zero, same_bit, equal_words,
    List.mem_cons, forall_eq_or_imp, List.not_mem_nil, Bool.toNat_true, Bool.toNat_false,
    Nat.zero_le, Nat.zero_mul, Nat.zero_xor, Nat.xor_zero, Nat.zero_add, Nat.reduceEqDiff, Nat.reduceBEq, beq_self_eq_true, Bool.false_eq_true, Nat.not_lt_zero,
    false_implies, true_and, and_true, false_and, if_true, if_false, and_imp, forall_const, implies_true, not_false_eq_true, reduceIte, ne_eq, Nat.not_lt]
  repeat' first | with_reducible exact True.intro | with_reducible assumption | with_reducible apply And.intro | with_reducible intro
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 4 < 1555) (by decide), (word_children (by with_reducible assumption : State.var _ 4 < 1555)).1, (word_children (by with_reducible assumption : State.var _ 4 < 1555)).2] at *
  all_goals try simp only [next_of (by with_reducible assumption : State.var _ 20 < B.detectors) small] at *
  all_goals try simp only [next_of (by with_reducible assumption : State.var _ 38 < B.detectors) small] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 24 < B.graph.length) (Nat.lt_trans (by with_reducible assumption) (by decide : 1048576 < 1073741824))] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 40 < B.graph.length) (Nat.lt_trans (by with_reducible assumption) (by decide : 1048576 < 1073741824))] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 99 < B.graph.length) (Nat.lt_trans (by with_reducible assumption) (by decide : 1048576 < 1073741824))] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 54 < 6) (by decide), word_child (by with_reducible assumption : State.var _ 4 < 1555) (by with_reducible assumption : State.var _ 54 < 6)] at *
  all_goals try simp only [next_word (by with_reducible assumption : State.var _ 72 < 1555) (by decide)] at *
  all_goals try simp only [(inside_row (by with_reducible assumption : State.var _ 4 < 1555) (by with_reducible assumption : State.var _ 24 < B.graph.length) (by with_reducible assumption)).1] at *
  all_goals try simp only [(inside_row (by with_reducible assumption : State.var _ 4 < 1555) (by with_reducible assumption : State.var _ 40 < B.graph.length) (by with_reducible assumption)).1] at *
  all_goals try simp only [(inside_row (by with_reducible assumption : State.var _ 1 < 1555) (by with_reducible assumption : State.var _ 99 < B.graph.length) (by with_reducible assumption)).1] at *
  all_goals try simp only [(inside_row (by with_reducible assumption : State.var _ 72 < 1555) (by with_reducible assumption : _ < B.graph.length) (by with_reducible assumption)).1] at *
  all_goals try simp only [(child_place (by with_reducible assumption : State.var _ 4 < 259) (by with_reducible assumption : State.var _ 54 < 6) (by with_reducible assumption : State.var _ 40 < B.graph.length) (by with_reducible assumption)).1] at *
  all_goals try with_reducible assumption
  all_goals try omega
  -- a node that is not there
  · exact before_next (by assumption) (by assumption) (by assumption)
  · exact skipped (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
  -- what is left of the syndrome
  · exact start_more (by assumption) (by assumption) rfl
  · exact edges_first (by assumption) (by assumption) (by assumption)
  · exact (inside_row (by assumption) (by assumption) (by assumption)).2
  · exact edge_starts (by assumption) (by assumption)
  · first | exact ends_next (by assumption) (by assumption) | exact ends_done (x := fun i => State.bit _ 2 (State.var _ 4 * B.graph.length + i)) (by assumption) (by assumption) (by assumption) (by assumption) | exact ends_none (x := fun i => State.bit _ 2 (State.var _ 4 * B.graph.length + i)) (by assumption) (by assumption) (by assumption)
  · first | exact ends_next (by assumption) (by assumption) | exact ends_done (x := fun i => State.bit _ 2 (State.var _ 4 * B.graph.length + i)) (by assumption) (by assumption) (by assumption) (by assumption) | exact ends_none (x := fun i => State.bit _ 2 (State.var _ 4 * B.graph.length + i)) (by assumption) (by assumption) (by assumption)
  · first | exact ends_next (by assumption) (by assumption) | exact ends_done (x := fun i => State.bit _ 2 (State.var _ 4 * B.graph.length + i)) (by assumption) (by assumption) (by assumption) (by assumption) | exact ends_none (x := fun i => State.bit _ 2 (State.var _ 4 * B.graph.length + i)) (by assumption) (by assumption) (by assumption)
  -- a detector that is lit
  · exact .inl trivial
  · exact lit_new (by assumption)
  · exact lit_old (by assumption) (by assumption)
  -- none is lit: the node is found
  · exact before_next (by assumption) (by assumption) (by assumption)
  · exact lit_none (by assumption) (by assumption) (by assumption) (equal_of (by assumption)) (by assumption) (by assumption) (by assumption)
  · exact fewest (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
  -- one is lit
  · exact lit_lt (by assumption) (by assumption) (by assumption)
  · exact opened (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
  · exact leaf (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
  -- the row of the node into the rows of its children
  · solve_by_elim
  · solve_by_elim
  · exact (child_place (by assumption) (by assumption) (by assumption) (by assumption)).2
  · exact (inside_row (by assumption) (by assumption) (by assumption)).2
  · exact copy_left (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
  · exact copy_now (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
  · exact few_kept (by assumption) (by assumption) (Nat.le_add_right ..) (by assumption) (by assumption) (by assumption)
  · exact copy_kept (by assumption) (by assumption) (Nat.le_add_right ..) (by assumption) (by assumption) (by assumption)
  · exact copy_next (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
  · solve_by_elim
  -- a child for each edge at the detector
  · exact (Board.mem_near.1 (by assumption)).1
  · exact (looked (by assumption)).2
  · exact (looked (by assumption)).1
  · solve_by_elim
  · exact copied (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
  · solve_by_elim
  · exact child_sure (by assumption) ((happens (by assumption)).2.2.2 _ (by assumption))
  · rw [(inside_row (by omega : State.var _ 72 < 1555) (by assumption : _ < B.graph.length) (by assumption)).1]; exact (inside_row (by omega) (by assumption) (by assumption)).2
  · rw [if_neg (by omega)]; assumption
  · exact child_there (by assumption) (by assumption) (by assumption)
  · rw [(inside_row (by assumption : State.var _ 72 < 1555) (by assumption : _ < B.graph.length) (by assumption)).1]; exact child_rows (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
  · exact child_few (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
  · exact child_open (by solve_by_elim) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
  -- after the last one
  · exact child_last (by assumption) (by assumption) (by assumption) (by assumption)
  · exact closed (by solve_by_elim)
  -- the answer
  · exact sure_found (by assumption) (by assumption) (by assumption) (bits_near (by assumption) (happens (by assumption)).1) (happens (by assumption)).2.1 rfl
  · rfl
  · exact (inside_row (by assumption) (by assumption) (by assumption)).2
  · exact read_yes (by assumption) (by assumption)
  · exact read_no (by assumption) (by assumption)
  · exact Nodes.finished known (by assumption) (by assumption) (by assumption) (by assumption) (by assumption) (by assumption)
  -- before the first node
  · exact (happens (by assumption)).2.2.1
  · exact first_before (by assumption)
  · exact first_size fun _ => rfl
  · exact first_from
  · exact absurd trivial (by assumption)
  · exact absurd trivial (by assumption)
  · exact absurd trivial (by assumption)
  · exact Bool.true_and _

/-- What is known at the end is about the answer, the node and the sets. -/
theorem about (s : Nat) (T : Choice) : About (some [.var 0, .var 1, .bit 2]) (Good B s T) := by
  rintro _ ⟨⟩ σ τ same h
  have a := same.var 0 (.head _)
  have m := same.var 1 (.tail _ (.head _))
  have b := same.bit 2 (.tail _ (.tail _ (.head _)))
  unfold Good found at *; rw [a, m, b]; exact h

variable {M : Plan} {turns : Nat} {p : Stmt}

/-- **`Fewest ⊨ fewest`**: each answer is what a set with the syndrome flips, and no other set with this syndrome has fewer edges.  This is about every
graph, and about the instructions that run. -/
theorem fewest [B.Good] (c : Compiles M text.cmd 0 p) (used : .size .detectors ∈ M.keys)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Fewest B.graph B.detectors := by
  have each := every_set (P := text) (Q := Good B) (l := [.var 0, .var 1, .bit 2]) c (by decide +kernel) about
    (fun s low T => right low (size_word c.first sized used) (fun h => nomatch h)) sound sized
  intro s low words o a
  obtain ⟨τ, rfl, all⟩ := each s low words o a
  exact ⟨found B τ, (all fun _ => false).1, (all fun _ => false).2.1, fun x same => (all x).2.2 same⟩

/-- **There is an answer** if a set with at most four edges has the syndrome, for each graph with at most six edges at each detector. -/
theorem answered [good : B.Good] (c : Compiles M text.cmd 0 p) (used : .size .detectors ∈ M.keys)
    {n : Size} (turning : text.cmd.turning = some n) (enough : n.val B ≤ turns)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Answered B.graph fun T =>
      B.graph.count T ≤ 4 ∧ B.graph.length < 1048576 ∧ ∀ d, d < B.detectors → (B.near d).length ≤ 6 := by
  intro T fits words
  obtain ⟨o, a, _⟩ := sure_set (P := text) (Q := Good B) (l := [.var 0, .var 1, .bit 2]) c (by decide +kernel) (by decide +kernel) turning enough (about _ T)
    (right (syndrome_low (B := B) T) (size_word c.first sized used) fun _ => ⟨rfl, fits⟩) sound sized
  exact ⟨o, a⟩

end DecoderProof.IR.Named.Fewest
