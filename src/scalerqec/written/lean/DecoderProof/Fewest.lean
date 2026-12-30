import DecoderProof.FewestText
import DecoderProof.Steps
import DecoderProof.Fewer
/-!
# The first smallest set, by a search with a stack

`Fewest(K, q)` allows 0 edges, then 1, and so on up to `K`.  At each level it takes the first detector that is still lit and tries the edges there, at most `2^q`.

`right` is the derivation, for any set `T` of edges and for every `K` and `q`.  There is no induction over `K`: the levels are numbers in the invariants.  They
say that a set `T` with this syndrome has at least `m` edges, where `m` are allowed now.  If it has `m`, then `T` is still to come (`Order.Comes`): at some level the
chosen edges are those of `T` with the smallest numbers, and no edge of `T` has been tried there.  The step of the proof is `Order.now_or_above`: a lit detector has
an edge of `T` that is not chosen.  `Levels.enough` says that this edge passes the test of the program, so it is not left out.

`first` is what follows at the end: the answer is what the first smallest set flips (`Order.is_first`).  So the search has no choice that its promise leaves open.
-/
namespace DecoderProof.IR.Named.Fewest
open Table BitRows Eliminate Levels Order
variable {B : Board} {σ : State}

/-- What holds at the end, for any set `T`: the chosen edges have the syndrome, the answer is what they flip, and what the invariants say about `T`
(`Order.Ended`).  The syndrome is the array 0 and the chosen edges are the array 1, `e` is the array 3 and `tried` the array 4, and `j` and `m` are the numbers 18 and 17. -/
def Good (B : Board) (K s : Nat) (T : Choice) (σ : State) : Prop :=
  (B.graph.syndrome (σ.bit 1) = s ∧ B.graph.observables (σ.bit 1) = σ.var 0) ∧ (∀ d, d < B.detectors → σ.bit 0 d = s.testBit d) ∧
    Order.Ended B (σ.bit 0) T (σ.bit 1) (σ.word 3) (σ.word 4) (K + 2) (σ.var 18) (σ.var 17)

/-! ## Conditions in registers -/

theorem not_if {a : Prop} [Decidable a] : ((if a then 1 else 0) ^^^ 1) = if ¬a then 1 else 0 := by by_cases h : a <;> simp [h]
theorem and_if {a b : Prop} [Decidable a] [Decidable b] : ((if a then 1 else 0) &&& if b then 1 else 0) = if a ∧ b then 1 else 0 := by
  by_cases h : a <;> by_cases k : b <;> simp [h, k]
theorem if_zero {a : Prop} [Decidable a] : ((if a then 1 else 0) = 0) = ¬a := by by_cases h : a <;> simp [h]

/-- What the derivation knows: one of the invariants, or a condition of the program. -/
local macro "⋆" : term => `(by first | with_reducible assumption | assumption)
/-- The sums `… + 1` in registers are the sums of numbers. -/
local macro "words" : tactic => `(tactic| simp (disch := omega) only [up] at *)

set_option linter.all false
set_option maxHeartbeats 4000000
theorem right [good : B.Good] {K q s : Nat} {T : Choice} {sure : Bool} (hq : 2 ≤ q) (hq' : q < 20) (hK : K < 2000) (fits : total K q < 4294967296)
    (known : s < 2 ^ B.detectors) (small : B.detectors < 4294967296)
    (happens : sure = true → B.graph.syndrome T = s ∧ B.graph.count T ≤ K ∧ B.graph.length < 1048576 ∧ B.detectors < 1048576 ∧ ∀ d, d < B.detectors → (B.near d).length ≤ 2 ^ q) :
    (text K q).duties B sure (given s T 0) (Good B K s T) ∧ (text K q).before B sure (given s T 0) (Good B K s T) (start s) := by
  simp (maxSteps := 100000000) only [text, Proof.duties, Proof.before, does, Formula.holds, Term.val, Val.val, Size.val, State.set, State.setBit, State.setWord, start,
    Board.among, Board.list, write, Named.put, ↓ltu_ne, ↓ltu_eq, eval_ltu, eval_add, eval_sub, eval_mul, eval_and, eval_xor,
    xorAll_nil, xorAll_cons, sumAll_nil, sumAll_cons, did_val, given_did, given_bit, size_eq, put_xor, put_bit, put_not, put_if, is_one, is_zero, below_one, no_zero, same_bit, equal_words, not_if, and_if, if_zero, Classical.not_not, (rfl : (0 % 2 == 1) = false), Bool.false_and,
    List.mem_cons, forall_eq_or_imp, List.not_mem_nil, Bool.toNat_true, Bool.toNat_false,
    Nat.zero_le, Nat.zero_mul, Nat.zero_xor, Nat.xor_zero, Nat.zero_add, Nat.reduceEqDiff, Nat.reduceBEq, beq_self_eq_true, Bool.false_eq_true, Nat.not_lt_zero,
    false_implies, true_and, and_true, false_and, if_true, if_false, and_imp, forall_const, implies_true, not_false_eq_true, reduceIte, ne_eq, Nat.not_lt]
  repeat' first | with_reducible exact True.intro | with_reducible assumption | with_reducible apply And.intro | with_reducible intro
  -- the most detectors at an edge
  · exact count_more ⋆ ⋆
  · exact count_all ⋆
  · exact most_new ⋆ ⋆ ⋆ ⋆
  · omega
  · exact most_old ⋆ ⋆ ⋆ ⋆
  · omega
  -- before the first turn
  · exact copied_one ⋆ ⋆
  · omega
  · exact (⋆ : ∀ d, d < _ → (sumAll (B.ends d) fun _ => 1) ≤ _) _ (by omega)
  · exact Nat.le_refl _
  · omega
  · exact first_left ⋆ ⋆ ⋆ ⋆
  · exact Levels.sum_none ⋆
  · exact never ⋆ ⋆ ⋆
  · omega
  · exfalso; omega
  · omega
  · exact .inl (if_pos (by omega))
  · exfalso; omega
  · exfalso; omega
  · exfalso; omega
  · exact ⟨0, by omega, ⟨Nat.le_refl 0, fun _ _ _ _ => by omega⟩, .inl (if_pos rfl)⟩
  · exact (⋆ : ¬True ∨ False).elim (absurd trivial) False.elim
  · exact Nat.le_of_eq (if_pos (by omega))
  · exact .inl ⟨if_pos (by omega), if_pos (by omega)⟩
  · exact .inr first_turns
  -- the edge that has moved changes its detectors
  · have := (⋆ : (∀ d, d < B.detectors → (sumAll (B.near d) fun _ => 1) ≤ 2 ^ q) → (_ ∨ _) ∨ _) (near_few (happens ⋆).2.2.2.2); omega
  · exact moved ⋆ ⋆ ⋆
  · omega
  · rw [back (m := total K q) ⋆ ⋆ ⋆]; exact (⋆ : (∀ d, d < B.detectors → _) → (_ ∨ _) ∨ _) ⋆
  · exact not_moved ⋆ ⋆ ⋆
  · rfl
  · exact .inl trivial
  · omega
  · rw [back (m := total K q) ⋆ ⋆ ⋆]; exact (⋆ : (∀ d, d < B.detectors → _) → (_ ∨ _) ∨ _) ⋆
  · exact ends_next ⋆ ⋆
  · rfl
  · exact .inl trivial
  -- the first detector that is lit
  · exact lit_next ⋆ ⋆ ⋆ ⋆
  · exact lit_new ⋆ ⋆ ⋆ ⋆ ⋆
  · omega
  · exact lit_next ⋆ ⋆ ⋆ ⋆
  · exact lit_kept ⋆ (by omega) ⋆ ⋆
  · omega
  · exact lit_stay ⋆ ⋆ ⋆ ⋆
  · exact lit_skip ⋆ ⋆ ⋆
  · omega
  -- none is lit: the set is found
  · omega
  · exact next_none ⋆ (Nat.le_refl _) ⋆
  · exact none_lit ⋆ ⋆ ⋆ ⋆ ⋆ ⋆
  · exact .inl (.inl trivial)
  -- the edges to try there
  · omega
  · exact (lit_there ⋆ ⋆).1.1
  · exact Nat.le_refl _
  · exact ⟨_, ⋆, rfl⟩
  · exact .inr ⟨_, ⋆, rfl⟩
  · exact list_room ⋆ (lit_there ⋆ ⋆).1.1 (happens ⋆).2.2.2.2
  · exact list_more ⋆
  · exact (listed_yes ⋆ ⋆ ⋆ ⋆ ⋆ ⋆).1.1.1
  · exact (listed_yes ⋆ ⋆ ⋆ ⋆ ⋆ ⋆).1.1.2
  · exact (listed_yes ⋆ ⋆ ⋆ ⋆ ⋆ ⋆).1.2
  · exact (listed_yes ⋆ ⋆ ⋆ ⋆ ⋆ ⋆).2
  · exact whole_put ⋆ ⋆ (width hq') ⋆ ⋆ ⋆
  · omega
  · exact whole_skip ⋆ ⋆ ⋆ ⋆ ⋆
  -- the first one that passes the test
  · exact whole_end ⋆ ⋆ ⋆ ⋆
  · exact .inl trivial
  · exact in_list ⋆ ⋆ ⋆
  · exact (tried_none ⋆ ⋆ ⋆ ⋆).1
  · exact (tried_none ⋆ ⋆ ⋆ ⋆).2 ⋆
  · omega
  · exact on_yes ⋆ ⋆ (two_more ⋆ ⋆)
  · have := two_more ⋆ ⋆; omega
  · exact on_no ⋆ ⋆
  · have := two_more ⋆ ⋆; omega
  · exact choice_new ⋆ ⋆ ⋆ ⋆ ⋆ ((test_words ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ hK).1 ⋆)
  · exact (tried_new ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆).1
  · exact (tried_new ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆).2 ⋆
  · omega
  · exact (tried_old ⋆ ⋆ ⋆ ⋆ (test_words ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ hK) ⋆ ⋆ ⋆).1
  · exact (tried_old ⋆ ⋆ ⋆ ⋆ (test_words ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ hK) ⋆ ⋆ ⋆).2 ⋆
  · omega
  -- it is put in
  · have := (taken ⋆ ⋆).2.2.2.1; omega
  · omega
  · have := (taken ⋆ ⋆).2.2.2.1; omega
  · exact next_in ⋆ (taken ⋆ ⋆).2.2.1 ⋆
  · have now := taken ⋆ ⋆; obtain ⟨mem, first, no, pos, test⟩ := now
    obtain ⟨p, is, js⟩ := down pos ⋆ ⋆ hK
    try rw [is]
    exact push_size js ⋆ ⋆ no
  · have now := taken ⋆ ⋆; obtain ⟨mem, first, no, pos, test⟩ := now
    obtain ⟨p, is, js⟩ := down pos ⋆ ⋆ hK
    try rw [is]
    exact push_listed' js ⋆ ⋆ ⋆ _ ⋆ ⋆
  · have now := taken ⋆ ⋆; obtain ⟨mem, first, no, pos, test⟩ := now
    obtain ⟨p, is, js⟩ := down pos ⋆ ⋆ hK
    try rw [is]
    exact (push_apart' js ⋆ ⋆ no _ ⋆ (by omega) ⋆).1.1
  · have now := taken ⋆ ⋆; obtain ⟨mem, first, no, pos, test⟩ := now
    obtain ⟨p, is, js⟩ := down pos ⋆ ⋆ hK
    try rw [is]
    exact (push_apart' js ⋆ ⋆ no _ ⋆ (by omega) ⋆).1.2
  · have now := taken ⋆ ⋆; obtain ⟨mem, first, no, pos, test⟩ := now
    obtain ⟨p, is, js⟩ := down pos ⋆ ⋆ hK
    try rw [is]
    exact (push_apart' js ⋆ ⋆ no _ ⋆ (by omega) ⋆).2 _ ⋆ (by omega)
  · have now := taken ⋆ ⋆; obtain ⟨mem, first, no, pos, test⟩ := now
    obtain ⟨p, is, js⟩ := down pos ⋆ ⋆ hK
    try rw [is]
    exact push_first js ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ _ ⋆ (by omega) ⋆
  · have now := taken ⋆ ⋆; obtain ⟨mem, first, no, pos, test⟩ := now
    obtain ⟨p, is, js⟩ := down pos ⋆ ⋆ hK
    try rw [is]
    exact (push_last_one js ⋆ ⋆ ⋆ mem ⋆ _ ⋆ (by omega) ⋆).1.1
  · have now := taken ⋆ ⋆; obtain ⟨mem, first, no, pos, test⟩ := now
    obtain ⟨p, is, js⟩ := down pos ⋆ ⋆ hK
    try rw [is]
    exact (push_last_one js ⋆ ⋆ ⋆ mem ⋆ _ ⋆ (by omega) ⋆).1.2
  · have now := taken ⋆ ⋆; obtain ⟨mem, first, no, pos, test⟩ := now
    obtain ⟨p, is, js⟩ := down pos ⋆ ⋆ hK
    try rw [is]
    exact (push_last_one js ⋆ ⋆ ⋆ mem ⋆ _ ⋆ (by omega) ⋆).2
  · have now := taken ⋆ ⋆; obtain ⟨mem, first, no, pos, test⟩ := now
    obtain ⟨p, is, js⟩ := down pos ⋆ ⋆ hK
    try rw [is]
    exact push_come js (search_goes ((⋆ : _ → _ → Said B T _ _ _ _ _ _) ⋆ ⋆) ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆) ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ mem ⋆
  · have now := taken ⋆ ⋆; obtain ⟨mem, first, no, pos, test⟩ := now
    obtain ⟨p, is, js⟩ := down pos ⋆ ⋆ hK
    try rw [is]
    exact push_last js is ⋆ ⋆ ⋆ ⋆ no ⋆ ⋆ ⋆ test ⋆
  · have now := taken ⋆ ⋆; obtain ⟨mem, first, no, pos, test⟩ := now
    obtain ⟨p, is, js⟩ := down pos ⋆ ⋆ hK
    try rw [is]
    exact (push_counted js ⋆ ((⋆ : _ → Counted B _ _ _ _ _ _ _) ⋆) ⋆ ⋆ (lit_there ⋆ ⋆).1.1 (same_place ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆) mem first ⋆ ⋆ ⋆ (width hq') _ ⋆ (by omega) ⋆).1
  · have now := taken ⋆ ⋆; obtain ⟨mem, first, no, pos, test⟩ := now
    obtain ⟨p, is, js⟩ := down pos ⋆ ⋆ hK
    try rw [is]
    exact (push_counted js ⋆ ((⋆ : _ → Counted B _ _ _ _ _ _ _) ⋆) ⋆ ⋆ (lit_there ⋆ ⋆).1.1 (same_place ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆) mem first ⋆ ⋆ ⋆ (width hq') _ ⋆ (by omega) ⋆).2
  · have now := taken ⋆ ⋆; obtain ⟨mem, first, no, pos, test⟩ := now
    obtain ⟨p, is, js⟩ := down pos ⋆ ⋆ hK
    try rw [is]
    have count := (⋆ : _ → Counted B _ _ _ _ _ _ _) ⋆
    have one := push_tried ⋆ count ⋆ ⋆ (lit_there ⋆ ⋆).1.1 (same_place ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆) mem first ⋆
    exact push_goes js hq ⋆ ⋆ (by omega) (count _ ⋆ (Nat.le_refl _) ⋆).1 (width hq') (turns_now ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆)
  -- there is none: the last one is taken out
  · omega
  · words; exact (top ⋆ (by omega) (by omega)).1
  · omega
  · words; exact next_out ⋆ (top ⋆ (by omega) (by omega)).2 ⋆
  · words; exact pop_size ⋆ (top ⋆ (by omega) (by omega)).1 (top ⋆ (by omega) (by omega)).2
  · words; exact pop_listed ⋆ _ ⋆ ⋆
  · words; exact (pop_apart ⋆ _ ⋆ (by omega) ⋆).1.1
  · words; exact (pop_apart ⋆ _ ⋆ (by omega) ⋆).1.2
  · words; exact (pop_apart ⋆ _ ⋆ (by omega) ⋆).2 _ ⋆ (by omega)
  · words; exact pop_first ⋆ _ ⋆ (by omega) ⋆
  · words; exact (pop_last ⋆ _ ⋆ (by omega) ⋆).1.1
  · words; exact (pop_last ⋆ _ ⋆ (by omega) ⋆).1.2
  · words; exact (pop_last ⋆ _ ⋆ (by omega) ⋆).2
  · words; exact pop_come ⋆ ⋆ (search_goes ((⋆ : _ → _ → Said B T _ _ _ _ _ _) ⋆ ⋆) ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆) ⋆
  · exfalso; omega
  · words; exact ((⋆ : _ → Counted B _ _ _ _ _ _ _) ⋆ _ ⋆ (by omega) ⋆).1
  · words; exact ((⋆ : _ → Counted B _ _ _ _ _ _ _) ⋆ _ ⋆ (by omega) ⋆).2
  · words; exact pop_goes (by omega) ⋆ (turns_now ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆)
  -- no edge is left: one edge more is allowed
  · omega
  · omega
  · exact Nat.le_refl _
  · exact next_none ⋆ ⋆ ⋆
  · omega
  · exact empty ⋆ (by omega) ⋆ ⋆
  · omega
  · exfalso; omega
  · omega
  · refine Nat.le_trans (Nat.mod_le _ _) (Nat.lt_of_not_le fun few => ?_)
    exact too_late (search_goes ((⋆ : _ → _ → Said B T _ _ _ _ _ _) ⋆ few) ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ few ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆) ⋆ (by omega)
  · exact .inl (if_pos (by omega))
  · exfalso; omega
  · exfalso; omega
  · exfalso; omega
  · words; exact pass_come (by omega) (if_pos rfl)
  · exfalso; omega
  · exact Nat.le_of_eq (if_pos (by omega))
  · exact .inl ⟨if_pos (by omega), if_pos (by omega)⟩
  · words; have turns := turns_now ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆ ⋆; refine pass_goes ?_ ⋆ turns; omega
  -- the answer
  · exact Levels.sure_found ⋆ (fun _ => by omega) (bits_near ⋆ (happens ⋆).1) (happens ⋆).2.1
  · rfl
  · words; exact read_yes ⋆ ⋆
  · omega
  · words; exact read_no ⋆ ⋆
  · omega
  · exact ⟨Levels.finished known ⋆ ((⋆ : _ ∨ _ → ∀ d, d < _ → (_ : Nat) = _) (.inl ⋆)) ⋆ ⋆ ⋆, ⋆, ⟨⟨⋆, ⋆⟩, ⋆⟩, _, ⟨⟨⟨⋆, ⋆⟩, ⋆⟩, ⋆⟩, ⋆⟩
  · exact (happens ⋆).2.2.1
  · exact (happens ⋆).2.2.2.1
  · exact Bool.true_and _

/-- The names that `Good` reads. -/
def last : List Name := [.var 0, .bit 0, .bit 1, .word 3, .word 4, .var 18, .var 17]
theorem about (K s : Nat) (T : Choice) : About (some last) (Good B K s T) := by
  rintro _ ⟨⟩ σ τ same h
  have a := same.var 0 (by decide)
  have b := same.bit 0 (by decide)
  have c := same.bit 1 (by decide)
  have d := same.word 3 (by decide)
  have e := same.word 4 (by decide)
  have f := same.var 18 (by decide)
  have g := same.var 17 (by decide)
  unfold Good at *; rw [a, b, c, d, e, f, g]; exact h

variable {M : Plan} {turns K q : Nat} {p : Stmt}

theorem framed : (text K q).framed (some last) = true := rfl
theorem certain : (text K q).certain = true := rfl

/-- **`Fewest(K, q) ⊨ first`**: each answer is what the first smallest set with the syndrome flips.  This is about every graph, and about the instructions that run. -/
theorem first [B.Good] (c : Compiles M (text K q).cmd 0 p) (hq : 2 ≤ q) (hq' : q < 20) (hK : K < 2000) (fits : total K q < 4294967296) (used : .size .detectors ∈ M.keys)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.First B.graph B.detectors := by
  have each := every_set (P := text K q) (Q := Good B K) (l := last) c framed (about K)
    (fun s low T => right hq hq' hK fits low (size_word c.first sized used) (fun h => nomatch h)) sound sized
  intro s low words o a
  obtain ⟨τ, rfl, all⟩ := each s low words o a
  have ⟨⟨same, flips⟩, input, _⟩ := all fun _ => false
  exact ⟨τ.bit 1, same, flips, is_first input same fun T => (all T).2.2⟩

/-- `Fewest(K, q) ⊨ fewest`: no other set with this syndrome has fewer edges. -/
theorem fewest [B.Good] (c : Compiles M (text K q).cmd 0 p) (hq : 2 ≤ q) (hq' : q < 20) (hK : K < 2000) (fits : total K q < 4294967296) (used : .size .detectors ∈ M.keys)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Fewest B.graph B.detectors := (first c hq hq' hK fits used sound sized).fewest

/-- **There is an answer** if a set with at most `K` edges has the syndrome, for each graph with at most `2^q` edges at each detector. -/
theorem answered [good : B.Good] (c : Compiles M (text K q).cmd 0 p) (hq : 2 ≤ q) (hq' : q < 20) (hK : K < 2000) (few : total K q < 4294967296)
    (used : .size .detectors ∈ M.keys) {n : Size} (turning : (text K q).cmd.turning = some n) (enough : n.val B ≤ turns)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Answered B.graph fun T =>
      B.graph.count T ≤ K ∧ B.graph.length < 1048576 ∧ B.detectors < 1048576 ∧ ∀ d, d < B.detectors → (B.near d).length ≤ 2 ^ q := by
  intro T fits words
  obtain ⟨o, a, _⟩ := sure_set (P := text K q) (Q := Good B K) (l := last) c framed certain turning enough (about K _ T)
    (right hq hq' hK few (syndrome_low (B := B) T) (size_word c.first sized used) fun _ => ⟨rfl, fits⟩) sound sized
  exact ⟨o, a⟩

end DecoderProof.IR.Named.Fewest
