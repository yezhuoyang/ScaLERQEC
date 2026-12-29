import DecoderProof.BlossomDerived
import DecoderProof.Promised
import DecoderProof.Answered
import DecoderProof.AllSets
/-!
# Matching: what holds for the program that runs

`derivation` and `counted` are about the program with names.  Here the same is said about the program in DecoderIR that the compiler makes, with its tables in
the memory, for every graph whose edges have at most two detectors:

* `lightest`: every answer belongs to a set of edges with this syndrome, and no other set with this syndrome is lighter;
* `answered`: there is an answer if at most `cap` detectors fired, and the edges that happened weigh less than `long`;
* `corrects`: below half of the distance the answer is right.

All of it holds for every `Limits`.  Those of `blossom()` are `usual`: 64 detectors and 2²³.
-/
namespace DecoderProof.IR.Named

/-- The limits of `blossom()`. -/
instance (priority := low) usual : Limits where
  cap := 64
  long := 8388608
  some_cap := by decide
  even_cap := by decide
  cells := by decide
  heights := by decide

namespace Blossom
variable [Limits]
variable {B : Board} {M : Plan} {turns : Nat} {p : Stmt}

omit [Limits] in
/-- The condition on the edges, as the kernel can decide it for one graph. -/
theorem pairs (all : (B.graph.all fun g => decide (g.D.length ≤ 2)) = true) : B.Pairs := fun e => by
  show ((B.graph[e]?.map Edge.D).getD []).length ≤ 2
  cases h : B.graph[e]? with
  | none => exact Nat.zero_le _
  | some g => exact of_decide_eq_true (List.all_eq_true.1 all g (List.mem_of_getElem? h))

/-- What is asked of a plan: where the arrays `one`, with a word for each edge, and `far`, with a word for each node, stand in it. -/
structure Planned (M : Plan) (p : Stmt) : Prop where
  compiles : Compiles M cmd 0 p
  one : M.arrays[1]? = some (false, .edges)
  far : M.arrays[4]? = some (false, .add .detectors (.num 1))
  has_one : .of 1 ∈ M.keys
  has_far : .of 4 ∈ M.keys

omit [Limits] in
/-- An array that is in the memory is smaller than the memory. -/
private theorem below [good : B.Good] (first : M.arrays[0]? = some (true, .detectors)) (sized : (tabled M B turns p).sized = true) {a : Nat} {e : Size}
    (eq : M.arrays[a]? = some (false, e)) (h : .of a ∈ M.keys) : e.val B < 1073741824 := by
  simp only [Tabled.sized, Bool.and_eq_true, decide_eq_true_eq] at sized
  have length : (memory M B turns 0).length = (tables M B turns).length + (B.detectors + 31) / 32 := by
    rw [memory, List.length_append]; simp [Tabled.split]
  have small : (tables M B turns).length + (B.detectors + 31) / 32 ≤ 1073741824 := sized.1.1.2
  have fine : Fine M B := ⟨first, good.inside, by
    rw [← memory_length (turns := turns) (s := 0), length]
    exact Nat.lt_of_le_of_lt small (by free)⟩
  have ⟨before, after⟩ := (laid (turns := turns) (s := 0) fine).after a false e eq h
  have := List.length_pos_of_mem h
  have : words B false e = e.val B := rfl
  omega

omit [Limits] in
/-- The numbers of the edges and of the nodes are words, if there is an array for them. -/
theorem suits_of [good : B.Good] (first : M.arrays[0]? = some (true, .detectors)) {i j : Nat} (one : M.arrays[i]? = some (false, .edges))
    (far : M.arrays[j]? = some (false, .add .detectors (.num 1))) (has_one : .of i ∈ M.keys) (has_far : .of j ∈ M.keys) (pairs : B.Pairs)
    (sized : (tabled M B turns p).sized = true) : Suits B := by
  have one : B.graph.length < 1073741824 := below first sized one has_one
  have far : B.detectors + 1 < 1073741824 := below first sized far has_far
  refine ⟨?_, ?_, pairs⟩ <;> · rw [show size = 4294967296 from rfl]; omega

theorem suits [B.Good] (P : Planned M p) (pairs : B.Pairs) (sized : (tabled M B turns p).sized = true) : Suits B :=
  suits_of P.compiles.first P.one P.far P.has_one P.has_far pairs sized

/-- What is given is true at the start. -/
theorem start_given (s : Nat) : Given s (start s turns) := ⟨funext fun i => by simp [start], fun _ _ => ⟨rfl, rfl, rfl⟩⟩

/-- **`Blossom ⊨ lightest`**, for every graph whose edges have at most two detectors. -/
theorem lightest [good : B.Good] (P : Planned M p) (pairs : B.Pairs) (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Lightest B.graph B.detectors :=
  every P.compiles good.inside sound sized (good := fun s o => ∃ x, B.graph.Best s x ∧ B.graph.observables x = o) fun s low =>
    derivation s (suits P pairs sized) low _ (start_given s)

/-- What is asked of the edges `T` that happened, and of nothing else: at most `cap` detectors fired, and together the edges weigh less
than `long`. -/
def Few (B : Board) (T : Choice) : Prop := ones B (B.graph.syndrome T) ≤ cap ∧ B.graph.weight T < long

omit [Limits] in
theorem syndrome_low [good : B.Good] (T : Choice) : B.graph.syndrome T < 2 ^ B.detectors := by
  refine Nat.lt_pow_two_of_testBit _ fun v hv => ?_
  have := syndrome_sum (v := v) B.graph T good.once
  rw [show (fun e => (T e && ((B.graph[e]?.map Edge.D).getD []).contains v).toNat) = fun e => (T e && (B.ends e).contains v).toNat from rfl,
    xorAll_par, par_congr (g := fun _ => false) fun e _ => ?_, par_false] at this
  · cases h : (B.graph.syndrome T).testBit v with
    | false => rfl
    | true => rw [h] at this; exact nomatch this
  · have : (B.ends e).contains v = false := by
      rw [← Bool.not_eq_true, List.contains_iff_mem]
      exact fun q => Nat.not_lt.2 hv (good.ends_lt q)
    rw [this, Bool.and_false]

/-- The program without its turns: no check fails, and the answer belongs to a lightest set. -/
theorem sure [B.Good] (S : Suits B) {T : Choice} (few : Few B T) : does B true cmd (Lightest B (B.graph.syndrome T)) (start (B.graph.syndrome T)) :=
  does_mono (p := cmd) (fun _ ⟨_, h⟩ => h.1) (wlp_does (counted _ S (syndrome_low T) (K := cap) (by free) (by free) (fun _ => few.1) (fun _ => ⟨T, rfl, few.2⟩) _
    (start_given (turns := needs B cap) _) fun _ => Nat.le_refl _))

/-- **`Blossom` has an answer** for all these edges, if the loops may take as many turns as their limits allow. -/
theorem answered [good : B.Good] (P : Planned M p) (pairs : B.Pairs) {n : Size} (turning : cmd.turning = some n) (enough : n.val B ≤ turns)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Answered B.graph (Few B) := fun T few _ => by
  obtain ⟨_, ranged⟩ := Option.isSome_iff_exists.1 P.compiles.ranged
  have fits := fits_of (fun _ => size_word P.compiles.first sized) ranged
  obtain ⟨o, a, _⟩ := answers P.compiles good.inside sound sized (good := fun o => ∃ x, B.graph.Best (B.graph.syndrome T) x ∧ B.graph.observables x = o)
    (wlp_mono (p := cmd) (fun _ q => q.1) (turns_enough (σ := start (B.graph.syndrome T) turns) (left := 0) turning fits (sure (suits P pairs sized) few)
      (by rw [Nat.zero_add]; exact enough)))
  exact ⟨o, a⟩

/-- **Below half of the distance the answer is right.** -/
theorem corrects [B.Good] (P : Planned M p) (pairs : B.Pairs) {n : Size} (turning : cmd.turning = some n) (enough : n.val B ≤ turns)
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Right B.graph fun T => B.graph.BelowDistance (2 * B.graph.weight T) ∧ Few B T :=
  ((answered P pairs turning enough sound sized).mono fun _ h => h.2).right (lightest P pairs sound sized) syndrome_low fun _ h => h.1

end Blossom
end DecoderProof.IR.Named
