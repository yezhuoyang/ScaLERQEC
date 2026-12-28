import DecoderProof.Laid
import DecoderProof.Derived
import DecoderProof.Written
/-!
# What is proved about the text of a decoder holds for the program that runs

`Compiles M P out p` are checks that the kernel computes once: `p` is the code of the program `P` with names, with the plan `M`.
Then `every` turns `wlp` for the program with names into a promise in the words of `Promises.lean`, for every graph.
-/
namespace DecoderProof.IR.Named
open Plan

/-- The program `p` in DecoderIR is what becomes of `P` with the plan `M`, and `out` is the variable with the answer. -/
structure Compiles (M : Plan) (P : Cmd) (out : Nat) (p : Stmt) : Prop where
  code : block (P.code M) = p
  good : M.good = true
  ranged : (P.ranged M []).isSome = true
  need : P.need M [] [out] = some []
  place : M.place out = .var 15
  first : M.arrays[0]? = some (true, .detectors)
  small : p.small = true
  avoids : p.avoids 21 = true
  /-- No name has the register 21, which counts the turns that are left. -/
  spares : M.spares = true
  counted : M.keys[0]? = some .turns

/-- The program with its memory for a graph. -/
def tabled (M : Plan) (B : Board) (turns : Nat) (p : Stmt) : Tabled := ⟨p, M.keys.length, 0, 1, tables M B turns, B.detectors⟩

/-- The memory has its size, and its numbers are words. -/
private theorem fits {M : Plan} {B : Board} {turns s : Nat} {p : Stmt} (first : M.arrays[0]? = some (true, .detectors))
    (ends : ∀ g ∈ B.graph, ∀ d ∈ g.D, d < B.detectors) (sized : (tabled M B turns p).sized = true) :
    Fine M B ∧ ∀ w ∈ memory M B turns s, w < IR.size := by
  simp only [Tabled.sized, Bool.and_eq_true, decide_eq_true_eq] at sized
  have length : (memory M B turns s).length = (tables M B turns).length + (B.detectors + 31) / 32 := by
    rw [memory, List.length_append]; simp [Tabled.split]
  refine ⟨⟨first, ends, ?_⟩, fun w i => ?_⟩
  · rw [← memory_length (turns := turns) (s := s), length]
    exact Nat.lt_of_le_of_lt sized.1.1.2 (by decide)
  · rcases List.mem_append.1 i with i | i
    · exact of_decide_eq_true (List.all_eq_true.1 sized.1.2 w i)
    · obtain ⟨k, _, rfl⟩ := List.mem_map.1 i; exact Nat.mod_lt _ (by decide)

private theorem Compiles.runs {M : Plan} {P : Cmd} {out : Nat} {p : Stmt} (c : Compiles M P out p) {B : Board} (fine : Fine M B)
    {turns s left : Nat} {sure : Bool} {good : Nat → Prop} (v : Nat → Nat) (same : sure = true → v 21 = left)
    (h : wlp B sure P (fun σ => good (σ.var out)) (start s left)) :
    wlpOf sure (block (P.code M)) (fun t => good (t.var 15)) ⟨v, fun a => (memory M B turns s).getD a 0, (memory M B turns s).length⟩ := by
  obtain ⟨K, ranged⟩ := Option.isSome_iff_exists.1 c.ranged
  refine simulate (laid fine) c.good (fun _ => c.spares) P ranged c.need (fun _ i => nomatch i) (fun _ i => nomatch i) (begins fine v)
    (fun _ i => nomatch i) (fun e => ⟨same e, rfl⟩) h fun σ t r _ q _ _ => ?_
  have := r.var out (.head _)
  rw [c.place] at this
  show good (t.var 15)
  rw [show t.var 15 = σ.var out from this]; exact q

theorem every {M : Plan} {P : Cmd} {out : Nat} {p : Stmt} (c : Compiles M P out p) {B : Board} {turns : Nat}
    (ends : ∀ g ∈ B.graph, ∀ d ∈ g.D, d < B.detectors) (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true)
    {good : Nat → Nat → Prop} (h : ∀ s < 2 ^ B.detectors, wlp B false P (fun σ => good s (σ.var out)) (start s)) :
    (tabled M B turns p).promising.Every B.detectors good := by
  intro s hs words o a
  have a := (Tabled.answers_iff (L := tabled M B turns p) sound sized).1 a
  obtain ⟨fine, words⟩ := fits (s := s) c.first ends sized
  obtain ⟨t, q, rfl⟩ := sandbox_answer (p := p) (Q := fun t => good s (t.var 15)) c.small c.avoids words (fun v _ => wlp_of (by
    rw [← c.code]
    exact c.runs fine v (fun h => nomatch h) (h s hs))) a
  exact q

/-- **What `wlp` says with `sure`** for the turns in the tables: for this syndrome the program has an answer, and it is good. -/
theorem answers {M : Plan} {P : Cmd} {out : Nat} {p : Stmt} (c : Compiles M P out p) {B : Board} {turns s : Nat}
    (ends : ∀ g ∈ B.graph, ∀ d ∈ g.D, d < B.detectors) (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true)
    {good : Nat → Prop} (h : wlp B true P (fun σ => good (σ.var out)) (start s turns)) :
    ∃ o, (tabled M B turns p).promising.Answers s () o ∧ good o := by
  obtain ⟨fine, words⟩ := fits (s := s) c.first ends sized
  have g := Tabled.good sound sized s
  obtain ⟨t, q, e⟩ := sandbox_sure (p := p) c.small g.spares (memory := memory M B turns s) words g.size g.enough g.one g.two
    (Q := fun t => good (t.var 15)) fun v same => by
      rw [← c.code]; exact c.runs fine v (fun _ => same.trans (turns_first c.counted)) h
  exact ⟨_, (Tabled.answers_iff sound sized).2 e, q⟩

/-- **`∀ T, A T: { s = ∂T } ↦ { c = L(T) }`** for every graph, if `wlp` says so for every set of edges with `A`. -/
theorem corrects {M : Plan} {P : Cmd} {out : Nat} {p : Stmt} (c : Compiles M P out p) {B : Board} {turns : Nat} {A : Choice → Prop}
    (ends : ∀ g ∈ B.graph, ∀ d ∈ g.D, d < B.detectors) (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true)
    (h : ∀ x, A x → wlp B true P (fun σ => σ.var out = B.graph.observables x) (start (B.graph.syndrome x) turns)) :
    (tabled M B turns p).promising.Right B.graph A := fun x few _ => by
  obtain ⟨_, a, rfl⟩ := answers (good := (· = B.graph.observables x)) c ends sound sized (h x few)
  exact a

/-- How many turns the loops of a program may take for a graph: what the limits of its loops allow together, but not more than `most`
instructions do, if the text promises so, and at most what fits into a word.  A turn takes at most `turn` instructions, and `first` are outside
of the loops. -/
def limit (loops : Size) (most : Option Size) (turn first : Nat) (B : Board) : Nat :=
  let turns := match most with | some n => min (loops.val B) ((n.val B - first) / turn) | none => loops.val B
  min turns (IR.size - 1)

end DecoderProof.IR.Named
