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

/-- The program with its memory for a graph. -/
def tabled (M : Plan) (B : Board) (turns : Nat) (p : Stmt) : Tabled := ⟨p, M.keys.length, 0, 1, tables M B turns, B.detectors⟩

theorem every {M : Plan} {P : Cmd} {out : Nat} {p : Stmt} (c : Compiles M P out p) {B : Board} {turns : Nat}
    (ends : ∀ g ∈ B.graph, ∀ d ∈ g.D, d < B.detectors) (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true)
    {good : Nat → Nat → Prop} (h : ∀ s < 2 ^ B.detectors, wlp B P (fun σ => good s (σ.var out)) (start s)) :
    (tabled M B turns p).promising.Every B.detectors good := by
  intro s hs words o a
  have a := (Tabled.answers_iff (L := tabled M B turns p) sound sized).1 a
  have sized' := sized
  simp only [Tabled.sized, Bool.and_eq_true, decide_eq_true_eq] at sized'
  have length : (memory M B turns s).length = (tables M B turns).length + (B.detectors + 31) / 32 := by
    rw [memory, List.length_append]; simp [Tabled.split]
  have fine : Fine M B := by
    refine ⟨c.first, ends, ?_⟩
    rw [← memory_length (turns := turns) (s := s), length]
    exact Nat.lt_of_le_of_lt sized'.1.1.2 (by decide)
  obtain ⟨K, ranged⟩ := Option.isSome_iff_exists.1 c.ranged
  have words : ∀ w ∈ memory M B turns s, w < IR.size := by
    intro w i
    rcases List.mem_append.1 i with i | i
    · exact of_decide_eq_true (List.all_eq_true.1 sized'.1.2 w i)
    · obtain ⟨k, _, rfl⟩ := List.mem_map.1 i; exact Nat.mod_lt _ (by decide)
  obtain ⟨t, q, rfl⟩ := sandbox_answer (p := p) (Q := fun t => good s (t.var 15)) c.small c.avoids words (fun v _ => by
    rw [← c.code]
    exact simulate (laid fine) c.good P ranged c.need (by intro _ i; cases i) (begins fine v) (by intro _ i; cases i) (h s hs)
      fun σ t r _ q _ => by
        have := r.var out (.head _)
        rw [c.place] at this
        show good s (t.var 15)
        rw [show t.var 15 = σ.var out from this]; exact q) a
  exact q

end DecoderProof.IR.Named
