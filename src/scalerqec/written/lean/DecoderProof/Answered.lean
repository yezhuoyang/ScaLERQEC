import DecoderProof.Below
/-!
# The promise `answers`

`explains` and `lightest` are about the answers that a decoder gives, and a decoder without any answer keeps them.  `answers` says that there
is one: if some set of edges has the syndrome, then the program does not refuse.  `answers T | …` says this for the sets with a condition.

Together with `lightest` it gives `corrects T | 2·weight(T) < g.distance` (`Decoder.Answered.right`).
-/
namespace DecoderProof.IR.Decoder
variable {W : Type} {D : Decoder W} {G : Graph} {P : Choice → Prop} {n : Nat}

/-- `answers T | P T`: if the edges that have happened satisfy `P`, the program has an answer.  For `answers` alone, `P` is true for all sets: then
each syndrome that some set of edges explains has an answer. -/
def Answered (D : Decoder W) (G : Graph) (P : Choice → Prop) : Prop := ∀ x, P x → ∀ words, ∃ o, D.Answers (G.syndrome x) words o

/-- **`answers T | P T` is true exactly if the rules prove it**, for the program that must not refuse. -/
theorem answered_iff : D.Answered G P ↔ ∀ x, P x → ∀ words, Triple (· = D.start (G.syndrome x) words) D.program.sure fun _ => True := by
  constructor
  · intro h x few words
    refine ends_iff.1 fun _ e => ?_
    obtain ⟨_, t, ends, _⟩ := h x few words
    exact ⟨t, e ▸ ends, trivial⟩
  · intro h x few words
    obtain ⟨t, ends, _⟩ := ends_iff.2 (h x few words) _ rfl
    exact ⟨_, t, ends, rfl⟩

/-- For a syndrome and the words from outside there is only one answer. -/
theorem Answers.unique {s o o' : Nat} {words : W} (h : D.Answers s words o) (h' : D.Answers s words o') : o = o' := by
  obtain ⟨t, e, rfl⟩ := h
  obtain ⟨t', e', rfl⟩ := h'
  rw [e.unique e']

/-- Who corrects these errors has an answer for them. -/
theorem Right.answered (h : D.Right G P) : D.Answered G P := fun x few words => ⟨_, h x few words⟩

theorem Answered.mono {P' : Choice → Prop} (h : D.Answered G P) (all : ∀ x, P' x → P x) : D.Answered G P' :=
  fun x few => h x (all x few)

/-- **An answer and a lightest one: below half of the distance it is right.** -/
theorem Answered.right (h : D.Answered G P) (best : D.Lightest G n) (small : ∀ x, G.syndrome x < 2 ^ n)
    (far : ∀ x, P x → G.BelowDistance (2 * G.weight x)) : D.Right G P := fun x few words => by
  obtain ⟨o, a⟩ := h x few words
  exact best.right (small x) (far x few) a ▸ a

end DecoderProof.IR.Decoder
