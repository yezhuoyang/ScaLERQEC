import DecoderProof.Promises
import DecoderProof.Correlated
import DecoderProof.Searched
import DecoderProof.Tabled
import DecoderProof.BpOsd
/-!
# What our own decoders promise, for every graph

Each decoder here is a program in DecoderIR together with the memory in which it starts: the tables of a graph, a syndrome, and words
from a program outside that are not trusted.  The theorems say what its text promises, in the words of `Promises.lean`.
-/
namespace DecoderProof
open IR

/-- What holds after every run, with an answer or without one. -/
theorem IR.Decoder.keeps {W : Type} {D : Decoder W} {n : Nat} {good : Nat → Nat → Prop}
    (w : ∀ s < 2 ^ n, ∀ words, wp D.program (fun t => good s (t.var 15)) (D.start s words)) : D.Total n ∧ D.Every n good :=
  D.proved_iff.2 fun s hs words => .complete (valid_iff_wp.2 fun _ e => e ▸ w s hs words)

private theorem few (l : List Nat) (long : Nat) : (l.take long).length ≤ long := by
  rw [List.length_take]; exact Nat.min_le_left _ _

/-! ## Minimum-weight matching -/

namespace Checker

/-- Matching.  The words from outside are the heights and the edges of a correction, as a program for matching found them. -/
def decoder (p : Stmt) (G : Graph) (n long : Nat) : Decoder := ⟨p, fun s words => begin (image G n s (words.take long))⟩

theorem promised {p : Stmt} {κ : Nat} (sound : Sound p κ) {G : Graph} {n long : Nat} (h : ready G n long = true) :
    (decoder p G n long).Total n ∧ (decoder p G n long).Within G n κ :=
  Decoder.keeps fun s hs words => by
    have w := sound (image_start (s := s) (Ready.of h (few words long))) hs fun _ => 0
    rwa [← image_length] at w

/-- **`Matching ⊨ total, { any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → weight(C) ≤ weight(T) }`**. -/
theorem matching {G : Graph} {n long : Nat} (h : ready G n long = true) :
    (decoder program G n long).Total n ∧ (decoder program G n long).Lightest G n := promised program_sound h

/-! ## Matching in two passes -/

/-- The words from outside are a correction with its heights for each of the two passes. -/
def decoderTwice (p : Stmt) (G : Graph) (n : Nat) (R : List Rule) (long : Nat) : Decoder (List Nat × List Nat) :=
  ⟨p, fun s words => begin (both G n R long s (words.1.take long) (words.2.take long))⟩

/-- `{ any s } ↦ { c = ⊥ ∨ ∃ C₁ C₂, ∂C₁ = s ∧ ∂C₂ = s ∧ c = L(C₂) ∧ ∀ T, ∂T = s → weight(C₁) ≤ weight(T) ∧ weight(C₂ | C₁) ≤ weight(T | C₁) }`,
where `weight(T | C₁)` has the weights that `C₁` has lowered. -/
def _root_.DecoderProof.IR.Decoder.TwoPasses {W : Type} (D : Decoder W) (G : Graph) (R : List Rule) (n : Nat) : Prop :=
  D.Every n fun s o => ∃ x₁ x₂, G.Best s x₁ ∧ (G.reweighted R x₁).Best s x₂ ∧ G.observables x₂ = o

theorem _root_.DecoderProof.IR.Decoder.TwoPasses.explains {W : Type} {D : Decoder W} {G : Graph} {R : List Rule} {n : Nat}
    (h : D.TwoPasses G R n) : D.Explains G n := fun s hs words o a =>
  have ⟨x₁, x₂, _, b, e⟩ := h s hs words o a
  ⟨x₂, (G.reweighted_syndrome R x₁ x₂).symm.trans b.1, e⟩

/-- **`TwoPass` ends for every syndrome, and it returns `L(C₂)` for a set `C₂` as in `Decoder.TwoPasses`, or nothing.** -/
theorem two_passes {G : Graph} {n long : Nat} {R : List Rule} (h : readyTwice G n R long = true) :
    (decoderTwice twice G n R long).Total n ∧ (decoderTwice twice G n R long).TwoPasses G R n :=
  Decoder.keeps fun _ hs words => (both_wp h (few words.1 long) (few words.2 long) hs).1

end Checker

/-! ## Programs with checks -/

/-- A run that does not fail has an answer or refuses. -/
private theorem IR.Decoder.ended {W : Type} {D : Decoder W} {s f : Nat} {words : W} (h : run f D.program (D.start s words) ≠ .failed) :
    (∃ o, D.Answers s words o) ∨ Refuses D.program (D.start s words) := by
  cases e : run f D.program (D.start s words) with
  | failed => exact absurd e h
  | refused => exact .inr ⟨f, e⟩
  | done t => exact .inl ⟨_, t, ⟨f, e⟩, rfl⟩

/-- `Stmt.answer` is the answer of the runs, if the limit for the turns is enough. -/
private theorem IR.Decoder.answers_iff {W : Type} {D : Decoder W} {s turns o : Nat} {words : W} {memory : List Nat}
    (start : D.start s words = begin memory) (h : run (memory.getD turns 0 + 1) D.program (begin memory) ≠ .failed) :
    D.Answers s words o ↔ D.program.answer turns memory = some o := by
  unfold Stmt.answer Decoder.Answers
  rw [start]
  constructor
  · rintro ⟨t, ⟨f, e⟩, rfl⟩
    rw [run_same h (by rw [e]; simp), e]
  · intro e
    split at e
    · rename_i t r; injection e with e; exact ⟨t, ⟨_, r⟩, e⟩
    · cases e

namespace Searched
/-- The search.  The words from outside are the questions and the correction, as the search found them. -/
def decoder (p : Stmt) (G : Graph) (n κ long : Nat) : Decoder := ⟨p, fun s words => begin (image G n κ s (words.take long))⟩

/-- **`Search ⊨ total, { any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → weight(C) ≤ weight(T) + κ }`**, where `κ` is the tolerance of the graph.  It is 0, or less than one unit of the weights. -/
theorem promised {G : Graph} {n κ long : Nat} (h : ready G n κ long = true) :
    (decoder program G n κ long).Total n ∧ (decoder program G n κ long).Within G n κ := by
  have ends (s : Nat) (hs : s < 2 ^ n) (words : List Nat) :
      run ((image G n κ s (words.take long)).getD 12 0 + 1) program (begin (image G n κ s (words.take long))) ≠ .failed := by
    obtain ⟨T, _, _, _, low, big, turns, total⟩ := image_facts (s := s) h (few words long) hs
    exact sandbox_ends (p := steps) (by decide +kernel) total (by rw [turns]; decide) low (by omega) (by omega)
  exact ⟨fun s hs words => (decoder program G n κ long).ended (ends s hs words), fun s hs words o a =>
    answer_best h (few words long) hs ((Decoder.answers_iff (D := decoder program G n κ long) rfl (ends s hs words)).1 a)⟩

/-- **`Search ⊨ total, { any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → weight(C) ≤ weight(T) }`**.  In the tables a unit of the weights has `m` parts, so that payments can be fractions of it.  A
tolerance of less than one unit is none. -/
theorem lightest {G : Graph} {n m long : Nat} (hm : 0 < m) (h : ready (G.scale m) n (m - 1) long = true) :
    (decoder program (G.scale m) n (m - 1) long).Total n ∧ (decoder program (G.scale m) n (m - 1) long).Lightest G n := by
  obtain ⟨total, best⟩ := promised h
  refine ⟨total, fun s hs words o a => (best s hs words o a).imp fun x ⟨⟨e, b⟩, v⟩ =>
    ⟨⟨(G.syndrome_scale m x).symm.trans e, fun y hy => ?_⟩, (G.observables_scale m x).symm.trans v⟩⟩
  have := b y ((G.syndrome_scale m y).trans hy)
  rw [G.weight_scale, G.weight_scale] at this
  have : m * G.weight x < m * (G.weight y + 1) := by rw [Nat.mul_add]; omega
  exact Nat.le_of_lt_succ (Nat.lt_of_mul_lt_mul_left this)

end Searched

/-! ## Programs with tables

These are BP+OSD and the decoders from a text.  No word from outside is in their memory. -/

namespace IR.Tabled
variable {L : Tabled}

/-- The same decoder, as the promises see it. -/
def promising (L : Tabled) : Decoder Unit := ⟨L.whole, fun s _ => begin (L.image s)⟩

private theorem ends (h : L.sound = true) (t : L.sized = true) (s : Nat) :
    run ((L.image s).getD L.turns 0 + 1) L.whole (begin (L.image s)) ≠ .failed := by
  have g := good h t s
  exact sandbox_ends g.spares g.size (g.turns ▸ g.few) g.enough g.one g.two

/-- **`total`** holds for every program with checks. -/
theorem always (h : L.sound = true) (t : L.sized = true) (n : Nat) : L.promising.Total n :=
  fun s _ _ => L.promising.ended (ends h t s)

/-- `steps ≤ most`: the machine code stops after at most so many instructions, whatever the syndrome is. -/
def Stops (L : Tabled) (most : Nat) : Prop :=
  ∀ s, ∃ c, Machine.run L.whole.words (L.image s).length most (Machine.boot (L.image s)) = some c

/-- What `Tabled.decoder` computes is the answer of the runs. -/
theorem answers_iff (h : L.sound = true) (t : L.sized = true) {s o : Nat} : L.promising.Answers s () o ↔ L.decoder s = some o :=
  Decoder.answers_iff rfl (ends h t s)

/-- Each choice of edges is a part of the list of edges, and both flip the same. -/
private theorem chosen (G : Graph) (x : Choice) : ∃ S : List (Nat × Nat), S.Sublist (G.map fun g => (g.dets, g.obs)) ∧
    S.length = ((List.range G.length).filter x).length ∧ together S = (G.syndrome x, G.observables x) := by
  induction G generalizing x with
  | nil => exact ⟨[], .slnil, rfl, rfl⟩
  | cons g G ih =>
    obtain ⟨S, part, len, both⟩ := ih fun i => x (i + 1)
    have count : ((List.range (g :: G).length).filter x).length = (if x 0 then 1 else 0) + S.length := by
      rw [len, List.length_cons, List.range_succ_eq_map, List.filter_cons, List.filter_map]
      have same : x ∘ Nat.succ = fun i => x (i + 1) := rfl
      split <;> simp only [List.length_cons, List.length_map, same] <;> omega
    cases h : x 0 with
    | true =>
      refine ⟨(g.dets, g.obs) :: S, List.singleton_append ▸ List.Sublist.append (.refl [_]) part, by rw [count, h, List.length_cons]; simp; omega, ?_⟩
      simp only [together, both, Graph.syndrome, Graph.observables, h, if_true]
    | false =>
      refine ⟨S, part.cons _, by rw [count, h]; simp, ?_⟩
      simp only [both, Graph.syndrome, Graph.observables, h, Bool.false_eq_true, if_false, Nat.zero_xor]

/-- **`∀ T, |T| ≤ t: { s = ∂T } ↦ { c = L(T) }`** for one graph follows from the answers for all sets of at most `t` edges. -/
theorem corrects_graph (h : L.sound = true) (t : L.sized = true) {G : Graph} {k : Nat}
    (right : L.corrects (G.map fun g => (g.dets, g.obs)) k) : L.promising.Corrects G k := by
  intro x few words
  obtain ⟨S, part, len, both⟩ := chosen G x
  have := right S part (by rw [len]; exact few)
  rw [both] at this
  exact (answers_iff h t).2 this

end IR.Tabled
end DecoderProof
