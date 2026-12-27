import DecoderProof.Triples
import DecoderProof.Graph
/-!
# What the promises of a decoder mean

A decoder is a program and the memory in which it starts.  Each promise that can stand in its text is a statement about its runs, and
about nothing else: no rule and no invariant is in it.  Then `Decoder.proved_iff` and `Decoder.right_iff` say that a promise is true
exactly if the rules of `Triple` prove it.  So whatever is true can be proved with these rules, for one graph or for all graphs.
-/
namespace DecoderProof.IR

/-! ## Programs that have to answer -/

/-- The same program, but where it would refuse, it never stops. -/
def Stmt.sure : Stmt → Stmt
  | .seq p q => .seq p.sure q.sure
  | .ite c p q => .ite c p.sure q.sure
  | .loop c p => .loop c p.sure
  | .check c => .ite c .skip (.loop (.num 1) .skip)
  | .skip => .skip
  | .set x e => .set x e
  | .store a e => .store a e

/-- The program ends in a state with `Q`. -/
private def Reaches (p : Stmt) (Q : State → Prop) (s : State) : Prop := ∃ t, Ends p s t ∧ Q t

private theorem turns_of_reaches {c : Exp} {p : Stmt} {Q : State → Prop} :
    ∀ f s u, run f (.loop c p) s = .done u → Q u → ∃ n, turns (Reaches p) c Q n s := by
  intro f
  induction f with
  | zero =>
    intro s u h q
    rw [run] at h
    split at h
    · split at h
      · injection h with h; subst h; exact ⟨0, ‹_›, ‹_›, q⟩
      · cases h
    · cases h
  | succ f ih =>
    intro s u h q
    rw [run] at h
    split at h
    · split at h
      · injection h with h; subst h; exact ⟨0, ‹_›, ‹_›, q⟩
      · rename_i o z
        cases e : run f p s with
        | failed => simp only [e] at h; cases h
        | refused => simp only [e] at h; cases h
        | done t =>
          simp only [e] at h
          obtain ⟨n, w⟩ := ih t u h q
          exact ⟨n + 1, o, z, t, ⟨f, e⟩, w⟩
    · cases h

private theorem reaches_of_turns {c : Exp} {p : Stmt} {Q : State → Prop} : ∀ n s, turns (Reaches p) c Q n s → Reaches (.loop c p) Q s := by
  intro n
  induction n with
  | zero => intro s w; exact ⟨s, ⟨0, by rw [run, if_pos w.1, if_pos w.2.1]⟩, w.2.2⟩
  | succ n ih =>
    intro s ⟨o, z, t, ⟨f, e⟩, w⟩
    obtain ⟨u, ⟨g, h⟩, q⟩ := ih t w
    refine ⟨u, ⟨f + g + 1, ?_⟩, q⟩
    rw [run, if_pos o, if_neg z]
    simp only [run_more (f := f) (k := g) (by rw [e]; simp : run f p s ≠ .failed), e]
    rw [Nat.add_comm f g, run_more (by rw [h]; simp)]
    exact h

private theorem never {Q : State → Prop} : ∀ n s, ¬ turns (wp .skip) (.num 1) Q n s
  | 0, _, h => absurd h.2.1 (by simp [Exp.val])
  | n + 1, s, h => never n s h.2.2

/-- Where the program would refuse, `sure` never ends.  So its weakest precondition says that the program has an answer. -/
theorem wp_sure {p : Stmt} : ∀ {Q : State → Prop} {s : State}, wp p.sure Q s ↔ ∃ t, Ends p s t ∧ Q t := by
  induction p with
  | skip => exact fun {Q s} => ⟨fun q => ⟨s, ⟨0, by rw [run]⟩, q⟩, fun ⟨t, ⟨f, e⟩, q⟩ => by rw [run] at e; injection e with e; exact e ▸ q⟩
  | set x e =>
    refine fun {Q s} => ⟨fun ⟨o, q⟩ => ⟨_, ⟨0, by rw [run, if_pos o]⟩, q⟩, fun ⟨t, ⟨f, h⟩, q⟩ => ?_⟩
    rw [run] at h; split at h
    · injection h with h; exact ⟨‹_›, h ▸ q⟩
    · cases h
  | store a e =>
    refine fun {Q s} => ⟨fun ⟨o, o', r, q⟩ => ⟨_, ⟨0, by rw [run, if_pos ⟨o, o', r⟩]⟩, q⟩, fun ⟨t, ⟨f, h⟩, q⟩ => ?_⟩
    rw [run] at h; split at h
    · rename_i o; injection h with h; exact ⟨o.1, o.2.1, o.2.2, h ▸ q⟩
    · cases h
  | seq p q hp hq =>
    refine fun {Q s} => ⟨fun w => ?_, fun ⟨u, ⟨f, h⟩, r⟩ => ?_⟩
    · obtain ⟨t, ⟨f, e⟩, w⟩ := hp.1 w
      obtain ⟨u, ⟨g, h⟩, r⟩ := hq.1 w
      refine ⟨u, ⟨f + g, ?_⟩, r⟩
      rw [run, run_more (by rw [e]; simp), e]
      simp only
      rw [Nat.add_comm, run_more (by rw [h]; simp), h]
    · rw [run] at h
      cases e : run f p s with
      | failed => simp only [e] at h; cases h
      | refused => simp only [e] at h; cases h
      | done t => simp only [e] at h; exact hp.2 ⟨t, ⟨f, e⟩, hq.2 ⟨u, ⟨f, h⟩, r⟩⟩
  | ite c p q hp hq =>
    refine fun {Q s} => ⟨fun ⟨o, wp, wq⟩ => ?_, fun ⟨u, ⟨f, h⟩, r⟩ => ?_⟩
    · by_cases z : c.val s = 0
      · obtain ⟨u, ⟨f, h⟩, r⟩ := hq.1 (wq z); exact ⟨u, ⟨f, by rw [run, if_pos o, if_pos z]; exact h⟩, r⟩
      · obtain ⟨u, ⟨f, h⟩, r⟩ := hp.1 (wp z); exact ⟨u, ⟨f, by rw [run, if_pos o, if_neg z]; exact h⟩, r⟩
    · rw [run] at h
      split at h
      · split at h
        · exact ⟨‹_›, fun n => absurd ‹_› n, fun _ => hq.2 ⟨u, ⟨f, h⟩, r⟩⟩
        · exact ⟨‹_›, fun _ => hp.2 ⟨u, ⟨f, h⟩, r⟩, fun z => absurd z ‹_›⟩
      · cases h
  | loop c p hp =>
    have same : wp p.sure = Reaches p := funext fun Q => funext fun s => propext hp
    refine fun {Q s} => ⟨fun ⟨n, w⟩ => reaches_of_turns n s (same ▸ w), fun ⟨u, ⟨f, h⟩, r⟩ => ?_⟩
    obtain ⟨n, w⟩ := turns_of_reaches f s u h r
    exact ⟨n, same.symm ▸ w⟩
  | check c =>
    refine fun {Q s} => ⟨fun ⟨o, yes, no⟩ => ?_, fun ⟨u, ⟨f, h⟩, r⟩ => ?_⟩
    · by_cases z : c.val s = 0
      · obtain ⟨n, w⟩ := no z; exact absurd w (never n s)
      · exact ⟨s, ⟨0, by rw [run, if_pos o, if_neg z]⟩, yes z⟩
    · rw [run] at h
      split at h
      · split at h
        · cases h
        · injection h with h; exact ⟨‹_›, fun _ => h ▸ r, fun z => absurd z ‹_›⟩
      · cases h

/-- The program ends with an answer for which `Q` holds: this is true exactly if there is a derivation for `sure`. -/
theorem ends_iff {P Q : State → Prop} {p : Stmt} : (∀ s, P s → ∃ t, Ends p s t ∧ Q t) ↔ Triple P p.sure Q :=
  ⟨fun h => .complete (valid_iff_wp.2 fun s hs => wp_sure.2 (h s hs)), fun d s hs => wp_sure.1 (d.wp s hs)⟩

/-! ## The promises -/

/-- A decoder: a program and the memory in which it starts for a syndrome.  Programs outside can write `words` of the type `W` into this
memory, such as a correction that is to be checked.  Nothing is known about them, and every promise is about all of them. -/
structure Decoder (W : Type := List Nat) where
  program : Stmt
  start : Nat → W → State

/-- `BelowDistance` says what its name says: if `d` is the weight of the lightest set of edges that flips an observable and no detector, then
it is `n < d`. -/
theorem _root_.DecoderProof.Graph.belowDistance_iff {G : Graph} {d n : Nat} (some : ∃ z, G.syndrome z = 0 ∧ G.observables z ≠ 0 ∧ G.weight z = d)
    (least : ∀ z, G.syndrome z = 0 → G.observables z ≠ 0 → d ≤ G.weight z) : G.BelowDistance n ↔ n < d :=
  ⟨fun h => by obtain ⟨z, s, o, rfl⟩ := some; exact h z s o, fun h z s o => Nat.lt_of_lt_of_le h (least z s o)⟩

namespace Decoder
variable {W : Type} (D : Decoder W)

/-- For this syndrome and these words the program ends, and `o` is its answer. -/
def Answers (s : Nat) (words : W) (o : Nat) : Prop := ∃ t, Ends D.program (D.start s words) t ∧ t.var 15 = o

/-- `total`: for every syndrome of `n` detectors the program stops, with an answer or without one, and never leaves its memory. -/
def Total (n : Nat) : Prop := ∀ s < 2 ^ n, ∀ words, (∃ o, D.Answers s words o) ∨ Refuses D.program (D.start s words)

/-- Every answer has this property. -/
def Every (n : Nat) (good : Nat → Nat → Prop) : Prop := ∀ s < 2 ^ n, ∀ words o, D.Answers s words o → good s o

/-- `explains`: every answer belongs to a correction that has the syndrome. -/
def Explains (G : Graph) (n : Nat) : Prop := D.Every n fun s o => ∃ x, G.syndrome x = s ∧ G.observables x = o

/-- `within κ`: every answer belongs to a correction that has the syndrome, and no other one is lighter by more than `κ`. -/
def Within (G : Graph) (n κ : Nat) : Prop := D.Every n fun s o => ∃ x, G.Best s x κ ∧ G.observables x = o

/-- `lightest`: every answer belongs to a correction of minimum weight. -/
def Lightest (G : Graph) (n : Nat) : Prop := D.Within G n 0

/-- `corrects T | P T`: if the edges that have happened satisfy `P`, the program has an answer, and it is right. -/
def Right (G : Graph) (P : Choice → Prop) : Prop := ∀ x, P x → ∀ words, D.Answers (G.syndrome x) words (G.observables x)

/-- `corrects(t)`, which is short for `corrects T | |T| ≤ t`: if at most `t` edges have happened, the program has an answer, and it is
right. -/
def Corrects (G : Graph) (t : Nat) : Prop := D.Right G fun x => G.count x ≤ t

theorem Within.mono {D : Decoder W} {G : Graph} {n κ κ' : Nat} (h : D.Within G n κ) (le : κ ≤ κ') : D.Within G n κ' :=
  fun s hs words o a => (h s hs words o a).imp fun _ ⟨⟨e, b⟩, o⟩ => ⟨⟨e, fun y hy => Nat.le_trans (b y hy) (Nat.add_le_add_left le _)⟩, o⟩

theorem Within.explains {D : Decoder W} {G : Graph} {n κ : Nat} (h : D.Within G n κ) : D.Explains G n :=
  fun s hs words o a => (h s hs words o a).imp fun _ ⟨b, o⟩ => ⟨b.1, o⟩

/-- **`total`, together with what every answer is, is true exactly if the rules prove it.** -/
theorem proved_iff {n : Nat} {good : Nat → Nat → Prop} : D.Total n ∧ D.Every n good ↔
    ∀ s < 2 ^ n, ∀ words, Triple (· = D.start s words) D.program fun t => good s (t.var 15) := by
  constructor
  · rintro ⟨total, every⟩ s hs words
    refine .complete ?_
    rintro _ rfl
    rcases total s hs words with ⟨o, t, ⟨f, e⟩, a⟩ | ⟨f, e⟩
    · exact ⟨f, by rw [e]; exact every s hs words _ ⟨t, ⟨f, e⟩, rfl⟩⟩
    · exact ⟨f, by rw [e]; trivial⟩
  · intro h
    refine ⟨fun s hs words => ?_, fun s hs words o ⟨t, e, a⟩ => ?_⟩
    · rcases wp_ends ((h s hs words).wp _ rfl) with ⟨r, _⟩ | ⟨t, e, _, _⟩
      · exact .inr r
      · exact .inl ⟨_, t, e, rfl⟩
    · rcases wp_ends ((h s hs words).wp _ rfl) with ⟨_, no⟩ | ⟨t', e', q, _⟩
      · exact absurd e (no t)
      · exact a ▸ e.unique e' ▸ q

/-- **`corrects T | P T` is true exactly if the rules prove it**, for the program that must not refuse. -/
theorem right_iff {G : Graph} {P : Choice → Prop} : D.Right G P ↔
    ∀ x, P x → ∀ words, Triple (· = D.start (G.syndrome x) words) D.program.sure fun e => e.var 15 = G.observables x := by
  constructor
  · intro h x few words
    exact ends_iff.1 fun _ e => e ▸ h x few words
  · intro h x few words
    exact ends_iff.2 (h x few words) _ rfl

end Decoder
end DecoderProof.IR
