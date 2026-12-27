import DecoderProof.IR
/-!
# A logic for programs in DecoderIR

`Valid P p Q` is a statement about runs: from every state with `P`, the program `p` ends, and then `Q` holds or it has refused.
`Triple P p Q` is a derivation with eight rules.  Both say the same: what has a derivation is true (`Triple.sound`), and what is
true has a derivation (`Triple.complete`).  The rules for loops ask for an invariant and for a number that becomes smaller in every
turn, and the last rule for facts about numbers.
-/
namespace DecoderProof.IR

/-- From every state with `P` the program ends, without leaving its memory, and `Q` holds then unless it refuses. -/
def Valid (P : State → Prop) (p : Stmt) (Q : State → Prop) : Prop := ∀ s, P s → ∃ f, (run f p s).Meets Q

/-- Derivations. -/
inductive Triple : (State → Prop) → Stmt → (State → Prop) → Prop
  | skip {Q} : Triple Q .skip Q
  | assign {Q x e} : Triple (fun s => e.ok s ∧ Q { s with var := write s.var x (e.val s) }) (.set x e) Q
  | store {Q a e} : Triple (fun s => a.ok s ∧ e.ok s ∧ a.val s < s.room ∧ Q { s with mem := write s.mem (a.val s) (e.val s) }) (.store a e) Q
  | seq {P R Q p q} : Triple P p R → Triple R q Q → Triple P (.seq p q) Q
  | branch {P Q c p q} : (∀ s, P s → c.ok s) → Triple (fun s => P s ∧ c.val s ≠ 0) p Q → Triple (fun s => P s ∧ c.val s = 0) q Q →
      Triple P (.ite c p q) Q
  /-- `I` holds before every turn, and `left` becomes smaller. -/
  | while {c p} (I : State → Prop) (left : State → Nat) : (∀ s, I s → c.ok s) →
      (∀ n, Triple (fun s => I s ∧ c.val s ≠ 0 ∧ left s = n) p fun s => I s ∧ left s < n) → Triple I (.loop c p) fun s => I s ∧ c.val s = 0
  | require {P c} : (∀ s, P s → c.ok s) → Triple P (.check c) fun s => P s ∧ c.val s ≠ 0
  | weaken {P P' Q Q' p} : (∀ s, P s → P' s) → Triple P' p Q' → (∀ s, Q' s → Q s) → Triple P p Q

/-! ## The weakest precondition says the same as the runs -/

private theorem turns_of_run {c : Exp} {p : Stmt} {Q : State → Prop} (body : ∀ {R : State → Prop} {f s}, (run f p s).Meets R → wp p R s) :
    ∀ {f s}, (run f (.loop c p) s).Meets Q → ∃ n, turns (wp p) c Q n s := by
  intro f
  induction f with
  | zero =>
    intro s h
    rw [run] at h
    split at h
    · split at h
      · exact ⟨0, ‹_›, ‹_›, h⟩
      · exact h.elim
    · exact h.elim
  | succ f ih =>
    intro s h
    rw [run] at h
    split at h
    · split at h
      · exact ⟨0, ‹_›, ‹_›, h⟩
      · rename_i o z
        cases e : run f p s with
        | failed => simp only [e] at h; exact h.elim
        | refused => exact ⟨1, o, z, body (f := f) (by rw [e]; trivial)⟩
        | done t =>
          simp only [e] at h
          obtain ⟨n, w⟩ := ih h
          exact ⟨n + 1, o, z, body (f := f) (by rw [e]; exact w)⟩
    · exact h.elim

/-- **Nothing is lost**: what a run shows, the weakest precondition says. -/
theorem wp_of_run {p : Stmt} : ∀ {Q : State → Prop} {f : Nat} {s : State}, (run f p s).Meets Q → wp p Q s := by
  induction p with
  | skip => intro Q f s h; rw [run] at h; exact h
  | set x e => intro Q f s h; rw [run] at h; split at h <;> first | exact ⟨‹_›, h⟩ | exact h.elim
  | store a e =>
    intro Q f s h; rw [run] at h; split at h
    · rename_i o; exact ⟨o.1, o.2.1, o.2.2, h⟩
    · exact h.elim
  | seq p q hp hq =>
    intro Q f s h
    rw [run] at h
    cases e : run f p s with
    | failed => simp only [e] at h; exact h.elim
    | refused => exact hp (f := f) (by rw [e]; trivial)
    | done t => simp only [e] at h; exact hp (f := f) (by rw [e]; exact hq h)
  | ite c p q hp hq =>
    intro Q f s h
    rw [run] at h
    split at h
    · split at h
      · exact ⟨‹_›, fun n => absurd ‹_› n, fun _ => hq h⟩
      · exact ⟨‹_›, fun _ => hp h, fun z => absurd z ‹_›⟩
    · exact h.elim
  | loop c p hp => intro Q f s h; exact turns_of_run (fun h => hp h) h
  | check c =>
    intro Q f s h
    rw [run] at h
    split at h
    · split at h
      · exact ⟨‹_›, fun n => absurd ‹_› n⟩
      · exact ⟨‹_›, fun _ => h⟩
    · exact h.elim

theorem valid_iff_wp {P Q : State → Prop} {p : Stmt} : Valid P p Q ↔ ∀ s, P s → wp p Q s :=
  ⟨fun h s hs => (h s hs).elim fun _ => wp_of_run, fun h s hs => run_of_wp (h s hs)⟩

/-! ## The rules -/

theorem Triple.wp {P Q : State → Prop} {p : Stmt} (d : Triple P p Q) : ∀ s, P s → wp p Q s := by
  induction d with
  | skip | assign | store => exact fun _ h => h
  | seq _ _ hp hq => exact fun s h => wp_mono hq s (hp s h)
  | branch ok _ _ hp hq => exact fun s h => ⟨ok s h, fun n => hp s ⟨h, n⟩, fun z => hq s ⟨h, z⟩⟩
  | @«while» c p I left ok _ step =>
    suffices ∀ n s, I s → left s < n → IR.wp (.loop c p) (fun s => I s ∧ c.val s = 0) s from fun s h => this _ s h (Nat.lt_succ_self _)
    intro n
    induction n with
    | zero => intro _ _ h; exact absurd h (Nat.not_lt_zero _)
    | succ n ih =>
      intro s h small
      by_cases z : c.val s = 0
      · exact ⟨0, ok s h, z, h, z⟩
      · have w := step (left s) s ⟨h, z, rfl⟩
        obtain ⟨f, end_⟩ := run_of_wp w
        cases e : run f p s with
        | failed => rw [e] at end_; exact end_.elim
        | refused => exact ⟨1, ok s h, z, wp_of_run (f := f) (by rw [e]; trivial)⟩
        | done t =>
          rw [e] at end_
          obtain ⟨m, w⟩ := ih t end_.1 (Nat.lt_of_lt_of_le end_.2 (Nat.le_of_lt_succ small))
          exact ⟨m + 1, ok s h, z, wp_of_run (f := f) (by rw [e]; exact w)⟩
  | require ok => exact fun s h => ⟨ok s h, fun n => ⟨h, n⟩⟩
  | weaken hP _ hQ h => exact fun s hs => wp_mono hQ s (h s (hP s hs))

/-- **What has a derivation is true.** -/
theorem Triple.sound {P Q : State → Prop} {p : Stmt} (d : Triple P p Q) : Valid P p Q := valid_iff_wp.2 d.wp

private theorem least {A : Nat → Prop} (h : ∃ n, A n) : ∃ n, A n ∧ ∀ m, A m → n ≤ m := by
  obtain ⟨n, a⟩ := h
  induction n using Nat.strongRecOn with
  | ind n ih =>
    by_cases b : ∃ m, m < n ∧ A m
    · obtain ⟨m, small, am⟩ := b; exact ih m small am
    · exact ⟨n, a, fun m am => Nat.le_of_not_lt fun small => b ⟨m, small, am⟩⟩

private theorem Triple.of_wp {p : Stmt} : ∀ {P Q : State → Prop}, (∀ s, P s → IR.wp p Q s) → Triple P p Q := by
  induction p with
  | skip => exact fun h => .weaken h .skip fun _ q => q
  | set => exact fun h => .weaken h .assign fun _ q => q
  | store => exact fun h => .weaken h .store fun _ q => q
  | seq p q hp hq => exact fun h => .seq (hp h) (hq fun _ w => w)
  | ite c p q hp hq =>
    exact fun h => .branch (fun s hs => (h s hs).1) (hp fun s hs => (h s hs.1).2.1 hs.2) (hq fun s hs => (h s hs.1).2.2 hs.2)
  | check c =>
    intro P Q h
    exact .weaken (P' := fun s => c.ok s ∧ (c.val s ≠ 0 → Q s)) h (.require fun _ hs => hs.1) fun _ hs => hs.1.2 hs.2
  | loop c p hp =>
    intro P Q h
    let left : State → Nat := fun s => open Classical in if e : ∃ n, turns (IR.wp p) c Q n s then (least e).choose else 0
    have left_le : ∀ {n s}, turns (IR.wp p) c Q n s → left s ≤ n := fun {n s} t => by
      have e : ∃ n, turns (IR.wp p) c Q n s := ⟨n, t⟩
      simp only [left, dif_pos e]; exact (least e).choose_spec.2 n t
    have at_left : ∀ {s}, IR.wp (.loop c p) Q s → turns (IR.wp p) c Q (left s) s := fun {s} e => by
      have e : ∃ n, turns (IR.wp p) c Q n s := e
      simp only [left, dif_pos e]; exact (least e).choose_spec.1
    refine .weaken h (.while (IR.wp (.loop c p) Q) left (fun s ⟨n, t⟩ => ?_) fun n => hp fun s ⟨w, z, same⟩ => ?_) fun s ⟨⟨n, t⟩, z⟩ => ?_
    · cases n with
      | zero => exact t.1
      | succ => exact t.1
    · have t := at_left w
      rw [same] at t
      cases n with
      | zero => exact absurd t.2.1 z
      | succ n => exact wp_mono (fun _ t => ⟨⟨n, t⟩, Nat.lt_succ_of_le (left_le t)⟩) s t.2.2
    · cases n with
      | zero => exact t.2.2
      | succ => exact absurd z t.2.1

/-- **What is true has a derivation.** The facts about numbers that `weaken` needs are statements of Lean, so nothing about them is
lost either. -/
theorem Triple.complete {P Q : State → Prop} {p : Stmt} (h : Valid P p Q) : Triple P p Q := .of_wp (valid_iff_wp.1 h)

theorem triple_iff {P Q : State → Prop} {p : Stmt} : Triple P p Q ↔ Valid P p Q := ⟨Triple.sound, Triple.complete⟩

end DecoderProof.IR
