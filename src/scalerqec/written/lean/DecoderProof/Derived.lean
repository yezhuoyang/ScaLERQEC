import DecoderProof.Formula
/-!
# Derivations

A `Proof` is a program with names together with the invariants of its loops.  Each of its parts stands for a rule of Hoare logic:

* `step`: H-assign, H-store, H-require, and H-seq and H-if for a part without loops;
* `keep`: H-frame, for a part that writes nothing that is read after it;
* `seq`: H-seq, and `ite`: H-if;
* `loop`: H-while, and `each`: H-for.

`Proof.pre` is what has to hold before the program, and `Proof.needs` says what is to be proved, which are statements about each loop:
the invariant is true again after a turn, and it is enough at the end.  `Proof.framed` checks the parts with `keep`.  The rest follows
(`Proof.right`).
-/
namespace DecoderProof.IR.Named

/-! ## What a condition after a program reads before it -/

/-- `Q` depends only on these names, or, for `none`, perhaps on everything. -/
def About (l : Option (List Name)) (Q : State → Prop) : Prop := ∀ l', l = some l' → ∀ {σ τ}, Same l' σ τ → Q σ → Q τ

/-- The names that `wlp` of a program reads, if the condition after it reads `l`.  Loops need an invariant for that. -/
def Cmd.reads : Cmd → Option (List Name) → Option (List Name)
  | .skip, l => l
  | .set x v, l => l.map fun l => v.names ++ l.filter (· != .var x)
  | .word _ i v, l | .bit _ _ _ i v, l => l.map fun l => i.names ++ (v.names ++ l)
  | .seq p q, l => p.reads (q.reads l)
  | .ite c p q, l => match p.reads l, q.reads l with
    | some a, some b => some (c.names ++ (a ++ b))
    | _, _ => none
  | .loop _ _, _ | .each _ _ _ _ _ _, _ => none
  | .check c, l | .known c, l => l.map (c.names ++ ·)
  | .ghost p, l => p.reads l

variable {B : Board}

theorem wlp_about {sure : Bool} {p : Cmd} : ∀ {l : Option (List Name)} {Q : State → Prop}, About l Q → About (p.reads l) (wlp B sure p Q) := by
  induction p with
  | skip => exact fun h => h
  | set x v =>
    intro l Q h l' e σ τ s q
    cases l with
    | none => cases e
    | some l =>
      cases e
      refine h l rfl (σ := σ.set x (v.val B σ)) (τ := τ.set x (v.val B τ)) ⟨fun y i => ?_, fun a i => s.right.word a ?_, fun a i => s.right.bit a ?_, s.rest,
        fun i => s.right.turns ?_⟩ q
      · show write _ _ _ _ = write _ _ _ _
        unfold write; split
        · exact Val.kept s.left
        · rename_i o; exact s.right.var y (List.mem_filter.2 ⟨i, by simpa using o⟩)
      · exact List.mem_filter.2 ⟨i, by simp⟩
      · exact List.mem_filter.2 ⟨i, by simp⟩
      · exact List.mem_filter.2 ⟨i, by simp⟩
  | word a i v =>
    intro l Q h l' e σ τ s q
    cases l with
    | none => cases e
    | some l =>
      cases e
      refine h l rfl (σ := σ.setWord a (i.val B σ) (v.val B σ)) (τ := τ.setWord a (i.val B τ) (v.val B τ))
        ⟨s.right.right.var, fun b m => ?_, s.right.right.bit, s.rest, s.right.right.turns⟩ q
      show put _ _ _ _ _ = put _ _ _ _ _
      funext j; unfold put; rw [Val.kept s.left, Val.kept s.right.left, s.right.right.word b m]
  | bit y z a i v =>
    intro l Q h l' e σ τ s q
    cases l with
    | none => cases e
    | some l =>
      cases e
      refine h l rfl (σ := σ.setBit a (i.val B σ) (v.val B σ % 2 == 1)) (τ := τ.setBit a (i.val B τ) (v.val B τ % 2 == 1))
        ⟨s.right.right.var, s.right.right.word, fun b m => ?_, s.rest, s.right.right.turns⟩ q
      show put _ _ _ _ _ = put _ _ _ _ _
      funext j; unfold put; rw [Val.kept s.left, Val.kept s.right.left, s.right.right.bit b m]
  | seq p q hp hq => exact fun h => hp (hq h)
  | ite c p q hp hq =>
    intro l Q h l' e σ τ s w
    unfold Cmd.reads at e
    split at e
    · rename_i a b ha hb
      cases e
      have z := Val.kept (B := B) s.left
      exact ⟨fun n => hp h a ha s.right.left (w.1 (z ▸ n)), fun n => hq h b hb s.right.right (w.2 (z ▸ n))⟩
    · cases e
  | loop | each => intro l Q h l' e; cases e
  | check c =>
    intro l Q h l' e σ τ s q
    cases l with
    | none => cases e
    | some l => cases e; exact ⟨fun k => Val.kept s.left ▸ q.1 k, fun n => h l rfl s.right (q.2 (Val.kept s.left ▸ n))⟩
  | known c =>
    intro l Q h l' e σ τ s q n
    cases l with
    | none => cases e
    | some l => cases e; exact h l rfl s.right (q (Val.kept s.left ▸ n))
  | ghost p hp => exact fun h => hp h

/-! ## Derivations -/

inductive Proof where
  | step (p : Cmd)
  | keep (p : Cmd)
  | seq (p q : Proof)
  | ite (c : Val) (p q : Proof)
  | loop (c : Val) (inv : Formula) (p : Proof)
  | each (place last x : Nat) (near : Bool) (i : Val) (inv : Formula) (p : Proof)
deriving DecidableEq, Repr

namespace Proof

/-- The program. -/
def cmd : Proof → Cmd
  | .step p | .keep p => p
  | .seq p q => .seq p.cmd q.cmd
  | .ite c p q => .ite c p.cmd q.cmd
  | .loop c _ p => .loop c p.cmd
  | .each y z x near i _ p => .each y z x near i p.cmd

/-- The names that `pre` reads, if the condition after the program reads `l`. -/
def reads : Proof → Option (List Name) → Option (List Name)
  | .step p, l => p.reads l
  | .keep _, l => l
  | .seq p q, l => p.reads (q.reads l)
  | .ite c p q, l => match p.reads l, q.reads l with
    | some a, some b => some (c.names ++ (a ++ b))
    | _, _ => none
  | .loop _ I _, _ => some I.names
  | .each _ _ _ _ i I _, _ => some (i.names ++ I.names)

/-- No part with `keep` is in it: these say nothing about whether the program ends. -/
def whole : Proof → Bool
  | .step _ => true
  | .keep _ => false
  | .seq p q | .ite _ p q => p.whole && q.whole
  | .loop _ _ p | .each _ _ _ _ _ _ p => p.whole

/-- Whether each part with `keep` writes nothing that is read after it. -/
def framed : Proof → Option (List Name) → Bool
  | .step _, _ => true
  | .keep p, l => match l with
    | some l => p.writes.all fun n => !l.contains n
    | none => false
  | .seq p q, l => p.framed (q.reads l) && q.framed l
  | .ite _ p q, l => p.framed l && q.framed l
  | .loop _ I p, _ | .each _ _ _ _ _ I p, _ => p.framed (some I.names)

variable (B : Board) (sure : Bool) (σ₀ : State)

/-- What has to hold before the program, so that `Q` holds after it. -/
def pre : Proof → (State → Prop) → State → Prop
  | .step p, Q => wlp B sure p Q
  | .keep _, Q => Q
  | .seq p q, Q => p.pre (q.pre Q)
  | .ite c p q, Q => fun σ => (c.val B σ ≠ 0 → p.pre Q σ) ∧ (c.val B σ = 0 → q.pre Q σ)
  | .loop _ I _, _ => I.holds B σ₀
  | .each _ _ _ near i I _, _ => fun σ => I.holds B σ₀ { σ with rest := B.list near (i.val B σ) }

/-- What is to be proved.  With `sure`, a turn is left whenever a loop takes one. -/
def needs : Proof → (State → Prop) → Prop
  | .step _, _ | .keep _, _ => True
  | .seq p q, Q => p.needs (q.pre B sure σ₀ Q) ∧ q.needs Q
  | .ite _ p q, Q => p.needs Q ∧ q.needs Q
  | .loop c I p, Q =>
      (∀ σ, I.holds B σ₀ σ → c.val B σ ≠ 0 → (sure = true → 0 < σ.turns) ∧ p.pre B sure σ₀ (I.holds B σ₀) σ.tick) ∧
      p.needs (I.holds B σ₀) ∧ ∀ σ, I.holds B σ₀ σ → c.val B σ = 0 → Q σ
  | .each _ _ x _ _ I p, Q =>
      (∀ d l (σ : State), I.holds B σ₀ { σ with rest := d :: l } →
        (sure = true → 0 < σ.turns) ∧ p.pre B sure σ₀ (fun τ => I.holds B σ₀ { τ with rest := l }) (σ.tick.set x d)) ∧
      (∀ l : List Nat, p.needs fun τ => I.holds B σ₀ { τ with rest := l }) ∧ ∀ σ : State, I.holds B σ₀ { σ with rest := [] } → Q σ

variable {B sure σ₀}

theorem about {P : Proof} : ∀ {l : Option (List Name)} {Q : State → Prop}, About l Q → About (P.reads l) (P.pre B sure σ₀ Q) := by
  induction P with
  | step p => exact fun h => wlp_about h
  | keep p => exact fun h => h
  | seq p q hp hq => exact fun h => hp (hq h)
  | ite c p q hp hq =>
    intro l Q h l' e σ τ s w
    unfold reads at e
    split at e
    · rename_i a b ha hb
      cases e
      have z := Val.kept (B := B) s.left
      exact ⟨fun n => hp h a ha s.right.left (w.1 (z ▸ n)), fun n => hq h b hb s.right.right (w.2 (z ▸ n))⟩
    · cases e
  | loop c I p hp => intro l Q h l' e σ τ s; cases e; exact (Formula.kept s).2
  | each y z x near i I p hp =>
    intro l Q h l' e σ τ s q
    cases e
    show I.holds B σ₀ { τ with rest := _ }
    rw [Val.kept s.left]
    exact (Formula.kept (σ := { σ with rest := B.list near (i.val B σ) }) (τ := { τ with rest := B.list near (i.val B σ) })
      ⟨s.right.var, s.right.word, s.right.bit, rfl, s.right.turns⟩).2 q

/-- **What the invariants promise is true.** -/
theorem right {P : Proof} : ∀ {l : Option (List Name)} {Q : State → Prop}, About l Q → P.framed l = true → (sure = true → P.whole = true) →
    P.needs B sure σ₀ Q → ∀ {σ}, P.pre B sure σ₀ Q σ → wlp B sure P.cmd Q σ := by
  induction P with
  | step p => exact fun {_ _} _ _ _ _ {_} h => h
  | keep p =>
    intro l Q r f k _ σ h
    cases sure with
    | true => exact absurd (k rfl) (by simp [whole])
    | false =>
      unfold framed at f
      split at f
      · refine wlp_mono (fun τ b => r _ rfl (.but b fun n m w => ?_) h) (wlp_but B p σ)
        have := List.all_eq_true.1 f n w
        simp [m] at this
      · cases f
  | seq p q hp hq =>
    intro l Q r f k n σ h
    have f := Bool.and_eq_true_iff.1 f
    exact wlp_mono (p := p.cmd) (fun _ => hq r f.2 (fun e => (Bool.and_eq_true_iff.1 (k e)).2) n.2)
      (hp (about r) f.1 (fun e => (Bool.and_eq_true_iff.1 (k e)).1) n.1 h)
  | ite c p q hp hq =>
    intro l Q r f k n σ h
    have f := Bool.and_eq_true_iff.1 f
    exact ⟨fun e => hp r f.1 (fun e => (Bool.and_eq_true_iff.1 (k e)).1) n.1 (h.1 e),
      fun e => hq r f.2 (fun e => (Bool.and_eq_true_iff.1 (k e)).2) n.2 (h.2 e)⟩
  | loop c I p hp =>
    intro l Q r f k n σ h
    exact ⟨I.holds B σ₀, h, fun τ i => ⟨fun e => ⟨(n.1 τ i e).1,
      hp (fun _ e _ _ s => by cases e; exact (Formula.kept s).2) f k n.2.1 (n.1 τ i e).2⟩, n.2.2 τ i⟩⟩
  | each y z x near i I p hp =>
    intro l Q r f k n σ h
    exact ⟨fun l τ => I.holds B σ₀ { τ with rest := l }, h, fun d l τ i => ⟨(n.1 d l τ i).1,
      hp (fun _ e σ τ s => by
        cases e
        exact (Formula.kept (σ := { σ with rest := l }) (τ := { τ with rest := l }) ⟨s.var, s.word, s.bit, rfl, s.turns⟩).2)
        f k (n.2.1 l) (n.1 d l τ i).2⟩, n.2.2⟩

end Proof
end DecoderProof.IR.Named
