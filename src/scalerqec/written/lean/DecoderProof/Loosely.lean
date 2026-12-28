import DecoderProof.Loops
/-!
# From `sure` to the promise without it

If a part of a program ends for some number of turns, it also keeps its postcondition when the turns are not counted (`wlp_loose`).  So each loop is
proved once.
-/
namespace DecoderProof.IR.Named
variable {B : Board}

theorem val_turns {σ : State} {n : Nat} : ∀ v : Val, v.val B { σ with turns := n } = v.val B σ
  | .num _ | .size _ | .var _ => rfl
  | .word _ i | .bit _ i | .weight i | .flips i => by simp only [Val.val, val_turns i]
  | .op _ a b => by simp only [Val.val, val_turns a, val_turns b]

theorem wlp_loose {p : Cmd} : ∀ {Q : State → Prop} {σ : State} {n : Nat}, wlp B true p Q { σ with turns := n } →
    wlp B false p (fun τ => ∃ m, Q { τ with turns := m }) σ := by
  induction p with
  | skip => exact fun {_ _ n} h => ⟨n, h⟩
  | set x v => exact fun {Q σ n} h => ⟨n, by have h : Q (State.set { σ with turns := n } x (v.val B { σ with turns := n })) := h
                                             rw [val_turns] at h; exact h⟩
  | word a i v => exact fun {Q σ n} h => ⟨n, by
      have h : Q (State.setWord { σ with turns := n } a (i.val B { σ with turns := n }) (v.val B { σ with turns := n })) := h
      rw [val_turns i, val_turns v] at h; exact h⟩
  | bit _ _ a i v => exact fun {Q σ n} h => ⟨n, by
      have h : Q (State.setBit { σ with turns := n } a (i.val B { σ with turns := n }) (v.val B { σ with turns := n } % 2 == 1)) := h
      rw [val_turns i, val_turns v] at h; exact h⟩
  | seq p q hp hq =>
    intro Q σ n h
    show wlp B false p (wlp B false q _) σ
    exact wlp_mono (fun τ ⟨_, h⟩ => hq h) (hp h)
  | ite c p q hp hq => exact fun h => ⟨fun g => hp (h.1 (by rw [val_turns]; exact g)), fun g => hq (h.2 (by rw [val_turns]; exact g))⟩
  | loop c p hp =>
    intro Q σ n ⟨I, first, turn⟩
    refine ⟨fun τ => ∃ m, I { τ with turns := m }, ⟨n, first⟩, fun τ ⟨m, i⟩ => ⟨fun g => ⟨fun h => (nomatch h), ?_⟩, fun z => ⟨m, (turn _ i).2 (by rw [val_turns]; exact z)⟩⟩⟩
    exact hp (σ := τ.tick) (n := m - 1) ((turn _ i).1 (by rw [val_turns]; exact g)).2
  | each _ _ x near i p hp =>
    intro Q σ n ⟨I, first, turn, last⟩
    refine ⟨fun l τ => ∃ m, I l { τ with turns := m }, ⟨n, by rw [val_turns] at first; exact first⟩, fun d l τ ⟨m, i⟩ => ⟨fun h => (nomatch h), ?_⟩,
      fun τ ⟨m, i⟩ => ⟨m, last _ i⟩⟩
    exact hp (σ := τ.tick.set x d) (n := m - 1) (turn _ _ _ i).2
  | check c => exact fun {_ _ n} h => ⟨fun h => (nomatch h), fun g => ⟨n, h.2 (by rw [val_turns]; exact g)⟩⟩
  | known c => exact fun {_ _ n} h g => ⟨n, h (by rw [val_turns]; exact g)⟩
  | ghost p hp => exact fun h => hp h

/-- **A part that ends** after at most `need` turns, in a program where the turns are counted or not. -/
theorem part {sure : Bool} {p : Cmd} {need : Nat} {Q : State → Prop} {σ : State} (P : State → Prop) (free : ∀ τ m, P { τ with turns := m } → P τ)
    (h : ∀ n, need ≤ n → wlp B true p (fun τ => P τ ∧ n ≤ τ.turns + need) { σ with turns := n }) (enough : sure = true → need ≤ σ.turns)
    (last : ∀ τ, But p.writes σ τ → P τ → (sure = true → σ.turns ≤ τ.turns + need) → Q τ) : wlp B sure p Q σ := by
  cases sure with
  | true => exact wlp_mono (fun τ h => last τ h.2 h.1.1 fun _ => h.1.2) (wlp_frame (h σ.turns (enough rfl)))
  | false => exact wlp_mono (fun τ ⟨⟨m, h⟩, b⟩ => last τ b (free τ m h.1) fun h => (nomatch h)) (wlp_frame (wlp_loose (h need (Nat.le_refl _))))

end DecoderProof.IR.Named
