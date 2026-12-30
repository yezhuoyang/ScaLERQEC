import DecoderProof.Named
/-!
# A program with other names

A decoder that uses another one has its text again, but with other numbers for the variables and the arrays.  What is proved about a program
holds for the program with other names, too: `wlp_renamed`.
-/
namespace DecoderProof.IR.Named

/-- Another number for each name; no two names get the same one. -/
structure Renaming where
  var : Nat → Nat
  word : Nat → Nat
  bit : Nat → Nat
  var_inj : ∀ {x y}, var x = var y → x = y
  word_inj : ∀ {x y}, word x = word y → x = y
  bit_inj : ∀ {x y}, bit x = bit y → x = y

def Val.renamed (r : Renaming) : Val → Val
  | .num n => .num n
  | .var x => .var (r.var x)
  | .size e => .size e
  | .weight i => .weight (i.renamed r)
  | .flips i => .flips (i.renamed r)
  | .word a i => .word (r.word a) (i.renamed r)
  | .bit a i => .bit (r.bit a) (i.renamed r)
  | .op o a b => .op o (a.renamed r) (b.renamed r)

def Cmd.renamed (r : Renaming) : Cmd → Cmd
  | .skip => .skip
  | .set x v => .set (r.var x) (v.renamed r)
  | .word a i v => .word (r.word a) (i.renamed r) (v.renamed r)
  | .bit y z a i v => .bit (r.var y) (r.var z) (r.bit a) (i.renamed r) (v.renamed r)
  | .seq p q => .seq (p.renamed r) (q.renamed r)
  | .ite c p q => .ite (c.renamed r) (p.renamed r) (q.renamed r)
  | .loop c p => .loop (c.renamed r) (p.renamed r)
  | .each y z x near i p => .each (r.var y) (r.var z) (r.var x) near (i.renamed r) (p.renamed r)
  | .check c => .check (c.renamed r)
  | .known c => .known (c.renamed r)
  | .ghost p => .ghost (p.renamed r)

namespace Renaming
variable (r : Renaming)

/-- What the program with the old names sees of a state of the program with the new ones. -/
def sees (σ : State) : State where
  var x := σ.var (r.var x)
  word a := σ.word (r.word a)
  bit a := σ.bit (r.bit a)
  rest := σ.rest
  turns := σ.turns

theorem sees_set {σ : State} {x v : Nat} : r.sees (σ.set (r.var x) v) = (r.sees σ).set x v := by
  unfold sees State.set
  congr 1
  funext y
  show write _ _ _ _ = write _ _ _ _
  unfold write
  by_cases e : y = x
  · rw [if_pos e, if_pos (congrArg _ e)]
  · rw [if_neg e, if_neg fun h => e (r.var_inj h)]

theorem sees_word {σ : State} {a i v : Nat} : r.sees (σ.setWord (r.word a) i v) = (r.sees σ).setWord a i v := by
  unfold sees State.setWord
  congr 1
  funext b j
  show put _ _ _ _ _ _ = put _ _ _ _ _ _
  unfold put
  by_cases e : b = a ∧ j = i
  · rw [if_pos e, if_pos ⟨congrArg _ e.1, e.2⟩]
  · rw [if_neg e, if_neg fun h => e ⟨r.word_inj h.1, h.2⟩]

theorem sees_bit {σ : State} {a i : Nat} {v : Bool} : r.sees (σ.setBit (r.bit a) i v) = (r.sees σ).setBit a i v := by
  unfold sees State.setBit
  congr 1
  funext b j
  show put _ _ _ _ _ _ = put _ _ _ _ _ _
  unfold put
  by_cases e : b = a ∧ j = i
  · rw [if_pos e, if_pos ⟨congrArg _ e.1, e.2⟩]
  · rw [if_neg e, if_neg fun h => e ⟨r.bit_inj h.1, h.2⟩]

end Renaming

variable {B : Board} {r : Renaming}

theorem Val.renamed_val {σ : State} (v : Val) : (v.renamed r).val B σ = v.val B (r.sees σ) := by
  induction v with
  | num | var | size => rfl
  | weight i h => exact congrArg B.weight h
  | flips i h => exact congrArg B.flips h
  | word a i h => exact congrArg (σ.word (r.word a)) h
  | bit a i h => exact congrArg (fun i => (σ.bit (r.bit a) i).toNat) h
  | op o a b h h' => show o.eval _ _ = o.eval _ _; rw [h, h']

/-- **What holds for a program holds for the same program with other names**, about what it sees. -/
theorem wlp_renamed {sure : Bool} {p : Cmd} : ∀ {Q : State → Prop} {σ : State}, wlp B sure p Q (r.sees σ) →
    wlp B sure (p.renamed r) (fun τ => Q (r.sees τ)) σ := by
  induction p with
  | skip => exact fun h => h
  | set x v =>
    intro Q σ h
    show Q (r.sees (σ.set _ _))
    rw [r.sees_set, Val.renamed_val]; exact h
  | word a i v =>
    intro Q σ h
    show Q (r.sees (σ.setWord _ _ _))
    rw [r.sees_word, Val.renamed_val, Val.renamed_val]; exact h
  | bit y z a i v =>
    intro Q σ h
    show Q (r.sees (σ.setBit _ _ _))
    rw [r.sees_bit, Val.renamed_val, Val.renamed_val]; exact h
  | seq p q hp hq => exact fun h => wlp_mono (p := p.renamed r) (fun _ => hq) (hp h)
  | ite c p q hp hq =>
    exact fun h => ⟨fun n => hp (h.1 (Val.renamed_val c ▸ n)), fun z => hq (h.2 (Val.renamed_val c ▸ z))⟩
  | loop c p hp =>
    exact fun ⟨I, first, turn⟩ => ⟨fun τ => I (r.sees τ), first, fun τ i =>
      ⟨fun n => ⟨((turn _ i).1 (Val.renamed_val c ▸ n)).1, hp ((turn _ i).1 (Val.renamed_val c ▸ n)).2⟩,
        fun z => (turn _ i).2 (Val.renamed_val c ▸ z)⟩⟩
  | each y z x near i p hp =>
    intro Q σ ⟨I, first, turn, last⟩
    refine ⟨fun l τ => I l (r.sees τ), by rw [Val.renamed_val]; exact first, fun d l τ h => ⟨(turn d l _ h).1, hp ?_⟩, fun τ h => last _ h⟩
    rw [r.sees_set]; exact (turn d l _ h).2
  | check c => exact fun h => ⟨fun s => (Val.renamed_val c).symm ▸ h.1 s, fun n => h.2 (Val.renamed_val c ▸ n)⟩
  | known c => exact fun h n => h (Val.renamed_val c ▸ n)
  | ghost p hp => exact fun h => hp h

end DecoderProof.IR.Named
