import DecoderProof.Named
/-!
# Loops that count

Rules for proofs about programs with names that are written by hand, also about the turns of their loops:

* `wlp_frame`: what a program does not write is known after it;
* `whiles`: a loop with an invariant;
* `counts` and `upto`: `for i < n`, with an invariant for each number `i`;
* `wlp_each`: `for x in` a list of the graph, one turn after the other.
-/
namespace DecoderProof.IR.Named

/-- What a program does not write stays, besides all else that holds after it. -/
theorem wlp_frame {B : Board} {sure : Bool} {p : Cmd} {Q : State → Prop} {σ : State} (h : wlp B sure p Q σ) :
    wlp B sure p (fun τ => Q τ ∧ But p.writes σ τ) σ := wlp_and h (wlp_but B p σ)

theorem But.ticked {l : List Name} {σ τ : State} (h : But (.turns :: l) σ τ) : But (.turns :: l) σ τ.tick :=
  ⟨h.var, h.word, h.bit, h.rest, fun o => absurd (.head _) o⟩

/-- A loop with an invariant that also says that turns are left.  In each turn, and after the last, it is known what the loop does not
write. -/
theorem whiles {B : Board} {c : Val} {p : Cmd} {Q : State → Prop} {σ : State} (I : State → Prop) (first : I σ)
    (turn : ∀ τ, But (.turns :: p.writes) σ τ → I τ → c.val B τ ≠ 0 → 0 < τ.turns ∧ wlp B true p I τ.tick)
    (last : ∀ τ, But (.turns :: p.writes) σ τ → I τ → c.val B τ = 0 → Q τ) : wlp B true (.loop c p) Q σ := by
  refine ⟨fun τ => But (.turns :: p.writes) σ τ ∧ I τ, ⟨.rfl, first⟩, fun τ ⟨same, inv⟩ => ⟨fun go => ?_, last τ same inv⟩⟩
  have body := turn τ same inv go
  refine ⟨fun _ => body.1, wlp_mono (fun υ h => ⟨?_, h.1⟩) (wlp_frame body.2)⟩
  have t : But (.turns :: p.writes) τ τ.tick := But.rfl.ticked
  exact same.trans (t.trans h.2 (fun _ m => m) fun _ m => .tail _ m) (fun _ m => m) fun _ m => m

/-- **`for i < n`** with an invariant for each number `i`, which also says that turns are left. -/
theorem counts {B : Board} {p : Cmd} {i n : Nat} {bound : Size} {Q : State → Prop} {σ : State} (I : Nat → State → Prop)
    (val : bound.val B = n) (zero : σ.var i = 0) (first : I 0 σ)
    (turn : ∀ k τ, k < n → But (.turns :: p.writes) σ τ → τ.var i = k → I k τ →
      0 < τ.turns ∧ wlp B true p (fun υ => υ.var i = k + 1 ∧ I (k + 1) υ) τ.tick)
    (last : ∀ τ, But (.turns :: p.writes) σ τ → I n τ → Q τ) :
    wlp B true (.loop (.op .ltu (.var i) (.size bound)) p) Q σ := by
  have cond (τ : State) : (Val.op .ltu (.var i) (.size bound)).val B τ = if τ.var i < n then 1 else 0 := by
    show (if τ.var i < bound.val B then 1 else 0) = _
    rw [val]
  refine whiles (fun τ => ∃ k ≤ n, τ.var i = k ∧ I k τ) ⟨0, Nat.zero_le _, zero, first⟩ (fun τ same ⟨k, le, eq, inv⟩ go => ?_)
    fun τ same ⟨k, le, eq, inv⟩ stop => ?_
  · rw [cond] at go
    have lt : k < n := by rw [← eq]; exact Classical.byContradiction fun no => go (if_neg no)
    have body := turn k τ lt same eq inv
    exact ⟨body.1, wlp_mono (fun υ h => ⟨k + 1, lt, h⟩) body.2⟩
  · rw [cond] at stop
    have : k = n := by
      have : ¬ τ.var i < n := fun lt => by rw [if_pos lt] at stop; cases stop
      omega
    subst this
    exact last τ same inv

/-- The same with a limit for the turns: each turn needs at most `a` turns of other loops, and `rest` turns are left at the end. -/
theorem upto {B : Board} {p : Cmd} {i n : Nat} {bound : Size} {Q : State → Prop} {σ : State} (I : Nat → State → Prop) (rest a : Nat)
    (val : bound.val B = n) (zero : σ.var i = 0) (first : I 0 σ) (enough : rest + n * (a + 1) ≤ σ.turns)
    (turn : ∀ k τ, k < n → But (.turns :: p.writes) σ τ → τ.var i = k → I k τ → ∀ left, left + a ≤ τ.turns - 1 →
      wlp B true p (fun υ => υ.var i = k + 1 ∧ I (k + 1) υ ∧ left ≤ υ.turns) τ.tick)
    (last : ∀ τ, But (.turns :: p.writes) σ τ → I n τ → rest ≤ τ.turns → Q τ) :
    wlp B true (.loop (.op .ltu (.var i) (.size bound)) p) Q σ := by
  refine counts (fun k τ => I k τ ∧ rest + (n - k) * (a + 1) ≤ τ.turns) val zero ⟨first, enough⟩
    (fun k τ lt same eq inv => ?_) fun τ same inv => last τ same inv.1 (Nat.le_trans (Nat.le_add_right _ _) inv.2)
  have left := inv.2
  rw [show n - k = n - (k + 1) + 1 by omega, Nat.add_mul, Nat.one_mul] at left
  exact ⟨by omega, turn k τ lt same eq inv.1 (rest + (n - (k + 1)) * (a + 1)) (by omega)⟩

/-- The turns of `for x in l`, one after the other. -/
def through (B : Board) (sure : Bool) (x : Nat) (p : Cmd) (Q : State → Prop) : List Nat → State → Prop
  | [], σ => Q σ
  | d :: l, σ => (sure = true → 0 < σ.turns) ∧ wlp B sure p (through B sure x p Q l) (σ.tick.set x d)

/-- **`for x in g.ends[i]`**, without an invariant if the list is known. -/
theorem wlp_each {B : Board} {sure near : Bool} {p : Cmd} {y z x : Nat} {i : Val} {Q : State → Prop} {σ : State}
    (h : through B sure x p Q (B.list near (i.val B σ)) σ) : wlp B sure (.each y z x near i p) Q σ :=
  ⟨through B sure x p Q, h, fun _ _ _ t => t, fun _ t => t⟩

end DecoderProof.IR.Named
