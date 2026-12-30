import DecoderProof.Derived
import DecoderProof.GraphSums
/-!
# Derivations that say nothing about turns

`wlp B true` also counts the turns that the loops of a program may take.  In a derivation this would be a part of every invariant, and the same
part each time.  Here it is proved once, for all programs:

* `does B sure p Q σ` is `wlp B sure p Q σ` without the turns: `Q` holds if `p` ends with an answer, and with `sure` no check fails;
* `Cmd.turning` is a number of turns that is enough for the program: each `for i < n` and each `while c max n` takes `n` of them, times what is in
  its body;
* `does_wlp` and `turns_enough`: from `does` follows `wlp`, with `sure` if this number is there;
* `wlp_does`: a proof that counts turns, with a number of its own, is also one of `does`, which counts none.

A derivation (`Proof` in `Derived.lean`) then needs only what is about its invariants, `Proof.duties`, and `Proof.does` is the same theorem as
`Proof.right`.  With `sure` it may also leave out a part by H-frame, if this part has no checks (`Cmd.certain`).
-/
namespace DecoderProof.IR.Named

/-- The state without its turns. -/
def State.still (σ : State) : State := { σ with turns := 0 }

/-- If the program ends, then with `Q`, and with `sure` no check fails. -/
def does (B : Board) (sure : Bool) : Cmd → (State → Prop) → State → Prop
  | .skip, Q, σ => Q σ
  | .set x v, Q, σ => Q (σ.set x (v.val B σ))
  | .word a i v, Q, σ => Q (σ.setWord a (i.val B σ) (v.val B σ))
  | .bit _ _ a i v, Q, σ => Q (σ.setBit a (i.val B σ) (v.val B σ % 2 == 1))
  | .seq p q, Q, σ => does B sure p (does B sure q Q) σ
  | .ite c p q, Q, σ => (c.val B σ ≠ 0 → does B sure p Q σ) ∧ (c.val B σ = 0 → does B sure q Q σ)
  | .loop c p, Q, σ => ∃ I : State → Prop, I σ ∧ ∀ τ, I τ → (c.val B τ ≠ 0 → does B sure p I τ) ∧ (c.val B τ = 0 → Q τ)
  | .each _ _ x near i p, Q, σ => ∃ I : List Nat → State → Prop, I (B.list near (i.val B σ)) σ ∧
      (∀ d l τ, I (d :: l) τ → does B sure p (I l) (τ.set x d)) ∧ ∀ τ, I [] τ → Q τ
  | .check c, Q, σ => (sure = true → c.val B σ ≠ 0) ∧ (c.val B σ ≠ 0 → Q σ)
  | .known c, Q, σ => c.val B σ ≠ 0 → Q σ
  | .ghost p, Q, σ => does B sure p Q σ

variable {B : Board} {sure : Bool}

theorem does_mono {p : Cmd} : ∀ {Q R : State → Prop} {σ : State}, (∀ τ, Q τ → R τ) → does B sure p Q σ → does B sure p R σ := by
  induction p with
  | skip | set | word | bit => exact fun h w => h _ w
  | seq p q hp hq => exact fun h w => hp (fun _ => hq h) w
  | ite c p q hp hq => exact fun h w => ⟨fun n => hp h (w.1 n), fun z => hq h (w.2 z)⟩
  | loop c p => exact fun h ⟨I, first, turn⟩ => ⟨I, first, fun τ i => ⟨(turn τ i).1, fun z => h τ ((turn τ i).2 z)⟩⟩
  | each y z x near i p => exact fun h ⟨I, first, turn, last⟩ => ⟨I, first, turn, fun τ i => h τ (last τ i)⟩
  | check c => exact fun h w => ⟨w.1, fun n => h _ (w.2 n)⟩
  | known c => exact fun h w n => h _ (w n)
  | ghost p hp => exact fun h w => hp h w

/-- **What holds for each `T` holds for all of them at once.**  A program runs in one way, whatever its invariants speak of. -/
theorem does_all {A : Type} [some : Nonempty A] {p : Cmd} : ∀ {Q : A → State → Prop} {σ : State}, (∀ T, does B sure p (Q T) σ) →
    does B sure p (fun τ => ∀ T, Q T τ) σ := by
  induction p with
  | skip | set | word | bit => exact fun h => h
  | seq p q hp hq => exact fun h => does_mono (p := p) (fun τ t => hq t) (hp h)
  | ite c p q hp hq => exact fun h => ⟨fun n => hp fun T => (h T).1 n, fun z => hq fun T => (h T).2 z⟩
  | loop c p hp =>
    exact fun h => ⟨fun τ => ∀ T, (h T).choose τ, fun T => (h T).choose_spec.1, fun τ t =>
      ⟨fun n => hp fun T => ((h T).choose_spec.2 τ (t T)).1 n, fun z T => ((h T).choose_spec.2 τ (t T)).2 z⟩⟩
  | each y z x near i p hp =>
    exact fun h => ⟨fun l τ => ∀ T, (h T).choose l τ, fun T => (h T).choose_spec.1, fun d l τ t =>
      hp fun T => (h T).choose_spec.2.1 d l τ (t T), fun τ t T => (h T).choose_spec.2.2 τ (t T)⟩
  | check c => exact fun h => ⟨(h (Classical.choice some)).1, fun n T => (h T).2 n⟩
  | known c => exact fun h n T => h T n
  | ghost p hp => exact fun h => hp h

/-! ## From here to `wlp` -/

/-- The values of a program do not depend on the turns. -/
theorem Val.still {v : Val} {σ : State} : v.val B σ.still = v.val B σ := by
  induction v with
  | num | size | var => rfl
  | weight i ih | flips i ih => exact congrArg _ ih
  | word a i ih => exact congrArg (σ.word a) ih
  | bit a i ih => exact congrArg (fun k => (σ.bit a k).toNat) ih
  | op o a b ha hb => simp only [Val.val, ha, hb]

theorem does_wlp {p : Cmd} : ∀ {Q : State → Prop} {σ : State}, does B sure p Q σ.still → wlp B false p (fun τ => Q τ.still) σ := by
  induction p with
  | skip => exact fun h => h
  | set x v => intro Q σ h; unfold does at h; rw [Val.still] at h; exact h
  | word a i v => intro Q σ h; unfold does at h; rw [Val.still, Val.still] at h; exact h
  | bit y z a i v => intro Q σ h; unfold does at h; rw [Val.still, Val.still] at h; exact h
  | seq p q hp hq => exact fun h => wlp_mono (p := p) (fun τ => hq) (hp h)
  | ite c p q hp hq => intro Q σ h; unfold does at h; rw [Val.still] at h; exact ⟨fun n => hp (h.1 n), fun z => hq (h.2 z)⟩
  | loop c p hp =>
    intro Q σ ⟨I, first, turn⟩
    refine ⟨fun τ => I τ.still, first, fun τ i => ⟨fun n => ⟨fun h => (nomatch h), ?_⟩, fun z => (turn _ i).2 (Val.still.trans z)⟩⟩
    exact hp (σ := τ.tick) ((turn _ i).1 (by rw [Val.still]; exact n))
  | each y z x near i p hp =>
    intro Q σ ⟨I, first, turn, last⟩
    refine ⟨fun l τ => I l τ.still, by rw [Val.still] at first; exact first, fun d l τ i => ⟨fun h => (nomatch h), ?_⟩, fun τ => last _⟩
    exact hp (σ := τ.tick.set x d) (turn d l _ i)
  | check c => intro Q σ h; unfold does at h; rw [Val.still] at h; exact ⟨fun h => (nomatch h), h.2⟩
  | known c => intro Q σ h; unfold does at h; rw [Val.still] at h; exact h
  | ghost p hp => exact fun h => hp h

/-! ## How many turns are enough -/

/-- The program ends with `i ← i + 1`, and changes `i` nowhere else. -/
def Cmd.counted (i : Nat) : Cmd → Bool
  | .set x v => x == i && v == .op .add (.var i) (.num 1)
  | .seq p q => !p.writes.contains (.var i) && q.counted i
  | _ => false

/-- The variable and the end of `for i < n`. -/
def Val.range : Val → Option (Nat × Size)
  | .op .ltu (.var i) (.size n) => some (i, n)
  | .op .ltu (.var i) (.num n) => if n < IR.size then some (i, .num n) else none
  | _ => none

/-- `l ← l − 1`, and nothing writes `l` after it. -/
def Cmd.lowered (l : Nat) : Cmd → Bool
  | .set x v => x == l && v == .op .sub (.var l) (.num 1)
  | .seq p q => p.lowered l && !q.writes.contains (.var l)
  | _ => false

/-- What `max n` makes of the body of a loop: it refuses if `l` is 0, and otherwise `l` is one less after it. -/
def Cmd.lowers (l : Nat) : Cmd → Bool
  | .seq p q => (p.lowers l && !q.writes.contains (.var l)) || (p == .check (.var l) && q.lowered l)
  | _ => false

/-- Variables, and sizes that they are not above. -/
abbrev AtMost := List (Nat × Size)

/-- This is so in a state. -/
def AtMost.holds (B : Board) (k : AtMost) (σ : State) : Prop := ∀ a ∈ k, σ.var a.1 ≤ a.2.val B

/-- What a program leaves of it. -/
def Cmd.keeps (p : Cmd) (k : AtMost) : AtMost := k.filter fun a => !p.writes.contains (.var a.1)

/-- A value that is a size. -/
def Val.known : Val → Option Size
  | .num n => some (.num n)
  | .size n => some n
  | _ => none

/-- What is known after a program. -/
def Cmd.after : Cmd → AtMost → AtMost
  | .seq p q, k => q.after (p.after k)
  | .set x v, k => match v.known with
    | some n => (x, n) :: Cmd.keeps (.set x v) k
    | none => Cmd.keeps (.set x v) k
  | p, k => p.keeps k

/-- How many turns the loop takes: `for i < n` has `n`, and `while c max n` at most `n`. -/
def Cmd.limit (c : Val) (p : Cmd) (k : AtMost) : Option Size :=
  match c.range with
  | some (i, n) => if p.counted i then some n else (k.find? fun a => p.lowers a.1).map (·.2)
  | none => (k.find? fun a => p.lowers a.1).map (·.2)

/-- A number of turns that is enough for all loops of a program, if `k` is known before it. -/
def Cmd.takes : Cmd → AtMost → Option Size
  | .skip, _ | .set .., _ | .word .., _ | .bit .., _ | .check _, _ | .known _, _ => some (.num 0)
  | .ghost p, _ => match p with
    | .set .. | .word .. | .bit .. => some (.num 0)
    | _ => none
  | .seq p q, k => match p.takes k, q.takes (p.after k) with
    | some a, some b => some (.add a b)
    | _, _ => none
  | .ite _ p q, k => match p.takes k, q.takes k with
    | some a, some b => some (.add a b)
    | _, _ => none
  | .loop c p, k => match Cmd.limit c p k, p.takes (p.keeps k) with
    | some n, some a => some (.mul n (.add a (.num 1)))
    | _, _ => none
  | .each _ _ x near _ p, k => (p.takes (Cmd.keeps (.set x (.num 0)) (p.keeps k))).map fun a => .mul (.longest near) (.add a (.num 1))

/-- A number of turns that is enough for the loops, if they are all `for i < n`, `for x ∈ g.ends[e]` or `while c max n`. -/
def Cmd.turning (p : Cmd) : Option Size := p.takes []

/-- Every loop `for i < n` ends below `2^32`. -/
def Cmd.fits (B : Board) : Cmd → Prop
  | .seq p q | .ite _ p q => p.fits B ∧ q.fits B
  | .loop c p => (∀ i n, c.range = some (i, n) → n.val B < size) ∧ p.fits B
  | .each _ _ _ _ _ p => p.fits B
  | _ => True

theorem range_val {c : Val} {i : Nat} {n : Size} (h : c.range = some (i, n)) (σ : State) : c.val B σ = if σ.var i < n.val B then 1 else 0 := by
  unfold Val.range at h
  split at h
  · cases h; rfl
  · split at h <;> cases h; rfl
  · cases h

private theorem counted_next {i : Nat} {p : Cmd} : ∀ {σ : State}, p.counted i = true → wlp B false p (fun τ => τ.var i = (σ.var i + 1) % size) σ := by
  induction p with
  | set x v =>
    intro σ h
    simp only [Cmd.counted, Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact if_pos rfl
  | seq p q hp hq =>
    intro σ h
    simp only [Cmd.counted, Bool.and_eq_true, Bool.not_eq_true', List.contains_eq_mem, decide_eq_false_iff_not] at h
    refine wlp_mono (p := p) (fun τ b => ?_) (wlp_but B p σ)
    rw [← b.var i h.1]; exact hq h.2
  | _ => intro σ h; cases h

/-- With `sure`, a loop with a limit begins its body only if a turn is left. -/
private theorem lowers_go {l : Nat} {p : Cmd} : ∀ {Q : State → Prop} {σ : State}, p.lowers l = true → does B true p Q σ → σ.var l ≠ 0 := by
  induction p with
  | seq p q hp hq =>
    intro Q σ h w
    simp only [Cmd.lowers, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at h
    rcases h with h | ⟨rfl, _⟩
    · exact hp h.1 w
    · exact w.1 rfl
  | _ => intro Q σ h; cases h

private theorem kept_var {B : Board} {q : Cmd} {l : Nat} {P : Nat → Prop} (no : (!q.writes.contains (.var l)) = true) {τ : State} (h : P (τ.var l)) :
    wlp B false q (fun υ => P (υ.var l)) τ := by
  simp only [Bool.not_eq_true', List.contains_eq_mem, decide_eq_false_iff_not] at no
  exact wlp_mono (p := q) (fun υ b => by rw [b.var l no]; exact h) (wlp_but B q τ)

private theorem lowered_next {l : Nat} {p : Cmd} : ∀ {σ : State}, p.lowered l = true → σ.var l ≠ 0 →
    wlp B false p (fun τ => τ.var l ≤ σ.var l - 1) σ := by
  induction p with
  | set x v =>
    intro σ h some
    simp only [Cmd.lowered, Bool.and_eq_true, beq_iff_eq] at h
    obtain ⟨rfl, rfl⟩ := h
    show (if x = x then (σ.var x + (size - 1)) % size else σ.var x) ≤ _
    have big : size = 4294967296 := rfl
    rw [if_pos rfl, show σ.var x + (size - 1) = σ.var x - 1 + size by omega, Nat.add_mod_right]
    exact Nat.mod_le _ _
  | seq p q hp hq =>
    intro σ h some
    simp only [Cmd.lowered, Bool.and_eq_true] at h
    exact wlp_mono (p := p) (fun τ b => kept_var (P := (· ≤ σ.var l - 1)) h.2 b) (hp h.1 some)
  | _ => intro σ h; cases h

/-- After a turn, one less is left. -/
private theorem lowers_next {l : Nat} {p : Cmd} : ∀ {σ : State}, p.lowers l = true → wlp B false p (fun τ => τ.var l ≤ σ.var l - 1) σ := by
  induction p with
  | seq p q hp hq =>
    intro σ h
    simp only [Cmd.lowers, Bool.or_eq_true, Bool.and_eq_true, beq_iff_eq] at h
    rcases h with h | ⟨rfl, h⟩
    · exact wlp_mono (p := p) (fun τ b => kept_var (P := (· ≤ σ.var l - 1)) h.2 b) (hp h.1)
    · exact ⟨fun h => (nomatch h), fun some => lowered_next h some⟩
  | _ => intro σ h; cases h

private theorem keeps_holds {p : Cmd} {k : AtMost} {σ τ : State} (b : ∀ x, .var x ∉ p.writes → τ.var x = σ.var x) (h : k.holds B σ) :
    (p.keeps k).holds B τ := by
  intro a ha
  obtain ⟨ha, no⟩ := List.mem_filter.1 ha
  simp only [Bool.not_eq_true', List.contains_eq_mem, decide_eq_false_iff_not] at no
  rw [b a.1 no]; exact h a ha

/-- What is known after a program is true. -/
private theorem after_holds {p : Cmd} : ∀ {k : AtMost} {σ : State}, k.holds B σ → wlp B false p ((p.after k).holds B) σ := by
  have other (p : Cmd) {k : AtMost} {σ : State} (h : k.holds B σ) : wlp B false p ((p.keeps k).holds B) σ :=
    wlp_mono (p := p) (fun _ b => keeps_holds b.var h) (wlp_but B p σ)
  induction p with
  | seq p q hp hq => exact fun h => wlp_mono (p := p) (fun τ t => hq t) (hp h)
  | set x v =>
    intro k σ h
    have rest := other (.set x v) h
    show (Cmd.after (.set x v) k).holds B _
    unfold Cmd.after
    split
    · rename_i n e
      intro a ha
      rcases List.mem_cons.1 ha with rfl | ha
      · have : v.val B σ = n.val B := by cases v <;> cases e <;> rfl
        show write σ.var x (v.val B σ) x ≤ _
        rw [show write σ.var x (v.val B σ) x = v.val B σ from if_pos rfl, this]; exact Nat.le_refl _
      · exact rest a ha
    · exact rest
  | skip => exact other .skip
  | word a i v => exact other (.word a i v)
  | bit y z a i v => exact other (.bit y z a i v)
  | ite c p q => exact other (.ite c p q)
  | loop c p => exact other (.loop c p)
  | each y z x near i p => exact other (.each y z x near i p)
  | check c => exact other (.check c)
  | known c => exact other (.known c)
  | ghost p => exact other (.ghost p)

private theorem limit_cases {c : Val} {p : Cmd} {k : AtMost} {n : Size} (h : Cmd.limit c p k = some n) :
    (∃ i, c.range = some (i, n) ∧ p.counted i = true) ∨ ∃ l, (l, n) ∈ k ∧ p.lowers l = true := by
  have second (h : ((k.find? fun a => p.lowers a.1).map (·.2)) = some n) : ∃ l, (l, n) ∈ k ∧ p.lowers l = true := by
    obtain ⟨⟨l, m⟩, found, rfl⟩ := Option.map_eq_some_iff.1 h
    exact ⟨l, List.mem_of_find?_eq_some found, List.find?_some (p := fun a : Nat × Size => p.lowers a.1) found⟩
  unfold Cmd.limit at h
  split at h
  · split at h
    · cases h; exact .inl ⟨_, by assumption, by assumption⟩
    · exact .inr (second h)
  · exact .inr (second h)

private theorem le_max {l : List Nat} : ∀ {a : Nat}, a ≤ l.foldl max a ∧ ∀ i ∈ l, i ≤ l.foldl max a := by
  induction l with
  | nil => exact fun {a} => ⟨Nat.le_refl a, fun _ h => nomatch h⟩
  | cons b l ih =>
    refine fun {a} => ⟨Nat.le_trans (Nat.le_max_left a b) (ih (a := max a b)).1, fun i h => ?_⟩
    rcases List.mem_cons.1 h with h | h
    · subst h; exact Nat.le_trans (Nat.le_max_right a i) (ih (a := max a i)).1
    · exact (ih (a := max a b)).2 i h

theorem list_longest [good : B.Good] {near : Bool} {i : Nat} : (B.list near i).length ≤ (Size.longest near).val B := by
  by_cases h : i < B.rows near
  · exact le_max.2 _ (List.mem_map.2 ⟨i, List.mem_range.2 h, rfl⟩)
  · have : B.list near i = [] := by
      cases near with
      | true => exact List.eq_nil_iff_forall_not_mem.2 fun e m => h (good.ends_lt (Board.mem_near.1 m).2)
      | false =>
        show B.ends i = []
        unfold Board.ends; rw [List.getElem?_eq_none (Nat.not_lt.1 h)]; rfl
    rw [this]; exact Nat.zero_le _

private theorem turns_known [B.Good] {p : Cmd} : ∀ {k : AtMost} {n : Size} {Q : State → Prop} {σ : State} {left : Nat}, p.takes k = some n → p.fits B →
    k.holds B σ → does B true p Q σ.still → left + n.val B ≤ σ.turns → wlp B true p (fun τ => Q τ.still ∧ left ≤ τ.turns) σ := by
  induction p with
  | skip => exact fun _ _ _ h l => ⟨h, Nat.le_trans (Nat.le_add_right _ _) l⟩
  | set x v => intro k n Q σ left _ _ _ h l; unfold does at h; rw [Val.still] at h; exact ⟨h, Nat.le_trans (Nat.le_add_right _ _) l⟩
  | word a i v => intro k n Q σ left _ _ _ h l; unfold does at h; rw [Val.still, Val.still] at h; exact ⟨h, Nat.le_trans (Nat.le_add_right _ _) l⟩
  | bit y z a i v => intro k n Q σ left _ _ _ h l; unfold does at h; rw [Val.still, Val.still] at h; exact ⟨h, Nat.le_trans (Nat.le_add_right _ _) l⟩
  | check c =>
    intro k n Q σ left _ _ _ h l; unfold does at h; rw [Val.still] at h
    exact ⟨h.1, fun n => ⟨h.2 n, Nat.le_trans (Nat.le_add_right _ _) l⟩⟩
  | known c => intro k n Q σ left _ _ _ h l; unfold does at h; rw [Val.still] at h; exact fun n => ⟨h n, Nat.le_trans (Nat.le_add_right _ _) l⟩
  | ghost p hp =>
    intro k n Q σ left e _ _ h l
    unfold Cmd.takes at e
    split at e
    · unfold does does at h; rw [Val.still] at h; exact ⟨h, Nat.le_trans (Nat.le_add_right _ _) l⟩
    · unfold does does at h; rw [Val.still, Val.still] at h; exact ⟨h, Nat.le_trans (Nat.le_add_right _ _) l⟩
    · unfold does does at h; rw [Val.still, Val.still] at h; exact ⟨h, Nat.le_trans (Nat.le_add_right _ _) l⟩
    · cases e
  | seq p q hp hq =>
    intro k n Q σ left e f known h l
    unfold Cmd.takes at e
    split at e
    · rename_i a b ea eb
      cases e
      have l : left + b.val B + a.val B ≤ σ.turns := by simp only [Size.val] at l; omega
      exact wlp_mono (p := p) (fun τ t => hq eb f.2 t.2 t.1.1 t.1.2) (wlp_and (hp ea f.1 known h l) (after_holds known))
    · cases e
  | ite c p q hp hq =>
    intro k n Q σ left e f known h l
    unfold Cmd.takes at e
    split at e
    · rename_i a b ea eb
      cases e
      simp only [Size.val] at l
      unfold does at h; rw [Val.still] at h
      exact ⟨fun n => hp ea f.1 known (h.1 n) (by omega), fun z => hq eb f.2 known (h.2 z) (by omega)⟩
    · cases e
  | loop c p hp =>
    intro k n Q σ left e f known ⟨I, first, turn⟩ l
    unfold Cmd.takes at e
    split at e
    · rename_i m a em ea
      cases e
      simp only [Size.val] at l
      have start : (p.keeps k).holds B σ := keeps_holds (fun _ _ => rfl) known
      have keep {τ : State} (h : (p.keeps k).holds B τ) : wlp B false p ((p.keeps k).holds B) τ.tick :=
        wlp_mono (p := p) (fun υ b x hx => by
          have no := (List.mem_filter.1 hx).2
          simp only [Bool.not_eq_true', List.contains_eq_mem, decide_eq_false_iff_not] at no
          rw [b.var x.1 no]; exact h x hx) (wlp_but B p τ.tick)
      rcases limit_cases em with ⟨i, ec, counted⟩ | ⟨x, mem, lowers⟩
      · have small := f.1 i m ec
        have value := range_val (B := B) ec
        refine ⟨fun τ => (I τ.still ∧ left + (m.val B - τ.var i) * (a.val B + 1) ≤ τ.turns) ∧ (p.keeps k).holds B τ, ⟨⟨first, ?_⟩, start⟩,
          fun τ ⟨⟨inv, l⟩, kept⟩ => ⟨fun n => ?_, fun z => ?_⟩⟩
        · have := Nat.mul_le_mul_right (a.val B + 1) (Nat.sub_le (m.val B) (σ.var i)); omega
        · have lt : τ.var i < m.val B := by
            rw [value] at n; exact Classical.byContradiction fun no => n (if_neg no)
          rw [show m.val B - τ.var i = m.val B - (τ.var i + 1) + 1 by omega, Nat.add_mul, Nat.one_mul] at l
          refine ⟨fun _ => by omega, ?_⟩
          have body := hp (σ := τ.tick) (left := left + (m.val B - (τ.var i + 1)) * (a.val B + 1)) ea f.2 kept ((turn _ inv).1 (by rw [Val.still]; exact n))
            (show _ ≤ τ.turns - 1 by omega)
          refine wlp_and (wlp_mono (p := p) (fun υ t => ⟨t.1.1, ?_⟩) (wlp_and body (counted_next counted))) (keep kept)
          have next : υ.var i = (τ.var i + 1) % size := t.2
          rw [Nat.mod_eq_of_lt (by omega)] at next
          rw [next]; exact t.1.2
        · exact ⟨(turn _ inv).2 (Val.still.trans z), by omega⟩
      · refine ⟨fun τ => (I τ.still ∧ left + τ.var x * (a.val B + 1) ≤ τ.turns) ∧ (p.keeps k).holds B τ, ⟨⟨first, ?_⟩, start⟩,
          fun τ ⟨⟨inv, l⟩, kept⟩ => ⟨fun n => ?_, fun z => ⟨(turn _ inv).2 (Val.still.trans z), by omega⟩⟩⟩
        · have := Nat.mul_le_mul_right (a.val B + 1) (show σ.var x ≤ m.val B from known _ mem); omega
        · have go := (turn _ inv).1 (by rw [Val.still]; exact n)
          have some : τ.var x ≠ 0 := lowers_go (σ := τ.still) lowers go
          rw [show τ.var x = τ.var x - 1 + 1 by omega, Nat.add_mul, Nat.one_mul] at l
          refine ⟨fun _ => by omega, ?_⟩
          have body := hp (σ := τ.tick) (left := left + (τ.var x - 1) * (a.val B + 1)) ea f.2 kept go (show _ ≤ τ.turns - 1 by omega)
          refine wlp_and (wlp_mono (p := p) (fun υ t => ⟨t.1.1, ?_⟩) (wlp_and body (lowers_next lowers))) (keep kept)
          have next : υ.var x ≤ τ.var x - 1 := t.2
          have := Nat.mul_le_mul_right (a.val B + 1) next
          have := t.1.2
          omega
    · cases e
  | each y z x near i p hp =>
    intro k n Q σ left e f known ⟨I, first, turn, last⟩ l
    unfold Cmd.takes at e
    rw [Option.map_eq_some_iff] at e
    obtain ⟨a, ea, rfl⟩ := e
    simp only [Size.val] at l
    have start : (Cmd.keeps (.set x (.num 0)) (p.keeps k)).holds B σ := keeps_holds (fun _ _ => rfl) (keeps_holds (fun _ _ => rfl) known)
    refine ⟨fun l τ => (I l τ.still ∧ left + l.length * (a.val B + 1) ≤ τ.turns) ∧ (Cmd.keeps (.set x (.num 0)) (p.keeps k)).holds B τ,
      ⟨⟨by rw [Val.still] at first; exact first, ?_⟩, start⟩, fun d l τ ⟨⟨inv, l⟩, kept⟩ => ?_, fun τ ⟨⟨inv, l⟩, _⟩ => ⟨last _ inv, by omega⟩⟩
    · have := Nat.mul_le_mul_right (a.val B + 1) (list_longest (B := B) (near := near) (i := i.val B σ))
      simp only [Size.val] at this
      omega
    · rw [List.length_cons, Nat.add_mul, Nat.one_mul] at l
      have there : (Cmd.keeps (.set x (.num 0)) (p.keeps k)).holds B (τ.tick.set x d) := by
        intro b hb
        have no := (List.mem_filter.1 hb).2
        simp only [Cmd.writes, Bool.not_eq_true', List.contains_eq_mem, decide_eq_false_iff_not, List.mem_singleton, Name.var.injEq] at no
        rw [show (τ.tick.set x d).var b.1 = τ.var b.1 from if_neg no]; exact kept b hb
      refine ⟨fun _ => by omega, wlp_and (hp (σ := τ.tick.set x d) ea f there (turn d _ _ inv) (show _ ≤ τ.turns - 1 by omega)) ?_⟩
      refine wlp_mono (p := p) (fun υ b c hc => ?_) (wlp_but B p _)
      have no := (List.mem_filter.1 (List.mem_filter.1 hc).1).2
      simp only [Bool.not_eq_true', List.contains_eq_mem, decide_eq_false_iff_not] at no
      rw [b.var c.1 no]; exact there c hc

/-- **So many turns are enough**: if no check fails, the program ends with an answer. -/
theorem turns_enough [B.Good] {p : Cmd} {n : Size} {Q : State → Prop} {σ : State} {left : Nat} (turning : p.turning = some n) (fits : p.fits B)
    (h : does B true p Q σ.still) (l : left + n.val B ≤ σ.turns) : wlp B true p (fun τ => Q τ.still ∧ left ≤ τ.turns) σ :=
  turns_known turning fits (fun _ h => nomatch h) h l

private theorem Val.turned {v : Val} {σ : State} {t : Nat} : v.val B { σ with turns := t } = v.val B σ := by
  rw [← Val.still (σ := { σ with turns := t }), ← Val.still (σ := σ)]; rfl

/-- **The turns can be forgotten.**  If `wlp` holds with some number of turns, no check fails, whatever the number is that the loops may take. -/
theorem wlp_does {p : Cmd} : ∀ {Q : State → Prop} {σ : State} {t : Nat}, wlp B sure p Q { σ with turns := t } →
    does B sure p (fun τ => ∃ t, Q { τ with turns := t }) σ := by
  induction p with
  | skip => exact fun {_ _ t} h => ⟨t, h⟩
  | set x v => intro Q σ t h; unfold wlp at h; rw [Val.turned] at h; exact ⟨t, h⟩
  | word a i v => intro Q σ t h; unfold wlp at h; rw [Val.turned (v := i), Val.turned (v := v)] at h; exact ⟨t, h⟩
  | bit y z a i v => intro Q σ t h; unfold wlp at h; rw [Val.turned (v := i), Val.turned (v := v)] at h; exact ⟨t, h⟩
  | seq p q hp hq => exact fun h => does_mono (p := p) (fun _ ⟨_, h⟩ => hq h) (hp h)
  | ite c p q hp hq => intro Q σ t h; unfold wlp at h; rw [Val.turned] at h; exact ⟨fun n => hp (h.1 n), fun z => hq (h.2 z)⟩
  | loop c p hp =>
    intro Q σ t ⟨I, first, turn⟩
    refine ⟨fun τ => ∃ t, I { τ with turns := t }, ⟨t, first⟩, fun τ ⟨t, i⟩ => ?_⟩
    have := turn _ i
    rw [Val.turned] at this
    exact ⟨fun n => hp (t := t - 1) (this.1 n).2, fun z => ⟨t, this.2 z⟩⟩
  | each y z x near i p hp =>
    intro Q σ t ⟨I, first, turn, last⟩
    rw [Val.turned] at first
    exact ⟨fun l τ => ∃ t, I l { τ with turns := t }, ⟨t, first⟩, fun d l τ ⟨t, i⟩ => hp (t := t - 1) (turn d l _ i).2, fun τ ⟨t, i⟩ => ⟨t, last _ i⟩⟩
  | check c => intro Q σ t h; unfold wlp at h; rw [Val.turned] at h; exact ⟨h.1, fun n => ⟨t, h.2 n⟩⟩
  | known c => intro Q σ t h; unfold wlp at h; rw [Val.turned] at h; exact fun n => ⟨t, h n⟩
  | ghost p hp => exact fun h => hp h

/-- **More turns do no harm.**  If `wlp` holds with `t` turns, it holds with every larger number. -/
theorem wlp_more {p : Cmd} : ∀ {Q : State → Prop} {σ : State} {t : Nat}, wlp B sure p Q { σ with turns := t } → t ≤ σ.turns →
    wlp B sure p (fun τ => ∃ t ≤ τ.turns, Q { τ with turns := t }) σ := by
  induction p with
  | skip => exact fun {_ _ t} h l => ⟨t, l, h⟩
  | set x v => intro Q σ t h l; unfold wlp at h; rw [Val.turned] at h; exact ⟨t, l, h⟩
  | word a i v => intro Q σ t h l; unfold wlp at h; rw [Val.turned (v := i), Val.turned (v := v)] at h; exact ⟨t, l, h⟩
  | bit y z a i v => intro Q σ t h l; unfold wlp at h; rw [Val.turned (v := i), Val.turned (v := v)] at h; exact ⟨t, l, h⟩
  | seq p q hp hq => exact fun h l => wlp_mono (p := p) (fun _ ⟨_, l, h⟩ => hq h l) (hp h l)
  | ite c p q hp hq => intro Q σ t h l; unfold wlp at h; rw [Val.turned] at h; exact ⟨fun n => hp (h.1 n) l, fun z => hq (h.2 z) l⟩
  | loop c p hp =>
    intro Q σ t ⟨I, first, turn⟩ l
    refine ⟨fun τ => ∃ t ≤ τ.turns, I { τ with turns := t }, ⟨t, l, first⟩, fun τ ⟨t, l, i⟩ => ?_⟩
    have := turn _ i
    rw [Val.turned] at this
    exact ⟨fun n => ⟨fun s => Nat.lt_of_lt_of_le ((this.1 n).1 s) l, hp (σ := τ.tick) (t := t - 1) (this.1 n).2 (Nat.sub_le_sub_right l 1)⟩, fun z => ⟨t, l, this.2 z⟩⟩
  | each y z x near i p hp =>
    intro Q σ t ⟨I, first, turn, last⟩ l
    rw [Val.turned] at first
    exact ⟨fun r τ => ∃ t ≤ τ.turns, I r { τ with turns := t }, ⟨t, l, first⟩, fun d r τ ⟨t, l, i⟩ => ⟨fun s => Nat.lt_of_lt_of_le ((turn d r _ i).1 s) l,
      hp (σ := τ.tick.set x d) (t := t - 1) (turn d r _ i).2 (Nat.sub_le_sub_right l 1)⟩, fun τ ⟨t, l, i⟩ => ⟨t, l, last _ i⟩⟩
  | check c => intro Q σ t h l; unfold wlp at h; rw [Val.turned] at h; exact ⟨h.1, fun n => ⟨t, l, h.2 n⟩⟩
  | known c => intro Q σ t h l; unfold wlp at h; rw [Val.turned] at h; exact fun n => ⟨t, l, h n⟩
  | ghost p hp => exact fun h l => hp h l

/-! ## Derivations -/

theorem does_about {p : Cmd} : ∀ {l : Option (List Name)} {Q : State → Prop}, About l Q → About (p.reads l) (does B sure p Q) := by
  induction p with
  | skip => exact fun h => h
  | set x v => exact fun h => wlp_about (p := .set x v) (B := B) (sure := sure) h
  | word a i v => exact fun h => wlp_about (p := .word a i v) (B := B) (sure := sure) h
  | bit y z a i v => exact fun h => wlp_about (p := .bit y z a i v) (B := B) (sure := sure) h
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
  | check c => exact fun h => wlp_about (p := .check c) (B := B) (sure := sure) h
  | known c => exact fun h => wlp_about (p := .known c) (B := B) (sure := sure) h
  | ghost p hp => exact fun h => hp h

/-- There is no check in the program, so that it always goes on. -/
def Cmd.certain : Cmd → Bool
  | .check _ => false
  | .seq p q | .ite _ p q => p.certain && q.certain
  | .loop _ p | .each _ _ _ _ _ p | .ghost p => p.certain
  | _ => true

theorem But.weak {l m : List Name} {σ τ : State} (h : But l σ τ) (s : ∀ n ∈ l, n ∈ m) : But m σ τ := h.trans .rfl s fun _ i => i

/-- **A program changes only the names that it writes.** -/
theorem does_but (B : Board) {sure : Bool} (p : Cmd) (sound : sure = true → p.certain = true) : ∀ σ, does B sure p (But p.writes σ) σ := by
  have one {σ : State} {x v : Nat} : But [.var x] σ (σ.set x v) := wlp_but B (.set x (.num v)) σ
  induction p with
  | skip => exact fun σ => .rfl
  | check => exact fun σ => ⟨fun h => (nomatch sound h), fun _ => .rfl⟩
  | known => exact fun σ _ => .rfl
  | set x v => exact fun σ => wlp_but B (.set x v) σ
  | word a i v => exact fun σ => wlp_but B (.word a i v) σ
  | bit y z a i v => exact fun σ => wlp_but B (.bit y z a i v) σ
  | seq p q hp hq =>
    exact fun σ => does_mono (p := p) (fun τ h => does_mono (p := q) (fun υ h' =>
      h.trans h' (fun _ => List.mem_append_left _) fun _ => List.mem_append_right _) (hq (fun h => (Bool.and_eq_true_iff.1 (sound h)).2) τ))
      (hp (fun h => (Bool.and_eq_true_iff.1 (sound h)).1) σ)
  | ite c p q hp hq =>
    exact fun σ => ⟨fun _ => does_mono (p := p) (fun τ h => h.weak fun _ => List.mem_append_left _) (hp (fun h => (Bool.and_eq_true_iff.1 (sound h)).1) σ),
      fun _ => does_mono (p := q) (fun τ h => h.weak fun _ => List.mem_append_right _) (hq (fun h => (Bool.and_eq_true_iff.1 (sound h)).2) σ)⟩
  | loop c p hp =>
    exact fun σ => ⟨But (.turns :: p.writes) σ, .rfl, fun τ h => ⟨fun _ => does_mono (p := p) (fun υ h' =>
      h.trans h' (fun _ i => i) fun _ i => .tail _ i) (hp sound τ), fun _ => h⟩⟩
  | each y z x near i p hp =>
    exact fun σ => ⟨fun _ => But (.var x :: .turns :: p.writes) σ, .rfl, fun d l τ h => does_mono (p := p) (fun υ h' =>
      h.trans (one.trans h' (m := .var x :: .turns :: p.writes) (fun _ i => List.mem_singleton.1 i ▸ .head _) fun _ i => .tail _ (.tail _ i))
        (fun _ i => i) fun _ i => i) (hp sound _), fun τ h => h⟩
  | ghost p hp => exact hp sound

namespace Proof
variable (B : Board) (sure : Bool) (σ₀ : State)

/-- What has to hold before the program, so that `Q` holds after it. -/
def before : Proof → (State → Prop) → State → Prop
  | .step p, Q => Named.does B sure p Q
  | .keep _, Q => Q
  | .seq p q, Q => p.before (q.before Q)
  | .ite c p q, Q => fun σ => (c.val B σ ≠ 0 → p.before Q σ) ∧ (c.val B σ = 0 → q.before Q σ)
  | .loop _ I _, _ => I.holds B σ₀
  | .each _ _ _ near i I _, _ => fun σ => I.holds B σ₀ { σ with rest := B.list near (i.val B σ) }

/-- What is to be proved: each invariant is true again after a turn, and it is enough at the end. -/
def duties : Proof → (State → Prop) → Prop
  | .step _, _ | .keep _, _ => True
  | .seq p q, Q => p.duties (q.before B sure σ₀ Q) ∧ q.duties Q
  | .ite _ p q, Q => p.duties Q ∧ q.duties Q
  | .loop c I p, Q =>
      (∀ σ, I.holds B σ₀ σ → c.val B σ ≠ 0 → p.before B sure σ₀ (I.holds B σ₀) σ) ∧
      p.duties (I.holds B σ₀) ∧ ∀ σ, I.holds B σ₀ σ → c.val B σ = 0 → Q σ
  | .each _ _ x _ _ I p, Q =>
      (∀ d l (σ : State), I.holds B σ₀ { σ with rest := d :: l } →
        p.before B sure σ₀ (fun τ => I.holds B σ₀ { τ with rest := l }) (σ.set x d)) ∧
      (∀ l : List Nat, p.duties fun τ => I.holds B σ₀ { τ with rest := l }) ∧ ∀ σ : State, I.holds B σ₀ { σ with rest := [] } → Q σ

/-- The parts with `keep` have no checks. -/
def certain : Proof → Bool
  | .step _ => true
  | .keep p => p.certain
  | .seq p q | .ite _ p q => p.certain && q.certain
  | .loop _ _ p | .each _ _ _ _ _ _ p => p.certain

variable {B sure σ₀}

theorem before_about {P : Proof} : ∀ {l : Option (List Name)} {Q : State → Prop}, About l Q → About (P.reads l) (P.before B sure σ₀ Q) := by
  induction P with
  | step p => exact fun h => does_about h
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
    exact fun {_ Q} h => Proof.about (P := .each y z x near i I p) (B := B) (sure := sure) (σ₀ := σ₀) (Q := Q) h

/-- **What the invariants promise is true.** -/
theorem does {P : Proof} : ∀ {l : Option (List Name)} {Q : State → Prop}, About l Q → P.framed l = true → (sure = true → P.certain = true) →
    P.duties B sure σ₀ Q → ∀ {σ}, P.before B sure σ₀ Q σ → Named.does B sure P.cmd Q σ := by
  induction P with
  | step p => exact fun {_ _} _ _ _ _ {_} h => h
  | keep p =>
    intro l Q r f k _ σ h
    unfold framed at f
    split at f
    · refine does_mono (fun τ b => r _ rfl (.but b fun n m w => ?_) h) (does_but B p k σ)
      have := List.all_eq_true.1 f n w
      simp [m] at this
    · cases f
  | seq p q hp hq =>
    intro l Q r f k n σ h
    have f := Bool.and_eq_true_iff.1 f
    exact does_mono (p := p.cmd) (fun _ => hq r f.2 (fun e => (Bool.and_eq_true_iff.1 (k e)).2) n.2)
      (hp (before_about r) f.1 (fun e => (Bool.and_eq_true_iff.1 (k e)).1) n.1 h)
  | ite c p q hp hq =>
    intro l Q r f k n σ h
    have f := Bool.and_eq_true_iff.1 f
    exact ⟨fun e => hp r f.1 (fun e => (Bool.and_eq_true_iff.1 (k e)).1) n.1 (h.1 e),
      fun e => hq r f.2 (fun e => (Bool.and_eq_true_iff.1 (k e)).2) n.2 (h.2 e)⟩
  | loop c I p hp =>
    intro l Q r f k n σ h
    exact ⟨I.holds B σ₀, h, fun τ i => ⟨fun e =>
      hp (fun _ e _ _ s => by cases e; exact (Formula.kept s).2) f k n.2.1 (n.1 τ i e), n.2.2 τ i⟩⟩
  | each y z x near i I p hp =>
    intro l Q r f k n σ h
    exact ⟨fun l τ => I.holds B σ₀ { τ with rest := l }, h, fun d l τ i =>
      hp (fun _ e σ τ s => by
        cases e
        exact (Formula.kept (σ := { σ with rest := l }) (τ := { τ with rest := l }) ⟨s.var, s.word, s.bit, rfl, s.turns⟩).2)
        f k (n.2.1 l) (n.1 d l τ i), n.2.2⟩

end Proof
end DecoderProof.IR.Named
