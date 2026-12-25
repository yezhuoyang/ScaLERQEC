import ScalerCore.MiniC

/-!
# Reasoning about MiniC programs

* `p.Runs ty s Q`: from state `s` the program `p` runs to its end without undefined behaviour, and the
  final state satisfies `Q`. The rules `runs_…` compute this statement by statement; `runs_loop` is the
  rule for loops.
* `Frame xs as s t`: `t` differs from `s` at most in the scalars `xs` and the arrays `as`. Every program
  changes only what it assigns to (`exec_frame`). The rules hand out these facts, so that invariants
  need to mention only what does change.
* `s.Valid ty`: what the C type system and the address space guarantee for every state. Programs preserve
  it (`exec_valid`).
-/

set_option linter.unusedSectionVars false

namespace ScalerCore.MiniC

variable {V A : Type} [DecidableEq V] [DecidableEq A] {ty : A → Ty}

@[simp] theorem State.set_var (s : State V A) (x : V) (v : UInt64) (y : V) :
    (s.set x v).var y = if y = x then v else s.var y := rfl
@[simp] theorem State.set_arr (s : State V A) (x : V) (v : UInt64) : (s.set x v).arr = s.arr := rfl
@[simp] theorem State.setArr_var (s : State V A) (a : A) (b : Array UInt64) : (s.setArr a b).var = s.var := rfl
@[simp] theorem State.setArr_arr (s : State V A) (a : A) (b : Array UInt64) (c : A) :
    (s.setArr a b).arr c = if c = a then b else s.arr c := rfl

/-! ### What a program can change -/

/-- The scalars that a program assigns to. -/
def Stmt.scalars : Stmt V A → List V
  | .asgn x _ | .load x _ _ => [x]
  | .seq p q => p.scalars ++ q.scalars
  | .loop i _ b => i :: b.scalars
  | .skip | .store .. => []

/-- The arrays that a program stores to. -/
def Stmt.arrays : Stmt V A → List A
  | .store a _ _ => [a]
  | .seq p q => p.arrays ++ q.arrays
  | .loop _ _ b => b.arrays
  | .skip | .asgn .. | .load .. => []

/-- `t` differs from `s` at most in the scalars `xs` and the arrays `as`, whose sizes are the same. -/
structure Frame (xs : List V) (as : List A) (s t : State V A) : Prop where
  var : ∀ x, x ∉ xs → t.var x = s.var x
  arr : ∀ a, a ∉ as → t.arr a = s.arr a
  size : ∀ a, (t.arr a).size = (s.arr a).size

theorem Frame.refl {xs : List V} {as : List A} (s : State V A) : Frame xs as s s :=
  ⟨fun _ _ => rfl, fun _ _ => rfl, fun _ => rfl⟩

theorem Frame.mono {xs ys : List V} {as bs : List A} {s t : State V A} (h : Frame xs as s t) (hx : xs ⊆ ys)
    (ha : as ⊆ bs) : Frame ys bs s t :=
  ⟨fun x hy => h.var x fun m => hy (hx m), fun a hb => h.arr a fun m => hb (ha m), h.size⟩

theorem Frame.trans {xs : List V} {as : List A} {s t u : State V A} (h : Frame xs as s t) (h' : Frame xs as t u) :
    Frame xs as s u :=
  ⟨fun x hx => (h'.var x hx).trans (h.var x hx), fun a ha => (h'.arr a ha).trans (h.arr a ha),
    fun a => (h'.size a).trans (h.size a)⟩

theorem Frame.set (s : State V A) (x : V) (v : UInt64) : Frame [x] [] s (s.set x v) :=
  ⟨fun y h => by simp_all, fun _ _ => rfl, fun _ => rfl⟩

theorem Frame.setArr (s : State V A) (a : A) (b : Array UInt64) (h : b.size = (s.arr a).size) :
    Frame [] [a] s (s.setArr a b) :=
  ⟨fun _ _ => rfl, fun c h => by simp_all, fun c => by by_cases hc : c = a <;> simp [hc, h]⟩

/-- **A program changes only what it assigns to.** -/
theorem exec_frame (p : Stmt V A) {s t : State V A} (h : p.exec ty s = some t) :
    Frame p.scalars p.arrays s t := by
  induction p generalizing s t with
  | skip => cases h; exact .refl s
  | asgn x e =>
    simp only [Stmt.exec, Option.map_eq_some_iff] at h
    obtain ⟨v, _, rfl⟩ := h; exact .set s x v
  | load x a i =>
    simp only [Stmt.exec, Option.bind_eq_some_iff] at h
    obtain ⟨k, _, h⟩ := h
    split at h <;> cases h; exact .set s x _
  | store a i e =>
    simp only [Stmt.exec, Option.bind_eq_some_iff] at h
    obtain ⟨k, _, v, _, h⟩ := h
    split at h <;> cases h; exact .setArr s a _ (by simp)
  | seq p q hp hq =>
    simp only [Stmt.exec, Option.bind_eq_some_iff] at h
    obtain ⟨u, h₁, h₂⟩ := h
    exact ((hp h₁).mono (by simp [Stmt.scalars]) (by simp [Stmt.arrays])).trans
      ((hq h₂).mono (by simp [Stmt.scalars]) (by simp [Stmt.arrays]))
  | loop i n b hb =>
    simp only [Stmt.exec, Option.bind_eq_some_iff] at h
    obtain ⟨m, _, h⟩ := h
    generalize m.toNat = m at h
    induction m generalizing t with
    | zero => cases h; exact .refl s
    | succ m ih =>
      simp only [iterate, Option.bind_eq_some_iff] at h
      obtain ⟨u, h₁, h₂⟩ := h
      exact (ih h₁).trans <| ((Frame.set u i _).mono (by simp [Stmt.scalars]) (by simp)).trans
        ((hb h₂).mono (by simp [Stmt.scalars]) (by simp [Stmt.arrays]))

/-! ### States that a C program can be in -/

/-- True for every state of a C program: an array fits into the address space, and an array of
`uint32_t` holds 32-bit values. -/
structure State.Valid (ty : A → Ty) (s : State V A) : Prop where
  size : ∀ a, (s.arr a).size < 2 ^ 64
  narrow : ∀ a, ty a = .u32 → ∀ v ∈ s.arr a, v.toNat < 2 ^ 32

theorem State.Valid.set {s : State V A} (h : s.Valid ty) (x : V) (v : UInt64) : (s.set x v).Valid ty :=
  ⟨h.size, h.narrow⟩

/-- Changes to 64-bit arrays alone cannot make a state invalid. -/
theorem Frame.valid {xs : List V} {as : List A} {s t : State V A} (F : Frame xs as s t) (h : s.Valid ty)
    (wide : ∀ a ∈ as, ty a ≠ .u32) : t.Valid ty :=
  ⟨fun a => F.size a ▸ h.size a, fun a ha => F.arr a (fun m => wide a m ha) ▸ h.narrow a ha⟩

theorem State.Valid.store {s : State V A} (h : s.Valid ty) (a : A) (k : Nat) (hk : k < (s.arr a).size)
    (v : UInt64) : (s.setArr a ((s.arr a).set k ((ty a).trunc v))).Valid ty := by
  constructor
  · intro c
    by_cases hc : c = a <;> simp [hc, h.size]
  · intro c hu w hw
    by_cases hc : c = a
    · subst hc
      simp only [State.setArr_arr, if_true] at hw
      rcases Array.mem_or_eq_of_mem_set hw with hw | rfl
      · exact h.narrow c hu w hw
      · rw [hu, Ty.trunc, UInt64.toNat_and]
        exact Nat.lt_of_le_of_lt Nat.and_le_right (by decide)
    · simp only [State.setArr_arr, if_neg hc] at hw
      exact h.narrow c hu w hw

/-- **Programs preserve validity**, so it can be assumed for every state in which a kernel is called. -/
theorem exec_valid (p : Stmt V A) {s t : State V A} (hs : s.Valid ty) (h : p.exec ty s = some t) : t.Valid ty := by
  induction p generalizing s t with
  | skip => cases h; exact hs
  | asgn x e =>
    simp only [Stmt.exec, Option.map_eq_some_iff] at h
    obtain ⟨v, _, rfl⟩ := h; exact hs.set x v
  | load x a i =>
    simp only [Stmt.exec, Option.bind_eq_some_iff] at h
    obtain ⟨k, _, h⟩ := h
    split at h <;> cases h; exact hs.set x _
  | store a i e =>
    simp only [Stmt.exec, Option.bind_eq_some_iff] at h
    obtain ⟨k, _, v, _, h⟩ := h
    split at h <;> cases h; exact hs.store a _ ‹_› v
  | seq p q hp hq =>
    simp only [Stmt.exec, Option.bind_eq_some_iff] at h
    obtain ⟨u, h₁, h₂⟩ := h; exact hq (hp hs h₁) h₂
  | loop i n b hb =>
    simp only [Stmt.exec, Option.bind_eq_some_iff] at h
    obtain ⟨m, _, h⟩ := h
    generalize m.toNat = m at h
    induction m generalizing t with
    | zero => cases h; exact hs
    | succ m ih =>
      simp only [iterate, Option.bind_eq_some_iff] at h
      obtain ⟨u, h₁, h₂⟩ := h; exact hb ((ih h₁).set i _) h₂

/-! ### Total correctness: single statements -/

/-- From `s`, `p` runs without undefined behaviour and ends in a state that satisfies `Q`. -/
def Stmt.Runs (ty : A → Ty) (p : Stmt V A) (s : State V A) (Q : State V A → Prop) : Prop :=
  ∃ t, p.exec ty s = some t ∧ Q t

variable {s : State V A} {Q : State V A → Prop}

theorem runs_skip : Stmt.skip.Runs ty s Q ↔ Q s := by simp [Stmt.Runs, Stmt.exec]

theorem runs_seq {p q : Stmt V A} : (p.seq q).Runs ty s Q ↔ p.Runs ty s fun t => q.Runs ty t Q := by
  simp only [Stmt.Runs, Stmt.exec, Option.bind_eq_some_iff]
  exact ⟨fun ⟨u, ⟨t, h, h'⟩, hq⟩ => ⟨t, h, u, h', hq⟩, fun ⟨t, h, u, h', hq⟩ => ⟨u, ⟨t, h, h'⟩, hq⟩⟩

theorem runs_block {p q : Stmt V A} {ps : List (Stmt V A)} :
    (block (p :: q :: ps)).Runs ty s Q ↔ p.Runs ty s fun t => (block (q :: ps)).Runs ty t Q := runs_seq

theorem runs_block_one {p : Stmt V A} : (block [p]).Runs ty s Q ↔ p.Runs ty s Q := Iff.rfl

theorem runs_asgn {x : V} {e : Exp V} : (Stmt.asgn x e).Runs ty s Q ↔ ∃ v, e.eval s.var = some v ∧ Q (s.set x v) := by
  simp only [Stmt.Runs, Stmt.exec, Option.map_eq_some_iff]
  exact ⟨fun ⟨t, ⟨v, h, h'⟩, hq⟩ => ⟨v, h, h' ▸ hq⟩, fun ⟨v, h, hq⟩ => ⟨_, ⟨v, h, rfl⟩, hq⟩⟩

/-- A load must be in bounds. The value is written with `getD`, as in `Model.lean`. -/
theorem runs_load {x : V} {a : A} {i : Exp V} : (Stmt.load x a i).Runs ty s Q ↔
    ∃ k, i.eval s.var = some k ∧ k.toNat < (s.arr a).size ∧ Q (s.set x ((s.arr a).getD k.toNat 0)) := by
  simp only [Stmt.Runs, Stmt.exec, Option.bind_eq_some_iff, Array.getD]
  constructor
  · rintro ⟨t, ⟨k, h, h'⟩, hq⟩
    split at h' <;> cases h'; exact ⟨k, h, ‹_›, by rwa [dif_pos ‹_›]⟩
  · rintro ⟨k, h, hk, hq⟩
    exact ⟨_, ⟨k, h, dif_pos hk⟩, by rwa [dif_pos hk] at hq⟩

/-- A store must be in bounds, and truncates to the element type. -/
theorem runs_store {a : A} {i e : Exp V} : (Stmt.store a i e).Runs ty s Q ↔
    ∃ k, i.eval s.var = some k ∧ ∃ v, e.eval s.var = some v ∧ k.toNat < (s.arr a).size ∧
      Q (s.setArr a ((s.arr a).setIfInBounds k.toNat ((ty a).trunc v))) := by
  simp only [Stmt.Runs, Stmt.exec, Option.bind_eq_some_iff, Array.setIfInBounds]
  constructor
  · rintro ⟨t, ⟨k, h, v, h', h''⟩, hq⟩
    split at h'' <;> cases h''; exact ⟨k, h, v, h', ‹_›, by rwa [dif_pos ‹_›]⟩
  · rintro ⟨k, h, v, h', hk, hq⟩
    exact ⟨_, ⟨k, h, v, h', dif_pos hk⟩, by rwa [dif_pos hk] at hq⟩

/-! ### Total correctness: putting statements together

While a program `p` runs from `s`, its state `t` satisfies `p.During s t`: whatever `p` never assigns to,
such as its parameters, still has the value it had in `s`. The rules below pass this fact along. -/

abbrev Stmt.During (p : Stmt V A) (s t : State V A) : Prop := Frame p.scalars p.arrays s t

/-- `q` assigns only to what `p` assigns to; true for every part `q` of `p`. -/
def Stmt.Part (q p : Stmt V A) : Prop := q.scalars ⊆ p.scalars ∧ q.arrays ⊆ p.arrays

instance (q p : Stmt V A) : Decidable (q.Part p) := inferInstanceAs (Decidable (_ ∧ _))

theorem Stmt.Part.trans {p q r : Stmt V A} (h : p.Part q) (h' : q.Part r) : p.Part r :=
  ⟨fun _ hx => h'.1 (h.1 hx), fun _ hx => h'.2 (h.2 hx)⟩

theorem Stmt.During.part {p q : Stmt V A} {s t u : State V A} (h : p.During s t) (h' : q.During t u) (sub : q.Part p) :
    p.During s u := h.trans (h'.mono sub.1 sub.2)

theorem Stmt.During.set {p : Stmt V A} {s t : State V A} (h : p.During s t) {x : V} (hx : x ∈ p.scalars) (v : UInt64) :
    p.During s (t.set x v) := h.trans ((Frame.set t x v).mono (by simpa) (by simp))

/-- Continue after `q`, a part of `p`, knowing what `q` did (`Q`) and what it left alone. -/
theorem Stmt.Runs.next {p q : Stmt V A} {s₀ : State V A} {Q' : State V A → Prop} (h : q.Runs ty s Q) (during : p.During s₀ s)
    (next : ∀ t, p.During s₀ t → q.During s t → Q t → Q' t) (sub : q.Part p := by decide) : q.Runs ty s Q' :=
  let ⟨t, ht, hq⟩ := h; ⟨t, ht, next t (during.part (exec_frame q ht) sub) (exec_frame q ht) hq⟩

/-- An assignment in the form that `Runs.next` takes: `x` gets the value `v` of `e`. -/
theorem runs_assign {x : V} {e : Exp V} {v : UInt64} (h : e.eval s.var = some v) :
    (Stmt.asgn x e).Runs ty s fun t => t.var x = v := runs_asgn.2 ⟨v, h, by simp⟩

/-- **The loop rule.** `I k t` says what holds in the state `t` before iteration `k`; it must not mention
the loop variable. -/
theorem runs_loop {p : Stmt V A} {s₀ : State V A} {i : V} {n : Exp V} {b : Stmt V A} {m : UInt64}
    (I : Nat → State V A → Prop) (during : p.During s₀ s) (bound : n.eval s.var = some m) (start : I 0 s)
    (step : ∀ k t, k < m.toNat → p.During s₀ t → (Stmt.loop i n b).During s t → t.var i = UInt64.ofNat k → I k t →
      b.Runs ty t (I (k + 1)))
    (done : ∀ t, p.During s₀ t → (Stmt.loop i n b).During s t → I m.toNat t → Q t)
    (sub : (Stmt.loop i n b).Part p := by decide)
    (stable : ∀ k t v, I k t → I k (t.set i v) := by exact fun _ _ _ h => h) :
    (Stmt.loop i n b).Runs ty s Q := by
  have h : ∀ k, k ≤ m.toNat → ∃ t, iterate (b.exec ty) i k s = some t ∧ (Stmt.loop i n b).During s t ∧ I k t := by
    intro k
    induction k with
    | zero => exact fun _ => ⟨s, rfl, .refl s, start⟩
    | succ k ih =>
      intro hk
      obtain ⟨t, ht, hf, hI⟩ := ih (by omega)
      have hf' : (Stmt.loop i n b).During s (t.set i (UInt64.ofNat k)) := hf.set (by simp [Stmt.scalars]) _
      obtain ⟨u, hu, hI'⟩ := step k _ (by omega) (during.part hf' sub) hf' (by simp) (stable k t _ hI)
      exact ⟨u, by simp [iterate, ht, hu], hf'.part (exec_frame b hu) ⟨by simp [Stmt.scalars], by simp [Stmt.arrays]⟩, hI'⟩
  obtain ⟨t, ht, hf, hI⟩ := h _ (Nat.le_refl _)
  exact ⟨t, by simp [Stmt.exec, bound, ht], done t (during.part hf sub) hf hI⟩

end ScalerCore.MiniC
