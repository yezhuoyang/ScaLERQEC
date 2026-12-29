import LogicalQ.LightestSure
/-!
# A decoder with other weights

Two people who decode the same graph seldom have the same weights: one takes logarithms, another one whole numbers, and a program may round once more.  So here the decoder answers
with a lightest set of edges for *some* weights `w'` that are between two tables `lo` and `hi`, up to one factor `a > 0`:

    a · lo(i)  ≤  w'(i)  ≤  a · hi(i)      for every edge i.

If such a decoder misses, then the errors contain a chain from side to side in which the other edges weigh at most as much as the errors, if the errors weigh `hi` and the others `lo`.

**One table is enough for the count.**  A chain from side to side has exactly two edges at the sides.  So let an edge at a side weigh the middle of its two numbers, `σ = (lo + hi) / 2`.
As one of the other edges it weighs `(hi - lo) / 2` too much, and as an error it leaves over `(hi - lo) / 2` too much: in both cases the same.  So the chain has
`hi - lo` too much on its account in every case, and a count with `σ` and with this slack leaves out nothing and adds nothing (`bad_listed_between`).
-/
namespace LerProof
open DecoderProof
open Net (edges places)

namespace Net
variable {N : Net} {lo hi w : Nat → Nat}

/-- **The weights `w'` are between `lo` and `hi`**, up to one factor. -/
def Between (N : Net) (lo hi w : Nat → Nat) : Prop := ∃ a, 0 < a ∧ ∀ i < N.m, a * lo i ≤ w i ∧ w i ≤ a * hi i

/-- The same edges with other weights -/
abbrev weighing (N : Net) (w : Nat → Nat) : Net := { N with w := w }

theorem Between.ok (h : N.Between lo hi w) (pos : ∀ i < N.m, 0 < lo i) (hN : N.Ok) : (N.weighing w).Ok where
  u_le := hN.u_le
  v_le := hN.v_le
  loopless := hN.loopless
  pos i hi := by
    obtain ⟨a, ha, h⟩ := h
    exact Nat.lt_of_lt_of_le (Nat.mul_pos ha (pos i hi)) (h i hi).1

theorem walk_same {a b : Nat} {T : List Dart} (h : (N.weighing w).Walk a T b) : N.Walk a T b := by
  induction T generalizing a with
  | nil => exact h
  | cons t T ih => exact ⟨h.1, h.2.1, ih h.2.2⟩

/-- **At most two edges of a chain are at a side**: one at its beginning and one at its end. -/
theorem two_sides {side : Nat → Bool} (at_side : ∀ i < N.m, side i = true → N.u i = N.near ∨ N.v i = N.near ∨ N.u i = N.far ∨ N.v i = N.far) {a : Nat} {T : List Dart}
    (walk : N.Walk a T N.far) : (edges T).countP side ≤ (if a = N.near then 1 else 0) + if a = N.far then 0 else 1 := by
  induction T generalizing a with
  | nil => exact Nat.zero_le _
  | cons t T ih =>
    obtain ⟨use, rfl, walk⟩ := walk
    have h := ih walk
    obtain ⟨lt, ends, not_far, not_near⟩ := use
    rw [if_neg not_near] at h
    rw [show edges (t :: T) = t.i :: edges T from rfl, List.countP_cons, if_neg not_far]
    by_cases c : side t.i = true
    · have := at_side t.i lt c
      by_cases b : t.b = N.far
      · rw [if_pos b] at h; rw [if_pos c]; split <;> omega
      · rw [if_neg b] at h; rw [if_pos c, if_pos (by grind)]; omega
    · rw [if_neg c]; split at h <;> split <;> omega

/-- What the two halves of a chain weigh, each edge by itself -/
theorem both_halves {lo hi sp : Nat → Nat} {side : Nat → Bool} {top x : Nat} {l : List Nat} (e : Choice)
    (gaps : ∀ i ∈ l, N.w i ≤ lo i + if side i then x else 0) (errors : ∀ i ∈ l, sp i + hi i ≤ top + if side i then x else 0) :
    N.len (l.filter fun i => !e i) + nsum (l.filter e) sp + nsum (l.filter e) hi ≤ nsum (l.filter fun i => !e i) lo + (l.filter e).length * top + l.countP side * x := by
  induction l with
  | nil => simp [Net.len]
  | cons i l ih =>
    have ih := ih (fun j hj => gaps j (.tail _ hj)) fun j hj => errors j (.tail _ hj)
    have g := gaps i List.mem_cons_self
    have s := errors i List.mem_cons_self
    rw [List.countP_cons, Nat.add_mul]
    have side_eq : (if side i = true then 1 else 0) * x = if side i then x else 0 := by split <;> simp
    rw [side_eq]
    cases c : e i with
    | false =>
      rw [List.filter_cons_of_pos (by rw [c]; rfl), List.filter_cons_of_neg (by rw [c]; exact Bool.false_ne_true)]
      simp only [Net.len, nsum_cons]; omega
    | true =>
      rw [List.filter_cons_of_neg (by rw [c]; exact Bool.false_ne_true), List.filter_cons_of_pos c]
      simp only [nsum_cons, List.length_cons, Nat.add_mul, Nat.one_mul]; omega

theorem len_between {a : Nat} (h : ∀ i < N.m, a * lo i ≤ w i ∧ w i ≤ a * hi i) {l : List Nat} (hl : ∀ i ∈ l, i < N.m) :
    a * nsum l lo ≤ (N.weighing w).len l ∧ (N.weighing w).len l ≤ a * nsum l hi := by
  induction l with
  | nil => exact ⟨Nat.le_refl _, Nat.zero_le _⟩
  | cons i l ih =>
    obtain ⟨hi, hl⟩ := List.forall_mem_cons.1 hl
    obtain ⟨h₁, h₂⟩ := h i hi
    obtain ⟨h₃, h₄⟩ := ih hl
    simp only [len, nsum_cons, Nat.mul_add] at h₁ h₂ h₃ h₄ ⊢
    omega
end Net

namespace Ways
variable {N : Net} {α : Type} (S : Ways N α) {lo hi w sp : Nat → Nat} {side : Nat → Bool} {top x : Nat}

/-- **If a set that is lightest for such weights differs from the errors at the near side**, the errors contain one of the lists, and its gaps and what the errors leave over are
together at most `top` for each error and the slack of both sides. -/
theorem bad_listed_between (hN : N.Ok) (between : N.Between lo hi w) (pos : ∀ i < N.m, 0 < lo i)
    (at_side : ∀ i < N.m, side i = true → N.u i = N.near ∨ N.v i = N.near ∨ N.u i = N.far ∨ N.v i = N.far)
    (gaps : ∀ i < N.m, N.w i ≤ lo i + if side i then x else 0) (errors : ∀ i < N.m, sp i + hi i ≤ top + if side i then x else 0)
    {e : Choice} (he : (N.weighing w).Bad 0 e) :
    ∃ l ∈ S.starts N.m, l.1 ≠ [] ∧ l.2 + nsum l.1 sp ≤ l.1.length * top + 2 * x ∧ l.1.Nodup ∧ ∀ i ∈ l.1, e i = true := by
  obtain ⟨T, hT, hn, hl, half⟩ := covers_weight (between.ok pos hN) he
  obtain ⟨a, ha, h⟩ := between
  have walk : N.Walk N.near T N.far := Net.walk_same hT
  have lt := walk.lt
  have less := Nat.le_trans ((Net.len_between h fun i hi => lt i (List.mem_filter.1 hi).1).1) (Nat.le_trans half (Net.len_between h fun i hi => lt i (List.mem_filter.1 hi).1).2)
  have half : nsum ((edges T).filter fun i => !e i) lo ≤ nsum ((edges T).filter e) hi := Nat.le_of_mul_le_mul_left less ha
  have both := Net.both_halves (N := N) (l := edges T) e (fun i hi => gaps i (lt i hi)) fun i hi => errors i (lt i hi)
  have two := Nat.mul_le_mul_right x (Nat.le_trans (Net.two_sides at_side walk) (show _ ≤ 2 by split <;> split <;> omega))
  have some_error : (edges T).filter e ≠ [] := fun none => by
    rw [none] at half
    cases T with
    | nil => exact Nat.succ_ne_self N.n walk
    | cons t T =>
      have c : e t.i = false := by
        cases c : e t.i with
        | false => rfl
        | true => rw [show edges (t :: T) = t.i :: edges T from rfl, List.filter_cons_of_pos c] at none; cases none
      have := pos t.i walk.1.1
      rw [show edges (t :: T) = t.i :: edges T from rfl, List.filter_cons_of_pos (by rw [c]; rfl)] at half
      simp only [nsum_cons, nsum_nil] at half; omega
  obtain ⟨l, hl', h₁, h₂⟩ := (S.walk_starts hN e walk hl).resolve_left some_error
  rw [← h₁] at half some_error both
  exact ⟨l, hl', some_error, by unfold rest at h₂; omega, h₁ ▸ hn.sublist List.filter_sublist, fun i hi => (List.mem_filter.1 (h₁ ▸ hi)).2⟩
end Ways
end LerProof
