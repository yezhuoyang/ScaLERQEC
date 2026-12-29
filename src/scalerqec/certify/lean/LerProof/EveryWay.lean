import LerProof.EveryDistance
/-!
# The ways from side to side, for a graph with weights

If a lightest set with the same ends as the errors differs from them at the near side, then a chain leads from side to side in
which the errors weigh at least as much as the other edges (`covers_weight`).  Such a chain is cut into errors and *gaps*, the
pieces between them whose edges belong to the lightest set.  A gap is known by its two ends only: `gap P Q` is a number that every
walk from `P` to `Q` weighs at least.  So each chain is one of the lists `Ways.starts`, with its errors one by one and a number that
its gaps weigh at least together (`Ways.walk_starts`), and only these lists have to be counted.
-/
namespace LerProof
open DecoderProof
open Net (edges)

/-- **The errors weigh at least half of a chain.**  If a lightest set with the same ends differs from the errors `e` at the near side,
then a chain leads from the near to the far side in which the errors weigh at least as much as the other edges. -/
theorem covers_weight {N : Net} (hN : N.Ok) {e : Choice} (he : N.Bad 0 e) :
    ∃ T, N.Walk N.near T N.far ∧ (edges T).Nodup ∧ T.length ≤ N.m ∧
      N.len ((edges T).filter fun i => !e i) ≤ N.len ((edges T).filter e) := by
  obtain ⟨x, light, same, other⟩ := he
  obtain ⟨T, hT, hn, _, hz, hl⟩ := Net.trail hN (fun i => e i ^^ x i)
    (fun a ha => by rw [Net.odd_xor, same a ha, Bool.xor_self])
    (by rw [Net.odd_xor]; revert other; cases N.odd x N.near <;> cases N.odd e N.near <;> simp)
  refine ⟨T, hT, hn, hl, ?_⟩
  have lt := hT.lt
  have one : ∀ i ∈ edges T, (!e i) = x i := fun i hi => by
    obtain ⟨t, ht, rfl⟩ := List.mem_map.1 hi
    have := hz t ht; revert this; cases e t.i <;> cases x t.i <;> simp
  have ends : ∀ a < N.n, N.bd ((edges T).filter fun i => !e i) a = N.bd ((edges T).filter e) a := fun a ha => by
    have h₁ := hT.bd hN ha
    rw [Net.bd_split N e, beq_false_of_ne (by simp [Net.near]; omega), beq_false_of_ne (by simp [Net.far]; omega)] at h₁
    revert h₁; cases N.bd ((edges T).filter e) a <;> cases N.bd ((edges T).filter fun i => !e i) a <;> simp
  exact Net.exchange light (hn.sublist List.filter_sublist)
    (fun i hi => by
      obtain ⟨h₁, h₂⟩ := List.mem_filter.1 hi
      exact ⟨lt i h₁, (one i h₁) ▸ h₂⟩)
    (fun i hi => lt i (List.mem_filter.1 hi).1) ends

/-- The edges of a graph, listed by the places where they lead, and what a gap weighs at least.  `steps P` has the edges at the place `P`
that do not lead to the near side, each with its other end (`none` is the far side); `first` has the edges at the near side.  A gap
leads to one of the places `board`, the first one to one of the places `row`. -/
structure Ways (N : Net) (α : Type) where
  spot : Nat → α
  board : List α
  row : List α
  steps : α → List (Nat × Option α)
  first : List (Nat × α)
  gap : α → α → Nat
  near : α → Nat
  far : α → Nat
  on_board : ∀ a < N.n, spot a ∈ board
  on_row : ∀ a < N.n, spot a ∈ row
  first_all : ∀ i c, N.joins i N.near c = true → c < N.n ∧ (i, spot c) ∈ first
  last_all : ∀ i, ∀ a < N.n, N.joins i a N.far = true → (i, none) ∈ steps (spot a)
  all : ∀ i, ∀ a < N.n, ∀ c < N.n, N.joins i a c = true → (i, some (spot c)) ∈ steps (spot a)
  gap_self : ∀ P, gap P P = 0
  gap_step : ∀ P i, ∀ a < N.n, ∀ c < N.n, N.joins i a c = true → gap P (spot c) ≤ gap P (spot a) + N.w i
  gap_far : ∀ P i, ∀ a < N.n, N.joins i a N.far = true → far P ≤ gap P (spot a) + N.w i
  near_first : ∀ i c, N.joins i N.near c = true → near (spot c) ≤ N.w i
  near_step : ∀ i, ∀ a < N.n, ∀ c < N.n, N.joins i a c = true → near (spot c) ≤ near (spot a) + N.w i

namespace Ways
variable {N : Net} {α : Type} (S : Ways N α)

/-- What may follow after an error that ends at a place: the other errors up to the far side, at most `n`, and what the gaps
between them weigh at least. -/
def legs : Nat → Option α → List (List Nat × Nat)
  | _, none => [([], 0)]
  | 0, some _ => []
  | n + 1, some P => ([], S.far P) :: S.board.flatMap fun Q =>
      (S.steps Q).flatMap fun s => (legs n s.2).map fun w => (s.1 :: w.1, S.gap P Q + w.2)

/-- The same from the near side. -/
def starts (n : Nat) : List (List Nat × Nat) :=
  (S.first.flatMap fun s => (S.legs n (some s.2)).map fun w => (s.1 :: w.1, w.2)) ++
    S.row.flatMap fun Q => (S.steps Q).flatMap fun s => (S.legs n s.2).map fun w => (s.1 :: w.1, S.near Q + w.2)

theorem legs_none (n : Nat) : S.legs n none = [([], 0)] := by cases n <;> rfl

/-- What the edges weigh that belong to the lightest set. -/
abbrev rest (N : Net) (e : Choice) (T : List Dart) : Nat := N.len ((edges T).filter fun i => !e i)

theorem ends (hN : N.Ok) {t : Dart} (use : N.Uses t) : t.b = N.far ∨ t.b < N.n := by
  have := Leveled.inside hN (Net.joins_symm ▸ use.joins)
  have := use.2.2.2
  simp only [Net.far, Net.near] at *; omega

private theorem rest_error {e : Choice} {t : Dart} {T : List Dart} (c : e t.i = true) : rest N e (t :: T) = rest N e T := by
  simp [rest, c]

private theorem rest_gap {e : Choice} {t : Dart} {T : List Dart} (c : e t.i = false) : rest N e (t :: T) = N.w t.i + rest N e T := by
  simp [rest, c, Net.len]

private theorem errors_error {e : Choice} {t : Dart} {T : List Dart} (c : e t.i = true) :
    (edges (t :: T)).filter e = t.i :: (edges T).filter e := by simp [c]

private theorem errors_gap {e : Choice} {t : Dart} {T : List Dart} (c : e t.i = false) :
    (edges (t :: T)).filter e = (edges T).filter e := by simp [c]

/-- An error at the place `a`, and what follows. -/
private theorem walk_error (hN : N.Ok) {e : Choice} {t : Dart} {T : List Dart} {n : Nat} (use : N.Uses t) (more : N.Walk t.b T N.far)
    (ha : t.a < N.n) (c : e t.i = true)
    (ih : t.b < N.n → ∃ w ∈ S.legs n (some (S.spot t.b)), w.1 = (edges T).filter e ∧ w.2 ≤ rest N e T) :
    ∃ s ∈ S.steps (S.spot t.a), ∃ w ∈ S.legs n s.2, s.1 :: w.1 = (edges (t :: T)).filter e ∧ w.2 ≤ rest N e (t :: T) := by
  rw [rest_error c, errors_error c]
  have join := use.joins
  rcases ends hN use with far | near
  · refine ⟨_, S.last_all t.i t.a ha (far ▸ join), ([], 0), by rw [legs_none]; exact List.mem_singleton_self _, ?_, Nat.zero_le _⟩
    cases T with
    | nil => rfl
    | cons t' T => exact absurd (more.2.1.trans far) more.1.2.2.1
  · obtain ⟨w, hw, h₁, h₂⟩ := ih near
    exact ⟨_, S.all t.i t.a ha t.b near join, w, hw, by rw [h₁], h₂⟩

/-- A chain from a place `a` that a gap from `P` reaches with the weight `j`. -/
theorem walk_legs (hN : N.Ok) (e : Choice) (T : List Dart) : ∀ (n a : Nat) (P : α) (j : Nat), N.Walk a T N.far → T.length < n →
    (a = N.far ∧ S.far P ≤ j ∨ a < N.n ∧ S.gap P (S.spot a) ≤ j) →
    ∃ w ∈ S.legs n (some P), w.1 = (edges T).filter e ∧ w.2 ≤ j + rest N e T := by
  induction T with
  | nil =>
    intro n a P j hT hn h
    obtain ⟨n, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by simp at hn; omega⟩
    cases hT
    rcases h with ⟨_, h⟩ | ⟨h, _⟩
    · exact ⟨_, List.mem_cons_self, rfl, Nat.le_trans h (Nat.le_add_right _ _)⟩
    · exact absurd h (Nat.lt_irrefl _)
  | cons t T ih =>
    intro n a P j hT hn h
    obtain ⟨use, rfl, more⟩ := hT
    obtain ⟨n, rfl⟩ : ∃ m, n = m + 1 := ⟨n - 1, by omega⟩
    rw [List.length_cons] at hn
    obtain ⟨ha, h⟩ := h.resolve_left fun h => use.2.2.1 h.1
    have join := use.joins
    cases c : e t.i with
    | false =>
      have next : t.b = N.far ∧ S.far P ≤ j + N.w t.i ∨ t.b < N.n ∧ S.gap P (S.spot t.b) ≤ j + N.w t.i := by
        rcases ends hN use with far | near
        · have := S.gap_far P t.i t.a ha (far ▸ join); exact .inl ⟨far, by omega⟩
        · have := S.gap_step P t.i t.a ha t.b near join; exact .inr ⟨near, by omega⟩
      obtain ⟨w, hw, h₁, h₂⟩ := ih (n + 1) t.b P _ more (by omega) next
      exact ⟨w, hw, by rw [h₁, errors_gap c], by rw [rest_gap c]; omega⟩
    | true =>
      obtain ⟨s, hs, w, hw, h₁, h₂⟩ := S.walk_error hN use more ha c fun near => by
        have := ih n t.b (S.spot t.b) 0 more (by omega) (.inr ⟨near, Nat.le_of_eq (S.gap_self _)⟩)
        rwa [Nat.zero_add] at this
      exact ⟨_, List.mem_cons_of_mem _ (List.mem_flatMap.2 ⟨_, S.on_board t.a ha, List.mem_flatMap.2 ⟨s, hs, List.mem_map.2 ⟨w, hw, rfl⟩⟩⟩),
        h₁, Nat.add_le_add h h₂⟩

/-- A chain that begins with a gap at the near side, and has come to the place `a` with the weight `j`. -/
theorem walk_gap (hN : N.Ok) (e : Choice) (T : List Dart) : ∀ (n a j : Nat), N.Walk a T N.far → T.length ≤ n → a < N.n →
    S.near (S.spot a) ≤ j → (edges T).filter e = [] ∨ ∃ w ∈ S.starts n, w.1 = (edges T).filter e ∧ w.2 ≤ j + rest N e T := by
  induction T with
  | nil => exact fun _ _ _ _ _ _ _ => .inl rfl
  | cons t T ih =>
    intro n a j hT hn ha h
    obtain ⟨use, rfl, more⟩ := hT
    rw [List.length_cons] at hn
    cases c : e t.i with
    | false =>
      rw [errors_gap c, rest_gap c]
      rcases ends hN use with far | near
      · refine .inl ?_
        cases T with
        | nil => rfl
        | cons t' T => exact absurd (more.2.1.trans far) more.1.2.2.1
      · have := S.near_step t.i t.a ha t.b near use.joins
        refine (ih n t.b (j + N.w t.i) more (by omega) near (by omega)).imp id fun ⟨w, hw, h₁, h₂⟩ => ⟨w, hw, h₁, by omega⟩
    | true =>
      obtain ⟨s, hs, w, hw, h₁, h₂⟩ := S.walk_error hN use more ha c fun near => by
        have := S.walk_legs hN e T n t.b (S.spot t.b) 0 more (by omega) (.inr ⟨near, Nat.le_of_eq (S.gap_self _)⟩)
        rwa [Nat.zero_add] at this
      exact .inr ⟨_, List.mem_append_right _ (List.mem_flatMap.2 ⟨_, S.on_row t.a ha, List.mem_flatMap.2 ⟨s, hs, List.mem_map.2 ⟨w, hw, rfl⟩⟩⟩),
        h₁, Nat.add_le_add h h₂⟩

/-- **Every chain from side to side is one of the lists**: its errors, and a number that its other edges weigh at least. -/
theorem walk_starts (hN : N.Ok) (e : Choice) {T : List Dart} {n : Nat} (hT : N.Walk N.near T N.far) (hn : T.length ≤ n) :
    (edges T).filter e = [] ∨ ∃ w ∈ S.starts n, w.1 = (edges T).filter e ∧ w.2 ≤ rest N e T := by
  cases T with
  | nil => exact (Nat.succ_ne_self N.n hT).elim
  | cons t T =>
    obtain ⟨use, ha, more⟩ := hT
    rw [List.length_cons] at hn
    have join := ha ▸ use.joins
    obtain ⟨hb, first⟩ := S.first_all t.i t.b join
    cases c : e t.i with
    | false =>
      rw [errors_gap c, rest_gap c]
      exact S.walk_gap hN e T n t.b _ more (by omega) hb (S.near_first t.i t.b join)
    | true =>
      obtain ⟨w, hw, h₁, h₂⟩ := S.walk_legs hN e T n t.b (S.spot t.b) 0 more (by omega) (.inr ⟨hb, Nat.le_of_eq (S.gap_self _)⟩)
      exact .inr ⟨(t.i :: w.1, w.2), List.mem_append_left _ (List.mem_flatMap.2 ⟨_, first, List.mem_map.2 ⟨w, hw, rfl⟩⟩),
        by rw [errors_error c, h₁], by rw [rest_error c]; omega⟩

/-- **If a lightest set differs from the errors at the near side, the errors contain one of the lists**, and they weigh at least as much as
its gaps.  The list has the errors of a chain from side to side. -/
theorem bad_listed (hN : N.Ok) {e : Choice} (he : N.Bad 0 e) :
    ∃ w ∈ S.starts N.m, w.1 ≠ [] ∧ w.2 ≤ N.len w.1 ∧ w.1.Nodup ∧ (∀ i ∈ w.1, e i = true) ∧
      ∃ T, N.Walk N.near T N.far ∧ w.1 = (edges T).filter e ∧ rest N e T ≤ N.len w.1 := by
  obtain ⟨T, hT, hn, hl, half⟩ := covers_weight hN he
  have some_error : (edges T).filter e ≠ [] := fun none => by
    rw [none] at half
    cases T with
    | nil => exact Nat.succ_ne_self N.n hT
    | cons t T =>
      have c : e t.i = false := by
        cases c : e t.i with
        | false => rfl
        | true => rw [errors_error c] at none; cases none
      have := hN.pos t.i hT.1.1
      have : rest N e (t :: T) ≤ 0 := half
      rw [rest_gap c] at this; omega
  obtain ⟨w, hw, h₁, h₂⟩ := (S.walk_starts hN e hT hl).resolve_left some_error
  rw [← h₁] at half some_error
  exact ⟨w, hw, some_error, Nat.le_trans h₂ half, h₁ ▸ hn.sublist List.filter_sublist, fun i hi => (List.mem_filter.1 (h₁ ▸ hi)).2, T, hT, h₁, half⟩

end Ways
end LerProof
