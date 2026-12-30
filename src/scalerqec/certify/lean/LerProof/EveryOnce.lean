import LerProof.EveryTours
/-!
# Errors that are certain with others around them

`K` is a curve from side to side with the errors `T` and the steps `C'`.  `Alone K z` says that the errors `z` have `T` in them, that no other error is close to the curve, and that no
arc of the others loses little enough to matter.  Then every lightest correction `x` has `L(x) ≠ L(z)` (`Alone.differs`).  And two curves with different `T` are never both alone
(`Alone.once`): where they differ first, the errors of the one are an arc for the other, and one of the two loses at most as much as the other.  So the probabilities
of these events add up.
-/
namespace LerProof
open DecoderProof
open Net (edges)

variable {N : Net} {α : Type} (S : Ways N α) {lev : Nat → Nat} {d : Nat}

namespace Curve

/-- An edge with an end that is closer to a place of the curve than `ρ`. -/
def Close (ρ : Nat) (K : Curve N lev d) (i : Nat) : Prop :=
  ∃ a, K.Place a ∧ a < N.n ∧ ∃ b c, N.joins i b c = true ∧ b < N.n ∧ S.gap (S.spot a) (S.spot b) < ρ

/-- Where the steps from level `b` on begin. -/
def leave (K : Curve N lev d) (b : Nat) : Nat := if b < d then K.lo b else N.far

/-- What the curve itself loses on the levels `a`, …, `b - 1`, with the additional step if it is there or at one of the two ends. -/
def own (K : Curve N lev d) (y : Nat → Nat) (a b : Nat) : Int :=
  (lsum d fun l => if a ≤ l ∧ l < b then -K.side y l else 0) + K.extra.elim 0 fun e => if a ≤ e.1 ∧ e.1 ≤ b then (N.w e.2 : Int) else 0

/-- **What an arc between two errors of `T` may lose**: at most as much as the curve itself, or, if there is no error of `T` between them, so much that no curve loses more. -/
def tie (c : Int) (K : Curve N lev d) (y : Nat → Nat) (a b : Nat) : Int :=
  if ∃ l < d, a ≤ l ∧ l < b ∧ K.err l = true then K.own y a b else (lsum d fun l => if a ≤ l ∧ l < b then (y l : Int) else 0) - c

/-- An arc that loses too little. -/
def Bad (c : Int) (y : Nat → Nat) (K : Curve N lev d) (z : Choice) (p : Piece) : Prop :=
  Piece.Arc N K.Place (besides z K.errors) p ∧ (p.errors (besides z K.errors)).Nodup ∧
    ((p.a = N.near ∧ p.b = N.far ∧ (edges p.T).Nodup ∧ cost N (besides z K.errors) p.T ≤ 0) ∨
     ((p.a = N.near → p.b ≠ N.far) ∧ (cost N (besides z K.errors) p.T + K.slack y ≤ gain K y [p] ∨
      ∃ a b, a < b ∧ b ≤ d ∧ (a = 0 ∨ K.err (a - 1) = true) ∧ (b = d ∨ K.err b = true) ∧ (b = d → ∃ l < d, a ≤ l ∧ K.err l = true) ∧ p.a = K.reach a ∧ p.b = K.leave b ∧ cost N (besides z K.errors) p.T ≤ K.tie c y a b)))

/-- Several arcs that lose too little together, and none of them alone. -/
def Many (y : Nat → Nat) (K : Curve N lev d) (z : Choice) (A : List Piece) : Prop :=
  2 ≤ A.length ∧ (∀ p ∈ A, Piece.Arc N K.Place (besides z K.errors) p) ∧ A.Pairwise (Piece.Before N) ∧ (∀ p ∈ A, p.a = N.near → p.b ≠ N.far) ∧
    (A.flatMap (Piece.errors (besides z K.errors))).Nodup ∧ losses N (besides z K.errors) A + K.slack y ≤ gain K y A ∧
    ∀ p ∈ A, gain K y [p] < cost N (besides z K.errors) p.T + K.slack y ∧ cost N (besides z K.errors) p.T < cover lev d y p.a p.b

/-- **The errors `T`, no other error close to the curve, and no arcs that lose too little.** -/
structure Lonely (ρ : Nat) (c : Int) (y : Nat → Nat) (K : Curve N lev d) (z : Choice) : Prop where
  on : ∀ i ∈ K.errors, z i = true
  off : ∀ i, K.Close S ρ i → i ∉ K.errors → z i = false
  one : ∀ p, ¬K.Bad c y z p
  many : ∀ A, ¬K.Many y z A

variable {S}

/-- Each step has an end that is a detector. -/
theorem close_step {ρ : Nat} (hρ : 0 < ρ) (two : 2 ≤ d) {K : Curve N lev d} {i : Nat} (h : K.Other i ∨ i ∈ K.errors) : K.Close S ρ i := by
  have self (a : Nat) (h : K.Place a) (ha : a < N.n) {c : Nat} (join : N.joins i a c = true) : K.Close S ρ i := ⟨a, h, ha, a, c, join, ha, by rw [S.gap_self]; exact hρ⟩
  have step {l : Nat} (hl : l < d) (e : i = K.step l) : K.Close S ρ i := by
    subst e
    by_cases h : l = 0
    · subst h; exact self _ ⟨0, hl, .inr rfl⟩ (K.inner 0 (by omega)).1 (Net.joins_symm ▸ K.join 0 hl)
    · have := (K.inner (l - 1) (by omega)).2
      rw [show l - 1 + 1 = l by omega] at this
      exact self _ ⟨l, hl, .inl rfl⟩ this (K.join l hl)
  rcases h with (⟨l, hl, -, e⟩ | ⟨l, h⟩) | h
  · exact step hl e
  · obtain ⟨pos, lt, join⟩ := K.spare l i h
    exact self _ ⟨l - 1, by omega, .inr rfl⟩ (K.inner (l - 1) (by omega)).1 join
  · obtain ⟨l, hl, -, e⟩ := mem_errors.1 h; exact step hl e

theorem flat_sublist {β γ : Type} (f : β → List γ) {A B : List β} (h : B.Sublist A) : (B.flatMap f).Sublist (A.flatMap f) := by
  induction h
  · exact .refl _
  · next ih => rw [List.flatMap_cons]; exact ih.trans (List.sublist_append_right _ _)
  · next ih => rw [List.flatMap_cons, List.flatMap_cons]; exact .append (.refl _) ih

/-- **Every lightest correction has another `L`.** -/
theorem Lonely.differs {ρ : Nat} {c : Int} {y : Nat → Nat} {K : Curve N lev d} {z : Choice} (h : K.Lonely S ρ c y z) (hρ : 0 < ρ) (two : 2 ≤ d) (ok : N.Ok)
    (rise : ∀ i a b, N.joins i a b = true → cover lev d y a b ≤ N.w i) (light : ∀ l < d, K.err l = false → N.w (K.step l) ≤ y l) (top : lev N.far = d) (bottom : lev N.near = 0)
    (wins : 0 < K.slack y) {x : Choice} (least : N.Light 0 x) (same : ∀ a < N.n, N.odd x a = N.odd z a) : N.odd x N.near ≠ N.odd z N.near := by
  intro near
  rcases arcs_exist ok rise light top bottom (by omega) wins least same near h.on fun i hi => h.off i (close_step hρ two (.inl hi)) fun e => not_other e hi with
    ⟨p, arc, a, b, nodup, le⟩ | ⟨A, ne, all, pair, no, nodup, sum⟩
  · exact h.one p ⟨arc, nodup.sublist List.filter_sublist, .inl ⟨a, b, nodup, le⟩⟩
  · obtain ⟨B, sub, sum, ne, several⟩ := least_arcs (y := y) (K := K) A.length (Nat.le_refl _) ne sum
    have all := fun p hp => all p (sub.subset hp)
    have no := fun p hp => no p (sub.subset hp)
    have flat := flat_sublist (Piece.errors (besides z K.errors)) sub
    by_cases two : 2 ≤ B.length
    · exact h.many B ⟨two, all, pair.sublist sub, no, nodup.sublist flat, sum, several two⟩
    · match B, ne, two with
      | [p], _, _ =>
        refine h.one p ⟨all p List.mem_cons_self, ?_, .inr ⟨no p List.mem_cons_self, .inl ?_⟩⟩
        · have := nodup.sublist flat; simpa using this
        · simpa [losses] using sum
      | _ :: _ :: _, _, two => exact absurd (by simp) two

/-! ## Two curves -/

/-- The part of a curve between two of its errors, or from a side. -/
def part (K : Curve N lev d) (a b : Nat) : List Dart := K.run a (b - a) ++ if b < d then K.join' b else []

theorem walk_part (K : Curve N lev d) {a b : Nat} (ab : a < b) (hb : b ≤ d) : N.Walk (K.reach a) (K.part a b) (K.leave b) := by
  have := K.walk_run a (b - a) (by omega)
  rw [show a + (b - a) = b by omega] at this
  unfold part leave
  split
  · next h => exact this.append (K.walk_join h)
  · next h =>
    rw [List.append_nil]
    have e : K.reach b = N.far := by rw [reach, if_neg (by omega), K.ends (b - 1) (by omega)]
    rwa [e] at this

theorem mem_part {K : Curve N lev d} {a b : Nat} (ab : a < b) (hb : b ≤ d) {t : Dart} : t ∈ K.part a b ↔
    (∃ l, a ≤ l ∧ l ≤ b ∧ t ∈ K.join' l) ∨ ∃ l, a ≤ l ∧ l < b ∧ t = ⟨K.step l, K.lo l, K.hi l⟩ := by
  unfold part
  rw [List.mem_append, mem_run, show a + (b - a) = b by omega]
  have last : (t ∈ if b < d then K.join' b else []) ↔ t ∈ K.join' b := by
    split
    · rfl
    · refine ⟨nofun, fun h => ?_⟩
      have := (K.spare b _ (mem_join.1 h).1).2.1; omega
  rw [last]
  constructor
  · rintro (⟨l, h₁, h₂, h | h⟩ | h)
    · exact .inl ⟨l, h₁, by omega, h⟩
    · exact .inr ⟨l, h₁, h₂, h⟩
    · exact .inl ⟨b, by omega, Nat.le_refl _, h⟩
  · rintro (⟨l, h₁, h₂, h⟩ | ⟨l, h₁, h₂, h⟩)
    · by_cases e : l = b
      · subst e; exact .inr h
      · exact .inl ⟨l, h₁, by omega, .inl h⟩
    · exact .inl ⟨l, h₁, h₂, .inr h⟩

theorem part_nodup {K : Curve N lev d} {a b : Nat} (ab : a < b) (hb : b ≤ d) : (edges (K.part a b)).Nodup := by
  unfold part
  split
  · next h =>
    refine (K.run_nodup a (b - a + 1) (by omega)).sublist (List.Sublist.map _ ?_)
    rw [run, show a + (b - a) = b by omega]
    exact List.sublist_append_left _ _
  · rw [List.append_nil]; exact K.run_nodup a (b - a) (by omega)

private theorem window (f : Nat → Int) (a : Nat) {k : Nat} (h : a ≤ k) (hk : k < d) :
    (lsum d fun l => if a ≤ l ∧ l < k + 1 then f l else 0) = (lsum d fun l => if a ≤ l ∧ l < k then f l else 0) + f k := by
  rw [← lsum_one hk (f k), ← lsum_add]
  refine lsum_congr fun l _ => ?_
  by_cases e : l = k
  · subst e; rw [if_pos (by omega), if_neg (by omega), if_pos rfl, Int.zero_add]
  · rw [if_neg e, Int.add_zero]
    by_cases c : a ≤ l ∧ l < k
    · rw [if_pos c, if_pos (by omega)]
    · rw [if_neg c, if_neg (by omega)]

/-- What a part of a curve loses, if its errors are errors. -/
theorem cost_part {K : Curve N lev d} {y : Nat → Nat} (weigh : ∀ l < d, N.w (K.step l) = y l) {F : Nat → Bool} {a b : Nat} (ab : a < b) (hb : b ≤ d)
    (same : ∀ l, a ≤ l → l < b → F (K.step l) = K.err l) (free : ∀ l i, K.extra = some (l, i) → F i = false) : cost N F (K.part a b) = K.own y a b := by
  have join (l : Nat) : cost N F (K.join' l) = K.extra.elim 0 fun e => if e.1 = l then (N.w e.2 : Int) else 0 := by
    unfold join'
    cases x : K.extra with
    | none => rfl
    | some e =>
      simp only [Option.elim_some]
      split
      · rw [cost, isum_cons, isum_nil, if_neg (by simp [free e.1 e.2 x])]; simp
      · rfl
  have runs : ∀ m, a + m ≤ b → cost N F (K.run a m) = (lsum d fun l => if a ≤ l ∧ l < a + m then -K.side y l else 0) +
      K.extra.elim 0 fun e => if a ≤ e.1 ∧ e.1 < a + m then (N.w e.2 : Int) else 0 := by
    intro m
    induction m with
    | zero =>
      intro _
      rw [lsum_congr (g := fun _ => 0) fun l _ => if_neg (by omega), lsum_zero]
      show (0 : Int) = 0 + _
      cases K.extra with
      | none => rfl
      | some e => simp only [Option.elim_some]; rw [if_neg (by omega)]; rfl
    | succ m ih =>
      intro le
      have := ih (by omega)
      rw [← Nat.add_assoc, window (fun l => -K.side y l) a (by omega) (by omega), run, cost, isum_append, isum_append, isum_cons, isum_nil, ← cost, ← cost, this, join,
        same _ (by omega) (by omega), weigh _ (by omega), side]
      cases K.extra with
      | none => simp only [Option.elim_none]; split <;> simp <;> omega
      | some e =>
        simp only [Option.elim_some]
        by_cases h₁ : e.1 = a + m
        · rw [if_neg (show ¬(a ≤ e.1 ∧ e.1 < a + m) by omega), if_pos h₁, if_pos (show a ≤ e.1 ∧ e.1 < a + m + 1 by omega)]; split <;> simp <;> omega
        · rw [if_neg h₁]
          by_cases h₂ : a ≤ e.1 ∧ e.1 < a + m
          · rw [if_pos h₂, if_pos (show a ≤ e.1 ∧ e.1 < a + m + 1 by omega)]; split <;> simp <;> omega
          · rw [if_neg h₂, if_neg (show ¬(a ≤ e.1 ∧ e.1 < a + m + 1) by omega)]; split <;> simp <;> omega
  have all := runs (b - a) (by omega)
  rw [show a + (b - a) = b by omega] at all
  have last : cost N F (if b < d then K.join' b else []) = K.extra.elim 0 fun e => if e.1 = b then (N.w e.2 : Int) else 0 := by
    split
    · exact join b
    · cases x : K.extra with
      | none => rfl
      | some e =>
        have := (K.spare e.1 e.2 x).2.1
        simp only [Option.elim_some]; rw [if_neg (by omega)]; rfl
  rw [part, cost, isum_append, ← cost, ← cost, all, last, own]
  cases K.extra with
  | none => simp
  | some e =>
    simp only [Option.elim_some]
    by_cases h₁ : e.1 = b
    · rw [if_neg (by omega), if_pos h₁, if_pos (by omega)]; omega
    · rw [if_neg h₁]
      by_cases h₂ : a ≤ e.1 ∧ e.1 < b
      · rw [if_pos h₂, if_pos (by omega)]; omega
      · rw [if_neg h₂, if_neg (by omega)]; omega

/-- An error that two curves have in common. -/
def Common (K K' : Curve N lev d) (l : Nat) : Prop := K.err l = true ∧ K'.err l = true ∧ K.step l = K'.step l

theorem Common.ends {K K' : Curve N lev d} {l : Nat} (h : Common K K' l) (hl : l < d) : K.lo l = K'.lo l ∧ K.hi l = K'.hi l := by
  rcases Net.joins_same (K.join l hl) (h.2.2 ▸ K'.join l hl) with e | ⟨e, -⟩
  · exact e
  · have a := K.low l hl; rw [e, K'.high l hl] at a; omega

/-- **Between two common errors the other curve loses more.** -/
theorem Lonely.loses {ρ : Nat} {c : Int} {y : Nat → Nat} {K K' : Curve N lev d} {z : Choice} (h : K.Lonely S ρ c y z) (h' : K'.Lonely S ρ c y z) (hρ : 0 < ρ) (two : 2 ≤ d)
    (weigh : ∀ l < d, N.w (K'.step l) = y l) (wins : 0 < K'.slack y) {a b : Nat} (ab : a < b) (hb : b ≤ d) (left : a = 0 ∨ Common K K' (a - 1)) (right : b = d ∨ Common K K' b)
    (apart : ∀ l, a ≤ l → l < b → ¬Common K K' l) (some : ∃ l, a ≤ l ∧ l < b ∧ K'.err l = true) (own : b = d → ∃ l < d, a ≤ l ∧ K.err l = true) :
    K.tie c y a b < K'.own y a b := by
  have start : K'.reach a = K.reach a := by
    unfold reach
    split
    · rfl
    · exact ((left.resolve_left ‹_›).ends (by omega)).2.symm
  have stop : K'.leave b = K.leave b := by
    unfold leave
    split
    · exact ((right.resolve_left (by omega)).ends ‹_›).1.symm
    · rfl
  have same (l : Nat) (h₁ : a ≤ l) (h₂ : l < b) : besides z K.errors (K'.step l) = K'.err l := by
    have hl : l < d := by omega
    cases e : K'.err l with
    | true =>
      have on := h'.on _ (mem_errors.2 ⟨l, hl, e, rfl⟩)
      have : K'.step l ∉ K.errors := fun m => by
        obtain ⟨k, hk, e', s⟩ := mem_errors.1 m
        have x := crosses hl (K'.join l hl) l
        rw [crosses hk (s ▸ K'.join l hl) l] at x
        have : l = k := by simpa using x
        subst this
        exact apart l h₁ h₂ ⟨e', e, s.symm⟩
      simp [besides, on, this]
    | false =>
      have o : K'.Other (K'.step l) := .inl ⟨l, hl, e, rfl⟩
      simp [besides, h'.off _ (close_step hρ two (.inl o)) fun m => not_other m o]
  have free (l i : Nat) (e : K'.extra = Option.some (l, i)) : besides z K.errors i = false := by
    have o : K'.Other i := .inr ⟨l, e⟩
    simp [besides, h'.off _ (close_step hρ two (.inl o)) fun m => not_other m o]
  have price := cost_part weigh ab hb same free
  obtain ⟨l, h₁, h₂, e⟩ := some
  -- the part of the other curve is an arc
  have arc : Piece.Arc N K.Place (besides z K.errors) ⟨K'.reach a, K'.leave b, K'.part a b⟩ := by
    refine ⟨walk_part K' ab hb, ?_, ?_, fun none => ?_⟩
    · show K.Place (K'.reach a)
      rw [start, reach]
      split
      · exact ⟨0, by omega, .inl K.begins.symm⟩
      · exact ⟨a - 1, by omega, .inr rfl⟩
    · show K.Place (K'.leave b)
      rw [stop, leave]
      split
      · next h => exact ⟨b, h, .inl rfl⟩
      · exact ⟨d - 1, by omega, .inr (K.ends _ (by omega)).symm⟩
    · have : K'.step l ∈ (edges (K'.part a b)).filter (besides z K.errors) :=
        List.mem_filter.2 ⟨List.mem_map.2 ⟨_, (mem_part ab hb).2 (.inr ⟨l, h₁, h₂, rfl⟩), rfl⟩, (same l h₁ h₂).trans e⟩
      rw [show (edges (K'.part a b)).filter (besides z K.errors) = [] from none] at this
      cases this
  have nodup : (Piece.errors (besides z K.errors) ⟨K'.reach a, K'.leave b, K'.part a b⟩).Nodup := (part_nodup ab hb).sublist List.filter_sublist
  refine Int.not_le.1 fun le => h.one _ ⟨arc, nodup, ?_⟩
  by_cases whole : K'.reach a = N.near ∧ K'.leave b = N.far
  · -- from side to side
    refine .inl ⟨whole.1, whole.2, part_nodup ab hb, ?_⟩
    show cost N _ (K'.part a b) ≤ 0
    have a₀ : a = 0 := Classical.byContradiction fun ne => by
      have := K'.hi_ok (l := a - 1) (by omega)
      rw [reach, if_neg ne] at whole
      simp only [Net.near, Net.far] at *; omega
    have b₀ : b = d := Classical.byContradiction fun ne => by
      have := K'.lo_ok (l := b) (by omega)
      rw [leave, if_pos (by omega)] at whole
      simp only [Net.near, Net.far] at *; omega
    subst a₀ b₀
    rw [price]
    have : K'.own y 0 b = -K'.slack y := by
      have neg : (lsum b fun l => if 0 ≤ l ∧ l < b then -K'.side y l else 0) = 0 - lsum b (K'.side y) := by
        rw [← lsum_zero b, ← lsum_sub]
        exact lsum_congr fun l hl => by rw [if_pos ⟨Nat.zero_le _, hl⟩]; omega
      rw [Curve.own, Curve.slack, neg, toll]
      cases x : K'.extra with
      | none => simp
      | some e =>
        have := (K'.spare e.1 e.2 x).2.1
        simp only [Option.elim_some]; rw [if_pos (by omega)]; omega
    omega
  · refine .inr ⟨fun h₁ h₂ => whole ⟨h₁, h₂⟩, .inr ⟨a, b, ab, hb, left.imp id fun h => h.1, right.imp id fun h => h.1, own, start, stop, ?_⟩⟩
    show cost N _ (K'.part a b) ≤ _
    rw [price]; exact le

private theorem least_nat {P : Nat → Prop} : ∀ {n : Nat}, P n → ∃ m, P m ∧ m ≤ n ∧ ∀ k < m, ¬P k := by
  intro n
  induction n using Nat.strongRecOn with
  | ind n ih =>
    intro h
    by_cases c : ∃ k < n, P k
    · obtain ⟨k, hk, h⟩ := c
      obtain ⟨m, hm, le, no⟩ := ih k hk h
      exact ⟨m, hm, by omega, no⟩
    · exact ⟨n, h, Nat.le_refl _, fun k hk h => c ⟨k, hk, h⟩⟩

private theorem lsum_lt {n k : Nat} {f g : Nat → Int} (h : ∀ l < n, f l ≤ g l) (hk : k < n) (lt : f k < g k) : lsum n f < lsum n g := by
  have : lsum n (fun l => f l + if l = k then 1 else 0) ≤ lsum n g := lsum_le fun l hl => by
    have := h l hl
    split
    · next e => subst e; omega
    · omega
  rw [lsum_add, lsum_one hk] at this; omega

/-- How many errors `T` a curve has. -/
def count (K : Curve N lev d) : Int := lsum d fun l => if K.err l then 1 else 0

/-- **Two curves with as many errors are never both alone, if their errors differ.** -/
theorem Lonely.once {ρ : Nat} {c : Int} {y : Nat → Nat} {K K' : Curve N lev d} {z : Choice} (h : K.Lonely S ρ c y z) (h' : K'.Lonely S ρ c y z) (hρ : 0 < ρ) (two : 2 ≤ d)
    (many : K.count = K'.count) (weigh : ∀ l < d, N.w (K.step l) = y l) (weigh' : ∀ l < d, N.w (K'.step l) = y l) (wins : 0 < K.slack y) (wins' : 0 < K'.slack y)
    (small : ∀ l < d, K.err l = true → K.toll + c ≤ 2 * y l) (small' : ∀ l < d, K'.err l = true → K'.toll + c ≤ 2 * y l) : K.errors = K'.errors := by
  have swap {l : Nat} (h : Common K' K l) : Common K K' l := ⟨h.2.1, h.1, h.2.2.symm⟩
  have swap' {l : Nat} (h : Common K K' l) : Common K' K l := ⟨h.2.1, h.1, h.2.2.symm⟩
  by_cases all : ∀ l < d, K.err l = true ∨ K'.err l = true → Common K K' l
  · have err (l : Nat) (hl : l < d) : K.err l = K'.err l := by
      have := all l hl
      cases e : K.err l with
      | true => exact ((this (.inl e)).2.1).symm
      | false =>
        cases e' : K'.err l with
        | true => rw [(this (.inr e')).1] at e; cases e
        | false => rfl
    rw [errors, errors, List.filter_congr fun l hl => err l (List.mem_range.1 hl)]
    refine List.map_congr_left fun l hl => ?_
    obtain ⟨hl, e⟩ := List.mem_filter.1 hl
    exact (all l (List.mem_range.1 hl) (.inr e)).2.2
  · exfalso
    obtain ⟨l₁, hl₁⟩ : ∃ l, l < d ∧ (K.err l = true ∨ K'.err l = true) ∧ ¬Common K K' l := by
      refine Classical.byContradiction fun no => all fun l hl e => Classical.byContradiction fun nc => no ⟨l, hl, e, nc⟩
    obtain ⟨l₀, ⟨hl₀, either, differ⟩, -, first⟩ := least_nat (P := fun l => l < d ∧ (K.err l = true ∨ K'.err l = true) ∧ ¬Common K K' l) hl₁
    -- the common errors around the first one that is not common
    obtain ⟨a, ha, left, below⟩ : ∃ a ≤ l₀, (a = 0 ∨ Common K K' (a - 1)) ∧ ∀ k, a ≤ k → k < l₀ → ¬Common K K' k := by
      clear first either differ
      induction l₀ with
      | zero => exact ⟨0, Nat.le_refl _, .inl rfl, fun k _ h => by omega⟩
      | succ l ih =>
        by_cases c : Common K K' l
        · exact ⟨l + 1, Nat.le_refl _, .inr c, fun k _ _ => by omega⟩
        · obtain ⟨a, ha, left, below⟩ := ih (by omega)
          exact ⟨a, by omega, left, fun k h₁ h₂ => if e : k = l then e ▸ c else below k h₁ (by omega)⟩
    obtain ⟨b, ⟨hb, right⟩, le, above⟩ := least_nat (P := fun k => l₀ < k ∧ (k = d ∨ Common K K' k)) ⟨hl₀, .inl rfl⟩
    have apart (l : Nat) (h₁ : a ≤ l) (h₂ : l < b) : ¬Common K K' l := by
      rcases Nat.lt_trichotomy l l₀ with e | rfl | e
      · exact below l h₁ e
      · exact differ
      · exact fun c => above l h₂ ⟨e, .inr c⟩
    have before (l : Nat) (hl : l < a) : K.err l = K'.err l := by
      have : ¬((K.err l = true ∨ K'.err l = true) ∧ ¬Common K K' l) := fun x => first l (by omega) ⟨by omega, x⟩
      cases e : K.err l <;> cases e' : K'.err l <;> try rfl
      all_goals
        refine absurd ⟨?_, fun c => ?_⟩ this
        · simp [e, e']
        · have := c.1; have := c.2.1; simp_all
    -- one of the two has no errors there
    have empty (K K' : Curve N lev d) (h : K.Lonely S ρ c y z) (h' : K'.Lonely S ρ c y z) (weigh : ∀ l < d, N.w (K'.step l) = y l) (wins : 0 < K'.slack y)
        (small : ∀ l < d, K'.err l = true → K'.toll + c ≤ 2 * y l) (many : K.count = K'.count) (left : a = 0 ∨ Common K K' (a - 1)) (right : b = d ∨ Common K K' b)
        (apart : ∀ l, a ≤ l → l < b → ¬Common K K' l) (before : ∀ l < a, K.err l = K'.err l) (none : ¬∃ l, a ≤ l ∧ l < b ∧ K.err l = true) : ¬∃ l, a ≤ l ∧ l < b ∧ K'.err l = true := by
      rintro ⟨k, h₁, h₂, e⟩
      have close : b ≠ d := fun eq => by
        refine Int.ne_of_lt (lsum_lt (k := k) (fun l hl => ?_) (by omega) ?_) many
        · by_cases c : l < a
          · rw [before l c]; exact Int.le_refl _
          · rw [if_neg fun x => none ⟨l, by omega, by omega, x⟩]; split <;> omega
        · rw [if_neg fun x => none ⟨k, h₁, h₂, x⟩, if_pos e]; omega
      have := h.loses h' hρ two weigh wins (by omega) le left right apart ⟨k, h₁, h₂, e⟩ fun x => absurd x close
      rw [tie, if_neg fun ⟨l, _, h₁, h₂, h₃⟩ => none ⟨l, h₁, h₂, h₃⟩] at this
      have most : K'.own y a b ≤ (lsum d fun l => if a ≤ l ∧ l < b then (y l : Int) else 0) - 2 * y k + K'.toll := by
        have one := lsum_one (n := d) (k := k) (by omega) (2 * (y k : Int))
        rw [own, ← one, ← lsum_sub]
        refine Int.add_le_add (lsum_le fun l _ => ?_) ?_
        · by_cases c : l = k
          · subst c; rw [side, if_pos e, if_pos ⟨h₁, h₂⟩, if_pos ⟨h₁, h₂⟩, if_pos rfl]; omega
          · rw [if_neg c]; split
            · rw [side]; split <;> omega
            · omega
        · rw [toll]
          cases K'.extra with
          | none => exact Int.le_refl _
          | some e => simp only [Option.elim_some]; split <;> omega
      have := small k (by omega) e
      omega
    by_cases n : ∃ l, a ≤ l ∧ l < b ∧ K.err l = true
    · by_cases n' : ∃ l, a ≤ l ∧ l < b ∧ K'.err l = true
      · have tie₁ := h.loses h' hρ two weigh' wins' (by omega) le left right apart n' fun x => by obtain ⟨l, h₁, h₂, e⟩ := n; exact ⟨l, by omega, h₁, e⟩
        have tie₂ := h'.loses h hρ two weigh wins (by omega) le (left.imp id swap') (right.imp id swap') (fun l h₁ h₂ c => apart l h₁ h₂ (swap c)) n fun x => by
          obtain ⟨l, h₁, h₂, e⟩ := n'; exact ⟨l, by omega, h₁, e⟩
        obtain ⟨l, h₁, h₂, e⟩ := n
        obtain ⟨l', h₁', h₂', e'⟩ := n'
        rw [tie, if_pos ⟨l, by omega, h₁, h₂, e⟩] at tie₁
        rw [tie, if_pos ⟨l', by omega, h₁', h₂', e'⟩] at tie₂
        omega
      · exact empty K' K h' h weigh wins small many.symm (left.imp id swap') (right.imp id swap') (fun l h₁ h₂ c => apart l h₁ h₂ (swap c)) (fun l hl => (before l hl).symm) n' n
    · have n' := empty K K' h h' weigh' wins' small' many left right apart before n
      exact either.elim (fun e => n ⟨l₀, ha, hb, e⟩) fun e => n' ⟨l₀, ha, hb, e⟩

end Curve
end LerProof
