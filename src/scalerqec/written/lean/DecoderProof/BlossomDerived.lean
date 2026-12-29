import DecoderProof.BlossomTurns
import DecoderProof.Loosely
/-!
# Matching: the derivation, line by line

`{ P } p { Q }` is `Holds`.  The assertions have names, and `BlossomSays.lean` has the formula of each one.  The rules are theorems about `Holds`, and
the theorem `line_4_1` is the line 4.1 of the derivation that Python prints from this file: see `derived` of the decoder.  A line with other lines in it is
put together from just these lines, by the rule for its command.  `derivation` is the whole program.
-/
namespace DecoderProof.IR.Named.Blossom
variable [Limits]
open Rows Net
local infixr:35 " & " => Also
local infixr:30 " | " => Either
local infixr:25 " ⇒ " => Then

/-- `{ P } p { Q }`: if `P` holds before the commands `p`, then `Q` holds after them, in each run in which all checks hold and no loop reaches its limit.
In every other run the decoder has no answer; `counted` says when this cannot happen. -/
def Holds (B : Board) (P : State → Prop) (p : List Cmd) (Q : State → Prop) : Prop := ∀ σ, P σ → wlp B false (seqs p) Q σ

section
variable {B : Board} {P P' Q Q' R : State → Prop} {p q : List Cmd} {l : List Name}

/-! ## The rules -/

omit [Limits] in
/-- **H-seq** -/
theorem H_seq (h : Holds B P p R) (h' : Holds B R q Q) : Holds B P (p ++ q) Q := fun σ i => wlp_seqs.2 (wlp_mono h' (h σ i))

omit [Limits] in
/-- **H-weaken** -/
theorem H_weaken (h : Holds B P p Q) (before : ∀ σ, P' σ → P σ) (after : ∀ σ, Q σ → Q' σ) : Holds B P' p Q' := fun σ i => wlp_mono after (h σ (before σ i))

omit [Limits] in
/-- **H-exists**: for each `k` alone.  A variable of the program is such a `k`. -/
theorem H_some {P : Nat → State → Prop} (h : ∀ k, Holds B (P k) p Q) : Holds B (fun σ => ∃ k, P k σ) p Q := fun σ ⟨k, i⟩ => h k σ i

omit [Limits] in
/-- **H-frame**: what `p` does not write stays as it is. -/
theorem H_frame (h : Holds B P p Q) (keep : Keep (seqs p).writes R) : Holds B (P & R) p (Q & R) := fun σ i =>
  wlp_mono (fun τ h => ⟨h.1, keep σ τ h.2 i.2⟩) (wlp_frame (h σ i.1))

omit [Limits] in
/-- **H-if**, with nothing to do if the condition is false. -/
theorem H_if {v : Val} (yes : Holds B (fun σ => P σ ∧ v.val B σ ≠ 0) p Q) (no : ∀ σ, P σ → v.val B σ = 0 → Q σ) : Holds B P [.ite v (seqs p) .skip] Q :=
  fun σ i => step_one.2 (step_ite.2 ⟨fun h => yes σ ⟨i, h⟩, fun h => step_skip.2 (no σ i h)⟩)

omit [Limits] in
/-- **H-while**: `b` is the condition, and `cnt` counts the turns that are left. -/
theorem H_while {b cnt : Nat} {I : State → Prop} (turn : Holds B (fun σ => I σ ∧ σ.var b ≠ 0) p I) (keep : Keep [.turns, .var cnt] I) (apart : b ≠ cnt := by free) :
    Holds B I [.loop (.var b) (seqs ([.check (.var cnt), .set cnt (.op .sub (.var cnt) (.num 1))] ++ p))] (fun σ => I σ ∧ σ.var b = 0) := fun σ i =>
  step_one.2 (whiles_if I i (fun τ _ i go => ⟨nofun, wlp_seqs.2 (step_seqs.2 (step_check_if.2 ⟨nofun, fun _ => step_one.2 (step_set.2 (turn _
    ⟨keep τ _ ⟨fun x o => if_neg fun e => o (by simp [e]), fun _ _ => rfl, fun _ _ => rfl, rfl, fun o => absurd (.head _) o⟩ i,
      fun z => go ((if_neg apart).symm.trans z)⟩))⟩))⟩) fun _ _ i z => ⟨i, z⟩)

/-- **H-for**: `for x < k max cap`. -/
theorem H_for {x lim cnt k : Nat} {I : Nat → State → Prop} (turn : ∀ i, Holds B (I i & Is x i & Below i k) p (I (i + 1))) (most : ∀ σ, I 0 σ → σ.var 5 = k ∧ k ≤ cap)
    (keep : ∀ i, Keep [.turns, .var x, .var lim, .var cnt] (I i)) (fix : ∀ n ∈ [x, lim, cnt], Name.var n ∉ (seqs p).writes := by free)
    (apart : x ≠ cnt ∧ x ≠ lim ∧ cnt ≠ lim := by free) :
    Holds B (I 0) [.set lim (.var 5), .set x (.num 0), .set cnt (.num cap), upTo x lim cnt p] (I k) := by
  intro σ i
  obtain ⟨v, le⟩ := most σ i
  refine step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_one.2 (fors_if (K := cap) I 0 ?_ ?_ (if_pos rfl) le (by free) nofun ?_
    (fun j τ lt _ eq inv _ => wlp_mono (fun _ q => ⟨q, nofun⟩) (turn j τ ⟨inv, eq, lt⟩)) (fun _ _ h _ => h) fix apart (fun j τ t v => keep j _ _ ?_) fun j τ v => keep j _ _ ?_)))))))
  · exact (if_neg apart.1).trans (if_pos rfl)
  · exact (if_neg (Ne.symm apart.2.2)).trans ((if_neg (Ne.symm apart.2.1)).trans ((if_pos rfl).trans v))
  · refine keep 0 σ _ ⟨fun y o => ?_, fun _ _ => rfl, fun _ _ => rfl, rfl, fun _ => rfl⟩ i
    exact (if_neg fun e => o (by simp [e])).trans ((if_neg fun e => o (by simp [e])).trans (if_neg fun e => o (by simp [e])))
  · exact ⟨fun y o => if_neg fun e => o (by simp [e]), fun _ _ => rfl, fun _ _ => rfl, rfl, fun o => absurd (.head _) o⟩
  · exact ⟨fun y o => if_neg fun e => o (by simp [e]), fun _ _ => rfl, fun _ _ => rfl, rfl, fun _ => rfl⟩

omit [Limits] in
/-- A line without other lines in it.  Its loops were counted, but the turns do not matter here. -/
theorem leaf {n : Nat} (h : Counted B true n P p Q) (before : Keep [.turns] P) (after : Keep [.turns] Q) : Holds B P p Q := fun σ i =>
  have t (τ : State) (m : Nat) : But [.turns] τ { τ with turns := m } := ⟨fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, rfl, fun o => absurd (.head _) o⟩
  have u (τ : State) (m : Nat) : But [.turns] { τ with turns := m } τ := ⟨fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, rfl, fun o => absurd (.head _) o⟩
  wlp_mono (fun τ ⟨m, h⟩ => after _ τ (u τ m) h.1) (wlp_loose (n := n) (h _ (before σ _ (t σ n) i) fun _ => Nat.le_refl _))
end

/-! ## The lines -/

/-! `k` is the number of nodes, and `i` and `r` are the numbers of the loops. -/

variable {B : Board} [good : B.Good] (s : Nat) {k i r : Nat}

omit good in
theorem line_1 (suits : Suits B) : Holds B (Given s) part_1 (Given s & Ends B) := leaf (counted_1 s suits) (by kept) (by kept)

omit good in
theorem line_2 (suits : Suits B) : Holds B (Given s & Ends B) part_2 fun σ => ∃ k, (Given s & Ends B & Listing B s k) σ := fun σ i =>
  wlp_mono (fun _ ⟨⟨k, _, h⟩, _⟩ => ⟨k, h⟩) (counted_2 (sure := false) (K := 0) s suits rfl (by free) nofun σ i nofun)

omit good in
theorem line_3_1 (suits : Suits B) : Holds B (Listing B s k & Is 7 i & Below i k) (paths.body.take 8) (Cleared B & From i) :=
  leaf (counted_3_1 s suits) (by kept) (by kept)

theorem line_3_2_1 (suits : Suits B) : Holds B (Ends B & Reached B) (rounds.body.drop 2) (Reached B & (Is 12 0 ⇒ Settled B)) :=
  leaf (counted_3_2_1 suits) (by kept) (by kept)

theorem line_3_2 (suits : Suits B) : Holds B (Ends B & Cleared B) ((paths.body.drop 8).take 3) (Reached B & Settled B) := by
  have loop := H_while (b := 12) (cnt := 16) (I := Ends B & Reached B & (Is 12 0 ⇒ Settled B))
    (H_weaken (H_frame (R := Ends B) (line_3_2_1 suits) (by kept)) (fun σ ⟨⟨e, r, _⟩, _⟩ => ⟨⟨e, r⟩, e⟩) fun σ ⟨⟨r, s⟩, e⟩ => ⟨e, r, s⟩) (by kept)
  intro σ ⟨ends, hp, z4, z5, top⟩
  refine step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (wlp_mono (fun τ ⟨⟨_, r, s⟩, z⟩ => ⟨r, s z⟩) (loop _ ⟨ends, ⟨hp, z4, fun v hv => ?_, fun v hv lt => ?_⟩, nofun⟩)))))
  · show σ.word 4 v ≤ _
    by_cases q : v = σ.var 10
    · rw [q, z4]; exact Nat.zero_le _
    · rw [top v hv q]; exact Nat.le_refl _
  · have lt : σ.word 4 v < long := lt
    show B.Way (σ.var 10) v (σ.word 4 v) (σ.word 5 v)
    by_cases q : v = σ.var 10
    · rw [q, z4, z5]; exact .none
    · rw [top v hv q] at lt; fit

theorem line_3_3 (suits : Suits B) : Holds B (Listing B s k & Costs B k i & Alone k i & Reached B & Settled B & Is 7 i & From i & Below i k)
    (paths.body.drop 11) (Costs B k (i + 1) & Alone k (i + 1)) :=
  leaf (counted_3_3 s suits) (by kept) (by kept)

/-- When all pairs have their costs, each node is alone, and all numbers of the nodes are 0. -/
theorem Alone.matched {σ : State} (costs : Costs B k k σ) (alone : Alone k k σ) : Matched k 0 σ :=
  have P : Priced B k k (σ.word 3) (σ.word 6) (σ.word 7) (σ.word 8) (σ.word 9) (σ.word 10) (σ.word 11) := ⟨costs, alone.1, alone.2.1, alone.2.2.1, alone.2.2.2⟩
  ⟨fun x hx => by rw [P.mate x hx]; exact hx, fun u v hu hv => by rw [P.row u v hu hv]; split <;> omega, ⟨_, by rw [Nat.zero_mul]; exact P.rest⟩,
    fun _ l => absurd l (Nat.not_lt_zero _)⟩

theorem line_3 (suits : Suits B) : Holds B (Given s & Ends B & Listing B s k) part_3 (Listing B s k & Costs B k k & Matched k 0) := by
  have turn (i : Nat) : Holds B ((Ends B & Listing B s k & Costs B k i & Alone k i) & Is 7 i & Below i k) paths.body
      (Ends B & Listing B s k & Costs B k (i + 1) & Alone k (i + 1)) :=
    H_weaken (H_seq (H_frame (R := Ends B & Listing B s k & Costs B k i & Alone k i & Is 7 i & Below i k) (line_3_1 s suits) (by kept))
      (H_seq (H_weaken (H_frame (R := From i & Ends B & Listing B s k & Costs B k i & Alone k i & Is 7 i & Below i k) (line_3_2 suits) (by kept))
          (fun σ ⟨⟨c, f⟩, e, h⟩ => ⟨⟨e, c⟩, f, e, h⟩) fun _ h => h)
        (H_weaken (H_frame (R := Ends B & Listing B s k) (line_3_3 s suits) (by kept))
          (fun σ ⟨⟨r, s⟩, f, e, l, c, a, v, b⟩ => ⟨⟨l, c, a, r, s, v, f, b⟩, e, l⟩) fun _ h => h)))
      (fun σ ⟨⟨e, l, c, a⟩, v, b⟩ => ⟨⟨l, v, b⟩, e, l, c, a, v, b⟩) fun σ ⟨⟨c, a⟩, e, l⟩ => ⟨e, l, c, a⟩
  refine H_weaken (H_for (I := fun i => Ends B & Listing B s k & Costs B k i & Alone k i) turn (fun σ ⟨_, l, _⟩ => ⟨l.1, l.2.few⟩) fun _ => by kept)
    (fun σ ⟨⟨_, z⟩, e, l⟩ => ⟨e, l, ?_, ?_, ?_, ?_, ?_⟩) fun σ ⟨_, l, c, a⟩ => ⟨l, c, a.matched c⟩
  · exact fun _ _ h => absurd h (Nat.not_lt_zero _)
  · exact fun u v hu hv => by simp [(z _ (cell_lt (Nat.lt_of_lt_of_le hu l.2.few) (Nat.lt_of_lt_of_le hv l.2.few))).1]
  · exact fun u v hu hv => by simp [(z _ (cell_lt (Nat.lt_of_lt_of_le hu l.2.few) (Nat.lt_of_lt_of_le hv l.2.few))).2.1]
  · exact fun u v hu hv => by simp [(z _ (cell_lt (Nat.lt_of_lt_of_le hu l.2.few) (Nat.lt_of_lt_of_le hv l.2.few))).2.2]
  · exact fun _ h => absurd h (Nat.not_lt_zero _)

omit good in
theorem line_4_1_1 : Holds B (Listing B s k & Free k r & Is 30 r) ((phases.body.drop 2).take 4) (Searching k r) :=
  leaf (counted_4_1_1 s) (by kept) (by kept)

omit good in
theorem line_4_1_2_1 : Holds B (Listing B s k & Is 42 0) ((search.body.drop 2).take 7) (Least k) :=
  leaf (counted_4_1_2_1 s) (by kept) (by kept)

theorem line_4_1_2_2 : Holds B (Listing B s k & Costs B k k & Searching k r & Least k) ((search.body.drop 9).take 2)
    ((Is 42 0 & Searching k r & Joined k) | (Is 42 1 & Free k r)) :=
  leaf (counted_4_1_2_2 s) (by kept) (by kept)

omit good in
theorem line_4_1_2_3_1 : Holds B (Listing B s k & Joined k) (used.take 6) (Side k) :=
  leaf (counted_4_1_2_3_1 s) (by kept) (by kept)

theorem line_4_1_2_3_2_1 : Holds B (Listing B s k & Costs B k k & Searching k r & Joined k & Around k r & Is 77 1) (walk.body.drop 2)
    ((Is 77 1 & Searching k r & Joined k & Around k r) | (Is 77 0 & (Matched k (r + 1) | Searching k r))) :=
  leaf (counted_4_1_2_3_2_1 s) (by kept) (by kept)

theorem line_4_1_2_3_2 : Holds B (Listing B s k & Costs B k k & Searching k r & Joined k & Side k) (used.drop 6) (Matched k (r + 1) | Searching k r) := by
  let I : State → Prop := (Listing B s k & Costs B k k) & ((Is 77 1 & Searching k r & Joined k & Around k r) | (Is 77 0 & (Matched k (r + 1) | Searching k r)))
  have loop := H_while (b := 77) (cnt := 121) (I := I) (H_weaken (H_frame (R := Listing B s k & Costs B k k) (line_4_1_2_3_2_1 s) (by kept))
    (fun σ ⟨⟨w, h⟩, go⟩ => h.elim (fun ⟨o, h, j, a⟩ => ⟨⟨w.1, w.2, h, j, a, o⟩, w⟩) fun ⟨z, _⟩ => absurd z go) fun σ ⟨h, w⟩ => ⟨w, h⟩) (by kept)
  have start : Holds B (fun _ => True) ((used.drop 6).take 2) (Is 77 1) := fun σ _ => step_seqs.2 (step_set.2 (step_one.2 (step_set.2 rfl)))
  exact H_weaken (H_seq (H_frame (R := (Listing B s k & Costs B k k) & Searching k r & Joined k & Around k r) start (by kept))
    (H_weaken (P' := Is 77 1 & (Listing B s k & Costs B k k) & Searching k r & Joined k & Around k r) loop (fun σ ⟨o, w, h⟩ => ⟨w, .inl ⟨o, h⟩⟩) fun _ h => h))
    (fun σ ⟨l, c, h, j, d⟩ => ⟨trivial, ⟨l, c⟩, h, j, d.around h j⟩) fun σ ⟨⟨_, h⟩, z⟩ => h.elim (fun ⟨o, _⟩ => absurd (o.symm.trans z) (by free)) (·.2)

theorem line_4_1_2_3 : Holds B (Listing B s k & Costs B k k & ((Is 42 0 & Searching k r & Joined k) | (Is 42 1 & Free k r))) ((search.body.drop 11).take 1)
    ((Is 42 0 & (Matched k (r + 1) | Searching k r)) | (Is 42 1 & Free k r)) := by
  have cond (σ : State) : (Val.op .ltu (.var 42) (.num 1)).val B σ = if σ.var 42 < 1 then 1 else 0 := op_ltu
  refine H_if (H_weaken (H_seq (H_frame (R := Listing B s k & Costs B k k & Is 42 0 & Searching k r & Joined k) (line_4_1_2_3_1 s) (by kept))
    (H_weaken (H_frame (R := Is 42 0) (line_4_1_2_3_2 s) (by kept)) (fun σ ⟨d, l, c, o, s, j⟩ => ⟨⟨l, c, s, j, d⟩, o⟩) fun _ h => h))
    (fun σ ⟨⟨l, c, h⟩, z⟩ => ?_) fun σ ⟨h, o⟩ => .inl ⟨o, h⟩) fun σ ⟨_, _, h⟩ z => ?_
  · rw [cond, yes] at z
    exact h.elim (fun ⟨o, s, j⟩ => ⟨⟨l, j⟩, l, c, o, s, j⟩) fun ⟨o, _⟩ => absurd z (by rw [show σ.var 42 = 1 from o]; free)
  · rw [cond, no] at z
    exact h.elim (fun ⟨o, _⟩ => absurd (show σ.var 42 < 1 by rw [show σ.var 42 = 0 from o]; free) z) .inr

omit good in
theorem Free.own {σ : State} (h : Free k r σ) : σ.word 11 r = r := by
  obtain ⟨low, _, _, r', e, _, _, H⟩ := h
  rw [← e, ← dest_low low r', H.base.own]

omit good in
theorem Matched.other {σ : State} (h : Matched k (r + 1) σ) (l : r < k) : σ.word 11 r ≠ r := fun e => h.2.2.2 ⟨r, l⟩ (Nat.lt_succ_self _) (dest_eq e)

omit good in
/-- If `r` has a partner already, there is nothing to do for it. -/
theorem Matched.next {σ : State} (h : Matched k r σ) (l : r < k) (other : σ.word 11 r ≠ r) : Matched k (r + 1) σ := by
  obtain ⟨low, rows, ⟨Y, R⟩, moved⟩ := h
  refine ⟨low, rows, ⟨Y, R.more (Nat.mul_le_mul_right _ (Nat.le_succ _))⟩, fun v lt e => ?_⟩
  by_cases q : v.val < r
  · exact moved v q e
  · have : v = ⟨r, l⟩ := Fin.ext (by show v.val = r; fit)
    subst this; exact other (by have := dest_low low ⟨r, l⟩; rw [e] at this; exact this.symm)

omit good in
/-- The condition of the loop in line 4.1.2. -/
theorem going : Holds B (fun _ => True) (search.body.drop 12) fun σ => σ.var 123 = if σ.word 11 (σ.var 30) = σ.var 30 ∧ σ.var 42 < 1 then 1 else 0 := fun σ _ =>
  step_seqs.2 (step_known.2 fun _ => step_one.2 (step_set.2 (by simp only [Val.val, op_and, op_xor, op_ltu, is_same, both]; rfl)))

omit good in
/-- The condition of the loop in line 4.1. -/
theorem lonely : Holds B (fun _ => True) (phases.body.drop 11) fun σ => σ.var 125 = if σ.word 11 (σ.var 30) = σ.var 30 then 1 else 0 := fun σ _ =>
  step_seqs.2 (step_known.2 fun _ => step_one.2 (step_set.2 (by simp only [Val.val, op_xor, op_ltu, is_same]; rfl)))

theorem line_4_1_2 : Holds B (Listing B s k & Costs B k k & Searching k r & Is 30 r & Below r k) ((phases.body.drop 6).take 5) (Matched k (r + 1) | Free k r) := by
  let K : State → Prop := Listing B s k & Costs B k k & Is 30 r & Below r k
  let I : State → Prop := K & ((Is 42 0 & Searching k r) | (Is 123 0 & (Matched k (r + 1) | Free k r)))
  have turn : Holds B (fun σ => I σ ∧ σ.var 123 ≠ 0) (search.body.drop 2) I := by
    refine H_weaken (P := (Listing B s k & Is 42 0) & K & Searching k r) (H_seq (p := (search.body.drop 2).take 7) (H_frame (line_4_1_2_1 s) (by kept))
      (H_seq (p := (search.body.drop 9).take 2) (H_weaken (H_frame (R := K) (line_4_1_2_2 s) (by kept)) (fun σ ⟨m, w, h⟩ => ⟨⟨w.1, w.2.1, h, m⟩, w⟩) fun _ h => h)
        (H_seq (p := (search.body.drop 11).take 1) (H_weaken (H_frame (R := K) (line_4_1_2_3 s) (by kept)) (fun σ ⟨h, w⟩ => ⟨⟨w.1, w.2.1, h⟩, w⟩) fun _ h => h)
          (H_weaken (H_frame (R := ((Is 42 0 & (Matched k (r + 1) | Searching k r)) | (Is 42 1 & Free k r)) & K) going (by kept)) (fun _ h => ⟨trivial, h⟩) fun σ ⟨v, h, w⟩ => ⟨w, ?_⟩))))
      (fun σ ⟨⟨w, h⟩, go⟩ => h.elim (fun ⟨o, h⟩ => ⟨⟨w.1, o⟩, w, h⟩) fun ⟨z, _⟩ => absurd z go) fun _ h => h
    have v : σ.var 123 = _ := v
    rw [show σ.var 30 = r from w.2.2.1] at v
    rcases h with ⟨o, h | h⟩ | ⟨o, h⟩
    · exact .inr ⟨v.trans (if_neg fun h' => h.other w.2.2.2 h'.1), .inl h⟩
    · exact .inl ⟨o, h⟩
    · exact .inr ⟨v.trans (if_neg fun h' => absurd h'.2 (by rw [show σ.var 42 = 1 from o]; free)), .inr h⟩
  have start : Holds B (fun _ => True) ((phases.body.drop 6).take 4) (Is 42 0) := fun σ _ =>
    step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_known.2 fun _ => step_one.2 (step_set.2 rfl))))))
  exact H_weaken (H_seq (H_frame (R := K & Searching k r) start (by kept)) (H_weaken (P' := Is 42 0 & K & Searching k r) (H_while turn (by kept)) (fun σ ⟨o, w, h⟩ => ⟨w, .inl ⟨o, h⟩⟩) fun _ h => h))
    (fun σ ⟨l, c, h, v, b⟩ => ⟨trivial, ⟨l, c, v, b⟩, h⟩) fun σ ⟨⟨w, h⟩, z⟩ => h.elim (fun ⟨_, h⟩ => .inr h.free) (·.2)

theorem line_4_1 : Holds B (Listing B s k & Costs B k k & Matched k r & Is 30 r & Below r k) stages.body (Matched k (r + 1)) := by
  let K : State → Prop := Listing B s k & Costs B k k & Is 30 r & Below r k
  let I : State → Prop := K & ((Is 125 1 & Free k r) | (Is 125 0 & Matched k (r + 1)))
  have turn : Holds B (fun σ => I σ ∧ σ.var 125 ≠ 0) (phases.body.drop 2) I := by
    refine H_weaken (P := (Listing B s k & Free k r & Is 30 r) & K) (H_seq (p := (phases.body.drop 2).take 4) (H_frame (line_4_1_1 s) (by kept))
      (H_seq (p := (phases.body.drop 6).take 5) (H_weaken (H_frame (R := K) (line_4_1_2 s) (by kept)) (fun σ ⟨h, w⟩ => ⟨⟨w.1, w.2.1, h, w.2.2⟩, w⟩) fun _ h => h)
        (H_weaken (H_frame (R := (Matched k (r + 1) | Free k r) & K) lonely (by kept)) (fun _ h => ⟨trivial, h⟩) fun σ ⟨v, h, w⟩ => ⟨w, ?_⟩)))
      (fun σ ⟨⟨w, h⟩, go⟩ => h.elim (fun ⟨_, h⟩ => ⟨⟨w.1, h, w.2.2.1⟩, w⟩) fun ⟨z, _⟩ => absurd z go) fun _ h => h
    have v : σ.var 125 = _ := v
    rw [show σ.var 30 = r from w.2.2.1] at v
    exact h.elim (fun h => .inr ⟨v.trans (if_neg (h.other w.2.2.2)), h⟩) fun h => .inl ⟨v.trans (if_pos h.own), h⟩
  have start : Holds B (fun _ => True) (stages.body.take 3) fun σ => σ.var 125 = if σ.word 11 (σ.var 30) = σ.var 30 then 1 else 0 := fun σ _ =>
    step_seqs.2 (step_set.2 (step_seqs.2 (step_check_if.2 ⟨nofun, fun _ => step_one.2 (step_set.2 (by simp only [Val.val, op_xor, op_ltu, is_same]; rfl))⟩)))
  refine H_weaken (H_seq (H_frame (R := K & Matched k r) start (by kept)) (H_weaken (P' := (fun σ => σ.var 125 = if σ.word 11 (σ.var 30) = σ.var 30 then 1 else 0) & K & Matched k r)
    (H_while turn (by kept)) (fun σ ⟨v, w, h⟩ => ⟨w, ?_⟩) fun _ h => h)) (fun σ ⟨l, c, h, v, b⟩ => ⟨trivial, ⟨l, c, v, b⟩, h⟩) fun σ ⟨⟨w, h⟩, z⟩ => ?_
  · have v : σ.var 125 = _ := v
    rw [show σ.var 30 = r from w.2.2.1] at v
    by_cases own : σ.word 11 r = r
    · exact .inl ⟨v.trans (if_pos own), h.free w.2.2.2 own⟩
    · exact .inr ⟨v.trans (if_neg own), h.next w.2.2.2 own⟩
  · exact h.elim (fun ⟨o, _⟩ => absurd (o.symm.trans z) (by free)) (·.2)

theorem line_4 : Holds B (Listing B s k & Costs B k k & Matched k 0) part_4 (Listing B s k & Costs B k k & Matched k k) :=
  H_for (I := fun r => Listing B s k & Costs B k k & Matched k r) (fun r => H_weaken (H_frame (R := Listing B s k & Costs B k k) (line_4_1 s) (by kept))
    (fun σ ⟨⟨l, c, m⟩, v, b⟩ => ⟨⟨l, c, m, v, b⟩, l, c⟩) fun σ ⟨m, l, c⟩ => ⟨l, c, m⟩) (fun σ ⟨l, _⟩ => ⟨l.1, l.2.few⟩) fun _ => by kept

theorem line_5 (suits : Suits B) (small : s < 2 ^ B.detectors) : Holds B (Listing B s k & Costs B k k & Matched k k) part_5 (Lightest B s) := fun σ i =>
  wlp_mono (fun _ h => h.1) (counted_5 (sure := false) s suits small nofun σ i nofun)

/-- **The derivation**, of the lines 1 to 5. -/
theorem derivation (suits : Suits B) (small : s < 2 ^ B.detectors) : Holds B (Given s) cmd.body (Lightest B s) :=
  H_seq (line_1 s suits) (H_seq (line_2 s suits) (H_some fun _ => H_seq (line_3 s suits) (H_seq (line_4 s) (line_5 s suits small))))

end DecoderProof.IR.Named.Blossom
