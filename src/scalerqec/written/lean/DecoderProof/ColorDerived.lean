import DecoderProof.ColorSays
/-!
# The decoder for color codes: the derivation, line by line

As in `BlossomDerived.lean`: the theorem `line_4_2` is the line 4.2 of the derivation that Python prints from this file.  The line 4.2.2 is a whole matching, which is
the text of `blossom()` with other names: its own lines are those of `Blossom.derivation`.  `derivation` is the whole program.
-/
namespace DecoderProof.IR.Named.Color
variable [Limits]
open Net
open Blossom (Holds H_seq H_weaken H_some H_frame Keep Also Is Below)
local infixr:35 " & " => Blossom.Also

variable {B : Board}

omit [Limits] in
/-- **H-for** for `for x < n`, where `n` does not change. -/
theorem H_times {x n : Nat} {c : Val} {p : List Cmd} {I : Nat → State → Prop} (val : ∀ τ, c.val B τ = n) (word : n < 4294967296)
    (turn : ∀ i, Blossom.Holds B (I i & Is x i & Below i n) p (I (i + 1))) (keep : ∀ i, Keep [.turns, .var x] (I i)) (fix : Name.var x ∉ (seqs p).writes := by free) :
    Blossom.Holds B (I 0) [.set x (.num 0), .loop (.op .ltu (.var x) c) (seqs (p ++ [.set x (.op .add (.var x) (.num 1))]))] (I n) := by
  intro σ i
  have put (τ : State) (v : Nat) : But [.turns, .var x] τ (τ.set x v) := ⟨fun y o => if_neg fun e => o (by simp [e]), fun _ _ => rfl, fun _ _ => rfl, rfl, fun o => absurd (.head _) o⟩
  have spent (τ : State) (t : Nat) : But [.turns, .var x] τ { τ with turns := t } := ⟨fun _ _ => rfl, fun _ _ => rfl, fun _ _ => rfl, rfl, fun o => absurd (.head _) o⟩
  refine step_seqs.2 (step_set.2 (step_one.2 (times (sure := false) I 0 val (if_pos rfl) (keep 0 σ _ (put σ 0) i) nofun (fun j τ lt _ eq inv _ => ?_) (fun _ _ h _ => h)
    fun j τ t h => keep j τ _ (spent τ t) h)))
  refine wlp_seqs.2 (wlp_mono (fun υ ⟨h, same⟩ => step_one.2 (step_set.2 ⟨?_, keep _ υ _ (put υ _) h, nofun⟩)) (wlp_frame (turn j τ ⟨inv, eq, lt⟩)))
  show (if x = x then Op.eval .add (υ.var x) 1 else _) = _
  rw [if_pos rfl, op_add, same.var x fix, eq]
  exact Nat.mod_eq_of_lt (by rw [show size = 4294967296 from rfl]; have lt : j < n := lt; omega)

variable [good : B.Good] (s : Nat) {a l t : Nat}

/-! ## The lines -/

theorem line_1 (suits : Suits B) : Blossom.Holds B (Begins s) (cmd.body.take 2) (Drawn B s) := fun σ ⟨b, dark, free⟩ =>
  step_seqs.2 (step_set.2 (step_one.2 (Named.part (sure := false) (need := B.graph.length * 3) (Blossom.Ends B) (fun _ _ h => h)
    (fun n hn => Blossom.ends_right suits rfl hn fun τ _ w l => ⟨w, l⟩) nofun fun τ same ends _ =>
      ⟨⟨(same.bit 0 (by free)).trans b, fun v => (congrFun (same.bit 15 (by free)) v).trans (dark v), fun v => (congrFun (same.bit 17 (by free)) v).trans (free v)⟩, ends⟩)))

theorem line_2 (suits : Suits B) : Blossom.Holds B (Drawn B s) ((cmd.body.drop 2).take 4) (Ready B (stands s B.detectors) & Inside B) := fun σ ⟨⟨b, dark, free⟩, ends⟩ =>
  step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_one.2 (spots_right (sure := false) suits rfl rfl rfl nofun fun τ same all _ => by
    refine ⟨⟨funext fun v => ?_, fun e he => ?_⟩, fun v _ => (congrFun (same.bit 15 (by free)) v).trans (dark v)⟩
    · rw [stands_bit]
      refine (all v).trans ?_
      show (if v < B.detectors then (σ.bit 0 (v / 8) && _) else σ.bit 17 v) = _
      by_cases q : v < B.detectors
      · rw [if_pos q, decide_eq_true q, Bool.true_and, b]; rfl
      · rw [if_neg q, decide_eq_false q, Bool.false_and]; exact free v
    · rw [same.word 1 (by free), same.word 2 (by free)]; exact ends e he)))))))

theorem line_3 : Blossom.Holds B (Ready B s & Inside B) ((cmd.body.drop 6).take 2) (Ready B s & Inside B & Best B s 0) := fun _ ⟨r, i⟩ =>
  step_seqs.2 (step_set.2 (step_one.2 (step_set.2 ⟨r, i, .inl ⟨rfl, rfl⟩⟩)))

theorem line_4_1 (suits : Suits B) : Blossom.Holds B (Inside B & Best B s a) (colors.body.take 2) (Layers B s a 0) := fun σ ⟨i, best⟩ =>
  step_seqs.2 (step_set.2 (step_one.2 (wipe_right (sure := false) suits rfl nofun fun τ same clean _ => .inl ⟨by decide, by
    refine ⟨fun v hv => (congrFun (same.bit 15 (by free)) v).trans (i v hv), .inl ⟨rfl, clean⟩, ?_⟩
    rw [same.var 13 (by free), same.var 14 (by free)]; exact best⟩)))

theorem line_4_2_1 (suits : Suits B) : Blossom.Holds B (Ready B s & Is 15 a & Below a 3 & Is 19 l & Below l 2 & Layers B s a l) nodes
    fun σ => ∃ t, (Due B s a l t & Fired t & Layers B s a l) σ := fun σ ⟨r, va, ha, vl, hl, at'⟩ => by
  obtain ⟨beyond, used, best⟩ := (at'.resolve_right fun h => absurd h.1 (Nat.ne_of_lt hl)).2
  refine wlp_mono (fun τ ⟨⟨given, _⟩, same⟩ => ⟨_, rfl, given, .inl ⟨hl, fun v hv => ?_, ?_, ?_⟩⟩) (wlp_frame (nodes_right (sure := false) suits hl ha σ ⟨vl, va, r.1, beyond⟩ nofun))
  · show (inner.sees τ).bit 0 v = _
    rw [given.1]; exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (Nat.xor_lt_two_pow part_low pairs_low) (Nat.pow_le_pow_right (by decide) hv))
  · rw [same.bit 16 (by free)]; exact used
  · rw [same.var 13 (by free), same.var 14 (by free)]; exact best

theorem line_4_2_2 (suits : Suits B) : Blossom.Holds B (Ready B s & Fired t) matching (Paired B t) := fun σ ⟨r, given⟩ =>
  wlp_mono (fun _ ⟨⟨k, _, h⟩, _⟩ => ⟨k, h⟩) (matching_right (sure := false) (K := 0) suits rfl (Nat.zero_le _) nofun σ ⟨given, r.2⟩ nofun)

theorem line_4_2_3_1 (suits : Suits B) : Blossom.Holds B (Ready B s & Due B s a 0 t & Paired B t & Layers B s a 0) first (Layers B s a 1) := fun σ ⟨r, due, ⟨k, matched⟩, at'⟩ => by
  obtain ⟨beyond, used, best⟩ := (at'.resolve_right fun h => absurd h.1 (by decide)).2
  have none := (used.resolve_right fun h => absurd h.1 (by decide)).2
  have due : part B 0 a s ^^^ pairs B (σ.bit 16) = t := due
  have small : t < 2 ^ B.detectors := due ▸ Nat.xor_lt_two_pow part_low pairs_low
  have run := wlp_frame (first_right (sure := false) (k := k) suits small nofun σ ⟨matched, r.2, none⟩ nofun)
  refine wlp_mono (fun τ ⟨⟨light, _⟩, same⟩ => .inl ⟨by decide, ?_, .inr ⟨rfl, ?_⟩, ?_⟩) run
  · show ∀ v, B.detectors ≤ v → τ.bit 15 v = false
    rw [same.bit 15 (by free)]; exact beyond
  · rw [pairs_none none, Nat.xor_zero] at due; rw [due]; exact light
  · rw [same.var 13 (by free), same.var 14 (by free)]; exact best

theorem line_4_2_3_2 (suits : Suits B) : Blossom.Holds B (Due B s a 1 t & Paired B t & Layers B s a 1) second (Layers B s a 2) := fun σ ⟨due, ⟨k, matched⟩, at'⟩ => by
  obtain ⟨beyond, used, best⟩ := (at'.resolve_right fun h => absurd h.1 (by decide)).2
  have first := (used.resolve_left fun h => absurd h.1 (by decide)).2
  have due : part B 1 a s ^^^ pairs B (σ.bit 16) = t := due
  have small : t < 2 ^ B.detectors := due ▸ Nat.xor_lt_two_pow part_low pairs_low
  have run := wlp_frame (second_right (sure := false) (k := k) suits small nofun σ ⟨matched, rfl, rfl⟩ nofun)
  refine wlp_mono (fun τ ⟨⟨⟨V, light, few, e5, e6⟩, _⟩, same⟩ => .inr ⟨rfl, ?_, ?_⟩) run
  · show ∀ v, B.detectors ≤ v → τ.bit 15 v = false
    rw [same.bit 15 (by free)]; exact beyond
  · rw [e5, e6]
    refine Chosen.next (best.imp (·.1) id) ⟨first, by rw [due]; exact light⟩ fun z => ?_
    rcases best with ⟨_, w⟩ | ⟨_, _, _, i, hi, _⟩
    · rw [w]; exact few
    · omega

omit good [Limits] in
/-- **H-if**, with both cases. -/
theorem H_either {P Q : State → Prop} {v : Val} {p q : List Cmd} (yes : Blossom.Holds B (fun σ => P σ ∧ v.val B σ ≠ 0) p Q) (no : Blossom.Holds B (fun σ => P σ ∧ v.val B σ = 0) q Q) :
    Blossom.Holds B P [.ite v (seqs p) (seqs q)] Q := fun σ i => step_one.2 (step_ite.2 ⟨fun h => yes σ ⟨i, h⟩, fun h => no σ ⟨i, h⟩⟩)

theorem line_4_2_3 (suits : Suits B) : Blossom.Holds B (Ready B s & Is 19 l & Below l 2 & Due B s a l t & Paired B t & Layers B s a l) ((layers.body.drop (nodes ++ matching).length).take 1)
    (Layers B s a (l + 1)) := by
  have cond (σ : State) (vl : σ.var 19 = l) : (Val.op .ltu (.var 19) (.num 1)).val B σ = if l < 1 then 1 else 0 := by
    show (if σ.var 19 < 1 then 1 else 0) = _; rw [vl]
  refine H_either (H_weaken (P := fun σ => l = 0 ∧ (Ready B s & Due B s a 0 t & Paired B t & Layers B s a 0) σ) (Q := fun σ => l = 0 ∧ Layers B s a 1 σ)
      (fun σ ⟨z, h⟩ => wlp_mono (fun _ h => ⟨z, h⟩) (line_4_2_3_1 s suits σ h)) (fun σ ⟨⟨r, vl, _, due, p, at'⟩, go⟩ => ?_) fun σ ⟨z, h⟩ => by rw [z]; exact h)
    (H_weaken (P := fun σ => l = 1 ∧ (Due B s a 1 t & Paired B t & Layers B s a 1) σ) (Q := fun σ => l = 1 ∧ Layers B s a 2 σ)
      (fun σ ⟨z, h⟩ => wlp_mono (fun _ h => ⟨z, h⟩) (line_4_2_3_2 s suits σ h)) (fun σ ⟨⟨r, vl, hl, due, p, at'⟩, go⟩ => ?_) fun σ ⟨z, h⟩ => by rw [z]; exact h)
  · rw [cond σ vl, yes] at go
    obtain rfl : l = 0 := by omega
    exact ⟨rfl, r, due, p, at'⟩
  · rw [cond σ vl, no] at go
    have hl : l < 2 := hl
    obtain rfl : l = 1 := by omega
    exact ⟨rfl, due, p, at'⟩

theorem line_4_2 (suits : Suits B) : Blossom.Holds B (Ready B s & Is 15 a & Below a 3 & Layers B s a 0) ((colors.body.drop 2).take 2) (Layers B s a 2) := by
  have turn (l : Nat) : Blossom.Holds B (((Ready B s & Is 15 a & Below a 3) & Layers B s a l) & Is 19 l & Below l 2) (nodes ++ matching ++ (layers.body.drop (nodes ++ matching).length).take 1)
      ((Ready B s & Is 15 a & Below a 3) & Layers B s a (l + 1)) := by
    let K : State → Prop := (Ready B s & Is 15 a & Below a 3) & Is 19 l & Below l 2
    refine H_seq (R := fun σ => ∃ t, (Paired B t & (Due B s a l t & Layers B s a l) & K) σ)
      (H_seq (R := fun σ => ∃ t, ((Due B s a l t & Fired t & Layers B s a l) & K) σ) ?_ (H_some fun t => ?_)) (H_some fun t => ?_)
    · exact H_weaken (H_frame (R := K) (line_4_2_1 s suits) (by stays)) (fun σ ⟨⟨⟨r, v, b⟩, i⟩, w, c⟩ => ⟨⟨r, v, b, w, c, i⟩, ⟨r, v, b⟩, w, c⟩) fun σ ⟨⟨t, h⟩, k⟩ => ⟨t, h, k⟩
    · exact H_weaken (H_frame (R := (Due B s a l t & Layers B s a l) & K) (line_4_2_2 s suits (t := t)) (by stays)) (fun σ ⟨⟨d, f, i⟩, k⟩ => ⟨⟨k.1.1, f⟩, ⟨d, i⟩, k⟩) fun σ h => ⟨t, h⟩
    · exact H_weaken (H_frame (R := Ready B s & Is 15 a & Below a 3) (line_4_2_3 s suits (t := t)) (by stays))
        (fun σ ⟨p, ⟨d, i⟩, ⟨k, w, c⟩⟩ => ⟨⟨k.1, w, c, d, p, i⟩, k⟩) fun σ ⟨i, k⟩ => ⟨k, i⟩
  exact H_weaken (H_times (x := 19) (n := 2) (I := fun l => (Ready B s & Is 15 a & Below a 3) & Layers B s a l) (fun _ => rfl) (by decide) turn (fun _ => by stays))
    (fun σ ⟨r, v, b, i⟩ => ⟨⟨r, v, b⟩, i⟩) fun σ h => h.2

theorem line_4 (suits : Suits B) : Blossom.Holds B (Ready B s & Inside B & Best B s 0) ((cmd.body.drop 8).take 2) (Best B s 3) := by
  have turn (a : Nat) : Blossom.Holds B ((Ready B s & Inside B & Best B s a) & Is 15 a & Below a 3) (colors.body.take 2 ++ (colors.body.drop 2).take 2) (Ready B s & Inside B & Best B s (a + 1)) :=
    H_weaken (H_seq (H_frame (R := Ready B s & Is 15 a & Below a 3) (line_4_1 s suits) (by stays))
      (H_weaken (H_frame (R := Ready B s) (line_4_2 s suits) (by stays)) (fun σ ⟨i, r, v, b⟩ => ⟨⟨r, v, b, i⟩, r⟩) fun _ h => h))
      (fun σ ⟨⟨r, i, b⟩, v, lt⟩ => ⟨⟨i, b⟩, r, v, lt⟩) fun σ ⟨i, r⟩ => by
        obtain ⟨_, beyond, best⟩ := i.resolve_left fun h => absurd h.1 (by decide)
        exact ⟨r, beyond, .inr best⟩
  exact H_weaken (H_times (x := 15) (n := 3) (I := fun a => Ready B s & Inside B & Best B s a) (fun _ => rfl) (by decide) turn (fun _ => by stays)) (fun _ h => h) fun _ h => h.2.2

omit good in
theorem line_5 : Blossom.Holds B (Best B s 3) (cmd.body.drop 10) (Answer B s) := fun σ best =>
  step_one.2 (step_set.2 ⟨_, best.resolve_left fun h => absurd h.1 (by decide)⟩)

/-- **The derivation**, of the lines 1 to 5: with `N` for the nodes of the detectors in `s`. -/
theorem derivation (suits : Suits B) : Blossom.Holds B (Begins s) cmd.body (Answer B (stands s B.detectors)) :=
  H_seq (p := cmd.body.take 2) (line_1 s suits) (H_seq (p := (cmd.body.drop 2).take 4) (line_2 s suits) (H_seq (p := (cmd.body.drop 6).take 2) (line_3 _)
    (H_seq (p := (cmd.body.drop 8).take 2) (line_4 _ suits) (line_5 _))))

end DecoderProof.IR.Named.Color
