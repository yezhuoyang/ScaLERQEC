import DecoderProof.Checker
set_option linter.unusedSimpArgs false
namespace DecoderProof.Checker
open IR

/-- Where the tables are, and how long they are. -/
structure Places where
  n : Nat
  m : Nat
  table : Nat
  lists : Nat
  fired : Nat
  height : Nat
  rooms : Nat
  words : Nat
  long : Nat
  size : Nat

/-- The tables are in this order and do not overlap. -/
structure Places.Ok (T : Places) : Prop where
  fired : 7 < T.fired
  height : T.fired + T.n < T.height
  rooms : T.height + T.n + 1 = T.rooms
  words : T.rooms + T.m = T.words
  size : T.words + T.long ≤ T.size
  small : T.size < 1073741824

/-- What does not change while the hills are read. -/
structure Frame (T : Places) (M : Nat → Nat) (t : State) : Prop where
  room : t.room = T.size
  n : t.var 16 = T.n
  fired : t.var 17 = T.fired
  height : t.var 18 = T.height
  table : t.var 19 = T.table
  lists : t.var 20 = T.lists
  same : ∀ a, a < T.height ∨ T.words ≤ a → t.mem a = M a

/-- The other variables have the values that they had. -/
def Keeps (l : List Nat) (t t' : State) : Prop := ∀ x, x ∉ l → t'.var x = t.var x

theorem Keeps.refl (l : List Nat) (t : State) : Keeps l t t := fun _ _ => rfl

variable {T : Places} {M : Nat → Nat} {t : State} {s : Nat} {Q : State → Prop}

private theorem toNat_xor (a b : Bool) : a.toNat ^^^ b.toNat = (a ^^ b).toNat := by cases a <;> cases b <;> rfl
private theorem toNat_lt (a : Bool) : a.toNat < 1 ↔ a = false := by cases a <;> decide
private theorem xor_lt {a b : Nat} : a ^^^ b < 1 ↔ a = b := by
  rw [Nat.lt_one_iff]
  constructor
  · intro h
    have : a ^^^ (a ^^^ b) = a := by rw [h, Nat.xor_zero]
    rwa [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor, eq_comm] at this
  · rintro rfl; exact Nat.xor_self a

/-- The frame does not depend on the other variables, nor on the heights and the rooms. -/
theorem Frame.change (h : Frame T M t) {var mem : Nat → Nat} (v : ∀ x, 16 ≤ x → x ≤ 20 → var x = t.var x)
    (w : ∀ a, a < T.height ∨ T.words ≤ a → mem a = M a) : Frame T M ⟨var, mem, T.size⟩ :=
  ⟨rfl, (v 16 (by decide) (by decide)).trans h.n, (v 17 (by decide) (by decide)).trans h.fired,
    (v 18 (by decide) (by decide)).trans h.height, (v 19 (by decide) (by decide)).trans h.table,
    (v 20 (by decide) (by decide)).trans h.lists, w⟩

/-- Variables with other numbers have not been written. -/
macro "unwritten" h:term : tactic => `(tactic| (intro x hx; rw [← $h x hx]; simp at hx; simp [write, hx]))
macro "constants" : tactic => `(tactic| (intro x _ _; simp only [write]; repeat rw [if_neg (by omega)]))

theorem raise_wp (ok : T.Ok) (words : ∀ a, M a < size) (fr : Frame T M t) {q c top : Nat} (hq : t.var 0 = q) (hc : t.var 3 = c)
    (ht : t.var 4 = top) (h5 : t.var 5 = 0) (above : T.words ≤ q) (inside : q + 2 * c ≤ T.words + T.long)
    (zero : ∀ a < T.n, t.mem (T.height + a) = 0) (bits : ∀ a < T.n, M (T.fired + a) = (s.testBit a).toNat)
    (h : ∀ t', Frame T M t' → Keeps [0, 5, 6, 7, 8, 12] t t' → t'.var 0 = q + 2 * c →
      (∀ a, a < T.height ∨ T.height + T.n ≤ a → t'.mem a = t.mem a) →
      t'.var 5 = (par T.n fun a => s.testBit a && decide (0 < t'.mem (T.height + a))).toNat →
      (∀ a < T.n, t'.mem (T.height + a) ≤ top ∧
        (s.testBit a = true → t'.mem (T.height + a) = 0 ∨ t'.mem (T.height + a) = top) ∧
        (t'.mem (T.height + a) ≠ 0 → ∃ j < c, M (q + 2 * j) = a)) →
      (∀ j < c, M (q + 2 * j) < T.n) → Q t') :
    wp raise Q t := by
  obtain ⟨_, _, _, _, _, _⟩ := ok
  unfold raise
  refine ⟨trivial, wp_loop (fun k t' => Frame T M t' ∧ Keeps [0, 5, 6, 7, 8, 12] t t' ∧ k ≤ c ∧ t'.var 6 = k ∧
      t'.var 0 = q + 2 * (c - k) ∧ (∀ a, a < T.height ∨ T.height + T.n ≤ a → t'.mem a = t.mem a) ∧
      t'.var 5 = (par T.n fun a => s.testBit a && decide (0 < t'.mem (T.height + a))).toNat ∧
      (∀ a < T.n, t'.mem (T.height + a) ≤ top ∧
        (s.testBit a = true → t'.mem (T.height + a) = 0 ∨ t'.mem (T.height + a) = top) ∧
        (t'.mem (T.height + a) ≠ 0 → ∃ j < c - k, M (q + 2 * j) = a)) ∧
      (∀ j < c - k, M (q + 2 * j) < T.n)) (n := c) ?_ ?_ ?_⟩
  · refine ⟨⟨fr.room, fr.n, fr.fired, fr.height, fr.table, fr.lists, fr.same⟩, ?_, Nat.le_refl _, hc, ?_, fun a _ => rfl, ?_, ?_, ?_⟩
    · intro x hx; simp only [write]; split
      · subst_vars; simp at hx
      · rfl
    · simp [write, hq]
    · refine Eq.trans (by simp [write, name, h5]) (congrArg Bool.toNat (par_none fun a ha => ?_)).symm
      rw [show ({ t with var := _ } : State).mem = t.mem from rfl, zero a ha]; simp
    · intro a ha; rw [show ({ t with var := _ } : State).mem = t.mem from rfl, zero a ha]; simp
    · intro j hj; omega
  · rintro k t' ⟨fr', kp, le, hi, hp, other, hodd, each, small⟩
    have hn := fr'.n; have hf := fr'.fired; have hh := fr'.height; have hr := fr'.room
    have h4 : t'.var 4 = top := by rw [kp 4 (by decide), ht]
    have a0 : t'.mem (q + 2 * (c - (k + 1))) = M (q + 2 * (c - (k + 1))) := fr'.same _ (by omega)
    have a1 : t'.mem (q + 2 * (c - (k + 1)) + 1) = M (q + 2 * (c - (k + 1)) + 1) := fr'.same _ (by omega)
    have w0 := words (q + 2 * (c - (k + 1)))
    have w1 := words (q + 2 * (c - (k + 1)) + 1)
    generalize hv' : M (q + 2 * (c - (k + 1))) = v at *
    generalize M (q + 2 * (c - (k + 1)) + 1) = z at *
    unfold size at w0 w1
    walk [hi, hp, hn, hf, hh, hr, h4, a0, a1]
    refine ⟨by omega, by omega, by omega, fun hv hz htop => ?_⟩
    have a2 : t'.mem (T.fired + v) = (s.testBit v).toNat := by rw [fr'.same _ (by omega), bits v hv]
    walk [hi, hp, hn, hf, hh, hr, h4, a0, a1, a2, toNat_lt, xor_lt]
    refine ⟨by omega, fun h0 => ⟨by omega, fun hs => ⟨by omega, ?_, ?_, by omega, by omega, by omega, ?_, ?_, ?_, ?_⟩⟩⟩
    · refine fr'.change (by constants) fun a ha => ?_
      simp only [write]; rw [if_neg (by omega)]; exact fr'.same a ha
    · unwritten kp
    · intro a ha; rw [if_neg (by omega)]; exact other a ha
    · rw [hodd, toNat_xor]
      congr 1
      rw [par_put hv (f := fun a => s.testBit a && decide (0 < t'.mem (T.height + a)))
        (g := fun a => s.testBit a && decide (0 < if T.height + a = T.height + v then z else t'.mem (T.height + a)))]
      · simp only [if_true]
        rw [show t'.mem (T.height + v) = 0 by omega, decide_eq_true (show 0 < z by omega)]
        simp
      · intro a _ ne; rw [if_neg (by omega)]
    · intro a ha
      by_cases e : a = v
      · subst e
        simp only [if_true]
        exact ⟨by omega, fun b => .inr (hs.resolve_left (by rw [b]; simp)), fun _ => ⟨c - (k + 1), by omega, hv'⟩⟩
      · rw [if_neg (by omega)]
        obtain ⟨u, w, l⟩ := each a ha
        refine ⟨u, w, fun ne => ?_⟩
        obtain ⟨j, hj, e⟩ := l ne
        exact ⟨j, by omega, e⟩
    · intro j hj
      by_cases e : j = c - (k + 1)
      · subst e; rw [hv']; exact hv
      · exact small j (by omega)
  · rintro t' ⟨fr', kp, _, hi, hp, other, hodd, each, small⟩
    exact ⟨trivial, hi, h t' fr' kp hp other hodd each small⟩

/-- The lists of edges at each detector are inside of the tables. -/
structure Lists (T : Places) (M : Nat → Nat) : Prop where
  low : T.lists + 2 * T.n ≤ T.fired
  long : ∀ a < T.n, M (T.lists + 2 * a) + 2 * M (T.lists + 2 * a + 1) ≤ T.fired
  other : ∀ a < T.n, ∀ j < M (T.lists + 2 * a + 1), M (M (T.lists + 2 * a) + 2 * j) ≤ T.n
  room : ∀ a < T.n, ∀ j < M (T.lists + 2 * a + 1), ∃ e < T.m, M (M (T.lists + 2 * a) + 2 * j + 1) = T.rooms + e
  after : ∀ a < T.n, T.lists ≤ M (T.lists + 2 * a)

theorem around_wp (ok : T.Ok) (fr : Frame T M t) {A c z : Nat} (h9 : t.var 9 = A) (h10 : t.var 10 = c) (h8 : t.var 8 = z)
    (long : A + 2 * c ≤ T.fired) (other : ∀ j < c, M (A + 2 * j) ≤ T.n)
    (room : ∀ j < c, ∃ e < T.m, M (A + 2 * j + 1) = T.rooms + e) (high : z < size) (words : ∀ a, t.mem a < size)
    (h : ∀ t', Frame T M t' → Keeps [9, 10, 11, 12, 21] t t' → (∀ a, a < T.rooms → t'.mem a = t.mem a) →
      (∀ e < T.m, t'.mem (T.rooms + e) ≤ t.mem (T.rooms + e)) →
      (∀ j < c, t'.mem (M (A + 2 * j + 1)) + (z - t.mem (T.height + M (A + 2 * j))) ≤ t.mem (M (A + 2 * j + 1))) → Q t') :
    wp around Q t := by
  obtain ⟨_, _, _, _, _, _⟩ := ok
  unfold size at high words
  unfold around
  refine wp_loop (fun k t' => Frame T M t' ∧ Keeps [9, 10, 11, 12, 21] t t' ∧ k ≤ c ∧ t'.var 10 = k ∧ t'.var 9 = A + 2 * (c - k) ∧
      (∀ a, a < T.rooms → t'.mem a = t.mem a) ∧ (∀ e < T.m, t'.mem (T.rooms + e) ≤ t.mem (T.rooms + e)) ∧
      (∀ j < c - k, t'.mem (M (A + 2 * j + 1)) + (z - t.mem (T.height + M (A + 2 * j))) ≤ t.mem (M (A + 2 * j + 1))))
      (n := c) ⟨fr, Keeps.refl _ _, Nat.le_refl _, h10, by omega, fun _ _ => rfl, fun _ _ => Nat.le_refl _, fun _ _ => by omega⟩
      ?_ ?_
  · rintro k t' ⟨fr', kp, le, hj, he, same, less, taken⟩
    have hh := fr'.height; have hr := fr'.room
    have hz : t'.var 8 = z := by rw [kp 8 (by decide), h8]
    have a0 : t'.mem (A + 2 * (c - (k + 1))) = M (A + 2 * (c - (k + 1))) := fr'.same _ (by omega)
    have a1 : t'.mem (A + 2 * (c - (k + 1)) + 1) = M (A + 2 * (c - (k + 1)) + 1) := fr'.same _ (by omega)
    have near := other (c - (k + 1)) (by omega)
    obtain ⟨e, small, a3⟩ := room (c - (k + 1)) (by omega)
    have a2 := same (T.height + M (A + 2 * (c - (k + 1)))) (by omega)
    have new := less e small
    have old := words (T.rooms + e)
    have turn : ∀ j, j < c - k → j < c - (k + 1) ∨ j = c - (k + 1) := fun j hj => by omega
    walk [hj, he, hh, hr, hz, a0, a1, a2, a3]
    refine ⟨by omega, by omega, fun lt => ?_, fun ge => ?_⟩
    · walk [hj, he, hh, hr, hz, a0, a1, a2, a3]
      refine ⟨by omega, by omega, fun enough => ?_⟩
      rw [minus_eq (by omega) (by omega)]
      refine ⟨by omega, ?_, ?_, by omega, by omega, by omega, fun a ha => ?_, fun i hi => ?_, fun j hj => ?_⟩
      · refine fr'.change (by constants) fun a ha => ?_
        simp only [write]; rw [if_neg (by omega)]; exact fr'.same a ha
      · unwritten kp
      · rw [if_neg (by omega)]; exact same a ha
      · have := less i hi
        split
        · rename_i eq; rw [eq]; omega
        · exact this
      · rcases turn j hj with hj | rfl
        · have := taken j hj
          split
          · rename_i eq; rw [eq] at this ⊢; omega
          · exact this
        · rw [a3, if_pos rfl]; omega
    · refine ⟨fr'.change (by constants) fr'.same, ?_, by omega, by omega, by omega, same, less, fun j hj => ?_⟩
      · unwritten kp
      · rcases turn j hj with hj | rfl
        · exact taken j hj
        · rw [a3]; omega
  · rintro t' ⟨fr', kp, _, hj, he, same, less, taken⟩
    exact ⟨trivial, hj, h t' fr' kp same less taken⟩

/-- Edge `e` is in the list of the detector `a`, and `b` is its other end. -/
def Listed (T : Places) (M : Nat → Nat) (a b e : Nat) : Prop :=
  ∃ j < M (T.lists + 2 * a + 1), M (M (T.lists + 2 * a) + 2 * j) = b ∧ M (M (T.lists + 2 * a) + 2 * j + 1) = T.rooms + e

theorem slopes_wp (ok : T.Ok) (ls : Lists T M) (fr : Frame T M t) {q c : Nat} (hq : t.var 0 = q + 2 * c) (hc : t.var 3 = c)
    (above : T.words ≤ q) (inside : q + 2 * c ≤ T.words + T.long) (small : ∀ j < c, M (q + 2 * j) < T.n)
    (words : ∀ a, t.mem a < size)
    (h : ∀ t', Frame T M t' → Keeps [0, 6, 7, 8, 9, 10, 11, 12, 21] t t' → t'.var 0 = q + 2 * c →
      (∀ a, a < T.rooms → t'.mem a = t.mem a) → (∀ e < T.m, t'.mem (T.rooms + e) ≤ t.mem (T.rooms + e)) →
      (∀ j < c, ∀ b e, Listed T M (M (q + 2 * j)) b e →
        t'.mem (T.rooms + e) + (t.mem (T.height + M (q + 2 * j)) - t.mem (T.height + b)) ≤ t.mem (T.rooms + e)) → Q t') :
    wp slopes Q t := by
  have ok' := ok
  obtain ⟨_, _, _, _, _, _⟩ := ok
  have words' := words
  unfold size at words
  unfold slopes
  walk [hq, hc]
  refine wp_loop (fun k t' => Frame T M t' ∧ Keeps [0, 6, 7, 8, 9, 10, 11, 12, 21] t t' ∧ k ≤ c ∧ t'.var 6 = k ∧
      t'.var 0 = q + 2 * (c - k) ∧ (∀ a, a < T.rooms → t'.mem a = t.mem a) ∧
      (∀ e < T.m, t'.mem (T.rooms + e) ≤ t.mem (T.rooms + e)) ∧
      (∀ j < c - k, ∀ b e, Listed T M (M (q + 2 * j)) b e →
        t'.mem (T.rooms + e) + (t.mem (T.height + M (q + 2 * j)) - t.mem (T.height + b)) ≤ t.mem (T.rooms + e)))
      (n := c) ⟨?_, ?_, Nat.le_refl _, ?_, ?_, fun _ _ => rfl, fun _ _ => Nat.le_refl _, fun _ _ => by omega⟩ ?_ ?_
  · rw [fr.room]; exact fr.change (by constants) fr.same
  · unwritten Keeps.refl _ t
  · simp [write]
  · simp only [write]; simp; omega
  · rintro k t' ⟨fr', kp, le, hi, hp, same, less, taken⟩
    have hh := fr'.height; have hr := fr'.room; have hl := fr'.lists
    have a0 : t'.mem (q + 2 * (c - (k + 1))) = M (q + 2 * (c - (k + 1))) := fr'.same _ (by omega)
    have sm := small (c - (k + 1)) (by omega)
    have turn : ∀ j, j < c - k → j < c - (k + 1) ∨ j = c - (k + 1) := fun j hj => by omega
    generalize hv : M (q + 2 * (c - (k + 1))) = v at *
    have low := ls.low
    have a1 := same (T.height + v) (by omega)
    have a2 : t'.mem (T.lists + 2 * v) = M (T.lists + 2 * v) := fr'.same _ (by omega)
    have a3 : t'.mem (T.lists + 2 * v + 1) = M (T.lists + 2 * v + 1) := fr'.same _ (by omega)
    have two : v + v = 2 * v := by omega
    walk [hi, hp, hh, hr, hl, a0, a1, two, a2, a3]
    refine ⟨by omega, by omega, by omega, by omega, by omega, ?_⟩
    refine around_wp (t := ⟨_, t'.mem, T.size⟩) ok' (fr'.change (by constants) fr'.same) (A := M (T.lists + 2 * v))
      (c := M (T.lists + 2 * v + 1)) (z := t.mem (T.height + v)) (by simp [write]) (by simp [write]) (by simp [write])
      (ls.long v sm) (ls.other v sm) (ls.room v sm) (words' _) (fun a => ?_) ?_
    · show t'.mem a < size
      by_cases ha : a < T.rooms
      · rw [same a ha]; exact words' a
      · by_cases hb : a < T.rooms + T.m
        · have := less (a - T.rooms) (by omega)
          rw [show T.rooms + (a - T.rooms) = a by omega] at this
          exact Nat.lt_of_le_of_lt this (words' a)
        · rw [fr'.same a (by omega), ← fr.same a (by omega)]; exact words' a
    · intro u fu ku su lu tu
      have hp' : u.var 0 = q + 2 * (c - (k + 1)) := by rw [ku 0 (by decide)]; simp [write, hp]
      have hi' : u.var 6 = k + 1 := by rw [ku 6 (by decide)]; simp [write, hi]
      walk [hp', hi', fu.room]
      refine ⟨fu.change (by constants) fu.same, ?_, by omega, by omega, by omega, fun a ha => (su a ha).trans (same a ha),
        fun e he => Nat.le_trans (lu e he) (less e he), fun j hj b e hb => ?_⟩
      · intro x hx
        rw [← kp x hx]
        simp at hx
        have := ku x (by simp [hx])
        simp [write, hx] at this ⊢
        exact this
      · rcases turn j hj with hj | rfl
        · have one := taken j hj b e hb
          have : e < T.m := by
            obtain ⟨i, hi, _, he⟩ := hb
            obtain ⟨e', small', he'⟩ := ls.room _ (small j (by omega)) i hi
            omega
          have := lu e this
          exact Nat.le_trans (Nat.add_le_add_right this _) one
        · rw [hv] at hb ⊢
          obtain ⟨i, hi, hb, he⟩ := hb
          have one := tu i hi
          obtain ⟨e', small', he'⟩ := ls.room _ sm i hi
          have hb' := ls.other _ sm i hi
          rw [hb, he] at one
          rw [hb] at hb'
          have e1 : e = e' := by omega
          subst e1
          have := less e small'
          have eq := same (T.height + b) (by omega)
          simp only at one
          omega
  · rintro t' ⟨fr', kp, _, hi, hp, same, less, taken⟩
    exact ⟨trivial, hi, h t' fr' kp hp same less taken⟩

theorem lower_wp (ok : T.Ok) (fr : Frame T M t) {q c : Nat} (hq : t.var 0 = q + 2 * c) (hc : t.var 3 = c)
    (above : T.words ≤ q) (inside : q + 2 * c ≤ T.words + T.long) (small : ∀ j < c, M (q + 2 * j) < T.n)
    (listed : ∀ a < T.n, t.mem (T.height + a) ≠ 0 → ∃ j < c, M (q + 2 * j) = a)
    (h : ∀ t', Frame T M t' → Keeps [0, 6] t t' → t'.var 0 = q + 2 * c →
      (∀ a, a < T.height ∨ T.height + T.n ≤ a → t'.mem a = t.mem a) → (∀ a < T.n, t'.mem (T.height + a) = 0) → Q t') :
    wp lower Q t := by
  obtain ⟨_, _, _, _, _, _⟩ := ok
  unfold lower
  walk [hq, hc]
  refine wp_loop (fun k t' => Frame T M t' ∧ Keeps [0, 6] t t' ∧ k ≤ c ∧ t'.var 6 = k ∧ t'.var 0 = q + 2 * (c - k) ∧
      (∀ a, a < T.height ∨ T.height + T.n ≤ a → t'.mem a = t.mem a) ∧
      (∀ a < T.n, t'.mem (T.height + a) ≠ 0 → t.mem (T.height + a) ≠ 0 ∧ ∀ j < c - k, M (q + 2 * j) ≠ a))
      (n := c) ⟨?_, ?_, Nat.le_refl _, ?_, ?_, fun _ _ => rfl, fun _ _ ne => ⟨ne, fun _ _ => by omega⟩⟩ ?_ ?_
  · rw [fr.room]; exact fr.change (by constants) fr.same
  · unwritten Keeps.refl _ t
  · simp [write]
  · simp only [write]; simp; omega
  · rintro k t' ⟨fr', kp, le, hi, hp, same, gone⟩
    have hh := fr'.height; have hr := fr'.room
    have a0 : t'.mem (q + 2 * (c - (k + 1))) = M (q + 2 * (c - (k + 1))) := fr'.same _ (by omega)
    have sm := small (c - (k + 1)) (by omega)
    generalize hv : M (q + 2 * (c - (k + 1))) = v at *
    walk [hi, hp, hh, hr, a0]
    refine ⟨by omega, by omega, by omega, fr'.change (by constants) fun a ha => ?_, ?_, by omega, by omega, by omega, fun a ha => ?_,
      fun a ha ne => ?_⟩
    · simp only [write]; rw [if_neg (by omega)]; exact fr'.same a ha
    · unwritten kp
    · rw [if_neg (by omega)]; exact same a ha
    · have ne' : a ≠ v := fun e => ne (if_pos (by rw [e]))
      rw [if_neg (by omega)] at ne
      obtain ⟨old, new⟩ := gone a ha ne
      refine ⟨old, fun j hj => ?_⟩
      by_cases e : j = c - (k + 1)
      · subst e; rw [hv]; exact Ne.symm ne'
      · exact new j (by omega)
  · rintro t' ⟨fr', kp, _, hi, hp, same, gone⟩
    refine ⟨trivial, hi, h t' fr' kp hp same fun a ha => Classical.byContradiction fun ne => ?_⟩
    obtain ⟨old, none⟩ := gone a ha ne
    obtain ⟨j, hj, e⟩ := listed a ha old
    exact none j hj e

/-! ## All hills -/

/-- The entry of an edge in the tables: its ends, twice its weight, and its observables. -/
structure Row (T : Places) (M : Nat → Nat) (e : Nat) (g : Edge) : Prop where
  room : M (T.rooms + e) = 2 * g.w
  weight : M (T.table + 4 * e + 2) = 2 * g.w
  obs : M (T.table + 4 * e + 3) = g.obs
  ends : (∃ a < T.n, g.D = [a] ∧ M (T.table + 4 * e) = a ∧ M (T.table + 4 * e + 1) = T.n ∧ Listed T M a T.n e) ∨
    ∃ a < T.n, ∃ b < T.n, g.D = [a, b] ∧ M (T.table + 4 * e) = a ∧ M (T.table + 4 * e + 1) = b ∧ Listed T M a b e ∧
      Listed T M b a e

/-- What the memory contains while the program works: the graph, the syndrome `s`, and any words at all as a proposal. -/
structure Loaded (G : Graph) (s : Nat) (T : Places) (M : Nat → Nat) : Prop where
  ok : T.Ok
  count : G.length = T.m
  edges : M 7 = T.m
  edge : M (T.fired + T.n) = 0
  words : ∀ a, M a < size
  lists : Lists T M
  quiet : ∀ a ≤ T.n, M (T.height + a) = 0
  bits : ∀ a < T.n, M (T.fired + a) = (s.testBit a).toNat
  table : T.table + 4 * T.m ≤ T.lists
  row : ∀ e g, G[e]? = some g → Row T M e g

/-- What is known after some hills: they fit the syndrome, their tops add up to the sum, and there is room for them. -/
structure Heap (G : Graph) (s : Nat) (T : Places) (t : State) (Hs : List Hill) : Prop where
  fits : ∀ H ∈ Hs, H.Fits T.n s
  sum : (Hs.map (·.top)).sum = t.var 14 * 4294967296 + t.var 13
  room : ∀ e g, G[e]? = some g → t.mem (T.rooms + e) + Hill.climb Hs g ≤ 2 * g.w

theorem hills_wp {G : Graph} (ld : Loaded G s T M) (fr : Frame T M t) {q l : Nat} (hq : t.var 0 = q) (hl : t.var 1 = l)
    (hh : t.var 2 < size) (h13 : t.var 13 = 0) (h14 : t.var 14 = 0) (above : T.words ≤ q) (inside : q + l = T.words + T.long)
    (mem : t.mem = M)
    (h : ∀ t' Hs, Frame T M t' → t'.var 15 = t.var 15 → t'.var 22 = t.var 22 → T.words ≤ t'.var 0 → t'.var 0 + t'.var 1 = T.words + T.long →
      t'.var 13 < size → t'.var 14 < size → Heap G s T t' Hs → Q t') : wp hills Q t := by
  have ok := ld.ok
  obtain ⟨_, _, _, _, _, _⟩ := ld.ok
  have length_lt {e : Nat} (he : e < T.m) : ∃ g, G[e]? = some g := by
    rw [← ld.count] at he; exact ⟨_, List.getElem?_eq_getElem he⟩
  unfold hills
  refine wp_loop (fun k t' => Frame T M t' ∧ (t'.var 15 = t.var 15 ∧ t'.var 22 = t.var 22) ∧ t'.var 2 = k ∧ T.words ≤ t'.var 0 ∧
      t'.var 0 + t'.var 1 = T.words + T.long ∧ t'.var 13 < 4294967296 ∧ t'.var 14 + k ≤ t.var 2 ∧
      (∀ a ≤ T.n, t'.mem (T.height + a) = 0) ∧ ∃ Hs, Heap G s T t' Hs)
      (n := t.var 2) ⟨fr, ⟨rfl, rfl⟩, rfl, by omega, by omega, by omega, by omega, fun a ha => ?_, [], ?_⟩ ?_ ?_
  · rw [mem]; exact ld.quiet a ha
  · refine ⟨by simp, by rw [h13, h14]; rfl, fun e g he => ?_⟩
    rw [mem, (ld.row e g he).room]; simp [Hill.climb]
  · rintro k t' ⟨fr', ⟨h15, h22⟩, hh', hp, hl', lo, hi, zero, Hs, heap⟩
    have hr := fr'.room
    obtain ⟨u, hu⟩ : ∃ u, t'.var 0 = u := ⟨_, rfl⟩
    obtain ⟨l', hl''⟩ : ∃ l, t'.var 1 = l := ⟨_, rfl⟩
    rw [hu] at hp hl'
    rw [hl''] at hl'
    walk [hh', hu, hl'', hr]
    refine ⟨by omega, fun two => ⟨by omega, by omega, fun fit => ?_⟩⟩
    have c0 : t'.mem u = M u := fr'.same _ (by omega)
    have wc := ld.words u
    unfold size at wc
    rw [c0] at fit ⊢
    generalize M u = c at *
    rw [minus_eq (by omega) (by omega), Nat.shiftRight_eq_div_pow] at fit
    have fit : 2 * c ≤ l' - 2 := by omega
    rw [Nat.mod_eq_of_lt (by omega), minus_eq (a := l') (by omega) (by omega), minus_eq (by omega) (by omega)]
    have wt : t'.mem (u + 1) < size := by rw [fr'.same _ (by omega)]; exact ld.words _
    generalize t'.mem (u + 1) = top at *
    refine raise_wp (s := s) ok ld.words (fr'.change (by constants) fr'.same) (q := u + 2) (c := c) (top := top) (by simp [write])
      (by simp [write]) (by simp [write]) (by simp [write]) (by omega) (by omega) (fun a ha => zero a (by omega)) ld.bits
      fun t₁ f₁ k₁ p₁ o₁ odd₁ each₁ small₁ => ?_
    have v1 : t₁.var 1 = l' - 2 - (c + c) := by rw [k₁ 1 (by decide)]; simp [write]
    have v2 : t₁.var 2 = k + 1 := by rw [k₁ 2 (by decide)]; simp [write, hh']
    have v3 : t₁.var 3 = c := by rw [k₁ 3 (by decide)]; simp [write]
    have v4 : t₁.var 4 = top := by rw [k₁ 4 (by decide)]; simp [write]
    have v13 : t₁.var 13 = t'.var 13 := by rw [k₁ 13 (by decide)]; simp [write]
    have v14 : t₁.var 14 = t'.var 14 := by rw [k₁ 14 (by decide)]; simp [write]
    have v15 : t₁.var 15 = t'.var 15 := by rw [k₁ 15 (by decide)]; simp [write]
    have v22 : t₁.var 22 = t'.var 22 := by rw [k₁ 22 (by decide)]; simp [write]
    simp only at o₁
    rw [seq_wp, check_wp]
    refine ⟨trivial, fun isOdd => ?_⟩
    rw [var_val, odd₁] at isOdd
    have height0 : t₁.mem (T.height + T.n) = 0 := by rw [o₁ _ (by omega)]; exact zero _ (Nat.le_refl _)
    have words₁ : ∀ a, t₁.mem a < size := fun a => by
      by_cases ha : a < T.height ∨ T.words ≤ a
      · rw [f₁.same a ha]; exact ld.words a
      by_cases hb : a < T.height + T.n
      · have := (each₁ (a - T.height) (by omega)).1
        rw [show T.height + (a - T.height) = a by omega] at this
        exact Nat.lt_of_le_of_lt this wt
      rw [o₁ a (by omega)]
      by_cases hc : a = T.height + T.n
      · rw [hc, zero _ (Nat.le_refl _)]; decide
      · obtain ⟨g, hg⟩ := length_lt (e := a - T.rooms) (by omega)
        have := heap.room _ g hg
        have := (ld.row _ g hg).room
        have := ld.words (T.rooms + (a - T.rooms))
        rw [show a = T.rooms + (a - T.rooms) by omega]
        omega
    refine slopes_wp ok ld.lists f₁ p₁ v3 (by omega) (by omega) small₁ words₁ fun t₂ f₂ k₂ p₂ s₂ l₂ tk₂ => ?_
    refine lower_wp ok f₂ p₂ ((k₂ 3 (by decide)).trans v3) (by omega) (by omega) small₁
      (fun a ha ne => (each₁ a ha).2.2 (by rwa [s₂ _ (by omega)] at ne)) fun t₃ f₃ k₃ p₃ o₃ z₃ => ?_
    have w1 : t₃.var 1 = l' - 2 - (c + c) := by rw [k₃ 1 (by decide), k₂ 1 (by decide), v1]
    have w2 : t₃.var 2 = k + 1 := by rw [k₃ 2 (by decide), k₂ 2 (by decide), v2]
    have w4 : t₃.var 4 = top := by rw [k₃ 4 (by decide), k₂ 4 (by decide), v4]
    have w13 : t₃.var 13 = t'.var 13 := by rw [k₃ 13 (by decide), k₂ 13 (by decide), v13]
    have w14 : t₃.var 14 = t'.var 14 := by rw [k₃ 14 (by decide), k₂ 14 (by decide), v14]
    have w15 : t₃.var 15 = t'.var 15 := by rw [k₃ 15 (by decide), k₂ 15 (by decide), v15]
    have w22 : t₃.var 22 = t'.var 22 := by rw [k₃ 22 (by decide), k₂ 22 (by decide), v22]
    unfold size at wt hh
    have carry : (if (t'.var 13 + top) % 4294967296 < top then 1 else 0) ≤ 1 := by split <;> omega
    walk [w2, w4, w13, w14, f₃.room]
    refine ⟨f₃.change (by constants) f₃.same, ⟨w15.trans h15, w22.trans h22⟩, by omega, by omega, by omega, Nat.mod_lt _ (by decide), by omega,
      fun a ha => ?_, ⟨top, fun a => t₁.mem (T.height + a)⟩ :: Hs, ⟨?_, ?_, fun e g he => ?_⟩⟩
    · by_cases e : a = T.n
      · subst e; rw [o₃ _ (by omega), s₂ _ (by omega), height0]
      · exact z₃ a (by omega)
    · intro H hH
      rcases List.mem_cons.1 hH with rfl | hH
      · refine ⟨fun a ha => (each₁ a ha).1, fun a ha b => (each₁ a ha).2.1 b, ?_⟩
        cases e : par T.n _ with
        | true => rfl
        | false => rw [e] at isOdd; exact absurd rfl isOdd
      · exact heap.fits H hH
    · have := heap.sum
      simp only [List.map_cons, List.sum_cons, this, write]
      simp
      split <;> omega
    · have old := heap.room e g he
      have small : e < T.m := by rw [← ld.count]; exact (List.getElem?_eq_some_iff.1 he).1
      have r₃ := o₃ (T.rooms + e) (by omega)
      have r₂ := l₂ e small
      have r₁ := o₁ (T.rooms + e) (by omega)
      have take {a b : Nat} (ha : a < T.n) (near : Listed T M a b e) :
          t₂.mem (T.rooms + e) + (t₁.mem (T.height + a) - t₁.mem (T.height + b)) ≤ t₁.mem (T.rooms + e) := by
        by_cases z : t₁.mem (T.height + a) = 0
        · omega
        · obtain ⟨j, hj, eq⟩ := (each₁ a ha).2.2 z
          have := tk₂ j hj b e (by rw [eq]; exact near)
          rwa [eq] at this
      simp only [Hill.climb, List.map_cons, List.sum_cons] at old ⊢
      rcases (ld.row e g he).ends with ⟨a, ha, eq, _, _, near⟩ | ⟨a, ha, b, hb, eq, _, _, near, near'⟩
      · have := take ha near
        simp only [eq] at old ⊢
        omega
      · have := take ha near
        have := take hb near'
        simp only [eq, Hill.rise] at old ⊢
        omega
  · rintro t' ⟨fr', ⟨h15, h22⟩, hh', hp, hl', lo, hi, zero, Hs, heap⟩
    refine ⟨trivial, hh', h t' Hs fr' h15 h22 hp hl' (by unfold size; exact lo) (by unfold size at hh ⊢; omega) heap⟩

/-! ## The correction -/

/-- The choice `x` with the opposite choice for one edge. -/
def turned (x : Choice) (e : Nat) : Choice := fun i => if i = e then !x i else x i

theorem turned_facts {G : Graph} {e : Nat} {g : Edge} (he : G[e]? = some g) (x : Choice) :
    G.syndrome (turned x e) = G.syndrome x ^^^ g.dets ∧ G.observables (turned x e) = G.observables x ^^^ g.obs ∧
      G.weight (turned x e) ≤ G.weight x + g.w := by
  have xor_twice (a b : Nat) : b = a ^^^ b ^^^ a := by
    rw [Nat.xor_comm a b, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
  induction G generalizing x e with
  | nil => simp at he
  | cons k G ih =>
    cases e with
    | zero =>
      simp only [List.getElem?_cons_zero, Option.some.injEq] at he
      subst he
      have same : (fun i => turned x 0 (i + 1)) = fun i => x (i + 1) := by funext i; simp [turned]
      simp only [Graph.syndrome, Graph.observables, Graph.weight, same]
      rw [show turned x 0 0 = !x 0 by simp [turned]]
      cases x 0
      · simp [Nat.xor_comm]; omega
      · simp only [Bool.not_true, if_true, Bool.false_eq_true, if_false, Nat.zero_xor]
        exact ⟨xor_twice _ _, xor_twice _ _, by omega⟩
    | succ e =>
      have rest : (fun i => turned x (e + 1) (i + 1)) = turned (fun i => x (i + 1)) e := by funext i; simp [turned]
      obtain ⟨a, b, c⟩ := ih (by simpa using he) fun i => x (i + 1)
      simp only [Graph.syndrome, Graph.observables, Graph.weight, rest, a, b, Nat.xor_assoc, true_and]
      rw [show turned x (e + 1) 0 = x 0 by simp [turned]]
      omega

/-- The edges of a list.  An edge that is there twice is not chosen. -/
def taken (l : List Nat) : Choice := l.foldl turned fun _ => false

theorem taken_append (l : List Nat) (e : Nat) : taken (l ++ [e]) = turned (taken l) e := by simp [taken]

theorem taken_apply {l : List Nat} (once : l.Nodup) (e : Nat) : taken l e = decide (e ∈ l) := by
  suffices ∀ (l : List Nat) (x : Choice), l.Nodup → l.foldl turned x e = (x e ^^ decide (e ∈ l)) by
    simpa [taken] using this l (fun _ => false) once
  intro l
  induction l with
  | nil => simp
  | cons a l ih =>
    intro x once
    rw [List.nodup_cons] at once
    rw [List.foldl_cons, ih _ once.2]
    by_cases h : e = a
    · subst h; simp [turned, once.1]
    · simp [turned, h]

/-- The `k` words of the memory from `q` on. -/
def given (M : Nat → Nat) (q k : Nat) : List Nat := (List.range k).map fun j => M (q + j)

theorem given_succ (M : Nat → Nat) (q k : Nat) : given M q (k + 1) = given M q k ++ [M (q + k)] := by
  simp [given, List.range_succ]

private theorem toNat_flip (a : Bool) : a.toNat ^^^ 1 = (!a).toNat := by cases a <;> rfl

/-- The cells of the table for the syndrome are bits, and the variable `count` says how many of them are not zero. -/
structure Counted (T : Places) (mem : Nat → Nat) (count : Nat) : Prop where
  bit : ∀ a ≤ T.n, mem (T.fired + a) ≤ 1
  count : count = tot (T.n + 1) fun a => mem (T.fired + a)

private theorem xor_one {a : Nat} (h : a ≤ 1) : a ^^^ 1 = 1 - a := by
  have : a = 0 ∨ a = 1 := by omega
  rcases this with rfl | rfl <;> rfl

theorem tot_bits {n : Nat} {f : Nat → Nat} (h : ∀ i < n, f i ≤ 1) : tot n f ≤ n := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih => have := h n (by omega); have := ih fun i hi => h i (by omega); rw [tot]; omega

theorem tot_zero {n : Nat} {f : Nat → Nat} (h : tot n f = 0) : ∀ i < n, f i = 0 := by
  induction n with
  | zero => intro i hi; omega
  | succ n ih =>
    intro i hi
    rw [tot] at h
    by_cases e : i = n
    · subst e; omega
    · exact ih (by omega) i (by omega)

theorem flip_wp (ok : T.Ok) (hr : t.room = T.size) (hf : t.var 17 = T.fired) (cells : Counted T t.mem (t.var 22)) {a : Nat}
    (ha : t.var 7 = a) (le : a ≤ T.n)
    (h : ∀ var mem, (∀ x, x ∉ [8, 12, 22] → var x = t.var x) → (∀ b, b ≠ T.fired + a → mem b = t.mem b) →
      mem (T.fired + a) = t.mem (T.fired + a) ^^^ 1 → Counted T mem (var 22) → Q ⟨var, mem, T.size⟩) : wp flip Q t := by
  obtain ⟨_, _, _, _, _, _⟩ := ok
  unfold flip
  have bit := cells.bit a le
  have some : t.mem (T.fired + a) ≤ t.var 22 := by
    rw [cells.count]
    have := tot_one (m := T.n + 1) (i := a) (by omega) (f := fun a => t.mem (T.fired + a))
      (g := fun b => if b = a then 0 else t.mem (T.fired + b)) fun j hj => if_neg hj
    simp only [if_true] at this
    omega
  have few : t.var 22 ≤ T.n + 1 := by rw [cells.count]; exact tot_bits fun i hi => cells.bit i (by omega)
  walk [hr, hf, ha]
  rw [xor_one bit]
  have put (b : Nat) : write t.mem (T.fired + a) (1 - t.mem (T.fired + a)) (T.fired + b)
      = if b = a then 1 - t.mem (T.fired + a) else t.mem (T.fired + b) := by
    by_cases e : b = a
    · simp [write, e]
    · simp only [write]; rw [if_neg (by omega), if_neg e]
  refine ⟨by omega, by omega, h _ (write t.mem (T.fired + a) (1 - t.mem (T.fired + a))) (by unwritten Keeps.refl _ t)
    (fun b hb => if_neg hb) ((put a).trans ((if_pos rfl).trans (xor_one bit).symm)) ⟨fun b hb => ?_, ?_⟩⟩
  · refine Nat.le_trans (Nat.le_of_eq (put b)) ?_
    split
    · omega
    · exact cells.bit b hb
  · have := tot_one (m := T.n + 1) (i := a) (by omega) (f := fun a => t.mem (T.fired + a))
      (g := fun b => write t.mem (T.fired + a) (1 - t.mem (T.fired + a)) (T.fired + b)) fun j hj => (put j).trans (if_neg hj)
    try dsimp only at this
    rw [put a, if_pos rfl, ← cells.count] at this
    simp only [write, if_true, Nat.reduceEqDiff, if_false]
    rw [Nat.mod_eq_of_lt (by omega), minus_eq (by omega) (by omega)]
    simp only [write] at this
    omega

theorem pay_wp (hr : t.room = T.size) {a y : Nat} (ha : t.var 9 = a) (hy : t.mem (a + 2) = y) (small : a + 2 < T.size)
    (le : T.size < 1073741824) (hw : y < 4294967296) (h13 : t.var 13 < 4294967296) (h14 : t.var 14 < 4294967296)
    (h : ∀ t', Keeps [8, 12, 13, 14] t t' → t'.room = T.size → t'.mem = t.mem → t'.var 13 < 4294967296 → t'.var 14 < 4294967296 →
      t'.var 14 * 4294967296 + t'.var 13 + y = t.var 14 * 4294967296 + t.var 13 → Q t') : wp pay Q t := by
  unfold pay
  walk [hr, ha, hy]
  refine ⟨by omega, fun fits => h _ (by unwritten Keeps.refl _ t) rfl rfl ?_ ?_ ?_⟩
  all_goals simp only [write, minus]; simp
  · exact Nat.mod_lt _ (by decide)
  · exact Nat.mod_lt _ (by decide)
  · split at fits <;> simp only [*, if_true, if_false] <;> omega

/-- What is known after the correction has been read: `x` are its edges, which are the `c` words from `q` on.  Its weight may be `κ`
above half of the sum of the tops. -/
structure Read (G : Graph) (s : Nat) (T : Places) (M : Nat → Nat) (t : State) (q c : Nat) (t' : State) (x : Choice) (κ : Nat := 0) :
    Prop where
  room : t'.room = T.size
  n : t'.var 16 = T.n
  fired : t'.var 17 = T.fired
  obs : t'.var 15 = G.observables x
  weight : 2 * G.weight x ≤ t.var 14 * 4294967296 + t.var 13 + 2 * κ
  cells : Counted T t'.mem (t'.var 22)
  bits : ∀ a < T.n, t'.mem (T.fired + a) = ((s ^^^ G.syndrome x).testBit a).toNat
  edges : x = taken (given M q c) ∧ ∀ e ∈ given M q c, e < T.m
  same : ∀ a, a < T.fired ∨ T.words ≤ a → t'.mem a = M a

theorem answer_wp {G : Graph} (ld : Loaded G s T M) (fr : Frame T M t) {q c : Nat} (hq : t.var 0 = q) (hc : t.var 6 = c)
    (above : T.words ≤ q) (inside : q + c ≤ T.words + T.long) (h13 : t.var 13 < size) (h14 : t.var 14 < size)
    (h15 : t.var 15 = 0) (cells : Counted T t.mem (t.var 22))
    (h : ∀ t' x, Read G s T M t q c t' x → Keeps [0, 6, 7, 8, 9, 12, 13, 14, 15, 22] t t' → Q t') : wp answer Q t := by
  have ok := ld.ok
  obtain ⟨_, _, _, _, _, _⟩ := ld.ok
  have := ld.table
  have := ld.lists.low
  have h7 := ld.edges
  unfold size at h13 h14
  unfold answer
  refine wp_loop (fun k t' => t'.room = T.size ∧ t'.var 16 = T.n ∧ t'.var 17 = T.fired ∧ t'.var 19 = T.table ∧ k ≤ c ∧
      t'.var 6 = k ∧ t'.var 0 = q + (c - k) ∧ t'.var 13 < 4294967296 ∧ t'.var 14 < 4294967296 ∧ Counted T t'.mem (t'.var 22) ∧
      (∀ a, a < T.fired ∨ T.words ≤ a → t'.mem a = M a) ∧ Keeps [0, 6, 7, 8, 9, 12, 13, 14, 15, 22] t t' ∧
      ∃ x, (x = taken (given M q (c - k)) ∧ ∀ e ∈ given M q (c - k), e < T.m) ∧ t'.var 15 = G.observables x ∧
      2 * G.weight x + (t'.var 14 * 4294967296 + t'.var 13) ≤ t.var 14 * 4294967296 + t.var 13 ∧
      ∀ a < T.n, t'.mem (T.fired + a) = ((s ^^^ G.syndrome x).testBit a).toNat)
      (n := c) ⟨fr.room, fr.n, fr.fired, fr.table, Nat.le_refl _, hc, by omega, h13, h14, cells, fun a ha => fr.same a (by omega),
        Keeps.refl _ t, fun _ => false, by rw [Nat.sub_self]; exact ⟨rfl, by simp [given]⟩, ?_⟩ ?_ ?_
  · have none (G : Graph) : G.syndrome (fun _ => false) = 0 ∧ G.observables (fun _ => false) = 0 ∧
        G.weight (fun _ => false) = 0 := by
      induction G with
      | nil => exact ⟨rfl, rfl, rfl⟩
      | cons g G ih => simp [Graph.syndrome, Graph.observables, Graph.weight, ih]
    obtain ⟨a, b, c⟩ := none G
    refine ⟨h15.trans b.symm, by omega, fun i hi => ?_⟩
    rw [a, Nat.xor_zero, fr.same _ (by omega), ld.bits i hi]
  · rintro k t' ⟨hr, hn, hf, ht, le, hi, hp, h13', h14', cells', same, rest, x, ⟨hx, few⟩, ho, hw, hs⟩
    have a0 : t'.mem (q + (c - (k + 1))) = M (q + (c - (k + 1))) := same _ (by omega)
    have a7 : t'.mem 7 = T.m := by rw [same _ (by omega), h7]
    have next : given M q (c - k) = given M q (c - (k + 1)) ++ [M (q + (c - (k + 1)))] := by
      rw [show c - k = c - (k + 1) + 1 by omega, given_succ]
    generalize M (q + (c - (k + 1))) = e at *
    walk [hi, hp, hr, hn, hf, ht, a0, a7]
    refine ⟨by omega, by omega, by omega, fun small => ?_⟩
    obtain ⟨g, hg⟩ : ∃ g, G[e]? = some g := by
      rw [← ld.count] at small; exact ⟨_, List.getElem?_eq_getElem small⟩
    have row := ld.row e g hg
    have shift : e <<< 2 % 4294967296 = 4 * e := by rw [Nat.shiftLeft_eq]; omega
    rw [shift, Nat.mod_eq_of_lt (by omega), same (T.table + 4 * e) (by omega)]
    obtain ⟨fs, fo, fw⟩ := turned_facts hg x
    obtain ⟨a, b, ha, hb, ea, eb, bits⟩ : ∃ a b, a ≤ T.n ∧ b ≤ T.n ∧ M (T.table + 4 * e) = a ∧ M (T.table + 4 * e + 1) = b ∧
        ∀ i < T.n, g.dets.testBit i = (decide (i = a) ^^ decide (i = b)) := by
      rcases row.ends with ⟨a, ha, eq, ea, eb, _⟩ | ⟨a, ha, b, hb, eq, ea, eb, _⟩
      · refine ⟨a, T.n, by omega, by omega, ea, eb, fun i hi => ?_⟩
        rw [show decide (i = T.n) = false from decide_eq_false (by omega)]
        simp [Edge.dets, eq, flips, Nat.testBit_two_pow, eq_comm]
      · refine ⟨a, b, by omega, by omega, ea, eb, fun i hi => ?_⟩
        simp [Edge.dets, eq, flips, Nat.testBit_two_pow, eq_comm]
    rw [ea]
    refine ⟨by omega, flip_wp ok rfl (by simp [write, hf]) (by simpa [write] using cells') (a := a) (by simp [write]) ha
      fun var₁ mem₁ k₁ o₁ n₁ cells₁ => ?_⟩
    simp only at o₁ n₁
    have b1 : mem₁ (T.table + 4 * e + 1) = b := by rw [o₁ _ (by omega)]; exact (same _ (by omega)).trans eb
    have u9 : var₁ 9 = T.table + 4 * e := by rw [k₁ 9 (by decide)]; simp [write]
    walk [b1, u9]
    refine ⟨by omega, flip_wp ok rfl (by simp only [write]; simp [k₁ 17, write, hf]) (by simpa [write] using cells₁) (a := b)
      (by simp [write]) hb fun var₂ mem₂ k₂ o₂ n₂ cells₂ => ?_⟩
    simp only at o₂ n₂
    have same₂ : ∀ i, i < T.fired ∨ T.words ≤ i → mem₂ i = M i := fun i hi => by
      rw [o₂ i (by omega), o₁ i (by omega)]; exact same i hi
    have wy := ld.words (T.table + 4 * e + 2)
    unfold size at wy
    rw [row.weight] at wy
    -- the variables after both flips
    have var (y : Nat) (hy : y ∉ [7, 8, 12, 22]) : var₂ y = write (write (write t'.var 7 e) 9 (T.table + 4 * e)) 7 a y := by
      simp at hy
      rw [k₂ y (by simp [hy])]
      simp only [write]
      rw [if_neg hy.1, k₁ y (by simp [hy])]
      simp [write, hy.1]
    refine pay_wp (t := ⟨var₂, mem₂, T.size⟩) rfl (a := T.table + 4 * e) (y := 2 * g.w) (by simp only [var 9 (by decide)]; simp [write])
      ((same₂ _ (by omega)).trans row.weight) (by omega) (by omega) wy (by simp only [var 13 (by decide)]; simpa [write] using h13')
      (by simp only [var 14 (by decide)]; simpa [write] using h14') fun t₃ k₃ r₃ m₃ l₃ l₃' e₃ => ?_
    have v0 : t₃.var 0 = q + (c - (k + 1)) := by rw [k₃ 0 (by decide)]; simp only [var 0 (by decide)]; simp [write, hp]
    have v6 : t₃.var 6 = k + 1 := by rw [k₃ 6 (by decide)]; simp only [var 6 (by decide)]; simp [write, hi]
    have v9 : t₃.var 9 = T.table + 4 * e := by rw [k₃ 9 (by decide)]; simp only [var 9 (by decide)]; simp [write]
    have v15 : t₃.var 15 = G.observables x := by rw [k₃ 15 (by decide)]; simp only [var 15 (by decide)]; simp [write, ho]
    have v16 : t₃.var 16 = T.n := by rw [k₃ 16 (by decide)]; simp only [var 16 (by decide)]; simp [write, hn]
    have v17 : t₃.var 17 = T.fired := by rw [k₃ 17 (by decide)]; simp only [var 17 (by decide)]; simp [write, hf]
    have v19 : t₃.var 19 = T.table := by rw [k₃ 19 (by decide)]; simp only [var 19 (by decide)]; simp [write, ht]
    have v22 : t₃.var 22 = var₂ 22 := k₃ 22 (by decide)
    have b3 : t₃.mem (T.table + 4 * e + 3) = g.obs := by rw [m₃]; exact (same₂ _ (by omega)).trans row.obs
    simp only [var 13 (by decide), var 14 (by decide), write, if_true, Nat.reduceEqDiff, if_false] at e₃
    walk [v0, v6, v9, v15, v16, v17, v19, v22, b3, r₃, m₃]
    refine ⟨by omega, by omega, by omega, by omega, l₃, l₃', cells₂, same₂, fun y hy => ?_, turned x e, ?_, fo.symm, by omega,
      fun i hi => ?_⟩
    · have kept := rest y hy
      simp only [List.mem_cons, List.not_mem_nil, or_false, not_or] at hy
      simp only [write]
      rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), k₃ y (by simp; omega)]
      simp only [var y (by simp; omega), write]
      rw [if_neg (by omega), if_neg (by omega), if_neg (by omega)]
      exact kept
    · rw [next, taken_append, ← hx]
      refine ⟨rfl, fun a ha => ?_⟩
      rcases List.mem_append.1 ha with ha | ha
      · exact few a ha
      · rw [List.mem_singleton.1 ha]; exact small
    have old := hs i hi
    rw [fs, ← Nat.xor_assoc, Nat.testBit_xor, bits i hi]
    generalize (s ^^^ G.syndrome x).testBit i = u at *
    have m1 : mem₁ (T.fired + i) = (u ^^ decide (i = a)).toNat := by
      by_cases ia : i = a
      · subst ia; rw [n₁, old, toNat_flip]; simp
      · rw [o₁ _ (by omega), old]; simp [ia]
    by_cases ib : i = b
    · subst ib; rw [n₂, m1, toNat_flip]; simp
    · rw [o₂ _ (by omega), m1]; simp [ib]
  · rintro t' ⟨hr, hn, hf, ht, le, hi, hp, h13', h14', cells', same, rest, x, hx, ho, hw, hs⟩
    exact ⟨trivial, hi, h t' x ⟨hr, hn, hf, ho, by omega, cells', hs, hx, same⟩ rest⟩

/-! ## The syndrome -/

/-- The detectors that fired, in ascending order. -/
def firing (s n : Nat) : List Nat := (List.range n).filter s.testBit

theorem firing_length (s n : Nat) : (firing s n).length = tot n fun a => (s.testBit a).toNat := by
  unfold firing
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [List.range_succ, List.filter_append, List.length_append, ih, tot, Nat.add_comm]
    cases h : s.testBit n <;> simp [h]

/-- **What the memory has to contain at the start**: the graph, no detector in the table of those that fired, and then the list of
the detectors that fired, and any words at all as a proposal.  The words from `b` on say where these parts are. -/
structure Start (G : Graph) (s : Nat) (T : Places) (M : Nat → Nat) (b : Nat := 0) : Prop where
  loaded : Loaded G 0 T M
  first : M b = T.n ∧ M (b + 1) = T.fired ∧ M (b + 2) = T.height ∧ M (b + 3) = T.words ∧ M (b + 5) = T.table ∧ M (b + 6) = T.lists
  count : M T.words = (firing s T.n).length
  listed : ∀ j v, (firing s T.n)[j]? = some v → M (T.words + 1 + j) = v
  long : 1 + (firing s T.n).length + M (b + 4) = T.long

/-- A memory with the same lists of edges, and with entries for the edges of `G'`, which have the same ends and observables. -/
theorem Loaded.move {G G' : Graph} {s' : Nat} (ld : Loaded G s T M) {M' : Nat → Nat} (words : ∀ a, M' a < size) (seven : M' 7 = M 7)
    (lists : ∀ a, T.lists ≤ a → a < T.fired → M' a = M a) (edge : M' (T.fired + T.n) = 0) (quiet : ∀ a ≤ T.n, M' (T.height + a) = 0)
    (bits : ∀ a < T.n, M' (T.fired + a) = (s'.testBit a).toNat) (count : G'.length = G.length)
    (rows : ∀ e g', G'[e]? = some g' → ∃ g, G[e]? = some g ∧ g'.D = g.D ∧ g'.obs = g.obs ∧ M' (T.rooms + e) = 2 * g'.w ∧
      M' (T.table + 4 * e + 2) = 2 * g'.w ∧ ∀ k < 4, k ≠ 2 → M' (T.table + 4 * e + k) = M (T.table + 4 * e + k)) : Loaded G' s' T M' := by
  have low := ld.lists.low
  have at0 {a : Nat} (ha : a < T.n) : M' (T.lists + 2 * a) = M (T.lists + 2 * a) := lists _ (by omega) (by omega)
  have at1 {a : Nat} (ha : a < T.n) : M' (T.lists + 2 * a + 1) = M (T.lists + 2 * a + 1) := lists _ (by omega) (by omega)
  have entry {a j k : Nat} (ha : a < T.n) (hj : j < M (T.lists + 2 * a + 1)) (hk : k < 2) :
      M' (M (T.lists + 2 * a) + 2 * j + k) = M (M (T.lists + 2 * a) + 2 * j + k) := by
    have := ld.lists.long a ha
    have := ld.lists.after a ha
    exact lists _ (by omega) (by omega)
  have listed {a b e : Nat} (ha : a < T.n) (h : Listed T M a b e) : Listed T M' a b e := by
    obtain ⟨j, hj, hb, he⟩ := h
    refine ⟨j, by rw [at1 ha]; exact hj, ?_, ?_⟩
    · rw [at0 ha]; exact (entry ha hj (k := 0) (by decide)).trans hb
    · rw [at0 ha]; exact (entry ha hj (k := 1) (by decide)).trans he
  refine ⟨ld.ok, count.trans ld.count, seven.trans ld.edges, edge, words,
    ⟨low, fun a ha => ?_, fun a ha j hj => ?_, fun a ha j hj => ?_, fun a ha => ?_⟩, quiet, bits, ld.table, fun e g' he => ?_⟩
  · rw [at0 ha, at1 ha]; exact ld.lists.long a ha
  · rw [at1 ha] at hj
    rw [at0 ha]
    exact Nat.le_trans (Nat.le_of_eq (entry ha hj (k := 0) (by decide))) (ld.lists.other a ha j hj)
  · rw [at1 ha] at hj
    obtain ⟨e, small, eq⟩ := ld.lists.room a ha j hj
    exact ⟨e, small, by rw [at0 ha]; exact (entry ha hj (k := 1) (by decide)).trans eq⟩
  · rw [at0 ha]; exact ld.lists.after a ha
  · obtain ⟨g, hg, ends, obs, room, weight, same⟩ := rows e g' he
    have row := ld.row e g hg
    refine ⟨room, weight, by rw [obs, same 3 (by decide) (by decide)]; exact row.obs, ?_⟩
    have c0 := same 0 (by decide) (by decide)
    have c1 := same 1 (by decide) (by decide)
    rw [ends]
    rcases row.ends with ⟨a, ha, eq, ea, eb, near⟩ | ⟨a, ha, b, hb, eq, ea, eb, near, near'⟩
    · exact .inl ⟨a, ha, eq, c0.trans ea, c1.trans eb, listed ha near⟩
    · exact .inr ⟨a, ha, b, hb, eq, c0.trans ea, c1.trans eb, listed ha near, listed hb near'⟩

/-- A memory that is the same outside of the table of the syndrome. -/
theorem Loaded.mark {G : Graph} (ld : Loaded G 0 T M) {M' : Nat → Nat} (same : ∀ a, a < T.fired ∨ T.fired + T.n ≤ a → M' a = M a)
    (bits : ∀ a < T.n, M' (T.fired + a) = (s.testBit a).toNat) : Loaded G s T M' := by
  have table := ld.table
  have low := ld.lists.low
  obtain ⟨_, _, _, _, _, _⟩ := ld.ok
  refine ld.move (fun a => ?_) (same _ (by omega)) (fun a _ _ => same _ (by omega)) ((same _ (by omega)).trans ld.edge)
    (fun a ha => (same _ (by omega)).trans (ld.quiet a ha)) bits rfl fun e g he => ?_
  · by_cases ha : a < T.fired ∨ T.fired + T.n ≤ a
    · rw [same a ha]; exact ld.words a
    · rw [show a = T.fired + (a - T.fired) by omega, bits _ (by omega)]
      cases s.testBit _ <;> decide
  · have small : e < T.m := by rw [← ld.count]; exact (List.getElem?_eq_some_iff.1 he).1
    have row := ld.row e g he
    exact ⟨g, he, rfl, rfl, (same _ (by omega)).trans row.room, (same _ (by omega)).trans row.weight, fun k _ _ => same _ (by omega)⟩

theorem mark_wp {G : Graph} {b : Nat} (st : Start G s T M b) (hr : t.room = T.size) (hf : t.var 17 = T.fired) (mem : t.mem = M)
    (hp : t.var 0 = T.words + 1) (hi : t.var 6 = (firing s T.n).length)
    (h : ∀ t', Keeps [0, 6] t t' → t'.room = T.size → t'.var 0 = T.words + 1 + (firing s T.n).length → Loaded G s T t'.mem →
      (∀ a, a < T.fired ∨ T.fired + T.n ≤ a → t'.mem a = M a) → Q t') : wp mark Q t := by
  have ld := st.loaded
  have quiet := ld.bits
  have long := st.long
  obtain ⟨_, _, _, _, _, _⟩ := ld.ok
  have small {j v : Nat} (hv : (firing s T.n)[j]? = some v) : v < T.n :=
    List.mem_range.1 (List.mem_filter.1 (List.mem_of_getElem? hv)).1
  obtain ⟨L, hL⟩ : ∃ L, firing s T.n = L := ⟨_, rfl⟩
  have listed := st.listed
  rw [hL] at hi h small listed long
  unfold mark
  refine wp_loop (fun k t' => Keeps [0, 6] t t' ∧ t'.room = T.size ∧ k ≤ L.length ∧ t'.var 6 = k ∧
      t'.var 0 = T.words + 1 + (L.length - k) ∧ (∀ a, a < T.fired ∨ T.fired + T.n ≤ a → t'.mem a = M a) ∧
      ∀ a < T.n, t'.mem (T.fired + a) = if a ∈ L.take (L.length - k) then 1 else 0)
      (n := L.length) ⟨Keeps.refl _ _, hr, Nat.le_refl _, hi, by omega, fun a _ => by rw [mem], fun a ha => ?_⟩ ?_ ?_
  · rw [mem, quiet a ha]; simp
  · rintro k t' ⟨kp, hr', le, hi', hp', same, table⟩
    have hf' : t'.var 17 = T.fired := by rw [kp 17 (by decide), hf]
    obtain ⟨v, hv⟩ : ∃ v, L[L.length - (k + 1)]? = some v := ⟨_, List.getElem?_eq_getElem (by omega)⟩
    have low := small hv
    have a0 : t'.mem (T.words + 1 + (L.length - (k + 1))) = v := by rw [same _ (by omega)]; exact listed _ v hv
    walk [hi', hp', hf', hr', a0]
    refine ⟨by omega, by omega, by omega, by unwritten kp, by omega, by omega, by omega, fun a ha => ?_, fun a ha => ?_⟩
    · rw [if_neg (by omega)]; exact same a ha
    · rw [show L.length - k = L.length - (k + 1) + 1 by omega, List.take_add_one, hv]
      simp only [Option.toList_some, List.mem_append, List.mem_singleton]
      by_cases e : a = v
      · rw [if_pos (by omega), if_pos (.inr e)]
      · rw [if_neg (by omega), table a ha]
        by_cases m : a ∈ L.take (L.length - (k + 1))
        · rw [if_pos m, if_pos (.inl m)]
        · rw [if_neg m, if_neg (fun o => o.elim m e)]
  · rintro t' ⟨kp, hr', _, hi', hp', same, table⟩
    refine ⟨trivial, hi', h t' kp hr' hp' (ld.mark same fun a ha => ?_) same⟩
    rw [table a ha, Nat.sub_zero, List.take_length, ← hL]
    have : a ∈ firing s T.n ↔ s.testBit a = true := by simp [firing, ha]
    cases bit : s.testBit a with
    | true => rw [if_pos (this.2 bit)]; rfl
    | false => rw [if_neg (fun m => by rw [this.1 m] at bit; cases bit)]; rfl

/-! ## The whole program -/

/-- The edges of the graph have one or two of the `n` detectors. -/
def Matchable (G : Graph) (n : Nat) : Prop := ∀ g ∈ G, (∃ a < n, g.D = [a]) ∨ ∃ a < n, ∃ b < n, g.D = [a, b]

theorem Loaded.matchable {G : Graph} (ld : Loaded G s T M) : Matchable G T.n := fun g hg => by
  obtain ⟨e, he⟩ := List.getElem?_of_mem hg
  rcases (ld.row e g he).ends with ⟨a, ha, eq, _⟩ | ⟨a, ha, b, hb, eq, _⟩
  · exact .inl ⟨a, ha, eq⟩
  · exact .inr ⟨a, ha, b, hb, eq⟩

theorem Matchable.syndrome_lt {G : Graph} {n : Nat} (h : Matchable G n) (x : Choice) : G.syndrome x < 2 ^ n := by
  induction G generalizing x with
  | nil => exact Nat.two_pow_pos n
  | cons g G ih =>
    refine Nat.xor_lt_two_pow ?_ (ih (fun k hk => h k (List.mem_cons_of_mem _ hk)) _)
    split
    · have low {a : Nat} (ha : a < n) : 2 ^ a < 2 ^ n := Nat.pow_lt_pow_right (by decide) ha
      rcases h g List.mem_cons_self with ⟨a, ha, eq⟩ | ⟨a, ha, b, hb, eq⟩ <;> simp only [Edge.dets, eq, flips, Nat.xor_zero]
      · exact low ha
      · exact Nat.xor_lt_two_pow (low ha) (low hb)
    · exact Nat.two_pow_pos n

/-- What `last` in `judge last` has to do: to read the correction, and `R` may hold then as well. -/
def Reads (G : Graph) (s : Nat) (T : Places) (last : Stmt) (R : Nat → Nat → State → Prop) (κ : Nat := 0) : Prop :=
  ∀ (M : Nat → Nat) (t : State) (q c : Nat) (Q : State → Prop), Loaded G s T M → Frame T M t → t.var 0 = q → t.var 6 = c →
    T.words ≤ q → q + c ≤ T.words + T.long → t.var 13 < size → t.var 14 < size → t.var 15 = 0 → Counted T t.mem (t.var 22) →
    (∀ t' x, Read G s T M t q c t' x κ → R q c t' → Q t') → wp last Q t

theorem answer_reads (G : Graph) (s : Nat) (T : Places) : Reads G s T answer fun _ _ _ => True :=
  fun _ _ _ _ _ ld fr hq hc above inside h13 h14 h15 cells h =>
    answer_wp ld fr hq hc above inside h13 h14 h15 cells fun t' x r _ => h t' x r trivial

/-- The sum of two words, of which the second one gets the carry. -/
private theorem carried {a b k w N : Nat} (hb : b < N) (h : w ≤ (b + if (a + k) % N < k then 1 else 0) % N * N + (a + k) % N) :
    w ≤ b * N + a + k := by
  have low := Nat.div_add_mod (a + k) N
  have least : (a + k) / N = 0 ∨ N * 1 ≤ N * ((a + k) / N) := (Nat.eq_zero_or_pos _).imp_right (Nat.mul_le_mul_left _)
  split at h
  · have most := Nat.mul_le_mul_right N (Nat.mod_le (b + 1) N)
    rw [Nat.add_mul] at most
    rcases least with zero | least
    · rw [zero] at low; omega
    · omega
  · rw [Nat.add_zero, Nat.mod_eq_of_lt hb] at h
    omega

/-- What `judge` guarantees if it does not refuse: `x` is a correction of minimum weight, up to `κ`, its edges are the `c` words from
`q` on, and the memory is the old one except for the tables between `fired` and `words`. -/
structure Judged (G : Graph) (s : Nat) (T : Places) (M : Nat → Nat) (q c : Nat) (x : Choice) (t : State) (κ : Nat := 0) : Prop where
  best : G.Best s x κ
  obs : G.observables x = t.var 15
  edges : x = taken (given M q c) ∧ ∀ e ∈ given M q c, e < T.m
  inside : T.words ≤ q ∧ q + c ≤ T.words + T.long
  room : t.room = T.size
  same : ∀ a, a < T.fired ∨ T.words ≤ a → t.mem a = M a

theorem judge_wp {G : Graph} {b : Nat} (st : Start G s T M b) (hs : s < 2 ^ T.n) {last : Stmt} {R : Nat → Nat → State → Prop}
    {κ : Nat} (reads : Reads G s T last R κ) (hr : t.room = T.size) (mem : t.mem = M) (h0 : t.var 0 = T.words) (h1 : t.var 1 = M (b + 4))
    (h16 : t.var 16 = T.n) (h17 : t.var 17 = T.fired) (h18 : t.var 18 = T.height) (h19 : t.var 19 = T.table)
    (h20 : t.var 20 = T.lists) (h : ∀ t' x q c, Judged G s T M q c x t' κ → R q c t' → Q t') : wp (judge last) Q t := by
  obtain ⟨_, _, _, _, _, _⟩ := st.loaded.ok
  have long := st.long
  have count := st.count
  unfold judge
  walk [hr, mem, h0, h1, count]
  refine ⟨by omega, ?_⟩
  refine mark_wp st rfl (by simp [write, h17]) rfl (by simp [write]) (by simp [write]) fun t₁ k₁ r₁ p₁ ld same => ?_
  have v1 : t₁.var 1 = M (b + 4) := by rw [k₁ 1 (by decide)]; simp [write, h1]
  have v13 : t₁.var 13 = 0 := by rw [k₁ 13 (by decide)]; simp [write]
  have v14 : t₁.var 14 = 0 := by rw [k₁ 14 (by decide)]; simp [write]
  have v15 : t₁.var 15 = 0 := by rw [k₁ 15 (by decide)]; simp [write]
  have v16 : t₁.var 16 = T.n := by rw [k₁ 16 (by decide)]; simp [write, h16]
  have v17 : t₁.var 17 = T.fired := by rw [k₁ 17 (by decide)]; simp [write, h17]
  have v18 : t₁.var 18 = T.height := by rw [k₁ 18 (by decide)]; simp [write, h18]
  have v19 : t₁.var 19 = T.table := by rw [k₁ 19 (by decide)]; simp [write, h19]
  have v20 : t₁.var 20 = T.lists := by rw [k₁ 20 (by decide)]; simp [write, h20]
  have v22 : t₁.var 22 = (firing s T.n).length := by rw [k₁ 22 (by decide)]; simp [write]
  obtain ⟨M₁, hM⟩ : ∃ f, t₁.mem = f := ⟨_, rfl⟩
  rw [hM] at ld same
  generalize hc : (firing s T.n).length = c at *
  generalize M (b + 4) = l at *
  walk [v1, p₁, r₁, hM]
  refine fun some => ⟨by omega, ?_⟩
  rw [minus_eq (by omega) (by omega)]
  refine hills_wp ld ⟨rfl, by simp [write, v16], by simp [write, v17], by simp [write, v18], by simp [write, v19], by simp [write, v20],
      fun _ _ => rfl⟩
    (q := T.words + 1 + c + 1) (l := l - 1) (by simp [write]) (by simp [write]) (by simpa [write] using ld.words _)
    (by simp [write, v13]) (by simp [write, v14]) (by omega) (by omega) rfl fun t' Hs fr h15 h22 above inside lo hi heap => ?_
  obtain ⟨q, hq⟩ : ∃ q, t'.var 0 = q := ⟨_, rfl⟩
  obtain ⟨l', hl⟩ : ∃ l, t'.var 1 = l := ⟨_, rfl⟩
  rw [hq] at above inside
  rw [hl] at inside
  have h15 : t'.var 15 = 0 := by rw [h15]; simp [write, v15]
  have h22 : t'.var 22 = c := by rw [h22]; simp [write, v22]
  have cells : Counted T t'.mem c := by
    have at_ (a : Nat) (ha : a < T.n) : t'.mem (T.fired + a) = (s.testBit a).toNat := by rw [fr.same _ (by omega), ld.bits a ha]
    have last : t'.mem (T.fired + T.n) = 0 := by rw [fr.same _ (by omega), ld.edge]
    refine ⟨fun a ha => ?_, ?_⟩
    · by_cases e : a = T.n
      · rw [e, last]; exact Nat.zero_le _
      · rw [at_ a (by omega)]; cases s.testBit a <;> decide
    · rw [tot, last, Nat.zero_add, tot_congr at_, ← hc, firing_length]
  walk [hq, hl, fr.room]
  refine fun some' => ⟨by omega, ?_⟩
  rw [minus_eq (by omega) (by omega), fr.same q (by omega)]
  intro fits
  refine reads M₁ _ (q + 1) (M₁ q) _ ld (fr.change (by constants) fr.same) (by simp [write]) (by simp [write]) (by omega)
    (by omega) (by simpa [write] using lo) (by simpa [write] using hi) (by simpa [write] using h15)
    (by simpa [write, h22] using cells) fun t₂ x ⟨r₂, n₂, f₂, o₂, w₂, cells₂, s₂, e₂, m₂⟩ more => ?_
  have few := tot_bits (n := T.n + 1) (f := fun a => t₂.mem (T.fired + a)) fun a ha => cells₂.bit a (by omega)
  rw [← cells₂.count] at few
  walk [n₂, f₂, r₂, xor_lt]
  have old : given M₁ (q + 1) (M₁ q) = given M (q + 1) (M₁ q) := List.map_congr_left fun j _ => same _ (by omega)
  rw [old] at e₂
  refine ⟨by omega, fun none => h t₂ x (q + 1) (M₁ q) ⟨⟨?_, fun y hy => ?_⟩, o₂.symm, e₂, by omega, r₂, fun a ha => ?_⟩ more⟩
  · have small := ld.matchable.syndrome_lt x
    have quiet : tot T.n (fun a => t₂.mem (T.fired + a)) = 0 := by
      have := cells₂.count
      rw [tot] at this
      omega
    refine Nat.eq_of_testBit_eq fun i => ?_
    by_cases hi : i < T.n
    · have := (s₂ i hi).symm.trans (tot_zero quiet i hi)
      rw [Nat.testBit_xor] at this
      revert this
      cases (G.syndrome x).testBit i <;> cases s.testBit i <;> simp
    · have up : 2 ^ T.n ≤ 2 ^ i := Nat.pow_le_pow_right (by decide) (by omega)
      rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le small up), Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hs up)]
  · have low := Hill.le_weight heap.fits ld.matchable (m := 2) (fun g hg => ?_) y hy
    · rw [heap.sum] at low
      simp [write] at w₂
      omega
    · obtain ⟨e, he⟩ := List.getElem?_of_mem hg
      have := heap.room e g he
      omega
  · exact (m₂ a ha).trans (same a (by omega))

/-- What such a program guarantees: it ends without leaving its memory.  If it does not refuse, then the word `obs` has the observables
of a correction whose weight is at most `κ` above the minimum. -/
def Sound (p : Stmt) (κ : Nat) : Prop := ∀ {G : Graph} {s : Nat} {T : Places} {M : Nat → Nat}, Start G s T M → s < 2 ^ T.n →
  ∀ var : Nat → Nat, wp p (fun t => ∃ x, G.Best s x κ ∧ G.observables x = t.var 15) ⟨var, M, T.size⟩

private theorem load_sound {last : Stmt} {κ : Nat} {R : Nat → Nat → State → Prop} (reads : ∀ G s T, Reads G s T last R κ) :
    Sound (load (judge last)) κ := by
  intro G s T M st hs var
  obtain ⟨_, _, _, _, _, _⟩ := st.loaded.ok
  obtain ⟨m0, m1, m2, m3, m5, m6⟩ := st.first
  unfold load
  walk [m0, m1, m2, m3, m5, m6]
  exact ⟨by omega, by omega, by omega, by omega, by omega, by omega, by omega,
    judge_wp st hs (reads G s T) rfl rfl (by simp [write]) (by simp [write]) (by simp [write]) (by simp [write]) (by simp [write])
      (by simp [write]) (by simp [write]) fun _ x _ _ j _ => ⟨x, j.best, j.obs⟩⟩

/-- **What the program guarantees.**  The edges that it was given are a correction of minimum weight. -/
theorem program_sound : Sound program 0 := load_sound answer_reads

end DecoderProof.Checker
