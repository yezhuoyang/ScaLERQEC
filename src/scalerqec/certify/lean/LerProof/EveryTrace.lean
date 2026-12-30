import LerProof.EveryLegs
/-!
# The curve of a set of errors

A trail from side to side is a curve of the graph (`Trail.curve`), and what `Lonely` needs of it follows from numbers only: the errors and the additional step cost less than
`matching` allows (`traced`).
-/
namespace LerProof.Memory.Ways
open DecoderProof

variable {W : Weights} {d r : Nat}

/-! ## Levels, places and weights -/

/-- The level of a node. -/
def nodeLevel (d r a : Nat) : Nat := if a = (net d r).near then 0 else if a = (net d r).far then d else (place d r a).1

theorem level_near : nodeLevel d r (heavy W d r).near = 0 := if_pos rfl
theorem level_far : nodeLevel d r (heavy W d r).far = d := by
  show nodeLevel d r (net d r).far = d
  rw [nodeLevel, if_neg (by simp only [Net.far, Net.near]; omega), if_pos rfl]
theorem level_inner {a : Nat} (h : a < (net d r).n) : nodeLevel d r a = (place d r a).1 := by
  rw [nodeLevel, if_neg (by simp only [Net.near]; omega), if_neg (by simp only [Net.far]; omega)]

theorem level_first (odd : d % 2 = 1) (hd : 2 ≤ d) {e : Point × Point} (he : e ∈ steps d r) : nodeLevel d r (Memory.number d r e.1) = e.1.1 := by
  obtain ⟨h₁, h₂, h₃, h₄, -⟩ := ends_cases (r := r) odd hd he
  unfold nodeLevel
  by_cases z : e.1.1 = 0
  · rw [if_pos (h₃.2 z), z]
  · rw [if_neg fun h => z (h₃.1 h), if_neg h₂, h₄ (h₁.2 (by omega))]

theorem level_second (odd : d % 2 = 1) (hd : 2 ≤ d) {e : Point × Point} (he : e ∈ steps d r) : nodeLevel d r (Memory.number d r e.2) = e.2.1 := by
  obtain ⟨-, -, -, -, h₅, h₆, h₇, h₈⟩ := ends_cases (r := r) odd hd he
  have := (step_ends odd he).2.2.1
  unfold nodeLevel
  rw [if_neg h₆]
  by_cases z : e.2.1 = d
  · rw [if_pos (h₇.2 z), z]
  · rw [if_neg fun h => z (h₇.1 h), h₈ (h₅.2 (by omega))]

theorem step_joins {e : Point × Point} (he : e ∈ steps d r) : (heavy W d r).joins (index d r e) (Memory.number d r e.1) (Memory.number d r e.2) = true := by
  show (net d r).joins _ _ _ = true
  simp only [Net.joins, net_u he, net_v he, beq_self_eq_true, Bool.and_self, Bool.true_or, Bool.and_true, decide_eq_true_eq]
  exact index_lt he

theorem link_joins {P Q : Point} (h : Beside d r P Q) : (heavy W d r).joins (link d r P Q) (Memory.number d r P) (Memory.number d r Q) = true := by
  unfold link
  split
  · next he => exact step_joins he
  · next he => rw [Net.joins_symm]; exact step_joins (h.resolve_left he)

/-- What the numbers of the weights have to fulfil, for sets of `h` errors that cost at most `j`: all steps to another level weigh the same, two additional steps cost too much, `C'` weighs
less than the errors, and `c` is what the errors weigh more than a step beside them. -/
def _root_.LerProof.Memory.Weights.Plain (W : Weights) (d h j c : Nat) : Prop :=
  W.Good ∧ (∀ δ ∈ kinds, δ.1 = 1 → W.kind δ = W.level) ∧ (j < 2 * W.kind (0, 0, 1) ∧ j < 2 * W.kind (0, 1, 0) ∧ j < W.kind (0, 0, 1) + W.kind (0, 1, 0)) ∧
    W.height d d + j < h * max (W.side + W.side) (W.level + W.level) ∧ j + c ≤ max (W.side + W.side) (W.level + W.level)

instance (d h j c : Nat) : Decidable (W.Plain d h j c) := by unfold Weights.Plain; infer_instance

theorem weight_up (odd : d % 2 = 1) (flat : ∀ δ ∈ kinds, δ.1 = 1 → W.kind δ = W.level) {e : Point × Point} (he : e ∈ steps d r) (up : e.2.1 = e.1.1 + 1) : W.weight d e = W.ledge d e.1.1 := by
  obtain ⟨δ, hδ, h, _⟩ := (mem_steps odd).1 he
  have one : δ.1 = 1 := by have : e.2.1 = e.1.1 + δ.1 := congrArg Prod.fst h; omega
  rw [show e = (e.1, shift e.1 δ) from Prod.ext rfl h, weight_shift]
  simp only [Weights.heft, Weights.ledge, one, flat δ hδ one]

theorem weight_beside (odd : d % 2 = 1) {P Q : Point} (h : Beside d r P Q) (level : P.1 = Q.1) (pos : 1 ≤ P.1) (low : P.1 < d) : (heavy W d r).w (link d r P Q) = W.extra P Q := by
  have one {P Q : Point} (h : (P, Q) ∈ steps d r) (level : P.1 = Q.1) (pos : 1 ≤ P.1) (low : P.1 < d) : W.weight d (P, Q) = W.extra P Q := by
    obtain ⟨δ, hδ, h, _⟩ := (mem_steps odd).1 h
    simp only at h
    subst h
    rw [weight_shift]
    have zero : δ.1 = 0 := by simp only [shift] at level; omega
    simp only [kinds, List.mem_cons, List.not_mem_nil, or_false] at hδ
    unfold Weights.heft Weights.extra shift
    rcases hδ with rfl | rfl | rfl | rfl | rfl | rfl <;> first | (exact absurd zero (by decide)) | skip
    · rw [if_neg (by simp only; omega), if_pos (by simp only [Nat.add_zero])]
    · rw [if_neg (by simp only; omega), if_neg (by simp only; omega)]
  unfold link
  split
  · next he => rw [heavy_w he]; exact one he level pos low
  · next he =>
    have he := h.resolve_left he
    rw [heavy_w he, one he level.symm (level ▸ pos) (level ▸ low)]
    unfold Weights.extra
    by_cases e : P.2.1 = Q.2.1
    · rw [if_pos e, if_pos e.symm]
    · rw [if_neg e, if_neg fun h => e h.symm]

/-! ## The curve -/

namespace Trail
variable {P : Point} {S : List Leg} {X : List Hop}

theorem first_level (t : Trail d r 0 P S X) {l : Nat} (hl : l < d) : ((S.getD l default).1, (S.getD l default).2.1) ∈ steps d r ∧ (S.getD l default).1.1 = l ∧ (S.getD l default).2.1.1 = l + 1 := by
  simpa using t.step_at l (Nat.zero_le _) hl

/-- **The curve of a trail** with at most one additional step. -/
def curve (W : Weights) (t : Trail d r 0 P S X) (few : X.length ≤ 1) (odd : d % 2 = 1) (hd : 3 ≤ d) : Curve (heavy W d r) (nodeLevel d r) d where
  lo l := Memory.number d r (S.getD l default).1
  hi l := Memory.number d r (S.getD l default).2.1
  step l := index d r ((S.getD l default).1, (S.getD l default).2.1)
  err l := (S.getD l default).2.2
  extra := X.head?.map fun x => (x.1, link d r x.2.1 x.2.2)
  begins := by
    obtain ⟨h, zero, _⟩ := t.first_level (show 0 < d by omega)
    exact (ends_cases odd (by omega) h).2.2.1.2 zero
  ends l e := by
    obtain ⟨h, _, one⟩ := t.first_level (show l < d by omega)
    exact (ends_cases odd (by omega) h).2.2.2.2.2.2.1.2 (one.trans e)
  join l hl := step_joins (t.first_level hl).1
  low l hl := by rw [level_first odd (by omega) (t.first_level hl).1]; exact (t.first_level hl).2.1
  high l hl := by rw [level_second odd (by omega) (t.first_level hl).1]; exact (t.first_level hl).2.2
  inner l hl := by
    obtain ⟨h, _, one⟩ := t.first_level (show l < d by omega)
    obtain ⟨h', zero, _⟩ := t.first_level hl
    exact ⟨(ends_cases odd (by omega) h).2.2.2.2.1.2 (by simp only; omega), (ends_cases odd (by omega) h').1.2 (by simp only; omega)⟩
  link l hl := by
    rcases t.joined l (Nat.zero_le _) hl with e | mem
    · simp only [Nat.sub_zero] at e; exact .inl (congrArg _ e)
    · simp only [Nat.sub_zero] at mem
      obtain ⟨-, -, -, -, -, beside, -⟩ := t.hops _ mem
      match X, mem, few with
      | [x], mem, _ => obtain rfl := List.mem_singleton.1 mem; exact .inr ⟨_, rfl, link_joins beside⟩
      | _ :: _ :: _, _, few => exact absurd few (by simp)
  spare l i h := by
    match X, t, h with
    | [], _, h => cases h
    | x :: X, t, h =>
      obtain ⟨-, pos, low, -, -, beside, second, -, first⟩ := t.hops x List.mem_cons_self
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj h)
      have first := first (by omega)
      simp only [Nat.sub_zero] at first second
      refine ⟨pos, low, ?_⟩
      rw [← first, ← second]
      exact link_joins beside

variable {t : Trail d r 0 P S X} {few : X.length ≤ 1} {odd : d % 2 = 1} {hd : 3 ≤ d}

theorem curve_errors : (t.curve W few odd hd).errors = (marked S).map (index d r) := by
  rw [t.marked_eq, List.map_map, Curve.errors, List.range_eq_range']
  rfl

/-- A sum over the levels of the errors. -/
theorem marked_sum (t : Trail d r 0 P S X) (f : Nat → Nat) : ((nsum (marked S) fun e => f e.1.1 : Nat) : Int) = lsum d fun l => if (S.getD l default).2.2 then (f l : Int) else 0 := by
  have go : ∀ n ≤ d, ((nsum (((List.range n).filter fun k => (S.getD k default).2.2).map fun k => ((S.getD k default).1, (S.getD k default).2.1)) fun e => f e.1.1 : Nat) : Int) =
      lsum n fun l => if (S.getD l default).2.2 then (f l : Int) else 0 := by
    intro n
    induction n with
    | zero => exact fun _ => rfl
    | succ n ih =>
      intro hn
      have level := (t.first_level (show n < d by omega)).2.1
      rw [lsum, ← ih (by omega), List.range_succ, List.filter_append, List.map_append, nsum_append]
      by_cases e : (S.getD n default).2.2 = true
      · rw [if_pos e, List.filter_cons, if_pos e, List.filter_nil, List.map_cons, List.map_nil, nsum_cons, nsum_nil, level]; omega
      · rw [if_neg e, List.filter_cons, if_neg e, List.filter_nil, List.map_nil, nsum_nil]; omega
  rw [t.marked_eq, ← go d (Nat.le_refl _), List.range_eq_range']
  rfl

theorem curve_toll : (t.curve W few odd hd).toll = nsum X fun x => W.extra x.2.1 x.2.2 := by
  match X, t, few with
  | [], _, _ => rfl
  | [x], t, _ =>
    obtain ⟨-, pos, low, one, two, beside, -⟩ := t.hops x List.mem_cons_self
    show (heavy W d r).w (link d r x.2.1 x.2.2) = _ + 0
    rw [weight_beside odd beside (one.trans two.symm) (by omega) (by omega), Nat.add_zero]
  | _ :: _ :: _, _, few => exact absurd few (by simp)
end Trail

theorem height_sum (n : Nat) : ((W.height d n : Nat) : Int) = lsum n fun l => (W.ledge d l : Int) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [lsum, ← ih, Weights.height, Int.natCast_add]

private theorem sum_nsum {α : Type} (l : List α) (f : α → Nat) : (l.map f).sum = nsum l f := by
  induction l with
  | nil => rfl
  | cons e l ih => rw [List.map_cons, List.sum_cons, nsum_cons, ih]
private theorem ones {α : Type} (l : List α) : (nsum l fun _ => 1) = l.length := by
  induction l with
  | nil => rfl
  | cons e l ih => rw [nsum_cons, ih, List.length_cons, Nat.add_comm]

/-- What is known about the curve of the errors `T`. -/
structure Traced (W : Weights) (d r h : Nat) (c : Nat) (T : List (Point × Point)) (K : Curve (heavy W d r) (nodeLevel d r) d) : Prop where
  errors : K.errors = T.map (index d r)
  word : K.word = Word.of (spell W (0, 0, 0) none T).1 (spell W (0, 0, 0) none T).2.1 (spell W (0, 0, 0) none T).2.2
  mask : (spell W (0, 0, 0) none T).1 < 2 ^ d
  weigh : ∀ l < d, (heavy W d r).w (K.step l) = W.ledge d l
  wins : 0 < K.slack (W.ledge d)
  count : K.count = h
  small : ∀ l < d, K.err l = true → (K.toll : Int) + c ≤ 2 * W.ledge d l

/-- **The curve of a set of errors.** -/
theorem traced {h j c : Nat} (plain : W.Plain d h j c) (odd : d % 2 = 1) (hd : 3 ≤ d) (h₀ : 0 < h) {T : List (Point × Point)} (all : ∀ e ∈ T, e ∈ steps d r) (rise : Rising 0 T) (within : Within W d h j none 0 T) :
    ∃ (P : Point) (S : List Leg) (X : List Hop) (t : Trail d r 0 P S X) (few : X.length ≤ 1), Traced W d r h c T (t.curve W few odd hd) := by
  obtain ⟨good, flat, ⟨two₁, two₂, two₃⟩, wins, tie⟩ := plain
  obtain ⟨x, gaps, le, len⟩ := within
  have pos₁ := (good.2 (0, 0, 1) (by decide)).1
  have pos₂ := (good.2 (0, 1, 0) (by decide)).1
  obtain ⟨P, S, X, t, same, sum, last⟩ := trail_of (W := W) odd ⟨pos₁, pos₂⟩ (T := T) (by rintro rfl; simp at len; omega) all rise gaps
  have steep : W.steep = W.level := by
    unfold Weights.steep
    rw [flat (1, 0, 0) (by decide) rfl, flat (1, 1, 1) (by decide) rfl, flat (1, 1, 0) (by decide) rfl, flat (1, 0, 1) (by decide) rfl]; simp
  have extra (P Q : Point) : 0 < W.extra P Q ∧ (W.extra P Q = W.kind (0, 0, 1) ∨ W.extra P Q = W.kind (0, 1, 0)) := by unfold Weights.extra; split <;> omega
  have few : X.length ≤ 1 := by
    match X, sum with
    | [], _ => simp
    | [x], _ => simp
    | y :: z :: X, sum =>
      simp only [nsum_cons] at sum
      have a := (extra y.2.1 y.2.2).2
      have b := (extra z.2.1 z.2.2).2
      omega
  -- the losses on the levels
  generalize hM : max (W.side + W.side) (W.level + W.level) = M at *
  have loss (l : Nat) : W.loss d l + 2 * W.ledge d l = M := by
    unfold Weights.loss Weights.stage Weights.ledge
    rw [steep, hM]
    split <;> omega
  have losses : (T.map fun e => W.loss d e.1.1).sum = nsum T fun e => W.loss d e.1.1 := sum_nsum _ _
  have number : (nsum T fun _ => 1) = h := by rw [← len, Nat.zero_add, ones]
  have total : nsum T (fun e => W.loss d e.1.1) + nsum T (fun e => 2 * W.ledge d e.1.1) = h * M := by
    rw [← nsum_add, nsum_congr fun e _ => (loss e.1.1).trans (Nat.mul_one M).symm, nsum_mul, number, Nat.mul_comm]
  rw [losses] at le
  have two := t.marked_sum fun l => 2 * W.ledge d l
  have toll := Trail.curve_toll (W := W) (t := t) (few := few) (odd := odd) (hd := hd)
  rw [sum] at toll
  refine ⟨P, S, X, t, few, ?_, ?_, ?_, fun l hl => ?_, ?_, ?_, fun l hl e => ?_⟩
  · rw [Trail.curve_errors, same]
  · obtain ⟨m, value, bits⟩ := t.mask_bit
    rw [same, Nat.pow_zero, Nat.one_mul] at value
    have mask : (spell W (0, 0, 0) none T).1 = m := by rw [spell_mask, value, Nat.zero_add]
    unfold Curve.word Word.of
    rw [mask, last, toll]
    congr 1
    · funext i; exact (bits i).symm
    · match X, few with
      | [], _ => rfl
      | [x], _ => rfl
      | _ :: _ :: _, few => exact absurd few (by simp)
    · rw [← sum]
      match X, few with
      | [], _ => rfl
      | [x], _ => rfl
      | _ :: _ :: _, few => exact absurd few (by simp)
  · obtain ⟨m, value, bits⟩ := t.mask_bit
    rw [same, Nat.pow_zero, Nat.one_mul] at value
    rw [spell_mask, value, Nat.zero_add]
    refine Nat.lt_pow_two_of_testBit _ fun i hi => ?_
    have := t.length
    rw [bits, List.getD_eq_getElem?_getD, List.getElem?_eq_none (by omega)]; rfl
  · obtain ⟨he, zero, one⟩ := t.first_level hl
    exact (heavy_w he).trans ((weight_up odd flat he (by simp only; omega)).trans (by rw [zero]))
  · -- what `C'` weighs less than the errors
    have height := height_sum (W := W) (d := d) d
    have split : lsum d ((t.curve W few odd hd).side (W.ledge d)) = (lsum d fun l => if (S.getD l default).2.2 then ((2 * W.ledge d l : Nat) : Int) else 0) - lsum d fun l => (W.ledge d l : Int) := by
      rw [← lsum_sub]
      refine lsum_congr fun l _ => ?_
      show (if (S.getD l default).2.2 = true then _ else _) = _
      split <;> omega
    rw [Curve.slack, split, ← two, ← height, toll, same]
    omega
  · have := t.marked_sum fun _ => 1
    rw [same, number] at this
    rw [this]; rfl
  · -- the loss of one error
    have one : W.loss d l ≤ nsum T fun e => W.loss d e.1.1 := by
      have a := t.marked_sum fun l => W.loss d l
      rw [same] at a
      have b := lsum_one hl (W.loss d l : Int)
      have c : (lsum d fun k => if k = l then (W.loss d l : Int) else 0) ≤ lsum d fun k => if (S.getD k default).2.2 then (W.loss d k : Int) else 0 := by
        refine lsum_le fun k _ => ?_
        by_cases h : k = l
        · subst h; rw [if_pos rfl]; exact Int.le_of_eq (if_pos e).symm
        · rw [if_neg h]; split <;> omega
      omega
    have := loss l
    rw [toll]; omega
end LerProof.Memory.Ways
