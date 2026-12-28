import LerProof.EveryTwins
import LerProof.EverySteps
/-!
# The repetition code: a lower end for every decoder, for every distance

Two kinds of chains are split into halves (`Net.halves`), for odd `d = 2 k - 1`:

* the `d` qubits in one round: `k` of them flip, or the other `k - 1`;
* the qubits before a check in one round, a result of this check, and the qubits behind it in the next round (or the other
  way round), which are `2 k` edges: `k` qubits flip, or the other `k - 1` and the result.

A chain of the second kind is counted if the first qubit behind the check is one of the `k`, and one before the check is, too.
Then all these sets are different, and there are `(1 + d (r - 1))` times `choose d k` chains.
-/
namespace LerProof
open DecoderProof
namespace Lower

/-- Qubit `q` in round `t`, and the result of check `i` in round `t`, where check `i` compares the qubits `i - 1` and `i`. -/
def qubit (d t q : Nat) : Nat := (2 * d - 1) * t + q
def result (d t i : Nat) : Nat := (2 * d - 1) * t + (d - 1 + i)

/-- Round `t`, the word that says which qubits belong to the first half, and for a chain of the second kind the check and
whether the qubits before it are in round `t` (or in round `t + 1`). -/
abbrev Chain := Nat × List Bool × Option (Nat × Bool)

/-- The round of qubit `q`. -/
def round (x : Chain) (q : Nat) : Nat :=
  match x.2.2 with
  | none => x.1
  | some (i, up) => if decide (q < i) = up then x.1 else x.1 + 1

/-- The result on the chain. -/
def turn (d : Nat) (x : Chain) : List Nat :=
  match x.2.2 with
  | none => []
  | some (i, _) => [result d x.1 i]

/-- The two halves. -/
def half (d : Nat) (x : Chain) (b : Bool) : List Nat :=
  (((List.range d).filter fun q => letter x.2.1 q == b).map fun q => qubit d (round x q) q) ++ if b then [] else turn d x

/-- The checks where a word can turn: a letter `true` with another one before it. -/
def cuts (d : Nat) (w : List Bool) : List Nat := (List.range d).filter fun i => letter w i && (List.range i).any (letter w)

def chains (d r k : Nat) : List Chain :=
  (List.range r).flatMap fun t => (words d k).flatMap fun w =>
    (t, w, none) :: if t + 1 < r then (cuts d w).flatMap fun i => [(t, w, some (i, true)), (t, w, some (i, false))] else []

/-- All numbers with `f` but the first one. -/
theorem later_length (f : Nat → Bool) (n : Nat) :
    ((List.range n).filter fun i => f i && (List.range i).any f).length = ((List.range n).filter f).length - 1 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    have some : (List.range n).any f = decide (0 < ((List.range n).filter f).length) := by
      rw [Bool.eq_iff_iff, decide_eq_true_eq, List.length_pos_iff_exists_mem, List.any_eq_true]
      simp [List.mem_filter]
    rw [List.range_succ, List.filter_append, List.filter_append, List.length_append, List.length_append, ih]
    cases h : f n
    · simp [h]
    · by_cases c : 0 < ((List.range n).filter f).length
      · simp [h, some, c]; omega
      · simp [h, some, c]; omega

theorem cuts_length {d k : Nat} {w : List Bool} (h : w ∈ words d k) : (cuts d w).length = k - 1 := by
  obtain ⟨len, count⟩ := mem_words h
  rw [cuts, later_length, ← count, ← count_positions w true, len]
  simp

theorem chains_length {d r k : Nat} (hr : 1 ≤ r) (hk : 1 ≤ k) (hd : d + 1 = 2 * k) :
    (chains d r k).length = (1 + d * (r - 1)) * choose d k := by
  obtain ⟨s, rfl⟩ : ∃ s, r = s + 1 := ⟨r - 1, by omega⟩
  have each (t : Nat) (n : Nat) (hn : n = if t + 1 < s + 1 then 2 * (k - 1) else 0) :
      ((words d k).flatMap fun w => (t, w, none) :: if t + 1 < s + 1 then
        (cuts d w).flatMap fun i => [(t, w, some (i, true)), (t, w, some (i, false))] else [] : List Chain).length = choose d k * (1 + n) := by
    rw [List.length_flatMap, ← words_length]
    have : ∀ l : List (List Bool), (∀ w ∈ l, w ∈ words d k) → (l.map fun w => ((t, w, none) :: if t + 1 < s + 1 then
        (cuts d w).flatMap fun i => [(t, w, some (i, true)), (t, w, some (i, false))] else [] : List Chain).length).sum = l.length * (1 + n) := by
      intro l hl
      induction l with
      | nil => simp
      | cons w l ih =>
        obtain ⟨hw, hl⟩ := List.forall_mem_cons.1 hl
        rw [List.map_cons, List.sum_cons, ih hl, List.length_cons, List.length_cons, Nat.add_mul, hn]
        split
        · rw [List.length_flatMap]
          have two : ((cuts d w).map fun i => ([(t, w, some (i, true)), (t, w, some (i, false))] : List Chain).length).sum = 2 * (k - 1) := by
            show ((cuts d w).map fun _ => 2).sum = _
            rw [List.map_const', List.sum_replicate_nat, cuts_length hw, Nat.mul_comm]
          rw [two]; omega
        · simp; omega
    exact this _ fun _ h => h
  rw [chains, List.range_succ, List.flatMap_append, List.length_append, List.length_flatMap]
  have : ∀ l : List Nat, (∀ t ∈ l, t < s) → (l.map fun t => ((words d k).flatMap fun w => (t, w, none) :: if t + 1 < s + 1 then
        (cuts d w).flatMap fun i => [(t, w, some (i, true)), (t, w, some (i, false))] else [] : List Chain).length).sum =
          l.length * (choose d k * d) := by
    intro l hl
    induction l with
    | nil => simp
    | cons t l ih =>
      obtain ⟨ht, hl⟩ := List.forall_mem_cons.1 hl
      rw [List.map_cons, List.sum_cons, ih hl, each t (2 * (k - 1)) (by rw [if_pos (by omega)]), List.length_cons, Nat.add_mul,
        show 1 + 2 * (k - 1) = d by omega]
      omega
  rw [this _ fun t h => List.mem_range.1 h, List.length_range, List.flatMap_singleton, each s 0 (by rw [if_neg (by omega)])]
  simp only [Nat.add_sub_cancel]; grind

theorem letters (w : List Bool) : w.count true + w.count false = w.length := by
  induction w with
  | nil => rfl
  | cons c w ih => cases c <;> simp <;> omega

/-- What is known about a chain of the list. -/
structure In (d r k : Nat) (x : Chain) : Prop where
  time : x.1 < r
  len : x.2.1.length = d
  count : x.2.1.count true = k
  cut : ∀ i up, x.2.2 = some (i, up) → i < d ∧ x.1 + 1 < r ∧ letter x.2.1 i = true ∧ ∃ q < i, letter x.2.1 q = true

theorem mem_chains {d r k : Nat} {x : Chain} (h : x ∈ chains d r k) : In d r k x := by
  simp only [chains, List.mem_flatMap, List.mem_range, List.mem_cons] at h
  obtain ⟨t, ht, w, hw, h⟩ := h
  obtain ⟨len, count⟩ := mem_words hw
  rcases h with rfl | h
  · exact ⟨ht, len, count, nofun⟩
  · split at h
    · next more =>
      simp only [cuts, List.mem_flatMap, List.mem_filter, List.mem_range, Bool.and_eq_true, List.any_eq_true, List.mem_cons,
        List.not_mem_nil, or_false] at h
      obtain ⟨i, ⟨hi, one, q, hq, before⟩, rfl | rfl⟩ := h <;> refine ⟨ht, len, count, fun i' up e => ?_⟩ <;> cases e <;>
        exact ⟨hi, more, one, q, hq, before⟩
    · cases h

theorem chains_nodup (d r k : Nat) : (chains d r k).Nodup := by
  refine Memory.nodup_flatMap List.nodup_range (fun t _ => Memory.nodup_flatMap (words_nodup d k) (fun w _ => ?_) fun w _ w' _ x hx hx' => ?_)
    fun t _ t' _ x hx hx' => ?_
  · refine List.nodup_cons.2 ⟨fun h => ?_, ?_⟩
    · split at h
      · simp at h
      · cases h
    · split
      · refine Memory.nodup_flatMap (List.nodup_range.filter _) (fun i _ => by simp) fun i _ i' _ x hx hx' => ?_
        simp only [List.mem_cons, List.not_mem_nil, or_false] at hx hx'
        rcases hx with rfl | rfl <;> rcases hx' with h | h <;> cases h <;> rfl
      · exact .nil
  · have own {w : List Bool} (h : x ∈ (t, w, none) :: if t + 1 < r then
        (cuts d w).flatMap fun i => [(t, w, some (i, true)), (t, w, some (i, false))] else ([] : List Chain)) : x.2.1 = w := by
      rcases List.mem_cons.1 h with rfl | h
      · rfl
      · split at h
        · obtain ⟨i, _, h⟩ := List.mem_flatMap.1 h
          simp only [List.mem_cons, List.not_mem_nil, or_false] at h
          rcases h with rfl | rfl <;> rfl
        · cases h
    exact (own hx).symm.trans (own hx')
  · have own {t : Nat} (h : x ∈ (words d k).flatMap fun w => (t, w, none) :: if t + 1 < r then
        (cuts d w).flatMap fun i => [(t, w, some (i, true)), (t, w, some (i, false))] else ([] : List Chain)) : x.1 = t := by
      obtain ⟨w, _, h⟩ := List.mem_flatMap.1 h
      rcases List.mem_cons.1 h with rfl | h
      · rfl
      · split at h
        · obtain ⟨i, _, h⟩ := List.mem_flatMap.1 h
          simp only [List.mem_cons, List.not_mem_nil, or_false] at h
          rcases h with rfl | rfl <;> rfl
        · cases h
    exact (own hx).symm.trans (own hx')

/-! ## The halves are different -/

theorem mem_half {d : Nat} {x : Chain} {b : Bool} {j : Nat} :
    j ∈ half d x b ↔ (∃ q < d, letter x.2.1 q = b ∧ j = qubit d (round x q) q) ∨
      (b = false ∧ ∃ i up, x.2.2 = some (i, up) ∧ j = result d x.1 i) := by
  have first : j ∈ ((List.range d).filter fun q => letter x.2.1 q == b).map (fun q => qubit d (round x q) q) ↔
      ∃ q < d, letter x.2.1 q = b ∧ j = qubit d (round x q) q := by
    simp only [List.mem_map, List.mem_filter, List.mem_range, beq_iff_eq]
    exact ⟨fun ⟨q, ⟨h, l⟩, e⟩ => ⟨q, h, l, e.symm⟩, fun ⟨q, h, l, e⟩ => ⟨q, ⟨h, l⟩, e.symm⟩⟩
  rw [half, List.mem_append, first]
  refine or_congr Iff.rfl ?_
  cases b
  · obtain ⟨t, w, c⟩ := x
    rcases c with _ | ⟨i, up⟩
    · simp [turn]
    · simp only [turn, Bool.false_eq_true, if_false, List.mem_singleton, true_and]
      exact ⟨fun e => ⟨i, up, rfl, e⟩, fun ⟨i', up', e, h⟩ => by cases e; exact h⟩
  · simp

theorem qubit_inj {d t t' q q' : Nat} (hq : q < d) (hq' : q' < d) (h : qubit d t q = qubit d t' q') : t = t' ∧ q = q' := by
  have a := block_div t (show q < 2 * d - 1 by omega)
  have b := block_div t' (show q' < 2 * d - 1 by omega)
  have a' := block_mod t (show q < 2 * d - 1 by omega)
  have b' := block_mod t' (show q' < 2 * d - 1 by omega)
  unfold qubit at h
  rw [h] at a a'
  exact ⟨a.symm.trans b, a'.symm.trans b'⟩

theorem result_inj {d t t' i i' : Nat} (hi : i < d) (hi' : i' < d) (h : result d t i = result d t' i') : t = t' ∧ i = i' := by
  have a := block_div t (show d - 1 + i < 2 * d - 1 by omega)
  have b := block_div t' (show d - 1 + i' < 2 * d - 1 by omega)
  have a' := block_mod t (show d - 1 + i < 2 * d - 1 by omega)
  have b' := block_mod t' (show d - 1 + i' < 2 * d - 1 by omega)
  unfold result at h
  rw [h] at a a'
  exact ⟨a.symm.trans b, by have := a'.symm.trans b'; omega⟩

theorem qubit_ne_result {d t t' q i : Nat} (hq : q < d) (hi : 1 ≤ i) (hi' : i < d) : qubit d t q ≠ result d t' i := fun h => by
  have a' := block_mod t (show q < 2 * d - 1 by omega)
  have b' := block_mod t' (show d - 1 + i < 2 * d - 1 by omega)
  unfold qubit result at h
  rw [h] at a'
  have := a'.symm.trans b'; omega

section
variable {d r k : Nat} {x : Chain} (hx : In d r k x)
include hx

theorem In.pos {i : Nat} {up : Bool} (h : x.2.2 = some (i, up)) : 1 ≤ i ∧ i < d := by
  obtain ⟨hi, _, _, q, hq, _⟩ := hx.cut i up h; omega

theorem qubit_mem {b : Bool} {t q : Nat} (hq : q < d) : qubit d t q ∈ half d x b ↔ letter x.2.1 q = b ∧ t = round x q := by
  rw [mem_half]
  constructor
  · rintro (⟨q', hq', l, e⟩ | ⟨_, i, up, c, e⟩)
    · obtain ⟨rfl, rfl⟩ := qubit_inj hq hq' e; exact ⟨l, rfl⟩
    · exact absurd e (qubit_ne_result hq (hx.pos c).1 (hx.pos c).2)
  · rintro ⟨l, rfl⟩; exact .inl ⟨q, hq, l, rfl⟩

theorem result_mem {b : Bool} {t i : Nat} (hi : 1 ≤ i) (hi' : i < d) :
    result d t i ∈ half d x b ↔ b = false ∧ t = x.1 ∧ ∃ up, x.2.2 = some (i, up) := by
  rw [mem_half]
  constructor
  · rintro (⟨q', hq', l, e⟩ | ⟨h, i', up, c, e⟩)
    · exact absurd e.symm (qubit_ne_result hq' hi hi')
    · obtain ⟨rfl, rfl⟩ := result_inj hi' (hx.pos c).2 e; exact ⟨h, rfl, up, c⟩
  · rintro ⟨h, rfl, up, c⟩; exact .inr ⟨h, i, up, c, rfl⟩

/-- A letter of each kind. -/
theorem In.has (hk : 2 ≤ k) (hd : d + 1 = 2 * k) (b : Bool) : ∃ q < d, letter x.2.1 q = b := by
  have n := count_positions x.2.1 b
  have all := letters x.2.1
  have pos : 0 < x.2.1.count b := by have := hx.len; have := hx.count; cases b <;> omega
  rw [← n] at pos
  obtain ⟨q, hq⟩ := List.exists_mem_of_length_pos pos
  simp only [List.mem_filter, List.mem_range, beq_iff_eq, hx.len] at hq
  exact ⟨q, hq⟩

omit hx in
/-- **From its edges one can tell which half of which chain a set is.** -/
theorem half_inj (hk : 2 ≤ k) (hd : d + 1 = 2 * k) {x y : Chain} (hx : In d r k x) (hy : In d r k y) {b b' : Bool}
    (same : ∀ j, j ∈ half d x b ↔ j ∈ half d y b') : x = y ∧ b = b' := by
  have Q (q : Nat) (hq : q < d) (t : Nat) := (qubit_mem hx (b := b) (t := t) hq).symm.trans ((same _).trans (qubit_mem hy hq))
  have R (i : Nat) (hi : 1 ≤ i) (hi' : i < d) (t : Nat) := (result_mem hx (b := b) (t := t) hi hi').symm.trans ((same _).trans (result_mem hy hi hi'))
  -- the letters
  have L : ∀ q < d, (letter x.2.1 q = b ↔ letter y.2.1 q = b') := fun q hq =>
    ⟨fun h => ((Q q hq _).1 ⟨h, rfl⟩).1, fun h => ((Q q hq _).2 ⟨h, rfl⟩).1⟩
  have side : b = b' := by
    refine Classical.byContradiction fun ne => ?_
    have e : ((List.range d).filter fun q => letter x.2.1 q == b) = (List.range d).filter fun q => letter y.2.1 q == b' :=
      List.filter_congr fun q hq => by
        have := L q (List.mem_range.1 hq)
        rw [Bool.eq_iff_iff, beq_iff_eq, beq_iff_eq]; exact this
    have n := count_positions x.2.1 b
    have n' := count_positions y.2.1 b'
    rw [hx.len, e] at n
    rw [hy.len, n] at n'
    have := letters x.2.1; have := letters y.2.1; have := hx.len; have := hy.len; have := hx.count; have := hy.count
    cases b <;> cases b' <;> first | exact ne rfl | omega
  subst side
  obtain ⟨t, w, c⟩ := x
  obtain ⟨t', w', c'⟩ := y
  have word : w = w' := word_ext (hx.len.trans hy.len.symm) fun q hq => by
    have := L q (hx.len ▸ hq)
    simp only at this
    cases h : letter w q <;> cases h' : letter w' q <;> cases b <;> simp_all
  subst word
  simp only at L Q R
  have T : ∀ q < d, letter w q = b → round (t, w, c) q = round (t', w, c') q := fun q hq h => ((Q q hq _).1 ⟨h, rfl⟩).2
  obtain ⟨q₀, hq₀, h₀⟩ := hx.has hk hd b
  refine ⟨?_, rfl⟩
  cases b with
  | false =>
    rcases c with _ | ⟨i, up⟩ <;> rcases c' with _ | ⟨i', up'⟩
    · have := T q₀ hq₀ h₀; simp only [round] at this; rw [this]
    · obtain ⟨_, _, up, h⟩ := (R i' (hy.pos rfl).1 (hy.pos rfl).2 t').2 ⟨rfl, rfl, up', rfl⟩; cases h
    · obtain ⟨_, _, up, h⟩ := (R i (hx.pos rfl).1 (hx.pos rfl).2 t).1 ⟨rfl, rfl, up, rfl⟩; cases h
    · obtain ⟨_, rfl, _, h⟩ := (R i (hx.pos rfl).1 (hx.pos rfl).2 t).1 ⟨rfl, rfl, up, rfl⟩
      cases h
      have := T q₀ hq₀ h₀
      simp only [round] at this
      cases up <;> cases up' <;> first | rfl | (by_cases l : q₀ < i <;> simp [l] at this)
  | true =>
    rcases c with _ | ⟨i, up⟩ <;> rcases c' with _ | ⟨i', up'⟩
    · have := T q₀ hq₀ h₀; simp only [round] at this; rw [this]
    · obtain ⟨hi, _, one, q, hq, before⟩ := hy.cut i' up' rfl
      have a := T i' hi one
      have b := T q (by omega) before
      simp only [round, hq, Nat.lt_irrefl, decide_true, decide_false] at a b
      cases up' <;> simp at a b <;> omega
    · obtain ⟨hi, _, one, q, hq, before⟩ := hx.cut i up rfl
      have a := T i hi one
      have b := T q (by omega) before
      simp only [round, hq, Nat.lt_irrefl, decide_true, decide_false] at a b
      cases up <;> simp at a b <;> omega
    · obtain ⟨hi, _, one, q, hq, before⟩ := hx.cut i up rfl
      obtain ⟨hi', _, one', q', hq', before'⟩ := hy.cut i' up' rfl
      have a := T i hi one
      have b := T q (by omega) before
      have a' := T i' hi' one'
      have b' := T q' (by omega) before'
      simp only [round] at a b a' b'
      rcases Nat.lt_trichotomy i i' with l | rfl | l
      · have h₁ : q < i' := by omega
        cases up <;> cases up' <;> simp [l, hq, hq', h₁, Nat.lt_irrefl, Nat.not_lt.2 (Nat.le_of_lt l)] at a b a' b' <;> omega
      · cases up <;> cases up' <;> simp [hq, hq', Nat.lt_irrefl] at a b a' b' <;> first | (exfalso; omega) | rw [b] | rw [a] | rw [show t = t' by omega]
      · have h₁ : q' < i := by omega
        cases up <;> cases up' <;> simp [l, hq, hq', h₁, Nat.lt_irrefl, Nat.not_lt.2 (Nat.le_of_lt l)] at a b a' b' <;> omega

end

/-! ## Together they are a chain -/

/-- The place between the qubits `q - 1` and `q` in round `t`, or a side. -/
def place (e r t q : Nat) : Nat := if q = 0 then e * (r + 1) + 1 else if q = e + 1 then e * (r + 1) else e * t + (q - 1)

theorem inc_qubit {e r t q : Nat} (hq : q ≤ e) (a : Nat) :
    (repetition e r).inc (qubit (e + 1) t q) a = ((place e r t q == a) ^^ (place e r t (q + 1) == a)) := by
  have m := block_mod t (show q < 2 * e + 1 by omega)
  have d := block_div t (show q < 2 * e + 1 by omega)
  simp only [Net.inc, repetition, qubit, show 2 * (e + 1) - 1 = 2 * e + 1 by omega, m, d, place]
  congr 2
  · by_cases h : q = 0
    · simp [h]
    · simp [h, hq, show ¬ q = e + 1 by omega]
  · by_cases h : q < e
    · simp [h, show ¬ q = e by omega]
    · simp [show q = e by omega]

theorem inc_result {e r t i : Nat} (hi : 1 ≤ i) (hi' : i ≤ e) (a : Nat) :
    (repetition e r).inc (result (e + 1) t i) a = ((place e r t i == a) ^^ (place e r (t + 1) i == a)) := by
  have m := block_mod t (show e + i < 2 * e + 1 by omega)
  have d := block_div t (show e + i < 2 * e + 1 by omega)
  simp only [Net.inc, repetition, result, show 2 * (e + 1) - 1 = 2 * e + 1 by omega, Nat.add_sub_cancel, m, d, place]
  rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega),
    if_neg (by omega), show e + i - (e + 1) = i - 1 by omega]

/-- The qubits `s, …, s + n - 1` in one round. -/
theorem bd_segment {e r t : Nat} (s n : Nat) (h : s + n ≤ e + 1) (a : Nat) :
    (repetition e r).bd ((List.range' s n).map fun q => qubit (e + 1) t q) a = ((place e r t s == a) ^^ (place e r t (s + n) == a)) := by
  induction n generalizing s with
  | zero => simp [Net.bd]
  | succ n ih =>
    rw [List.range'_succ, List.map_cons, Net.bd, inc_qubit (by omega), ih (s + 1) (by omega), show s + 1 + n = s + (n + 1) by omega]
    simp

theorem bd_split (N : Net) (p : Nat → Bool) (f : Nat → Nat) (l : List Nat) (a : Nat) :
    (N.bd ((l.filter p).map f) a ^^ N.bd ((l.filter fun i => !p i).map f) a) = N.bd (l.map f) a := by
  induction l with
  | nil => rfl
  | cons i l ih =>
    rw [List.map_cons, Net.bd, ← ih]
    cases c : p i <;> simp only [List.filter, c, List.map_cons, Net.bd, Bool.not_true, Bool.not_false, Bool.xor_assoc, Bool.xor_left_comm]

theorem bd_halves {d r k e : Nat} (he : d = e + 1) {x : Chain} (hx : In d r k x) (a : Nat) :
    ((repetition e r).bd (half d x true) a ^^ (repetition e r).bd (half d x false) a) = ((e * (r + 1) + 1 == a) ^^ (e * (r + 1) == a)) := by
  subst he
  -- both halves of the qubits, and the result
  have both : ((repetition e r).bd (half (e + 1) x true) a ^^ (repetition e r).bd (half (e + 1) x false) a) =
      ((repetition e r).bd ((List.range (e + 1)).map fun q => qubit (e + 1) (round x q) q) a ^^ (repetition e r).bd (turn (e + 1) x) a) := by
    simp only [half, if_true, Bool.false_eq_true, if_false, Net.bd_append, List.append_nil]
    have h₁ : (List.range (e + 1)).filter (fun q => letter x.2.1 q == true) = (List.range (e + 1)).filter fun q => letter x.2.1 q :=
      List.filter_congr fun q _ => by cases letter x.2.1 q <;> rfl
    have h₂ : (List.range (e + 1)).filter (fun q => letter x.2.1 q == false) = (List.range (e + 1)).filter fun q => !letter x.2.1 q :=
      List.filter_congr fun q _ => by cases letter x.2.1 q <;> rfl
    rw [h₁, h₂, ← Bool.xor_assoc, bd_split]
  rw [both]
  have near (t : Nat) : place e r t 0 = e * (r + 1) + 1 := if_pos rfl
  have far (t : Nat) : place e r t (e + 1) = e * (r + 1) := by rw [place, if_neg (by omega), if_pos rfl]
  obtain ⟨t, w, c⟩ := x
  rcases c with _ | ⟨i, up⟩
  · have := bd_segment (e := e) (r := r) (t := t) 0 (e + 1) (by omega) a
    rw [← List.range_eq_range', Nat.zero_add, near, far] at this
    simp only [round, turn, Net.bd, Bool.xor_false]; exact this
  · obtain ⟨hi, hi'⟩ := hx.pos rfl
    have cut : List.range (e + 1) = List.range' 0 i ++ List.range' i (e + 1 - i) := by
      rw [List.range_eq_range', show List.range' i (e + 1 - i) = List.range' (0 + 1 * i) (e + 1 - i) by simp, List.range'_append]
      congr 1; omega
    have low (s : Nat) (h : ∀ q < i, round (t, w, some (i, up)) q = s) :
        ((List.range' 0 i).map fun q => qubit (e + 1) (round (t, w, some (i, up)) q) q) = (List.range' 0 i).map fun q => qubit (e + 1) s q :=
      List.map_congr_left fun q hq => by rw [h q (by have := List.mem_range'_1.1 hq; omega)]
    have high (s : Nat) (h : ∀ q, i ≤ q → round (t, w, some (i, up)) q = s) :
        ((List.range' i (e + 1 - i)).map fun q => qubit (e + 1) (round (t, w, some (i, up)) q) q) =
          (List.range' i (e + 1 - i)).map fun q => qubit (e + 1) s q :=
      List.map_congr_left fun q hq => by rw [h q (List.mem_range'_1.1 hq).1]
    have first (s : Nat) := bd_segment (e := e) (r := r) (t := s) 0 i (by omega) a
    have last (s : Nat) := bd_segment (e := e) (r := r) (t := s) i (e + 1 - i) (by omega) a
    simp only [Nat.zero_add, near, show i + (e + 1 - i) = e + 1 by omega, far] at first last
    rw [cut, List.map_append, Net.bd_append]
    simp only [turn, Net.bd, Bool.xor_false, inc_result hi (show i ≤ e by omega)]
    cases up with
    | true =>
      rw [low t fun q hq => by simp [round, hq], high (t + 1) fun q hq => by simp [round, Nat.not_lt.2 hq], first, last]
      cases place e r t i == a <;> cases place e r (t + 1) i == a <;> simp
    | false =>
      rw [low (t + 1) fun q hq => by simp [round, hq], high t fun q hq => by simp [round, Nat.not_lt.2 hq], first, last]
      cases place e r t i == a <;> cases place e r (t + 1) i == a <;> simp

/-! ## The theorem -/

theorem half_nodup {d r k : Nat} {x : Chain} (hx : In d r k x) (b : Bool) : (half d x b).Nodup := by
  refine List.nodup_append.2 ⟨Memory.nodup_map (List.nodup_range.filter _) fun q hq q' hq' e => ?_, ?_, fun j hj j' hj' e => ?_⟩
  · exact (qubit_inj (List.mem_range.1 (List.mem_filter.1 hq).1) (List.mem_range.1 (List.mem_filter.1 hq').1) e).2
  · cases b
    · simp only [Bool.false_eq_true, if_false]; unfold turn; split <;> simp
    · simp
  · subst e
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hj
    have less := List.mem_range.1 (List.mem_filter.1 hq).1
    cases b
    · simp only [Bool.false_eq_true, if_false] at hj'
      unfold turn at hj'; split at hj'
      · cases hj'
      · next c => exact qubit_ne_result less (hx.pos c).1 (hx.pos c).2 (List.mem_singleton.1 hj')
    · cases hj'

theorem half_length {d r k : Nat} (hd : d + 1 = 2 * k) {x : Chain} (hx : In d r k x) :
    (half d x true).length = k ∧ (half d x false).length ≤ k := by
  have t := count_positions x.2.1 true
  have f := count_positions x.2.1 false
  have := letters x.2.1; have := hx.len; have := hx.count
  rw [hx.len] at t f
  have : (turn d x).length ≤ 1 := by unfold turn; split <;> simp
  simp only [half, List.length_append, List.length_map, t, f, if_true, Bool.false_eq_true, if_false, List.length_nil]
  omega

theorem half_lt {d r k : Nat} (hd : 1 ≤ d) {x : Chain} (hx : In d r k x) (b : Bool) : ∀ j ∈ half d x b, j < (2 * d - 1) * r := by
  intro j hj
  rcases mem_half.1 hj with ⟨q, hq, _, rfl⟩ | ⟨_, i, up, c, rfl⟩
  · refine block_lt (by omega) ?_
    have := hx.time
    unfold round; split
    · exact this
    · next c => split <;> have := (hx.cut _ _ c).2.1 <;> omega
  · exact block_lt (by have := (hx.pos c).2; omega) hx.time

end Lower
open Lower

/-- **The repetition code with odd `d = 2 k - 1` and `r` rounds: the lower end for every decoder.**  Each qubit flips before
each round with probability `p ≤ 1/2`, and so does each result.  Then every decoder answers `⊥` or another value than the
flip of `Z̄` with probability at least `(1 + d (r - 1)) · choose d k · p ^ k · (1 - p) ^ ((2 d - 1) r - k)`. -/
theorem repetition_least (d r k : Nat) (hk : 2 ≤ k) (hd : d + 1 = 2 * k) (hr : 1 ≤ r) {p : Rat} (p₀ : 0 ≤ p) (half : 2 * p ≤ 1)
    {ps : List Rat} (law : Law ps) (hps : ∀ i < (2 * d - 1) * r, ps.getD i 0 = p) (D : Nat → Option Nat) :
    Derives D ((repetition (d - 1) r).experiment law) ((repetition (d - 1) r).experiment law).noneOrOther .ge
      ((1 + d * (r - 1)) * choose d k * (p ^ k * (1 - p) ^ ((2 * d - 1) * r - k))) := by
  have m : (repetition (d - 1) r).m = (2 * d - 1) * r := by show (2 * (d - 1) + 1) * r = _; congr 1; omega
  have inside {w : List Nat × List Nat} (h : w ∈ (chains d r k).map fun x => (Lower.half d x true, Lower.half d x false)) :
      ∃ x, In d r k x ∧ w = (Lower.half d x true, Lower.half d x false) := by
    obtain ⟨x, hx, rfl⟩ := List.mem_map.1 h; exact ⟨x, mem_chains hx, rfl⟩
  have parity {x : Chain} (hx : In d r k x) (a : Nat) := bd_halves (e := d - 1) (by omega) hx a
  have main := Net.halves (N := repetition (d - 1) r) law (p := p) (by rwa [m]) p₀ half (k := k)
    (ws := (chains d r k).map fun x => (Lower.half d x true, Lower.half d x false))
    (fun w h => by obtain ⟨x, hx, rfl⟩ := inside h; exact ⟨half_nodup hx true, half_nodup hx false⟩)
    (fun w h => by obtain ⟨x, hx, rfl⟩ := inside h; rw [m]; exact ⟨half_lt (by omega) hx true, half_lt (by omega) hx false⟩)
    (fun w h => by obtain ⟨x, hx, rfl⟩ := inside h; exact half_length hd hx)
    (fun w h a ha => by
      obtain ⟨x, hx, rfl⟩ := inside h
      have ha : a < (d - 1) * (r + 1) := ha
      have := parity hx a
      rw [beq_false_of_ne (by omega), beq_false_of_ne (by omega)] at this
      simpa using this)
    (fun w h => by
      obtain ⟨x, hx, rfl⟩ := inside h
      have := parity hx ((d - 1) * (r + 1) + 1)
      rw [beq_self_eq_true, beq_false_of_ne (by omega)] at this
      intro e
      rw [show (repetition (d - 1) r).near = (d - 1) * (r + 1) + 1 from rfl] at e
      simp only [e, Bool.xor_self] at this; cases this)
    ?_ D
  · rw [List.length_map, chains_length hr (by omega) hd, m] at main
    refine Eq.mp (congrArg _ ?_) main
    simp only [Rat.natCast_mul, Rat.natCast_add]
    rw [show ((r - 1 : Nat) : Rat) = r - 1 by have : (r : Rat) = ((r - 1 + 1 : Nat) : Rat) := by congr 1; omega
                                              rw [this, Rat.natCast_add]; grind]
    grind
  · -- all halves are different
    have differ {x y : Chain} (hx : In d r k x) (hy : In d r k y) {b b' : Bool} (ne : ¬ (x = y ∧ b = b')) :
        Net.Apart (Lower.half d x b) (Lower.half d y b') :=
      Classical.not_forall.1 fun same => ne (half_inj hk hd hx hy same)
    rw [List.flatMap_map, List.pairwise_flatMap]
    refine ⟨fun x hx => List.pairwise_pair.2 (differ (mem_chains hx) (mem_chains hx) fun e => by cases e.2), ?_⟩
    refine (chains_nodup d r k).imp_of_mem fun {x y} hx hy ne F hF G hG => ?_
    have hx := mem_chains hx; have hy := mem_chains hy
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hF hG
    rcases hF with rfl | rfl <;> rcases hG with rfl | rfl <;> exact differ hx hy fun e => ne e.1

end LerProof
