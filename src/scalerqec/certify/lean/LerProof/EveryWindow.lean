import LerProof.EveryNoise
import LerProof.EveryWays
/-!
# The levels of a window

A *window* is `s` rounds of the memory with the noise SD6, with the data flips before and after them.  Those of its flips that lead from one level
to the next are the levels of `HasPairs.straight`; nothing is asked of the others, and nothing of what happens outside.
-/
namespace LerProof.Memory.Ways

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

variable {d r s t : Nat} {x : Rat} {W : List Entry}

def _root_.LerProof.Memory.Entry.start (e : Entry) : Point := (e.2.getD ((0, 0, 0), (0, 0, 0))).1
def _root_.LerProof.Memory.Entry.stop (e : Entry) : Point := (e.2.getD ((0, 0, 0), (0, 0, 0))).2

/-- `i + 1`, if the flip leads from level `i` to level `i + 1`, else 0. -/
def _root_.LerProof.Memory.Entry.key (e : Entry) : Nat := e.2.elim 0 fun p => if p.2.1 = p.1.1 + 1 then p.1.1 + 1 else 0

/-! ## The places of a window -/

/-- So many places of a level are in the same layer. -/
def wide (d : Nat) : Nat := (d + 3) / 2

/-- The places which a flip of a window of `s` rounds can have as its ends. -/
def Near (d s : Nat) (P : Point) : Prop := (P.1 / 2 ≤ P.2.1 ∧ P.2.1 ≤ P.1 / 2 + (d + 1) / 2) ∧ P.2.1 ≤ P.2.2 ∧ P.2.2 ≤ P.2.1 + s

/-- The number of a place in its level. -/
def address (d : Nat) (P : Point) : Nat := (P.2.2 - P.2.1) * wide d + (P.2.1 - P.1 / 2)

private theorem in_layer {P : Point} (h : Near d s P) : P.2.1 - P.1 / 2 < wide d := by obtain ⟨⟨h₀, h₁⟩, h₂, h₃⟩ := h; unfold wide; omega

theorem address_lt {P : Point} (h : Near d s P) : address d P < (s + 1) * wide d := by
  have small := in_layer h
  obtain ⟨-, h₂, h₃⟩ := h
  have : (P.2.2 - P.2.1) * wide d ≤ s * wide d := Nat.mul_le_mul_right _ (by omega)
  rw [address, Nat.succ_mul]; omega

theorem address_later (t : Nat) {P : Point} (h : Near d s P) : address d (later t P) = address d P + t * wide d := by
  show (P.2.2 + t - P.2.1) * wide d + (P.2.1 - P.1 / 2) = _
  rw [show P.2.2 + t - P.2.1 = P.2.2 - P.2.1 + t by have := h.2.1; omega, Nat.add_mul, address]; omega

/-- The place with this number. -/
def unpack (d : Nat) (v : Spot) : Point := (v.1, v.2 % wide d + v.1 / 2, v.2 / wide d + (v.2 % wide d + v.1 / 2))

theorem unpack_address {P : Point} (h : Near d s P) : unpack d (P.1, address d P) = P := by
  have small := in_layer h
  have pos : 0 < wide d := by omega
  obtain ⟨⟨h₀, h₁⟩, h₂, h₃⟩ := h
  have mods : address d P % wide d = P.2.1 - P.1 / 2 := by rw [address, Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt small]
  have divs : address d P / wide d = P.2.2 - P.2.1 := by
    rw [address, Nat.mul_comm, Nat.mul_add_div pos, Nat.div_eq_of_lt small, Nat.add_zero]
  simp only [unpack, mods, divs]
  rw [show P.2.1 - P.1 / 2 + P.1 / 2 = P.2.1 by omega, show P.2.2 - P.2.1 + P.2.1 = P.2.2 by omega]

private theorem ends_near {n s t : Nat} {q : Cell} (ht : t + 1 ≤ n) : ∀ p ∈ ends d t s q, Near d n p.1 ∧ Near d n p.2 := by
  intro p hp
  unfold ends at hp
  unfold Near
  split at hp
  next h =>
    unfold Data at h
    split at hp <;> obtain rfl := Option.some.inj hp.symm <;> simp only [seen] <;> split <;> split <;> omega
  next =>
    split at hp
    next h => unfold CheckZ at h; obtain rfl := Option.some.inj hp.symm; simp only [seen]; omega
    next =>
      split at hp
      next h =>
        unfold CheckX at h
        split at hp
        · obtain rfl := Option.some.inj hp.symm; simp only [seen]; omega
        · split at hp
          · obtain rfl := Option.some.inj hp.symm; simp only [seen]; omega
          · split at hp
            · obtain rfl := Option.some.inj hp.symm; simp only [seen]; omega
            · cases hp
      next => cases hp

private theorem ends_near_data {n t : Nat} {q : Cell} (ht : t ≤ n) (here : Data d q) : ∀ p ∈ ends d t 0 q, Near d n p.1 ∧ Near d n p.2 := by
  intro p hp
  unfold ends at hp
  rw [if_pos here] at hp
  unfold Data at here; unfold Near
  split at hp <;> obtain rfl := Option.some.inj hp.symm <;> simp only [seen] <;> simp only [if_true, Nat.zero_le] <;> omega

theorem flips_near {n s : Nat} : ∀ t, t + n ≤ s → ∀ e ∈ flipsFrom d t n, Near d s e.start ∧ Near d s e.stop := by
  have of {e : Entry} (h : ∀ p ∈ e.2, Near d s p.1 ∧ Near d s p.2) : Near d s e.start ∧ Near d s e.stop := by
    match e, h with
    | (_, none), _ => exact ⟨by simp [Near, Entry.start], by simp [Near, Entry.stop]⟩
    | (_, some p), h => exact h p rfl
  have data (t : Nat) (ht : t ≤ s) : ∀ e ∈ dataFlips d t, Near d s e.start ∧ Near d s e.stop := fun e he => by
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 he; exact of (ends_near_data ht (mem_datas.1 hq))
  have step (t u : Nat) (ht : t + 1 ≤ s) : ∀ e ∈ stepFlips d t u, Near d s e.start ∧ Near d s e.stop := fun e he => by
    rcases List.mem_append.1 he with he | he
    · obtain ⟨g, _, he⟩ := List.mem_flatMap.1 he
      simp only [List.mem_cons, List.not_mem_nil, or_false] at he
      rcases he with rfl | rfl | rfl <;> exact of (ends_near ht)
    · obtain ⟨q, _, rfl⟩ := List.mem_map.1 he; exact of (ends_near ht)
  induction n with
  | zero => exact fun t ht => data t (by omega)
  | succ n ih =>
    intro t ht e he
    simp only [flipsFrom, roundFlips, List.mem_append] at he
    rcases he with he | (he | he | he | he) | he
    · exact data _ (by omega) e he
    all_goals first | exact step _ _ (by omega) e he | exact ih _ (by omega) e he

/-! ## The levels -/

def _root_.LerProof.Memory.Entry.rung (d : Nat) (e : Entry) : Rung Spot := (e.1, (e.start.1, address d e.start), (e.stop.1, address d e.stop))

/-- The flips from level `i` to level `i + 1`. -/
def level (W : List Entry) (i : Nat) : List Entry := W.filter fun e => e.key = i + 1

/-- The levels `i`, …, `i + n - 1`. -/
def levels (d : Nat) (W : List Entry) (i n : Nat) : List (List (Rung Spot)) := (List.range' i n).map fun i => (level W i).map (Entry.rung d)

theorem level_key {i : Nat} {e : Entry} (h : e ∈ level W i) : e ∈ W ∧ e.start.1 = i ∧ e.stop.1 = i + 1 := by
  obtain ⟨h, key⟩ := List.mem_filter.1 h
  refine ⟨h, ?_⟩
  have key := of_decide_eq_true key
  unfold Entry.key at key
  match e, key with
  | (n, none), key => simp at key
  | (n, some p), key =>
    simp only [Option.elim_some] at key
    simp only [Entry.start, Entry.stop, Option.getD_some]
    split at key <;> omega

/-- Every flip is in one of the levels, or is one of the others. -/
theorem sorted (W : List Entry) (n : Nat) : ((List.range' 0 n).flatMap (level W) ++ W.filter fun e => e.key = 0 ∨ n < e.key).Perm W := by
  induction n with
  | zero =>
    have : (W.filter fun e => e.key = 0 ∨ 0 < e.key) = W := List.filter_eq_self.2 fun e _ => decide_eq_true (Nat.eq_zero_or_pos _)
    rw [this]; exact .refl _
  | succ n ih =>
    refine .trans ?_ ih
    rw [List.range'_1_concat, List.flatMap_append, List.append_assoc]
    refine .append (.refl _) ?_
    have two := List.filter_append_perm (fun e : Entry => decide (e.key = n + 1)) (W.filter fun e => e.key = 0 ∨ n < e.key)
    rw [List.filter_filter, List.filter_filter] at two
    refine .trans (.of_eq ?_) two
    rw [Nat.zero_add, List.flatMap_cons, List.flatMap_nil, List.append_nil, level]
    congr 1 <;> refine List.filter_congr fun e _ => ?_
    · rw [Bool.eq_iff_iff]; simp only [Bool.and_eq_true, decide_eq_true_eq]; omega
    · rw [Bool.eq_iff_iff]; simp only [Bool.and_eq_true, Bool.not_eq_true', decide_eq_true_eq, decide_eq_false_iff_not]; omega

/-- What is seen of a place of a window that begins with layer `t`. -/
abbrev shown (d r t : Nat) (v : Spot) : Nat := code d r (later t (unpack d v))

theorem flip_rung {e : Entry} (near : Near d s e.start ∧ Near d s e.stop) :
    (e.later t).flip d r x = ((e.rung d).1 * x, (e.rung d).bits (shown d r t)) := by
  simp only [Rung.bits, Entry.rung, shown, unpack_address near.1, unpack_address near.2]
  match e with
  | (n, none) => simp [Entry.later, Entry.flip, Entry.start, Entry.stop]
  | (n, some p) => rfl

theorem levels_flatten (W : List Entry) (n : Nat) : (levels d W 0 n).flatten = ((List.range' 0 n).flatMap (level W)).map (Entry.rung d) := by
  rw [levels, List.flatten_eq_flatMap, List.flatMap_map, List.map_flatMap]; rfl

theorem levels_succ (i n : Nat) : levels d W i (n + 1) = (level W i).map (Entry.rung d) :: levels d W (i + 1) n := rfl

/-- No flip of a list happens, if all rates are `4 x` or `10 x`. -/
theorem quiet_units {l : List Entry} (rates : ∀ e ∈ l, e.1 = 4 ∨ e.1 = 10) :
    quiet x (l.map (Entry.rung d)) = (1 - 4 * x) ^ l.countP (fun e => e.1 = 4) * (1 - 10 * x) ^ l.countP fun e => e.1 = 10 := by
  induction l with
  | nil => simp only [List.map_nil, quiet, List.foldr_nil, List.countP_nil, Rat.pow_zero, Rat.mul_one]
  | cons e l ih =>
    obtain ⟨h, rates⟩ := List.forall_mem_cons.1 rates
    show (1 - e.1 * x) * quiet x (l.map (Entry.rung d)) = _
    rw [ih rates, List.countP_cons, List.countP_cons]
    have f : ((4 : Nat) : Rat) = 4 := rfl
    have t : ((10 : Nat) : Rat) = 10 := rfl
    rcases h with h | h <;> simp only [h, f, t, decide_true, decide_false, Nat.reduceEqDiff, if_true, Bool.false_eq_true, if_false, Nat.add_zero, Rat.pow_succ] <;> grind

/-! ## The pairs of one window -/

private theorem ends_last {V : Type} [DecidableEq V] {c : V → Nat} {F : Nat} {L : List (Rung V)} (h : ∀ e ∈ L, c e.2.2 = F) :
    ∀ Ls : List (List (Rung V)), EndsIn (c := c) F (Ls ++ [L])
  | [] => h
  | [_] => h
  | _ :: M :: Ls => ends_last h (M :: Ls)

/-- The sum over all words with `k` letters `true` and all ways of a window. -/
def waySum (d k : Nat) (W : List Entry) (φ : Piece → Rat) : Rat :=
  rsum (words d k) fun w => rsum (trails (levels d W 0 d) none) fun π => worth π * weigh φ (cut (levels d W 0 d) w π)

/-- **The pairs of one window**, for given limits of the two sums. -/
theorem window_pairs {k m₄ m₁₀ : Nat} (len : d + 1 = 2 * k) (k₂ : 2 ≤ k) (x₀ : 0 < x) (x₁ : 10 * x ≤ 1) (near : ∀ e ∈ W, Near d s e.start ∧ Near d s e.stop)
    (rates : ∀ e ∈ W, e.1 = 4 ∨ e.1 = 10) (four : W.countP (fun e => e.key ≠ 0 ∧ e.1 = 4) ≤ m₄) (ten : W.countP (fun e => e.key ≠ 0 ∧ e.1 = 10) ≤ m₁₀)
    {S₁ S₂ : Rat} (one : S₁ ≤ waySum d k W share) (two : waySum d k W square ≤ S₂) (some : 0 ≤ x ^ k * S₁ - x ^ (k + 1) / 4 * S₂) {A : Rat} (A₀ : 0 ≤ A)
    (le : A ≤ (1 - 4 * x) ^ m₄ * (1 - 10 * x) ^ m₁₀ * (x ^ k * S₁ - x ^ (k + 1) / 4 * S₂)) :
    Loses (flipping (W.map fun e => (e.later t).flip d r x)) (2 ^ (places d r).length) A := by
  have x₀' := Rat.le_of_lt x₀
  have unit : ∀ e ∈ W, 0 < (e.rung d).1 ∧ (e.rung d).1 * x ≤ 1 := fun e he => by
    show 0 < e.1 ∧ e.1 * x ≤ 1
    rcases rates e he with h | h <;> rw [h]
    · rw [show ((4 : Nat) : Rat) = 4 from rfl]; exact ⟨by decide, by grind⟩
    · rw [show ((10 : Nat) : Rat) = 10 from rfl]; exact ⟨by decide, by grind⟩
  have size : (levels d W 0 d).length = d := by rw [levels, List.length_map, List.length_range']
  -- the factor for the flips that do not happen
  have order := sorted W d
  have t₄ : 0 ≤ 1 - 4 * x ∧ 1 - 4 * x ≤ 1 := by grind
  have t₁₀ : 0 ≤ 1 - 10 * x ∧ 1 - 10 * x ≤ 1 := by grind
  have few (q : Nat) : ((List.range' 0 d).flatMap (level W)).countP (fun e => e.1 = q) ≤ W.countP fun e => e.key ≠ 0 ∧ e.1 = q := by
    rw [← order.countP_eq, List.countP_append]
    refine Nat.le_trans (Nat.le_of_eq (List.countP_congr fun e he => ?_)) (Nat.le_add_right _ _)
    obtain ⟨i, _, he⟩ := List.mem_flatMap.1 he
    have := of_decide_eq_true (List.mem_filter.1 he).2
    simp only [decide_eq_true_eq]; omega
  have still : (1 - 4 * x) ^ m₄ * (1 - 10 * x) ^ m₁₀ ≤ quiet x (levels d W 0 d).flatten := by
    rw [levels_flatten, quiet_units fun e he => rates e (by obtain ⟨i, _, he⟩ := List.mem_flatMap.1 he; exact (level_key he).1)]
    have a := pow_split t₄.1 t₄.2 (Nat.le_trans (few 4) four)
    have b := pow_split t₁₀.1 t₁₀.2 (Nat.le_trans (few 10) ten)
    exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_left b (Rat.pow_nonneg t₄.1)) (Rat.mul_le_mul_of_nonneg_right a (Rat.pow_nonneg t₁₀.1))
  have quarter : (0 : Rat) ≤ x ^ (k + 1) / 4 := by rw [Rat.div_def]; exact Rat.mul_nonneg (Rat.pow_nonneg x₀') (by decide +kernel)
  have sums : x ^ k * S₁ - x ^ (k + 1) / 4 * S₂ ≤ x ^ k * waySum d k W share - x ^ (k + 1) / 4 * waySum d k W square := by
    have a := Rat.mul_le_mul_of_nonneg_left one (Rat.pow_nonneg (n := k) x₀')
    have b := Rat.mul_le_mul_of_nonneg_left two quarter
    grind
  have q₀ := Rat.le_trans (Rat.mul_nonneg (Rat.pow_nonneg (n := m₄) t₄.1) (Rat.pow_nonneg (n := m₁₀) t₁₀.1)) still
  have pairs := HasPairs.straight (Ls := levels d W 0 d) (c := shown d r t) (U := 2 ^ (places d r).length) (F := 0) (k := k) x₀
    (fun L hL e he => by
      obtain ⟨i, _, rfl⟩ := List.mem_map.1 hL
      obtain ⟨e, mem, rfl⟩ := List.mem_map.1 he
      exact unit e (level_key mem).1)
    (fun e he => by
      obtain ⟨n, rfl⟩ : ∃ n, d = n + 1 := ⟨d - 1, by omega⟩
      rw [levels_succ, List.headD_cons] at he
      obtain ⟨e, mem, rfl⟩ := List.mem_map.1 he
      exact if_pos (level_key mem).2.1)
    (by
      obtain ⟨n, rfl⟩ : ∃ n, d = n + 1 := ⟨d - 1, by omega⟩
      rw [levels, List.range'_1_concat, List.map_append]
      refine ends_last (fun e he => ?_) _
      obtain ⟨e, mem, rfl⟩ := List.mem_map.1 he
      have far : (later t (unpack (n + 1) (e.rung (n + 1)).2.2)).1 = n + 1 := by rw [← Nat.zero_add n]; exact (level_key mem).2.2
      show code (n + 1) r (later t (unpack (n + 1) (e.rung (n + 1)).2.2)) = 0
      rw [code, if_neg (by omega), if_pos (by omega)])
    (by rw [size]; exact len) k₂ A₀
    (by
      rw [size]
      exact Rat.le_trans le (Rat.le_trans (Rat.mul_le_mul_of_nonneg_right still some) (Rat.mul_le_mul_of_nonneg_left sums q₀)))
  rw [Nat.xor_zero] at pairs
  -- the other flips
  let rest := (W.filter fun e => e.key = 0 ∨ d < e.key).map fun e => (e.later t).flip d r x
  have others : Loses (flipping rest) (2 ^ (places d r).length) 0 := (HasPairs.zero _ fun f f₀ => flipping_nonneg (fun a ha => by
    obtain ⟨e, he, rfl⟩ := List.mem_map.1 ha
    have he := (List.mem_filter.1 he).1
    rw [flip_rung (near e he)]; exact ⟨Rat.mul_nonneg Rat.natCast_nonneg x₀', (unit e he).2⟩) f₀).loses (flipping_law _)
  refine ((pairs.loses (flipping_law _)).piece others (flipping_one _) (flipping_one _)).congr (fun f => ?_) (by grind)
  rw [← flipping_append, flipping_perm (order.symm.map _), List.map_append, levels_flatten, List.map_map]
  simp only [rest]
  congr 2
  refine List.map_congr_left fun e he => ?_
  obtain ⟨i, _, he⟩ := List.mem_flatMap.1 he
  exact flip_rung (near e (level_key he).1)

end LerProof.Memory.Ways
