import LogicalQ.Ties
/-!
# All small sets of errors that flip no detector

`search` lists them: from each first edge on, it takes an edge at a detector that is still lit, until none is lit.  Sets with a detector that is lit and no
edges left are given up.  This is about the graph of a code, not about a decoder, and the kernel of Lean runs it.  `closed_in` says that nothing is missed.

A state is one number: the edges that are taken, as bits, and behind them the detectors that are lit.  `g` are the edges that are taken or that need
no other look, because all sets with them have been listed before.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open DecoderProof (Graph)

/-- An edge in a state: its own bit, and behind the first `n` bits its detectors. -/
def mark (G : Graph) (n i : ℕ) : ℕ := 2 ^ i + 2 ^ n * (G[i]?.elim 0 DecoderProof.Edge.dets)

/-- One edge after the other, and then the rest with `go`. -/
def spread (n : ℕ) (go : ℕ → ℕ → List ℕ) : List ℕ → ℕ → ℕ → List ℕ
  | [], _, _ => []
  | m :: l, y, g => if g &&& (m % 2 ^ n) = 0 then go (y ^^^ m) (g ||| m % 2 ^ n) ++ spread n go l y (g ||| m % 2 ^ n) else spread n go l y g

/-- All sets with up to `k` more edges. -/
def search (near : List (List ℕ)) (n : ℕ) : ℕ → ℕ → ℕ → List ℕ
  | 0, y, _ => if y < 2 ^ n then [y] else []
  | k + 1, y, g => if y < 2 ^ n then [y] else spread n (search near n k) (near.getD (y.log2 - n) []) y g

/-- All sets with up to `k + 1` edges. -/
def closedSets (near : List (List ℕ)) (G : Graph) (n k : ℕ) : List ℕ :=
  (List.range n).flatMap fun i => search near n k (mark G n i) (2 ^ (i + 1) - 1)

/-- The table of the search has all edges at each detector, and nothing else. -/
def Near (near : List (List ℕ)) (G : Graph) (n D : ℕ) : Bool :=
  near == (List.range D).map fun d => ((List.range n).filter fun i => (G[i]?.elim 0 DecoderProof.Edge.dets).testBit d).map (mark G n)

section
variable {G : Graph} {n D d i k : ℕ} {x y z : ℕ → Bool} {near : List (List ℕ)}

theorem size_zero : ∀ {n : ℕ} {x : ℕ → Bool}, many n x = 0 → ∀ j < n, x j = false := by
  intro n
  induction n with
  | zero => intro x _ j h; omega
  | succ n ih =>
    intro x h j hj
    rw [many] at h
    cases j with
    | zero => cases l : x 0 <;> simp_all
    | succ j => exact ih (x := fun j => x (j + 1)) (by omega) j (by omega)

theorem size_mono : ∀ {n : ℕ} {x y : ℕ → Bool}, (∀ j < n, x j = true → y j = true) → many n x ≤ many n y := by
  intro n
  induction n with
  | zero => intro x y _; exact Nat.le_refl _
  | succ n ih =>
    intro x y h
    have later := ih (x := fun j => x (j + 1)) (y := fun j => y (j + 1)) fun j hj => h (j + 1) (by omega)
    have here : (x 0).toNat ≤ (y 0).toNat := by
      have := h 0 (by omega)
      cases l : x 0
      · exact Nat.zero_le _
      · rw [this l]
    rw [many, many]
    omega

theorem marks_flip (G : Graph) (n : ℕ) : ∀ (l : Graph) (i : ℕ) (x : ℕ → Bool), G.drop i = l → i + l.length ≤ n →
    together ((List.range' i l.length).map (mark G n)) x / 2 ^ n = Graph.syndrome l x ∧
      ∀ j, j < n → (together ((List.range' i l.length).map (mark G n)) x).testBit j = (decide (i ≤ j ∧ j < i + l.length) && x (j - i)) := by
  intro l
  induction l with
  | nil =>
    intro i x _ _
    refine ⟨by simp [together, Graph.syndrome], fun j _ => ?_⟩
    have : ¬ (i ≤ j ∧ j < i + ([] : Graph).length) := by simp only [List.length_nil]; omega
    simp [together]
  | cons e l ih =>
    intro i x hl hn
    have here : G[i]? = some e := by have := congrArg List.head? hl; simpa [List.head?_drop] using this
    have next : G.drop (i + 1) = l := by have := congrArg List.tail hl; simpa [List.tail_drop] using this
    obtain ⟨h1, h2⟩ := ih (i + 1) (fun j => x (j + 1)) next (by simp only [List.length_cons] at hn; omega)
    simp only [List.length_cons, List.range'_succ, List.map_cons, together, Graph.syndrome] at hn ⊢
    have small : 2 ^ i < 2 ^ n := Nat.pow_lt_pow_right (by decide) (by omega)
    have m1 : mark G n i / 2 ^ n = e.dets := by rw [mark, here, Nat.add_mul_div_left _ _ (by positivity), Nat.div_eq_of_lt small]; simp
    have m2 (j : ℕ) (hj : j < n) : (mark G n i).testBit j = decide (i = j) := by
      rw [mark, Nat.add_comm, Nat.testBit_two_pow_mul_add _ small, if_pos hj, Nat.testBit_two_pow]
    refine ⟨?_, fun j hj => ?_⟩
    · rw [Nat.xor_div_two_pow, h1]; split <;> simp [m1]
    · rw [Nat.testBit_xor, h2 j hj]
      by_cases l1 : i = j
      · subst l1
        have : ¬ (i + 1 ≤ i ∧ i < i + 1 + l.length) := by omega
        cases hx : x 0 <;> simp [m2 i hj, hx]
      · have m := m2 j hj
        rw [decide_eq_false l1] at m
        have : (if x 0 = true then mark G n i else 0).testBit j = false := by split <;> simp [m]
        rw [this, Bool.false_xor]
        by_cases l2 : i + 1 ≤ j
        · rw [show j - i = j - (i + 1) + 1 by omega]
          congr 1; exact decide_eq_decide.2 (by omega)
        · rw [decide_eq_false (by omega), decide_eq_false (by omega), Bool.false_and, Bool.false_and]

/-- The state for the edges `x`. -/
def state (G : Graph) (x : ℕ → Bool) : ℕ := together ((List.range' 0 G.length).map (mark G G.length)) x

theorem state_high : state G x / 2 ^ G.length = G.syndrome x := (marks_flip G G.length G 0 x rfl (by omega)).1
theorem state_low (h : i < G.length) : (state G x).testBit i = x i := by
  have := (marks_flip G G.length G 0 x rfl (by omega)).2 i h
  simpa [h] using this

/-- One more edge. -/
theorem state_next (h : i < G.length) (no : x i = false) : state G x ^^^ mark G G.length i = state G fun j => x j || j == i := by
  have one : state G (fun j => j == i) = mark G G.length i := by
    have all : ∀ (V : List ℕ) (i : ℕ), together V (fun j => j == i) = V.getD i 0 := by
      intro V
      induction V with
      | nil => intro i; simp [together]
      | cons v V ih =>
        intro i
        cases i with
        | zero =>
          simp [together, together_none]
        | succ i => simpa [together] using ih i
    rw [state, all, List.getD_eq_getElem?_getD]
    simp [h]
  rw [← one, state, state, state, ← together_xor]
  refine together_congr fun j _ => ?_
  show (x j ^^ (j == i)) = (x j || (j == i))
  by_cases l : j = i
  · rw [l, no]; simp
  · rw [beq_eq_false_iff_ne.2 l]; simp only [Bool.xor_false, Bool.or_false]

/-- A detector that is lit has an edge that is taken. -/
theorem lit_edge : ∀ {G : Graph} {x : ℕ → Bool}, (G.syndrome x).testBit d = true → ∃ i < G.length, x i = true ∧ (G[i]?.elim 0 DecoderProof.Edge.dets).testBit d = true := by
  intro G
  induction G with
  | nil => intro x h; simp [Graph.syndrome] at h
  | cons e G ih =>
    intro x h
    rw [Graph.syndrome, Nat.testBit_xor] at h
    by_cases l : (Graph.syndrome G fun i => x (i + 1)).testBit d = true
    · obtain ⟨i, hi, h1, h2⟩ := ih l
      exact ⟨i + 1, by simpa using hi, h1, by simpa using h2⟩
    · refine ⟨0, by simp, ?_⟩
      cases hx : x 0 <;> simp_all

theorem and_bit {g i : ℕ} : g &&& 2 ^ i = 0 ↔ g.testBit i = false := by
  constructor
  · intro h
    have := congrArg (·.testBit i) h
    simpa [Nat.testBit_and, Nat.testBit_two_pow_self] using this
  · intro h
    refine Nat.eq_of_testBit_eq fun j => ?_
    rw [Nat.testBit_and, Nat.testBit_two_pow, Nat.zero_testBit]
    by_cases l : i = j
    · subst l; rw [h, Bool.false_and]
    · rw [decide_eq_false l, Bool.and_false]

/-- **One of the branches is in `z`**, if one of the edges is in `z` and not taken. -/
theorem branch {go : ℕ → ℕ → List ℕ} {P : ℕ → Prop} (step : ∀ i < G.length, ∀ g, x i = false → z i = true → (∀ j < G.length, g.testBit j = true → z j = true → x j = true) →
      (∀ j < G.length, x j = true → g.testBit j = true) → ∃ y ∈ go (state G x ^^^ mark G G.length i) (g ||| 2 ^ i), P y) :
    ∀ (l : List ℕ) (g : ℕ), (∀ i ∈ l, i < G.length) → (∃ i ∈ l, x i = false ∧ z i = true) → (∀ j < G.length, g.testBit j = true → z j = true → x j = true) →
      (∀ j < G.length, x j = true → g.testBit j = true) → ∃ y ∈ spread G.length go (l.map (mark G G.length)) (state G x) g, P y := by
  intro l
  induction l with
  | nil => rintro g _ ⟨i, hi, -⟩ _ _; simp at hi
  | cons e l ih =>
    intro g inside some old taken
    have he := inside e List.mem_cons_self
    have own : mark G G.length e % 2 ^ G.length = 2 ^ e := by
      rw [mark, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt (Nat.pow_lt_pow_right (by decide) he)]
    rw [List.map_cons, spread, own]
    have inside' := fun i hi => inside i (List.mem_cons_of_mem _ hi)
    by_cases there : g.testBit e = true
    · rw [if_neg (by rw [and_bit]; simp [there])]
      refine ih g inside' ?_ old taken
      obtain ⟨i, hi, h1, h2⟩ := some
      rcases List.mem_cons.1 hi with rfl | hi
      · rw [old i he there h2] at h1; cases h1
      · exact ⟨i, hi, h1, h2⟩
    · have there := Bool.eq_false_iff.2 there
      rw [if_pos (and_bit.2 there)]
      have no : x e = false := Bool.eq_false_iff.2 fun h => by rw [taken e he h] at there; cases there
      by_cases hz : z e = true
      · obtain ⟨y, hy, h⟩ := step e he g no hz old taken
        exact ⟨y, List.mem_append_left _ hy, h⟩
      · obtain ⟨y, hy, h⟩ := ih (g ||| 2 ^ e) inside' (by
            obtain ⟨i, hi, h1, h2⟩ := some
            rcases List.mem_cons.1 hi with rfl | hi
            · exact absurd h2 hz
            · exact ⟨i, hi, h1, h2⟩)
          (fun j hj h1 h2 => by
            rw [Nat.testBit_or, Nat.testBit_two_pow, Bool.or_eq_true, decide_eq_true_eq] at h1
            rcases h1 with h1 | rfl
            · exact old j hj h1 h2
            · exact absurd h2 hz)
          fun j hj h => by rw [Nat.testBit_or, taken j hj h, Bool.true_or]
        exact ⟨y, List.mem_append_right _ hy, h⟩

/-- **The search finds a part of `z`**: if the edges `x` are in `z`, and `z` has at most `k` more. -/
theorem search_finds (table : Near near G G.length D = true) (small : ∀ x, G.syndrome x < 2 ^ D) (closed : G.syndrome z = 0) : ∀ (k : ℕ) (x : ℕ → Bool) (g : ℕ),
    (∀ j < G.length, x j = true → z j = true) → (∀ j < G.length, g.testBit j = true → z j = true → x j = true) →
    (∀ j < G.length, x j = true → g.testBit j = true) → many G.length (fun j => z j && !x j) ≤ k →
    ∃ y ∈ search near G.length k (state G x) g, ∃ w : ℕ → Bool, y = state G w ∧ G.syndrome w = 0 ∧ (∀ j < G.length, w j = true → z j = true) ∧
      ∀ j < G.length, x j = true → w j = true := by
  have table : near = (List.range D).map fun d => ((List.range G.length).filter fun i => (G[i]?.elim 0 DecoderProof.Edge.dets).testBit d).map (mark G G.length) :=
    beq_iff_eq.1 table
  intro k
  induction k with
  | zero =>
    intro x g sub old taken few
    have same : G.syndrome x = 0 := by
      rw [← closed, ← state_high, ← state_high]
      congr 1
      refine together_congr fun j hj => ?_
      have hj : j < G.length := by simpa using hj
      have := size_zero (Nat.le_zero.1 few) j hj
      have := sub j hj
      cases hx : x j <;> cases hz : z j <;> simp_all
    have low : state G x < 2 ^ G.length := by
      have := state_high (G := G) (x := x)
      rw [same] at this
      exact (Nat.div_eq_zero_iff_lt (by positivity)).1 this
    exact ⟨state G x, by rw [search, if_pos low]; simp, x, rfl, same, sub, fun _ _ h => h⟩
  | succ k ih =>
    intro x g sub old taken few
    rw [search]
    by_cases low : state G x < 2 ^ G.length
    · have same : G.syndrome x = 0 := by rw [← state_high]; exact Nat.div_eq_of_lt low
      exact ⟨state G x, by rw [if_pos low]; simp, x, rfl, same, sub, fun _ _ h => h⟩
    · rw [if_neg low]
      -- the last detector that is lit
      have ne : G.syndrome x ≠ 0 := fun h => low ((Nat.div_eq_zero_iff_lt (by positivity)).1 (state_high.trans h))
      have ne' : state G x ≠ 0 := fun h => low (by rw [h]; positivity)
      set d := (state G x).log2 - G.length with hd
      have le : G.length ≤ (state G x).log2 := (Nat.le_log2 ne').2 (Nat.not_lt.1 low)
      have lit : (G.syndrome x).testBit d = true := by
        rw [← state_high, Nat.testBit_div_two_pow, hd, Nat.sub_add_cancel le]; exact Nat.testBit_log2 ne'
      have hD : d < D := by
        by_contra h
        rw [Nat.testBit_lt_two_pow ((small x).trans_le (Nat.pow_le_pow_right (by decide) (Nat.not_lt.1 h)))] at lit
        cases lit
      have row : near.getD d [] = ((List.range G.length).filter fun i => (G[i]?.elim 0 DecoderProof.Edge.dets).testBit d).map (mark G G.length) := by
        rw [table, List.getD_eq_getElem?_getD]; simp [hD]
      rw [row]
      have more : (G.syndrome fun j => z j && !x j).testBit d = true := by
        have : G.syndrome (fun j => z j && !x j) = G.syndrome x := by
          have e : state G (fun j => z j && !x j) = state G fun j => z j ^^ x j := together_congr fun j hj => by
            have := sub j (by simpa using hj)
            cases hx : x j <;> cases hz : z j <;> simp_all
          rw [← state_high, e, state_high, Graph.syndrome_xor, closed, Nat.zero_xor]
        rw [this]; exact lit
      obtain ⟨e, he, inside, has⟩ := lit_edge more
      rw [Bool.and_eq_true, Bool.not_eq_true'] at inside
      refine branch (G := G) (x := x) (z := z) (go := search near G.length k)
        (P := fun y => ∃ w : ℕ → Bool, y = state G w ∧ G.syndrome w = 0 ∧ (∀ j < G.length, w j = true → z j = true) ∧ ∀ j < G.length, x j = true → w j = true)
        (fun i hi g no yes old taken => ?_) _ g (fun i hi => List.mem_range.1 (List.mem_of_mem_filter hi))
        ⟨e, List.mem_filter.2 ⟨List.mem_range.2 he, has⟩, inside.2, inside.1⟩ old taken
      rw [state_next hi no]
      obtain ⟨y, hy, w, h1, h2, h3, h4⟩ := ih (fun j => x j || j == i) (g ||| 2 ^ i)
        (fun j hj h => by
          rcases Bool.or_eq_true _ _ ▸ h with h | h
          · exact sub j hj h
          · rw [beq_iff_eq.1 h]; exact yes)
        (fun j hj h1 h2 => by
          rw [Nat.testBit_or, Nat.testBit_two_pow, Bool.or_eq_true, decide_eq_true_eq] at h1
          show (x j || j == i) = true
          rcases h1 with h1 | rfl
          · rw [old j hj h1 h2, Bool.true_or]
          · simp)
        (fun j hj h => by
          rw [Nat.testBit_or, Nat.testBit_two_pow]
          rcases Bool.or_eq_true _ _ ▸ h with h | h
          · rw [taken j hj h, Bool.true_or]
          · rw [beq_iff_eq.1 h]; simp)
        (by
          have : many G.length (fun j => (z j && !x j) && !(j == i)) + 1 = many G.length fun j => z j && !x j := size_without hi (by simp [yes, no])
          show many G.length (fun j => z j && !(x j || j == i)) ≤ k
          have e : (fun j => z j && !(x j || j == i)) = fun j => (z j && !x j) && !(j == i) := by
            funext j; cases z j <;> cases x j <;> cases (j == i) <;> rfl
          rw [e]; omega)
      exact ⟨y, hy, w, h1, h2, h3, fun j hj h => h4 j hj (by rw [h, Bool.true_or])⟩

/-- **Every set that flips no detector is in the list**, or a part of it. -/
theorem closed_part (table : Near near G G.length D = true) (small : ∀ x, G.syndrome x < 2 ^ D) (closed : G.syndrome z = 0) (few : many G.length z ≤ k + 1)
    (some : ∃ i < G.length, z i = true) :
    ∃ y ∈ closedSets near G G.length k, ∃ w : ℕ → Bool, y = state G w ∧ G.syndrome w = 0 ∧ (∀ j < G.length, w j = true → z j = true) ∧
      ∃ j < G.length, w j = true := by
  classical
  obtain ⟨hi, yes⟩ := Nat.find_spec some
  have first := fun j => Nat.find_min some (m := j)
  set i := Nat.find some
  have one : state G (fun j => j == i) = mark G G.length i := by
    have := state_next (G := G) (x := fun _ => false) hi rfl
    have zero : state G (fun _ => false) = 0 := together_none
    rw [zero, Nat.zero_xor] at this
    rw [this]; simp
  obtain ⟨y, hy, w, h1, h2, h3, h4⟩ := search_finds table small closed k (fun j => j == i) (2 ^ (i + 1) - 1)
    (fun j _ h => by rw [beq_iff_eq.1 h]; exact yes)
    (fun j hj h1 h2 => by
      rw [Nat.testBit_two_pow_sub_one, decide_eq_true_eq] at h1
      by_cases l : j = i
      · simp [l]
      · exact absurd ⟨hj, h2⟩ (first j (by omega)))
    (fun j _ h => by rw [Nat.testBit_two_pow_sub_one, beq_iff_eq.1 h]; simp)
    (by have := size_without (n := G.length) (x := z) hi yes; show many G.length (fun j => z j && !(j == i)) ≤ k; omega)
  exact ⟨y, List.mem_flatMap.2 ⟨i, List.mem_range.2 hi, by rw [← one]; exact hy⟩, w, h1, h2, h3, i, hi, h4 i hi (by simp)⟩

/-- **All of them are in the list**, if `least` edges are the fewest in it, and with `k + 1` edges there is no room for two of them. -/
theorem closed_in (table : Near near G G.length D = true) (small : ∀ x, G.syndrome x < 2 ^ D) {least : ℕ} (room : k + 1 < 2 * least)
    (big : ∀ y ∈ closedSets near G G.length k, least ≤ many G.length y.testBit) (closed : G.syndrome z = 0) (few : many G.length z ≤ k + 1)
    (some : ∃ i < G.length, z i = true) : ∃ y ∈ closedSets near G G.length k, ∀ j < G.length, y.testBit j = z j := by
  obtain ⟨y, hy, w, rfl, h2, h3, h4⟩ := closed_part table small closed few some
  have size : least ≤ many G.length w := by
    have := big _ hy
    rwa [size_congr fun j hj => state_low (G := G) (x := w) hj] at this
  -- what is left flips no detector, and it is too small to be another one
  have rest : many G.length (fun j => z j ^^ w j) + many G.length w = many G.length z := by
    have := (@size_xor G.length z w).1
    have e : many G.length (fun j => z j && w j) = many G.length w := size_congr fun j hj => by
      have := h3 j hj
      cases hw : w j <;> cases hz : z j <;> simp_all
    omega
  have less : many G.length (fun j => z j ^^ w j) ≤ k + 1 := by omega
  have none : ∀ j < G.length, (z j ^^ w j) = false := by
    by_contra h
    push Not at h
    obtain ⟨j, hj, h⟩ := h
    obtain ⟨y', hy', w', rfl, -, h3', -⟩ := closed_part (z := fun j => z j ^^ w j) table small (by rw [Graph.syndrome_xor, closed, h2]; rfl) less
      ⟨j, hj, by simpa using h⟩
    have large : least ≤ many G.length w' := by
      have := big _ hy'
      rwa [size_congr fun j hj => state_low (G := G) (x := w') hj] at this
    have part : many G.length w' ≤ many G.length fun j => z j ^^ w j := size_mono h3'
    omega
  refine ⟨_, hy, fun j hj => ?_⟩
  rw [state_low hj]
  have := none j hj
  cases hw : w j <;> cases hz : z j <;> simp_all
end
end LogicalQ.Noise
