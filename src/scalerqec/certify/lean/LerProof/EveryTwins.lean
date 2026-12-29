import LerProof.EveryErrors
import LerProof.Product
/-!
# A lower end for every decoder, for a graph

Take a chain from side to side and split its edges into two sets.  Both sets have the same changes at every place, and one
has an odd number of edges at the near side, the other an even number.  So they are twins: every decoder answers `⊥` or
the other value for one of them.  With a list of such chains, where all these sets are different, every decoder fails at
least with the probability of one set for each chain (`Net.halves`, by H-twins).

A set stands for the errors *exactly* these edges and no others.
-/
namespace LerProof
open DecoderProof

namespace Net
variable {N : Net}

/-- Exactly the edges of `F` below `m`, and as in `y` from there on. -/
def exact (m : Nat) (F : List Nat) (y : Choice) : Choice := fun i => if i < m then decide (i ∈ F) else y i

theorem odd_congr {x y : Choice} (h : ∀ i < N.m, x i = y i) (a : Nat) : N.odd x a = N.odd y a := by
  unfold Net.odd
  exact par_congr fun i hi => by rw [h i hi]

theorem bd_filter (p : Nat → Bool) (l : List Nat) (a : Nat) :
    (N.bd (l.filter p) a ^^ N.bd (l.filter fun i => !p i) a) = N.bd l a := by
  induction l with
  | nil => rfl
  | cons i l ih =>
    rw [Net.bd, ← ih]
    cases c : p i <;> simp only [List.filter, c, Net.bd, Bool.not_true, Bool.not_false, Bool.xor_assoc, Bool.xor_left_comm]

/-- What a set of edges changes. -/
theorem odd_exact {F : List Nat} (hF : F.Nodup) (lt : ∀ i ∈ F, i < N.m) (y : Choice) (a : Nat) : N.odd (exact N.m F y) a = N.bd F a := by
  induction F with
  | nil =>
    rw [odd_congr (y := fun _ => false) fun i hi => by simp [exact, hi]]
    exact par_none N.m
  | cons i F ih =>
    obtain ⟨hi, hF⟩ := List.nodup_cons.1 hF
    obtain ⟨li, lt⟩ := List.forall_mem_cons.1 lt
    rw [Net.bd, ← ih hF lt, ← Bool.xor_comm, odd_congr (y := put (exact N.m F y) i true) fun j hj => ?_, N.odd_put _ li]
    · simp [exact, li, hi]
    · by_cases e : j = i
      · subst e; simp [exact, put, hj]
      · simp [exact, put, hj, e]

theorem seen_bit (e : Choice) {a : Nat} (ha : a < N.n) : (N.graph.syndrome e).testBit a = N.odd e a := by
  rw [Graph.syndrome_eq, Net.odd, (names (N := N)).count]
  refine testBit_pick fun i hi => ?_
  have := (names (N := N)).dets i hi
  rw [this, Nat.testBit_xor, Net.inc]
  have bit (b : Nat) : (spot N id b).testBit a = (b == a) := by
    rw [Bool.eq_iff_iff]
    by_cases hb : b < N.n
    · simp [spot, hb, Nat.one_shiftLeft, Nat.testBit_two_pow]
    · simp [spot, hb]; omega
  rw [bit, bit]

theorem flips_bit (e : Choice) : (N.graph.observables e).testBit 0 = N.odd e N.near := by
  rw [Graph.observables_eq, Net.odd, (names (N := N)).count]
  refine testBit_pick fun i hi => ?_
  have := (names (N := N)).obs i hi
  rw [this]
  cases N.inc i N.near <;> simp

/-- Two sets that change the same at every place and not the same at the near side are twins. -/
theorem twins {ps : List Rat} (law : Law ps) {x y : Choice} (same : ∀ a < N.n, N.odd x a = N.odd y a) (other : N.odd x N.near ≠ N.odd y N.near) :
    (N.experiment law).Twin (N.experiment law).noneOrOther x y := by
  refine Experiment.twin_of (X := N.experiment law) ?_ fun e => other ?_
  · refine Nat.eq_of_testBit_eq fun k => ?_
    by_cases hk : k < N.n
    · exact (seen_bit x hk).trans ((same k hk).trans (seen_bit y hk).symm)
    · have big : 2 ^ N.n ≤ 2 ^ k := Nat.pow_le_pow_right (by decide) (by omega)
      exact (Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (seen_lt x) big)).trans
        (Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (seen_lt y) big)).symm
  · rw [← flips_bit, ← flips_bit]; exact congrArg (·.testBit 0) e

/-- Different sets. -/
def Apart (F G : List Nat) : Prop := ∃ i, ¬ (i ∈ F ↔ i ∈ G)

/-- At most one of different sets occurs exactly. -/
theorem one_exact {m : Nat} {𝓕 : List (List Nat)} (apart : 𝓕.Pairwise Apart) (lt : ∀ F ∈ 𝓕, ∀ i ∈ F, i < m) (y : Choice) :
    rsum 𝓕 (fun F => ind (∀ i ∈ List.range m, y i = decide (i ∈ F))) ≤ 1 := by
  induction 𝓕 with
  | nil => exact (by decide : (0 : Rat) ≤ 1)
  | cons F 𝓕 ih =>
    obtain ⟨here, apart⟩ := List.pairwise_cons.1 apart
    obtain ⟨lF, lt⟩ := List.forall_mem_cons.1 lt
    rw [rsum_cons]
    by_cases h : ∀ i ∈ List.range m, y i = decide (i ∈ F)
    · have none : rsum 𝓕 (fun G => ind (∀ i ∈ List.range m, y i = decide (i ∈ G))) = 0 := by
        rw [← rsum_zero 𝓕]
        refine rsum_congr fun G hG => ind_false fun h' => ?_
        obtain ⟨i, hi⟩ := here G hG
        have hm : i < m := Classical.byContradiction fun no => hi ⟨fun a => absurd (lF i a) no, fun a => absurd (lt G hG i a) no⟩
        have := (h i (List.mem_range.2 hm)).symm.trans (h' i (List.mem_range.2 hm))
        exact hi (by simpa using this)
      rw [none, ind_true h]; rw [Rat.add_zero]; exact Rat.le_refl
    · rw [ind_false h, Rat.zero_add]; exact ih apart lt

theorem wgt_two (q : Nat → Bool) (a b : Rat) (L : List Nat) :
    wgt (fun i => if q i then a else b) L = a ^ L.countP q * b ^ L.countP (fun i => !q i) := by
  induction L with
  | nil => simp [wgt, Rat.pow_zero]
  | cons i L ih =>
    rw [wgt, ih]
    cases c : q i <;> simp [c, Rat.pow_succ] <;> grind

theorem pow_le_pow {a b : Rat} (h₀ : 0 ≤ a) (h : a ≤ b) (n : Nat) : a ^ n ≤ b ^ n := by
  induction n with
  | zero => rw [Rat.pow_zero, Rat.pow_zero]; exact Rat.le_refl
  | succ n ih =>
    rw [Rat.pow_succ, Rat.pow_succ]
    exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_right ih h₀) (Rat.mul_le_mul_of_nonneg_left h (Rat.pow_nonneg (Rat.le_trans h₀ h)))

theorem rsum_const {α : Type} (l : List α) (c : Rat) : rsum l (fun _ => c) = l.length * c := by
  induction l with
  | nil => simp [Rat.zero_mul]
  | cons a l ih => rw [rsum_cons, ih, List.length_cons, Rat.natCast_add]; grind

theorem count_in {F : List Nat} (hF : F.Nodup) {m : Nat} (lt : ∀ i ∈ F, i < m) :
    (List.range m).countP (fun i => decide (i ∈ F)) = F.length := by
  rw [List.countP_eq_length_filter]
  refine (List.perm_iff_count.2 fun i => ?_).length_eq
  rw [List.Nodup.count (l := (List.range m).filter _) (List.nodup_range.filter _), List.Nodup.count hF]
  refine ite_congr (propext ⟨fun hi => by simpa using (List.mem_filter.1 hi).2, fun hi => List.mem_filter.2 ⟨List.mem_range.2 (lt i hi), by simpa using hi⟩⟩) (fun _ => rfl) (fun _ => rfl)

/-- The probability of exactly the edges of `F`, if each edge has the probability `p`. -/
theorem wgt_exact {p : Rat} {F : List Nat} (hF : F.Nodup) {m : Nat} (lt : ∀ i ∈ F, i < m) {π : Nat → Rat} (hπ : ∀ i < m, π i = p) :
    wgt (fun i => if decide (i ∈ F) then π i else 1 - π i) (List.range m) = p ^ F.length * (1 - p) ^ (m - F.length) := by
  have count := count_in hF lt
  have rest := List.length_eq_countP_add_countP (fun i => decide (i ∈ F)) (l := List.range m)
  rw [List.length_range, count] at rest
  have same : ∀ L : List Nat, (∀ i ∈ L, i < m) → wgt (fun i => if decide (i ∈ F) then π i else 1 - π i) L =
      wgt (fun i => if decide (i ∈ F) then p else 1 - p) L := fun L hL => by
    induction L with
    | nil => rfl
    | cons i L ih =>
      obtain ⟨hi, hL⟩ := List.forall_mem_cons.1 hL
      rw [wgt, wgt, ih hL, hπ i hi]
  rw [same _ fun i hi => List.mem_range.1 hi, wgt_two, count]
  congr 2
  simp only [Bool.decide_eq_true, decide_not] at rest ⊢
  omega

/-- **Halves of chains.**  Each edge of the graph is an error with probability `p ≤ 1/2`, independently.  `ws` is a list of
chains, each split into two sets with `k` edges and with at most `k` edges.  Together they change nothing at the places
and an odd number at the near side, and all these sets are different.  Then every decoder answers `⊥` or another value
than the flip at the near side with at least the probability of `k` given errors and no others, for each chain. -/
theorem halves {ps : List Rat} (law : Law ps) {p : Rat} (hps : ∀ i < N.m, ps.getD i 0 = p) (p₀ : 0 ≤ p) (half : 2 * p ≤ 1) {k : Nat}
    {ws : List (List Nat × List Nat)} (nodup : ∀ w ∈ ws, w.1.Nodup ∧ w.2.Nodup) (lt : ∀ w ∈ ws, (∀ i ∈ w.1, i < N.m) ∧ ∀ i ∈ w.2, i < N.m)
    (size : ∀ w ∈ ws, w.1.length = k ∧ w.2.length ≤ k) (closed : ∀ w ∈ ws, ∀ a < N.n, N.bd w.1 a = N.bd w.2 a)
    (crosses : ∀ w ∈ ws, N.bd w.1 N.near ≠ N.bd w.2 N.near) (apart : (ws.flatMap fun w => [w.1, w.2]).Pairwise Apart) (D : Nat → Option Nat) :
    Derives D (N.experiment law) (N.experiment law).noneOrOther .ge (ws.length * (p ^ k * (1 - p) ^ (N.m - k))) := by
  have E := Product.ofEx law
  have c₀ : 0 ≤ p ^ k * (1 - p) ^ (N.m - k) := Rat.mul_nonneg (Rat.pow_nonneg p₀) (Rat.pow_nonneg (by grind))
  -- one set
  have one {F : List Nat} (hF : F.Nodup) (hlt : ∀ i ∈ F, i < N.m) (short : F.length ≤ k) (hk : k ≤ N.m) {f : Choice → Rat} (hf : ∀ y, 0 ≤ f y) :
      p ^ k * (1 - p) ^ (N.m - k) * Ex ps (fun y => f (exact N.m F y)) ≤
        Ex ps fun y => ind (∀ i ∈ List.range N.m, y i = decide (i ∈ F)) * f y := by
    have key := E.exactly (L := List.range N.m) List.nodup_range (fun i => decide (i ∈ F)) (G := fun y => f (exact N.m F y)) fun i hi y c => by
      show f (exact N.m F (put y i c)) = f (exact N.m F y)
      congr 1; funext j
      have hi := List.mem_range.1 hi
      by_cases hj : j < N.m
      · simp only [exact, hj, if_true]
      · simp only [exact, hj, if_false, put, if_neg (show j ≠ i by omega)]
    have same : (fun y => ind (∀ i ∈ List.range N.m, y i = decide (i ∈ F)) * f y) =
        fun y => ind (∀ i ∈ List.range N.m, y i = decide (i ∈ F)) * f (exact N.m F y) := funext fun y => by
      by_cases h : ∀ i ∈ List.range N.m, y i = decide (i ∈ F)
      · congr 2; funext j
        by_cases hj : j < N.m
        · simp only [exact, hj, if_true]; exact h j (List.mem_range.2 hj)
        · simp only [exact, hj, if_false]
      · rw [ind_false h, Rat.zero_mul, Rat.zero_mul]
    rw [same, key, wgt_exact hF hlt hps]
    refine Rat.mul_le_mul_of_nonneg_right ?_ (E.nonneg fun y => hf _)
    -- fewer errors are more likely
    obtain ⟨j, rfl⟩ : ∃ j, k = F.length + j := ⟨k - F.length, by omega⟩
    have le := pow_le_pow p₀ (show p ≤ 1 - p by grind) j
    have := Rat.mul_le_mul_of_nonneg_left le (Rat.mul_nonneg (Rat.pow_nonneg (n := F.length) p₀) (Rat.pow_nonneg (a := 1 - p) (n := N.m - (F.length + j)) (by grind)))
    rw [pow_add, show N.m - F.length = N.m - (F.length + j) + j by omega, pow_add]
    grind
  have room : ∀ w ∈ ws, k ≤ N.m := fun w hw => by
    have := List.countP_le_length (p := fun i => decide (i ∈ w.1)) (l := List.range N.m)
    rwa [count_in (nodup w hw).1 (lt w hw).1, (size w hw).1, List.length_range] at this
  let share : (N.experiment law).Shares ((N.experiment law).Twin (N.experiment law).noneOrOther) :=
    { sum := fun Φ => rsum ws fun w => p ^ k * (1 - p) ^ (N.m - k) * Ex ps fun y => Φ (exact N.m w.1 y) (exact N.m w.2 y)
      add := fun Φ Ψ => by rw [← rsum_add]; exact rsum_congr fun w _ => by rw [← Rat.mul_add, ← Ex_add]
      mono := fun {Φ Ψ} le => rsum_le fun w hw => Rat.mul_le_mul_of_nonneg_left (Ex_mono law fun y => le _ _ (twins law
        (fun a ha => by rw [odd_exact (nodup w hw).1 (lt w hw).1, odd_exact (nodup w hw).2 (lt w hw).2]; exact closed w hw a ha)
        (by rw [odd_exact (nodup w hw).1 (lt w hw).1, odd_exact (nodup w hw).2 (lt w hw).2]; exact crosses w hw))) c₀
      own := fun f hf => by
        have each := rsum_le (l := ws) (f := fun w => p ^ k * (1 - p) ^ (N.m - k) * Ex ps fun y => f (exact N.m w.1 y) + f (exact N.m w.2 y))
          (g := fun w => rsum [w.1, w.2] fun F => Ex ps fun y => ind (∀ i ∈ List.range N.m, y i = decide (i ∈ F)) * f y) fun w hw => by
            have h₁ := one (nodup w hw).1 (lt w hw).1 (Nat.le_of_eq (size w hw).1) (room w hw) hf
            have h₂ := one (nodup w hw).2 (lt w hw).2 (size w hw).2 (room w hw) hf
            show p ^ k * (1 - p) ^ (N.m - k) * Ex ps (fun y => f (exact N.m w.1 y) + f (exact N.m w.2 y)) ≤ rsum [w.1, w.2] _
            rw [Ex_add]; simp only [rsum_cons, rsum_nil]; grind
        refine Rat.le_trans each ?_
        rw [← rsum_flatMap, ← E.sum]
        refine Ex_mono law fun y => ?_
        have : (rsum (ws.flatMap fun w => [w.1, w.2]) fun F => ind (∀ i ∈ List.range N.m, y i = decide (i ∈ F)) * f y) =
            f y * rsum (ws.flatMap fun w => [w.1, w.2]) fun F => ind (∀ i ∈ List.range N.m, y i = decide (i ∈ F)) := by
          rw [← rsum_mul]; exact rsum_congr fun F _ => Rat.mul_comm _ _
        rw [this]
        have := Rat.mul_le_mul_of_nonneg_left (one_exact apart (fun F hF => by
          obtain ⟨w, hw, hF⟩ := List.mem_flatMap.1 hF
          rcases List.mem_cons.1 hF with rfl | hF
          · exact (lt w hw).1
          · rw [List.mem_singleton.1 hF]; exact (lt w hw).2) y) (hf y)
        rwa [Rat.mul_one] at this }
  refine .lower (s := .ge) nofun (fun _ _ h => h) (.pairs share) ?_
  show _ ≤ rsum ws fun w => p ^ k * (1 - p) ^ (N.m - k) * Ex ps fun _ => 1
  rw [Ex_const, rsum_const]; grind

end Net

/-! ## Words -/

/-- The words with `n` letters, `k` of them `true`: the sets with `k` of `n` numbers. -/
def words : Nat → Nat → List (List Bool)
  | 0, 0 => [[]]
  | 0, _ + 1 => []
  | n + 1, 0 => (words n 0).map (false :: ·)
  | n + 1, k + 1 => (words n k).map (true :: ·) ++ (words n (k + 1)).map (false :: ·)

/-- How many sets with `k` of `n` numbers there are. -/
def choose : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => choose n k + choose n (k + 1)

theorem words_length (n k : Nat) : (words n k).length = choose n k := by
  induction n generalizing k with
  | zero => cases k <;> rfl
  | succ n ih => cases k <;> simp [words, choose, ih]

theorem mem_words {n k : Nat} {w : List Bool} (h : w ∈ words n k) : w.length = n ∧ w.count true = k := by
  induction n generalizing k w with
  | zero => cases k <;> simp_all [words]
  | succ n ih =>
    cases k with
    | zero =>
      obtain ⟨v, hv, rfl⟩ := List.mem_map.1 h
      simpa using ih hv
    | succ k =>
      rcases List.mem_append.1 h with h | h <;> obtain ⟨v, hv, rfl⟩ := List.mem_map.1 h <;> simpa using ih hv

theorem words_nodup (n k : Nat) : (words n k).Nodup := by
  induction n generalizing k with
  | zero => cases k <;> simp [words]
  | succ n ih =>
    cases k with
    | zero => exact List.Pairwise.map _ (fun _ _ h e => h (List.cons.inj e).2) (ih 0)
    | succ k =>
      refine List.nodup_append.2 ⟨List.Pairwise.map _ (fun _ _ h e => h (List.cons.inj e).2) (ih k),
        List.Pairwise.map _ (fun _ _ h e => h (List.cons.inj e).2) (ih (k + 1)), fun a ha b hb e => ?_⟩
      obtain ⟨_, _, rfl⟩ := List.mem_map.1 ha
      obtain ⟨_, _, rfl⟩ := List.mem_map.1 hb
      cases e

/-- Letter `q` of a word. -/
def letter (w : List Bool) (q : Nat) : Bool := w.getD q false

theorem word_ext {w w' : List Bool} (len : w.length = w'.length) (h : ∀ q < w.length, letter w q = letter w' q) : w = w' := by
  refine List.ext_getElem len fun q hq hq' => ?_
  have := h q hq
  simpa [letter, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hq, List.getElem?_eq_getElem hq'] using this

/-- The number of letters `b` as a number of positions. -/
theorem count_positions (w : List Bool) (b : Bool) : ((List.range w.length).filter fun q => letter w q == b).length = w.count b := by
  induction w with
  | nil => rfl
  | cons c w ih =>
    rw [List.length_cons, List.range_succ_eq_map, List.filter_cons, List.filter_map, List.count_cons]
    have : ((fun q => letter (c :: w) q == b) ∘ Nat.succ) = fun q => letter w q == b := funext fun q => by simp [letter]
    rw [this]
    have h : letter (c :: w) 0 = c := rfl
    rw [h]; split <;> simp_all

end LerProof
