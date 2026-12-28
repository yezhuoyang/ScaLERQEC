import LogicalQ.Counts
/-!
# The logical error rate of a decoder that finds the fewest errors

`Derives.fewest`: errors happen at `n` places, at each with the probability `u`.  The decoder promises two things: no other set of errors with this syndrome
has fewer errors than the one of its answer, and there is an answer for up to `K` errors.  Then "no answer, or not what the errors flip" is at most as likely as

    (n choose K + 1)·u^(K + 1)  +  the sum over all sets z with at most 2·K errors that flip an observable and no detector of  (|z| − 1 choose |z|/2)·u^(|z|/2)

The premises about the graph are lists that the kernel of Lean looks at (`Closed.lean`).  The decoder is not run: its promises are derived on its program.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open DecoderProof (Graph)

/-- What each error flips, as one number: first the detectors. -/
def outputs (G : Graph) (D : ℕ) : List ℕ := G.map fun e => e.dets + 2 ^ D * e.obs

theorem outputs_flip {D : ℕ} : ∀ {G : Graph} {x : ℕ → Bool}, (∀ e ∈ G, e.dets < 2 ^ D) →
    together (outputs G D) x % 2 ^ D = G.syndrome x ∧ together (outputs G D) x / 2 ^ D = G.observables x := by
  intro G
  induction G with
  | nil => intro x _; simp [outputs, together, Graph.syndrome, Graph.observables]
  | cons e G ih =>
    intro x small
    obtain ⟨h1, h2⟩ := ih (x := fun j => x (j + 1)) fun e he => small e (List.mem_cons_of_mem _ he)
    have he := small e List.mem_cons_self
    simp only [outputs, List.map_cons, together, Graph.syndrome, Graph.observables] at h1 h2 ⊢
    rw [Nat.xor_mod_two_pow, Nat.xor_div_two_pow, h1, h2]
    constructor <;> split <;> simp [Nat.mod_eq_of_lt he, Nat.div_eq_of_lt he, Nat.add_mul_div_left]

theorem count_size : ∀ {G : Graph} {x : DecoderProof.Choice}, G.count x = many G.length x := by
  intro G
  induction G with
  | nil => intro x; rfl
  | cons g G ih =>
    intro x
    have same : x ∘ Nat.succ = fun i => x (i + 1) := rfl
    rw [List.length_cons, many, ← ih]
    simp only [Graph.count, List.length_cons, List.range_succ_eq_map, List.filter_cons, List.filter_map]
    cases x 0 <;> simp [same, Nat.add_comm]

theorem size_all : ∀ {n : ℕ}, many n (fun _ => true) = n := by
  intro n; induction n with
  | zero => rfl
  | succ n ih => rw [many, ih]; simp [Nat.add_comm]

/-- Half of the errors in `z`. -/
def middle (n z : ℕ) : ℕ := many n z.testBit / 2

/-- How likely half of `z` is, where the other half does not count: `(|z| − 1 choose |z|/2)·u^(|z|/2)`. -/
noncomputable def tied (n : ℕ) (u : ℝ) (z : ℕ) : ℝ := (2 * middle n z - 1).choose (middle n z) * u ^ middle n z

section
variable {D K : ℕ} {X : Type} {C : DecoderProof.IR.Decoder X} {words : X} {G : Graph} {P : DecoderProof.Choice → Prop} {Z : List ℕ} {u : ℝ}

/-- **The fewest errors.**  Premises: the two promises of the decoder, all sets that flip an observable and no detector with at most `2·K` errors (`Z`), and that each
of them has an even number of errors. -/
theorem Derives.fewest (least : C.Fewest G D) (answers : C.Answered G P) (enough : ∀ x, G.count x ≤ K → P x) (dets : ∀ e ∈ G, e.dets < 2 ^ D)
    (all : ∀ x : ℕ → Bool, G.syndrome x = 0 → G.observables x ≠ 0 → many G.length x ≤ 2 * K → ∃ z ∈ Z, ∀ j < G.length, z.testBit j = x j)
    (good : ∀ z ∈ Z, G.syndrome z.testBit = 0 ∧ G.observables z.testBit ≠ 0 ∧ many G.length z.testBit % 2 = 0) (hu : 0 ≤ u) (le : u ≤ 1) :
    Derives (same u (single (outputs G D))) D C words (fun r => r.out ≠ some (r.errors.logical D)) .le
      (G.length.choose (K + 1) * u ^ (K + 1) + (Z.map (tied G.length u)).sum) := by
  have len : (outputs G D).length = G.length := List.length_map _
  let tie (z : ℕ) (r : Run) : Prop := middle G.length z ≤ r.errors.hits z.testBit ∧ r.out = some (r.errors.logical D ^^^ G.observables z.testBit)
  -- H-ties for each of them, and H-union
  have ties : Derives (same u (single (outputs G D))) D C words (fun r => ∃ z ∈ Z, tie z r) .le (Z.map (tied G.length u)).sum := by
    refine .any fun z hz => ?_
    obtain ⟨closed, ne, even⟩ := good z hz
    have ⟨h1, h2⟩ := outputs_flip (x := z.testBit) dets
    obtain ⟨a, ha, za⟩ : ∃ a < G.length, z.testBit a = true := by
      by_contra none
      push Not at none
      refine ne ?_
      rw [← h2, together_congr (y := fun _ => false) fun j hj => by simpa using none j (by rwa [len] at hj)]
      rw [together_none, Nat.zero_div]
    have parts := Nat.mod_add_div (together (outputs G D) z.testBit) (2 ^ D)
    rw [h1, h2, closed, Nat.zero_add] at parts
    exact .tie (a := a) parts.symm ne
      (by rw [len]; unfold middle; omega) (by rwa [len]) za hu le
  -- H-promise
  have promise : Derives (same u (single (outputs G D))) D C words (fun r => r.out ≠ some (r.errors.logical D) ∧ ¬ ∃ z ∈ Z, tie z r) .le
      (G.length.choose (K + 1) * u ^ (K + 1)) := by
    refine .promise (A := fun T => T.count ≤ K) (fun T hT few => ?_)
      (.upper (by simp) (fun r h => by show K + 1 ≤ _; rw [hits_all]; exact Nat.not_le.1 h) (.meets hu le (fun _ => true) (K + 1)) (by rw [size_all, len]))
    have flips := hT.flips
    have ⟨h1, h2⟩ := outputs_flip (x := T.at) dets
    have syndrome : T.syndrome D = G.syndrome T.at := by rw [Happened.syndrome, flips, h1]
    have logical : T.logical D = G.observables T.at := by rw [Happened.logical, flips, h2]
    have count : G.count T.at = T.count := by rw [hT.count, len, count_size]
    have low : G.syndrome T.at < 2 ^ D := by rw [← h1]; exact Nat.mod_lt _ (by positivity)
    obtain ⟨o, a⟩ := answers T.at (enough _ (count.trans_le few)) words
    obtain ⟨z, closed, flip, most, size⟩ := least.half low a
    obtain ⟨t, ends, is⟩ := a
    refine DecoderProof.IR.ends_iff.1 fun s e => ⟨t, by rw [e, syndrome]; exact ends, ?_⟩
    rintro ⟨other, none⟩
    have flip : t.var 15 = G.observables T.at ^^^ G.observables z := is.trans flip
    have ne : G.observables z ≠ 0 := fun h => other (by rw [flip, h, Nat.xor_zero, ← logical])
    obtain ⟨y, hy, same⟩ := all z closed ne (by rw [← count_size]; omega)
    have obs : G.observables y.testBit = G.observables z := by
      rw [← (outputs_flip (x := y.testBit) dets).2, ← (outputs_flip (x := z) dets).2, together_congr fun j hj => same j (by rwa [len] at hj)]
    refine none ⟨y, hy, ?_, by show some _ = some _; rw [flip, logical, obs]⟩
    have e1 : many G.length y.testBit = G.count z := by rw [count_size]; exact size_congr same
    have e2 : T.hits y.testBit = G.count fun i => z i && T.at i := by
      rw [hT.hits, len, count_size]
      exact size_congr fun j hj => by rw [same j hj, Bool.and_comm]
    show middle G.length y ≤ T.hits y.testBit
    rw [middle, e1, e2]; omega
  refine .upper (by simp) (fun r h => ?_) (.union promise ties) le_rfl
  by_cases some : ∃ z ∈ Z, tie z r
  · exact .inr some
  · exact .inl ⟨h, some⟩
end

/-! ## Counting the sets -/

/-- `together` for places that are the bits of a number. -/
def flipBits : List ℕ → ℕ → ℕ
  | [], _ => 0
  | v :: V, y => (if y % 2 = 1 then v else 0) ^^^ flipBits V (y / 2)

/-- `many` for places that are the bits of a number. -/
def manyBits : ℕ → ℕ → ℕ
  | 0, _ => 0
  | n + 1, y => y % 2 + manyBits n (y / 2)

theorem flipBits_eq : ∀ {V : List ℕ} {y : ℕ}, flipBits V y = together V y.testBit := by
  intro V
  induction V with
  | nil => intro y; rfl
  | cons v V ih =>
    intro y
    have next : (fun j => y.testBit (j + 1)) = (y / 2).testBit := by funext j; exact Nat.testBit_succ y j
    rw [flipBits, together, ih, next, Nat.testBit_zero]
    simp only [decide_eq_true_eq]

theorem manyBits_eq : ∀ {n y : ℕ}, manyBits n y = many n y.testBit := by
  intro n
  induction n with
  | zero => intro y; rfl
  | succ n ih =>
    intro y
    have next : (fun j => y.testBit (j + 1)) = (y / 2).testBit := by funext j; exact Nat.testBit_succ y j
    rw [manyBits, many, ih, next, Nat.testBit_zero]
    rcases Nat.mod_two_eq_zero_or_one y with h | h <;> simp [h]

/-- What a set of errors is: 0 if it flips no detector and no observable, 1 and 2 if it flips an observable and no detector and has `2·h₁` or `2·h₂` errors.  3 for all
others, and for sets with less than `least` errors. -/
def kindOf (V : List ℕ) (D least h₁ h₂ y : ℕ) : ℕ :=
  if manyBits V.length y < least then 3 else if flipBits V y = 0 then 0 else if flipBits V y % 2 ^ D ≠ 0 then 3
    else if manyBits V.length y = 2 * h₁ then 1 else if manyBits V.length y = 2 * h₂ then 2 else 3

theorem Tally.sum {kind : ℕ → ℕ} {f : ℕ → ℝ} {f1 f2 : ℝ} (h1 : ∀ y, kind y = 1 → f y = f1) (h2 : ∀ y, kind y = 2 → f y = f2) {l : List ℕ} {a b : ℕ}
    (h : Tally kind l a b) : ((l.filter fun y => kind y != 0).map f).sum = a * f1 + b * f2 := by
  obtain ⟨most, rfl, rfl⟩ := h
  induction l with
  | nil => simp
  | cons y l ih =>
    have i := ih fun y hy => most y (List.mem_cons_of_mem _ hy)
    have := most y List.mem_cons_self
    rcases (by omega : kind y = 0 ∨ kind y = 1 ∨ kind y = 2) with k | k | k
    · simpa [k] using i
    · have e1 : (y :: l).filter (fun y => kind y != 0) = y :: l.filter fun y => kind y != 0 := by simp [k]
      have e2 : (y :: l).filter (fun y => kind y == 1) = y :: l.filter fun y => kind y == 1 := by simp [k]
      have e3 : (y :: l).filter (fun y => kind y == 2) = l.filter fun y => kind y == 2 := by simp [k]
      rw [e1, e2, e3, List.map_cons, List.sum_cons, i, h1 y k, List.length_cons]; push_cast; ring
    · have e1 : (y :: l).filter (fun y => kind y != 0) = y :: l.filter fun y => kind y != 0 := by simp [k]
      have e2 : (y :: l).filter (fun y => kind y == 1) = l.filter fun y => kind y == 1 := by simp [k]
      have e3 : (y :: l).filter (fun y => kind y == 2) = y :: l.filter fun y => kind y == 2 := by simp [k]
      rw [e1, e2, e3, List.map_cons, List.sum_cons, i, h2 y k, List.length_cons]; push_cast; ring

section
variable {D K : ℕ} {X : Type} {C : DecoderProof.IR.Decoder X} {words : X} {G : Graph} {P : DecoderProof.Choice → Prop} {u : ℝ}

/-- **The fewest errors, for a code whose small sets are counted**: `a` sets of `2·h₁` errors and `b` sets of `2·h₂` errors flip an observable and no detector.
`table` and `sets` are looked at by the kernel of Lean, and they are about the graph.  Everything about the decoder is in its two promises. -/
theorem Derives.counted (least : C.Fewest G D) (answers : C.Answered G P) (enough : ∀ x, G.count x ≤ K → P x) {V : List ℕ} (is : V = outputs G D)
    (dets : ∀ e ∈ G, e.dets < 2 ^ D) {near : List (List ℕ)} (table : Near near G G.length D = true) {k few h₁ h₂ a b : ℕ} (hk : k + 1 = 2 * K)
    (room : 2 * K < 2 * few) (sets : Tally (kindOf V D few h₁ h₂) (closedSets near G G.length k) a b) (hu : 0 ≤ u) (le : u ≤ 1) :
    Derives (same u (single V)) D C words (fun r => r.out ≠ some (r.errors.logical D)) .le
      (G.length.choose (K + 1) * u ^ (K + 1) + (a * ((2 * h₁ - 1).choose h₁ * u ^ h₁) + b * ((2 * h₂ - 1).choose h₂ * u ^ h₂))) := by
  subst is
  have len : (outputs G D).length = G.length := List.length_map _
  have cases (y : ℕ) (h : kindOf (outputs G D) D few h₁ h₂ y ≤ 2) : few ≤ many G.length y.testBit ∧
      (kindOf (outputs G D) D few h₁ h₂ y ≠ 0 → G.syndrome y.testBit = 0 ∧ G.observables y.testBit ≠ 0) ∧
      (kindOf (outputs G D) D few h₁ h₂ y = 0 → G.observables y.testBit = 0) ∧
      (kindOf (outputs G D) D few h₁ h₂ y = 1 → many G.length y.testBit = 2 * h₁) ∧
      (kindOf (outputs G D) D few h₁ h₂ y = 2 → many G.length y.testBit = 2 * h₂) := by
    have ⟨e1, e2⟩ := outputs_flip (x := y.testBit) dets
    revert h
    simp only [kindOf, flipBits_eq, manyBits_eq, len, ← e1, ← e2]
    split
    · intro h; omega
    · rename_i big
      split
      · rename_i zero
        intro _
        exact ⟨Nat.not_lt.1 big, by simp, fun _ => by rw [zero, Nat.zero_div], by simp, by simp⟩
      · rename_i ne
        split
        · intro h; omega
        · rename_i closed
          have closed := not_not.1 closed
          have obs : together (outputs G D) y.testBit / 2 ^ D ≠ 0 := fun h => ne (by
            have := Nat.mod_add_div (together (outputs G D) y.testBit) (2 ^ D); rw [closed, h] at this; simpa using this.symm)
          split
          · rename_i size
            intro _
            exact ⟨Nat.not_lt.1 big, fun _ => ⟨closed, obs⟩, by simp, fun _ => size, by simp⟩
          · split
            · rename_i size
              intro _
              exact ⟨Nat.not_lt.1 big, fun _ => ⟨closed, obs⟩, by simp, by simp, fun _ => size⟩
            · intro h; omega
  have sum (y : ℕ) : tied G.length u y = (2 * middle G.length y - 1).choose (middle G.length y) * u ^ middle G.length y := rfl
  -- the kinds, and the sum over the list
  have kinds := sets.most
  have total := Tally.sum (kind := kindOf (outputs G D) D few h₁ h₂)
    (f := fun y => if kindOf (outputs G D) D few h₁ h₂ y ≤ 2 then tied G.length u y else
      if kindOf (outputs G D) D few h₁ h₂ y = 1 then (2 * h₁ - 1).choose h₁ * u ^ h₁ else (2 * h₂ - 1).choose h₂ * u ^ h₂)
    (f1 := (2 * h₁ - 1).choose h₁ * u ^ h₁) (f2 := (2 * h₂ - 1).choose h₂ * u ^ h₂)
    (fun y h => by
      have := (cases y (by omega)).2.2.2.1 h
      dsimp only
      rw [if_pos (by omega), sum, middle, this, Nat.mul_div_cancel_left _ (by decide)])
    (fun y h => by
      have := (cases y (by omega)).2.2.2.2 h
      dsimp only
      rw [if_pos (by omega), sum, middle, this, Nat.mul_div_cancel_left _ (by decide)]) sets
  have low : ∀ x, G.syndrome x < 2 ^ D := fun x => by rw [← (outputs_flip (x := x) dets).1]; exact Nat.mod_lt _ (by positivity)
  refine .upper (by simp) (fun _ => id) (.fewest (Z := (closedSets near G G.length k).filter fun y => kindOf (outputs G D) D few h₁ h₂ y != 0) least answers enough dets
    (fun x closed ne small => ?_) (fun z hz => ?_) hu le) ?_
  · -- nothing is missed
    obtain ⟨y, hy, same⟩ := closed_in table low (by omega) (fun y hy => (cases y (kinds y hy)).1) closed (by omega) (by
      by_contra none
      push Not at none
      refine ne ?_
      rw [← (outputs_flip (x := x) dets).2, together_congr (y := fun _ => false) fun j hj => by simpa using none j (by rwa [len] at hj)]
      rw [together_none, Nat.zero_div])
    refine ⟨y, List.mem_filter.2 ⟨hy, ?_⟩, same⟩
    rw [bne_iff_ne]
    intro zero
    refine ne ?_
    rw [← (cases y (kinds y hy)).2.2.1 zero, ← (outputs_flip (x := x) dets).2, ← (outputs_flip (x := y.testBit) dets).2,
      together_congr fun j hj => (same j (by rwa [len] at hj)).symm]
  · obtain ⟨hz, kind⟩ := List.mem_filter.1 hz
    rw [bne_iff_ne] at kind
    have most := kinds z hz
    obtain ⟨-, h1, -, h3, h4⟩ := cases z most
    refine ⟨(h1 kind).1, (h1 kind).2, ?_⟩
    rcases (by omega : kindOf (outputs G D) D few h₁ h₂ z = 1 ∨ kindOf (outputs G D) D few h₁ h₂ z = 2) with h | h
    · rw [h3 h]; omega
    · rw [h4 h]; omega
  · rw [← total]
    refine add_le_add_right (le_of_eq (congrArg List.sum (List.map_congr_left fun y hy => ?_))) _
    rw [if_pos (kinds y (List.mem_of_mem_filter hy))]
end
end LogicalQ.Noise
