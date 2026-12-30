import LogicalQ.Counts
/-!
# The logical error rate of a decoder that finds the fewest errors

Errors happen at `n` places, at each with the probability `u`.  The decoder promises two things: no other set of errors with this syndrome has fewer errors than the
one of its answer, and there is an answer for up to `K` errors.  Let `Z` be all sets with at most `2·K` errors that flip an observable and no detector (`Small`).

* `Answer.least`: after up to `K` errors `T`, the answer is `L(T)`, or `A(z)` for a `z` in `Z` (`Tie`): at least half of `z` is in `T`, and the answer is `L(T ⊕ z)`.
* `Small.tie`: `ℙ[A(z)] ≤ (2h − 1 choose h)·u^h` for `|z| = 2h`, for every decoder (H-ties).
* `Derives.fewest`: `ℙ[no answer, or not what the errors flip] ≤ (n choose K + 1)·u^(K + 1) + Σ_z (2h − 1 choose h)·u^h`

The premises about the graph are lists that the kernel of Lean looks at (`Counts.lean`).  The decoder is not run: its promises are derived on its program.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open DecoderProof (Graph)

/-- What each error flips, as one number: first the detectors. -/
def outputs (G : Graph) (D : ℕ) : List ℕ := G.map fun e => e.dets + 2 ^ D * e.obs

theorem outputs_flip {D : ℕ} : ∀ {G : Graph} {x : ℕ → Bool}, (∀ e ∈ G, e.dets < 2 ^ D) →
    flipsAt (outputs G D) x % 2 ^ D = G.syndrome x ∧ flipsAt (outputs G D) x / 2 ^ D = G.observables x := by
  intro G
  induction G with
  | nil => intro x _; simp [outputs, flipsAt, Graph.syndrome, Graph.observables]
  | cons e G ih =>
    intro x small
    obtain ⟨h1, h2⟩ := ih (x := fun j => x (j + 1)) fun e he => small e (List.mem_cons_of_mem _ he)
    have he := small e List.mem_cons_self
    simp only [outputs, List.map_cons, flipsAt, Graph.syndrome, Graph.observables] at h1 h2 ⊢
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

/-! ## The order of the edges, and their weights, do not matter -/

theorem flipsAt_perm {L L' : List ℕ} (h : L.Perm L') : ∀ x : ℕ → Bool, ∃ y : ℕ → Bool, flipsAt L' y = flipsAt L x ∧ many L'.length y = many L.length x := by
  induction h with
  | nil => exact fun x => ⟨x, rfl, rfl⟩
  | cons v _ ih =>
    intro x
    obtain ⟨y, h1, h2⟩ := ih fun j => x (j + 1)
    refine ⟨fun j => match j with | 0 => x 0 | j + 1 => y j, ?_, ?_⟩
    · simp only [flipsAt]; rw [h1]
    · simp only [List.length_cons, many]; rw [h2]
  | swap v w l =>
    intro x
    refine ⟨fun j => match j with | 0 => x 1 | 1 => x 0 | j + 2 => x (j + 2), ?_, ?_⟩
    · simp only [flipsAt]; rw [← Nat.xor_assoc, ← Nat.xor_assoc]; congr 1; exact Nat.xor_comm _ _
    · show (x 1).toNat + ((x 0).toNat + many l.length fun j => x (j + 2)) = (x 0).toNat + ((x 1).toNat + many l.length fun j => x (j + 2)); omega
  | trans _ _ ih1 ih2 =>
    intro x
    obtain ⟨y, h1, h2⟩ := ih1 x
    obtain ⟨z, h3, h4⟩ := ih2 y
    exact ⟨z, h3.trans h1, h4.trans h2⟩

theorem graph_perm {G H : Graph} {D : ℕ} (dG : ∀ e ∈ G, e.dets < 2 ^ D) (dH : ∀ e ∈ H, e.dets < 2 ^ D) (h : (outputs G D).Perm (outputs H D)) (x : ℕ → Bool) :
    ∃ y : ℕ → Bool, H.syndrome y = G.syndrome x ∧ H.observables y = G.observables x ∧ H.count y = G.count x := by
  obtain ⟨y, h1, h2⟩ := flipsAt_perm h x
  have ⟨a1, a2⟩ := outputs_flip (x := x) dG
  have ⟨b1, b2⟩ := outputs_flip (x := y) dH
  refine ⟨y, by rw [← b1, ← a1, h1], by rw [← b2, ← a2, h1], ?_⟩
  rwa [count_size, count_size, ← show (outputs G D).length = G.length from List.length_map _, ← show (outputs H D).length = H.length from List.length_map _]

section
variable {D K : ℕ} {X : Type} {C : DecoderProof.IR.Decoder X} {words : X} {G H : Graph}

/-- The promise does not depend on the order of the edges. -/
theorem fewest_perm (dG : ∀ e ∈ G, e.dets < 2 ^ D) (dH : ∀ e ∈ H, e.dets < 2 ^ D) (h : (outputs G D).Perm (outputs H D)) (least : C.Fewest G D) : C.Fewest H D := by
  intro s small words o a
  obtain ⟨y, h1, h2, h3⟩ := least s small words o a
  obtain ⟨z, e1, e2, e3⟩ := graph_perm dG dH h y
  refine ⟨z, e1.trans h1, e2.trans h2, fun x hx => ?_⟩
  obtain ⟨w, i1, -, i3⟩ := graph_perm dH dG h.symm x
  rw [e3, ← i3]; exact h3 w (i1.trans hx)

theorem answered_perm (dG : ∀ e ∈ G, e.dets < 2 ^ D) (dH : ∀ e ∈ H, e.dets < 2 ^ D) (h : (outputs G D).Perm (outputs H D)) (answers : C.Answered G fun x => G.count x ≤ K) :
    C.Answered H fun x => H.count x ≤ K := by
  intro x few words
  obtain ⟨w, i1, -, i3⟩ := graph_perm dH dG h.symm x
  rw [← i1]; exact answers w (i3.trans_le few) words
end

/-! ## Sets that no decoder can see -/

/-- Half of the errors in `z`. -/
def middle (n z : ℕ) : ℕ := many n z.testBit / 2

/-- **`A(z)`**: at least half of `z` has happened, and the answer is what the errors flip without this part and with the rest of `z`: `c = L(T ⊕ z)`. -/
def Tie (G : Graph) (D z : ℕ) (r : Run) : Prop := middle G.length z ≤ r.errors.hits z.testBit ∧ r.out = some (r.errors.logical D ^^^ G.observables z.testBit)

/-- **All sets `z` with `∂z = 0`, `L(z) ≠ 0` and `|z| ≤ most`**: `a` of them have `2·h₁` errors and are in the list `Z₁`, and `b` of them have `2·h₂` errors and are in `Z₂`.
Each number is a set: bit `j` is the edge number `j`. -/
structure Small (G : Graph) (most h₁ h₂ a b : ℕ) (Z₁ Z₂ : List ℕ) : Prop where
  all : ∀ x : ℕ → Bool, G.syndrome x = 0 → G.observables x ≠ 0 → many G.length x ≤ most → ∃ z ∈ Z₁ ++ Z₂, ∀ j < G.length, z.testBit j = x j
  first : ∀ z ∈ Z₁, G.syndrome z.testBit = 0 ∧ G.observables z.testBit ≠ 0 ∧ many G.length z.testBit = 2 * h₁
  second : ∀ z ∈ Z₂, G.syndrome z.testBit = 0 ∧ G.observables z.testBit ≠ 0 ∧ many G.length z.testBit = 2 * h₂
  one : Z₁.length = a
  two : Z₂.length = b

section
variable {D K h₁ h₂ a b : ℕ} {X : Type} {C : DecoderProof.IR.Decoder X} {words : X} {G : Graph} {Z₁ Z₂ : List ℕ} {u : ℝ}

/-- **H-ties** for one of them, for every decoder -/
theorem Derives.tied (dets : ∀ e ∈ G, e.dets < 2 ^ D) {z h : ℕ} (closed : G.syndrome z.testBit = 0) (ne : G.observables z.testBit ≠ 0)
    (size : many G.length z.testBit = 2 * h) (hu : 0 ≤ u) (le : u ≤ 1) :
    Derives (same u (single (outputs G D))) D C words (Tie G D z) .le ((2 * h - 1).choose h * u ^ h) := by
  have len : (outputs G D).length = G.length := List.length_map _
  have ⟨h1, h2⟩ := outputs_flip (x := z.testBit) dets
  obtain ⟨a, ha, za⟩ : ∃ a < G.length, z.testBit a = true := by
    by_contra none
    push Not at none
    refine ne ?_
    rw [← h2, flipsAt_congr (y := fun _ => false) fun j hj => by simpa using none j (by rwa [len] at hj)]
    rw [flipsAt_none, Nat.zero_div]
  have parts := Nat.mod_add_div (flipsAt (outputs G D) z.testBit) (2 ^ D)
  rw [h1, h2, closed, Nat.zero_add] at parts
  have m : middle G.length z = h := by rw [middle, size, Nat.mul_div_cancel_left _ (by decide)]
  unfold Tie
  rw [m]
  exact .tie (a := a) parts.symm ne (by rwa [len]) (by rwa [len]) za hu le

theorem same_sum {l : List ℕ} {q : ℝ} : (l.map fun _ => q).sum = l.length * q := by simp

/-- **H-union** over all of them, for every decoder -/
theorem Small.tie (S : Small G (2 * K) h₁ h₂ a b Z₁ Z₂) (dets : ∀ e ∈ G, e.dets < 2 ^ D) (hu : 0 ≤ u) (le : u ≤ 1) :
    Derives (same u (single (outputs G D))) D C words (fun r => ∃ z ∈ Z₁ ++ Z₂, Tie G D z r) .le
      (a * ((2 * h₁ - 1).choose h₁ * u ^ h₁) + b * ((2 * h₂ - 1).choose h₂ * u ^ h₂)) := by
  refine .upper (by simp) (fun r ⟨z, hz, h⟩ => (List.mem_append.1 hz).imp (⟨z, ·, h⟩) (⟨z, ·, h⟩))
    (.union (.any (f := fun _ => (2 * h₁ - 1).choose h₁ * u ^ h₁) fun z hz => ?_) (.any (f := fun _ => (2 * h₂ - 1).choose h₂ * u ^ h₂) fun z hz => ?_)) (le_of_eq ?_)
  · obtain ⟨h1, h2, h3⟩ := S.first z hz; exact .tied dets h1 h2 h3 hu le
  · obtain ⟨h1, h2, h3⟩ := S.second z hz; exact .tied dets h1 h2 h3 hu le
  · rw [same_sum, same_sum, S.one, S.two]

/-- **What the two promises say about the answer**: it is what the errors flip, or `A(z)` for one of the sets. -/
theorem Answer.least (least : C.Fewest G D) (answers : C.Answered G fun x => G.count x ≤ K) (dets : ∀ e ∈ G, e.dets < 2 ^ D) (S : Small G (2 * K) h₁ h₂ a b Z₁ Z₂)
    {T : Happened} (hT : Possible (same u (single (outputs G D))) T) (few : T.count ≤ K) :
    Answer D C words T fun c => c = T.logical D ∨ ∃ z ∈ Z₁ ++ Z₂, Tie G D z ⟨T, some c⟩ := by
  have len : (outputs G D).length = G.length := List.length_map _
  have flips := hT.flips
  have ⟨h1, h2⟩ := outputs_flip (x := T.at) dets
  have syndrome : T.syndrome D = G.syndrome T.at := by rw [Happened.syndrome, flips, h1]
  have logical : T.logical D = G.observables T.at := by rw [Happened.logical, flips, h2]
  have count : G.count T.at = T.count := by rw [hT.count, len, count_size]
  have low : G.syndrome T.at < 2 ^ D := by rw [← h1]; exact Nat.mod_lt _ (by positivity)
  obtain ⟨o, a⟩ := answers T.at (count.trans_le few) words
  obtain ⟨z, closed, flip, most, size⟩ := least.half low a
  obtain ⟨t, ends, is⟩ := a
  refine DecoderProof.IR.ends_iff.1 fun s e => ⟨t, by rw [e, syndrome]; exact ends, or_iff_not_imp_left.2 fun other => ?_⟩
  have flip : t.var 15 = G.observables T.at ^^^ G.observables z := is.trans flip
  have ne : G.observables z ≠ 0 := fun h => other (by rw [flip, h, Nat.xor_zero, ← logical])
  obtain ⟨y, hy, same⟩ := S.all z closed ne (by rw [← count_size]; omega)
  have obs : G.observables y.testBit = G.observables z := by
    rw [← (outputs_flip (x := y.testBit) dets).2, ← (outputs_flip (x := z) dets).2, flipsAt_congr fun j hj => same j (by rwa [len] at hj)]
  refine ⟨y, hy, ?_, by show some _ = some _; rw [flip, logical, obs]⟩
  have e1 : many G.length y.testBit = G.count z := by rw [count_size]; exact size_congr same
  have e2 : T.hits y.testBit = G.count fun i => z i && T.at i := by
    rw [hT.hits, len, count_size]
    exact size_congr fun j hj => by rw [same j hj, Bool.and_comm]
  show middle G.length y ≤ T.hits y.testBit
  rw [middle, e1, e2]; omega

/-- **H-sum** as an upper end: `k` errors or more -/
theorem Derives.many_errors (hu : 0 ≤ u) (le : u ≤ 1) (V : List ℕ) (k : ℕ) :
    Derives (same u (single V)) D C words (fun r => k ≤ r.errors.count) .le (V.length.choose k * u ^ k) :=
  .upper (by simp) (fun r h => by show k ≤ _; rw [hits_all]; exact h) (.meets hu le (fun _ => true) k) (by rw [size_all])

/-- **H-promise**: without a tie, the event needs many errors. -/
theorem Derives.no_tie (least : C.Fewest G D) (answers : C.Answered G fun x => G.count x ≤ K) (dets : ∀ e ∈ G, e.dets < 2 ^ D)
    (S : Small G (2 * K) h₁ h₂ a b Z₁ Z₂) (hu : 0 ≤ u) (le : u ≤ 1) :
    Derives (same u (single (outputs G D))) D C words (fun r => r.out ≠ some (r.errors.logical D) ∧ ¬ ∃ z ∈ Z₁ ++ Z₂, Tie G D z r) .le
      (G.length.choose (K + 1) * u ^ (K + 1)) := by
  have len : (outputs G D).length = G.length := List.length_map _
  exact .promise (A := fun T => T.count ≤ K) (fun T hT few => (Answer.least least answers dets S hT few).weaken fun c h ⟨other, no⟩ => h.elim (fun h => other (by rw [h])) no)
    (.upper (by simp) (fun r h => Nat.not_le.1 h) (.many_errors hu le _ (K + 1)) (by rw [len]))

/-- **The fewest errors.** -/
theorem Derives.fewest (least : C.Fewest G D) (answers : C.Answered G fun x => G.count x ≤ K) (dets : ∀ e ∈ G, e.dets < 2 ^ D)
    (S : Small G (2 * K) h₁ h₂ a b Z₁ Z₂) (hu : 0 ≤ u) (le : u ≤ 1) :
    Derives (same u (single (outputs G D))) D C words (fun r => r.out ≠ some (r.errors.logical D)) .le
      (G.length.choose (K + 1) * u ^ (K + 1) + (a * ((2 * h₁ - 1).choose h₁ * u ^ h₁) + b * ((2 * h₂ - 1).choose h₂ * u ^ h₂))) := by
  refine .upper (by simp) (fun r h => ?_) (.union (.no_tie least answers dets S hu le) (S.tie dets hu le)) le_rfl
  by_cases some : ∃ z ∈ Z₁ ++ Z₂, Tie G D z r
  · exact .inr some
  · exact .inl ⟨h, some⟩
end

/-! ## Counting the sets -/

/-- `flipsAt` for places that are the bits of a number. -/
def flipBits : List ℕ → ℕ → ℕ
  | [], _ => 0
  | v :: V, y => (if y % 2 = 1 then v else 0) ^^^ flipBits V (y / 2)

/-- `many` for places that are the bits of a number. -/
def manyBits : ℕ → ℕ → ℕ
  | 0, _ => 0
  | n + 1, y => y % 2 + manyBits n (y / 2)

theorem flipBits_eq : ∀ {V : List ℕ} {y : ℕ}, flipBits V y = flipsAt V y.testBit := by
  intro V
  induction V with
  | nil => intro y; rfl
  | cons v V ih =>
    intro y
    have next : (fun j => y.testBit (j + 1)) = (y / 2).testBit := by funext j; exact Nat.testBit_succ y j
    rw [flipBits, flipsAt, ih, next, Nat.testBit_zero]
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

/-- **All sets that flip an observable are in the list**, if each of them in it has at least `few` edges, each other one at least `least`, and there is no room for both. -/
theorem closed_in_some {G : Graph} {D k least few : ℕ} {near : List (List ℕ)} (dets : ∀ e ∈ G, e.dets < 2 ^ D) (table : Near near G G.length D = true)
    (small : ∀ x, G.syndrome x < 2 ^ D) (le : least ≤ few) (room : k + 1 < least + few) (big : ∀ y ∈ closedSets near G G.length k, least ≤ many G.length y.testBit)
    (more : ∀ y ∈ closedSets near G G.length k, G.observables y.testBit ≠ 0 → few ≤ many G.length y.testBit) :
    ∀ (N : ℕ) (z : ℕ → Bool), many G.length z ≤ N → G.syndrome z = 0 → many G.length z ≤ k + 1 → G.observables z ≠ 0 →
      ∃ y ∈ closedSets near G G.length k, ∀ j < G.length, y.testBit j = z j := by
  have len : (outputs G D).length = G.length := List.length_map _
  have same {x y : ℕ → Bool} (h : ∀ j < G.length, x j = y j) : G.observables x = G.observables y := by
    rw [← (outputs_flip (x := x) dets).2, ← (outputs_flip (x := y) dets).2, flipsAt_congr fun j hj => h j (by rwa [len] at hj)]
  have zero {x : ℕ → Bool} (h : ∀ j < G.length, x j = false) : G.observables x = 0 := by
    rw [← (outputs_flip (x := x) dets).2, flipsAt_congr (y := fun _ => false) fun j hj => h j (by rwa [len] at hj), flipsAt_none, Nat.zero_div]
  have one {x : ℕ → Bool} {j : ℕ} (hj : j < G.length) (h : x j = true) : 1 ≤ many G.length x := by have := size_without (n := G.length) (x := x) hj h; omega
  intro N
  induction N with
  | zero =>
    intro z size _ _ ne
    exact absurd (zero fun j hj => by
      cases h : z j
      · rfl
      · have := one hj h; omega) ne
  | succ N ih =>
    intro z size closed short ne
    have some : ∃ i < G.length, z i = true := by
      by_contra none
      push Not at none
      exact ne (zero fun j hj => by simpa using none j hj)
    obtain ⟨y, hy, w, rfl, h2, h3, i, hi, h4⟩ := closed_part table small closed short some
    have low : ∀ j < G.length, (state G w).testBit j = w j := fun j hj => state_low hj
    have size_w : least ≤ many G.length w := by have := big _ hy; rwa [size_congr low] at this
    have rest : many G.length (fun j => z j ^^ w j) + many G.length w = many G.length z := by
      have := (@size_xor G.length z w).1
      have e : many G.length (fun j => z j && w j) = many G.length w := size_congr fun j hj => by
        have := h3 j hj
        cases hw : w j <;> cases hz : z j <;> simp_all
      omega
    have := one hi h4
    by_cases none : ∀ j < G.length, (z j ^^ w j) = false
    · refine ⟨_, hy, fun j hj => ?_⟩
      rw [low j hj]
      have := none j hj
      cases hw : w j <;> cases hz : z j <;> simp_all
    · exfalso
      push Not at none
      obtain ⟨j, hj, h⟩ := none
      have closed' : G.syndrome (fun j => z j ^^ w j) = 0 := by rw [Graph.syndrome_xor, closed, h2]; rfl
      by_cases flips : G.observables (fun j => z j ^^ w j) = 0
      · -- this part flips an observable, and in the rest there is a part, too
        have obs : G.observables w ≠ 0 := fun e => ne (by rw [Graph.observables_xor, e, Nat.xor_zero] at flips; exact flips)
        have large : few ≤ many G.length w := by have := more _ hy (by rwa [same low]); rwa [size_congr low] at this
        obtain ⟨y', hy', w', rfl, -, h3', -⟩ := closed_part (k := k) (z := fun j => z j ^^ w j) table small closed' (by omega) ⟨j, hj, by simpa using h⟩
        have size' : least ≤ many G.length w' := by have := big _ hy'; rwa [size_congr fun j hj => state_low (G := G) (x := w') hj] at this
        have part : many G.length w' ≤ many G.length fun j => z j ^^ w j := size_mono h3'
        omega
      · obtain ⟨y', hy', e⟩ := ih (fun j => z j ^^ w j) (by omega) closed' (by omega) flips
        have large : few ≤ many G.length y'.testBit := more _ hy' (by rwa [same e])
        rw [size_congr e] at large
        omega

/-- What a set of errors is: 1 and 2 if it flips an observable and no detector and has `2·h₁` or `2·h₂` errors, 0 if it flips nothing.  3 for all others, for sets of the kinds
1 and 2 with less than `few` errors, and for those of the kind 0 with less than `least`. -/
def kindIn (V : List ℕ) (D least few h₁ h₂ y : ℕ) : ℕ :=
  if flipBits V y = 0 then if manyBits V.length y < least then 3 else 0 else if manyBits V.length y < few then 3 else if flipBits V y % 2 ^ D ≠ 0 then 3
    else if manyBits V.length y = 2 * h₁ then 1 else if manyBits V.length y = 2 * h₂ then 2 else 3

/-- The same with one number for all sets. -/
def kindOf (V : List ℕ) (D least h₁ h₂ y : ℕ) : ℕ :=
  if manyBits V.length y < least then 3 else if flipBits V y = 0 then 0 else if flipBits V y % 2 ^ D ≠ 0 then 3
    else if manyBits V.length y = 2 * h₁ then 1 else if manyBits V.length y = 2 * h₂ then 2 else 3

theorem kindOf_in (V : List ℕ) (D least h₁ h₂ : ℕ) : kindOf V D least h₁ h₂ = kindIn V D least least h₁ h₂ := by
  funext y
  unfold kindOf kindIn
  by_cases h : manyBits V.length y < least <;> by_cases e : flipBits V y = 0 <;> simp [h, e]

/-- **The sets are counted**: `a` sets of `2·h₁` errors and `b` sets of `2·h₂` errors flip an observable and no detector.  `table` and `sets` are looked at by the kernel
of Lean, and they are about the graph. -/
theorem Tally.small_in {G : Graph} {D K : ℕ} {V : List ℕ} (is : V = outputs G D) (dets : ∀ e ∈ G, e.dets < 2 ^ D) {near : List (List ℕ)}
    (table : Near near G G.length D = true) {k least few h₁ h₂ a b : ℕ} (hk : k + 1 = 2 * K) (le : least ≤ few) (room : 2 * K < least + few)
    (sets : Tally (kindIn V D least few h₁ h₂) (closedSets near G G.length k) a b) :
    Small G (2 * K) h₁ h₂ a b ((closedSets near G G.length k).filter fun y => kindIn V D least few h₁ h₂ y == 1)
      ((closedSets near G G.length k).filter fun y => kindIn V D least few h₁ h₂ y == 2) := by
  subst is
  have len : (outputs G D).length = G.length := List.length_map _
  have cases (y : ℕ) (h : kindIn (outputs G D) D least few h₁ h₂ y ≤ 2) : least ≤ many G.length y.testBit ∧
      (kindIn (outputs G D) D least few h₁ h₂ y ≠ 0 → few ≤ many G.length y.testBit ∧ G.syndrome y.testBit = 0 ∧ G.observables y.testBit ≠ 0) ∧
      (kindIn (outputs G D) D least few h₁ h₂ y = 0 → G.observables y.testBit = 0) ∧
      (kindIn (outputs G D) D least few h₁ h₂ y = 1 → many G.length y.testBit = 2 * h₁) ∧
      (kindIn (outputs G D) D least few h₁ h₂ y = 2 → many G.length y.testBit = 2 * h₂) := by
    have ⟨e1, e2⟩ := outputs_flip (x := y.testBit) dets
    revert h
    simp only [kindIn, flipBits_eq, manyBits_eq, len, ← e1, ← e2]
    split
    · rename_i zero
      split
      · intro h; omega
      · rename_i big
        intro _
        exact ⟨Nat.not_lt.1 big, by simp, fun _ => by rw [zero, Nat.zero_div], by simp, by simp⟩
    · rename_i ne
      split
      · intro h; omega
      · rename_i big
        have large := Nat.not_lt.1 big
        split
        · intro h; omega
        · rename_i closed
          have closed := not_not.1 closed
          have obs : flipsAt (outputs G D) y.testBit / 2 ^ D ≠ 0 := fun h => ne (by
            have := Nat.mod_add_div (flipsAt (outputs G D) y.testBit) (2 ^ D); rw [closed, h] at this; simpa using this.symm)
          split
          · rename_i size
            intro _
            exact ⟨le.trans large, fun _ => ⟨large, closed, obs⟩, by simp, fun _ => size, by simp⟩
          · split
            · rename_i size
              intro _
              exact ⟨le.trans large, fun _ => ⟨large, closed, obs⟩, by simp, by simp, fun _ => size⟩
            · intro h; omega
  have kinds := sets.most
  have low : ∀ x, G.syndrome x < 2 ^ D := fun x => by rw [← (outputs_flip (x := x) dets).1]; exact Nat.mod_lt _ (by positivity)
  refine ⟨fun x closed ne small => ?_, fun z hz => ?_, fun z hz => ?_, sets.one, sets.two⟩
  · -- nothing is missed
    obtain ⟨y, hy, same⟩ := closed_in_some dets table low le (by omega) (fun y hy => (cases y (kinds y hy)).1)
      (fun y hy ne => ((cases y (kinds y hy)).2.1 fun zero => ne ((cases y (kinds y hy)).2.2.1 zero)).1) _ x le_rfl closed (by omega) ne
    have not_zero : kindIn (outputs G D) D least few h₁ h₂ y ≠ 0 := by
      intro zero
      refine ne ?_
      rw [← (cases y (kinds y hy)).2.2.1 zero, ← (outputs_flip (x := x) dets).2, ← (outputs_flip (x := y.testBit) dets).2,
        flipsAt_congr fun j hj => (same j (by rwa [len] at hj)).symm]
    have most := kinds y hy
    refine ⟨y, ?_, same⟩
    rcases (by omega : kindIn (outputs G D) D least few h₁ h₂ y = 1 ∨ kindIn (outputs G D) D least few h₁ h₂ y = 2) with h | h
    · exact List.mem_append_left _ (List.mem_filter.2 ⟨hy, by rw [h]; rfl⟩)
    · exact List.mem_append_right _ (List.mem_filter.2 ⟨hy, by rw [h]; rfl⟩)
  · obtain ⟨-, kind⟩ := List.mem_filter.1 hz
    have kind := beq_iff_eq.1 kind
    obtain ⟨-, h1, -, h3, -⟩ := cases z (by omega)
    exact ⟨(h1 (by omega)).2.1, (h1 (by omega)).2.2, h3 kind⟩
  · obtain ⟨-, kind⟩ := List.mem_filter.1 hz
    have kind := beq_iff_eq.1 kind
    obtain ⟨-, h1, -, -, h4⟩ := cases z (by omega)
    exact ⟨(h1 (by omega)).2.1, (h1 (by omega)).2.2, h4 kind⟩

/-- The same with one number for all sets. -/
theorem Tally.small {G : Graph} {D K : ℕ} {V : List ℕ} (is : V = outputs G D) (dets : ∀ e ∈ G, e.dets < 2 ^ D) {near : List (List ℕ)}
    (table : Near near G G.length D = true) {k few h₁ h₂ a b : ℕ} (hk : k + 1 = 2 * K) (room : 2 * K < 2 * few)
    (sets : Tally (kindOf V D few h₁ h₂) (closedSets near G G.length k) a b) :
    Small G (2 * K) h₁ h₂ a b ((closedSets near G G.length k).filter fun y => kindOf V D few h₁ h₂ y == 1)
      ((closedSets near G G.length k).filter fun y => kindOf V D few h₁ h₂ y == 2) := by
  rw [kindOf_in] at sets ⊢
  exact sets.small_in is dets table hk le_rfl (by omega)
end LogicalQ.Noise
