import LerProof.EveryTwins
/-!
# A lower end for every decoder, from independent pieces of the noise

What is seen of an error is one number `v`, with the detectors and the observables as its bits.  `v` and `v ^^^ Λ` are
twins: the detectors are the same, the observables are not.  `Loses E Λ A` says that the law `E` of `v` has pairs of twins
with the weight `A`, so every decoder loses at least `A`.

For independent pieces of noise only one of them has to be looked at, whatever the others do (`Loses.piece`):

    A + (1 - 2 A) · B        if the first piece loses A and the others lose B

So nothing is asked of the rest of the circuit, and `M` pieces that lose `A` each lose `(1 - (1 - 2 A) ^ M) / 2` together.
-/
namespace LerProof

/-- **What every decoder loses.**  The law `E` is a sum over pairs of twins `u` and `u ^^^ Λ`, both with the same weight, and
over a rest.  `A` is the weight of the pairs. -/
def Loses (E : (Nat → Rat) → Rat) (Λ : Nat) (A : Rat) : Prop :=
  ∃ T V : List (Rat × Nat), (∀ a ∈ T, 0 ≤ a.1) ∧ (∀ a ∈ V, 0 ≤ a.1) ∧ rsum T (·.1) = A ∧
    ∀ f, E f = rsum T (fun a => a.1 * (f a.2 + f (a.2 ^^^ Λ))) + rsum V fun a => a.1 * f a.2

namespace Loses

/-- All sums of an entry of `l` and one of `m`. -/
def plus (l m : List (Rat × Nat)) : List (Rat × Nat) := l.flatMap fun a => m.map fun b => (a.1 * b.1, a.2 ^^^ b.2)

theorem plus_nonneg {l m : List (Rat × Nat)} (hl : ∀ a ∈ l, 0 ≤ a.1) (hm : ∀ a ∈ m, 0 ≤ a.1) : ∀ a ∈ plus l m, 0 ≤ a.1 := by
  intro a ha
  obtain ⟨b, hb, ha⟩ := List.mem_flatMap.1 ha
  obtain ⟨c, hc, rfl⟩ := List.mem_map.1 ha
  exact Rat.mul_nonneg (hl b hb) (hm c hc)

theorem rsum_plus (l m : List (Rat × Nat)) (f : Nat → Rat) :
    rsum (plus l m) (fun a => a.1 * f a.2) = rsum l fun a => a.1 * rsum m fun b => b.1 * f (a.2 ^^^ b.2) := by
  rw [plus, rsum_flatMap]
  refine rsum_congr fun a _ => ?_
  rw [rsum_map, ← rsum_mul]
  exact rsum_congr fun b _ => Rat.mul_assoc _ _ _

/-- **Independent pieces.**  The first one loses `A`, whatever the others do, and in the rest `1 - 2 A` of the cases the others
lose `B`. -/
theorem piece {E F : (Nat → Rat) → Rat} {Λ : Nat} {A B : Rat} (hE : Loses E Λ A) (hF : Loses F Λ B) (one : E (fun _ => 1) = 1) (one' : F (fun _ => 1) = 1) :
    Loses (fun f => E fun u => F fun v => f (u ^^^ v)) Λ (A + (1 - 2 * A) * B) := by
  obtain ⟨T, V, T₀, V₀, weight, is⟩ := hE
  obtain ⟨S, W, S₀, W₀, weight', is'⟩ := hF
  have mass : rsum V (·.1) = 1 - 2 * A := by
    have := is fun _ => 1
    rw [one, show (fun a : Rat × Nat => a.1 * ((1 : Rat) + 1)) = fun a => 2 * a.1 from funext fun a => by grind, rsum_mul, weight] at this
    simp only [Rat.mul_one] at this; grind
  have mass' : rsum S (·.1) + rsum S (·.1) + rsum W (·.1) = 1 := by
    have := is' fun _ => 1
    rw [one', show (fun a : Rat × Nat => a.1 * ((1 : Rat) + 1)) = fun a => a.1 + a.1 from funext fun a => by grind, rsum_add] at this
    simp only [Rat.mul_one] at this; exact this.symm
  let all := S ++ (S.map fun a => (a.1, a.2 ^^^ Λ)) ++ W
  have all₀ : ∀ a ∈ all, 0 ≤ a.1 := fun a ha => by
    rcases List.mem_append.1 ha with ha | ha
    · rcases List.mem_append.1 ha with ha | ha
      · exact S₀ a ha
      · obtain ⟨b, hb, rfl⟩ := List.mem_map.1 ha; exact S₀ b hb
    · exact W₀ a ha
  have sum (f : Nat → Rat) : F f = rsum all fun a => a.1 * f a.2 := by
    rw [is', rsum_append, rsum_append, rsum_map, ← rsum_add]
    congr 1; exact rsum_congr fun a _ => Rat.mul_add _ _ _
  have first (l m : List (Rat × Nat)) : rsum (plus l m) (·.1) = rsum l (·.1) * rsum m (·.1) := by
    have := rsum_plus l m fun _ => 1
    simp only [Rat.mul_one] at this
    rw [this, Rat.mul_comm, ← rsum_mul]
    exact rsum_congr fun a _ => Rat.mul_comm _ _
  refine ⟨plus T all ++ plus V S, plus V W, ?_, plus_nonneg V₀ W₀, ?_, fun f => ?_⟩
  · exact fun a ha => (List.mem_append.1 ha).elim (plus_nonneg T₀ all₀ a) (plus_nonneg V₀ S₀ a)
  · rw [rsum_append, first, first, weight, mass, weight', rsum_append, rsum_append, rsum_map, mass', Rat.mul_one]
  · refine (is _).trans ?_
    simp only [sum]
    have twins (l m : List (Rat × Nat)) : rsum (plus l m) (fun a => a.1 * (f a.2 + f (a.2 ^^^ Λ))) =
        rsum l fun a => a.1 * rsum m fun b => b.1 * (f (a.2 ^^^ b.2) + f (a.2 ^^^ b.2 ^^^ Λ)) :=
      rsum_plus l m fun v => f v + f (v ^^^ Λ)
    rw [rsum_append, twins, twins, rsum_plus, Rat.add_assoc, ← rsum_add]
    congr 1
    · refine rsum_congr fun a _ => ?_
      rw [← rsum_add]; congr 1
      refine rsum_congr fun b _ => ?_
      rw [Rat.mul_add, Nat.xor_assoc, Nat.xor_comm Λ, ← Nat.xor_assoc]
    · refine rsum_congr fun a _ => ?_
      rw [← Rat.mul_add]; congr 1
      rw [rsum_append, rsum_append, rsum_map, ← rsum_add]
      congr 1
      refine rsum_congr fun b _ => ?_
      rw [Rat.mul_add, Nat.xor_assoc]

/-- A law without pairs. -/
theorem zero {μ : List (Rat × Nat)} (nonneg : ∀ a ∈ μ, 0 ≤ a.1) (Λ : Nat) : Loses (fun f => rsum μ fun a => a.1 * f a.2) Λ 0 :=
  ⟨[], μ, nofun, nonneg, rfl, fun f => by rw [rsum_nil, Rat.zero_add]⟩

theorem congr {E F : (Nat → Rat) → Rat} {Λ : Nat} {A B : Rat} (h : Loses E Λ A) (same : ∀ f, F f = E f) (e : B = A) : Loses F Λ B :=
  have ⟨T, V, T₀, V₀, weight, is⟩ := h
  ⟨T, V, T₀, V₀, weight.trans e.symm, fun f => (same f).trans (is f)⟩

end Loses

/-! ## Independent flips -/

/-- Each entry `(q, c)` of the list flips the bits `c` with probability `q`, independently of the others. -/
def flipping : List (Rat × Nat) → (Nat → Rat) → Rat
  | [], f => f 0
  | (q, c) :: l, f => q * flipping l (fun v => f (c ^^^ v)) + (1 - q) * flipping l f

theorem flipping_one (l : List (Rat × Nat)) : flipping l (fun _ => 1) = 1 := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [flipping, ih]; grind

theorem flipping_append (l m : List (Rat × Nat)) (f : Nat → Rat) : flipping (l ++ m) f = flipping l fun u => flipping m fun v => f (u ^^^ v) := by
  induction l generalizing f with
  | nil => simp only [List.nil_append, flipping, Nat.zero_xor]
  | cons a l ih => simp only [List.cons_append, flipping, ih, Nat.xor_assoc]

/-- The words with `n` letters. -/
def allWords : Nat → List (List Bool)
  | 0 => [[]]
  | n + 1 => (allWords n).map (true :: ·) ++ (allWords n).map (false :: ·)

/-- What the flips of the letters `true` do. -/
def spelled : List Nat → List Bool → Nat
  | c :: cs, true :: w => c ^^^ spelled cs w
  | _ :: cs, false :: w => spelled cs w
  | _, _ => 0

/-- The probability of a word. -/
private def wordOdds (q : Rat) (w : List Bool) : Rat := q ^ w.count true * (1 - q) ^ w.count false

private theorem flipping_words (q : Rat) (cs : List Nat) (f : Nat → Rat) :
    flipping (cs.map (q, ·)) f = rsum (allWords cs.length) fun w => wordOdds q w * f (spelled cs w) := by
  induction cs generalizing f with
  | nil => simp only [List.map_nil, flipping, List.length_nil, allWords, rsum_cons, rsum_nil, spelled, wordOdds, List.count_nil, Rat.pow_zero]; grind
  | cons c cs ih =>
    rw [List.map_cons, flipping, ih, ih, List.length_cons, allWords, rsum_append, rsum_map, rsum_map, ← rsum_mul, ← rsum_mul]
    congr 1 <;> refine rsum_congr fun w _ => ?_
    · simp only [wordOdds, spelled, List.count_cons_self, List.count_cons, Rat.pow_succ]
      simp only [show (true == false) = false from rfl, Bool.false_eq_true, if_false, Nat.add_zero]; grind
    · simp only [wordOdds, spelled, List.count_cons_self, List.count_cons, Rat.pow_succ]
      simp only [show (false == true) = false from rfl, Bool.false_eq_true, if_false, Nat.add_zero]; grind

private theorem words_true (n k : Nat) (φ : List Bool → Rat) :
    rsum (words n k) φ = rsum (allWords n) fun w => if w.count true = k then φ w else 0 := by
  induction n generalizing k φ with
  | zero => cases k <;> simp [words, allWords, Rat.zero_add]
  | succ n ih =>
    rw [allWords, rsum_append, rsum_map, rsum_map]
    simp only [List.count_cons_self, List.count_cons, show (false == true) = false from rfl, Bool.false_eq_true, if_false, Nat.add_zero]
    cases k with
    | zero =>
      simp only [words, rsum_map, ih, Nat.add_eq_zero_iff, Nat.one_ne_zero, and_false, if_false, rsum_zero, Rat.zero_add]
    | succ k => simp only [words, rsum_append, rsum_map, ih, Nat.add_right_cancel_iff]

private theorem words_false (n k : Nat) (φ : List Bool → Rat) :
    rsum (words n k) (fun w => φ (w.map (!·))) = rsum (allWords n) fun w => if w.count false = k then φ w else 0 := by
  induction n generalizing k φ with
  | zero => cases k <;> simp [words, allWords, Rat.zero_add]
  | succ n ih =>
    rw [allWords, rsum_append, rsum_map, rsum_map]
    simp only [List.count_cons_self, List.count_cons, show (true == false) = false from rfl, Bool.false_eq_true, if_false, Nat.add_zero]
    cases k with
    | zero =>
      simp only [words, rsum_map, List.map_cons, Bool.not_false, Nat.add_eq_zero_iff, Nat.one_ne_zero, and_false, if_false, rsum_zero, Rat.add_zero]
      exact ih 0 fun w => φ (true :: w)
    | succ k =>
      simp only [words, rsum_append, rsum_map, List.map_cons, Bool.not_false, Bool.not_true, Nat.add_right_cancel_iff]
      rw [ih k fun w => φ (false :: w), ih (k + 1) fun w => φ (true :: w), Rat.add_comm]

private theorem mem_allWords {n : Nat} {w : List Bool} (h : w ∈ allWords n) : w.count true + w.count false = n := by
  induction n generalizing w with
  | zero => rw [List.mem_singleton.1 h]; rfl
  | succ n ih => rcases List.mem_append.1 h with h | h <;> obtain ⟨v, hv, rfl⟩ := List.mem_map.1 h <;> have := ih hv <;> simp <;> omega

/-- The flips of a word and of its complement are all flips. -/
private theorem spelled_not {cs : List Nat} {w : List Bool} (h : w.length = cs.length) :
    spelled cs (w.map (!·)) = spelled cs w ^^^ cs.foldr (· ^^^ ·) 0 := by
  induction cs generalizing w with
  | nil => cases w <;> simp [spelled]
  | cons c cs ih =>
    cases w with
    | nil => simp at h
    | cons b w =>
      have ih := ih (w := w) (by simpa using h)
      cases b
      · simp only [List.map_cons, Bool.not_false, spelled, ih, List.foldr_cons]
        rw [← Nat.xor_assoc, Nat.xor_comm c, Nat.xor_assoc]
      · simp only [List.map_cons, Bool.not_true, spelled, ih, List.foldr_cons]
        rw [Nat.xor_comm c, Nat.xor_assoc, ← Nat.xor_assoc c, Nat.xor_self, Nat.zero_xor]

/-- **One chain.**  Its `2 k - 1` edges flip `Λ` together.  Then `k` given edges, or the other `k - 1`, look the same to the
decoder.  There are `choose (2 k - 1) k` such pairs. -/
theorem Loses.chain {q : Rat} (q₀ : 0 ≤ q) (half : 2 * q ≤ 1) {k : Nat} {cs : List Nat} (length : cs.length + 1 = 2 * k) {Λ : Nat}
    (all : cs.foldr (· ^^^ ·) 0 = Λ) : Loses (flipping (cs.map (q, ·))) Λ (choose cs.length k * (q ^ k * (1 - q) ^ (k - 1))) := by
  obtain ⟨j, rfl⟩ : ∃ j, k = j + 1 := ⟨k - 1, by omega⟩
  have q₁ : 0 ≤ 1 - q := by grind
  let c : Rat := q ^ (j + 1) * (1 - q) ^ j
  have c₀ : 0 ≤ c := Rat.mul_nonneg (Rat.pow_nonneg q₀) (Rat.pow_nonneg q₁)
  let rest : List Bool → Rat := fun w => wordOdds q w - (if w.count true = j + 1 then c else 0) - if w.count false = j + 1 then c else 0
  have rest₀ : ∀ w ∈ allWords cs.length, 0 ≤ rest w := fun w hw => by
    have two := mem_allWords hw
    show 0 ≤ wordOdds q w - (if w.count true = j + 1 then c else 0) - if w.count false = j + 1 then c else 0
    by_cases h : w.count true = j + 1
    · rw [if_pos h, if_neg (by omega), wordOdds, h, show w.count false = j by omega]; grind
    · rw [if_neg h]
      by_cases h' : w.count false = j + 1
      · rw [if_pos h', wordOdds, h', show w.count true = j by omega]
        have := Rat.mul_le_mul_of_nonneg_left (show q ≤ 1 - q by grind) (Rat.mul_nonneg (Rat.pow_nonneg (n := j) q₀) (Rat.pow_nonneg (n := j) q₁))
        simp only [c, Rat.pow_succ]; grind
      · rw [if_neg h']
        have := Rat.mul_nonneg (Rat.pow_nonneg (n := w.count true) q₀) (Rat.pow_nonneg (n := w.count false) q₁)
        simp only [wordOdds]; grind
  refine ⟨(words cs.length (j + 1)).map fun w => (c, spelled cs w), (allWords cs.length).map fun w => (rest w, spelled cs w), fun a ha => ?_,
    fun a ha => ?_, ?_, fun f => ?_⟩
  · obtain ⟨w, _, rfl⟩ := List.mem_map.1 ha; exact c₀
  · obtain ⟨w, hw, rfl⟩ := List.mem_map.1 ha; exact rest₀ w hw
  · rw [rsum_map, Net.rsum_const, words_length]; simp only [Nat.add_sub_cancel]
  · rw [rsum_map, rsum_map, flipping_words]
    have pairs : rsum (words cs.length (j + 1)) (fun w => c * (f (spelled cs w) + f (spelled cs w ^^^ Λ))) =
        rsum (words cs.length (j + 1)) (fun w => c * f (spelled cs w)) + rsum (words cs.length (j + 1)) fun w => c * f (spelled cs (w.map (!·))) := by
      rw [← rsum_add]
      refine rsum_congr fun w hw => ?_
      rw [spelled_not (mem_words hw).1, all, Rat.mul_add]
    rw [pairs, words_true, words_false _ _ fun w => c * f (spelled cs w), ← rsum_add, ← rsum_add]
    refine rsum_congr fun w _ => ?_
    show _ = _ + (wordOdds q w - (if w.count true = j + 1 then c else 0) - if w.count false = j + 1 then c else 0) * _
    split <;> split <;> grind

/-- **`M` chains without a common edge**: every decoder loses `(1 - (1 - 2 A) ^ M) / 2`, where `A` is what one of them loses. -/
theorem Loses.chains {q : Rat} (q₀ : 0 ≤ q) (half : 2 * q ≤ 1) {d k : Nat} (hd : d + 1 = 2 * k) {Λ : Nat} {css : List (List Nat)}
    (all : ∀ cs ∈ css, cs.length = d ∧ cs.foldr (· ^^^ ·) 0 = Λ) :
    Loses (flipping (css.flatten.map (q, ·))) Λ ((1 - (1 - 2 * (choose d k * (q ^ k * (1 - q) ^ (k - 1)))) ^ css.length) / 2) := by
  induction css with
  | nil =>
    refine (Loses.zero (μ := [(1, 0)]) (fun a ha => by rw [List.mem_singleton.1 ha]; exact (by decide : (0 : Rat) ≤ 1)) Λ).congr
      (fun f => by simp only [List.flatten_nil, List.map_nil, flipping, rsum_cons, rsum_nil]; grind) (by rw [List.length_nil, Rat.pow_zero]; grind)
  | cons cs css ih =>
    obtain ⟨⟨rfl, here⟩, all⟩ := List.forall_mem_cons.1 all
    refine ((Loses.chain q₀ half hd here).piece (ih all) (flipping_one _) (flipping_one _)).congr (fun f => ?_) ?_
    · rw [List.flatten_cons, List.map_append, flipping_append]
    · rw [List.length_cons, Rat.pow_succ]; grind

end LerProof
