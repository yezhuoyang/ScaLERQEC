import DecoderProof.Cuts
/-!
# Hills

A proof for the weight of a correction in a matching graph.  A *hill* gives each detector a height, and it has a top.
The detectors of the syndrome have the height zero or the full height, and the full height belongs to an odd number of them.
Then each level of the hill separates an odd number of these detectors from the boundary, so every explanation of the
syndrome crosses the level.  If hills rise along no edge by more than its weight, all together, then every explanation weighs
at least the sum of their tops (`Hill.le_weight`).

This is the packing of cuts of `DecoderProof.Cuts` in a short form: one hill stands for as many cuts as it has levels.
-/
namespace DecoderProof

/-! ## Parities and totals -/

theorem par_xor (n : Nat) (f g : Nat → Bool) : par n (fun i => f i ^^ g i) = (par n f ^^ par n g) := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [par, ih, Bool.xor_assoc, Bool.xor_left_comm]

theorem par_none {n : Nat} {f : Nat → Bool} (h : ∀ i < n, f i = false) : par n f = false := by
  induction n with
  | zero => rfl
  | succ n ih => rw [par, h n (by omega), ih fun i hi => h i (by omega)]; rfl

/-- Only one position counts. -/
theorem par_one {n a : Nat} (ha : a < n) {f : Nat → Bool} (h : ∀ i < n, i ≠ a → f i = false) : par n f = f a := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [par]
    by_cases e : a = n
    · subst e; rw [par_none fun i hi => h i (by omega) (by omega), Bool.xor_false]
    · rw [h n (by omega) (Ne.symm e), ih (by omega) fun i hi => h i (by omega), Bool.false_xor]

/-- A change at one position. -/
theorem par_put {n a : Nat} (ha : a < n) {f g : Nat → Bool} (h : ∀ i < n, i ≠ a → g i = f i) :
    par n g = (par n f ^^ (f a ^^ g a)) := by
  have one : par n (fun i => f i ^^ g i) = (f a ^^ g a) := par_one ha fun i hi ne => by rw [h i hi ne, Bool.xor_self]
  rw [par_xor] at one
  rw [← one, ← Bool.xor_assoc, Bool.xor_self, Bool.false_xor]

theorem tot_le_tot {n : Nat} {f g : Nat → Nat} (h : ∀ i < n, f i ≤ g i) : tot n f ≤ tot n g := by
  induction n with
  | zero => exact Nat.le_refl 0
  | succ n ih => exact Nat.add_le_add (h n (by omega)) (ih fun i hi => h i (by omega))

theorem tot_add (n : Nat) (f g : Nat → Nat) : tot n (fun i => f i + g i) = tot n f + tot n g := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [tot, ih]; omega

theorem tot_all {n : Nat} {f : Nat → Nat} (h : ∀ i < n, f i = 1) : tot n f = n := by
  induction n with
  | zero => rfl
  | succ n ih => rw [tot, h n (by omega), ih fun i hi => h i (by omega)]; omega

/-- The levels between two heights. -/
private theorem tot_between (T a b : Nat) (ha : a ≤ T) (hb : b ≤ T) :
    tot T (fun t => (decide (t < a) ^^ decide (t < b)).toNat) = (a - b) + (b - a) := by
  induction T generalizing a b with
  | zero => simp only [tot]; omega
  | succ T ih =>
    have low : tot T (fun t => (decide (t < a) ^^ decide (t < b)).toNat)
        = tot T (fun t => (decide (t < min a T) ^^ decide (t < min b T)).toNat) :=
      tot_congr fun t ht => by
        rw [show decide (t < min a T) = decide (t < a) from decide_eq_decide.2 (by omega),
          show decide (t < min b T) = decide (t < b) from decide_eq_decide.2 (by omega)]
    rw [tot, low, ih _ _ (by omega) (by omega)]
    by_cases h₁ : T < a <;> by_cases h₂ : T < b <;> simp [h₁, h₂] <;> omega

/-! ## Hills -/

/-- A top, and a height for each detector. -/
structure Hill where
  top : Nat
  height : Nat → Nat

namespace Hill

/-- How far the hill rises between two places. -/
def rise (H : Hill) (a b : Nat) : Nat := (H.height a - H.height b) + (H.height b - H.height a)

/-- The hill fits the syndrome `s` on `n` detectors. -/
structure Fits (H : Hill) (n s : Nat) : Prop where
  below : ∀ a < n, H.height a ≤ H.top
  full : ∀ a < n, s.testBit a = true → H.height a = 0 ∨ H.height a = H.top
  odd : par n (fun a => s.testBit a && decide (0 < H.height a)) = true

/-- The number of levels that separate an odd number of the detectors in `s`. -/
def charge (H : Hill) (n s : Nat) : Nat :=
  tot H.top fun t => (par n fun a => s.testBit a && decide (t < H.height a)).toNat

private theorem charge_zero (H : Hill) (n : Nat) : H.charge n 0 = 0 := by
  have : H.charge n 0 = tot H.top fun _ => 0 := tot_congr fun t _ => by
    rw [par_none fun a _ => by rw [Nat.zero_testBit, Bool.false_and]]; rfl
  rw [this]
  generalize H.top = T
  induction T with
  | zero => rfl
  | succ T ih => rw [tot, ih]

private theorem charge_xor (H : Hill) (n s t : Nat) : H.charge n (s ^^^ t) ≤ H.charge n s + H.charge n t := by
  rw [charge, charge, charge, ← tot_add]
  refine tot_le_tot fun l _ => ?_
  have : par n (fun a => (s ^^^ t).testBit a && decide (l < H.height a))
      = (par n (fun a => s.testBit a && decide (l < H.height a)) ^^ par n fun a => t.testBit a && decide (l < H.height a)) := by
    rw [← par_xor]
    exact par_congr fun a _ => by rw [Nat.testBit_xor]; cases s.testBit a <;> cases t.testBit a <;> simp
  rw [this]
  cases par n _ <;> cases par n _ <;> decide

private theorem charge_one {H : Hill} {n s a : Nat} (h : H.Fits n s) (ha : a < n) : H.charge n (2 ^ a) = H.height a := by
  have : H.charge n (2 ^ a) = tot H.top fun t => (decide (t < H.height a) ^^ decide (t < 0)).toNat := tot_congr fun t _ => by
    rw [par_one ha fun i _ ne => by rw [Nat.testBit_two_pow_of_ne (Ne.symm ne), Bool.false_and]]
    simp [Nat.testBit_two_pow_self]
  rw [this, tot_between _ _ _ (h.below a ha) (Nat.zero_le _)]; omega

private theorem charge_two {H : Hill} {n s a b : Nat} (h : H.Fits n s) (ha : a < n) (hb : b < n) :
    H.charge n (2 ^ a ^^^ 2 ^ b) = H.rise a b := by
  have one {i : Nat} (hi : i < n) (t : Nat) :
      par n (fun c => (2 ^ i).testBit c && decide (t < H.height c)) = decide (t < H.height i) := by
    rw [par_one hi fun c _ ne => by rw [Nat.testBit_two_pow_of_ne (Ne.symm ne), Bool.false_and], Nat.testBit_two_pow_self,
      Bool.true_and]
  have : H.charge n (2 ^ a ^^^ 2 ^ b) = tot H.top fun t => (decide (t < H.height a) ^^ decide (t < H.height b)).toNat :=
    tot_congr fun t _ => by
      rw [← one ha, ← one hb, ← par_xor]
      congr 1
      exact par_congr fun c _ => by rw [Nat.testBit_xor]; cases (2 ^ a).testBit c <;> cases (2 ^ b).testBit c <;> simp
  rw [this, tot_between _ _ _ (h.below a ha) (h.below b hb), rise]

private theorem charge_self {H : Hill} {n s : Nat} (h : H.Fits n s) : H.charge n s = H.top := by
  refine tot_all fun t ht => ?_
  suffices par n (fun a => s.testBit a && decide (t < H.height a)) = true by rw [this]; rfl
  rw [← h.odd]
  refine par_congr fun a ha => ?_
  cases e : s.testBit a with
  | false => rfl
  | true =>
    rw [Bool.true_and, Bool.true_and]
    rcases h.full a ha e with z | z <;> rw [z] <;> exact decide_eq_decide.2 (by omega)

/-- What all hills together charge. -/
private def total (Hs : List Hill) (n s : Nat) : Nat := (Hs.map (·.charge n s)).sum

/-- Weak duality for anything that adds up at most. -/
theorem subadditive_le {G : Graph} {c : Nat → Nat} {m : Nat} (zero : c 0 = 0) (add : ∀ s t, c (s ^^^ t) ≤ c s + c t)
    (h : ∀ g ∈ G, c g.dets ≤ m * g.w) (x : Choice) : c (G.syndrome x) ≤ m * G.weight x := by
  induction G generalizing x with
  | nil => exact Nat.le_of_eq zero
  | cons g G ih =>
    rw [Graph.syndrome, Graph.weight, Nat.mul_add]
    refine Nat.le_trans (add _ _) (Nat.add_le_add ?_ (ih (fun k hk => h k (List.mem_cons_of_mem _ hk)) _))
    cases x 0
    · exact Nat.le_of_eq zero
    · exact h g List.mem_cons_self

/-- How far hills rise along an edge.  The boundary has the height zero. -/
def climb (Hs : List Hill) (g : Edge) : Nat :=
  (Hs.map fun H => match g.D with
    | [a] => H.height a
    | [a, b] => H.rise a b
    | _ => 0).sum

/-- **Hills bound the weight from below.**  Weights are counted in units of `1 / m`, so that heights can be fractions. -/
theorem le_weight {G : Graph} {Hs : List Hill} {n m s : Nat} (fits : ∀ H ∈ Hs, H.Fits n s)
    (ends : ∀ g ∈ G, (∃ a < n, g.D = [a]) ∨ ∃ a < n, ∃ b < n, g.D = [a, b]) (h : ∀ g ∈ G, climb Hs g ≤ m * g.w)
    (x : Choice) (hx : G.syndrome x = s) : (Hs.map (·.top)).sum ≤ m * G.weight x := by
  have self : total Hs n s = (Hs.map (·.top)).sum :=
    congrArg List.sum (List.map_congr_left fun H hH => charge_self (fits H hH))
  rw [← self, ← hx]
  refine subadditive_le (c := total Hs n) ?_ ?_ (fun g hg => ?_) x
  · unfold total
    clear fits h self
    induction Hs with
    | nil => rfl
    | cons H Hs ih => rw [List.map_cons, List.sum_cons, charge_zero, ih]
  · intro s t
    unfold total
    clear fits h self hx
    induction Hs with
    | nil => exact Nat.le_refl 0
    | cons H Hs ih => simp only [List.map_cons, List.sum_cons]; have := charge_xor H n s t; omega
  · refine Nat.le_trans (Nat.le_of_eq (congrArg List.sum (List.map_congr_left fun H hH => ?_))) (h g hg)
    rcases ends g hg with ⟨a, ha, e⟩ | ⟨a, ha, b, hb, e⟩ <;> simp only [Edge.dets, e, flips, Nat.xor_zero]
    · exact charge_one (fits H hH) ha
    · exact charge_two (fits H hH) ha hb

end Hill
end DecoderProof
