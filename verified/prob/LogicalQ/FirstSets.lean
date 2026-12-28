import LogicalQ.AllSets
import DecoderProof.First
/-!
# The answer of a decoder that finds the first smallest set, for a small code

Such a decoder promises which one of several smallest sets its answer is.  So for each syndrome the answer is known, and with it whether an event happens.  For a code with
few places the kernel looks at all sets of errors.

* `beforeIn`: `C ≼ T` for two sets that are the bits of numbers.
* `firstsFit`: for each syndrome, the first smallest set stands in the text.
* `Answer.first`: what the decoder answers.
* `prob_count`: how likely an event about the errors is, if the kernel has counted its sets.
* `Derives.decided`: the exact rate, if the errors decide whether the event happens.
-/
namespace LogicalQ.Noise
open DecoderProof (Graph flips)

/-! ## The order of two sets, computed -/

/-- The first detector that is lit in `s`. -/
def litIn (D s : ℕ) : Option ℕ := (List.range D).find? s.testBit
/-- The edge of `C` at the detector `d` with the smallest number. -/
def takenIn (G : Graph) (C d : ℕ) : Option ℕ := (List.range G.length).find? fun i => C.testBit i && (G.ends i).contains d
/-- `C ≼ T` for sets with at most so many edges, which are the bits of numbers. -/
def beforeIn (G : Graph) (D : ℕ) : ℕ → ℕ → ℕ → ℕ → Bool
  | 0, _, C, T => C == T
  | k + 1, s, C, T => C == T || match litIn D s with
    | none => false
    | some d => match takenIn G C d, takenIn G T d with
      | some a, some b => Nat.blt a b || (a == b && beforeIn G D k (s ^^^ flips (G.ends a)) (C ^^^ 2 ^ a) (T ^^^ 2 ^ a))
      | _, _ => false

section
variable {G : Graph} {D s C T d a b k : ℕ} {x y x' y' : ℕ → Bool}

theorem takes_of (lit : litIn D s = some d) (taken : takenIn G C d = some a) : G.Takes s C.testBit d a := by
  obtain ⟨l, -, before⟩ := List.find?_range_eq_some.1 lit
  obtain ⟨t, -, least⟩ := List.find?_range_eq_some.1 taken
  refine ⟨l, fun i hi => by simpa using before i hi, by simpa using t, fun i c m => ?_⟩
  by_contra lt
  have := least i (by omega)
  simp [c, m] at this

theorem without (h : C.testBit a = true) : (C ^^^ 2 ^ a).testBit = DecoderProof.put C.testBit a false := by
  funext i
  rw [Nat.testBit_xor, Nat.testBit_two_pow, DecoderProof.put]
  by_cases e : i = a
  · subst e; simp [h]
  · simp [e, Ne.symm e]

theorem beforeIn_right : ∀ {k s C T}, beforeIn G D k s C T = true → G.Before s C.testBit T.testBit
  | 0, s, C, T, h => by rw [beforeIn, beq_iff_eq] at h; exact h ▸ .same fun _ _ => rfl
  | k + 1, s, C, T, h => by
    rw [beforeIn, Bool.or_eq_true, beq_iff_eq] at h
    rcases h with h | h
    · exact h ▸ .same fun _ _ => rfl
    cases lit : litIn D s with
    | none => simp [lit] at h
    | some d =>
      cases one : takenIn G C d with
      | none => simp [lit, one] at h
      | some a =>
        cases two : takenIn G T d with
        | none => simp [lit, one, two] at h
        | some b =>
          simp only [lit, one, two, Bool.or_eq_true, Nat.blt_eq, Bool.and_eq_true, beq_iff_eq] at h
          have c := takes_of lit one
          have t := takes_of lit two
          rcases h with h | ⟨rfl, h⟩
          · exact .less c t h
          · refine .next c t ?_
            rw [← without c.there.1, ← without t.there.1]
            exact beforeIn_right h

theorem ends_lt (h : d ∈ G.ends a) : a < G.length := by
  by_contra no
  rw [Graph.ends, List.getElem?_eq_none (by omega)] at h
  exact absurd h (by simp)

theorem takes_congr (h : G.Takes s x d a) (e : ∀ i < G.length, x i = x' i) : G.Takes s x' d a :=
  ⟨h.lit, h.first, ⟨by rw [← e a (ends_lt h.there.2)]; exact h.there.1, h.there.2⟩, fun i c m => h.least i (by rw [e i (ends_lt m)]; exact c) m⟩

/-- Only the edges of the graph matter. -/
theorem before_congr (h : G.Before s x y) : ∀ {x' y' : ℕ → Bool}, (∀ i < G.length, x i = x' i) → (∀ i < G.length, y i = y' i) → G.Before s x' y' := by
  have less : ∀ {x x' : ℕ → Bool} {a : ℕ}, (∀ i < G.length, x i = x' i) → ∀ i < G.length, DecoderProof.put x a false i = DecoderProof.put x' a false i := fun e i hi => by
    unfold DecoderProof.put; split
    · rfl
    · exact e i hi
  induction h with
  | same is => exact fun e e' => .same fun i hi => by rw [← e i hi, ← e' i hi, is i hi]
  | less c t lt => exact fun e e' => .less (takes_congr c e) (takes_congr t e') lt
  | next c t _ ih => exact fun e e' => .next (takes_congr c e) (takes_congr t e') (ih (less e) (less e'))
end

/-! ## The first smallest set for each syndrome -/

/-- For a syndrome: the first smallest set as the bits of a number, and what it flips that the event compares. -/
abbrev Firsts := List (ℕ × ℕ × ℕ)

/-- What the decoder answers. -/
def Firsts.answer (l : Firsts) (s : ℕ) : Option ℕ := (l.lookup s).map (·.2)

/-- `C` is before the set `y`: it is smaller, or it has as many edges and comes first. -/
def isFirst (G : Graph) (D s C y : ℕ) : Bool :=
  Nat.blt (manyBits G.length C) (manyBits G.length y) || (manyBits G.length C == manyBits G.length y && beforeIn G D G.length s C y)

/-- Each set of edges is compared with the one in the text for its syndrome, which has at most `K` edges. -/
def firstsFit (G : Graph) (D K : ℕ) (l : Firsts) : Bool :=
  (l.all fun r => flipBits (outputs G D) r.2.1 == r.1 + 2 ^ D * r.2.2 && Nat.blt r.1 (2 ^ D) && Nat.ble (manyBits G.length r.2.1) K) &&
    (List.range (2 ^ G.length)).all fun y => match l.lookup (flipBits (outputs G D) y % 2 ^ D) with
      | none => false
      | some r => isFirst G D (flipBits (outputs G D) y % 2 ^ D) r.1 y

section
variable {G : Graph} {D K : ℕ} {l : Firsts} {X : Type} {C : DecoderProof.IR.Decoder X} {words : X} {s c : ℕ}

/-- **The answer of a decoder that finds the first smallest set**, for errors with the syndrome `s` -/
theorem Answer.first (dets : ∀ e ∈ G, e.dets < 2 ^ D) (fit : firstsFit G D K l = true) (promise : C.First G D) (answers : C.Answered G fun x => G.count x ≤ K)
    {T : Happened} (is : l.answer (T.syndrome D) = some c) : Answer D C words T (· = c) := by
  rw [firstsFit, Bool.and_eq_true] at fit
  obtain ⟨rows, all⟩ := fit
  generalize same : T.syndrome D = s at is
  obtain ⟨⟨z, c'⟩, found, rfl⟩ := Option.map_eq_some_iff.1 is
  have row := List.all_eq_true.1 rows _ (mem_of_lookup found)
  simp only [Bool.and_eq_true, beq_iff_eq, Nat.blt_eq, Nat.ble_eq] at row
  obtain ⟨⟨flip, low⟩, few⟩ := row
  have ⟨e1, e2⟩ := outputs_flip (x := z.testBit) dets
  rw [← flipBits_eq, flip, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt low] at e1
  rw [← flipBits_eq, flip, Nat.add_mul_div_left _ _ (Nat.two_pow_pos D), Nat.div_eq_of_lt low, Nat.zero_add] at e2
  have first : ∀ x, G.syndrome x = G.syndrome z.testBit →
      G.count z.testBit < G.count x ∨ G.count z.testBit = G.count x ∧ G.Before (G.syndrome z.testBit) z.testBit x := by
    intro x hx
    set y := Nat.ofBits fun i : Fin G.length => x i with hy
    have bits : ∀ j < G.length, y.testBit j = x j := fun j hj => by rw [hy, Nat.testBit_ofBits_lt _ _ hj]
    have len : (outputs G D).length = G.length := List.length_map _
    have many : manyBits G.length y = G.count x := by rw [manyBits_eq, count_size]; exact size_congr bits
    have syndrome : flipBits (outputs G D) y % 2 ^ D = s := by
      rw [flipBits_eq, flipsAt_congr fun j hj => bits j (by rwa [← len]), (outputs_flip (x := x) dets).1, hx, ← e1]
    have here := List.all_eq_true.1 all y (List.mem_range.2 (Nat.ofBits_lt_two_pow _))
    rw [syndrome, found] at here
    simp only [isFirst, Bool.or_eq_true, Nat.blt_eq, Bool.and_eq_true, beq_iff_eq, many] at here
    rw [show G.count z.testBit = manyBits G.length z by rw [manyBits_eq, count_size], ← e1]
    exact here.imp id fun ⟨a, b⟩ => ⟨a, before_congr (beforeIn_right b) (fun _ _ => rfl) bits⟩
  obtain ⟨o, a⟩ := answers z.testBit (by show G.count _ ≤ K; rw [count_size, ← manyBits_eq]; exact few) words
  have small : G.syndrome z.testBit < 2 ^ D := e1 ▸ low
  have o' := promise.answer small first a
  obtain ⟨e, ends, value⟩ := a
  refine DecoderProof.IR.ends_iff.1 fun s' h => ⟨e, by rw [h, same, e1]; exact ends, ?_⟩
  show e.var 15 = c'
  rw [value, o', ← e2]
end

/-! ## How likely an event about the errors is -/

theorem sum_ite_count (c : ℝ) (p : ℕ → Bool) : ∀ l : List ℕ, (l.map fun x => if p x = true then c else 0).sum = (l.countP p : ℝ) * c
  | [] => by simp
  | x :: l => by
    rw [List.map_cons, List.sum_cons, sum_ite_count c p l, List.countP_cons]
    split_ifs <;> push_cast <;> ring

/-- The kernel has counted the sets for which `A` holds, for each number of errors. -/
theorem prob_count {V : List ℕ} {u : ℝ} {A : Happened → Prop} {g : ℕ → Bool} (is : ∀ x < 2 ^ V.length, g x = true ↔ A (fromBits V x)) :
    ℙ (same u (single V)) A = poly V.length u (fun k => (List.range (2 ^ V.length)).countP fun x => manyBits V.length x == k && g x) V.length := by
  classical
  have all : possible (same u (single V)) = (Finset.range (2 ^ V.length)).image (fromBits V) := by
    ext T
    rw [mem_possible, Finset.mem_image]
    constructor
    · intro h
      obtain ⟨x, hx, e, -⟩ := h.number
      exact ⟨x, Finset.mem_range.2 hx, e.symm⟩
    · rintro ⟨x, -, rfl⟩; exact fromBits_possible
  rw [prob_finset, all, Finset.sum_image fun x hx y hy e => fromBits_inj (Finset.mem_range.1 hx) (Finset.mem_range.1 hy) e]
  have each : ∀ x ∈ Finset.range (2 ^ V.length), (if A (fromBits V x) then ℙ (same u (single V)) (· = fromBits V x) else 0) =
      ∑ k ∈ Finset.range (V.length + 1), if (manyBits V.length x == k && g x) = true then u ^ k * (1 - u) ^ (V.length - k) else 0 := by
    intro x hx
    have le : manyBits V.length x ∈ Finset.range (V.length + 1) := Finset.mem_range.2 (Nat.lt_succ_of_le manyBits_le)
    rw [fromBits_prob, Finset.sum_eq_single_of_mem _ le fun k _ ne => by simp [ne.symm]]
    simp only [beq_self_eq_true, Bool.true_and, is x (Finset.mem_range.1 hx)]
  rw [Finset.sum_congr rfl each, Finset.sum_comm]
  exact congrArg List.sum (List.map_congr_left fun k _ => sum_ite_count _ _ _)

section
variable {W : Sources} {D : ℕ} {X : Type} {C : DecoderProof.IR.Decoder X} {words : X} {B : Run → Prop} {A : Happened → Prop} {q : ℝ}

/-- **H-promise** in both directions, for an event that the errors decide: with `A` it happens, and without `A` it does not. -/
theorem Derives.decided (triple : ∀ T, Possible W T → Answer D C words T fun c => B ⟨T, some c⟩ ↔ A T) (h : ℙ W A = q) : Derives W D C words B .eq q := by
  rw [← h]
  refine .both ?_ ?_
  · exact .promise (A := fun T => ¬ A T) (fun T hT no => (triple T hT).weaken fun _ e b => no (e.1 b)) (.upper (by simp) (fun _ h => not_not.1 h) (.sum A) le_rfl)
  · exact .differ (A := A) (fun T hT a => (triple T hT).weaken fun _ e => e.2 a) (.lower (by simp) (fun _ => id) (.sum A) le_rfl)
end
end LogicalQ.Noise
