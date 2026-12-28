import LogicalQ.SetNoise
import LogicalQ.FewestSum
import LogicalQ.StepsFast
import LogicalQ.Fewest
import DecoderProof.Fewer
/-!
# The promise of `Fewest`, and the event, for sets of places

The place `q` flips the bits of the number `f q`: first the `D` detectors, then the `K` logical operators.  `check` and `logic` are the same as matrices, as in `RoundPlaces.lean`.

* `run_iff` : the event of an assertion that compares the logical operators with the answer, for sets of places.
* `Answer.belongs` : the two promises of `Fewest`, for sets of places.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open Finset Layers Layers.Far
open DecoderProof (Graph)

/-- The changes of the `D` detectors, and of the `K` logical operators. -/
abbrev check (N D : ℕ) (f : ℕ → ℕ) : Bits N →+ Bits D := act (lights 0 D f)
abbrev logic (N D K : ℕ) (f : ℕ → ℕ) : Bits N →+ Bits K := act (lights D K f)

/-- A bit as a number. -/
def digit2 (n i : ℕ) : ZMod 2 := if n.testBit i then 1 else 0

theorem digit2_xor (a b i : ℕ) : digit2 (a ^^^ b) i = digit2 a i + digit2 b i := by
  rw [digit2, digit2, digit2, Nat.testBit_xor]; cases a.testBit i <;> cases b.testBit i <;> decide

theorem digit2_inj {a b n : ℕ} (ha : a < 2 ^ n) (hb : b < 2 ^ n) (h : ∀ i < n, digit2 a i = digit2 b i) : a = b := Nat.eq_of_testBit_eq fun i => by
  by_cases hi : i < n
  · have := h i hi
    rw [digit2, digit2] at this
    cases x : a.testBit i <;> cases y : b.testBit i <;> simp [x, y] at this ⊢
  · have big : ∀ {c}, c < 2 ^ n → c.testBit i = false := fun hc => Nat.testBit_lt_two_pow (hc.trans_le (Nat.pow_le_pow_right (by decide) (Nat.not_lt.1 hi)))
    rw [big ha, big hb]

/-- What the places `x` flip together, bit by bit. -/
theorem bit_flipsAt (i : ℕ) : ∀ {V : List ℕ} {x : ℕ → Bool}, digit2 (flipsAt V x) i = ∑ q : Fin V.length, if x q = true then digit2 V[q] i else 0 := by
  intro V
  induction V with
  | nil => intro x; simp [flipsAt, digit2]
  | cons v V ih =>
    intro x
    rw [flipsAt, digit2_xor, ih]
    refine Eq.trans ?_ (Fin.sum_univ_succ (n := V.length) fun q => if x q = true then digit2 ((v :: V)[q.val]'q.isLt) i else 0).symm
    congr 1
    show digit2 (if x 0 = true then v else 0) i = if x 0 = true then digit2 v i else 0
    cases x 0 <;> simp [digit2]

section
variable {V : List ℕ} {N D K : ℕ} {f : ℕ → ℕ} (hV : V.length = N) (is : ∀ j (h : j < V.length), V[j] = f j)
include hV is

theorem bit_flips (k m : ℕ) (T : Finset (Fin N)) (i : Fin m) : act (lights k m f : Fin N → Bits m) (ofSet T) i = digit2 (happenedAt V T).flips (k + i) := by
  subst hV
  rw [happenedAt, chosen_flips, bit_flipsAt]
  show ∑ q, ofSet T q * lights k m f q i = _
  refine sum_congr rfl fun q _ => ?_
  have e : V[q] = f q := is q q.isLt
  rw [e, ofSet, lights, digit2]
  by_cases h : q ∈ T
  · rw [if_pos h, one_mul, if_pos ((isIn_fin T q).2 h)]
  · rw [if_neg h, zero_mul, if_neg fun y => h ((isIn_fin T q).1 y)]

/-- The detectors as a number, and as bits. -/
theorem check_syndrome (T : Finset (Fin N)) (i : Fin D) : check N D f (ofSet T) i = digit2 ((happenedAt V T).syndrome D) i := by
  rw [check, bit_flips hV is, Nat.zero_add, Happened.syndrome, digit2, digit2, Nat.testBit_mod_two_pow]; simp

theorem logic_logical (T : Finset (Fin N)) (j : Fin K) : logic N D K f (ofSet T) j = digit2 ((happenedAt V T).logical D) j := by
  rw [logic, bit_flips hV is, Happened.logical, digit2, digit2, ← Nat.shiftRight_eq_div_pow, Nat.testBit_shiftRight]

theorem same_syndrome (S T : Finset (Fin N)) (h : Alike (check N D f) S T) : (happenedAt V S).syndrome D = (happenedAt V T).syndrome D :=
  digit2_inj (Nat.mod_lt _ (by positivity)) (Nat.mod_lt _ (by positivity)) fun i hi => by
    have := congrFun h ⟨i, hi⟩
    rwa [check_syndrome hV is, check_syndrome hV is] at this
end

/-! ## The answer -/

/-- The first `K` bits of the answer.  The event reads no other ones. -/
def read (K : ℕ) (c : Option ℕ) : Option (Bits K) := c.map fun o j => digit2 o j

theorem digit2_eq {a b i : ℕ} : digit2 a i = digit2 b i ↔ a.testBit i = b.testBit i := by
  rw [digit2, digit2]; cases a.testBit i <;> cases b.testBit i <;> decide

section
variable {V : List ℕ} {N D K : ℕ} {f : ℕ → ℕ} (hV : V.length = N) (is : ∀ j (h : j < V.length), V[j] = f j)
variable {W : Type} {decoder : DecoderProof.IR.Decoder W} {words : W} {u : ℝ}
include hV is

/-- **The event.**  One of the `K` comparisons is unequal: the answer is not what the errors change. -/
theorem run_iff {A : Asked} (each : A.each = true) (bits : A.bits.length = D) (parts : A.parts.length = K) (pos : 0 < K) {r : Run} (can : Possible (same u (single V)) r.errors) :
    A.run r ↔ read K r.out ≠ some (logic N D K f (ofSet (placesIn N r.errors))) := by
  have l : logic N D K f (ofSet (placesIn N r.errors)) = fun j : Fin K => digit2 (r.errors.logical D) j :=
    funext fun j => by rw [logic_logical hV is, happenedAt_placesIn hV can]
  rw [l, Asked.run, Asked.each_at each, bits, parts, List.any_eq_true]
  cases r.out with
  | none => exact ⟨fun _ h => (by cases h), fun _ => ⟨0, List.mem_range.2 pos, rfl⟩⟩
  | some o =>
    constructor
    · rintro ⟨k, hk, x⟩ h
      have e := digit2_eq.1 (congrFun (Option.some.inj h) ⟨k, List.mem_range.1 hk⟩)
      dsimp only at e x
      rw [e, Bool.xor_self] at x; cases x
    · intro ne
      by_contra no
      refine ne (congrArg some (funext fun j => digit2_eq.2 ?_))
      by_contra d
      exact no ⟨j, List.mem_range.2 j.isLt, by
        dsimp only; revert d
        cases o.testBit j <;> cases (r.errors.logical D).testBit j <;> simp⟩
end

/-! ## The promise -/

section
variable {V : List ℕ} {N D K t : ℕ} {f : ℕ → ℕ} (hV : V.length = N) (is : ∀ j (h : j < V.length), V[j] = f j)
  {G : Graph} (dets : ∀ e ∈ G, e.dets < 2 ^ D) (order : (outputs G D).Perm V)
variable {W : Type} {decoder : DecoderProof.IR.Decoder W} {words : W} {u : ℝ}
include hV is dets order

/-- **What the two promises of the decoder say.**  For at most `t` errors the answer belongs to a set with the fewest errors.  The edges of the graph can have another order. -/
theorem Answer.belongs (least : decoder.Fewest G D) (answers : decoder.Answered G fun x => G.count x ≤ t) {T : Happened} (can : Possible (same u (single V)) T)
    (few : #(placesIn N T) ≤ t) : Answer D decoder words T fun c => Least (check N D f) (logic N D K f) (placesIn N T) (read K (some c)) := by
  have e := happenedAt_placesIn hV can
  -- the edges of the graph and the sets of places say the same
  have edges : ∀ S : Finset (Fin N), ∃ x, G.syndrome x = (happenedAt V S).syndrome D ∧ G.count x = #S := fun S => by
    obtain ⟨x, h1, h2⟩ := flipsAt_perm order.symm (isIn S)
    refine ⟨x, ?_, ?_⟩
    · rw [← (outputs_flip dets).1, h1, Happened.syndrome, happenedAt, chosen_flips]
    · rw [count_size, ← show (outputs G D).length = G.length from List.length_map _, h2, hV, many_card]; congr 1; ext i; simp [isIn_fin]
  have places : ∀ y : ℕ → Bool, ∃ S : Finset (Fin N), (happenedAt V S).syndrome D = G.syndrome y ∧ (happenedAt V S).logical D = G.observables y ∧ #S = G.count y := fun y => by
    obtain ⟨x, h1, h2⟩ := flipsAt_perm order y
    have agree : ∀ j < V.length, isIn (univ.filter fun i : Fin N => x i = true) j = x j := fun j hj => by
      have := isIn_fin (univ.filter fun i : Fin N => x i = true) ⟨j, hV ▸ hj⟩
      rw [mem_filter, and_iff_right (mem_univ _)] at this
      exact Bool.eq_iff_iff.2 this
    refine ⟨univ.filter fun i => x i = true, ?_, ?_, ?_⟩
    · rw [Happened.syndrome, happenedAt, chosen_flips, flipsAt_congr agree, h1]; exact (outputs_flip dets).1
    · rw [Happened.logical, happenedAt, chosen_flips, flipsAt_congr agree, h1]; exact (outputs_flip dets).2
    · rw [← many_card, ← hV, h2, count_size, show (outputs G D).length = G.length from List.length_map _]
  obtain ⟨x, x1, x2⟩ := edges (placesIn N T)
  rw [e] at x1
  obtain ⟨o, a⟩ := answers x (by show _ ≤ t; rw [x2]; exact few) words
  obtain ⟨y, y1, y2, y3⟩ := least _ (by rw [x1]; exact Nat.mod_lt _ (by positivity)) words o a
  obtain ⟨C, c1, c2, c3⟩ := places y
  obtain ⟨s, ends, is_o⟩ := a
  refine DecoderProof.IR.ends_iff.1 fun s' e' => ⟨s, by rw [e', ← x1]; exact ends, C, ?_, ?_, fun T' h => ?_⟩
  · rw [is_o, ← y2, ← c2]; exact congrArg some (funext fun j => (logic_logical hV is C j).symm)
  · funext i
    rw [check_syndrome hV is, check_syndrome hV is, c1, y1, x1, e]
  · obtain ⟨x', h1, h2⟩ := edges T'
    rw [c3, ← h2]
    exact y3 x' (by rw [h1, x1, ← e]; exact same_syndrome hV is _ _ h)
end
end LogicalQ.Noise
