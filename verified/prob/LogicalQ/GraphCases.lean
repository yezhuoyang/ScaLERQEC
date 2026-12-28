import LogicalQ.RoundCases
import LogicalQ.PieceTree
import DecoderProof.Fewer
/-!
# The cases for the graph of the decoder

`RoundCases.lean` speaks about sets of places, `Fewest` in the library of the decoders about lists of edges.  Edge `j` of the graph is place `j`: its number `v j` has the detectors
in the low `D` bits, and then the logical operators (`Reads`).  `Reads.cases` is what the promise of a decoder with the fewest errors says about an answer that is not what the
errors flip.  Nothing is run.
-/
namespace LogicalQ.Layers
open Finset
open DecoderProof (Graph Choice Edge)

/-- These places have an error. -/
def bits (N : ℕ) (x : Choice) : Bits N := fun j => if x j then 1 else 0
/-- And back. -/
def taken {N : ℕ} (z : Bits N) : Choice := fun j => if h : j < N then decide (z ⟨j, h⟩ ≠ 0) else false

theorem bits_taken {N : ℕ} (z : Bits N) : bits N (taken z) = z := by
  funext j
  have two : ∀ a : ZMod 2, (if decide (a ≠ 0) = true then 1 else 0) = a := by decide
  show (if taken z j then (1 : ZMod 2) else 0) = z j
  rw [taken, dif_pos j.isLt]; exact two _

/-- The edges of the graph are the places. -/
structure Reads (G : Graph) (N D K : ℕ) (v : ℕ → ℕ) : Prop where
  length : G.length = N
  number : ∀ j (h : j < G.length), v j = G[j].dets + 2 ^ D * G[j].obs
  dets : ∀ e ∈ G, e.dets < 2 ^ D
  obs : ∀ e ∈ G, e.obs < 2 ^ K

/-- The numbers of the chosen edges, together. -/
def xorAt : List ℕ → Choice → ℕ
  | [], _ => 0
  | a :: V, x => (if x 0 then a else 0) ^^^ xorAt V fun i => x (i + 1)

theorem syndrome_xor (G : Graph) : ∀ x, G.syndrome x = xorAt (G.map Edge.dets) x := by
  induction G with
  | nil => exact fun _ => rfl
  | cons e G ih => intro x; rw [Graph.syndrome, ih]; rfl
theorem observables_xor (G : Graph) : ∀ x, G.observables x = xorAt (G.map Edge.obs) x := by
  induction G with
  | nil => exact fun _ => rfl
  | cons e G ih => intro x; rw [Graph.observables, ih]; rfl

theorem xorAt_low {k : ℕ} : ∀ {V : List ℕ} {x : Choice}, (∀ a ∈ V, a < 2 ^ k) → xorAt V x < 2 ^ k := fun {V} => by
  induction V with
  | nil => intro x _; exact Nat.two_pow_pos k
  | cons a V ih =>
    intro x h
    simp only [List.mem_cons, forall_eq_or_imp] at h
    refine Nat.xor_lt_two_pow ?_ (ih h.2)
    split
    · exact h.1
    · exact Nat.two_pow_pos k

/-- A bit of it is a sum. -/
theorem xorAt_bit (i : ℕ) : ∀ (V : List ℕ) (x : Choice), (if (xorAt V x).testBit i then 1 else 0 : ZMod 2) =
    ∑ j : Fin V.length, (if x j then 1 else 0) * if (V[j]).testBit i then 1 else 0 := fun V => by
  induction V with
  | nil => intro x; simp [xorAt]
  | cons a V ih =>
    intro x
    have bit : ∀ b c d : Bool, (if ((if b then c else false) ^^ d) then 1 else 0 : ZMod 2) = (if b then 1 else 0) * (if c then 1 else 0) + if d then 1 else 0 := by decide
    have e : (xorAt (a :: V) x).testBit i = ((if x 0 then a.testBit i else false) ^^ (xorAt V fun i => x (i + 1)).testBit i) := by
      rw [xorAt, Nat.testBit_xor]; split <;> simp
    rw [e, bit, ih]
    exact (Fin.sum_univ_succ (n := V.length) fun j => (if x j then 1 else 0 : ZMod 2) * if ((a :: V)[j]).testBit i then 1 else 0).symm

variable {G : Graph} {N D K : ℕ} {v : ℕ → ℕ}

theorem count_wt (h : G.length = N) (x : Choice) : wt (bits N x) = G.count x := by
  subst h
  have one : ∀ n, ((List.range n).filter x).length = ∑ j ∈ range n, if x j then 1 else 0 := fun n => by
    induction n with
    | zero => rfl
    | succ n ih => rw [List.range_succ, List.filter_append, List.length_append, ih, sum_range_succ]; cases h : x n <;> simp [h]
  rw [Graph.count, one, ← Fin.sum_univ_eq_sum_range fun j => if x j then 1 else 0, wt, card_filter]
  refine sum_congr rfl fun j _ => ?_
  show (if (if x j then (1 : ZMod 2) else 0) ≠ 0 then 1 else 0) = _
  cases x j <;> simp

theorem Reads.syndrome_bit (R : Reads G N D K v) (x : Choice) (i : Fin D) : act (lights 0 D v) (bits N x) i = if (G.syndrome x).testBit i then 1 else 0 := by
  obtain ⟨rfl, h2, h3, -⟩ := R
  rw [syndrome_xor, xorAt_bit]
  show ∑ j : Fin G.length, (if x j then (1 : ZMod 2) else 0) * (if (v j).testBit (0 + i) then 1 else 0) = _
  have len : (G.map Edge.dets).length = G.length := List.length_map _
  refine Fintype.sum_equiv (finCongr len.symm) _ _ fun j => ?_
  have e : (v j).testBit (0 + i) = (G[j.val].dets).testBit i := by
    rw [zero_add, h2 j j.isLt, Nat.add_comm, Nat.testBit_two_pow_mul_add _ (h3 _ (List.getElem_mem _)), if_pos i.isLt]
  have g : (G.map Edge.dets)[j.val]'(by rw [len]; exact j.isLt) = G[j.val].dets := List.getElem_map _
  rw [e]
  exact congrArg (fun a : ℕ => (if x j then (1 : ZMod 2) else 0) * if a.testBit i then 1 else 0) g.symm

theorem Reads.logical_bit (R : Reads G N D K v) (x : Choice) (i : Fin K) : act (lights D K v) (bits N x) i = if (G.observables x).testBit i then 1 else 0 := by
  obtain ⟨rfl, h2, h3, -⟩ := R
  rw [observables_xor, xorAt_bit]
  show ∑ j : Fin G.length, (if x j then (1 : ZMod 2) else 0) * (if (v j).testBit (D + i) then 1 else 0) = _
  have len : (G.map Edge.obs).length = G.length := List.length_map _
  refine Fintype.sum_equiv (finCongr len.symm) _ _ fun j => ?_
  have e : (v j).testBit (D + i) = (G[j.val].obs).testBit i := by
    rw [h2 j j.isLt, Nat.add_comm, Nat.testBit_two_pow_mul_add _ (h3 _ (List.getElem_mem _)), if_neg (by omega), Nat.add_sub_cancel_left]
  have g : (G.map Edge.obs)[j.val]'(by rw [len]; exact j.isLt) = G[j.val].obs := List.getElem_map _
  rw [e]
  exact congrArg (fun a : ℕ => (if x j then (1 : ZMod 2) else 0) * if a.testBit i then 1 else 0) g.symm

theorem same_bits {a b k : ℕ} (ha : a < 2 ^ k) (hb : b < 2 ^ k) (h : ∀ i : Fin k, (if a.testBit i then 1 else 0 : ZMod 2) = if b.testBit i then 1 else 0) : a = b := by
  have bit : ∀ c d : Bool, (if c then 1 else 0 : ZMod 2) = (if d then 1 else 0) → c = d := by decide
  refine Nat.eq_of_testBit_eq fun i => ?_
  by_cases hi : i < k
  · exact bit _ _ (h ⟨i, hi⟩)
  · rw [Nat.testBit_lt_two_pow (ha.trans_le (Nat.pow_le_pow_right (by omega) (by omega))), Nat.testBit_lt_two_pow (hb.trans_le (Nat.pow_le_pow_right (by omega) (by omega)))]

theorem Reads.syndrome (R : Reads G N D K v) (x y : Choice) : act (lights 0 D v) (bits N x) = act (lights 0 D v) (bits N y) ↔ G.syndrome x = G.syndrome y := by
  have low : ∀ x, G.syndrome x < 2 ^ D := fun x => by
    rw [syndrome_xor]; exact xorAt_low fun a ha => by obtain ⟨e, he, rfl⟩ := List.mem_map.1 ha; exact R.dets e he
  constructor
  · intro h
    exact same_bits (low x) (low y) fun i => by rw [← R.syndrome_bit, ← R.syndrome_bit, h]
  · intro h; funext i; rw [R.syndrome_bit, R.syndrome_bit, h]

theorem Reads.logical (R : Reads G N D K v) (x y : Choice) : act (lights D K v) (bits N x) = act (lights D K v) (bits N y) ↔ G.observables x = G.observables y := by
  have low : ∀ x, G.observables x < 2 ^ K := fun x => by
    rw [observables_xor]; exact xorAt_low fun a ha => by obtain ⟨e, he, rfl⟩ := List.mem_map.1 ha; exact R.obs e he
  constructor
  · intro h
    exact same_bits (low x) (low y) fun i => by rw [← R.logical_bit, ← R.logical_bit, h]
  · intro h; funext i; rw [R.logical_bit, R.logical_bit, h]

/-- **What an answer with the fewest errors is**, if it is not what the errors `x` flip: there is a smallest unseen set `z`, at least half of it is in `x`, and the answer is what
`x ⊕ z` flips; or there are two of them without a common edge, and at least half of each is in `x`. -/
theorem Reads.cases (R : Reads G N D K v) {W : Type} {C : DecoderProof.IR.Decoder W} (least : C.Fewest G D) {x : Choice} {words : W} {o : ℕ}
    (a : C.Answers (G.syndrome x) words o) (ne : o ≠ G.observables x) : (∃ z : Bits N, Smallest₁ (act (lights 0 D v)) (act (lights D K v)) z ∧
      wt z ≤ 2 * G.count x ∧ wt z ≤ 2 * common z (bits N x) ∧ o = G.observables fun j => x j ^^ taken z j) ∨
    ∃ z z' : Bits N, Smallest₁ (act (lights 0 D v)) (act (lights D K v)) z ∧ Smallest₁ (act (lights 0 D v)) (act (lights D K v)) z' ∧ Apart z z' ∧
      wt z + wt z' ≤ 2 * G.count x ∧ wt z ≤ 2 * common z (bits N x) ∧ wt z' ≤ 2 * common z' (bits N x) := by
  have low : G.syndrome x < 2 ^ D := by
    rw [syndrome_xor]; exact xorAt_low fun a ha => by obtain ⟨e, he, rfl⟩ := List.mem_map.1 ha; exact R.dets e he
  obtain ⟨y, same, rfl, few⟩ := least _ low words o a
  have add : ∀ x y : Choice, bits N (fun j => x j ^^ y j) = bits N x + bits N y := fun x y => by
    have bit : ∀ a b : Bool, (if (a ^^ b) then 1 else 0 : ZMod 2) = (if a then 1 else 0) + if b then 1 else 0 := by decide
    funext j; exact bit _ _
  obtain ⟨z, h1, h2, h3, h4⟩ := fewest_cases (d := act (lights 0 D v)) (l := act (lights D K v)) (T := bits N x) (C := bits N y) ((R.syndrome y x).2 same)
    (fun T hT => by
      rw [← bits_taken T] at hT ⊢
      rw [count_wt R.length, count_wt R.length]
      exact few _ ((R.syndrome _ x).1 hT))
    (fun h => ne ((R.logical y x).1 h))
  rw [count_wt R.length] at h2
  rcases h4 with h4 | ⟨z', h5, h6, h7, h8⟩
  · refine .inl ⟨z, h1, h2, h3, (R.logical _ _).1 ?_⟩
    rw [add, bits_taken, map_add]; exact h4
  · rw [count_wt R.length] at h7
    exact .inr ⟨z, z', h1, h5, h6, h7, h3, h8⟩
end LogicalQ.Layers
