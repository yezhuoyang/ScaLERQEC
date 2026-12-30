import LerProof.EveryWeights
import LerProof.EveryMatching
import LerProof.DerivesCircuit
/-!
# `matching` on a memory of the rotated surface code, for every distance

    { any errors of the noise SD6 of strength p }  s := memory d r;  c ← matching(s)  { ℙ[ c ≠ ⊥ ∧ c ≠ L(T) ] ≤ … }

The circuit is `memory d r a b` with `p = a / b`, the decoder is the program of `matching` on the graph `net d r` with equal
weights, and the end is a line of the logic of `Derives`, for every odd `d ≥ 3` and every `r ≥ 1` that fit into the memory of
the program.
-/
namespace LerProof
open DecoderProof

namespace Memory
open Track

variable {d r a b : Nat}

/-! ## The graph sees what the decoder sees -/

/-- The bits of an end of a step are those of its number in the graph, and one more for the near side. -/
private theorem code_number (odd : d % 2 = 1) {P : Point} (h : P.1 = 0 ∨ P.1 = d ∨ 1 ≤ P.1 ∧ P.1 < d ∧ P ∈ places d r) (hd : 2 ≤ d) :
    (∀ k < (net d r).n, (code d r P).testBit k = (LerProof.spot (net d r) id (number d r P)).testBit k) ∧
      ((code d r P).testBit (net d r).n = (number d r P == (net d r).near)) ∧ ∀ k, (net d r).n < k → (code d r P).testBit k = false := by
  have real : Real d r P := h.imp id fun h => h.imp (fun h => by omega) (·.2.2)
  refine ⟨fun k hk => ?_, ?_, fun k hk => code_high real hk⟩
  · rw [code_low odd hk]
    unfold LerProof.spot
    rcases h with h | h | ⟨h₁, h₂, h⟩
    · rw [number_near h, if_neg (by omega), Nat.zero_testBit]
      exact decide_eq_false fun e => by have := (mem_places odd).1 (e ▸ List.getElem_mem hk); omega
    · rw [number_far h (by omega), if_neg (Nat.lt_irrefl _), Nat.zero_testBit]
      exact decide_eq_false fun e => by have := (mem_places odd).1 (e ▸ List.getElem_mem hk); omega
    · obtain ⟨lt, back⟩ := number_lt h h₁ h₂
      rw [if_pos lt, Nat.one_shiftLeft, id, Nat.testBit_two_pow]
      refine decide_eq_decide.2 ⟨fun e => ?_, fun e => ?_⟩
      · rw [number, if_neg (by omega), if_neg (by omega), ← e]; exact idxOf_at places_nodup k hk
      · subst e
        have hk' : number d r P < (places d r).length := hk
        have at_number : place d r (number d r P) = (places d r)[number d r P] := by
          rw [place, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hk']; rfl
        exact at_number.symm.trans back
  · refine (code_top real).trans ?_
    rw [Bool.eq_iff_iff, decide_eq_true_eq, beq_iff_eq]
    exact ((number_cases odd hd h).2.2.1).symm

theorem pick_signs (odd : d % 2 = 1) (hd : 2 ≤ d) (y : Choice) :
    pick (signs d r) y = 2 ^ (net d r).n * (net d r).graph.observables y + (net d r).graph.syndrome y := by
  refine Nat.eq_of_testBit_eq fun k => ?_
  rw [Nat.testBit_two_pow_mul_add _ (Net.seen_lt y), Graph.syndrome_eq, Graph.observables_eq]
  have each (i : Nat) (hi : i < (steps d r).length) (hi' : i < (net d r).graph.length) :
      (code d r (steps d r)[i].1 ^^^ code d r (steps d r)[i].2).testBit k =
        if k < (net d r).n then (net d r).graph[i].dets.testBit k else (net d r).graph[i].obs.testBit (k - (net d r).n) := by
    have mem := List.getElem_mem hi
    have at_index : index d r (steps d r)[i] = i := idxOf_at steps_nodup i hi
    have u := net_u mem
    have v := net_v mem
    rw [at_index] at u v
    obtain ⟨h₁, h₂, h₃, h₄, -⟩ := step_ends odd mem
    obtain ⟨low, top, high⟩ := code_number (r := r) odd (P := (steps d r)[i].1)
      (h₁.elim (fun h => .inl h.1) fun h => .inr (.inr ⟨h.1, h₂, h.2⟩)) hd
    obtain ⟨low', top', high'⟩ := code_number (r := r) odd (P := (steps d r)[i].2)
      (h₃.elim (fun h => .inr (.inl h.1)) fun h => .inr (.inr ⟨h₄, h.1, h.2⟩)) hd
    rw [Nat.testBit_xor]
    split
    · next hk => rw [Net.names.dets i hi', Nat.testBit_xor, u, v, low k hk, low' k hk]
    · next hk =>
      have obs := (Net.names (N := net d r)).obs i hi'
      simp only [Bool.and_false, Bool.xor_false] at obs
      rw [obs, Net.inc, u, v]
      by_cases e : k = (net d r).n
      · subst e
        rw [top, top', Nat.sub_self]
        cases number d r (steps d r)[i].1 == (net d r).near <;> cases number d r (steps d r)[i].2 == (net d r).near <;> rfl
      · rw [high k (by omega), high' k (by omega)]
        obtain ⟨j, hj⟩ : ∃ j, k - (net d r).n = j + 1 := ⟨k - (net d r).n - 1, by omega⟩
        rw [hj]
        split <;> simp [Nat.testBit_succ]
  have length : (net d r).graph.length = (steps d r).length := Net.graph_length
  have left := testBit_pick (f := fun e : Point × Point => code d r e.1 ^^^ code d r e.2) (l := steps d r) (x := y) (k := k)
    (c := fun i => y i && if h : i < (net d r).graph.length then
      (if k < (net d r).n then (net d r).graph[i].dets.testBit k else (net d r).graph[i].obs.testBit (k - (net d r).n)) else false)
    fun i hi => by simp only [each i hi (length ▸ hi), length, hi, dif_pos]
  refine Eq.trans left ?_
  rw [← length]
  split
  · next hk =>
    symm
    exact testBit_pick fun i hi => by simp only [dif_pos hi]
  · next hk =>
    symm
    exact testBit_pick fun i hi => by simp only [dif_pos hi]

/-- **The decoder's graph**: what the decoder sees of a memory, and `L(T)`, are what the steps say that the errors make. -/
theorem memory_shows (odd : d % 2 = 1) (hd : 2 ≤ d) {m : Nat → Bool} {y : Choice}
    (h : (memory d r a b).seen m = pick (signs d r) y) :
    parities m (memory d r a b).detectors = (net d r).graph.syndrome y ∧ parities m (memory d r a b).observables = (net d r).graph.observables y := by
  rw [Circuit.seen, parities_join, pick_signs odd hd] at h
  have n : (memory d r a b).detectors.length = (net d r).n := List.length_map _
  have lt := Tables.parities_lt m (memory d r a b).detectors
  have lt' := Net.seen_lt (N := net d r) y
  rw [n] at h lt
  have low := congrArg (· % 2 ^ (net d r).n) h
  have high := congrArg (· / 2 ^ (net d r).n) h
  simp only [Nat.add_mul_mod_self_left, Nat.mul_add_mod, Nat.mod_eq_of_lt lt, Nat.mod_eq_of_lt lt'] at low
  simp only [Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.mul_add_div (Nat.two_pow_pos _), Nat.div_eq_of_lt lt, Nat.div_eq_of_lt lt',
    Nat.zero_add, Nat.add_zero] at high
  exact ⟨low, high⟩

/-- **The errors of the memory are the steps of the graph**, each with at most its price times `a / b`. -/
theorem memory_coupling (odd : d % 2 = 1) (hd : 2 ≤ d) (hr : 1 ≤ r) (pos : 0 < b) (small : a ≤ b) :
    (memory d r a b).Coupling (fun s l y => s = (net d r).graph.syndrome y ∧ l = (net d r).graph.observables y)
      fun i => (a : Rat) / b * price d r i := by
  obtain ⟨F, cs, tail, le⟩ := memory_follows (d := d) (r := r) odd hd hr small
  have den : 0 < (memory d r a b).den := Nat.mul_pos (by decide) pos
  refine (tail.coupling (memory d r a b).seen_none den (r := 1) (by decide) Rat.le_refl (Circuit.below_self den)
    (price := fun i => (a : Rat) / b * price d r i) fun i => ?_).weaken (fun s l y ⟨m, h, hs, hl⟩ => ?_) fun _ => Rat.le_refl
  · rw [Rat.one_mul]
    have b₀ : (0 : Rat) < b := by exact_mod_cast pos
    show (load i cs : Rat) / (15 * b : Nat) ≤ a / b * price d r i
    by_cases hi : i < (net d r).m
    · obtain ⟨e, he, rfl⟩ := edge_step hi
      rw [price_index he]
      have most : (load (index d r e) cs : Rat) ≤ (fifteenths d e : Nat) * a := by exact_mod_cast Nat.le_trans (le _) (total_le_price odd hd he)
      have cast : ((15 * b : Nat) : Rat) = 15 * b := by rw [Rat.natCast_mul]; rfl
      have : (b : Rat) ≠ 0 := Rat.ne_of_gt b₀
      rw [cast, show (a : Rat) / b * ((fifteenths d e : Nat) / 15) = (fifteenths d e : Nat) * a / (15 * b) by grind, Rat.div_def, Rat.div_def]
      exact Rat.mul_le_mul_of_nonneg_right most (Rat.le_of_lt (Rat.inv_pos.2 (Rat.mul_pos (by decide) b₀)))
    · rw [tail.outside i (by rw [signs, List.length_map]; exact Nat.not_lt.1 hi), price, if_neg (show ¬ i < (steps d r).length from hi)]
      show (0 : Rat) / _ ≤ _ * ((0 : Rat) / 15)
      rw [Rat.div_def, Rat.div_def]; grind
  · obtain ⟨h₁, h₂⟩ := memory_shows odd hd h
    exact ⟨hs.trans h₁, hl.trans h₂⟩

theorem memory_proper (odd : d % 2 = 1) (hd : 2 ≤ d) (hr : 1 ≤ r) (pos : 0 < b) (small : a ≤ b) : (memory d r a b).Proper :=
  (memory_coupling odd hd hr pos small).proper

/-! ## The program fits -/

theorem places_length (odd : d % 2 = 1) : 2 * (places d r).length = (r + 1) * (d ^ 2 - 1) := by
  obtain ⟨h, rfl⟩ : ∃ h, d = 2 * h + 1 := ⟨d / 2, by omega⟩
  have : (places (2 * h + 1) r).length = (r + 1) * ((2 * h + 1 - 1) * ((2 * h + 1) / 2 + 1)) := by
    simp [places, grid, List.length_flatMap, List.map_const', List.sum_replicate_nat]
  rw [this, show (2 * h + 1) / 2 = h by omega, Nat.mul_left_comm]
  congr 1
  rw [Nat.pow_two, show 2 * h + 1 - 1 = 2 * h by omega]
  have : (2 * h + 1) * (2 * h + 1) = 2 * (2 * h * (h + 1)) + 1 := by grind
  omega

theorem steps_length (odd : d % 2 = 1) : (steps d r).length ≤ 3 * (r + 1) * (d * (d + 1)) := by
  obtain ⟨h, rfl⟩ : ∃ h, d = 2 * h + 1 := ⟨d / 2, by omega⟩
  have six : (steps (2 * h + 1) r).length ≤ 6 * (grid (2 * h + 1) r 0 (2 * h + 1)).length := by
    simp only [steps, kinds, List.flatMap_cons, List.flatMap_nil, List.append_nil, List.length_append, List.length_map]
    have le (p : Point → Bool) := List.length_filter_le p (grid (2 * h + 1) r 0 (2 * h + 1))
    refine Nat.le_trans (Nat.add_le_add (le _) (Nat.add_le_add (le _) (Nat.add_le_add (le _) (Nat.add_le_add (le _) (Nat.add_le_add (le _) (le _)))))) ?_
    omega
  have len : (grid (2 * h + 1) r 0 (2 * h + 1)).length = (r + 1) * ((2 * h + 1) * (h + 1)) := by
    simp [grid, List.length_flatMap, List.map_const', List.sum_replicate_nat, show (2 * h + 1) / 2 = h by omega]
  rw [len] at six
  refine Nat.le_trans six (Nat.le_of_eq ?_)
  rw [show 2 * h + 1 + 1 = 2 * (h + 1) by omega]
  grind

/-- The errors show the same if the edges have other weights. -/
private theorem same_marks {l : List Nat} {f f' : Nat → Edge} (h : ∀ i, (f i).dets = (f' i).dets ∧ (f i).obs = (f' i).obs) :
    ∀ y, Graph.syndrome (l.map f) y = Graph.syndrome (l.map f') y ∧ Graph.observables (l.map f) y = Graph.observables (l.map f') y := by
  induction l with
  | nil => exact fun _ => ⟨rfl, rfl⟩
  | cons i l ih =>
    intro y
    simp only [List.map_cons, Graph.syndrome, Graph.observables, h i, ih, and_self]

/-- `matching` on the graph of the memory, with any weights that are not too large, for the errors of the memory. -/
theorem matching_end {w : Nat → Nat} (light : ∀ i, 2 * w i < 4294967296) (odd : d % 2 = 1) (hd : 2 ≤ d) (hr : 1 ≤ r) (pos : 0 < b) (small : a ≤ b) {long : Nat}
    (fits : 39 * (r + 1) * (d * (d + 1)) + 3 * ((r + 1) * (d ^ 2 - 1)) + long + 11 < 2 ^ 30) {q : Rat}
    (bound : (memory_coupling odd hd hr pos small).Pr (Net.Bad { net d r with w := w } 0) ≤ q) (propose : Nat → List Nat) :
    Derives (matching (Net.graph { net d r with w := w }) (net d r).n long propose) ((memory d r a b).withNoise (memory_proper odd hd hr pos small))
      ((memory d r a b).withNoise (memory_proper odd hd hr pos small)).otherAnswer .le q := by
  have places := places_length (r := r) odd
  have steps := steps_length (r := r) odd
  let G := Net.graph { net d r with w := w }
  have ready : Checker.ready G (net d r).n long = true := by
    refine Net.ready (N := { net d r with w := w }) (fun i _ => light i) (fun i hi => ?_) ?_
    · obtain ⟨e, he, rfl⟩ := edge_step hi
      obtain ⟨h, -, -, -, h', -⟩ := ends_cases (r := r) odd hd he
      show (net d r).u _ < (net d r).n ∨ (net d r).v _ < (net d r).n
      rw [net_u he, net_v he, h, h']
      have := (step_ends odd he); omega
    · show 13 * (Memory.steps d r).length + 5 * (Memory.places d r).length + long + 11 < _
      generalize (r + 1) * (d ^ 2 - 1) = A at *
      rw [show 39 * (r + 1) * (d * (d + 1)) = 13 * (3 * (r + 1) * (d * (d + 1))) by grind] at fits
      omega
  let X := (memory d r a b).withNoise (memory_proper odd hd hr pos small)
  have few : X.ℙ (fun T => Ambiguous G 0 (X.seen T) (X.flips T)) ≤ q := by
    have law : X.ℙ (fun T => Ambiguous G 0 (X.seen T) (X.flips T)) = (memory d r a b).expect fun s l => ind (Ambiguous G 0 s l) :=
      Circuit.withNoise_law _ fun s l => ind (Ambiguous G 0 s l)
    rw [law]
    refine Rat.le_trans ((memory_coupling odd hd hr pos small).event_le fun s l y ⟨hs, hl⟩ h => ?_) bound
    have marks := same_marks (l := List.range (net d r).m) (f := fun i => ({ w := (net d r).w i, D := [(net d r).u i, (net d r).v i].filter (· < (net d r).n), L := if (net d r).inc i (net d r).near then [0] else [] } : Edge)) (f' := fun i => ({ w := w i, D := [(net d r).u i, (net d r).v i].filter (· < (net d r).n), L := if (net d r).inc i (net d r).near then [0] else [] } : Edge)) (fun _ => ⟨rfl, rfl⟩) y
    exact ambiguous_bad (Net.names (N := { net d r with w := w })) y ((hs.trans marks.1) ▸ (hl.trans marks.2) ▸ h)
  refine .promise_spec (A := X.agree G) (matching_computes _ _ long propose) (matching_spec ready) (fun T _ => ?_)
    (fun T same c is ⟨answer, other⟩ => is.elim answer fun ⟨x, best, e⟩ => other (e.trans (congrArg _ (same x best)))) ?_
  · exact Nat.lt_of_lt_of_eq (Nat.mod_lt _ (Nat.two_pow_pos _)) (congrArg (2 ^ ·) (List.length_map _))
  · refine .upper (s := .eq) nofun (fun T _ not => ?_) (.sum _) few
    obtain ⟨x, not⟩ := Classical.not_forall.1 not
    obtain ⟨best, other⟩ := Classical.not_imp.1 not
    exact ⟨x, best, other⟩

end Memory

/-- **A memory of the rotated surface code with the noise SD6, decoded by `matching`**, for every odd distance `d ≥ 3` and every
number of rounds `r ≥ 1` that fit into the memory of the program (`long` words are for what a program outside proposes).  Every
preparation, gate, idle step and measurement fails with probability `p = a / b ≤ 1 / 1000`.  Then the answer is another value
than the flip of `Z̄` with probability at most `(r + 1) (d + 1) / 11 · (1000 p) ^ k / 2 ^ d`, where `2 k ≤ d + 1`. -/
theorem memory_matching (d r a b k long : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r) (hk : 2 * k ≤ d + 1) (pos : 0 < b)
    (small : 1000 * a ≤ b) (fits : 39 * (r + 1) * (d * (d + 1)) + 3 * ((r + 1) * (d ^ 2 - 1)) + long + 11 < 2 ^ 30) (propose : Nat → List Nat) :
    Derives (matching (Memory.net d r).graph (Memory.net d r).n long propose)
      ((memory d r a b).withNoise (Memory.memory_proper odd (by omega) hr pos (by omega)))
      ((memory d r a b).withNoise (Memory.memory_proper odd (by omega) hr pos (by omega))).otherAnswer .le
      ((r + 1) * (d + 1) / 11 * (1000 * (a / b)) ^ k / 2 ^ d) := by
  have b₀ : (0 : Rat) < b := by exact_mod_cast pos
  have h : (1000 * a : Rat) ≤ b := by exact_mod_cast small
  refine Memory.matching_end (w := fun _ => 1) (fun _ => show 2 * 1 < 4294967296 by decide) odd (by omega) hr pos (by omega) fits (Memory.net_bad d r k odd hd hk (ratio_nonneg a b) ?_
    fun 𝓕 _ hA => (Memory.memory_coupling odd (by omega) hr pos (by omega)).cover 𝓕 hA) propose
  have := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.inv_pos.2 b₀))
  rw [Rat.mul_inv_cancel _ (Rat.ne_of_gt b₀)] at this
  rwa [Rat.div_def, ← Rat.mul_assoc]

/-- The same for `p ≤ 1 / 10000`, where each step of the distance gains a factor of ten. -/
theorem memory_matching_small (d r a b k long : Nat) (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r) (hk : 2 * k ≤ d + 1) (pos : 0 < b)
    (small : 10000 * a ≤ b) (fits : 39 * (r + 1) * (d * (d + 1)) + 3 * ((r + 1) * (d ^ 2 - 1)) + long + 11 < 2 ^ 30) (propose : Nat → List Nat) :
    Derives (matching (Memory.net d r).graph (Memory.net d r).n long propose)
      ((memory d r a b).withNoise (Memory.memory_proper odd (by omega) hr pos (by omega)))
      ((memory d r a b).withNoise (Memory.memory_proper odd (by omega) hr pos (by omega))).otherAnswer .le
      ((r + 1) * (d + 1) / 5 * (10000 * (a / b)) ^ k / 10 ^ d) := by
  have b₀ : (0 : Rat) < b := by exact_mod_cast pos
  have h : (10000 * a : Rat) ≤ b := by exact_mod_cast small
  refine Memory.matching_end (w := fun _ => 1) (fun _ => show 2 * 1 < 4294967296 by decide) odd (by omega) hr pos (by omega) fits (Memory.net_bad_small d r k odd hd hk (ratio_nonneg a b) ?_
    fun 𝓕 _ hA => (Memory.memory_coupling odd (by omega) hr pos (by omega)).cover 𝓕 hA) propose
  have := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.inv_pos.2 b₀))
  rw [Rat.mul_inv_cancel _ (Rat.ne_of_gt b₀)] at this
  rwa [Rat.div_def, ← Rat.mul_assoc]

end LerProof
