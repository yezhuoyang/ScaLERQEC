import LogicalQ.Torus
import LogicalQ.PauliWords
/-!
# The toric code of every distance, with its program and its noise

`Toric.code d` is the code of `library/Toric.lean`, with `2·d²` qubits.  Its program measures all checks (`Rows.checking`), and before that each qubit gets a Z with the probability `p`.

* `rows_code`: the program measures the checks of `Toric.code d`, all of them, and nothing else.
* `seen_same`, `lost_missed`: what the checks see and what the logical operators say is what `Torus.lean` counts on the edges of the torus.
-/
namespace LogicalQ
open Finset Matrix Layers.Far Noise ScalerCore.Clifford
namespace Torus
variable {m : ℕ}

/-- How many qubits: `2·d²` -/
abbrev qubits (m : ℕ) : ℕ := (m + 1) * (m + 1) + (m + 1) * (m + 1)
/-- The place of each qubit, row by row -/
def place (m : ℕ) : Fin (qubits m) ≃ Edge m := inRow (m + 1) (m + 1) (m + 1) (m + 1)
/-- The names of all checks: the X checks `(r, c)` row by row, and then the Z checks -/
def names (m : ℕ) : List ((Fin (m + 1) × Fin (m + 1)) ⊕ (Fin (m + 1) × Fin (m + 1))) := LogicalQ.both (pairs (m + 1) (m + 1)) (pairs (m + 1) (m + 1))
/-- The check with this name, as an operator on the qubits -/
abbrev checkOf (r : (Fin (m + 1) × Fin (m + 1)) ⊕ (Fin (m + 1) × Fin (m + 1))) : Pauli (qubits m) := Solved.check (Toric.ring m) (Toric.ring m) (place m) r
/-- X̄[0] and X̄[1] -/
abbrev opX (k : Fin 2) : Pauli (qubits m) := (Toric.solved m).logicalX (Toric.solved m) (place m) (if k = 0 then .inl ((), ()) else .inr ((), ()))
abbrev opZ (k : Fin 2) : Pauli (qubits m) := (Toric.solved m).logicalZ (Toric.solved m) (place m) (if k = 0 then .inl ((), ()) else .inr ((), ()))
end Torus
open Torus in
/-- **The toric code with the distance `d`, with all its checks**, as programs have it -/
def Toric.rows : ℕ → Rows
  | 0 => ⟨"Toric(0)", 0, [], [], []⟩
  | m + 1 => { name := s!"Toric({m + 1})", k := qubits m, S := (names m).map fun r => (checkOf r).word, X := [(opX 0).word, (opX 1).word], Z := [(opZ 0).word, (opZ 1).word] }

namespace Torus
variable {m : ℕ}
/-! ## It is the code of the library -/

theorem code_X (k : Fin 2) : (Toric.code (m + 1)).X k = opX k := by
  rw [show (Toric.code (m + 1)).X k = _ from (Toric.lists m m).X k]; fin_cases k <;> rfl
theorem code_Z (k : Fin 2) : (Toric.code (m + 1)).Z k = opZ k := by
  rw [show (Toric.code (m + 1)).Z k = _ from (Toric.lists m m).Z k]; fin_cases k <;> rfl
/-- **The checks of the program are the checks of the code**, and the operators X̄ and Z̄ are those of the code. -/
theorem rows_code (m : ℕ) : (∀ P, P ∈ (Toric.code (m + 1)).every ↔ ∃ w ∈ (Toric.rows (m + 1)).S, w.pauli = P) ∧
    (Toric.rows (m + 1)).X.map Word.pauli = List.ofFn (Toric.code (m + 1)).X ∧ (Toric.rows (m + 1)).Z.map Word.pauli = List.ofFn (Toric.code (m + 1)).Z := by
  have all (r) : r ∈ names m := by
    rcases r with p | p
    · exact List.mem_append_left _ (List.mem_map.2 ⟨p, mem_pairs p, rfl⟩)
    · exact List.mem_append_right _ (List.mem_map.2 ⟨p, mem_pairs p, rfl⟩)
  have mine (P) : (∃ w ∈ (Toric.rows (m + 1)).S, w.pauli = P) ↔ ∃ r, checkOf r = P := by
    constructor
    · rintro ⟨w, h, rfl⟩; obtain ⟨r, -, rfl⟩ := List.mem_map.1 h; exact ⟨r, (word_pauli _).symm⟩
    · rintro ⟨r, rfl⟩; exact ⟨_, List.mem_map.2 ⟨r, all r, rfl⟩, word_pauli _⟩
  refine ⟨fun P => (Iff.trans ?_ (mine P).symm), ?_, ?_⟩
  · constructor
    · intro h
      rcases List.mem_append.1 h with h | h
      · obtain ⟨i, rfl⟩ := (List.mem_ofFn ..).1 h; exact ⟨_, ((Toric.lists m m).S i).symm⟩
      · obtain ⟨r, -, rfl⟩ := List.mem_map.1 h; exact ⟨r, rfl⟩
    · rintro ⟨r, rfl⟩
      by_cases h : (Toric.solved m).Kept (Toric.solved m) r
      · obtain ⟨i, e⟩ := (Toric.lists m m).mem h
        exact List.mem_append_left _ ((List.mem_ofFn ..).2 ⟨i, e⟩)
      · refine List.mem_append_right _ (List.mem_map.2 ⟨r, ?_, rfl⟩)
        rcases r with ⟨r, c⟩ | ⟨i, s⟩
        · simp only [Solved.Kept, Toric.solved, not_forall, not_not] at h; obtain ⟨-, -, rfl, rfl⟩ := h; simp
        · simp only [Solved.Kept, Toric.solved, not_forall, not_not] at h; obtain ⟨-, -, rfl, rfl⟩ := h; simp
  · rw [List.ofFn_succ, List.ofFn_succ, List.ofFn_zero, code_X, code_X]; simp only [Toric.rows, List.map_cons, List.map_nil, word_pauli]; rfl
  · rw [List.ofFn_succ, List.ofFn_succ, List.ofFn_zero, code_Z, code_Z]; simp only [Toric.rows, List.map_cons, List.map_nil, word_pauli]; rfl

/-- **The checks commute with everything**, so the program has its specification. -/
theorem commutes : ∀ d, (Toric.rows d).Commutes
  | 0 => ⟨fun _ h => (List.not_mem_nil h).elim, fun _ h => (List.not_mem_nil h).elim⟩
  | m + 1 => by
    have two (P Q : Pauli (qubits m)) (h : P.comm Q = true) : P.word.pauli.comm Q.word.pauli = true := by rwa [word_pauli, word_pauli]
    refine ⟨fun w h => ?_, fun w h v h' => ?_⟩
    · obtain ⟨r, -, rfl⟩ := List.mem_map.1 h; exact (congrArg Pauli.good (word_pauli (checkOf r))).trans (Solved.check_good _ _)
    · obtain ⟨r, -, rfl⟩ := List.mem_map.1 h
      rcases List.mem_append.1 h' with h' | h'
      · obtain ⟨r', -, rfl⟩ := List.mem_map.1 h'; exact two _ _ (Solved.check_comm _ _ _)
      · have h' : v ∈ [(opX (m := m) 0).word, (opX 1).word, (opZ 0).word, (opZ 1).word] := h'
        rcases List.mem_cons.1 h' with rfl | h'
        · exact two _ _ (Solved.check_logical _ _ _).1
        rcases List.mem_cons.1 h' with rfl | h'
        · exact two _ _ (Solved.check_logical _ _ _).1
        rcases List.mem_cons.1 h' with rfl | h'
        · exact two _ _ (Solved.check_logical _ _ _).2
        rw [List.mem_singleton.1 h']
        exact two _ _ (Solved.check_logical _ _ _).2
/-- **The program for every distance meets its specification.** -/
theorem program_meets (d : ℕ) : (Toric.rows d).checking.Meets (Toric.rows d).checked := Rows.checking_meets (commutes d)

/-! ## What the checks see -/

/-- The checks of the program as products, in the order in which they are measured -/
def S (m : ℕ) : List Product := (Toric.rows (m + 1)).S.map Word.factors
/-- X̄[0] and X̄[1] -/
def L (m : ℕ) : List Product := (Toric.rows (m + 1)).X.map Word.factors
/-- The edges of these qubits -/
def edges (T : Finset (Fin (qubits m))) : Finset (Edge m) := T.map (place m).toEmbedding
/-- The qubits of these edges -/
def back (E : Finset (Edge m)) : Finset (Fin (qubits m)) := E.map (place m).symm.toEmbedding
theorem back_edges (T : Finset (Fin (qubits m))) : back (edges T) = T := by ext q; simp [back, edges]
theorem edges_back (E : Finset (Edge m)) : edges (back E) = E := by ext q; simp [back, edges]

theorem one_or {p q : Prop} [Decidable p] [Decidable q] (h : ¬(p ∧ q)) : ((if p then 1 else 0) + if q then 1 else 0 : ZMod 2) ≠ 0 ↔ p ∨ q := by
  by_cases a : p <;> by_cases b : q <;> simp_all
theorem ring_at (one : (1 : Fin (m + 1)) ≠ 0) (r c : Fin (m + 1)) : Toric.ring m r c ≠ 0 ↔ c = r ∨ c = r + 1 :=
  one_or fun h => next_ne one r (h.2.symm.trans h.1)
/-- **The X check `c` has its X on the four edges of `star c`.** -/
theorem check_x (one : (1 : Fin (m + 1)) ≠ 0) (c : Fin (m + 1) × Fin (m + 1)) (q : Fin (qubits m)) : (checkOf (.inl c)).x q ≠ 0 ↔ place m q ∈ star c := by
  show checkX (Toric.ring m) (Toric.ring m) c.1 c.2 (place m q) ≠ 0 ↔ _
  rcases place m q with ⟨i, j⟩ | ⟨i, j⟩
  · rw [mem_star_left, checkX]; split_ifs with h
    · rw [ring_at one]; simp [h]
    · simp [h]
  · rw [mem_star_right, checkX]; split_ifs with h
    · rw [ring_at one, eq_sub_iff_add_eq, eq_comm (a := c.2), eq_comm (a := c.2)]; simp [h]
    · simp [h]
/-- X̄[k] has its X on the edges of `line k`. -/
theorem op_x (k : Fin 2) (q : Fin (qubits m)) : (opX k).x q ≠ 0 ↔ place m q ∈ line k := by
  show (Toric.solved m).wordX (Toric.solved m) _ (place m q) ≠ 0 ↔ _
  rcases place m q with ⟨i, j⟩ | ⟨i, j⟩ <;> fin_cases k <;> simp [Solved.wordX, onBits, onChecks, unit, Toric.solved, line, eq_comm]

/-- **Errors flip an operator** if an odd number of them is on its edges. -/
theorem turns_word {P : Pauli (qubits m)} {A : Finset (Edge m)} (h : ∀ q, P.x q ≠ 0 ↔ place m q ∈ A) (T : Finset (Fin (qubits m))) :
    OneLayer.turns T P.word.factors = decide (#(edges T ∩ A) % 2 = 1) := by
  rw [OneLayer.turns, places_word, word_pauli]
  have : edges T ∩ A = (T ∩ univ.filter fun q => P.x q ≠ 0).map (place m).toEmbedding := by
    ext e; simp only [edges, mem_inter, mem_map, mem_filter, mem_univ, true_and, h]
    constructor
    · rintro ⟨⟨q, hq, rfl⟩, k⟩; exact ⟨q, ⟨hq, k⟩, rfl⟩
    · rintro ⟨q, ⟨hq, k⟩, rfl⟩; exact ⟨⟨q, hq, rfl⟩, k⟩
  rw [this, card_map]
theorem turns_z (c : Fin (m + 1) × Fin (m + 1)) (T : Finset (Fin (qubits m))) : OneLayer.turns T (checkOf (.inr c)).word.factors = false := by
  rw [turns_word (A := ∅) fun q => by simp [checkOf, Solved.check]]; simp

/-- **Two sets of errors look the same to the program if and only if they have the same parity at each star.** -/
theorem seen_same (one : (1 : Fin (m + 1)) ≠ 0) (T U : Finset (Fin (qubits m))) :
    OneLayer.seen (S m) T = OneLayer.seen (S m) U ↔ ∀ c, #(edges T ∩ star c) % 2 = #(edges U ∩ star c) % 2 := by
  have bit : ∀ {x y : ℕ}, decide (x % 2 = 1) = decide (y % 2 = 1) ↔ x % 2 = y % 2 := fun {x y} => by rw [decide_eq_decide]; omega
  rw [seen_iff]
  constructor
  · intro h c
    have := h (checkOf (.inl c)).word.factors (List.mem_map.2 ⟨_, List.mem_map.2 ⟨.inl c, List.mem_append_left _ (List.mem_map.2 ⟨c, mem_pairs c, rfl⟩), rfl⟩, rfl⟩)
    rwa [turns_word (check_x one c), turns_word (check_x one c), bit] at this
  · intro h P hP
    obtain ⟨w, hw, rfl⟩ := List.mem_map.1 hP
    obtain ⟨r, -, rfl⟩ := List.mem_map.1 hw
    rcases r with c | c
    · exact (turns_word (check_x one c) T).trans ((bit.2 (h c)).trans (turns_word (check_x one c) U).symm)
    · exact (turns_z c T).trans (turns_z c U).symm

/-- **The event, on the edges of the torus** -/
theorem lost_missed (decoder : ℕ → Option ℕ) (T : Finset (Fin (qubits m))) :
    OneLayer.Lost (S m) (L m) decoder T ↔ Missed (fun E => decoder (OneLayer.seen (S m) (back E))) (edges T) := by
  rw [OneLayer.Lost, Missed]; simp only [back_edges]
  cases decoder (OneLayer.seen (S m) T) with
  | none => exact Iff.rfl
  | some c =>
    have at0 : OneLayer.turns T (opX (m := m) 0).word.factors = _ := turns_word (op_x 0) T
    have at1 : OneLayer.turns T (opX (m := m) 1).word.factors = _ := turns_word (op_x 1) T
    show (∃ k : Fin 2, OneLayer.turns T ([(opX (m := m) 0).word.factors, (opX 1).word.factors][k]) ≠ c.testBit k) ↔ ∃ k : Fin 2, _ ≠ c.testBit k
    rw [Fin.exists_fin_two, Fin.exists_fin_two]
    exact or_congr (by rw [← at0]; rfl) (by rw [← at1]; rfl)

/-- As `OneLayer.ends` needs them -/
theorem good (one : (1 : Fin (m + 1)) ≠ 0) : OneLayer.Good (qubits m) (S m) (L m) := by
  refine good_words (n := qubits m) (S := (Toric.rows (m + 1)).S) (X := (Toric.rows (m + 1)).X) (fun w h => ?_) (fun w h => ?_) (by simp [Toric.rows])
  · obtain ⟨r, -, rfl⟩ := List.mem_map.1 h
    have e : (checkOf r).word.pauli = checkOf r := word_pauli _
    rcases r with c | c
    · refine ⟨(place m).symm (.inl c), .inl ?_⟩
      rw [e, check_x one]; simp [star]
    · refine ⟨(place m).symm (.inl c), .inr ?_⟩
      rw [e]
      show checkZ (Toric.ring m) (Toric.ring m) c.1 c.2 (place m ((place m).symm (.inl c))) ≠ 0
      rw [Equiv.apply_symm_apply]; simp only [checkZ, if_true]; exact (ring_at one _ _).2 (.inl rfl)
  · have h : w ∈ [(opX (m := m) 0).word, (opX 1).word] := h
    rcases List.mem_cons.1 h with rfl | h
    · exact congrArg Pauli.z (word_pauli (opX (m := m) 0))
    · rw [List.mem_singleton.1 h]; exact congrArg Pauli.z (word_pauli (opX (m := m) 1))

/-- The same probability on the edges -/
theorem chance_edges (p : ℝ) (T : Finset (Fin (qubits m))) : chance (fun _ => p) univ (edges T) = chance (fun _ => p) univ T := by
  have : univ \ edges T = (univ \ T).map (place m).toEmbedding := by ext e; simp [edges]
  rw [Layers.Far.chance, Layers.Far.chance, this, prod_const, prod_const, prod_const, prod_const, card_map, edges, card_map]

/-! ## Both ends, for the program with noise -/

open Classical in
/-- From a sum over sets of edges to the statement about the final state -/
theorem ends_edges (one : (1 : Fin (m + 1)) ≠ 0) (decoder : ℕ → Option ℕ) {V : Values} (h0 : 0 ≤ V.number "p") (h1 : V.number "p" ≤ 1) {s : Sign} {q : ℝ}
    (value : s.Holds (∑ E ∈ univ.filter (Missed fun E => decoder (OneLayer.seen (S m) (back E))), chance (fun _ : Edge m => V.number "p") univ E) q) :
    OneLayer.model.Ends (List.range (qubits m)) (qubits m) (OneLayer.start (S m) (L m)) (OneLayer.given (S m)) (OneLayer.circuit (qubits m) (S m)) V (L m)
      ((OneLayer.asked (S m) (L m)).holds decoder) s q := by
  refine OneLayer.ends (good one) decoder h0 h1 (X := univ.filter (OneLayer.Lost (S m) (L m) decoder)) (fun T => by simp) ?_
  convert value using 1
  refine sum_bij' (fun T _ => edges T) (fun E _ => back E) (fun T h => ?_) (fun E h => ?_) (fun T _ => back_edges T) (fun E _ => edges_back E) fun T _ => (chance_edges _ T).symm
  · simpa [lost_missed] using h
  · simpa [lost_missed, edges_back] using h
end Torus
end LogicalQ
