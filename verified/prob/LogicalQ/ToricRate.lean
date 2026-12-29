import LogicalQ.ToricEvery
import LogicalQ.NoiseText
/-!
# The rate of the toric code for every distance

The two theorems at the end of this file are for all `d ≥ 2`, and their statements and derivations are printed there as people read them.

* `every_decoder`: `ℙ[E] ≥ 1 − ((1 + (1 − 2·F)ᵈ)/2)²`, whatever the decoder does with the results of the checks
* `smallest_set`: `ℙ[E] ≤ 2·d/3·tᵈ/(1 − t)` with `t = 6·√(p·(1 − p))`, for each decoder that answers with a smallest set of errors
* `to_zero`: for `p ≤ 0.0285` the second one goes to 0 when `d` grows, so this `p` is below the threshold.
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Finset Layers.Far Noise ScalerCore.Clifford

/-! ## Decoders that answer with a smallest set, for every code -/

namespace Noise.OneLayer
variable {n : ℕ}
/-- **`c = L(C)`, where `C` is a smallest set of errors with `∂C = s`**: this is so for each `s` that some errors flip.  Which one of several smallest sets it is, is not said. -/
def Smallest (n : ℕ) (S L : List Product) (D : ℕ → Option ℕ) : Prop := ∀ T : Finset (Fin n), ∃ C : Finset (Fin n), seen S C = seen S T ∧ (∀ U : Finset (Fin n), seen S U = seen S T → #C ≤ #U) ∧
  ∃ c, D (seen S T) = Option.some c ∧ ∀ k : Fin L.length, turns C L[k] = c.testBit k
open Classical in
/-- **There is such a decoder**, for every code. -/
theorem exists_smallest (S L : List Product) : ∃ D, Smallest n S L D := by
  have least (T : Finset (Fin n)) : ∃ C : Finset (Fin n), seen S C = seen S T ∧ ∀ U : Finset (Fin n), seen S U = seen S T → #C ≤ #U := by
    obtain ⟨C, h, min⟩ := exists_min_image (univ.filter fun U : Finset (Fin n) => seen S U = seen S T) card ⟨T, by simp⟩
    exact ⟨C, (mem_filter.1 h).2, fun U hU => min U (mem_filter.2 ⟨mem_univ _, hU⟩)⟩
  choose C same min using least
  refine ⟨fun s => if h : ∃ T : Finset (Fin n), seen S T = s then Option.some (Nat.ofBits fun k : Fin L.length => turns (C h.choose) L[k]) else none, fun T => ?_⟩
  have h : ∃ U : Finset (Fin n), seen S U = seen S T := ⟨T, rfl⟩
  exact ⟨C h.choose, (same _).trans h.choose_spec, fun U hU => min _ U (hU.trans h.choose_spec.symm), _, dif_pos h, fun k => by rw [Nat.testBit_ofBits_lt _ _ k.isLt]⟩
end Noise.OneLayer

namespace Torus
variable {m : ℕ}

/-! ## The statement about the final state -/

/-- The checks of the toric code with the distance `d`, and its operators X̄[0] and X̄[1], as products -/
def checks (d : ℕ) : List Product := (Toric.rows d).S.map Word.factors
def operators (d : ℕ) : List Product := (Toric.rows d).X.map Word.factors
/-- **`{ q : Toric(d), X̄[0](q) = X̄[1](q) = 1 }  q, s ← ToricChecks(q) ∥ PhaseFlip(p) ; c ← D(s)  { ℙ[ ∃ i, X̄[i](q) ≠ (−1)^c[i] ] ⋈ r }`** -/
def Rate (d : ℕ) (V : Values) (D : ℕ → Option ℕ) (s : Sign) (r : ℝ) : Prop :=
  OneLayer.model.Ends (List.range (Toric.rows d).k) (Toric.rows d).k (OneLayer.start (checks d) (operators d)) (OneLayer.given (checks d))
    (OneLayer.circuit (Toric.rows d).k (checks d)) V (operators d) ((OneLayer.asked (checks d) (operators d)).holds D) s r
/-- The decoders with a smallest set, for this code -/
def Smallest (d : ℕ) (D : ℕ → Option ℕ) : Prop := OneLayer.Smallest (Toric.rows d).k (checks d) (operators d) D

theorem one_ne (h : 1 ≤ m) : (1 : Fin (m + 1)) ≠ 0 := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le' h
  exact fun e => absurd (congrArg Fin.val e) (by simp)
/-- **The noise in this statement is that of the model**, and the circuit is the program: first nothing, then its measurements. -/
theorem layers (d : ℕ) (h : 2 ≤ d) : (Toric.code d).Is d ∧ (Toric.code d).Weight 4 ∧ (Toric.rows d).checking.Meets (Toric.rows d).checked ∧
    (∃ t, (Toric.rows d).checking.circuit.ops [] 0 = some ((OneLayer.given (checks d)).flatten, t, (checks d).length)) ∧
    OneLayer.model.IsNoiseOf {} (List.range (Toric.rows d).k) (OneLayer.circuit (Toric.rows d).k (checks d)) := by
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le' (show 1 ≤ d by omega)
  have g := good (one_ne (m := m) (by omega))
  refine ⟨Toric.valid _ (by omega), Toric.weight _, program_meets _, ?_, OneLayer.noise_right g⟩
  have plain : ∀ w ∈ (Toric.rows (m + 1)).S, w.factors ≠ [] ∧ w.minus = some false := fun w hw => ?_
  · obtain ⟨t, h⟩ := measured_ops plain [] 0
    refine ⟨t, h.trans ?_⟩
    simp only [OneLayer.given, List.flatten_cons, List.nil_append, checks, List.length_map, Nat.zero_add]
    congr 3
    rw [List.map_map]; rw [← List.flatMap_def]; exact List.map_eq_flatMap
  · refine ⟨g.some _ (List.mem_map_of_mem hw), ?_⟩
    obtain ⟨r, -, rfl⟩ := List.mem_map.1 hw
    refine Word.minus_of (w := (checkOf r).word) ?_ ?_
    · rcases r with r | r <;> rfl
    · rw [word_pauli]; rcases r with r | r
      · exact .inr rfl
      · exact .inl rfl

/-! ## Both ends -/

/-- **The lower end, for every distance and every decoder** -/
theorem every_decoder {d : ℕ} (hd : 2 ≤ d) (D : ℕ → Option ℕ) {V : Values} (h0 : 0 ≤ V.number "p") (h1 : V.number "p" ≤ 1 / 2) :
    Rate d V D .ge (1 - ((1 + (1 - 2 * most (V.number "p") d) ^ d) / 2) ^ 2) := by
  classical
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le' (show 1 ≤ d by omega)
  have one := one_ne (m := m) (by omega)
  refine ends_edges one D h0 (h1.trans (by norm_num)) (lost_every one h0 h1 (answer := fun E => D (OneLayer.seen (S m) (back E))) (fun E E' h => ?_) fun E h => mem_filter.2 ⟨mem_univ _, h⟩)
  exact congrArg D ((seen_same one _ _).2 (by simpa only [edges_back] using h))

/-- **What such a decoder does, on the edges of the torus** -/
theorem on_edges (one : (1 : Fin (m + 1)) ≠ 0) {D : ℕ → Option ℕ} (h : Smallest (m + 1) D) (E : Finset (Edge m)) :
    ∃ C : Finset (Edge m), (∀ c, #(C ∩ star c) % 2 = #(E ∩ star c) % 2) ∧ (∀ U : Finset (Edge m), (∀ c, #(U ∩ star c) % 2 = #(E ∩ star c) % 2) → #C ≤ #U) ∧
      ∃ c, D (OneLayer.seen (S m) (back E)) = some c ∧ ∀ k : Fin 2, decide (#(C ∩ line k) % 2 = 1) = c.testBit k := by
  obtain ⟨C, same, least, c, answer, is⟩ := h (back E)
  refine ⟨edges C, ?_, fun U hU => ?_, c, answer, ?_⟩
  · have := (seen_same one C (back E)).1 same; simpa only [edges_back] using this
  · have := least (back U) ((seen_same one _ _).2 (by simpa only [edges_back] using hU))
    have e : #(edges C) = #C := card_map _
    have e' : #(back U) = #U := card_map _
    exact e.le.trans (this.trans e'.le)
  · have at0 : OneLayer.turns C (opX (m := m) 0).word.factors = _ := turns_word (op_x 0) C
    have at1 : OneLayer.turns C (opX (m := m) 1).word.factors = _ := turns_word (op_x 1) C
    rw [Fin.forall_fin_two]
    exact ⟨at0.symm.trans (is ⟨0, by simp [operators, Toric.rows]⟩), at1.symm.trans (is ⟨1, by simp [operators, Toric.rows]⟩)⟩

/-- **The upper end, for every distance and every decoder of a smallest set** -/
theorem smallest_set {d : ℕ} (hd : 2 ≤ d) {D : ℕ → Option ℕ} (smallest : Smallest d D) {V : Values} (h0 : 0 ≤ V.number "p") (h1 : V.number "p" ≤ 1 / 2)
    (small : 6 * √(V.number "p" * (1 - V.number "p")) < 1) :
    Rate d V D .le (2 * d / 3 * (6 * √(V.number "p" * (1 - V.number "p"))) ^ d / (1 - 6 * √(V.number "p" * (1 - V.number "p")))) := by
  classical
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le' (show 1 ≤ d by omega)
  have one := one_ne (m := m) (by omega)
  refine ends_edges one D h0 (h1.trans (by norm_num)) ((lost_smallest one h0 h1 small fun E hE => ?_).trans (le_of_eq (by push_cast; ring)))
  obtain ⟨C, same, least, c, answer, is⟩ := on_edges one smallest E
  have missed := (mem_filter.1 hE).2
  simp only [Missed, answer] at missed
  obtain ⟨k, ne⟩ := missed
  refine ⟨C, same, least, k, fun e => ne ?_⟩
  rw [← is k, e]

/-! ## The threshold -/

/-- `t < 1` for `p ≤ 0.0285` -/
theorem below {p : ℝ} (h1 : p ≤ 0.0285) : 6 * √(p * (1 - p)) < 1 := by
  have : √(p * (1 - p)) < 1 / 6 := (Real.sqrt_lt' (by norm_num)).2 (by nlinarith)
  linarith
/-- **The upper end goes to 0** when the distance grows, for every such `t`. -/
theorem goes_to_zero {t : ℝ} (h0 : 0 ≤ t) (h1 : t < 1) : Filter.Tendsto (fun d : ℕ => 2 * (d : ℝ) / 3 * t ^ d / (1 - t)) Filter.atTop (nhds 0) := by
  have := (tendsto_self_mul_const_pow_of_lt_one h0 h1).const_mul (2 / 3 / (1 - t))
  rw [mul_zero] at this
  exact this.congr fun d => by ring
/-- **Below the threshold**: for each `p ≤ 0.0285` and each `ε > 0` there is a distance from which on the rate is at most `ε`, for every decoder of a smallest set. -/
theorem to_zero {V : Values} (h0 : 0 ≤ V.number "p") (h1 : V.number "p" ≤ 0.0285) {ε : ℝ} (pos : 0 < ε) :
    ∃ d₀, ∀ d ≥ d₀, ∀ D, Smallest d D → Rate d V D .le ε := by
  have small := below h1
  obtain ⟨d₀, h⟩ := Filter.eventually_atTop.1 ((goes_to_zero (by positivity) small).eventually (gt_mem_nhds pos))
  refine ⟨max d₀ 2, fun d hd D smallest => ?_⟩
  obtain ⟨c, steps, together, is⟩ := smallest_set ((le_max_right _ _).trans hd) smallest h0 (h1.trans (by norm_num)) small
  exact ⟨c, steps, together, fun ψ hψ results => (is ψ hψ results).trans (h d ((le_max_left _ _).trans hd)).le⟩
end Torus
end LogicalQ
