import DecoderProof.Certain
import DecoderProof.Corrected
import DecoderProof.Answered
/-!
# Invariants that speak of every set of edges

A derivation may speak of a set `T` of edges that no program can read: `T[e]` is 1 if the edge `e` is in it.  If nothing is said about `T`, it is any
set, and what the derivation shows is true for all sets at once (`does_all`).  So

* `every`: what each answer is, for every syndrome.  With `weight(x) ≤ weight(T)` for each `T` that has the syndrome, the correction `x` is lightest;
* `sure`: if `T` has happened, no check fails, and so there is an answer.

Both are about the program that runs, for every graph whose tables fit into the memory.
-/
namespace DecoderProof.IR.Named
open Plan
variable {M : Plan} {B : Board} {turns : Nat} {p : Stmt}

/-! ## What is known about a graph if its tables fit into the memory -/

/-- The tables of the graph fit into the memory. -/
theorem Fine.of [good : B.Good] (first : M.arrays[0]? = some (true, .detectors)) (sized : (tabled M B turns p).sized = true) : Fine M B := by
  simp only [Tabled.sized, Bool.and_eq_true, decide_eq_true_eq] at sized
  have length := memory_length (M := M) (B := B) (turns := turns) (s := 0)
  rw [memory, List.length_append, show (Tabled.split B.detectors 0).length = (B.detectors + 31) / 32 by simp [Tabled.split]] at length
  have : (tables M B turns).length + (B.detectors + 31) / 32 ≤ 1073741824 := sized.1.1.2
  exact ⟨first, good.inside, by unfold IR.size; omega⟩

/-- A number of the text is a word. -/
theorem size_word [B.Good] (first : M.arrays[0]? = some (true, .detectors)) (sized : (tabled M B turns p).sized = true) {e : Size}
    (h : .size e ∈ M.keys) : e.val B < IR.size := by
  have cell := (laid (turns := turns) (s := 0) (Fine.of first sized)).size e h
  simp only [Tabled.sized, Bool.and_eq_true, decide_eq_true_eq] at sized
  have all := List.all_eq_true.1 sized.1.2
  rw [← cell]
  show (tables M B turns ++ _).getD _ 0 < _
  rw [List.getD_eq_getElem?_getD]
  cases eq : (tables M B turns ++ Tabled.split B.detectors 0)[M.cell (.size e)]? with
  | none => decide
  | some w =>
    rcases List.mem_append.1 (List.mem_of_getElem? eq) with i | i
    · exact of_decide_eq_true (all w i)
    · obtain ⟨k, _, rfl⟩ := List.mem_map.1 i; exact Nat.mod_lt _ (by decide)

/-- The weights of the edges are words, if they are in the memory. -/
theorem weight_word [B.Good] (first : M.arrays[0]? = some (true, .detectors)) (sized : (tabled M B turns p).sized = true) (h : .weight ∈ M.keys) (i : Nat) :
    B.weight i < IR.size := by
  by_cases l : i < B.graph.length
  · have cell := ((laid (turns := turns) (s := 0) (Fine.of first sized)).weight h i l).2.2
    simp only [Tabled.sized, Bool.and_eq_true, decide_eq_true_eq] at sized
    have all := List.all_eq_true.1 sized.1.2
    rw [← cell]
    generalize ((memory M B turns 0).getD (M.cell .weight) 0) + i = at_
    show (tables M B turns ++ _).getD _ 0 < _
    rw [List.getD_eq_getElem?_getD]
    cases eq : (tables M B turns ++ Tabled.split B.detectors 0)[at_]? with
    | none => decide
    | some w =>
      rcases List.mem_append.1 (List.mem_of_getElem? eq) with i | i
      · exact of_decide_eq_true (all w i)
      · obtain ⟨k, _, rfl⟩ := List.mem_map.1 i; exact Nat.mod_lt _ (by decide)
  · show ((B.graph[i]?).map Edge.w).getD 0 < _
    rw [List.getElem?_eq_none (Nat.not_lt.1 l)]; decide

/-- An array fits into the memory. -/
theorem array_fits [B.Good] (first : M.arrays[0]? = some (true, .detectors)) (sized : (tabled M B turns p).sized = true) {a : Nat} {b : Bool} {e : Size}
    (eq : M.arrays[a]? = some (b, e)) (h : .of a ∈ M.keys) : words B b e < 1073741824 := by
  have ⟨before, after⟩ := (laid (turns := turns) (s := 0) (Fine.of first sized)).after a b e eq h
  have := List.length_pos_of_mem h
  simp only [Tabled.sized, Bool.and_eq_true, decide_eq_true_eq] at sized
  have length : (memory M B turns 0).length = (tables M B turns).length + (B.detectors + 31) / 32 := by
    rw [memory, List.length_append]; simp [Tabled.split]
  have : (tables M B turns).length + (B.detectors + 31) / 32 ≤ 1073741824 := sized.1.1.2
  omega

private theorem of_some {α : Type} {b : Bool} {o : Option α} {y : α} (h : (if b then o else none) = some y) : b = true ∧ o = some y := by
  cases b with
  | true => exact ⟨rfl, h⟩
  | false => cases h

/-- The ends of the loops are words. -/
theorem fits_of (h : ∀ e, .size e ∈ M.keys → e.val B < IR.size) : ∀ {P : Cmd} {K K' : Known}, P.ranged M K = some K' → P.fits B := by
  intro P
  induction P with
  | seq p q hp hq =>
    intro K K' r
    obtain ⟨_, a, b⟩ := Option.bind_eq_some_iff.1 (show (p.ranged M K).bind _ = some K' from r)
    exact ⟨hp a, hq b⟩
  | ite c p q hp hq =>
    intro K K' r
    obtain ⟨_, a, b⟩ := Option.bind_eq_some_iff.1 (of_some (show (if _ then _ else _) = some K' from r)).2
    obtain ⟨_, b, _⟩ := Option.bind_eq_some_iff.1 b
    exact ⟨hp a, hq b⟩
  | loop c p hp =>
    intro K K' r
    obtain ⟨ci, r⟩ := of_some (show (if c.inside M (without K p.writes) = true then _ else _) = some K' from r)
    obtain ⟨_, a, _⟩ := Option.bind_eq_some_iff.1 r
    refine ⟨fun i n e => ?_, hp a⟩
    unfold Val.range at e
    split at e
    · cases e
      simp only [Val.inside, Bool.true_and] at ci
      exact h _ (List.contains_iff_mem.1 ci)
    · split at e <;> cases e; assumption
    · cases e
  | each y z x near i p hp =>
    intro K K' r
    obtain ⟨_, r⟩ := of_some (show (if (M.keys.contains (.list near) && i.inside M K && i.under K (.rows near)) = true then _ else _) = some K' from r)
    obtain ⟨_, a, _⟩ := Option.bind_eq_some_iff.1 r
    exact hp a
  | _ => exact fun _ => trivial

/-! ## Promises from a derivation about any set of edges -/

variable {P : Proof} {l : List Name} {Q : Nat → Choice → State → Prop}

/-- **What each answer is.**  `Q s T` holds at the end, for each set `T`, and the state at the end is the same one for all of them. -/
theorem every_set [good : B.Good] (c : Compiles M P.cmd 0 p) (framed : P.framed (some l) = true) (about : ∀ s T, About (some l) (Q s T))
    (h : ∀ s < 2 ^ B.detectors, ∀ T, P.duties B false (given s T 0) (Q s T) ∧ P.before B false (given s T 0) (Q s T) (start s))
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    (tabled M B turns p).promising.Every B.detectors fun s o => ∃ τ : State, τ.var 0 = o ∧ ∀ T, Q s T τ :=
  every c good.inside sound sized (good := fun s o => ∃ τ : State, τ.var 0 = o ∧ ∀ T, Q s T τ) fun s small =>
    wlp_mono (p := P.cmd) (fun τ q => ⟨τ.still, rfl, q⟩) (does_wlp (sure := false) (σ := start s) (does_all (sure := false) (some := ⟨fun _ => false⟩) fun T =>
      Proof.does (sure := false) (about s T) framed (fun h => nomatch h) (h s small T).1 (h s small T).2))

/-- **There is an answer**, if `T` has happened and no check fails then. -/
theorem sure_set [good : B.Good] (c : Compiles M P.cmd 0 p) (framed : P.framed (some l) = true) (certain : P.certain = true)
    {n : Size} (turning : P.cmd.turning = some n) (enough : n.val B ≤ turns) {T : Choice} {s : Nat} (about : About (some l) (Q s T))
    (h : P.duties B true (given s T 0) (Q s T) ∧ P.before B true (given s T 0) (Q s T) (start s))
    (sound : (tabled M B turns p).sound = true) (sized : (tabled M B turns p).sized = true) :
    ∃ o, (tabled M B turns p).promising.Answers s () o ∧ ∃ τ : State, τ.var 0 = o ∧ Q s T τ := by
  obtain ⟨_, ranged⟩ := Option.isSome_iff_exists.1 c.ranged
  have fits := fits_of (fun _ => size_word c.first sized) ranged
  refine answers (good := fun o => ∃ τ : State, τ.var 0 = o ∧ Q s T τ) c good.inside sound sized ?_
  exact wlp_mono (p := P.cmd) (fun τ q => ⟨τ.still, rfl, q.1⟩) (turns_enough (σ := start s turns) (left := 0) turning fits
    (Proof.does about framed (fun _ => certain) h.1 h.2) (by rw [Nat.zero_add]; exact enough))

end DecoderProof.IR.Named
