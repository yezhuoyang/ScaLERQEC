import LogicalQ.FinalState
import LogicalQ.SetNoise
/-!
# One layer of errors, and then the checks, for any number of qubits

A circuit on `n` qubits: at first each qubit has a Z with the probability `p`, and then the checks `S` are measured.  Here `n` and `S` are open, so this page is about the circuit of a code for
every distance.  The checks `S` and the logical operators `L` have the value 1 at the beginning, and a decoder gets the results.

* `table_right`: an error on a qubit flips the result of a check if the two anticommute, and in the same way the value of a logical operator.
* `noise_right`: the circuit has the noise of the model.
* `ends`: **the final state**, by Born's rule: `ℙ[event]` is the sum of `p^|T|·(1 − p)^(n − |T|)` over the sets `T` of qubits for which the answer of the decoder is not what `T` flips.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.OneLayer
open ScalerCore ScalerCore.Clifford ScalerCore.Clifford.Frame Finset

/-! ## What is measured -/

/-- Each qubit has a Z with the probability `p`: the noise model of the text `PhaseFlip`. -/
def model : Model where
  name := "PhaseFlip"
  parameters := [(["p"], .number)]
  promises := [(.range (.name "p") (.div (.num 1 0) (.num 2 0))), .independent, .local, .pauli]
  lets := []
  rules := [
    ⟨.mark "round", [], none, [⟨.choice [([(.Z, "")], (.name "p"))] none, .there, ""⟩]⟩,
    ⟨.op [.all .joint], [], none, []⟩]

/-- The qubits, each alone -/
def each (n : ℕ) : List (List ℕ) := (List.range n).map ([·])
/-- **The circuit with noise**: a Z on each qubit with the probability `p`, and then all checks -/
def circuit (n : ℕ) (S : List Product) : List Noisy := .line (.mark "round" (each n)) :: .noise (.Z_ERROR (.name "p")) (each n) :: S.map fun P => .line (.op .MPP [P.map (·.qubit)])
/-- The operators in the lines `MPP` -/
def given (S : List Product) : List (List Op) := [] :: S.map fun P => [.measure false P]
/-- **At the beginning** all checks and all logical operators are 1. -/
def start (S L : List Product) : Start := (S ++ L).map (·, false)
/-- At least one of `k` comparisons is unequal. -/
def some (k : ℕ) : Asked.Event := (List.range (k - 1)).foldl (fun A j => .or A (.unequal (j + 1))) (.unequal 0)
/-- **What is asked**: the decoder gets the results of the checks, and `c` is its answer: `∃ k, L[k] ≠ (−1)^c[k]` -/
def asked (S L : List Product) : Asked where
  bits := (List.range S.length).map fun i => [S.length + L.length + i]
  parts := (List.range L.length).map fun j => ⟨[j], [], [j]⟩
  event := some L.length

theorem some_at {k : ℕ} (h : 0 < k) (u : ℕ → Bool) : (some k).at u = (List.range k).any u := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_lt h
  rw [Nat.zero_add, some, Nat.add_sub_cancel]
  induction k with
  | zero => simp [Asked.Event.at]
  | succ k ih =>
    have ih := ih (Nat.succ_pos _)
    rw [List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil, Asked.Event.at, ih, List.range_succ (n := k + 1), List.any_append]
    simp [Asked.Event.at]

/-! ## The steps, and what an error flips -/

variable {n : ℕ} {S L : List Product}

/-- The checks and the logical operators are on the qubits below `n`, each qubit at most once, and all of them commute. -/
structure Good (n : ℕ) (S L : List Product) : Prop where
  physical : ∀ P ∈ S ++ L, P.distinct ∧ ∀ a ∈ P, a.qubit < n
  some : ∀ P ∈ S, P ≠ []
  together : LogicalQ.Noise.together L = true
  logical : 0 < L.length

/-- What is done: nothing at the mark, and then one check after the other -/
def done (S : List Product) : List Step := {} :: S.map fun P => { first := [.measure false P] }

theorem steps_right : steps (given S) (clean (circuit n S)) = Option.some (done S) := by
  have rest : ∀ S : List Product, steps (S.map fun P => [Op.measure false P]) (clean (S.map fun P => .line (.op .MPP [P.map (·.qubit)]))) =
      Option.some (S.map fun P => { first := [Op.measure false P] }) := fun S => by
    induction S with
    | nil => rfl
    | cons P S ih => simp only [List.map_cons, clean, steps, ih]; simp [Line.step, isProduct]
  simp only [given, circuit, clean, steps, rest]; rfl

theorem ops_right : allOps (done S) = S.map (Op.measure false) := by
  have : ∀ S : List Product, allOps (S.map fun P => { first := [Op.measure false P] }) = S.map (Op.measure false) := fun S => by
    induction S with
    | nil => rfl
    | cons P S ih => simp only [allOps, List.map_cons, List.flatMap_cons] at ih ⊢; rw [ih]; rfl
  exact this S

/-- Measuring `Ps` with the errors `f`: a result is flipped if `f` anticommutes with the operator. -/
theorem run_measures (D : ℕ) : ∀ (Ps : List Product) (p : Pos) (f : Frame), run D (Ps.map (Op.measure false)) p f =
    { f with recs := fun m => f.recs m ^^ (decide (p.recs ≤ m) && (Ps.map (·.anti f)).getD (m - p.recs) false) }
  | [], p, f => by simp [run]
  | P :: Ps, p, f => by
    have same : ∀ Q : Product, Q.anti (step D (.measure false P) p f) = Q.anti f := fun Q => by
      simp only [step, Product.anti_xor]
      have : Q.anti (keep (P.anti f) (ofRec p.recs)) = false := by
        have zero : ∀ g : Frame, g.x = (fun _ => false) → g.z = (fun _ => false) → Q.anti g = false := fun g a b => by
          induction Q with
          | nil => rfl
          | cons c Q ih => simp only [Product.anti, List.foldr_cons] at ih ⊢; rw [ih, a, b]; simp
        cases P.anti f <;> exact zero _ rfl rfl
      rw [this, Bool.xor_false]
    rw [List.map_cons, run, run_measures D Ps]
    simp only [same, List.map_cons]
    have flip : step D (.measure false P) p f = { f with recs := fun m => f.recs m ^^ (decide (m = p.recs) && P.anti f) } := by
      simp only [step, keep, ofRec, Frame.xor_def, Frame.zero_def]
      cases P.anti f <;> simp [only]
    rw [flip]
    simp only [Op.next, Frame.mk.injEq, true_and, and_true]
    funext m
    by_cases e : m = p.recs
    · subst e; simp
    · by_cases h : p.recs + 1 ≤ m
      · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
        simp [show p.recs + 1 + k - p.recs = k + 1 by omega, show p.recs ≤ p.recs + 1 + k by omega, show p.recs + 1 + k ≠ p.recs by omega]
      · simp [h, e, show ¬ p.recs ≤ m by omega]

theorem run_detectors (D : ℕ) : ∀ (K : List (List ℕ)) (p : Pos) (f : Frame), run D (K.map .detector) p f =
    { f with out := fun i => f.out i ^^ (decide (p.dets ≤ i) && lookback p.recs (K.getD (i - p.dets) []) f.recs) }
  | [], p, f => by simp [run, lookback]
  | ks :: K, p, f => by
    have flip : step D (.detector ks) p f = { f with out := fun i => f.out i ^^ (decide (i = p.dets) && lookback p.recs ks f.recs) } := by
      simp only [step, keep, ofOut, Frame.xor_def, Frame.zero_def]
      cases lookback p.recs ks f.recs <;> simp [only]
    rw [List.map_cons, run, run_detectors D K, flip]
    simp only [Op.next, Frame.mk.injEq, true_and]
    funext i
    by_cases e : i = p.dets
    · subst e; simp
    · by_cases h : p.dets + 1 ≤ i
      · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
        simp [show p.dets + 1 + k - p.dets = k + 1 by omega, show p.dets ≤ p.dets + 1 + k by omega, show p.dets + 1 + k ≠ p.dets by omega]
      · simp [h, e, show ¬ p.dets ≤ i by omega]

theorem run_observables (D : ℕ) : ∀ (K : List (List ℕ)) (s : ℕ) (p : Pos) (f : Frame), run D ((K.zipIdx s).map fun x => .observable x.2 x.1 []) p f =
    { f with out := fun i => f.out i ^^ (decide (D + s ≤ i) && lookback p.recs (K.getD (i - (D + s)) []) f.recs) }
  | [], s, p, f => by simp [run, lookback]
  | ks :: K, s, p, f => by
    have flip : step D (.observable s ks []) p f = { f with out := fun i => f.out i ^^ (decide (i = D + s) && lookback p.recs ks f.recs) } := by
      simp only [step, keep, ofOut, Frame.xor_def, Frame.zero_def, Product.anti, List.foldr_nil, Bool.xor_false]
      cases lookback p.recs ks f.recs <;> simp [only]
    rw [List.zipIdx_cons, List.map_cons, run, run_observables D K, flip]
    simp only [Op.next, Frame.mk.injEq, true_and]
    funext i
    by_cases e : i = D + s
    · subst e; simp
    · by_cases h : D + (s + 1) ≤ i
      · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
        simp [show D + (s + 1) + k - (D + s) = k + 1 by omega, show D + s ≤ D + (s + 1) + k by omega, show D + (s + 1) + k ≠ D + s by omega]
      · simp [h, e, show ¬ D + s ≤ i by omega]

theorem after_pads : ∀ (l : Start) (p : Pos), after (l.map fun x => (.pad x.2 : Op)) p = { p with recs := p.recs + l.length }
  | [], p => rfl
  | x :: l, p => by
    show after (l.map fun x => (.pad x.2 : Op)) (Op.next (.pad x.2) p) = _
    rw [after_pads l]; simp only [Op.next, List.length_cons]; congr 1; omega

/-- How many results there are when the checks are measured -/
theorem base_right : (after ((start S L).map (fun x => (.pad x.2 : Op)) ++ allOps (done S))).recs = S.length + L.length + S.length := by
  rw [ops_right, after_append, after_pads, after_measures]; simp [start]

/-- **What the errors `f` flip**: the result of each check, and then each logical operator, if they anticommute. -/
theorem out_right (f : Frame) (h1 : f.recs = fun _ => false) (h2 : f.out = fun _ => false) (i : ℕ) :
    eff S.length (allOps (done S) ++ (asked S L).tail L (S.length + L.length + S.length)) (after ((start S L).map fun x => (.pad x.2 : Op))) i f =
      ((S ++ L).map (·.anti f)).getD i false := by
  set b := S.length + L.length with hb
  rw [ops_right, Asked.tail, ← List.append_assoc, ← List.map_append, after_pads, eff, run_append, run_measures, after_measures, asking, run_append, run_detectors,
    (detectors_branches 0 _ _ ⟨fun _ => false, fun _ => false, fun _ => 0⟩).2, run_observables]
  have r0 : ({} : Pos).recs + (start S L).length = b := by simp [start, hb]
  simp only [r0, h1, h2, Bool.false_xor, Nat.zero_le, decide_true, Bool.true_and, Nat.sub_zero, add_zero]
  have value : ∀ j < b, lookback (b + (S ++ L).length) [b + S.length + L.length - (b + j)] (fun m => decide (b ≤ m) && ((S ++ L).map (·.anti f)).getD (m - b) false) =
      ((S ++ L).map (·.anti f)).getD j false := fun j hj => by
    have e : b + (S ++ L).length - (b + S.length + L.length - (b + j)) = b + j := by simp [hb] at hj ⊢; omega
    simp only [lookback, List.foldr_cons, List.foldr_nil, Bool.xor_false, e]
    simp
  have h3 : (((asked S L).bits.map fun l => l.map (b + S.length + L.length - ·)).getD i []) = if i < S.length then [b + S.length + L.length - (b + i)] else [] := by
    split_ifs with h <;> simp [asked, h, hb]
  have h4 : (((asked S L).parts.map fun u => (u.operators.map (b + S.length + ·) ++ u.results).map (b + S.length + L.length - ·)).getD (i - S.length) []) =
      if i - S.length < L.length then [b + S.length + L.length - (b + (S.length + (i - S.length)))] else [] := by
    split_ifs with h <;> simp [asked, h, ← Nat.add_assoc]
  rw [h3, h4]
  by_cases h : i < S.length
  · rw [if_pos h, value i (by omega)]; simp [show ¬ S.length ≤ i by omega]
  · rw [if_neg h]
    by_cases h' : i - S.length < L.length
    · rw [if_pos h', value _ (by omega), show S.length + (i - S.length) = i by omega]; simp [lookback, show S.length ≤ i by omega]
    · rw [if_neg h']; simp [lookback, List.getD_eq_getElem?_getD, List.getElem?_eq_none (show ((S ++ L).map (·.anti f)).length ≤ i by simp; omega), -List.map_append]

/-! ## The table of errors -/

/-- The table: one error on each qubit -/
def table (n : ℕ) (mask : ℕ → ℕ) : List Fault := (List.range n).map fun q => ⟨[(mask q, .name "p")], (1, 1)⟩

theorem sources_right : sources (circuit n S) = (List.range n).map fun q => .fault ⟨1, false⟩ [q] (1, 1) [([.Z], .name "p")] := by
  have rest : ∀ (S : List Product) (i : ℕ), sources (S.map fun P => .line (.op .MPP [P.map (·.qubit)])) i = [] := fun S => by
    induction S with
    | nil => exact fun _ => rfl
    | cons P S ih => exact fun i => ih _
  simp only [circuit, sources, rest, Instruction.sources, each, List.map_map, List.append_nil]; rfl

theorem rows_right (l : List Seen) : ∀ (Q : List ℕ) (r : ℕ), rowsOf l 0 (Q.map fun q => .fault ⟨1, false⟩ [q] (1, 1) [([.Z], .name "p")]) r =
    Q.map fun q => ⟨[((l.getD 1 {}).before.z.get q, .name "p")], (1, 1)⟩
  | [], _ => rfl
  | q :: Q, r => by
    rw [List.map_cons, rowsOf, rows_right l Q, List.map_cons]
    simp [Source.seen, flipsOf, Seen.at]

theorem ideal_right (good : Good n S L) (b : ℕ) : ∀ op ∈ allOps (done S) ++ (asked S L).tail L b, op.isFault = false ∧ op.physical n := fun op hop => by
  rw [ops_right, Asked.tail, ← List.append_assoc, ← List.map_append, asking] at hop
  simp only [List.mem_append, List.mem_map] at hop
  rcases hop with ⟨P, hP, rfl⟩ | ⟨P, -, rfl⟩ | ⟨P, -, rfl⟩
  · exact ⟨rfl, good.physical P (List.mem_append.2 hP)⟩
  · exact ⟨rfl, trivial⟩
  · exact ⟨rfl, rfl⟩

/-- **The table of the circuit**: the Z on qubit `q` flips each check, and then each logical operator, that anticommutes with it. -/
theorem table_right (good : Good n S L) : ∃ mask : ℕ → ℕ, (asked S L).table n (start S L) (given S) (circuit n S) L = Option.some (table n mask) ∧
    ∀ q i, (mask q).testBit i = ((S ++ L).map (·.anti (ofZ q))).getD i false := by
  have ideal := ideal_right good (S.length + L.length + S.length)
  have right := (lookTo_right (n := n) (D := S.length) (tail := (asked S L).tail L (S.length + L.length + S.length)) (c := S.map fun P => { first := [.measure false P] })
    (fun op hop => (ideal op hop).1) (fun g a b hop => (ideal _ hop).2.2.2.1) 0 0 0 (after ((start S L).map fun x => (.pad x.2 : Op)))).1
  refine ⟨fun q => ((lookTo S.length ((asked S L).tail L (S.length + L.length + S.length)) (S.map fun P => { first := [.measure false P] })
    (after ((start S L).map fun x => (.pad x.2 : Op)))).headD {}).before.z.get q, ?_, fun q i => ?_⟩
  · unfold Asked.table
    rw [steps_right, Option.bind_some]
    simp only [base_right]
    rw [if_pos]
    · rw [sources_right, rows_right, table]
      congr 1
      refine List.map_congr_left fun q _ => ?_
      congr 4
      rw [show (asked S L).bits.length = S.length by simp [asked], done, lookTo]
      simp only [List.getD_cons_succ]
      cases S <;> rfl
    refine ⟨ideal, fun op hop => ?_, ?_, ?_, good.together, ?_, ?_⟩
    · rw [ops_right] at hop; obtain ⟨P, -, rfl⟩ := List.mem_map.1 hop; rfl
    · have := good.logical; simp only [start, List.length_map, List.length_append]; omega
    · simp [Asked.fits, asked]
    · rw [reports, sources_right, List.isEmpty_iff, List.filterMap_eq_nil_iff]
      simp only [List.mem_map]
      rintro _ ⟨q, -, rfl⟩; rfl
    · rw [sources_right]
      simp only [List.all_eq_true, List.mem_map, List.mem_range]
      rintro _ ⟨q, hq, rfl⟩; simp [Source.below, hq]
  · rw [right.z]; exact out_right _ rfl rfl i

/-- **Without errors nothing is flipped.** -/
theorem settled_right : (asked S L).settled (start S L) (done S) L = true := by
  have keep : ∀ Ps : List Product, (∀ P ∈ Ps, P ∈ S ++ L) → keeps (start S L) (Ps.map (Op.measure false)) = Option.some (List.replicate Ps.length false) := fun Ps => by
    induction Ps with
    | nil => exact fun _ => rfl
    | cons P Ps ih =>
      intro h
      have look : ∀ l : List Product, P ∈ l → (l.map (·, false)).lookup P = Option.some false := fun l => by
        induction l with
        | nil => simp
        | cons Q l ih =>
          intro m
          rw [List.map_cons, List.lookup_cons]
          split
          · rfl
          · rename_i ne; exact ih ((List.mem_cons.1 m).resolve_left fun e => by simp [e] at ne)
      rw [List.map_cons, keeps, start, look _ (h P List.mem_cons_self), Option.bind_some, ← start, ih fun Q hQ => h Q (List.mem_cons_of_mem _ hQ)]
      rfl
  unfold Asked.settled
  rw [ops_right, ← List.map_append, keep _ fun P hP => hP]
  simp only [← ops_right, base_right]
  have zero : (fun i => ((start S L).map (·.2) ++ List.replicate (S ++ L).length false).getD i false) = fun _ => false := by
    funext i
    rw [List.getD_eq_getElem?_getD]
    cases h : ((start S L).map (·.2) ++ List.replicate (S ++ L).length false)[i]? with
    | none => rfl
    | some b =>
      have := List.mem_of_getElem? h
      simp only [start, List.mem_append, List.mem_map, List.mem_replicate] at this
      rcases this with ⟨_, ⟨_, -, rfl⟩, rfl⟩ | ⟨-, rfl⟩ <;> rfl
  have none : ∀ l : List ℕ, xorOf l (fun _ => false) = false := fun l => by induction l <;> simp_all [xorOf]
  have zero' : ∀ b, (fun i => ((start S L).map (·.2) ++ List.replicate (S ++ L).length false).getD (b + i) false) = fun _ => false := fun b => funext fun i => congrFun zero (b + i)
  simp only [zero, zero', none]
  simp [Asked.fits, asked]

/-! ## The noise -/

theorem gather_each {α β : Type*} {f : α → Option (List β)} {g : α → List β} : ∀ l : List α, (∀ a ∈ l, f a = Option.some (g a)) → gather f l = Option.some (l.flatMap g)
  | [], _ => rfl
  | a :: l, h => by rw [gather, h a List.mem_cons_self, gather_each l fun b hb => h b (List.mem_cons_of_mem _ hb)]; rfl

/-- The places with noise: the mark, on each qubit, and then the checks -/
theorem placed_right : placed (List.range n) (clean (circuit n S)) = ((List.range n).map fun q => ⟨⟨[.mark "round"], [q]⟩, ⟨1, false⟩, ⟨1, false⟩, .result 0 0⟩) ++
    (S.zipIdx 1).map fun x => ⟨⟨[.op .MPP .whole], x.1.map (·.qubit)⟩, ⟨x.2, false⟩, ⟨x.2 + 1, false⟩, .result x.2 0⟩ := by
  have rest : ∀ (S : List Product) (step : List Line) (i : ℕ), placed (List.range n) (clean (S.map fun P => .line (.op .MPP [P.map (·.qubit)]))) step i =
      (S.zipIdx i).map fun x => ⟨⟨[.op .MPP .whole], x.1.map (·.qubit)⟩, ⟨x.2, false⟩, ⟨x.2 + 1, false⟩, .result x.2 0⟩ := fun S => by
    induction S with
    | nil => exact fun _ _ => rfl
    | cons P S ih => exact fun step i => congrArg _ (ih _ _)
  simp only [circuit, clean, placed, rest, Line.placed, each, List.map_map]; rfl

/-- **The noise is that of the model**, for every number of qubits and all checks. -/
theorem noise_right (good : Good n S L) : model.IsNoiseOf {} (List.range n) (circuit n S) := by
  have one (q : ℕ) (gap : Gap) (r : Bit) : gather (model.sourcesOf {} ⟨⟨[.mark "round"], [q]⟩, gap, gap, r⟩) [.mark "round"] = Option.some [.fault gap [q] (1, 1) [([.Z], .name "p")]] := rfl
  have check (qs : List ℕ) (h : qs ≠ []) (a b : Gap) (r : Bit) : gather (model.sourcesOf {} ⟨⟨[.op .MPP .whole], qs⟩, a, b, r⟩) [.op .MPP .whole] = Option.some [] := by
    obtain ⟨q, qs, rfl⟩ := List.exists_cons_of_ne_nil h
    rfl
  have sources : model.sources {} (placed (List.range n) (clean (circuit n S))) = Option.some (Noise.sources (circuit n S)) := by
    rw [placed_right, Model.sources, gather_each (g := fun s => match s.site.asks with | [.mark _] => [.fault s.after s.site.qubits (1, 1) [([.Z], .name "p")]] | _ => [])]
    · rw [sources_right, List.flatMap_append, List.flatMap_map, List.flatMap_map]
      simp only [Option.some.injEq]
      rw [show (S.zipIdx 1).flatMap _ = [] from List.flatMap_eq_nil_iff.2 fun _ _ => rfl, List.append_nil, List.map_eq_flatMap]
    · intro s hs
      rcases List.mem_append.1 hs with hs | hs <;> obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hs
      · exact one x _ _
      · have ne : x.1.map (·.qubit) ≠ [] := by
          have := good.some x.1 (List.fst_mem_of_mem_zipIdx hx)
          simpa using this
        simp only [ne, decide_false, Bool.false_or]
        exact check _ ne _ _ _
  refine ⟨⟨fun l hl => ?_, fun l hl => ?_, ?_⟩, fun V hV => ?_⟩
  · have : ∀ S : List Product, clean (S.map fun P => .line (.op .MPP [P.map (·.qubit)])) = S.map fun P => .op .MPP [P.map (·.qubit)] := fun S => by
      induction S with
      | nil => rfl
      | cons P S ih => exact congrArg _ ih
    simp only [circuit, clean, this, List.mem_cons, List.mem_map] at hl
    rcases hl with rfl | ⟨P, hP, rfl⟩
    · trivial
    · have := (good.physical P (List.mem_append_left _ hP)).1
      simpa [Line.Apart, Product.distinct] using this
  · simp only [circuit, List.mem_cons, List.mem_map] at hl
    rcases hl with rfl | rfl | ⟨P, hP, rfl⟩ <;> trivial
  · rw [sources_right, List.filterMap_map, List.filterMap_eq_nil_iff.2 fun q _ => by rfl]; exact List.nodup_nil
  · obtain ⟨accepts, law⟩ := Model.sources_right hV sources
    exact ⟨accepts, fun results => by rw [← law results, stim_eq]⟩

/-! ## The final state -/

/-- The qubits on which a Z flips the value of `P`: those where `P` has an X or a Y -/
def places (n : ℕ) (P : Product) : Finset (Fin n) := univ.filter fun q => P.anti (ofZ q) = true
/-- Do errors on the qubits `T` flip the value of `P`? -/
def turns (T : Finset (Fin n)) (P : Product) : Bool := decide (#(T ∩ places n P) % 2 = 1)
/-- **What the decoder gets**: the bit number `i` says whether the check number `i` is flipped. -/
def seen (S : List Product) (T : Finset (Fin n)) : ℕ := Nat.ofBits fun i : Fin S.length => turns T S[i]
/-- **The event**, for the errors on the qubits `T`: the decoder has no answer, or for one of the logical operators its answer is not what `T` flips. -/
def Lost (S L : List Product) (decoder : ℕ → Option ℕ) (T : Finset (Fin n)) : Prop :=
  match decoder (seen S T) with
  | none => True
  | Option.some c => ∃ k : Fin L.length, turns T L[k] ≠ c.testBit k

theorem one_more (k : ℕ) : decide (k % 2 = 1) = !decide ((k + 1) % 2 = 1) := by
  rcases Nat.mod_two_eq_zero_or_one k with e | e <;> simp [e, Nat.add_mod]

theorem flipsAt_bit (i : ℕ) : ∀ {V : List ℕ} {x : ℕ → Bool}, (flipsAt V x).testBit i = decide (#(univ.filter fun q : Fin V.length => x q = true ∧ V[q].testBit i = true) % 2 = 1)
  | [], x => by simp [flipsAt]
  | v :: V, x => by
    have card := Fin.card_filter_univ_succ fun q : Fin (V.length + 1) => x q = true ∧ (v :: V)[q].testBit i = true
    simp only [Fin.val_zero, Fin.val_succ, Fin.getElem_fin, List.getElem_cons_zero, List.getElem_cons_succ] at card
    rw [flipsAt, Nat.testBit_xor, flipsAt_bit i, show #(univ.filter fun q : Fin (v :: V).length => x q = true ∧ (v :: V)[q].testBit i = true) = _ from card]
    simp only [Fin.getElem_fin]
    cases x 0 <;> cases h : v.testBit i <;> simp [h]
    all_goals first | (convert one_more _; done) | (convert Iff.rfl; done)

theorem happened_bit {V : List ℕ} {N : ℕ} (hV : V.length = N) (T A : Finset (Fin N)) (i : ℕ) (hA : ∀ q : Fin N, q ∈ A ↔ (V.getD q 0).testBit i = true) :
    (happenedAt V T).flips.testBit i = decide (#(T ∩ A) % 2 = 1) := by
  subst hV
  rw [happenedAt, chosen_flips, flipsAt_bit]
  congr 3
  refine congrArg card (ext fun q => ?_)
  simp [isIn_fin, hA]

/-- The event of the assertion, for the outputs `w` that the errors `T` flip -/
theorem lost_iff (decoder : ℕ → Option ℕ) (some : 0 < L.length) (T : Finset (Fin n)) (w : ℕ) (checks : ∀ i : Fin S.length, w.testBit i = turns T S[i])
    (logical : ∀ k : Fin L.length, w.testBit (S.length + k) = turns T L[k]) : (asked S L).of decoder w = true ↔ Lost S L decoder T := by
  have b1 : (asked S L).bits.length = S.length := by simp [asked]
  have e : w % 2 ^ S.length = seen S T := Nat.eq_of_testBit_eq fun i => by
    rw [Nat.testBit_mod_two_pow, seen, Nat.testBit_ofBits]
    by_cases h : i < S.length
    · simpa [h] using checks ⟨i, h⟩
    · simp [h]
  rw [Asked.of, b1, e, Lost, Asked.at, show (asked S L).event = OneLayer.some L.length from rfl, some_at some, List.any_eq_true]
  have part : ∀ k < L.length, (asked S L).parts[k]? = Option.some ⟨[k], [], [k]⟩ := fun k hk => by simp [asked, hk]
  cases decoder (seen S T) with
  | none => exact iff_of_true ⟨0, List.mem_range.2 some, by rw [part 0 some]; rfl⟩ trivial
  | some c =>
    constructor
    · rintro ⟨k, hk, h⟩
      have hk := List.mem_range.1 hk
      refine ⟨⟨k, hk⟩, ?_⟩
      rw [part k hk] at h
      simpa [Unequal.at, xorOf, Nat.testBit_div_two_pow, Nat.add_comm k, logical ⟨k, hk⟩] using h
    · rintro ⟨k, h⟩
      refine ⟨k, List.mem_range.2 k.2, ?_⟩
      rw [part k k.2]
      simpa [Unequal.at, xorOf, Nat.testBit_div_two_pow, Nat.add_comm (k : ℕ), logical k] using h

/-- **By Born's rule**: for each state with these values, the probability of the event is the sum over all sets `T` of errors for which it happens. -/
theorem ends (good : Good n S L) (decoder : ℕ → Option ℕ) {V : Values} (h0 : 0 ≤ V.number "p") (h1 : V.number "p" ≤ 1) {X : Finset (Finset (Fin n))}
    (is : ∀ T, T ∈ X ↔ Lost S L decoder T) {s : Sign} {q : ℝ} (value : s.Holds (∑ T ∈ X, Layers.Far.chance (fun _ : Fin n => V.number "p") univ T) q) :
    model.Ends (List.range n) n (start S L) (given S) (circuit n S) V L ((asked S L).holds decoder) s q := by
  obtain ⟨mask, table, bits⟩ := table_right good
  set p := V.number "p" with hp
  have b1 : (asked S L).bits.length = S.length := by simp [asked]
  have b2 : (asked S L).parts.length = L.length := by simp [asked]
  have low : ∀ q, mask q < 2 ^ (S.length + L.length) := fun q => Nat.lt_pow_two_of_testBit _ fun i hi => by
    rw [bits, List.getD_eq_getElem?_getD, List.getElem?_eq_none (by simpa using hi)]; rfl
  have hV : ({} : Data).Fits V := ⟨fun _ h => absurd h List.not_mem_nil, fun _ h => absurd h List.not_mem_nil⟩
  set M := (List.range n).map mask with hM
  have hN : M.length = n := by simp [hM]
  refine Model.ends_sum (noise_right good) table (fun c hc => ?_) (fun r hr x hx => ?_) decoder hV (fun r hr => ?_) ?_
  · obtain rfl := Option.some.inj (steps_right.symm.trans hc)
    exact Asked.quiet settled_right n
  · obtain ⟨q, -, rfl⟩ := List.mem_map.1 hr
    obtain rfl := List.mem_singleton.1 hx
    rw [b1, b2]; exact low q
  · obtain ⟨q, -, rfl⟩ := List.mem_map.1 hr
    have : (Rate.name "p").at (model.values V) = p := rfl
    simp [Fault.Fine, this, h0, h1]
  · refine (congrArg (s.Holds · q) ?_).mpr value
    have rows : (OneLayer.table n mask).map (Fault.row (model.values V)) = (single M).map fun l => (1 - (1 : ℕ) * p, l.map fun w => (w, p)) := by
      have : (Rate.name "p").at (model.values V) = p := rfl
      simp [OneLayer.table, single, hM, Fault.row, this, Function.comp_def]
    rw [rows, sum_event _ _ (N := (asked S L).bits.length + (asked S L).parts.length) (fun l hl v hv => ?_)]
    · have size : ∀ l ∈ single M, l.length = 1 := fun l hl => by obtain ⟨v, -, rfl⟩ := List.mem_map.1 hl; rfl
      have all := prob_same (u := p) size fun c => (asked S L).of decoder c.2 = true
      rw [← own_same, prob_congr (B := fun T => Lost S L decoder (placesIn n T)) fun T hT => ?_, prob_sets hN _ X is] at all
      · rw [all]; exact congrArg List.sum (List.map_congr_left fun c _ => by split_ifs <;> simp)
      · have hT := possible_own.1 hT
        have bit : ∀ i, T.flips.testBit i = decide (#(placesIn n T ∩ univ.filter fun q : Fin n => (mask q).testBit i = true) % 2 = 1) := fun i => by
          conv_lhs => rw [← happenedAt_placesIn hN hT]
          exact happened_bit hN _ _ i fun q => by simp [hM]
        have same : ∀ (i : ℕ) (P : Product), (S ++ L)[i]? = Option.some P → T.flips.testBit i = turns (placesIn n T) P := fun i P h => by
          rw [bit, turns, places]
          simp only [bits, List.getD_eq_getElem?_getD, List.getElem?_map, h, Option.map_some, Option.getD_some]
        refine lost_iff decoder good.logical _ _ (fun i => same _ _ ?_) fun k => same _ _ ?_
        · rw [List.getElem?_append_left i.2]; simp
        · rw [List.getElem?_append_right (Nat.le_add_right _ _), Nat.add_sub_cancel_left]; simp
    · obtain ⟨v, hv', rfl⟩ := List.mem_map.1 hl
      obtain rfl := List.mem_singleton.1 hv
      obtain ⟨q, -, rfl⟩ := List.mem_map.1 hv'
      rw [b1, b2]; exact low q
end LogicalQ.Noise.OneLayer
