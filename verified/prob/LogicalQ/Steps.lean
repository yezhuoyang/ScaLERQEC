import LogicalQ.Experiment
import LogicalQ.NoiseLoops
/-!
# The derivation of an assertion about the final state

Each line of the printed derivation is a `Fact`.  `Fact.Holds` is what it says, `Fact.text` prints it, and each rule `H_…` is a theorem that proves a line from
those before it.  Lean compares the printed lines with those that people get.  `Experiment.holds` makes the assertion from the last lines.

The rules for the program, the noise and the decoder are apart: a line about the decoder uses only what its specification promises.
-/
namespace LogicalQ
open ScalerCore.Clifford (Op Product)
open Noise
open DecoderProof (Graph)
variable {n : ℕ}

deriving instance DecidableEq for Asked

/-! ## Numbers as they are written -/

section
variable (V : Values) (a b : Rate) (k : ℕ)
theorem Noise.Rate.at_num : (Rate.num k 0).at V = k := by simp [Rate.at]
theorem Noise.Rate.at_name (x : String) : (Rate.name x).at V = V.number x := rfl
theorem Noise.Rate.at_neg : (Rate.neg a).at V = -a.at V := rfl
theorem Noise.Rate.at_add : (Rate.add a b).at V = a.at V + b.at V := rfl
theorem Noise.Rate.at_sub : (Rate.sub a b).at V = a.at V - b.at V := rfl
theorem Noise.Rate.at_mul : (Rate.mul a b).at V = a.at V * b.at V := rfl
theorem Noise.Rate.at_div : (Rate.div a b).at V = a.at V / b.at V := rfl
theorem Noise.Rate.at_same : (Rate.same a).at V = a.at V := rfl
theorem Noise.Rate.at_pow : (Rate.pow a (.num k 0)).at V = a.at V ^ k := by simp [Rate.at]
end
/-- Writes the value of a polynomial with + − · / and powers. -/
macro "values" : tactic => `(tactic| simp only [Rate.at_num, Rate.at_name, Rate.at_neg, Rate.at_add, Rate.at_sub, Rate.at_mul, Rate.at_div, Rate.at_same,
  Rate.at_pow, Nat.cast_ofNat, Nat.cast_one, Nat.cast_zero])

/-- What Lean computes once, before the derivation. -/
structure Found where
  /-- the operators that the lines `MPP` measure -/
  given : List (List Op)
  asked : Asked
  operators : List Product
  /-- For each place, what each of its errors flips.  The errors have the rate `p/parts`, where `p ≤ most.1/most.2` is a parameter. -/
  places : List (List ℕ)
  errors : ℕ
  parts : ℕ
  parameter : String
  most : ℕ × ℕ
  /-- the graph that the decoder has -/
  graph : Graph
  /-- For noise on some of the qubits: the circuit with the noise on all of them.  `graph` is that of its errors. -/
  whole : List Noise.Part := []
  /-- The edges of `graph` that the lines name, as in `T[2] = 0`. -/
  named : List ℕ := []
  /-- How many times `p/parts` the errors of each place have, if this is not the same everywhere.  Outcomes of one place with the same effect are then one error. -/
  shares : List ℕ := []

namespace Found
variable (f : Found)
def bits : ℕ := f.asked.bits.length
/-- What the errors flip: bits that the decoder gets, and comparisons of the event. -/
def edges : List (ℕ × ℕ) := (f.places.flatten.filter (· ≠ 0)).map fun v => (v % 2 ^ f.bits, v / 2 ^ f.bits)
/-- **The graph is that of these errors**: each error that flips something is an edge, each edge is such an error, and its vertices are the bits that the
decoder gets. -/
def drawn : Bool := let G := f.graph.map fun g => (g.dets, g.obs)
  (f.edges.all fun x => G.contains x) && G.all fun x => f.edges.contains x
/-- What an edge flips. -/
def edge (i : ℕ) : Option (ℕ × ℕ) := f.graph[i]?.map fun g => (g.dets, g.obs)
/-- Each error that flips something is an edge, and none of them is one of the edges `Z`. -/
def drawnWithout (Z : List ℕ) : Bool := let G := f.graph.map fun g => (g.dets, g.obs)
  (f.edges.all fun x => G.contains x) && Z.all fun i => match f.edge i with
    | some x => !f.edges.contains x
    | none => true
/-- What at most `t` of these errors flip together. -/
def small : ℕ → List (ℕ × ℕ) → List (ℕ × ℕ)
  | 0, _ | _, [] => [(0, 0)]
  | t + 1, x :: l => small (t + 1) l ++ (small t l).map fun y => (x.1 ^^^ y.1, x.2 ^^^ y.2)
/-- **The table of errors**: for each `T` with more than `t` errors there are at most `t` edges with the same syndrome, and if the answer is what they
flip, the event happens for `T`. -/
def others (t : ℕ) : Bool := let S := small t (f.graph.map fun g => (g.dets, g.obs))
  (everyCase f.places).all fun c => decide (c.1 ≤ t) ||
    S.any fun x => decide (x.1 = c.2 % 2 ^ f.bits) && f.asked.at (c.2 / 2 ^ f.bits) (some x.2)
/-- The same with errors that can happen themselves, for those `T` where `some'` holds for the number of errors. -/
def lighter (some' : ℕ → Bool) (t : ℕ) : Bool := let S := (everyCase f.places).filter fun c => decide (c.1 ≤ t)
  (everyCase f.places).all fun c => !some' c.1 ||
    S.any fun x => decide (x.2 % 2 ^ f.bits = c.2 % 2 ^ f.bits) && f.asked.at (c.2 / 2 ^ f.bits) (some (x.2 / 2 ^ f.bits))
/-- All vectors of `k` bits. -/
def vectors : ℕ → List (List Bool)
  | 0 => [[]]
  | k + 1 => (vectors k).flatMap fun l => [false :: l, true :: l]
theorem mem_vectors : ∀ {k : ℕ} {x : List Bool}, x.length = k → x ∈ vectors k
  | 0, x, h => by rw [List.length_eq_zero_iff.1 h]; exact List.mem_singleton.2 rfl
  | k + 1, a :: l, h => List.mem_flatMap.2 ⟨l, mem_vectors (by simpa using h), by cases a <;> simp⟩

/-- The table of the circuit has these places, with their probabilities. -/
def placed (T : List Fault) : Bool := match f.shares with
  | [] => placesOf T (f.asked.bits.length + f.asked.parts.length) [(f.parameter, 1, 1, 1)] f.parts f.errors f.most.1 f.most.2 f.places
  | k => sharedOf T (f.asked.bits.length + f.asked.parts.length) [(f.parameter, 1, 1, 1)] f.parts f.most.1 f.most.2 f.places k

/-- The checks: the circuit is the program, the table of errors has these places, and without errors nothing is flipped, whatever `x` is. -/
def checked (e : Experiment n) : Bool :=
  e.same f.given && decide (e.asked = some (f.asked, f.operators)) &&
  (vectors e.bits.length).all fun x => match e.start x, steps f.given (clean (unroll e.circuit)) with
    | some start, some c => f.asked.settled start c f.operators &&
      match f.asked.table (n + e.apart.length) start f.given (unroll e.circuit) f.operators with
      | some T => f.placed T
      | none => false
    | _, _ => false

/-- The errors and their probabilities. -/
noncomputable def sources (V : Values) : Sources := match f.shares with
  | [] => same (V.number f.parameter / f.parts) f.places
  | k => shared (V.number f.parameter / f.parts) f.places k
variable {f} in
theorem sources_plain (h : f.shares = []) {V : Values} : f.sources V = same (V.number f.parameter / f.parts) f.places := by rw [sources, h]
variable {f} in
theorem sources_shared (h : f.shares ≠ []) {V : Values} : f.sources V = shared (V.number f.parameter / f.parts) f.places f.shares := by
  rw [sources]; split
  · contradiction
  · rfl

/-- The bit `k` of the answer is for the comparison `k`, and the event happens just if one of them is unequal. -/
def full : Bool := f.asked.within f.asked.parts.length && (List.range (2 ^ f.asked.parts.length)).all fun a => (List.range (2 ^ f.asked.parts.length)).all fun c =>
  f.asked.at a (some c) = decide (a ≠ c)
/-- For each answer, the event happens with the one or with the other errors. -/
def one : ℕ → ℕ → Bool := f.asked.one f.asked.parts.length
end Found

/-- How many errors there are. -/
inductive Many
  | more (t : ℕ)
  | just (t : ℕ)
def Many.Holds (T : Happened) : Many → Prop
  | more t => t < T.count
  | just t => T.count = t
def Many.test : Many → ℕ → Bool
  | more t, k => decide (t < k)
  | just t, k => decide (k = t)
theorem Many.test_right {A : Many} {T : Happened} (h : A.Holds T) : A.test T.count = true := by cases A <;> simpa [Many.test, Many.Holds] using h
def Many.text : Many → String
  | more t => s!"|T| > {t}"
  | just t => s!"|T| = {t}"

/-- What a line of the derivation says. -/
inductive Fact
  /-- With the errors `T`, the decoder gets `∂T`, and the operators have the values that `L(T)` says. -/
  | flow
  /-- `∀ T, |T| ≤ t: { s = ∂T } decoder { c = L(T) }` -/
  | answers (t : ℕ)
  /-- `∀ T ⊆ g, |T| ≤ t ∧ T[i] = 0: { s = ∂T } decoder { c = L(T) }`, for every set of edges of the graph -/
  | given (t : Option ℕ) (Z : List ℕ)
  /-- The errors that happen are edges of the graph, and `T[i] = 0` for the edges `Z`. -/
  | absent (Z : List ℕ)
  /-- For each `T` with `|T| > t` there is a `T' ⊆ g` with `|T'| ≤ t` and the same syndrome, and the event happens for `T` with the answer `L(T')`. -/
  | others (t : ℕ)
  /-- For each of these `T` there is a `T'` with `|T'| ≤ t` and the same syndrome, and the event happens for `T` with the answer `L(T')`. -/
  | lighter (A : Many) (t : ℕ)
  /-- `∀ T, |T| = k: { s = ∂T } decoder { E }` -/
  | happens (A : Many)
  /-- `∀ T: { s = ∂T } decoder { E ⇔ |T| > t }` -/
  | decided (A : Many)
  /-- `ℙ[ |T| > t ] = q` -/
  | sum (A : Many) (q : Rate)
  /-- `A` are the errors at all places together.  They flip nothing that the decoder gets, and the logical operators `o`.  So `T·A` has the syndrome of `T`. -/
  | opposite (o : ℕ)
  /-- For each `T` with `|T| = more` there is a `T'` with `|T'| = few`, the same syndrome, and another logical effect; at most `m` such `T` have the same syndrome. -/
  | groups (few more m : ℕ)
  /-- `ℙ[E] ⋈ q`, for this decoder or for every decoder -/
  | bound (every : Bool) (s : Sign) (q : Rate)
  /-- `ℙ[E] ⋈ ℙ[ |T| > t ] = q` -/
  | over (every : Bool) (s : Sign) (A : Many) (q : Rate)

section
variable (e : Experiment n) (f : Found)

/-- `ℙ[E] ⋈ q`: this is derived for every decoder, or for the one of the assertion. -/
def Bound (V : Values) (s : Sign) (q : Rate) : (every : Bool) → Prop
  | true => ∀ {X : Type} (C : DecoderProof.IR.Decoder X) (words : X), Derives (f.sources V) f.bits C words f.asked.run s (q.at V)
  | false => Derives (f.sources V) f.bits e.decoder.promising () f.asked.run s (q.at V)

open Classical in
def Fact.Holds (V : Values) : Fact → Prop
  | flow => ∀ x : List Bool, x.length = e.bits.length → ∃ start c, e.start x = some start ∧ steps f.given (clean (unroll e.circuit)) = some c ∧
      ∀ (φ : Asked.Event) (decoder : ℕ → Option ℕ) (ψ : ScalerCore.Clifford.State) (E : Errors), start.Of (n + e.apart.length) ψ →
        born (n + e.apart.length) f.operators ({ f.asked with event := φ }.holds decoder) (finalState (n + e.apart.length) start c E ψ) =
          if { f.asked with event := φ }.of decoder (f.asked.flips (n + e.apart.length) start c f.operators E) = true then 1 else 0
  | answers t => ∀ T, Possible (f.sources V) T → T.count ≤ t → Answer f.bits e.decoder.promising () T (· = T.logical f.bits)
  | given t Z => e.decoder.promising.Right f.graph fun x => (∀ k ∈ t, f.graph.count x ≤ k) ∧ ∀ i ∈ Z, x i = false
  | absent Z => ∀ T, Possible (f.sources V) T → ∃ x, (∀ i ∈ Z, x i = false) ∧ f.graph.count x ≤ T.count ∧
      f.graph.syndrome x = T.syndrome f.bits ∧ f.graph.observables x = T.logical f.bits
  | others t => ∀ T, Possible (f.sources V) T → t < T.count → ∃ x, f.graph.count x ≤ t ∧ f.graph.syndrome x = T.syndrome f.bits ∧
      f.asked.at (T.logical f.bits) (some (f.graph.observables x)) = true
  | lighter A t => ∀ T, Possible (f.sources V) T → A.Holds T → ∃ S, Possible (f.sources V) S ∧ S.count ≤ t ∧ S.syndrome f.bits = T.syndrome f.bits ∧
      f.asked.run ⟨T, some (S.logical f.bits)⟩
  | happens A => ∀ T, Possible (f.sources V) T → A.Holds T → Answer f.bits e.decoder.promising () T fun c => f.asked.run ⟨T, some c⟩
  | decided A => ∀ T, Possible (f.sources V) T → Answer f.bits e.decoder.promising () T fun c => f.asked.run ⟨T, some c⟩ ↔ A.Holds T
  | sum A q => ℙ (f.sources V) (A.Holds ·) = q.at V
  | opposite o => (∃ l, f.places = single l ∧ all l = 2 ^ f.bits * o ∧ ∀ T, Possible (f.sources V) T → Possible (f.sources V) (other l T) ∧
        (other l T).syndrome f.bits = T.syndrome f.bits ∧ (other l T).logical f.bits = T.logical f.bits ^^^ o ∧ T.count + (other l T).count = f.places.length) ∧
      ∀ T S : Happened, S.logical f.bits = T.logical f.bits ^^^ o → ∀ c, f.asked.run ⟨T, c⟩ ∨ f.asked.run ⟨S, c⟩
  | groups few more m => inGroups f.one f.bits few more m (everyCase f.places) = true ∧ f.asked.within f.asked.parts.length = true
  | bound every s q => Bound e f V s q every
  | over every s A q => Bound e f V s q every ∧ ℙ (f.sources V) (A.Holds ·) = q.at V

/-! ## The rules -/
variable {e f} {V : Values}

/-- **H-flow**: the program and the noise.  Each error flips the results and the operators that do not commute with it. -/
theorem H_flow (h : f.checked e = true) : Fact.flow.Holds e f V := by
  intro x hx
  simp only [Found.checked, Bool.and_eq_true, List.all_eq_true] at h
  have h := h.2 x (Found.mem_vectors hx)
  split at h
  · rename_i start c h1 h2
    simp only [Bool.and_eq_true] at h
    obtain ⟨h3, h4⟩ := h
    split at h4
    · rename_i T h5
      refine ⟨start, c, h1, h2, fun φ decoder ψ E hψ => ?_⟩
      exact Asked.flipped (A := { f.asked with event := φ }) (T := T) h5 h2 (Asked.quiet (A := { f.asked with event := φ }) h3 _) decoder hψ E
    · simp at h4
  · simp at h

/-- **The specification of the decoder**, for the graph of these errors. -/
theorem H_decoder {P : DecoderProof.Choice → Prop} (right : e.decoder.promising.Right f.graph P) {t : ℕ} (enough : ∀ x, f.graph.count x ≤ t → P x)
    (size : ∀ l ∈ f.places, l.length = f.errors) (drawn : f.drawn = true) (plain : f.shares = [] := by rfl) : (Fact.answers t).Holds e f V := by
  simp only [Fact.Holds, Found.sources_plain plain]
  refine Answer.of_right right enough size fun l hl v hv => or_iff_not_imp_left.2 fun h => ?_
  simp only [Found.drawn, Bool.and_eq_true, List.all_eq_true] at drawn
  exact List.contains_iff_mem.1 (drawn.1 _ (List.mem_map_of_mem (List.mem_filter.2 ⟨List.mem_flatten.2 ⟨l, hl, hv⟩, by simpa using h⟩)))

/-- **The specification of the decoder**, for every set of edges of its graph. -/
theorem H_given {P : DecoderProof.Choice → Prop} (right : e.decoder.promising.Right f.graph P) {t : Option ℕ} {Z : List ℕ}
    (enough : ∀ x, (∀ k ∈ t, f.graph.count x ≤ k) → (∀ i ∈ Z, x i = false) → P x) : (Fact.given t Z).Holds e f V := fun x h => right x (enough x h.1 h.2)

/-- Each part of the list of edges is a choice of edges.  Both flip the same, and the choice has only edges of this part. -/
theorem choice_in (G : Graph) {S : List (ℕ × ℕ)} (part : S.Sublist (G.map fun g => (g.dets, g.obs))) :
    ∃ x : DecoderProof.Choice, G.count x = S.length ∧ flippedBy S = (G.syndrome x, G.observables x) ∧
      ∀ i, x i = true → ∃ g, G[i]? = some g ∧ (g.dets, g.obs) ∈ S := by
  induction G generalizing S with
  | nil => rw [List.map_nil, List.sublist_nil] at part; subst part; exact ⟨fun _ => false, rfl, rfl, fun _ h => by simp at h⟩
  | cons g G ih =>
    have count (x : DecoderProof.Choice) : Graph.count (g :: G) x = (if x 0 then 1 else 0) + Graph.count G fun i => x (i + 1) := by
      simp only [Graph.count, List.length_cons, List.range_succ_eq_map, List.filter_cons, List.filter_map]
      have same : x ∘ Nat.succ = fun i => x (i + 1) := rfl
      split <;> simp only [List.length_cons, List.length_map, same] <;> omega
    rw [List.map_cons] at part
    cases part with
    | cons _ part =>
      obtain ⟨x, h1, h2, h3⟩ := ih part
      refine ⟨fun i => match i with | 0 => false | i + 1 => x i, ?_, ?_, ?_⟩
      · rw [count]; simp [h1]
      · rw [h2]; simp [Graph.syndrome, Graph.observables]
      · rintro (_ | i) h
        · simp at h
        · simpa using h3 i h
    | cons₂ _ part =>
      obtain ⟨x, h1, h2, h3⟩ := ih part
      refine ⟨fun i => match i with | 0 => true | i + 1 => x i, ?_, ?_, ?_⟩
      · rw [count, List.length_cons, ← h1]; simp [Nat.add_comm]
      · rw [flippedBy, h2]; simp [Graph.syndrome, Graph.observables]
      · rintro (_ | i) h
        · exact ⟨g, rfl, .head _⟩
        · obtain ⟨g', a, b⟩ := h3 i h; exact ⟨g', by simpa using a, .tail _ b⟩

/-- **The noise**: the errors that happen are edges of the graph of the decoder, and none of them is an edge of `Z`. -/
theorem H_places {Z : List ℕ} (size : ∀ l ∈ f.places, l.length = f.errors) (drawn : f.drawnWithout Z = true) (plain : f.shares = [] := by rfl) : (Fact.absent Z).Holds e f V := by
  intro T hT
  rw [Found.sources_plain plain] at hT
  simp only [Found.drawnWithout, Bool.and_eq_true, List.all_eq_true] at drawn
  obtain ⟨S, h1, h2, h3⟩ := everyCase_from f.bits _ (hT.case size)
  obtain ⟨x, hx, few, e⟩ := lists_of_parts (t := T.count)
    (P := fun e => ∃ x : DecoderProof.Choice, (∀ i ∈ Z, x i = false) ∧ f.graph.count x ≤ T.count ∧ e = (f.graph.syndrome x, f.graph.observables x))
    (errors := (f.graph.map fun g => (g.dets, g.obs)).filter (f.edges.contains ·)) (fun S part len => by
      obtain ⟨x, a, b, c⟩ := choice_in f.graph (part.trans List.filter_sublist)
      refine ⟨x, fun i hi => ?_, a.trans_le len, b⟩
      by_contra h
      obtain ⟨g, at', mem⟩ := c i (by simpa using h)
      have no := drawn.2 i hi
      rw [Found.edge, at', Option.map_some] at no
      have yes := (List.mem_filter.1 (part.subset mem)).2
      simp only [yes] at no
      cases no)
    _ (S.map fun v => (v % 2 ^ f.bits, v / 2 ^ f.bits)) rfl (by rw [List.length_map, h1]) fun e he => by
      obtain ⟨v, hv, rfl⟩ := List.mem_map.1 he
      obtain ⟨l, hl, hv⟩ := h2 v hv
      by_cases h0 : v = 0
      · left; subst h0; simp
      · have mem : (v % 2 ^ f.bits, v / 2 ^ f.bits) ∈ f.edges := List.mem_map_of_mem (List.mem_filter.2 ⟨List.mem_flatten.2 ⟨l, hl, hv⟩, by simpa using h0⟩)
        exact .inr (List.mem_filter.2 ⟨List.contains_iff_mem.1 (drawn.1 _ mem), List.contains_iff_mem.2 mem⟩)
  rw [h3, Prod.mk.injEq] at e
  exact ⟨x, hx, few, e.1.symm, e.2.symm⟩

theorem mem_small : ∀ {t : ℕ} {l : List (ℕ × ℕ)} {v : ℕ × ℕ}, v ∈ Found.small t l → ∃ S : List (ℕ × ℕ), S.Sublist l ∧ S.length ≤ t ∧ flippedBy S = v
  | 0, _, _, h => by simp only [Found.small, List.mem_singleton] at h; exact ⟨[], List.nil_sublist _, le_rfl, h.symm⟩
  | _ + 1, [], _, h => by simp only [Found.small, List.mem_singleton] at h; exact ⟨[], List.nil_sublist _, Nat.zero_le _, h.symm⟩
  | t + 1, x :: l, v, h => by
    simp only [Found.small, List.mem_append, List.mem_map] at h
    rcases h with h | ⟨y, h, rfl⟩
    · obtain ⟨S, a, b, c⟩ := mem_small h; exact ⟨S, a.cons _, b, c⟩
    · obtain ⟨S, a, b, rfl⟩ := mem_small h; exact ⟨x :: S, a.cons₂ _, by simpa using b, rfl⟩

/-- The table of errors: the smaller sets with the same syndrome. -/
theorem H_others {t : ℕ} (size : ∀ l ∈ f.places, l.length = f.errors) (table : f.others t = true) (plain : f.shares = [] := by rfl) : (Fact.others t).Holds e f V := by
  intro T hT more
  rw [Found.sources_plain plain] at hT
  simp only [Found.others, List.all_eq_true, Bool.or_eq_true, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq] at table
  obtain ⟨v, hv, a, b⟩ := (table _ (hT.case size)).resolve_left (Nat.not_le.2 more)
  obtain ⟨S, part, few, e⟩ := mem_small hv
  obtain ⟨x, h1, h2, -⟩ := choice_in f.graph part
  rw [e] at h2
  subst h2
  exact ⟨x, by omega, a, b⟩

/-- The table of errors: `T'` can happen, too. -/
theorem H_lighter {A : Many} {t : ℕ} (size : ∀ l ∈ f.places, l.length = f.errors) (table : f.lighter A.test t = true) (plain : f.shares = [] := by rfl) :
    (Fact.lighter A t).Holds e f V := by
  intro T hT more
  rw [Found.sources_plain plain] at hT ⊢
  simp only [Found.lighter, List.all_eq_true, Bool.or_eq_true, Bool.not_eq_true', List.any_eq_true, List.mem_filter, Bool.and_eq_true, decide_eq_true_eq] at table
  obtain ⟨x, ⟨hx, few⟩, a, b⟩ := (table _ (hT.case size)).resolve_left (by simp [Many.test_right more])
  obtain ⟨S, hS, h1, h2⟩ := possible_of size hx
  refine ⟨S, hS, h1.trans_le few, ?_, ?_⟩
  · simpa only [Happened.syndrome, h2] using a
  · simpa only [Asked.run, Happened.logical, h2] using b

/-- **H-sum** -/
theorem H_more {t : ℕ} {q : Rate} (size : ∀ l ∈ f.places, l.length = f.errors) (h : ∑ k ∈ Finset.Icc (t + 1) f.places.length,
    f.places.length.choose k * (f.errors * (V.number f.parameter / f.parts)) ^ k * (1 - f.errors * (V.number f.parameter / f.parts)) ^ (f.places.length - k) = q.at V) (plain : f.shares = [] := by rfl) :
    (Fact.sum (.more t) q).Holds e f V := by rw [Fact.Holds, Found.sources_plain plain]; exact (prob_more size t).trans h
theorem H_just {k : ℕ} {q : Rate} (size : ∀ l ∈ f.places, l.length = f.errors) (h : f.places.length.choose k * (f.errors * (V.number f.parameter / f.parts)) ^ k *
    (1 - f.errors * (V.number f.parameter / f.parts)) ^ (f.places.length - k) = q.at V) (plain : f.shares = [] := by rfl) : (Fact.sum (.just k) q).Holds e f V := by
  rw [Fact.Holds, Found.sources_plain plain]; exact (prob_at size k).trans h

/-- **H-promise**: with at most `t` errors the answer is `L(T)`, and then the event does not happen. -/
theorem H_promise {t : ℕ} {q : Rate} (never : f.asked.never = true) (_ : Fact.flow.Holds e f V) (promise : (Fact.answers t).Holds e f V)
    (sum : (Fact.sum (.more t) q).Holds e f V) : (Fact.over false .le (.more t) q).Holds e f V :=
  ⟨.promise (A := fun T => T.count ≤ t) (fun T h few => (promise T h few).weaken fun _ c => Asked.never_right never c)
    (.upper (by simp) (fun _ h => not_le.1 h) (.sum fun T => t < T.count) (le_of_eq sum)), sum⟩

/-- The answer for the errors `T`, if the edges `x` have the same syndrome, and the decoder promises something for them. -/
theorem answer_of {P : DecoderProof.Choice → Prop} (promise : e.decoder.promising.Right f.graph P) {x : DecoderProof.Choice} (h : P x) {T : Happened}
    (same : f.graph.syndrome x = T.syndrome f.bits) : Answer f.bits e.decoder.promising () T (· = f.graph.observables x) := by
  unfold Answer
  rw [← same]
  exact e.decoder.promising.right_iff.1 promise x h ()

/-- **H-promise** with the promise for all sets of edges, of which the errors that happen are some. -/
theorem H_promise_on {t : ℕ} {Z : List ℕ} {q : Rate} (never : f.asked.never = true) (_ : Fact.flow.Holds e f V) (promise : (Fact.given (some t) Z).Holds e f V)
    (absent : (Fact.absent Z).Holds e f V) (sum : (Fact.sum (.more t) q).Holds e f V) : (Fact.over false .le (.more t) q).Holds e f V :=
  H_promise never ‹_› (fun T h few => by
    obtain ⟨x, hx, le, h1, h2⟩ := absent T h
    exact (answer_of promise ⟨fun k hk => by cases hk; exact le.trans few, hx⟩ h1).weaken fun _ c => c.trans h2) sum

/-- **H-promise** for all errors that can happen: then the event never happens. -/
theorem H_promise_always {t : Option ℕ} {Z : List ℕ} {s : Sign} {q : Rate} (never : f.asked.never = true) (size : ∀ l ∈ f.places, l.length = f.errors)
    (enough : ∀ k ∈ t, f.places.length ≤ k) (_ : Fact.flow.Holds e f V) (promise : (Fact.given t Z).Holds e f V) (absent : (Fact.absent Z).Holds e f V)
    (zero : 0 = q.at V) (plain : f.shares = [] := by rfl) : (Fact.bound false s q).Holds e f V := by
  have none : ℙ (f.sources V) (fun _ => False) = 0 := by simp [ℙ]
  have nothing : Derives (f.sources V) f.bits e.decoder.promising () (fun _ => False) .eq 0 := none ▸ .sum fun _ => False
  have most : Derives (f.sources V) f.bits e.decoder.promising () f.asked.run .le (q.at V) := by
    refine .promise (A := fun _ => True) (fun T h _ => ?_) (.upper (by simp) (fun _ h => h trivial) nothing zero.le)
    obtain ⟨x, hx, le, h1, h2⟩ := absent T h
    exact (answer_of promise ⟨fun k hk => le.trans ((everyCase_le _ ((Found.sources_plain plain ▸ h : Possible (same _ _) T).case size)).trans (enough k hk)), hx⟩ h1).weaken fun _ c => Asked.never_right never (c.trans h2)
  have least : Derives (f.sources V) f.bits e.decoder.promising () f.asked.run .ge (q.at V) := .lower (by simp) (fun _ h => h.elim) nothing zero.ge
  cases s with
  | le => exact most
  | ge => exact least
  | eq => exact .both most least

/-- Errors with the same syndrome have the same answer. -/
theorem Answer.other {X : Type} {D : ℕ} {C : DecoderProof.IR.Decoder X} {words : X} {S T : Happened} {post : ℕ → Prop} (same : S.syndrome D = T.syndrome D)
    (h : Answer D C words S post) : Answer D C words T post := by unfold Answer at h ⊢; rwa [← same]

/-- **H-weaken**: the answer for `T` is the one for `T·A`, which has few errors. -/
theorem H_weaken_opposite {o s t : ℕ} (never : f.asked.never = true) (few : f.places.length ≤ s + t + 1) (_ : Fact.flow.Holds e f V)
    (promise : (Fact.answers t).Holds e f V) (opposite : (Fact.opposite o).Holds e f V) : (Fact.happens (.more s)).Holds e f V := by
  intro T hT more
  obtain ⟨⟨l, -, -, all⟩, one⟩ := opposite
  obtain ⟨can, same, differ, count⟩ := all T hT
  have more : s < T.count := more
  exact (Answer.other same (promise _ can (by omega))).weaken fun c hc => (one T _ differ (some c)).resolve_right (Asked.never_right never hc)
/-- **H-weaken**: the answer for `T` is the one for `T'`, which has few errors. -/
theorem H_weaken_lighter {A : Many} {t : ℕ} (_ : Fact.flow.Holds e f V) (promise : (Fact.answers t).Holds e f V) (lighter : (Fact.lighter A t).Holds e f V) :
    (Fact.happens A).Holds e f V := by
  intro T hT more
  obtain ⟨S, can, few, same, differ⟩ := lighter T hT more
  exact (Answer.other same (promise S can few)).weaken fun c hc => by rw [hc]; exact differ
/-- The same if `T'` is a set of edges of the graph. -/
theorem H_weaken_others {t : ℕ} (_ : Fact.flow.Holds e f V) (promise : (Fact.given (some t) []).Holds e f V) (others : (Fact.others t).Holds e f V) :
    (Fact.happens (.more t)).Holds e f V := by
  intro T h more
  obtain ⟨x, few, h1, h2⟩ := others T h more
  exact (answer_of promise ⟨fun k hk => by cases hk; exact few, fun _ h => by cases h⟩ h1).weaken fun _ c => by rw [c]; exact h2
/-- If the answer is `L(T)` for all other `T`, the event happens exactly for these. -/
theorem Fact.Holds.decided {t : ℕ} (more : (Fact.happens (.more t)).Holds e f V) (never : f.asked.never = true) (promise : (Fact.answers t).Holds e f V) :
    (Fact.decided (.more t)).Holds e f V := fun T hT => by
  by_cases h : t < T.count
  · exact (more T hT h).weaken fun _ b => ⟨fun _ => h, fun _ => b⟩
  · exact (promise T hT (Nat.not_lt.1 h)).weaken fun _ c => ⟨fun b => absurd b (Asked.never_right never c), fun b => absurd b h⟩
theorem Fact.Holds.decided_on {t : ℕ} {Z : List ℕ} (more : (Fact.happens (.more t)).Holds e f V) (never : f.asked.never = true)
    (promise : (Fact.given (some t) Z).Holds e f V) (absent : (Fact.absent Z).Holds e f V) : (Fact.decided (.more t)).Holds e f V :=
  more.decided never fun T h few => by
    obtain ⟨x, hx, le, h1, h2⟩ := absent T h
    exact (answer_of promise ⟨fun k hk => by cases hk; exact le.trans few, hx⟩ h1).weaken fun _ c => c.trans h2

/-- **H-promise** for errors after which the event happens. -/
theorem H_promise_happens {A : Many} {q : Rate} (happens : (Fact.happens A).Holds e f V) (sum : (Fact.sum A q).Holds e f V) : (Fact.over false .ge A q).Holds e f V :=
  ⟨.differ (A := A.Holds) happens (.lower (by simp) (fun _ h => h) (.sum A.Holds) (ge_of_eq sum)), sum⟩
/-- **H-promise** in both directions. -/
theorem H_promise_decided {A : Many} {q : Rate} (decided : (Fact.decided A).Holds e f V) (sum : (Fact.sum A q).Holds e f V) :
    (Fact.over false .eq A q).Holds e f V := ⟨.decided decided sum, sum⟩

/-- The same number, written as in the theorem. -/
theorem Fact.Holds.same {every : Bool} {s : Sign} {A : Many} {q r : Rate} (over : (Fact.over every s A q).Holds e f V) (value : q.at V = r.at V) :
    (Fact.over every s A r).Holds e f V := by
  simpa only [Fact.Holds, Bound, value] using over

/-- The table of errors: all of them together. -/
theorem H_opposite {o : ℕ} {l : List ℕ} (h : f.places = single l) (all : all l = 2 ^ f.bits * o) (one : f.asked.oneOf f.asked.parts.length o = true) (plain : f.shares = [] := by rfl) :
    (Fact.opposite o).Holds e f V := by
  refine ⟨⟨l, h, all, fun T hT => ?_⟩, Asked.oneOf_right one⟩
  rw [Found.sources_plain plain] at hT ⊢
  rw [h] at hT ⊢
  obtain ⟨h1, -, h2⟩ := others_right 0 T hT
  refine ⟨h1, ?_, ?_, by rw [single_length]; exact h2⟩
  · show (T.flips ^^^ Noise.all l) % 2 ^ f.bits = T.flips % 2 ^ f.bits
    rw [all, Nat.xor_mod_two_pow, Nat.mul_mod_right, Nat.xor_zero]
  · show (T.flips ^^^ Noise.all l) / 2 ^ f.bits = T.flips / 2 ^ f.bits ^^^ o
    rw [all, Nat.xor_div_two_pow, Nat.mul_div_cancel_left _ (by positivity)]

/-- **H-twins**: `T` and `T ⊕ A` have the same syndrome, so no decoder can tell them apart, and the one with fewer errors is more likely. -/
theorem H_twins {o t : ℕ} {q : Rate} (h0 : 0 ≤ V.number f.parameter / f.parts) (h1 : V.number f.parameter / f.parts ≤ 1 / 2) (ht : f.places.length / 2 = t)
    (_ : Fact.flow.Holds e f V) (opposite : (Fact.opposite o).Holds e f V) (sum : (Fact.sum (.more t) q).Holds e f V) (plain : f.shares = [] := by rfl) :
    (Fact.over true .ge (.more t) q).Holds e f V := by
  obtain ⟨⟨l, h, logical, -⟩, one⟩ := opposite
  refine ⟨?_, sum⟩
  intro X C words
  have half : Derives (f.sources V) f.bits C words f.asked.run .ge (ℙ (f.sources V) fun T => f.places.length / 2 < T.count) := by
    rw [Found.sources_plain plain, h, single_length]
    exact Derives.half logical one h0 h1
  subst ht
  exact .lower (by simp) (fun _ h => h) half (le_of_eq (Eq.symm sum))

/-- The table of errors: pairs with the same syndrome. -/
theorem H_groups {few more m : ℕ} (h : inGroups f.one f.bits few more m (everyCase f.places) = true) (within : f.asked.within f.asked.parts.length = true) :
    (Fact.groups few more m).Holds e f V := ⟨h, within⟩

/-- **H-twins** for groups: `T'` is at least as likely as all `T` with the same syndrome together. -/
theorem H_twins_groups {few more m : ℕ} {q : Rate} (size : ∀ l ∈ f.places, l.length = f.errors) (ne : few ≠ more) (h0 : 0 ≤ V.number f.parameter / f.parts)
    (h1 : 0 ≤ 1 - f.errors * (V.number f.parameter / f.parts))
    (less : m * chance (V.number f.parameter / f.parts) (1 - f.errors * (V.number f.parameter / f.parts)) f.places.length more ≤
      chance (V.number f.parameter / f.parts) (1 - f.errors * (V.number f.parameter / f.parts)) f.places.length few)
    (_ : Fact.flow.Holds e f V) (groups : (Fact.groups few more m).Holds e f V) (sum : (Fact.sum (.just more) q).Holds e f V) (plain : f.shares = [] := by rfl) :
    (Fact.over true .ge (.just more) q).Holds e f V := ⟨fun {X} C words => by
  have line := Derives.groups (C := C) (words := words) size groups.1 (fun _ _ h => Asked.one_right groups.2 h) ne h0 h1 less
  rw [← Found.sources_plain plain] at line
  exact .lower (by simp) (fun _ h => h) line (le_of_eq (Eq.symm sum)), sum⟩

/-- **H-weaken** -/
theorem H_above {q r : Rate} (h : q.at V ≤ r.at V) (bound : (Fact.bound false .le q).Holds e f V) : (Fact.bound false .le r).Holds e f V :=
  .upper (s := .le) (by simp) (fun _ h => h) bound h
theorem H_below {q r : Rate} (h : r.at V ≤ q.at V) (bound : (Fact.bound true .ge q).Holds e f V) : (Fact.bound true .ge r).Holds e f V :=
  fun C words => .lower (s := .ge) (by simp) (fun _ h => h) (bound C words) h

/-- What is true for every decoder is true for this one. -/
theorem H_every {s : Sign} {q : Rate} (h : (Fact.bound true s q).Holds e f V) : (Fact.bound false s q).Holds e f V := h _ _

/-- **H-weaken** for a lower end of this decoder -/
theorem H_below_own {q r : Rate} (h : r.at V ≤ q.at V) (bound : (Fact.bound false .ge q).Holds e f V) : (Fact.bound false .ge r).Holds e f V :=
  .lower (s := .ge) (by simp) (fun _ h => h) bound h

/-- **H-both** -/
theorem H_both {a b q : Rate} (ha : a.at V = q.at V) (hb : b.at V = q.at V) (above : (Fact.bound false .le a).Holds e f V) (below : (Fact.bound false .ge b).Holds e f V) :
    (Fact.bound false .eq q).Holds e f V := by
  simp only [Fact.Holds, Bound, ha] at above
  simp only [Fact.Holds, Bound, hb] at below
  exact .both above below

/-- **Each function is what some program answers**: the answer is there before the program begins, and it only says `⊥` if there is none.  So a bound for all programs and all their
inputs is a bound for all functions. -/
theorem every_function (decoder : ℕ → Option ℕ) : ∃ C : DecoderProof.IR.Decoder Unit, Computes C () decoder := by
  let C : DecoderProof.IR.Decoder Unit := ⟨.check (.var 0), fun s _ => ⟨fun x => if x = 0 then (decoder s).isSome.toNat else (decoder s).getD 0, fun _ => 0, 0⟩⟩
  refine ⟨C, fun s o => ?_⟩
  unfold DecoderProof.IR.Decoder.Answers DecoderProof.IR.Ends
  simp only [C, DecoderProof.IR.run, DecoderProof.IR.Exp.ok, DecoderProof.IR.Exp.val, if_true]
  cases decoder s <;> simp

/-- **From the last lines to the assertion**, by Born's rule: for each decoder that it is about there is a program with these lines. -/
theorem Experiment.holds_by (e : Experiment n) (f : Found) (checked : f.checked e = true) (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit))
    (named : ∀ V, (e.noise.values V).number f.parameter = V.number f.parameter)
    (range : ∀ V, e.InRange V → 0 ≤ V.number f.parameter ∧ V.number f.parameter ≤ f.most.1 / f.most.2)
    (whose : e.whose = .own ∨ e.whose = .every ∧ ∀ b ∈ e.ends, b.1 = .ge)
    (lines : ∀ V, e.InRange V → ∀ decoder, (e.whose = .own → decoder = e.decoder.decoder) → ∃ C : DecoderProof.IR.Decoder Unit, Computes C () decoder ∧
      ∀ b ∈ e.ends, Derives (f.sources V) f.bits C () f.asked.run b.1 (b.2.at V))
    (right : e.Right := by exact Experiment.right_none rfl) : e.Holds := by
  have all := checked
  simp only [Found.checked, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at all
  refine ⟨right, f.given, f.asked, f.operators, all.1.1, all.1.2, fun V fits_V inside x hx => ?_⟩
  have h := all.2 x (Found.mem_vectors hx)
  split at h
  · rename_i start c h1 h2
    simp only [Bool.and_eq_true] at h
    obtain ⟨h3, h4⟩ := h
    split at h4
    · rename_i T h5
      refine ⟨start, h1, ?_⟩
      dsimp only
      have all : ∀ decoder, (e.whose = .own → decoder = e.decoder.decoder) → ∀ b ∈ e.ends, e.noise.Ends e.resting (n + e.apart.length) start f.given
          (unroll e.circuit) V f.operators (f.asked.holds decoder) b.1 (b.2.at V) := fun decoder own b hb => by
        obtain ⟨h0, h6⟩ := range V inside
        obtain ⟨C, computes, line⟩ := lines V inside decoder own
        have line := line b hb
        simp only [Found.sources] at line
        unfold Found.placed at h4
        split at h4
        · rename_i none
          rw [none] at line
          exact line.ends computes fits h5 (fun c' hc => by rw [h2] at hc; exact Option.some.inj hc ▸ h3) h4 fits_V (by simp [Terms.Right, named]) h0 h6
        · split at line
          · contradiction
          · exact line.ends_shared computes fits h5 (fun c' hc => by rw [h2] at hc; exact Option.some.inj hc ▸ h3) h4 fits_V (by simp [Terms.Right, named]) h0 h6
      rcases whose with own | ⟨every, lower⟩
      · rw [own]; exact all _ fun _ => rfl
      · rw [every]; exact ⟨lower, fun decoder => all decoder fun own => by rw [every] at own; cases own⟩
    · simp at h4
  · simp at h

/-- The same for the decoder that the assertion names. -/
theorem Experiment.holds (e : Experiment n) (f : Found) (checked : f.checked e = true) (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit))
    (sound : e.decoder.sound = true) (sized : e.decoder.sized = true) (named : ∀ V, (e.noise.values V).number f.parameter = V.number f.parameter)
    (range : ∀ V, e.InRange V → 0 ≤ V.number f.parameter ∧ V.number f.parameter ≤ f.most.1 / f.most.2)
    (lines : ∀ V, e.InRange V → ∀ b ∈ e.ends, (Fact.bound false b.1 b.2).Holds e f V)
    (right : e.Right := by exact Experiment.right_none rfl) (plain : e.whose = .own := by rfl) : e.Holds :=
  e.holds_by f checked fits named range (.inl plain) (fun V h decoder own => ⟨e.decoder.promising, by
    rw [own plain]; exact fun s o => DecoderProof.IR.Tabled.answers_iff sound sized, lines V h⟩) right

/-- **The same for every decoder**, from lower ends that use no promise. -/
theorem Experiment.holds_lower (e : Experiment n) (f : Found) (every : e.whose = .every) (lower : ∀ b ∈ e.ends, b.1 = .ge) (checked : f.checked e = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit)) (named : ∀ V, (e.noise.values V).number f.parameter = V.number f.parameter)
    (range : ∀ V, e.InRange V → 0 ≤ V.number f.parameter ∧ V.number f.parameter ≤ f.most.1 / f.most.2)
    (lines : ∀ V, e.InRange V → ∀ b ∈ e.ends, (Fact.bound true b.1 b.2).Holds e f V)
    (right : e.Right := by exact Experiment.right_none rfl) : e.Holds :=
  e.holds_by f checked fits named range (.inr ⟨every, lower⟩) (fun V h decoder _ => (every_function decoder).imp fun C computes => ⟨computes, fun b hb => lines V h b hb C ()⟩) right
end

/-! ## The names of the errors -/

/-- The errors of a source and their qubits, in the order in which `rowsOf` has what they flip.  `none`: a result is flipped, or there are reports. -/
def Noise.Source.errors : Source → Option (List (List Noise.Letter) × List ℕ)
  | .fault _ qs _ outcomes => some (outcomes.map (·.1), qs)
  | _ => none
def Noise.Letter.name : Noise.Letter → String × LogicalQ.Letter
  | .I => ("I", .I)
  | .X => ("X", .X)
  | .Y => ("Y", .Y)
  | .Z => ("Z", .Z)

/-- `a, b, c`, and `a, …, e` if there are more than three. -/
def short (comma : String) (l : List String) : String := if l.length ≤ 3 then comma.intercalate l else s!"{l.headD ""}{comma}…{comma}{l.getLastD ""}"

namespace Experiment
variable (e : Experiment n)

/-- `q[0]`, for a qubit that goes in -/
def site (q : ℕ) : Option Place := e.inputs.zipIdx.findSome? fun x => match x.1.qubits.findIdx? (·.val = q) with
  | some i => some (if x.1.qubits.length = 1 then .all x.2 else .part x.2 i)
  | none => none
/-- `X(q[0])` -/
def errorAt (l : Noise.Letter) (q : ℕ) : Option Term := (e.site q).map fun p => .on [l.name.2] [p]

/-- If at every place one of the same errors on one qubit can happen, and each qubit is there once: these errors, and the qubits. -/
def errors : Option (List Noise.Letter × List ℕ) := do
  let S ← (sources (unroll e.circuit)).mapM Source.errors
  let w ← (← S.head?).1.mapM fun | [l] => some l | _ => none
  if S.all fun s => decide (s.1 = w.map ([·])) && decide (s.2.length = 1) then (if (S.flatMap (·.2)).Nodup then some (w, S.flatMap (·.2)) else none) else none

/-- What can happen at a place, if it is only one thing: an error on one qubit, or a flipped result. -/
def _root_.LogicalQ.Noise.Source.only : Source → Option String
  | .fault _ [_] _ [([l], _)] => some s!"{l.name.1} on a qubit"
  | .wrong .. => some "a flipped result"
  | _ => none
/-- `432 times X on a qubit and 216 times a flipped result` -/
def kinds : Option String := ((sources (unroll e.circuit)).mapM Source.only).map fun l =>
  " and ".intercalate (l.eraseDups.map fun x => s!"{l.count x} times {x}")

/-- `k·p/parts`, such as `p`, `2·p` or `2·p/3` -/
def _root_.LogicalQ.Found.part (f : Found) (k : ℕ) : Rate :=
  let whole (k : ℕ) : Rate := if k = 1 then .name f.parameter else .mul (.num k 0) (.name f.parameter)
  if k % f.parts = 0 then whole (k / f.parts) else .div (whole k) (.num f.parts 0)
/-- The outcomes of a place that flip something, if all of them flip the same: `X or Y on a qubit`.  `some none`: nothing flips anything. -/
def _root_.LogicalQ.Noise.Source.merged (r : Fault) : Source → Option (Option String)
  | .fault _ [_] _ outcomes =>
    match (outcomes.zip r.sets).filter fun x => x.2.1 ≠ 0 with
    | [] => some none
    | x :: l => if l.all fun y => y.2.1 = x.2.1 then some (some (" or ".intercalate ((x :: l).map fun y => String.join (y.1.1.map (·.name.1))) ++ " on a qubit")) else none
  | .wrong .. => some (if r.sets.all fun x => x.1 = 0 then none else some "a flipped result")
  | _ => none
/-- What each source of the noise flips. -/
def rowsOfNoise (f : Found) : Option (List (Source × Fault)) := (e.start []).bind fun s =>
  (f.asked.table (n + e.apart.length) s f.given (unroll e.circuit) f.operators).map ((sources (unroll e.circuit)).zip ·)
/-- For places with their own probabilities: `432 times X or Y on a qubit, each with probability 2·p/3, and 216 times a flipped result, each with probability p` -/
def ownKinds (f : Found) : Option String := (e.rowsOfNoise f).bind fun T => (T.mapM fun (x : Source × Fault) => x.1.merged x.2).map fun l =>
  let l : List (String × ℕ) := (l.filterMap id).zip f.shares
  ", and ".intercalate (l.eraseDups.map fun x => s!"{l.count x} times {x.1}, each with probability {(f.part x.2).text}")
/-- What the kernel puts together: `on each qubit X and Y flip the same, so they are one error with probability 2·p/3, and Z flips nothing` -/
def effects (f : Found) : Option String := (e.rowsOfNoise f).bind fun T =>
  let names (l : List (List Noise.Letter)) := " and ".intercalate (l.map fun w => String.join (w.map (·.name.1)))
  let qubits : List (List (List Noise.Letter) × List (List Noise.Letter) × ℕ) := T.filterMap fun x => match x.1 with
    | .fault _ [_] _ outcomes =>
      let every := outcomes.zip x.2.sets
      some ((every.filter fun y => y.2.1 ≠ 0).map (·.1.1), (every.filter fun y => y.2.1 = 0).map (·.1.1), ((every.filter fun y => y.2.1 ≠ 0).map (·.2.1)).eraseDups.length)
    | _ => none
  let nothing := (T.filter fun x => match x.1 with | .wrong .. => x.2.sets.all fun y => y.1 = 0 | _ => false).length
  match qubits.eraseDups, f.shares.head? with
  | [(same, zero, 1)], some k => some (s!"on each qubit {names same} flip the same, so they are one error with probability {(f.part k).text}" ++
      (if zero.isEmpty then "" else s!", and {names zero} flips nothing") ++ if nothing = 0 then "" else s!"; {nothing} of the flipped results flip nothing")
  | _, _ => none

/-- The set in `Flip(p) on {q[0], q[1]}`.  It is the same one for all calls with noise. -/
def on : Option (List (String × ℕ)) := match (((e.runs.flatMap (·.calls)).map (·.noise)).eraseDups.filter (· ≠ .nothing) : List Beside) with
  | [.only l] => some l
  | _ => none
/-- Of noise on all qubits: `whole` is a circuit with it, and `graph` has just its errors as edges. -/
def everywhere (f : Found) : Bool :=
  let beside (c : Call n) : Call n := { c with noise := if c.noise = .nothing then .nothing else .all }
  let turns (r : Turns n) : Turns n := { r with calls := r.calls.map beside }
  let all := { e with circuit := f.whole, runs := e.runs.map turns }
  e.noise.fitsAll e.data e.resting f.whole && all.same f.given && match (e.start []).bind fun s =>
      f.asked.table (n + e.apart.length) s f.given (unroll f.whole) f.operators with
    | some T => let own := ((T.flatMap fun r => r.sets.map (·.1)).filter (· ≠ 0)).map fun v => (v % 2 ^ f.bits, v / 2 ^ f.bits)
      let G := f.graph.map fun g => (g.dets, g.obs)
      (own.all fun x => G.contains x) && G.all fun x => own.contains x
    | none => false
/-- The errors of `whole` that are the edge `i`: `X(q[2])`. -/
def namesOf (f : Found) (i : ℕ) : List String := match { e with circuit := f.whole }.errors, (e.start []).bind fun s =>
    f.asked.table (n + e.apart.length) s f.given (unroll f.whole) f.operators with
  | some (ls, qs), some T => (qs.zip T).flatMap fun (q, r) => (ls.zip r.sets).filterMap fun (l, v, _) =>
    if f.edge i = some (v % 2 ^ f.bits, v / 2 ^ f.bits) then (e.errorAt l q).map fun t => (t.text e.before).text else none
  | _, _ => []

/-- `T ≔ …` -/
def happening (f : Found) : String :=
  let rate := s!"each with probability {f.parameter}{if f.parts = 1 then "" else s!"/{f.parts}"}"
  if !f.shares.isEmpty then match e.ownKinds f with
    | some l => s!"out of {l}, independent"
    | none => s!"at most one at each of {f.places.length} places, independent at different places" else
  match e.errors with
  | some ([l], qs) => s!"out of {short ", " (qs.map fun q => ((e.errorAt l q).map fun t => (t.text e.before).text).getD "?")}, {rate}, independent"
  | some (ls, qs) => s!"at most one of {comma (ls.map (·.name.1))} on each of {short ", " (qs.map fun q => ((e.site q).map (·.text e.before)).getD "?")}, " ++
      s!"{rate}, independent on different qubits"
  | none => match e.kinds with
    | some l => s!"out of {l}, {rate}, independent"
    | none => s!"at each of {f.places.length} places at most one of {f.errors}, {rate}, independent at different places"

/-- The errors at all places together, and the logical operator that this is: `X(q[0])·X(q[1])·X(q[2]) = X̄(q)` -/
def together : String := match e.errors with
  | some ([l], qs) => match qs.mapM (e.errorAt l) with
    | some (t :: ts) =>
      let A := ts.foldl .mul t
      let names := e.inputs.zipIdx.flatMap fun x => match x.1.code with
        | some c => (if (Rows.X c).length = 1 then [none] else (List.range (Rows.X c).length).map some).flatMap fun i => [Term.xbar i x.2, .ybar i x.2, .zbar i x.2]
        | none => []
      let same := names.find? fun L => match compared e.before A L with
        | some c => c.operator = [] && c.sum = 0 && !c.sign
        | none => false
      short "·" ((t :: ts).map fun t => (t.text e.before).text) ++ ((same.map fun L => s!" = {(L.text e.before).text}").getD "")
    | _ => "?"
  | _ => "the errors at all places"
end Experiment

/-- An operator without its signs.  `none`: it is only a sign. -/
def Term.unsigned : Term → Option Term
  | .one | .sign _ => none
  | .neg t => t.unsigned
  | .mul s t => match s.unsigned, t.unsigned with
    | some a, some b => some (.mul a b)
    | some a, none | none, some a => some a
    | none, none => none
  | t => some t
/-- What `T` has to change, so that the bit of `L(T)` for a comparison is 1. -/
def Event.changes (ports : List (Port n)) : Event → List String
  | .same A B | .differ A B => [s!"the sign of {((Term.mul A B).unsigned.map fun t => (t.text ports).text).getD "1"}"]
  | .equal a b | .unequal a b => [s!"whether {((Bit.eq a b).text ports).text}"]
  | .not φ => φ.changes ports
  | .and φ χ | .or φ χ => φ.changes ports ++ χ.changes ports
  | .any _ a more φ | .all _ a more φ => (List.range (more + 1)).flatMap fun j => (φ (a + j)).changes ports
/-- `L(T)[k] ≔ …`, where the first comparison has the number `k`.  For a range of numbers with one comparison each, where bit `i` is for the number `i`, it is one row.  `one`: there is
only this comparison. -/
def Event.rows (ports : List (Port n)) (one : Bool) : Event → ℕ → List String
  | .not φ, k => φ.rows ports one k
  | .and φ χ, k | .or φ χ, k => φ.rows ports one k ++ χ.rows ports one (k + φ.count)
  | .any i a more φ, k | .all i a more φ, k =>
    if k = a && (List.range (more + 1)).all fun j => (φ (a + j)).count = 1 then
      [ranged ports i a more (fun k => row k ((φ k).changes ports)) ++ s!", for each {over i a more}"]
    else (List.range (more + 1)).flatMap fun j => (φ (a + j)).rows ports one (k + before φ a j)
  | φ, k => [row k (φ.changes ports)]
where row (k : ℕ) (l : List String) : String := s!"L(T){if one then "" else s!"[{k}]"} ≔ 1 if T changes {comma l}, otherwise 0"

/-! ## The text of the lines -/

namespace Fact
variable (e : Experiment n) (f : Found)
/-- The names at the end, where `L(T)` stands for the answer. -/
def effect : List (Port (n + e.apart.length)) := e.outputs.map (·.up _) ++ e.references ++ e.known e.size ++
  [{ name := "L(T)", bits := (List.range e.answer.2).map fun i => .sum (2 ^ (e.size + e.bits.length + i)) }]
/-- The comparisons of an event as equations.  The bit `k` of the answer has to be for the comparison `k`. -/
def equations (ports : List (Port (n + e.apart.length))) : Event → List String
  | .same A B | .differ A B => [((A.text ports).text ++ " = " ++ (B.text ports).text)]
  | .equal a b | .unequal a b => [((Bit.eq a b).text ports).text]
  | .not φ => equations ports φ
  | .and φ χ | .or φ χ => equations ports φ ++ equations ports χ
  | .any i a more φ | .all i a more φ => (List.range (equations ports (φ a)).length).map fun l =>
    s!"∀ {Event.over i a more}, {Event.ranged ports i a more fun k => (equations ports (φ k)).getD l "?"}"
def apart (T : String) : String := if f.full then s!"L({T}) ≠ L(T)" else s!"for each c, E with T or with {T}"
def sign : Sign → String
  | .eq => "="
  | .le => "≤"
  | .ge => "≥"
/-- A line about all decoders is about those that get the same bits as this one: what else has been measured, they do not know. -/
def everyOne : String := s!"for every decoder that reads {e.gets}"
def front (every : Bool) : String := if every then s!"{everyOne e}: " else ""
/-- What the program does, and what the errors change of it -/
def flowText (ends : List String := equations e (effect e) e.event) : String :=
  s!"{(e.text.drop 2).headD "?"} {e.call} with errors T \{ {comma (s!"{e.gets} = ∂T" :: ends)} }"
def text : Fact → String
  | flow => if (List.range f.asked.parts.length).all fun k => (f.asked.parts.map (·.answer)).getD k [] = [k] then flowText e else "?"
  | answers t => s!"∀ T, |T| ≤ {t}: \{ s = ∂T } {e.decoded} \{ c = L(T) }"
  | given t Z => s!"∀ T ⊆ g{if t.isNone && Z.isEmpty then "" else ", "}{" ∧ ".intercalate ((t.map (s!"|T| ≤ {·}")).toList ++ Z.map (s!"T[{·}] = 0"))}: \{ s = ∂T } {e.decoded} \{ c = L(T) }"
  | absent Z => s!"∀ T: {" ∧ ".intercalate (Z.map (s!"T[{·}] = 0"))}"
  | others t => s!"∀ T, |T| > {t}: ∃ T' ⊆ g, |T'| ≤ {t}, ∂T' = ∂T, {if f.full then "L(T') ≠ L(T)" else "E for T with c = L(T')"}"
  | lighter A t => s!"∀ T, {A.text}: ∃ T', |T'| ≤ {t}, ∂T' = ∂T, {if f.full then "L(T') ≠ L(T)" else "E for T with c = L(T')"}"
  | happens A => s!"∀ T, {A.text}: \{ s = ∂T } {e.decoded} \{ E }"
  | decided A => s!"∀ T: \{ s = ∂T } {e.decoded} \{ E ⇔ {A.text} }"
  | sum A q => s!"ℙ[ {A.text} ] = {q.text}"
  | opposite _ => s!"A ≔ {e.together}; for every T: ∂(T·A) = ∂T, {apart f "T·A"}, |T·A| = {f.places.length} − |T|"
  | groups few more m => s!"∀ T, |T| = {more}: ∃ T', |T'| = {few}, ∂T' = ∂T, {apart f "T'"}; at most {m} such T have the same ∂T"
  | bound every s q => s!"{front e every}ℙ[E] {sign s} {q.short}"
  | over every s A q => s!"{front e every}ℙ[E] {sign s} ℙ[ {A.text} ] = {q.text}"
end Fact

/-- The lines above a derivation: what `E`, `T`, `|T|`, `∂T`, `L(T)` and `g` are. -/
def Found.text (e : Experiment n) (f : Found) : List String :=
  let d := e.gets
  [s!"E ≔ {(e.event.text e.after).text}",
    s!"T ≔ the errors that happen, {e.happening f}",
    "|T| ≔ the number of errors in T",
    s!"∂T ≔ the bits of {d} that T flips"] ++
  e.event.rows e.after (e.event.count = 1) 0 ++
  let edges := s!"a vertex for each bit of {d}, an edge for each error that flips something"
  -- A derivation from families of sets has no graph.
  if f.graph.isEmpty && !f.places.isEmpty then [] else
  [if !e.partly then (if f.drawn then s!"g ≔ the graph of these errors: {edges}" else "?") else match e.on, e.everywhere f with
    | some l, true => s!"g ≔ the graph of {e.noiseText} on all qubits of {comma (e.inputs.map (·.name))}: {edges}; the errors happen only on {
        comma (l.map fun x => s!"{x.1}[{x.2}]")}"
    | _, _ => "?"] ++
  f.named.map fun i => match e.namesOf f i with
    | [x] => s!"T[{i}] ≔ 1 if {x} is in T, otherwise 0"
    | _ => "?"
end LogicalQ
