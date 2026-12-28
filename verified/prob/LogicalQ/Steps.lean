import LogicalQ.Experiment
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

namespace Found
variable (f : Found)
def bits : ℕ := f.asked.bits.length
/-- What the errors flip: bits that the decoder gets, and comparisons of the event. -/
def edges : List (ℕ × ℕ) := (f.places.flatten.filter (· ≠ 0)).map fun v => (v % 2 ^ f.bits, v / 2 ^ f.bits)
/-- **The graph is that of these errors**: each error that flips something is an edge, each edge is such an error, and its vertices are the bits that the
decoder gets. -/
def drawn : Bool := let G := f.graph.map fun g => (g.dets, g.obs)
  (f.edges.all fun x => G.contains x) && G.all fun x => f.edges.contains x
/-- All vectors of `k` bits. -/
def vectors : ℕ → List (List Bool)
  | 0 => [[]]
  | k + 1 => (vectors k).flatMap fun l => [false :: l, true :: l]
theorem mem_vectors : ∀ {k : ℕ} {x : List Bool}, x.length = k → x ∈ vectors k
  | 0, x, h => by rw [List.length_eq_zero_iff.1 h]; exact List.mem_singleton.2 rfl
  | k + 1, a :: l, h => List.mem_flatMap.2 ⟨l, mem_vectors (by simpa using h), by cases a <;> simp⟩

/-- The checks: the circuit is the program, the table of errors has these places, and without errors nothing is flipped, whatever `x` is. -/
def checked (e : Experiment n) : Bool :=
  e.same f.given && decide (e.asked = some (f.asked, f.operators)) &&
  (vectors e.bits.length).all fun x => match e.start x, steps f.given (clean (unroll e.circuit)) with
    | some start, some c => f.asked.settled start c f.operators &&
      match f.asked.table (n + e.apart.length) start f.given (unroll e.circuit) f.operators with
      | some T => placesOf T (f.asked.bits.length + f.asked.parts.length) [(f.parameter, 1, 1, 1)] f.parts f.errors f.most.1 f.most.2 f.places
      | none => false
    | _, _ => false

/-- The errors and their probabilities. -/
noncomputable def sources (V : Values) : Sources := same (V.number f.parameter / f.parts) f.places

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
def Many.text : Many → String
  | more t => s!"|T| > {t}"
  | just t => s!"|T| = {t}"

/-- What a line of the derivation says. -/
inductive Fact
  /-- With the errors `T`, the decoder gets `∂T`, and the operators have the values that `L(T)` says. -/
  | flow
  /-- `∀ T, |T| ≤ t: { s = ∂T } decoder { c = L(T) }` -/
  | answers (t : ℕ)
  /-- `ℙ[ |T| > t ] = q` -/
  | sum (A : Many) (q : Rate)
  /-- Errors `A` at all places flip nothing that the decoder gets, and the logical operators `o`. -/
  | opposite (o : ℕ)
  /-- For each `T` with `|T| = more` there is a `T'` with `|T'| = few`, the same syndrome, and another logical effect; at most `m` such `T` have the same syndrome. -/
  | groups (few more m : ℕ)
  /-- `ℙ[E] ⋈ q`, for this decoder or for every decoder -/
  | bound (every : Bool) (s : Sign) (q : Rate)

section
variable (e : Experiment n) (f : Found)

open Classical in
def Fact.Holds (V : Values) : Fact → Prop
  | flow => ∀ x : List Bool, x.length = e.bits.length → ∃ start c, e.start x = some start ∧ steps f.given (clean (unroll e.circuit)) = some c ∧
      ∀ (φ : Asked.Event) (decoder : ℕ → Option ℕ) (ψ : ScalerCore.Clifford.State) (E : Errors), start.Of (n + e.apart.length) ψ →
        born (n + e.apart.length) f.operators ({ f.asked with event := φ }.holds decoder) (finalState (n + e.apart.length) start c E ψ) =
          if { f.asked with event := φ }.of decoder (f.asked.flips (n + e.apart.length) start c f.operators E) = true then 1 else 0
  | answers t => ∀ T, Possible (f.sources V) T → T.count ≤ t → Answer f.bits e.decoder.promising () T (· = T.logical f.bits)
  | sum A q => ℙ (f.sources V) (A.Holds ·) = q.at V
  | opposite o => (∃ l, f.places = single l ∧ all l = 2 ^ f.bits * o) ∧
      ∀ T S : Happened, S.logical f.bits = T.logical f.bits ^^^ o → ∀ c, f.asked.run ⟨T, c⟩ ∨ f.asked.run ⟨S, c⟩
  | groups few more m => inGroups f.one f.bits few more m (everyCase f.places) = true ∧ f.asked.within f.asked.parts.length = true
  | bound true s q => ∀ {X : Type} (C : DecoderProof.IR.Decoder X) (words : X), Derives (f.sources V) f.bits C words f.asked.run s (q.at V)
  | bound false s q => Derives (f.sources V) f.bits e.decoder.promising () f.asked.run s (q.at V)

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
    (size : ∀ l ∈ f.places, l.length = f.errors) (drawn : f.drawn = true) : (Fact.answers t).Holds e f V := by
  refine Answer.of_right right enough size fun l hl v hv => or_iff_not_imp_left.2 fun h => ?_
  simp only [Found.drawn, Bool.and_eq_true, List.all_eq_true] at drawn
  exact List.contains_iff_mem.1 (drawn.1 _ (List.mem_map_of_mem (List.mem_filter.2 ⟨List.mem_flatten.2 ⟨l, hl, hv⟩, by simpa using h⟩)))

/-- **H-sum** -/
theorem H_more {t : ℕ} {q : Rate} (size : ∀ l ∈ f.places, l.length = f.errors) (h : ∑ k ∈ Finset.Icc (t + 1) f.places.length,
    f.places.length.choose k * (f.errors * (V.number f.parameter / f.parts)) ^ k * (1 - f.errors * (V.number f.parameter / f.parts)) ^ (f.places.length - k) = q.at V) :
    (Fact.sum (.more t) q).Holds e f V := (prob_more size t).trans h
theorem H_just {k : ℕ} {q : Rate} (size : ∀ l ∈ f.places, l.length = f.errors) (h : f.places.length.choose k * (f.errors * (V.number f.parameter / f.parts)) ^ k *
    (1 - f.errors * (V.number f.parameter / f.parts)) ^ (f.places.length - k) = q.at V) : (Fact.sum (.just k) q).Holds e f V := (prob_at size k).trans h

/-- **H-promise**: with at most `t` errors the answer is `L(T)`, and then the event does not happen. -/
theorem H_promise {t : ℕ} {q : Rate} (never : f.asked.never = true) (_ : Fact.flow.Holds e f V) (promise : (Fact.answers t).Holds e f V)
    (sum : (Fact.sum (.more t) q).Holds e f V) : (Fact.bound false .le q).Holds e f V :=
  .promise (A := fun T => T.count ≤ t) (fun T h few => (promise T h few).weaken fun _ c => Asked.never_right never c)
    (.upper (by simp) (fun _ h => not_le.1 h) (.sum fun T => t < T.count) (le_of_eq sum))

/-- The table of errors: all of them together. -/
theorem H_opposite {o : ℕ} {l : List ℕ} (h : f.places = single l) (all : all l = 2 ^ f.bits * o) (one : f.asked.oneOf f.asked.parts.length o = true) :
    (Fact.opposite o).Holds e f V := ⟨⟨l, h, all⟩, Asked.oneOf_right one⟩

/-- **H-twins**: `T` and `T ⊕ A` have the same syndrome, so no decoder can tell them apart, and the one with fewer errors is more likely. -/
theorem H_twins {o t : ℕ} {q : Rate} (h0 : 0 ≤ V.number f.parameter / f.parts) (h1 : V.number f.parameter / f.parts ≤ 1 / 2) (ht : f.places.length / 2 = t)
    (_ : Fact.flow.Holds e f V) (opposite : (Fact.opposite o).Holds e f V) (sum : (Fact.sum (.more t) q).Holds e f V) : (Fact.bound true .ge q).Holds e f V := by
  obtain ⟨⟨l, h, logical⟩, one⟩ := opposite
  intro X C words
  have half : Derives (f.sources V) f.bits C words f.asked.run .ge (ℙ (f.sources V) fun T => f.places.length / 2 < T.count) := by
    unfold Found.sources
    rw [h, single_length]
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
    (_ : Fact.flow.Holds e f V) (groups : (Fact.groups few more m).Holds e f V) (sum : (Fact.sum (.just more) q).Holds e f V) :
    (Fact.bound true .ge q).Holds e f V := fun {X} C words =>
  .lower (by simp) (fun _ h => h) (Derives.groups size groups.1 (fun _ _ h => Asked.one_right groups.2 h) ne h0 h1 less) (le_of_eq (Eq.symm sum))

/-- **H-weaken** -/
theorem H_above {q r : Rate} (h : q.at V ≤ r.at V) (bound : (Fact.bound false .le q).Holds e f V) : (Fact.bound false .le r).Holds e f V :=
  .upper (by simp) (fun _ h => h) bound h
theorem H_below {q r : Rate} (h : r.at V ≤ q.at V) (bound : (Fact.bound true .ge q).Holds e f V) : (Fact.bound true .ge r).Holds e f V :=
  fun C words => .lower (by simp) (fun _ h => h) (bound C words) h

/-- What is true for every decoder is true for this one. -/
theorem H_every {s : Sign} {q : Rate} (h : (Fact.bound true s q).Holds e f V) : (Fact.bound false s q).Holds e f V := h _ _

/-- **H-both** -/
theorem H_both {a b q : Rate} (ha : a.at V = q.at V) (hb : b.at V = q.at V) (above : (Fact.bound false .le a).Holds e f V) (below : (Fact.bound true .ge b).Holds e f V) :
    (Fact.bound false .eq q).Holds e f V := by
  simp only [Fact.Holds, ha] at above
  simp only [Fact.Holds, hb] at below
  exact .both above (below _ _)

/-- **From the last lines to the assertion**, by Born's rule. -/
theorem Experiment.holds (e : Experiment n) (f : Found) (checked : f.checked e = true) (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit))
    (sound : e.decoder.sound = true) (sized : e.decoder.sized = true) (named : ∀ V, (e.noise.values V).number f.parameter = V.number f.parameter)
    (range : ∀ V, e.InRange V → 0 ≤ V.number f.parameter ∧ V.number f.parameter ≤ f.most.1 / f.most.2)
    (lines : ∀ V, e.InRange V → ∀ b ∈ e.ends, (Fact.bound false b.1 b.2).Holds e f V) : e.Holds := by
  have all := checked
  simp only [Found.checked, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at all
  refine ⟨f.given, f.asked, f.operators, all.1.1, all.1.2, fun V fits_V inside x hx => ?_⟩
  have h := all.2 x (Found.mem_vectors hx)
  split at h
  · rename_i start c h1 h2
    simp only [Bool.and_eq_true] at h
    obtain ⟨h3, h4⟩ := h
    split at h4
    · rename_i T h5
      refine ⟨start, h1, fun b hb => ?_⟩
      obtain ⟨h0, h6⟩ := range V inside
      exact (lines V inside b hb).ends (fun s o => DecoderProof.IR.Tabled.answers_iff sound sized) fits h5
        (fun c' hc => by rw [h2] at hc; exact Option.some.inj hc ▸ h3) h4 fits_V (by simp [Terms.Right, named]) h0 h6
    · simp at h4
  · simp at h
end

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
def apart : String := if f.full then "L(T') ≠ L(T)" else "for each c, E with T or with T'"
def text : Fact → String
  | flow => let input := (e.text.drop 2).headD "?"
    if (List.range f.asked.parts.length).all fun k => (f.asked.parts.map (·.answer)).getD k [] = [k] then
      s!"{input} {e.call} with errors T \{ {Experiment.comma (s!"{(port e.outputs e.reads).name} = ∂T" :: equations e (effect e) e.event)} }"
    else "?"
  | answers t => s!"∀ T, |T| ≤ {t}: \{ s = ∂T } {e.decoded} \{ c = L(T) }"
  | sum A q => s!"ℙ[ {A.text} ] = {q.text}"
  | opposite _ => s!"A ≔ errors at all {f.places.length} places, T' ≔ T ⊕ A: ∂T' = ∂T, {apart f}"
  | groups few more m => s!"∀ T, |T| = {more}: ∃ T', |T'| = {few}, ∂T' = ∂T, {apart f}; at most {m} such T have the same ∂T"
  | bound every s q => s!"{if every then "for every decoder: " else ""}ℙ[E] {match s with | .eq => "=" | .le => "≤" | .ge => "≥"} {q.text}"
end Fact

/-- The lines above a derivation: what `E`, `T` and `g` are. -/
def Found.text (e : Experiment n) (f : Found) : List String :=
  [s!"E ≔ {(e.event.text e.after).text}",
    s!"T ≔ the errors: at each of {f.places.length} places " ++ if f.errors = 1 then s!"one with probability {f.parameter}{over}" else
      s!"at most one of {f.errors}, each with probability {f.parameter}{over}",
    if f.drawn then s!"g ≔ the graph of these errors: a vertex for each bit of {(port e.outputs e.reads).name}, an edge for each error that flips something" else "?"]
where over := if f.parts = 1 then "" else s!"/{f.parts}"
end LogicalQ
