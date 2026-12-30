import LogicalQ.StepsSets
import LogicalQ.FirstSets
/-!
# The exact rate for a small code and a decoder that finds the first smallest set

Several smallest sets of errors can have the same syndrome.  If the decoder promises which one its answer is, then the errors decide whether the event happens, and both ends
are one number.  The lines are those of `StepsFewest.lean`, and these.

| rule | says |
|---|---|
| H-decoder | the promise: the answer is what the first smallest set with this syndrome flips |
| H-weaken | so for the errors `T` the event is a statement about `T`, such as `E ⇔ \|e(T)\| ≥ 2`: the kernel looks at each `T` and at the first smallest set for its syndrome |
| H-sum | how likely this statement is |
| H-promise | so this is the rate of the event |
-/
namespace LogicalQ
open Noise
open DecoderProof (Graph)
variable {n : ℕ}

/-- The answers of the decoder, and what the event says about the errors. -/
structure FirstSet where
  /-- the errors, in the order of `Found.places` -/
  graph : Graph
  /-- The decoder promises an answer for so many errors. -/
  most : ℕ
  /-- For each syndrome: the first smallest set of edges of the decoder's graph, as the bits of a number, and what it flips that the event compares. -/
  firsts : Firsts
  /-- For each qubit its places, as the bits of a number -/
  parts : List ℕ := []
  /-- The event happens if so many qubits have an odd number of errors. -/
  least : ℕ := 0
  /-- A name for the probability that a qubit has an odd number of errors, and this probability -/
  name : String := ""
  chance : Rate := .num 0 0

/-- What a line of the derivation says. -/
inductive FirstFact
  /-- a line of `StepsFewest.lean` -/
  | fewest (a : FewestFact)
  /-- `{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → |C| < |T| ∨ (|C| = |T| ∧ C ≼ T) }` -/
  | first
  /-- `∀ T: { s = ∂T } ↦ { E ⇔ |e(T)| ≥ least }` -/
  | odd
  /-- `∀ T: { s = ∂T } ↦ { E ⇔ E for T and the answer in the text }`, and for so many `T` with `k` errors it happens. -/
  | known (counts : List ℕ)
  /-- `ℙ[ |e(T)| ≥ least ] = q`, where each qubit is in `e(T)` with the probability `chance` -/
  | size (q : Rate)
  /-- `ℙ[E] = q = value`, where `q` can use the short name.  With `qubits` it is `ℙ[E] = ℙ[ |e(T)| ≥ least ] = q`. -/
  | exact (qubits : Bool) (q value : Rate)

section
variable (e : Experiment n) (f : Found) (S : FirstSet)

/-- What `StepsFewest.lean` needs: the errors, and for how many of them there is an answer. -/
def FirstSet.unseen : Unseen := { graph := S.graph, most := S.most, half₁ := 0, many₁ := 0, half₂ := 0, many₂ := 0, sets₁ := [], sets₂ := [] }
/-- `|e(T)|`: how many qubits have an odd number of errors -/
def FirstSet.odd (T : Happened) : ℕ := S.parts.countP fun m => T.hits m.testBit % 2 == 1
/-- The same for errors that are the bits of a number -/
def FirstSet.oddIn (x : ℕ) : ℕ := S.parts.countP fun m => manyBits S.graph.length (x &&& m) % 2 == 1
/-- The event for errors that flip `v`, with the answer that stands in the text -/
def FirstSet.happens (v : ℕ) : Bool := f.asked.at (v / 2 ^ f.bits) (S.firsts.answer (v % 2 ^ f.bits))
/-- What the kernel compares: the event, and the number of qubits with an odd number of errors. -/
def FirstSet.oddFit : Bool := (List.range (2 ^ S.graph.length)).all fun x => let v := flipBits (outputs S.graph f.bits) x
  (S.firsts.answer (v % 2 ^ f.bits)).isSome && S.happens f v == Nat.ble S.least (S.oddIn x)
/-- There is an answer for each syndrome. -/
def FirstSet.allThere : Bool := (List.range (2 ^ S.graph.length)).all fun x => (S.firsts.answer (flipBits (outputs S.graph f.bits) x % 2 ^ f.bits)).isSome
/-- For so many sets with `0, 1, …` errors this holds. -/
def FirstSet.count (g : ℕ → Bool) : List ℕ :=
  (List.range (S.graph.length + 1)).map fun k => (List.range (2 ^ S.graph.length)).countP fun x => manyBits S.graph.length x == k && g x
/-- The values with the short name -/
noncomputable def FirstSet.values (V : Values) : Values := V.let_ S.name (S.chance.at V)
/-- `Σ m[k]·pᵏ·(1 − p)ⁿ⁻ᵏ` -/
noncomputable def FirstSet.sum (V : Values) (m : List ℕ) : ℝ := poly S.graph.length (f.rate V) (fun k => m.getD k 0) S.graph.length

def FirstFact.Holds (V : Values) : FirstFact → Prop
  | fewest a => a.Holds e f S.unseen V
  | first => e.decoder.promising.First f.graph f.bits
  | odd => ∀ T, Possible (f.sources V) T → Answer f.bits e.decoder.promising () T fun c => f.asked.run ⟨T, some c⟩ ↔ S.least ≤ S.odd T
  | known counts => (∀ T, Possible (f.sources V) T → Answer f.bits e.decoder.promising () T fun c => f.asked.run ⟨T, some c⟩ ↔ S.happens f T.flips = true) ∧
      S.count (fun x => S.happens f (flipBits (outputs S.graph f.bits) x)) = counts
  | size q => (∀ m ∈ S.parts, ℙ (f.sources V) (fun T => T.hits m.testBit % 2 = 1) = S.chance.at V) ∧ ℙ (f.sources V) (S.least ≤ S.odd ·) = q.at (S.values V)
  | exact qubits q value => (qubits = true → ℙ (f.sources V) (S.least ≤ S.odd ·) = q.at (S.values V)) ∧ q.at (S.values V) = value.at V ∧ Derives (f.sources V) f.bits e.decoder.promising () f.asked.run .eq (value.at V)

/-! ## The rules -/
variable {e f S} {V : Values}

/-- **H-decoder**: the answer is what the first smallest set flips -/
theorem H_decoder_first (promised : e.decoder.promising.First f.graph f.bits) : FirstFact.first.Holds e f S V := promised

theorem fromBits_hits {W : List ℕ} {x m : ℕ} : (fromBits W x).hits m.testBit = manyBits W.length (x &&& m) := by
  have can : Possible (same (0 : ℝ) (single W)) (fromBits W x) := fromBits_possible
  rw [can.hits, manyBits_eq]
  refine size_congr fun j hj => ?_
  rw [Nat.testBit_and]
  have := chosen_at (i := 0) (x := x.testBit) hj
  rw [Nat.zero_add] at this
  rw [fromBits, this]

theorem FirstSet.odd_eq {x : ℕ} : S.odd (fromBits (outputs S.graph f.bits) x) = S.oddIn x := by
  have len : (outputs S.graph f.bits).length = S.graph.length := List.length_map _
  simp only [FirstSet.odd, FirstSet.oddIn, fromBits_hits, len]

theorem FirstSet.fits_sources (h : S.unseen.fits f = true) : f.sources V = same (f.rate V) (single (outputs S.graph f.bits)) := Unseen.fits_sources h

/-- What the decoder answers for the errors `T`. -/
theorem FirstSet.answer (h : S.unseen.fits f = true) (fit : firstsFit f.graph f.bits S.most S.firsts = true) (first : FirstFact.first.Holds e f S V)
    (answers : (FirstFact.fewest .answers).Holds e f S V) {T : Happened} (some' : (S.firsts.answer (T.syndrome f.bits)).isSome = true) :
    Answer f.bits e.decoder.promising () T fun c => f.asked.run ⟨T, some c⟩ ↔ S.happens f T.flips = true := by
  obtain ⟨c, hc⟩ := Option.isSome_iff_exists.1 some'
  refine (Answer.first (Unseen.fits_iff h).2.2.2 fit first answers hc).weaken fun o is => ?_
  subst is
  show f.asked.at (T.logical f.bits) (some o) = true ↔ f.asked.at (T.logical f.bits) (S.firsts.answer (T.syndrome f.bits)) = true
  rw [hc]

/-- **H-weaken**: the kernel compares each set of errors with the first smallest set for its syndrome -/
theorem H_weaken_odd (h : S.unseen.fits f = true) (fit : firstsFit f.graph f.bits S.most S.firsts = true) (every : S.oddFit f = true)
    (_ : (FirstFact.fewest (.fact .flow)).Holds e f S V) (first : FirstFact.first.Holds e f S V) (answers : (FirstFact.fewest .answers).Holds e f S V) :
    FirstFact.odd.Holds e f S V := by
  intro T hT
  rw [FirstSet.fits_sources h] at hT
  obtain ⟨x, hx, rfl, -⟩ := hT.number
  have len : (outputs S.graph f.bits).length = S.graph.length := List.length_map _
  have here := List.all_eq_true.1 every x (List.mem_range.2 (by rw [← len]; exact hx))
  simp only [Bool.and_eq_true, beq_iff_eq] at here
  refine (FirstSet.answer h fit first answers (by rw [Happened.syndrome, fromBits_flips]; exact here.1)).weaken fun c is => is.trans ?_
  rw [fromBits_flips, here.2, Nat.ble_eq]
  exact iff_of_eq (congrArg (S.least ≤ ·) FirstSet.odd_eq.symm)

/-- **H-search**: the kernel counts the sets of errors for which the event happens, with the answer in the text -/
theorem H_known {counts : List ℕ} (h : S.unseen.fits f = true) (fit : firstsFit f.graph f.bits S.most S.firsts = true) (every : S.allThere f = true)
    (count : S.count (fun x => S.happens f (flipBits (outputs S.graph f.bits) x)) = counts) (_ : (FirstFact.fewest (.fact .flow)).Holds e f S V)
    (first : FirstFact.first.Holds e f S V) (answers : (FirstFact.fewest .answers).Holds e f S V) : (FirstFact.known counts).Holds e f S V := by
  refine ⟨fun T hT => ?_, count⟩
  rw [FirstSet.fits_sources h] at hT
  obtain ⟨x, hx, rfl, -⟩ := hT.number
  have len : (outputs S.graph f.bits).length = S.graph.length := List.length_map _
  have here := List.all_eq_true.1 every x (List.mem_range.2 (by rw [← len]; exact hx))
  exact FirstSet.answer h fit first answers (by rw [Happened.syndrome, fromBits_flips]; exact here)

/-- How likely an event about the errors is, if its sets are counted. -/
theorem FirstSet.prob (h : S.unseen.fits f = true) {A : Happened → Prop} {g : ℕ → Bool} {m : List ℕ} (count : S.count g = m)
    (is : ∀ x, g x = true ↔ A (fromBits (outputs S.graph f.bits) x)) : ℙ (f.sources V) A = S.sum f V m := by
  have len : (outputs S.graph f.bits).length = S.graph.length := List.length_map _
  rw [FirstSet.fits_sources h, prob_count fun x _ => is x, len, FirstSet.sum]
  unfold poly
  refine congrArg List.sum (List.map_congr_left fun k hk => ?_)
  simp only [← count, FirstSet.count]
  rw [List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range (List.mem_range.1 hk), Option.map_some, Option.getD_some]

/-- **H-sum** for the qubits with an odd number of errors -/
theorem H_sum_odd {one two : List ℕ} {q : Rate} (h : S.unseen.fits f = true) (ones : S.parts.all (fun m => decide (S.count (fun x => manyBits S.graph.length (x &&& m) % 2 == 1) = one)) = true)
    (twos : S.count (fun x => Nat.ble S.least (S.oddIn x)) = two) (chance : S.sum f V one = S.chance.at V) (value : S.sum f V two = q.at (S.values V)) :
    (FirstFact.size q).Holds e f S V := by
  have len : (outputs S.graph f.bits).length = S.graph.length := List.length_map _
  refine ⟨fun m hm => ?_, ?_⟩
  · rw [← chance]
    exact FirstSet.prob h (of_decide_eq_true (List.all_eq_true.1 ones m hm)) fun x => by rw [fromBits_hits, len, beq_iff_eq]
  · rw [← value]
    exact FirstSet.prob h twos fun x => by rw [FirstSet.odd_eq, Nat.ble_eq]

/-- **H-promise**: the event is a statement about the errors, so it is as likely as this one -/
theorem H_promise_odd {q value : Rate} (same : q.at (S.values V) = value.at V) (odd : FirstFact.odd.Holds e f S V) (size : (FirstFact.size q).Holds e f S V) :
    (FirstFact.exact true q value).Holds e f S V := ⟨fun _ => size.2, same, .decided odd (size.2.trans same)⟩

/-- **H-promise** with the counted sets -/
theorem H_promise_known {counts : List ℕ} {q value : Rate} (h : S.unseen.fits f = true) (same : q.at (S.values V) = value.at V) (sum : S.sum f V counts = value.at V)
    (known : (FirstFact.known counts).Holds e f S V) : (FirstFact.exact false q value).Holds e f S V :=
  ⟨nofun, same, .decided known.1 ((FirstSet.prob h known.2 fun x => by rw [fromBits_flips]).trans sum)⟩

/-- **H-weaken** for an exact rate: the same number in other words, or an end -/
theorem H_same {qubits : Bool} {q value r : Rate} (same : value.at V = r.at V) (exact' : (FirstFact.exact qubits q value).Holds e f S V) :
    (FirstFact.fewest (.fact (.bound false .eq r))).Holds e f S V := by
  have := exact'.2.2
  rwa [same] at this
theorem H_exact_above {qubits : Bool} {q value r : Rate} (le : value.at V ≤ r.at V) (exact' : (FirstFact.exact qubits q value).Holds e f S V) :
    (FirstFact.fewest (.fact (.bound false .le r))).Holds e f S V := .upper (s := .eq) (by simp) (fun _ => id) exact'.2.2 le
theorem H_exact_below {qubits : Bool} {q value r : Rate} (le : r.at V ≤ value.at V) (exact' : (FirstFact.exact qubits q value).Holds e f S V) :
    (FirstFact.fewest (.fact (.bound false .ge r))).Holds e f S V := .lower (s := .eq) (by simp) (fun _ => id) exact'.2.2 le

/-- What a short name means. -/
theorem let_here {x : String} {r : ℝ} : (V.let_ x r).number x = r := if_pos rfl
theorem let_other {x y : String} {r : ℝ} (h : y ≠ x) : (V.let_ x r).number y = V.number y := if_neg h
end

/-! ## The text of the lines -/

/-- For each qubit with an error the places of these errors, as the bits of a number -/
def Experiment.onQubits (e : Experiment n) : List ℕ :=
  let at' := (sources (unroll e.circuit)).zipIdx.filterMap fun x => match x.1 with
    | .fault _ [q] _ _ => some (q, 2 ^ x.2)
    | _ => none
  (at'.map (·.1)).eraseDups.map fun q => ((at'.filter (·.1 = q)).map (·.2)).sum

namespace FirstFact
variable (e : Experiment n) (f : Found) (S : FirstSet)
def text : FirstFact → String
  | fewest a => a.text e f S.unseen
  | first => s!"\{ any s } {e.decoded} \{ c = ⊥ ∨ ∃ C, C is the first smallest set with ∂C = s ∧ c = L(C) }"
  | odd => s!"∀ T: \{ s = ∂T } {e.decoded} \{ E ⇔ |e(T)| ≥ {S.least} }"
  | known counts =>
    let some' := counts.zipIdx.filterMap fun x => if x.1 = 0 then none else some s!"{x.1} with |T| = {x.2}"
    s!"for c = L(C) of the first smallest set C with ∂C = ∂T: E holds for no T{if some'.isEmpty then "" else s!" except {comma some'}"}"
  | size q => s!"ℙ[ i ∈ e(T) ] = {S.name} for each qubit i, and ℙ[ |e(T)| ≥ {S.least} ] = {q.text}"
  | exact qubits q _ => s!"ℙ[E] = {if qubits then s!"ℙ[ |e(T)| ≥ {S.least} ] = " else ""}{q.text}"
end FirstFact

/-- Which numbers the edges of g have. -/
def Found.numbers (e : Experiment n) (f : Found) : String := match e.rowsOfNoise f with
  | none => "?"
  | some T =>
    let rows (result : Bool) := (T.filter fun x => (match x.1 with | .wrong .. => true | _ => false) = result).flatMap fun x => (x.2.sets.map (·.1)).filter (· ≠ 0)
    if (rows true ++ rows false).map (fun v => (v % 2 ^ f.bits, v / 2 ^ f.bits)) ≠ f.graph.map (fun g => (g.dets, g.obs)) then "?" else
    s!"numbers of the edges of g ≔ {if (rows true).isEmpty then "" else "first the flipped results, then the errors on qubits, each "}in the order of the program"

/-- The lines above the derivation: what no answer means, what the first smallest set is, and what `e(T)` and its probability are. -/
def FirstSet.text (e : Experiment n) (f : Found) (S : FirstSet) : List String := f.text e ++
  [if (List.range (2 ^ f.asked.parts.length)).all fun a => f.asked.at a none then "c = ⊥ if the decoder has no answer, and then E happens" else "?",
    "first smallest set C ≔ |C| < |T| ∨ (|C| = |T| ∧ C ≼ T) for each T with ∂T = ∂C",
    s!"C ≼ T ≔ at the first bit of {e.gets} that is 1, C has the edge with the smaller number, or both have the same edge and C ≼ T without it",
    f.numbers e] ++
  if S.parts.isEmpty then [] else [
    if S.parts = e.onQubits then "e(T) ≔ the qubits on which T has an odd number of errors" else "?",
    s!"{S.name} ≔ {S.chance.text}"]
end LogicalQ
