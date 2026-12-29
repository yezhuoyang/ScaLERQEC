import LogicalQ.ForColors
/-!
# A smallest set of errors in the place of a lightest one

If all errors are equally likely, and so are all parts of errors without the color `a`, a set is a lightest one if and only if it has the fewest elements.  Then the
weights play no part, and an assertion for every decoder for color codes (`ForColors.lean`) can be said without them:

    c ← D(d), for ColorMatching and every other decoder D with
      c = L(V[a]) for a color a with the least |V[a]| of the three colors
      V[a] ≔ a smallest set of errors with ∂V[a] = d and V[a] without a = E[a]
      E[a] ≔ a smallest set of parts e without a of errors e, with ∂E[a] = d without a

`Experiment.HoldsForSmallest` is the meaning of the whole assertion, `Experiment.textForSmallest` prints it, and `Experiment.HoldsForColors.smallest` derives it.
-/
namespace DecoderProof

/-- The same edges, and each one weighs 1: a set of them weighs as much as it has elements. -/
def Graph.counted (G : Graph) : Graph := G.map fun e => { e with w := 1 }

namespace Graph
theorem counted_syndrome : ∀ (G : Graph) (x : Choice), G.counted.syndrome x = G.syndrome x
  | [], _ => rfl
  | g :: G, x => by
    show (if x 0 then g.dets else 0) ^^^ Graph.syndrome (Graph.counted G) _ = _
    rw [counted_syndrome G]; rfl
theorem counted_observables : ∀ (G : Graph) (x : Choice), G.counted.observables x = G.observables x
  | [], _ => rfl
  | g :: G, x => by
    show (if x 0 then g.obs else 0) ^^^ Graph.observables (Graph.counted G) _ = _
    rw [counted_observables G]; rfl
theorem weight_counted {w : Nat} : ∀ {G : Graph}, (∀ e ∈ G, e.w = w) → ∀ x : Choice, G.weight x = w * G.counted.weight x
  | [], _, _ => rfl
  | g :: G, all, x => by
    show (if x 0 then g.w else 0) + Graph.weight G _ = w * ((if x 0 then 1 else 0) + Graph.weight (Graph.counted G) _)
    rw [weight_counted (fun e h => all e (.tail _ h)), all g (.head _), Nat.mul_add]
    cases x 0 <;> simp
theorem weight_le {G : Graph} {w : Nat} (pos : 0 < w) (all : ∀ e ∈ G, e.w = w) (x y : Choice) : G.counted.weight x ≤ G.counted.weight y ↔ G.weight x ≤ G.weight y := by
  rw [weight_counted all, weight_counted all]
  exact (Nat.mul_le_mul_left_iff pos).symm
theorem counted_best {G : Graph} {w : Nat} (pos : 0 < w) (all : ∀ e ∈ G, e.w = w) {s : Nat} {x : Choice} : G.counted.Best s x ↔ G.Best s x := by
  simp only [Best, counted_syndrome, Nat.add_zero, weight_le pos all]
end Graph

namespace ByColor
variable (C : ByColor)

/-- The same, where only the number of the elements of a set matters. -/
def counted : ByColor := ⟨C.detectors, C.errors.counted, fun a => (C.pairs a).counted⟩

theorem counted_odd (a : Nat) (V : Choice) (x : Nat) : C.counted.odd a V x = C.odd a V x := by
  show par C.errors.counted.length _ = par C.errors.length _
  have length : C.errors.counted.length = C.errors.length := List.length_map ..
  rw [length]
  congr 1
  funext j
  show (V j && ((C.errors.map _)[j]?.map _ == some x)) = _
  rw [List.getElem?_map, Option.map_map]; rfl

theorem counted_left (a : Nat) (E V : Choice) : C.counted.Left a E V ↔ C.Left a E V := by
  unfold Left
  refine forall_congr' fun k => ⟨fun h p is => ?_, fun h p is => ?_⟩
  · have := h { p with w := 1 } (by show ((C.pairs a).map _)[k]? = _; rw [List.getElem?_map, is]; rfl)
    rwa [counted_odd] at this
  · obtain ⟨q, hq, rfl⟩ : ∃ q, (C.pairs a)[k]? = some q ∧ { q with w := 1 } = p := by
      have is : ((C.pairs a).map fun e => ({ e with w := 1 } : Edge))[k]? = some p := is
      rw [List.getElem?_map] at is; exact Option.map_eq_some_iff.1 is
    rw [counted_odd]; exact h q hq

/-- **If all errors have one weight, and so have all parts without a color, the lightest sets are the smallest ones.** -/
theorem counted_answer {w v : Nat} (hw : 0 < w) (hv : 0 < v) (errors : ∀ e ∈ C.errors, e.w = w) (pairs : ∀ a < 3, ∀ e ∈ C.pairs a, e.w = v) (s c : Nat) :
    C.counted.Answer s c ↔ C.Answer s c := by
  have steps (a : Nat) (ha : a < 3) (E V : Choice) : C.counted.Steps a s E V ↔ C.Steps a s E V := by
    have second (W : Choice) : C.counted.errors.syndrome W = s ∧ C.counted.Left a E W ↔ C.errors.syndrome W = s ∧ C.Left a E W := by
      rw [counted_left]; exact and_congr_left' (by rw [show C.counted.errors = C.errors.counted from rfl, Graph.counted_syndrome])
    exact ⟨fun ⟨x, y, z⟩ => ⟨(Graph.counted_best hv (pairs a ha)).1 x, (second V).1 y, fun W h => (Graph.weight_le hw errors V W).1 (z W ((second W).2 h))⟩,
      fun ⟨x, y, z⟩ => ⟨(Graph.counted_best hv (pairs a ha)).2 x, (second V).2 y, fun W h => (Graph.weight_le hw errors V W).2 (z W ((second W).1 h))⟩⟩
  unfold Answer
  refine exists_congr fun E => exists_congr fun V => and_congr (forall₂_congr fun a ha => steps a ha _ _) (exists_congr fun a => and_congr_right fun _ => and_congr ?_ ?_)
  · exact forall₂_congr fun b _ => Graph.weight_le hw errors _ _
  · rw [show C.counted.errors = C.errors.counted from rfl, Graph.counted_observables]
end ByColor
end DecoderProof

namespace LogicalQ
open Noise
variable {n : ℕ}

namespace Colored
variable (w : Colored)
/-- **The decoder answers by smallest sets**, for all `d` of `D` bits. -/
def Smallest (D : ℕ) (decoder : ℕ → Option ℕ) : Prop := ∀ d < 2 ^ D, ∃ c, decoder d = some c ∧ (w.rule D).counted.Answer d c
/-- What the text says about the decoder `own`, for the errors `T` of the circuit: these are the errors and their parts, each one once -/
def Counts (T : List Fault) (D : ℕ) (own : ℕ → Option ℕ) : Prop :=
  (Single w.errors ∧ (w.weighs w.errors).Whole T D) ∧ (∀ a < 3, Single (w.pairs a) ∧ (w.weighs (w.pairs a)).Whole (w.cut D a T) D) ∧ w.Smallest D own

/-- All errors have one weight, and so have all their parts without a color. -/
def even (u v : ℕ) : Bool := Nat.blt 0 u && Nat.blt 0 v && (w.errors.1.all fun e => e.w == u) && (List.range 3).all fun a => (w.pairs a).1.all fun e => e.w == v

theorem smallest_iff {w : Colored} {u v : ℕ} (h : w.even u v = true) (D : ℕ) (decoder : ℕ → Option ℕ) : w.Smallest D decoder ↔ w.About D decoder := by
  simp only [even, Bool.and_eq_true, Nat.blt_eq, List.all_eq_true, beq_iff_eq, List.mem_range] at h
  obtain ⟨⟨⟨hu, hv⟩, errors⟩, pairs⟩ := h
  exact forall₂_congr fun d _ => exists_congr fun c => and_congr_right fun _ => (w.rule D).counted_answer hu hv errors pairs d c
end Colored

namespace Experiment
variable (e : Experiment n) (w : Colored)

/-- **What the assertion means**: as `Experiment.HoldsForColors`, with smallest sets in the place of lightest ones. -/
def HoldsForSmallest : Prop := e.Right ∧ ∃ given asked operators, e.same given = true ∧ e.asked = some (asked, operators) ∧
  ∀ V : Values, e.data.Fits V → e.InRange V → ∀ x : List Bool, x.length = e.bits.length → ∃ start, e.start x = some start ∧
    ∃ T, asked.table (n + e.apart.length) start given (Noise.unroll e.circuit) operators = some T ∧
      w.Counts T asked.bits.length e.decoder.decoder ∧
      ∀ decoder, w.Smallest asked.bits.length decoder → ∀ b ∈ e.ends,
        e.noise.Ends e.resting (n + e.apart.length) start given (Noise.unroll e.circuit) V operators (asked.holds decoder) b.1 (b.2.at V)

/-- **The assertion that people read.** -/
def textForSmallest : List String := match e.whose with
  | .own => e.text.dropLast ++ [s!"{e.answer.1} ← D({e.gets}), for {e.decoded} and every other decoder D with",
      s!"  {e.answer.1} = L(V[a]) for a color a with the least |V[a]| of the three colors",
      s!"  V[a] ≔ a smallest set of errors with ∂V[a] = {e.gets} and V[a] without a = E[a]",
      s!"  E[a] ≔ a smallest set of parts e without a of errors e, with ∂E[a] = {e.gets} without a",
      s!"  V without a ≔ ⊕ \{e without a | e ∈ V}: equal parts cancel in pairs, and empty ones do not count",
      s!"  {e.gets} without a, e without a ≔ the bits of {e.gets}, or those that the error e flips, but not those of the color a; {e.gets}[i] has the color i mod 3"]
  | _ => ["?"]

/-- **H-weaken**: where all weights are the same, "lightest" and "smallest" say the same. -/
theorem HoldsForColors.smallest {e : Experiment n} {w : Colored} (h : e.HoldsForColors w) {u v : ℕ} (even : w.even u v = true) : e.HoldsForSmallest w := by
  obtain ⟨right, given, asked, operators, same, found, all⟩ := h
  refine ⟨right, given, asked, operators, same, found, fun V fits inside x hx => ?_⟩
  obtain ⟨start, starts, T, table, ⟨errors, pairs, own⟩, ends⟩ := all V fits inside x hx
  exact ⟨start, starts, T, table, ⟨⟨errors.1, errors.2.1⟩, fun a ha => ⟨(pairs a ha).1, (pairs a ha).2.1⟩, (Colored.smallest_iff even _ _).2 own⟩,
    fun decoder keeps => ends decoder ((Colored.smallest_iff even _ _).1 keeps)⟩
end Experiment
end LogicalQ
