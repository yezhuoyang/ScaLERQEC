import LogicalQ.WaysPacked
import LogicalQ.StepsStretch
/-!
# The derivation of a lower end, with noise at every operation

An error at a gate can flip checks of two rounds, so there is no table of one round.  A search over the errors of the whole circuit finds families of sets with three errors.  All sets of a family flip
the same checks, and in each part of a family another set of logical operators.  A decoder has one answer for a family, so the event happens for all of its parts but one.

| rule | says |
|---|---|
| H-flow | what each error flips |
| H-effects | outcomes of one place that flip the same are one error |
| H-independent | the errors at each place have the same law as independent errors |
| H-search | the families, checked by the kernel |
| H-groups | whatever the answer for a family is, the event happens for all of its parts but one |
-/
set_option linter.dupNamespace false
namespace LogicalQ
open Noise Finset Ways
variable {n : ℕ}

/-- What the search has found in the table of errors: its numbers. -/
structure Families where
  /-- so many families, with so many sets of three errors -/
  count : ℕ
  sets : ℕ
  /-- so many different effects of errors -/
  size : ℕ
  /-- The products of the three shares, added: for all parts of each family but the largest one, the same times the shares of all errors of the family, and for all sets. -/
  lost : ℕ
  near : ℕ
  all : ℕ
  /-- The errors of one family have at most so many shares. -/
  reach : ℕ
  /-- the largest share of a place, and four times the largest one of a place that has three errors -/
  top : ℕ
  twice : ℕ
  /-- at most so much for the sets with one error, and for two sets that have two errors in common -/
  most : ℕ
  two : ℕ

/-- The families themselves, for the kernel. -/
structure Families.Data where
  /-- all different effects, each with its share -/
  table : Table
  /-- the places of the circuit, in blocks -/
  places : List (List Ways.Site)
  /-- the families, in blocks: each has parts, and a part has sets of three errors -/
  groups : List (List (List (List ℕ)))
  /-- which errors are in a set together with two others -/
  pairs : Pairs

/-- The lower end, for `u = p/parts`. -/
noncomputable def Families.least (F : Families) (u : ℝ) : ℝ := endOf F.lost F.near F.all F.two F.most F.twice u

/-- The places of the assertion are those of the search. -/
structure Families.Fits (F : Families) (d : Data) (f : Found) : Prop where
  places : f.places = d.places.flatten.map Ways.Site.flips
  shares : f.shares = d.places.flatten.map Ways.Site.share
  some : d.places.flatten ≠ []
  each : f.asked.each = true
  /-- what the errors flip, and their shares -/
  table : tableOk d.table F.size (f.asked.bits.length + f.asked.parts.length) d.places = true
  sites : sitesOk F.top F.twice d.places = true
  size : F.size ≤ 4096

theorem Families.Fits.sources {F : Families} {d : Data} {f : Found} (h : F.Fits d f) (V : Values) :
    f.sources V = shared (f.rate V) (d.places.flatten.map Ways.Site.flips) (d.places.flatten.map Ways.Site.share) := by
  rw [Found.sources_shared (by rw [h.shares]; simpa using h.some), h.places, h.shares]; rfl

/-- What a line of the derivation says. -/
inductive FamiliesFact
  /-- a line of `Steps.lean` -/
  | fact (a : Fact)
  /-- Outcomes of one place that flip the same are one error, with the sum of their probabilities. -/
  | effects
  /-- The errors at each place have the same law as independent errors, one for each effect. -/
  | independent
  /-- the families -/
  | families

section
variable (e : Experiment n) (f : Found) (F : Families) (d : Families.Data)

open Classical in
def FamiliesFact.Holds (V : Values) : FamiliesFact → Prop
  | fact a => a.Holds e f V
  | effects => ∀ s T, e.start [] = some s → f.asked.table (n + e.apart.length) s f.given (unroll e.circuit) f.operators = some T → ∀ event : ℕ → Bool,
      ℙ (f.sources V) (fun S => event S.flips = true) =
        ∑ v ∈ range (2 ^ (f.asked.bits.length + f.asked.parts.length)), if event v then weight (T.map (Fault.row (e.noise.values V))) v else 0
  | independent => ∃ r, Alone (f.sources V) d.table F.size F.twice (f.rate V) r
  | families => Part d.table F.size f.asked.bits.length d.pairs F.reach 0 (2 ^ f.asked.bits.length) d.groups.flatten F.lost F.near F.all ∧
      tallyOk d.groups F.most = true ∧ d.pairs.sum ≤ F.two ∧ d.groups.flatten.length = F.count ∧ d.groups.flatten.flatten.flatten.length = F.sets
end

/-! ## The rules -/
section
variable {e : Experiment n} {f : Found} {F : Families} {d : Families.Data} {V : Values}

/-- **Outcomes with the same effect** are one error: the law of the flipped bits is that of the noise of the circuit. -/
theorem H_merged (h : f.Right e) (named : (e.noise.values V).number f.parameter = V.number f.parameter)
    (h0 : 0 ≤ V.number f.parameter) (h1 : V.number f.parameter ≤ f.most.1 / f.most.2) : FamiliesFact.effects.Holds e f F d V :=
  fun _ _ hs hT event => h.merged named h0 h1 hs hT event

/-- **Errors at one place are independent errors**, if `p` is small: `4·top·p/parts ≤ 1`. -/
theorem H_independent (fits : F.Fits d f) (h0 : 0 ≤ f.rate V) (few : 4 * (F.top * f.rate V) ≤ 1) : FamiliesFact.independent.Holds e f F d V := by
  show ∃ r, Alone (f.sources V) _ _ _ _ r
  rw [fits.sources]; exact alone fits.table fits.sites h0 few

/-- **H-search** -/
theorem H_families (parts : Part d.table F.size f.asked.bits.length d.pairs F.reach 0 (2 ^ f.asked.bits.length) d.groups.flatten F.lost F.near F.all) (tally : tallyOk d.groups F.most = true)
    (pairs : d.pairs.sum ≤ F.two) (many : countOk d.groups F.count F.sets = true) : FamiliesFact.families.Holds e f F d V :=
  ⟨parts, tally, pairs, countOk_right many⟩

/-- **H-groups**, for every decoder: it has one answer for a family, so `E` happens for all of its parts but one, always with the same errors at other places. -/
theorem H_parts {q : Rate} (fits : F.Fits d f) (_ : Fact.flow.Holds e f V) (alone : FamiliesFact.independent.Holds e f F d V) (families : FamiliesFact.families.Holds e f F d V)
    (near : F.reach * (f.rate V * (1 + F.twice * f.rate V)) ≤ 1) (value : q.at V ≤ 0 ∨ q.at V < F.least (f.rate V)) : (Fact.bound true .ge q).Holds e f V := by
  intro X C words
  obtain ⟨r, alone⟩ := alone
  obtain ⟨parts, tally, pairs, -⟩ := families
  obtain ⟨sum, under⟩ := tallyOk_right tally
  rcases value with zero | less
  · exact Rules.group [] (fun _ => ⟨by simp, by simp, fun E => by simpa using ℙ_nonneg ‹_› _⟩) (by simpa using zero)
  · refine Derives.ways (m := f.asked.parts.length) alone parts fits.size sum under pairs near (by rw [fits.sources]; exact places_small fits.table) (fun T T' ne c => Asked.each_other fits.each ne c) (fun T T' same c h => ?_) less
    show f.asked.at (T'.logical _) c = true
    have : f.asked.at (T.logical f.asked.bits.length) c = true := h
    rwa [Happened.logical, same] at this
end

/-! ## The text of the lines -/

/-- `2160 with 3 errors, 4·p/15 each, 864 with 1 error, 2·p/3` -/
def Found.sorts (f : Found) : String :=
  let l := (f.places.map List.length).zip f.shares
  comma (l.eraseDups.map fun x => s!"{l.count x} with {if x.1 = 1 then "one error" else s!"{x.1} errors"}, {(f.part x.2).text}{if x.1 = 1 then "" else " each"}")

def FamiliesFact.text (e : Experiment n) (f : Found) (F : Families) : FamiliesFact → String
  | fact a => a.text e f
  | effects => s!"at each place, what flips the same is one error: {f.places.length} places, {f.sorts}"
  | independent => s!"the errors at each place have the same law as independent ones: {F.size} errors, one that has k·u here has at least k·u·(1 − k·u) and at most k·u·(1 + {F.twice}·u), for u = {(f.part 1).text}"
  | families => s!"{F.count} families F with {F.sets} sets; Σ over F: the shares of all parts but the largest one = {F.lost}"

/-- `c[i] ≔ 1 if D says that the errors changed the sign of X̄[i](q), otherwise 0`: what the answer of the decoder is about. -/
def Experiment.answers (e : Experiment n) : List String := (e.event.rows e.after (e.event.count = 1) 0).map fun s =>
  (s.replace "L(T)" e.answer.1).replace "if T changes" s!"if {e.decoded} says that the errors changed"
/-- `left = {q[0], …, q[35]}`: the sets of qubits in the name of the noise. -/
def Experiment.sets (e : Experiment n) : List String :=
  let name (q : ℕ) : String := match e.outputs.find? fun p => (p.qubits.map (·.val)).contains q with
    | some p => s!"{p.name}[{(p.qubits.map (·.val)).idxOf q}]"
    | none => s!"{q}"
  e.data.sets.map fun x =>
    let l := x.2.flatten
    let names := x.2.map fun g => comma (g.map name)
    s!"{x.1} = \{{if l = List.range' (l.headD 0) x.2.length then short ", " names else comma names}}"
/-- The lines above the derivation. -/
def Families.text (e : Experiment n) (f : Found) (_ : Families) : List String := e.sets ++ f.text e ++ e.answers ++ [
  "c = ⊥ if the decoder has no answer, and then E happens",
  "F ranges over families of sets of 3 errors, with one ∂ for all sets of F, and another L in each part of F"]
end LogicalQ
