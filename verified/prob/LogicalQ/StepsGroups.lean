import LogicalQ.NearLines
import LerProof.SyndromesGroups
/-!
# Both ends for several observables at once

If a lightest set is not unique, then the sets of one syndrome can give different values, and the promise does not say which one of them is the answer.  But it is the same one for all errors
with this syndrome.  So each syndrome is a group of errors: for the answer `c`, all of them count but those with `L(T) = c`.

    { s = ∂T }  c ← D(s)  { c = L(C) }          for a set C with ∂C = ∂T that is at most κ heavier than any other one
    low ≤ Σ over s: ℙ[ ∂T = s ] − ℙ[ ∂T = s ∧ L(T) = c ]  for the likeliest c that is allowed
    Σ over s: ℙ[ ∂T = s ] − ℙ[ ∂T = s ∧ L(T) = c ]  for the least likely c that is allowed ≤ high
    ─────────────────────────────────────────────────────────────────────────────────────────────────────
    low ≤ ℙ[ c ≠ L ] ≤ high

The kernel adds up both sums, `LerProof.Syndromes.groups`.
-/
namespace LogicalQ
open DecoderProof (Graph)
open DecoderProof.IR (Decoder State Triple)
open Noise

/-- A program with the answers `d`: they are in its memory from the start, and it refuses where there is none.  So what is proved for all programs holds for all functions. -/
def answering (d : ℕ → Option ℕ) : Decoder Unit where
  program := .check (.var 14)
  start s _ := ⟨fun x => if x = 15 then (d s).getD 0 else (d s).isSome.toNat, fun _ => 0, 0⟩

theorem answering_computes (d : ℕ → Option ℕ) : LerProof.Computes (answering d) (fun _ => ()) d := fun s o => by
  cases h : d s with
  | none =>
    refine ⟨fun ⟨t, ⟨f, e⟩, _⟩ => ?_, fun e => nomatch e⟩
    rw [answering, DecoderProof.IR.run] at e
    simp [DecoderProof.IR.Exp.ok, DecoderProof.IR.Exp.val, h] at e
  | some a =>
    have runs : DecoderProof.IR.run 0 (answering d).program ((answering d).start s ()) = .done ((answering d).start s ()) := by
      rw [answering, DecoderProof.IR.run]
      simp [DecoderProof.IR.Exp.ok, DecoderProof.IR.Exp.val, h]
    have value : ((answering d).start s ()).var 15 = a := by simp [answering, h]
    constructor
    · rintro ⟨t, ⟨f, e⟩, rfl⟩
      have : t = (answering d).start s () := by
        rw [answering, DecoderProof.IR.run] at e
        simp only [DecoderProof.IR.Exp.ok, DecoderProof.IR.Exp.val, h, if_true] at e
        simpa [answering, h] using e.symm
      rw [this, value]
    · rintro ⟨⟩
      exact ⟨_, ⟨0, runs⟩, value⟩

theorem answering_promises {d : ℕ → Option ℕ} {S : ℕ → Prop} {spec : ℕ → Option ℕ → Prop} (is : ∀ s, S s → (d s).isSome ∧ spec s (d s)) :
    LerProof.Promises (answering d) S spec := fun s hs _ => by
  obtain ⟨some, holds⟩ := is s hs
  obtain ⟨a, ha⟩ := Option.isSome_iff_exists.1 some
  have starts : (answering d).program = .check (.var 14) := rfl
  refine ⟨?_, .inr ?_⟩
  · rw [starts]
    refine .weaken (fun _ h => h) (.require fun _ _ => trivial) ?_
    rintro _ ⟨rfl, _⟩
    simpa [answering, ha] using holds
  · rw [starts]
    refine .weaken (P' := fun e => e.var 14 ≠ 0) ?_ (.branch (Q := fun _ => True) (fun _ _ => trivial) (.weaken (fun _ _ => trivial) .skip fun _ h => h)
      (.weaken (P' := fun _ => False) (fun _ h => h.1 h.2) (.while (fun _ => False) (fun _ => 0) (fun _ h => h.elim) fun _ => .weaken (fun _ h => h.1.elim) .skip fun _ h => h) fun _ h => h.1.elim)) fun _ h => h
    rintro _ rfl
    simp [answering, ha]

section
variable {A : Asked} (each : A.each = true)
include each

/-- For the comparison of all observables: another value. -/
theorem Noise.Asked.many_at {l o : ℕ} (hl : l < 2 ^ A.parts.length) (ho : o < 2 ^ A.parts.length) : A.at l (some o) = decide (o ≠ l) := by
  rw [Asked.each_at each, Bool.eq_iff_iff, List.any_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨k, -, h⟩ rfl
    simp at h
  · intro ne
    obtain ⟨k, hk⟩ : ∃ k, o.testBit k ≠ l.testBit k := by
      by_contra all
      exact ne (Nat.eq_of_testBit_eq fun k => not_not.1 fun h => all ⟨k, h⟩)
    refine ⟨k, List.mem_range.2 ?_, by show (l.testBit k ^^ o.testBit k) = true; revert hk; generalize o.testBit k = a; generalize l.testBit k = b; revert a b; decide⟩
    by_contra far
    have big : 2 ^ A.parts.length ≤ 2 ^ k := Nat.pow_le_pow_right two_pos (not_lt.1 far)
    exact hk (by rw [Nat.testBit_lt_two_pow (ho.trans_le big), Nat.testBit_lt_two_pow (hl.trans_le big)])
end

theorem expect_same {C : LerProof.Circuit} (proper : C.Proper) {f g : ℕ → ℕ → ℚ}
    (same : ∀ s < 2 ^ C.detectors.length, ∀ l < 2 ^ C.observables.length, f s l = g s l) : C.expect f = C.expect g :=
  le_antisymm (expect_mono proper fun s hs l hl => (same s hs l hl).le) (expect_mono proper fun s hs l hl => (same s hs l hl).ge)

open LerProof (ind Derives) in
/-- **Both ends from the sum over all groups**, for every decoder whose set of edges is at most `κ` heavier than a lightest one. -/
theorem group_ends {A : Asked} (each : A.each = true) {den : ℕ} {W : Shares} {L : LerProof.Syndromes.Sizes} {hints : List (List ℕ)} {sel part sel' : List ℕ} {ring : Bool}
    {G' G : Graph} {κ low high unit : ℕ}
    (setting : LerProof.Syndromes.Setting (asCircuit den A.bits.length A.parts.length W) A.parts.length sel part ring sel' G' G)
    (sum : LerProof.Syndromes.groups κ L (asCircuit den A.bits.length A.parts.length W).first hints sel' G' A.parts.length low high unit = true)
    (all : LerProof.scope part = 2 ^ A.bits.length - 1) (dets : ∀ g ∈ G, g.dets < 2 ^ A.bits.length) (small : (G.all fun g => decide (g.obs < 2 ^ A.parts.length)) = true) :
    (∀ d, CloseTo G A.bits.length κ d → (low : ℚ) / unit ≤ A.rate (asCircuit den A.bits.length A.parts.length W) d) ∧
      ∀ d, CloseTo G A.bits.length κ d → A.rate (asCircuit den A.bits.length A.parts.length W) d ≤ (high : ℚ) / unit := by
  generalize hC : asCircuit den A.bits.length A.parts.length W = C at *
  have hD : C.detectors.length = A.bits.length := hC ▸ asCircuit_detectors
  have hO : C.observables.length = A.parts.length := hC ▸ asCircuit_observables
  have flips : ∀ x, G.observables x < 2 ^ A.parts.length := by
    clear setting sum
    induction G with
    | nil => exact fun _ => Nat.two_pow_pos _
    | cons g G ih =>
      simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at small
      intro x
      show (if x 0 then g.obs else 0) ^^^ Graph.observables G _ < 2 ^ _
      exact Nat.xor_lt_two_pow (by split <;> [exact small.1; exact Nat.two_pow_pos _]) (ih (fun g h => dets g (.tail _ h)) small.2 _)
  have key (d : ℕ → Option ℕ) (is : CloseTo G A.bits.length κ d) :
      (low : ℚ) / unit ≤ A.rate C d ∧ A.rate C d ≤ (high : ℚ) / unit := by
    have shows := LerProof.Circuit.shows_only setting.proper (LerProof.scope part)
    obtain ⟨other, same, left⟩ := LerProof.Syndromes.groups_sums setting sum shows (answering_computes d)
      (S := fun s => s < 2 ^ A.bits.length) (answering_promises fun s hs => by
        obtain ⟨x, best, e⟩ := is s hs
        exact ⟨by rw [e]; rfl, x, best, e⟩) (syndrome_lt dets)
    have rate : A.rate C d = C.expect fun s l => ind (d (s &&& LerProof.scope part) ≠ some l) := by
      refine expect_same setting.proper fun s hs l hl => ?_
      rw [hD] at hs; rw [hO] at hl
      rw [all, Nat.and_two_pow_sub_one_eq_mod, Nat.mod_eq_of_lt hs]
      obtain ⟨x, -, e⟩ := is s hs
      rw [e, Noise.Asked.many_at each hl (flips x)]
      by_cases h : G.observables x = l
      · rw [LerProof.ind_false (by simp [h])]; simp [h]
      · rw [LerProof.ind_true (by simpa using h)]; simp [h]
    have law := shows.law fun s l => ind (d s ≠ some l)
    have upper := (Derives.rest same left).sound
    have lower := other.sound
    constructor
    · rw [rate, ← law]; exact lower
    · rw [rate, ← law]; exact upper
  exact ⟨fun d is => (key d is).1, fun d is => (key d is).2⟩

/-! ## The derivation that people read -/

theorem expect_sum {ι : Type} (C : LerProof.Circuit) (S : Finset ι) (f : ι → ℕ → ℕ → ℚ) : (C.expect fun s l => ∑ i ∈ S, f i s l) = ∑ i ∈ S, C.expect (f i) := by
  classical
  induction S using Finset.induction_on with
  | empty =>
    simp only [Finset.sum_empty]
    rw [C.expect_eq]
    exact congrFun (LerProof.Cmd.E_const _ 0) _
  | insert a S h ih =>
    simp only [Finset.sum_insert h]
    rw [← ih, C.expect_eq, C.expect_eq, C.expect_eq, ← LerProof.Cmd.E_add]

open LerProof (ind)
variable {n : ℕ}

/-- `ℙ[ ∂T = s ∧ o ≠ L(T) ]`: what the answer `o` for `s` loses. -/
noncomputable def lost (C : LerProof.Circuit) (s o : ℕ) : ℚ := C.expect fun t l => ind (t = s ∧ o ≠ l)

/-- **The rate is a sum over all values of `d`**, and a decoder has one answer for each of them. -/
theorem rate_split {A : Asked} (each : A.each = true) {C : LerProof.Circuit} (proper : C.Proper) (detectors : C.detectors.length = A.bits.length)
    (observables : C.observables.length = A.parts.length) {d : ℕ → Option ℕ} {o : ℕ → ℕ} (answers : ∀ s < 2 ^ A.bits.length, d s = some (o s) ∧ o s < 2 ^ A.parts.length) :
    A.rate C d = ∑ s ∈ Finset.range (2 ^ A.bits.length), lost C s (o s) := by
  rw [Noise.Asked.rate, show (∑ s ∈ Finset.range (2 ^ A.bits.length), lost C s (o s)) = _ from (expect_sum C _ fun s t l => ind (t = s ∧ o s ≠ l)).symm]
  refine expect_same proper fun s hs l hl => ?_
  rw [detectors] at hs; rw [observables] at hl
  obtain ⟨answer, small⟩ := answers s hs
  rw [Finset.sum_eq_single s (fun t _ other => LerProof.ind_false fun h => other h.1.symm) (fun h => absurd (Finset.mem_range.2 hs) h), answer, Noise.Asked.many_at each hl small]
  by_cases h : o s = l
  · rw [LerProof.ind_false (by simp [h])]; simp [h]
  · rw [LerProof.ind_true ⟨rfl, h⟩]; simp [h]

/-- What a line says about all sets with the same `∂T`. -/
inductive GroupFact
  /-- `∑ s, min { ℙ[ ∂T = s ∧ L(C) ≠ L(T) ] | C ∈ near(s) } ≥ q` -/
  | least (q : Rate)
  /-- `∑ s, max { ℙ[ ∂T = s ∧ L(C) ≠ L(T) ] | C ∈ near(s) } ≤ q` -/
  | most (q : Rate)

section
variable (e : Experiment n) (f : Found) (S : Priced)
/-- `{ ℙ[ ∂T = s ∧ L(C) ≠ L(T) ] | C ∈ near(s) }` -/
def Priced.Loses (V : Values) (T : List Fault) (s : ℕ) : Set ℝ := {x | ∃ C, S.Near e V T s C ∧ (lost (S.circuit f) s (S.weighs.graph.observables C) : ℝ) = x}

noncomputable def GroupFact.Holds (V : Values) : GroupFact → Prop
  | least q => ∀ T, S.Table f T → q.at V ≤ ∑ s ∈ Finset.range (2 ^ f.asked.bits.length), sInf (S.Loses e f V T s)
  | most q => ∀ T, S.Table f T → ∑ s ∈ Finset.range (2 ^ f.asked.bits.length), sSup (S.Loses e f V T s) ≤ q.at V

def GroupFact.text : GroupFact → String
  | least q => s!"∑ s, min \{ ℙ[ ∂T = s ∧ L(C) ≠ L(T) ] | C ∈ near(s) } ≥ {q.short}"
  | most q => s!"∑ s, max \{ ℙ[ ∂T = s ∧ L(C) ≠ L(T) ] | C ∈ near(s) } ≤ {q.short}"
end

theorem observables_lt {G : Graph} {k : ℕ} (small : (G.all fun g => decide (g.obs < 2 ^ k)) = true) : ∀ x : DecoderProof.Choice, G.observables x < 2 ^ k := by
  induction G with
  | nil => exact fun _ => Nat.two_pow_pos _
  | cons g G ih =>
    simp only [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at small
    intro x
    show (if x 0 then g.obs else 0) ^^^ Graph.observables G _ < 2 ^ _
    exact Nat.xor_lt_two_pow (by split <;> [exact small.1; exact Nat.two_pow_pos _]) (ih small.2 _)

section
variable {e : Experiment n} {f : Found} {S : Priced} {V : Values} (small : (S.weighs.graph.all fun g => decide (g.obs < 2 ^ f.asked.parts.length)) = true)
include small

/-- There are only as many answers as values of `L`. -/
theorem Priced.loses_finite (T : List Fault) (s : ℕ) : (S.Loses e f V T s).Finite :=
  ((Set.finite_Iio (2 ^ f.asked.parts.length)).image fun o => (lost (S.circuit f) s o : ℝ)).subset fun _ ⟨C, _, h⟩ => ⟨_, observables_lt small C, h⟩

variable (each : f.asked.each = true) (proper : (S.circuit f).Proper)
include each proper

section
variable {κ k : ℕ} {l : List ℕ} {t : ℝ} (whole : S.Rounded e f V k l t) (light : ∀ a ∈ l, κ < a) (room : k * S.δ.at (e.noise.values V) + f.asked.bits.length ≤ κ)
  (own : NearFact.own.Holds e f S V)
include whole light room own

/-- If each `s` has one of these numbers, then there is a decoder that the sum of the kernel is about, and it loses exactly these. -/
theorem Priced.reached {T : List Fault} (is : S.Table f T) {x : ℕ → ℝ} (one : ∀ s < 2 ^ f.asked.bits.length, (S.Loses e f V T s).Nonempty → x s ∈ S.Loses e f V T s) :
    ∃ d, CloseTo (refined S.weighs.graph l) f.asked.bits.length κ d ∧ (f.asked.rate (S.circuit f) d : ℝ) = ∑ s ∈ Finset.range (2 ^ f.asked.bits.length), x s := by
  have some : ∀ s, ∃ C, s < 2 ^ f.asked.bits.length → S.Near e V T s C ∧ (lost (S.circuit f) s (S.weighs.graph.observables C) : ℝ) = x s := fun s => by
    by_cases hs : s < 2 ^ f.asked.bits.length
    · obtain ⟨C, near, -⟩ := own T is s hs
      obtain ⟨C, h⟩ := one s hs ⟨_, C, near, rfl⟩
      exact ⟨C, fun _ => h⟩
    · exact ⟨fun _ => false, fun h => absurd h hs⟩
  choose C hC using some
  refine ⟨fun s => some (S.weighs.graph.observables (C s)), fun s hs => ⟨C s, S.best is whole light room (hC s hs).1, by simp only [refined_observables whole.length]⟩, ?_⟩
  rw [rate_split each proper asCircuit_detectors asCircuit_observables (o := fun s => S.weighs.graph.observables (C s)) fun s _ => ⟨rfl, observables_lt small _⟩, Rat.cast_sum]
  exact Finset.sum_congr rfl fun s hs => (hC s (Finset.mem_range.1 hs)).2

/-- **By the kernel**: for each value `s` of `d`, the set in `near(s)` that loses least. -/
theorem H_sum_least {low : ℚ} {q : Rate} (sum : ∀ d, CloseTo (refined S.weighs.graph l) f.asked.bits.length κ d → low ≤ f.asked.rate (S.circuit f) d) (le : q.at V ≤ low) :
    (GroupFact.least q).Holds e f S V := fun T is => by
  obtain ⟨d, close, rate⟩ := S.reached small each proper whole light room own is (x := fun s => sInf (S.Loses e f V T s))
    fun s _ some => some.csInf_mem (S.loses_finite small T s)
  rw [← rate]
  exact le.trans (Rat.cast_le.2 (sum d close))

/-- The same with the set that loses most -/
theorem H_sum_most {high : ℚ} {q : Rate} (sum : ∀ d, CloseTo (refined S.weighs.graph l) f.asked.bits.length κ d → f.asked.rate (S.circuit f) d ≤ high) (le : high ≤ q.at V) :
    (GroupFact.most q).Holds e f S V := fun T is => by
  obtain ⟨d, close, rate⟩ := S.reached small each proper whole light room own is (x := fun s => sSup (S.Loses e f V T s))
    fun s _ some => some.csSup_mem (S.loses_finite small T s)
  rw [← rate]
  exact (Rat.cast_le.2 (sum d close)).trans le
end

/-- What a decoder loses for each `s` is one of these numbers. -/
theorem Priced.taken {T : List Fault} {decoder : ℕ → Option ℕ} (takes : S.Takes e f V T decoder) :
    ∃ x : ℕ → ℝ, (∀ s < 2 ^ f.asked.bits.length, x s ∈ S.Loses e f V T s) ∧ (f.asked.rate (S.circuit f) decoder : ℝ) = ∑ s ∈ Finset.range (2 ^ f.asked.bits.length), x s := by
  have some : ∀ s, ∃ C, s < 2 ^ f.asked.bits.length → S.Near e V T s C ∧ decoder s = .some (S.weighs.graph.observables C) := fun s => by
    by_cases hs : s < 2 ^ f.asked.bits.length
    · obtain ⟨C, h⟩ := takes s hs
      exact ⟨C, fun _ => h⟩
    · exact ⟨fun _ => false, fun h => absurd h hs⟩
  choose C hC using some
  refine ⟨fun s => lost (S.circuit f) s (S.weighs.graph.observables (C s)), fun s hs => ⟨C s, (hC s hs).1, rfl⟩, ?_⟩
  rw [rate_split each proper asCircuit_detectors asCircuit_observables (o := fun s => S.weighs.graph.observables (C s)) fun s hs => ⟨(hC s hs).2, observables_lt small _⟩, Rat.cast_sum]

/-- **H-weaken**: for each `s` a decoder has one answer, `L(C)` for a `C ∈ near(s)`, so it loses at least the least. -/
theorem H_weaken_least {q r : Rate} (le : r.at V ≤ q.at V) (takes : NearFact.takes.Holds e f S V) (least : (GroupFact.least q).Holds e f S V) : (NearFact.bound .ge r).Holds e f S V :=
    fun T is decoder about => by
  obtain ⟨x, one, rate⟩ := S.taken small each proper (takes T is decoder about)
  show r.at V ≤ _
  rw [rate]
  exact (le.trans (least T is)).trans (Finset.sum_le_sum fun s hs => csInf_le (S.loses_finite small T s).bddBelow (one s (Finset.mem_range.1 hs)))

/-- **H-weaken**: and at most the most. -/
theorem H_weaken_most {q r : Rate} (le : q.at V ≤ r.at V) (takes : NearFact.takes.Holds e f S V) (most : (GroupFact.most q).Holds e f S V) : (NearFact.bound .le r).Holds e f S V :=
    fun T is decoder about => by
  obtain ⟨x, one, rate⟩ := S.taken small each proper (takes T is decoder about)
  show _ ≤ r.at V
  rw [rate]
  exact (Finset.sum_le_sum fun s hs => le_csSup (S.loses_finite small T s).bddAbove (one s (Finset.mem_range.1 hs))).trans ((most T is).trans le)
end

end LogicalQ
