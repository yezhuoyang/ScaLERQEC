import LogicalQ.StepsNear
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

end LogicalQ
