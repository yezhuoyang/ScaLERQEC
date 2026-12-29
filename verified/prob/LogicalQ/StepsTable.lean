import LogicalQ.StepsSum
import LerProof.Rated
import LerProof.SyndromesGroups
/-!
# Both ends from a table of the possible answers

The promise of a decoder may leave several answers open.  A table says which ones are possible for each syndrome, and the kernel adds up how likely the
syndromes are for which every possible answer differs from `L`, and those for which some possible answer does (`LerProof.Syndromes.Rated`):

    { s = ∂T }  c ← D(s)  { c ∈ possible(s) }
    low ≤ ℙ[ c ≠ L(T) for every c ∈ possible(∂T) ]
    ℙ[ c ≠ L(T) for some c ∈ possible(∂T) ] ≤ high
    ─────────────────────────────────────────────────────
    low ≤ ℙ[ c ≠ L ] ≤ high

The detectors that are not in the table are flipped by no error.
-/
namespace LogicalQ
open LerProof (ind scope)
open LerProof.Syndromes (Rated allowed still)
open Noise
variable {n : ℕ}

namespace Noise

/-- Only the detectors in `sel` count, if no error flips another one. -/
theorem expect_seen {C : LerProof.Circuit} (proper : C.Proper) {sel : List ℕ}
    (rest : ((List.range C.detectors.length).filter fun d => !sel.contains d).all (fun d => still C [d]) = true) (f : ℕ → ℕ → ℚ) :
    C.expect f = C.expect fun s l => f (s &&& scope sel) l :=
  (LerProof.Circuit.withNoise_law proper f).symm.trans ((LerProof.Syndromes.shows_part proper rest).law f)

section
variable {A : Asked} (each : A.each = true) (one : A.parts.length = 1) {C : LerProof.Circuit} {sel : List ℕ} {T : ℕ → Bool} {low high : ℚ}
  (rated : Rated C sel T low high) (observables : C.observables.length = 1)
  (rest : ((List.range C.detectors.length).filter fun d => !sel.contains d).all (fun d => still C [d]) = true)
  {d : ℕ → Option ℕ} (is : ∀ s, s &&& scope sel = s → LerProof.Syndromes.allowed sel T s (d s))
include each one rated observables rest is

/-- **The lower end**: every possible answer differs from the value. -/
theorem least_rated : low ≤ A.rate C d := by
  rw [Asked.rate, expect_seen rated.proper rest]
  refine le_trans (rated.lower (· &&& scope sel) (LerProof.Syndromes.select_mask (Nat.and_self _))) (expect_mono rated.proper fun s _ l hl => ?_)
  rw [observables] at hl
  obtain ⟨o, ho, yes, e⟩ := is (s &&& scope sel) (by rw [Nat.and_assoc, Nat.and_self])
  dsimp only
  rw [e, Asked.one_at each one l hl o ho]
  by_cases h : ∀ c < 2, T (LerProof.Syndromes.look sel (s &&& scope sel) c) = true → c ≠ l
  · rw [LerProof.ind_true h, if_pos (decide_eq_true (h o ho yes))]
  · rw [LerProof.ind_false h]; split <;> norm_num

/-- **The upper end**: some possible answer differs from the value. -/
theorem most_rated : A.rate C d ≤ high := by
  rw [Asked.rate, expect_seen rated.proper rest]
  refine le_trans (expect_mono rated.proper fun s _ l hl => ?_) (rated.upper (· &&& scope sel) (LerProof.Syndromes.select_mask (Nat.and_self _)))
  rw [observables] at hl
  obtain ⟨o, ho, yes, e⟩ := is (s &&& scope sel) (by rw [Nat.and_assoc, Nat.and_self])
  dsimp only
  rw [e, Asked.one_at each one l hl o ho]
  by_cases h : ∀ c < 2, T (LerProof.Syndromes.look sel (s &&& scope sel) c) = true → c = l
  · rw [if_neg (by simp [h o ho yes])]; exact LerProof.ind_nonneg _
  · rw [LerProof.ind_true h]; split <;> norm_num
end
end Noise

/-- **From the table of the possible answers to the assertion.** -/
theorem Experiment.holds_rated (e : Experiment n) (f : Found) {names : Terms} {L m α β den : ℕ} {W : Shares} {sel : List ℕ} {T : ℕ → Bool} {low high : ℚ} {t : ℝ}
    (same : f.same e = true) (known : f.known e = true) (shared : f.shared e names L m α β W = true)
    (fits : e.noise.IsNoiseOf e.data e.resting (unroll e.circuit)) (each : f.asked.each = true) (one : f.asked.parts.length = 1) (own : e.whose = .own)
    (is : ∀ s, s &&& scope sel = s → LerProof.Syndromes.allowed sel T s (e.decoder.decoder s))
    (rated : Rated (asCircuit den f.asked.bits.length f.asked.parts.length W) sel T low high)
    (rest : ((List.range (asCircuit den f.asked.bits.length f.asked.parts.length W).detectors.length).filter fun d => !sel.contains d).all
      (fun d => still (asCircuit den f.asked.bits.length f.asked.parts.length W) [d]) = true)
    (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) (value : ∀ V, e.InRange V → names.Right (e.noise.values V) t)
    (ends : ∀ V, e.InRange V → ∀ b ∈ e.ends, b.1 = .ge ∧ b.2.at V ≤ low ∨ b.1 = .le ∧ high ≤ b.2.at V)
    (right : e.Right := by exact Experiment.right_none rfl) : e.Holds := by
  have least := least_rated each one rated (asCircuit_observables.trans one) rest is
  have most := most_rated each one rated (asCircuit_observables.trans one) rest is
  refine e.holds_shared f same known shared fits h0 h1 unit value (right := right) (fun V inside T _ decoder hd b hb => ?_)
    (weighs := fun w hw => by rw [own] at hw; cases hw) (lower := fun h => by rw [own] at h; cases h) (some := fun l h => by rw [own] at h; cases h) (all := fun w k l h => by rw [own] at h; cases h)
  obtain rfl : decoder = e.decoder.decoder := by unfold Experiment.About at hd; rwa [own] at hd
  obtain ⟨s, q⟩ := b
  rcases ends V inside _ hb with ⟨rfl, h⟩ | ⟨rfl, h⟩
  · exact h.trans (by exact_mod_cast least)
  · exact le_trans (by exact_mod_cast most) h

end LogicalQ
