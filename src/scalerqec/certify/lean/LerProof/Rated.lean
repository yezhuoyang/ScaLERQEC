import LerProof.SyndromesEnds
/-!
# Both ends for a table of answers

A promise may leave several answers open: `T v` is true for those that are possible, where `v / 2` has the detectors that are looked at, and `v % 2` is the answer.
`Rated` says how likely it is that each possible answer differs from the observable (`lower`), and that some possible answer does (`upper`).
-/
namespace LerProof
open DecoderProof

namespace Syndromes

/-- The two ends for the table `T`. -/
structure Rated (C : Circuit) (sel : List Nat) (T : Nat → Bool) (low high : Rat) : Prop where
  proper : C.Proper
  lower : ∀ part : Nat → Nat, (∀ s, select sel (part s) = select sel s) → low ≤ C.expect fun s l => ind (∀ c < 2, T (look sel (part s) c) = true → c ≠ l)
  upper : ∀ part : Nat → Nat, (∀ s, select sel (part s) = select sel s) → C.expect (fun s l => ind (¬ ∀ c < 2, T (look sel (part s) c) = true → c = l)) ≤ high

/-- Only the other answer is possible. -/
def differs (T : Nat → Bool) (v : Nat) : Prop := T v = false ∧ T (v ^^^ 1) = true

/-- Only this answer is possible. -/
def agrees (T : Nat → Bool) (v : Nat) : Prop := T v = true ∧ T (v ^^^ 1) = false

/-- **The two ends** from the noise of the circuit, as the list of operations `S`. -/
theorem ends_sound {C : Circuit} {sel : List Nat} {S : List Kind} {T : Nat → Bool} {low high : Rat} (proper : C.Proper) (one : C.observables.length = 1)
    (law : ∀ g : Nat → Rat, C.expect (fun s l => g (look sel s l)) = mean C.den S g 0) (less : low ≤ mean C.den S (fun v => ind (differs T v)) 0)
    (more : 1 - high ≤ mean C.den S (fun v => ind (agrees T v)) 0) : Rated C sel T low high := by
  have mono {f g : Nat → Nat → Rat} (le : ∀ s l, l < 2 → f s l ≤ g s l) : C.expect f ≤ C.expect g := by
    have two (f : Nat → Nat → Rat) : C.expect f = C.expect fun s l => f s (l % 2) := by
      show outcome _ _ _ _ = outcome _ _ _ _
      congr 1; funext s
      dsimp only
      rw [Nat.mod_eq_of_lt (one_lt one)]
    rw [two f, two g, ← Circuit.withNoise_law proper, ← Circuit.withNoise_law proper]; exact (C.withNoise proper).mono fun T => le _ _ (Nat.mod_lt _ (by decide))
  have part_eq {part : Nat → Nat} (same : ∀ s, select sel (part s) = select sel s) (s l : Nat) : look sel (part s) l = look sel s l := by
    rw [look_eq, look_eq, same]
  refine ⟨proper, fun part same => ?_, fun part same => ?_⟩
  · refine Rat.le_trans less ?_
    rw [← law]
    refine mono fun s l _ => ind_mono fun apart c _ yes equal => ?_
    rw [part_eq same, equal, apart.1] at yes
    exact nomatch yes
  · have rest : C.expect (fun s l => ind (¬ ∀ c < 2, T (look sel (part s) c) = true → c = l)) ≤ C.expect fun s l => (fun v => 1 - ind (agrees T v)) (look sel s l) := by
      refine mono fun s l lt => ?_
      by_cases at' : agrees T (look sel s l)
      · have agree : ∀ c < 2, T (look sel (part s) c) = true → c = l := fun c hc yes => Classical.byContradiction fun ne => by
          rw [part_eq same, other lt hc ne sel s, at'.2] at yes
          exact nomatch yes
        rw [ind_false (not_not_intro agree)]
        have := ind_le_one (agrees T (look sel s l))
        show 0 ≤ 1 - ind _
        grind
      · show _ ≤ 1 - ind _
        rw [ind_false at']
        have := ind_le_one (¬ ∀ c < 2, T (look sel (part s) c) = true → c = l)
        grind
    refine Rat.le_trans rest ?_
    rw [law fun v => 1 - ind (agrees T v), mean_minus]
    grind

/-! ## The two ends for a decoder -/

/-- What the promise leaves open, for the syndrome `s`: an answer that the table allows. -/
def allowed (sel : List Nat) (T : Nat → Bool) (s : Nat) (c : Option Nat) : Prop := ∃ o < 2, T (look sel s o) = true ∧ c = some o

variable {C : Circuit} {X : Experiment} {part : Nat → Nat} {sel : List Nat} {T : Nat → Bool} {low high : Rat} {D : Nat → Option Nat}
variable {W : Type} {P : IR.Decoder W} {words : Nat → W} {S : Nat → Prop}

/-- **The lower end** for a program whose answers stand in the table: `ℙ[c = ⊥ ∨ c ≠ L(T)] ≥ low`. -/
theorem rated_lower (sum : Rated C sel T low high) (shows : C.Shows X part) (same : ∀ s, select sel (part s) = select sel s)
    (is : Computes P words D) (promises : Promises P S (allowed sel T)) (inside : ∀ E, S (X.seen E)) : Derives D X X.noneOrOther .ge low :=
  .differ_spec (A := fun E => ∀ c < 2, T (look sel (X.seen E) c) = true → c ≠ X.flips E) is promises (fun E _ => inside E)
    (fun _ apart _ ⟨o, bit, yes, is⟩ e => apart o bit yes (Option.some.inj (is.symm.trans e)))
    (.lower (s := .eq) nofun (fun _ _ h => h) (.sum _) (by
      have := shows.law fun s l => ind (∀ c < 2, T (look sel s c) = true → c ≠ l)
      exact Rat.le_trans (sum.lower part same) (this ▸ Rat.le_refl)))

/-- **The upper end** for a program whose answers stand in the table: `ℙ[c = ⊥ ∨ c ≠ L(T)] ≤ high`. -/
theorem rated_upper (sum : Rated C sel T low high) (shows : C.Shows X part) (same : ∀ s, select sel (part s) = select sel s)
    (is : Computes P words D) (promises : Promises P S (allowed sel T)) (inside : ∀ E, S (X.seen E)) : Derives D X X.noneOrOther .le high :=
  .promise_spec (A := fun E => ∀ c < 2, T (look sel (X.seen E) c) = true → c = X.flips E) is promises (fun E _ => inside E)
    (fun _ agree _ ⟨o, bit, yes, e⟩ other => other (e.trans (congrArg _ (agree o bit yes))))
    (.upper (s := .eq) nofun (fun _ _ h => h) (.sum fun E => ¬ ∀ c < 2, T (look sel (X.seen E) c) = true → c = X.flips E) (by
      have := shows.law fun s l => ind (¬ ∀ c < 2, T (look sel s c) = true → c = l)
      exact Rat.le_trans (this ▸ Rat.le_refl) (sum.upper part same)))
end Syndromes
end LerProof
