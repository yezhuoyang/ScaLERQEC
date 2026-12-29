import LerProof.Derives
import LerProof.WindowGeneral
import LerProof.Answers
import DecoderProof.Certified
/-!
# Derivations about a noisy circuit

`Circuit.withNoise` is the experiment of a circuit: `T` tells for every noisy operation which of its faults happens, `∂T` are the detectors that
these faults flip together, and `L(T)` are the observables.  `Circuit.risk_eq` says that a risk in this experiment is a probability of the circuit
itself, so what is derived about it is true for the circuit (`Derives.noneOrOther`, `Derives.otherAnswer`, `Derives.ler`).
-/
namespace LerProof
open DecoderProof

namespace Circuit
variable {C : Circuit}

/-- **The circuit with its noise.**  At most one fault of each noisy operation happens, independently of the other operations. -/
def withNoise (C : Circuit) (proper : C.Proper) : Experiment where
  Error := Draw
  E := C.mean
  one := (draws proper).one
  add := (draws proper).add
  mono := (draws proper).mono
  seen T := C.sight T % 2 ^ C.detectors.length
  flips T := C.sight T / 2 ^ C.detectors.length

/-- **The law of the circuit**: the expected value of any `g` of the detectors and the observables. -/
theorem withNoise_law (proper : C.Proper) (g : Nat → Nat → Rat) :
    (C.withNoise proper).E (fun T => g ((C.withNoise proper).seen T) ((C.withNoise proper).flips T)) = C.expect g := by
  refine (Draw.law C.seen_views C.seen_none C.den (fun v => g (v % 2 ^ C.detectors.length) (v / 2 ^ C.detectors.length)) C.ops).symm.trans ?_
  show outcome C.den _ C.ops .none = outcome C.den _ C.ops .none
  congr 1; funext s
  have lt := Tables.parities_lt s.m C.detectors
  show g (parities s.m (C.detectors ++ C.observables) % _) (parities s.m (C.detectors ++ C.observables) / _) = _
  rw [parities_join, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt lt, Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt lt, Nat.zero_add]

/-- The law of the detectors and the observables alone, where an error is a pair of them. -/
def law (C : Circuit) (proper : C.Proper) : Experiment where
  Error := Nat × Nat
  E f := C.expect fun s l => f (s, l)
  one := by rw [← withNoise_law proper]; exact (C.withNoise proper).one
  add f g := by
    rw [← withNoise_law proper, ← withNoise_law proper, ← withNoise_law proper]; exact (C.withNoise proper).add _ _
  mono le := by
    rw [← withNoise_law proper, ← withNoise_law proper]; exact (C.withNoise proper).mono fun T => le _
  seen := (·.1)
  flips := (·.2)

/-- H-noise needs this to go from the circuit to its law. -/
theorem withNoise_same (proper : C.Proper) (g : Nat → Nat → Rat) :
    (C.withNoise proper).E (fun T => g ((C.withNoise proper).seen T) ((C.withNoise proper).flips T)) =
      (C.law proper).E fun T => g ((C.law proper).seen T) ((C.law proper).flips T) := withNoise_law proper g

/-- **A risk in the experiment is a probability of the circuit**, for every event about the detectors, the observables and the answer. -/
theorem risk_eq (proper : C.Proper) (D : Nat → Option Nat) (B : Nat → Nat → Option Nat → Prop) :
    (C.withNoise proper).risk D (fun T c => B ((C.withNoise proper).seen T) ((C.withNoise proper).flips T) c) =
      C.expect fun s l => ind (B s l (D s)) := withNoise_law proper fun s l => ind (B s l (D s))

end Circuit

/-- An experiment about the circuit: the circuit with its noise, or that for a decoder which gets only some of the detectors.  `look` is what it
sees of them. -/
structure Circuit.Shows (C : Circuit) (X : Experiment) (look : Nat → Nat) : Prop where
  law : ∀ g : Nat → Nat → Rat, X.E (fun T => g (X.seen T) (X.flips T)) = C.expect fun s l => g (look s) l
  small : ∀ T, X.seen T < 2 ^ C.detectors.length

theorem Circuit.shows_all {C : Circuit} (proper : C.Proper) : C.Shows (C.withNoise proper) id :=
  ⟨Circuit.withNoise_law proper, fun _ => Nat.mod_lt _ (Nat.two_pow_pos _)⟩

theorem Circuit.shows_only {C : Circuit} (proper : C.Proper) (mask : Nat) : C.Shows ((C.withNoise proper).only mask) (· &&& mask) :=
  ⟨fun g => Circuit.withNoise_law proper fun s l => g (s &&& mask) l, fun _ => Nat.lt_of_le_of_lt Nat.and_le_left (Nat.mod_lt _ (Nat.two_pow_pos _))⟩

namespace Derives
variable {C : Circuit} {proper : C.Proper} {D : Nat → Option Nat} {s : Sign} {q : Rat}

/-- `ℙ[c ≠ L(T)]`, where no answer counts, too. -/
theorem noneOrOther (h : Derives D (C.withNoise proper) (C.withNoise proper).noneOrOther s q) : s.Holds (C.noneOrOther D) q := by
  suffices e : (C.withNoise proper).risk D (C.withNoise proper).noneOrOther = C.noneOrOther D from e ▸ h.sound
  refine (Circuit.risk_eq proper D fun _ l c => c ≠ some l).trans ?_
  show outcome _ _ _ _ = outcome _ _ _ _
  congr 1; funext s
  by_cases e : D (parities s.m C.detectors) = some (parities s.m C.observables)
  · rw [if_pos e]; exact ind_false (not_not_intro e)
  · rw [if_neg e]; exact ind_true e

/-- `ℙ[c ≠ ⊥ ∧ c ≠ L(T)]` -/
theorem otherAnswer (h : Derives D (C.withNoise proper) (C.withNoise proper).otherAnswer s q) : s.Holds (C.otherAnswer D) q := by
  suffices e : (C.withNoise proper).risk D (C.withNoise proper).otherAnswer = C.otherAnswer D from e ▸ h.sound
  refine (Circuit.risk_eq proper D fun _ l c => c ≠ none ∧ c ≠ some l).trans ?_
  show outcome _ _ _ _ = outcome _ _ _ _
  congr 1; funext s
  cases e : D (parities s.m C.detectors) with
  | none => exact ind_false fun h => h.1 e
  | some a =>
    by_cases same : a = parities s.m C.observables
    · simp only [if_pos same]; exact ind_false fun h => h.2 (e.trans (congrArg some same))
    · simp only [if_neg same]; exact ind_true ⟨fun h => Option.some_ne_none a (e.symm.trans h), fun h => same (Option.some.inj (e.symm.trans h))⟩

/-- For a decoder that always answers. -/
theorem ler {D : Nat → Nat} (h : Derives (fun s => some (D s)) (C.withNoise proper) (C.withNoise proper).noneOrOther s q) : s.Holds (C.ler D) q := by
  refine (?_ : C.noneOrOther (fun s => some (D s)) = C.ler D) ▸ h.noneOrOther
  show outcome _ _ _ _ = outcome _ _ _ _
  congr 1; funext s
  simp only [Option.some.injEq]

end Derives

/-- **`matching` is what its program answers.** -/
theorem matching_computes (G : Graph) (n long : Nat) (propose : Nat → List Nat) :
    Computes (W := List Nat) ⟨Checker.program, fun s words => IR.begin (Checker.image G n s (words.take long))⟩ propose (matching G n long propose) := by
  intro s o
  constructor
  · rintro ⟨t, ends, rfl⟩; exact Checker.verdict_eq ends
  · intro h
    show ∃ t, IR.Ends _ _ t ∧ t.var 15 = o
    unfold matching Checker.verdict at h
    split at h
    · next ends => exact ⟨_, ends.choose_spec, Option.some.inj h⟩
    · cases h

/-- **`{ any s } matching { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → weight(C) ≤ weight(T) }`**: a triple about the program, whatever words
`propose` gives it.  `post` is anything that follows. -/
theorem matching_answer {G : Graph} {n long s : Nat} (ready : Checker.ready G n long = true) (hs : s < 2 ^ n) (words : List Nat) {post : Option Nat → Prop}
    (none : post none) (some : ∀ x, G.Best s x 0 → post (some (G.observables x))) :
    Answer (W := List Nat) ⟨Checker.program, fun s words => IR.begin (Checker.image G n s (words.take long))⟩ words s post := by
  refine ⟨?_, .inl none⟩
  have w := Checker.program_sound (Checker.image_start (s := s) (Checker.Ready.of ready (List.length_take_le long words)) ) hs fun _ => 0
  rw [← Checker.image_length] at w
  refine .complete (IR.valid_iff_wp.2 fun _ e => e ▸ ?_)
  exact IR.wp_mono (fun t h => h.elim fun x h => h.2 ▸ some x h.1) _ w

/-- **What `matching` promises**: `{ any s } matching { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → weight(C) ≤ weight(T) }`, one triple about its
program for all syndromes of `n` detectors, whatever is proposed to it. -/
theorem matching_spec {G : Graph} {n long : Nat} (ready : Checker.ready G n long = true) :
    Promises (W := List Nat) ⟨Checker.program, fun s words => IR.begin (Checker.image G n s (words.take long))⟩ (· < 2 ^ n)
      fun s c => c = none ∨ ∃ x, G.Best s x 0 ∧ c = some (G.observables x) :=
  fun _ hs words => matching_answer ready hs words (.inl rfl) fun x best => .inr ⟨x, best, rfl⟩

end LerProof
