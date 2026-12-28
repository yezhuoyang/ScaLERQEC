import LerProof.Prob
import DecoderProof.Promises
/-!
# A logic for probabilities at the end of an experiment

An experiment is a program with noise: `noise ; c ← D(s)`.  `T` are the errors that happen, `s = ∂T` is their syndrome, `L(T)` are the observables
that they flip, and the decoder `D` answers `c`, or nothing: then `c = ⊥`.  The judgement `Derives D X B ⋈ q` says how likely the event `B` about `T`
and `c` is.  The rules have the names of `LogicalQ/Risk.lean`; here all numbers are fractions, and the errors can have any type.

| rule | says |
| --- | --- |
| H-sum | the probability of a set of errors is its expected value, a number that the kernel can bound |
| H-promise | `{s = ∂T} D {not B}` for all `T` in `A`, triples about the program of the decoder: then `B` is at most as likely as `T` not in `A` |
| H-differ | `{s = ∂T} D {B}` for all `T` in `A`: then `B` is at least as likely as `T` in `A` |
| H-twins | sets of errors with the same syndrome, and whatever the answer is, `B` holds for all of them but one: a lower end for every decoder |
| H-union | the probability of `A ∨ B` is at most the sum |
| H-minus | what `A` has without `B` is missing in `A ∧ B` |
| H-weaken | larger events, larger numbers |
| H-both | an upper and a lower end that are equal |
| H-noise | the same noise, described with other errors |

What is derived is true: `Derives.sound`.
-/
namespace LerProof
open DecoderProof
open DecoderProof.IR (Triple Ends)

/-! ## Experiments -/

/-- Errors that happen with some probabilities.  `E f` is the expected value of `f T`, `seen T` is the syndrome `∂T` that the decoder gets, and
`flips T` are the observables `L(T)` that are flipped. -/
structure Experiment where
  Error : Type
  E : (Error → Rat) → Rat
  one : E (fun _ => 1) = 1
  add : ∀ f g : Error → Rat, E (fun T => f T + g T) = E f + E g
  mono : ∀ {f g : Error → Rat}, (∀ T, f T ≤ g T) → E f ≤ E g
  seen : Error → Nat
  flips : Error → Nat

namespace Experiment
variable (X : Experiment)

/-- An event about the errors and the answer of the decoder, where `none` is `⊥`. -/
abbrev Event : Type := X.Error → Option Nat → Prop

/-- `ℙ[A]` for a set `A` of errors. -/
noncomputable def ℙ (A : X.Error → Prop) : Rat := X.E fun T => ind (A T)

/-- **The risk**: the probability that the experiment `noise ; c ← D(s)` ends with `B`. -/
noncomputable def risk (D : Nat → Option Nat) (B : X.Event) : Rat := X.ℙ fun T => B T (D (X.seen T))

/-- `c ≠ L(T)`.  This holds for `c = ⊥`, too. -/
def noneOrOther : X.Event := fun T c => c ≠ some (X.flips T)

/-- `c ≠ ⊥ ∧ c ≠ L(T)` -/
def otherAnswer : X.Event := fun T c => c ≠ none ∧ c ≠ some (X.flips T)

/-- The same experiment, where the decoder gets only the detectors in `mask`. -/
def only (mask : Nat) : Experiment := { X with seen := fun T => X.seen T &&& mask }

/-- `T` and `S` are twins for `B`: they have the same syndrome, and `B` holds for one of them, whatever the answer is. -/
def Twin (B : X.Event) (T S : X.Error) : Prop := X.seen T = X.seen S ∧ ∀ c, B T c ∨ B S c

/-- Errors with the same syndrome that flip different observables: no answer is `L(T)` and `L(S)`. -/
theorem twin_of {T S : X.Error} (same : X.seen T = X.seen S) (other : X.flips T ≠ X.flips S) : X.Twin X.noneOrOther T S :=
  ⟨same, fun c => Classical.byCases (fun e : c = some (X.flips T) => .inr fun e' => other (Option.some.inj (e.symm.trans e'))) .inl⟩

/-- **Groups of twins with weights.**  A group is a list of errors of which each two are twins.  Every group has a weight, and `sum Φ` is the sum over all
groups of `weight(Y) · Φ(Y)`: it is additive, it is monotone, and it sees no other lists than groups.  No error gives away more than its own
probability, for the expected value of any `f`. -/
structure Groups (Twin : X.Error → X.Error → Prop) where
  sum : (List X.Error → Rat) → Rat
  add : ∀ Φ Ψ : List X.Error → Rat, sum (fun Y => Φ Y + Ψ Y) = sum Φ + sum Ψ
  mono : ∀ {Φ Ψ : List X.Error → Rat}, (∀ Y, Y.Pairwise Twin → Φ Y ≤ Ψ Y) → sum Φ ≤ sum Ψ
  own : ∀ f : X.Error → Rat, (∀ T, 0 ≤ f T) → sum (fun Y => rsum Y f) ≤ X.E f

/-- **Shares**: all groups are pairs, and `sum Φ` is the sum over all pairs of `share(T, S) · Φ(T, S)`. -/
structure Shares (Twin : X.Error → X.Error → Prop) where
  sum : (X.Error → X.Error → Rat) → Rat
  add : ∀ Φ Ψ : X.Error → X.Error → Rat, sum (fun T S => Φ T S + Ψ T S) = sum Φ + sum Ψ
  mono : ∀ {Φ Ψ : X.Error → X.Error → Rat}, (∀ T S, Twin T S → Φ T S ≤ Ψ T S) → sum Φ ≤ sum Ψ
  own : ∀ f : X.Error → Rat, (∀ T, 0 ≤ f T) → sum (fun T S => f T + f S) ≤ X.E f

variable {X}

/-- Pairs are groups. -/
def Shares.groups {Twin : X.Error → X.Error → Prop} (share : X.Shares Twin) : X.Groups Twin where
  sum Φ := share.sum fun T S => Φ [T, S]
  add _ _ := share.add _ _
  mono le := share.mono fun T S twin => le _ (List.pairwise_pair.2 twin)
  own f pos := Rat.le_trans (share.mono fun T S _ => by simp only [rsum_cons, rsum_nil]; grind) (share.own f pos)

/-- Groups as a list: group number `i` is `Y i` and has the weight `w i`. -/
def Groups.ofList {ι : Type} {Twin : X.Error → X.Error → Prop} (l : List ι) (w : ι → Rat) (Y : ι → List X.Error) (pos : ∀ i ∈ l, 0 ≤ w i)
    (twin : ∀ i ∈ l, (Y i).Pairwise Twin) (own : ∀ f : X.Error → Rat, (∀ T, 0 ≤ f T) → rsum l (fun i => w i * rsum (Y i) f) ≤ X.E f) :
    X.Groups Twin where
  sum Φ := rsum l fun i => w i * Φ (Y i)
  add Φ Ψ := by rw [← rsum_add]; exact rsum_congr fun i _ => Rat.mul_add _ _ _
  mono le := rsum_le fun i hi => Rat.mul_le_mul_of_nonneg_left (le _ (twin i hi)) (pos i hi)
  own := own

/-- Shares as a list: pair number `i` is `(T i, S i)` and has the share `w i`. -/
def Shares.ofList {ι : Type} {Twin : X.Error → X.Error → Prop} (l : List ι) (w : ι → Rat) (T S : ι → X.Error) (pos : ∀ i ∈ l, 0 ≤ w i)
    (twin : ∀ i ∈ l, Twin (T i) (S i)) (own : ∀ f : X.Error → Rat, (∀ T, 0 ≤ f T) → rsum l (fun i => w i * (f (T i) + f (S i))) ≤ X.E f) :
    X.Shares Twin where
  sum Φ := rsum l fun i => w i * Φ (T i) (S i)
  add Φ Ψ := by rw [← rsum_add]; exact rsum_congr fun i _ => Rat.mul_add _ _ _
  mono le := rsum_le fun i hi => Rat.mul_le_mul_of_nonneg_left (le _ _ (twin i hi)) (pos i hi)
  own := own

theorem prob_mono {A B : X.Error → Prop} (h : ∀ T, A T → B T) : X.ℙ A ≤ X.ℙ B := X.mono fun T => ind_mono (h T)

theorem prob_or (A B : X.Error → Prop) : X.ℙ (fun T => A T ∨ B T) ≤ X.ℙ A + X.ℙ B := by
  unfold ℙ
  rw [← X.add]
  refine X.mono fun T => ?_
  have a₀ := ind_nonneg (A T)
  have b₀ := ind_nonneg (B T)
  by_cases a : A T
  · rw [ind_true a, ind_true (Or.inl a)]; grind
  · by_cases b : B T
    · rw [ind_true b, ind_true (Or.inr b)]; grind
    · rw [ind_false (fun h => h.elim a b)]; grind

/-- Whatever the decoder is, `B` holds for all errors of a group but one. -/
theorem group_le {B : X.Event} (D : Nat → Option Nat) {Y : List X.Error} (twins : Y.Pairwise (X.Twin B)) :
    (Y.length : Rat) - 1 ≤ rsum Y fun T => ind (B T (D (X.seen T))) := by
  induction Y with
  | nil => show ((0 : Nat) : Rat) - 1 ≤ 0; grind
  | cons T Y ih =>
    obtain ⟨here, rest⟩ := List.pairwise_cons.1 twins
    have ih := ih rest
    rw [List.length_cons, rsum_cons, Rat.natCast_add]
    by_cases b : B T (D (X.seen T))
    · rw [ind_true b]; grind
    · -- then it holds for all others
      have all : ∀ Z : List X.Error, (∀ S ∈ Z, X.Twin B T S) → (rsum Z fun S => ind (B S (D (X.seen S)))) = Z.length := by
        intro Z here
        induction Z with
        | nil => rfl
        | cons S Z more =>
          obtain ⟨⟨same, one⟩, here⟩ := List.forall_mem_cons.1 here
          rw [rsum_cons, more here, ind_true (same ▸ (one _).resolve_left b), List.length_cons, Rat.natCast_add]; grind
      rw [all Y here, ind_false b]; grind

/-- `A` with and without `B`. -/
theorem prob_split (A B : X.Error → Prop) : X.ℙ A = X.ℙ (fun T => A T ∧ B T) + X.ℙ fun T => A T ∧ ¬ B T := by
  unfold ℙ
  rw [← X.add]
  congr 1; funext T
  by_cases a : A T
  · by_cases b : B T
    · rw [ind_true a, ind_true ⟨a, b⟩, ind_false (fun h => h.2 b)]; grind
    · rw [ind_true a, ind_false (fun h => b h.2), ind_true ⟨a, b⟩]; grind
  · rw [ind_false a, ind_false (fun h => a h.1), ind_false (fun h => a h.1)]; grind

/-- Each event about errors has a probability from 0 to 1. -/
theorem prob_nonneg (A : X.Error → Prop) : 0 ≤ X.ℙ A := by
  have zero : X.E (fun _ => 0) = 0 := by
    have := X.add (fun _ => 0) fun _ => 0
    rw [show (fun _ : X.Error => (0 : Rat) + 0) = fun _ => 0 from funext fun _ => by grind] at this
    grind
  exact zero ▸ X.mono fun _ => ind_nonneg _

theorem prob_le_one (A : X.Error → Prop) : X.ℙ A ≤ 1 := X.one ▸ X.mono fun _ => ind_le_one _

end Experiment

/-! ## The judgement -/

/-- `≤`, `≥` and `=` -/
inductive Sign | le | ge | eq

/-- What the signs mean. -/
def Sign.Holds : Sign → Rat → Rat → Prop
  | .le, r, q => r ≤ q
  | .ge, r, q => q ≤ r
  | .eq, r, q => r = q

/-- `D` is what the program `C` answers.  The words that a program outside proposes may depend on the syndrome, and nothing is known about them.
Where the program refuses, `D` has no answer. -/
def Computes {W : Type} (C : IR.Decoder W) (words : Nat → W) (D : Nat → Option Nat) : Prop := ∀ s o, C.Answers s (words s) o ↔ D s = some o

/-- `{s = ∂T} C {post c}`: a triple of the logic of DecoderIR, where `c = ⊥` if the program refuses.  If `post ⊥` does not hold, then it is a triple
for the program that must not refuse. -/
def Answer {W : Type} (C : IR.Decoder W) (words : W) (s : Nat) (post : Option Nat → Prop) : Prop :=
  Triple (· = C.start s words) C.program (fun e => post (some (e.var 15))) ∧
    (post none ∨ Triple (· = C.start s words) C.program.sure fun _ => True)

/-- **Derivations** of how likely an event at the end of the experiment is. -/
inductive Derives (D : Nat → Option Nat) : (X : Experiment) → X.Event → Sign → Rat → Prop
  /-- H-sum -/
  | sum {X : Experiment} (A : X.Error → Prop) : Derives D X (fun T _ => A T) .eq (X.ℙ A)
  /-- H-promise.  The triple has to come from one derivation about the program, for all syndromes and for all words from outside, as for
  `matching_spec`, and not from a run of the program for each syndrome.  `Derives.promise_spec` asks for it in this form. -/
  | promise {X : Experiment} {W : Type} {C : IR.Decoder W} {words : Nat → W} (is : Computes C words D) {A : X.Error → Prop} {B : X.Event} {q : Rat} :
      (∀ T, A T → Answer C (words (X.seen T)) (X.seen T) fun c => ¬ B T c) → Derives D X (fun T _ => ¬ A T) .le q → Derives D X B .le q
  /-- H-differ.  For the triple the same holds as for H-promise, see `Derives.differ_spec`. -/
  | differ {X : Experiment} {W : Type} {C : IR.Decoder W} {words : Nat → W} (is : Computes C words D) {A : X.Error → Prop} {B : X.Event} {q : Rat} :
      (∀ T, A T → Answer C (words (X.seen T)) (X.seen T) fun c => B T c) → Derives D X (fun T _ => A T) .ge q → Derives D X B .ge q
  /-- H-twins: groups of errors with weights.  No error gives away more than its own probability.  For pairs see `Derives.pairs`. -/
  | twins {X : Experiment} {B : X.Event} (groups : X.Groups (X.Twin B)) : Derives D X B .ge (groups.sum fun Y => Y.length - 1)
  /-- H-union -/
  | union {X : Experiment} {A B : X.Event} {a b : Rat} : Derives D X A .le a → Derives D X B .le b → Derives D X (fun T c => A T c ∨ B T c) .le (a + b)
  /-- H-minus -/
  | minus {X : Experiment} {A B : X.Event} {a q : Rat} : Derives D X A .le a → Derives D X (fun T c => A T c ∧ ¬ B T c) .ge q →
      Derives D X (fun T c => A T c ∧ B T c) .le (a - q)
  /-- H-weaken, for an upper end -/
  | upper {X : Experiment} {A B : X.Event} {s : Sign} {a b : Rat} : s ≠ .ge → (∀ T c, B T c → A T c) → Derives D X A s a → a ≤ b → Derives D X B .le b
  /-- H-weaken, for a lower end -/
  | lower {X : Experiment} {A B : X.Event} {s : Sign} {a b : Rat} : s ≠ .le → (∀ T c, A T c → B T c) → Derives D X A s a → b ≤ a → Derives D X B .ge b
  /-- H-both -/
  | both {X : Experiment} {A : X.Event} {q : Rat} : Derives D X A .le q → Derives D X A .ge q → Derives D X A .eq q
  /-- H-noise: `s = ∂T` and `L(T)` have the same law in both experiments, and the event is about them and `c`. -/
  | noise {X Y : Experiment} (same : ∀ g : Nat → Nat → Rat, X.E (fun T => g (X.seen T) (X.flips T)) = Y.E fun T => g (Y.seen T) (Y.flips T))
      {B : Nat → Nat → Option Nat → Prop} {s : Sign} {q : Rat} :
      Derives D Y (fun T c => B (Y.seen T) (Y.flips T) c) s q → Derives D X (fun T c => B (X.seen T) (X.flips T) c) s q

/-- What a triple says about the answer. -/
theorem Answer.is {W : Type} {C : IR.Decoder W} {words : Nat → W} {D : Nat → Option Nat} (is : Computes C words D) {s : Nat}
    {post : Option Nat → Prop} (h : Answer C (words s) s post) : post (D s) := by
  obtain ⟨partly, always⟩ := h
  cases e : D s with
  | some o =>
    obtain ⟨t, ends, rfl⟩ := (is s o).2 e
    rcases IR.wp_ends (partly.wp _ rfl) with ⟨_, none⟩ | ⟨t', ends', holds, _⟩
    · exact absurd ends (none t)
    · exact ends.unique ends' ▸ holds
  | none =>
    refine always.resolve_right fun total => ?_
    obtain ⟨t, ends, _⟩ := IR.ends_iff.2 total _ rfl
    have := (is s _).1 ⟨t, ends, rfl⟩
    rw [e] at this; cases this

theorem Answer.weaken {W : Type} {C : IR.Decoder W} {words : W} {s : Nat} {post post' : Option Nat → Prop} (h : Answer C words s post)
    (le : ∀ c, post c → post' c) : Answer C words s post' :=
  ⟨.weaken (fun _ => id) h.1 fun _ => le _, h.2.imp_left (le _)⟩

/-- What a decoder promises: `{ any s } C { spec s c }` for the syndromes in `S`, whatever words a program outside gives it. -/
def Promises {W : Type} (C : IR.Decoder W) (S : Nat → Prop) (spec : Nat → Option Nat → Prop) : Prop := ∀ s, S s → ∀ words, Answer C words s (spec s)

/-- H-promise from what the decoder promises, one triple for all syndromes. -/
theorem Derives.promise_spec {D : Nat → Option Nat} {X : Experiment} {W : Type} {C : IR.Decoder W} {words : Nat → W} (is : Computes C words D)
    {S : Nat → Prop} {spec : Nat → Option Nat → Prop} (promises : Promises C S spec) {A : X.Error → Prop} {B : X.Event} {q : Rat}
    (inside : ∀ T, A T → S (X.seen T)) (follows : ∀ T, A T → ∀ c, spec (X.seen T) c → ¬ B T c) (rest : Derives D X (fun T _ => ¬ A T) .le q) :
    Derives D X B .le q :=
  .promise is (fun T a => (promises _ (inside T a) _).weaken (follows T a)) rest

/-- H-differ from what the decoder promises, one triple for all syndromes. -/
theorem Derives.differ_spec {D : Nat → Option Nat} {X : Experiment} {W : Type} {C : IR.Decoder W} {words : Nat → W} (is : Computes C words D)
    {S : Nat → Prop} {spec : Nat → Option Nat → Prop} (promises : Promises C S spec) {A : X.Error → Prop} {B : X.Event} {q : Rat}
    (inside : ∀ T, A T → S (X.seen T)) (follows : ∀ T, A T → ∀ c, spec (X.seen T) c → B T c) (rest : Derives D X (fun T _ => A T) .ge q) :
    Derives D X B .ge q :=
  .differ is (fun T a => (promises _ (inside T a) _).weaken (follows T a)) rest

/-- **What is derived is true.** -/
theorem Derives.sound {D : Nat → Option Nat} {X : Experiment} {B : X.Event} {s : Sign} {q : Rat} (h : Derives D X B s q) : s.Holds (X.risk D B) q := by
  induction h with
  | sum A => exact rfl
  | promise is triple _ ih => exact Rat.le_trans (Experiment.prob_mono fun T b a => (triple T a).is is b) ih
  | differ is triple _ ih => exact Rat.le_trans ih (Experiment.prob_mono fun T a => (triple T a).is is)
  | twins groups => exact Rat.le_trans (groups.mono fun Y twins => Experiment.group_le D twins) (groups.own _ fun _ => ind_nonneg _)
  | union _ _ iha ihb => exact Rat.le_trans (Experiment.prob_or _ _) (Rat.le_trans (Rat.add_le_add_right.2 iha) (Rat.add_le_add_left.2 ihb))
  | @minus X A B a q _ _ iha ihb =>
    have split := Experiment.prob_split (fun T => A T (D (X.seen T))) fun T => B T (D (X.seen T))
    simp only [Sign.Holds, Experiment.risk] at iha ihb ⊢
    grind
  | @upper X A B s a b hs imp _ le ih =>
    refine Rat.le_trans (Experiment.prob_mono fun T => imp T _) (Rat.le_trans ?_ le)
    cases s
    · exact ih
    · exact absurd rfl hs
    · exact ih ▸ Rat.le_refl
  | @lower X A B s a b hs imp _ le ih =>
    refine Rat.le_trans (Rat.le_trans le ?_) (Experiment.prob_mono fun T => imp T _)
    cases s
    · exact absurd rfl hs
    · exact ih
    · exact ih ▸ Rat.le_refl
  | both _ _ iha ihb => exact Rat.le_antisymm iha ihb
  | @noise X Y same B s q _ ih =>
    have : X.risk D (fun T c => B (X.seen T) (X.flips T) c) = Y.risk D fun T c => B (Y.seen T) (Y.flips T) c :=
      same fun s l => ind (B s l (D s))
    exact this ▸ ih

/-- H-twins for pairs. -/
theorem Derives.pairs {D : Nat → Option Nat} {X : Experiment} {B : X.Event} (share : X.Shares (X.Twin B)) :
    Derives D X B .ge (share.sum fun _ _ => 1) := by
  refine .lower (by simp) (fun _ _ => id) (.twins share.groups) (share.mono fun T S _ => ?_)
  show (1 : Rat) ≤ ((2 : Nat) : Rat) - 1
  have : ((2 : Nat) : Rat) = 2 := rfl
  grind

end LerProof
