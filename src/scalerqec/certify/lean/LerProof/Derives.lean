import LerProof.Prob
import DecoderProof.Promises
/-!
# A logic for probabilities at the end of an experiment

An experiment is a program with noise: `noise ; c ← D(s)`.  `T` are the errors that happen, `s = ∂T` is their syndrome, `L(T)` are the observables
that they flip, and the decoder `D` answers `c`, or nothing: then `c = ⊥`.  The judgement `Derives D X B ⋈ q` says how likely the event `B` about `T`
and `c` is.  Three rules are the logic, and H-noise, which changes the experiment (`Derives.Rules`).  The other ones are theorems about them.  These are the
rules of `LogicalQ/Risk.lean`; here all numbers are fractions, and the errors can have any type.

| rule | says |
| --- | --- |
| **H-sum** | the probability of a set of errors is its expected value, a number that the kernel can bound |
| **H-minus** | `ℙ[A ∧ B] = ℙ[A] − ℙ[A ∧ ¬B]`, for an upper end or for a lower one |
| **H-groups** | errors with the same syndrome have the same answer, and `⊥` is one: if `B` holds for `k` errors of a group with every answer, or with each answer that the decoder promises, then the group has `k` times its weight |
| **H-noise** | the same noise, described with other errors |
| H-promise | `{s = ∂T} D {not B}` for all `T` in `A`, triples about the program of the decoder: then `B` is at most as likely as `T` not in `A` |
| H-differ | `{s = ∂T} D {B}` for all `T` in `A`: then `B` is at least as likely as `T` in `A` |
| H-twins | sets of errors with the same syndrome, and whatever the answer is, `B` holds for all of them but one: a lower end for every decoder |
| H-union | the probability of `A ∨ B` is at most the sum |
| H-weaken | larger events, larger numbers |
| H-both | an upper and a lower end that are equal |

H-sum is the only rule that knows how likely all errors are together, so without it there is no upper end.  H-minus is the only one that takes
something away, so without it there is no upper end for an event about the answer.  H-groups is the only one that looks at the decoder.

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

/-- **Groups of errors with weights.**  A group is a list of errors with the property `Group`.  Every group has a weight, and `sum Φ` is the sum over all
groups of `weight(Y) · Φ(Y)`: it is additive, it is monotone, and it sees no other lists than groups.  No error gives away more than its own
probability, for the expected value of any `f`. -/
structure Weights (Group : List X.Error → Prop) where
  sum : (List X.Error → Rat) → Rat
  add : ∀ Φ Ψ : List X.Error → Rat, sum (fun Y => Φ Y + Ψ Y) = sum Φ + sum Ψ
  mono : ∀ {Φ Ψ : List X.Error → Rat}, (∀ Y, Group Y → Φ Y ≤ Ψ Y) → sum Φ ≤ sum Ψ
  own : ∀ f : X.Error → Rat, (∀ T, 0 ≤ f T) → sum (fun Y => rsum Y f) ≤ X.E f

/-- **Groups of twins with weights**: each two errors of a group are twins. -/
abbrev Groups (Twin : X.Error → X.Error → Prop) := X.Weights fun Y => Y.Pairwise Twin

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

open Classical in
/-- For so many of these errors the event happens, if the answer is `c`. -/
noncomputable def howMany (B : X.Event) (Y : List X.Error) (c : Option Nat) : Nat := Y.countP fun T => decide (B T c)

theorem howMany_cons (B : X.Event) (T : X.Error) (Y : List X.Error) (c : Option Nat) :
    (howMany B (T :: Y) c : Rat) = ind (B T c) + howMany B Y c := by
  unfold howMany
  rw [List.countP_cons]
  by_cases b : B T c
  · rw [ind_true b, if_pos (by simpa using b), Rat.natCast_add]; grind
  · rw [ind_false b, if_neg (by simpa using b)]; grind

/-- As a sum. -/
theorem howMany_sum (B : X.Event) (c : Option Nat) : ∀ Y : List X.Error, (howMany B Y c : Rat) = rsum Y fun T => ind (B T c)
  | [] => rfl
  | T :: Y => by rw [howMany_cons, howMany_sum B c Y, rsum_cons]

/-- Whatever the answer is, the event happens for all errors of a group but one, if each two are twins. -/
theorem howMany_twins {B : X.Event} (c : Option Nat) {Y : List X.Error} (twins : Y.Pairwise (X.Twin B)) : Y.length - 1 ≤ howMany B Y c := by
  induction Y with
  | nil => exact Nat.zero_le _
  | cons T Y ih =>
    obtain ⟨here, rest⟩ := List.pairwise_cons.1 twins
    have ih := ih rest
    unfold howMany at ih ⊢
    rw [List.countP_cons, List.length_cons]
    by_cases b : B T c
    · rw [if_pos (by simpa using b)]; omega
    · rw [if_neg (by simpa using b), List.countP_eq_length.2 fun S hS => by simpa using ((here S hS).2 c).resolve_left b]; omega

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

/-- An upper end or a lower one. -/
inductive Direction | most | least

/-- What they mean. -/
def Direction.Holds : Direction → Rat → Rat → Prop
  | .most, r, q => r ≤ q
  | .least, r, q => q ≤ r

/-- The other one. -/
def Direction.other : Direction → Direction
  | .most => .least
  | .least => .most

/-- A group of errors with one syndrome, so the decoder has one answer for them: with every answer, or with each one that the program of the decoder
promises, `B` holds for at least `k` of them.  The triple has to come from one derivation about the program, for all syndromes and for all words from
outside, as for `matching_spec`, and not from a run of the program for each syndrome.  `Derives.promise_spec` asks for it in this form. -/
def Alike {X : Experiment} (D : Nat → Option Nat) (B : X.Event) (k : List X.Error → Nat) (Y : List X.Error) : Prop :=
  (∀ T ∈ Y, ∀ S ∈ Y, X.seen S = X.seen T) ∧ ((∀ c, k Y ≤ X.howMany B Y c) ∨ ∃ T ∈ Y, ∃ (W : Type) (C : IR.Decoder W) (words : Nat → W),
    Computes C words D ∧ Answer C (words (X.seen T)) (X.seen T) fun c => k Y ≤ X.howMany B Y c)

/-- **The rules**: `ℙ[B] ≤ q` or `ℙ[B] ≥ q`.  All other rules are theorems about these. -/
inductive Derives.Rules (D : Nat → Option Nat) : (X : Experiment) → X.Event → Direction → Rat → Prop
  /-- H-sum -/
  | sum {X : Experiment} (A : X.Error → Prop) (s : Direction) : Derives.Rules D X (fun T _ => A T) s (X.ℙ A)
  /-- H-minus -/
  | minus {X : Experiment} {A B : X.Event} {s : Direction} {a b : Rat} : Derives.Rules D X A s a → Derives.Rules D X (fun T c => A T c ∧ ¬ B T c) s.other b →
      Derives.Rules D X (fun T c => A T c ∧ B T c) s (a - b)
  /-- H-groups -/
  | group {X : Experiment} {B : X.Event} {q : Rat} (k : List X.Error → Nat) (groups : X.Weights (Alike D B k)) : q ≤ groups.sum (fun Y => k Y) →
      Derives.Rules D X B .least q
  /-- H-noise: `s = ∂T` and `L(T)` have the same law in both experiments, and the event is about them and `c`. -/
  | noise {X Y : Experiment} (same : ∀ g : Nat → Nat → Rat, X.E (fun T => g (X.seen T) (X.flips T)) = Y.E fun T => g (Y.seen T) (Y.flips T))
      {B : Nat → Nat → Option Nat → Prop} {s : Direction} {q : Rat} :
      Derives.Rules D Y (fun T c => B (Y.seen T) (Y.flips T) c) s q → Derives.Rules D X (fun T c => B (X.seen T) (X.flips T) c) s q

/-- **Derivations** of how likely an event at the end of the experiment is. -/
def Derives (D : Nat → Option Nat) (X : Experiment) (B : X.Event) : Sign → Rat → Prop
  | .le, q => Derives.Rules D X B .most q
  | .ge, q => Derives.Rules D X B .least q
  | .eq, q => Derives.Rules D X B .most q ∧ Derives.Rules D X B .least q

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

/-- What the rules say is true. -/
theorem Derives.Rules.sound {D : Nat → Option Nat} {X : Experiment} {B : X.Event} {s : Direction} {q : Rat} (h : Rules D X B s q) : s.Holds (X.risk D B) q := by
  induction h with
  | sum A s => cases s <;> exact Rat.le_refl
  | @minus X A B s a b _ _ iha ihb =>
    have split := Experiment.prob_split (fun T => A T (D (X.seen T))) fun T => B T (D (X.seen T))
    cases s <;> simp only [Direction.Holds, Direction.other, Experiment.risk] at iha ihb ⊢ <;> grind
  | @group X B q k groups le =>
    refine Rat.le_trans le (Rat.le_trans (groups.mono fun Y alike => ?_) (groups.own (fun T => ind (B T (D (X.seen T)))) fun _ => ind_nonneg _))
    obtain ⟨same, many⟩ := alike
    -- the errors of a group have one answer
    have here : ∀ T ∈ Y, (X.howMany B Y (D (X.seen T)) : Rat) = rsum Y fun T => ind (B T (D (X.seen T))) := fun T hT =>
      (Experiment.howMany_sum B _ Y).trans (rsum_congr fun S hS => by rw [same T hT S hS])
    rcases many with all | ⟨T, hT, W, C, words, is, answer⟩
    · match h : Y with
      | [] => exact Rat.natCast_le_natCast.2 (all none)
      | T :: Y => exact here T List.mem_cons_self ▸ Rat.natCast_le_natCast.2 (all _)
    · exact here T hT ▸ Rat.natCast_le_natCast.2 (answer.is is)
  | @noise X Y same B s q _ ih =>
    have : X.risk D (fun T c => B (X.seen T) (X.flips T) c) = Y.risk D fun T c => B (Y.seen T) (Y.flips T) c :=
      same fun s l => ind (B s l (D s))
    exact this ▸ ih

/-- **What is derived is true.** -/
theorem Derives.sound {D : Nat → Option Nat} {X : Experiment} {B : X.Event} {s : Sign} {q : Rat} (h : Derives D X B s q) : s.Holds (X.risk D B) q := by
  cases s with
  | le => exact Rules.sound h
  | ge => exact Rules.sound h
  | eq => exact Rat.le_antisymm (Rules.sound h.1) (Rules.sound h.2)

/-! ## The other rules -/

/-- Other groups, if each of the first ones is one of them. -/
def Experiment.Weights.imp {X : Experiment} {G H : List X.Error → Prop} (w : X.Weights G) (h : ∀ Y, G Y → H Y) : X.Weights H where
  sum := w.sum
  add := w.add
  mono le := w.mono fun Y g => le Y (h Y g)
  own := w.own

/-- Each error of `A` alone, with its probability. -/
noncomputable def Experiment.Weights.each {X : Experiment} (A : X.Error → Prop) {G : List X.Error → Prop} (h : ∀ T, A T → G [T]) : X.Weights G where
  sum Φ := X.E fun T => ind (A T) * Φ [T]
  add Φ Ψ := by rw [← X.add]; exact congrArg X.E (funext fun T => Rat.mul_add _ _ _)
  mono le := X.mono fun T => by
    by_cases a : A T
    · rw [ind_true a, Rat.one_mul, Rat.one_mul]; exact le _ (h T a)
    · rw [ind_false a, Rat.zero_mul, Rat.zero_mul]; exact Rat.le_refl
  own f pos := X.mono fun T => by
    show ind (A T) * (f T + 0) ≤ f T
    rw [Rat.add_zero]
    by_cases a : A T
    · rw [ind_true a, Rat.one_mul]; exact Rat.le_refl
    · rw [ind_false a, Rat.zero_mul]; exact pos T

namespace Derives.Rules
variable {D : Nat → Option Nat} {X : Experiment}

/-- The same event in other words, and the same number. -/
theorem same {A B : X.Event} {s : Direction} {a b : Rat} (h : Rules D X A s a) (iff : ∀ T c, A T c ↔ B T c) (eq : a = b) : Rules D X B s b := by
  have : B = A := funext fun T => funext fun c => propext (iff T c).symm
  rwa [this, ← eq]

/-- Everything together. -/
theorem all (s : Direction) : Rules D X (fun _ _ => True) s (X.ℙ fun _ => True) := .sum (fun _ => True) s

/-- No probability is below zero. -/
theorem zero {B : X.Event} {q : Rat} (le : q ≤ 0) : Rules D X B .least q := by
  refine .group (fun _ => 0) (.each (fun _ => False) fun _ no => no.elim) (Rat.le_trans le ?_)
  show 0 ≤ X.E fun T => ind False * ((0 : Nat) : Rat)
  rw [show (fun _ : X.Error => ind False * ((0 : Nat) : Rat)) = fun _ => ind False from funext fun _ => by rw [ind_false id, Rat.zero_mul]]
  exact Experiment.prob_nonneg _

theorem not {A : X.Event} {s : Direction} {a : Rat} (h : Rules D X A s a) : Rules D X (fun T c => ¬ A T c) s.other ((X.ℙ fun _ => True) - a) := by
  have h' : Rules D X (fun T c => True ∧ ¬ ¬ A T c) s.other.other a := by
    have : s.other.other = s := by cases s <;> rfl
    rw [this]; exact h.same (fun T c => by simp) rfl
  exact (Rules.minus (.all s.other) h').same (fun T c => by simp) rfl

theorem larger {A B : X.Event} {a b : Rat} (imp : ∀ T c, B T c → A T c) (h : Rules D X A .most a) (le : a ≤ b) : Rules D X B .most b :=
  (Rules.minus (B := B) h (.zero (q := a - b) (by grind))).same (fun T c => ⟨And.right, fun b => ⟨imp T c b, b⟩⟩) (by grind)

theorem smaller {A B : X.Event} {a b : Rat} (imp : ∀ T c, A T c → B T c) (h : Rules D X A .least a) (le : b ≤ a) : Rules D X B .least b :=
  (Rules.not (Rules.larger (b := (X.ℙ fun _ => True) - b) (fun T c no a => no (imp T c a)) h.not (by grind))).same
    (fun T c => Classical.not_not) (by grind)

theorem either {A B : X.Event} {a b : Rat} (h : Rules D X A .most a) (g : Rules D X B .most b) : Rules D X (fun T c => A T c ∨ B T c) .most (a + b) :=
  (Rules.not (Rules.minus (B := fun T c => ¬ B T c) h.not (g.larger (fun T c x => Classical.not_not.1 x.2) Rat.le_refl))).same
    (fun T c => by by_cases a : A T c <;> by_cases b : B T c <;> simp [a, b]) (by grind)

/-- If the program of the decoder promises `B` for the errors `A`, then `A` without `B` does not happen. -/
theorem gives {W : Type} {C : IR.Decoder W} {words : Nat → W} (is : Computes C words D) {A : X.Error → Prop} {B : X.Event}
    (triple : ∀ T, A T → Answer C (words (X.seen T)) (X.seen T) fun c => B T c) : Rules D X (fun T c => A T ∧ ¬ B T c) .most 0 := by
  have each : Rules D X (fun T c => A T ∧ B T c) .least (X.ℙ A) := by
    refine .group (fun _ => 1) (.each A fun T a => ⟨fun S hS R hR => ?_, .inr ⟨T, List.mem_cons_self, W, C, words, is, (triple T a).weaken fun c b => ?_⟩⟩) ?_
    · rw [List.mem_singleton.1 hS, List.mem_singleton.1 hR]
    · exact List.countP_pos_iff.2 ⟨T, List.mem_cons_self, by simpa using ⟨a, b⟩⟩
    · exact X.mono fun T => by show ind (A T) ≤ ind (A T) * ((1 : Nat) : Rat); exact Rat.mul_one _ ▸ Rat.le_refl
  exact (Rules.minus (B := fun T c => ¬ B T c) (.sum A .most) (each.same (fun T c => by simp) rfl)).same (fun _ _ => Iff.rfl) (Rat.sub_self)
end Derives.Rules

section
variable {D : Nat → Option Nat} {X : Experiment}

/-- H-sum -/
theorem Derives.sum (A : X.Error → Prop) : Derives D X (fun T _ => A T) .eq (X.ℙ A) := ⟨.sum A .most, .sum A .least⟩

/-- H-weaken, for an upper end -/
theorem Derives.upper {A B : X.Event} {s : Sign} {a b : Rat} (up : s ≠ .ge) (imp : ∀ T c, B T c → A T c) (h : Derives D X A s a) (le : a ≤ b) :
    Derives D X B .le b := by
  cases s with
  | le => exact Rules.larger imp h le
  | ge => exact absurd rfl up
  | eq => exact Rules.larger imp h.1 le

/-- H-weaken, for a lower end -/
theorem Derives.lower {A B : X.Event} {s : Sign} {a b : Rat} (low : s ≠ .le) (imp : ∀ T c, A T c → B T c) (h : Derives D X A s a) (le : b ≤ a) :
    Derives D X B .ge b := by
  cases s with
  | le => exact absurd rfl low
  | ge => exact Rules.smaller imp h le
  | eq => exact Rules.smaller imp h.2 le

/-- H-both -/
theorem Derives.both {A : X.Event} {q : Rat} (h : Derives D X A .le q) (g : Derives D X A .ge q) : Derives D X A .eq q := ⟨h, g⟩

/-- H-union -/
theorem Derives.union {A B : X.Event} {a b : Rat} (h : Derives D X A .le a) (g : Derives D X B .le b) : Derives D X (fun T c => A T c ∨ B T c) .le (a + b) :=
  Rules.either h g

/-- H-minus -/
theorem Derives.minus {A B : X.Event} {a q : Rat} (h : Derives D X A .le a) (g : Derives D X (fun T c => A T c ∧ ¬ B T c) .ge q) :
    Derives D X (fun T c => A T c ∧ B T c) .le (a - q) := Rules.minus (s := .most) h g

/-- **H-promise**.  For the triple see `Alike`. -/
theorem Derives.promise {W : Type} {C : IR.Decoder W} {words : Nat → W} (is : Computes C words D) {A : X.Error → Prop} {B : X.Event} {q : Rat}
    (triple : ∀ T, A T → Answer C (words (X.seen T)) (X.seen T) fun c => ¬ B T c) (h : Derives D X (fun T _ => ¬ A T) .le q) : Derives D X B .le q :=
  Rules.larger (fun T _ b => (Classical.em (A T)).elim (fun a => .inr ⟨a, Classical.not_not.2 b⟩) .inl)
    (Rules.either h (.gives is (B := fun T c => ¬ B T c) triple)) (by grind)

/-- **H-differ**.  For the triple see `Alike`. -/
theorem Derives.differ {W : Type} {C : IR.Decoder W} {words : Nat → W} (is : Computes C words D) {A : X.Error → Prop} {B : X.Event} {q : Rat}
    (triple : ∀ T, A T → Answer C (words (X.seen T)) (X.seen T) fun c => B T c) (h : Derives D X (fun T _ => A T) .ge q) : Derives D X B .ge q :=
  Rules.smaller (fun _ _ => And.right) (Rules.minus (s := .least) h (.gives is triple)) (by grind)

/-- **H-groups** -/
theorem Derives.group {B : X.Event} (k : List X.Error → Nat) (groups : X.Weights (Alike D B k)) : Derives D X B .ge (groups.sum fun Y => k Y) :=
  Rules.group k groups Rat.le_refl

/-- **H-twins**: groups of errors of which each two are twins.  For pairs see `Derives.pairs`. -/
theorem Derives.twins {B : X.Event} (groups : X.Groups (X.Twin B)) : Derives D X B .ge (groups.sum fun Y => Y.length - 1) := by
  refine Rules.group (fun Y => Y.length - 1) (groups.imp fun Y twins => ⟨?_, .inl fun c => Experiment.howMany_twins c twins⟩) (groups.mono fun Y _ => ?_)
  · induction Y with
    | nil => exact nofun
    | cons R Y ih =>
      obtain ⟨here, rest⟩ := List.pairwise_cons.1 twins
      intro T hT S hS
      rcases List.mem_cons.1 hT with rfl | inT <;> rcases List.mem_cons.1 hS with rfl | inS
      · rfl
      · exact (here S inS).1.symm
      · exact (here T inT).1
      · exact ih rest T inT S inS
  · match Y with
    | [] => show ((0 : Nat) : Rat) - 1 ≤ ((0 : Nat) : Rat); grind
    | T :: Y => show ((Y.length + 1 : Nat) : Rat) - 1 ≤ (Y.length : Rat); rw [Rat.natCast_add]; grind

/-- **H-noise**: `s = ∂T` and `L(T)` have the same law in both experiments, and the event is about them and `c`. -/
theorem Derives.noise {X Y : Experiment} (same : ∀ g : Nat → Nat → Rat, X.E (fun T => g (X.seen T) (X.flips T)) = Y.E fun T => g (Y.seen T) (Y.flips T))
    {B : Nat → Nat → Option Nat → Prop} {s : Sign} {q : Rat} (h : Derives D Y (fun T c => B (Y.seen T) (Y.flips T) c) s q) :
    Derives D X (fun T c => B (X.seen T) (X.flips T) c) s q := by
  cases s with
  | le => exact Rules.noise same h
  | ge => exact Rules.noise same h
  | eq => exact ⟨.noise same h.1, .noise same h.2⟩
end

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

/-- H-twins for pairs. -/
theorem Derives.pairs {D : Nat → Option Nat} {X : Experiment} {B : X.Event} (share : X.Shares (X.Twin B)) :
    Derives D X B .ge (share.sum fun _ _ => 1) := by
  refine .lower (by simp) (fun _ _ => id) (.twins share.groups) (share.mono fun T S _ => ?_)
  show (1 : Rat) ≤ ((2 : Nat) : Rat) - 1
  have : ((2 : Nat) : Rat) = 2 := rfl
  grind

end LerProof
