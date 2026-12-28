import DecoderProof.Lightest
import LerProof.Program
import LerProof.Trial
/-!
# The interval of a specification

A specification of a decoder says which answers are allowed for each syndrome.  Many decoders keep it, and each of them has
its own logical error rate.  The *range* of the specification is the interval from the least to the greatest of these rates.
Both ends are attained, so the specification alone says nothing more about the error rate than that it lies in this
interval.  A smarter specification allows less, and its interval is smaller (`Range.mono`).

At the lower end each syndrome gets the most likely of its allowed answers, and at the upper end the least likely one.  So
the width of the interval is a sum over the syndromes, and a syndrome contributes only if the specification allows two
answers for it that are not equally likely (`Range.width`, `Range.point_iff`).  For large codes nobody can compute this sum.
There the interval is enclosed by the probabilities of two events: that every allowed answer is wrong, and that some allowed
answer is wrong (`Range.event_le`, `Range.le_event`).

All of this holds for any trial that yields a syndrome and the observables that were flipped, in particular for noisy
circuits (`Circuit.finite`) and detector error models (`Dem.finite`).  The last part of the file is a ladder of
specifications, from `anything` to `just D`, which allows the answers of a single decoder only.
-/
namespace LerProof
open DecoderProof

/-- A specification of a decoder: `Q s b` says that the answer `b` is allowed for the syndrome `s`. -/
abbrev Spec := Nat → Nat → Prop

namespace Spec
variable {Q Q' R : Spec} {S : Nat → Nat → Prop} {D : Nat → Nat}

/-- The decoder `D` gives allowed answers only. -/
def Kept (Q : Spec) (D : Nat → Nat) : Prop := ∀ s, Q s (D s)

/-- Every syndrome has an allowed answer. -/
def Total (Q : Spec) : Prop := ∀ s, ∃ b, Q s b

/-- `Q'` is at least as strict as `Q`: it allows no other answers. -/
def Refines (Q' Q : Spec) : Prop := ∀ s b, Q' s b → Q s b

/-- Both specifications at once. -/
def both (Q Q' : Spec) : Spec := fun s b => Q s b ∧ Q' s b

/-- The specification `Q`, but only for the syndromes that occur if all outcomes lie in `S`. -/
def on (Q : Spec) (S : Nat → Nat → Prop) : Spec := fun s b => (∃ l, S s l) → Q s b

/-- A specification that some decoder keeps is total, and the other way round. -/
theorem total_iff : Q.Total ↔ ∃ D, Q.Kept D :=
  ⟨fun h => Classical.axiomOfChoice h, fun ⟨D, h⟩ s => ⟨D s, h s⟩⟩

/-- A stricter specification is one that fewer decoders keep. -/
theorem refines_iff (h : Q'.Total) : Q'.Refines Q ↔ ∀ D, Q'.Kept D → Q.Kept D := by
  refine ⟨fun r D hD s => r _ _ (hD s), fun r s b hb => ?_⟩
  obtain ⟨D, hD⟩ := total_iff.1 h
  have := r (fun t => if t = s then b else D t) (fun t => by
    by_cases e : t = s
    · simp only [if_pos e]; exact e ▸ hb
    · simp only [if_neg e]; exact hD t) s
  simpa using this

/-- Every specification is as strict as itself. -/
theorem Refines.refl (Q : Spec) : Q.Refines Q := fun _ _ h => h

/-- To be stricter is transitive. -/
theorem Refines.trans (h : R.Refines Q') (h' : Q'.Refines Q) : R.Refines Q := fun _ _ a => h' _ _ (h _ _ a)

/-- To keep both specifications is to keep each of them. -/
theorem both_kept : (Q.both Q').Kept D ↔ Q.Kept D ∧ Q'.Kept D := forall_and

/-- Both specifications together are stricter than each of them. -/
theorem both_refines : (Q.both Q').Refines Q ∧ (Q.both Q').Refines Q' := ⟨fun _ _ h => h.1, fun _ _ h => h.2⟩

/-- To keep `Q.on S` is to give allowed answers to the syndromes that occur. -/
theorem on_kept : (Q.on S).Kept D ↔ ∀ s l, S s l → Q s (D s) :=
  ⟨fun h s l hs => h s ⟨l, hs⟩, fun h s ⟨l, hs⟩ => h s l hs⟩

/-- `Q.on S` asks for less than `Q`. -/
theorem refines_on : Q.Refines (Q.on S) := fun _ _ h _ => h

end Spec

/-! ## The range -/

/-- The range of a specification: `lo` is the least and `hi` the greatest error rate among the decoders that keep `Q`.  To
keep `Q` means to give an allowed answer to every number `s`, also to those that never occur as a syndrome.  So a
specification that allows nothing for such an `s` has no range, although it demands something impossible only where it does
not matter.  Take `Q.on S` then, which speaks only about the syndromes that occur (`Range.on_iff`). -/
structure Range (E : (Nat → Nat → Rat) → Rat) (Q : Spec) (lo hi : Rat) : Prop where
  within : ∀ {D}, Q.Kept D → lo ≤ failure E D ∧ failure E D ≤ hi
  low : ∃ D, Q.Kept D ∧ failure E D = lo
  high : ∃ D, Q.Kept D ∧ failure E D = hi

namespace Range
variable {E : (Nat → Nat → Rat) → Rat} {S : Nat → Nat → Prop} {Q Q' : Spec} {lo hi lo' hi' : Rat}

/-- The ends are in order. -/
theorem le (r : Range E Q lo hi) : lo ≤ hi :=
  let ⟨_, hD, _⟩ := r.low; Rat.le_trans (r.within hD).1 (r.within hD).2

/-- Only total specifications have a range. -/
theorem total (r : Range E Q lo hi) : Q.Total := let ⟨D, hD, _⟩ := r.low; Spec.total_iff.2 ⟨D, hD⟩

/-- A bound holds for all decoders that keep `Q` exactly if it holds for the lower end. -/
theorem le_iff (r : Range E Q lo hi) {a : Rat} : a ≤ lo ↔ ∀ {D}, Q.Kept D → a ≤ failure E D :=
  ⟨fun h _ hD => Rat.le_trans h (r.within hD).1, fun h => let ⟨_, hD, e⟩ := r.low; e ▸ h hD⟩

/-- A bound holds for all decoders that keep `Q` exactly if it holds for the upper end. -/
theorem ge_iff (r : Range E Q lo hi) {b : Rat} : hi ≤ b ↔ ∀ {D}, Q.Kept D → failure E D ≤ b :=
  ⟨fun h _ hD => Rat.le_trans (r.within hD).2 h, fun h => let ⟨_, hD, e⟩ := r.high; e ▸ h hD⟩

/-- **A smarter specification has a smaller interval.** -/
theorem mono (h : Q'.Refines Q) (r : Range E Q lo hi) (r' : Range E Q' lo' hi') : lo ≤ lo' ∧ hi' ≤ hi :=
  ⟨r'.le_iff.2 fun hD => (r.within fun s => h _ _ (hD s)).1, r'.ge_iff.2 fun hD => (r.within fun s => h _ _ (hD s)).2⟩

/-- A specification has only one range. -/
theorem unique (r : Range E Q lo hi) (r' : Range E Q lo' hi') : lo = lo' ∧ hi = hi' :=
  have a := r.mono (.refl Q) r'
  have b := r'.mono (.refl Q) r
  ⟨Rat.le_antisymm a.1 b.1, Rat.le_antisymm b.2 a.2⟩

/-- What holds for the ends of some range of `Q`, such as the bounds of `exact_interval`, holds for every range of `Q`. -/
theorem of_exists {P : Rat → Rat → Prop} (found : ∃ lo hi, Range E Q lo hi ∧ P lo hi) (r : Range E Q lo hi) : P lo hi :=
  have ⟨_, _, r', h⟩ := found
  have ⟨a, b⟩ := r'.unique r
  a ▸ b ▸ h

/-- The range of two specifications together lies in both ranges. -/
theorem both (r : Range E Q lo hi) (r' : Range E Q' lo' hi') {a b : Rat} (t : Range E (Q.both Q') a b) :
    (lo ≤ a ∧ b ≤ hi) ∧ lo' ≤ a ∧ b ≤ hi' :=
  ⟨r.mono Spec.both_refines.1 t, r'.mono Spec.both_refines.2 t⟩

/-- A function has a range of one number. -/
theorem function (E : (Nat → Nat → Rat) → Rat) (D : Nat → Nat) :
    Range E (fun s b => b = D s) (failure E D) (failure E D) where
  within h := (funext h : _ = D) ▸ ⟨Rat.le_refl, Rat.le_refl⟩
  low := ⟨D, fun _ => rfl, rfl⟩
  high := ⟨D, fun _ => rfl, rfl⟩

end Range

/-! ## Syndromes that do not occur -/

section
variable {E : (Nat → Nat → Rat) → Rat} {S : Nat → Nat → Prop} {Q : Spec} {lo hi : Rat}

/-- Only the outcomes that are possible matter. -/
theorem Trial.congr (T : Trial E S) {f g : Nat → Nat → Rat} (h : ∀ s l, S s l → f s l = g s l) : E f = E g :=
  Rat.le_antisymm (T.mono fun s l hs => h s l hs ▸ Rat.le_refl) (T.mono fun s l hs => h s l hs ▸ Rat.le_refl)

/-- Decoders that agree on the syndromes that occur have the same error rate. -/
theorem Trial.agree (T : Trial E S) {D D' : Nat → Nat} (h : ∀ s l, S s l → D s = D' s) : failure E D = failure E D' :=
  T.congr fun s l hs => by rw [h s l hs]

/-- A specification may as well speak only about the syndromes that occur. -/
theorem Range.on_iff (T : Trial E S) (hQ : Q.Total) : Range E (Q.on S) lo hi ↔ Range E Q lo hi := by
  obtain ⟨D₀, h₀⟩ := Spec.total_iff.1 hQ
  have change {D : Nat → Nat} (hD : (Q.on S).Kept D) : ∃ D', Q.Kept D' ∧ failure E D' = failure E D := by
    classical
    refine ⟨fun s => if ∃ l, S s l then D s else D₀ s, fun s => ?_, T.agree fun s l hs => if_pos ⟨l, hs⟩⟩
    by_cases occurs : ∃ l, S s l
    · simp only [if_pos occurs]; exact hD s occurs
    · simp only [if_neg occurs]; exact h₀ s
  have same (D : Nat → Nat) (hD : Q.Kept D) : (Q.on S).Kept D := fun s _ => hD s
  constructor
  · intro r
    refine ⟨fun hD => r.within (same _ hD), ?_, ?_⟩
    · obtain ⟨D, hD, e⟩ := r.low; obtain ⟨D', hD', e'⟩ := change hD; exact ⟨D', hD', e'.trans e⟩
    · obtain ⟨D, hD, e⟩ := r.high; obtain ⟨D', hD', e'⟩ := change hD; exact ⟨D', hD', e'.trans e⟩
  · intro r
    refine ⟨fun hD => ?_, ?_, ?_⟩
    · obtain ⟨D', hD', e⟩ := change hD; exact e ▸ r.within hD'
    · obtain ⟨D, hD, e⟩ := r.low; exact ⟨D, same D hD, e⟩
    · obtain ⟨D, hD, e⟩ := r.high; exact ⟨D, same D hD, e⟩

/-! ## Event rules -/

/-- **Lower event rule.**  If all allowed answers are wrong whenever `A` happens, the interval lies above the probability
of `A`. -/
theorem Range.event_le (T : Trial E S) (r : Range E Q lo hi) {A : Nat → Nat → Prop}
    (h : ∀ s l, S s l → A s l → ∀ b, Q s b → b ≠ l) : E (fun s l => ind (A s l)) ≤ lo :=
  r.le_iff.2 fun {D} hD => T.mono fun s l hs => by
    by_cases a : A s l
    · rw [ind_true a, if_neg (h s l hs a _ (hD s))]; exact Rat.le_refl
    · rw [ind_false a]; split <;> decide

/-- **Upper event rule.**  If `B` happens whenever some allowed answer is wrong, the interval lies below the probability of
`B`. -/
theorem Range.le_event (T : Trial E S) (r : Range E Q lo hi) {B : Nat → Nat → Prop}
    (h : ∀ s l, S s l → ∀ b, Q s b → b ≠ l → B s l) : hi ≤ E fun s l => ind (B s l) :=
  r.ge_iff.2 fun {D} hD => T.mono fun s l hs => by
    split
    · exact ind_nonneg _
    · rw [ind_true (h s l hs _ (hD s) ‹_›)]; exact Rat.le_refl

/-- An event and its opposite. -/
theorem Trial.not (T : Trial E S) (A : Nat → Nat → Prop) : (E fun s l => ind (¬A s l)) = 1 - E fun s l => ind (A s l) := by
  rw [← T.other]
  exact T.congr fun s l _ => by
    by_cases a : A s l
    · rw [ind_true a, ind_false (not_not_intro a)]; grind
    · rw [ind_false a, ind_true a]; grind

/-- The lower event rule for upper bounds of probabilities, which are what certificates prove: all allowed answers are wrong
unless `B` happens, and `B` has at most the probability `ε`. -/
theorem Range.not_event_le (T : Trial E S) (r : Range E Q lo hi) {B : Nat → Nat → Prop}
    (h : ∀ s l, S s l → ¬B s l → ∀ b, Q s b → b ≠ l) {ε : Rat} (hB : E (fun s l => ind (B s l)) ≤ ε) : 1 - ε ≤ lo := by
  have := r.event_le T h
  rw [T.not] at this
  grind

/-- The same without a number: `Pr[B] ≥ 1 - lo`. -/
theorem Range.event_not_ge (T : Trial E S) (r : Range E Q lo hi) {A : Nat → Nat → Prop}
    (h : ∀ s l, S s l → A s l → ∀ b, Q s b → b ≠ l) : 1 - lo ≤ E fun s l => ind (¬A s l) := by
  have := r.event_le T h
  rw [T.not]
  grind

/-- Both rules with the best events for them: every allowed answer is wrong, and some allowed answer is wrong. -/
theorem Range.enclosed (T : Trial E S) (r : Range E Q lo hi) :
    E (fun s l => ind (∀ b, Q s b → b ≠ l)) ≤ lo ∧ hi ≤ E fun s l => ind (∃ b, Q s b ∧ b ≠ l) :=
  ⟨r.event_le T fun _ _ _ h => h, r.le_event T fun _ _ _ b hb ne => ⟨b, hb, ne⟩⟩

end

/-! ## Where the width comes from -/

/-- A trial in which expected values add up and only finitely many outcomes are possible: each syndrome that occurs is in the
list `ss`, and the observables are numbers below `m`. -/
structure FiniteTrial (E : (Nat → Nat → Rat) → Rat) (S : Nat → Nat → Prop) (ss : List Nat) (m : Nat) : Prop
    extends Trial E S where
  add : ∀ f g : Nat → Nat → Rat, E (fun s l => f s l + g s l) = E f + E g
  distinct : ss.Nodup
  listed : ∀ s l, S s l → s ∈ ss
  below : ∀ s l, S s l → l < m

/-- Joint mass: the probability that the syndrome is `s` and the observables are `b`. -/
noncomputable def joint (E : (Nat → Nat → Rat) → Rat) (s b : Nat) : Rat := E fun t l => ind (t = s ∧ l = b)

/-- The greatest joint mass of an allowed answer to the syndrome `s`. -/
noncomputable def Spec.most (Q : Spec) (E : (Nat → Nat → Rat) → Rat) (s : Nat) : Rat :=
  Classical.epsilon fun x => (∃ b, Q s b ∧ joint E s b = x) ∧ ∀ b, Q s b → joint E s b ≤ x

/-- The least joint mass of an allowed answer to the syndrome `s`. -/
noncomputable def Spec.least (Q : Spec) (E : (Nat → Nat → Rat) → Rat) (s : Nat) : Rat :=
  Classical.epsilon fun x => (∃ b, Q s b ∧ joint E s b = x) ∧ ∀ b, Q s b → x ≤ joint E s b

/-- A sum with only one term. -/
theorem rsum_only {α : Type} {ss : List α} (distinct : ss.Nodup) {s : α} (hs : s ∈ ss) {f : α → Rat}
    (h : ∀ t, t ≠ s → f t = 0) : rsum ss f = f s := by
  induction ss with
  | nil => simp at hs
  | cons t ss ih =>
    obtain ⟨new, distinct⟩ := List.nodup_cons.1 distinct
    rcases List.mem_cons.1 hs with rfl | hs
    · rw [rsum_cons, rsum_congr fun t ht => h t fun e => new (e ▸ ht), rsum_zero, Rat.add_zero]
    · rw [rsum_cons, h t fun e => new (e ▸ hs), ih distinct hs, Rat.zero_add]

/-- One of the allowed answers has the greatest value, if only finitely many answers have a value besides zero. -/
private theorem greatest {A : Nat → Prop} (hA : ∃ b, A b) {v : Nat → Rat} {m : Nat} (zero : ∀ b, m ≤ b → v b = 0) :
    ∃ b, A b ∧ ∀ c, A c → v c ≤ v b := by
  -- compare a first answer with those below `n`, one after the other
  have among (n : Nat) {a : Nat} (ha : A a) : ∃ b, A b ∧ v a ≤ v b ∧ ∀ c < n, A c → v c ≤ v b := by
    induction n with
    | zero => exact ⟨a, ha, Rat.le_refl, fun c hc => absurd hc (Nat.not_lt_zero c)⟩
    | succ n ih =>
      obtain ⟨b, hb, le, all⟩ := ih
      by_cases better : A n ∧ v b ≤ v n
      · refine ⟨n, better.1, Rat.le_trans le better.2, fun c hc h => ?_⟩
        rcases Nat.lt_succ_iff_lt_or_eq.1 hc with hc | rfl
        · exact Rat.le_trans (all c hc h) better.2
        · exact Rat.le_refl
      · refine ⟨b, hb, le, fun c hc h => ?_⟩
        rcases Nat.lt_succ_iff_lt_or_eq.1 hc with hc | rfl
        · exact all c hc h
        · exact Rat.le_total.resolve_right fun le => better ⟨h, le⟩
  by_cases far : ∃ a, m ≤ a ∧ A a
  · obtain ⟨a, ha, h⟩ := far
    obtain ⟨b, hb, le, all⟩ := among m h
    refine ⟨b, hb, fun c hc => ?_⟩
    rcases Nat.lt_or_ge c m with near | far
    · exact all c near hc
    · rw [zero c far, ← zero a ha]; exact le
  · obtain ⟨a, h⟩ := hA
    obtain ⟨b, hb, _, all⟩ := among m h
    exact ⟨b, hb, fun c hc => all c (Nat.lt_of_not_le fun far' => far ⟨c, far', hc⟩) hc⟩

namespace FiniteTrial
variable {E : (Nat → Nat → Rat) → Rat} {S : Nat → Nat → Prop} {ss : List Nat} {m : Nat} {Q : Spec} {lo hi : Rat}

/-- The expected value of zero. -/
theorem zero (T : FiniteTrial E S ss m) : (E fun _ _ => 0) = 0 := by
  have := T.add (fun _ _ => 0) fun _ _ => 0
  simp only [Rat.add_zero] at this
  grind

/-- Expected values of finite sums. -/
theorem sum (T : FiniteTrial E S ss m) {α : Type} (l : List α) (f : α → Nat → Nat → Rat) :
    (E fun s o => rsum l fun a => f a s o) = rsum l fun a => E (f a) := by
  induction l with
  | nil => exact T.zero
  | cons a l ih => simp only [rsum_cons]; rw [T.add, ih]

/-- **The error rate as a sum.**  For each syndrome a decoder saves the joint mass of its answer. -/
theorem failure_eq (T : FiniteTrial E S ss m) (D : Nat → Nat) : failure E D = 1 - rsum ss fun s => joint E s (D s) := by
  simp only [joint]
  rw [← T.sum, ← T.other]
  exact T.congr fun s l hs => by
    rw [rsum_only T.distinct (T.listed s l hs) fun t ht => ind_false fun e => ht e.1.symm]
    by_cases right : D s = l
    · rw [if_pos right, ind_true ⟨rfl, right.symm⟩]; grind
    · rw [if_neg right, ind_false fun e => right e.2.symm]; grind

/-- Joint masses are probabilities, so they are not negative. -/
theorem joint_nonneg (T : FiniteTrial E S ss m) (s b : Nat) : 0 ≤ joint E s b :=
  T.zero ▸ T.mono fun _ _ _ => ind_nonneg _

/-- Answers that never are right have no joint mass. -/
private theorem joint_far (T : FiniteTrial E S ss m) (s : Nat) {b : Nat} (hb : m ≤ b) : joint E s b = 0 :=
  (T.congr fun t l ht => ind_false fun e => by have := T.below t l ht; omega).trans T.zero

/-- `Q.most` is attained by an allowed answer, and no allowed answer is more likely. -/
theorem most_spec (T : FiniteTrial E S ss m) (hQ : Q.Total) (s : Nat) :
    (∃ b, Q s b ∧ joint E s b = Q.most E s) ∧ ∀ b, Q s b → joint E s b ≤ Q.most E s := by
  obtain ⟨b, hb, all⟩ := greatest (hQ s) fun _ => T.joint_far s
  exact Classical.epsilon_spec (p := fun x => (∃ b, Q s b ∧ joint E s b = x) ∧ ∀ b, Q s b → joint E s b ≤ x)
    ⟨_, ⟨b, hb, rfl⟩, all⟩

/-- `Q.least` is attained by an allowed answer, and no allowed answer is less likely. -/
theorem least_spec (T : FiniteTrial E S ss m) (hQ : Q.Total) (s : Nat) :
    (∃ b, Q s b ∧ joint E s b = Q.least E s) ∧ ∀ b, Q s b → Q.least E s ≤ joint E s b := by
  obtain ⟨b, hb, all⟩ := greatest (hQ s) (v := fun b => -joint E s b) fun b hb => by rw [T.joint_far s hb]; rfl
  exact Classical.epsilon_spec (p := fun x => (∃ b, Q s b ∧ joint E s b = x) ∧ ∀ b, Q s b → x ≤ joint E s b)
    ⟨_, ⟨b, hb, rfl⟩, fun c hc => Rat.neg_le_neg_iff.1 (all c hc)⟩

/-- **Every total specification has a range.**  At the lower end each syndrome gets the most likely of its allowed answers,
and at the upper end the least likely one. -/
theorem range (T : FiniteTrial E S ss m) (hQ : Q.Total) :
    Range E Q (1 - rsum ss (Q.most E)) (1 - rsum ss (Q.least E)) := by
  obtain ⟨best, hb⟩ := Classical.axiomOfChoice fun s => (T.most_spec hQ s).1
  obtain ⟨worst, hw⟩ := Classical.axiomOfChoice fun s => (T.least_spec hQ s).1
  refine ⟨fun {D} hD => ?_, ⟨best, fun s => (hb s).1, ?_⟩, ⟨worst, fun s => (hw s).1, ?_⟩⟩
  · have most := rsum_le (l := ss) fun s _ => (T.most_spec hQ s).2 _ (hD s)
    have least := rsum_le (l := ss) fun s _ => (T.least_spec hQ s).2 _ (hD s)
    rw [T.failure_eq]
    grind
  · rw [T.failure_eq, rsum_congr fun s _ => (hb s).2]
  · rw [T.failure_eq, rsum_congr fun s _ => (hw s).2]

end FiniteTrial

namespace Range
variable {E : (Nat → Nat → Rat) → Rat} {S : Nat → Nat → Prop} {ss : List Nat} {m : Nat} {Q : Spec} {lo hi : Rat}

/-- The ends of a range as sums over the syndromes. -/
theorem ends (r : Range E Q lo hi) (T : FiniteTrial E S ss m) :
    lo = 1 - rsum ss (Q.most E) ∧ hi = 1 - rsum ss (Q.least E) := r.unique (T.range r.total)

/-- **Where the width comes from.**  A syndrome contributes the difference between the most and the least likely of its
allowed answers. -/
theorem width (r : Range E Q lo hi) (T : FiniteTrial E S ss m) :
    hi - lo = rsum ss fun s => Q.most E s - Q.least E s := by
  have sum := rsum_add ss (fun s => Q.most E s - Q.least E s) (Q.least E)
  rw [rsum_congr fun s _ => (by grind : Q.most E s - Q.least E s + Q.least E s = Q.most E s)] at sum
  rw [(r.ends T).1, (r.ends T).2]
  grind

/-- **The interval is a single number** exactly if, for each syndrome that occurs, all allowed answers are equally likely. -/
theorem point_iff (r : Range E Q lo hi) (T : FiniteTrial E S ss m) :
    lo = hi ↔ ∀ s ∈ ss, ∀ b c, Q s b → Q s c → joint E s b = joint E s c := by
  have width := r.width T
  have most := T.most_spec r.total
  have least := T.least_spec r.total
  constructor
  · intro same s hs b c hb hc
    have le (s : Nat) (_ : s ∈ ss) : 0 ≤ Q.most E s - Q.least E s := by
      obtain ⟨b, hb, _⟩ := (most s).1
      have := (most s).2 b hb; have := (least s).2 b hb; grind
    have := le_rsum le hs
    have := (most s).2 b hb; have := (most s).2 c hc
    have := (least s).2 b hb; have := (least s).2 c hc
    grind
  · intro same
    rw [rsum_congr (g := fun _ => 0) fun s hs => ?_, rsum_zero] at width
    · grind
    · obtain ⟨b, hb, eb⟩ := (most s).1
      obtain ⟨c, hc, ec⟩ := (least s).1
      have := same s hs b c hb hc
      grind

/-- The interval is not wider than the probability that the specification leaves a choice between the right answer and a
wrong one. -/
theorem width_le (r : Range E Q lo hi) (T : FiniteTrial E S ss m) :
    hi - lo ≤ E fun s l => ind (Q s l ∧ ∃ b, Q s b ∧ b ≠ l) := by
  obtain ⟨D, hD, rfl⟩ := r.low
  obtain ⟨D', hD', rfl⟩ := r.high
  have : failure E D' ≤ E fun s l => (if D s = l then 0 else 1) + ind (Q s l ∧ ∃ b, Q s b ∧ b ≠ l) :=
    T.mono fun s l _ => by
      have pos := ind_nonneg (Q s l ∧ ∃ b, Q s b ∧ b ≠ l)
      by_cases right : D s = l
      · by_cases right' : D' s = l
        · rw [if_pos right, if_pos right']; grind
        · rw [if_pos right, if_neg right', ind_true ⟨right ▸ hD s, D' s, hD' s, right'⟩]; grind
      · rw [if_neg right]; split <;> grind
  rw [T.add] at this
  change _ ≤ failure E D + _ at this
  grind

end Range

/-! ## Circuits and detector error models -/

/-- What a run of the circuit can yield: one bit for each detector and one for each observable. -/
def Circuit.Yields (C : Circuit) (s l : Nat) : Prop := s < 2 ^ C.detectors.length ∧ l < 2 ^ C.observables.length

/-- One bit for each set. -/
private theorem parities_lt (m : Nat → Bool) (sets : List (List Nat)) : parities m sets < 2 ^ sets.length := by
  induction sets with
  | nil => exact Nat.one_pos
  | cons l sets ih => rw [parities, List.length_cons, Nat.pow_succ]; split <;> omega

/-- A noisy circuit is a trial with finitely many outcomes. -/
theorem Circuit.finite {C : Circuit} (hC : C.Proper) : FiniteTrial C.expect C.Yields
    (List.range (2 ^ C.detectors.length)) (2 ^ C.observables.length) := by
  have add (f g : Nat → Nat → Rat) : C.expect (fun s l => f s l + g s l) = C.expect f + C.expect g := by
    simp only [C.expect_eq]; exact Cmd.E_add ..
  refine ⟨⟨fun h => ?_, fun f => ?_⟩, add, List.nodup_range, fun s l hs => List.mem_range.2 hs.1, fun s l hs => hs.2⟩
  · simp only [C.expect_eq]
    exact Cmd.E_mono hC.fair (fun r => h _ _ ⟨parities_lt .., parities_lt ..⟩) _
  · have both := add (fun s l => 1 - f s l) f
    have one : (C.expect fun _ _ => 1) = 1 := by rw [C.expect_eq, Cmd.E_const]
    rw [show (fun s l => 1 - f s l + f s l) = fun _ _ => (1 : Rat) by funext s l; grind, one] at both
    grind

/-- Flipping bits below `n` stays below `2^n`. -/
private theorem pick_lt {n : Nat} {ds : List Nat} (h : ∀ d ∈ ds, d < 2 ^ n) (e : Choice) : pick ds e < 2 ^ n := by
  induction ds generalizing e with
  | nil => exact Nat.two_pow_pos n
  | cons d ds ih =>
    rw [List.forall_mem_cons] at h
    refine Nat.xor_lt_two_pow ?_ (ih h.2 _)
    split
    · exact h.1
    · exact Nat.two_pow_pos n

/-- A detector error model with `n` detectors and `k` observables is a trial with finitely many outcomes. -/
theorem Dem.finite {M : Dem} (hM : M.Proper) {n k : Nat} (h : ∀ a ∈ M.mechs, a.dets < 2 ^ n ∧ a.obs < 2 ^ k) :
    FiniteTrial (expect M.den M.mechs) M.Occurs (List.range (2 ^ n)) (2 ^ k) := by
  refine ⟨M.trial hM, fun f g => ?_, List.nodup_range, ?_, ?_⟩
  · simp only [expect_eq]; exact Ex_add ..
  · rintro s l ⟨e, rfl, -⟩
    exact List.mem_range.2 (pick_lt (List.forall_mem_map.2 fun a ha => (h a ha).1) e)
  · rintro s l ⟨e, -, rfl⟩
    exact pick_lt (List.forall_mem_map.2 fun a ha => (h a ha).2) e

/-- **For every noisy circuit, a total specification has an interval of logical error rates.** -/
theorem Circuit.range {C : Circuit} (hC : C.Proper) {Q : Spec} (hQ : Q.Total) : ∃ lo hi, Range C.expect Q lo hi :=
  ⟨_, _, (C.finite hC).range hQ⟩

/-- Enough bits for all numbers in a list. -/
theorem bits_enough (l : List Nat) : ∃ n, ∀ a ∈ l, a < 2 ^ n := by
  refine ⟨l.sum, fun a ha => Nat.lt_of_le_of_lt ?_ Nat.lt_two_pow_self⟩
  induction l with
  | nil => simp at ha
  | cons b l ih =>
    rw [List.sum_cons]
    rcases List.mem_cons.1 ha with rfl | ha
    · omega
    · have := ih ha; omega

/-- Every detector error model has finitely many outcomes. -/
theorem Dem.finite_trial {M : Dem} (hM : M.Proper) : ∃ ss m, FiniteTrial (expect M.den M.mechs) M.Occurs ss m := by
  obtain ⟨n, hn⟩ := bits_enough (M.mechs.map (·.dets))
  obtain ⟨k, hk⟩ := bits_enough (M.mechs.map (·.obs))
  exact ⟨_, _, M.finite hM fun a ha => ⟨hn _ (List.mem_map_of_mem ha), hk _ (List.mem_map_of_mem ha)⟩⟩

/-- **For every detector error model, a total specification has an interval of logical error rates.** -/
theorem Dem.range {M : Dem} (hM : M.Proper) {Q : Spec} (hQ : Q.Total) :
    ∃ lo hi, Range (expect M.den M.mechs) Q lo hi :=
  have ⟨_, _, T⟩ := M.finite_trial hM
  ⟨_, _, T.range hQ⟩

/-- The logical error rate of a circuit lies in the interval of each specification that the decoder keeps. -/
theorem Range.circuit {C : Circuit} {Q : Spec} {lo hi : Rat} (r : Range C.expect Q lo hi) {D : Nat → Nat} (hD : Q.Kept D) :
    lo ≤ C.ler D ∧ C.ler D ≤ hi := r.within hD

/-- The logical error rate of a detector error model lies in the interval of each specification that the decoder keeps. -/
theorem Range.model {M : Dem} {Q : Spec} {lo hi : Rat} (r : Range (expect M.den M.mechs) Q lo hi) {D : Nat → Nat}
    (hD : Q.Kept D) : lo ≤ ler M D ∧ ler M D ≤ hi := r.within hD

/-! ## The ladder -/

namespace Spec

/-- Any answer at all, also numbers that are no prediction of the observables. -/
def anything : Spec := fun _ _ => True

/-- Some prediction for each of `k` observables. -/
def bits (k : Nat) : Spec := fun _ b => b < 2 ^ k

/-- The right answer after every run of the circuit with at most `t` faults.  All answers are allowed for syndromes that no
such run yields, also numbers that are no prediction.  Combine it with `bits` to exclude those. -/
def corrects (C : Circuit) (t : Nat) : Spec := fun s b => ∀ j ≤ t, ∀ f, Runs C.ops .none j f →
  parities f.m C.detectors = s → parities f.m C.observables = b

/-- The observables of an explanation that weighs at most `κ` more than the lightest one.  For a syndrome without an
explanation all answers are allowed, as in `MinWeight`. -/
def cheapest (G : Graph) (κ : Nat := 0) : Spec := fun s b =>
  (∃ x, G.syndrome x = s) → ∃ x, G.Best s x κ ∧ G.observables x = b

/-- The observables of an explanation that weighs at most `a / b` times as much as the lightest one.  For a syndrome
without an explanation all answers are allowed. -/
def approx (G : Graph) (a b : Nat) : Spec := fun s l => (∃ x, G.syndrome x = s) →
  ∃ x, (G.syndrome x = s ∧ ∀ y, G.syndrome y = s → b * G.weight x ≤ a * G.weight y) ∧ G.observables x = l

/-- An answer of the greatest joint mass. -/
def likeliest (E : (Nat → Nat → Rat) → Rat) : Spec := fun s b => ∀ c, joint E s c ≤ joint E s b

/-- An answer that is almost as likely: no other one has more than `x` times its joint mass. -/
def likely (E : (Nat → Nat → Rat) → Rat) (x : Rat) : Spec := fun s b => ∀ c, joint E s c ≤ x * joint E s b

/-- Exactly the answers of the decoder `D` on the syndromes that occur if all outcomes lie in `S`. -/
def just (S : Nat → Nat → Prop) (D : Nat → Nat) : Spec := on (fun s b => b = D s) S

variable {E : (Nat → Nat → Rat) → Rat} {S : Nat → Nat → Prop} {ss : List Nat} {m : Nat} {Q : Spec} {D : Nat → Nat}
  {C : Circuit} {G : Graph} {lo hi : Rat}

/-- Every specification refines `anything`. -/
theorem refines_anything : Q.Refines anything := fun _ _ _ => trivial

/-- `anything` allows an answer for each syndrome. -/
theorem anything_total : anything.Total := fun _ => ⟨0, trivial⟩

/-- `bits k` allows an answer for each syndrome. -/
theorem bits_total (k : Nat) : (bits k).Total := fun _ => ⟨0, Nat.two_pow_pos k⟩

/-- The upper end of `anything` is one: a decoder may give answers that are never right. -/
theorem anything_high (T : FiniteTrial E S ss m) (r : Range E anything lo hi) : hi = 1 := by
  have all : hi ≤ E fun _ _ => ind True := r.le_event T.toTrial fun _ _ _ _ _ _ => trivial
  have one : (E fun _ _ => ind True) = 1 := by
    have := T.not fun _ _ => False
    simp only [ind_false id, not_false_eq_true] at this
    rw [this, T.zero]; grind
  have never : failure E (fun _ => m) = 1 := by
    rw [T.failure_eq, rsum_congr fun s _ => T.joint_far s (Nat.le_refl m), rsum_zero]; grind
  exact Rat.le_antisymm (one ▸ all) (never ▸ (r.within fun _ => trivial).2)

/-- Answers that are no prediction at all make the interval of `bits k` longer at its upper end only. -/
theorem anything_range (T : FiniteTrial E S ss m) {k : Nat} (small : ∀ s l, S s l → l < 2 ^ k)
    (r : Range E (bits k) lo hi) : Range E anything lo 1 := by
  obtain ⟨lo', hi', r'⟩ : ∃ lo hi, Range E anything lo hi := ⟨_, _, T.range anything_total⟩
  obtain rfl := anything_high T r'
  have same : lo' = lo := Rat.le_antisymm (Range.mono refines_anything r' r).1 <| r'.le_iff.2 fun {D} _ => by
    refine Rat.le_trans (r.within (D := fun s => D s % 2 ^ k) fun s => Nat.mod_lt _ (Nat.two_pow_pos k)).1 ?_
    refine T.mono fun s l hs => ?_
    by_cases right : D s = l
    · rw [if_pos right, if_pos (show D s % _ = l by rw [right, Nat.mod_eq_of_lt (small s l hs)])]
      exact Rat.le_refl
    · rw [if_neg right]; split <;> grind
  exact same ▸ r'

/-- If only one bit is asked for, the interval is symmetric: the opposite of the best decoder is the worst one. -/
theorem bits_high (T : Trial E S) (single : ∀ s l, S s l → l < 2) (r : Range E (bits 1) lo hi) : hi = 1 - lo := by
  have opposite {D : Nat → Nat} (hD : (bits 1).Kept D) : failure E (fun s => 1 - D s) = 1 - failure E D := by
    rw [failure, failure, ← T.other]
    exact T.congr fun s l hs => by
      have : D s < 2 := hD s
      have := single s l hs
      by_cases right : D s = l
      · rw [if_pos right, if_neg (by omega)]; grind
      · rw [if_neg right, if_pos (by omega)]; grind
  have bit (D : Nat → Nat) : (bits 1).Kept fun s => 1 - D s := fun s => by show 1 - D s < 2; omega
  obtain ⟨D, hD, e⟩ := r.low
  obtain ⟨D', hD', e'⟩ := r.high
  have a := (r.within (bit D)).2
  have b := (r.within (bit D')).1
  rw [opposite hD] at a
  rw [opposite hD'] at b
  grind

/-- A decoder keeps `corrects C t` exactly if it corrects all combinations of at most `t` faults. -/
theorem corrects_kept {t : Nat} : (corrects C t).Kept D ↔ C.Corrects D t :=
  ⟨fun h j hj f run => (h _ j hj f run rfl).symm, fun h _ j hj f run e => e ▸ (h j hj f run).symm⟩

/-- So `corrects C t` is total exactly if some decoder corrects all combinations of at most `t` faults. -/
theorem corrects_total {t : Nat} : (corrects C t).Total ↔ ∃ D, C.Corrects D t :=
  total_iff.trans (exists_congr fun _ => corrects_kept)

/-- To correct more faults is a stricter demand. -/
theorem corrects_mono {t t' : Nat} (h : t ≤ t') : (corrects C t').Refines (corrects C t) :=
  fun _ _ a j hj => a j (Nat.le_trans hj h)

/-- A decoder keeps `cheapest G κ` exactly if it meets the contract of minimum-weight decoding with the tolerance `κ`. -/
theorem cheapest_kept {κ : Nat} : (cheapest G κ).Kept D ↔ MinWeight G D κ := Iff.rfl

/-- **Certificates bound the same interval.**  The theorem `bound` of `circuit_certificate` is about all decoders within the
matching contract, and this is a bound of the upper end. -/
theorem cheapest_high {κ : Nat} {b : Rat} (r : Range C.expect (cheapest G κ) lo hi)
    (bound : ∀ {D}, MinWeight G D κ → C.ler D ≤ b) : hi ≤ b := r.ge_iff.2 bound

/-- Less tolerance is a stricter demand. -/
theorem cheapest_mono {κ κ' : Nat} (h : κ ≤ κ') : (cheapest G κ).Refines (cheapest G κ') := fun _ _ a hs =>
  let ⟨x, hx, e⟩ := a hs; ⟨x, ⟨hx.1, fun y hy => Nat.le_trans (hx.2 y hy) (Nat.add_le_add_left h _)⟩, e⟩

/-- Some decoder always finds a lightest explanation, so the contract can be kept. -/
theorem cheapest_total (G : Graph) (κ : Nat) : (cheapest G κ).Total :=
  total_iff.2 ⟨lightest G, fun s => cheapest_mono (Nat.zero_le κ) s _ (lightest_minWeight G s)⟩

/-- A chain certificate shows that every decoder within the contract of minimum-weight decoding corrects `t` faults.  Then
the contract is the stricter demand of the two, so its interval lies in that of `corrects C t`. -/
theorem cheapest_refines_corrects {κ t : Nat} (h : ∀ {D}, MinWeight G D κ → C.Corrects D t) :
    (cheapest G κ).Refines (corrects C t) :=
  (refines_iff (cheapest_total G κ)).2 fun _ hD => corrects_kept.2 (h (cheapest_kept.1 hD))

/-- A smaller factor is a stricter demand. -/
theorem approx_mono {a b a' b' : Nat} (hb : 0 < b) (h : a * b' ≤ a' * b) : (approx G a b).Refines (approx G a' b') :=
  fun _ _ q hs => by
    obtain ⟨x, ⟨hx, light⟩, e⟩ := q hs
    refine ⟨x, ⟨hx, fun y hy => Nat.le_of_mul_le_mul_left ?_ hb⟩, e⟩
    calc b * (b' * G.weight x) = b' * (b * G.weight x) := by ac_rfl
      _ ≤ b' * (a * G.weight y) := Nat.mul_le_mul_left _ (light y hy)
      _ = (a * b') * G.weight y := by ac_rfl
      _ ≤ (a' * b) * G.weight y := Nat.mul_le_mul_right _ h
      _ = b * (a' * G.weight y) := by ac_rfl

/-- The lightest corrections are allowed for every factor of at least one. -/
theorem cheapest_refines_approx {a b : Nat} (h : b ≤ a) : (cheapest G).Refines (approx G a b) := fun _ _ q hs =>
  let ⟨x, hx, e⟩ := q hs; ⟨x, ⟨hx.1, fun y hy => Nat.mul_le_mul h (hx.2 y hy)⟩, e⟩

/-- Every factor of at least one can be kept. -/
theorem approx_total {a b : Nat} (h : b ≤ a) : (approx G a b).Total := fun s =>
  let ⟨l, hl⟩ := cheapest_total G 0 s; ⟨l, cheapest_refines_approx h s l hl⟩

/-- The decoder itself keeps `just S D`. -/
theorem just_total (S : Nat → Nat → Prop) (D : Nat → Nat) : (just S D).Total := fun s => ⟨D s, fun _ => rfl⟩

/-- `just S D` refines `Q` where it matters exactly if `D` keeps `Q` there. -/
theorem just_refines_iff : (just S D).Refines (Q.on S) ↔ (Q.on S).Kept D :=
  ⟨fun h s => h s _ fun _ => rfl, fun h s b e hs => by rw [e hs]; exact h s hs⟩

/-- The range of a single decoder is its error rate. -/
theorem just_range (T : Trial E S) (D : Nat → Nat) : Range E (just S D) (failure E D) (failure E D) :=
  (Range.on_iff (Q := fun s b => b = D s) T fun s => ⟨D s, rfl⟩).2 (.function E D)

/-- Each syndrome has a likeliest answer. -/
theorem likeliest_total (T : FiniteTrial E S ss m) : (likeliest E).Total := fun s =>
  let ⟨b, _, all⟩ := greatest ⟨0, trivial⟩ (A := fun _ => True) fun _ => T.joint_far s
  ⟨b, fun c => all c trivial⟩

/-- **No decoder is better than one that always gives a likeliest answer.** -/
theorem likeliest_best (T : FiniteTrial E S ss m) (hD : (likeliest E).Kept D) (D' : Nat → Nat) :
    failure E D ≤ failure E D' := by
  have := rsum_le (l := ss) fun s _ => hD s (D' s)
  rw [T.failure_eq, T.failure_eq]
  grind

/-- So the range of `likeliest` is a single number, the lower end of `anything`. -/
theorem likeliest_range (T : FiniteTrial E S ss m) (r : Range E anything lo hi) : Range E (likeliest E) lo lo := by
  obtain ⟨D₀, h₀⟩ := total_iff.1 (likeliest_total T)
  have rate {D : Nat → Nat} (hD : (likeliest E).Kept D) : failure E D = lo :=
    Rat.le_antisymm (r.le_iff.2 fun {D'} _ => likeliest_best T hD D') (r.within fun _ => trivial).1
  exact ⟨fun hD => rate hD ▸ ⟨Rat.le_refl, Rat.le_refl⟩, ⟨D₀, h₀, rate h₀⟩, ⟨D₀, h₀, rate h₀⟩⟩

/-- A likeliest answer is allowed for every factor of at least one. -/
theorem likeliest_refines_likely (T : FiniteTrial E S ss m) {x : Rat} (hx : 1 ≤ x) : (likeliest E).Refines (likely E x) :=
  fun s b h c => by
    have := Rat.mul_le_mul_of_nonneg_right hx (T.joint_nonneg s b)
    have := h c
    grind

/-- The error rate is the sum of the probabilities that the syndrome is `s` and the answer is wrong. -/
private theorem failure_sum (T : FiniteTrial E S ss m) (D : Nat → Nat) :
    failure E D = rsum ss fun s => E fun t l => ind (t = s ∧ D s ≠ l) := by
  rw [← T.sum]
  exact T.congr fun s l hs => by
    rw [rsum_only T.distinct (T.listed s l hs) fun t ht => ind_false fun e => ht e.1.symm]
    by_cases right : D s = l
    · rw [if_pos right, ind_false fun e => e.2 right]
    · rw [if_neg right, ind_true ⟨rfl, right⟩]

/-- **Almost the likeliest answers are almost the best ones.**  If no answer is more than `x` times as likely as that of `D`,
then `D` fails at most `x` times as often as any other decoder. -/
theorem likely_best (T : FiniteTrial E S ss m) {x : Rat} (hx : 1 ≤ x) (hD : (likely E x).Kept D) (D' : Nat → Nat) :
    failure E D ≤ x * failure E D' := by
  rw [failure_sum T, failure_sum T, ← rsum_mul]
  refine rsum_le fun s _ => ?_
  by_cases same : D s = D' s
  · have pos : 0 ≤ E fun t l => ind (t = s ∧ D' s ≠ l) := T.zero ▸ T.mono fun _ _ _ => ind_nonneg _
    have := Rat.mul_le_mul_of_nonneg_right hx pos
    rw [same]; grind
  · -- if exactly one of them is right, compare the two answers; otherwise both are wrong
    have split {a b : Nat} (ne : a ≠ b) : (E fun t l => ind (t = s ∧ a ≠ l)) =
        joint E s b + E fun t l => ind (t = s ∧ a ≠ l ∧ b ≠ l) := by
      rw [joint, ← T.add]
      refine congrArg E (funext fun t => funext fun l => ?_)
      simp only [ind]
      grind
    have pos : 0 ≤ E fun t l => ind (t = s ∧ D s ≠ l ∧ D' s ≠ l) := T.zero ▸ T.mono fun _ _ _ => ind_nonneg _
    have := Rat.mul_le_mul_of_nonneg_right hx pos
    have := hD s (D' s)
    rw [split same, split (Ne.symm same), show (fun t l => ind (t = s ∧ D' s ≠ l ∧ D s ≠ l)) =
      fun t l => ind (t = s ∧ D s ≠ l ∧ D' s ≠ l) from funext fun t => funext fun l => by rw [and_comm (a := D' s ≠ l)]]
    grind

/-- So the interval of `likely E x` begins at the rate of the best decoder and ends at `x` times this rate or before. -/
theorem likely_range (T : FiniteTrial E S ss m) {x lo' hi' : Rat} (hx : 1 ≤ x) (r : Range E anything lo hi)
    (r' : Range E (likely E x) lo' hi') : lo' = lo ∧ hi' ≤ x * lo := by
  obtain ⟨D₀, -, rfl⟩ := r.low
  exact ⟨Rat.le_antisymm (Range.mono (likeliest_refines_likely T hx) r' (likeliest_range T r)).1
    (Range.mono refines_anything r r').1, r'.ge_iff.2 fun hD => likely_best T hx hD D₀⟩

end Spec
end LerProof
