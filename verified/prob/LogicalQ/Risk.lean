import LogicalQ.Weights
import DecoderProof.Promises
/-!
# A logic for probabilities at the end of an experiment

An experiment is a program with noise: `noise ; c ← D(s)`.  Every source of errors has at most one of its errors, `T` are those that happen, `s = ∂T` is their
syndrome, and the decoder `D`, a program in DecoderIR, answers `c`.  The judgement `Derives W D C words B ⋈ q` says how likely the event `B` about `T` and
`c` is.  For example, `c ≠ L(T)`: the answer is not what the errors flip.  `Experiment.lean` says which events about a quantum state these are.

| rule | says |
| --- | --- |
| H-sum | the probability of a set of errors is the sum over its members |
| H-promise | `{s = ∂T} D {not B}` for all `T` in `A`, triples about the program of the decoder: then `B` is at most as likely as `T` not in `A` |
| H-differ | `{s = ∂T} D {B}` for all `T` in `A`: then `B` is at least as likely as `T` in `A` |
| H-groups | errors with the same syndrome have the same answer: if `B` holds for `k` errors of a group with every answer, or with each answer that the decoder promises, then the group has `k` times its weight |
| H-union | the probability of `A ∨ B` is at most the sum |
| H-minus | `A` without the part of `A` where `B` does not hold |
| H-weaken | larger events, larger numbers |
| H-both | an upper and a lower end that are equal |

What is derived is true (`Derives.sound`), and by Born's rule it is true for the final state of the circuit (`FinalState.lean`).  For each decoder that always
answers, everything true about the probability of an event can be derived (`Derives.complete`).
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open DecoderProof.IR (Triple State Stmt Ends)

/-! ## Programs with noise -/

/-- A program that has at most one of some steps, each with its probability. -/
inductive Cmd (σ : Type) : Type
  | skip : Cmd σ
  | act (f : σ → σ) : Cmd σ
  | any (l : List (ℝ × (σ → σ))) : Cmd σ
  | seq (a b : Cmd σ) : Cmd σ

/-- The expected value of `ψ` after the program. -/
noncomputable def Cmd.E {σ : Type} : Cmd σ → (σ → ℝ) → σ → ℝ
  | .skip, ψ => ψ
  | .act f, ψ => fun s => ψ (f s)
  | .any l, ψ => fun s => (1 - (l.map (·.1)).sum) * ψ s + (l.map fun x => x.1 * ψ (x.2 s)).sum
  | .seq a b, ψ => a.E (b.E ψ)

/-- Errors that have happened: `(i, j)` is the error number `j` of source number `i`.  And the outputs that they flip together. -/
@[ext] structure Happened where
  list : List (ℕ × ℕ) := []
  flips : ℕ := 0

namespace Happened
/-- The detectors that are flipped. -/
def syndrome (D : ℕ) (T : Happened) : ℕ := T.flips % 2 ^ D
/-- The observables that are flipped. -/
def logical (D : ℕ) (T : Happened) : ℕ := T.flips / 2 ^ D
/-- `|T|` -/
def count (T : Happened) : ℕ := T.list.length
/-- Both together. -/
def and (S T : Happened) : Happened := ⟨S.list ++ T.list, S.flips ^^^ T.flips⟩
/-- One more error, before the others. -/
def add (i j v : ℕ) (T : Happened) : Happened := ⟨(i, j) :: T.list, v ^^^ T.flips⟩
end Happened

/-- What a run of the experiment has: the errors, and the answer of the decoder. -/
structure Run where
  errors : Happened := {}
  out : Option ℕ := none

/-- Sources of errors.  For each error of a source: the outputs that it flips, and its probability. -/
abbrev Sources := List (List (ℕ × ℝ))

/-- At most one error of every source happens. -/
def noise : ℕ → Sources → Cmd Run
  | _, [] => .skip
  | i, l :: W => .seq (.any (l.zipIdx.map fun x => (x.1.2, fun r => { r with errors := r.errors.and ⟨[(i, x.2)], x.1.1⟩ }))) (noise (i + 1) W)

/-- **The experiment**: the noise, and then the decoder gets the syndrome. -/
def experiment (W : Sources) (D : ℕ) (decoder : ℕ → Option ℕ) : Cmd Run :=
  .seq (noise 0 W) (.act fun r => { r with out := decoder (r.errors.syndrome D) })

open Classical in
/-- **The risk**: the probability that the experiment ends with `B`, if it starts without errors. -/
noncomputable def risk (W : Sources) (D : ℕ) (decoder : ℕ → Option ℕ) (B : Run → Prop) : ℝ :=
  (experiment W D decoder).E (fun r => if B r then 1 else 0) {}

/-! ## All sets of errors -/

/-- All that can happen, each with its probability. -/
noncomputable def everyError : ℕ → Sources → List (Happened × ℝ)
  | _, [] => [({}, 1)]
  | i, l :: W => (everyError (i + 1) W).map (fun c => (c.1, (1 - (l.map (·.2)).sum) * c.2)) ++
      l.zipIdx.flatMap fun x => (everyError (i + 1) W).map fun c => (c.1.add i x.2 x.1.1, x.1.2 * c.2)

open Classical in
/-- `ℙ[A]` for a set `A` of errors. -/
noncomputable def ℙ (W : Sources) (A : Happened → Prop) : ℝ := ((everyError 0 W).map fun c => if A c.1 then c.2 else 0).sum

/-- The errors that can happen. -/
def Possible (W : Sources) (T : Happened) : Prop := ∃ q, (T, q) ∈ everyError 0 W

theorem noise_E (W : Sources) : ∀ (i : ℕ) (ψ : Run → ℝ) (r : Run),
    (noise i W).E ψ r = ((everyError i W).map fun c => c.2 * ψ { r with errors := r.errors.and c.1 }).sum := by
  induction W with
  | nil => intro i ψ r; simp [noise, everyError, Cmd.E, Happened.and]
  | cons l W ih =>
    intro i ψ r
    simp only [noise, Cmd.E, ih, everyError, List.map_append, List.sum_append, List.map_map, Function.comp_def]
    have total : (l.zipIdx.map fun x => x.1.2).sum = (l.map (·.2)).sum := by
      conv_rhs => rw [← List.zipIdx_map_fst 0 l, List.map_map]
      simp only [Function.comp_def]
    rw [total]
    congr 1
    · rw [← List.sum_map_mul_left]; congr 1; exact List.map_congr_left fun c _ => by ring
    · rw [List.map_flatMap, List.flatMap_def, List.sum_flatten, List.map_map]
      congr 1
      refine List.map_congr_left fun x _ => ?_
      simp only [Function.comp_def, List.map_map]
      rw [← List.sum_map_mul_left]; congr 1
      refine List.map_congr_left fun c _ => ?_
      have : (r.errors.and ⟨[(i, x.2)], x.1.1⟩).and c.1 = r.errors.and (c.1.add i x.2 x.1.1) := by
        simp [Happened.and, Happened.add, Nat.xor_assoc]
      rw [this]; ring

open Classical in
/-- The risk is a sum over all that can happen. -/
theorem risk_sum (W : Sources) (D : ℕ) (decoder : ℕ → Option ℕ) (B : Run → Prop) :
    risk W D decoder B = ℙ W fun T => B ⟨T, decoder (T.syndrome D)⟩ := by
  rw [risk, experiment, Cmd.E, noise_E, ℙ]
  congr 1
  refine List.map_congr_left fun c _ => ?_
  have : (Happened.and {} c.1) = c.1 := by simp [Happened.and]
  simp only [Cmd.E, this, mul_ite, mul_one, mul_zero]

/-- All probabilities are numbers from 0 to 1, and those of one source are together at most 1. -/
def Fair (W : Sources) : Prop := ∀ l ∈ W, (∀ x ∈ l, 0 ≤ x.2) ∧ (l.map (·.2)).sum ≤ 1

theorem everyError_pos {W : Sources} (fair : Fair W) : ∀ i, ∀ c ∈ everyError i W, 0 ≤ c.2 := by
  induction W with
  | nil => intro i c hc; simp only [everyError, List.mem_singleton] at hc; subst hc; exact zero_le_one
  | cons l W ih =>
    intro i c hc
    have ih := ih (fun l hl => fair l (List.mem_cons_of_mem _ hl)) (i + 1)
    obtain ⟨h1, h2⟩ := fair l List.mem_cons_self
    simp only [everyError, List.mem_append, List.mem_map, List.mem_flatMap] at hc
    rcases hc with ⟨d, hd, rfl⟩ | ⟨x, hx, d, hd, rfl⟩
    · exact mul_nonneg (sub_nonneg.2 h2) (ih d hd)
    · exact mul_nonneg (h1 x.1 (List.fst_mem_of_mem_zipIdx hx)) (ih d hd)

section
variable {W : Sources}

theorem prob_congr {A B : Happened → Prop} (h : ∀ T, Possible W T → (A T ↔ B T)) : ℙ W A = ℙ W B := by
  unfold ℙ; congr 1
  exact List.map_congr_left fun c hc => by rw [propext (h c.1 ⟨c.2, hc⟩)]

theorem prob_mono (fair : Fair W) {A B : Happened → Prop} (h : ∀ T, Possible W T → A T → B T) : ℙ W A ≤ ℙ W B := by
  refine List.sum_le_sum fun c hc => ?_
  have pos := everyError_pos fair 0 c hc
  have := h c.1 ⟨c.2, hc⟩
  by_cases a : A c.1
  · simp [a, this a]
  · rw [if_neg a]; split_ifs <;> simp [pos]

theorem prob_or (fair : Fair W) (A B : Happened → Prop) : ℙ W (fun T => A T ∨ B T) ≤ ℙ W A + ℙ W B := by
  unfold ℙ; rw [← List.sum_map_add]
  refine List.sum_le_sum fun c hc => ?_
  have pos := everyError_pos fair 0 c hc
  by_cases a : A c.1 <;> by_cases b : B c.1 <;> simp [a, b, pos]

/-- An event is split into the part where `B` holds and the one where it does not. -/
theorem prob_split (A B : Happened → Prop) : ℙ W (fun T => A T ∧ B T) + ℙ W (fun T => A T ∧ ¬ B T) = ℙ W A := by
  unfold ℙ; rw [← List.sum_map_add]
  congr 1
  refine List.map_congr_left fun c _ => ?_
  by_cases a : A c.1 <;> by_cases b : B c.1 <;> simp [a, b]

open Classical in
/-- The errors that can happen, each of them once. -/
noncomputable def possible (W : Sources) : Finset Happened := ((everyError 0 W).map (·.1)).toFinset

theorem mem_possible {T : Happened} : T ∈ possible W ↔ Possible W T := by simp [possible, Possible]

open Classical in
/-- The sum over the errors that are different. -/
theorem prob_finset (A : Happened → Prop) : ℙ W A = ∑ T ∈ possible W, if A T then ℙ W (· = T) else 0 := by
  have mem : ∀ c ∈ everyError 0 W, c.1 ∈ possible W := fun c hc => mem_possible.2 ⟨c.2, hc⟩
  simp only [ℙ]
  generalize possible W = F at mem ⊢
  generalize everyError 0 W = L at mem ⊢
  induction L with
  | nil => simp
  | cons c l ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at mem
    have split (T : Happened) : (if A T then (((c :: l).map fun c => if c.1 = T then c.2 else 0).sum) else 0) =
        (if c.1 = T then if A T then c.2 else 0 else 0) + if A T then ((l.map fun c => if c.1 = T then c.2 else 0).sum) else 0 := by
      rw [List.map_cons, List.sum_cons]; split_ifs <;> simp
    rw [Finset.sum_congr rfl fun T _ => split T, Finset.sum_add_distrib, ← ih mem.2, List.map_cons, List.sum_cons, Finset.sum_ite_eq, if_pos mem.1]
end

/-! ## The judgement -/

/-- `≤`, `≥` and `=` -/
inductive Sign | le | ge | eq

/-- What the signs mean. -/
def Sign.Holds : Sign → ℝ → ℝ → Prop
  | .le, r, q => r ≤ q
  | .ge, r, q => q ≤ r
  | .eq, r, q => r = q

/-- `{s = ∂T} C {post c}`: a triple of the logic of DecoderIR. -/
def Answer {X : Type} (D : ℕ) (C : DecoderProof.IR.Decoder X) (words : X) (T : Happened) (post : ℕ → Prop) : Prop :=
  Triple (· = C.start (T.syndrome D) words) C.program.sure fun e => post (e.var 15)

open Classical in
/-- For so many of these errors the event happens, if the answer is `c`. -/
noncomputable def howMany (B : Run → Prop) (Y : List Happened) (c : Option ℕ) : ℕ := Y.countP fun T => B ⟨T, c⟩

open Classical in
/-- **Derivations** of how likely an assertion about the end of the experiment is. -/
inductive Derives (W : Sources) (D : ℕ) {X : Type} (C : DecoderProof.IR.Decoder X) (words : X) : (Run → Prop) → Sign → ℝ → Prop
  /-- H-sum -/
  | sum (A : Happened → Prop) : Derives W D C words (fun r => A r.errors) .eq (ℙ W A)
  /-- H-promise -/
  | promise {A : Happened → Prop} {B : Run → Prop} {q : ℝ} : (∀ T, Possible W T → A T → Answer D C words T fun c => ¬ B ⟨T, some c⟩) →
      Derives W D C words (fun r => ¬ A r.errors) .le q → Derives W D C words B .le q
  /-- H-differ -/
  | differ {A : Happened → Prop} {B : Run → Prop} {q : ℝ} : (∀ T, Possible W T → A T → Answer D C words T fun c => B ⟨T, some c⟩) →
      Derives W D C words (fun r => A r.errors) .ge q → Derives W D C words B .ge q
  /-- H-groups: each group `(w, k, Y)` has the weight `w`, and its errors `Y` have one syndrome, so the decoder has one answer for them.  With every answer, or with
  each one that the decoder can give, `B` holds for at least `k` of them.  No error gives away more than its own probability. -/
  | group {B : Run → Prop} (l : List (ℝ × ℕ × List Happened)) : (∀ y ∈ l, 0 ≤ y.1) →
      (∀ y ∈ l, (∀ T ∈ y.2.2, ∀ S ∈ y.2.2, S.syndrome D = T.syndrome D) ∧
        ((∀ c, y.2.1 ≤ howMany B y.2.2 c) ∨ ∃ T ∈ y.2.2, Answer D C words T fun c => y.2.1 ≤ howMany B y.2.2 (some c))) →
      (∀ E, (l.map fun y => y.1 * (y.2.2.count E : ℝ)).sum ≤ ℙ W (· = E)) →
      Derives W D C words B .ge (l.map fun y => y.1 * (y.2.1 : ℝ)).sum
  /-- H-union -/
  | union {A B : Run → Prop} {a b : ℝ} : Derives W D C words A .le a → Derives W D C words B .le b →
      Derives W D C words (fun r => A r ∨ B r) .le (a + b)
  /-- H-minus -/
  | minus {A B : Run → Prop} {a q : ℝ} : Derives W D C words A .le a → Derives W D C words (fun r => A r ∧ ¬ B r) .ge q →
      Derives W D C words (fun r => A r ∧ B r) .le (a - q)
  /-- H-weaken, for an upper end -/
  | upper {A B : Run → Prop} {s : Sign} {a b : ℝ} : s ≠ .ge → (∀ r, B r → A r) → Derives W D C words A s a → a ≤ b → Derives W D C words B .le b
  /-- H-weaken, for a lower end -/
  | lower {A B : Run → Prop} {s : Sign} {a b : ℝ} : s ≠ .le → (∀ r, A r → B r) → Derives W D C words A s a → b ≤ a → Derives W D C words B .ge b
  /-- H-both -/
  | both {A : Run → Prop} {q : ℝ} : Derives W D C words A .le q → Derives W D C words A .ge q → Derives W D C words A .eq q

section
variable {W : Sources} {D : ℕ} {X : Type} {C : DecoderProof.IR.Decoder X} {words : X} {decoder : ℕ → Option ℕ}

/-- `decoder` is what the program answers. -/
def Computes (C : DecoderProof.IR.Decoder X) (words : X) (decoder : ℕ → Option ℕ) : Prop := ∀ s o, C.Answers s words o ↔ decoder s = some o

theorem Answer.is (is : Computes C words decoder) {T : Happened} {post : ℕ → Prop} (h : Answer D C words T post) :
    ∃ o, decoder (T.syndrome D) = some o ∧ post o := by
  obtain ⟨t, e, g⟩ := DecoderProof.IR.ends_iff.2 h _ rfl
  exact ⟨_, (is _ _).1 ⟨t, e, rfl⟩, g⟩

theorem Answer.of (is : Computes C words decoder) {T : Happened} {post : ℕ → Prop} {o : ℕ} (h : decoder (T.syndrome D) = some o) (g : post o) :
    Answer D C words T post :=
  DecoderProof.IR.ends_iff.1 fun _ e => by
    obtain ⟨t, h, a⟩ := (is _ _).2 h
    exact ⟨t, e ▸ h, a ▸ g⟩

theorem Answer.weaken {T : Happened} {post post' : ℕ → Prop} (h : Answer D C words T post) (le : ∀ c, post c → post' c) : Answer D C words T post' :=
  DecoderProof.IR.ends_iff.1 fun s e => (DecoderProof.IR.ends_iff.2 h s e).imp fun _ x => ⟨x.1, le _ x.2⟩

theorem sum_swap {α β : Type*} (l : List α) (F : Finset β) (f : α → β → ℝ) : (l.map fun y => ∑ E ∈ F, f y E).sum = ∑ E ∈ F, (l.map fun y => f y E).sum := by
  induction l with
  | nil => simp
  | cons y l ih => simp only [List.map_cons, List.sum_cons, ih, Finset.sum_add_distrib]

open Classical in
theorem countP_sum {F : Finset Happened} (event : Happened → Prop) : ∀ {Y : List Happened}, (∀ T ∈ Y, T ∈ F) →
    (Y.countP (fun T => decide (event T)) : ℝ) = ∑ E ∈ F, if event E then (Y.count E : ℝ) else 0 := by
  intro Y
  induction Y with
  | nil => intro _; simp
  | cons T Y ih =>
    intro all
    have one : ∑ E ∈ F, (if event E then (if T = E then (1 : ℝ) else 0) else 0) = if event T then 1 else 0 := by
      rw [Finset.sum_eq_single T (fun E _ ne => by rw [if_neg (Ne.symm ne), ite_self]) fun no => absurd (all T (by simp)) no, if_pos rfl]
    have next : ∀ E, (if event E then ((T :: Y).count E : ℝ) else 0) = (if event E then (Y.count E : ℝ) else 0) + if event E then (if T = E then (1 : ℝ) else 0) else 0 := by
      intro E
      rw [List.count_cons]
      by_cases e : T = E <;> split_ifs <;> simp_all
    rw [List.countP_cons, Finset.sum_congr rfl fun E _ => next E, Finset.sum_add_distrib, ← ih fun S hS => all S (by simp [hS]), one]
    by_cases e : event T <;> simp [e]

/-- What cannot happen has the probability 0. -/
theorem prob_not_possible {T : Happened} (h : ¬ Possible W T) : ℙ W (· = T) = 0 := by
  classical
  unfold ℙ
  refine List.sum_eq_zero fun x hx => ?_
  obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hx
  exact if_neg fun e : c.1 = T => h ⟨c.2, e ▸ hc⟩

/-- **What is derived is true.** -/
theorem Derives.sound (is : Computes C words decoder) (fair : Fair W) {B : Run → Prop} {s : Sign} {q : ℝ} (h : Derives W D C words B s q) :
    s.Holds (risk W D decoder B) q := by
  classical
  induction h with
  | sum A => rw [risk_sum]; rfl
  | @promise A B q triple _ ih =>
    rw [risk_sum] at ih ⊢
    refine le_trans (prob_mono fair fun T hT f g => ?_) ih
    obtain ⟨o, h, no⟩ := (triple T hT g).is is
    rw [h] at f; exact no f
  | @differ A B q triple _ ih =>
    rw [risk_sum] at ih ⊢
    refine le_trans ih (prob_mono fair fun T hT b => ?_)
    obtain ⟨o, h, yes⟩ := (triple T hT b).is is
    rw [h]; exact yes
  | @group B l pos groups own =>
    rw [risk_sum]
    show _ ≤ ℙ W fun T => B ⟨T, decoder (T.syndrome D)⟩
    set event : Happened → Prop := fun T => B ⟨T, decoder (T.syndrome D)⟩ with hf
    -- the errors of a group have one answer
    have each : ∀ y ∈ l, y.1 * (y.2.1 : ℝ) ≤ y.1 * (y.2.2.countP (fun T => decide (event T)) : ℝ) := by
      intro y hy
      refine mul_le_mul_of_nonneg_left (Nat.cast_le.2 ?_) (pos y hy)
      obtain ⟨same, many⟩ := groups y hy
      have here : ∀ T ∈ y.2.2, howMany B y.2.2 (decoder (T.syndrome D)) = y.2.2.countP fun T => decide (event T) := fun T hT =>
        List.countP_congr fun S hS => by simp only [hf, same T hT S hS]
      rcases many with all | ⟨T, hT, answer⟩
      · match h : y.2.2 with
        | [] => have := all none; rwa [h] at this
        | T :: Y => rw [← h, ← here T (by simp [h])]; exact all _
      · obtain ⟨o, h, enough⟩ := answer.is is
        rw [← here T hT, h]; exact enough
    -- and no error gives away too much
    set F := possible W ∪ (l.flatMap (·.2.2)).toFinset with hF
    calc (l.map fun y => y.1 * (y.2.1 : ℝ)).sum
        ≤ (l.map fun y => y.1 * (y.2.2.countP (fun T => decide (event T)) : ℝ)).sum := List.sum_le_sum each
      _ = (l.map fun y => ∑ E ∈ F, if event E then y.1 * (y.2.2.count E : ℝ) else 0).sum := by
          congr 1
          refine List.map_congr_left fun y hy => ?_
          rw [countP_sum (F := F) (Y := y.2.2) event fun T hT => Finset.mem_union_right _ (List.mem_toFinset.2 (List.mem_flatMap.2 ⟨y, hy, hT⟩)), Finset.mul_sum]
          exact Finset.sum_congr rfl fun E _ => by split_ifs <;> simp
      _ = ∑ E ∈ F, if event E then (l.map fun y => y.1 * (y.2.2.count E : ℝ)).sum else 0 := by
          rw [sum_swap]; exact Finset.sum_congr rfl fun E _ => by split_ifs <;> simp
      _ ≤ ∑ E ∈ F, if event E then ℙ W (· = E) else 0 := Finset.sum_le_sum fun E _ => by
          split_ifs
          · exact own E
          · exact le_rfl
      _ = ℙ W event := by
          rw [prob_finset event]
          refine (Finset.sum_subset Finset.subset_union_left fun E _ no => ?_).symm
          rw [prob_not_possible fun h => no (mem_possible.2 h), ite_self]
  | union _ _ iha ihb =>
    simp only [Sign.Holds, risk_sum] at iha ihb ⊢
    exact (prob_or fair _ _).trans (add_le_add iha ihb)
  | @minus A B a q _ _ iha ihb =>
    simp only [Sign.Holds, risk_sum] at iha ihb ⊢
    linarith [prob_split (W := W) (fun T => A ⟨T, decoder (T.syndrome D)⟩) fun T => B ⟨T, decoder (T.syndrome D)⟩]
  | @upper A B s a b hs imp _ le ih =>
    rw [risk_sum] at ih ⊢
    refine (prob_mono fair fun T _ => imp _).trans (le_trans ?_ le)
    cases s
    · exact ih
    · exact absurd rfl hs
    · exact ih.le
  | @lower A B s a b hs imp _ le ih =>
    rw [risk_sum] at ih ⊢
    refine le_trans (le.trans ?_) (prob_mono fair fun T _ => imp _)
    cases s
    · exact absurd rfl hs
    · exact ih
    · exact ih.ge
  | both _ _ iha ihb => exact le_antisymm iha ihb

open Classical in
/-- **H-twins**: pairs of errors with the same syndrome, and `B` holds for one of the two, whatever the answer is.  Each pair has a share of the probability, and no
error gives away more than its own. -/
theorem Derives.twins {B : Run → Prop} (share : Happened → Happened → ℝ) (pos : ∀ T S, 0 ≤ share T S)
    (twin : ∀ T S, share T S ≠ 0 → S.syndrome D = T.syndrome D ∧ ∀ c, B ⟨T, c⟩ ∨ B ⟨S, c⟩)
    (own : ∀ E, Possible W E → ∑ S ∈ possible W, share E S + ∑ T ∈ possible W, share T E ≤ ℙ W (· = E)) :
    Derives W D C words B .ge (∑ T ∈ possible W, ∑ S ∈ possible W, share T S) := by
  set P := (possible W ×ˢ possible W).filter fun x => share x.1 x.2 ≠ 0
  have all (f : Happened × Happened → ℝ) (zero : ∀ x, share x.1 x.2 = 0 → f x = 0) : (P.toList.map f).sum = ∑ T ∈ possible W, ∑ S ∈ possible W, f (T, S) := by
    rw [Finset.sum_map_toList, Finset.sum_filter, Finset.sum_product]
    exact Finset.sum_congr rfl fun T _ => Finset.sum_congr rfl fun S _ => by
      by_cases h : share T S = 0
      · simp [h, zero (T, S) h]
      · simp [h]
  have rule := Derives.group (W := W) (D := D) (C := C) (words := words) (B := B) (P.toList.map fun x => (share x.1 x.2, 1, [x.1, x.2]))
    (fun y hy => by obtain ⟨x, -, rfl⟩ := List.mem_map.1 hy; exact pos _ _)
    (fun y hy => by
      obtain ⟨x, hx, rfl⟩ := List.mem_map.1 hy
      obtain ⟨h1, h2⟩ := twin x.1 x.2 (Finset.mem_filter.1 (Finset.mem_toList.1 hx)).2
      refine ⟨by simp [h1], .inl fun c => ?_⟩
      show 0 < _
      rw [howMany, List.countP_pos_iff]
      rcases h2 c with h | h
      · exact ⟨x.1, by simp, by simpa using h⟩
      · exact ⟨x.2, by simp, by simpa using h⟩)
    fun E => by
      rw [List.map_map]
      have e : ∀ T S : Happened, share T S * (([T, S] : List Happened).count E : ℝ) = (if T = E then share T S else 0) + if S = E then share T S else 0 := fun T S => by
        rw [List.count_cons, List.count_singleton]
        by_cases h1 : T = E <;> by_cases h2 : S = E <;> simp [h1, h2]; ring
      refine le_trans (le_of_eq (all _ fun x h => by simp [h])) ?_
      simp only [Function.comp_apply, e, Finset.sum_add_distrib]
      by_cases hE : Possible W E
      · refine le_trans (le_of_eq ?_) (own E hE)
        have mem := mem_possible.2 hE
        congr 1
        · rw [Finset.sum_eq_single E (fun T _ ne => Finset.sum_eq_zero fun S _ => if_neg ne) fun no => absurd mem no]
          exact Finset.sum_congr rfl fun S _ => if_pos rfl
        · exact Finset.sum_congr rfl fun T _ => by rw [Finset.sum_ite_eq' (possible W) E fun S => share T S, if_pos mem]
      · have no : ∀ T ∈ possible W, T ≠ E := fun T hT e => hE (e ▸ mem_possible.1 hT)
        rw [prob_not_possible hE, Finset.sum_eq_zero fun T hT => Finset.sum_eq_zero fun S _ => if_neg (no T hT),
          Finset.sum_eq_zero fun T _ => Finset.sum_eq_zero fun S hS => if_neg (no S hS), add_zero]
  refine .lower (by simp) (fun _ => id) rule (le_of_eq ?_)
  rw [List.map_map, ← all (fun x => share x.1 x.2) fun x h => h]
  congr 1
  exact List.map_congr_left fun x _ => by simp

/-- Whatever the answer is, the event happens for all errors of a group but one, if each two are twins. -/
theorem howMany_twins {B : Run → Prop} {c : Option ℕ} : ∀ {Y : List Happened}, (Y.Pairwise fun T S => B ⟨T, c⟩ ∨ B ⟨S, c⟩) → Y.length - 1 ≤ howMany B Y c := by
  classical
  intro Y
  induction Y with
  | nil => simp
  | cons T Y ih =>
    intro h
    obtain ⟨h1, h2⟩ := List.pairwise_cons.1 h
    have ih := ih h2
    unfold howMany at ih ⊢
    rw [List.countP_cons, List.length_cons]
    by_cases b : B ⟨T, c⟩
    · simp only [b, decide_true, if_true]; omega
    · have : Y.countP (fun T => decide (B ⟨T, c⟩)) = Y.length := List.countP_eq_length.2 fun S hS => by simpa using (h1 S hS).resolve_left b
      omega

/-- **What is true can be derived**, for every decoder that always answers: the probability of each event, and each bound for it. -/
theorem Derives.complete (is : Computes C words decoder) (answers : ∀ s, ∃ o, decoder s = some o) {B : Run → Prop} {s : Sign} {q : ℝ}
    (h : s.Holds (risk W D decoder B) q) : Derives W D C words B s q := by
  rw [risk_sum] at h
  set event : Happened → Prop := fun T => B ⟨T, decoder (T.syndrome D)⟩
  have most : Derives W D C words B .le (ℙ W event) :=
    .promise (A := fun T => ¬ event T) (fun T _ no => by
      obtain ⟨o, ho⟩ := answers (T.syndrome D)
      exact .of is ho fun b => no (by show B _; rw [ho]; exact b))
      (.upper (by simp) (fun _ => not_not.1) (.sum event) le_rfl)
  have least : Derives W D C words B .ge (ℙ W event) :=
    .differ (A := event) (fun T _ yes => by
      obtain ⟨o, ho⟩ := answers (T.syndrome D)
      have yes : B _ := yes
      rw [ho] at yes
      exact .of is ho yes) (.lower (by simp) (fun _ => id) (.sum event) le_rfl)
  cases s
  · exact .upper (by simp) (fun _ => id) most h
  · exact .lower (by simp) (fun _ => id) least h
  · exact (show _ = q from h) ▸ .both most least
end
end LogicalQ.Noise
