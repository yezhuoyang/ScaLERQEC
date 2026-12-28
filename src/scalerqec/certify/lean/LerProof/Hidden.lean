import LerProof.Faults
import LerProof.SoundExtract
import LerProof.Symptoms
/-!
# Faults that change nothing

In an experiment about bit flips, many faults flip no detector and no observable: phase flips of data qubits, for example.
Call them *hidden*.  The logical error rate stays the same if the hidden faults get the probability zero.  This matters for
samples of runs with many faults (`Strata`), because a hidden fault takes the place of a fault that can do something.

This file compares three circuits with the same gates, detectors and observables:

* the full circuit `F`;
* the visible circuit `V`, which has the same faults, but some of them with the probability zero;
* a circuit `H` with the hidden faults: a fault of `F` that has the probability zero in `V` does the same as one fault of
  `H`, or as several of them together.

`Circuit.ler_hidden` says that `F` and `V` have the same logical error rate for every decoder, if

* the three circuits fit together, operation by operation (`Split`);
* no run of `H` flips a detector or an observable (`Circuit.Quiet`).  This follows from the certificate that
  `circuit_symptoms` makes for `H`, if the list of its symptoms is empty (`Circuit.quiet_of_symptoms`).

The reason is that faults do not disturb each other: what a run flips is the XOR of what its faults flip.  There is a run of
`H` where a hidden fault occurs and nothing else, and it flips nothing.  So this fault also changes nothing in a run of `F`,
whatever else happens there, and its probability does not matter.
-/
namespace LerProof
open DecoderProof
open Sweep (finish finish_none)

/-! ## A circuit whose faults flip nothing -/

/-- No run of the circuit flips a detector or an observable. -/
def Circuit.Quiet (H : Circuit) : Prop :=
  ∀ k s, Runs H.ops .none k s → parities s.m H.detectors = 0 ∧ parities s.m H.observables = 0

/-- A circuit without symptoms is quiet.  A decoder that answers `0` to the syndrome `0` never errs then, however weak the
noise is, so it is right after every single run.  The proof takes such a decoder whose answers to all other syndromes are
impossible.  So no run has another syndrome, and none flips an observable. -/
theorem Circuit.quiet_of_symptoms {H : Circuit} {price : Rat → Nat → Rat} (den : 0 < H.den)
    (weaker : ∀ {r : Rat}, 0 ≤ r → r ≤ 1 → ∀ {C : Circuit}, C.Below r H → Symptoms C [] [] (price r)) : H.Quiet := by
  intro k s run
  obtain ⟨D, hD⟩ : ∃ D : Nat → Nat, D = fun s => if s = 0 then 0 else 2 ^ H.observables.length := ⟨_, rfl⟩
  have never {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {C : Circuit} (weak : C.Below r H) : C.ler D ≤ r ^ (k + 1) * 0 := by
    rw [(weaker h₀ h₁ weak).ler_eq, Rat.mul_zero]
    exact (weaker h₀ h₁ weak).cover [] fun y wrong => absurd (by rw [hD]; rfl) wrong
  have right := Circuit.corrects_of_weaker den (by decide) never (Nat.lt_succ_self k) k (Nat.le_refl k) s run
  rw [hD] at right
  dsimp only at right
  by_cases h : parities s.m H.detectors = 0
  · rw [if_pos h] at right; exact ⟨h, right.symm⟩
  · rw [if_neg h] at right
    exact absurd (Tables.parities_lt s.m H.observables) (by rw [← right]; exact Nat.lt_irrefl _)

/-! ## Faults do not disturb each other -/

/-- Two differences together. -/
private def both (s t : PauliFrame) : PauliFrame :=
  ⟨fun i => s.x i ^^ t.x i, fun i => s.z i ^^ t.z i, fun i => s.m i ^^ t.m i⟩

/-- Differences with the same entries are equal. -/
private theorem frame_ext {s t : PauliFrame} (hx : ∀ i, s.x i = t.x i) (hz : ∀ i, s.z i = t.z i)
    (hm : ∀ i, s.m i = t.m i) : s = t := by
  cases s; cases t; cases funext hx; cases funext hz; cases funext hm; rfl

/-- What a fault does is added to the difference before. -/
private theorem hit_eq (s : PauliFrame) (a : Fault) : s.hit a = both s (PauliFrame.none.hit a) := by
  have invert_eq (f : Nat → Bool) (l : List Nat) (i : Nat) : invert f l i = (f i ^^ invert (fun _ => false) l i) := by
    induction l with
    | nil => exact (Bool.xor_false _).symm
    | cons q l ih => simp only [invert, ih]; split <;> cases f i <;> cases invert (fun _ => false) l i <;> rfl
  exact frame_ext (invert_eq s.x a.x) (invert_eq s.z a.z) (invert_eq s.m a.m)

/-- If a fault is added to one part, it is added to both together. -/
private theorem hit_both (s t : PauliFrame) (a : Fault) : (both s t).hit a = both (s.hit a) t := by
  rw [hit_eq, hit_eq s]
  apply frame_ext <;> exact fun _ => Bool.xor_right_comm _ _ _

/-- An operation acts on both parts. -/
private theorem spread_both (op : Op) (s t : PauliFrame) : op.spread (both s t) = both (op.spread s) (op.spread t) := by
  have four (a b c d : Bool) : (a ^^ b ^^ (c ^^ d)) = (a ^^ c ^^ (b ^^ d)) := by
    cases a <;> cases b <;> cases c <;> cases d <;> rfl
  cases op <;> apply frame_ext <;> intro i <;> simp only [Op.spread, both] <;> repeat' split
  all_goals first | rfl | exact four _ _ _ _

/-- Both parts together flip the XOR of what each of them flips. -/
private theorem parities_both (s t : PauliFrame) (sets : List (List Nat)) :
    parities (both s t).m sets = parities s.m sets ^^^ parities t.m sets := by
  induction sets with
  | nil => exact (Nat.xor_self 0).symm
  | cons l sets ih =>
    have four (a b c d : Nat) : a ^^^ b ^^^ (c ^^^ d) = a ^^^ c ^^^ (b ^^^ d) := by ac_rfl
    rw [Tables.parities_cons, ih, Tables.parities_cons, Tables.parities_cons, both, Tables.odd_xor,
      Nat.shiftLeft_xor_distrib, four]
    congr 1
    cases Tables.odd s.m l <;> cases Tables.odd t.m l <;> rfl

/-- If the difference `t` will be `idle` at the end of the operations, it does not change the expected value of `f`. -/
private theorem outcome_both {den : Nat} {f : PauliFrame → Rat} {idle : PauliFrame → Prop}
    (hf : ∀ s t, idle t → f (both s t) = f s) {ops : List Op} {t : PauliFrame} (ht : idle (finish ops t)) (s : PauliFrame) :
    outcome den f ops (both s t) = outcome den f ops s := by
  induction ops generalizing s t with
  | nil => exact hf s t ht
  | cons op ops ih =>
    cases op with
    | noise l =>
      show oneOf den (outcome den f ops) (both s t) l 1 = oneOf den (outcome den f ops) s l 1
      generalize (1 : Rat) = rest
      induction l generalizing rest with
      | nil => exact congrArg (rest * ·) (ih ht s)
      | cons a l il => rw [oneOf, oneOf, il ht, hit_both, ih (t := t) ht]
    | _ => exact (congrArg _ (spread_both _ s t)).trans (ih ht _)

/-! ## Three circuits that fit together -/

/-- The faults `l` of an operation, and the same faults `l'` where some have the probability zero.  Each of these does what
some run of the operations `h` does. -/
inductive Remains (h : List Op) : List Fault → List Fault → Prop
  | done : Remains h [] []
  | keep {a : Fault} {l l' : List Fault} (rest : Remains h l l') : Remains h (a :: l) (a :: l')
  | hide {a a' : Fault} {l l' : List Fault} {k : Nat} (zero : a'.p = 0) (same : Runs h .none k (PauliFrame.none.hit a))
      (rest : Remains h l l') : Remains h (a :: l) (a' :: l')

/-- The operations of a full circuit, of its visible part, and of a circuit with the hidden faults.  Their gates are the
same.  For a noisy operation of the first two, the third one can have several, or none if nothing is hidden. -/
inductive Split : List Op → List Op → List Op → Prop
  | done : Split [] [] []
  | same {op : Op} {F V H : List Op} (rest : Split F V H) : Split (op :: F) (op :: V) (op :: H)
  | noise {l l' : List Fault} {h : List (List Fault)} {F V H : List Op} (faults : Remains (h.map .noise) l l')
      (rest : Split F V H) : Split (.noise l :: F) (.noise l' :: V) (h.map .noise ++ H)

/-- Operations that fit together can be put behind others that fit together. -/
theorem Split.append {F V H F' V' H' : List Op} (first : Split F V H) (rest : Split F' V' H') :
    Split (F ++ F') (V ++ V') (H ++ H') := by
  induction first with
  | done => exact rest
  | same _ ih => exact .same ih
  | noise faults _ ih => rw [List.append_assoc]; exact .noise faults ih

/-- A run of some operations, and then a run of the operations behind them. -/
private theorem runs_append {ops ops' : List Op} {s t u : PauliFrame} {j k : Nat} (first : Runs ops s j t)
    (rest : Runs ops' t k u) : Runs (ops ++ ops') s (j + k) u := by
  induction first with
  | done => exact (Nat.zero_add k).symm ▸ rest
  | step _ ih => exact .step (ih rest)
  | fault listed possible _ ih => exact Nat.succ_add _ _ ▸ .fault listed possible (ih rest)

/-- A run without faults. -/
private theorem runs_finish (ops : List Op) (s : PauliFrame) : Runs ops s 0 (finish ops s) := by
  induction ops generalizing s with
  | nil => exact .done s
  | cons op ops ih => exact .step (ih _)

/-- Noisy operations change nothing if no fault occurs. -/
private theorem finish_noise (h : List (List Fault)) (s : PauliFrame) : finish (h.map .noise) s = s := by
  induction h with
  | nil => rfl
  | cons l h ih => exact ih

/-- The full circuit and the one with the hidden faults have the same gates. -/
private theorem finish_split {F V H : List Op} (split : Split F V H) (s : PauliFrame) : finish F s = finish H s := by
  induction split generalizing s with
  | done => rfl
  | same _ ih => exact ih _
  | @noise _ _ h _ _ _ _ _ ih =>
    rw [finish, finish, List.foldl_append, show List.foldl _ s (h.map Op.noise) = s from finish_noise h s]
    exact ih s

/-- If the probability `rest` that no fault occurs gets smaller by `x`, then the expected value gets smaller by `x * f s`. -/
private theorem oneOf_sub (den : Nat) (f : PauliFrame → Rat) (s : PauliFrame) (l : List Fault) (rest x : Rat) :
    oneOf den f s l (rest - x) = oneOf den f s l rest - x * f s := by
  induction l generalizing rest with
  | nil => simp only [oneOf]; grind
  | cons a l ih => rw [oneOf, oneOf, show rest - x - (a.p : Rat) / den = rest - (a.p : Rat) / den - x by grind, ih]; grind

/-- Hidden faults do not count for a function that does not see `idle` differences. -/
private theorem outcome_split {den : Nat} {f : PauliFrame → Rat} {idle : PauliFrame → Prop}
    (hf : ∀ s t, idle t → f (both s t) = f s) {F V H : List Op} (split : Split F V H)
    (quiet : ∀ k s, Runs H .none k s → idle s) (s : PauliFrame) : outcome den f F s = outcome den f V s := by
  induction split generalizing s with
  | done => rfl
  | @same op F V H _ ih =>
    have ih := ih fun k s run => quiet k s (.step (by rw [show op.spread .none = .none from finish_none [op]]; exact run))
    cases op with
    | noise l => exact congrArg (oneOf den · s l 1) (funext ih)
    | _ => exact ih _
  | @noise l l' h F V H faults rest ih =>
    have ih := ih fun k s run => quiet _ s (runs_append (runs_finish (h.map .noise) .none) (by rw [finish_noise]; exact run))
    show oneOf den (outcome den f F) s l 1 = oneOf den (outcome den f V) s l' 1
    generalize (1 : Rat) = left
    induction faults generalizing left with
    | done => exact congrArg (left * ·) (ih s)
    | keep _ il => rw [oneOf, oneOf, il, ih]
    | @hide a a' l l' k zero same _ il =>
      have nothing := quiet _ _ (runs_append same (runs_finish H _))
      rw [← finish_split rest] at nothing
      rw [oneOf, oneOf, hit_eq, outcome_both hf nothing, oneOf_sub, il, zero,
        show ((0 : Nat) : Rat) / den = 0 from Rat.zero_mul _]
      grind

/-- **Hidden faults do not matter.**  The circuit `V` has the operations of `F`, but some faults have the probability zero.
They do what faults of `H` do, and those never flip anything.  Then both circuits have the same logical error rate, for every
decoder. -/
theorem Circuit.ler_hidden {F V H : Circuit} (split : Split F.ops V.ops H.ops) (quiet : H.Quiet) (den : V.den = F.den)
    (detectors : V.detectors = F.detectors) (observables : V.observables = F.observables)
    (detectors' : H.detectors = F.detectors) (observables' : H.observables = F.observables) (D : Nat → Nat) :
    F.ler D = V.ler D := by
  rw [Circuit.ler, Circuit.ler, den, detectors, observables]
  rw [Circuit.Quiet, detectors', observables'] at quiet
  refine outcome_split (idle := fun s => parities s.m F.detectors = 0 ∧ parities s.m F.observables = 0) (fun s t h => ?_)
    split quiet .none
  simp only [parities_both, h.1, h.2, Nat.xor_zero]

/-! ## A short form for the kernel

The kernel has to see that three long lists of operations fit together.  The operations follow a few patterns: a `CX` gate,
or a `DEPOLARIZE2` where the phase flips are hidden.  Each pattern is checked only once, for all places at the same time. -/

/-- Noise of which nothing is hidden. -/
theorem Split.keep {l : List Fault} {F V H : List Op} (rest : Split F V H) : Split (.noise l :: F) (.noise l :: V) H :=
  have all : ∀ l : List Fault, Remains [] l l := fun l => List.rec .done (fun _ _ ih => .keep ih) l
  .noise (h := []) (all l) rest

/-- A pattern for an operation of the full circuit and for what belongs to it in the other two circuits.  The places `a` and
`b` are numbers of qubits or of results. -/
structure Pattern where
  full : Nat → Nat → Op
  visible : Nat → Nat → Op
  /-- What the third circuit has at this point, followed by its other operations. -/
  hidden : Nat → Nat → List Op → List Op
  split : ∀ a b {F V H : List Op}, Split F V H → Split (full a b :: F) (visible a b :: V) (hidden a b H)

/-- Operations that follow patterns. -/
inductive Steps where
  | done
  | step (P : Pattern) (a b : Nat) (rest : Steps)

namespace Steps

/-- The operations of the full circuit. -/
noncomputable def full (S : Steps) : List Op := Steps.rec [] (fun P a b _ ih => P.full a b :: ih) S
/-- The operations of the visible circuit. -/
noncomputable def visible (S : Steps) : List Op := Steps.rec [] (fun P a b _ ih => P.visible a b :: ih) S
/-- The operations of the circuit with the hidden faults. -/
noncomputable def hidden (S : Steps) : List Op := Steps.rec [] (fun P a b _ ih => P.hidden a b ih) S

/-- Such operations fit together.  The kernel then only has to compare the three lists with those of the circuits. -/
theorem split (S : Steps) : Split S.full S.visible S.hidden :=
  Steps.rec .done (fun P a b _ ih => P.split a b ih) S

end Steps

/-- What is known about the visible circuit also holds for the full one. -/
theorem Circuit.of_same {full visible hi : Rat} {P : Prop} (same : full = visible) (h : hi < visible → P) : hi < full → P :=
  same ▸ h

end LerProof
