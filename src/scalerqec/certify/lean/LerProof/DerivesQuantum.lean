import LerProof.Ends
import LerProof.Values
/-!
# What is derived is true for the results of the circuit

The last rule of a derivation about a circuit:

| rule | says |
| --- | --- |
| H-born | an end for an event about `L(T)` and `c` is one for the same event about the results of the measurements, with its probability by Born's rule |

Its premises, and for each of them the kernel evaluates one pass: `C` is the reduction of `S`, the circuit in the file with all its gates and signs; its
detectors and observables have fixed values without noise; and these values are 0. In the conclusion no errors `T` are left. The event can name the
results: `S.m r q` is the last result of qubit `q`, and `(r k).toNat` is the result number `k`.

`Derives.compared` does without the last premise. Then the observables in the event are compared with those of a run without noise.
-/
namespace LerProof
open Born

/-! ## Names for results -/

/-- The instruction measures the qubit `q`, and only this one. -/
def Line.reads (q : Nat) : Line → Bool
  | .measure _ [a] _ | .measureReset _ a _ => Nat.beq a.qubit q
  | _ => false

/-- The number of the last result of qubit `q`, where `r` results and the number `found` come from the instructions before. -/
def lastFrom (q : Nat) : List Line → Nat → Option Nat → Option Nat
  | [], _, found => found
  | l :: lines, r, found => lastFrom q lines (l.results r) (if l.reads q then some r else found)

/-- The number of the last result of qubit `q`. -/
def Source.last (S : Source) (q : Nat) : Option Nat := lastFrom q S.lines 0 none

/-- `m[q]`: the last result of qubit `q`, 0 or 1. -/
def Source.m (S : Source) (r : Nat → Bool) (q : Nat) : Nat := match S.last q with
  | some k => (r k).toNat
  | none => 0

/-- `lastFrom q lines r found = some k`, where `same` says whether this is so for `found`. The number of results is evaluated at each instruction. -/
noncomputable def lastIs (q k : Nat) (lines : List Line) : Nat → Bool → Bool :=
  List.rec (fun _ same => same)
    (fun l _ ih r same => if! (Nat.ble 0 (l.results r)) then
      (if! (l.reads q) then (if! (Nat.beq r k) then (ih (l.results r) true) else (ih (l.results r) false)) else (ih (l.results r) same)) else false) lines

theorem lastIs_sound {q k : Nat} {lines : List Line} {r : Nat} {same : Bool} {found : Option Nat} (hs : same = true → found = some k)
    (h : lastIs q k lines r same = true) : lastFrom q lines r found = some k := by
  induction lines generalizing r same found with
  | nil => exact hs h
  | cons l lines ih =>
    have h : (if! (Nat.ble 0 (l.results r)) then (if! (l.reads q) then (if! (Nat.beq r k) then (lastIs q k lines (l.results r) true) else
      (lastIs q k lines (l.results r) false)) else (lastIs q k lines (l.results r) same)) else false : Bool) = true := h
    rw [show Nat.ble 0 (l.results r) = true from Nat.ble_eq_true_of_le (Nat.zero_le _)] at h
    rw [lastFrom]
    revert h
    cases l.reads q with
    | false => exact fun h => ih hs h
    | true =>
      cases e : Nat.beq r k with
      | true => exact fun h => ih (fun _ => by rw [if_pos rfl, Nat.eq_of_beq_eq_true e]) h
      | false => exact fun h => ih (same := false) (fun h => by cases h) h

/-- The XOR of numbers, written as `a ^^^ b ^^^ c`. -/
def xors : List Nat → Nat
  | [] => 0
  | a :: l => l.foldl (· ^^^ ·) a

theorem xors_eq (l : List Nat) : xors l = l.foldr (· ^^^ ·) 0 := by
  cases l with
  | nil => rfl
  | cons a l =>
    show l.foldl (· ^^^ ·) a = a ^^^ l.foldr (· ^^^ ·) 0
    induction l generalizing a with
    | nil => simp
    | cons b l ih => rw [List.foldl_cons, ih, List.foldr_cons, Nat.xor_assoc]

theorem xors_perm {l l' : List Nat} (h : l.Perm l') : xors l = xors l' := by
  rw [xors_eq, xors_eq]
  exact h.foldr_eq' (fun a _ b _ c => by rw [← Nat.xor_assoc, ← Nat.xor_assoc, Nat.xor_comm b a]) 0

theorem parity_xors (r : Nat → Bool) (l : List Nat) : parities r [l] = xors (l.map fun k => (r k).toNat) := by
  rw [xors_eq]
  show (if odd r l then 1 else 0) + 2 * 0 = _
  induction l with
  | nil => rfl
  | cons k l ih =>
    rw [List.map_cons, List.foldr_cons, ← ih, show odd r (k :: l) = (r k ^^ odd r l) from rfl]
    cases r k <;> cases odd r l <;> rfl

/-- The numbers `l` are those of the last results of the qubits `qs`, where `k₀` results come before `lines`. -/
noncomputable def lastAre (k₀ : Nat) (lines : List Line) (qs : List Nat) : List Nat → Bool :=
  List.rec (fun l => List.rec true (fun _ _ _ => false) l)
    (fun q _ ih l => List.rec false (fun k ks _ => if! (lastIs q k lines k₀ false) then (ih ks) else false) l) qs

/-- Go to the first instruction with `k₀` results before it. -/
noncomputable def seek (k₀ : Nat) (lines : List Line) : Nat → (List Line → Bool) → Bool :=
  List.rec (fun _ _ => false)
    (fun l lines ih r go => if! (Nat.beq r k₀) then (go (l :: lines)) else
      (if! (Nat.ble 0 (l.results r)) then (ih (l.results r) go) else false)) lines

theorem seek_sound {k₀ : Nat} {lines : List Line} {r : Nat} {go : List Line → Bool} (h : seek k₀ lines r go = true) :
    ∃ rest, go rest = true ∧ ∀ q found, ∃ found', lastFrom q lines r found = lastFrom q rest k₀ found' := by
  induction lines generalizing r with
  | nil => cases h
  | cons l lines ih =>
    have h : (if! (Nat.beq r k₀) then (go (l :: lines)) else
      (if! (Nat.ble 0 (l.results r)) then (seek k₀ lines (l.results r) go) else false) : Bool) = true := h
    rw [show Nat.ble 0 (l.results r) = true from Nat.ble_eq_true_of_le (Nat.zero_le _)] at h
    revert h
    cases e : Nat.beq r k₀ with
    | true => exact fun h => ⟨_, h, fun q found => ⟨found, by rw [Nat.eq_of_beq_eq_true e]⟩⟩
    | false =>
      intro h
      obtain ⟨rest, h, all⟩ := ih h
      exact ⟨rest, h, fun q found => all q _⟩

theorem lastAre_sound {S : Source} {k₀ : Nat} {rest : List Line} (all : ∀ q found, ∃ found', lastFrom q S.lines 0 found = lastFrom q rest k₀ found')
    {qs l : List Nat} (h : lastAre k₀ rest qs l = true) (r : Nat → Bool) : (l.map fun k => (r k).toNat) = qs.map (S.m r) := by
  induction qs generalizing l with
  | nil => cases l with
    | nil => rfl
    | cons k l => cases h
  | cons q qs ih => cases l with
    | nil => cases h
    | cons k l =>
      obtain ⟨h₁, h₂⟩ := both.1 h
      obtain ⟨found, e⟩ := all q none
      have : S.last q = some k := e.trans (lastIs_sound (same := false) (fun h => by cases h) h₁)
      rw [List.map_cons, List.map_cons, ih h₂, Source.m, this]

/-- The observable is the XOR of the last results of the qubits `names`. The file has them in the order `qs`, and `k₀` results before them. -/
theorem Source.last_results {S : Source} (k₀ : Nat) (qs names : List Nat) {l : List Nat} (one : S.observables = [l])
    (h : seek k₀ S.lines 0 (fun rest => lastAre k₀ rest qs l) = true) (perm : qs.Perm names) (r : Nat → Bool) :
    parities r S.observables = xors (names.map (S.m r)) := by
  obtain ⟨rest, h, all⟩ := seek_sound h
  rw [one, parity_xors, lastAre_sound all h, xors_perm (perm.map _)]

/-- The observable is the XOR of the results with these numbers. -/
theorem Source.numbered_results {S : Source} (l : List Nat) (one : S.observables = [l]) (r : Nat → Bool) :
    parities r S.observables = xors (l.map fun k => (r k).toNat) := by rw [one, parity_xors]

/-! ## The judgements about the circuit in the file -/

open Classical in
/-- `{ |0…0⟩ } circuit ; c ← D(d) { ℙ[B r c] ⋈ q }`: the end `q` holds for the probability of `B` by Born's rule, on `n` qubits. `r` are the recorded results,
`d` are the detectors, which are parities of `r`, and `c` is the answer to them. -/
def Source.Rate (S : Source) (n : Nat) (D : Nat → Option Nat) (B : (Nat → Bool) → Option Nat → Prop) (s : Sign) (q : Rat) : Prop :=
  s.Holds (S.probability n fun r => decide (B r (D (parities r S.detectors)))) q

open Classical in
/-- The same for an event about the observables `x`, where `d` and `x` are compared with a run without noise. There is one, and it does not matter which. -/
def Source.RateCompared (S : Source) (n : Nat) (D : Nat → Option Nat) (B : Nat → Option Nat → Prop) (s : Sign) (q : Rat) : Prop :=
  (∃ o, S.Possible n o) ∧ ∀ o, S.Possible n o → s.Holds (S.quantum n o fun d x => decide (B x (D d))) q

namespace Derives
variable {S : Source} {C : Circuit} {X : Experiment} {look : Nat → Nat} {D : Nat → Option Nat} {s : Sign} {q : Rat} {n : Nat}

open Classical in
/-- **H-born**, where the observables are compared with a run without noise. -/
theorem compared {B : Nat → Option Nat → Prop} (same : S.reducesTo C n = true) (known : C.fixedOk n = true) (shows : C.Shows X look)
    (h : Derives D X (fun T c => B (X.flips T) c) s q) : S.RateCompared n (fun d => D (look d)) B s q := by
  obtain ⟨some, all⟩ := S.quantum_eq same known
  refine ⟨some, fun o possible => ?_⟩
  rw [all o possible]
  have law : (C.expect fun d x => if decide (B x (D (look d))) = true then 1 else 0) = X.risk D fun T c => B (X.flips T) c := by
    refine Eq.trans ?_ (shows.law fun d x => ind (B x (D d))).symm
    congr 1; funext d x
    by_cases b : B x (D (look d))
    · rw [ind_true b, if_pos (decide_eq_true b)]
    · rw [ind_false b, if_neg fun h => b (of_decide_eq_true h)]
  rw [law]
  exact h.sound

/-- **H-born.** `x r` is the observable in the results `r`. -/
theorem born {B : Nat → Option Nat → Prop} {x : (Nat → Bool) → Nat} (same : S.reducesTo C n = true) (known : C.fixedOk n = true) (values : S.valuesOk = true)
    (names : ∀ r, parities r S.observables = x r) (shows : C.Shows X look) (h : Derives D X (fun T c => B (X.flips T) c) s q) :
    S.Rate n (fun d => D (look d)) (fun r c => B (x r) c) s q := by
  obtain ⟨⟨o, possible⟩, all⟩ := h.compared same known shows
  have := all o possible
  rw [S.quantum_zero (S.reduce_eq same).2 values possible] at this
  obtain rfl : (fun r => parities r S.observables) = x := funext names
  exact this

theorem xor_zero {x a : Nat} : x ^^^ a = 0 ↔ x = a :=
  ⟨fun h => by rw [← Nat.xor_zero x, ← Nat.xor_self a, ← Nat.xor_assoc, h, Nat.zero_xor], fun h => by rw [h, Nat.xor_self]⟩

theorem other_iff {c : Option Nat} {x : Nat} : (c ≠ none ∧ c ≠ some x) ↔ ∃ a, c = some a ∧ x ^^^ a ≠ 0 := by
  cases c with
  | none => simp
  | some a => simp [xor_zero, eq_comm]

theorem none_or_other_iff {c : Option Nat} {x : Nat} : c ≠ some x ↔ ∀ a, c = some a → x ^^^ a ≠ 0 := by
  cases c with
  | none => simp
  | some a => simp [xor_zero, eq_comm]

variable {x : (Nat → Bool) → Nat} (same : S.reducesTo C n = true) (known : C.fixedOk n = true) (shows : C.Shows X look)
include same known shows

/-- H-born for `c ≠ ⊥ ∧ c ≠ L(T)`. -/
theorem born_other (values : S.valuesOk = true) (names : ∀ r, parities r S.observables = x r) (h : Derives D X X.otherAnswer s q) :
    S.Rate n (fun d => D (look d)) (fun r c => ∃ a, c = some a ∧ x r ^^^ a ≠ 0) s q :=
  born (B := fun x c => ∃ a, c = some a ∧ x ^^^ a ≠ 0) same known values names shows
    ((funext fun _ => funext fun _ => propext other_iff : X.otherAnswer = _) ▸ h)

/-- H-born for `c = ⊥ ∨ c ≠ L(T)`. -/
theorem born_none_or_other (values : S.valuesOk = true) (names : ∀ r, parities r S.observables = x r) (h : Derives D X X.noneOrOther s q) :
    S.Rate n (fun d => D (look d)) (fun r c => ∀ a, c = some a → x r ^^^ a ≠ 0) s q :=
  born (B := fun x c => ∀ a, c = some a → x ^^^ a ≠ 0) same known values names shows
    ((funext fun _ => funext fun _ => propext none_or_other_iff : X.noneOrOther = _) ▸ h)

theorem compared_other (h : Derives D X X.otherAnswer s q) :
    S.RateCompared n (fun d => D (look d)) (fun x c => ∃ a, c = some a ∧ x ^^^ a ≠ 0) s q :=
  compared (B := fun x c => ∃ a, c = some a ∧ x ^^^ a ≠ 0) same known shows ((funext fun _ => funext fun _ => propext other_iff : X.otherAnswer = _) ▸ h)

theorem compared_none_or_other (h : Derives D X X.noneOrOther s q) :
    S.RateCompared n (fun d => D (look d)) (fun x c => ∀ a, c = some a → x ^^^ a ≠ 0) s q :=
  compared (B := fun x c => ∀ a, c = some a → x ^^^ a ≠ 0) same known shows
    ((funext fun _ => funext fun _ => propext none_or_other_iff : X.noneOrOther = _) ▸ h)

end Derives
end LerProof
