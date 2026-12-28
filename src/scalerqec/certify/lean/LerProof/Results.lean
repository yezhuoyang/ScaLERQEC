import LerProof.SoundJoint
import LerProof.Weigh
import LerProof.Word
/-!
# Two-sided results for small models

The tables for a small model become statements about its logical error rate: for one decoder that is given as a table or as
a word program, for every decoder within the matching contract, and for every decoder that looks at the same detectors.
All bounds are read off as fractions `a / ten` and `b / ten`.
-/
namespace LerProof.Exact
open DecoderProof
open Word (Regs Lanes Instr Runs)

/-- `P` is the table of a trial with one observable. -/
structure Small (E : (Nat → Nat → Rat) → Rat) (S : Nat → Nat → Prop) (L : Layout) (P : Nat) : Prop where
  trial : Trial E S
  single : ∀ s l, S s l → l < 2
  layout : layoutOk L = true
  covers : Covers L E P

/-- The table of a circuit. -/
theorem Small.circuit {C : Circuit} {W : Sweep} {L : Layout} {X Z P : Nat} (hC : C.properOk = true)
    (hL : layoutOk L = true) (hV : viewsOk C W L = true) (h : Joined W L C.den C.ops X Z P) :
    Small C.expect C.Occurs L P :=
  ⟨C.trial hC, fun _ _ h => h.2, hL, h.covers hL hC hV⟩

/-- The table of a detector error model. -/
theorem Small.model {M : Dem} {L : Layout} {P c : Nat} (hM : M.smallOk c = true) (hL : layoutOk L = true)
    (h : Under L M.den (M.mechs.take c) P) : Small (expect M.den M.mechs) M.Occurs L P := by
  obtain ⟨proper, single, all⟩ := M.smallOk_sound hM
  rw [List.take_of_length_le all] at h
  exact ⟨M.trial proper, single, hL, h⟩

/-- The logical error rate of a circuit as the error rate of a trial. -/
theorem ler_circuit (C : Circuit) (D : Nat → Nat) : C.ler D = failure C.expect D := rfl

/-- The logical error rate of a detector error model as the error rate of a trial. -/
theorem ler_model (M : Dem) (D : Nat → Nat) : ler M D = failure (expect M.den M.mechs) D := rfl

/-- The marks `F` for errors and `R` for successes put the error rate between `a / ten` and `b / ten`. -/
def boundsOk (L : Layout) (P F R a b ten : Nat) : Bool :=
  let S := Nat.pow 2 L.s
  Nat.blt 0 ten && Nat.ble (Nat.mul a S) (Nat.mul (Vec.total L.k (Vec.keep L.k (L.n + 1) F P)) ten)
    && Nat.ble (Nat.mul S ten) (Nat.add (Nat.mul b S) (Nat.mul (Vec.total L.k (Vec.keep L.k (L.n + 1) R P)) ten))

/-- Clear the denominators of `x / p`. -/
private theorem clear (x : Rat) {p : Nat} (hp : 0 < p) (q : Rat) : x / p * (p * q) = x * q := by
  have := Rat.mul_inv_cancel (p : Rat) (Rat.ne_of_gt (by exact_mod_cast hp))
  rw [Rat.div_def, show x * (p : Rat)⁻¹ * (p * q) = x * q * (p * (p : Rat)⁻¹) by grind, this, Rat.mul_one]

/-- Compare two fractions. -/
private theorem ratio_le {a b p q : Nat} (hp : 0 < p) (hq : 0 < q) (h : a * q ≤ b * p) : (a : Rat) / p ≤ (b : Rat) / q := by
  have h : (a : Rat) * q ≤ b * p := by exact_mod_cast h
  refine Rat.le_of_mul_le_mul_right (c := p * q) ?_ (by exact_mod_cast Nat.mul_pos hp hq)
  rwa [clear _ hp, Rat.mul_comm (p : Rat), clear _ hq]

/-- Compare a fraction with the rest of another one. -/
private theorem rest_le {t b p q : Nat} (hp : 0 < p) (hq : 0 < q) (h : p * q ≤ b * p + t * q) :
    1 - (t : Rat) / p ≤ (b : Rat) / q := by
  have h : (p : Rat) * q ≤ b * p + t * q := by exact_mod_cast h
  refine Rat.le_of_mul_le_mul_right (c := p * q) ?_ (by exact_mod_cast Nat.mul_pos hp hq)
  rw [show (1 - (t : Rat) / p) * (p * q) = p * q - (t : Rat) / p * (p * q) by grind, clear _ hp]
  rw [Rat.mul_comm (p : Rat), clear _ hq]
  grind

variable {E : (Nat → Nat → Rat) → Rat} {S : Nat → Nat → Prop} {L : Layout} {P : Nat}

/-- Correct marks and a passed `boundsOk` bound the probability of an event. -/
theorem Small.event (h : Small E S L P) {A : Nat → Nat → Prop} {F R a b ten : Nat} (hA : Signs L.sel S A F R)
    (hr : boundsOk L P F R a b ten = true) :
    (a : Rat) / ten ≤ (E fun s l => ind (A s l)) ∧ (E fun s l => ind (A s l)) ≤ (b : Rat) / ten := by
  simp only [boundsOk, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq] at hr
  obtain ⟨⟨h0, low⟩, high⟩ := hr
  obtain ⟨below, above⟩ := hA.bounds h.layout h.trial h.covers
  have pos := Nat.two_pow_pos L.s
  have low := ratio_le h0 pos low
  have high := rest_le pos h0 high
  rw [Rat.natCast_pow] at low high
  exact ⟨Rat.le_trans low below, Rat.le_trans above high⟩

/-- Correct marks and a passed `boundsOk` bound the error rate. -/
theorem Small.bounds (h : Small E S L P) {D : Nat → Nat} {F R a b ten : Nat} (hD : Marks L.sel S D F R)
    (hr : boundsOk L P F R a b ten = true) : (a : Rat) / ten ≤ failure E D ∧ failure E D ≤ (b : Rat) / ten :=
  failure_eq E D ▸ h.event hD.signs hr

/-- **One decoder**, given by its table. -/
theorem Small.table (h : Small E S L P) {T a b ten : Nat} (hT : Nat.blt T (Nat.pow 2 (Nat.pow 2 L.n)) = true)
    (hr : boundsOk L P (misses L.n T) (meets L.n T) a b ten = true) :
    (a : Rat) / ten ≤ failure E (look L.sel T) ∧ failure E (look L.sel T) ≤ (b : Rat) / ten :=
  h.bounds (look_marks (layoutOk_sound h.layout).2 h.single (Nat.blt_eq.mp hT)) hr

/-- A decoder that agrees with a table on all syndromes that occur has the error rate of the table. -/
theorem Small.agrees (h : Small E S L P) {D : Nat → Nat} {T : Nat} (hD : ∀ s l, S s l → D s = look L.sel T s) :
    failure E D = failure E (look L.sel T) := by
  have (s l : Nat) (hs : S s l) : (if D s = l then (0 : Rat) else 1) = if look L.sel T s = l then 0 else 1 := by
    rw [hD s l hs]
  exact Rat.le_antisymm (h.trial.mono fun s l hs => this s l hs ▸ Rat.le_refl)
    (h.trial.mono fun s l hs => this s l hs ▸ Rat.le_refl)

/-- **One program**, with its running time. -/
theorem Small.program (h : Small E S L P) {T a b ten : Nat} (hT : Nat.blt T (Nat.pow 2 (Nat.pow 2 L.n)) = true)
    (hr : boundsOk L P (misses L.n T) (meets L.n T) a b ten = true) {Q : List Instr} {out c : Nat}
    (hQ : ∀ {sel : List Nat}, sel.length = L.n → Word.decoder sel Q out = look sel T ∧ Word.time Q = c) :
    ((a : Rat) / ten ≤ failure E (Word.decoder L.sel Q out) ∧ failure E (Word.decoder L.sel Q out) ≤ (b : Rat) / ten)
      ∧ Word.time Q = c := by
  obtain ⟨e, time⟩ := hQ (layoutOk_sound h.layout).2
  exact ⟨e ▸ h.table hT hr, time⟩

/-- The same table, if some detectors never fire. -/
theorem Small.quiet {C : Circuit} {L : Layout} {P : Nat} (h : Small C.expect C.Occurs L P) (hC : C.properOk = true)
    {dead : List Nat} (hq : quietOk C dead = true) : Small C.expect (C.Quietly dead) L P :=
  ⟨C.trial_quiet hC hq, fun s l hs => h.single s l hs.1, h.layout, h.covers⟩

/-- Of the first `count` detectors, all but those in `dead` can be flipped one by one. -/
def reachOk (G : Graph) (forest dead : List Nat) (count : Nat) : Bool :=
  match spread G forest 0 with
  | some R => Nat.beq (Nat.land (Nat.sub (Nat.pow 2 count) 1) (Nat.lor R (scope dead))) (Nat.sub (Nat.pow 2 count) 1)
  | none => false

/-- Then every syndrome that occurs has an explanation. -/
theorem reachOk_sound {C : Circuit} {G : Graph} {forest dead : List Nat} (h : reachOk G forest dead C.detectors.length = true)
    (s l : Nat) (hs : C.Quietly dead s l) : Reaches G s := by
  rw [reachOk] at h
  split at h
  · rename_i R hR
    have h : (2 ^ C.detectors.length - 1) &&& (R ||| scope dead) = 2 ^ C.detectors.length - 1 := Nat.eq_of_beq_eq_true h
    refine spread_sound hR s (Nat.eq_of_testBit_eq fun i => ?_)
    have bit := congrArg (Nat.testBit · i) h
    simp only [Nat.testBit_and, Nat.testBit_or, Nat.testBit_two_pow_sub_one] at bit
    rw [Nat.testBit_and]
    by_cases hi : i < C.detectors.length
    · simp only [hi, decide_true, Bool.true_and, Bool.or_eq_true] at bit
      rcases bit with bit | bit
      · rw [bit, Bool.and_true]
      · have quiet : select dead s = select dead 0 := hs.2.trans (select_zero dead).symm
        rw [select_eq_iff.1 quiet i (testBit_scope.1 bit), Nat.zero_testBit]; rfl
    · rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hs.1.1 (Nat.pow_le_pow_right Nat.two_pos (Nat.le_of_not_lt hi)))]
      rfl
  · cases h

open Weigh in
/-- **Every decoder within the contract.** -/
theorem Small.matching (h : Small E S L P) {G₁ G₂ : Graph} {es : List Step} {k κ W A F a b ten : Nat}
    (h₁ : stepsOk L.sel k G₁ es = true) (h₂ : restOk L.sel G₂ = true) (h₃ : tableOk L.n k es.length W A = true)
    (h₄ : Reached L.n k W es A) (hF : Nat.blt F (Nat.pow 2 (Nat.pow 2 (L.n + 1))) = true)
    (h₅ : markOk L.n k κ W F = true) (hR : ∀ s l, S s l → Reaches (G₁ ++ G₂) s)
    (hr : boundsOk L P F (swap L.n F) a b ten = true) {D : Nat → Nat} (hD : MinWeight (G₁ ++ G₂) D κ) :
    (a : Rat) / ten ≤ failure E D ∧ failure E D ≤ (b : Rat) / ten :=
  h.bounds (matching_marks (layoutOk_sound h.layout).2 h.single h₁ h₂ h₃ h₄ (Nat.blt_eq.mp hF) h₅ hR hD) hr

/-- The fraction `a / ten` is at most the total of `Q`. -/
def floorAt (L : Layout) (Q a ten : Nat) : Bool :=
  Nat.blt 0 ten && Nat.ble (Nat.mul a (Nat.pow 2 L.s)) (Nat.mul (Vec.total L.k Q) ten)

/-- What `floorAt` says. -/
theorem floorAt_sound {Q a ten : Nat} (h : floorAt L Q a ten = true) :
    (a : Rat) / ten ≤ (Vec.total L.k Q : Rat) / 2 ^ L.s := by
  simp only [floorAt, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq] at h
  have low := ratio_le h.1 (Nat.two_pow_pos L.s) h.2
  rwa [Rat.natCast_pow] at low

/-- **Every decoder** that looks at these detectors only. -/
theorem Small.floor (h : Small E S L P) {Q a ten : Nat} (hQ : floorOk L P Q = true) (hr : floorAt L Q a ten = true)
    {D : Nat → Nat} (hD : ∀ s s', select L.sel s = select L.sel s' → D s = D s') : (a : Rat) / ten ≤ failure E D :=
  Rat.le_trans (floorAt_sound hr) (floor_sound h.layout h.trial h.single h.covers hQ fun s _ s' _ _ _ => hD s s')

/-- All detectors are looked at. -/
def seesAll (L : Layout) (count : Nat) : Bool :=
  Nat.beq (Nat.land (Nat.sub (Nat.pow 2 count) 1) (scope L.sel)) (Nat.sub (Nat.pow 2 count) 1)

/-- **Every decoder at all**, if there are no other detectors. -/
theorem Small.every (h : Small E S L P) {Q a ten count : Nat} (hQ : floorOk L P Q = true)
    (hr : floorAt L Q a ten = true) (hS : ∀ s l, S s l → s < 2 ^ count) (all : seesAll L count = true) (D : Nat → Nat) :
    (a : Rat) / ten ≤ failure E D := by
  refine Rat.le_trans (floorAt_sound hr) (floor_every h.layout h.trial h.single (fun s l hs => ?_) h.covers hQ D)
  have all : (2 ^ count - 1) &&& scope L.sel = 2 ^ count - 1 := Nat.eq_of_beq_eq_true all
  rw [← Nat.and_two_pow_sub_one_of_lt_two_pow (hS s l hs), Nat.and_assoc, all]

end LerProof.Exact
