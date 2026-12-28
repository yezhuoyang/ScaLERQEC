import LerProof.Rules
import LerProof.Bare
/-!
# A test that no part of a list of masks cancels

`indepOk vs []` says that the masks in the list `vs` are linearly independent over the field with two elements: the XOR of
the masks at the chosen positions is zero only if no position is chosen (`indep_sound`).  The kernel runs an elimination.
Each mask is reduced by the masks before it, which are kept in reduced form together with one of their bits, the *pivot*.
The pivot of a mask is its lowest bit (`low`), which costs three operations on numbers.

`Listed` uses this to check that a set of edges is an irreducible logical operator: it flips no detector, and its edges
without the first one are independent.
-/
namespace LerProof
open DecoderProof
namespace Indep

/-- The number that has only the lowest bit of `b`. -/
def low (b : Nat) : Nat := Nat.land b (Nat.xor b (Nat.sub b 1))

/-- The lowest bit of a number that is not zero. -/
theorem low_spec {b : Nat} (h : b ≠ 0) : ∃ p, low b = 2 ^ p ∧ b.testBit p = true := by
  have bits (x i : Nat) : (low x).testBit i = (x.testBit i && (x.testBit i ^^ (x - 1).testBit i)) := by
    rw [show low x = x &&& (x ^^^ (x - 1)) from rfl, Nat.testBit_and, Nat.testBit_xor]
  induction b using Nat.strongRecOn with
  | _ b ih =>
    rcases Nat.mod_two_eq_zero_or_one b with even | odd
    · -- `b = 2 c`, and the lowest bit of `c` moves up
      obtain ⟨p, e, bit⟩ := ih (b / 2) (by omega) (by omega)
      refine ⟨p + 1, Nat.eq_of_testBit_eq fun i => ?_, by rw [Nat.testBit_succ]; exact bit⟩
      cases i with
      | zero => rw [bits, Nat.testBit_zero, Nat.testBit_two_pow]; simp [even]
      | succ i =>
        have half : (b - 1) / 2 = b / 2 - 1 := by omega
        have := congrArg (·.testBit i) e
        simp only [bits, Nat.testBit_two_pow] at this
        rw [bits, Nat.testBit_succ, Nat.testBit_succ, half, this, Nat.testBit_two_pow]
        simp
    · refine ⟨0, Nat.eq_of_testBit_eq fun i => ?_, by simp [Nat.testBit_zero, odd]⟩
      cases i with
      | zero =>
        have : (b - 1) % 2 = 0 := by omega
        rw [bits, Nat.testBit_zero, Nat.testBit_zero, Nat.testBit_two_pow]; simp [odd, this]
      | succ i =>
        have half : (b - 1) / 2 = b / 2 := by omega
        rw [bits, Nat.testBit_succ, Nat.testBit_succ, half, Nat.testBit_two_pow]
        simp

/-- `c` does not have the lowest bit of `b`, the *pivot* of `b`. -/
def Clear (b c : Nat) : Prop := Nat.beq (Nat.land c (low b)) 0 = true

/-- The pivot is a bit of `b`, and `Clear b` says that a number does not have this bit. -/
theorem clear_iff {b : Nat} (h : b ≠ 0) : ∃ p, b.testBit p = true ∧ ∀ c, Clear b c ↔ c.testBit p = false := by
  obtain ⟨p, e, bit⟩ := low_spec h
  refine ⟨p, bit, fun c => ?_⟩
  have and : Nat.land c (low b) = c &&& 2 ^ p := by rw [e]; rfl
  rw [Clear, and, Nat.beq_eq]
  constructor
  · intro zero
    have := congrArg (·.testBit p) zero
    simpa [Nat.testBit_and, Nat.testBit_two_pow] using this
  · intro none
    refine Nat.eq_of_testBit_eq fun i => ?_
    rw [Nat.testBit_and, Nat.testBit_two_pow, Nat.zero_testBit]
    by_cases e : p = i
    · subst e; simp [none]
    · simp [e]

/-- Reduce the mask `v` by the masks of `B`, the first one first: whenever `v` has the pivot of a mask, this mask is added. -/
noncomputable def reduce (B : List Nat) : Nat → Nat :=
  List.rec (fun v => v) (fun b _ next v => next (if! (Nat.beq (Nat.land v (low b)) 0) then v else Nat.xor v b)) B

theorem reduce_nil (v : Nat) : reduce [] v = v := rfl

theorem reduce_cons (b : Nat) (B : List Nat) (v : Nat) :
    reduce (b :: B) v = reduce B (if Nat.beq (Nat.land v (low b)) 0 = true then v else v ^^^ b) := by
  show reduce B (Bool.rec (Nat.xor v b) v (Nat.beq (Nat.land v (low b)) 0)) = _
  cases Nat.beq (Nat.land v (low b)) 0 <;> rfl

/-- **The test**: the masks `vs` are independent of each other and of the reduced masks `B`. -/
noncomputable def indepOk (vs : List Nat) : List Nat → Bool :=
  List.rec (fun _ => true) (fun v _ next B =>
    (fun r => if! (Nat.beq r 0) then false else next (List.append B (List.cons r List.nil))) (reduce B v)) vs

theorem indepOk_cons (v : Nat) (vs B : List Nat) :
    indepOk (v :: vs) B = (!Nat.beq (reduce B v) 0 && indepOk vs (B ++ [reduce B v])) := by
  show (Bool.rec (indepOk vs (List.append B [reduce B v])) false (Nat.beq (reduce B v) 0) : Bool) = _
  cases Nat.beq (reduce B v) 0 <;> rfl

/-- Reduced masks: none is zero, and no later one has its pivot. -/
def Echelon : List Nat → Prop
  | [] => True
  | b :: B => b ≠ 0 ∧ (∀ c ∈ B, Clear b c) ∧ Echelon B

/-- A bit that no mask has is not in what they pick. -/
private theorem pick_bit {B : List Nat} {p : Nat} (h : ∀ c ∈ B, c.testBit p = false) (T : Choice) :
    (pick B T).testBit p = false := by
  induction B generalizing T with
  | nil => simp [pick]
  | cons b B ih =>
    rw [pick, Nat.testBit_xor, ih (fun c hc => h c (by simp [hc]))]
    split
    · simp [h b (by simp)]
    · simp

/-- Reduced masks are independent. -/
theorem Echelon.indep {B : List Nat} (h : Echelon B) {T : Choice} (zero : pick B T = 0) : ∀ i < B.length, T i = false := by
  induction B generalizing T with
  | nil => intro i hi; simp at hi
  | cons b B ih =>
    obtain ⟨nonzero, none, rest⟩ := h
    obtain ⟨p, bit, clear⟩ := clear_iff nonzero
    have first : T 0 = false := by
      cases h0 : T 0
      · rfl
      · have := congrArg (·.testBit p) zero
        simp [pick, h0, Nat.testBit_xor, bit, pick_bit fun c hc => (clear c).1 (none c hc)] at this
    rw [pick, first] at zero
    simp only [Bool.false_eq_true, if_false, Nat.zero_xor] at zero
    intro i hi
    cases i with
    | zero => exact first
    | succ i => exact ih rest zero i (by simpa using hi)

private theorem pick_append (A B : List Nat) (T : Choice) :
    pick (A ++ B) T = pick A T ^^^ pick B fun i => T (A.length + i) := by
  induction A generalizing T with
  | nil => simp [pick]
  | cons a A ih =>
    rw [List.cons_append, pick, pick, ih, Nat.xor_assoc]
    congr 2
    exact congrArg (pick B) (funext fun i => by rw [List.length_cons, Nat.add_right_comm])

/-- Reducing adds some of the masks. -/
private theorem reduce_pick (B : List Nat) (v : Nat) : ∃ T : Choice, reduce B v = v ^^^ pick B T := by
  induction B generalizing v with
  | nil => exact ⟨quiet, by simp [reduce_nil, pick]⟩
  | cons b B ih =>
    rw [reduce_cons]
    split
    · obtain ⟨T, e⟩ := ih v
      exact ⟨cons false T, by rw [e, pick_cons]; simp⟩
    · obtain ⟨T, e⟩ := ih (v ^^^ b)
      exact ⟨cons true T, by rw [e, pick_cons, if_pos rfl, Nat.xor_assoc]⟩

/-- After reducing, the pivot of each mask is gone. -/
private theorem reduce_clear {B : List Nat} (h : Echelon B) (v : Nat) : ∀ b ∈ B, Clear b (reduce B v) := by
  induction B generalizing v with
  | nil => simp
  | cons b B ih =>
    obtain ⟨nonzero, none, rest⟩ := h
    obtain ⟨p, bit, clear⟩ := clear_iff nonzero
    intro c hc
    rw [reduce_cons]
    rcases List.mem_cons.1 hc with rfl | hc
    · -- the first mask: its pivot is removed now, and no later mask brings it back
      have later (u : Nat) (hu : u.testBit p = false) : Clear c (reduce B u) := by
        obtain ⟨T, e⟩ := reduce_pick B u
        rw [clear, e, Nat.testBit_xor, hu, pick_bit fun d hd => (clear d).1 (none d hd)]; rfl
      split
      · next has => exact later v ((clear v).1 has)
      · next has =>
        refine later _ ?_
        have : v.testBit p = true := by
          cases hv : v.testBit p
          · exact absurd ((clear v).2 hv) has
          · rfl
        rw [Nat.testBit_xor, this, bit]; rfl
    · exact ih rest _ c hc

/-- One more reduced mask at the end. -/
private theorem Echelon.snoc {B : List Nat} (h : Echelon B) {r : Nat} (nonzero : r ≠ 0) (clear : ∀ b ∈ B, Clear b r) :
    Echelon (B ++ [r]) := by
  induction B with
  | nil => exact ⟨nonzero, by simp, trivial⟩
  | cons b B ih =>
    obtain ⟨hb, none, rest⟩ := h
    refine ⟨hb, fun c hc => ?_, ih rest fun c hc => clear c (by simp [hc])⟩
    rcases List.mem_append.1 hc with hc | hc
    · exact none c hc
    · obtain rfl : c = r := by simpa using hc
      exact clear b (by simp)

/-- The invariant of the test. -/
private theorem indep_aux {vs : List Nat} {B : List Nat} (h : Echelon B) (ok : indepOk vs B = true) {y T : Choice}
    (zero : pick vs y ^^^ pick B T = 0) : (∀ i < vs.length, y i = false) ∧ ∀ i < B.length, T i = false := by
  induction vs generalizing B y T with
  | nil =>
    rw [pick, Nat.zero_xor] at zero
    exact ⟨fun i hi => by simp at hi, h.indep zero⟩
  | cons v vs ih =>
    rw [indepOk_cons, Bool.and_eq_true, Bool.not_eq_true'] at ok
    obtain ⟨nonzero, ok⟩ := ok
    have nonzero := Nat.ne_of_beq_eq_false nonzero
    obtain ⟨T₀, e⟩ := reduce_pick B v
    have clear := reduce_clear h v
    generalize reduce B v = r at *
    have hv : v = r ^^^ pick B T₀ := by rw [e, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
    -- the same sum in terms of the new list of reduced masks
    let T' : Choice := fun i => if i < B.length then (T i ^^ (y 0 && T₀ i)) else y 0
    have left : pick B T' = pick B T ^^^ if y 0 = true then pick B T₀ else 0 := by
      rw [pick_congr (y := fun i => T i ^^ (y 0 && T₀ i)) fun i hi => by simp [T', hi], pick_xor]
      congr 1
      cases y 0
      · exact pick_quiet B
      · rfl
    have right : (pick [r] fun i => T' (B.length + i)) = if y 0 = true then r else 0 := by
      simp [pick, T']
    have sum : pick vs (fun i => y (i + 1)) ^^^ pick (B ++ [r]) T' = 0 := by
      rw [pick_append, left, right]
      rw [pick, hv] at zero
      generalize pick vs (fun i => y (i + 1)) = a at zero ⊢
      generalize pick B T = b at zero ⊢
      generalize pick B T₀ = c at zero ⊢
      cases h0 : y 0
      · simpa [h0] using zero
      · simp only [h0, if_true] at zero ⊢
        rw [← zero]
        ac_rfl
    obtain ⟨rest, all⟩ := ih (h.snoc nonzero clear) ok sum
    have first : y 0 = false := by
      have := all B.length (by simp)
      simpa [T'] using this
    refine ⟨fun i hi => ?_, fun i hi => ?_⟩
    · cases i with
      | zero => exact first
      | succ i => exact rest i (by simpa using hi)
    · have := all i (by simp; omega)
      simpa [T', hi, first] using this

/-- **The test is sound**: if the masks at the chosen positions cancel, no position is chosen. -/
theorem indep_sound {vs : List Nat} (ok : indepOk vs [] = true) {y : Choice} (zero : pick vs y = 0) :
    ∀ i < vs.length, y i = false :=
  (indep_aux (B := []) trivial ok (T := quiet) (by rw [pick, Nat.xor_zero]; exact zero)).1

end Indep
end LerProof
