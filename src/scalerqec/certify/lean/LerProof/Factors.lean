import LerProof.Kept
/-!
# How likely it is that several conditions hold

The event is a list of conditions on the results of a circuit, such as `a ≠ b` for two rounds of checks, `b = c` for the next two, and `L ≠ f(c)` at the end.
Each one is a formula over sets of results.

The kernel goes backwards through the errors, with a table: if the errors that are not yet seen flip `v`, how likely is it that all conditions hold?  This depends
only on whether `v` is odd on a few sets of results, and each of them has a slot, a bit of the table.  A set gets a slot when a condition needs it (`Step.enter`).
A condition is put in when all errors that can change it are still to come (`Step.times`).  When no error that is still to come is odd on a set, the slot is free
again (`Step.leave`).  At the end `v = 0`.

So this is the weakest precondition of the event, a number between 0 and 1 for each state.  All entries are lanes of one number, they are rounded down after each
place, and `δ` counts how much an entry may have lost.
-/
namespace LerProof
open DecoderProof

namespace Factors
open Syndromes
open Kept (odd odd_zero odd_xor' Notes sizes mean_filter)

/-- A condition on the results.  `bit φ` says that an odd number of the results in `φ` are flipped. -/
inductive Test
  | bit (φ : List Nat)
  | not (a : Test)
  | and (a b : Test)
  | xor (a b : Test)
deriving DecidableEq

namespace Test
/-- Whether it holds if the results in `v` are flipped. -/
def at_ : Test → Nat → Bool
  | bit φ, v => odd φ v
  | not a, v => !a.at_ v
  | and a b, v => a.at_ v && b.at_ v
  | xor a b, v => a.at_ v ^^ b.at_ v

/-- The sets that it is about. -/
def sets : Test → List (List Nat)
  | bit φ => [φ]
  | not a => a.sets
  | and a b | xor a b => a.sets ++ b.sets

/-- The same for an entry of the table.  `h` says for each set which slots are this set together. -/
def on (h : List Nat → List Nat) : Test → Nat → Bool
  | bit φ, u => odd (h φ) u
  | not a, u => !a.on h u
  | and a b, u => a.on h u && b.on h u
  | xor a b, u => a.on h u ^^ b.on h u

/-- One in each lane whose number has bit `i`. -/
def slot (w n i : Nat) : Nat := Nat.sub (rep w 1 n) (Nat.land (rep w 1 n) (Vec.evens w n i))

/-- One in each lane where it holds. -/
def mask (w n : Nat) (h : List Nat → List Nat) : Test → Nat
  | bit φ => (h φ).foldr (fun i x => Nat.xor (slot w n i) x) 0
  | not a => Nat.sub (rep w 1 n) (a.mask w n h)
  | and a b => Nat.land (a.mask w n h) (b.mask w n h)
  | xor a b => Nat.xor (a.mask w n h) (b.mask w n h)
end Test

/-- The errors of one place: the table `A` after them, divided by `2 ^ r`. -/
noncomputable def blend (w n d r : Nat) (c : Kind) (N : Notes) (A : Nat) (k : Notes → Nat → Bool) : Bool :=
  if! (Nat.ble (Syndromes.mass c) d) then (if! (Nat.blt r w) then (if! (Nat.blt 0 d) then (if! (Nat.blt (Nat.mul N.B d) (Nat.pow 2 w)) then
    (shares (sizes w) n A c (Nat.mul (Nat.sub d (Syndromes.mass c)) A) fun A =>
      force (Nat.land (Nat.shiftRight A r) (rep w (Nat.sub (Nat.pow 2 (Nat.sub w r)) 1) n)) fun A =>
      force (Nat.mul N.W d) fun W => force (Nat.add N.R r) fun R => force (Nat.div (Nat.mul N.B d) (Nat.pow 2 r)) fun B =>
      force (Nat.add (Nat.div (Nat.mul N.δ d) (Nat.pow 2 r)) 2) fun δ => k ⟨W, R, B, δ⟩ A) else false) else false) else false) else false

/-- One step.  The errors of one place are numerators for the denominator `d`, with the results that they flip; `k` is what the denominator was divided by, and the
entries are divided by `2 ^ r` afterwards. -/
inductive Step
  | enter (i : Nat) (φ : List Nat)
  | leave (i : Nat)
  | errors (d k r : Nat) (c : Kind)
  | times (t : Test) (how : List (List Nat × List Nat))

/-- Which entry of the table is for errors that flip `v`. -/
def read : List (List Nat) → Nat → Nat
  | [], _ => 0
  | φ :: m, v => (if odd φ v then 1 else 0) + 2 * read m v

/-- A set as a number. -/
def code (φ : List Nat) : Nat := φ.foldr (fun j x => Nat.xor (Nat.pow 2 j) x) 0

/-- The slots for a set. -/
def among (how : List (List Nat × List Nat)) (φ : List Nat) : List Nat := (how.lookup φ).getD []

/-- These slots are the set `φ` together. -/
def given (m : List (List Nat)) (h : List Nat → List Nat) (φ : List Nat) : Bool :=
  (h φ).all (fun i => Nat.blt i m.length) && Nat.beq (code φ) (code ((h φ).flatMap fun i => m.getD i []))

/-- The errors as in the circuit. -/
def full (k : Nat) (c : Kind) : Kind := c.map fun a => (a.1 * k, a.2)

/-- The errors and the conditions that the steps are about.  No error may be odd on the sets in `Z`, because their slots are gone. -/
def plan (den : Nat) : List Step → List (List Nat) → List (List Nat) → List Kind → List Test → Option (List Kind × List Test)
  | [], _, _, S, T => some (S, T)
  | .enter i φ :: l, m, Z, S, T => if m[i]? = some [] then plan den l (m.set i φ) Z S T else none
  | .leave i :: l, m, Z, S, T => match m[i]? with
    | some φ => plan den l (m.set i []) (φ :: Z) S T
    | none => none
  | .errors d k _ c :: l, m, Z, S, T => if d * k = den ∧ (c.all fun a => Z.all fun φ => !odd φ a.2) = true then plan den l m Z (full k c :: S) T else none
  | .times t how :: l, m, Z, S, T => if (t.sets.all fun φ => given m (among how) φ && S.all fun c => c.all fun a => !odd φ a.2) = true then plan den l m Z S (t :: T) else none

section table
variable (w n : Nat)

/-- The entries that the errors of one place lead to. -/
noncomputable def looks (m : List (List Nat)) (c : Kind) : (Kind → Bool) → Bool :=
  List.rec (fun k => k []) (fun a _ ih k => force (read m a.2) fun u => ih fun c => k ((a.1, u) :: c)) c

/-- One step for the table `A`. -/
noncomputable def step (s : Step) (m : List (List Nat)) (N : Notes) (A : Nat) (k : List (List Nat) → Notes → Nat → Bool) : Bool :=
  Step.rec (motive := fun _ => Bool)
    (fun i φ => if! (Nat.blt i n) then (force (Nat.land A (Vec.evens w n i)) fun A => turn (sizes w) n (Nat.pow 2 i) A fun Q => force (Nat.add A Q) fun A => k (m.set i φ) N A) else false)
    (fun i => if! (Nat.blt i n) then (force (Nat.land A (Vec.evens w n i)) fun A => k (m.set i []) N A) else false)
    (fun d _ r c => looks m c fun c => blend w n d r c N A fun N A => k m N A)
    (fun t how => force (Nat.land A (Nat.mul (Nat.sub (Nat.pow 2 w) 1) (t.mask w n (among how)))) fun A => k m N A) s

/-- All steps. -/
noncomputable def table (l : List Step) : List (List Nat) → Notes → Nat → (Notes → Nat → Bool) → Bool :=
  List.rec (fun _ N A k => k N A) (fun s _ ih m N A k => step w n s m N A fun m N A => ih m N A k) l
end table

/-! ## Slots -/

theorem read_zero (m : List (List Nat)) : read m 0 = 0 := by
  induction m with
  | nil => rfl
  | cons φ m ih => rw [read, odd_zero, ih]; rfl

theorem read_lt (m : List (List Nat)) (v : Nat) : read m v < 2 ^ m.length := by
  induction m with
  | nil => exact Nat.one_pos
  | cons φ m ih => rw [read, List.length_cons, Nat.pow_succ]; split <;> omega

theorem testBit_read (m : List (List Nat)) (v i : Nat) : (read m v).testBit i = odd (m.getD i []) v := by
  induction m generalizing i with
  | nil => rw [read, Nat.zero_testBit]; rfl
  | cons φ m ih =>
    cases i with
    | zero => rw [read, Nat.testBit_zero, List.getD_cons_zero]; cases odd φ v <;> simp <;> omega
    | succ i =>
      rw [read, Nat.testBit_succ, List.getD_cons_succ, ← ih]
      congr 1; split <;> omega

theorem read_xor (m : List (List Nat)) (v e : Nat) : read m (v ^^^ e) = read m v ^^^ read m e :=
  Nat.eq_of_testBit_eq fun i => by rw [Nat.testBit_xor, testBit_read, testBit_read, testBit_read, odd_xor']

theorem read_set {m : List (List Nat)} {i : Nat} (hi : i < m.length) (φ : List Nat) (v j : Nat) :
    (read (m.set i φ) v).testBit j = if j = i then odd φ v else (read m v).testBit j := by
  rw [testBit_read, testBit_read]
  by_cases h : j = i
  · subst h; rw [if_pos rfl, List.getD_eq_getElem?_getD, List.getElem?_set_self hi]; rfl
  · rw [if_neg h, List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_set_ne (Ne.symm h)]

/-- A slot that no error is odd on can be given away. -/
theorem read_even {m : List (List Nat)} {i : Nat} (hi : i < m.length) {φ : List Nat} {v : Nat} (old : odd (m.getD i []) v = false) (new : odd φ v = false) :
    read (m.set i φ) v = read m v := Nat.eq_of_testBit_eq fun j => by
  rw [read_set hi]; split
  · next h => rw [h, testBit_read, old, new]
  · rfl

private theorem odd_append (a b : List Nat) (v : Nat) : odd (a ++ b) v = (odd a v ^^ odd b v) := by
  induction a with
  | nil => rw [List.nil_append]; exact (Bool.false_xor _).symm
  | cons j a ih => show (v.testBit j ^^ odd (a ++ b) v) = ((v.testBit j ^^ odd a v) ^^ odd b v); rw [ih, Bool.xor_assoc]

/-- How many bits below `n` both numbers have: odd or even. -/
private def common (x v : Nat) : Nat → Bool
  | 0 => false
  | n + 1 => (x.testBit n && v.testBit n) ^^ common x v n

private theorem common_xor (x y v n : Nat) : common (x ^^^ y) v n = (common x v n ^^ common y v n) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [common, common, common, ih, Nat.testBit_xor]
    cases x.testBit n <;> cases y.testBit n <;> cases v.testBit n <;> cases common x v n <;> cases common y v n <;> rfl

private theorem common_one (j v n : Nat) : common (2 ^ j) v n = (decide (j < n) && v.testBit j) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [common, ih]
    by_cases h : j = n
    · subst h; rw [Nat.testBit_two_pow_self, decide_eq_false (Nat.lt_irrefl j), decide_eq_true (Nat.lt_succ_self j)]; simp
    · rw [Nat.testBit_two_pow_of_ne h]
      by_cases l : j < n
      · rw [decide_eq_true l, decide_eq_true (Nat.lt_succ_of_lt l)]; simp
      · rw [decide_eq_false l, decide_eq_false (by omega)]; simp

private theorem common_code (φ : List Nat) (v n : Nat) (h : ∀ j ∈ φ, j < n) : common (code φ) v n = odd φ v := by
  induction φ with
  | nil =>
    show common 0 v n = false
    clear h
    induction n with
    | zero => rfl
    | succ n ih => rw [common, ih, Nat.zero_testBit]; rfl
  | cons j φ ih =>
    show common (2 ^ j ^^^ code φ) v n = (v.testBit j ^^ odd φ v)
    rw [common_xor, common_one, ih fun j h' => h j (List.mem_cons_of_mem _ h'), decide_eq_true (h j List.mem_cons_self), Bool.true_and]

/-- The number tells the set. -/
theorem odd_of_code {φ ψ : List Nat} (h : code φ = code ψ) (v : Nat) : odd φ v = odd ψ v := by
  have big (l : List Nat) : ∃ n, ∀ j ∈ l, j < n := by
    induction l with
    | nil => exact ⟨0, nofun⟩
    | cons a l ih =>
      obtain ⟨n, hn⟩ := ih
      refine ⟨max (a + 1) n, fun j hj => ?_⟩
      rcases List.mem_cons.1 hj with rfl | hj
      · omega
      · have := hn j hj; omega
  obtain ⟨n, hn⟩ := big (φ ++ ψ)
  rw [← common_code φ v n fun j hj => hn j (List.mem_append_left _ hj), h, common_code ψ v n fun j hj => hn j (List.mem_append_right _ hj)]

theorem given_odd {m : List (List Nat)} {h : List Nat → List Nat} {φ : List Nat} (is : given m h φ = true) (v : Nat) : odd (h φ) (read m v) = odd φ v := by
  rw [given, Bool.and_eq_true] at is
  rw [odd_of_code (Nat.eq_of_beq_eq_true is.2)]
  induction h φ with
  | nil => rfl
  | cons i l ih =>
    show ((read m v).testBit i ^^ odd l (read m v)) = _
    rw [List.flatMap_cons, odd_append, ih, testBit_read]

theorem Test.on_read {m : List (List Nat)} {h : List Nat → List Nat} {t : Test} (known : ∀ φ ∈ t.sets, given m h φ = true) (v : Nat) : t.on h (read m v) = t.at_ v := by
  induction t with
  | bit φ => exact given_odd (known φ List.mem_cons_self) v
  | not a ih => rw [on, at_, ih known]
  | and a b iha ihb => rw [on, at_, iha fun φ h => known φ (List.mem_append_left _ h), ihb fun φ h => known φ (List.mem_append_right _ h)]
  | xor a b iha ihb => rw [on, at_, iha fun φ h => known φ (List.mem_append_left _ h), ihb fun φ h => known φ (List.mem_append_right _ h)]

private theorem lanes_xor (k x y j : Nat) : lane k (x ^^^ y) j = lane k x j ^^^ lane k y j := Nat.eq_of_testBit_eq fun i => by
  simp only [testBit_lane, Nat.testBit_xor, Bool.and_xor_distrib_left]

theorem Test.mask_sound {w n : Nat} (hw : 0 < w) {m : List (List Nat)} (len : m.length = n) {h : List Nat → List Nat} {t : Test} (known : ∀ φ ∈ t.sets, given m h φ = true) :
    Packs w (2 ^ n) (t.mask w n h) fun u => if t.on h u then 1 else 0 := by
  have ones : Packs w (2 ^ n) (rep w 1 n) fun _ => 1 := by rw [rep_eq]; exact .const (Nat.one_lt_two_pow (Nat.ne_of_gt hw))
  have small {x : Nat} {f : Nat → Bool} (hx : Packs w (2 ^ n) x fun u => if f u then 1 else 0) (j : Nat) : lane w x j = 0 ∨ lane w x j = 1 := by
    rw [hx j]
    by_cases h : j < 2 ^ n
    · simp only [if_pos h]; cases f j
      · exact .inl rfl
      · exact .inr rfl
    · exact .inl (if_neg h)
  have bits {x y : Nat} {f g : Nat → Bool} {op : Bool → Bool → Bool} {z : Nat} (hx : Packs w (2 ^ n) x fun u => if f u then 1 else 0)
      (hy : Packs w (2 ^ n) y fun u => if g u then 1 else 0) (is : ∀ j, lane w z j = if op (lane w x j == 1) (lane w y j == 1) then 1 else 0)
      (none : op false false = false) : Packs w (2 ^ n) z fun u => if op (f u) (g u) then 1 else 0 := fun j => by
    rw [is, hx j, hy j]
    by_cases h : j < 2 ^ n
    · simp only [if_pos h]; cases f j <;> cases g j <;> simp
    · simp only [if_neg h]; simp [none]
  have add {x y : Nat} {f g : Nat → Bool} (hx : Packs w (2 ^ n) x fun u => if f u then 1 else 0) (hy : Packs w (2 ^ n) y fun u => if g u then 1 else 0) :
      Packs w (2 ^ n) (x ^^^ y) fun u => if f u ^^ g u then 1 else 0 := by
    refine bits (op := (· ^^ ·)) hx hy (fun j => (lanes_xor ..).trans ?_) rfl
    rcases small hx j with x | x <;> rcases small hy j with y | y <;> rw [x, y] <;> rfl
  induction t with
  | bit φ =>
    have inside := known φ List.mem_cons_self
    rw [given, Bool.and_eq_true] at inside
    show Packs w (2 ^ n) ((h φ).foldr _ 0) fun u => if odd (h φ) u then 1 else 0
    replace inside := inside.1
    generalize h φ = l at inside ⊢
    induction l with
    | nil => exact Packs.zero.congr fun _ _ => rfl
    | cons i l ih =>
      rw [List.all_cons, Bool.and_eq_true] at inside
      have i₀ : i < n := len ▸ (Nat.blt_eq ▸ inside.1 : i < m.length)
      have half : Packs w (2 ^ n) (rep w 1 n &&& Vec.evens w n i) fun u => if u.testBit i then 0 else 1 := fun j => by
        rw [Vec.lane_and_evens hw i₀ (lt_of_packs hw ones), ones j]
        by_cases a : j.testBit i <;> by_cases b : j < 2 ^ n <;> simp [a, b]
      have own : Packs w (2 ^ n) (Test.slot w n i) fun u => if u.testBit i then 1 else 0 := (ones.sub half fun j _ => by split <;> decide).congr fun j _ => by split <;> rfl
      exact add own (ih inside.2)
  | not a ih =>
    refine (ones.sub (ih known) fun j _ => ?_).congr fun j _ => ?_
    · split <;> decide
    · show _ = if (!a.on h j) = true then 1 else 0
      cases a.on h j <;> rfl
  | and a b iha ihb =>
    have ha := iha fun φ h => known φ (List.mem_append_left _ h)
    have hb := ihb fun φ h => known φ (List.mem_append_right _ h)
    refine bits (op := (· && ·)) ha hb (fun j => (lane_and ..).trans ?_) rfl
    rcases small ha j with x | x <;> rcases small hb j with y | y <;> rw [x, y] <;> rfl
  | xor a b iha ihb => exact add (iha fun φ h => known φ (List.mem_append_left _ h)) (ihb fun φ h => known φ (List.mem_append_right _ h))

theorem looks_eq (m : List (List Nat)) (c : Kind) (k : Kind → Bool) : looks m c k = k (c.map fun a => (a.1, read m a.2)) := by
  induction c generalizing k with
  | nil => rfl
  | cons a c ih => show force (read m a.2) (fun u => looks m c fun c => k ((a.1, u) :: c)) = _; rw [force_eq]; exact ih _

/-! ## The errors of one place -/

private theorem add_le_add {a b c d : Rat} (h : a ≤ b) (h' : c ≤ d) : a + c ≤ b + d := by grind
private theorem mul_right_comm (a b c : Rat) : a * b * c = a * c * b := by grind

private theorem collect (d m x y δ : Rat) : (d - m) * (x + δ) + (y + δ * m) = (d - m) * x + y + d * δ := by grind

private theorem pow_add (a b : Nat) : (2 : Rat) ^ (a + b) = 2 ^ a * 2 ^ b := by
  induction b with
  | zero => rw [Nat.add_zero, Rat.pow_zero, Rat.mul_one]
  | succ b ih => rw [← Nat.add_assoc, Rat.pow_succ, Rat.pow_succ, ih, Rat.mul_assoc]

/-- Entry `u` belongs to the number `q`. -/
def Near (w : Nat) (N : Notes) (A u : Nat) (q : Rat) : Prop := (lane w A u : Rat) ≤ N.factor * q ∧ N.factor * q ≤ lane w A u + N.δ

theorem blend_sound {w n d r A : Nat} {N : Notes} (lt : A < 2 ^ (w * 2 ^ n)) (small : ∀ u, lane w A u ≤ N.B) (pos : 0 < N.W) {α : Type} {l : List α} {f : α → Nat × Nat}
    {K : Notes → Nat → Bool} (ok : blend w n d r (l.map f) N A K = true) :
    (∀ a ∈ l, (f a).2 < 2 ^ n) ∧ ∃ N' A', K N' A' = true ∧ 0 < d ∧ 0 < N'.W ∧ A' < 2 ^ (w * 2 ^ n) ∧ (∀ u, lane w A' u ≤ N'.B) ∧
      (∀ u, lane w A u = 0 → (∀ a ∈ l, lane w A (u ^^^ (f a).2) = 0) → lane w A' u = 0) ∧
      ∀ u < 2 ^ n, ∀ (g : Rat) (G : α → Rat) (q : Rat), Near w N A u g → (∀ a ∈ l, Near w N A (u ^^^ (f a).2) (G a)) →
        (d : Rat) * q = ((d : Rat) - Syndromes.mass (l.map f)) * g + rsum l (fun a => ((f a).1 : Rat) * G a) → Near w N' A' u q := by
  generalize hc : l.map f = c at ok ⊢
  obtain ⟨fits, ok⟩ := if_true'.1 ok
  obtain ⟨hr, ok⟩ := if_true'.1 ok
  obtain ⟨d₀, ok⟩ := if_true'.1 ok
  obtain ⟨room, ok⟩ := if_true'.1 ok
  have fits := Nat.ble_eq ▸ fits
  have hr : r < w := Nat.blt_eq ▸ hr
  have d₀ : 0 < d := Nat.blt_eq ▸ d₀
  have room : N.B * d < 2 ^ w := Nat.blt_eq ▸ room
  have hw : 0 < w := Nat.lt_of_le_of_lt (Nat.zero_le _) hr
  have hA := packs_self lt
  have first (v : Nat) : (d - Syndromes.mass c) * lane w A v ≤ (d - Syndromes.mass c) * N.B := Nat.mul_le_mul_left _ (small v)
  have total : (d - Syndromes.mass c) * N.B + Syndromes.mass c * N.B = N.B * d := by rw [← Nat.add_mul, Nat.sub_add_cancel fits, Nat.mul_comm]
  obtain ⟨low, B, hB, ok⟩ := shares_sound (L := sizes w) hw hA small c (hA.mul (c := d - Syndromes.mass c) fun j _ => by have := first j; show _ < 2 ^ w; omega) first
    (by show (d - Syndromes.mass c) * N.B + 1 * (Syndromes.mass c * N.B) < 2 ^ w; omega) ok
  rw [force_true, force_true, force_true, force_true, force_true] at ok
  let sum (v : Nat) : Nat := (d - Syndromes.mass c) * lane w A v + brought (lane w A) c v
  have bound (v : Nat) : sum v ≤ N.B * d := by have := first v; have := brought_le small c v; show _ + _ ≤ _; omega
  have lanes (v : Nat) : lane w ((B >>> r) &&& rep w (2 ^ (w - r) - 1) n) v = if v < 2 ^ n then sum v / 2 ^ r else 0 := by
    rw [rep_eq]
    refine (Exact.lane_shift_mask (Nat.le_of_lt hr) _ _ v).trans ?_
    split
    · next hv => rw [show lane w B v = _ from hB v, if_pos hv]; show ((d - Syndromes.mass c) * lane w A v + 1 * brought (lane w A) c v) / _ = _; rw [Nat.one_mul]
    · rfl
  have less : ((d - Syndromes.mass c : Nat) : Rat) = (d : Rat) - Syndromes.mass c := by
    have : ((d - Syndromes.mass c + Syndromes.mass c : Nat) : Rat) = d := by rw [Nat.sub_add_cancel fits]
    rw [Rat.natCast_add] at this; grind
  have big (v : Nat) : ((sum v : Nat) : Rat) = ((d - Syndromes.mass c : Nat) : Rat) * lane w A v + rsum l fun a => ((f a).1 : Rat) * lane w A (v ^^^ (f a).2) := by
    show (((d - Syndromes.mass c) * lane w A v + brought (lane w A) c v : Nat) : Rat) = _
    rw [Rat.natCast_add, Rat.natCast_mul, brought_eq, ← hc, rsum_map]
  have two : (0 : Rat) < 2 ^ r := Rat.pow_pos (by decide)
  have factor : Notes.factor ⟨N.W * d, N.R + r, N.B * d / 2 ^ r, N.δ * d / 2 ^ r + 2⟩ * 2 ^ r = N.factor * d := by
    show ((N.W * d : Nat) : Rat) / 2 ^ (N.R + r) * 2 ^ r = N.W / 2 ^ N.R * d
    have a : (2 : Rat) ^ N.R ≠ 0 := Rat.ne_of_gt (Rat.pow_pos (by decide))
    have e : ((N.W * d : Nat) : Rat) / 2 ^ (N.R + r) * 2 ^ (N.R + r) = (N.W * d : Nat) := Rat.div_mul_cancel (Rat.ne_of_gt (Rat.pow_pos (by decide)))
    have e' : (N.W : Rat) / 2 ^ N.R * 2 ^ N.R = N.W := Rat.div_mul_cancel a
    generalize ((N.W * d : Nat) : Rat) / 2 ^ (N.R + r) = x at e ⊢
    generalize (N.W : Rat) / 2 ^ N.R = y at e' ⊢
    have : (x * 2 ^ r) * 2 ^ N.R = (y * d) * 2 ^ N.R := by
      rw [pow_add, Rat.natCast_mul, ← e'] at e; grind
    have cancel := congrArg (· * (2 ^ N.R : Rat)⁻¹) this
    simpa only [Rat.mul_assoc, Rat.mul_inv_cancel _ a, Rat.mul_one] using cancel
  refine ⟨fun a ha => low _ (hc ▸ List.mem_map_of_mem ha), _, _, ok, d₀, Nat.mul_pos pos d₀, Vec.lt_of_lanes hw fun j hj => (lanes j).trans (if_neg (Nat.not_lt.2 hj)), fun u => ?_, fun u zero zeros => ?_,
    fun u hu g G q own others is => ?_⟩
  · refine Nat.le_trans (Nat.le_of_eq (lanes u)) ?_
    split
    · exact Nat.div_le_div_right (bound u)
    · exact Nat.zero_le _
  · refine (lanes u).trans ?_
    have : sum u = 0 := by
      refine Rat.natCast_inj.1 ?_
      rw [big, zero, rsum_congr (g := fun _ => 0) fun a ha => by rw [zeros a ha]; exact Rat.mul_zero _, rsum_zero]; grind
    rw [this, Nat.zero_div, ite_self]
  · -- before the division
    have value : (sum u : Rat) ≤ N.factor * d * q ∧ N.factor * d * q ≤ sum u + d * N.δ := by
      have exact_ : N.factor * d * q = ((d - Syndromes.mass c : Nat) : Rat) * (N.factor * g) + rsum l fun a => ((f a).1 : Rat) * (N.factor * G a) := by
        rw [Rat.mul_assoc, is, less, Rat.mul_add, ← rsum_mul]
        congr 1
        · grind
        · exact rsum_congr fun a _ => by grind
      rw [exact_, big]
      constructor
      · exact add_le_add (Rat.mul_le_mul_of_nonneg_left own.1 Rat.natCast_nonneg) (rsum_le fun a ha => Rat.mul_le_mul_of_nonneg_left (others a ha).1 Rat.natCast_nonneg)
      · have one := Rat.mul_le_mul_of_nonneg_left own.2 (Rat.natCast_nonneg (a := d - Syndromes.mass c))
        have many := rsum_le (l := l) (f := fun a => ((f a).1 : Rat) * (N.factor * G a)) (g := fun a => ((f a).1 : Rat) * lane w A (u ^^^ (f a).2) + N.δ * (f a).1)
          fun a ha => by
            have := Rat.mul_le_mul_of_nonneg_left (others a ha).2 (Rat.natCast_nonneg (a := (f a).1))
            rwa [Rat.mul_add, Rat.mul_comm ((f a).1 : Rat) N.δ] at this
        have mass : rsum l (fun a => ((f a).1 : Rat)) = Syndromes.mass c := by rw [Syndromes.mass_eq, ← hc, rsum_map]
        rw [rsum_add, rsum_mul, mass] at many
        refine Rat.le_trans (add_le_add one many) ?_
        rw [less, collect]; exact Rat.le_refl
    have here := lanes u
    rw [if_pos hu] at here
    constructor
    · refine Rat.le_of_mul_le_mul_right ?_ two
      have down : ((sum u / 2 ^ r : Nat) : Rat) * 2 ^ r ≤ sum u := by exact_mod_cast Nat.div_mul_le_self (sum u) (2 ^ r)
      show _ ≤ Notes.factor ⟨N.W * d, N.R + r, N.B * d / 2 ^ r, N.δ * d / 2 ^ r + 2⟩ * q * 2 ^ r
      rw [mul_right_comm, factor]
      exact Rat.le_trans (by rw [← here]; exact Rat.le_refl) (Rat.le_trans down value.1)
    · refine Rat.le_of_mul_le_mul_right ?_ two
      show Notes.factor ⟨N.W * d, N.R + r, N.B * d / 2 ^ r, N.δ * d / 2 ^ r + 2⟩ * q * 2 ^ r ≤ _
      rw [mul_right_comm, factor]
      refine Rat.le_trans value.2 ?_
      have up : sum u + d * N.δ ≤ (sum u / 2 ^ r + (N.δ * d / 2 ^ r + 2)) * 2 ^ r := by
        have a := Nat.lt_div_mul_add (a := sum u) (Nat.two_pow_pos r)
        have b := Nat.lt_div_mul_add (a := N.δ * d) (Nat.two_pow_pos r)
        rw [Nat.add_mul, Nat.add_mul, Nat.mul_comm d]; omega
      have up : (sum u : Rat) + d * N.δ ≤ (((sum u / 2 ^ r : Nat) : Rat) + ((N.δ * d / 2 ^ r + 2 : Nat) : Rat)) * 2 ^ r := by exact_mod_cast up
      rw [← here] at up
      exact up

/-- A place of errors, as results. -/
theorem after_told {d k : Nat} (hd : 0 < d) (hk : 0 < k) (h : Nat → Nat) (c : Kind) (g : Nat → Rat) (v : Nat) :
    (d : Rat) * after (d * k) (c.map fun a => (a.1 * k, h a.2)) g v = ((d : Rat) - Syndromes.mass c) * g v + rsum c fun a => (a.1 : Rat) * g (v ^^^ h a.2) := by
  have hd' : (d : Rat) ≠ 0 := Rat.ne_of_gt (Rat.natCast_pos.2 hd)
  have hk' : (k : Rat) ≠ 0 := Rat.ne_of_gt (Rat.natCast_pos.2 hk)
  have one (a : Nat) : (d : Rat) * (((a * k : Nat) : Rat) / ((d * k : Nat) : Rat)) = a := by
    have both := Rat.mul_inv_cancel _ (Rat.ne_of_gt (Rat.mul_pos (Rat.natCast_pos.2 hd) (Rat.natCast_pos.2 hk)))
    rw [Rat.natCast_mul, Rat.natCast_mul, Rat.div_def]
    generalize ((d : Rat) * k)⁻¹ = j at both ⊢
    calc (d : Rat) * (a * k * j) = a * (d * k * j) := by grind
      _ = a := by rw [both, Rat.mul_one]
  rw [after, rsum_map, Rat.mul_add, ← rsum_mul, Syndromes.mass_eq, rsum_congr (g := fun a => (a.1 : Rat) * g (v ^^^ h a.2) - g v * a.1) fun a _ => by
    rw [← Rat.mul_assoc, one]; grind, rsum_sub', rsum_mul]
  grind

/-! ## What the table holds -/

/-- `1` if all conditions hold. -/
noncomputable def holds (T : List Test) (v : Nat) : Rat := ind (T.all (·.at_ v) = true)

/-- After the errors `S` and with the conditions `T`: the entry for `v` belongs to the probability that `T` holds, if the errors that are still to come flip `v`. -/
structure Holds (w n den : Nat) (m Z : List (List Nat)) (S : List Kind) (T : List Test) (N : Notes) (A : Nat) : Prop where
  len : m.length = n
  lt : A < 2 ^ (w * 2 ^ n)
  small : ∀ u, lane w A u ≤ N.B
  pos : 0 < N.W
  near : ∀ v, (∀ φ ∈ Z, odd φ v = false) → (lane w A (read m v) : Rat) ≤ N.factor * mean den S (holds T) v ∧ N.factor * mean den S (holds T) v ≤ lane w A (read m v) + N.δ

variable {w n den : Nat} {m Z : List (List Nat)} {S : List Kind} {T : List Test} {N : Notes} {A : Nat}

theorem Holds.start {s : Nat} (hs : s < w) (n den : Nat) : Holds w n den (List.replicate n []) [] [] [] ⟨2 ^ s, 0, 2 ^ s, 0⟩ (2 ^ s) := by
  have hw : 0 < w := Nat.lt_of_le_of_lt (Nat.zero_le _) hs
  have one (u : Nat) : lane w (2 ^ s) u = if u = 0 then 2 ^ s else 0 := by
    have := lane_single (Nat.pow_lt_pow_right (by decide) hs) 0 u
    rwa [Nat.mul_zero, Nat.shiftLeft_zero] at this
  refine ⟨List.length_replicate, Nat.lt_of_lt_of_le (Nat.pow_lt_pow_right (by decide) hs) (Nat.pow_le_pow_right (by decide) (Nat.le_mul_of_pos_right _ (Nat.two_pow_pos n))),
    fun u => ?_, Nat.two_pow_pos s, fun v _ => ?_⟩
  · rw [one]; split
    · exact Nat.le_refl _
    · exact Nat.zero_le _
  · have none : read (List.replicate n []) v = 0 := Nat.eq_of_testBit_eq fun i => by
      rw [testBit_read, Nat.zero_testBit]
      have : (List.replicate n ([] : List Nat)).getD i [] = [] := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_replicate]; split <;> rfl
      rw [this]; rfl
    have factor : Notes.factor ⟨2 ^ s, 0, 2 ^ s, 0⟩ = ((2 ^ s : Nat) : Rat) := by rw [Notes.factor, Rat.pow_zero, Rat.div_def]; grind
    rw [none, one, if_pos rfl, factor]
    have : mean den [] (holds []) v = 1 := ind_true rfl
    rw [this, Rat.mul_one]
    exact ⟨Rat.le_refl, (Rat.add_zero _).symm ▸ Rat.le_refl⟩

theorem Holds.enter (h : Holds w n den m Z S T N A) (hw : 0 < w) {i : Nat} (hi : i < n) (free : m[i]? = some []) (φ : List Nat) {K : Nat → Bool}
    (ok : turn (sizes w) n (2 ^ i) (A &&& Vec.evens w n i) K = true) : ∃ Q, K Q = true ∧ Holds w n den (m.set i φ) Z S T N ((A &&& Vec.evens w n i) + Q) := by
  have hi' : i < m.length := h.len ▸ hi
  have lanes := Vec.lane_and_evens hw hi h.lt
  have cut : A &&& Vec.evens w n i < 2 ^ (w * 2 ^ n) := Nat.lt_of_le_of_lt Nat.and_le_left h.lt
  have half := packs_self cut
  obtain ⟨Q, hQ, ok⟩ := turn_sound (L := sizes w) hw half (Nat.pow_lt_pow_right (by decide) hi) ok
  have bit (u : Nat) : (u ^^^ 2 ^ i).testBit i = !u.testBit i := by rw [Nat.testBit_xor, Nat.testBit_two_pow_self, Bool.xor_true]
  -- one of the two is zero
  have both (u : Nat) : lane w (A &&& Vec.evens w n i) u + lane w (A &&& Vec.evens w n i) (u ^^^ 2 ^ i) = lane w A (if u.testBit i then u ^^^ 2 ^ i else u) := by
    rw [lanes, lanes, bit]
    cases u.testBit i <;> simp
  have sum : Packs w (2 ^ n) ((A &&& Vec.evens w n i) + Q) fun u => lane w A (if u.testBit i then u ^^^ 2 ^ i else u) :=
    (half.add hQ fun u _ => by rw [both]; exact lane_lt ..).congr fun u _ => both u
  refine ⟨Q, ok, by rw [List.length_set, h.len], lt_of_packs hw sum, fun u => ?_, h.pos, fun v even => ?_⟩
  · rw [sum u]; split
    · exact h.small _
    · exact Nat.zero_le _
  · have old : odd (m.getD i []) v = false := by rw [List.getD_eq_getElem?_getD, free]; rfl
    have same : (if (read (m.set i φ) v).testBit i then read (m.set i φ) v ^^^ 2 ^ i else read (m.set i φ) v) = read m v := Nat.eq_of_testBit_eq fun j => by
      have own := testBit_read m v i
      rw [old] at own
      rw [read_set hi', if_pos rfl]
      by_cases e : j = i
      · subst e
        cases o : odd φ v
        · rw [if_neg (by decide), read_set hi', if_pos rfl, o, own]
        · rw [if_pos rfl, bit, read_set hi', if_pos rfl, o, own]; rfl
      · split
        · rw [Nat.testBit_xor, read_set hi', if_neg e, Nat.testBit_two_pow_of_ne (Ne.symm e), Bool.xor_false]
        · rw [read_set hi', if_neg e]
    have in_ := read_lt (m.set i φ) v
    rw [List.length_set, h.len] at in_
    have here := sum (read (m.set i φ) v)
    rw [if_pos in_] at here
    replace here := here.trans (congrArg (lane w A) same)
    show (lane w ((A &&& Vec.evens w n i) + Q) _ : Rat) ≤ _ ∧ _ ≤ (lane w ((A &&& Vec.evens w n i) + Q) _ : Rat) + _
    rw [here]
    exact h.near v even

theorem Holds.leave (h : Holds w n den m Z S T N A) (hw : 0 < w) {i : Nat} (hi : i < n) {φ : List Nat} (is : m[i]? = some φ) :
    Holds w n den (m.set i []) (φ :: Z) S T N (A &&& Vec.evens w n i) := by
  have lanes := Vec.lane_and_evens hw hi h.lt
  refine ⟨by rw [List.length_set, h.len], Nat.lt_of_le_of_lt Nat.and_le_left h.lt, fun u => ?_, h.pos, fun v even => ?_⟩
  · rw [lanes]; split
    · exact Nat.zero_le _
    · exact h.small u
  · have old : odd (m.getD i []) v = false := by rw [List.getD_eq_getElem?_getD, is]; exact even φ List.mem_cons_self
    rw [read_even (h.len ▸ hi) old rfl, lanes, testBit_read, old, if_neg (by decide)]
    exact h.near v fun ψ hψ => even ψ (List.mem_cons_of_mem _ hψ)

theorem Holds.times (h : Holds w n den m Z S T N A) (hw : 0 < w) {t : Test} {g : List Nat → List Nat} (known : ∀ φ ∈ t.sets, given m g φ = true) (later : ∀ φ ∈ t.sets, ∀ c ∈ S, ∀ a ∈ c, odd φ a.2 = false) :
    Holds w n den m Z S (t :: T) N (A &&& (2 ^ w - 1) * t.mask w n g) := by
  have lanes (j : Nat) : lane w (A &&& (2 ^ w - 1) * t.mask w n g) j = if j < 2 ^ n then if t.on g j then lane w A j else 0 else 0 :=
    ((packs_self h.lt).keep (t.mask_sound hw h.len known) (fun u _ => by cases t.on g u <;> decide) j).trans (by dsimp only; cases t.on g j <;> simp)
  -- the errors that were seen do not change the condition
  have still (u : Test) (even : ∀ φ ∈ u.sets, ∀ c ∈ S, ∀ a ∈ c, odd φ a.2 = false) : ∀ c ∈ S, ∀ a ∈ c, ∀ v, u.at_ (v ^^^ a.2) = u.at_ v := by
    intro c hc a ha v
    induction u with
    | bit φ => rw [Test.at_, Test.at_, odd_xor', even φ List.mem_cons_self c hc a ha, Bool.xor_false]
    | not x ih => rw [Test.at_, Test.at_, ih even]
    | and x y hx hy | xor x y hx hy =>
      rw [Test.at_, Test.at_, hx fun φ h => even φ (List.mem_append_left _ h), hy fun φ h => even φ (List.mem_append_right _ h)]
  have out (S : List Kind) (same : ∀ c ∈ S, ∀ a ∈ c, ∀ v, t.at_ (v ^^^ a.2) = t.at_ v) (v : Nat) :
      mean den S (holds (t :: T)) v = if t.at_ v then mean den S (holds T) v else 0 := by
    induction S generalizing v with
    | nil =>
      show ind _ = if _ then ind _ else 0
      rw [List.all_cons]
      cases t.at_ v
      · exact ind_false (by rw [Bool.false_and]; decide)
      · rfl
    | cons c S ih =>
      have ih := ih fun c hc => same c (List.mem_cons_of_mem _ hc)
      show after den c _ v = if _ then after den c _ v else 0
      rw [after, after, ih, rsum_congr (g := fun a => if t.at_ v then (a.1 : Rat) / den * (mean den S (holds T) (v ^^^ a.2) - mean den S (holds T) v) else 0) fun a ha => by
        rw [ih, same c List.mem_cons_self a ha]
        cases t.at_ v
        · show _ * ((0 : Rat) - 0) = 0; rw [Rat.sub_self, Rat.mul_zero]
        · rfl]
      cases t.at_ v
      · show (0 : Rat) + rsum c (fun _ => 0) = 0; rw [rsum_zero, Rat.add_zero]
      · rfl
  refine ⟨h.len, Nat.lt_of_le_of_lt Nat.and_le_left h.lt, fun u => ?_, h.pos, fun v even => ?_⟩
  · rw [lanes u]; split
    · split
      · exact h.small u
      · exact Nat.zero_le _
    · exact Nat.zero_le _
  · have hv := read_lt m v
    rw [h.len] at hv
    rw [lanes, if_pos hv, t.on_read known, out S (still t later)]
    cases t.at_ v
    · refine ⟨?_, ?_⟩ <;> simp only [Bool.false_eq_true, if_false, Rat.mul_zero]
      · exact Rat.le_refl
      · exact Rat.add_nonneg Rat.natCast_nonneg Rat.natCast_nonneg
    · exact h.near v even

theorem Holds.errors (h : Holds w n den m Z S T N A) {d k r : Nat} {c : Kind} (is : d * k = den) (den₀ : 0 < den)
    (even : ∀ a ∈ c, ∀ φ ∈ Z, odd φ a.2 = false) {K : Notes → Nat → Bool} (ok : blend w n d r (c.map fun a => (a.1, read m a.2)) N A K = true) :
    ∃ N' A', K N' A' = true ∧ Holds w n den m Z (full k c :: S) T N' A' := by
  subst is
  have k₀ : 0 < k := Nat.pos_of_ne_zero fun e => by rw [e, Nat.mul_zero] at den₀; exact absurd den₀ (Nat.lt_irrefl 0)
  obtain ⟨low, N', A', ok, d₀, pos, lt, small, -, near⟩ := blend_sound h.lt h.small h.pos ok
  refine ⟨N', A', ok, h.len, lt, small, pos, fun v hv => ?_⟩
  have hu := read_lt m v
  rw [h.len] at hu
  have mass : ((Syndromes.mass (c.map fun a => (a.1, read m a.2)) : Nat) : Rat) = Syndromes.mass c := by rw [mass_eq, mass_eq, rsum_map]
  refine near (read m v) hu (mean (d * k) S (holds T) v) (fun a => mean (d * k) S (holds T) (v ^^^ a.2)) _ (h.near v hv) (fun a ha => ?_) ?_
  · show Near _ _ _ (read m v ^^^ read m a.2) _
    rw [← read_xor]
    exact h.near _ fun φ hφ => by rw [odd_xor', hv φ hφ, even a ha φ hφ]; rfl
  · rw [mass]; exact after_told d₀ k₀ id c _ _

/-- **The steps compute the table.** -/
theorem table_sound (den₀ : 0 < den) (hw : 0 < w) {l : List Step} {R : List Kind × List Test} (h : Holds w n den m Z S T N A) (known : plan den l m Z S T = some R)
    {K : Notes → Nat → Bool} (ok : table w n l m N A K = true) :
    ∃ m' Z' N' A', Holds w n den m' Z' R.1 R.2 N' A' ∧ (∀ φ ∈ Z', odd φ 0 = false) ∧ K N' A' = true := by
  induction l generalizing m Z S T N A R with
  | nil => obtain rfl := Option.some.inj known; exact ⟨m, Z, N, A, h, fun φ _ => odd_zero φ, ok⟩
  | cons s l ih =>
    change step w n s m N A (fun m N A => table w n l m N A K) = true at ok
    cases s with
    | enter i φ =>
      rw [plan] at known
      split at known
      · next free =>
        obtain ⟨hi, ok⟩ := if_true'.1 ok
        obtain ⟨Q, ok, h⟩ := h.enter hw (Nat.blt_eq ▸ hi) free φ (force_true.1 ok)
        exact ih h known (force_true.1 ok)
      · cases known
    | leave i =>
      rw [plan] at known
      split at known
      · next φ is =>
        obtain ⟨hi, ok⟩ := if_true'.1 ok
        exact ih (h.leave hw (Nat.blt_eq ▸ hi) is) known (force_true.1 ok)
      · cases known
    | errors d k r c =>
      rw [plan] at known
      split at known
      · next e =>
        have ok := (looks_eq m c _).symm.trans ok
        obtain ⟨N', A', ok, h⟩ := h.errors e.1 den₀ (fun a ha φ hφ => by simpa using List.all_eq_true.1 (List.all_eq_true.1 e.2 a ha) φ hφ) ok
        exact ih h known ok
      · cases known
    | times t how =>
      rw [plan] at known
      split at known
      · next e =>
        have e := List.all_eq_true.1 e
        refine ih (h.times hw (t := t) (fun φ hφ => ?_) fun φ hφ c hc a ha => ?_) known (force_true.1 ok)
        · have := e φ hφ
          rw [Bool.and_eq_true] at this
          exact this.1
        · have := e φ hφ
          rw [Bool.and_eq_true] at this
          simpa using List.all_eq_true.1 (List.all_eq_true.1 this.2 c hc) a ha
      · cases known

/-! ## The probability of the event -/

/-- **The check.**  `low` and `high` have the denominator `unit`.  The numbers of the observables come after those of the detectors. -/
noncomputable def ok (w n s : Nat) (C : Circuit) (steps : List Step) (T : List Test) (low high unit : Nat) : Bool :=
  Nat.blt s w &&! Nat.blt 0 C.den &&! Nat.blt 0 unit &&!
    force (Nat.add C.detectors.length C.observables.length) fun q => pass q C.turns C.ops fun _ _ S =>
      Option.rec (motive := fun _ => Bool) false (fun R => (S.filter fun c => !c.isEmpty).isPerm R.1 &&! R.2.isPerm T &&!
        force (Nat.pow 2 s) fun o => table w n steps (List.replicate n []) ⟨o, 0, o, 0⟩ o fun N A => force (lane w A 0) fun y => force (Nat.mul (Nat.pow 2 N.R) unit) fun u =>
          Nat.ble (Nat.mul low N.W) (Nat.mul y u) &&! Nat.ble (Nat.mul (Nat.add y N.δ) u) (Nat.mul high N.W))
        (plan C.den steps (List.replicate n []) [] [] [])

/-- How likely it is that all conditions hold.  The results are the detectors that fire, and then the observables that are flipped. -/
noncomputable def chance (C : Circuit) (T : List Test) : Rat := C.expect fun s l => ind (T.all (·.at_ (s + 2 ^ C.detectors.length * l)) = true)

/-- Two ends for this probability. -/
structure Within (C : Circuit) (T : List Test) (low high : Rat) : Prop where
  low : low ≤ chance C T
  high : chance C T ≤ high

/-- **From the check to the probability.** -/
theorem ok_sound {w n s : Nat} {C : Circuit} {steps : List Step} {T : List Test} {low high unit : Nat} (h : ok w n s C steps T low high unit = true) :
    Within C T (low / unit) (high / unit) := by
  obtain ⟨hs, h⟩ := if_true'.1 h
  obtain ⟨den₀, h⟩ := if_true'.1 h
  obtain ⟨unit₀, h⟩ := if_true'.1 h
  have hs : s < w := Nat.blt_eq ▸ hs
  have den₀ : 0 < C.den := Nat.blt_eq ▸ den₀
  have unit₀ : (0 : Rat) < unit := Rat.natCast_pos.2 (Nat.blt_eq ▸ unit₀)
  obtain ⟨_, _, S, law, h⟩ := C.expect_mean (force_true.1 h)
  revert h
  cases known : plan C.den steps (List.replicate n []) [] [] [] with
  | none => intro h; cases h
  | some R =>
  intro h
  obtain ⟨perm, h⟩ := if_true'.1 h
  obtain ⟨same, last⟩ := if_true'.1 h
  obtain ⟨m, Z, N, A, holds, even, h⟩ := table_sound den₀ (Nat.lt_of_le_of_lt (Nat.zero_le _) hs) (.start hs n C.den) known (force_true.1 last)
  rw [force_true, force_true] at h
  obtain ⟨h₁, h₂⟩ := if_true'.1 h
  have h₁ : low * N.W ≤ lane w A 0 * (2 ^ N.R * unit) := Nat.ble_eq ▸ h₁
  have h₂ : (lane w A 0 + N.δ) * (2 ^ N.R * unit) ≤ high * N.W := Nat.ble_eq ▸ h₂
  have value : chance C T = mean C.den R.1 (Factors.holds R.2) 0 := by
    rw [chance, law, ← mean_filter, mean_perm _ (List.isPerm_iff.1 perm)]
    congr 1; funext v
    rw [Nat.mod_add_div, ← (List.isPerm_iff.1 same).all_eq]; rfl
  obtain ⟨a, b⟩ := holds.near 0 even
  rw [read_zero, ← value] at a b
  suffices ∀ q : Rat, (lane w A 0 : Rat) ≤ N.factor * q → N.factor * q ≤ lane w A 0 + N.δ → (low : Rat) / unit ≤ q ∧ q ≤ (high : Rat) / unit from ⟨(this _ a b).1, (this _ a b).2⟩
  clear a b value
  intro q a b
  have T₀ : (0 : Rat) < 2 ^ N.R := Rat.pow_pos (by decide)
  have W₀ : (0 : Rat) < N.W := Rat.natCast_pos.2 holds.pos
  have is : N.factor * 2 ^ N.R = N.W := Rat.div_mul_cancel (Rat.ne_of_gt T₀)
  have h₁ : (low : Rat) * N.W ≤ lane w A 0 * (2 ^ N.R * unit) := by exact_mod_cast h₁
  have h₂ : ((lane w A 0 : Rat) + N.δ) * (2 ^ N.R * unit) ≤ high * N.W := by exact_mod_cast h₂
  have T₁ : (0 : Rat) ≤ 2 ^ N.R * unit := Rat.le_of_lt (Rat.mul_pos T₀ unit₀)
  have a := Rat.mul_le_mul_of_nonneg_right a T₁
  have b := Rat.mul_le_mul_of_nonneg_right b T₁
  have mid : N.factor * q * (2 ^ N.R * unit) = q * unit * N.W := by rw [← is]; grind
  rw [mid] at a b
  have frac (x : Rat) : x / unit * unit = x := Rat.div_mul_cancel (Rat.ne_of_gt unit₀)
  constructor
  · refine Rat.le_of_mul_le_mul_right ?_ unit₀
    rw [frac]; exact Rat.le_of_mul_le_mul_right (Rat.le_trans h₁ a) W₀
  · refine Rat.le_of_mul_le_mul_right ?_ unit₀
    rw [frac]; exact Rat.le_of_mul_le_mul_right (Rat.le_trans b h₂) W₀

/-- All of these conditions as one. -/
def Test.every : List Test → Test
  | [] => .not (.bit [])
  | [a] => a
  | a :: b :: l => .and a (every (b :: l))

theorem Test.every_at (B : List Test) (v : Nat) : (Test.every B).at_ v = B.all (·.at_ v) := by
  induction B with
  | nil => rfl
  | cons a l ih =>
    cases l with
    | nil => rw [every, List.all_cons, List.all_nil, Bool.and_true]
    | cons b l => show (a.at_ v && (every (b :: l)).at_ v) = _; rw [ih]; rfl

/-- H-minus: `T` without the cases in which all conditions in `B` hold, too. -/
theorem Within.minus {C : Circuit} {T B : List Test} {a b c d : Rat} (all : Within C T a b) (some : Within C (T ++ B) c d) :
    Within C (T ++ [.not (.every B)]) (a - d) (b - c) := by
  have one (b : Bool) : ind (b = true) = if b then 1 else 0 := by
    cases b
    · exact ind_false nofun
    · exact ind_true rfl
  have sum : chance C (T ++ [.not (.every B)]) + chance C (T ++ B) = chance C T := by
    refine (congrFun (outcome_add C.den _ _ C.ops) PauliFrame.none).symm.trans ?_
    show outcome _ _ _ _ = outcome _ _ _ _
    congr 1; funext s
    show ind _ + ind _ = ind _
    simp only [List.all_append, List.all_cons, List.all_nil, Bool.and_true, Test.at_, Test.every_at]
    generalize T.all _ = x
    generalize B.all _ = y
    rw [one, one, one]
    cases x <;> cases y <;> simp <;> grind
  have h₁ := all.low; have h₂ := all.high; have h₃ := some.low; have h₄ := some.high
  constructor <;> grind
end Factors
end LerProof
