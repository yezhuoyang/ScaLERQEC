import LogicalQ.DecisionNumbers
import LogicalQ.DecisionLines
import LogicalQ.Experiment
import LogicalQ.OpsFast
/-!
# The mean of a counter for a program with any decisions

`Counted.Mean` is the assertion `{ start } rounds ← c ∥ noise { 𝔼[ rounds ] ⋈ q }`.  The program is `c`, and `R` is the same one with its noise.  The mean is a sum over the parts after a decision
(`Deciding.H_visits`): what a part adds to the counter, times the probability that a run comes to it.  Such a probability is that of some conditions on the results of a circuit without decisions, and the
kernel adds it up (`LerProof.Factors`).  The part *What has to be read* is short, the rest is proved.
-/
set_option linter.dupNamespace false

namespace LogicalQ
open Noise (Deciding Setting Values Sign Straight Start allOps)
open ScalerCore.Clifford (Op)

/-! ## What has to be read -/

/-- `|0⟩` and then H is the operation `|+⟩`. -/
def Way.joined : Way → Way
  | .ends ops k => .ends (LogicalQ.joined ops) k
  | .decide ops k e yes no => .decide (LogicalQ.joined ops) k e yes.joined no.joined

/-- **`R` is the program `c`**, with time steps and noise, where a preparation of `|+⟩` is one operation.  At the beginning `z` values are known. -/
def Counted.Runs {n : ℕ} (c : Counted n) (z : ℕ) (R : Deciding) : Prop := ∃ w, c.way z [] 0 (fun _ _ => some (.ends [] 0)) = some w ∧ w.joined.Same n R

/-- **`{ start } rounds ← c ∥ noise { 𝔼[ rounds ] ⋈ q }`**.  `range` says for which numbers and sets the statement is, and the noise model has to allow them, too.
A line of `R` can be `ideal`, without noise: then `R` says so, and whoever prints this has to say it. -/
structure Counted.Mean {n : ℕ} (c : Counted n) (S : Setting) (R : Deciding) (range : Values → Prop) (s : Sign) (q : Values → ℝ) : Prop where
  qubits : S.qubits = n
  resting : S.resting = List.range n
  program : c.Runs S.start.length R
  mean : ∀ V, S.noise.InRange V → range V → ∀ ψ, S.start.Of S.qubits ψ → s.Holds (R.expect S.noise V S.resting S.qubits S.start ψ R.counter) (q V)

/-! ## Conditions on bits -/
namespace Noise
open ScalerCore ScalerCore.Clifford
open LerProof (Factors.Test Factors.Within)

/-- The part with these lines. -/
def Straight.of (circuit : List Noisy) (adds : ℕ := 0) (h : (steps ((clean circuit).map fun _ => []) (clean circuit)).isSome = true := by decide +kernel) : Straight :=
  ⟨(clean circuit).map fun _ => [], circuit, (steps ((clean circuit).map fun _ => []) (clean circuit)).get h, adds, (Option.some_get h).symm⟩

/-- Whether a condition holds, if `f j` is the bit number `j`. -/
def holdsFor (f : ℕ → Bool) : Factors.Test → Bool
  | .bit φ => xorOf φ f
  | .not a => !holdsFor f a
  | .and a b => holdsFor f a && holdsFor f b
  | .xor a b => holdsFor f a ^^ holdsFor f b

theorem all_same {α : Type} {l : List α} {f g : α → Bool} (h : ∀ a ∈ l, f a = g a) : l.all f = l.all g := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.all_cons, List.all_cons, h a (by simp), ih fun b hb => h b (by simp [hb])]

theorem at_eq (v : ℕ) (a : Factors.Test) : a.at_ v = holdsFor v.testBit a := by
  induction a with
  | bit φ => rfl
  | not a ih => simp only [Factors.Test.at_, holdsFor, ih]
  | and a b ih ih' => simp only [Factors.Test.at_, holdsFor, ih, ih']
  | xor a b ih ih' => simp only [Factors.Test.at_, holdsFor, ih, ih']

theorem holdsFor_congr {f g : ℕ → Bool} {a : Factors.Test} (h : ∀ φ ∈ a.sets, ∀ j ∈ φ, f j = g j) : holdsFor f a = holdsFor g a := by
  induction a with
  | bit φ => exact xorOf_congr (h φ (by simp [Factors.Test.sets]))
  | not a ih => simp only [holdsFor, ih h]
  | and a b ih ih' => simp only [Factors.Test.sets, List.mem_append] at h; simp only [holdsFor, ih fun φ hφ => h φ (.inl hφ), ih' fun φ hφ => h φ (.inr hφ)]
  | xor a b ih ih' => simp only [Factors.Test.sets, List.mem_append] at h; simp only [holdsFor, ih fun φ hφ => h φ (.inl hφ), ih' fun φ hφ => h φ (.inr hφ)]

/-- All conditions hold, where bit `j` of the table is the XOR of the results in `bits[j]`. -/
def allFor (bits : List (List ℕ)) (tests : List Factors.Test) (r : ℕ → Bool) : Bool := tests.all (holdsFor fun j => xorOf (bits.getD j []) r)

/-- The conditions are about these bits only. -/
def within (D : ℕ) (tests : List Factors.Test) : Bool := tests.all fun a => a.sets.all fun φ => φ.all fun j => Nat.blt j D

theorem tells_all {A : Asked} {tests : List Factors.Test} (small : within A.bits.length tests = true) (r : ℕ → Bool) (v : List Bool) :
    A.tells (allHold A.bits.length tests) r v ↔ allFor A.bits tests r = true := by
  unfold Asked.tells allHold allFor
  refine (congrArg (· = true) ?_).to_iff
  refine all_same fun a ha => ?_
  rw [at_eq]
  refine holdsFor_congr fun φ hφ j hj => ?_
  have hj : j < A.bits.length := by simpa using List.all_eq_true.1 (List.all_eq_true.1 (List.all_eq_true.1 small a ha) φ hφ) j hj
  have lt : A.word r < 2 ^ A.bits.length := Nat.ofBits_lt_two_pow _
  rw [Nat.add_comm, Nat.testBit_two_pow_mul_add _ lt, if_pos hj, Asked.word, Nat.testBit_ofBits, dif_pos hj]
  simp [List.getD_eq_getElem?_getD, hj]

/-- Two tables with the same errors: the conditions are about bits that both have. -/
def sameBits (C C' : LerProof.Circuit) (tests : List Factors.Test) : Bool :=
  C.den = C'.den && C.ops = C'.ops && tests.all fun a => a.sets.all fun φ => φ.all fun j => (C.detectors ++ C.observables)[j]? = (C'.detectors ++ C'.observables)[j]?

theorem parities_both (m : ℕ → Bool) (L L' : List (List ℕ)) (j : ℕ) :
    (LerProof.parities m L + 2 ^ L.length * LerProof.parities m L').testBit j = ((L ++ L')[j]?.elim false fun l => l.foldr (fun i b => m i ^^ b) false) := by
  have lt : LerProof.parities m L < 2 ^ L.length := by
    refine Nat.lt_pow_two_of_testBit _ fun i hi => ?_
    rw [parities_bit, List.getElem?_eq_none hi]; rfl
  rw [Nat.add_comm, Nat.testBit_two_pow_mul_add _ lt]
  split_ifs with h
  · rw [parities_bit, List.getElem?_append_left h]
  · rw [parities_bit, List.getElem?_append_right (not_lt.1 h)]

theorem within_same {C C' : LerProof.Circuit} {tests : List Factors.Test} {low high : ℚ} (h : sameBits C C' tests = true) (w : Factors.Within C tests low high) : Factors.Within C' tests low high := by
  simp only [sameBits, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at h
  obtain ⟨⟨den, ops⟩, same⟩ := h
  have e : LerProof.Factors.chance C tests = LerProof.Factors.chance C' tests := by
    unfold LerProof.Factors.chance LerProof.Circuit.expect
    rw [den, ops]
    congr 1
    funext s
    have : (tests.all fun a => a.at_ (LerProof.parities s.m C.detectors + 2 ^ C.detectors.length * LerProof.parities s.m C.observables)) =
        tests.all fun a => a.at_ (LerProof.parities s.m C'.detectors + 2 ^ C'.detectors.length * LerProof.parities s.m C'.observables) := by
      refine all_same fun a ha => ?_
      rw [at_eq, at_eq]
      refine holdsFor_congr fun φ hφ j hj => ?_
      rw [parities_both, parities_both, same a ha φ hφ j hj]
    exact congrArg (fun b => LerProof.ind (b = true)) this
  exact ⟨e ▸ w.low, e ▸ w.high⟩

/-! ## The mean -/

/-- What is known of a part beside its noise, by the kernel: the noise is that of the model, its errors are those of the table, and the bits are 0 without errors. -/
structure Straight.Table (a : Straight) (S : Setting) (data : Data) (start : SignSums) (A : Asked) (names : Terms) (L m α β den : ℕ) (C : LerProof.Circuit) : Prop where
  begins : start.at 0 [] = S.start
  noise : S.noise.fits data S.resting a.circuit = true
  same : A.sameAs S.qubits (start.at 0 []) a.given a.circuit [] names L m α β den C = true
  known : A.known start a.does [] = true

/-- **H-sum** for a way through the program: the ends of the kernel are ends for the probability that a run takes it. -/
theorem Straight.Table.chance {a : Straight} {S : Setting} {data : Data} {start : SignSums} {A : Asked} {names : Terms} {L m α β den : ℕ} {C C' : LerProof.Circuit} (T : a.Table S data start A names L m α β den C)
    {V : Values} (hV : data.Fits V) {t : ℝ} (hn : names.Right (S.noise.values V) t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) {tests : List Factors.Test} {low high : ℚ}
    (w : Factors.Within C' tests low high) (bits : sameBits C' C tests = true) (small : within A.bits.length tests = true) {e : (ℕ → Bool) → Bool} (is : ∀ r, e r = allFor A.bits tests r)
    {ψ : Clifford.State} (hψ : S.start.Of S.qubits ψ) :
    low ≤ (Deciding.ends a).chance S.noise V S.resting S.qubits S.start ψ [] (fun r _ => e r = true) ∧ (Deciding.ends a).chance S.noise V S.resting S.qubits S.start ψ [] (fun r _ => e r = true) ≤ high := by
  have both := Model.ends_within (Model.fits_right T.noise) T.same (fun c hc => by obtain rfl := Option.some.inj ((a.is).symm.trans hc); exact T.known) hV hn h0 h1 unit (within_same bits w)
  rw [T.begins] at both
  obtain ⟨⟨c, hc, -, lower⟩, c', hc', -, upper⟩ := both
  obtain rfl := Option.some.inj ((a.is).symm.trans hc)
  obtain rfl := Option.some.inj ((a.is).symm.trans hc')
  have event : (fun r (_ : List Bool) => e r = true) = A.tells (allHold A.bits.length tests) := by funext r v; exact propext ((is r ▸ (tells_all small r v)).symm)
  rw [Deciding.chance_ends (by simp) _ [], event]
  exact ⟨lower ψ hψ [], upper ψ hψ []⟩

/-! ## Decisions as conditions on bits, which the kernel can compare -/

namespace Conditions
/-- With `i` in front of an ordered list.  Two that are equal are 0 together. -/
def insert (i : ℕ) : List ℕ → List ℕ
  | [] => [i]
  | j :: l => if i = j then l else if i < j then i :: j :: l else j :: insert i l

theorem insert_xorOf (i : ℕ) (l : List ℕ) (r : ℕ → Bool) : xorOf (insert i l) r = (r i ^^ xorOf l r) := by
  induction l with
  | nil => rfl
  | cons j l ih =>
    unfold insert
    split_ifs with h
    · subst h; simp [xorOf]
    · rfl
    · simp only [xorOf, List.foldr_cons] at ih ⊢; rw [ih]; exact Bool.xor_left_comm ..

def ordered (φ : List ℕ) : List ℕ := φ.foldr insert []
theorem ordered_xorOf (φ : List ℕ) (r : ℕ → Bool) : xorOf (ordered φ) r = xorOf φ r := by
  induction φ with
  | nil => rfl
  | cons i φ ih => rw [ordered, List.foldr_cons, insert_xorOf]; exact congrArg (r i ^^ ·) ih

def notOf : Factors.Test → Factors.Test
  | .not a => a
  | a => .not a
def xorOfBits : Factors.Test → Factors.Test → Factors.Test
  | .bit φ, .bit χ => .bit (φ ++ χ)
  | a, b => .xor a b
def andOf : Factors.Test → Factors.Test → Factors.Test
  | .and a b, c => .and a (andOf b c)
  | a, c => .and a c

/-- The same condition: sums of bits as one sum, no double negation, and `∧` from left to right -/
def plainly : Factors.Test → Factors.Test
  | .bit φ => .bit φ
  | .not a => notOf (plainly a)
  | .and a b => andOf (plainly a) (plainly b)
  | .xor a b => xorOfBits (plainly a) (plainly b)

variable (r : ℕ → Bool)
theorem notOf_holds (a : Factors.Test) : holdsFor r (notOf a) = !holdsFor r a := by cases a <;> simp [notOf, holdsFor]
theorem xorOfBits_holds (a b : Factors.Test) : holdsFor r (xorOfBits a b) = (holdsFor r a ^^ holdsFor r b) := by cases a <;> cases b <;> simp [xorOfBits, holdsFor, xorOf_append]
theorem andOf_holds (a b : Factors.Test) : holdsFor r (andOf a b) = (holdsFor r a && holdsFor r b) := by
  induction a with
  | and a c _ ih => simp only [andOf, holdsFor, ih, Bool.and_assoc]
  | _ => rfl
theorem plainly_holds (a : Factors.Test) : holdsFor r (plainly a) = holdsFor r a := by
  induction a with
  | bit φ => rfl
  | not a ih => rw [plainly, notOf_holds, ih]; rfl
  | and a b ih ih' => rw [plainly, andOf_holds, ih, ih']; rfl
  | xor a b ih ih' => rw [plainly, xorOfBits_holds, ih, ih']; rfl

/-- The same conditions, about the same sums -/
def alike : Factors.Test → Factors.Test → Bool
  | .bit φ, .bit χ => ordered φ = ordered χ
  | .not a, .not b => alike a b
  | .and a b, .and c d | .xor a b, .xor c d => alike a c && alike b d
  | _, _ => false
theorem alike_holds {a b : Factors.Test} (h : alike a b = true) : holdsFor r a = holdsFor r b := by
  induction a generalizing b with
  | bit φ => cases b <;> simp only [alike, decide_eq_true_eq, Bool.false_eq_true] at h
             rw [holdsFor, holdsFor, ← ordered_xorOf φ, h, ordered_xorOf]
  | not a ih => cases b <;> simp only [alike, Bool.false_eq_true] at h
                rw [holdsFor, holdsFor, ih h]
  | and a a' ih ih' => cases b <;> simp only [alike, Bool.and_eq_true, Bool.false_eq_true] at h
                       rw [holdsFor, holdsFor, ih h.1, ih' h.2]
  | xor a a' ih ih' => cases b <;> simp only [alike, Bool.and_eq_true, Bool.false_eq_true] at h
                       rw [holdsFor, holdsFor, ih h.1, ih' h.2]

/-- All of them -/
def every : List Factors.Test → Factors.Test
  | [] => .not (.bit [])
  | [a] => a
  | a :: b :: l => .and a (every (b :: l))
theorem every_holds (l : List Factors.Test) : holdsFor r (every l) = l.all (holdsFor r) := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    cases l with
    | nil => simp [every]
    | cons b l => rw [every, holdsFor, ih, List.all_cons (a := a)]

/-- A condition on bits as one on the results, where bit `j` is the sum of `bits[j]` -/
def onResults (bits : List (List ℕ)) : Factors.Test → Factors.Test
  | .bit φ => .bit (φ.flatMap fun j => bits.getD j [])
  | .not a => .not (onResults bits a)
  | .and a b => .and (onResults bits a) (onResults bits b)
  | .xor a b => .xor (onResults bits a) (onResults bits b)
theorem onResults_holds (bits : List (List ℕ)) (a : Factors.Test) : holdsFor r (onResults bits a) = holdsFor (fun j => xorOf (bits.getD j []) r) a := by
  induction a with
  | bit φ =>
    simp only [onResults, holdsFor]
    induction φ with
    | nil => rfl
    | cons j φ ih => rw [List.flatMap_cons, xorOf_append, ih]; rfl
  | not a ih => simp only [onResults, holdsFor, ih]
  | and a b ih ih' => simp only [onResults, holdsFor, ih, ih']
  | xor a b ih ih' => simp only [onResults, holdsFor, ih, ih']

/-- The condition of a program is `tests`, for these bits. -/
def reads (e : Factors.Test) (bits : List (List ℕ)) (tests : List Factors.Test) : Bool := alike (plainly e) (plainly (onResults bits (every tests)))
theorem reads_right {e : Factors.Test} {bits : List (List ℕ)} {tests : List Factors.Test} (h : reads e bits tests = true) : holdsFor r e = allFor bits tests r := by
  rw [← plainly_holds, alike_holds r h, plainly_holds, onResults_holds, every_holds]; rfl
end Conditions
end Noise

/-! ## A program as a tree with conditions that can be compared -/
open Noise (holdsFor)
open LerProof (Factors.Test)

def sumTest (z m : ℕ) : List Result → Option Factors.Test
  | [] => some (.bit [])
  | r :: s => if m.testBit s.length then (sumTest z m s).bind fun f => match r with
      | .value b => some (if b then .not f else f)
      | .number i => some (.xor (.bit [z + i]) f)
      | .hidden => none
    else sumTest z m s

theorem sumTest_about (z m : ℕ) (s : List Result) : aboutSum z m s = (sumTest z m s).map fun T r => holdsFor r T := by
  induction s with
  | nil => rfl
  | cons r s ih =>
    unfold aboutSum sumTest
    split_ifs
    · rw [ih]
      cases sumTest z m s with
      | none => rfl
      | some f => cases r with
        | value b => cases b <;> simp [holdsFor]
        | number i => simp [holdsFor, Noise.xorOf]
        | hidden => rfl
    · exact ih

/-- What a condition says about the results -/
def Cond.test (z : ℕ) (s : List Result) : Cond → Option Factors.Test
  | .sum m => sumTest z m s
  | .back k => match s[k]? with
    | some (.value b) => some (if b then .not (.bit []) else .bit [])
    | some (.number i) => some (.bit [z + i])
    | _ => none
  | .not e => (e.test z s).map .not
  | .and e f => (e.test z s).bind fun a => (f.test z s).map fun b => .and a b
  | .or e f => (e.test z s).bind fun a => (f.test z s).map fun b => .not (.and (.not a) (.not b))
  | .xor e f => (e.test z s).bind fun a => (f.test z s).map fun b => .xor a b

theorem Cond.test_about (z : ℕ) (s : List Result) (e : Cond) : e.about z s = (e.test z s).map fun T r => holdsFor r T := by
  induction e with
  | sum m => exact sumTest_about z m s
  | back k =>
    unfold Cond.about Cond.test
    cases s[k]? with
    | none => rfl
    | some x => cases x with
      | value b => cases b <;> simp [holdsFor, Noise.xorOf]
      | number i => simp [holdsFor, Noise.xorOf]
      | hidden => rfl
  | not e ih => simp only [Cond.about, Cond.test, ih, Option.map_map]; rfl
  | and e f ih ih' => simp only [Cond.about, Cond.test, ih, ih']; cases e.test z s <;> cases f.test z s <;> rfl
  | or e f ih ih' => simp only [Cond.about, Cond.test, ih, ih']; cases e.test z s <;> cases f.test z s <;> simp [holdsFor]
  | xor e f ih ih' => simp only [Cond.about, Cond.test, ih, ih']; cases e.test z s <;> cases f.test z s <;> rfl

/-- `Way`, with conditions that can be compared -/
inductive Ways
  | ends (ops : List Op) (adds : ℕ)
  | decide (ops : List Op) (adds : ℕ) (e : Factors.Test) (yes no : Ways)
def Ways.way : Ways → Way
  | .ends l k => .ends l k
  | .decide l k e yes no => .decide l k (fun r => holdsFor r e) yes.way no.way
def Ways.after (ops : List Op) (adds : ℕ) : Ways → Ways
  | .ends l k => .ends (ops ++ l) (adds + k)
  | .decide l k e yes no => .decide (ops ++ l) (adds + k) e yes no
theorem Ways.after_way (ops : List Op) (adds : ℕ) (t : Ways) : (t.after ops adds).way = t.way.after ops adds := by cases t <;> rfl

/-- `Counted.way`, with conditions that can be compared -/
def Counted.tree {n : ℕ} (z : ℕ) : Counted n → List Result → ℕ → (List Result → ℕ → Option Ways) → Option Ways
  | .run c, s, k, next => (c.opsFast s k).bind fun x => (next x.2.1 x.2.2).map (·.after x.1 0)
  | .add j, s, k, next => (next s k).map (·.after [] j)
  | .seq a b, s, k, next => a.tree z s k fun s k => b.tree z s k next
  | .ite e a b, s, k, next =>
    let zeros := fun size s => List.replicate (max a.plain.size b.plain.size - size) (Result.value false) ++ s
    let yes := a.tree z s k fun s k => next (zeros a.plain.size s) k
    let no := b.tree z s k fun s k => next (zeros b.plain.size s) k
    match e.known s with
    | some b => if b then yes else no
    | none => (e.test z s).bind fun e => yes.bind fun yes => no.map fun no => .decide [] 0 e yes no

theorem Counted.tree_way {n : ℕ} (z : ℕ) (c : Counted n) : ∀ (s : List Result) (k : ℕ) (next : List Result → ℕ → Option Ways),
    c.way z s k (fun s k => (next s k).map Ways.way) = (c.tree z s k next).map Ways.way := by
  induction c with
  | run c =>
    intro s k next
    simp only [Counted.way, Counted.tree, Circuit.opsFast_eq]
    cases c.ops s k with
    | none => rfl
    | some x => simp only [Option.bind_some, Option.map_map]; cases next x.2.1 x.2.2 <;> simp [Ways.after_way]
  | add j => intro s k next; simp only [Counted.way, Counted.tree, Option.map_map]; cases next s k <;> simp [Ways.after_way]
  | seq a b ih ih' =>
    intro s k next
    simp only [Counted.way, Counted.tree]
    rw [← ih]
    congr 1; funext s k; exact ih' s k next
  | ite e a b ih ih' =>
    intro s k next
    simp only [Counted.way, Counted.tree]
    have h := fun size s k => ih s k fun s k => next (List.replicate (max a.plain.size b.plain.size - size) (Result.value false) ++ s) k
    have h' := fun size s k => ih' s k fun s k => next (List.replicate (max a.plain.size b.plain.size - size) (Result.value false) ++ s) k
    rw [h, h']
    cases e.known s with
    | some b => cases b <;> rfl
    | none =>
      simp only [Cond.test_about]
      cases e.test z s with
      | none => rfl
      | some T =>
        simp only [Option.map_some, Option.bind_some]
        cases a.tree z s k _ with
        | none => rfl
        | some x => simp only [Option.map_some, Option.bind_some]; cases b.tree z s k _ <;> rfl

/-- A program beside its noise, with conditions that can be compared: `tests` is about the bits of a list that is the same for the whole program. -/
inductive Plan
  | ends (a : Straight)
  | decide (a : Straight) (tests : List Factors.Test) (yes no : Plan)
namespace Plan
/-- **The program.**  Bit `j` is the XOR of the results in `bits[j]`. -/
def run (bits : List (List ℕ)) : Plan → Deciding
  | .ends a => .ends a
  | .decide a tests yes no => .decide a (Noise.allFor bits tests) (yes.run bits) (no.run bits)

/-- The same operations, conditions and counter -/
def same (n : ℕ) (bits : List (List ℕ)) : Ways → Plan → Bool
  | .ends ops k, .ends a => sameOps n (LogicalQ.joined ops) (allOps a.does) && k = a.adds
  | .decide ops k e yes no, .decide a tests yes' no' => sameOps n (LogicalQ.joined ops) (allOps a.does) && k = a.adds && Noise.Conditions.reads e bits tests && same n bits yes yes' && same n bits no no'
  | _, _ => false

theorem same_right {n : ℕ} {bits : List (List ℕ)} {t : Ways} {P : Plan} (h : same n bits t P = true) : t.way.joined.Same n (P.run bits) := by
  induction t generalizing P with
  | ends ops k => cases P with
    | ends a => simpa [same, Ways.way, Way.joined, run, Way.Same] using h
    | decide => simp [same] at h
  | decide ops k e yes no ih ih' => cases P with
    | ends => simp [same] at h
    | decide a tests yes' no' =>
      simp only [same, Bool.and_eq_true, decide_eq_true_eq] at h
      exact ⟨h.1.1.1, fun r => Noise.Conditions.reads_right r h.1.1.2, ih h.1.2, ih' h.2⟩

/-- **Is this the program `c`?** -/
def isOf {n : ℕ} (c : Counted n) (z : ℕ) (bits : List (List ℕ)) (P : Plan) : Bool := (c.tree z [] 0 fun _ _ => some (.ends [] 0)).any (same n bits · P)
theorem isOf_right {n : ℕ} {c : Counted n} {z : ℕ} {bits : List (List ℕ)} {P : Plan} (h : P.isOf c z bits = true) : c.Runs z (P.run bits) := by
  unfold isOf at h
  have e := c.tree_way z [] 0 fun _ _ => some (.ends [] 0)
  cases ht : c.tree z [] 0 fun _ _ => some (.ends [] 0) with
  | none => simp [ht] at h
  | some t => exact ⟨t.way, by rw [ht] at e; exact e, same_right (by simpa [ht] using h)⟩

/-- Each part makes sense on `n` qubits, and the conditions are about results that are there. -/
def fine (n : ℕ) (bits : List (List ℕ)) : Plan → ScalerCore.Clifford.Pos → Bool
  | .ends a, _ => Decidable.decide (∀ op ∈ allOps a.does, op.isFault = false ∧ op.physical n)
  | .decide a tests yes no, p => let q := ScalerCore.Clifford.after (allOps a.does) p
    Decidable.decide (∀ op ∈ allOps a.does, op.isFault = false ∧ op.physical n) && (tests.all fun a => a.sets.all fun φ => φ.all fun j => (bits.getD j []).all fun i => Nat.blt i q.recs) && yes.fine n bits q && no.fine n bits q

theorem fine_right {n : ℕ} {bits : List (List ℕ)} : ∀ {P : Plan} {p : ScalerCore.Clifford.Pos}, P.fine n bits p = true → (P.run bits).Right n p
  | .ends a, _, h => by simp only [fine, decide_eq_true_eq] at h; exact h
  | .decide a tests yes no, p, h => by
    simp only [fine, Bool.and_eq_true, decide_eq_true_eq] at h
    refine ⟨h.1.1.1, fun r r' same => ?_, fine_right h.1.2, fine_right h.2⟩
    refine Noise.all_same fun a ha => Noise.holdsFor_congr fun φ hφ j hj => Noise.xorOf_congr fun i hi => same i ?_
    simpa using List.all_eq_true.1 (List.all_eq_true.1 (List.all_eq_true.1 (List.all_eq_true.1 h.1.1.2 a ha) φ hφ) j hj) i hi

def begins : Plan → ℕ
  | .ends a | .decide a _ _ _ => a.adds
/-- `Deciding.visits`, with conditions that can be compared: the circuit before a part, when a run comes to it, and what it adds to the counter -/
def visits : Plan → List (Straight × List Factors.Test × ℕ)
  | .ends _ => []
  | .decide a tests yes no => (a, tests, yes.begins) :: (yes.visits.map fun x => (a.then x.1, tests ++ x.2.1, x.2.2)) ++
      (a, [.not (Noise.Conditions.every tests)], no.begins) :: no.visits.map fun x => (a.then x.1, .not (Noise.Conditions.every tests) :: x.2.1, x.2.2)

theorem begins_run (bits : List (List ℕ)) (P : Plan) : (P.run bits).begins = P.begins := by cases P <;> rfl
theorem visits_run (bits : List (List ℕ)) (P : Plan) : (P.run bits).visits = P.visits.map fun x => (x.1, Noise.allFor bits x.2.1, x.2.2) := by
  induction P with
  | ends a => rfl
  | decide a tests yes no ih ih' =>
    have both (l : List Factors.Test) : Noise.allFor bits (tests ++ l) = fun r => Noise.allFor bits tests r && Noise.allFor bits l r := funext fun r => List.all_append
    have not (l : List Factors.Test) : Noise.allFor bits (.not (Noise.Conditions.every tests) :: l) = fun r => !Noise.allFor bits tests r && Noise.allFor bits l r := funext fun r => by
      show (Noise.holdsFor _ (.not (Noise.Conditions.every tests)) && Noise.allFor bits l r) = _
      rw [Noise.holdsFor, Noise.Conditions.every_holds]; rfl
    have only : Noise.allFor bits [.not (Noise.Conditions.every tests)] = fun r => !Noise.allFor bits tests r := (not []).trans (funext fun r => Bool.and_true _)
    simp only [run, Deciding.visits, visits, ih, ih', begins_run, List.map_append, List.map_cons, List.map_map, List.cons_append, only]
    congr 2
    · exact List.map_congr_left fun x _ => by simp only [Function.comp, both]
    · exact congrArg _ (List.map_congr_left fun x _ => by simp only [Function.comp, not])

theorem allFor_first {B B' : List (List ℕ)} {D : ℕ} {tests : List Factors.Test} (small : Noise.within D tests = true) (same : B.take D = B'.take D) (r : ℕ → Bool) :
    Noise.allFor B tests r = Noise.allFor B' tests r := by
  refine Noise.all_same fun a ha => Noise.holdsFor_congr fun φ hφ j hj => ?_
  have hj : j < D := by simpa using List.all_eq_true.1 (List.all_eq_true.1 (List.all_eq_true.1 small a ha) φ hφ) j hj
  have e := congrArg (·[j]?) same
  simp only [List.getElem?_take, hj, if_true] at e
  rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, e]

/-- **H-mean**: with ends for the probability of each visit there are ends for the mean of the counter. -/
theorem mean_ends {S : Setting} {bits : List (List ℕ)} {P : Plan} (fine : P.fine S.qubits bits { recs := S.start.length } = true) {V : Values} {ψ : ScalerCore.Clifford.State} (hψ : S.start.Of S.qubits ψ)
    {qs : List (ℚ × ℚ)} (h : List.Forall₂ (fun (x : Straight × List Factors.Test × ℕ) (q : ℚ × ℚ) => x.2.2 = 0 ∨
      q.1 ≤ (Deciding.ends x.1.tick).chance S.noise V S.resting S.qubits S.start ψ [] (fun r _ => Noise.allFor bits x.2.1 r = true) ∧
        (Deciding.ends x.1.tick).chance S.noise V S.resting S.qubits S.start ψ [] (fun r _ => Noise.allFor bits x.2.1 r = true) ≤ q.2) P.visits qs) :
    ((P.begins + (List.zipWith (fun x q => (x.2.2 : ℚ) * q.1) P.visits qs).sum : ℚ) : ℝ) ≤ (P.run bits).expect S.noise V S.resting S.qubits S.start ψ (P.run bits).counter ∧
      (P.run bits).expect S.noise V S.resting S.qubits S.start ψ (P.run bits).counter ≤ ((P.begins + (List.zipWith (fun x q => (x.2.2 : ℚ) * q.2) P.visits qs).sum : ℚ) : ℝ) := by
  rw [Deciding.H_visits (fine_right fine) hψ.1, begins_run, visits_run, List.map_map]
  push_cast
  suffices ∀ {l : List (Straight × List Factors.Test × ℕ)} {qs : List (ℚ × ℚ)} (g : Straight × List Factors.Test × ℕ → ℝ), List.Forall₂ (fun x q => x.2.2 = 0 ∨ (q.1 : ℝ) ≤ g x ∧ g x ≤ q.2) l qs →
      (((List.zipWith (fun x q => (x.2.2 : ℚ) * q.1) l qs).sum : ℚ) : ℝ) ≤ (l.map fun x => (x.2.2 : ℝ) * g x).sum ∧
        (l.map fun x => (x.2.2 : ℝ) * g x).sum ≤ (((List.zipWith (fun x q => (x.2.2 : ℚ) * q.2) l qs).sum : ℚ) : ℝ) by
    have := this _ h
    push_cast at this
    exact ⟨add_le_add le_rfl this.1, add_le_add le_rfl this.2⟩
  intro l qs g h
  induction h with
  | nil => simp
  | cons one _ ih =>
    simp only [List.zipWith_cons_cons, List.sum_cons, List.map_cons, Rat.cast_add, Rat.cast_mul, Rat.cast_natCast]
    rcases one with zero | ⟨h1, h2⟩
    · simp only [zero, Nat.cast_zero, zero_mul, zero_add]; exact ih
    · exact ⟨add_le_add (mul_le_mul_of_nonneg_left h1 (Nat.cast_nonneg _)) ih.1, add_le_add (mul_le_mul_of_nonneg_left h2 (Nat.cast_nonneg _)) ih.2⟩
end Plan

/-! ## The same check, where the kernel computes each operation once -/
namespace Settled
open ScalerCore.Clifford (Factor)
def bool (b : Bool) (f : Bool → Bool) : Bool := match b with
  | true => f true
  | false => f false
theorem bool_eq (b : Bool) (f : Bool → Bool) : bool b f = f b := by cases b <;> rfl
def factor (a : Factor) (f : Factor → Bool) : Bool := computed a.qubit fun q => bool a.x fun x => bool a.z fun z => f ⟨q, x, z⟩
theorem factor_eq (a : Factor) (f : Factor → Bool) : factor a f = f a := by simp only [factor, computed_eq, bool_eq]
def factors : List Factor → (List Factor → Bool) → Bool
  | [], f => f []
  | a :: l, f => factor a fun a => factors l fun l => f (a :: l)
theorem factors_eq (l : List Factor) (f : List Factor → Bool) : factors l f = f l := by
  induction l generalizing f with
  | nil => rfl
  | cons a l ih => simp only [factors, factor_eq, ih]
def op (o : Op) (f : Op → Bool) : Bool := match o with
  | .gate1 ⟨a, b, c, d, e, g⟩ q => computed q fun q => f (.gate1 ⟨a, b, c, d, e, g⟩ q)
  | .gate2 ⟨a, b, c, d, e, g⟩ q r => computed q fun q => computed r fun r => f (.gate2 ⟨a, b, c, d, e, g⟩ q r)
  | .measure b P => bool b fun b => factors P fun P => f (.measure b P)
  | .reset a => factor a fun a => f (.reset a)
  | o => f o
theorem op_eq (o : Op) (f : Op → Bool) : op o f = f o := by cases o <;> simp only [op, computed_eq, bool_eq, factors_eq, factor_eq]
def ops : List Op → (List Op → Bool) → Bool
  | [], f => f []
  | o :: l, f => op o fun o => ops l fun l => f (o :: l)
theorem ops_eq (l : List Op) (f : List Op → Bool) : ops l f = f l := by
  induction l generalizing f with
  | nil => rfl
  | cons o l ih => simp only [ops, op_eq, ih]
end Settled
namespace Plan
/-- `same`, where each operation is computed once -/
def sameSettled (n : ℕ) (bits : List (List ℕ)) : Ways → Plan → Bool
  | .ends ops k, .ends a => (Settled.ops (LogicalQ.joined ops) fun l => Settled.ops (allOps a.does) fun l' => sameOps n l l') && k = a.adds
  | .decide ops k e yes no, .decide a tests yes' no' => (Settled.ops (LogicalQ.joined ops) fun l => Settled.ops (allOps a.does) fun l' => sameOps n l l') && k = a.adds &&
      Noise.Conditions.reads e bits tests && sameSettled n bits yes yes' && sameSettled n bits no no'
  | _, _ => false
theorem sameSettled_eq {n : ℕ} {bits : List (List ℕ)} (t : Ways) (P : Plan) : sameSettled n bits t P = same n bits t P := by
  induction t generalizing P with
  | ends ops k => cases P <;> simp only [sameSettled, same, Settled.ops_eq]
  | decide ops k e yes no ih ih' => cases P <;> simp only [sameSettled, same, Settled.ops_eq, ih, ih']
def isOfFast {n : ℕ} (c : Counted n) (z : ℕ) (bits : List (List ℕ)) (P : Plan) : Bool := (c.tree z [] 0 fun _ _ => some (.ends [] 0)).any (sameSettled n bits · P)
theorem isOfFast_right {n : ℕ} {c : Counted n} {z : ℕ} {bits : List (List ℕ)} {P : Plan} (h : P.isOfFast c z bits = true) : c.Runs z (P.run bits) := by
  refine isOf_right ?_
  unfold isOfFast at h; unfold isOf
  simpa only [sameSettled_eq] using h
end Plan
end LogicalQ
