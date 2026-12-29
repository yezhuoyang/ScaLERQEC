import LogicalQ.DecisionMean
/-!
# How likely an event is at the end of a program with decisions

`Counted.Rate` is the assertion `{ start } u ← c ∥ noise { ℙ[ φ(u, v) ] ⋈ q }`: `u` are the bits that the program returns, and `v` the values of operators in the final state.  By H-if at every decision it is
a sum over the ways through the program.  Each term is about a circuit without decisions, and the kernel adds it up (`LerProof.Factors`).  The part *What has to be read* is short, the rest is proved.
-/
set_option linter.dupNamespace false

namespace LogicalQ
open Noise (Deciding Setting Values Sign Straight Start Data Asked SignSums allOps xorOf)
open ScalerCore.Clifford (Op Product)
open LerProof (Factors.Test Factors.Within)
variable {n : ℕ}

/-! ## What has to be read -/

/-- What a program returns at the end of a run with the results `r`.  It follows the decisions as `Counted.way` does, and `next` is the rest of the program. -/
def Counted.out (z : ℕ) : Counted n → List Result → ℕ → (List Result → ℕ → Option ((ℕ → Bool) → List Bool)) → Option ((ℕ → Bool) → List Bool)
  | .run c, s, k, next => (c.ops s k).bind fun x => next x.2.1 x.2.2
  | .add _, s, k, next => next s k
  | .seq a b, s, k, next => a.out z s k fun s k => b.out z s k next
  | .ite e a b, s, k, next =>
    let zeros := fun size s => List.replicate (max a.plain.size b.plain.size - size) (Result.value false) ++ s
    let yes := a.out z s k fun s k => next (zeros a.plain.size s) k
    let no := b.out z s k fun s k => next (zeros b.plain.size s) k
    match e.known s with
    | some b => if b then yes else no
    | none => (e.about z s).bind fun e => yes.bind fun yes => no.map fun no r => if e r then yes r else no r

/-- The values of these bits at the end, as functions of the results -/
def Counted.returns (c : Counted n) (z : ℕ) (bits : List Cond) : Option ((ℕ → Bool) → List Bool) :=
  c.out z [] 0 fun s _ => (bits.mapM (Cond.about z s)).map fun l r => l.map (· r)

/-- **`{ start } u ← c ∥ noise { ℙ[ φ(u, v) ] ⋈ q }`**: `u` are the bits `bits` of the program, and `v` says of each operator in `Ps` whether it is −1 in the final state. -/
structure Counted.Rate (c : Counted n) (bits : List Cond) (S : Setting) (R : Deciding) (Ps : List Product) (φ : List Bool → List Bool → Prop) (range : Values → Prop) (s : Sign) (q : Values → ℝ) : Prop where
  qubits : S.qubits = n
  resting : S.resting = List.range n
  program : c.Runs S.start.length R
  returns : ∃ u, c.returns S.start.length bits = some u ∧
    ∀ V, S.noise.InRange V → range V → ∀ ψ, S.start.Of S.qubits ψ → s.Holds (R.chance S.noise V S.resting S.qubits S.start ψ Ps fun r v => φ (u r) v) (q V)

/-! ## The bits that a program returns, for the kernel -/

/-- `Counted.out` as data -/
inductive Outs
  | ends (l : List Factors.Test)
  | decide (e : Factors.Test) (yes no : Outs)
def Outs.at : Outs → (ℕ → Bool) → List Bool
  | .ends l, r => l.map (Noise.holdsFor r)
  | .decide e yes no, r => if Noise.holdsFor r e then yes.at r else no.at r

def Counted.outs (z : ℕ) : Counted n → List Result → ℕ → (List Result → ℕ → Option Outs) → Option Outs
  | .run c, s, k, next => (c.opsFast s k).bind fun x => next x.2.1 x.2.2
  | .add _, s, k, next => next s k
  | .seq a b, s, k, next => a.outs z s k fun s k => b.outs z s k next
  | .ite e a b, s, k, next =>
    let zeros := fun size s => List.replicate (max a.plain.size b.plain.size - size) (Result.value false) ++ s
    let yes := a.outs z s k fun s k => next (zeros a.plain.size s) k
    let no := b.outs z s k fun s k => next (zeros b.plain.size s) k
    match e.known s with
    | some b => if b then yes else no
    | none => (e.test z s).bind fun e => yes.bind fun yes => no.map fun no => .decide e yes no

theorem Counted.outs_out (z : ℕ) (c : Counted n) : ∀ (s : List Result) (k : ℕ) (next : List Result → ℕ → Option Outs),
    c.out z s k (fun s k => (next s k).map Outs.at) = (c.outs z s k next).map Outs.at := by
  induction c with
  | run c => intro s k next; simp only [Counted.out, Counted.outs, Circuit.opsFast_eq]; cases c.ops s k <;> rfl
  | add j => intro s k next; rfl
  | seq a b ih ih' =>
    intro s k next
    simp only [Counted.out, Counted.outs]
    rw [← ih]
    congr 1; funext s k; exact ih' s k next
  | ite e a b ih ih' =>
    intro s k next
    simp only [Counted.out, Counted.outs]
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
        cases a.outs z s k _ with
        | none => rfl
        | some x => simp only [Option.map_some, Option.bind_some]; cases b.outs z s k _ <;> rfl

/-- What the program returns, as data -/
def Counted.returnsOuts (c : Counted n) (z : ℕ) (bits : List Cond) : Option Outs := c.outs z [] 0 fun s _ => (bits.mapM (Cond.test z s)).map .ends

theorem Counted.returns_outs (c : Counted n) (z : ℕ) (bits : List Cond) : c.returns z bits = (c.returnsOuts z bits).map Outs.at := by
  rw [returns, returnsOuts, ← outs_out]
  congr 1; funext s _
  have : bits.mapM (Cond.about z s) = (bits.mapM (Cond.test z s)).map fun l => l.map fun T r => Noise.holdsFor r T := by
    induction bits with
    | nil => rfl
    | cons b l ih =>
      simp only [List.mapM_cons, ih, Cond.test_about]
      cases b.test z s <;> cases l.mapM (Cond.test z s) <;> rfl
  rw [this, Option.map_map, Option.map_map]
  congr 1; funext l; funext r
  simp [Outs.at, Function.comp_def]

/-! ## Conditions under other conditions -/
namespace Noise.Conditions

/-- `∧` and `¬` without constants -/
def foldAnd : Factors.Test → Factors.Test → Factors.Test
  | .bit [], _ => .bit []
  | .not (.bit []), b => b
  | a, .bit [] => .bit []
  | a, .not (.bit []) => a
  | a, b => andOf a b
/-- `plainly`, and without the constants 0 and 1 -/
def folded : Factors.Test → Factors.Test
  | .bit φ => .bit φ
  | .not a => notOf (folded a)
  | .and a b => foldAnd (folded a) (folded b)
  | .xor a b => xorOfBits (folded a) (folded b)

variable (r : ℕ → Bool)
theorem foldAnd_holds (a b : Factors.Test) : holdsFor r (foldAnd a b) = (holdsFor r a && holdsFor r b) := by
  unfold foldAnd
  split <;> simp [holdsFor, xorOf, andOf_holds]
theorem folded_holds (a : Factors.Test) : holdsFor r (folded a) = holdsFor r a := by
  induction a with
  | bit φ => rfl
  | not a ih => rw [folded, notOf_holds, ih]; rfl
  | and a b ih ih' => rw [folded, foldAnd_holds, ih, ih']; rfl
  | xor a b ih ih' => rw [folded, xorOfBits_holds, ih, ih']; rfl

/-- What is known of this condition -/
def look (K : List (Factors.Test × Bool)) (a : Factors.Test) : Option Bool := (K.find? fun x : Factors.Test × Bool => alike (folded a) x.1).map (·.2)
theorem look_right {K : List (Factors.Test × Bool)} (hK : ∀ x ∈ K, holdsFor r x.1 = x.2) {a : Factors.Test} {b : Bool} (h : look K a = some b) : holdsFor r a = b := by
  obtain ⟨x, hx, rfl⟩ := Option.map_eq_some_iff.1 h
  rw [← folded_holds, alike_holds r (List.find?_some (p := fun x : Factors.Test × Bool => alike (folded a) x.1) hx), hK x (List.mem_of_find?_eq_some hx)]

/-- A condition where those of `K` are known -/
def given (K : List (Factors.Test × Bool)) (a : Factors.Test) : Factors.Test := match look K a with
  | some true => .not (.bit [])
  | some false => .bit []
  | none => match a with
    | .bit φ => .bit φ
    | .not a => .not (given K a)
    | .and a b => .and (given K a) (given K b)
    | .xor a b => .xor (given K a) (given K b)
theorem given_holds {K : List (Factors.Test × Bool)} (hK : ∀ x ∈ K, holdsFor r x.1 = x.2) (a : Factors.Test) : holdsFor r (given K a) = holdsFor r a := by
  induction a with
  | bit φ => unfold given; split <;> rename_i h <;> first | rfl | (rw [look_right r hK h]; rfl)
  | not a ih => unfold given; split <;> rename_i h <;> first | (rw [look_right r hK h]; rfl) | simp only [holdsFor, ih]
  | and a b ih ih' => unfold given; split <;> rename_i h <;> first | (rw [look_right r hK h]; rfl) | simp only [holdsFor, ih, ih']
  | xor a b ih ih' => unfold given; split <;> rename_i h <;> first | (rw [look_right r hK h]; rfl) | simp only [holdsFor, ih, ih']

/-- What follows from a known condition -/
def facts : Factors.Test → Bool → List (Factors.Test × Bool)
  | .not a, b => facts a !b
  | .and a b, true => facts a true ++ facts b true
  | a, b => [(a, b)]
theorem facts_right {a : Factors.Test} {b : Bool} (h : holdsFor r a = b) : ∀ x ∈ facts a b, holdsFor r x.1 = x.2 := by
  induction a generalizing b with
  | bit φ => cases b <;> simpa [facts] using h
  | not a ih => rw [facts]; exact ih (by rw [← h, holdsFor, Bool.not_not])
  | and a c ih ih' =>
    cases b with
    | false => simpa [facts] using h
    | true =>
      rw [holdsFor, Bool.and_eq_true] at h
      intro x hx
      rcases List.mem_append.1 hx with hx | hx
      · exact ih h.1 x hx
      · exact ih' h.2 x hx
  | xor a c => cases b <;> simpa [facts] using h

/-- A condition as a list of conditions that all hold -/
def conj : Factors.Test → List Factors.Test
  | .and a b => conj a ++ conj b
  | a => [a]
theorem conj_holds (a : Factors.Test) : (conj a).all (holdsFor r) = holdsFor r a := by
  induction a with
  | and a b ih ih' => rw [conj, List.all_append, ih, ih', holdsFor]
  | _ => simp [conj]
/-- Two lists of conditions say the same, in whatever order. -/
def sameAll (l l' : List Factors.Test) : Bool :=
  let c := l.flatMap fun a => conj (folded a)
  let c' := l'.flatMap fun a => conj (folded a)
  (c.all fun a => c'.any (alike a)) && c'.all fun a => c.any (alike a)
theorem conj_all (l : List Factors.Test) : (l.flatMap fun a => conj (folded a)).all (holdsFor r) = l.all (holdsFor r) := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.flatMap_cons, List.all_append, ih, conj_holds, folded_holds, List.all_cons]
theorem sameAll_holds {l l' : List Factors.Test} (h : sameAll l l' = true) : l.all (holdsFor r) = l'.all (holdsFor r) := by
  have half {c c' : List Factors.Test} (h : (c'.all fun a => c.any (alike a)) = true) (all : c.all (holdsFor r) = true) : c'.all (holdsFor r) = true := by
    refine List.all_eq_true.2 fun a ha => ?_
    obtain ⟨b, hb, e⟩ := List.any_eq_true.1 (List.all_eq_true.1 h a ha)
    rw [alike_holds r e]; exact List.all_eq_true.1 all b hb
  rw [sameAll, Bool.and_eq_true] at h
  rw [← conj_all, ← conj_all r l']
  exact Bool.eq_iff_iff.2 ⟨half h.2, half h.1⟩
end Noise.Conditions
open Noise.Conditions

/-- What the program returns, where the conditions in `K` are known -/
def Outs.under (K : List (Factors.Test × Bool)) : Outs → Option (List Factors.Test)
  | .ends l => some (l.map fun a => folded (given K a))
  | .decide e yes no => match folded (given K e) with
    | .not (.bit []) => yes.under K
    | .bit [] => no.under K
    | _ => none
theorem Outs.under_right {K : List (Factors.Test × Bool)} {r : ℕ → Bool} (hK : ∀ x ∈ K, Noise.holdsFor r x.1 = x.2) : ∀ {o : Outs} {l : List Factors.Test}, o.under K = some l → o.at r = l.map (Noise.holdsFor r)
  | .ends l', l, h => by
    obtain rfl := Option.some.inj h
    rw [Outs.at, List.map_map]
    exact List.map_congr_left fun a _ => by rw [Function.comp, folded_holds, given_holds r hK]
  | .decide e yes no, l, h => by
    have is : Noise.holdsFor r e = Noise.holdsFor r (folded (given K e)) := by rw [folded_holds, given_holds r hK]
    unfold Outs.under at h
    split at h
    · rename_i hb; rw [Outs.at, is, hb]; exact under_right hK h
    · rename_i hb; rw [Outs.at, is, hb]; exact under_right hK h
    · cases h

namespace Plan
/-- `Deciding.paths`, with conditions that can be compared: the circuit of each way, and the decisions on it -/
def paths : Plan → List (Straight × List (List Factors.Test × Bool))
  | .ends a => [(a, [])]
  | .decide a tests yes no => (yes.paths.map fun x => (a.then x.1, (tests, true) :: x.2)) ++ no.paths.map fun x => (a.then x.1, (tests, false) :: x.2)

/-- These decisions, for the results `r` -/
def decided (bits : List (List ℕ)) (K : List (List Factors.Test × Bool)) (r : ℕ → Bool) : Bool := K.all fun x => Noise.allFor bits x.1 r == x.2
/-- The same as one list of conditions -/
def conditions (K : List (List Factors.Test × Bool)) : List Factors.Test := K.flatMap fun x => if x.2 then x.1 else [.not (every x.1)]
/-- The same as conditions on the results -/
def onRuns (bits : List (List ℕ)) (K : List (List Factors.Test × Bool)) : List (Factors.Test × Bool) := K.flatMap fun x => facts (folded (onResults bits (every x.1))) x.2

theorem conditions_right (bits : List (List ℕ)) (K : List (List Factors.Test × Bool)) (r : ℕ → Bool) : Noise.allFor bits (conditions K) r = decided bits K r := by
  induction K with
  | nil => rfl
  | cons x K ih =>
    have : Noise.allFor bits (conditions (x :: K)) r = (Noise.allFor bits (if x.2 then x.1 else [.not (every x.1)]) r && Noise.allFor bits (conditions K) r) := List.all_append
    rw [this, ih, decided, decided, List.all_cons]
    congr 1
    obtain ⟨tests, b⟩ := x
    cases b
    · show (Noise.holdsFor _ (.not (every tests)) && true) = _
      rw [Bool.and_true, Noise.holdsFor, every_holds]
      show (!Noise.allFor bits tests r) = _
      cases Noise.allFor bits tests r <;> rfl
    · show Noise.allFor bits tests r = _
      cases Noise.allFor bits tests r <;> rfl

theorem onRuns_right {bits : List (List ℕ)} {K : List (List Factors.Test × Bool)} {r : ℕ → Bool} (h : decided bits K r = true) : ∀ x ∈ onRuns bits K, Noise.holdsFor r x.1 = x.2 := by
  intro x hx
  obtain ⟨y, hy, hx⟩ := List.mem_flatMap.1 hx
  refine facts_right r ?_ x hx
  rw [folded_holds, onResults_holds, every_holds]
  exact eq_of_beq (List.all_eq_true.1 h y hy)

theorem paths_run (bits : List (List ℕ)) (P : Plan) : (P.run bits).paths = P.paths.map fun x => (x.1, decided bits x.2) := by
  induction P with
  | ends a => rfl
  | decide a tests yes no ih ih' =>
    simp only [run, Deciding.paths, paths, ih, ih', List.map_append, List.map_map]
    congr 1 <;> refine List.map_congr_left fun x _ => ?_
    · simp only [Function.comp, Prod.mk.injEq, true_and]
      funext r; show (_ && _) = (_ && _); refine congrArg₂ _ ?_ rfl; show _ = (Noise.allFor bits tests r == _); cases Noise.allFor bits tests r <;> rfl
    · simp only [Function.comp, Prod.mk.injEq, true_and]
      funext r; show (_ && _) = (_ && _); refine congrArg₂ _ ?_ rfl; show _ = (Noise.allFor bits tests r == _); cases Noise.allFor bits tests r <;> rfl

/-- **H-if at every decision**: with ends for the probability of the event on each way there are ends for the whole program. -/
theorem chance_ends {S : Setting} {bits : List (List ℕ)} {P : Plan} (fine : P.fine S.qubits bits { recs := S.start.length } = true) {V : Values} {ψ : ScalerCore.Clifford.State}
    {Ps : List Product} (hP : ∀ P ∈ Ps, ∀ a ∈ P, a.qubit < S.qubits) {φ : (ℕ → Bool) → List Bool → Prop} {qs : List (ℚ × ℚ)}
    (h : List.Forall₂ (fun (x : Straight × List (List Factors.Test × Bool)) (q : ℚ × ℚ) =>
      q.1 ≤ (Deciding.ends x.1).chance S.noise V S.resting S.qubits S.start ψ Ps (fun r v => decided bits x.2 r = true ∧ φ r v) ∧
        (Deciding.ends x.1).chance S.noise V S.resting S.qubits S.start ψ Ps (fun r v => decided bits x.2 r = true ∧ φ r v) ≤ q.2) P.paths qs) :
    (((qs.map (·.1)).sum : ℚ) : ℝ) ≤ (P.run bits).chance S.noise V S.resting S.qubits S.start ψ Ps φ ∧ (P.run bits).chance S.noise V S.resting S.qubits S.start ψ Ps φ ≤ (((qs.map (·.2)).sum : ℚ) : ℝ) := by
  rw [Deciding.H_paths (fine_right fine) hP, paths_run, List.map_map]
  suffices ∀ {l : List (Straight × List (List Factors.Test × Bool))} {qs : List (ℚ × ℚ)} (g : Straight × List (List Factors.Test × Bool) → ℝ), List.Forall₂ (fun x q => (q.1 : ℝ) ≤ g x ∧ g x ≤ q.2) l qs →
      (((qs.map (·.1)).sum : ℚ) : ℝ) ≤ (l.map g).sum ∧ (l.map g).sum ≤ (((qs.map (·.2)).sum : ℚ) : ℝ) from this _ h
  intro l qs g h
  induction h with
  | nil => simp
  | cons one _ ih => simp only [List.map_cons, List.sum_cons, Rat.cast_add]; exact ⟨add_le_add one.1 ih.1, add_le_add one.2 ih.2⟩
end Plan

/-! ## The probability of an event on one way, from the kernel -/
namespace Noise
open ScalerCore ScalerCore.Clifford

/-- Two events that are the same for all runs that begin with these values -/
theorem Deciding.chance_congr {M : Model} {V : Values} {resting : List ℕ} {n : ℕ} {start : Start} {ψ : Clifford.State} {R : Deciding} (right : R.Right n { recs := start.length }) {Ps : List Product}
    {φ χ : (ℕ → Bool) → List Bool → Prop} (h : ∀ r : ℕ → Bool, (∀ m < start.length, r m = (start.map (·.2)).getD m false) → ∀ v, φ r v ↔ χ r v) :
    R.chance M V resting n start ψ Ps φ = R.chance M V resting n start ψ Ps χ := by
  refine Deciding.mean_congr R right fun b _ hb => ?_
  have : φ b.recs = χ b.recs := funext fun v => propext (h b.recs (fun m hm => (hb m hm).trans (by simp [Start.branch, record])) v)
  rw [holdsIn, holdsIn, this]

/-- Bit `j` of the table of an event: a sum of results, or a value of operators in the final state and a sum of results -/
def Asked.bit (A : Asked) (r : ℕ → Bool) (v : List Bool) (j : ℕ) : Bool :=
  if j < A.bits.length then xorOf (A.bits.getD j []) r else
    let u := A.parts.getD (j - A.bits.length) ⟨[], [], []⟩; xorOf u.operators (v.getD · false) ^^ xorOf u.results r

theorem tells_both {A : Asked} (minus : A.minus = []) {tests : List Factors.Test} (small : within (A.bits.length + A.parts.length) tests = true) (r : ℕ → Bool) (v : List Bool) :
    A.tells (allHold A.bits.length tests) r v ↔ tests.all (holdsFor (A.bit r v)) = true := by
  unfold Asked.tells allHold
  refine (congrArg (· = true) ?_).to_iff
  refine all_same fun a ha => ?_
  rw [at_eq]
  refine holdsFor_congr fun φ hφ j hj => ?_
  have hj : j < A.bits.length + A.parts.length := by simpa using List.all_eq_true.1 (List.all_eq_true.1 (List.all_eq_true.1 small a ha) φ hφ) j hj
  have lt : A.word r < 2 ^ A.bits.length := Nat.ofBits_lt_two_pow _
  rw [Nat.add_comm, Nat.testBit_two_pow_mul_add _ lt, Asked.bit]
  split_ifs with h
  · rw [Asked.word, Nat.testBit_ofBits, dif_pos h]
    simp [List.getD_eq_getElem?_getD, h]
  · have hk : j - A.bits.length < A.parts.length := by omega
    rw [Asked.values, Nat.testBit_ofBits, dif_pos hk, minus]
    simp [List.getD_eq_getElem?_getD, hk]

/-- What is known of a part beside its noise, by the kernel: the noise is that of the model, its errors are those of the table, and the bits are 0 without errors.  `x` are the unknown values at the beginning. -/
structure Straight.Fits (a : Straight) (S : Setting) (data : Data) (start : SignSums) (k : ℕ) (x : List Bool) (Ps : List Product) (A : Asked) (names : Terms) (L m α β den : ℕ) (C : LerProof.Circuit) : Prop where
  begins : start.at k x = S.start
  noise : S.noise.fits data S.resting a.circuit = true
  same : A.sameAs S.qubits (start.at k x) a.given a.circuit Ps names L m α β den C = true
  known : A.known start a.does Ps = true
  right : a.Right S.qubits

theorem Asked.sameAs_signs (A : Asked) (n : ℕ) (start : SignSums) (k : ℕ) (x y : List Bool) (given : List (List Op)) (circuit : List Noisy) (Ps : List Product) (names : Terms) (L m α β den : ℕ) (C : LerProof.Circuit) :
    A.sameAs n (start.at k x) given circuit Ps names L m α β den C = A.sameAs n (start.at k y) given circuit Ps names L m α β den C := by
  unfold Asked.sameAs; rw [Asked.table_signs A n start k x y]

theorem Straight.Fits.chance {a : Straight} {S : Setting} {data : Data} {start : SignSums} {k : ℕ} {x : List Bool} {Ps : List Product} {A : Asked} {names : Terms} {L m α β den : ℕ} {C : LerProof.Circuit}
    (T : a.Fits S data start k x Ps A names L m α β den C) (minus : A.minus = []) (hP : ∀ P ∈ Ps, ∀ a ∈ P, a.qubit < S.qubits)
    {V : Values} (hV : data.Fits V) {t : ℝ} (hn : names.Right (S.noise.values V) t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) (unit : den * t = L) {tests : List Factors.Test} {low high : ℚ}
    (w : Factors.Within C tests low high) (small : within (A.bits.length + A.parts.length) tests = true) {φ : (ℕ → Bool) → List Bool → Prop}
    (is : ∀ r : ℕ → Bool, (∀ m < S.start.length, r m = (S.start.map (·.2)).getD m false) → ∀ v, φ r v ↔ tests.all (holdsFor (A.bit r v)) = true)
    {ψ : Clifford.State} (hψ : S.start.Of S.qubits ψ) :
    low ≤ (Deciding.ends a).chance S.noise V S.resting S.qubits S.start ψ Ps φ ∧ (Deciding.ends a).chance S.noise V S.resting S.qubits S.start ψ Ps φ ≤ high := by
  have both := Model.ends_within (Model.fits_right T.noise) T.same (fun c hc => by obtain rfl := Option.some.inj ((a.is).symm.trans hc); exact T.known) hV hn h0 h1 unit w
  rw [T.begins] at both
  obtain ⟨⟨c, hc, -, lower⟩, c', hc', -, upper⟩ := both
  obtain rfl := Option.some.inj ((a.is).symm.trans hc)
  obtain rfl := Option.some.inj ((a.is).symm.trans hc')
  rw [Deciding.chance_congr (R := .ends a) T.right (χ := A.tells (allHold A.bits.length tests)) fun r hr v => (is r hr v).trans (tells_both minus small r v).symm, Deciding.chance_ends hP _ []]
  exact ⟨lower ψ hψ [], upper ψ hψ []⟩
end Noise
end LogicalQ
