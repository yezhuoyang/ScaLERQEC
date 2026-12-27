import LogicalQ.NoiseFits
import ScalerCore.FrameSampler
/-!
# Detectors and observables of a circuit with noise

`Model.IsNoiseOf` is about the errors between the operations of a circuit.  This page is about what an experiment sees: which errors have a report,
which detectors and observables are 1, and how likely that is, as quantum mechanics predicts it.

The first part has to be read.  It says what a circuit with noise does (`outcomes`), and what a table of errors is (`Fault`, `chances`).  The second
part has a check, `tableOf`, and the proof that the outcomes have exactly the law of the table, if it accepts the circuit (`Model.IsNoiseOf.sees`).

The outcomes are compared with the circuit without noise, as Stim does it: "output 3 is flipped" says that it is not what it is without noise.
Without noise, there is no report.
The check accepts only circuits in which every detector and observable has one value without noise.  It does not find this value.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb ScalerCore.Clifford
open scoped ENNReal

/-! ## Operations for quantum mechanics -/

/-- The operations of a line: up to its measurements, and after them.  Only `MR` and its relatives have a second part. -/
structure Step where
  first : List Op := []
  second : List Op := []

def Letter.factor (q : ℕ) : Letter → Factor
  | I => ⟨q, false, false⟩
  | X => ⟨q, true, false⟩
  | Y => ⟨q, true, true⟩
  | Z => ⟨q, false, true⟩

open Gate in
/-- The unitary gates and their names. -/
def unitaries : List (Gate × String) := [(CX, "CX"), (CXSWAP, "CXSWAP"), (CY, "CY"), (CZ, "CZ"), (CZSWAP, "CZSWAP"), (C_NXYZ, "C_NXYZ"), (C_NZYX, "C_NZYX"),
  (C_XNYZ, "C_XNYZ"), (C_XYNZ, "C_XYNZ"), (C_XYZ, "C_XYZ"), (C_ZNYX, "C_ZNYX"), (C_ZYNX, "C_ZYNX"), (C_ZYX, "C_ZYX"), (H, "H"), (H_NXY, "H_NXY"),
  (H_NXZ, "H_NXZ"), (H_NYZ, "H_NYZ"), (H_XY, "H_XY"), (H_YZ, "H_YZ"), (Gate.I, "I"), (II, "II"), (ISWAP, "ISWAP"), (ISWAP_DAG, "ISWAP_DAG"), (S, "S"),
  (SQRT_X, "SQRT_X"), (SQRT_XX, "SQRT_XX"), (SQRT_XX_DAG, "SQRT_XX_DAG"), (SQRT_X_DAG, "SQRT_X_DAG"), (SQRT_Y, "SQRT_Y"), (SQRT_YY, "SQRT_YY"),
  (SQRT_YY_DAG, "SQRT_YY_DAG"), (SQRT_Y_DAG, "SQRT_Y_DAG"), (SQRT_ZZ, "SQRT_ZZ"), (SQRT_ZZ_DAG, "SQRT_ZZ_DAG"), (SWAP, "SWAP"), (SWAPCX, "SWAPCX"),
  (S_DAG, "S_DAG"), (Gate.X, "X"), (XCX, "XCX"), (XCY, "XCY"), (XCZ, "XCZ"), (Gate.Y, "Y"), (YCX, "YCX"), (YCY, "YCY"), (YCZ, "YCZ"), (Gate.Z, "Z")]

/-- They are in the order of the table with the matrices. -/
theorem unitaries_names : unitaries.map (·.2) = ScalerCore.Clifford.table.map (·.name) := rfl

/-- The gate of that table with the same name. -/
def Gate.entry (g : Gate) : Option ScalerCore.Clifford.Gate := ((unitaries.map (·.1)).zip ScalerCore.Clifford.table).lookup g

/-- What an operation does to its qubits.  Not here: `MPP`, `SPP` and `SPP_DAG`, for which the qubits alone do not say it. -/
def Gate.step : Gate → List ℕ → Option Step
  | .R, [q] => some { first := [.reset (Letter.Z.factor q)] }
  | .RX, [q] => some { first := [.reset (Letter.X.factor q)] }
  | .RY, [q] => some { first := [.reset (Letter.Y.factor q)] }
  | .M, [q] => some { first := [.measure false [Letter.Z.factor q]] }
  | .MX, [q] => some { first := [.measure false [Letter.X.factor q]] }
  | .MY, [q] => some { first := [.measure false [Letter.Y.factor q]] }
  | .MR, [q] => some ⟨[.measure false [Letter.Z.factor q]], [.reset (Letter.Z.factor q)]⟩
  | .MRX, [q] => some ⟨[.measure false [Letter.X.factor q]], [.reset (Letter.X.factor q)]⟩
  | .MRY, [q] => some ⟨[.measure false [Letter.Y.factor q]], [.reset (Letter.Y.factor q)]⟩
  | .MZZ, [a, b] => some { first := [.measure false [Letter.Z.factor a, Letter.Z.factor b]] }
  | .MXX, [a, b] => some { first := [.measure false [Letter.X.factor a, Letter.X.factor b]] }
  | .MYY, [a, b] => some { first := [.measure false [Letter.Y.factor a, Letter.Y.factor b]] }
  | g, [q] => g.entry.bind fun h => if h.qubits = 1 then some { first := [.gate1 h q] } else none
  | g, [a, b] => g.entry.bind fun h => if h.qubits = 2 then some { first := [.gate2 h a b] } else none
  | _, _ => none

/-- What stands in a `note`: detectors, observables, and gates that results control. -/
def isNote : Op → Bool
  | .detector _ | .observable _ _ [] | .feedback _ _ => true
  | _ => false

/-- A product of Pauli operators that is measured, or by which is rotated, on these qubits. -/
def isProduct (g : Gate) (qs : List ℕ) : Op → Bool
  | .measure _ P => g = .MPP && P.map (·.qubit) = qs
  | .spp dag P => g = (if dag then .SPP_DAG else .SPP) && P.map (·.qubit) = qs
  | _ => false

/-- What a line does.  For a `note` and for `MPP`, `SPP` and `SPP_DAG`, `given` says it.  For all other lines, nothing is given. -/
def Line.step (given : List Op) : Line → Option Step
  | .note => if given.all isNote then some { first := given } else none
  | .op g groups _ =>
    if g = .MPP ∨ g = .SPP ∨ g = .SPP_DAG then
      if given.length = groups.length ∧ (given.zip groups).all fun x => isProduct g x.2 x.1 then some { first := given } else none
    else if given.isEmpty then (groups.mapM g.step).map fun l => ⟨l.flatMap (·.first), l.flatMap (·.second)⟩ else none
  | _ => if given.isEmpty then some {} else none

/-- What all lines do. -/
def steps : List (List Op) → List Line → Option (List Step)
  | [], [] => some []
  | given :: more, l :: c => (l.step given).bind fun s => (steps more c).map (s :: ·)
  | _, _ => none

/-! ## Errors in it -/

/-- The errors at a place, on the qubits `0, …, n - 1`.  An X and a Z on the same qubit are a Y. -/
def errorsAt (E : Errors) (gap : Gap) (n : ℕ) : List Op := (List.range n).flatMap fun q =>
  (if E (.x gap q) = 1 then [.error [⟨q, true, false⟩]] else []) ++ if E (.z gap q) = 1 then [.error [⟨q, false, true⟩]] else []

/-- The operations of line `i`, in which some results are wrong.  The next measurement has the number `k`. -/
def misread (E : Errors) (i : ℕ) : ℕ → List Op → List Op
  | _, [] => []
  | k, .measure neg P :: c => .measure neg P :: ((if E (.result i k) = 1 then [.flip] else []) ++ misread E i (k + 1) c)
  | k, op :: c => op :: misread E i k c

/-- The circuit in which exactly these errors happen, from line `i` on. -/
def withErrors (n : ℕ) (E : Errors) (i : ℕ) : List Step → List Op
  | [] => errorsAt E ⟨i, false⟩ n
  | s :: c => errorsAt E ⟨i, false⟩ n ++ (misread E i 0 s.first ++ (errorsAt E ⟨i, true⟩ n ++ (s.second ++ withErrors n E (i + 1) c)))

/-- Where the reports of a circuit are, in its order. -/
def reports (circuit : List Noisy) : List (Gap × ℕ) := (sources circuit).filterMap Source.report

/-- What an experiment sees if the errors are `E`, and the detectors and observables are `o`: first the reports, 1 if there is one, and then `o`. -/
def observed (reports : List (Gap × ℕ)) (E : Errors) (o : ℕ → Bool) (i : ℕ) : Bool :=
  if h : i < reports.length then E (.report reports[i].1 reports[i].2) = 1 else o (i - reports.length)

/-- **The outcomes of a circuit with noise**: the probability that its first `N` outputs are `y`.  The outputs are the reports, then the detectors, and
then the observables.  The errors have the law `μ`.  With these errors, the circuit runs on `n` qubits that start as `|0…0⟩`, and its measurements obey
Born's rule. -/
noncomputable def outcomes (n : ℕ) {N : ℕ} (c : List Step) (reports : List (Gap × ℕ)) (μ : PMF Errors) (y : Fin N → Bool) : ℝ :=
  ∑' E, (μ E).toReal * ((mean n (withErrors n E 0 c) (zeros n) fun _ o => if ∀ i : Fin N, observed reports E o i = y i then 1 else 0 : ℚ) : ℝ)

/-! ## Tables of errors -/

open Classical in
/-- At most one of these happens, each with its probability, and else `nothing`.  (Numbers that are no probabilities mean nothing.) -/
noncomputable def atMostOne {A : Type*} (l : List (A × ℝ)) (most : ℝ) (nothing : A) : PMF A :=
  if h : (∀ o ∈ l, 0 ≤ o.2) ∧ (l.map (·.2)).sum ≤ 1 ∧ (l.map (·.2)).sum ≤ most then
    (PMF.ofFintype (fun i : Option (Fin l.length) => i.elim (.ofReal (1 - (l.map (·.2)).sum)) fun i => .ofReal l[i].2) (by
      have h0 : ∀ i ∈ Finset.univ, (0 : ℝ) ≤ l[(i : Fin l.length)].2 := fun i _ => h.1 _ (List.getElem_mem _)
      have hs : ∑ i : Fin l.length, l[i].2 = (l.map (·.2)).sum := Fin.sum_univ_fun_getElem l (·.2)
      rw [Fintype.sum_option]
      simp only [Option.elim]
      rw [← ENNReal.ofReal_sum_of_nonneg h0, hs, ← ENNReal.ofReal_add (by linarith [h.2.1]) (hs ▸ Finset.sum_nonneg h0)]
      simp)).map fun i => i.elim nothing fun i => l[i].1
  else PMF.pure nothing

/-- One source of errors: at most one of these sets of outputs is flipped, each with its probability.  A set is a number: output `i` is in the
set `v` if the bit `i` of `v` is 1. -/
structure Fault where
  sets : List (ℕ × Rate)
  /-- the largest probability that Stim allows -/
  most : ℕ × ℕ := (1, 1)
deriving DecidableEq

noncomputable def Fault.law (V : Values) (r : Fault) : PMF ℕ := atMostOne (r.sets.map fun x => (x.1, x.2.at V)) (r.most.1 / r.most.2) 0

/-- **The law of a table.**  All rows are independent.  An output is flipped if an odd number of the sets that happen contain it. -/
noncomputable def chances (V : Values) (N : ℕ) (T : List Fault) : PMF (Fin N → Bool) :=
  (indep fun j : Fin T.length => T[j].law V).map fun v i => decide (Odd (∑ j, if (v j).testBit i then 1 else 0))

/-- **What an experiment sees**, if its circuit on `n` qubits has the noise of the model.  Without noise, all outputs are certain: `o`.  With it, the
outputs `y` have the probability that the rows of the table `T` flip just those in which `y` and `o` differ.  This holds for any number `N` of
outputs, for all values of the parameters, and whatever the results are that the noise can depend on. -/
def Model.Sees (M : Model) (D : Data) (resting : List ℕ) (n : ℕ) (given : List (List Op)) (circuit : List Noisy) (T : List Fault) : Prop :=
  ∃ c, steps given (clean circuit) = some c ∧ ∃ o : ℕ → Bool, ∀ N : ℕ,
    (∀ y : Fin N → Bool, outcomes n c (reports circuit) (PMF.pure 0) y = if ∀ i, y i = o i then 1 else 0) ∧
    ∀ V, D.Fits V → let S := placed resting (clean circuit)
      ∀ results (y : Fin N → Bool), outcomes n c (reports circuit) ((M.noise V (Placed.sites S) results).map (Placed.all S)) y =
        (chances (M.values V) N T fun i => y i ^^ o i).toReal

/-- `n` times the same, one after the other, as in `unroll`. -/
def unrolled {A : Type*} (l : List (ℕ × List A)) : List A := l.flatMap fun x => (List.replicate x.1 x.2).flatten

/-! ## The check -/

/-- What single errors flip: those before a line, those between its two parts, and wrong results. -/
structure Seen where
  before : Sens := {}
  inside : Sens := {}
  results : List ℕ := []

/-- Go back over some operations.  Also: what each result flips if it is wrong. -/
def goBack (D : ℕ) : List Op → Pos → Sens → List ℕ × Sens
  | [], _, s => ([], s)
  | op :: c, p, s => match goBack D c (op.next p) s with
    | (l, t) => (match op with | .measure .. => t.recs.get p.recs :: l | _ => l, back D op p t)

/-- What single errors flip, for every line and for the end. -/
def look (D : ℕ) : List Step → Pos → List Seen
  | [], _ => [{}]
  | s :: c, p =>
    let l := look D c (after s.second (after s.first p))
    let inside := (goBack D s.second (after s.first p) (l.headD {}).before).2
    match goBack D s.first p inside with
    | (results, before) => ⟨before, inside, results⟩ :: l

def Seen.at (l : List Seen) (gap : Gap) : Sens := let s := l.getD gap.line {}; if gap.inside then s.inside else s.before
def Seen.result (l : List Seen) (i k : ℕ) : ℕ := (l.getD i {}).results.getD k 0

/-- What a word of errors flips. -/
def flipsOf (s : Sens) (word : List Letter) (qs : List ℕ) : ℕ := (word.zip qs).foldr (fun x v => match x.1 with
  | .I => v
  | .X => s.x.get x.2 ^^^ v
  | .Z => s.z.get x.2 ^^^ v
  | .Y => s.x.get x.2 ^^^ (s.z.get x.2 ^^^ v)) 0

/-- What a source of errors flips.  There are `m` reports, and they are the first outputs.  If this source has one, it is the number `r`. -/
def Source.seen (l : List Seen) (m r : ℕ) : Source → Fault
  | .fault gap qs most outcomes => ⟨outcomes.map fun x => (flipsOf (Seen.at l gap) x.1 qs <<< m, x.2), most⟩
  | .wrong i k p => ⟨[(Seen.result l i k <<< m, p)], (1, 1)⟩
  | .pair gap qs i k p => ⟨(letters qs.length).map (fun w => (flipsOf (Seen.at l gap) w qs <<< m, .div p (.num (2 * 4 ^ qs.length) 0))) ++
      (letters qs.length).map (fun w => ((Seen.result l i k ^^^ flipsOf (Seen.at l gap) w qs) <<< m, .div p (.num (2 * 4 ^ qs.length) 0))), (1, 1)⟩
  | .erased gap qs p outcomes => ⟨(letters qs.length).map (fun w => (1 <<< r ^^^ flipsOf (Seen.at l gap) w qs <<< m, .div p (.num (4 ^ qs.length) 0))) ++
      outcomes.map (fun x => (flipsOf (Seen.at l gap) x.1 qs <<< m, x.2)), (1, 1)⟩

/-- The number of the next report, if that of this source is `r`. -/
def Source.next (r : ℕ) : Source → ℕ
  | .erased .. => r + 1
  | _ => r

/-- What all sources flip. -/
def rowsOf (l : List Seen) (m : ℕ) : List Source → ℕ → List Fault
  | [], _ => []
  | s :: S, r => s.seen l m r :: rowsOf l m S (s.next r)

/-- The qubits of a source are below `n`. -/
def Source.below (n : ℕ) : Source → Bool
  | .fault _ qs .. | .pair _ qs .. | .erased _ qs .. => qs.all (· < n)
  | .wrong .. => true

def allOps (c : List Step) : List Op := c.flatMap fun s => s.first ++ s.second

/-- **The table of a circuit** on `n` qubits, if every detector and observable has one value without noise. -/
def tableOf (n : ℕ) (given : List (List Op)) (circuit : List Noisy) : Option (List Fault) := (steps given (clean circuit)).bind fun c =>
  let ops := allOps c
  if check (ops.map .op) = none ∧ (∀ op ∈ ops, op.physical n) ∧ (sources circuit).all (·.below n) then
    let l := look (after ops).dets c {}
    some (rowsOf l (reports circuit).length (sources circuit) 0)
  else none

/-! ## The proof

What a circuit with errors does to a run is a sum over its errors: `effect`.  The walk back finds the term of each error (`look_right`), so the
law of this sum is the law of the table (`flipped_law`).  Quantum mechanics comes in with `sampler_law`. -/

open Frame

def bit (b : Bool) : ZMod 2 := if b then 1 else 0

@[simp] theorem bit_false : bit false = 0 := rfl
theorem bit_xor (a b : Bool) : bit (a ^^ b) = bit a + bit b := by revert a b; decide
theorem bit_and (e : ZMod 2) (v : Bool) : bit (decide (e = 1) && v) = e * bit v := by revert e v; decide
theorem bit_one (b : Bool) : decide (bit b = 1) = b := by revert b; decide

/-- What the errors at this place flip. -/
def ofGap (n : ℕ) (E : Errors) (gap : Gap) (s : Sens) (j : ℕ) : ZMod 2 :=
  ∑ q ∈ Finset.range n, (E (.x gap q) * bit ((s.x.get q).testBit j) + E (.z gap q) * bit ((s.z.get q).testBit j))

/-- What the wrong results of line `i` flip, from number `k` on. -/
def ofResults (E : Errors) (i k : ℕ) (results : List ℕ) (j : ℕ) : ZMod 2 :=
  ∑ m ∈ Finset.range results.length, E (.result i (k + m)) * bit ((results.getD m 0).testBit j)

def ofLine (n : ℕ) (E : Errors) (i : ℕ) (s : Seen) (j : ℕ) : ZMod 2 :=
  ofGap n E ⟨i, false⟩ s.before j + ofResults E i 0 s.results j + ofGap n E ⟨i, true⟩ s.inside j

/-- What all errors flip, from line `i` on. -/
def effect (n : ℕ) (E : Errors) (i : ℕ) (l : List Seen) (j : ℕ) : ZMod 2 := ∑ m ∈ Finset.range l.length, ofLine n E (i + m) (l.getD m {}) j

theorem effect_cons (n : ℕ) (E : Errors) (i : ℕ) (s : Seen) (l : List Seen) (j : ℕ) :
    effect n E i (s :: l) j = ofLine n E i s j + effect n E (i + 1) l j := by
  rw [effect, List.length_cons, Finset.sum_range_succ', add_comm]
  simp only [List.getD_cons_zero, List.getD_cons_succ, add_zero, effect]
  congr 1
  exact Finset.sum_congr rfl fun m _ => by rw [show i + (m + 1) = i + 1 + m by omega]

theorem ofResults_cons (E : Errors) (i k v : ℕ) (l : List ℕ) (j : ℕ) :
    ofResults E i k (v :: l) j = E (.result i k) * bit (v.testBit j) + ofResults E i (k + 1) l j := by
  rw [ofResults, List.length_cons, Finset.sum_range_succ', add_comm]
  simp only [List.getD_cons_zero, List.getD_cons_succ, add_zero, ofResults]
  congr 1
  exact Finset.sum_congr rfl fun m _ => by rw [show k + (m + 1) = k + 1 + m by omega]

/-! ### Errors at one place -/

theorem errorsAt_succ (E : Errors) (gap : Gap) (n : ℕ) : errorsAt E gap (n + 1) = errorsAt E gap n ++
    ((if E (.x gap n) = 1 then [.error [⟨n, true, false⟩]] else []) ++ if E (.z gap n) = 1 then [.error [⟨n, false, true⟩]] else []) := by
  simp [errorsAt, List.range_succ]

theorem errorsAt_fault {E : Errors} {gap : Gap} {n : ℕ} : ∀ op ∈ errorsAt E gap n, op.isFault = true ∧ op.physical n := by
  intro op h
  simp only [errorsAt, List.mem_flatMap, List.mem_range, List.mem_append] at h
  obtain ⟨q, hq, h | h⟩ := h <;> split_ifs at h <;> simp only [List.mem_singleton, List.not_mem_nil] at h <;> subst h <;>
    exact ⟨rfl, by simp [Product.distinct], by simpa using hq⟩

theorem ideal_errorsAt (E : Errors) (gap : Gap) (n : ℕ) : ideal (errorsAt E gap n) = [] := by
  rw [ideal, List.filter_eq_nil_iff]
  intro op h
  simp [(errorsAt_fault op h).1]

theorem after_errorsAt (E : Errors) (gap : Gap) (n : ℕ) (p : Pos) : after (errorsAt E gap n) p = p := by
  rw [← after_ideal, ideal_errorsAt]; rfl

theorem errorsAt_right {D : ℕ} {s : Sens} {c : List Op} {p : Pos} (r : s.Right D c p) (h : IsIdeal c) (E : Errors) (gap : Gap) (n j : ℕ) :
    bit (eff D c p j (run D (errorsAt E gap n) p 0)) = ofGap n E gap s j := by
  have tail : ∀ q f, run D ((if E (.x gap q) = 1 then [.error [⟨q, true, false⟩]] else []) ++ if E (.z gap q) = 1 then [.error [⟨q, false, true⟩]] else []) p f =
      f ^^^ keep (decide (E (.x gap q) = 1)) (ofX q) ^^^ keep (decide (E (.z gap q) = 1)) (ofZ q) := fun q f => by
    have hx : ofProduct [⟨q, true, false⟩] = ofX q := by simp [ofProduct, ofFactor]
    have hz : ofProduct [⟨q, false, true⟩] = ofZ q := by simp [ofProduct, ofFactor]
    split_ifs with h1 h2 h2 <;> simp [h1, h2, run, ScalerCore.Clifford.step, hx, hz]
  induction n with
  | zero => simp [errorsAt, ofGap, run, eff, run_zero D h]
  | succ n ih =>
    rw [errorsAt_succ, run_append, after_errorsAt, tail, eff_xor h, eff_xor h, eff_keep h, eff_keep h, bit_xor, bit_xor, ih, bit_and, bit_and,
      ← r.x, ← r.z, ofGap, ofGap, Finset.sum_range_succ, add_assoc]

/-! ### Wrong results -/

theorem misread_mem {E : Errors} {i k : ℕ} {c : List Op} {op : Op} (h : op ∈ misread E i k c) : op ∈ c ∨ op = .flip := by
  induction c generalizing k with
  | nil => simp [misread] at h
  | cons a c ih =>
    unfold misread at h
    split at h
    · simp_all
    · rename_i h1; simp only [List.cons.injEq] at h1; obtain ⟨rfl, rfl⟩ := h1
      simp only [List.mem_cons, List.mem_append] at h
      rcases h with rfl | h | h
      · simp
      · split_ifs at h <;> simp_all
      · rcases ih h with h | h <;> simp [h]
    · rename_i h1; simp only [List.cons.injEq] at h1; obtain ⟨rfl, rfl⟩ := h1
      rcases List.mem_cons.1 h with rfl | h
      · simp
      · rcases ih h with h | h <;> simp [h]

theorem ideal_misread {c : List Op} (h : IsIdeal c) (E : Errors) (i k : ℕ) : ideal (misread E i k c) = c := by
  induction c generalizing k with
  | nil => rfl
  | cons op c ih =>
    simp only [IsIdeal, List.mem_cons, forall_eq_or_imp] at h
    have ih := ih h.2
    unfold ideal at ih ⊢
    cases op with
    | measure neg P =>
      rw [misread, List.filter_cons, if_pos (by simp [Op.isFault]), List.filter_append, ih]
      split_ifs <;> simp [Op.isFault]
    | _ => rw [misread, List.filter_cons, if_pos (by simpa using h.1), ih]; simp

theorem after_misread {c : List Op} (h : IsIdeal c) (E : Errors) (i k : ℕ) (p : Pos) : after (misread E i k c) p = after c p := by
  rw [← after_ideal, ideal_misread h]

theorem goBack_right {D : ℕ} {c₂ : List Op} (h₂ : IsIdeal c₂) (E : Errors) (i j : ℕ) {c : List Op} (h : IsIdeal c) (hw : Paired c) {p : Pos} {s : Sens}
    (r : s.Right D c₂ (after c p)) (k : ℕ) : (goBack D c p s).2.Right D (c ++ c₂) p ∧
      bit (eff D c₂ (after c p) j (run D (misread E i k c) p 0)) = ofResults E i k (goBack D c p s).1 j := by
  induction c generalizing p k with
  | nil => exact ⟨r, by simp [misread, goBack, ofResults, run, eff, run_zero D h₂]⟩
  | cons op c ih =>
    have h0 := h
    simp only [IsIdeal, List.mem_cons, forall_eq_or_imp] at h
    have hw' : Paired c := fun g a b m => hw g a b (List.mem_cons_of_mem _ m)
    have r' : s.Right D c₂ (after c (op.next p)) := r
    have hi : IsIdeal (c ++ c₂) := fun o ho => (List.mem_append.1 ho).elim (h.2 o) (h₂ o)
    have right := back_right h.1 hi (fun g a b e => hw g a b (e ▸ List.mem_cons_self)) (ih h.2 hw' r' k).1
    refine ⟨right, ?_⟩
    have move : ∀ k f, bit (eff D c₂ (after c (op.next p)) j (run D (misread E i k c) (op.next p) f)) =
        bit (eff D (c ++ c₂) (op.next p) j f) + ofResults E i k (goBack D c (op.next p) s).1 j := fun k f => by
      rw [run_faulty, ideal_misread h.2, eff_xor h₂, bit_xor, (ih h.2 hw' r' k).2]
      simp only [eff, run_append]
    cases op with
    | measure neg P =>
      have hf : run D (misread E i k (.measure neg P :: c)) p 0 =
          run D (misread E i (k + 1) c) ((Op.measure neg P).next p) (keep (decide (E (.result i k) = 1)) (ofRec p.recs)) := by
        rw [misread, run, step_zero D rfl, run_append]
        split_ifs with h1 <;> simp [h1, run, ScalerCore.Clifford.step, Op.next, after]
      rw [hf]
      show bit (eff D c₂ (after c _) j _) = _
      rw [move, eff_keep hi, bit_and, ← (ih h.2 hw' r' k).1.recs]
      exact (ofResults_cons ..).symm
    | _ =>
      rw [misread, run, step_zero D h.1] <;> [skip; simp]
      show bit (eff D c₂ (after c _) j _) = _
      rw [move, eff, run_zero D hi]
      exact zero_add _

/-! ### All errors -/

theorem allOps_cons (s : Step) (c : List Step) : allOps (s :: c) = s.first ++ (s.second ++ allOps c) := by simp [allOps]

theorem ideal_append (a b : List Op) : ideal (a ++ b) = ideal a ++ ideal b := List.filter_append ..

theorem ideal_withErrors {n : ℕ} {c : List Step} (h : IsIdeal (allOps c)) (E : Errors) (i : ℕ) : ideal (withErrors n E i c) = allOps c := by
  induction c generalizing i with
  | nil => exact ideal_errorsAt ..
  | cons s c ih =>
    rw [allOps_cons] at h ⊢
    have h1 : IsIdeal s.first := fun o ho => h o (by simp [ho])
    have h2 : IsIdeal s.second := fun o ho => h o (by simp [ho])
    have h3 : IsIdeal (allOps c) := fun o ho => h o (by simp [ho])
    simp only [withErrors, ideal_append, ideal_errorsAt, ideal_misread h1, ideal_eq h2, ih h3, List.nil_append]

theorem withErrors_mem {n : ℕ} {c : List Step} {E : Errors} {i : ℕ} {op : Op} (h : op ∈ withErrors n E i c) : op ∈ allOps c ∨ op.physical n := by
  induction c generalizing i with
  | nil => exact .inr (errorsAt_fault op h).2
  | cons s c ih =>
    simp only [withErrors, List.mem_append] at h
    rw [allOps_cons]
    rcases h with h | h | h | h | h
    · exact .inr (errorsAt_fault op h).2
    · rcases misread_mem h with h | rfl
      · simp [h]
      · exact .inr trivial
    · exact .inr (errorsAt_fault op h).2
    · simp [h]
    · rcases ih h with h | h <;> simp [h]

theorem ofGap_empty (n : ℕ) (E : Errors) (gap : Gap) (j : ℕ) : ofGap n E gap {} j = 0 := by simp [ofGap]

/-- What two parts of a circuit flip together. -/
theorem run_split {D j : ℕ} {a b c : List Op} {p : Pos} (h : ideal b = c) :
    bit ((run D (a ++ b) p 0).out j) = bit (eff D c (after a p) j (run D a p 0)) + bit ((run D b (after a p) 0).out j) := by
  rw [run_append, run_faulty D b, h, (xor_apply _ _ j).2.2.2, bit_xor]

theorem look_right {D n : ℕ} {c : List Step} (h : IsIdeal (allOps c)) (hw : Paired (allOps c)) (E : Errors) (i j : ℕ) (p : Pos) :
    ((look D c p).headD {}).before.Right D (allOps c) p ∧ bit ((run D (withErrors n E i c) p 0).out j) = effect n E i (look D c p) j := by
  induction c generalizing i p with
  | nil =>
    have r : ({} : Sens).Right D [] p := sens_right (D := D) (c := []) (by simp [IsIdeal]) (by simp [Paired]) p
    refine ⟨r, ?_⟩
    have := errorsAt_right r (by simp [IsIdeal]) E ⟨i, false⟩ n j
    rw [show look D [] p = [{}] from rfl, effect_cons]
    simp only [effect, List.length_nil, Finset.range_zero, Finset.sum_empty, add_zero, ofLine, ofGap_empty, ofResults, withErrors] at this ⊢
    exact this
  | cons s c ih =>
    rw [allOps_cons] at h hw
    have h1 : IsIdeal s.first := fun o ho => h o (by simp [ho])
    have h2 : IsIdeal s.second := fun o ho => h o (by simp [ho])
    have h3 : IsIdeal (allOps c) := fun o ho => h o (by simp [ho])
    have h4 : IsIdeal (s.second ++ allOps c) := fun o ho => h o (by simp at ho ⊢; tauto)
    have w1 : Paired s.first := fun g a b ho => hw g a b (by simp [ho])
    have w2 : Paired s.second := fun g a b ho => hw g a b (by simp [ho])
    have w3 : Paired (allOps c) := fun g a b ho => hw g a b (by simp [ho])
    set p1 := after s.first p with hp1
    set p2 := after s.second p1 with hp2
    obtain ⟨r2, e2⟩ := ih h3 w3 (i + 1) p2
    obtain ⟨r1, -⟩ := goBack_right h3 E i j h2 w2 (p := p1) r2 0
    obtain ⟨r0, e0⟩ := goBack_right h4 E i j h1 w1 (p := p) r1 0
    have hl : look D (s :: c) p = ⟨(goBack D s.first p (goBack D s.second p1 ((look D c p2).headD {}).before).2).2,
        (goBack D s.second p1 ((look D c p2).headD {}).before).2, (goBack D s.first p (goBack D s.second p1 ((look D c p2).headD {}).before).2).1⟩ ::
        look D c p2 := rfl
    rw [hl, effect_cons, allOps_cons]
    refine ⟨r0, ?_⟩
    have hs : ideal (s.second ++ withErrors n E (i + 1) c) = s.second ++ allOps c := by rw [ideal_append, ideal_eq h2, ideal_withErrors h3]
    have hs1 : ideal (errorsAt E ⟨i, true⟩ n ++ (s.second ++ withErrors n E (i + 1) c)) = s.second ++ allOps c := by
      rw [ideal_append, ideal_errorsAt, hs]; rfl
    have hs0 : ideal (misread E i 0 s.first ++ (errorsAt E ⟨i, true⟩ n ++ (s.second ++ withErrors n E (i + 1) c))) = s.first ++ (s.second ++ allOps c) := by
      rw [ideal_append, ideal_misread h1, hs1]
    have a0 := errorsAt_right r0 h E ⟨i, false⟩ n j
    have a1 := errorsAt_right r1 h4 E ⟨i, true⟩ n j
    simp only [withErrors]
    rw [run_split hs0, after_errorsAt, a0, run_split hs1, after_misread h1, e0, run_split hs, after_errorsAt, a1, run_append D s.second, run_zero D h2, e2, ofLine]
    ring

/-! ### The law of the sum -/

theorem ofGap_add (n : ℕ) (E E' : Errors) (gap : Gap) (s : Sens) (j : ℕ) : ofGap n (E + E') gap s j = ofGap n E gap s j + ofGap n E' gap s j := by
  simp only [ofGap, ← Finset.sum_add_distrib, Pi.add_apply]
  exact Finset.sum_congr rfl fun _ _ => by ring

/-- What all errors flip, as a linear map. -/
def effects (n : ℕ) (l : List Seen) (N : ℕ) : Errors →+ (Fin N → ZMod 2) := AddMonoidHom.mk' (fun E j => effect n E 0 l j) fun E E' => by
  funext j
  simp only [effect, ofLine, ofGap_add, ofResults, Pi.add_apply, add_mul, Finset.sum_add_distrib]
  ring

def bits (N v : ℕ) : Fin N → ZMod 2 := fun i => bit (v.testBit i)

theorem bits_xor (N v w : ℕ) : bits N (v ^^^ w) = bits N v + bits N w := by funext i; simp [bits, bit_xor]
@[simp] theorem bits_zero (N : ℕ) : bits N 0 = 0 := by funext i; simp [bits]

theorem Seen.at_line (l : List Seen) (m : ℕ) (inside : Bool) : Seen.at l ⟨m, inside⟩ = if inside then (l.getD m {}).inside else (l.getD m {}).before := rfl

section Single
variable (n : ℕ) (l : List Seen) (N : ℕ)

theorem getD_none {A : Type*} {l : List A} {m : ℕ} {a : A} (h : ¬ m < l.length) : l.getD m a = a := by
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none (by omega)]; rfl

theorem effects_x (gap : Gap) {q : ℕ} (hq : q < n) : effects n l N (Pi.single (.x gap q) 1) = bits N ((Seen.at l gap).x.get q) := by
  funext j
  obtain ⟨m, inside⟩ := gap
  show effect n _ 0 l j = _
  simp only [effect, ofLine, ofGap, ofResults, Pi.single_apply, Bit.x.injEq, Gap.mk.injEq, reduceCtorEq, if_false, zero_mul, add_zero, zero_add,
    Finset.sum_const_zero, bits, Seen.at_line]
  by_cases hm : m < l.length
  · rw [Finset.sum_eq_single m (fun k _ hk => by simp [hk]) (fun h => absurd (Finset.mem_range.2 hm) h)]
    cases inside <;> simp [Finset.sum_ite_eq', hq]
  · rw [getD_none hm, Finset.sum_eq_zero fun k hk => by simp [show k ≠ m by have := Finset.mem_range.1 hk; omega]]
    cases inside <;> simp

theorem effects_z (gap : Gap) {q : ℕ} (hq : q < n) : effects n l N (Pi.single (.z gap q) 1) = bits N ((Seen.at l gap).z.get q) := by
  funext j
  obtain ⟨m, inside⟩ := gap
  show effect n _ 0 l j = _
  simp only [effect, ofLine, ofGap, ofResults, Pi.single_apply, Bit.z.injEq, Gap.mk.injEq, reduceCtorEq, if_false, zero_mul, add_zero, zero_add,
    Finset.sum_const_zero, bits, Seen.at_line]
  by_cases hm : m < l.length
  · rw [Finset.sum_eq_single m (fun k _ hk => by simp [hk]) (fun h => absurd (Finset.mem_range.2 hm) h)]
    cases inside <;> simp [Finset.sum_ite_eq', hq]
  · rw [getD_none hm, Finset.sum_eq_zero fun k hk => by simp [show k ≠ m by have := Finset.mem_range.1 hk; omega]]
    cases inside <;> simp

theorem effects_result (i k : ℕ) : effects n l N (Pi.single (.result i k) 1) = bits N (Seen.result l i k) := by
  funext j
  show effect n _ 0 l j = _
  simp only [effect, ofLine, ofGap, ofResults, Pi.single_apply, Bit.result.injEq, reduceCtorEq, if_false, zero_mul, add_zero, zero_add,
    Finset.sum_const_zero, bits, Seen.result]
  by_cases hm : i < l.length
  · rw [Finset.sum_eq_single i (fun m _ hm => by simp [hm]) (fun h => absurd (Finset.mem_range.2 hm) h)]
    by_cases hk : k < (l.getD i {}).results.length
    · rw [Finset.sum_eq_single k (fun m _ hm => by simp [hm]) (fun h => absurd (Finset.mem_range.2 hk) h)]; simp
    · rw [getD_none hk, Finset.sum_eq_zero fun m hm => by simp [show m ≠ k by have := Finset.mem_range.1 hm; omega]]; simp
  · rw [getD_none hm, Finset.sum_eq_zero fun m hk => by simp [show m ≠ i by have := Finset.mem_range.1 hk; omega]]; simp

theorem effects_word (gap : Gap) (w : List Letter) {qs : List ℕ} (h : ∀ q ∈ qs, q < n) :
    effects n l N (wordErrors gap w qs) = bits N (flipsOf (Seen.at l gap) w qs) := by
  induction w generalizing qs with
  | nil => simp [wordErrors, flipsOf]
  | cons p w ih =>
    cases qs with
    | nil => simp [wordErrors, flipsOf]
    | cons q qs =>
      simp only [List.mem_cons, forall_eq_or_imp] at h
      have ih := ih h.2
      simp only [wordErrors, flipsOf, List.zip_cons_cons, List.map_cons, List.sum_cons, List.foldr_cons, map_add] at ih ⊢
      rw [ih]
      cases p <;> simp [Letter.errors, effects_x, effects_z, h.1, bits_xor, add_assoc]
end Single

/-! ### Laws -/

section AtMostOne
variable {A B : Type*}

theorem Choice.law_eq (c : Choice) : c.law = atMostOne c.outcomes c.most [] := by
  by_cases h : c.Valid
  · have h' : (∀ o ∈ c.outcomes, 0 ≤ o.2) ∧ (c.outcomes.map (·.2)).sum ≤ 1 ∧ (c.outcomes.map (·.2)).sum ≤ c.most := h
    rw [Choice.law, atMostOne, dif_pos h, dif_pos h']; rfl
  · have h' : ¬ ((∀ o ∈ c.outcomes, 0 ≤ o.2) ∧ (c.outcomes.map (·.2)).sum ≤ 1 ∧ (c.outcomes.map (·.2)).sum ≤ c.most) := h
    rw [Choice.law, atMostOne, dif_neg h, dif_neg h']

open Classical in
theorem atMostOne_apply {l : List (A × ℝ)} {most : ℝ} {a : A} (h : (∀ o ∈ l, 0 ≤ o.2) ∧ (l.map (·.2)).sum ≤ 1 ∧ (l.map (·.2)).sum ≤ most) (φ : A → B) (b : B) :
    ((atMostOne l most a).map φ) b = (if b = φ a then ENNReal.ofReal (1 - (l.map (·.2)).sum) else 0) +
      (l.map fun o => if b = φ o.1 then ENNReal.ofReal o.2 else 0).sum := by
  rw [atMostOne, dif_pos h, PMF.map_comp, PMF.map_apply, tsum_fintype, Fintype.sum_option]
  simp only [PMF.ofFintype_apply, Function.comp_apply, Option.elim]
  congr 1
  exact Fin.sum_univ_fun_getElem l fun o => if b = φ o.1 then ENNReal.ofReal o.2 else 0

theorem atMostOne_map (l : List (A × ℝ)) (most : ℝ) (a : A) (φ : A → B) :
    (atMostOne l most a).map φ = atMostOne (l.map fun x => (φ x.1, x.2)) most (φ a) := by
  classical
  have hs : ((l.map fun x => (φ x.1, x.2)).map (·.2)) = l.map (·.2) := by simp [List.map_map, Function.comp_def]
  have hv : ((∀ o ∈ l.map fun x => (φ x.1, x.2), 0 ≤ o.2) ∧ ((l.map fun x => (φ x.1, x.2)).map (·.2)).sum ≤ 1 ∧
      ((l.map fun x => (φ x.1, x.2)).map (·.2)).sum ≤ most) ↔ ((∀ o ∈ l, 0 ≤ o.2) ∧ (l.map (·.2)).sum ≤ 1 ∧ (l.map (·.2)).sum ≤ most) := by
    rw [hs, List.forall_mem_map]
  by_cases h : (∀ o ∈ l, 0 ≤ o.2) ∧ (l.map (·.2)).sum ≤ 1 ∧ (l.map (·.2)).sum ≤ most
  · ext b
    have := atMostOne_apply (hv.2 h) (a := φ a) id b
    rw [PMF.map_id] at this
    rw [atMostOne_apply h, this, hs, List.map_map]
    rfl
  · rw [atMostOne, atMostOne, dif_neg h, dif_neg (mt hv.1 h), PMF.pure_map]
end AtMostOne

theorem Placed.errors_wrong (s : Placed) (e : Event) : s.errors (.wrong :: e) = Pi.single s.result 1 + s.errors e := s.errors_cons .wrong e

/-! ### Reports

They are the first outputs.  An error flips only the others, so its set moves by the number of reports. -/

section Reports
variable (n : ℕ) (l : List Seen) (R : List (Gap × ℕ)) (N : ℕ)

/-- What all errors flip and report, as a linear map. -/
def noted : Errors →+ (Fin N → ZMod 2) := AddMonoidHom.mk'
  (fun E i => if h : i.1 < R.length then E (.report R[i.1].1 R[i.1].2) else effects n l N E ⟨i - R.length, by omega⟩) fun E E' => by
    funext i
    simp only [map_add, Pi.add_apply]
    split_ifs <;> rfl

theorem noted_apply (E : Errors) (i : Fin N) : noted n l R N E i =
    if h : i.1 < R.length then E (.report R[i.1].1 R[i.1].2) else effects n l N E ⟨i - R.length, by omega⟩ := rfl

theorem noted_silent {E : Errors} {v : ℕ} (h : ∀ gap q, E (.report gap q) = 0) (h' : effects n l N E = bits N v) :
    noted n l R N E = bits N (v <<< R.length) := by
  funext i
  rw [noted_apply, h']
  simp only [bits, Nat.testBit_shiftLeft]
  split_ifs with hi
  · simp [h, show ¬ R.length ≤ i.1 by omega]
  · simp [Nat.not_lt.1 hi]

theorem wordErrors_report (gap : Gap) (w : List Letter) (qs : List ℕ) (gap' : Gap) (q : ℕ) : wordErrors gap w qs (.report gap' q) = 0 := by
  induction w generalizing qs with
  | nil => simp [wordErrors]
  | cons p w ih => cases qs with
    | nil => simp [wordErrors]
    | cons a qs =>
      have := ih qs
      simp only [wordErrors, List.zip_cons_cons, List.map_cons, List.sum_cons, Pi.add_apply] at this ⊢
      rw [this]
      cases p <;> simp [Letter.errors]

theorem noted_word (gap : Gap) (w : List Letter) {qs : List ℕ} (h : ∀ q ∈ qs, q < n) :
    noted n l R N (wordErrors gap w qs) = bits N (flipsOf (Seen.at l gap) w qs <<< R.length) :=
  noted_silent n l R N (wordErrors_report gap w qs) (effects_word n l N gap w h)

theorem noted_result (i k : ℕ) : noted n l R N (Pi.single (.result i k) 1) = bits N (Seen.result l i k <<< R.length) :=
  noted_silent n l R N (fun _ _ => by simp) (effects_result n l N i k)

variable {R} in
theorem noted_report (hR : R.Nodup) {gap : Gap} {q r : ℕ} (h : R[r]? = some (gap, q)) : noted n l R N (Pi.single (.report gap q) 1) = bits N (1 <<< r) := by
  obtain ⟨hr, h⟩ := List.getElem?_eq_some_iff.1 h
  funext i
  have one : ∀ j, Nat.testBit 1 j = decide (j = 0) := fun j => by rw [show 1 = 2 ^ 0 from rfl, Nat.testBit_two_pow]; simp [eq_comm]
  rw [noted_apply, bits, Nat.testBit_shiftLeft, one]
  split_ifs with hi
  · by_cases e : i.1 = r
    · have : R[i.1] = (gap, q) := by simp only [e, h]
      rw [this, Pi.single_eq_same]
      simp [e, bit]
    · have : (Bit.report R[i.1].1 R[i.1].2) ≠ .report gap q := fun h' => e ((List.Nodup.getElem_inj_iff hR).1 (by
        rw [h]; exact Prod.ext (Bit.report.inj h').1 (Bit.report.inj h').2))
      rw [Pi.single_eq_of_ne this]
      by_cases e' : r ≤ i.1
      · simp [show ¬ i.1 - r = 0 by omega]
      · simp [e']
  · show effect n _ 0 l _ = _
    simp [effect, ofLine, ofGap, ofResults, show ¬ i.1 - r = 0 by omega]
end Reports

/-- Each row has the law of its source. -/
theorem Source.fault_law (V : Values) {n : ℕ} (l : List Seen) {R : List (Gap × ℕ)} (hR : R.Nodup) (N : ℕ) {s : Source} (h : s.below n = true) {r : ℕ}
    (hr : ∀ x, s.report = some x → R[r]? = some x) : (s.law V).map (noted n l R N) = ((s.seen l R.length r).law V).map (bits N) := by
  cases s with
  | fault gap qs most ws =>
    have hq : ∀ q ∈ qs, q < n := by simpa [below] using h
    rw [law, PMF.map_comp, Choice.law_eq, atMostOne_map, seen, Fault.law, atMostOne_map]
    simp only [List.map_map, Function.comp_def, Placed.errors_put, Placed.errors_nil, map_zero, bits_zero]
    congr 1
    exact List.map_congr_left fun x _ => by rw [← noted_word n l R N gap x.1 hq]; rfl
  | wrong i k p =>
    rw [law, PMF.map_comp, Choice.law_eq, atMostOne_map, seen, Fault.law, atMostOne_map]
    simp [Placed.errors_wrong, noted_result]
  | pair gap qs i k p =>
    have hq : ∀ q ∈ qs, q < n := by simpa [below] using h
    rw [law, PMF.map_comp, Choice.law_eq, atMostOne_map, seen, Fault.law, atMostOne_map]
    simp only [List.map_append, List.map_map, Function.comp_def, Placed.errors_put, Placed.errors_wrong, Placed.errors_nil, map_zero, bits_zero, map_add,
      noted_result, Nat.shiftLeft_xor_distrib, bits_xor, Rate.at]
    have hw : ∀ w, noted n l R N (wordErrors gap w qs) = bits N (flipsOf (Seen.at l gap) w qs <<< R.length) := fun w => noted_word n l R N gap w hq
    congr 1
    · congr 1 <;> refine List.map_congr_left fun w _ => ?_
      · refine Prod.ext (hw w) ?_; simp
      · refine Prod.ext (congrArg (bits N (Seen.result l i k <<< R.length) + ·) (hw w)) ?_; simp
    · simp
  | erased gap qs p ws =>
    have hq : ∀ q ∈ qs, q < n := by simpa [below] using h
    rw [law, PMF.map_comp, Choice.law_eq, atMostOne_map, seen, Fault.law, atMostOne_map]
    have hw : ∀ w, noted n l R N (wordErrors gap w qs) = bits N (flipsOf (Seen.at l gap) w qs <<< R.length) := fun w => noted_word n l R N gap w hq
    have he : ∀ w, Placed.errors ⟨⟨[], qs⟩, gap, gap, .result 0 0⟩ (put .there w qs ++ [.report .there]) =
        wordErrors gap w qs + Pi.single (.report gap (qs.headD 0)) 1 := fun w => Placed.errors_mixed _ .there w qs
    simp only [mixed, List.map_append, List.map_map, Function.comp_def, he, Placed.errors_put, Placed.errors_nil, map_zero, bits_zero, map_add,
      noted_report n l N hR (hr _ rfl), bits_xor, Rate.at]
    congr 1
    · congr 1 <;> refine List.map_congr_left fun w _ => ?_
      · refine Prod.ext ((add_comm _ _).trans (congrArg (bits N (1 <<< r) + ·) (hw _))) ?_; simp
      · exact Prod.ext (hw _) rfl
    · simp

theorem total_map {A B : Type*} [AddCommMonoid A] [AddCommMonoid B] (φ : A →+ B) (l : List (PMF A)) : (total l).map φ = total (l.map (·.map φ)) := by
  induction l with
  | nil => rw [total_nil, PMF.pure_map, map_zero]; rfl
  | cons P l ih =>
    rw [total_cons, List.map_cons, total_cons, ← ih, plus, plus, PMF.map_bind, PMF.bind_map]
    congr 1
    funext a
    simp only [Function.comp_apply, PMF.map_comp]
    congr 1
    funext b
    exact map_add φ a b

/-- The outputs that are flipped. -/
def odd {N : ℕ} (x : Fin N → ZMod 2) (i : Fin N) : Bool := decide (x i = 1)

theorem chances_eq (V : Values) (N : ℕ) (T : List Fault) : chances V N T = (total (T.map fun r => (r.law V).map (bits N))).map odd := by
  have h : (fun (v : Fin T.length → ℕ) (i : Fin N) => decide (Odd (∑ j, if (v j).testBit i then 1 else 0))) =
      odd ∘ (fun f : Fin T.length → Fin N → ZMod 2 => ∑ j, f j) ∘ fun v j => bits N (v j) := by
    funext v i
    simp only [Function.comp_apply, odd, Finset.sum_apply]
    rw [decide_eq_decide, ← ZMod.natCast_eq_one_iff_odd, Nat.cast_sum]
    simp [bits, bit]
  rw [chances, h, ← PMF.map_comp, ← PMF.map_comp, indep_map _ fun _ => bits N, sum_indep]
  congr 2
  apply List.ext_getElem <;> simp

theorem rows_law (V : Values) {n : ℕ} (l : List Seen) {R : List (Gap × ℕ)} (hR : R.Nodup) (N : ℕ) {S : List Source} (h : ∀ s ∈ S, s.below n = true)
    {R' : List (Gap × ℕ)} (e : R = R' ++ S.filterMap Source.report) :
    S.map (fun s => (s.law V).map (noted n l R N)) = (rowsOf l R.length S R'.length).map fun f => (f.law V).map (bits N) := by
  induction S generalizing R' with
  | nil => rfl
  | cons s S ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    have here : ∀ x, s.report = some x → R[R'.length]? = some x := fun x hx => by rw [e, List.filterMap_cons, hx]; simp
    rw [List.map_cons, rowsOf, List.map_cons, Source.fault_law V l hR N h.1 here]
    congr 1
    cases s with
    | erased gap qs p ws =>
      rw [ih h.2 (R' := R' ++ [(gap, qs.headD 0)]) (by rw [e]; simp [Source.report]), List.length_append]; rfl
    | _ => exact ih h.2 e

/-- What the errors of a circuit flip and report has the law of its table. -/
theorem flipped_law (V : Values) {n : ℕ} (l : List Seen) (N : ℕ) {circuit : List Noisy} (hR : (reports circuit).Nodup)
    (h : ∀ s ∈ sources circuit, s.below n = true) :
    (stim V circuit).map (fun E => odd (noted n l (reports circuit) N E)) = chances V N (rowsOf l (reports circuit).length (sources circuit) 0) := by
  rw [show (fun E => odd (noted n l (reports circuit) N E)) = odd ∘ noted n l (reports circuit) N from rfl, ← PMF.map_comp, stim_eq, total_map, chances_eq,
    List.map_map]
  congr 2
  exact rows_law V l hR N h (R' := []) rfl

theorem sum_law {A B : Type*} [DecidableEq B] (P : PMF A) (F : A → B) (z : B) : ∑' a, (P a).toReal * (if F a = z then 1 else 0) = (P.map F z).toReal := by
  classical
  rw [PMF.map_apply, ENNReal.tsum_toReal_eq fun a => by split_ifs <;> simp [P.apply_ne_top]]
  refine tsum_congr fun a => ?_
  by_cases h : F a = z
  · simp [h]
  · simp [h, Ne.symm h]

theorem circuitOf_ops (c : List Op) : circuitOf (c.map .op) = c := by
  induction c with
  | nil => rfl
  | cons op c ih => simp only [circuitOf, List.map_cons, List.filterMap_cons] at ih ⊢; rw [ih]

theorem coinsOf_ops (c : List Op) : coinsOf (c.map .op) = [] := by
  induction c with
  | nil => rfl
  | cons op c ih => simp only [coinsOf, List.map_cons, List.filterMap_cons] at ih ⊢; exact ih

/-- **The outcomes of a circuit with noise have the law of its table.**  `o` are the outcomes without noise: the first part says that they are certain.
An outcome `y` has the probability that the table flips just those outputs in which `y` and `o` differ. -/
theorem outcomes_right {n : ℕ} {given : List (List Op)} {circuit : List Noisy} {T : List Fault} (hR : (reports circuit).Nodup)
    (h : tableOf n given circuit = some T) :
    ∃ c, steps given (clean circuit) = some c ∧ ∃ o : ℕ → Bool, ∀ N : ℕ,
      (∀ y : Fin N → Bool, outcomes n c (reports circuit) (PMF.pure 0) y = if ∀ i, y i = o i then 1 else 0) ∧
      ∀ (V : Values) (y : Fin N → Bool), outcomes n c (reports circuit) (stim V circuit) y = (chances V N T fun i => y i ^^ o i).toReal := by
  unfold tableOf at h
  obtain ⟨c, hc, h⟩ := Option.bind_eq_some_iff.1 h
  refine ⟨c, hc, ?_⟩
  simp only at h
  split_ifs at h with h1
  obtain ⟨h1, h2, h3⟩ := h1
  simp only [Option.some.injEq] at h
  have right := check_sound h1
  have hw := right.wellFormed
  rw [circuitOf_ops] at hw
  obtain ⟨hi, hp⟩ := wellFormed_ideal hw
  obtain ⟨o, ho⟩ := exists_possible h2
  set l := look (after (allOps c)).dets c {} with hl
  set R := reports circuit with hR'
  have key : ∀ (N : ℕ) (E : Errors) (y : Fin N → Bool),
      mean n (withErrors n E 0 c) (zeros n) (fun _ o' => if ∀ i : Fin N, observed R E o' i = y i then 1 else 0) =
      if odd (noted n l R N E) = (fun i => y i ^^ observed R 0 o i) then 1 else 0 := fun N E y => by
    have hd : ideal (withErrors n E 0 c) = allOps c := ideal_withErrors hi E 0
    rw [sampler_law (cert := (allOps c).map .op) h1 (by rw [circuitOf_ops, hd])
      (fun op hop => (withErrors_mem hop).elim (h2 op) id) (o := o) (by rw [hd]; exact ho) fun o' => if ∀ i : Fin N, observed R E o' i = y i then 1 else 0]
    rw [coinsOf_ops]
    have e : ∀ j, outputs (withErrors n E 0 c) j = decide (effect n E 0 l j = 1) := fun j => by
      rw [outputs, flips, ← after_ideal, hd, ← (look_right hi hp E 0 j {}).2, bit_one]
    simp only [sumCoins, List.length_nil, pow_zero, e, funext_iff]
    have e' : (∀ i : Fin N, observed R E (fun j => o j ^^ decide (effect n E 0 l j = 1)) i = y i) ↔
        ∀ i : Fin N, odd (noted n l R N E) i = (y i ^^ observed R 0 o i) :=
      forall_congr' fun i => by
        rw [odd, noted_apply, observed, observed]
        split_ifs with hi
        · simp [eq_comm]
        · show _ ↔ decide (effect n E 0 l (i - R.length) = 1) = _
          generalize decide (effect n E 0 l (i - R.length) = 1) = a; generalize o _ = b; generalize y i = d; revert a b d; decide
    simp only [e']
    split_ifs <;> simp
  have all : ∀ (N : ℕ) (μ : PMF Errors) (y : Fin N → Bool), outcomes n c R μ y =
      (μ.map (fun E => odd (noted n l R N E)) fun i => y i ^^ observed R 0 o i).toReal := fun N μ y => by
    rw [outcomes, ← sum_law]
    refine tsum_congr fun E => ?_
    rw [key]
    split_ifs <;> simp
  refine ⟨observed R 0 o, fun N => ⟨fun y => ?_, fun V y => ?_⟩⟩
  · rw [all, PMF.pure_map, map_zero, PMF.pure_apply]
    have : (fun i => y i ^^ observed R 0 o i) = odd (0 : Fin N → ZMod 2) ↔ ∀ i : Fin N, y i = observed R 0 o i := by
      rw [funext_iff]; exact forall_congr' fun i => by simp [odd]
    simp only [this]
    split_ifs <;> simp
  · rw [all, flipped_law V _ N hR fun s hs => List.all_eq_true.1 h3 s hs, h]

/-- **From the text of the model to what an experiment sees.** -/
theorem Model.IsNoiseOf.sees {M : Model} {D : Data} {resting : List ℕ} {n : ℕ} {given : List (List Op)} {circuit : List Noisy} {T : List Fault}
    (hM : M.IsNoiseOf D resting circuit) (h : tableOf n given circuit = some T) : M.Sees D resting n given circuit T := by
  obtain ⟨c, hc, o, ho⟩ := outcomes_right hM.1.2.2 h
  refine ⟨c, hc, o, fun N => ⟨(ho N).1, fun V hV => ?_⟩⟩
  intro S results y
  rw [← (ho N).2, (hM.2 V hV).2 results]

end LogicalQ.Noise
