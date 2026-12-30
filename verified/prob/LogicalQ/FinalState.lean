import LogicalQ.Together
import ScalerCore.Flows
/-!
# Assertions about the final state of a program with noise

A program starts in a state in which some operators have known values, for example the checks of a code and its logical Z.  It runs with the noise of a
model.  Then there is a final state: results, and the state of the qubits.  An event is a statement about it, for example `Z̄(q) ≠ (−1)^(x ⊕ c)`: the
logical Z of the block `q` does not have the value that `x` and the answer `c` of a decoder say.  `ℙ[φ]` is the probability of the event `φ` by Born's rule.

The first part has to be read: it defines all this.  The second part is the proof that the probability can be found without quantum mechanics: each error flips some
bits, and the probability is a sum over the errors (`probability`).  The proof measures the operators of the event at the end, without noise
(`reading`).
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb ScalerCore ScalerCore.Clifford

/-! ## What has to be read -/

/-- What is known at the beginning: `(P, v)` says that the operator `P` has the value `(−1)^v`. -/
abbrev Start := List (Product × Bool)

/-- `ψ` is a state of `n` qubits with these values.  It can be each such state.  Some of the qubits can be a reference that no program touches. -/
def Start.Of (start : Start) (n : ℕ) (ψ : Clifford.State) : Prop := norm n ψ ≠ 0 ∧ ∀ x ∈ start, Stabilized x.1 x.2 ψ

/-- **The final state** of the circuit `c` in which the errors `E` happen: for each course of events its results and the vector of the qubits.  The
square of its length is its probability, up to a factor that is the same for all.  The first results are the values that are known at the beginning. -/
def finalState (n : ℕ) (start : Start) (c : List Step) (E : Errors) (ψ : Clifford.State) : List Branch :=
  Clifford.branches 0 (start.map (fun x => .pad x.2) ++ withErrors n E 0 c) {} ⟨fun _ => false, fun _ => false, ψ⟩

open Classical in
/-- The square of the length of the part of `ψ` in which the operators `Ps` have values `(−1)^v` with `φ v`, times `4` for each operator:
`ψ + P ψ` is twice the part with the value `1`, and `ψ - P ψ` is twice the part with the value `-1`. -/
noncomputable def part (n : ℕ) : List Product → (List Bool → Prop) → Clifford.State → ℤ
  | [], φ, ψ => if φ [] then norm n ψ else 0
  | P :: Ps, φ, ψ => part n Ps (fun v => φ (false :: v)) (P.mix 1 ψ) + part n Ps (fun v => φ (true :: v)) (P.mix (-1) ψ)

/-- **Born's rule**: the probability that the results `r` and the values `(−1)^v` of the operators `Ps` have the property `φ r v` in the state `l`. -/
noncomputable def born (n : ℕ) (Ps : List Product) (φ : (ℕ → Bool) → List Bool → Prop) (l : List Branch) : ℚ :=
  (l.map fun b => part n Ps (φ b.recs) b.state).sum / (4 ^ Ps.length * (l.map fun b => norm n b.state).sum)

/-- No two of these operators anticommute, so they have values together. -/
def together : List Product → Bool
  | [] => true
  | P :: Ps => Ps.all (fun Q => !P.anti (Frame.ofProduct Q)) && together Ps

/-- **`ℙ[φ]`**, if the circuit begins in the state `ψ`: the sum over the errors `E`, each with its probability, of the probability of `φ` in the final state. -/
noncomputable def Model.chance (M : Model) (resting : List ℕ) (n : ℕ) (start : Start) (c : List Step) (circuit : List Noisy) (V : Values) (Ps : List Product)
    (ψ : Clifford.State) (results : List Bool) (φ : (ℕ → Bool) → List Bool → Prop) : ℝ :=
  let S := placed resting (clean circuit)
  ∑' E, (((M.noise V (Placed.sites S) results).map (Placed.all S)) E).toReal * (born n Ps φ (finalState n start c E ψ) : ℝ)

/-- **`{known} circuit ∥ noise {ℙ[φ] ⋈ q}`**, for each state with the known values.  `Ps` are the operators in `φ`.  Between the circuit and the end, nothing
happens: the statement is about the state itself. -/
def Model.Ends (M : Model) (resting : List ℕ) (n : ℕ) (start : Start) (given : List (List Op)) (circuit : List Noisy) (V : Values) (Ps : List Product)
    (φ : (ℕ → Bool) → List Bool → Prop) (s : Sign) (q : ℝ) : Prop :=
  ∃ c, steps given (clean circuit) = some c ∧ together Ps = true ∧ ∀ ψ, start.Of n ψ → ∀ results,
    s.Holds (M.chance resting n start c circuit V Ps ψ results φ) q

/-- **`{known} circuit ∥ noise {ℙ[φ | χ] ⋈ q}`**: `χ` has a probability that is not 0, and `ℙ[φ ∧ χ] / ℙ[χ] ⋈ q`. -/
def Model.EndsIf (M : Model) (resting : List ℕ) (n : ℕ) (start : Start) (given : List (List Op)) (circuit : List Noisy) (V : Values) (Ps : List Product)
    (φ χ : (ℕ → Bool) → List Bool → Prop) (s : Sign) (q : ℝ) : Prop :=
  ∃ c, steps given (clean circuit) = some c ∧ together Ps = true ∧ ∀ ψ, start.Of n ψ → ∀ results,
    let ℙ := M.chance resting n start c circuit V Ps ψ results
    0 < ℙ χ ∧ s.Holds (ℙ (fun r v => φ r v ∧ χ r v) / ℙ χ) q

/-- From the probabilities of `φ ∧ χ` and of `χ` to their quotient. -/
theorem Model.ends_if {M : Model} {resting : List ℕ} {n : ℕ} {start : Start} {given : List (List Op)} {circuit : List Noisy} {V : Values} {Ps : List Product}
    {φ χ : (ℕ → Bool) → List Bool → Prop} {a b : ℝ} (both : M.Ends resting n start given circuit V Ps (fun r v => φ r v ∧ χ r v) .eq a)
    (one : M.Ends resting n start given circuit V Ps χ .eq b) (pos : 0 < b) {s : Sign} {q : ℝ} (h : s.Holds (a / b) q) :
    M.EndsIf resting n start given circuit V Ps φ χ s q := by
  obtain ⟨c, hc, ht, both⟩ := both
  obtain ⟨c', hc', -, one⟩ := one
  obtain rfl := Option.some.inj (hc.symm.trans hc')
  refine ⟨c, hc, ht, fun ψ hψ results => ?_⟩
  have both : _ = a := both ψ hψ results
  have one : _ = b := one ψ hψ results
  dsimp only
  rw [both, one]; exact ⟨pos, h⟩

/-- A probability that is known has all its ends. -/
theorem Model.Ends.of_eq {M : Model} {resting : List ℕ} {n : ℕ} {start : Start} {given : List (List Op)} {circuit : List Noisy} {V : Values} {Ps : List Product}
    {φ : (ℕ → Bool) → List Bool → Prop} {a : ℝ} (is : M.Ends resting n start given circuit V Ps φ .eq a) {s : Sign} {q : ℝ} (h : s.Holds a q) :
    M.Ends resting n start given circuit V Ps φ s q := by
  obtain ⟨c, hc, ht, is⟩ := is
  refine ⟨c, hc, ht, fun ψ hψ results => ?_⟩
  have is : _ = a := is ψ hψ results
  rw [is]; exact h

/-! ### Events -/

/-- The XOR of some bits. -/
def xorOf (l : List ℕ) (b : ℕ → Bool) : Bool := l.foldr (fun i a => b i ^^ a) false

/-- `P·Q·… ≠ (−1)^(r ⊕ … ⊕ c ⊕ …)`: the numbers of the operators, of the results, and of the bits of the answer. -/
structure Unequal where
  operators : List ℕ
  results : List ℕ
  answer : List ℕ := []
deriving DecidableEq

/-- Is it unequal?  `a` is the XOR of the values of the operators and of the results.  An answer that is not there is unequal to everything. -/
def Unequal.at (u : Unequal) (a : Bool) (c : Option ℕ) : Bool := match u.answer, c with
  | [], _ => a
  | _, none => true
  | l, some c => a ^^ xorOf l c.testBit

/-- Events, made of inequalities by their numbers. -/
inductive Asked.Event
  | unequal (k : ℕ)
  | not (φ : Asked.Event)
  | and (φ χ : Asked.Event)
  | or (φ χ : Asked.Event)
deriving DecidableEq

/-- Does it happen, if the inequality number `k` is `u k`? -/
def Asked.Event.at (u : ℕ → Bool) : Asked.Event → Bool
  | .unequal k => u k
  | .not φ => !φ.at u
  | .and φ χ => φ.at u && χ.at u
  | .or φ χ => φ.at u || χ.at u

/-- What is asked about the final state.  The decoder gets the bits `bits`, each an XOR of results. -/
structure Asked where
  bits : List (List ℕ)
  parts : List Unequal
  event : Asked.Event
  /-- the numbers of the parts with the other sign, `P·Q·… ≠ −(−1)^(…)` -/
  minus : List ℕ := []

/-- The bits that the decoder gets, as a number. -/
def Asked.word (A : Asked) (r : ℕ → Bool) : ℕ := Nat.ofBits fun i : Fin A.bits.length => xorOf A.bits[i] r

/-- Does the event happen?  Bit `k` of `a` is the XOR of the values in part `k`, without the answer. -/
def Asked.at (A : Asked) (a : ℕ) (c : Option ℕ) : Bool := A.event.at fun k => match A.parts[k]? with
  | some u => u.at (a.testBit k) c
  | none => false

/-- What the parts are for the results `r` and the values `v`, without the answer. -/
def Asked.values (A : Asked) (r : ℕ → Bool) (v : List Bool) : ℕ := Nat.ofBits fun k : Fin A.parts.length =>
  xorOf A.parts[k].operators (v.getD · false) ^^ xorOf A.parts[k].results r ^^ decide ((k : ℕ) ∈ A.minus)

/-- The sign of the output `i`: first the bits that the decoder gets, and then the parts -/
def Asked.sign (A : Asked) (i : ℕ) : Bool := decide (A.bits.length ≤ i ∧ i - A.bits.length < A.parts.length ∧ i - A.bits.length ∈ A.minus)

/-- **The event about the results `r` and the values `v`**, if `c ← decoder(bits)` is the answer. -/
def Asked.holds (A : Asked) (decoder : ℕ → Option ℕ) (r : ℕ → Bool) (v : List Bool) : Prop := A.at (A.values r v) (decoder (A.word r)) = true

/-- An event about the bits that a decoder gets, and the values of the parts. -/
def Asked.tells (A : Asked) (φ : ℕ → ℕ → Bool) (r : ℕ → Bool) (v : List Bool) : Prop := φ (A.word r) (A.values r v) = true

/-! ## The operators of the event are measured at the end, without noise -/

theorem lookback_xorOf {K : ℕ} (l : List ℕ) (h : ∀ m ∈ l, m ≤ K) (r : ℕ → Bool) : lookback K (l.map (K - ·)) r = xorOf l r := by
  induction l with
  | nil => rfl
  | cons m l ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    have ih := ih h.2
    simp only [lookback, xorOf, List.map_cons, List.foldr_cons] at ih ⊢
    rw [ih, Nat.sub_sub_self h.1]

theorem xorOf_congr {l : List ℕ} {r r' : ℕ → Bool} (h : ∀ m ∈ l, r m = r' m) : xorOf l r = xorOf l r' := by
  induction l with
  | nil => rfl
  | cons m l ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    have ih := ih h.2
    simp only [xorOf, List.foldr_cons] at ih ⊢
    rw [ih, h.1]

theorem xorOf_map (f : ℕ → ℕ) (l : List ℕ) (r : ℕ → Bool) : xorOf (l.map f) r = xorOf l fun m => r (f m) := by
  induction l with
  | nil => rfl
  | cons m l ih => simp only [xorOf, List.map_cons, List.foldr_cons] at ih ⊢; rw [ih]

theorem xorOf_append (l l' : List ℕ) (r : ℕ → Bool) : xorOf (l ++ l') r = (xorOf l r ^^ xorOf l' r) := by
  induction l with
  | nil => simp [xorOf]
  | cons m l ih => simp only [xorOf, List.cons_append, List.foldr_cons] at ih ⊢; rw [ih, Bool.xor_assoc]

/-- This operation is no detector and no observable. -/
def plain : Op → Bool
  | .detector _ | .observable .. => false
  | _ => true

theorem plain_branches (D : ℕ) {c : List Op} (h : ∀ op ∈ c, plain op = true) (p : Pos) (b : Branch) :
    Clifford.branches D c p b = Clifford.branches 0 c p b ∧ (∀ b' ∈ Clifford.branches 0 c p b, b'.out = b.out) ∧ (after c p).dets = p.dets := by
  induction c generalizing p b with
  | nil => simp [Clifford.branches, after]
  | cons op c ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    have ih := ih h.2
    have one : op.act D p b = op.act 0 p b ∧ (∀ b' ∈ op.act 0 p b, b'.out = b.out) ∧ (op.next p).dets = p.dets := by
      cases op with
      | detector ks => simp [plain] at h
      | observable j ks P => simp [plain] at h
      | _ => simp [Op.act, Op.next, Branch.measure, Branch.reset]
    refine ⟨?_, ?_, ?_⟩
    · simp only [Clifford.branches, one.1]
      exact List.flatMap_congr fun b' _ => (ih _ _).1
    · intro b' hb'
      simp only [Clifford.branches, List.mem_flatMap] at hb'
      obtain ⟨a, ha, hb'⟩ := hb'
      rw [(ih _ _).2.1 b' hb', one.2.1 a ha]
    · exact ((ih (op.next p) b).2.2).trans one.2.2

/-- Detectors and observables that compare the results of the measurements at the end with what is asked. -/
def asking (L L' : List (List ℕ)) : List Op := L.map .detector ++ L'.zipIdx.map fun x => .observable x.2 x.1 []

theorem detectors_branches (D : ℕ) (L : List (List ℕ)) (p : Pos) (b : Branch) : Clifford.branches D (L.map .detector) p b =
      [⟨b.recs, fun i => b.out i ^^ (decide (p.dets ≤ i) && lookback p.recs (L.getD (i - p.dets) []) b.recs), b.state⟩] ∧
    after (L.map .detector) p = { p with dets := p.dets + L.length } := by
  induction L generalizing p b with
  | nil => simp [Clifford.branches, after, lookback]
  | cons ks L ih =>
    obtain ⟨h1, h2⟩ := ih { p with dets := p.dets + 1 } { b with out := toggle b.out p.dets (lookback p.recs ks b.recs) }
    refine ⟨?_, ?_⟩
    · rw [List.map_cons, Clifford.branches]
      simp only [Op.act, Op.next, List.flatMap_cons, List.flatMap_nil, List.append_nil, h1, List.cons.injEq, Branch.mk.injEq, and_true, true_and]
      funext i
      simp only [toggle, only]
      by_cases e : i = p.dets
      · subst e; simp
      · by_cases h : p.dets + 1 ≤ i
        · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
          simp [show p.dets + 1 + k - p.dets = k + 1 by omega, show p.dets ≤ p.dets + 1 + k by omega, show p.dets + 1 + k ≠ p.dets by omega]
        · simp [h, e, show ¬ p.dets ≤ i by omega]
    · show after (L.map .detector) (Op.next (.detector ks) p) = _
      simp only [Op.next, h2, List.length_cons]; congr 1; omega

theorem observables_branches (D : ℕ) (L : List (List ℕ)) (s : ℕ) (p : Pos) (b : Branch) :
    Clifford.branches D ((L.zipIdx s).map fun x => .observable x.2 x.1 []) p b =
      [⟨b.recs, fun i => b.out i ^^ (decide (D + s ≤ i) && lookback p.recs (L.getD (i - (D + s)) []) b.recs), b.state⟩] := by
  induction L generalizing s b with
  | nil => simp [Clifford.branches, lookback]
  | cons ks L ih =>
    rw [List.zipIdx_cons, List.map_cons, Clifford.branches]
    simp only [Op.act, Op.next, List.flatMap_cons, List.flatMap_nil, List.append_nil, ih, List.cons.injEq, Branch.mk.injEq, and_true, true_and]
    funext i
    simp only [toggle, only]
    by_cases e : i = D + s
    · subst e; simp
    · by_cases h : D + (s + 1) ≤ i
      · obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
        simp [show D + (s + 1) + k - (D + s) = k + 1 by omega, show D + s ≤ D + (s + 1) + k by omega, show D + (s + 1) + k ≠ D + s by omega]
      · simp [h, e, show ¬ D + s ≤ i by omega]

/-- The results after `v` has been measured, from number `k` on. -/
def record (r : ℕ → Bool) (k : ℕ) (v : List Bool) : ℕ → Bool := fun m => r m ^^ (decide (k ≤ m) && v.getD (m - k) false)

theorem record_nil (r : ℕ → Bool) (k : ℕ) : record r k [] = r := by funext m; simp [record]

theorem record_cons (r : ℕ → Bool) (k : ℕ) (b : Bool) (v : List Bool) : record (toggle r k b) (k + 1) v = record r k (b :: v) := by
  funext m
  simp only [record, toggle, only]
  by_cases e : m = k
  · subst e; simp
  · by_cases h : k + 1 ≤ m
    · obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le h
      simp [show k + 1 + j - k = j + 1 by omega, show k ≤ k + 1 + j by omega, show k + 1 + j ≠ k by omega]
    · simp [h, e, show ¬ k ≤ m by omega]

theorem after_measures (Ps : List Product) (p : Pos) : after (Ps.map (Op.measure false)) p = { p with recs := p.recs + Ps.length } := by
  induction Ps generalizing p with
  | nil => rfl
  | cons P Ps ih =>
    show after (Ps.map _) (Op.next (.measure false P) p) = _
    rw [ih]; simp only [Op.next, List.length_cons]; congr 1; omega

/-- **The reading lemma**: `ℙ[φ]` of the state itself is what one gets if one measures the operators at the end, without noise. -/
theorem reading {n D : ℕ} {L : List Op} {g : (ℕ → Bool) → (ℕ → Bool) → ℕ → Bool} (Ps : List Product) (p : Pos) (b : Branch) (Ψ : (ℕ → Bool) → Prop)
    [DecidablePred Ψ] (hL : ∀ b', Clifford.branches D L (after (Ps.map (Op.measure false)) p) b' = [⟨b'.recs, g b'.recs b'.out, b'.state⟩]) :
    Clifford.weight n (fun _ o => if Ψ o then 1 else 0) (Clifford.branches D (Ps.map (Op.measure false) ++ L) p b) =
      part n Ps (fun v => Ψ (g (record b.recs p.recs v) b.out)) b.state := by
  induction Ps generalizing p b with
  | nil =>
    have := hL b
    simp only [List.map_nil, List.nil_append, after, List.foldl_nil] at this ⊢
    rw [this, part, record_nil]
    simp only [Clifford.weight, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero]
    split_ifs <;> simp
  | cons P Ps ih =>
    have h : ∀ v, Clifford.branches D L (after (Ps.map (Op.measure false)) (Op.next (.measure false P) p)) v = [⟨v.recs, g v.recs v.out, v.state⟩] := hL
    simp only [List.map_cons, List.cons_append, Clifford.branches, Op.act, List.flatMap_cons, List.flatMap_nil, List.append_nil, weight_append]
    rw [ih _ _ h, ih _ _ h, part]
    simp only [Branch.measure, Op.next, record_cons]
    rfl

theorem part_all {n : ℕ} (Ps : List Product) (h : ∀ P ∈ Ps, ∀ a ∈ P, a.qubit < n) (ψ : Clifford.State) :
    part n Ps (fun _ => True) ψ = 4 ^ Ps.length * norm n ψ := by
  induction Ps generalizing ψ with
  | nil => simp [part]
  | cons P Ps ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    have := norm_mix h.1 (c := 1) (by decide) ψ
    rw [part, ih h.2, ih h.2, ← mul_add, this, List.length_cons, pow_succ]; ring

/-! ### What is asked, as outputs -/

theorem asking_branches {D : ℕ} (L L' : List (List ℕ)) (p : Pos) (hp : p.dets = 0) (b : Branch) : Clifford.branches D (asking L L') p b =
    [⟨b.recs, fun i => (b.out i ^^ lookback p.recs (L.getD i []) b.recs) ^^ (decide (D ≤ i) && lookback p.recs (L'.getD (i - D) []) b.recs), b.state⟩] := by
  obtain ⟨h1, h2⟩ := detectors_branches D L p b
  rw [asking, branches_append, h1, h2, List.flatMap_cons, List.flatMap_nil, List.append_nil]
  exact (observables_branches D L' 0 _ _).trans (by simp [hp])

/-- The measurements at the end, and what they are compared with.  There are `base` results before. -/
def Asked.tail (A : Asked) (Ps : List Product) (base : ℕ) : List Op := Ps.map (Op.measure false) ++
  asking (A.bits.map fun l => l.map (base + Ps.length - ·)) (A.parts.map fun u => (u.operators.map (base + ·) ++ u.results).map (base + Ps.length - ·))

/-- All numbers in it are numbers of results and of operators. -/
def Asked.fits (A : Asked) (base m : ℕ) : Bool := A.bits.all (fun l => l.all fun i => decide (i < base)) &&
  A.parts.all fun u => (u.operators.all fun i => decide (i < m)) && u.results.all fun i => decide (i < base)

/-- An event for the outputs `w`: first the bits that the decoder gets, and then the parts without the answer. -/
def Asked.reads (A : Asked) (φ : ℕ → ℕ → Bool) (w : ℕ) : Bool := φ (w % 2 ^ A.bits.length) (w / 2 ^ A.bits.length)
/-- The event of the assertion for the outputs `w`. -/
def Asked.of (A : Asked) (decoder : ℕ → Option ℕ) (w : ℕ) : Bool := A.at (w / 2 ^ A.bits.length) (decoder (w % 2 ^ A.bits.length))

theorem ofBits_split {D K : ℕ} (o : ℕ → Bool) : Nat.ofBits (fun i : Fin (D + K) => o i) % 2 ^ D = Nat.ofBits (fun i : Fin D => o i) ∧
    Nat.ofBits (fun i : Fin (D + K) => o i) / 2 ^ D = Nat.ofBits fun i : Fin K => o (D + i) := by
  constructor <;> refine Nat.eq_of_testBit_eq fun i => ?_
  · rw [Nat.testBit_mod_two_pow, Nat.testBit_ofBits, Nat.testBit_ofBits]
    by_cases h : i < D
    · simp [h, show i < D + K by omega]
    · simp [h]
  · rw [Nat.testBit_div_two_pow, Nat.testBit_ofBits, Nat.testBit_ofBits]
    by_cases h : i < K
    · simp [h, Nat.add_comm]
    · simp [h, show ¬ i + D < D + K by omega]

/-- The outputs say if the event happens. -/
theorem Asked.reads_right (A : Asked) (φ : ℕ → ℕ → Bool) {base m : ℕ} (fits : A.fits base m = true) {r : ℕ → Bool} (none : ∀ i, base ≤ i → r i = false)
    (v : List Bool) :
    let o : ℕ → Bool := fun i => lookback (base + m) ((A.bits.map fun l => l.map (base + m - ·)).getD i []) (record r base v) ^^
      (decide (A.bits.length ≤ i) &&
        lookback (base + m) ((A.parts.map fun u => (u.operators.map (base + ·) ++ u.results).map (base + m - ·)).getD (i - A.bits.length) []) (record r base v)) ^^ A.sign i
    A.reads φ (Nat.ofBits fun i : Fin (A.bits.length + A.parts.length) => o i) = true ↔ A.tells φ r v := by
  intro o
  simp only [Asked.fits, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at fits
  obtain ⟨f1, f2⟩ := fits
  obtain ⟨e1, e2⟩ := ofBits_split (D := A.bits.length) (K := A.parts.length) o
  have old : ∀ l : List ℕ, (∀ i ∈ l, i < base) → xorOf l (record r base v) = xorOf l r := fun l h => xorOf_congr fun i hi => by
    simp [record, show ¬ base ≤ i by have := h i hi; omega]
  have bits : Nat.ofBits (fun i : Fin A.bits.length => o i) = A.word r := by
    refine congrArg Nat.ofBits (funext fun i => ?_)
    have mem : A.bits[i] ∈ A.bits := List.getElem_mem _
    have h : (A.bits.map fun l => l.map (base + m - ·)).getD i [] = A.bits[i].map (base + m - ·) := by simp
    simp only [o, h, Asked.sign, show ¬ A.bits.length ≤ i by omega, decide_false, false_and, Bool.false_and, Bool.xor_false]
    rw [lookback_xorOf _ fun j hj => by have := f1 _ mem j hj; omega, old _ (f1 _ mem)]
  have parts : Nat.ofBits (fun i : Fin A.parts.length => o (A.bits.length + i)) = A.values r v := by
    refine congrArg Nat.ofBits (funext fun i => ?_)
    have mem : A.parts[i] ∈ A.parts := List.getElem_mem _
    obtain ⟨g1, g2⟩ := f2 _ mem
    have h : (A.bits.map fun l => l.map (base + m - ·)).getD (A.bits.length + i) [] = [] := by simp
    have h' : (A.parts.map fun u => (u.operators.map (base + ·) ++ u.results).map (base + m - ·)).getD i [] =
      (A.parts[i].operators.map (base + ·) ++ A.parts[i].results).map (base + m - ·) := by simp
    simp only [o, h, Asked.sign, Nat.add_sub_cancel_left, h', Nat.le_add_right, decide_true, Bool.true_and, true_and, i.2]
    congr 1
    rw [lookback_xorOf _ fun j hj => by
      rcases List.mem_append.1 hj with hj | hj
      · obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hj; have := g1 k hk; show base + k ≤ _; omega
      · have := g2 j hj; omega]
    rw [xorOf_append, old _ g2, xorOf_map]
    simp only [lookback, List.foldr_nil, Bool.false_xor]
    congr 1
    exact xorOf_congr fun j _ => by simp [record, none (base + j) (by omega)]
  rw [Asked.reads, e1, e2, bits, parts, Asked.tells]

/-- No result is there before it is measured. -/
theorem results_later (D : ℕ) {c : List Op} {p : Pos} {b : Branch} (h0 : 0 < p.recs) (none : ∀ m, p.recs ≤ m → b.recs m = false) :
    ∀ b' ∈ Clifford.branches D c p b, ∀ m, (after c p).recs ≤ m → b'.recs m = false := by
  induction c generalizing p b with
  | nil =>
    intro b' hb'
    obtain rfl := List.mem_singleton.1 hb'
    exact none
  | cons op c ih =>
    intro b' hb'
    simp only [Clifford.branches, List.mem_flatMap] at hb'
    obtain ⟨a, ha, hb'⟩ := hb'
    have more : p.recs ≤ (op.next p).recs := recs_le [op] p
    refine ih (p := op.next p) (b := a) (h0.trans_le more) ?_ b' hb'
    have new (v : Bool) : ∀ m, p.recs + 1 ≤ m → toggle b.recs p.recs v m = false := fun m hm => by
      simp [toggle, only, none m (by omega), show m ≠ p.recs by omega]
    cases op with
    | measure neg P =>
      simp only [Op.act, List.mem_cons, List.not_mem_nil, or_false] at ha
      rcases ha with rfl | rfl <;> exact new _
    | pad v => obtain rfl := List.mem_singleton.1 ha; exact new _
    | reset q =>
      simp only [Op.act, List.mem_cons, List.not_mem_nil, or_false] at ha
      rcases ha with rfl | rfl <;> exact none
    | flip =>
      obtain rfl := List.mem_singleton.1 ha
      intro m hm
      have hm : p.recs ≤ m := hm
      simp [toggle, only, none m hm, show m ≠ p.recs - 1 by omega]
    | _ => obtain rfl := List.mem_singleton.1 ha; exact none

/-- The whole circuit: what is known, the program with these errors, and the measurements at the end. -/
def whole (n : ℕ) (start : Start) (c : List Step) (tail : List Op) (E : Errors) : List Op :=
  (start.map fun x => .pad x.2) ++ withErrors n E 0 c ++ tail

open Classical in
/-- **From the final state to the circuit with measurements at the end.** -/
theorem born_mean {n : ℕ} {start : Start} {c : List Step} {Ps : List Product} {A : Asked} (φ : ℕ → ℕ → Bool) (E : Errors) {base : ℕ}
    (hb : (after ((start.map fun x => .pad x.2) ++ withErrors n E 0 c)).recs = base) (some : 0 < start.length)
    (simple : ∀ op ∈ withErrors n E 0 c, plain op = true) (physical : ∀ P ∈ Ps, ∀ a ∈ P, a.qubit < n) (fits : A.fits base Ps.length = true)
    (ψ : Clifford.State) : born n Ps (A.tells φ) (finalState n start c E ψ) =
      mean n (whole n start c (A.tail Ps base) E) ψ fun _ o =>
        if A.reads φ (Nat.ofBits fun i : Fin (A.bits.length + A.parts.length) => o i ^^ A.sign i) = true then 1 else 0 := by
  set W := (start.map fun x => (.pad x.2 : Op)) ++ withErrors n E 0 c with hW
  have simple : ∀ op ∈ W, plain op = true := fun op h => by
    rcases List.mem_append.1 h with h | h
    · obtain ⟨x, -, rfl⟩ := List.mem_map.1 h; rfl
    · exact simple op h
  set b₀ : Branch := ⟨fun _ => false, fun _ => false, ψ⟩ with hb₀
  have dets : ∀ (Ps : List Product) (L L' : List (List ℕ)) (p : Pos), (after (Ps.map (Op.measure false) ++ asking L L') p).dets = p.dets + L.length := fun Ps L L' p => by
    have obs : ∀ (M : List (List ℕ × ℕ)) p, after (M.map fun x => (.observable x.2 x.1 [] : Op)) p = p := fun M => by
      induction M with
      | nil => exact fun _ => rfl
      | cons x M ih => exact fun p => ih _
    rw [asking, after_append, after_append, after_measures, (detectors_branches 0 L _ b₀).2, obs]
  have hD : (after (whole n start c (A.tail Ps base) E)).dets = A.bits.length := by
    rw [whole, ← hW, after_append, Asked.tail, dets, (plain_branches 0 simple {} b₀).2.2]; simp
  have hdets : (after W).dets = 0 := (plain_branches 0 simple {} b₀).2.2
  -- the branches before the measurements at the end
  have split : Clifford.branches A.bits.length (whole n start c (A.tail Ps base) E) {} b₀ =
      (finalState n start c E ψ).flatMap (Clifford.branches A.bits.length (A.tail Ps base) (after W)) := by
    rw [whole, ← hW, branches_append, (plain_branches _ simple {} b₀).1]; rfl
  have facts : ∀ b ∈ finalState n start c E ψ, b.out = (fun _ => false) ∧ ∀ m, base ≤ m → b.recs m = false := fun b hb' => by
    refine ⟨(plain_branches 0 simple {} b₀).2.1 b hb', ?_⟩
    rw [finalState, ← hW] at hb'
    -- the first operation is a value that is known
    obtain ⟨x, rest, e⟩ : ∃ x rest, start = x :: rest := List.exists_cons_of_length_pos some
    have e' : W = .pad x.2 :: ((rest.map fun x => .pad x.2) ++ withErrors n E 0 c) := by rw [hW, e]; rfl
    rw [e'] at hb' hb
    simp only [Clifford.branches, Op.act, List.flatMap_cons, List.flatMap_nil, List.append_nil] at hb'
    have := results_later 0 (p := Op.next (.pad x.2) {}) (by simp [Op.next]) (fun m hm => by
      have hm : 1 ≤ m := hm
      simp [toggle, only, show m ≠ 0 by omega]) b hb'
    intro m hm
    exact this m (hb ▸ hm)
  -- one branch
  have key : ∀ (Ψ : ℕ → Prop) [DecidablePred Ψ], ∀ b ∈ finalState n start c E ψ,
      Clifford.weight n (fun _ o => if Ψ (Nat.ofBits fun i : Fin (A.bits.length + A.parts.length) => o i ^^ A.sign i) then 1 else 0)
        (Clifford.branches A.bits.length (A.tail Ps base) (after W) b) =
      part n Ps (fun v => Ψ (Nat.ofBits fun i : Fin (A.bits.length + A.parts.length) =>
        lookback (base + Ps.length) ((A.bits.map fun l => l.map (base + Ps.length - ·)).getD i []) (record b.recs base v) ^^
        (decide (A.bits.length ≤ i) && lookback (base + Ps.length) ((A.parts.map fun u =>
          (u.operators.map (base + ·) ++ u.results).map (base + Ps.length - ·)).getD (i - A.bits.length) []) (record b.recs base v)) ^^ A.sign i)) b.state := fun Ψ _ b hb' => by
    have := reading (n := n) (D := A.bits.length) (L := asking (A.bits.map fun l => l.map (base + Ps.length - ·))
        (A.parts.map fun u => (u.operators.map (base + ·) ++ u.results).map (base + Ps.length - ·)))
      (g := fun r o i => (o i ^^ lookback (after (Ps.map (Op.measure false)) (after W)).recs ((A.bits.map fun l => l.map (base + Ps.length - ·)).getD i []) r) ^^
        (decide (A.bits.length ≤ i) && lookback (after (Ps.map (Op.measure false)) (after W)).recs ((A.parts.map fun u =>
          (u.operators.map (base + ·) ++ u.results).map (base + Ps.length - ·)).getD (i - A.bits.length) []) r)) Ps (after W) b (fun o => Ψ (Nat.ofBits fun i : Fin (A.bits.length + A.parts.length) => o i ^^ A.sign i))
      (fun b' => asking_branches (D := A.bits.length) (A.bits.map fun l => l.map (base + Ps.length - ·))
        (A.parts.map fun u => (u.operators.map (base + ·) ++ u.results).map (base + Ps.length - ·)) (after (Ps.map (Op.measure false)) (after W))
        (by rw [after_measures]; exact hdets) b')
    rw [Asked.tail, this, (facts b hb').1, after_measures]
    simp only [hb, Bool.false_xor]
  have sum : ∀ (φ : (ℕ → Bool) → (ℕ → Bool) → ℤ) (l : List Branch) (F : Branch → List Branch) (G : Branch → ℤ),
      (∀ b ∈ l, Clifford.weight n φ (F b) = G b) → Clifford.weight n φ (l.flatMap F) = (l.map G).sum := fun φ l F G => by
    induction l with
    | nil => intro _; rfl
    | cons b l ih =>
      intro h
      simp only [List.mem_cons, forall_eq_or_imp] at h
      rw [List.flatMap_cons, weight_append, h.1, ih h.2, List.map_cons, List.sum_cons]
  have top := sum _ _ _ _ (key fun w => A.reads φ w = true)
  have bottom := sum _ _ _ _ (key fun _ => True)
  simp only [if_true, part_all Ps physical] at bottom
  rw [mean]
  simp only [hD]
  rw [split, top, bottom, born, List.sum_map_mul_left]
  push_cast
  congr 2
  refine congrArg _ (List.map_congr_left fun b hb' => ?_)
  congr 1
  funext v
  exact propext (A.reads_right φ fits (facts b hb').2 v).symm

/-! ### What single errors flip -/

/-- What single errors flip, for every line and for the end, if `tail` comes after the circuit.  See `look`. -/
def lookTo (D : ℕ) (tail : List Op) : List Step → Pos → List Seen
  | [], p => [{ before := (goBack D tail p {}).2 }]
  | s :: c, p =>
    let l := lookTo D tail c (after s.second (after s.first p))
    let inside := (goBack D s.second (after s.first p) (l.headD {}).before).2
    match goBack D s.first p inside with
    | (results, before) => ⟨before, inside, results⟩ :: l

open Clifford.Frame in
theorem lookTo_right {D n : ℕ} {tail : List Op} {c : List Step} (h : IsIdeal (allOps c ++ tail)) (hw : Paired (allOps c ++ tail)) (E : Errors) (i j : ℕ)
    (p : Pos) : ((lookTo D tail c p).headD {}).before.Right D (allOps c ++ tail) p ∧
      bit ((run D (withErrors n E i c ++ tail) p 0).out j) = effect n E i (lookTo D tail c p) j := by
  induction c generalizing i p with
  | nil =>
    have h' : IsIdeal tail := h
    have r₀ : ({} : Sens).Right D [] (after tail p) := sens_right (D := D) (c := []) (by simp [IsIdeal]) (by simp [Paired]) _
    obtain ⟨r, -⟩ := goBack_right (by simp [IsIdeal]) E i j h' hw r₀ 0
    rw [List.append_nil] at r
    refine ⟨r, ?_⟩
    have := errorsAt_right r h' E ⟨i, false⟩ n j
    rw [show lookTo D tail [] p = [{ before := (goBack D tail p {}).2 }] from rfl, effect_cons]
    simp only [effect, List.length_nil, Finset.range_zero, Finset.sum_empty, add_zero, ofLine, ofGap_empty, ofResults, withErrors]
    rw [run_split (ideal_eq h'), after_errorsAt, this, run_zero D h']
    exact add_zero _
  | cons s c ih =>
    rw [allOps_cons, List.append_assoc, List.append_assoc] at h hw
    have h1 : IsIdeal s.first := fun o ho => h o (by simp [ho])
    have h2 : IsIdeal s.second := fun o ho => h o (by simp [ho])
    have h3 : IsIdeal (allOps c ++ tail) := fun o ho => h o (by simp at ho ⊢; tauto)
    have h3' : IsIdeal (allOps c) := fun o ho => h o (by simp [ho])
    have h3'' : IsIdeal tail := fun o ho => h o (by simp [ho])
    have h4 : IsIdeal (s.second ++ (allOps c ++ tail)) := fun o ho => h o (by simp at ho ⊢; tauto)
    have w1 : Paired s.first := fun g a b ho => hw g a b (by simp [ho])
    have w2 : Paired s.second := fun g a b ho => hw g a b (by simp [ho])
    have w3 : Paired (allOps c ++ tail) := fun g a b ho => hw g a b (by simp at ho ⊢; tauto)
    set p1 := after s.first p with hp1
    set p2 := after s.second p1 with hp2
    obtain ⟨r2, e2⟩ := ih h3 w3 (i + 1) p2
    obtain ⟨r1, -⟩ := goBack_right h3 E i j h2 w2 (p := p1) r2 0
    obtain ⟨r0, e0⟩ := goBack_right h4 E i j h1 w1 (p := p) r1 0
    have hl : lookTo D tail (s :: c) p = ⟨(goBack D s.first p (goBack D s.second p1 ((lookTo D tail c p2).headD {}).before).2).2,
        (goBack D s.second p1 ((lookTo D tail c p2).headD {}).before).2, (goBack D s.first p (goBack D s.second p1 ((lookTo D tail c p2).headD {}).before).2).1⟩ ::
        lookTo D tail c p2 := rfl
    rw [hl, effect_cons, allOps_cons, List.append_assoc, List.append_assoc]
    refine ⟨r0, ?_⟩
    have hs : ideal (s.second ++ (withErrors n E (i + 1) c ++ tail)) = s.second ++ (allOps c ++ tail) := by
      rw [ideal_append, ideal_append, ideal_eq h2, ideal_withErrors h3', ideal_eq h3'']
    have hs1 : ideal (errorsAt E ⟨i, true⟩ n ++ (s.second ++ (withErrors n E (i + 1) c ++ tail))) = s.second ++ (allOps c ++ tail) := by
      rw [ideal_append, ideal_errorsAt, hs]; rfl
    have hs0 : ideal (misread E i 0 s.first ++ (errorsAt E ⟨i, true⟩ n ++ (s.second ++ (withErrors n E (i + 1) c ++ tail)))) =
        s.first ++ (s.second ++ (allOps c ++ tail)) := by rw [ideal_append, ideal_misread h1, hs1]
    have a0 := errorsAt_right r0 (fun o ho => h o (by simpa using ho)) E ⟨i, false⟩ n j
    have a1 := errorsAt_right r1 h4 E ⟨i, true⟩ n j
    simp only [withErrors, List.append_assoc]
    rw [run_split hs0, after_errorsAt, a0, run_split hs1, after_misread h1, e0, run_split hs, after_errorsAt, a1, run_append D s.second, run_zero D h2, e2, ofLine]
    ring

/-! ### The probability of the event is a sum over the errors -/

theorem withErrors_plain {n : ℕ} {c : List Step} (h : ∀ op ∈ allOps c, plain op = true) (E : Errors) (i : ℕ) : ∀ op ∈ withErrors n E i c, plain op = true := by
  have fault : ∀ op : Op, op.isFault = true → plain op = true := fun op => by cases op <;> simp [Op.isFault, plain]
  induction c generalizing i with
  | nil => exact fun op h => fault op (errorsAt_fault op h).1
  | cons s c ih =>
    simp only [allOps_cons, List.mem_append] at h
    intro op hop
    simp only [withErrors, List.mem_append] at hop
    rcases hop with hop | hop | hop | hop | hop
    · exact fault op (errorsAt_fault op hop).1
    · rcases misread_mem hop with hop | rfl
      · exact h op (.inl hop)
      · rfl
    · exact fault op (errorsAt_fault op hop).1
    · exact h op (.inr (.inl hop))
    · exact ih (fun o ho => h o (.inr (.inr ho))) _ op hop

/-- Without errors, in each course of events that can happen all bits that the decoder gets are 0, and no part of the event is unequal. -/
def Asked.Quiet (A : Asked) (n : ℕ) (start : Start) (c : List Step) (Ps : List Product) : Prop :=
  let first := start.map fun x => (.pad x.2 : Op)
  ∀ ψ, start.Of n ψ → ∀ b ∈ Clifford.branches A.bits.length (first ++ allOps c ++ A.tail Ps (after (first ++ allOps c)).recs) {}
    ⟨fun _ => false, fun _ => false, ψ⟩, norm n b.state ≠ 0 → ∀ i, b.out i = A.sign i

theorem factors_ne {n : ℕ} {c : List Op} (h : ∀ op ∈ c, op.physical n) : (c.map Op.factor).foldr (· * ·) 1 ≠ 0 := by
  induction c with
  | nil => simp
  | cons op c ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    rw [List.map_cons, List.foldr_cons]
    refine Int.mul_ne_zero ?_ (ih h.2)
    have hop := h.1
    cases op with
    | gate1 g q => exact Int.ofNat_ne_zero.2 (table_scale g hop.1)
    | gate2 g a b => exact Int.ofNat_ne_zero.2 (table_scale g hop.1)
    | _ => simp [Op.factor]

open Classical in
/-- With the errors `E`, the outputs are what `E` flips, if they are `s` without errors. -/
theorem mean_whole {n : ℕ} {start : Start} {c : List Step} {tail : List Op} (h : IsIdeal (allOps c ++ tail)) (hw : Paired (allOps c ++ tail))
    (physical : ∀ op ∈ allOps c ++ tail, op.physical n) {ψ : Clifford.State} (hψ : norm n ψ ≠ 0) {D : ℕ} {s : ℕ → Bool}
    (hD : (after (start.map (fun x => (.pad x.2 : Op)) ++ allOps c ++ tail)).dets = D)
    (quiet : ∀ b ∈ Clifford.branches D (start.map (fun x => (.pad x.2 : Op)) ++ allOps c ++ tail) {} ⟨fun _ => false, fun _ => false, ψ⟩,
      norm n b.state ≠ 0 → ∀ i, b.out i = s i) (E : Errors) (N : ℕ) (Ψ : ℕ → Prop) :
    mean n (whole n start c tail E) ψ (fun _ o => if Ψ (Nat.ofBits fun i : Fin N => o i ^^ s i) then 1 else 0) =
      if Ψ (Nat.ofBits fun i : Fin N => decide (effect n E 0 (lookTo D tail c (after (start.map fun x => (.pad x.2 : Op)))) i = 1)) then 1 else 0 := by
  have h1 : IsIdeal (allOps c) := fun o ho => h o (by simp [ho])
  have h2 : IsIdeal tail := fun o ho => h o (by simp [ho])
  set first := start.map fun x => (.pad x.2 : Op) with hf
  have h0 : IsIdeal first := fun o ho => by obtain ⟨x, -, rfl⟩ := List.mem_map.1 ho; rfl
  have p0 : ∀ op ∈ first, op.physical n := fun o ho => by obtain ⟨x, -, rfl⟩ := List.mem_map.1 ho; trivial
  have hi : ideal (whole n start c tail E) = first ++ allOps c ++ tail := by
    rw [whole, ideal_append, ideal_append, ideal_withErrors h1, ideal_eq h2, ← hf, ideal_eq h0]
  have p1 : ∀ op ∈ whole n start c tail E, op.physical n := fun op hop => by
    simp only [whole, List.mem_append] at hop
    rcases hop with (hop | hop) | hop
    · exact p0 op hop
    · exact (withErrors_mem hop).elim (fun h => physical op (by simp [h])) id
    · exact physical op (by simp [hop])
  have p2 : ∀ op ∈ first ++ allOps c ++ tail, op.physical n := fun op hop => p1 op (by
    rw [← hi] at hop; exact (List.mem_filter.1 hop).1)
  have flips : ∀ i, (Clifford.faults (whole n start c tail E)).out i = decide (effect n E 0 (lookTo D tail c (after first)) i = 1) := fun i => by
    rw [Clifford.faults, ← after_ideal, hi, hD, whole, ← hf, List.append_assoc, run_append, run_zero D h0, ← bit_one (Clifford.Frame.out _ i),
      (lookTo_right h hw E 0 i (after first)).2]
  rw [mean_faults p1, hi, mean]
  simp only [hD, flips]
  have total := weight_total D p2 {} ⟨fun _ => false, fun _ => false, ψ⟩
  have ne : Clifford.weight n (fun _ _ => 1) (Clifford.branches D (first ++ allOps c ++ tail) {} ⟨fun _ => false, fun _ => false, ψ⟩) ≠ 0 := by
    rw [total]; exact Int.mul_ne_zero (factors_ne p2) hψ
  revert quiet ne
  generalize Clifford.branches D (first ++ allOps c ++ tail) {} ⟨fun _ => false, fun _ => false, ψ⟩ = l
  intro quiet ne
  set x : ℤ := if Ψ (Nat.ofBits fun i : Fin N => decide (effect n E 0 (lookTo D tail c (after first)) i = 1)) then 1 else 0 with hx
  have same : Clifford.weight n (fun _ o => if Ψ (Nat.ofBits fun i : Fin N => (o i ^^ decide (effect n E 0 (lookTo D tail c (after first)) i = 1)) ^^ s i) then 1 else 0) l =
      x * Clifford.weight n (fun _ _ => 1) l := by
    clear ne
    induction l with
    | nil => simp [Clifford.weight]
    | cons b l ih =>
      simp only [List.mem_cons, forall_eq_or_imp] at quiet
      have ih := ih quiet.2
      simp only [Clifford.weight, List.map_cons, List.sum_cons] at ih ⊢
      rw [ih, mul_add]
      congr 1
      by_cases z : norm n b.state = 0
      · simp [z]
      · have same : ∀ i, ((b.out i ^^ decide (effect n E 0 (lookTo D tail c (after first)) i = 1)) ^^ s i) = decide (effect n E 0 (lookTo D tail c (after first)) i = 1) := fun i => by
          rw [quiet.1 z i]; cases s i <;> simp
        simp only [same, hx, one_mul]
  rw [same]
  have ne' : ((Clifford.weight n (fun _ _ => 1) l : ℤ) : ℚ) ≠ 0 := by exact_mod_cast ne
  push_cast
  rw [mul_div_cancel_right₀ _ ne', hx]
  split_ifs <;> simp

open Classical in
/-- A sum over all errors, if only their effect `F` counts. -/
theorem sum_effects {B : Type*} [Fintype B] (μ : PMF Errors) (F : Errors → B) (g : B → ℝ) :
    ∑' E, (μ E).toReal * g (F E) = ∑ y, g y * (μ.map F y).toReal := by
  have summable : Summable fun E => (μ E).toReal := ENNReal.summable_toReal (by rw [μ.tsum_coe]; exact ENNReal.one_ne_top)
  simp only [← sum_law, ← tsum_mul_left]
  rw [← Summable.tsum_finsetSum]
  · refine tsum_congr fun E => ?_
    simp [Finset.sum_ite_eq, mul_comm]
  · intro y _
    refine Summable.mul_left _ (summable.of_nonneg_of_le (fun E => ?_) fun E => ?_)
    · split_ifs <;> simp
    · split_ifs <;> simp

/-- The errors of a circuit, and what each of them flips: the bits that the decoder gets, and the parts of the event.  `none`: this
circuit cannot be treated here. -/
def Asked.table (A : Asked) (n : ℕ) (start : Start) (given : List (List Op)) (circuit : List Noisy) (Ps : List Product) : Option (List Fault) :=
  (steps given (clean circuit)).bind fun c =>
    let first := start.map fun x => (.pad x.2 : Op)
    let base := (after (first ++ allOps c)).recs
    let tail := A.tail Ps base
    if (∀ op ∈ allOps c ++ tail, op.isFault = false ∧ op.physical n) ∧ (∀ op ∈ allOps c, plain op = true) ∧ 0 < start.length ∧
        A.fits base Ps.length = true ∧ together Ps = true ∧ (reports circuit).isEmpty = true ∧ (sources circuit).all (·.below n) = true then
      some (rowsOf (lookTo A.bits.length tail c (after first)) 0 (sources circuit) 0)
    else none

/-- What the errors `E` flip: first the bits that the decoder gets, then the parts of the event. -/
def Asked.flips (A : Asked) (n : ℕ) (start : Start) (c : List Step) (Ps : List Product) (E : Errors) : ℕ :=
  let first := start.map fun x => (.pad x.2 : Op)
  Nat.ofBits fun i : Fin (A.bits.length + A.parts.length) =>
    decide (effect n E 0 (lookTo A.bits.length (A.tail Ps (after (first ++ allOps c)).recs) c (after first)) i = 1)

/-- **The final state with the errors `E`**: the bits and the values are those that `E` flips.  So the event happens with the probability 1 or 0,
whatever the decoder is. -/
theorem Asked.told {n : ℕ} {start : Start} {given : List (List Op)} {circuit : List Noisy} {Ps : List Product} {A : Asked} {T : List Fault}
    (table : A.table n start given circuit Ps = some T) {c : List Step} (hc : steps given (clean circuit) = some c) (quiet : A.Quiet n start c Ps)
    (φ : ℕ → ℕ → Bool) {ψ : Clifford.State} (hψ : start.Of n ψ) (E : Errors) :
    born n Ps (A.tells φ) (finalState n start c E ψ) = if A.reads φ (A.flips n start c Ps E) = true then 1 else 0 := by
  classical
  unfold Asked.table at table
  rw [hc, Option.bind_some] at table
  simp only at table
  split_ifs at table with h1
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := h1
  have hp : ∀ op ∈ allOps c ++ A.tail Ps (after ((start.map fun x => (.pad x.2 : Op)) ++ allOps c)).recs, op.physical n := fun op hop => (h1 op hop).2
  have hi : IsIdeal (allOps c ++ A.tail Ps (after ((start.map fun x => (.pad x.2 : Op)) ++ allOps c)).recs) := fun op hop => (h1 op hop).1
  have hi' : IsIdeal (allOps c) := fun o ho => hi o (by simp [ho])
  have hw : Paired (allOps c ++ A.tail Ps (after ((start.map fun x => (.pad x.2 : Op)) ++ allOps c)).recs) := fun g a b hop => (hp _ hop).2.2.1
  have hPs : ∀ P ∈ Ps, ∀ a ∈ P, a.qubit < n := fun P hP => (hp (.measure false P) (by
    rw [Asked.tail]; simp only [List.mem_append, List.mem_map]; exact .inr (.inl ⟨P, hP, rfl⟩))).2
  have hD : (after ((start.map fun x => (.pad x.2 : Op)) ++ allOps c ++ A.tail Ps (after ((start.map fun x => (.pad x.2 : Op)) ++ allOps c)).recs)).dets =
      A.bits.length := by
    have simple : ∀ op ∈ (start.map fun x => (.pad x.2 : Op)) ++ allOps c, plain op = true := fun op hop => by
      rcases List.mem_append.1 hop with hop | hop
      · obtain ⟨x, -, rfl⟩ := List.mem_map.1 hop; rfl
      · exact h2 op hop
    have obs : ∀ (M : List (List ℕ × ℕ)) p, after (M.map fun x => (.observable x.2 x.1 [] : Op)) p = p := fun M => by
      induction M with
      | nil => exact fun _ => rfl
      | cons x M ih => exact fun p => ih _
    rw [after_append, Asked.tail, after_append, asking, after_append, after_measures, (detectors_branches 0 _ _ ⟨fun _ => false, fun _ => false, ψ⟩).2, obs]
    simp [(plain_branches 0 simple {} ⟨fun _ => false, fun _ => false, ψ⟩).2.2]
  rw [born_mean φ E (base := (after ((start.map fun x => (.pad x.2 : Op)) ++ allOps c)).recs) ?_ h3 (withErrors_plain h2 E 0) hPs h4 ψ, Asked.flips]
  · convert mean_whole hi hw hp hψ.1 hD (quiet ψ hψ) E (A.bits.length + A.parts.length) fun w => A.reads φ w = true
  · rw [after_append, ← after_ideal (withErrors n E 0 c), ideal_withErrors hi', ← after_append]

theorem Asked.flipped {n : ℕ} {start : Start} {given : List (List Op)} {circuit : List Noisy} {Ps : List Product} {A : Asked} {T : List Fault}
    (table : A.table n start given circuit Ps = some T) {c : List Step} (hc : steps given (clean circuit) = some c) (quiet : A.Quiet n start c Ps)
    (decoder : ℕ → Option ℕ) {ψ : Clifford.State} (hψ : start.Of n ψ) (E : Errors) :
    born n Ps (A.holds decoder) (finalState n start c E ψ) = if A.of decoder (A.flips n start c Ps E) = true then 1 else 0 :=
  Asked.told table hc quiet (fun d a => A.at a (decoder d)) hψ E

/-- **The probability of an event about the final state** is the sum over all outputs `v` that the errors can flip and for which it happens. -/
theorem Model.ends_told {M : Model} {data : Data} {resting : List ℕ} {n : ℕ} {start : Start} {given : List (List Op)} {circuit : List Noisy}
    {Ps : List Product} {A : Asked} {T : List Fault} (hM : M.IsNoiseOf data resting circuit) (table : A.table n start given circuit Ps = some T)
    (quiet : ∀ c, steps given (clean circuit) = some c → A.Quiet n start c Ps) (small : ∀ r ∈ T, ∀ x ∈ r.sets, x.1 < 2 ^ (A.bits.length + A.parts.length))
    (φ : ℕ → ℕ → Bool) {V : Values} (hV : data.Fits V) (fine : ∀ r ∈ T, r.Fine (M.values V)) {s : Sign} {q : ℝ}
    (value : s.Holds (∑ v ∈ Finset.range (2 ^ (A.bits.length + A.parts.length)),
      if A.reads φ v then weight (T.map (Fault.row (M.values V))) v else 0) q) :
    M.Ends resting n start given circuit V Ps (A.tells φ) s q := by
  classical
  have table' := table
  unfold Asked.table at table
  obtain ⟨c, hc, h⟩ := Option.bind_eq_some_iff.1 table
  simp only at h
  split_ifs at h with h1
  obtain ⟨h1, h2, h3, h4, h5, h6, h7⟩ := h1
  simp only [Option.some.injEq] at h
  have none : reports circuit = [] := List.isEmpty_iff.1 h6
  refine ⟨c, hc, h5, fun ψ hψ results => ?_⟩
  set N := A.bits.length + A.parts.length with hN
  set l := lookTo A.bits.length (A.tail Ps (after ((start.map fun x => (.pad x.2 : Op)) ++ allOps c)).recs) c (after (start.map fun x => (.pad x.2 : Op))) with hl
  -- with the errors `E`
  have one : ∀ E : Errors, born n Ps (A.tells φ) (finalState n start c E ψ) =
      if A.reads φ (Nat.ofBits (odd (noted n l (reports circuit) N E))) = true then 1 else 0 := fun E => by
    have e : odd (noted n l (reports circuit) N E) = fun i : Fin N => decide (effect n E 0 l i = 1) := by
      funext i; rw [odd, noted_apply, dif_neg (by simp [none])]; simp only [none]; rfl
    rw [Asked.told table' hc (quiet c hc) φ hψ E, e]; rfl
  have law := flipped_law (M.values V) l N (circuit := circuit) (by rw [none]; exact List.nodup_nil) fun s hs => List.all_eq_true.1 h7 s hs
  unfold Model.chance
  simp only at law ⊢
  rw [← (hM.2 V hV).2 results]
  simp only [one]
  have sum := sum_effects (stim (M.values V) circuit) (fun E => odd (noted n l (reports circuit) N E))
    fun y => if A.reads φ (Nat.ofBits y) = true then (1 : ℝ) else 0
  simp only [apply_ite (Rat.cast (K := ℝ)), Rat.cast_one, Rat.cast_zero]
  rw [sum, law, show (reports circuit).length = 0 by rw [none]; rfl, h]
  have all := sum_outputs N (fun _ => false) (fun v => if A.reads φ v then weight (T.map (Fault.row (M.values V))) v else 0)
    (fun y => (if A.reads φ (Nat.ofBits y) = true then (1 : ℝ) else 0) * (chances (M.values V) N T y).toReal) fun v hv => by
      dsimp only
      rw [chances_weight _ _ fine small hv, Nat.ofBits_testBit, Nat.mod_eq_of_lt hv, ite_mul, one_mul, zero_mul]
  simp only [Bool.xor_false] at all
  rw [all]; exact value

/-- The same for the event of the assertion and the answer of a decoder. -/
theorem Model.ends_sum {M : Model} {data : Data} {resting : List ℕ} {n : ℕ} {start : Start} {given : List (List Op)} {circuit : List Noisy}
    {Ps : List Product} {A : Asked} {T : List Fault} (hM : M.IsNoiseOf data resting circuit) (table : A.table n start given circuit Ps = some T)
    (quiet : ∀ c, steps given (clean circuit) = some c → A.Quiet n start c Ps) (small : ∀ r ∈ T, ∀ x ∈ r.sets, x.1 < 2 ^ (A.bits.length + A.parts.length))
    (decoder : ℕ → Option ℕ) {V : Values} (hV : data.Fits V) (fine : ∀ r ∈ T, r.Fine (M.values V)) {s : Sign} {q : ℝ}
    (value : s.Holds (∑ v ∈ Finset.range (2 ^ (A.bits.length + A.parts.length)),
      if A.of decoder v then weight (T.map (Fault.row (M.values V))) v else 0) q) :
    M.Ends resting n start given circuit V Ps (A.holds decoder) s q :=
  Model.ends_told hM table quiet small (fun d a => A.at a (decoder d)) hV fine value

/-! ### Without errors -/

theorem Start.mem {start : Start} {P : Product} {v : Bool} (h : start.lookup P = some v) : (P, v) ∈ start := by
  induction start with
  | nil => simp at h
  | cons y l ih =>
    rw [List.lookup_cons] at h
    split at h
    · rename_i e; simp only [Option.some.injEq] at h; subst h; rw [beq_iff_eq] at e; subst e; exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ (ih h)

/-- The results of these operations, if each of them measures an operator whose value is known.  Then they do not change the state. -/
def keeps (start : Start) : List Op → Option (List Bool)
  | [] => some []
  | .measure neg P :: c => (start.lookup P).bind fun v => (keeps start c).map ((v ^^ neg) :: ·)
  | _ => none

theorem pads_branches (D : ℕ) (start : Start) (p : Pos) (b : Branch) : Clifford.branches D (start.map fun x => .pad x.2) p b =
    [⟨record b.recs p.recs (start.map (·.2)), b.out, b.state⟩] ∧ after (start.map fun x => .pad x.2) p = { p with recs := p.recs + start.length } := by
  induction start generalizing p b with
  | nil => simp [Clifford.branches, record_nil, after]
  | cons x start ih =>
    obtain ⟨h1, h2⟩ := ih (Op.next (.pad x.2) p) { b with recs := toggle b.recs p.recs x.2 }
    refine ⟨?_, ?_⟩
    · rw [List.map_cons, Clifford.branches]
      simp only [Op.act, List.flatMap_cons, List.flatMap_nil, List.append_nil]
      rw [h1]
      simp only [Op.next, record_cons, List.map_cons]
    · show after (start.map _) (Op.next (.pad x.2) p) = _
      rw [h2]; simp only [Op.next, List.length_cons]; congr 1; omega

theorem mix_scale {P : Product} {s : Bool} {ψ : Clifford.State} (h : Stabilized P s ψ) (u : GInt) (w : Bool) :
    P.mix (sgn w) (scale u ψ) = scale (u * (1 + sgn w * sgn s)) ψ := by
  funext t
  have h : P.act ψ t = sgn s * ψ t := congrFun h t
  simp only [Product.mix, P.act_scale, scale, h]
  grind

theorem keeps_right {start : Start} {n : ℕ} {ψ : Clifford.State} (hψ : start.Of n ψ) (D : ℕ) {c : List Op} {v : List Bool} (h : keeps start c = some v)
    (p : Pos) (b : Branch) (u : GInt) (hb : b.state = scale u ψ) : ∀ b' ∈ Clifford.branches D c p b, b'.out = b.out ∧
      ∃ u', b'.state = scale u' ψ ∧ (u = 0 → u' = 0) ∧ (u' = 0 ∨ b'.recs = record b.recs p.recs v) := by
  induction c generalizing p b u v with
  | nil =>
    intro b' hb'
    obtain rfl := List.mem_singleton.1 hb'
    simp only [keeps, Option.some.injEq] at h
    exact ⟨rfl, u, hb, id, .inr (by rw [← h, record_nil])⟩
  | cons op c ih =>
    cases op with
    | measure neg P =>
      simp only [keeps, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
      obtain ⟨s, hs, w, hw, rfl⟩ := h
      have st : Stabilized P s ψ := hψ.2 (P, s) (Start.mem hs)
      intro b' hb'
      simp only [Clifford.branches, List.mem_flatMap, Op.act, List.mem_cons, List.not_mem_nil, or_false] at hb'
      have one : ∀ x : Bool, b' ∈ Clifford.branches D c (Op.next (.measure neg P) p) (b.measure p.recs neg P x) → b'.out = b.out ∧
          ∃ u', b'.state = scale u' ψ ∧ (u = 0 → u' = 0) ∧ (u' = 0 ∨ b'.recs = record b.recs p.recs ((s ^^ neg) :: w)) := fun x hx => by
        have state : (b.measure p.recs neg P x).state = scale (u * (1 + sgn (x ^^ neg) * sgn s)) ψ := by
          simp only [Branch.measure, hb, mix_scale st]
        obtain ⟨h1, u', h2, h3, h4⟩ := ih hw _ _ _ state b' hx
        have zero : ∀ y : GInt, 0 * y = 0 := fun y => by grind
        refine ⟨h1, u', h2, fun z => h3 (by rw [z, zero]), ?_⟩
        by_cases e : x = (s ^^ neg)
        · subst e
          refine h4.imp id fun r => r.trans ?_
          exact record_cons b.recs p.recs _ w
        · left
          refine h3 ?_
          have : (1 + sgn (x ^^ neg) * sgn s) = 0 := by revert e; cases x <;> cases s <;> cases neg <;> decide
          rw [this]; grind
      obtain ⟨a, rfl | rfl, hb'⟩ := hb'
      · exact one _ hb'
      · exact one _ hb'
    | _ => simp [keeps] at h

theorem keeps_after {start : Start} {c : List Op} {v : List Bool} (h : keeps start c = some v) (p : Pos) : (after c p).dets = p.dets := by
  induction c generalizing p v with
  | nil => rfl
  | cons op c ih =>
    cases op with
    | measure neg P =>
      simp only [keeps, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
      obtain ⟨s, -, w, hw, -⟩ := h
      exact ih hw (Op.next (.measure neg P) p)
    | _ => simp [keeps] at h

/-- What the comparisons at the end give, if the results `r` of the measurements have the values that are asked for -/
theorem Asked.outputs (A : Asked) {base m : ℕ} (fits : A.fits base m = true) {r : ℕ → Bool} (h1 : ∀ l ∈ A.bits, xorOf l r = false)
    (h2 : ∀ u ∈ A.parts.zipIdx, xorOf (u.1.operators.map (base + ·) ++ u.1.results) r = decide (u.2 ∈ A.minus)) (i : ℕ) :
    (lookback (base + m) ((A.bits.map fun l => l.map (base + m - ·)).getD i []) r ^^ (decide (A.bits.length ≤ i) &&
      lookback (base + m) ((A.parts.map fun u => (u.operators.map (base + ·) ++ u.results).map (base + m - ·)).getD (i - A.bits.length) []) r)) = A.sign i := by
  simp only [Asked.fits, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at fits
  obtain ⟨f1, f2⟩ := fits
  have a1 : lookback (base + m) ((A.bits.map fun l => l.map (base + m - ·)).getD i []) r = false := by
    by_cases e : i < A.bits.length
    · have mem : A.bits[i] ∈ A.bits := List.getElem_mem _
      have h : (A.bits.map fun l => l.map (base + m - ·)).getD i [] = A.bits[i].map (base + m - ·) := by simp [e]
      rw [h, lookback_xorOf _ fun j hj => by have := f1 _ mem j hj; omega]
      exact h1 _ mem
    · rw [getD_none (by simpa using e)]; rfl
  rw [a1, Bool.false_xor, Asked.sign]
  by_cases d : A.bits.length ≤ i
  swap
  · simp [d]
  by_cases e : i - A.bits.length < A.parts.length
  · have mem : A.parts[i - A.bits.length] ∈ A.parts := List.getElem_mem _
    obtain ⟨g1, g2⟩ := f2 _ mem
    have h : (A.parts.map fun u => (u.operators.map (base + ·) ++ u.results).map (base + m - ·)).getD (i - A.bits.length) [] =
      (A.parts[i - A.bits.length].operators.map (base + ·) ++ A.parts[i - A.bits.length].results).map (base + m - ·) := by simp [e]
    rw [h, lookback_xorOf _ fun j hj => by
      rcases List.mem_append.1 hj with hj | hj
      · obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hj; have := g1 k hk; show base + k ≤ _; omega
      · have := g2 j hj; omega, h2 (A.parts[i - A.bits.length], i - A.bits.length) (List.mem_zipIdx_iff_getElem?.2 (by simp [e]))]
    simp [d, e]
  · rw [getD_none (by simpa using e)]; simp [e, lookback]

/-- The check for `Asked.Quiet`, for programs that measure operators whose values are known. -/
def Asked.settled (A : Asked) (start : Start) (c : List Step) (Ps : List Product) : Bool :=
  match keeps start (allOps c ++ Ps.map (Op.measure false)) with
  | none => false
  | some v =>
    let base := (after ((start.map fun x => (.pad x.2 : Op)) ++ allOps c)).recs
    let r := fun i => (start.map (·.2) ++ v).getD i false
    A.fits base Ps.length && A.bits.all (fun l => !xorOf l r) &&
      A.parts.zipIdx.all fun u => (xorOf u.1.operators (fun i => r (base + i)) ^^ xorOf u.1.results r) == decide (u.2 ∈ A.minus)

theorem Asked.quiet {A : Asked} {start : Start} {c : List Step} {Ps : List Product} (h : A.settled start c Ps = true) (n : ℕ) : A.Quiet n start c Ps := by
  unfold Asked.settled at h
  split at h
  · simp at h
  rename_i v hv
  simp only [Bool.and_eq_true, List.all_eq_true, Bool.not_eq_true', beq_iff_eq] at h
  obtain ⟨⟨h0, h1⟩, h2⟩ := h
  unfold Asked.Quiet
  intro first ψ hψ b hb hn
  set base := (after (first ++ allOps c)).recs with hbase
  rw [Asked.tail, List.append_assoc, ← List.append_assoc (allOps c), branches_append, (pads_branches _ start _ _).1, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, branches_append, List.mem_flatMap] at hb
  obtain ⟨a, ha, hb⟩ := hb
  have scale1 : ψ = scale 1 ψ := by funext t; simp only [scale]; grind
  obtain ⟨o, u, h3, -, h4⟩ := keeps_right hψ _ hv _ _ 1 scale1 a ha
  set S := start.map (·.2) with hS
  set p := after (allOps c ++ Ps.map (Op.measure false)) (after (start.map fun x => (.pad x.2 : Op)) {}) with hp
  have p1 : p.recs = base + Ps.length := by rw [hp, after_append, after_measures, ← after_append]
  have p2 : p.dets = 0 := by rw [hp, keeps_after hv, (pads_branches 0 start {} ⟨fun _ => false, fun _ => false, ψ⟩).2]
  rw [asking_branches _ _ _ p2, List.mem_singleton] at hb
  have h4 := h4.resolve_left fun z => hn (by
    rw [hb]
    show norm n a.state = 0
    rw [h3, z]
    simp only [Clifford.norm, scale, GInt.normSq_mul, show GInt.normSq 0 = 0 from rfl, Int.zero_mul]
    have := sumStates_mul n 0 fun _ => 0
    simpa using this)
  have r : a.recs = fun i => (S ++ v).getD i false := by
    rw [h4, (pads_branches 0 start {} ⟨fun _ => false, fun _ => false, ψ⟩).2]
    funext m
    simp only [record, Nat.zero_le, decide_true, Bool.true_and, Nat.sub_zero, Bool.false_xor, Nat.zero_add]
    have len : S.length = start.length := by simp [hS]
    by_cases e : m < S.length
    · have : (S ++ v).getD m false = S.getD m false := by simp [List.getD_eq_getElem?_getD, List.getElem?_append, e]
      rw [this]; simp [show ¬ start.length ≤ m by omega]
    · have : (S ++ v).getD m false = v.getD (m - S.length) false := by simp [List.getD_eq_getElem?_getD, List.getElem?_append, e]
      rw [this, getD_none (l := S) (by omega)]; simp [show start.length ≤ m by omega, len]
  intro i
  rw [hb]
  simp only [o, p1, r, Bool.false_xor]
  exact A.outputs h0 h1 (fun u hu => by rw [xorOf_append, xorOf_map]; exact h2 u hu) i

/-! ## The same noise at every place -/

/-- Every row of the table is one of the places in `U`: each of its `m` errors has the rate `t/L`, where `t ≤ α/β` is a parameter. -/
def placesOf (T : List Fault) (outputs : ℕ) (names : Terms) (L m α β : ℕ) (U : List (List ℕ)) : Bool :=
  T.all (fun r => r.sets.all fun x => decide (x.1 < 2 ^ outputs)) && decide (0 < L ∧ 0 < β ∧ m * α ≤ β * L) &&
  decide (weights names L m α β T = some (U.map fun l => (0, l.map fun v => (v, 1)))) &&
  U.all fun l => decide (l.length = m) && l.all fun v => decide (v < 2 ^ outputs)

/-- The event about the errors that happen and the answer of the decoder. -/
def Asked.run (A : Asked) (r : Run) : Prop := A.at (r.errors.logical A.bits.length) r.out = true

/-- **By Born's rule**, what is derived is true for the final state. -/
theorem Derives.ends {M : Model} {data : Data} {resting : List ℕ} {n : ℕ} {start : Start} {given : List (List Op)} {circuit : List Noisy}
    {Ps : List Product} {A : Asked} {T : List Fault} {X : Type} {C : DecoderProof.IR.Decoder X} {words : X} {decoder : ℕ → Option ℕ}
    {names : Terms} {L m α β : ℕ} {U : List (List ℕ)} {t : ℝ} {s : Sign} {q : ℝ}
    (derived : Derives (same (t / L) U) A.bits.length C words A.run s q) (computes : Computes C words decoder)
    (hM : M.IsNoiseOf data resting circuit) (table : A.table n start given circuit Ps = some T)
    (quiet : ∀ c, steps given (clean circuit) = some c → A.settled start c Ps = true)
    (is : placesOf T (A.bits.length + A.parts.length) names L m α β U = true) {V : Values} (hV : data.Fits V)
    (hn : names.Right (M.values V) t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) : M.Ends resting n start given circuit V Ps (A.holds decoder) s q := by
  classical
  simp only [placesOf, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at is
  obtain ⟨⟨⟨i3, hL, hβ, i4⟩, i5⟩, i6⟩ := is
  obtain ⟨fine, rows⟩ := weights_right hn hL hβ i4 h0 h1 i5
  obtain ⟨hu, hq⟩ := alike_pos hL hβ i4 h0 h1
  have size : ∀ l ∈ U, l.length = m := fun l hl => (i6 l hl).1
  refine Model.ends_sum hM table (fun c hc => Asked.quiet (quiet c hc) n) i3 decoder hV fine ?_
  have := derived.sound computes (same_fair size hu hq)
  rw [risk_sum] at this
  refine (congrArg (s.Holds · q) ?_).mp this
  have value : ℙ (same (t / L) U) (fun T => A.run ⟨T, decoder (T.syndrome A.bits.length)⟩) =
      ((everyCase U).map fun c => chance (t / L) (1 - m * (t / L)) U.length c.1 * if A.of decoder c.2 then 1 else 0).sum := by
    refine (prob_same size fun c => A.of decoder c.2 = true).trans (congrArg List.sum (List.map_congr_left fun c _ => ?_))
    split_ifs <;> simp
  rw [value, rows, List.map_map, ← sum_event _ _ (fun l hl v hv => (i6 l hl).2 v hv) (A.of decoder)]
  refine Finset.sum_congr rfl fun v _ => ?_
  congr 2
  simp [Function.comp_def]

/-- Every row of the table is one of the places in `U`, if errors with the same effect are put together: the place `i` has one of its errors with the rate `kᵢ·t/L`.
A row whose errors flip nothing is no place. -/
def sharedOf (T : List Fault) (outputs : ℕ) (names : Terms) (L α β : ℕ) (U : List (List ℕ)) (k : List ℕ) : Bool :=
  T.all (fun r => r.sets.all fun x => decide (x.1 < 2 ^ outputs)) && decide (0 < L ∧ 0 < β ∧ β * L / α * α ≤ β * L) &&
  (match weights names L (β * L / α) α β T with
    | some W => gathered W U k
    | none => false) &&
  U.all (fun l => l.all fun v => decide (v < 2 ^ outputs)) && (U.zip k).all fun x => decide (x.1.length * x.2 ≤ β * L / α)

/-- **Every event about the flipped bits** is as likely as with the noise of the circuit. -/
theorem prob_sharedOf {T : List Fault} {N L α β : ℕ} {names : Terms} {U : List (List ℕ)} {k : List ℕ} {V : Values} {t : ℝ} (is : sharedOf T N names L α β U k = true)
    (hn : names.Right V t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) (event : ℕ → Bool) :
    ℙ (shared (t / L) U k) (fun S => event S.flips = true) = ∑ v ∈ Finset.range (2 ^ N), if event v then weight (T.map (Fault.row V)) v else 0 := by
  unfold sharedOf at is
  split at is
  swap
  · simp at is
  rename_i W i5
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at is
  obtain ⟨⟨⟨⟨-, hL, hβ, i4⟩, together⟩, low⟩, -⟩ := is
  exact prob_shared (weights_right hn hL hβ i4 h0 h1 i5).2 together low event

/-- **By Born's rule**, for places with their own probabilities. -/
theorem Derives.ends_shared {M : Model} {data : Data} {resting : List ℕ} {n : ℕ} {start : Start} {given : List (List Op)} {circuit : List Noisy}
    {Ps : List Product} {A : Asked} {T : List Fault} {X : Type} {C : DecoderProof.IR.Decoder X} {words : X} {decoder : ℕ → Option ℕ}
    {names : Terms} {L α β : ℕ} {U : List (List ℕ)} {k : List ℕ} {t : ℝ} {s : Sign} {q : ℝ}
    (derived : Derives (shared (t / L) U k) A.bits.length C words A.run s q) (computes : Computes C words decoder)
    (hM : M.IsNoiseOf data resting circuit) (table : A.table n start given circuit Ps = some T)
    (quiet : ∀ c, steps given (clean circuit) = some c → A.settled start c Ps = true)
    (is : sharedOf T (A.bits.length + A.parts.length) names L α β U k = true) {V : Values} (hV : data.Fits V)
    (hn : names.Right (M.values V) t) (h0 : 0 ≤ t) (h1 : t ≤ α / β) : M.Ends resting n start given circuit V Ps (A.holds decoder) s q := by
  classical
  unfold sharedOf at is
  split at is
  swap
  · simp at is
  rename_i W i5
  simp only [Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at is
  obtain ⟨⟨⟨⟨i3, hL, hβ, i4⟩, together⟩, low⟩, few⟩ := is
  obtain ⟨fine, rows⟩ := weights_right hn hL hβ i4 h0 h1 i5
  obtain ⟨hu, hq⟩ := alike_pos hL hβ i4 h0 h1
  refine Model.ends_sum hM table (fun c hc => Asked.quiet (quiet c hc) n) i3 decoder hV fine ?_
  have := derived.sound computes (shared_fair few hu hq)
  rw [risk_sum] at this
  exact (congrArg (s.Holds · q) (prob_shared rows together low (A.of decoder))).mp this

/-! ## What an answer can do -/

theorem xorOf_mod {l : List ℕ} {m : ℕ} (h : ∀ i ∈ l, i < m) (c : ℕ) : xorOf l (c % 2 ^ m).testBit = xorOf l c.testBit :=
  xorOf_congr fun i hi => by rw [Nat.testBit_mod_two_pow]; simp [h i hi]

/-- The event takes only the first `m` bits of the answer. -/
def Asked.within (A : Asked) (m : ℕ) : Bool := A.parts.all fun u => u.answer.all fun i => decide (i < m)

theorem Asked.at_mod {A : Asked} {m : ℕ} (h : A.within m = true) (a : ℕ) (c : Option ℕ) : A.at (a % 2 ^ A.parts.length) (c.map (· % 2 ^ m)) = A.at a c := by
  simp only [Asked.within, List.all_eq_true, decide_eq_true_eq] at h
  unfold Asked.at
  congr 1
  funext k
  cases e : A.parts[k]? with
  | none => rfl
  | some u =>
    obtain ⟨hk, rfl⟩ := List.getElem?_eq_some_iff.1 e
    have bit : (a % 2 ^ A.parts.length).testBit k = a.testBit k := by rw [Nat.testBit_mod_two_pow]; simp [hk]
    have some' := h _ (List.getElem_mem hk)
    simp only [bit]
    unfold Unequal.at
    cases ha : A.parts[k].answer with
    | nil => cases c <;> rfl
    | cons i l =>
      cases c with
      | none => rfl
      | some c => simp only [Option.map_some, xorOf_mod (ha ▸ some' : ∀ j ∈ i :: l, j < m)]

/-- Whatever the answer is, the event happens for `a` or for `b`. -/
def Asked.one (A : Asked) (m a b : ℕ) : Bool := (none :: (List.range (2 ^ m)).map some).all fun c => A.at a c || A.at b c

theorem Asked.one_right {A : Asked} {m : ℕ} (h : A.within m = true) {S T : Happened} (one : A.one m (T.logical A.bits.length) (S.logical A.bits.length) = true)
    (c : Option ℕ) : A.run ⟨T, c⟩ ∨ A.run ⟨S, c⟩ := by
  simp only [Asked.one, List.all_eq_true, Bool.or_eq_true] at one
  have := one (c.map (· % 2 ^ m)) (by
    cases c with
    | none => simp
    | some c => simp [Nat.mod_lt])
  have mod (a : ℕ) : A.at a (c.map (· % 2 ^ m)) = A.at a c := by
    rw [← at_mod h a c, ← at_mod h a (c.map (· % 2 ^ m)), Option.map_map]
    congr 2; funext x; simp
  simpa only [mod] using this

/-- The same for `T` and for what differs from it by the observables `o`. -/
def Asked.oneOf (A : Asked) (m o : ℕ) : Bool := A.within m && (List.range (2 ^ A.parts.length)).all fun a => A.one m a ((a ^^^ o) % 2 ^ A.parts.length)

theorem Asked.oneOf_right {A : Asked} {m o : ℕ} (h : A.oneOf m o = true) (T S : Happened) (e : S.logical A.bits.length = T.logical A.bits.length ^^^ o)
    (c : Option ℕ) : A.run ⟨T, c⟩ ∨ A.run ⟨S, c⟩ := by
  simp only [Asked.oneOf, Bool.and_eq_true, List.all_eq_true, List.mem_range] at h
  obtain ⟨h, all⟩ := h
  have := all (T.logical A.bits.length % 2 ^ A.parts.length) (Nat.mod_lt _ (by positivity))
  have := A.one_right (T := ⟨[], 2 ^ A.bits.length * (T.logical A.bits.length % 2 ^ A.parts.length)⟩)
    (S := ⟨[], 2 ^ A.bits.length * ((T.logical A.bits.length % 2 ^ A.parts.length ^^^ o) % 2 ^ A.parts.length)⟩) h
    (by simpa [Happened.logical] using this) c
  have mod (a : ℕ) : A.at (a % 2 ^ A.parts.length) c = A.at a c := by
    rw [← at_mod h a c, ← at_mod h (a % 2 ^ A.parts.length) c, Nat.mod_mod]
  have two : (T.logical A.bits.length % 2 ^ A.parts.length ^^^ o) % 2 ^ A.parts.length = S.logical A.bits.length % 2 ^ A.parts.length := by
    rw [e, Nat.xor_mod_two_pow, Nat.mod_mod, ← Nat.xor_mod_two_pow]
  have two : A.at (T.flips / 2 ^ A.bits.length % 2 ^ A.parts.length ^^^ o) c = A.at (S.flips / 2 ^ A.bits.length) c := by
    rw [← mod, ← mod (S.flips / _)]; exact congrArg (A.at · c) two
  simpa [Asked.run, Happened.logical, two, mod] using this

/-- If the answer is what the errors flip, `c = L(T)`, then the event does not happen. -/
def Asked.never (A : Asked) : Bool := A.within A.parts.length && (List.range (2 ^ A.parts.length)).all fun a => !A.at a (some a)

theorem Asked.never_right {A : Asked} (h : A.never = true) {T : Happened} {c : ℕ} (e : c = T.logical A.bits.length) : ¬ A.run ⟨T, some c⟩ := by
  simp only [Asked.never, Bool.and_eq_true, List.all_eq_true, List.mem_range, Bool.not_eq_true'] at h
  obtain ⟨h, all⟩ := h
  have := all (T.logical A.bits.length % 2 ^ A.parts.length) (Nat.mod_lt _ (by positivity))
  have mod := at_mod h (T.logical A.bits.length) (some (T.logical A.bits.length))
  rw [Option.map_some, this] at mod
  rw [e, Asked.run, ← mod]; simp

theorem Asked.settled_steps {A : Asked} {start : Start} {Ps : List Product} {given : List (List Op)} {circuit : List Line}
    (h : (steps given circuit).map (fun c => A.settled start c Ps) = some true) : ∀ c, steps given circuit = some c → A.settled start c Ps = true :=
  fun c hc => by rw [hc] at h; exact Option.some.inj h
end LogicalQ.Noise
