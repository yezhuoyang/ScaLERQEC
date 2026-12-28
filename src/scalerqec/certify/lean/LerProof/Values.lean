import LerProof.SourceCheck
/-!
# The values of detectors and observables without noise

`Source.quantum` compares the results with a run `o` without noise. `Source.valuesOk` decides, with one pass from the end of the circuit to its start,
that all detectors and observables are 0 in every such run. Then no comparison is necessary: `Source.probability` is the probability of an event about
the results themselves.

For each detector and each observable, the pass has a Pauli operator `X^x Z^z`: the XOR of the results from here on is the value of this operator here.
It begins behind the circuit without an operator. A measurement of `Z` on `q` adds `Z` on `q`, if its result belongs to the set. At the start only `Z`
may be left, and its value is 0 in the state `|0…0⟩`.

The pass accepts exactly these: H, CX, resets and measurements of a single `X` or `Z` without a sign, and Pauli noise. For the operators in the order
`X^x Z^z`, CX changes no sign, and H does only where `x` and `z` meet. The pass refuses such a place, and each other instruction.
-/
namespace LerProof.Born
open ScalerCore.Clifford (Pos Frame Factor Product Branch State Op.act branches after put scale sgn zeros norm scale_one pauli1 resetMatrix)

/-! ## What an operator says about later results -/

/-- The operator has the value `s` in this state: it is `(-1)^s` times the state. -/
def Has (n : Nat) (f : Frame) (s : Bool) (ψ : State) : Prop := f.act n ψ = scale (sgn s) ψ

/-- If `f` has a value before the steps, then `g` has one behind them, and the two differ by the results in `l` of the steps. -/
def Takes (n : Nat) (c : List Step) (p : Pos) (f g : Frame) (l : List Nat) : Prop :=
  ∀ (b : Branch) (s : Bool), Has n f s b.state → ∀ b' ∈ branches 0 c p b, Has n g (s ^^ (odd b.recs l ^^ odd b'.recs l)) b'.state

theorem act_same {n : Nat} {f g : Frame} (hx : f.x = g.x) (hz : f.z = g.z) : f.act n = g.act n := by
  funext ψ s; simp only [Frame.act, hx, hz]

theorem Takes.nil {n : Nat} {p : Pos} {f : Frame} {l : List Nat} : Takes n [] p f f l := by
  intro b s h b' hb'
  rw [List.mem_singleton.1 hb', Bool.xor_self, Bool.xor_false]; exact h

theorem Takes.trans {n : Nat} {c c' : List Step} {p : Pos} {f g h : Frame} {l : List Nat} (h₁ : Takes n c p f g l) (h₂ : Takes n c' (after c p) g h l) :
    Takes n (c ++ c') p f h l := by
  intro b s hs b' hb'
  rw [ScalerCore.Clifford.branches_append] at hb'
  obtain ⟨m, hm, hb'⟩ := List.mem_flatMap.1 hb'
  have := h₂ m _ (h₁ b s hs m hm) b' hb'
  rwa [show ((s ^^ (odd b.recs l ^^ odd m.recs l)) ^^ (odd m.recs l ^^ odd b'.recs l)) = (s ^^ (odd b.recs l ^^ odd b'.recs l)) by
    cases s <;> cases odd b.recs l <;> cases odd m.recs l <;> cases odd b'.recs l <;> rfl] at this

/-! ## The steps -/

theorem takes_h {n q : Nat} (hq : q < n) (p : Pos) {f g : Frame} (no : (f.x q && f.z q) = false) (gx : g.x = put f.x q (f.z q)) (gz : g.z = put f.z q (f.x q))
    (l : List Nat) : Takes n [.gate1 hadamard q] p f g l := by
  intro b s h b' hb'
  obtain rfl : b' = { b with state := ScalerCore.Clifford.act1 hadamard.matrix q b.state } := by simpa [branches, Op.act] using hb'
  have e := ScalerCore.Clifford.act1_frame hq (M := hadamard.matrix) (M' := hadamard.matrix) (f := f) (u := 1) (x' := f.z q) (z' := f.x q) (by
    revert no; generalize f.x q = x; generalize f.z q = z; revert x z; decide) b.state
  show g.act n _ = _
  rw [act_same (g := { f with x := put f.x q (f.z q), z := put f.z q (f.x q) }) gx gz, Bool.xor_self, Bool.xor_false, ← scale_one (Frame.act n _ _), ← e,
    show f.act n b.state = _ from h, ScalerCore.Clifford.act1_scale]

theorem takes_cx {n a c : Nat} (ha : a < n) (hc : c < n) (ac : a ≠ c) (p : Pos) {f g : Frame} (gx : g.x = put f.x c (f.x c ^^ f.x a))
    (gz : g.z = put f.z a (f.z a ^^ f.z c)) (l : List Nat) : Takes n [.gate2 cx a c] p f g l := by
  intro b s h b' hb'
  obtain rfl : b' = { b with state := ScalerCore.Clifford.act2 cx.matrix a c b.state } := by simpa [branches, Op.act] using hb'
  have e := ScalerCore.Clifford.act2_frame ha hc ac (M := cx.matrix) (M' := cx.matrix) (f := f) (u := 1) (x₁ := f.x a) (z₁ := f.z a ^^ f.z c)
    (x₂ := f.x c ^^ f.x a) (z₂ := f.z c) (by
      generalize f.x a = x; generalize f.z a = z; generalize f.x c = x'; generalize f.z c = z'; revert x z x' z'; decide) b.state
  show g.act n _ = _
  rw [act_same (g := { f with x := put (put f.x a (f.x a)) c (f.x c ^^ f.x a), z := put (put f.z a (f.z a ^^ f.z c)) c (f.z c) })
    (by simp only [ScalerCore.Clifford.put_self, gx])
    (by simp only [ScalerCore.Clifford.put_comm _ ac, ScalerCore.Clifford.put_self, gz]), Bool.xor_self, Bool.xor_false, ← scale_one (Frame.act n _ _), ← e,
    show f.act n b.state = _ from h, ScalerCore.Clifford.act2_scale]

/-- `X` or `Z`. -/
def Plain (a : Factor) : Prop := a.x = !a.z

/-- The operator commutes with that of `a`. -/
def Free (a : Factor) (f : Frame) : Prop := ((a.x && f.z a.qubit) ^^ (a.z && f.x a.qubit)) = false

theorem takes_reset {n : Nat} {a : Factor} (one : Plain a) (hq : a.qubit < n) (p : Pos) {f g : Frame} (free : Free a g) (fx : f.x = put g.x a.qubit false)
    (fz : f.z = put g.z a.qubit false) (l : List Nat) : Takes n [.reset a] p f g l := by
  intro b s h b' hb'
  obtain ⟨t, rfl⟩ : ∃ t, b' = b.reset a t := by
    rcases (by simpa [branches, Op.act] using hb' : b' = b.reset a false ∨ b' = b.reset a true) with h | h <;> exact ⟨_, h⟩
  have key : ∀ x z t x' z' : Bool, x = !z → ((x && z') ^^ (z && x')) = false → ∀ r c : Bool, (resetMatrix x z t).entry r.toNat (c ^^ false).toNat * sgn (false && c) =
      1 * (sgn (z' && (r ^^ x')) * (resetMatrix x z t).entry (r ^^ x').toNat c.toNat) := by decide
  have e := ScalerCore.Clifford.act1_frame hq (M := resetMatrix a.x a.z t) (M' := resetMatrix a.x a.z t) (f := f) (u := 1) (x' := g.x a.qubit) (z' := g.z a.qubit) (by
    rw [fx, fz, ScalerCore.Clifford.put_same, ScalerCore.Clifford.put_same]; exact key _ _ _ _ _ one free) b.state
  show g.act n (ScalerCore.Clifford.act1 _ _ _) = scale (sgn (s ^^ (odd b.recs l ^^ odd b.recs l))) (ScalerCore.Clifford.act1 _ _ _)
  rw [act_same (g := { f with x := put f.x a.qubit (g.x a.qubit), z := put f.z a.qubit (g.z a.qubit) })
    (by simp only [fx, ScalerCore.Clifford.put_put, ScalerCore.Clifford.put_self]) (by simp only [fz, ScalerCore.Clifford.put_put, ScalerCore.Clifford.put_self]),
    Bool.xor_self, Bool.xor_false, ← scale_one (Frame.act n _ _), ← e, show f.act n b.state = _ from h, ScalerCore.Clifford.act1_scale]

/-- The operator of `a`, times one that commutes with it. -/
theorem act_times {n : Nat} {a : Factor} (one : Plain a) (hq : a.qubit < n) {f g : Frame} (free : Free a g) (fx : f.x = put g.x a.qubit (g.x a.qubit ^^ a.x))
    (fz : f.z = put g.z a.qubit (g.z a.qubit ^^ a.z)) (ψ : State) : Product.act [a] (g.act n ψ) = f.act n ψ := by
  have key : ∀ x z x' z' : Bool, x = !z → ((x && z') ^^ (z && x')) = false → ∀ r c : Bool, (pauli1 x z).entry r.toNat (c ^^ x').toNat * sgn (z' && c) =
      1 * (sgn ((z' ^^ z) && (r ^^ (x' ^^ x))) * (pauli1 false false).entry (r ^^ (x' ^^ x)).toNat c.toNat) := by decide
  show ScalerCore.Clifford.act1 (pauli1 a.x a.z) a.qubit (g.act n ψ) = _
  rw [ScalerCore.Clifford.act1_frame hq (M' := pauli1 false false) (u := 1) (key _ _ _ _ one free) ψ, scale_one, ScalerCore.Clifford.act1_one,
    act_same (g := { g with x := put g.x a.qubit (g.x a.qubit ^^ a.x), z := put g.z a.qubit (g.z a.qubit ^^ a.z) }) fx fz]

theorem takes_measure {n : Nat} {a : Factor} (one : Plain a) (hq : a.qubit < n) (p : Pos) {f g : Frame} (free : Free a g) {l : List Nat}
    (fx : f.x = put g.x a.qubit (g.x a.qubit ^^ (odd (Frame.ofRec p.recs).recs l && a.x)))
    (fz : f.z = put g.z a.qubit (g.z a.qubit ^^ (odd (Frame.ofRec p.recs).recs l && a.z))) : Takes n [.measure false [a]] p f g l := by
  intro b s h b' hb'
  obtain ⟨v, rfl⟩ : ∃ v, b' = b.measure p.recs false [a] v := by
    rcases (by simpa [branches, Op.act] using hb' : b' = b.measure p.recs false [a] false ∨ b' = b.measure p.recs false [a] true) with h | h <;> exact ⟨_, h⟩
  have recs : odd (b.measure p.recs false [a] v).recs l = (odd b.recs l ^^ (v && odd (Frame.ofRec p.recs).recs l)) := by
    rw [show (b.measure p.recs false [a] v).recs = fun i => b.recs i ^^ ScalerCore.Clifford.only p.recs v i from rfl, odd_xor]
    cases v
    · rw [show ScalerCore.Clifford.only p.recs false = fun _ => false by funext i; simp [ScalerCore.Clifford.only], odd_none]; rfl
    · rfl
  rw [recs]
  -- the operator commutes with the one that is measured
  have comm : ∀ ψ, Product.act [a] (g.act n ψ) = g.act n (Product.act [a] ψ) := by
    intro ψ
    rw [ScalerCore.Clifford.Product.act_frame (by simpa using hq), show Product.anti [a] g = false by
      simpa [Product.anti, Free] using free, ScalerCore.Clifford.sgn_false, scale_one]
  have twice : Product.act [a] (Product.act [a] b.state) = b.state := ScalerCore.Clifford.Product.act_act (by simp [Product.distinct]) _
  show g.act n (Product.mix [a] (sgn (v ^^ false)) b.state) = scale _ (Product.mix [a] (sgn (v ^^ false)) b.state)
  have mixed : g.act n (Product.mix [a] (sgn (v ^^ false)) b.state) =
      fun t => g.act n b.state t + sgn (v ^^ false) * g.act n (Product.act [a] b.state) t := by
    funext t; simp only [Product.mix, Frame.act]; grind
  rw [mixed]
  cases e : odd (Frame.ofRec p.recs).recs l with
  | false =>
    have same : g.act n b.state = scale (sgn s) b.state := by
      rw [← show f.act n b.state = _ from h, act_same (f := f) (g := g) (by simp [fx, e]) (by simp [fz, e])]
    rw [← comm, same, ScalerCore.Clifford.Product.act_scale]
    funext t
    simp only [Product.mix, scale, Bool.and_false, Bool.xor_false, Bool.xor_self]; grind
  | true =>
    have times := act_times one hq free (f := f) (by simp [fx, e]) (by simp [fz, e]) b.state
    rw [show f.act n b.state = _ from h] at times
    have same : g.act n b.state = scale (sgn s) (Product.act [a] b.state) := by
      rw [← ScalerCore.Clifford.Product.act_scale, ← times, ScalerCore.Clifford.Product.act_act (by simp [Product.distinct])]
    rw [← comm, times, same]
    funext t
    simp only [Product.mix, scale]
    cases v <;> cases s <;> cases odd b.recs l <;> simp <;> grind

/-! ## The pass -/

section
variable (K low R : Nat)

/-- A reset. `A` and `B` have, for each qubit, the sets whose operator contains `X` or `Z` there. `k` goes on with these sets before the reset. -/
noncomputable def clear (a : Factor) (k : Nat → Nat → Bool) (A B : Nat) : Bool :=
  if! (a.x) then (if! (a.z) then false else (if! (Nat.beq (lane K low B a.qubit) 0) then (k (mix K A a.qubit (lane K low A a.qubit)) B) else false))
  else (if! (a.z) then (if! (Nat.beq (lane K low A a.qubit) 0) then (k A (mix K B a.qubit (lane K low B a.qubit))) else false) else false)

/-- A measurement, whose result belongs to the sets `v`. -/
noncomputable def count (a : Factor) (v : Nat) (k : Nat → Nat → Bool) (A B : Nat) : Bool :=
  if! (a.x) then (if! (a.z) then false else (if! (Nat.beq (lane K low B a.qubit) 0) then (k (mix K A a.qubit v) B) else false))
  else (if! (a.z) then (if! (Nat.beq (lane K low A a.qubit) 0) then (k A (mix K B a.qubit v)) else false) else false)

/-- One instruction, backwards. There are `r` results before it, and `R` has the sets of each result. -/
noncomputable def backLine (r : Nat) (l : Line) (k : Nat → Nat → Bool) (A B : Nat) : Bool :=
  Line.rec
    (fun g q => if! (decide (g = hadamard)) then (if! (Nat.beq (Nat.land (lane K low A q) (lane K low B q)) 0) then
      (k (mix K A q (Nat.xor (lane K low A q) (lane K low B q))) (mix K B q (Nat.xor (lane K low A q) (lane K low B q)))) else false) else false)
    (fun g a b => if! (decide (g = cx)) then (k (mix K A b (lane K low A a)) (mix K B a (lane K low B b))) else false)
    (fun _ _ => false)
    (fun a => clear K low a k A B)
    (fun neg P _ => if! neg then false else
      (List.rec false (fun a P' _ => List.rec (count K low a (lane K low R r) k A B) (fun _ _ _ => false) P') P))
    (fun neg a _ => if! neg then false else (clear K low a (count K low a (lane K low R r) k) A B))
    (fun _ _ => false)
    (fun _ => k A B) l

/-- All instructions. The numbers are evaluated at each of them. -/
noncomputable def backLines (lines : List Line) : Nat → (Nat → Nat → Bool) → Bool :=
  List.rec (fun _ k => k 0 0)
    (fun l _ ih r k => if! (Nat.ble 0 (l.results r)) then (ih (l.results r) (backLine K low R r l fun A B =>
      if! (Nat.ble 0 A) then (if! (Nat.ble 0 B) then (k A B) else false) else false)) else false) lines

end

/-- All detectors and observables are 0 in each run without noise. -/
noncomputable def _root_.LerProof.Source.valuesOk (S : Source) : Bool :=
  backLines (S.detectors ++ S.observables).length (Nat.sub (Nat.pow 2 (S.detectors ++ S.observables).length) 1)
    (table (S.detectors ++ S.observables).length (S.detectors ++ S.observables) 0) S.lines 0 fun A _ => Nat.beq A 0

/-! ## The pass is right -/

/-- The operator of the set number `i`. -/
def at_ (K A B i : Nat) : Frame :=
  ⟨fun q => (lane K (2 ^ K - 1) A q).testBit i, fun q => (lane K (2 ^ K - 1) B q).testBit i, fun _ => false, fun _ => false⟩

theorem bits_mix {K v : Nat} (hv : v < 2 ^ K) (A q i : Nat) : (fun r => (lane K (2 ^ K - 1) (mix K A q v) r).testBit i) =
    put (fun r => (lane K (2 ^ K - 1) A r).testBit i) q ((lane K (2 ^ K - 1) A q).testBit i ^^ v.testBit i) := by
  funext r
  rw [lane_mix hv]
  by_cases h : r = q <;> simp [put, h, Nat.testBit_xor]

theorem bits_zero {K A q : Nat} (h : Nat.beq (lane K (2 ^ K - 1) A q) 0 = true) (i : Nat) : (lane K (2 ^ K - 1) A q).testBit i = false := by
  rw [Nat.eq_of_beq_eq_true h, Nat.zero_testBit]

theorem clear_sound {n K : Nat} {a : Factor} {k : Nat → Nat → Bool} {A B : Nat} (hq : a.qubit < n) (h : clear K (2 ^ K - 1) a k A B = true) :
    ∃ A' B', k A' B' = true ∧ ∀ p i l, Takes n [.reset a] p (at_ K A' B' i) (at_ K A B i) l := by
  obtain ⟨q, x, z⟩ := a
  cases x <;> cases z
  · cases h
  · obtain ⟨h₀, h⟩ := both.1 h
    refine ⟨_, _, h, fun p i l => takes_reset (a := ⟨q, false, true⟩) rfl hq p (by simpa [Free, at_] using bits_zero h₀ i) ?_ ?_ l⟩
    · have := bits_zero h₀ i
      funext r; by_cases e : r = q <;> simp [at_, put, e, this]
    · simp only [at_]; rw [bits_mix (lane_lt _ _ _), Bool.xor_self]
  · obtain ⟨h₀, h⟩ := both.1 h
    refine ⟨_, _, h, fun p i l => takes_reset (a := ⟨q, true, false⟩) rfl hq p (by simpa [Free, at_] using bits_zero h₀ i) ?_ ?_ l⟩
    · simp only [at_]; rw [bits_mix (lane_lt _ _ _), Bool.xor_self]
    · have := bits_zero h₀ i
      funext r; by_cases e : r = q <;> simp [at_, put, e, this]
  · cases h

theorem count_sound {n K : Nat} {sets : List (List Nat)} (hK : sets.length ≤ K) {a : Factor} {k : Nat → Nat → Bool} {A B r : Nat} (hq : a.qubit < n)
    (h : count K (2 ^ K - 1) a (lane K (2 ^ K - 1) (table K sets 0) r) k A B = true) :
    ∃ A' B', k A' B' = true ∧ ∀ p, p.recs = r → ∀ i, Takes n [.measure false [a]] p (at_ K A' B' i) (at_ K A B i) (sets.getD i []) := by
  have bit i : (lane K (2 ^ K - 1) (table K sets 0) r).testBit i = odd (Frame.ofRec r).recs (sets.getD i []) := by rw [table_eq hK, parities_bit]
  obtain ⟨q, x, z⟩ := a
  cases x <;> cases z
  · cases h
  · obtain ⟨h₀, h⟩ := both.1 h
    refine ⟨_, _, h, fun p hp i => takes_measure (a := ⟨q, false, true⟩) rfl hq p (by simpa [Free, at_] using bits_zero h₀ i) ?_ ?_⟩
    · funext r; by_cases e : r = q <;> simp [at_, put, e]
    · subst hp; simp only [at_]; rw [bits_mix (lane_lt _ _ _), bit, Bool.and_true]
  · obtain ⟨h₀, h⟩ := both.1 h
    refine ⟨_, _, h, fun p hp i => takes_measure (a := ⟨q, true, false⟩) rfl hq p (by simpa [Free, at_] using bits_zero h₀ i) ?_ ?_⟩
    · subst hp; simp only [at_]; rw [bits_mix (lane_lt _ _ _), bit, Bool.and_true]
    · funext r; by_cases e : r = q <;> simp [at_, put, e]
  · cases h

theorem backLine_sound {n K : Nat} {sets : List (List Nat)} (hK : sets.length ≤ K) {l : Line} (fits : l.Fits n) {k : Nat → Nat → Bool} {A B r : Nat}
    (h : backLine K (2 ^ K - 1) (table K sets 0) r l k A B = true) :
    ∃ A' B', k A' B' = true ∧ ∀ p, p.recs = r → ∀ i, Takes n l.steps p (at_ K A' B' i) (at_ K A B i) (sets.getD i []) := by
  have lt := lane_lt K
  cases l with
  | gate1 g q =>
    obtain ⟨hg, h₁⟩ := both.1 h
    obtain ⟨h₀, h₂⟩ := both.1 h₁
    clear h h₁
    obtain rfl := of_decide_eq_true hg
    have hq : q < n := (fits.1 _ List.mem_cons_self).2.2
    have no i : ((lane K (2 ^ K - 1) A q).testBit i && (lane K (2 ^ K - 1) B q).testBit i) = false := by
      rw [← Nat.testBit_and, show lane K (2 ^ K - 1) A q &&& lane K (2 ^ K - 1) B q = 0 from Nat.eq_of_beq_eq_true h₀, Nat.zero_testBit]
    have small : Nat.xor (lane K (2 ^ K - 1) A q) (lane K (2 ^ K - 1) B q) < 2 ^ K := Nat.xor_lt_two_pow (lt _ _) (lt _ _)
    have flip i : (Nat.xor (lane K (2 ^ K - 1) A q) (lane K (2 ^ K - 1) B q)).testBit i =
      ((lane K (2 ^ K - 1) A q).testBit i ^^ (lane K (2 ^ K - 1) B q).testBit i) := Nat.testBit_xor ..
    refine ⟨_, _, h₂, fun p _ i => takes_h hq p ?_ ?_ ?_ _⟩
    · simp only [at_]
      rw [lane_mix small, lane_mix small, if_pos rfl, if_pos rfl, Nat.testBit_xor, Nat.testBit_xor, flip]
      have := no i; revert this
      cases (lane K (2 ^ K - 1) A q).testBit i <;> cases (lane K (2 ^ K - 1) B q).testBit i <;> simp
    · simp only [at_]
      rw [bits_mix small, lane_mix small, if_pos rfl, Nat.testBit_xor, flip, ScalerCore.Clifford.put_put]
      funext r; by_cases e : r = q <;> simp [put, e]
      cases (lane K (2 ^ K - 1) A q).testBit i <;> cases (lane K (2 ^ K - 1) B q).testBit i <;> rfl
    · simp only [at_]
      rw [bits_mix small, lane_mix small, if_pos rfl, Nat.testBit_xor, flip, ScalerCore.Clifford.put_put]
      funext r; by_cases e : r = q <;> simp [put, e]
  | gate2 g a b =>
    obtain ⟨hg, h₁⟩ := both.1 h
    clear h
    obtain rfl := of_decide_eq_true hg
    obtain ⟨-, -, ab, ha, hb⟩ := fits.1 _ List.mem_cons_self
    refine ⟨_, _, h₁, fun p _ i => takes_cx ha hb ab p ?_ ?_ _⟩
    · simp only [at_]
      rw [bits_mix (lt _ _), lane_mix (lt _ _) _ b b, lane_mix (lt _ _) _ b a, if_pos rfl, if_neg ab, Nat.testBit_xor]
      funext r; by_cases e : r = b <;> simp [put, e]
    · simp only [at_]
      rw [bits_mix (lt _ _), lane_mix (lt _ _) _ a a, lane_mix (lt _ _) _ a b, if_pos rfl, if_neg ab.symm, Nat.testBit_xor]
      funext r; by_cases e : r = a <;> simp [put, e]
  | spp dag P => cases h
  | reset a =>
    obtain ⟨A', B', h, all⟩ := clear_sound (n := n) (fits.1 _ List.mem_cons_self).2 h
    exact ⟨A', B', h, fun p _ i => all p i _⟩
  | measure neg P w =>
    obtain ⟨hn, h⟩ := not_both.1 h
    subst hn
    match P, fits, h with
    | [], _, h => cases h
    | [a], fits, h => exact count_sound hK ((fits.1 _ List.mem_cons_self).2 a List.mem_cons_self) h
    | _ :: _ :: _, _, h => cases h
  | measureReset neg a w =>
    obtain ⟨hn, h⟩ := not_both.1 h
    subst hn
    have hq : a.qubit < n := (fits.1 _ List.mem_cons_self).2 a List.mem_cons_self
    obtain ⟨A₁, B₁, h, reset⟩ := clear_sound (n := n) hq h
    obtain ⟨A', B', h, measure⟩ := count_sound (n := n) hK hq h
    exact ⟨A', B', h, fun p hp i => (measure p hp i).trans (reset _ i _)⟩
  | pad v w => cases h
  | noise faults => exact ⟨A, B, h, fun p _ i => .nil⟩

theorem backLines_sound {n K : Nat} {sets : List (List Nat)} (hK : sets.length ≤ K) {lines : List Line} (fits : ∀ l ∈ lines, l.Fits n) :
    ∀ {p : Pos} {k : Nat → Nat → Bool}, backLines K (2 ^ K - 1) (table K sets 0) lines p.recs k = true →
      ∃ A B, k A B = true ∧ ∀ i, Takes n (lines.flatMap Line.steps) p (at_ K A B i) (at_ K 0 0 i) (sets.getD i []) := by
  induction lines with
  | nil => intro p k h; exact ⟨0, 0, h, fun i => .nil⟩
  | cons l lines ih =>
    intro p k h
    have h : (if! (Nat.ble 0 (l.results p.recs)) then (backLines K (2 ^ K - 1) (table K sets 0) lines (l.results p.recs)
      (backLine K (2 ^ K - 1) (table K sets 0) p.recs l fun A B =>
        if! (Nat.ble 0 A) then (if! (Nat.ble 0 B) then (k A B) else false) else false)) else false : Bool) = true := h
    rw [show Nat.ble 0 (l.results p.recs) = true from Nat.ble_eq_true_of_le (Nat.zero_le _)] at h
    obtain ⟨A, B, h, later⟩ := ih (fun l hl => fits l (List.mem_cons_of_mem _ hl)) (p := { p with recs := l.results p.recs }) h
    obtain ⟨A', B', h, here⟩ := backLine_sound hK (fits l List.mem_cons_self) h
    have h : k A' B' = true := by
      revert h
      cases k A' B' <;> cases Nat.ble 0 A' <;> cases Nat.ble 0 B' <;> simp
    refine ⟨A', B', h, fun i => ?_⟩
    rw [List.flatMap_cons]
    exact (here p rfl i).trans (by rw [lineSteps_after]; exact later i)

/-- Only the zero vector is its own negative. -/
theorem norm_negative {n : Nat} {ψ : State} (h : ψ = scale (sgn true) ψ) : norm n ψ = 0 := by
  rw [show ψ = fun _ => 0 from funext fun i => by
    have h := congrFun h i
    have h₁ := congrArg ScalerCore.Clifford.GInt.re h
    have h₂ := congrArg ScalerCore.Clifford.GInt.im h
    simp only [scale, ScalerCore.Clifford.sgn_true, ScalerCore.Clifford.GInt.mul_parts, ScalerCore.Clifford.GInt.neg_parts,
      ScalerCore.Clifford.GInt.one_parts] at h₁ h₂
    ext <;> simp only [ScalerCore.Clifford.GInt.zero_parts] <;> omega]
  exact ScalerCore.Clifford.norm_zero n

theorem dot_none (n : Nat) (s : Nat → Bool) : ScalerCore.Clifford.dot n (fun _ => false) s = false := by
  induction n with
  | zero => rfl
  | succ n ih => simp [ScalerCore.Clifford.dot, ih]

/-- **All detectors and observables are 0 without noise**, in every run that is possible, if the pass accepts the circuit. -/
theorem _root_.LerProof.Source.zero_of_ok {S : Source} {n : Nat} (fits : ∀ l ∈ S.lines, l.Fits n) (ok : S.valuesOk = true) {o : Nat → Bool}
    (possible : S.Possible n o) : ∀ l ∈ S.detectors ++ S.observables, odd o l = false := by
  intro l hl
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hl
  obtain ⟨A, B, start, takes⟩ := backLines_sound (Nat.le_refl _) fits (p := {}) ok
  have none : ∀ q, lane (S.detectors ++ S.observables).length (2 ^ (S.detectors ++ S.observables).length - 1) 0 q = 0 := lane_zero _
  obtain rfl : A = 0 := Nat.eq_of_beq_eq_true start
  obtain ⟨b, hb, rfl, state⟩ := possible
  have zero : Has n (at_ (S.detectors ++ S.observables).length 0 B i) false (zeros n) := by
    funext s
    simp only [Frame.act, at_, none, Nat.zero_testBit, Bool.xor_false, scale, ScalerCore.Clifford.sgn_false, zeros]
    split
    · grind
    · rename_i h
      have : ScalerCore.Clifford.dot n (fun q => (lane (S.detectors ++ S.observables).length (2 ^ (S.detectors ++ S.observables).length - 1) B q).testBit i) s =
          false := by
        rw [ScalerCore.Clifford.dot_congr (z' := fun _ => false) (s' := s), dot_none]
        intro q hq
        have : s q = false := by simpa using fun hs => h (List.any_eq_true.2 ⟨q, List.mem_range.2 hq, hs⟩)
        rw [this, Bool.and_false, Bool.and_false]
      rw [this, ScalerCore.Clifford.sgn_false]
  have last := takes i ⟨fun _ => false, fun _ => false, zeros n⟩ false zero b hb
  have e : odd b.recs ((S.detectors ++ S.observables).getD i []) = false := by
    cases e : odd b.recs ((S.detectors ++ S.observables).getD i [])
    · rfl
    · refine absurd (norm_negative (n := n) ?_) state
      rw [odd_none, e] at last
      refine Eq.trans (funext fun s => ?_) last
      simp only [Frame.act, at_, none, Nat.zero_testBit, Bool.xor_false, dot_none, ScalerCore.Clifford.sgn_false]
      grind
  rwa [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi] at e

/-- So the results need not be compared with a run without noise. -/
theorem _root_.LerProof.Source.quantum_zero {S : Source} {n : Nat} (fits : ∀ l ∈ S.lines, l.Fits n) (ok : S.valuesOk = true) {o : Nat → Bool}
    (possible : S.Possible n o) (E : Nat → Nat → Bool) :
    S.quantum n o E = S.probability n fun r => E (parities r S.detectors) (parities r S.observables) := by
  have same : ∀ r, ∀ l ∈ S.detectors ++ S.observables, odd (fun i => r i ^^ o i) l = odd r l := fun r l hl => by
    rw [odd_xor, S.zero_of_ok fits ok possible l hl, Bool.xor_false]
  unfold Source.quantum Source.probability
  congr 1; funext r
  rw [parities_congr fun l hl => same r l (List.mem_append_left _ hl), parities_congr fun l hl => same r l (List.mem_append_right _ hl)]

end LerProof.Born
