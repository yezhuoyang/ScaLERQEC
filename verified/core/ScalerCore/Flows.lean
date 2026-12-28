import ScalerCore.FrameSampler

/-!
# Stabilizer flows

A circuit without noise takes operators to operators. For example, `CX 0 1` takes `X₀` to `X₀X₁`. A lattice surgery takes the
logical `X` of one patch to the logical `X` of another patch, but only up to a sign, and results of the circuit give this sign.
Such a statement is a stabilizer flow, `P → Q xor (results M)`. A `Program` in `logical.py` is a list of logical operations, and
it proves with flows that the physical circuit does what the program says.

This file says what a flow means for the quantum state (`Flow`), with the same rules of quantum mechanics as `CircuitQuantum`. It
proves that flows can be used as `logical.py` and Stim use them:

* flows compose (`Flow.comp`), so that each logical operation can be checked alone,
* flows can be multiplied (`Flow.mul`), so that the flows of `X` and `Z` give the flow of `Y`,
* the flows of the single operations are correct (`flow_gate1`, `flow_gate2`, `flow_measure`, `flow_result`, `flow_reset`,
  `flow_feedback`, `flow_elsewhere`), so that with the two rules above one can build the flows of a circuit,
* if an operator flows to results only, then the XOR of these results is its value, with probability 1 (`Flow.probability`).

Not proved: that Stim, which `logical.py` calls, finds and checks flows correctly, and that a circuit with the right flows for all
logical `X` and `Z` is the right circuit. The flows of `SPP` are proved only for operators on other qubits. The fixed sign `e` is
part of a flow here, but `logical.py` does not compare it. So it accepts a circuit that differs from the program by a Pauli
operator, for example the inverse of `S` in place of `S`.
-/

namespace ScalerCore.Clifford

open Frame

/-! ### What a flow is -/

/-- The XOR of the results with the numbers in `M`. Results are counted from the start of the whole circuit. -/
def parity (M : List Nat) (r : Nat → Bool) : Bool := M.foldr (fun m b => r m ^^ b) false

/-- The state is stabilized by `P` (if `s = false`) or by `-P` (if `s = true`). So a measurement of `P` gives `s` with certainty. -/
def Stabilized (P : Product) (s : Bool) (ψ : State) : Prop := P.act ψ = scale (sgn s) ψ

/-- **A stabilizer flow** `P → Q xor (results M)`, with a fixed sign `e`. The circuit `c` begins at the position `p` (so
many results and detectors came before it). If the state before the circuit is stabilized by `P`, up to the sign `s`, then after
the circuit it is stabilized by `Q`, up to the sign `s xor e xor (the results M)`. This holds for every course of events, that is,
for every choice of the random results. An empty `P` means that the circuit makes `Q`, and an empty `Q` that the circuit measures
`P`. -/
structure Flow (c : List Op) (p : Pos) (P Q : Product) (M : List Nat) (e : Bool) : Prop where
  /-- the results `M` exist when the circuit ends -/
  known : ∀ m ∈ M, m < (after c p).recs
  /-- in every course of events, the state after the circuit has the right stabilizer (results that do not exist yet count as 0) -/
  holds : ∀ (D : Nat) (b : Branch), (∀ m, p.recs ≤ m → b.recs m = false) → ∀ s, Stabilized P s b.state →
    ∀ b' ∈ branches D c p b, Stabilized Q ((s ^^ e) ^^ parity M b'.recs) b'.state

theorem parity_append (M M' : List Nat) (r : Nat → Bool) : parity (M ++ M') r = (parity M r ^^ parity M' r) := by
  induction M with
  | nil => simp [parity]
  | cons m M ih => simp only [parity, List.cons_append, List.foldr_cons] at ih ⊢; rw [ih, Bool.xor_assoc]

theorem parity_congr {M : List Nat} {r r' : Nat → Bool} (h : ∀ m ∈ M, r m = r' m) : parity M r = parity M r' := by
  induction M with
  | nil => rfl
  | cons m M ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    have := ih h.2
    simp only [parity, List.foldr_cons] at this ⊢
    rw [h.1, this]

/-- A flow depends only on what the operators do, not on how they are written. -/
theorem Flow.congr {c : List Op} {p : Pos} {P P' Q Q' : Product} {M : List Nat} {e : Bool} (h : Flow c p P Q M e)
    (hP : ∀ ψ, P'.act ψ = P.act ψ) (hQ : ∀ ψ, Q'.act ψ = Q.act ψ) : Flow c p P' Q' M e where
  known := h.known
  holds D b hb s hs b' hb' := (hQ _).trans (h.holds D b hb s ((hP _).symm.trans hs) b' hb')

/-! ### Flows compose -/

theorem recs_le (c : List Op) (p : Pos) : p.recs ≤ (after c p).recs := by
  induction c generalizing p with
  | nil => exact Nat.le_refl _
  | cons op c ih => exact Nat.le_trans (by cases op <;> simp [Op.next]) (ih (op.next p))

/-- Without faults, a circuit writes only new results. -/
theorem recs_later (D : Nat) {c : List Op} (hc : IsIdeal c) {p : Pos} {b b' : Branch} (h : b' ∈ branches D c p b) :
    (∀ m < p.recs, b'.recs m = b.recs m) ∧
      ((∀ m, p.recs ≤ m → b.recs m = false) → ∀ m, (after c p).recs ≤ m → b'.recs m = false) := by
  induction c generalizing p b with
  | nil =>
    obtain rfl := List.mem_singleton.1 h
    exact ⟨fun _ _ => rfl, fun h => h⟩
  | cons op c ih =>
    simp only [IsIdeal, List.mem_cons, forall_eq_or_imp] at hc
    simp only [branches, List.mem_flatMap] at h
    obtain ⟨a, ha, h⟩ := h
    have ih := ih hc.2 h
    have one : (∀ m < p.recs, a.recs m = b.recs m) ∧
        ((∀ m, p.recs ≤ m → b.recs m = false) → ∀ m, (op.next p).recs ≤ m → a.recs m = false) := by
      have new (v : Bool) : (∀ m < p.recs, toggle b.recs p.recs v m = b.recs m) ∧
          ((∀ m, p.recs ≤ m → b.recs m = false) → ∀ m, p.recs + 1 ≤ m → toggle b.recs p.recs v m = false) := by
        refine ⟨fun m hm => ?_, fun h m hm => ?_⟩
        · simp [toggle, only, Nat.ne_of_lt hm]
        · simp [toggle, only, h m (by omega), show m ≠ p.recs by omega]
      cases op with
      | measure neg P =>
        simp only [Op.act, List.mem_cons, List.not_mem_nil, or_false] at ha
        rcases ha with rfl | rfl <;> exact new _
      | pad v =>
        obtain rfl := List.mem_singleton.1 ha
        exact new _
      | reset q =>
        simp only [Op.act, List.mem_cons, List.not_mem_nil, or_false] at ha
        rcases ha with rfl | rfl <;> exact ⟨fun _ _ => rfl, fun h => h⟩
      | error P => simp [Op.isFault] at hc
      | flip => simp [Op.isFault] at hc
      | _ =>
        obtain rfl := List.mem_singleton.1 ha
        exact ⟨fun _ _ => rfl, fun h => h⟩
    exact ⟨fun m hm => (ih.1 m (Nat.lt_of_lt_of_le hm (recs_le [op] p))).trans (one.1 m hm), fun h => ih.2 (one.2 h)⟩

/-- **Flows compose.** If the circuit `A` takes `P` to `Q` up to the results `M`, and the circuit `B` takes `Q` to `R` up to the
results `M'`, then `A` followed by `B` takes `P` to `R` up to all these results. So it is enough to prove each logical operation of
a program alone. -/
theorem Flow.comp {A B : List Op} {p : Pos} {P Q R : Product} {M M' : List Nat} {e e' : Bool} (hA : IsIdeal A) (hB : IsIdeal B)
    (h : Flow A p P Q M e) (h' : Flow B (after A p) Q R M' e') : Flow (A ++ B) p P R (M ++ M') (e ^^ e') where
  known m hm := by
    rw [after_append]
    rcases List.mem_append.1 hm with hm | hm
    · exact Nat.lt_of_lt_of_le (h.known m hm) (recs_le B _)
    · exact h'.known m hm
  holds D b hb s hs b₂ h₂ := by
    rw [branches_append, List.mem_flatMap] at h₂
    obtain ⟨b₁, h₁, h₂⟩ := h₂
    have first := recs_later D hA h₁
    have second := recs_later D hB h₂
    have := h'.holds D b₁ (first.2 hb) _ (h.holds D b hb s hs b₁ h₁) b₂ h₂
    rw [parity_append, parity_congr fun m hm => second.1 m (h.known m hm)]
    rwa [show ((s ^^ (e ^^ e')) ^^ (parity M b₁.recs ^^ parity M' b₂.recs)) =
      ((((s ^^ e) ^^ parity M b₁.recs) ^^ e') ^^ parity M' b₂.recs) by ac_rfl]

/-! ### Products of flows -/

/-- An operator that respects sums. -/
structure Linear (K : State → State) : Prop where
  add : ∀ c ψ φ, K (fun s => ψ s + c * φ s) = fun s => K ψ s + c * K φ s
  scale : ∀ u ψ, K (scale u ψ) = Clifford.scale u (K ψ)

theorem act1_linear (M : Matrix) (q : Nat) : Linear (act1 M q) :=
  ⟨fun c ψ φ => by funext s; simp only [act1, sum2]; grind, act1_scale M q⟩

theorem act2_linear (M : Matrix) (a b : Nat) : Linear (act2 M a b) :=
  ⟨fun c ψ φ => by funext s; simp only [act2, sum2]; grind, act2_scale M a b⟩

theorem product_linear (P : Product) : Linear P.act := ⟨P.act_add, P.act_scale⟩

theorem mix_linear (P : Product) (d : GInt) : Linear (P.mix d) :=
  ⟨fun c ψ φ => by funext s; simp only [Product.mix, P.act_add]; grind,
    fun u ψ => by funext s; simp only [Product.mix, P.act_scale, Clifford.scale]; grind⟩

/-- One course of events, for all initial states at once: the results, the outputs, and the operator that acts on the state. -/
structure Course where
  recs : Nat → Bool
  out : Nat → Bool
  kraus : State → State

def Course.on (x : Course) (ψ : State) : Branch := ⟨x.recs, x.out, x.kraus ψ⟩

theorem act_courses (D : Nat) (op : Op) (p : Pos) (r o : Nat → Bool) :
    ∃ l : List Course, (∀ x ∈ l, Linear x.kraus) ∧ ∀ ψ, op.act D p ⟨r, o, ψ⟩ = l.map (·.on ψ) := by
  have id_linear : Linear fun ψ => ψ := ⟨fun _ _ _ => rfl, fun _ _ => rfl⟩
  cases op with
  | gate1 g q => exact ⟨[⟨r, o, act1 g.matrix q⟩], by simpa using act1_linear .., fun ψ => rfl⟩
  | gate2 g a b => exact ⟨[⟨r, o, act2 g.matrix a b⟩], by simpa using act2_linear .., fun ψ => rfl⟩
  | spp dag P => exact ⟨[⟨r, o, P.mix (if dag then I else -I)⟩], by simpa using mix_linear .., fun ψ => rfl⟩
  | measure neg P =>
    exact ⟨[⟨toggle r p.recs false, o, P.mix (sgn (false ^^ neg))⟩, ⟨toggle r p.recs true, o, P.mix (sgn (true ^^ neg))⟩],
      by simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]; exact ⟨mix_linear .., mix_linear ..⟩,
      fun ψ => rfl⟩
  | reset a =>
    exact ⟨[⟨r, o, act1 (resetMatrix a.x a.z false) a.qubit⟩, ⟨r, o, act1 (resetMatrix a.x a.z true) a.qubit⟩],
      by simp only [List.mem_cons, List.not_mem_nil, or_false, forall_eq_or_imp, forall_eq]; exact ⟨act1_linear .., act1_linear ..⟩,
      fun ψ => rfl⟩
  | pad v => exact ⟨[⟨toggle r p.recs v, o, fun ψ => ψ⟩], by simpa using id_linear, fun ψ => rfl⟩
  | feedback k P =>
    refine ⟨[⟨r, o, fun ψ => if r (p.recs - k) then P.act ψ else ψ⟩], ?_, fun ψ => rfl⟩
    simp only [List.mem_singleton, forall_eq]
    cases r (p.recs - k)
    · simpa using id_linear
    · simpa using product_linear P
  | detector ks => exact ⟨[⟨r, toggle o p.dets (lookback p.recs ks r), fun ψ => ψ⟩], by simpa using id_linear, fun ψ => rfl⟩
  | observable j ks P => exact ⟨[⟨r, toggle o (D + j) (lookback p.recs ks r), fun ψ => ψ⟩], by simpa using id_linear, fun ψ => rfl⟩
  | error P => exact ⟨[⟨r, o, P.act⟩], by simpa using product_linear P, fun ψ => rfl⟩
  | flip => exact ⟨[⟨toggle r (p.recs - 1) true, o, fun ψ => ψ⟩], by simpa using id_linear, fun ψ => rfl⟩

/-- Every course of events of a circuit applies a linear operator to the state (its Kraus operator). Which courses there are, and
what their results are, does not depend on the state. -/
theorem courses (D : Nat) (c : List Op) (p : Pos) (r o : Nat → Bool) :
    ∃ l : List Course, (∀ x ∈ l, Linear x.kraus) ∧ ∀ ψ, branches D c p ⟨r, o, ψ⟩ = l.map (·.on ψ) := by
  induction c generalizing p r o with
  | nil => exact ⟨[⟨r, o, fun ψ => ψ⟩], by simpa using ⟨fun _ _ _ => rfl, fun _ _ => rfl⟩, fun ψ => rfl⟩
  | cons op c ih =>
    obtain ⟨l, hl, h⟩ := act_courses D op p r o
    have all : ∀ l : List Course, (∀ x ∈ l, Linear x.kraus) → ∃ l' : List Course, (∀ x ∈ l', Linear x.kraus) ∧
        ∀ ψ, (l.map (·.on ψ)).flatMap (branches D c (op.next p)) = l'.map (·.on ψ) := fun l => by
      induction l with
      | nil => exact fun _ => ⟨[], by simp, fun ψ => rfl⟩
      | cons x l ihl =>
        intro hx
        simp only [List.mem_cons, forall_eq_or_imp] at hx
        obtain ⟨l₁, h₁, e₁⟩ := ih (op.next p) x.recs x.out
        obtain ⟨l₂, h₂, e₂⟩ := ihl hx.2
        refine ⟨l₁.map (fun y => ⟨y.recs, y.out, fun ψ => y.kraus (x.kraus ψ)⟩) ++ l₂, fun y hy => ?_, fun ψ => ?_⟩
        · rcases List.mem_append.1 hy with hy | hy
          · obtain ⟨y, hy', rfl⟩ := List.mem_map.1 hy
            exact ⟨fun c ψ φ => by simp only [hx.1.add, (h₁ y hy').add], fun u ψ => by simp only [hx.1.scale, (h₁ y hy').scale]⟩
          · exact h₂ y hy
        · rw [List.map_cons, List.flatMap_cons, e₂, List.map_append, List.map_map]
          congr 1
          exact e₁ (x.kraus ψ)
    obtain ⟨l', hl', h'⟩ := all l hl
    exact ⟨l', hl', fun ψ => by rw [branches, h, h']⟩

theorem half {a b : GInt} (h : a + a = b + b) : a = b := by
  have h₁ := congrArg GInt.re h
  have h₂ := congrArg GInt.im h
  simp only [GInt.add_parts] at h₁ h₂
  ext <;> omega

/-- A flow says how the operators move through every course of events: `Q K = ± K P`. -/
theorem Flow.move {c : List Op} {p : Pos} {P Q : Product} {M : List Nat} {e : Bool} (h : Flow c p P Q M e) (hP : P.distinct)
    {D : Nat} {r o : Nat → Bool} (hr : ∀ m, p.recs ≤ m → r m = false) {l : List Course} (hl : ∀ x ∈ l, Linear x.kraus)
    (hc : ∀ ψ, branches D c p ⟨r, o, ψ⟩ = l.map (·.on ψ)) {x : Course} (hx : x ∈ l) (ψ : State) :
    Q.act (x.kraus ψ) = scale (sgn (e ^^ parity M x.recs)) (x.kraus (P.act ψ)) := by
  -- the parts of the state with the two values of `P`
  have part (s : Bool) : Q.act (x.kraus fun i => ψ i + sgn s * P.act ψ i) =
      scale (sgn ((s ^^ e) ^^ parity M x.recs)) (x.kraus fun i => ψ i + sgn s * P.act ψ i) := by
    refine h.holds D ⟨r, o, _⟩ hr s ?_ (x.on _) (by rw [hc]; exact List.mem_map_of_mem hx)
    rw [Stabilized, P.act_add, Product.act_act hP]
    funext i
    cases s <;> simp only [scale, sgn_true, sgn_false] <;> grind
  have p₀ := part false
  have p₁ := part true
  simp only [(hl x hx).add, Q.act_add] at p₀ p₁
  funext i
  have p₀ := congrFun p₀ i
  have p₁ := congrFun p₁ i
  simp only [scale, sgn_xor, sgn_true, sgn_false] at p₀ p₁ ⊢
  apply half
  grind

/-- **Flows can be multiplied.** If a circuit takes `P₁` to `Q₁` and `P₂` to `Q₂`, each up to its results, then it takes the
product `P₁P₂` to `Q₁Q₂`, up to all these results. A Hermitian operator can need a factor `u`, as in `Y = iXZ`, and the sign `e`
appears if the product after the circuit needs `-u`. So if the logical `X` and `Z` have the right flows, then the logical `Y`
has the right flow, with its sign. Every state counts here, also a state that `P₁` and `P₂` do not stabilize. -/
theorem Flow.mul {c : List Op} {p : Pos} {P₁ Q₁ P₂ Q₂ P Q : Product} {M₁ M₂ : List Nat} {e₁ e₂ e : Bool} {u : GInt}
    (h₁ : Flow c p P₁ Q₁ M₁ e₁) (h₂ : Flow c p P₂ Q₂ M₂ e₂) (d₁ : P₁.distinct) (d₂ : P₂.distinct)
    (hP : ∀ ψ, P.act ψ = scale u (P₁.act (P₂.act ψ))) (hQ : ∀ ψ, Q.act ψ = scale (sgn e * u) (Q₁.act (Q₂.act ψ))) :
    Flow c p P Q (M₁ ++ M₂) ((e₁ ^^ e₂) ^^ e) where
  known m hm := (List.mem_append.1 hm).elim (h₁.known m) (h₂.known m)
  holds D b hb s hs b' hb' := by
    obtain ⟨r, o, ψ⟩ := b
    obtain ⟨l, hl, hc⟩ := courses D c p r o
    rw [hc, List.mem_map] at hb'
    obtain ⟨x, hx, rfl⟩ := hb'
    have m₂ := h₂.move d₂ hb hl hc hx ψ
    have m₁ := h₁.move d₁ hb hl hc hx (P₂.act ψ)
    have start := congrArg x.kraus ((hP ψ).symm.trans hs)
    rw [(hl x hx).scale, (hl x hx).scale] at start
    show Q.act (x.kraus ψ) = scale (sgn ((s ^^ ((e₁ ^^ e₂) ^^ e)) ^^ parity (M₁ ++ M₂) x.recs)) (x.kraus ψ)
    rw [hQ, m₂, Q₁.act_scale, m₁, parity_append]
    funext i
    have start := congrFun start i
    simp only [scale, sgn_xor] at start ⊢
    grind

/-- The case without a factor, as for the product of two `X` operators. -/
theorem Flow.times {c : List Op} {p : Pos} {P₁ Q₁ P₂ Q₂ P Q : Product} {M₁ M₂ : List Nat} {e₁ e₂ : Bool}
    (h₁ : Flow c p P₁ Q₁ M₁ e₁) (h₂ : Flow c p P₂ Q₂ M₂ e₂) (d₁ : P₁.distinct) (d₂ : P₂.distinct)
    (hP : ∀ ψ, P.act ψ = P₁.act (P₂.act ψ)) (hQ : ∀ ψ, Q.act ψ = Q₁.act (Q₂.act ψ)) : Flow c p P Q (M₁ ++ M₂) (e₁ ^^ e₂) := by
  have := h₁.mul (e := false) (u := 1) h₂ d₁ d₂ (P := P) (Q := Q) (fun ψ => by rw [hP, scale_one])
    fun ψ => by rw [hQ, show sgn false * 1 = 1 by decide, scale_one]
  simpa using this

/-! ### Operators that become results -/

/-- Only the zero vector is stabilized by `-1`. -/
theorem stabilized_none {n : Nat} {s : Bool} {ψ : State} (h : Stabilized [] s ψ) : s = false ∨ norm n ψ = 0 := by
  cases s with
  | false => exact .inl rfl
  | true =>
    refine .inr ?_
    have : ψ = fun _ => 0 := by
      funext i
      have h := congrFun (show ψ = scale (sgn true) ψ from h) i
      have h₁ := congrArg GInt.re h
      have h₂ := congrArg GInt.im h
      simp only [scale, sgn_true, GInt.mul_parts, GInt.neg_parts, GInt.one_parts] at h₁ h₂
      ext <;> simp only [GInt.zero_parts] <;> omega
    rw [this, norm_zero]

/-- **What a measured operator tells.** If a flow takes `P` to results only, and `P` has the value `s` at the start, then the XOR of
these results is `s xor e` in every course of events that can happen (`norm ≠ 0`). With an empty `P` and `s = false`, these
results are a detector: their XOR is always `e`. -/
theorem Flow.certain {c : List Op} {p : Pos} {P : Product} {M : List Nat} {e : Bool} (h : Flow c p P [] M e) {n D : Nat}
    {b b' : Branch} (hb : ∀ m, p.recs ≤ m → b.recs m = false) {s : Bool} (hs : Stabilized P s b.state)
    (hb' : b' ∈ branches D c p b) (hn : norm n b'.state ≠ 0) : parity M b'.recs = (s ^^ e) := by
  have := (stabilized_none (n := n) (h.holds D b hb s hs b' hb')).resolve_right hn
  revert this
  cases s ^^ e <;> cases parity M b'.recs <;> simp

/-- The same as a probability: Born's rule gives the probability 1 to this value of the XOR. -/
theorem Flow.probability {n : Nat} {c : List Op} {P : Product} {M : List Nat} {e : Bool} (h : Flow c {} P [] M e)
    (hc : ∀ op ∈ c, op.physical n) {ψ : State} (hψ : norm n ψ ≠ 0) {s : Bool} (hs : Stabilized P s ψ) :
    mean n c ψ (fun r _ => if parity M r = (s ^^ e) then 1 else 0) = 1 := by
  have same : weight n (fun r _ => if parity M r = (s ^^ e) then 1 else 0)
      (branches (after c).dets c {} ⟨fun _ => false, fun _ => false, ψ⟩) =
      weight n (fun _ _ => 1) (branches (after c).dets c {} ⟨fun _ => false, fun _ => false, ψ⟩) := by
    unfold weight
    congr 1
    refine List.map_congr_left fun b' hb' => ?_
    by_cases hn : norm n b'.state = 0
    · simp [hn]
    · simp only [if_pos (h.certain (fun _ _ => rfl) hs hb' hn)]
  have factor : ∀ op ∈ c, op.factor ≠ 0 := fun op hop => by
    have scale : ∀ g ∈ table, (g.scale : Int) ≠ 0 := by decide
    have := hc op hop
    cases op with
    | gate1 g q => exact scale g this.1
    | gate2 g a b => exact scale g this.1
    | _ => simp [Op.factor]
  have total : weight n (fun _ _ => 1) (branches (after c).dets c {} ⟨fun _ => false, fun _ => false, ψ⟩) ≠ 0 := by
    rw [weight_total _ hc]
    refine Int.mul_ne_zero ?_ hψ
    clear same h hc
    induction c with
    | nil => simp
    | cons op c ih =>
      simp only [List.mem_cons, forall_eq_or_imp] at factor
      exact Int.mul_ne_zero factor.1 (ih factor.2)
  simp only [mean, same]
  rw [Rat.div_def, Rat.mul_inv_cancel]
  exact_mod_cast total

/-! ### The flows of single operations -/

/-- Operators on different qubits commute. -/
theorem act_comm {P : Product} {q : Nat} (h : ∀ a ∈ P, a.qubit ≠ q) (M : Matrix) (ψ : State) :
    P.act (act1 M q ψ) = act1 M q (P.act ψ) := by
  induction P with
  | nil => rfl
  | cons a P ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    have ih := ih h.2
    simp only [Product.act, List.foldr_cons] at ih ⊢
    rw [ih, act1_comm h.1]

theorem product_comm {P N : Product} (h : ∀ a ∈ P, ∀ b ∈ N, a.qubit ≠ b.qubit) (ψ : State) :
    P.act (N.act ψ) = N.act (P.act ψ) := by
  induction N with
  | nil => rfl
  | cons b N ih =>
    have ih := ih fun a ha b' hb' => h a ha b' (List.mem_cons_of_mem _ hb')
    have e (φ : State) : Product.act (b :: N) φ = act1 (pauli1 b.x b.z) b.qubit (Product.act N φ) := rfl
    rw [e, e, act_comm fun a ha => h a ha b List.mem_cons_self, ih]

theorem act_comm₂ {P : Product} {q r : Nat} (hq : ∀ a ∈ P, a.qubit ≠ q) (hr : ∀ a ∈ P, a.qubit ≠ r) (M : Matrix) (ψ : State) :
    P.act (act2 M q r ψ) = act2 M q r (P.act ψ) := by
  induction P with
  | nil => rfl
  | cons a P ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at hq hr
    have ih := ih hq.2 hr.2
    simp only [Product.act, List.foldr_cons] at ih ⊢
    rw [ih]
    generalize List.foldr _ ψ P = φ
    funext s
    have e (c d v : Bool) : put (put (put s a.qubit v) q c) r d = put (put (put s q c) r d) a.qubit v := by
      rw [put_comm _ hq.1, put_comm _ hr.1]
    simp only [act1, act2, sum2, put_other _ hq.1.symm, put_other _ hr.1.symm, put_other _ hq.1, put_other _ hr.1, e]
    grind

/-- An operator is kept if it commutes with what happens to the state. -/
theorem flow_keep {op : Op} (p : Pos) {P : Product} (h : ∀ D b, ∀ b' ∈ op.act D p b, ∃ K : State → State, Linear K ∧
    b'.state = K b.state ∧ ∀ ψ, P.act (K ψ) = K (P.act ψ)) : Flow [op] p P P [] false where
  known := by simp
  holds D b _ s hs b' hb' := by
    obtain ⟨K, hK, e, hc⟩ := h D b b' (by simpa [branches] using hb')
    rw [Stabilized, e, hc, hs, hK.scale]
    simp [parity]

/-- The qubits on which an operation acts. -/
def Op.touches : Op → List Nat
  | .gate1 _ q => [q]
  | .gate2 _ a b => [a, b]
  | .spp _ N | .measure _ N | .feedback _ N | .error N => N.map (·.qubit)
  | .reset a => [a.qubit]
  | .pad _ | .detector _ | .observable _ _ _ | .flip => []

/-- An operation keeps every operator on other qubits. This is true for each kind of operation. -/
theorem flow_elsewhere (op : Op) (p : Pos) {P : Product} (h : ∀ a ∈ P, a.qubit ∉ op.touches) : Flow [op] p P P [] false := by
  have id_linear : Linear fun ψ => ψ := ⟨fun _ _ _ => rfl, fun _ _ => rfl⟩
  have apart {N : Product} (h : ∀ a ∈ P, a.qubit ∉ N.map (·.qubit)) (ψ : State) : P.act (N.act ψ) = N.act (P.act ψ) :=
    product_comm (fun a ha b hb e => h a ha (e ▸ List.mem_map_of_mem hb)) ψ
  have mix {N : Product} (h : ∀ a ∈ P, a.qubit ∉ N.map (·.qubit)) (c : GInt) (ψ : State) :
      P.act (N.mix c ψ) = N.mix c (P.act ψ) := by
    rw [show N.mix c ψ = fun i => ψ i + c * N.act ψ i from rfl, P.act_add, apart h]; rfl
  refine flow_keep p fun D b b' hb' => ?_
  cases op with
  | gate1 g q =>
    obtain rfl := List.mem_singleton.1 hb'
    exact ⟨_, act1_linear .., rfl, act_comm (fun a ha => by simpa [Op.touches] using h a ha) _⟩
  | gate2 g q r =>
    obtain rfl := List.mem_singleton.1 hb'
    simp only [Op.touches, List.mem_cons, List.not_mem_nil, or_false, not_or] at h
    exact ⟨_, act2_linear .., rfl, act_comm₂ (fun a ha => (h a ha).1) (fun a ha => (h a ha).2) _⟩
  | spp dag N =>
    obtain rfl := List.mem_singleton.1 hb'
    exact ⟨_, mix_linear .., rfl, mix h _⟩
  | measure neg N =>
    simp only [Op.act, List.mem_cons, List.not_mem_nil, or_false] at hb'
    rcases hb' with rfl | rfl <;> exact ⟨_, mix_linear .., rfl, mix h _⟩
  | reset a =>
    simp only [Op.act, List.mem_cons, List.not_mem_nil, or_false] at hb'
    rcases hb' with rfl | rfl <;>
      exact ⟨_, act1_linear .., rfl, act_comm (fun a ha => by simpa [Op.touches] using h a ha) _⟩
  | feedback k N =>
    obtain rfl := List.mem_singleton.1 hb'
    cases hr : b.recs (p.recs - k)
    · exact ⟨_, id_linear, by simp, fun _ => rfl⟩
    · exact ⟨_, product_linear N, by simp, apart h⟩
  | error N =>
    obtain rfl := List.mem_singleton.1 hb'
    exact ⟨_, product_linear N, rfl, apart h⟩
  | _ =>
    obtain rfl := List.mem_singleton.1 hb'
    exact ⟨_, id_linear, rfl, fun _ => rfl⟩

/-- The empty frame does nothing. -/
theorem Frame.act_zero (n : Nat) (ψ : State) : (0 : Frame).act n ψ = ψ := by
  have h (n : Nat) (s : Nat → Bool) : dot n (fun _ => false) s = false := by
    induction n with
    | zero => rfl
    | succ n ih => simp [dot, ih]
  funext s
  simp only [Frame.act, zero_def, h, sgn_false, Bool.xor_false]
  grind

/-- Two products of Pauli matrices commute up to the sign that `Product.anti` computes. -/
theorem product_anti {n : Nat} {P N : Product} (hP : ∀ a ∈ P, a.qubit < n) (hN : ∀ a ∈ N, a.qubit < n) (ψ : State) :
    P.act (N.act ψ) = scale (sgn (P.anti (ofProduct N))) (N.act (P.act ψ)) := by
  obtain ⟨u, _, h⟩ := Product.act_mul hN 0
  simp only [Frame.act_zero, zero_xor] at h
  rw [h, h, P.act_scale, Product.act_frame hP, scale_scale, scale_scale]
  congr 1
  grind

/-- A measurement of `N` keeps every operator that commutes with `N`. -/
theorem flow_measure (neg : Bool) (p : Pos) {n : Nat} {P N : Product} (hP : ∀ a ∈ P, a.qubit < n) (hN : ∀ a ∈ N, a.qubit < n)
    (h : P.anti (ofProduct N) = false) : Flow [.measure neg N] p P P [] false := by
  have mix (c : GInt) (ψ : State) : P.act (N.mix c ψ) = N.mix c (P.act ψ) := by
    rw [show N.mix c ψ = fun i => ψ i + c * N.act ψ i from rfl, P.act_add, product_anti hP hN, h, sgn_false, scale_one]; rfl
  refine flow_keep p fun D b b' hb' => ?_
  simp only [Op.act, List.mem_cons, List.not_mem_nil, or_false] at hb'
  rcases hb' with rfl | rfl <;> exact ⟨_, mix_linear .., rfl, mix _⟩

/-- An operator that has the value 1 for every state. -/
theorem flow_new {op : Op} (p : Pos) {Q : Product} {M : List Nat} {e : Bool} (hM : ∀ m ∈ M, m < (op.next p).recs)
    (h : ∀ D b, (∀ m, p.recs ≤ m → b.recs m = false) → ∀ b' ∈ op.act D p b, ∃ K : State → State, Linear K ∧
      b'.state = K b.state ∧ ∀ ψ, Q.act (K ψ) = scale (sgn (e ^^ parity M b'.recs)) (K ψ)) : Flow [op] p [] Q M e where
  known := hM
  holds D b hb s hs b' hb' := by
    obtain ⟨K, hK, e', h⟩ := h D b hb b' (by simpa [branches] using hb')
    have hs : K b.state = scale (sgn s) (K b.state) := (congrArg K (show b.state = _ from hs)).trans (hK.scale _ _)
    rw [Stabilized, e', h, Bool.xor_assoc, sgn_xor s, ← scale_scale]
    funext i
    have := congrFun hs i
    simp only [scale] at this ⊢
    grind

/-- After a measurement of `N`, the state is stabilized by `N`, and its result is the sign. With `Flow.mul` it follows that an
operator `P` that commutes with `N` can become `PN`, up to this result. -/
theorem flow_result (neg : Bool) {N : Product} (hN : N.distinct) (p : Pos) : Flow [.measure neg N] p [] N [p.recs] neg := by
  refine flow_new p (fun m hm => by rw [List.mem_singleton.1 hm]; exact Nat.lt_succ_self _) fun D b hb b' hb' => ?_
  have key (v : Bool) : ∃ K : State → State, Linear K ∧ (b.measure p.recs neg N v).state = K b.state ∧
      ∀ ψ, N.act (K ψ) = scale (sgn (neg ^^ parity [p.recs] (b.measure p.recs neg N v).recs)) (K ψ) := by
    refine ⟨N.mix (sgn (v ^^ neg)), mix_linear .., rfl, fun ψ => ?_⟩
    have hv : parity [p.recs] (b.measure p.recs neg N v).recs = v := by
      simp [parity, Branch.measure, toggle, only, hb p.recs (Nat.le_refl _)]
    rw [hv, show N.mix (sgn (v ^^ neg)) ψ = fun i => ψ i + sgn (v ^^ neg) * N.act ψ i from rfl, N.act_add, Product.act_act hN]
    funext i
    cases v <;> cases neg <;> simp [scale] <;> grind
  simp only [Op.act, List.mem_cons, List.not_mem_nil, or_false] at hb'
  rcases hb' with rfl | rfl <;> exact key _

/-- Two operators on one qubit are one operator: the product of the matrices. -/
theorem act1_act1 (A B : Matrix) (q : Nat) (ψ : State) : act1 A q (act1 B q ψ) = fun s =>
    sum2 fun c => (sum2 fun k => A.entry (s q).toNat k.toNat * B.entry k.toNat c.toNat) * ψ (put s q c) := by
  funext s
  simp only [act1, sum2, put_same, put_put]
  grind

/-- After a reset in the basis `X`, `Y` or `Z`, the qubit is stabilized by this operator. -/
theorem flow_reset {a : Factor} (h : (a.x || a.z) = true) (p : Pos) : Flow [.reset a] p [] [a] [] false := by
  have key : ∀ x z t : Bool, (x || z) = true → ∀ r c : Bool, (sum2 fun k => (pauli1 x z).entry r.toNat k.toNat *
      (resetMatrix x z t).entry k.toNat c.toNat) = (resetMatrix x z t).entry r.toNat c.toNat := by decide
  have fixed (t : Bool) (ψ : State) : Product.act [a] (act1 (resetMatrix a.x a.z t) a.qubit ψ) =
      act1 (resetMatrix a.x a.z t) a.qubit ψ := by
    rw [show ∀ φ, Product.act [a] φ = act1 (pauli1 a.x a.z) a.qubit φ from fun _ => rfl, act1_act1]
    simp only [key _ _ t h]; rfl
  refine flow_new p (by simp) fun D b _ b' hb' => ?_
  simp only [Op.act, List.mem_cons, List.not_mem_nil, or_false] at hb'
  rcases hb' with rfl | rfl <;>
    exact ⟨_, act1_linear .., rfl, fun ψ => by rw [fixed]; simp [parity, scale_one]⟩

/-- A Pauli operator `N` that is applied when the result `k` places back is 1 keeps each operator that commutes with `N`. An
operator that anticommutes with `N` gets this result as its sign. -/
theorem flow_feedback (p : Pos) {n k : Nat} {P N : Product} (hP : ∀ a ∈ P, a.qubit < n) (hN : ∀ a ∈ N, a.qubit < n)
    (hk : 0 < k ∧ k ≤ p.recs) :
    Flow [.feedback k N] p P P (if P.anti (ofProduct N) then [p.recs - k] else []) false where
  known m hm := by
    split at hm
    · rw [List.mem_singleton.1 hm]; show p.recs - k < p.recs; omega
    · simp at hm
  holds D b _ s hs b' hb' := by
    obtain rfl : b' = _ := by simpa [branches, Op.act] using hb'
    have e : parity (if P.anti (ofProduct N) then [p.recs - k] else []) b.recs = (P.anti (ofProduct N) && b.recs (p.recs - k)) := by
      cases P.anti (ofProduct N) <;> simp [parity]
    simp only [Stabilized, e]
    cases hr : b.recs (p.recs - k)
    · simpa [hr, Stabilized] using hs
    · simp only [if_true, Bool.and_true, Bool.xor_false]
      rw [product_anti hP hN, hs, N.act_scale, scale_scale, ← sgn_xor, Bool.xor_comm]

/-! ### Gates -/

/-- Row `i` of the gate table, as an identity of matrices: `P' M = ± M P` for the generator `P` and its image `P'`. -/
abbrev Gate.Moved₁ (g : Gate) : Prop := ∀ i < 2, ∀ r c : Bool,
  (sum2 fun k => (pauli1 ((g.image.getD i 0).testBit 0) ((g.image.getD i 0).testBit 1)).entry r.toNat k.toNat *
      g.matrix.entry k.toNat c.toNat) =
    sgn (g.negative.testBit i) * sum2 fun k => g.matrix.entry r.toNat k.toNat * (pauli1 (i == 0) (i == 1)).entry k.toNat c.toNat

/-- The same for gates on two qubits. -/
abbrev Gate.Moved₂ (g : Gate) : Prop := ∀ i < 4, ∀ r₁ r₂ c₁ c₂ : Bool,
  (sum2 fun k₁ => sum2 fun k₂ => (pauli1 ((g.image.getD i 0).testBit 0) ((g.image.getD i 0).testBit 1)).entry r₁.toNat k₁.toNat *
      (pauli1 ((g.image.getD i 0).testBit 2) ((g.image.getD i 0).testBit 3)).entry r₂.toNat k₂.toNat *
      g.matrix.entry (k₁.toNat + 2 * k₂.toNat) (c₁.toNat + 2 * c₂.toNat)) =
    sgn (g.negative.testBit i) * sum2 fun k₁ => sum2 fun k₂ => g.matrix.entry (r₁.toNat + 2 * r₂.toNat) (k₁.toNat + 2 * k₂.toNat) *
      (pauli1 (i == 0) (i == 1)).entry k₁.toNat c₁.toNat * (pauli1 (i == 2) (i == 3)).entry k₂.toNat c₂.toNat

theorem table_moved₁ : ∀ g ∈ table, g.qubits = 1 → g.Moved₁ := by decide +kernel
theorem table_moved₂ : ∀ g ∈ table, g.qubits = 2 → g.Moved₂ := by decide +kernel

/-- A gate that takes `P` to `±Q`. -/
theorem flow_gate {op : Op} (p : Pos) {P Q : Product} {e : Bool} {K : State → State} (hK : Linear K)
    (h : ∀ D b, op.act D p b = [{ b with state := K b.state }]) (move : ∀ ψ, Q.act (K ψ) = scale (sgn e) (K (P.act ψ))) :
    Flow [op] p P Q [] e where
  known := by simp
  holds D b _ s hs b' hb' := by
    obtain rfl : b' = _ := by simpa [branches, h] using hb'
    rw [Stabilized, move, hs, hK.scale, scale_scale, ← sgn_xor]
    simp [parity, Bool.xor_comm]

/-- **The gate table is correct, with its signs.** Each gate on one qubit takes `X` (row 0) and `Z` (row 1) to the operator in its
row of the table, and the table has the right sign. -/
theorem flow_gate1 {g : Gate} (hg : g ∈ table) (h₁ : g.qubits = 1) (q : Nat) (p : Pos) {i : Nat} (hi : i < 2) :
    Flow [.gate1 g q] p [⟨q, i == 0, i == 1⟩] [⟨q, (g.image.getD i 0).testBit 0, (g.image.getD i 0).testBit 1⟩] []
      (g.negative.testBit i) := by
  refine flow_gate p (act1_linear g.matrix q) (fun _ _ => rfl) fun ψ => ?_
  have h := table_moved₁ g hg h₁ i hi
  rw [show ∀ a φ, Product.act [a] φ = act1 (pauli1 a.x a.z) a.qubit φ from fun _ _ => rfl,
    show ∀ a φ, Product.act [a] φ = act1 (pauli1 a.x a.z) a.qubit φ from fun _ _ => rfl, act1_act1, act1_act1]
  funext s
  simp only [h, scale]
  simp only [sum2]
  grind

/-- The same for each gate on two qubits, with the rows `X₀`, `Z₀`, `X₁`, `Z₁`. -/
theorem flow_gate2 {g : Gate} (hg : g ∈ table) (h₂ : g.qubits = 2) {a b : Nat} (hab : a ≠ b) (p : Pos) {i : Nat} (hi : i < 4) :
    Flow [.gate2 g a b] p [⟨a, i == 0, i == 1⟩, ⟨b, i == 2, i == 3⟩]
      [⟨a, (g.image.getD i 0).testBit 0, (g.image.getD i 0).testBit 1⟩,
        ⟨b, (g.image.getD i 0).testBit 2, (g.image.getD i 0).testBit 3⟩] [] (g.negative.testBit i) := by
  refine flow_gate p (act2_linear g.matrix a b) (fun _ _ => rfl) fun ψ => ?_
  have h := table_moved₂ g hg h₂ i hi
  have two (x y : Factor) (φ : State) :
      Product.act [x, y] φ = act1 (pauli1 x.x x.z) x.qubit (act1 (pauli1 y.x y.z) y.qubit φ) := rfl
  have twice (s : Nat → Bool) (c d c' d' : Bool) : put (put (put (put s a c) b d) a c') b d' = put (put s a c') b d' := by
    rw [put_comm _ hab.symm, put_put, put_put]
  have left (A B : Matrix) : act1 A a (act1 B b (act2 g.matrix a b ψ)) = fun s => sum2 fun c₁ => sum2 fun c₂ =>
      (sum2 fun k₁ => sum2 fun k₂ => A.entry (s a).toNat k₁.toNat * B.entry (s b).toNat k₂.toNat *
        g.matrix.entry (k₁.toNat + 2 * k₂.toNat) (c₁.toNat + 2 * c₂.toNat)) * ψ (put (put s a c₁) b c₂) := by
    funext s
    simp only [act1, act2, sum2, put_same, put_other _ hab, put_other _ hab.symm, twice]
    grind
  have right (A B : Matrix) : act2 g.matrix a b (act1 A a (act1 B b ψ)) = fun s => sum2 fun c₁ => sum2 fun c₂ =>
      (sum2 fun k₁ => sum2 fun k₂ => g.matrix.entry ((s a).toNat + 2 * (s b).toNat) (k₁.toNat + 2 * k₂.toNat) *
        A.entry k₁.toNat c₁.toNat * B.entry k₂.toNat c₂.toNat) * ψ (put (put s a c₁) b c₂) := by
    funext s
    have twice' (c d c' d' : Bool) : put (put (put (put s a c) b d) a c') b d' = put (put s a c') b d' := twice s c d c' d'
    simp only [act1, act2, sum2, put_same, put_other _ hab, put_other _ hab.symm, twice']
    grind
  rw [two, two, left, right]
  funext s
  simp only [h, scale]
  simp only [sum2]
  grind

/-! ### An example -/

section Example

/-- Qubit 1 begins in the state `|+⟩`. Then `Z₀Z₁` is measured (result 0), and at last `X₀` (result 1). This moves the state of
qubit 0 to qubit 1. Lattice surgery moves a logical qubit in the same way. -/
def surgery : List Op := [.reset ⟨1, true, false⟩, .measure false [⟨0, false, true⟩, ⟨1, false, true⟩],
  .measure false [⟨0, true, false⟩]]

theorem act_one (a : Factor) (ψ : State) : Product.act [a] ψ = act1 (pauli1 a.x a.z) a.qubit ψ := rfl

/-- The product of `a` and `b`, times `b`, is `a`. -/
theorem cancel (a b : Factor) (ψ : State) : Product.act [a] ψ = Product.act [a, b] (Product.act [b] ψ) := by
  rw [show ∀ φ, Product.act [a, b] φ = act1 (pauli1 a.x a.z) a.qubit (act1 (pauli1 b.x b.z) b.qubit φ) from fun _ => rfl,
    act_one, act_one, factor_factor]

/-- `X₀` becomes `X₁`, with the sign of the result 1. -/
theorem surgery_x : Flow surgery {} [⟨0, true, false⟩] [⟨1, true, false⟩] [1] false := by
  -- the reset makes `X₁`, which has the value 1, so that `X₀` becomes `X₁X₀`
  have h₁ : Flow [.reset ⟨1, true, false⟩] {} [⟨0, true, false⟩] [⟨1, true, false⟩, ⟨0, true, false⟩] [] false :=
    (flow_reset (a := ⟨1, true, false⟩) rfl {}).times (flow_elsewhere _ {} (P := [⟨0, true, false⟩]) (by simp [Op.touches])) rfl rfl
      (fun _ => rfl) fun _ => rfl
  -- `X₁X₀` commutes with `Z₀Z₁`
  have h₂ : Flow [.measure false [⟨0, false, true⟩, ⟨1, false, true⟩]] {} [⟨1, true, false⟩, ⟨0, true, false⟩]
      [⟨1, true, false⟩, ⟨0, true, false⟩] [] false := flow_measure (n := 2) false {} (by decide) (by decide) (by decide)
  -- the last measurement takes `X₀` away, because its value is the result
  have h₃ : Flow [.measure false [⟨0, true, false⟩]] ⟨1, 0⟩ [⟨1, true, false⟩, ⟨0, true, false⟩] [⟨1, true, false⟩] [1] false :=
    (flow_measure (n := 2) false ⟨1, 0⟩ (P := [⟨1, true, false⟩, ⟨0, true, false⟩]) (by decide) (by decide) (by decide)).times
      (flow_result false (N := [⟨0, true, false⟩]) rfl ⟨1, 0⟩) rfl rfl (fun _ => rfl) (cancel _ _)
  exact h₁.comp (B := [_, _]) (by unfold IsIdeal; decide) (by unfold IsIdeal; decide)
    (h₂.comp (B := [_]) (by unfold IsIdeal; decide) (by unfold IsIdeal; decide) h₃)

/-- `Z₀` becomes `Z₁`, with the sign of the result 0. -/
theorem surgery_z : Flow surgery {} [⟨0, false, true⟩] [⟨1, false, true⟩] [0] false := by
  have h₁ : Flow [.reset ⟨1, true, false⟩] {} [⟨0, false, true⟩] [⟨0, false, true⟩] [] false :=
    flow_elsewhere _ {} (by simp [Op.touches])
  -- the result gives the value of `Z₀Z₁`, and `Z₀` times `Z₀Z₁` is `Z₁`
  have h₂ : Flow [.measure false [⟨0, false, true⟩, ⟨1, false, true⟩]] {} [⟨0, false, true⟩] [⟨1, false, true⟩] [0] false :=
    (flow_measure (n := 2) false {} (P := [⟨0, false, true⟩]) (by decide) (by decide) (by decide)).times
      (flow_result false (N := [⟨0, false, true⟩, ⟨1, false, true⟩]) rfl {}) rfl rfl (fun _ => rfl)
      fun ψ => by
        rw [show ∀ φ, Product.act [⟨0, false, true⟩, ⟨1, false, true⟩] φ =
          Product.act [⟨0, false, true⟩] (Product.act [⟨1, false, true⟩] φ) from fun _ => rfl, Product.act_act rfl]
  have h₃ : Flow [.measure false [⟨0, true, false⟩]] ⟨1, 0⟩ [⟨1, false, true⟩] [⟨1, false, true⟩] [] false :=
    flow_measure (n := 2) false ⟨1, 0⟩ (by decide) (by decide) (by decide)
  exact h₁.comp (B := [_, _]) (by unfold IsIdeal; decide) (by unfold IsIdeal; decide)
    (h₂.comp (B := [_]) (by unfold IsIdeal; decide) (by unfold IsIdeal; decide) h₃)

/-- `Y = iXZ`. -/
theorem y_eq (q : Nat) (ψ : State) :
    Product.act [⟨q, true, true⟩] ψ = scale I (Product.act [⟨q, true, false⟩] (Product.act [⟨q, false, true⟩] ψ)) := by
  have key : ∀ r c : Bool, (pauli1 true true).entry r.toNat c.toNat =
      I * sum2 fun k => (pauli1 true false).entry r.toNat k.toNat * (pauli1 false true).entry k.toNat c.toNat := by decide
  rw [act_one, act_one, act_one, act1_act1]
  funext s
  simp only [act1, scale, key]
  simp only [sum2]
  grind

/-- So `Y₀` becomes `Y₁`, with the signs of both results. -/
theorem surgery_y : Flow surgery {} [⟨0, true, true⟩] [⟨1, true, true⟩] [1, 0] false :=
  surgery_x.mul (e := false) (u := I) surgery_z rfl rfl (y_eq 0) fun ψ => by rw [y_eq, show sgn false * I = I by decide]

/-- If `X₁` is measured at the end (result 2), then the XOR of the results 1 and 2 is the value that `X₀` had at the beginning. -/
example {ψ : State} (hψ : norm 2 ψ ≠ 0) {s : Bool} (hs : Stabilized [⟨0, true, false⟩] s ψ) :
    mean 2 (surgery ++ [.measure false [⟨1, true, false⟩]]) ψ (fun r _ => if parity [1, 2] r = s then 1 else 0) = 1 := by
  have last : Flow [.measure false [⟨1, true, false⟩]] ⟨2, 0⟩ [⟨1, true, false⟩] [] [2] false :=
    (flow_measure (n := 2) false ⟨2, 0⟩ (P := [⟨1, true, false⟩]) (by decide) (by decide) (by decide)).times
      (flow_result false (N := [⟨1, true, false⟩]) rfl ⟨2, 0⟩) rfl rfl (fun _ => rfl) fun ψ => (Product.act_act rfl ψ).symm
  have physical : ∀ op ∈ surgery ++ [.measure false [⟨1, true, false⟩]], op.physical 2 := by
    simp [surgery, Op.physical]; decide
  simpa using (surgery_x.comp (B := [_]) (by unfold IsIdeal; decide) (by unfold IsIdeal; decide) last).probability physical hψ hs

end Example

end ScalerCore.Clifford
