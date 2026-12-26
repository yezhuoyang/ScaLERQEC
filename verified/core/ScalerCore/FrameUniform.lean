import ScalerCore.CircuitTotal
import ScalerCore.Certificate

/-!
# What can happen without noise

A circuit without faults still has random results. Here is the proof that any two courses of events that are both possible differ
by a frame, and that this frame comes from *gauge operators*: Pauli operators that stabilize the state, because a qubit has just been
reset or the operator has just been measured (`known_all`). `ScalerCore/FrameSampler.lean` draws the conclusion for the
outputs.

The proof follows the group of all Pauli operators that stabilize the state, up to a sign. At the start these are the
products of `Z`. The group is always maximal: a Pauli operator that commutes with all stabilizers is one of them. Now measure
`Q`. If `Q` commutes with all stabilizers, then the state is an eigenvector of `Q`, and only one result is possible.
Otherwise some stabilizer `g` anticommutes with `Q`. Applying `g` just before the measurement does nothing to the state, but it
exchanges the two results. So the two branches differ by the frame that `g` becomes in the measurement.
-/

namespace ScalerCore.Clifford

open Frame

/-! ### When the errors of two frames anticommute -/

/-- Whether the Pauli errors of two frames anticommute. -/
def Frame.anti (n : Nat) (f g : Frame) : Bool := dot n f.x g.z ^^ dot n f.z g.x

/-- The frames have the same Pauli error. -/
def Agree (f g : Frame) : Prop := f.x = g.x ∧ f.z = g.z

theorem dot_comm (n : Nat) (z s : Nat → Bool) : dot n z s = dot n s z := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [dot, ih, Bool.and_comm]

theorem dot_xor (n : Nat) (z s t : Nat → Bool) : dot n z (fun q => s q ^^ t q) = (dot n z s ^^ dot n z t) := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [dot, ih, Bool.and_xor_distrib_left]; ac_rfl

theorem dot_zero (n : Nat) (z : Nat → Bool) : dot n z (fun _ => false) = false := by
  induction n with
  | zero => rfl
  | succ n ih => simp [dot, ih]

theorem dot_only {n q : Nat} (hq : q < n) (z : Nat → Bool) (b : Bool) : dot n z (only q b) = (z q && b) := by
  have h := dot_put hq z (fun _ => false) (z q) b
  rw [put_self, dot_zero, Bool.false_xor, show put (fun _ => false) q b = only q b by funext r; simp [put, only]] at h
  exact h

theorem Frame.anti_comm (n : Nat) (f g : Frame) : f.anti n g = g.anti n f := by
  simp only [Frame.anti, dot_comm n f.x, dot_comm n f.z, Bool.xor_comm]

theorem Frame.anti_self (n : Nat) (f : Frame) : f.anti n f = false := by
  simp only [Frame.anti, dot_comm n f.x, Bool.xor_self]

theorem Frame.anti_xor (n : Nat) (f g h : Frame) : f.anti n (g ^^^ h) = (f.anti n g ^^ f.anti n h) := by
  simp only [Frame.anti, xor_def, dot_xor]; ac_rfl

theorem Frame.anti_zero (n : Nat) (f : Frame) : f.anti n 0 = false := by simp [Frame.anti, zero_def, dot_zero]

theorem Frame.anti_keep (n : Nat) (f g : Frame) (b : Bool) : f.anti n (keep b g) = (b && f.anti n g) := by
  cases b <;> simp [anti_zero]

theorem Frame.anti_congr (n : Nat) (f : Frame) {g h : Frame} (e : Agree g h) : f.anti n g = f.anti n h := by
  simp only [Frame.anti, e.1, e.2]

theorem Product.anti_eq {n : Nat} {P : Product} (h : ∀ a ∈ P, a.qubit < n) (f : Frame) : P.anti f = f.anti n (ofProduct P) := by
  induction P with
  | nil => exact (Frame.anti_zero n f).symm
  | cons a P ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    have ih := ih h.2
    rw [show ofProduct (a :: P) = ofFactor a ^^^ ofProduct P from rfl, Frame.anti_xor, ← ih]
    simp only [Product.anti, List.foldr_cons, ofFactor, Frame.anti_xor, Frame.anti_keep]
    congr 1
    simp only [Frame.anti, ofX, ofZ, zero_def, dot_zero, dot_only h.1]
    simp [Bool.xor_comm]

/-! ### Unitary operations permute the Pauli operators and keep their commutation relations -/

/-- The operation is a unitary gate or rotation. -/
def Op.isUnitary : Op → Bool
  | .gate1 .. | .gate2 .. | .spp .. => true
  | _ => false

theorem xor_rest : ∀ r r' a a' b b' : Bool, (a ^^ a') = (b ^^ b') → ((r ^^ a) ^^ (r' ^^ a')) = ((r ^^ b) ^^ (r' ^^ b')) := by
  decide

section
variable {n : Nat} (D : Nat) {op : Op} (hu : op.isUnitary = true) (hop : op.physical n) (p : Pos)
include hu hop

/-- A unitary operation keeps commutation relations. -/
theorem step_anti (f g : Frame) : (step D op p f).anti n (step D op p g) = f.anti n g := by
  cases op with
  | gate1 u q =>
    obtain ⟨hg, h₁, hq⟩ := hop
    have key := (table_permutes₁ u hg h₁ (f.x q) (f.z q)).2 (g.x q) (g.z q)
    have rest (z s : Nat → Bool) : dot n z s = (dot n (put z q false) s ^^ (z q && s q)) := by
      rw [← dot_put hq, put_self, put_self]
    simp only [Frame.anti, step, dot_put hq]
    rw [rest f.x, rest f.z]
    exact xor_rest _ _ _ _ _ _ key
  | gate2 u a b =>
    obtain ⟨hg, h₂, hab, ha, hb⟩ := hop
    have key := (table_permutes₂ u hg h₂ (f.x a) (f.z a) (f.x b) (f.z b)).2 (g.x a) (g.z a) (g.x b) (g.z b)
    have rest (z s : Nat → Bool) : dot n z s =
        (dot n (put (put z a false) b false) s ^^ ((z a && s a) ^^ (z b && s b))) := by
      rw [← dot_put₂ ha hb hab, put_self, put_self, put_self, put_self]
    simp only [Frame.anti, step, dot_put₂ ha hb hab]
    rw [rest f.x, rest f.z]
    exact xor_rest _ _ _ _ _ _ key
  | spp dag P =>
    have left (f g h : Frame) : (f ^^^ g).anti n h = (f.anti n h ^^ g.anti n h) := by
      rw [Frame.anti_comm, Frame.anti_xor, h.anti_comm, h.anti_comm]
    have kl (b : Bool) (f g : Frame) : (keep b f).anti n g = (b && f.anti n g) := by
      rw [Frame.anti_comm, Frame.anti_keep, Frame.anti_comm]
    simp only [step, left, Frame.anti_xor, kl, Frame.anti_keep, Product.anti_eq hop.2, Frame.anti_self,
      (ofProduct P).anti_comm n g]
    cases f.anti n (ofProduct P) <;> cases g.anti n (ofProduct P) <;> simp
  | _ => simp [Op.isUnitary] at hu

/-- A unitary operation reaches every Pauli operator. -/
theorem step_onto {f : Frame} (hf : f.Below n) : ∃ g : Frame, g.Below n ∧ Agree (step D op p g) f := by
  cases op with
  | gate1 u q =>
    obtain ⟨hg, h₁, hq⟩ := hop
    obtain ⟨⟨x, z, hx, hz⟩, -⟩ := table_permutes₁ u hg h₁ (f.x q) (f.z q)
    refine ⟨{ f with x := put f.x q x, z := put f.z q z }, fun r hr => ?_, ?_, ?_⟩
    · simp [put, hf r hr, show r ≠ q by omega]
    all_goals simp [step, put_same, hx, hz, put_put]
  | gate2 u a b =>
    obtain ⟨hg, h₂, hab, ha, hb⟩ := hop
    obtain ⟨⟨x₁, z₁, x₂, z₂, h₁, h₂, h₃, h₄⟩, -⟩ := table_permutes₂ u hg h₂ (f.x a) (f.z a) (f.x b) (f.z b)
    have undo (s : Nat → Bool) (v w : Bool) : put (put (put (put s a v) b w) a (s a)) b (s b) = s := by
      rw [put_comm _ hab.symm, put_put, put_put, put_self, put_self]
    refine ⟨{ f with x := put (put f.x a x₁) b x₂, z := put (put f.z a z₁) b z₂ }, fun r hr => ?_, ?_, ?_⟩
    · simp [put, hf r hr, show r ≠ a by omega, show r ≠ b by omega]
    all_goals simp [step, put_same, put_other _ hab, h₁, h₂, h₃, h₄, undo]
  | spp dag P =>
    refine ⟨step D (.spp dag P) p f, step_below D hop p hf, ?_⟩
    · have : P.anti (keep (P.anti f) (ofProduct P)) = false := by
        rw [Product.anti_eq hop.2, Frame.anti_comm, Frame.anti_keep, Frame.anti_self, Bool.and_false]
      simp only [step, Product.anti_xor, xor_assoc, ← keep_xor, this]
      simp [Agree]
  | _ => simp [Op.isUnitary] at hu

omit hop in
theorem step_agree {f g : Frame} (h : Agree f g) : Agree (step D op p f) (step D op p g) := by
  have anti (P : Product) : P.anti f = P.anti g := by
    induction P with
    | nil => rfl
    | cons a P ih => simp only [Product.anti, List.foldr_cons] at ih ⊢; rw [ih, h.1, h.2]
  cases op with
  | gate1 u q => simp [Agree, step, h.1, h.2]
  | gate2 u a b => simp [Agree, step, h.1, h.2]
  | spp dag P => constructor <;> funext q <;> simp [step, anti, h.1, h.2]
  | _ => simp [Op.isUnitary] at hu

end

/-! ### Frames as symmetries of branches -/

theorem Frame.act_act (n : Nat) (f g : Frame) (ψ : State) :
    f.act n (g.act n ψ) = scale (sgn (dot n f.z g.x)) ((f ^^^ g).act n ψ) := by
  funext s
  simp only [Frame.act, scale, xor_def, Bool.xor_assoc, dot_comm n (fun q => f.z q ^^ g.z q), dot_xor]
  simp only [dot_comm n _ f.z, dot_comm n _ g.z, dot_xor, sgn_xor]
  cases dot n f.z g.x <;> simp <;> grind

theorem Shifted.trans {n : Nat} {f g : Frame} {b₁ b₂ b₃ : Branch} (h₁ : Shifted n f b₁ b₂) (h₂ : Shifted n g b₂ b₃) :
    Shifted n (f ^^^ g) b₁ b₃ := by
  refine ⟨?_, ?_, ?_⟩
  · rw [h₁.recs, h₂.recs]; funext m; simp only [xor_def]; ac_rfl
  · rw [h₁.out, h₂.out]; funext m; simp only [xor_def]; ac_rfl
  · obtain ⟨u, hu, e₁⟩ := h₁.state
    obtain ⟨v, hv, e₂⟩ := h₂.state
    refine ⟨u * v * sgn (dot n f.z g.x), by rw [GInt.normSq_mul, GInt.normSq_mul, hu, hv, normSq_sgn]; rfl, ?_⟩
    rw [e₁, e₂, Frame.act_scale, Frame.act_act, scale_scale, scale_scale]

/-- An error `P` that changes the state at most by a phase. -/
theorem shifted_product {n : Nat} {P : Product} (hP : ∀ a ∈ P, a.qubit < n) {b : Branch} {u : GInt} (hu : u * u = 1)
    (hu' : u.normSq = 1) (h : P.act b.state = scale u b.state) : Shifted n (ofProduct P) b b := by
  refine ⟨by simp, by simp, ?_⟩
  obtain ⟨v, hv, e⟩ := (shifted_self n b).state.left hP
  refine ⟨u * v, by rw [GInt.normSq_mul, hu', hv]; rfl, ?_⟩
  have := congrArg (scale u) e
  rwa [h, scale_scale, scale_scale, hu, scale_one, zero_xor] at this

/-- Right after a measurement of `P` the state is an eigenvector of `P`. -/
theorem measure_fixed {n : Nat} (b : Branch) (m : Nat) (neg : Bool) {P : Product} (hd : P.distinct)
    (hP : ∀ a ∈ P, a.qubit < n) (v : Bool) : Shifted n (ofProduct P) (b.measure m neg P v) (b.measure m neg P v) := by
  have sq : ∀ b : Bool, sgn b * sgn b = 1 := by decide
  refine shifted_product hP (sq (v ^^ neg)) (normSq_sgn _) ?_
  have mix (c : GInt) (φ : State) : P.mix c φ = fun s => φ s + c * P.act φ s := rfl
  simp only [Branch.measure, mix, P.act_add, Product.act_act hd]
  funext s
  have := sq (v ^^ neg)
  simp only [scale]; grind

/-- After a reset the state is an eigenvector of the basis of the reset. -/
theorem reset_fixed {n : Nat} (b : Branch) {a : Factor} (h₀ : (a.x || a.z) = true) (hq : a.qubit < n) (t : Bool) :
    Shifted n (ofProduct [a]) (b.reset a t) (b.reset a t) := by
  refine shifted_product (u := 1) (by simpa using hq) (by decide) (by decide) ?_
  have key : ∀ x z t r c : Bool, (x || z) = true → sum2 (fun k => (pauli1 x z).entry r.toNat k.toNat *
      (resetMatrix x z t).entry k.toNat c.toNat) = (resetMatrix x z t).entry r.toNat c.toNat := by decide
  funext s
  have k₀ := key a.x a.z t (s a.qubit) false h₀
  have k₁ := key a.x a.z t (s a.qubit) true h₀
  simp only [Product.act, List.foldr, Branch.reset, act1, scale, put_same, put_put, sum2] at k₀ k₁ ⊢
  grind

theorem GInt.eq_zero {a : GInt} (h : a.normSq = 0) : a = 0 := by
  have h₁ : 0 ≤ a.re * a.re := by rw [← Int.natAbs_mul_self]; omega
  have h₂ : 0 ≤ a.im * a.im := by rw [← Int.natAbs_mul_self]; omega
  simp only [GInt.normSq] at h
  have h₃ : a.re * a.re = 0 := by omega
  have h₄ : a.im * a.im = 0 := by omega
  ext
  · exact (Int.mul_eq_zero.1 h₃).elim id id
  · exact (Int.mul_eq_zero.1 h₄).elim id id

theorem GInt.mul_eq_zero {a b : GInt} (h : a * b = 0) : a = 0 ∨ b = 0 := by
  have : a.normSq * b.normSq = 0 := by rw [← GInt.normSq_mul, h]; rfl
  exact (Int.mul_eq_zero.1 this).imp GInt.eq_zero GInt.eq_zero

theorem norm_zero (n : Nat) : norm n (fun _ => 0) = 0 := by
  have : (fun _ : Nat → Bool => (0 : GInt).normSq) = fun _ => 0 * 0 := by funext s; rfl
  simp only [norm]; rw [this, sumStates_mul, Int.zero_mul]

/-- If the state is an eigenvector of `P`, then only one result of a measurement of `P` is possible. -/
theorem mix_zero {n : Nat} {P : Product} (hd : P.distinct) (hP : ∀ a ∈ P, a.qubit < n) {b : Branch}
    (h : Shifted n (ofProduct P) b b) : ∃ v, norm n (P.mix (sgn v) b.state) = 0 := by
  -- `P ψ = t ψ` for a number `t`
  obtain ⟨t, ht⟩ : ∃ t, P.act b.state = scale t b.state := by
    obtain ⟨u, hu, e₁⟩ := h.state
    obtain ⟨w, hw, e₂⟩ := (shifted_self n b).state.left hP
    refine ⟨w * u.conj, ?_⟩
    rw [e₂, zero_xor]
    conv => rhs; rw [e₁]
    rw [scale_scale]
    congr 1
    have := conj_mul hu
    grind
  have mix (c : GInt) : P.mix c b.state = fun s => b.state s + c * (t * b.state s) := by
    simp only [show P.mix c b.state = fun s => b.state s + c * P.act b.state s from rfl, ht, scale]
  have zero {c : GInt} (h : ∀ s, b.state s + c * (t * b.state s) = 0) : norm n (P.mix c b.state) = 0 := by
    rw [mix, funext h, norm_zero]
  by_cases hψ : ∃ s, b.state s ≠ 0
  · obtain ⟨s, hs⟩ := hψ
    -- `t² = 1`, because `P² = 1`
    have sq : (t + -1) * (t + 1) * b.state s = 0 := by
      have := congrFun (Product.act_act hd b.state) s
      rw [ht, P.act_scale, ht] at this
      simp only [scale] at this
      grind
    rcases GInt.mul_eq_zero ((GInt.mul_eq_zero sq).resolve_right hs) with h | h
    · exact ⟨true, zero fun s => by rw [sgn_true, show t = 1 by grind]; grind⟩
    · exact ⟨false, zero fun s => by rw [sgn_false, show t = -1 by grind]; grind⟩
  · have : ∀ s, b.state s = 0 := fun s => Classical.byContradiction fun h => hψ ⟨s, h⟩
    exact ⟨false, zero fun s => by rw [this]; grind⟩

/-! ### The stabilizers of a branch, and the errors that take one branch to another -/

/-- `S` is a group of Pauli operators on the first `n` qubits that change the branch `b` at most by a sign, and it is
maximal: every Pauli operator that commutes with all of `S` is in `S`. -/
structure Stabilizer (n : Nat) (S : Frame → Prop) (b : Branch) : Prop where
  xor : ∀ {f g}, S f → S g → S (f ^^^ g)
  below : ∀ {f}, S f → f.Below n
  fix : ∀ {f}, S f → Shifted n f b b
  max : ∀ {f : Frame}, f.Below n → (∀ g, S g → f.anti n g = false) → ∃ g, S g ∧ Agree g f

/-- `T` is a group of frames on the first `n` qubits. -/
structure FrameGroup (n : Nat) (T : Frame → Prop) : Prop where
  xor : ∀ {f g}, T f → T g → T (f ^^^ g)
  below : ∀ {f}, T f → f.Below n

/-- What becomes of a group of frames in an operation. The operator that it measures or prepares is a new stabilizer. -/
def nextGroup (D : Nat) (op : Op) (p : Pos) (T : Frame → Prop) : Frame → Prop := fun f =>
  ∃ g, T g ∧ ∃ e, f = step D op p g ^^^ keep e (ofProduct op.gauge)

/-- What we know about two branches `b'` and `b` at the same point of a circuit. -/
structure Known (n : Nat) (S T : Frame → Prop) (b' b : Branch) : Prop where
  stabilizer : Stabilizer n S b
  group : FrameGroup n T
  sub : ∀ {f}, S f → T f
  shift : ∃ f, T f ∧ Shifted n f b' b

theorem Stabilizer.zero {n : Nat} {S : Frame → Prop} {b : Branch} (h : Stabilizer n S b) : S 0 := by
  obtain ⟨g, hg, -⟩ := h.max (f := 0) (fun q _ => by simp) fun g _ => by rw [Frame.anti_comm, Frame.anti_zero]
  simpa using h.xor hg hg

theorem gauge_below {n : Nat} {op : Op} (hop : op.physical n) : ∀ a ∈ op.gauge, a.qubit < n := by
  cases op <;> simp [Op.gauge] <;> first | exact hop.2 | skip

theorem nextGroup_group {n : Nat} (D : Nat) {op : Op} (h₀ : op.isFault = false) (hop : op.physical n) (p : Pos)
    {T : Frame → Prop} (h : FrameGroup n T) : FrameGroup n (nextGroup D op p T) where
  xor := by
    rintro _ _ ⟨f, hf, d, rfl⟩ ⟨g, hg, e, rfl⟩
    refine ⟨f ^^^ g, h.xor hf hg, d ^^ e, ?_⟩
    rw [step_xor D h₀, keep_xor]; ac_rfl
  below := by
    rintro _ ⟨f, hf, e, rfl⟩
    exact (step_below D hop p (h.below hf)).xor (product_below (gauge_below hop) e)

/-! ### Operations that do not split a branch -/

theorem Alike.of_one {n : Nat} {f : Frame} {b₁ b₂ : Branch} (h : Alike n f [b₁] [b₂]) : Shifted n f b₁ b₂ := by
  generalize hl : [b₁] = l₁ at h
  generalize hm : [b₂] = l₂ at h
  cases h with
  | nil => simp at hl
  | @cons c₁ c₂ l l' l'' hs _ =>
    simp only [List.cons.injEq] at hl
    cases l' with
    | nil => simp only [List.nil_append, List.cons.injEq] at hm; rw [hl.1, hm.1]; exact hs
    | cons c l' => simp at hm

/-- The operation measures and resets nothing. -/
def Op.isPlain : Op → Bool
  | .measure .. | .reset _ => false
  | _ => true

theorem act_plain (D : Nat) {op : Op} (h : op.isPlain = true) (p : Pos) : ∃ F : Branch → Branch, ∀ b, op.act D p b = [F b] := by
  cases op <;> first | exact ⟨_, fun _ => rfl⟩ | simp [Op.isPlain] at h

theorem known_plain {n : Nat} (D : Nat) {op : Op} (h : op.isPlain = true) (h₀ : op.isFault = false) (hop : op.physical n)
    (p : Pos) {S T : Frame → Prop} {b' b d' d : Branch} (k : Known n S T b' b) (hd' : d' ∈ op.act D p b')
    (hd : d ∈ op.act D p b) : ∃ S', Known n S' (nextGroup D op p T) d' d := by
  obtain ⟨F, hF⟩ := act_plain D h p
  rw [hF, List.mem_singleton] at hd hd'
  subst hd hd'
  have shift {f : Frame} {b₁ b₂ : Branch} (h : Shifted n f b₁ b₂) : Shifted n (step D op p f) (F b₁) (F b₂) := by
    have := act_shifted D h₀ hop p h
    rw [hF, hF] at this
    exact this.of_one
  have mem {f : Frame} (hf : T f) : nextGroup D op p T (step D op p f) := ⟨f, hf, false, by simp⟩
  obtain ⟨f, hf, hs⟩ := k.shift
  have s := k.stabilizer
  -- the stabilizers move like all other Pauli operators
  refine ⟨fun g => ∃ f, S f ∧ g = step D op p f, ⟨?_, ?_, ?_, ?_⟩, nextGroup_group D h₀ hop p k.group, ?_, _, mem hf, shift hs⟩
  · rintro _ _ ⟨f, hf, rfl⟩ ⟨g, hg, rfl⟩
    exact ⟨_, s.xor hf hg, (step_xor D h₀ p f g).symm⟩
  · rintro _ ⟨f, hf, rfl⟩; exact step_below D hop p (s.below hf)
  · rintro _ ⟨f, hf, rfl⟩; exact shift (s.fix hf)
  · intro f hf ha
    cases hu : op.isUnitary with
    | true =>
      obtain ⟨g, hg, e⟩ := step_onto D hu hop p hf
      obtain ⟨g', hg', e'⟩ := s.max hg fun g' hg' => by
        rw [← step_anti D hu hop p, Frame.anti_comm, Frame.anti_congr n _ e, Frame.anti_comm]
        exact ha _ ⟨g', hg', rfl⟩
      have e'' := step_agree D hu p e'
      exact ⟨_, ⟨g', hg', rfl⟩, e''.1.trans e.1, e''.2.trans e.2⟩
    | false =>
      -- a classical operation does not touch a frame without flips
      have same {g : Frame} (hg : S g) : step D op p g = g := by
        have hr : g.recs = fun _ => false := by
          have := (s.fix hg).recs
          funext m; have := congrFun this m; revert this; cases b.recs m <;> cases g.recs m <;> simp
        have hl (m : Nat) (ks : List Nat) : lookback m ks g.recs = false := by rw [hr]; exact lookback_zero m ks
        cases op with
        | feedback _ P => simp [step, hr]
        | detector ks => simp [step, hl]
        | observable j ks P => simp [step, hl, show P = [] from hop, Product.anti]
        | pad v => rfl
        | _ => simp [Op.isUnitary, Op.isPlain, Op.isFault] at hu h h₀
      obtain ⟨g, hg, e⟩ := s.max hf fun g hg => ha g ⟨g, hg, (same hg).symm⟩
      exact ⟨g, ⟨g, hg, (same hg).symm⟩, e⟩
  · rintro _ ⟨f, hf, rfl⟩; exact mem (k.sub hf)

/-! ### Measurements and resets -/

/-- An operation that measures the Pauli operator `Q = op.gauge`; `F v` makes the branch for the result `v`. The branches
that are possible afterwards still differ by the errors of a group of frames only: if both results are possible, then `Q` is not a
stabilizer, so some stabilizer anticommutes with it, and this one exchanges the two results. -/
theorem known_split {n : Nat} (D : Nat) {op : Op} (h₀ : op.isFault = false) (hop : op.physical n) (p : Pos)
    {F : Bool → Branch → Branch}
    (shift : ∀ {f b₁ b₂}, Shifted n f b₁ b₂ → ∀ v, Shifted n (step D op p f) (F v b₁) (F (v ^^ op.gauge.anti f) b₂))
    (fix : ∀ b v, Shifted n (ofProduct op.gauge) (F v b) (F v b))
    (zero : ∀ {b}, Shifted n (ofProduct op.gauge) b b → ∃ v, norm n (F v b).state = 0)
    (same : ∀ {f}, op.gauge.anti f = false → ∃ e, step D op p f = f ^^^ keep e (ofProduct op.gauge))
    {S T : Frame → Prop} {b' b : Branch} {v' v : Bool} (k : Known n S T b' b) (hv' : norm n (F v' b').state ≠ 0)
    (hv : norm n (F v b).state ≠ 0) : ∃ S', Known n S' (nextGroup D op p T) (F v' b') (F v b) := by
  have s := k.stabilizer
  have hQ := gauge_below hop
  generalize hq : op.gauge = Q at *
  have anti_eq (f : Frame) : Q.anti f = f.anti n (ofProduct Q) := Product.anti_eq hQ f
  have anti_keep (e : Bool) : Q.anti (keep e (ofProduct Q)) = false := by
    rw [anti_eq, Frame.anti_comm, Frame.anti_keep, Frame.anti_self, Bool.and_false]
  have move {g : Frame} (hg : Q.anti g = false) (e : Bool) : ∃ e', g ^^^ keep e (ofProduct Q) = step D op p g ^^^ keep e' (ofProduct Q) := by
    obtain ⟨d, hd⟩ := same hg
    exact ⟨d ^^ e, by rw [hd, xor_assoc, ← keep_xor, ← Bool.xor_assoc, Bool.xor_self, Bool.false_xor]⟩
  have mem {g : Frame} (hg : T g) (e : Bool) : nextGroup D op p T (step D op p g ^^^ keep e (ofProduct Q)) := ⟨g, hg, e, by rw [hq]⟩
  refine ⟨fun h => ∃ g, S g ∧ Q.anti g = false ∧ ∃ e, h = g ^^^ keep e (ofProduct Q), ⟨?_, ?_, ?_, ?_⟩,
    nextGroup_group D h₀ hop p k.group, ?_, ?_⟩
  · rintro _ _ ⟨f, hf, hf', d, rfl⟩ ⟨g, hg, hg', e, rfl⟩
    refine ⟨f ^^^ g, s.xor hf hg, by rw [Product.anti_xor, hf', hg']; rfl, d ^^ e, ?_⟩
    rw [keep_xor]; ac_rfl
  · rintro _ ⟨f, hf, -, e, rfl⟩; exact (s.below hf).xor (product_below hQ e)
  · rintro _ ⟨g, hg, hg', e, rfl⟩
    obtain ⟨e', he⟩ := move hg' e
    have h₁ := shift (s.fix hg) v
    rw [hg', Bool.xor_false] at h₁
    rw [he]
    refine h₁.trans ?_
    cases e'
    · exact shifted_self ..
    · exact fix ..
  · -- the new group is maximal
    intro f hf ha
    have hfQ : f.anti n (ofProduct Q) = false := by
      have := ha _ ⟨0, s.zero, Product.anti_zero Q, true, rfl⟩
      rwa [zero_xor] at this
    have hS {g : Frame} (hg : S g) (hg' : Q.anti g = false) : f.anti n g = false := by
      have := ha _ ⟨g, hg, hg', false, rfl⟩
      rwa [keep_false, xor_zero] at this
    by_cases hex : ∃ g₀, S g₀ ∧ Q.anti g₀ = true
    · obtain ⟨g₀, hg₀, h₁⟩ := hex
      -- correct `f` by `Q` so that it commutes with all of `S`
      let f' := f ^^^ keep (f.anti n g₀) (ofProduct Q)
      obtain ⟨g, hg, e⟩ := s.max (f := f') (hf.xor (product_below hQ _)) fun g hg => by
        rw [Frame.anti_comm, Frame.anti_xor, Frame.anti_keep, Frame.anti_comm n g f, ← anti_eq]
        cases hgQ : Q.anti g with
        | false => rw [hS hg hgQ]; simp
        | true =>
          have := hS (s.xor hg hg₀) (by rw [Product.anti_xor, hgQ, h₁]; rfl)
          rw [Frame.anti_xor] at this
          simpa using this
      have hgQ : Q.anti g = false := by
        rw [anti_eq, Frame.anti_comm, Frame.anti_congr n _ e, Frame.anti_xor, Frame.anti_keep, Frame.anti_self,
          Frame.anti_comm, hfQ, Bool.and_false]; rfl
      refine ⟨g ^^^ keep (f.anti n g₀) (ofProduct Q), ⟨g, hg, hgQ, _, rfl⟩, ?_, ?_⟩ <;> funext q
      · have := congrFun e.1 q
        simp only [f', xor_apply] at this ⊢
        rw [this, Bool.xor_assoc, Bool.xor_self, Bool.xor_false]
      · have := congrFun e.2 q
        simp only [f', xor_apply] at this ⊢
        rw [this, Bool.xor_assoc, Bool.xor_self, Bool.xor_false]
    · obtain ⟨g, hg, e⟩ := s.max hf fun g hg => hS hg (by simpa using fun h => hex ⟨g, hg, h⟩)
      exact ⟨g ^^^ keep false (ofProduct Q), ⟨g, hg, by simpa using fun h => hex ⟨g, hg, h⟩, false, rfl⟩, by simpa using e⟩
  · rintro _ ⟨g, hg, hg', e, rfl⟩
    obtain ⟨e', he⟩ := move hg' e
    rw [he]; exact mem (k.sub hg) e'
  · -- the error that takes one branch to the other
    obtain ⟨f, hf, hs⟩ := k.shift
    have found {f : Frame} (hf : T f) (h : Shifted n (step D op p f) (F v' b') (F v b)) :
        ∃ f, nextGroup D op p T f ∧ Shifted n f (F v' b') (F v b) :=
      ⟨_, mem hf false, by simpa using h⟩
    have h₁ := shift hs v'
    by_cases hv₁ : (v' ^^ Q.anti f) = v
    · rw [hv₁] at h₁; exact found hf h₁
    · by_cases hex : ∃ g, S g ∧ Q.anti g = true
      · obtain ⟨g, hg, hgQ⟩ := hex
        have h₂ := shift (hs.trans (s.fix hg)) v'
        rw [Product.anti_xor, hgQ, show (v' ^^ (Q.anti f ^^ true)) = v by revert hv₁; cases v' <;> cases Q.anti f <;> cases v <;> simp] at h₂
        exact found (k.group.xor hf (k.sub hg)) h₂
      · -- `Q` commutes with all stabilizers, so it is one, and only one result is possible
        obtain ⟨g, hg, e⟩ := s.max (f := ofProduct Q) (product_below hQ true) fun g hg => by
          rw [Frame.anti_comm, ← anti_eq]; simpa using fun h => hex ⟨g, hg, h⟩
        have fixed := s.fix hg
        obtain ⟨w, hw⟩ := zero (b := b) ⟨by simp, by simp, fixed.state.congr (congrFun e.1) (congrFun e.2)⟩
        have h₃ : norm n (F (v' ^^ Q.anti f) b).state ≠ 0 := by
          rwa [← norm_rel (step_below D hop p (k.group.below hf)) h₁.state]
        exfalso
        by_cases hw₁ : w = v
        · exact hv (hw₁ ▸ hw)
        · refine h₃ (?_ : norm n (F (v' ^^ Q.anti f) b).state = 0)
          rw [show (v' ^^ Q.anti f) = w by revert hv₁ hw₁; cases v' <;> cases Q.anti f <;> cases v <;> cases w <;> simp]
          exact hw

theorem known_measure {n : Nat} (D : Nat) {neg : Bool} {P : Product} (hop : (Op.measure neg P).physical n) (p : Pos)
    {S T : Frame → Prop} {b' b : Branch} {v' v : Bool} (k : Known n S T b' b)
    (hv' : norm n (b'.measure p.recs neg P v').state ≠ 0) (hv : norm n (b.measure p.recs neg P v).state ≠ 0) :
    ∃ S', Known n S' (nextGroup D (.measure neg P) p T) (b'.measure p.recs neg P v') (b.measure p.recs neg P v) := by
  refine known_split D rfl hop p (F := fun v b => b.measure p.recs neg P v) (fun h v => h.measure D p neg hop.2 v)
    (fun b v => measure_fixed b p.recs neg hop.1 hop.2 v) (fun h => ?_) (fun h => ⟨false, ?_⟩) k hv' hv
  · obtain ⟨v, hv⟩ := mix_zero hop.1 hop.2 h
    exact ⟨v ^^ neg, by simpa [Branch.measure] using hv⟩
  · simp only [Op.gauge] at h
    simp [step, h]

theorem known_reset {n : Nat} (D : Nat) {a : Factor} (hop : (Op.reset a).physical n) (p : Pos)
    {S T : Frame → Prop} {b' b : Branch} {v' v : Bool} (k : Known n S T b' b)
    (hv' : norm n (b'.reset a v').state ≠ 0) (hv : norm n (b.reset a v).state ≠ 0) :
    ∃ S', Known n S' (nextGroup D (.reset a) p T) (b'.reset a v') (b.reset a v) := by
  have hq : ∀ x z, ∀ a' ∈ [(⟨a.qubit, x, z⟩ : Factor)], a'.qubit < n := fun x z a' h => by
    rw [List.mem_singleton.1 h]; exact hop.2
  refine known_split D rfl hop p (F := fun v b => b.reset a v) (fun h v => h.reset D p hop.1 hop.2 v)
    (fun b v => reset_fixed b hop.1 hop.2 v) (fun {b} h => ?_) (fun {f} h => ?_) k hv' hv
  · obtain ⟨t, ht⟩ := mix_zero (P := [a]) (by simp [Product.distinct]) (hq a.x a.z) h
    refine ⟨t, ?_⟩
    show norm n (act1 (resetMatrix a.x a.z t) a.qubit b.state) = 0
    rw [reset_mix]
    cases t
    · exact ht
    · exact (norm_product (hq a.z !a.z) _).trans ht
  · -- the part of the error on the qubit commutes with the basis, so it is the basis or nothing
    have key : ∀ x z fx fz : Bool, (x || z) = true → ((x && fz ^^ z && fx) ^^ false) = false →
        false = (fx ^^ (fx || fz) && x) ∧ false = (fz ^^ (fx || fz) && z) := by decide
    have := key a.x a.z (f.x a.qubit) (f.z a.qubit) hop.1 h
    refine ⟨f.x a.qubit || f.z a.qubit, ?_⟩
    apply Frame.ext <;> funext r <;> simp [step, put, ofProduct, ofFactor, Op.gauge]
    · by_cases hr : r = a.qubit
      · subst hr; simpa using this.1
      · simp [hr]
    · by_cases hr : r = a.qubit
      · subst hr; simpa using this.2
      · simp [hr]

/-! ### All possible courses of events -/

/-- What becomes of a group of frames in a circuit. -/
def finalGroup (D : Nat) : List Op → Pos → (Frame → Prop) → Frame → Prop
  | [], _, T => T
  | op :: c, p, T => finalGroup D c (op.next p) (nextGroup D op p T)

theorem norm_nonneg (n : Nat) (ψ : State) : 0 ≤ norm n ψ := by
  have sum (F : (Nat → Bool) → Int) (h : ∀ s, 0 ≤ F s) : 0 ≤ sumStates n F := by
    induction n generalizing F with
    | zero => exact h _
    | succ n ih => exact ih _ fun s => Int.add_nonneg (h _) (h _)
  refine sum _ fun s => ?_
  have h (a : Int) : 0 ≤ a * a := by rw [← Int.natAbs_mul_self]; omega
  exact Int.add_nonneg (h _) (h _)

/-- What has become impossible stays impossible. -/
theorem norm_later {n : Nat} (D : Nat) {c : List Op} (hc : ∀ op ∈ c, op.physical n) {p : Pos} {b d : Branch}
    (hd : d ∈ branches D c p b) (h : norm n d.state ≠ 0) : norm n b.state ≠ 0 := by
  intro h₀
  have total := weight_total D hc p b
  rw [h₀, Int.mul_zero] at total
  generalize branches D c p b = l at hd total
  have nonneg (l : List Branch) : 0 ≤ weight n (fun _ _ => 1) l := by
    induction l with
    | nil => simp [weight]
    | cons b l ih => simp only [weight, List.map_cons, List.sum_cons, Int.one_mul] at ih ⊢; have := norm_nonneg n b.state; omega
  induction l with
  | nil => simp at hd
  | cons b' l ih =>
    have h₁ := norm_nonneg n b'.state
    have h₂ := nonneg l
    simp only [weight, List.map_cons, List.sum_cons, Int.one_mul] at total h₂ ih
    rcases List.mem_cons.1 hd with rfl | hd
    · omega
    · exact ih hd (by omega)

/-- Two courses of events that are both possible differ by the errors of a frame in the final group. -/
theorem known_all {n : Nat} (D : Nat) {c : List Op} (hi : IsIdeal c) (hc : ∀ op ∈ c, op.physical n) (p : Pos)
    {S T : Frame → Prop} {b' b d' d : Branch} (k : Known n S T b' b) (hd' : d' ∈ branches D c p b')
    (hd : d ∈ branches D c p b) (h' : norm n d'.state ≠ 0) (h : norm n d.state ≠ 0) :
    ∃ f, finalGroup D c p T f ∧ Shifted n f d' d := by
  induction c generalizing p S T b' b with
  | nil =>
    simp only [branches, List.mem_singleton] at hd hd'
    subst hd hd'
    exact k.shift
  | cons op c ih =>
    simp only [IsIdeal, List.mem_cons, forall_eq_or_imp] at hi hc
    simp only [branches, List.mem_flatMap] at hd hd'
    obtain ⟨a', ha', hd'⟩ := hd'
    obtain ⟨a, ha, hd⟩ := hd
    have n' := norm_later D hc.2 hd' h'
    have n₀ := norm_later D hc.2 hd h
    suffices ∃ S', Known n S' (nextGroup D op p T) a' a by
      obtain ⟨S', k'⟩ := this
      exact ih hi.2 hc.2 _ k' hd' hd
    cases op with
    | measure neg P =>
      have split {b a : Branch} (h : a ∈ Op.act D (.measure neg P) p b) : ∃ v, a = b.measure p.recs neg P v := by
        simp only [Op.act, List.mem_cons, List.not_mem_nil, or_false] at h
        exact h.elim (⟨_, ·⟩) (⟨_, ·⟩)
      obtain ⟨v', rfl⟩ := split ha'
      obtain ⟨v, rfl⟩ := split ha
      exact known_measure D hc.1 p k n' n₀
    | reset q =>
      have split {b a : Branch} (h : a ∈ Op.act D (.reset q) p b) : ∃ v, a = b.reset q v := by
        simp only [Op.act, List.mem_cons, List.not_mem_nil, or_false] at h
        exact h.elim (⟨_, ·⟩) (⟨_, ·⟩)
      obtain ⟨v', rfl⟩ := split ha'
      obtain ⟨v, rfl⟩ := split ha
      exact known_reset D hc.1 p k n' n₀
    | _ => exact known_plain D rfl hi.1 hc.1 p k ha' ha

end ScalerCore.Clifford
