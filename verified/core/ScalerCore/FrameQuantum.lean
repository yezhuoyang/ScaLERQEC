import ScalerCore.FrameGates

/-!
# Frames describe quantum mechanics

The frame simulation of `ScalerCore/Frame.lean` moves bits. Here is the proof that these bits tell how a circuit with
faults differs from the same circuit without them, if both obey quantum mechanics (`ScalerCore/CircuitQuantum.lean`).

The idea is old: a Pauli error can be moved behind the next operation. A gate `U` turns it into `U P U†`. A measurement
of `Q` commutes with it, except that the results 0 and 1 change places if `P` and `Q` anticommute. A reset destroys it.
So the noisy circuit is the ideal circuit followed by one Pauli operator, with some of the results flipped. A final
Pauli operator changes no probability.

Nothing is assumed: the states are vectors, the gates are the matrices of `ScalerCore/Gates.lean`, and the relations
between them and the Pauli matrices are proved (`Product.act_frame`, `Product.act_mul`, `table_moves₁`, `table_moves₂`).
The main theorems are `branches_shifted`, for every single course of events, and `mean_faults`, for probabilities.
-/

namespace ScalerCore.Clifford

/-! ### The Pauli operator of a frame -/

/-- The parity of the qubits below `n` that are in both sets. -/
def dot : Nat → (Nat → Bool) → (Nat → Bool) → Bool
  | 0, _, _ => false
  | n + 1, z, s => dot n z s ^^ (z n && s n)

/-- The Pauli operator of a frame on `n` qubits: Z on the qubits in `f.z`, then X on those in `f.x`. -/
def Frame.act (n : Nat) (f : Frame) (ψ : State) : State := fun s =>
  let s' := fun q => s q ^^ f.x q
  sgn (dot n f.z s') * ψ s'

/-- The Pauli error of the frame is on the first `n` qubits. -/
def Frame.Below (n : Nat) (f : Frame) : Prop := ∀ q, n ≤ q → f.x q = false ∧ f.z q = false

/-- Multiply a state by a number. -/
def scale (u : GInt) (ψ : State) : State := fun s => u * ψ s

@[simp] theorem sgn_true : sgn true = -1 := rfl
@[simp] theorem sgn_false : sgn false = 1 := rfl
theorem sgn_xor (a b : Bool) : sgn (a ^^ b) = sgn a * sgn b := by cases a <;> cases b <;> decide

theorem put_put (s : Nat → α) (i : Nat) (v w : α) : put (put s i v) i w = put s i w := by
  funext j; simp only [put]; split <;> rfl

theorem put_comm (s : Nat → α) {i j : Nat} (h : i ≠ j) (v w : α) : put (put s i v) j w = put (put s j w) i v := by
  funext k; simp only [put]; grind

@[simp] theorem put_same (s : Nat → α) (i : Nat) (v : α) : put s i v i = v := by simp [put]
theorem put_other (s : Nat → α) {i j : Nat} (h : j ≠ i) (v : α) : put s i v j = s j := by simp [put, h]
@[simp] theorem put_self (s : Nat → α) (i : Nat) : put s i (s i) = s := by
  funext j; simp only [put]; grind

/-- Only the bits below `n` count. -/
theorem dot_congr {n : Nat} {z z' s s' : Nat → Bool} (h : ∀ q < n, (z q && s q) = (z' q && s' q)) :
    dot n z s = dot n z' s' := by
  induction n with
  | zero => rfl
  | succ n ih => simp only [dot, ih fun q hq => h q (by omega), h n (by omega)]

theorem dot_put {n q : Nat} (hq : q < n) (z s : Nat → Bool) (b c : Bool) :
    dot n (put z q b) (put s q c) = (dot n (put z q false) s ^^ (b && c)) := by
  induction n with
  | zero => omega
  | succ n ih =>
    simp only [dot]
    by_cases h : q = n
    · subst h
      rw [dot_congr (n := q) (z' := put z q false) (s' := s) fun r hr => by simp [put, Nat.ne_of_lt hr]]
      simp
    · rw [ih (by omega), put_other _ (Ne.symm h), put_other _ (Ne.symm h), put_other _ (Ne.symm h)]
      ac_rfl

theorem dot_put₂ {n a b : Nat} (ha : a < n) (hb : b < n) (hab : a ≠ b) (z s : Nat → Bool) (v w c d : Bool) :
    dot n (put (put z a v) b w) (put (put s a c) b d) =
      (dot n (put (put z a false) b false) s ^^ ((v && c) ^^ (w && d))) := by
  rw [dot_put hb, put_comm z hab, dot_put ha, put_comm _ hab.symm, Bool.xor_assoc]

/-- Reorder a sum over a bit. -/
theorem sum2_xor (F : Bool → GInt) (x : Bool) : sum2 F = sum2 fun c => F (c ^^ x) := by
  cases x <;> simp [sum2] <;> grind

/-- A matrix on one qubit takes the Pauli operator of a frame to another one, if the 2 × 2 matrices say so. -/
theorem act1_frame {n q : Nat} (hq : q < n) {M M' : Matrix} {f : Frame} {u : GInt} {x' z' : Bool}
    (h : ∀ r c : Bool, M.entry r.toNat (c ^^ f.x q).toNat * sgn (f.z q && c) =
      u * (sgn (z' && (r ^^ x')) * M'.entry (r ^^ x').toNat c.toNat)) (ψ : State) :
    act1 M q (f.act n ψ) =
      scale u (({ f with x := put f.x q x', z := put f.z q z' } : Frame).act n (act1 M' q ψ)) := by
  funext s
  simp only [act1, Frame.act, scale]
  rw [sum2_xor _ (f.x q)]
  have e₁ (c : Bool) : (fun r => put s q (c ^^ f.x q) r ^^ f.x r) = put (fun r => s r ^^ f.x r) q c := by
    funext r; simp only [put]; split <;> simp_all
  have e₂ : (fun r => s r ^^ put f.x q x' r) = put (fun r => s r ^^ f.x r) q (s q ^^ x') := by
    funext r; simp only [put]; split <;> simp_all
  have e₃ (c : Bool) : dot n f.z (put (fun r => s r ^^ f.x r) q c) =
      (dot n (put f.z q false) (fun r => s r ^^ f.x r) ^^ (f.z q && c)) := by
    rw [← dot_put hq, put_self]
  simp only [e₁, e₂, e₃, dot_put hq, sgn_xor, put_same, put_put, sum2]
  have h₀ := h (s q) false
  have h₁ := h (s q) true
  grind

theorem act2_frame {n a b : Nat} (ha : a < n) (hb : b < n) (hab : a ≠ b) {M M' : Matrix} {f : Frame} {u : GInt}
    {x₁ z₁ x₂ z₂ : Bool}
    (h : ∀ r₁ r₂ c₁ c₂ : Bool,
      M.entry (r₁.toNat + 2 * r₂.toNat) ((c₁ ^^ f.x a).toNat + 2 * (c₂ ^^ f.x b).toNat) *
        sgn ((f.z a && c₁) ^^ (f.z b && c₂)) =
      u * (sgn ((z₁ && (r₁ ^^ x₁)) ^^ (z₂ && (r₂ ^^ x₂))) *
        M'.entry ((r₁ ^^ x₁).toNat + 2 * (r₂ ^^ x₂).toNat) (c₁.toNat + 2 * c₂.toNat))) (ψ : State) :
    act2 M a b (f.act n ψ) =
      scale u (({ f with x := put (put f.x a x₁) b x₂, z := put (put f.z a z₁) b z₂ } : Frame).act n (act2 M' a b ψ)) := by
  funext s
  simp only [act2, Frame.act, scale]
  rw [sum2_xor _ (f.x a)]
  simp only [sum2_xor (fun d => M.entry _ (_ + 2 * d.toNat) * _) (f.x b)]
  have e₁ (c d : Bool) : (fun r => put (put s a (c ^^ f.x a)) b (d ^^ f.x b) r ^^ f.x r) =
      put (put (fun r => s r ^^ f.x r) a c) b d := by
    funext r; simp only [put]; split <;> (try split) <;> simp_all
  have e₂ : (fun r => s r ^^ put (put f.x a x₁) b x₂ r) =
      put (put (fun r => s r ^^ f.x r) a (s a ^^ x₁)) b (s b ^^ x₂) := by
    funext r; simp only [put]; split <;> (try split) <;> simp_all
  have e₃ (c d : Bool) (t : Nat → Bool) : dot n f.z (put (put t a c) b d) =
      (dot n (put (put f.z a false) b false) t ^^ ((f.z a && c) ^^ (f.z b && d))) := by
    rw [← dot_put₂ ha hb hab, put_self, put_self]
  have e₄ (t : Nat → Bool) (v w c d : Bool) : put (put (put (put t a v) b w) a c) b d = put (put t a c) b d := by
    rw [put_comm _ hab.symm, put_put, put_put]
  simp only [e₁, e₂, e₃, e₄, dot_put₂ ha hb hab, sgn_xor (dot _ _ _), put_same, put_other _ hab, sum2]
  have h₀ := h (s a) (s b) false false
  have h₁ := h (s a) (s b) true false
  have h₂ := h (s a) (s b) false true
  have h₃ := h (s a) (s b) true true
  generalize sgn (dot n (put (put f.z a false) b false) fun r => s r ^^ f.x r) = R
  grind

/-! ### Linear operators and phases -/

theorem scale_scale (u v : GInt) (ψ : State) : scale u (scale v ψ) = scale (u * v) ψ := by
  funext s; simp only [scale]; grind

theorem scale_one (ψ : State) : scale 1 ψ = ψ := by funext s; simp only [scale]; grind

theorem act1_scale (M : Matrix) (q : Nat) (u : GInt) (ψ : State) : act1 M q (scale u ψ) = scale u (act1 M q ψ) := by
  funext s; simp only [act1, sum2, scale]; grind

theorem act2_scale (M : Matrix) (a b : Nat) (u : GInt) (ψ : State) : act2 M a b (scale u ψ) = scale u (act2 M a b ψ) := by
  funext s; simp only [act2, sum2, scale]; grind

theorem Frame.act_scale (n : Nat) (f : Frame) (u : GInt) (ψ : State) : f.act n (scale u ψ) = scale u (f.act n ψ) := by
  funext s; simp only [Frame.act, scale]; grind

theorem Product.act_scale (P : Product) (u : GInt) (ψ : State) : P.act (scale u ψ) = scale u (P.act ψ) := by
  induction P with
  | nil => rfl
  | cons a P ih => simp only [Product.act, List.foldr_cons] at ih ⊢; rw [ih, act1_scale]

theorem Product.act_add (P : Product) (c : GInt) (ψ φ : State) :
    P.act (fun s => ψ s + c * φ s) = fun s => P.act ψ s + c * P.act φ s := by
  induction P with
  | nil => rfl
  | cons a P ih =>
    simp only [Product.act, List.foldr_cons] at ih ⊢
    rw [ih]
    funext s; simp only [act1, sum2]; grind

theorem normSq_sgn (b : Bool) : (sgn b).normSq = 1 := by cases b <;> decide

theorem conj_mul {u : GInt} (h : u.normSq = 1) : u.conj * u = 1 := by
  ext <;> simp [GInt.conj, GInt.normSq] at h ⊢ <;> grind

theorem normSq_conj (u : GInt) : u.conj.normSq = u.normSq := by simp [GInt.conj, GInt.normSq]; grind

/-! ### Products of Pauli matrices -/

open Frame

/-- Pauli matrices commute with the Pauli operator of a frame up to the sign that `Product.anti` computes. -/
theorem factor_frame {n q : Nat} (hq : q < n) (x z : Bool) (f : Frame) (ψ : State) :
    act1 (pauli1 x z) q (f.act n ψ) =
      scale (sgn ((x && f.z q) ^^ (z && f.x q))) (f.act n (act1 (pauli1 x z) q ψ)) := by
  rw [act1_frame hq (M' := pauli1 x z) (u := sgn ((x && f.z q) ^^ (z && f.x q))) (x' := f.x q) (z' := f.z q) ?_, put_self, put_self]
  generalize f.x q = a
  generalize f.z q = b
  revert x z a b
  decide

theorem Product.act_frame {n : Nat} {P : Product} (h : ∀ a ∈ P, a.qubit < n) (f : Frame) (ψ : State) :
    P.act (f.act n ψ) = scale (sgn (P.anti f)) (f.act n (P.act ψ)) := by
  induction P with
  | nil => simp [Product.act, Product.anti, scale_one]
  | cons a P ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    have ih := ih h.2
    simp only [Product.act, Product.anti, List.foldr_cons] at ih ⊢
    rw [ih, act1_scale, factor_frame h.1, scale_scale, ← sgn_xor, Bool.xor_comm]

theorem act1_one (q : Nat) (ψ : State) : act1 (pauli1 false false) q ψ = ψ := by
  funext s
  simp only [act1, sum2]
  cases h : s q <;> simp [pauli1, Matrix.entry, ← h] <;> grind

/-- The product of a Pauli matrix and the Pauli operator of a frame. -/
theorem factor_mul {n : Nat} {a : Factor} (hq : a.qubit < n) (f : Frame) : ∃ u : GInt, u.normSq = 1 ∧
    ∀ ψ, act1 (pauli1 a.x a.z) a.qubit (f.act n ψ) = scale u ((f ^^^ ofFactor a).act n ψ) := by
  obtain ⟨q, x, z⟩ := a
  refine ⟨(if x && z then I else 1) * sgn (z && f.x q), ?_, fun ψ => ?_⟩
  · rw [GInt.normSq_mul, normSq_sgn]; split <;> decide
  · rw [act1_frame hq (M' := pauli1 false false) (u := (if x && z then I else 1) * sgn (z && f.x q)) (x' := f.x q ^^ x)
      (z' := f.z q ^^ z) ?_, act1_one]
    · congr 2
      apply Frame.ext <;> funext r <;> simp [put, ofFactor] <;> grind
    · clear hq
      simp only
      generalize f.x q = a
      generalize f.z q = b
      revert x z a b
      decide

theorem Product.act_mul {n : Nat} {P : Product} (h : ∀ a ∈ P, a.qubit < n) (f : Frame) : ∃ u : GInt, u.normSq = 1 ∧
    ∀ ψ, P.act (f.act n ψ) = scale u ((f ^^^ ofProduct P).act n ψ) := by
  induction P with
  | nil => exact ⟨1, by decide, fun ψ => by simp [Product.act, ofProduct, scale_one]⟩
  | cons a P ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    obtain ⟨u, hu, ih⟩ := ih h.2
    obtain ⟨v, hv, ha⟩ := factor_mul h.1 (f ^^^ ofProduct P)
    refine ⟨u * v, by rw [GInt.normSq_mul, hu, hv]; rfl, fun ψ => ?_⟩
    have := ih ψ
    simp only [Product.act, List.foldr_cons] at this ⊢
    rw [this, act1_scale, ha, scale_scale, xor_assoc, xor_comm (ofProduct P)]
    rfl

theorem act1_comm {q r : Nat} (h : q ≠ r) (M N : Matrix) (ψ : State) :
    act1 M q (act1 N r ψ) = act1 N r (act1 M q ψ) := by
  funext s
  simp only [act1, sum2, put_other _ h, put_other _ h.symm, put_comm _ h]
  grind

theorem factor_factor (q : Nat) (x z : Bool) (ψ : State) : act1 (pauli1 x z) q (act1 (pauli1 x z) q ψ) = ψ := by
  funext s
  simp only [act1, sum2, put_same, put_put]
  cases h : s q <;> cases x <;> cases z <;> simp [pauli1, Matrix.entry, ← h] <;> grind [show I * I = -1 from rfl]

/-- The square of a product of Pauli matrices on different qubits is 1. -/
theorem Product.act_act {P : Product} (h : P.distinct) (ψ : State) : P.act (P.act ψ) = ψ := by
  have comm {a : Factor} {P : Product} (h : ∀ b ∈ P, a.qubit ≠ b.qubit) (M : Matrix) (ψ : State) :
      P.act (act1 M a.qubit ψ) = act1 M a.qubit (P.act ψ) := by
    induction P with
    | nil => rfl
    | cons b P ih =>
      simp only [List.mem_cons, forall_eq_or_imp] at h
      have ih := ih h.2
      simp only [Product.act, List.foldr_cons] at ih ⊢
      rw [ih, act1_comm h.1]
  induction P with
  | nil => rfl
  | cons a P ih =>
    simp only [Product.distinct, List.map_cons, List.nodup_cons, List.mem_map, not_exists, not_and, decide_eq_true_eq] at h ih
    have e (φ : State) : Product.act (a :: P) φ = act1 (pauli1 a.x a.z) a.qubit (Product.act P φ) := rfl
    rw [e, e, comm (fun b hb hq => h.1 b hb hq.symm), factor_factor, ih h.2]

/-! ### One operation, on two states that differ by the Pauli error of a frame -/

/-- The states differ by the Pauli error of the frame `f`, up to a global phase. -/
def Rel (n : Nat) (f : Frame) (ψ₁ ψ₂ : State) : Prop := ∃ u : GInt, u.normSq = 1 ∧ ψ₁ = scale u (f.act n ψ₂)

section
variable {n : Nat} {f : Frame} {ψ₁ ψ₂ : State} (r : Rel n f ψ₁ ψ₂) {P : Product} (hP : ∀ a ∈ P, a.qubit < n)
include r

theorem Rel.gate1 {g : Gate} (hg : g ∈ table) (h₁ : g.qubits = 1) {q : Nat} (hq : q < n) (D : Nat) (p : Pos) :
    Rel n (step D (.gate1 g q) p f) (act1 g.matrix q ψ₁) (act1 g.matrix q ψ₂) := by
  obtain ⟨v, hv, rfl⟩ := r
  obtain ⟨u, hu, h⟩ := table_moves₁ g hg h₁ (f.x q) (f.z q)
  exact ⟨v * u, by rw [GInt.normSq_mul, hv, normSq_phase u hu]; rfl, by rw [act1_scale, act1_frame hq h, scale_scale]; rfl⟩

theorem Rel.gate2 {g : Gate} (hg : g ∈ table) (h₂ : g.qubits = 2) {a b : Nat} (hab : a ≠ b) (ha : a < n) (hb : b < n)
    (D : Nat) (p : Pos) : Rel n (step D (.gate2 g a b) p f) (act2 g.matrix a b ψ₁) (act2 g.matrix a b ψ₂) := by
  obtain ⟨v, hv, rfl⟩ := r
  obtain ⟨u, hu, h⟩ := table_moves₂ g hg h₂ (f.x a) (f.z a) (f.x b) (f.z b)
  exact ⟨v * u, by rw [GInt.normSq_mul, hv, normSq_phase u hu]; rfl,
    by rw [act2_scale, act2_frame ha hb hab h, scale_scale]; rfl⟩

/-- A reset forgets the error on its qubit; but if the error anticommutes with the basis of the reset, then the
result that happens in one state corresponds to the opposite result in the other one. -/
theorem Rel.reset {a : Factor} (h₀ : (a.x || a.z) = true) (hq : a.qubit < n) (D : Nat) (p : Pos) (t : Bool) :
    Rel n (step D (.reset a) p f) (act1 (resetMatrix a.x a.z t) a.qubit ψ₁)
      (act1 (resetMatrix a.x a.z (t ^^ Product.anti [a] f)) a.qubit ψ₂) := by
  obtain ⟨v, hv, rfl⟩ := r
  have key : ∀ x z t fx fz : Bool, (x || z) = true → ∃ u ∈ phases, ∀ r c : Bool,
      (resetMatrix x z t).entry r.toNat (c ^^ fx).toNat * sgn (fz && c) =
        u * (sgn (false && (r ^^ false)) * (resetMatrix x z (t ^^ ((x && fz ^^ z && fx) ^^ false))).entry (r ^^ false).toNat c.toNat) := by
    decide
  obtain ⟨u, hu, h⟩ := key a.x a.z t (f.x a.qubit) (f.z a.qubit) h₀
  exact ⟨v * u, by rw [GInt.normSq_mul, hv, normSq_phase u hu]; rfl, by rw [act1_scale, act1_frame hq h, scale_scale]; rfl⟩

include hP

/-- Apply `P` to the first state only. -/
theorem Rel.left : Rel n (f ^^^ ofProduct P) (P.act ψ₁) ψ₂ := by
  obtain ⟨v, hv, rfl⟩ := r
  obtain ⟨u, hu, h⟩ := Product.act_mul hP f
  exact ⟨v * u, by rw [GInt.normSq_mul, hu, hv]; rfl, by rw [P.act_scale, h, scale_scale]⟩

/-- Apply `ψ ↦ ψ + c Pψ` to the first state. -/
theorem Rel.mix (c : GInt) : Rel n f (P.mix c ψ₁) (P.mix (c * sgn (P.anti f)) ψ₂) := by
  obtain ⟨v, hv, rfl⟩ := r
  refine ⟨v, hv, ?_⟩
  funext s
  simp only [Product.mix, P.act_scale, Product.act_frame hP, scale, Frame.act]
  grind

/-- Apply `P` to the second state only. -/
theorem Rel.right : Rel n (f ^^^ ofProduct P) ψ₁ (P.act ψ₂) := by
  obtain ⟨v, hv, rfl⟩ := r
  obtain ⟨u, hu, h⟩ := Product.act_mul hP (f ^^^ ofProduct P)
  have e := Product.act_frame hP (f ^^^ ofProduct P) ψ₂
  rw [h, xor_assoc, xor_self, xor_zero] at e
  refine ⟨v * u.conj * sgn (P.anti (f ^^^ ofProduct P)), ?_, ?_⟩
  · rw [GInt.normSq_mul, GInt.normSq_mul, hv, normSq_conj, hu, normSq_sgn]; rfl
  · have := congrArg (scale (v * u.conj)) e
    rwa [scale_scale, scale_scale, show v * u.conj * u = v by have := conj_mul hu; grind] at this

/-- Apply `P` to both states. -/
theorem Rel.both : Rel n f (P.act ψ₁) (P.act ψ₂) := by
  have := (r.left hP).right hP
  rwa [xor_assoc, xor_self, xor_zero] at this

omit r hP in
theorem Product.mix_neg (hd : P.distinct) {c : GInt} (hc : c * c = -1) (ψ : State) :
    P.mix (-c) ψ = P.act (scale (-c) (P.mix c ψ)) := by
  have mix (c : GInt) (φ : State) : P.mix c φ = fun s => φ s + c * P.act φ s := rfl
  rw [mix, mix, P.act_scale, P.act_add, Product.act_act hd]
  funext s; simp only [scale]; grind

/-- `exp(∓iπ/4 P)`: an error that anticommutes with `P` gets a factor `P`. -/
theorem Rel.spp (hd : P.distinct) {c : GInt} (hc : c * c = -1) (hc' : (-c).normSq = 1) :
    Rel n (f ^^^ keep (P.anti f) (ofProduct P)) (P.mix c ψ₁) (P.mix c ψ₂) := by
  have h := r.mix hP c
  cases ha : P.anti f with
  | false => simpa [ha, show c * 1 = c by grind] using h
  | true =>
    rw [ha, sgn_true, show c * -1 = -c by grind, Product.mix_neg hd hc] at h
    obtain ⟨v, hv, h⟩ := h.right hP
    rw [Product.act_act hd, act_scale, scale_scale] at h
    exact ⟨_, by rw [GInt.normSq_mul, hv, hc']; rfl, h⟩

end

/-! ### All branches -/

/-- The branch `b₁` is the branch `b₂` with the differences that the frame `f` describes. -/
structure Shifted (n : Nat) (f : Frame) (b₁ b₂ : Branch) : Prop where
  recs : b₁.recs = fun m => b₂.recs m ^^ f.recs m
  out : b₁.out = fun i => b₂.out i ^^ f.out i
  state : Rel n f b₁.state b₂.state

/-- `l₁` consists of the branches in `l₂` with the differences that the frame `f` describes, perhaps in another order. -/
inductive Alike (n : Nat) (f : Frame) : List Branch → List Branch → Prop
  | nil : Alike n f [] []
  | cons {b₁ b₂ l₁ l l'} : Shifted n f b₁ b₂ → Alike n f l₁ (l ++ l') → Alike n f (b₁ :: l₁) (l ++ b₂ :: l')

theorem Alike.one {n f b₁ b₂} (h : Shifted n f b₁ b₂) : Alike n f [b₁] [b₂] := .cons (l := []) h .nil

theorem Alike.two {n f} {F₁ F₂ : Bool → Branch} (a : Bool) (h : ∀ v, Shifted n f (F₁ v) (F₂ (v ^^ a))) :
    Alike n f [F₁ false, F₁ true] [F₂ false, F₂ true] := by
  cases a
  · exact .cons (l := []) (h false) (.one (h true))
  · exact .cons (l := [F₂ false]) (h false) (.one (h true))

theorem toggle_xor (s t : Nat → Bool) (i : Nat) (a b : Bool) :
    toggle (fun m => s m ^^ t m) i (a ^^ b) = fun m => toggle s i a m ^^ (t m ^^ only i b m) := by
  funext m; simp only [toggle, only, Bool.and_xor_distrib_left]; ac_rfl

@[simp] theorem ofProduct_out (P : Product) (i : Nat) : (ofProduct P).recs i = false ∧ (ofProduct P).out i = false := by
  induction P with
  | nil => simp [ofProduct]
  | cons a P ih => rw [show ofProduct (a :: P) = ofFactor a ^^^ ofProduct P from rfl]; simp [ih, ofFactor]

/-- Only the Pauli error in a frame acts on the state. -/
theorem Rel.congr {n : Nat} {f g : Frame} {ψ₁ ψ₂ : State} (r : Rel n f ψ₁ ψ₂) (hx : ∀ q, f.x q = g.x q)
    (hz : ∀ q, f.z q = g.z q) : Rel n g ψ₁ ψ₂ := by
  obtain ⟨u, hu, r⟩ := r
  refine ⟨u, hu, r.trans ?_⟩
  funext s
  simp only [Frame.act, scale, hx, show f.z = g.z from funext hz]

/-- The result `v` in one branch corresponds to the result `v` or, if the error anticommutes with the measured operator,
to the opposite result in the other. -/
theorem Shifted.measure {n : Nat} (D : Nat) {f : Frame} {b₁ b₂ : Branch} (h : Shifted n f b₁ b₂) (p : Pos) (neg : Bool)
    {P : Product} (hP : ∀ a ∈ P, a.qubit < n) (v : Bool) :
    Shifted n (step D (.measure neg P) p f) (b₁.measure p.recs neg P v) (b₂.measure p.recs neg P (v ^^ P.anti f)) := by
  refine ⟨?_, by simp [step, Branch.measure, h.out], ?_⟩
  · have := toggle_xor b₂.recs f.recs p.recs (v ^^ P.anti f) (P.anti f)
    rw [Bool.xor_assoc, Bool.xor_self, Bool.xor_false] at this
    simp only [Branch.measure, h.recs, this, step]
    funext m; simp [only, Bool.and_comm]
  · have := h.state.mix hP (sgn (v ^^ neg))
    rw [← sgn_xor, Bool.xor_right_comm] at this
    exact this.congr (by simp [step]) (by simp [step])

theorem Shifted.reset {n : Nat} (D : Nat) {f : Frame} {b₁ b₂ : Branch} (h : Shifted n f b₁ b₂) (p : Pos) {a : Factor}
    (h₀ : (a.x || a.z) = true) (hq : a.qubit < n) (t : Bool) :
    Shifted n (step D (.reset a) p f) (b₁.reset a t) (b₂.reset a (t ^^ Product.anti [a] f)) :=
  ⟨h.recs, h.out, h.state.reset h₀ hq D p t⟩

/-- One operation without faults, on two branches with the differences of the frame `f`. -/
theorem act_shifted {n : Nat} (D : Nat) {op : Op} (h₀ : op.isFault = false) (hop : op.physical n) (p : Pos) {f : Frame}
    {b₁ b₂ : Branch} (h : Shifted n f b₁ b₂) : Alike n (step D op p f) (op.act D p b₁) (op.act D p b₂) := by
  have ⟨hr, ho, hs⟩ := h
  obtain ⟨r₁, o₁, ψ₁⟩ := b₁
  obtain ⟨r₂, o₂, ψ₂⟩ := b₂
  simp only at hr ho hs
  subst hr ho
  cases op with
  | gate1 g q => exact .one ⟨rfl, rfl, hs.gate1 hop.1 hop.2.1 hop.2.2 D p⟩
  | gate2 g a b => exact .one ⟨rfl, rfl, hs.gate2 hop.1 hop.2.1 hop.2.2.1 hop.2.2.2.1 hop.2.2.2.2 D p⟩
  | spp dag P =>
    refine .one ⟨by simp [step], by simp [step], ?_⟩
    refine hs.spp hop.2 hop.1 ?_ ?_ <;> cases dag <;> decide
  | measure neg P => exact .two (P.anti f) (h.measure D p neg hop.2)
  | reset a => exact .two (Product.anti [a] f) (h.reset D p hop.1 hop.2)
  | pad v =>
    refine .one ⟨?_, rfl, hs⟩
    have := toggle_xor r₂ f.recs p.recs v false
    simpa [only, step] using this
  | feedback k P =>
    refine .one ⟨by simp [step], by simp [step], ?_⟩
    simp only [step]
    cases r₂ (p.recs - k) <;> cases f.recs (p.recs - k) <;> simp
    · exact hs
    · exact hs.left hop.2
    · exact hs.both hop.2
    · exact hs.right hop.2
  | detector ks =>
    refine .one ⟨by simp [step], ?_, hs.congr (by simp [step]) (by simp [step])⟩
    simp only [lookback_xor, toggle_xor, step]
    funext i; simp [only, Bool.and_comm]
  | observable j ks P =>
    obtain rfl : P = [] := hop
    refine .one ⟨by simp [step], ?_, hs.congr (by simp [step]) (by simp [step])⟩
    simp only [lookback_xor, toggle_xor, step]
    funext i; simp [only, Bool.and_comm, Product.anti]
  | error P => simp [Op.isFault] at h₀
  | flip => simp [Op.isFault] at h₀

/-- A fault in the first branch only. -/
theorem fault_shifted {n : Nat} (D : Nat) {op : Op} (h₀ : op.isFault = true) (hop : op.physical n) (p : Pos) {f : Frame}
    {b₁ b₂ : Branch} (h : Shifted n f b₁ b₂) : ∃ b, op.act D p b₁ = [b] ∧ Shifted n (step D op p f) b b₂ := by
  obtain ⟨hr, ho, hs⟩ := h
  cases op with
  | error P => exact ⟨_, rfl, by simp [step, hr], by simp [step, ho], hs.left hop.2⟩
  | flip =>
    refine ⟨_, rfl, ?_, by simp [step, ho], hs.congr (by simp [step]) (by simp [step])⟩
    funext m; simp [step, hr, toggle, only]
  | _ => simp [Op.isFault] at h₀

theorem Alike.insert {n : Nat} {f : Frame} {l₁ l₂ m k k' : List Branch} (h₁ : Alike n f l₁ m) (h₂ : Alike n f l₂ (k ++ k')) :
    Alike n f (l₁ ++ l₂) (k ++ (m ++ k')) := by
  induction h₁ with
  | nil => exact h₂
  | @cons b₁ b₂ l₁ l l' h _ ih =>
    have := Alike.cons (l := k ++ l) (l' := l' ++ k') h (by simpa using ih)
    simpa using this

theorem Alike.flatMap {n : Nat} {f g : Frame} {l₁ l₂ : List Branch} {F₁ F₂ : Branch → List Branch} (h : Alike n f l₁ l₂)
    (hF : ∀ b₁ b₂, Shifted n f b₁ b₂ → Alike n g (F₁ b₁) (F₂ b₂)) : Alike n g (l₁.flatMap F₁) (l₂.flatMap F₂) := by
  induction h with
  | nil => exact .nil
  | cons hb _ ih =>
    simp only [List.flatMap_append, List.flatMap_cons] at ih ⊢
    exact (hF _ _ hb).insert ih

/-- **Frames describe quantum mechanics.** Compare a circuit with faults with the same circuit without them. Every course
of events in the first corresponds to exactly one course of events in the second: the frame at the end tells which results
and outputs differ, and by which Pauli operator the two states differ (up to a global phase).

This holds for every initial state. Let the qubits be maximally entangled with others that the circuit does not touch; then
the state of a branch is the Kraus operator of this course of events, written as a vector. So the Kraus operator of the noisy
circuit for the results `r` is, up to a phase, the Pauli operator of the final frame times the Kraus operator of the
ideal circuit for the results `r ⊕ flips`. -/
theorem branches_shifted {n : Nat} (D : Nat) {c : List Op} (hc : ∀ op ∈ c, op.physical n) (p : Pos) {f : Frame}
    {b₁ b₂ : Branch} (h : Shifted n f b₁ b₂) :
    Alike n (run D c p f) (branches D c p b₁) (branches D (ideal c) p b₂) := by
  induction c generalizing p f b₁ b₂ with
  | nil => exact .one h
  | cons op c ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at hc
    cases h₀ : op.isFault with
    | false =>
      simp only [ideal, List.filter_cons, h₀, Bool.not_false, if_true, branches]
      exact (act_shifted D h₀ hc.1 p h).flatMap fun _ _ h => ih hc.2 _ h
    | true =>
      obtain ⟨b, hb, h⟩ := fault_shifted D h₀ hc.1 p h
      simp only [ideal, List.filter_cons, h₀, Bool.not_true, Bool.false_eq_true, if_false, branches, hb, List.flatMap_cons,
        List.flatMap_nil, List.append_nil, next_fault h₀, run]
      exact ih hc.2 p h

/-! ### Probabilities -/

/-- A sum over all basis states does not notice that some bits are inverted. -/
theorem sumStates_xor {n : Nat} {x : Nat → Bool} (hx : ∀ q, n ≤ q → x q = false) (F : (Nat → Bool) → Int) :
    sumStates n (fun s => F fun q => s q ^^ x q) = sumStates n F := by
  induction n generalizing x F with
  | zero => simp only [sumStates, hx _ (Nat.zero_le _)]; rfl
  | succ n ih =>
    have e (s : Nat → Bool) (b : Bool) : (fun q => put s n b q ^^ x q) = put (fun q => s q ^^ put x n false q) n (b ^^ x n) := by
      funext q; simp only [put]; split <;> simp_all
    have h : ∀ q, n ≤ q → put x n false q = false := fun q hq => by
      simp only [put]; split
      · rfl
      · exact hx q (by omega)
    simp only [sumStates, e]
    rw [ih h fun s => F (put s n (false ^^ x n)) + F (put s n (true ^^ x n))]
    cases x n <;> simp [Int.add_comm]

/-- A Pauli error changes no probability. -/
theorem norm_rel {n : Nat} {f : Frame} {ψ₁ ψ₂ : State} (hf : f.Below n) (r : Rel n f ψ₁ ψ₂) : norm n ψ₁ = norm n ψ₂ := by
  obtain ⟨u, hu, rfl⟩ := r
  simp only [norm, scale, Frame.act, GInt.normSq_mul, hu, normSq_sgn, Int.one_mul]
  exact sumStates_xor (fun q hq => (hf q hq).1) fun s => (ψ₂ s).normSq

theorem Frame.Below.xor {n : Nat} {f g : Frame} (hf : f.Below n) (hg : g.Below n) : (f ^^^ g).Below n := fun q hq => by
  simp [hf q hq, hg q hq]

theorem product_below {n : Nat} {P : Product} (h : ∀ a ∈ P, a.qubit < n) (b : Bool) : (keep b (ofProduct P)).Below n := by
  suffices (ofProduct P).Below n from fun q hq => by simp [this q hq]
  induction P with
  | nil => exact fun _ _ => ⟨rfl, rfl⟩
  | cons a P ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at h
    refine Frame.Below.xor (fun q hq => ?_) (ih h.2)
    simp [ofFactor, show q ≠ a.qubit by omega]

/-- The errors stay on the qubits of the circuit. -/
theorem step_below {n : Nat} (D : Nat) {op : Op} (hop : op.physical n) (p : Pos) {f : Frame} (hf : f.Below n) :
    (step D op p f).Below n := by
  cases op with
  | gate1 g a => intro q hq; simp [step, put, hf q hq, show q ≠ a by have := hop.2.2; omega]
  | gate2 g a b =>
    intro q hq
    simp [step, put, hf q hq, show q ≠ a by have := hop.2.2.2.1; omega, show q ≠ b by have := hop.2.2.2.2; omega]
  | reset a => intro q hq; simp [step, put, hf q hq]
  | spp _ P | feedback _ P => exact hf.xor (product_below hop.2 _)
  | error P => exact hf.xor (product_below hop.2 true)
  | _ => intro q hq; simp [step, hf q hq]

theorem run_below {n : Nat} (D : Nat) {c : List Op} (hc : ∀ op ∈ c, op.physical n) (p : Pos) {f : Frame} (hf : f.Below n) :
    (run D c p f).Below n := by
  induction c generalizing p f with
  | nil => exact hf
  | cons op c ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at hc
    exact ih hc.2 _ (step_below D hc.1 p hf)

theorem weight_shifted {n : Nat} {f : Frame} (hf : f.Below n) {l₁ l₂ : List Branch} (h : Alike n f l₁ l₂)
    (φ : (Nat → Bool) → (Nat → Bool) → Int) :
    weight n φ l₁ = weight n (fun r o => φ (fun m => r m ^^ f.recs m) (fun i => o i ^^ f.out i)) l₂ := by
  induction h with
  | nil => rfl
  | cons hb _ ih =>
    simp only [weight, List.map_cons, List.sum_cons, List.map_append, List.sum_append_int, hb.recs, hb.out,
      norm_rel hf hb.state] at ih ⊢
    rw [ih]; omega

theorem shifted_self (n : Nat) (b : Branch) : Shifted n 0 b b := by
  refine ⟨by simp, by simp, 1, by decide, ?_⟩
  have h (n : Nat) (s : Nat → Bool) : dot n (fun _ => false) s = false := by
    induction n with
    | zero => rfl
    | succ n ih => simp [dot, ih]
  funext s
  simp only [scale, Frame.act, zero_def, h, sgn_false, Bool.xor_false]
  grind

/-- The frame of the faults in a circuit. -/
def faults (c : List Op) : Frame := run (after c).dets c {} 0

/-- **Noisy probabilities.** The results and outputs of a circuit with faults are distributed like those of the ideal
circuit with the flips of the frame simulation added. This holds for every initial state, also if it is entangled or not
a stabilizer state, and for the expectation value of every function `φ`, for example the probability that the decoder
makes a mistake. -/
theorem mean_faults {n : Nat} {c : List Op} (hc : ∀ op ∈ c, op.physical n) (ψ : State)
    (φ : (Nat → Bool) → (Nat → Bool) → Int) :
    mean n c ψ φ =
      mean n (ideal c) ψ fun r o => φ (fun m => r m ^^ (faults c).recs m) (fun i => o i ^^ (faults c).out i) := by
  have h := branches_shifted (after c).dets hc {} (shifted_self n ⟨fun _ => false, fun _ => false, ψ⟩)
  have hf : (faults c).Below n := run_below _ hc _ fun _ _ => ⟨rfl, rfl⟩
  simp only [mean, after_ideal]
  rw [weight_shifted hf h, weight_shifted hf h]

end ScalerCore.Clifford
