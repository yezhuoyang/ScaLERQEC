import ScalerCore.FrameQuantum

/-!
# The probabilities add up to 1

A check of the definitions in `ScalerCore/CircuitQuantum.lean`: the squares of the lengths of all branches together
are the square of the length of the initial state, times a factor that the circuit alone determines. So no course of events
has been forgotten, and dividing by this sum gives the probabilities of Born's rule.
-/

namespace ScalerCore.Clifford

open Frame

/-! ### Sums over basis states -/

theorem sumStates_add (n : Nat) (F G : (Nat → Bool) → Int) :
    sumStates n (fun s => F s + G s) = sumStates n F + sumStates n G := by
  induction n generalizing F G with
  | zero => rfl
  | succ n ih => simp only [sumStates, ih]; omega

theorem sumStates_mul (n : Nat) (a : Int) (F : (Nat → Bool) → Int) :
    sumStates n (fun s => a * F s) = a * sumStates n F := by
  induction n generalizing F with
  | zero => rfl
  | succ n ih => simp only [sumStates, ih, sumStates_add]; grind

/-- Sum first over qubit `q`: this counts every basis state twice. -/
theorem sumStates_pair {n q : Nat} (hq : q < n) (F : (Nat → Bool) → Int) :
    2 * sumStates n F = sumStates n fun s => F (put s q false) + F (put s q true) := by
  have h := sumStates_xor (n := n) (x := only q true) (fun r hr => by simp [only]; omega) F
  rw [show 2 * sumStates n F = sumStates n F + sumStates n F by omega]
  conv => lhs; rhs; rw [← h]
  rw [← sumStates_add]
  congr 1
  funext s
  have e : (fun r => s r ^^ only q true r) = put s q (!s q) := by
    funext r; simp only [put, only]; split <;> simp_all
  have same := put_self s q
  rw [e]
  cases h : s q <;> rw [h] at same <;> simp only [Bool.not_false, Bool.not_true, same] <;> omega

theorem norm_product {n : Nat} {P : Product} (h : ∀ a ∈ P, a.qubit < n) (ψ : State) : norm n (P.act ψ) = norm n ψ := by
  have r := (shifted_self n ⟨fun _ => false, fun _ => false, ψ⟩).state.left h
  rw [zero_xor] at r
  exact norm_rel (product_below h true) r

theorem norm_scale (n : Nat) {u : GInt} (hu : u.normSq = 1) (ψ : State) : norm n (scale u ψ) = norm n ψ := by
  simp only [norm, scale, GInt.normSq_mul, hu, Int.one_mul]

/-- The two results of a measurement. -/
theorem norm_mix {n : Nat} {P : Product} (h : ∀ a ∈ P, a.qubit < n) {c : GInt} (hc : c.normSq = 1) (ψ : State) :
    norm n (P.mix c ψ) + norm n (P.mix (-c) ψ) = 4 * norm n ψ := by
  have e : 4 * norm n ψ = 2 * norm n ψ + 2 * norm n (scale c (P.act ψ)) := by
    rw [norm_scale n hc, norm_product h]; omega
  rw [e]
  simp only [norm, ← sumStates_mul, ← sumStates_add]
  congr 1
  funext s
  simp only [Product.mix, scale, GInt.normSq, GInt.add_parts, GInt.mul_parts, GInt.neg_parts]
  grind

/-! ### Gates -/

/-- The columns of the matrix of a gate are orthogonal, and the squares of their lengths are the scale. -/
abbrev Gate.Isometry₁ (g : Gate) : Prop := ∀ c d : Bool,
  sum2 (fun r => (g.matrix.entry r.toNat c.toNat).conj * g.matrix.entry r.toNat d.toNat) = if c = d then ⟨g.scale, 0⟩ else 0

abbrev Gate.Isometry₂ (g : Gate) : Prop := ∀ c c' d d' : Bool,
  sum2 (fun r => sum2 fun r' => (g.matrix.entry (r.toNat + 2 * r'.toNat) (c.toNat + 2 * c'.toNat)).conj *
    g.matrix.entry (r.toNat + 2 * r'.toNat) (d.toNat + 2 * d'.toNat)) = if c = d ∧ c' = d' then ⟨g.scale, 0⟩ else 0

theorem table_isometry₁ : ∀ g ∈ table, g.qubits = 1 → g.Isometry₁ := by decide +kernel
theorem table_isometry₂ : ∀ g ∈ table, g.qubits = 2 → g.Isometry₂ := by decide +kernel

namespace GInt

theorem conj_add (a b : GInt) : (a + b).conj = a.conj + b.conj := by ext <;> simp [conj]; grind
theorem conj_mul' (a b : GInt) : (a * b).conj = a.conj * b.conj := by ext <;> simp [conj] <;> grind

/-- `|a|²` as a Gaussian integer. -/
theorem conj_mul_self (a : GInt) : a.conj * a = ⟨a.normSq, 0⟩ := by ext <;> simp [conj, normSq] <;> grind

end GInt

theorem norm_gate1 {n : Nat} {g : Gate} (hg : g ∈ table) (h₁ : g.qubits = 1) {q : Nat} (hq : q < n) (ψ : State) :
    norm n (act1 g.matrix q ψ) = g.scale * norm n ψ := by
  have key (a b : GInt) (M : Matrix) (k : Int) (h : ∀ c d : Bool,
      sum2 (fun r => (M.entry r.toNat c.toNat).conj * M.entry r.toNat d.toNat) = if c = d then ⟨k, 0⟩ else 0) :
      (M.entry 0 0 * a + M.entry 0 1 * b).normSq + (M.entry 1 0 * a + M.entry 1 1 * b).normSq =
        k * (a.normSq + b.normSq) := by
    have e : (M.entry 0 0 * a + M.entry 0 1 * b).conj * (M.entry 0 0 * a + M.entry 0 1 * b) +
        (M.entry 1 0 * a + M.entry 1 1 * b).conj * (M.entry 1 0 * a + M.entry 1 1 * b) =
        ⟨k, 0⟩ * (a.conj * a + b.conj * b) := by
      have h₁ := h false false
      have h₂ := h false true
      have h₃ := h true false
      have h₄ := h true true
      simp [sum2] at h₁ h₂ h₃ h₄
      simp only [GInt.conj_add, GInt.conj_mul']
      grind
    simp only [GInt.conj_mul_self] at e
    have := congrArg GInt.re e
    simpa using this
  suffices 2 * norm n (act1 g.matrix q ψ) = 2 * (g.scale * norm n ψ) by omega
  rw [show 2 * (g.scale * norm n ψ) = g.scale * (2 * norm n ψ) by grind]
  simp only [norm]
  rw [sumStates_pair hq, sumStates_pair hq, ← sumStates_mul]
  congr 1
  funext s
  simp only [act1, sum2, put_same, put_put]
  exact key _ _ _ _ (table_isometry₁ g hg h₁)

theorem norm_gate2 {n : Nat} {g : Gate} (hg : g ∈ table) (h₂ : g.qubits = 2) {a b : Nat} (hab : a ≠ b) (ha : a < n)
    (hb : b < n) (ψ : State) : norm n (act2 g.matrix a b ψ) = g.scale * norm n ψ := by
  -- the four amplitudes `v` of the two qubits, and the entries `m` of the matrix
  have key (v : Bool → Bool → GInt) (m : Bool → Bool → Bool → Bool → GInt) (k : Int) (h : ∀ c c' d d' : Bool,
      sum2 (fun r => sum2 fun r' => (m r r' c c').conj * m r r' d d') = if c = d ∧ c' = d' then ⟨k, 0⟩ else 0) :
      sum2 (fun r => sum2 fun r' => (sum2 fun c => sum2 fun c' => m r r' c c' * v c c').conj *
        (sum2 fun d => sum2 fun d' => m r r' d d' * v d d')) =
      ⟨k, 0⟩ * sum2 fun c => sum2 fun c' => (v c c').conj * v c c' := by
    have swap : sum2 (fun r => sum2 fun r' => (sum2 fun c => sum2 fun c' => m r r' c c' * v c c').conj *
        (sum2 fun d => sum2 fun d' => m r r' d d' * v d d')) =
      sum2 fun c => sum2 fun c' => sum2 fun d => sum2 fun d' => (v c c').conj * v d d' *
        sum2 fun r => sum2 fun r' => (m r r' c c').conj * m r r' d d' := by
      simp only [sum2, GInt.conj_add, GInt.conj_mul']
      grind
    rw [swap]
    simp only [h]
    simp [sum2]
    grind
  suffices 4 * norm n (act2 g.matrix a b ψ) = 4 * (g.scale * norm n ψ) by omega
  have quad (F : (Nat → Bool) → Int) : 4 * sumStates n F = sumStates n fun s =>
      F (put (put s a false) b false) + F (put (put s a true) b false) +
      (F (put (put s a false) b true) + F (put (put s a true) b true)) := by
    rw [show 4 * sumStates n F = 2 * (2 * sumStates n F) by omega, sumStates_pair hb, sumStates_pair ha]
    congr 1
    funext s; omega
  rw [show 4 * (g.scale * norm n ψ) = g.scale * (4 * norm n ψ) by grind]
  simp only [norm]
  rw [quad, quad, ← sumStates_mul]
  congr 1
  funext s
  have twice (c d c' d' : Bool) : put (put (put (put s a c) b d) a c') b d' = put (put s a c') b d' := by
    rw [put_comm _ hab.symm, put_put, put_put]
  have := key (fun c c' => ψ (put (put s a c) b c')) (fun r r' c c' => g.matrix.entry (r.toNat + 2 * r'.toNat) (c.toNat + 2 * c'.toNat))
    g.scale (table_isometry₂ g hg h₂)
  simp only [act2, put_same, put_other _ hab, twice, GInt.conj_mul_self] at this ⊢
  have := congrArg GInt.re this
  simp only [sum2, GInt.add_parts, GInt.mul_parts] at this ⊢
  grind

/-! ### All operations -/

/-- A reset is a measurement and, for one of the two results, a correction. -/
theorem reset_mix (x z t : Bool) (q : Nat) (ψ : State) : act1 (resetMatrix x z t) q ψ =
    Product.act (if t then [⟨q, z, !z⟩] else []) (Product.mix [⟨q, x, z⟩] (sgn t) ψ) := by
  have key : ∀ x z t r c : Bool, (resetMatrix x z t).entry r.toNat c.toNat =
      if t then sum2 fun k => (pauli1 z !z).entry r.toNat k.toNat * ((if k = c then 1 else 0) + -(pauli1 x z).entry k.toNat c.toNat)
      else (if r = c then 1 else 0) + (pauli1 x z).entry r.toNat c.toNat := by decide
  have mix (φ : State) (k : Bool) (s : Nat → Bool) (h : s q = k) : φ s = sum2 fun c => (if k = c then 1 else 0) * φ (put s q c) := by
    have := put_self s q
    rw [h] at this
    cases k <;> simp [sum2, this] <;> grind
  funext s
  cases t
  · simp only [act1, key, Product.act, Product.mix, List.foldr, Bool.false_eq_true, if_false, sgn_false]
    rw [mix ψ (s q) s rfl]
    simp only [sum2]; grind
  · simp only [act1, key, Product.act, Product.mix, List.foldr, if_true, sgn_true, put_same, put_put]
    simp [sum2]; grind

/-- What an operation multiplies the sum of all weights by. -/
def Op.factor : Op → Int
  | .gate1 g _ | .gate2 g _ _ => g.scale
  | .spp _ _ => 2
  | .measure _ _ | .reset _ => 4
  | _ => 1

theorem act_total {n : Nat} (D : Nat) {op : Op} (hop : op.physical n) (p : Pos) (b : Branch) :
    weight n (fun _ _ => 1) (op.act D p b) = op.factor * norm n b.state := by
  have pm {P : Product} (h : ∀ a ∈ P, a.qubit < n) (neg : Bool) (ψ : State) :
      norm n (P.mix (sgn (false ^^ neg)) ψ) + norm n (P.mix (sgn (true ^^ neg)) ψ) = 4 * norm n ψ := by
    have := norm_mix h (normSq_sgn (false ^^ neg)) ψ
    rwa [show -sgn (false ^^ neg) = sgn (true ^^ neg) by cases neg <;> decide] at this
  cases op with
  | gate1 g q => simpa [weight, Op.act, Op.factor] using norm_gate1 hop.1 hop.2.1 hop.2.2 b.state
  | gate2 g q r => simpa [weight, Op.act, Op.factor] using norm_gate2 hop.1 hop.2.1 hop.2.2.1 hop.2.2.2.1 hop.2.2.2.2 b.state
  | spp dag P =>
    -- the other sign of the rotation is the same up to a factor `P`
    have key {c : GInt} (hc : c * c = -1) (h₁ : c.normSq = 1) (h₂ : (-c).normSq = 1) :
        norm n (P.mix c b.state) = 2 * norm n b.state := by
      have := norm_mix hop.2 h₁ b.state
      rw [Product.mix_neg hop.1 hc, norm_product hop.2, norm_scale n h₂] at this
      omega
    simp only [weight, Op.act, Op.factor, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Int.one_mul, Int.add_zero]
    refine key ?_ ?_ ?_ <;> cases dag <;> decide
  | measure neg P => simpa [weight, Op.act, Op.factor, Branch.measure] using pm hop.2 neg b.state
  | reset a =>
    have hq : ∀ x z, ∀ a' ∈ [(⟨a.qubit, x, z⟩ : Factor)], a'.qubit < n := fun x z a' h => by
      rw [List.mem_singleton.1 h]; exact hop.2
    have := pm (hq a.x a.z) false b.state
    simp only [weight, Op.act, Op.factor, Branch.reset, reset_mix, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil,
      Int.one_mul, Int.add_zero, if_true, Bool.false_eq_true, if_false]
    rwa [norm_product (hq a.z !a.z), show Product.act [] = id from rfl]
  | feedback k P =>
    simp only [weight, Op.act, Op.factor, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Int.one_mul, Int.add_zero]
    split
    · exact norm_product hop.2 _
    · rfl
  | error P => simpa [weight, Op.act, Op.factor] using norm_product hop.2 b.state
  | _ => simp [weight, Op.act, Op.factor]

theorem weight_append (n : Nat) (φ : (Nat → Bool) → (Nat → Bool) → Int) (l₁ l₂ : List Branch) :
    weight n φ (l₁ ++ l₂) = weight n φ l₁ + weight n φ l₂ := by simp [weight]

/-- **The probabilities add up to 1**: up to a factor that depends only on the circuit, the weights of all courses of
events add up to the square of the length of the initial state. -/
theorem weight_total {n : Nat} (D : Nat) {c : List Op} (hc : ∀ op ∈ c, op.physical n) (p : Pos) (b : Branch) :
    weight n (fun _ _ => 1) (branches D c p b) = (c.map Op.factor).foldr (· * ·) 1 * norm n b.state := by
  induction c generalizing p b with
  | nil => simp [branches, weight]
  | cons op c ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at hc
    have sum (l : List Branch) : weight n (fun _ _ => 1) (l.flatMap (branches D c (op.next p))) =
        (c.map Op.factor).foldr (· * ·) 1 * weight n (fun _ _ => 1) l := by
      induction l with
      | nil => simp [weight]
      | cons b l ihl =>
        rw [List.flatMap_cons, weight_append, ihl, ih hc.2]
        simp only [weight, List.map_cons, List.sum_cons]; grind
    rw [branches, sum, act_total D hc.1, List.map_cons, List.foldr_cons]
    grind

end ScalerCore.Clifford
