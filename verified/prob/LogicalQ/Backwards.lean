import LogicalQ.StepsFast
/-!
# Random results whose comparisons are known

A program that starts in `|0…0⟩` or `|+…+⟩` has random results in its first round.  But the comparisons of results that a decoder gets have the value 0
without errors.  For one comparison the kernel goes back through the circuit, with an operator `P` that is `1` at the end:

    measure N, its result is compared       P := P·N
    measure N, its result is not compared   P has to commute with N
    gate U                                  P := U† P U
    reset of a qubit to the value 1 of N    P has to be N there, or 1; before it, P is 1 there

If `P` is `1` at the beginning, or an operator whose value is known there, the value of the comparison is known.  Each step is a `Flow`, so its proof is the one from
the matrices of the gates.
-/
namespace LogicalQ.Noise.Back
open ScalerCore ScalerCore.Clifford

/-! ## Products of Pauli matrices, with their signs -/

/-- `i^k` -/
def quarter (k : ℕ) : GInt := [1, I, -1, -I].getD (k % 4) 0
theorem quarter_add (a b : ℕ) : quarter (a + b) = quarter a * quarter b := by
  have key : ∀ a < 4, ∀ b < 4, quarter (a + b) = quarter a * quarter b := by decide
  have mod (a : ℕ) : quarter a = quarter (a % 4) := by simp [quarter]
  rw [mod, Nat.add_mod, ← mod, key _ (Nat.mod_lt _ (by decide)) _ (Nat.mod_lt _ (by decide)), ← mod, ← mod]
theorem quarter_even {k : ℕ} (h : (k % 2 == 1) = false) : quarter k = sgn (k % 4 == 2) := by
  have key : ∀ k < 4, (k % 2 == 1) = false → quarter k = sgn (k == 2) := by decide
  have := key (k % 4) (Nat.mod_lt _ (by decide)) (by rwa [Nat.mod_mod_of_dvd _ (by decide)])
  rwa [show quarter (k % 4) = quarter k by simp [quarter]] at this

/-- A Pauli matrix as two bits: 1 is `X`, 2 is `Z`, 3 is `Y`. -/
def Factor.bits (a : Factor) : ℕ := a.x.toNat + 2 * a.z.toNat
/-- `a·b = i^k (a ⊕ b)` for two Pauli matrices -/
def turn (a b : ℕ) : ℕ := ([[0, 0, 0, 0], [0, 0, 3, 1], [0, 1, 0, 3], [0, 3, 1, 0]].getD a []).getD b 0

/-- The Pauli matrix of `P` at the qubit `q` -/
def look (P : Product) (q : ℕ) : ℕ := match P.find? (·.qubit == q) with
  | some a => Factor.bits a
  | none => 0
/-- `P` without the qubit `q` -/
def off (P : Product) (q : ℕ) : Product := P.filter (·.qubit != q)
/-- The Pauli matrix with the bits `m` at the qubit `q`, times `P` -/
def on (q m : ℕ) (P : Product) : Product := if m = 0 then P else ⟨q, m.testBit 0, m.testBit 1⟩ :: P
/-- The matrix with the bits `m` -/
abbrev matrixOf (m : ℕ) : Matrix := pauli1 (m.testBit 0) (m.testBit 1)

theorem matrixOf_bits : ∀ x z : Bool, matrixOf (x.toNat + 2 * z.toNat) = pauli1 x z := by decide
theorem turn_right : ∀ a < 4, ∀ b < 4, ∀ r c : Bool, (sum2 fun k => (matrixOf a).entry r.toNat k.toNat * (matrixOf b).entry k.toNat c.toNat) =
    quarter (turn a b) * (matrixOf (a ^^^ b)).entry r.toNat c.toNat := by decide

variable {P : Product} {q m : ℕ} {ψ : Clifford.State}

theorem act1_none : act1 (matrixOf 0) q ψ = ψ := by
  have h : ∀ r c : Bool, (matrixOf 0).entry r.toNat c.toNat = if r = c then 1 else 0 := by decide
  funext s
  simp only [act1, sum2, h]
  cases e : s q <;> simp [← e] <;> grind

theorem on_act : Product.act (on q m P) ψ = act1 (matrixOf m) q (P.act ψ) := by
  unfold on; split
  · rename_i h; subst h; exact act1_none.symm
  · rfl

theorem off_mem {a : Factor} : a ∈ off P q ↔ a ∈ P ∧ a.qubit ≠ q := by simp [off]
theorem distinct_off (d : P.distinct) : (off P q).distinct := by
  unfold Product.distinct at d ⊢
  exact decide_eq_true ((of_decide_eq_true d).sublist ((List.filter_sublist).map _))
theorem distinct_on (d : P.distinct) (h : ∀ a ∈ P, a.qubit ≠ q) : (on q m P).distinct := by
  unfold on; split
  · exact d
  · unfold Product.distinct at d ⊢
    refine decide_eq_true (List.nodup_cons.2 ⟨fun mem => ?_, of_decide_eq_true d⟩)
    obtain ⟨a, ha, e⟩ := List.mem_map.1 mem
    exact h a ha e
theorem on_mem {a : Factor} (h : a ∈ on q m P) : a.qubit = q ∨ a ∈ P := by
  unfold on at h; split at h
  · exact .inr h
  · exact (List.mem_cons.1 h).imp (fun e => by rw [e]) id

/-- `P` is its matrix at `q`, times the rest. -/
theorem look_off (d : P.distinct) : P.act ψ = act1 (matrixOf (look P q)) q ((off P q).act ψ) := by
  induction P with
  | nil => exact act1_none.symm
  | cons a P ih =>
    obtain ⟨h, d'⟩ := List.nodup_cons.1 (of_decide_eq_true d)
    have ih := ih (decide_eq_true d')
    show act1 (pauli1 a.x a.z) a.qubit (Product.act P ψ) = _
    by_cases e : a.qubit = q
    · have rest : off (a :: P) q = P := by
        rw [off, List.filter_cons_of_neg (by simp [e])]
        exact List.filter_eq_self.2 fun b hb => bne_iff_ne.2 fun e' => h (List.mem_map.2 ⟨b, hb, e'.trans e.symm⟩)
      rw [rest, look, List.find?_cons_of_pos (by simp [e]), e]
      show _ = act1 (matrixOf (a.x.toNat + 2 * a.z.toNat)) q _
      rw [matrixOf_bits]
    · rw [ih, act1_comm e, look, look, off, off, List.find?_cons_of_neg (by simp [e]), List.filter_cons_of_pos (by simp [e])]
      rfl

theorem look_lt : look P q < 4 := by
  unfold look; split
  · unfold Factor.bits; have := Bool.toNat_le; grind
  · decide

/-- `P·N`, up to a power of `i` -/
def times (P : Product) : Product → Product × ℕ
  | [] => (P, 0)
  | a :: N => let m := look P a.qubit
    let r := times (on a.qubit (m ^^^ Factor.bits a) (off P a.qubit)) N
    (r.1, turn m (Factor.bits a) + r.2)

theorem bits_lt (a : Factor) : Factor.bits a < 4 := by unfold Factor.bits; have := a.x.toNat_le; have := a.z.toNat_le; omega

theorem times_right {N : Product} : ∀ {P : Product}, P.distinct → (∀ ψ, P.act (N.act ψ) = scale (quarter (times P N).2) ((times P N).1.act ψ)) ∧
    (times P N).1.distinct ∧ ∀ b ∈ (times P N).1, b ∈ P ∨ ∃ a ∈ N, b.qubit = a.qubit := by
  induction N with
  | nil => exact fun d => ⟨fun ψ => (scale_one _).symm, d, fun b hb => .inl hb⟩
  | cons a N ih =>
    intro P d
    have apart : ∀ b ∈ off P a.qubit, b.qubit ≠ a.qubit := fun b hb => (off_mem.1 hb).2
    obtain ⟨h1, h2, h3⟩ := ih (distinct_on (m := look P a.qubit ^^^ Factor.bits a) (distinct_off (q := a.qubit) d) apart)
    refine ⟨fun ψ => ?_, h2, fun b hb => ?_⟩
    · rw [times, quarter_add, ← scale_scale, ← h1, on_act]
      show P.act (act1 (pauli1 a.x a.z) a.qubit (Product.act N ψ)) = _
      rw [look_off (q := a.qubit) d, act_comm apart, act1_act1, ← matrixOf_bits]
      funext s
      have := turn_right _ (look_lt (P := P) (q := a.qubit)) _ (bits_lt a) (s a.qubit)
      show (sum2 fun c => (sum2 fun k => (matrixOf (look P a.qubit)).entry (s a.qubit).toNat k.toNat * (matrixOf (Factor.bits a)).entry k.toNat c.toNat) * _) = _
      simp only [this, scale, act1]
      simp only [sum2]
      exact (by intros; grind : ∀ u a b x y : GInt, u * a * x + u * b * y = u * (a * x + b * y)) _ _ _ _ _
    · rcases h3 b hb with h | ⟨a', ha', e⟩
      · rcases on_mem h with e | h
        · exact .inr ⟨a, List.mem_cons_self, e⟩
        · exact .inl (off_mem.1 h).1
      · exact .inr ⟨a', List.mem_cons_of_mem _ ha', e⟩

/-! ## Gates -/

/-- `U P U†` for a Pauli matrix on one or two qubits, up to a power of `i` -/
def push (g : Clifford.Gate) (m : ℕ) : ℕ × ℕ :=
  (List.range 4).foldl (fun s i => if m.testBit i then
      let h := g.image.getD i 0
      (s.1 ^^^ h, s.2 + turn (s.1 % 4) (h % 4) + turn (s.1 / 4) (h / 4) + 2 * (g.negative.testBit i).toNat)
    else s) (0, (m % 4 == 3).toNat + (m / 4 == 3).toNat)
/-- `U† P U`, with its sign -/
def pull (g : Clifford.Gate) (m : ℕ) : ℕ × Bool := match (List.range 16).find? fun m' => (push g m').1 == m with
  | some m' => (m', (push g m').2 % 4 == 2)
  | none => (0, false)

theorem table_pulled₁ : ∀ g ∈ table, g.qubits = 1 → ∀ m < 4, (pull g m).1 < 4 ∧ ∀ r c : Bool,
    (sum2 fun k => (matrixOf m).entry r.toNat k.toNat * g.matrix.entry k.toNat c.toNat) =
      sgn (pull g m).2 * sum2 fun k => g.matrix.entry r.toNat k.toNat * (matrixOf (pull g m).1).entry k.toNat c.toNat := by decide +kernel
theorem table_pulled₂ : ∀ g ∈ table, g.qubits = 2 → ∀ a < 4, ∀ b < 4, ∀ r₁ r₂ c₁ c₂ : Bool,
    (sum2 fun k₁ => sum2 fun k₂ => (matrixOf a).entry r₁.toNat k₁.toNat * (matrixOf b).entry r₂.toNat k₂.toNat *
        g.matrix.entry (k₁.toNat + 2 * k₂.toNat) (c₁.toNat + 2 * c₂.toNat)) =
      sgn (pull g (a + 4 * b)).2 * sum2 fun k₁ => sum2 fun k₂ => g.matrix.entry (r₁.toNat + 2 * r₂.toNat) (k₁.toNat + 2 * k₂.toNat) *
        (matrixOf ((pull g (a + 4 * b)).1 % 4)).entry k₁.toNat c₁.toNat * (matrixOf ((pull g (a + 4 * b)).1 / 4)).entry k₂.toNat c₂.toNat := by decide +kernel

/-- An identity of matrices, for the operators on states -/
theorem act2_pulled {M A B A' B' : Matrix} {u : GInt} {a b : ℕ} (hab : a ≠ b) (h : ∀ r₁ r₂ c₁ c₂ : Bool,
      (sum2 fun k₁ => sum2 fun k₂ => A.entry r₁.toNat k₁.toNat * B.entry r₂.toNat k₂.toNat * M.entry (k₁.toNat + 2 * k₂.toNat) (c₁.toNat + 2 * c₂.toNat)) =
        u * sum2 fun k₁ => sum2 fun k₂ => M.entry (r₁.toNat + 2 * r₂.toNat) (k₁.toNat + 2 * k₂.toNat) * A'.entry k₁.toNat c₁.toNat * B'.entry k₂.toNat c₂.toNat)
    (ψ : Clifford.State) : act1 A a (act1 B b (act2 M a b ψ)) = scale u (act2 M a b (act1 A' a (act1 B' b ψ))) := by
  have twice (s : ℕ → Bool) (c d c' d' : Bool) : Clifford.put (Clifford.put (Clifford.put (Clifford.put s a c) b d) a c') b d' = Clifford.put (Clifford.put s a c') b d' := by
    rw [put_comm _ hab.symm, put_put, put_put]
  have left : act1 A a (act1 B b (act2 M a b ψ)) = fun s => sum2 fun c₁ => sum2 fun c₂ => (sum2 fun k₁ => sum2 fun k₂ =>
      A.entry (s a).toNat k₁.toNat * B.entry (s b).toNat k₂.toNat * M.entry (k₁.toNat + 2 * k₂.toNat) (c₁.toNat + 2 * c₂.toNat)) * ψ (Clifford.put (Clifford.put s a c₁) b c₂) := by
    funext s
    simp only [act1, act2, sum2, put_same, put_other _ hab, put_other _ hab.symm, twice]
    grind
  have right : act2 M a b (act1 A' a (act1 B' b ψ)) = fun s => sum2 fun c₁ => sum2 fun c₂ => (sum2 fun k₁ => sum2 fun k₂ =>
      M.entry ((s a).toNat + 2 * (s b).toNat) (k₁.toNat + 2 * k₂.toNat) * A'.entry k₁.toNat c₁.toNat * B'.entry k₂.toNat c₂.toNat) * ψ (Clifford.put (Clifford.put s a c₁) b c₂) := by
    funext s
    simp only [act1, act2, sum2, put_same, put_other _ hab, put_other _ hab.symm, twice]
    grind
  rw [left, right]
  funext s
  simp only [h, scale]
  simp only [sum2]
  grind

/-! ## One step back -/

/-- `Q` before the operation, if `P` is after it, with the sign.  `compared`: the result of this measurement is one of those that are compared. -/
def stepBack (op : Op) (compared : Bool) (P : Product) : Option (Product × Bool) :=
  if compared then match op with
    | .measure neg N => let r := times P N
      if r.2 % 2 == 1 || Product.anti r.1 (Frame.ofProduct N) then none else some (r.1, neg ^^ (r.2 % 4 == 2))
    | _ => none
  else if P.all fun a => !(op.touches.elem a.qubit) then some (P, false)
  else match op with
    | .gate1 g q => let r := pull g (look P q); some (on q r.1 (off P q), r.2)
    | .gate2 g a b => let r := pull g (look P a + 4 * look P b); some (on a (r.1 % 4) (on b (r.1 / 4) (off (off P a) b)), r.2)
    | .measure _ N => if P.anti (Frame.ofProduct N) then none else some (P, false)
    | .reset a => if look P a.qubit = Factor.bits a then some (off P a.qubit, false) else none
    | _ => none

theorem look_other {q r : ℕ} (h : q ≠ r) : look (off P q) r = look P r := by
  have : (off P q).find? (·.qubit == r) = P.find? (·.qubit == r) := by
    rw [off, List.find?_filter]
    refine congrArg (P.find? ·) (funext fun a => ?_)
    by_cases e : a.qubit = r <;> simp [e, h.symm]
  simp only [look, this]

theorem stepBack_right {n : ℕ} {op : Op} {p : Pos} {compared : Bool} {Q : Product} {e : Bool} (hop : op.physical n)
    (d : P.distinct) (low : ∀ a ∈ P, a.qubit < n) (h : stepBack op compared P = some (Q, e)) :
    Q.distinct ∧ (∀ a ∈ Q, a.qubit < n) ∧ Clifford.Flow [op] p Q P (if compared then [p.recs] else []) e := by
  unfold stepBack at h
  split at h
  · rename_i c; subst c
    split at h <;> [skip; cases h]
    rename_i neg N
    obtain ⟨hN, lowN⟩ := hop
    obtain ⟨t1, t2, t3⟩ := times_right (N := N) d
    dsimp only at h
    split at h <;> [cases h; skip]
    rename_i even
    rw [Bool.not_eq_true, Bool.or_eq_false_iff] at even
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    have low' : ∀ a ∈ (times P N).1, a.qubit < n := fun b hb => by
      rcases t3 b hb with h | ⟨a, ha, e⟩
      · exact low b h
      · rw [e]; exact lowN a ha
    refine ⟨t2, low', ?_⟩
    have := (flow_measure neg p low' lowN even.2).mul (P := (times P N).1) (Q := P) (u := 1) (e := (times P N).2 % 4 == 2) (flow_result neg hN p) t2 rfl
      (fun ψ => (scale_one _).symm) fun ψ => by
        have := t1 (N.act ψ)
        rw [Product.act_act hN, quarter_even even.1] at this
        rw [this, show ∀ a : GInt, a * 1 = a by intro a; grind]
    simpa using this
  split at h
  · rename_i c apart
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    rw [if_neg c]
    exact ⟨d, low, flow_elsewhere op p fun a ha mem => by simpa [mem] using List.all_eq_true.1 apart a ha⟩
  rename_i c touched; clear touched
  rw [if_neg c]
  split at h
  · rename_i g q
    obtain ⟨hg, one, hq⟩ := hop
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    have apart : ∀ b ∈ off P q, b.qubit ≠ q := fun b hb => (off_mem.1 hb).2
    refine ⟨distinct_on (distinct_off d) apart, fun a ha => (on_mem ha).elim (· ▸ hq) fun h => low a (off_mem.1 h).1, ?_⟩
    refine flow_gate p (act1_linear g.matrix q) (fun _ _ => rfl) fun ψ => ?_
    rw [on_act, look_off (q := q) d, act_comm apart, act1_act1, act1_act1]
    have key := (table_pulled₁ g hg one _ (look_lt (P := P) (q := q))).2
    funext s
    simp only [key, scale]
    simp only [sum2]
    grind
  · rename_i g a b
    obtain ⟨hg, two, hab, ha, hb⟩ := hop
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    have apartb : ∀ c ∈ off (off P a) b, c.qubit ≠ b := fun c hc => (off_mem.1 hc).2
    have aparta : ∀ c ∈ off (off P a) b, c.qubit ≠ a := fun c hc => (off_mem.1 (off_mem.1 hc).1).2
    refine ⟨distinct_on (distinct_on (distinct_off (distinct_off d)) apartb) fun c hc => (on_mem hc).elim (· ▸ hab.symm) (aparta c),
      fun c hc => (on_mem hc).elim (· ▸ ha) fun hc => (on_mem hc).elim (· ▸ hb) fun h => low c (off_mem.1 (off_mem.1 h).1).1, ?_⟩
    refine flow_gate p (act2_linear g.matrix a b) (fun _ _ => rfl) fun ψ => ?_
    rw [on_act, on_act, look_off (q := a) d, look_off (P := off P a) (q := b) (distinct_off d), look_other hab, act_comm₂ aparta apartb]
    have key := table_pulled₂ g hg two _ (look_lt (P := P) (q := a)) _ (look_lt (P := P) (q := b))
    exact act2_pulled hab key _
  · rename_i neg N
    split at h <;> [cases h; skip]
    rename_i comm
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    exact ⟨d, low, flow_measure neg p low hop.2 (by simpa using comm)⟩
  · rename_i a
    split at h <;> [skip; cases h]
    rename_i there
    simp only [Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    refine ⟨distinct_off d, fun b hb => low b (off_mem.1 hb).1, ?_⟩
    have rest : Clifford.Flow [.reset a] p (off P a.qubit) (off P a.qubit) [] false := flow_elsewhere _ p fun b hb => by simpa [Op.touches] using (off_mem.1 hb).2
    exact (flow_reset hop.1 p).times (P := off P a.qubit) (Q := P) rest rfl (distinct_off d) (fun ψ => rfl) fun ψ => by
      rw [look_off (q := a.qubit) d, there, Factor.bits, matrixOf_bits]; rfl
  · cases h

/-! ## The whole circuit -/

/-- The operation records a result. -/
def records : Op → Bool
  | .measure .. | .pad _ => true
  | _ => false
theorem records_next (op : Op) (p : Pos) : (op.next p).recs = if records op then p.recs + 1 else p.recs := by cases op <;> rfl

/-- `1` at the end becomes this operator at the beginning, if the results with the numbers `M` are compared. -/
def back (M : List ℕ) : List Op → Pos → Option (Product × Bool)
  | [], _ => some ([], false)
  | op :: c, p => (back M c (op.next p)).bind fun r => (stepBack op (records op && xorOf M (· == p.recs)) r.1).map fun s => (s.1, s.2 ^^ r.2)

theorem xorOf_from (M : List ℕ) (k : ℕ) (s : ℕ → Bool) :
    xorOf (M.filter (k ≤ ·)) s = ((xorOf M (· == k) && s k) ^^ xorOf (M.filter (k + 1 ≤ ·)) s) := by
  induction M with
  | nil => rfl
  | cons m M ih =>
    rw [show xorOf (m :: M) (· == k) = ((m == k) ^^ xorOf M (· == k)) from rfl]
    rcases lt_trichotomy m k with h | rfl | h
    · rw [List.filter_cons_of_neg (by simpa using h), List.filter_cons_of_neg (by simp; omega), ih, beq_false_of_ne h.ne, Bool.false_xor]
    · rw [List.filter_cons_of_pos (by simp), List.filter_cons_of_neg (by simp), beq_self_eq_true]
      show (s m ^^ xorOf (M.filter (m ≤ ·)) s) = _
      rw [ih]
      cases xorOf M (· == m) <;> cases s m <;> simp
    · rw [List.filter_cons_of_pos (by simp; omega), List.filter_cons_of_pos (by simp; omega), beq_false_of_ne h.ne', Bool.false_xor]
      show (s m ^^ xorOf (M.filter (k ≤ ·)) s) = (_ ^^ (s m ^^ xorOf (M.filter (k + 1 ≤ ·)) s))
      rw [ih, Bool.xor_left_comm]

theorem xorOf_split (M : List ℕ) (k : ℕ) (s : ℕ → Bool) : xorOf M s = (xorOf (M.filter (· < k)) s ^^ xorOf (M.filter (k ≤ ·)) s) := by
  induction M with
  | nil => rfl
  | cons m M ih =>
    show (s m ^^ xorOf M s) = _
    by_cases h : m < k
    · rw [List.filter_cons_of_pos (by simpa using h), List.filter_cons_of_neg (by simpa using h), ih]
      exact (Bool.xor_assoc ..).symm
    · rw [List.filter_cons_of_neg (by simpa using h), List.filter_cons_of_pos (by simpa using h), ih]
      exact Bool.xor_left_comm ..

/-- **A flow from the operator at the beginning to the results** that are compared -/
theorem back_right {n : ℕ} {M : List ℕ} {c : List Op} (hi : IsIdeal c) (hc : ∀ op ∈ c, op.physical n) :
    ∀ {p : Pos} {P : Product} {e : Bool}, (∀ m ∈ M, m < (after c p).recs) → back M c p = some (P, e) →
    P.distinct ∧ (∀ a ∈ P, a.qubit < n) ∧ ∃ M', Clifford.Flow c p P [] M' e ∧ ∀ s, xorOf M' s = xorOf (M.filter (p.recs ≤ ·)) s := by
  induction c with
  | nil =>
    intro p P e fits h
    simp only [back, Option.some.injEq, Prod.mk.injEq] at h
    obtain ⟨rfl, rfl⟩ := h
    refine ⟨rfl, by simp, [], ⟨by simp, fun D b _ s hs b' hb' => ?_⟩, fun s => ?_⟩
    · obtain rfl : b' = b := by simpa [Clifford.branches] using hb'
      simpa [Clifford.parity] using hs
    · rw [List.filter_eq_nil_iff.2 fun m hm => by simpa using fits m hm]
  | cons op c ih =>
    intro p P e fits h
    simp only [IsIdeal, List.mem_cons, forall_eq_or_imp] at hi hc
    simp only [back, Option.bind_eq_some_iff, Option.map_eq_some_iff, Prod.mk.injEq] at h
    obtain ⟨⟨R, e₂⟩, h2, ⟨Q, e₁⟩, h1, rfl, rfl⟩ := h
    obtain ⟨d, low, M', flow, same⟩ := ih hi.2 hc.2 fits h2
    obtain ⟨d', low', flow'⟩ := stepBack_right (p := p) hc.1 d low h1
    refine ⟨d', low', _, flow'.comp (A := [op]) (B := c) (fun o ho => List.mem_singleton.1 ho ▸ hi.1) hi.2 flow, fun s => ?_⟩
    rw [xorOf_append, same, records_next]
    cases records op
    · simp [xorOf]
    · rw [xorOf_from M p.recs]
      cases xorOf M (· == p.recs) <;> simp [xorOf]

theorem act_perm {P Q : Product} (h : P.Perm Q) : P.distinct → ∀ ψ : Clifford.State, P.act ψ = Q.act ψ := by
  induction h with
  | nil => exact fun _ _ => rfl
  | cons a _ ih =>
    exact fun d ψ => congrArg (act1 (pauli1 a.x a.z) a.qubit) (ih (decide_eq_true (List.nodup_cons.1 (of_decide_eq_true d)).2) ψ)
  | swap a b l =>
    intro d ψ
    have : b.qubit ≠ a.qubit := fun e => (List.nodup_cons.1 (of_decide_eq_true d)).1 (by simp [e])
    exact act1_comm this _ _ _
  | trans p _ ih ih' =>
    exact fun d ψ => (ih d ψ).trans (ih' (decide_eq_true ((p.map _).nodup_iff.1 (of_decide_eq_true d))) ψ)

/-- Without errors the comparison of the results with the numbers `M` has the value 0, for all `x`. -/
def knows (start : SignSums) (c : List Op) (M : List ℕ) : Bool := match back M c ⟨start.length, 0⟩ with
  | none => false
  | some (P, e) => ((([], ⟨0, false⟩) : Product × SignSum) :: start).any fun l => l.1.isPerm P &&
      decide (l.2.xor (xorAll (M.filter (· < start.length)) fun i => (start.map (·.2)).getD i ⟨0, false⟩) = ⟨0, e⟩)

theorem knows_right {n D k : ℕ} {x : List Bool} {start : SignSums} {c : List Op} {M : List ℕ} (h : knows start c M = true) (hi : IsIdeal c)
    (hc : ∀ op ∈ c, op.physical n) (fits : ∀ m ∈ M, m < (after c ⟨start.length, 0⟩).recs) {ψ : Clifford.State} (hψ : (start.at k x).Of n ψ) {o : ℕ → Bool}
    {a : Branch} (ha : a ∈ Clifford.branches D c ⟨start.length, 0⟩ ⟨record (fun _ => false) 0 ((start.at k x).map (·.2)), o, ψ⟩) (hn : norm n a.state ≠ 0) :
    xorOf M a.recs = false := by
  unfold knows at h
  split at h
  · cases h
  rename_i P e found
  obtain ⟨d, -, M', flow, same⟩ := back_right hi hc fits found
  obtain ⟨l, hl, h⟩ := List.any_eq_true.1 h
  rw [Bool.and_eq_true, List.isPerm_iff, decide_eq_true_eq] at h
  obtain ⟨perm, sum⟩ := h
  have hs : Stabilized P (l.2.at k x) ψ := by
    have : Stabilized l.1 (l.2.at k x) ψ := by
      rcases List.mem_cons.1 hl with rfl | hl
      · rw [SignSum.at_const]; exact (scale_one ψ).symm
      · exact hψ.2 (l.1, l.2.at k x) (List.mem_map.2 ⟨l, hl, rfl⟩)
    rw [Stabilized, act_perm perm.symm d]; exact this
  have val (i : ℕ) : record (fun _ => false) 0 ((start.at k x).map (·.2)) i = SignSum.at k x ((start.map (·.2)).getD i ⟨0, false⟩) := by
    simp only [record, SignSums.at, List.map_map, Nat.zero_le, decide_true, Bool.true_and, Nat.sub_zero, Bool.false_xor, List.getD_eq_getElem?_getD, List.getElem?_map]
    cases start[i]? <;> simp
  have none (m : ℕ) (hm : start.length ≤ m) : record (fun _ => false) 0 ((start.at k x).map (·.2)) m = false := by
    rw [val, List.getD_eq_getElem?_getD, List.getElem?_eq_none (by simpa using hm)]; exact SignSum.at_const _
  have later := flow.certain (n := n) none hs ha hn
  have first : xorOf (M.filter (· < start.length)) a.recs = (xorAll (M.filter (· < start.length)) fun i => (start.map (·.2)).getD i ⟨0, false⟩).at k x := by
    rw [xorAll_at]
    exact xorOf_congr fun m hm => ((recs_later D hi ha).1 m (by simpa using (List.mem_filter.1 hm).2)).trans (val m)
  have sum := congrArg (·.at k x) sum
  simp only [SignSum.at_xor, SignSum.at_const] at sum
  rw [xorOf_split M start.length, first, ← same, show xorOf M' a.recs = Clifford.parity M' a.recs from rfl, later, ← sum]
  cases l.2.at k x <;> simp

end LogicalQ.Noise.Back

namespace LogicalQ.Noise
open ScalerCore ScalerCore.Clifford

/-- From the results before the comparisons to `Asked.Quiet` -/
theorem Asked.quiet_of {A : Asked} {n : ℕ} {start : Start} {c : List Step} {Ps : List Product} (simple : ∀ op ∈ allOps c, plain op = true)
    (fits : A.fits (after ((start.map fun x => (.pad x.2 : Op)) ++ allOps c)).recs Ps.length = true)
    (h : ∀ ψ, start.Of n ψ → ∀ a ∈ Clifford.branches A.bits.length (allOps c ++ Ps.map (Op.measure false)) ⟨start.length, 0⟩
        ⟨record (fun _ => false) 0 (start.map (·.2)), fun _ => false, ψ⟩, norm n a.state ≠ 0 → (∀ l ∈ A.bits, xorOf l a.recs = false) ∧
      ∀ u ∈ A.parts, xorOf (u.operators.map ((after ((start.map fun x => (.pad x.2 : Op)) ++ allOps c)).recs + ·) ++ u.results) a.recs = false) : A.Quiet n start c Ps := by
  unfold Asked.Quiet
  intro first ψ hψ b hb hn
  set base := (after (first ++ allOps c)).recs with hbase
  have at0 : after (start.map fun x => (.pad x.2 : Op)) {} = ⟨start.length, 0⟩ := by
    rw [(pads_branches 0 start {} ⟨fun _ => false, fun _ => false, ψ⟩).2]; simp
  rw [Asked.tail, List.append_assoc, ← List.append_assoc (allOps c), branches_append, (pads_branches _ start _ _).1, List.flatMap_cons, List.flatMap_nil,
    List.append_nil, at0, branches_append, List.mem_flatMap] at hb
  obtain ⟨a, ha, hb⟩ := hb
  have simple' : ∀ op ∈ allOps c ++ Ps.map (Op.measure false), plain op = true := fun op hop => by
    rcases List.mem_append.1 hop with hop | hop
    · exact simple op hop
    · obtain ⟨P, -, rfl⟩ := List.mem_map.1 hop; rfl
  obtain ⟨p0, o, p2⟩ := plain_branches A.bits.length simple' ⟨start.length, 0⟩ ⟨record (fun _ => false) 0 (start.map (·.2)), fun _ => false, ψ⟩
  have o := o a (p0 ▸ ha)
  have p1 : (after (allOps c ++ Ps.map (Op.measure false)) ⟨start.length, 0⟩).recs = base + Ps.length := by
    rw [after_append, after_measures, hbase, after_append, show first = start.map fun x => (.pad x.2 : Op) from rfl, at0]
  rw [asking_branches _ _ _ p2, List.mem_singleton] at hb
  subst hb
  obtain ⟨h1, h2⟩ := h ψ hψ a ha hn
  simp only [Asked.fits, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at fits
  obtain ⟨f1, f2⟩ := fits
  intro i
  simp only [o, p1, Bool.false_xor]
  have a1 : lookback (base + Ps.length) ((A.bits.map fun l => l.map (base + Ps.length - ·)).getD i []) a.recs = false := by
    by_cases e : i < A.bits.length
    · have mem : A.bits[i] ∈ A.bits := List.getElem_mem _
      have h : (A.bits.map fun l => l.map (base + Ps.length - ·)).getD i [] = A.bits[i].map (base + Ps.length - ·) := by simp [e]
      rw [h, lookback_xorOf _ fun j hj => by have := f1 _ mem j hj; omega]
      exact h1 _ mem
    · rw [getD_none (by simpa using e)]; rfl
  have a2 : lookback (base + Ps.length) ((A.parts.map fun u => (u.operators.map (base + ·) ++ u.results).map (base + Ps.length - ·)).getD
      (i - A.bits.length) []) a.recs = false := by
    by_cases e : i - A.bits.length < A.parts.length
    · have mem : A.parts[i - A.bits.length] ∈ A.parts := List.getElem_mem _
      obtain ⟨g1, g2⟩ := f2 _ mem
      have h : (A.parts.map fun u => (u.operators.map (base + ·) ++ u.results).map (base + Ps.length - ·)).getD (i - A.bits.length) [] =
        (A.parts[i - A.bits.length].operators.map (base + ·) ++ A.parts[i - A.bits.length].results).map (base + Ps.length - ·) := by simp [e]
      rw [h, lookback_xorOf _ fun j hj => by
        rcases List.mem_append.1 hj with hj | hj
        · obtain ⟨k, hk, rfl⟩ := List.mem_map.1 hj; have := g1 k hk; show base + k ≤ _; omega
        · have := g2 j hj; omega]
      exact h2 _ mem
    · rw [getD_none (by simpa using e)]; rfl
  rw [a1, a2]; simp

/-- **The check for `Asked.Quiet`**, for programs with random results, for all `x` -/
def Asked.known (A : Asked) (start : SignSums) (c : List Step) (Ps : List Product) : Bool :=
  let base := (after ((start.map fun _ => (.pad false : Op)) ++ allOps c)).recs
  let c := allOps c ++ Ps.map (Op.measure false)
  A.bits.all (Back.knows start c) && A.parts.all fun u => Back.knows start c (u.operators.map (base + ·) ++ u.results)

theorem Asked.known_right {A : Asked} {n k : ℕ} {x : List Bool} {start : SignSums} {given : List (List Op)} {circuit : List Noisy} {Ps : List Product}
    {T : List Fault} (table : A.table n (start.at k x) given circuit Ps = some T) {c : List Step} (hc : steps given (clean circuit) = some c)
    (h : A.known start c Ps = true) : A.Quiet n (start.at k x) c Ps := by
  unfold Asked.table at table
  rw [hc, Option.bind_some] at table
  simp only at table
  split_ifs at table with all
  obtain ⟨h1, h2, -, h4, -⟩ := all
  have base : (after (((start.at k x).map fun l => (.pad l.2 : Op)) ++ allOps c)).recs = (after ((start.map fun _ => (.pad false : Op)) ++ allOps c)).recs := by
    rw [after_append, after_append, after_signs]
  have size : (start.at k x).length = start.length := by simp [SignSums.at]
  have body : ∀ op ∈ allOps c ++ Ps.map (Op.measure false), op.isFault = false ∧ op.physical n := fun op hop => h1 op (by
    rw [Asked.tail, ← List.append_assoc]; exact List.mem_append_left _ hop)
  have last : (after (allOps c ++ Ps.map (Op.measure false)) ⟨start.length, 0⟩).recs = (after (((start.at k x).map fun l => (.pad l.2 : Op)) ++ allOps c)).recs + Ps.length := by
    rw [after_append, after_measures, after_append _ (allOps c), (pads_branches 0 (start.at k x) {} ⟨fun _ => false, fun _ => false, fun _ => 0⟩).2]
    simp [size]
  refine Asked.quiet_of h2 h4 fun ψ hψ a ha hn => ?_
  simp only [Asked.known, Bool.and_eq_true, List.all_eq_true] at h
  simp only [Asked.fits, Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h4
  rw [size] at ha
  refine ⟨fun l hl => Back.knows_right (h.1 l hl) (fun o ho => (body o ho).1) (fun o ho => (body o ho).2) (fun m hm => ?_) hψ ha hn,
    fun u hu => Back.knows_right (base ▸ h.2 u hu) (fun o ho => (body o ho).1) (fun o ho => (body o ho).2) (fun m hm => ?_) hψ ha hn⟩
  · rw [last]; have := h4.1 l hl m hm; omega
  · rw [last]
    rcases List.mem_append.1 hm with hm | hm
    · obtain ⟨i, hi, rfl⟩ := List.mem_map.1 hm
      have := (h4.2 u hu).1 i hi; show _ + i < _; omega
    · have := (h4.2 u hu).2 m hm; omega

/-! ## Examples -/
section
private def gate (name : String) : Clifford.Gate := (table.find? (·.name == name)).getD ⟨"", 0, 0, [], [], 0⟩
private def z (q : ℕ) : Op := .measure false [⟨q, false, true⟩]
private def zero (q : ℕ) : Op := .reset ⟨q, false, true⟩
/-- `(|00⟩ + |11⟩)/√2`, both qubits measured: the results 1 and 2.  Number 0 is the constant 0. -/
private def pair : List Op := [zero 0, zero 1, .gate1 (gate "H") 0, .gate2 (gate "CX") 0 1, z 0, z 1]
/-- Each of the two results is random, but they are equal. -/
example : (Back.knows [([], ⟨0, false⟩)] pair [1, 2], Back.knows [([], ⟨0, false⟩)] pair [1], Back.knows [([], ⟨0, false⟩)] pair [2]) = (true, false, false) := by decide +kernel
/-- After `X` they are different, so their comparison has the value 1 and not 0. -/
example : Back.knows [([], ⟨0, false⟩)] [zero 0, zero 1, .gate1 (gate "H") 0, .gate2 (gate "CX") 0 1, .gate1 (gate "X") 1, z 0, z 1] [1, 2] = false := by decide +kernel
/-- `S·S = Z` gives a sign: `|+⟩` becomes `|−⟩`, and `H` makes `|1⟩` of it. -/
example : ([1, 2, 4].map fun k => Back.knows [([], ⟨0, false⟩)] ([zero 0, .gate1 (gate "H") 0] ++ List.replicate k (.gate1 (gate "S") 0) ++ [.gate1 (gate "H") 0, z 0]) [1]) =
    [false, false, true] := by decide +kernel
/-- A block that starts with the value `x` of `Z₀Z₁` keeps it: result 2 is `x`, the value that is known as number 1. -/
example : (Back.knows [([], ⟨0, false⟩), ([⟨0, false, true⟩, ⟨1, false, true⟩], ⟨1, false⟩)] [zero 2, .gate2 (gate "CX") 0 2, .gate2 (gate "CX") 1 2, z 2] [1, 2],
    Back.knows [([], ⟨0, false⟩), ([⟨0, false, true⟩, ⟨1, false, true⟩], ⟨1, false⟩)] [zero 2, .gate2 (gate "CX") 0 2, .gate2 (gate "CX") 1 2, z 2] [2]) = (true, false) := by decide +kernel
end
end LogicalQ.Noise
