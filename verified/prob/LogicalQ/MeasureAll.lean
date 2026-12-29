import LogicalQ.SameCircuit
import LogicalQ.Source
/-!
# The program that measures all checks of a code, for every code

    Checks (q : C) : (q : C, s : 𝔹^m)
      ⊨ X̄[k](q) ↦ X̄[k](q), Z̄[k](q) ↦ Z̄[k](q), S[i](q) ↦ (−1)^s[i]
      ≔ s[0] ← measure S[0] ; s[1] ← measure S[1] ; …

`Rows.checking_meets`: this is so for each code whose checks and logical operators commute, and so for the codes of a family for every distance.  `measured_ops`: the operations are these
measurements, one after the other.
-/
set_option linter.dupNamespace false
namespace LogicalQ
variable {n : ℕ}

/-- `s[0] ← measure W[0] ; s[1] ← measure W[1] ; …` -/
def measureAll : List (Word n) → Circuit n
  | [] => .skip
  | w :: W => .seq (.meas w) (measureAll W)

/-- **The program** for the code with these operators -/
def Rows.checking (c : Rows) : Program c.k where
  circuit := measureAll c.S
  inputs := [{ name := "q", qubits := List.finRange c.k, code := some c }]
  outputs := [{ name := "q", qubits := List.finRange c.k, code := some c }, { name := "s", bits := (List.range c.S.length).map fun i => .sum (2 ^ i) }]
/-- **Its specification**, as in the text above -/
def Rows.checked (c : Rows) : List (Term × Term) := (List.range c.X.length).map (fun k => (.xbar (some k) 0, .xbar (some k) 0)) ++
  (List.range c.Z.length).map (fun k => (.zbar (some k) 0, .zbar (some k) 0)) ++ (List.range c.S.length).map fun i => (.check i 0, .sign (.is (.part 1 i)))
/-- All operators are observables, and the checks commute with all of them. -/
structure Rows.Commutes (c : Rows) : Prop where
  good : ∀ w ∈ c.S, w.pauli.good = true
  checks : ∀ w ∈ c.S, ∀ v ∈ c.S ++ (c.X ++ c.Z), w.pauli.comm v.pauli = true

/-- What a course of events of these measurements does: the results are new, and nothing that commutes with all of them is changed. -/
theorem measured_course : ∀ {W : List (Word n)} {s t : Record} {K : Oper n}, Run (measureAll W).prog s t K → (∃ v, t = v ++ s ∧ v.length = W.length) ∧
    ∀ A : Pauli n, (∀ w ∈ W, w.pauli.comm A = true) → A.op * K = K * A.op
  | [], s, t, K, r => by cases r; exact ⟨⟨[], rfl, rfl⟩, fun A _ => by rw [mul_one, one_mul]⟩
  | w :: W, s, t, K, r => by
    cases r with
    | seq a b =>
      cases a with
      | meas v =>
        obtain ⟨⟨u, rfl, l⟩, all⟩ := measured_course b
        refine ⟨⟨u ++ [v], by simp, by simp [l]⟩, fun A h => ?_⟩
        have com := op_comm (p := w.pauli) (q := A)
        rw [if_pos (h w List.mem_cons_self)] at com
        rw [← mul_assoc, all A fun x hx => h x (List.mem_cons_of_mem _ hx), mul_assoc, mul_assoc]
        congr 1
        simp only [mul_smul_comm, smul_mul_assoc, mul_add, add_mul, mul_one, one_mul, com]

/-- **Each result is the value of its check.** -/
theorem measured_value : ∀ {W : List (Word n)} {s t : Record} {K : Oper n}, Run (measureAll W).prog s t K → (∀ w ∈ W, w.pauli.good = true) →
    (∀ w ∈ W, ∀ v ∈ W, w.pauli.comm v.pauli = true) → ∀ (i : ℕ) (h : i < W.length), W[i].pauli.op * K = (if value (2 ^ (s.length + i)) t then -1 else 1 : ℂ) • K
  | [], _, _, _, _, _, _, i, h => absurd h (Nat.not_lt_zero i)
  | w :: W, s, t, K, r, good, comm, i, h => by
    cases r with
    | seq a b =>
      cases a with
      | meas v =>
        cases i with
        | zero =>
          obtain ⟨⟨u, rfl, l⟩, all⟩ := measured_course b
          rw [List.getElem_cons_zero, ← mul_assoc, all w.pauli fun x hx => comm x (List.mem_cons_of_mem _ hx) w List.mem_cons_self, mul_assoc, Nat.add_zero,
            value_early (by rw [List.length_cons]; exact Nat.pow_lt_pow_right (by norm_num) (Nat.lt_succ_self _)), value_top]
          rw [← mul_smul_comm]
          congr 1
          have sq := op_good (good w List.mem_cons_self)
          simp only [mul_smul_comm, mul_add, mul_one, sq]
          cases v <;> simp only [if_true, if_false, Bool.false_eq_true] <;> module
        | succ i =>
          have := measured_value b (fun x hx => good x (List.mem_cons_of_mem _ hx)) (fun x hx y hy => comm x (List.mem_cons_of_mem _ hx) y (List.mem_cons_of_mem _ hy)) i
            (Nat.lt_of_succ_lt_succ h)
          rw [List.length_cons, show s.length + 1 + i = s.length + (i + 1) by omega] at this
          rw [List.getElem_cons_succ, ← mul_assoc, this, smul_mul_assoc]

/-- On all qubits in their order, an operator of the code is itself. -/
theorem Word.placed_all (w : Word n) : w.placed (List.finRange n) = w := by
  have len : (List.finRange n).length = n := List.length_finRange
  have same (v : BitVec n) : bits (Word.placed.spread (List.finRange n) v) = bits v := funext fun q => by
    have := spread_in len (List.nodup_finRange n) v q
    simpa using this
  refine Word.inj ?_
  simp only [Word.pauli, Word.placed, same]

/-- **The program meets its specification**, for every code. -/
theorem Rows.checking_meets {c : Rows} (h : c.Commutes) : c.checking.Meets c.checked := by
  intro r known ψ ins t K run
  obtain rfl : r = [] := List.length_eq_zero_iff.1 known
  have move (v : Word c.k) (m : v ∈ c.S ++ (c.X ++ c.Z)) : v.pauli.op (K ψ) = K (v.pauli.op ψ) :=
    LinearMap.congr_fun ((measured_course run).2 v.pauli fun w hw => h.checks w hw v m) ψ
  have word (row : (c : Rows) → List (Word c.k)) {i : ℕ} (l : i < (row c).length) (p : Port c.k) (code : p.code = some c) (qubits : p.qubits = List.finRange c.k) :
      p.word row i = (row c)[i] := by
    rw [Port.word, code, qubits]
    simp only [List.getD_eq_getElem _ _ l, Word.placed_all]
  have check {i : ℕ} (l : i < c.S.length) : c.S[i].pauli.op ψ = ψ := by
    have := ins (.check i 0) (List.mem_flatMap.2 ⟨(_, 0), List.mem_singleton.2 rfl, List.mem_map.2 ⟨i, List.mem_range.2 l, rfl⟩⟩)
    rwa [Term.op, word Rows.S l _ rfl rfl] at this
  constructor
  · intro s m
    obtain ⟨⟨b, p⟩, m, m'⟩ := List.mem_flatMap.1 m
    have e : (b, p) ∈ [(({ name := "q", qubits := List.finRange c.k, code := some c } : Port c.k), 0),
      ({ name := "s", bits := (List.range c.S.length).map fun i => .sum (2 ^ i) }, 1)] := m
    simp only [List.mem_cons, List.not_mem_nil, or_false, Prod.mk.injEq] at e
    rcases e with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩
    · obtain ⟨i, l, rfl⟩ := List.mem_map.1 m'
      have l := List.mem_range.1 l
      rw [Term.op, word Rows.S l _ rfl rfl, move _ (List.mem_append_left _ (List.getElem_mem l)), check l]
    · exact absurd m' List.not_mem_nil
  · intro f m
    rcases List.mem_append.1 m with m | m
    · rcases List.mem_append.1 m with m | m
      · obtain ⟨i, l, rfl⟩ := List.mem_map.1 m
        have l := List.mem_range.1 l
        simp only [Term.op, Option.getD_some]
        rw [word Rows.X l _ rfl rfl, word Rows.X l _ rfl rfl]
        exact move _ (List.mem_append_right _ (List.mem_append_left _ (List.getElem_mem l)))
      · obtain ⟨i, l, rfl⟩ := List.mem_map.1 m
        have l := List.mem_range.1 l
        simp only [Term.op, Option.getD_some]
        rw [word Rows.Z l _ rfl rfl, word Rows.Z l _ rfl rfl]
        exact move _ (List.mem_append_right _ (List.mem_append_right _ (List.getElem_mem l)))
    · obtain ⟨i, l, rfl⟩ := List.mem_map.1 m
      have l := List.mem_range.1 l
      have bit : (Bit.is (.part 1 i)).at c.checking.outputs t = value (2 ^ i) t := by
        have : (Place.part 1 i).bits c.checking.outputs = [Cond.sum (2 ^ i)] := by
          show (((List.range c.S.length).map fun i => Cond.sum (2 ^ i))[i]?).toList = _
          rw [List.getElem?_map, List.getElem?_range l]; rfl
        rw [Bit.at, this]; simp [Cond.at]
      have value := LinearMap.congr_fun (measured_value run h.good (fun w hw v hv => h.checks w hw v (List.mem_append_left _ hv)) i l) ψ
      rw [List.length_nil, Nat.zero_add] at value
      simp only [Term.op, bit]
      rw [word Rows.S l _ rfl rfl, ← move _ (List.mem_append_left _ (List.getElem_mem l))]
      refine Eq.trans ?_ value.symm
      cases LogicalQ.value (2 ^ i) t <;> simp

/-! ## Its operations -/

/-- **The operations of the program are the measurements of the checks**, one after the other, and nothing else. -/
theorem measured_ops : ∀ {W : List (Word n)}, (∀ w ∈ W, w.factors ≠ [] ∧ w.minus = some false) → ∀ (s : List Result) (k : ℕ),
    ∃ t, (measureAll W).ops s k = some (W.map fun w => .measure false w.factors, t, k + W.length)
  | [], _, s, k => ⟨s, rfl⟩
  | w :: W, h, s, k => by
    obtain ⟨t, e⟩ := measured_ops (W := W) (fun x hx => h x (List.mem_cons_of_mem _ hx)) (.number k :: s) (k + 1)
    obtain ⟨some, sign⟩ := h w List.mem_cons_self
    refine ⟨t, ?_⟩
    have one : (Circuit.meas w).ops s k = Option.some ([.measure false w.factors], .number k :: s, k + 1) := by
      rw [Circuit.ops, if_neg some, sign]; rfl
    have no : prepared (.seq (.meas w) (measureAll W)) = none := by cases W <;> rfl
    have none : (Circuit.seq (.meas w) (measureAll W)).gates = none := rfl
    rw [measureAll, Circuit.ops, no, none]
    simp only [one, Option.bind_some, e, Option.map_some, List.map_cons, List.singleton_append, List.length_cons]
    rw [Nat.add_assoc, Nat.add_comm 1]
end LogicalQ
