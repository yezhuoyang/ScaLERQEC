import LogicalQ.BridgeLaps
import LerProof.EveryCurve
/-!
# The memory of the rotated surface code: a program and the circuit of the theorems for every distance

`LerProof.memory d r a b` is a circuit for every distance `d`, every number of rounds `r` and every `p = a / b`, and there are theorems about its logical error rate.  Here is when a
program with the lines `first ; repeat r − 1 { round } ; last` has the same law.  One comparison of each part is enough (`Matches`), and then it is true for every `r` and every `p`.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open LerProof (parities)
open LerProof.Memory (Cell datas checksZ checksX corners num result)

deriving instance DecidableEq for LerProof.Op

/-! ## `memory` in parts -/

namespace Surface
variable (d : ℕ)
/-- The numbers of results in one round: `t · (2 d + 1)²` is the first one of round `t`. -/
def lap : ℕ := (2 * d + 1) ^ 2
def gates : List LerProof.Op := LerProof.Memory.step d 1 0 ++ (LerProof.Memory.step d 1 1 ++ (LerProof.Memory.step d 1 2 ++ LerProof.Memory.step d 1 3))
def first : List LerProof.Op := LerProof.Memory.start d 1
def round : List LerProof.Op := gates d ++ LerProof.Memory.between d 1 0
def last : List LerProof.Op := gates d ++ LerProof.Memory.finish d 1 0
/-- The checks `Z`, level by level -/
def cells : List Cell := (List.range (d - 1)).flatMap fun i => (List.range (d / 2 + 1)).map fun j => (2 * (1 + i), 4 * (j + (1 + i + 1) / 2) - 2 * (1 + i))

variable {d}
theorem step_scaled (a s : ℕ) : LerProof.Memory.step d a s = (LerProof.Memory.step d 1 s).map (scaled a) := by
  simp [LerProof.Memory.step, scaled, LerProof.Op.depolarize1, LerProof.Op.depolarize2, List.map_map, Function.comp_def, Nat.mul_comm 5 a]
theorem start_scaled (a : ℕ) : LerProof.Memory.start d a = (first d).map (scaled a) := by
  simp [first, LerProof.Memory.start, scaled, LerProof.Op.flipX, LerProof.Op.flipZ, List.map_map, List.map_flatMap, Function.comp_def, Nat.mul_comm 15 a]
theorem between_scaled (a t : ℕ) : LerProof.Memory.between d a t = (movedBy (t * lap d) (LerProof.Memory.between d 1 0)).map (scaled a) := by
  simp [LerProof.Memory.between, scaled, movedBy, renamed, lap, result, LerProof.Op.flipX, LerProof.Op.flipZ, LerProof.Op.depolarize1, List.map_map, List.map_flatMap, Function.comp_def,
    Nat.mul_comm 15 a, Nat.mul_comm 5 a]
theorem finish_scaled (a t : ℕ) : LerProof.Memory.finish d a t = (movedBy (t * lap d) (LerProof.Memory.finish d 1 0)).map (scaled a) := by
  simp [LerProof.Memory.finish, scaled, movedBy, renamed, lap, result, LerProof.Op.flipX, LerProof.Op.flipZ, List.map_map, List.map_flatMap, Function.comp_def, Nat.mul_comm 15 a]
theorem step_later (j s : ℕ) : movedBy j (LerProof.Memory.step d 1 s) = LerProof.Memory.step d 1 s := by
  simp [LerProof.Memory.step, movedBy, renamed, LerProof.Op.depolarize1, LerProof.Op.depolarize2, List.map_map, Function.comp_def]

theorem rounds_scaled (a : ℕ) : ∀ (k t : ℕ), LerProof.Memory.rounds d a t k =
    (((List.range k).flatMap fun j => movedBy ((t + j) * lap d) (round d)) ++ movedBy ((t + k) * lap d) (last d)).map (scaled a)
  | 0, t => by
    rw [LerProof.Memory.rounds, step_scaled a 0, step_scaled a 1, step_scaled a 2, step_scaled a 3, finish_scaled]
    simp only [List.range_zero, List.flatMap_nil, List.nil_append, last, laterBy_append, step_later, Nat.add_zero, List.map_append, gates, List.append_assoc]
  | k + 1, t => by
    rw [LerProof.Memory.rounds, step_scaled a 0, step_scaled a 1, step_scaled a 2, step_scaled a 3, between_scaled, rounds_scaled a k (t + 1)]
    simp only [List.range_succ_eq_map, List.flatMap_cons, List.flatMap_map, round, laterBy_append, step_later, Nat.add_zero, List.map_append, gates, List.append_assoc, Nat.succ_eq_add_one,
      show ∀ j, t + 1 + j = t + (j + 1) by intro j; omega]

/-- **The circuit in parts**, for `k + 1` rounds -/
theorem memory_ops (k a b : ℕ) : (LerProof.memory d (k + 1) a b).ops =
    (first d ++ (((List.range k).flatMap fun t => movedBy (t * lap d) (round d)) ++ movedBy (k * lap d) (last d))).map (scaled a) := by
  show LerProof.Memory.start d a ++ LerProof.Memory.rounds d a 0 k = _
  rw [start_scaled, rounds_scaled]
  simp only [Nat.zero_add, List.map_append]

/-- **The changes of the checks**, layer by layer -/
theorem memory_detectors (k a b : ℕ) : (LerProof.memory d (k + 1) a b).detectors = ((cells d).map fun c => [num d c]) ++
    (((List.range k).flatMap fun t => (cells d).map fun c => [(t + 1) * lap d + num d c, t * lap d + num d c]) ++
      (cells d).map fun c => (corners d c).map (fun q => k * lap d + num d q) ++ [k * lap d + num d c]) := by
  have all : (LerProof.memory d (k + 1) a b).detectors = (List.range (k + 2)).flatMap fun t => (cells d).map fun c =>
      (if t < k + 1 then [result d t c] else (corners d c).map (result d k)) ++ if 0 < t then [result d (t - 1) c] else [] := by
    show (LerProof.Memory.places d (k + 1)).map _ = _
    rw [LerProof.Memory.places, LerProof.Memory.grid, List.map_flatMap]
    refine List.flatMap_congr fun t _ => ?_
    rw [List.map_flatMap, cells, List.map_flatMap]
    refine List.flatMap_congr fun i _ => ?_
    rw [List.map_map, List.map_map]
    refine List.map_congr_left fun j _ => ?_
    simp only [Function.comp_apply, LerProof.Memory.change, LerProof.Memory.spot, LerProof.Memory.cell, Nat.add_sub_cancel_left, Nat.add_sub_cancel, Nat.add_lt_add_iff_left]
    congr 2
    exact propext ⟨fun h => by omega, fun h => by omega⟩
  rw [all, List.range_succ, List.flatMap_append, List.range_succ_eq_map, List.flatMap_cons, List.flatMap_map, List.append_assoc]
  refine congrArg₂ _ ?_ (congrArg₂ _ (List.flatMap_congr fun t ht => ?_) ?_)
  · simp [result]
  · have := List.mem_range.1 ht
    simp [result, lap, this]
  · simp [result, lap]
theorem memory_observables (k a b : ℕ) : (LerProof.memory d (k + 1) a b).observables = [((datas d).filter fun q => q.1 = 1).map fun q => k * lap d + num d q] := by
  show [LerProof.Memory.logical d (k + 1)] = _
  simp [LerProof.Memory.logical, lap, result]
end Surface

/-! ## When a part of a program is a part of a circuit -/

/-- The part `P` has the errors of `Q`: the qubit `q` is `π q`, and the result `j` is `μ j`, for `m` results. -/
def Same (n m : ℕ) (π μ : ℕ → ℕ) (P Q : List LerProof.Op) : Prop := ∀ R R' : ℕ → ℕ, (∀ j < m, R j = R' (μ j)) → Follows n π R R' P Q
namespace Same
variable {n m : ℕ} {π μ : ℕ → ℕ}
theorem append {P P' Q Q' : List LerProof.Op} (h : Same n m π μ P Q) (h' : Same n m π μ P' Q') : Same n m π μ (P ++ P') (Q ++ Q') := fun R R' r => (h R R' r).append (h' R R' r)
/-- The names of the qubits, as a list -/
def named (cells : List ℕ) (q : ℕ) : ℕ := cells.getD q 0
theorem named_inj {cells : List ℕ} (h : cells.Nodup) : ∀ a < cells.length, ∀ b < cells.length, named cells a = named cells b → a = b := fun a ha b hb e => by
  unfold named at e
  rw [List.getD_eq_getElem?_getD, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem ha, List.getElem?_eq_getElem hb] at e
  exact (List.Nodup.getElem_inj_iff h).1 e

/-- **The kernel compares two parts.**  The first `j` operations are the same with other names.  The others are written with the names of the program, as `T`, and compared by going back. -/
def check (qubits results : List ℕ) (m j : ℕ) (P Q T : List LerProof.Op) : Bool :=
  let new := renamed (named qubits) (named results)
  decide qubits.Nodup && (((P.take j).all (withinOp qubits.length m) && decide ((P.take j).map new = Q.take j)) &&
    (alike qubits.length m (P.drop j) T && decide (T.map new = Q.drop j)))
theorem checked {qubits results : List ℕ} {j : ℕ} {P Q T : List LerProof.Op} (h : check qubits results m j P Q T = true) :
    Same qubits.length m (named qubits) (named results) P Q := by
  simp only [check, Bool.and_eq_true, decide_eq_true_eq] at h
  obtain ⟨nodup, ⟨within, e⟩, like, e'⟩ := h
  have within' : T.all (withinOp qubits.length m) = true := by simp only [alike, Bool.and_eq_true] at like; exact like.1.1.2
  rw [← List.take_append_drop j P, ← List.take_append_drop j Q]
  refine append ?_ ?_
  · rw [← e]; exact fun R R' r => .renamed within (named_inj nodup) r
  · rw [← e']; exact fun R R' r => (Follows.checked like R).trans (.renamed within' (named_inj nodup) r)
end Same

theorem Follows.scaled {n : ℕ} {π R R' : ℕ → ℕ} {P Q : List LerProof.Op} (h : Follows n π R R' P Q) (a : ℕ) : Follows n π R R' (P.map (Noise.scaled a)) (Q.map (Noise.scaled a)) := fun t t' agree => by
  have part : ∀ (R : ℕ → ℕ) (P : List LerProof.Op) (t : Below), Below.all R (P.map (Noise.scaled a)) { t with rows := [] } = { Below.all R P { t with rows := [] } with rows := (Below.new R P t).times a } :=
    fun R P t => Below.scaled R a P { t with rows := [] }
  obtain ⟨h1, h2⟩ := h t t' agree
  have split : ∀ (R : ℕ → ℕ) (P : List LerProof.Op) (t : Below), (Below.all R P t).x = (Below.all R P { t with rows := [] }).x ∧ (Below.all R P t).z = (Below.all R P { t with rows := [] }).z := fun R P t => by
    rw [Below.rows_new R P t]; exact ⟨rfl, rfl⟩
  refine ⟨fun q hq => ?_, ?_⟩
  · have := h1 q hq
    rw [(split R _ t).1, (split R _ t).2, (split R' _ t').1, (split R' _ t').2, part, part]
    rw [(split R _ t).1, (split R _ t).2, (split R' _ t').1, (split R' _ t').2] at this
    exact this
  · show (Below.all R _ { t with rows := [] }).rows.Perm (Below.all R' _ { t' with rows := [] }).rows
    rw [part, part]; exact h2.map _

/-! ## The whole circuit -/

theorem parities_same {α : Type} {m m' : ℕ → Bool} {f f' : α → List ℕ} : ∀ {l : List α}, (∀ x ∈ l, (f x).foldr (fun i b => m i ^^ b) false = (f' x).foldr (fun i b => m' i ^^ b) false) →
    parities m (l.map f) = parities m' (l.map f')
  | [], _ => rfl
  | a :: l, h => by
    rw [List.map_cons, List.map_cons, parities, parities, h a List.mem_cons_self, parities_same fun x hx => h x (List.mem_cons_of_mem _ hx)]
theorem parities_two {m m' : ℕ → Bool} {a a' b b' : List (List ℕ)} (len : a.length = a'.length) (h : parities m a = parities m' a') (h' : parities m b = parities m' b') :
    parities m (a ++ b) = parities m' (a' ++ b') := by rw [LerProof.parities_join, LerProof.parities_join, h, h', len]
theorem parities_rounds {m m' : ℕ → Bool} {f f' : ℕ → List (List ℕ)} : ∀ k, (∀ t < k, (f t).length = (f' t).length ∧ parities m (f t) = parities m' (f' t)) →
    ((List.range k).flatMap f).length = ((List.range k).flatMap f').length ∧ parities m ((List.range k).flatMap f) = parities m' ((List.range k).flatMap f')
  | 0, _ => ⟨rfl, rfl⟩
  | k + 1, h => by
    obtain ⟨len, ih⟩ := parities_rounds k fun t ht => h t (by omega)
    obtain ⟨len', last⟩ := h k (by omega)
    simp only [List.range_succ, List.flatMap_append, List.flatMap_cons, List.flatMap_nil, List.append_nil]
    exact ⟨by rw [List.length_append, List.length_append, len, len'], parities_two len ih last⟩

/-- **What the decoder gets from a memory, and `Z̄`**, as numbers of results: `s` results are before the first round, and each round has `b`.  `cs` are the numbers of the checks `Z` in a round, `ds`
those of the data qubits of each check at the end, and `row` those of the data qubits of `Z̄`. -/
structure ReadsAs where
  b : ℕ
  cs : List ℕ
  ds : List (List ℕ)
  row : List ℕ
namespace ReadsAs
variable (w : ReadsAs) (s k : ℕ)
def bits : List (List ℕ) := (w.cs.map fun m => [s + m]) ++ (((List.range k).flatMap fun t => w.cs.map fun m => [s + t * w.b + m, s + (t + 1) * w.b + m]) ++
  (w.cs.zip w.ds).map fun x => (s + k * w.b + x.1) :: x.2.map (s + k * w.b + ·))
def value : List ℕ := w.row.map (s + k * w.b + ·)
/-- The numbers are numbers of results, and in the other circuit they are those of the same checks and qubits: `d` is the distance. -/
def ok (d e : ℕ) (results : List ℕ) : Bool := decide (results.Nodup ∧ results.length = e ∧ w.b ≤ e ∧ (∀ x ∈ results, x < Surface.lap d) ∧ (∀ x ∈ w.cs, x < w.b) ∧ (∀ l ∈ w.ds, ∀ x ∈ l, x < e) ∧ (∀ x ∈ w.row, x < e) ∧
  w.cs.map (Same.named results) = (Surface.cells d).map (num d) ∧
  ((w.cs.zip w.ds).map fun x => (Same.named results x.1, x.2.map (Same.named results))) = ((Surface.cells d).map fun c => (num d c, (corners d c).map (num d))) ∧
  w.row.map (Same.named results) = ((datas d).filter fun q => q.1 = 1).map (num d))
variable {w s k}

theorem bits_length {d e : ℕ} {results : List ℕ} (h : w.ok d e results = true) (a b : ℕ) : (w.bits s k).length = (LerProof.memory d (k + 1) a b).detectors.length := by
  obtain ⟨-, -, -, -, -, -, -, one, two, -⟩ := of_decide_eq_true h
  have l1 : w.cs.length = (Surface.cells d).length := by have := congrArg List.length one; simpa using this
  have l2 : (w.cs.zip w.ds).length = (Surface.cells d).length := by have := congrArg List.length two; simpa using this
  rw [Surface.memory_detectors, bits]
  simp only [List.length_append, List.length_map, List.length_flatMap, l1, l2, List.map_const']

/-- **If the results are the same, so is what the decoder gets**, and the flip of `Z̄`. -/
theorem seen_same {d e : ℕ} {results : List ℕ} (h : w.ok d e results = true) {m m' : ℕ → Bool}
    (same : ∀ t ≤ k, ∀ j, (j < w.b ∨ (t = k ∧ j < e)) → m (s + t * w.b + j) = m' (t * Surface.lap d + Same.named results j)) (a b : ℕ) :
    parities m (w.bits s k ++ [w.value s k]) = parities m' ((LerProof.memory d (k + 1) a b).detectors ++ (LerProof.memory d (k + 1) a b).observables) := by
  obtain ⟨-, -, le, -, cs, ds, row, one, two, three⟩ := of_decide_eq_true h
  have move {f : ℕ → List ℕ} : (Surface.cells d).map (fun c => f (num d c)) = w.cs.map fun x => f (Same.named results x) := by
    have := congrArg (List.map f) one
    simpa only [List.map_map, Function.comp_def] using this.symm
  have move' {f : ℕ × List ℕ → List ℕ} : (Surface.cells d).map (fun c => f (num d c, (corners d c).map (num d))) = (w.cs.zip w.ds).map fun x => f (Same.named results x.1, x.2.map (Same.named results)) := by
    have := congrArg (List.map f) two
    simpa only [List.map_map, Function.comp_def] using this.symm
  have l1 : w.cs.length = (Surface.cells d).length := by have := congrArg List.length one; simpa using this
  have l2 : (w.cs.zip w.ds).length = (Surface.cells d).length := by have := congrArg List.length two; simpa using this
  have many : ∀ l : List ℕ, (∀ x ∈ l, x < e) → (l.map (s + k * w.b + ·)).foldr (fun i b => m i ^^ b) false = ((l.map (Same.named results)).map (k * Surface.lap d + ·)).foldr (fun i b => m' i ^^ b) false := by
    intro l
    induction l with
    | nil => exact fun _ => rfl
    | cons x l ih =>
      intro hl
      simp only [List.map_cons, List.foldr_cons] at ih ⊢
      rw [ih fun y hy => hl y (List.mem_cons_of_mem _ hy), same k le_rfl x (.inr ⟨rfl, hl x List.mem_cons_self⟩)]
  have end' : ∀ (l : List ℕ) (x : ℕ), (l ++ [x]).foldr (fun i b => m' i ^^ b) false = (m' x ^^ l.foldr (fun i b => m' i ^^ b) false) := by
    intro l x
    induction l with
    | nil => rfl
    | cons y l ih => rw [List.cons_append, List.foldr_cons, ih, List.foldr_cons, Bool.xor_left_comm]
  rw [Surface.memory_detectors, Surface.memory_observables, bits]
  obtain ⟨len, mid⟩ := parities_rounds (m := m) (m' := m') (f := fun t => w.cs.map fun x => [s + t * w.b + x, s + (t + 1) * w.b + x])
    (f' := fun t => (Surface.cells d).map fun c => [(t + 1) * Surface.lap d + num d c, t * Surface.lap d + num d c]) k fun t ht => by
      refine ⟨by simp [l1], ?_⟩
      show parities m (w.cs.map _) = parities m' ((Surface.cells d).map _)
      rw [move (f := fun v => [(t + 1) * Surface.lap d + v, t * Surface.lap d + v])]
      refine parities_same fun x hx => ?_
      simp only [List.foldr_cons, List.foldr_nil, Bool.xor_false]
      rw [same t (by omega) x (.inl (cs x hx)), same (t + 1) (by omega) x (.inl (cs x hx)), Bool.xor_comm]
  refine parities_two ?_ (parities_two (by simp [l1]) ?_ (parities_two len mid ?_)) ?_
  · simp only [List.length_append, len, List.length_map, l1, l2]
  · rw [move (f := fun v => [v])]
    refine parities_same fun x hx => ?_
    have := same 0 (by omega) x (.inl (cs x hx))
    simpa using this
  · rw [show ((Surface.cells d).map fun c => (corners d c).map (fun q => k * Surface.lap d + num d q) ++ [k * Surface.lap d + num d c]) =
      (Surface.cells d).map fun c => (fun v : ℕ × List ℕ => v.2.map (k * Surface.lap d + ·) ++ [k * Surface.lap d + v.1]) (num d c, (corners d c).map (num d)) from
        List.map_congr_left fun c _ => by simp, move' (f := fun v => v.2.map (k * Surface.lap d + ·) ++ [k * Surface.lap d + v.1])]
    refine parities_same fun x hx => ?_
    have hx' := List.of_mem_zip hx
    rw [List.foldr_cons, end', many x.2 (ds x.2 hx'.2), same k le_rfl x.1 (.inl (cs _ hx'.1))]
  · have e : (((datas d).filter fun q => q.1 = 1).map fun q => k * Surface.lap d + num d q) = (w.row.map (Same.named results)).map (k * Surface.lap d + ·) := by rw [three, List.map_map]; rfl
    rw [e]
    simp only [parities, value, many w.row row]
end ReadsAs

/-- **The program has the parts of the memory of distance `d`**, with the noise SD6, where `n` qubits have the places `qubits`, and the results of the last round the places `results`. -/
structure Matches (l : Laps) (names : Terms) (d : ℕ) (w : ReadsAs) (qubits results : List ℕ) : Prop where
  first : Same qubits.length 0 (Same.named qubits) (Same.named results) (l.first.asOps names 15) (Surface.first d)
  round : Same qubits.length w.b (Same.named qubits) (Same.named results) (l.round.asOps names 15) (Surface.round d)
  last : Same qubits.length l.last.size (Same.named qubits) (Same.named results) (l.last.asOps names 15) (Surface.last d)
  sizes : l.first.size = 0 ∧ l.round.size = w.b
  reading : w.ok d l.last.size results = true

theorem Same.later {n m : ℕ} {π μ : ℕ → ℕ} {P Q : List LerProof.Op} (h : Same n m π μ P Q) {R R' : ℕ → ℕ} {i j : ℕ} (r : ∀ x < m, R (i + x) = R' (j + μ x)) :
    Follows n π R R' (movedBy i P) (movedBy j Q) := Follows.results (h _ _ r)

/-- **Then it has the same law**, for every number `k + 1` of rounds and every `p = a / b`. -/
theorem Matches.expect {l : Laps} {names : Terms} {d m α β : ℕ} {w : ReadsAs} {qubits results : List ℕ} (h : Matches l names d w qubits results) (ok : l.can names 15 m α β = true)
    {A : Asked} {s k : ℕ} (bits : A.bits = w.bits s k) (parts : A.parts.map (·.results) = [w.value s k]) (a b : ℕ) (f : ℕ → ℕ → ℚ) :
    (A.circuit names 15 (unroll (l.circuit k)) (l.does k) s a (b * 15)).expect f = (LerProof.memory d (k + 1) a b).expect f := by
  obtain ⟨nodup, len, le, lt, -⟩ := of_decide_eq_true h.reading
  refine Follows.expect (n := qubits.length) (π := Same.named qubits) ?_ (Nat.mul_comm ..) (by show A.bits.length = _; rw [bits]; exact ReadsAs.bits_length h.reading a b) f
  -- what a result flips
  have turns : ∀ t ≤ k, ∀ j, (j < w.b ∨ (t = k ∧ j < l.last.size)) → (A.circuit names 15 (unroll (l.circuit k)) (l.does k) s a (b * 15)).turns (s + t * w.b + j) =
      (LerProof.memory d (k + 1) a b).turns (t * Surface.lap d + Same.named results j) := by
    intro t ht j hj
    have hj' : j < results.length := by omega
    show parities _ (A.bits ++ A.parts.map (·.results)) = parities _ _
    rw [bits, parts]
    refine ReadsAs.seen_same h.reading (fun u hu i hi => ?_) a b
    have hi' : i < results.length := by omega
    refine decide_eq_decide.2 ⟨fun e => ?_, fun e => ?_⟩
    · have : u = t ∧ i = j := by
        rcases Nat.lt_trichotomy u t with h | h | h
        · have : (u + 1) * w.b ≤ t * w.b := Nat.mul_le_mul_right _ h
          rw [Nat.succ_mul] at this; omega
        · subst h; exact ⟨rfl, by omega⟩
        · have : (t + 1) * w.b ≤ u * w.b := Nat.mul_le_mul_right _ h
          rw [Nat.succ_mul] at this; omega
      rw [this.1, this.2]
    · have named_lt : ∀ i < results.length, Same.named results i < Surface.lap d := fun i hi => by
        unfold Same.named; rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hi]; exact lt _ (List.getElem_mem hi)
      have h1 := named_lt i hi'
      have h2 := named_lt j hj'
      have : u = t := by
        rcases Nat.lt_trichotomy u t with h | h | h
        · have : (u + 1) * Surface.lap d ≤ t * Surface.lap d := Nat.mul_le_mul_right _ h
          rw [Nat.succ_mul] at this; omega
        · exact h
        · have : (t + 1) * Surface.lap d ≤ u * Surface.lap d := Nat.mul_le_mul_right _ h
          rw [Nat.succ_mul] at this; omega
      subst this
      rw [Same.named_inj nodup i hi' j hj' (by omega)]
  -- one part after the other
  show Follows _ _ _ _ ((Noise.asOps names 15 (unroll (l.circuit k)) (l.does k) s).map (scaled a)) (LerProof.memory d (k + 1) a b).ops
  rw [Surface.memory_ops, Laps.asOps ok, h.sizes.1, h.sizes.2]
  refine Follows.scaled ?_ a
  refine .append ?_ (.append ?_ ?_)
  · have := h.first.later (R := (A.circuit names 15 (unroll (l.circuit k)) (l.does k) s a (b * 15)).turns) (R' := (LerProof.memory d (k + 1) a b).turns) (i := s) (j := 0) fun x hx => absurd hx (Nat.not_lt_zero x)
    have id : movedBy 0 (Surface.first d) = Surface.first d := by
      have e : (fun x => 0 + x) = (_root_.id : ℕ → ℕ) := funext fun x => Nat.zero_add x
      rw [movedBy, e]; exact renamed_id _
    rwa [id] at this
  · have : ∀ j ≤ k, Follows qubits.length (Same.named qubits) (A.circuit names 15 (unroll (l.circuit k)) (l.does k) s a (b * 15)).turns (LerProof.memory d (k + 1) a b).turns
        ((List.range j).flatMap fun t => movedBy (s + 0 + t * w.b) (l.round.asOps names 15)) ((List.range j).flatMap fun t => movedBy (t * Surface.lap d) (Surface.round d)) := by
      intro j
      induction j with
      | zero => exact fun _ => .nil
      | succ j ih =>
        intro hj
        simp only [List.range_succ, List.flatMap_append, List.flatMap_cons, List.flatMap_nil, List.append_nil]
        exact (ih (by omega)).append (h.round.later fun x hx => turns j (by omega) x (.inl hx))
    exact this k le_rfl
  · exact h.last.later fun x hx => turns k le_rfl x (.inr ⟨rfl, hx⟩)
end LogicalQ.Noise
