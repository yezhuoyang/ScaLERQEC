import LogicalQ.Bridge
import LogicalQ.EachRound
/-!
# Two circuits with the same errors

The operations of a program and those of a circuit in a theorem of LerProof can have other names for the qubits and the results, and another order inside of a time step.
`Follows` says that this changes nothing: an error at one place flips the same as the error at the other place, and it has the same probability.  It can be cut into parts, so for a
memory it is enough to compare one round:

* `Follows.renamed`: only the names are different.
* `Follows.checked`: the kernel goes back through both parts from one state in which every qubit and every result flips a bit of its own.  This is enough for all states.
* `Follows.append`, `Follows.expect`: then both circuits have the same law.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open Curves (rate)
open LerProof (parities)
open LerProof.Track (bitsBefore phasesBefore combine)

/-! ## The order of independent errors does not count -/

/-- One source of errors. -/
noncomputable def Shares.turn (u : ℝ) (r : List (ℕ × ℕ)) (g : ℕ → ℝ) (v : ℕ) : ℝ := (1 - rate r * u) * g v + (r.map fun x => x.2 * u * g (v ^^^ x.1)).sum

theorem Shares.mean_cons (u : ℝ) (r : List (ℕ × ℕ)) (W : Shares) (g : ℕ → ℝ) : Shares.mean u (r :: W) g = Shares.turn u r (W.mean u g) := rfl

theorem Shares.turn_swap (u : ℝ) (r s : List (ℕ × ℕ)) (g : ℕ → ℝ) : Shares.turn u r (Shares.turn u s g) = Shares.turn u s (Shares.turn u r g) := by
  funext v
  have cross : ∀ r s : List (ℕ × ℕ), (r.map fun x => (x.2 : ℝ) * u * (s.map fun y => (y.2 : ℝ) * u * g (v ^^^ x.1 ^^^ y.1)).sum).sum =
      (s.map fun y => (y.2 : ℝ) * u * (r.map fun x => (x.2 : ℝ) * u * g (v ^^^ y.1 ^^^ x.1)).sum).sum := fun r s => by
    induction r with
    | nil => simp
    | cons x r ih =>
      simp only [List.map_cons, List.sum_cons, ih, mul_add, List.sum_map_add]
      rw [← List.sum_map_mul_left]
      congr 1
      refine congrArg _ (List.map_congr_left fun y _ => ?_)
      rw [Nat.xor_assoc, Nat.xor_comm x.1, ← Nat.xor_assoc]; ring
  have split : ∀ (r : List (ℕ × ℕ)) (F G : ℕ → ℝ) (c : ℝ), (r.map fun x => (x.2 : ℝ) * u * (c * F (v ^^^ x.1) + G (v ^^^ x.1))).sum =
      c * (r.map fun x => (x.2 : ℝ) * u * F (v ^^^ x.1)).sum + (r.map fun x => (x.2 : ℝ) * u * G (v ^^^ x.1)).sum := fun r F G c => by
    rw [← List.sum_map_mul_left, ← List.sum_map_add]
    exact congrArg _ (List.map_congr_left fun x _ => by ring)
  simp only [Shares.turn]
  rw [split r g (fun w => (s.map fun y => (y.2 : ℝ) * u * g (w ^^^ y.1)).sum), split s g (fun w => (r.map fun y => (y.2 : ℝ) * u * g (w ^^^ y.1)).sum), cross r s]
  ring

theorem Shares.mean_perm {W W' : Shares} (h : W.Perm W') (u : ℝ) (g : ℕ → ℝ) : W.mean u g = W'.mean u g := by
  induction h with
  | nil => rfl
  | cons r _ ih => rw [mean_cons, mean_cons, ih]
  | swap r s W => rw [mean_cons, mean_cons, mean_cons, mean_cons, turn_swap]
  | trans _ _ h1 h2 => exact h1.trans h2

/-! ## The rows of a part -/

/-- What the errors of these operations flip, and nothing about later ones. -/
def Below.new (R : ℕ → ℕ) (ops : List LerProof.Op) (t : Below) : Shares := (Below.all R ops { t with rows := [] }).rows

theorem Below.rows_new (R : ℕ → ℕ) (ops : List LerProof.Op) (t : Below) : Below.all R ops t = { Below.all R ops { t with rows := [] } with rows := Below.new R ops t ++ t.rows } := by
  induction ops with
  | nil => rfl
  | cons op ops ih =>
    show Below.before R op (Below.all R ops t) = _
    rw [ih]
    cases op <;> rfl

theorem Below.new_append (R : ℕ → ℕ) (a b : List LerProof.Op) (t : Below) : Below.new R (a ++ b) t = Below.new R a (Below.all R b t) ++ Below.new R b t := by
  unfold Below.new
  rw [Below.all_append, Below.rows_new R a]
  have : Below.all R b t = { Below.all R b { t with rows := [] } with rows := Below.new R b t ++ t.rows } := Below.rows_new R b t
  rw [this]; rfl

/-! ## The relation -/

/-- An error on the qubit `q` of the one circuit flips what the same error on the qubit `π q` of the other one flips. -/
def Below.Agree (n : ℕ) (π : ℕ → ℕ) (t t' : Below) : Prop := ∀ q < n, t.x q = t'.x (π q) ∧ t.z q = t'.z (π q)

/-- **`P` and `Q` have the same errors**, where the qubit `q` is `π q`, and the results flip what `R` and `R'` say. -/
def Follows (n : ℕ) (π : ℕ → ℕ) (R R' : ℕ → ℕ) (P Q : List LerProof.Op) : Prop := ∀ t t' : Below, t.Agree n π t' →
  (Below.all R P t).Agree n π (Below.all R' Q t') ∧ (Below.new R P t).Perm (Below.new R' Q t')

section
variable {n : ℕ} {π R R' : ℕ → ℕ}

theorem Follows.nil : Follows n π R R' [] [] := fun _ _ h => ⟨h, .refl _⟩

theorem Follows.append {P P' Q Q' : List LerProof.Op} (h : Follows n π R R' P Q) (h' : Follows n π R R' P' Q') : Follows n π R R' (P ++ P') (Q ++ Q') := fun t t' agree => by
  obtain ⟨a, p⟩ := h' t t' agree
  obtain ⟨a', p'⟩ := h _ _ a
  rw [Below.all_append, Below.all_append, Below.new_append, Below.new_append]
  exact ⟨a', p'.append p⟩

/-- **Then both circuits have the same law**, if the detectors and the observables are named in the same order. -/
theorem Follows.expect {C C' : LerProof.Circuit} (h : Follows n π C.turns C'.turns C.ops C'.ops) (den : C.den = C'.den) (count : C.detectors.length = C'.detectors.length)
    (f : ℕ → ℕ → ℚ) : C.expect f = C'.expect f := by
  have := (h {} {} fun _ _ => ⟨rfl, rfl⟩).2
  have e : ((C.expect f : ℚ) : ℝ) = ((C'.expect f : ℚ) : ℝ) := by
    rw [Below.expect, Below.expect, den, count]
    exact congrFun (Shares.mean_perm this _ _) 0
  exact_mod_cast e

/-! ## Other names -/

/-- Other names for the qubits and for the results. -/
def renamed (π ρ : ℕ → ℕ) : LerProof.Op → LerProof.Op
  | .H q => .H (π q)
  | .S q => .S (π q)
  | .CX a b => .CX (π a) (π b)
  | .CZ a b => .CZ (π a) (π b)
  | .R q => .R (π q)
  | .M q i => .M (π q) (ρ i)
  | .noise l => .noise (l.map fun a => ⟨a.p, a.x.map π, a.z.map π, a.m.map ρ⟩)

/-- The operation is on the first `n` qubits, and about the first `m` results. -/
def withinOp (n m : ℕ) : LerProof.Op → Bool
  | .H q | .S q | .R q => decide (q < n)
  | .CX a b | .CZ a b => decide (a < n) && decide (b < n)
  | .M q i => decide (q < n) && decide (i < m)
  | .noise l => l.all fun a => a.x.all (decide <| · < n) && a.z.all (decide <| · < n) && a.m.all (decide <| · < m)

theorem combine_map {F F' : ℕ → ℕ} {σ : ℕ → ℕ} {n v : ℕ} (h : ∀ q < n, F q = F' (σ q)) {l : List ℕ} (small : l.all (decide <| · < n) = true) : combine F v l = combine F' v (l.map σ) := by
  induction l with
  | nil => rfl
  | cons j l ih =>
    rw [List.all_cons, Bool.and_eq_true, decide_eq_true_eq] at small
    rw [combine, List.map_cons, combine, ih small.2, h j small.1]

/-- **Only the names are different.** -/
theorem Follows.renamed {m : ℕ} {ρ : ℕ → ℕ} {P : List LerProof.Op} (inside : P.all (withinOp n m) = true) (inj : ∀ a < n, ∀ b < n, π a = π b → a = b)
    (results : ∀ i < m, R i = R' (ρ i)) : Follows n π R R' P (P.map (Noise.renamed π ρ)) := by
  induction P with
  | nil => exact .nil
  | cons op P ih =>
    rw [List.all_cons, Bool.and_eq_true] at inside
    refine Follows.append (P := [op]) (Q := [Noise.renamed π ρ op]) (fun t t' h => ?_) (ih inside.2)
    have same {a b : ℕ} (ha : a < n) (hb : b < n) : (π a = π b) = (a = b) := propext ⟨inj a ha b hb, congrArg π⟩
    have hop := inside.1
    cases op with
    | noise l =>
      refine ⟨h, List.Perm.of_eq ?_⟩
      show [l.map _] = [(l.map _).map _]
      rw [List.map_map]
      refine congrArg (fun r => [r]) (List.map_congr_left fun a ha => ?_)
      simp only [withinOp, List.all_eq_true, Bool.and_eq_true] at hop
      have := hop a ha
      refine Prod.ext ?_ rfl
      show LerProof.Track.effect _ _ _ _ = LerProof.Track.effect _ _ _ _
      simp only [LerProof.Track.effect]
      show combine t.x (combine t.z _ _) _ = combine t'.x (combine t'.z _ _) _
      rw [combine_map results (List.all_eq_true.2 this.2), combine_map (fun q hq => (h q hq).2) (List.all_eq_true.2 this.1.2),
        combine_map (fun q hq => (h q hq).1) (List.all_eq_true.2 this.1.1)]
    | _ =>
      refine ⟨fun q hq => ?_, .refl _⟩
      simp only [withinOp, Bool.and_eq_true, decide_eq_true_eq] at hop
      have h := fun q hq => h q hq
      unfold Below.Agree at h
      simp only [Below.all, Below.before, List.foldr_cons, List.foldr_nil, Noise.renamed, bitsBefore, phasesBefore]
      constructor <;> grind

/-! ## By one computation -/

/-- What the errors flip, moved by `φ`. -/
def Below.moved (φ : ℕ → ℕ) (t : Below) : Below := ⟨fun q => φ (t.x q), fun q => φ (t.z q), t.rows.map (·.map fun x => (φ x.1, x.2))⟩

theorem Below.all_moved {φ : ℕ → ℕ} (hφ : Moves φ) (R : ℕ → ℕ) (ops : List LerProof.Op) (t : Below) :
    Below.all (fun i => φ (R i)) ops (t.moved φ) = (Below.all R ops t).moved φ := by
  have zero := hφ.zero
  have some (F : ℕ → ℕ) (v : ℕ) (l : List ℕ) : combine (fun q => φ (F q)) (φ v) l = φ (combine F v l) := by
    induction l with
    | nil => rfl
    | cons j l ih => rw [combine, combine, ih, hφ]
  induction ops with
  | nil => rfl
  | cons op ops ih =>
    show Below.before _ op (Below.all _ ops _) = Below.moved φ (Below.before R op (Below.all R ops t))
    rw [ih]
    unfold Below.before Below.moved
    congr 1
    · funext j; cases op <;> simp only [bitsBefore] <;> (repeat' split) <;> simp only [hφ _ _, zero]
    · funext j; cases op <;> simp only [phasesBefore] <;> (repeat' split) <;> simp only [hφ _ _, zero]
    · cases op with
      | noise l =>
        simp only [List.map_cons, List.map_map]
        refine congrArg (· :: _) (List.map_congr_left fun a _ => Prod.ext ?_ rfl)
        show LerProof.Track.effect _ _ _ a = φ (LerProof.Track.effect _ _ _ a)
        unfold LerProof.Track.effect
        rw [← some, ← some, ← some, zero]
      | _ => rfl

/-- The XOR of `val i` for the bits `i` of `v` below `k`. -/
def xorBits (val : ℕ → ℕ) (k v : ℕ) : ℕ := (List.range k).foldr (fun i w => if v.testBit i then val i ^^^ w else w) 0

theorem xorBits_moves (val : ℕ → ℕ) (k : ℕ) : Moves (xorBits val k) := fun a b => by
  have key (x y : Bool) (v A B : ℕ) : (if (x ^^ y) = true then v ^^^ (A ^^^ B) else A ^^^ B) = (if x = true then v ^^^ A else A) ^^^ if y = true then v ^^^ B else B := by
    refine Nat.eq_of_testBit_eq fun j => ?_
    cases x <;> cases y <;> simp only [Bool.xor_false, Bool.xor_true, Bool.not_true, Bool.not_false, Bool.false_eq_true, if_true, if_false, Nat.testBit_xor] <;>
      cases v.testBit j <;> cases A.testBit j <;> cases B.testBit j <;> rfl
  unfold xorBits
  induction List.range k with
  | nil => exact (Nat.xor_self 0).symm
  | cons i l ih => rw [List.foldr_cons, List.foldr_cons, List.foldr_cons, ih, ← key, Nat.testBit_xor]

theorem xorBits_one (val : ℕ → ℕ) {k i : ℕ} (h : i < k) : xorBits val k (2 ^ i) = val i := by
  unfold xorBits
  have none (l : List ℕ) (h : i ∉ l) : l.foldr (fun j w => if (2 ^ i).testBit j then val j ^^^ w else w) 0 = 0 := by
    induction l with
    | nil => rfl
    | cons j l ih =>
      simp only [List.mem_cons, not_or] at h
      rw [List.foldr_cons, ih h.2, Nat.testBit_two_pow, if_neg (by simpa using h.1)]
  have : ∀ l : List ℕ, l.Nodup → i ∈ l → l.foldr (fun j w => if (2 ^ i).testBit j then val j ^^^ w else w) 0 = val i := by
    intro l nodup mem
    induction l with
    | nil => cases mem
    | cons j l ih =>
      rw [List.nodup_cons] at nodup
      rw [List.foldr_cons, Nat.testBit_two_pow]
      rcases List.mem_cons.1 mem with rfl | mem
      · rw [none _ nodup.1]; simp
      · have : i ≠ j := fun e => nodup.1 (e ▸ mem)
        rw [ih nodup.2 mem, if_neg (by simpa using this)]
  exact this _ List.nodup_range (List.mem_range.2 h)

/-- A state in which each qubit and each result flips a bit of its own. -/
def Below.each : Below := { x := fun q => 2 ^ (3 * q), z := fun q => 2 ^ (3 * q + 1) }
def resultEach (i : ℕ) : ℕ := 2 ^ (3 * i + 2)

/-- **The kernel compares two parts**: from `Below.each`, both flip the same. -/
def alike (n m : ℕ) (P Q : List LerProof.Op) : Bool :=
  let a := Below.all resultEach P .each
  let b := Below.all resultEach Q .each
  P.all (withinOp n m) && Q.all (withinOp n m) && ((List.range n).all fun q => Nat.beq (a.x q) (b.x q) && Nat.beq (a.z q) (b.z q)) && a.rows.isPerm b.rows

theorem renamed_id (P : List LerProof.Op) : P.map (Noise.renamed id id) = P := by
  refine (List.map_congr_left fun op _ => ?_).trans (List.map_id P)
  cases op with
  | noise l =>
    refine congrArg LerProof.Op.noise ((List.map_congr_left fun a _ => ?_).trans (List.map_id l))
    simp
  | _ => rfl

theorem Follows.checked {m : ℕ} {P Q : List LerProof.Op} (h : alike n m P Q = true) (R : ℕ → ℕ) : Follows n id R R P Q := by
  simp only [alike, Bool.and_eq_true, List.all_eq_true, List.mem_range, Nat.beq_eq] at h
  obtain ⟨⟨⟨p, q⟩, same⟩, perm⟩ := h
  intro t t' agree
  let val : ℕ → ℕ := fun i => if i % 3 = 0 then t.x (i / 3) else if i % 3 = 1 then t.z (i / 3) else R (i / 3)
  let φ := xorBits val (3 * (n + m) + 3)
  have hφ : Moves φ := xorBits_moves _ _
  have one : ∀ q < n, φ (2 ^ (3 * q)) = t.x q := fun q hq => by
    rw [show φ (2 ^ (3 * q)) = val (3 * q) from xorBits_one _ (by omega)]
    simp only [val]; rw [if_pos (by omega)]; congr 1; omega
  have two : ∀ q < n, φ (2 ^ (3 * q + 1)) = t.z q := fun q hq => by
    rw [show φ (2 ^ (3 * q + 1)) = val (3 * q + 1) from xorBits_one _ (by omega)]
    simp only [val]; rw [if_neg (by omega), if_pos (by omega)]; congr 1; omega
  have three : ∀ i < m, φ (resultEach i) = R i := fun i hi => by
    rw [show φ (resultEach i) = val (3 * i + 2) from xorBits_one _ (by omega)]
    simp only [val]; rw [if_neg (by omega), if_neg (by omega)]; congr 1; omega
  have left := Follows.renamed (n := n) (π := id) (ρ := id) (R := R) (R' := fun i => φ (resultEach i)) (P := P) (List.all_eq_true.2 p) (fun _ _ _ _ e => e) (fun i hi => (three i hi).symm)
    t (Below.each.moved φ) fun q hq => ⟨(one q hq).symm, (two q hq).symm⟩
  have right := Follows.renamed (n := n) (π := id) (ρ := id) (R := fun i => φ (resultEach i)) (R' := R) (P := Q) (List.all_eq_true.2 q) (fun _ _ _ _ e => e) (fun i hi => three i hi)
    (Below.each.moved φ) t' fun q hq => ⟨(one q hq).trans (agree q hq).1, (two q hq).trans (agree q hq).2⟩
  rw [renamed_id] at left right
  have a := Below.all_moved hφ resultEach P Below.each
  have b := Below.all_moved hφ resultEach Q Below.each
  refine ⟨fun q hq => ?_, ?_⟩
  · have l := left.1 q hq
    have r := right.1 q hq
    rw [a] at l; rw [b] at r
    obtain ⟨s1, s2⟩ := same q hq
    refine ⟨l.1.trans (Eq.trans ?_ r.1), l.2.trans (Eq.trans ?_ r.2)⟩
    · exact congrArg φ s1
    · exact congrArg φ s2
  · have na : Below.new (fun i => φ (resultEach i)) P (Below.each.moved φ) = ((Below.all resultEach P .each).moved φ).rows := by rw [← a]; rfl
    have nb : Below.new (fun i => φ (resultEach i)) Q (Below.each.moved φ) = ((Below.all resultEach Q .each).moved φ).rows := by rw [← b]; rfl
    refine left.2.trans (.trans ?_ right.2)
    rw [na, nb]
    exact (List.isPerm_iff.1 perm).map _

theorem Follows.trans {R'' : ℕ → ℕ} {P Q S : List LerProof.Op} (h : Follows n id R R' P Q) (h' : Follows n π R' R'' Q S) : Follows n π R R'' P S := fun t t' agree => by
  obtain ⟨a, p⟩ := h t t fun _ _ => ⟨rfl, rfl⟩
  obtain ⟨a', p'⟩ := h' t t' agree
  exact ⟨fun q hq => ⟨(a q hq).1.trans (a' q hq).1, (a q hq).2.trans (a' q hq).2⟩, p.trans p'⟩

/-! ## The same at a later place -/

/-- The same operations with results that have other numbers. -/
theorem Below.all_results (R ρ : ℕ → ℕ) (ops : List LerProof.Op) (t : Below) : Below.all R (ops.map (Noise.renamed id ρ)) t = Below.all (fun i => R (ρ i)) ops t := by
  have some (l : List ℕ) : combine R 0 (l.map ρ) = combine (fun i => R (ρ i)) 0 l := by
    induction l with
    | nil => rfl
    | cons j l ih => rw [List.map_cons, combine, combine, ih]
  induction ops with
  | nil => rfl
  | cons op ops ih =>
    show Below.before R _ (Below.all R _ _) = Below.before _ op (Below.all _ ops _)
    rw [ih]
    cases op with
    | noise l =>
      unfold Below.before
      congr 1
      refine congrArg (· :: _) ?_
      show List.map _ (List.map _ l) = _
      rw [List.map_map]
      refine List.map_congr_left fun a _ => Prod.ext ?_ rfl
      show LerProof.Track.effect _ _ _ _ = LerProof.Track.effect _ _ _ _
      simp only [LerProof.Track.effect, some, List.map_id]
    | _ => rfl

theorem Follows.results {ρ ρ' : ℕ → ℕ} {P Q : List LerProof.Op} (h : Follows n π (fun i => R (ρ i)) (fun i => R' (ρ' i)) P Q) :
    Follows n π R R' (P.map (Noise.renamed id ρ)) (Q.map (Noise.renamed id ρ')) := fun t t' agree => by
  have := h t t' agree
  unfold Below.new at this ⊢
  simpa only [Below.all_results] using this
end
end LogicalQ.Noise
