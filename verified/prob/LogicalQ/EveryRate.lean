import LogicalQ.DecisionNumbers
/-!
# One table for every value of `p`

The kernel compares the errors of a circuit with a table (`Asked.sameAs`).  What an error flips does not depend on `p`, and how likely it is, is a multiple of `p`.
So the comparison for one value `p = 1/β` is one for every `p ≤ 1/β` (`Asked.sameAs_every`).
-/
set_option linter.dupNamespace false
namespace LerProof
namespace Syndromes

/-- All numbers of a list, `k` times as large -/
def larger (k : Nat) (c : Kind) : Kind := c.map fun a => (a.1 * k, a.2)
/-- The operation, with faults that are `k` times as likely -/
def louder (k : Nat) : Op → Op
  | .noise l => .noise (l.map fun a => { a with p := a.p * k })
  | op => op

section
variable (q : Nat) (R : Nat → Nat) (n : Nat)

theorem put_larger (p e : Nat) (c : Kind) (k : Kind → Bool) : put (p * n) e (larger n c) k = put p e c fun c => k (larger n c) := by
  induction c generalizing k with
  | nil => rfl
  | cons a c ih =>
    show @Bool.rec (fun _ => Bool) (put (p * n) e (larger n c) fun c => k ((a.1 * n, a.2) :: c)) (force (Nat.add (a.1 * n) (p * n)) fun p => k ((p, e) :: larger n c)) (Nat.beq a.2 e) =
      @Bool.rec (fun _ => Bool) (put p e c fun c => k (larger n (a :: c))) (force (Nat.add a.1 p) fun p => k (larger n ((p, e) :: c))) (Nat.beq a.2 e)
    cases Nat.beq a.2 e
    · exact ih _
    · show force _ _ = force _ _
      rw [force_eq, force_eq]
      show k ((a.1 * n + p * n, e) :: larger n c) = k (((a.1 + p) * n, e) :: larger n c)
      rw [Nat.add_mul]

theorem kind_larger (X Z : Nat) (l : List Fault) (k : Kind → Bool) : kind q R X Z (l.map fun a => { a with p := a.p * n }) k = kind q R X Z l fun c => k (larger n c) := by
  induction l generalizing k with
  | nil => rfl
  | cons a l ih =>
    show kind q R X Z (l.map fun a => { a with p := a.p * n }) (fun c => force (effect q R X Z a) fun e => Bool.rec (put (a.p * n) e c k) (k c) (Nat.beq e 0)) =
      kind q R X Z l fun c => force (effect q R X Z a) fun e => Bool.rec (put a.p e c fun c => k (larger n c)) (k (larger n c)) (Nat.beq e 0)
    rw [ih]
    congr 1; funext c
    rw [force_eq, force_eq]
    cases Nat.beq (effect q R X Z a) 0
    · exact put_larger n ..
    · rfl

theorem top_larger (c : Kind) : top (larger n c) = top c := by
  have : ∀ c : Kind, List.rec (motive := fun _ => Nat) 0 (fun a _ ih => Nat.lor a.2 ih) (larger n c) = List.rec (motive := fun _ => Nat) 0 (fun a _ ih => Nat.lor a.2 ih) c := fun c => by
    induction c with
    | nil => rfl
    | cons a c ih => exact congrArg (Nat.lor a.2) ih
  exact congrArg Nat.log2 (this c)

theorem insert_larger (c : Kind) (S : List Kind) (k : List Kind → Bool) : insert top (larger n c) (S.map (larger n)) k = insert top c S fun S => k (S.map (larger n)) := by
  induction S generalizing k with
  | nil => rfl
  | cons d S ih =>
    show @Bool.rec (fun _ => Bool) (insert top (larger n c) (S.map (larger n)) fun S => k (larger n d :: S)) (k (larger n c :: larger n d :: S.map (larger n))) (Nat.ble (top (larger n c)) (top (larger n d))) =
      @Bool.rec (fun _ => Bool) (insert top c S fun S => k ((d :: S).map (larger n))) (k ((c :: d :: S).map (larger n))) (Nat.ble (top c) (top d))
    rw [top_larger, top_larger]
    cases Nat.ble (top c) (top d)
    · exact ih _
    · rfl

theorem before_louder (op : Op) (X Z : Nat) (S : List Kind) (k : Nat → Nat → List Kind → Bool) :
    before q R (louder n op) X Z (S.map (larger n)) k = before q R op X Z S fun X Z S => k X Z (S.map (larger n)) := by
  cases op with
  | noise l =>
    show kind q R X Z (l.map fun a => { a with p := a.p * n }) (fun c => insert top c (S.map (larger n)) fun S => k X Z S) =
      kind q R X Z l fun c => insert top c S fun S => k X Z (S.map (larger n))
    rw [kind_larger]
    congr 1; funext c
    exact insert_larger ..
  | _ => rfl

theorem pass_louder (ops : List Op) (k : Nat → Nat → List Kind → Bool) : pass q R (ops.map (louder n)) k = pass q R ops fun X Z S => k X Z (S.map (larger n)) := by
  induction ops generalizing k with
  | nil => rfl
  | cons op ops ih =>
    show pass q R (ops.map (louder n)) (fun X Z S => before q R (louder n op) X Z S k) = pass q R ops fun X Z S => before q R op X Z S fun X Z S => k X Z (S.map (larger n))
    rw [ih]
    congr 1; funext X Z S
    exact before_louder ..

/-! A pass goes on with one list, whatever comes next. -/

theorem put_is (p e : Nat) (c : Kind) : ∃ c', ∀ k, put p e c k = k c' := by
  induction c with
  | nil => exact ⟨_, fun _ => rfl⟩
  | cons a c ih =>
    obtain ⟨c', ih⟩ := ih
    have step : ∀ k, put p e (a :: c) k = Bool.rec (put p e c fun c => k (a :: c)) (force (Nat.add a.1 p) fun p => k ((p, e) :: c)) (Nat.beq a.2 e) := fun _ => rfl
    cases h : Nat.beq a.2 e
    · exact ⟨a :: c', fun k => by rw [step, h]; exact ih _⟩
    · exact ⟨(Nat.add a.1 p, e) :: c, fun k => by rw [step, h]; exact force_eq ..⟩

theorem kind_is (X Z : Nat) (l : List Fault) : ∃ c, ∀ k, kind q R X Z l k = k c := by
  induction l with
  | nil => exact ⟨_, fun _ => rfl⟩
  | cons a l ih =>
    obtain ⟨c, ih⟩ := ih
    have step : ∀ k, kind q R X Z (a :: l) k = Bool.rec (put a.p (effect q R X Z a) c k) (k c) (Nat.beq (effect q R X Z a) 0) := fun k => by
      show kind q R X Z l (fun c => force (effect q R X Z a) fun e => Bool.rec (put a.p e c k) (k c) (Nat.beq e 0)) = _
      rw [ih, force_eq]
    cases h : Nat.beq (effect q R X Z a) 0
    · obtain ⟨c', is⟩ := put_is a.p (effect q R X Z a) c
      exact ⟨c', fun k => by rw [step, h]; exact is k⟩
    · exact ⟨c, fun k => by rw [step, h]⟩

theorem insert_is (c : Kind) (S : List Kind) : ∃ S', ∀ k, insert top c S k = k S' := by
  induction S with
  | nil => exact ⟨_, fun _ => rfl⟩
  | cons d S ih =>
    obtain ⟨S', ih⟩ := ih
    have step : ∀ k, insert top c (d :: S) k = Bool.rec (insert top c S fun S => k (d :: S)) (k (c :: d :: S)) (Nat.ble (top c) (top d)) := fun _ => rfl
    cases h : Nat.ble (top c) (top d)
    · exact ⟨d :: S', fun k => by rw [step, h]; exact ih _⟩
    · exact ⟨c :: d :: S, fun k => by rw [step, h]⟩

theorem before_is (op : Op) (X Z : Nat) (S : List Kind) : ∃ X' Z' S', ∀ k, before q R op X Z S k = k X' Z' S' := by
  cases h : op with
  | noise l =>
    obtain ⟨c, hc⟩ := kind_is q R X Z l
    obtain ⟨S', hS⟩ := insert_is c S
    exact ⟨X, Z, S', fun k => (hc _).trans (hS _)⟩
  | _ => exact ⟨bits q R X Z op, phases q X Z op, S, fun k => by
      subst h
      exact (force_eq (bits q R X Z _) fun X' => force (phases q X Z _) fun Z' => k X' Z' S).trans (force_eq ..)⟩

theorem pass_is (ops : List Op) : ∃ X Z S, ∀ k, pass q R ops k = k X Z S := by
  induction ops with
  | nil => exact ⟨_, _, _, fun _ => rfl⟩
  | cons op ops ih =>
    obtain ⟨X, Z, S, ih⟩ := ih
    obtain ⟨X', Z', S', is⟩ := before_is q R op X Z S
    exact ⟨X', Z', S', fun k => (ih _).trans (is k)⟩
end
end Syndromes

/-- The circuit with another denominator, and each numerator `a` times as large -/
def Circuit.scaled (C : Circuit) (a d : Nat) : Circuit := { C with den := d, ops := C.ops.map (Syndromes.louder a) }

/-- **Two circuits with the same law have the same law for every `p`.** -/
theorem sameLaw_scaled {C T : Circuit} (h : sameLaw C T = true) (den : C.den = T.den) (a : Nat) {b : Nat} (hb : 0 < b) : sameLaw (C.scaled a b) (T.scaled a b) = true := by
  have e : ∀ (d : Nat) (S : List Syndromes.Kind), Syndromes.times d (S.map (Syndromes.larger a)) = S.map (Syndromes.larger (a * d)) := fun d S => by
    simp only [Syndromes.times, List.map_map]
    refine List.map_congr_left fun c _ => ?_
    simp only [Function.comp_apply, Syndromes.larger, List.map_map]
    refine List.map_congr_left fun x _ => ?_
    simp only [Function.comp_apply, Nat.mul_eq]
    congr 1
    ac_rfl
  simp only [sameLaw, Syndromes.if_true', Syndromes.force_true, Nat.blt_eq] at h ⊢
  obtain ⟨pos, pos', dets, obs, h⟩ := h
  refine ⟨hb, hb, dets, obs, ?_⟩
  show Syndromes.pass (C.detectors.length + C.observables.length) C.turns (C.ops.map (Syndromes.louder a)) (fun _ _ S => Syndromes.pass (C.detectors.length + C.observables.length) T.turns (T.ops.map (Syndromes.louder a)) fun _ _ S' =>
    (Syndromes.times b S).isPerm (Syndromes.times b S')) = true
  rw [Syndromes.pass_louder]
  simp only [Syndromes.pass_louder, e]
  obtain ⟨X, Z, S, first⟩ := Syndromes.pass_is (C.detectors.length + C.observables.length) C.turns C.ops
  obtain ⟨X', Z', S', second⟩ := Syndromes.pass_is (C.detectors.length + C.observables.length) T.turns T.ops
  simp only [Nat.add_eq, first, second] at h ⊢
  have h : (Syndromes.times T.den S).Perm (Syndromes.times C.den S') := List.isPerm_iff.1 h
  refine (List.isPerm_iff (α := Syndromes.Kind)).2 ?_
  rw [den] at h
  have one : Function.Injective fun c : Syndromes.Kind => c.map fun a => (Nat.mul a.1 T.den, a.2) := List.map_injective_iff.2 fun x y e => by
    simp only [Prod.mk.injEq] at e
    exact Prod.ext (Nat.eq_of_mul_eq_mul_right pos' e.1) e.2
  exact ((List.map_perm_map_iff one).1 h).map _
end LerProof

namespace LogicalQ.Noise
open LerProof (Factors.Test Factors.Within sameLaw)

theorem setWeights_every {names : Terms} {L : ℕ} (a : ℕ) {sets : List (ℕ × Rate)} {l : List (ℕ × ℕ)} (h : setWeights names L sets = some l) :
    setWeights names (L * a) sets = some (l.map fun x => (x.1, x.2 * a)) := by
  induction sets generalizing l with
  | nil => simp only [setWeights, Option.some.injEq] at h; subst h; rfl
  | cons s sets ih =>
    simp only [setWeights, Option.bind_eq_some_iff] at h ⊢
    obtain ⟨x, h1, l', h2, h⟩ := h
    split_ifs at h with h0
    simp only [Option.some.injEq] at h; subst h
    have d : x.2.1 ∣ L := Nat.dvd_of_mod_eq_zero h0.2
    refine ⟨x, h1, _, ih h2, ?_⟩
    rw [if_pos ⟨h0.1, Nat.mod_eq_zero_of_dvd (d.mul_right a)⟩]
    simp only [List.map_cons, Nat.mul_assoc, Nat.div_mul_right_comm d]

theorem weights_every {names : Terms} {L m a b β : ℕ} (hab : β * a ≤ b) {T : List Fault} {W : List (ℕ × List (ℕ × ℕ))} (h : weights names L m 1 β T = some W) :
    weights names (L * a) (m * a) a b T = some (W.map fun r => (r.1 * a, r.2.map fun x => (x.1, x.2 * a))) := by
  induction T generalizing W with
  | nil => simp only [weights, Option.some.injEq] at h; subst h; rfl
  | cons r T ih =>
    simp only [weights, Option.bind_eq_some_iff] at h ⊢
    obtain ⟨l, h1, W', h2, h⟩ := h
    split_ifs at h with h0
    simp only [Option.some.injEq] at h; subst h
    obtain ⟨small, pos, most⟩ := h0
    refine ⟨_, setWeights_every a h1, _, ih h2, ?_⟩
    have all : ((l.map fun x => (x.1, x.2 * a)).map (·.2)).sum = (l.map (·.2)).sum * a := by
      rw [List.map_map, ← List.sum_map_mul_right]; rfl
    have most' : (l.map (·.2)).sum * a * a * r.most.2 ≤ r.most.1 * (b * (L * a)) :=
      calc (l.map (·.2)).sum * a * a * r.most.2 = (l.map (·.2)).sum * 1 * r.most.2 * (a * a) := by ring
        _ ≤ r.most.1 * (β * L) * (a * a) := Nat.mul_le_mul_right _ most
        _ = r.most.1 * L * a * (β * a) := by ring
        _ ≤ r.most.1 * L * a * b := Nat.mul_le_mul_left _ hab
        _ = r.most.1 * (b * (L * a)) := by ring
    simp only [all, if_pos (And.intro (Nat.mul_le_mul_right a small) (And.intro pos most')), List.map_cons, Nat.sub_mul]

theorem sharesOf_every {T : List Fault} {N : ℕ} {names : Terms} {L m a b β : ℕ} (ha : 0 < a) (hab : β * a ≤ b) {W : Shares} (h : sharesOf T N names L m 1 β = some W) :
    sharesOf T N names (L * a) (m * a) a b = some (W.map fun r => r.map fun x => (x.1, x.2 * a)) := by
  unfold sharesOf at h ⊢
  split_ifs at h with h0
  obtain ⟨small, hL, hβ, most⟩ := h0
  obtain ⟨W', h1, rfl⟩ := Option.map_eq_some_iff.1 h
  have most' : m * a * a ≤ b * (L * a) :=
    calc m * a * a = m * 1 * (a * a) := by ring
      _ ≤ β * L * (a * a) := Nat.mul_le_mul_right _ most
      _ = L * a * (β * a) := by ring
      _ ≤ L * a * b := Nat.mul_le_mul_left _ hab
      _ = b * (L * a) := by ring
  rw [if_pos ⟨small, Nat.mul_pos hL ha, (Nat.mul_pos hβ ha).trans_le hab, most'⟩, weights_every hab h1]
  simp [List.map_map, Function.comp_def]

/-- **The table for `p = 1/β` is one for every `p = a/b ≤ 1/β`.** -/
theorem Asked.sameAs_every {A : Asked} {n : ℕ} {start : Start} {given : List (List ScalerCore.Clifford.Op)} {circuit : List Noisy} {Ps : List ScalerCore.Clifford.Product} {names : Terms} {L m β : ℕ} {C : LerProof.Circuit}
    (h : A.sameAs n start given circuit Ps names L m 1 β C.den C = true) {a b d : ℕ} (ha : 0 < a) (hab : β * a ≤ b) (hd : 0 < d) :
    A.sameAs n start given circuit Ps names (L * a) (m * a) a b d (C.scaled a d) = true := by
  unfold Asked.sameAs at h ⊢
  cases table : A.table n start given circuit Ps with
  | none => simp [table] at h
  | some T =>
    cases shares : sharesOf T (A.bits.length + A.parts.length) names L m 1 β with
    | none => simp [table, shares] at h
    | some W =>
      simp only [table, shares, sharesOf_every ha hab shares, Option.bind_some, Option.elim_some, Bool.and_eq_true, decide_eq_true_eq] at h ⊢
      refine ⟨h.1, ?_⟩
      have e : asCircuit d A.bits.length A.parts.length (W.map fun r => r.map fun x => (x.1, x.2 * a)) = (asCircuit C.den A.bits.length A.parts.length W).scaled a d := by
        simp [asCircuit, LerProof.Circuit.scaled, LerProof.Syndromes.louder, List.map_map, Function.comp_def]
      rw [e]
      exact LerProof.sameLaw_scaled h.2 rfl a hd
end LogicalQ.Noise
