import LogicalQ.NoiseResults
/-!
# A loop, and each round once

    for t ∈ {0..R − 1} { round }

What an error flips is found by a walk back through the circuit (`goBack`).  In a loop the kernel would walk through every round.  Here it walks through one.

* `Moved φ m`: two places in the circuit, `m` results apart.  What an error flips at the later one is what the same error flips at the earlier one, moved by `φ`.
* `goBack_moved`: a walk back through the same operations keeps this.
* `Loop`: the invariant.  It speaks about **one** round: if the errors after it flip what `φ` says, then the errors before it flip what the invariant says.
* `goBack_rounds`: then this is true for every number of rounds, and a wrong result of round `t` flips what the same result of round 0 flips, moved `t` times.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerCore.Clifford

/-! ## Moving sets of outputs -/

/-- `φ` moves sets of outputs: it respects XOR. -/
def Moves (φ : ℕ → ℕ) : Prop := ∀ a b, φ (a ^^^ b) = φ a ^^^ φ b

theorem Moves.zero {φ : ℕ → ℕ} (h : Moves φ) : φ 0 = 0 := by have := h 0 0; simpa using this
theorem Moves.xorIf {φ : ℕ → ℕ} (h : Moves φ) (b : Bool) (v w : ℕ) : φ (xorIf b v w) = ScalerCore.Clifford.xorIf b (φ v) (φ w) := by
  cases b <;> simp [ScalerCore.Clifford.xorIf, h _ _]
theorem Moves.iterate {φ : ℕ → ℕ} (h : Moves φ) : ∀ t, Moves φ^[t]
  | 0 => fun _ _ => rfl
  | t + 1 => fun a b => by simp only [Function.iterate_succ, Function.comp_apply, h a b, h.iterate t _ _]

/-- The outputs `0, …, D - 1` move up by `k`, and all others stay. -/
def up (k D v : ℕ) : ℕ := (v % 2 ^ D) <<< k % 2 ^ D ^^^ (v >>> D) <<< D

theorem up_moves (k D : ℕ) : Moves (up k D) := fun a b => by
  simp only [up, Nat.xor_mod_two_pow, Nat.shiftLeft_xor_distrib, Nat.shiftRight_xor_distrib]
  ac_rfl

theorem up_detector {k D d : ℕ} (h : d + k < D) : up k D (1 <<< d) = 1 <<< (d + k) := by
  have h1 : 2 ^ d < 2 ^ D := Nat.pow_lt_pow_right (by omega) (by omega)
  have h2 : 2 ^ (d + k) < 2 ^ D := Nat.pow_lt_pow_right (by omega) h
  simp only [up, Nat.shiftLeft_eq, one_mul, Nat.mod_eq_of_lt h1, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt h1, ← pow_add, Nat.mod_eq_of_lt h2,
    Nat.zero_mul, Nat.xor_zero]

theorem up_observable (k D j : ℕ) : up k D (1 <<< (D + j)) = 1 <<< (D + j) := by
  have h : 2 ^ (D + j) % 2 ^ D = 0 := by rw [pow_add, Nat.mul_mod_right]
  have h2 : 2 ^ (D + j) / 2 ^ D = 2 ^ j := by rw [pow_add, Nat.mul_div_cancel_left _ (by positivity)]
  simp only [up, Nat.shiftLeft_eq, one_mul, h, Nat.shiftRight_eq_div_pow, h2, ← pow_add, Nat.zero_mul, Nat.zero_mod, Nat.zero_xor, Nat.add_comm j D]

/-! ## The walk back from a later place -/

/-- `s'` is `s`, but `m` results later: each error flips the same, moved by `φ`.  For the results with the numbers `w, …, v - 1`. -/
structure Moved (φ : ℕ → ℕ) (w v m : ℕ) (s s' : Sens) : Prop where
  x : ∀ q, s'.x.get q = φ (s.x.get q)
  z : ∀ q, s'.z.get q = φ (s.z.get q)
  recs : ∀ i, w ≤ i → i < v → s'.recs.get (i + m) = φ (s.recs.get i)

/-- This operation uses only results with the numbers `w, …, v - 1`. -/
def reads (w v : ℕ) (p : Pos) : Op → Bool
  | .measure .. | .pad _ => decide (w ≤ p.recs ∧ p.recs < v)
  | .feedback a _ => decide (a ≤ p.recs ∧ w ≤ p.recs - a ∧ p.recs - a < v)
  | .detector ks | .observable _ ks _ => ks.all fun a => decide (a ≤ p.recs ∧ w ≤ p.recs - a ∧ p.recs - a < v)
  | _ => true

/-- So do all these operations. -/
def Reads (w v : ℕ) : List Op → Pos → Prop
  | [], _ => True
  | op :: c, p => reads w v p op = true ∧ Reads w v c (op.next p)

/-- The detector of this operation moves up by `k`, and its observable stays. -/
def marks (φ : ℕ → ℕ) (D k : ℕ) (p : Pos) : Op → Prop
  | .detector _ => φ (1 <<< p.dets) = 1 <<< (p.dets + k)
  | .observable j _ _ => φ (1 <<< (D + j)) = 1 <<< (D + j)
  | _ => True

def Marks (φ : ℕ → ℕ) (D k : ℕ) : List Op → Pos → Prop
  | [], _ => True
  | op :: c, p => marks φ D k p op ∧ Marks φ D k c (op.next p)

section
variable {φ : ℕ → ℕ} (hφ : Moves φ) {w v m k D : ℕ} {s s' : Sens}
include hφ

theorem Moved.of (h : Moved φ w v m s s') (P : Product) : s'.of P = φ (s.of P) := by
  induction P with
  | nil => exact hφ.zero.symm
  | cons a P ih => simp only [Sens.of, List.foldr_cons] at ih ⊢; rw [ih, hφ.xorIf, hφ.xorIf, h.x, h.z]

theorem Moved.of₁ (h : Moved φ w v m s s') (q u : ℕ) : s'.of₁ q u = φ (s.of₁ q u) := by
  simp only [Sens.of₁, hφ.xorIf, h.x, h.z, hφ.zero]

theorem Moved.of₂ (h : Moved φ w v m s s') (a b u : ℕ) : s'.of₂ a b u = φ (s.of₂ a b u) := by
  simp only [Sens.of₂, hφ.xorIf, h.x, h.z, hφ.zero]

theorem Moved.anti (h : Moved φ w v m s s') (P : Product) {u u' : ℕ} (hv : u' = φ u) : Moved φ w v m (s.anti P u) (s'.anti P u') := by
  subst hv
  induction P with
  | nil => exact h
  | cons a P ih =>
    simp only [Sens.anti, List.foldr_cons] at ih ⊢
    refine ⟨fun q => ?_, fun q => ?_, ih.recs⟩
    · dsimp only; split_ifs
      · rw [Sets.get_set, Sets.get_set]; split_ifs
        · rw [hφ, ih.x]
        · exact ih.x q
      · exact ih.x q
    · dsimp only; split_ifs
      · rw [Sets.get_set, Sets.get_set]; split_ifs
        · rw [hφ, ih.z]
        · exact ih.z q
      · exact ih.z q

theorem Moved.look (h : Moved φ w v m s s') {n : ℕ} {ks : List ℕ} (hk : ∀ a ∈ ks, a ≤ n ∧ w ≤ n - a ∧ n - a < v) {u u' : ℕ} (hv : u' = φ u) :
    Moved φ w v m (s.look n ks u) (s'.look (n + m) ks u') := by
  subst hv
  refine ⟨h.x, h.z, ?_⟩
  induction ks with
  | nil => exact h.recs
  | cons a ks ih =>
    simp only [List.mem_cons, forall_eq_or_imp] at hk
    have ih := ih hk.2
    simp only [Sens.look, List.foldr_cons] at ih ⊢
    intro i hi hv
    have e : n + m - a = n - a + m := by omega
    rw [Sets.get_set, Sets.get_set, e]
    by_cases c : i = n - a
    · subst c; rw [if_pos rfl, if_pos rfl, hφ, ih _ hi hv]
    · rw [if_neg c, if_neg (by omega), ih _ hi hv]

theorem back_moved {op : Op} {p : Pos} (h : Moved φ w v m s s') (r : reads w v p op = true) (d : marks φ D k p op) :
    Moved φ w v m (back D op p s) (back D op ⟨p.recs + m, p.dets + k⟩ s') := by
  have set (t t' : Sets) (ht : ∀ q, t'.get q = φ (t.get q)) (a : ℕ) {v v' : ℕ} (hv : v' = φ v) (q : ℕ) : (t'.set a v').get q = φ ((t.set a v).get q) := by
    rw [Sets.get_set, Sets.get_set]; split_ifs <;> simp [hv, ht]
  cases op with
  | gate1 g q => exact ⟨set _ _ h.x _ (h.of₁ hφ _ _), set _ _ h.z _ (h.of₁ hφ _ _), h.recs⟩
  | gate2 g a b => exact ⟨set _ _ (set _ _ h.x _ (h.of₂ hφ _ _ _)) _ (h.of₂ hφ _ _ _), set _ _ (set _ _ h.z _ (h.of₂ hφ _ _ _)) _ (h.of₂ hφ _ _ _), h.recs⟩
  | spp d P => exact h.anti hφ P (h.of hφ P)
  | measure neg P => exact h.anti hφ P (h.recs _ (of_decide_eq_true r).1 (of_decide_eq_true r).2)
  | reset a => exact ⟨set _ _ h.x _ hφ.zero.symm, set _ _ h.z _ hφ.zero.symm, h.recs⟩
  | pad v => exact h
  | feedback a P => exact h.look hφ (by simpa [reads] using r) (h.of hφ P)
  | detector ks => exact h.look hφ (by simpa [reads] using r) d.symm
  | observable j ks P => exact (h.look hφ (by simpa [reads] using r) d.symm).anti hφ P d.symm
  | error P => exact h
  | flip => exact h

theorem goBack_moved {c : List Op} : ∀ {p : Pos}, Moved φ w v m s s' → Reads w v c p → Marks φ D k c p →
    (goBack D c ⟨p.recs + m, p.dets + k⟩ s').1 = (goBack D c p s).1.map φ ∧
    Moved φ w v m (goBack D c p s).2 (goBack D c ⟨p.recs + m, p.dets + k⟩ s').2 := by
  induction c with
  | nil => intro p h _ _; exact ⟨rfl, h⟩
  | cons op c ih =>
    intro p h r d
    have next : op.next ⟨p.recs + m, p.dets + k⟩ = ⟨(op.next p).recs + m, (op.next p).dets + k⟩ := by
      cases op <;> simp [Op.next, Nat.add_right_comm]
    obtain ⟨h1, h2⟩ := ih (p := op.next p) h r.2 d.2
    simp only [goBack, next]
    refine ⟨?_, back_moved hφ h2 r.1 d.1⟩
    cases op with
    | measure neg P => simp only [List.map_cons, h1]; rw [h2.recs _ (of_decide_eq_true r.1).1 (of_decide_eq_true r.1).2]
    | _ => exact h1
end

/-! ## One round after the other -/

theorem goBack_append (D : ℕ) (a b : List Op) (p : Pos) (s : Sens) : goBack D (a ++ b) p s =
    ((goBack D a p (goBack D b (after a p) s).2).1 ++ (goBack D b (after a p) s).1, (goBack D a p (goBack D b (after a p) s).2).2) := by
  induction a generalizing p with
  | nil => rfl
  | cons op a ih =>
    have h := ih (op.next p)
    have e : after (op :: a) p = after a (op.next p) := rfl
    rw [e, List.cons_append, goBack, h, goBack]
    cases op <;> rfl

theorem after_moved (c : List Op) (p : Pos) (m k : ℕ) : after c ⟨p.recs + m, p.dets + k⟩ = ⟨(after c p).recs + m, (after c p).dets + k⟩ := by
  induction c generalizing p with
  | nil => rfl
  | cons op c ih =>
    have next : op.next ⟨p.recs + m, p.dets + k⟩ = ⟨(op.next p).recs + m, (op.next p).dets + k⟩ := by
      cases op <;> simp [Op.next, Nat.add_right_comm]
    show after c (op.next _) = _
    rw [next, ih]; rfl

theorem Reads.moved {w v : ℕ} {c : List Op} : ∀ {p : Pos}, Reads w v c p → ∀ m k, Reads (w + m) (v + m) c ⟨p.recs + m, p.dets + k⟩ := by
  induction c with
  | nil => intro p _ m k; trivial
  | cons op c ih =>
    intro p h m k
    have next : op.next ⟨p.recs + m, p.dets + k⟩ = ⟨(op.next p).recs + m, (op.next p).dets + k⟩ := by
      cases op <;> simp [Op.next, Nat.add_right_comm]
    refine ⟨?_, next ▸ ih h.2 m k⟩
    have h1 := h.1
    cases op <;> simp only [reads, List.all_eq_true, decide_eq_true_eq] at h1 ⊢
    · omega
    · omega
    · omega
    · exact fun a ha => by have := h1 a ha; omega
    · exact fun a ha => by have := h1 a ha; omega

theorem Reads.append {w v : ℕ} {a b : List Op} {p : Pos} (h : Reads w v a p) (h' : Reads w v b (after a p)) : Reads w v (a ++ b) p := by
  induction a generalizing p with
  | nil => exact h'
  | cons op a ih => exact ⟨h.1, ih h.2 h'⟩

theorem Reads.less {w v w' v' : ℕ} (hw : w' ≤ w) (hv : v ≤ v') {c : List Op} : ∀ {p : Pos}, Reads w v c p → Reads w' v' c p := by
  induction c with
  | nil => intro p _; trivial
  | cons op c ih =>
    intro p h
    refine ⟨?_, ih h.2⟩
    have h1 := h.1
    cases op <;> simp only [reads, List.all_eq_true, decide_eq_true_eq] at h1 ⊢
    · omega
    · omega
    · omega
    · exact fun a ha => by have := h1 a ha; omega
    · exact fun a ha => by have := h1 a ha; omega

/-- Nothing changes for the results before those that are used. -/
theorem goBack_below {D w v : ℕ} {s : Sens} {c : List Op} : ∀ {p : Pos}, Reads w v c p → ∀ i < w, (goBack D c p s).2.recs.get i = s.recs.get i := by
  have anti (P : Product) (v : ℕ) (s : Sens) : (s.anti P v).recs = s.recs := by
    induction P with
    | nil => rfl
    | cons a P ih => simpa only [Sens.anti, List.foldr_cons] using ih
  have look (ks : List ℕ) (n u : ℕ) (s : Sens) (h : ∀ a ∈ ks, a ≤ n ∧ w ≤ n - a ∧ n - a < v) (i : ℕ) (hi : i < w) : (s.look n ks u).recs.get i = s.recs.get i := by
    induction ks with
    | nil => rfl
    | cons a ks ih =>
      simp only [List.mem_cons, forall_eq_or_imp] at h
      have ih := ih h.2
      simp only [Sens.look, List.foldr_cons] at ih ⊢
      rw [Sets.get_set, if_neg (by omega), ih]
  induction c with
  | nil => intro p _ i _; rfl
  | cons op c ih =>
    intro p h i hi
    have ih := ih h.2 i hi
    have h1 := h.1
    rw [← ih]
    show (back D op p (goBack D c (op.next p) s).2).recs.get i = _
    cases op with
    | gate1 | gate2 | reset | pad | error | flip => rfl
    | spp d P => exact congrArg (·.get i) (anti _ _ _)
    | measure neg P => exact congrArg (·.get i) (anti _ _ _)
    | feedback a P => exact look _ _ _ _ (by simpa [reads] using h1) i hi
    | detector ks => exact look _ _ _ _ (by simpa [reads] using h1) i hi
    | observable j ks P => exact (congrArg (·.get i) (anti _ _ _)).trans (look _ _ _ _ (by simpa [reads] using h1) i hi)

/-- **The invariant of a loop**, about one round `c` that begins at `p`.  `start` says what the errors before the round flip, and `next` the same for those
after it.  If the round is passed backward from `next`, one comes to `start`.  And `next` is `start`, moved by `φ` and by the `m` results of the round. -/
structure Loop (φ : ℕ → ℕ) (D w m k : ℕ) (c : List Op) (p : Pos) (start next : Sens) : Prop where
  size : after c p = ⟨p.recs + m, p.dets + k⟩
  reads : Reads w (p.recs + m) c p
  moved : Moved φ w p.recs m start next
  back : Moved id w p.recs 0 (goBack D c p next).2 start

/-- `n` rounds. -/
def rounds (c : List Op) (n : ℕ) : List Op := (List.replicate n c).flatten

theorem Loop.reads_rounds {φ : ℕ → ℕ} {D w m k : ℕ} {c : List Op} {p : Pos} {start next : Sens} (L : Loop φ D w m k c p start next) :
    ∀ n t, Reads (w + t * m) (p.recs + (t + n) * m) (rounds c n) ⟨p.recs + t * m, p.dets + t * k⟩
  | 0, _ => trivial
  | n + 1, t => by
    rw [rounds, List.replicate_succ, List.flatten_cons]
    refine ((L.reads.moved (t * m) (t * k)).less le_rfl (by nlinarith)).append ?_
    rw [after_moved, L.size]
    have := L.reads_rounds n (t + 1)
    rw [show p.recs + m + t * m = p.recs + (t + 1) * m by ring, show p.dets + k + t * k = p.dets + (t + 1) * k by ring]
    exact this.less (by nlinarith) (by rw [show t + 1 + n = t + (n + 1) by omega])

/-- If the errors before round `t + 1` flip what those before round 0 do, moved `t + 1` times, then the errors after round `t` flip what those after round 0
do, moved `t` times. -/
theorem Loop.moved_here {φ : ℕ → ℕ} {D w m k : ℕ} {c : List Op} {p : Pos} {start next : Sens} (L : Loop φ D w m k c p start next) {t : ℕ} {s : Sens}
    (h : Moved φ^[t + 1] w p.recs ((t + 1) * m) start s) (old : ∀ i, w ≤ i → i < w + m → s.recs.get (i + t * m) = φ^[t] (next.recs.get i)) :
    Moved φ^[t] w (p.recs + m) (t * m) next s := by
  refine ⟨fun q => ?_, fun q => ?_, fun i hi hv => ?_⟩
  · rw [h.x, L.moved.x, Function.iterate_succ_apply]
  · rw [h.z, L.moved.z, Function.iterate_succ_apply]
  · by_cases c1 : i < w + m
    · exact old i hi c1
    · obtain ⟨j, rfl⟩ := Nat.exists_eq_add_of_le (show m ≤ i by omega)
      have := h.recs j (by omega) (by omega)
      rw [show m + j + t * m = j + (t + 1) * m by ring, this, Function.iterate_succ_apply, Nat.add_comm m j, L.moved.recs j (by omega) (by omega)]

/-- **H-for, for the errors**: what is true for one round is true for every number `n` of rounds.  `s` says what the errors after the last round flip. -/
theorem Loop.rounds {φ : ℕ → ℕ} (hφ : Moves φ) {D w m k : ℕ} {c : List Op} {p : Pos} {start next : Sens} (L : Loop φ D w m k c p start next) {s : Sens} :
    ∀ n t, (∀ u < t + n, Marks φ^[u] D (u * k) c p) → Moved φ^[t + n] w p.recs ((t + n) * m) start s →
      (∀ u, t ≤ u → u < t + n → ∀ i, w ≤ i → i < w + m → s.recs.get (i + u * m) = φ^[u] (next.recs.get i)) →
      (goBack D (Noise.rounds c n) ⟨p.recs + t * m, p.dets + t * k⟩ s).1 = (List.range' t n).flatMap (fun u => (goBack D c p next).1.map φ^[u]) ∧
      Moved φ^[t] w p.recs (t * m) start (goBack D (Noise.rounds c n) ⟨p.recs + t * m, p.dets + t * k⟩ s).2 := by
  intro n
  induction n with
  | zero => intro t _ h _; exact ⟨rfl, h⟩
  | succ n ih =>
    intro t d h old
    have e1 : p.recs + m + t * m = p.recs + (t + 1) * m := by ring
    have e2 : p.dets + k + t * k = p.dets + (t + 1) * k := by ring
    obtain ⟨r1, r2⟩ := ih (t + 1) (fun u hu => d u (by omega)) (by rw [show t + 1 + n = t + (n + 1) by omega]; exact h)
      fun u h1 h2 => old u (by omega) (by omega)
    have split : goBack D (Noise.rounds c (n + 1)) ⟨p.recs + t * m, p.dets + t * k⟩ s = _ := goBack_append D c (Noise.rounds c n) _ s
    rw [after_moved, L.size] at split
    simp only [e1, e2] at split
    rw [split]
    set s' := (goBack D (Noise.rounds c n) ⟨p.recs + (t + 1) * m, p.dets + (t + 1) * k⟩ s) with hs
    -- after the round, everything is that of round 0, moved `t` times
    have here : Moved φ^[t] w (p.recs + m) (t * m) next s'.2 := L.moved_here r2 fun i hi c1 => by
      rw [hs, goBack_below (L.reads_rounds n (t + 1)) _ (by nlinarith), old t le_rfl (by omega) i hi c1]
    obtain ⟨g1, g2⟩ := goBack_moved (hφ.iterate t) here L.reads (d t (by omega))
    refine ⟨?_, ⟨fun q => ?_, fun q => ?_, fun i hi hv => ?_⟩⟩
    · rw [List.range'_succ, List.flatMap_cons, ← r1, ← g1]
    · rw [g2.x, L.back.x]; rfl
    · rw [g2.z, L.back.z]; rfl
    · rw [g2.recs i hi (by omega)]; exact congrArg _ (L.back.recs i hi hv).symm
end LogicalQ.Noise
