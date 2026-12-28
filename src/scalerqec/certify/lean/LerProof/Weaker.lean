import LerProof.Circuit
/-!
# Is this a circuit with weaker noise?

A certificate for one circuit also bounds the logical error rate of all circuits with weaker noise, see `Circuit.Below`.
The function `Op.belowOk` decides whether a given circuit is one of them.  The kernel evaluates it, for one stretch of the
circuit after the other, see `LoadWeaker`.
-/
namespace LerProof
open DecoderProof

def sameNumbers : List Nat → List Nat → Bool
  | [], [] => true
  | a :: l, b :: l' => Nat.beq a b && sameNumbers l l'
  | _, _ => false

theorem sameNumbers_eq {l l' : List Nat} (h : sameNumbers l l' = true) : l = l' := by
  induction l generalizing l' with
  | nil => cases l' with
    | nil => rfl
    | cons => cases h
  | cons a l ih => cases l' with
    | nil => cases h
    | cons b l' =>
      simp only [sameNumbers, Bool.and_eq_true] at h
      rw [Nat.eq_of_beq_eq_true h.1, ih h.2]

/-- The faults are the same, and `p' / v ≤ p / u` holds for their probabilities `p'` and `p`. -/
def Fault.belowOk (u v : Nat) : List Fault → List Fault → Bool
  | [], [] => true
  | ⟨p', x', z', m'⟩ :: l', ⟨p, x, z, m⟩ :: l =>
    Nat.ble (p' * u) (p * v) && (sameNumbers x' x && (sameNumbers z' z && (sameNumbers m' m && Fault.belowOk u v l' l)))
  | _, _ => false

/-- The operation is the same, and its faults satisfy `Fault.belowOk`. -/
def Op.stepOk (u v : Nat) : Op → Op → Bool
  | .noise l', .noise l => Fault.belowOk u v l' l
  | .H q', .H q => Nat.beq q' q
  | .S q', .S q => Nat.beq q' q
  | .R q', .R q => Nat.beq q' q
  | .CX a' b', .CX a b => Nat.beq a' a && Nat.beq b' b
  | .CZ a' b', .CZ a b => Nat.beq a' a && Nat.beq b' b
  | .M q' i', .M q i => Nat.beq q' q && Nat.beq i' i
  | _, _ => false

/-- `Op.stepOk` for all operations. -/
def Op.belowOk (u v : Nat) : List Op → List Op → Bool
  | [], [] => true
  | op' :: ops', op :: ops => Op.stepOk u v op' op && Op.belowOk u v ops' ops
  | _, _ => false

/-- The check can be done in parts. -/
theorem Op.belowOk_append {u v : Nat} {ops' ops more' more : List Op} (h : Op.belowOk u v ops' ops = true)
    (rest : Op.belowOk u v more' more = true) : Op.belowOk u v (ops' ++ more') (ops ++ more) = true := by
  induction ops' generalizing ops with
  | nil => cases ops with
    | nil => exact rest
    | cons => cases h
  | cons op' ops' ih => cases ops with
    | nil => cases h
    | cons op ops =>
      rw [Op.belowOk, Bool.and_eq_true] at h
      rw [List.cons_append, List.cons_append, Op.belowOk, Bool.and_eq_true]
      exact ⟨h.1, ih h.2⟩

/-! ## Common noise

The faults of an operation such as `DEPOLARIZE2` all have the same probability.  In a shorter form the kernel compares it
only once. -/

/-- The same operation in two circuits.  Common noise has a short form, where `p'` belongs to the first circuit and `p` to
the second one. -/
inductive Twin where
  | gate (op : Op)
  | flipX (p' p q : Nat)
  | flipZ (p' p q : Nat)
  | flipM (p' p i : Nat)
  | one (p' p q : Nat)
  | two (p' p a b : Nat)
  | noise (l' l : List Fault)

/-- The operation in the first circuit. -/
noncomputable def Twin.first (t : Twin) : Op :=
  Twin.rec (fun op => op) (fun p' _ q => .flipX p' q) (fun p' _ q => .flipZ p' q) (fun p' _ i => .flipM p' i)
    (fun p' _ q => .depolarize1 p' q) (fun p' _ a b => .depolarize2 p' a b) (fun l' _ => .noise l') t

/-- The operation in the second circuit. -/
noncomputable def Twin.second (t : Twin) : Op :=
  Twin.rec (fun op => op) (fun _ p q => .flipX p q) (fun _ p q => .flipZ p q) (fun _ p i => .flipM p i)
    (fun _ p q => .depolarize1 p q) (fun _ p a b => .depolarize2 p a b) (fun _ l => .noise l) t

/-- This is not noise. -/
noncomputable def Op.isGate (op : Op) : Bool :=
  Op.rec (fun _ => true) (fun _ => true) (fun _ _ => true) (fun _ _ => true) (fun _ => true) (fun _ _ => true)
    (fun _ => false) op

/-- `p' / v ≤ p / u`. -/
def ratioOk (u v p' p : Nat) : Bool := Nat.ble (Nat.mul p' u) (Nat.mul p v)

/-- `Op.stepOk` for the short form. -/
noncomputable def Twin.ok (u v : Nat) (t : Twin) : Bool :=
  Twin.rec Op.isGate (fun p' p _ => ratioOk u v p' p) (fun p' p _ => ratioOk u v p' p) (fun p' p _ => ratioOk u v p' p)
    (fun p' p _ => ratioOk u v p' p) (fun p' p _ _ => ratioOk u v p' p) (Fault.belowOk u v) t

/-- `Op.belowOk` for the short form. -/
noncomputable def Twin.allOk (u v : Nat) (L : List Twin) : Bool :=
  List.rec true (fun t _ rest => Bool.rec false rest (Twin.ok u v t)) L

private theorem sameNumbers_self (l : List Nat) : sameNumbers l l = true := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [sameNumbers, Nat.beq_refl, ih]; rfl

/-- Faults with the same probability. -/
private theorem Fault.belowOk_map {u v p' p : Nat} (h : Nat.ble (p' * u) (p * v) = true)
    (l : List (List Nat × List Nat × List Nat)) :
    Fault.belowOk u v (l.map fun s => ⟨p', s.1, s.2.1, s.2.2⟩) (l.map fun s => ⟨p, s.1, s.2.1, s.2.2⟩) = true := by
  induction l with
  | nil => rfl
  | cons s l ih => simp only [List.map_cons, Fault.belowOk, h, sameNumbers_self, ih, Bool.and_true]

/-- The short form says the same. -/
private theorem Twin.ok_sound {u v : Nat} {t : Twin} (h : t.ok u v = true) : Op.stepOk u v t.first t.second = true := by
  cases t with
  | gate op =>
    cases op with
    | noise l => cases h
    | CX a b => simp only [first, second, Op.stepOk, Nat.beq_refl, Bool.and_true]
    | CZ a b => simp only [first, second, Op.stepOk, Nat.beq_refl, Bool.and_true]
    | M q i => simp only [first, second, Op.stepOk, Nat.beq_refl, Bool.and_true]
    | _ => exact Nat.beq_refl _
  | flipX p' p q => exact Fault.belowOk_map h [([q], [], [])]
  | flipZ p' p q => exact Fault.belowOk_map h [([], [q], [])]
  | flipM p' p i => exact Fault.belowOk_map h [([], [], [i])]
  | one p' p q => exact Fault.belowOk_map h [([q], [], []), ([q], [q], []), ([], [q], [])]
  | two p' p a b => exact Fault.belowOk_map h [([b], [], []), ([b], [b], []), ([], [b], []), ([a], [], []), ([a, b], [], []),
      ([a, b], [b], []), ([a], [b], []), ([a], [a], []), ([a, b], [a], []), ([a, b], [a, b], []), ([a], [a, b], []),
      ([], [a], []), ([b], [a], []), ([b], [a, b], []), ([], [a, b], [])]
  | noise l' l => exact h

/-- A successful check of the short form, for the two lists that it stands for. -/
theorem Twin.allOk_sound {u v : Nat} {L : List Twin} {ops' ops : List Op} (h : Twin.allOk u v L = true)
    (first : L.map Twin.first = ops') (second : L.map Twin.second = ops) : Op.belowOk u v ops' ops = true := by
  subst first second
  induction L with
  | nil => rfl
  | cons t L ih =>
    have h : Bool.rec false (Twin.allOk u v L) (t.ok u v) = true := h
    cases ok : t.ok u v with
    | false => rw [ok] at h; cases h
    | true => rw [ok] at h; rw [List.map_cons, List.map_cons, Op.belowOk, ok_sound ok, ih h]; rfl

/-! ## What a check says -/

private theorem ratio_le {a b den' den p' p : Nat} (hb : 0 < b) (h' : 0 < den') (h₀ : 0 < den)
    (h : p' * (b * den) ≤ p * (a * den')) : (p' : Rat) / den' ≤ (a : Rat) / b * ((p : Rat) / den) := by
  have hb : (0 : Rat) < b := Rat.natCast_pos.2 hb
  have h' : (0 : Rat) < den' := Rat.natCast_pos.2 h'
  have h₀ : (0 : Rat) < den := Rat.natCast_pos.2 h₀
  have h : (p' : Rat) * (b * den) ≤ p * (a * den') := by exact_mod_cast h
  have h₁ : (p' : Rat) / den' * (den' * (b * den)) = p' * (b * den) := by grind
  have h₂ : (a : Rat) / b * ((p : Rat) / den) * (den' * (b * den)) = p * (a * den') := by grind
  exact Rat.le_of_mul_le_mul_right (by rwa [h₁, h₂]) (Rat.mul_pos h' (Rat.mul_pos hb h₀))

private theorem Fault.below_of_ok {a b den' den : Nat} (hb : 0 < b) (h' : 0 < den') (h₀ : 0 < den) {l' l : List Fault}
    (h : Fault.belowOk (b * den) (a * den') l' l = true) : Fault.Below ((a : Rat) / b) den' den l' l := by
  induction l' generalizing l with
  | nil => cases l with
    | nil => exact trivial
    | cons => cases h
  | cons f' l' ih => cases l with
    | nil => cases h
    | cons f l =>
      simp only [Fault.belowOk, Bool.and_eq_true] at h
      obtain ⟨hp, hx, hz, hm, rest⟩ := h
      exact ⟨⟨sameNumbers_eq hx, sameNumbers_eq hz, sameNumbers_eq hm, ratio_le hb h' h₀ (Nat.le_of_ble_eq_true hp)⟩,
        ih rest⟩

private theorem Op.below_of_ok {a b den' den : Nat} (hb : 0 < b) (h' : 0 < den') (h₀ : 0 < den) {ops' ops : List Op}
    (h : Op.belowOk (b * den) (a * den') ops' ops = true) : Op.Below ((a : Rat) / b) den' den ops' ops := by
  induction ops' generalizing ops with
  | nil => cases ops with
    | nil => exact trivial
    | cons => cases h
  | cons op' ops' ih => cases ops with
    | nil => cases h
    | cons op ops =>
      rw [Op.belowOk, Bool.and_eq_true] at h
      obtain ⟨h, rest⟩ := h
      have rest := ih rest
      cases op' <;> cases op <;> first
        | cases h
        | exact ⟨Fault.below_of_ok hb h' h₀ h, rest⟩
        | exact ⟨by rw [Nat.eq_of_beq_eq_true h], rest⟩
        | (simp only [Op.stepOk, Bool.and_eq_true] at h
           exact ⟨by rw [Nat.eq_of_beq_eq_true h.1, Nat.eq_of_beq_eq_true h.2], rest⟩)

/-- What a successful check says. -/
theorem Circuit.below_of_ok {C' C : Circuit} {r : Rat} {a b u v : Nat} (hr : r = (a : Rat) / b) (hb : 0 < b)
    (h' : 0 < C'.den) (h₀ : 0 < C.den) (hu : u = b * C.den) (hv : v = a * C'.den)
    (ops : Op.belowOk u v C'.ops C.ops = true) (detectors : C'.detectors = C.detectors)
    (observables : C'.observables = C.observables) : C'.Below r C := by
  subst hr hu hv
  exact ⟨h', Op.below_of_ok hb h' h₀ ops, detectors, observables⟩

end LerProof
