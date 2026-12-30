import LerProof.Syndromes
/-!
# The exact sum over all syndromes: the noise as a list of faults

`mean den S g v` is the expected value of `g` after the noisy operations `S`, if `v` is flipped before.  The operations commute, because a fault
flips the same whatever else happens.  So they can be sorted.  `pass_sound` says that the list of the program is the noise of the circuit.
-/
namespace LerProof.Syndromes
open DecoderProof

/-- The expected value of `g` after an operation that flips at most one of the sets in `c`. -/
def after (den : Nat) (c : Kind) (g : Nat → Rat) (v : Nat) : Rat := g v + rsum c fun a => (a.1 : Rat) / den * (g (v ^^^ a.2) - g v)

/-- The expected value of `g` after all operations. -/
def mean (den : Nat) : List Kind → (Nat → Rat) → Nat → Rat
  | [], g => g
  | c :: S, g => after den c (mean den S g)

private theorem swap (a b c : Nat) : a ^^^ b ^^^ c = a ^^^ c ^^^ b := by rw [Nat.xor_assoc, Nat.xor_comm b, ← Nat.xor_assoc]

theorem rsum_sub' {α : Type} (l : List α) (f g : α → Rat) : rsum l (fun a => f a - g a) = rsum l f - rsum l g := by
  induction l with
  | nil => exact (Rat.sub_self).symm
  | cons a l ih => simp only [rsum_cons, ih]; grind

/-- Two operations commute. -/
theorem after_comm (den : Nat) (c d : Kind) (g : Nat → Rat) : after den c (after den d g) = after den d (after den c g) := by
  funext v
  have open_ (c d : Kind) : after den c (after den d g) v = g v + rsum c (fun a => (a.1 : Rat) / den * (g (v ^^^ a.2) - g v))
      + rsum d (fun b => (b.1 : Rat) / den * (g (v ^^^ b.2) - g v))
      + rsum c fun a => rsum d fun b => (a.1 : Rat) / den * ((b.1 : Rat) / den * (g (v ^^^ a.2 ^^^ b.2) - g (v ^^^ a.2) - g (v ^^^ b.2) + g v)) := by
    have inner (a : Nat × Nat) : (a.1 : Rat) / den * (after den d g (v ^^^ a.2) - after den d g v) =
        (a.1 : Rat) / den * (g (v ^^^ a.2) - g v) +
          rsum d fun b => (a.1 : Rat) / den * ((b.1 : Rat) / den * (g (v ^^^ a.2 ^^^ b.2) - g (v ^^^ a.2) - g (v ^^^ b.2) + g v)) := by
      rw [rsum_mul, rsum_congr (g := fun b => (b.1 : Rat) / den * (g (v ^^^ a.2 ^^^ b.2) - g (v ^^^ a.2)) - (b.1 : Rat) / den * (g (v ^^^ b.2) - g v))
        fun b _ => by grind, rsum_sub']
      simp only [after]; grind
    rw [after, rsum_congr fun a _ => inner a, rsum_add]
    simp only [after]; grind
  rw [open_ c d, open_ d c, rsum_comm c d]
  have : (rsum d fun b => rsum c fun a => (a.1 : Rat) / den * ((b.1 : Rat) / den * (g (v ^^^ a.2 ^^^ b.2) - g (v ^^^ a.2) - g (v ^^^ b.2) + g v)))
      = rsum d fun a => rsum c fun b => (a.1 : Rat) / den * ((b.1 : Rat) / den * (g (v ^^^ a.2 ^^^ b.2) - g (v ^^^ a.2) - g (v ^^^ b.2) + g v)) :=
    rsum_congr fun b _ => rsum_congr fun a _ => by rw [swap]; grind
  rw [this]; grind

/-- The order of the operations does not matter. -/
theorem mean_perm (den : Nat) {S S' : List Kind} (h : S.Perm S') (g : Nat → Rat) : mean den S g = mean den S' g := by
  induction h with
  | nil => rfl
  | cons c _ ih => rw [mean, mean, ih]
  | swap c d S => exact after_comm ..
  | trans _ _ h₁ h₂ => exact h₁.trans h₂

/-- The first operation can be the last one. -/
theorem mean_last (den : Nat) (c : Kind) (S : List Kind) (g : Nat → Rat) : mean den (c :: S) g = mean den S (after den c g) := by
  induction S with
  | nil => rfl
  | cons d S ih => rw [mean, mean, after_comm, ← mean, ih]; rfl

theorem after_one (den : Nat) (c : Kind) : after den c (fun _ => 1) = fun _ => 1 := by
  funext v
  rw [after, rsum_congr (g := fun _ => 0) fun a _ => by grind, rsum_zero]; grind

/-- What always happens has the probability one. -/
theorem mean_one (den : Nat) (S : List Kind) : mean den S (fun _ => 1) = fun _ => 1 := by
  induction S with
  | nil => rfl
  | cons c S ih => rw [mean, ih, after_one]

theorem mean_minus (den : Nat) (S : List Kind) (g : Nat → Rat) : mean den S (fun v => 1 - g v) = fun v => 1 - mean den S g v := by
  induction S with
  | nil => rfl
  | cons c S ih =>
    rw [mean, ih]; funext v
    simp only [mean, after]
    rw [rsum_congr (g := fun a => -1 * ((a.1 : Rat) / den * (mean den S g (v ^^^ a.2) - mean den S g v))) fun a _ => by grind, rsum_mul]; grind

/-! ## What the program does -/

/-- The kernel computes a number first. -/
theorem force_true {n : Nat} {f : Nat → Bool} : force n f = true ↔ f n = true := by rw [force_eq]

theorem if_true' {c a : Bool} : @Bool.rec (fun _ => Bool) false a c = true ↔ c = true ∧ a = true := by cases c <;> simp

/-- The bare recursor is an `if`. -/
theorem sel_rec {α : Type} (c : Bool) (a b : α) : @Bool.rec (fun _ => α) b a c = if c = true then a else b := by cases c <;> rfl

theorem insert_sound {α : Type} (key : α → Nat) (c : α) (S : List α) {k : List α → Bool} (h : insert key c S k = true) :
    ∃ S', S'.Perm (c :: S) ∧ k S' = true := by
  induction S generalizing k with
  | nil => exact ⟨_, .refl _, h⟩
  | cons d S ih =>
    change @Bool.rec (fun _ => Bool) (insert key c S fun S => k (d :: S)) (k (c :: d :: S)) (Nat.ble (key c) (key d)) = true at h
    rw [sel_rec] at h
    split at h
    · exact ⟨_, .refl _, h⟩
    · obtain ⟨S', perm, h⟩ := ih h
      exact ⟨_, (perm.cons d).trans (.swap c d S), h⟩

section
variable {q : Nat} {R : Nat → Nat}

/-- The lanes after a set was added to that of qubit `i`. -/
theorem lane_mix (X i : Nat) {v : Nat} (hv : v < 2 ^ q) (j : Nat) : lane q (mix q X i v) j = if j = i then lane q X i ^^^ v else lane q X j := by
  show lane q (X ^^^ v <<< (q * i)) j = _
  rw [Sweep.lane_xor, lane_single hv]
  split
  · next h => rw [h]
  · exact Nat.xor_zero _

private theorem xor_lt {x y : Nat} (hx : x < 2 ^ q) (hy : y < 2 ^ q) : x ^^^ y < 2 ^ q := Nat.xor_lt_two_pow hx hy

theorem lane_bits (small : ∀ i, R i < 2 ^ q) (X Z : Nat) (op : Op) (j : Nat) :
    lane q (bits q R X Z op) j = Track.bitsBefore (lane q X) (lane q Z) R op j := by
  have lt := lane_lt q
  cases op with
  | H i =>
    rw [bits, show ∀ a b, Nat.xor a b = a ^^^ b from fun _ _ => rfl, lane_mix _ _ (xor_lt (lt _ _) (lt _ _))]; simp only [Track.bitsBefore]
    split
    · next h => rw [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
    · rfl
  | S i => rw [bits, lane_mix _ _ (lt _ _)]; simp only [Track.bitsBefore]
  | CX a b => rw [bits, lane_mix _ _ (lt _ _)]; simp only [Track.bitsBefore]
  | CZ a b =>
    rw [bits]
    by_cases e : a = b
    · subst e; rw [Nat.beq_refl, cond_true, lane_mix _ _ (lt _ _)]; simp only [Track.bitsBefore]; split <;> rfl
    · rw [show Nat.beq a b = false from Bool.eq_false_iff.2 fun h => e (Nat.eq_of_beq_eq_true h), cond_false, lane_mix _ _ (lt _ _), lane_mix _ _ (lt _ _), lane_mix _ _ (lt _ _)]
      simp only [Track.bitsBefore]
      by_cases h₁ : j = a
      · subst h₁; rw [if_neg e, if_pos rfl, if_pos rfl]
      · by_cases h₂ : j = b
        · subst h₂; rw [if_pos rfl, if_neg h₁, if_neg h₁, if_pos rfl]
        · rw [if_neg h₂, if_neg h₁, if_neg h₁, if_neg h₂]
  | R i =>
    rw [bits, lane_mix _ _ (lt _ _)]; simp only [Track.bitsBefore]
    split
    · exact Nat.xor_self _
    · rfl
  | M i r => rw [bits, lane_mix _ _ (small r)]; simp only [Track.bitsBefore]
  | noise l => rfl

theorem lane_phases (X Z : Nat) (op : Op) (j : Nat) : lane q (phases q X Z op) j = Track.phasesBefore (lane q X) (lane q Z) op j := by
  have lt := lane_lt q
  cases op with
  | H i =>
    rw [phases, show ∀ a b, Nat.xor a b = a ^^^ b from fun _ _ => rfl, lane_mix _ _ (xor_lt (lt _ _) (lt _ _))]; simp only [Track.phasesBefore]
    split
    · next h => rw [Nat.xor_comm (lane q X i), ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
    · rfl
  | CX a b => rw [phases, lane_mix _ _ (lt _ _)]; simp only [Track.phasesBefore]
  | R i =>
    rw [phases, lane_mix _ _ (lt _ _)]; simp only [Track.phasesBefore]
    split
    · exact Nat.xor_self _
    · rfl
  | _ => rfl

private theorem part_add (p q den : Nat) : ((p + q : Nat) : Rat) / den = (p : Rat) / den + (q : Rat) / den := by rw [Rat.natCast_add]; grind

theorem put_sound (p e : Nat) (c : Kind) {k : Kind → Bool} (h : put p e c k = true) :
    ∃ c', (∀ den g, after den c' g = after den ((p, e) :: c) g) ∧ k c' = true := by
  induction c generalizing k with
  | nil => exact ⟨_, fun _ _ => rfl, h⟩
  | cons a c ih =>
    change @Bool.rec (fun _ => Bool) (put p e c fun c => k (a :: c)) (force (Nat.add a.1 p) fun p => k ((p, e) :: c)) (Nat.beq a.2 e) = true at h
    rw [sel_rec] at h
    split at h
    · next same =>
      have same : a.2 = e := Nat.eq_of_beq_eq_true same
      refine ⟨_, fun den g => ?_, force_true.1 h⟩
      funext v; simp only [after, rsum_cons, same, Nat.add_eq, part_add]; grind
    · obtain ⟨c', same, h⟩ := ih h
      refine ⟨_, fun den g => ?_, h⟩
      funext v; have := congrFun (same den g) v; simp only [after, rsum_cons] at this ⊢; grind

/-- The list of an operation is its faults. -/
theorem kind_sound (X Z : Nat) (l : List Fault) {k : Kind → Bool} (h : kind q R X Z l k = true) :
    ∃ c, (∀ den g v, after den c g v = g v + rsum l fun a => (a.p : Rat) / den * (g (v ^^^ effect q R X Z a) - g v)) ∧ k c = true := by
  induction l generalizing k with
  | nil => exact ⟨[], fun _ _ _ => rfl, h⟩
  | cons a l ih =>
    obtain ⟨c, same, h⟩ := ih h
    rw [force_true, sel_rec] at h
    split at h
    · next zero =>
      refine ⟨c, fun den g v => ?_, h⟩
      rw [same, rsum_cons, Nat.eq_of_beq_eq_true zero, Nat.xor_zero]; grind
    · obtain ⟨c', same', h⟩ := put_sound _ _ _ h
      refine ⟨c', fun den g v => ?_, h⟩
      have := same den g v
      rw [same']; simp only [after, rsum_cons] at this ⊢; grind

/-- One operation with noise as a sum over its faults. -/
theorem oneOf_sum (den : Nat) (f : PauliFrame → Rat) (s : PauliFrame) (l : List Fault) (rest : Rat) :
    oneOf den f s l rest = rest * f s + rsum l fun a => (a.p : Rat) / den * (f (s.hit a) - f s) := by
  induction l generalizing rest with
  | nil => rw [oneOf, rsum_nil, Rat.add_zero]
  | cons a l ih => rw [oneOf, ih, rsum_cons]; grind

/-- What is known after the pass went through the operations `ops`. -/
structure Seen (view : (Nat → Bool) → Nat) (q : Nat) (R : Nat → Nat) (ops : List Op) (X Z : Nat) (S : List Kind) : Prop where
  tracks : Track.Tracks (fun s => view (Sweep.finish ops s).m) (lane q X) (lane q Z) R
  law : ∀ den g s, outcome den (fun s => g (view s.m)) ops s = mean den S g (view (Sweep.finish ops s).m)

/-- **The list of the program is the noise of the circuit.** -/
theorem pass_sound {view : (Nat → Bool) → Nat} (views : Track.Views R view) (small : ∀ i, R i < 2 ^ q) (ops : List Op)
    {k : Nat → Nat → List Kind → Bool} (h : pass q R ops k = true) : ∃ X Z S, Seen view q R ops X Z S ∧ k X Z S = true := by
  induction ops generalizing k with
  | nil =>
    have zero (j : Nat) : lane q 0 j = 0 := by simp [lane]
    refine ⟨0, 0, [], ⟨⟨fun s j => ?_, fun s j => ?_, fun s i => views _ i⟩, fun _ _ _ => rfl⟩, h⟩
    · rw [zero, Nat.xor_zero]; rfl
    · rw [zero, Nat.xor_zero]; rfl
  | cons op ops ih =>
    obtain ⟨X, Z, S, seen, h⟩ := ih h
    have gate (clean : ∀ den f s, outcome den f (op :: ops) s = outcome den f ops (op.spread s))
        (h : (force (bits q R X Z op) fun X' => force (phases q X Z op) fun Z' => k X' Z' S) = true) :
        ∃ X Z S, Seen view q R (op :: ops) X Z S ∧ k X Z S = true := by
      refine ⟨bits q R X Z op, phases q X Z op, S, ⟨?_, fun den g s => ?_⟩, by rw [force_eq, force_eq] at h; exact h⟩
      · rw [show lane q (bits q R X Z op) = _ from funext (lane_bits small X Z op), show lane q (phases q X Z op) = _ from funext (lane_phases X Z op)]
        exact seen.tracks.before op
      · rw [clean, seen.law]; rfl
    cases op with
    | noise l =>
      obtain ⟨c, same, h⟩ := kind_sound _ _ _ h
      obtain ⟨S', perm, h⟩ := insert_sound _ _ _ h
      refine ⟨X, Z, S', ⟨seen.tracks, fun den g s => ?_⟩, h⟩
      rw [mean_perm den perm, mean, same]
      show oneOf den _ s l 1 = _
      rw [oneOf_sum, seen.law, Rat.one_mul]
      refine congrArg _ (rsum_congr fun a _ => ?_)
      rw [seen.law, show view (Sweep.finish ops (s.hit a)).m = _ from seen.tracks.hit s a]; rfl
    | _ => exact gate (fun _ _ _ => rfl) h

end
end LerProof.Syndromes
