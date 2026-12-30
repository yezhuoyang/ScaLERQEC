import LerProof.Rules
import LerProof.EveryTail
import LerProof.EveryCircuit
/-!
# The numbers of the count

The kernel computes the ways of `net_ways` for given `d` and weights and all `n ≤ M`:

* A sum over ways of `price · Z ^ load` is one number.  Its remainders by `Z ^ (m + 1)` and `Z - 1` are the sum over the ways with a load of at
  most `m`, if this sum is less than `Z - 1` (`Adds.low`).
* This number needs one state for each check of a layer, and `n` turns.  `numbers` is the program, `numbers_eq` says what it computes.
* The same turns with `y ^ load`, in fixed point and rounded up, give the numbers `V` of `Fades`.  They are a limit for more than `M` errors, and
  they say which `Z` is large enough.

`memory_count` is the end for the circuit, for every number of rounds and every smaller `p`.
-/
namespace LerProof
open DecoderProof

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

/-! ## Reading a sum off one number -/

section
variable {α : Type} {s s' : (Nat → Nat) → Nat}

/-- `s f = v₁ · f g₁ + v₂ · f g₂ + …`, with the same `v` and `g` for every `f`. -/
def Adds (s : (Nat → Nat) → Nat) : Prop := ∃ l : List (Nat × Nat), ∀ f, s f = nsum l fun x => x.1 * f x.2

theorem Adds.one (g : Nat) : Adds fun f => f g := ⟨[(1, g)], fun f => by simp⟩
theorem Adds.zero : Adds fun _ => 0 := ⟨[], fun _ => rfl⟩

theorem Adds.times (c : Nat) (h : Adds s) : Adds fun f => c * s f := by
  obtain ⟨l, h⟩ := h
  refine ⟨l.map fun x => (c * x.1, x.2), fun f => ?_⟩
  show c * s f = _
  rw [h, ← nsum_mul]; simp only [nsum, List.map_map, Function.comp_def, Nat.mul_assoc]

theorem Adds.add (h : Adds s) (h' : Adds s') : Adds fun f => s f + s' f := by
  obtain ⟨l, h⟩ := h; obtain ⟨l', h'⟩ := h'
  exact ⟨l ++ l', fun f => by show s f + s' f = _; rw [h, h', nsum_append]⟩

theorem Adds.sum (l : List α) {s : α → (Nat → Nat) → Nat} (h : ∀ a ∈ l, Adds (s a)) : Adds fun f => nsum l fun a => s a f := by
  induction l with
  | nil => exact .zero
  | cons a l ih => exact (h a List.mem_cons_self).add (ih fun b hb => h b (List.mem_cons_of_mem _ hb))

/-- **One number has the sum** up to `n`, if it is less than `Z - 1`. -/
theorem Adds.low (h : Adds s) {Z n : Nat} (few : s (fun g => if g ≤ n then 1 else 0) + 1 < Z) :
    s (fun g => if g ≤ n then 1 else 0) = s (fun g => Z ^ g) % Z ^ (n + 1) % (Z - 1) := by
  obtain ⟨l, h⟩ := h
  rw [h] at few ⊢; rw [h]
  let low := nsum l fun x => if x.2 ≤ n then x.1 * Z ^ x.2 else 0
  have a : (nsum l fun x => x.1 * Z ^ x.2) % Z ^ (n + 1) = low % Z ^ (n + 1) := by
    clear h few
    induction l with
    | nil => rfl
    | cons x l ih =>
      simp only [low, nsum_cons] at ih ⊢
      rw [Nat.add_mod, ih, ← Nat.add_mod]
      split
      · rfl
      · obtain ⟨c, hc⟩ : Z ^ (n + 1) ∣ x.1 * Z ^ x.2 := Nat.dvd_mul_left_of_dvd (Nat.pow_dvd_pow _ (by omega)) _
        rw [hc, Nat.mul_add_mod, Nat.zero_add]
  have b : low ≤ (nsum l fun x => x.1 * if x.2 ≤ n then 1 else 0) * Z ^ n := by
    have pos : 0 < Z := by omega
    clear h a few
    induction l with
    | nil => simp [low]
    | cons x l ih =>
      simp only [low, nsum_cons, Nat.add_mul] at ih ⊢
      refine Nat.add_le_add ?_ ih
      split
      · next h => rw [Nat.mul_one]; exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_right pos h)
      · exact Nat.zero_le _
  have c : low % (Z - 1) = (nsum l fun x => x.1 * if x.2 ≤ n then 1 else 0) % (Z - 1) := by
    clear h a b
    obtain ⟨y, rfl⟩ : ∃ y, Z = y + 1 := ⟨Z - 1, by omega⟩
    clear few
    rw [Nat.add_sub_cancel]
    have power : ∀ g, (y + 1) ^ g % y = 1 % y := fun g => by rw [Nat.pow_mod, Nat.add_mod_left, ← Nat.pow_mod, Nat.one_pow]
    induction l with
    | nil => rfl
    | cons x l ih =>
      simp only [low, nsum_cons] at ih ⊢
      rw [Nat.add_mod, ih, ← Nat.add_mod]
      split
      · rw [Nat.add_mod, Nat.mul_mod, power, ← Nat.mul_mod, ← Nat.add_mod]
      · simp
  have lt : low < Z ^ (n + 1) := by
    refine Nat.lt_of_le_of_lt b ?_
    rw [Nat.pow_succ, Nat.mul_comm]
    exact Nat.mul_lt_mul_of_pos_left (by omega) (Nat.pow_pos (by omega))
  rw [a, Nat.mod_eq_of_lt lt, c, Nat.mod_eq_of_lt (by omega)]
end

namespace Memory
variable (W : Weights) (d T : Nat)

/-! ## The ways as natural numbers -/

/-- `ride` for numbers, up to `T` layers away. -/
def follow (f : Nat → Nat) : Nat → Nat → Option Check → Nat
  | 0, g, none => f g
  | 0, g, some P => f (g + W.far d P.1)
  | _ + 1, _, none => 0
  | n + 1, g, some P => nsum (checks d) fun Q => nsum (errors W d Q) fun e => e.1 * nsum (List.range (2 * T + 1)) fun j =>
      follow f n (g + W.gap ((Q.1 : Int) - P.1) ((Q.2 : Int) - P.2) (j - T) + e.2.1) e.2.2

/-- `crossing` for numbers: the ways from side to side with `n + 1` errors. -/
def ways (f : Nat → Nat) (n : Nat) : Nat :=
  nsum (nearErrors W d) (fun e => e.1 * follow W d T f n e.2.1 (some e.2.2)) +
    nsum (checks d) fun Q => nsum (errors W d Q) fun e => e.1 * follow W d T f n (W.near Q.1 + e.2.1) e.2.2

variable {W d T}

theorem follow_cast (f : Nat → Nat) (n : Nat) : ∀ g o, ((follow W d T f n g o : Nat) : Rat) = ride W d T (fun g => (f g : Rat)) n g o := by
  induction n with
  | zero => intro g o; cases o <;> rfl
  | succ n ih =>
    intro g o
    cases o with
    | none => rfl
    | some P => simp only [follow, ride, nsum_cast, Rat.natCast_mul, ih]

theorem ways_cast (f : Nat → Nat) (n : Nat) : ((ways W d T f n : Nat) : Rat) = crossing W d T (fun g => (f g : Rat)) n := by
  simp only [ways, crossing, Rat.natCast_add, nsum_cast, Rat.natCast_mul, follow_cast]

theorem follow_adds (n : Nat) : ∀ g o, Adds fun f => follow W d T f n g o := by
  induction n with
  | zero => intro g o; cases o <;> exact .one _
  | succ n ih =>
    intro g o
    cases o with
    | none => exact .zero
    | some P => exact .sum _ fun Q _ => .sum _ fun e _ => .times _ (.sum _ fun j _ => ih _ _)

theorem ways_adds (n : Nat) : Adds fun f => ways W d T f n :=
  .add (.sum _ fun _ _ => .times _ (follow_adds n _ _)) (.sum _ fun _ _ => .sum _ fun _ _ => .times _ (follow_adds n _ _))

theorem follow_power (z n : Nat) : ∀ g o, follow W d T (z ^ ·) n g o = z ^ g * follow W d T (z ^ ·) n 0 o := by
  induction n with
  | zero => intro g o; cases o <;> simp [follow, Nat.pow_add]
  | succ n ih =>
    intro g o
    cases o with
    | none => rfl
    | some P =>
      simp only [follow]
      rw [← nsum_mul]; refine nsum_congr fun Q _ => ?_
      rw [← nsum_mul]; refine nsum_congr fun e _ => ?_
      rw [Nat.mul_left_comm]; refine congrArg _ ?_
      rw [← nsum_mul]; refine nsum_congr fun i _ => ?_
      rw [ih, ih (0 + _ + _), Nat.zero_add, Nat.add_assoc g, Nat.pow_add, Nat.mul_assoc]

/-! ## The parts of the program -/

section
variable {α β γ : Type}

/-! The loops are written with `List.rec`, because the kernel then does the same work for each entry of a list. -/

/-- Compute a value for each entry of a list, then go on with the list of them. -/
noncomputable def each (f : α → (β → γ) → γ) (l : List α) : (List β → γ) → γ :=
  l.rec (fun k => k []) fun a _ more k => f a fun x => more fun xs => k (x :: xs)

theorem each_eq {f : α → (β → γ) → γ} {g : α → β} (h : ∀ a k, f a k = k (g a)) (l : List α) : ∀ k, each f l k = k (l.map g) := by
  induction l with
  | nil => intro k; rfl
  | cons a l ih => intro k; exact (h _ _).trans (ih _)

/-- The entry `i`, and zero behind the end. -/
noncomputable def nth (i : Nat) (l : List Nat) : Nat :=
  l.rec (fun _ => 0) (fun a _ more i => Nat.rec a (fun i _ => more i) i) i

/-- The sum of the products of two lists, and `s`. -/
noncomputable def dot (l k : List Nat) (s : Nat) : Nat :=
  l.rec (fun _ => s) (fun a _ more k => List.rec s (fun b k _ => Nat.add (Nat.mul a b) (more k)) k) k

/-- The sum of `c · S[i]` over the pairs `(c, i)`, and `s`.  The pairs are taken apart: the kernel finds `S[i]` again for the same number `i`. -/
noncomputable def gather (S : List Nat) (l : List (Nat × Nat)) (s : Nat) : Nat :=
  l.rec s fun e _ more => e.rec fun c i => Nat.add (Nat.mul c (nth i S)) more

theorem dot_map (f g : α → Nat) (s : Nat) (l : List α) : dot (l.map f) (l.map g) s = nsum l (fun a => f a * g a) + s := by
  induction l with
  | nil => exact (Nat.zero_add s).symm
  | cons a l ih => exact (congrArg (f a * g a + ·) ih).trans (Nat.add_assoc ..).symm

theorem gather_map (S : List Nat) (f : α → Nat × Nat) (s : Nat) (l : List α) : gather S (l.map f) s = nsum l (fun a => (f a).1 * nth (f a).2 S) + s := by
  induction l with
  | nil => exact (Nat.zero_add s).symm
  | cons a l ih => exact (congrArg ((f a).1 * nth (f a).2 S + ·) ih).trans (Nat.add_assoc ..).symm
end

theorem nth_getD (l : List Nat) : ∀ i, nth i l = l.getD i 0 := by
  induction l with
  | nil => intro i; cases i <;> rfl
  | cons a l ih => intro i; cases i with
    | zero => rfl
    | succ i => exact (ih i).trans (List.getD_cons_succ ..).symm

section
variable {α : Type}

/-- The entry `i` of a list of lists. -/
noncomputable def nths (i : Nat) (l : List (List α)) : List α :=
  l.rec (fun _ => []) (fun a _ more i => Nat.rec a (fun i _ => more i) i) i

theorem nths_map (f : Nat → List α) (n : Nat) : ∀ {i : Nat}, i < n → nths i ((List.range n).map f) = f i := by
  have all : ∀ (l : List (List α)) (i : Nat), nths i l = l.getD i [] := by
    intro l
    induction l with
    | nil => intro i; cases i <;> rfl
    | cons a l ih => intro i; cases i with
      | zero => rfl
      | succ i => exact (ih i).trans (List.getD_cons_succ ..).symm
  intro i hi
  rw [all, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hi]; rfl

theorem nth_map (f : Nat → Nat) (n : Nat) {i : Nat} (hi : i < n) : nth i ((List.range n).map f) = f i := by
  rw [nth_getD, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hi]; rfl

noncomputable def larger (a b : Nat) : Nat := cond (Nat.ble a b) b a

theorem larger_eq (a b : Nat) : larger a b = max a b := by
  unfold larger
  cases h : Nat.ble a b with
  | true => have := Nat.le_of_ble_eq_true h; simp only [cond_true]; omega
  | false =>
    have : ¬ a ≤ b := fun le => by rw [Nat.ble_eq_true_of_le le] at h; cases h
    simp only [cond_false]; omega

/-- The sum of `u` over a list. -/
noncomputable def amount (u : Nat → Nat) (l : List Nat) : Nat := l.rec 0 fun g _ s => Nat.add (u g) s

theorem amount_eq (u : Nat → Nat) (l : List Nat) : amount u l = nsum l u := by
  induction l with
  | nil => rfl
  | cons a l ih => exact congrArg (u a + ·) ih
end

/-! ## The table of the gaps -/

section
variable {γ : Type}

variable (W T) in
/-- The gaps that go `x` levels and `y` columns on, for the layers `-T, …, T`. -/
noncomputable def gapRow (x y : Int) (k : List Nat → γ) : γ :=
  force (W.time * T) fun off => force (highest W.main x y).toNat fun up => force (highest W.main (-x) (-y)).toNat fun down =>
    force (max (W.level * x.natAbs) (max (highest W.flat x y).toNat (highest W.flat (-x) (-y)).toNat) + off) fun low =>
    each (fun i k => force (larger low (larger (W.time * i + up) (W.time * (2 * T - i) + down)) - off) k) (List.range (2 * T + 1)) k

theorem gapRow_eq (x y : Int) (k : List Nat → γ) :
    gapRow W T x y k = k ((List.range (2 * T + 1)).map fun i : Nat => W.gap x y (i - T)) := by
  rw [gapRow, force_eq, force_eq, force_eq, force_eq, each_eq fun _ _ => force_eq ..]
  refine congrArg k (List.map_congr_left fun i hi => ?_)
  obtain ⟨j, hj⟩ : ∃ j, 2 * T = i + j := ⟨2 * T - i, by have := List.mem_range.1 hi; omega⟩
  have both : W.time * i + W.time * j = 2 * (W.time * T) := by rw [← Nat.mul_add, ← hj, Nat.mul_left_comm]
  have int : (W.time : Int) * (i - T) = (W.time * i : Nat) - (W.time * T : Nat) := by rw [Int.mul_sub, Int.natCast_mul, Int.natCast_mul]
  rw [larger_eq, larger_eq, show 2 * T - i = j by omega]
  refine Nat.sub_eq_of_eq_add (Nat.le_antisymm ?_ ?_)
  · obtain ⟨h₁, h₂⟩ := Weights.gap_le.1 (Nat.le_refl (W.gap x y (i - T)))
    obtain ⟨h₃, h₄⟩ := h₂ _ List.mem_cons_self
    obtain ⟨h₅, h₆⟩ := h₂ _ (List.mem_cons_of_mem _ List.mem_cons_self)
    have h₇ := highest_nonneg W.main x y
    have h₈ := highest_nonneg W.main (-x) (-y)
    have h₉ := Weights.time_gap (W := W) x y (i - T)
    have far : W.time * i ≤ W.time * T + W.time * ((i : Int) - T).natAbs := by rw [← Nat.mul_add]; exact Nat.mul_le_mul_left _ (by omega)
    have near : W.time * j ≤ W.time * T + W.time * ((i : Int) - T).natAbs := by rw [← Nat.mul_add]; exact Nat.mul_le_mul_left _ (by omega)
    simp only [int] at h₃ h₄
    simp only [Int.natCast_zero, Int.zero_mul, Int.add_zero, Int.sub_zero] at h₅ h₆
    generalize W.gap x y (i - T) = g at *
    refine Nat.max_le.2 ⟨Nat.add_le_add_right (Nat.max_le.2 ⟨h₁, Nat.max_le.2 ⟨by omega, by omega⟩⟩) _, Nat.max_le.2 ⟨by omega, by omega⟩⟩
  · generalize hM : @max Nat _ _ _ = M
    have h₁ : max (W.level * x.natAbs) (max (highest W.flat x y).toNat (highest W.flat (-x) (-y)).toNat) + W.time * T ≤ M := hM ▸ Nat.le_max_left ..
    have h₂ : max (W.time * i + (highest W.main x y).toNat) (W.time * j + (highest W.main (-x) (-y)).toNat) ≤ M := hM ▸ Nat.le_max_right ..
    clear hM
    obtain ⟨h₂, h₃⟩ := Nat.max_le.1 h₂
    have h₄ := Nat.max_le.1 (Nat.le_sub_of_add_le h₁)
    have h₅ := Nat.max_le.1 h₄.2
    refine Nat.add_le_of_le_sub (Nat.le_trans (Nat.le_add_left ..) h₁) (Weights.gap_le.2 ⟨h₄.1, fun s hs => ?_⟩)
    rcases List.mem_cons.1 hs with rfl | hs
    · simp only [int]; omega
    · cases List.mem_singleton.1 hs
      simp only [Int.natCast_zero, Int.zero_mul, Int.add_zero, Int.sub_zero]; omega

variable (W d T) in
/-- All gaps between the checks of one layer and those of another one. -/
noncomputable def table : (List (List (List Nat)) → γ) → γ :=
  each (fun x : Nat => each (fun y : Nat => gapRow W T ((x : Int) - (d - 1 : Nat)) ((y : Int) - d)) (List.range (2 * d + 1))) (List.range (2 * d - 1))

variable (W d T) in
def tableOf : List (List (List Nat)) := (List.range (2 * d - 1)).map fun x : Nat => (List.range (2 * d + 1)).map fun y : Nat =>
  (List.range (2 * T + 1)).map fun i : Nat => W.gap ((x : Int) - (d - 1 : Nat)) ((y : Int) - d) (i - T)

theorem table_eq (k : List (List (List Nat)) → γ) : table W d T k = k (tableOf W d T) := by
  rw [table, each_eq (g := fun x : Nat => (List.range (2 * d + 1)).map fun y : Nat =>
    (List.range (2 * T + 1)).map fun i : Nat => W.gap ((x : Int) - (d - 1 : Nat)) ((y : Int) - d) (i - T)) fun x k => ?_, tableOf]
  rw [each_eq (g := fun y : Nat => (List.range (2 * T + 1)).map fun i : Nat => W.gap ((x : Int) - (d - 1 : Nat)) ((y : Int) - d) (i - T)) fun y k =>
    gapRow_eq ..]
end

/-! ## Links between the checks -/

/-- The place of a check in the state; the far side is the first one. -/
def slot (d : Nat) (o : Option Check) : Nat := o.elim 0 fun P => (checks d).idxOf P + 1

section
variable (W d T) (u v : Nat → Nat)

/-- The errors at each check, if a load `g` counts `u g`. -/
def linksOf : List (List (Nat × Nat)) := (checks d).map fun Q => (errors W d Q).map fun e => (e.1 * u e.2.1, slot d e.2.2)
/-- The errors at the near side. -/
def nearOf : List (Nat × Nat) := (nearErrors W d).map fun e => (e.1 * u e.2.1, slot d (some e.2.2))
/-- The gaps from the near side to each check. -/
def endsOf : List Nat := (checks d).map fun Q => u (W.near Q.1)
/-- The gaps from each check to the far side. -/
def farsOf : List Nat := (checks d).map fun P => u (W.far d P.1)
/-- The gaps from check to check, in all layers. -/
def hop (P Q : Check) : Nat := v (nsum (List.range (2 * T + 1)) fun j : Nat => u (W.gap ((Q.1 : Int) - P.1) ((Q.2 : Int) - P.2) (j - T)))
def hopsOf : List (List Nat) := (checks d).map fun P => (checks d).map fun Q => hop W T u v P Q

/-- `slot`, found again by the kernel for the same check. -/
noncomputable def seek {γ : Type} (C : List Check) (P : Check) (k : Nat → γ) : γ :=
  force P.1 fun l => force P.2 fun a => force (C.idxOf (l, a) + 1) k

theorem seek_eq {γ : Type} (P : Check) (k : Nat → γ) : seek (checks d) P k = k (slot d (some P)) := by rw [seek, force_eq, force_eq, force_eq]; rfl

/-- The program for the five lists. -/
noncomputable def links {γ : Type} (G : List (List (List Nat)))
    (k : List (List (Nat × Nat)) → List (List Nat) → List (Nat × Nat) → List Nat → List Nat → γ) : γ :=
  each (fun row k => each (fun l k => force (v (amount u l)) k) row k) G fun series =>
  each (fun (Q : Check) k => force Q.1 fun l => force Q.2 fun a => k (l, a)) (checks d) fun C =>
  each (fun Q k => each (fun e k => force (e.1 * u e.2.1) fun c => e.2.2.rec (k (c, 0)) fun P => seek C P fun i => k (c, i)) (errors W d Q) k) C fun L =>
  each (fun P : Check => each (fun (Q : Check) k => force (Q.1 + (d - 1) - P.1) fun i => force (Q.2 + d - P.2) fun j =>
    force (nth j (nths i series)) k) C) C fun K =>
  each (fun e k => force (e.1 * u e.2.1) fun c => seek C e.2.2 fun i => k (c, i)) (nearErrors W d) fun N =>
  each (fun Q k => force (u (W.near Q.1)) k) C fun E =>
  each (fun P k => force (u (W.far d P.1)) k) C fun F => k L K N E F

theorem links_eq {γ : Type} (k : List (List (Nat × Nat)) → List (List Nat) → List (Nat × Nat) → List Nat → List Nat → γ) :
    links W d u v (tableOf W d T) k = k (linksOf W d u) (hopsOf W d T u v) (nearOf W d u) (endsOf W d u) (farsOf W d u) := by
  have two (f : List Check → γ) :
      each (fun (Q : Check) k => force Q.1 fun l => force Q.2 fun a => k (l, a)) (checks d) f = f (checks d) := by
    rw [each_eq (g := id) fun a k => by rw [force_eq, force_eq]; rfl, List.map_id]
  rw [links, each_eq (g := fun row => row.map fun l => v (amount u l)) fun _ _ => each_eq (fun _ _ => force_eq ..) _ _, two,
    each_eq (g := fun Q => (errors W d Q).map fun e => (e.1 * u e.2.1, slot d e.2.2)) fun Q k => by
      refine each_eq (fun e k => ?_) _ _
      rw [force_eq]
      cases e.2.2 with
      | none => rfl
      | some P => exact seek_eq ..,
    each_eq (g := fun P : Check => (checks d).map fun Q : Check => nth (Q.2 + d - P.2) (nths (Q.1 + (d - 1) - P.1)
      ((tableOf W d T).map fun row => row.map fun l => v (amount u l)))) fun P k =>
        each_eq (fun _ _ => by rw [force_eq, force_eq, force_eq]) _ _,
    each_eq (g := fun e : Nat × Nat × Check => (e.1 * u e.2.1, slot d (some e.2.2))) fun e k => by rw [force_eq, seek_eq],
    each_eq (g := fun Q : Check => u (W.near Q.1)) fun _ _ => force_eq .., each_eq (g := fun P : Check => u (W.far d P.1)) fun _ _ => force_eq ..]
  refine congrArg (fun K => k _ K _ _ _) (List.map_congr_left fun P hP => List.map_congr_left fun Q hQ => ?_)
  have hP := mem_checks.1 hP; have hQ := mem_checks.1 hQ
  have := hP.2.2; have := hQ.2.2
  simp only [Column] at *
  rw [tableOf, List.map_map, nths_map _ _ (by omega)]
  simp only [Function.comp_def]
  rw [List.map_map, nth_map _ _ (by omega)]
  simp only [Function.comp_def, amount_eq, hop, nsum, List.map_map]
  refine congrArg v (congrArg List.sum (List.map_congr_left fun j _ => congrArg u ?_))
  congr 1 <;> omega
end

/-! ## The turns -/

/-- The turns.  `S` has the ways on from the far side and from each check; `L` has the errors at each check, `K` the gaps from check to check, `N` the
errors at the near side, and `E` the gaps from there. -/
noncomputable def turns (B : Nat) (L : List (List (Nat × Nat))) (K : List (List Nat)) (N : List (Nat × Nat)) (E : List Nat) :
    Nat → List Nat → List Nat
  | 0, _ => []
  | m + 1, S => each (fun row k => force (gather S row 0) k) L fun G =>
      force (dot E G (gather S N 0) % B) fun x => x :: each (fun row k => force (dot row G 0 % B) k) K fun F => turns B L K N E m (0 :: F)

variable (W d) in
/-- For `n < M` the number `ways (z ^ ·) n`, up to multiples of `B`. -/
noncomputable def numbers (M z B : Nat) (G : List (List (List Nat))) : List Nat :=
  links W d (fun g => Nat.pow z g) (fun x => x % B) G fun L K N E F => turns B L K N E M (1 :: F)

theorem nth_idxOf {f : Check → Nat} {P : Check} {l : List Check} (h : P ∈ l) : nth (l.idxOf P) (l.map f) = f P := by
  have lt := List.idxOf_lt_length_iff.2 h
  rw [nth_getD, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_eq_getElem lt, at_idxOf h lt]; rfl

theorem nsum_mod {α : Type} {B : Nat} {l : List α} {f g : α → Nat} (h : ∀ a ∈ l, f a % B = g a % B) : nsum l f % B = nsum l g % B := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    rw [nsum_cons, nsum_cons, Nat.add_mod, h a List.mem_cons_self, ih fun b hb => h b (List.mem_cons_of_mem _ hb), ← Nat.add_mod]

theorem mul_mod_right {B x y : Nat} (c : Nat) (h : x % B = y % B) : c * x % B = c * y % B := by rw [Nat.mul_mod, h, ← Nat.mul_mod]

/-- The state after `n` errors. -/
def Holds (W : Weights) (d T z B n : Nat) (S : List Nat) : Prop := ∀ o, Seen d o → nth (slot d o) S % B = follow W d T (z ^ ·) n 0 o % B

theorem turns_ways (odd : d % 2 = 1) (hd : 2 ≤ d) {z B : Nat} (m : Nat) : ∀ n S, Holds W d T z B n S → ∀ i < m,
    nth i (turns B (linksOf W d (z ^ ·)) (hopsOf W d T (z ^ ·) (· % B)) (nearOf W d (z ^ ·)) (endsOf W d (z ^ ·)) m S) % B = ways W d T (z ^ ·) (n + i) % B := by
  induction m with
  | zero => intro n S _ i hi; exact absurd hi (Nat.not_lt_zero _)
  | succ m ih =>
    intro n S hS i hi
    let G (Q : Check) : Nat := nsum (errors W d Q) fun e => e.1 * z ^ e.2.1 * nth (slot d e.2.2) S
    have G_eq : ∀ Q ∈ checks d, G Q % B = (nsum (errors W d Q) fun e => e.1 * follow W d T (z ^ ·) n e.2.1 e.2.2) % B := fun Q hQ =>
      nsum_mod fun e he => by rw [mul_mod_right _ (hS _ (errors_seen hQ he)), follow_power z n e.2.1, Nat.mul_assoc]
    have step : turns B (linksOf W d (z ^ ·)) (hopsOf W d T (z ^ ·) (· % B)) (nearOf W d (z ^ ·)) (endsOf W d (z ^ ·)) (m + 1) S =
        (nsum (checks d) (fun Q => z ^ W.near Q.1 * G Q) + nsum (nearErrors W d) fun e => e.1 * z ^ e.2.1 * nth (slot d (some e.2.2)) S) % B ::
          turns B (linksOf W d (z ^ ·)) (hopsOf W d T (z ^ ·) (· % B)) (nearOf W d (z ^ ·)) (endsOf W d (z ^ ·)) m
            (0 :: (checks d).map fun P => nsum (checks d) (fun Q => hop W T (z ^ ·) (· % B) P Q * G Q) % B) := by
      rw [turns, each_eq (g := fun l => gather S l 0) fun a k => force_eq .., force_eq, each_eq (g := fun row => dot row _ 0 % B) fun a k => force_eq ..]
      simp only [linksOf, hopsOf, nearOf, endsOf, List.map_map, Function.comp_def, gather_map, dot_map, Nat.add_zero]
      rfl
    rw [step]
    cases i with
    | zero =>
      show _ % B % B = _
      rw [Nat.mod_mod, Nat.add_zero, ways, Nat.add_comm, Nat.add_mod, Nat.add_mod (nsum _ _)]
      congr 2
      · exact nsum_mod fun e he => by
          rw [mul_mod_right _ (hS _ fun P hP => by cases hP; exact near_seen odd hd he), follow_power z n e.2.1, Nat.mul_assoc]
      · refine nsum_mod fun Q hQ => ?_
        rw [mul_mod_right _ (G_eq Q hQ), ← nsum_mul]
        refine congrArg (· % B) (nsum_congr fun e _ => ?_)
        rw [follow_power z _ (_ + _), follow_power z _ e.2.1, Nat.pow_add]; simp only [Nat.mul_left_comm, Nat.mul_assoc]
    | succ i =>
      show nth i (turns ..) % B = _
      rw [ih (n + 1) _ ?_ i (by omega), Nat.add_right_comm n 1 i]; rfl
      intro o ho
      cases o with
      | none => rfl
      | some P =>
        have hP := ho P rfl
        show nth ((checks d).idxOf P) (List.map _ _) % B = _
        rw [nth_idxOf hP, Nat.mod_mod, follow]
        refine nsum_mod fun Q hQ => ?_
        rw [Nat.mul_mod, hop, Nat.mod_mod, ← Nat.mul_mod, mul_mod_right _ (G_eq Q hQ), ← nsum_mul]
        refine congrArg (· % B) (nsum_congr fun e _ => ?_)
        rw [Nat.mul_left_comm]
        refine congrArg _ ?_
        rw [Nat.mul_comm, ← nsum_mul]
        refine nsum_congr fun i _ => ?_
        rw [follow_power z _ (0 + _ + _), follow_power z _ e.2.1, Nat.zero_add, Nat.pow_add]
        simp only [Nat.mul_left_comm, Nat.mul_comm, Nat.mul_assoc]

/-- **The program computes the ways.** -/
theorem numbers_eq (odd : d % 2 = 1) (hd : 2 ≤ d) (z B : Nat) {n M : Nat} (hn : n < M) :
    nth n (numbers W d M z B (tableOf W d T)) % B = ways W d T (z ^ ·) n % B := by
  have := turns_ways (W := W) (T := T) odd hd (z := z) (B := B) M 0 (1 :: farsOf W d (z ^ ·)) (fun o ho => ?_) n hn
  · rw [Nat.zero_add] at this
    rw [numbers, links_eq]; exact this
  · cases o with
    | none => show 1 % B = z ^ 0 % B; rw [Nat.pow_zero]
    | some P =>
      show nth ((checks d).idxOf P) (List.map _ _) % B = _
      rw [nth_idxOf (ho P rfl), follow, Nat.zero_add]

/-- **The ways with a load of at most `m`, read off a number.** -/
theorem ways_numbers (odd : d % 2 = 1) (hd : 2 ≤ d) {Z n m b M : Nat} (hn : n < M) (hm : m ≤ b)
    (few : ways W d T (fun g => if g ≤ m then 1 else 0) n + 1 < Z) :
    ways W d T (fun g => if g ≤ m then 1 else 0) n = nth n (numbers W d M Z (Z ^ (b + 1)) (tableOf W d T)) % Z ^ (m + 1) % (Z - 1) := by
  have all := numbers_eq (W := W) (T := T) odd hd Z (Z ^ (b + 1)) hn
  have down : ∀ x, x % Z ^ (b + 1) % Z ^ (m + 1) = x % Z ^ (m + 1) := fun x =>
    Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow _ (by omega))
  rw [(ways_adds n).low few, ← down, ← all, down]

/-! ## More errors -/

/-- The power `(num / den) ^ g` in units of `1 / s`, rounded up. -/
def fine (s num den g : Nat) : Nat := s * num ^ g / den ^ g + 1

section
variable {γ : Type}

/-- One turn of the numbers `V` of the checks: what leaves each check, and what comes to each. -/
noncomputable def again (s : Nat) (L : List (List (Nat × Nat))) (K : List (List Nat)) (V : List Nat) (k : List Nat → List Nat → γ) : γ :=
  each (fun row k => force (gather (s :: V) row 0) k) L fun G => each (fun row k => force (dot row G 0) k) K fun F => k G F

/-- The least number `m` with `F[i] ≤ c · m · V[i]` for all entries, or one more. -/
noncomputable def most (c : Nat) (F : List Nat) : List Nat → Nat :=
  F.rec (fun _ => 0) fun f _ more V => List.rec 0 (fun v V _ => larger (f / (c * v) + 1) (more V)) V

/-- Some turns, each time scaled down so that no number grows.  Nothing is claimed for the result, `pass` checks it. -/
noncomputable def settle (s : Nat) (L : List (List (Nat × Nat))) (K : List (List Nat)) (far : List Nat) : Nat → List Nat → (List Nat → γ) → γ
  | 0, V, k => k V
  | n + 1, V, k => again s L K V fun _ F => force (s * s * most (s * s) F V) fun c =>
      F.rec (fun _ k => k []) (fun f _ more U k => List.rec (k []) (fun u U _ => force (larger u (f / c + 1)) fun v => more U fun l => k (v :: l)) U)
        far fun V => settle s L K far n V k

/-- Is `F[i] ≤ c · V[i]` and `U[i] ≤ V[i]` for all entries? -/
noncomputable def pass (c : Nat) (F : List Nat) : List Nat → List Nat → Bool :=
  F.rec (fun _ _ => true) fun f _ more V U =>
    List.rec false (fun v V _ => List.rec false (fun u U _ => Nat.ble f (c * v) && (Nat.ble u v && more V U)) U) V
end

theorem pass_spec {c : Nat} {f u : Check → Nat} {l : List Check} : ∀ {V : List Nat}, pass c (l.map f) V (l.map u) = true → ∀ P ∈ l,
    f P ≤ c * nth (l.idxOf P) V ∧ u P ≤ nth (l.idxOf P) V := by
  induction l with
  | nil => exact fun _ _ hP => nomatch hP
  | cons Q l ih =>
    intro V h P hP
    cases V with
    | nil => cases h
    | cons v V =>
      have h : (Nat.ble (f Q) (c * v) && (Nat.ble (u Q) v && pass c (l.map f) V (l.map u))) = true := h
      rw [Bool.and_eq_true, Bool.and_eq_true] at h
      rw [List.idxOf_cons]
      by_cases e : Q = P
      · subst e; rw [beq_self_eq_true, cond_true]; exact ⟨Nat.le_of_ble_eq_true h.1, Nat.le_of_ble_eq_true h.2.1⟩
      · rw [beq_false_of_ne e, cond_false]
        exact ih h.2.2 P ((List.mem_cons.1 hP).resolve_left fun x => e x.symm)

/-- The numbers `V`, read off a list. -/
noncomputable def listed (d s : Nat) (V : List Nat) (P : Check) : Rat := (nth ((checks d).idxOf P) V : Rat) * (s : Rat)⁻¹

section
variable (W d) (s num den : Nat) (V : List Nat)

/-- What leaves the check `Q`. -/
noncomputable def out (Q : Check) : Nat := nsum (errors W d Q) fun e => e.1 * fine s num den e.2.1 * nth (slot d e.2.2) (s :: V)

variable (T) in
/-- What comes to the check `P`. -/
noncomputable def come (R : Nat) (P : Check) : Nat := nsum (checks d) fun Q => hop W T (fine s num den) (· + R) P Q * out W d s num den V Q

/-- What starts at the near side. -/
noncomputable def begins : Nat := nsum (checks d) (fun Q => fine s num den (W.near Q.1) * out W d s num den V Q) +
  s * nsum (nearErrors W d) fun e => e.1 * fine s num den e.2.1 * nth (slot d (some e.2.2)) (s :: V)
end

/-- **The numbers of the program are as in `Fades`.** -/
theorem fades_listed {s num den R rate : Nat} {V : List Nat} (s₀ : 0 < s) (den₀ : 0 < den) (le : num ≤ den)
    (Y₁ : ((num : Rat) / den) ^ W.time < 1)
    (rest : 2 * ((((num : Rat) / den) ^ W.time) ^ (T + 1) * (1 - ((num : Rat) / den) ^ W.time)⁻¹) * s ≤ R)
    (all : ∀ P ∈ checks d, come W d T s num den V R P ≤ s * s * rate * nth ((checks d).idxOf P) V ∧
      fine s num den (W.far d P.1) ≤ nth ((checks d).idxOf P) V) :
    Fades W d ((num : Rat) / den) rate (begins W d s num den V * ((s : Rat)⁻¹ * ((s : Rat)⁻¹ * (s : Rat)⁻¹))) (listed d s V) := by
  have s' : (0 : Rat) < s := by exact_mod_cast s₀
  have den' : (0 : Rat) < den := by exact_mod_cast den₀
  let t : Rat := (s : Rat)⁻¹
  have t₀ : 0 ≤ t := Rat.le_of_lt (Rat.inv_pos.2 s')
  have st : (s : Rat) * t = 1 := Rat.mul_inv_cancel _ (Rat.ne_of_gt s')
  let y : Rat := num / den
  have y₀ : 0 ≤ y := by show 0 ≤ (num : Rat) / den; rw [Rat.div_def]; exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.2 den'))
  have y₁ : y ≤ 1 := by
    show (num : Rat) / den ≤ 1
    rw [Rat.div_def, ← Rat.mul_inv_cancel _ (Rat.ne_of_gt den')]
    exact Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 le) (Rat.le_of_lt (Rat.inv_pos.2 den'))
  have up : ∀ g, y ^ g ≤ (fine s num den g : Nat) * t := fun g => by
    have pos : (0 : Rat) < (den ^ g : Nat) := by exact_mod_cast Nat.pow_pos den₀
    have lt : s * num ^ g < (fine s num den g) * den ^ g := by
      rw [fine, Nat.mul_comm (_ + 1)]; exact Nat.lt_mul_div_succ _ (Nat.pow_pos den₀)
    have lt : (s : Rat) * (num ^ g : Nat) ≤ (fine s num den g : Nat) * (den ^ g : Nat) := by exact_mod_cast Nat.le_of_lt lt
    have e : y ^ g * (den ^ g : Nat) = (num ^ g : Nat) := by
      rw [Rat.natCast_pow, Rat.natCast_pow, ← mul_pow]; congr 1
      show (num : Rat) / den * den = num
      rw [Rat.div_def, Rat.mul_assoc, Rat.inv_mul_cancel _ (Rat.ne_of_gt den'), Rat.mul_one]
    refine Rat.le_of_mul_le_mul_right ?_ pos
    have := Rat.mul_le_mul_of_nonneg_left lt t₀
    rw [e]
    refine Rat.le_trans (le_of_same ?_) (Rat.le_trans this (le_of_same ?_))
    · rw [← Rat.mul_assoc, Rat.mul_comm t, st, Rat.one_mul]
    · grind
  have reach_eq : ∀ o, reach (listed d s V) o = (nth (slot d o) (s :: V) : Nat) * t := fun o => by
    cases o with
    | none => exact st.symm
    | some P => rfl
  have leave_le : ∀ Q, leave W d y (listed d s V) Q ≤ (out W d s num den V Q : Nat) * (t * t) := fun Q => by
    rw [leave, out, nsum_cast, Rat.mul_comm, ← rsum_mul]
    refine rsum_le fun e _ => ?_
    rw [reach_eq, Rat.natCast_mul, Rat.natCast_mul]
    have := Rat.mul_le_mul_of_nonneg_left (Rat.mul_le_mul_of_nonneg_right (up e.2.1)
      (Rat.mul_nonneg (Rat.natCast_nonneg (a := nth (slot d e.2.2) (s :: V))) t₀)) (Rat.natCast_nonneg (a := e.1))
    grind
  have out₀ : ∀ Q, 0 ≤ (out W d s num den V Q : Rat) * (t * t) := fun Q => Rat.mul_nonneg Rat.natCast_nonneg (Rat.mul_nonneg t₀ t₀)
  have listed₀ : ∀ P, 0 ≤ listed d s V P := fun P => Rat.mul_nonneg Rat.natCast_nonneg t₀
  have hop_le : ∀ J P Q, gaps W y J P Q ≤ (hop W T (fine s num den) (· + R) P Q : Nat) * t := fun J P Q => by
    refine Rat.le_trans (gaps_le y₀ y₁ Y₁ J T P Q) ?_
    have few : gaps W y T P Q ≤ (nsum (List.range (2 * T + 1)) fun j : Nat =>
        fine s num den (W.gap ((Q.1 : Int) - P.1) ((Q.2 : Int) - P.2) (j - T)) : Nat) * t := by
      rw [gaps, nsum_cast, Rat.mul_comm, ← rsum_mul]
      exact rsum_le fun j _ => by rw [Rat.mul_comm]; exact up _
    have more := Rat.mul_le_mul_of_nonneg_right rest t₀
    rw [Rat.mul_assoc, st, Rat.mul_one] at more
    rw [hop, Rat.natCast_add, Rat.add_mul]
    exact add_le few more
  constructor
  · exact y₀
  · exact Rat.natCast_nonneg
  · exact fun P hP => Rat.le_trans (up _) (Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 (all P hP).2) t₀)
  · intro J P hP
    have a : rsum (checks d) (fun Q => gaps W y J P Q * leave W d y (listed d s V) Q) ≤ (come W d T s num den V R P : Nat) * (t * (t * t)) := by
      rw [come, nsum_cast, Rat.mul_comm, ← rsum_mul]
      refine rsum_le fun Q _ => ?_
      have h₁ := Rat.mul_le_mul_of_nonneg_left (leave_le Q) (show 0 ≤ gaps W y J P Q from rsum_nonneg fun _ _ => Rat.pow_nonneg y₀)
      have h₂ := Rat.mul_le_mul_of_nonneg_right (hop_le J P Q) (out₀ Q)
      rw [Rat.natCast_mul]
      refine Rat.le_trans h₁ (Rat.le_trans h₂ (le_of_same ?_))
      grind
    have b := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 (all P hP).1) (Rat.mul_nonneg t₀ (Rat.mul_nonneg t₀ t₀))
    refine Rat.le_trans a (Rat.le_trans b (le_of_same ?_))
    rw [Rat.natCast_mul, Rat.natCast_mul, Rat.natCast_mul]
    show _ = (rate : Rat) * ((nth ((checks d).idxOf P) V : Nat) * t)
    generalize (nth ((checks d).idxOf P) V : Rat) = v
    rw [show (s : Rat) * s * rate * v * (t * (t * t)) = (s * t) * (s * t) * (rate * (v * t)) by grind, st]; grind
  · rw [begins, Rat.natCast_add, Rat.add_mul, Rat.add_comm (_ * _)]
    refine add_le ?_ ?_
    · have h : rsum (nearErrors W d) (fun e => e.1 * (y ^ e.2.1 * listed d s V e.2.2)) ≤ (nsum (nearErrors W d) fun e =>
          e.1 * fine s num den e.2.1 * nth (slot d (some e.2.2)) (s :: V) : Nat) * (t * t) := by
        rw [nsum_cast, Rat.mul_comm, ← rsum_mul]
        refine rsum_le fun e _ => ?_
        rw [Rat.natCast_mul, Rat.natCast_mul]
        have := Rat.mul_le_mul_of_nonneg_left (Rat.mul_le_mul_of_nonneg_right (up e.2.1) (listed₀ e.2.2)) (Rat.natCast_nonneg (a := e.1))
        refine Rat.le_trans this (le_of_same ?_)
        show _ * (_ * ((nth (slot d (some e.2.2)) (s :: V) : Nat) * t)) = _
        grind
      refine Rat.le_trans h (le_of_same ?_)
      rw [Rat.natCast_mul]
      show _ = (s : Rat) * _ * (t * (t * t))
      generalize ((nsum (nearErrors W d) _ : Nat) : Rat) = v
      rw [show (s : Rat) * v * (t * (t * t)) = s * t * (v * (t * t)) by grind, st, Rat.one_mul]
    · rw [nsum_cast, Rat.mul_comm, ← rsum_mul]
      refine rsum_le fun Q _ => ?_
      have h₁ := Rat.mul_le_mul_of_nonneg_left (leave_le Q) (Rat.pow_nonneg (n := W.near Q.1) y₀)
      have h₂ := Rat.mul_le_mul_of_nonneg_right (up (W.near Q.1)) (out₀ Q)
      rw [Rat.natCast_mul]
      refine Rat.le_trans h₁ (Rat.le_trans h₂ (le_of_same ?_))
      show _ = t * (t * t) * _
      grind

/-! ## What the kernel computes -/

/-- How far the kernel goes: up to `errors` errors, one number for each.  More errors count `(num / den) ^ load`, with gaps up to
`layers` layers one by one; `turns` and `high` are for the numbers `V`. -/
structure Reach where
  errors : Nat
  num : Nat := 7
  den : Nat := 10
  layers : Nat := 12
  turns : Nat := 12
  high : Nat := 1

/-- The number `Z` with room for `w` bits.  Any large one would do, but not a power of 2: the kernel finds numbers that it has seen by their last
64 bits, and these would be zero for all multiples of `Z`. -/
def room (w : Nat) : Nat := 2 ^ w + 11400714819323198485

/-- The unit for more errors. -/
def grain : Nat := 2 ^ 64 + 13

/-- The end for one layer: the ways with up to `M` errors, and all others. -/
noncomputable def layerSum (M : Nat) (N : List Nat) (q x : Rat) (rate start : Rat) : Rat :=
  rsum (List.range M) (fun n => q ^ (n + 1) * (nth n N : Nat)) + q * x * start * ((q * x * rate) ^ M * (1 - q * x * rate)⁻¹)

/-- **The weights 5, 6 and 4**: 5 for each step to another level, 6 for a step to another check of the same level, 4 for a step in time and for each
step at a side.  They are close to the best ones for every distance from 3 to 13. -/
def uneven : Weights where
  mid := [5, 5, 5, 5, 4, 6]
  side := 4
  level := 5
  time := 4
  main := [(1, -6), (1, 0), (-5, 6), (-5, 0)]
  flat := [(1, -6), (5, -6)]

/-- A limit for the ways with `n + 1` errors: `(den / num) ^ m · rate ^ n · start / s ^ 3`, rounded up. -/
def atMost (s : Nat) (E : Reach) (top rate start n : Nat) : Nat :=
  E.den ^ ((n + 1) * top) * (rate ^ n * start) / (E.num ^ ((n + 1) * top) * (s * (s * s))) + 1

variable (W d) in
/-- What the kernel computes: the ways with up to `M` errors, one number for all others, and that they are at most `c` for one layer. -/
noncomputable def Fits (E : Reach) (p₀ c : Rat) : Bool :=
  force E.errors fun M => force grain fun s => force W.top fun top => force (M * top / W.time) fun T => force E.layers fun U =>
  force (2 * s * (E.num ^ W.time) ^ (U + 1) / ((E.den ^ W.time) ^ U * (E.den ^ W.time - E.num ^ W.time)) + 1) fun R =>
  decide (W.Good ∧ 2 * top < 4294967296 ∧ (d + 1) / 2 ≤ M + 1 ∧ M * top < W.time * (T + 1) ∧ 0 < p₀ ∧ 0 < E.num ∧ E.num ≤ E.den ∧
    ((E.num : Rat) / E.den) ^ W.time < 1 ∧
    2 * ((((E.num : Rat) / E.den) ^ W.time) ^ (U + 1) * (1 - ((E.num : Rat) / E.den) ^ W.time)⁻¹) * s ≤ R) &&
  table W d U fun G =>
  links W d (fun g => fine s E.num E.den g) (fun x => x + R) G fun L K N near far =>
  settle s L K far E.turns ((checks d).map fun _ => s * E.high) fun V => again s L K V fun out come =>
  force (most (s * s) come V) fun rate => force (dot near out (s * gather (s :: V) N 0)) fun start =>
  pass (s * s * rate) come V far &&
  force (room (Nat.log2 (atMost s E top rate start (M - 1)) + 1)) fun Z =>
  ((List.range M).all fun n => Nat.blt (atMost s E top rate start n + 1) Z) &&
  force (Z ^ (M * top + 1)) fun B => table W d T fun G => each (fun a k => force a k) (numbers W d M Z B G) fun A =>
  each (fun n k => force (nth n A % Z ^ ((n + 1) * top + 1) % (Z - 1)) k) (List.range M) fun N =>
  ((List.range ((d + 1) / 2 - 1)).all fun n => Nat.beq (nth n N) 0) &&
  decide (p₀ / 15 * ((E.den : Rat) / E.num) ^ top * rate < 1 ∧
    layerSum M N (p₀ / 15) (((E.den : Rat) / E.num) ^ top) rate (start * ((s : Rat)⁻¹ * ((s : Rat)⁻¹ * (s : Rat)⁻¹))) ≤ c)

private theorem each_self (l : List Nat) {γ : Type} (k : List Nat → γ) : each (fun a k => force a k) l k = k l := by
  rw [each_eq (g := fun a => a) (fun _ _ => force_eq _ _), List.map_id']

private theorem again_eq (s : Nat) {γ : Type} (u v : Nat → Nat) (V : List Nat) (k : List Nat → List Nat → γ) :
    again s (linksOf W d u) (hopsOf W d T u v) V k = k ((checks d).map fun Q => nsum (errors W d Q) fun e => e.1 * u e.2.1 * nth (slot d e.2.2) (s :: V))
      ((checks d).map fun P => nsum (checks d) fun Q => hop W T u v P Q * nsum (errors W d Q) fun e => e.1 * u e.2.1 * nth (slot d e.2.2) (s :: V)) := by
  rw [again, each_eq (g := fun l => gather (s :: V) l 0) fun a k => force_eq .., each_eq (g := fun row => dot row _ 0) fun a k => force_eq ..]
  simp only [linksOf, hopsOf, List.map_map, Function.comp_def, gather_map, dot_map, Nat.add_zero]

private theorem settle_some (s : Nat) (L : List (List (Nat × Nat))) (K : List (List Nat)) (far : List Nat) {γ : Type} (n : Nat) :
    ∀ V, ∃ V', ∀ k : List Nat → γ, settle s L K far n V k = k V' := by
  have two (c : Nat) (F : List Nat) : ∀ U : List Nat, ∃ V', ∀ k : List Nat → γ, (F.rec (fun _ k => k [])
      (fun f _ more U k => List.rec (k []) (fun u U _ => force (larger u (f / c + 1)) fun v => more U fun l => k (v :: l)) U) : List Nat → (List Nat → γ) → γ) U k = k V' := by
    induction F with
    | nil => exact fun _ => ⟨[], fun _ => rfl⟩
    | cons f F ih =>
      intro U
      cases U with
      | nil => exact ⟨[], fun _ => rfl⟩
      | cons u U =>
        obtain ⟨V', h⟩ := ih U
        exact ⟨larger u (f / c + 1) :: V', fun k => (force_eq ..).trans (h _)⟩
  induction n with
  | zero => exact fun V => ⟨V, fun _ => rfl⟩
  | succ n ih =>
    intro V
    let F := K.map fun row => dot row (L.map fun l => gather (s :: V) l 0) 0
    obtain ⟨V₁, h₁⟩ := two (s * s * most (s * s) F V) F far
    obtain ⟨V₂, h₂⟩ := ih V₁
    refine ⟨V₂, fun k => ?_⟩
    rw [settle, again, each_eq (g := fun l => gather (s :: V) l 0) fun a k => force_eq .., each_eq (g := fun row => dot row _ 0) fun a k => force_eq .., force_eq]
    exact (h₁ _).trans (h₂ k)

private theorem atMost_ge {s : Nat} (s₀ : 0 < s) {E : Reach} (num₀ : 0 < E.num) {top rate start n : Nat} :
    ((E.den : Rat) / E.num) ^ ((n + 1) * top) * ((rate : Rat) ^ n * (start * ((s : Rat)⁻¹ * ((s : Rat)⁻¹ * (s : Rat)⁻¹)))) ≤
      (atMost s E top rate start n : Nat) := by
  unfold atMost
  generalize (n + 1) * top = m
  have pos : 0 < E.num ^ m * (s * (s * s)) := Nat.mul_pos (Nat.pow_pos num₀) (Nat.mul_pos s₀ (Nat.mul_pos s₀ s₀))
  have pos' : (0 : Rat) < (E.num ^ m * (s * (s * s)) : Nat) := by exact_mod_cast pos
  have s' : (s : Rat) ≠ 0 := Rat.ne_of_gt (by exact_mod_cast s₀)
  have num' : (E.num : Rat) ≠ 0 := Rat.ne_of_gt (by exact_mod_cast num₀)
  have lt := Nat.lt_mul_div_succ (E.den ^ m * (rate ^ n * start)) pos
  refine Rat.le_of_mul_le_mul_right ?_ pos'
  refine Rat.le_trans (le_of_same ?_) (Rat.le_trans (Rat.natCast_le_natCast.2 (Nat.le_of_lt lt)) (le_of_same ?_))
  · have power : ((E.den : Rat) / E.num) ^ m * (E.num : Rat) ^ m = (E.den : Rat) ^ m := by
      rw [← mul_pow]; congr 1; grind
    simp only [Rat.natCast_mul, Rat.natCast_pow]
    rw [← power]
    have : (s : Rat)⁻¹ * s = 1 := Rat.inv_mul_cancel _ s'
    generalize (s : Rat)⁻¹ = t at this
    generalize ((E.den : Rat) / E.num) ^ m = u
    rw [show u * ((rate : Rat) ^ n * (start * (t * (t * t)))) * ((E.num : Rat) ^ m * (s * (s * s))) =
      u * (E.num : Rat) ^ m * ((rate : Rat) ^ n * start) * ((t * s) * ((t * s) * (t * s))) by grind, this]
    grind
  · rw [Rat.natCast_mul, Rat.mul_comm]

variable (W d) in
/-- The same computation without a `p₀`, for any use `k` of its three results: the ways with `n + 1` errors for each `n < M`, and `rate` and `start` for all
others. -/
noncomputable def Counted (E : Reach) (k : List Nat → Nat → Nat → Bool) : Bool :=
  force E.errors fun M => force grain fun s => force W.top fun top => force (M * top / W.time) fun T => force E.layers fun U =>
  force (2 * s * (E.num ^ W.time) ^ (U + 1) / ((E.den ^ W.time) ^ U * (E.den ^ W.time - E.num ^ W.time)) + 1) fun R =>
  decide (W.Good ∧ 2 * top < 4294967296 ∧ (d + 1) / 2 ≤ M + 1 ∧ M * top < W.time * (T + 1) ∧ 0 < E.num ∧ E.num ≤ E.den ∧
    ((E.num : Rat) / E.den) ^ W.time < 1 ∧
    2 * ((((E.num : Rat) / E.den) ^ W.time) ^ (U + 1) * (1 - ((E.num : Rat) / E.den) ^ W.time)⁻¹) * s ≤ R) &&
  table W d U fun G =>
  links W d (fun g => fine s E.num E.den g) (fun x => x + R) G fun L K N near far =>
  settle s L K far E.turns ((checks d).map fun _ => s * E.high) fun V => again s L K V fun out come =>
  force (most (s * s) come V) fun rate => force (dot near out (s * gather (s :: V) N 0)) fun start =>
  pass (s * s * rate) come V far &&
  force (room (Nat.log2 (atMost s E top rate start (M - 1)) + 1)) fun Z =>
  ((List.range M).all fun n => Nat.blt (atMost s E top rate start n + 1) Z) &&
  force (Z ^ (M * top + 1)) fun B => table W d T fun G => each (fun a k => force a k) (numbers W d M Z B G) fun A =>
  each (fun n k => force (nth n A % Z ^ ((n + 1) * top + 1) % (Z - 1)) k) (List.range M) fun N =>
  ((List.range ((d + 1) / 2 - 1)).all fun n => Nat.beq (nth n N) 0) && k N rate start

/-- The three results are good for every `p` and `c` that they satisfy. -/
theorem Counted.fits {E : Reach} {k : List Nat → Nat → Nat → Bool} (H : Counted W d E k = true) {p c : Rat} (pos : 0 < p)
    (use : ∀ N rate start, k N rate start = true → p / 15 * ((E.den : Rat) / E.num) ^ W.top * rate < 1 ∧
      layerSum E.errors N (p / 15) (((E.den : Rat) / E.num) ^ W.top) rate (start * ((grain : Rat)⁻¹ * ((grain : Rat)⁻¹ * (grain : Rat)⁻¹))) ≤ c) :
    Fits W d E p c = true := by
  rw [Counted, force_eq, force_eq, force_eq, force_eq, force_eq, force_eq, table_eq, links_eq, Bool.and_eq_true, decide_eq_true_eq] at H
  rw [Fits, force_eq, force_eq, force_eq, force_eq, force_eq, force_eq, table_eq, links_eq, Bool.and_eq_true, decide_eq_true_eq]
  obtain ⟨⟨good, light, long, wide, rest⟩, H⟩ := H
  refine ⟨⟨good, light, long, wide, pos, rest⟩, ?_⟩
  clear good light long wide rest
  generalize 2 * grain * (E.num ^ W.time) ^ (E.layers + 1) / ((E.den ^ W.time) ^ E.layers * (E.den ^ W.time - E.num ^ W.time)) + 1 = R at H ⊢
  obtain ⟨V, settled⟩ := settle_some (γ := Bool) grain (linksOf W d (fine grain E.num E.den)) (hopsOf W d E.layers (fine grain E.num E.den) (· + R))
    (farsOf W d (fine grain E.num E.den)) E.turns ((checks d).map fun _ => grain * E.high)
  rw [settled] at H ⊢; clear settled
  rw [again_eq, force_eq, force_eq] at H ⊢
  rw [Bool.and_eq_true, force_eq, force_eq, table_eq, each_self, each_eq (g := fun n => nth n _ % _ % _) fun _ _ => force_eq ..,
    Bool.and_eq_true, Bool.and_eq_true] at H ⊢
  obtain ⟨check, few, zero, last⟩ := H
  exact ⟨check, few, zero, decide_eq_true (use _ _ _ last)⟩

/-- **The numbers that the kernel reads off are the ways**, if `Z` is large enough for them. -/
theorem read_ways {E : Reach} {T rate start Z : Nat} {V : Check → Rat} (odd : d % 2 = 1) (hd : 3 ≤ d) (num₀ : 0 < E.num) (le : E.num ≤ E.den)
    (fades : Fades W d ((E.num : Rat) / E.den) rate (start * ((grain : Rat)⁻¹ * ((grain : Rat)⁻¹ * (grain : Rat)⁻¹))) V)
    (few : ∀ n ∈ List.range E.errors, Nat.blt (atMost grain E W.top rate start n + 1) Z = true) {n : Nat} (hn : n < E.errors) :
    nth n ((List.range E.errors).map fun n => nth n (numbers W d E.errors Z (Z ^ (E.errors * W.top + 1)) (tableOf W d T)) % Z ^ ((n + 1) * W.top + 1) % (Z - 1)) =
      ways W d T (fun g => if g ≤ (n + 1) * W.top then 1 else 0) n := by
  have num' : (0 : Rat) < E.num := by exact_mod_cast num₀
  have den' : (0 : Rat) < E.den := by exact_mod_cast Nat.lt_of_lt_of_le num₀ le
  have x₀ : (0 : Rat) ≤ E.den / E.num := by rw [Rat.div_def]; exact Rat.mul_nonneg (Rat.le_of_lt den') (Rat.le_of_lt (Rat.inv_pos.2 num'))
  have y₁ : (E.num : Rat) / E.den ≤ 1 := by
    rw [Rat.div_def, ← Rat.mul_inv_cancel _ (Rat.ne_of_gt den')]
    exact Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 le) (Rat.le_of_lt (Rat.inv_pos.2 den'))
  have xy : (E.den : Rat) / E.num * (E.num / E.den) = 1 := by have := Rat.ne_of_gt num'; have := Rat.ne_of_gt den'; grind
  have cast : ((ways W d T (fun g => if g ≤ (n + 1) * W.top then 1 else 0) n : Nat) : Rat) = crossing W d T (upto ((n + 1) * W.top)) n := by
    rw [ways_cast]; congr 1; funext g; unfold upto; split <;> rfl
  have small : ways W d T (fun g => if g ≤ (n + 1) * W.top then 1 else 0) n + 1 < Z := by
    have few := few n (List.mem_range.2 hn)
    rw [Nat.blt_eq] at few
    refine Nat.lt_of_le_of_lt (Nat.add_le_add_right (Rat.natCast_le_natCast.1 ?_) 1) few
    rw [cast]
    exact Rat.le_trans (crossing_upto fades odd (by omega) x₀ y₁ xy T n ((n + 1) * W.top)) (atMost_ge (by decide) num₀)
  rw [nth_map _ _ hn]
  exact (ways_numbers odd (by omega) hn (Nat.mul_le_mul_right _ hn) small).symm

/-- **From the kernel's answer to the sum over all numbers of errors**, for every `p ≤ p₀`. -/
theorem sum_numbers {E : Reach} {p₀ c : Rat} (H : Fits W d E p₀ c = true) (odd : d % 2 = 1) (hd : 3 ≤ d) {p : Rat} (p₁ : 0 ≤ p) (p₂ : p ≤ p₀)
    {way : Nat → Rat} (way₀ : ∀ n, 0 ≤ way n) (way_le : ∀ n, ∃ J, way n ≤ crossing W d J (upto ((n + 1) * W.top)) n) (K : Nat) :
    rsum (List.range K) (fun n => (p / 15) ^ (n + 1) * way n) ≤ c * (p / p₀) ^ ((d + 1) / 2) := by
  rw [Fits, force_eq, force_eq, force_eq, force_eq, force_eq, force_eq, table_eq, links_eq, Bool.and_eq_true, decide_eq_true_eq] at H
  obtain ⟨⟨-, -, long, wide, pos, num₀, le, Y₁, rest⟩, H⟩ := H
  generalize E.errors * W.top / W.time = T at wide rest H
  generalize 2 * grain * (E.num ^ W.time) ^ (E.layers + 1) / ((E.den ^ W.time) ^ E.layers * (E.den ^ W.time - E.num ^ W.time)) + 1 = R at rest H
  obtain ⟨V, settled⟩ := settle_some (γ := Bool) grain (linksOf W d (fine grain E.num E.den)) (hopsOf W d E.layers (fine grain E.num E.den) (· + R))
    (farsOf W d (fine grain E.num E.den)) E.turns ((checks d).map fun _ => grain * E.high)
  rw [settled] at H; clear settled
  rw [again_eq, force_eq, force_eq] at H
  generalize most _ _ _ = rate at H
  rw [Bool.and_eq_true, force_eq, force_eq, table_eq, each_self, each_eq (g := fun n => nth n _ % _ % _) fun _ _ => force_eq ..,
    Bool.and_eq_true, Bool.and_eq_true, List.all_eq_true, List.all_eq_true, decide_eq_true_eq] at H
  obtain ⟨check, few, zero, fade, sum⟩ := H
  have s₀ : 0 < grain := by decide
  have den₀ : 0 < E.den := Nat.lt_of_lt_of_le num₀ le
  have fades := fades_listed (W := W) (d := d) (T := E.layers) s₀ den₀ le Y₁ rest (pass_spec check)
  have start_eq : dot (endsOf W d fun g => fine grain E.num E.den g) ((checks d).map fun Q =>
      nsum (errors W d Q) fun e => e.1 * fine grain E.num E.den e.2.1 * nth (slot d e.2.2) (grain :: V))
      (grain * gather (grain :: V) (nearOf W d fun g => fine grain E.num E.den g) 0) = begins W d grain E.num E.den V := by
    simp only [endsOf, nearOf, gather_map, dot_map, Nat.add_zero]; rfl
  rw [start_eq] at sum few zero
  have start₀ : (0 : Rat) ≤ begins W d grain E.num E.den V * ((grain : Rat)⁻¹ * ((grain : Rat)⁻¹ * (grain : Rat)⁻¹)) :=
    Rat.mul_nonneg Rat.natCast_nonneg (by decide +kernel)
  have num' : (0 : Rat) < E.num := by exact_mod_cast num₀
  have den' : (0 : Rat) < E.den := by exact_mod_cast den₀
  have x₀ : (0 : Rat) ≤ E.den / E.num := by rw [Rat.div_def]; exact Rat.mul_nonneg (Rat.le_of_lt den') (Rat.le_of_lt (Rat.inv_pos.2 num'))
  have y₁ : (E.num : Rat) / E.den ≤ 1 := by
    rw [Rat.div_def, ← Rat.mul_inv_cancel _ (Rat.ne_of_gt den')]
    exact Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 le) (Rat.le_of_lt (Rat.inv_pos.2 den'))
  have xy : (E.den : Rat) / E.num * (E.num / E.den) = 1 := by have := Rat.ne_of_gt num'; have := Rat.ne_of_gt den'; grind
  have cast : ∀ m n, ((ways W d T (fun g => if g ≤ m then 1 else 0) n : Nat) : Rat) = crossing W d T (upto m) n := fun m n => by
    rw [ways_cast]; congr 1; funext g; unfold upto; split <;> rfl
  generalize room _ = Z at few zero sum
  have value : ∀ n < E.errors, nth n ((List.range E.errors).map fun n => nth n (numbers W d E.errors Z (Z ^ (E.errors * W.top + 1)) (tableOf W d T)) %
      Z ^ ((n + 1) * W.top + 1) % (Z - 1)) = ways W d T (fun g => if g ≤ (n + 1) * W.top then 1 else 0) n := fun n hn => read_ways odd hd num₀ le fades few hn
  let N (n : Nat) : Rat := if n < E.errors then (ways W d T (fun g => if g ≤ (n + 1) * W.top then 1 else 0) n : Nat) else 0
  refine sum_fades (count := N) odd hd long fades start₀ x₀ y₁ xy (fun n hn J => ?_) (fun n hn => ?_) pos fade ?_ p₁ p₂ way₀ way_le K
  · refine Rat.le_trans (crossing_cut (upto_nonneg _) (fun g hg => if_neg (Nat.not_le.2 hg)) (T := T)
      (Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ hn) wide) n) (le_of_same ?_)
    simp only [N]; rw [if_pos hn, cast]
  · simp only [N]; split
    · next lt =>
      have := zero n (List.mem_range.2 (by omega))
      rw [Nat.beq_eq, value n lt] at this
      rw [this]; rfl
    · rfl
  · refine Rat.le_trans (le_of_same ?_) sum
    rw [layerSum]
    refine congrArg (· + _) (rsum_congr fun n hn => ?_)
    have hn := List.mem_range.1 hn
    simp only [N]; rw [if_pos hn, value n hn]

/-- Another use of the same three results. -/
theorem Counted.mono {E : Reach} {k k' : List Nat → Nat → Nat → Bool} (h : ∀ N rate start, k N rate start = true → k' N rate start = true)
    (H : Counted W d E k = true) : Counted W d E k' = true := by
  rw [Counted, force_eq, force_eq, force_eq, force_eq, force_eq, force_eq, table_eq, links_eq, Bool.and_eq_true] at H ⊢
  refine ⟨H.1, ?_⟩
  obtain ⟨-, H⟩ := H
  generalize 2 * grain * (E.num ^ W.time) ^ (E.layers + 1) / ((E.den ^ W.time) ^ E.layers * (E.den ^ W.time - E.num ^ W.time)) + 1 = R at H ⊢
  obtain ⟨V, settled⟩ := settle_some (γ := Bool) grain (linksOf W d (fine grain E.num E.den)) (hopsOf W d E.layers (fine grain E.num E.den) (· + R))
    (farsOf W d (fine grain E.num E.den)) E.turns ((checks d).map fun _ => grain * E.high)
  rw [settled] at H ⊢; clear settled
  rw [again_eq, force_eq, force_eq] at H ⊢
  rw [Bool.and_eq_true, force_eq, force_eq, table_eq, each_self, each_eq (g := fun n => nth n _ % _ % _) fun _ _ => force_eq ..,
    Bool.and_eq_true, Bool.and_eq_true] at H ⊢
  exact ⟨H.1, H.2.1, H.2.2.1, h _ _ _ H.2.2.2⟩

/-- **What the numbers mean** that `Counted` gives on: `N` are the ways, however many layers a gap may have. -/
theorem Counted.numbers {E : Reach} {k : List Nat → Nat → Nat → Bool} (H : Counted W d E k = true) (odd : d % 2 = 1) (hd : 3 ≤ d) :
    ∃ (N : List Nat) (rate start T : Nat), k N rate start = true ∧
      ∀ n < E.errors, (∀ J, crossing W d J (upto ((n + 1) * W.top)) n ≤ (nth n N : Nat)) ∧ ((nth n N : Nat) : Rat) = crossing W d T (upto ((n + 1) * W.top)) n := by
  rw [Counted, force_eq, force_eq, force_eq, force_eq, force_eq, force_eq, table_eq, links_eq, Bool.and_eq_true, decide_eq_true_eq] at H
  obtain ⟨⟨-, -, -, wide, num₀, le, Y₁, rest⟩, H⟩ := H
  generalize E.errors * W.top / W.time = T at wide H
  generalize 2 * grain * (E.num ^ W.time) ^ (E.layers + 1) / ((E.den ^ W.time) ^ E.layers * (E.den ^ W.time - E.num ^ W.time)) + 1 = R at rest H
  obtain ⟨V, settled⟩ := settle_some (γ := Bool) grain (linksOf W d (fine grain E.num E.den)) (hopsOf W d E.layers (fine grain E.num E.den) (· + R))
    (farsOf W d (fine grain E.num E.den)) E.turns ((checks d).map fun _ => grain * E.high)
  rw [settled] at H; clear settled
  rw [again_eq, force_eq, force_eq] at H
  generalize most _ _ _ = rate at H
  rw [Bool.and_eq_true, force_eq, force_eq, table_eq, each_self, each_eq (g := fun n => nth n _ % _ % _) fun _ _ => force_eq ..,
    Bool.and_eq_true, Bool.and_eq_true, List.all_eq_true] at H
  obtain ⟨check, few, -, last⟩ := H
  have fades := fades_listed (W := W) (d := d) (T := E.layers) (by decide) (Nat.lt_of_lt_of_le num₀ le) le Y₁ rest (pass_spec check)
  have start_eq : dot (endsOf W d fun g => fine grain E.num E.den g) ((checks d).map fun Q =>
      nsum (errors W d Q) fun e => e.1 * fine grain E.num E.den e.2.1 * nth (slot d e.2.2) (grain :: V))
      (grain * gather (grain :: V) (nearOf W d fun g => fine grain E.num E.den g) 0) = begins W d grain E.num E.den V := by
    simp only [endsOf, nearOf, gather_map, dot_map, Nat.add_zero]; rfl
  rw [start_eq] at few last
  generalize room _ = Z at few last
  have value : ∀ n < E.errors, ((nth n ((List.range E.errors).map fun n => nth n (Memory.numbers W d E.errors Z (Z ^ (E.errors * W.top + 1)) (tableOf W d T)) %
      Z ^ ((n + 1) * W.top + 1) % (Z - 1)) : Nat) : Rat) = crossing W d T (upto ((n + 1) * W.top)) n := fun n hn => by
    rw [read_ways odd hd num₀ le fades few hn, ways_cast]; congr 1; funext g; unfold upto; split <;> rfl
  refine ⟨_, _, _, T, last, fun n hn => ⟨fun J => ?_, value n hn⟩⟩
  rw [value n hn]
  exact crossing_cut (upto_nonneg _) (fun g hg => if_neg (Nat.not_le.2 hg)) (Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ hn) wide) n

theorem fits_good {E : Reach} {p₀ c : Rat} (H : Fits W d E p₀ c = true) : W.Good := by
  rw [Fits, force_eq, force_eq, force_eq, force_eq, force_eq, force_eq, Bool.and_eq_true, decide_eq_true_eq] at H
  exact H.1.1

/-- **From the kernel's answer to the end on the graph**, for every number of rounds and every `p ≤ p₀`. -/
theorem net_numbers {E : Reach} {p₀ c : Rat} (H : Fits W d E p₀ c = true) (odd : d % 2 = 1) (hd : 3 ≤ d) (r : Nat) {p : Rat} (p₁ : 0 ≤ p)
    (p₂ : p ≤ p₀) {Pr : (Choice → Prop) → Rat} (cover : ∀ (𝓕 : List (List Nat)) {A : Choice → Prop},
      (∀ e, A e → ∃ F ∈ 𝓕, F.Nodup ∧ ∀ i ∈ F, e i = true) → Pr A ≤ rsum 𝓕 (wgt fun i => p * price d r i)) :
    Pr ((heavy W d r).Bad 0) ≤ (r + 1) * c * (p / p₀) ^ ((d + 1) / 2) := by
  obtain ⟨K, all⟩ := net_ways (r := r) (fits_good H) odd hd p₁ cover
  have r₀ : (0 : Rat) ≤ r + 1 := by have := Rat.natCast_nonneg (a := r); grind
  have sum := sum_numbers H odd hd p₁ p₂ (way := fun n => crossing W d (d + r) (upto ((n + 1) * W.top)) n) (fun n => crossing_nonneg (upto_nonneg _) n)
    (fun n => ⟨_, Rat.le_refl⟩) K
  refine Rat.le_trans all (Rat.le_trans (Rat.mul_le_mul_of_nonneg_left sum r₀) (le_of_same ?_))
  rw [Rat.mul_assoc]

/-- No weight is too large for the program. -/
theorem fits_light {E : Reach} {p₀ c : Rat} (H : Fits W d E p₀ c = true) : 2 * W.top < 4294967296 := by
  rw [Fits, force_eq, force_eq, force_eq, force_eq, force_eq, force_eq, Bool.and_eq_true, decide_eq_true_eq] at H
  exact H.1.2.1

end Memory

/-- **A memory of the rotated surface code with the noise SD6, decoded by `matching` with the weights `W`**, for one odd distance `d ≥ 3`, every number
of rounds `r ≥ 1` that fits into the memory of the program, and every `p = a / b ≤ p₀`.  The answer is another value than the flip of `Z̄` with
probability at most `(r + 1) · c · (p / p₀) ^ ((d + 1) / 2)`.  The kernel computes one sum for `d`, `W` and `p₀`, and compares it with `c`. -/
theorem memory_count {W : Memory.Weights} {d : Nat} {E : Memory.Reach} {p₀ c : Rat} (H : Memory.Fits W d E p₀ c = true) (r a b long : Nat)
    (odd : d % 2 = 1) (hd : 3 ≤ d) (hr : 1 ≤ r) (pos : 0 < b) (small : a ≤ b) (low : (a : Rat) / b ≤ p₀)
    (fits : 39 * (r + 1) * (d * (d + 1)) + 3 * ((r + 1) * (d ^ 2 - 1)) + long + 11 < 2 ^ 30) (propose : Nat → List Nat) :
    Derives (matching (Memory.heavy W d r).graph (Memory.net d r).n long propose)
      ((memory d r a b).withNoise (Memory.memory_proper odd (by omega) hr pos small))
      ((memory d r a b).withNoise (Memory.memory_proper odd (by omega) hr pos small)).otherAnswer .le
      ((r + 1) * c * (a / b / p₀) ^ ((d + 1) / 2)) := by
  have light := Memory.fits_light H
  exact Memory.matching_end (w := fun i => W.weight d ((Memory.steps d r).getD i default))
    (fun i => by have := Memory.weight_le (W := W) (d := d) ((Memory.steps d r).getD i default); (try dsimp only); omega) odd (by omega) hr pos small fits
    (Memory.net_numbers H odd hd r (ratio_nonneg a b) low fun 𝓕 _ hA => (Memory.memory_coupling odd (by omega) hr pos small).cover 𝓕 hA) propose

end LerProof
