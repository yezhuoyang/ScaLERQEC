import LerProof.EveryInside
import LerProof.EverySure
import LerProof.EveryWays
/-!
# The ways inside a short memory, as the kernel computes them

`inside s` needs a number for each check in each of the `s + 1` layers.  The gap from one check to another one depends only on the difference of their places, so the
sum over all gaps is one product of two large numbers: `Σ F q · V ^ q` for the errors, and `Σ z ^ gap δ · V ^ (o - δ)` for the gaps.  Its digits to the base `V` are the
sums for the next error.

* `held`: `inside` with sums over the layers `0, …, s` only.
* `spins`: the program, one product for each error.  `spins_eq` says what it computes.
-/
namespace LerProof
open DecoderProof
namespace Memory
open Ways (nsum_comm nsum_le nsum_add nsum_filter nsum_one)
variable {W : Weights} {d s : Nat}

/-! ## Only the layers of the memory -/

section
variable (W d s) (f : Nat → Nat)

/-- `stay` with a sum over the layers `0, …, s`. -/
def hold : Nat → Nat → Option (Check × Nat) → Nat
  | 0, g, none => f g
  | 0, g, some P => f (g + W.far d P.1.1)
  | _ + 1, _, none => 0
  | n + 1, g, some P => nsum (checks d) fun Q => nsum (List.range (s + 1)) fun u => nsum (moves W d Q) fun m => within s u m *
      hold n (g + W.gap ((Q.1 : Int) - P.1.1) ((Q.2 : Int) - P.1.2) (((u + Q.2 : Nat) : Int) - (P.2 + P.1.2 : Nat)) + m.spare) (m.to.map fun R => (R, u + m.up - 1))

/-- `inside` with sums over the layers `0, …, s`. -/
def held (n : Nat) : Nat := nsum (List.range (s + 1)) fun t =>
  nsum (nearMoves W d) (fun m => within s t m * hold W d s f n m.spare (m.to.map fun R => (R, t))) +
    nsum (checks d) fun Q => nsum (moves W d Q) fun m => within s t m * hold W d s f n (W.near Q.1 + m.spare) (m.to.map fun R => (R, t + m.up - 1))
end

/-- A sum over many numbers, of which only `k, …, k + s` count. -/
private theorem window {h : Nat → Nat} {k N : Nat} (fits : k + (s + 1) ≤ N) (out : ∀ j, j < k ∨ k + s < j → h j = 0) :
    nsum (List.range N) h = nsum (List.range (s + 1)) fun u => h (k + u) := by
  obtain ⟨b, rfl⟩ : ∃ b, N = k + (s + 1) + b := ⟨N - (k + (s + 1)), by omega⟩
  rw [List.range_add, nsum_append, List.range_add, nsum_append, nsum_map', nsum_map']
  rw [nsum_zero (l := List.range k) fun j hj => out j (.inl (List.mem_range.1 hj)), nsum_zero (l := List.range b) fun j _ => out _ (.inr (by omega))]
  omega

theorem within_out {t : Int} {m : Move} (h : ¬ ((0 ≤ t ∧ t ≤ s) ∧ 0 ≤ t + m.up - 1 ∧ t + m.up - 1 ≤ s)) : within s t m = 0 := if_neg h

private theorem nsum_const {α : Type} (l : List α) (c : Nat) : nsum l (fun _ => c) = l.length * c := by
  induction l with
  | nil => exact (Nat.zero_mul c).symm
  | cons a l ih => rw [nsum_cons, ih, List.length_cons, Nat.succ_mul, Nat.add_comm]

theorem moves_seen {Q : Check} (hQ : Q ∈ checks d) {m : Move} (hm : m ∈ moves W d Q) {R : Check} (h : m.to = some R) : R ∈ checks d :=
  errors_seen (W := W) hQ (e := (m.fee, m.spare, m.to)) (by rw [errors_moves]; exact List.mem_map.2 ⟨m, hm, rfl⟩) R h

theorem nearMoves_seen (odd : d % 2 = 1) (hd : 2 ≤ d) {m : Move} (hm : m ∈ nearMoves W d) : ∃ R ∈ checks d, m.to = some R := by
  have h : (m.fee, m.spare, m.to) ∈ (nearErrors W d).map fun e => (e.1, e.2.1, some e.2.2) := by rw [near_moves]; exact List.mem_map.2 ⟨m, hm, rfl⟩
  obtain ⟨e, he, same⟩ := List.mem_map.1 h
  exact ⟨e.2.2, near_seen odd hd he, (congrArg (·.2.2) same).symm⟩

theorem stay_hold {J : Nat} (hJ : s + d ≤ J) (f : Nat → Nat) (n : Nat) : ∀ g (o : Option (Check × Nat)), (∀ P, o = some P → P.2 ≤ s ∧ P.1 ∈ checks d) →
    stay W d (within s) J f n g (o.map fun P => (P.1, (P.2 : Int))) = hold W d s f n g o := by
  induction n with
  | zero => intro g o _; cases o <;> rfl
  | succ n ih =>
    intro g o ho
    cases o with
    | none => rfl
    | some P =>
      obtain ⟨t_le, hP⟩ := ho P rfl
      have a_le : P.1.2 ≤ d := by have := (mem_checks.1 hP).2.2; simp only [Column] at this; omega
      simp only [Option.map_some, stay, hold]
      refine nsum_congr fun Q hQ => ?_
      have Q_le : Q.2 ≤ d := by have := (mem_checks.1 hQ).2.2; simp only [Column] at this; omega
      rw [nsum_comm (List.range (s + 1))]
      refine nsum_congr fun m hm => ?_
      rw [window (s := s) (k := J + Q.2 - P.1.2 - P.2) (by omega) fun j hj => by rw [within_out (by omega), Nat.zero_mul]]
      refine nsum_congr fun u _ => ?_
      rw [show (P.2 : Int) + (((J + Q.2 - P.1.2 - P.2 + u : Nat) : Int) - J) - ((Q.2 : Int) - P.1.2) = (u : Int) by omega,
        show (((J + Q.2 - P.1.2 - P.2 + u : Nat) : Int) - J) = ((u + Q.2 : Nat) : Int) - (P.2 + P.1.2 : Nat) by omega]
      by_cases c : (0 ≤ (u : Int) ∧ (u : Int) ≤ s) ∧ 0 ≤ (u : Int) + m.up - 1 ∧ (u : Int) + m.up - 1 ≤ s
      · refine congrArg _ ?_
        rw [← ih, Option.map_map]
        · refine congrArg _ (congrArg (Option.map · _) (funext fun R => ?_))
          simp only [Function.comp_def, Prod.mk.injEq, true_and]; omega
        · intro R hR
          obtain ⟨R', hR', rfl⟩ := Option.map_eq_some_iff.1 hR
          exact ⟨by simp only; omega, moves_seen hQ hm hR'⟩
      · rw [within_out c, Nat.zero_mul, Nat.zero_mul]

theorem inside_held (odd : d % 2 = 1) (hd : 2 ≤ d) {J : Nat} (hJ : s + d ≤ J) (f : Nat → Nat) (n : Nat) : inside W d s J f n = held W d s f n := by
  refine nsum_congr fun t ht => ?_
  have ht := List.mem_range.1 ht
  rw [departs]
  refine congr (congrArg _ (nsum_congr fun m hm => ?_)) (nsum_congr fun Q hQ => nsum_congr fun m hm => ?_)
  · obtain ⟨R, hR, e⟩ := nearMoves_seen odd hd hm
    rw [← stay_hold hJ, Option.map_map]; · rfl
    intro P hP
    rw [e] at hP; cases hP
    exact ⟨by simp only; omega, hR⟩
  · by_cases c : (0 ≤ (t : Int) ∧ (t : Int) ≤ s) ∧ 0 ≤ (t : Int) + m.up - 1 ∧ (t : Int) + m.up - 1 ≤ s
    · refine congrArg _ ?_
      rw [← stay_hold hJ, Option.map_map]
      · refine congrArg _ (congrArg (Option.map · _) (funext fun R => ?_))
        simp only [Function.comp_def, Prod.mk.injEq, true_and]; omega
      · intro R hR
        obtain ⟨R', hR', rfl⟩ := Option.map_eq_some_iff.1 hR
        exact ⟨by simp only; omega, moves_seen hQ hm hR'⟩
    · rw [within_out c, Nat.zero_mul, Nat.zero_mul]

theorem inside_ways (J : Nat) (f : Nat → Nat) (n : Nat) : inside W d s J f n ≤ (s + 1) * ways W d J f n := by
  have := nsum_le (l := List.range (s + 1)) fun (t : Nat) _ => departs_ways (W := W) (d := d) (ρ := within s) (J := J) (f := f)
    (fun t m => by unfold within; split <;> omega) n t
  rw [nsum_const, List.length_range] at this
  exact this

/-- `hold` and `held` are sums with the same loads for every `f`. -/
theorem hold_adds (n : Nat) : ∀ g o, Adds fun f => hold W d s f n g o := by
  induction n with
  | zero => intro g o; cases o <;> exact .one _
  | succ n ih =>
    intro g o
    cases o with
    | none => exact .zero
    | some P => exact .sum _ fun Q _ => .sum _ fun u _ => .sum _ fun m _ => .times _ (ih _ _)

theorem held_adds (n : Nat) : Adds fun f => held W d s f n :=
  .sum _ fun _ _ => .add (.sum _ fun _ _ => .times _ (hold_adds n _ _)) (.sum _ fun _ _ => .sum _ fun _ _ => .times _ (hold_adds n _ _))

theorem hold_power (z n : Nat) : ∀ g o, hold W d s (z ^ ·) n g o = z ^ g * hold W d s (z ^ ·) n 0 o := by
  induction n with
  | zero => intro g o; cases o <;> simp [hold, Nat.pow_add]
  | succ n ih =>
    intro g o
    cases o with
    | none => rfl
    | some P =>
      simp only [hold]
      rw [← nsum_mul]; refine nsum_congr fun Q _ => ?_
      rw [← nsum_mul]; refine nsum_congr fun u _ => ?_
      rw [← nsum_mul]; refine nsum_congr fun m _ => ?_
      rw [Nat.mul_left_comm]; refine congrArg _ ?_
      rw [ih, ih (0 + _ + _), Nat.zero_add, Nat.add_assoc g, Nat.pow_add, Nat.mul_assoc]

/-! ## Three sums and three lists -/

/-- The sum over a box. -/
def nsum3 (A B C : Nat) (F : Nat → Nat → Nat → Nat) : Nat := nsum (List.range A) fun i => nsum (List.range B) fun j => nsum (List.range C) fun k => F i j k

theorem nsum3_congr {A B C : Nat} {F G : Nat → Nat → Nat → Nat} (h : ∀ i < A, ∀ j < B, ∀ k < C, F i j k = G i j k) : nsum3 A B C F = nsum3 A B C G :=
  nsum_congr fun i hi => nsum_congr fun j hj => nsum_congr fun k hk => h i (List.mem_range.1 hi) j (List.mem_range.1 hj) k (List.mem_range.1 hk)

theorem nsum3_mul (c A B C : Nat) (F : Nat → Nat → Nat → Nat) : nsum3 A B C (fun i j k => c * F i j k) = c * nsum3 A B C F := by
  simp only [nsum3, nsum_mul]

theorem nsum3_le {A B C m : Nat} {F : Nat → Nat → Nat → Nat} (h : ∀ i < A, ∀ j < B, ∀ k < C, F i j k ≤ m) : nsum3 A B C F ≤ A * B * C * m := by
  have := nsum_le (l := List.range A) fun i hi => nsum_le (l := List.range B) fun j hj => nsum_le (l := List.range C) fun k hk =>
    h i (List.mem_range.1 hi) j (List.mem_range.1 hj) k (List.mem_range.1 hk)
  simp only [nsum_const, List.length_range] at this
  rw [Nat.mul_assoc, Nat.mul_assoc]; exact this

/-- One place of the box. -/
theorem nsum3_one {A B C a b c : Nat} (ha : a < A) (hb : b < B) (hc : c < C) (F : Nat → Nat → Nat → Nat) :
    nsum3 A B C (fun i j k => if a = i ∧ b = j ∧ c = k then F i j k else 0) = F a b c := by
  have : ∀ i j k, (if a = i ∧ b = j ∧ c = k then F i j k else 0) = if a = i then if b = j then if c = k then F i j k else 0 else 0 else 0 := fun i j k => by
    by_cases h : a = i <;> by_cases h' : b = j <;> by_cases h'' : c = k <;> simp [h, h', h'']
  simp only [nsum3, this]
  have pull (l : List Nat) (p : Prop) [Decidable p] (g : Nat → Nat) : nsum l (fun j => if p then g j else 0) = if p then nsum l g else 0 := by
    split
    · rfl
    · exact nsum_zero fun _ _ => rfl
  simp only [pull]
  rw [nsum_one ha fun i => nsum (List.range B) fun j => if b = j then nsum (List.range C) fun k => if c = k then F i j k else 0 else 0,
    nsum_one hb fun j => nsum (List.range C) fun k => if c = k then F a j k else 0, nsum_one hc fun k => F a b k]

/-- A box of numbers, as a list of lists of lists. -/
def cubeOf (A B C : Nat) (F : Nat → Nat → Nat → Nat) : List (List (List Nat)) :=
  (List.range A).map fun i => (List.range B).map fun j => (List.range C).map fun k => F i j k

/-- The number at a place, and zero outside of the box. -/
noncomputable def look (S : List (List (List Nat))) (i j k : Nat) : Nat := nth k (nths j (nths i S))

private theorem nths_list {α : Type} (l : List (List α)) : ∀ i, nths i l = l.getD i [] := by
  induction l with
  | nil => intro i; cases i <;> rfl
  | cons a l ih => intro i; cases i with
    | zero => rfl
    | succ i => exact (ih i).trans (List.getD_cons_succ ..).symm

theorem look_cube (A B C : Nat) (F : Nat → Nat → Nat → Nat) (i j k : Nat) :
    look (cubeOf A B C F) i j k = if i < A ∧ j < B ∧ k < C then F i j k else 0 := by
  have none {α : Type} (n : Nat) (g : Nat → List α) {i : Nat} (h : ¬ i < n) : nths i ((List.range n).map g) = [] := by
    rw [nths_list, List.getD_eq_getElem?_getD, List.getElem?_eq_none (by simpa using Nat.le_of_not_lt h)]; rfl
  unfold look cubeOf
  by_cases hi : i < A
  · rw [nths_map _ _ hi]
    by_cases hj : j < B
    · rw [nths_map _ _ hj]
      by_cases hk : k < C
      · rw [nth_map _ _ hk, if_pos ⟨hi, hj, hk⟩]
      · rw [nth_getD, List.getD_eq_getElem?_getD, List.getElem?_eq_none (by simpa using Nat.le_of_not_lt hk), if_neg fun h => hk h.2.2]; rfl
    · rw [none _ _ hj, if_neg fun h => hj h.2.1]; rfl
  · rw [none _ _ hi, if_neg fun h => hi h.1]; rfl

/-! ## One number for a box -/

section
variable {γ : Type}

/-- `l[0] + 2 ^ v · l[1] + 2 ^ (2 · v) · l[2] + …` -/
noncomputable def pack (v : Nat) (l : List Nat) : Nat := l.rec 0 fun x _ s => Nat.add x (Nat.shiftLeft s v)

theorem pack_eq (v n : Nat) : ∀ f : Nat → Nat, pack v ((List.range n).map f) = nsum (List.range n) fun j => f j * (2 ^ v) ^ j := by
  induction n with
  | zero => intro f; rfl
  | succ n ih =>
    intro f
    rw [List.range_succ_eq_map, List.map_cons, List.map_map, nsum_cons, nsum_map']
    show f 0 + (pack v ((List.range n).map (f ∘ Nat.succ))) <<< v = _
    rw [ih, Nat.shiftLeft_eq, Nat.mul_comm, ← nsum_mul, Nat.pow_zero, Nat.mul_one]
    refine congrArg _ (nsum_congr fun j _ => ?_)
    simp only [Function.comp_def, Nat.pow_succ]; ac_rfl

/-- The number for a box, with `2 ^ v`, `2 ^ v₁` and `2 ^ v₂` for one step in each direction. -/
noncomputable def planes (v v₁ v₂ : Nat) (S : List (List (List Nat))) (k : Nat → γ) : γ :=
  each (fun plane k => each (fun row k => force (pack v row) k) plane fun l => force (pack v₁ l) k) S fun l => k (pack v₂ l)

/-- The place in the number. -/
def slotIn (d s i j k : Nat) : Nat := (i * (2 * d + 1) + j) * (2 * s + 1) + k

theorem planes_eq (v A B C : Nat) (F : Nat → Nat → Nat → Nat) (k : Nat → γ) :
    planes v (v * (2 * s + 1)) (v * (2 * s + 1) * (2 * d + 1)) (cubeOf A B C F) k = k (nsum3 A B C fun i j l => F i j l * (2 ^ v) ^ slotIn d s i j l) := by
  rw [planes, each_eq (g := fun plane => pack (v * (2 * s + 1)) (plane.map (pack v))) fun plane k => by
    rw [each_eq (g := pack v) fun _ _ => force_eq .., force_eq], cubeOf, List.map_map]
  simp only [Function.comp_def, List.map_map, pack_eq, nsum3]
  refine congrArg k (nsum_congr fun i _ => ?_)
  rw [Nat.mul_comm, ← nsum_mul]; refine nsum_congr fun j _ => ?_
  rw [Nat.mul_comm (nsum _ _), ← nsum_mul, ← nsum_mul]; refine nsum_congr fun l _ => ?_
  have e : (2 ^ v) ^ slotIn d s i j l = (2 ^ (v * (2 * s + 1) * (2 * d + 1))) ^ i * ((2 ^ (v * (2 * s + 1))) ^ j * (2 ^ v) ^ l) := by
    simp only [← Nat.pow_mul, ← Nat.pow_add, slotIn]; congr 1; simp only [Nat.mul_add, Nat.add_mul, Nat.mul_one]; ac_rfl
  rw [e]; ac_rfl

/-- The lowest `n` digits of `P`, to the base `2 ^ v`. -/
noncomputable def parts (v n P : Nat) (k : List Nat → γ) : γ :=
  force (2 ^ v - 1) fun mask => each (fun j k => force (Nat.land (Nat.shiftRight P (Nat.mul j v)) mask) k) (List.range n) k

theorem parts_eq (v n P : Nat) (k : List Nat → γ) : parts v n P k = k ((List.range n).map fun j => P / 2 ^ (j * v) % 2 ^ v) := by
  rw [parts, force_eq, each_eq (g := fun j => P / 2 ^ (j * v) % 2 ^ v) fun j k => ?_]
  rw [force_eq]
  show k ((P >>> (j * v)) &&& (2 ^ v - 1)) = _
  rw [Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow]

/-- The box again, with remainders by `B`. -/
noncomputable def cutCube (v v₁ v₂ a b c B x : Nat) (k : List (List (List Nat)) → γ) : γ :=
  parts v₂ a x fun l => each (fun x k => parts v₁ b x fun l => each (fun x k => parts v c x fun l => each (fun x k => force (x % B) k) l k) l k) l k

theorem cutCube_eq (v v₁ v₂ a b c B x : Nat) (k : List (List (List Nat)) → γ) : cutCube v v₁ v₂ a b c B x k =
    k (cubeOf a b c fun i j l => x / 2 ^ (i * v₂) % 2 ^ v₂ / 2 ^ (j * v₁) % 2 ^ v₁ / 2 ^ (l * v) % 2 ^ v % B) := by
  rw [cutCube, parts_eq, each_eq (g := fun x => (List.range b).map fun j => (List.range c).map fun l => x / 2 ^ (j * v₁) % 2 ^ v₁ / 2 ^ (l * v) % 2 ^ v % B)
    fun x k => ?_, List.map_map]
  · rfl
  rw [parts_eq, each_eq (g := fun x => (List.range c).map fun l => x / 2 ^ (l * v) % 2 ^ v % B) fun x k => ?_, List.map_map]
  · rfl
  rw [parts_eq, each_eq (g := fun x => x % B) fun x k => force_eq .., List.map_map]
  rfl
end

private theorem next_part {x o m j n : Nat} (h : j + n ≤ m) : x / 2 ^ o % 2 ^ m / 2 ^ j % 2 ^ n = x / 2 ^ (o + j) % 2 ^ n := by
  obtain ⟨c, rfl⟩ : ∃ c, m = j + (n + c) := ⟨m - (j + n), by omega⟩
  rw [Nat.pow_add 2 j, Nat.mod_mul_right_div_self, Nat.pow_add 2 n, Nat.mod_mul_right_mod, Nat.div_div_eq_div_mul, ← Nat.pow_add]

/-- What `cutCube` reads after the lowest places are gone. -/
theorem part_eq {v y i j k : Nat} (hi : i < d) (hj : j < d + 1) (hk : k < s + 1) :
    y / 2 ^ (v * (2 * s + 1) * (2 * d + 1) * (d - 1) + (v * (2 * s + 1) * d + v * s)) % (2 ^ (v * (2 * s + 1) * (2 * d + 1))) ^ d /
      2 ^ (i * (v * (2 * s + 1) * (2 * d + 1))) % 2 ^ (v * (2 * s + 1) * (2 * d + 1)) / 2 ^ (j * (v * (2 * s + 1))) % 2 ^ (v * (2 * s + 1)) /
      2 ^ (k * v) % 2 ^ v = y / (2 ^ v) ^ slotIn d s (i + (d - 1)) (j + d) (k + s) % 2 ^ v := by
  have up (a b w : Nat) (h : a < b) : a * w + w ≤ w * b := by rw [← Nat.succ_mul, Nat.mul_comm]; exact Nat.mul_le_mul_left _ h
  rw [← Nat.pow_mul, next_part (m := v * (2 * s + 1) * (2 * d + 1) * d) (up _ _ _ hi),
    next_part (m := v * (2 * s + 1) * (2 * d + 1)) (up _ _ _ (show j < 2 * d + 1 by omega)),
    next_part (m := v * (2 * s + 1)) (up _ _ _ (show k < 2 * s + 1 by omega)), ← Nat.pow_mul]
  congr 3
  simp only [slotIn, Nat.mul_add, Nat.add_mul, Nat.mul_one]
  generalize d - 1 = e
  simp only [Nat.mul_comm, Nat.mul_left_comm]; omega

/-! ## One product for all gaps -/

private theorem same_slot {W i j i' j' : Nat} (h : i * W + j = i' * W + j') (a : j < j' + W) (b : j' < j + W) : i = i' ∧ j = j' := by
  rcases Nat.lt_trichotomy i i' with lt | rfl | lt
  · have := Nat.mul_le_mul_right W (Nat.succ_le_of_lt lt); rw [Nat.succ_mul] at this; omega
  · exact ⟨rfl, by omega⟩
  · have := Nat.mul_le_mul_right W (Nat.succ_le_of_lt lt); rw [Nat.succ_mul] at this; omega

private theorem slot_add (i j k i' j' k' : Nat) : slotIn d s i j k + slotIn d s i' j' k' = slotIn d s (i + i') (j + j') (k + k') := by
  simp only [slotIn, Nat.add_mul]; omega

/-- **A digit of the product** is the sum over the pairs of places with the right difference. -/
theorem product_digit {V B : Nat} {G R : Nat → Nat → Nat → Nat} (G_lt : ∀ i j k, G i j k ≤ B) (R_lt : ∀ i j k, R i j k ≤ B)
    (few : d * (d + 1) * (s + 1) * B * ((2 * d - 1) * (2 * d + 1) * (2 * s + 1) * B) < V) {l a t : Nat} (hl : l < d) (ha : a < d + 1) (ht : t < s + 1) :
    nsum3 d (d + 1) (s + 1) (fun i j k => G i j k * V ^ slotIn d s i j k) * nsum3 (2 * d - 1) (2 * d + 1) (2 * s + 1) (fun i j k => R i j k * V ^ slotIn d s i j k) /
      V ^ slotIn d s (l + (d - 1)) (a + d) (t + s) % V = nsum3 d (d + 1) (s + 1) fun i j k => G i j k * R (l + (d - 1) - i) (a + d - j) (t + s - k) := by
  let S (f : Nat → Nat) : Nat := nsum3 d (d + 1) (s + 1) fun i j k => nsum3 (2 * d - 1) (2 * d + 1) (2 * s + 1) fun i' j' k' =>
    G i j k * R i' j' k' * f (slotIn d s i j k + slotIn d s i' j' k')
  have adds : Adds S := .sum _ fun _ _ => .sum _ fun _ _ => .sum _ fun _ _ => .sum _ fun _ _ => .sum _ fun _ _ => .sum _ fun _ _ => .times _ (.one _)
  have value (g h : Nat → Nat → Nat → Nat) : nsum3 d (d + 1) (s + 1) (fun i j k => nsum3 (2 * d - 1) (2 * d + 1) (2 * s + 1) fun i' j' k' => g i j k * h i' j' k') =
      nsum3 d (d + 1) (s + 1) g * nsum3 (2 * d - 1) (2 * d + 1) (2 * s + 1) h := by
    simp only [nsum3_mul]
    rw [Nat.mul_comm (nsum3 d (d + 1) (s + 1) g), ← nsum3_mul]; exact nsum3_congr fun _ _ _ _ _ _ => Nat.mul_comm ..
  have small : S (fun _ => 1) < V := by
    refine Nat.lt_of_le_of_lt ?_ few
    simp only [S, Nat.mul_one, value]
    exact Nat.mul_le_mul (nsum3_le fun _ _ _ _ _ _ => G_lt ..) (nsum3_le fun _ _ _ _ _ _ => R_lt ..)
  have product : S (fun g => V ^ g) = nsum3 d (d + 1) (s + 1) (fun i j k => G i j k * V ^ slotIn d s i j k) *
      nsum3 (2 * d - 1) (2 * d + 1) (2 * s + 1) fun i j k => R i j k * V ^ slotIn d s i j k := by
    rw [← value]
    refine nsum3_congr fun _ _ _ _ _ _ => nsum3_congr fun _ _ _ _ _ _ => ?_
    simp only [Nat.pow_add]; ac_rfl
  rw [← product, adds.digit small]
  refine nsum3_congr fun i hi j hj k hk => ?_
  rw [← nsum3_one (A := 2 * d - 1) (B := 2 * d + 1) (C := 2 * s + 1) (a := l + (d - 1) - i) (b := a + d - j) (c := t + s - k) (by omega) (by omega) (by omega)
    fun i' j' k' => G i j k * R i' j' k']
  refine nsum3_congr fun i' hi' j' hj' k' hk' => ?_
  have pull (p : Prop) [Decidable p] (x : Nat) : x * (if p then 1 else 0) = if p then x else 0 := by split <;> simp
  rw [pull, slot_add]
  have same : slotIn d s (i + i') (j + j') (k + k') = slotIn d s (l + (d - 1)) (a + d) (t + s) ↔ l + (d - 1) - i = i' ∧ a + d - j = j' ∧ t + s - k = k' := by
    constructor
    · intro h
      obtain ⟨h, h₁⟩ := same_slot h (by omega) (by omega)
      obtain ⟨h₂, h₃⟩ := same_slot h (by omega) (by omega)
      omega
    · intro h; rw [show i + i' = l + (d - 1) by omega, show j + j' = a + d by omega, show k + k' = t + s by omega]
  simp only [same]

/-! ## The program -/

/-- An error of the program: its price times `z ^ spare`, one more than the layers that it goes on, and the level and column of its end. -/
abbrev Link := Nat × Nat × Nat × Nat

section
variable {γ : Type}

/-- What goes on from the errors `l` at a check in the layer `t`.  Zero stands for the layer before the first one. -/
noncomputable def pick (S : List (List (List Nat))) (t : Nat) (l : List Link) : Nat :=
  l.rec 0 fun e _ more => e.rec fun c e => e.rec fun up e => e.rec fun l a => Nat.add (Nat.mul c (nth (Nat.add t up) (0 :: nths a (nths l S)))) more

/-- What goes on from the errors `l` at the near side that end in the layer `t`. -/
noncomputable def meet (S : List (List (List Nat))) (t : Nat) (l : List (Nat × Nat × Nat)) : Nat :=
  l.rec 0 fun e _ more => e.rec fun c e => e.rec fun l a => Nat.add (Nat.mul c (look S l a t)) more

theorem pick_eq (S : List (List (List Nat))) (t : Nat) (l : List Link) :
    pick S t l = nsum l fun e => e.1 * nth (t + e.2.1) (0 :: nths e.2.2.2 (nths e.2.2.1 S)) := by
  induction l with
  | nil => rfl
  | cons e l ih => exact congrArg (e.1 * nth (t + e.2.1) (0 :: nths e.2.2.2 (nths e.2.2.1 S)) + ·) ih

theorem meet_eq (S : List (List (List Nat))) (t : Nat) (l : List (Nat × Nat × Nat)) : meet S t l = nsum l fun e => e.1 * look S e.2.1 e.2.2 t := by
  induction l with
  | nil => rfl
  | cons e l ih => exact congrArg (e.1 * look S e.2.1 e.2.2 t + ·) ih

/-- The sum of a list. -/
noncomputable def heap (l : List Nat) : Nat := l.rec 0 fun x _ s => Nat.add x s

theorem heap_map (f : Nat → Nat) (l : List Nat) : heap (l.map f) = nsum l f := by
  induction l with
  | nil => rfl
  | cons a l ih => exact congrArg (f a + ·) ih

variable (d s) in
/-- The turns.  `S` has the ways on from each check in each layer.  `L` has the errors at each check, `E` the gaps from the near side, `N` the errors there, and `H` is
the number for all gaps. -/
noncomputable def spin (v v₁ v₂ o B H : Nat) (L : List (List (List Link))) (E : List Nat) (N : List (List (Nat × Nat × Nat))) (ts : List Nat) :
    Nat → List (List (List Nat)) → List Nat
  | 0, _ => []
  | m + 1, S =>
      each (fun plane k => each (fun cell k => each (fun t k => force (pick S t cell % B) k) ts k) plane k) L fun G =>
      force ((dot E (G.map fun plane => heap (plane.map heap)) 0 + amount (fun t => meet S t (nths t N)) ts) % B) fun x =>
      x :: planes v v₁ v₂ G fun g => force (Nat.land (Nat.shiftRight (Nat.mul g H) o) ((2 ^ v₂) ^ d - 1)) fun y =>
        cutCube v v₁ v₂ d (d + 1) (s + 1) B y fun S => spin v v₁ v₂ o B H L E N ts m S

/-- Level and column of the end of an error.  The far side is on level `d`. -/
def spotOf (d : Nat) (o : Option Check) : Check := o.elim (d, 0) id

variable (W d) in
/-- The errors at a check, and none where there is no check. -/
def cellOf (z l a : Nat) : List Link := if 1 ≤ l ∧ Column d l a then (moves W d (l, a)).map fun m => (m.fee * z ^ m.spare, m.up, spotOf d m.to) else []

variable (W d s) in
/-- The number for the gap from one check to another one, with the differences counted from the largest one down. -/
def gapOf (z B i j k : Nat) : Nat := z ^ W.gap (((2 * d - 2 - i : Nat) : Int) - (d - 1 : Nat)) (((2 * d - j : Nat) : Int) - d) (((2 * s + (2 * d - j) - k : Nat) : Int) - (s + d : Nat)) % B

variable (W d s) in
/-- How many binary digits one place has. -/
def digitsOf (B : Nat) : Nat := 2 * Nat.log2 B + 2 + Nat.log2 (d * (d + 1) * (s + 1) * ((2 * d - 1) * (2 * d + 1) * (2 * s + 1))) + 1

variable (W d s) in
/-- **The ways with `1, …, M` errors in the layers `0, …, s`**, for loads up to `b`. -/
noncomputable def spins (M z b : Nat) (k : List Nat → γ) : γ :=
  force (z ^ (b + 1)) fun B => force (digitsOf d s B) fun v => force (v * (2 * s + 1)) fun v₁ => force (v₁ * (2 * d + 1)) fun v₂ =>
  force (v₂ * (d - 1) + (v₁ * d + v * s)) fun o =>
  table W d (s + d) fun T =>
  each (fun i k => force (2 * d - 2 - i) fun x => each (fun j k => force (2 * d - j) fun y => each (fun l k =>
    force (z ^ nth (2 * s + y - l) (nths y (nths x T)) % B) k) (List.range (2 * s + 1)) k) (List.range (2 * d + 1)) k) (List.range (2 * d - 1)) fun R =>
  planes v v₁ v₂ R fun H => force H fun H =>
  each (fun l k => each (fun a k => cond (decide (1 ≤ l ∧ Column d l a)) (each (fun (m : Move) k => force (m.fee * z ^ m.spare) fun c => force m.up fun up =>
    m.to.rec (k (c, up, d, 0)) fun Q => force Q.1 fun l => force Q.2 fun a => k (c, up, l, a)) (moves W d (l, a)) k) (k [])) (List.range (d + 1)) k) (List.range d) fun L =>
  each (fun l k => force (z ^ W.near l) k) (List.range d) fun E =>
  each (fun (t : Nat) k => each (fun (m : Move) k => force (within s t m * z ^ m.spare) fun c =>
    m.to.rec (k (c, d, 0)) fun Q => force Q.1 fun l => force Q.2 fun a => k (c, l, a)) (nearMoves W d) k) (List.range (s + 1)) fun N =>
  each (fun t k => force t k) (List.range (s + 1)) fun ts =>
  each (fun l k => each (fun _ k => each (fun _ k => force (cond (Nat.beq l d) 1 (z ^ W.far d l)) k) ts k) (List.range (d + 1)) k) (List.range (d + 1)) fun S =>
  each (fun a k => force a k) (spin d s v v₁ v₂ o B H L E N ts M S) fun A =>
  each (fun n k => force (nth n A % z ^ ((n + 1) * W.top + 1) % (z - 1)) k) (List.range M) k

private theorem each_self (l : List Nat) (k : List Nat → γ) : each (fun a k => force a k) l k = k l := by
  rw [each_eq (g := fun a => a) (fun _ _ => force_eq _ _), List.map_id']

/-- The lists that `spin` gets. -/
theorem spins_lists (M z b : Nat) (k : List Nat → γ) : spins W d s M z b k =
    k ((List.range M).map fun n => nth n (spin d s (digitsOf d s (z ^ (b + 1))) (digitsOf d s (z ^ (b + 1)) * (2 * s + 1)) (digitsOf d s (z ^ (b + 1)) * (2 * s + 1) * (2 * d + 1))
      (digitsOf d s (z ^ (b + 1)) * (2 * s + 1) * (2 * d + 1) * (d - 1) + (digitsOf d s (z ^ (b + 1)) * (2 * s + 1) * d + digitsOf d s (z ^ (b + 1)) * s)) (z ^ (b + 1))
      (nsum3 (2 * d - 1) (2 * d + 1) (2 * s + 1) fun i j k => gapOf W d s z (z ^ (b + 1)) i j k * (2 ^ digitsOf d s (z ^ (b + 1))) ^ slotIn d s i j k)
      ((List.range d).map fun l => (List.range (d + 1)).map fun a => cellOf W d z l a) ((List.range d).map fun l => z ^ W.near l)
      ((List.range (s + 1)).map fun t : Nat => (nearMoves W d).map fun m => (within s t m * z ^ m.spare, spotOf d m.to)) (List.range (s + 1)) M
      (cubeOf (d + 1) (d + 1) (s + 1) fun l _ _ => cond (Nat.beq l d) 1 (z ^ W.far d l))) % z ^ ((n + 1) * W.top + 1) % (z - 1)) := by
  rw [spins, force_eq, force_eq, force_eq, force_eq, force_eq, table_eq]
  generalize z ^ (b + 1) = B
  generalize digitsOf d s B = v
  rw [each_eq (g := fun i => (List.range (2 * d + 1)).map fun j => (List.range (2 * s + 1)).map fun l =>
      z ^ nth (2 * s + (2 * d - j) - l) (nths (2 * d - j) (nths (2 * d - 2 - i) (tableOf W d (s + d)))) % B) fun i k => ?gaps,
    show ((List.range (2 * d - 1)).map fun i => (List.range (2 * d + 1)).map fun j => (List.range (2 * s + 1)).map fun l =>
      z ^ nth (2 * s + (2 * d - j) - l) (nths (2 * d - j) (nths (2 * d - 2 - i) (tableOf W d (s + d)))) % B) =
      cubeOf (2 * d - 1) (2 * d + 1) (2 * s + 1) (gapOf W d s z B) from ?table,
    planes_eq, force_eq, each_eq (g := fun l => (List.range (d + 1)).map fun a => cellOf W d z l a) fun l k => ?cells, each_eq (g := fun l => z ^ W.near l) fun _ _ => force_eq ..,
    each_eq (g := fun t : Nat => (nearMoves W d).map fun m => (within s t m * z ^ m.spare, spotOf d m.to)) fun t k => ?near, each_self,
    each_eq (g := fun l => (List.range (d + 1)).map fun _ => (List.range (s + 1)).map fun _ => cond (Nat.beq l d) 1 (z ^ W.far d l)) fun l k => ?first, each_self,
    each_eq (g := fun n => nth n _ % _ % _) fun _ _ => force_eq ..]
  · rfl
  case gaps => rw [force_eq]; exact each_eq (fun j k => by rw [force_eq]; exact each_eq (fun _ _ => force_eq ..) _ _) _ _
  case table =>
    refine List.map_congr_left fun i hi => List.map_congr_left fun j hj => List.map_congr_left fun l hl => ?_
    have := List.mem_range.1 hi; have := List.mem_range.1 hj; have := List.mem_range.1 hl
    rw [tableOf, nths_map _ _ (by omega), nths_map _ _ (by omega), nth_map _ _ (by omega)]; rfl
  case cells =>
    refine each_eq (fun a k => ?_) _ _
    unfold cellOf
    by_cases c : 1 ≤ l ∧ Column d l a
    · rw [if_pos c, decide_eq_true c, cond_true]
      refine each_eq (fun m k => ?_) _ _
      rw [force_eq, force_eq]
      cases m.to with
      | none => rfl
      | some Q => exact (force_eq ..).trans (force_eq ..)
    · rw [if_neg c, decide_eq_false c, cond_false]
  case near =>
    refine each_eq (fun m k => ?_) _ _
    rw [force_eq]
    cases m.to with
    | none => rfl
    | some Q => exact (force_eq ..).trans (force_eq ..)
  case first => exact each_eq (fun _ _ => each_eq (fun _ _ => force_eq ..) _ _) _ _
end

/-! ## The program computes the ways -/

/-- The checks among all levels and columns. -/
theorem nsum_checks (F : Check → Nat) :
    nsum (checks d) F = nsum (List.range d) fun l => nsum (List.range (d + 1)) fun a => if 1 ≤ l ∧ Column d l a then F (l, a) else 0 := by
  have flat {α β : Type} (l : List α) (g : α → List β) (f : β → Nat) : nsum (l.flatMap g) f = nsum l fun a => nsum (g a) f := by
    induction l with
    | nil => rfl
    | cons a l ih => rw [List.flatMap_cons, nsum_append, ih, nsum_cons]
  rw [checks, nsum_filter, flat]
  simp only [nsum_map', decide_eq_true_eq]

/-- The state after `n` errors. -/
structure Ready (W : Weights) (d s z B n : Nat) (S : List (List (List Nat))) : Prop where
  here : ∀ Q ∈ checks d, ∀ t ≤ s, look S Q.1 Q.2 t % B = hold W d s (z ^ ·) n 0 (some (Q, t)) % B
  far : ∀ t ≤ s, look S d 0 t % B = hold W d s (z ^ ·) n 0 none % B
  out : ∀ l a t, s < t → look S l a t = 0

theorem Ready.to {z B n : Nat} {S : List (List (List Nat))} (h : Ready W d s z B n S) {o : Option Check} (ho : ∀ R, o = some R → R ∈ checks d) {t : Nat} (ht : t ≤ s) :
    look S (spotOf d o).1 (spotOf d o).2 t % B = hold W d s (z ^ ·) n 0 (o.map fun R => (R, t)) % B := by
  cases o with
  | none => exact h.far t ht
  | some R => exact h.here R (ho R rfl) t ht

/-- What goes on from the errors at a check. -/
theorem pick_hold {z B n : Nat} {S : List (List (List Nat))} (h : Ready W d s z B n S) {Q : Check} (hQ : Q ∈ checks d) {t : Nat} (ht : t ≤ s) (g : Nat) :
    z ^ g * (pick S t (cellOf W d z Q.1 Q.2) % B) % B =
      nsum (moves W d Q) (fun m => within s t m * hold W d s (z ^ ·) n (g + m.spare) (m.to.map fun R => (R, t + m.up - 1))) % B := by
  have is := mem_checks.1 hQ
  rw [Nat.mul_mod, Nat.mod_mod, ← Nat.mul_mod, pick_eq, cellOf, if_pos ⟨is.1, is.2.2⟩, nsum_map', ← nsum_mul]
  refine nsum_mod fun m hm => ?_
  show z ^ g * (m.fee * z ^ m.spare * nth (t + m.up) (0 :: nths (spotOf d m.to).2 (nths (spotOf d m.to).1 S))) % B = _
  rw [hold_power z n (g + _), Nat.pow_add]
  by_cases c : (0 ≤ (t : Int) ∧ (t : Int) ≤ s) ∧ 0 ≤ (t : Int) + m.up - 1 ∧ (t : Int) + m.up - 1 ≤ s
  · have := h.to (o := m.to) (fun R hR => moves_seen hQ hm hR) (t := t + m.up - 1) (by omega)
    rw [show within s t m = m.fee from if_pos c, show t + m.up = t + m.up - 1 + 1 by omega]
    show z ^ g * (m.fee * z ^ m.spare * look S _ _ (t + m.up - 1)) % B = _
    rw [show z ^ g * (m.fee * z ^ m.spare * look S (spotOf d m.to).1 (spotOf d m.to).2 (t + m.up - 1)) =
      z ^ g * (m.fee * z ^ m.spare) * look S (spotOf d m.to).1 (spotOf d m.to).2 (t + m.up - 1) by ac_rfl, mul_mod_right _ this, Nat.add_sub_cancel]
    congr 1; ac_rfl
  · rw [within_out c, Nat.zero_mul]
    have zero : nth (t + m.up) (0 :: nths (spotOf d m.to).2 (nths (spotOf d m.to).1 S)) = 0 := by
      by_cases first : t + m.up = 0
      · rw [first]; rfl
      · rw [show t + m.up = t + m.up - 1 + 1 by omega]
        exact h.out _ _ _ (by omega)
    rw [zero, Nat.mul_zero, Nat.mul_zero]

private theorem spin_succ {z B H : Nat} {S : List (List (List Nat))} (v m : Nat) :
    let G (l a t : Nat) : Nat := pick S t (cellOf W d z l a) % B
    let o := v * (2 * s + 1) * (2 * d + 1) * (d - 1) + (v * (2 * s + 1) * d + v * s)
    let L := (List.range d).map fun l => (List.range (d + 1)).map fun a => cellOf W d z l a
    let E := (List.range d).map fun l => z ^ W.near l
    let N := (List.range (s + 1)).map fun t : Nat => (nearMoves W d).map fun m => (within s t m * z ^ m.spare, spotOf d m.to)
    spin d s v (v * (2 * s + 1)) (v * (2 * s + 1) * (2 * d + 1)) o B H L E N (List.range (s + 1)) (m + 1) S =
      (nsum (List.range d) (fun l => z ^ W.near l * nsum (List.range (d + 1)) fun a => nsum (List.range (s + 1)) fun t => G l a t) +
        nsum (List.range (s + 1)) fun t : Nat => nsum (nearMoves W d) fun m => within s t m * z ^ m.spare * look S (spotOf d m.to).1 (spotOf d m.to).2 t) % B ::
      spin d s v (v * (2 * s + 1)) (v * (2 * s + 1) * (2 * d + 1)) o B H L E N (List.range (s + 1)) m
        (cubeOf d (d + 1) (s + 1) fun l a t => nsum3 d (d + 1) (s + 1) (fun i j k => G i j k * (2 ^ v) ^ slotIn d s i j k) * H /
          (2 ^ v) ^ slotIn d s (l + (d - 1)) (a + d) (t + s) % 2 ^ v % B) := by
  intro G o L E N
  have step : each (fun plane k => each (fun cell k => each (fun t k => force (pick S t cell % B) k) (List.range (s + 1)) k) plane k) L =
      fun k : List (List (List Nat)) → List Nat => k (cubeOf d (d + 1) (s + 1) G) := funext fun k => by
    rw [each_eq (g := fun plane => plane.map fun cell => (List.range (s + 1)).map fun t => pick S t cell % B) fun plane k =>
      each_eq (fun cell k => each_eq (g := fun t => pick S t cell % B) (fun _ _ => force_eq ..) _ _) _ _]
    simp only [L, List.map_map, Function.comp_def]; rfl
  rw [spin, step]
  show force _ _ = _
  rw [force_eq]
  refine congr (congrArg List.cons (congrArg (· % B) (congr (congrArg _ ?_) ?_))) ?_
  · rw [cubeOf, List.map_map, dot_map, Nat.add_zero]
    refine nsum_congr fun l _ => congrArg _ ?_
    simp only [Function.comp_def, List.map_map, heap_map]
  · rw [amount_eq]
    refine nsum_congr fun t ht => ?_
    rw [nths_map _ _ (List.mem_range.1 ht), meet_eq, nsum_map']
  · rw [planes_eq, force_eq]
    show cutCube _ _ _ _ _ _ _ (((_ * H) >>> o) &&& ((2 ^ (v * (2 * s + 1) * (2 * d + 1))) ^ d - 1)) _ = _
    rw [← Nat.pow_mul, Nat.and_two_pow_sub_one_eq_mod, Nat.pow_mul, Nat.shiftRight_eq_div_pow, cutCube_eq]
    refine congrArg _ ?_
    refine List.map_congr_left fun i hi => List.map_congr_left fun j hj => List.map_congr_left fun k hk => ?_
    exact congrArg (· % B) (part_eq (List.mem_range.1 hi) (List.mem_range.1 hj) (List.mem_range.1 hk))

/-- **The turns compute `held`.** -/
theorem spin_held (odd : d % 2 = 1) (hd : 2 ≤ d) {z B v : Nat} (B₀ : 0 < B)
    (few : d * (d + 1) * (s + 1) * B * ((2 * d - 1) * (2 * d + 1) * (2 * s + 1) * B) < 2 ^ v) (m : Nat) : ∀ n S, Ready W d s z B n S → ∀ i < m,
    nth i (spin d s v (v * (2 * s + 1)) (v * (2 * s + 1) * (2 * d + 1)) (v * (2 * s + 1) * (2 * d + 1) * (d - 1) + (v * (2 * s + 1) * d + v * s)) B
      (nsum3 (2 * d - 1) (2 * d + 1) (2 * s + 1) fun i j k => gapOf W d s z B i j k * (2 ^ v) ^ slotIn d s i j k)
      ((List.range d).map fun l => (List.range (d + 1)).map fun a => cellOf W d z l a) ((List.range d).map fun l => z ^ W.near l)
      ((List.range (s + 1)).map fun t : Nat => (nearMoves W d).map fun m => (within s t m * z ^ m.spare, spotOf d m.to)) (List.range (s + 1)) m S) % B =
      held W d s (z ^ ·) (n + i) % B := by
  induction m with
  | zero => intro n S _ i hi; exact absurd hi (Nat.not_lt_zero _)
  | succ m ih =>
    intro n S hS i hi
    rw [spin_succ]
    let G (l a t : Nat) : Nat := pick S t (cellOf W d z l a) % B
    have G_none : ∀ l a t, ¬ (1 ≤ l ∧ Column d l a) → G l a t = 0 := fun l a t h => by
      show pick S t (cellOf W d z l a) % B = 0
      rw [cellOf, if_neg h]; exact Nat.zero_mod _
    cases i with
    | zero =>
      show _ % B % B = held W d s (z ^ ·) n % B
      rw [Nat.mod_mod, held, nsum_add, Nat.add_comm, Nat.add_mod, Nat.add_mod (nsum _ _)]
      congr 2
      · refine nsum_mod fun t ht => nsum_mod fun m hm => ?_
        obtain ⟨R, hR, e⟩ := nearMoves_seen odd hd hm
        rw [Nat.mul_assoc, hold_power z n m.spare]
        refine mul_mod_right _ (mul_mod_right _ (hS.to (fun R' h => ?_) (by have := List.mem_range.1 ht; omega)))
        rw [e] at h; cases h; exact hR
      · rw [nsum_comm, nsum_checks]
        refine nsum_mod fun l hl => ?_
        rw [← nsum_mul]
        refine nsum_mod fun a _ => ?_
        by_cases c : 1 ≤ l ∧ Column d l a
        · have hQ : ((l, a) : Check) ∈ checks d := mem_checks.2 ⟨c.1, List.mem_range.1 hl, c.2⟩
          rw [if_pos c, ← nsum_mul]
          exact nsum_mod fun t ht => pick_hold hS hQ (by have := List.mem_range.1 ht; omega) _
        · rw [if_neg c, nsum_zero fun t _ => G_none l a t c, Nat.mul_zero]
    | succ i =>
      show nth i (spin ..) % B = _
      rw [ih (n + 1) _ ?_ i (by omega), Nat.add_right_comm n 1 i]; rfl
      refine ⟨fun Q hQ t ht => ?_, fun t ht => ?_, fun l a t ht => ?_⟩
      · obtain ⟨l, a⟩ := Q
        have is := mem_checks.1 hQ
        have a_le : a < d + 1 := by have := is.2.2; simp only [Column] at this; omega
        have digit := product_digit (V := 2 ^ v) (G := G) (R := gapOf W d s z B) (fun _ _ _ => Nat.le_of_lt (Nat.mod_lt _ B₀))
          (fun _ _ _ => Nat.le_of_lt (Nat.mod_lt _ B₀)) few is.2.1 a_le (show t < s + 1 by omega)
        rw [look_cube, if_pos ⟨is.2.1, a_le, by omega⟩, Nat.mod_mod]
        refine (congrArg (· % B) digit).trans ?_
        show _ % B = _ % B
        rw [hold, nsum_checks, nsum3]
        refine nsum_mod fun l' hl' => nsum_mod fun a' ha' => ?_
        have hl' := List.mem_range.1 hl'; have ha' := List.mem_range.1 ha'
        by_cases c : 1 ≤ l' ∧ Column d l' a'
        · rw [if_pos c]
          refine nsum_mod fun u hu => ?_
          have hu := List.mem_range.1 hu
          have gap : gapOf W d s z B (l + (d - 1) - l') (a + d - a') (t + s - u) =
              z ^ W.gap ((l' : Int) - l) ((a' : Int) - a) (((u + a' : Nat) : Int) - (t + a : Nat)) % B := by
            unfold gapOf; congr 3 <;> omega
          show pick S u (cellOf W d z l' a') % B * gapOf W d s z B _ _ _ % B = _
          rw [gap, Nat.mul_mod, Nat.mod_mod, Nat.mod_mod, Nat.mul_comm, ← Nat.mod_mod (pick S u _), ← Nat.mul_mod, pick_hold hS (Q := (l', a')) (mem_checks.2 ⟨c.1, hl', c.2⟩) (by omega)]
          refine congrArg (· % B) (nsum_congr fun m _ => ?_)
          rw [Nat.zero_add]
        · rw [if_neg c, nsum_zero fun u _ => by rw [G_none l' a' u c, Nat.zero_mul]]
      · rw [look_cube, if_neg (by omega)]; rfl
      · rw [look_cube, if_neg (by omega)]

private theorem digits_few (d s B : Nat) : d * (d + 1) * (s + 1) * B * ((2 * d - 1) * (2 * d + 1) * (2 * s + 1) * B) < 2 ^ digitsOf d s B := by
  unfold digitsOf
  generalize d * (d + 1) * (s + 1) = x
  generalize (2 * d - 1) * (2 * d + 1) * (2 * s + 1) = y
  have a := Nat.lt_log2_self (n := B)
  have b := Nat.lt_log2_self (n := x * y)
  rw [show x * B * (y * B) = B * B * (x * y) by ac_rfl, show 2 * Nat.log2 B + 2 + Nat.log2 (x * y) + 1 = (Nat.log2 B + 1) + (Nat.log2 B + 1) + (Nat.log2 (x * y) + 1) by omega,
    Nat.pow_add, Nat.pow_add]
  exact Nat.mul_lt_mul_of_lt_of_lt (Nat.mul_lt_mul_of_lt_of_lt a a) b

/-- **The program computes the ways inside a short memory.** -/
theorem spins_eq {γ : Type} (odd : d % 2 = 1) (hd : 2 ≤ d) {M z b : Nat} (z₀ : 0 < z) (long : ∀ n < M, (n + 1) * W.top ≤ b)
    (few : ∀ n < M, held W d s (fitting ((n + 1) * W.top)) n + 1 < z) (k : List Nat → γ) :
    spins W d s M z b k = k ((List.range M).map fun n => held W d s (fitting ((n + 1) * W.top)) n) := by
  rw [spins_lists]
  refine congrArg k (List.map_congr_left fun n hn => ?_)
  have hn := List.mem_range.1 hn
  have ready : Ready W d s z (z ^ (b + 1)) 0 (cubeOf (d + 1) (d + 1) (s + 1) fun l _ _ => cond (Nat.beq l d) 1 (z ^ W.far d l)) := by
    refine ⟨fun Q hQ t ht => ?_, fun t ht => ?_, fun l a t ht => ?_⟩
    · have is := mem_checks.1 hQ
      have a_le : Q.2 < d + 1 := by have := is.2.2; simp only [Column] at this; omega
      rw [look_cube, if_pos ⟨by omega, a_le, by omega⟩, show Nat.beq Q.1 d = false from
        Bool.eq_false_iff.2 fun h => by have := Nat.eq_of_beq_eq_true h; omega]
      simp only [hold, cond_false, Nat.zero_add]
    · rw [look_cube, if_pos ⟨by omega, by omega, by omega⟩, show Nat.beq d d = true from Nat.beq_refl d]
      simp only [hold, cond_true, Nat.pow_zero]
    · rw [look_cube, if_neg (by omega)]
  have all := spin_held (W := W) odd hd (Nat.pow_pos z₀) (digits_few d s (z ^ (b + 1))) M 0 _ ready n hn
  rw [Nat.zero_add] at all
  have down : ∀ x, x % z ^ (b + 1) % z ^ ((n + 1) * W.top + 1) = x % z ^ ((n + 1) * W.top + 1) := fun x =>
    Nat.mod_mod_of_dvd _ (Nat.pow_dvd_pow _ (by have := long n hn; omega))
  have low := (held_adds (W := W) (d := d) (s := s) n).low (Z := z) (n := (n + 1) * W.top) (few n hn)
  rw [show held W d s (fitting ((n + 1) * W.top)) n = _ from low, ← down, all, down]

end Memory
end LerProof
