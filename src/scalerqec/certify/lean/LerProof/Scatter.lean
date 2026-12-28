import LerProof.Mixture
import LerProof.Rules
import LerProof.Eval
/-!
# Noise that is made of independent flips and something more

The faults of one noisy operation exclude each other.  A circuit with other noise, where the operation is replaced by
several operations with one fault each, is easier to analyse.  If the noise of the operation is the noise of its replacement
followed by some more noise, then each floor for the new circuit is a floor for the old one: a decoder could make the
additional noise itself (`Circuit.floor_more`).

`More den ops den' ops'` says that the operations `ops` have the noise of `ops'` and something more.  For the errors on two
qubits the kernel checks it with a table of 16 numbers, one for each product of Pauli matrices (`AsFlips.ok`).  Uniform
depolarizing noise is exactly a product of 15 flips.  The flips of the pattern have probabilities that are rounded down, and
flips that no detector of the strip sees may be left out; the table has what is left.
-/
namespace LerProof
open DecoderProof

/-! ## Differences add up -/

/-- The sum of two differences. -/
def PauliFrame.plus (s t : PauliFrame) : PauliFrame := ⟨fun i => s.x i ^^ t.x i, fun i => s.z i ^^ t.z i, fun i => s.m i ^^ t.m i⟩

/-- The difference that a fault makes. -/
def Fault.frame (a : Fault) : PauliFrame := PauliFrame.none.hit a

private theorem frame_eq {s t : PauliFrame} (x : ∀ i, s.x i = t.x i) (z : ∀ i, s.z i = t.z i) (m : ∀ i, s.m i = t.m i) : s = t := by
  cases s; cases t; exact congr (congr (congrArg _ (funext x)) (funext z)) (funext m)

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

private theorem invert_eq (f : Nat → Bool) (l : List Nat) (i : Nat) : invert f l i = (f i ^^ invert (fun _ => false) l i) := by
  induction l with
  | nil => simp [invert]
  | cons q l ih => rw [invert, invert, ih]; split <;> simp

theorem PauliFrame.hit_eq (s : PauliFrame) (a : Fault) : s.hit a = s.plus a.frame :=
  frame_eq (fun _ => invert_eq ..) (fun _ => invert_eq ..) (fun _ => invert_eq ..)

theorem PauliFrame.plus_assoc (s t u : PauliFrame) : (s.plus t).plus u = s.plus (t.plus u) :=
  frame_eq (fun _ => Bool.xor_assoc ..) (fun _ => Bool.xor_assoc ..) (fun _ => Bool.xor_assoc ..)

theorem PauliFrame.plus_comm (s t : PauliFrame) : s.plus t = t.plus s :=
  frame_eq (fun _ => Bool.xor_comm ..) (fun _ => Bool.xor_comm ..) (fun _ => Bool.xor_comm ..)

theorem PauliFrame.plus_none (s : PauliFrame) : s.plus .none = s :=
  frame_eq (fun _ => Bool.xor_false _) (fun _ => Bool.xor_false _) (fun _ => Bool.xor_false _)

private theorem trade (a b c d : Bool) : ((a ^^ b) ^^ (c ^^ d)) = ((a ^^ c) ^^ (b ^^ d)) := by
  cases a <;> cases b <;> cases c <;> cases d <;> rfl

private theorem spread_plus (op : Op) (s t : PauliFrame) : op.spread (s.plus t) = (op.spread s).plus (op.spread t) := by
  cases op <;> refine frame_eq (fun i => ?_) (fun i => ?_) (fun i => ?_) <;> simp only [Op.spread, PauliFrame.plus] <;>
    first | rfl | exact trade .. | ((repeat' split) <;> first | rfl | contradiction | exact trade ..)

/-- What a difference has become at the end of the operations. -/
def carry : List Op → PauliFrame → PauliFrame
  | [], t => t
  | op :: ops, t => carry ops (op.spread t)

/-- **A difference can be added before the operations or after them.** -/
theorem outcome_plus (den : Nat) (f : PauliFrame → Rat) (ops : List Op) (s t : PauliFrame) :
    outcome den f ops (s.plus t) = outcome den (fun u => f (u.plus (carry ops t))) ops s := by
  induction ops generalizing s t with
  | nil => rfl
  | cons op ops ih =>
    have gate : outcome den f ops (op.spread (s.plus t)) = outcome den (fun u => f (u.plus (carry (op :: ops) t))) ops (op.spread s) := by
      rw [spread_plus, ih]; rfl
    cases op with
    | noise l =>
      have one (l : List Fault) (rest : Rat) : oneOf den (outcome den f ops) (s.plus t) l rest =
          oneOf den (outcome den (fun u => f (u.plus (carry ops t))) ops) s l rest := by
        induction l generalizing rest with
        | nil => rw [oneOf, oneOf, ih]
        | cons a l il =>
          rw [oneOf, oneOf, il, PauliFrame.hit_eq, PauliFrame.hit_eq, PauliFrame.plus_assoc, PauliFrame.plus_comm t,
            ← PauliFrame.plus_assoc, ih]
      exact one l 1
    | _ => exact gate

theorem outcome_append (den : Nat) (f : PauliFrame → Rat) (ops ops' : List Op) (s : PauliFrame) :
    outcome den f (ops ++ ops') s = outcome den (outcome den f ops') ops s := by
  induction ops generalizing s with
  | nil => rfl
  | cons op ops ih =>
    cases op with
    | noise l => exact congrArg (fun g => oneOf den g s l 1) (funext ih)
    | _ => exact ih _

theorem outcome_rsum {α : Type} (den : Nat) (l : List α) (f : α → PauliFrame → Rat) (ops : List Op) (s : PauliFrame) :
    outcome den (fun u => rsum l fun a => f a u) ops s = rsum l fun a => outcome den (f a) ops s := by
  induction l with
  | nil =>
    have := congrFun (outcome_mul den 0 (fun _ => 0) ops) s
    simpa [Rat.zero_mul] using this
  | cons a l ih => rw [rsum_cons, ← ih, ← congrFun (outcome_add den (f a) (fun u => rsum l fun a => f a u) ops) s]; rfl

/-! ## More noise -/

/-- The operations `ops` have the noise of `ops'` and something more: a choice of differences that are added at the end. -/
def More (den : Nat) (ops : List Op) (den' : Nat) (ops' : List Op) : Prop :=
  ∃ μ : List (Rat × PauliFrame), (∀ a ∈ μ, 0 ≤ a.1) ∧ rsum μ (·.1) = 1 ∧
    ∀ f s, outcome den f ops s = rsum μ fun a => a.1 * outcome den' (fun u => f (u.plus a.2)) ops' s

private theorem rsum_pairs {α β : Type} (l : List α) (m : List β) (f : α × β → Rat) :
    rsum (l.flatMap fun a => m.map fun b => (a, b)) f = rsum l fun a => rsum m fun b => f (a, b) := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.flatMap_cons, rsum_append, ih, rsum_map, rsum_cons]

/-- Operations with the same noise. -/
theorem More.of_same {den den' : Nat} {ops ops' : List Op} (h : ∀ f s, outcome den f ops s = outcome den' f ops' s) :
    More den ops den' ops' :=
  ⟨[(1, .none)], fun a ha => by rw [List.mem_singleton.1 ha]; exact (by decide : (0 : Rat) ≤ 1),
    by rw [rsum_cons, rsum_nil]; exact Rat.add_zero _,
    fun f s => by rw [rsum_cons, rsum_nil, h f s]; simp only [PauliFrame.plus_none, Rat.one_mul, Rat.add_zero]⟩

/-- **The parts of a circuit can be compared one by one.** -/
theorem More.append {den den' : Nat} {ops₁ ops₂ ops₁' ops₂' : List Op} (h₁ : More den ops₁ den' ops₁') (h₂ : More den ops₂ den' ops₂') :
    More den (ops₁ ++ ops₂) den' (ops₁' ++ ops₂') := by
  obtain ⟨μ, pos, one, eq⟩ := h₁
  obtain ⟨ν, pos', one', eq'⟩ := h₂
  refine ⟨(ν.flatMap fun a => μ.map fun b => (a, b)).map fun p => (p.1.1 * p.2.1, (carry ops₂' p.2.2).plus p.1.2), fun a ha => ?_, ?_,
    fun f s => ?_⟩
  · obtain ⟨p, hp, rfl⟩ := List.mem_map.1 ha
    obtain ⟨c, hc, hp⟩ := List.mem_flatMap.1 hp
    obtain ⟨b, hb, rfl⟩ := List.mem_map.1 hp
    exact Rat.mul_nonneg (pos' c hc) (pos b hb)
  · rw [rsum_map, rsum_pairs]
    simp only [rsum_mul, one, Rat.mul_one, one']
  · rw [rsum_map, rsum_pairs, outcome_append, funext (eq' f), outcome_rsum]
    refine rsum_congr fun a _ => ?_
    rw [congrFun (outcome_mul den a.1 _ ops₁) s, eq, ← rsum_mul]
    refine rsum_congr fun b _ => ?_
    rw [outcome_append, Rat.mul_assoc]
    congr 3
    funext u
    rw [outcome_plus]
    congr 1
    funext v
    rw [PauliFrame.plus_assoc]

theorem More.gate {den den' : Nat} {op : Op} (gate : ∀ l, op ≠ .noise l) : More den [op] den' [op] :=
  .of_same fun f s => by cases op <;> first | rfl | exact absurd rfl (gate _)

/-- One fault with a smaller probability: a second chance for the same fault makes up for the difference. -/
theorem More.weaker {den den' : Nat} {a a' : Fault} (pos : 0 < den) (pos' : 0 < den') (le : a'.p * den ≤ a.p * den')
    (sum : a.p * den' + a'.p * den ≤ den * den') (half : 2 * a'.p < den')
    (x : a'.x = a.x) (z : a'.z = a.z) (m : a'.m = a.m) : More den [.noise [a]] den' [.noise [a']] := by
  have d : (0 : Rat) < den := by exact_mod_cast pos
  have d' : (0 : Rat) < den' := by exact_mod_cast pos'
  have i := Rat.mul_inv_cancel _ (Rat.ne_of_gt d)
  have i' := Rat.mul_inv_cancel _ (Rat.ne_of_gt d')
  have j := Rat.le_of_lt (Rat.inv_pos.2 d)
  have j' := Rat.le_of_lt (Rat.inv_pos.2 d')
  have le : (a'.p : Rat) * den ≤ a.p * den' := by exact_mod_cast le
  have sum : (a.p : Rat) * den' + a'.p * den ≤ den * den' := by exact_mod_cast sum
  have half : 2 * (a'.p : Rat) < den' := by exact_mod_cast half
  -- the same inequalities for the probabilities `P` and `Q`
  have le := Rat.mul_le_mul_of_nonneg_right le (Rat.mul_nonneg j j')
  have sum := Rat.mul_le_mul_of_nonneg_right sum (Rat.mul_nonneg j j')
  have half := Rat.mul_lt_mul_of_pos_right half (Rat.inv_pos.2 d')
  generalize hP : (a.p : Rat) / den = P
  generalize hQ : (a'.p : Rat) / den' = Q
  have eP : P = a.p * (den : Rat)⁻¹ := by rw [← hP, Rat.div_def]
  have eQ : Q = a'.p * (den' : Rat)⁻¹ := by rw [← hQ, Rat.div_def]
  have le : Q ≤ P := by
    rw [show (a'.p : Rat) * den * ((den : Rat)⁻¹ * (den' : Rat)⁻¹) = Q * (den * (den : Rat)⁻¹) by rw [eQ]; grind,
      show (a.p : Rat) * den' * ((den : Rat)⁻¹ * (den' : Rat)⁻¹) = P * (den' * (den' : Rat)⁻¹) by rw [eP]; grind, i, i'] at le
    grind
  have sum : P + Q ≤ 1 := by
    rw [show ((a.p : Rat) * den' + a'.p * den) * ((den : Rat)⁻¹ * (den' : Rat)⁻¹) =
        P * (den' * (den' : Rat)⁻¹) + Q * (den * (den : Rat)⁻¹) by rw [eP, eQ]; grind,
      show (den : Rat) * den' * ((den : Rat)⁻¹ * (den' : Rat)⁻¹) = (den * (den : Rat)⁻¹) * (den' * (den' : Rat)⁻¹) by grind, i, i'] at sum
    grind
  have half : 0 < 1 - 2 * Q := by
    rw [show 2 * (a'.p : Rat) * (den' : Rat)⁻¹ = 2 * Q by rw [eQ]; grind, i'] at half
    grind
  have inv := Rat.mul_inv_cancel _ (Rat.ne_of_gt half)
  have v0 := Rat.le_of_lt (Rat.inv_pos.2 half)
  have w0 := Rat.mul_nonneg (show 0 ≤ P - Q by grind) v0
  have w1 := Rat.mul_nonneg (show 0 ≤ 1 - P - Q by grind) v0
  generalize (1 - 2 * Q)⁻¹ = v at inv w0 w1
  have same : a'.frame = a.frame := by rw [Fault.frame, Fault.frame, PauliFrame.hit, PauliFrame.hit, x, z, m]
  have twice (s : PauliFrame) : (s.plus a.frame).plus a.frame = s := by
    rw [PauliFrame.plus_assoc]
    exact frame_eq (fun _ => by simp [PauliFrame.plus]) (fun _ => by simp [PauliFrame.plus]) (fun _ => by simp [PauliFrame.plus])
  refine ⟨[((P - Q) * v, a.frame), ((1 - P - Q) * v, .none)], fun x hx => ?_, ?_, fun f s => ?_⟩
  · rcases List.mem_cons.1 hx with rfl | hx
    · exact w0
    · rw [List.mem_singleton.1 hx]; exact w1
  · rw [rsum_cons, rsum_cons, rsum_nil]; grind
  · rw [rsum_cons, rsum_cons, rsum_nil]
    simp only [outcome, oneOf, PauliFrame.hit_eq, PauliFrame.plus_none, same, twice, hP, hQ]
    generalize f (s.plus a.frame) = A
    generalize f s = B
    grind

/-- One fault can be left out. -/
theorem More.drop {den den' : Nat} {a : Fault} (pos : 0 < den) (le : a.p ≤ den) : More den [.noise [a]] den' [] := by
  have d : (0 : Rat) < den := by exact_mod_cast pos
  have i := Rat.mul_inv_cancel _ (Rat.ne_of_gt d)
  have small : (a.p : Rat) / den ≤ 1 := by
    have := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 le) (Rat.le_of_lt (Rat.inv_pos.2 d))
    rwa [i, ← Rat.div_def] at this
  have nonneg : (0 : Rat) ≤ a.p / den := by
    rw [Rat.div_def]; exact Rat.mul_nonneg Rat.natCast_nonneg (Rat.le_of_lt (Rat.inv_pos.2 d))
  refine ⟨[((a.p : Rat) / den, a.frame), (1 - (a.p : Rat) / den, .none)], fun x hx => ?_, ?_, fun f s => ?_⟩
  · rcases List.mem_cons.1 hx with rfl | hx
    · exact nonneg
    · rw [List.mem_singleton.1 hx]; show 0 ≤ 1 - (a.p : Rat) / den; grind
  · rw [rsum_cons, rsum_cons, rsum_nil]; grind
  · rw [rsum_cons, rsum_cons, rsum_nil]
    simp only [outcome, oneOf, PauliFrame.hit_eq, PauliFrame.plus_none]
    grind

/-- **A floor for the circuit with less noise is a floor for the circuit.** -/
theorem Circuit.floor_more {C C' : Circuit} (more : More C.den C.ops C'.den C'.ops) (detectors : C'.detectors = C.detectors)
    (observables : C'.observables = C.observables) {L : Rat} (low : ∀ D, L ≤ C'.ler D) (D : Nat → Nat) : L ≤ C.ler D := by
  obtain ⟨μ, pos, one, eq⟩ := more
  have rate (t : PauliFrame) : ∃ D' : Nat → Nat, C'.ler D' = outcome C'.den (fun u =>
      if D (parities (u.plus t).m C.detectors) = parities (u.plus t).m C.observables then 0 else 1) C'.ops .none := by
    have add (u : PauliFrame) (sets : List (List Nat)) : parities (u.plus t).m sets = parities u.m sets ^^^ parities t.m sets := by
      have fold (l : List Nat) : l.foldr (fun i b => (u.plus t).m i ^^ b) false =
          (l.foldr (fun i b => u.m i ^^ b) false ^^ l.foldr (fun i b => t.m i ^^ b) false) := by
        induction l with
        | nil => rfl
        | cons i l ih => rw [List.foldr_cons, List.foldr_cons, List.foldr_cons, ih]; exact trade ..
      induction sets with
      | nil => simp [parities]
      | cons l ls ih =>
        rw [parities, parities, parities, ih, fold]
        generalize l.foldr (fun i b => u.m i ^^ b) false = a
        generalize l.foldr (fun i b => t.m i ^^ b) false = b
        apply Nat.eq_of_testBit_eq
        intro k
        cases k with
        | zero => cases a <;> cases b <;> simp [Nat.testBit_zero, Nat.add_mod]
        | succ k =>
          rw [Nat.testBit_xor, Nat.testBit_succ, Nat.testBit_succ, Nat.testBit_succ]
          have half (c : Bool) (x : Nat) : ((if c = true then 1 else 0) + 2 * x) / 2 = x := by cases c <;> simp <;> omega
          rw [half, half, half, Nat.testBit_xor]
    refine ⟨fun s => D (s ^^^ parities t.m C.detectors) ^^^ parities t.m C.observables, ?_⟩
    rw [Circuit.ler, detectors, observables]
    congr 1; funext u
    rw [add, add]
    generalize parities t.m C.observables = b
    generalize D (parities u.m C.detectors ^^^ parities t.m C.detectors) = c
    generalize parities u.m C.observables = e
    have same : c ^^^ b = e ↔ c = e ^^^ b :=
      ⟨fun h => by rw [← h, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero], fun h => by rw [h, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]⟩
    by_cases h : c = e ^^^ b
    · rw [if_pos h, if_pos (same.2 h)]
    · rw [if_neg h, if_neg fun x => h (same.1 x)]
  rw [Circuit.ler, eq]
  have := rsum_le (l := μ) (f := fun a => a.1 * L) (g := fun a => a.1 * outcome C'.den (fun u =>
      if D (parities (u.plus a.2).m C.detectors) = parities (u.plus a.2).m C.observables then 0 else 1) C'.ops .none) fun a ha => by
    obtain ⟨D', e⟩ := rate a.2
    rw [← e]; exact Rat.mul_le_mul_of_nonneg_left (low D') (pos a ha)
  refine Rat.le_trans (le_of_same ?_) this
  rw [rsum_congr (f := fun a : Rat × PauliFrame => a.1 * L) (g := fun a => L * a.1) fun a _ => Rat.mul_comm _ _, rsum_mul, one, Rat.mul_one]

end LerProof
