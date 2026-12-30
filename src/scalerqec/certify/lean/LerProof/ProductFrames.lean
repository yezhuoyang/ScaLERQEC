import LerProof.GateFrames
/-!
# Measurements of products, resets and SPP, written with H, S, CX, M and R

`readStim` brings a product `P` of Pauli operators to the `Z` of its last qubit, acts there, and goes back. `leave_enter` proves what this does to a
difference between two runs: on the last qubit an `X` stands for one that does not commute with `P`, and a `Z` that comes in there leaves as `P`.

This covers products of X, Y and Z on different qubits, without a sign: signs move no difference.
-/
namespace LerProof.Born
open ScalerCore.Clifford (Factor Product Frame)
open ScalerCore.Clifford.Frame (ofProduct ofFactor keep)

/-- Exchange the operator of a factor with `Z`. -/
def turn (a : Factor) : List Op := if a.x then if a.z then [.H a.qubit, .S a.qubit, .H a.qubit] else [.H a.qubit] else []

/-- Bring `P · Z last` to the `Z` of its last qubit. `P` has the factors before the last one. -/
def enter (P : Product) (last : Factor) : List Op := (P ++ [last]).flatMap turn ++ P.map fun a => .CX a.qubit last.qubit

/-- And back. -/
def leave (P : Product) (last : Factor) : List Op := P.map (fun a => .CX a.qubit last.qubit) ++ (P ++ [last]).flatMap turn

/-- X, Y or Z on different qubits. -/
def Proper (P : Product) : Prop := (P.map (·.qubit)).Nodup ∧ ∀ a ∈ P, a.x = true ∨ a.z = true

theorem spreads_append (ops ops' : List Op) (s : PauliFrame) : spreads (ops ++ ops') s = spreads ops' (spreads ops s) := List.foldl_append

/-! ## Both parts in closed form -/

/-- The factor of `P` on qubit `i`. -/
def at? (P : Product) (i : Nat) : Option Factor := P.find? fun a => a.qubit == i

/-- What `turn` does to the difference on its qubit. -/
def turned (a : Factor) (x z : Bool) : Bool × Bool := ((a.x && z) ^^ (a.z && x), if a.x && !a.z then x else z)

theorem turned_twice {a : Factor} (h : a.x = true ∨ a.z = true) (x z β : Bool) :
    turned a (turned a x z).1 ((turned a x z).2 ^^ β) = (x ^^ (β && a.x), z ^^ (β && a.z)) := by
  obtain ⟨q, ax, az⟩ := a
  cases ax <;> cases az <;> cases x <;> cases z <;> cases β <;> simp_all [turned]

/-- The difference after all `turn`s. -/
def turnedAll (P : Product) (s : PauliFrame) : PauliFrame where
  x i := match at? P i with | none => s.x i | some a => (turned a (s.x i) (s.z i)).1
  z i := match at? P i with | none => s.z i | some a => (turned a (s.x i) (s.z i)).2
  m := s.m

theorem spreads_turn {a : Factor} (h : a.x = true ∨ a.z = true) (s : PauliFrame) : spreads (turn a) s = turnedAll [a] s := by
  obtain ⟨q, ax, az⟩ := a
  obtain ⟨x, z, m⟩ := s
  cases ax <;> cases az <;> simp only [Bool.false_eq_true, or_self] at h <;>
    simp only [turn, spreads, turnedAll, at?, List.find?_cons, List.find?_nil, Op.spread, List.foldl_cons, List.foldl_nil, if_true, if_false,
      Bool.false_eq_true, PauliFrame.mk.injEq, and_true, turned] <;>
    constructor <;> funext i <;> by_cases e : i = q <;> first
      | (subst e; cases x i <;> cases z i <;> simp)
      | (have : (q == i) = false := beq_eq_false_iff_ne.2 fun h => e h.symm
         simp [e, this])

theorem at?_none {P : Product} {i : Nat} (h : i ∉ P.map (·.qubit)) : at? P i = none := by
  rw [at?, List.find?_eq_none]
  intro a ha e
  exact h (List.mem_map.2 ⟨a, ha, by simpa using e⟩)

theorem at?_some {P : Product} (h : (P.map (·.qubit)).Nodup) {a : Factor} (ha : a ∈ P) : at? P a.qubit = some a := by
  induction P with
  | nil => cases ha
  | cons b P ih =>
    rw [List.map_cons, List.nodup_cons] at h
    rw [at?, List.find?_cons]
    rcases List.mem_cons.1 ha with rfl | ha
    · simp
    · have : b.qubit ≠ a.qubit := fun e => h.1 (e ▸ List.mem_map.2 ⟨a, ha, rfl⟩)
      simp only [beq_eq_false_iff_ne.2 this]
      exact ih h.2 ha

theorem spreads_turns {P : Product} (h : Proper P) (s : PauliFrame) : spreads (P.flatMap turn) s = turnedAll P s := by
  induction P generalizing s with
  | nil => rfl
  | cons a P ih =>
    obtain ⟨nodup, ok⟩ := h
    rw [List.map_cons, List.nodup_cons] at nodup
    rw [List.flatMap_cons, spreads_append, spreads_turn (ok a List.mem_cons_self), ih ⟨nodup.2, fun b hb => ok b (List.mem_cons_of_mem _ hb)⟩]
    simp only [turnedAll, PauliFrame.mk.injEq, and_true]
    constructor <;> funext i <;> by_cases e : a.qubit = i <;> first
      | (subst e
         rw [at?_none nodup.1]
         simp [at?])
      | (have : (a.qubit == i) = false := beq_eq_false_iff_ne.2 e
         simp [at?, this])

/-- An odd number of the qubits in `P` has an X part. -/
def odds (x : Nat → Bool) (P : Product) : Bool := P.foldr (fun a b => x a.qubit ^^ b) false

theorem odds_congr {x y : Nat → Bool} {P : Product} (h : ∀ a ∈ P, x a.qubit = y a.qubit) : odds x P = odds y P := by
  induction P with
  | nil => rfl
  | cons a P ih =>
    simp only [odds, List.foldr_cons] at ih ⊢
    rw [h a List.mem_cons_self, ih fun b hb => h b (List.mem_cons_of_mem _ hb)]

/-- The CX gates in closed form. -/
theorem spreads_cx {P : Product} {l : Nat} (h : (P.map (·.qubit)).Nodup) (hl : l ∉ P.map (·.qubit)) (s : PauliFrame) :
    spreads (P.map fun a => .CX a.qubit l) s =
      ⟨fun i => if i = l then s.x l ^^ odds s.x P else s.x i, fun i => if i ∈ P.map (·.qubit) then s.z i ^^ s.z l else s.z i, s.m⟩ := by
  induction P generalizing s with
  | nil =>
    simp only [spreads, List.map_nil, List.foldl_nil, odds, List.foldr_nil, Bool.xor_false, List.not_mem_nil, if_false]
    obtain ⟨x, z, m⟩ := s
    simp only [PauliFrame.mk.injEq, and_true]
    funext i; split
    · next e => rw [e]
    · rfl
  | cons a P ih =>
    rw [List.map_cons, List.nodup_cons] at h
    rw [List.map_cons, List.mem_cons, not_or] at hl
    have step : spreads ((a :: P).map fun a => .CX a.qubit l) s = spreads (P.map fun a => .CX a.qubit l) ((Op.CX a.qubit l).spread s) := rfl
    rw [step, ih h.2 hl.2]
    have same : odds ((Op.CX a.qubit l).spread s).x P = odds s.x P := odds_congr fun b hb => by
      have : b.qubit ≠ l := fun e => hl.2 (e ▸ List.mem_map.2 ⟨b, hb, rfl⟩)
      simp [Op.spread, this]
    rw [same]
    simp only [Op.spread, PauliFrame.mk.injEq, and_true]
    refine ⟨?_, ?_⟩ <;> funext i
    · by_cases e : i = l
      · simp only [if_pos e, if_true, odds, List.foldr_cons, Bool.xor_assoc]
      · simp only [if_neg e]
    · simp only [List.map_cons, List.mem_cons, if_neg hl.1]
      by_cases e : i = a.qubit
      · subst e; simp only [if_neg h.1, if_true, true_or]
      · simp only [e, if_false, false_or]

/-! ## The theorem -/

variable {P : Product} {last : Factor}

theorem anti_turned (h : Proper (P ++ [last])) (s : PauliFrame) (f : Frame) (hx : s.x = f.x) (hz : s.z = f.z) :
    ((turnedAll (P ++ [last]) s).x last.qubit ^^ odds (turnedAll (P ++ [last]) s).x P) = (P ++ [last]).anti f := by
  have at_ : ∀ a ∈ P ++ [last], (turnedAll (P ++ [last]) s).x a.qubit = ((a.x && f.z a.qubit) ^^ (a.z && f.x a.qubit)) := fun a ha => by
    simp only [turnedAll, at?_some h.1 ha, turned, hx, hz]
  have all : ∀ Q : Product, (∀ a ∈ Q, a ∈ P ++ [last]) → odds (turnedAll (P ++ [last]) s).x Q = Q.anti f := by
    intro Q hQ
    induction Q with
    | nil => rfl
    | cons a Q ih =>
      simp only [odds, Product.anti, List.foldr_cons] at ih ⊢
      rw [at_ a (hQ a List.mem_cons_self), ih fun b hb => hQ b (List.mem_cons_of_mem _ hb)]
  rw [← all _ fun a ha => ha]
  unfold odds
  rw [List.foldr_append]
  simp only [List.foldr_cons, List.foldr_nil, Bool.xor_false]
  generalize (turnedAll (P ++ [last]) s).x = y
  clear all at_ h
  induction P with
  | nil => simp
  | cons a P ih => simp only [List.foldr_cons] at ih ⊢; rw [← ih]; ac_rfl

/-- **On the way in**, an `X` on the last qubit says that the difference does not commute with the product. No result changes. -/
theorem enter_x (h : Proper (P ++ [last])) {s : PauliFrame} {f : Frame} (hx : s.x = f.x) (hz : s.z = f.z) :
    (spreads (enter P last) s).x last.qubit = (P ++ [last]).anti f ∧ (spreads (enter P last) s).m = s.m := by
  have nodup := h.1
  rw [List.map_append, List.nodup_append] at nodup
  have out : last.qubit ∉ P.map (·.qubit) := fun hm => nodup.2.2 _ hm last.qubit (by simp) rfl
  rw [enter, spreads_append, spreads_turns h, spreads_cx nodup.1 out]
  exact ⟨by simp only [if_true]; exact anti_turned h s f hx hz, rfl⟩

/-- **There and back.** Behind `enter`, the last qubit gets a `Z` if `β`, and the results change to `m`. Then `leave` gives the old difference, with the
product `P` if `β`. -/
theorem leave_enter (h : Proper (P ++ [last])) (s : PauliFrame) (β : Bool) (m : Nat → Bool) :
    let t := spreads (enter P last) s
    spreads (leave P last) ⟨t.x, fun i => if i = last.qubit then t.z i ^^ β else t.z i, m⟩ =
      ⟨fun i => s.x i ^^ (β && (ofProduct (P ++ [last])).x i), fun i => s.z i ^^ (β && (ofProduct (P ++ [last])).z i), m⟩ := by
  have nodup := h.1
  rw [List.map_append, List.nodup_append] at nodup
  have out : last.qubit ∉ P.map (·.qubit) := fun hm => nodup.2.2 _ hm last.qubit (by simp) rfl
  intro t
  -- the CX gates twice
  have back : spreads (P.map fun a => .CX a.qubit last.qubit) ⟨t.x, fun i => if i = last.qubit then t.z i ^^ β else t.z i, m⟩ =
      ⟨(turnedAll (P ++ [last]) s).x, fun i => (turnedAll (P ++ [last]) s).z i ^^ (β && decide (i ∈ (P ++ [last]).map (·.qubit))), m⟩ := by
    have ht : t = spreads (P.map fun a => .CX a.qubit last.qubit) (turnedAll (P ++ [last]) s) := by
      rw [← spreads_turns h, ← spreads_append]; rfl
    rw [ht, spreads_cx nodup.1 out, spreads_cx nodup.1 out]
    generalize turnedAll (P ++ [last]) s = u
    have same : odds (fun i => if i = last.qubit then u.x last.qubit ^^ odds u.x P else u.x i) P = odds u.x P := odds_congr fun b hb => by
      have : b.qubit ≠ last.qubit := fun e => out (e ▸ List.mem_map.2 ⟨b, hb, rfl⟩)
      simp only [if_neg this]
    simp only [same, PauliFrame.mk.injEq, and_true]
    constructor <;> funext i
    · by_cases e : i = last.qubit
      · subst e; simp
      · simp [e]
    · rw [List.map_append, List.map_cons, List.map_nil]
      by_cases e : i = last.qubit
      · subst e; simp [out]
      · by_cases e' : i ∈ P.map (·.qubit)
        · have : i ∈ P.map (·.qubit) ++ [last.qubit] := List.mem_append_left _ e'
          simp only [if_pos e', if_neg out, if_neg e, if_true, decide_eq_true this, Bool.and_true]
          cases u.z i <;> cases u.z last.qubit <;> cases β <;> rfl
        · have : i ∉ P.map (·.qubit) ++ [last.qubit] := by simp only [List.mem_append, List.mem_singleton, not_or]; exact ⟨e', e⟩
          simp only [if_neg e', if_neg e, decide_eq_false this, Bool.and_false, Bool.xor_false]
  -- the product, qubit by qubit
  have prod : ∀ i, (ofProduct (P ++ [last])).x i = ((at? (P ++ [last]) i).any (·.x)) ∧
      (ofProduct (P ++ [last])).z i = ((at? (P ++ [last]) i).any (·.z)) := by
    have : ∀ Q : Product, (Q.map (·.qubit)).Nodup → ∀ i, (ofProduct Q).x i = ((at? Q i).any (·.x)) ∧ (ofProduct Q).z i = ((at? Q i).any (·.z)) := by
      intro Q hQ i
      induction Q with
      | nil => simp [ofProduct, at?]
      | cons a Q ih =>
        rw [List.map_cons, List.nodup_cons] at hQ
        have ih := ih hQ.2
        simp only [ofProduct, List.foldr_cons, ScalerCore.Clifford.Frame.xor_apply] at ih ⊢
        rw [ih.1, ih.2]
        by_cases e : a.qubit = i
        · subst e; rw [at?_none hQ.1]; simp [at?, ofFactor]
        · have e' : (a.qubit == i) = false := beq_eq_false_iff_ne.2 e
          have e'' : ¬ i = a.qubit := fun h => e h.symm
          simp [at?, ofFactor, e', e'']
    exact this _ h.1
  rw [leave, spreads_append, back, spreads_turns h]
  have key : ∀ i, (turnedAll (P ++ [last]) ⟨(turnedAll (P ++ [last]) s).x,
        fun i => (turnedAll (P ++ [last]) s).z i ^^ (β && decide (i ∈ (P ++ [last]).map (·.qubit))), m⟩).x i = (s.x i ^^ (β && (ofProduct (P ++ [last])).x i)) ∧
      (turnedAll (P ++ [last]) ⟨(turnedAll (P ++ [last]) s).x,
        fun i => (turnedAll (P ++ [last]) s).z i ^^ (β && decide (i ∈ (P ++ [last]).map (·.qubit))), m⟩).z i = (s.z i ^^ (β && (ofProduct (P ++ [last])).z i)) := by
    intro i
    rw [(prod i).1, (prod i).2]
    cases e : at? (P ++ [last]) i with
    | none =>
      have : i ∉ (P ++ [last]).map (·.qubit) := fun hm => by
        obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hm
        rw [at?_some h.1 ha] at e; cases e
      simp only [turnedAll, e, decide_eq_false this, Option.any_none, Bool.and_false, Bool.xor_false, and_self]
    | some a =>
      have ha := List.mem_of_find?_eq_some e
      have hi : a.qubit = i := by simpa using List.find?_some e
      have : i ∈ (P ++ [last]).map (·.qubit) := hi ▸ List.mem_map.2 ⟨a, ha, rfl⟩
      have twice := turned_twice (h.2 a ha) (s.x i) (s.z i) β
      simp only [turnedAll, e, decide_eq_true this, Option.any_some, Bool.and_true, twice, and_self]
  exact congr (congrArg PauliFrame.mk (funext fun i => (key i).1)) (funext fun i => (key i).2) ▸ rfl

end LerProof.Born
