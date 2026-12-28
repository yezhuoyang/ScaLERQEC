import LerProof.Prob
/-!
# Which errors change a check of the rotated surface code, for every distance

The memory circuit has `r` rounds.  In each round an ancilla for each check meets its data qubits in four layers of `CX`,
and then it is measured and reset.  Behind the last round all data qubits are measured.  Positions are doubled: data qubits
stand at even coordinates `0, 2, …, 2 d - 2`, checks at odd ones.

An error `X` on a qubit at some moment changes a check `Z` or not.  This file says which ones do.  Relative to the check
they are **one fixed pattern, cut off at the sides of the patch** (`Pattern`, `Changes`), for every `d`, every `r` and every
check.  A theorem about all distances then has to look at finitely many places only.

**What is not proved here.**  The circuit is the family of layers below (`Gate`, `Follows`), a function of `d` and `r`.
Nothing in Lean says yet that a list of operations, or a program, is this family.  A test compares it with the circuits
that ScaLERQEC writes for Stim, for some `d` and `r`.  There is no noise in this file: it does not say how likely an error is.
-/
namespace LerProof.Memory

/-! ## The circuit -/

/-- A data qubit at `(x, y)`. -/
def Data (d : Nat) (x y : Int) : Prop := x % 2 = 0 ∧ y % 2 = 0 ∧ 0 ≤ x ∧ x ≤ 2 * d - 2 ∧ 0 ≤ y ∧ y ≤ 2 * d - 2

/-- A check `Z` at `(x, y)`: on the qubits `(x ± 1, y ± 1)` that exist. -/
def CheckZ (d : Nat) (x y : Int) : Prop :=
  x % 2 = 1 ∧ (x + y) % 4 = 2 ∧ 1 ≤ x ∧ x ≤ 2 * d - 3 ∧ -1 ≤ y ∧ y ≤ 2 * d - 1

/-- A check `X` at `(x, y)`: on the qubits `(x ± 1, y ± 1)` that exist. -/
def CheckX (d : Nat) (x y : Int) : Prop :=
  x % 2 = 1 ∧ (x + y) % 4 = 0 ∧ -1 ≤ x ∧ x ≤ 2 * d - 1 ∧ 1 ≤ y ∧ y ≤ 2 * d - 3

/-- The data qubit that the ancilla of a check meets in layer `s = 0, 1, 2, 3` of a round, relative to it. -/
def orderZ : Nat → Int × Int
  | 0 => (1, 1) | 1 => (-1, 1) | 2 => (1, -1) | _ => (-1, -1)
def orderX : Nat → Int × Int
  | 0 => (1, 1) | 1 => (1, -1) | 2 => (-1, 1) | _ => (-1, -1)

/-- In layer `s` of a round there is a `CX` with the control `(x, y)` and the target `(x', y')`: from the ancilla of a check
`X` to a data qubit, or from a data qubit to the ancilla of a check `Z`. -/
def Gate (d s : Nat) (x y x' y' : Int) : Prop :=
  CheckX d x y ∧ Data d x' y' ∧ x' = x + (orderX s).1 ∧ y' = y + (orderX s).2 ∨
  Data d x y ∧ CheckZ d x' y' ∧ x = x' + (orderZ s).1 ∧ y = y' + (orderZ s).2

/-- **The errors that change a check.**  `F n x y` says whether an `X` on the qubit `(x, y)` at the moment `n` changes the
check `Z` at `(x₀, y₀)` in layer `t`.  The moments of round `k` are `5 k + s`: before the layer `s` of `CX`, and for `s = 4`
before the measurement.  The check in layer `t` compares its results of the rounds `t - 1` and `t`.  In layer `0` there is
only the result of round `0`, and in layer `r` the second one comes from the data qubits beside it.  The rules go backwards
through the circuit. -/
structure Follows (d r : Nat) (x₀ y₀ : Int) (t : Nat) (F : Nat → Int → Int → Prop) : Prop where
  /-- Behind the last measurement nothing changes a result. -/
  behind : ∀ x y, ¬ F (5 * r) x y
  /-- An `X` before a `CX` is one after it, together with one on the target if it is on the control. -/
  gates : ∀ k < r, ∀ s < 4, ∀ x y,
    F (5 * k + s) x y ↔ ¬ (F (5 * k + s + 1) x y ↔ ∃ x' y', Gate d s x y x' y' ∧ F (5 * k + s + 1) x' y')
  /-- Before the measurement of the ancillas: they are reset, and the data qubits wait. -/
  turn : ∀ k, k + 1 < r → ∀ x y,
    F (5 * k + 4) x y ↔ Data d x y ∧ F (5 * (k + 1)) x y ∨ (x = x₀ ∧ y = y₀) ∧ (k = t ∨ k + 1 = t)
  /-- Before the last measurement, of all qubits. -/
  last : ∀ k, k + 1 = r → ∀ x y,
    F (5 * k + 4) x y ↔ Data d x y ∧ k + 1 = t ∧ (x = x₀ + 1 ∨ x = x₀ - 1) ∧ (y = y₀ + 1 ∨ y = y₀ - 1) ∨
      (x = x₀ ∧ y = y₀) ∧ (k = t ∨ k + 1 = t)

/-- The rules leave no choice. -/
theorem Follows.unique {d r t : Nat} {x₀ y₀ : Int} {F G : Nat → Int → Int → Prop} (hF : Follows d r x₀ y₀ t F)
    (hG : Follows d r x₀ y₀ t G) : ∀ j ≤ 5 * r, ∀ x y, F (5 * r - j) x y ↔ G (5 * r - j) x y := by
  intro j
  induction j with
  | zero => intro _ x y; exact ⟨fun h => absurd h (hF.behind x y), fun h => absurd h (hG.behind x y)⟩
  | succ j ih =>
    intro hj x y
    have ih := ih (by omega)
    obtain ⟨k, s, hs, e⟩ : ∃ k s, s < 5 ∧ 5 * r - (j + 1) = 5 * k + s :=
      ⟨(5 * r - (j + 1)) / 5, (5 * r - (j + 1)) % 5, Nat.mod_lt _ (by decide), (Nat.div_add_mod _ _).symm⟩
    rw [e]
    by_cases h4 : s < 4
    · rw [show 5 * r - j = 5 * k + s + 1 by omega] at ih
      rw [hF.gates k (by omega) s h4, hG.gates k (by omega) s h4]; simp only [ih]
    · obtain rfl : s = 4 := by omega
      by_cases h : k + 1 < r
      · rw [show 5 * r - j = 5 * (k + 1) by omega] at ih
        rw [hF.turn k h, hG.turn k h]; simp only [ih]
      · rw [hF.last k (by omega), hG.last k (by omega)]

/-! ## The pattern -/

/-- **The pattern**, relative to the check.  `late` is the round of its last result, before the layers `s = 0, …, 3` and
before the measurement.  `early` is the round before it.  In the early round it is the same pattern the other way round. -/
def late (s : Nat) (a b : Int) : Prop := match s with
  | 0 => (a = 0 ∧ b = 0) ∨ (a = 1 ∨ a = -1) ∧ (b = 1 ∨ b = -1)
  | 1 => (a = 0 ∧ b = 0) ∨ (a = -1 ∧ b = -1) ∨ (a = 1 ∧ b = -1) ∨ (a = -1 ∧ b = 1) ∨ (a = 0 ∧ b = -2) ∨ (a = -2 ∧ b = 0)
  | 2 => (a = 0 ∧ b = 0) ∨ (a = -1 ∧ b = -1) ∨ (a = 1 ∧ b = -1) ∨ (a = 0 ∧ b = -2)
  | 3 => (a = 0 ∧ b = 0) ∨ (a = -1 ∧ b = -1)
  | _ => a = 0 ∧ b = 0
def early (s : Nat) (a b : Int) : Prop := late (4 - s) (-a) (-b)

/-- Where there is a qubit that can matter. -/
def There (d : Nat) (x₀ y₀ x y : Int) : Prop := Data d x y ∨ CheckX d x y ∨ x = x₀ ∧ y = y₀

/-- **Which errors change the check** at `(x₀, y₀)` in layer `t`: the pattern, where there is a qubit.  The other qubits in the
pattern are data qubits and ancillas of checks `X`. -/
def Changes (d r : Nat) (x₀ y₀ : Int) (t n : Nat) (x y : Int) : Prop :=
  n < 5 * r ∧ There d x₀ y₀ x y ∧
    (n / 5 = t ∧ late (n % 5) (x - x₀) (y - y₀) ∨ n / 5 + 1 = t ∧ early (n % 5) (x - x₀) (y - y₀))

theorem at_moment (k : Nat) {s : Nat} (h : s < 5) : (5 * k + s) / 5 = k ∧ (5 * k + s) % 5 = s := by omega

/-- The target of the `CX` on a qubit is where the order of the layers says. -/
theorem gate_iff {d s : Nat} {x y : Int} {G : Int → Int → Prop} :
    (∃ x' y', Gate d s x y x' y' ∧ G x' y') ↔
      CheckX d x y ∧ Data d (x + (orderX s).1) (y + (orderX s).2) ∧ G (x + (orderX s).1) (y + (orderX s).2) ∨
      Data d x y ∧ CheckZ d (x - (orderZ s).1) (y - (orderZ s).2) ∧ G (x - (orderZ s).1) (y - (orderZ s).2) := by
  constructor
  · rintro ⟨x', y', ⟨h, h', rfl, rfl⟩ | ⟨h, h', hx, hy⟩, g⟩
    · exact .inl ⟨h, h', g⟩
    · obtain rfl : x' = x - (orderZ s).1 := by omega
      obtain rfl : y' = y - (orderZ s).2 := by omega
      exact .inr ⟨h, h', g⟩
  · rintro (⟨h, h', g⟩ | ⟨h, h', g⟩)
    · exact ⟨_, _, .inl ⟨h, h', rfl, rfl⟩, g⟩
    · exact ⟨_, _, .inr ⟨h, h', by omega, by omega⟩, g⟩

instance (d : Nat) (x y : Int) : Decidable (Data d x y) := by unfold Data; infer_instance
instance (d : Nat) (x y : Int) : Decidable (CheckZ d x y) := by unfold CheckZ; infer_instance
instance (d : Nat) (x y : Int) : Decidable (CheckX d x y) := by unfold CheckX; infer_instance
instance (s : Nat) (a b : Int) : Decidable (late s a b) := by unfold late; split <;> infer_instance

instance (s : Nat) (a b : Int) : Decidable (early s a b) := by unfold early; infer_instance

instance (d r : Nat) (x₀ y₀ : Int) (t n : Nat) (x y : Int) : Decidable (Changes d r x₀ y₀ t n x y) := by
  unfold Changes There; infer_instance

/-- The pattern reaches two half steps far. -/
theorem late_near {s : Nat} {a b : Int} (h : late s a b) : -2 ≤ a ∧ a ≤ 2 ∧ -2 ≤ b ∧ b ≤ 2 := by
  match s, h with
  | 0, h | 1, h | 2, h | 3, h | _ + 4, h => simp only [late] at h; omega

theorem order_near (s : Nat) : (-1 ≤ (orderZ s).1 ∧ (orderZ s).1 ≤ 1 ∧ -1 ≤ (orderZ s).2 ∧ (orderZ s).2 ≤ 1) ∧
    (-1 ≤ (orderX s).1 ∧ (orderX s).1 ≤ 1 ∧ -1 ≤ (orderX s).2 ∧ (orderX s).2 ≤ 1) := by
  match s with
  | 0 | 1 | 2 | _ + 3 => simp [orderZ, orderX]

/-- A statement about a pattern has to be checked at a few places. -/
theorem in_box {a b : Int} {P : Int → Int → Prop} (out : ¬ (-4 ≤ a ∧ a ≤ 4 ∧ -4 ≤ b ∧ b ≤ 4) → P a b)
    (box : ∀ i < 9, ∀ j < 9, P (Int.ofNat i - 4) (Int.ofNat j - 4)) : P a b := by
  by_cases h : -4 ≤ a ∧ a ≤ 4 ∧ -4 ≤ b ∧ b ≤ 4
  · have := box (a + 4).toNat (by omega) (b + 4).toNat (by omega)
    rwa [show Int.ofNat (a + 4).toNat - 4 = a by simp only [Int.ofNat_eq_natCast]; omega,
      show Int.ofNat (b + 4).toNat - 4 = b by simp only [Int.ofNat_eq_natCast]; omega] at this
  · exact out h

/-- One layer of `CX`, on the pattern alone: a data qubit adds the check if they meet in this layer … -/
def DataRule (P : Nat → Int → Int → Prop) (s : Nat) (a b : Int) : Prop :=
  a % 2 = 1 → b % 2 = 1 → (P s a b ↔ ¬ (P (s + 1) a b ↔ a = (orderZ s).1 ∧ b = (orderZ s).2))
/-- … and the ancilla of a check `X` adds the data qubit that it meets. -/
def AncillaRule (P : Nat → Int → Int → Prop) (s : Nat) (a b : Int) : Prop :=
  a % 2 = 0 → (a + b) % 4 = 2 → (P s a b ↔ ¬ (P (s + 1) a b ↔ P (s + 1) (a + (orderX s).1) (b + (orderX s).2)))

/-- What the proof needs of a pattern.  The first two parts are finite, the last one is about the sides. -/
structure Layered (P : Nat → Int → Int → Prop) : Prop where
  data : ∀ s < 4, ∀ a b, DataRule P s a b
  ancilla : ∀ s < 4, ∀ a b, AncillaRule P s a b
  centre : ∀ s < 5, P s 0 0
  /-- Only the check itself stands where a check `Z` can stand. -/
  check : ∀ s < 5, ∀ a b, a % 2 = 0 → (a + b) % 4 = 0 → P s a b → a = 0 ∧ b = 0
  /-- If the ancilla of a check `X` is there, then so is each data qubit of the pattern that it meets. -/
  there : ∀ (d : Nat) (x₀ y₀ : Int), CheckZ d x₀ y₀ → ∀ s < 4, ∀ a b, CheckX d (x₀ + a) (y₀ + b) →
    P (s + 1) (a + (orderX s).1) (b + (orderX s).2) → Data d (x₀ + a + (orderX s).1) (y₀ + b + (orderX s).2)

theorem layered_of {P : Nat → Int → Int → Prop} (near : ∀ s < 5, ∀ a b, P s a b → -2 ≤ a ∧ a ≤ 2 ∧ -2 ≤ b ∧ b ≤ 2)
    (box : ∀ s < 4, ∀ i < 9, ∀ j < 9, DataRule P s (Int.ofNat i - 4) (Int.ofNat j - 4) ∧
      AncillaRule P s (Int.ofNat i - 4) (Int.ofNat j - 4))
    (centre : ∀ s < 5, P s 0 0) (check : ∀ s < 5, ∀ a b, a % 2 = 0 → (a + b) % 4 = 0 → P s a b → a = 0 ∧ b = 0)
    (there : ∀ (d : Nat) (x₀ y₀ : Int), CheckZ d x₀ y₀ → ∀ s < 4, ∀ a b, CheckX d (x₀ + a) (y₀ + b) →
      P (s + 1) (a + (orderX s).1) (b + (orderX s).2) → Data d (x₀ + a + (orderX s).1) (y₀ + b + (orderX s).2)) :
    Layered P := by
  have both : ∀ s < 4, ∀ a b, DataRule P s a b ∧ AncillaRule P s a b := fun s hs a b => by
    refine in_box (P := fun a b => DataRule P s a b ∧ AncillaRule P s a b) (fun h => ?_) (box s hs)
    have h0 : ¬ P s a b := fun h' => by have := near s (by omega) a b h'; omega
    have h1 : ¬ P (s + 1) a b := fun h' => by have := near (s + 1) (by omega) a b h'; omega
    have h2 : ¬ (a = (orderZ s).1 ∧ b = (orderZ s).2) := fun h' => by have := order_near s; omega
    have h3 : ¬ P (s + 1) (a + (orderX s).1) (b + (orderX s).2) := fun h' => by
      have := near (s + 1) (by omega) _ _ h'; have := order_near s; omega
    simp only [DataRule, AncillaRule, h0, h1, h2, h3, not_true, implies_true, and_self]
  exact ⟨fun s hs a b => (both s hs a b).1, fun s hs a b => (both s hs a b).2, centre, check, there⟩

instance (P : Nat → Int → Int → Prop) [∀ s a b, Decidable (P s a b)] (s : Nat) (a b : Int) :
    Decidable (DataRule P s a b ∧ AncillaRule P s a b) := by unfold DataRule AncillaRule; infer_instance

theorem late_layered : Layered late := by
  refine layered_of (fun s _ a b => late_near) (by decide +kernel) (by decide +kernel) (fun s hs a b ha hb h => ?_)
    fun d x₀ y₀ w s hs a b hX h => ?_
  · match s, hs, h with
    | 0, _, h | 1, _, h | 2, _, h | 3, _, h | 4, _, h => simp only [late] at h; omega
  · match s, hs with
    | 0, _ | 1, _ | 2, _ | 3, _ => simp only [CheckX, CheckZ, Data, late, orderX] at *; omega

theorem early_layered : Layered early := by
  refine layered_of (fun s _ a b h => by have := late_near h; omega) (by decide +kernel) (by decide +kernel)
    (fun s hs a b ha hb h => ?_) fun d x₀ y₀ w s hs a b hX h => ?_
  · have := late_layered.check (4 - s) (by omega) (-a) (-b) (by omega) (by omega) h; omega
  · match s, hs with
    | 0, _ | 1, _ | 2, _ | 3, _ => simp only [early, CheckX, CheckZ, Data, late, orderX, Nat.reduceAdd, Nat.reduceSub] at *; omega

/-- **One layer of `CX`**, for every distance and every check: the pattern where there is a qubit, before the layer and
after it. -/
theorem Layered.gates {P : Nat → Int → Int → Prop} (L : Layered P) {d : Nat} {x₀ y₀ : Int} (w : CheckZ d x₀ y₀) {s : Nat}
    (hs : s < 4) (x y : Int) :
    There d x₀ y₀ x y ∧ P s (x - x₀) (y - y₀) ↔ ¬ (There d x₀ y₀ x y ∧ P (s + 1) (x - x₀) (y - y₀) ↔
      ∃ x' y', Gate d s x y x' y' ∧ There d x₀ y₀ x' y' ∧ P (s + 1) (x' - x₀) (y' - y₀)) := by
  rw [gate_iff]
  obtain ⟨a, rfl⟩ : ∃ a, x = x₀ + a := ⟨x - x₀, by omega⟩
  obtain ⟨b, rfl⟩ : ∃ b, y = y₀ + b := ⟨y - y₀, by omega⟩
  rw [show x₀ + a - x₀ = a by omega, show y₀ + b - y₀ = b by omega]
  have w' := w
  simp only [CheckZ] at w'
  by_cases hD : Data d (x₀ + a) (y₀ + b)
  · -- a data qubit: its target is the ancilla of a check `Z`
    have D := hD
    simp only [Data] at D
    have hX : ¬ CheckX d (x₀ + a) (y₀ + b) := by simp only [CheckX]; omega
    have t : There d x₀ y₀ (x₀ + a) (y₀ + b) := .inl hD
    have rule := L.data s hs a b (by omega) (by omega)
    have target : (CheckZ d (x₀ + a - (orderZ s).1) (y₀ + b - (orderZ s).2) ∧
        There d x₀ y₀ (x₀ + a - (orderZ s).1) (y₀ + b - (orderZ s).2) ∧
        P (s + 1) (x₀ + a - (orderZ s).1 - x₀) (y₀ + b - (orderZ s).2 - y₀)) ↔ a = (orderZ s).1 ∧ b = (orderZ s).2 := by
      constructor
      · rintro ⟨h, -, h'⟩
        simp only [CheckZ] at h
        have := L.check (s + 1) (by omega) _ _ (by omega) (by omega) h'
        omega
      · rintro ⟨ha, hb⟩
        rw [← ha, ← hb, show x₀ + a - a = x₀ by omega, show y₀ + b - b = y₀ by omega, Int.sub_self, Int.sub_self]
        exact ⟨w, .inr (.inr ⟨rfl, rfl⟩), L.centre (s + 1) (by omega)⟩
    simp only [hD, hX, t, true_and, false_and, false_or, target]
    exact rule
  · by_cases hX : CheckX d (x₀ + a) (y₀ + b)
    · -- the ancilla of a check `X`: its target is a data qubit
      have X := hX
      simp only [CheckX] at X
      have t : There d x₀ y₀ (x₀ + a) (y₀ + b) := .inr (.inl hX)
      have rule := L.ancilla s hs a b (by omega) (by omega)
      have target : (Data d (x₀ + a + (orderX s).1) (y₀ + b + (orderX s).2) ∧
          There d x₀ y₀ (x₀ + a + (orderX s).1) (y₀ + b + (orderX s).2) ∧
          P (s + 1) (x₀ + a + (orderX s).1 - x₀) (y₀ + b + (orderX s).2 - y₀)) ↔
          P (s + 1) (a + (orderX s).1) (b + (orderX s).2) := by
        rw [show x₀ + a + (orderX s).1 - x₀ = a + (orderX s).1 by omega,
          show y₀ + b + (orderX s).2 - y₀ = b + (orderX s).2 by omega]
        refine ⟨fun h => h.2.2, fun h => ?_⟩
        have := L.there d x₀ y₀ w s hs a b hX h
        exact ⟨this, .inl this, h⟩
      simp only [hD, hX, t, true_and, false_and, or_false, target]
      exact rule
    · -- the check itself is no control, and anything else is not in the pattern
      by_cases hc : a = 0 ∧ b = 0
      · obtain ⟨rfl, rfl⟩ := hc
        have t : There d x₀ y₀ (x₀ + 0) (y₀ + 0) := .inr (.inr ⟨by omega, by omega⟩)
        simp only [hD, hX, t, true_and, false_and, or_false, L.centre s (by omega), L.centre (s + 1) (by omega), iff_false,
          not_true, not_false_iff]
      · have t : ¬ There d x₀ y₀ (x₀ + a) (y₀ + b) := by
          rintro (h | h | h)
          · exact hD h
          · exact hX h
          · omega
        simp only [hD, hX, t, false_and, or_false, not_true]

/-- Before a measurement: the data qubits of the check, if it is also in the next layer, and its ancilla. -/
theorem before_measurement {d k t : Nat} {x₀ y₀ x y : Int} {R : Prop} (w : CheckZ d x₀ y₀)
    (h : Data d x y → (R ↔ k + 1 = t ∧ (x = x₀ + 1 ∨ x = x₀ - 1) ∧ (y = y₀ + 1 ∨ y = y₀ - 1))) :
    There d x₀ y₀ x y ∧ (k = t ∧ late 4 (x - x₀) (y - y₀) ∨ k + 1 = t ∧ late 0 (-(x - x₀)) (-(y - y₀))) ↔
      Data d x y ∧ R ∨ (x = x₀ ∧ y = y₀) ∧ (k = t ∨ k + 1 = t) := by
  simp only [CheckZ] at w
  by_cases hD : Data d x y
  · have D := hD
    simp only [Data] at D
    simp only [There, hD, h hD, true_or, true_and, late]; omega
  · by_cases hc : x = x₀ ∧ y = y₀
    · obtain ⟨rfl, rfl⟩ := hc
      simp only [There, hD, false_and, false_or, and_self, or_true, true_and, late, Int.sub_self, Int.neg_zero, true_or, and_true]
    · simp only [There, hD, hc, false_or, or_false, false_and, late, iff_false]
      rintro ⟨hX, h | h⟩ <;> simp only [CheckX] at hX <;> omega

/-- **Shift and clamp in one line**: for every distance `d`, every number `r` of rounds and every check `Z` of the patch in
every layer, the errors `X` that change the check are the pattern, cut off at the sides. -/
theorem changes_follows {d r t : Nat} {x₀ y₀ : Int} (w : CheckZ d x₀ y₀) : Follows d r x₀ y₀ t (Changes d r x₀ y₀ t) := by
  have w' := w
  simp only [CheckZ] at w'
  constructor
  · rintro x y ⟨h, -⟩; omega
  · intro k hk s hs x y
    obtain ⟨e1, e2⟩ := at_moment k (show s < 5 by omega)
    obtain ⟨f1, f2⟩ := at_moment k (show s + 1 < 5 by omega)
    have a1 : 5 * k + s < 5 * r := by omega
    have a2 : 5 * k + (s + 1) < 5 * r := by omega
    simp only [Changes, Nat.add_assoc, e1, e2, f1, f2, a1, a2, true_and]
    by_cases h : k = t
    · have h' : ¬ k + 1 = t := by omega
      simp only [h, show ¬ t + 1 = t by omega, true_and, false_and, or_false]
      exact late_layered.gates w hs x y
    · by_cases h' : k + 1 = t
      · simp only [h, h', true_and, false_and, false_or]
        exact early_layered.gates w hs x y
      · simp only [h, h', false_and, or_false, and_false, exists_false, not_true]
  · intro k hk x y
    obtain ⟨e1, e2⟩ := at_moment k (show 4 < 5 by omega)
    obtain ⟨f1, f2⟩ := at_moment (k + 1) (show 0 < 5 by omega)
    rw [Nat.add_zero] at f1 f2
    have a1 : 5 * k + 4 < 5 * r := by omega
    have a2 : 5 * (k + 1) < 5 * r := by omega
    simp only [Changes, e1, e2, f1, f2, a1, a2, true_and, early, Nat.sub_self, Nat.sub_zero]
    exact before_measurement w (by simp only [There, Data, CheckX, late]; omega)
  · intro k hk x y
    obtain ⟨e1, e2⟩ := at_moment k (show 4 < 5 by omega)
    have a1 : 5 * k + 4 < 5 * r := by omega
    simp only [Changes, e1, e2, a1, true_and, early, Nat.sub_self]
    exact before_measurement w fun _ => Iff.rfl

end LerProof.Memory
