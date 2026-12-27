/-!
# Graphs and corrections

An *edge* is an error that a decoder knows: its weight, the detectors that it flips and the observables that it flips.  An edge
may have any number of detectors, so a graph here can be a hypergraph.  A set of edges is a function `x` that says for each position
in the list whether the edge there is taken.  Syndromes and observables are bit masks: detector `i` is bit `i`.

`MinWeight` is the contract of minimum-weight decoding.  The rest of this file is what the proofs need about such sets.
-/
namespace DecoderProof

/-- The number with the listed bits set.  A bit that is listed twice is cleared again. -/
def flips : List Nat → Nat
  | [] => 0
  | i :: l => 2 ^ i ^^^ flips l

/-- An edge of the graph a matching decoder works on, with the integer weight the decoder gives it, its detectors and its
observables. -/
structure Edge where
  w : Nat
  D : List Nat
  L : List Nat
deriving Repr, DecidableEq

/-- Detectors of the edge. -/
def Edge.dets (g : Edge) : Nat := DecoderProof.flips g.D

/-- Observables of the edge. -/
def Edge.obs (g : Edge) : Nat := DecoderProof.flips g.L

abbrev Graph := List Edge

/-- A choice of positions: `x i` says whether item `i` is taken. -/
abbrev Choice := Nat → Bool

/-- Detectors flipped by the chosen edges. -/
def Graph.syndrome : Graph → Choice → Nat
  | [], _ => 0
  | g :: G, x => (if x 0 then g.dets else 0) ^^^ Graph.syndrome G fun i => x (i + 1)

/-- Observables flipped by the chosen edges. -/
def Graph.observables : Graph → Choice → Nat
  | [], _ => 0
  | g :: G, x => (if x 0 then g.obs else 0) ^^^ Graph.observables G fun i => x (i + 1)

/-- Total weight of the chosen edges. -/
def Graph.weight : Graph → Choice → Nat
  | [], _ => 0
  | g :: G, x => (if x 0 then g.w else 0) + Graph.weight G fun i => x (i + 1)

/-- How many edges are chosen. -/
def Graph.count (G : Graph) (x : Choice) : Nat := ((List.range G.length).filter x).length

/-- `n < g.distance`.  The distance is the weight of the lightest set of edges that flips an observable and no detector.  If there is no
such set, this is true for every number. -/
def Graph.BelowDistance (G : Graph) (n : Nat) : Prop := ∀ z, G.syndrome z = 0 → G.observables z ≠ 0 → n < G.weight z

/-- `x` explains the syndrome `s`, and no other explanation is lighter by more than `κ`. -/
def Graph.Best (G : Graph) (s : Nat) (x : Choice) (κ : Nat := 0) : Prop :=
  G.syndrome x = s ∧ ∀ y, G.syndrome y = s → G.weight x ≤ G.weight y + κ

/-- The contract of minimum-weight decoding on `G`: for each syndrome that some set of edges explains, the answer is the
observables of an explanation of minimum weight.  Any tie may be broken either way.  A decoder that is only close to
optimal meets the contract with a tolerance `κ`. -/
def MinWeight (G : Graph) (D : Nat → Nat) (κ : Nat := 0) : Prop :=
  ∀ s, (∃ x, G.syndrome x = s) → ∃ x, G.Best s x κ ∧ G.observables x = D s

/-! ## Sets of edges -/

/-- Put `b` in front of a pattern. -/
def cons (b : Bool) (e : Choice) : Choice
  | 0 => b
  | i + 1 => e i

/-- Nothing happened. -/
def quiet : Choice := fun _ => false

/-- Change one position. -/
def put (e : Choice) (i : Nat) (b : Bool) : Choice := fun j => if j = i then b else e j

/-- XOR of the masks at the chosen positions. -/
def pick : List Nat → Choice → Nat
  | [], _ => 0
  | d :: ds, e => (if e 0 then d else 0) ^^^ pick ds fun i => e (i + 1)

theorem pick_cons (b : Bool) (e : Choice) (d : Nat) (ds : List Nat) :
    pick (d :: ds) (cons b e) = (if b then d else 0) ^^^ pick ds e := rfl

theorem pick_quiet (ds : List Nat) : pick ds quiet = 0 := by
  induction ds with
  | nil => rfl
  | cons d ds ih =>
    have : (fun i => quiet (i + 1)) = quiet := rfl
    simp only [pick, this, ih]; simp [quiet]

theorem Graph.syndrome_eq (G : Graph) (x : Choice) : G.syndrome x = pick (G.map (·.dets)) x := by
  induction G generalizing x with
  | nil => rfl
  | cons g G ih => simp only [syndrome, List.map_cons, pick, ih]

theorem Graph.observables_eq (G : Graph) (x : Choice) : G.observables x = pick (G.map (·.obs)) x := by
  induction G generalizing x with
  | nil => rfl
  | cons g G ih => simp only [observables, List.map_cons, pick, ih]

/-! ## Parities and sums -/

/-- Parity of the number of positions below `m` at which `f` holds. -/
def par : Nat → (Nat → Bool) → Bool
  | 0, _ => false
  | m + 1, f => f m ^^ par m f

/-- Total of `f` below `m`. -/
def tot : Nat → (Nat → Nat) → Nat
  | 0, _ => 0
  | m + 1, f => f m + tot m f

theorem par_congr {m : Nat} {f g : Nat → Bool} (h : ∀ i < m, f i = g i) : par m f = par m g := by
  induction m with
  | zero => rfl
  | succ m ih => simp only [par, h m (by omega), ih fun i hi => h i (by omega)]

theorem tot_congr {m : Nat} {f g : Nat → Nat} (h : ∀ i < m, f i = g i) : tot m f = tot m g := by
  induction m with
  | zero => rfl
  | succ m ih => simp only [tot, h m (by omega), ih fun i hi => h i (by omega)]

/-- Total after a change at one position. -/
theorem tot_one {m i : Nat} (hi : i < m) {f g : Nat → Nat} (h : ∀ j, j ≠ i → g j = f j) :
    tot m g + f i = tot m f + g i := by
  induction m with
  | zero => omega
  | succ m ih =>
    by_cases e : i = m
    · subst e
      rw [tot, tot, tot_congr fun j hj => h j (by omega)]; omega
    · have := ih (by omega)
      rw [tot, tot, h m (by omega)]; omega

end DecoderProof
