import LerProof.EverySquare
/-!
# What the kernel computes for the sets that are certain

`tally` is the sum of `onward` over all sets of a memory with `s` rounds, one level after the other from the far side to the near one, and `certain` reads off the
part with `h` errors.  The flips of all layers are those of one layer, moved, so each flip of one round is one product with a row of digits.
-/
namespace LerProof.Memory.Ways
open DecoderProof

variable (W : Weights) (d y E A s q : Nat)

/-! ## The program -/

/-- A flip as four numbers: its level and one more, its rate, and its two places. -/
def lane (e : Entry) : Four := (e.key, e.1, pos A e.start, pos A e.stop + far d A)

/-- The flips of level `l`, with a power for each place. -/
noncomputable def lift (l : Nat) (L : List Four) {γ : Type} : (List (Nat × Nat × Nat) → γ) → γ :=
  L.rec (fun k => k []) fun e _ more k => cond (Nat.beq e.1 (l + 1))
    (force (E ^ e.2.2.1) fun a => force (E ^ e.2.2.2) fun b => more fun xs => k ((e.2.1, a, b) :: xs)) (more k)

/-- The flips of all layers: `G` has a one in each layer, and `F` is behind the last layer. -/
noncomputable def lay (G F X : Nat) (L : List (Nat × Nat × Nat)) : Nat → Nat :=
  L.rec (fun s => s) fun e _ more s => force (e.1 * e.2.1 * (G + X / e.2.2 % F) + s) more

/-- All that follows, for a budget `j`, from the numbers of the levels and from the squares. -/
noncomputable def climb (j : Nat) (St : List (List Nat)) : List (Nat × Nat × Nat) → Nat → Nat :=
  St.rec (fun _ s => s) fun Ns _ more Bs s => Bs.rec s fun b Bs _ => force (nth j Ns * b.1 + (cond (Nat.ble (W.kind (0, 0, 1)) j) (nth (j - W.kind (0, 0, 1)) Ns * b.2.1) 0 +
    cond (Nat.ble (W.kind (0, 1, 0)) j) (nth (j - W.kind (0, 1, 0)) Ns * b.2.2) 0) + s) (more Bs)

/-- From the far side to the near one: for each level the numbers for the budgets `0`, …, `q`. -/
noncomputable def tower (Bs : List (Nat × Nat × Nat)) (G G' F F' : Nat) (D R : List Four) (ls : List Nat) {γ : Type} : (List (List Nat) → γ) → γ :=
  ls.rec (fun k => k []) fun l _ more k => more fun St => lift E l D fun D => lift E l R fun R => force (W.loss d l) fun c =>
    each (fun j k => cond (Nat.ble c j) (force (climb W (j - c) St Bs 0) fun X => force (y * lay G F X D (lay G' F' X R 0)) k) (k 0)) (List.range (q + 1)) fun Ns => k (Ns :: St)

/-- A number that is larger than all digits. -/
noncomputable def wideFor (D R : List Four) (ls : List Nat) : Nat :=
  (d + 3) ^ 2 * (ls.rec 1 fun l _ more => (1 + y * (sumWhere (Nat.beq (l + 1)) (·.2.1) D 0 * (s + 1) + sumWhere (Nat.beq (l + 1)) (·.2.1) R 0 * s)) * more) + 2

/-- **The sum over all sets**, each with `y` for every error. -/
noncomputable def tally (D R : List Four) (k : Nat → Bool) : Bool :=
  force (wideFor d y s D R (List.range d)) fun E => force (powers E s) fun G' => force (1 + E * G') fun G => force (E ^ s) fun F' => force (E ^ (s + 1)) fun F =>
    each (fun m k => force (board d E A m (0, inside m, inside m)) fun a => force (board d E A m (0, inside m, edge m)) fun b =>
      force (board d E A m (0, edge m, inside m)) fun c => k (a, b, c)) (List.range d) fun Bs =>
      tower W d y E q Bs G G' F F' D R (List.range d) fun St => force (St.rec 1 fun Ns _ more => nth q Ns % (E - 1) + more) k

/-- **The sets with `h` errors** of a memory with `s` rounds. -/
noncomputable def certain (h : Nat) (k : Nat → Bool) : Bool :=
  force (2 * d + s + 3) fun A =>
    let lanes := each (γ := Bool) fun e k => force e.key fun a => force e.1 fun b => force (pos A e.start) fun u => force (pos A e.stop + far d A) fun v => k (a, b, u, v)
    lanes (dataFlips d 0) fun D => lanes (firstRound d) fun R => tally W d 1 A s q D R fun one => force (one + 2) fun y => tally W d y A s q D R fun Z =>
      force (Z % y ^ (h + 1) % (y - 1) - Z % y ^ h % (y - 1)) k

/-! ## What it says -/

variable {W d y E A s q}

/-- The numbers of all levels. -/
def states (W : Weights) (d y E A q : Nat) : List (List (Rung Point)) → List (List Nat)
  | [] => []
  | L :: Ls => (List.range (q + 1)).map (stack W d y E A Ls L) :: states W d y E A q Ls

/-- The squares and their edges. -/
def triple (d E A m : Nat) : Nat × Nat × Nat := (board d E A m (0, inside m, inside m), board d E A m (0, inside m, edge m), board d E A m (0, edge m, inside m))

theorem climb_eq {j : Nat} (hj : j ≤ q) (Ls : List (List (Rung Point))) : ∀ (m n s : Nat), Ls.length ≤ n →
    climb W j (states W d y E A q Ls) ((List.range' m n).map (triple d E A)) s = spread W d y A (fun g => E ^ g) Ls m j + s := by
  induction Ls with
  | nil => intro m n s _; exact (Nat.zero_add s).symm
  | cons L Ls ih =>
    intro m n s le
    obtain ⟨n, rfl⟩ : ∃ k, n = k + 1 := ⟨n - 1, by rw [List.length_cons] at le; omega⟩
    rw [List.range'_succ, List.map_cons, spread_pow]
    refine (force_eq _ _).trans ((ih (m + 1) n _ (by rw [List.length_cons] at le; omega)).trans ?_)
    have get (k : Nat) (hk : k ≤ q) : nth k ((List.range (q + 1)).map (stack W d y E A Ls L)) = stack W d y E A Ls L k := nth_map _ _ (by omega)
    have ite (c n : Nat) : (cond (Nat.ble c j) n 0) = if c ≤ j then n else 0 := by
      by_cases h : c ≤ j
      · rw [if_pos h, Nat.ble_eq_true_of_le h]; rfl
      · rw [if_neg h, Bool.eq_false_iff.2 fun b => h (Nat.le_of_ble_eq_true b)]; rfl
    rw [ite, ite, get j hj, get _ (by omega), get _ (by omega)]
    simp only [Weights.tolls, nsum_cons, nsum_nil, triple, Nat.zero_le, if_true, Nat.sub_zero, Nat.add_zero]
    show _ = _ + (_ + ((if _ then _ * board d E A m (0, inside m, edge m) else 0) + if _ then _ * board d E A m (0, edge m, inside m) else 0)) + s
    omega

theorem lift_eq {γ : Type} (l : Nat) (L : List Four) : ∀ k : List (Nat × Nat × Nat) → γ,
    lift E l L k = k ((L.filter fun e => e.1 = l + 1).map fun e => (e.2.1, E ^ e.2.2.1, E ^ e.2.2.2)) := by
  induction L with
  | nil => exact fun _ => rfl
  | cons e L ih =>
    intro k
    show cond (Nat.beq e.1 (l + 1)) (force _ fun a => force _ fun b => lift E l L fun xs => k ((e.2.1, a, b) :: xs)) (lift E l L k) = _
    rw [force_eq, force_eq, ih, ih, List.filter_cons]
    by_cases h : e.1 = l + 1
    · rw [Nat.beq_eq.mpr h, if_pos (decide_eq_true h)]; rfl
    · rw [Bool.eq_false_iff.2 fun b => h (Nat.eq_of_beq_eq_true b), if_neg (by simpa using h)]; rfl

theorem lay_eq (G F X : Nat) (L : List (Nat × Nat × Nat)) : ∀ s, lay G F X L s = nsum L (fun e => e.1 * e.2.1 * (G + X / e.2.2 % F)) + s := by
  induction L with
  | nil => intro s; exact (Nat.zero_add s).symm
  | cons e L ih => intro s; refine (force_eq _ _).trans ((ih _).trans ?_); rw [nsum_cons]; omega

/-- A sum over all flips, one layer after the other. -/
theorem nsum_layers (F : Entry → Nat) (s : Nat) : nsum (flipsFrom d 0 s) F =
    nsum (dataFlips d 0) (fun e => nsum (List.range (s + 1)) fun t => F (e.later t)) + nsum (roundFlips d 0) fun e => nsum (List.range s) fun t => F (e.later t) := by
  have data (t : Nat) : nsum (dataFlips d t) F = nsum (dataFlips d 0) fun e => F (e.later t) := by
    rw [← Nat.zero_add t, dataFlips_later, Nat.zero_add, nsum, List.map_map]; rfl
  have round (t : Nat) : nsum (roundFlips d t) F = nsum (roundFlips d 0) fun e => F (e.later t) := by
    rw [← Nat.zero_add t, roundFlips_later, Nat.zero_add, nsum, List.map_map]; rfl
  induction s with
  | zero =>
    rw [flipsFrom, data, show (nsum (roundFlips d 0) fun e => nsum (List.range 0) fun t => F (e.later t)) = 0 from nsum_zero fun _ _ => rfl]
    refine nsum_congr fun e _ => ?_
    rw [List.range_succ, nsum_append, List.range_zero, nsum_nil, nsum_cons, nsum_nil]; omega
  | succ s ih =>
    have split : flipsFrom d 0 (s + 1) = flipsFrom d 0 s ++ (roundFlips d (0 + s) ++ flipsFrom d (0 + s + 1) 0) := flipsFrom_split s 0 0
    rw [split, nsum_append, nsum_append, ih, flipsFrom, Nat.zero_add, data, round,
      show (nsum (dataFlips d 0) fun e => nsum (List.range (s + 1 + 1)) fun t => F (e.later t)) =
        nsum (dataFlips d 0) (fun e => nsum (List.range (s + 1)) fun t => F (e.later t)) + nsum (dataFlips d 0) fun e => F (e.later (s + 1)) by
        rw [← nsum_add]; refine nsum_congr fun e _ => ?_; rw [List.range_succ, nsum_append, nsum_cons, nsum_nil]; rfl,
      show (nsum (roundFlips d 0) fun e => nsum (List.range (s + 1)) fun t => F (e.later t)) =
        nsum (roundFlips d 0) (fun e => nsum (List.range s) fun t => F (e.later t)) + nsum (roundFlips d 0) fun e => F (e.later s) by
        rw [← nsum_add]; refine nsum_congr fun e _ => ?_; rw [List.range_succ, nsum_append, nsum_cons, nsum_nil]; rfl]
    omega

theorem powers_eq (X n : Nat) : powers X n = nsum (List.range n) fun t => X ^ t := by
  induction n with
  | zero => rfl
  | succ n ih =>
    show 1 + X * powers X n = _
    rw [ih, List.range_succ_eq_map, nsum_cons, ← nsum_mul]
    simp only [nsum, List.map_map, Function.comp_def, Nat.succ_eq_add_one, Nat.pow_zero, Nat.pow_succ']

theorem floors_placed (n : Nat) : ∀ i, i + n ≤ d → Placed d (2 * d + s + 3) (floors (flipsFrom d 0 s) i n) i := by
  induction n with
  | zero => exact fun _ _ => trivial
  | succ n ih =>
    intro i le
    refine ⟨fun e he => ?_, ih (i + 1) (by omega)⟩
    obtain ⟨g, hg, rfl⟩ := List.mem_map.1 he
    obtain ⟨mem, a, b⟩ := level_key hg
    obtain ⟨⟨⟨_, h₁⟩, _, h₂⟩, ⟨_, h₃⟩, _, h₄⟩ := flips_near (d := d) (n := s) (s := s) 0 (by omega) g mem
    refine ⟨⟨a, b⟩, ?_, ?_⟩
    · show g.start.2.2 + d + 2 < _; omega
    · show g.stop.2.2 + d + 2 < _; omega

/-- **The number of one level**, from the flips of one round. -/
theorem stack_layers {Ls : List (List (Rung Point))} {l j : Nat} (short : Ls.length ≤ d) (placed : Placed d A Ls (l + 1))
    (here : ∀ e ∈ level (flipsFrom d 0 s) l, e.stop.2.2 + d + 2 < A) (wide : (d + 3) ^ 2 * most' y Ls < E) :
    stack W d y E A Ls ((level (flipsFrom d 0 s) l).map Entry.pair) j = if W.loss d l ≤ j then
      y * (nsum ((dataFlips d 0).filter fun e => e.key = l + 1) (fun e => e.1 * E ^ pos A e.start *
          (powers E (s + 1) + spread W d y A (fun g => E ^ g) Ls 0 (j - W.loss d l) / E ^ (pos A e.stop + far d A) % E ^ (s + 1))) +
        nsum ((roundFlips d 0).filter fun e => e.key = l + 1) fun e => e.1 * E ^ pos A e.start *
          (powers E s + spread W d y A (fun g => E ^ g) Ls 0 (j - W.loss d l) / E ^ (pos A e.stop + far d A) % E ^ s)) else 0 := by
  have small : spread W d y A (fun _ => 1) Ls 0 (j - W.loss d l) < E := by
    have := spread_most (W := W) (d := d) (A := A) (y := y) Ls (m := 0) (j := j - W.loss d l) (by omega); omega
  have key (e : Entry) (t : Nat) : (e.later t).key = e.key := by obtain ⟨n, _ | e⟩ := e <;> rfl
  have later_start {e : Entry} (h : e.key = l + 1) (t : Nat) : pos A (e.later t).start = pos A e.start + t := by
    obtain ⟨n, _ | e⟩ := e
    · cases h
    · show e.1.2.1 * A + (e.1.2.2 + t) = _; exact (Nat.add_assoc ..).symm
  have later_stop {e : Entry} (h : e.key = l + 1) (t : Nat) : pos A (e.later t).stop = pos A e.stop + t := by
    obtain ⟨n, _ | e⟩ := e
    · cases h
    · show e.2.2.1 * A + (e.2.2.2 + t) = _; exact (Nat.add_assoc ..).symm
  let X := spread W d y A (fun g => E ^ g) Ls 0 (j - W.loss d l)
  let F (e : Entry) : Nat := if e.key = l + 1 then e.1 * (1 + X / E ^ (pos A e.stop + far d A) % E) * E ^ pos A e.start else 0
  have row (e : Entry) (n : Nat) : (nsum (List.range n) fun t => F (e.later t)) =
      if e.key = l + 1 then e.1 * E ^ pos A e.start * (powers E n + X / E ^ (pos A e.stop + far d A) % E ^ n) else 0 := by
    by_cases h : e.key = l + 1
    · rw [if_pos h, (spread_adds ..).segment small, powers_eq, ← nsum_add, ← nsum_mul]
      refine nsum_congr fun t _ => ?_
      simp only [F, key, if_pos h, later_start h, later_stop h]
      rw [show pos A e.stop + t + far d A = pos A e.stop + far d A + t by omega, (spread_adds ..).digit small, Nat.pow_add]
      show e.1 * _ * _ = _
      grind
    · rw [if_neg h]; exact nsum_zero fun t _ => if_neg (by rw [key]; exact h)
  by_cases c : W.loss d l ≤ j
  · rw [if_pos c]
    have all : stack W d y E A Ls ((level (flipsFrom d 0 s) l).map Entry.pair) j = y * nsum (flipsFrom d 0 s) F := by
      rw [stack, nsum, List.map_map, ← nsum, level, nsum_filter, ← nsum_mul]
      refine nsum_congr fun e he => ?_
      by_cases h : e.key = l + 1
      · have mem : e ∈ level (flipsFrom d 0 s) l := List.mem_filter.2 ⟨he, decide_eq_true h⟩
        obtain ⟨_, a, b⟩ := level_key mem
        rw [if_pos (decide_eq_true h)]
        simp only [F, if_pos h, Function.comp]
        have := spread_digit (W := W) (y := y) Ls (m := 0) (j := j - W.loss d l) (v := e.stop) (by omega) (by rw [b]; exact placed) (here e mem)
        rw [gain, show e.pair.2.1.1 = l from a, if_pos c, show e.pair.2.2 = e.stop from rfl, ← this, (spread_adds ..).digit small]
        show e.1 * y * _ * E ^ pos A e.start = _
        ac_rfl
      · rw [if_neg (by simpa using h)]; simp only [F, if_neg h, Nat.mul_zero]
    rw [all, nsum_layers, nsum_congr fun e _ => row e _, nsum_congr (l := roundFlips d 0) fun e _ => row e _, nsum_filter, nsum_filter]
    simp only [decide_eq_true_eq]; rfl
  · rw [if_neg c]
    refine nsum_zero fun e he => ?_
    obtain ⟨g, hg, rfl⟩ := List.mem_map.1 he
    rw [gain, show g.pair.2.1.1 = l from (level_key hg).2.1, if_neg c, Nat.zero_mul]

theorem tower_eq {γ : Type} (n : Nat) : ∀ {l : Nat}, l + n = d → (d + 3) ^ 2 * most' y (floors (flipsFrom d 0 s) l n) < E → ∀ k : List (List Nat) → γ,
    tower W d y E q ((List.range d).map (triple d E (2 * d + s + 3))) (powers E (s + 1)) (powers E s) (E ^ (s + 1)) (E ^ s)
      ((dataFlips d 0).map (lane d (2 * d + s + 3))) ((roundFlips d 0).map (lane d (2 * d + s + 3))) (List.range' l n) k =
        k (states W d y E (2 * d + s + 3) q (floors (flipsFrom d 0 s) l n)) := by
  induction n with
  | zero => exact fun _ _ _ => rfl
  | succ n ih =>
    intro l le wide k
    have tail : (d + 3) ^ 2 * most' y (floors (flipsFrom d 0 s) (l + 1) n) < E := by
      refine Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ ?_) wide
      rw [floors_succ, most', Nat.add_mul, Nat.one_mul]; omega
    have size : (floors (flipsFrom d 0 s) (l + 1) n).length = n := by rw [floors, List.length_map, List.length_range']
    rw [List.range'_succ]
    refine (ih (l := l + 1) (by omega) tail _).trans ?_
    rw [lift_eq, lift_eq, force_eq, floors_succ, states]
    have picked (L : List Entry) : ((L.map (lane d (2 * d + s + 3))).filter fun e => e.1 = l + 1) = (L.filter fun e => e.key = l + 1).map (lane d (2 * d + s + 3)) := List.filter_map ..
    rw [picked, picked]
    refine each_on _ (fun j hj k => ?_) _
    have hj : j ≤ q := by have := List.mem_range.1 hj; omega
    have placed := floors_placed (d := d) (s := s) (n + 1) l (by omega)
    rw [stack_layers (Ls := floors (flipsFrom d 0 s) (l + 1) n) (by rw [size]; omega) placed.2 (fun e he => (placed.1 _ (List.mem_map.2 ⟨e, he, rfl⟩)).2.2) tail]
    by_cases c : W.loss d l ≤ j
    · rw [Nat.ble_eq_true_of_le c, cond_true, if_pos c, force_eq, force_eq, List.range_eq_range', climb_eq (by omega) _ 0 d 0 (by rw [size]; omega), Nat.add_zero, lay_eq, lay_eq, Nat.add_zero]
      simp only [nsum, List.map_map]; rfl
    · rw [Bool.eq_false_iff.2 fun b => c (Nat.le_of_ble_eq_true b), cond_false, if_neg c]

theorem sumWhere_lane (l : Nat) (L : List Entry) : ∀ s, sumWhere (Nat.beq (l + 1)) (·.2.1) (L.map (lane d A)) s = nsum L (fun e => if e.key = l + 1 then e.1 else 0) + s := by
  induction L with
  | nil => intro s; exact (Nat.zero_add s).symm
  | cons e L ih =>
    intro s
    show cond (Nat.beq (l + 1) e.key) (force (e.1 + s) (sumWhere (Nat.beq (l + 1)) (·.2.1) (L.map (lane d A)))) (sumWhere (Nat.beq (l + 1)) (·.2.1) (L.map (lane d A)) s) = _
    rw [force_eq, ih, ih, nsum_cons]
    by_cases h : e.key = l + 1
    · rw [Nat.beq_eq.mpr h.symm, cond_true, if_pos h]; omega
    · rw [Bool.eq_false_iff.2 fun b => h (Nat.eq_of_beq_eq_true b).symm, cond_false, if_neg h]; omega

theorem wide_eq (n : Nat) : ∀ l, ((List.range' l n).rec 1 fun l _ more => (1 + y * (sumWhere (Nat.beq (l + 1)) (·.2.1) ((dataFlips d 0).map (lane d A)) 0 * (s + 1) +
    sumWhere (Nat.beq (l + 1)) (·.2.1) ((roundFlips d 0).map (lane d A)) 0 * s)) * more) = most' y (floors (flipsFrom d 0 s) l n) := by
  have const (n z : Nat) : (nsum (List.range n) fun _ => z) = z * n := by
    induction n with
    | zero => rfl
    | succ n ih => rw [List.range_succ, nsum_append, ih, nsum_cons, nsum_nil]; exact (Nat.mul_succ ..).symm
  induction n with
  | zero => exact fun _ => rfl
  | succ n ih =>
    intro l
    rw [List.range'_succ, floors_succ, most', ← ih]
    show (1 + y * _) * _ = _
    simp only [sumWhere_lane, Nat.add_zero]
    refine congrArg (fun c => (1 + y * c) * _) ?_
    rw [show (nsum ((level (flipsFrom d 0 s) l).map Entry.pair) (·.1)) = nsum (level (flipsFrom d 0 s) l) (·.1) by rw [nsum, List.map_map]; rfl, level, nsum_filter, nsum_layers, Nat.mul_comm, ← nsum_mul, Nat.mul_comm _ s, ← nsum_mul]
    have same (e : Entry) (n : Nat) : (nsum (List.range n) fun t => if decide ((e.later t).key = l + 1) = true then (e.later t).1 else 0) =
        n * if e.key = l + 1 then e.1 else 0 := by
      rw [Nat.mul_comm, ← const]
      refine nsum_congr fun t _ => ?_
      rw [show (e.later t).key = e.key by obtain ⟨n, _ | e⟩ := e <;> rfl]
      simp only [decide_eq_true_eq]; rfl
    exact congr (congrArg _ (nsum_congr fun e _ => (same e _).symm)) (nsum_congr fun e _ => (same e _).symm)

/-- **What the kernel computes** is the sum over all sets. -/
theorem tally_eq (k : Nat → Bool) : tally W d y (2 * d + s + 3) s q ((dataFlips d 0).map (lane d (2 * d + s + 3))) ((roundFlips d 0).map (lane d (2 * d + s + 3))) k =
    k (onward W d (fun n => y ^ n) (floors (flipsFrom d 0 s) 0 d) q none 0) := by
  rw [tally, force_eq, wideFor, List.range_eq_range', wide_eq]
  obtain ⟨E, hE⟩ : ∃ E, E = (d + 3) ^ 2 * most' y (floors (flipsFrom d 0 s) 0 d) + 2 := ⟨_, rfl⟩
  rw [← hE, force_eq, force_eq, force_eq, force_eq, each_eq (g := triple d E (2 * d + s + 3)) (fun m k => by simp only [force_eq]; rfl), ← List.range_eq_range',
    show 1 + E * powers E s = powers E (s + 1) from rfl]
  have levels (k : List (List Nat) → Bool) := tower_eq (W := W) (d := d) (y := y) (E := E) (s := s) (q := q) d (l := 0) (by omega) (by omega) k
  rw [← List.range_eq_range'] at levels
  rw [levels, force_eq]
  refine congrArg k ?_
  have small : most' y (floors (flipsFrom d 0 s) 0 d) + 1 < E := by
    have := Nat.mul_le_mul_right (most' y (floors (flipsFrom d 0 s) 0 d)) (show 1 ≤ (d + 3) ^ 2 from Nat.pow_pos (by omega)); omega
  clear hE levels
  generalize floors (flipsFrom d 0 s) 0 d = Ls at small
  induction Ls with
  | nil => rfl
  | cons L Ls ih =>
    have more := gain_most (W := W) (d := d) (y := y) Ls L q
    show nth q ((List.range (q + 1)).map _) % (E - 1) + _ = _
    rw [ih (by omega), nth_map _ _ (by omega), onward_near (L :: Ls), Nat.add_comm, stack, (stack_adds Ls L q).all]
    · simp only [Nat.mul_one]
    · simp only [Nat.mul_one]; have := most_pos (y := y) Ls; omega

/-- **`certain` counts the sets with `h` errors.** -/
theorem certain_eq {h : Nat} (h₁ : 1 ≤ h) (k : Nat → Bool) :
    certain W d s q h k = k (onward W d (fun g => if g = h then 1 else 0) (floors (flipsFrom d 0 s) 0 d) q none 0) := by
  rw [certain, force_eq]
  dsimp only
  rw [each_eq (g := lane d (2 * d + s + 3)) (fun e k => by simp only [force_eq]; rfl), each_eq (g := lane d (2 * d + s + 3)) (fun e k => by simp only [force_eq]; rfl), firstRound_eq,
    tally_eq, force_eq, tally_eq, force_eq]
  refine congrArg k ?_
  have adds := onward_adds (W := W) (d := d) (floors (flipsFrom d 0 s) 0 d) q none 0
  rw [show (fun n : Nat => 1 ^ n) = fun _ => 1 from funext fun _ => Nat.one_pow _, adds.at_ (y := onward W d (fun _ => 1) (floors (flipsFrom d 0 s) 0 d) q none 0 + 2) (by omega) h₁]

end LerProof.Memory.Ways
