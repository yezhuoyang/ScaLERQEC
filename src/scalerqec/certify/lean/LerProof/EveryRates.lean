import LerProof.EveryStrength
/-!
# A memory of the rotated surface code with a noise model of your own

`memory d r a b` has the noise SD6.  Here the same circuit has the rates `N : Rates`: one number for the errors of a gate, of a qubit without a gate, of a data qubit
that waits for the checks, of a measurement and of a preparation.  `N.times a b` has all of them times `p = a / b`, so `Rates.si1000.times a b` is SI1000 of strength
`p`, and `Rates.sd6.times a b` is SD6 (`memoryOf_sd6`).

`memoryOf_follows` says which errors the circuit makes, as `memory_follows` does for SD6: each place of an `X` once, with the weight of the errors that have an `X` there.
-/
namespace LerProof
open DecoderProof

/-- **The rates of a noise model**, as numbers over `unit`. -/
structure Rates where
  unit : Nat
  /-- Each of the 15 errors of a gate with two qubits. -/
  gate : Nat
  /-- Each of the 3 errors of a qubit without a gate, in one step. -/
  idle : Nat
  /-- Each of the 3 errors of a data qubit while the checks are measured and prepared, once for each layer of such errors. -/
  waits : List Nat
  /-- A measurement tells the other value. -/
  measure : Nat
  /-- A preparation makes the other state. -/
  reset : Nat
deriving DecidableEq, Repr

namespace Rates

/-- All rates times `a / b`. -/
def times (N : Rates) (a b : Nat) : Rates := ⟨N.unit * b, N.gate * a, N.idle * a, N.waits.map (· * a), N.measure * a, N.reset * a⟩

/-- All errors of one place together have a probability of at most 1. -/
def Fine (N : Rates) : Prop := 0 < N.unit ∧ 15 * N.gate ≤ N.unit ∧ 3 * N.idle ≤ N.unit ∧ (∀ w ∈ N.waits, 3 * w ≤ N.unit) ∧ N.measure ≤ N.unit ∧ N.reset ≤ N.unit
instance (N : Rates) : Decidable N.Fine := by unfold Fine; infer_instance

/-- SD6: every place has an error with probability `p`. -/
def sd6 : Rates := ⟨15, 1, 5, [5], 15, 15⟩
/-- SI1000: `p` for a gate, `p / 10` for a qubit without one, `2 p` for a data qubit that waits for a measurement, `5 p` for a measurement and `2 p` for a preparation. -/
def si1000 : Rates := ⟨30, 2, 1, [1, 20], 150, 60⟩

/-- Rates that are fine at `p = a / b` are fine for every smaller `p`. -/
theorem Fine.smaller {N : Rates} {a b a' b' : Nat} (h : (N.times a b).Fine) (pos : 0 < b') (le : a' * b ≤ a * b') : (N.times a' b').Fine := by
  obtain ⟨unit, gate, idle, waits, measure, reset⟩ := h
  have b₀ : 0 < b := Nat.pos_of_mul_pos_left unit
  have u₀ : 0 < N.unit := Nat.pos_of_mul_pos_right unit
  have scale {c n : Nat} (h : c * (n * a) ≤ N.unit * b) : c * (n * a') ≤ N.unit * b' := by
    refine Nat.le_of_mul_le_mul_right ?_ b₀
    calc c * (n * a') * b = c * n * (a' * b) := by ac_rfl
      _ ≤ c * n * (a * b') := Nat.mul_le_mul_left _ le
      _ = c * (n * a) * b' := by ac_rfl
      _ ≤ N.unit * b * b' := Nat.mul_le_mul_right _ h
      _ = N.unit * b' * b := by ac_rfl
  refine ⟨Nat.mul_pos u₀ pos, scale gate, scale idle, fun w hw => ?_, ?_, ?_⟩
  · obtain ⟨n, hn, rfl⟩ := List.mem_map.1 hw
    exact scale (waits _ (List.mem_map_of_mem hn))
  · have := scale (c := 1) (n := N.measure) (by rw [Nat.one_mul]; exact measure); rwa [Nat.one_mul] at this
  · have := scale (c := 1) (n := N.reset) (by rw [Nat.one_mul]; exact reset); rwa [Nat.one_mul] at this

end Rates

namespace Memory
open Track

/-! ## The circuit -/

section
variable (N : Rates) (d r : Nat)

/-- Step `s` of a round: the gates, each with the noise of two qubits, and the noise of the other qubits. -/
def stepOf (s : Nat) : List Op :=
  (gates d s).map (fun g => .CX (num d g.1) (num d g.2)) ++
    ((gates d s).map (fun g => .depolarize2 N.gate (num d g.1) (num d g.2)) ++ (idle d s).map fun q => .depolarize1 N.idle (num d q))

/-- The data qubits wait. -/
def waitOf (l : List Nat) : List Op := l.flatMap fun w => (datas d).map fun q => .depolarize1 w (num d q)

def startOf : List Op :=
  (datas d).map (fun q => .R (num d q)) ++ ((datas d).map (fun q => .flipX N.reset (num d q)) ++
    ((checksX d).flatMap (fun q => [.R (num d q), .H (num d q)]) ++ ((checksX d).map (fun q => .flipZ N.reset (num d q)) ++
      ((checksZ d).map (fun q => .R (num d q)) ++ (checksZ d).map fun q => .flipX N.reset (num d q)))))

/-- After round `t`, if it is not the last one: measure the checks and prepare them again, while the data wait. -/
def betweenOf (t : Nat) : List Op :=
  (checksX d).map (fun q => .flipZ N.measure (num d q)) ++
    ((checksX d).flatMap (fun q => [.H (num d q), .M (num d q) (result d t q), .R (num d q), .H (num d q)]) ++
      ((checksX d).map (fun q => .flipZ N.reset (num d q)) ++ ((checksZ d).map (fun q => .flipX N.measure (num d q)) ++
        ((checksZ d).flatMap (fun q => [.M (num d q) (result d t q), .R (num d q)]) ++
          ((checksZ d).map (fun q => .flipX N.reset (num d q)) ++ waitOf d N.waits)))))

/-- After the last round `t`: measure the checks and the data. -/
def finishOf (t : Nat) : List Op :=
  (checksX d).map (fun q => .flipZ N.measure (num d q)) ++
    ((checksX d).flatMap (fun q => [.H (num d q), .M (num d q) (result d t q), .H (num d q)]) ++
      ((checksZ d ++ datas d).map (fun q => .flipX N.measure (num d q)) ++ (checksZ d ++ datas d).map fun q => .M (num d q) (result d t q)))

/-- Round `t` and the `n` rounds after it, which are the last ones. -/
def roundsOf : Nat → Nat → List Op
  | t, 0 => stepOf N d 0 ++ (stepOf N d 1 ++ (stepOf N d 2 ++ (stepOf N d 3 ++ finishOf N d t)))
  | t, n + 1 => stepOf N d 0 ++ (stepOf N d 1 ++ (stepOf N d 2 ++ (stepOf N d 3 ++ (betweenOf N d t ++ roundsOf (t + 1) n))))

/-- **A memory of `r ≥ 1` rounds with the rates `N`.** -/
def _root_.LerProof.memoryOf : Circuit where
  den := N.unit
  ops := startOf N d ++ roundsOf N d 0 (r - 1)
  detectors := (places d r).map (change d r)
  observables := [logical d r]
end

/-- With the rates of SD6 it is `memory d r a b`. -/
theorem _root_.LerProof.memoryOf_sd6 (d r a b : Nat) : memoryOf (Rates.sd6.times a b) d r = memory d r a b := by
  have step (s : Nat) : stepOf (Rates.sd6.times a b) d s = step d a s := by simp only [stepOf, step, Rates.times, Rates.sd6, Nat.one_mul]
  have wait : waitOf d (Rates.sd6.times a b).waits = (datas d).map fun q => .depolarize1 (5 * a) (num d q) := by
    simp only [waitOf, Rates.times, Rates.sd6, List.map_cons, List.map_nil, List.flatMap_cons, List.flatMap_nil, List.append_nil]
  have rounds (n : Nat) : ∀ t, roundsOf (Rates.sd6.times a b) d t n = rounds d a t n := by
    induction n with
    | zero => intro t; simp only [roundsOf, rounds, step]; rfl
    | succ n ih => intro t; simp only [roundsOf, rounds, step, ih, betweenOf, wait]; rfl
  simp only [memoryOf, rounds]; rfl

/-! ## Weights -/

section
variable (N : Rates) (d r : Nat)

/-- The errors after step `s` that have an `X` here: 4 of the 15 errors of a gate on this qubit alone, or 2 of the 3 errors of a qubit without a gate. -/
def afterOf (s : Nat) (q : Cell) : Nat := if Busy d s q then 4 * N.gate else 2 * N.idle
/-- The 4 of the 15 errors of a gate with an `X` on both of its qubits are an `X` on the control before the gate. -/
def leadOf (s : Nat) (q : Cell) : Nat := if Leads d s q then 4 * N.gate else 0
/-- The errors with an `X` before the first step of round `t`. -/
def freshOf (t : Nat) (q : Cell) : Nat := if CheckZ d q then N.reset else if Data d q then if t = 0 then N.reset else 2 * N.waits.sum else 0
/-- The errors with an `X` right before the measurements of round `t`. -/
def lastOf (t : Nat) (q : Cell) : Nat := if CheckZ d q ∨ Data d q ∧ t + 1 = r then N.measure else 0

/-- **The errors with an `X` at `q` before step `s` of round `t`.** -/
def weightOf (t : Nat) : Nat → Cell → Nat
  | 0, q => freshOf N d t q + leadOf N d 0 q
  | 1, q => afterOf N d 0 q + leadOf N d 1 q
  | 2, q => afterOf N d 1 q + leadOf N d 2 q
  | 3, q => afterOf N d 2 q + leadOf N d 3 q
  | _, q => afterOf N d 3 q + lastOf N d r t q

/-- The part of all weights in the rounds from `t` on that is on step `i` of the graph. -/
def totalOf (t n i : Nat) : Nat := ((spots d t n).map fun x => hit (weightOf N d r x.1 x.2.1 x.2.2) (mark d r x.1 x.2.1 x.2.2) i).sum

/-- `Follows` for this memory: what the decoder sees is that of `memory d r`, whatever the noise is. -/
abbrev ToldOf (ops : List Op) (F : Cell → Nat) (L : Nat → Nat) : Prop :=
  Follows d N.unit (memory d r 0 0).seen (signs d r) (memory d r 0 0).turns ops F L
end

variable {N : Rates} {d r t s : Nat} {ops : List Op} {F : Cell → Nat} {L : Nat → Nat}

theorem toldOf_step (odd : d % 2 = 1) (hd : 2 ≤ d) (ht : t < r) (hs : s < 4) (fine : N.Fine) (h : ToldOf N d r ops (flip d r t (s + 1)) L) :
    ToldOf N d r (stepOf N d s ++ ops) (flip d r t s)
      fun i => bill d r t (s + 1) (afterOf N d s) i + bill d r t s (leadOf N d s) i + L i := by
  obtain ⟨-, gate, idle', -, -, -⟩ := fine
  have marks := does (t := t) (s := s + 1) odd hd ht
  have layer := (h.noise (l := idle d s) (faults := fun q => _) (w := fun q => hit (2 * N.idle) (mark d r t (s + 1) q)) fun q hq => by
    refine one_acts (p := N.idle) ?_ (marks q) idle'
    have : q ∈ cells d := (List.mem_filter.1 hq).1
    rw [mem_cells] at this; unfold Data CheckX CheckZ at this; omega).noise (l := gates d s) (faults := fun g => _)
      (w := fun g i => hit (4 * N.gate) (mark d r t (s + 1) g.1) i + hit (4 * N.gate) (mark d r t (s + 1) g.2) i + hit (4 * N.gate) (mark d r t s g.1) i)
      fun g hg => two_acts (gates_here g hg).1 (gates_here g hg).2 (marks g.1) (marks g.2)
        (by rw [← flip_on hs g hg]; exact does odd hd ht g.1) gate
  have all := (Follows.through _).step (by omega) hs layer
  refine (show ToldOf N d r (stepOf N d s ++ ops) (flip d r t s) _ by
    rw [stepOf, List.append_assoc, List.append_assoc]; exact all).mono fun i => ?_
  have inside : ∀ g ∈ gates d s, g.1 ∈ cells d ∧ g.2 ∈ cells d := fun g hg => by
    simp only [mem_cells]
    rcases mem_gates.1 hg with ⟨h₁, h₂, -⟩ | ⟨h₁, h₂, -⟩
    · exact ⟨.inr (.inl h₁), .inl h₂⟩
    · exact ⟨.inl h₂, .inr (.inr h₁)⟩
  have firsts : ((gates d s).map (·.1)).Nodup := nodup_map gates_nodup gates_once
  have seconds : ((gates d s).map (·.2)).Nodup := nodup_map gates_nodup gates_once'
  have idles : (idle d s).Nodup := cells_nodup.filter _
  have free {q : Cell} (h : q ∈ idle d s) : q ∈ cells d ∧ ¬ Busy d s q := by
    have h := List.mem_filter.1 h
    have no := of_decide_eq_true h.2
    exact ⟨h.1, fun ⟨g, hg, e⟩ => e.elim (no g hg).1 (no g hg).2⟩
  have different : ((gates d s).map (·.1) ++ ((gates d s).map (·.2) ++ idle d s)).Nodup := by
    refine List.nodup_append.2 ⟨firsts, List.nodup_append.2 ⟨seconds, idles, fun q h q' h' e => ?_⟩, fun q h q' h' e => ?_⟩
    · subst e
      obtain ⟨g, hg, rfl⟩ := List.mem_map.1 h
      exact (free h').2 ⟨g, hg, .inr rfl⟩
    · subst e
      obtain ⟨g, hg, rfl⟩ := List.mem_map.1 h
      rcases List.mem_append.1 h' with h' | h'
      · obtain ⟨g', hg', e⟩ := List.mem_map.1 h'
        exact gates_apart g' hg' g hg e
      · exact (free h').2 ⟨g, hg, .inl rfl⟩
  have later := le_bill (d := d) (r := r) (t := t) (s := s + 1) different (w := afterOf N d s) (w' := afterOf N d s) (fun q hq => ⟨by
    rcases List.mem_append.1 hq with h | h
    · obtain ⟨g, hg, rfl⟩ := List.mem_map.1 h; exact (inside g hg).1
    rcases List.mem_append.1 h with h | h
    · obtain ⟨g, hg, rfl⟩ := List.mem_map.1 h; exact (inside g hg).2
    · exact (free h).1, Nat.le_refl _⟩) i
  have before := le_bill (d := d) (r := r) (t := t) (s := s) firsts (w := leadOf N d s) (w' := leadOf N d s) (fun q hq => ⟨by
    obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hq; exact (inside g hg).1, Nat.le_refl _⟩) i
  simp only [List.map_append, List.map_map, List.sum_append] at later before
  rw [sum_map_add, sum_map_add]
  have one := sum_map_le (l := gates d s) (f := fun g => hit (4 * N.gate) (mark d r t (s + 1) g.1) i)
    (g := (fun q => hit (afterOf N d s q) (mark d r t (s + 1) q) i) ∘ (·.1)) fun g hg => hit_le (by
      rw [afterOf, if_pos ⟨g, hg, .inl rfl⟩]; exact Nat.le_refl _) _ _
  have two := sum_map_le (l := gates d s) (f := fun g => hit (4 * N.gate) (mark d r t (s + 1) g.2) i)
    (g := (fun q => hit (afterOf N d s q) (mark d r t (s + 1) q) i) ∘ (·.2)) fun g hg => hit_le (by
      rw [afterOf, if_pos ⟨g, hg, .inr rfl⟩]; exact Nat.le_refl _) _ _
  have both := sum_map_le (l := gates d s) (f := fun g => hit (4 * N.gate) (mark d r t s g.1) i)
    (g := (fun q => hit (leadOf N d s q) (mark d r t s q) i) ∘ (·.1)) fun g hg => hit_le (by
      rw [leadOf, if_pos ⟨g, hg, rfl⟩]; exact Nat.le_refl _) _ _
  have rest := sum_map_le (l := idle d s) (f := fun q => hit (2 * N.idle) (mark d r t (s + 1) q) i)
    (g := fun q => hit (afterOf N d s q) (mark d r t (s + 1) q) i) fun q hq => hit_le (by
      rw [afterOf, if_neg (free hq).2]; exact Nat.le_refl _) _ _
  omega

/-! ## Between the rounds, at the start and at the end -/

/-- A layer of errors `Z` changes nothing. -/
theorem toldOf_flipZ {n : Nat} (small : n ≤ N.unit) {l : List Cell} (h : ToldOf N d r ops F L) :
    ToldOf N d r (l.map (fun q => .flipZ n (num d q)) ++ ops) F L :=
  (h.noise (l := l) (faults := fun q => _) (w := fun _ _ => 0) fun q _ => flipZ_acts (q := q) (p := n) small).mono fun i => by
    rw [show (l.map fun _ => 0).sum = 0 by induction l <;> simp_all, Nat.zero_add]; exact Nat.le_refl _

/-- A layer of errors `X` before step `s`. -/
theorem toldOf_flipX (odd : d % 2 = 1) (hd : 2 ≤ d) (ht : t < r) {n : Nat} (small : n ≤ N.unit) {l : List Cell}
    (here : ∀ q ∈ l, q.1 ≤ 2 * d ∧ F q = flip d r t s q) (h : ToldOf N d r ops F L) :
    ToldOf N d r (l.map (fun q => .flipX n (num d q)) ++ ops) F fun i => (l.map fun q => hit n (mark d r t s q) i).sum + L i :=
  h.noise (l := l) (faults := fun q => _) (w := fun q => hit n (mark d r t s q)) fun q hq =>
    flipX_acts (here q hq).1 ((here q hq).2 ▸ does odd hd ht q) small

/-- The data qubits wait before the first step of round `t`. -/
theorem toldOf_wait (odd : d % 2 = 1) (hd : 2 ≤ d) (ht : t < r) {l : List Nat} (small : ∀ w ∈ l, 3 * w ≤ N.unit) (h : ToldOf N d r ops (flip d r t 0) L) :
    ToldOf N d r (waitOf d l ++ ops) (flip d r t 0) fun i => ((datas d).map fun q => hit (2 * l.sum) (mark d r t 0 q) i).sum + L i := by
  induction l with
  | nil => exact h.mono fun i => Nat.le_add_left _ _
  | cons w l ih =>
    obtain ⟨first, small⟩ := List.forall_mem_cons.1 small
    have more := (ih small).noise (l := datas d) (faults := fun q => _) (w := fun q => hit (2 * w) (mark d r t 0 q)) fun q hq =>
      one_acts (p := w) (right_data hq) (does odd hd ht q) first
    refine (show ToldOf N d r (waitOf d (w :: l) ++ ops) (flip d r t 0) _ by
      rw [waitOf, List.flatMap_cons, List.append_assoc]; exact more).mono fun i => ?_
    simp only [List.sum_cons, Nat.mul_add, hit_add, sum_map_add]
    omega

theorem toldOf_between (odd : d % 2 = 1) (hd : 2 ≤ d) (ht : t + 1 < r) (fine : N.Fine) (h : ToldOf N d r ops (flip d r (t + 1) 0) L) :
    ToldOf N d r (betweenOf N d t ++ ops) (flip d r t 4)
      fun i => bill d r t 4 (lastOf N d r t) i + bill d r (t + 1) 0 (freshOf N d (t + 1)) i + L i := by
  obtain ⟨-, -, -, waits, measure, reset⟩ := fine
  have data := toldOf_wait odd hd ht waits h
  have new := toldOf_flipX (s := 0) odd hd ht reset (l := checksZ d) (fun q hq => ⟨right_Z hq, rfl⟩) data
  have results := (Follows.through _).betweenZ odd (show t < r by omega) new
  have old := toldOf_flipX (s := 4) odd hd (t := t) (by omega) measure (l := checksZ d) (fun q hq => ⟨right_Z hq, rfl⟩) results
  have turned := (Follows.through _).betweenX (t := t) odd (toldOf_flipZ reset (l := checksX d) old)
  refine (show ToldOf N d r (betweenOf N d t ++ ops) (flip d r t 4) _ by
    simp only [betweenOf, List.append_assoc]; exact toldOf_flipZ measure (l := checksX d) turned).mono fun i => ?_
  have before := le_bill (d := d) (r := r) (t := t) (s := 4) checksZ_nodup (w := lastOf N d r t) (w' := fun _ => N.measure) (fun q hq =>
    ⟨mem_cells.2 (.inr (.inr (mem_checksZ.1 hq))), by rw [lastOf, if_pos (.inl (mem_checksZ.1 hq))]; exact Nat.le_refl _⟩) i
  have all : (datas d ++ checksZ d).Nodup := List.nodup_append.2 ⟨datas_nodup, checksZ_nodup, fun q h q' h' e => by
    subst e; exact not_data_Z (mem_checksZ.1 h') (mem_datas.1 h)⟩
  have later := le_bill (d := d) (r := r) (t := t + 1) (s := 0) all (w := freshOf N d (t + 1)) (w' := freshOf N d (t + 1)) (fun q hq =>
    ⟨mem_cells.2 ((List.mem_append.1 hq).elim (fun h => .inl (mem_datas.1 h)) fun h => .inr (.inr (mem_checksZ.1 h))), Nat.le_refl _⟩) i
  rw [List.map_append, List.sum_append] at later
  have one := sum_map_le (l := datas d) (f := fun q => hit (2 * N.waits.sum) (mark d r (t + 1) 0 q) i)
    (g := fun q => hit (freshOf N d (t + 1) q) (mark d r (t + 1) 0 q) i) fun q hq => hit_le (by
      have := mem_datas.1 hq
      rw [freshOf, if_neg fun h => not_data_Z h this, if_pos this, if_neg (by omega)]; exact Nat.le_refl _) _ _
  have two := sum_map_le (l := checksZ d) (f := fun q => hit N.reset (mark d r (t + 1) 0 q) i)
    (g := fun q => hit (freshOf N d (t + 1) q) (mark d r (t + 1) 0 q) i) fun q hq => hit_le (by
      rw [freshOf, if_pos (mem_checksZ.1 hq)]; exact Nat.le_refl _) _ _
  simp only [Nat.add_assoc] at *
  omega

theorem toldOf_finish (odd : d % 2 = 1) (hd : 2 ≤ d) (ht : t + 1 = r) (fine : N.Fine) :
    ToldOf N d r (finishOf N d t) (flip d r t 4) (bill d r t 4 (lastOf N d r t)) := by
  obtain ⟨-, -, -, -, measure, -⟩ := fine
  have cases {q : Cell} (hq : q ∈ checksZ d ++ datas d) : CheckZ d q ∨ Data d q := (List.mem_append.1 hq).imp mem_checksZ.1 mem_datas.1
  have nothing : ToldOf N d r [] (fun _ => 0) fun _ => 0 := .nil (memory d r 0 0).seen_views
  have results := (Follows.through _).finishZ odd ht nothing
  have old := toldOf_flipX (s := 4) odd hd (t := t) (by omega) measure (l := checksZ d ++ datas d)
    (fun q hq => ⟨right ((cases hq).elim (fun h => .inr (.inl h)) .inl), rfl⟩) results
  have turned := (Follows.through _).finishX (t := t) odd old
  refine (show ToldOf N d r (finishOf N d t) (flip d r t 4) _ by exact toldOf_flipZ measure (l := checksX d) turned).mono fun i => ?_
  exact le_bill (d := d) (r := r) (t := t) (s := 4) checks_datas_nodup (w := lastOf N d r t) (w' := fun _ => N.measure) (fun q hq =>
    ⟨mem_cells.2 ((cases hq).elim (fun h => .inr (.inr h)) .inl), by
      rw [lastOf, if_pos ((cases hq).imp id fun h => ⟨h, ht⟩)]; exact Nat.le_refl _⟩) i

/-! ## All rounds -/

theorem totalOf_succ (t n i : Nat) : totalOf N d r t (n + 1) i =
    bill d r t 0 (weightOf N d r t 0) i + (bill d r t 1 (weightOf N d r t 1) i + (bill d r t 2 (weightOf N d r t 2) i +
      (bill d r t 3 (weightOf N d r t 3) i + (bill d r t 4 (weightOf N d r t 4) i + totalOf N d r (t + 1) n i)))) := by
  have five : List.range 5 = [0, 1, 2, 3, 4] := rfl
  simp only [totalOf, spots, List.range'_succ, List.flatMap_cons, List.map_append, List.sum_append, five, List.flatMap_nil, List.append_nil, List.map_map, Nat.add_assoc]
  rfl

/-- The steps of one round, before operations that begin with its measurements. -/
theorem toldOf_round (odd : d % 2 = 1) (hd : 2 ≤ d) (ht : t < r) (fine : N.Fine) (h : ToldOf N d r ops (flip d r t 4) L) :
    ToldOf N d r (stepOf N d 0 ++ (stepOf N d 1 ++ (stepOf N d 2 ++ (stepOf N d 3 ++ ops)))) (flip d r t 0) fun i =>
      bill d r t 0 (leadOf N d 0) i + bill d r t 1 (weightOf N d r t 1) i + bill d r t 2 (weightOf N d r t 2) i + bill d r t 3 (weightOf N d r t 3) i +
        bill d r t 4 (afterOf N d 3) i + L i := by
  have h₃ := toldOf_step (s := 3) odd hd ht (by omega) fine h
  have h₂ := toldOf_step (s := 2) odd hd ht (by omega) fine h₃
  have h₁ := toldOf_step (s := 1) odd hd ht (by omega) fine h₂
  refine (toldOf_step (s := 0) odd hd ht (by omega) fine h₁).mono fun i => ?_
  have w₁ : bill d r t 1 (weightOf N d r t 1) i = _ := bill_add (afterOf N d 0) (leadOf N d 1) i
  have w₂ : bill d r t 2 (weightOf N d r t 2) i = _ := bill_add (afterOf N d 1) (leadOf N d 2) i
  have w₃ : bill d r t 3 (weightOf N d r t 3) i = _ := bill_add (afterOf N d 2) (leadOf N d 3) i
  rw [w₁, w₂, w₃]
  simp only [Nat.zero_add, show (1 : Nat) + 1 = 2 from rfl, show (2 : Nat) + 1 = 3 from rfl, show (3 : Nat) + 1 = 4 from rfl]
  omega

/-- The last rounds, from round `t` on. -/
theorem toldOf_rounds (odd : d % 2 = 1) (hd : 2 ≤ d) (fine : N.Fine) (n : Nat) : ∀ t, t + n + 1 = r →
    ∃ L, ToldOf N d r (roundsOf N d t n) (flip d r t 0) L ∧ ∀ i, bill d r t 0 (freshOf N d t) i + L i ≤ totalOf N d r t (n + 1) i := by
  induction n with
  | zero =>
    intro t ht
    refine ⟨_, toldOf_round odd hd (by omega) fine (toldOf_finish odd hd ht fine), fun i => ?_⟩
    have w₀ : bill d r t 0 (weightOf N d r t 0) i = _ := bill_add (freshOf N d t) (leadOf N d 0) i
    have w₄ : bill d r t 4 (weightOf N d r t 4) i = _ := bill_add (afterOf N d 3) (lastOf N d r t) i
    rw [totalOf_succ, w₀, w₄]
    omega
  | succ n ih =>
    intro t ht
    obtain ⟨L, told, le⟩ := ih (t + 1) (by omega)
    refine ⟨_, toldOf_round odd hd (by omega) fine (toldOf_between odd hd (by omega) fine told), fun i => ?_⟩
    have w₀ : bill d r t 0 (weightOf N d r t 0) i = _ := bill_add (freshOf N d t) (leadOf N d 0) i
    have w₄ : bill d r t 4 (weightOf N d r t 4) i = _ := bill_add (afterOf N d 3) (lastOf N d r t) i
    rw [totalOf_succ, w₀, w₄]
    have := le i
    omega

/-- **All errors of the memory**, as steps of the graph with their weights. -/
theorem memoryOf_follows (odd : d % 2 = 1) (hd : 2 ≤ d) (hr : 1 ≤ r) (fine : N.Fine) :
    ∃ F, ToldOf N d r (memoryOf N d r).ops F (totalOf N d r 0 r) := by
  obtain ⟨L, told, le⟩ := toldOf_rounds (r := r) odd hd fine (r - 1) 0 (by omega)
  obtain ⟨-, -, -, -, -, reset⟩ := fine
  have z := toldOf_flipX (s := 0) odd hd hr reset (l := checksZ d) (fun q hq => ⟨right_Z hq, rfl⟩) told
  have x := (Follows.through _).startX (toldOf_flipZ reset (l := checksX d) ((Follows.through _).startZ z))
  have y := toldOf_flipX (s := 0) odd hd hr reset (l := datas d) (fun q hq => ⟨right_data hq, if_neg fun h => not_data_Z h (mem_datas.1 hq)⟩) x
  refine ⟨_, (show ToldOf N d r (memoryOf N d r).ops _ _ by
    simp only [memoryOf, startOf, List.append_assoc]
    exact (Follows.through _).startData y).mono fun i => ?_⟩
  have all : (datas d ++ checksZ d).Nodup := List.nodup_append.2 ⟨datas_nodup, checksZ_nodup, fun q h q' h' e => by
    subst e; exact not_data_Z (mem_checksZ.1 h') (mem_datas.1 h)⟩
  have first := le_bill (d := d) (r := r) (t := 0) (s := 0) all (w := freshOf N d 0) (w' := freshOf N d 0) (fun q hq =>
    ⟨mem_cells.2 ((List.mem_append.1 hq).elim (fun h => .inl (mem_datas.1 h)) fun h => .inr (.inr (mem_checksZ.1 h))), Nat.le_refl _⟩) i
  rw [List.map_append, List.sum_append] at first
  have one := sum_map_le (l := datas d) (f := fun q => hit N.reset (mark d r 0 0 q) i)
    (g := fun q => hit (freshOf N d 0 q) (mark d r 0 0 q) i) fun q hq => hit_le (by
      have := mem_datas.1 hq
      rw [freshOf, if_neg fun h => not_data_Z h this, if_pos this, if_pos rfl]; exact Nat.le_refl _) _ _
  have two := sum_map_le (l := checksZ d) (f := fun q => hit N.reset (mark d r 0 0 q) i)
    (g := fun q => hit (freshOf N d 0 q) (mark d r 0 0 q) i) fun q hq => hit_le (by
      rw [freshOf, if_pos (mem_checksZ.1 hq)]; exact Nat.le_refl _) _ _
  have := le i
  rw [show r - 1 + 1 = r by omega] at this
  omega

end Memory
end LerProof
