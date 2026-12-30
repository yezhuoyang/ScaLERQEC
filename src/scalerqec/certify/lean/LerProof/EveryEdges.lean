import LerProof.EveryApart
import LerProof.EveryCalm
import LerProof.EveryLeast
import LerProof.EveryWeights
/-!
# The noise of a memory as independent errors on the edges

Each flip of the noise SD6 of a memory is an error on one edge of the graph.  Two flips on the same edge undo each other, so an edge has an error if an odd number of its flips
happens (`odds`), and different edges are independent.  For every event `A` about what is seen of the errors (`memory_edges`),

    ℙ[A] ≥ κ · ℙ[ the errors on the edges make A ],        κ = (1 - (8p/15)²)^(gates) · (1 - 150 (p/15)²)^(2 · data qubits)

Edge `i` has an error with a probability of at most `n i · p/15`, where `n i` is its price, and of at least `(1 - S · p/15)` times the flips of `flipsFrom` on it.
Here no part of the noise is left out: `κ` is almost 1, and it is there because the three flips of a gate, and the two of a data qubit in the first or the last layer, are not
quite independent.
-/
namespace LerProof.Memory
open DecoderProof Track

private theorem le_of_same {a b : Rat} (h : a = b) : a ≤ b := h ▸ Rat.le_refl

/-! ## An odd number of flips -/

/-- How likely an odd number of independent flips is. -/
def odds (l : List Rat) : Rat := l.foldr (fun q s => q + s - 2 * q * s) 0

theorem odds_cons (q : Rat) (l : List Rat) : odds (q :: l) = q + odds l - 2 * q * odds l := rfl

theorem odds_bounds {l : List Rat} (h : ∀ q ∈ l, 0 ≤ q ∧ q ≤ 1) : 0 ≤ odds l ∧ odds l ≤ 1 ∧ odds l ≤ l.sum ∧ l.sum * (1 - l.sum) ≤ odds l := by
  induction l with
  | nil => exact ⟨Rat.le_refl, by decide, Rat.le_refl, by rw [List.sum_nil, Rat.zero_mul]; exact Rat.le_refl⟩
  | cons q l ih =>
    obtain ⟨⟨q₀, q₁⟩, h⟩ := List.forall_mem_cons.1 h
    obtain ⟨a, b, c, e⟩ := ih h
    have s₀ : 0 ≤ l.sum := Rat.le_trans a c
    rw [odds_cons, List.sum_cons]
    generalize odds l = s at *
    generalize l.sum = S at *
    have h₁ := Rat.mul_nonneg q₀ a
    have h₂ := Rat.mul_nonneg q₀ (show 0 ≤ 1 - s by grind)
    have h₃ := Rat.mul_nonneg (show 0 ≤ 1 - q by grind) a
    have h₄ := Rat.mul_nonneg (show 0 ≤ 1 - q by grind) (show 0 ≤ 1 - s by grind)
    have h₅ := Rat.mul_nonneg q₀ (show 0 ≤ S - s by grind)
    have h₆ := Rat.mul_nonneg q₀ q₀
    exact ⟨by grind, by grind, by grind, by grind⟩

/-- One more flip at one position. -/
theorem Ex_flip (q : Rat) : ∀ (ps : List Rat) {j : Nat}, j < ps.length → ∀ F : Choice → Rat,
    Ex (ps.set j (q + ps.getD j 0 - 2 * q * ps.getD j 0)) F = q * Ex ps (fun e => F (toggle e (some j))) + (1 - q) * Ex ps F := by
  intro ps
  induction ps with
  | nil => exact fun h => absurd h (Nat.not_lt_zero _)
  | cons p ps ih =>
    intro j hj F
    cases j with
    | zero =>
      have t (b : Bool) (e : Choice) : toggle (cons b e) (some 0) = cons (!b) e := put_cons_zero b (!b) e
      simp only [List.set_cons_zero, List.getD_cons_zero, Ex, t, Bool.not_false, Bool.not_true]; grind
    | succ j =>
      have t (b : Bool) (e : Choice) : toggle (cons b e) (some (j + 1)) = cons b (toggle e (some j)) := (cons_put b _ e j).symm
      have lt : j < ps.length := Nat.lt_of_succ_lt_succ hj
      simp only [List.set_cons_succ, List.getD_cons_succ, Ex, t, ih lt]; grind

/-! ## The flips on each edge -/

variable (d r : Nat)

/-- The edge of a flip. -/
def Entry.mark (e : Entry) : Option Nat := e.2.bind fun e => if e ∈ steps d r then some (index d r e) else none

/-- The rates of the flips on edge `i`, together. -/
def share (V : List Entry) (i : Nat) : Nat := (V.map fun e => hit e.1 (e.mark d r) i).sum

/-- The probabilities of the flips on edge `i`. -/
def onEdge (x : Rat) (V : List Entry) (i : Nat) : List Rat := (V.filter fun e => e.mark d r = some i).map fun e => e.1 * x

/-- How likely an error on each edge is. -/
def edgeOdds (x : Rat) (V : List Entry) : List Rat := (List.range (net d r).m).map fun i => odds (onEdge d r x V i)

variable {d r} {x : Rat}

theorem share_append (V V' : List Entry) (i : Nat) : share d r (V ++ V') i = share d r V i + share d r V' i := by
  simp only [share, List.map_append, List.sum_append]

theorem onEdge_sum (V : List Entry) (i : Nat) : (onEdge d r x V i).sum = share d r V i * x := by
  induction V with
  | nil => simp [onEdge, share]
  | cons e V ih =>
    have : share d r (e :: V) i = hit e.1 (e.mark d r) i + share d r V i := by simp only [share, List.map_cons, List.sum_cons]
    rw [this, Rat.natCast_add, Rat.add_mul, ← ih, onEdge, onEdge, List.filter_cons]
    unfold hit
    by_cases h : e.mark d r = some i
    · rw [if_pos (decide_eq_true h), if_pos h, List.map_cons, List.sum_cons]
    · rw [if_neg (by simpa using h), if_neg h, show ((0 : Nat) : Rat) = 0 from rfl, Rat.zero_mul, Rat.zero_add]

theorem edgeOdds_length (V : List Entry) : (edgeOdds d r x V).length = (net d r).m := by rw [edgeOdds, List.length_map, List.length_range]

theorem edgeOdds_get (V : List Entry) (i : Nat) (hi : i < (net d r).m) : (edgeOdds d r x V).getD i 0 = odds (onEdge d r x V i) := by
  rw [edgeOdds, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_range hi]; rfl

section
variable {V : List Entry} (rates : ∀ e ∈ V, 0 ≤ (e.1 : Rat) * x ∧ (e.1 : Rat) * x ≤ 1)
include rates

private theorem onEdge_rates (i : Nat) : ∀ q ∈ onEdge d r x V i, 0 ≤ q ∧ q ≤ 1 := fun q hq => by
  obtain ⟨e, he, rfl⟩ := List.mem_map.1 hq; exact rates e (List.mem_filter.1 he).1

theorem edgeOdds_law : Law (edgeOdds d r x V) := fun p hp => by
  obtain ⟨i, _, rfl⟩ := List.mem_map.1 hp
  have := odds_bounds (onEdge_rates (d := d) (r := r) rates i); exact ⟨this.1, this.2.1⟩

/-- An edge has an error with at most the probability of all its flips together, and hardly less. -/
theorem edgeOdds_bounds (i : Nat) (hi : i < (net d r).m) : (edgeOdds d r x V).getD i 0 ≤ share d r V i * x ∧
    share d r V i * x * (1 - share d r V i * x) ≤ (edgeOdds d r x V).getD i 0 := by
  have := odds_bounds (onEdge_rates (d := d) (r := r) rates i)
  rw [onEdge_sum] at this
  rw [edgeOdds_get V i hi]; exact this.2.2
end

/-- **The flips as errors on the edges.** -/
theorem flipping_edges {V : List Entry} (known : ∀ e ∈ V, Does (signs d r) (e.flip d r x).2 (e.mark d r)) : ∀ g : Nat → Rat,
    flipping (V.map (Entry.flip d r x)) g = Ex (edgeOdds d r x V) fun z => g (pick (signs d r) z) := by
  induction V with
  | nil =>
    intro g
    have none : ∀ (l : List Nat) (F : Choice → Rat), Ex (l.map fun _ => 0) F = F DecoderProof.quiet := fun l => by
      induction l with
      | nil => exact fun _ => rfl
      | cons i l ih =>
        intro F
        have : cons false DecoderProof.quiet = DecoderProof.quiet := by funext j; cases j <;> rfl
        rw [List.map_cons, Ex, ih, ih, this]; grind
    show g 0 = Ex ((List.range _).map fun i => 0) _
    rw [none, pick_quiet]
  | cons e V ih =>
    intro g
    obtain ⟨mine, known⟩ := List.forall_mem_cons.1 known
    rw [List.map_cons, flipping, ih known, ih known]
    have more : edgeOdds d r x (e :: V) = match e.mark d r with
        | none => edgeOdds d r x V
        | some j => (edgeOdds d r x V).set j (e.1 * x + (edgeOdds d r x V).getD j 0 - 2 * (e.1 * x) * (edgeOdds d r x V).getD j 0) := by
      cases h : e.mark d r with
      | none => refine List.map_congr_left fun i _ => ?_; rw [onEdge, List.filter_cons, h, if_neg (by simp)]; rfl
      | some j =>
        have lt : j < (net d r).m := by have := mine.named j h; rwa [signs, List.length_map] at this
        refine List.ext_getElem (by rw [List.length_set, edgeOdds_length, edgeOdds_length]) fun i hi hi' => ?_
        have hi : i < (net d r).m := by rwa [edgeOdds_length] at hi
        rw [List.getElem_set]
        have at_ (V : List Entry) (h : i < (edgeOdds d r x V).length) : (edgeOdds d r x V)[i] = odds (onEdge d r x V i) := by
          simp only [edgeOdds, List.getElem_map, List.getElem_range]
        by_cases same : j = i
        · subst same
          rw [if_pos rfl, at_, edgeOdds_get V j lt, onEdge, List.filter_cons, h, if_pos (by simp)]; exact odds_cons _ _
        · rw [if_neg same, at_, at_, onEdge, List.filter_cons, h, if_neg (by simpa using same)]; rfl
    have on : (e.flip d r x).1 = e.1 * x := rfl
    rw [on, more]
    cases h : e.mark d r with
    | none =>
      have zero : (e.flip d r x).2 = 0 := by
        have := mine.flips DecoderProof.quiet
        rw [h] at this
        simpa [toggle, pick_quiet] using this.symm
      simp only [zero, Nat.zero_xor]; grind
    | some j =>
      have lt : j < (edgeOdds d r x V).length := by rw [edgeOdds_length]; have := mine.named j h; rwa [signs, List.length_map] at this
      rw [Ex_flip _ _ lt]
      have : ∀ z, pick (signs d r) (toggle z (some j)) = (e.flip d r x).2 ^^^ pick (signs d r) z := fun z => by
        have := mine.flips z; rw [h] at this; rw [this, Nat.xor_comm]
      simp only [this]

/-! ## All flips of the memory -/

variable (d) in
/-- The flips that `flipsFrom` leaves out, from the end of round `t` on: the results and the preparations of the checks `Z`, and the rest of the last layer. -/
def otherFlips (t : Nat) : Nat → List Entry
  | 0 => (checksZ d).map (fun q => (15, ends d t 4 q)) ++ (datas d).map fun q => (5, ends d (t + 1) 0 q)
  | n + 1 => ((checksZ d).map (fun q => (15, ends d t 4 q)) ++ (checksZ d).map fun q => (15, ends d (t + 1) 0 q)) ++ otherFlips (t + 1) n

variable (d) in
/-- **All flips of the noise SD6** in a memory with `r` rounds. -/
def allFlips (r : Nat) : List Entry :=
  flipsFrom d 0 r ++ (((datas d).map (fun q => (5, ends d 0 0 q)) ++ (checksZ d).map fun q => (15, ends d 0 0 q)) ++ otherFlips d 0 (r - 1))

/-! ### Their prices -/

/-- A layer of flips on some of the qubits. -/
theorem share_layer {l : List Cell} (nodup : l.Nodup) {w w' : Cell → Nat} {t s : Nat} (le : ∀ q ∈ l, q ∈ cells d ∧ w' q ≤ w q) (i : Nat) :
    share d r (l.map fun q => (w' q, ends d t s q)) i ≤ bill d r t s w i := by
  rw [share, List.map_map]; exact le_bill nodup le i

private theorem ends_data {t : Nat} {q : Cell} (h : Data d q) : ends d (t + 1) 0 q = ends d t 4 q := by
  unfold ends; rw [if_pos h, if_pos h]; rfl

/-- Two layers on the same qubits. -/
theorem share_both (l : List Cell) (m n : Nat) (f : Cell → Option (Point × Point)) (i : Nat) :
    share d r (l.map fun q => (m, f q)) i + share d r (l.map fun q => (n, f q)) i = share d r (l.map fun q => (m + n, f q)) i := by
  induction l with
  | nil => rfl
  | cons q l ih =>
    simp only [share, List.map_cons, List.sum_cons] at ih ⊢
    have : hit (m + n) (Entry.mark d r (m + n, f q)) i = hit m (Entry.mark d r (m, f q)) i + hit n (Entry.mark d r (n, f q)) i := by
      show hit _ ((f q).bind _) i = hit _ ((f q).bind _) i + hit _ ((f q).bind _) i
      unfold hit; split <;> omega
    omega

/-- The flips of one step. -/
theorem share_step {t s : Nat} (i : Nat) : share d r (stepFlips d t s) i ≤ bill d r t (s + 1) (after d 1 s) i + bill d r t s (lead d 1 s) i := by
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
  have later := share_layer (d := d) (r := r) (t := t) (s := s + 1) different (w := after d 1 s) (w' := after d 1 s) (fun q hq => ⟨by
    rcases List.mem_append.1 hq with h | h
    · obtain ⟨g, hg, rfl⟩ := List.mem_map.1 h; exact (inside g hg).1
    rcases List.mem_append.1 h with h | h
    · obtain ⟨g, hg, rfl⟩ := List.mem_map.1 h; exact (inside g hg).2
    · exact (free h).1, Nat.le_refl _⟩) i
  have before := share_layer (d := d) (r := r) (t := t) (s := s) firsts (w := lead d 1 s) (w' := lead d 1 s) (fun q hq => ⟨by
    obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hq; exact (inside g hg).1, Nat.le_refl _⟩) i
  rw [List.map_append, List.map_append, share_append, share_append, List.map_map, List.map_map] at later
  rw [List.map_map] at before
  have same {l : List Cell} {f g : Cell → Entry} (h : ∀ q ∈ l, f q = g q) : share d r (l.map f) i = share d r (l.map g) i := by rw [List.map_congr_left h]
  have rest := same (l := idle d s) (f := fun q => (after d 1 s q, ends d t (s + 1) q)) (g := fun q => (10, ends d t (s + 1) q)) fun q hq => by
    show (after d 1 s q, ends d t (s + 1) q) = (10, ends d t (s + 1) q)
    rw [after, if_neg (free hq).2]
  have pairs : share d r ((gates d s).flatMap fun g => [(4, ends d t (s + 1) g.1), (4, ends d t (s + 1) g.2), (4, ends d t s g.1)]) i =
      share d r ((gates d s).map ((fun q => (after d 1 s q, ends d t (s + 1) q)) ∘ (·.1))) i + (share d r ((gates d s).map ((fun q => (after d 1 s q, ends d t (s + 1) q)) ∘ (·.2))) i +
        share d r ((gates d s).map ((fun q => (lead d 1 s q, ends d t s q)) ∘ (·.1))) i) := by
    have all : ∀ l : List (Cell × Cell), (∀ g ∈ l, g ∈ gates d s) → share d r (l.flatMap fun g => [(4, ends d t (s + 1) g.1), (4, ends d t (s + 1) g.2), (4, ends d t s g.1)]) i =
        share d r (l.map ((fun q => (after d 1 s q, ends d t (s + 1) q)) ∘ (·.1))) i + (share d r (l.map ((fun q => (after d 1 s q, ends d t (s + 1) q)) ∘ (·.2))) i +
          share d r (l.map ((fun q => (lead d 1 s q, ends d t s q)) ∘ (·.1))) i) := fun l => by
      induction l with
      | nil => exact fun _ => rfl
      | cons g l ih =>
        intro h
        obtain ⟨hg, h⟩ := List.forall_mem_cons.1 h
        rw [List.flatMap_cons, share_append, ih h]
        have a : after d 1 s g.1 = 4 := by rw [after, if_pos ⟨g, hg, .inl rfl⟩]
        have b : after d 1 s g.2 = 4 := by rw [after, if_pos ⟨g, hg, .inr rfl⟩]
        have c : lead d 1 s g.1 = 4 := by rw [lead, if_pos ⟨g, hg, rfl⟩]
        simp only [share, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Function.comp, a, b, c]; omega
    exact all _ fun _ => id
  rw [stepFlips, share_append, pairs]
  omega

/-- The flips of one round. -/
theorem share_round {t : Nat} (i : Nat) : share d r (roundFlips d t) i ≤ bill d r t 0 (lead d 1 0) i + bill d r t 1 (weight d r 1 t 1) i + bill d r t 2 (weight d r 1 t 2) i +
    bill d r t 3 (weight d r 1 t 3) i + bill d r t 4 (after d 1 3) i := by
  have w₁ : bill d r t 1 (weight d r 1 t 1) i = _ := bill_add (after d 1 0) (lead d 1 1) i
  have w₂ : bill d r t 2 (weight d r 1 t 2) i = _ := bill_add (after d 1 1) (lead d 1 2) i
  have w₃ : bill d r t 3 (weight d r 1 t 3) i = _ := bill_add (after d 1 2) (lead d 1 3) i
  have h₀ := share_step (d := d) (r := r) (t := t) (s := 0) i
  have h₁ := share_step (d := d) (r := r) (t := t) (s := 1) i
  have h₂ := share_step (d := d) (r := r) (t := t) (s := 2) i
  have h₃ := share_step (d := d) (r := r) (t := t) (s := 3) i
  simp only [Nat.zero_add, show (1 : Nat) + 1 = 2 from rfl, show (2 : Nat) + 1 = 3 from rfl, show (3 : Nat) + 1 = 4 from rfl] at h₀ h₁ h₂ h₃
  rw [w₁, w₂, w₃, roundFlips, share_append, share_append, share_append]
  omega

/-- The checks `Z` and the data qubits in one layer. -/
private theorem share_all {w : Cell → Nat} {m n t s : Nat} (hm : ∀ q, CheckZ d q → m ≤ w q) (hn : ∀ q, Data d q → n ≤ w q) (i : Nat) :
    share d r ((checksZ d).map fun q => (m, ends d t s q)) i + share d r ((datas d).map fun q => (n, ends d t s q)) i ≤ bill d r t s w i := by
  have := share_layer (d := d) (r := r) (t := t) (s := s) checks_datas_nodup (w := w) (w' := fun q => if CheckZ d q then m else n) (fun q hq => by
    rcases List.mem_append.1 hq with h | h
    · have h := mem_checksZ.1 h; exact ⟨mem_cells.2 (.inr (.inr h)), by show (if CheckZ d q then m else n) ≤ w q; rw [if_pos h]; exact hm q h⟩
    · have h := mem_datas.1 h; exact ⟨mem_cells.2 (.inl h), by show (if CheckZ d q then m else n) ≤ w q; rw [if_neg fun z => not_data_Z z h]; exact hn q h⟩) i
  rw [List.map_append, share_append] at this
  have a : (checksZ d).map (fun q => ((if CheckZ d q then m else n, ends d t s q) : Entry)) = (checksZ d).map fun q => (m, ends d t s q) :=
    List.map_congr_left fun q hq => by rw [if_pos (mem_checksZ.1 hq)]
  have b : (datas d).map (fun q => ((if CheckZ d q then m else n, ends d t s q) : Entry)) = (datas d).map fun q => (n, ends d t s q) :=
    List.map_congr_left fun q hq => by rw [if_neg fun z => not_data_Z z (mem_datas.1 hq)]
  rwa [a, b] at this

private theorem share_none (l : List Cell) (f : Cell → Option (Point × Point)) (i : Nat) : share d r (l.map fun q => (0, f q)) i = 0 := by
  have := share_both (d := d) (r := r) l 0 0 f i; simp only [Nat.add_zero] at this; omega

/-- All flips from round `t` on. -/
private theorem share_rounds (n : Nat) : ∀ t, t + n + 1 = r → ∀ i, share d r (roundFlips d t) i + share d r (flipsFrom d (t + 1) n) i + share d r (otherFlips d t n) i +
    bill d r t 0 (fresh d 1 t) i ≤ total d r 1 t (n + 1) i := by
  induction n with
  | zero =>
    intro t ht i
    have w₀ : bill d r t 0 (weight d r 1 t 0) i = _ := bill_add (fresh d 1 t) (lead d 1 0) i
    have w₄ : bill d r t 4 (weight d r 1 t 4) i = _ := bill_add (after d 1 3) (last d r 1 t) i
    have round := share_round (d := d) (r := r) (t := t) i
    have rest := share_all (d := d) (r := r) (t := t) (s := 4) (w := last d r 1 t) (m := 15) (n := 15)
      (fun q h => by rw [last, if_pos (.inl h)]; omega) (fun q h => by rw [last, if_pos (.inr ⟨h, ht⟩)]; omega) i
    have both := share_both (d := d) (r := r) (datas d) 10 5 (ends d (t + 1) 0) i
    have same : (datas d).map (fun q => ((15, ends d (t + 1) 0 q) : Entry)) = (datas d).map fun q => (15, ends d t 4 q) :=
      List.map_congr_left fun q hq => by rw [ends_data (mem_datas.1 hq)]
    rw [show 10 + 5 = 15 from rfl, same] at both
    rw [total_succ, w₀, w₄, flipsFrom, dataFlips, otherFlips, share_append]
    omega
  | succ n ih =>
    intro t ht i
    have w₀ : bill d r t 0 (weight d r 1 t 0) i = _ := bill_add (fresh d 1 t) (lead d 1 0) i
    have w₄ : bill d r t 4 (weight d r 1 t 4) i = _ := bill_add (after d 1 3) (last d r 1 t) i
    have round := share_round (d := d) (r := r) (t := t) i
    have old := share_all (d := d) (r := r) (t := t) (s := 4) (w := last d r 1 t) (m := 15) (n := 0)
      (fun q h => by rw [last, if_pos (.inl h)]; omega) (fun q h => Nat.zero_le _) i
    have new := share_all (d := d) (r := r) (t := t + 1) (s := 0) (w := fresh d 1 (t + 1)) (m := 15) (n := 10)
      (fun q h => by rw [fresh, if_pos h]; omega) (fun q h => by rw [fresh, if_neg fun z => not_data_Z z h, if_pos h, if_neg (by omega)]; omega) i
    have none := share_none (d := d) (r := r) (datas d) (ends d t 4) i
    have next := ih (t + 1) (by omega) i
    rw [total_succ, w₀, w₄, flipsFrom, dataFlips, otherFlips, share_append, share_append, share_append, share_append]
    omega

/-- **The price of an edge** is at least what all its flips have together. -/
theorem share_le (odd : d % 2 = 1) (hd : 2 ≤ d) (hr : 1 ≤ r) {e : Point × Point} (he : e ∈ steps d r) : share d r (allFlips d r) (index d r e) ≤ fifteenths d e := by
  obtain ⟨n, rfl⟩ : ∃ n, r = n + 1 := ⟨r - 1, by omega⟩
  have price := total_le_price (a := 1) odd hd he
  have rounds := share_rounds (d := d) (r := n + 1) n 0 (by omega) (index d (n + 1) e)
  have new := share_all (d := d) (r := n + 1) (t := 0) (s := 0) (w := fresh d 1 0) (m := 15) (n := 15)
    (fun q h => by rw [fresh, if_pos h]; omega) (fun q h => by rw [fresh, if_neg fun z => not_data_Z z h, if_pos h, if_pos rfl]; omega) (index d (n + 1) e)
  have both := share_both (d := d) (r := n + 1) (datas d) 10 5 (ends d 0 0) (index d (n + 1) e)
  rw [show 10 + 5 = 15 from rfl] at both
  rw [Nat.zero_add] at rounds
  rw [allFlips, flipsFrom, dataFlips, share_append, share_append, share_append, share_append, share_append, Nat.zero_add, Nat.add_sub_cancel]
  omega

theorem share_flips (i : Nat) : share d r (flipsFrom d 0 r) i ≤ share d r (allFlips d r) i := by rw [allFlips, share_append]; omega

/-! ### The noise has all of them -/

namespace Calm
variable {den : Nat} {view : (Nat → Bool) → Nat} {R : Nat → Nat} {κ : Rat} {ops : List Op} {F : Cell → Nat} {fs : List (Rat × Nat)}

theorem perm (h : Calm d den view R κ ops F fs) {fs' : List (Rat × Nat)} (p : fs.Perm fs') : Calm d den view R κ ops F fs' :=
  ⟨h.tracks, h.nonneg, fun a ha => h.rates a (p.mem_iff.2 ha), fun g g₀ s => by rw [← Ways.flipping_perm p]; exact h.least g g₀ s⟩

/-- **A flip as two flips**, but for the factor `1 - 150 x²`. -/
theorem halves (h : Calm d den view R κ ops F fs) {l : List Fault} (small : (l.map Fault.p).sum ≤ den) {E : Nat} {x : Rat} (x₀ : 0 ≤ x) (x₁ : 60 * x ≤ 1)
    (acts : ∀ (f : Nat → Rat), rsum (options (fun n => F (seat d n)) (fun _ => 0) R den l 1) (fun b => b.1 * f b.2) = 15 * x * f E + (1 - 15 * x) * f 0) :
    Calm d den view R (κ * (1 - 150 * x * x)) (.noise l :: ops) F ((10 * x, E) :: (5 * x, E) :: fs) := by
  have xx : 0 ≤ x * x := Rat.mul_nonneg x₀ x₀
  have xx₁ : 60 * (x * x) ≤ x := by have := Rat.mul_le_mul_of_nonneg_right x₁ x₀; grind
  refine h.noise (es := [(10 * x, E), (5 * x, E)]) small (by grind) (fun a ha => ?_) fun f f₀ => ?_
  · simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl <;> exact ⟨by grind, by grind⟩
  · have none : (1 - 150 * x * x) * (1 - 15 * x + 100 * x * x) ≤ 1 - 15 * x := by
      have a := Rat.mul_nonneg xx xx
      have b := Rat.mul_nonneg xx x₀
      have c := Rat.mul_nonneg xx (show 0 ≤ x - 60 * (x * x) by grind)
      have e := Rat.mul_nonneg xx (show 0 ≤ 1 - 60 * x by grind)
      grind
    have some : (1 - 150 * x * x) * (15 * x - 100 * x * x) ≤ 15 * x := by
      have b := Rat.mul_nonneg xx x₀
      have c := Rat.mul_nonneg b (show 0 ≤ 1 - 60 * x by grind)
      grind
    have a := Rat.mul_le_mul_of_nonneg_right none (f₀ 0)
    have b := Rat.mul_le_mul_of_nonneg_right some (f₀ E)
    rw [acts]; simp only [flipping, Nat.xor_zero, Nat.xor_self]; grind

theorem halveses (h : Calm d den view R κ ops F fs) {α : Type} {l : List α} {faults : α → List Fault} {E : α → Nat} {x : Rat} (x₀ : 0 ≤ x) (x₁ : 60 * x ≤ 1)
    (acts : ∀ y ∈ l, ∀ (f : Nat → Rat), rsum (options (fun n => F (seat d n)) (fun _ => 0) R den (faults y) 1) (fun b => b.1 * f b.2) = 15 * x * f (E y) + (1 - 15 * x) * f 0)
    (small : ∀ y ∈ l, ((faults y).map Fault.p).sum ≤ den) :
    Calm d den view R (κ * (1 - 150 * x * x) ^ l.length) (l.map (fun y => .noise (faults y)) ++ ops) F
      (l.map (fun y => (10 * x, E y)) ++ (l.map (fun y => (5 * x, E y)) ++ fs)) := by
  induction l with
  | nil => rwa [List.length_nil, Rat.pow_zero, Rat.mul_one]
  | cons y l ih =>
    rw [List.length_cons, Rat.pow_succ, ← Rat.mul_assoc]
    refine ((ih (fun z hz => acts z (.tail _ hz)) fun z hz => small z (.tail _ hz)).halves (small y (.head _)) x₀ x₁ (acts y (.head _))).perm ?_
    exact .cons _ (List.perm_middle (l₁ := l.map _)).symm
end Calm

section
variable {a b t : Nat} (pos : 0 < b) (small : 4 * a ≤ b)
include pos small

private theorem unit_bounds : 0 ≤ (a : Rat) / (15 * b : Nat) ∧ 60 * ((a : Rat) / (15 * b : Nat)) ≤ 1 := by
  have b₀ : (0 : Rat) < (15 * b : Nat) := by exact_mod_cast (show 0 < 15 * b by omega)
  have h : (60 * a : Rat) ≤ (15 * b : Nat) := by exact_mod_cast (show 60 * a ≤ 15 * b by omega)
  have := Rat.mul_le_mul_of_nonneg_right h (Rat.le_of_lt (Rat.inv_pos.2 b₀))
  rw [Rat.mul_assoc, Rat.mul_inv_cancel _ (Rat.ne_of_gt b₀), ← Rat.div_def] at this
  exact ⟨ratio_nonneg _ _, this⟩

omit pos small in
private theorem ten : 2 * (((5 * a : Nat) : Rat) / (15 * b : Nat)) = 10 * ((a : Rat) / (15 * b : Nat)) := by
  rw [Rat.natCast_mul 5 a]; have : ((5 : Nat) : Rat) = 5 := rfl
  grind

omit pos small in
private theorem fifteen : ((15 * a : Nat) : Rat) / (15 * b : Nat) = 15 * ((a : Rat) / (15 * b : Nat)) := by
  rw [Rat.natCast_mul 15 a]; have : ((15 : Nat) : Rat) = 15 := rfl
  grind

variable {κ : Rat} {ops : List Op} {F : Cell → Nat} {fs : List (Rat × Nat)}

/-- Preparations and measurements of checks `Z`. -/
private theorem all_checks (h : Quietly d r a b κ ops F fs) {l : List Cell} (here : ∀ q ∈ l, q.1 ≤ 2 * d) :
    Quietly d r a b κ (l.map (fun q => .flipX (15 * a) (num d q)) ++ ops) F (l.map (fun q => (15 * ((a : Rat) / (15 * b : Nat)), F q)) ++ fs) := by
  obtain ⟨x₀, x₁⟩ := unit_bounds pos small
  have := h.keeps (l := l) (faults := fun q => _) (E := F) (ρ := 15 * (a / (15 * b : Nat))) (q := 15 * (a / (15 * b : Nat))) (c := 1)
    (by decide) (by grind) (by grind) (by grind) (by grind) (fun q hq f => by rw [← fifteen]; exact flipX_options (p := 15 * a) (here q hq) f)
    fun q _ => by simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; omega
  rwa [one_pow', Rat.mul_one] at this

omit pos in
/-- Nothing is seen of the errors of a check `X` between two rounds. -/
private theorem no_phases (h : Quietly d r a b κ ops F fs) (l : List Cell) : Quietly d r a b κ (l.map (fun q => .flipZ (15 * a) (num d q)) ++ ops) F fs :=
  h.unseens (faults := fun q => _) (fun q _ => by simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; omega) fun q _ f => by
    simp only [options, effect, combine, Nat.xor_zero, rsum_cons, rsum_nil, Rat.add_zero]; grind

/-- The errors of the data qubits in the first and in the last layer. -/
private theorem all_ends (h : Quietly d r a b κ ops F fs) :
    Quietly d r a b (κ * (1 - 150 * (a / (15 * b : Nat)) * (a / (15 * b : Nat))) ^ (datas d).length) ((datas d).map (fun q => .flipX (15 * a) (num d q)) ++ ops) F
      ((datas d).map (fun q => (10 * ((a : Rat) / (15 * b : Nat)), F q)) ++ ((datas d).map (fun q => (5 * ((a : Rat) / (15 * b : Nat)), F q)) ++ fs)) := by
  obtain ⟨x₀, x₁⟩ := unit_bounds pos small
  exact h.halveses (l := datas d) (faults := fun q => _) (E := F) x₀ x₁ (fun q hq f => by rw [← fifteen]; exact flipX_options (p := 15 * a) (right_data hq) f)
    fun q _ => by simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; omega

/-- The errors of the data qubits between two rounds. -/
private theorem all_data (h : Quietly d r a b κ ops F fs) :
    Quietly d r a b κ ((datas d).map (fun q => .depolarize1 (5 * a) (num d q)) ++ ops) F ((datas d).map (fun q => (10 * ((a : Rat) / (15 * b : Nat)), F q)) ++ fs) := by
  obtain ⟨x₀, x₁⟩ := unit_bounds pos small
  have := h.keeps (l := datas d) (faults := fun q => _) (E := F) (ρ := 10 * (a / (15 * b : Nat))) (q := 10 * (a / (15 * b : Nat))) (c := 1)
    (by decide) (by grind) (by grind) (by grind) (by grind) (fun q hq f => by rw [← ten]; exact depolarize1_options (p := 5 * a) (right_data hq) f)
    fun q _ => by simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; omega
  rwa [one_pow', Rat.mul_one] at this

private theorem whole_step (hd : 0 < d) {s : Nat} (hs : s < 4) (h : Quietly d r a b κ ops (Memory.flip d r t (s + 1)) fs) :
    Quietly d r a b (κ * (1 - 4 * (4 * (a / (15 * b : Nat))) * (4 * (a / (15 * b : Nat)))) ^ (gates d s).length) (step d a s ++ ops) (Memory.flip d r t s)
      ((stepFlips d t s).map (Entry.flip d r (a / (15 * b : Nat))) ++ fs) := by
  obtain ⟨x₀, x₁⟩ := unit_bounds pos small
  have here : ∀ q ∈ idle d s, q.1 ≤ 2 * d := fun q hq => by
    rcases List.mem_append.1 (List.mem_filter.1 hq).1 with h | h
    · exact (List.mem_append.1 h).elim right_data right_X
    · exact right_Z h
  have single := h.keeps (l := idle d s) (faults := fun q => _) (E := Memory.flip d r t (s + 1)) (ρ := 10 * (a / (15 * b : Nat)))
    (q := 10 * (a / (15 * b : Nat))) (c := 1)
    (by decide) (by grind) (by grind) (by grind) (by grind) (fun q hq f => by rw [← ten]; exact depolarize1_options (p := 5 * a) (here q hq) f)
    fun q _ => by simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; omega
  rw [one_pow', Rat.mul_one] at single
  have double := single.keeps3 (l := gates d s) (faults := fun g => _) (A := fun g => Memory.flip d r t (s + 1) g.1)
    (B := fun g => Memory.flip d r t (s + 1) g.2) (x := 4 * (a / (15 * b : Nat)))
    (by grind) (by grind) (fun g hg f => depolarize2_options (p := a) (gates_here g hg).1 (gates_here g hg).2 f)
    fun q _ => by simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil]; omega
  have turned := (Calm.through _ _).step hd hs double
  rw [step, List.append_assoc, List.append_assoc]
  refine (congrArg (Quietly d r a b _ _ _) ?_).mp turned
  rw [stepFlips, List.map_append, List.map_map, List.map_flatMap, List.append_assoc]
  congr 1
  rw [List.flatMap, List.flatMap]
  refine congrArg List.flatten (List.map_congr_left fun g hg => ?_)
  simp only [List.map_cons, List.map_nil, Entry.flip]
  rw [← flip_on hs g hg]; rfl

private theorem whole_round (hd : 0 < d) (h : Quietly d r a b κ ops (Memory.flip d r t 4) fs) :
    Quietly d r a b (κ * (1 - 4 * (4 * (a / (15 * b : Nat))) * (4 * (a / (15 * b : Nat)))) ^ gateCount d)
      (step d a 0 ++ (step d a 1 ++ (step d a 2 ++ (step d a 3 ++ ops)))) (Memory.flip d r t 0) ((roundFlips d t).map (Entry.flip d r (a / (15 * b : Nat))) ++ fs) := by
  have := whole_step pos small hd (s := 0) (by omega) (whole_step pos small hd (s := 1) (by omega) (whole_step pos small hd (s := 2) (by omega)
    (whole_step pos small hd (s := 3) (by omega) h)))
  rw [Rat.mul_assoc, Rat.mul_assoc, Rat.mul_assoc, ← pow_add, ← pow_add, ← pow_add] at this
  rw [gateCount, show (gates d 0).length + (gates d 1).length + (gates d 2).length + (gates d 3).length =
    (gates d 3).length + ((gates d 2).length + ((gates d 1).length + (gates d 0).length)) by omega]
  simpa only [roundFlips, List.map_append, List.append_assoc] using this

omit pos small in
/-- One layer of flips with the rate `n`. -/
private theorem layer_flips (n : Nat) {c : Rat} (hc : (n : Rat) = c) {l : List Cell} {G : Cell → Nat} {t s : Nat} (h : ∀ q ∈ l, G q = Memory.flip d r t s q) :
    l.map (fun q => (c * ((a : Rat) / (15 * b : Nat)), G q)) = (l.map fun q => ((n, ends d t s q) : Entry)).map (Entry.flip d r (a / (15 * b : Nat))) := by
  subst hc
  rw [List.map_map]
  exact List.map_congr_left fun q hq => by rw [h q hq]; rfl

omit pos small in
private theorem numerals : ((15 : Nat) : Rat) = 15 ∧ ((10 : Nat) : Rat) = 10 ∧ ((5 : Nat) : Rat) = 5 := ⟨rfl, rfl, rfl⟩

omit pos small in
private theorem next_data (t : Nat) : ∀ q ∈ datas d, Memory.flip d r t 4 q = Memory.flip d r (t + 1) 0 q := fun _ hq => flip_next fun z => not_data_Z z (mem_datas.1 hq)

private theorem all_finish (odd : d % 2 = 1) (ht : t + 1 = r) :
    Quietly d r a b ((1 - 150 * (a / (15 * b : Nat)) * (a / (15 * b : Nat))) ^ (datas d).length)
      (finish d a t) (Memory.flip d r t 4) ((dataFlips d (t + 1) ++ otherFlips d t 0).map (Entry.flip d r (a / (15 * b : Nat)))) := by
  have nothing : Quietly d r a b 1 [] (fun _ => 0) [] := .nil (memory d r a b).seen_views
  have data := all_ends pos small ((Calm.through _ _).finishZ odd ht nothing)
  have := no_phases small ((Calm.through _ _).finishX (t := t) odd (all_checks pos small data (l := checksZ d) fun q hq => right_Z hq)) (checksX d)
  rw [Rat.one_mul, List.append_nil, layer_flips 15 numerals.1 fun q _ => rfl, layer_flips 10 numerals.2.1 (next_data t), layer_flips 5 numerals.2.2 (next_data t)] at this
  rw [finish, List.map_append, List.append_assoc]
  refine this.perm ?_
  rw [otherFlips, dataFlips, List.map_append, List.map_append, ← List.append_assoc, ← List.append_assoc]
  exact .append_right _ List.perm_append_comm

private theorem all_between (odd : d % 2 = 1) (ht : t + 1 < r) (h : Quietly d r a b κ ops (Memory.flip d r (t + 1) 0) fs) :
    Quietly d r a b κ (between d a t ++ ops) (Memory.flip d r t 4)
      ((dataFlips d (t + 1) ++ ((checksZ d).map (fun q => (15, ends d t 4 q)) ++ (checksZ d).map fun q => (15, ends d (t + 1) 0 q))).map
        (Entry.flip d r (a / (15 * b : Nat))) ++ fs) := by
  have data := all_data pos small h
  have results := (Calm.through _ _).betweenZ odd (show t < r by omega) (all_checks pos small data (l := checksZ d) fun q hq => right_Z hq)
  have turned := (Calm.through _ _).betweenX (t := t) odd (no_phases small (all_checks pos small results (l := checksZ d) fun q hq => right_Z hq) (checksX d))
  have := no_phases small turned (checksX d)
  rw [layer_flips 15 numerals.1 fun q _ => rfl, layer_flips 15 numerals.1 fun q _ => rfl, layer_flips 10 numerals.2.1 fun q _ => rfl] at this
  simp only [between, List.append_assoc]
  refine this.perm ?_
  rw [dataFlips, List.map_append, List.map_append, ← List.append_assoc, ← List.append_assoc]
  exact .append_right _ List.perm_append_comm

variable (d a b) in
/-- The factor for `n + 1` rounds with the data qubits after them. -/
private def factor (n : Nat) : Rat :=
  (1 - 4 * (4 * (a / (15 * b : Nat))) * (4 * (a / (15 * b : Nat)))) ^ (gateCount d * (n + 1)) * (1 - 150 * (a / (15 * b : Nat)) * (a / (15 * b : Nat))) ^ (datas d).length

private theorem whole_rounds (odd : d % 2 = 1) (n : Nat) : ∀ t, t + n + 1 = r → Quietly d r a b (factor d a b n) (rounds d a t n) (Memory.flip d r t 0)
    ((roundFlips d t ++ (flipsFrom d (t + 1) n ++ otherFlips d t n)).map (Entry.flip d r (a / (15 * b : Nat)))) := by
  induction n with
  | zero =>
    intro t ht
    have := whole_round pos small (d := d) (by omega) (all_finish pos small odd ht)
    rw [show _ * _ = factor d a b 0 by simp only [factor, Nat.zero_add, Nat.mul_one]; grind] at this
    simpa only [List.map_append, flipsFrom, rounds] using this
  | succ n ih =>
    intro t ht
    have := whole_round pos small (d := d) (by omega) (all_between pos small odd (by omega) (ih (t + 1) (by omega)))
    rw [show _ * _ = factor d a b (n + 1) by
      simp only [factor]
      rw [Nat.mul_succ (gateCount d) (n + 1), pow_add]
      grind] at this
    simp only [rounds]
    refine this.perm ?_
    simp only [List.map_append, flipsFrom, otherFlips]
    refine .append_left _ ?_
    generalize List.map _ (dataFlips d (t + 1)) = A
    generalize List.map _ (roundFlips d (t + 1)) = B
    generalize List.map _ (flipsFrom d (t + 1 + 1) n) = C
    generalize List.map _ (otherFlips d (t + 1) n) = D
    generalize List.map _ (List.map _ (checksZ d)) = E
    generalize List.map _ (List.map _ (checksZ d)) = G
    simp only [List.append_assoc]
    refine .append_left _ ?_
    simpa only [List.append_assoc] using List.perm_append_comm_assoc (E ++ G) (B ++ C) D

variable (d r) in
/-- What is lost if the flips of a gate and of the first and the last layer are taken as independent. -/
def lossless (x : Rat) : Rat := (1 - 4 * (4 * x) * (4 * x)) ^ (gateCount d * r) * (1 - 150 * x * x) ^ (2 * (datas d).length)

/-- **The noise SD6 of a memory is at least as likely to make an event as its flips `allFlips`**, but for the factor `lossless`. -/
theorem memory_flips (odd : d % 2 = 1) (hr : 1 ≤ r) {A : Nat → Prop} :
    lossless d r (a / (15 * b : Nat)) * flipping ((allFlips d r).map (Entry.flip d r (a / (15 * b : Nat)))) (fun v => ind (A v)) ≤
        outcome (memory d r a b).den (fun s => ind (A ((memory d r a b).seen s.m))) (memory d r a b).ops .none := by
  obtain ⟨n, rfl⟩ : ∃ n, r = n + 1 := ⟨r - 1, by omega⟩
  have all := whole_rounds (r := n + 1) pos small odd n 0 (by omega)
  have checks := (Calm.through _ _).startX (no_phases small ((Calm.through _ _).startZ (all_checks pos small all (l := checksZ d) fun q hq => right_Z hq)) (checksX d))
  have data := (Calm.through _ _).startData (all_ends pos small checks)
  have first : ∀ q ∈ datas d, flipData d (n + 1) q = Memory.flip d (n + 1) 0 0 q := fun q hq => if_neg fun z => not_data_Z z (mem_datas.1 hq)
  rw [layer_flips 15 numerals.1 fun q _ => rfl, layer_flips 10 numerals.2.1 first, layer_flips 5 numerals.2.2 first] at data
  have data := data.perm (fs' := (allFlips d (n + 1)).map (Entry.flip d (n + 1) (a / (15 * b : Nat)))) (by
    simp only [allFlips, flipsFrom, dataFlips, Nat.zero_add, Nat.add_sub_cancel, List.map_append]
    generalize List.map _ (List.map _ (datas d)) = A
    generalize List.map _ (List.map _ (datas d)) = A'
    generalize List.map _ (roundFlips d 0) = B
    generalize List.map _ (flipsFrom d 1 n) = C
    generalize List.map _ (otherFlips d 0 n) = D
    generalize List.map _ (List.map _ (checksZ d)) = E
    simp only [List.append_assoc]
    refine .append_left _ ?_
    simpa only [List.append_assoc] using List.perm_append_comm_assoc (A' ++ E) (B ++ C) D)
  have := data.least (fun v => ind (A v)) (fun _ => ind_nonneg _) .none
  have zero : (memory d (n + 1) a b).seen PauliFrame.none.m = 0 := (memory d (n + 1) a b).seen_none
  simp only [Sweep.finish_none, zero, Nat.zero_xor] at this
  simp only [memory, start, List.append_assoc] at this ⊢
  refine Rat.le_trans (le_of_same ?_) this
  congr 1
  rw [lossless, factor, Nat.two_mul (datas d).length, pow_add]; grind
end

/-! ## The theorem -/

section
variable (odd : d % 2 = 1) (hd : 2 ≤ d)
include odd hd

private theorem known_step {n t s : Nat} {q : Cell} (ht : t < r) : Does (signs d r) (Entry.flip d r x (n, ends d t s q)).2 (Entry.mark d r (n, ends d t s q)) := does odd hd ht q

private theorem known_data {n t : Nat} {q : Cell} (ht : t ≤ r) (hr : 1 ≤ r) (hq : q ∈ datas d) :
    Does (signs d r) (Entry.flip d r x (n, ends d t 0 q)).2 (Entry.mark d r (n, ends d t 0 q)) := by
  by_cases last : t < r
  · exact known_step odd hd last
  · obtain ⟨u, rfl⟩ : ∃ u, t = u + 1 := ⟨t - 1, by omega⟩
    rw [ends_data (mem_datas.1 hq)]; exact known_step odd hd (by omega)

private theorem known_from (hr : 1 ≤ r) (n : Nat) : ∀ t, t + n ≤ r → ∀ e ∈ flipsFrom d t n, Does (signs d r) (e.flip d r x).2 (e.mark d r) := by
  have data (t : Nat) (ht : t ≤ r) : ∀ e ∈ dataFlips d t, Does (signs d r) (e.flip d r x).2 (e.mark d r) := fun e he => by
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 he; exact known_data odd hd ht hr hq
  have step (t s : Nat) (ht : t < r) : ∀ e ∈ stepFlips d t s, Does (signs d r) (e.flip d r x).2 (e.mark d r) := fun e he => by
    rcases List.mem_append.1 he with he | he
    · obtain ⟨g, _, he⟩ := List.mem_flatMap.1 he
      simp only [List.mem_cons, List.not_mem_nil, or_false] at he
      rcases he with rfl | rfl | rfl <;> exact known_step odd hd ht
    · obtain ⟨q, _, rfl⟩ := List.mem_map.1 he; exact known_step odd hd ht
  induction n with
  | zero => exact fun t ht => data t ht
  | succ n ih =>
    intro t ht e he
    simp only [flipsFrom, roundFlips, List.mem_append] at he
    rcases he with he | (he | he | he | he) | he
    · exact data _ (by omega) e he
    all_goals first | exact step _ _ (by omega) e he | exact ih _ (by omega) e he

private theorem known_other (hr : 1 ≤ r) (n : Nat) : ∀ t, t + n < r → ∀ e ∈ otherFlips d t n, Does (signs d r) (e.flip d r x).2 (e.mark d r) := by
  induction n with
  | zero =>
    intro t ht e he
    rcases List.mem_append.1 he with he | he <;> obtain ⟨q, hq, rfl⟩ := List.mem_map.1 he
    · exact known_step odd hd (by omega)
    · exact known_data odd hd (by omega) hr hq
  | succ n ih =>
    intro t ht e he
    rcases List.mem_append.1 he with he | he
    · rcases List.mem_append.1 he with he | he <;> obtain ⟨q, hq, rfl⟩ := List.mem_map.1 he <;> exact known_step odd hd (by omega)
    · exact ih _ (by omega) e he

theorem all_known (hr : 1 ≤ r) : ∀ e ∈ allFlips d r, Does (signs d r) (e.flip d r x).2 (e.mark d r) := fun e he => by
  rcases List.mem_append.1 he with he | he
  · exact known_from odd hd hr r 0 (by omega) e he
  rcases List.mem_append.1 he with he | he
  · rcases List.mem_append.1 he with he | he <;> obtain ⟨q, hq, rfl⟩ := List.mem_map.1 he
    · exact known_data odd hd (by omega) hr hq
    · exact known_step odd hd (by omega)
  · exact known_other odd hd hr (r - 1) 0 (by omega) e he
end

private theorem small_rates (n : Nat) : ∀ t, ∀ e ∈ otherFlips d t n, e.1 ≤ 15 := by
  induction n with
  | zero => intro t e he; rcases List.mem_append.1 he with he | he <;> obtain ⟨q, _, rfl⟩ := List.mem_map.1 he <;> exact of_decide_eq_true rfl
  | succ n ih =>
    intro t e he
    rcases List.mem_append.1 he with he | he
    · rcases List.mem_append.1 he with he | he <;> obtain ⟨q, _, rfl⟩ := List.mem_map.1 he <;> exact of_decide_eq_true rfl
    · exact ih _ e he

theorem all_rates : ∀ e ∈ allFlips d r, e.1 ≤ 15 := fun e he => by
  rcases List.mem_append.1 he with he | he
  · have := _root_.LerProof.Memory.Ways.four_or_ten (d := d) r 0 e he; omega
  rcases List.mem_append.1 he with he | he
  · rcases List.mem_append.1 he with he | he <;> obtain ⟨q, _, rfl⟩ := List.mem_map.1 he <;> exact of_decide_eq_true rfl
  · exact small_rates _ _ e he

variable (d r) in
/-- **The probabilities of an error on each edge** of the memory. -/
def edges (x : Rat) : List Rat := edgeOdds d r x (allFlips d r)

theorem edges_law (x₀ : 0 ≤ x) (x₁ : 60 * x ≤ 1) : Law (edges d r x) := edgeOdds_law fun e he => by
  have a : (e.1 : Rat) ≤ 15 := by exact_mod_cast all_rates e he
  have b := Rat.mul_le_mul_of_nonneg_right a x₀
  exact ⟨Rat.mul_nonneg Rat.natCast_nonneg x₀, by grind⟩

/-- **An error on an edge is at most as likely as its price says**, and at least almost as likely as the flips of `flipsFrom` on it. -/
theorem edges_bounds (odd : d % 2 = 1) (hd : 2 ≤ d) (hr : 1 ≤ r) (x₀ : 0 ≤ x) (x₁ : 200 * x ≤ 1) {e : Point × Point} (he : e ∈ steps d r) :
    (edges d r x).getD (index d r e) 0 ≤ fifteenths d e * x ∧
      share d r (flipsFrom d 0 r) (index d r e) * x * (1 - fifteenths d e * x) ≤ (edges d r x).getD (index d r e) 0 := by
  have rates : ∀ e ∈ allFlips d r, 0 ≤ (e.1 : Rat) * x ∧ (e.1 : Rat) * x ≤ 1 := fun e he => by
    have a : (e.1 : Rat) ≤ 15 := by exact_mod_cast all_rates e he
    have b := Rat.mul_le_mul_of_nonneg_right a x₀
    exact ⟨Rat.mul_nonneg Rat.natCast_nonneg x₀, by grind⟩
  obtain ⟨up, low⟩ := edgeOdds_bounds (d := d) (r := r) rates _ (index_lt he)
  have s₁ := share_le odd hd hr he
  have s₀ := share_flips (d := d) (r := r) (index d r e)
  have most : fifteenths d e ≤ 100 := by unfold fifteenths; grind
  generalize share d r (allFlips d r) (index d r e) = S at *
  generalize share d r (flipsFrom d 0 r) (index d r e) = s at *
  generalize fifteenths d e = n at *
  have a : (S : Rat) ≤ n := by exact_mod_cast s₁
  have b : (s : Rat) ≤ S := by exact_mod_cast s₀
  have c : (n : Rat) ≤ 100 := by exact_mod_cast most
  have a' := Rat.mul_le_mul_of_nonneg_right a x₀
  have b' := Rat.mul_le_mul_of_nonneg_right b x₀
  have c' := Rat.mul_le_mul_of_nonneg_right c x₀
  have s' : 0 ≤ (s : Rat) * x := Rat.mul_nonneg Rat.natCast_nonneg x₀
  refine ⟨Rat.le_trans up a', Rat.le_trans ?_ low⟩
  exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_left (show 1 - n * x ≤ 1 - S * x by grind) s') (Rat.mul_le_mul_of_nonneg_right b' (by grind))

/-- **The noise SD6 of a memory is at least independent errors on the edges**: for every event about what is seen. -/
theorem memory_edges {a b : Nat} (odd : d % 2 = 1) (hd : 2 ≤ d) (hr : 1 ≤ r) (pos : 0 < b) (small : 4 * a ≤ b) {A : Nat → Prop} :
    lossless d r (a / (15 * b : Nat)) * Pr (edges d r (a / (15 * b : Nat))) (fun z => A (pick (signs d r) z)) ≤
      outcome (memory d r a b).den (fun s => ind (A ((memory d r a b).seen s.m))) (memory d r a b).ops .none := by
  have := memory_flips (d := d) (r := r) pos small odd hr (A := A)
  rwa [flipping_edges (all_known odd hd hr)] at this

end LerProof.Memory
