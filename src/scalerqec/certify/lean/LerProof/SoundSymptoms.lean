import LerProof.Rules
import LerProof.SoundExtract
/-!
# Finding the symptoms of a circuit

The backward pass of `Extract` books each fault on the account of the edge that it flips.  Here the edges are the symptoms
of the circuit, with all detectors and all observables, and the weight of an edge is its account: the numerator of the
total probability of the faults behind it.  If the kernel accepts the pass, `symptoms` turns it into `Symptoms`.

If the edges of a graph come first in the list, `made` says of which edges the other symptoms are made.
-/
namespace LerProof
open DecoderProof

/-- Total probability of the faults behind symptom `i`, if the weights in the list are numerators. -/
def priceOf (G : Graph) (den i : Nat) : Rat := ((G.map (·.w)).getD i 0 : Nat) / (den : Rat)

namespace Sweep
open Tables (cut)
variable (W : Sweep)

/-- Every detector and every observable is followed, and the lanes have room for their names. -/
def wideOk (C : Circuit) : Bool :=
  let top := Nat.add W.count C.observables.length
  Nat.ble (Nat.add top 64) W.K && Nat.beq W.keep (Nat.sub (Nat.pow 2 top) 1)

/-- These sets, numbered from `d` up to `d'`, change the lanes `R` of the results to `R'`. -/
noncomputable def collectOk (sets : List (List Nat)) (d R d' R' : Nat) : Bool :=
  collect W.K W.keep sets d R fun a b => Nat.beq a d' && Nat.beq b R'

/-- The same, checked piece by piece, because the numbers can be large. -/
inductive Collected (W : Sweep) : List (List Nat) → Nat → Nat → Nat → Nat → Prop
  | done {d R : Nat} : Collected W [] d R d R
  | more {sets sets' : List (List Nat)} {d R d' R' e S : Nat} (h : W.collectOk sets d R d' R' = true)
      (rest : Collected W sets' d' R' e S) : Collected W (sets ++ sets') d R e S

/-- Every detector and every observable is followed, and `W.results` is right. -/
inductive Read (W : Sweep) (C : Circuit) : Prop
  | intro {R e : Nat} (wide : W.wideOk C = true) (detectors : Collected W C.detectors 0 0 W.count R)
      (observables : Collected W C.observables W.count R e W.results) : Read W C

/-- The symptoms from number `i` up to `j`: `W.edges` has their names, and the lanes of `A` are their weights. -/
noncomputable def rowsOk (A j : Nat) : Graph → Nat → Bool
  | [], i => Nat.beq i j
  | g :: G, i => g.D.all (fun d => Nat.blt d W.count)
    && Nat.beq (W.edges.get i) (Nat.xor (marks g.D) (marks (g.L.map (Nat.add W.count))))
    && Nat.beq (cut W.w A i) g.w && rowsOk A j G (Nat.succ i)

/-- All symptoms from number `i` on. -/
inductive Rows (W : Sweep) (A m : Nat) : Nat → Graph → Prop
  | done : Rows W A m m []
  | more {i j : Nat} {G G' : Graph} (h : W.rowsOk A j G i = true) (rest : Rows W A m j G') : Rows W A m i (G ++ G')

/-- The edges of the graph, from number `i` up to `n`, flip what the symptoms with the same numbers flip. -/
noncomputable def edgesOk (n : Nat) : Graph → Nat → Bool
  | [], i => Nat.beq i n
  | g :: G, i => g.D.all (fun d => Nat.blt d W.count)
    && Nat.beq (W.edges.get i) (Nat.xor (marks g.D) (marks (g.L.map (Nat.add W.count)))) && edgesOk n G (Nat.succ i)

/-- The symptoms from number `i` up to `m` flip what the listed edges, all with numbers below `n`, flip together. -/
noncomputable def partsOk (n m : Nat) : List (List Nat) → Nat → Bool
  | [], i => Nat.beq i m
  | l :: ls, i => l.all (fun j => Nat.blt j n)
    && Nat.beq (W.edges.get i) (l.foldr (fun j v => Nat.xor (W.edges.get j) v) 0) && partsOk n m ls (Nat.succ i)

/-- `A` is the sum of the accounts, and its lanes are wide enough. -/
noncomputable def accountsOk (A m den n : Nat) (accs : List Nat) : Bool :=
  let sum : Nat := List.rec 0 (fun a _ ih => Nat.add a ih) accs
  Nat.blt 0 den && Nat.blt 0 W.w && W.edges.fills 0 m && Nat.blt (Nat.mul (Nat.succ n) den) (Nat.pow 2 W.w)
    && Nat.beq sum A

end Sweep

/-! ## Names and masks -/

namespace Sweep
open Tables
variable {W : Sweep}

/-- The name of a symptom: the names of the detectors and observables that it flips. -/
private noncomputable def nameOf (W : Sweep) (g : Edge) : Nat := marks g.D ^^^ marks (g.L.map (Nat.add W.count))

private theorem flips_shift (c : Nat) (l : List Nat) : flips (l.map (Nat.add c)) = flips l <<< c := by
  induction l with
  | nil => simp [flips]
  | cons i l ih =>
    rw [List.map_cons, flips, flips, ih, Nat.shiftLeft_xor_distrib]
    congr 1
    show 2 ^ (c + i) = _
    rw [Nat.shiftLeft_eq, Nat.pow_add, Nat.mul_comm]

private theorem nameOf_shift (g : Edge) : nameOf W g >>> 64 = g.dets ^^^ g.obs <<< W.count := by
  rw [nameOf, Nat.shiftRight_xor_distrib, marks_shift, marks_shift, flips_shift]; rfl

/-- The names of the chosen symptoms, without fingerprints. -/
private theorem names_shift (G : Graph) (y : Choice) :
    pick (G.map (nameOf W)) y >>> 64 = pick (G.map (·.dets)) y ^^^ pick (G.map (·.obs)) y <<< W.count := by
  induction G generalizing y with
  | nil => simp [pick]
  | cons g G ih =>
    simp only [List.map_cons, pick, Nat.shiftRight_xor_distrib, ih, Nat.shiftLeft_xor_distrib]
    cases y 0
    · simp
    · simp only [if_true, nameOf_shift]; ac_rfl

private theorem flips_lt {c : Nat} {l : List Nat} (h : ∀ d ∈ l, d < c) : flips l < 2 ^ c := by
  induction l with
  | nil => exact Nat.two_pow_pos c
  | cons d l ih =>
    rw [List.forall_mem_cons] at h
    exact Nat.xor_lt_two_pow (Nat.pow_lt_pow_right (by decide) h.1) (ih h.2)

private theorem pick_lt {c : Nat} {ds : List Nat} (h : ∀ d ∈ ds, d < 2 ^ c) (y : Choice) : pick ds y < 2 ^ c := by
  induction ds generalizing y with
  | nil => exact Nat.two_pow_pos c
  | cons d ds ih =>
    rw [List.forall_mem_cons] at h
    exact Nat.xor_lt_two_pow (by split; exact h.1; exact Nat.two_pow_pos c) (ih h.2 _)

/-- Detectors and observables can be read off from a mask of both. -/
private theorem unmask {s c : Nat} (h : s < 2 ^ c) (l : Nat) :
    (s ^^^ l <<< c) % 2 ^ c = s ∧ (s ^^^ l <<< c) >>> c = l := by
  constructor
  · rw [Nat.xor_mod_two_pow, Nat.mod_eq_of_lt h, Nat.shiftLeft_eq, Nat.mul_mod_left, Nat.xor_zero]
  · rw [Nat.shiftRight_xor_distrib, Nat.shiftLeft_shiftRight, Nat.shiftRight_eq_div_pow, Nat.div_eq_of_lt h, Nat.zero_xor]

/-! ## What the checks say -/

private theorem read_append (keep : Nat) (m : Nat → Bool) (l l' : List (List Nat)) (d : Nat) :
    read keep m (l ++ l') d = read keep m l d ^^^ read keep m l' (d + l.length) := by
  induction l generalizing d with
  | nil => simp [Tables.read]
  | cons a l ih => rw [List.cons_append, Tables.read, Tables.read, ih, Nat.xor_assoc, List.length_cons, Nat.add_right_comm d 1, Nat.add_assoc]

private theorem collected_sound {sets : List (List Nat)} {d R e S : Nat} (h : W.Collected sets d R e S) :
    e = d + sets.length ∧
      (d + sets.length + 64 ≤ W.K → ∀ i, lane W.K S i = lane W.K R i ^^^ read W.keep (i == ·) sets d) := by
  induction h with
  | done => exact ⟨rfl, fun _ i => by simp [Tables.read]⟩
  | more h _ ih =>
    obtain ⟨_, h, e⟩ := collect_sound h
    rw [Bool.and_eq_true, Nat.beq_eq, Nat.beq_eq] at h
    obtain ⟨rfl, rfl⟩ := h
    rw [List.length_append]
    refine ⟨by rw [ih.1]; omega, fun hK i => ?_⟩
    rw [ih.2 (by omega), e (by omega), read_append, Nat.xor_assoc]

private theorem read_sound {C : Circuit} (h : W.Read C) :
    C.detectors.length = W.count ∧ W.Views (view W C) ∧
      ∀ m, view W C m >>> 64 = parities m C.detectors ^^^ parities m C.observables <<< W.count := by
  obtain ⟨wide, first, second⟩ := h
  simp only [wideOk, Bool.and_eq_true, Nat.ble_eq, Nat.beq_eq] at wide
  obtain ⟨hK, keep⟩ := wide
  obtain ⟨hd, e⟩ := collected_sound first
  obtain ⟨-, e'⟩ := collected_sound second
  rw [Nat.zero_add] at hd e
  replace hd := hd.symm
  have hK : W.count + C.observables.length + 64 ≤ W.K := hK
  have keep : W.keep = 2 ^ (W.count + C.observables.length) - 1 := keep
  refine ⟨hd, fun m i => ?_, fun m => ?_⟩
  · have flip : invert m [i] = fun j => m j ^^ (i == j) := by
      funext j; by_cases e : j = i <;> simp [invert, e, Bool.beq_eq_decide_eq, Ne.symm]
    rw [e' (by omega), e (by omega), view, view, flip, read_xor, read_xor]
    simp only [lane, Nat.zero_shiftRight, Nat.zero_mod, Nat.zero_xor]
    ac_rfl
  · rw [view_shift, keep, Nat.and_two_pow_sub_one_eq_mod]
    refine Nat.mod_eq_of_lt (Nat.xor_lt_two_pow (Nat.lt_of_lt_of_le (hd ▸ parities_lt m _)
      (Nat.pow_le_pow_right (by decide) (Nat.le_add_right ..))) ?_)
    rw [Nat.shiftLeft_eq, Nat.pow_add, Nat.mul_comm (2 ^ W.count)]
    exact Nat.mul_lt_mul_of_pos_right (parities_lt m _) (Nat.two_pow_pos _)

private structure Row (W : Sweep) (A i : Nat) (g : Edge) : Prop where
  inside : ∀ d ∈ g.D, d < W.count
  name : W.edges.get i = nameOf W g
  weight : lane W.w A i = g.w

private theorem rows_sound {A m i : Nat} {G : Graph} (h : W.Rows A m i G) :
    m = i + G.length ∧ ∀ k (hk : k < G.length), Row W A (i + k) G[k] := by
  induction h with
  | done => exact ⟨rfl, by simp⟩
  | @more i j G G' h _ ih =>
    induction G generalizing i with
    | nil => obtain rfl := Nat.eq_of_beq_eq_true h; exact ih
    | cons g G more =>
      simp only [rowsOk, Bool.and_eq_true, Nat.beq_eq, List.all_eq_true, Nat.blt_eq] at h
      obtain ⟨⟨⟨h₁, h₂⟩, h₃⟩, h⟩ := h
      obtain ⟨count, rows⟩ := more h
      refine ⟨by rw [List.cons_append, List.length_cons, count]; omega, fun k hk => ?_⟩
      cases k with
      | zero => exact ⟨h₁, h₂, h₃⟩
      | succ k => exact Nat.succ_add_eq_add_succ i k ▸ rows k (Nat.lt_of_succ_lt_succ hk)

/-- **The symptoms describe the circuit**, and also the same circuit with weaker noise. -/
theorem symptoms {C : Circuit} {G : Graph} {A m n X Z : Nat} {accs : List Nat} (h₁ : W.Read C)
    (h₂ : W.Rows A m 0 G) (h₃ : W.accountsOk A m C.den n accs = true) (h₄ : W.Stretches C.den C.ops X Z accs n) {r : Rat}
    (r₀ : 0 ≤ r) (r₁ : r ≤ 1) {C' : Circuit} (below : C'.Below r C) :
    Symptoms C' (G.map (·.dets)) (G.map (·.obs)) (fun i => r * priceOf G C.den i) := by
  obtain ⟨hd, views, seen⟩ := read_sound h₁
  obtain ⟨count, rows⟩ := rows_sound h₂
  simp only [accountsOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq, rec_sum] at h₃
  obtain ⟨⟨⟨⟨pos, hw⟩, fills⟩, room⟩, sum⟩ := h₃
  rw [Nat.zero_add] at count
  simp only [Nat.zero_add] at rows
  have named : W.Named (G.map (nameOf W)) := fun i hi => by
    have lt : i < G.length := Nat.lt_of_not_le fun out => hi (get_outside fills (.inr (by omega)))
    rw [List.getElem?_map, List.getElem?_eq_getElem lt, (rows i lt).name]; rfl
  obtain ⟨cs, masses, len, total, high, noise⟩ := coupling views named h₄ pos
  rw [List.length_map] at total high
  -- the prices
  have fits (i : Nat) : load i cs < 2 ^ W.w := Nat.lt_of_le_of_lt
    (Nat.le_trans (load_le masses i) (Nat.mul_le_mul_right C.den (Nat.le_succ_of_le len))) room
  have booked (i : Nat) : load i cs = (G.map (·.w)).getD i 0 := by
    rcases Nat.lt_or_ge i G.length with hi | hi
    · have digits := lane_digits (k := W.w) (n := G.length) (c := 1) (f := fun i => load i cs)
        (fun i _ => by rw [Nat.mul_one]; exact fits i) i
      rw [Nat.mul_one, ← total, sum, (rows i hi).weight, if_pos hi, Nat.mul_one] at digits
      rw [← digits]; simp [List.getD, hi]
    · rw [high i hi]; simp [List.getD, hi]
  -- the names of the symptoms tell all detectors and all observables
  have low (y : Choice) : pick (G.map (·.dets)) y < 2 ^ W.count := pick_lt (fun d hd => by
    obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hd
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.1 hg
    exact flips_lt (rows k hk).inside) y
  refine (noise r₀ r₁ below fun i => Rat.le_refl).weaken (fun s l y ⟨m, same, hs, hl⟩ => ?_) fun i => ?_
  · have e := congrArg (· >>> 64) same
    simp only [names_shift, seen] at e
    have a := unmask (hd ▸ parities_lt m C.detectors) (parities m C.observables)
    have b := unmask (low y) (pick (G.map (·.obs)) y)
    exact ⟨hs.trans (a.1.symm.trans ((congrArg (· % 2 ^ W.count) e).trans b.1)),
      hl.trans (a.2.symm.trans ((congrArg (· >>> W.count) e).trans b.2))⟩
  · rw [booked]; exact Rat.le_refl

/-! ## The channels of the circuit itself -/

/-- The mark of a set of results: the first symptom that flips the detectors and the observables which these results flip. -/
def _root_.LerProof.Circuit.symptom (C : Circuit) (G : Graph) (m : Nat → Bool) : Option Nat :=
  G.findIdx? fun g => g.dets == parities m C.detectors && g.obs == parities m C.observables

open DecoderProof.Graph in
/-- No symptom flips nothing, and no two symptoms flip the same. -/
def _root_.DecoderProof.Graph.Distinct (G : Graph) : Prop :=
  (∀ g ∈ G, g.dets = 0 → g.obs ≠ 0) ∧
    ∀ i j (hi : i < G.length) (hj : j < G.length), i < j → G[i].dets = G[j].dets → G[i].obs ≠ G[j].obs

/-- **The channels of the circuit, marked with its symptoms**, also for weaker noise.  The faults of each noisy operation of
the circuit, with their probabilities, and for each fault the symptom of the results that it inverts
(`Sweep.noisy (C.symptom G) C.ops`): the faults of one operation exclude each other, the prices cover the symptoms, and an
event is at most as likely as the choices of symptoms that show it.  Nothing is chosen here: the list is computed from the
circuit. -/
theorem symptoms_known {C : Circuit} {G : Graph} {A m n X Z : Nat} {accs : List Nat} (h₁ : W.Read C)
    (h₂ : W.Rows A m 0 G) (h₃ : W.accountsOk A m C.den n accs = true) (h₄ : W.Stretches C.den C.ops X Z accs n)
    (apart : G.Distinct) {r : Rat} (r₀ : 0 ≤ r) (r₁ : r ≤ 1) {C' : Circuit} (below : C'.Below r C) :
    C'.Proper ∧ Exclusive C'.den (noisy (C'.symptom G) C'.ops) ∧
      (∀ i, (load i (noisy (C'.symptom G) C'.ops) : Rat) / C'.den ≤ r * priceOf G C.den i) ∧
      ∀ {E : Nat → Nat → Prop} {B : Choice → Prop},
        (∀ s l y, s = pick (G.map (·.dets)) y → l = pick (G.map (·.obs)) y → E s l → B y) →
          C'.expect (fun s l => ind (E s l)) ≤ flipped C'.den (fun y => ind (B y)) (noisy (C'.symptom G) C'.ops) quiet := by
  obtain ⟨hd, views, seen⟩ := read_sound h₁
  obtain ⟨count, rows⟩ := rows_sound h₂
  simp only [accountsOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq, rec_sum] at h₃
  obtain ⟨⟨⟨⟨pos, hw⟩, fills⟩, room⟩, sum⟩ := h₃
  rw [Nat.zero_add] at count
  simp only [Nat.zero_add] at rows
  have named : W.Named (G.map (nameOf W)) := fun i hi => by
    have lt : i < G.length := Nat.lt_of_not_le fun out => hi (get_outside fills (.inr (by omega)))
    rw [List.getElem?_map, List.getElem?_eq_getElem lt, (rows i lt).name]; rfl
  -- the names of the symptoms tell all detectors and all observables
  have low (y : Choice) : pick (G.map (·.dets)) y < 2 ^ W.count := pick_lt (fun d hd => by
    obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hd
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.1 hg
    exact flips_lt (rows k hk).inside) y
  have tells {v : Nat → Bool} {y : Choice} (same : view W C v = pick (G.map (nameOf W)) y) :
      parities v C.detectors = pick (G.map (·.dets)) y ∧ parities v C.observables = pick (G.map (·.obs)) y := by
    have e := congrArg (· >>> 64) same
    simp only [names_shift, seen] at e
    have a := unmask (hd ▸ parities_lt v C.detectors) (parities v C.observables)
    have b := unmask (low y) (pick (G.map (·.obs)) y)
    exact ⟨a.1.symm.trans ((congrArg (· % 2 ^ W.count) e).trans b.1), a.2.symm.trans ((congrArg (· >>> W.count) e).trans b.2)⟩
  -- so the symptom of some results is the one option that does what is seen of them
  have reads (v : Nat → Bool) (e : Option Nat) (inside : ∀ i, e = some i → i < (G.map (nameOf W)).length)
      (does : ∀ y, pick (G.map (nameOf W)) (toggle y e) = pick (G.map (nameOf W)) y ^^^ view W C v) : C.symptom G v = e := by
    have shown : view W C v = pick (G.map (nameOf W)) (toggle quiet e) := by rw [does, pick_quiet, Nat.zero_xor]
    obtain ⟨dets, obs⟩ := tells shown
    unfold Circuit.symptom
    rw [dets, obs]
    cases e with
    | none =>
      rw [List.findIdx?_eq_none_iff]
      intro g hg
      have := apart.1 g hg
      rw [toggle, pick_quiet, pick_quiet, Bool.and_eq_false_imp]
      exact fun h => beq_eq_false_iff_ne.2 (this (beq_iff_eq.1 h))
    | some i =>
      have hi : i < G.length := by simpa using inside i rfl
      have one {f : Edge → Nat} : pick (G.map f) (toggle quiet (some i)) = f G[i] := by
        have e : toggle quiet (some i) = only i := funext fun j => by by_cases h : j = i <;> simp [toggle, put, only, quiet, h]
        rw [e, pick_only]; simp [List.getD, hi]
      rw [one, one, List.findIdx?_eq_some_iff_getElem]
      refine ⟨hi, by simp, fun j hj => ?_⟩
      rw [Bool.not_eq_true, Bool.and_eq_false_imp]
      exact fun h => beq_eq_false_iff_ne.2 (apart.2 j i (by omega) hi hj (beq_iff_eq.1 h))
  obtain ⟨cs, masses, len, total, high, noise⟩ := coupled views named h₄ pos reads
  rw [List.length_map] at total high
  -- the prices
  have fits (i : Nat) : load i cs < 2 ^ W.w := Nat.lt_of_le_of_lt
    (Nat.le_trans (load_le masses i) (Nat.mul_le_mul_right C.den (Nat.le_succ_of_le len))) room
  have booked (i : Nat) : load i cs = (G.map (·.w)).getD i 0 := by
    rcases Nat.lt_or_ge i G.length with hi | hi
    · have digits := lane_digits (k := W.w) (n := G.length) (c := 1) (f := fun i => load i cs)
        (fun i _ => by rw [Nat.mul_one]; exact fits i) i
      rw [Nat.mul_one, ← total, sum, (rows i hi).weight, if_pos hi, Nat.mul_one] at digits
      rw [← digits]; simp [List.getD, hi]
    · rw [high i hi]; simp [List.getD, hi]
  have same : C'.symptom G = C.symptom G := funext fun v => by rw [Circuit.symptom, Circuit.symptom, below.detectors, below.observables]
  obtain ⟨proper, exclusive, priced, event⟩ := noise (price := fun i => r * priceOf G C.den i) r₀ r₁ below fun i => by
    rw [priceOf, booked]; exact Rat.le_refl
  rw [same]
  exact ⟨proper, exclusive, priced, fun {E B} hEB => event fun s l y ⟨v, seen, hs, hl⟩ =>
    hEB s l y (hs.trans (tells seen).1) (hl.trans (tells seen).2)⟩

/-! ## Symptoms and the edges of a graph -/

/-- The edges of which the symptoms are made, as masks: each of the first `n` symptoms is an edge, the others are listed. -/
def partsOf (n : Nat) (more : List (List Nat)) : List Nat := (List.range n).map (2 ^ ·) ++ more.map flips

private theorem edges_sound {n i : Nat} {G : Graph} (h : W.edgesOk n G i = true) :
    n = i + G.length ∧ ∀ k (hk : k < G.length), (∀ d ∈ G[k].D, d < W.count) ∧ W.edges.get (i + k) = nameOf W G[k] := by
  induction G generalizing i with
  | nil => exact ⟨(Nat.eq_of_beq_eq_true h).symm, by simp⟩
  | cons g G ih =>
    simp only [edgesOk, Bool.and_eq_true, Nat.beq_eq, List.all_eq_true, Nat.blt_eq] at h
    obtain ⟨⟨h₁, h₂⟩, h⟩ := h
    obtain ⟨count, rest⟩ := ih h
    refine ⟨by rw [count, List.length_cons]; omega, fun k hk => ?_⟩
    cases k with
    | zero => exact ⟨h₁, h₂⟩
    | succ k => exact Nat.succ_add_eq_add_succ i k ▸ rest k (Nat.lt_of_succ_lt_succ hk)

private theorem parts_sound {n m i : Nat} {ls : List (List Nat)} (h : W.partsOk n m ls i = true) :
    m = i + ls.length ∧ ∀ k (hk : k < ls.length),
      (∀ j ∈ ls[k], j < n) ∧ W.edges.get (i + k) = ls[k].foldr (fun j v => W.edges.get j ^^^ v) 0 := by
  induction ls generalizing i with
  | nil => exact ⟨(Nat.eq_of_beq_eq_true h).symm, by simp⟩
  | cons l ls ih =>
    simp only [partsOk, Bool.and_eq_true, Nat.beq_eq, List.all_eq_true, Nat.blt_eq] at h
    obtain ⟨⟨h₁, h₂⟩, h⟩ := h
    obtain ⟨count, rest⟩ := ih h
    refine ⟨by rw [count, List.length_cons]; omega, fun k hk => ?_⟩
    cases k with
    | zero => exact ⟨h₁, h₂⟩
    | succ k => exact Nat.succ_add_eq_add_succ i k ▸ rest k (Nat.lt_of_succ_lt_succ hk)

/-- **The symptoms are made of edges of the graph.** -/
theorem made {A n m : Nat} {S G : Graph} {more : List (List Nat)} (h₁ : W.Rows A m 0 S) (h₂ : W.edgesOk n G 0 = true)
    (h₃ : W.partsOk n m more n = true) : Made G (partsOf n more) (S.map (·.dets)) (S.map (·.obs)) := by
  obtain ⟨count, rows⟩ := rows_sound h₁
  obtain ⟨rfl, edges⟩ := edges_sound h₂
  simp only [Nat.zero_add] at count rows edges h₃ ⊢
  have len := count.symm.trans (parts_sound h₃).1
  have single (j : Nat) (hj : j < G.length) : pick (G.map (nameOf W)) (2 ^ j).testBit = W.edges.get j := by
    have : (2 ^ j).testBit = only j := funext fun i => by
      rw [Nat.testBit_two_pow]; exact decide_eq_decide.2 ⟨Eq.symm, Eq.symm⟩
    rw [this, pick_only, (edges j hj).2]; simp [List.getD, hj]
  have several (l : List Nat) (hl : ∀ j ∈ l, j < G.length) :
      pick (G.map (nameOf W)) (flips l).testBit = l.foldr (fun j v => W.edges.get j ^^^ v) 0 := by
    induction l with
    | nil => exact pick_bits_zero _
    | cons j l ih =>
      rw [flips, pick_bits_xor, single j (hl j (by simp)), ih fun k hk => hl k (by simp [hk])]; rfl
  have size : (partsOf G.length more).length = S.length := by simp [partsOf, len]
  -- both sides have the same name
  have name (i : Nat) (hi : i < S.length) :
      nameOf W S[i] = pick (G.map (nameOf W)) ((partsOf G.length more)[i]'(size ▸ hi)).testBit := by
    rw [← (rows i hi).name]
    rcases Nat.lt_or_ge i G.length with lt | ge
    · simp only [partsOf, List.getElem_append_left (as := (List.range G.length).map (2 ^ ·)) (by simpa using lt),
        List.getElem_map, List.getElem_range, single i lt]
    · have hk : i - G.length < more.length := by omega
      have := (parts_sound h₃).2 (i - G.length) hk
      rw [show G.length + (i - G.length) = i by omega] at this
      simp only [partsOf, List.getElem_append_right (as := (List.range G.length).map (2 ^ ·)) (by simpa using ge),
        List.getElem_map, List.length_map, List.length_range, several _ this.1, this.2]
  have low (y : Choice) : G.syndrome y < 2 ^ W.count := by
    rw [Graph.syndrome_eq]
    refine pick_lt (fun d hd => ?_) y
    obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hd
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.1 hg
    exact flips_lt (edges k hk).1
  have both (i : Nat) (hi : i < S.length) :
      S[i].dets = G.syndrome ((partsOf G.length more)[i]'(size ▸ hi)).testBit ∧
        S[i].obs = G.observables ((partsOf G.length more)[i]'(size ▸ hi)).testBit := by
    have e := congrArg (· >>> 64) (name i hi)
    simp only [nameOf_shift, names_shift, ← Graph.syndrome_eq, ← Graph.observables_eq] at e
    have a := unmask (flips_lt (rows i hi).inside) S[i].obs
    have b := unmask (low ((partsOf G.length more)[i]'(size ▸ hi)).testBit)
      (G.observables ((partsOf G.length more)[i]'(size ▸ hi)).testBit)
    exact ⟨a.1.symm.trans ((congrArg (· % 2 ^ W.count) e).trans b.1), a.2.symm.trans ((congrArg (· >>> W.count) e).trans b.2)⟩
  exact ⟨List.ext_getElem (by simp [size]) fun i hi _ => by simpa using (both i (by simpa using hi)).1,
    List.ext_getElem (by simp [size]) fun i hi _ => by simpa using (both i (by simpa using hi)).2⟩

/-- If no symptom is left over, the symptoms are the edges. -/
theorem same {A m : Nat} {S G : Graph} (h₁ : W.Rows A m 0 S) (h₂ : W.edgesOk m G 0 = true) :
    S.map (·.dets) = G.map (·.dets) ∧ S.map (·.obs) = G.map (·.obs) := by
  have h := made (more := []) h₁ h₂ (Nat.beq_refl m)
  have count := (edges_sound h₂).1
  rw [Nat.zero_add] at count
  subst count
  have one (ds : List Nat) (hd : ds.length = G.length) :
      ds = (partsOf G.length []).map fun p => pick ds p.testBit := by
    refine List.ext_getElem (by simp [partsOf, hd]) fun i hi _ => ?_
    have : (2 ^ i).testBit = only i := funext fun j => by
      rw [Nat.testBit_two_pow]; exact decide_eq_decide.2 ⟨Eq.symm, Eq.symm⟩
    simp [partsOf, this, pick_only, List.getD, hi]
  refine ⟨h.dets.trans ?_, h.obs.trans ?_⟩
  · rw [one (G.map (·.dets)) (by simp)]; simp only [Graph.syndrome_eq]
  · rw [one (G.map (·.obs)) (by simp)]; simp only [Graph.observables_eq]

/-! ## The exact law of the symptoms -/

/-- **The symptoms have the law of the channels of the circuit.**  There is a channel for each noisy operation, with an
option for each fault (`Booked`).  Symptom `i` has the name `names[i]`, which tells what it flips, and the faults that are
booked on it have the total probability that the list says.  Every event is exactly as likely in the circuit as it is for
the symptoms that these channels choose. -/
theorem exact {C : Circuit} {G : Graph} {A m n X Z : Nat} {accs : List Nat} (h₁ : W.Read C)
    (h₂ : W.Rows A m 0 G) (h₃ : W.accountsOk A m C.den n accs = true) (h₄ : W.Stretches C.den C.ops X Z accs n) :
    ∃ (names : List Nat) (cs : List Channel), 0 < C.den ∧ Booked W names C.den C.ops cs ∧
      names.map (· >>> 64) = G.map (fun g => g.dets ^^^ g.obs <<< W.count) ∧ (∀ g ∈ G, g.dets < 2 ^ W.count) ∧
      (∀ i, load i cs = (G.map (·.w)).getD i 0) ∧
      ∀ E : Nat → Nat → Prop, C.expect (fun s l => ind (E s l)) =
        flipped C.den (fun y => ind (E (pick (G.map (·.dets)) y) (pick (G.map (·.obs)) y))) cs quiet := by
  obtain ⟨hd, views, seen⟩ := read_sound h₁
  obtain ⟨count, rows⟩ := rows_sound h₂
  simp only [accountsOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq, rec_sum] at h₃
  obtain ⟨⟨⟨⟨pos, hw⟩, fills⟩, room⟩, sum⟩ := h₃
  rw [Nat.zero_add] at count
  simp only [Nat.zero_add] at rows
  have named : W.Named (G.map (nameOf W)) := fun i hi => by
    have lt : i < G.length := Nat.lt_of_not_le fun out => hi (get_outside fills (.inr (by omega)))
    rw [List.getElem?_map, List.getElem?_eq_getElem lt, (rows i lt).name]; rfl
  have start : view W C PauliFrame.none.m = 0 := by rw [PauliFrame.none, view, read_none, read_none]; rfl
  obtain ⟨cs, booked, len, total, same⟩ := h₄.exact views start named
  rw [List.length_map] at total
  have small (g : Edge) (hg : g ∈ G) : g.dets < 2 ^ W.count := by
    obtain ⟨k, hk, rfl⟩ := List.mem_iff_getElem.1 hg
    exact flips_lt (rows k hk).inside
  have low (y : Choice) : pick (G.map (·.dets)) y < 2 ^ W.count := pick_lt (fun d hd => by
    obtain ⟨g, hg, rfl⟩ := List.mem_map.1 hd
    exact small g hg) y
  -- the loads
  have masses := booked.mass_le
  have high (i : Nat) (hi : G.length ≤ i) : load i cs = 0 := booked.outside (by simpa using hi)
  have fits (i : Nat) : load i cs < 2 ^ W.w := Nat.lt_of_le_of_lt
    (Nat.le_trans (load_le masses i) (Nat.mul_le_mul_right C.den (Nat.le_succ_of_le len))) room
  have loads (i : Nat) : load i cs = (G.map (·.w)).getD i 0 := by
    rcases Nat.lt_or_ge i G.length with hi | hi
    · have digits := lane_digits (k := W.w) (n := G.length) (c := 1) (f := fun i => load i cs)
        (fun i _ => by rw [Nat.mul_one]; exact fits i) i
      rw [Nat.mul_one, ← total, sum, (rows i hi).weight, if_pos hi, Nat.mul_one] at digits
      rw [← digits]; simp [List.getD, hi]
    · rw [high i hi]; simp [List.getD, hi]
  refine ⟨G.map (nameOf W), cs, pos, booked, ?_, small, loads, fun E => ?_⟩
  · rw [List.map_map]; exact List.map_congr_left fun g _ => nameOf_shift g
  -- an event is read from what is seen
  have e := same fun v => ind (E (v >>> 64 % 2 ^ W.count) (v >>> 64 >>> W.count))
  have left : (fun s : PauliFrame => ind (E (view W C s.m >>> 64 % 2 ^ W.count) (view W C s.m >>> 64 >>> W.count)))
      = fun s => ind (E (parities s.m C.detectors) (parities s.m C.observables)) := funext fun s => by
    have a := unmask (hd ▸ parities_lt s.m C.detectors) (parities s.m C.observables)
    rw [seen, a.1, a.2]
  have right : (fun y : Choice => ind (E (pick (G.map (nameOf W)) y >>> 64 % 2 ^ W.count)
      (pick (G.map (nameOf W)) y >>> 64 >>> W.count))) = fun y => ind (E (pick (G.map (·.dets)) y) (pick (G.map (·.obs)) y)) :=
    funext fun y => by
      have b := unmask (low y) (pick (G.map (·.obs)) y)
      rw [names_shift, b.1, b.2]
  rw [left, right] at e
  exact e

end Sweep
end LerProof
