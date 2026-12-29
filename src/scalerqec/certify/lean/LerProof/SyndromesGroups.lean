import LerProof.SyndromesBlossom
/-!
# The exact sum for a decoder that answers: each syndrome is a group of errors

On a torus, or where the distance is even, many syndromes have lightest corrections that flip different observables.  The promise does not say which one of
them is the answer, but it is one of them.  So each syndrome `s` is a group (rule H-groups).  If the answer is `c`, then `c ≠ L(T)` holds for all errors of the group
but those that flip `c`.  At least it holds for the whole group without the most likely one of the classes that the promise allows, and at most for the
whole group without the least likely one.  The kernel adds up both numbers over all syndromes.

There may be any number of observables.  `Circuit.first` is a circuit with one of them, so the tables of `Syndromes` can be used: the other ones are listed as if
they were detectors.  On a closed surface each error flips an even number of detectors, so one of them says nothing new, and the tables need no bit for it.
-/
namespace LerProof
open DecoderProof

/-- The observables of a correction that weighs at most `κ` more than a lightest one. -/
def nearAnswer (G : Graph) (κ s : Nat) (c : Option Nat) : Prop := ∃ x, G.Best s x κ ∧ c = some (G.observables x)

/-- **Only what the decoder gets and what is flipped**: an error is the pair of its syndrome and its observables. -/
def Experiment.plain (X : Experiment) : Experiment where
  Error := Nat × Nat
  E f := X.E fun T => f (X.seen T, X.flips T)
  one := X.one
  add _ _ := X.add _ _
  mono le := X.mono fun _ => le _
  seen := (·.1)
  flips := (·.2)

/-- The first observable is one, and the other ones are detectors after all others. -/
def Circuit.first (C : Circuit) : Circuit := { C with detectors := C.detectors ++ C.observables.drop 1, observables := C.observables.take 1 }

namespace Syndromes
open Tables (odd odd_xor parities_lt)

/-! ## What the kernel computes -/

/-- What is looked at: the first `K` bits are the observables, and bit `K + j` is detector `sel[j]`. -/
noncomputable def index (K : Nat) (sel : List Nat) (s l : Nat) : Nat := Nat.add (Nat.mul (Nat.pow 2 K) (select sel s)) (Nat.mod l (Nat.pow 2 K))

/-- The detectors that `Circuit.first` needs for this. -/
def places (n K : Nat) (sel : List Nat) : List Nat := (List.range (K - 1)).map (n + ·) ++ sel

/-- `G'` is the graph `G` for `Circuit.first`.  All detectors of `G` are in `mask`, and each edge has an even number of them if `ring` says so. -/
noncomputable def told (K : Nat) (sel' sel part : List Nat) (ring : Bool) : Graph → Graph → Bool
  | [], [] => true
  | g' :: G', g :: G => Nat.beq g'.w g.w && Nat.beq (look sel' g'.dets g'.obs) (index K sel g.dets g.obs) && Nat.beq (Nat.land g.dets (scope part)) g.dets &&
      !(ring && odd g.dets.testBit part) && Nat.blt g.obs (Nat.pow 2 K) && told K sel' sel part ring G' G
  | _, _ => false

/-- The results of all detectors in `part` together. -/
def Circuit.sum (C : Circuit) (part : List Nat) : Circuit := ⟨C.den, C.ops, [part.flatMap fun d => C.detectors.getD d []], []⟩

/-- No error flips an odd number of the detectors in `part`. -/
noncomputable def still (C : Circuit) (part : List Nat) : Bool := pass 2 (turned (Circuit.sum C part) [0]) C.ops fun _ _ S => S.all List.isEmpty

section
variable (L : Sizes) (N : Nat)

/-- In each lane the smallest value of the `2 ^ K` lanes that differ only in the first `K` bits. -/
noncomputable def lowest : Nat → Nat → (Nat → Bool) → Bool :=
  Nat.rec (fun x k => k x) fun b ih x k => turn L N (Nat.pow 2 b) x fun y => least L N x y fun z => ih z k

/-- The sum of all lanes. -/
noncomputable def lanesSum (x : Nat) : Nat := Nat.mod x (Nat.sub (Nat.pow 2 L.w) 1)
end

/-- **The check.**  `P` has the probabilities and `W` the lightest weights.  A class is allowed if its weight is at most `κ` more than the smallest one of its group.
`x` has the full scale without the most likely allowed class of each group, and `y` has the least likely one. -/
noncomputable def groups (κ : Nat) (L : Sizes) (C : Circuit) (hints : List (List Nat)) (sel : List Nat) (G : Graph) (K low high unit : Nat) : Bool :=
  tables κ L C hints sel G fun N P W l m => Nat.ble K N &&! Nat.ble (Nat.add N L.s) (Nat.sub L.w 1) &&! lowest L N K W fun V =>
    force (rep L.w (Nat.pow 2 (Nat.sub L.w 1)) N) fun half => Nat.beq (lanesCmp L.w (Nat.pow 2 N) half V (rep L.w (Nat.sub far 1) N)) (rep L.w 1 N) &&!
    force (lanesCmp L.w (Nat.pow 2 N) half W (Nat.add V (rep L.w κ N))) fun c => force (Nat.land P (Nat.mul (Nat.sub (Nat.pow 2 L.w) 1) c)) fun A =>
    lowest L N K (Nat.sub (rep L.w (Nat.pow 2 L.s) N) A) fun x => lowest L N K (Nat.add A (Nat.mul (Nat.pow 2 L.s) (Nat.sub (rep L.w 1 N) c))) fun y =>
    force (lanesSum L P) fun p => force (lanesSum L x) fun x => force (lanesSum L y) fun y =>
      between L l m (Nat.pow 2 K) (Nat.sub (Nat.add (Nat.mul (Nat.pow 2 K) p) x) (Nat.pow 2 (Nat.add N L.s))) y low high unit

/-! ## The smallest entry of a group -/

private theorem group_iff {K u v : Nat} : u / 2 ^ K = v / 2 ^ K ↔ v ^^^ u < 2 ^ K := by
  rw [← Nat.div_eq_zero_iff_lt (Nat.two_pow_pos K), ← Nat.shiftRight_eq_div_pow, ← Nat.shiftRight_eq_div_pow, ← Nat.shiftRight_eq_div_pow, Nat.shiftRight_xor_distrib]
  constructor
  · intro h; rw [h, Nat.xor_self]
  · intro h
    have : v >>> K ^^^ (v >>> K ^^^ u >>> K) = v >>> K ^^^ 0 := congrArg (v >>> K ^^^ ·) h
    rw [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor, Nat.xor_zero] at this
    exact this

private theorem group_lt {K N u v : Nat} (hK : K ≤ N) (hv : v < 2 ^ N) (same : u / 2 ^ K = v / 2 ^ K) : u < 2 ^ N := by
  have := Nat.xor_lt_two_pow hv (Nat.lt_of_lt_of_le (group_iff.1 same) (Nat.pow_le_pow_right (by decide) hK))
  rwa [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor] at this

/-- `g` is the smallest value of `f` in each group. -/
structure Lowest (N K : Nat) (f g : Nat → Nat) : Prop where
  le : ∀ {v}, v < 2 ^ N → ∀ {u}, u / 2 ^ K = v / 2 ^ K → g v ≤ f u
  is : ∀ {v}, v < 2 ^ N → ∃ u, u < 2 ^ N ∧ u / 2 ^ K = v / 2 ^ K ∧ g v = f u

theorem Lowest.same {N K : Nat} {f g : Nat → Nat} (h : Lowest N K f g) {u v : Nat} (hu : u < 2 ^ N) (hv : v < 2 ^ N) (same : u / 2 ^ K = v / 2 ^ K) : g u = g v := by
  obtain ⟨a, _, ha, ea⟩ := h.is hu
  obtain ⟨b, _, hb, eb⟩ := h.is hv
  have := h.le hu (hb.trans same.symm)
  have := h.le hv (ha.trans same)
  omega

theorem lowest_sound {L : Sizes} {N : Nat} (hw : 0 < L.w) {K : Nat} (hK : K ≤ N) {x : Nat} {f : Nat → Nat} (hx : Packs L.w (2 ^ N) x f)
    (lx : ∀ j < 2 ^ N, f j < 2 ^ (L.w - 1)) {k : Nat → Bool} (ok : lowest L N K x k = true) : ∃ z g, Packs L.w (2 ^ N) z g ∧ Lowest N K f g ∧ k z = true := by
  induction K generalizing x f with
  | zero =>
    refine ⟨x, f, hx, ⟨fun {v} _ {u} same => ?_, fun {v} hv => ⟨v, hv, rfl, rfl⟩⟩, ok⟩
    rw [Nat.pow_zero, Nat.div_one, Nat.div_one] at same
    exact same ▸ Nat.le_refl _
  | succ b ih =>
    have bit : 2 ^ b < 2 ^ N := Nat.pow_lt_pow_right (by decide) hK
    have grow : 2 ^ b < 2 ^ (b + 1) := Nat.pow_lt_pow_right (by decide) (Nat.lt_succ_self b)
    obtain ⟨y, hy, ok⟩ := turn_sound hw hx bit ok
    obtain ⟨z, hz, ok⟩ := least_sound hw hx hy lx (fun j hj => lx _ (Nat.xor_lt_two_pow hj bit)) ok
    obtain ⟨z, g, hz, low, ok⟩ := ih (Nat.le_of_succ_le hK) hz (fun j hj => Nat.lt_of_le_of_lt (Nat.min_le_left _ _) (lx j hj)) ok
    refine ⟨z, g, hz, ⟨fun {v} hv {u} same => ?_, fun {v} hv => ?_⟩, ok⟩
    · by_cases h : u / 2 ^ b = v / 2 ^ b
      · exact Nat.le_trans (low.le hv h) (Nat.min_le_left _ _)
      · -- the other half of the group
        have h' : (u ^^^ 2 ^ b) / 2 ^ b = v / 2 ^ b := by
          rw [group_iff] at same h ⊢
          rw [← Nat.xor_assoc]
          refine Nat.lt_pow_two_of_testBit _ fun i hi => ?_
          rw [Nat.testBit_xor, Nat.testBit_two_pow]
          by_cases e : b = i
          · subst e
            rw [decide_eq_true rfl, Bool.xor_true, Bool.not_eq_false']
            refine Classical.byContradiction fun no => h (Nat.lt_pow_two_of_testBit _ fun i hi => ?_)
            rcases Nat.eq_or_lt_of_le hi with rfl | hi
            · exact Bool.not_eq_true _ ▸ no
            · exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le same (Nat.pow_le_pow_right (by decide) hi))
          · rw [decide_eq_false e, Bool.xor_false]
            exact Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le same (Nat.pow_le_pow_right (by decide) (by omega)))
        refine Nat.le_trans (low.le hv h') (Nat.le_trans (Nat.min_le_right _ _) ?_)
        rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]; exact Nat.le_refl _
    · obtain ⟨u, hu, same, e⟩ := low.is hv
      have wide {u : Nat} (same : v ^^^ u < 2 ^ b) : u / 2 ^ (b + 1) = v / 2 ^ (b + 1) := group_iff.2 (Nat.lt_trans same grow)
      rw [group_iff] at same
      rw [e, Nat.min_def]
      split
      · exact ⟨u, hu, wide same, rfl⟩
      · exact ⟨u ^^^ 2 ^ b, Nat.xor_lt_two_pow hu bit, group_iff.2 (by rw [← Nat.xor_assoc]; exact Nat.xor_lt_two_pow (Nat.lt_trans same grow) grow), rfl⟩

/-- **What the tables say about each group**, if its first entry is number `v`.  `V` is the smallest weight. -/
structure Classes (κ : Nat) (L : Sizes) (N K P W : Nat) (V x y : Nat → Nat) : Prop where
  size : K ≤ N
  lowest : Lowest N K (lane L.w W) V
  near : ∀ v < 2 ^ N, V v < far
  under : ∀ {v}, v < 2 ^ N → ∀ {u}, u / 2 ^ K = v / 2 ^ K → lane L.w W u ≤ V v + κ → x v + lane L.w P u ≤ 2 ^ L.s ∧ y v ≤ lane L.w P u
  same : ∀ {u v}, u < 2 ^ N → v < 2 ^ N → u / 2 ^ K = v / 2 ^ K → x u = x v ∧ y u = y v

theorem groups_tables {κ : Nat} {L : Sizes} {C : Circuit} {hints : List (List Nat)} {sel : List Nat} {G : Graph} {K low high unit : Nat}
    (h : groups κ L C hints sel G K low high unit = true) : ∃ P W l m V x y, Facts κ L C sel G P W l m ∧ Classes κ L (sel.length + 1) K P W V x y ∧
      between L l m (2 ^ K) (2 ^ K * tot (2 ^ (sel.length + 1)) (lane L.w P) + tot (2 ^ (sel.length + 1)) x - 2 ^ (sel.length + 1 + L.s))
        (tot (2 ^ (sel.length + 1)) y) low high unit = true := by
  obtain ⟨P, W, l, m, f, h⟩ := tables_sound h
  obtain ⟨E, edges, least⟩ := f.weights
  have ltP := f.lt
  generalize sel.length + 1 = N at *
  have hw : 0 < L.w := Nat.lt_of_lt_of_le (by decide) f.fits.wide
  obtain ⟨hK, h⟩ := if_true'.1 h
  have hK := Nat.ble_eq ▸ hK
  obtain ⟨room, h⟩ := if_true'.1 h
  have room : N + L.s ≤ L.w - 1 := Nat.ble_eq ▸ room
  have most := f.lane_lt
  have small (v : Nat) : lane L.w W v < 2 ^ (L.w - 1) := by have := most v; omega
  have whole : 2 ^ L.w = 2 * 2 ^ (L.w - 1) := by rw [← Nat.pow_succ']; congr 1; omega
  have large : 4 * far ≤ 2 ^ (L.w - 1) := Nat.le_trans (by decide : 4 * far ≤ 2 ^ 42) (Nat.pow_le_pow_right (by decide) (by have := f.fits.wide; omega))
  have far₀ : 0 < far := by decide
  have half₀ : 1 < 2 ^ (L.w - 1) := by omega
  have scaleRoom : 2 ^ L.s < 2 ^ (L.w - 1) := Nat.pow_lt_pow_right (by decide) (by have := f.fits.room; omega)
  obtain ⟨Vs, V, hV, lowV, h⟩ := lowest_sound hw hK (packs_self least.lt) (fun j _ => small j) h
  have V_le {v : Nat} (hv : v < 2 ^ N) : V v ≤ lane L.w W v := lowV.le hv rfl
  rw [force_true] at h
  obtain ⟨close, h⟩ := if_true'.1 h
  have close := Nat.eq_of_beq_eq_true close
  have top : Packs L.w (2 ^ N) (rep L.w (Nat.sub far 1) N) fun _ => far - 1 := rep_eq .. ▸ Packs.const (by show far - 1 < _; omega)
  have one : Packs L.w (2 ^ N) (rep L.w 1 N) fun _ => 1 := rep_eq .. ▸ Packs.const (by omega)
  have near : ∀ v < 2 ^ N, V v < far := fun v hv => by
    have cmp := Packs.cmp hw hV top (fun j hj => Nat.lt_of_le_of_lt (V_le hj) (small j)) (fun _ _ => by omega) v
    rw [← rep_eq, show lanesCmp L.w (2 ^ N) (rep L.w (2 ^ (L.w - 1)) N) Vs (rep L.w (Nat.sub far 1) N) = _ from close, one v, if_pos hv, if_pos hv] at cmp
    dsimp only at cmp
    split at cmp
    · omega
    · cases cmp
  rw [force_true] at h
  have hκ : Packs L.w (2 ^ N) (rep L.w κ N) fun _ => κ := rep_eq .. ▸ Packs.const (by have := most 0; omega)
  have hV' := hV.add hκ fun j hj => by have := V_le hj; have := most j; omega
  have hc := Packs.cmp hw (packs_self (w := L.w) least.lt) hV' (fun j _ => small j) fun j hj => by have := V_le hj; have := most j; omega
  rw [← rep_eq] at hc
  have bit : ∀ j < 2 ^ N, (if lane L.w W j ≤ V j + κ then 1 else 0) ≤ 1 := fun j _ => by split <;> omega
  rw [show Nat.add Vs (rep L.w κ N) = Vs + rep L.w κ N from rfl] at h
  generalize hce : lanesCmp L.w (2 ^ N) (rep L.w (2 ^ (L.w - 1)) N) W (Vs + rep L.w κ N) = c at hc
  rw [show lanesCmp L.w (Nat.pow 2 N) (rep L.w (Nat.pow 2 (Nat.sub L.w 1)) N) W (Vs + rep L.w κ N) = c from hce, force_true] at h
  have hA := (packs_self ltP).keep hc bit
  have hA := hA.congr (g := fun v => if lane L.w W v ≤ V v + κ then lane L.w P v else 0) fun j _ => by
    by_cases a : lane L.w W j ≤ V j + κ <;> simp [a]
  have hs : Packs L.w (2 ^ N) (rep L.w (Nat.pow 2 L.s) N) fun _ => 2 ^ L.s := rep_eq .. ▸ Packs.const (by show 2 ^ L.s < _; omega)
  have hx := hs.sub hA fun j _ => by split; exact f.small j; exact Nat.zero_le _
  obtain ⟨xs, x, hx, lowx, h⟩ := lowest_sound hw hK hx (fun j _ => Nat.lt_of_le_of_lt (Nat.sub_le _ _) scaleRoom) h
  have hn := (one.sub hc bit).mul (c := 2 ^ L.s) fun j _ => by
    have : 1 - (if lane L.w W j ≤ V j + κ then 1 else 0) ≤ 1 := Nat.sub_le _ _
    have := Nat.mul_le_mul_left (2 ^ L.s) this
    omega
  have value (j : Nat) : (if lane L.w W j ≤ V j + κ then lane L.w P j else 0) + 2 ^ L.s * (1 - if lane L.w W j ≤ V j + κ then 1 else 0)
      = if lane L.w W j ≤ V j + κ then lane L.w P j else 2 ^ L.s := by split <;> simp
  have hy := hA.add hn fun j _ => by rw [value]; have := f.small j; split <;> omega
  have hy := hy.congr fun j _ => value j
  obtain ⟨ys, y, hy, lowy, h⟩ := lowest_sound hw hK hy (fun j _ => by have := f.small j; split <;> omega) h
  rw [force_true, force_true, force_true] at h
  have total : 2 ^ N * 2 ^ L.s < 2 ^ L.w - 1 := by
    rw [← Nat.pow_add]
    have := Nat.pow_le_pow_right (n := 2) (by decide) room
    omega
  have x_le {v : Nat} (hv : v < 2 ^ N) : x v ≤ 2 ^ L.s := Nat.le_trans (lowx.le hv rfl) (Nat.sub_le _ _)
  have y_le {v : Nat} (hv : v < 2 ^ N) : y v ≤ 2 ^ L.s := by
    have := lowy.le hv rfl
    try dsimp only at this
    have := f.small v
    split at * <;> omega
  have sumP : lanesSum L P = tot (2 ^ N) (lane L.w P) := (packs_self ltP).sum hw (Nat.lt_of_le_of_lt (tot_le_mul fun j _ => f.small j) total)
  have sumx : lanesSum L xs = tot (2 ^ N) x := hx.sum hw (Nat.lt_of_le_of_lt (tot_le_mul fun j hj => x_le hj) total)
  have sumy : lanesSum L ys = tot (2 ^ N) y := hy.sum hw (Nat.lt_of_le_of_lt (tot_le_mul fun j hj => y_le hj) total)
  rw [sumP, sumx, sumy] at h
  refine ⟨P, W, l, m, V, x, y, f, ⟨hK, lowV, near, fun {v} hv {u} same allowed => ?_, fun hu hv same => ⟨lowx.same hu hv same, lowy.same hu hv same⟩⟩, h⟩
  have allowed : lane L.w W u ≤ V u + κ := lowV.same (group_lt hK hv same) hv same ▸ allowed
  have a := lowx.le hv same
  have b := lowy.le hv same
  have := f.small u
  try dsimp only at a b
  rw [if_pos allowed] at a b
  omega

/-! ## From the circuit and the graph to the table -/

section
variable {n K : Nat} {sel : List Nat}

theorem testBit_index (s l j : Nat) : (index K sel s l).testBit j = if j < K then l.testBit j else (select sel s).testBit (j - K) := by
  show (2 ^ K * select sel s + l % 2 ^ K).testBit j = _
  rw [Nat.testBit_two_pow_mul_add _ (Nat.mod_lt _ (Nat.two_pow_pos K))]
  split
  · next h => rw [Nat.testBit_mod_two_pow, decide_eq_true h, Bool.true_and]
  · rfl

theorem index_xor (s t l o : Nat) : index K sel (s ^^^ t) (l ^^^ o) = index K sel s l ^^^ index K sel t o := by
  refine Nat.eq_of_testBit_eq fun j => ?_
  rw [Nat.testBit_xor, testBit_index, testBit_index, testBit_index, select_xor]
  split <;> rw [Nat.testBit_xor]

theorem index_zero : index K sel 0 0 = 0 := by
  refine Nat.eq_of_testBit_eq fun j => ?_
  rw [testBit_index, select_zero]; simp

theorem index_div (s l : Nat) : index K sel s l / 2 ^ K = select sel s := by
  show (2 ^ K * select sel s + l % 2 ^ K) / 2 ^ K = _
  rw [Nat.mul_add_div (Nat.two_pow_pos K), Nat.div_eq_of_lt (Nat.mod_lt _ (Nat.two_pow_pos K)), Nat.add_zero]

theorem index_mod (s l : Nat) : index K sel s l % 2 ^ K = l % 2 ^ K := by
  show (2 ^ K * select sel s + l % 2 ^ K) % 2 ^ K = _
  rw [Nat.mul_add_mod, Nat.mod_mod]

private theorem select_append (a b : List Nat) (s : Nat) : select (a ++ b) s = select a s + 2 ^ a.length * select b s := by
  induction a with
  | nil => show select b s = 0 + 1 * _; omega
  | cons d a ih =>
    show s >>> d % 2 + 2 * select (a ++ b) s = s >>> d % 2 + 2 * select a s + 2 ^ (a.length + 1) * select b s
    rw [ih, Nat.pow_succ, Nat.mul_add]
    have : 2 * (2 ^ a.length * select b s) = 2 ^ a.length * 2 * select b s := by rw [Nat.mul_comm (2 ^ a.length) 2, Nat.mul_assoc]
    omega

theorem places_length (K₀ : 0 < K) : (places n K sel).length + 1 = K + sel.length := by
  simp only [places, List.length_append, List.length_map, List.length_range]; omega

/-- What `Circuit.first` shows is the index. -/
theorem view_first {C : Circuit} (count : C.detectors.length = n) (several : C.observables.length = K) (K₀ : 0 < K) (inside : ∀ d ∈ sel, d < n) (m : Nat → Bool) :
    look (places n K sel) (parities m C.first.detectors) (parities m C.first.observables) = index K sel (parities m C.detectors) (parities m C.observables) := by
  have low := count ▸ parities_lt m C.detectors
  show look _ (parities m (C.detectors ++ C.observables.drop 1)) (parities m (C.observables.take 1)) = _
  have most := several ▸ parities_lt m C.observables
  match h : C.observables, several with
  | [], several => simp at several; omega
  | o :: os, several =>
    rw [h] at most
    simp only [List.length_cons] at several
    rw [parities_join, count, look_eq]
    simp only [List.drop_succ_cons, List.drop_zero, List.take_succ_cons, List.take_zero]
    generalize parities m C.detectors = s at low
    have tail := parities_lt m os
    have whole : parities m (o :: os) % 2 ^ K = parities m [o] + 2 * parities m os := by
      rw [Nat.mod_eq_of_lt most, parities, parities, parities, Nat.mul_zero, Nat.add_zero]
    have one : parities m [o] < 2 := parities_lt m [o]
    generalize parities m os = t at tail whole
    generalize parities m [o] = b at one whole
    have here : select ((List.range (K - 1)).map (n + ·)) (s + 2 ^ n * t) = t := by
      refine Nat.eq_of_testBit_eq fun j => ?_
      rw [testBit_select, List.getElem?_map, Nat.add_comm s]
      by_cases hj : j < K - 1
      · rw [List.getElem?_range hj, Option.map_some, Option.any_some, Nat.testBit_two_pow_mul_add _ low, if_neg (by omega), Nat.add_sub_cancel_left]
      · rw [List.getElem?_eq_none (by simpa using hj), Option.map_none, Option.any_none]
        exact (Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le tail (Nat.pow_le_pow_right (by decide) (by omega)))).symm
    have rest : select sel (s + 2 ^ n * t) = select sel s := select_eq_iff.2 fun d hd => by
      rw [Nat.add_comm s, Nat.testBit_two_pow_mul_add _ low, if_pos (inside d hd)]
    rw [places, select_append, here, rest, List.length_map, List.length_range]
    show _ = 2 ^ K * select sel s + parities m (o :: os) % 2 ^ K
    rw [whole, Nat.mod_eq_of_lt one]
    obtain ⟨j, rfl⟩ : ∃ j, K = j + 1 := ⟨K - 1, by omega⟩
    rw [Nat.add_sub_cancel, Nat.pow_succ, Nat.mul_comm (2 ^ j) 2, Nat.mul_assoc]
    omega

variable {part : List Nat} {ring : Bool}

/-- A syndrome that can be: it has only detectors of `part`, and an even number of them on a closed surface. -/
def Fine (part : List Nat) (ring : Bool) (s : Nat) : Prop := s &&& scope part = s ∧ (ring && odd s.testBit part) = false

theorem Fine.xor {s t : Nat} (h : Fine part ring s) (g : Fine part ring t) : Fine part ring (s ^^^ t) := by
  refine ⟨by rw [Nat.and_xor_distrib_right, h.1, g.1], ?_⟩
  have a := h.2
  have b := g.2
  rw [show (s ^^^ t).testBit = fun i => s.testBit i ^^ t.testBit i from funext fun i => Nat.testBit_xor .., odd_xor]
  cases ring
  · rfl
  · rw [Bool.true_and] at *; rw [a, b]; rfl

theorem Fine.zero : Fine part ring 0 := by
  refine ⟨Nat.zero_and _, ?_⟩
  have : odd (Nat.testBit 0) part = false := by
    induction part with
    | nil => rfl
    | cons d l ih => show (Nat.testBit 0 d ^^ odd (Nat.testBit 0) l) = false; rw [ih, Nat.zero_testBit]; rfl
  rw [this, Bool.and_false]

/-- `sel` has all detectors of `part`, or all but one on a closed surface. -/
def Enough (sel part : List Nat) (ring : Bool) : Prop := part = sel ∨ ring = true ∧ ∃ d, part = d :: sel

/-- The detectors in `sel` tell all others. -/
theorem Fine.unique (enough : Enough sel part ring) {s t : Nat} (h : Fine part ring s) (g : Fine part ring t) (same : select sel s = select sel t) : s = t := by
  refine select_inj (sel := part) h.1 g.1 (select_eq_iff.2 ?_)
  have same := select_eq_iff.1 same
  rcases enough with rfl | ⟨rfl, d, rfl⟩
  · exact same
  · have parts : ∀ l : List Nat, (∀ c ∈ l, s.testBit c = t.testBit c) → odd s.testBit l = odd t.testBit l := by
      intro l same
      induction l with
      | nil => rfl
      | cons c l ih =>
        show (s.testBit c ^^ odd s.testBit l) = (t.testBit c ^^ odd t.testBit l)
        rw [same c List.mem_cons_self, ih fun d hd => same d (List.mem_cons_of_mem c hd)]
    have a : (s.testBit d ^^ odd s.testBit sel) = false := h.2
    have b : (t.testBit d ^^ odd t.testBit sel) = false := g.2
    intro c hc
    rcases List.mem_cons.1 hc with rfl | hc
    · rw [parts sel same] at a
      revert a b
      cases s.testBit c <;> cases t.testBit c <;> cases odd t.testBit sel <;> simp
    · exact same c hc

theorem select_part (enough : Enough sel part ring) (s : Nat) : select sel (s &&& scope part) = select sel s := select_eq_iff.2 fun d hd => by
  have : d ∈ part := enough.elim (fun e => e ▸ hd) fun ⟨_, _, e⟩ => e ▸ List.mem_cons_of_mem _ hd
  rw [Nat.testBit_and, testBit_scope.2 this, Bool.and_true]

private theorem pick_xor {b : Bool} {f : Nat → Nat → Nat} (zero : f 0 0 = 0) (d l : Nat) : (if b then f d l else 0) = f (if b then d else 0) (if b then l else 0) := by
  cases b
  · exact zero.symm
  · rfl

/-- What the check of the two graphs says about each choice of edges. -/
theorem told_sound {sel' : List Nat} : ∀ {G' G : Graph}, told K sel' sel part ring G' G = true → ∀ x : Choice,
    G'.weight x = G.weight x ∧ glance sel' G' x = index K sel (G.syndrome x) (G.observables x) ∧ Fine part ring (G.syndrome x) ∧ G.observables x < 2 ^ K
  | [], [], _, x => ⟨rfl, by show look sel' 0 0 = index K sel 0 0; rw [look_zero, index_zero], .zero, Nat.two_pow_pos K⟩
  | g' :: G', g :: G, h, x => by
    simp only [told, Bool.and_eq_true] at h
    obtain ⟨⟨⟨⟨⟨weight, same⟩, inside⟩, even⟩, few⟩, rest⟩ := h
    obtain ⟨a, b, c, d⟩ := told_sound rest fun i => x (i + 1)
    have same := Nat.eq_of_beq_eq_true same
    have fine : Fine part ring g.dets := ⟨Nat.eq_of_beq_eq_true inside, Bool.not_eq_true' _ ▸ even⟩
    have few : g.obs < 2 ^ K := Nat.blt_eq ▸ few
    refine ⟨?_, ?_, ?_, ?_⟩
    · rw [Graph.weight, Graph.weight, a, Nat.eq_of_beq_eq_true weight]
    · unfold glance at b ⊢
      rw [Graph.syndrome, Graph.observables, Graph.syndrome, Graph.observables, look_xor, index_xor, b]
      congr 1
      rw [← pick_xor (f := look sel') look_zero, ← pick_xor (f := index K sel) index_zero, same]
    · rw [Graph.syndrome]
      refine Fine.xor ?_ c
      split
      · exact fine
      · exact .zero
    · rw [Graph.observables]
      refine Nat.xor_lt_two_pow ?_ d
      split
      · exact few
      · exact Nat.two_pow_pos K
  | [], _ :: _, h, _ => by cases h
  | _ :: _, [], h, _ => by cases h

private theorem mean_nothing (den : Nat) (g : Nat → Rat) (v : Nat) : ∀ S : List Kind, S.all List.isEmpty = true → mean den S g v = g v
  | [], _ => rfl
  | [] :: S, h => by
    rw [mean, after, rsum_nil, Rat.add_zero]
    exact mean_nothing den g v S (by simpa using h)
  | (_ :: _) :: _, h => by simp at h

private theorem odd_flatMap (m : Nat → Bool) (f : Nat → List Nat) (l : List Nat) : odd m (l.flatMap f) = odd (fun d => odd m (f d)) l := by
  induction l with
  | nil => rfl
  | cons d l ih =>
    rw [List.flatMap_cons]
    show _ = (odd m (f d) ^^ odd (fun d => odd m (f d)) l)
    rw [← ih]
    generalize l.flatMap f = r
    induction f d with
    | nil => exact (Bool.false_xor _).symm
    | cons i k ih' =>
      show (m i ^^ odd m (k ++ r)) = ((m i ^^ odd m k) ^^ odd m r)
      rw [ih', Bool.xor_assoc]

private theorem bit_parities (m : Nat → Bool) (sets : List (List Nat)) (k : Nat) : (parities m sets).testBit k = odd m (sets.getD k []) := by
  induction sets generalizing k with
  | nil => simp [parities, odd]
  | cons l sets ih =>
    cases k with
    | zero =>
      simp only [parities, Nat.testBit_zero, List.getD_cons_zero, odd]
      split <;> rename_i h <;> simp_all [Nat.add_mod]
    | succ k =>
      rw [Nat.testBit_succ, List.getD_cons_succ, ← ih]
      congr 1
      simp only [parities]
      split <;> omega

/-- An odd number of these detectors has the probability 0. -/
theorem still_sound {C : Circuit} (h : still C part = true) (b : Rat) : C.expect (fun s _ => b * ind (odd s.testBit part = true)) = 0 := by
  obtain ⟨X, Z, S, seen, h⟩ := pass_sound (turned_views (Circuit.sum C part) [0]) (fun _ => look_lt _ _) C.ops h
  have := seen.law C.den (fun v => b * ind (v ≠ 0)) .none
  rw [mean_nothing _ _ _ S h, Sweep.finish_none, show PauliFrame.none.m = fun _ => false from rfl, view_none, ind_false (fun h => h rfl), Rat.mul_zero] at this
  refine Eq.trans ?_ this
  show outcome _ _ _ _ = outcome _ _ _ _
  congr 1; funext s
  have bit : odd (parities s.m C.detectors).testBit part = odd s.m (part.flatMap fun d => C.detectors.getD d []) := by
    rw [odd_flatMap]
    congr 1; funext d
    exact bit_parities _ _ _
  have : (odd (parities s.m C.detectors).testBit part = true) = (view (Circuit.sum C part) [0] s.m ≠ 0) := by
    rw [bit]
    show _ = ((0 : Nat) % 2 + 2 * ((((if odd s.m (part.flatMap fun d => C.detectors.getD d []) then 1 else 0) + 2 * 0) >>> 0) % 2 + 2 * 0) ≠ 0)
    cases odd s.m (part.flatMap fun d => C.detectors.getD d []) <;> simp
  dsimp only
  rw [this]
end

/-! ## Both ends -/

private theorem rsum_groups (K M : Nat) (f : Nat → Rat) :
    rsum (List.range (2 ^ K * M)) f = rsum (List.range M) fun q => rsum (List.range (2 ^ K)) fun l => f (2 ^ K * q + l) := by
  induction M with
  | zero => rfl
  | succ M ih =>
    rw [Nat.mul_succ, List.range_add, rsum_append, ih, List.range_succ, rsum_append, rsum_map]
    show _ = _ + (_ + 0)
    rw [Rat.add_zero]

private theorem tot_groups (K M : Nat) (f : Nat → Nat) : tot (2 ^ K * M) f = tot M fun q => tot (2 ^ K) fun l => f (2 ^ K * q + l) := by
  refine Rat.natCast_inj.1 ?_
  rw [← rsum_tot, ← rsum_tot, rsum_groups]
  exact rsum_congr fun q _ => rsum_tot _ _

private theorem tot_const (n a : Nat) : (tot n fun _ => a) = n * a := by
  induction n with
  | zero => rw [Nat.zero_mul]; rfl
  | succ n ih => rw [tot, ih, Nat.succ_mul, Nat.add_comm]

private theorem rsum_replicate {α : Type} (k : Nat) (a : α) (f : α → Rat) : rsum (List.replicate k a) f = k * f a := by
  induction k with
  | zero => show (0 : Rat) = ((0 : Nat) : Rat) * _; rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.zero_mul]
  | succ k ih => rw [List.replicate_succ, rsum_cons, ih, Rat.natCast_add]; show _ = ((k : Rat) + 1) * _; grind

private theorem rsum_one {n o : Nat} (h : o < n) (g : Nat → Rat) : rsum (List.range n) (fun l => if o = l then g l else 0) = g o := by
  induction n with
  | zero => cases h
  | succ n ih =>
    rw [List.range_succ, rsum_append, rsum_cons, rsum_nil, Rat.add_zero]
    by_cases e : o = n
    · subst e
      rw [if_pos rfl, rsum_congr fun l hl => if_neg (Nat.ne_of_gt (List.mem_range.1 hl)), rsum_zero, Rat.zero_add]
    · rw [ih (by omega), if_neg e, Rat.add_zero]

private theorem mem_le {α : Type} {l : List α} {f : α → Rat} (pos : ∀ a, 0 ≤ f a) {a : α} (h : a ∈ l) : f a ≤ rsum l f := by
  induction l with
  | nil => cases h
  | cons b l ih =>
    have := rsum_nonneg (l := l) fun a _ => pos a
    rw [rsum_cons]
    rcases List.mem_cons.1 h with rfl | h
    · grind
    · have := ih h; have := pos b; grind

/-- **The decoder sees only the detectors in `part`**, if no fault flips another one. -/
theorem shows_part {C : Circuit} (proper : C.Proper) {part : List Nat}
    (quiet : ((List.range C.detectors.length).filter fun d => !part.contains d).all (fun d => still C [d]) = true) :
    C.Shows (C.withNoise proper) (· &&& scope part) := by
  have eq (f : Nat → Nat → Rat) : C.expect f = (C.law proper).E fun T => f ((C.law proper).seen T) ((C.law proper).flips T) :=
    rfl
  have add (f g : Nat → Nat → Rat) : C.expect (fun s l => f s l + g s l) = C.expect f + C.expect g := by
    rw [eq, eq, eq]; exact (C.law proper).add _ _
  have fold (f : Nat → Nat → Rat) : C.expect f = C.expect fun s l => f (s % 2 ^ C.detectors.length) (l % 2 ^ C.observables.length) := by
    show outcome _ _ _ _ = outcome _ _ _ _
    congr 1; funext s
    show _ = f (parities s.m C.detectors % _) (parities s.m C.observables % _)
    rw [Nat.mod_eq_of_lt (Tables.parities_lt _ _), Nat.mod_eq_of_lt (Tables.parities_lt _ _)]
  have zero : C.expect (fun _ _ => 0) = 0 := by have := add (fun _ _ => 0) fun _ _ => 0; simp only [Rat.add_zero] at this; grind
  generalize others : (List.range C.detectors.length).filter (fun d => !part.contains d) = l at quiet
  have never (b : Rat) : ∀ l : List Nat, l.all (fun d => still C [d]) = true → C.expect (fun s _ => rsum l fun d => b * ind (s.testBit d = true)) = 0 := by
    intro l
    induction l with
    | nil => exact fun _ => zero
    | cons d l ih =>
      intro h
      rw [List.all_cons, Bool.and_eq_true] at h
      have one : C.expect (fun s _ => b * ind (s.testBit d = true)) = 0 := by
        have := still_sound h.1 b
        rwa [show (fun (s _ : Nat) => b * ind (odd s.testBit [d] = true)) = fun s _ => b * ind (s.testBit d = true) from
          funext fun s => funext fun _ => congrArg (fun x => b * ind (x = true)) (Bool.xor_false _)] at this
      show C.expect (fun s _ => b * ind (s.testBit d = true) + rsum l fun d => b * ind (s.testBit d = true)) = 0
      rw [add, one, ih h.2, Rat.add_zero]
  have least (g : Nat → Nat → Rat) : C.expect g ≤ C.expect fun s l => g (s &&& scope part) l := by
    let size (s l : Nat) : Rat := if g s l ≤ 0 then -(g s l) else g s l
    have pos (s l : Nat) : 0 ≤ size s l := by show 0 ≤ if g s l ≤ 0 then -(g s l) else g s l; split <;> grind
    have above (s l : Nat) : g s l ≤ size s l ∧ -(g s l) ≤ size s l := by
      show g s l ≤ (if g s l ≤ 0 then -(g s l) else g s l) ∧ -(g s l) ≤ if g s l ≤ 0 then -(g s l) else g s l
      split <;> constructor <;> grind
    generalize hB : (rsum (List.range (2 ^ C.detectors.length)) fun s => rsum (List.range (2 ^ C.observables.length)) (size s)) = B
    have under {s l : Nat} (hs : s < 2 ^ C.detectors.length) (hl : l < 2 ^ C.observables.length) : size s l ≤ B := by
      have h₁ := mem_le (f := size s) (pos s) (List.mem_range.2 hl)
      have h₂ := mem_le (f := fun s => rsum (List.range (2 ^ C.observables.length)) (size s)) (fun _ => rsum_nonneg fun _ _ => pos _ _) (List.mem_range.2 hs)
      exact Rat.le_trans h₁ (hB ▸ h₂)
    have := never (B + B) l quiet
    have sum := add (fun s l => g (s &&& scope part) l) fun s _ => rsum l fun d => (B + B) * ind (s.testBit d = true)
    rw [this, Rat.add_zero] at sum
    rw [← sum, fold g, fold fun s l => _ + _, eq, eq]
    refine (C.law proper).mono fun T => ?_
    have hs : (C.law proper).seen T % 2 ^ C.detectors.length < 2 ^ C.detectors.length := Nat.mod_lt _ (Nat.two_pow_pos _)
    have hl : (C.law proper).flips T % 2 ^ C.observables.length < 2 ^ C.observables.length := Nat.mod_lt _ (Nat.two_pow_pos _)
    generalize (C.law proper).seen T % _ = s at hs
    generalize (C.law proper).flips T % _ = o at hl
    have B₀ : 0 ≤ B := Rat.le_trans (pos s o) (under hs hl)
    have each (d : Nat) : 0 ≤ (B + B) * ind (s.testBit d = true) := Rat.mul_nonneg (by grind) (ind_nonneg _)
    by_cases inside : s &&& scope part = s
    · have := rsum_nonneg (l := l) fun d _ => each d
      rw [inside]; grind
    · obtain ⟨d, hd⟩ : ∃ d, (s &&& scope part).testBit d ≠ s.testBit d := Classical.byContradiction fun h =>
        inside (Nat.eq_of_testBit_eq fun d => Classical.byContradiction fun ne => h ⟨d, ne⟩)
      rw [Nat.testBit_and] at hd
      have on : s.testBit d = true := by cases h : s.testBit d <;> simp_all
      have out : part.contains d = false := Bool.eq_false_iff.2 fun h => hd (by rw [testBit_scope.2 (List.contains_iff_mem.1 h), Bool.and_true])
      have small : d < C.detectors.length := Nat.lt_of_not_le fun le => by
        rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hs (Nat.pow_le_pow_right (by decide) le))] at on; exact absurd on (by decide)
      have mem : d ∈ l := others ▸ List.mem_filter.2 ⟨List.mem_range.2 small, by rw [out]; rfl⟩
      have h₁ := mem_le each mem
      rw [ind_true on, Rat.mul_one] at h₁
      have h₂ := (above s o).1
      have h₃ := (above (s &&& scope part) o).2
      have h₄ := under hs hl
      have h₅ := under (Nat.lt_of_le_of_lt (Nat.and_le_left (m := scope part)) hs) hl
      grind
  refine ⟨fun g => (Circuit.withNoise_law proper g).trans (Rat.le_antisymm (least g) ?_), (Circuit.shows_all proper).small⟩
  have opposite (f : Nat → Nat → Rat) : C.expect (fun s l => -(f s l)) = -(C.expect f) := by
    have h := add f fun s l => -(f s l)
    simp only [Rat.add_neg_cancel] at h
    rw [zero] at h; grind
  have := least fun s l => -(g s l)
  rw [opposite, opposite fun s l => g (s &&& scope part) l] at this
  grind

private theorem odd_mask (part : List Nat) (s : Nat) : odd (s &&& scope part).testBit part = odd s.testBit part := by
  suffices ∀ l : List Nat, (∀ d ∈ l, d ∈ part) → odd (s &&& scope part).testBit l = odd s.testBit l from this part fun _ => id
  intro l
  induction l with
  | nil => exact fun _ => rfl
  | cons d l ih =>
    intro h
    show ((s &&& scope part).testBit d ^^ odd (s &&& scope part).testBit l) = (s.testBit d ^^ odd s.testBit l)
    rw [ih fun d hd => h d (List.mem_cons_of_mem _ hd), Nat.testBit_and, testBit_scope.2 (h d List.mem_cons_self), Bool.and_true]

theorem Facts.scale_pos {κ : Nat} {L : Sizes} {C : Circuit} {sel : List Nat} {G : Graph} {P W l m : Nat} (f : Facts κ L C sel G P W l m) :
    0 < scale L L.d m * (L.d / ((L.d - l : Nat) : Rat)) := by
  have := f.loss
  refine Rat.mul_pos (Syndromes.scale_pos f.fits _) ?_
  rw [Rat.div_def]
  exact Rat.mul_pos (Rat.natCast_pos.2 (by omega)) (Rat.inv_pos.2 (Rat.natCast_pos.2 (by omega)))

/-- What the check of the kernel is about: the circuit, the graph `G` of the decoder, and the detectors in `sel` that tell all others in `part`. -/
structure Setting (C : Circuit) (K : Nat) (sel part : List Nat) (ring : Bool) (sel' : List Nat) (G' G : Graph) : Prop where
  proper : C.Proper
  several : C.observables.length = K
  order : sel' = places C.detectors.length K sel
  inside : ∀ d ∈ sel, d < C.detectors.length
  enough : Enough sel part ring
  graphs : told K sel' sel part ring G' G = true
  even : (!ring || still C part) = true

/-- The decoder answers with the observables that the errors flip. -/
def _root_.LerProof.Experiment.sameAnswer (X : Experiment) : X.Event := fun T c => c = some (X.flips T)

/-- **What the kernel has added up**, for each decoder that promises an answer from one of the lightest corrections up to `κ`: rule H-groups with one group
for each syndrome, once for each event.  The last part is about numbers. -/
theorem groups_sums {κ : Nat} {L : Sizes} {C : Circuit} {hints : List (List Nat)} {sel part sel' : List Nat} {ring : Bool} {G' G : Graph} {K low high unit : Nat}
    (setting : Setting C K sel part ring sel' G' G) (h : groups κ L C.first hints sel' G' K low high unit = true)
    {X : Experiment} (shows : C.Shows X (· &&& scope part)) {D : Nat → Option Nat} {A : Type} {Q : IR.Decoder A} {words : Nat → A} {S : Nat → Prop}
    (is : Computes Q words D) (promises : Promises Q S (nearAnswer G κ)) (reached : ∀ x, S (G.syndrome x)) :
    Derives D X X.noneOrOther .ge (low / unit) ∧ Derives D X X.sameAnswer .ge (((unit - high : Nat) : Rat) / unit) ∧
      1 - (high : Rat) / unit ≤ ((unit - high : Nat) : Rat) / unit := by
  obtain ⟨proper, several, order, inside, enough, graphs, even⟩ := setting
  subst order
  obtain ⟨P, W, l, m, V, x, y, f, c, last⟩ := groups_tables h
  obtain ⟨n, count⟩ : ∃ n, C.detectors.length = n := ⟨_, rfl⟩
  have K₀ : 0 < K := by
    have : (C.observables.take 1).length = 1 := f.one
    rw [List.length_take] at this; omega
  rw [count] at f c graphs last
  rw [count] at inside
  have size := places_length (n := n) (sel := sel) K₀
  rw [size] at c last
  have pow : 2 ^ (K + sel.length) = 2 ^ K * 2 ^ sel.length := Nat.pow_add ..
  have K₁ : 0 < 2 ^ K := Nat.two_pow_pos K
  have first {q : Nat} (hq : q < 2 ^ sel.length) : 2 ^ K * q < 2 ^ (K + sel.length) := pow ▸ Nat.mul_lt_mul_of_pos_left hq K₁
  have div (q : Nat) : 2 ^ K * q / 2 ^ K = q := Nat.mul_div_cancel_left q K₁
  have div' (q : Nat) {o : Nat} (ho : o < 2 ^ K) : (2 ^ K * q + o) / 2 ^ K = q := by rw [Nat.mul_add_div K₁, Nat.div_eq_of_lt ho, Nat.add_zero]
  have mod' (q : Nat) {o : Nat} (ho : o < 2 ^ K) : (2 ^ K * q + o) % 2 ^ K = o := by rw [Nat.mul_add_mod, Nat.mod_eq_of_lt ho]
  obtain ⟨E, edges, least⟩ := f.weights
  rw [size] at least
  -- the syndrome of each group
  have some_ (q : Nat) : ∃ z : Choice, q < 2 ^ sel.length → select sel (G.syndrome z) = q := by
    by_cases hq : q < 2 ^ sel.length
    · obtain ⟨u, hu, same, e⟩ := c.lowest.is (first hq)
      obtain ⟨_, _, _, _, swap⟩ := edges.split fun _ => false
      obtain ⟨z, _, look, _⟩ := swap _ _ (least.attained hu (e ▸ c.near _ (first hq)))
      refine ⟨z, fun _ => ?_⟩
      rw [(told_sound graphs z).2.1] at look
      rw [← index_div (K := K) (G.syndrome z) (G.observables z), look, same, div]
    · exact ⟨fun _ => false, fun h => absurd h hq⟩
  generalize hs : (fun q => G.syndrome (some_ q).choose) = s
  have s_is {q : Nat} (hq : q < 2 ^ sel.length) : select sel (s q) = q := hs ▸ (some_ q).choose_spec hq
  have s_fine (q : Nat) : Fine part ring (s q) := hs ▸ (told_sound graphs _).2.2.1
  have s_in (q : Nat) : S (s q) := hs ▸ reached _
  -- the promise allows only classes that count
  have allowed {q : Nat} (hq : q < 2 ^ sel.length) {z : Choice} (best : G.Best (s q) z κ) : lane L.w W (2 ^ K * q + G.observables z) ≤ V (2 ^ K * q) + κ := by
    obtain ⟨u, hu, same, e⟩ := c.lowest.is (first hq)
    obtain ⟨w₁, w₂, sub, weight, swap⟩ := edges.split z
    obtain ⟨z', _, look, weight'⟩ := swap _ _ (least.attained hu (e ▸ c.near _ (first hq)))
    obtain ⟨a, b, _, few⟩ := told_sound graphs z
    obtain ⟨a', b', fine, _⟩ := told_sound graphs z'
    have here : glance (places n K sel) G' z = 2 ^ K * q + G.observables z := by
      rw [b]; show 2 ^ K * select sel (G.syndrome z) + G.observables z % 2 ^ K = _
      rw [best.1, s_is hq, Nat.mod_eq_of_lt few]
    have there : G.syndrome z' = s q := fine.unique enough (s_fine q) (by
      rw [s_is hq, ← index_div (K := K) (G.syndrome z') (G.observables z'), ← b', look, same, div])
    have := best.2 z' there
    have := (least.under sub).2
    rw [here] at this
    rw [a] at weight; rw [a'] at weight'
    omega
  -- the group of a syndrome: each class as often as its entry says
  generalize hp : lane L.w P = p at *
  generalize hg : (fun q => (List.range (2 ^ K)).flatMap fun l => List.replicate (p (2 ^ K * q + l)) (s q, l)) = group
  have over (q : Nat) (f : Nat × Nat → Rat) : rsum (group q) f = rsum (List.range (2 ^ K)) fun l => (p (2 ^ K * q + l) : Rat) * f (s q, l) := by
    subst hg
    rw [LerProof.rsum_flatMap]
    exact rsum_congr fun l _ => rsum_replicate _ _ _
  have member {q : Nat} {T : Nat × Nat} (h : T ∈ group q) : T.1 = s q := by
    subst hg
    obtain ⟨l, _, h⟩ := List.mem_flatMap.1 h
    rw [List.eq_of_mem_replicate h]
  have same_count (q : Nat) {o : Nat} (ho : o < 2 ^ K) : X.plain.howMany (fun T c => c = some (X.plain.flips T)) (group q) (some o) = p (2 ^ K * q + o) := by
    refine Rat.natCast_inj.1 ((Experiment.howMany_sum (X := X.plain) _ _ _).trans ((over q _).trans (Eq.trans (rsum_congr fun l _ => ?_)
      (rsum_one ho fun l => (p (2 ^ K * q + l) : Rat)))))
    show _ * ind (some o = some l) = _
    by_cases e : o = l
    · rw [if_pos e, ind_true (congrArg some e), Rat.mul_one]
    · rw [if_neg e, ind_false fun h => e (Option.some.inj h), Rat.mul_zero]
  have other_count (q : Nat) {o : Nat} (ho : o < 2 ^ K) : X.plain.howMany X.plain.noneOrOther (group q) (some o) + p (2 ^ K * q + o) = tot (2 ^ K) fun l => p (2 ^ K * q + l) := by
    refine Rat.natCast_inj.1 ?_
    rw [← same_count q ho, Rat.natCast_add, ← rsum_tot]
    refine (congr (congrArg _ (Experiment.howMany_sum (X := X.plain) _ _ _)) (Experiment.howMany_sum (X := X.plain) _ _ _)).trans ((rsum_add _ _ _).symm.trans ((over q _).trans ?_))
    refine rsum_congr fun l _ => ?_
    show _ * (ind (some o ≠ some l) + ind (some o = some l)) = _
    by_cases e : o = l
    · rw [ind_true (congrArg some e), ind_false (not_not_intro (congrArg some e))]; grind
    · rw [ind_false fun h => e (Option.some.inj h), ind_true fun h => e (Option.some.inj h)]; grind
  -- no error gives away more than its probability
  have σ₀ := f.scale_pos
  have below := f.below
  rw [size, hp] at below
  generalize hσ : scale L L.d m * (L.d / ((L.d - l : Nat) : Rat)) = σ at σ₀ below
  have unit₁ : σ * σ⁻¹ = 1 := Rat.mul_inv_cancel _ (Rat.ne_of_gt σ₀)
  have inv₀ : 0 ≤ σ⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 σ₀)
  have own (f₁ : Nat × Nat → Rat) (pos : ∀ T, 0 ≤ f₁ T) : rsum (List.range (2 ^ sel.length)) (fun q => σ⁻¹ * rsum (group q) f₁) ≤ X.plain.E f₁ := by
    have sum : rsum (List.range (2 ^ sel.length)) (fun q => rsum (group q) f₁) = rsum (List.range (2 ^ (K + sel.length))) fun v => (p v : Rat) * f₁ (s (v / 2 ^ K), v % 2 ^ K) := by
      rw [pow, rsum_groups]
      refine rsum_congr fun q _ => (over q f₁).trans (rsum_congr fun l hl => ?_)
      rw [div' q (List.mem_range.1 hl), mod' q (List.mem_range.1 hl)]
    have below := below (fun v => f₁ (s (v / 2 ^ K), v % 2 ^ K)) fun _ => pos _
    have law : C.first.expect (fun a b => f₁ (s (look (places n K sel) a b / 2 ^ K), look (places n K sel) a b % 2 ^ K)) = C.expect fun a b => f₁ (s (select sel a), b % 2 ^ K) := by
      show outcome _ _ _ _ = outcome _ _ _ _
      congr 1; funext r
      dsimp only
      rw [view_first count several K₀ inside, index_div, index_mod]
    have top : ∀ a b : Nat, f₁ (s (select sel a), b % 2 ^ K) ≤ f₁ (a &&& scope part, b % 2 ^ K)
        + (rsum (List.range (2 ^ sel.length)) fun q => rsum (List.range (2 ^ K)) fun l => f₁ (s q, l)) * ind ((ring && odd a.testBit part) = true) := fun a b => by
      by_cases o : (ring && odd a.testBit part) = true
      · have h₁ := mem_le (f := fun l => f₁ (s (select sel a), l)) (fun _ => pos _) (List.mem_range.2 (Nat.mod_lt b K₁))
        have h₂ := mem_le (f := fun q => rsum (List.range (2 ^ K)) fun l => f₁ (s q, l)) (fun _ => rsum_nonneg fun _ _ => pos _) (List.mem_range.2 (select_lt sel a))
        have h₃ := pos (a &&& scope part, b % 2 ^ K)
        rw [ind_true o]; grind
      · have fine : Fine part ring (a &&& scope part) := ⟨by rw [Nat.and_assoc, Nat.and_self], by rw [odd_mask]; exact Bool.not_eq_true _ ▸ o⟩
        rw [(s_fine _).unique enough fine (by rw [s_is (select_lt ..), select_part enough]), ind_false o, Rat.mul_zero, Rat.add_zero]
        exact Rat.le_refl
    generalize (rsum (List.range (2 ^ sel.length)) fun q => rsum (List.range (2 ^ K)) fun l => f₁ (s q, l)) = B at top
    have mono {F G : Nat → Nat → Rat} (le : ∀ s l, F s l ≤ G s l) : C.expect F ≤ C.expect G := by
      rw [← Circuit.withNoise_law proper, ← Circuit.withNoise_law proper]; exact (C.withNoise proper).mono fun T => le _ _
    have add (F G : Nat → Nat → Rat) : C.expect (fun s l => F s l + G s l) = C.expect F + C.expect G := by
      rw [← Circuit.withNoise_law proper, ← Circuit.withNoise_law proper, ← Circuit.withNoise_law proper]; exact (C.withNoise proper).add _ _
    have never : C.expect (fun a _ => B * ind ((ring && odd a.testBit part) = true)) = 0 := by
      cases ring with
      | true => exact still_sound (by simpa using even) B
      | false =>
        have none : (fun (a _ : Nat) => B * ind ((false && odd a.testBit part) = true)) = fun _ _ => 0 := funext fun _ => funext fun _ => by
          rw [Bool.false_and, ind_false (by decide), Rat.mul_zero]
        have := add (fun _ _ => 0) fun _ _ => 0
        rw [none]
        rw [show (fun (_ _ : Nat) => (0 : Rat) + 0) = fun _ _ => 0 from funext fun _ => funext fun _ => Rat.add_zero 0] at this
        grind
    have right : X.plain.E f₁ = C.expect fun a b => f₁ (a &&& scope part, b % 2 ^ K) := by
      refine (shows.law fun a b => f₁ (a, b)).trans ?_
      show outcome _ _ _ _ = outcome _ _ _ _
      congr 1; funext r
      dsimp only
      rw [Nat.mod_eq_of_lt (several ▸ parities_lt r.m C.observables)]
    have top := mono top
    rw [add, never, Rat.add_zero, ← right] at top
    rw [rsum_mul, sum]
    have := Rat.mul_le_mul_of_nonneg_left (Rat.le_trans below (Rat.mul_le_mul_of_nonneg_left (law ▸ top) (Rat.le_of_lt σ₀))) inv₀
    rwa [← Rat.mul_assoc, Rat.mul_comm σ⁻¹ σ, unit₁, Rat.one_mul] at this
  -- H-groups
  have derive (B : X.plain.Event) (k : Nat → Nat) (most : ∀ q < 2 ^ sel.length, ∀ o, nearAnswer G κ (s q) o → k q ≤ X.plain.howMany B (group q) o) :
      Derives D X.plain B .ge (σ⁻¹ * (tot (2 ^ sel.length) k : Nat)) := by
    have answer (q : Nat) : Answer Q (words (s q)) (s q) (nearAnswer G κ (s q)) := promises _ (s_in q) _
    let k' : List (Nat × Nat) → Nat := fun Y => match Y with
      | [] => 0
      | T :: _ => k (select sel T.1)
    have head {q : Nat} (hq : q < 2 ^ sel.length) : k' (group q) = k q := by
      cases h : group q with
      | nil =>
        have := most q hq _ ((answer q).is is)
        rw [h] at this
        exact (Nat.le_zero.1 this).symm
      | cons T Y => show k (select sel T.1) = k q; rw [member (h ▸ List.mem_cons_self), s_is hq]
    refine Derives.Rules.group (X := X.plain) k' {
      sum := fun Φ => rsum (List.range (2 ^ sel.length)) fun q => σ⁻¹ * Φ (group q)
      add := fun Φ Ψ => by rw [← rsum_add]; exact rsum_congr fun _ _ => Rat.mul_add _ _ _
      mono := fun le => rsum_le fun q hq => Rat.mul_le_mul_of_nonneg_left (le _ ⟨fun T hT S hS => (member hS).trans (member hT).symm, ?_⟩) inv₀
      own := own } ?_
    · have hq := List.mem_range.1 hq
      cases h : group q with
      | nil => exact .inl fun _ => Nat.zero_le _
      | cons T Y =>
        have at_ : X.plain.seen T = s q := member (h ▸ List.mem_cons_self)
        refine .inr ⟨T, List.mem_cons_self, A, Q, words, is, ?_⟩
        rw [at_]
        exact (answer q).weaken fun o near => h ▸ head hq ▸ most q hq o near
    · show _ ≤ rsum _ fun q => σ⁻¹ * (k' (group q) : Rat)
      rw [rsum_mul, ← rsum_tot]
      exact Rat.mul_le_mul_of_nonneg_left (rsum_le fun q hq => by rw [head (List.mem_range.1 hq)]; exact Rat.le_refl) inv₀
  have less := derive X.plain.noneOrOther (fun q => (tot (2 ^ K) fun l => p (2 ^ K * q + l)) + x (2 ^ K * q) - 2 ^ L.s) fun q hq o ⟨z, best, e⟩ => by
    subst e
    have few := (told_sound graphs z).2.2.2
    have := (c.under (first hq) ((div' q few).trans (div q).symm) (allowed hq best)).1
    have := other_count q few
    rw [hp] at *; (try dsimp only); omega
  have more := derive (fun T c => c = some (X.plain.flips T)) (fun q => y (2 ^ K * q)) fun q hq o ⟨z, best, e⟩ => by
    subst e
    have few := (told_sound graphs z).2.2.2
    rw [same_count q few]
    exact hp ▸ (c.under (first hq) ((div' q few).trans (div q).symm) (allowed hq best)).2
  -- the two sums
  have scaled (a b : Nat) : σ * ((a : Rat) * (σ⁻¹ * (b : Rat))) = ((a * b : Nat) : Rat) := by
    rw [Rat.natCast_mul, show σ * ((a : Rat) * (σ⁻¹ * b)) = σ * σ⁻¹ * (a * b) by grind, unit₁, Rat.one_mul]
  have same_group {q o : Nat} (hq : q < 2 ^ sel.length) (ho : o < 2 ^ K) := c.same (u := 2 ^ K * q + o) (v := 2 ^ K * q) (by
    rw [pow]; exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left ho _) (Nat.mul_succ .. ▸ Nat.mul_le_mul_left _ hq)) (first hq) ((div' q ho).trans (div q).symm)
  have constant {F : Nat → Nat} (h : ∀ q < 2 ^ sel.length, ∀ o < 2 ^ K, F (2 ^ K * q + o) = F (2 ^ K * q)) :
      tot (2 ^ (K + sel.length)) F = 2 ^ K * tot (2 ^ sel.length) fun q => F (2 ^ K * q) := by
    rw [pow, tot_groups, ← tot_mul]
    refine tot_congr fun q hq => ?_
    rw [tot_congr fun o ho => h q hq o ho, tot_const]
  have hless : 2 ^ K * tot (2 ^ (K + sel.length)) p + tot (2 ^ (K + sel.length)) x - 2 ^ (K + sel.length + L.s)
      ≤ 2 ^ K * tot (2 ^ sel.length) fun q => (tot (2 ^ K) fun l => p (2 ^ K * q + l)) + x (2 ^ K * q) - 2 ^ L.s := by
    rw [constant fun q hq o ho => (same_group hq ho).1, pow, tot_groups, Nat.pow_add, pow, Nat.mul_assoc, ← Nat.mul_add, ← Nat.mul_sub]
    refine Nat.mul_le_mul_left _ (Nat.sub_le_iff_le_add.2 ?_)
    rw [← DecoderProof.tot_add]
    rw [← tot_const (2 ^ sel.length) (2 ^ L.s), ← DecoderProof.tot_add]
    exact tot_mono fun q _ => by (try dsimp only); omega
  have hmore : tot (2 ^ (K + sel.length)) y ≤ 2 ^ K * tot (2 ^ sel.length) fun q => y (2 ^ K * q) := by
    rw [constant fun q hq o ho => (same_group hq ho).2]; exact Nat.le_refl _
  have ends := f.between last K₁ (p := σ⁻¹ * (tot (2 ^ sel.length) fun q => (tot (2 ^ K) fun l => p (2 ^ K * q + l)) + x (2 ^ K * q) - 2 ^ L.s : Nat))
    (q := σ⁻¹ * (tot (2 ^ sel.length) fun q => y (2 ^ K * q) : Nat)) (by rw [hσ, scaled]; refine Rat.natCast_le_natCast.2 ?_; exact hless)
    (by rw [hσ, scaled]; refine Rat.natCast_le_natCast.2 ?_; exact hmore)
  exact ⟨.noise (X := X) (Y := X.plain) (B := fun _ l c => c ≠ some l) (fun _ => rfl) (.lower (s := .ge) nofun (fun _ _ h => h) less ends.1),
    .noise (X := X) (Y := X.plain) (B := fun _ l c => c = some l) (fun _ => rfl) (.lower (s := .ge) nofun (fun _ _ h => h) more ends.2.1), ends.2.2⟩

section
variable {κ : Nat} {L : Sizes} {C : Circuit} {hints : List (List Nat)} {sel part sel' : List Nat} {ring : Bool} {G' G : Graph} {K low high unit : Nat}
  {D : Nat → Option Nat} {A : Type} {Q : IR.Decoder A} {words : Nat → A} {S : Nat → Prop} {X : Experiment}
  (is : Computes Q words D) (promises : Promises Q S (nearAnswer G κ))
  (setting : Setting C K sel part ring sel' G' G) (h : groups κ L C.first hints sel' G' K low high unit = true)
  (shows : C.Shows X (· &&& scope part)) (reached : ∀ x, S (G.syndrome x))
include setting h shows is promises reached

/-- H-groups: in each group, all errors but those of the likeliest class that the promise allows. -/
theorem groups_other : Derives D X X.noneOrOther .ge (low / unit) := (groups_sums setting h shows is promises reached).1

/-- H-groups: in each group, the errors of the least likely class that the promise allows. -/
theorem groups_same : Derives D X X.sameAnswer .ge (((unit - high : Nat) : Rat) / unit) := (groups_sums setting h shows is promises reached).2.1

/-- What is left is at most `high / unit`. -/
theorem groups_left : 1 - (high : Rat) / unit ≤ ((unit - high : Nat) : Rat) / unit := (groups_sums setting h shows is promises reached).2.2
end

/-- H-minus: what is not `c = L(T)` is `c = ⊥ ∨ c ≠ L(T)`. -/
theorem _root_.LerProof.Derives.rest {D : Nat → Option Nat} {X : Experiment} {a b : Rat} (same : Derives D X X.sameAnswer .ge a) (le : 1 - b ≤ a) :
    Derives D X X.noneOrOther .le b := by
  refine .upper (s := .le) nofun (fun _ _ h => h) (Derives.Rules.not same) ?_
  have : X.ℙ (fun _ => True) = 1 := (congrArg X.E (funext fun _ => ind_true trivial)).trans X.one
  rw [this]; grind

section
open DecoderProof.IR DecoderProof.IR.Named

private theorem fired_mono {n s t : Nat} (h : s &&& t = s) : fired n s ≤ fired n t := by
  refine tot_mono fun i _ => ?_
  have := congrArg (·.testBit i) h
  simp only [Nat.testBit_and] at this
  cases a : s.testBit i <;> cases b : t.testBit i <;> simp_all

variable [Named.Limits] {L : Sizes} {C : Circuit} {hints : List (List Nat)} {sel part sel' : List Nat} {ring : Bool} {G' G : Graph} {K low high unit : Nat}
  {M : Plan} {B : Board} {turns : Nat} {p : Stmt} (order : B.graph.Perm G) (fits : Blossoms M B turns p) (light : (B.graph.map Edge.w).sum < long)

include order fits in
/-- The promise of `blossom`, for the edges in another order. -/
theorem blossom_near : Promises (blossomProgram M B turns p) (ofLight B.graph B.detectors cap long) (nearAnswer G 0) := fun s hs words =>
  (blossom_spec fits s hs words).weaken fun _ ⟨_, best, e⟩ => have ⟨y, best, e'⟩ := best_perm order best; ⟨y, best, e.trans (congrArg some e')⟩

include order light in
theorem few_fired (setting : Setting C K sel part ring sel' G' G) (few : fired B.detectors (scope part) ≤ cap) (x : Choice) :
    ofLight B.graph B.detectors cap long (G.syndrome x) :=
  have ⟨T, same⟩ := Reaches.of_mem (fun _ => order.mem_iff.2) ⟨x, rfl⟩
  ⟨T, same, Nat.lt_of_le_of_lt (weight_le _ T) light, Nat.le_trans (fired_mono (told_sound setting.graphs x).2.2.1.1) few⟩

variable (setting : Setting C K sel part ring sel' G' G) (h : groups 0 L C.first hints sel' G' K low high unit = true)
  {X : Experiment} (shows : C.Shows X (· &&& scope part)) (few : fired B.detectors (scope part) ≤ cap)
include order fits light setting h shows few

/-- **The lower end for `blossom`** on what it sees of the detectors in `part`: `low / unit ≤ ℙ[c = ⊥ ∨ c ≠ L(T)]`. -/
theorem blossom_groups_lower : Derives (blossom M B turns p) X X.noneOrOther .ge (low / unit) :=
  groups_other (blossom_computes fits) (blossom_near order fits) setting h shows (few_fired order light setting few)

/-- **The upper end**, about the same event: `ℙ[c = ⊥ ∨ c ≠ L(T)] ≤ high / unit`. -/
theorem blossom_groups_upper : Derives (blossom M B turns p) X X.noneOrOther .le (high / unit) :=
  .rest (groups_same (blossom_computes fits) (blossom_near order fits) setting h shows (few_fired order light setting few))
    (groups_left (blossom_computes fits) (blossom_near order fits) setting h shows (few_fired order light setting few))
end
end Syndromes
end LerProof
