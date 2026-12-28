import LerProof.SoundTables
import LerProof.SoundForest
import LerProof.Symmetry
import LerProof.Union
import LerProof.SoundSymptoms
/-!
# From the checks to the logical error rate

The command `cluster_certificate` (`LoadCluster`) has the kernel evaluate many checks.  This file joins what they say:

* a search is cut into pieces.  `pieceOk` checks one of them, and the result is a `Done` that a larger piece can use;
* `rootOk` connects the piece at the top with a start edge (`Found`);
* the searches from all start edges bound the numbers of logical operators (`numberOf`, `atMost_of_searches`);
* these numbers bound the size of the smallest logical operator (`distance_of_counts`), and the logical error rates of the
  circuit and of all circuits with weaker noise (`Counted`).

It also has the small checks that are still missing: the symptoms of the circuit are the edges of the graph (`alikeOk`), all
edges have the weight one (`onesOk`), and the largest price and the sum of all prices are right (`pricesOk`).
-/
namespace LerProof
open DecoderProof

namespace Cluster
open Forest

/-! ## Pieces of a search -/

section
variable {X : Layout} {G : Graph} {M : Masks} {most : Nat}

/-- A state whose search has been checked.  This is the type `K` of a certificate `Plan D K`. -/
structure Done (X : Layout) (G : Graph) where
  known : Known
  valid : known.Valid X G cycleAt (otherAt X.W) (stopAt X.W)

/-- **The test for one piece of a search.**  In the state `C` the search goes on at the detector `c`, with the certificate
`kids` for the edges there.  Everything that it finds is worth `v`, and there are at most `n` cycles and stops. -/
noncomputable def pieceOk (M : Masks) (c : Spot X G most) (kids : Plan (Spot X G most) (Done X G)) (l : Levels)
    (C v n : Nat) : Bool :=
  Nat.beq (evalAt M Spot.site Done.known c kids l C) v &&! Nat.ble (Nat.succ v) M.bad
    &&! Nat.ble (Plan.leaves Done.known most kids) n

/-- Both parts of a test have succeeded. -/
private theorem and_true {a b : Bool} (h : (a &&! b) = true) : a = true ∧ b = true := by
  cases a
  · cases h
  · exact ⟨rfl, h⟩

/-- A piece that passes the test is right.  The levels `l` are written out, because the kernel uses them often. -/
theorem valid_of_piece (room : X.Room G) (masked : X.Masked G M) {r : Nat} {l : Levels}
    (hl : levels X.W cycleAt (otherAt X.W) (stopAt X.W) r = l) {c : Spot X G most} {kids : Plan (Spot X G most) (Done X G)}
    {C v n : Nat} (h : pieceOk M c kids l C v n = true) :
    Known.Valid X G cycleAt (otherAt X.W) (stopAt X.W) ⟨r, C, v, n⟩ := by
  obtain ⟨value, h⟩ := and_true h
  obtain ⟨small, count⟩ := and_true h
  exact evalAt_sound room masked Spot.good Done.valid (hl ▸ Nat.eq_of_beq_eq_true value) (Nat.le_of_ble_eq_true small)
    (Nat.le_of_ble_eq_true count)

/-! ## The start edges -/

/-- A search for all cycles through the edge `x` has found things that are worth `v`. -/
def Found (X : Layout) (G : Graph) (x v : Nat) : Prop :=
  ∃ n < 2 ^ 32, Finds X G cycleAt (otherAt X.W) (stopAt X.W)
    ⟨[x], fun i => decide (i < G.length) && decide (i ≠ x)⟩ v n

/-- The state `k` is the one after the start edge `q`. -/
noncomputable def rootOk (X : Layout) (M : Masks) (q : Cand) (k : Known) : Bool :=
  Nat.beq (Nat.add (Nat.sub (Nat.mul 4 M.edges) q.flag) q.add) k.state &&! Nat.beq (Nat.succ k.r) X.W
    &&! Nat.ble (Nat.succ k.count) (Nat.pow 2 32)

/-- The piece at the top is a search from a start edge. -/
theorem found_of_root (masked : X.Masked G M) {x : Nat} {q : Cand} (first : X.First G x q) (k : Done X G)
    (h : rootOk X M q k.known = true) : Found X G x k.known.value := by
  obtain ⟨state, h⟩ := and_true h
  obtain ⟨left, count⟩ := and_true h
  have stores := first_stores first
  have state : 4 * M.edges - q.flag + q.add = k.known.state := Nat.eq_of_beq_eq_true state
  have left : k.known.r + 1 = X.W := Nat.eq_of_beq_eq_true left
  rw [masked.start, state] at stores
  exact ⟨_, Nat.le_of_ble_eq_true count, k.valid _ stores (List.cons_ne_nil _ _) (by simp; omega)⟩

/-- The searches from all start edges have been done, and none of them has found a cycle with fewer than `g` edges. -/
def Searches (X : Layout) (G : Graph) (g : Nat) (starts : List Orbits.Start) : Prop :=
  ∀ s ∈ starts, Found X G s.edge s.value ∧ girthOk X.W g s.value = true

/-- No start edges. -/
theorem Searches.nil {g : Nat} : Searches X G g [] := fun _ h => absurd h List.not_mem_nil

/-- One more start edge. -/
theorem Searches.cons {g : Nat} {s : Orbits.Start} {starts : List Orbits.Start} (h : Found X G s.edge s.value)
    (none : girthOk X.W g s.value = true) (rest : Searches X G g starts) : Searches X G g (s :: starts) :=
  List.forall_mem_cons.2 ⟨⟨h, none⟩, rest⟩

/-- The bound on the number of logical operators with `w` edges.  At most `b r` cycles contain a given set and have
`r ≤ l` more edges, no detector has more than `d + 1` edges, and the searches go up to the size `W`. -/
noncomputable def numberOf (W l : Nat) (b : Nat → Nat) (d : Nat) (starts : List Orbits.Start) : Nat → Nat :=
  Orbits.count (fun s => countOf W l b d s.value) starts

/-- No cycle has fewer than `g` edges, if the searches from the start edges have found none. -/
theorem girth_of_searches {extra : Graph} {m g : Nat} {starts : List Orbits.Start} (orbits : Orbits G extra m starts)
    (h : Searches X (G ++ extra) g starts) (hg : g ≤ X.W + 1) : ∀ z, (G ++ extra).Cycle z → g ≤ (G ++ extra).size z :=
  orbits.girth fun s hs z hz hx => by
    obtain ⟨⟨n, small, finds⟩, none⟩ := h s hs
    exact girth_of_search finds small hg none hz hx

/-- **The numbers of logical operators.**  Edges that belong to the graph only for the sake of a symmetry do no harm. -/
theorem atMost_of_searches {extra : Graph} {m g l d : Nat} {b : Nat → Nat} {starts : List Orbits.Start}
    (orbits : Orbits G extra m starts) (h : Searches X (G ++ extra) g starts)
    (ways : ∀ r ≤ l, (G ++ extra).Closes r (b r))
    (degree : ∀ c, (tot (G ++ extra).length fun j => (((G ++ extra).detsAt j).testBit c).toNat) ≤ d + 1) (w : Nat) :
    G.AtMost w (numberOf X.W l b d starts w) := by
  refine orbits.atMost fun s hs => ?_
  obtain ⟨⟨n, small, finds⟩, _⟩ := h s hs
  exact through_of_search finds small ways degree w

end

/-! ## The smallest logical operator -/

/-- There are no logical operators with fewer than `d` edges. -/
def noneBelow (N : Nat → Nat) (d : Nat) : Bool := (List.range d).all fun w => Nat.beq (N w) 0

/-- **The distance.**  If the numbers of all smaller logical operators are zero, then each has at least `d` edges. -/
theorem distance_of_counts {G : Graph} {N : Nat → Nat} (counts : ∀ w, G.AtMost w (N w)) {d : Nat}
    (h : noneBelow N d = true) {z : Choice} (hz : G.Logical z) : d ≤ G.size z := by
  refine Nat.le_of_not_lt fun lt => ?_
  have zero := Nat.eq_of_beq_eq_true (List.all_eq_true.1 h _ (List.mem_range.2 lt))
  obtain ⟨𝓛, few, _, all⟩ := counts (G.size z)
  obtain ⟨F, hF, _⟩ := all z hz rfl
  rw [zero, Nat.le_zero, List.length_eq_zero_iff] at few
  exact List.not_mem_nil (few ▸ hF)

/-! ## Weights and prices -/

/-- All edges have the weight one. -/
noncomputable def onesOk (G : Graph) : Bool := List.rec true (fun g _ rest => Nat.beq g.w 1 &&! rest) G

/-- If the test succeeds, the weights are all the same. -/
theorem weight_of_ones {G : Graph} (h : onesOk G = true) : ∀ g ∈ G, g.w = 1 := by
  induction G with
  | nil => simp
  | cons g G ih =>
    obtain ⟨one, rest⟩ := and_true h
    exact List.forall_mem_cons.2 ⟨Nat.eq_of_beq_eq_true one, ih rest⟩

/-- Two lists of numbers are the same. -/
noncomputable def sameList (a : List Nat) : List Nat → Bool :=
  List.rec (fun b => List.rec true (fun _ _ _ => false) b)
    (fun x _ next b => List.rec false (fun y b _ => Nat.beq x y &&! next b) b) a

/-- If the test succeeds, the lists are the same. -/
private theorem eq_of_sameList {a b : List Nat} (h : sameList a b = true) : a = b := by
  induction a generalizing b with
  | nil => cases b with
    | nil => rfl
    | cons => cases h
  | cons x a ih => cases b with
    | nil => cases h
    | cons y b =>
      obtain ⟨one, rest⟩ := and_true h
      rw [Nat.eq_of_beq_eq_true one, ih rest]

/-- The edges in both lists flip the same detectors and the same observables, whatever their weights are. -/
noncomputable def alikeOk (S : Graph) : Graph → Bool :=
  List.rec (fun G => List.rec true (fun _ _ _ => false) G)
    (fun e _ next G => List.rec false (fun g G _ => sameList e.D g.D &&! sameList e.L g.L &&! next G) G) S

/-- If the test succeeds, the masks are the same. -/
theorem same_of_alike {S G : Graph} (h : alikeOk S G = true) :
    S.map (·.dets) = G.map (·.dets) ∧ S.map (·.obs) = G.map (·.obs) := by
  induction S generalizing G with
  | nil => cases G with
    | nil => exact ⟨rfl, rfl⟩
    | cons => cases h
  | cons e S ih => cases G with
    | nil => cases h
    | cons g G =>
      obtain ⟨dets, h⟩ := and_true h
      obtain ⟨obs, rest⟩ := and_true h
      obtain ⟨h₁, h₂⟩ := ih rest
      have dets : e.dets = g.dets := by rw [Edge.dets, Edge.dets, eq_of_sameList dets]
      have obs : e.obs = g.obs := by rw [Edge.obs, Edge.obs, eq_of_sameList obs]
      exact ⟨by rw [List.map_cons, List.map_cons, dets, h₁], by rw [List.map_cons, List.map_cons, obs, h₂]⟩

/-- The numerators in the list `S` are at most `a`, and their sum with `sum` is at most `c`. -/
noncomputable def pricesOk (a c : Nat) (S : Graph) : Nat → Bool :=
  List.rec (fun sum => Nat.ble sum c) (fun g _ rest sum => Nat.ble g.w a &&! rest (Nat.add sum g.w)) S

/-- If the test succeeds, the largest numerator and the sum are right. -/
private theorem prices_sound {a c : Nat} {S : Graph} {sum : Nat} (h : pricesOk a c S sum = true) :
    (∀ g ∈ S, g.w ≤ a) ∧ sum + (S.map (·.w)).sum ≤ c := by
  induction S generalizing sum with
  | nil => exact ⟨by simp, by simpa using Nat.le_of_ble_eq_true h⟩
  | cons g S ih =>
    obtain ⟨one, rest⟩ := and_true h
    obtain ⟨all, le⟩ := ih rest
    refine ⟨List.forall_mem_cons.2 ⟨Nat.le_of_ble_eq_true one, all⟩, ?_⟩
    have : Nat.add sum g.w = sum + g.w := rfl
    rw [List.map_cons, List.sum_cons]; omega

private theorem inv_nonneg (n : Nat) : (0 : Rat) ≤ (n : Rat)⁻¹ := by
  rcases Nat.eq_zero_or_pos n with rfl | h
  · simp
  · exact Rat.le_of_lt (Rat.inv_pos.2 (Rat.natCast_pos.2 h))

private theorem div_nonneg (m n : Nat) : (0 : Rat) ≤ (m : Rat) / n := by
  rw [Rat.div_def]; exact Rat.mul_nonneg Rat.natCast_nonneg (inv_nonneg n)

private theorem div_mono {a b den : Nat} (h : a ≤ b) : (a : Rat) / den ≤ (b : Rat) / den := by
  rw [Rat.div_def, Rat.div_def]
  exact Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 h) (inv_nonneg den)

/-- Each price is at most `a / den`. -/
theorem price_le {a c den : Nat} {S : Graph} (h : pricesOk a c S 0 = true) (i : Nat) :
    priceOf S den i ≤ (a : Rat) / den := by
  refine div_mono ?_
  rw [List.getD_eq_getElem?_getD, List.getElem?_map]
  cases e : S[i]? with
  | none => exact Nat.zero_le _
  | some g => exact (prices_sound h).1 g (List.mem_of_getElem? e)

/-- Two ways to add up a list. -/
private theorem tot_getD (l : List Nat) : tot l.length (fun i => l.getD i 0) = l.sum := by
  induction l with
  | nil => rfl
  | cons x l ih => rw [List.length_cons, tot_first, List.sum_cons, ← ih]; rfl

/-- All prices together are at most `c / den`. -/
theorem price_sum {a c den : Nat} {S : Graph} (h : pricesOk a c S 0 = true) :
    rsum (List.range S.length) (priceOf S den) ≤ (c : Rat) / den := by
  have : rsum (List.range S.length) (priceOf S den) = (((S.map (·.w)).sum : Nat) : Rat) / den := by
    have e : priceOf S den = fun i => (den : Rat)⁻¹ * (((S.map (·.w)).getD i 0 : Nat) : Rat) := funext fun i => by
      rw [priceOf, Rat.div_def, Rat.mul_comm]
    rw [e, rsum_mul, rsum_tot, Rat.div_def, Rat.mul_comm, ← tot_getD, List.length_map]
  rw [this]
  have := (prices_sound h).2
  exact div_mono (by omega)

/-- What holds below `d` holds below every smaller number. -/
theorem noneBelow_mono {N : Nat → Nat} {d e : Nat} (h : e ≤ d) (none : noneBelow N d = true) : noneBelow N e = true :=
  List.all_eq_true.2 fun w hw => List.all_eq_true.1 none w (List.mem_range.2 (Nat.lt_of_lt_of_le (List.mem_range.1 hw) h))

/-! ## Logical error rates -/

/-- How to get a number from the bound for weaker noise, for the factor `r = u / v`.  The kernel compares whole numbers. -/
theorem unionBound_le {u v a c den x y top : Nat} {N : Nat → Nat}
    (ok : unionOk (Nat.mul u a) (Nat.mul v den) (Nat.mul u c) top N x y = true) :
    unionBound ((u : Rat) / v * ((a : Rat) / den)) ((u : Rat) / v * ((c : Rat) / den)) top N ≤ (x : Rat) / y := by
  have times (k : Nat) : (u : Rat) / v * ((k : Rat) / den) = ((Nat.mul u k : Nat) : Rat) / (Nat.mul v den : Nat) := by
    rw [show Nat.mul u k = u * k from rfl, show Nat.mul v den = v * den from rfl, Rat.natCast_mul, Rat.natCast_mul]
    simp only [Rat.div_def, Rat.inv_mul_rev]
    grind
  rw [times, times]
  exact unionOk_sound ok

/-- What the bounds need to know.  The symptoms `S` of a circuit, which flip the detectors `dets` and the observables `obs`,
are the edges of the graph `G`, and all edges have the weight one.  The numerators of the prices are at most `a`, and their
sum is at most `c`.  There are at most `N w` irreducible logical operators with `w` edges. -/
structure Counted (dets obs : List Nat) (S G : Graph) (a c : Nat) (N : Nat → Nat) : Prop where
  symptoms : dets = S.map (·.dets)
  same : dets = G.map (·.dets) ∧ obs = G.map (·.obs)
  ones : onesOk G = true
  prices : pricesOk a c S 0 = true
  counts : ∀ w, G.AtMost w (N w)

namespace Counted
variable {C : Circuit} {dets obs : List Nat} {S G : Graph} {den a c : Nat} {N : Nat → Nat} {D : Nat → Nat}
  (h : Counted dets obs S G a c N)
include h

/-- **The bound for weaker noise.**  If the prices are `r` times those of a circuit with the symptoms `S`, then so are the
largest price and the sum of all prices. -/
theorem scaled {r : Rat} (h₀ : 0 ≤ r) (noise : Symptoms C dets obs fun i => r * priceOf S den i) (hD : MinWeight G D)
    (top : Nat) : C.ler D ≤ unionBound (r * ((a : Rat) / den)) (r * ((c : Rat) / den)) top N := by
  have len : S.length = G.length := by
    have := congrArg List.length (h.symptoms.symm.trans h.same.1)
    simpa using this
  refine ler_le_union noise h.same (weight_of_ones h.ones) Nat.one_pos (Rat.mul_nonneg h₀ (div_nonneg a den))
    (fun i _ => Rat.mul_le_mul_of_nonneg_left (price_le h.prices i) h₀) ?_ (fun w _ => h.counts w) hD
  rw [rsum_mul, ← len]
  exact Rat.mul_le_mul_of_nonneg_left (price_sum h.prices) h₀

/-- The bound for `r = u / v` as a number `x / y`. -/
theorem factor {u v x y top : Nat} (noise : Symptoms C dets obs fun i => (u : Rat) / v * priceOf S den i)
    (hD : MinWeight G D) (ok : unionOk (Nat.mul u a) (Nat.mul v den) (Nat.mul u c) top N x y = true) :
    C.ler D ≤ (x : Rat) / y :=
  Rat.le_trans (h.scaled (div_nonneg u v) noise hD top) (unionBound_le ok)

/-- The bound for the circuit itself. -/
theorem own {x y top : Nat} (noise : Symptoms C dets obs (priceOf S den)) (hD : MinWeight G D)
    (ok : unionOk a den c top N x y = true) : C.ler D ≤ (x : Rat) / y := by
  have noise : Symptoms C dets obs fun i => (1 : Rat) * priceOf S den i := by simpa only [Rat.one_mul] using noise
  have := h.scaled (by decide) noise hD top
  rw [Rat.one_mul, Rat.one_mul] at this
  exact Rat.le_trans this (unionOk_sound ok)

/-- **A power of the noise.**  All logical operators have at least `2 * t - 1` edges. -/
theorem falls {x y top t : Nat} (ok : unionOk a den c top N x y = true) (none : noneBelow N (2 * t - 1) = true)
    (low : t ≤ (top + 2) / 2) {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) (noise : Symptoms C dets obs fun i => r * priceOf S den i)
    (hD : MinWeight G D) : C.ler D ≤ r ^ t * ((x : Rat) / y) := by
  refine Rat.le_trans (h.scaled h₀ noise hD top) (Rat.le_trans (unionBound_power h₀ h₁ (div_nonneg a den) (div_nonneg c den)
    (fun w hw => ?_) low) (Rat.mul_le_mul_of_nonneg_left (unionOk_sound ok) (Rat.pow_nonneg h₀)))
  have := List.all_eq_true.1 none w (List.mem_range.2 (by omega))
  exact Nat.eq_of_beq_eq_true this

/-- The largest price and the sum of all prices, for other bounds than `scaled`. -/
theorem prices_le (den : Nat) :
    (∀ i, priceOf S den i ≤ (a : Rat) / den) ∧ rsum (List.range G.length) (priceOf S den) ≤ (c : Rat) / den := by
  have len : S.length = G.length := by
    have := congrArg List.length (h.symptoms.symm.trans h.same.1)
    simpa using this
  exact ⟨price_le h.prices, len ▸ price_sum h.prices⟩

end Counted

/-! ## Tables of symmetries -/

/-- Entry `i` of a table that is stored as one number, with `w` bits for each entry. -/
def field (w T i : Nat) : Nat := Nat.mod (Nat.shiftRight T (Nat.mul w i)) (Nat.pow 2 w)

/-- The image of the detector `c` under a symmetry: one detector, from the table `D`, and observables, from the table `L`,
which has `k` bits for each detector.  There are `m` detectors. -/
def image (k D L m c : Nat) : Nat := Nat.xor (Nat.shiftLeft 1 (field 16 D c)) (Nat.shiftLeft (field k L c) m)

end Cluster
end LerProof
