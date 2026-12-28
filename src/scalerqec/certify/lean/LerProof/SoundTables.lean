import LerProof.ForestTables
import LerProof.SoundDigits
/-!
# The tables of the search are right

`ForestTables` checks two tables against a graph.  This file proves what follows: everything that the soundness of the search
needs to know about the graph.  Let `site` and `entry` be the tables, and `h : Checked X site entry most n total G`.

* `h.room : X.Room G`: a state has room for all of its parts;
* `h.masked : X.Masked G M`, if `masksOk` accepts the masks `M`;
* `h.detector : X.Good G most (site c)` for each detector `c`, and `h.edge : X.Good G most (entry j)` for each edge `j`.  The
  search program needs entries that carry this proof with them; these are the `Spot`s;
* `h.degree`: no detector has more than `most` edges;
* `h.first : X.First G j q`, if `startOk` accepts `q` as the description of the start edge `j`.

The proof follows the two passes.  The first one shows that each edge has the sums of what its detectors say, and that all of
them list the edge (`Fits`).  So the ones in the entry of a detector are at least those that should be there.  Then a count
shows that nothing else is listed (`Checked.matched`): both passes arrive at the same total, and this is a sum over all
detectors, whichever way it is added up.  So the ones at each detector are right, and so are all units and the edges.
-/
namespace LerProof
open DecoderProof
open Graph
namespace Forest

/-! ## Reading the programs -/

/-- What `&&!` and `if!` mean. -/
private theorem and_eq (a b : Bool) : (Bool.rec false b a : Bool) = (a && b) := by cases a <;> rfl
private theorem both {a b : Bool} (h : (Bool.rec false b a : Bool) = true) : a = true ∧ b = true := by cases a <;> simp_all
private theorem branch {c a b : Bool} (h : (Bool.rec b a c : Bool) = true) : c = true ∧ a = true ∨ c = false ∧ b = true := by
  cases c <;> simp_all

private theorem absent_sound {i : Nat} {l : List Nat} (h : absent i l = true) : i ∉ l := by
  induction l with
  | nil => simp
  | cons j l ih =>
    rcases (branch h : Nat.beq i j = true ∧ false = true ∨ Nat.beq i j = false ∧ absent i l = true) with ⟨_, h⟩ | ⟨e, h⟩
    · cases h
    · rw [List.mem_cons, not_or]; exact ⟨Nat.ne_of_beq_eq_false e, ih h⟩

private theorem distinct_sound {n : Nat} {l : List Nat} (h : distinct n l = true) : l.Nodup ∧ ∀ i ∈ l, i < n := by
  induction l with
  | nil => simp
  | cons i l ih =>
    obtain ⟨hi, h⟩ := both h
    obtain ⟨new, h⟩ : absent i l = true ∧ distinct n l = true := both h
    exact ⟨List.nodup_cons.2 ⟨absent_sound new, (ih h).1⟩, List.forall_mem_cons.2 ⟨Nat.le_of_ble_eq_true hi, (ih h).2⟩⟩

/-! ## Sums -/

/-- The order of two sums does not matter. -/
private theorem tot_swap (n m : Nat) (f : Nat → Nat → Nat) :
    (tot n fun i => tot m fun c => f i c) = tot m fun c => tot n fun i => f i c := by
  induction n with
  | zero => exact (tot_zero m).symm
  | succ n ih => simp only [tot, ih, tot_plus]

/-- A mask that has the bits of all fields with the property `p` is at least the sum of these bits. -/
private theorem sum_le_mask {x p w n : Nat} (hw : 0 < w) {b : Nat → Bool}
    (h : ∀ i < n, b i = true → x.testBit (p + w * i) = true) : (tot n fun i => if b i then 2 ^ (p + w * i) else 0) ≤ x := by
  refine Nat.le_trans ?_ (Nat.mod_le x (2 ^ (p + w * n)))
  induction n with
  | zero => exact Nat.zero_le _
  | succ n ih =>
    have step : x % 2 ^ (p + w * n + 1) ≤ x % 2 ^ (p + w * (n + 1)) := by
      rw [← Nat.mod_mod_of_dvd x (Nat.pow_dvd_pow 2 (by rw [Nat.mul_succ]; omega : p + w * n + 1 ≤ p + w * (n + 1)))]
      exact Nat.mod_le ..
    refine Nat.le_trans ?_ step
    have := ih fun i hi => h i (by omega)
    rw [tot, Nat.pow_succ, Nat.mod_mul, ← Nat.toNat_testBit]
    split
    · rw [h n (by omega) ‹_›, Bool.toNat_true]; omega
    · omega

/-- A number below `N` and a multiple of `N` can be told apart in their sum. -/
private theorem split_eq {N a b x y : Nat} (ha : a < N) (hb : b < N) (h : a + N * x = b + N * y) : a = b ∧ x = y := by
  have low := congrArg (· % N) h
  simp only [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt ha, Nat.mod_eq_of_lt hb] at low
  exact ⟨low, Nat.eq_of_mul_eq_mul_left (Nat.zero_lt_of_lt ha) (by omega)⟩

/-- Digits to the base `2 ^ 16`, and a part above all of them: both can be read off the sum. -/
private theorem digits_eq {m : Nat} {a b : Nat → Nat} (ha : ∀ c < m, a c < 2 ^ 16) (hb : ∀ c < m, b c < 2 ^ 16) {x y : Nat}
    (h : (tot m fun c => a c * 2 ^ (16 * c)) + 2 ^ (16 * m) * x = (tot m fun c => b c * 2 ^ (16 * c)) + 2 ^ (16 * m) * y) :
    (∀ c < m, a c = b c) ∧ x = y := by
  have lt {m : Nat} {a : Nat → Nat} (ha : ∀ c < m, a c < 2 ^ 16) : (tot m fun c => a c * 2 ^ (16 * c)) < 2 ^ (16 * m) := by
    induction m with
    | zero => exact Nat.one_pos
    | succ m ih =>
      have := ih fun c hc => ha c (by omega)
      have := Nat.mul_le_mul_left (2 ^ (16 * m)) (Nat.succ_le_of_lt (ha m (by omega)))
      rw [tot, Nat.mul_succ, Nat.pow_add, Nat.mul_comm (a m)]; rw [Nat.mul_succ] at this; omega
  obtain ⟨low, high⟩ := split_eq (lt ha) (lt hb) h
  refine ⟨?_, high⟩
  clear h high
  induction m with
  | zero => intro c hc; omega
  | succ m ih =>
    have sum : (tot m fun c => a c * 2 ^ (16 * c)) + 2 ^ (16 * m) * a m
        = (tot m fun c => b c * 2 ^ (16 * c)) + 2 ^ (16 * m) * b m := by
      simp only [tot] at low; rw [Nat.mul_comm _ (a m), Nat.mul_comm _ (b m)]; omega
    obtain ⟨low, last⟩ := split_eq (lt fun c hc => ha c (by omega)) (lt fun c hc => hb c (by omega)) sum
    intro c hc
    rcases Nat.lt_succ_iff_lt_or_eq.1 hc with hc | rfl
    · exact ih (fun c hc => ha c (by omega)) (fun c hc => hb c (by omega)) low c hc
    · exact last

/-! ## The passes -/

/-- What an entry says about a detector: its bit, twice its unit, and a one for each edge there. -/
private def bitOf : Site → Nat
  | .detector bit .. => bit
  | .edge .. => 0
private def twiceOf : Site → Nat
  | .detector _ twice .. => twice
  | .edge .. => 0
private def onesOf : Site → Nat
  | .detector _ _ ones _ => ones
  | .edge .. => 0

section
variable {X : Layout} {site entry : Nat → Site} {most n total : Nat} {G : Graph}

/-- What `ends` means. -/
private theorem ends_sound {place : Nat} {next : Nat → Nat → Nat → Nat → Bool} {D : List Nat} {lo b t c k : Nat}
    (h : ends X site place next D lo b t c k = true) :
    lo ≤ X.m ∧ (D.Nodup ∧ ∀ v ∈ D, lo ≤ v ∧ v < X.m) ∧ (∀ v ∈ D, (onesOf (site v)).testBit place = true) ∧
      next (b + (D.map fun v => bitOf (site v)).sum) (t + (D.map fun v => twiceOf (site v)).sum) (c + D.length)
        (k + (D.map fun v => 2 ^ (16 * v)).sum) = true := by
  induction D generalizing lo b t c k with
  | nil =>
    obtain ⟨top, h⟩ := both h
    exact ⟨Nat.le_of_ble_eq_true top, by simp, by simp, by simpa using h⟩
  | cons v D ih =>
    have eq : ends X site place next (v :: D) lo b t c k = Site.rec (motive := fun _ => Bool)
      (fun bit two ones _ => Nat.ble lo v &&! Nat.beq (Nat.land (Nat.shiftRight ones place) 1) 1 &&!
        ends X site place next D (v + 1) (b + bit) (t + two) (c + 1) (k + 2 ^ (16 * v)))
      (fun _ _ _ _ _ => false) (site v) := rfl
    rw [eq] at h
    simp only [List.map_cons, List.sum_cons, List.length_cons, List.forall_mem_cons, List.nodup_cons]
    cases e : site v with
    | edge => rw [e] at h; cases h
    | detector bit two ones flags =>
      rw [e] at h
      obtain ⟨low, h⟩ := both h
      obtain ⟨listed, h⟩ := both h
      obtain ⟨top, ⟨nodup, inside⟩, lists, h⟩ := ih h
      have low := Nat.le_of_ble_eq_true low
      have listed : ones >>> place &&& 1 = 1 := Nat.eq_of_beq_eq_true listed
      refine ⟨by omega, ⟨⟨fun mem => by have := inside v mem; omega, nodup⟩, by omega,
        fun u hu => by have := inside u hu; omega⟩, ⟨?_, lists⟩, ?_⟩
      · have := congrArg (·.testBit 0) listed
        simpa [onesOf, Nat.testBit_shiftRight] using this
      · simp only [Nat.add_assoc, Nat.add_comm, Nat.add_left_comm, bitOf, twiceOf] at h ⊢
        exact h

/-- What the first pass says about the edge `g` with the number `j`. -/
private structure Fits (X : Layout) (site entry : Nat → Site) (j : Nat) (g : Edge) : Prop where
  D : g.D.Nodup ∧ ∀ c ∈ g.D, c < X.m
  L : g.L.Nodup ∧ ∀ i ∈ g.L, i < X.k
  seven : g.D.length ≤ 7
  lists : ∀ c ∈ g.D, (onesOf (site c)).testBit (X.place j) = true
  sums : ∃ add, 2 * add = 2 * flipsOf X g.L + (g.D.map fun v => twiceOf (site v)).sum ∧
    entry j = .edge ((g.D.map fun v => bitOf (site v)).sum + X.flag j) (X.place j) (flipsOf X g.L) (X.flag j) add

/-- What the edge `j` adds to the total, if it has the detectors in the list `D`. -/
private def weight (X : Layout) (j : Nat) (D : List Nat) : Nat :=
  (D.map fun v => 2 ^ (16 * v)).sum + D.length * 2 ^ (16 * X.m + X.place j)

/-- What `edgeOk` means. -/
private theorem edge_sound {j : Nat} {g : Edge} {next : Nat → Bool} (h : edgeOk X site entry j g next = true) :
    Fits X site entry j g ∧ next (weight X j g.D) = true := by
  unfold edgeOk at h
  cases e : entry j with
  | detector => rw [e] at h; cases h
  | edge mask place flips flag add =>
    rw [e] at h
    replace ⟨hplace, h⟩ := both h
    replace ⟨hflag, h⟩ := both h
    replace ⟨L, h⟩ := both h
    replace ⟨hflips, h⟩ := both h
    replace ⟨_, ⟨nodup, inside⟩, lists, h⟩ := ends_sound h
    replace ⟨seven, h⟩ := both h
    replace ⟨hmask, h⟩ := both h
    replace ⟨hadd, h⟩ := both h
    simp only [Nat.zero_add] at seven hmask hadd h
    obtain rfl : place = X.place j := Nat.eq_of_beq_eq_true hplace
    obtain rfl : flag = X.flag j := Nat.eq_of_beq_eq_true hflag
    obtain rfl : flips = flipsOf X g.L := Nat.eq_of_beq_eq_true hflips
    obtain rfl := Nat.eq_of_beq_eq_true hmask
    exact ⟨⟨⟨nodup, fun c hc => (inside c hc).2⟩, distinct_sound L, Nat.le_of_ble_eq_true seven, lists,
      add, Nat.eq_of_beq_eq_true hadd, e⟩, h⟩

/-- What the edges in the list add to the total, where the first one has the number `j`. -/
private def weights (X : Layout) : Nat → Graph → Nat
  | _, [] => 0
  | j, g :: G => weight X j g.D + weights X (j + 1) G

private theorem weights_append (j : Nat) (G₁ G₂ : Graph) :
    weights X j (G₁ ++ G₂) = weights X j G₁ + weights X (j + G₁.length) G₂ := by
  induction G₁ generalizing j with
  | nil => simp [weights]
  | cons g G ih => simp only [List.cons_append, weights, ih, List.length_cons, Nat.add_assoc, Nat.add_comm 1]

/-- **The first pass.**  All edges fit, and the total behind them is right. -/
private theorem edges_sound {j t hi t' : Nat} (h : Edges X site entry j t G hi t') : hi = j + G.length ∧
    (∀ k (hk : k < G.length), Fits X site entry (j + k) G[k]) ∧ t' = t + weights X j G := by
  induction h with
  | none => simp [weights]
  | @piece j t hi t' G h =>
    induction G generalizing j t with
    | nil =>
      obtain ⟨hj, ht⟩ := both h
      exact ⟨(Nat.eq_of_beq_eq_true hj).symm, by simp, (Nat.eq_of_beq_eq_true ht).symm⟩
    | cons g G ih =>
      obtain ⟨fit, h⟩ := edge_sound (next := fun more => edgesOk X site entry hi t' G (j + 1) (t + more)) h
      obtain ⟨count, fits, sum⟩ := ih (j := j + 1) (t := t + weight X j g.D) h
      refine ⟨by rw [count, List.length_cons]; omega, fun k hk => ?_, by rw [sum, weights]; omega⟩
      cases k with
      | zero => exact fit
      | succ k => exact Nat.succ_add_eq_add_succ j k ▸ fits k (Nat.lt_of_succ_lt_succ hk)
  | @join _ _ _ _ _ _ G₁ G₂ _ _ ih₁ ih₂ =>
    obtain ⟨rfl, fits₁, rfl⟩ := ih₁
    obtain ⟨rfl, fits₂, rfl⟩ := ih₂
    refine ⟨by simp [Nat.add_assoc], fun k hk => ?_, by rw [weights_append, Nat.add_assoc]⟩
    rw [List.getElem_append]
    split
    · exact fits₁ k ‹_›
    · have := fits₂ (k - G₁.length) (by rw [List.length_append] at hk; omega)
      rwa [Nat.add_assoc, Nat.add_sub_cancel' (Nat.not_lt.1 ‹_›)] at this

/-- What the second pass says about the entry `S` of the detector `c`. -/
private structure Suits (X : Layout) (most c : Nat) (S : Site) : Prop where
  few : 8 * onesOf S % (2 ^ X.w - 1) ≤ most
  entry : S = .detector (2 ^ (64 + c)) (2 * (1 + X.tag c * 2 ^ 16 + 2 ^ (64 + c) + onesOf S)) (onesOf S) (8 * onesOf S)

/-- What the detector `c` with the entry `S` adds to the total. -/
private def share (X : Layout) (c : Nat) (S : Site) : Nat :=
  8 * onesOf S % (2 ^ X.w - 1) * 2 ^ (16 * c) + 2 ^ (16 * X.m) * onesOf S

/-- What `siteOk` means. -/
private theorem site_sound {c : Nat} {S : Site} {next : Nat → Bool} (h : siteOk X most c S next = true) :
    Suits X most c S ∧ next (share X c S) = true := by
  cases S with
  | edge => cases h
  | detector bit twice ones flags =>
    replace ⟨hbit, h⟩ := both h
    replace ⟨htwice, h⟩ := both h
    replace ⟨hflags, h⟩ := both h
    replace ⟨few, h⟩ := both h
    obtain rfl : bit = 2 ^ (64 + c) := Nat.eq_of_beq_eq_true hbit
    obtain rfl : twice = 2 * (1 + X.tag c * 2 ^ 16 + 2 ^ (64 + c) + ones) := Nat.eq_of_beq_eq_true htwice
    obtain rfl : flags = 8 * ones := Nat.eq_of_beq_eq_true hflags
    exact ⟨⟨Nat.le_of_ble_eq_true few, rfl⟩, h⟩

/-- **The second pass.**  All entries are accepted, and the total behind them is right. -/
private theorem sites_sound {c t hi t' : Nat} (h : Sites X site most c t hi t') :
    c ≤ hi ∧ (∀ i, c ≤ i → i < hi → Suits X most i (site i)) ∧
      t' + (tot c fun i => share X i (site i)) = t + tot hi fun i => share X i (site i) := by
  induction h with
  | @piece c t hi t' k h =>
    induction k generalizing c t with
    | zero =>
      obtain ⟨hc, ht⟩ := both h
      obtain rfl := Nat.eq_of_beq_eq_true hc
      obtain rfl := Nat.eq_of_beq_eq_true ht
      exact ⟨Nat.le_refl _, fun i h₁ h₂ => by omega, rfl⟩
    | succ k ih =>
      obtain ⟨suits, h⟩ := site_sound (next := fun more => sitesOk X site most hi t' k (c + 1) (t + more)) h
      obtain ⟨le, all, sum⟩ := ih (c := c + 1) (t := t + share X c (site c)) h
      rw [tot] at sum
      refine ⟨by omega, fun i h₁ h₂ => ?_, by omega⟩
      rcases Nat.lt_or_eq_of_le h₁ with h₁ | rfl
      · exact all i h₁ h₂
      · exact suits
  | @join _ _ c _ _ _ _ _ ih₁ ih₂ =>
    refine ⟨Nat.le_trans ih₁.1 ih₂.1, fun i h₁ h₂ => ?_, by omega⟩
    by_cases hi : i < c
    · exact ih₁.2.1 i h₁ hi
    · exact ih₂.2.1 i (Nat.not_lt.1 hi) h₂

/-! ## The total -/

/-- The detectors and the observables of an edge, from its lists. -/
private theorem detsAt_eq {j : Nat} (hj : j < G.length) : G.detsAt j = DecoderProof.flips G[j].D := by
  simp [detsAt, hj, Edge.dets]
private theorem obsAt_eq {j : Nat} (hj : j < G.length) : G.obsAt j = DecoderProof.flips G[j].L := by simp [obsAt, hj, Edge.obs]

/-- The number of edges at the detector `c`. -/
private def degreeOf (G : Graph) (c : Nat) : Nat := tot G.length fun j => ((G.detsAt j).testBit c).toNat

/-- The total of the first pass, added up over the detectors. -/
private theorem weights_eq (h : ∀ g ∈ G, g.D.Nodup ∧ ∀ c ∈ g.D, c < X.m) :
    weights X 0 G = (tot X.m fun c => degreeOf G c * 2 ^ (16 * c)) + 2 ^ (16 * X.m) * tot X.m (X.onesAt G) := by
  have edges (j : Nat) : weights X j G = tot G.length fun i => tot X.m fun c =>
      if (G.detsAt i).testBit c then 2 ^ (16 * c) + 2 ^ (16 * X.m) * 2 ^ X.place (j + i) else 0 := by
    induction G generalizing j with
    | nil => rfl
    | cons g G ih =>
      rw [List.forall_mem_cons] at h
      have one (l : List Nat) (a : Nat) (f : Nat → Nat) : (l.map fun c => f c + a).sum = (l.map f).sum + l.length * a := by
        induction l with
        | nil => simp
        | cons c l ih => simp only [List.map_cons, List.sum_cons, List.length_cons, ih, Nat.succ_mul]; omega
      rw [weights, ih h.2, List.length_cons, tot_first]
      congr 1
      · refine .trans ?_ (tot_flips h.1.1 h.1.2 fun c => 2 ^ (16 * c) + 2 ^ (16 * X.m) * 2 ^ X.place j).symm
        rw [one, weight, Nat.pow_add]
      · exact tot_congr fun i _ => by rw [Nat.add_assoc, Nat.add_comm 1]; rfl
  rw [edges, tot_swap, ← tot_scale, ← tot_plus]
  refine tot_congr fun c _ => ?_
  rw [degreeOf, Layout.onesAt, Nat.mul_comm (tot G.length _), ← tot_scale, ← tot_scale, ← tot_plus]
  exact tot_congr fun j _ => by rw [Nat.zero_add]; cases (G.detsAt j).testBit c <;> simp

/-- What an edge adds for its observables is computed rightly. -/
private theorem flipsOf_eq {j : Nat} (hj : j < G.length) (hL : G[j].L.Nodup ∧ ∀ i ∈ G[j].L, i < X.k) :
    flipsOf X G[j].L = X.flips G j := by
  rw [Layout.flips, obsAt_eq hj, tot_flips hL.1 hL.2]
  generalize G[j].L = l
  induction l with
  | nil => rfl
  | cons i l ih => rw [List.map_cons, List.sum_cons, ← ih]; rfl

namespace Checked
variable (h : Checked X site entry most n total G)
include h

/-- All edges fit, and `n` is their number. -/
private theorem fits : n = G.length ∧ ∀ j (hj : j < G.length), Fits X site entry j G[j] := by
  obtain ⟨count, fits, _⟩ := edges_sound h.edges
  simp only [Nat.zero_add] at count fits
  exact ⟨count, fits⟩

/-- The second pass has accepted the entry of `c`. -/
private theorem suits {c : Nat} (hc : c < X.m) : Suits X most c (site c) := (sites_sound h.sites).2.1 c (Nat.zero_le c) hc

/-- What `roomOk` means. -/
private theorem limits : (X.W ≤ 80 ∧ 64 + X.m ≤ X.po ∧ X.po + 8 * X.k ≤ X.pe) ∧ 5 ≤ X.w ∧ (X.pe + 3) % X.w = 0 ∧
    most < 2 ^ X.w - 1 ∧ most ≤ G.length ∧ G.length < 2 ^ 16 := by
  have space := h.space
  simp only [roomOk, and_eq, Bool.and_eq_true, Nat.beq_eq, Nat.ble_eq] at space
  obtain ⟨size, observables, edges, wide, aligned, count, few, all⟩ := space
  have count : most + 2 ≤ 2 ^ X.w := count
  exact ⟨⟨size, observables, edges⟩, wide, aligned, by omega, h.fits.1 ▸ few, h.fits.1 ▸ Nat.lt_succ_of_le all⟩

/-- **The entry of a detector lists the edges there and nothing else**, and there are not too many of them. -/
private theorem matched {c : Nat} (hc : c < X.m) : onesOf (site c) = X.onesAt G c ∧ degreeOf G c ≤ most := by
  obtain ⟨-, fits⟩ := h.fits
  obtain ⟨-, wide, -, -, few, all⟩ := h.limits
  -- both passes have the same total
  have sum : weights X 0 G = tot X.m fun c => share X c (site c) := by
    have a := (sites_sound h.sites).2.2
    have b := (edges_sound h.edges).2.2
    rw [tot] at a; omega
  rw [weights_eq fun g hg => by obtain ⟨j, hj, rfl⟩ := List.mem_iff_getElem.1 hg; exact (fits j hj).D] at sum
  simp only [share] at sum
  rw [tot_plus, tot_scale] at sum
  have degree (c : Nat) : degreeOf G c < 2 ^ 16 := by
    refine Nat.lt_of_le_of_lt ?_ all
    simpa [degreeOf] using tot_le_mul (m := G.length) (c := 1) fun j _ => Bool.toNat_le ((G.detsAt j).testBit c)
  obtain ⟨degrees, sum⟩ := digits_eq (fun c _ => degree c)
    (fun c hc => Nat.lt_of_le_of_lt (Nat.le_trans (h.suits hc).few few) all) sum
  -- each entry has at least the ones that it should have
  have least (c : Nat) (_ : c < X.m) : X.onesAt G c ≤ onesOf (site c) :=
    sum_le_mask (Nat.lt_of_lt_of_le (by decide) wide) fun j hj bit => (fits j hj).lists c <| by
      rwa [detsAt_eq hj, testBit_flips (fits j hj).D.1, decide_eq_true_eq] at bit
  exact ⟨eq_of_tot_le least (Nat.le_of_eq sum.symm) c hc, degrees c hc ▸ (h.suits hc).few⟩

/-! ## The graph and the other constants -/

/-- An edge flips only detectors below `m`, and only observables below `k`. -/
private theorem dets (j : Nat) : G.detsAt j < 2 ^ X.m := by
  by_cases hj : j < G.length
  · rw [detsAt_eq hj]; exact flips_lt (h.fits.2 j hj).D.1 (h.fits.2 j hj).D.2
  · simp [detsAt, hj, Nat.two_pow_pos]
private theorem obs (j : Nat) : G.obsAt j < 2 ^ X.k := by
  by_cases hj : j < G.length
  · rw [obsAt_eq hj]; exact flips_lt (h.fits.2 j hj).L.1 (h.fits.2 j hj).L.2
  · simp [obsAt, hj, Nat.two_pow_pos]

/-- **No detector has more than `most` edges.** -/
theorem degree (c : Nat) : (tot G.length fun j => ((G.detsAt j).testBit c).toNat) ≤ most := by
  by_cases hc : c < X.m
  · exact (h.matched hc).2
  · have none (j : Nat) : ((G.detsAt j).testBit c).toNat = 0 := by
      rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (h.dets j) (Nat.pow_le_pow_right (by decide) (Nat.not_lt.1 hc)))]; rfl
    rw [funext none, tot_zero]; exact Nat.zero_le _

/-- **A state has room for all of its parts.** -/
theorem room : X.Room G := by
  obtain ⟨⟨size, observables, edges⟩, wide, aligned, -⟩ := h.limits
  refine ⟨size, h.tags, observables, edges, wide, aligned, h.dets, fun j => ?_, h.obs⟩
  by_cases hj : j < G.length
  · have fit := h.fits.2 j hj
    rw [detsAt_eq hj, tot_flips_toNat fit.D.1 fit.D.2]; exact fit.seven
  · simp [detsAt, hj, tot_zero]

/-- **The masks are right.** -/
theorem masked {M : Masks} (hM : masksOk X n M = true) : X.Masked G M := by
  have wide : 2 ^ 5 ≤ 2 ^ X.w := Nat.pow_le_pow_right Nat.two_pos h.limits.2.1
  simp only [masksOk, and_eq, Bool.and_eq_true, Nat.beq_eq, h.fits.1] at hM
  obtain ⟨count, ones, observables, edges, test, detectors⟩ := hM
  rw [count] at ones
  exact ⟨edges, Nat.eq_of_mul_eq_mul_left (by decide) (observables.trans (tot_powers X.po 8 X.k).symm),
    Nat.eq_of_mul_eq_mul_left (show 0 < 2 ^ X.w - 1 by omega) (ones.trans (tot_powers X.pe X.w G.length).symm),
    test, detectors, count⟩

/-! ## The entries are right -/

/-- **The entry of each detector is right.** -/
theorem detector {c : Nat} (hc : c < X.m) : X.Good G most (site c) := by
  have entry := (h.suits hc).entry
  rw [(h.matched hc).1] at entry
  rw [entry]
  exact .detector c hc (h.degree c) h.limits.2.2.2.1

/-- What the entry of an edge says about its use. -/
private theorem entry_eq {j : Nat} (hj : j < G.length) : entry j = .edge (2 ^ 64 * G.detsAt j + X.flag j) (X.place j)
    (X.flips G j) (X.flag j) (X.flips G j + X.units G (G.detsAt j)) := by
  have fit := h.fits.2 j hj
  obtain ⟨add, sum, e⟩ := fit.sums
  have bits : (G[j].D.map fun v => bitOf (site v)).sum = 2 ^ 64 * G.detsAt j := by
    rw [detsAt_eq hj, flips_sum fit.D.1 fit.D.2, ← tot_flips fit.D.1 fit.D.2, ← tot_flips fit.D.1 fit.D.2, ← tot_scale]
    exact tot_congr fun v hv => by
      rw [(h.suits hv).entry]; simp only [bitOf, Nat.pow_add]; split <;> rfl
  have twice : (G[j].D.map fun v => twiceOf (site v)).sum = 2 * X.units G (G.detsAt j) := by
    rw [detsAt_eq hj, Layout.units, ← tot_flips fit.D.1 fit.D.2, ← tot_scale]
    exact tot_congr fun v hv => by
      rw [(h.suits hv).entry, (h.matched hv).1]; simp only [twiceOf, Layout.unit]; split <;> rfl
  rw [twice] at sum
  rw [e, bits, ← flipsOf_eq hj fit.L, show add = flipsOf X G[j].L + X.units G (G.detsAt j) by omega]

/-- **The entry of each edge is right.** -/
theorem edge {j : Nat} (hj : j < n) : X.Good G most (entry j) := by
  rw [h.fits.1] at hj
  rw [h.entry_eq hj]; exact .edge j hj

/-- **A start edge is described rightly.** -/
theorem first {j : Nat} {q : Cand} (hj : j < n) (hq : startOk (entry j) q = true) : X.First G j q := by
  rw [h.fits.1] at hj
  rw [h.entry_eq hj] at hq
  obtain ⟨flag, add⟩ := both hq
  exact ⟨hj, Nat.eq_of_beq_eq_true flag, Nat.eq_of_beq_eq_true add⟩

end Checked
end

/-- A detector or an edge for the search program: an entry of a table, with the proof that it is right.  This is the type `D`
of a certificate `Plan D K`. -/
structure Spot (X : Layout) (G : Graph) (most : Nat) where
  site : Site
  good : X.Good G most site

/-- The state where all edges are free. -/
theorem Layout.Masked.start {X : Layout} {G : Graph} {M : Masks} (h : X.Masked G M) : tot G.length X.flag = 4 * M.edges := by
  rw [h.edges, h.ones, ← Nat.mul_assoc, ← tot_scale]; rfl

/-- The tags are small enough for a layout. -/
theorem tagOf_lt (c : Nat) : tagOf c < 2 ^ 38 := Nat.mod_lt _ (Nat.two_pow_pos 38)

end Forest
end LerProof
