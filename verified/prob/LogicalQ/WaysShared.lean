import LogicalQ.WaysLost
import LerProof.Lanes
/-!
# How often two ways share errors, for the kernel

* A tree has each pair of errors that is a part of a way, with all errors that make it a way (`Pairs`).  The kernel looks up each way three times (`covered`), so the tree has all of them.
  `Pairs.sum` counts the parts of two ways that share the pair.
* One long number has a lane for the places `a` with the same `a % 256`, and in it the parts of all ways with such a place, without the share of `a` (`tally`).
-/
set_option linter.dupNamespace false
namespace LogicalQ.Ways
open Finset
open LogicalQ.Layers.Far (forceB forceB_eq)
open LerProof (lane lane_add lane_single lane_zero)

/-! ## Pairs -/

/-- `one key thirds`: a pair with all errors that make it a way.  `two k l r`: the keys below `k` are in `l`. -/
inductive Pairs
  | one (key : ℕ) (thirds : List ℕ) : Pairs
  | two (k : ℕ) (l r : Pairs) : Pairs

/-- One error, with its share. -/
def oneKey (a m : ℕ) : ℕ := a + 4096 * m
/-- Two errors, with their shares. -/
def pairKey (a b m m' : ℕ) : ℕ := a + 4096 * b + 16777216 * m + 4294967296 * m'

noncomputable def isIn (x : ℕ) (l : List ℕ) : Bool := List.rec false (fun y _ ih => Bool.rec ih true (Nat.beq x y)) l
theorem isIn_right {x : ℕ} : ∀ {l : List ℕ}, isIn x l = true → x ∈ l
  | y :: l, h => by
    have h : (Bool.rec (isIn x l) true (Nat.beq x y) : Bool) = true := h
    cases e : Nat.beq x y with
    | true => rw [Nat.eq_of_beq_eq_true e]; simp
    | false => rw [e] at h; exact List.mem_cons_of_mem _ (isIn_right h)

namespace Pairs
def list : Pairs → List (ℕ × List ℕ)
  | .one k l => [(k, l)]
  | .two _ l r => l.list ++ r.list
/-- The pair in the place of `key`. -/
def find (key : ℕ) : Pairs → ℕ × List ℕ
  | .one k l => (k, l)
  | .two k l r => bif Nat.blt key k then l.find key else r.find key
theorem find_mem (key : ℕ) : ∀ p : Pairs, p.find key ∈ p.list
  | .one k l => by simp [find, list]
  | .two k l r => by
    rw [find, list, List.mem_append]
    cases Nat.blt key k with
    | true => exact .inl (find_mem key l)
    | false => exact .inr (find_mem key r)
/-- `x` makes the pair `key` a way. -/
noncomputable def has (key x : ℕ) (p : Pairs) : Bool := Pairs.rec (fun k l => Bool.and (Nat.beq key k) (isIn x l)) (fun k _ _ l r => Bool.rec r l (Nat.blt key k)) p
theorem has_right {key x : ℕ} : ∀ {p : Pairs}, p.has key x = true → (p.find key).1 = key ∧ x ∈ (p.find key).2
  | .one k l, h => by
    have h : Bool.and (Nat.beq key k) (isIn x l) = true := h
    rw [Bool.and_eq_true] at h
    exact ⟨(Nat.eq_of_beq_eq_true h.1).symm, isIn_right h.2⟩
  | .two k l r, h => by
    have h : (Bool.rec (r.has key x) (l.has key x) (Nat.blt key k) : Bool) = true := h
    rw [find]
    cases e : Nat.blt key k with
    | true => rw [e] at h; exact has_right h
    | false => rw [e] at h; exact has_right h
/-- The parts of two different ways with this pair. -/
noncomputable def ofPair (q : ℕ × List ℕ) : ℕ := Nat.mul (Nat.mul (Nat.mod (Nat.div q.1 16777216) 256) (Nat.div q.1 4294967296))
  (Nat.sub (Nat.pow (sumOf (fun x => Nat.div x 4096) q.2) 2) (sumOf (fun x => Nat.pow (Nat.div x 4096) 2) q.2))
noncomputable def sum (p : Pairs) : ℕ := Pairs.rec (fun k l => ofPair (k, l)) (fun _ _ _ l r => Nat.add l r) p
theorem sum_eq : ∀ p : Pairs, p.sum = (p.list.map ofPair).sum
  | .one k l => by simp [list, sum]
  | .two k l r => by rw [list, List.map_append, List.sum_append, ← sum_eq l, ← sum_eq r]; rfl
end Pairs

/-- All pairs of the way are in the tree. -/
noncomputable def covered (p : Pairs) (e : ℕ) : Bool := forceB (first e) fun a => forceB (second e) fun b => forceB (third e) fun c =>
  forceB (share1 e) fun x => forceB (share2 e) fun y => forceB (share3 e) fun z =>
    Bool.and (forceB (pairKey a b x y) fun k => forceB (oneKey c z) fun o => p.has k o)
      (Bool.and (forceB (pairKey a c x z) fun k => forceB (oneKey b y) fun o => p.has k o) (forceB (pairKey b c y z) fun k => forceB (oneKey a x) fun o => p.has k o))

section
variable {t : Table} {n : ℕ}

theorem square_least (a b : ℕ) (l l' : List ℕ) (ha : (l.map fun x => (x / 4096) ^ 2).sum ≤ a ^ 2) (hb : (l'.map fun x => (x / 4096) ^ 2).sum ≤ b ^ 2) :
    a ^ 2 - (l.map fun x => (x / 4096) ^ 2).sum ≤ (a + b) ^ 2 - ((l.map fun x => (x / 4096) ^ 2).sum + (l'.map fun x => (x / 4096) ^ 2).sum) := by
  have : (a + b) ^ 2 = a ^ 2 + 2 * a * b + b ^ 2 := by ring
  omega

theorem squares_le (f : ℕ → ℕ) : ∀ l : List ℕ, (l.map fun x => f x ^ 2).sum ≤ (l.map f).sum ^ 2
  | [] => by simp
  | x :: l => by
    have ih := squares_le f l
    simp only [List.map_cons, List.sum_cons]
    nlinarith [Nat.zero_le (f x * (l.map f).sum)]

/-- The errors that make a pair a way, as a set. -/
noncomputable def thirds (t : Table) (n : ℕ) (l : List ℕ) : Finset (Fin n) := univ.filter fun i => oneKey i (shareAt t i) ∈ l

theorem oneKey_share (i : ℕ) (h : i < 4096) (m : ℕ) : oneKey i m / 4096 = m := by rw [oneKey]; omega

theorem thirds_most (small : n ≤ 4096) (l : List ℕ) : (∑ c ∈ thirds t n l, shareAt t c) ^ 2 - ∑ c ∈ thirds t n l, shareAt t c ^ 2 ≤
    (l.map fun x => x / 4096).sum ^ 2 - (l.map fun x => (x / 4096) ^ 2).sum := by
  set L := (thirds t n l).toList.map fun i : Fin n => oneKey i (shareAt t i) with hL
  have once : L.Nodup := (nodup_toList _).map fun i j h => by
    have : oneKey i (shareAt t i) = oneKey j (shareAt t j) := h
    have hi := i.2; have hj := j.2
    simp only [oneKey] at this
    exact Fin.ext (by omega)
  have sub : L ⊆ l := fun x hx => by
    obtain ⟨i, hi, rfl⟩ := List.mem_map.1 hx
    exact (mem_filter.1 (mem_toList.1 hi)).2
  obtain ⟨l', perm, le⟩ := List.subperm_of_subset once sub
  obtain ⟨r, hr⟩ := le.exists_perm_append
  have e1 : ∑ c ∈ thirds t n l, shareAt t c = (L.map fun x => x / 4096).sum := by
    rw [hL, List.map_map, ← Finset.sum_map_toList]
    exact congrArg List.sum (List.map_congr_left fun i _ => (oneKey_share i (i.2.trans_le small) _).symm)
  have e2 : ∑ c ∈ thirds t n l, shareAt t c ^ 2 = (L.map fun x => (x / 4096) ^ 2).sum := by
    rw [hL, List.map_map, ← Finset.sum_map_toList]
    exact congrArg List.sum (List.map_congr_left fun i _ => by simp only [Function.comp_apply]; rw [oneKey_share i (i.2.trans_le small)])
  have p : l.Perm (L ++ r) := hr.trans (perm.append_right r)
  rw [e1, e2, (p.map fun x => x / 4096).sum_eq, (p.map fun x => (x / 4096) ^ 2).sum_eq, List.map_append, List.map_append, List.sum_append, List.sum_append]
  exact square_least _ _ L r (squares_le (fun x => x / 4096) L) (squares_le (fun x => x / 4096) r)

/-- The two errors of a key. -/
def pairOf (n k : ℕ) : Finset (Fin n) := univ.filter fun i => i.1 = k % 4096 ∨ i.1 = k / 4096 % 4096

/-- One of the three errors of a way, and the pair of the others: what `covered` says about it. -/
theorem covered_right {p : Pairs} {e : ℕ} (small : n ≤ 4096) (w : Way t n e) (h : covered p e = true) (c : Fin n) (hc : c ∈ wayOf n e) :
    ∃ a b : Fin n, a < b ∧ (wayOf n e).erase c = {a, b} ∧ (p.find (pairKey a b (shareAt t a) (shareAt t b))).1 = pairKey a b (shareAt t a) (shareAt t b) ∧
      oneKey c (shareAt t c) ∈ (p.find (pairKey a b (shareAt t a) (shareAt t b))).2 := by
  simp only [covered, forceB_eq, Bool.and_eq_true] at h
  obtain ⟨h1, h2, h3⟩ := h
  rw [← w.one, ← w.two, ← w.three] at h1 h2 h3
  have l1 := w.less; have l2 := w.less'; have l3 := w.low
  rw [w.places] at hc ⊢
  simp only [mem_insert, mem_singleton] at hc
  rcases hc with rfl | rfl | rfl
  · refine ⟨⟨second e, by omega⟩, ⟨third e, l3⟩, l2, ?_, Pairs.has_right h3⟩
    ext ⟨i, hi⟩; simp only [mem_erase, mem_insert, mem_singleton, Fin.mk.injEq, ne_eq]; omega
  · refine ⟨⟨first e, by omega⟩, ⟨third e, l3⟩, l1.trans l2, ?_, Pairs.has_right h2⟩
    ext ⟨i, hi⟩; simp only [mem_erase, mem_insert, mem_singleton, Fin.mk.injEq, ne_eq]; omega
  · refine ⟨⟨first e, by omega⟩, ⟨second e, by omega⟩, l1, ?_, Pairs.has_right h1⟩
    ext ⟨i, hi⟩; simp only [mem_erase, mem_insert, mem_singleton, Fin.mk.injEq, ne_eq]; omega

theorem pairOf_key (small : n ≤ 4096) (a b : Fin n) (m m' : ℕ) : pairOf n (pairKey a b m m') = {a, b} := by
  have ha := a.2; have hb := b.2
  ext i
  simp only [pairOf, pairKey, mem_filter, mem_univ, true_and, mem_insert, mem_singleton, Fin.ext_iff]
  omega

/-- **Two ways with a common pair.** -/
theorem pairs_most (small : n ≤ 4096) {L : List ℕ} (way : ∀ e ∈ L, Way t n e) {p : Pairs} (cover : ∀ e ∈ L, covered p e = true) :
    ∑ h ∈ setsOf n L, ∑ h' ∈ setsOf n L with #(h ∩ h') = 2, ∏ i ∈ h ∪ h', shareAt t i ≤ p.sum := by
  classical
  set good : ℕ × List ℕ → Prop := fun q => ∃ a b : Fin n, a < b ∧ q.1 = pairKey a b (shareAt t a) (shareAt t b)
  have size : ∀ h ∈ setsOf n L, #h = 3 := fun h hh => by obtain ⟨e, he, rfl⟩ := mem_setsOf.1 hh; exact (way e he).card
  refine (Layers.Far.share_two size (fun i : Fin n => shareAt t i) ((p.list.filter good).map fun q => (pairOf n q.1, thirds t n q.2)) ?_).trans ?_
  · rintro x ⟨h, hh, c, hc, rfl⟩
    obtain ⟨e, he, rfl⟩ := mem_setsOf.1 hh
    obtain ⟨a, b, less, ab, k, -⟩ := covered_right small (way e he) (cover e he) c hc
    refine ⟨_, List.mem_map.2 ⟨p.find (pairKey a b (shareAt t a) (shareAt t b)), List.mem_filter.2 ⟨p.find_mem _, by simpa using ⟨a, b, less, k⟩⟩, rfl⟩, ?_, ?_⟩
    · simp only; rw [k, pairOf_key small, ab]
    · intro h' hh' c' hc' same
      obtain ⟨e', he', rfl⟩ := mem_setsOf.1 hh'
      obtain ⟨a', b', less', ab', -, m'⟩ := covered_right small (way e' he') (cover e' he') c' hc'
      have eq : ({a', b'} : Finset (Fin n)) = {a, b} := by rw [← ab', same, ab]
      have : a' = a ∧ b' = b := by
        have h1 : a' ∈ ({a, b} : Finset (Fin n)) := eq ▸ by simp
        have h2 : b' ∈ ({a, b} : Finset (Fin n)) := eq ▸ by simp
        have h3 : a ∈ ({a', b'} : Finset (Fin n)) := eq ▸ by simp
        simp only [mem_insert, mem_singleton, Fin.ext_iff] at h1 h2 h3
        have := Fin.lt_def.1 less; have := Fin.lt_def.1 less'
        exact ⟨Fin.ext (by omega), Fin.ext (by omega)⟩
      rw [this.1, this.2] at m'
      exact mem_filter.2 ⟨mem_univ _, m'⟩
  · rw [Pairs.sum_eq, List.map_map]
    have sub : ((p.list.filter good).map Pairs.ofPair).sum ≤ (p.list.map Pairs.ofPair).sum := (List.filter_sublist.map _).sum_le_sum fun _ _ => Nat.zero_le _
    refine le_trans (List.sum_le_sum fun q hq => ?_) sub
    obtain ⟨a, b, less, k⟩ : good q := by simpa using (List.mem_filter.1 hq).2
    have ha := a.2; have hb := b.2
    have m1 : shareAt t a < 256 := Nat.mod_lt _ (by decide)
    show (∏ i ∈ pairOf n q.1, shareAt t i) * _ ≤ (q.1 / 16777216 % 256 * (q.1 / 4294967296)) * ((sumOf (fun x => x / 4096) q.2) ^ 2 - sumOf (fun x => (x / 4096) ^ 2) q.2)
    rw [sumOf_eq, sumOf_eq, k, pairOf_key small, prod_pair less.ne]
    have k1 : pairKey a b (shareAt t a) (shareAt t b) / 16777216 % 256 = shareAt t a := by rw [pairKey]; omega
    have k2 : pairKey a b (shareAt t a) (shareAt t b) / 4294967296 = shareAt t b := by rw [pairKey]; omega
    rw [k1, k2]
    exact Nat.mul_le_mul_left _ (thirds_most small _)

/-! ## One common error -/

/-- The parts of a way without the share of one of its errors, in the lane of this error. -/
noncomputable def tallyOf (e : ℕ) : ℕ := Nat.add (Nat.shiftLeft (Nat.mul (share2 e) (share3 e)) (Nat.mul 40 (Nat.mod (first e) 256)))
  (Nat.add (Nat.shiftLeft (Nat.mul (share1 e) (share3 e)) (Nat.mul 40 (Nat.mod (second e) 256))) (Nat.shiftLeft (Nat.mul (share1 e) (share2 e)) (Nat.mul 40 (Nat.mod (third e) 256))))
/-- The same without lanes. -/
noncomputable def tallySum (e : ℕ) : ℕ := Nat.add (Nat.mul (share2 e) (share3 e)) (Nat.add (Nat.mul (share1 e) (share3 e)) (Nat.mul (share1 e) (share2 e)))

/-- No lane below `j` has more than `most`. -/
noncomputable def lanesUnder (R most : ℕ) (j : ℕ) : Bool := Nat.rec true (fun j ih => Bool.and (Nat.ble (Nat.mod (Nat.shiftRight R (Nat.mul 40 j)) (Nat.pow 2 40)) most) ih) j
theorem lanesUnder_right {R most : ℕ} : ∀ {j : ℕ}, lanesUnder R most j = true → ∀ i < j, lane 40 R i ≤ most
  | j + 1, h, i, hi => by
    have h : Bool.and (Nat.ble (R >>> (40 * j) % 2 ^ 40) most) (lanesUnder R most j) = true := h
    rw [Bool.and_eq_true] at h
    rcases Nat.lt_succ_iff_lt_or_eq.1 hi with hi | rfl
    · exact lanesUnder_right h.2 i hi
    · exact Nat.le_of_ble_eq_true h.1

/-- What the way has in a lane. -/
noncomputable def inLane (j e : ℕ) : ℕ := (if j = first e % 256 then share2 e * share3 e else 0) + ((if j = second e % 256 then share1 e * share3 e else 0) + (if j = third e % 256 then share1 e * share2 e else 0))
theorem inLane_le (j e : ℕ) : inLane j e ≤ tallySum e := by
  show _ ≤ share2 e * share3 e + (share1 e * share3 e + share1 e * share2 e)
  rw [inLane]; split_ifs <;> omega

theorem lane_tally {e : ℕ} (small : tallySum e < 2 ^ 40) (j : ℕ) : lane 40 (tallyOf e) j = inLane j e := by
  have small : share2 e * share3 e + (share1 e * share3 e + share1 e * share2 e) < 2 ^ 40 := small
  show lane 40 ((share2 e * share3 e) <<< (40 * (first e % 256)) + ((share1 e * share3 e) <<< (40 * (second e % 256)) + (share1 e * share2 e) <<< (40 * (third e % 256)))) j = _
  have s1 := fun j => lane_single (k := 40) (c := share2 e * share3 e) (by omega) (first e % 256) j
  have s2 := fun j => lane_single (k := 40) (c := share1 e * share3 e) (by omega) (second e % 256) j
  have s3 := fun j => lane_single (k := 40) (c := share1 e * share2 e) (by omega) (third e % 256) j
  have a := lane_add (k := 40) (x := (share1 e * share3 e) <<< (40 * (second e % 256))) (y := (share1 e * share2 e) <<< (40 * (third e % 256))) fun j => by
    rw [s2, s3]; split_ifs <;> omega
  rw [lane_add (fun j => by rw [a, s1, s2, s3]; split_ifs <;> omega), a, s1, s2, s3, inLane]

theorem lane_tallies : ∀ {L : List ℕ}, (L.map tallySum).sum < 2 ^ 40 → ∀ j, lane 40 (L.map tallyOf).sum j = (L.map (inLane j)).sum
  | [], _, j => by simp [lane]
  | e :: L, small, j => by
    simp only [List.map_cons, List.sum_cons] at small ⊢
    have ih := lane_tallies (L := L) (by omega)
    have le : ∀ j, (L.map (inLane j)).sum ≤ (L.map tallySum).sum := fun j => List.sum_le_sum fun e _ => inLane_le j e
    rw [lane_add fun j => ?_, lane_tally (by omega), ih]
    rw [lane_tally (by omega), ih]
    have := le j; have := inLane_le j e; omega

/-- **One error is in ways with so many parts**, without its own share. -/
theorem one_most {L : List ℕ} (way : ∀ e ∈ L, Way t n e) (once : L.Nodup) {most : ℕ} (small : (L.map tallySum).sum < 2 ^ 40) (under : lanesUnder (L.map tallyOf).sum most 256 = true) (a : Fin n) :
    ∑ h ∈ setsOf n L with a ∈ h, ∏ i ∈ h.erase a, shareAt t i ≤ most := by
  classical
  rw [sum_filter, sum_sets way once fun h => if a ∈ h then ∏ i ∈ h.erase a, shareAt t i else 0]
  refine le_trans (List.sum_le_sum fun e he => ?_) ((lane_tallies small (a % 256)).symm.trans_le (lanesUnder_right under _ (Nat.mod_lt _ (by decide))))
  have w := way e he
  have l1 := w.less; have l2 := w.less'; have l3 := w.low
  split_ifs with mem
  · rw [w.places] at mem ⊢
    simp only [mem_insert, mem_singleton] at mem
    rcases mem with rfl | rfl | rfl
    · have : ({⟨first e, by omega⟩, ⟨second e, by omega⟩, ⟨third e, l3⟩} : Finset (Fin n)).erase ⟨first e, by omega⟩ = {⟨second e, by omega⟩, ⟨third e, l3⟩} := by
        ext ⟨i, hi⟩; simp only [mem_erase, mem_insert, mem_singleton, Fin.mk.injEq, ne_eq]; omega
      rw [this, prod_pair (by simp only [ne_eq, Fin.mk.injEq]; omega), inLane, if_pos rfl]
      simp only [w.two, w.three]; omega
    · have : ({⟨first e, by omega⟩, ⟨second e, by omega⟩, ⟨third e, l3⟩} : Finset (Fin n)).erase ⟨second e, by omega⟩ = {⟨first e, by omega⟩, ⟨third e, l3⟩} := by
        ext ⟨i, hi⟩; simp only [mem_erase, mem_insert, mem_singleton, Fin.mk.injEq, ne_eq]; omega
      rw [this, prod_pair (by simp only [ne_eq, Fin.mk.injEq]; omega), inLane, if_pos (rfl : second e % 256 = second e % 256)]
      simp only [w.one, w.three]; omega
    · have : ({⟨first e, by omega⟩, ⟨second e, by omega⟩, ⟨third e, l3⟩} : Finset (Fin n)).erase ⟨third e, l3⟩ = {⟨first e, by omega⟩, ⟨second e, by omega⟩} := by
        ext ⟨i, hi⟩; simp only [mem_erase, mem_insert, mem_singleton, Fin.mk.injEq, ne_eq]; omega
      rw [this, prod_pair (by simp only [ne_eq, Fin.mk.injEq]; omega), inLane, if_pos (rfl : third e % 256 = third e % 256)]
      simp only [w.one, w.two]; omega
  · exact Nat.zero_le _
end
end LogicalQ.Ways
