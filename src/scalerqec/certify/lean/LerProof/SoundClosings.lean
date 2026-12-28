import LerProof.Closings
import LerProof.SoundCluster
/-!
# Counting small cycles in the kernel

`Closes.of_caps` needs the largest numbers of small cycles that contain the same edges.  This file gets them from lists.
For each start edge `x` of `Orbits` and each size, the certificate has a list of all cycles through `x`.

* **They are cycles.**  The kernel adds up what the edges of each set flip, with the table `mark` of `Symmetry`.  A set
  that flips no detector and has fewer than `2 g` edges is an irreducible cycle (`cycle_of_few`).
* **The list is complete.**  The search from `x` has found all cycles through `x`, and its value says how many of them
  have a given size.  The list has as many different ones (`row_of_ok`).
* **Few of them contain the same edges.**  Let `C` be one of the cycles.  `few` decides for each edge of `C` whether it
  is one of the common edges.  It keeps a list of those cycles up to `C` that contain them, and it stops when this list
  is short enough.  This is done for each `C`, since each family of cycles has a last one in the list (`capOk`).
* **All edges are like start edges.**  A symmetry takes the numbers for `x` to all edges that `x` reaches
  (`CapThrough.move`).  Sets with an edge that an earlier start edge reaches need not be counted again (`outOf`).

A set of edges is stored as one number with four bits for each edge.  So `&&&` and a remainder modulo 15 count the edges
that two sets have in common (`common`).  The kernel finds a number in its tables by the lowest 64 bits.  They should be
different for different sets, so they hold the XOR of the numbers of the edges in the set (`listed`, `asked`).

The result is `closes_of_lists`.
-/
namespace LerProof
open DecoderProof
open Graph

namespace Closings

/-! ## Sets of edges as numbers -/

/-- The bit of an edge.  Each edge has four bits from bit 64 on, and only the first of them is used. -/
noncomputable def bitOf (e : Nat) : Nat := Nat.shiftLeft 1 (Nat.add 64 (Nat.mul 4 e))

/-- What an edge adds to the number of a set in a list. -/
noncomputable def listed (e : Nat) : Nat := Nat.xor (bitOf e) e

/-- What an edge adds to the number of a set that is compared with those in a list. -/
noncomputable def asked (e : Nat) : Nat := Nat.xor (bitOf e) (Nat.shiftLeft e 32)

/-- The number of edges that two sets have in common.  Since `16 ^ e` is one more than a multiple of 15, the remainder
counts the bits, if there are fewer than 15 of them. -/
noncomputable def common (D A : Nat) : Nat := Nat.mod (Nat.land D A) 15

private theorem picked_iff {F : List Nat} {i : Nat} : picked F i = true ↔ i ∈ F := by simp [picked]

private theorem over_cons (e : Nat) (F : List Nat) (f : Nat → Nat) : xorOver (e :: F) f = f e ^^^ xorOver F f := rfl

private theorem xor_swap (a b c d : Nat) : (a ^^^ b) ^^^ (c ^^^ d) = (a ^^^ c) ^^^ (b ^^^ d) := by ac_rfl

private theorem xor_back (a b : Nat) : (a ^^^ b) ^^^ a = b := by
  rw [Nat.xor_comm a, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

/-- The bits from 64 on. -/
private theorem over_bits (F : List Nat) : xorOver F bitOf = flips (F.map fun e => 64 + 4 * e) := by
  induction F with
  | nil => rfl
  | cons e F ih => rw [over_cons, ih, List.map_cons, flips]; congr 1; exact Nat.one_shiftLeft _

/-- The other bits of a set in a list are below 32. -/
private theorem over_listed {F : List Nat} (small : ∀ e ∈ F, e < 2 ^ 32) :
    ∃ t < 2 ^ 32, xorOver F listed = xorOver F bitOf ^^^ t := by
  induction F with
  | nil => exact ⟨0, by decide, rfl⟩
  | cons e F ih =>
    rw [List.forall_mem_cons] at small
    obtain ⟨t, ht, h⟩ := ih small.2
    refine ⟨e ^^^ t, Nat.xor_lt_two_pow small.1 ht, ?_⟩
    rw [over_cons, over_cons, h, show listed e = bitOf e ^^^ e from rfl, xor_swap]

/-- The other bits of a set that is compared are from bit 32 on, and below 64. -/
private theorem over_asked {F : List Nat} (small : ∀ e ∈ F, e < 2 ^ 32) :
    ∃ t < 2 ^ 32, xorOver F asked = xorOver F bitOf ^^^ t <<< 32 := by
  induction F with
  | nil => exact ⟨0, by decide, rfl⟩
  | cons e F ih =>
    rw [List.forall_mem_cons] at small
    obtain ⟨t, ht, h⟩ := ih small.2
    refine ⟨e ^^^ t, Nat.xor_lt_two_pow small.1 ht, ?_⟩
    rw [over_cons, over_cons, h, show asked e = bitOf e ^^^ e <<< 32 from rfl, Nat.shiftLeft_xor_distrib, xor_swap]

private theorem nodup_bits {F : List Nat} (nodup : F.Nodup) : (F.map fun e => 64 + 4 * e).Nodup :=
  List.pairwise_map.2 (nodup.imp fun ne e => ne (by omega))

/-- The comparison counts the common edges. -/
private theorem common_eq {C A : List Nat} (hC : C.Nodup) (hA : A.Nodup) (smallC : ∀ e ∈ C, e < 2 ^ 32)
    (smallA : ∀ e ∈ A, e < 2 ^ 32) (few : C.length < 15) :
    common (xorOver C listed) (xorOver A asked) = (A.filter (picked C)).length := by
  obtain ⟨t, ht, eC⟩ := over_listed smallC
  obtain ⟨u, hu, eA⟩ := over_asked smallA
  have both : xorOver C listed &&& xorOver A asked = xorOver (A.filter (picked C)) bitOf := by
    rw [eC, eA, over_bits, over_bits, over_bits]
    apply Nat.eq_of_testBit_eq; intro i
    rw [Nat.testBit_and, Nat.testBit_xor, Nat.testBit_xor, testBit_flips (nodup_bits hC), testBit_flips (nodup_bits hA),
      testBit_flips (nodup_bits (hA.filter _)), Nat.testBit_shiftLeft]
    have ht (h : 32 ≤ i) : t.testBit i = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le ht (Nat.pow_le_pow_right Nat.two_pos h))
    have hu (h : 64 ≤ i) : u.testBit (i - 32) = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hu (Nat.pow_le_pow_right Nat.two_pos (by omega)))
    by_cases high : 64 ≤ i
    · rw [ht (by omega), hu high]
      simp only [Bool.xor_false, Bool.and_false]
      rw [Bool.eq_iff_iff, Bool.and_eq_true, decide_eq_true_iff, decide_eq_true_iff, decide_eq_true_iff]
      constructor
      · rintro ⟨hC, hA⟩
        obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hC
        obtain ⟨b, hb, e⟩ := List.mem_map.1 hA
        obtain rfl : b = a := by omega
        exact List.mem_map.2 ⟨b, List.mem_filter.2 ⟨hb, picked_iff.2 ha⟩, rfl⟩
      · intro h
        obtain ⟨a, ha, rfl⟩ := List.mem_map.1 h
        obtain ⟨hA, hC⟩ := List.mem_filter.1 ha
        exact ⟨List.mem_map.2 ⟨a, picked_iff.1 hC, rfl⟩, List.mem_map.2 ⟨a, hA, rfl⟩⟩
    · have none (F : List Nat) : decide (i ∈ F.map fun e => 64 + 4 * e) = false :=
        decide_eq_false fun h => by obtain ⟨e, _, rfl⟩ := List.mem_map.1 h; omega
      rw [none, none, none]
      by_cases low : 32 ≤ i
      · rw [ht low]; simp
      · simp [low]
  -- each common edge adds a number that is one more than a multiple of 15
  have sum (F : List Nat) : ((F.map fun e => 64 + 4 * e).map (2 ^ ·)).sum % 15 = F.length % 15 := by
    induction F with
    | nil => rfl
    | cons e F ih =>
      have one : 2 ^ (64 + 4 * e) % 15 = 1 := by
        rw [Nat.pow_add, Nat.pow_mul, Nat.mul_mod, Nat.pow_mod (2 ^ 4), show 2 ^ 4 % 15 = 1 from rfl, Nat.one_pow]
      simp only [List.map_cons, List.sum_cons, List.length_cons]
      omega
  have inside : ∀ i ∈ (A.filter (picked C)).map (fun e => 64 + 4 * e), i < 64 + 4 * 2 ^ 32 := fun i hi => by
    obtain ⟨e, he, rfl⟩ := List.mem_map.1 hi
    have := smallA e (List.mem_filter.1 he).1
    omega
  have le : (A.filter (picked C)).length ≤ C.length :=
    List.Nodup.length_le_of_subset (hA.filter _) fun e he => picked_iff.1 (List.mem_filter.1 he).2
  show (xorOver C listed &&& xorOver A asked) % 15 = _
  rw [both, over_bits, flips_sum (nodup_bits (hA.filter _)) inside, sum]
  omega

/-- The number `D` in a list stands for the set `z`, which has fewer than 15 edges. -/
def Stands (D : Nat) (z : Choice) : Prop :=
  ∃ C : List Nat, C.Nodup ∧ C.length < 15 ∧ (∀ e ∈ C, e < 2 ^ 32) ∧ z = picked C ∧ D = xorOver C listed

/-- Different sets have different numbers. -/
private theorem Stands.unique {D : Nat} {z z' : Choice} (h : Stands D z) (h' : Stands D z') : z = z' := by
  have bit {C : List Nat} (hC : C.Nodup) (small : ∀ e ∈ C, e < 2 ^ 32) (e : Nat) :
      (xorOver C listed).testBit (64 + 4 * e) = picked C e := by
    obtain ⟨t, ht, h⟩ := over_listed small
    rw [h, Nat.testBit_xor, over_bits, testBit_flips (nodup_bits hC),
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le ht (Nat.pow_le_pow_right Nat.two_pos (by omega))), Bool.xor_false,
      Bool.eq_iff_iff, decide_eq_true_iff, picked_iff, List.mem_map]
    exact ⟨fun ⟨a, ha, same⟩ => (by omega : a = e) ▸ ha, fun h => ⟨e, h, rfl⟩⟩
  obtain ⟨C, nodup, _, small, rfl, e⟩ := h
  obtain ⟨C', nodup', _, small', rfl, e'⟩ := h'
  exact funext fun i => by rw [← bit nodup small, ← bit nodup' small', ← e, ← e']

private theorem Stands.common {D : Nat} {z : Choice} (h : Stands D z) {A : List Nat} (hA : A.Nodup)
    (small : ∀ e ∈ A, e < 2 ^ 32) : common D (xorOver A asked) = (A.filter z).length := by
  obtain ⟨C, nodup, few, smallC, rfl, rfl⟩ := h
  exact common_eq nodup hA smallC small few

/-! ## Few cycles contain the same edges -/

/-- Go on with those sets of the list `S` that have at least `k` edges in common with `A`, and with their number. -/
noncomputable def near (k A : Nat) (S : List Nat) (go : List Nat → Nat → Bool) : Bool :=
  List.rec (fun kept n => go kept n) (fun D _ next kept n =>
    if! (Nat.ble k (common D A)) then next (D :: kept) (Nat.succ n) else next kept n) S [] 0

/-- Some set of the list `Ks`, whose sets have `g` edges, has more than half of its edges in `A`. -/
noncomputable def beaten (g : Nat) (Ks : List Nat) (A : Nat) : Bool :=
  List.rec false (fun K _ rest => if! (Nat.ble (Nat.succ g) (Nat.mul 2 (common K A))) then true else rest) Ks

/-- Go on with those sets of the list `S` that have at least `k` edges in common with `B`, unless there are at most `c`
of them, or the edges `A` are not tight. -/
noncomputable def step (g c : Nat) (Ks : List Nat) (k B A : Nat) (S : List Nat) (go : List Nat → Bool) : Bool :=
  near k B S fun S n => if! (Nat.ble n c) then true else if! (beaten g Ks A) then true else go S

/-- At most `c` sets of the list `S` contain the edges `A` and the same `k` edges of the list `es`, whose number is `B`,
if all these edges are tight.  The kernel decides for each edge of `es` in turn whether it is one of the `k` edges. -/
noncomputable def few (g c : Nat) (Ks es : List Nat) : Nat → Nat → Nat → List Nat → Bool :=
  List.rec (fun k B A S => step g c Ks k B A S fun _ => false)
    (fun e _ next k B A S => step g c Ks k B A S fun S => Nat.rec false (fun k _ => force (Nat.xor B (asked e)) fun B =>
      near 1 (asked e) S (fun S _ => force (Nat.xor A (asked e)) fun A => next k B A S)
        &&! next (Nat.succ k) B A S) k) es

/-- The two ways in which a test can succeed. -/
private theorem if_true {a b c : Bool} (h : (if! c then a else b) = true) :
    c = true ∧ a = true ∨ c = false ∧ b = true := by
  cases c
  · exact .inr ⟨rfl, h⟩
  · exact .inl ⟨rfl, h⟩

private theorem near_sound {k A : Nat} {S : List Nat} {go : List Nat → Nat → Bool} (h : near k A S go = true) :
    ∃ S', (∀ D ∈ S, k ≤ common D A → D ∈ S') ∧ go S' S'.length = true := by
  have (S : List Nat) : ∀ kept : List Nat, List.rec (motive := fun _ => List Nat → Nat → Bool) (fun kept n => go kept n)
      (fun D _ next kept n => if! (Nat.ble k (common D A)) then next (D :: kept) (Nat.succ n) else next kept n)
      S kept kept.length = true →
        ∃ S', (∀ D ∈ kept, D ∈ S') ∧ (∀ D ∈ S, k ≤ common D A → D ∈ S') ∧ go S' S'.length = true := by
    induction S with
    | nil => exact fun kept h => ⟨kept, fun _ h => h, by simp, h⟩
    | cons D S ih =>
      intro kept h
      rcases if_true h with ⟨_, h⟩ | ⟨far, h⟩
      · obtain ⟨S', old, new, ok⟩ := ih (D :: kept) h
        exact ⟨S', fun X hX => old X (by simp [hX]), List.forall_mem_cons.2 ⟨fun _ => old D (by simp), new⟩, ok⟩
      · obtain ⟨S', old, new, ok⟩ := ih kept h
        exact ⟨S', old, List.forall_mem_cons.2 ⟨fun le => absurd (Nat.ble_eq_true_of_le le) (by simp [far]), new⟩, ok⟩
  obtain ⟨S', _, all, ok⟩ := this S [] h
  exact ⟨S', all, ok⟩

/-- Different sets have different numbers, so a list that has the numbers of all sets is long enough. -/
private theorem length_le {𝓕 : List Choice} (distinct : 𝓕.Nodup) {S : List Nat} (all : ∀ z ∈ 𝓕, ∃ D ∈ S, Stands D z) :
    𝓕.length ≤ S.length := (partners (R := fun z D => Stands D z) (fun _ _ _ h h' => h.unique h') distinct all).1

/-- Both parts of a test have succeeded. -/
private theorem and_true {a b : Bool} (h : (a &&! b) = true) : a = true ∧ b = true := by
  cases a
  · cases h
  · exact ⟨rfl, h⟩

section
variable {G : Graph} {g c : Nat} {Ks : List Nat}
  (closed : ∀ K ∈ Ks, ∃ z, Stands K z ∧ (∀ i, z i = true → i < G.length) ∧ G.syndrome z = 0 ∧ G.size z = g)
include closed

/-- Parts of tight sets are not beaten. -/
private theorem not_beaten {T : List Nat} (nodup : T.Nodup) (small : ∀ e ∈ T, e < 2 ^ 32) {P : Choice}
    (tight : G.Tight P) (part : ∀ i ∈ T, P i = true) : beaten g Ks (xorOver T asked) = false := by
  induction Ks with
  | nil => rfl
  | cons K Ks ih =>
    rw [List.forall_mem_cons] at closed
    obtain ⟨⟨z, stands, inside, hz, size⟩, closed⟩ := closed
    cases test : beaten g (K :: Ks) (xorOver T asked) with
    | false => rfl
    | true =>
      rcases if_true test with ⟨more, _⟩ | ⟨_, rest⟩
      · have more : g + 1 ≤ 2 * common K (xorOver T asked) := Nat.le_of_ble_eq_true more
        rw [stands.common nodup small, ← size_picked (G := G) (nodup.filter z) fun i hi =>
          inside i (List.mem_filter.1 hi).2] at more
        have := tight z inside hz
        have := size_without G (x := fun i => z i && P i) (y := picked (T.filter z)) fun i hi => by
          obtain ⟨hi, hz⟩ := List.mem_filter.1 (picked_iff.1 hi)
          simp [hz, part i hi]
        omega
      · exact absurd ((ih closed).symm.trans rest) (by simp)

section
variable {T : List Nat} (nodupT : T.Nodup) (smallT : ∀ e ∈ T, e < 2 ^ 32) {P : Choice} (tight : G.Tight P)
  (part : ∀ i ∈ T, P i = true) {k : Nat} {es S Q : List Nat} (nodup : es.Nodup) (small : ∀ e ∈ es, e < 2 ^ 32)
  (nodupQ : Q.Nodup) (sub : ∀ i ∈ Q, i ∈ es ∧ P i = true) (len : Q.length = k) {𝓕 : List Choice} (distinct : 𝓕.Nodup)
  (all : ∀ z ∈ 𝓕, (∃ D ∈ S, Stands D z) ∧ ∀ i ∈ Q, z i = true)
include nodupT smallT tight part nodup small nodupQ sub len distinct all

/-- One step of the search.  No set of `𝓕` is lost. -/
private theorem step_sound {go : List Nat → Bool}
    (h : step g c Ks k (xorOver es asked) (xorOver T asked) S go = true) :
    𝓕.length ≤ c ∨ ∃ S', (∀ z ∈ 𝓕, (∃ D ∈ S', Stands D z) ∧ ∀ i ∈ Q, z i = true) ∧ go S' = true := by
  obtain ⟨S', kept, ok⟩ := near_sound h
  have all : ∀ z ∈ 𝓕, (∃ D ∈ S', Stands D z) ∧ ∀ i ∈ Q, z i = true := fun z hz => by
    obtain ⟨⟨D, hD, stands⟩, sub'⟩ := all z hz
    refine ⟨⟨D, kept D hD ?_, stands⟩, sub'⟩
    rw [stands.common nodup small, ← len]
    exact nodupQ.length_le_of_subset fun i hi => List.mem_filter.2 ⟨(sub i hi).1, sub' i hi⟩
  rcases if_true ok with ⟨few, _⟩ | ⟨_, ok⟩
  · exact .inl (Nat.le_trans (length_le distinct fun z hz => (all z hz).1) (Nat.le_of_ble_eq_true few))
  rcases if_true ok with ⟨bad, _⟩ | ⟨_, ok⟩
  · exact absurd ((not_beaten closed nodupT smallT tight part).symm.trans bad) (by simp)
  · exact .inr ⟨S', all, ok⟩

/-- **The search `few` is right.**  The sets in `𝓕` contain the edges `T`, and the same `k` edges `Q` of the list `es`,
and all these edges are tight.  Then there are at most `c` sets. -/
private theorem few_sound (new : ∀ e ∈ T, e ∉ es)
    (h : few g c Ks es k (xorOver es asked) (xorOver T asked) S = true) : 𝓕.length ≤ c := by
  induction es generalizing k T S Q with
  | nil =>
    obtain done | ⟨_, _, h⟩ := step_sound closed nodupT smallT tight part nodup small nodupQ sub len distinct all h
    · exact done
    · cases h
  | cons e es ih =>
    obtain done | ⟨S', all, h⟩ := step_sound closed nodupT smallT tight part nodup small nodupQ sub len distinct all h
    · exact done
    cases k with
    | zero => cases h
    | succ k =>
      obtain ⟨newE, nodup⟩ := List.nodup_cons.1 nodup
      obtain ⟨smallE, small⟩ := List.forall_mem_cons.1 small
      have h := (force_eq ..).symm.trans h
      rw [show Nat.xor (xorOver (e :: es) asked) (asked e) = xorOver es asked from xor_back ..] at h
      obtain ⟨with', without⟩ := and_true h
      by_cases he : e ∈ Q
      · obtain ⟨S'', kept, h⟩ := near_sound with'
        have h := (force_eq ..).symm.trans h
        rw [show Nat.xor (xorOver T asked) (asked e) = xorOver (e :: T) asked from Nat.xor_comm ..] at h
        refine ih (T := e :: T) (S := S'') (Q := Q.erase e) (List.nodup_cons.2 ⟨fun he => new e he (by simp), nodupT⟩)
          (List.forall_mem_cons.2 ⟨smallE, smallT⟩) (List.forall_mem_cons.2 ⟨(sub e he).2, part⟩) nodup small
          (nodupQ.erase e) (fun i hi => ?_) (by rw [List.length_erase_of_mem he, len]; rfl) (fun z hz => ?_)
          (List.forall_mem_cons.2 ⟨newE, fun i hi h => new i hi (by simp [h])⟩) h
        · obtain ⟨ne, hi⟩ := nodupQ.mem_erase_iff.1 hi
          exact ⟨(List.mem_cons.1 (sub i hi).1).resolve_left ne, (sub i hi).2⟩
        · obtain ⟨⟨D, hD, stands⟩, sub'⟩ := all z hz
          refine ⟨⟨D, kept D hD ?_, stands⟩, fun i hi => sub' i (List.mem_of_mem_erase hi)⟩
          rw [show asked e = xorOver [e] asked from (Nat.xor_zero _).symm,
            stands.common (by simp) (by simpa using smallE)]
          simp [sub' e he]
      · refine ih nodupT smallT part nodup small nodupQ (fun i hi => ⟨?_, (sub i hi).2⟩) len all
          (fun i hi h => new i hi (by simp [h])) without
        exact (List.mem_cons.1 (sub i hi).1).resolve_left fun e => he (e ▸ hi)

end

end

/-! ## The cycles through a start edge -/

/-- The list `Cs` has all irreducible cycles with `s` edges through `x`. -/
structure Row (G : Graph) (x s : Nat) (Cs : List (List Nat)) : Prop where
  right : ∀ C ∈ Cs, C.Nodup ∧ C.length = s ∧ x ∈ C ∧ G.Cycle (picked C)
  all : ∀ z, G.Cycle z → z x = true → G.size z = s → ∃ C ∈ Cs, z = picked C

/-- At most `c` irreducible cycles with `s` edges contain `x` and the same `k` other edges, if these edges are tight and
none of them has the property `avoid`. -/
def CapThrough (G : Graph) (avoid : Nat → Prop) (x s k c : Nat) : Prop :=
  ∀ Q : List Nat, (x :: Q).Nodup → Q.length = k → (∀ i ∈ Q, ¬ avoid i) → G.Tight (picked (x :: Q)) → ∀ 𝓕 : List Choice,
    𝓕.Nodup → (∀ D ∈ 𝓕, G.Cycle D ∧ G.size D = s ∧ ∀ i ∈ x :: Q, D i = true) → 𝓕.length ≤ c

/-- Go on with the edges of `C` that are not in the mask `out`, and with those in `kept`. -/
noncomputable def outside (out : Nat) (go : List Nat → Bool) (C : List Nat) : List Nat → Bool :=
  List.rec (fun kept => go kept) (fun e _ next kept =>
    if! (Nat.beq (Nat.land 1 (Nat.shiftRight out e)) 0) then next (e :: kept) else next kept) C

/-- At most `c` cycles of the list `Cs` contain `x` and the same `k` edges outside of the mask `out`, if all these edges
are tight.  For each cycle, the kernel looks for sets of `k` of its edges that many cycles in the list `seen` contain as
well.  These are the cycles before it. -/
noncomputable def capOk (g c : Nat) (Ks : List Nat) (x out k : Nat) (Cs : List (List Nat)) : List Nat → Bool :=
  List.rec (fun _ => true) (fun C _ next seen => force (xorOver C listed) fun D =>
    outside out (fun es => force (xorOver es asked) fun B => force (asked x) fun A =>
      few g c Ks es k B A (D :: seen)) C [] &&! next (D :: seen)) Cs

private theorem outside_eq (out : Nat) (go : List Nat → Bool) (C kept : List Nat) :
    outside out go C kept = go ((C.filter fun e => !out.testBit e).reverse ++ kept) := by
  induction C generalizing kept with
  | nil => rfl
  | cons e C ih =>
    have bit : Nat.beq (Nat.land 1 (Nat.shiftRight out e)) 0 = !out.testBit e := by
      rw [Bool.eq_iff_iff, Nat.beq_eq]; simp [Nat.testBit]
    show (if! (Nat.beq (Nat.land 1 (Nat.shiftRight out e)) 0) then outside out go C (e :: kept)
      else outside out go C kept : Bool) = _
    rw [bit, ih, ih]
    cases h : out.testBit e <;> simp [h]

/-- **The check `capOk` is right.** -/
private theorem capOk_sound {G : Graph} {g c x s out k : Nat} {avoid : Nat → Prop} {Ks : List Nat}
    {Cs : List (List Nat)}
    (closed : ∀ K ∈ Ks, ∃ z, Stands K z ∧ (∀ i, z i = true → i < G.length) ∧ G.syndrome z = 0 ∧ G.size z = g)
    (short : s < 15) (small : G.length ≤ 2 ^ 32) (hx : out.testBit x = true)
    (hout : ∀ i, out.testBit i = true → i = x ∨ avoid i) (row : Row G x s Cs) (h : capOk g c Ks x out k Cs [] = true) :
    CapThrough G avoid x s k c := by
  intro Q nodup len new tight 𝓕 distinct about
  have search {Cs : List (List Nat)} (right : ∀ C ∈ Cs, C.Nodup ∧ C.length = s ∧ x ∈ C ∧ G.Cycle (picked C))
      {seen : List Nat} (h : capOk g c Ks x out k Cs seen = true)
      (all : ∀ z ∈ 𝓕, (∃ D ∈ seen, Stands D z) ∨ ∃ C ∈ Cs, z = picked C)
      (some : ∃ z ∈ 𝓕, ∃ C ∈ Cs, z = picked C) : 𝓕.length ≤ c := by
    induction Cs generalizing seen with
    | nil => obtain ⟨_, _, _, hC, _⟩ := some; cases hC
    | cons C Cs ih =>
      have h : force (xorOver C listed) (fun D => outside out (fun es => force (xorOver es asked) fun B =>
        force (asked x) fun A => few g c Ks es k B A (D :: seen)) C []
          &&! capOk g c Ks x out k Cs (D :: seen)) = true := h
      rw [force_eq] at h
      obtain ⟨here, later⟩ := and_true h
      obtain ⟨⟨nodupC, lenC, _, cycle⟩, right⟩ := List.forall_mem_cons.1 right
      have smallC (e : Nat) (he : e ∈ C) : e < 2 ^ 32 := Nat.lt_of_lt_of_le (cycle.inside e (picked_iff.2 he)) small
      have all : ∀ z ∈ 𝓕, (∃ D ∈ xorOver C listed :: seen, Stands D z) ∨ ∃ C ∈ Cs, z = picked C := fun z hz => by
        rcases all z hz with ⟨D, hD, stands⟩ | ⟨C', hC, e⟩
        · exact .inl ⟨D, by simp [hD], stands⟩
        · rcases List.mem_cons.1 hC with rfl | hC
          · exact .inl ⟨_, by simp, C', nodupC, lenC ▸ short, smallC, e, rfl⟩
          · exact .inr ⟨C', hC, e⟩
      by_cases more : ∃ z ∈ 𝓕, ∃ C ∈ Cs, z = picked C
      · exact ih right later all more
      -- `C` is the last cycle of the list that is in the family
      obtain ⟨z, hz, C', hC, e⟩ := some
      obtain rfl : C' = C := (List.mem_cons.1 hC).resolve_right fun hC => more ⟨z, hz, C', hC, e⟩
      have inC (i : Nat) (hi : i ∈ x :: Q) : i ∈ C' := picked_iff.1 (e ▸ (about z hz).2.2 i hi)
      rw [outside_eq, List.append_nil, force_eq, force_eq,
        show asked x = xorOver [x] asked from (Nat.xor_zero _).symm] at here
      obtain ⟨newQ, nodup⟩ := List.nodup_cons.1 nodup
      refine few_sound closed (T := [x]) (by simp) (by simpa using smallC x (inC x (by simp))) tight (by simp [picked])
        ((List.reverse_perm _).nodup_iff.2 (nodupC.filter _))
        (fun e he => smallC e (List.mem_filter.1 (List.mem_reverse.1 he)).1) nodup
        (fun i hi => ⟨?_, picked_iff.2 (by simp [hi])⟩) len distinct
        (fun z hz => ⟨(all z hz).resolve_right fun ⟨C, hC, e⟩ => more ⟨z, hz, C, hC, e⟩, fun i hi =>
          (about z hz).2.2 i (by simp [hi])⟩) (by simp [hx]) here
      refine List.mem_reverse.2 (List.mem_filter.2 ⟨inC i (by simp [hi]), ?_⟩)
      cases bit : out.testBit i
      · rfl
      · exact ((hout i bit).elim (fun e => newQ (e ▸ hi)) (new i hi)).elim
  by_cases none : 𝓕 = []
  · simp [none]
  obtain ⟨z, hz⟩ := List.exists_mem_of_ne_nil 𝓕 none
  have all : ∀ z ∈ 𝓕, ∃ C ∈ Cs, z = picked C := fun z hz =>
    row.all z (about z hz).1 ((about z hz).2.2 x (by simp)) (about z hz).2.1
  exact search row.right h (fun z hz => .inr (all z hz)) ⟨z, hz, all z hz⟩

/-! ## The lists are complete -/

/-- The edges in `C` are in ascending order and less than `n`, and there are `s` of them. -/
noncomputable def sortedOk (n s : Nat) (C : List Nat) : Nat → Nat → Bool :=
  List.rec (fun low len => Nat.ble low n &&! Nat.beq len s)
    (fun e _ next low len => Nat.ble low e &&! next (Nat.succ e) (Nat.succ len)) C

/-- The list `C` has `s` different edges.  They flip no detector, and `x` is one of them.  The table `mark` says what
each edge flips. -/
noncomputable def cycleOk (mark : Nat → Nat) (m n s x : Nat) (C : List Nat) : Bool :=
  sortedOk n s C 0 0 &&! Nat.beq (Nat.mod (xorOver C mark) (Nat.pow 2 m)) 0
    &&! Nat.beq (common (listed x) (xorOver C asked)) 1

/-- The list `Cs` has `N` different sets of this kind, in the order of their numbers. -/
noncomputable def rowOk (mark : Nat → Nat) (m n s x N : Nat) (Cs : List (List Nat)) : Nat → Nat → Bool :=
  List.rec (fun _ len => Nat.beq len N) (fun C _ next low len => cycleOk mark m n s x C &&!
    force (xorOver C listed) fun D => Nat.ble low D &&! next (Nat.succ D) (Nat.succ len)) Cs

private theorem sortedOk_sound {n s : Nat} {C : List Nat} {low len : Nat} (h : sortedOk n s C low len = true) :
    low ≤ n ∧ C.Pairwise (· < ·) ∧ (∀ e ∈ C, low ≤ e ∧ e < n) ∧ len + C.length = s := by
  induction C generalizing low len with
  | nil =>
    obtain ⟨le, eq⟩ := and_true h
    exact ⟨Nat.le_of_ble_eq_true le, .nil, by simp, Nat.eq_of_beq_eq_true eq⟩
  | cons e C ih =>
    obtain ⟨le, rest⟩ := and_true h
    have le := Nat.le_of_ble_eq_true le
    obtain ⟨le', sorted, inside, len⟩ := ih rest
    have le' : e + 1 ≤ n := le'
    refine ⟨by omega, List.pairwise_cons.2 ⟨fun a ha => (inside a ha).1, sorted⟩,
      List.forall_mem_cons.2 ⟨by omega, fun a ha => ?_⟩, by rw [List.length_cons]; omega⟩
    have : e + 1 ≤ a := (inside a ha).1
    have := (inside a ha).2
    omega

/-- The number of a set does not depend on the order of its edges. -/
private theorem over_perm {F F' : List Nat} (h : F.Perm F') (f : Nat → Nat) : xorOver F f = xorOver F' f := by
  induction h with
  | nil => rfl
  | cons a _ ih => rw [over_cons, over_cons, ih]
  | swap a b l => rw [over_cons, over_cons, over_cons, over_cons]; ac_rfl
  | trans _ _ h₁ h₂ => exact h₁.trans h₂

/-- Counting the members of a list with and without the property `q`. -/
private theorem length_split {α : Type} (l : List α) (p q : α → Bool) :
    (l.filter p).length = (l.filter fun a => p a && !q a).length + (l.filter fun a => p a && q a).length := by
  induction l with
  | nil => rfl
  | cons a l ih => cases hp : p a <;> cases hq : q a <;> simp [hp, hq, ih] <;> omega

private theorem rowOk_sound {mark : Nat → Nat} {m n s x N : Nat} {Cs : List (List Nat)} {low len : Nat}
    (h : rowOk mark m n s x N Cs low len = true) : (∀ C ∈ Cs, cycleOk mark m n s x C = true) ∧
      (∀ C ∈ Cs, low ≤ xorOver C listed) ∧ Cs.Pairwise (fun C C' => xorOver C listed < xorOver C' listed) ∧
        len + Cs.length = N := by
  induction Cs generalizing low len with
  | nil => exact ⟨by simp, by simp, .nil, Nat.eq_of_beq_eq_true h⟩
  | cons C Cs ih =>
    obtain ⟨cycle, h⟩ := and_true h
    have h := (force_eq ..).symm.trans h
    obtain ⟨le, rest⟩ := and_true h
    have le := Nat.le_of_ble_eq_true le
    obtain ⟨cycles, above, sorted, len⟩ := ih rest
    refine ⟨List.forall_mem_cons.2 ⟨cycle, cycles⟩, List.forall_mem_cons.2 ⟨le, fun C' hC => ?_⟩,
      List.pairwise_cons.2 ⟨above, sorted⟩, by rw [List.length_cons]; omega⟩
    exact Nat.le_trans le (Nat.le_of_succ_le (above C' hC))

/-- **The check `rowOk` is right.**  The search from the start edge has found as many cycles with `s` edges as the list
has, and so the list has all of them. -/
private theorem row_of_ok {X : Forest.Layout} {G : Graph} {mark : Nat → Nat} {m n g s x v : Nat} {Cs : List (List Nat)}
    (girth : ∀ z, G.Cycle z → g ≤ G.size z) (found : Cluster.Found X G x v)
    (marks : Symmetry.eachOk (Symmetry.markOk mark m) n G 0 = true) (hx : x < G.length) (le : s ≤ X.W) (few : s < 2 * g)
    (small : G.length ≤ 2 ^ 32)
    (h : rowOk mark m n s x (Forest.digit v s + Forest.digit v (2 * X.W + 2 + s)) Cs 0 0 = true) : Row G x s Cs := by
  obtain ⟨ok, _, sorted, count⟩ := rowOk_sound h
  have right : ∀ C ∈ Cs, C.Nodup ∧ C.length = s ∧ x ∈ C ∧ G.Cycle (picked C) := fun C hC => by
    obtain ⟨sorted, h⟩ := and_true (ok C hC)
    obtain ⟨closed, one⟩ := and_true h
    obtain ⟨_, sorted, inside, len⟩ := sortedOk_sound sorted
    have nodup : C.Nodup := sorted.imp Nat.ne_of_lt
    have len : C.length = s := by omega
    have inside (i : Nat) (hi : i ∈ C) : i < G.length := Symmetry.length_of_each marks ▸ (inside i hi).2
    have hxC : x ∈ C := by
      have one := Nat.eq_of_beq_eq_true one
      rw [show listed x = xorOver [x] listed from (Nat.xor_zero _).symm, common_eq (by simp) nodup
        (by simpa using Nat.lt_of_lt_of_le hx small) (fun i hi => Nat.lt_of_lt_of_le (inside i hi) small)
        (by simp)] at one
      obtain ⟨i, hi⟩ := List.exists_mem_of_length_pos (Nat.lt_of_lt_of_eq Nat.one_pos one.symm)
      obtain ⟨inC, e⟩ := List.mem_filter.1 hi
      exact (by simpa [picked] using e : i = x) ▸ inC
    refine ⟨nodup, len, hxC, cycle_of_few girth (fun i hi => inside i (picked_iff.1 hi))
      ((Symmetry.syndrome_of_marks marks nodup inside).trans (Nat.eq_of_beq_eq_true closed)) (fun e => ?_)
      (by rw [size_picked nodup inside, len]; exact few)⟩
    exact absurd (congrFun e x) (by simp [picked_iff.2 hxC, quiet])
  refine ⟨right, fun z hz hzx size => ?_⟩
  obtain ⟨k, hk, found, stops, ex, value, few⟩ := found
  obtain ⟨cycles, _, others⟩ := Forest.digits ex value (by omega)
  have search {z : Choice} (hz : G.Cycle z) (hzx : z x = true) (size : G.size z = s) :
      ∃ F ∈ found.filter (·.length == s), z = picked F := by
    rcases ex.all z hz ⟨by simpa using hzx, fun i hi => by have := hz.inside i hi; simp [this]; omega⟩ with
      ⟨F, hF, e⟩ | ⟨large, _⟩
    · refine ⟨F, List.mem_filter.2 ⟨hF, ?_⟩, e⟩
      rw [← size, e, size_picked (ex.found_ok F hF).1 fun i hi => hz.inside i (e ▸ picked_iff.2 hi)]; simp
    · omega
  have total : (found.filter (·.length == s)).length = Forest.digit v s + Forest.digit v (2 * X.W + 2 + s) := by
    rw [cycles s le, others s le]; exact length_split found _ fun F => G.observables (picked F) == 0
  have different : (Cs.map picked).Nodup := by
    refine List.pairwise_map.2 (sorted.imp_of_mem fun {C C'} hC hC' lt e => Nat.lt_irrefl (xorOver C listed) ?_)
    have same : C.Perm C' := (List.perm_ext_iff_of_nodup (right C hC).1 (right C' hC').1).2 fun i => by
      rw [← picked_iff, e, picked_iff]
    rwa [← over_perm same] at lt
  have all := (partners (R := fun z F => z = picked F) (fun _ _ _ h h' => h.trans h'.symm) different fun y hy => by
    obtain ⟨C, hC, rfl⟩ := List.mem_map.1 hy
    obtain ⟨nodup, len, hxC, cycle⟩ := right C hC
    exact search cycle (picked_iff.2 hxC)
      ((size_picked nodup fun i hi => cycle.inside i (picked_iff.2 hi)).trans len)).2
    (by rw [total, List.length_map]; omega)
  obtain ⟨F, hF, e⟩ := search hz hzx size
  obtain ⟨y, hy, e'⟩ := all.1 F hF
  obtain ⟨C, hC, rfl⟩ := List.mem_map.1 hy
  exact ⟨C, hC, e.trans e'.symm⟩

/-! ## All edges -/

/-- Go on with the numbers of the sets in the list, and with those in `kept`. -/
noncomputable def numbers (go : List Nat → Bool) (Cs : List (List Nat)) : List Nat → Bool :=
  List.rec (fun kept => go kept) (fun C _ next kept => force (xorOver C listed) fun D => next (D :: kept)) Cs

/-- The numbers `cap 1`, …, `cap L` are bounds, where `cap (k + 1)` is for the cycles that contain the start edge and
the same `k` other edges.  There are `N` cycles.  A number needs a check only if it is smaller than the one before. -/
noncomputable def capsOk (cap : Nat → Nat) (check : Nat → Nat → Bool) (N L : Nat) : Bool :=
  Nat.rec true (fun k rest => force (cap (Nat.succ k)) (fun c =>
    if! (Nat.ble (Nat.rec N (fun k _ => cap (Nat.succ k)) k) c) then true else check c k) &&! rest) L

/-- The start edge `x`, and all edges that the start edges in the list reach. -/
noncomputable def outOf (x : Nat) (avoid : List Orbits.Start) : Nat :=
  List.rec (Nat.shiftLeft 1 x) (fun t _ rest => Nat.lor (Orbits.Start.reach t) rest) avoid

/-- **The check for one start edge and one size.**  The list `Cs` has all cycles with `s` edges through the start edge
`t`, and `cap s` is right for those sets that contain `t` and no edge that a start edge in `avoid` reaches.  The list
`Kl` has the cycles with `g` edges. -/
noncomputable def listOk (mark : Nat → Nat) (W m n g L : Nat) (cap : Nat → Nat → Nat) (avoid : List Orbits.Start)
    (t : Orbits.Start) (s : Nat) (Kl Cs : List (List Nat)) : Bool :=
  Orbits.Start.rec (fun x _ _ v => force (Nat.add (Forest.digit v s) (Forest.digit v (2 * W + 2 + s))) fun N =>
    force (outOf x avoid) fun out => rowOk mark m n s x N Cs 0 0 &&!
      numbers (fun Ks => capsOk (cap s) (fun c k => capOk g c Ks x out k Cs []) N L) Kl []) t

private theorem numbers_eq (go : List Nat → Bool) (Cs : List (List Nat)) (kept : List Nat) :
    numbers go Cs kept = go ((Cs.map (xorOver · listed)).reverse ++ kept) := by
  induction Cs generalizing kept with
  | nil => rfl
  | cons C Cs ih =>
    exact (force_eq _ fun D => numbers go Cs (D :: kept)).trans ((ih _).trans (by simp))

section
variable {G : Graph} {avoid : Nat → Prop} {x s k c : Nat}

private theorem CapThrough.weaken (h : CapThrough G avoid x s k c) {c' : Nat} (le : c ≤ c') :
    CapThrough G avoid x s k c' :=
  fun Q nodup len new tight 𝓕 distinct all => Nat.le_trans (h Q nodup len new tight 𝓕 distinct all) le

/-- Fewer cycles contain more edges. -/
private theorem CapThrough.more (h : CapThrough G avoid x s k c) : CapThrough G avoid x s (k + 1) c := by
  intro Q nodup len new tight 𝓕 distinct all
  match Q with
  | q :: Q =>
    have sub : (x :: Q).Sublist (x :: q :: Q) := (List.sublist_cons_self q Q).cons_cons x
    exact h Q (nodup.sublist sub) (by simpa using len) (fun i hi => new i (by simp [hi]))
      (tight.mono fun i hi => picked_iff.2 (sub.subset (picked_iff.1 hi))) 𝓕 distinct
      fun D hD => ⟨(all D hD).1, (all D hD).2.1, fun i hi => (all D hD).2.2 i (sub.subset hi)⟩

private theorem caps_of_ok {cap : Nat → Nat} {check : Nat → Nat → Bool} {N L : Nat} (first : CapThrough G avoid x s 0 N)
    (right : ∀ c k, check c k = true → CapThrough G avoid x s k c) (h : capsOk cap check N L = true) :
    ∀ k < L, CapThrough G avoid x s k (cap (k + 1)) := by
  induction L with
  | zero => simp
  | succ L ih =>
    obtain ⟨last, rest⟩ := and_true h
    intro k hk
    rcases Nat.lt_succ_iff_lt_or_eq.1 hk with hk | rfl
    · exact ih rest k hk
    · rcases if_true ((force_eq ..).symm.trans last) with ⟨le, _⟩ | ⟨_, ok⟩
      · have le := Nat.le_of_ble_eq_true le
        cases k with
        | zero => exact first.weaken le
        | succ k => exact (ih rest k (Nat.lt_succ_self k)).more.weaken le
      · exact right _ _ ok

end

/-- Some symmetry takes the start edge `t` to the edge `i`. -/
def Reached (G : Graph) (m : Nat) (t : Orbits.Start) (i : Nat) : Prop := ∃ σ, Symmetry G m σ ∧ σ t.edge = i

private theorem outOf_bits (x : Nat) (avoid : List Orbits.Start) : (outOf x avoid).testBit x = true ∧
    ∀ i, (outOf x avoid).testBit i = true → i = x ∨ ∃ t ∈ avoid, t.reach.testBit i = true := by
  induction avoid with
  | nil =>
    have (i : Nat) : (outOf x []).testBit i = decide (x = i) := by
      rw [show outOf x [] = 2 ^ x from Nat.one_shiftLeft x, Nat.testBit_two_pow]
    exact ⟨by simp [this], fun i hi => .inl (by simpa [this, eq_comm] using hi)⟩
  | cons t avoid ih =>
    have (i : Nat) : (outOf x (t :: avoid)).testBit i = (t.reach.testBit i || (outOf x avoid).testBit i) :=
      Nat.testBit_or ..
    refine ⟨by simp [this, ih.1], fun i hi => ?_⟩
    rcases Bool.or_eq_true_iff.1 ((this i).symm.trans hi) with hi | hi
    · exact .inr ⟨t, by simp, hi⟩
    · exact (ih.2 i hi).imp id fun ⟨t', ht, hi⟩ => ⟨t', by simp [ht], hi⟩

/-- The two parts of the check. -/
private theorem listOk_parts {mark : Nat → Nat} {W m n g L s : Nat} {cap : Nat → Nat → Nat} {avoid : List Orbits.Start}
    {t : Orbits.Start} {Kl Cs : List (List Nat)} (h : listOk mark W m n g L cap avoid t s Kl Cs = true) :
    let N := Forest.digit t.value s + Forest.digit t.value (2 * W + 2 + s)
    let Ks := (Kl.map (xorOver · listed)).reverse
    rowOk mark m n s t.edge N Cs 0 0 = true ∧
      capsOk (cap s) (fun c k => capOk g c Ks t.edge (outOf t.edge avoid) k Cs []) N L = true := by
  unfold listOk at h
  dsimp only at h
  rw [force_eq, force_eq, numbers_eq, List.append_nil] at h
  exact and_true h

/-- **The check `listOk` is right.** -/
private theorem listOk_sound {X : Forest.Layout} {G : Graph} {mark : Nat → Nat} {m n g L M : Nat}
    {cap : Nat → Nat → Nat} {avoid : List Orbits.Start} {t : Orbits.Start} {cyc : Nat → List (List Nat)}
    (girth : ∀ z, G.Cycle z → g ≤ G.size z)
    (marks : Symmetry.eachOk (Symmetry.markOk mark m) n G 0 = true) (found : Cluster.Found X G t.edge t.value)
    (inside : t.edge < G.length) (le : M ≤ X.W) (few : M < 2 * g) (short : M < 15) (small : G.length ≤ 2 ^ 32)
    (images : ∀ t' ∈ avoid, ∀ i, t'.reach.testBit i = true → Reached G m t' i)
    (h : ∀ s, g ≤ s → s < M + 1 → listOk mark X.W m n g L cap avoid t s (cyc g) (cyc s) = true) {s : Nat} (hg : g ≤ s)
    (hs : s ≤ M) : ∀ k < L, CapThrough G (fun i => ∃ t' ∈ avoid, Reached G m t' i) t.edge s k (cap s (k + 1)) := by
  have rows (s : Nat) (hg : g ≤ s) (hs : s ≤ M) : Row G t.edge s (cyc s) :=
    row_of_ok girth found marks inside (by omega) (by omega) small (listOk_parts (h s hg (by omega))).1
  have first := rows g (Nat.le_refl g) (by omega)
  have stands (C : List Nat) (hC : C ∈ cyc g) : Stands (xorOver C listed) (picked C) := by
    obtain ⟨nodup, len, _, cycle⟩ := first.right C hC
    exact ⟨C, nodup, by omega, fun e he => Nat.lt_of_lt_of_le (cycle.inside e (picked_iff.2 he)) small, rfl, rfl⟩
  obtain ⟨ok, caps⟩ := listOk_parts (h s hg (by omega))
  have row := rows s hg hs
  have closed : ∀ K ∈ ((cyc g).map (xorOver · listed)).reverse, ∃ z, Stands K z ∧ (∀ i, z i = true → i < G.length) ∧
      G.syndrome z = 0 ∧ G.size z = g := fun K hK => by
    obtain ⟨C, hC, rfl⟩ := List.mem_map.1 (List.mem_reverse.1 hK)
    obtain ⟨nodup, len, _, cycle⟩ := first.right C hC
    exact ⟨_, stands C hC, cycle.inside, cycle.closed,
      (size_picked nodup fun i hi => cycle.inside i (picked_iff.2 hi)).trans len⟩
  obtain ⟨own, other⟩ := outOf_bits t.edge avoid
  refine caps_of_ok (fun Q _ _ _ _ 𝓕 distinct all => ?_) (fun c k => capOk_sound closed (by omega) small own
    (fun i hi => (other i hi).imp id fun ⟨t', ht, hi⟩ => ⟨t', ht, images t' ht i hi⟩) row) caps
  -- all cycles are in the list
  have count := (rowOk_sound ok).2.2.2
  rw [Nat.zero_add] at count
  rw [← count, ← List.length_map (f := picked)]
  exact distinct.length_le_of_subset fun z hz => by
    obtain ⟨C, hC, rfl⟩ := row.all z (all z hz).1 ((all z hz).2.2 _ (by simp)) (all z hz).2.1
    exact List.mem_map_of_mem hC

/-- The property `p` holds for each start edge in the second list, where it may depend on the start edges before it. -/
inductive Each (p : List Orbits.Start → Orbits.Start → Prop) : List Orbits.Start → List Orbits.Start → Prop where
  | nil {avoid : List Orbits.Start} : Each p avoid []
  | cons {avoid starts : List Orbits.Start} {t : Orbits.Start} (here : p avoid t) (rest : Each p (t :: avoid) starts) :
      Each p avoid (t :: starts)

section
variable {G : Graph} {m s k c : Nat} (small : ∀ j, G.detsAt j < 2 ^ m) {P : List Nat} (nodup : P.Nodup)
  (len : P.length = k + 1) (tight : G.Tight (picked P)) {𝓕 : List Choice} (distinct : 𝓕.Nodup)
  (all : ∀ D ∈ 𝓕, G.Cycle D ∧ G.size D = s ∧ ∀ i ∈ P, D i = true)
include small nodup len tight distinct all

/-- A symmetry takes the bound from the start edge to all edges that it reaches. -/
private theorem CapThrough.move {avoid : Nat → Prop} {x : Nat} (h : CapThrough G avoid x s k c) (hx : x < G.length)
    {σ : Nat → Nat} (hσ : Symmetry G m σ) (stable : ∀ i, avoid i → avoid (σ i)) (hP : σ x ∈ P)
    (new : ∀ i ∈ P, ¬ avoid i) : 𝓕.length ≤ c := by
  by_cases none : 𝓕 = []
  · simp [none]
  obtain ⟨D, hD⟩ := List.exists_mem_of_ne_nil 𝓕 none
  have inside (i : Nat) (hi : i ∈ P) : i < G.length := (all D hD).1.inside i ((all D hD).2.2 i hi)
  obtain ⟨τ, hτ, both⟩ := hσ.inverse small
  have perm : (σ x :: P.erase (σ x)).Perm P := (List.perm_cons_erase hP).symm
  have e : x :: (P.erase (σ x)).map τ = (σ x :: P.erase (σ x)).map τ := by rw [List.map_cons, (both x hx).1]
  have mem {j : Nat} (hj : j ∈ x :: (P.erase (σ x)).map τ) : σ j ∈ P ∧ ∃ i ∈ P, τ i = j := by
    rw [e] at hj
    obtain ⟨i, hi, rfl⟩ := List.mem_map.1 hj
    have hi := perm.subset hi
    exact ⟨(both i (inside i hi)).2.symm ▸ hi, i, hi, rfl⟩
  have := h ((P.erase (σ x)).map τ) (e ▸ hτ.nodup_map (perm.nodup_iff.2 nodup) fun i hi => inside i (perm.subset hi))
    (by rw [List.length_map, List.length_erase_of_mem hP, len]; rfl)
    (fun j hj out => new _ (mem (List.mem_cons_of_mem x hj)).1 (stable j out)) (fun K insideK closed => ?_)
    (𝓕.map (G.moved τ)) (List.pairwise_map.2 (distinct.imp_of_mem fun {a b} ha hb ne e => ne ?_)) fun D' hD' => ?_
  · rw [← moved_back hτ (fun i hi => (both i hi).2) (all a ha).1.inside, e,
      moved_back hτ (fun i hi => (both i hi).2) (all b hb).1.inside]
  · have := tight (G.moved σ K) (moved_inside hσ) (hσ.syndrome_moved insideK closed)
    rw [hσ.size_moved] at this
    have part := size_without G (x := fun i => G.moved σ K i && picked P i)
      (y := G.moved σ fun i => K i && picked (x :: (P.erase (σ x)).map τ) i) fun i hi => by
        obtain ⟨j, hj, both, rfl⟩ := moved_iff.1 hi
        obtain ⟨hK, hP⟩ := Bool.and_eq_true_iff.1 both
        exact Bool.and_eq_true_iff.2 ⟨moved_iff.2 ⟨j, hj, hK, rfl⟩, picked_iff.2 (mem (picked_iff.1 hP)).1⟩
    rw [hσ.size_moved] at part
    omega
  · obtain ⟨D, hD, rfl⟩ := List.mem_map.1 hD'
    obtain ⟨cycle, size, sub⟩ := all D hD
    refine ⟨cycle.move hτ small, (hτ.size_moved D).trans size, fun j hj => ?_⟩
    obtain ⟨_, i, hi, rfl⟩ := mem hj
    exact moved_iff.2 ⟨i, inside i hi, sub i hi, rfl⟩
  · simpa using this

end

/-- What the certificate has for the start edge `t`: a list of all cycles through `t` for each size from `g` to `M`. -/
def HasLists (mark : Nat → Nat) (W m n g L : Nat) (cap : Nat → Nat → Nat) (M : Nat) (avoid : List Orbits.Start)
    (t : Orbits.Start) : Prop :=
  ∃ cyc : Nat → List (List Nat), All (fun s => listOk mark W m n g L cap avoid t s (cyc g) (cyc s) = true) g (M + 1)

/-- The lists, given as a function. -/
theorem HasLists.of_all {mark : Nat → Nat} {W m n g L : Nat} {cap : Nat → Nat → Nat} {M : Nat}
    {avoid : List Orbits.Start} {t : Orbits.Start} (cyc : Nat → List (List Nat))
    (h : All (fun s => listOk mark W m n g L cap avoid t s (cyc g) (cyc s) = true) g (M + 1)) :
    HasLists mark W m n g L cap M avoid t := ⟨cyc, h⟩

/-- The numbers are right for all sets of edges that some start edge reaches. -/
private theorem cap_of_lists {X : Forest.Layout} {G : Graph} {mark : Nat → Nat} {m n g L M s k : Nat}
    {cap : Nat → Nat → Nat} {avoid starts : List Orbits.Start} (reach32 : ∀ j, G.detsAt j < 2 ^ m)
    (girth : ∀ z, G.Cycle z → g ≤ G.size z)
    (marks : Symmetry.eachOk (Symmetry.markOk mark m) n G 0 = true) (le : M ≤ X.W) (few : M < 2 * g) (short : M < 15)
    (small : G.length ≤ 2 ^ 32) (lists : Each (HasLists mark X.W m n g L cap M) avoid starts)
    (found : ∀ t ∈ starts, Cluster.Found X G t.edge t.value)
    (right : ∀ t ∈ starts, t.edge < G.length ∧ ∀ i, t.reach.testBit i = true → Reached G m t i)
    (images : ∀ t ∈ avoid, ∀ i, t.reach.testBit i = true → Reached G m t i) (hg : g ≤ s) (hs : s ≤ M) (hk : k < L)
    {P : List Nat} (nodup : P.Nodup) (len : P.length = k + 1) (tight : G.Tight (picked P)) {𝓕 : List Choice}
    (distinct : 𝓕.Nodup) (all : ∀ D ∈ 𝓕, G.Cycle D ∧ G.size D = s ∧ ∀ i ∈ P, D i = true)
    (new : ∀ i ∈ P, ∀ t ∈ avoid, ¬ Reached G m t i) (some : ∃ i ∈ P, ∃ t ∈ starts, Reached G m t i) :
    𝓕.length ≤ cap s (k + 1) := by
  induction lists with
  | nil => obtain ⟨_, _, _, ht, _⟩ := some; cases ht
  | @cons avoid starts t here rest ih =>
    obtain ⟨foundT, found⟩ := List.forall_mem_cons.1 found
    obtain ⟨⟨insideT, imagesT⟩, right⟩ := List.forall_mem_cons.1 right
    by_cases near : ∃ i ∈ P, Reached G m t i
    · obtain ⟨_, hi, σ, hσ, rfl⟩ := near
      obtain ⟨cyc, h⟩ := here
      exact (listOk_sound girth marks foundT insideT le few short small images h.get hg hs k hk).move reach32 nodup len
        tight distinct all insideT hσ (fun i ⟨t', ht, τ, hτ, e⟩ => ⟨t', ht, _, hσ.comp reach32 hτ, congrArg σ e⟩) hi
        fun i hi ⟨t', ht, r⟩ => new i hi t' ht r
    · refine ih found right (List.forall_mem_cons.2 ⟨imagesT, images⟩) (fun i hi t' ht r => ?_) ?_
      · rcases List.mem_cons.1 ht with rfl | ht
        · exact near ⟨i, hi, r⟩
        · exact new i hi t' ht r
      · obtain ⟨i, hi, t', ht, r⟩ := some
        rcases List.mem_cons.1 ht with rfl | ht
        · exact absurd ⟨i, hi, r⟩ near
        · exact ⟨i, hi, t', ht, r⟩

/-! ## The result -/

/-- The bound for cycles with `s` edges that contain the same `j` edges, from the table `T`.  It has `L` digits for each
size, and the smallest cycles have `g` edges. -/
def capAt (g L T s j : Nat) : Nat := if s < g then 0 else Forest.digit T ((s - g) * L + (j - 1))

/-- The digit `l` of `B` is a bound for each `l ≤ L`, if the numbers in `T` are right and no detector has more than
`d + 1` edges.  The other conditions are for the lists, which have the cycles with at most `M` edges: closed sets of
this size must be irreducible, the search must have found all of them, and no larger ones are needed. -/
def waysOk (W n d g L M T B : Nat) : Bool :=
  decide (0 < g ∧ g ≤ W + 1 ∧ L ≤ g ∧ M ≤ W ∧ M < 2 * g ∧ M < 15 ∧ (2 * L ≤ M ∨ 2 * g = M + 1) ∧ n ≤ 2 ^ 32) &&
    (List.range (L + 1)).all fun l =>
      decide ((if l < g then least (capAt g L T) l else d * least (capAt g L T) (l - 1)) ≤ Forest.digit B l) &&
        (List.range l).all fun h => decide (waysFrom (capAt g L T) l h ≤ Forest.digit B l)

/-- **Few ways to close a cycle, from lists of small cycles.**  This is what `Cluster.atMost_of_searches` needs. -/
theorem closes_of_lists {X : Forest.Layout} {G extra : Graph} {mark : Nat → Nat} {m n d g L M T B : Nat}
    {starts : List Orbits.Start} (orbits : Orbits G extra m starts)
    (searches : Cluster.Searches X (G ++ extra) g starts)
    (marks : Symmetry.eachOk (Symmetry.markOk mark m) n (G ++ extra) 0 = true)
    (degree : ∀ c, (tot (G ++ extra).length fun j => (((G ++ extra).detsAt j).testBit c).toNat) ≤ d + 1)
    (lists : Each (HasLists mark X.W m n g L (capAt g L T) M) [] starts) (ok : waysOk X.W n d g L M T B = true) :
    ∀ l ≤ L, (G ++ extra).Closes l (Forest.digit B l) := by
  simp only [waysOk, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range] at ok
  obtain ⟨⟨pos, hg, twice, le, few, short, enough, small⟩, ok⟩ := ok
  have girth := Cluster.girth_of_searches orbits searches hg
  intro l hl
  obtain ⟨equal, fewer⟩ := ok l (Nat.lt_succ_of_le hl)
  refine Closes.of_caps (c := capAt g L T) girth degree pos (Nat.le_trans hl twice)
    (fun s hs hs' j hj hjl P nodup len tight 𝓕 distinct all => ?_) fewer equal
  by_cases none : 𝓕 = []
  · simp [none]
  obtain ⟨D, hD⟩ := List.exists_mem_of_ne_nil 𝓕 none
  have hgs : g ≤ s := (all D hD).2.1 ▸ girth D (all D hD).1
  obtain ⟨k, rfl⟩ : ∃ k, j = k + 1 := ⟨j - 1, by omega⟩
  obtain ⟨i, hi⟩ := List.exists_mem_of_length_pos (Nat.lt_of_lt_of_eq (Nat.succ_pos k) len.symm)
  obtain ⟨t, ht, reach⟩ := orbits.cover i ((all D hD).1.inside i ((all D hD).2.2 i hi))
  exact cap_of_lists orbits.small girth marks le few short (Symmetry.length_of_each marks ▸ small) lists
    (fun t ht => (searches t ht).1) (fun t ht => ⟨(orbits.right t ht).inside, (orbits.right t ht).images⟩) (by simp) hgs
    (by omega) (by omega) nodup len tight distinct all (by simp) ⟨i, hi, t, ht, (orbits.right t ht).images i reach⟩

end Closings
end LerProof
