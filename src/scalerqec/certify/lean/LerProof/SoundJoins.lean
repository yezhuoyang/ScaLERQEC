import LerProof.SoundView
import LerProof.SoundStatement
/-!
# Soundness of the backward pass: the graph

The backward pass does not look at the tables of links and rows again.  Here its checks are related to those that the
other parts of the library use: the links are as `linksOk` wants them, and the graph is as `frameOk` wants it.  Besides,
the names of the edges are what the edges flip, and the prices cover the accounts.

In the checks a node has the name `c`, which is `d + 1` for detector `d` and `0` for the two sides of the boundary.  The
mask of the node is `2 ^ c >>> 1` in both cases.
-/
namespace LerProof
open DecoderProof

/-- If all entries in the index range pass a test, the tree passes it. -/
theorem Tree.all_of_get {α : Type} [Inhabited α] {t : Tree α} {p : Nat → α → Bool} {lo hi : Nat} (h : t.fills lo hi = true)
    (hp : ∀ i, lo ≤ i → i < hi → p i (t.get i) = true) : t.all p = true := by
  induction t generalizing lo hi with
  | leaf => rfl
  | node l k a r il ir =>
    simp only [Tree.fills_node, Bool.and_eq_true] at h
    have := Tree.fills_le h.1; have := Tree.fills_le h.2
    rw [Tree.all_node, Bool.and_eq_true, Bool.and_eq_true]
    refine ⟨⟨il h.1 fun i a b => ?_, ?_⟩, ir h.2 fun i a b => ?_⟩
    · have := hp i a (by omega); rwa [Tree.get_node, if_neg (by omega), if_pos b] at this
    · have := hp k (by omega) (by omega); rwa [Tree.get_node, if_pos rfl] at this
    · have := hp i (by omega) b; rwa [Tree.get_node, if_neg (by omega), if_neg (by omega)] at this

namespace Backward
open Tables
variable {P : Backward} {C : Tables} {F : Frame}

/-! ## The layout -/

/-- What `rises` says: the detectors increase along the rows, and `last` is above all detectors before. -/
private theorem rises_sound {n : Nat} {t : Tree Row} {k : Nat → Bool} {last lo hi : Nat} (fills : t.fills lo hi = true)
    (h : rises n t last k = true) : ∃ last', k last' = true ∧ last ≤ last' ∧
      (∀ i, lo ≤ i → i < hi → i < n → last ≤ (t.get i).det ∧ (t.get i).det < last') ∧
      ∀ i, lo ≤ i → i + 1 < hi → i + 1 < n → (t.get i).det < (t.get (i + 1)).det := by
  induction t generalizing k last lo hi with
  | leaf =>
    rw [Tree.fills_leaf, decide_eq_true_eq] at fills
    exact ⟨last, h, Nat.le_refl _, fun i _ _ => by omega, fun i _ _ => by omega⟩
  | node l i r t il ir =>
    rw [Tree.fills_node, Bool.and_eq_true] at fills
    have := Tree.fills_le fills.1; have := Tree.fills_le fills.2
    obtain ⟨m, hm, h₁, h₂, h₃⟩ := il fills.1 h
    rw [choose_eq] at hm
    split at hm
    · rename_i small
      obtain ⟨le, ht⟩ := test_iff.1 hm
      obtain ⟨last', hk, t₁, t₂, t₃⟩ := ir fills.2 ht
      rw [Nat.ble_eq] at le
      refine ⟨last', hk, by omega, fun j a b c => ?_, fun j a b c => ?_⟩
      · rcases Nat.lt_trichotomy j i with e | rfl | e
        · have := h₂ j a e c
          rw [Tree.get_node, if_neg (by omega), if_pos e]; omega
        · rw [Tree.get_node, if_pos rfl]; omega
        · have := t₂ j e b c
          rw [Tree.get_node, if_neg (by omega), if_neg (by omega)]; omega
      · rw [Tree.get_node, Tree.get_node]
        rcases Nat.lt_trichotomy j i with e | rfl | e
        · rw [if_neg (by omega), if_pos e]
          by_cases e' : j + 1 = i
          · rw [if_pos e']; exact Nat.lt_of_lt_of_le (h₂ j a e (by omega)).2 le
          · rw [if_neg e', if_pos (by omega)]; exact h₃ j a (by omega) c
        · rw [if_pos rfl, if_neg (by omega), if_neg (by omega)]; exact (t₂ (j + 1) (Nat.le_refl _) b c).1
        · rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_neg (by omega)]; exact t₃ j e b c
    · rename_i large
      rw [Nat.blt_eq] at large
      obtain ⟨last', hk, t₁, -, -⟩ := ir fills.2 hm
      refine ⟨last', hk, by omega, fun j a b c => ?_, fun j a b c => ?_⟩
      · have := h₂ j a (by omega) c
        rw [Tree.get_node, if_neg (by omega), if_pos (by omega)]; omega
      · rw [Tree.get_node, Tree.get_node, if_neg (by omega), if_pos (by omega), if_neg (by omega), if_pos (by omega)]
        exact h₃ j a (by omega) c

/-- What `layoutOk` says. -/
structure Layout (P : Backward) (C : Tables) (F : Frame) : Prop where
  masks : P.Masks
  rising : C.rising = true
  edges : P.edges < 2 ^ (33 * C.shape.m)
  room : P.count + 2 ≤ 65536
  gauge : F.gauge < 2 ^ C.shape.n
  pos : 0 < F.den

/-- The tests of the masks, of the rows and of the ranges. -/
theorem layout_sound (hs : C.Sizes) (h : P.layoutOk C F = true) : P.Layout C F := by
  simp only [layoutOk, Bool.and_eq_true, Nat.beq_eq, Nat.blt_eq, Nat.ble_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨rows, low⟩, ones⟩, window⟩, edges⟩, room⟩, wide⟩, gauge⟩, pos⟩ := h
  refine ⟨⟨low, wide, isFill_sound (Nat.lt_of_lt_of_le (by decide) wide) ones, window⟩, ?_, edges, room, gauge, pos⟩
  obtain ⟨_, -, -, -, up⟩ := rises_sound hs.rows rows
  refine Tree.all_of_get hs.rows fun a _ ha => ?_
  rw [Bool.or_eq_true, Nat.ble_eq, Nat.blt_eq]
  exact (Nat.lt_or_ge (a + 1) C.shape.n).symm.imp id fun h => up a (Nat.zero_le a) (by omega) h

/-! ## The ends of a link -/

/-- What `spotOk` says about the node of `s`. -/
private structure Spotted (s : Spot C F) : Prop where
  le : s.a ≤ C.shape.n + 1
  name : s.c = if s.a < C.shape.n then (C.row s.a).det + 1 else 0
  mask : C.bit s.a = 2 ^ s.c >>> 1
  part : (2 * F.part + 1).testBit s.c = true
  odd : s.odd = if Nat.beq s.a (C.shape.n + 1) ^^ C.side F.gauge s.a then 1 else 0

/-- The tests of a node. -/
private theorem spot_sound (gauge : F.gauge < 2 ^ C.shape.n) (s : Spot C F) : Spotted s := by
  have h := s.ok
  rw [spotOk, test_iff, test_iff, test_iff, bit_one, bit_eq, choose_eq, Nat.beq_eq, Nat.beq_eq, Nat.ble_eq] at h
  obtain ⟨name, odd, part, le⟩ := h
  have le : s.a ≤ C.shape.n + 1 := le
  have small : Nat.blt s.a C.shape.n = decide (s.a < C.shape.n) := by rw [Bool.eq_iff_iff]; simp [Nat.blt_eq]
  rw [small] at name
  simp only [decide_eq_true_eq, ← s.row_eq] at name
  have name : s.c = if s.a < C.shape.n then (C.row s.a).det + 1 else 0 := name.symm
  refine ⟨le, name, ?_, part, ?_⟩
  · rw [bit, small, name]
    by_cases h : s.a < C.shape.n
    · rw [if_pos h, decide_eq_true h, Nat.shiftRight_eq_div_pow, Nat.pow_succ, Nat.mul_div_cancel _ (by decide)]
      exact Nat.one_shiftLeft _
    · rw [if_neg h, decide_eq_false h]; rfl
  · rw [← odd]
    congr 2
    change (F.gauge + 2 ^ (C.shape.n + 1)).testBit s.a = _
    rw [side, small, Nat.add_comm]
    have above {i : Nat} (hi : C.shape.n ≤ i) : F.gauge.testBit i = false :=
      Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le gauge (Nat.pow_le_pow_right Nat.two_pos hi))
    by_cases h : s.a = C.shape.n + 1
    · rw [h, Nat.testBit_two_pow_add_eq, above (Nat.le_succ _)]; simp
    · have other : Nat.beq s.a (C.shape.n + 1) = false := Bool.eq_false_iff.2 (by simpa using h)
      rw [Nat.testBit_two_pow_add_gt (by omega), other, Bool.false_xor]
      by_cases h' : s.a < C.shape.n
      · rw [decide_eq_true h', Bool.true_and]
      · rw [above (by omega), Bool.and_false]

/-! ## Names of nodes and edges -/

/-- The mask of a detector. -/
private theorem node_mask (d : Nat) : 2 ^ (d + 1) >>> 1 = 2 ^ d := by
  rw [Nat.shiftRight_eq_div_pow, Nat.pow_succ, Nat.mul_div_cancel _ (by decide)]

/-- What `detsOk` says. -/
private theorem dets_sound {c c' : Nat} {g : Edge} (h : detsOk c c' g.D = true) :
    c ≠ 0 ∧ g.dets = 2 ^ c >>> 1 ^^^ 2 ^ c' >>> 1 := by
  rw [Edge.dets]
  match g.D, h with
  | [], h => cases h
  | [d], h =>
    obtain ⟨h₁, h₂⟩ := test_iff.1 h
    have h₁ : d + 1 = c := Nat.eq_of_beq_eq_true h₁
    have h₂ : c' = 0 := Nat.eq_of_beq_eq_true h₂
    subst h₁ h₂; exact ⟨by omega, by rw [node_mask]; rfl⟩
  | [d, d'], h =>
    obtain ⟨h₁, h⟩ := test_iff.1 h
    obtain ⟨h₂, -⟩ := test_iff.1 h
    have h₁ : d + 1 = c := Nat.eq_of_beq_eq_true h₁
    have h₂ : d' + 1 = c' := Nat.eq_of_beq_eq_true h₂
    subst h₁ h₂; exact ⟨by omega, by rw [node_mask, node_mask]; simp [flips]⟩
  | _ :: _ :: _ :: _, h =>
    obtain ⟨-, h⟩ := test_iff.1 h
    obtain ⟨-, h⟩ := test_iff.1 h
    cases h

/-- What a name says, if its parts are `lo`, `hi` and `o`. -/
private theorem ends_eq {lo hi : Nat} (h : lo < 65536) (h' : hi < 65536) (o : Nat) :
    ends (o <<< 32 + (lo + hi <<< 16)) = o + (2 ^ lo + 2 ^ hi) := by
  show (o <<< 32 + (lo + hi <<< 16)) >>> 32 + (2 ^ ((o <<< 32 + (lo + hi <<< 16)) &&& 2 ^ 16 - 1)
    + 2 ^ ((o <<< 32 + (lo + hi <<< 16)) >>> 16 &&& 2 ^ 16 - 1)) = _
  simp only [Nat.and_two_pow_sub_one_eq_mod, Nat.shiftRight_eq_div_pow, Nat.shiftLeft_eq]
  rw [show (o * 2 ^ 32 + (lo + hi * 2 ^ 16)) / 2 ^ 32 = o by omega,
    show (o * 2 ^ 32 + (lo + hi * 2 ^ 16)) % 2 ^ 16 = lo by omega,
    show (o * 2 ^ 32 + (lo + hi * 2 ^ 16)) / 2 ^ 16 % 2 ^ 16 = hi by omega]

/-- The name of an edge tells what the edge flips. -/
private theorem ends_nameOf {c c' o : Nat} (hc : c < 65535) (hc' : c' < 65535) (ne : c ≠ c') (one : c ≠ 0) (ho : o < 2) :
    ends (nameOf c c' o) = o ^^^ (2 ^ c >>> 1 ^^^ 2 ^ c' >>> 1) <<< 2 := by
  have low (x : Nat) : o ^^^ x <<< 2 = o + x * 4 := by
    rw [xor_eq_add, Nat.shiftLeft_eq]
    apply Nat.eq_of_testBit_eq; intro i
    by_cases hi : 2 ≤ i
    · have := Nat.pow_le_pow_right Nat.two_pos (show 1 ≤ i by omega)
      simp [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le ho this)]
    · simp [hi]
  obtain ⟨d, rfl⟩ := Nat.exists_eq_succ_of_ne_zero one
  rw [low, nameOf, choose_eq]
  simp only [Nat.beq_eq]
  split
  · subst c'
    have := ends_eq (lo := d + 1) (hi := d + 1) (by omega) (by omega) o
    rw [show d + 1 + (d + 1) <<< 16 = (d + 1) * 65537 by rw [Nat.shiftLeft_eq]; omega] at this
    refine this.trans ?_
    rw [node_mask, show 2 ^ 0 >>> 1 = 0 from rfl, Nat.xor_zero, Nat.pow_succ]; omega
  · rename_i h
    obtain ⟨d', rfl⟩ := Nat.exists_eq_succ_of_ne_zero h
    refine (ends_eq (lo := d + 2) (hi := d' + 2) (by omega) (by omega) o).trans ?_
    rw [node_mask, node_mask, xor_eq_add, Nat.pow_succ, Nat.pow_succ, Nat.pow_succ, Nat.pow_succ]
    · omega
    · rw [two_pow_and, Nat.testBit_two_pow_of_ne (by omega)]; rfl

/-! ## One edge -/

/-- What is known about the edge `g`, which is link number `i`: its name says what it flips, and the price of the link
covers its account `paid`. -/
structure Joined (C : Tables) (F : Frame) (den i name paid : Nat) (g : Edge) : Prop where
  fits : Fits C F g i
  link : C.LinkFacts i
  name : ends name = g.obs ^^^ g.dets <<< 2
  paid : paid * 2 ^ C.shape.t ≤ (C.link i).q * den

/-- What `joinOk` says. -/
private theorem join_sound (gauge : F.gauge < 2 ^ C.shape.n) (count : F.part < 2 ^ P.count) (room : P.count + 2 ≤ 65536)
    {den i name paid : Nat} {g : Edge} {J : Join C F}
    (h : joinOk (Nat.pow 2 (Nat.sub C.shape.kd 2)) den i name paid g J = true) :
    Joined C F den i name paid g ∧ J.u.c ≠ J.v.c ∧ g.dets = 2 ^ J.u.c >>> 1 ^^^ 2 ^ J.v.c >>> 1 := by
  have refuse {c a : Bool} : (if! c then false else a : Bool) = true ↔ c = false ∧ a = true := by cases c <;> simp
  simp only [joinOk, test_iff, refuse, anyOf_eq] at h
  obtain ⟨h₁, hu, hv, hw, dets, obs, hn, ne, pos, most, q, le, at_u, at_v⟩ := h
  simp only [Nat.beq_eq, Nat.blt_eq, Nat.ble_eq, mask_eq] at h₁ hu hv hw obs hn pos most q le
  have ne := Nat.ne_of_beq_eq_false ne
  have at_u := mem_sound at_u
  have at_v := mem_sound at_v
  obtain ⟨one, dets⟩ := dets_sound dets
  have su := spot_sound gauge J.u
  have sv := spot_sound gauge J.v
  have link : C.link i = J.l := h₁ ▸ J.link_eq
  have inside {c : Nat} (hc : (2 * F.part + 1).testBit c = true) : 2 ^ c >>> 1 &&& F.part = 2 ^ c >>> 1 := by
    have : F.part = (2 * F.part + 1) >>> 1 := by rw [Nat.shiftRight_eq_div_pow]; omega
    rw [this, ← Nat.shiftRight_and_distrib, two_pow_and, if_pos hc]
  have small {c : Nat} (hc : (2 * F.part + 1).testBit c = true) : c < 65535 := by
    have := Nat.ge_two_pow_of_testBit hc
    have := (Nat.pow_lt_pow_iff_right Nat.one_lt_two).1 (show 2 ^ c < 2 ^ (P.count + 1) by rw [Nat.pow_succ]; omega)
    omega
  have obs : g.obs = J.u.odd ^^^ J.v.odd := obs
  have few : J.u.odd ^^^ J.v.odd < 2 := by rw [su.odd, sv.odd]; split <;> split <;> decide
  refine ⟨⟨⟨by rw [link]; exact hw, ?_, ?_, ?_⟩, ?_, ?_, by rw [link]; exact le⟩, ne, dets⟩
  · rw [link, hu, hv, su.mask, sv.mask]; exact dets
  · rw [dets, Nat.and_xor_distrib_right, inside su.part, inside sv.part]
  · rw [link, hu, hv, obs, su.odd, sv.odd]
    cases Nat.beq J.u.a (C.shape.n + 1) <;> cases Nat.beq J.v.a (C.shape.n + 1) <;> cases C.side F.gauge J.u.a <;>
      cases C.side F.gauge J.v.a <;> rfl
  · constructor <;> rw [link]
    · exact hu ▸ su.le
    · exact hv ▸ sv.le
    · rw [hu, hv]; exact fun e => ne (by rw [su.name, sv.name, e])
    · exact pos
    · exact most
    · exact q
    · rw [hu, J.u.row_eq]; exact at_u
    · rw [hv, J.v.row_eq]; exact at_v
  · rw [hn, obs, dets]; exact ends_nameOf (small su.part) (small sv.part) ne one few

/-! ## Detectors that can be flipped one at a time -/

/-- The edges `K` extend the set `R` of detectors that can be flipped one at a time to `R'`: with some hints for these edges,
`spread` goes on after them with `R'`. -/
def Grows (K : Graph) (R R' : Nat) : Prop := ∃ adds : List Nat, ∀ G f, spread (K ++ G) (adds ++ f) R = spread G f R'

/-- One list of edges after another one. -/
private theorem Grows.append {K K' : Graph} {R R₁ R₂ : Nat} : Grows K R R₁ → Grows K' R₁ R₂ → Grows (K ++ K') R R₂
  | ⟨a, h⟩, ⟨a', h'⟩ => ⟨a ++ a', fun G f => by rw [List.append_assoc, List.append_assoc, h, h']⟩

/-- An edge adds one of its detectors if its other detectors are there. -/
private theorem Grows.one {g : Edge} {d R : Nat} (hd : g.dets.testBit d = true)
    (others : (g.dets ^^^ 2 ^ d) &&& R = g.dets ^^^ 2 ^ d) : Grows [g] R (R ||| 2 ^ d) := ⟨[d + 1], fun G f => by
  show cond (g.dets.testBit d && Nat.beq ((g.dets ^^^ 1 <<< d) &&& R) (g.dets ^^^ 1 <<< d))
    (spread G f (R ||| 1 <<< d)) none = _
  rw [Nat.one_shiftLeft, others, hd, Nat.beq_refl]; rfl⟩

/-- One end of an edge is added if the other one is there. -/
private theorem Grows.end {g : Edge} {c c' R : Nat} (ne : c ≠ c') (one : c ≠ 0) (hg : g.dets = 2 ^ c >>> 1 ^^^ 2 ^ c' >>> 1)
    (there : R.testBit c' = true) : Grows [g] (R >>> 1) ((R ||| 2 ^ c) >>> 1) := by
  obtain ⟨d, rfl⟩ := Nat.exists_eq_succ_of_ne_zero one
  have rest : g.dets ^^^ 2 ^ d = 2 ^ c' >>> 1 := by
    rw [hg, node_mask, Nat.xor_comm, ← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor]
  rw [Nat.shiftRight_or_distrib, node_mask]
  refine Grows.one ?_ ?_
  · rw [hg, ← Nat.shiftRight_xor_distrib, Nat.testBit_shiftRight, Nat.testBit_xor, Nat.add_comm, Nat.testBit_two_pow_self,
      Nat.testBit_two_pow_of_ne (Ne.symm ne)]; rfl
  · rw [rest, ← Nat.shiftRight_and_distrib, two_pow_and, if_pos there]

/-- What `grow` does. -/
private theorem grow_sound {g : Edge} {c c' add R : Nat} {k : Nat → Bool} (ne : c ≠ c')
    (hg : g.dets = 2 ^ c >>> 1 ^^^ 2 ^ c' >>> 1) (h : grow c c' add R k = true) :
    ∃ R₁, k R₁ = true ∧ Grows [g] (R >>> 1) (R₁ >>> 1) := by
  rw [grow, choose_eq] at h
  split at h
  · rename_i zero
    obtain rfl := Nat.eq_of_beq_eq_true zero
    exact ⟨R, h, [0], fun _ _ => rfl⟩
  · rename_i pos
    rw [Nat.beq_eq] at pos
    rw [choose_eq] at h
    split at h
    · rename_i e
      obtain rfl := Nat.eq_of_beq_eq_true e
      obtain ⟨there, h⟩ := test_iff.1 h
      exact ⟨_, h, .end ne pos hg (bit_one .. ▸ there)⟩
    · obtain ⟨e, h⟩ := test_iff.1 h
      obtain rfl := Nat.eq_of_beq_eq_true e
      obtain ⟨there, h⟩ := test_iff.1 h
      exact ⟨_, h, .end (Ne.symm ne) pos (Nat.xor_comm .. ▸ hg) (bit_one .. ▸ there)⟩

/-! ## All edges -/

/-- What `joinsOk` says.  The names and accounts are read off one after the other. -/
private theorem joins_sound (gauge : F.gauge < 2 ^ C.shape.n) (count : F.part < 2 ^ P.count) (room : P.count + 2 ≤ 65536)
    {den w j R' : Nat} {G : Graph} {Js : List (Join C F)} {i e acc R : Nat}
    (h : joinsOk (Nat.pow 2 (Nat.sub C.shape.kd 2)) den (Nat.pow 2 w) j R' G Js i e acc R = true) :
    j = i + G.length ∧ (∀ k (hk : k < G.length), Joined C F den (i + k) (lane 33 e k) (lane w acc k) G[k]) ∧
      Grows G (R >>> 1) (R' >>> 1) := by
  induction G generalizing Js i e acc R with
  | nil =>
    cases Js with
    | cons => cases h
    | nil =>
      obtain ⟨h₁, h₂⟩ := test_iff.1 h
      obtain rfl := Nat.eq_of_beq_eq_true h₁
      obtain rfl := Nat.eq_of_beq_eq_true h₂
      exact ⟨rfl, nofun, [], fun _ _ => rfl⟩
  | cons g G ih =>
    cases Js with
    | nil => cases h
    | cons J Js =>
      obtain ⟨hj, h⟩ := test_iff.1 h
      obtain ⟨joined, ne, mask⟩ := join_sound gauge count room hj
      obtain ⟨R₁, h, first⟩ := grow_sound ne mask h
      obtain ⟨len, all, rest⟩ := ih h
      refine ⟨by rw [List.length_cons, len]; omega, fun k hk => ?_, first.append rest⟩
      cases k with
      | zero => rw [lane_zero, lane_zero, ← land_mask (mask := 8589934591) rfl]; exact joined
      | succ k =>
        rw [lane_succ, lane_succ, ← Nat.succ_add_eq_add_succ, ← Nat.shiftRight_eq_div_pow]
        exact all k (Nat.lt_of_succ_lt_succ hk)

/-- A lane of a range of lanes. -/
private theorem lane_lanes {w x i n k : Nat} (hk : k < n) : lane w (lanes w x i (i + n)) k = lane w x (i + k) := by
  show lane w (x >>> (w * i) &&& 2 ^ (w * (i + n - i)) - 1) k = _
  rw [Nat.and_two_pow_sub_one_eq_mod, Nat.add_sub_cancel_left, lane_mod, if_pos hk, lane_shiftRight, Nat.add_comm]

/-- **What the checks say about the edges of the part.** -/
theorem Lines.sound (gauge : F.gauge < 2 ^ C.shape.n) (count : F.part < 2 ^ P.count) (room : P.count + 2 ≤ 65536)
    {den Rₘ i R : Nat} {G : Graph} (h : P.Lines C F den Rₘ i R G) : C.shape.m = i + G.length ∧
      (∀ k (hk : k < G.length), Joined C F den (i + k) (lane 33 P.edges (i + k)) (lane P.w P.total (i + k)) G[k]) ∧
      Grows G (R >>> 1) (Rₘ >>> 1) := by
  induction h with
  | done => exact ⟨rfl, nofun, [], fun _ _ => rfl⟩
  | @more i j R R' G G' Js h _ ih =>
    obtain ⟨rfl, piece, first⟩ := joins_sound gauge count room h
    obtain ⟨len, all, rest⟩ := ih
    refine ⟨by rw [List.length_append, len]; omega, fun k hk => ?_, first.append rest⟩
    by_cases low : k < G.length
    · rw [List.getElem_append_left low, ← lane_lanes low, ← lane_lanes low]; exact piece k low
    · have := all (k - G.length) (by rw [List.length_append] at hk; omega)
      rw [List.getElem_append_right (by omega)]
      rwa [show i + G.length + (k - G.length) = i + k by omega] at this

/-- What `othersOk` says. -/
private theorem others_sound {R R' : Nat} {G : Graph} {adds : List Nat} (h : othersOk (F := F) R' G adds R = true) :
    (∀ g ∈ G, g.dets &&& F.part = 0 ∧ g.obs = 0) ∧ Grows G R R' := by
  induction G generalizing adds R with
  | nil =>
    cases adds with
    | cons => cases h
    | nil => obtain rfl := Nat.eq_of_beq_eq_true h; exact ⟨nofun, [], fun _ _ => rfl⟩
  | cons g G ih =>
    cases adds with
    | nil => cases h
    | cons add adds =>
      obtain ⟨h₁, next⟩ := test_iff.1 h
      obtain ⟨h₂, next⟩ := test_iff.1 next
      rw [Nat.beq_eq, mask_eq] at h₁ h₂
      rw [choose_eq] at next
      split at next
      · obtain ⟨all, rest⟩ := ih next
        exact ⟨List.forall_mem_cons.2 ⟨⟨h₁, h₂⟩, all⟩, .append (K := [g]) ⟨[0], fun _ _ => rfl⟩ rest⟩
      · obtain ⟨there, next⟩ := test_iff.1 next
        obtain ⟨within, next⟩ := test_iff.1 next
        obtain ⟨all, rest⟩ := ih next
        rw [bit_one, mask_eq] at there
        rw [Nat.beq_eq, mask_eq] at within
        exact ⟨List.forall_mem_cons.2 ⟨⟨h₁, h₂⟩, all⟩, .append (K := [g]) (.one there within) rest⟩

/-- **What the checks say about the other edges.** -/
theorem Others.sound {R : Nat} {G : Graph} (h : Others F R G) :
    (∀ g ∈ G, g.dets &&& F.part = 0 ∧ g.obs = 0) ∧ Grows G R F.reach := by
  induction h with
  | done => exact ⟨nofun, [], fun _ _ => rfl⟩
  | more h _ ih =>
    obtain ⟨h₁, g₁⟩ := others_sound h
    exact ⟨List.forall_mem_append.2 ⟨h₁, ih.1⟩, g₁.append ih.2⟩

end Backward
end LerProof
