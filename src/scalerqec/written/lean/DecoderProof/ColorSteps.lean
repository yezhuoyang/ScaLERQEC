import DecoderProof.ByColor
import DecoderProof.ColorRight
import DecoderProof.Table
/-!
# The answers for color codes: the promise about nodes is the one about errors

`Color.Chosen` speaks of the graph of the program, where a detector stands at three nodes and a pair has a node of its own.  `ByColor.Answer` speaks of the errors.
If the graph is drawn from the errors (`DrawnFrom`, which the kernel checks), then both are the same (`DrawnFrom.chosen`, `DrawnFrom.answer`).
-/
namespace DecoderProof
open IR.Named

/-! ## Sums of numbers, bit by bit -/

theorem pick_same : ∀ {l : List Nat} {x y : Choice}, (∀ i < l.length, x i = y i) → pick l x = pick l y
  | [], _, _, _ => rfl
  | d :: l, x, y, h => by
    rw [pick, pick, h 0 (Nat.zero_lt_succ _), pick_same (l := l) fun i hi => h (i + 1) (Nat.succ_lt_succ hi)]

theorem pick_none {l : List Nat} {x : Choice} (h : ∀ i < l.length, x i = false) : pick l x = 0 := (pick_same h).trans (pick_quiet l)

theorem pick_append : ∀ (l l' : List Nat) (x : Choice), pick (l ++ l') x = pick l x ^^^ pick l' fun i => x (i + l.length)
  | [], _, _ => (Nat.zero_xor _).symm
  | d :: l, l', x => by
    show (if x 0 then d else 0) ^^^ pick (l ++ l') _ = ((if x 0 then d else 0) ^^^ pick l _) ^^^ _
    rw [pick_append l l', Nat.xor_assoc]; rfl

theorem pick_xor : ∀ (l : List Nat) (x y : Choice), pick l (fun i => x i ^^ y i) = pick l x ^^^ pick l y
  | [], _, _ => (Nat.xor_self 0).symm
  | d :: l, x, y => by
    rw [pick, pick, pick, pick_xor l, show ∀ a b c d : Nat, a ^^^ b ^^^ (c ^^^ d) = a ^^^ c ^^^ (b ^^^ d) from fun a b c d => by ac_rfl]
    congr 1
    cases x 0 <;> cases y 0 <;> simp

theorem pick_map {f : Nat → Nat} (xor : ∀ s t, f (s ^^^ t) = f s ^^^ f t) : ∀ (l : List Nat) (x : Choice), pick (l.map f) x = f (pick l x)
  | [], _ => by have := xor 0 0; rw [Nat.xor_self, Nat.xor_self] at this; exact this.symm
  | d :: l, x => by
    have zero : f 0 = 0 := by have := xor 0 0; rwa [Nat.xor_self, Nat.xor_self] at this
    rw [List.map_cons, pick, pick, xor, pick_map xor l]
    cases x 0 <;> simp [zero]

theorem pick_add {f g : Nat → Nat} : ∀ (l : List Nat) (x : Choice), pick (l.map fun v => f v ^^^ g v) x = pick (l.map f) x ^^^ pick (l.map g) x
  | [], _ => (Nat.xor_self 0).symm
  | d :: l, x => by
    rw [List.map_cons, List.map_cons, List.map_cons, pick, pick, pick, pick_add l]
    cases x 0
    · simp
    · simp only [if_true]; ac_rfl

theorem pick_bit : ∀ (l : List Nat) (x : Choice) (v : Nat), (pick l x).testBit v = par l.length fun i => x i && (l[i]?.getD 0).testBit v
  | [], _, _ => Nat.zero_testBit _
  | d :: l, x, v => by
    rw [pick, Nat.testBit_xor, pick_bit l, List.length_cons, par_front]
    congr 1
    cases x 0 <;> simp
where
  par_front : ∀ {m : Nat} {f : Nat → Bool}, par (m + 1) f = (f 0 ^^ par m fun i => f (i + 1))
    | 0, f => by simp [par]
    | m + 1, f => by rw [par, par_front, par]; cases f (m + 1) <;> cases f 0 <;> simp

theorem pick_small {n : Nat} : ∀ {l : List Nat} {x : Choice}, (∀ d ∈ l, d < 2 ^ n) → pick l x < 2 ^ n
  | [], _, _ => Nat.two_pow_pos n
  | d :: l, x, h => by
    rw [pick]
    refine Nat.xor_lt_two_pow ?_ (pick_small fun e m => h e (.tail _ m))
    split
    · exact h d (.head _)
    · exact Nat.two_pow_pos n

/-! ## What is left of a set of errors -/

private theorem same_out {q : List Nat} {x : Nat} (out : x ∉ q) (h : Nat → Nat) (b : Bool) : pick (q.map h) (fun k => b && (some x == q[k]?)) = 0 :=
  pick_none fun k hk => by
    have hk : k < q.length := by simpa using hk
    have : (some x == q[k]?) = false := beq_eq_false_iff_ne.2 fun e => out (List.mem_of_getElem? e.symm)
    rw [this, Bool.and_false]

private theorem same_one : ∀ {q : List Nat}, q.Nodup → ∀ {x : Nat}, (x = 0 ∧ x ∉ q) ∨ x ∈ q → ∀ {h : Nat → Nat}, h 0 = 0 → ∀ b : Bool,
    pick (q.map h) (fun k => b && (some x == q[k]?)) = if b then h x else 0
  | [], _, x, is, h, h0, b => by
    obtain ⟨rfl, -⟩ := is.resolve_right List.not_mem_nil
    rw [h0]; cases b <;> rfl
  | y :: q, once, x, is, h, h0, b => by
    obtain ⟨new, once⟩ := List.nodup_cons.1 once
    show (if (b && (some x == some y)) = true then h y else 0) ^^^ pick (q.map h) (fun k => b && (some x == q[k]?)) = _
    by_cases e : x = y
    · subst e
      rw [same_out new]; cases b <;> simp
    · have : (some x == some y) = false := beq_eq_false_iff_ne.2 fun h => e (Option.some.inj h)
      rw [this, Bool.and_false, same_one once (is.imp (fun ⟨z, out⟩ => ⟨z, fun m => out (.tail _ m)⟩) fun m => (List.mem_cons.1 m).resolve_left e) h0]
      simp

/-- **A sum over errors is one over what is left of them**: `c` says what is left of each error, `q` are the pairs. -/
theorem pick_left {q : List Nat} (once : q.Nodup) (none : 0 ∉ q) {h : Nat → Nat} (h0 : h 0 = 0) : ∀ (c : List Nat), (∀ x ∈ c, x = 0 ∨ x ∈ q) → ∀ V : Choice,
    pick (c.map h) V = pick (q.map h) fun k => par c.length fun j => V j && (c[j]? == q[k]?)
  | [], _, _ => (pick_none fun _ _ => rfl).symm
  | x :: c, all, V => by
    rw [List.map_cons, pick, pick_left once none h0 c fun y m => all y (.tail _ m)]
    rw [← same_one once ((all x (.head _)).imp (fun z => ⟨z, z ▸ none⟩) id) h0 (V 0), ← pick_xor]
    exact pick_same fun k _ => by rw [List.length_cons, pick_bit.par_front]; rfl

/-! ## A part of a graph -/

theorem Graph.syndrome_append (G H : Graph) (x : Choice) : Graph.syndrome (G ++ H) x = G.syndrome x ^^^ H.syndrome fun i => x (i + G.length) := by
  rw [Graph.syndrome_eq, List.map_append, pick_append, ← Graph.syndrome_eq, List.length_map, ← Graph.syndrome_eq]
theorem Graph.observables_append (G H : Graph) (x : Choice) : Graph.observables (G ++ H) x = G.observables x ^^^ H.observables fun i => x (i + G.length) := by
  rw [Graph.observables_eq, List.map_append, pick_append, ← Graph.observables_eq, List.length_map, ← Graph.observables_eq]
theorem Graph.weight_append : ∀ (G H : Graph) (x : Choice), Graph.weight (G ++ H) x = G.weight x + H.weight fun i => x (i + G.length)
  | [], _, _ => (Nat.zero_add _).symm
  | g :: G, H, x => by
    show (if x 0 then g.w else 0) + Graph.weight (G ++ H) _ = ((if x 0 then g.w else 0) + Graph.weight G _) + _
    rw [Graph.weight_append G H, Nat.add_assoc]; rfl
theorem Graph.syndrome_same {G : Graph} {x y : Choice} (h : ∀ i < G.length, x i = y i) : G.syndrome x = G.syndrome y := by
  rw [Graph.syndrome_eq, Graph.syndrome_eq]; exact pick_same fun i hi => h i (by simpa using hi)
theorem Graph.observables_same {G : Graph} {x y : Choice} (h : ∀ i < G.length, x i = y i) : G.observables x = G.observables y := by
  rw [Graph.observables_eq, Graph.observables_eq]; exact pick_same fun i hi => h i (by simpa using hi)
theorem Graph.weight_same : ∀ {G : Graph} {x y : Choice}, (∀ i < G.length, x i = y i) → G.weight x = G.weight y
  | [], _, _, _ => rfl
  | g :: G, x, y, h => by
    rw [Graph.weight, Graph.weight, h 0 (Nat.zero_lt_succ _), Graph.weight_same (G := G) fun i hi => h (i + 1) (Nat.succ_lt_succ hi)]
theorem Graph.weight_quiet : ∀ G : Graph, G.weight quiet = 0
  | [] => rfl
  | _ :: G => (Nat.zero_add _).trans (Graph.weight_quiet G)
theorem Graph.weight_none : ∀ {G : Graph} {x : Choice}, (∀ e ∈ G, 0 < e.w) → G.weight x = 0 → ∀ i < G.length, x i = false
  | g :: G, x, pos, zero, i, hi => by
    have zero : (if x 0 then g.w else 0) + Graph.weight G (fun i => x (i + 1)) = 0 := zero
    cases i with
    | zero => cases h : x 0 with
      | false => rfl
      | true => rw [h, if_pos rfl] at zero; have := pos g (.head _); omega
    | succ i => exact Graph.weight_none (G := G) (x := fun i => x (i + 1)) (fun e m => pos e (.tail _ m)) (by omega) i (Nat.lt_of_succ_lt_succ hi)
theorem Graph.syndrome_and {G : Graph} {M : Nat} {x : Choice} (h : ∀ e ∈ G, e.dets &&& M = 0) : G.syndrome x &&& M = 0 := by
  rw [Graph.syndrome_eq, ← pick_map (f := (· &&& M)) (fun _ _ => Nat.and_xor_distrib_right ..), List.map_map]
  rw [List.map_congr_left (f := (· &&& M) ∘ Edge.dets) (g := fun _ => 0) h]
  refine Nat.eq_of_testBit_eq fun v => ?_
  rw [pick_bit, Nat.zero_testBit]
  refine (par_congr fun i _ => ?_).trans par_false
  rw [List.getElem?_map]; cases G[i]? <;> simp
theorem Graph.syndrome_inside {G : Graph} {M : Nat} {x : Choice} (h : ∀ e ∈ G, e.dets &&& M = e.dets) : G.syndrome x &&& M = G.syndrome x := by
  rw [Graph.syndrome_eq, ← pick_map (f := (· &&& M)) (fun _ _ => Nat.and_xor_distrib_right ..), List.map_map]
  rw [List.map_congr_left (f := (· &&& M) ∘ Edge.dets) (g := Edge.dets) h]

/-- `Q` is a part of the graph, and only its edges have nodes in `M`. -/
structure Middle (G P Q R : Graph) (M : Nat) : Prop where
  parts : G = P ++ (Q ++ R)
  before : ∀ e ∈ P, e.dets &&& M = 0
  inside : ∀ e ∈ Q, e.dets &&& M = e.dets
  after : ∀ e ∈ R, e.dets &&& M = 0
  heavy : ∀ e ∈ G, 0 < e.w

/-- A set of edges of the part, seen as one of the whole graph -/
def widen (p q : Nat) (y : Choice) : Choice := fun i => decide (p ≤ i ∧ i < p + q) && y (i - p)

namespace Middle
variable {G P Q R : Graph} {M t : Nat}

private theorem widen_in {p q i : Nat} {y : Choice} (h : i < q) : widen p q y (i + p) = y i := by
  rw [widen, decide_eq_true ⟨by omega, by omega⟩, Bool.true_and, Nat.add_sub_cancel]

theorem pick_widen {l l' l'' : List Nat} (y : Choice) : pick (l ++ (l' ++ l'')) (widen l.length l'.length y) = pick l' y := by
  rw [pick_append, pick_append, pick_none fun i hi => by rw [widen, decide_eq_false (by omega), Bool.false_and],
    pick_same (l := l') (y := y) fun i hi => widen_in hi, pick_none (l := l'') fun i hi => by rw [widen, decide_eq_false (by omega), Bool.false_and],
    Nat.xor_zero, Nat.zero_xor]
/-- A sum of numbers of the edges, for a set in the part -/
theorem widen_sum (m : Middle G P Q R M) (f : Edge → Nat) (y : Choice) : pick (G.map f) (widen P.length Q.length y) = pick (Q.map f) y := by
  have := pick_widen (l := P.map f) (l' := Q.map f) (l'' := R.map f) y
  rwa [List.length_map, List.length_map, ← List.map_append, ← List.map_append, ← m.parts] at this
theorem widen_syndrome (m : Middle G P Q R M) (y : Choice) : G.syndrome (widen P.length Q.length y) = Q.syndrome y := by
  rw [Graph.syndrome_eq, Graph.syndrome_eq]; exact m.widen_sum _ y
theorem widen_observables (m : Middle G P Q R M) (y : Choice) : G.observables (widen P.length Q.length y) = Q.observables y := by
  rw [Graph.observables_eq, Graph.observables_eq]; exact m.widen_sum _ y
theorem widen_weight (m : Middle G P Q R M) (y : Choice) : G.weight (widen P.length Q.length y) = Q.weight y := by
  rw [m.parts, Graph.weight_append, Graph.weight_append,
    Graph.weight_same (G := P) (y := quiet) fun i hi => by rw [widen, decide_eq_false (by omega)]; rfl,
    Graph.weight_same (G := Q) fun i hi => widen_in hi,
    Graph.weight_same (G := R) (y := quiet) fun i hi => by rw [widen, decide_eq_false (by omega)]; rfl]
  rw [Graph.weight_quiet, Graph.weight_quiet, Nat.zero_add, Nat.add_zero]

private theorem shrink (m : Middle G P Q R M) (ht : t &&& M = t) {x : Choice} (h : G.syndrome x = t) : Q.syndrome (fun i => x (i + P.length)) = t := by
  rw [m.parts, Graph.syndrome_append, Graph.syndrome_append] at h
  rw [← ht, ← h, Nat.and_xor_distrib_right, Nat.and_xor_distrib_right, Graph.syndrome_and m.before, Graph.syndrome_and m.after, Graph.syndrome_inside m.inside, Nat.xor_zero, Nat.zero_xor]

/-- A lightest set in the part is one in the whole graph. -/
theorem wide (m : Middle G P Q R M) (ht : t &&& M = t) {y : Choice} (h : Q.Best t y) : G.Best t (widen P.length Q.length y) := by
  refine ⟨(m.widen_syndrome y).trans h.1, fun z hz => ?_⟩
  rw [m.widen_weight]
  refine Nat.le_trans (h.2 _ (m.shrink ht hz)) ?_
  rw [m.parts, Graph.weight_append, Graph.weight_append]; omega

/-- A lightest set in the whole graph is one in the part, and has no other edges. -/
theorem narrow (m : Middle G P Q R M) (ht : t &&& M = t) {x : Choice} (h : G.Best t x) :
    Q.Best t (fun i => x (i + P.length)) ∧ (∀ i < G.length, x i = widen P.length Q.length (fun i => x (i + P.length)) i) := by
  have same := m.shrink ht h.1
  have light {y : Choice} (hy : Q.syndrome y = t) : G.weight x ≤ Q.weight y := by
    have := h.2 _ ((m.widen_syndrome y).trans hy); rwa [m.widen_weight] at this
  have sum : G.weight x = P.weight x + (Q.weight (fun i => x (i + P.length)) + R.weight fun i => x (i + Q.length + P.length)) := by
    conv => lhs; rw [m.parts, Graph.weight_append, Graph.weight_append]
  have most := light same
  refine ⟨⟨same, fun y hy => by have := light hy; omega⟩, fun i hi => ?_⟩
  have long : G.length = P.length + (Q.length + R.length) := by rw [m.parts, List.length_append, List.length_append]
  rcases Nat.lt_or_ge i P.length with a | a
  · rw [widen, decide_eq_false (by omega), Bool.false_and]
    exact Graph.weight_none (fun e h => m.heavy e (by rw [m.parts]; exact List.mem_append_left _ h)) (by omega) i a
  · rcases Nat.lt_or_ge i (P.length + Q.length) with b | b
    · rw [widen, decide_eq_true ⟨a, b⟩, Bool.true_and, Nat.sub_add_cancel a]
    · rw [widen, decide_eq_false (by omega), Bool.false_and]
      have : x (i - (P.length + Q.length) + Q.length + P.length) = false := Graph.weight_none (G := R) (x := fun i => x (i + Q.length + P.length))
        (fun e h => m.heavy e (by rw [m.parts]; exact List.mem_append_right _ (List.mem_append_right _ h))) (by omega) (i - (P.length + Q.length)) (by omega)
      rwa [show i - (P.length + Q.length) + Q.length + P.length = i by omega] at this
end Middle

/-! ## The graph of the program and the errors -/

namespace ByColor
variable {C : ByColor}
theorem without_bit {a s i : Nat} : (C.without a s).testBit i = (s.testBit i && decide (i < C.detectors ∧ i % 3 ≠ a)) := by
  rw [without, Nat.testBit_and, IR.Named.Table.flips_bit (List.nodup_range.filter _)]
  congr 1
  simp [List.mem_filter]
theorem without_xor {a : Nat} (s t : Nat) : C.without a (s ^^^ t) = C.without a s ^^^ C.without a t := Nat.and_xor_distrib_right ..
end ByColor

theorem Graph.weight_map : ∀ {G H : Graph}, G.map Edge.w = H.map Edge.w → ∀ x, G.weight x = H.weight x
  | [], [], _, _ => rfl
  | [], _ :: _, h, _ => nomatch h
  | _ :: _, [], h, _ => nomatch h
  | g :: G, k :: H, h, x => by
    obtain ⟨a, b⟩ := List.cons.inj h
    rw [Graph.weight, Graph.weight, a, Graph.weight_map (G := G) (H := H) b]

namespace IR.Named.Color
theorem stands_xor (s t n : Nat) : stands (s ^^^ t) n = stands s n ^^^ stands t n := Nat.eq_of_testBit_eq fun v => by
  rw [Nat.testBit_xor, stands_bit, stands_bit, stands_bit, standing, standing, standing, Nat.testBit_xor]
  generalize decide (if v % 8 < 3 then v % 8 ≠ v / 8 % 3 else v % 8 = v / 8 % 3 + 4) = b; generalize decide (v < n) = a
  cases a <;> cases b <;> cases s.testBit (v / 8) <;> cases t.testBit (v / 8) <;> rfl

theorem standing_low {s v : Nat} (h : v % 8 < 3) : standing s v = (s.testBit (v / 8) && decide (v % 8 ≠ v / 8 % 3)) := by
  unfold standing; congr 1; exact decide_eq_decide.2 (by rw [if_pos h])
theorem standing_high {s v : Nat} (h : ¬ v % 8 < 3) : standing s v = (s.testBit (v / 8) && decide (v % 8 = v / 8 % 3 + 4)) := by
  unfold standing; congr 1; exact decide_eq_decide.2 (by rw [if_neg h])

/-- The node of the pair number `k` of the color `a`, behind the nodes of `n` detectors -/
def place (n a k : Nat) : Nat := 8 * (n + k) + 4 + a
/-- The node of the pair `x` -/
def mark (C : ByColor) (a x : Nat) : Nat := if x = 0 then 0 else 2 ^ place C.detectors a (((C.pairs a).map Edge.dets).idxOf x)

/-- **The graph `B` is drawn from the errors**, for the color `a`: the edges `F` are the pairs, between the nodes `8·i + a`, and each one flips a node of its own.
The edges `S` are the errors, between the nodes `8·i + 4 + a` and the node of what is left of them. -/
structure Drawing (C : ByColor) (B : Board) (a : Nat) (P F R P' S R' : Graph) : Prop where
  first : Middle B.graph P F R (mask (4 * 0 + a) B.detectors)
  second : Middle B.graph P' S R' (mask (4 * 1 + a) B.detectors)
  first_weight : F.map Edge.w = (C.pairs a).map Edge.w
  first_dets : F.map Edge.dets = (C.pairs a).map fun e => part B 0 a (stands e.dets B.detectors)
  first_flips : F.map Edge.obs = (List.range (C.pairs a).length).map (place C.detectors a)
  second_weight : S.map Edge.w = C.errors.map Edge.w
  second_flips : S.map Edge.obs = C.errors.map Edge.obs
  second_dets : S.map Edge.dets = C.errors.map fun e => part B 1 a (stands e.dets B.detectors) ^^^ mark C a (C.without a e.dets)
  marks : ((C.pairs a).map Edge.dets).map (mark C a) = (List.range (C.pairs a).length).map fun k => 2 ^ place C.detectors a k
  once : ((C.pairs a).map Edge.dets).Nodup
  nonzero : 0 ∉ (C.pairs a).map Edge.dets
  pairs_inside : ∀ e ∈ C.pairs a, C.without a e.dets = e.dets
  left : ∀ e ∈ C.errors, C.without a e.dets = 0 ∨ C.without a e.dets ∈ (C.pairs a).map Edge.dets
  low : ∀ e ∈ C.errors, e.dets < 2 ^ C.detectors
  room : 8 * (C.detectors + (C.pairs a).length) ≤ B.detectors

namespace Drawing
variable {C : ByColor} {B : Board} {a : Nat} {P F R P' S R' : Graph} (D : Drawing C B a P F R P' S R') (ha : a < 3)

theorem part_stands_xor {l : Nat} (s t : Nat) : part B l a (stands (s ^^^ t) B.detectors) = part B l a (stands s B.detectors) ^^^ part B l a (stands t B.detectors) := by
  rw [stands_xor]; exact Nat.and_xor_distrib_right ..

include ha in
theorem first_bit {s i : Nat} (hi : 8 * i + a < B.detectors) (ne : i % 3 ≠ a) : (part B 0 a (stands s B.detectors)).testBit (8 * i + a) = s.testBit i := by
  rw [part_bit, stands_bit, standing_low (by omega), show (8 * i + a) % 8 = a by omega, show (8 * i + a) / 8 = i by omega, decide_eq_true hi,
    decide_eq_true (show a = 4 * 0 + a by omega), decide_eq_true (Ne.symm ne)]
  simp
include ha in
theorem second_bit {s i : Nat} (hi : 8 * i + 4 + a < B.detectors) (eq : i % 3 = a) : (part B 1 a (stands s B.detectors)).testBit (8 * i + 4 + a) = s.testBit i := by
  have e1 : (8 * i + 4 + a) % 8 = 4 + a := by clear eq; omega
  have e2 : (8 * i + 4 + a) / 8 = i := by clear eq; omega
  rw [part_bit, stands_bit, standing_high (by rw [e1]; clear eq; omega), e1, e2, decide_eq_true hi,
    decide_eq_true (show 4 + a = 4 * 1 + a by omega), decide_eq_true (show 4 + a = i % 3 + 4 by omega)]
  simp
include ha in
theorem first_without {s : Nat} (hs : s < 2 ^ C.detectors) : part B 0 a (stands (C.without a s) B.detectors) = part B 0 a (stands s B.detectors) :=
  Nat.eq_of_testBit_eq fun v => by
    rw [part_bit, part_bit, stands_bit, stands_bit]
    by_cases q : v % 8 = 4 * 0 + a
    · rw [standing_low (by omega), standing_low (by omega), ByColor.without_bit]
      by_cases l : v / 8 < C.detectors
      · by_cases e : v / 8 % 3 = a
        · rw [decide_eq_false (show ¬ v % 8 ≠ v / 8 % 3 by omega)]; simp
        · rw [decide_eq_true (⟨l, e⟩ : v / 8 < C.detectors ∧ v / 8 % 3 ≠ a), Bool.and_true]
      · rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hs (Nat.pow_le_pow_right (by decide) (Nat.not_lt.1 l)))]; simp
    · rw [decide_eq_false q]; simp
theorem second_high {n s v : Nat} (hs : s < 2 ^ n) (hv : 8 * n ≤ v) : (part B 1 a (stands s B.detectors)).testBit v = false := by
  rw [part_bit, stands_bit, standing, Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hs (Nat.pow_le_pow_right (by decide) (by omega)))]; simp

/-- The nodes of the pairs in `E` -/
def marked (C : ByColor) (a : Nat) (E : Choice) : Nat := pick ((List.range (C.pairs a).length).map fun k => 2 ^ place C.detectors a k) E
theorem marked_bit {E : Choice} {v : Nat} : (marked C a E).testBit v = par (C.pairs a).length fun k => E k && decide (place C.detectors a k = v) := by
  rw [marked, pick_bit, List.length_map, List.length_range]
  refine par_congr fun k hk => ?_
  rw [List.getElem?_map, List.getElem?_range hk]
  show (E k && (2 ^ _).testBit v) = _
  rw [Nat.testBit_two_pow]
theorem marked_at {E : Choice} {k : Nat} (hk : k < (C.pairs a).length) : (marked C a E).testBit (place C.detectors a k) = E k := by
  rw [marked_bit, ← par_pick hk (S := E)]
  refine par_congr fun i _ => ?_
  congr 1; exact decide_eq_decide.2 (by unfold place; omega)
theorem marked_low {E : Choice} {v : Nat} (hv : v < 8 * C.detectors) : (marked C a E).testBit v = false := by
  rw [marked_bit]
  exact (par_congr fun k _ => by rw [decide_eq_false (by unfold place; omega), Bool.and_false]).trans par_false
include D ha in
theorem marked_inside {E : Choice} : marked C a E &&& mask (4 * 1 + a) B.detectors = marked C a E := by
  rw [marked, ← pick_map (f := (· &&& mask (4 * 1 + a) B.detectors)) (fun _ _ => Nat.and_xor_distrib_right ..), List.map_map]
  congr 1
  refine List.map_congr_left fun k hk => Nat.eq_of_testBit_eq fun v => ?_
  have hk := List.mem_range.1 hk; have := D.room
  show (2 ^ _ &&& _).testBit v = _
  rw [Nat.testBit_and, mask_bit, Nat.testBit_two_pow]
  by_cases e : place C.detectors a k = v
  · rw [decide_eq_true e, ← e, decide_eq_true (show place C.detectors a k < B.detectors by unfold place; omega),
      decide_eq_true (show place C.detectors a k % 8 = 4 * 1 + a by unfold place; omega)]; rfl
  · rw [decide_eq_false e, Bool.false_and]

include D ha in
/-- **The first step** -/
theorem first_iff {d : Nat} (hd : d < 2 ^ C.detectors) {E : Choice} :
    F.syndrome E = part B 0 a (stands d B.detectors) ↔ (C.pairs a).syndrome E = C.without a d := by
  have sum : F.syndrome E = part B 0 a (stands ((C.pairs a).syndrome E) B.detectors) := by
    rw [Graph.syndrome_eq, D.first_dets, Graph.syndrome_eq, ← pick_map (f := fun s => part B 0 a (stands s B.detectors)) part_stands_xor, List.map_map]; rfl
  have inside : C.without a ((C.pairs a).syndrome E) = (C.pairs a).syndrome E := Graph.syndrome_inside fun e he => D.pairs_inside e he
  rw [sum, ← first_without ha hd]
  refine ⟨fun h => Nat.eq_of_testBit_eq fun i => ?_, fun h => by rw [h]⟩
  by_cases q : i < C.detectors ∧ i % 3 ≠ a
  · have := D.room
    have := congrArg (·.testBit (8 * i + a)) h
    simp only [first_bit (B := B) ha (i := i) (by omega) q.2] at this
    exact this
  · rw [← inside, ByColor.without_bit, ByColor.without_bit, decide_eq_false q, Bool.and_false, Bool.and_false]

/-- The pairs that are left of `V` -/
def leaves (C : ByColor) (a : Nat) (V : Choice) : Choice := fun k =>
  par (C.errors.map fun e => C.without a e.dets).length fun j => V j && ((C.errors.map fun e => C.without a e.dets)[j]? == ((C.pairs a).map Edge.dets)[k]?)
theorem left_iff {E V : Choice} : C.Left a E V ↔ ∀ k < (C.pairs a).length, leaves C a V k = E k := by
  have one {k : Nat} {p : Edge} (h : (C.pairs a)[k]? = some p) : leaves C a V k = C.odd a V p.dets := by
    rw [leaves, List.length_map, ByColor.odd]
    refine par_congr fun j _ => ?_
    rw [List.getElem?_map, List.getElem?_map, h]; rfl
  exact ⟨fun h k hk => (one (List.getElem?_eq_getElem hk)).trans (h k _ (List.getElem?_eq_getElem hk)).symm,
    fun h k p hp => (h k (List.getElem?_eq_some_iff.1 hp).1).symm.trans (one hp)⟩

include D ha in
/-- **The second step** -/
theorem second_iff {d : Nat} (hd : d < 2 ^ C.detectors) {E V : Choice} (hE : (C.pairs a).syndrome E = C.without a d) :
    S.syndrome V = part B 1 a (stands d B.detectors) ^^^ marked C a E ↔ C.errors.syndrome V = d ∧ C.Left a E V := by
  have all : ∀ x ∈ C.errors.map fun e => C.without a e.dets, x = 0 ∨ x ∈ (C.pairs a).map Edge.dets := fun x hx => by
    obtain ⟨e, he, rfl⟩ := List.mem_map.1 hx; exact D.left e he
  have sum : S.syndrome V = part B 1 a (stands (C.errors.syndrome V) B.detectors) ^^^ marked C a (leaves C a V) := by
    rw [Graph.syndrome_eq, D.second_dets]
    have two := pick_add (f := fun e => part B 1 a (stands e B.detectors)) (g := fun e => mark C a (C.without a e)) (C.errors.map Edge.dets) V
    rw [List.map_map, List.map_map (f := Edge.dets) (g := fun e => mark C a _), pick_map (f := fun s => part B 1 a (stands s B.detectors)) part_stands_xor] at two
    have pairs := pick_left D.once D.nonzero (h := mark C a) (if_pos rfl) _ all V
    rw [D.marks, List.map_map] at pairs
    rw [Graph.syndrome_eq]
    exact two.trans (congrArg (_ ^^^ ·) pairs)
  have cut : C.without a (C.errors.syndrome V) = (C.pairs a).syndrome (leaves C a V) := by
    have pairs := pick_left D.once D.nonzero (h := id) rfl _ all V
    rw [List.map_id, List.map_id] at pairs
    rw [Graph.syndrome_eq, Graph.syndrome_eq, ← pick_map (f := C.without a) ByColor.without_xor, List.map_map]
    exact pairs
  have low : C.errors.syndrome V < 2 ^ C.detectors := by
    rw [Graph.syndrome_eq]; exact pick_small fun x hx => by obtain ⟨e, he, rfl⟩ := List.mem_map.1 hx; exact D.low e he
  rw [sum, left_iff]
  constructor
  · intro h
    have same : ∀ k < (C.pairs a).length, leaves C a V k = E k := fun k hk => by
      have := congrArg (·.testBit (place C.detectors a k)) h
      simp only [Nat.testBit_xor, marked_at hk, second_high (B := B) (a := a) low (v := place C.detectors a k) (by unfold place; omega),
        second_high (B := B) (a := a) hd (v := place C.detectors a k) (by unfold place; omega), Bool.false_xor] at this
      exact this
    have e : marked C a (leaves C a V) = marked C a E := pick_same fun k hk => same k (by simpa using hk)
    rw [e] at h
    have h := congrArg (· ^^^ marked C a E) h
    simp only [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero] at h
    have cut : C.without a (C.errors.syndrome V) = C.without a d := by
      rw [cut, ← hE]; exact Graph.syndrome_same same
    refine ⟨Nat.eq_of_testBit_eq fun i => ?_, same⟩
    by_cases l : i < C.detectors
    · by_cases q : i % 3 = a
      · have := D.room
        have := congrArg (·.testBit (8 * i + 4 + a)) h
        simp only [second_bit (B := B) ha (i := i) (by omega) q] at this
        exact this
      · have := congrArg (·.testBit i) cut
        simp only [ByColor.without_bit, decide_eq_true (⟨l, q⟩ : i < C.detectors ∧ i % 3 ≠ a), Bool.and_true] at this
        exact this
    · have far := Nat.pow_le_pow_right (n := 2) (by decide) (Nat.not_lt.1 l)
      rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le low far), Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le hd far)]
  · rintro ⟨e, same⟩
    rw [e, show marked C a (leaves C a V) = marked C a E from pick_same fun k hk => same k (by simpa using hk)]

include D ha in
theorem pairs_widen {E : Choice} : pairs B (widen P.length F.length E) = marked C a E := by
  have all : ∀ x : Choice, pairs B x = pick (B.graph.map fun e => if e.obs < B.detectors then 2 ^ e.obs else 0) x := fun x => Nat.eq_of_testBit_eq fun v => by
    rw [pairs_bit, pick_bit, List.length_map, ← par_and]
    refine par_congr fun e he => ?_
    rw [Board.flips, List.getElem?_map, List.getElem?_eq_getElem he]
    show (_ && (x e && decide (B.graph[e].obs = v))) = (x e && (if B.graph[e].obs < B.detectors then 2 ^ B.graph[e].obs else 0).testBit v)
    split
    · rename_i l; rw [Nat.testBit_two_pow]
      by_cases q : B.graph[e].obs = v
      · rw [← q, decide_eq_true l]; simp
      · rw [decide_eq_false q]; simp
    · rename_i l; rw [Nat.zero_testBit]
      by_cases q : B.graph[e].obs = v
      · rw [← q, decide_eq_false l]; simp
      · rw [decide_eq_false q]; simp
  rw [all, D.first.widen_sum, marked]
  congr 1
  have := congrArg (List.map fun v => if v < B.detectors then 2 ^ v else 0) D.first_flips
  rw [List.map_map, List.map_map] at this
  refine this.trans (List.map_congr_left fun k hk => ?_)
  have hk := List.mem_range.1 hk; have := D.room
  exact if_pos (by unfold place; omega)

include D ha in
/-- From the errors to the graph -/
theorem found {d : Nat} (hd : d < 2 ^ C.detectors) {E V : Choice} (h : C.Steps a d E V) :
    Found B (stands d B.detectors) a (widen P.length F.length E) (widen P'.length S.length V) := by
  constructor
  · refine D.first.wide (by rw [part, Nat.and_assoc, Nat.and_self]) ⟨(D.first_iff ha hd).2 h.first.1, fun y hy => ?_⟩
    rw [Graph.weight_map D.first_weight, Graph.weight_map D.first_weight]
    exact h.first.2 y ((D.first_iff ha hd).1 hy)
  · rw [D.pairs_widen ha]
    refine D.second.wide (by rw [Nat.and_xor_distrib_right, D.marked_inside ha, part, Nat.and_assoc, Nat.and_self]) ⟨(D.second_iff ha hd h.first.1).2 h.second, fun y hy => ?_⟩
    rw [Graph.weight_map D.second_weight, Graph.weight_map D.second_weight]
    exact h.least y ((D.second_iff ha hd h.first.1).1 hy)

include D ha in
/-- From the graph to the errors: the same weight, and the same answer -/
theorem steps {d : Nat} (hd : d < 2 ^ C.detectors) {E V : Choice} (h : Found B (stands d B.detectors) a E V) :
    C.Steps a d (fun i => E (i + P.length)) (fun i => V (i + P'.length)) ∧ B.graph.weight V = C.errors.weight (fun i => V (i + P'.length)) ∧
      B.graph.observables V = C.errors.observables fun i => V (i + P'.length) := by
  obtain ⟨best, same⟩ := D.first.narrow (by rw [part, Nat.and_assoc, Nat.and_self]) h.first
  have hE := (D.first_iff ha hd).1 best.1
  have second := h.second
  rw [show pairs B E = marked C a fun i => E (i + P.length) by
    rw [← D.pairs_widen ha]
    refine Nat.eq_of_testBit_eq fun v => ?_
    rw [pairs_bit, pairs_bit]; congr 1
    exact par_congr fun i hi => by rw [same i hi]] at second
  obtain ⟨best', same'⟩ := D.second.narrow (by rw [Nat.and_xor_distrib_right, D.marked_inside ha, part, Nat.and_assoc, Nat.and_self]) second
  refine ⟨⟨⟨hE, fun y hy => ?_⟩, (D.second_iff ha hd hE).1 best'.1, fun W hW => ?_⟩, ?_, ?_⟩
  · have := best.2 y ((D.first_iff ha hd).2 hy)
    rwa [Graph.weight_map D.first_weight, Graph.weight_map D.first_weight] at this
  · have := best'.2 W ((D.second_iff ha hd hE).2 hW)
    rwa [Graph.weight_map D.second_weight, Graph.weight_map D.second_weight] at this
  · rw [Graph.weight_same same', D.second.widen_weight, Graph.weight_map D.second_weight]
  · rw [Graph.observables_same same', D.second.widen_observables, Graph.observables_eq, Graph.observables_eq, D.second_flips]
end Drawing

/-- For each color -/
def DrawnFrom (C : ByColor) (B : Board) : Prop := ∀ a < 3, ∃ P F R P' S R', Drawing C B a P F R P' S R'

/-- **What the errors allow, the graph allows.** -/
theorem DrawnFrom.chosen {C : ByColor} {B : Board} (D : DrawnFrom C B) {d c : Nat} (hd : d < 2 ^ C.detectors) (h : C.Answer d c) : ∃ w, Chosen B (stands d B.detectors) 3 w c := by
  obtain ⟨E, V, steps, a, ha, least, rfl⟩ := h
  have each (b : Nat) : ∃ E' V', b < 3 → Found B (stands d B.detectors) b E' V' ∧ B.graph.weight V' = C.errors.weight (V b) ∧ B.graph.observables V' = C.errors.observables (V b) := by
    by_cases hb : b < 3
    · obtain ⟨P, F, R, P', S, R', D⟩ := D b hb
      exact ⟨_, _, fun _ => ⟨D.found hb hd (steps b hb), by rw [D.second.widen_weight, Graph.weight_map D.second_weight],
        by rw [D.second.widen_observables, Graph.observables_eq, Graph.observables_eq, D.second_flips]⟩⟩
    · exact ⟨quiet, quiet, fun h => absurd h hb⟩
  refine ⟨_, fun b => (each b).choose, fun b => (each b).choose_spec.choose, fun b hb => ((each b).choose_spec.choose_spec hb).1, a, ha, rfl, ?_, fun b hb => ?_⟩
  · exact ((each a).choose_spec.choose_spec ha).2.2.symm
  · rw [((each a).choose_spec.choose_spec ha).2.1, ((each b).choose_spec.choose_spec hb).2.1]; exact least b hb

/-- **What the graph allows, the errors allow.** -/
theorem DrawnFrom.answer {C : ByColor} {B : Board} (D : DrawnFrom C B) {d w c : Nat} (hd : d < 2 ^ C.detectors) (h : Chosen B (stands d B.detectors) 3 w c) : C.Answer d c := by
  obtain ⟨E, V, found, a, ha, -, rfl, least⟩ := h
  have each (b : Nat) : ∃ E' V', b < 3 → C.Steps b d E' V' ∧ B.graph.weight (V b) = C.errors.weight V' ∧ B.graph.observables (V b) = C.errors.observables V' := by
    by_cases hb : b < 3
    · obtain ⟨P, F, R, P', S, R', D⟩ := D b hb
      exact ⟨_, _, fun _ => D.steps hb hd (found b hb)⟩
    · exact ⟨quiet, quiet, fun h => absurd h hb⟩
  refine ⟨fun b => (each b).choose, fun b => (each b).choose_spec.choose, fun b hb => ((each b).choose_spec.choose_spec hb).1, a, ha, fun b hb => ?_, ?_⟩
  · rw [← ((each a).choose_spec.choose_spec ha).2.1, ← ((each b).choose_spec.choose_spec hb).2.1]; exact least b hb
  · exact ((each a).choose_spec.choose_spec ha).2.2
end IR.Named.Color
end DecoderProof
