import DecoderProof.Laid
/-!
# The memory for a large graph

`Board.near d` looks up every edge by its number, and each time Lean walks through the list of edges to it.  For 648 edges and 252 detectors these are 50 million steps.  Here the
lists of edges stand in the file, and Lean checks them (`nearOk`): each list rises, and one large number, with a bit for each detector and each edge, is the same for the graph and
for the lists.  This takes a few steps for each end of an edge.  The results are the same, for every graph.
-/
namespace DecoderProof.IR.Named

/-! ## One bit for each detector and each edge -/

/-- The bits of the edge `e`, if there are `n` edges, and the bits `r`. -/
def endBits (n e : Nat) : List Nat → Nat → Nat
  | [], r => r
  | d :: l, r => 2 ^ (d * n + e) ||| endBits n e l r
/-- The bits of the graph, where the first edge has the number `e`. -/
def graphBits (n : Nat) : Nat → Graph → Nat
  | _, [] => 0
  | e, g :: G => endBits n e g.D (graphBits n (e + 1) G)
/-- The bits of the detector `d`, and the bits `r`. -/
def rowBits (n d : Nat) : List Nat → Nat → Nat
  | [], r => r
  | e :: l, r => 2 ^ (d * n + e) ||| rowBits n d l r
/-- The bits of these lists, where the first one belongs to the detector `d`. -/
def listBits (n : Nat) : Nat → List (List Nat) → Nat
  | _, [] => 0
  | d, l :: N => rowBits n d l (listBits n (d + 1) N)
/-- Each number is larger than the one before, and all are below `n`. -/
def rises (n : Nat) : List Nat → Bool
  | [] => true
  | [a] => Nat.blt a n
  | a :: b :: l => Nat.blt a b && rises n (b :: l)

/-- These are the lists `g.near[0]`, `g.near[1]`, … -/
def Board.nearOk (B : Board) (N : List (List Nat)) : Bool :=
  let n := B.graph.length
  N.all (rises n) && Nat.beq (graphBits n 0 B.graph) (listBits n 0 N)

theorem endBits_right {n e i : Nat} : ∀ {l : List Nat} {r : Nat}, (endBits n e l r).testBit i = true ↔ (∃ d ∈ l, d * n + e = i) ∨ r.testBit i = true
  | [], r => by simp [endBits]
  | d :: l, r => by
    rw [endBits, Nat.testBit_or, Bool.or_eq_true, Nat.testBit_two_pow, decide_eq_true_eq, endBits_right]
    simp only [List.mem_cons, exists_eq_or_imp, or_assoc]

theorem rowBits_right {n d i : Nat} : ∀ {l : List Nat} {r : Nat}, (rowBits n d l r).testBit i = true ↔ (∃ e ∈ l, d * n + e = i) ∨ r.testBit i = true
  | [], r => by simp [rowBits]
  | e :: l, r => by
    rw [rowBits, Nat.testBit_or, Bool.or_eq_true, Nat.testBit_two_pow, decide_eq_true_eq, rowBits_right]
    simp only [List.mem_cons, exists_eq_or_imp, or_assoc]

theorem graphBits_right {n i : Nat} : ∀ {G : Graph} {e : Nat}, (graphBits n e G).testBit i = true ↔ ∃ j g, G[j]? = some g ∧ ∃ d ∈ g.D, d * n + (e + j) = i
  | [], e => by simp [graphBits]
  | g :: G, e => by
    rw [graphBits, endBits_right, graphBits_right]
    constructor
    · rintro (⟨d, hd, h⟩ | ⟨j, g', hg, d, hd, h⟩)
      · exact ⟨0, g, rfl, d, hd, h⟩
      · exact ⟨j + 1, g', hg, d, hd, by omega⟩
    · rintro ⟨j, g', hg, d, hd, h⟩
      cases j with
      | zero => obtain rfl : g = g' := by simpa using hg
                exact .inl ⟨d, hd, h⟩
      | succ j => exact .inr ⟨j, g', by simpa using hg, d, hd, by omega⟩

theorem listBits_right {n i : Nat} : ∀ {N : List (List Nat)} {d : Nat}, (listBits n d N).testBit i = true ↔ ∃ j l, N[j]? = some l ∧ ∃ e ∈ l, (d + j) * n + e = i
  | [], d => by simp [listBits]
  | l :: N, d => by
    rw [listBits, rowBits_right, listBits_right]
    constructor
    · rintro (⟨e, he, h⟩ | ⟨j, l', hl, e, he, h⟩)
      · exact ⟨0, l, rfl, e, he, h⟩
      · exact ⟨j + 1, l', hl, e, he, by rw [show d + (j + 1) = d + 1 + j by omega]; exact h⟩
    · rintro ⟨j, l', hl, e, he, h⟩
      cases j with
      | zero => obtain rfl : l = l' := by simpa using hl
                exact .inl ⟨e, he, h⟩
      | succ j => exact .inr ⟨j, l', by simpa using hl, e, he, by rw [show d + 1 + j = d + (j + 1) by omega]; exact h⟩

theorem rises_right {n : Nat} : ∀ {l : List Nat}, rises n l = true → l.Pairwise (· < ·) ∧ ∀ a ∈ l, a < n
  | [], _ => ⟨.nil, by simp⟩
  | [a], h => ⟨List.pairwise_singleton _ _, by rw [rises, Nat.blt_eq] at h; simpa using h⟩
  | a :: b :: l, h => by
    rw [rises, Bool.and_eq_true, Nat.blt_eq] at h
    obtain ⟨p, q⟩ := rises_right h.2
    refine ⟨List.pairwise_cons.2 ⟨fun c hc => ?_, p⟩, fun c hc => ?_⟩
    · rcases List.mem_cons.1 hc with rfl | hc
      · exact h.1
      · exact Nat.lt_trans h.1 (List.rel_of_pairwise_cons p hc)
    · rcases List.mem_cons.1 hc with rfl | hc
      · exact Nat.lt_trans h.1 (q b (List.mem_cons_self ..))
      · exact q c hc

/-- Two lists that rise and have the same numbers are the same. -/
theorem same_rising : ∀ {a b : List Nat}, a.Pairwise (· < ·) → b.Pairwise (· < ·) → (∀ x, x ∈ a ↔ x ∈ b) → a = b
  | [], [], _, _, _ => rfl
  | [], y :: b, _, _, h => absurd ((h y).2 (List.mem_cons_self ..)) (List.not_mem_nil)
  | x :: a, [], _, _, h => absurd ((h x).1 (List.mem_cons_self ..)) (List.not_mem_nil)
  | x :: a, y :: b, ha, hb, h => by
    have ha' := List.pairwise_cons.1 ha
    have hb' := List.pairwise_cons.1 hb
    have e : x = y := by
      rcases List.mem_cons.1 ((h x).1 (List.mem_cons_self ..)) with e | e
      · exact e
      · rcases List.mem_cons.1 ((h y).2 (List.mem_cons_self ..)) with f | f
        · exact f.symm
        · have := ha'.1 y f; have := hb'.1 x e; omega
    subst e
    rw [same_rising ha'.2 hb'.2 fun z => ?_]
    constructor
    · intro m
      rcases List.mem_cons.1 ((h z).1 (List.mem_cons_of_mem _ m)) with e | e
      · have := ha'.1 z m; omega
      · exact e
    · intro m
      rcases List.mem_cons.1 ((h z).2 (List.mem_cons_of_mem _ m)) with e | e
      · have := hb'.1 z m; omega
      · exact e

variable {B : Board} {N : List (List Nat)}

theorem Board.near_mem {d e : Nat} : e ∈ B.near d ↔ ∃ g, B.graph[e]? = some g ∧ d ∈ g.D := by
  rw [Board.near, List.mem_filter, List.mem_range, Board.ends]
  constructor
  · rintro ⟨h, c⟩
    rw [List.getElem?_eq_getElem h] at c
    exact ⟨_, List.getElem?_eq_getElem h, by simpa using c⟩
  · rintro ⟨g, hg, hd⟩
    obtain ⟨h, _⟩ := List.getElem?_eq_some_iff.1 hg
    exact ⟨h, by rw [hg]; simpa using hd⟩

/-- **The lists of the file are those of the graph.** -/
theorem Board.near_is (ok : B.nearOk N = true) (d : Nat) : B.near d = N.getD d [] := by
  simp only [Board.nearOk, Bool.and_eq_true, List.all_eq_true, Nat.beq_eq] at ok
  obtain ⟨up, same⟩ := ok
  have row : rises B.graph.length (N.getD d []) = true := by
    rw [List.getD_eq_getElem?_getD]
    cases h : N[d]? with
    | none => rfl
    | some l => exact up l (List.mem_of_getElem? h)
  obtain ⟨r1, r2⟩ := rises_right row
  refine same_rising ((List.pairwise_lt_range).filter _) r1 fun e => ?_
  have bit := graphBits_right (n := B.graph.length) (i := d * B.graph.length + e) (G := B.graph) (e := 0)
  rw [same, listBits_right] at bit
  -- `d·n + e` says what `d` and `e` are
  have apart : ∀ {a b c : Nat}, b < B.graph.length → c < B.graph.length → ∀ {d' : Nat}, a * B.graph.length + b = d' * B.graph.length + c → a = d' ∧ b = c := fun {a b c} hb hc {d'} h => by
    have e1 := congrArg (· % B.graph.length) h
    have e2 := congrArg (· / B.graph.length) h
    simp only [Nat.mul_add_mod_self_right, Nat.mod_eq_of_lt hb, Nat.mod_eq_of_lt hc] at e1
    simp only [Nat.mul_comm _ B.graph.length, Nat.mul_add_div (by omega : 0 < B.graph.length), Nat.div_eq_of_lt hb, Nat.div_eq_of_lt hc, Nat.add_zero] at e2
    exact ⟨e2, e1⟩
  constructor
  · intro h
    obtain ⟨g, hg, hd⟩ := Board.near_mem.1 h
    obtain ⟨le, _⟩ := List.getElem?_eq_some_iff.1 hg
    obtain ⟨j, l, hl, e', he', eq⟩ := bit.2 ⟨e, g, hg, d, hd, by omega⟩
    rw [Nat.zero_add] at eq
    have := (rises_right (up l (List.mem_of_getElem? hl))).2 e' he'
    obtain ⟨rfl, rfl⟩ := apart this le eq
    rw [List.getD_eq_getElem?_getD, hl]; exact he'
  · intro h
    have le := r2 e h
    rw [List.getD_eq_getElem?_getD] at h
    cases hl : N[d]? with
    | none => rw [hl] at h; exact absurd h List.not_mem_nil
    | some l =>
      rw [hl] at h
      obtain ⟨j, g, hg, d', hd', eq⟩ := bit.1 ⟨d, l, hl, e, h, by rw [Nat.zero_add]⟩
      obtain ⟨lj, _⟩ := List.getElem?_eq_some_iff.1 hg
      rw [Nat.zero_add] at eq
      obtain ⟨rfl, rfl⟩ := apart lj le eq
      exact Board.near_mem.2 ⟨g, hg, hd'⟩

/-! ## The memory, with these lists -/

/-- All lists of one kind. -/
def Board.lists (B : Board) (N : List (List Nat)) (near : Bool) : List (List Nat) := bif near then N else B.graph.map Edge.D

theorem Board.lists_eq (ok : B.nearOk N = true) (size : N.length = B.detectors) (near : Bool) : (List.range (B.rows near)).map (B.list near) = B.lists N near := by
  cases near
  · show (List.range B.graph.length).map B.ends = B.graph.map Edge.D
    refine List.ext_getElem (by simp) fun i h _ => ?_
    have h : i < B.graph.length := by simpa using h
    rw [List.getElem_map, List.getElem_map, List.getElem_range, Board.ends, List.getElem?_eq_getElem h]; rfl
  · show (List.range B.detectors).map B.near = N
    refine List.ext_getElem (by simp [size]) fun i h h' => ?_
    rw [List.getElem_map, List.getElem_range, Board.near_is ok, List.getD_eq_getElem?_getD, List.getElem?_eq_getElem h']; rfl

/-- `content`, with these lists. -/
def contentQuick (M : Plan) (B : Board) (N : List (List Nat)) (s : Nat) : Key → List Nat
  | .list near => let ls := B.lists N near
    heads (s + ls.length + 1) ls ++ ls.flatten
  | k => content M B s k

/-- `lay`, with these lists. -/
def layQuick (M : Plan) (B : Board) (N : List (List Nat)) : Nat → List Key → List (Nat × List Nat)
  | _, [] => []
  | s, k :: ks => let c := contentQuick M B N s k
    (s, c) :: layQuick M B N (s + c.length) ks

/-- `tables`, with these lists. -/
def tablesQuick (M : Plan) (B : Board) (N : List (List Nat)) (turns : Nat) : List Nat :=
  let l := layQuick M B N M.keys.length M.keys
  let r := (l.map (·.2)).flatten
  List.zipWith (fun k (p : Nat × List Nat) => cellOf B turns (M.keys.length + r.length) k p.1) M.keys l ++ r

theorem content_quick {M : Plan} (ok : B.nearOk N = true) (size : N.length = B.detectors) {s : Nat} : ∀ k, content M B s k = contentQuick M B N s k
  | .list near => by
    show heads (s + ((List.range (B.rows near)).map (B.list near)).length + 1) _ ++ _ = heads (s + (B.lists N near).length + 1) _ ++ _
    rw [Board.lists_eq ok size]
  | .array _ | .weight | .flips | .turns | .total | .syndrome | .size _ | .variable _ => rfl

theorem lay_quick {M : Plan} (ok : B.nearOk N = true) (size : N.length = B.detectors) : ∀ {ks : List Key} {s : Nat}, lay M B s ks = layQuick M B N s ks
  | [], _ => rfl
  | k :: ks, s => by rw [lay, layQuick, content_quick ok size, lay_quick ok size]

/-- **The same memory.** -/
theorem tables_quick (ok : B.nearOk N = true) (size : N.length = B.detectors) (M : Plan) (turns : Nat) : tables M B turns = tablesQuick M B N turns := by
  rw [tables, rest, lay_quick ok size, tablesQuick]

/-- `Size.val`, with these lists. -/
def Size.quick (B : Board) (N : List (List Nat)) : Size → Nat
  | .num n => n
  | .edges => B.graph.length
  | .detectors => B.detectors
  | .observables => B.observables
  | .longest near => ((B.lists N near).map List.length).foldl max 0
  | .add a b => a.quick B N + b.quick B N
  | .sub a b | .over a b => a.quick B N - b.quick B N
  | .mul a b => a.quick B N * b.quick B N
  | .pow a b => a.quick B N ^ b.quick B N

theorem Size.val_quick (ok : B.nearOk N = true) (size : N.length = B.detectors) : ∀ s : Size, s.val B = s.quick B N
  | .num _ | .edges | .detectors | .observables => rfl
  | .longest near => by rw [Size.val, Size.quick, ← Board.lists_eq ok size, List.map_map]; rfl
  | .add a b => by rw [Size.val, Size.quick, a.val_quick ok size, b.val_quick ok size]
  | .sub a b => by rw [Size.val, Size.quick, a.val_quick ok size, b.val_quick ok size]
  | .over a b => by rw [Size.val, Size.quick, a.val_quick ok size, b.val_quick ok size]
  | .mul a b => by rw [Size.val, Size.quick, a.val_quick ok size, b.val_quick ok size]
  | .pow a b => by rw [Size.val, Size.quick, a.val_quick ok size, b.val_quick ok size]
end DecoderProof.IR.Named
