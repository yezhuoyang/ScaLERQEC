import LogicalQ.FewTimes
/-!
# What every decoder answers in the cases with few errors

`near(s)` are the sets `C` of edges with `∂C = s` that are at most `δ` heavier than any other one.  A decoder that answers `L(C)` for one of them has to answer `a` if there is

* a set `C′` with `∂C′ = s` and `L(C′) = a`, and
* no set `C` with `∂C = s` and the other `L(C)` that is as light as `C′` plus `δ`, or has fewer edges than `C′`.

Of each edge two whole numbers are known, `lo + μ ≤ K·weight ≤ hi + μ`, with one `μ ≥ 0` for all edges: a smaller `p′` makes `μ` larger.  This is why the number of edges counts, too, and then the
answer holds for all `p′` at once.  All this is about the graph.  The kernel searches it with `Few.lightest`, and runs no decoder.

The answers stand in a tree: at the last bits `w` of `s` the number `a + 2·c`, where the digits of `c` name the edges of `C′`.
-/
namespace LogicalQ.FewTimes
open Noise hiding Kind Choice
open Noise.Curves
open DecoderProof (Graph Choice)
open LerProof.Syndromes (Kind Sub)
open Few (nth)

/-! ## Sets of edges as numbers -/

/-- The edges: the weight, and what the edge flips, the detectors and then `L` as the bit `D` -/
def lines (D : ℕ) (G : Graph) (l : List ℕ) : Kind := (G.zip l).map fun x => (x.2, x.1.dets ^^^ x.1.obs <<< D)
/-- What the edges in `x` flip together -/
def flipped (D : ℕ) (G : Graph) (x : Choice) : ℕ := G.syndrome x ^^^ G.observables x <<< D
/-- Each edge counts once. -/
def ones (E : Kind) : Kind := E.map fun a => (1, a.2)
/-- What the edges in `x` cost together -/
noncomputable def cost : Graph → (ℕ → ℝ) → Choice → ℝ
  | [], _, _ => 0
  | _ :: G, r, x => (if x 0 then r 0 else 0) + cost G (fun i => r (i + 1)) fun i => x (i + 1)
theorem cost_eq (r : ℕ → ℝ) (x : Choice) : ∀ (G : Graph) (k : ℕ), ((G.zipIdx k).map fun e => if x e.2 then r e.2 else 0).sum = cost G (fun i => r (k + i)) fun i => x (k + i)
  | [], _ => rfl
  | g :: G, k => by
    rw [List.zipIdx_cons, List.map_cons, List.sum_cons, cost_eq r x G (k + 1), cost]
    simp only [Nat.add_zero, Nat.add_assoc, Nat.add_comm 1]
theorem cost_mul (c : ℝ) : ∀ (G : Graph) (r : ℕ → ℝ) (x : Choice), cost G (fun i => c * r i) x = c * cost G r x
  | [], _, _ => (mul_zero c).symm
  | g :: G, r, x => by rw [cost, cost, cost_mul c G]; split_ifs <;> ring

/-- `lo + μ ≤ r ≤ hi + μ` for each edge -/
def Between (μ : ℝ) : List (ℕ × ℕ) → (ℕ → ℝ) → Prop
  | [], _ => True
  | a :: l, r => (a.1 + μ ≤ r 0 ∧ r 0 ≤ a.2 + μ) ∧ Between μ l fun i => r (i + 1)
theorem between_of {μ : ℝ} {r : ℕ → ℝ} : ∀ {l : List (ℕ × ℕ)} {k : ℕ}, (∀ e ∈ l.zipIdx k, (e.1.1 : ℝ) + μ ≤ r e.2 ∧ r e.2 ≤ e.1.2 + μ) → Between μ l fun i => r (k + i)
  | [], _, _ => trivial
  | a :: l, k, h => by
    rw [List.zipIdx_cons] at h
    obtain ⟨here, h⟩ := List.forall_mem_cons.1 h
    refine ⟨here, ?_⟩
    have := between_of h
    simpa only [Nat.add_assoc, Nat.add_comm 1] using this

theorem flipped_nil {D : ℕ} {x : Choice} : flipped D [] x = 0 := by simp [flipped, Graph.syndrome, Graph.observables]
theorem xor_last (a b c : ℕ) : a ^^^ b ^^^ c = a ^^^ c ^^^ b := by rw [Nat.xor_assoc, Nat.xor_comm b, ← Nat.xor_assoc]
theorem flipped_cons {D : ℕ} (g : DecoderProof.Edge) (G : Graph) (x : Choice) : flipped D (g :: G) x = (if x 0 then g.dets ^^^ g.obs <<< D else 0) ^^^ flipped D G fun i => x (i + 1) := by
  rw [flipped, flipped, Graph.syndrome, Graph.observables, Nat.shiftLeft_xor_distrib]
  split_ifs
  · rw [Nat.xor_assoc, Nat.xor_assoc, ← Nat.xor_assoc (g.obs <<< D), Nat.xor_comm (g.obs <<< D) (Graph.syndrome _ _), Nat.xor_assoc]
  · rw [Nat.zero_shiftLeft, Nat.zero_xor, Nat.zero_xor, Nat.zero_xor]

/-- **Of every set the weight and the number of edges are known from below.** -/
theorem set_costs {D : ℕ} {μ : ℝ} : ∀ {G : Graph} {l : List (ℕ × ℕ)}, G.length = l.length → ∀ {r : ℕ → ℝ}, Between μ l r → ∀ x,
    ∃ w n, Sub (lines D G (l.map (·.1))) (flipped D G x) w ∧ Sub (ones (lines D G (l.map (·.1)))) (flipped D G x) n ∧ (w : ℝ) + μ * n ≤ cost G r x
  | [], [], _, r, _, x => ⟨0, 0, by rw [flipped_nil]; exact .nil, by rw [flipped_nil]; exact .nil, by simp [cost]⟩
  | g :: G, a :: l, long, r, h, x => by
    obtain ⟨w, n, s, s', le⟩ := set_costs (Nat.succ.inj long) h.2 fun i => x (i + 1)
    rw [flipped_cons, cost, Nat.xor_comm]
    cases x 0 with
    | false => exact ⟨w, n, by simpa using Sub.skip s, by simpa using Sub.skip s', by simpa using le⟩
    | true =>
      refine ⟨w + a.1, n + 1, Sub.take (a := (a.1, _)) s, Sub.take (a := (1, _)) s', ?_⟩
      have := h.1.1
      push_cast; rw [if_pos rfl]; linarith

/-- **One edge more or less**: the set flips what the edge flips, and costs at most what the edge costs. -/
theorem set_toggle {D g : ℕ} {μ : ℝ} (μ0 : 0 ≤ μ) {a : ℕ × ℕ} : ∀ {G : Graph} {l : List (ℕ × ℕ)}, G.length = l.length → (∀ e ∈ l, e.2 ≤ e.1 + g) → ∀ {r : ℕ → ℝ}, Between μ l r →
    a ∈ lines D G (l.map (·.1)) → ∀ x, ∃ y, flipped D G y = flipped D G x ^^^ a.2 ∧ cost G r y ≤ cost G r x + (a.1 + g + μ)
  | [], [], _, _, r, _, mem, _ => by simp [lines] at mem
  | e :: G, b :: l, long, gap, r, h, mem, x => by
    obtain ⟨here, gap⟩ := List.forall_mem_cons.1 gap
    rcases List.mem_cons.1 mem with rfl | mem
    · refine ⟨DecoderProof.cons (!x 0) fun i => x (i + 1), ?_, ?_⟩
      · rw [flipped_cons, flipped_cons]
        show (if (!x 0) = true then _ else 0) ^^^ flipped D G (fun i => x (i + 1)) = _ ^^^ (e.dets ^^^ e.obs <<< D)
        rw [xor_last]
        cases x 0 <;> simp
      · show (if (!x 0) = true then r 0 else 0) + cost G _ (fun i => x (i + 1)) ≤ _
        rw [cost]
        have l1 := h.1.1
        have l2 := h.1.2
        have : (b.2 : ℝ) ≤ b.1 + g := by exact_mod_cast here
        have b0 : (0 : ℝ) ≤ b.1 := Nat.cast_nonneg _
        have g0 : (0 : ℝ) ≤ g := Nat.cast_nonneg _
        show _ ≤ _ + ((b.1 : ℝ) + g + μ)
        cases x 0 <;> simp <;> linarith
    · obtain ⟨y, flips, le⟩ := set_toggle μ0 (Nat.succ.inj long) gap h.2 mem fun i => x (i + 1)
      refine ⟨DecoderProof.cons (x 0) y, ?_, ?_⟩
      · rw [flipped_cons, flipped_cons]
        show (if x 0 = true then _ else 0) ^^^ flipped D G y = _
        rw [flips, Nat.xor_assoc]
      · show (if x 0 = true then r 0 else 0) + cost G _ y ≤ _
        rw [cost]; linarith

/-! ## The bits in another order

The kernel remembers what it has calculated, and it finds a number by its last 64 bits.  All patterns of the kept shots have 0 for the first bits of `d`.  If there are more than 64 of them, thousands of
numbers look the same.  So the bits from `r` on come first here, with `L`, and the others behind them.  Any `r` is good for the proof.  Measured for 400,000 steps: 0.25 ms for each step if at most 2
numbers look the same on average, and 1.7 ms if 8 do. -/

def turn (first k v : ℕ) : ℕ := Nat.xor (Nat.shiftRight v first) (Nat.shiftLeft (Nat.mod v (Nat.pow 2 first)) k)
theorem turn_xor (first k a b : ℕ) : turn first k (a ^^^ b) = turn first k a ^^^ turn first k b := by
  show (a ^^^ b) >>> first ^^^ ((a ^^^ b) % 2 ^ first) <<< k = (a >>> first ^^^ (a % 2 ^ first) <<< k) ^^^ (b >>> first ^^^ (b % 2 ^ first) <<< k)
  rw [Nat.shiftRight_xor_distrib, Nat.xor_mod_two_pow, Nat.shiftLeft_xor_distrib, ← Nat.xor_assoc, ← Nat.xor_assoc, xor_last (a >>> first) (b >>> first)]
theorem turn_zero (first k : ℕ) : turn first k 0 = 0 := by
  show 0 >>> first ^^^ (0 % 2 ^ first) <<< k = 0
  simp
/-- Nothing gets lost. -/
theorem turn_same {first k a b : ℕ} (ha : a < 2 ^ (first + k)) (hb : b < 2 ^ (first + k)) (h : turn first k a = turn first k b) : a = b := by
  have parts {v : ℕ} (hv : v < 2 ^ (first + k)) : turn first k v % 2 ^ k = v / 2 ^ first ∧ turn first k v / 2 ^ k = v % 2 ^ first := by
    have less : v / 2 ^ first < 2 ^ k := Nat.div_lt_of_lt_mul (by rwa [← pow_add])
    have e : turn first k v = v / 2 ^ first ^^^ (v % 2 ^ first) <<< k := by rw [← Nat.shiftRight_eq_div_pow]; rfl
    constructor
    · rw [e, Nat.xor_mod_two_pow, Nat.shiftLeft_eq, Nat.mul_mod_left, Nat.xor_zero, Nat.mod_eq_of_lt less]
    · rw [e, Nat.xor_div_two_pow, Nat.shiftLeft_eq, Nat.mul_div_cancel _ (Nat.two_pow_pos k), Nat.div_eq_of_lt less, Nat.zero_xor]
  have q : a / 2 ^ first = b / 2 ^ first := by rw [← (parts ha).1, ← (parts hb).1, h]
  have m : a % 2 ^ first = b % 2 ^ first := by rw [← (parts ha).2, ← (parts hb).2, h]
  rw [← Nat.div_add_mod a (2 ^ first), ← Nat.div_add_mod b (2 ^ first), q, m]
/-- The edges with their bits in this order -/
def turned (first k : ℕ) (E : Kind) : Kind := E.map fun a => (a.1, turn first k a.2)
theorem turned_sub {first k : ℕ} {E : Kind} {v w : ℕ} (s : Sub E v w) : Sub (turned first k E) (turn first k v) w := by
  induction s with
  | nil => rw [turn_zero]; exact .nil
  | skip s ih => exact .skip ih
  | @take a E v w s ih => rw [turn_xor]; exact Sub.take (a := (a.1, turn first k a.2)) ih
theorem ones_turned (first k : ℕ) (E : Kind) : ones (turned first k E) = turned first k (ones E) := by simp only [ones, turned, List.map_map, Function.comp_def]

/-! ## The edges of each bit -/

/-- The kernel computes all these numbers first. -/
noncomputable def normK (E : Kind) : (Kind → Bool) → Bool :=
  List.rec (motive := fun _ => (Kind → Bool) → Bool) (fun k => k []) (fun a _ ih k => force a.1 fun w => force a.2 fun v => ih fun l => k ((w, v) :: l)) E
theorem normK_eq (E : Kind) (k : Kind → Bool) : normK E k = k E := by
  induction E generalizing k with
  | nil => rfl
  | cons a E ih =>
    change force a.1 (fun w => force a.2 fun v => normK E fun l => k ((w, v) :: l)) = _
    rw [force_eq, force_eq, ih]
/-- The entries of `T` are the edges that flip the bits `b`, `b + 1`, …, the lightest ones first. -/
def rowsOk (E : Kind) : ℕ → List Kind → Bool
  | _, [] => true
  | b, c :: T => decide (c.Pairwise fun a a' => a.1 ≤ a'.1) && (c.isPerm (E.filter fun a => a.2.testBit b) && rowsOk E (b + 1) T)
theorem rowsOk_right {E : Kind} : ∀ {T : List Kind} {b : ℕ}, rowsOk E b T = true → ∀ i, (nth T i).Pairwise (fun a a' => a.1 ≤ a'.1) ∧
    (i < T.length → (nth T i).Perm (E.filter fun a => a.2.testBit (b + i))) ∧ (T.length ≤ i → nth T i = [])
  | [], _, _, i => ⟨.nil, nofun, fun _ => rfl⟩
  | c :: T, b, h, i => by
    simp only [rowsOk, Bool.and_eq_true, decide_eq_true_eq, List.isPerm_iff] at h
    cases i with
    | zero => exact ⟨h.1, fun _ => h.2.1, nofun⟩
    | succ i =>
      obtain ⟨a, p, z⟩ := rowsOk_right h.2.2 i
      exact ⟨a, fun lt => by have := p (Nat.lt_of_succ_lt_succ lt); rwa [Nat.add_assoc, Nat.add_comm 1] at this, fun le => z (Nat.le_of_succ_le_succ le)⟩
theorem listed_of {m : ℕ} {E : Kind} {T : List Kind} (rows : rowsOk E 0 T = true) (all : (E.all fun a => Nat.ble m a.1 && Nat.blt a.2 (2 ^ T.length)) = true) : Few.Listed m E T := by
  simp only [List.all_eq_true, Bool.and_eq_true, Nat.ble_eq, Nat.blt_eq] at all
  refine ⟨fun a ha => (all a ha).1, fun a ha b bit => ?_, fun b a ha => ?_, fun b => (rowsOk_right rows b).1⟩
  · have hb : b < T.length := by
      by_contra ge
      rw [Nat.testBit_lt_two_pow ((all a ha).2.trans_le (Nat.pow_le_pow_right two_pos (not_lt.1 ge)))] at bit; cases bit
    exact ((rowsOk_right rows b).2.1 hb).mem_iff.2 (List.mem_filter.2 ⟨ha, by rw [Nat.zero_add]; exact bit⟩)
  · rcases Nat.lt_or_ge b T.length with hb | hb
    · exact (List.mem_filter.1 (((rowsOk_right rows b).2.1 hb).mem_iff.1 ha)).1
    · rw [(rowsOk_right rows b).2.2 hb] at ha; cases ha

/-! ## Two searches -/

/-- No set of fewer than so many edges flips `v`. -/
noncomputable def fewer (T : List Kind) : ℕ → ℕ → Bool :=
  Nat.rec (motive := fun _ => ℕ → Bool) (fun _ => true) fun _ ih v => Bool.rec (motive := fun _ => Bool)
    (List.rec (motive := fun _ => Bool) true (fun a _ r => Bool.rec (motive := fun _ => Bool) false r (force (Nat.xor v a.2) ih)) (nth T (Nat.log2 v))) false (Nat.beq v 0)
theorem fewer_right {m : ℕ} {E : Kind} {T : List Kind} (h : Few.Listed m E T) : ∀ {n v : ℕ}, fewer T n v = true → ∀ {w}, Sub (ones E) v w → n ≤ w
  | 0, _, _, _, _ => Nat.zero_le _
  | n + 1, v, ok, w, s => by
    change Bool.rec (motive := fun _ => Bool) (List.rec (motive := fun _ => Bool) true (fun a _ r => Bool.rec (motive := fun _ => Bool) false r (force (Nat.xor v a.2) (fewer T n))) (nth T (Nat.log2 v))) false (Nat.beq v 0) = true at ok
    cases e : Nat.beq v 0 with
    | true => rw [e] at ok; cases ok
    | false =>
      rw [e] at ok
      have pos : v ≠ 0 := fun h => by rw [h] at e; cases e
      have all (l : Kind) (ok : List.rec (motive := fun _ => Bool) true (fun a _ r => Bool.rec (motive := fun _ => Bool) false r (force (Nat.xor v a.2) (fewer T n))) l = true) : ∀ a ∈ l, fewer T n (v ^^^ a.2) = true := by
        induction l with
        | nil => exact nofun
        | cons a l ih =>
          change Bool.rec (motive := fun _ => Bool) false _ (force (v ^^^ a.2) (fewer T n)) = true at ok
          rw [force_eq] at ok
          cases e : fewer T n (v ^^^ a.2) with
          | false => rw [e] at ok; cases ok
          | true => rw [e] at ok; exact List.forall_mem_cons.2 ⟨e, ih ok⟩
      obtain ⟨a, mem, bit, u, s', is⟩ := Few.Sub.without s (Nat.testBit_log2 pos)
      obtain ⟨b, hb, rfl⟩ := List.mem_map.1 mem
      have := fewer_right h (all _ ok b (h.all b hb _ bit)) s'
      dsimp only at is; omega

/-- Entry `j` of this list, if there is one -/
noncomputable def entryK (row : Kind) : ℕ → (ℕ × ℕ → Bool) → Bool :=
  List.rec (motive := fun _ => ℕ → (ℕ × ℕ → Bool) → Bool) (fun _ _ => false) (fun a _ ih j k => Nat.rec (motive := fun _ => Bool) (k a) (fun j _ => ih j k) j) row
theorem entryK_right : ∀ {row : Kind} {j : ℕ} {k : ℕ × ℕ → Bool}, entryK row j k = true → ∃ a ∈ row, k a = true
  | [], _, _, h => by cases h
  | a :: _, 0, _, h => ⟨a, .head _, h⟩
  | a :: row, j + 1, k, h => by
    obtain ⟨b, hb, h⟩ := entryK_right (row := row) (j := j) h
    exact ⟨b, .tail _ hb, h⟩
/-- The edges that the digits of `c` name: `64·b + j + 1` is the entry `j` of the edges that flip the bit `b`.  `A` adds up their weights, `F` is what they flip, and `n` is their number. -/
noncomputable def walkK (T : List Kind) : ℕ → ℕ → ℕ → ℕ → ℕ → (ℕ → ℕ → ℕ → Bool) → Bool :=
  Nat.rec (motive := fun _ => ℕ → ℕ → ℕ → ℕ → (ℕ → ℕ → ℕ → Bool) → Bool) (fun _ _ _ _ _ => false) fun _ ih c A F n k => Bool.rec (motive := fun _ => Bool)
    (force (Nat.pred (Nat.mod c 16384)) fun d => entryK (nth T (Nat.div d 64)) (Nat.mod d 64) fun a => force (Nat.div c 16384) fun c => force (Nat.add A a.1) fun A => force (Nat.xor F a.2) fun F => ih c A F (Nat.succ n) k)
    (k A F n) (Nat.beq c 0)
theorem walkK_right {m : ℕ} {E : Kind} {T : List Kind} (h : Few.Listed m E T) {k : ℕ → ℕ → ℕ → Bool} {P : ℕ → ℕ → ℕ → Prop} (next : ∀ {A F n}, P A F n → ∀ a ∈ E, P (A + a.1) (F ^^^ a.2) (n + 1)) :
    ∀ {f c A F n : ℕ}, P A F n → walkK T f c A F n k = true → ∃ A' F' n', P A' F' n' ∧ k A' F' n' = true
  | 0, _, _, _, _, _, ok => by cases ok
  | f + 1, c, A, F, n, now, ok => by
    change Bool.rec (motive := fun _ => Bool) (force _ fun d => entryK (nth T (d / 64)) (d % 64) fun a => force (c / 16384) fun c => force (A + a.1) fun A => force (F ^^^ a.2) fun F => walkK T f c A F (n + 1) k)
      (k A F n) (Nat.beq c 0) = true at ok
    cases e : Nat.beq c 0 with
    | true => rw [e] at ok; exact ⟨A, F, n, now, ok⟩
    | false =>
      rw [e] at ok
      change force _ (fun d => entryK (nth T (d / 64)) (d % 64) fun a => force (c / 16384) fun c => force (A + a.1) fun A => force (F ^^^ a.2) fun F => walkK T f c A F (n + 1) k) = true at ok
      rw [force_eq] at ok
      obtain ⟨a, mem, ok⟩ := entryK_right ok
      rw [force_eq, force_eq, force_eq] at ok
      exact walkK_right h next (next now a (h.only _ a mem)) ok

/-- **One entry of the tree**, for the last bits `w`.  `M = 2^first`, `P` is `L` alone, no edge weighs less than `m`, `hi ≤ lo + g`, and `κ` is `δ`. -/
noncomputable def sureK (T : List Kind) (r k M P D m f κ g w v : ℕ) : Bool :=
  walkK T 9 (Nat.div v 2) 0 0 0 fun A F n => Nat.beq F (turn r k (Nat.xor (Nat.mul w M) (Nat.shiftLeft (Nat.mod v 2) D))) && force (Nat.xor F P) fun u =>
    force (Nat.succ (Nat.add (Nat.add A (Nat.mul n g)) κ)) fun b => Nat.ble b (Nat.mul m f) && (fewer T n u && Few.lightest T f u 0 b (Nat.beq b))
/-- For each entry of the tree -/
noncomputable def everyK (p : ℕ → ℕ → Bool) (t : Tree) : Bool := Tree.rec (motive := fun _ => Bool) true (fun _ k v _ l r => p k v && (l && r)) t
theorem everyK_right {p : ℕ → ℕ → Bool} : ∀ {t : Tree}, everyK p t = true → ∀ {s v}, t.look s = some v → p s v = true
  | .leaf, _, _, _, h => by cases h
  | .node l k v r, ok, s, v', h => by
    change (p k v && (everyK p l && everyK p r)) = true at ok
    simp only [Bool.and_eq_true] at ok
    rw [Tree.look] at h
    split_ifs at h with h1 h2
    · exact everyK_right ok.2.1 h
    · obtain rfl := Option.some.inj h; rw [Nat.eq_of_beq_eq_true h2]; exact ok.1
    · exact everyK_right ok.2.2 h

/-- The check of these entries alone -/
noncomputable def entriesK (D first r k m f κ g : ℕ) (T : List Kind) (t : Tree) : Bool :=
  force (Nat.pow 2 first) fun M => force (turn r k (Nat.pow 2 D)) fun P => everyK (sureK T r k M P D m f κ g) t
theorem entries_node {D first r k m f κ g : ℕ} {T : List Kind} {t u : Tree} {w v : ℕ} (left : entriesK D first r k m f κ g T t = true)
    (here : entriesK D first r k m f κ g T (.node .leaf w v .leaf) = true) (right : entriesK D first r k m f κ g T u = true) : entriesK D first r k m f κ g T (.node t w v u) = true := by
  simp only [entriesK, force_eq] at left here right ⊢
  have here := (Bool.and_eq_true_iff.1 here).1
  exact Bool.and_eq_true_iff.2 ⟨here, Bool.and_eq_true_iff.2 ⟨left, right⟩⟩

/-- **The check of the kernel**, for all entries of the tree -/
noncomputable def answersK (D first r m f κ g : ℕ) (G : Graph) (l : List (ℕ × ℕ)) (T : List Kind) (t : Tree) : Bool :=
  (decide (G.length = l.length) && (l.all (fun a => Nat.ble a.2 (Nat.add a.1 g)) && G.all fun e => Nat.blt e.dets (2 ^ D) && Nat.blt e.obs 2)) && force (Nat.sub (Nat.succ D) r) fun k =>
    (normK (turned r k (lines D G (l.map (·.1)))) (fun E => rowsOk E 0 T && force (Nat.pow 2 T.length) fun N => E.all fun a => Nat.ble m a.1 && Nat.blt a.2 N) &&
      entriesK D first r k m f κ g T t)

/-- The entries can be checked in parts.  The kernel keeps all that it has calculated until a theorem is done, so it needs less memory then. -/
theorem answers_parts {D first r m f κ g : ℕ} {G : Graph} {l : List (ℕ × ℕ)} {T : List Kind} {t : Tree} (edges : answersK D first r m f κ g G l T .leaf = true)
    (entries : entriesK D first r (Nat.sub (Nat.succ D) r) m f κ g T t = true) : answersK D first r m f κ g G l T t = true := by
  simp only [answersK, entriesK, Bool.and_eq_true, force_eq] at edges entries ⊢
  exact ⟨edges.1, edges.2.1, entries⟩

/-- **What the entries mean**, for all weights between the whole numbers: a set that is at most `δ` heavier than any other one with the same `∂C` has this value `L(C)`. -/
theorem answers_right {D first r m f κ g : ℕ} {G : Graph} {l : List (ℕ × ℕ)} {T : List Kind} {t : Tree} (ok : answersK D first r m f κ g G l T t = true) {K δ μ : ℝ} {ρ : ℕ → ℝ}
    (μ0 : 0 ≤ μ) (between : ∀ e ∈ l.zipIdx, (e.1.1 : ℝ) + μ ≤ K * ρ e.2 ∧ K * ρ e.2 ≤ e.1.2 + μ) (K0 : 0 ≤ K) (room : K * δ ≤ κ) {w v : ℕ} (known : t.look w = some v) {x : Choice}
    (flips : G.syndrome x = w * 2 ^ first) (small : G.observables x < 2)
    (near : ∀ y, G.syndrome y = w * 2 ^ first → (G.zipIdx.map fun e => if x e.2 then ρ e.2 else 0).sum ≤ (G.zipIdx.map fun e => if y e.2 then ρ e.2 else 0).sum + δ) : G.observables x = v % 2 := by
  simp only [answersK, entriesK, Bool.and_eq_true, decide_eq_true_eq, normK_eq, force_eq, List.all_eq_true, Nat.ble_eq, Nat.blt_eq] at ok
  obtain ⟨⟨long, gap, parts⟩, ⟨rows, all⟩, entries⟩ := ok
  have dets : ∀ e ∈ G, e.dets < 2 ^ D := fun e he => (parts e he).1
  generalize hk : Nat.sub (Nat.succ D) r = k at rows all entries
  have fits : 2 ^ (D + 1) ≤ 2 ^ (r + k) := Nat.pow_le_pow_right two_pos (by have : D + 1 - r = k := hk; omega)
  have listed : Few.Listed m _ T := listed_of rows (by simp only [List.all_eq_true, Bool.and_eq_true, Nat.ble_eq, Nat.blt_eq]; exact all)
  have here := everyK_right entries known
  have bounds : Between μ l fun i => K * ρ i := by simpa using between_of (r := fun i => K * ρ i) between
  -- the set of the entry
  obtain ⟨A, F, n, ⟨x₀, set, light⟩, ok⟩ := walkK_right listed (P := fun A F n => ∃ y, turn r k (flipped D G y) = F ∧ cost G (fun i => K * ρ i) y ≤ A + n * g + μ * n) (fun {A F n} now a ha => by
    obtain ⟨y, rfl, le⟩ := now
    obtain ⟨a₀, h₀, rfl⟩ := List.mem_map.1 ha
    obtain ⟨z, flips, le'⟩ := set_toggle μ0 long gap bounds h₀ y
    exact ⟨z, by rw [flips, turn_xor], by push_cast; linarith⟩) ⟨fun _ => false, by
      have none : ∀ G : Graph, flipped D G (fun _ => false) = 0 := fun G => by
        induction G with
        | nil => exact flipped_nil
        | cons g G ih => rw [flipped_cons, ih]; simp
      have free : ∀ (G : Graph) (r : ℕ → ℝ), cost G r (fun _ => false) = 0 := fun G => by
        induction G with
        | nil => exact fun _ => rfl
        | cons g G ih => intro r; rw [cost, ih]; simp
      exact ⟨by rw [none G, turn_zero], by rw [free]; simp⟩⟩ here
  simp only [Bool.and_eq_true, Nat.beq_eq, force_eq, Nat.ble_eq] at ok
  obtain ⟨is, enough, many, search⟩ := ok
  by_contra other
  have lt : v % 2 < 2 := Nat.mod_lt _ two_pos
  have two (y : Choice) : G.syndrome y < 2 ^ D := syndrome_lt dets y
  have low (y : Choice) : flipped D G y % 2 ^ D = G.syndrome y := by
    rw [flipped, Nat.xor_mod_two_pow, Nat.mod_eq_of_lt (two y), Nat.shiftLeft_eq, Nat.mul_mod_left, Nat.xor_zero]
  have whole : w * 2 ^ first < 2 ^ D := flips ▸ two x
  have one (y : Choice) : G.observables y < 2 := observables_small (List.all_eq_true.2 fun e he => decide_eq_true (parts e he).2) y
  have below {s o : ℕ} (hs : s < 2 ^ D) (ho : o < 2) : s ^^^ o <<< D < 2 ^ (r + k) := (Nat.xor_lt_two_pow (hs.trans (Nat.pow_lt_pow_right one_lt_two D.lt_succ_self))
    (by rw [Nat.shiftLeft_eq, pow_succ, Nat.mul_comm]; exact Nat.mul_lt_mul_of_pos_left ho (Nat.two_pow_pos D))).trans_le fits
  have set : flipped D G x₀ = w * 2 ^ first ^^^ (v % 2) <<< D := turn_same (below (two x₀) (one x₀)) (below whole lt) (set.trans is)
  -- it has the same detectors
  have same : G.syndrome x₀ = w * 2 ^ first := by
    rw [← low x₀, set, Nat.xor_mod_two_pow, Nat.mod_eq_of_lt whole, Nat.shiftLeft_eq, Nat.mul_mod_left, Nat.xor_zero]
  -- and the set `x` gives the other answer
  have opposite : turn r k (flipped D G x) = F ^^^ turn r k (2 ^ D) := by
    rw [is, ← turn_xor]
    refine congrArg _ ?_
    show flipped D G x = (w * 2 ^ first ^^^ (v % 2) <<< D) ^^^ 2 ^ D
    rw [flipped, flips]
    rw [Nat.xor_assoc]
    refine congrArg _ ?_
    rcases (by omega : G.observables x = 0 ∧ v % 2 = 1 ∨ G.observables x = 1 ∧ v % 2 = 0) with ⟨a, b⟩ | ⟨a, b⟩ <;> rw [a, b] <;> simp [Nat.shiftLeft_eq]
  obtain ⟨w', n', s, s', le⟩ := set_costs long bounds x
  replace s := turned_sub (first := r) (k := k) s
  replace s' := turned_sub (first := r) (k := k) s'
  rw [← ones_turned] at s'
  rw [opposite] at s s'
  obtain ⟨b', eq, -, -, least⟩ := Few.lightest_sound listed f (Nat.succ_pos _) (by rw [Nat.zero_add]; exact enough) search
  have heavy := least w' s
  rw [← Nat.eq_of_beq_eq_true eq, Nat.zero_add] at heavy
  have often := fewer_right listed many s'
  have near := near x₀ same
  rw [cost_eq ρ x G 0, cost_eq ρ x₀ G 0] at near
  simp only [Nat.zero_add] at near
  rw [cost_mul] at le light
  have heavy : (A : ℝ) + n * g + κ + 1 ≤ w' := by exact_mod_cast heavy
  have often : (n : ℝ) ≤ n' := by exact_mod_cast often
  have a := mul_le_mul_of_nonneg_left near K0
  have b := mul_le_mul_of_nonneg_left often μ0
  rw [mul_add] at a
  linarith
end LogicalQ.FewTimes
