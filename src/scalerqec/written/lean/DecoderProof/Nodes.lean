import DecoderProof.Eliminate
/-!
# The steps of a search through sets of edges

What each turn of a loop does to the invariants of `Fewest`.  The nodes of a tree are numbered level by level: the children of the node `m` are
`6·m + 1, …, 6·m + 6`.  `a` are the rows, one for each node with one bit for each edge: the set of the node.  `h[b]` says whether the node `b` is there.
`t` is what is left of the syndrome `s` if the set of one node is taken away.
-/
namespace DecoderProof.IR.Named.Nodes
open Table BitRows Eliminate

/-- The level of a node: how many edges its set should have. -/
abbrev level (b : Nat) : Nat := (if 0 < b then 1 else 0) + (if 6 < b then 1 else 0) + (if 42 < b then 1 else 0) + (if 258 < b then 1 else 0)

/-- How many edges the row `b` has. -/
abbrev size (a : Nat → Bool) (E b : Nat) : Nat := sumAll (between 0 E) fun i => (a (b * E + i)).toNat

/-- The node `b` is there, all its edges are in `T`, and it has as many as its level says. -/
abbrev Inside (T : Choice) (h a : Nat → Bool) (E b : Nat) : Prop := (h b = true ∧ ∀ i, i < E → a (b * E + i) = true → T i = true) ∧ size a E b = level b

theorem level_mono {m b : Nat} (le : m ≤ b) : level m ≤ level b := by
  unfold level; repeat' split
  all_goals omega

theorem level_four (b : Nat) : level b ≤ 4 := by
  unfold level; repeat' split
  all_goals omega

/-- A child is one level below its parent. -/
theorem level_child {m n : Nat} (hm : m < 259) (gt : 6 * m < n) (lt : n < 6 * m + 7) : level n = level m + 1 := by
  unfold level; repeat' split
  all_goals omega

variable {x : Nat → Bool} {B : Board} {a a' t s h : Nat → Bool} {T : Choice} {E D b d e i j m n p r u v at' : Nat}

/-! ## Sizes of sets -/

theorem sum_same {f g : Nat → Bool} (same : ∀ i, i < E → f i = g i) : (sumAll (between 0 E) fun i => (f i).toNat) = sumAll (between 0 E) fun i => (g i).toNat :=
  sumAll_in fun i _ hi => by rw [same i hi]

theorem sum_none {f : Nat → Bool} (none : ∀ i, i < E → f i = false) : (sumAll (between 0 E) fun i => (f i).toNat) = 0 := by
  induction E with
  | zero => rfl
  | succ n ih => rw [sum_next, ih fun i hi => none i (by omega), none n (by omega)]; rfl

theorem sum_le {f g : Nat → Bool} (sub : ∀ i, i < E → f i = true → g i = true) :
    (sumAll (between 0 E) fun i => (f i).toNat) ≤ sumAll (between 0 E) fun i => (g i).toNat := by
  induction E with
  | zero => exact Nat.le_refl _
  | succ n ih =>
    rw [sum_next, sum_next]
    have := ih fun i hi => sub i (by omega)
    have := sub n (by omega)
    cases l : f n <;> cases k : g n <;> simp_all <;> omega

/-- If a set is in another one, and it has at least as many edges, both are the same. -/
theorem sum_eq {f g : Nat → Bool} (sub : ∀ i, i < E → f i = true → g i = true)
    (all : (sumAll (between 0 E) fun i => (g i).toNat) ≤ sumAll (between 0 E) fun i => (f i).toNat) : ∀ i, i < E → f i = g i := by
  induction E with
  | zero => exact fun i hi => absurd hi (Nat.not_lt_zero i)
  | succ n ih =>
    rw [sum_next, sum_next] at all
    have le := sum_le fun i hi => sub i (Nat.lt_succ_of_lt hi)
    have now := sub n (Nat.lt_succ_self n)
    have same : f n = g n := by cases l : f n <;> cases k : g n <;> simp_all <;> omega
    intro i hi
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with l | rfl
    · exact ih (fun i hi => sub i (Nat.lt_succ_of_lt hi)) (by rw [same] at all; omega) i l
    · exact same

theorem sum_set {f : Nat → Bool} (he : e < E) : (sumAll (between 0 E) fun i => (if i = e then true else f i).toNat) ≤ (sumAll (between 0 E) fun i => (f i).toNat) + 1 := by
  cases l : f e with
  | false => exact Nat.le_of_eq (sum_more he l)
  | true => rw [sum_same (g := f) fun i _ => by by_cases k : i = e <;> simp [k, l]]; exact Nat.le_succ _

/-- The number of edges in a set, as in a promise. -/
theorem count_sum {x : Choice} : ∀ n, (sumAll (between 0 n) fun i => (x i).toNat) = ((List.range n).filter x).length := by
  intro n
  induction n with
  | zero => rfl
  | succ n ih => rw [sum_next, ih, List.range_succ, List.filter_append, List.length_append]; cases l : x n <;> simp [l]

/-! ## Places -/

theorem inside_row (hb : b < 1555) (hi : i < E) (small : E < 1048576) : (b * E % 4294967296 + i) % 4294967296 = b * E + i ∧ b * E + i < 1555 * E := by
  have := (rows (N := E) hb).1
  omega

/-- A row that nobody writes stays as it is. -/
theorem kept {x : Bool} (hj : j < E) (ne : ¬b = p) (hi : i < E) : (if b * E + i = p * E + j then x else a (b * E + i)) = a (b * E + i) :=
  if_neg fun l => ne ((same_place hi hj).mp l).1

/-- The next number in a register, for a length that is a word. -/
theorem next_of (hi : i < E) (small : E < 4294967296) : (i + 1) % 4294967296 = i + 1 := by omega

/-- The numbers of the children in registers. -/
theorem word_children (hm : m < 1555) : (6 * m % 4294967296 + 1) % 4294967296 = 6 * m + 1 ∧ (6 * m % 4294967296 + 7) % 4294967296 = 6 * m + 7 := by omega
theorem word_child (hm : m < 1555) (hr : r < 6) : (6 * m + 1 + r) % 4294967296 = 6 * m + 1 + r := by omega

/-- The place of an edge in the row of a child, in registers. -/
theorem child_place (hm : m < 259) (hr : r < 6) (hj : j < E) (small : E < 1048576) :
    ((6 * m + 1 + r) * E % 4294967296 + j) % 4294967296 = (6 * m + 1 + r) * E + j ∧ (6 * m + 1 + r) * E + j < 1555 * E := inside_row (by omega) hj small

/-! ## The first node -/

theorem first_before (there : (if b = 0 then true else false && x b) = true) : b < 6 * 0 + 1 := by
  by_cases l : b = 0
  · omega
  · rw [if_neg l, Bool.false_and] at there; cases there

theorem first_from {T : Choice} {y : Nat → Bool} : ∃ b, b < 1555 ∧ ((if b = 0 then true else false && x b) = true ∧
    ∀ i, i < E → (false && y (b * E + i)) = true → T i = true) ∧ size (fun q => false && y q) E b = level b :=
  ⟨0, by decide, ⟨rfl, fun _ _ no => by rw [Bool.false_and] at no; cases no⟩, sum_none fun _ _ => rfl⟩

theorem first_size (zero : ∀ i, a i = false) : size a E b ≤ level b := by rw [size, sum_none fun i _ => zero _]; exact Nat.zero_le _

/-! ## What is left of the syndrome -/

theorem half_more [B.Good] {x : Nat → Bool} (he : e < B.graph.length) (yes : x e = true) :
    (xorAll (B.near r) fun i => (if i < e + 1 then 1 else 0) * (x i).toNat) = (xorAll (B.near r) fun i => (if i < e then 1 else 0) * (x i).toNat) ^^^ has B e r := by
  rw [← near_one he, ← xorAll_xor]
  refine xorAll_congr fun i _ => ?_
  rcases Nat.lt_trichotomy i e with l | rfl | l
  · rw [if_pos (by omega), if_pos l, if_neg (by omega), Nat.xor_zero]
  · rw [if_pos (by omega), if_neg (by omega), if_pos rfl, yes]; rfl
  · rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), Nat.zero_mul, Nat.xor_zero]

theorem half_same {x : Nat → Bool} (no : x e = false) :
    (xorAll (B.near r) fun i => (if i < e + 1 then 1 else 0) * (x i).toNat) = xorAll (B.near r) fun i => (if i < e then 1 else 0) * (x i).toNat := by
  refine xorAll_congr fun i _ => ?_
  by_cases l : i = e
  · rw [l, no, Bool.toNat_false, Nat.mul_zero, Nat.mul_zero]
  · by_cases k : i < e
    · rw [if_pos k, if_pos (by omega)]
    · rw [if_neg k, if_neg (by omega)]

theorem half_all [B.Good] {x : Nat → Bool} (full : B.graph.length ≤ e) :
    (xorAll (B.near r) fun i => (if i < e then 1 else 0) * (x i).toNat) = xorAll (B.near r) fun i => (x i).toNat :=
  xorAll_congr fun i k => by rw [if_pos (Nat.lt_of_lt_of_le (Board.mem_near.1 k).1 full), Nat.one_mul]

theorem half_start {x : Nat → Bool} : (xorAll (B.near r) fun i => (if i < 0 then 1 else 0) * (x i).toNat) = 0 :=
  xorAll_zero fun i _ => by rw [if_neg (Nat.not_lt_zero i), Nat.zero_mul]

/-- One detector of the edge changes. -/
theorem ends_next {l : List Nat} {f : Nat → Nat} (before : ∀ d, d < D → (t d).toNat = f d ^^^ ((if p = d then 1 else 0) ^^^ xorAll l fun v => if v = d then 1 else 0)) (hd : d < D) :
    (if d = p then t p ^^ true else t d).toNat = f d ^^^ xorAll l fun v => if v = d then 1 else 0 := by
  have now := before d hd
  by_cases k : d = p
  · subst k
    rw [if_pos rfl] at now
    rw [if_pos rfl, show (t d ^^ true).toNat = (t d).toNat ^^^ 1 by cases t d <;> rfl, now, Nat.xor_comm 1, ← Nat.xor_assoc, Nat.xor_assoc _ 1,
      Nat.xor_self, Nat.xor_zero]
  · rw [if_neg fun l => k l.symm, Nat.zero_xor] at now
    rw [if_neg k, now]

/-- After the last detector of the edge. -/
theorem ends_done [B.Good] {x : Nat → Bool} (before : ∀ d, d < B.detectors → (t d).toNat =
      (s d).toNat ^^^ (xorAll (B.near d) fun i => (if i < e then 1 else 0) * (x i).toNat) ^^^ xorAll (B.ends e) fun v => if v = d then 1 else 0)
    (he : e < B.graph.length) (yes : x e = true) (hr : r < B.detectors) :
    (t r).toNat = (s r).toNat ^^^ xorAll (B.near r) fun i => (if i < e + 1 then 1 else 0) * (x i).toNat := by
  rw [half_more he yes, ← Nat.xor_assoc]; exact before r hr

theorem ends_none {x : Nat → Bool} (before : ∀ d, d < D → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (if i < e then 1 else 0) * (x i).toNat)
    (no : x e = false) (hr : r < D) : (t r).toNat = (s r).toNat ^^^ xorAll (B.near r) fun i => (if i < e + 1 then 1 else 0) * (x i).toNat := by
  rw [half_same no]; exact before r hr

/-- Before the first detector of the edge. -/
theorem edge_starts {f : Nat → Nat} {g : Nat → Nat} {l : List Nat} (before : ∀ d, d < D → (t d).toNat = f d) (hr : r < D) : (t r).toNat = f r ^^^ xorAll l g ^^^ xorAll l g := by
  rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]; exact before r hr

/-- Before the first edge. -/
theorem edges_first {l : List Nat} (same : ∀ d, d < p → t d = s d) (full : D ≤ p) (hr : r < D) : (t r).toNat = (s r).toNat ^^^ xorAll l fun _ => 0 := by
  rw [xorAll_zero fun _ _ => rfl, Nat.xor_zero, same r (by omega)]

/-! ## A detector that is lit -/

/-- `v` is a detector that is lit, or `D` if there is none before `d`. -/
abbrev Lit (t : Nat → Bool) (D d v : Nat) : Prop := (v = D ∧ ∀ u, u < d → t u = false) ∨ v < d ∧ t v = true

theorem lit_new (yes : t d = true) : (d = D ∧ ∀ u, u < d + 1 → t u = false) ∨ d < d + 1 ∧ t d = true := .inr ⟨Nat.lt_succ_self d, yes⟩

theorem lit_old (before : Lit t D d v) (no : t d = false) : Lit t D (d + 1) v := by
  rcases before with ⟨is, none⟩ | ⟨lt, one⟩
  · refine .inl ⟨is, fun u hu => ?_⟩
    rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hu) with l | rfl
    · exact none u l
    · exact no
  · exact .inr ⟨Nat.lt_succ_of_lt lt, one⟩

/-- If none is lit, the set of the node has the syndrome. -/
theorem lit_none [B.Good] {x : Nat → Bool} (last : Lit t B.detectors d v) (le : d ≤ B.detectors) (full : B.detectors ≤ d) (none : v = B.detectors)
    (left : ∀ r, r < B.detectors → (t r).toNat = (s r).toNat ^^^ xorAll (B.near r) fun i => (if i < e then 1 else 0) * (x i).toNat) (all : B.graph.length ≤ e)
    (hr : r < B.detectors) : (s r).toNat = xorAll (B.near r) fun i => (x i).toNat := by
  have zero : t r = false := by
    rcases last with ⟨_, no⟩ | ⟨lt, _⟩
    · exact no r (by omega)
    · omega
  have now := left r hr
  rw [zero, half_all all] at now
  have now := congrArg (· ^^^ xorAll (B.near r) fun i => (x i).toNat) now
  simpa [Nat.xor_assoc] using now.symm

/-- If the detector `v` is lit, the set of the node is not `T`, and one of the edges at `v` is in `T` and not in it. -/
theorem lit_edge [B.Good] {x : Nat → Bool} (last : Lit t B.detectors d v) (some : ¬v = B.detectors) (le : d ≤ B.detectors)
    (left : ∀ r, r < B.detectors → (t r).toNat = (s r).toNat ^^^ xorAll (B.near r) fun i => (if i < e then 1 else 0) * (x i).toNat) (all : B.graph.length ≤ e)
    (happened : ∀ r, r < B.detectors → (s r).toNat = xorAll (B.near r) fun i => (T i).toNat) (sub : ∀ i, i < B.graph.length → x i = true → T i = true) :
    ∃ i, i ∈ B.near v ∧ T i = true ∧ x i = false := by
  rcases last with ⟨is, _⟩ | ⟨lt, one⟩
  · exact absurd is some
  apply Classical.byContradiction
  intro no
  have same : ∀ i ∈ B.near v, (T i).toNat = (x i).toNat := fun i k => by
    cases l : x i with
    | true => rw [sub i (Board.mem_near.1 k).1 l]
    | false => cases o : T i with
      | false => rfl
      | true => exact absurd ⟨i, k, o, l⟩ no
  have now := left v (Nat.lt_of_lt_of_le lt le)
  rw [half_all all, happened v (Nat.lt_of_lt_of_le lt le), xorAll_congr same, Nat.xor_self, one] at now
  cases now

/-! ## The nodes -/

/-- `T` has the syndrome. -/
abbrev Happened (B : Board) (s : Nat → Bool) (T : Choice) : Prop := ∀ d, d < B.detectors → (s d).toNat = xorAll (B.near d) fun i => (T i).toNat

/-- A node from `m` on is there, and its set is in `T`. -/
abbrev From (T : Choice) (h a : Nat → Bool) (E m : Nat) : Prop :=
  ∃ b, b < 1555 ∧ ((m ≤ b ∧ h b = true) ∧ ∀ i, i < E → a (b * E + i) = true → T i = true) ∧ size a E b = level b

/-- The same for a node behind `m`. -/
abbrev Later (T : Choice) (h a : Nat → Bool) (E m : Nat) : Prop :=
  ∃ b, b < 1555 ∧ ((m < b ∧ h b = true) ∧ ∀ i, i < E → a (b * E + i) = true → T i = true) ∧ size a E b = level b

/-- The set of `m` is in `T`, and one of the edges in `l` is in `T` and not in it. -/
abbrev Open (T : Choice) (h a : Nat → Bool) (E m : Nat) (P : Nat → Prop) : Prop :=
  Inside T h a E m ∧ ∃ i, P i ∧ T i = true ∧ a (m * E + i) = false

theorem From.first (some : From T h a E m) : Inside T h a E m ∨ Later T h a E m := by
  obtain ⟨b, hb, ⟨⟨le, there⟩, sub⟩, eq⟩ := some
  rcases Nat.lt_or_eq_of_le le with l | rfl
  · exact .inr ⟨b, hb, ⟨⟨l, there⟩, sub⟩, eq⟩
  · exact .inl ⟨⟨there, sub⟩, eq⟩

theorem Later.next (some : Later T h a E m) : From T h a E (m + 1) := some

theorem before_next (before : ∀ b, b < 1555 → h b = true → b < 6 * m + 1) (hb : b < 1555) (there : h b = true) : b < 6 * (m + 1) + 1 := by
  have := before b hb there; omega

/-- The node `m` is there, and no answer has been found. -/
theorem looked (yes : ¬((h m).toNat &&& if at' ^^^ 1555 < 1 then 1 else 0) = 0) : h m = true ∧ at' = 1555 := by
  have there : h m = true := by
    cases l : h m with
    | true => rfl
    | false => rw [l, Bool.toNat_false, Nat.zero_and] at yes; exact absurd rfl yes
  refine ⟨there, ?_⟩
  by_cases l : at' ^^^ 1555 < 1
  · have l := decide_eq_true l; rw [equal_words] at l; exact of_decide_eq_true l
  · rw [if_neg l, Nat.and_zero] at yes; exact absurd rfl yes

/-- A node that is not there is no node inside `T`. -/
theorem skipped (some : at' = 1555 → Happened B s T → (sumAll (between 0 E) fun i => (T i).toNat) ≤ 4 → From T h a E m)
    (no : ((h m).toNat &&& if at' ^^^ 1555 < 1 then 1 else 0) = 0) (none : at' = 1555) (happened : Happened B s T)
    (small : (sumAll (between 0 E) fun i => (T i).toNat) ≤ 4) : From T h a E (m + 1) := by
  rcases (some none happened small).first with node | later
  · rw [node.1.1, none] at no; cases no
  · exact later

theorem equal_of {x y : Nat} (h : x ^^^ y < 1) : x = y := by have h := decide_eq_true h; rw [equal_words] at h; exact of_decide_eq_true h

theorem other_of {x y : Nat} (h : 1 ≤ x ^^^ y) : ¬x = y := fun e => by rw [e, Nat.xor_self] at h; omega

theorem lit_lt (last : Lit t D d v) (some : 1 ≤ v ^^^ D) (le : d ≤ D) : v < D := by
  rcases last with ⟨is, _⟩ | ⟨lt, _⟩
  · exact absurd is (other_of some)
  · omega

/-- **The step of the search**: if the set of the node `m` is in `T` and does not explain the syndrome, one of the edges at the detector that is lit is in
`T` and not in it. -/
theorem opened [B.Good] (last : Lit t B.detectors d v) (some : 1 ≤ v ^^^ B.detectors) (le : d ≤ B.detectors)
    (left : ∀ r, r < B.detectors → (t r).toNat = (s r).toNat ^^^ xorAll (B.near r) fun i => (if i < e then 1 else 0) * (a (m * B.graph.length + i)).toNat)
    (all : B.graph.length ≤ e) (before : at' = 1555 → Happened B s T → (sumAll (between 0 B.graph.length) fun i => (T i).toNat) ≤ 4 → From T h a B.graph.length m)
    (yes : ¬((h m).toNat &&& if at' ^^^ 1555 < 1 then 1 else 0) = 0) (happened : Happened B s T) (small : (sumAll (between 0 B.graph.length) fun i => (T i).toNat) ≤ 4) :
    Open T h a B.graph.length m (· ∈ B.near v) ∨ Later T h a B.graph.length m := by
  rcases (before (looked yes).2 happened small).first with node | later
  · exact .inl ⟨node, lit_edge (x := fun i => a (m * B.graph.length + i)) last (other_of some) le left all happened node.1.2⟩
  · exact .inr later

/-- A node on the last level has four edges, and so it is all of `T`. -/
theorem leaf [B.Good] (last : Lit t B.detectors d v) (some : 1 ≤ v ^^^ B.detectors) (le : d ≤ B.detectors)
    (left : ∀ r, r < B.detectors → (t r).toNat = (s r).toNat ^^^ xorAll (B.near r) fun i => (if i < e then 1 else 0) * (a (m * B.graph.length + i)).toNat)
    (all : B.graph.length ≤ e) (before : at' = 1555 → Happened B s T → (sumAll (between 0 B.graph.length) fun i => (T i).toNat) ≤ 4 → From T h a B.graph.length m)
    (yes : ¬((h m).toNat &&& if at' ^^^ 1555 < 1 then 1 else 0) = 0) (deep : 259 ≤ m) (happened : Happened B s T)
    (small : (sumAll (between 0 B.graph.length) fun i => (T i).toNat) ≤ 4) : From T h a B.graph.length (m + 1) := by
  rcases opened last some le left all before yes happened small with ⟨node, i, here, one, no⟩ | later
  · have four : level m = 4 := by simp only [level, show 0 < m by omega, show 6 < m by omega, show 42 < m by omega, show 258 < m by omega, if_true]
    have same := sum_eq (f := fun i => a (m * B.graph.length + i)) (g := T) node.1.2 (by rw [show (sumAll (between 0 B.graph.length) fun i => (a (m * B.graph.length + i)).toNat) = 4 from node.2.trans four]; exact small)
      i (Board.mem_near.1 here).1
    rw [one] at same; exact absurd (same.symm.trans no) (by decide)
  · exact later

/-- The node `m` explains the syndrome: every other set `T` that does has at least as many edges. -/
theorem fewest (some : at' = 1555 → Happened B s T → (sumAll (between 0 E) fun i => (T i).toNat) ≤ 4 → From T h a E m)
    (yes : ¬((h m).toNat &&& if at' ^^^ 1555 < 1 then 1 else 0) = 0) (few : ∀ b, b < 1555 → h b = true → size a E b ≤ level b) (hm : m < 1555)
    (happened : Happened B s T) : size a E m ≤ sumAll (between 0 E) fun i => (T i).toNat := by
  have own := few m hm (looked yes).1
  by_cases l : (sumAll (between 0 E) fun i => (T i).toNat) ≤ 4
  · obtain ⟨b, _, ⟨⟨le, _⟩, sub⟩, eq⟩ := some (looked yes).2 happened l
    exact Nat.le_trans own (Nat.le_trans (level_mono le) (Nat.le_trans (Nat.le_of_eq eq.symm) (sum_le sub)))
  · have := level_four m
    exact Nat.le_trans own (by omega)

/-! ## The rows of the children -/

/-- What is known of a node stays true if nothing is written into its row. -/
theorem size_same (same : ∀ i, i < E → a' (b * E + i) = a (b * E + i)) : size a' E b = size a E b := sum_same same

theorem inside_same (same : ∀ i, i < E → a' (b * E + i) = a (b * E + i)) (node : Inside T h a E b) : Inside T h a' E b :=
  ⟨⟨node.1.1, fun i hi one => node.1.2 i hi (by rw [← same i hi]; exact one)⟩, (size_same same).trans node.2⟩

/-- Only the row `p` changes, and no node that is there has it. -/
theorem few_kept {x : Bool} (few : ∀ b, b < 1555 → h b = true → size a E b ≤ level b) (before : ∀ b, b < 1555 → h b = true → b < n) (ge : n ≤ p) (hj : j < E)
    (hb : b < 1555) (there : h b = true) : size (fun q => if q = p * E + j then x else a q) E b ≤ level b := by
  have ne : ¬b = p := by have := before b hb there; omega
  rw [size_same (a := a) fun i hi => kept hj ne hi]; exact few b hb there

theorem later_kept {x : Bool} (before : ∀ b, b < 1555 → h b = true → b < n) (ge : n ≤ p) (hj : j < E) (some : Later T h a E m) :
    Later T h (fun q => if q = p * E + j then x else a q) E m := by
  obtain ⟨b, hb, ⟨⟨lt, there⟩, sub⟩, eq⟩ := some
  have ne : ¬b = p := by have := before b hb there; omega
  have := inside_same (T := T) (h := h) (a' := fun q => if q = p * E + j then x else a q) (fun i hi => kept hj ne hi) ⟨⟨there, sub⟩, eq⟩
  exact ⟨b, hb, ⟨⟨lt, there⟩, this.1.2⟩, this.2⟩

theorem open_kept {x : Bool} {P : Nat → Prop} (ne : ¬m = p) (hj : j < E) (inside : ∀ i, P i → i < E) (some : Open T h a E m P) :
    Open T h (fun q => if q = p * E + j then x else a q) E m P := by
  obtain ⟨node, i, here, one, no⟩ := some
  exact ⟨inside_same (fun i hi => kept hj ne hi) node, i, here, one, by show (if _ then _ else _) = _; rw [kept hj ne (inside i here)]; exact no⟩

theorem copy_kept {x : Bool} (now : Happened B s T → (sumAll (between 0 B.graph.length) fun i => (T i).toNat) ≤ 4 →
      Open T h a B.graph.length m (· ∈ B.near v) ∨ Later T h a B.graph.length m) (before : ∀ b, b < 1555 → h b = true → b < 6 * m + 1) (ge : 6 * m + 1 ≤ p)
    (hj : j < B.graph.length) (happened : Happened B s T) (small : (sumAll (between 0 B.graph.length) fun i => (T i).toNat) ≤ 4) :
    Open T h (fun q => if q = p * B.graph.length + j then x else a q) B.graph.length m (· ∈ B.near v) ∨
      Later T h (fun q => if q = p * B.graph.length + j then x else a q) B.graph.length m :=
  (now happened small).imp (open_kept (by omega) hj fun _ k => (Board.mem_near.1 k).1) (later_kept before ge hj)

/-- What has been copied into the rows of the children, up to the edge `j`, and for the first `r` rows also this one. -/
abbrev Copied (a : Nat → Bool) (E m j r : Nat) : Prop := ∀ b, b < 1555 → 6 * m < b → b < 6 * m + 7 →
  (∀ i, i < j → a (b * E + i) = a (m * E + i)) ∧ (b < 6 * m + 1 + r → a (b * E + j) = a (m * E + j))

theorem copy_left {x : Bool} (rows : Copied a E m j r) (hj : j < E) (hb : b < 1555) (gt : 6 * m < b) (lt : b < 6 * m + 7) (hi : i < j) :
    (if b * E + i = p * E + j then x else a (b * E + i)) = if m * E + i = p * E + j then x else a (m * E + i) := by
  rw [if_neg fun l => absurd ((same_place (by omega) hj).mp l).2 (by omega), if_neg fun l => absurd ((same_place (by omega) hj).mp l).2 (by omega)]
  exact (rows b hb gt lt).1 i hi

theorem copy_now (rows : Copied a E m j r) (hj : j < E) (hb : b < 1555) (gt : 6 * m < b) (lt : b < 6 * m + 7) (new : b < 6 * m + 1 + (r + 1)) :
    (if b * E + j = (6 * m + 1 + r) * E + j then a (m * E + j) else a (b * E + j)) =
      if m * E + j = (6 * m + 1 + r) * E + j then a (m * E + j) else a (m * E + j) := by
  rw [ite_self]
  by_cases l : b = 6 * m + 1 + r
  · rw [if_pos (by rw [l])]
  · rw [if_neg fun k => l ((same_place hj hj).mp k).1]; exact (rows b hb gt lt).2 (by omega)

theorem copy_next (rows : Copied a E m j r) (all : 6 ≤ r) (hb : b < 1555) (gt : 6 * m < b) (lt : b < 6 * m + 7) (hi : i < j + 1) : a (b * E + i) = a (m * E + i) := by
  rcases Nat.lt_or_eq_of_le (Nat.le_of_lt_succ hi) with l | rfl
  · exact (rows b hb gt lt).1 i l
  · exact (rows b hb gt lt).2 (by omega)

/-- After the last edge the rows of the children are the row of the node. -/
theorem copied (rows : ∀ b, b < 1555 → 6 * m < b → b < 6 * m + 7 → ∀ i, i < j → a (b * E + i) = a (m * E + i)) (all : E ≤ j) (hb : b < 1555)
    (ge : 6 * m + 1 ≤ b) (lt : b < 6 * m + 7) (hi : i < E) : a (b * E + i) = a (m * E + i) := rows b hb (by omega) lt i (by omega)

/-! ## A new child -/

theorem sum_ones (l : List Nat) : (sumAll l fun _ => 1) = l.length := by
  induction l with
  | nil => rfl
  | cons _ l ih => rw [sumAll_cons, ih, List.length_cons, Nat.add_comm]

/-- The row of the node `n` is the one of `m` with the edge `e`. -/
abbrev with' (a : Nat → Bool) (E n e : Nat) : Nat → Bool := fun q => if q = n * E + e then true else a q

theorem child_row (rows : ∀ b, b < 1555 → n ≤ b → b < 6 * m + 7 → ∀ i, i < E → a (b * E + i) = a (m * E + i)) (hn : n < 1555) (lt : n < 6 * m + 7) (he : e < E)
    (hi : i < E) : with' a E n e (n * E + i) = if i = e then true else a (m * E + i) := by
  show (if _ then _ else _) = _
  by_cases l : i = e
  · rw [if_pos (by rw [l]), if_pos l]
  · rw [if_neg fun k => l ((same_place hi he).mp k).2, if_neg l]; exact rows n hn (Nat.le_refl _) lt i hi

theorem child_rows (rows : ∀ b, b < 1555 → n ≤ b → b < 6 * m + 7 → ∀ i, i < E → a (b * E + i) = a (m * E + i)) (gt : 6 * m < n) (he : e < E)
    (hb : b < 1555) (ge : n + 1 ≤ b) (lt : b < 6 * m + 7) (hi : i < E) :
    (if b * E + i = n * E + e then true else a (b * E + i)) = if m * E + i = n * E + e then true else a (m * E + i) := by
  rw [kept he (by omega) hi, kept he (by omega) hi]; exact rows b hb (by omega) lt i hi

theorem was_there (there : (if b = n then true else h b) = true) : b = n ∨ ¬b = n ∧ h b = true := by
  by_cases l : b = n
  · exact .inl l
  · rw [if_neg l] at there; exact .inr ⟨l, there⟩

theorem child_there (before : ∀ b, b < 1555 → h b = true → b < n) (hb : b < 1555) (there : (if b = n then true else h b) = true) : b < n + 1 := by
  rcases was_there there with l | ⟨_, l⟩
  · omega
  · have := before b hb l; omega

theorem child_few (few : ∀ b, b < 1555 → h b = true → size a E b ≤ level b) (before : ∀ b, b < 1555 → h b = true → b < n)
    (rows : ∀ b, b < 1555 → n ≤ b → b < 6 * m + 7 → ∀ i, i < E → a (b * E + i) = a (m * E + i)) (gt : 6 * m < n) (lt : n < 6 * m + 7) (hm : m < 259)
    (he : e < E) (here : h m = true) (hb : b < 1555) (there : (if b = n then true else h b) = true) : size (with' a E n e) E b ≤ level b := by
  rcases was_there there with rfl | ⟨ne, l⟩
  · rw [level_child hm gt lt, size, sum_same fun i hi => child_row rows hb lt he hi]
    exact Nat.le_trans (sum_set he) (Nat.succ_le_succ (few m (by omega) here))
  · rw [size_same (a := a) fun i hi => kept he ne hi]; exact few b hb l

/-- If the new edge `e` is in `T`, the set of the child is in `T`.  If not, another edge at the detector is. -/
theorem child_open {l : List Nat} (now : Open T h a E m (fun i => i = e ∨ i ∈ l) ∨ Later T h a E m) (before : ∀ b, b < 1555 → h b = true → b < n)
    (rows : ∀ b, b < 1555 → n ≤ b → b < 6 * m + 7 → ∀ i, i < E → a (b * E + i) = a (m * E + i)) (gt : 6 * m < n) (lt : n < 6 * m + 7) (hm : m < 259)
    (he : e < E) (inside : ∀ i ∈ l, i < E) :
    Open T (fun b => if b = n then true else h b) (with' a E n e) E m (· ∈ l) ∨ Later T (fun b => if b = n then true else h b) (with' a E n e) E m := by
  have old {b : Nat} (yes : h b = true) : (if b = n then true else h b) = true := by rw [yes, ite_self]
  rcases now with ⟨node, i, here, one, no⟩ | later
  · have hn : n < 1555 := by omega
    have own : Inside T (fun b => if b = n then true else h b) (with' a E n e) E m := by
      have := inside_same (T := T) (h := h) (a' := with' a E n e) (fun i hi => kept he (by omega) hi) node
      exact ⟨⟨old this.1.1, this.1.2⟩, this.2⟩
    rcases here with rfl | here
    · refine .inr ⟨n, hn, ⟨⟨by omega, if_pos rfl⟩, fun k hk yes => ?_⟩, ?_⟩
      · rw [child_row rows hn lt he hk] at yes
        by_cases l : k = i
        · rw [l, one]
        · rw [if_neg l] at yes; exact node.1.2 k hk yes
      · rw [level_child hm gt lt, size, sum_same fun i hi => child_row rows hn lt he hi, sum_more (done := fun i => a (m * E + i)) he no]
        exact congrArg (· + 1) node.2
    · exact .inl ⟨own, i, here, one, by show (if _ then _ else _) = _; rw [kept he (by omega) (inside i here)]; exact no⟩
  · obtain ⟨b, hb, ⟨⟨lt, there⟩, sub⟩, eq⟩ := later_kept (x := true) (j := e) before (Nat.le_refl n) he later
    exact .inr ⟨b, hb, ⟨⟨lt, old there⟩, sub⟩, eq⟩

/-- After the last edge at the detector, the node inside `T` is a later one. -/
theorem closed (now : (Inside T h a E m ∧ ∃ _ : Nat, False) ∨ Later T h a E m) : From T h a E (m + 1) := by
  rcases now with ⟨_, _, no⟩ | later
  · exact no.elim
  · exact later

theorem child_last (before : ∀ b, b < 1555 → h b = true → b < n) (lt : n < 6 * m + 8) (hb : b < 1555) (there : h b = true) : b < 6 * (m + 1) + 1 := by
  have := before b hb there; omega

/-- There are at most six edges at the detector, so there is a row for each. -/
theorem child_sure {l l' : List Nat} (count : n + (1 + sumAll l fun _ => 1) = 6 * m + 1 + sumAll l' fun _ => 1) (few : l'.length ≤ 6) : n < 6 * m + 7 := by
  rw [sum_ones l'] at count; omega

/-- After the last node, an answer has been found if `T` has at most four edges. -/
theorem sure_found {P Q : Prop} (some : at' = 1555 → Happened B s T → (sumAll (between 0 E) fun i => (T i).toNat) ≤ 4 → From T h a E m)
    (known : ¬at' = 1555 → (at' < 1555 ∧ P) ∧ Q) (last : 1555 ≤ m) (happened : Happened B s T) (small : B.graph.count T ≤ 4) (is : E = B.graph.length) : at' < 1555 := by
  by_cases l : at' = 1555
  · obtain ⟨b, hb, ⟨⟨le, _⟩, _⟩, _⟩ := some l happened (by rw [is, count_sum]; exact small)
    omega
  · exact (known l).1.1

/-! ## The answer -/

theorem read_yes {x : Nat → Bool} {f : Nat → Nat} {z : Nat} (before : z = xorAll (between 0 r) fun d => (x d).toNat * f d) (yes : x r = true) :
    z ^^^ f r = xorAll (between 0 (r + 1)) fun d => (x d).toNat * f d := by rw [xor_next, yes, before, Bool.toNat_true, Nat.one_mul]

theorem read_no {x : Nat → Bool} {f : Nat → Nat} {z : Nat} (before : z = xorAll (between 0 r) fun d => (x d).toNat * f d) (no : x r = false) :
    z = xorAll (between 0 (r + 1)) fun d => (x d).toNat * f d := by rw [xor_next, no, before, Bool.toNat_false, Nat.zero_mul, Nat.xor_zero]

/-- **At the end** the set of the node has the syndrome, the answer is what it flips, and no other set with this syndrome has fewer edges. -/
theorem finished [good : B.Good] {z out : Nat} {x : Choice} (known : z < 2 ^ B.detectors) (same : ∀ d, d < B.detectors → s d = z.testBit d)
    (found : ¬at' = 1555 → (at' < 1555 ∧ ∀ r, r < B.detectors → (s r).toNat = xorAll (B.near r) fun i => (x i).toNat) ∧
      (Happened B s T → (sumAll (between 0 B.graph.length) fun i => (x i).toNat) ≤ sumAll (between 0 B.graph.length) fun i => (T i).toNat)) (is : at' < 1555)
    (flips : out = xorAll (between 0 e) fun d => (x d).toNat * B.flips d) (le : e ≤ B.graph.length) (ge : B.graph.length ≤ e) :
    B.graph.syndrome x = z ∧ B.graph.observables x = out ∧ (B.graph.syndrome T = z → B.graph.count x ≤ B.graph.count T) := by
  obtain rfl : e = B.graph.length := Nat.le_antisymm le ge
  obtain ⟨⟨_, left⟩, light⟩ := found (Nat.ne_of_lt is)
  refine ⟨Nat.eq_of_testBit_eq fun r => ?_, by rw [flips_sum, flips], fun is => ?_⟩
  · have bit := good.syndrome x r
    by_cases hr : r < B.detectors
    · rw [← left r hr, same r hr] at bit
      revert bit; cases (B.graph.syndrome x).testBit r <;> cases z.testBit r <;> simp
    · have pos : 2 ^ B.detectors ≤ 2 ^ r := Nat.pow_le_pow_right (by decide) (by omega)
      rw [Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le (syndrome_low x) pos), Nat.testBit_lt_two_pow (Nat.lt_of_lt_of_le known pos)]
  · have := light (bits_near same is)
    rwa [count_sum, count_sum] at this

end DecoderProof.IR.Named.Nodes
