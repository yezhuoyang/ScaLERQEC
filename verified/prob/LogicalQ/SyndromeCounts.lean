import LogicalQ.Losing
import LogicalQ.AllSets
import LerProof.SyndromesTables
/-!
# How many sets of `k` errors a decoder of a smallest set loses

A decoder gives one answer for each syndrome.  If two smallest sets with this syndrome flip something else, then the specification does not say which of them it takes, but
it takes the same one for all sets with this syndrome.  So for each syndrome `s` and each `k` the kernel counts the sets with `k` errors for each class, that is, for each
value of the logical operators.  The answer is one of the classes with a smallest set.  Then at least the sets of all other classes are lost if this is the largest one, and at most
if it is the smallest one.

* `ways`: how many sets with `k` errors flip `v`.
* `tablesOf`: the kernel has all these numbers for one `k` as the lanes of one long number, as in `LongSum.lean`.
* `levels`: for each syndrome the largest and the smallest class with a smallest set, and the sum over all syndromes.
* `counts_sound`: what a sum says.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise.BySyndrome
open LerProof (Packs lane fill)
open DecoderProof (tot)
open LerProof.Syndromes (lt_of_packs)

/-! ## The numbers -/

/-- So many sets with `k` errors flip `v`. -/
def ways : List ℕ → ℕ → ℕ → ℕ
  | [], k, v => if k = 0 ∧ v = 0 then 1 else 0
  | _ :: V, 0, v => ways V 0 v
  | c :: V, k + 1, v => ways V (k + 1) v + ways V k (v ^^^ c)

/-- The number for one error less -/
def before (f : ℕ → ℕ → ℕ) : ℕ → ℕ → ℕ
  | 0, _ => 0
  | k + 1, v => f k v

section
variable {V W : List ℕ} {B m n k v c i s w o E L K : ℕ}

theorem ways_cons : ways (c :: V) k v = ways V k v + before (ways V) k (v ^^^ c) := by cases k <;> simp [ways, before]

theorem ways_le : ∀ {V : List ℕ} {k v : ℕ}, ways V k v ≤ V.length.choose k
  | [], k, v => by
    rw [ways]
    cases k with
    | zero => split_ifs <;> simp
    | succ k => simp
  | c :: V, 0, v => by rw [ways, Nat.choose_zero_right]; exact ways_le.trans (Nat.choose_zero_right _).le
  | c :: V, k + 1, v => by rw [ways, List.length_cons, Nat.choose_succ_succ, Nat.add_comm]; exact Nat.add_le_add ways_le ways_le

theorem ways_perm (h : V.Perm W) : ∀ k v, ways V k v = ways W k v := by
  induction h with
  | nil => exact fun _ _ => rfl
  | cons c _ ih => intro k v; rw [ways_cons, ways_cons, ih]; cases k <;> simp [before, ih]
  | swap a b V =>
    intro k v
    rcases k with _ | _ | k
    · rfl
    · simp only [ways]; omega
    · simp only [ways, Nat.xor_assoc, Nat.xor_comm a b]; omega
  | trans _ _ h1 h2 => exact fun k v => (h1 k v).trans (h2 k v)

/-- What the two halves of the numbers below `2^(n + 1)` are for a set of errors. -/
theorem halves (f : ℕ → ℕ → ℕ) : ∑ x ∈ Finset.range (2 ^ (c :: V).length), f (manyBits (c :: V).length x) (flipBits (c :: V) x) =
    ∑ y ∈ Finset.range (2 ^ V.length), f (manyBits V.length y) (flipBits V y) + ∑ y ∈ Finset.range (2 ^ V.length), f (manyBits V.length y + 1) (flipBits V y ^^^ c) := by
  rw [List.length_cons, pow_succ, Nat.mul_comm, sum_halves, Finset.sum_add_distrib]
  refine congrArg₂ _ (Finset.sum_congr rfl fun y _ => ?_) (Finset.sum_congr rfl fun y _ => ?_)
  · have e1 : (2 * y) % 2 = 0 := by omega
    have e2 : (2 * y) / 2 = y := by omega
    simp only [flipBits, manyBits, e1, e2, if_false, Nat.zero_ne_one, Nat.zero_xor, Nat.zero_add]
  · have e3 : (2 * y + 1) % 2 = 1 := by omega
    have e4 : (2 * y + 1) / 2 = y := by omega
    simp only [flipBits, manyBits, e3, e4, if_true, Nat.xor_comm c, Nat.add_comm 1]

theorem xor_eq_iff {a b c : ℕ} : a ^^^ c = b ↔ a = b ^^^ c := by
  constructor
  · rintro rfl; rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
  · rintro rfl; rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

theorem ways_sum : ∀ {V : List ℕ} {k v : ℕ}, ways V k v = ∑ x ∈ Finset.range (2 ^ V.length), if manyBits V.length x = k ∧ flipBits V x = v then 1 else 0
  | [], k, v => by simp [ways, manyBits, flipBits, eq_comm]
  | c :: V, k, v => by
    rw [halves fun a b => if a = k ∧ b = v then 1 else 0, ways_cons, ways_sum]
    congr 1
    cases k with
    | zero => simp [before]
    | succ k => rw [before, ways_sum]; exact Finset.sum_congr rfl fun y _ => by simp only [Nat.add_right_cancel_iff, xor_eq_iff]

theorem many_choose : ∀ {n k : ℕ}, (∑ x ∈ Finset.range (2 ^ n), if manyBits n x = k then 1 else 0) = n.choose k
  | 0, k => by cases k <;> simp [manyBits]
  | n + 1, k => by
    have := halves (c := 0) (V := List.replicate n 0) fun a _ => if a = k then 1 else 0
    simp only [List.length_cons, List.length_replicate] at this
    rw [this, many_choose]
    cases k with
    | zero => simp
    | succ k => simp only [Nat.add_right_cancel_iff]; rw [many_choose, Nat.choose_succ_succ, Nat.add_comm]

theorem tot_sum (n : ℕ) (f : ℕ → ℕ) : tot n f = ∑ i ∈ Finset.range n, f i := by
  induction n with
  | zero => rfl
  | succ n ih => rw [Finset.sum_range_succ, ← ih, tot, Nat.add_comm]

theorem range_countP (p : ℕ → Bool) (n : ℕ) : (List.range n).countP p = ∑ x ∈ Finset.range n, if p x = true then 1 else 0 := by rw [sum_count 1 p n, Nat.mul_one]

/-- The sets with `k` errors and the syndrome `s`, in the short names: the last `L` bits of what they flip are the logical operators. -/
def alikeAt (V : List ℕ) (E k s : ℕ) : List ℕ := (List.range (2 ^ V.length)).filter fun x => manyBits V.length x == k && flipBits V x % 2 ^ E == s

/-- So many are these. -/
def together (V : List ℕ) (E L k s : ℕ) : ℕ := ∑ o ∈ Finset.range (2 ^ L), ways V k (s + 2 ^ E * o)

theorem flipBits_lt (low : ∀ c ∈ V, c < 2 ^ m) {x : ℕ} : flipBits V x < 2 ^ m := by rw [flipBits_eq]; exact flipsAt_lt low

theorem alikeAt_length (low : ∀ c ∈ V, c < 2 ^ (E + L)) (hs : s < 2 ^ E) : (alikeAt V E k s).length = together V E L k s := by
  rw [alikeAt, ← List.countP_eq_length_filter, range_countP, together]
  simp only [ways_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun x _ => ?_
  have lt := flipBits_lt low (x := x)
  have div : flipBits V x / 2 ^ E < 2 ^ L := by rw [Nat.div_lt_iff_lt_mul (Nat.two_pow_pos E), Nat.mul_comm, ← pow_add]; exact lt
  simp only [Bool.and_eq_true, beq_iff_eq]
  by_cases h : manyBits V.length x = k ∧ flipBits V x % 2 ^ E = s
  · rw [if_pos h, Finset.sum_eq_single_of_mem (flipBits V x / 2 ^ E) (Finset.mem_range.2 div) fun o _ ne => if_neg fun both => ne ?_, if_pos ⟨h.1, by rw [← h.2, Nat.mod_add_div]⟩]
    rw [both.2, Nat.add_mul_div_left _ _ (Nat.two_pow_pos E), Nat.div_eq_of_lt hs, Nat.zero_add]
  · rw [if_neg h]
    refine (Finset.sum_eq_zero fun o _ => if_neg fun both => h ⟨both.1, ?_⟩).symm
    rw [both.2, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hs]

/-- So many of them flip `w`. -/
theorem alikeAt_ways (hw : w % 2 ^ E = s) : (alikeAt V E k s).countP (fun x => flipBits V x == w) = ways V k w := by
  rw [alikeAt, List.countP_filter, range_countP, ways_sum]
  refine Finset.sum_congr rfl fun x _ => if_congr ?_ rfl rfl
  simp only [Bool.and_eq_true, beq_iff_eq]
  exact ⟨fun h => ⟨h.2.1, h.1⟩, fun h => ⟨h.2, h.1, by rw [h.2, hw]⟩⟩

theorem together_le (low : ∀ c ∈ V, c < 2 ^ (E + L)) : ∑ s ∈ Finset.range (2 ^ E), together V E L k s ≤ V.length.choose k := by
  rw [← many_choose (n := V.length) (k := k)]
  have each : ∀ s ∈ Finset.range (2 ^ E), together V E L k s = ∑ x ∈ Finset.range (2 ^ V.length), if manyBits V.length x = k ∧ flipBits V x % 2 ^ E = s then 1 else 0 := fun s hs => by
    rw [← alikeAt_length low (Finset.mem_range.1 hs), alikeAt, ← List.countP_eq_length_filter, range_countP]
    simp only [Bool.and_eq_true, beq_iff_eq]
  rw [Finset.sum_congr rfl each, Finset.sum_comm]
  refine Finset.sum_le_sum fun x _ => ?_
  by_cases h : manyBits V.length x = k
  · rw [if_pos h, Finset.sum_eq_single_of_mem (flipBits V x % 2 ^ E) (Finset.mem_range.2 (Nat.mod_lt _ (Nat.two_pow_pos E))) fun s _ ne => if_neg fun both => ne both.2.symm]
    split_ifs <;> simp
  · rw [Finset.sum_eq_zero fun s _ => if_neg fun both => h both.1]; exact Nat.zero_le _
end

/-! ## The kernel's tables -/

/-- The tables of `V` for `0, 1, …` errors, and from them those of `c :: V`: `prev` is the table before the first one. -/
noncomputable def addOne (B m c : ℕ) (X : List ℕ) : ℕ → (List ℕ → Bool) → Bool :=
  List.rec (fun _ k => k []) (fun x _ ih prev k => LerProof.force (Nat.add x (turn B m c prev)) fun y => ih x fun l => k (y :: l)) X
/-- The tables of `V` for `0, …, K` errors: the lane `v < 2^m` of table `k` is `ways V k v`. -/
noncomputable def tablesOf (B m K : ℕ) (V : List ℕ) : (List ℕ → Bool) → Bool :=
  List.rec (fun k => k (1 :: List.replicate K 0)) (fun c _ ih k => ih fun X => addOne B m c X 0 k) V

/-- The tables `X` are those of `f i`, `f (i + 1)`, … -/
def Rows (B n : ℕ) (f : ℕ → ℕ → ℕ) : ℕ → List ℕ → Prop
  | _, [] => True
  | i, x :: X => Packs B n x (f i) ∧ Rows B n f (i + 1) X

section
variable {V W : List ℕ} {B m n k v c i s w o E L K : ℕ}

theorem turn_packs {x : ℕ} {f : ℕ → ℕ} (pos : 0 < B) (hc : c < 2 ^ m) (hx : Packs B (2 ^ m) x f) : Packs B (2 ^ m) (turn B m c x) fun v => f (v ^^^ c) := fun j => by
  obtain ⟨low, lanes⟩ := turn_lane pos hc (lt_of_packs pos hx)
  by_cases hj : j < 2 ^ m
  · rw [if_pos hj, lanes j hj, hx, if_pos (Nat.xor_lt_two_pow hj hc)]
  · rw [if_neg hj]; exact LerProof.lane_eq_zero low (Nat.le_of_not_lt hj)

theorem addOne_sound (pos : 0 < B) (hc : c < 2 ^ m) (small : ∀ k ≤ K, ∀ v, ways (c :: V) k v < 2 ^ B) : ∀ {X : List ℕ} {i prev : ℕ} {k : List ℕ → Bool}, i + X.length ≤ K + 1 →
    Packs B (2 ^ m) prev (before (ways V) i) → Rows B (2 ^ m) (ways V) i X → addOne B m c X prev k = true →
    ∃ Y, Y.length = X.length ∧ Rows B (2 ^ m) (ways (c :: V)) i Y ∧ k Y = true
  | [], _, _, _, _, _, _, ok => ⟨[], rfl, trivial, ok⟩
  | x :: X, i, prev, k, few, hp, ⟨hx, rest⟩, ok => by
    rw [List.length_cons] at few
    have ok : LerProof.force (Nat.add x (turn B m c prev)) (fun y => addOne B m c X x fun l => k (y :: l)) = true := ok
    rw [LerProof.force_eq] at ok
    have sum := hx.add (turn_packs pos hc hp) fun v _ => by have := small i (by omega) v; rwa [ways_cons] at this
    obtain ⟨Y, len, rows, ok⟩ := addOne_sound pos hc small (i := i + 1) (by omega) hx rest ok
    exact ⟨_ :: Y, by simp [len], ⟨sum.congr fun v _ => ways_cons.symm, rows⟩, ok⟩

theorem tablesOf_sound (pos : 0 < B) : ∀ {V : List ℕ} {k : List ℕ → Bool}, (∀ c ∈ V, c < 2 ^ m) → (∀ i ≤ K, V.length.choose i < 2 ^ B) → tablesOf B m K V k = true →
    ∃ X, X.length = K + 1 ∧ Rows B (2 ^ m) (ways V) 0 X ∧ k X = true
  | [], k, _, _, ok => by
    refine ⟨1 :: List.replicate K 0, by simp, ⟨fun j => ?_, ?_⟩, ok⟩
    · have := LerProof.lane_single (k := B) (c := 1) (Nat.one_lt_two_pow (by omega)) 0 j
      rw [Nat.mul_zero, Nat.shiftLeft_zero] at this
      rw [this, ways]
      by_cases h : j = 0
      · subst h; simp
      · simp [h]
    · have none : ∀ {n i : ℕ}, 0 < i → Rows B (2 ^ m) (ways []) i (List.replicate n 0) := by
        intro n
        induction n with
        | zero => exact fun _ => trivial
        | succ n ih => exact fun h => ⟨Packs.zero.congr fun v _ => by simp [ways, Nat.ne_of_gt h], ih (Nat.succ_pos _)⟩
      exact none one_pos
  | c :: V, k, low, small, ok => by
    have small' : ∀ i ≤ K, V.length.choose i < 2 ^ B := fun i hi => lt_of_le_of_lt (Nat.choose_le_choose i (Nat.le_succ _)) (small i hi)
    obtain ⟨X, len, rows, ok⟩ := tablesOf_sound pos (fun c hc => low c (List.mem_cons_of_mem _ hc)) small' (show tablesOf B m K V (fun X => addOne B m c X 0 k) = true from ok)
    obtain ⟨Y, len', rows', ok⟩ := addOne_sound pos (low c List.mem_cons_self) (fun i hi v => lt_of_le_of_lt ways_le (small i hi)) (by omega) (Packs.zero.congr fun _ _ => rfl) rows ok
    exact ⟨Y, len'.trans len, rows', ok⟩
end

/-! ## The largest and the smallest class -/

/-- The lanes for the value `o` of the logical operators -/
noncomputable def part (B E x o : ℕ) : ℕ := Nat.mod (Nat.shiftRight x (Nat.mul B (Nat.mul (Nat.pow 2 E) o))) (Nat.shiftLeft 1 (Nat.mul B (Nat.pow 2 E)))
/-- All numbers of a list are evaluated. -/
noncomputable def forceAll (l : List ℕ) : (List ℕ → Bool) → Bool := List.rec (fun k => k []) (fun y _ ih k => LerProof.force y fun y => ih fun l => k (y :: l)) l
/-- The lanes of `x` where `a` has a one -/
noncomputable def keep (B x a : ℕ) : ℕ := Nat.land x (Nat.mul (Nat.sub (Nat.pow 2 B) 1) a)
/-- The smallest number in each lane -/
noncomputable def leastAll (B E one H : ℕ) (l : List ℕ) : ℕ → (ℕ → Bool) → Bool :=
  List.rec (fun m k => k m) (fun z _ ih m k => LerProof.force (LerProof.lanesCmp B (Nat.pow 2 E) H m z) fun c => LerProof.force (Nat.add (keep B m c) (keep B z (Nat.sub one c))) fun m => ih m k) l

/-- One table after the other.  `seen` has a one for each syndrome of a smaller set, and `A` has a one for each class that has a smallest set.  `claims` are the numbers of sets that are
lost at least, and those that are not lost at least. -/
noncomputable def levels (B E L one H : ℕ) (X : List ℕ) : List (ℕ × ℕ) → ℕ → List ℕ → Bool :=
  List.rec (fun _ _ _ => true) (fun x _ ih claims seen A =>
    forceAll ((List.range (Nat.pow 2 L)).map (part B E x)) fun Y => LerProof.force (Y.foldr Nat.add 0) fun t =>
    LerProof.force (Nat.add one (Nat.mul (Nat.sub (Nat.pow 2 (Nat.sub B 1)) 2) seen)) fun bar =>
    forceAll (List.zipWith (fun a y => Nat.add a (LerProof.lanesCmp B (Nat.pow 2 E) H bar y)) A Y) fun A => LerProof.force (LerProof.lanesCmp B (Nat.pow 2 E) H one (Nat.add t seen)) fun seen =>
    leastAll B E one H (List.zipWith (fun a y => Nat.sub t (keep B y a)) A Y) t fun m =>
    leastAll B E one H (List.zipWith (fun a y => Nat.add (keep B y a) (keep B t (Nat.sub one a))) A Y) t fun g =>
      Nat.ble (claims.headD (0, 0)).1 (Nat.mod m (Nat.sub (Nat.pow 2 B) 1)) && (Nat.ble (claims.headD (0, 0)).2 (Nat.mod g (Nat.sub (Nat.pow 2 B) 1)) && ih claims.tail seen A)) X

/-- `n` over `k` -/
def quotient (n k : ℕ) : ℕ := Nat.div (n.descFactorial k) k.factorial

/-- **The kernel counts for each syndrome.**  `W` are the short names of what the errors flip. -/
noncomputable def countsBySyndrome (B E L K : ℕ) (W : List ℕ) (claims : List (ℕ × ℕ)) : Bool :=
  Nat.blt 1 B && ((List.range (K + 1)).all (fun k => Nat.blt (Nat.add (quotient W.length k) 1) (Nat.pow 2 (Nat.sub B 1))) && (W.all (fun c => Nat.blt c (Nat.pow 2 (Nat.add E L))) &&
    tablesOf B (Nat.add E L) K W fun X => LerProof.force (LerProof.rep B 1 E) fun one => LerProof.force (LerProof.rep B (Nat.pow 2 (Nat.sub B 1)) E) fun H =>
      levels B E L one H X claims 0 (List.replicate (Nat.pow 2 L) 0)))

/-- A set with less than `i` errors has the syndrome `s`. -/
def Earlier (V : List ℕ) (E L i s : ℕ) : Prop := ∃ t < i, 0 < together V E L t s
/-- A smallest set with the syndrome `s` has the logical operators `o`, and it has less than `i` errors. -/
def Allowed (V : List ℕ) (E L i s o : ℕ) : Prop := ∃ t < i, 0 < ways V t (s + 2 ^ E * o) ∧ ∀ t' < t, together V E L t' s = 0
/-- **What the sums say**: `μ s` sets with `k` errors and the syndrome `s` do not flip what is answered, and `γ s` do, for each answer that a smallest set gives. -/
def Shares (V : List ℕ) (E L k : ℕ) (claim : ℕ × ℕ) : Prop := ∃ μ γ : ℕ → ℕ, claim.1 ≤ ∑ s ∈ Finset.range (2 ^ E), μ s ∧ claim.2 ≤ ∑ s ∈ Finset.range (2 ^ E), γ s ∧
  ∀ s < 2 ^ E, (μ s ≤ together V E L k s ∧ γ s ≤ together V E L k s) ∧ ∀ o < 2 ^ L, Allowed V E L (k + 1) s o → μ s + ways V k (s + 2 ^ E * o) ≤ together V E L k s ∧ γ s ≤ ways V k (s + 2 ^ E * o)

section
variable {V W : List ℕ} {B m n k v c i s w o E L K one H x t : ℕ}

theorem ways_together (ho : o < 2 ^ L) : ways V k (s + 2 ^ E * o) ≤ together V E L k s :=
  Finset.single_le_sum (f := fun o => ways V k (s + 2 ^ E * o)) (fun _ _ => Nat.zero_le _) (Finset.mem_range.2 ho)

theorem seen_succ : Earlier V E L (i + 1) s ↔ Earlier V E L i s ∨ 0 < together V E L i s := by
  constructor
  · rintro ⟨t, ht, h⟩
    rcases Nat.lt_succ_iff_lt_or_eq.1 ht with lt | rfl
    · exact .inl ⟨t, lt, h⟩
    · exact .inr h
  · rintro (⟨t, ht, h⟩ | h)
    · exact ⟨t, Nat.lt_succ_of_lt ht, h⟩
    · exact ⟨i, Nat.lt_succ_self i, h⟩

theorem not_seen : ¬ Earlier V E L i s ↔ ∀ t < i, together V E L t s = 0 := by
  simp only [Earlier, not_exists, not_and, Nat.not_lt, Nat.le_zero]

theorem allowed_succ : Allowed V E L (i + 1) s o ↔ Allowed V E L i s o ∨ (0 < ways V i (s + 2 ^ E * o) ∧ ¬ Earlier V E L i s) := by
  rw [not_seen]
  constructor
  · rintro ⟨t, ht, h⟩
    rcases Nat.lt_succ_iff_lt_or_eq.1 ht with lt | e
    · exact .inl ⟨t, lt, h⟩
    · exact .inr (e ▸ h)
  · rintro (⟨t, ht, h⟩ | h)
    · exact ⟨t, Nat.lt_succ_of_lt ht, h⟩
    · exact ⟨i, Nat.lt_succ_self i, h⟩

theorem Allowed.seen (ho : o < 2 ^ L) : Allowed V E L i s o → Earlier V E L i s := fun ⟨t, ht, h, _⟩ => ⟨t, ht, lt_of_lt_of_le h (ways_together ho)⟩

theorem list_sum (n : ℕ) (f : ℕ → ℕ) : ((List.range n).map f).sum = ∑ i ∈ Finset.range n, f i := by
  induction n with
  | zero => rfl
  | succ n ih => rw [List.range_succ, List.map_append, List.sum_append, ih, Finset.sum_range_succ]; simp

theorem part_packs {f : ℕ → ℕ} (hx : Packs B (2 ^ (E + L)) x f) (ho : o < 2 ^ L) : Packs B (2 ^ E) (part B E x o) fun s => f (s + 2 ^ E * o) := fun j => by
  show lane B ((x >>> (B * (2 ^ E * o))) % (1 <<< (B * 2 ^ E))) j = _
  rw [Nat.one_shiftLeft, LerProof.lane_mod]
  by_cases hj : j < 2 ^ E
  · rw [if_pos hj, if_pos hj, LerProof.lane_shiftRight, hx, if_pos]
    rw [pow_add]
    calc j + 2 ^ E * o < 2 ^ E + 2 ^ E * o := by omega
      _ = 2 ^ E * (o + 1) := by ring
      _ ≤ _ := Nat.mul_le_mul_left _ ho
  · rw [if_neg hj, if_neg hj]

theorem forceAll_eq : ∀ {l : List ℕ} {k : List ℕ → Bool}, forceAll l k = k l
  | [], _ => rfl
  | y :: l, k => by
    show LerProof.force y (fun y => forceAll l fun l => k (y :: l)) = _
    rw [LerProof.force_eq, forceAll_eq]

theorem sum_packs {y : ℕ → ℕ} {f : ℕ → ℕ → ℕ} : ∀ {l : List ℕ}, (∀ o ∈ l, Packs B n (y o) (f o)) → (∀ j < n, (l.map fun o => f o j).sum < 2 ^ B) →
    Packs B n ((l.map y).foldr Nat.add 0) fun j => (l.map fun o => f o j).sum
  | [], _, _ => Packs.zero
  | o :: l, h, small => by
    have rest := sum_packs (l := l) (fun o ho => h o (List.mem_cons_of_mem _ ho)) fun j hj => by have := small j hj; rw [List.map_cons, List.sum_cons] at this; omega
    exact ((h o List.mem_cons_self).add rest fun j hj => by simpa using small j hj).congr fun j _ => by simp

theorem leastAll_sound (pos : 0 < B) (h1 : one = fill B 1 (2 ^ E)) (hH : H = fill B (2 ^ (B - 1)) (2 ^ E)) {z : ℕ → ℕ} {ζ : ℕ → ℕ → ℕ} :
    ∀ {l : List ℕ} {m : ℕ} {μ : ℕ → ℕ} {k : ℕ → Bool}, (∀ o ∈ l, Packs B (2 ^ E) (z o) (ζ o) ∧ ∀ s < 2 ^ E, ζ o s < 2 ^ (B - 1)) → Packs B (2 ^ E) m μ → (∀ s < 2 ^ E, μ s < 2 ^ (B - 1)) →
      leastAll B E one H (l.map z) m k = true → ∃ m' μ', Packs B (2 ^ E) m' μ' ∧ (∀ s < 2 ^ E, μ' s ≤ μ s) ∧ (∀ o ∈ l, ∀ s < 2 ^ E, μ' s ≤ ζ o s) ∧ k m' = true
  | [], m, μ, _, _, hm, _, ok => ⟨m, μ, hm, fun _ _ => le_rfl, by simp, ok⟩
  | o :: l, m, μ, k, hz, hm, lm, ok => by
    have ok : LerProof.force (LerProof.lanesCmp B (Nat.pow 2 E) H m (z o)) (fun c => LerProof.force (Nat.add (keep B m c) (keep B (z o) (Nat.sub one c))) fun m => leastAll B E one H (l.map z) m k) = true := ok
    rw [LerProof.force_eq, LerProof.force_eq] at ok
    obtain ⟨hz0, lz⟩ := hz o List.mem_cons_self
    have both : Packs B (2 ^ E) (Nat.add (keep B m (LerProof.lanesCmp B (Nat.pow 2 E) H m (z o))) (keep B (z o) (Nat.sub one (LerProof.lanesCmp B (Nat.pow 2 E) H m (z o))))) fun s => min (μ s) (ζ o s) := by
      rw [h1, hH]; exact Packs.least pos hm hz0 lm lz
    obtain ⟨m', μ', a, b, d, ok⟩ := leastAll_sound pos h1 hH (l := l) (fun o ho => hz o (List.mem_cons_of_mem _ ho)) both (fun s hs => lt_of_le_of_lt (min_le_left _ _) (lm s hs)) ok
    refine ⟨m', μ', a, fun s hs => (b s hs).trans (min_le_left _ _), fun o' ho' s hs => ?_, ok⟩
    rcases List.mem_cons.1 ho' with rfl | ho'
    · exact (b s hs).trans (min_le_right _ _)
    · exact d o' ho' s hs

open Classical in
theorem levels_sound (two : 1 < B) (h1 : one = fill B 1 (2 ^ E)) (hH : H = fill B (2 ^ (B - 1)) (2 ^ E)) (low : ∀ c ∈ V, c < 2 ^ (E + L)) (small : ∀ i ≤ K, V.length.choose i + 1 < 2 ^ (B - 1)) :
    ∀ {X : List ℕ} {i : ℕ} {claims : List (ℕ × ℕ)} {seen : ℕ} {a : ℕ → ℕ}, i + X.length ≤ K + 1 → Rows B (2 ^ (E + L)) (ways V) i X →
      Packs B (2 ^ E) seen (fun s => if Earlier V E L i s then 1 else 0) → (∀ o < 2 ^ L, Packs B (2 ^ E) (a o) fun s => if Allowed V E L i s o then 1 else 0) →
      levels B E L one H X claims seen ((List.range (Nat.pow 2 L)).map a) = true → ∀ k, i ≤ k → k < i + X.length → Shares V E L k (claims.getD (k - i) (0, 0))
  | [], _, _, _, _, _, _, _, _, _, k, h, h' => by simp at h'; omega
  | x :: X, i, claims, seen, a, few, ⟨hx, rest⟩, hs, ha, ok, k, h, h' => by
    have pos : 0 < B := by omega
    rw [List.length_cons] at few h'
    have bound := small i (by omega)
    have twice : 2 ^ B = 2 * 2 ^ (B - 1) := by rw [← pow_succ']; congr 1; omega
    have t_le {s : ℕ} (hs : s < 2 ^ E) : together V E L i s ≤ V.length.choose i :=
      (Finset.single_le_sum (f := fun s => together V E L i s) (fun _ _ => Nat.zero_le _) (Finset.mem_range.2 hs)).trans (together_le low)
    have y_le {s o : ℕ} : ways V i (s + 2 ^ E * o) ≤ V.length.choose i := ways_le
    simp only [levels] at ok
    rw [forceAll_eq, LerProof.force_eq, LerProof.force_eq] at ok
    simp only [List.zipWith_map, List.zipWith_self] at ok
    rw [forceAll_eq, LerProof.force_eq] at ok
    simp only [List.zipWith_map, List.zipWith_self] at ok
    -- the classes, and all of them together
    have hy : ∀ o ∈ List.range (2 ^ L), Packs B (2 ^ E) (part B E x o) fun s => ways V i (s + 2 ^ E * o) := fun o ho => part_packs hx (List.mem_range.1 ho)
    have ht := (sum_packs hy fun s hs => by rw [list_sum]; have := t_le hs; unfold together at this; omega).congr fun s _ => list_sum _ _
    change Packs B (2 ^ E) (((List.range (2 ^ L)).map (part B E x)).foldr Nat.add 0) (together V E L i) at ht
    set t := ((List.range (2 ^ L)).map (part B E x)).foldr Nat.add 0
    have hone : Packs B (2 ^ E) one fun _ => 1 := h1 ▸ Packs.const (by omega)
    -- the first smallest sets
    have hbar := hone.add (hs.mul (c := 2 ^ (B - 1) - 2) fun s _ => by split_ifs <;> omega) fun s _ => by split_ifs <;> omega
    change Packs B (2 ^ E) (Nat.add one (Nat.mul (Nat.sub (Nat.pow 2 (Nat.sub B 1)) 2) seen)) _ at hbar
    set bar := Nat.add one (Nat.mul (Nat.sub (Nat.pow 2 (Nat.sub B 1)) 2) seen)
    have new : ∀ o < 2 ^ L, Packs B (2 ^ E) (Nat.add (a o) (LerProof.lanesCmp B (Nat.pow 2 E) H bar (part B E x o))) fun s => if Allowed V E L (i + 1) s o then 1 else 0 := fun o ho => by
      have cmp := Packs.cmp pos hbar (hy o (List.mem_range.2 ho)) (fun s _ => by split_ifs <;> omega) fun s _ => by have := y_le (s := s) (o := o); omega
      rw [hH]
      refine ((ha o ho).add cmp fun s _ => by split_ifs <;> omega).congr fun s _ => ?_
      have := y_le (s := s) (o := o)
      by_cases b : Earlier V E L i s
      · have far : ¬ 1 + (2 ^ (B - 1) - 2) * 1 ≤ ways V i (s + 2 ^ E * o) := by omega
        rw [if_pos b, if_neg far, Nat.add_zero]
        exact if_congr ⟨fun h => allowed_succ.2 (.inl h), fun h => (allowed_succ.1 h).resolve_right fun h => h.2 b⟩ rfl rfl
      · have no : ¬ Allowed V E L i s o := fun h => b (h.seen ho)
        rw [if_neg b, if_neg no, Nat.zero_add, Nat.mul_zero, Nat.add_zero]
        exact if_congr ⟨fun h => allowed_succ.2 (.inr ⟨h, b⟩), fun h => ((allowed_succ.1 h).resolve_left no).1⟩ rfl rfl
    set a' : ℕ → ℕ := fun o => Nat.add (a o) (LerProof.lanesCmp B (Nat.pow 2 E) H bar (part B E x o))
    have hs' : Packs B (2 ^ E) (LerProof.lanesCmp B (Nat.pow 2 E) H one (Nat.add t seen)) fun s => if Earlier V E L (i + 1) s then 1 else 0 := by
      have sum := ht.add hs fun s hs => by have := t_le hs; split_ifs <;> omega
      rw [hH]
      refine (Packs.cmp pos hone sum (fun s _ => by omega) fun s hs => by have := t_le hs; split_ifs <;> omega).congr fun s _ => if_congr ?_ rfl rfl
      rw [seen_succ]
      by_cases b : Earlier V E L i s
      · simp [b]
      · simp only [b, if_false, false_or, Nat.add_zero]; exact Iff.rfl
    have ones {o s : ℕ} : (if Allowed V E L (i + 1) s o then 1 else 0) ≤ 1 := by split_ifs <;> omega
    -- what is lost at least, and what is not lost at least
    have hz : ∀ o ∈ List.range (2 ^ L), Packs B (2 ^ E) (Nat.sub t (keep B (part B E x o) (a' o)))
        (fun s => together V E L i s - if (if Allowed V E L (i + 1) s o then 1 else 0) = 1 then ways V i (s + 2 ^ E * o) else 0) ∧
        ∀ s < 2 ^ E, (together V E L i s - if (if Allowed V E L (i + 1) s o then 1 else 0) = 1 then ways V i (s + 2 ^ E * o) else 0) < 2 ^ (B - 1) := fun o ho => by
      have ho' := List.mem_range.1 ho
      exact ⟨ht.sub ((hy o ho).keep (new o ho') fun _ _ => ones) fun s _ => by have := ways_together (V := V) (k := i) (s := s) (E := E) ho'; split_ifs <;> omega,
        fun s hs => by have := t_le hs; omega⟩
    obtain ⟨m, μ, hm, m1, m2, ok⟩ := leastAll_sound pos h1 hH hz ht (fun s hs => by have := t_le hs; omega) ok
    have hz' : ∀ o ∈ List.range (2 ^ L), Packs B (2 ^ E) (Nat.add (keep B (part B E x o) (a' o)) (keep B t (Nat.sub one (a' o))))
        (fun s => (if (if Allowed V E L (i + 1) s o then 1 else 0) = 1 then ways V i (s + 2 ^ E * o) else 0) +
          if 1 - (if Allowed V E L (i + 1) s o then 1 else 0) = 1 then together V E L i s else 0) ∧
        ∀ s < 2 ^ E, ((if (if Allowed V E L (i + 1) s o then 1 else 0) = 1 then ways V i (s + 2 ^ E * o) else 0) +
          if 1 - (if Allowed V E L (i + 1) s o then 1 else 0) = 1 then together V E L i s else 0) < 2 ^ (B - 1) := fun o ho => by
      have ho' := List.mem_range.1 ho
      have le : ∀ s < 2 ^ E, ((if (if Allowed V E L (i + 1) s o then 1 else 0) = 1 then ways V i (s + 2 ^ E * o) else 0) +
          if 1 - (if Allowed V E L (i + 1) s o then 1 else 0) = 1 then together V E L i s else 0) < 2 ^ (B - 1) := fun s hs => by
        have := t_le hs; have := y_le (s := s) (o := o); by_cases c : Allowed V E L (i + 1) s o <;> simp only [c, if_true, if_false] <;> simp <;> omega
      exact ⟨((hy o ho).keep (new o ho') fun _ _ => ones).add (ht.keep (hone.sub (new o ho') fun _ _ => ones) fun _ _ => Nat.sub_le _ _) fun s hs => (le s hs).trans_le (by omega), le⟩
    obtain ⟨g, γ, hg, g1, g2, ok⟩ := leastAll_sound pos h1 hH hz' ht (fun s hs => by have := t_le hs; omega) ok
    simp only [Bool.and_eq_true, Nat.ble_eq] at ok
    obtain ⟨low1, low2, ok⟩ := ok
    have sums {x : ℕ} {f : ℕ → ℕ} (hf : Packs B (2 ^ E) x f) (le : ∀ s < 2 ^ E, f s ≤ together V E L i s) : Nat.mod x (Nat.sub (Nat.pow 2 B) 1) = ∑ s ∈ Finset.range (2 ^ E), f s := by
      have := hf.sum pos (by
        rw [tot_sum]
        have := (Finset.sum_le_sum fun s hs => le s (Finset.mem_range.1 hs)).trans (together_le (k := i) low)
        omega)
      rwa [tot_sum] at this
    rcases Nat.eq_or_lt_of_le h with rfl | lt
    · rw [Nat.sub_self]
      have first : claims.getD 0 (0, 0) = claims.headD (0, 0) := by cases claims <;> rfl
      rw [first]
      refine ⟨μ, γ, (sums hm m1) ▸ low1, (sums hg g1) ▸ low2, fun s hs => ⟨⟨m1 s hs, g1 s hs⟩, fun o ho allowed => ?_⟩⟩
      have a1 := m2 o (List.mem_range.2 ho) s hs
      have a2 := g2 o (List.mem_range.2 ho) s hs
      have := ways_together (V := V) (k := i) (s := s) (E := E) ho
      simp only [allowed, if_true] at a1 a2
      simp at a2
      exact ⟨by omega, a2⟩
    · have := levels_sound two h1 hH low small (i := i + 1) (claims := claims.tail) (a := a') (by omega) rest hs' new ok k lt (by omega)
      have next : claims.getD (k - i) (0, 0) = claims.tail.getD (k - (i + 1)) (0, 0) := by
        obtain ⟨j, rfl⟩ : ∃ j, k = i + 1 + j := ⟨k - (i + 1), by omega⟩
        rw [show i + 1 + j - i = j + 1 by omega, show i + 1 + j - (i + 1) = j by omega]
        cases claims <;> simp
      rwa [next]

/-- **What the kernel's sums say.** -/
theorem counts_sound {claims : List (ℕ × ℕ)} (h : countsBySyndrome B E L K W claims = true) : ∀ k ≤ K, Shares W E L k (claims.getD k (0, 0)) := by
  simp only [countsBySyndrome, Bool.and_eq_true, List.all_eq_true, Nat.blt_eq, List.mem_range, LerProof.force_eq] at h
  obtain ⟨two, small, low, h⟩ := h
  have twice : 2 ^ B = 2 * 2 ^ (B - 1) := by rw [← pow_succ']; congr 1; omega
  have small : ∀ i ≤ K, W.length.choose i + 1 < 2 ^ (B - 1) := fun i hi => by
    have := small i (by omega)
    rwa [show quotient W.length i = W.length.choose i from (Nat.choose_eq_descFactorial_div_factorial _ _).symm] at this
  obtain ⟨X, len, rows, h⟩ := tablesOf_sound (by omega) low (fun i hi => by have := small i hi; omega) h
  intro k hk
  have start : List.replicate (Nat.pow 2 L) 0 = (List.range (Nat.pow 2 L)).map fun _ => 0 := by simp
  rw [start] at h
  exact levels_sound two (LerProof.rep_eq ..) (LerProof.rep_eq ..) low small (i := 0) (by omega) rows
    (Packs.zero.congr fun s _ => (if_neg fun ⟨t, ht, _⟩ => absurd ht (Nat.not_lt_zero t)).symm)
    (fun o _ => Packs.zero.congr fun s _ => (if_neg fun ⟨t, ht, _⟩ => absurd ht (Nat.not_lt_zero t)).symm) h k (Nat.zero_le _) (by omega)
end
end LogicalQ.Noise.BySyndrome
