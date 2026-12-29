import LogicalQ.CurveTables
/-!
# Which answers are sure for all weights in a range

An edge with the probability `P` weighs `ln((1 − P)/P)`, and `P` depends on `p`.  For all `p ≤ p₀` this weight is `ln(p₀/p)` plus a number that hardly changes: with `μ = K·ln(p₀/p) ≥ 0`, it is, times `K`,

    between lo + μ and hi + μ             for whole numbers lo, hi of this edge.

So a set `C` with more edges gains more if `p` becomes smaller.  For each pattern `s` and each value `l` of `L` the kernel knows from two tables

* `M`, the set with the fewest edges among those with `∂M = s` and `L(M) = l`, and then with the smallest sum of `hi`,
* the smallest sum of `lo` for a set `C` with `∂C = s` that flips the other value.

If this sum is larger by more than `K·δ`, and no such `C` has fewer edges than `M`, then `C` is more than `δ` heavier than `M`, **for every `p ≤ p₀`**.  So every set that is close to a lightest one flips `l`: this answer is sure.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Digits
open LerProof hiding Fault Circuit
open DecoderProof (Edge Graph Choice cons)
open Syndromes hiding Kind

/-- An edge, both whole numbers for its weight, and the weight -/
structure Priced₂ where
  g : Edge
  lo : ℕ
  hi : ℕ
  r : ℝ

section
variable (sel : List ℕ)

/-- All detectors of the edge are among those that count. -/
def inner (g : Edge) : Bool := Nat.beq (Nat.land g.dets (scope sel)) g.dets

theorem gather_perm : ∀ (G : Graph) {k : Place → Bool}, gather sel (scope sel) G k = true →
    (∀ g ∈ G, (inner sel g = true ∧ g.obs < 2) ∨ (inner sel g = false ∧ g.dets &&& scope sel = 0 ∧ g.obs = 0)) ∧
      ∃ E, E.Perm ((G.filter (inner sel)).map fun g => (g.w, look sel g.dets g.obs)) ∧ k E = true
  | [], k, ok => ⟨fun _ h => absurd h List.not_mem_nil, [], .refl _, ok⟩
  | g :: G, k, ok => by
    obtain ⟨all, E, perm, ok⟩ := gather_perm G ok
    rw [force_true, force_true, sel_rec] at ok
    split at ok
    · next yes =>
      obtain ⟨less, ok⟩ := if_true'.1 ok
      obtain ⟨E', perm', ok⟩ := insert_sound _ _ _ ok
      have yes : inner sel g = true := yes
      refine ⟨List.forall_mem_cons.2 ⟨.inl ⟨yes, Nat.blt_eq ▸ less⟩, all⟩, E', ?_, ok⟩
      rw [List.filter_cons_of_pos yes, List.map_cons]
      exact perm'.trans (perm.cons _)
    · next no =>
      obtain ⟨apart, ok⟩ := if_true'.1 ok
      obtain ⟨zero, ok⟩ := if_true'.1 ok
      have no : inner sel g = false := Bool.eq_false_iff.2 no
      refine ⟨List.forall_mem_cons.2 ⟨.inr ⟨no, Nat.eq_of_beq_eq_true apart, Nat.eq_of_beq_eq_true zero⟩, all⟩, E, ?_, ok⟩
      rw [List.filter_cons_of_neg (by simp [no])]
      exact perm

/-- What some edges flip of the bits that count -/
noncomputable def seenOf (m : List Priced₂) : ℕ := m.foldr (fun h v => v ^^^ look sel h.g.dets h.g.obs) 0
/-- What the chosen edges weigh -/
noncomputable def weighs : List Priced₂ → Choice → ℝ
  | [], _ => 0
  | h :: H, x => (if x 0 then h.r else 0) + weighs H fun i => x (i + 1)

/-- The sums of the kernel are about some of the edges. -/
theorem sub_of (f : Priced₂ → ℕ) : ∀ {H : List Priced₂} {v w : ℕ}, Sub (H.map fun h => (f h, look sel h.g.dets h.g.obs)) v w ↔ ∃ m, m.Sublist H ∧ seenOf sel m = v ∧ (m.map f).sum = w
  | [], v, w => by
    constructor
    · intro s; cases s; exact ⟨[], .refl _, rfl, rfl⟩
    · rintro ⟨m, sub, rfl, rfl⟩; obtain rfl := List.sublist_nil.1 sub; exact .nil
  | h :: H, v, w => by
    constructor
    · intro s
      cases s with
      | skip s => obtain ⟨m, sub, a, b⟩ := (sub_of f).1 s; exact ⟨m, sub.cons _, a, b⟩
      | take s =>
        obtain ⟨m, sub, rfl, rfl⟩ := (sub_of f).1 s
        exact ⟨h :: m, sub.cons₂ _, rfl, by rw [List.map_cons, List.sum_cons, Nat.add_comm]⟩
    · rintro ⟨m, sub, rfl, rfl⟩
      cases sub with
      | cons _ sub => exact .skip ((sub_of f).2 ⟨m, sub, rfl, rfl⟩)
      | @cons₂ m _ _ sub => rw [List.map_cons (f := f), List.sum_cons, Nat.add_comm]; exact .take ((sub_of f).2 ⟨m, sub, rfl, rfl⟩)

private theorem cross (a b c d : ℕ) : a ^^^ b ^^^ (c ^^^ d) = a ^^^ c ^^^ (b ^^^ d) := by rw [Nat.xor_assoc, Nat.xor_assoc, ← Nat.xor_assoc b, Nat.xor_comm b c, Nat.xor_assoc]

/-- **A set of edges and the part of it that counts**: this part can be exchanged, and then the syndrome changes only there. -/
theorem parts : ∀ {H : List Priced₂}, (∀ h ∈ H, (inner sel h.g = true ∧ h.g.obs < 2) ∨ (inner sel h.g = false ∧ h.g.dets &&& scope sel = 0 ∧ h.g.obs = 0)) → ∀ x : Choice,
    ∃ m r, m.Sublist (H.filter fun h => inner sel h.g) ∧ seenOf sel m = look sel (Graph.syndrome (H.map (·.g)) x) (Graph.observables (H.map (·.g)) x) ∧ weighs H x = (m.map (·.r)).sum + r ∧
      ∀ m', m'.Sublist (H.filter fun h => inner sel h.g) → ∃ y, weighs H y = (m'.map (·.r)).sum + r ∧ seenOf sel m' = look sel (Graph.syndrome (H.map (·.g)) y) (Graph.observables (H.map (·.g)) y) ∧
        (Graph.syndrome (H.map (·.g)) y ^^^ Graph.syndrome (H.map (·.g)) x) &&& scope sel = Graph.syndrome (H.map (·.g)) y ^^^ Graph.syndrome (H.map (·.g)) x
  | [], _, x => ⟨[], 0, .refl _, look_zero.symm, by simp [weighs], fun m' sub => ⟨x, by obtain rfl := List.sublist_nil.1 sub; simp [weighs, seenOf, Graph.syndrome, Graph.observables, look_zero]⟩⟩
  | h :: H, all, x => by
    obtain ⟨here, all⟩ := List.forall_mem_cons.1 all
    obtain ⟨m, r, sub, seen, weigh, swap⟩ := parts all fun i => x (i + 1)
    have glance (y : Choice) : look sel (Graph.syndrome ((h :: H).map (·.g)) y) (Graph.observables ((h :: H).map (·.g)) y) =
        look sel (Graph.syndrome (H.map (·.g)) fun i => y (i + 1)) (Graph.observables (H.map (·.g)) fun i => y (i + 1)) ^^^ if y 0 then look sel h.g.dets h.g.obs else 0 := by
      rw [List.map_cons, Graph.syndrome, Graph.observables, look_xor, Nat.xor_comm]
      split <;> first | rfl | rw [look_zero]
    have syndrome (y : Choice) : Graph.syndrome ((h :: H).map (·.g)) y = (if y 0 then h.g.dets else 0) ^^^ Graph.syndrome (H.map (·.g)) fun i => y (i + 1) := rfl
    have shift (b : Bool) (y : Choice) : (fun i => cons b y (i + 1)) = y := rfl
    rcases here with ⟨yes, -⟩ | ⟨no, apart, zero⟩
    · rw [List.filter_cons_of_pos (by simpa using yes)]
      have yes : h.g.dets &&& scope sel = h.g.dets := Nat.eq_of_beq_eq_true yes
      have pre : ∀ (b : Bool) (m' : List Priced₂), m'.Sublist (H.filter fun h => inner sel h.g) → ∃ y, weighs (h :: H) y = (if b then h.r else 0) + (m'.map (·.r)).sum + r ∧
          (seenOf sel m' ^^^ if b then look sel h.g.dets h.g.obs else 0) = look sel (Graph.syndrome ((h :: H).map (·.g)) y) (Graph.observables ((h :: H).map (·.g)) y) ∧
          (Graph.syndrome ((h :: H).map (·.g)) y ^^^ Graph.syndrome ((h :: H).map (·.g)) x) &&& scope sel = Graph.syndrome ((h :: H).map (·.g)) y ^^^ Graph.syndrome ((h :: H).map (·.g)) x := by
        intro b m' sub'
        obtain ⟨y, a, c, d⟩ := swap m' sub'
        refine ⟨cons b y, ?_, ?_, ?_⟩
        · rw [weighs, shift, a, ← add_assoc]; rfl
        · rw [glance, shift, ← c]; rfl
        · rw [syndrome, syndrome, shift, cross, Nat.and_xor_distrib_right, d, Nat.and_xor_distrib_right]
          have (c : Bool) : (if c then h.g.dets else 0) &&& scope sel = if c then h.g.dets else 0 := by cases c; exact Nat.zero_and _; exact yes
          rw [this, this]
      refine ⟨if x 0 then h :: m else m, r, ?_, ?_, ?_, fun m' sub' => ?_⟩
      · split; exact sub.cons₂ _; exact sub.cons _
      · rw [glance, ← seen]; split <;> simp [seenOf]
      · rw [weighs, weigh]; split <;> simp [add_assoc]
      · cases sub' with
        | cons _ sub' => have := pre false m' sub'; simpa using this
        | @cons₂ m' _ _ sub' => have := pre true m' sub'; simpa [seenOf] using this
    · rw [List.filter_cons_of_neg (by simp [no])]
      have nothing : look sel h.g.dets h.g.obs = 0 := by rw [zero, look_eq, ← select_scope, apart, select_zero]
      refine ⟨m, r + if x 0 then h.r else 0, sub, ?_, ?_, fun m' sub' => ?_⟩
      · rw [glance, nothing, ite_self, Nat.xor_zero]; exact seen
      · rw [weighs, weigh]; ring
      · obtain ⟨y, a, c, d⟩ := swap m' sub'
        refine ⟨cons (x 0) y, ?_, ?_, ?_⟩
        · rw [weighs, shift, a]; show (if x 0 then _ else _) + _ = _; ring
        · rw [glance, shift, nothing, ite_self, Nat.xor_zero]; exact c
        · rw [syndrome, syndrome, shift, cross]
          show ((if x 0 then h.g.dets else 0) ^^^ (if x 0 then h.g.dets else 0) ^^^ _) &&& _ = (if x 0 then h.g.dets else 0) ^^^ (if x 0 then h.g.dets else 0) ^^^ _
          rw [Nat.xor_self, Nat.zero_xor]; exact d
end

section
variable {sel : List ℕ} {H : List Priced₂} {b κ K : ℕ} {μ δ : ℝ} {L₁ L₂ : Sizes} {n₁ n₂ W₁ W₂ : ℕ} {E₁ E₂ : Place}

/-- **What is sure for all weights in the range.**  `v` are the bits of `s` that count, and `l`.  `W₁` is the table of `2^b + hi`, so the number of edges comes first, and `W₂` that of `lo`. -/
theorem sure (all : ∀ h ∈ H, (inner sel h.g = true ∧ h.g.obs < 2) ∨ (inner sel h.g = false ∧ h.g.dets &&& scope sel = 0 ∧ h.g.obs = 0))
    (p₁ : E₁.Perm ((H.filter fun h => inner sel h.g).map fun h => (2 ^ b + h.hi, look sel h.g.dets h.g.obs)))
    (p₂ : E₂.Perm ((H.filter fun h => inner sel h.g).map fun h => (h.lo, look sel h.g.dets h.g.obs)))
    (l₁ : Least L₁ E₁ n₁ W₁) (l₂ : Least L₂ E₂ n₂ W₂)
    (small : (H.map (·.hi)).sum < 2 ^ b) (light : H.length * 2 ^ b + 2 ^ b ≤ far)
    (μ0 : 0 ≤ μ) (between : ∀ h ∈ H, (h.lo : ℝ) + μ ≤ K * h.r ∧ K * h.r ≤ h.hi + μ) (room : K * δ ≤ κ)
    {s l : ℕ} (hl : l < 2) (hn : look sel s l < 2 ^ n₁)
    (gap : lane L₁.w W₁ (look sel s l) % 2 ^ b + κ < lane L₂.w W₂ (look sel s l ^^^ 1))
    (count : lane L₁.w W₁ (look sel s l) - lane L₁.w W₁ (look sel s l) % 2 ^ b ≤ lane L₁.w W₁ (look sel s l ^^^ 1))
    {x : Choice} (is : Graph.syndrome (H.map (·.g)) x = s) (obs : Graph.observables (H.map (·.g)) x < 2)
    (near : ∀ y, Graph.syndrome (H.map (·.g)) y = s → weighs H x ≤ weighs H y + δ) : Graph.observables (H.map (·.g)) x = l := by
  by_contra ne
  set I := H.filter fun h => inner sel h.g with hI
  obtain ⟨m, r, sub, seen, weigh, swap⟩ := parts sel all x
  rw [is, Syndromes.other hl obs ne] at seen
  have his (m : List Priced₂) (sub : m.Sublist I) : (m.map (·.hi)).sum < 2 ^ b :=
    lt_of_le_of_lt ((List.Sublist.map _ (sub.trans List.filter_sublist)).sum_le_sum fun _ _ => Nat.zero_le _) small
  have long (m : List Priced₂) (sub : m.Sublist I) : m.length ≤ H.length := (sub.trans List.filter_sublist).length_le
  have sums (m : List Priced₂) : (m.map fun h => 2 ^ b + h.hi).sum = m.length * 2 ^ b + (m.map (·.hi)).sum := by
    induction m with
    | nil => simp
    | cons h m ih => simp only [List.map_cons, List.sum_cons, ih, List.length_cons]; ring
  have u₁ := (l₁.under (((sub_of sel fun h => 2 ^ b + h.hi).2 ⟨m, sub, seen, rfl⟩).perm p₁.symm)).2
  have u₂ := (l₂.under (((sub_of sel fun h => h.lo).2 ⟨m, sub, seen, rfl⟩).perm p₂.symm)).2
  rw [sums] at u₁
  have pos := Nat.two_pow_pos b
  -- the value `l` is reached by some edges, too
  have reached : lane L₁.w W₁ (look sel s l) < far := by
    by_contra no
    have le := l₁.most (look sel s l)
    have is : lane L₁.w W₁ (look sel s l) = far := le_antisymm le (not_lt.1 no)
    have h1 := his m sub
    have h2 := Nat.mul_le_mul_right (2 ^ b) (long m sub)
    have h3 := Nat.mod_lt far pos
    have h4 : m.length * 2 ^ b + (m.map (·.hi)).sum < far - far % 2 ^ b := by
      -- `H.length * 2^b + 2^b ≤ far`, and the left side is a multiple of `2^b`
      have h5 : (H.length + 1) * 2 ^ b ≤ far := by rw [Nat.add_mul, Nat.one_mul]; exact light
      have h6 : (H.length + 1) * 2 ^ b ≤ far - far % 2 ^ b := by
        rw [show far - far % 2 ^ b = far / 2 ^ b * 2 ^ b by have := Nat.div_add_mod' far (2 ^ b); omega]
        exact Nat.mul_le_mul_right _ ((Nat.le_div_iff_mul_le pos).2 h5)
      rw [Nat.add_mul, Nat.one_mul] at h6; omega
    rw [is] at count; omega
  obtain ⟨m', sub', seen', sum'⟩ := (sub_of sel fun h => 2 ^ b + h.hi).1 ((l₁.attained hn reached).perm p₁)
  rw [sums] at sum'
  have h1 := his m sub; have h1' := his m' sub'
  rw [← sum', Nat.mul_add_mod', Nat.mod_eq_of_lt h1'] at gap count
  have fewer : m'.length ≤ m.length := by
    have : m'.length * 2 ^ b < (m.length + 1) * 2 ^ b := by rw [Nat.add_mul, Nat.one_mul]; omega
    exact Nat.lt_succ_iff.1 (Nat.lt_of_mul_lt_mul_right this)
  obtain ⟨y, weigh', look', inside⟩ := swap m' sub'
  have here : Graph.syndrome (H.map (·.g)) y = s := by
    refine (same_of_look (l := Graph.observables (H.map (·.g)) y) (o := l) (is ▸ inside) ?_)
    rw [← look', seen']
  have le := near y here
  rw [weigh, weigh'] at le
  have mem (m : List Priced₂) (sub : m.Sublist I) : ∀ h ∈ m, h ∈ H := fun h hh => List.mem_of_mem_filter (sub.subset hh)
  have low (m : List Priced₂) (sub : ∀ h ∈ m, h ∈ H) : (((m.map (·.lo)).sum : ℕ) : ℝ) + m.length * μ ≤ K * (m.map (·.r)).sum := by
    induction m with
    | nil => simp
    | cons h m ih =>
      have := ih fun h hh => sub h (List.mem_cons_of_mem _ hh)
      have := (between h (sub h List.mem_cons_self)).1
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]; linarith
  have high (m : List Priced₂) (sub : ∀ h ∈ m, h ∈ H) : K * (m.map (·.r)).sum ≤ (((m.map (·.hi)).sum : ℕ) : ℝ) + m.length * μ := by
    induction m with
    | nil => simp
    | cons h m ih =>
      have := ih fun h hh => sub h (List.mem_cons_of_mem _ hh)
      have := (between h (sub h List.mem_cons_self)).2
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]; linarith
  have a := low m (mem m sub); have c := high m' (mem m' sub')
  have d : (K : ℝ) * (m.map (·.r)).sum ≤ K * (m'.map (·.r)).sum + K * δ := by rw [← mul_add]; exact mul_le_mul_of_nonneg_left (by linarith) (Nat.cast_nonneg K)
  have e : (m'.length : ℝ) * μ ≤ m.length * μ := mul_le_mul_of_nonneg_right (by exact_mod_cast fewer) μ0
  have f : (((m'.map (·.hi)).sum + κ : ℕ) : ℝ) < ((m.map (·.lo)).sum : ℕ) := by exact_mod_cast gap.trans_le u₂
  rw [Nat.cast_add] at f
  linarith
end
end LogicalQ.Digits
