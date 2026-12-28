import LerProof.Check
/-!
# What the checks mean

Trees are functions on their index range, guard constants are fills, and a passed comparison is an inequality in each
lane.  The graph, the distances, the prices and the potentials are then read off the tables.
-/
namespace LerProof
open DecoderProof

/-! ## Sums -/

theorem tot_congr' {m : Nat} {f g : Nat → Nat} (h : ∀ i < m, f i = g i) : tot m f = tot m g := by
  induction m with
  | zero => rfl
  | succ m ih => simp only [tot, h m (by omega), ih fun i hi => h i (by omega)]

theorem tot_mono {m : Nat} {f g : Nat → Nat} (h : ∀ i < m, f i ≤ g i) : tot m f ≤ tot m g := by
  induction m with
  | zero => exact Nat.le_refl _
  | succ m ih => exact Nat.add_le_add (h m (by omega)) (ih fun i hi => h i (by omega))

theorem tot_le_mul {m c : Nat} {f : Nat → Nat} (h : ∀ i < m, f i ≤ c) : tot m f ≤ m * c := by
  induction m with
  | zero => simp [tot]
  | succ m ih =>
    have := h m (by omega); have := ih fun i hi => h i (by omega)
    rw [tot, Nat.succ_mul]; omega

/-- Lanes of a sum, if no lane overflows. -/
theorem lane_tot {k n : Nat} {f : Nat → Nat} (h : ∀ j, tot n (fun i => lane k (f i) j) < 2 ^ k) (j : Nat) :
    lane k (tot n f) j = tot n fun i => lane k (f i) j := by
  induction n generalizing j with
  | zero => simp [tot, lane]
  | succ n ih =>
    simp only [tot] at h ⊢
    have ih := ih fun j => Nat.lt_of_le_of_lt (Nat.le_add_left _ _) (h j)
    rw [lane_add fun i => by rw [ih]; exact h i, ih]

theorem rsum_tot (n : Nat) (f : Nat → Nat) : rsum (List.range n) (fun i => (f i : Rat)) = (tot n f : Nat) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [List.range_succ, rsum_append, ih, rsum_cons, rsum_nil, tot, Rat.natCast_add]; grind

theorem rsum_perm {α : Type} {l k : List α} (h : l.Perm k) (f : α → Rat) : rsum l f = rsum k f := by
  induction h with
  | nil => rfl
  | cons a _ ih => rw [rsum_cons, rsum_cons, ih]
  | swap a b l => simp only [rsum_cons]; grind
  | trans _ _ h₁ h₂ => exact h₁.trans h₂

/-- A list of distinct indices contributes at most the full sum. -/
theorem rsum_le_range {l : List Nat} {n : Nat} {f : Nat → Rat} (hl : l.Nodup) (hn : ∀ a ∈ l, a < n)
    (hf : ∀ a < n, 0 ≤ f a) : rsum l f ≤ rsum (List.range n) f := by
  induction n generalizing l with
  | zero => cases l with
    | nil => exact Rat.le_refl
    | cons a l => exact absurd (hn a (by simp)) (Nat.not_lt_zero a)
  | succ n ih =>
    rw [List.range_succ, rsum_append, rsum_cons, rsum_nil, Rat.add_zero]
    have low := ih (hl.erase n) (fun a ha => by
      have := (List.Nodup.mem_erase_iff hl).1 ha; have := hn a this.2; omega) fun a ha => hf a (by omega)
    have split : rsum l f ≤ rsum (l.erase n) f + f n := by
      by_cases hm : n ∈ l
      · have := (List.perm_cons_erase hm)
        rw [rsum_perm this, rsum_cons]; grind
      · rw [List.erase_of_not_mem hm]; have := hf n (by omega); grind
    grind

/-! ## Trees -/

namespace Tree
variable {α : Type}

theorem get_node [Inhabited α] (l r : Tree α) (k : Nat) (a : α) (i : Nat) :
    (node l k a r).get i = if i = k then a else if i < k then l.get i else r.get i := by
  show cond (Nat.beq i k) a (cond (Nat.blt i k) (l.get i) (r.get i)) = _
  have h₁ : Nat.beq i k = decide (i = k) := by rw [Bool.eq_iff_iff]; simp
  have h₂ : Nat.blt i k = decide (i < k) := by rw [Bool.eq_iff_iff]; simp [Nat.blt_eq]
  rw [h₁, h₂]; simp only [Bool.cond_decide]

theorem sum_node (f : Nat → α → Nat) (l r : Tree α) (k : Nat) (a : α) :
    (node l k a r).sum f = l.sum f + f k a + r.sum f := rfl

theorem all_node (p : Nat → α → Bool) (l r : Tree α) (k : Nat) (a : α) :
    (node l k a r).all p = (l.all p && p k a && r.all p) := by
  show cond (l.all p) (cond (p k a) (r.all p) false) false = _
  cases l.all p <;> cases p k a <;> rfl

theorem fills_node (l r : Tree α) (k : Nat) (a : α) (lo hi : Nat) :
    (node l k a r).fills lo hi = (l.fills lo k && r.fills (k + 1) hi) := by
  show cond (l.fills lo k) (r.fills (k + 1) hi) false = _
  cases l.fills lo k <;> rfl

theorem fills_leaf (lo hi : Nat) : (leaf : Tree α).fills lo hi = decide (lo = hi) := by
  show Nat.beq lo hi = _
  rw [Bool.eq_iff_iff]; simp

theorem fills_le {t : Tree α} {lo hi : Nat} (h : t.fills lo hi = true) : lo ≤ hi := by
  induction t generalizing lo hi with
  | leaf => simp [fills_leaf] at h; omega
  | node l k a r il ir =>
    simp only [fills_node, Bool.and_eq_true] at h
    have := il h.1; have := ir h.2; omega

/-- A test of all entries, for the entries in the index range. -/
theorem all_get [Inhabited α] {t : Tree α} {p : Nat → α → Bool} {lo hi : Nat} (h : t.fills lo hi = true)
    (hp : t.all p = true) : ∀ i, lo ≤ i → i < hi → p i (t.get i) = true := by
  induction t generalizing lo hi with
  | leaf => simp [fills_leaf] at h; omega
  | node l k a r il ir =>
    simp only [fills_node, all_node, Bool.and_eq_true] at h hp
    intro i h₁ h₂
    rw [get_node]
    split
    · rename_i e; rw [e]; exact hp.1.2
    · split
      · exact il h.1 hp.1.1 i h₁ (by omega)
      · exact ir h.2 hp.2 i (by omega) h₂

/-- The sum of a tree is the sum over its index range. -/
theorem sum_range [Inhabited α] {t : Tree α} (f : Nat → α → Nat) {g : Nat → Nat} {lo hi : Nat}
    (h : t.fills lo hi = true) (hg : ∀ i, lo ≤ i → i < hi → g i = f i (t.get i)) :
    tot hi g = tot lo g + t.sum f := by
  induction t generalizing lo hi with
  | leaf => simp [fills_leaf] at h; subst h; rfl
  | node l k a r il ir =>
    simp only [fills_node, Bool.and_eq_true] at h
    have := fills_le h.1; have := fills_le h.2
    have h₁ := il h.1 fun i a b => by rw [hg i a (by omega), get_node, if_neg (by omega), if_pos b]
    have h₂ := ir h.2 fun i a b => by rw [hg i (by omega) b, get_node, if_neg (by omega), if_neg (by omega)]
    have h₃ := hg k (by omega) (by omega)
    rw [get_node, if_pos rfl] at h₃
    rw [h₂, tot, h₁, h₃, sum_node]; omega

end Tree

/-! ## Comparisons -/

namespace Tables

theorem cut_eq (k x j : Nat) : cut k x j = lane k x j := rfl

theorem isFill_sound {k c n H : Nat} (hk : 0 < k) (h : isFill k c n H = true) : H = fill k c n :=
  eq_fill hk (Nat.eq_of_beq_eq_true h)

theorem le_sound {k n m x y : Nat} (hk : 0 < k) (hn : n ≤ m) (h : le k n (fill k (2 ^ (k - 1)) m) x y = true) :
    ∀ j < n, lane k x j ≤ lane k y j := by
  have e : Nat.mod (fill k (2 ^ (k - 1)) m) (Nat.pow 2 (Nat.mul k n)) = fill k (2 ^ (k - 1)) n :=
    fill_mod hk (Nat.two_pow_pred_lt_two_pow hk) hn
  rw [le, e] at h
  exact lanesLe_sound hk h

theorem fits_sound {k n m x top : Nat} (hk : 0 < k) (hn : n ≤ m)
    (h : fits k n (fill k (2 ^ (k - 1)) m) x top = true) : x < 2 ^ (k * n) ∧ ∀ j < n, lane k x j ≤ lane k top j := by
  simp only [fits, Bool.and_eq_true, Nat.blt_eq] at h
  exact ⟨h.1, le_sound hk hn h.2⟩

theorem mem_sound {i : Nat} {l : List Nat} (h : mem i l = true) : i ∈ l := by
  obtain ⟨j, hj, e⟩ := List.any_eq_true.1 h
  exact Nat.eq_of_beq_eq_true e ▸ hj

/-! ## What the tables describe -/

variable (C : Tables)

/-- The graph that the links describe. -/
noncomputable def net : Net where
  n := C.shape.n
  m := C.shape.m
  u i := (C.link i).u
  v i := (C.link i).v
  w i := (C.link i).w

/-- Distances, read from the columns. -/
noncomputable def dist (h b : Nat) : Nat := lane C.shape.kd (C.row b).col h

noncomputable def gap : Nat → Nat → Nat := gapOf C.net C.dist C.shape.δ
noncomputable def gain : Nat → Nat → Nat := gainOf C.net C.dist C.shape.δ
noncomputable def dip (a : Nat) : Nat := (edgeOf C.net C.dist a + C.shape.κ) / C.shape.δ
noncomputable def cap (a : Nat) : Nat := (edgeOf C.net C.dist a + (C.shape.δ - 1)) / C.shape.δ

/-- Price of an edge. -/
noncomputable def price (i : Nat) : Rat := ((C.link i).q : Rat) / 2 ^ C.shape.t

/-- Price of the runs from `a` to `c`. -/
noncomputable def runs (a c : Nat) : Rat := (lane C.shape.kr (C.row a).run c : Rat) / 2 ^ C.shape.t

/-- Potential after a run that ended at `h` with slack `b`. -/
noncomputable def pot (h : Nat) (b : Int) : Rat := (lane C.shape.k (C.row h).x (b + C.shape.z).toNat : Rat) / 2 ^ C.shape.s

/-- What `sizesOk` says. -/
structure Sizes : Prop where
  rows : C.rows.fills 0 (C.shape.n + 2) = true
  links : C.links.fills 0 C.shape.m = true
  δ_pos : 0 < C.shape.δ
  kd_ge : 3 ≤ C.shape.kd
  kr_ge : C.shape.t + 3 ≤ C.shape.kr
  k_pos : 0 < C.shape.k
  Hd : C.Hd = fill C.shape.kd (2 ^ (C.shape.kd - 1)) (C.shape.n + 2)
  ones : C.ones = fill C.shape.kd 1 (C.shape.n + 2)
  Hr : C.Hr = fill C.shape.kr (2 ^ (C.shape.kr - 1)) (C.shape.n + 1)
  H : C.H = fill C.shape.k (2 ^ (C.shape.k - 1)) (C.shape.B + C.shape.G)
  unit : C.unit = fill C.shape.k 1 (C.shape.B + C.shape.G)
  room : (C.shape.n + 2) * (C.shape.n + 2) * 2 ^ (C.shape.s + C.shape.t + 1) < 2 ^ (C.shape.k - 1)

/-- The checks hold for all nodes. -/
structure Nodes : Prop where
  sizes : C.sizesOk = true
  links : C.linksOk = true
  node : ∀ a ≤ C.shape.n + 1, C.nodeOk a = true
  run : ∀ a ≤ C.shape.n + 1, C.runPart a = true
  gap : ∀ a ≤ C.shape.n + 1, C.gapPart a = true

variable {C}

theorem sizes_sound (h : C.sizesOk = true) : C.Sizes := by
  simp only [sizesOk, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩, h₅⟩, h₆⟩, h₇⟩, h₈⟩, h₉⟩, h₁₀⟩, h₁₁⟩ := h
  have hk : 0 < C.shape.k := by
    rcases Nat.eq_zero_or_pos C.shape.k with e | e
    · rw [e] at h₁₁
      have := Nat.two_pow_pos (C.shape.s + C.shape.t + 1)
      have : 0 < (C.shape.n + 2) * (C.shape.n + 2) * 2 ^ (C.shape.s + C.shape.t + 1) := by
        apply Nat.mul_pos (Nat.mul_pos (by omega) (by omega)) this
      exact absurd h₁₁ (Nat.not_lt.2 this)
    · exact e
  exact ⟨h₁, h₂, h₃, h₄, h₅, hk, isFill_sound (by omega) h₆, isFill_sound (by omega) h₇, isFill_sound (by omega) h₈,
    isFill_sound hk h₉, isFill_sound hk h₁₀, h₁₁⟩

/-- What `linksOk` says about link `i`. -/
structure LinkFacts (C : Tables) (i : Nat) : Prop where
  u_le : (C.link i).u ≤ C.shape.n + 1
  v_le : (C.link i).v ≤ C.shape.n + 1
  ends : (C.link i).u ≠ (C.link i).v
  w_pos : 0 < (C.link i).w
  w_lt : (C.link i).w < 2 ^ (C.shape.kd - 2)
  q_le : (C.link i).q ≤ 2 ^ C.shape.t
  at_u : i ∈ (C.row (C.link i).u).adj
  at_v : i ∈ (C.row (C.link i).v).adj

theorem links_sound (hs : C.Sizes) (h : C.linksOk = true) : ∀ i < C.shape.m, C.LinkFacts i := by
  intro i hi
  have := Tree.all_get hs.links h i (Nat.zero_le i) hi
  simp only [Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq, Bool.not_eq_true'] at this
  obtain ⟨⟨⟨⟨⟨⟨⟨h₁, h₂⟩, h₃⟩, h₄⟩, h₅⟩, h₆⟩, h₇⟩, h₈⟩ := this
  exact ⟨Nat.le_of_lt_succ h₁, Nat.le_of_lt_succ h₂, Nat.ne_of_beq_eq_false h₃, h₄, h₅, h₆, mem_sound h₇, mem_sound h₈⟩

theorem net_ok (hs : C.Sizes) (h : C.linksOk = true) : C.net.Ok := by
  have := links_sound hs h
  exact ⟨fun i hi => (this i hi).u_le, fun i hi => (this i hi).v_le, fun i hi => (this i hi).ends,
    fun i hi => (this i hi).w_pos⟩

end Tables
end LerProof
