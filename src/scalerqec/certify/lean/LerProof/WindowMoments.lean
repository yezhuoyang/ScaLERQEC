import LerProof.WindowShare
/-!
# The sum over all groups, by moments

For a group `g` of runs and gaps let `T` be the product of the path sums of its runs and `X` that of its gaps.  The window of
`WindowShare` has the floor `Σ_g min(T, X)`, and a minimum does not go with sums of products.  But for every `λ ≥ 0` with
`k λ ≤ k - 1`

    min(T, X) ≥ (k λ T - λ^k T^k / X^(k-1)) / (k - 1)                                                   (`moment`)

and both terms are products over the blocks of the group.  So two sums over all groups, `Σ T` and `Σ T^k / X^(k-1)`, give a
floor.  A sum of this kind is found layer by layer, from the end: `total_cons`.

The sum shall only have the groups with exactly `c` layers in runs.  For this a factor `Y` is put in for each layer in a run:
the sum is then a number whose digits to the base `Y` are the sums for each `c`, as long as the sum with `Y = 1` is less than
`Y` (`digit`).

* `sums_floor`: the floor and the mass of a window, from three such sums.
-/
namespace LerProof
open DecoderProof
namespace Paths

open Trellis (Arc)
open Cells (chance)

/-! ## Sums of numbers -/

/-- The sum of `f` over a list. -/
def nsum {α : Type} : List α → (α → Nat) → Nat
  | [], _ => 0
  | a :: l, f => f a + nsum l f

section
variable {α β : Type}

theorem nsum_append (l k : List α) (f : α → Nat) : nsum (l ++ k) f = nsum l f + nsum k f := by
  induction l with
  | nil => exact (Nat.zero_add _).symm
  | cons a l ih => rw [List.cons_append, nsum, nsum, ih, Nat.add_assoc]

theorem nsum_congr {l : List α} {f g : α → Nat} (h : ∀ a ∈ l, f a = g a) : nsum l f = nsum l g := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [nsum, nsum, h a List.mem_cons_self, ih fun b hb => h b (List.mem_cons_of_mem _ hb)]

theorem nsum_map (g : α → β) (l : List α) (f : β → Nat) : nsum (l.map g) f = nsum l fun a => f (g a) := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.map_cons, nsum, nsum, ih]

theorem nsum_flatMap (g : α → List β) (l : List α) (f : β → Nat) : nsum (l.flatMap g) f = nsum l fun a => nsum (g a) f := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.flatMap_cons, nsum_append, nsum, ih]

theorem nsum_mul (l : List α) (c : Nat) (f : α → Nat) : nsum l (fun a => c * f a) = c * nsum l f := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [nsum, nsum, ih, Nat.mul_add]

theorem nsum_add (l : List α) (f g : α → Nat) : nsum l (fun a => f a + g a) = nsum l f + nsum l g := by
  induction l with
  | nil => rfl
  | cons a l ih => simp only [nsum, ih]; omega

theorem nsum_le {l : List α} {f g : α → Nat} (h : ∀ a ∈ l, f a ≤ g a) : nsum l f ≤ nsum l g := by
  induction l with
  | nil => exact Nat.le_refl 0
  | cons a l ih => exact Nat.add_le_add (h a List.mem_cons_self) (ih fun b hb => h b (List.mem_cons_of_mem _ hb))

theorem nsum_zero (l : List α) : nsum l (fun _ => 0) = 0 := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [nsum, ih]

theorem nsum_filter (p : α → Bool) (l : List α) (f : α → Nat) : nsum (l.filter p) f = nsum l fun a => if p a then f a else 0 := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    by_cases h : p a
    · rw [List.filter_cons_of_pos h, nsum, nsum, ih, if_pos h]
    · rw [List.filter_cons_of_neg h, nsum, ih, if_neg h, Nat.zero_add]

theorem nsum_rat (l : List α) (f : α → Nat) : ((nsum l f : Nat) : Rat) = rsum l fun a => (f a : Rat) := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [nsum, rsum_cons, Rat.natCast_add, ih]

end

/-! ## Path sums as whole numbers -/

/-- The sum over the paths from `u` to `v` of the products of the numbers of their slots. -/
def ways (q : Nat → Nat) : List (List Arc) → Nat → Nat → Nat
  | [], u, v => if u = v then 1 else 0
  | A :: ls, u, v => nsum A fun a => if a.tail = u then q a.slot * ways q ls a.head v else 0

theorem ways_sum {x : Nat → Rat} {q : Nat → Nat} {i : Rat} (ls : List (List Arc)) (hq : ∀ r ∈ slots ls, x r = (q r : Rat) * i)
    (u v : Nat) : rsum (paths ls u v) (prodOf x) = (ways q ls u v : Rat) * i ^ ls.length := by
  induction ls generalizing u with
  | nil =>
    simp only [paths, ways]
    split
    · simp only [rsum_cons, rsum_nil, prodOf, List.length_nil, Rat.pow_zero]; grind
    · simp only [rsum_nil]; grind
  | cons A ls ih =>
    rw [paths, rsum_flatMap, ways, nsum_rat, ← rsum_mul_right]
    rw [slots_cons] at hq
    have ih := ih fun r hr => hq r (List.mem_append_right _ hr)
    refine rsum_congr fun a ha => ?_
    split
    · rw [rsum_map]
      show rsum _ (fun p => x a.slot * prodOf x p) = _
      rw [rsum_mul, ih, hq _ (List.mem_append_left _ (List.mem_map_of_mem ha)), List.length_cons, Rat.pow_succ, Rat.natCast_mul]; grind
    · rw [rsum_nil]; grind

theorem rat_pow_add (i : Rat) (a b : Nat) : i ^ (a + b) = i ^ a * i ^ b := by
  induction b with
  | zero => rw [Nat.add_zero, Rat.pow_zero, Rat.mul_one]
  | succ b ih => rw [← Nat.add_assoc, Rat.pow_succ, Rat.pow_succ, ih, Rat.mul_assoc]

theorem rat_mul_pow (a b : Rat) (n : Nat) : (a * b) ^ n = a ^ n * b ^ n := by
  induction n with
  | zero => rw [Rat.pow_zero, Rat.pow_zero, Rat.pow_zero, Rat.mul_one]
  | succ n ih => rw [Rat.pow_succ, Rat.pow_succ, Rat.pow_succ, ih]; grind

theorem ways_none {q : Nat → Nat} {ls : List (List Arc)} {u v : Nat} (h : paths ls u v = []) : ways q ls u v = 0 := by
  induction ls generalizing u with
  | nil => simp only [paths] at h; split at h <;> simp_all [ways]
  | cons A ls ih =>
    rw [paths, List.flatMap_eq_nil_iff] at h
    rw [ways, nsum_congr (g := fun _ => 0) fun a ha => ?_, nsum_zero]
    have := h a ha
    split
    · next e => rw [if_pos e, List.map_eq_nil_iff] at this; rw [ih this, Nat.mul_zero]
    · rfl

/-! ## The groups -/

/-- A layer: the nodes at its end, and its arcs. -/
abbrev Layer := List Nat × List Arc

/-- The arcs of some layers. -/
abbrev arcsOf (Ls : List Layer) : List (List Arc) := Ls.map (·.2)

/-- For each node at the end of each of the layers, the groups from there on that begin with a run or a gap. -/
abbrev Table := List (List (Nat × (Bool → List (List Block))))

/-- All ways to begin with a block of the kind `m` that ends at one of the nodes of the table. -/
def extend (m : Bool) : Nat → Table → List (List Block)
  | _, [] => []
  | t, T :: Ts => (T.flatMap fun e => (e.2 (!m)).map ((m, t, e.1) :: ·)) ++ extend m (t + 1) Ts

mutual
/-- The groups through all layers from the node `u` to `fin`, that begin with a block of the kind `m`. -/
def groups (fin : Nat) : List Layer → Nat → Bool → List (List Block)
  | [], u, _ => if u = fin then [[]] else []
  | L :: Ls, _, m => extend m 1 ((L.1.map fun v => (v, groups fin Ls v)) :: table fin Ls)
def table (fin : Nat) : List Layer → Table
  | [] => []
  | L :: Ls => (L.1.map fun v => (v, groups fin Ls v)) :: table fin Ls
end

theorem groups_cons (fin : Nat) (L : Layer) (Ls : List Layer) (u : Nat) (m : Bool) :
    groups fin (L :: Ls) u m = extend m 1 (table fin (L :: Ls)) := by rw [groups, table]

theorem mem_extend {m : Bool} {t : Nat} {T : Table} {g : List Block} :
    g ∈ extend m t T ↔ ∃ s N, T[s]? = some N ∧ ∃ e ∈ N, ∃ g' ∈ e.2 (!m), g = (m, t + s, e.1) :: g' := by
  induction T generalizing t with
  | nil => simp [extend]
  | cons N T ih =>
    simp only [extend, List.mem_append, List.mem_flatMap, List.mem_map, ih]
    constructor
    · rintro (⟨e, he, g', hg, rfl⟩ | ⟨s, N', hs, e, he, g', hg, rfl⟩)
      · exact ⟨0, N, rfl, e, he, g', hg, rfl⟩
      · exact ⟨s + 1, N', by simpa using hs, e, he, g', hg, by rw [show t + 1 + s = t + (s + 1) by omega]⟩
    · rintro ⟨s, N', hs, e, he, g', hg, rfl⟩
      cases s with
      | zero => obtain rfl : N = N' := by simpa using hs
                exact .inl ⟨e, he, g', hg, rfl⟩
      | succ s => exact .inr ⟨s, N', by simpa using hs, e, he, g', hg, by rw [show t + 1 + s = t + (s + 1) by omega]⟩

theorem table_get {fin : Nat} {Ls : List Layer} {s : Nat} {N : List (Nat × (Bool → List (List Block)))}
    (h : (table fin Ls)[s]? = some N) :
    s < Ls.length ∧ ∃ L, Ls[s]? = some L ∧ N = L.1.map fun v => (v, groups fin (Ls.drop (s + 1)) v) := by
  induction Ls generalizing s with
  | nil => rw [table] at h; simp at h
  | cons L Ls ih =>
    rw [table] at h
    cases s with
    | zero => exact ⟨Nat.succ_pos _, L, rfl, by simpa using h.symm⟩
    | succ s =>
      obtain ⟨lt, L', hL, e⟩ := ih (by simpa using h)
      exact ⟨Nat.succ_lt_succ lt, L', by simpa using hL, by simpa using e⟩

theorem mem_groups {fin : Nat} {Ls : List Layer} {u : Nat} {m : Bool} {g : List Block} (h : g ∈ groups fin Ls u m) :
    (Ls = [] ∧ u = fin ∧ g = []) ∨ ∃ s L v g', s < Ls.length ∧ Ls[s]? = some L ∧ v ∈ L.1 ∧
      g' ∈ groups fin (Ls.drop (s + 1)) v (!m) ∧ g = (m, s + 1, v) :: g' := by
  cases Ls with
  | nil => rw [groups] at h; split at h <;> simp_all
  | cons L Ls =>
    rw [groups_cons] at h
    obtain ⟨s, N, hs, e, he, g', hg, rfl⟩ := mem_extend.1 h
    obtain ⟨lt, L', hL, rfl⟩ := table_get hs
    obtain ⟨v, hv, rfl⟩ := List.mem_map.1 he
    exact .inr ⟨s, L', v, g', lt, hL, hv, hg, by rw [Nat.add_comm]⟩

theorem groups_good {fin : Nat} {Ls : List Layer} {u : Nat} {m : Bool} {g : List Block} (h : g ∈ groups fin Ls u m) :
    Good fin m g (arcsOf Ls) u := by
  induction g generalizing Ls u m with
  | nil =>
    rcases mem_groups h with ⟨rfl, rfl, _⟩ | ⟨_, _, _, _, _, _, _, _, e⟩
    · exact ⟨rfl, rfl⟩
    · cases e
  | cons B g ih =>
    rcases mem_groups h with ⟨_, _, e⟩ | ⟨s, L, v, g', lt, _, _, hg, e⟩
    · cases e
    · obtain ⟨rfl, rfl⟩ := List.cons.inj e
      refine ⟨rfl, Nat.succ_pos s, by rw [List.length_map]; exact lt, ?_⟩
      have := ih hg
      rwa [arcsOf, List.map_drop] at this

theorem groups_nodup {fin : Nat} {Ls : List Layer} (nodes : ∀ L ∈ Ls, L.1.Nodup) (u : Nat) (m : Bool) :
    (groups fin Ls u m).Nodup := by
  have ext (T : Table) (keys : ∀ N ∈ T, N.Pairwise fun e e' => e.1 ≠ e'.1) (each : ∀ N ∈ T, ∀ e ∈ N, ∀ m, (e.2 m).Nodup) (t : Nat)
      (m : Bool) : (extend m t T).Nodup := by
    induction T generalizing t with
    | nil => simp [extend]
    | cons N T ih =>
      refine List.pairwise_append.2 ⟨List.pairwise_flatMap.2 ⟨fun e he => List.pairwise_map.2
        ((each N List.mem_cons_self e he _).imp fun ne e => ne (List.cons.inj e).2),
        (keys N List.mem_cons_self).imp fun ne x hx y hy e => ne ?_⟩,
        ih (fun N' h => keys N' (List.mem_cons_of_mem _ h)) (fun N' h => each N' (List.mem_cons_of_mem _ h)) (t + 1), fun x hx y hy e => ?_⟩
      · obtain ⟨_, _, rfl⟩ := List.mem_map.1 hx
        obtain ⟨_, _, rfl⟩ := List.mem_map.1 hy
        exact (Prod.mk.inj (Prod.mk.inj (List.cons.inj e).1).2).2
      · obtain ⟨_, _, hx⟩ := List.mem_flatMap.1 hx
        obtain ⟨_, _, rfl⟩ := List.mem_map.1 hx
        obtain ⟨s, _, _, _, _, _, _, rfl⟩ := mem_extend.1 hy
        have := (Prod.mk.inj (Prod.mk.inj (List.cons.inj e).1).2).1
        omega
  suffices all : ∀ k u m, (groups fin (Ls.drop k) u m).Nodup from all 0 u m
  clear u m
  induction Ls with
  | nil => intro k u m; rw [List.drop_nil, groups]; split <;> simp
  | cons L Ls ih =>
    obtain ⟨_, nodes'⟩ := List.forall_mem_cons.1 nodes
    intro k u m
    cases k with
    | succ k => exact ih nodes' k u m
    | zero =>
      rw [List.drop_zero, groups_cons]
      refine ext _ (fun N hN => ?_) (fun N hN e he m => ?_) _ _
      · obtain ⟨s, hs⟩ := List.getElem?_of_mem hN
        obtain ⟨_, L', hL, rfl⟩ := table_get hs
        exact List.pairwise_map.2 (nodes L' (List.mem_of_getElem? hL))
      · obtain ⟨s, hs⟩ := List.getElem?_of_mem hN
        obtain ⟨_, L', _, rfl⟩ := table_get hs
        obtain ⟨v, _, rfl⟩ := List.mem_map.1 he
        exact ih nodes' s v m

/-- The groups from a node on. -/
def all (fin : Nat) (Ls : List Layer) (u : Nat) : List (List Block) := groups fin Ls u true ++ groups fin Ls u false

theorem all_good {fin : Nat} {Ls : List Layer} {u : Nat} {g : List Block} (h : g ∈ all fin Ls u) :
    ∃ m, Good fin m g (arcsOf Ls) u :=
  (List.mem_append.1 h).elim (fun h => ⟨_, groups_good h⟩) (fun h => ⟨_, groups_good h⟩)

theorem all_nodup {fin : Nat} {Ls : List Layer} (nodes : ∀ L ∈ Ls, L.1.Nodup) (ne : Ls ≠ []) (u : Nat) : (all fin Ls u).Nodup := by
  refine List.pairwise_append.2 ⟨groups_nodup nodes u _, groups_nodup nodes u _, fun x hx y hy e => ?_⟩
  subst e
  rcases mem_groups hx with ⟨e, _⟩ | ⟨_, _, _, _, _, _, _, _, rfl⟩
  · exact ne e
  · rcases mem_groups hy with ⟨e, _⟩ | ⟨_, _, _, _, _, _, _, _, e⟩
    · exact ne e
    · cases e

/-- Runs become gaps, and gaps become runs. -/
def flipped (g : List Block) : List Block := g.map fun B => (!B.1, B.2)

theorem groups_flip (fin : Nat) (Ls : List Layer) (u : Nat) (m : Bool) :
    (groups fin Ls u m).map flipped = groups fin Ls u (!m) := by
  suffices all : ∀ k u m, (groups fin (Ls.drop k) u m).map flipped = groups fin (Ls.drop k) u (!m) from all 0 u m
  clear u m
  have ext (m : Bool) (T : Table) (each : ∀ N ∈ T, ∀ e ∈ N, ∀ m, (e.2 m).map flipped = e.2 (!m)) (t : Nat) :
      (extend m t T).map flipped = extend (!m) t T := by
    induction T generalizing t with
    | nil => rfl
    | cons N T ih =>
      rw [extend, extend, List.map_append, ih (fun N' h => each N' (List.mem_cons_of_mem _ h)), List.map_flatMap]
      congr 1
      rw [List.flatMap_def, List.flatMap_def]
      refine congrArg _ (List.map_congr_left fun e he => ?_)
      rw [← each N List.mem_cons_self e he (!m), List.map_map, List.map_map]
      exact List.map_congr_left fun _ _ => rfl
  induction Ls with
  | nil => intro k u m; rw [List.drop_nil, groups, groups]; split <;> rfl
  | cons L Ls ih =>
    intro k u m
    cases k with
    | succ k => exact ih k u m
    | zero =>
      rw [List.drop_zero, groups_cons, groups_cons]
      refine ext m _ (fun N hN e he m => ?_) 1
      obtain ⟨s, hs⟩ := List.getElem?_of_mem hN
      obtain ⟨_, L', _, rfl⟩ := table_get hs
      obtain ⟨v, _, rfl⟩ := List.mem_map.1 he
      exact ih s v m

/-! ## Sums over the groups -/

section
variable (q : Nat → Nat)

/-- The product of the weights of the blocks: `w m t x` for a block of the kind `m` with `t` layers and the path sum `x`. -/
def wt (w : Bool → Nat → Nat → Nat) : List Block → List (List Arc) → Nat → Nat
  | [], _, _ => 1
  | (m, t, v) :: g, ls, u => w m t (ways q (ls.take t) u v) * wt w g (ls.drop t) v

/-- The nodes behind: each with the number of layers up to it. -/
def spots : List Layer → List (Nat × Nat)
  | [] => []
  | L :: Ls => L.1.map (fun v => (1, v)) ++ (spots Ls).map fun p => (p.1 + 1, p.2)

/-- The sum over the groups that begin with a block of the kind `m`. -/
def total (fin : Nat) (w : Bool → Nat → Nat → Nat) (Ls : List Layer) (u : Nat) (m : Bool) : Nat :=
  nsum (groups fin Ls u m) fun g => wt q w g (arcsOf Ls) u

theorem extend_sum (fin : Nat) (m : Bool) (Ls : List Layer) (k : Nat) (f : List Block → Nat) :
    nsum (extend m (k + 1) (table fin Ls)) f
      = nsum (spots Ls) fun p => nsum (groups fin (Ls.drop p.1) p.2 (!m)) fun g => f ((m, k + p.1, p.2) :: g) := by
  induction Ls generalizing k with
  | nil => rw [table]; rfl
  | cons L Ls ih =>
    rw [table, extend, nsum_append, ih, spots, nsum_append, nsum_flatMap, nsum_map, nsum_map, nsum_map]
    congr 1
    · exact nsum_congr fun v _ => nsum_map _ _ _
    · exact nsum_congr fun p _ => by
        show _ = nsum (groups fin (Ls.drop p.1) p.2 (!m)) _
        rw [show k + 1 + p.1 = k + (p.1 + 1) by omega]

/-- **The sum, layer by layer.** -/
theorem total_cons (fin : Nat) (w : Bool → Nat → Nat → Nat) (L : Layer) (Ls : List Layer) (u : Nat) (m : Bool) :
    total q fin w (L :: Ls) u m = nsum (spots (L :: Ls)) fun p =>
      w m p.1 (ways q ((arcsOf (L :: Ls)).take p.1) u p.2) * total q fin w ((L :: Ls).drop p.1) p.2 (!m) := by
  rw [total, groups_cons, show (1 : Nat) = 0 + 1 from rfl, extend_sum]
  refine nsum_congr fun p _ => ?_
  rw [total, ← nsum_mul]
  exact nsum_congr fun g _ => by rw [Nat.zero_add, wt, arcsOf, arcsOf, List.map_drop]

theorem total_nil (fin : Nat) (w : Bool → Nat → Nat → Nat) (u : Nat) (m : Bool) :
    total q fin w [] u m = if u = fin then 1 else 0 := by
  rw [total, groups]; split <;> rfl

/-- A factor for each layer in a run. -/
def marks (Y : Nat) (w : Bool → Nat → Nat → Nat) (m : Bool) (t x : Nat) : Nat := if m then w m t x * Y ^ t else w m t x

theorem wt_marks (Y : Nat) (w : Bool → Nat → Nat → Nat) (g : List Block) (ls : List (List Arc)) (u : Nat) :
    wt q (marks Y w) g ls u = wt q w g ls u * Y ^ size true g := by
  induction g generalizing ls u with
  | nil => rfl
  | cons B g ih =>
    obtain ⟨m, t, v⟩ := B
    rw [wt, wt, ih, size]
    cases m
    · rw [marks, if_neg Bool.false_ne_true, if_neg Bool.false_ne_true, Nat.zero_add, Nat.mul_assoc]
    · rw [marks, if_pos rfl, if_pos rfl, Nat.pow_add]; ac_rfl

end

/-- A digit to the base `Y`: the sum of the numbers with the exponent `c`. -/
theorem digit {α : Type} (l : List α) (f e : α → Nat) {Y : Nat} (small : nsum l f < Y) (c : Nat) :
    nsum l (fun a => f a * Y ^ e a) / Y ^ c % Y = nsum l fun a => if e a = c then f a else 0 := by
  have pos : 0 < Y := Nat.lt_of_le_of_lt (Nat.zero_le _) small
  have parts : ∃ A H, nsum l (fun a => f a * Y ^ e a) = A + Y ^ c * ((nsum l fun a => if e a = c then f a else 0) + Y * H) ∧
      A * Y ≤ (nsum l fun a => if e a = c then 0 else f a) * Y ^ c := by
    clear small
    induction l with
    | nil => exact ⟨0, 0, by simp [nsum], by simp [nsum]⟩
    | cons a l ih =>
      obtain ⟨A, H, e₁, le⟩ := ih
      simp only [nsum, e₁]
      rcases Nat.lt_trichotomy (e a) c with lt | rfl | lt
      · refine ⟨f a * Y ^ e a + A, H, ?_, ?_⟩
        · rw [if_neg (Nat.ne_of_lt lt), Nat.zero_add, Nat.add_assoc]
        · rw [if_neg (Nat.ne_of_lt lt), Nat.add_mul, Nat.add_mul]
          refine Nat.add_le_add ?_ le
          rw [Nat.mul_assoc, ← Nat.pow_succ]
          exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_right pos lt)
      · refine ⟨A, H, ?_, ?_⟩
        · rw [if_pos rfl]; simp only [Nat.mul_add]; rw [Nat.mul_comm (f a)]; omega
        · rw [if_pos rfl, Nat.zero_add]; exact le
      · refine ⟨A, f a * Y ^ (e a - c - 1) + H, ?_, ?_⟩
        · rw [if_neg (Nat.ne_of_gt lt), Nat.zero_add]
          have : f a * Y ^ e a = Y ^ c * (Y * (f a * Y ^ (e a - c - 1))) := by
            conv => lhs; rw [show e a = c + ((e a - c - 1) + 1) by omega, Nat.pow_add, Nat.pow_succ]
            ac_rfl
          rw [this]; simp only [Nat.mul_add]; omega
        · rw [if_neg (Nat.ne_of_gt lt), Nat.add_mul]; exact Nat.le_trans le (Nat.le_add_left _ _)
  obtain ⟨A, H, e₁, le⟩ := parts
  have split : (nsum l fun a => if e a = c then f a else 0) + (nsum l fun a => if e a = c then 0 else f a) = nsum l f := by
    rw [← nsum_add]; exact nsum_congr fun a _ => by split <;> simp
  have hA : A < Y ^ c := by
    refine Nat.lt_of_mul_lt_mul_right (a := Y) (Nat.lt_of_le_of_lt le ?_)
    rw [Nat.mul_comm]
    exact Nat.mul_lt_mul_of_pos_left (by omega) (Nat.pow_pos pos)
  rw [e₁, Nat.add_mul_div_left _ _ (Nat.pow_pos pos), Nat.div_eq_of_lt hA, Nat.zero_add, Nat.add_mul_mod_self_left,
    Nat.mod_eq_of_lt (by omega)]

/-! ## The moments -/

/-- Runs have their path sum, and gaps only count if there is a path. -/
def once (m : Bool) (_ x : Nat) : Nat := if m then x else if x = 0 then 0 else 1

/-- Runs have the power `j + 1` of their path sum, and gaps at least the inverse of the power `j`, times `2 ^ (s t)`. -/
def moment (j s : Nat) (m : Bool) (t x : Nat) : Nat := if m then x ^ (j + 1) else if x = 0 then 0 else 2 ^ (s * t) / x ^ j + 1

/-- The product of the path sums of the blocks of one kind. -/
def side (b m : Bool) (_ x : Nat) : Nat := if m = b then x else 1

section
variable {q : Nat → Nat}

theorem tot_side {x : Nat → Rat} {i : Rat} {fin : Nat} {ls : List (List Arc)} (hq : ∀ r ∈ slots ls, x r = (q r : Rat) * i) (b : Bool)
    {m : Bool} {g : List Block} {u : Nat} (good : Good fin m g ls u) :
    tot x b g ls u = (wt q (side b) g ls u : Rat) * i ^ size b g := by
  induction g generalizing ls u m with
  | nil => simp only [tot, wt, size, Rat.pow_zero]; grind
  | cons B g ih =>
    obtain ⟨m', t, v⟩ := B
    obtain ⟨_, _, le, rest⟩ := good
    have hq₂ : ∀ r ∈ slots (ls.drop t), x r = (q r : Rat) * i := fun r hr =>
      hq r (by rw [← slots_split ls t]; exact List.mem_append_right _ hr)
    have hq₁ : ∀ r ∈ slots (ls.take t), x r = (q r : Rat) * i := fun r hr =>
      hq r (by rw [← slots_split ls t]; exact List.mem_append_left _ hr)
    simp only [tot, wt, size, ih hq₂ rest, side]
    split
    · rw [ways_sum _ hq₁, List.length_take, Nat.min_eq_left le, Rat.natCast_mul, rat_pow_add]; grind
    · rw [Nat.one_mul, Nat.zero_add, Rat.one_mul]

/-- All blocks of the group have a path. -/
theorem live {fin : Nat} {ls : List (List Arc)} {m : Bool} {g : List Block} {u : Nat} (good : Good fin m g ls u)
    (h : wt q once g ls u ≠ 0) :
    wt q once g ls u = wt q (side true) g ls u ∧ 0 < wt q (side false) g ls u ∧ ∀ b, pick b g ls u ≠ [] := by
  induction g generalizing ls u m with
  | nil => exact ⟨rfl, Nat.one_pos, fun b => by simp [pick]⟩
  | cons B g ih =>
    obtain ⟨m', t, v⟩ := B
    obtain ⟨_, _, _, rest⟩ := good
    rw [wt] at h
    obtain ⟨h₁, h₂⟩ := Nat.mul_ne_zero_iff.1 h
    obtain ⟨e, pos, some⟩ := ih rest h₂
    have x₀ : ways q (ls.take t) u v ≠ 0 := by
      intro z; rw [z] at h₁; cases m' <;> exact h₁ rfl
    have path : paths (ls.take t) u v ≠ [] := fun e => x₀ (ways_none e)
    refine ⟨?_, ?_, fun b => ?_⟩
    · rw [wt, wt, e]; congr 1
      cases m'
      · show (if _ then _ else if _ then _ else _) = _; rw [if_neg Bool.false_ne_true, if_neg x₀]; rfl
      · rfl
    · rw [wt]; refine Nat.mul_pos ?_ pos
      cases m'
      · exact Nat.pos_of_ne_zero x₀
      · exact Nat.one_pos
    · simp only [pick]
      split
      · obtain ⟨p, hp⟩ := List.exists_mem_of_ne_nil _ path
        obtain ⟨A, hA⟩ := List.exists_mem_of_ne_nil _ (some b)
        exact List.ne_nil_of_mem (List.mem_flatMap.2 ⟨p, hp, List.mem_map.2 ⟨A, hA, rfl⟩⟩)
      · exact some b

/-- The gaps alone are at most what the exchanged group has. -/
theorem side_le {fin : Nat} {ls : List (List Arc)} {m : Bool} {g : List Block} {u : Nat} (good : Good fin m g ls u)
    (h : wt q once g ls u ≠ 0) : wt q (side false) g ls u ≤ wt q (fun m t x => once (!m) t x) g ls u := by
  induction g generalizing ls u m with
  | nil => exact Nat.le_refl 1
  | cons B g ih =>
    obtain ⟨m', t, v⟩ := B
    obtain ⟨_, _, _, rest⟩ := good
    rw [wt] at h
    obtain ⟨h₁, h₂⟩ := Nat.mul_ne_zero_iff.1 h
    refine Nat.mul_le_mul ?_ (ih rest h₂)
    have x₀ : ways q (ls.take t) u v ≠ 0 := by
      intro z; rw [z] at h₁; cases m' <;> exact h₁ rfl
    cases m'
    · exact Nat.le_refl _
    · show 1 ≤ (if false = true then _ else if _ then 0 else 1)
      rw [if_neg Bool.false_ne_true, if_neg x₀]; exact Nat.le_refl 1

/-- The weight of the second sum is large enough. -/
theorem moment_ge (j s : Nat) {fin : Nat} {ls : List (List Arc)} {m : Bool} {g : List Block} {u : Nat} (good : Good fin m g ls u)
    (h : wt q once g ls u ≠ 0) :
    wt q (side true) g ls u ^ (j + 1) * 2 ^ (s * size false g) ≤ wt q (moment j s) g ls u * wt q (side false) g ls u ^ j := by
  induction g generalizing ls u m with
  | nil => simp [wt, size]
  | cons B g ih =>
    obtain ⟨m', t, v⟩ := B
    obtain ⟨_, _, _, rest⟩ := good
    simp only [wt] at h ⊢
    obtain ⟨h₁, h₂⟩ := Nat.mul_ne_zero_iff.1 h
    have ih := ih rest h₂
    generalize ways q (ls.take t) u v = x at *
    generalize wt q (side true) g (ls.drop t) v = A at *
    generalize wt q (side false) g (ls.drop t) v = B at *
    generalize wt q (moment j s) g (ls.drop t) v = K at *
    have x₀ : x ≠ 0 := by intro z; rw [z] at h₁; cases m' <;> exact h₁ rfl
    cases m'
    · show (1 * A) ^ (j + 1) * 2 ^ (s * (t + size false g)) ≤ (if x = 0 then 0 else 2 ^ (s * t) / x ^ j + 1) * K * (x * B) ^ j
      rw [if_neg x₀, Nat.one_mul, Nat.mul_add, Nat.pow_add 2, Nat.mul_pow]
      have big : 2 ^ (s * t) ≤ (2 ^ (s * t) / x ^ j + 1) * x ^ j :=
        Nat.le_of_lt (by rw [Nat.mul_comm _ (x ^ j)]; exact Nat.lt_mul_div_succ _ (Nat.pow_pos (Nat.pos_of_ne_zero x₀)))
      have := Nat.mul_le_mul big ih
      calc _ = 2 ^ (s * t) * (A ^ (j + 1) * 2 ^ (s * size false g)) := by ac_rfl
        _ ≤ _ := this
        _ = _ := by ac_rfl
    · show (x * A) ^ (j + 1) * 2 ^ (s * (0 + size false g)) ≤ x ^ (j + 1) * K * (1 * B) ^ j
      rw [Nat.zero_add, Nat.one_mul, Nat.mul_pow, Nat.mul_assoc, Nat.mul_assoc]
      exact Nat.mul_le_mul_left _ ih

theorem wt_flip (w w' : Bool → Nat → Nat → Nat) (h : ∀ m t x, w m t x = w' (!m) t x) (g : List Block) (ls : List (List Arc))
    (u : Nat) : wt q w g ls u = wt q w' (flipped g) ls u := by
  induction g generalizing ls u with
  | nil => rfl
  | cons B g ih => obtain ⟨m, t, v⟩ := B; rw [wt, h, ih]; rfl

theorem size_flip (b : Bool) (g : List Block) : size b (flipped g) = size (!b) g := by
  induction g with
  | nil => rfl
  | cons B g ih =>
    obtain ⟨m, t, v⟩ := B
    show (if (!m) = b then t else 0) + size b (flipped g) = (if m = !b then t else 0) + _
    rw [ih]; cases m <;> cases b <;> rfl

end

/-- The inequality of Bernoulli for two numbers. -/
theorem bernoulli {x y : Rat} (hx : 0 ≤ x) (hy : 0 ≤ y) (j : Nat) :
    ((j + 1 : Nat) : Rat) * (y * x ^ j) ≤ y ^ (j + 1) + (j : Rat) * x ^ (j + 1) := by
  induction j with
  | zero => simp only [Rat.pow_zero, Rat.pow_succ]; rw [show ((0 : Nat) : Rat) = 0 from rfl, show ((0 + 1 : Nat) : Rat) = 1 from rfl]; grind
  | succ j ih =>
    have h₁ := Rat.mul_le_mul_of_nonneg_right ih hy
    have h₂ : 0 ≤ ((j + 1 : Nat) : Rat) * (x ^ j * ((y - x) * (y - x))) :=
      Rat.mul_nonneg (by exact_mod_cast Nat.zero_le _) (Rat.mul_nonneg (Rat.pow_nonneg hx) (by
        rcases Rat.le_total (a := x) (b := y) with h | h
        · exact Rat.mul_nonneg (by grind) (by grind)
        · have := Rat.mul_nonneg (show 0 ≤ x - y by grind) (show 0 ≤ x - y by grind); grind))
    simp only [Rat.pow_succ, Rat.natCast_add] at *
    rw [show ((1 : Nat) : Rat) = 1 from rfl] at *
    generalize x ^ j = X at *
    generalize y ^ j = Z at *
    grind

/-! ## The floor of a window from sums -/

/-- The sum of the weights of the groups with `c` layers in runs. -/
def part (q : Nat → Nat) (fin : Nat) (w : Bool → Nat → Nat → Nat) (Ls : List Layer) (u c : Nat) : Nat :=
  nsum (all fin Ls u) fun g => if size true g = c then wt q w g (arcsOf Ls) u else 0

/-- The numbers of `part` are digits. -/
theorem part_digit (q : Nat → Nat) (fin : Nat) (w : Bool → Nat → Nat → Nat) (Ls : List Layer) (u c : Nat) {Y : Nat}
    (small : total q fin w Ls u true + total q fin w Ls u false < Y) :
    (total q fin (marks Y w) Ls u true + total q fin (marks Y w) Ls u false) / Y ^ c % Y = part q fin w Ls u c := by
  rw [part, ← digit (all fin Ls u) (fun g => wt q w g (arcsOf Ls) u) (size true) (Y := Y) (by rw [all, nsum_append]; exact small) c]
  congr 2
  rw [all, nsum_append, total, total]
  congr 1 <;> exact nsum_congr fun g _ => wt_marks q Y w g _ u

/-- The sums with the runs and the gaps exchanged. -/
theorem part_flip (q : Nat → Nat) (fin : Nat) (Ls : List Layer) (u c : Nat) :
    (nsum (all fin Ls u) fun g => if size false g = c then wt q once (flipped g) (arcsOf Ls) u else 0) = part q fin once Ls u c := by
  have : (nsum (all fin Ls u) fun g => if size false g = c then wt q once (flipped g) (arcsOf Ls) u else 0)
      = nsum ((all fin Ls u).map flipped) fun g => if size true g = c then wt q once g (arcsOf Ls) u else 0 := by
    rw [nsum_map]; exact nsum_congr fun g _ => by rw [size_flip]; rfl
  rw [this, all, List.map_append, groups_flip, groups_flip, nsum_append, part, all, nsum_append, Nat.add_comm]; rfl

section
variable {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} {fin : Nat} {Γ : List Nat}
  {name : Nat → Nat} {quiet : Nat → List Nat} {cell : Nat → Nat → List Nat}

/-- **The floor of a window from sums over all groups.**  The numbers `J` and `K` are the sums `Σ T` and `Σ T^(j+1) / X^j` over the
groups with `c` layers in runs, up to factors; `l` can be chosen, and `Q` is the probability that nothing is seen of the
operations of the window, at least. -/
theorem sums_floor (h : Draws E π) {S : Draw → Nat} {Bad : Nat → Prop} (pair : ∀ v, 1 ≤ ind (Bad v) + ind (Bad (v ^^^ 1)))
    (distinct : Γ.Nodup) {Ls : List Layer} (ne : Ls ≠ []) (nodes : ∀ L ∈ Ls, L.1.Nodup) (inc : Inc (arcsOf Ls))
    (right : Right S Γ (slots (arcsOf Ls)) name quiet cell) {pot : Nat → Nat} {start : Nat}
    (arcs : ∀ A ∈ arcsOf Ls, ∀ a ∈ A, name a.slot = pot a.tail ^^^ pot a.head) (ends : pot start ^^^ pot fin = 1)
    (free : ∀ p ∈ paths (arcsOf Ls) start fin, Free Γ cell p)
    {q : Nat → Nat} {i D : Rat} (i₀ : 0 ≤ i) (Di : D * i = 1) (hq : ∀ r ∈ slots (arcsOf Ls), rateOf π Γ cell r = (q r : Rat) * i)
    {c c' : Nat} (split : c + c' = Ls.length) (half : c ≠ c') {Q : Rat} (Q₀ : 0 ≤ Q) (hQ : Q ≤ chance π quiet Γ)
    {j s : Nat} (hj : 1 ≤ j) {l : Rat} (l₀ : 0 ≤ l) (hl : ((j + 1 : Nat) : Rat) * l ≤ (j : Rat) * i ^ c) {e : Rat}
    (he : e * ((2 ^ (s * c') : Nat) : Rat) = 1) :
    ∃ L, Floor E (fun o => Bad (S o)) Γ L
      (Q * (j : Rat)⁻¹ * (((j + 1 : Nat) : Rat) * l * (part q fin once Ls start c : Rat)
        - l ^ (j + 1) * ((D ^ c') ^ j * e) * (part q fin (moment j s) Ls start c : Rat)))
      ((part q fin once Ls start c : Rat) * i ^ c + (part q fin once Ls start c' : Rat) * i ^ c') := by
  let 𝓖 := (all fin Ls start).filter fun g => decide (size true g = c ∧ wt q once g (arcsOf Ls) start ≠ 0)
  have mem {g : List Block} (hg : g ∈ 𝓖) : g ∈ all fin Ls start ∧ size true g = c ∧ wt q once g (arcsOf Ls) start ≠ 0 := by
    obtain ⟨h₁, h₂⟩ := List.mem_filter.1 hg
    exact ⟨h₁, of_decide_eq_true h₂⟩
  have other {g : List Block} (hg : g ∈ 𝓖) : size false g = c' := by
    obtain ⟨m, good⟩ := all_good (mem hg).1
    have := size_add good
    rw [(mem hg).2.1, List.length_map] at this; omega
  have cast₀ (a : Nat) : (0 : Rat) ≤ a := by exact_mod_cast Nat.zero_le a
  have j₀ : (0 : Rat) < j := by exact_mod_cast hj
  have ji : (j : Rat) * (j : Rat)⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
  have ji₀ : 0 ≤ (j : Rat)⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 j₀)
  have D₀ : 0 ≤ D := by
    rcases Rat.le_total (a := 0) (b := D) with h | h
    · exact h
    · have := Rat.mul_nonneg (show 0 ≤ -D by grind) i₀; grind
  have two₀ : (0 : Rat) < ((2 ^ (s * c') : Nat) : Rat) := by exact_mod_cast Nat.two_pow_pos _
  have e₀ : 0 ≤ e := by
    rcases Rat.le_total (a := 0) (b := e) with h | h
    · exact h
    · have := Rat.mul_nonneg (show 0 ≤ -e by grind) (Rat.le_of_lt two₀); grind
  have i_pos : 0 < i := by
    rcases Rat.le_total (a := i) (b := 0) with h | h
    · have : i = 0 := Rat.le_antisymm h i₀
      rw [this] at Di; grind
    · refine Rat.lt_of_le_of_ne h fun e => ?_
      rw [← e] at Di; grind
  have one_pow' (n : Nat) : (1 : Rat) ^ n = 1 := by
    induction n with
    | zero => rfl
    | succ n ih => rw [Rat.pow_succ, ih, Rat.mul_one]
  have Dn (n : Nat) : D ^ n * i ^ n = 1 := by
    induction n with
    | zero => rw [Rat.pow_zero, Rat.pow_zero, Rat.mul_one]
    | succ n ih => rw [Rat.pow_succ, Rat.pow_succ]; grind
  -- the floor of each group
  let φ (g : List Block) : Rat := Q * (j : Rat)⁻¹ * (((j + 1 : Nat) : Rat) * l * (wt q once g (arcsOf Ls) start : Rat)
    - l ^ (j + 1) * ((D ^ c') ^ j * e) * (wt q (moment j s) g (arcsOf Ls) start : Rat))
  have low : ∀ g ∈ 𝓖, ∀ b, φ g ≤ chance π quiet Γ * tot (rateOf π Γ cell) b g (arcsOf Ls) start := by
    intro g hg b
    obtain ⟨m, good⟩ := all_good (mem hg).1
    obtain ⟨eT, posX, _⟩ := live good (mem hg).2.2
    have big := moment_ge j s good (mem hg).2.2
    have hs := other hg
    have ht := (mem hg).2.1
    rw [hs] at big
    have tot₀ : 0 ≤ tot (rateOf π Γ cell) b g (arcsOf Ls) start := by
      rw [tot_side hq b good]; exact Rat.mul_nonneg (cast₀ _) (Rat.pow_nonneg i₀)
    refine Rat.le_trans ?_ (Rat.mul_le_mul_of_nonneg_right hQ tot₀)
    show Q * (j : Rat)⁻¹ * _ ≤ _
    rw [Rat.mul_assoc]
    refine Rat.mul_le_mul_of_nonneg_left ?_ Q₀
    rw [tot_side hq b good, eT]
    generalize wt q (moment j s) g (arcsOf Ls) start = K at *
    have key : ((j + 1 : Nat) : Rat) * l * (wt q (side true) g (arcsOf Ls) start : Rat) - l ^ (j + 1) * ((D ^ c') ^ j * e) * (K : Rat)
        ≤ (j : Rat) * ((wt q (side b) g (arcsOf Ls) start : Rat) * i ^ size b g) := by
      cases b with
      | true =>
        rw [ht]
        generalize wt q (side true) g (arcsOf Ls) start = T at *
        have K₀ : 0 ≤ l ^ (j + 1) * ((D ^ c') ^ j * e) * (K : Rat) :=
          Rat.mul_nonneg (Rat.mul_nonneg (Rat.pow_nonneg l₀) (Rat.mul_nonneg (Rat.pow_nonneg (Rat.pow_nonneg D₀)) e₀)) (cast₀ _)
        have := Rat.mul_le_mul_of_nonneg_right hl (cast₀ T)
        grind
      | false =>
        rw [hs]
        generalize wt q (side true) g (arcsOf Ls) start = T at *
        generalize wt q (side false) g (arcsOf Ls) start = X at *
        have X₀ : (0 : Rat) < X := by exact_mod_cast posX
        have x₀ : 0 < (X : Rat) * i ^ c' := Rat.mul_pos X₀ (Rat.pow_pos i_pos)
        have ber := bernoulli (Rat.le_of_lt x₀) (Rat.mul_nonneg l₀ (cast₀ T)) j
        refine Rat.le_of_mul_le_mul_right ?_ (Rat.pow_pos (n := j) x₀)
        have one : (D ^ c') ^ j * (i ^ c') ^ j = 1 := by rw [← rat_mul_pow, Dn, one_pow']
        have big' : (T : Rat) ^ (j + 1) * ((2 ^ (s * c') : Nat) : Rat) ≤ (K : Rat) * (X : Rat) ^ j := by
          rw [← Rat.natCast_pow, ← Rat.natCast_pow, ← Rat.natCast_mul, ← Rat.natCast_mul]
          exact Rat.natCast_le_natCast.2 big
        have step := Rat.mul_le_mul_of_nonneg_left big' (Rat.mul_nonneg (Rat.pow_nonneg (n := j + 1) l₀) e₀)
        rw [rat_mul_pow (X : Rat)] at ber ⊢
        rw [rat_mul_pow (l : Rat)] at ber
        rw [Rat.pow_succ ((X : Rat) * i ^ c'), rat_mul_pow (X : Rat)] at ber
        generalize ((2 ^ (s * c') : Nat) : Rat) = P at *
        generalize l ^ (j + 1) = ll at *
        generalize (T : Rat) ^ (j + 1) = TT at *
        generalize (X : Rat) ^ j = XX at *
        generalize (i ^ c') ^ j = ii at *
        generalize (D ^ c') ^ j = DD at *
        generalize i ^ c' = ic at *
        have e₁ : ll * e * (TT * P) = ll * TT := by grind
        have e₂ : ll * (DD * e) * K * (XX * ii) = ll * e * (K * XX) := by grind
        have e₃ : ((j + 1 : Nat) : Rat) * l * T * (XX * ii) - ll * (DD * e) * K * (XX * ii)
            ≤ (j : Rat) * ((X : Rat) * ic) * (XX * ii) := by rw [e₂]; grind
        grind
    have := Rat.mul_le_mul_of_nonneg_left key ji₀
    rwa [← Rat.mul_assoc (j : Rat)⁻¹ (j : Rat), Rat.mul_comm (j : Rat)⁻¹ (j : Rat), ji, Rat.one_mul] at this
  have cut (F : List Block → Nat) : rsum 𝓖 (fun g => (F g : Rat))
      = ((nsum (all fin Ls start) fun g => if decide (size true g = c ∧ wt q once g (arcsOf Ls) start ≠ 0) then F g else 0 : Nat) : Rat) := by
    rw [← nsum_rat, nsum_filter]
  have sumJ : rsum 𝓖 (fun g => (wt q once g (arcsOf Ls) start : Rat)) = (part q fin once Ls start c : Rat) := by
    rw [cut, part]; congr 1
    refine nsum_congr fun g _ => ?_
    by_cases z : wt q once g (arcsOf Ls) start = 0 <;> simp [z]
  have sumK : rsum 𝓖 (fun g => (wt q (moment j s) g (arcsOf Ls) start : Rat)) ≤ (part q fin (moment j s) Ls start c : Rat) := by
    rw [cut, part]
    refine Rat.natCast_le_natCast.2 (nsum_le fun g _ => ?_)
    by_cases z : size true g = c <;> by_cases z' : wt q once g (arcsOf Ls) start = 0 <;> simp [z, z']
  have sumX : rsum 𝓖 (fun g => (wt q (side false) g (arcsOf Ls) start : Rat)) ≤ (part q fin once Ls start c' : Rat) := by
    rw [cut, ← part_flip]
    refine Rat.natCast_le_natCast.2 (nsum_le fun g hg => ?_)
    obtain ⟨m, good⟩ := all_good hg
    have len := size_add good
    rw [List.length_map] at len
    split
    · next hd =>
      obtain ⟨hc, z⟩ := of_decide_eq_true hd
      rw [if_pos (by omega), ← wt_flip (fun m t x => once (!m) t x) once fun _ _ _ => rfl]
      exact side_le good z
    · exact Nat.zero_le _
  have most : (rsum 𝓖 fun g => tot (rateOf π Γ cell) true g (arcsOf Ls) start + tot (rateOf π Γ cell) false g (arcsOf Ls) start)
      ≤ (part q fin once Ls start c : Rat) * i ^ c + (part q fin once Ls start c' : Rat) * i ^ c' := by
    rw [rsum_add]
    have add {a b a' b' : Rat} (h : a ≤ a') (h' : b ≤ b') : a + b ≤ a' + b' := by grind
    have same {a b : Rat} (h : a = b) : a ≤ b := by grind
    refine add ?_ ?_
    · rw [← sumJ, ← rsum_mul_right]
      refine same (rsum_congr fun g hg => ?_)
      obtain ⟨m, good⟩ := all_good (mem hg).1
      rw [tot_side hq true good, (live good (mem hg).2.2).1, (mem hg).2.1]
    · refine Rat.le_trans (same ?_) (Rat.mul_le_mul_of_nonneg_right sumX (Rat.pow_nonneg i₀))
      rw [← rsum_mul_right]
      refine rsum_congr fun g hg => ?_
      obtain ⟨m, good⟩ := all_good (mem hg).1
      rw [tot_side hq false good, other hg]
  obtain ⟨L, F⟩ := window h pair distinct inc right arcs ends free (𝓖 := 𝓖) ((all_nodup nodes ne start).filter _) (c := c)
    (by rw [List.length_map]; omega)
    (fun g hg => by
      obtain ⟨m, good⟩ := all_good (mem hg).1
      exact ⟨⟨m, good⟩, (mem hg).2.1, (live good (mem hg).2.2).2.2⟩) low
    (W := (part q fin once Ls start c : Rat) * i ^ c + (part q fin once Ls start c' : Rat) * i ^ c') most
  refine ⟨L, { F with floor := fun G G₀ hG => Rat.le_trans (Rat.mul_le_mul_of_nonneg_right ?_ (h.nonneg G₀)) (F.floor G G₀ hG) }⟩
  have form : rsum 𝓖 φ = Q * (j : Rat)⁻¹ * (((j + 1 : Nat) : Rat) * l * (part q fin once Ls start c : Rat)
      - l ^ (j + 1) * ((D ^ c') ^ j * e) * rsum 𝓖 (fun g => (wt q (moment j s) g (arcsOf Ls) start : Rat))) := by
    have parts : φ = fun g => Q * (j : Rat)⁻¹ * (((j + 1 : Nat) : Rat) * l) * (wt q once g (arcsOf Ls) start : Rat)
        + -(Q * (j : Rat)⁻¹ * (l ^ (j + 1) * ((D ^ c') ^ j * e))) * (wt q (moment j s) g (arcsOf Ls) start : Rat) := by
      funext g; show Q * (j : Rat)⁻¹ * _ = _; grind
    rw [parts, rsum_add, rsum_mul, rsum_mul, sumJ]; grind
  rw [form]
  refine Rat.mul_le_mul_of_nonneg_left ?_ (Rat.mul_nonneg Q₀ ji₀)
  have := Rat.mul_le_mul_of_nonneg_left sumK (Rat.mul_nonneg (Rat.pow_nonneg (n := j + 1) l₀)
    (Rat.mul_nonneg (Rat.pow_nonneg (n := j) (Rat.pow_nonneg (n := c') D₀)) e₀))
  grind

end

end Paths
end LerProof
