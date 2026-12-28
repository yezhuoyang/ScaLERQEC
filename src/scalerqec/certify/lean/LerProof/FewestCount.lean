import LerProof.Sound
import LerProof.FewestCosts
/-!
# How many faults a failure needs, for the search for the fewest faults

A chain leads through the graph.  An edge without a fault costs its weight, and a fault saves its weight; if the chain saves less
than it costs, the pattern is harmless.  The least cost of a chain with at most `k` faults is a potential on the nodes, one for
each `k`, and to check it the kernel looks at one link at a time.  It does not need the neighbourhoods for this.

The search counts the slack in units.  With each move it may gain less than one unit by rounding.  A chain with `k` faults has at
most `k` runs and `k` gaps before them, so this is a small amount; only the number of cuts is not limited.  But a gap is not cut
close to its beginning, so it is enough to take all edges without a fault a little shorter than they are.
-/
namespace LerProof.Fewest
open DecoderProof
open Net (edges)

/-- Bounds for chains with at most `k` faults, for `k < t`, scaled by `c`.  An edge without a fault counts as `1 - 1/c` times its
length. -/
structure Levels (N : Net) (c t : Nat) (V : Nat → Nat → Int) : Prop where
  gap : ∀ k < t, ∀ d, N.Uses d → V k d.a + N.w d.i ≤ V k d.b + (c * N.w d.i : Nat)
  run : ∀ k, k + 1 < t → ∀ d, N.Uses d → V (k + 1) d.a + (c * N.w d.i : Nat) ≤ V k d.b

/-- The rules round by less than a unit, and where a gap is cut it has a length of `c` units or more. -/
structure Rules.Tight (R : Rules) (N : Net) (K u κ : Nat) (off : Nat → Nat) (c : Nat) : Prop where
  gap : ∀ h x, h ≤ N.near → x ∈ R.ends N h → N.Reach h x ∧ N.dist h x + off h ≤ u * R.gap h x + off x + u
  cut : ∀ h x, h ≤ N.near → x ∈ R.ends N h → R.cut h x = true → c * u ≤ N.dist h x
  gain : ∀ a P b, a ≤ N.near → N.Walk a P b → b ≠ a → P.length ≤ K →
    u * R.gain a b + off a ≤ N.len (edges P) + off b + u

variable {R : Rules} {N : Net} {K u κ c t : Nat} {off : Nat → Nat} {V : Nat → Nat → Int}

theorem walks_length {a k : Nat} {r : List Nat × Nat} (h : r ∈ walks N a k) : r.1.length = k := by
  induction k generalizing r with
  | zero => simp only [walks, List.mem_singleton] at h; subst h; rfl
  | succ k ih =>
    obtain ⟨r', hr', h⟩ := List.mem_flatMap.1 h
    obtain ⟨i, -, -, -, e⟩ := mem_longer.1 h
    rw [e, List.length_append, ih hr']; rfl

namespace Levels

theorem gaps (h : Levels N c t V) {k : Nat} (hk : k < t) {T : List Dart} {a b : Nat} (hT : N.Walk a T b) :
    V k a + N.len (edges T) ≤ V k b + (c * N.len (edges T) : Nat) := by
  induction T generalizing a with
  | nil => cases hT; simp [edges, Net.len]
  | cons d T ih =>
    obtain ⟨hd, rfl, hT⟩ := hT
    have := ih hT; have := h.gap k hk d hd
    have : N.len (edges (d :: T)) = N.w d.i + N.len (edges T) := rfl
    rw [this, Nat.mul_add]; omega

theorem runs (h : Levels N c t V) {T : List Dart} {k a b : Nat} (hk : k + T.length < t) (hT : N.Walk a T b) :
    V (k + T.length) a + (c * N.len (edges T) : Nat) ≤ V k b := by
  induction T generalizing a with
  | nil => cases hT; simp [edges, Net.len]
  | cons d T ih =>
    obtain ⟨hd, rfl, hT⟩ := hT
    rw [List.length_cons] at hk ⊢
    have := ih (by omega) hT; have := h.run (k + T.length) (by omega) d hd
    have : N.len (edges (d :: T)) = N.w d.i + N.len (edges T) := rfl
    rw [this, Nat.mul_add, ← Nat.add_assoc]; omega

/-- The slack that `b` units stand for. -/
private def slack (u κ : Nat) (off : Nat → Nat) (h b : Nat) : Int := (u * b : Nat) + κ - off h

/-- With at most `k` faults the search does not get further than the bounds allow. -/
private theorem sets (h : Levels N c t V) (tight : R.Tight N K u κ off c) (hN : N.Ok) (len : 2 ≤ K)
    (stop : ∀ k < t, ∀ g ≤ N.near, V k g ≤ c * slack u κ off g (R.close g)) (n : Nat) :
    (∀ g j b k F, g ≤ N.near → k < t → F ∈ R.found N K n (.free g j b) → F.length ≤ k →
      V k g ≤ c * (slack u κ off g b + (2 * (k * u) : Nat))) ∧
    ∀ a g b k F, a ≤ N.near → k < t → F ∈ R.found N K n (.go a g b) → F.length ≤ k →
      0 < k ∧ V k a ≤ c * (slack u κ off a b + (2 * (k * u) : Nat) - u) := by
  have mono {x y : Int} (h : x ≤ y) : (c : Int) * x ≤ c * y := Int.mul_le_mul_of_nonneg_left h (Int.natCast_nonneg c)
  have ends {g j b k : Nat} (hg : g ≤ N.near) (hk : k < t) (hs : R.stop (.free g j b) = true) :
      V k g ≤ c * (slack u κ off g b + (2 * (k * u) : Nat)) := by
    have := Nat.mul_le_mul_left u (of_decide_eq_true hs : R.close g ≤ b)
    exact Int.le_trans (stop k hk g hg) (mono (by unfold slack; omega))
  induction n with
  | zero =>
    refine ⟨fun g j b k F hg hk hF _ => ?_, fun a g b k F _ _ hF _ => ?_⟩
    · rw [Rules.found] at hF
      split at hF
      · rename_i hs; exact ends hg hk hs
      · cases hF
    · simp [Rules.found, Rules.stop] at hF
  | succ n ih =>
    refine ⟨fun g j b k F hg hk hF le => ?_, fun a g b k F ha hk hF le => ?_⟩
    · rw [Rules.found] at hF
      split at hF
      · rename_i hs; exact ends hg hk hs
      simp only [Rules.moves, Rules.gaps, List.mem_flatMap, List.mem_map, List.mem_filter, Bool.and_eq_true,
        decide_eq_true_eq] at hF
      obtain ⟨m, ⟨x, ⟨hx, -, low⟩, hm⟩, F, hF, rfl⟩ := hF
      have hx' := (Rules.ends_le hx).1
      obtain ⟨reach, gap⟩ := tight.gap g x hg hx
      obtain ⟨T, hT, e⟩ := Net.dist_walk reach
      have way := h.gaps hk hT
      rw [e, Int.natCast_mul] at way
      have units : u * min (b - R.gap g x) (R.top x) + u * R.gap g x ≤ u * b := by
        rw [← Nat.mul_add]; exact Nat.mul_le_mul_left u (by omega)
      rcases List.mem_cons.1 hm with rfl | hm
      · obtain ⟨pos, go⟩ := ih.2 _ _ _ k F hx' hk hF (by simpa using le)
        have := mono (x := slack u κ off x (min (b - R.gap g x) (R.top x)) + (2 * (k * u) : Nat) - u + N.dist g x)
          (y := slack u κ off g b + (2 * (k * u) : Nat)) (by unfold slack; omega)
        rw [Int.mul_add] at this; omega
      · split at hm
        · rename_i cut
          obtain rfl := List.mem_singleton.1 hm
          have go := ih.1 _ _ _ k F hx' hk hF (by simpa using le)
          have long := tight.cut g x hg hx cut
          have := mono (x := slack u κ off x (min (b - R.gap g x) (R.top x)) + (2 * (k * u) : Nat) + N.dist g x)
            (y := slack u κ off g b + (2 * (k * u) : Nat) + u) (by unfold slack; omega)
          rw [Int.mul_add, Int.mul_add _ _ (u : Int)] at this
          rw [← Int.natCast_mul c u] at this; omega
        · cases hm
    · simp only [Rules.found, Rules.stop, Bool.false_eq_true, if_false, List.mem_flatMap, List.mem_map] at hF
      obtain ⟨m, hm, F, hF, rfl⟩ := hF
      -- A piece of a run, whatever follows.
      have piece {P : List Dart} {x : Nat} {k' : Nat} (hP : N.Walk a P x) (ne : x ≠ a) (pos : 1 ≤ P.length) (most : P.length ≤ K)
          (hk' : k = k' + P.length) (go : V k' x ≤ c * (slack u κ off x (R.saved a x b) + (2 * (k' * u) : Nat))) :
          V k a ≤ c * (slack u κ off a b + (2 * (k * u) : Nat) - u) := by
        have way := h.runs (k := k') (by omega) hP
        have gain := tight.gain a P x ha hP ne most
        have units : u * R.saved a x b ≤ u * b + u * R.gain a x := by
          rw [← Nat.mul_add]; exact Nat.mul_le_mul_left u (Nat.min_le_left ..)
        have more : k' * u + u ≤ k * u := by rw [← Nat.succ_mul]; exact Nat.mul_le_mul_right u (by omega)
        have := mono (x := slack u κ off x (R.saved a x b) + (2 * (k' * u) : Nat))
          (y := slack u κ off a b + (2 * (k * u) : Nat) - u + N.len (edges P)) (by unfold slack; omega)
        rw [Int.mul_add _ _ (N.len (edges P) : Int), ← Int.natCast_mul c (N.len (edges P))] at this
        rw [← hk'] at way; omega
      rw [List.length_append] at le
      rcases List.mem_append.1 hm with hm | hm
      · obtain ⟨d, hd, hm⟩ := List.mem_flatMap.1 hm
        have hu := Net.mem_darts.1 hd
        split at hm
        · cases hm
        · obtain rfl := List.mem_singleton.1 hm
          simp only [List.length_singleton] at le
          have go := ih.1 _ _ _ (k - 1) F (Nat.le_succ_of_le (hN.dart_le hd)) (by omega) hF (by omega)
          exact ⟨by omega, piece (P := [⟨d.1, a, d.2⟩]) ⟨hu, rfl, rfl⟩ (Net.dart_ne hN hu).symm (Nat.le_refl _)
            (by simp only [List.length_singleton]; omega) (by simp only [List.length_singleton]; omega) go⟩
      · rcases List.mem_append.1 hm with hm | hm
        · obtain ⟨i, hi, hm⟩ := List.mem_flatMap.1 hm
          obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hm
          obtain ⟨P, hP, len', ne⟩ := walks_walk hr
          have := walks_length hr; have := List.mem_range.1 hi
          simp only at le hF
          have go := ih.1 _ _ _ (k - (i + 2)) F (hP.end_le hN ha) (by omega) hF (by omega)
          exact ⟨by omega, piece hP (ne (by omega)) (by omega) (by omega) (by omega) go⟩
        · obtain ⟨r, hr, rfl⟩ := List.mem_map.1 hm
          obtain ⟨P, hP, len', ne⟩ := walks_walk hr
          have := walks_length hr
          simp only at le hF
          obtain ⟨-, go⟩ := ih.2 _ _ _ (k - K) F (hP.end_le hN ha) (by omega) hF (by omega)
          exact ⟨by omega, piece hP (ne (by omega)) (by omega) (by omega) (by omega) (Int.le_trans go (mono (by omega)))⟩

/-- Every set that the search finds has at least `t` faults. -/
theorem order (h : Levels N c t V) (tight : R.Tight N K u κ off c) (hN : N.Ok) (len : 2 ≤ K)
    (stop : ∀ k < t, ∀ g ≤ N.near, V k g ≤ c * ((u * R.close g : Nat) + κ - off g)) {b : Nat} (pos : 0 < t)
    (start : c * ((u * b : Nat) + κ - off N.near + (2 * ((t - 1) * u) : Nat)) < V (t - 1) N.near) {n : Nat} {F : List Nat}
    (hF : F ∈ R.found N K n (.free N.near 0 b)) : t ≤ F.length := by
  refine Nat.le_of_not_lt fun few => ?_
  have := (h.sets tight hN len stop n).1 N.near 0 b (t - 1) F (Nat.le_refl _) (by omega) hF (by omega)
  unfold slack at this; omega

end Levels
end LerProof.Fewest

namespace LerProof
open DecoderProof

/-- Bounds for chains with few faults.  Row `a` has a lane for each number `k < t`: `zero` plus the bound for a chain that begins
at `a` and has at most `k` faults, scaled by `c`.  `H` and `ones` have a guard bit and a one in each lane. -/
structure CountTables where
  t : Nat
  c : Nat
  zero : Nat
  most : Nat
  k : Nat
  H : Nat
  ones : Nat
  rows : Tree Nat

namespace FewestTables
open Net (edges)
open Tables (cut isFill)
variable (C : FewestTables) (O : CountTables)

/-- Along an edge of weight `w` from the node with row `a` to the node with row `b`, without and with a fault. -/
noncomputable def stepOk (w a b : Nat) : Bool :=
  lanesOk O.k O.t O.H a (Nat.add b (Nat.mul (Nat.mul (Nat.sub O.c 1) w) O.ones))
    &&% lanesOk O.k O.t O.H (Nat.add a (Nat.mul (Nat.mul O.c w) O.ones))
      (Nat.add (Nat.shiftLeft b O.k) (Nat.sub (Nat.pow 2 (Nat.sub O.k 1)) 1))

/-- A link, in both directions.  A way never leaves the far side and never enters the near side. -/
noncomputable def linkCounts (l : Link) : Bool :=
  let far := C.n
  let near := Nat.succ C.n
  (Nat.beq l.u far ||% Nat.beq l.v near ||% stepOk O l.w (O.rows.get l.u) (O.rows.get l.v))
    &&% (Nat.beq l.v far ||% Nat.beq l.u near ||% stepOk O l.w (O.rows.get l.v) (O.rows.get l.u))

/-- The lanes of a node have room, and without a fault the way to the far side is as long as the tables say. -/
noncomputable def rowCounts (a row : Nat) : Bool :=
  let far := Nat.add O.zero (Nat.mul O.c (C.spot a).f)
  Nat.blt row (Nat.pow 2 (Nat.mul O.k O.t)) &&% lanesOk O.k O.t O.H row (Nat.mul O.most O.ones) &&% Nat.blt far (Nat.pow 2 O.k)
    &&% lanesOk O.k O.t O.H row (Nat.mul far O.ones)

/-- What a failure needs with the numbers in the tables is at least `t` faults. -/
noncomputable def countSizes : Bool :=
  Nat.blt (Nat.mul C.K C.W) C.ρ &&% Nat.ble (Nat.mul 4 (Nat.mul O.c C.u)) C.ρ &&% Nat.blt 0 O.c
    &&% Nat.blt 0 O.t &&% Nat.blt 0 O.k &&% Nat.blt (Nat.add O.most (Nat.mul O.c C.W)) (Nat.pow 2 (Nat.sub O.k 1))
    &&% isFill O.k (Nat.pow 2 (Nat.sub O.k 1)) O.t O.H &&% isFill O.k 1 O.t O.ones
    &&% Nat.ble (Nat.add O.zero (Nat.mul O.c (Nat.add C.κ (Nat.mul (Nat.sub (Nat.mul 2 O.t) 1) C.u))))
      (cut O.k (O.rows.get (Nat.succ C.n)) (Nat.sub O.t 1))

/-- Link number `i` and node number `i`, if they exist. -/
noncomputable def countAt (i : Nat) : Bool :=
  (Nat.ble C.base.shape.m i ||% linkCounts C O (C.base.link i)) &&% (Nat.ble (Nat.add C.n 2) i ||% rowCounts C O i (O.rows.get i))

/-- The links and nodes are checked in pieces: the memory of the kernel is free again after each of them. -/
noncomputable def countPiece (j : Nat) : Bool := upTo (fun i => countAt C O (Nat.add (Nat.mul 256 j) i)) 256

/-- A failure needs at least `t` faults. -/
structure Counts : Prop where
  sizes : countSizes C O = true
  pieces : ∃ p, All (fun j => countPiece C O j = true) 0 p ∧ C.base.shape.m ≤ 256 * p ∧ C.n + 2 ≤ 256 * p

variable {C O} {near far : C.Ref}

theorem Counts.of (sizes : countSizes C O = true) {p : Nat} (pieces : All (fun j => countPiece C O j = true) 0 p)
    (enough : (Nat.ble C.base.shape.m (Nat.mul 256 p) &&% Nat.ble (Nat.add C.n 2) (Nat.mul 256 p)) = true) : Counts C O := by
  simp only [and_rec, Bool.and_eq_true, Nat.ble_eq] at enough
  exact ⟨sizes, p, pieces, enough⟩

theorem Counts.at {i p : Nat} (h : All (fun j => countPiece C O j = true) 0 p) (hi : i < 256 * p) : countAt C O i = true := by
  have := upTo_sound (h.get (i / 256) (Nat.zero_le _) (Nat.div_lt_of_lt_mul hi)) (i % 256) (Nat.mod_lt _ (by decide))
  have e : Nat.add (Nat.mul 256 (i / 256)) (i % 256) = i := Nat.div_add_mod i 256
  rwa [e] at this

theorem Counts.link (h : Counts C O) {i : Nat} (hi : i < C.base.shape.m) : linkCounts C O (C.base.link i) = true := by
  obtain ⟨p, all, hm, -⟩ := h.pieces
  have := Counts.at all (Nat.lt_of_lt_of_le hi hm)
  simp only [countAt, and_rec, or_rec, Bool.and_eq_true, Bool.or_eq_true, Nat.ble_eq] at this
  exact this.1.resolve_left (Nat.not_le_of_lt hi)

theorem Counts.row (h : Counts C O) {a : Nat} (ha : a ≤ C.n + 1) : rowCounts C O a (O.rows.get a) = true := by
  obtain ⟨p, all, -, hn⟩ := h.pieces
  have ha : a < C.n + 2 := Nat.lt_succ_of_le ha
  have := Counts.at all (Nat.lt_of_lt_of_le ha hn)
  simp only [countAt, and_rec, or_rec, Bool.and_eq_true, Bool.or_eq_true, Nat.ble_eq] at this
  exact this.2.resolve_left (Nat.not_le_of_lt ha)

/-- The rules round by less than a unit. -/
theorem tight (h : C.Sites near far) (wide : C.K * C.W < C.ρ) {c : Nat} (hc : 4 * (c * C.u) ≤ C.ρ) :
    h.rules.Tight C.net C.K C.u C.κ (fun a => C.height a + C.κ) c := by
  have hs := sizes_sound h.sizes
  have link {T : List Dart} {a b : Nat} (hT : C.net.Walk a T b) : C.net.len (edges T) ≤ T.length * C.W := by
    induction T generalizing a with
    | nil => simp [edges, Net.len]
    | cons d T ih =>
      obtain ⟨hd, rfl, hT⟩ := hT
      obtain ⟨A, hA, hi, -⟩ := ((arms_facts h (hd.le (net_ok h))).dart h hd).2 rfl
      have := ((arms_facts h (hd.le (net_ok h))).arm A hA).w_le
      rw [hi] at this
      have := ih hT
      have e : C.net.len (edges (d :: T)) = (C.base.link d.i).w + C.net.len (edges T) := rfl
      rw [e, List.length_cons, Nat.succ_mul]; omega
  refine ⟨fun b x hb hx => ?_, fun b x hb hx cut => ?_, fun a P b ha hP ne len => ?_⟩
  · have hb : b ≤ C.n + 1 := hb
    obtain ⟨hx', -, hf, pos, near', hr, -⟩ := ends_facts h hb hx
    obtain ⟨-, eq⟩ := dist_eq h hb hf hx' near' pos
    refine ⟨hr, ?_⟩
    have slope := Net.height_le' (N := C.net) hb hx'
    rw [height_eq h hb, height_eq h hx'] at slope
    have := Nat.lt_mul_div_succ (C.ρ - C.E x b + C.height b - C.height x) (Tables.sizes_sound h.base).δ_pos
    rw [symm h hb hx'] at eq
    rw [Nat.mul_succ] at this
    change C.net.dist b x + (C.height b + C.κ) ≤ C.u * C.cost b x + (C.height x + C.κ) + C.u
    change _ < C.u * C.cost b x + C.u at this
    omega
  · have hb : b ≤ C.n + 1 := hb
    obtain ⟨hx', -, hf, pos, near', hr, -⟩ := ends_facts h hb hx
    obtain ⟨-, eq⟩ := dist_eq h hb hf hx' near' pos
    simp only [Sites.rules] at cut
    split at cut
    · rename_i p e
      obtain ⟨hp, rfl⟩ := find_some h e
      have := (gap_facts h hb hf).far p hp cut
      rw [symm h hb hx'] at eq; omega
    · cases cut
  · have ha : a ≤ C.n + 1 := ha
    have hb : b ≤ C.n + 1 := hP.end_le (net_ok h) ha
    have near' : b ≠ C.n + 1 := fun e => ne (by subst e; exact (Net.Reach.to_near ⟨P, hP⟩ : a = C.n + 1).symm)
    have far' : a ≠ C.n := fun e => ne (by subst e; exact (Net.Reach.of_far ⟨P, hP⟩ : b = C.n))
    have dist := Net.dist_le hP
    have way : C.way a b ≤ C.net.len (edges P) := by
      have ge := dist_ge h ha ⟨P, hP⟩
      have short := Nat.le_trans (link hP) (Nat.mul_le_mul_right C.W len)
      rw [symm h ha hb] at ge
      unfold FewestTables.way
      split <;> omega
    have := (units_ge h (C.way a b + C.height b - C.height a)).2
    have := (slope h hP).1
    change C.u * C.units (C.way a b + C.height b - C.height a) + (C.height a + C.κ) ≤ _ + (C.height b + C.κ) + C.u
    omega

/-- **How many faults a failure needs.** -/
theorem order (h : C.Sites near far) (count : Counts C O) {n : Nat} {F : List Nat}
    (hF : F ∈ h.rules.found C.net C.K n (.free (C.n + 1) 0 (C.topOf (C.n + 1)))) : O.t ≤ F.length := by
  have ok := count.sizes
  simp only [countSizes, and_rec, Bool.and_eq_true, Nat.blt_eq, Nat.ble_eq] at ok
  obtain ⟨wide, long, c_pos, t_pos, k_pos, room, hH, hones, start⟩ := ok
  have hH := Tables.isFill_sound k_pos hH
  have hones := Tables.isFill_sound k_pos hones
  have half : 2 * 2 ^ (O.k - 1) = 2 ^ O.k := by rw [← Nat.pow_succ']; congr 1; omega
  have pos := Nat.two_pow_pos (O.k - 1)
  have room : O.most + O.c * C.W < 2 ^ (O.k - 1) := room
  have le {x y : Nat} (h : lanesOk O.k O.t O.H x y = true) : ∀ j < O.t, lane O.k x j ≤ lane O.k y j := by
    rw [lanesOk_eq, hH] at h; exact lanesLe_sound k_pos h
  have scale {v : Nat} (hv : v < 2 ^ O.k) (j : Nat) : lane O.k (v * O.ones) j = if j < O.t then v else 0 := by
    have one : ∀ j, lane O.k O.ones j = if j < O.t then 1 else 0 := fun j => by rw [hones, lane_fill (by omega)]
    rw [lane_mul fun j => by rw [one]; split <;> omega, one]; split <;> simp
  have row (a : Nat) (ha : a ≤ C.n + 1) (j : Nat) : lane O.k (O.rows.get a) j ≤ O.most ∧
      (j < O.t → lane O.k (O.rows.get a) j ≤ O.zero + O.c * (C.spot a).f) := by
    have := count.row ha
    simp only [rowCounts, and_rec, Bool.and_eq_true, Nat.blt_eq] at this
    obtain ⟨h₀, h₁, h₂, h₃⟩ := this
    have h₂ : O.zero + O.c * (C.spot a).f < 2 ^ O.k := h₂
    by_cases hj : j < O.t
    · have h₁ := le h₁ j hj; have h₃ := le h₃ j hj
      change _ ≤ lane O.k (O.most * O.ones) j at h₁
      change _ ≤ lane O.k ((O.zero + O.c * (C.spot a).f) * O.ones) j at h₃
      rw [scale (by omega), if_pos hj] at h₁
      rw [scale h₂, if_pos hj] at h₃
      exact ⟨h₁, fun _ => h₃⟩
    · rw [lane_eq_zero h₀ (Nat.le_of_not_lt hj)]
      exact ⟨Nat.zero_le _, fun h => absurd h hj⟩
  -- One edge, in one direction.
  have step {w a b : Nat} (ha : a ≤ C.n + 1) (hb : b ≤ C.n + 1) (hw : w ≤ C.W)
      (h : stepOk O w (O.rows.get a) (O.rows.get b) = true) :
      (∀ k < O.t, lane O.k (O.rows.get a) k + w ≤ lane O.k (O.rows.get b) k + O.c * w) ∧
      ∀ k, k + 1 < O.t → lane O.k (O.rows.get a) (k + 1) + O.c * w ≤ lane O.k (O.rows.get b) k := by
    simp only [stepOk, and_rec, Bool.and_eq_true] at h
    obtain ⟨h₁, h₂⟩ := h
    have cw := Nat.mul_le_mul_left O.c hw
    have less : (O.c - 1) * w + w = O.c * w := by rw [← Nat.succ_mul]; congr 1; omega
    refine ⟨fun k hk => ?_, fun k hk => ?_⟩
    · have := le h₁ k hk
      change _ ≤ lane O.k (O.rows.get b + (O.c - 1) * w * O.ones) k at this
      rw [lane_add fun j => by rw [scale (by omega)]; have := (row b hb j).1; split <;> omega, scale (by omega), if_pos hk] at this
      omega
    · have := le h₂ (k + 1) hk
      change lane O.k (O.rows.get a + O.c * w * O.ones) (k + 1) ≤ lane O.k (O.rows.get b <<< O.k + (2 ^ (O.k - 1) - 1)) (k + 1) at this
      have up (j : Nat) : lane O.k (O.rows.get b <<< O.k) j = if j < 1 then 0 else lane O.k (O.rows.get b) (j - 1) := by
        have := lane_shiftLeft O.k (O.rows.get b) 1 j
        rwa [Nat.mul_one] at this
      have low (j : Nat) : lane O.k (2 ^ (O.k - 1) - 1) j = if j = 0 then 2 ^ (O.k - 1) - 1 else 0 := by
        have := lane_single (k := O.k) (c := 2 ^ (O.k - 1) - 1) (by omega) 0 j
        rwa [Nat.mul_zero, Nat.shiftLeft_zero] at this
      rw [lane_add fun j => by rw [scale (by omega)]; have := (row a ha j).1; split <;> omega, scale (by omega), if_pos hk,
        lane_add fun j => by rw [up, low]; have := (row b hb (j - 1)).1; split <;> split <;> omega, up, low, if_neg (by omega),
        if_neg (by omega)] at this
      simpa using this
  -- Every way uses its edges in a direction that the checks allow.
  have both {d : Dart} (hd : C.net.Uses d) :
      (∀ k < O.t, lane O.k (O.rows.get d.a) k + C.net.w d.i ≤ lane O.k (O.rows.get d.b) k + O.c * C.net.w d.i) ∧
      ∀ k, k + 1 < O.t → lane O.k (O.rows.get d.a) (k + 1) + O.c * C.net.w d.i ≤ lane O.k (O.rows.get d.b) k := by
    have ha : d.a ≤ C.n + 1 := hd.le (net_ok h)
    have hb : d.b ≤ C.n + 1 := Nat.le_succ_of_le (hd.end_le (net_ok h))
    obtain ⟨A, hA, hi, -⟩ := ((arms_facts h ha).dart h hd).2 rfl
    have hw := ((arms_facts h ha).arm A hA).w_le
    rw [hi] at hw
    have ok := count.link hd.1
    simp only [linkCounts, and_rec, or_rec, Bool.and_eq_true, Bool.or_eq_true, Nat.beq_eq] at ok
    have far : d.a ≠ C.n := hd.2.2.1
    have near : d.b ≠ C.n + 1 := hd.2.2.2
    refine step ha hb hw ?_
    rcases hd.2.1 with ⟨e, e'⟩ | ⟨e, e'⟩
    · have e : (C.base.link d.i).u = d.a := e
      have e' : (C.base.link d.i).v = d.b := e'
      rw [e, e'] at ok
      exact (ok.1.resolve_left far).resolve_left near
    · have e : (C.base.link d.i).v = d.a := e
      have e' : (C.base.link d.i).u = d.b := e'
      rw [e, e'] at ok
      exact (ok.2.resolve_left far).resolve_left near
  have levels : Fewest.Levels C.net O.c O.t fun k a => (lane O.k (O.rows.get a) k : Int) - O.zero :=
    ⟨fun k hk d hd => by have := (both hd).1 k hk; omega, fun k hk d hd => by have := (both hd).2 k hk; omega⟩
  refine levels.order (tight h wide long) (net_ok h) (sizes_sound h.sizes).K_ge (fun k hk g hg => ?_) t_pos ?_ hF
  · have := (row g hg k).2 hk
    have close := (units_ge h ((C.spot g).f + C.height g)).1
    have := Int.mul_le_mul_of_nonneg_left (c := (O.c : Int)) (a := (C.spot g).f)
      (b := (C.u * C.units ((C.spot g).f + C.height g) : Nat) + C.κ - (C.height g + C.κ : Nat)) (by omega) (Int.natCast_nonneg _)
    rw [← Int.natCast_mul] at this
    change _ ≤ (O.c : Int) * ((C.u * C.units ((C.spot g).f + C.height g) : Nat) + C.κ - (C.height g + C.κ : Nat))
    omega
  · have start : O.zero + O.c * (C.κ + (2 * O.t - 1) * C.u) ≤ lane O.k (O.rows.get (C.n + 1)) (O.t - 1) := start
    have top := (units_ge h (2 * C.height (C.n + 1) + C.κ)).2
    have more : (2 * O.t - 1) * C.u = 2 * ((O.t - 1) * C.u) + C.u := by
      rw [← Nat.mul_assoc, ← Nat.succ_mul]; congr 1; omega
    rw [height_near h] at top
    have := Int.mul_lt_mul_of_pos_left (c := (O.c : Int)) (a := (C.u * C.topOf (C.n + 1) : Nat) + C.κ - (C.height (C.n + 1) + C.κ : Nat) +
      (2 * ((O.t - 1) * C.u) : Nat)) (b := (C.κ + (2 * O.t - 1) * C.u : Nat)) (by
        unfold topOf; rw [height_near h]; omega) (by omega)
    rw [← Int.natCast_mul O.c (C.κ + _)] at this
    change (O.c : Int) * ((C.u * C.topOf (C.n + 1) : Nat) + C.κ - (C.height (C.n + 1) + C.κ : Nat) + (2 * ((O.t - 1) * C.u) : Nat)) <
      (lane O.k (O.rows.get (C.n + 1)) (O.t - 1) : Int) - O.zero
    omega

/-- **The matching theorem for weaker noise.** -/
theorem power (h : C.Sites near far) (count : Counts C O) {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {den : Nat}
    {cs : List Channel} (hc : Exclusive den cs) (hq : ∀ i, (LerProof.load i cs : Rat) / den ≤ r * C.base.price i) :
    flipped den (fun y => ind (C.net.Bad C.κ y)) cs quiet ≤ r ^ O.t * C.bound near := by
  rw [bound_eq h]
  exact (costs h).power (net_ok h) (joined h) (rules_fit h) (start_ok h) (Nat.le_refl _) (order h count) h₀ h₁ hc hq

end FewestTables
end LerProof
