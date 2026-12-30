import DecoderProof.BlossomAnswer
/-!
# Matching: what holds between the commands

The assertions of the derivation in `BlossomDerived.lean`.  The description of each one is its formula, in the words of the program, and Python prints it.
`Matched.means` and the theorems like it write the longest ones out in Lean.
-/
namespace DecoderProof.IR.Named.Blossom
variable [Limits]
open Rows Net

section
variable (B : Board) [good : B.Good] (s : Nat)

/-- Given: s is the syndrome, and slack[i], high[i] and row[i] are 0 for all i < cap·cap -/
def Given (σ : State) : Prop := σ.bit 0 = s.testBit ∧ ∀ i < cap * cap, σ.word 8 i = 0 ∧ σ.word 9 i = 0 ∧ σ.word 10 i = 0

/-- Ends: one[e] and two[e] are the ends of the edge e, for e < g.edges; the node g.detectors is the boundary -/
def Ends (σ : State) : Prop := ∀ e < B.graph.length, σ.word 1 e = B.one e ∧ σ.word 2 e = B.two e

/-- Listing: node[0], …, node[k − 1] are the detectors d with s[d] = 1, each of them once,
and the boundary if their number is odd; k ≤ cap -/
def Listing (k : Nat) (σ : State) : Prop := σ.var 5 = k ∧ Nodes B s k (σ.word 3)

/-- Cleared: far[from] = 0, way[from] = 0, and far[v] = long for all other nodes v -/
def Cleared (σ : State) : Prop := σ.var 10 ≤ B.detectors ∧ σ.word 4 (σ.var 10) = 0 ∧ σ.word 5 (σ.var 10) = 0 ∧ ∀ v ≤ B.detectors, v ≠ σ.var 10 → σ.word 4 v = long

/-- Reached: far[from] = 0, and ∀ v: far[v] = long, or far[v] < long and way[v] = L(P)
for a path P from `from` to v with weight(P) ≤ far[v] -/
def Reached (σ : State) : Prop := σ.var 10 ≤ B.detectors ∧ B.Near long (σ.var 10) (σ.word 4) (σ.word 5)

/-- Settled: ∀ e < g.edges: far[one[e]] and far[two[e]] differ by at most g.weight[e] -/
def Settled (σ : State) : Prop := B.Slow (σ.word 4)

/-- Costs(i): ∀ u < i, u < v < k: cost[u, v] = weight(P) and flips[u, v] = L(P) for a lightest path P
from node[u] to node[v], or cost[u, v] = long and no path is lighter -/
def Costs (k i : Nat) (σ : State) : Prop :=
  ∀ u v, u < i → u < v → v < k → Cost B long (σ.word 3 u) (σ.word 3 v) (σ.word 6 (cap * u + v)) (σ.word 7 (cap * u + v))

/-- Alone(i): ∀ u < i: mate[u] = u, row[u, u] = u, high[u, u] = 1,
and slack[u, v] = slack[v, u] = 2·cost[u, v] for u < v < k; all other entries of row, high and slack are 0 -/
def Alone (k i : Nat) (σ : State) : Prop :=
  (∀ u v, u < k → v < k → σ.word 8 (cap * u + v) = if u < v ∧ u < i then 2 * σ.word 6 (cap * u + v) else if v < u ∧ v < i then 2 * σ.word 6 (cap * v + u) else 0) ∧
  (∀ u v, u < k → v < k → σ.word 9 (cap * u + v) = if u = v ∧ u < i then 1 else 0) ∧
  (∀ u v, u < k → v < k → σ.word 10 (cap * u + v) = if u = v ∧ u < i then u else 0) ∧ ∀ u, u < i → σ.word 11 u = u

/-- Blossoms: high[u, v] = high[v, u], high[v, v] > 0, and min(high[u, v], high[v, w]) ≤ high[u, w] for u ≠ w;
the blossom of v is all nodes w with high[v, w] > 0 -/
def Blossoms (k : Nat) (σ : State) : Prop := Heights (tab k (σ.word 9))

/-- Pairs(f): f[f[v]] = v and slack[v, f[v]] = 0;
and high[v, w] ≤ max(h[v], h[w]) for v ≠ w, where h[v] = high[v, f[v]], or 0 if f[v] = v -/
def Pairs (k : Nat) (f : Map k) (σ : State) : Prop := (∀ v, f (f v) = v) ∧ (∀ v, tab k (σ.word 8) v (f v) = 0) ∧
  ∀ v w, v ≠ w → tab k (σ.word 9) v w ≤ max (held (tab k (σ.word 9)) f v) (held (tab k (σ.word 9)) f w)

/-- Rows: in the blossom of v, row[v, ·] does this and does not leave it,
and v is the only node there with row[v, v] = v -/
def Rows (k : Nat) (σ : State) : Prop := ∀ v, Within (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (σ.word 10) v) v

/-- Dual(Y): 2·cost[u, v] + 2·high[u, v] = slack[u, v] + Y[u] + Y[v] for u < v;
slack[u, v] = slack[v, u], and slack[v, v] = 0 -/
def Dual (k : Nat) (Y : Fin k → Int) (σ : State) : Prop := Balanced (prices k (σ.word 6)) (tab k (σ.word 8)) (tab k (σ.word 9)) Y ∧
  (∀ u v, tab k (σ.word 8) u v = tab k (σ.word 8) v u) ∧ ∀ v, tab k (σ.word 8) v v = 0

/-- Sizes(n): high[u, v] ≤ 1 + n, slack[u, v] ≤ 2·long + 2·n, row[u, v] < k and mate[v] < k -/
def Sizes (k : Nat) (n : Int) (σ : State) : Prop := (∀ u v, (tab k (σ.word 9) u v : Int) ≤ 1 + n) ∧ (∀ u v, (tab k (σ.word 8) u v : Int) ≤ (2 * long) + 2 * n) ∧
  Low k (σ.word 10) ∧ ∀ x < k, σ.word 11 x < k

/-- Matched(r): Blossoms ∧ Rows ∧ Pairs(mate) ∧ Sizes(r·2·long), mate[v] ≠ v for v < r, and ∃ Y: Dual(Y),
where Y[v] = 0 and the blossom of v is only v for each v with mate[v] = v -/
def Matched (k r : Nat) (σ : State) : Prop := (∀ x < k, σ.word 11 x < k) ∧ Low k (σ.word 10) ∧
  (∃ Y, Rest long (r * (2 * long)) (prices k (σ.word 6)) (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (σ.word 10)) (dest k (σ.word 11)) Y) ∧
  ∀ v : Fin k, v < r → dest k (σ.word 11) v ≠ v

/-- Free(r): mate[r] = r, and else as Matched(r), but the blossom of r can have more nodes, Y[r] ≥ 0,
and Sizes(r·2·long + Y[r]) -/
def Free (k r : Nat) (σ : State) : Prop := (∀ x < k, σ.word 11 x < k) ∧ (∀ v : Fin k, v < r → dest k (σ.word 11) v ≠ v) ∧ Low k (σ.word 10) ∧
  ∃ r' : Fin k, r' = r ∧ ∃ U Y, Head long (r * (2 * long)) (prices k (σ.word 6)) (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (σ.word 10))
    (dest k (σ.word 11)) r' U Y

/-- Searching(r): Free(r) ∧ mark[r] > 1; mark[u] = mark[v] if high[u, v] > 0; mark[v] = 0 if mate[v] = v and v ≠ r;
a mark m > 1 is also that of the node m − 2; and for each u with mark[u] > 1 and f = row[u, ·]:
Pairs(f), and f[v] = v just for v = u and for v ≠ r with mate[v] = v;
if mark[v] = 0: f[v] = mate[v];
if mark[v] > 1: mark[f[v]] is mark[v] or 1, and at most one node v with this mark has f[v] = v or mark[f[v]] = 1;
if mark[v] = 1: f[v] is in the blossom of v, or mark[f[v]] > 1,
and this is one of only two marks for all nodes of this blossom and all these f -/
def Searching (k r : Nat) (σ : State) : Prop := (∀ x < k, σ.word 11 x < k) ∧ (∀ v : Fin k, v < r → dest k (σ.word 11) v ≠ v) ∧
  ∃ r' : Fin k, r' = r ∧ ∃ U Y, Seek long (r * (2 * long)) (prices k (σ.word 6)) (dest k (σ.word 11)) r' U Y σ

/-- Least: least is the minimum of high[u, v] for mark[u] = 1, u ≠ v, high[u, v] > 0, and of
slack[u, v] >> (mark[v] > 1) for mark[u] > 1, mark[v] ≠ 1, mark[u] ≠ mark[v], or 0xffffffff if there is none;
opened if it is one of the first, and otherwise it is that of a and b -/
def Least (k : Nat) (σ : State) : Prop :=
  Scanned (σ.word 9) (σ.word 8) (σ.word 12) k (fun _ _ => True) (fun _ _ => True) (σ.var 43) (σ.var 44) (σ.var 45) (σ.var 42)

/-- Joined: a, b < k, slack[a, b] = 0, mark[a] > 1, mark[b] ≠ 1 and mark[b] ≠ mark[a] -/
def Joined (k : Nat) (σ : State) : Prop := Tight k (σ.var 44) (σ.var 45) σ

/-- Side: old = mark[b], and side[x] = (high[b, x] > 0 ∨ (old > 0 ∧ mark[x] = old)) for x < k -/
def Side (k : Nat) (σ : State) : Prop := σ.var 68 = σ.word 12 (σ.var 45) ∧
  ∀ x < k, σ.bit 13 x = decide (0 < σ.word 9 (cap * σ.var 45 + x) ∨ (0 < σ.var 68 ∧ σ.word 12 x = σ.var 68))

/-- Around(r): old = mark[b], and side[x] says if x is in Z. If old = 0, Z is the blossom of b. If old > 0:
b is in Z, and a is not;
for x in Z: mark[x] > 0, row[b, x] and the blossom of x are in Z, and if mark[x] > 1 all nodes with this mark;
for u with mark[u] > 1: row[u, x] is in Z if x is and mark[x] = 1,
and at most one x in Z has row[u, x] = x or row[u, x] not in Z;
for v in Z with mark[v] = 1 and f = row[v, ·]: Pairs(f), f[x] = x just for x = v and for x ≠ r with mate[x] = x,
f[a] = b, f[x] = row[a, x] for all other x not in Z, and f[x] is in Z, or a, or row[a, x], for all x ≠ v in Z -/
def Around (k r : Nat) (σ : State) : Prop := ∃ r' a b : Fin k, r' = r ∧ σ.var 44 = a ∧ σ.var 45 = b ∧ σ.var 68 = σ.word 12 b ∧
  ((σ.var 68 = 0 ∧ ∀ x : Fin k, σ.bit 13 x = true ↔ 0 < tab k (σ.word 9) b x) ∨ (σ.var 68 ≠ 0 ∧ σ.bit 13 a = false ∧
    Cycle (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (σ.word 10)) (col k (σ.word 12)) (dest k (σ.word 11)) r' a b (fun x => σ.bit 13 x = true) (lines k (σ.word 10))))

/-- Lightest: c = L(C) for a set C of edges with ∂C = s, and weight(C) ≤ weight(T) for each T with ∂T = s -/
def Lightest (σ : State) : Prop := ∃ x, B.graph.Best s x ∧ B.graph.observables x = σ.var 0

end
variable {k K : Nat}

/-! The three long ones, written out. -/

private theorem sizes_cast {r : Nat} : (r : Int) * ((2 * long : Nat) : Int) = r * (2 * (long : Int)) := by rw [Int.natCast_mul]; rfl

theorem Matched.means {r : Nat} {σ : State} : Matched k r σ ↔ Blossoms k σ ∧ Rows k σ ∧ Pairs k (dest k (σ.word 11)) σ ∧ Sizes k (r * (2 * long)) σ ∧
    (∀ v : Fin k, v < r → dest k (σ.word 11) v ≠ v) ∧
    ∃ Y, Dual k Y σ ∧ ∀ v, dest k (σ.word 11) v = v → Y v = 0 ∧ ∀ w, 0 < tab k (σ.word 9) v w → w = v := by
  have cast := sizes_cast (r := r)
  constructor
  · intro ⟨mate, low, ⟨Y, R⟩, moved⟩
    exact ⟨R.heights, R.within, ⟨R.row.twice, R.row.tight, R.row.once⟩, ⟨fun u v => by have := R.high u v; fit, fun u v => by have := R.slack u v; fit, low, mate⟩,
      moved, Y, ⟨R.balanced, R.sym, R.diag⟩, fun v e => ⟨R.still v e, R.alone v e⟩⟩
  · intro ⟨H, W, ⟨twice, tight, once⟩, ⟨high, slack, low, mate⟩, moved, Y, ⟨bal, sym, diag⟩, at_free⟩
    exact ⟨mate, low, ⟨Y, H, sym, diag, W, ⟨twice, fun _ => .rfl, tight, once⟩, fun v e => (at_free v e).2, bal, fun v e => (at_free v e).1,
      fun u v => by have := high u v; fit, fun u v => by have := slack u v; fit⟩, moved⟩

theorem Free.means {r : Nat} {σ : State} : Free k r σ ↔ ∃ r' : Fin k, r' = r ∧ dest k (σ.word 11) r' = r' ∧
    Blossoms k σ ∧ Rows k σ ∧ Pairs k (dest k (σ.word 11)) σ ∧ (∀ v : Fin k, v < r → dest k (σ.word 11) v ≠ v) ∧
    ∃ Y, 0 ≤ Y r' ∧ Sizes k (r * (2 * long) + Y r') σ ∧ Dual k Y σ ∧
      ∀ v, dest k (σ.word 11) v = v → v ≠ r' → Y v = 0 ∧ ∀ w, 0 < tab k (σ.word 9) v w → w = v := by
  have cast := sizes_cast (r := r)
  constructor
  · intro ⟨mate, moved, low, r', e, _, Y, H⟩
    have B := H.base
    exact ⟨r', e, B.own, B.heights, B.within, ⟨B.row.twice, B.row.tight, B.row.once⟩, moved, Y, H.pos,
      ⟨fun u v => by have := H.high u v; fit, fun u v => by have := H.slack u v; fit, low, mate⟩, ⟨B.balanced, B.sym, B.diag⟩, fun v e n => ⟨B.still v e n, B.alone v e n⟩⟩
  · intro ⟨r', e, own, H, W, ⟨twice, tight, once⟩, moved, Y, pos, ⟨high, slack, low, mate⟩, ⟨bal, sym, diag⟩, at_free⟩
    refine ⟨mate, moved, low, r', e, fun _ => False, Y, ⟨H, sym, diag, W, own, ⟨twice, fun v => ?_, tight, once⟩, fun v e n => (at_free v e n).2, bal,
      fun v e n => (at_free v e n).1⟩, fun _ q => q.elim, pos, fun u v => by have := high u v; fit, fun u v => by have := slack u v; fit⟩
    exact ⟨fun f => (Classical.em (v = r')).imp id fun n => ⟨n, f⟩, fun q => q.elim (fun q => q ▸ own) (·.2)⟩

/-- The rows of all outer nodes, in a search from `r`. -/
def Rowed (k : Nat) (r : Fin k) (σ : State) : Prop := ∀ u, 1 < col k (σ.word 12) u →
  Pairs k (lines k (σ.word 10) u) σ ∧ (∀ v, lines k (σ.word 10) u v = v ↔ v = u ∨ (v ≠ r ∧ dest k (σ.word 11) v = v)) ∧
  (∀ v, col k (σ.word 12) v = 0 → lines k (σ.word 10) u v = dest k (σ.word 11) v) ∧
  (∀ v, 1 < col k (σ.word 12) v → col k (σ.word 12) (lines k (σ.word 10) u v) = col k (σ.word 12) v ∨ col k (σ.word 12) (lines k (σ.word 10) u v) = 1) ∧
  (∀ v w, 1 < col k (σ.word 12) v → col k (σ.word 12) v = col k (σ.word 12) w → lines k (σ.word 10) u v = v ∨ col k (σ.word 12) (lines k (σ.word 10) u v) = 1 →
    lines k (σ.word 10) u w = w ∨ col k (σ.word 12) (lines k (σ.word 10) u w) = 1 → v = w) ∧
  ∀ v, col k (σ.word 12) v = 1 → 0 < tab k (σ.word 9) v (lines k (σ.word 10) u v) ∨ 1 < col k (σ.word 12) (lines k (σ.word 10) u v)

theorem Searching.means {r : Nat} {σ : State} : Searching k r σ ↔ Free k r σ ∧ ∃ r' : Fin k, r' = r ∧ 1 < col k (σ.word 12) r' ∧
    (∀ u v, 0 < tab k (σ.word 9) u v → col k (σ.word 12) u = col k (σ.word 12) v) ∧ (∀ v, dest k (σ.word 11) v = v → v ≠ r' → col k (σ.word 12) v = 0) ∧
    (∀ x, 1 < col k (σ.word 12) x → ∃ y : Fin k, col k (σ.word 12) x = y + 2 ∧ col k (σ.word 12) y = col k (σ.word 12) x) ∧ Rowed k r' σ ∧
    ∀ v, col k (σ.word 12) v = 1 → ∃ p q, ∀ u, 1 < col k (σ.word 12) u → ∀ x, 0 < tab k (σ.word 9) v x → tab k (σ.word 9) v (lines k (σ.word 10) u x) = 0 →
      col k (σ.word 12) (lines k (σ.word 10) u x) = p ∨ col k (σ.word 12) (lines k (σ.word 10) u x) = q := by
  constructor
  · intro ⟨mate, moved, r', e, U, Y, S⟩
    have T := S.stage
    refine ⟨⟨mate, moved, S.low, r', e, U, Y, S.head⟩, r', e, T.root, T.mark, T.free, S.called, fun u hu => ?_, T.two⟩
    have R := T.row u hu
    refine ⟨⟨R.twice, R.tight, R.once⟩, R.left, T.other u hu, T.outer u hu, fun v w hv eq f g => Classical.byContradiction fun ne => ?_, T.inner u hu⟩
    exact T.leave u hu v w hv eq ne (f.imp id fun q => by fit) (g.imp id fun q => by fit)
  · intro ⟨⟨mate, moved, low, r1, e1, U, Y, H⟩, r', e, root, mark, free, called, rowed, two⟩
    obtain rfl : r1 = r' := Fin.ext (e1.trans e.symm)
    have B := H.base
    refine ⟨mate, moved, r1, e, U, Y, low, ⟨B.heights, B.sym, mark, B.within, root, free, B.alone, fun u hu => ?_, fun u hu v w hv eq ne f g => ?_, fun u hu => (rowed u hu).2.2.2.1,
      fun u hu => (rowed u hu).2.2.2.2.2, fun u hu => (rowed u hu).2.2.1, two⟩, called, H⟩
    · obtain ⟨⟨a, b, c⟩, d, _⟩ := rowed u hu
      exact ⟨a, d, b, c⟩
    · obtain ⟨_, _, _, out, one, _⟩ := rowed u hu
      exact ne (one v w hv eq (f.imp id fun q => (out v hv).resolve_left q) (g.imp id fun q => (out w (eq ▸ hv)).resolve_left fun q' => q (eq ▸ q')))

/-- `Z` is the part of the cycle from `b` on that is known, and `old > 0`. -/
def Cycled (k : Nat) (r a b : Fin k) (Z : Fin k → Prop) (σ : State) : Prop := ¬ Z a ∧ Z b ∧
  (∀ x, Z x → 0 < col k (σ.word 12) x ∧ Z (lines k (σ.word 10) b x) ∧ (∀ y, 0 < tab k (σ.word 9) x y → Z y) ∧
    (1 < col k (σ.word 12) x → ∀ y, col k (σ.word 12) x = col k (σ.word 12) y → Z y)) ∧
  (∀ u, 1 < col k (σ.word 12) u → (∀ x, Z x → col k (σ.word 12) x = 1 → Z (lines k (σ.word 10) u x)) ∧
    ∀ x y, Z x → Z y → lines k (σ.word 10) u x = x ∨ ¬ Z (lines k (σ.word 10) u x) → lines k (σ.word 10) u y = y ∨ ¬ Z (lines k (σ.word 10) u y) → x = y) ∧
  ∀ v, Z v → col k (σ.word 12) v = 1 → Pairs k (lines k (σ.word 10) v) σ ∧
    (∀ x, lines k (σ.word 10) v x = x ↔ x = v ∨ (x ≠ r ∧ dest k (σ.word 11) x = x)) ∧ lines k (σ.word 10) v a = b ∧
    (∀ x, ¬ Z x → x ≠ a → lines k (σ.word 10) v x = lines k (σ.word 10) a x) ∧
    ∀ x, Z x → x ≠ v → Z (lines k (σ.word 10) v x) ∨ lines k (σ.word 10) v x = a ∨ lines k (σ.word 10) v x = lines k (σ.word 10) a x

theorem Around.means {r : Nat} {σ : State} (S : Searching k r σ) (J : Joined k σ) : Around k r σ ↔ ∃ r' a b : Fin k, r' = r ∧ σ.var 44 = a ∧ σ.var 45 = b ∧
    σ.var 68 = σ.word 12 b ∧ ((σ.var 68 = 0 ∧ ∀ x : Fin k, σ.bit 13 x = true ↔ 0 < tab k (σ.word 9) b x) ∨
      (0 < σ.var 68 ∧ Cycled k r' a b (fun x => σ.bit 13 x = true) σ)) := by
  constructor
  · intro ⟨r', a, b, e, va, vb, old, H⟩
    refine ⟨r', a, b, e, va, vb, old, H.imp id fun ⟨z, lacks, C⟩ => ⟨Nat.pos_of_ne_zero z, (fun q => by have q : σ.bit 13 a = true := q; rw [lacks] at q; exact nomatch q), C.has,
      fun x h => ⟨Nat.pos_of_ne_zero (C.reached x h), C.back x h, fun y => C.whole x y h, fun m y => C.outer x y h m⟩,
      fun u hu => ⟨C.inner u hu, fun x y hx hy f g => Classical.byContradiction fun ne => C.leave u hu x y hx hy ne f g⟩, fun v h m => ?_⟩⟩
    have F := C.new v h m
    exact ⟨⟨F.row.twice, F.row.tight, F.row.once⟩, F.row.left, F.over, F.beyond, F.inside⟩
  · intro ⟨r', a, b, e, va, vb, old, H⟩
    obtain ⟨_, _, _, _, _, _, S⟩ := S
    obtain ⟨la, lb, ma, mb, ne, tight⟩ := J
    rw [va] at ma ne tight; rw [vb] at mb ne tight
    refine ⟨r', a, b, e, va, vb, old, H.imp id fun ⟨z, lacks, has, part, outer, inner⟩ => ⟨by fit, by simpa using lacks, ma, ?_, ne.symm, tight, has,
      fun x h => Nat.ne_of_gt (part x h).1, fun x y h m => (part x h).2.2.2 m y, fun x y h => (part x h).2.2.1 y, fun x h => (part x h).2.1,
      fun u hu x y hx hy n f g => n ((outer u hu).2 x y hx hy f g), fun u hu => (outer u hu).1, fun _ _ => rfl, fun v h m => ?_, S.stage.within⟩⟩
    · show 2 ≤ σ.word 12 b; fit
    · obtain ⟨⟨p, q, o⟩, left, over, beyond, inside⟩ := inner v h m
      exact ⟨⟨p, left, q, o⟩, beyond, over, inside⟩

/-- During a search, `r` is free. -/
theorem Searching.free {r : Nat} {σ : State} (h : Searching k r σ) : Free k r σ := (Searching.means.1 h).1

/-- Both. -/
def Also (P Q : State → Prop) : State → Prop := fun σ => P σ ∧ Q σ
/-- One of the two. -/
def Either (P Q : State → Prop) : State → Prop := fun σ => P σ ∨ Q σ
/-- If the first holds, the second does. -/
def Then (P Q : State → Prop) : State → Prop := fun σ => P σ → Q σ
/-- A variable has this value. -/
def Is (x v : Nat) : State → Prop := fun σ => σ.var x = v
/-- The number of a turn is less than that of all turns. -/
def Below (i k : Nat) : State → Prop := fun _ => i < k
/-- from = node[i] -/
def From (i : Nat) : State → Prop := fun σ => σ.var 10 = σ.word 3 i

/-! ## What each assertion speaks about -/

section
variable {B : Board} {P Q : State → Prop} {l : List Name}

/-- `P` does not speak about these names. -/
def Keep (l : List Name) (P : State → Prop) : Prop := ∀ σ τ, But l σ τ → P σ → P τ


omit [Limits] in
theorem _root_.DecoderProof.IR.Named.But.symm {σ τ : State} (h : But l σ τ) : But l τ σ :=
  ⟨fun x o => (h.var x o).symm, fun a o => (h.word a o).symm, fun a o => (h.bit a o).symm, h.rest.symm, fun o => (h.turns o).symm⟩

omit [Limits] in
theorem Keep.also (h : Keep l P) (h' : Keep l Q) : Keep l (Also P Q) := fun σ τ b i => ⟨h σ τ b i.1, h' σ τ b i.2⟩
omit [Limits] in
theorem Keep.either (h : Keep l P) (h' : Keep l Q) : Keep l (Either P Q) := fun σ τ b i => i.elim (fun i => .inl (h σ τ b i)) fun i => .inr (h' σ τ b i)
omit [Limits] in
theorem Keep.then (h : Keep l P) (h' : Keep l Q) : Keep l (Then P Q) := fun σ τ b i j => h' σ τ b (i (h τ σ b.symm j))
omit [Limits] in
theorem Keep.is {x v : Nat} (h : .var x ∉ l) : Keep l (Is x v) := fun _ _ b i => (b.var x h).trans i
omit [Limits] in
theorem Keep.below {i k : Nat} : Keep l (Below i k) := fun _ _ _ i => i
omit [Limits] in
theorem Keep.start {i : Nat} (h : .var 10 ∉ l) (h' : .word 3 ∉ l) : Keep l (From i) := fun _ _ b e => by unfold From at *; rw [b.var _ h, b.word _ h']; exact e

variable {s k i r : Nat}
theorem Keep.given (h : .bit 0 ∉ l) (h1 : .word 8 ∉ l) (h2 : .word 9 ∉ l) (h3 : .word 10 ∉ l) : Keep l (Given s) := fun _ _ b i => by
  unfold Given at *; rw [b.bit _ h, b.word _ h1, b.word _ h2, b.word _ h3]; exact i
omit [Limits] in
theorem Keep.ends (h : .word 1 ∉ l) (h' : .word 2 ∉ l) : Keep l (Ends B) := fun _ _ b i => by unfold Ends at *; rw [b.word _ h, b.word _ h']; exact i
theorem Keep.listing (h : .var 5 ∉ l) (h' : .word 3 ∉ l) : Keep l (Listing B s k) := fun _ _ b i => by unfold Listing at *; rw [b.var _ h, b.word _ h']; exact i
theorem Keep.cleared (h : .var 10 ∉ l) (h1 : .word 4 ∉ l) (h2 : .word 5 ∉ l) : Keep l (Cleared B) := fun _ _ b i => by
  unfold Cleared at *; rw [b.var _ h, b.word _ h1, b.word _ h2]; exact i
omit [Limits] in
theorem Keep.settled (h : .word 4 ∉ l) : Keep l (Settled B) := fun _ _ b i => by unfold Settled at *; rw [b.word _ h]; exact i
theorem Keep.alone (h1 : .word 6 ∉ l) (h2 : .word 8 ∉ l) (h3 : .word 9 ∉ l) (h4 : .word 10 ∉ l) (h5 : .word 11 ∉ l) : Keep l (Alone k i) := fun _ _ b i => by
  unfold Alone at *; rw [b.word _ h1, b.word _ h2, b.word _ h3, b.word _ h4, b.word _ h5]; exact i
theorem Keep.matched (h1 : .word 6 ∉ l) (h2 : .word 8 ∉ l) (h3 : .word 9 ∉ l) (h4 : .word 10 ∉ l) (h5 : .word 11 ∉ l) : Keep l (Matched k r) := fun _ _ b i => by
  unfold Matched at *; rw [b.word _ h1, b.word _ h2, b.word _ h3, b.word _ h4, b.word _ h5]; exact i
theorem Keep.free (h1 : .word 6 ∉ l) (h2 : .word 8 ∉ l) (h3 : .word 9 ∉ l) (h4 : .word 10 ∉ l) (h5 : .word 11 ∉ l) : Keep l (Free k r) := fun _ _ b i => by
  unfold Free at *; rw [b.word _ h1, b.word _ h2, b.word _ h3, b.word _ h4, b.word _ h5]; exact i
theorem Keep.searching (h1 : .word 6 ∉ l) (h2 : .word 8 ∉ l) (h3 : .word 9 ∉ l) (h4 : .word 10 ∉ l) (h5 : .word 11 ∉ l) (h6 : .word 12 ∉ l) : Keep l (Searching k r) := by
  intro _ _ b ⟨low, moved, r', e, U, Y, S⟩
  refine ⟨?_, ?_, r', e, U, Y, ?_, ?_, ?_, ?_⟩
  · rw [b.word _ h5]; exact low
  · rw [b.word _ h5]; exact moved
  · rw [b.word _ h4]; exact S.low
  · rw [b.word _ h2, b.word _ h3, b.word _ h4, b.word _ h5, b.word _ h6]; exact S.stage
  · rw [b.word _ h6]; exact S.called
  · rw [b.word _ h1, b.word _ h2, b.word _ h3, b.word _ h4, b.word _ h5]; exact S.head
theorem Keep.least (h1 : .word 9 ∉ l) (h2 : .word 8 ∉ l) (h3 : .word 12 ∉ l) (h4 : .var 43 ∉ l) (h5 : .var 44 ∉ l) (h6 : .var 45 ∉ l) (h7 : .var 42 ∉ l) :
    Keep l (Least k) := fun _ _ b i => by
  unfold Least at *; rw [b.word _ h1, b.word _ h2, b.word _ h3, b.var _ h4, b.var _ h5, b.var _ h6, b.var _ h7]; exact i
theorem Keep.joined (h1 : .word 8 ∉ l) (h2 : .word 12 ∉ l) (h3 : .var 44 ∉ l) (h4 : .var 45 ∉ l) : Keep l (Joined k) := by
  intro _ _ b ⟨x, y, z, u, v, w⟩
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ <;> simp only [b.word _ h1, b.word _ h2, b.var _ h3, b.var _ h4] <;> assumption
theorem Keep.side (h1 : .word 9 ∉ l) (h2 : .word 12 ∉ l) (h3 : .bit 13 ∉ l) (h4 : .var 45 ∉ l) (h5 : .var 68 ∉ l) : Keep l (Side k) := fun _ _ b i => by
  unfold Side at *; rw [b.word _ h1, b.word _ h2, b.bit _ h3, b.var _ h4, b.var _ h5]; exact i
theorem Keep.around (h1 : .word 8 ∉ l) (h2 : .word 9 ∉ l) (h3 : .word 10 ∉ l) (h4 : .word 11 ∉ l) (h5 : .word 12 ∉ l) (h6 : .bit 13 ∉ l) (h7 : .var 44 ∉ l)
    (h8 : .var 45 ∉ l) (h9 : .var 68 ∉ l) : Keep l (Around k r) := fun _ _ b i => by
  unfold Around at *; rw [b.word _ h1, b.word _ h2, b.word _ h3, b.word _ h4, b.word _ h5, b.bit _ h6, b.var _ h7, b.var _ h8, b.var _ h9]; exact i
omit [Limits] in
theorem Keep.lightest (h : .var 0 ∉ l) : Keep l (Lightest B s) := fun _ _ b i => by unfold Lightest at *; rw [b.var _ h]; exact i
variable [B.Good]
theorem Keep.reached (h : .var 10 ∉ l) (h1 : .word 4 ∉ l) (h2 : .word 5 ∉ l) : Keep l (Reached B) := fun _ _ b i => by
  unfold Reached at *; rw [b.var _ h, b.word _ h1, b.word _ h2]; exact i
theorem Keep.costs (h : .word 3 ∉ l) (h1 : .word 6 ∉ l) (h2 : .word 7 ∉ l) : Keep l (Costs B k i) := fun _ _ b i => by
  unfold Costs at *; rw [b.word _ h, b.word _ h1, b.word _ h2]; exact i

/-- No name of the list is in the assertion. -/
macro "kept" : tactic => `(tactic| (
  with_reducible repeat' first
    | apply Keep.also | apply Keep.either | apply Keep.then | apply Keep.below | apply Keep.is | apply Keep.start | apply Keep.given | apply Keep.ends
    | apply Keep.listing | apply Keep.cleared | apply Keep.settled | apply Keep.alone | apply Keep.matched | apply Keep.free | apply Keep.searching
    | apply Keep.least | apply Keep.joined | apply Keep.side | apply Keep.around | apply Keep.lightest | apply Keep.reached | apply Keep.costs
  all_goals names))
end

end DecoderProof.IR.Named.Blossom
