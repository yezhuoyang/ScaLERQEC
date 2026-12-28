import DecoderProof.BlossomAnswer
/-!
# Matching: the derivation, line by line

`{ P } p { Q }` is `Holds`, with a number: so many turns are enough for the loops of `p`.  The assertions have names, and the description of each one is
its formula in the words of the program.  `derivation` puts the lines `line_1` to `line_5` together with the rule for sequences.  `line_3_1` and so on are
what holds before and after the parts of the loops.  Python prints this file: see `derived` of the decoder.
-/
namespace DecoderProof.IR.Named.Blossom
open Rows Net
variable (B : Board) [good : B.Good] (s : Nat)

/-- `{ P } p { Q }`: if `P` holds before the commands `p`, then `Q` holds after them, and the loops take at most `n` turns together.  With `sure`, `n` turns
must be left, and then no check fails.  Without `sure`, nothing is said about a run in which a check fails or a limit is reached. -/
def Holds (sure : Bool) (n : Nat) (P : State → Prop) (p : List Cmd) (Q : State → Prop) : Prop :=
  ∀ σ, P σ → (sure = true → n ≤ σ.turns) → wlp B sure (seqs p) (fun τ => Q τ ∧ (sure = true → σ.turns ≤ τ.turns + n)) σ

variable {B} {sure : Bool} {n m : Nat} {P P' Q Q' R : State → Prop} {p q : List Cmd}

omit good in
/-- **H-seq**: the turns of both parts are added. -/
theorem H_seq {B : Board} (h : Holds B sure n P p R) (h' : Holds B sure m R q Q) : Holds B sure (n + m) P (p ++ q) Q := fun σ i enough =>
  wlp_seqs.2 (wlp_mono (fun τ ⟨r, left⟩ => wlp_mono (fun υ ⟨a, l⟩ => ⟨a, fun y => by have := left y; have := l y; omega⟩)
    (h' τ r fun y => by have := left y; have := enough y; omega)) (h σ i fun y => by have := enough y; omega))

omit good in
/-- **H-weaken**, also for the number of turns. -/
theorem H_weaken {B : Board} (h : Holds B sure n P p Q) (before : ∀ σ, P' σ → P σ) (after : ∀ σ, Q σ → Q' σ) (le : sure = true → n ≤ m) :
    Holds B sure m P' p Q' := fun σ i enough =>
  wlp_mono (fun _ ⟨a, l⟩ => ⟨after _ a, fun y => by have := l y; have := le y; omega⟩) (h σ (before σ i) fun y => by have := enough y; have := le y; omega)

/-! ## What holds between the lines

The description of a definition is its formula, in the words of the program. -/

section
variable (B : Board) [good : B.Good] (s : Nat)

/-- Given: s is the syndrome, and slack, high and row are 0 everywhere -/
def Given (σ : State) : Prop := σ.bit 0 = s.testBit ∧ ∀ i, σ.word 8 i = 0 ∧ σ.word 9 i = 0 ∧ σ.word 10 i = 0

/-- Ends: one[e] and two[e] are the ends of the edge e, for e < g.edges; the node g.detectors is the boundary -/
def Ends (σ : State) : Prop := ∀ e < B.graph.length, σ.word 1 e = B.one e ∧ σ.word 2 e = B.two e

/-- Listing: node[0], …, node[k − 1] are the detectors d with s[d] = 1, and the boundary if their number is odd -/
def Listing (k : Nat) (σ : State) : Prop := σ.var 5 = k ∧ Nodes B s k (σ.word 3)

/-- Cleared: far[from] = 0, way[from] = 0, and far[v] = 2²³ for all other nodes v -/
def Cleared (σ : State) : Prop := σ.var 10 ≤ B.detectors ∧ σ.word 4 (σ.var 10) = 0 ∧ σ.word 5 (σ.var 10) = 0 ∧ ∀ v ≤ B.detectors, v ≠ σ.var 10 → σ.word 4 v = 8388608

/-- Reached: far[from] = 0, and ∀ v: far[v] = 2²³, or way[v] = L(P) for a path P from `from` to v with weight(P) ≤ far[v] -/
def Reached (σ : State) : Prop := σ.var 10 ≤ B.detectors ∧ B.Near 8388608 (σ.var 10) (σ.word 4) (σ.word 5)

/-- Settled: ∀ e < g.edges: far[one[e]] and far[two[e]] differ by at most g.weight[e] -/
def Settled (σ : State) : Prop := B.Slow (σ.word 4)

/-- Costs(i): ∀ u < i, u < v < k: cost[u, v] = weight(P) and flips[u, v] = L(P) for a lightest path P
from node[u] to node[v], or cost[u, v] = 2²³ and no path is lighter -/
def Costs (k i : Nat) (σ : State) : Prop :=
  ∀ u v, u < i → u < v → v < k → Cost B 8388608 (σ.word 3 u) (σ.word 3 v) (σ.word 6 (64 * u + v)) (σ.word 7 (64 * u + v))

/-- Alone(i): ∀ u < i: mate[u] = u, row[u, u] = u, high[u, u] = 1, and slack[u, v] = slack[v, u] = 2·cost[u, v] for u < v < k;
all other entries of row, high and slack are 0 -/
def Alone (k i : Nat) (σ : State) : Prop :=
  (∀ u v, u < k → v < k → σ.word 8 (64 * u + v) = if u < v ∧ u < i then 2 * σ.word 6 (64 * u + v) else if v < u ∧ v < i then 2 * σ.word 6 (64 * v + u) else 0) ∧
  (∀ u v, u < k → v < k → σ.word 9 (64 * u + v) = if u = v ∧ u < i then 1 else 0) ∧
  (∀ u v, u < k → v < k → σ.word 10 (64 * u + v) = if u = v ∧ u < i then u else 0) ∧ ∀ u, u < i → σ.word 11 u = u

/-- Blossoms: high[u, v] = high[v, u], high[v, v] > 0, and min(high[u, v], high[v, w]) ≤ high[u, w] for u ≠ w;
the blossom of v is all nodes w with high[v, w] > 0 -/
def Blossoms (k : Nat) (σ : State) : Prop := Heights (tab k (σ.word 9))

/-- Pairs(f): f[f[v]] = v and slack[v, f[v]] = 0;
and high[v, w] ≤ max(h[v], h[w]) for v ≠ w, where h[v] = high[v, f[v]], or 0 if f[v] = v -/
def Pairs (k : Nat) (f : Map k) (σ : State) : Prop := (∀ v, f (f v) = v) ∧ (∀ v, tab k (σ.word 8) v (f v) = 0) ∧
  ∀ v w, v ≠ w → tab k (σ.word 9) v w ≤ max (held (tab k (σ.word 9)) f v) (held (tab k (σ.word 9)) f w)

/-- Rows: row[v, ·] does this for the nodes in the blossom of v, and v is the only one of them with row[v, v] = v -/
def Rows (k : Nat) (σ : State) : Prop := ∀ v, Within (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (σ.word 10) v) v

/-- Dual(Y): 2·cost[u, v] + 2·high[u, v] = slack[u, v] + Y[u] + Y[v] for u ≠ v -/
def Dual (k : Nat) (Y : Fin k → Int) (σ : State) : Prop := Balanced (prices k (σ.word 6)) (tab k (σ.word 8)) (tab k (σ.word 9)) Y

/-- Matched(r): Blossoms ∧ Rows ∧ Pairs(mate) ∧ ∃ Y: Dual(Y), and for each v with mate[v] = v:
Y[v] = 0 and the blossom of v is only v; and mate[v] ≠ v for v < r -/
def Matched (k r : Nat) (σ : State) : Prop := (∀ x < k, σ.word 11 x < k) ∧ Low k (σ.word 10) ∧
  (∃ Y, Rest 8388608 (r * (2 * 8388608)) (prices k (σ.word 6)) (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (σ.word 10)) (dest k (σ.word 11)) Y) ∧
  ∀ v : Fin k, v < r → dest k (σ.word 11) v ≠ v

/-- Free(r): mate[r] = r, and all else as in Matched(r), but the blossom of r can have more nodes, and Y[r] ≥ 0 -/
def Free (k r : Nat) (σ : State) : Prop := (∀ x < k, σ.word 11 x < k) ∧ (∀ v : Fin k, v < r → dest k (σ.word 11) v ≠ v) ∧ Low k (σ.word 10) ∧
  ∃ r' : Fin k, r' = r ∧ ∃ U Y, Head 8388608 (r * (2 * 8388608)) (prices k (σ.word 6)) (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (σ.word 10))
    (dest k (σ.word 11)) r' U Y

/-- Searching(r): Free(r) ∧ mark[r] > 1, all nodes of a blossom have the same mark, and for each u with mark[u] > 1:
Pairs(row[u, ·]), and row[u, v] = v just for v = u and for v ≠ r with mate[v] = v -/
def Searching (k r : Nat) (σ : State) : Prop := (∀ x < k, σ.word 11 x < k) ∧ (∀ v : Fin k, v < r → dest k (σ.word 11) v ≠ v) ∧
  ∃ r' : Fin k, r' = r ∧ ∃ U Y, Seek 8388608 (r * (2 * 8388608)) (prices k (σ.word 6)) (dest k (σ.word 11)) r' U Y σ

/-- Least: least is the minimum of high[u, v] for mark[u] = 1, u ≠ v, high[u, v] > 0, and of
slack[u, v] >> (mark[v] > 1) for mark[u] > 1, mark[v] ≠ 1, mark[u] ≠ mark[v], or 0xffffffff if there is none;
it is one of the first if opened, and otherwise that of a and b -/
def Least (k : Nat) (σ : State) : Prop :=
  Scanned (σ.word 9) (σ.word 8) (σ.word 12) k (fun _ _ => True) (fun _ _ => True) (σ.var 43) (σ.var 44) (σ.var 45) (σ.var 42)

/-- Joined: slack[a, b] = 0, mark[a] > 1, mark[b] ≠ 1 and mark[b] ≠ mark[a] -/
def Joined (k : Nat) (σ : State) : Prop := Tight k (σ.var 44) (σ.var 45) σ

/-- Side: old = mark[b], and side[x] = (high[b, x] > 0 ∨ (old > 0 ∧ mark[x] = old)) for x < k -/
def Side (k : Nat) (σ : State) : Prop := σ.var 68 = σ.word 12 (σ.var 45) ∧
  ∀ x < k, σ.bit 13 x = decide (0 < σ.word 9 (64 * σ.var 45 + x) ∨ (0 < σ.var 68 ∧ σ.word 12 x = σ.var 68))

/-- Lightest: c = L(C) for a set C of edges with ∂C = s, and weight(C) ≤ weight(T) for each T with ∂T = s -/
def Lightest (σ : State) : Prop := ∃ x, B.graph.Best s x ∧ B.graph.observables x = σ.var 0

end
variable {k K : Nat}

omit good in
theorem Matched.means {r : Nat} {σ : State} (h : Matched k r σ) : Blossoms k σ ∧ Rows k σ ∧ Pairs k (dest k (σ.word 11)) σ ∧
    ∃ Y, Dual k Y σ ∧ ∀ v, dest k (σ.word 11) v = v → Y v = 0 ∧ ∀ w, 0 < tab k (σ.word 9) v w → w = v := by
  obtain ⟨_, _, ⟨Y, R⟩, _⟩ := h
  exact ⟨R.heights, R.within, ⟨R.row.twice, R.row.tight, R.row.once⟩, Y, R.balanced, fun v e => ⟨R.still v e, R.alone v e⟩⟩

omit good in
theorem Free.means {r : Nat} {σ : State} (h : Free k r σ) : Blossoms k σ ∧ Rows k σ ∧ Pairs k (dest k (σ.word 11)) σ ∧ ∃ r' : Fin k, r' = r ∧
    dest k (σ.word 11) r' = r' ∧ ∃ Y, Dual k Y σ ∧ 0 ≤ Y r' ∧ ∀ v, dest k (σ.word 11) v = v → v ≠ r' → Y v = 0 ∧ ∀ w, 0 < tab k (σ.word 9) v w → w = v := by
  obtain ⟨_, _, _, r', e, _, Y, H⟩ := h
  have B := H.base
  exact ⟨B.heights, B.within, ⟨B.row.twice, B.row.tight, B.row.once⟩, r', e, B.own, Y, B.balanced, H.pos, fun v e n => ⟨B.still v e n, B.alone v e n⟩⟩

omit good in
theorem Searching.means {r : Nat} {σ : State} (h : Searching k r σ) : Free k r σ ∧ (∀ u v : Fin k, 0 < tab k (σ.word 9) u v → col k (σ.word 12) u = col k (σ.word 12) v) ∧
    ∃ r' : Fin k, r' = r ∧ 1 < col k (σ.word 12) r' ∧ ∀ u, 1 < col k (σ.word 12) u → Pairs k (lines k (σ.word 10) u) σ ∧
      ∀ v, lines k (σ.word 10) u v = v ↔ v = u ∨ (v ≠ r' ∧ dest k (σ.word 11) v = v) := by
  obtain ⟨low, moved, r', e, U, Y, S⟩ := h
  exact ⟨⟨low, moved, S.low, r', e, U, Y, S.head⟩, S.stage.mark, r', e, S.stage.root, fun u hu =>
    have R := S.stage.row u hu
    ⟨⟨R.twice, R.tight, R.once⟩, R.left⟩⟩

/-- Both. -/
def Also (P Q : State → Prop) : State → Prop := fun σ => P σ ∧ Q σ
@[inherit_doc] local infixr:35 " & " => Also
/-- One of the two. -/
def Either (P Q : State → Prop) : State → Prop := fun σ => P σ ∨ Q σ
@[inherit_doc] local infixr:30 " | " => Either
/-- If the first holds, the second does. -/
def Then (P Q : State → Prop) : State → Prop := fun σ => P σ → Q σ
@[inherit_doc] local infixr:25 " ⇒ " => Then
/-- A variable has this value. -/
def Is (x v : Nat) : State → Prop := fun σ => σ.var x = v
/-- The number of a turn is less than that of all turns. -/
def Below (i k : Nat) : State → Prop := fun _ => i < k
/-- from = node[i] -/
def From (i : Nat) : State → Prop := fun σ => σ.var 10 = σ.word 3 i

/-! ## The lines -/

def part_1 : List Cmd := [.set 1 (.num 0), ends]
def part_2 : List Cmd := [.set 5 (.num 0), .set 6 (.num 0), fired, .ite (.op .«and» (.var 5) (.num 1))
  (seqs [.check (.op .ltu (.var 5) (.num 64)), .word 3 (.var 5) (.size .detectors), .set 5 (.op .add (.var 5) (.num 1))]) .skip]
def part_3 : List Cmd := [.set 8 (.var 5), .set 7 (.num 0), .set 9 (.num 64), paths]
def part_4 : List Cmd := [.set 31 (.var 5), .set 30 (.num 0), .set 32 (.num 64), stages]
def part_5 : List Cmd := [.set 126 (.num 0), .set 128 (.var 5), .set 127 (.num 0), .set 129 (.num 64), answer, .set 0 (.var 126)]

omit good in
theorem line_1 (suits : Suits B) : Holds B sure (B.graph.length * 3) (Given s) part_1 (Given s & Ends B) := by
  intro σ ⟨b, empty⟩ enough
  refine step_seqs.2 (step_set.2 (step_one.2 (part (need := B.graph.length * 3) (Ends B) (fun _ _ h => h)
    (fun n hn => ends_right suits rfl hn fun τ _ w l => ⟨w, l⟩) enough fun τ same w l => ⟨⟨⟨(same.bit 0 (by decide)).trans b, fun i => ?_⟩, w⟩, l⟩)))
  rw [same.word 8 (by decide), same.word 9 (by decide), same.word 10 (by decide)]; exact empty i

omit good in
theorem line_2 (suits : Suits B) (even : K % 2 = 0) (most : K ≤ 64) (few : sure = true → ones B s ≤ K) :
    Holds B sure B.detectors (Given s & Ends B) part_2 fun σ => ∃ k, (sure = true → k ≤ K) ∧ (Given s & Ends B & Listing B s k) σ := by
  intro σ ⟨⟨b, empty⟩, ends⟩ enough
  refine step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (fired_right suits rfl rfl (fun h => ?_) enough fun τ same L k64 l => ?_)))))
  · show (tot B.detectors fun v => (σ.bit 0 v).toNat) ≤ 64
    rw [b]; exact Nat.le_trans (few h) most
  have L : Listed s.testBit B.detectors (τ.var 5) (τ.word 3) := by rw [← b]; exact L
  have l : sure = true → σ.turns ≤ τ.turns + B.detectors := l
  have given : Given s τ := ⟨(same.bit 0 (by decide)).trans b, fun i => by
    rw [same.word 8 (by decide), same.word 9 (by decide), same.word 10 (by decide)]; exact empty i⟩
  have ends : Ends B τ := by unfold Ends; rw [same.word 1 (by decide), same.word 2 (by decide)]; exact ends
  have fired : sure = true → τ.var 5 ≤ K := fun h => by rw [L.count]; exact few h
  have val : (Val.op .and (.var 5) (.num 1)).val B τ = τ.var 5 % 2 := by
    show Op.eval .and (τ.var 5) 1 = _
    rw [op_and, Nat.and_one_is_mod]
  refine step_one.2 (step_ite.2 ⟨fun is => ?_, fun is => ?_⟩)
  · rw [val] at is
    have is : τ.var 5 % 2 = 1 := by omega
    have next : (τ.var 5 + 1) % size = τ.var 5 + 1 := Nat.mod_eq_of_lt (by rw [show size = 4294967296 from rfl]; omega)
    refine step_seqs.2 (step_check_if.2 ⟨fun h => yes.2 (show τ.var 5 < 64 by have := fired h; omega), fun lt => step_seqs.2 (step_word.2 (step_one.2 (step_set.2 ?_)))⟩)
    have lt : τ.var 5 < 64 := yes.1 lt
    refine ⟨⟨τ.var 5 + 1, fun h => by have := fired h; omega, given, ends, ?_, Nodes.rim L k64 is fun i => ?_⟩, l⟩
    · show Op.eval .add (τ.var 5) 1 = _
      rw [op_add]; exact next
    · show put τ.word 3 (τ.var 5) B.detectors 3 i = _
      simp only [put, true_and]
  · rw [val] at is
    exact step_skip.2 ⟨⟨_, fired, given, ends, rfl, Nodes.of L k64 is⟩, l⟩

theorem line_3 (suits : Suits B) : Holds B sure (k * (sweep B k + 1)) (Given s & Ends B & Listing B s k) part_3
    (Listing B s k & Costs B k k & Matched k 0) := by
  intro σ ⟨⟨_, empty⟩, ends, vk, nodes⟩ enough
  refine step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_one.2 (part (need := k * (sweep B k + 1))
    (fun τ => Priced B k k (σ.word 3) (τ.word 6) (τ.word 7) (τ.word 8) (τ.word 9) (τ.word 10) (τ.word 11)) (fun _ _ h => h)
    (fun n hn => paths_right suits nodes.few rfl vk rfl vk nodes.low ends empty hn fun τ _ P l => ⟨P, l⟩) enough fun τ same P l => ⟨⟨?_, ?_, ?_⟩, l⟩)))))))
  · exact ⟨(same.var 5 (by decide)).trans vk, by rw [same.word 3 (by decide)]; exact nodes⟩
  · unfold Costs; rw [same.word 3 (by decide)]; exact P.cost
  · exact ⟨fun x hx => by rw [P.mate x hx]; exact hx, fun u v hu hv => by rw [P.row u v hu hv]; split <;> omega,
      ⟨_, by rw [Nat.zero_mul]; exact P.rest⟩, fun v l => absurd l (Nat.not_lt_zero _)⟩

theorem prices_low {k : Nat} {σ : State} (costs : Costs B k k σ) (u v : Fin k) : prices k (σ.word 6) u v ≤ 8388608 := by
  unfold prices; split
  · exact (costs u v u.isLt ‹_› v.isLt).low
  · split
    · exact (costs v u v.isLt ‹_› u.isLt).low
    · exact Nat.zero_le _

omit good in
/-- What holds after a search in which `r` has got a partner. -/
theorem Found.matched {k r : Nat} {r' : Fin k} (e : r' = r) {σ τ : State} (moved : ∀ v : Fin k, v < r → dest k (σ.word 11) v ≠ v) (w6 : τ.word 6 = σ.word 6)
    (F : Found 8388608 (r * (2 * 8388608)) (prices k (σ.word 6)) (dest k (σ.word 11)) r' τ) : Matched k (r + 1) τ := by
  refine ⟨F.mate, F.low, ?_, fun v l h => ?_⟩
  · rw [w6, Nat.add_mul, Nat.one_mul]; exact F.rest
  · by_cases q : v < r
    · exact moved v q (F.more v h)
    · have : v = r' := Fin.ext (by omega)
      subst this; exact F.now h

theorem line_4 : Holds B sure (k / 2 * (k * reach k) + k) (Listing B s k & Costs B k k & Matched k 0) part_4
    (Listing B s k & Costs B k k & Matched k k) := by
  intro σ ⟨⟨vk, nodes⟩, costs, low, rows, ⟨Y, R⟩, _⟩ enough
  have least := prices_low costs
  rw [Nat.zero_mul] at R
  refine step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_one.2 (part (need := k / 2 * (k * reach k) + k)
    (fun τ => (∀ x < k, τ.word 11 x < k) ∧ Low k (τ.word 10) ∧ (∃ Y, Rest 8388608 (k * (2 * 8388608)) (prices k (σ.word 6)) (tab k (τ.word 8)) (tab k (τ.word 9))
      (lines k (τ.word 10)) (dest k (τ.word 11)) Y) ∧ ∀ v, dest k (τ.word 11) v ≠ v) (fun _ _ h => h)
    (fun n hn => stages_right nodes.few nodes.even prices_sym least (Nat.le_refl _) rfl vk rfl vk low rows ⟨_, R⟩ hn fun τ _ low rows R moved l => ⟨⟨low, rows, R, moved⟩, l⟩)
    enough fun τ same ⟨low, rows, R, moved⟩ l => ⟨⟨?_, ?_, low, rows, ?_, fun v _ => moved v⟩, l⟩)))))))
  · exact ⟨(same.var 5 (by decide)).trans vk, by rw [same.word 3 (by decide)]; exact nodes⟩
  · unfold Costs; rw [same.word 3 (by decide), same.word 6 (by decide), same.word 7 (by decide)]; exact costs
  · rw [same.word 6 (by decide)]; exact R

theorem line_5 (suits : Suits B) (small : s < 2 ^ B.detectors) (light : sure = true → ∃ T, B.graph.syndrome T = s ∧ B.graph.weight T < 8388608) :
    Holds B sure k (Listing B s k & Costs B k k & Matched k k) part_5 (Lightest B s) := by
  intro σ ⟨⟨vk, nodes⟩, costs, low, _, ⟨Y, R⟩, moved⟩ enough
  have moved (v : Fin k) : dest k (σ.word 11) v ≠ v := moved v v.isLt
  have least {y : Choice} (same : B.graph.syndrome y = s) := bound suits.pairs nodes (fun u v uv hv => costs u v (by omega) uv hv) R moved same
  refine step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_seqs.2 (wlp_mono (fun τ h => step_one.2 (step_set.2 h))
    (answer_right (M := dest k (σ.word 11)) nodes.few R.row.twice moved (fun v => (dest_low low v).symm) nodes.one (fun u v uv hv => costs u v (by omega) uv hv)
      rfl vk rfl rfl (fun h v => ?_) enough fun τ x odd' le obs l => ⟨?_, l⟩))))))))))
  · obtain ⟨T, same, few⟩ := light h
    have := least same
    have two := two_le_total (φ := fun v => (prices k (σ.word 6) v (dest k (σ.word 11) v) : Int)) (fun _ => Int.natCast_nonneg _) (moved v).symm
    simp only [R.row.twice, prices_sym (dest k (σ.word 11) v) v] at two
    show prices k (σ.word 6) v (dest k (σ.word 11) v) < _
    omega
  · have sees (v : Nat) (hv : v ≤ B.detectors) : B.net.sees x v = odd B s v := by
      have a := odd' v hv; have b := nodes.all v hv
      have : B.net.sees x v = true ↔ odd B s v = true := a.trans (Iff.trans ⟨fun ⟨i, e⟩ => ⟨i, i.isLt, e⟩, fun ⟨i, hi, e⟩ => ⟨⟨i, hi⟩, e⟩⟩ b.symm)
      cases p : B.net.sees x v <;> cases q : odd B s v <;> simp_all
    refine ⟨x, ⟨syndrome_odd suits.pairs small sees, fun y same => ?_⟩, obs⟩
    have := least same
    have le : (2 * B.graph.weight x : Int) ≤ total fun v => (prices k (σ.word 6) v (dest k (σ.word 11) v) : Int) := le
    omega

omit good in
/-- **H-exists**: for each `k` alone. -/
theorem H_exists {B : Board} {P : Nat → State → Prop} (h : ∀ k, (sure = true → k ≤ K) → Holds B sure n (P k) p Q) :
    Holds B sure n (fun σ => ∃ k, (sure = true → k ≤ K) ∧ P k σ) p Q := fun σ ⟨k, le, i⟩ => h k le σ i

/-- **The derivation.**  `K` is even and at most 64.  If at most `K` detectors fired, and some correction is lighter than 2²³, no check fails and the turns
are enough (`sure`). -/
theorem derivation (suits : Suits B) (small : s < 2 ^ B.detectors) (even : K % 2 = 0) (most : K ≤ 64) (few : sure = true → ones B s ≤ K)
    (light : sure = true → ∃ T, B.graph.syndrome T = s ∧ B.graph.weight T < 8388608) :
    Holds B sure (needs B K) (Given s) cmd.body (Lightest B s) :=
  H_weaken (m := needs B K) (H_seq (line_1 s suits) (H_seq (line_2 s suits even most few) (H_exists fun k le =>
    H_weaken (H_seq (line_3 s suits) (H_seq (line_4 s) (line_5 s suits small light))) (fun _ h => h) (fun _ h => h) fun y =>
      Nat.le_trans (Nat.le_of_eq (by unfold work; omega)) (work_le (B := B) (le y))))) (fun _ h => h) (fun _ h => h) fun _ => Nat.le_of_eq (by unfold needs; omega)

/-- **The whole program**, for a graph with at most two ends at each edge.  With each answer there are edges with this syndrome that flip just these
observables, and no edges with this syndrome are lighter.  With `sure` there is an answer: at most `K` detectors fired, and some correction is lighter
than 2²³.  `K` is even and at most 64. -/
theorem right {turns : Nat} (most : K ≤ 64) (even : K % 2 = 0) (suits : Suits B) (small : s < 2 ^ B.detectors)
    (few : sure = true → ones B s ≤ K ∧ ∃ T, B.graph.syndrome T = s ∧ B.graph.weight T < 8388608) (enough : sure = true → needs B K ≤ turns) :
    wlp B sure cmd (fun τ => ∃ x, B.graph.Best s x ∧ B.graph.observables x = τ.var 0) (start s turns) :=
  wlp_mono (fun _ h => h.1) (derivation s suits small even most (fun h => (few h).1) (fun h => (few h).2) (start s turns)
    ⟨funext fun i => by simp [start], fun _ => ⟨rfl, rfl, rfl⟩⟩ enough)

/-! ## The lines inside of the loops

`k` is the number of nodes, `i` and `r` are the numbers of the loops.  These are the steps of `paths_right` and `stages_right`, which prove the lines 3 and 4. -/

variable {i r : Nat}

omit good in
theorem line_3_1 (suits : Suits B) : Holds B true (B.detectors + 1) (Listing B s k & Is 7 i & Below i k) (paths.body.take 8) (Cleared B & From i) := by
  intro σ ⟨⟨vk, nodes⟩, vi, hi⟩ enough
  have hi : i < k := hi
  have := suits.detectors
  have few := nodes.few
  have sz : size = 4294967296 := rfl
  have node := nodes.low i hi
  simp only [paths.body, List.take]
  run paths.body
  rw [show σ.var 7 = i from vi]
  refine ⟨by omega, clear_right suits rfl (enough rfl) fun τ same c l => ?_⟩
  have x10 : τ.var 10 = σ.word 3 i := same.var 10 (by decide)
  run paths.body
  rw [x10]
  refine ⟨by omega, fun _ => ⟨⟨⟨by show τ.var 10 ≤ _; omega, ?_, ?_, fun v hv ne => ?_⟩, ?_⟩, l⟩⟩
  · show (if _ ∧ τ.var 10 = _ then 0 else _) = 0
    rw [if_pos ⟨rfl, x10⟩]
  · show (if _ ∧ τ.var 10 = _ then 0 else _) = 0
    rw [if_pos ⟨rfl, x10⟩]
  · have ne : v ≠ τ.var 10 := ne
    show (if _ ∧ v = _ then 0 else τ.word 4 v) = _
    rw [if_neg fun h => ne (h.2.trans x10.symm)]; exact c v hv
  · show τ.var 10 = τ.word 3 i
    rw [x10, same.word 3 (by decide)]

theorem line_3_2 (suits : Suits B) : Holds B true ((B.detectors + 2) * (B.graph.length + 1)) (Ends B & Cleared B) ((paths.body.drop 8).take 3) (Reached B & Settled B) := by
  intro σ ⟨ends, hp, z4, z5, top⟩ enough
  have N : B.Near 8388608 (σ.var 10) (σ.word 4) (σ.word 5) := by
    refine ⟨z4, fun v hv => ?_, fun v hv lt => ?_⟩
    · by_cases q : v = σ.var 10
      · rw [q, z4]; exact Nat.zero_le _
      · rw [top v hv q]; exact Nat.le_refl _
    · by_cases q : v = σ.var 10
      · rw [q, z4, z5]; exact .none
      · rw [top v hv q] at lt; omega
  refine step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_one.2 (rounds_right (p := σ.var 10) suits (Nat.le_refl _) hp rfl rfl ends N top (enough rfl)
    fun τ same N slow l => ⟨⟨⟨?_, ?_⟩, slow⟩, fun _ => l⟩)))))
  · rw [same.var 10 (by decide)]; exact hp
  · rw [same.var 10 (by decide)]; exact N

theorem line_3_2_1 (suits : Suits B) : Holds B true B.graph.length (Ends B & Reached B) (rounds.body.drop 2)
    (Reached B & (Is 12 0 ⇒ Settled B)) := by
  intro σ ⟨ends, hp, N⟩ enough
  obtain ⟨δ, d, greatest⟩ := Board.Far.greatest (D := 8388608) hp
  refine step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_one.2 (relax_right (p := σ.var 10) suits (Nat.le_refl _) d greatest rfl rfl ends (enough rfl) N
    (N.above hp d) fun τ same N _ res l => ⟨⟨⟨?_, ?_⟩, fun z => ?_⟩, fun _ => l⟩)))))
  · rw [same.var 10 (by decide)]; exact hp
  · rw [same.var 10 (by decide)]; exact N
  · exact res.elim (·.2) fun ⟨o, _⟩ => absurd (o.symm.trans z) (by decide)

theorem line_3_3 (suits : Suits B) : Holds B true k (Listing B s k & Costs B k i & Alone k i & Reached B & Settled B & Is 7 i & From i & Below i k)
    (paths.body.drop 11) (Costs B k (i + 1) & Alone k (i + 1)) := by
  intro σ ⟨⟨vk, nodes⟩, costs, ⟨slack, high, row, mate⟩, ⟨hp, N⟩, slow, vi, from', hi⟩ enough
  have hi : i < k := hi
  have from' : σ.var 10 = σ.word 3 i := from'
  have := nodes.few
  have sz : size = 4294967296 := rfl
  simp only [paths.body, List.drop]
  run paths.body
  refine costs_right suits nodes.few hi rfl vk rfl vi nodes.low N.low (enough rfl) fun τ same c6 c7 c8 l => ?_
  have x7 : τ.var 7 = i := (same.var 7 (by decide)).trans vi
  have w9 : τ.word 9 = σ.word 9 := same.word 9 (by decide)
  have w10 : τ.word 10 = σ.word 10 := same.word 10 (by decide)
  have w11 : τ.word 11 = σ.word 11 := same.word 11 (by decide)
  have w3 : τ.word 3 = σ.word 3 := same.word 3 (by decide)
  have c6 : ∀ x y, y < 64 → τ.word 6 (64 * x + y) = if x = i ∧ i < y ∧ y < k then σ.word 4 (σ.word 3 y) else σ.word 6 (64 * x + y) := c6
  have c7 : ∀ x y, y < 64 → τ.word 7 (64 * x + y) = if x = i ∧ i < y ∧ y < k then σ.word 5 (σ.word 3 y) else σ.word 7 (64 * x + y) := c7
  have c8 : ∀ x y, y < 64 → τ.word 8 (64 * x + y) = if x = i ∧ i < y ∧ y < k then 2 * σ.word 4 (σ.word 3 y) else
    if y = i ∧ i < x ∧ x < k then 2 * σ.word 4 (σ.word 3 x) else σ.word 8 (64 * x + y) := c8
  have l : σ.turns ≤ τ.turns + k := l
  run paths.body
  simp only [x7]
  small
  have here (x y : Nat) (hy : y < k) : (64 * x + y = 65 * i) = (x = i ∧ y = i) := propext (by omega)
  refine fun _ => ⟨by omega, by omega, ⟨fun u v hu uv hv => ?_, fun u v hu hv => ?_, fun u v hu hv => ?_, fun u v hu hv => ?_, fun u hu => ?_⟩, l⟩
  · show Cost B _ (τ.word 3 u) (τ.word 3 v) (τ.word 6 (64 * u + v)) (τ.word 7 (64 * u + v))
    rw [c6 u v (by omega), c7 u v (by omega), w3]
    by_cases q : u = i
    · subst q; rw [if_pos ⟨rfl, uv, hv⟩, if_pos ⟨rfl, uv, hv⟩, ← from']
      exact ⟨N.low _ (nodes.low v hv), N.real _ (nodes.low v hv), _, ⟨N.root, N.low, slow⟩, rfl⟩
    · rw [if_neg fun h => q h.1, if_neg fun h => q h.1]; exact costs u v (by omega) uv hv
  · show τ.word 8 (64 * u + v) = if u < v ∧ u < i + 1 then 2 * τ.word 6 (64 * u + v) else if v < u ∧ v < i + 1 then 2 * τ.word 6 (64 * v + u) else 0
    by_cases p : u = i ∧ i < v
    · rw [c8 u v (by omega), if_pos ⟨p.1, p.2, hv⟩, if_pos ⟨by omega, by omega⟩, c6 u v (by omega), if_pos ⟨p.1, p.2, hv⟩]
    · by_cases q : v = i ∧ i < u
      · rw [c8 u v (by omega), if_neg fun h => p ⟨h.1, h.2.1⟩, if_pos ⟨q.1, q.2, hu⟩, if_neg (by omega), if_pos ⟨by omega, by omega⟩, c6 v u (by omega),
          if_pos ⟨q.1, q.2, hu⟩]
      · have a : τ.word 6 (64 * u + v) = σ.word 6 (64 * u + v) := by rw [c6 u v (by omega), if_neg fun h => p ⟨h.1, h.2.1⟩]
        have b : τ.word 6 (64 * v + u) = σ.word 6 (64 * v + u) := by rw [c6 v u (by omega), if_neg fun h => q ⟨h.1, h.2.1⟩]
        rw [c8 u v (by omega), if_neg fun h => p ⟨h.1, h.2.1⟩, if_neg fun h => q ⟨h.1, h.2.1⟩, slack u v hu hv, a, b]
        have e1 : (u < v ∧ u < i + 1) = (u < v ∧ u < i) := propext (by omega)
        have e2 : (v < u ∧ v < i + 1) = (v < u ∧ v < i) := propext (by omega)
        simp only [e1, e2]
  · show (if 9 = 9 ∧ 64 * u + v = 65 * i then 1 else τ.word 9 (64 * u + v)) = _
    simp only [here u v hv, true_and]
    have := high u v hu hv
    rw [w9, this]; grind
  · show (if 10 = 10 ∧ 64 * u + v = 65 * i then i else τ.word 10 (64 * u + v)) = _
    simp only [here u v hv, true_and]
    have := row u v hu hv
    rw [w10, this]; grind
  · show (if 11 = 11 ∧ u = i then i else τ.word 11 u) = u
    rw [w11]; split
    · omega
    · exact mate u (by omega)

omit good in
/-- A search can start: this is the first turn of the loop in line 4.1. -/
theorem Matched.free {σ : State} (h : Matched k r σ) (l : r < k) (own : σ.word 11 r = r) : Free k r σ := by
  obtain ⟨low, rows, ⟨Y, R⟩, moved⟩ := h
  exact ⟨low, moved, rows, ⟨r, l⟩, rfl, _, Y, R.head (dest_eq own)⟩

theorem line_4_1 : Holds B true (k * reach k) (Listing B s k & Costs B k k & Matched k r & Is 30 r & Below r k) stages.body (Matched k (r + 1)) := by
  intro σ ⟨⟨vk, nodes⟩, costs, ⟨low, rows, ⟨Y, R⟩, moved⟩, vr, hr⟩ enough
  have hr : r < k := hr
  have few := nodes.few
  obtain ⟨r', rfl⟩ : ∃ r' : Fin k, r = r' := ⟨⟨r, hr⟩, rfl⟩
  have val := dest_low low r'
  refine wlp_part ?_
  run stages.body
  rw [show σ.var 30 = r' from vr]
  refine ⟨by omega, ?_⟩
  by_cases own : dest k (σ.word 11) r' = r'
  · rw [if_pos (by rw [← val, own])]
    refine phases_right nodes.few nodes.even prices_sym (prices_low costs) (Nat.le_refl _) (Nat.mul_le_mul_right _ (show r'.val ≤ 63 by omega)) vk vr low rfl rfl rfl rows
      (R.head own) (enough rfl) fun τ _ F l same => ⟨F.matched rfl moved (same.word 6 (by decide)), l⟩
  · rw [if_neg fun q => own (dest_eq q)]
    refine whiles (fun υ => υ = _) rfl (fun υ s e go => absurd (by subst e; rfl) go) fun υ s q _ _ => ?_
    subst q
    refine ⟨⟨low, rows, ⟨Y, R.more (Nat.mul_le_mul_right _ (Nat.le_succ _))⟩, fun v l h => ?_⟩, Nat.le_add_right _ _⟩
    · by_cases q : v.val < r'
      · exact moved v q h
      · have : v = r' := Fin.ext (by omega)
        subst this; exact own h

omit good in
theorem line_4_1_1 : Holds B true (k * (k + 1)) (Listing B s k & Free k r & Is 30 r) ((phases.body.drop 2).take 4) (Searching k r) := by
  intro σ ⟨⟨vk, nodes⟩, ⟨low, moved, rows, r', e, U, Y, H⟩, vr⟩ enough
  refine wlp_part (restarted_right nodes.few vk (vr.trans e.symm) low rfl rows H (enough rfl) fun τ S l same => ?_)
  have w11 : τ.word 11 = σ.word 11 := same.word 11 (by decide)
  have w6 : τ.word 6 = σ.word 6 := same.word 6 (by decide)
  exact ⟨⟨w11 ▸ low, w11 ▸ moved, r', e, U, Y, by rw [w11, w6]; exact S⟩, fun _ => l⟩

theorem line_4_1_2 : Holds B true (k * beat k) (Listing B s k & Costs B k k & Searching k r & Is 30 r) ((phases.body.drop 6).take 5) (Matched k (r + 1) | Free k r) := by
  intro σ ⟨⟨vk, nodes⟩, costs, ⟨low, moved, r', e, U, Y, S⟩, vr⟩ enough
  have vr : σ.var 30 = r' := vr.trans e.symm
  have own : σ.word 11 r' = r' := by rw [← dest_low low r', S.head.base.own]
  have few : missing (col k (σ.word 12)) < k :=
    Nat.lt_of_lt_of_le (tally_lt (q := fun _ => True) (fun _ _ => trivial) (a := r') trivial fun n => n S.stage.root) (tally_all _)
  have cost := Nat.mul_le_mul_right (beat k) (show missing (col k (σ.word 12)) + 1 ≤ k from few)
  have enough := enough rfl
  refine wlp_part ?_
  simp only [phases.body, List.drop, List.take]
  run phases.body
  rw [vr, own, if_pos ⟨rfl, by decide⟩]
  refine fun _ => search_right (U := U) (Y := Y) nodes.few nodes.even prices_sym (prices_low costs) (Nat.le_refl _) (Nat.mul_le_mul_right _ (by have := nodes.few; omega)) vk vr low rfl
    rfl rfl (Nat.lt_of_lt_of_le few nodes.few) (Nat.le_refl 64) ⟨S.low, S.stage, S.called, S.head⟩ (Nat.le_trans cost enough) (fun τ _ F l same => ?_) fun τ _ m F l same => ?_
  · have l : σ.turns ≤ τ.turns + (missing (col k (σ.word 12)) + 1) * beat k := l
    exact ⟨.inl (F.matched e moved (same.word 6 (by decide))), by omega⟩
  · have l : σ.turns ≤ τ.turns + (missing (col k (σ.word 12)) + 1) * beat k := l
    have w6 : τ.word 6 = σ.word 6 := same.word 6 (by decide)
    have m : τ.word 11 = σ.word 11 := m
    obtain ⟨V, Z, H, _⟩ := F.head
    exact ⟨.inr ⟨m ▸ low, m ▸ moved, F.low, r', e, V, Z, by rw [m, w6]; exact H⟩, by omega⟩

omit good in
theorem line_4_1_2_1 : Holds B true (k * (k + 1)) (Listing B s k & Is 42 0) ((search.body.drop 2).take 7) (Least k) := by
  intro σ ⟨⟨vk, nodes⟩, vo⟩ enough
  simp only [search.body, List.drop, List.take]
  run scan
  refine scan_right nodes.few rfl vk rfl vk rfl vo (enough rfl) fun τ same S l => ⟨?_, l⟩
  unfold Least
  rw [same.word 9 (by decide), same.word 8 (by decide), same.word 12 (by decide)]; exact S

theorem line_4_1_2_2 : Holds B true (k * (k + 1)) (Listing B s k & Costs B k k & Searching k r & Least k) ((search.body.drop 9).take 2)
    ((Is 42 0 & Searching k r & Joined k) | (Is 42 1 & Free k r)) := by
  intro σ ⟨⟨vk, nodes⟩, costs, ⟨low, moved, r', e, U, Y, S⟩, L⟩ enough
  have hr := r'.isLt
  refine wlp_part (raised_right nodes.few nodes.even prices_sym (prices_low costs) (Nat.le_refl _) (Nat.mul_le_mul_right _ (by have := nodes.few; omega)) vk S L (enough rfl)
    (fun τ o T ⟨Z, J, _⟩ _ l same => ?_) fun τ o F l same => ?_)
  · have w11 : τ.word 11 = σ.word 11 := same.word 11 (by decide)
    have w6 : τ.word 6 = σ.word 6 := same.word 6 (by decide)
    exact ⟨.inl ⟨(same.var 42 (by decide)).trans o, ⟨w11 ▸ low, w11 ▸ moved, r', e, U, Z, by rw [w11, w6]; exact J⟩,
      by unfold Joined; rw [same.var 44 (by decide), same.var 45 (by decide)]; exact T⟩, fun _ => l⟩
  · have w11 : τ.word 11 = σ.word 11 := same.word 11 (by decide)
    have w6 : τ.word 6 = σ.word 6 := same.word 6 (by decide)
    obtain ⟨V, Z, H, _⟩ := F.head
    exact ⟨.inr ⟨(same.var 42 (by decide)).trans o, w11 ▸ low, w11 ▸ moved, F.low, r', e, V, Z, by rw [w11, w6]; exact H⟩, fun _ => l⟩

theorem line_4_1_2_3 : Holds B true (k + k * lap k) (Listing B s k & Costs B k k & Is 42 0 & Searching k r & Joined k) ((search.body.drop 11).take 1)
    (Matched k (r + 1) | Searching k r) := by
  intro σ ⟨⟨vk, nodes⟩, costs, vo, ⟨low, moved, r', e, U, Y, S⟩, T⟩ enough
  have most := S.head.top nodes.even (prices_low costs)
  have cost := Nat.mul_le_mul_right (lap k) (show missing (col k (σ.word 12)) ≤ k from tally_all _)
  have enough := enough rfl
  have some : lap k ≤ k * lap k := Nat.le_mul_of_pos_left _ (Nat.lt_of_le_of_lt (Nat.zero_le _) r'.isLt)
  refine wlp_part (paired_right nodes.few vk vo T S most (by omega) (fun τ F l same => ?_) fun τ m J _ _ _ l same => ?_)
  · exact ⟨.inl (F.matched e moved (same.word 6 (by decide))), fun _ => by omega⟩
  · have w6 : τ.word 6 = σ.word 6 := same.word 6 (by decide)
    exact ⟨.inr ⟨m ▸ low, m ▸ moved, r', e, U, Y, by rw [m, w6]; exact J⟩, fun _ => by omega⟩

omit good in
theorem line_4_1_2_3_1 : Holds B true k (Listing B s k & Joined k) (used.take 6) (Side k) := by
  intro σ ⟨⟨vk, nodes⟩, T⟩ enough
  have hb := T.second
  have := nodes.few
  simp only [used, List.take]
  run around
  refine ⟨by omega, around_right nodes.few hb rfl vk rfl rfl (enough rfl) fun τ same n l => ⟨?_, l⟩⟩
  have w : τ.word = σ.word := funext fun n => same.word n around_words
  have x45 : τ.var 45 = σ.var 45 := same.var 45 (by decide)
  have x68 : τ.var 68 = σ.word 12 (σ.var 45) := same.var 68 (by decide)
  refine ⟨by rw [x68, w, x45], fun x hx => ?_⟩
  rw [x68, w, x45]; exact n x hx

theorem line_4_1_2_3_2 : Holds B true (k * lap k) (Listing B s k & Costs B k k & Searching k r & Joined k & Side k) (used.drop 6) (Matched k (r + 1) | Searching k r) := by
  intro σ ⟨⟨vk, nodes⟩, costs, ⟨low, moved, r', e, U, Y, S⟩, T, old, side⟩ enough
  have most := S.head.top nodes.even (prices_low costs)
  have cost := Nat.mul_le_mul_right (lap k) (show missing (col k (σ.word 12)) ≤ k from tally_all _)
  have enough := enough rfl
  have some : lap k ≤ k * lap k := Nat.le_mul_of_pos_left _ (Nat.lt_of_le_of_lt (Nat.zero_le _) r'.isLt)
  refine wlp_part (walked_right nodes.few vk T S most old side (by omega) (fun τ F l same => ?_) fun τ m J _ _ _ l same => ?_)
  · exact ⟨.inl (F.matched e moved (same.word 6 (by decide))), fun _ => by omega⟩
  · have w6 : τ.word 6 = σ.word 6 := same.word 6 (by decide)
    exact ⟨.inr ⟨m ▸ low, m ▸ moved, r', e, U, Y, by rw [m, w6]; exact J⟩, fun _ => by omega⟩

end DecoderProof.IR.Named.Blossom
