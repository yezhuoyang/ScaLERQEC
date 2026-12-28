import DecoderProof.BlossomLoops
/-!
# The search of the matching decoder

The arrays of the program are read as the tables of `Rows.lean`: `high` are the heights, `slack` the slacks, `row[v, ·]` the row of `v`, `mark` the
marks and `mate` the matching.  Then `walk_right` says that the turn around a cycle ends in a `Stage` again or with one more pair.
-/
namespace DecoderProof.IR.Named
open Rows
open Rows.Cycle (joined)

/-- An array with 64 numbers in a line, as a table. -/
def tab (k : Nat) (f : Nat → Nat) : Table k := fun u v => f (64 * u + v)
/-- An array of nodes, as a matching. -/
def dest (k : Nat) (f : Nat → Nat) : Map k := fun v => if h : f v < k then ⟨f v, h⟩ else v
/-- An array of nodes with 64 numbers in a line, as a matching for each node. -/
def lines (k : Nat) (f : Nat → Nat) : Fin k → Map k := fun u => dest k fun x => f (64 * u + x)
/-- An array of numbers, one for each node. -/
def col (k : Nat) (f : Nat → Nat) : Fin k → Nat := fun v => f v

theorem dest_val {k : Nat} {f : Nat → Nat} {v : Fin k} (h : f v < k) : (dest k f v : Nat) = f v := by unfold dest; rw [dif_pos h]
theorem dest_eq {k : Nat} {f : Nat → Nat} {v w : Fin k} (h : f v = w) : dest k f v = w := by
  apply Fin.ext; rw [dest_val (by rw [h]; exact w.isLt)]; exact h
theorem lines_val {k : Nat} {f : Nat → Nat} {u v : Fin k} (h : f (64 * u + v) < k) : (lines k f u v : Nat) = f (64 * u + v) := dest_val h

/-- All entries are nodes. -/
def Low (k : Nat) (f : Nat → Nat) : Prop := ∀ u v, u < k → v < k → f (64 * u + v) < k

/-- The number of an outer blossom is that of one of its nodes, plus 2. -/
def Called {k : Nat} (m : Fin k → Nat) : Prop := ∀ x, 2 ≤ m x → ∃ y : Fin k, m x = y + 2 ∧ m y = m x

/-- How many nodes are not outer. -/
noncomputable def missing {k : Nat} (m : Fin k → Nat) : Nat := tally fun x => ¬ 2 ≤ m x

namespace Blossom
variable {B : Board} {σ : State} {Q : State → Prop} {k : Nat}

/-- What a turn of `walk` costs at most. -/
def lap (k : Nat) : Nat := k * (k + 1) + 5 * k + 1

/-- The state after `walk` if two more nodes have a partner. -/
structure Paired (k : Nat) (σ : State) (M : Map k) (r b : Fin k) (τ : State) : Prop where
  other : b ≠ r
  free : M b = b
  low : ∀ x < k, τ.word 11 x < k
  row : Row (tab k (σ.word 8)) (tab k (σ.word 9)) (dest k (τ.word 11)) fun x => x ≠ r ∧ x ≠ b ∧ M x = x
  same : τ.word 10 = σ.word 10
  marks : τ.word 12 = σ.word 12

/-- The state after `walk` if more nodes are outer. -/
structure Further (k : Nat) (σ : State) (M : Map k) (r : Fin k) (τ : State) : Prop where
  low : Low k (τ.word 10)
  stage : Stage (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (τ.word 10)) (col k (τ.word 12)) M r
  called : Called (col k (τ.word 12))
  more : ∀ x, 2 ≤ col k (σ.word 12) x → 2 ≤ col k (τ.word 12) x
  same : τ.word 11 = σ.word 11
  fewer : missing (col k (τ.word 12)) < missing (col k (σ.word 12))

variable {R R' N H : Nat → Nat} {a b c : Fin k}

theorem glue_word {side : Nat → Bool} (low : Low k R) (ab : a ≠ b)
    (h : ∀ x < k, N x = if x = b then (a : Nat) else if x = a then (b : Nat) else if side x = true then R (64 * b + x) else R (64 * a + x)) :
    (∀ x < k, N x < k) ∧ dest k N = glue (lines k R) a b fun x => side x = true := by
  have ab' : (a : Nat) ≠ b := fun e => ab (Fin.ext e)
  refine ⟨fun x hx => ?_, funext fun x => dest_eq ?_⟩
  · have := low a x a.isLt hx; have := low b x b.isLt hx; have := a.isLt; have := b.isLt
    rw [h x hx]; repeat' split
    all_goals assumption
  · have la := lines_val (low a x a.isLt x.isLt); have lb := lines_val (low b x b.isLt x.isLt)
    rw [h x x.isLt]; unfold glue
    simp only [Fin.ext_iff]
    by_cases xb : (x : Nat) = b
    · rw [if_pos xb, if_neg (by omega), if_pos xb]
    · by_cases xa : (x : Nat) = a
      · rw [if_neg xb, if_pos xa, if_pos xa]
      · rw [if_neg xb, if_neg xa, if_neg xa, if_neg xb]
        split
        · exact lb.symm
        · exact la.symm

theorem spread_word (hk : k ≤ 64) (low : Low k R) (new : ∀ x < k, N x < k)
    (h : ∀ u y, y < 64 → R' (64 * u + y) = if u < k ∧ 0 < H (64 * c + u) ∧ y < k ∧ H (64 * c + y) = 0 then N y else R (64 * u + y)) :
    Low k R' ∧ lines k R' = Rows.spread (tab k H) (lines k R) c (dest k N) := by
  have val (u y : Fin k) : R' (64 * u + y) = if 0 < H (64 * c + u) ∧ H (64 * c + y) = 0 then N y else R (64 * u + y) := by
    rw [h u y (by omega)]; simp only [u.isLt, y.isLt, true_and]
  refine ⟨fun u y hu hy => ?_, funext fun u => funext fun y => dest_eq ?_⟩
  · have := val ⟨u, hu⟩ ⟨y, hy⟩
    simp only at this
    rw [this]; split
    · exact new y hy
    · exact low u y hu hy
  · show R' (64 * u + y) = _
    rw [val]; unfold Rows.spread tab
    by_cases q : 0 < H (64 * c + u) ∧ H (64 * c + y) = 0
    · rw [if_pos q, if_pos ⟨q.1, by omega⟩, dest_val (new y y.isLt)]
    · rw [if_neg q, if_neg (by omega), lines_val (low u y u.isLt y.isLt)]

theorem glue_congr {P : Fin k → Map k} {Z Z' : Fin k → Prop} [DecidablePred Z] [DecidablePred Z'] (h : ∀ x, Z x ↔ Z' x) : glue P a b Z = glue P a b Z' := by
  funext x; unfold glue
  by_cases z : Z x
  · rw [if_pos z, if_pos ((h x).1 z)]
  · rw [if_neg z, if_neg fun q => z ((h x).2 q)]

theorem dest_congr {f g : Nat → Nat} (h : ∀ x < k, f x = g x) : dest k f = dest k g := by
  funext x; unfold dest; simp only [h x x.isLt]

theorem dest_low {f : Nat → Nat} (h : ∀ x < k, f x < k) (x : Fin k) : (dest k f x : Nat) = f x := dest_val (h x x.isLt)

/-- The first turn if the blossom of `b` has not been reached. -/
theorem turn_first {τ : State} {M : Map k} {r : Fin k} (hk : k ≤ 64) (vk : τ.var 5 = k) (va : τ.var 44 = a) (vb : τ.var 45 = b)
    (old : τ.var 68 = 0) (w9 : τ.word 9 = σ.word 9) (w10 : τ.word 10 = σ.word 10) (w11 : τ.word 11 = σ.word 11)
    (w12 : τ.word 12 = σ.word 12) (low : Low k (σ.word 10))
    (S : Stage (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (σ.word 10)) (col k (σ.word 12)) M r) (called : Called (col k (σ.word 12)))
    (ha : 2 ≤ col k (σ.word 12) a) (hb : col k (σ.word 12) b = 0) (tight : tab k (σ.word 8) a b = 0)
    (side : ∀ x : Fin k, τ.bit 13 x = true ↔ 0 < tab k (σ.word 9) b x) (enough : lap k ≤ τ.turns + 1)
    (h : ∀ υ, υ.var 77 = 0 → Paired k σ M r b υ ∨ Further k σ M r υ → τ.turns + 1 ≤ υ.turns + lap k → Q υ) :
    wlp B true (seqs (walk.body.drop 2)) Q τ := by
  have ab : a ≠ b := fun e => by rw [e] at ha; omega
  simp only [walk.body, List.drop]
  run walk.body
  refine join_right hk a.isLt b.isLt rfl vk rfl va vb vk ?_ ?_ fun τ1 s1 n1 c1 l1 => ?_
  · intro x hx; show τ.word 10 _ < k; rw [w10]; exact low a x a.isLt hx
  · unfold lap at enough; show k ≤ τ.turns; omega
  have x5 : τ1.var 5 = k := (s1.var 5 (by decide)).trans vk
  have x44 : τ1.var 44 = a := (s1.var 44 (by decide)).trans va
  have x45 : τ1.var 45 = b := (s1.var 45 (by decide)).trans vb
  have x68 : τ1.var 68 = 0 := (s1.var 68 (by decide)).trans old
  have y10 : τ1.word 10 = σ.word 10 := (s1.word 10 (by decide)).trans w10
  have y9 : τ1.word 9 = σ.word 9 := (s1.word 9 (by decide)).trans w9
  have y11 : τ1.word 11 = σ.word 11 := (s1.word 11 (by decide)).trans w11
  have y12 : τ1.word 12 = σ.word 12 := (s1.word 12 (by decide)).trans w12
  have l1 : τ.turns ≤ τ1.turns + k := l1
  run walk.body
  simp only [x5, x44, x45]
  have := a.isLt; have := b.isLt
  let N : Nat → Nat := fun x => put (put τ1.word 14 a b) 14 b a 14 x
  obtain ⟨nlow, ndest⟩ := glue_word (N := N) (side := τ.bit 13) low ab fun x hx => by
    have : τ1.word 14 x = if τ.bit 13 x = true then τ.word 10 (64 * b + x) else τ.word 10 (64 * a + x) := n1 x hx
    rw [w10] at this
    show put (put τ1.word 14 a b) 14 b a 14 x = _
    simp only [put, true_and, this]
  rw [glue_congr side] at ndest
  have la (x : Fin k) : (lines k (σ.word 10) a x : Nat) = σ.word 10 (64 * a + x) := lines_val (low a x a.isLt x.isLt)
  refine ⟨by omega, fun _ => ⟨fun full => ?_, fun more => ?_⟩⟩
  · refine store_right hk rfl rfl rfl (by unfold lap at enough; show k ≤ τ1.turns; omega) fun τ2 s2 n2 l2 => ?_
    have none : ∀ x < k, τ.bit 13 x = false → τ.bit 13 (σ.word 10 (64 * a + x)) = false := by
      rcases c1 with ⟨_, c⟩ | ⟨c, _⟩
      · intro x hx; have := c x hx; rwa [show ({ τ with var := _ } : State).word = τ.word from rfl, w10] at this
      · omega
    obtain ⟨br, free, only, row⟩ := S.augment ha hb tight fun x no yes => by
      have := none x x.isLt (by have := side x; cases e : τ.bit 13 x <;> simp_all)
      rw [← la x] at this
      rw [(side _).2 yes] at this; cases this
    have two : dest k (τ2.word 11) = dest k N := dest_congr n2
    run walk.body
    refine h _ rfl (.inl ⟨br, free, fun x hx => ?_, ?_, ?_, ?_⟩) ?_
    · show τ2.word 11 x < k; rw [n2 x hx]; exact nlow x hx
    · show Row _ _ (dest k (τ2.word 11)) _; rw [two, ndest]; exact row
    · exact (s2.word 10 (by decide)).trans y10
    · exact (s2.word 12 (by decide)).trans y12
    · have : τ1.turns ≤ τ2.turns + k := l2
      show _ ≤ τ2.turns + _
      unfold lap; omega
  · obtain ⟨lt, o, i⟩ : τ1.var 78 < k ∧ τ.bit 13 (τ1.var 78) = false ∧ τ.bit 13 (σ.word 10 (64 * a + τ1.var 78)) = true := by
      rcases c1 with ⟨c, _⟩ | ⟨c, d, e⟩
      · omega
      · exact ⟨c, d, w10 ▸ e⟩
    obtain ⟨e, he⟩ : ∃ e : Fin k, τ1.var 78 = e := ⟨⟨_, lt⟩, rfl⟩
    rw [he] at o i
    refine spread_right hk e.isLt rfl rfl rfl he x5 (by unfold lap at enough; show k * (k + 1) ≤ τ1.turns; omega) fun τ2 s2 n2 l2 => ?_
    have x5 : τ2.var 5 = k := (s2.var 5 (by decide)).trans x5
    have x68 : τ2.var 68 = 0 := (s2.var 68 (by decide)).trans x68
    have he : τ2.var 78 = e := (s2.var 78 (by decide)).trans he
    have z9 : τ2.word 9 = σ.word 9 := (s2.word 9 (by decide)).trans y9
    have z11 : τ2.word 11 = σ.word 11 := (s2.word 11 (by decide)).trans y11
    have z12 : τ2.word 12 = σ.word 12 := (s2.word 12 (by decide)).trans y12
    have z13 : τ2.bit 13 = τ.bit 13 := (s2.bit 13 (by decide)).trans (s1.bit 13 (by decide))
    have l2 : τ1.turns ≤ τ2.turns + k * (k + 1) := l2
    obtain ⟨low2, rows⟩ := spread_word (R := σ.word 10) (R' := τ2.word 10) (N := N) (H := σ.word 9) (c := e) hk low nlow fun u y hy => by
      have : τ2.word 10 (64 * u + y) = if u < k ∧ 0 < τ1.word 9 (64 * e + u) ∧ y < k ∧ τ1.word 9 (64 * e + y) = 0 then N y else τ1.word 10 (64 * u + y) := n2 u y hy
      rwa [y9, y10] at this
    rw [ndest] at rows
    run walk.body
    simp only [x68, x5]
    refine ⟨fun q => absurd rfl q, fun _ => grow_right hk e.isLt rfl rfl rfl he (by unfold lap at enough; show k ≤ τ2.turns; omega) fun τ3 s3 n3 l3 => ?_⟩
    have o : ¬ 0 < tab k (σ.word 9) b e := fun q => by rw [(side e).2 q] at o; cases o
    have i : 0 < tab k (σ.word 9) b (lines k (σ.word 10) a e) := (side _).1 (by rw [la]; exact i)
    have H := S.heights
    obtain ⟨me, apart, _⟩ := S.reach_exit ha hb o i
    have marks : col k (τ3.word 12) = grown (tab k (σ.word 9)) (col k (σ.word 12)) b e (e + 2) := funext fun x => by
      have : τ3.word 12 x = if 0 < τ2.word 9 (64 * e + x) then (e : Nat) + 2 else if τ2.bit 13 x = true then 1 else τ2.word 12 x := n3 x x.isLt
      show τ3.word 12 x = _
      rw [this, z9, z12, z13]; unfold grown
      simp only [side x]; rfl
    have S' := S.grow ha hb tight o i (q := e + 2) (by omega) fun x q => by
      obtain ⟨y, h1, h2⟩ := called x (by omega)
      have : y = e := Fin.ext (by omega)
      subst this; omega
    have kept {x : Fin k} (hx : 2 ≤ col k (σ.word 12) x) : grown (tab k (σ.word 9)) (col k (σ.word 12)) b e (e + 2) x = col k (σ.word 12) x := by
      unfold grown
      rw [if_neg fun q => by have := S.mark _ _ q; omega, if_neg fun q => by have := S.mark _ _ q; omega]
    have own : grown (tab k (σ.word 9)) (col k (σ.word 12)) b e (e + 2) e = e + 2 := if_pos (H.own e)
    run walk.body
    refine h _ rfl (.inr ⟨?_, ?_, ?_, ?_, ?_, ?_⟩) ?_
    · show Low k (τ3.word 10); rw [s3.word 10 (by decide)]; exact low2
    · show Stage _ _ (lines k (τ3.word 10)) (col k (τ3.word 12)) M r
      rw [marks, show τ3.word 10 = τ2.word 10 from s3.word 10 (by decide), rows]; exact S'
    · show Called (col k (τ3.word 12))
      rw [marks]; intro x hx
      by_cases q : 0 < tab k (σ.word 9) e x
      · exact ⟨e, if_pos q, own.trans (if_pos q).symm⟩
      · have hx' : 2 ≤ col k (σ.word 12) x := by
          unfold grown at hx; rw [if_neg q] at hx; split at hx
          · omega
          · exact hx
        obtain ⟨y, h1, h2⟩ := called x hx'
        exact ⟨y, by rw [kept hx', h1], by rw [kept hx', kept (by omega), h2]⟩
    · intro x hx
      show 2 ≤ col k (τ3.word 12) x
      rw [marks, kept hx]; exact hx
    · exact (s3.word 11 (by decide)).trans z11
    · show missing (col k (τ3.word 12)) < _
      rw [marks]
      exact tally_lt (a := e) (fun x n hx => n (by rw [kept hx]; exact hx)) (by omega) fun n => n (by rw [own]; omega)
    · have : τ2.turns ≤ τ3.turns + k := l3
      show _ ≤ τ3.turns + _
      unfold lap; omega

theorem glue_rows {P P' : Fin k → Map k} {Z : Fin k → Prop} [DecidablePred Z] (ea : P a = P' a) (eb : P b = P' b) : glue P a b Z = glue P' a b Z := by
  funext x; unfold glue; rw [ea, eb]

/-- The row of `b` leaves the longer part, too. -/
theorem _root_.DecoderProof.Rows.Cycle.enter {c h : Table k} {P : Fin k → Map k} {m : Fin k → Nat} {M : Map k} {r a b e : Fin k} {Z : Fin k → Prop}
    {P' : Fin k → Map k} (S : Stage c h P m M r) (C : Cycle c h P m M r a b Z P') (o : ¬ Z e) (i : Z (P a e)) :
    ∃ d, ¬ (Z d ∨ 0 < h e d) ∧ (Z (P b d) ∨ 0 < h e (P b d)) := by
  obtain ⟨x, hx, out⟩ := S.exit C.second (C.exit_inner S o i)
  have t := (S.row b C.second).twice x
  refine ⟨P b x, fun q => ?_, .inr (by rw [t]; exact hx)⟩
  rcases q with q | q
  · have := C.back _ q; rw [t] at this; exact (C.in_blossom S o i hx).1 this
  · omega

/-- How many nodes are neither outer nor on the side of `b`. -/
noncomputable def away (k : Nat) (m : Fin k → Nat) (side : Nat → Bool) : Nat := tally fun x : Fin k => ¬ 2 ≤ m x ∧ ¬ side x = true

/-- A node is left as long as the side has not reached `a`. -/
theorem _root_.DecoderProof.Rows.Cycle.left_over {c h : Table k} {P P' : Fin k → Map k} {m : Fin k → Nat} {M : Map k} {r : Fin k} {side : Nat → Bool}
    (S : Stage c h P m M r) (C : Cycle c h P m M r a b (fun x => side x = true) P') (lacks : side a = false) : 0 < away k m side := by
  obtain ⟨x, o, i⟩ := C.exit S (by rw [lacks]; decide)
  have := C.exit_inner S o i
  exact Nat.lt_of_le_of_lt (Nat.zero_le _) (tally_lt (p := fun _ => False) (fun _ h => h.elim) (a := x) ⟨by omega, o⟩ id)

/-- Another turn around the cycle. -/
theorem turn_cycle {τ : State} {M : Map k} {r : Fin k} (hk : k ≤ 64) (vk : τ.var 5 = k) (va : τ.var 44 = a) (vb : τ.var 45 = b) (go : τ.var 77 = 1)
    (old : τ.var 68 ≠ 0) (w9 : τ.word 9 = σ.word 9) (w11 : τ.word 11 = σ.word 11)
    (w12 : τ.word 12 = σ.word 12) (low : Low k (τ.word 10))
    (S : Stage (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (σ.word 10)) (col k (σ.word 12)) M r) (called : Called (col k (σ.word 12)))
    (C : Cycle (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (σ.word 10)) (col k (σ.word 12)) M r a b (fun x => τ.bit 13 x = true) (lines k (τ.word 10)))
    (lacks : τ.bit 13 a = false) (enough : lap k ≤ τ.turns + 1)
    (done : ∀ υ, υ.var 77 = 0 → Further k σ M r υ → missing (col k (υ.word 12)) < away k (col k (σ.word 12)) (τ.bit 13) → τ.turns + 1 ≤ υ.turns + lap k → Q υ)
    (next : ∀ υ, υ.var 77 = 1 → υ.word 11 = σ.word 11 → υ.word 12 = σ.word 12 → Low k (υ.word 10) →
      Cycle (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (σ.word 10)) (col k (σ.word 12)) M r a b (fun x => υ.bit 13 x = true) (lines k (υ.word 10)) →
      υ.bit 13 a = false → υ.var 121 = τ.var 121 →
      away k (col k (σ.word 12)) (υ.bit 13) < away k (col k (σ.word 12)) (τ.bit 13) → τ.turns + 1 ≤ υ.turns + lap k → Q υ) :
    wlp B true (seqs (walk.body.drop 2)) Q τ := by
  have ha := C.first; have hb := C.second
  have ab : a ≠ b := fun e => C.apart (by rw [e])
  have lacks : ¬ τ.bit 13 a = true := by rw [lacks]; decide
  simp only [walk.body, List.drop]
  run walk.body
  refine join_right hk a.isLt b.isLt rfl vk rfl va vb vk (fun x hx => low a x a.isLt hx) (by unfold lap at enough; show k ≤ τ.turns; omega)
    fun τ1 s1 n1 c1 l1 => ?_
  have x5 : τ1.var 5 = k := (s1.var 5 (by decide)).trans vk
  have x44 : τ1.var 44 = a := (s1.var 44 (by decide)).trans va
  have x45 : τ1.var 45 = b := (s1.var 45 (by decide)).trans vb
  have x68 : τ1.var 68 ≠ 0 := fun e => old ((s1.var 68 (by decide)).symm.trans e)
  have x77 : τ1.var 77 = 1 := (s1.var 77 (by decide)).trans go
  have x121 : τ1.var 121 = τ.var 121 := s1.var 121 (by decide)
  have y10 : τ1.word 10 = τ.word 10 := s1.word 10 (by decide)
  have y9 : τ1.word 9 = σ.word 9 := (s1.word 9 (by decide)).trans w9
  have y11 : τ1.word 11 = σ.word 11 := (s1.word 11 (by decide)).trans w11
  have y12 : τ1.word 12 = σ.word 12 := (s1.word 12 (by decide)).trans w12
  have l1 : τ.turns ≤ τ1.turns + k := l1
  run walk.body
  simp only [x5, x44, x45]
  have := a.isLt; have := b.isLt
  let N : Nat → Nat := fun x => put (put τ1.word 14 a b) 14 b a 14 x
  obtain ⟨nlow, ndest⟩ := glue_word (N := N) (side := τ.bit 13) low ab fun x hx => by
    have : τ1.word 14 x = if τ.bit 13 x = true then τ.word 10 (64 * b + x) else τ.word 10 (64 * a + x) := n1 x hx
    show put (put τ1.word 14 a b) 14 b a 14 x = _
    simp only [put, true_and, this]
  -- the rows of `a` and `b` are the old ones
  have ra : lines k (τ.word 10) a = lines k (σ.word 10) a := C.old a fun q => by omega
  have rb : lines k (τ.word 10) b = lines k (σ.word 10) b := C.old b fun q => by omega
  rw [glue_rows ra rb] at ndest
  have la (x : Fin k) : (lines k (σ.word 10) a x : Nat) = τ.word 10 (64 * a + x) := by rw [← ra]; exact lines_val (low a x a.isLt x.isLt)
  have lb (x : Fin k) : (lines k (σ.word 10) b x : Nat) = τ.word 10 (64 * b + x) := by rw [← rb]; exact lines_val (low b x b.isLt x.isLt)
  obtain ⟨lt, o, i⟩ : τ1.var 78 < k ∧ τ.bit 13 (τ1.var 78) = false ∧ τ.bit 13 (τ.word 10 (64 * a + τ1.var 78)) = true := by
    rcases c1 with ⟨_, c⟩ | ⟨c, d, e⟩
    · obtain ⟨x, h1, h2⟩ := C.exit S lacks
      have : τ.bit 13 (τ.word 10 (64 * a + x)) = false := c x x.isLt (by cases e : τ.bit 13 x; rfl; exact absurd e h1)
      rw [← la, h2] at this; cases this
    · exact ⟨c, d, e⟩
  obtain ⟨e, he⟩ : ∃ e : Fin k, τ1.var 78 = e := ⟨⟨_, lt⟩, rfl⟩
  rw [he] at o i
  have o : ¬ τ.bit 13 e = true := by rw [o]; decide
  have i : τ.bit 13 (lines k (σ.word 10) a e) = true := by rw [la]; exact i
  refine ⟨by omega, fun _ => ⟨fun full => by omega, fun more => ?_⟩⟩
  refine spread_right hk e.isLt rfl rfl rfl he x5 (by unfold lap at enough; show k * (k + 1) ≤ τ1.turns; omega) fun τ2 s2 n2 l2 => ?_
  have x5 : τ2.var 5 = k := (s2.var 5 (by decide)).trans x5
  have x44 : τ2.var 44 = a := (s2.var 44 (by decide)).trans x44
  have x45 : τ2.var 45 = b := (s2.var 45 (by decide)).trans x45
  have x68 : τ2.var 68 ≠ 0 := fun e => x68 ((s2.var 68 (by decide)).symm.trans e)
  have x77 : τ2.var 77 = 1 := (s2.var 77 (by decide)).trans x77
  have x121 : τ2.var 121 = τ.var 121 := (s2.var 121 (by decide)).trans x121
  have he : τ2.var 78 = e := (s2.var 78 (by decide)).trans he
  have z9 : τ2.word 9 = σ.word 9 := (s2.word 9 (by decide)).trans y9
  have z11 : τ2.word 11 = σ.word 11 := (s2.word 11 (by decide)).trans y11
  have z12 : τ2.word 12 = σ.word 12 := (s2.word 12 (by decide)).trans y12
  have z13 : τ2.bit 13 = τ.bit 13 := (s2.bit 13 (by decide)).trans (s1.bit 13 (by decide))
  have l2 : τ1.turns ≤ τ2.turns + k * (k + 1) := l2
  obtain ⟨low2, rows⟩ := spread_word (R := τ.word 10) (R' := τ2.word 10) (N := N) (H := σ.word 9) (c := e) hk low nlow fun u y hy => by
    have : τ2.word 10 (64 * u + y) = if u < k ∧ 0 < τ1.word 9 (64 * e + u) ∧ y < k ∧ τ1.word 9 (64 * e + y) = 0 then N y else τ1.word 10 (64 * u + y) := n2 u y hy
    rwa [y9, y10] at this
  rw [ndest] at rows
  run walk.body
  simp only [x5]
  refine ⟨fun _ => ?_, fun q => absurd q x68⟩
  refine take_right hk e.isLt rfl rfl rfl he (by unfold lap at enough; show k ≤ τ2.turns; omega) fun τ3 s3 n3 l3 => ?_
  have x5 : τ3.var 5 = k := (s3.var 5 (by decide)).trans x5
  have x44 : τ3.var 44 = a := (s3.var 44 (by decide)).trans x44
  have x45 : τ3.var 45 = b := (s3.var 45 (by decide)).trans x45
  have x77 : τ3.var 77 = 1 := (s3.var 77 (by decide)).trans x77
  have x121 : τ3.var 121 = τ.var 121 := (s3.var 121 (by decide)).trans x121
  have z9 : τ3.word 9 = σ.word 9 := (s3.word 9 (by decide)).trans z9
  have z10 : τ3.word 10 = τ2.word 10 := s3.word 10 (by decide)
  have z11 : τ3.word 11 = σ.word 11 := (s3.word 11 (by decide)).trans z11
  have z12 : τ3.word 12 = σ.word 12 := (s3.word 12 (by decide)).trans z12
  have l3 : τ2.turns ≤ τ3.turns + k := l3
  have b3 (x : Fin k) : τ3.bit 13 x = true ↔ τ.bit 13 x = true ∨ 0 < tab k (σ.word 9) e x := by
    have : τ3.bit 13 x = (τ2.bit 13 x || decide (0 < τ2.word 9 (64 * e + x))) := n3 x x.isLt
    rw [this, z13, (s2.word 9 (by decide)).trans y9, Bool.or_eq_true, decide_eq_true_eq]; rfl
  -- the row of `b` is still the old one
  have rb : lines k (τ2.word 10) b = lines k (σ.word 10) b := by
    rw [rows, ← rb]; funext x
    refine if_neg fun q => ?_
    have := (C.in_blossom S o i q.1).2; omega
  have lb (x : Fin k) : (lines k (σ.word 10) b x : Nat) = τ2.word 10 (64 * b + x) := by rw [← rb]; exact lines_val (low2 b x b.isLt x.isLt)
  run walk.body
  refine find_right hk b.isLt rfl x5 rfl x45 (fun x hx => by show τ3.word 10 _ < k; rw [z10]; exact low2 b x b.isLt hx)
    (by unfold lap at enough; show k ≤ τ3.turns; omega) fun τ4 s4 n4 l4 => ?_
  have x5 : τ4.var 5 = k := (s4.var 5 (by decide)).trans x5
  have x44 : τ4.var 44 = a := (s4.var 44 (by decide)).trans x44
  have x77 : τ4.var 77 = 1 := (s4.var 77 (by decide)).trans x77
  have x121 : τ4.var 121 = τ.var 121 := (s4.var 121 (by decide)).trans x121
  have z10 : τ4.word 10 = τ2.word 10 := (s4.word 10 (by decide)).trans z10
  have z11 : τ4.word 11 = σ.word 11 := (s4.word 11 (by decide)).trans z11
  have b4 : τ4.bit 13 = τ3.bit 13 := s4.bit 13 (by decide)
  have l4 : τ3.turns ≤ τ4.turns + k := l4
  -- the next blossom on the way is that of `d`
  obtain ⟨d, od, id, hd⟩ : ∃ d : Fin k, ¬ (τ.bit 13 d = true ∨ 0 < tab k (σ.word 9) e d) ∧
      (τ.bit 13 (lines k (σ.word 10) b d) = true ∨ 0 < tab k (σ.word 9) e (lines k (σ.word 10) b d)) ∧ τ4.var 103 = col k (σ.word 12) d := by
    obtain ⟨d, od, id⟩ := C.enter S o i
    have : τ3.bit 13 d = false → τ3.bit 13 (τ3.word 10 (64 * b + d)) = true → ∃ y < k, τ3.bit 13 y = false ∧ τ3.bit 13 (τ3.word 10 (64 * b + y)) = true ∧
      τ4.var 103 = τ3.word 12 y := n4 d d.isLt
    rw [s3.word 10 (by decide), z12] at this
    obtain ⟨y, hy, h1, h2, h3⟩ := this (by cases q : τ3.bit 13 d; rfl; exact absurd ((b3 d).1 q) od) (by
      have := (b3 (lines k (σ.word 10) b d)).2 id; rwa [lb] at this)
    refine ⟨⟨y, hy⟩, fun q => ?_, (b3 _).1 (by rw [lb]; exact h2), h3⟩
    have := (b3 ⟨y, hy⟩).2 q; simp only at this; rw [h1] at this; cases this
  have C' := C.next S o i lacks od id
  have z12' : τ4.word 12 = σ.word 12 := (s4.word 12 (by decide)).trans z12
  run walk.body
  refine takeNext_right hk rfl x5 rfl (by unfold lap at enough; show k ≤ τ4.turns; omega) fun τ5 s5 n5 l5 => ?_
  have x5 : τ5.var 5 = k := (s5.var 5 (by decide)).trans x5
  have x44 : τ5.var 44 = a := (s5.var 44 (by decide)).trans x44
  have x77 : τ5.var 77 = 1 := (s5.var 77 (by decide)).trans x77
  have x121 : τ5.var 121 = τ.var 121 := (s5.var 121 (by decide)).trans x121
  have x103 : τ5.var 103 = col k (σ.word 12) d := (s5.var 103 (by decide)).trans hd
  have z10 : τ5.word 10 = τ2.word 10 := (s5.word 10 (by decide)).trans z10
  have z11 : τ5.word 11 = σ.word 11 := (s5.word 11 (by decide)).trans z11
  have z12 : τ5.word 12 = σ.word 12 := (s5.word 12 (by decide)).trans z12'
  have l5 : τ4.turns ≤ τ5.turns + k := l5
  have b5 (x : Fin k) : τ5.bit 13 x = true ↔ τ.bit 13 x = true ∨ 0 < tab k (σ.word 9) e x ∨ col k (σ.word 12) x = col k (σ.word 12) d := by
    have : τ5.bit 13 x = (τ4.bit 13 x || decide (τ4.word 12 x = τ4.var 103)) := n5 x x.isLt
    rw [this, Bool.or_eq_true, decide_eq_true_eq, b4, b3, z12', hd, or_assoc]; rfl
  have zone : (fun x : Fin k => τ5.bit 13 x = true) = fun x : Fin k => τ.bit 13 x = true ∨ 0 < tab k (σ.word 9) e x ∨ col k (σ.word 12) x = col k (σ.word 12) d :=
    funext fun x => propext (b5 x)
  rw [← zone, ← rows, ← z10] at C'
  have me := C.exit_inner S o i
  have less : away k (col k (σ.word 12)) (τ5.bit 13) < away k (col k (σ.word 12)) (τ.bit 13) :=
    tally_lt (a := e) (fun x n => ⟨n.1, fun q => n.2 ((b5 x).2 (.inl q))⟩) ⟨by omega, o⟩ fun n => n.2 ((b5 e).2 (.inr (.inl (S.heights.own e))))
  run walk.body
  simp only [x44, x5, bit_ne, bit_eq]
  refine fun _ => ⟨fun all => ?_, fun lacks => next _ x77 z11 z12 (z10 ▸ low2) C' lacks x121 less (by unfold lap; omega)⟩
  have da : col k (σ.word 12) a = col k (σ.word 12) d := by
    rcases (b5 a).1 all with q | q | q
    · exact absurd q lacks
    · have := (C.in_blossom S o i q).2; omega
    · exact q
  have S' := C'.close S all
  refine close_right hk rfl rfl rfl (by unfold lap at enough; show k ≤ τ5.turns; omega) fun τ6 s6 n6 l6 => ?_
  have l6 : τ5.turns ≤ τ6.turns + k := l6
  have marks : col k (τ6.word 12) = joined (col k (σ.word 12)) (fun x => τ5.bit 13 x = true) (col k (σ.word 12) a) := funext fun x => by
    have : τ6.word 12 x = if τ5.bit 13 x = true then τ5.var 103 else τ5.word 12 x := n6 x x.isLt
    show τ6.word 12 x = _
    rw [this, x103, z12, da]; rfl
  have w10 : τ6.word 10 = τ5.word 10 := s6.word 10 (by decide)
  have fewer : missing (col k (τ6.word 12)) ≤ away k (col k (σ.word 12)) (τ5.bit 13) := by
    rw [marks]
    refine tally_le fun x n => ?_
    unfold joined at n; split at n
    · exact absurd ha n
    · exact ⟨n, ‹_›⟩
  run walk.body
  refine done _ rfl ⟨?_, ?_, ?_, ?_, ?_, ?_⟩ ?_ ?_
  · show Low k (τ6.word 10); rw [w10, z10]; exact low2
  · show Stage _ _ (lines k (τ6.word 10)) (col k (τ6.word 12)) M r
    rw [marks, w10]; exact S'
  · show Called (col k (τ6.word 12))
    rw [marks]; intro x hx
    obtain ⟨y, h1, h2⟩ := called a ha
    have hy : joined (col k (σ.word 12)) (fun x => τ5.bit 13 x = true) (col k (σ.word 12) a) y = col k (σ.word 12) a := by
      unfold joined; split
      · rfl
      · exact h2
    by_cases q : τ5.bit 13 x = true
    · have : joined (col k (σ.word 12)) (fun x => τ5.bit 13 x = true) (col k (σ.word 12) a) x = col k (σ.word 12) a := if_pos q
      exact ⟨y, by rw [this, h1], by rw [this, hy]⟩
    · have own : joined (col k (σ.word 12)) (fun x => τ5.bit 13 x = true) (col k (σ.word 12) a) x = col k (σ.word 12) x := if_neg q
      rw [own] at hx
      obtain ⟨y, h1, h2⟩ := called x hx
      refine ⟨y, by rw [own, h1], ?_⟩
      rw [own]; refine (if_neg fun q' => q ?_).trans h2
      exact C'.outer y x q' (by omega) h2
  · intro x hx
    show 2 ≤ col k (τ6.word 12) x
    rw [marks]; unfold joined; split
    · exact ha
    · exact hx
  · exact (s6.word 11 (by decide)).trans z11
  · refine Nat.lt_of_le_of_lt fewer (Nat.lt_of_lt_of_le less (tally_le fun x n => n.1))
  · exact Nat.lt_of_le_of_lt fewer less
  · show _ ≤ τ6.turns + _
    unfold lap; omega

/-- The state whenever `walk` starts a turn.  `σ` is the state before `walk`. -/
structure Going (k : Nat) (σ : State) (M : Map k) (r a b : Fin k) (τ : State) : Prop where
  go : τ.var 77 = 1
  mate : τ.word 11 = σ.word 11
  mark : τ.word 12 = σ.word 12
  low : Low k (τ.word 10)
  first : σ.var 68 = 0 → τ.word 10 = σ.word 10 ∧ (∀ x : Fin k, τ.bit 13 x = true ↔ 0 < tab k (σ.word 9) b x) ∧ τ.turns = σ.turns ∧ τ.var 121 = 64
  cycle : σ.var 68 ≠ 0 → Cycle (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (σ.word 10)) (col k (σ.word 12)) M r a b (fun x => τ.bit 13 x = true)
    (lines k (τ.word 10)) ∧ τ.bit 13 a = false
  few : away k (col k (σ.word 12)) (τ.bit 13) ≤ τ.var 121 ∧ τ.var 121 ≤ 64
  left : σ.turns + away k (col k (σ.word 12)) (τ.bit 13) * lap k ≤ τ.turns + missing (col k (σ.word 12)) * lap k

theorem walk_right {M : Map k} {r a b : Fin k} (hk : k ≤ 64) (vk : σ.var 5 = k) (va : σ.var 44 = a) (vb : σ.var 45 = b) (go : σ.var 77 = 1) (cnt : σ.var 121 = 64)
    (old : σ.var 68 = col k (σ.word 12) b) (low : Low k (σ.word 10))
    (S : Stage (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (σ.word 10)) (col k (σ.word 12)) M r) (called : Called (col k (σ.word 12)))
    (ha : 2 ≤ col k (σ.word 12) a) (hb : col k (σ.word 12) b ≠ 1) (ne : col k (σ.word 12) b ≠ col k (σ.word 12) a) (tight : tab k (σ.word 8) a b = 0)
    (side : ∀ x < k, σ.bit 13 x = decide (0 < σ.word 9 (64 * b + x) ∨ (0 < σ.var 68 ∧ σ.word 12 x = σ.var 68)))
    (enough : missing (col k (σ.word 12)) * lap k ≤ σ.turns)
    (one : ∀ τ, But walk.writes σ τ → Paired k σ M r b τ → σ.turns ≤ τ.turns + lap k → Q τ)
    (two : ∀ τ, But walk.writes σ τ → Further k σ M r τ → σ.turns + missing (col k (τ.word 12)) * lap k ≤ τ.turns + missing (col k (σ.word 12)) * lap k → Q τ) : wlp B true walk Q σ := by
  refine whiles (fun τ => Going k σ M r a b τ ∨
      (τ.var 77 = 0 ∧ (Paired k σ M r b τ ∧ σ.turns ≤ τ.turns + lap k ∨
        Further k σ M r τ ∧ σ.turns + missing (col k (τ.word 12)) * lap k ≤ τ.turns + missing (col k (σ.word 12)) * lap k)))
    (.inl ⟨go, rfl, rfl, low, fun z => ⟨rfl, fun x => ?_, rfl, cnt⟩, fun z => ?_, ⟨?_, by omega⟩, ?_⟩) (fun τ same inv going => ?_) fun τ same inv stop => ?_
  · rw [side x x.isLt, decide_eq_true_eq]; exact ⟨fun q => q.resolve_right (by omega), .inl⟩
  · have two : 2 ≤ col k (σ.word 12) b := by omega
    have all : (fun x : Fin k => σ.bit 13 x = true) = fun x => col k (σ.word 12) x = col k (σ.word 12) b := funext fun x => propext (by
      rw [side x x.isLt, decide_eq_true_eq, old]
      exact ⟨fun q => q.elim (fun q => (S.mark b x q).symm) (·.2), fun q => .inr ⟨by omega, q⟩⟩)
    refine ⟨all ▸ Cycle.start S ha two ne.symm tight, ?_⟩
    have : ¬ σ.bit 13 a = true := fun q => ne ((congrFun all a) ▸ q : col k (σ.word 12) a = col k (σ.word 12) b).symm
    cases q : σ.bit 13 a; rfl; exact absurd q this
  · have := tally_all fun x : Fin k => ¬ 2 ≤ col k (σ.word 12) x ∧ ¬ σ.bit 13 x = true
    show tally _ ≤ _; omega
  · exact Nat.add_le_add_left (Nat.mul_le_mul_right _ (tally_le fun x n => n.1)) _
  · rcases inv with G | ⟨z, _⟩
    · have v5 := (same.var 5 (by decide)).trans vk
      have v44 := (same.var 44 (by decide)).trans va
      have v45 := (same.var 45 (by decide)).trans vb
      have v68 := same.var 68 (by decide)
      have w9 := same.word 9 (by decide)
      have pay {n m : Nat} (h : n < m) : n * lap k + lap k ≤ m * lap k := by
        have := Nat.mul_le_mul_right (lap k) h; rwa [Nat.succ_mul] at this
      have lap_pos : 1 ≤ lap k := by unfold lap; omega
      have body {R : State → Prop} (pos : 0 < τ.var 121) (small : τ.var 121 < size) (h : wlp B true (seqs (walk.body.drop 2)) R (τ.tick.set 121 (τ.var 121 - 1))) :
          wlp B true (seqs walk.body) R τ.tick := by
        refine step_seqs.2 (step_check.2 ⟨Nat.ne_of_gt pos, step_seqs.2 (step_set.2 ?_)⟩)
        rwa [show (Val.op .sub (.var 121) (.num 1)).val B τ.tick = τ.var 121 - 1 from op_sub.trans (by
          show (τ.var 121 + (size - 1)) % size = _
          rw [show size = 4294967296 from rfl] at small ⊢; omega)]
      by_cases z : σ.var 68 = 0
      · obtain ⟨f1, f2, f3, f4⟩ := G.first z
        have b0 : col k (σ.word 12) b = 0 := by omega
        have some : 0 < missing (col k (σ.word 12)) := Nat.lt_of_le_of_lt (Nat.zero_le _)
          (tally_lt (p := fun _ => False) (fun _ h => h.elim) (a := b) (by omega) id)
        have cost := pay some
        refine ⟨by omega, body (by omega) (by rw [f4]; decide) (turn_first hk v5 v44 v45 (v68.trans z) w9 f1 G.mate G.mark low S called ha b0 tight f2
          (by show lap k ≤ τ.turns - 1 + 1; omega) fun υ stop res left => .inr ⟨stop, ?_⟩)⟩
        have left : τ.turns - 1 + 1 ≤ υ.turns + lap k := left
        rcases res with P | F
        · exact .inl ⟨P, by omega⟩
        · have := pay F.fewer
          exact .inr ⟨F, by omega⟩
      · obtain ⟨C, lacks⟩ := G.cycle z
        have := C.left_over S lacks
        have cost := pay this
        have few := G.few
        have l := G.left
        refine ⟨by omega, body (by omega) (by rw [show size = 4294967296 from rfl]; omega) (turn_cycle hk v5 v44 v45 G.go (fun e => z (v68.symm.trans e)) w9 G.mate G.mark G.low S called C lacks
          (by show lap k ≤ τ.turns - 1 + 1; omega) (fun υ stop F less left => .inr ⟨stop, .inr ⟨F, ?_⟩⟩)
          (fun υ go' m1 m2 low' C' lacks' cnt' less left => .inl ⟨go', m1, m2, low', fun q => absurd q z, fun _ => ⟨C', lacks'⟩, ?_, ?_⟩))⟩
        · have left : τ.turns - 1 + 1 ≤ υ.turns + lap k := left
          have less := pay (m := away k (col k (σ.word 12)) (τ.bit 13)) less
          show _ ≤ υ.turns + _; omega
        · have cnt' : υ.var 121 = τ.var 121 - 1 := cnt'
          have less : away k (col k (σ.word 12)) (υ.bit 13) < away k (col k (σ.word 12)) (τ.bit 13) := less
          omega
        · have left : τ.turns - 1 + 1 ≤ υ.turns + lap k := left
          have less := pay (m := away k (col k (σ.word 12)) (τ.bit 13)) less
          show _ ≤ υ.turns + _; omega
    · exact absurd z going
  · rcases inv with G | ⟨_, i | i⟩
    · have := G.go; exact absurd (show τ.var 77 = 0 from stop) (by omega)
    · exact one τ same i.1 i.2
    · exact two τ same i.1 i.2

end Blossom
end DecoderProof.IR.Named
