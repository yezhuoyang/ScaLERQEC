import DecoderProof.BlossomSearch
import DecoderProof.RowsStages
/-!
# The stages of the matching decoder

`search_right` is the loop from one change of the heights to the next, `phases_right` the loop from one opened blossom to the next, and
`stages_right` the loop over all nodes.
-/
namespace DecoderProof.IR.Named
variable [Limits]
open Rows

theorem raised_word {k : Nat} {H H' m : Nat → Nat} {t : Nat} (h : ∀ x y, x < k → y < k → H' (cap * x + y) = Blossom.higher H m t x y) :
    tab k H' = raised (tab k H) (col k m) t := by
  funext u v
  show H' (cap * u + v) = _
  rw [h u v u.isLt v.isLt]
  unfold Blossom.higher raised
  simp only [ne_eq, Fin.ext_iff]; rfl

theorem eased_word {k : Nat} {C C' H m : Nat → Nat} {t : Nat} (h : ∀ x y, x < k → y < k → C' (cap * x + y) = Blossom.closer C H m t x y) :
    tab k C' = eased (tab k C) (tab k H) (col k m) t := by
  funext u v
  show C' (cap * u + v) = _
  rw [h u v u.isLt v.isLt]; rfl

namespace Blossom
variable {B : Board} {σ : State} {Q : State → Prop} {k : Nat} {D W : Nat} {d : Table k} {M : Map k} {r : Fin k}

/-- What `scan` finds is a change, and it is less than the slack to a free node. -/
theorem Scanned.change {H C m : Nat → Nat} {t a b o : Nat} (S : Scanned H C m k (fun _ _ => True) (fun _ _ => True) t a b o) :
    Change (tab k C) (tab k H) (col k m) t := by
  refine ⟨fun u v ne one p => (S.inner u v u.isLt v.isLt trivial (fun e => ne (Fin.ext e)) one p).1, fun u v hu hv => ?_, fun u v hu hv ne => ?_⟩
  · have hv : m v = 0 := hv
    have hu : 2 ≤ m u := hu
    have := S.outer u v u.isLt v.isLt trivial hu (by fit) (by fit)
    unfold half at this; rw [if_neg (by fit)] at this; exact this
  · have hv : 2 ≤ m v := hv
    have hu : 2 ≤ m u := hu
    have := S.outer u v u.isLt v.isLt trivial hu (by fit) (fun e => ne e.symm)
    unfold half at this; rw [if_pos (by fit), Nat.shiftRight_eq_div_pow] at this
    show 2 * t ≤ C (cap * u + v); fit

/-- No word gets too large. -/
theorem calm {C H m : Nat → Nat} {t : Nat} {P : Fin k → Map k} {U : Fin k → Prop} {Y : Fin k → Int} (Ds : D ≤ long) (Ws : W ≤ (cap - 1) * (2 * D))
    (F : Head D W d (tab k C) (tab k H) P M r U Y) (A : Change (tab k C) (tab k H) (col k m) t) (most : (t : Int) + Y r ≤ 2 * D) {u : Nat} (hu : u < k) :
    Calm C H m t k u := by
  have high : W + 2 * D ≤ 2 * (cap * long) := by
    have a := Nat.mul_le_mul_left cap Ds
    have b : (cap - 1) * (2 * D) + 2 * D = 2 * (cap * D) := by
      rw [← Nat.succ_mul, show (cap - 1).succ = cap by have := bounds; fit, Nat.mul_left_comm]
    omega
  have room := bounds
  refine ⟨fun v hv => ?_, fun v hv => ?_, fun v hv one ne p => A.inner ⟨u, hu⟩ ⟨v, hv⟩ (fun e => ne (Fin.mk.inj e)) one p, fun v hv no => ?_⟩
  · have := F.high ⟨u, hu⟩ ⟨v, hv⟩
    have : (H (cap * u + v) : Int) ≤ 1 + W + Y r := this
    rw [show size = 4294967296 from rfl]; fit
  · have := F.slack ⟨u, hu⟩ ⟨v, hv⟩
    have : (C (cap * u + v) : Int) ≤ 2 * D + 2 * W + 2 * Y r := this
    rw [show size = 4294967296 from rfl]; fit
  · have a : 2 ≤ m u → m v = 0 → t ≤ C (cap * u + v) := A.reach ⟨u, hu⟩ ⟨v, hv⟩
    have b : 2 ≤ m v → m u = 0 → t ≤ C (cap * v + u) := A.reach ⟨v, hv⟩ ⟨u, hu⟩
    have c : 2 ≤ m u → 2 ≤ m v → m u ≠ m v → 2 * t ≤ C (cap * u + v) := A.outer ⟨u, hu⟩ ⟨v, hv⟩
    have s : C (cap * u + v) = C (cap * v + u) := F.base.sym ⟨u, hu⟩ ⟨v, hv⟩
    repeat' split
    all_goals omega

/-- The state between two turns of a search. -/
structure Seek (D W : Nat) (d : Table k) (M : Map k) (r : Fin k) (U : Fin k → Prop) (Y : Fin k → Int) (τ : State) : Prop where
  low : Low k (τ.word 10)
  stage : Stage (tab k (τ.word 8)) (tab k (τ.word 9)) (lines k (τ.word 10)) (col k (τ.word 12)) M r
  called : Called (col k (τ.word 12))
  head : Head D W d (tab k (τ.word 8)) (tab k (τ.word 9)) (lines k (τ.word 10)) M r U Y

/-- The state after a search in which `r` has got a partner. -/
structure Found (D W : Nat) (d : Table k) (M : Map k) (r : Fin k) (τ : State) : Prop where
  low : Low k (τ.word 10)
  mate : ∀ x < k, τ.word 11 x < k
  rest : ∃ Y, Rest D (W + 2 * D) d (tab k (τ.word 8)) (tab k (τ.word 9)) (lines k (τ.word 10)) (dest k (τ.word 11)) Y
  now : dest k (τ.word 11) r ≠ r
  more : ∀ v, dest k (τ.word 11) v = v → M v = v

/-- The state after a search in which a blossom has opened. -/
structure Opened (D W : Nat) (d : Table k) (M : Map k) (r : Fin k) (n : Nat) (τ : State) : Prop where
  low : Low k (τ.word 10)
  head : ∃ U Y, Head D W d (tab k (τ.word 8)) (tab k (τ.word 9)) (lines k (τ.word 10)) M r U Y ∧ rank (tab k (τ.word 9)) U < n

/-- What a turn of a search costs at most. -/
def beat (k : Nat) : Nat := 2 * (k * (k + 1)) + k + 1 + lap k

omit [Limits] in
theorem rank_grow {h h' : Table k} {U : Fin k → Prop} {m m' : Fin k → Nat} (more : ∀ v, 2 ≤ m v → 2 ≤ m' v)
    (less : ∀ v w, 0 < h' v w → ¬ 2 ≤ m v → 0 < h v w) : rank h' (fun x => U x ∨ 2 ≤ m' x) ≤ rank h fun x => U x ∨ 2 ≤ m x :=
  rank_le (fun v => Or.imp_right (more v)) fun v w p o _ => less v w p fun q => o (.inr (more v q))

/-- The state after `raise`, or without it if the change is 0. -/
structure Lifted (k : Nat) (σ : State) (t : Nat) (τ : State) : Prop where
  high : tab k (τ.word 9) = raised (tab k (σ.word 9)) (col k (σ.word 12)) t
  slack : tab k (τ.word 8) = eased (tab k (σ.word 8)) (tab k (σ.word 9)) (col k (σ.word 12)) t

theorem scan_words {n : Nat} : Name.word n ∉ (seqs (search.body.take 9)).writes := fun h =>
  nomatch List.all_eq_true.1 (show ((seqs (search.body.take 9)).writes.all fun | .word _ => false | _ => true) = true by free) _ h

theorem around_words {n : Nat} : Name.word n ∉ around.writes := fun h =>
  nomatch List.all_eq_true.1 (show (around.writes.all fun | .word _ => false | _ => true) = true by free) _ h

/-- The pair `a`, `b` is tight: `a` is outer, and `b` is in another outer blossom or not reached. -/
structure Tight (k a b : Nat) (σ : State) : Prop where
  first : a < k
  second : b < k
  outer : 1 < σ.word 12 a
  far : σ.word 12 b ≠ 1
  apart : σ.word 12 b ≠ σ.word 12 a
  slack : σ.word 8 (cap * a + b) = 0

/-- **All numbers change by `least`**: then a pair is tight, or a blossom opens. -/
theorem raised_right {U : Fin k → Prop} {Y : Fin k → Int} (hk : k ≤ cap) (even : k % 2 = 0) (dsym : ∀ u v, d u v = d v u) (dle : ∀ u v, d u v ≤ D)
    (Ds : D ≤ long) (Ws : W ≤ (cap - 1) * (2 * D)) (vk : σ.var 5 = k) (I : Seek D W d M r U Y σ)
    (n1 : Scanned (σ.word 9) (σ.word 8) (σ.word 12) k (fun _ _ => True) (fun _ _ => True) (σ.var 43) (σ.var 44) (σ.var 45) (σ.var 42))
    (enough : k * (k + 1) ≤ σ.turns)
    (one : ∀ τ, σ.var 42 = 0 → Tight k (σ.var 44) (σ.var 45) τ → (∃ Y, Seek D W d M r U Y τ ∧ Y r ≤ 2 * D) →
      rank (tab k (τ.word 9)) (fun x => U x ∨ 2 ≤ col k (τ.word 12) x) ≤ rank (tab k (σ.word 9)) (fun x => U x ∨ 2 ≤ col k (σ.word 12) x) →
      σ.turns ≤ τ.turns + k * (k + 1) → Q τ)
    (two : ∀ τ, σ.var 42 = 1 → Opened D W d M r (rank (tab k (σ.word 9)) fun x => U x ∨ 2 ≤ col k (σ.word 12) x) τ →
      σ.turns ≤ τ.turns + k * (k + 1) → Q τ) :
    wlp B true (seqs ((search.body.drop 9).take 2)) Q σ := by
  obtain ⟨S, called, H⟩ := I.3 |> fun h => (⟨I.2, h, I.4⟩ : _ ∧ _ ∧ _)
  have own : M r = r := H.base.own
  have C := n1.change
  -- there is another node without a partner, so `t` is not large
  obtain ⟨e, er, free⟩ := another even H.base.row.twice own
  have most : (σ.var 43 : Int) + Y r ≤ 2 * D := by
    have := H.least dle er free
    have := C.reach r e S.root (S.free e free er)
    omega
  have pos := H.pos
  have lt : σ.var 43 < 4294967295 := by fit
  -- the same for all changes
  have rest (τ : State) (s2 : But (.var 59 :: raise.writes) σ τ) (L : Lifted k σ (σ.var 43) τ) (l2 : σ.turns ≤ τ.turns + k * (k + 1)) : Q τ := by
    have y10 : τ.word 10 = σ.word 10 := s2.word 10 (by free)
    have y12 : τ.word 12 = σ.word 12 := s2.word 12 (by free)
    rcases n1.flag with o | o
    · -- the pair is tight
      obtain ⟨la, lb, ma, mb, ne, eq⟩ := n1.tight o lt
      have H' : Head D W d (tab k (τ.word 8)) (tab k (τ.word 9)) (lines k (τ.word 10)) M r U fun v => Y v + risen (col k (σ.word 12)) (σ.var 43) v := by
        rw [L.slack, L.high, y10]; exact H.rise S C
      have S' : Stage (tab k (τ.word 8)) (tab k (τ.word 9)) (lines k (τ.word 10)) (col k (τ.word 12)) M r := by
        rw [L.slack, L.high, y10, y12]
        exact S.rise C fun u v ne one p => (n1.inner u v u.isLt v.isLt trivial (fun e => ne (Fin.ext e)) one p).2 o
      have tight : tab k (τ.word 8) ⟨_, la⟩ ⟨_, lb⟩ = 0 := by rw [L.slack]; exact H.tight S dsym ma mb ne eq
      refine one τ o ⟨la, lb, y12 ▸ ma, y12 ▸ mb, y12 ▸ ne, tight⟩ ⟨_, ⟨y10 ▸ I.low, S', y12 ▸ called, H'⟩, ?_⟩ ?_ l2
      · have root : 2 ≤ col k (σ.word 12) r := S.root
        rw [show risen (col k (σ.word 12)) (σ.var 43) r = σ.var 43 from if_pos root]; fit
      · rw [L.high, y12]; exact rank_grow (fun _ => id) fun v w q o => (raised_pos q).resolve_right fun q => o q.1
    · -- a blossom has opened
      obtain ⟨u, v, hu, hv, ne, one, p, eq⟩ := n1.opens o
      refine two τ o ⟨y10 ▸ I.low, ?_⟩ l2
      have op := H.opened S C (u := ⟨u, hu⟩) (v := ⟨v, hv⟩) (fun e => ne (Fin.mk.inj e)) one p eq
      rw [← L.slack, ← L.high, ← y10] at op; exact ⟨_, _, op⟩
  simp only [search.body, List.drop, List.take]
  refine step_seqs.2 (step_check.2 ⟨yes.2 lt, step_one.2 (step_ite.2 ⟨fun _ => ?_, fun z => step_skip.2 (rest σ .rfl ?_ (by fit))⟩)⟩)
  · have first : But (.var 59 :: raise.writes) σ { σ with var := write (write (write σ.var 59 (σ.var 5)) 58 0) 60 cap } :=
      ⟨fun y o => (if_neg fun e : y = 60 => o (by subst e; free)).trans ((if_neg fun e : y = 58 => o (by subst e; free)).trans
          (if_neg fun e : y = 59 => o (by subst e; free))),
        fun _ _ => rfl, fun _ _ => rfl, rfl, fun _ => rfl⟩
    refine raise_right (σ := { σ with var := write (write (write σ.var 59 (σ.var 5)) 58 0) 60 cap }) hk rfl vk rfl vk (fun u hu => ?_)
      enough fun τ2 s2 h9 h8 l2 => rest τ2 (first.trans s2 (fun _ m => m) fun _ m => .tail _ m) ⟨?_, ?_⟩ l2
    · show Calm (σ.word 8) (σ.word 9) (σ.word 12) (σ.var 43) k u
      exact calm Ds Ws H C most hu
    · exact raised_word h9
    · exact eased_word h8
  · have z : σ.var 43 = 0 := z
    rw [z]; exact ⟨by rw [raised_none], by rw [eased_none]⟩

/-- What is done with a tight pair. -/
def used : List Cmd := [.check (.op .ltu (.var 45) (.num cap)), .set 68 (.word 12 (.var 45)), .set 70 (.var 5), .set 69 (.num 0), .set 71 (.num cap), around,
  .set 77 (.num 1), .set 121 (.num cap), walk]

/-- **Along the pair, and around the cycle**: `r` gets a partner, or more nodes are outer. -/
theorem walked_right {U : Fin k → Prop} {Y : Fin k → Int} (hk : k ≤ cap) (vk : σ.var 5 = k)
    (T : Tight k (σ.var 44) (σ.var 45) σ) (I : Seek D W d M r U Y σ) (most : Y r ≤ 2 * D) (old : σ.var 68 = σ.word 12 (σ.var 45))
    (side : ∀ x < k, σ.bit 13 x = decide (0 < σ.word 9 (cap * σ.var 45 + x) ∨ (0 < σ.var 68 ∧ σ.word 12 x = σ.var 68)))
    (enough : missing (col k (σ.word 12)) * lap k ≤ σ.turns)
    (found : ∀ τ, Found D W d M r τ → σ.turns ≤ τ.turns + lap k → Q τ)
    (next : ∀ τ, τ.word 11 = σ.word 11 → Seek D W d M r U Y τ → tab k (τ.word 9) = tab k (σ.word 9) →
      (∀ x, 2 ≤ col k (σ.word 12) x → 2 ≤ col k (τ.word 12) x) → missing (col k (τ.word 12)) < missing (col k (σ.word 12)) →
      σ.turns + missing (col k (τ.word 12)) * lap k ≤ τ.turns + missing (col k (σ.word 12)) * lap k → Q τ) :
    wlp B true (seqs (used.drop 6)) Q σ := by
  obtain ⟨la, lb, ma, mb, ne, tight⟩ := T
  obtain ⟨a, ea⟩ : ∃ a : Fin k, σ.var 44 = a := ⟨⟨_, la⟩, rfl⟩
  obtain ⟨b, eb⟩ : ∃ b : Fin k, σ.var 45 = b := ⟨⟨_, lb⟩, rfl⟩
  rw [ea] at ma ne tight; rw [eb] at mb ne tight old side
  refine step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_one.2 (walk_right (M := M) (r := r) hk vk ea eb rfl rfl old I.low I.stage I.called ma mb ne tight side enough
    (fun υ s4 P l4 => ?_) fun υ s4 F l4 => ?_)))))
  · have v8 : υ.word 8 = σ.word 8 := s4.word 8 (by free)
    have v9 : υ.word 9 = σ.word 9 := s4.word 9 (by free)
    have v10 : υ.word 10 = σ.word 10 := P.same
    obtain ⟨R, now, more⟩ := I.head.done I.stage.within most P.row
    exact found υ ⟨v10 ▸ I.low, P.low, ⟨Y, by rw [v8, v9, v10]; exact R⟩, now, more⟩ l4
  · have v8 : υ.word 8 = σ.word 8 := s4.word 8 (by free)
    have v9 : υ.word 9 = σ.word 9 := s4.word 9 (by free)
    refine next υ F.same ⟨F.low, by rw [v8, v9]; exact F.stage, F.called, ?_⟩ (by rw [v9]) F.more F.fewer l4
    rw [v8, v9]; exact I.head.rows F.stage.within

/-- **A tight pair is used**: `r` gets a partner, or more nodes are outer. -/
theorem paired_right {U : Fin k → Prop} {Y : Fin k → Int} (hk : k ≤ cap) (vk : σ.var 5 = k) (vo : σ.var 42 = 0)
    (T : Tight k (σ.var 44) (σ.var 45) σ) (I : Seek D W d M r U Y σ) (most : Y r ≤ 2 * D) (enough : k + missing (col k (σ.word 12)) * lap k ≤ σ.turns)
    (found : ∀ τ, Found D W d M r τ → σ.turns ≤ τ.turns + (k + lap k) → Q τ)
    (next : ∀ τ, τ.word 11 = σ.word 11 → Seek D W d M r U Y τ → tab k (τ.word 9) = tab k (σ.word 9) →
      (∀ x, 2 ≤ col k (σ.word 12) x → 2 ≤ col k (τ.word 12) x) → missing (col k (τ.word 12)) < missing (col k (σ.word 12)) →
      σ.turns + missing (col k (τ.word 12)) * lap k ≤ τ.turns + (k + missing (col k (σ.word 12)) * lap k) → Q τ) :
    wlp B true (seqs ((search.body.drop 11).take 1)) Q σ := by
  have hb := T.second
  refine step_one.2 (step_ite.2 ⟨fun _ => ?_, fun z => absurd (yes.2 (show σ.var 42 < 1 by fit)) (fun n => n z)⟩)
  show wlp B true (seqs (used.take 6 ++ used.drop 6)) Q σ
  refine wlp_seqs.2 (wlp_part ?_)
  simp only [used, List.take]
  run around
  refine ⟨by fit, around_right hk hb rfl vk rfl rfl (by show _ ≤ σ.turns; fit) fun τ s0 n l s => ?_⟩
  have w : τ.word = σ.word := funext fun n => s0.word n around_words
  have x45 : τ.var 45 = σ.var 45 := s0.var 45 (by free)
  have x68 : τ.var 68 = σ.word 12 (σ.var 45) := s0.var 68 (by free)
  have l : σ.turns ≤ τ.turns + k := l
  refine walked_right (U := U) (Y := Y) (M := M) (r := r) hk ((s0.var 5 (by free)).trans vk) (by rw [s0.var 44 (by free), x45]; exact ⟨T.first, T.second, w ▸ T.outer, w ▸ T.far, w ▸ T.apart, w ▸ T.slack⟩)
    ⟨w ▸ I.low, w ▸ I.stage, w ▸ I.called, w ▸ I.head⟩ most (by rw [x68, w, x45]) (fun x hx => by rw [x68, w, x45]; exact n x hx) (by rw [w]; fit)
    (fun υ F l' => found υ F (by fit)) fun υ m J high more fewer l' => ?_
  rw [w] at m high more fewer l'
  exact next υ m J high more fewer (by fit)

theorem turn_search {U : Fin k → Prop} {Y : Fin k → Int} (hk : k ≤ cap) (even : k % 2 = 0) (dsym : ∀ u v, d u v = d v u) (dle : ∀ u v, d u v ≤ D)
    (Ds : D ≤ long) (Ws : W ≤ (cap - 1) * (2 * D)) (vk : σ.var 5 = k) (vr : σ.var 30 = r) (low : ∀ x < k, σ.word 11 x < k) (mate : dest k (σ.word 11) = M)
    (vo : σ.var 42 = 0) (cnt : 0 < σ.var 122) (small : σ.var 122 < size) (I : Seek D W d M r U Y σ)
    (enough : beat k + missing (col k (σ.word 12)) * lap k ≤ σ.turns + 1)
    (found : ∀ τ, τ.var 123 = 0 → Found D W d M r τ → σ.turns + 1 ≤ τ.turns + beat k → Q τ)
    (opened : ∀ τ, τ.var 123 = 0 → τ.word 11 = σ.word 11 → Opened D W d M r (rank (tab k (σ.word 9)) fun x => U x ∨ 2 ≤ col k (σ.word 12) x) τ →
      σ.turns + 1 ≤ τ.turns + beat k → Q τ)
    (next : ∀ τ, τ.var 123 = 1 → τ.word 11 = σ.word 11 → τ.var 42 = 0 → τ.var 122 + 1 = σ.var 122 → (∃ Y, Seek D W d M r U Y τ) →
      rank (tab k (τ.word 9)) (fun x => U x ∨ 2 ≤ col k (τ.word 12) x) ≤ rank (tab k (σ.word 9)) (fun x => U x ∨ 2 ≤ col k (σ.word 12) x) →
      missing (col k (τ.word 12)) < missing (col k (σ.word 12)) →
      σ.turns + 1 + missing (col k (τ.word 12)) * lap k + lap k ≤ τ.turns + beat k + missing (col k (σ.word 12)) * lap k → Q τ) :
    wlp B true (seqs search.body) Q σ := by
  obtain ⟨S, called, H⟩ := I.3 |> fun h => (⟨I.2, h, I.4⟩ : _ ∧ _ ∧ _)
  have cv : (σ.var 122 + (size - 1)) % size = σ.var 122 - 1 := by
    rw [show size = 4294967296 from rfl] at small ⊢; fit
  have own : M r = r := H.base.own
  have wr : σ.word 11 r = r := by rw [← dest_low low r, mate, own]
  obtain ⟨e, er, free⟩ := another even H.base.row.twice own
  have some : 0 < missing (col k (σ.word 12)) := Nat.lt_of_le_of_lt (Nat.zero_le _)
    (tally_lt (p := fun _ => False) (fun _ h => h.elim) (a := e) (by have := S.free e free er; fit) id)
  have once : lap k ≤ missing (col k (σ.word 12)) * lap k := Nat.le_mul_of_pos_left _ some
  rw [show search.body = search.body.take 9 ++ ((search.body.drop 9).take 2 ++ ((search.body.drop 11).take 1 ++ search.body.drop 12)) from rfl]
  refine wlp_seqs.2 (wlp_part ?_)
  simp only [search.body, List.take]
  run search.body
  rw [cv]
  refine ⟨by fit, scan_right hk rfl vk rfl vk rfl vo (by unfold beat at enough; show _ ≤ σ.turns; fit) fun τ1 s0 n1 l1 s1 => ?_⟩
  have x122 : τ1.var 122 = σ.var 122 - 1 := s0.var 122 (by free)
  have w1 : τ1.word = σ.word := funext fun n => s1.word n scan_words
  have l1 : σ.turns ≤ τ1.turns + k * (k + 1) := l1
  have n1 : Scanned (τ1.word 9) (τ1.word 8) (τ1.word 12) k (fun _ _ => True) (fun _ _ => True) (τ1.var 43) (τ1.var 44) (τ1.var 45) (τ1.var 42) := by
    rw [w1]; exact n1
  -- all numbers change by `least`
  refine wlp_seqs.2 (wlp_part (raised_right (U := U) (Y := Y) hk even dsym dle Ds Ws ((s1.var 5 (by free)).trans vk) ⟨w1 ▸ I.low, w1 ▸ I.stage, w1 ▸ I.called, w1 ▸ I.head⟩ n1
    (by unfold beat at enough; fit) (fun τ2 o T ⟨Z, J, most⟩ ranks l2 s2 => ?_) fun τ2 o F l2 s2 => ?_))
  · -- a blossom has opened
    have y11 : τ2.word 11 = σ.word 11 := (s2.word 11 (by free)).trans (by rw [w1])
    have x42 : τ2.var 42 = 1 := (s2.var 42 (by free)).trans o
    rw [w1] at F
    simp only [List.drop, List.take, List.cons_append, List.nil_append]
    run search.body
    rw [x42]
    refine ⟨fun q => absurd q (by fit), fun _ _ => opened _ ?_ y11 ⟨F.low, F.head⟩ ?_⟩
    · show (if _ ∧ _ then 1 else 0) = 0
      rw [if_neg (by fit)]
    · show _ ≤ τ2.turns + _
      unfold beat; fit
  · have y11 : τ2.word 11 = σ.word 11 := (s2.word 11 (by free)).trans (by rw [w1])
    have y12 : τ2.word 12 = σ.word 12 := (s2.word 12 (by free)).trans (by rw [w1])
    rw [w1] at ranks
    -- the tight pair is used
    refine wlp_seqs.2 (wlp_part (paired_right hk ((s2.var 5 (by free)).trans ((s1.var 5 (by free)).trans vk)) ((s2.var 42 (by free)).trans o)
      (by rw [s2.var 44 (by free), s2.var 45 (by free)]; exact T) J most (by rw [y12]; unfold beat at enough; fit) (fun υ F l3 s3 => ?_)
      fun υ m J' high more fewer l3 s3 => ?_))
    · have v30 : υ.var 30 = r := (s3.var 30 (by free)).trans ((s2.var 30 (by free)).trans ((s1.var 30 (by free)).trans vr))
      simp only [List.drop]
      run search.body
      refine fun _ => found _ ?_ ⟨F.low, F.mate, F.rest, F.now, F.more⟩ ?_
      · show (if υ.word 11 (υ.var 30) = υ.var 30 ∧ _ then 1 else 0) = 0
        rw [v30, if_neg fun q => F.now (dest_eq q.1)]
      · show _ ≤ υ.turns + _
        unfold beat; fit
    · have v30 : υ.var 30 = r := (s3.var 30 (by free)).trans ((s2.var 30 (by free)).trans ((s1.var 30 (by free)).trans vr))
      have v42 : υ.var 42 = 0 := (s3.var 42 (by free)).trans ((s2.var 42 (by free)).trans o)
      have v122 : υ.var 122 = σ.var 122 - 1 := (s3.var 122 (by free)).trans ((s2.var 122 (by free)).trans x122)
      have v11 : υ.word 11 = σ.word 11 := m.trans y11
      rw [y12] at more fewer l3
      simp only [List.drop]
      run search.body
      refine fun _ => next _ ?_ v11 v42 (by show υ.var 122 + 1 = _; fit) ⟨Z, J'.low, J'.stage, J'.called, J'.head⟩ ?_ fewer ?_
      · show (if υ.word 11 (υ.var 30) = υ.var 30 ∧ υ.var 42 < 1 then 1 else 0) = 1
        rw [v30, v42, v11, wr, if_pos ⟨rfl, by decide⟩]
      · show rank (tab k (υ.word 9)) _ ≤ _
        rw [high]; rw [y12] at ranks
        exact Nat.le_trans (rank_le (fun v => Or.imp_right (more v)) fun v w p _ _ => p) ranks
      · show σ.turns + 1 + missing (col k (υ.word 12)) * lap k + lap k ≤ υ.turns + beat k + _
        unfold beat; fit

/-- **The search**: `r` gets a partner, or a blossom opens. -/
theorem search_right {U : Fin k → Prop} {Y : Fin k → Int} (hk : k ≤ cap) (even : k % 2 = 0) (dsym : ∀ u v, d u v = d v u) (dle : ∀ u v, d u v ≤ D)
    (Ds : D ≤ long) (Ws : W ≤ (cap - 1) * (2 * D)) (vk : σ.var 5 = k) (vr : σ.var 30 = r) (low : ∀ x < k, σ.word 11 x < k) (mate : dest k (σ.word 11) = M)
    (go : σ.var 123 = 1) (vo : σ.var 42 = 0) (cnt : missing (col k (σ.word 12)) < σ.var 122) (small : σ.var 122 ≤ cap) (I : Seek D W d M r U Y σ)
    (enough : (missing (col k (σ.word 12)) + 1) * beat k ≤ σ.turns)
    (found : ∀ τ, But search.writes σ τ → Found D W d M r τ → σ.turns ≤ τ.turns + (missing (col k (σ.word 12)) + 1) * beat k → Q τ)
    (opened : ∀ τ, But search.writes σ τ → τ.word 11 = σ.word 11 →
      Opened D W d M r (rank (tab k (σ.word 9)) fun x => U x ∨ 2 ≤ col k (σ.word 12) x) τ → σ.turns ≤ τ.turns + (missing (col k (σ.word 12)) + 1) * beat k → Q τ) :
    wlp B true search Q σ := by
  have cost {n m : Nat} (h : n < m) : n * beat k + m * lap k + beat k ≤ m * beat k + n * lap k + lap k := by
    obtain ⟨x, rfl⟩ : ∃ x, m = n + 1 + x := ⟨m - n - 1, by fit⟩
    have : lap k ≤ beat k := by unfold beat; fit
    have := Nat.mul_le_mul_left x this
    simp only [Nat.add_mul]; fit
  have bl : lap k ≤ beat k := by unfold beat; fit
  refine whiles (fun τ => (τ.var 123 = 1 ∧ τ.word 11 = σ.word 11 ∧ τ.var 42 = 0 ∧ (missing (col k (τ.word 12)) < τ.var 122 ∧ τ.var 122 ≤ cap) ∧
      (∃ Y, Seek D W d M r U Y τ) ∧
      rank (tab k (τ.word 9)) (fun x => U x ∨ 2 ≤ col k (τ.word 12) x) ≤ rank (tab k (σ.word 9)) (fun x => U x ∨ 2 ≤ col k (σ.word 12) x) ∧
      σ.turns + missing (col k (τ.word 12)) * beat k ≤ τ.turns + missing (col k (σ.word 12)) * beat k) ∨
      (τ.var 123 = 0 ∧ σ.turns ≤ τ.turns + (missing (col k (σ.word 12)) + 1) * beat k ∧ (Found D W d M r τ ∨
        (τ.word 11 = σ.word 11 ∧ Opened D W d M r (rank (tab k (σ.word 9)) fun x => U x ∨ 2 ≤ col k (σ.word 12) x) τ))))
    (.inl ⟨go, rfl, vo, ⟨cnt, small⟩, ⟨Y, I⟩, Nat.le_refl _, Nat.le_refl _⟩) (fun τ same inv going => ?_) fun τ same inv stop => ?_
  · rcases inv with ⟨_, w11, x42, x122, ⟨Y, I⟩, ranks, left⟩ | ⟨z, _⟩
    · rw [Nat.add_mul, Nat.one_mul] at enough
      have pay : missing (col k (τ.word 12)) * lap k ≤ missing (col k (τ.word 12)) * beat k := Nat.mul_le_mul_left _ bl
      have := bl
      have pos : 1 ≤ beat k := by unfold beat; fit
      refine ⟨by fit, turn_search (σ := τ.tick) (U := U) (Y := Y) hk even dsym dle Ds Ws ((same.var 5 (by free)).trans vk) ((same.var 30 (by free)).trans vr)
        (w11 ▸ low) (w11 ▸ mate) x42 (by show 0 < τ.var 122; fit) (by show τ.var 122 < size; rw [show size = 4294967296 from rfl]; fit) ⟨I.low, I.stage, I.called, I.head⟩
        (by show _ + missing (col k (τ.word 12)) * lap k ≤ τ.turns - 1 + 1; fit) (fun υ stop F left => .inr ⟨stop, ?_, .inl F⟩) (fun υ stop m F left => .inr ⟨stop, ?_, .inr ⟨m.trans w11, ?_⟩⟩)
        fun υ go m o c S more fewer left => .inl ⟨go, m.trans w11, o, ?_, S, Nat.le_trans more ranks, ?_⟩⟩
      · have left : τ.turns - 1 + 1 ≤ υ.turns + beat k := left
        rw [Nat.add_mul, Nat.one_mul]; fit
      · have left : τ.turns - 1 + 1 ≤ υ.turns + beat k := left
        rw [Nat.add_mul, Nat.one_mul]; fit
      · obtain ⟨V, Z, H, l⟩ := F.head
        exact ⟨F.low, V, Z, H, Nat.lt_of_lt_of_le l ranks⟩
      · have c : υ.var 122 + 1 = τ.var 122 := c
        have fewer : missing (col k (υ.word 12)) < missing (col k (τ.word 12)) := fewer
        omega
      · have left : τ.turns - 1 + 1 + missing (col k (υ.word 12)) * lap k + lap k ≤ υ.turns + beat k + missing (col k (τ.word 12)) * lap k := left
        have := cost (n := missing (col k (υ.word 12))) (m := missing (col k (τ.word 12))) fewer
        omega
    · exact absurd z going
  · rcases inv with ⟨z, _⟩ | ⟨_, left, F | ⟨m, F⟩⟩
    · exact absurd (show τ.var 123 = 0 from stop) (by fit)
    · exact found τ same F left
    · exact opened τ same m F left

/-- What a search costs at most, from one opened blossom to the next. -/
def reach (k : Nat) : Nat := k * beat k + k * (k + 1) + 1

/-- **A search starts**: only the blossom of `r` is reached, and each of its nodes gets a row. -/
theorem restarted_right {U : Fin k → Prop} {Y : Fin k → Int} (hk : k ≤ cap) (vk : σ.var 5 = k) (vr : σ.var 30 = r) (low : ∀ x < k, σ.word 11 x < k)
    (mate : dest k (σ.word 11) = M) (rows : Low k (σ.word 10)) (H : Head D W d (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (σ.word 10)) M r U Y)
    (enough : k * (k + 1) ≤ σ.turns) (h : ∀ τ, Seek D W d M r U Y τ → σ.turns ≤ τ.turns + k * (k + 1) → Q τ) :
    wlp B true (seqs ((phases.body.drop 2).take 4)) Q σ := by
  simp only [phases.body, List.drop, List.take]
  run restart
  refine restart_right hk r.isLt rfl vk rfl vr vk enough fun τ1 s1 n1 c1 l1 => ?_
  have y8 : τ1.word 8 = σ.word 8 := s1.word 8 (by free)
  have y9 : τ1.word 9 = σ.word 9 := s1.word 9 (by free)
  have marks : col k (τ1.word 12) = fresh (tab k (σ.word 9)) r := funext fun x => n1 x x.isLt
  obtain ⟨low1, rows1⟩ := spread_word (R := σ.word 10) (R' := τ1.word 10) (N := σ.word 11) (H := σ.word 9) (c := r) hk rows low c1
  rw [mate] at rows1
  have S : Stage (tab k (τ1.word 8)) (tab k (τ1.word 9)) (lines k (τ1.word 10)) (col k (τ1.word 12)) M r := by
    rw [marks, y8, y9, rows1]; exact H.base.start
  refine h _ ⟨low1, S, fun x hx => ?_, ?_⟩ l1
  · rw [marks] at hx ⊢
    have one : fresh (tab k (σ.word 9)) r r = r + 2 := if_pos (H.base.heights.own r)
    have : fresh (tab k (σ.word 9)) r x = r + 2 := by
      by_cases p : 0 < tab k (σ.word 9) r x
      · exact if_pos p
      · unfold fresh at hx; rw [if_neg p] at hx; fit
    exact ⟨r, this, by rw [one, this]⟩
  · have := S.within
    rw [y8, y9] at this ⊢; exact H.rows this

theorem turn_phases {U : Fin k → Prop} {Y : Fin k → Int} (hk : k ≤ cap) (even : k % 2 = 0) (dsym : ∀ u v, d u v = d v u) (dle : ∀ u v, d u v ≤ D)
    (Ds : D ≤ long) (Ws : W ≤ (cap - 1) * (2 * D)) (vk : σ.var 5 = k) (vr : σ.var 30 = r) (low : ∀ x < k, σ.word 11 x < k) (mate : dest k (σ.word 11) = M)
    (cnt : 0 < σ.var 124) (small : σ.var 124 < size) (rows : Low k (σ.word 10)) (H : Head D W d (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (σ.word 10)) M r U Y)
    (enough : reach k ≤ σ.turns + 1)
    (found : ∀ τ, τ.var 125 = 0 → Found D W d M r τ → σ.turns + 1 ≤ τ.turns + reach k → Q τ)
    (opened : ∀ τ, τ.var 125 = 1 → τ.word 11 = σ.word 11 → τ.var 124 + 1 = σ.var 124 → Opened D W d M r (rank (tab k (σ.word 9)) U) τ →
      σ.turns + 1 ≤ τ.turns + reach k → Q τ) :
    wlp B true (seqs phases.body) Q σ := by
  have cv : (σ.var 124 + (size - 1)) % size = σ.var 124 - 1 := by
    rw [show size = 4294967296 from rfl] at small ⊢; fit
  have hr := r.isLt
  have own : M r = r := H.base.own
  have wr : σ.word 11 r = r := by rw [← dest_low low r, mate, own]
  rw [show phases.body = phases.body.take 2 ++ ((phases.body.drop 2).take 4 ++ phases.body.drop 6) from rfl]
  refine wlp_seqs.2 ?_
  simp only [phases.body, List.take]
  run phases.body
  rw [cv]
  refine ⟨by fit, wlp_seqs.2 (wlp_part (restarted_right (U := U) (Y := Y) hk vk vr low mate rows H (by unfold reach at enough; show _ ≤ σ.turns; fit)
    fun τ1 ⟨low1, S, called, H1⟩ l1 s1 => ?_))⟩
  have x5 : τ1.var 5 = k := (s1.var 5 (by free)).trans vk
  have x30 : τ1.var 30 = r := (s1.var 30 (by free)).trans vr
  have x124 : τ1.var 124 = σ.var 124 - 1 := s1.var 124 (by free)
  have y9 : τ1.word 9 = σ.word 9 := s1.word 9 (by free)
  have y11 : τ1.word 11 = σ.word 11 := s1.word 11 (by free)
  have l1 : σ.turns ≤ τ1.turns + k * (k + 1) := l1
  have few : missing (col k (τ1.word 12)) < k :=
    Nat.lt_of_lt_of_le (tally_lt (q := fun _ => True) (fun _ _ => trivial) (a := r) trivial fun n => n S.root) (tally_all _)
  have cost := Nat.mul_le_mul_right (beat k) (show missing (col k (τ1.word 12)) + 1 ≤ k from few)
  have rest (τ : State) (s : But search.writes { τ1 with var := write (write (write τ1.var 42 0) 122 cap) 123 1 } τ) : τ.var 30 = r ∧ τ.var 124 = σ.var 124 - 1 :=
    ⟨(s.var 30 (by free)).trans x30, (s.var 124 (by free)).trans x124⟩
  simp only [List.drop]
  run phases.body
  rw [x30, y11, wr, if_pos ⟨rfl, by decide⟩]
  refine fun _ => search_right (U := U) (Y := Y) hk even dsym dle Ds Ws x5 x30 (by show ∀ x < k, τ1.word 11 x < k; rw [y11]; exact low)
    (by show dest k (τ1.word 11) = M; rw [y11]; exact mate) rfl rfl (by show _ < cap; exact Nat.lt_of_lt_of_le few hk) (Nat.le_refl cap) ⟨low1, S, called, H1⟩
    (by unfold reach at enough; show (missing (col k (τ1.word 12)) + 1) * beat k ≤ τ1.turns; fit) (fun υ s4 F l4 => ?_) fun υ s4 m F l4 => ?_
  · have left : τ1.turns ≤ υ.turns + (missing (col k (τ1.word 12)) + 1) * beat k := l4
    obtain ⟨v30, v124⟩ := rest υ s4
    run phases.body
    refine fun _ => found _ ?_ ⟨F.low, F.mate, F.rest, F.now, F.more⟩ ?_
    · show (if υ.word 11 (υ.var 30) = υ.var 30 then 1 else 0) = 0
      rw [v30, if_neg fun q => F.now (dest_eq q)]
    · show _ ≤ υ.turns + _
      unfold reach; fit
  · have left : τ1.turns ≤ υ.turns + (missing (col k (τ1.word 12)) + 1) * beat k := l4
    obtain ⟨v30, v124⟩ := rest υ s4
    have m : υ.word 11 = σ.word 11 := m.trans y11
    run phases.body
    refine fun _ => opened _ ?_ m (by show υ.var 124 + 1 = _; fit) ⟨F.low, ?_⟩ ?_
    · show (if υ.word 11 (υ.var 30) = υ.var 30 then 1 else 0) = 1
      rw [v30, m, if_pos wr]
    · obtain ⟨V, Z, H, l⟩ := F.head
      have l : rank (tab k (υ.word 9)) V < rank (tab k (τ1.word 9)) fun x => U x ∨ 2 ≤ col k (τ1.word 12) x := l
      rw [y9] at l
      exact ⟨V, Z, H, Nat.lt_of_lt_of_le l (rank_le (fun _ => .inl) fun _ _ p _ _ => p)⟩
    · show _ ≤ υ.turns + _
      unfold reach; fit

/-- **All searches from `r`**, until it has a partner. -/
theorem phases_right {Y : Fin k → Int} (hk : k ≤ cap) (even : k % 2 = 0) (dsym : ∀ u v, d u v = d v u) (dle : ∀ u v, d u v ≤ D)
    (Ds : D ≤ long) (Ws : W ≤ (cap - 1) * (2 * D)) (vk : σ.var 5 = k) (vr : σ.var 30 = r) (low : ∀ x < k, σ.word 11 x < k) (mate : dest k (σ.word 11) = M)
    (go : σ.var 125 = 1) (cnt : σ.var 124 = cap) (rows : Low k (σ.word 10))
    (H : Head D W d (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (σ.word 10)) M r (fun _ => False) Y) (enough : k * reach k ≤ σ.turns)
    (h : ∀ τ, But phases.writes σ τ → Found D W d M r τ → σ.turns ≤ τ.turns + k * reach k → Q τ) : wlp B true phases Q σ := by
  have pos : 1 ≤ reach k := by unfold reach; fit
  have start : rank (tab k (σ.word 9)) (fun _ => False) < k := rank_less (Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt)
  have cost {n : Nat} (l : n < k) : n * reach k + reach k ≤ k * reach k := by
    have := Nat.mul_le_mul_right (reach k) (show n + 1 ≤ k from l); rwa [Nat.add_mul, Nat.one_mul] at this
  refine whiles (fun τ => (τ.var 125 = 1 ∧ τ.word 11 = σ.word 11 ∧ τ.var 124 ≤ cap ∧ Low k (τ.word 10) ∧ (∃ U Y, Head D W d (tab k (τ.word 8)) (tab k (τ.word 9))
      (lines k (τ.word 10)) M r U Y ∧ rank (tab k (τ.word 9)) U < τ.var 124 ∧ rank (tab k (τ.word 9)) U < k ∧
      σ.turns + rank (tab k (τ.word 9)) U * reach k + reach k ≤ τ.turns + k * reach k)) ∨
      (τ.var 125 = 0 ∧ σ.turns ≤ τ.turns + k * reach k ∧ Found D W d M r τ))
    (.inl ⟨go, rfl, by fit, rows, _, Y, H, by fit, start, by have := cost start; fit⟩) (fun τ same inv going => ?_) fun τ same inv stop => ?_
  · rcases inv with ⟨_, w11, x124, rows, U, Y, H, ranks, below, left⟩ | ⟨z, _⟩
    · refine ⟨by fit, turn_phases (σ := τ.tick) (U := U) (Y := Y) hk even dsym dle Ds Ws ((same.var 5 (by free)).trans vk) ((same.var 30 (by free)).trans vr)
        (w11 ▸ low) (w11 ▸ mate) (by show 0 < τ.var 124; fit) (by show τ.var 124 < size; rw [show size = 4294967296 from rfl]; fit) rows H
        (by show _ ≤ τ.turns - 1 + 1; fit) (fun υ stop F left => .inr ⟨stop, ?_, F⟩) fun υ go m c F left => ?_⟩
      · have left : τ.turns - 1 + 1 ≤ υ.turns + reach k := left
        omega
      · have left : τ.turns - 1 + 1 ≤ υ.turns + reach k := left
        have c : υ.var 124 + 1 = τ.var 124 := c
        obtain ⟨V, Z, H, l⟩ := F.head
        have l : rank (tab k (υ.word 9)) V < rank (tab k (τ.word 9)) U := l
        have := Nat.mul_le_mul_right (reach k) (show _ + 1 ≤ _ from l)
        rw [Nat.add_mul, Nat.one_mul] at this
        exact .inl ⟨go, m.trans w11, by fit, F.low, V, Z, H, by fit, by fit, by fit⟩
    · exact absurd z going
  · rcases inv with ⟨z, _⟩ | ⟨_, left, F⟩
    · exact absurd (show τ.var 125 = 0 from stop) (by fit)
    · exact h τ same F left

/-- **Each node gets a partner.** -/
theorem stages_right (hk : k ≤ cap) (even : k % 2 = 0) (dsym : ∀ u v, d u v = d v u) (dle : ∀ u v, d u v ≤ D)
    (Ds : D ≤ long) (zero : σ.var 30 = 0) (to : σ.var 31 = k) (has : σ.var 32 = cap) (vk : σ.var 5 = k) (low : ∀ x < k, σ.word 11 x < k) (rows : Low k (σ.word 10))
    (R : ∃ Y, Rest D 0 d (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (σ.word 10)) (dest k (σ.word 11)) Y) (enough : k / 2 * (k * reach k) + k ≤ σ.turns)
    (h : ∀ τ, But stages.writes σ τ → (∀ x < k, τ.word 11 x < k) → Low k (τ.word 10) →
      (∃ Y, Rest D (k * (2 * D)) d (tab k (τ.word 8)) (tab k (τ.word 9)) (lines k (τ.word 10)) (dest k (τ.word 11)) Y) → (∀ v, dest k (τ.word 11) v ≠ v) → σ.turns ≤ τ.turns + (k / 2 * (k * reach k) + k) → Q τ) :
    wlp B true stages Q σ := by
  refine fors_pay (fun j n τ => (∀ x < k, τ.word 11 x < k) ∧ Low k (τ.word 10) ∧ (∃ Y, Rest D (j * (2 * D)) d (tab k (τ.word 8)) (tab k (τ.word 9)) (lines k (τ.word 10))
      (dest k (τ.word 11)) Y) ∧ (∀ v : Fin k, v < j → dest k (τ.word 11) v ≠ v) ∧ ∃ c, n = c * (k * reach k) ∧ loose (dest k (τ.word 11)) ≤ 2 * c) (k / 2 * (k * reach k))
    zero to has hk (by free) enough ⟨low, rows, by rw [Nat.zero_mul]; exact R, fun v l => absurd l (Nat.not_lt_zero _), _, rfl, Nat.le_trans (tally_all _) (by fit)⟩
    (fun j n τ hj same eq ⟨i1, i2, ⟨Y, i3⟩, i4, c, i5, i6⟩ more => ?_)
    fun n τ same ⟨i1, i2, ⟨Y, i3⟩, i4, _⟩ left => h τ same i1 i2 ⟨Y, i3⟩ (fun v => i4 v v.isLt) (by fit)
  have e1 := (same.var 5 (by free)).trans vk
  obtain ⟨r, er⟩ : ∃ r : Fin k, j = r := ⟨⟨j, hj⟩, rfl⟩
  have val := dest_low i1 r
  run stages.body
  rw [eq, er]
  have hr := r.isLt
  refine ⟨by fit, ?_⟩
  by_cases own : dest k (τ.word 11) r = r
  · have wr : τ.word 11 r = r := by rw [← val, own]
    rw [if_pos wr]
    refine phases_right (D := D) (W := j * (2 * D)) (d := d) (r := r) hk even dsym dle Ds (Nat.mul_le_mul_right _ (by fit)) e1 (eq.trans er) i1 rfl rfl rfl i2 (i3.head own) ?_
      fun υ s4 F left => ?_
    · have := tally_pos (p := fun v => dest k (τ.word 11) v = v) (a := r) own
      have := Nat.mul_le_mul_right (k * reach k) (show 1 ≤ c by unfold loose at i6; fit)
      show _ ≤ τ.turns
      omega
    obtain ⟨_, R⟩ := F.rest
    have fewer := loose_less even i3.row.twice R.row.twice F.more own F.now
    have part : (c - 1) * (k * reach k) + k * reach k = c * (k * reach k) := by
      rw [← Nat.succ_mul]; congr 1; fit
    refine ⟨_, ⟨F.mate, F.low, ?_, fun v l e => ?_, c - 1, rfl, by fit⟩, ?_⟩
    · rw [← er, Nat.add_mul, Nat.one_mul]; exact F.rest
    · by_cases q : v < j
      · exact i4 v q (F.more v e)
      · have : v = r := Fin.ext (by fit)
        subst this; exact F.now e
    · have left : τ.turns ≤ υ.turns + k * reach k := left
      omega
  · rw [if_neg fun q => own (dest_eq q)]
    refine whiles (fun υ => υ = _) rfl (fun υ s e go => absurd (by subst e; rfl) go) fun υ s e _ => ?_
    subst e
    refine ⟨n, ⟨i1, i2, ⟨Y, ?_⟩, fun v l e => ?_, c, i5, i6⟩, Nat.le_refl _⟩
    · exact i3.more (Nat.mul_le_mul_right _ (by fit))
    · by_cases q : v < j
      · exact i4 v q e
      · have : v = r := Fin.ext (by fit)
        subst this; exact own e

end Blossom
end DecoderProof.IR.Named
