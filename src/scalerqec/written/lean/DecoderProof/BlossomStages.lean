import DecoderProof.BlossomSearch
import DecoderProof.RowsStages
/-!
# The stages of the matching decoder

`search_right` is the loop from one change of the heights to the next, `phases_right` the loop from one opened blossom to the next, and
`stages_right` the loop over all nodes.
-/
namespace DecoderProof.IR.Named
open Rows

theorem raised_word {k : Nat} {H H' m : Nat → Nat} {t : Nat} (h : ∀ x y, x < k → y < k → H' (64 * x + y) = Blossom.higher H m t x y) :
    tab k H' = raised (tab k H) (col k m) t := by
  funext u v
  show H' (64 * u + v) = _
  rw [h u v u.isLt v.isLt]
  unfold Blossom.higher raised
  simp only [ne_eq, Fin.ext_iff]; rfl

theorem eased_word {k : Nat} {C C' H m : Nat → Nat} {t : Nat} (h : ∀ x y, x < k → y < k → C' (64 * x + y) = Blossom.closer C H m t x y) :
    tab k C' = eased (tab k C) (tab k H) (col k m) t := by
  funext u v
  show C' (64 * u + v) = _
  rw [h u v u.isLt v.isLt]; rfl

namespace Blossom
variable {B : Board} {σ : State} {Q : State → Prop} {k : Nat} {D W : Nat} {d : Table k} {M : Map k} {r : Fin k}

/-- What `scan` finds is a change, and it is less than the slack to a free node. -/
theorem Scanned.change {H C m : Nat → Nat} {t a b o : Nat} (S : Scanned H C m k (fun _ _ => True) (fun _ _ => True) t a b o) :
    Change (tab k C) (tab k H) (col k m) t := by
  refine ⟨fun u v ne one p => (S.inner u v u.isLt v.isLt trivial (fun e => ne (Fin.ext e)) one p).1, fun u v hu hv => ?_, fun u v hu hv ne => ?_⟩
  · have hv : m v = 0 := hv
    have hu : 2 ≤ m u := hu
    have := S.outer u v u.isLt v.isLt trivial hu (by omega) (by omega)
    unfold half at this; rw [if_neg (by omega)] at this; exact this
  · have hv : 2 ≤ m v := hv
    have hu : 2 ≤ m u := hu
    have := S.outer u v u.isLt v.isLt trivial hu (by omega) (fun e => ne e.symm)
    unfold half at this; rw [if_pos (by omega), Nat.shiftRight_eq_div_pow] at this
    show 2 * t ≤ C (64 * u + v); omega

/-- No word gets too large. -/
theorem calm {C H m : Nat → Nat} {t : Nat} {P : Fin k → Map k} {U : Fin k → Prop} {Y : Fin k → Int} (Ds : D ≤ 8388608) (Ws : W ≤ 63 * (2 * D))
    (F : Head D W d (tab k C) (tab k H) P M r U Y) (A : Change (tab k C) (tab k H) (col k m) t) (most : (t : Int) + Y r ≤ 2 * D) {u : Nat} (hu : u < k) :
    Calm C H m t k u := by
  refine ⟨fun v hv => ?_, fun v hv => ?_, fun v hv one ne p => A.inner ⟨u, hu⟩ ⟨v, hv⟩ (fun e => ne (Fin.mk.inj e)) one p, fun v hv no => ?_⟩
  · have := F.high ⟨u, hu⟩ ⟨v, hv⟩
    have : (H (64 * u + v) : Int) ≤ 1 + W + Y r := this
    rw [show size = 4294967296 from rfl]; omega
  · have := F.slack ⟨u, hu⟩ ⟨v, hv⟩
    have : (C (64 * u + v) : Int) ≤ 2 * D + 2 * W + 2 * Y r := this
    rw [show size = 4294967296 from rfl]; omega
  · have a : 2 ≤ m u → m v = 0 → t ≤ C (64 * u + v) := A.reach ⟨u, hu⟩ ⟨v, hv⟩
    have b : 2 ≤ m v → m u = 0 → t ≤ C (64 * v + u) := A.reach ⟨v, hv⟩ ⟨u, hu⟩
    have c : 2 ≤ m u → 2 ≤ m v → m u ≠ m v → 2 * t ≤ C (64 * u + v) := A.outer ⟨u, hu⟩ ⟨v, hv⟩
    have s : C (64 * u + v) = C (64 * v + u) := F.base.sym ⟨u, hu⟩ ⟨v, hv⟩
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

theorem rank_grow {h h' : Table k} {U : Fin k → Prop} {m m' : Fin k → Nat} (more : ∀ v, 2 ≤ m v → 2 ≤ m' v)
    (less : ∀ v w, 0 < h' v w → ¬ 2 ≤ m v → 0 < h v w) : rank h' (fun x => U x ∨ 2 ≤ m' x) ≤ rank h fun x => U x ∨ 2 ≤ m x :=
  rank_le (fun v => Or.imp_right (more v)) fun v w p o _ => less v w p fun q => o (.inr (more v q))

/-- The state after `raise`, or without it if the change is 0. -/
structure Lifted (k : Nat) (σ : State) (t : Nat) (τ : State) : Prop where
  high : tab k (τ.word 9) = raised (tab k (σ.word 9)) (col k (σ.word 12)) t
  slack : tab k (τ.word 8) = eased (tab k (σ.word 8)) (tab k (σ.word 9)) (col k (σ.word 12)) t

theorem around_words {n : Nat} : Name.word n ∉ around.writes := fun h =>
  nomatch List.all_eq_true.1 (show (around.writes.all fun | .word _ => false | _ => true) = true by decide) _ h

theorem turn_search {U : Fin k → Prop} {Y : Fin k → Int} (hk : k ≤ 64) (even : k % 2 = 0) (dsym : ∀ u v, d u v = d v u) (dle : ∀ u v, d u v ≤ D)
    (Ds : D ≤ 8388608) (Ws : W ≤ 63 * (2 * D)) (vk : σ.var 5 = k) (vr : σ.var 30 = r) (low : ∀ x < k, σ.word 11 x < k) (mate : dest k (σ.word 11) = M)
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
    rw [show size = 4294967296 from rfl] at small ⊢; omega
  have hr := r.isLt
  have own : M r = r := H.base.own
  have wr : σ.word 11 r = r := by rw [← dest_low low r, mate, own]
  run search.body
  rw [cv]
  refine ⟨by omega, scan_right hk rfl vk rfl vk rfl vo (by unfold beat at enough; show _ ≤ σ.turns; omega) fun τ1 s1 n1 l1 => ?_⟩
  have x5 : τ1.var 5 = k := (s1.var 5 (by decide)).trans vk
  have x30 : τ1.var 30 = r := (s1.var 30 (by decide)).trans vr
  have x122 : τ1.var 122 = σ.var 122 - 1 := s1.var 122 (by decide)
  have y8 : τ1.word 8 = σ.word 8 := s1.word 8 (by decide)
  have y9 : τ1.word 9 = σ.word 9 := s1.word 9 (by decide)
  have y10 : τ1.word 10 = σ.word 10 := s1.word 10 (by decide)
  have y11 : τ1.word 11 = σ.word 11 := s1.word 11 (by decide)
  have y12 : τ1.word 12 = σ.word 12 := s1.word 12 (by decide)
  have n1 : Scanned (σ.word 9) (σ.word 8) (σ.word 12) k (fun _ _ => True) (fun _ _ => True) (τ1.var 43) (τ1.var 44) (τ1.var 45) (τ1.var 42) := n1
  have l1 : σ.turns ≤ τ1.turns + k * (k + 1) := l1
  have C := n1.change
  -- there is another node without a partner, so `t` is not large
  obtain ⟨e, er, free⟩ := another even H.base.row.twice own
  have most : (τ1.var 43 : Int) + Y r ≤ 2 * D := by
    have := H.least dle er free
    have := C.reach r e S.root (S.free e free er)
    omega
  have pos := H.pos
  have lt : τ1.var 43 < 4294967295 := by omega
  have some : 0 < missing (col k (σ.word 12)) := Nat.lt_of_le_of_lt (Nat.zero_le _)
    (tally_lt (p := fun _ => False) (fun _ h => h.elim) (a := e) (by have := S.free e free er; omega) id)
  -- the same for all changes
  have rest (τ : State) (s2 : But (.var 59 :: raise.writes) τ1 τ) (L : Lifted k σ (τ1.var 43) τ) (l2 : τ1.turns ≤ τ.turns + k * (k + 1)) :
      wlp B true (seqs (search.body.drop 11)) Q τ := by
    have x5 : τ.var 5 = k := (s2.var 5 (by decide)).trans x5
    have x30 : τ.var 30 = r := (s2.var 30 (by decide)).trans x30
    have x122 : τ.var 122 = σ.var 122 - 1 := (s2.var 122 (by decide)).trans x122
    have x42 : τ.var 42 = τ1.var 42 := s2.var 42 (by decide)
    have x44 : τ.var 44 = τ1.var 44 := s2.var 44 (by decide)
    have x45 : τ.var 45 = τ1.var 45 := s2.var 45 (by decide)
    have y10 : τ.word 10 = σ.word 10 := (s2.word 10 (by decide)).trans y10
    have y11 : τ.word 11 = σ.word 11 := (s2.word 11 (by decide)).trans y11
    have y12 : τ.word 12 = σ.word 12 := (s2.word 12 (by decide)).trans y12
    simp only [search.body, List.drop]
    rcases n1.flag with o | o
    · -- the pair is tight
      obtain ⟨la, lb, ma, mb, ne, eq⟩ := n1.tight o lt
      obtain ⟨a, ea⟩ : ∃ a : Fin k, τ1.var 44 = a := ⟨⟨_, la⟩, rfl⟩
      obtain ⟨b, eb⟩ : ∃ b : Fin k, τ1.var 45 = b := ⟨⟨_, lb⟩, rfl⟩
      rw [ea] at ma ne eq; rw [eb] at mb ne eq
      have H' : Head D W d (tab k (τ.word 8)) (tab k (τ.word 9)) (lines k (τ.word 10)) M r U fun v => Y v + risen (col k (σ.word 12)) (τ1.var 43) v := by
        rw [L.slack, L.high, y10]; exact H.rise S C
      have S' : Stage (tab k (τ.word 8)) (tab k (τ.word 9)) (lines k (τ.word 10)) (col k (τ.word 12)) M r := by
        rw [L.slack, L.high, y10, y12]
        exact S.rise C fun u v ne one p => (n1.inner u v u.isLt v.isLt trivial (fun e => ne (Fin.ext e)) one p).2 o
      have tight : tab k (τ.word 8) a b = 0 := by rw [L.slack]; exact H.tight S dsym ma mb ne eq
      have grow : rank (tab k (τ.word 9)) (fun x => U x ∨ 2 ≤ col k (σ.word 12) x) ≤ rank (tab k (σ.word 9)) fun x => U x ∨ 2 ≤ col k (σ.word 12) x := by
        rw [L.high]; exact rank_grow (fun _ => id) fun v w q o => (raised_pos q).resolve_right fun q => o q.1
      run search.body
      rw [x42, o, x45, eb]
      have hb := b.isLt
      refine ⟨fun _ => ⟨by omega, ?_⟩, fun q => absurd (by decide) q⟩
      refine around_right hk hb rfl x5 rfl (x45.trans eb) (by unfold beat at enough; show _ ≤ τ.turns; omega) fun τ3 s3 n3 l3 => ?_
      have x5 : τ3.var 5 = k := (s3.var 5 (by decide)).trans x5
      have x30 : τ3.var 30 = r := (s3.var 30 (by decide)).trans x30
      have x42 : τ3.var 42 = 0 := (s3.var 42 (by decide)).trans (x42.trans o)
      have x44 : τ3.var 44 = a := (s3.var 44 (by decide)).trans (x44.trans ea)
      have x45 : τ3.var 45 = b := (s3.var 45 (by decide)).trans (x45.trans eb)
      have x68 : τ3.var 68 = σ.word 12 b := (s3.var 68 (by decide)).trans (by show τ.word 12 b = _; rw [y12])
      have x122 : τ3.var 122 = σ.var 122 - 1 := (s3.var 122 (by decide)).trans x122
      have w : τ3.word = τ.word := funext fun n => s3.word n around_words
      have l3 : τ.turns ≤ τ3.turns + k := l3
      run search.body
      refine (?_ : ∀ ω : State, ω.var 5 = k → ω.var 30 = r → ω.var 42 = 0 → ω.var 44 = a → ω.var 45 = b → ω.var 68 = col k (ω.word 12) b → ω.var 77 = 1 →
        ω.var 121 = 64 → ω.var 122 = σ.var 122 - 1 → ω.word = τ.word →
        (∀ x < k, ω.bit 13 x = decide (0 < ω.word 9 (64 * b + x) ∨ (0 < ω.var 68 ∧ ω.word 12 x = ω.var 68))) → τ1.turns ≤ ω.turns + (k * (k + 1) + k) →
        wlp B true walk _ ω) _ x5 x30 x42 x44 x45 (x68.trans ?_) rfl rfl x122 w (fun x hx => ?_) (by show _ ≤ τ3.turns + _; omega)
      · intro ω x5 x30 x42 x44 x45 x68 x77 x121 x122 w side l3
        rw [← w] at H' S' tight grow
        have y10 : ω.word 10 = σ.word 10 := by rw [w, y10]
        have y11 : ω.word 11 = σ.word 11 := by rw [w, y11]
        have y12 : ω.word 12 = σ.word 12 := by rw [w, y12]
        refine walk_right hk x5 x44 x45 x77 x121 x68 (y10 ▸ I.low) S' (y12 ▸ called) (y12 ▸ ma) (y12 ▸ mb) (y12 ▸ ne) tight side
          (by rw [y12]; unfold beat at enough; omega) (fun υ s4 P l4 => ?_) (fun υ s4 F l4 => ?_)
        · have v30 : υ.var 30 = r := (s4.var 30 (by decide)).trans x30
          have v8 : υ.word 8 = ω.word 8 := s4.word 8 (by decide)
          have v9 : υ.word 9 = ω.word 9 := s4.word 9 (by decide)
          have root : 2 ≤ col k (σ.word 12) r := S.root
          obtain ⟨R, now, more⟩ := H'.done S'.within (by rw [show risen (col k (σ.word 12)) (τ1.var 43) r = τ1.var 43 from if_pos root]; omega) P.row
          run search.body
          refine fun _ => found _ ?_ ⟨?_, P.low, ⟨fun v => Y v + risen (col k (σ.word 12)) (τ1.var 43) v, ?_⟩, now, more⟩ ?_
          · show (if υ.word 11 (υ.var 30) = υ.var 30 ∧ _ then 1 else 0) = 0
            rw [v30, if_neg fun q => now (dest_eq q.1)]
          · show Low k (υ.word 10); rw [P.same, y10]; exact I.low
          · show Rest D _ d (tab k (υ.word 8)) (tab k (υ.word 9)) (lines k (υ.word 10)) (dest k (υ.word 11)) _
            rw [v8, v9, P.same]; exact R
          · show _ ≤ υ.turns + _
            unfold beat; omega
        · have v30 : υ.var 30 = r := (s4.var 30 (by decide)).trans x30
          have v42 : υ.var 42 = 0 := (s4.var 42 (by decide)).trans x42
          have v122 : υ.var 122 = σ.var 122 - 1 := (s4.var 122 (by decide)).trans x122
          have v8 : υ.word 8 = ω.word 8 := s4.word 8 (by decide)
          have v9 : υ.word 9 = ω.word 9 := s4.word 9 (by decide)
          have v11 : υ.word 11 = σ.word 11 := F.same.trans y11
          have fewer := F.fewer
          rw [y12] at fewer l4
          run search.body
          refine fun _ => next _ ?_ v11 v42 (by show υ.var 122 + 1 = _; omega) ⟨fun v => Y v + risen (col k (σ.word 12)) (τ1.var 43) v, F.low, ?_, F.called, ?_⟩ ?_ fewer ?_
          · show (if υ.word 11 (υ.var 30) = υ.var 30 ∧ υ.var 42 < 1 then 1 else 0) = 1
            rw [v30, v42, v11, wr, if_pos ⟨rfl, by decide⟩]
          · show Stage (tab k (υ.word 8)) (tab k (υ.word 9)) (lines k (υ.word 10)) (col k (υ.word 12)) M r
            rw [v8, v9]; exact F.stage
          · show Head D W d (tab k (υ.word 8)) (tab k (υ.word 9)) (lines k (υ.word 10)) M r U _
            rw [v8, v9]; exact H'.rows F.stage.within
          · show rank (tab k (υ.word 9)) _ ≤ _
            rw [v9]
            refine Nat.le_trans (rank_le (fun v => Or.imp_right fun q => F.more v (by rw [y12]; exact q)) fun v w p _ _ => p) grow
          · show σ.turns + 1 + missing (col k (υ.word 12)) * lap k + lap k ≤ υ.turns + beat k + _
            unfold beat; omega
      · show σ.word 12 b = τ3.word 12 b
        rw [w, y12]
      · have : τ3.bit 13 x = decide (0 < τ.word 9 (64 * b + x) ∨ (0 < τ.word 12 b ∧ τ.word 12 x = τ.word 12 b)) := n3 x hx
        show τ3.bit 13 x = decide (0 < τ3.word 9 (64 * b + x) ∨ (0 < τ3.var 68 ∧ τ3.word 12 x = τ3.var 68))
        rw [this, x68, w, y12]
    · -- a blossom has opened
      obtain ⟨u, v, hu, hv, ne, one, p, eq⟩ := n1.opens o
      run search.body
      rw [x42, o]
      refine ⟨fun q => absurd q (by omega), fun _ _ => opened _ ?_ y11 ⟨?_, ?_⟩ ?_⟩
      · show (if _ ∧ _ then 1 else 0) = 0
        rw [if_neg (by omega)]
      · show Low k (τ.word 10); rw [y10]; exact I.low
      · have op := H.opened S C (u := ⟨u, hu⟩) (v := ⟨v, hv⟩) (fun e => ne (Fin.mk.inj e)) one p eq
        rw [← L.slack, ← L.high, ← y10] at op; exact ⟨_, _, op⟩
      · show _ ≤ τ.turns + _
        unfold beat; omega
  refine step_seqs.2 (step_check.2 ⟨yes.2 lt, step_seqs.2 (step_ite.2 ⟨fun _ => ?_, fun z => step_skip.2 (rest τ1 .rfl ?_ (by omega))⟩)⟩)
  · have first : But (.var 59 :: raise.writes) τ1 { τ1 with var := write (write (write τ1.var 59 (τ1.var 5)) 58 0) 60 64 } :=
      ⟨fun y o => (if_neg fun e : y = 60 => o (by subst e; decide)).trans ((if_neg fun e : y = 58 => o (by subst e; decide)).trans
          (if_neg fun e : y = 59 => o (by subst e; decide))),
        fun _ _ => rfl, fun _ _ => rfl, rfl, fun _ => rfl⟩
    refine raise_right (σ := { τ1 with var := write (write (write τ1.var 59 (τ1.var 5)) 58 0) 60 64 }) hk rfl x5 rfl x5 (fun u hu => ?_)
      (by unfold beat at enough; show _ ≤ τ1.turns; omega) fun τ2 s2 h9 h8 l2 =>
      rest τ2 (first.trans s2 (fun _ m => m) fun _ m => .tail _ m) ⟨?_, ?_⟩ l2
    · show Calm (τ1.word 8) (τ1.word 9) (τ1.word 12) (τ1.var 43) k u
      rw [y8, y9, y12]; exact calm Ds Ws H C most hu
    · have := raised_word h9
      rwa [show ({ τ1 with var := _ } : State).word = τ1.word from rfl, y9, y12] at this
    · have := eased_word h8
      rwa [show ({ τ1 with var := _ } : State).word = τ1.word from rfl, y8, y9, y12] at this
  · have z : τ1.var 43 = 0 := z
    rw [z]; exact ⟨by rw [y9, raised_none], by rw [y8, eased_none]⟩

/-- **The search**: `r` gets a partner, or a blossom opens. -/
theorem search_right {U : Fin k → Prop} {Y : Fin k → Int} (hk : k ≤ 64) (even : k % 2 = 0) (dsym : ∀ u v, d u v = d v u) (dle : ∀ u v, d u v ≤ D)
    (Ds : D ≤ 8388608) (Ws : W ≤ 63 * (2 * D)) (vk : σ.var 5 = k) (vr : σ.var 30 = r) (low : ∀ x < k, σ.word 11 x < k) (mate : dest k (σ.word 11) = M)
    (go : σ.var 123 = 1) (vo : σ.var 42 = 0) (cnt : missing (col k (σ.word 12)) < σ.var 122) (small : σ.var 122 ≤ 64) (I : Seek D W d M r U Y σ)
    (enough : (missing (col k (σ.word 12)) + 1) * beat k ≤ σ.turns)
    (found : ∀ τ, But search.writes σ τ → Found D W d M r τ → σ.turns ≤ τ.turns + (missing (col k (σ.word 12)) + 1) * beat k → Q τ)
    (opened : ∀ τ, But search.writes σ τ → τ.word 11 = σ.word 11 →
      Opened D W d M r (rank (tab k (σ.word 9)) fun x => U x ∨ 2 ≤ col k (σ.word 12) x) τ → σ.turns ≤ τ.turns + (missing (col k (σ.word 12)) + 1) * beat k → Q τ) :
    wlp B true search Q σ := by
  have cost {n m : Nat} (h : n < m) : n * beat k + m * lap k + beat k ≤ m * beat k + n * lap k + lap k := by
    obtain ⟨x, rfl⟩ : ∃ x, m = n + 1 + x := ⟨m - n - 1, by omega⟩
    have : lap k ≤ beat k := by unfold beat; omega
    have := Nat.mul_le_mul_left x this
    simp only [Nat.add_mul]; omega
  have bl : lap k ≤ beat k := by unfold beat; omega
  refine whiles (fun τ => (τ.var 123 = 1 ∧ τ.word 11 = σ.word 11 ∧ τ.var 42 = 0 ∧ (missing (col k (τ.word 12)) < τ.var 122 ∧ τ.var 122 ≤ 64) ∧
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
      have pos : 1 ≤ beat k := by unfold beat; omega
      refine ⟨by omega, turn_search (σ := τ.tick) (U := U) (Y := Y) hk even dsym dle Ds Ws ((same.var 5 (by decide)).trans vk) ((same.var 30 (by decide)).trans vr)
        (w11 ▸ low) (w11 ▸ mate) x42 (by show 0 < τ.var 122; omega) (by show τ.var 122 < size; rw [show size = 4294967296 from rfl]; omega) ⟨I.low, I.stage, I.called, I.head⟩
        (by show _ + missing (col k (τ.word 12)) * lap k ≤ τ.turns - 1 + 1; omega) (fun υ stop F left => .inr ⟨stop, ?_, .inl F⟩) (fun υ stop m F left => .inr ⟨stop, ?_, .inr ⟨m.trans w11, ?_⟩⟩)
        fun υ go m o c S more fewer left => .inl ⟨go, m.trans w11, o, ?_, S, Nat.le_trans more ranks, ?_⟩⟩
      · have left : τ.turns - 1 + 1 ≤ υ.turns + beat k := left
        rw [Nat.add_mul, Nat.one_mul]; omega
      · have left : τ.turns - 1 + 1 ≤ υ.turns + beat k := left
        rw [Nat.add_mul, Nat.one_mul]; omega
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
    · exact absurd (show τ.var 123 = 0 from stop) (by omega)
    · exact found τ same F left
    · exact opened τ same m F left

/-- What a search costs at most, from one opened blossom to the next. -/
def reach (k : Nat) : Nat := k * beat k + k * (k + 1) + 1

theorem turn_phases {U : Fin k → Prop} {Y : Fin k → Int} (hk : k ≤ 64) (even : k % 2 = 0) (dsym : ∀ u v, d u v = d v u) (dle : ∀ u v, d u v ≤ D)
    (Ds : D ≤ 8388608) (Ws : W ≤ 63 * (2 * D)) (vk : σ.var 5 = k) (vr : σ.var 30 = r) (low : ∀ x < k, σ.word 11 x < k) (mate : dest k (σ.word 11) = M)
    (cnt : 0 < σ.var 124) (small : σ.var 124 < size) (rows : Low k (σ.word 10)) (H : Head D W d (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (σ.word 10)) M r U Y)
    (enough : reach k ≤ σ.turns + 1)
    (found : ∀ τ, τ.var 125 = 0 → Found D W d M r τ → σ.turns + 1 ≤ τ.turns + reach k → Q τ)
    (opened : ∀ τ, τ.var 125 = 1 → τ.word 11 = σ.word 11 → τ.var 124 + 1 = σ.var 124 → Opened D W d M r (rank (tab k (σ.word 9)) U) τ →
      σ.turns + 1 ≤ τ.turns + reach k → Q τ) :
    wlp B true (seqs phases.body) Q σ := by
  have cv : (σ.var 124 + (size - 1)) % size = σ.var 124 - 1 := by
    rw [show size = 4294967296 from rfl] at small ⊢; omega
  have hr := r.isLt
  have own : M r = r := H.base.own
  have wr : σ.word 11 r = r := by rw [← dest_low low r, mate, own]
  run phases.body
  rw [cv]
  refine ⟨by omega, restart_right hk hr rfl vk rfl vr vk (by unfold reach at enough; show _ ≤ σ.turns; omega) fun τ1 s1 n1 c1 l1 => ?_⟩
  have x5 : τ1.var 5 = k := (s1.var 5 (by decide)).trans vk
  have x30 : τ1.var 30 = r := (s1.var 30 (by decide)).trans vr
  have x124 : τ1.var 124 = σ.var 124 - 1 := s1.var 124 (by decide)
  have y8 : τ1.word 8 = σ.word 8 := s1.word 8 (by decide)
  have y9 : τ1.word 9 = σ.word 9 := s1.word 9 (by decide)
  have y11 : τ1.word 11 = σ.word 11 := s1.word 11 (by decide)
  have l1 : σ.turns ≤ τ1.turns + k * (k + 1) := l1
  have marks : col k (τ1.word 12) = fresh (tab k (σ.word 9)) r := funext fun x => n1 x x.isLt
  obtain ⟨low1, rows1⟩ := spread_word (R := σ.word 10) (R' := τ1.word 10) (N := σ.word 11) (H := σ.word 9) (c := r) hk rows low c1
  rw [mate] at rows1
  have S : Stage (tab k (τ1.word 8)) (tab k (τ1.word 9)) (lines k (τ1.word 10)) (col k (τ1.word 12)) M r := by
    rw [marks, y8, y9, rows1]; exact H.base.start
  have H1 : Head D W d (tab k (τ1.word 8)) (tab k (τ1.word 9)) (lines k (τ1.word 10)) M r U Y := by
    have := S.within
    rw [y8, y9] at this ⊢; exact H.rows this
  have called : Called (col k (τ1.word 12)) := fun x hx => by
    rw [marks] at hx ⊢
    have one : fresh (tab k (σ.word 9)) r r = r + 2 := if_pos (H.base.heights.own r)
    have : fresh (tab k (σ.word 9)) r x = r + 2 := by
      by_cases p : 0 < tab k (σ.word 9) r x
      · exact if_pos p
      · unfold fresh at hx; rw [if_neg p] at hx; omega
    exact ⟨r, this, by rw [one, this]⟩
  have few : missing (col k (τ1.word 12)) < k :=
    Nat.lt_of_lt_of_le (tally_lt (q := fun _ => True) (fun _ _ => trivial) (a := r) trivial fun n => n S.root) (tally_all _)
  have cost := Nat.mul_le_mul_right (beat k) (show missing (col k (τ1.word 12)) + 1 ≤ k from few)
  have rest (τ : State) (s : But search.writes { τ1 with var := write (write (write τ1.var 42 0) 122 64) 123 1 } τ) : τ.var 30 = r ∧ τ.var 124 = σ.var 124 - 1 :=
    ⟨(s.var 30 (by decide)).trans x30, (s.var 124 (by decide)).trans x124⟩
  run phases.body
  rw [x30, y11, wr, if_pos ⟨rfl, by decide⟩]
  refine fun _ => search_right (U := U) (Y := Y) hk even dsym dle Ds Ws x5 x30 (by show ∀ x < k, τ1.word 11 x < k; rw [y11]; exact low)
    (by show dest k (τ1.word 11) = M; rw [y11]; exact mate) rfl rfl (by show _ < 64; exact Nat.lt_of_lt_of_le few hk) (Nat.le_refl 64) ⟨low1, S, called, H1⟩
    (by unfold reach at enough; show (missing (col k (τ1.word 12)) + 1) * beat k ≤ τ1.turns; omega) (fun υ s4 F l4 => ?_) fun υ s4 m F l4 => ?_
  · have left : τ1.turns ≤ υ.turns + (missing (col k (τ1.word 12)) + 1) * beat k := l4
    obtain ⟨v30, v124⟩ := rest υ s4
    run phases.body
    refine fun _ => found _ ?_ ⟨F.low, F.mate, F.rest, F.now, F.more⟩ ?_
    · show (if υ.word 11 (υ.var 30) = υ.var 30 then 1 else 0) = 0
      rw [v30, if_neg fun q => F.now (dest_eq q)]
    · show _ ≤ υ.turns + _
      unfold reach; omega
  · have left : τ1.turns ≤ υ.turns + (missing (col k (τ1.word 12)) + 1) * beat k := l4
    obtain ⟨v30, v124⟩ := rest υ s4
    have m : υ.word 11 = σ.word 11 := m.trans y11
    run phases.body
    refine fun _ => opened _ ?_ m (by show υ.var 124 + 1 = _; omega) ⟨F.low, ?_⟩ ?_
    · show (if υ.word 11 (υ.var 30) = υ.var 30 then 1 else 0) = 1
      rw [v30, m, if_pos wr]
    · obtain ⟨V, Z, H, l⟩ := F.head
      have l : rank (tab k (υ.word 9)) V < rank (tab k (τ1.word 9)) fun x => U x ∨ 2 ≤ col k (τ1.word 12) x := l
      rw [y9] at l
      exact ⟨V, Z, H, Nat.lt_of_lt_of_le l (rank_le (fun _ => .inl) fun _ _ p _ _ => p)⟩
    · show _ ≤ υ.turns + _
      unfold reach; omega

/-- **All searches from `r`**, until it has a partner. -/
theorem phases_right {Y : Fin k → Int} (hk : k ≤ 64) (even : k % 2 = 0) (dsym : ∀ u v, d u v = d v u) (dle : ∀ u v, d u v ≤ D)
    (Ds : D ≤ 8388608) (Ws : W ≤ 63 * (2 * D)) (vk : σ.var 5 = k) (vr : σ.var 30 = r) (low : ∀ x < k, σ.word 11 x < k) (mate : dest k (σ.word 11) = M)
    (go : σ.var 125 = 1) (cnt : σ.var 124 = 64) (rows : Low k (σ.word 10))
    (H : Head D W d (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (σ.word 10)) M r (fun _ => False) Y) (enough : k * reach k ≤ σ.turns)
    (h : ∀ τ, But phases.writes σ τ → Found D W d M r τ → σ.turns ≤ τ.turns + k * reach k → Q τ) : wlp B true phases Q σ := by
  have pos : 1 ≤ reach k := by unfold reach; omega
  have start : rank (tab k (σ.word 9)) (fun _ => False) < k := rank_less (Nat.lt_of_le_of_lt (Nat.zero_le _) r.isLt)
  have cost {n : Nat} (l : n < k) : n * reach k + reach k ≤ k * reach k := by
    have := Nat.mul_le_mul_right (reach k) (show n + 1 ≤ k from l); rwa [Nat.add_mul, Nat.one_mul] at this
  refine whiles (fun τ => (τ.var 125 = 1 ∧ τ.word 11 = σ.word 11 ∧ τ.var 124 ≤ 64 ∧ Low k (τ.word 10) ∧ (∃ U Y, Head D W d (tab k (τ.word 8)) (tab k (τ.word 9))
      (lines k (τ.word 10)) M r U Y ∧ rank (tab k (τ.word 9)) U < τ.var 124 ∧ rank (tab k (τ.word 9)) U < k ∧
      σ.turns + rank (tab k (τ.word 9)) U * reach k + reach k ≤ τ.turns + k * reach k)) ∨
      (τ.var 125 = 0 ∧ σ.turns ≤ τ.turns + k * reach k ∧ Found D W d M r τ))
    (.inl ⟨go, rfl, by omega, rows, _, Y, H, by omega, start, by have := cost start; omega⟩) (fun τ same inv going => ?_) fun τ same inv stop => ?_
  · rcases inv with ⟨_, w11, x124, rows, U, Y, H, ranks, below, left⟩ | ⟨z, _⟩
    · refine ⟨by omega, turn_phases (σ := τ.tick) (U := U) (Y := Y) hk even dsym dle Ds Ws ((same.var 5 (by decide)).trans vk) ((same.var 30 (by decide)).trans vr)
        (w11 ▸ low) (w11 ▸ mate) (by show 0 < τ.var 124; omega) (by show τ.var 124 < size; rw [show size = 4294967296 from rfl]; omega) rows H
        (by show _ ≤ τ.turns - 1 + 1; omega) (fun υ stop F left => .inr ⟨stop, ?_, F⟩) fun υ go m c F left => ?_⟩
      · have left : τ.turns - 1 + 1 ≤ υ.turns + reach k := left
        omega
      · have left : τ.turns - 1 + 1 ≤ υ.turns + reach k := left
        have c : υ.var 124 + 1 = τ.var 124 := c
        obtain ⟨V, Z, H, l⟩ := F.head
        have l : rank (tab k (υ.word 9)) V < rank (tab k (τ.word 9)) U := l
        have := Nat.mul_le_mul_right (reach k) (show _ + 1 ≤ _ from l)
        rw [Nat.add_mul, Nat.one_mul] at this
        exact .inl ⟨go, m.trans w11, by omega, F.low, V, Z, H, by omega, by omega, by omega⟩
    · exact absurd z going
  · rcases inv with ⟨z, _⟩ | ⟨_, left, F⟩
    · exact absurd (show τ.var 125 = 0 from stop) (by omega)
    · exact h τ same F left

/-- **Each node gets a partner.** -/
theorem stages_right (hk : k ≤ 64) (even : k % 2 = 0) (dsym : ∀ u v, d u v = d v u) (dle : ∀ u v, d u v ≤ D)
    (Ds : D ≤ 8388608) (zero : σ.var 30 = 0) (to : σ.var 31 = k) (has : σ.var 32 = 64) (vk : σ.var 5 = k) (low : ∀ x < k, σ.word 11 x < k) (rows : Low k (σ.word 10))
    (R : ∃ Y, Rest D 0 d (tab k (σ.word 8)) (tab k (σ.word 9)) (lines k (σ.word 10)) (dest k (σ.word 11)) Y) (enough : k / 2 * (k * reach k) + k ≤ σ.turns)
    (h : ∀ τ, But stages.writes σ τ → (∀ x < k, τ.word 11 x < k) →
      (∃ W c h P Y, Rest D W d c h P (dest k (τ.word 11)) Y) → (∀ v, dest k (τ.word 11) v ≠ v) → σ.turns ≤ τ.turns + (k / 2 * (k * reach k) + k) → Q τ) :
    wlp B true stages Q σ := by
  refine fors_pay (fun j n τ => (∀ x < k, τ.word 11 x < k) ∧ Low k (τ.word 10) ∧ (∃ Y, Rest D (j * (2 * D)) d (tab k (τ.word 8)) (tab k (τ.word 9)) (lines k (τ.word 10))
      (dest k (τ.word 11)) Y) ∧ (∀ v : Fin k, v < j → dest k (τ.word 11) v ≠ v) ∧ ∃ c, n = c * (k * reach k) ∧ loose (dest k (τ.word 11)) ≤ 2 * c) (k / 2 * (k * reach k))
    zero to has hk (by decide) enough ⟨low, rows, by rw [Nat.zero_mul]; exact R, fun v l => absurd l (Nat.not_lt_zero _), _, rfl, Nat.le_trans (tally_all _) (by omega)⟩
    (fun j n τ hj same eq ⟨i1, i2, ⟨Y, i3⟩, i4, c, i5, i6⟩ more => ?_)
    fun n τ same ⟨i1, i2, ⟨Y, i3⟩, i4, _⟩ left => h τ same i1 ⟨_, _, _, _, Y, i3⟩ (fun v => i4 v v.isLt) (by omega)
  have e1 := (same.var 5 (by decide)).trans vk
  obtain ⟨r, er⟩ : ∃ r : Fin k, j = r := ⟨⟨j, hj⟩, rfl⟩
  have val := dest_low i1 r
  run stages.body
  rw [eq, er]
  have hr := r.isLt
  refine ⟨by omega, ?_⟩
  by_cases own : dest k (τ.word 11) r = r
  · have wr : τ.word 11 r = r := by rw [← val, own]
    rw [if_pos wr]
    refine phases_right (D := D) (W := j * (2 * D)) (d := d) (r := r) hk even dsym dle Ds (Nat.mul_le_mul_right _ (by omega)) e1 (eq.trans er) i1 rfl rfl rfl i2 (i3.head own) ?_
      fun υ s4 F left => ?_
    · have := tally_pos (p := fun v => dest k (τ.word 11) v = v) (a := r) own
      have := Nat.mul_le_mul_right (k * reach k) (show 1 ≤ c by unfold loose at i6; omega)
      show _ ≤ τ.turns
      omega
    obtain ⟨_, R⟩ := F.rest
    have fewer := loose_less even i3.row.twice R.row.twice F.more own F.now
    have part : (c - 1) * (k * reach k) + k * reach k = c * (k * reach k) := by
      rw [← Nat.succ_mul]; congr 1; omega
    refine ⟨_, ⟨F.mate, F.low, ?_, fun v l e => ?_, c - 1, rfl, by omega⟩, ?_⟩
    · rw [← er, Nat.add_mul, Nat.one_mul]; exact F.rest
    · by_cases q : v < j
      · exact i4 v q (F.more v e)
      · have : v = r := Fin.ext (by omega)
        subst this; exact F.now e
    · have left : τ.turns ≤ υ.turns + k * reach k := left
      omega
  · rw [if_neg fun q => own (dest_eq q)]
    refine whiles (fun υ => υ = _) rfl (fun υ s e go => absurd (by subst e; rfl) go) fun υ s e _ => ?_
    subst e
    refine ⟨n, ⟨i1, i2, ⟨Y, ?_⟩, fun v l e => ?_, c, i5, i6⟩, Nat.le_refl _⟩
    · rw [← er, Nat.add_mul, Nat.one_mul]
      exact { i3 with high := fun u v => Nat.le_trans (i3.high u v) (by omega), slack := fun u v => Nat.le_trans (i3.slack u v) (by omega) }
    · by_cases q : v < j
      · exact i4 v q e
      · have : v = r := Fin.ext (by omega)
        subst this; exact own e

end Blossom
end DecoderProof.IR.Named
