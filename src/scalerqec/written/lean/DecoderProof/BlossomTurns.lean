import DecoderProof.BlossomSays
/-!
# Matching: how many turns the loops take

`counted`: if at most `K` detectors fired, and some correction is lighter than 2²³, no check fails, and all loops together take at most `needs B K` turns.
So there is an answer.
-/
namespace DecoderProof.IR.Named.Blossom
open Rows Net
local infixr:35 " & " => Also
local infixr:30 " | " => Either
local infixr:25 " ⇒ " => Then
variable (B : Board) [good : B.Good] (s : Nat)

/-! ## The parts of the program -/

def part_1 : List Cmd := [.set 1 (.num 0), ends]
def part_2 : List Cmd := [.set 5 (.num 0), .set 6 (.num 0), fired, .ite (.op .«and» (.var 5) (.num 1))
  (seqs [.check (.op .ltu (.var 5) (.num 64)), .word 3 (.var 5) (.size .detectors), .set 5 (.op .add (.var 5) (.num 1))]) .skip]
def part_3 : List Cmd := [.set 8 (.var 5), .set 7 (.num 0), .set 9 (.num 64), paths]
def part_4 : List Cmd := [.set 31 (.var 5), .set 30 (.num 0), .set 32 (.num 64), stages]
def part_5 : List Cmd := [.set 126 (.num 0), .set 128 (.var 5), .set 127 (.num 0), .set 129 (.num 64), answer, .set 0 (.var 126)]

/-- `{ P } p { Q }`: if `P` holds before the commands `p`, then `Q` holds after them, and the loops take at most `n` turns together.  With `sure`, `n` turns
must be left, and then no check fails.  Without `sure`, nothing is said about a run in which a check fails or a limit is reached. -/
def Counted (sure : Bool) (n : Nat) (P : State → Prop) (p : List Cmd) (Q : State → Prop) : Prop :=
  ∀ σ, P σ → (sure = true → n ≤ σ.turns) → wlp B sure (seqs p) (fun τ => Q τ ∧ (sure = true → σ.turns ≤ τ.turns + n)) σ

variable {B} {sure : Bool} {n m : Nat} {P P' Q Q' R : State → Prop} {p q : List Cmd}

omit good in
/-- The turns of both parts are added. -/
theorem Counted.seq {B : Board} (h : Counted B sure n P p R) (h' : Counted B sure m R q Q) : Counted B sure (n + m) P (p ++ q) Q := fun σ i enough =>
  wlp_seqs.2 (wlp_mono (fun τ ⟨r, left⟩ => wlp_mono (fun υ ⟨a, l⟩ => ⟨a, fun y => by have := left y; have := l y; omega⟩)
    (h' τ r fun y => by have := left y; have := enough y; omega)) (h σ i fun y => by have := enough y; omega))

omit good in
/-- The assertions and the number of turns can be weaker. -/
theorem Counted.weaken {B : Board} (h : Counted B sure n P p Q) (before : ∀ σ, P' σ → P σ) (after : ∀ σ, Q σ → Q' σ) (le : sure = true → n ≤ m) :
    Counted B sure m P' p Q' := fun σ i enough =>
  wlp_mono (fun _ ⟨a, l⟩ => ⟨after _ a, fun y => by have := l y; have := le y; omega⟩) (h σ (before σ i) fun y => by have := enough y; have := le y; omega)

variable {k K : Nat}

omit good in
theorem counted_1 (suits : Suits B) : Counted B sure (B.graph.length * 3) (Given s) part_1 (Given s & Ends B) := by
  intro σ ⟨b, empty⟩ enough
  refine step_seqs.2 (step_set.2 (step_one.2 (part (need := B.graph.length * 3) (Ends B) (fun _ _ h => h)
    (fun n hn => ends_right suits rfl hn fun τ _ w l => ⟨w, l⟩) enough fun τ same w l => ⟨⟨⟨(same.bit 0 (by decide)).trans b, fun i => ?_⟩, w⟩, l⟩)))
  rw [same.word 8 (by decide), same.word 9 (by decide), same.word 10 (by decide)]; exact empty i

omit good in
theorem counted_2 (suits : Suits B) (even : K % 2 = 0) (most : K ≤ 64) (few : sure = true → ones B s ≤ K) :
    Counted B sure B.detectors (Given s & Ends B) part_2 fun σ => ∃ k, (sure = true → k ≤ K) ∧ (Given s & Ends B & Listing B s k) σ := by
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

theorem counted_3 (suits : Suits B) : Counted B sure (k * (sweep B k + 1)) (Given s & Ends B & Listing B s k) part_3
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

theorem counted_4 : Counted B sure (k / 2 * (k * reach k) + k) (Listing B s k & Costs B k k & Matched k 0) part_4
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

theorem counted_5 (suits : Suits B) (small : s < 2 ^ B.detectors) (light : sure = true → ∃ T, B.graph.syndrome T = s ∧ B.graph.weight T < 8388608) :
    Counted B sure k (Listing B s k & Costs B k k & Matched k k) part_5 (Lightest B s) := by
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
/-- For each `k` alone. -/
theorem Counted.some {B : Board} {P : Nat → State → Prop} (h : ∀ k, (sure = true → k ≤ K) → Counted B sure n (P k) p Q) :
    Counted B sure n (fun σ => ∃ k, (sure = true → k ≤ K) ∧ P k σ) p Q := fun σ ⟨k, le, i⟩ => h k le σ i

/-- **All loops together.**  `K` is even and at most 64.  If at most `K` detectors fired, and some correction is lighter than 2²³, no check fails and the turns
are enough (`sure`). -/
theorem counted (suits : Suits B) (small : s < 2 ^ B.detectors) (even : K % 2 = 0) (most : K ≤ 64) (few : sure = true → ones B s ≤ K)
    (light : sure = true → ∃ T, B.graph.syndrome T = s ∧ B.graph.weight T < 8388608) :
    Counted B sure (needs B K) (Given s) cmd.body (Lightest B s) :=
  Counted.weaken (m := needs B K) (Counted.seq (counted_1 s suits) (Counted.seq (counted_2 s suits even most few) (Counted.some fun k le =>
    Counted.weaken (Counted.seq (counted_3 s suits) (Counted.seq (counted_4 s) (counted_5 s suits small light))) (fun _ h => h) (fun _ h => h) fun y =>
      Nat.le_trans (Nat.le_of_eq (by unfold work; omega)) (work_le (B := B) (le y))))) (fun _ h => h) (fun _ h => h) fun _ => Nat.le_of_eq (by unfold needs; omega)

/-! ## The parts of the loops

`i` and `r` are the numbers of the loops. -/

variable {i r : Nat}

omit good in
/-- A search can start: this is the first turn of the loop in line 4.1. -/
theorem Matched.free {σ : State} (h : Matched k r σ) (l : r < k) (own : σ.word 11 r = r) : Free k r σ := by
  obtain ⟨low, rows, ⟨Y, R⟩, moved⟩ := h
  exact ⟨low, moved, rows, ⟨r, l⟩, rfl, _, Y, R.head (dest_eq own)⟩

omit good in
theorem counted_3_1 (suits : Suits B) : Counted B true (B.detectors + 1) (Listing B s k & Is 7 i & Below i k) (paths.body.take 8) (Cleared B & From i) := by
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

theorem counted_3_2_1 (suits : Suits B) : Counted B true B.graph.length (Ends B & Reached B) (rounds.body.drop 2)
    (Reached B & (Is 12 0 ⇒ Settled B)) := by
  intro σ ⟨ends, hp, N⟩ enough
  obtain ⟨δ, d, greatest⟩ := Board.Far.greatest (D := 8388608) hp
  refine step_seqs.2 (step_set.2 (step_seqs.2 (step_set.2 (step_one.2 (relax_right (p := σ.var 10) suits (Nat.le_refl _) d greatest rfl rfl ends (enough rfl) N
    (N.above hp d) fun τ same N _ res l => ⟨⟨⟨?_, ?_⟩, fun z => ?_⟩, fun _ => l⟩)))))
  · rw [same.var 10 (by decide)]; exact hp
  · rw [same.var 10 (by decide)]; exact N
  · exact res.elim (·.2) fun ⟨o, _⟩ => absurd (o.symm.trans z) (by decide)

theorem counted_3_3 (suits : Suits B) : Counted B true k (Listing B s k & Costs B k i & Alone k i & Reached B & Settled B & Is 7 i & From i & Below i k)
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
theorem counted_4_1_1 : Counted B true (k * (k + 1)) (Listing B s k & Free k r & Is 30 r) ((phases.body.drop 2).take 4) (Searching k r) := by
  intro σ ⟨⟨vk, nodes⟩, ⟨low, moved, rows, r', e, U, Y, H⟩, vr⟩ enough
  refine wlp_part (restarted_right nodes.few vk (vr.trans e.symm) low rfl rows H (enough rfl) fun τ S l same => ?_)
  have w11 : τ.word 11 = σ.word 11 := same.word 11 (by decide)
  have w6 : τ.word 6 = σ.word 6 := same.word 6 (by decide)
  exact ⟨⟨w11 ▸ low, w11 ▸ moved, r', e, U, Y, by rw [w11, w6]; exact S⟩, fun _ => l⟩

omit good in
theorem counted_4_1_2_1 : Counted B true (k * (k + 1)) (Listing B s k & Is 42 0) ((search.body.drop 2).take 7) (Least k) := by
  intro σ ⟨⟨vk, nodes⟩, vo⟩ enough
  simp only [search.body, List.drop, List.take]
  run scan
  refine scan_right nodes.few rfl vk rfl vk rfl vo (enough rfl) fun τ same S l => ⟨?_, l⟩
  unfold Least
  rw [same.word 9 (by decide), same.word 8 (by decide), same.word 12 (by decide)]; exact S

theorem counted_4_1_2_2 : Counted B true (k * (k + 1)) (Listing B s k & Costs B k k & Searching k r & Least k) ((search.body.drop 9).take 2)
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

omit good in
theorem counted_4_1_2_3_1 : Counted B true k (Listing B s k & Joined k) (used.take 6) (Side k) := by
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

/-- In a turn that goes on, only rows of inner nodes have changed, so the search is still the same with the rows as they are now. -/
theorem _root_.DecoderProof.Rows.Cycle.now {c h : Table k} {P P' : Fin k → Map k} {m : Fin k → Nat} {M : Map k} {r a b : Fin k} {Z : Fin k → Prop}
    (S : Stage c h P m M r) (C : Cycle c h P m M r a b Z P') : Stage c h P' m M r ∧ Cycle c h P' m M r a b Z P' := by
  have eq (u : Fin k) (hu : 2 ≤ m u) : P' u = P u := C.old u fun q => by omega
  have ea := eq a C.first; have eb := eq b C.second
  refine ⟨⟨S.heights, S.sym, S.mark, C.within, S.root, S.free, S.alone, fun u hu => eq u hu ▸ S.row u hu, fun u hu => eq u hu ▸ S.leave u hu, fun u hu => eq u hu ▸ S.outer u hu,
    fun u hu => eq u hu ▸ S.inner u hu, fun u hu => eq u hu ▸ S.other u hu, fun x hx => ?_⟩, C.first, C.second, C.apart, C.tight, C.has, C.reached, C.outer, C.whole, eb ▸ C.back,
    fun u hu => eq u hu ▸ C.leave u hu, fun u hu => eq u hu ▸ C.inner u hu, fun _ _ => rfl, fun v z e => ea ▸ C.new v z e, C.within⟩
  obtain ⟨p, q, two⟩ := S.two x hx
  exact ⟨p, q, fun u hu => eq u hu ▸ two u hu⟩

omit good in
/-- When the loop in line 4.1.2.3.2 starts. -/
theorem Side.around {σ : State} (S : Searching k r σ) (J : Joined k σ) (side : Side k σ) : Around k r σ := by
  obtain ⟨_, _, r', e, _, _, S⟩ := S
  obtain ⟨la, lb, ma, mb, ne, tight⟩ := J
  obtain ⟨old, side⟩ := side
  refine ⟨r', ⟨_, la⟩, ⟨_, lb⟩, e, rfl, rfl, old, ?_⟩
  by_cases z : σ.var 68 = 0
  · refine .inl ⟨z, fun x => ?_⟩
    rw [side x x.isLt, decide_eq_true_eq]; exact ⟨fun q => q.resolve_right (by omega), .inl⟩
  · have two : 2 ≤ col k (σ.word 12) ⟨_, lb⟩ := by show 2 ≤ σ.word 12 (σ.var 45); omega
    have all : (fun x : Fin k => σ.bit 13 x = true) = fun x => col k (σ.word 12) x = col k (σ.word 12) ⟨_, lb⟩ := funext fun x => propext (by
      rw [side x x.isLt, decide_eq_true_eq, old]
      exact ⟨fun q => q.elim (fun q => (S.stage.mark ⟨_, lb⟩ x q).symm) (·.2), fun q => .inr ⟨Nat.lt_of_lt_of_le (by decide) two, q⟩⟩)
    refine .inr ⟨z, ?_, all ▸ Cycle.start S.stage ma two (Ne.symm ne) tight⟩
    cases q : σ.bit 13 (σ.var 44)
    · rfl
    · exact absurd (((congrFun all ⟨_, la⟩) ▸ q : col k (σ.word 12) ⟨_, la⟩ = col k (σ.word 12) ⟨_, lb⟩).symm) ne

theorem counted_4_1_2_3_2_1 : Counted B true (lap k) (Listing B s k & Costs B k k & Searching k r & Joined k & Around k r & Is 77 1) (walk.body.drop 2)
    ((Is 77 1 & Searching k r & Joined k & Around k r) | (Is 77 0 & (Matched k (r + 1) | Searching k r))) := by
  intro σ ⟨⟨vk, nodes⟩, costs, ⟨low, moved, r', e, U, Y, S⟩, ⟨la, lb, ma, mb, ne, tight⟩, ⟨r2, a, b, e2, va, vb, old, H⟩, go⟩ enough
  obtain rfl : r2 = r' := Fin.ext (e2.trans e.symm)
  have most := S.head.top nodes.even (prices_low costs)
  have enough := enough rfl
  have more (τ : State) (same : But (seqs (walk.body.drop 2)).writes σ τ) (F : Further k σ (dest k (σ.word 11)) r2 τ) : Searching k r τ := by
    refine ⟨F.same ▸ low, F.same ▸ moved, r2, e, U, Y, F.low, ?_, F.called, ?_⟩
    · rw [same.word 8 (by decide), same.word 9 (by decide), F.same]; exact F.stage
    · rw [same.word 8 (by decide), same.word 9 (by decide), same.word 6 (by decide), F.same]; exact S.head.rows F.stage.within
  refine wlp_part ?_
  rcases H with ⟨z, side⟩ | ⟨z, lacks, C⟩
  · refine turn_first (σ := σ) (M := dest k (σ.word 11)) nodes.few vk va vb z rfl rfl rfl rfl S.low S.stage S.called (by rw [va] at ma; exact ma) (old.symm.trans z) (by rw [va, vb] at tight; exact tight) side
      (by omega) fun υ stop res left same => ⟨.inr ⟨stop, ?_⟩, fun _ => by omega⟩
    rcases res with P | F
    · have v8 : υ.word 8 = σ.word 8 := same.word 8 (by decide)
      have v9 : υ.word 9 = σ.word 9 := same.word 9 (by decide)
      obtain ⟨R, now, more⟩ := S.head.done S.stage.within most P.row
      exact .inl (Found.matched e moved (same.word 6 (by decide)) ⟨P.same ▸ S.low, P.low, ⟨Y, by rw [v8, v9, P.same]; exact R⟩, now, more⟩)
    · exact .inr (more υ same F)
  · refine turn_cycle (σ := σ) (M := dest k (σ.word 11)) nodes.few vk va vb go z rfl rfl rfl S.low S.stage S.called C lacks (by omega)
      (fun υ stop F _ left same => ⟨.inr ⟨stop, .inr (more υ same F)⟩, fun _ => by omega⟩) fun υ go' m1 m2 low' C' lacks' _ _ left same => ⟨.inl ⟨go', ?_, ?_, ?_⟩, fun _ => by omega⟩
    all_goals
      have v8 : υ.word 8 = σ.word 8 := same.word 8 (by decide)
      have v9 : υ.word 9 = σ.word 9 := same.word 9 (by decide)
      have v44 : υ.var 44 = σ.var 44 := same.var 44 (by decide)
      have v45 : υ.var 45 = σ.var 45 := same.var 45 (by decide)
      have v68 : υ.var 68 = σ.var 68 := same.var 68 (by decide)
      have ⟨S', C'⟩ := C'.now S.stage
    · refine ⟨m1 ▸ low, m1 ▸ moved, r2, e, U, Y, low', by rw [v8, v9, m1, m2]; exact S', by rw [m2]; exact S.called, ?_⟩
      rw [v8, v9, m1, same.word 6 (by decide)]; exact S.head.rows C'.within
    · exact ⟨by rw [v44]; exact la, by rw [v45]; exact lb, by rw [v44, m2]; exact ma, by rw [v45, m2]; exact mb, by rw [v44, v45, m2]; exact ne, by rw [v44, v45, v8]; exact tight⟩
    · exact ⟨r2, a, b, e, v44.trans va, v45.trans vb, by rw [v68, m2]; exact old, .inr ⟨by rw [v68]; exact z, lacks', by rw [v8, v9, m1, m2]; exact C'⟩⟩

end DecoderProof.IR.Named.Blossom
