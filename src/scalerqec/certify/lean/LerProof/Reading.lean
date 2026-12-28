import LerProof.Pairs
/-!
# The reading of a pattern of marks

A *sequence* is a list of arcs (edges with a direction) that go forward along the strip.  It gains something for each arc and
loses something for each gap between two arcs, by any function `loss` of the two places.  A sequence of marks is the *reading*
of a pattern if each other sequence of its marks has a smaller score (`Best`).  So a pattern has at most one reading
(`Best.unique`), and that is all the lower end needs from the rule: it holds for each choice of gains and losses.

`beaten` says why a sequence `F` can fail to be the reading.  Let `S` be another sequence with at least the same score.  The two
have some edges in common, and between two of these there is a *window* in which `S` has other marks, and these are at least as
good as what `F` has there.  So `F` is the reading if no window has such other marks.  An edge that both have may be passed in the
two directions, so each end of a window has up to two places.
-/
namespace LerProof
open DecoderProof

/-- An edge with a direction. -/
structure Arc where
  edge : Nat
  tail : Nat
  head : Nat
deriving DecidableEq, Repr

/-- The same edge in the other direction. -/
def Arc.turn (a : Arc) : Arc := ⟨a.edge, a.head, a.tail⟩

/-- The rule that finds the reading of a pattern. -/
structure Rule where
  near : Nat
  far : Nat
  /-- The arcs that a sequence may use. -/
  arcs : List Arc
  /-- The position of an arc along the strip.  It rises along a sequence. -/
  rank : Arc → Nat
  gain : Arc → Int
  loss : Nat → Nat → Int

namespace Rule
variable (R : Rule)

/-- The score of the arcs between two places. -/
def span (h : Nat) : List Arc → Nat → Int
  | [], z => -R.loss h z
  | s :: S, z => R.gain s - R.loss h s.tail + span s.head S z

/-- The score of a sequence. -/
def score (S : List Arc) : Int := R.span R.near S R.far

/-- A sequence of the rule. -/
def Seq (S : List Arc) : Prop := (∀ s ∈ S, s ∈ R.arcs) ∧ S.Pairwise fun s t => R.rank s < R.rank t

/-- `F` is the reading of `y`: other sequences of marks of `y` are worse. -/
def Best (F : List Arc) (y : Choice) : Prop :=
  ∀ S, R.Seq S → (∀ s ∈ S, y s.edge = true) → S.map Arc.edge ≠ F.map Arc.edge → R.score S < R.score F

variable {R}

/-- A pattern has at most one reading. -/
theorem Best.unique {F F' : List Arc} {y : Choice} (b : R.Best F y) (b' : R.Best F' y) (s : R.Seq F) (s' : R.Seq F')
    (m : ∀ a ∈ F, y a.edge = true) (m' : ∀ a ∈ F', y a.edge = true) : F.map Arc.edge = F'.map Arc.edge := by
  refine Classical.byContradiction fun ne => ?_
  have := b F' s' m' fun e => ne e.symm
  have := b' F s m ne
  omega

theorem span_append (h : Nat) (S : List Arc) (s : Arc) (T : List Arc) (z : Nat) :
    R.span h (S ++ s :: T) z = R.span h S s.tail + R.gain s + R.span s.head T z := by
  induction S generalizing h with
  | nil => simp only [List.nil_append, span]; omega
  | cons a S ih => simp only [List.cons_append, span, ih]; omega

/-- The place from which a gap after `P` starts: the head of the last arc, or `h`. -/
def out (h : Nat) (P : List Arc) : Nat := (P.getLast?.map Arc.head).getD h

/-- The place where a gap before `Q` ends: the tail of the first arc, or `z`. -/
def into (z : Nat) (Q : List Arc) : Nat := (Q.head?.map Arc.tail).getD z

/-- The places from which another sequence may continue after the arc: it may have passed the edge the other way round. -/
def Outs (h : Nat) (P : List Arc) (h' : Nat) : Prop := h' = out h P ∨ ∃ a, P.getLast? = some a ∧ a.turn ∈ R.arcs ∧ h' = a.tail

/-- The places at which another sequence may reach the next arc. -/
def Ins (z : Nat) (Q : List Arc) (z' : Nat) : Prop := z' = into z Q ∨ ∃ a, Q.head? = some a ∧ a.turn ∈ R.arcs ∧ z' = a.head

/-! ## Why a sequence is not the reading -/

/-- The arcs of the rule fit together: an edge has at most its two directions, with the same gain and the same position. -/
structure Sound (R : Rule) : Prop where
  same : ∀ a ∈ R.arcs, ∀ b ∈ R.arcs, a.edge = b.edge → b = a ∨ b = a.turn
  gain : ∀ a, R.gain a.turn = R.gain a
  rank : ∀ a, R.rank a.turn = R.rank a

variable (R) in
/-- To leave marks out gains nothing, and neither does to pass a mark the other way round. -/
structure Tight (F : List Arc) : Prop where
  empty : ∀ P M Q, F = P ++ M ++ Q → M ≠ [] → ∀ h z, R.Outs R.near P h → R.Ins R.far Q z →
    -R.loss h z < R.span (out R.near P) M (into R.far Q)
  turn : ∀ P Q, F = P ++ Q → ∀ h z, R.Outs R.near P h → R.Ins R.far Q z →
    R.loss (out R.near P) (into R.far Q) ≤ R.loss h z

variable (R) in
/-- A window of `F`: the part `M` between two places, and other arcs `G` that are at least as good there. -/
structure Window (F P M Q : List Arc) (h z : Nat) (G : List Arc) : Prop where
  split : F = P ++ M ++ Q
  start : R.Outs R.near P h
  stop : R.Ins R.far Q z
  some : G ≠ []
  other : ∀ g ∈ G, g.edge ∉ F.map Arc.edge
  seq : R.Seq G
  beats : R.span (out R.near P) M (into R.far Q) ≤ R.span h G z

/-- Split a list at the first arc whose edge is in `E`. -/
theorem first_common (E : List Nat) (S : List Arc) :
    (∀ s ∈ S, s.edge ∉ E) ∨ ∃ G s T, S = G ++ s :: T ∧ (∀ g ∈ G, g.edge ∉ E) ∧ s.edge ∈ E := by
  induction S with
  | nil => left; simp
  | cons a S ih =>
    by_cases ha : a.edge ∈ E
    · right; exact ⟨[], a, S, rfl, by simp, ha⟩
    · rcases ih with none | ⟨G, s, T, rfl, hG, hs⟩
      · left; intro s hs; rcases List.mem_cons.1 hs with rfl | hs
        · exact ha
        · exact none s hs
      · right; refine ⟨a :: G, s, T, rfl, ?_, hs⟩
        intro g hg; rcases List.mem_cons.1 hg with rfl | hg
        · exact ha
        · exact hG g hg

theorem out_snoc (h : Nat) (P : List Arc) (f : Arc) : out h (P ++ [f]) = f.head := by simp [out]

theorem into_cons (z : Nat) (f : Arc) (Q : List Arc) : into z (f :: Q) = f.tail := by simp [into]

/-- The induction along the other sequence: `P` is behind, `F₁` and `S₁` are ahead. -/
private theorem beaten_from (sound : Sound R) {F : List Arc} (tight : R.Tight F) (hF : R.Seq F) :
    ∀ (n : Nat) (P F₁ S₁ : List Arc) (h : Nat), S₁.length ≤ n → F = P ++ F₁ → R.Outs R.near P h → R.Seq S₁ →
      (∀ p ∈ P, ∀ s ∈ S₁, R.rank p < R.rank s) →
      (R.span (out R.near P) F₁ R.far ≤ R.span h S₁ R.far ∧ S₁.map Arc.edge ≠ F₁.map Arc.edge ∨
        R.span (out R.near P) F₁ R.far < R.span h S₁ R.far) →
      ∃ P M Q h z G, R.Window F P M Q h z G ∧ ∀ g ∈ G, g ∈ S₁ := by
  intro n
  induction n with
  | zero =>
    intro P F₁ S₁ h hn eF hh _ _ better
    have : S₁ = [] := List.length_eq_zero_iff.1 (Nat.le_zero.1 hn)
    subst this
    by_cases e : F₁ = []
    · subst e
      have := tight.turn P [] eF h R.far hh (Or.inl rfl)
      simp only [into, List.head?_nil, Option.map_none, Option.getD_none] at this
      rcases better with ⟨_, ne⟩ | lt
      · exact absurd rfl ne
      · simp only [span] at lt; omega
    · have := tight.empty P F₁ [] (by simpa using eF) e h R.far hh (Or.inl rfl)
      simp only [into, List.head?_nil, Option.map_none, Option.getD_none] at this
      rcases better with ⟨le, _⟩ | lt <;> simp only [span] at * <;> omega
  | succ n ih =>
    intro P F₁ S₁ h hn eF hh hS behind better
    -- an arc ahead has no edge that is behind
    have fresh : ∀ s ∈ S₁, s.edge ∉ P.map Arc.edge := by
      intro s hs mem
      obtain ⟨p, hp, e⟩ := List.mem_map.1 mem
      have hp' := hF.1 p (by rw [eF]; simp [hp])
      have := behind p hp s hs
      rcases sound.same p hp' s (hS.1 s hs) e with rfl | rfl
      · omega
      · rw [sound.rank] at this; omega
    rcases first_common (F₁.map Arc.edge) S₁ with none | ⟨G, s, T, rfl, hG, hs⟩
    · by_cases e : S₁ = []
      · exact ih P F₁ S₁ h (by simp [e]) eF hh hS behind better
      · refine ⟨P, F₁, [], h, R.far, S₁, ⟨by simpa using eF, hh, Or.inl rfl, e, ?_, hS, ?_⟩, fun g hg => hg⟩
        · intro g hg mem
          rw [eF, List.map_append, List.mem_append] at mem
          exact mem.elim (fresh g hg) (none g hg)
        · simp only [into, List.head?_nil, Option.map_none, Option.getD_none]
          rcases better with ⟨le, _⟩ | lt <;> omega
    · obtain ⟨f, hf, e⟩ := List.mem_map.1 hs
      obtain ⟨M, F₂, rfl⟩ := List.append_of_mem hf
      have eF' : F = P ++ M ++ f :: F₂ := by rw [eF, List.append_assoc]
      have hfF : f ∈ R.arcs := hF.1 f (by rw [eF']; simp)
      have hsR : s ∈ R.arcs := hS.1 s (by simp)
      have way := sound.same f hfF s hsR e
      have gains : R.gain s = R.gain f := by rcases way with rfl | rfl; rfl; exact sound.gain f
      have ranks : R.rank s = R.rank f := by rcases way with rfl | rfl; rfl; exact sound.rank f
      have stop : R.Ins R.far (f :: F₂) s.tail := by
        rcases way with rfl | rfl
        · left; rw [into_cons]
        · right; exact ⟨f, rfl, hsR, rfl⟩
      have start : R.Outs R.near (P ++ M ++ [f]) s.head := by
        rcases way with rfl | rfl
        · left; rw [out_snoc]
        · right; exact ⟨f, by simp, hsR, rfl⟩
      have sorted := (List.pairwise_append.1 hS.2)
      have split₁ := R.span_append h G s T R.far
      have split₂ := R.span_append (out R.near P) M f F₂ R.far
      have hGS : R.Seq G := ⟨fun g hg => hS.1 g (by simp [hg]), sorted.1⟩
      have hTS : R.Seq T := ⟨fun g hg => hS.1 g (by simp [hg]), (List.pairwise_cons.1 sorted.2.1).2⟩
      by_cases won : G ≠ [] ∧ R.span (out R.near P) M f.tail ≤ R.span h G s.tail
      · refine ⟨P, M, f :: F₂, h, s.tail, G, ⟨eF', hh, stop, won.1, ?_, hGS, by rw [into_cons]; exact won.2⟩,
          fun g hg => by simp [hg]⟩
        intro g hg mem
        rw [eF, List.map_append, List.mem_append] at mem
        exact mem.elim (fresh g (by simp [hg])) (hG g hg)
      · -- the window is lost or trivial, so the rest is won
        have rest : R.span (out R.near (P ++ M ++ [f])) F₂ R.far ≤ R.span s.head T R.far ∧ T.map Arc.edge ≠ F₂.map Arc.edge ∨
            R.span (out R.near (P ++ M ++ [f])) F₂ R.far < R.span s.head T R.far := by
          rw [out_snoc]
          by_cases g0 : G = []
          · subst g0
            by_cases m0 : M = []
            · subst m0
              have t := tight.turn P (f :: F₂) (by simpa using eF') h s.tail hh stop
              rw [into_cons] at t
              simp only [span] at split₁ split₂
              rcases better with ⟨le, ne⟩ | lt
              · left; refine ⟨by omega, fun same => ne ?_⟩
                simp [same, e]
              · right; omega
            · have t := tight.empty P M (f :: F₂) eF' m0 h s.tail hh stop
              rw [into_cons] at t
              simp only [span] at split₁
              right; rcases better with ⟨le, _⟩ | lt <;> omega
          · have : ¬ R.span (out R.near P) M f.tail ≤ R.span h G s.tail := fun le => won ⟨g0, le⟩
            right; rcases better with ⟨le, _⟩ | lt <;> omega
        have eF'' : F = P ++ M ++ [f] ++ F₂ := by rw [eF']; simp
        have hF2 := hF.2
        rw [eF''] at hF2
        have before := (List.pairwise_append.1 (List.pairwise_append.1 hF2).1).2.2
        obtain ⟨P', M', Q', h', z', G', w, sub⟩ := ih (P ++ M ++ [f]) F₂ T s.head
          (by simp only [List.length_append, List.length_cons] at hn; omega) eF'' start hTS (by
            intro p hp t ht
            have st := (List.pairwise_cons.1 sorted.2.1).1 t ht
            rcases List.mem_append.1 hp with hp | hp
            · have := before p hp f (by simp); omega
            · rw [List.mem_singleton.1 hp]; omega) rest
        exact ⟨P', M', Q', h', z', G', w, fun g hg => by simp [sub g hg]⟩

/-- **Why a sequence is not the reading.**  If another sequence with other edges has at least the same score, then in some window
other arcs of it are at least as good as what `F` has there. -/
theorem beaten (sound : Sound R) {F : List Arc} (tight : R.Tight F) (hF : R.Seq F) {S : List Arc} (hS : R.Seq S)
    (ne : S.map Arc.edge ≠ F.map Arc.edge) (le : R.score F ≤ R.score S) :
    ∃ P M Q h z G, R.Window F P M Q h z G ∧ ∀ g ∈ G, g ∈ S :=
  beaten_from sound tight hF S.length [] F S R.near (Nat.le_refl _) rfl (Or.inl rfl) hS (by simp) (Or.inl ⟨le, ne⟩)

/-- `F` is the reading if no window has other marks that are at least as good. -/
theorem best_of (sound : Sound R) {F : List Arc} (tight : R.Tight F) (hF : R.Seq F) {y : Choice}
    (calm : ∀ P M Q h z G, R.Window F P M Q h z G → ¬ ∀ g ∈ G, y g.edge = true) : R.Best F y := by
  intro S hS marks ne
  refine Classical.byContradiction fun not => ?_
  obtain ⟨P, M, Q, h, z, G, w, sub⟩ := beaten sound tight hF hS ne (by omega)
  exact calm P M Q h z G w fun g hg => marks g (sub g hg)

end Rule
end LerProof
