import LerProof.Cost
/-!
# The windows of a part, added up along its gaps

A part of a way is a list of arcs with a gap before, between and behind them.  A rival starts in one gap and stops in the same or
in a later one, so there are quadratically many windows.  A *meter* pays for all of them in one pass.  A window that starts in a
gap opens some states with weights (`opens`).  Each further arc with its gap moves them (`next`) and pays for the windows that
stop there (`close`).  Windows within one gap are paid at once (`alone`).

`Meter.sound` is the result: the rivals of the part cost at most what the pass adds up (`Meter.total`), if this holds for each
single step (`Meter.Pays`).  An arc that can be passed in both directions gives the gaps beside it a second end.
-/
namespace LerProof
open DecoderProof

/-- A gap between two arcs of a part: where it starts and stops, and where a rival may start and stop instead (the same place if
there is no other one). -/
structure Gap where
  start : Nat
  back : Nat
  stop : Nat
  ahead : Nat
deriving DecidableEq, Repr

namespace Gap

/-- The one or two different numbers of a pair. -/
def ends (a b : Nat) : List Nat := if a = b then [a] else [a, b]

def starts (g : Gap) : List Nat := ends g.start g.back
def stops (g : Gap) : List Nat := ends g.stop g.ahead

theorem mem_ends {a b x : Nat} : x ∈ ends a b ↔ x = a ∨ x = b := by
  rw [ends]; split
  · rename_i h; subst h; simp
  · simp

end Gap

/-- The arcs of a part, each with the gap behind it. -/
abbrev Rest := List (Arc × Gap)

namespace Rule
variable (R : Rule)

/-- The gaps fit to the arcs. -/
def Fits : Gap → Rest → Prop
  | g, [] => g.stop = R.far ∧ g.ahead = R.far
  | g, (e, g') :: rest => (g.stop = e.tail ∧ (e.turn ∈ R.arcs → g.ahead = e.head)) ∧
      (g'.start = e.head ∧ (e.turn ∈ R.arcs → g'.back = e.tail)) ∧ Fits g' rest

/-- What the gap costs the part. -/
def gapLoss (g : Gap) : Int := R.loss g.start g.stop

/-- `G` wins in a window that starts at one of the places `H` and stops behind one of the next arcs, where `v` is the score of the
part up to now. -/
def Later (H : List Nat) (v : Int) : Rest → List Arc → Prop
  | [], _ => False
  | (e, g) :: rest, G => (∃ h ∈ H, ∃ z ∈ g.stops, v + R.gain e - R.gapLoss g ≤ R.span h G z) ∨
      Later H (v + R.gain e - R.gapLoss g) rest G

/-- `G` wins in some window. -/
def Wins : Gap → Rest → List Arc → Prop
  | g, [], G => ∃ h ∈ g.starts, ∃ z ∈ g.stops, -R.gapLoss g ≤ R.span h G z
  | g, (e, g') :: rest, G => (∃ h ∈ g.starts, ∃ z ∈ g.stops, -R.gapLoss g ≤ R.span h G z) ∨
      R.Later g.starts (-R.gapLoss g) ((e, g') :: rest) G ∨ Wins g' rest G

variable {R}

/-- Where a window stops behind the arcs of a part. -/
theorem into_fits {g : Gap} {rest : Rest} (fits : R.Fits g rest) {z : Nat}
    (stop : R.Ins R.far (rest.map Prod.fst) z) : z ∈ g.stops ∧ into R.far (rest.map Prod.fst) = g.stop := by
  cases rest with
  | nil =>
    rcases stop with e | ⟨a, h, _⟩
    · exact ⟨Gap.mem_ends.2 (Or.inl (by rw [e, fits.1]; rfl)), fits.1.symm⟩
    · simp at h
  | cons s rest =>
    obtain ⟨⟨t, a⟩, _⟩ := fits
    refine ⟨?_, by rw [t]; rfl⟩
    rcases stop with e | ⟨b, h, turn, e⟩
    · exact Gap.mem_ends.2 (Or.inl (by rw [e, t]; rfl))
    · simp only [List.map_cons, List.head?_cons, Option.some.injEq] at h
      subst h
      exact Gap.mem_ends.2 (Or.inr (by rw [e, a turn]))

/-- A window behind some more arcs. -/
private theorem later_of {g : Gap} {rest : Rest} (fits : R.Fits g rest) {H : List Nat} {h : Nat} (hh : h ∈ H) {v : Int}
    {M Q G : List Arc} {z : Nat} (split : rest.map Prod.fst = M ++ Q) (some : M ≠ []) (stop : R.Ins R.far Q z)
    (le : v + R.gapLoss g + R.span g.start M (into R.far Q) ≤ R.span h G z) : R.Later H v rest G := by
  induction rest generalizing g v M with
  | nil => simp at split; exact absurd split.1 some
  | cons s rest ih =>
    obtain ⟨e, g'⟩ := s
    obtain ⟨⟨t, _⟩, ⟨h', _⟩, fits'⟩ := fits
    cases M with
    | nil => exact absurd rfl some
    | cons a M =>
      simp only [List.map_cons, List.cons_append, List.cons.injEq] at split
      obtain ⟨rfl, split⟩ := split
      simp only [span] at le
      have gl : R.gapLoss g = R.loss g.start e.tail := by rw [gapLoss, t]
      rw [Later]
      by_cases m : M = []
      · subst m
        rw [List.nil_append] at split
        subst split
        obtain ⟨mem, eq⟩ := into_fits fits' stop
        refine Or.inl ⟨h, hh, z, mem, ?_⟩
        rw [eq, span] at le
        rw [gapLoss, h']; omega
      · refine Or.inr (ih fits' split m ?_)
        rw [h']; omega

/-- **Every rival of a part wins in a window of its gaps.** -/
theorem wins_of {g : Gap} {rest : Rest} (fits : R.Fits g rest) (from_near : g.start = R.near) {P M Q : List Arc} {h z : Nat}
    {G : List Arc} (w : R.Window (rest.map Prod.fst) P M Q h z G) : R.Wins g rest G := by
  -- go along the arcs before the window
  suffices general : ∀ (P' P₀ : List Arc) (g : Gap) (rest : Rest), P = P₀ ++ P' → R.Fits g rest → rest.map Prod.fst = P' ++ M ++ Q →
      (P' = [] → h ∈ g.starts ∧ out R.near P = g.start) → R.Wins g rest G by
    refine general P [] g rest rfl fits w.split fun e => ?_
    subst e
    refine ⟨?_, from_near.symm⟩
    rcases w.start with e | ⟨a, ha, _⟩
    · exact Gap.mem_ends.2 (Or.inl (by rw [e, from_near]; rfl))
    · simp at ha
  intro P'
  induction P' with
  | nil =>
    intro P₀ g rest _ fits split start
    obtain ⟨mem, eq⟩ := start rfl
    have beats := w.beats
    rw [eq] at beats
    by_cases m : M = []
    · subst m
      simp only [List.nil_append] at split
      subst split
      obtain ⟨mem', eq'⟩ := into_fits fits w.stop
      rw [eq', span] at beats
      cases rest with
      | nil => exact ⟨h, mem, z, mem', beats⟩
      | cons s rest => exact Or.inl ⟨h, mem, z, mem', beats⟩
    · rw [List.nil_append] at split
      have := later_of (v := -R.gapLoss g) (G := G) fits mem split m w.stop (by omega)
      cases rest with
      | nil => exact absurd this (by simp [Later])
      | cons s rest => exact Or.inr (Or.inl this)
  | cons a P' ih =>
    intro P₀ g rest eP fits split _
    cases rest with
    | nil => simp at split
    | cons s rest =>
      obtain ⟨e, g'⟩ := s
      obtain ⟨_, ⟨h', b'⟩, fits'⟩ := fits
      simp only [List.map_cons, List.cons_append, List.cons.injEq] at split
      obtain ⟨rfl, split⟩ := split
      refine Or.inr (Or.inr (ih (P₀ ++ [e]) g' rest (by rw [eP]; simp) fits' split fun p => ?_))
      subst p
      have o : out R.near P = e.head := by rw [eP]; exact out_snoc _ _ _
      refine ⟨?_, by rw [o, h']⟩
      rcases w.start with e' | ⟨b, hb, turn, e'⟩
      · exact Gap.mem_ends.2 (Or.inl (by rw [e', o, h']))
      · rw [eP] at hb
        simp only [List.getLast?_append, List.getLast?_singleton, Option.some_or, Option.some.injEq] at hb
        subst hb
        exact Gap.mem_ends.2 (Or.inr (by rw [e', b' turn]))

end Rule

/-! ## The pass -/

/-- What the pass does in each gap; `σ` are its states. -/
structure Meter (σ : Type) where
  alone : Gap → Rat
  opens : Gap → List (σ × Rat)
  close : σ → Arc → Gap → Rat
  next : σ → Arc → Gap → List (σ × Rat)

namespace Meter
variable {σ : Type} (𝓜 : Meter σ)

/-- What an open state costs from here on. -/
def after : Rest → σ → Rat
  | [], _ => 0
  | (e, g) :: rest, s => 𝓜.close s e g + rsum (𝓜.next s e g) fun t => t.2 * after rest t.1

/-- What some open states with weights cost from here on. -/
def pay (rest : Rest) (l : List (σ × Rat)) : Rat := rsum l fun t => t.2 * 𝓜.after rest t.1

/-- The states after an arc and its gap. -/
def move (e : Arc) (g : Gap) (l : List (σ × Rat)) : List (σ × Rat) :=
  l.flatMap fun t => (𝓜.next t.1 e g).map fun s => (s.1, t.2 * s.2)

/-- The sum over all windows. -/
def total : Gap → Rest → Rat
  | g, [] => 𝓜.alone g
  | g, (e, g') :: rest => 𝓜.alone g + 𝓜.pay ((e, g') :: rest) (𝓜.opens g) + total g' rest

variable {𝓜}

theorem pay_cons (e : Arc) (g : Gap) (rest : Rest) (l : List (σ × Rat)) :
    𝓜.pay ((e, g) :: rest) l = rsum l (fun t => t.2 * 𝓜.close t.1 e g) + 𝓜.pay rest (𝓜.move e g l) := by
  rw [pay, move, pay, rsum_flatMap, ← rsum_add]
  refine rsum_congr fun t _ => ?_
  rw [after, rsum_map, Rat.mul_add, ← rsum_mul]
  congr 1
  exact rsum_congr fun s _ => by grind

/-- **The pass pays for each step.**  `K g₀ v g l` says that the states `l` stand for the windows that have started in the gap `g₀`, where
`v` is the score of the part and `g` is the present gap.  `Ok` is what is known about the rivals, `Good` about the gaps, and
`Step g e g'` about the part. -/
structure Pays (𝓜 : Meter σ) (R : Rule) (π : Nat → Rat) (Ok : List Arc → Prop) (Good : Gap → Prop)
    (Step : Gap → Arc → Gap → Prop) (K : Gap → Int → Gap → List (σ × Rat) → Prop) : Prop where
  alone : ∀ g, Good g → Cost π (fun G => Ok G ∧ ∃ h ∈ g.starts, ∃ z ∈ g.stops, -R.gapLoss g ≤ R.span h G z) (𝓜.alone g)
  opens : ∀ g, Good g → K g (-R.gapLoss g) g (𝓜.opens g)
  close : ∀ g₀ v g l e g', K g₀ v g l → Step g e g' →
    Cost π (fun G => Ok G ∧ ∃ h ∈ g₀.starts, ∃ z ∈ g'.stops, v + R.gain e - R.gapLoss g' ≤ R.span h G z)
      (rsum l fun t => t.2 * 𝓜.close t.1 e g')
  next : ∀ g₀ v g l e g', K g₀ v g l → Step g e g' → K g₀ (v + R.gain e - R.gapLoss g') g' (𝓜.move e g' l)

/-- The gaps and steps of a part. -/
def Steps (Good : Gap → Prop) (Step : Gap → Arc → Gap → Prop) : Gap → Rest → Prop
  | g, [] => Good g
  | g, (e, g') :: rest => Good g ∧ Step g e g' ∧ Steps Good Step g' rest

variable {R : Rule} {π : Nat → Rat} {Ok : List Arc → Prop} {Good : Gap → Prop} {Step : Gap → Arc → Gap → Prop}
  {K : Gap → Int → Gap → List (σ × Rat) → Prop}

private theorem later_le (pays : 𝓜.Pays R π Ok Good Step K) {g₀ : Gap} {v : Int} {g : Gap} {rest : Rest} {l : List (σ × Rat)}
    (k : K g₀ v g l) (steps : Steps Good Step g rest) :
    Cost π (fun G => Ok G ∧ R.Later g₀.starts v rest G) (𝓜.pay rest l) := by
  induction rest generalizing v g l with
  | nil =>
    refine (Cost.none (Φ := fun G => Ok G ∧ R.Later g₀.starts v [] G) fun G p => p.2).mono (fun _ p => p)
      (rsum_nonneg fun t _ => ?_)
    rw [after, Rat.mul_zero]; exact Rat.le_refl
  | cons s rest ih =>
    obtain ⟨e, g'⟩ := s
    rw [pay_cons]
    exact ((pays.close g₀ v g l e g' k steps.2.1).or (ih (pays.next g₀ v g l e g' k steps.2.1) steps.2.2)).mono
      (fun G p => p.2.imp (⟨p.1, ·⟩) (⟨p.1, ·⟩)) Rat.le_refl

/-- **The rivals of a part cost at most the sum of the pass.** -/
theorem sound (pays : 𝓜.Pays R π Ok Good Step K) {g : Gap} {rest : Rest} (fits : R.Fits g rest) (from_near : g.start = R.near)
    (steps : Steps Good Step g rest) {B : List Nat}
    (ok : ∀ G, R.Seq G → G ≠ [] → (∀ a ∈ G, a.edge ∉ B ∧ a.edge ∉ edgesOf (rest.map Prod.fst)) → Ok G) :
    Cost π (R.Rival (rest.map Prod.fst) B) (𝓜.total g rest) := by
  have wins : ∀ (rest : Rest) (g : Gap), Steps Good Step g rest → Cost π (fun G => Ok G ∧ R.Wins g rest G) (𝓜.total g rest) := by
    intro rest
    induction rest with
    | nil => intro g good; exact pays.alone g good
    | cons s rest ih =>
      intro g steps
      obtain ⟨e, g'⟩ := s
      refine (((pays.alone g steps.1).or (later_le pays (pays.opens g steps.1) steps)).or (ih g' steps.2.2)).mono (fun G p => ?_)
        Rat.le_refl
      rcases p.2 with a | b | c
      · exact Or.inl (Or.inl ⟨p.1, a⟩)
      · exact Or.inl (Or.inr ⟨p.1, b⟩)
      · exact Or.inr ⟨p.1, c⟩
  refine (wins rest g steps).mono (fun G r => ?_) Rat.le_refl
  obtain ⟨⟨P, M, Q, h, z, w⟩, out⟩ := r
  exact ⟨ok G w.seq w.some fun a ha => ⟨out a ha, w.other a ha⟩, R.wins_of fits from_near w⟩

end Meter
end LerProof
