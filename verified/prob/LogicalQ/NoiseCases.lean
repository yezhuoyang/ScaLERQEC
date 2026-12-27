import LogicalQ.NoiseRules
/-!
# All cases of a model

`Model.cases` is a finite list that Lean computes, and `Model.covered` says that every place of every circuit is one of these cases.
`Model.promised` is the theorem that proves a model: one inequality for each case and each promise.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb

/-! ## The places of a circuit -/

/-- A qubit that rests, in a time step with these operations. -/
def Rests (s : Site) : Prop := ∃ q during, s.qubits = [q] ∧
  (s.asks = [.idle during] ∧ (∀ x ∈ during, x.1.reads = false) ∨ s.asks = [.wait] ∨ s.asks = [.idle during, .wait] ∧ ∃ x ∈ during, x.1.reads = true)

theorem rest_rests {resting : List ℕ} {step : List Line} : ∀ s ∈ rest resting step, Rests s := by
  intro s hs
  unfold rest at hs
  dsimp only at hs
  split_ifs at hs with h0
  · simp at hs
  · obtain ⟨q, _, hq⟩ := List.mem_filterMap.1 hs
    have h3 : ∀ x, x ∈ step.flatMap Line.read → x ∈ step.flatMap Line.busy := fun x hx => by
      obtain ⟨l, hl, hx⟩ := List.mem_flatMap.1 hx
      refine List.mem_flatMap.2 ⟨l, hl, ?_⟩
      match l with
      | .op g groups false =>
        simp only [Line.read] at hx
        split_ifs at hx
        · exact hx
        · simp at hx
      | .op _ _ true | .tick | .mark _ _ | .note => simp [Line.read] at hx
    by_cases h1 : q ∈ step.flatMap Line.busy <;>
      by_cases h2 : (step.flatMap Line.during).any (·.1.reads) = true ∧ q ∉ step.flatMap Line.read
    · rw [if_pos h1, if_pos h2] at hq
      simp only [List.nil_append, reduceCtorEq, if_false, Option.some.injEq] at hq
      subst hq
      exact ⟨q, step.flatMap Line.during, rfl, .inr (.inl rfl)⟩
    · rw [if_pos h1, if_neg h2] at hq
      simp at hq
    · rw [if_neg h1, if_pos h2] at hq
      simp only [List.cons_append, List.nil_append, reduceCtorEq, if_false, Option.some.injEq] at hq
      subst hq
      exact ⟨q, _, rfl, .inr (.inr ⟨rfl, List.any_eq_true.1 h2.1⟩)⟩
    · rw [if_neg h1, if_neg h2] at hq
      simp only [List.append_nil, reduceCtorEq, if_false, Option.some.injEq] at hq
      subst hq
      refine ⟨q, _, rfl, .inl ⟨rfl, fun x hx => ?_⟩⟩
      by_contra h4
      exact h2 ⟨List.any_eq_true.2 ⟨x, hx, by simpa using h4⟩, fun h5 => h1 (h3 q h5)⟩

theorem sites_kinds (resting : List ℕ) (c : List Line) : ∀ step, ∀ s ∈ sites resting c step,
    (∃ g h, h ∈ g.halves ∧ s.asks = [.op g h]) ∨ (∃ name, s.asks = [.mark name]) ∨ Rests s := by
  have key : ∀ l : Line, ∀ s ∈ l.sites, (∃ g h, h ∈ g.halves ∧ s.asks = [.op g h]) ∨ (∃ name, s.asks = [.mark name]) ∨ Rests s := fun l s hs => by
    match l with
    | .op g groups false =>
      simp only [Line.sites, List.mem_flatMap, List.mem_map] at hs
      obtain ⟨qs, _, h, hh, rfl⟩ := hs
      exact .inl ⟨g, h, hh, rfl⟩
    | .op g groups true => simp [Line.sites] at hs
    | .tick => simp [Line.sites] at hs
    | .mark name groups =>
      simp only [Line.sites, List.mem_map] at hs
      obtain ⟨qs, _, rfl⟩ := hs
      exact .inr (.inl ⟨name, rfl⟩)
    | .note => simp [Line.sites] at hs
  induction c with
  | nil => simp [sites]
  | cons l c ih =>
    intro step s hs
    unfold sites at hs
    split at hs
    · simp at *
    · rename_i h
      obtain ⟨rfl, rfl⟩ := List.cons.inj h
      rcases List.mem_append.1 hs with hs | hs
      · exact .inr (.inr (rest_rests s hs))
      · exact ih _ s hs
    · rename_i h
      obtain ⟨rfl, rfl⟩ := List.cons.inj h
      rcases List.mem_append.1 hs with hs | hs
      · exact key _ s hs
      · exact ih _ s hs

/-! ## The list of cases -/

open Gate in
/-- All of them. -/
def gates : List Gate := [H, S, S_DAG, X, Y, Z, I, SQRT_X, SQRT_X_DAG, SQRT_Y, SQRT_Y_DAG, C_XYZ, C_ZYX, C_NXYZ, C_NZYX, C_XNYZ, C_XYNZ, C_ZNYX,
  C_ZYNX, H_XY, H_YZ, H_NXY, H_NXZ, H_NYZ, CX, CY, CZ, XCX, XCY, XCZ, YCX, YCY, YCZ, SWAP, ISWAP, ISWAP_DAG, CXSWAP, CZSWAP, SWAPCX, II,
  SQRT_XX, SQRT_XX_DAG, SQRT_YY, SQRT_YY_DAG, SQRT_ZZ, SQRT_ZZ_DAG, SPP, SPP_DAG, R, RX, RY, M, MX, MY, MR, MRX, MRY, MPP, MXX, MYY, MZZ]

theorem mem_gates (g : Gate) : g ∈ gates := by cases g <;> decide

/-- The channels of a rule that count at a place. -/
def Rule.counting (r : Rule) (a : Ask) : List Happens := r.happens.filter (·.counts r.spot.names a)

def Ask.half : Ask → Half
  | .op _ h => h
  | _ => .whole

/-- The half of a measurement that also resets, if not all channels of the rule count there. -/
def halfOf (a : Ask) (r : Option Rule) : Half := if r.all fun r => r.counting a = r.happens then .whole else a.half

def counted (a : Ask) (r : Option Rule) : List (Rule × List Happens) := r.toList.map fun r => (r, r.counting a)

/-- Some places that are alike: `size` qubits (or `more`), and these conditions are true or false.  `rules` are those that count there, with those of
their channels that do. -/
structure Case where
  size : ℕ
  more : Bool := false
  known : Known := []
  does : List Does
  rules : List (Rule × List Happens) := []
  half : Half := .whole
deriving DecidableEq

def Sized (size : ℕ) (more : Bool) (w : ℕ) : Prop := w = size ∨ more = true ∧ size ≤ w

/-- Is this place of this kind? -/
def Case.At (k : Case) (V : Values) (qs : List ℕ) : Prop := Sized k.size k.more qs.length ∧ Holds V qs k.known

namespace Model
variable (M : Model)

/-- More qubits than any rule names, and more than two. -/
def many : ℕ := (M.rules.map (·.qubits.length)).foldr max 2 + 1

def sizes : List (ℕ × Bool) := (List.range M.many).map (·, false) ++ [(M.many, true)]

def one (a : Ask) (x : ℕ × Bool) (needed : Bool) : List Case := (branches (M.about a x.1)).filterMap fun b =>
  if (b.2 = none && needed) || !(b.2.all (·.possible a x.1)) then none else some ⟨x.1, x.2, b.1, doing a b.2, counted a b.2, halfOf a b.2⟩

def ofOps : List Case := gates.flatMap fun g => (M.sizes.filter (g.takes ·.1)).flatMap fun x =>
  g.halves.flatMap fun h => M.one (.op g h) x true

def ofMarks : List Case := (M.rules.flatMap fun r => match r.spot with | .mark x => [x] | _ => []).flatMap fun name =>
  (M.sizes.filter (0 < ·.1)).flatMap fun x => M.one (.mark name) x false

/-- The operations of a time step differ only in the rules for idle qubits that name them.  One of each kind is enough. -/
def beside (some : List (Gate × ℕ)) : List (Gate × ℕ) :=
  (some.foldr (fun x (l : List ((Gate × ℕ) × List Rule)) =>
    let own := M.about (.idle [x]) 1
    if l.any (·.2 = own) then l else (x, own) :: l) []).map (·.1)

def others : List (Gate × ℕ) := gates.flatMap fun g => if g.kind = .rotation then [(g, 1), (g, 2), (g, 3)] else [(g, 1)]

def both (during : List (Gate × ℕ)) : List Case :=
  (M.one (.idle during) (1, false) false).flatMap fun k => (M.one .wait (1, false) false).map fun k' =>
    ⟨1, false, k.known ++ k'.known, k.does ++ k'.does, k.rules ++ k'.rules, .whole⟩

/-- At most one operation of the time step. -/
def few : List (List (Gate × ℕ)) := [] :: (M.beside others).map ([·])
/-- The same for time steps in which nothing is measured or reset. -/
def calm : List (List (Gate × ℕ)) := [] :: (M.beside (others.filter (!·.1.reads))).map ([·])

def ofRest : List Case :=
  (M.calm.flatMap fun x => M.one (.idle x) (1, false) false) ++ M.one .wait (1, false) false ++
    (M.beside (others.filter (·.1.reads))).flatMap fun y => M.few.flatMap fun x => M.both (y :: x)

/-- **All cases of a model.**  The first one is a place where nothing happens, such as a mark that no rule names. -/
def cases : List Case := { size := 1, more := true, does := [] } :: M.ofOps ++ M.ofMarks ++ M.ofRest

/-! ## There are no other cases -/

/-- For the rules, numbers of qubits are alike from some number on. -/
theorem size_mem (w : ℕ) : ∃ x ∈ M.sizes, Sized x.1 x.2 w ∧ (∀ a, M.about a w = M.about a x.1) ∧ (∀ r : Rule, ∀ a, r.possible a w = r.possible a x.1) ∧
    (∀ g : Gate, g.takes w = g.takes x.1) ∧ ∀ (d : Does) a, d.channel.possible a d.names w → d.hit w = d.hit x.1 := by
  by_cases hw : w < M.many
  · exact ⟨(w, false), List.mem_append_left _ (List.mem_map.2 ⟨w, List.mem_range.2 hw, rfl⟩), .inl rfl, fun _ => rfl, fun _ _ => rfl, fun _ => rfl,
      fun _ _ _ => rfl⟩
  · have hw := Nat.le_of_not_lt hw
    have h2 : 3 ≤ M.many := by
      unfold many
      have : ∀ l : List ℕ, 2 ≤ l.foldr max 2 := fun l => by induction l <;> simp_all
      exact Nat.succ_le_succ (this _)
    have h3 : ∀ r ∈ M.rules, r.qubits.length < M.many := fun r hr => by
      unfold many
      have : ∀ l : List ℕ, ∀ x ∈ l, x ≤ l.foldr max 2 := fun l => by
        induction l with
        | nil => simp
        | cons y l ih => intro x hx; rcases List.mem_cons.1 hx with rfl | hx; · simp
                         · exact (ih x hx).trans (by simp)
      exact Nat.lt_succ_of_le (this _ _ (List.mem_map.2 ⟨r, hr, rfl⟩))
    have h4 : ∀ g h, called g h w = called g h M.many := fun g h => by
      have : ∀ v, 3 ≤ v → called g h v = called g h 3 := fun v hv => by
        have h1 : v ≠ 1 := by omega
        have h2 : v ≠ 2 := by omega
        unfold called
        simp [h1, h2]
      rw [this w (by omega), this _ h2]
    have n1 : w ≠ 1 := by omega
    have n2 : w ≠ 2 := by omega
    have m1 : M.many ≠ 1 := by omega
    have m2 : M.many ≠ 2 := by omega
    have w2 : ¬w ≤ 2 := by omega
    have k2 : ¬M.many ≤ 2 := by omega
    have w1 : 1 ≤ w := by omega
    have b2 : (w == 2) = false := beq_false_of_ne n2
    have b3 : (M.many == 2) = false := beq_false_of_ne m2
    have k1 : 1 ≤ M.many := by omega
    have p : ∀ (c : Channel) a names, c.possible a names w = c.possible a names M.many := fun c a names => by
      cases c <;> simp [Channel.possible, n2, m2, w2, k2, beq_false_of_ne n1, beq_false_of_ne m1]
    refine ⟨(M.many, true), List.mem_append_right _ (List.mem_singleton.2 rfl), .inr ⟨rfl, hw⟩, fun a => ?_, fun r a => ?_, fun g => ?_, fun d a hd => ?_⟩
    · refine List.filter_congr fun r hr => ?_
      have h5 := h3 r hr
      have e1 : ¬r.qubits.length = w := by omega
      have e2 : ¬r.qubits.length = M.many := by omega
      unfold Rule.about
      rw [decide_eq_false e1, decide_eq_false e2]
      cases r.spot <;> cases a <;> simp only [h4, n1, m1]
    · unfold Rule.possible; simp only [p]
    · unfold Gate.takes; split <;> simp [n1, m1, b2, b3, w1, k1]
    · obtain ⟨names, basis, side, c⟩ := d
      cases c with
      | uniform r => unfold Channel.possible at hd; cases a <;> simp [w2] at hd
      | _ => rfl

variable {M}

/-- What a case has to say about a place. -/
def Fine (M : Model) (V : Values) (qs : List ℕ) (k : Case) : Prop := k.At (M.values V) qs ∧
  ∀ d ∈ k.does, (∃ a, d.channel.possible a d.names qs.length = true) ∧ (d.names = [] ∨ d.names.length = qs.length) ∧ d.hit qs.length = d.hit k.size

theorem one_mem {V : Values} {qs : List ℕ} {a : Ask} {x : ℕ × Bool} {needed : Bool} (hx : Sized x.1 x.2 qs.length)
    (h1 : M.about a qs.length = M.about a x.1) (h2 : ∀ r : Rule, r.possible a qs.length = r.possible a x.1)
    (h3 : ∀ (d : Does) a, d.channel.possible a d.names qs.length → d.hit qs.length = d.hit x.1)
    (hn : needed = true → (M.first V qs a).isSome) (hp : ∀ r ∈ M.first V qs a, r.possible a qs.length = true) :
    ∃ k ∈ M.one a x needed, Fine M V qs k ∧ k.does = doing a (M.first V qs a) ∧ k.rules = counted a (M.first V qs a) ∧ k.half = halfOf a (M.first V qs a) := by
  obtain ⟨b, hb, h4, h5⟩ := M.first_eq V qs a
  refine ⟨⟨x.1, x.2, b.1, doing a b.2, counted a b.2, halfOf a b.2⟩, List.mem_filterMap.2 ⟨b, h1 ▸ hb, ?_⟩, ⟨⟨hx, h4⟩, ?_⟩, by rw [h5], by rw [h5], by rw [h5]⟩
  · rw [if_neg]
    rw [h5]
    cases h6 : M.first V qs a with
    | none => cases needed <;> simp_all
    | some r => simp [← h2, hp r h6]
  · dsimp only
    rw [h5]
    intro d hd
    cases h6 : M.first V qs a with
    | none => rw [h6] at hd; simp [doing] at hd
    | some r =>
      rw [h6] at hd
      obtain ⟨h, hh, rfl⟩ := List.mem_map.1 (show d ∈ r.does a from hd)
      have h7 : h.channel.possible a r.qubits qs.length = true := List.all_eq_true.1 (hp r h6) h hh
      refine ⟨⟨a, h7⟩, ?_, h3 _ a h7⟩
      have h8 : r.about a qs.length = true := by
        classical
        unfold first at h6
        have := List.find?_some h6
        exact (of_decide_eq_true this).1
      unfold Rule.about at h8
      simpa using (Bool.and_eq_true _ _ |>.mp h8).1

/-! ### Idle qubits -/

/-- Does an operation of the time step matter for this rule? -/
def touch (r : Rule) (x : Gate × ℕ) : Bool := x.1.halves.any fun h => (called x.1 h x.2).any (· ∈ r.spot.names)

theorem about_idle (r : Rule) (during : List (Gate × ℕ)) (w : ℕ) : r.about (.idle during) w =
    ((r.qubits = [] || r.qubits.length = w) && match r.spot with | .idle names => names = [] || during.any (touch r) | _ => false) := by
  unfold Rule.about touch
  cases r.spot <;> rfl

theorem about_pair (r : Rule) (x : Gate × ℕ) (l : List (Gate × ℕ)) (w : ℕ) :
    r.about (.idle (x :: l)) w = (r.about (.idle [x]) w || r.about (.idle l) w) := by
  simp only [about_idle]
  cases r.spot <;> simp [Bool.and_or_distrib_left]
  grind

theorem about_mono {r : Rule} {l l' : List (Gate × ℕ)} (h : l ⊆ l') {w : ℕ} (hr : r.about (.idle l) w = true) : r.about (.idle l') w = true := by
  rw [about_idle] at hr ⊢
  cases hs : r.spot with
  | idle names =>
    simp only [hs, Bool.and_eq_true, Bool.or_eq_true, List.any_eq_true] at hr ⊢
    exact ⟨hr.1, hr.2.imp id fun ⟨x, hx, h'⟩ => ⟨x, h hx, h'⟩⟩
  | _ => simp [hs] at hr

/-- One operation of the time step decides which rule is the first. -/
theorem first_idle (V : Values) (qs : List ℕ) (during : List (Gate × ℕ)) : ∃ l : List (Gate × ℕ), (l = [] ∨ ∃ x ∈ during, l = [x]) ∧
    ∀ l', l ⊆ l' → l' ⊆ during → M.first V qs (.idle l') = M.first V qs (.idle during) := by
  classical
  have mono : ∀ l', l' ⊆ during → ∀ r, M.Fits V qs (.idle l') r → M.Fits V qs (.idle during) r := fun l' h r hr => ⟨about_mono h hr.1, hr.2⟩
  cases h : M.first V qs (.idle during) with
  | none =>
    refine ⟨[], .inl rfl, fun l' _ h' => ?_⟩
    unfold first at h ⊢
    rw [List.find?_eq_none] at h ⊢
    intro r hr h1
    exact h r hr (decide_eq_true (mono l' h' r (of_decide_eq_true h1)))
  | some r =>
    unfold first at h
    obtain ⟨h1, as, bs, h2, h3⟩ := List.find?_eq_some_iff_append.1 h
    have h1 := of_decide_eq_true h1
    have key : ∃ l : List (Gate × ℕ), (l = [] ∨ ∃ x ∈ during, l = [x]) ∧ r.about (.idle l) qs.length = true := by
      have h4 := h1.1
      rw [about_idle] at h4
      cases hs : r.spot with
      | idle names =>
        simp only [hs, Bool.and_eq_true, Bool.or_eq_true, List.any_eq_true] at h4
        rcases h4.2 with h5 | ⟨x, hx, h5⟩
        · exact ⟨[], .inl rfl, by rw [about_idle, hs]; simp only [Bool.and_eq_true, Bool.or_eq_true]; exact ⟨h4.1, .inl h5⟩⟩
        · exact ⟨[x], .inr ⟨x, hx, rfl⟩, by rw [about_idle, hs]; simp only [Bool.and_eq_true, Bool.or_eq_true]; exact ⟨h4.1, .inr (by simpa using h5)⟩⟩
      | _ => simp [hs] at h4
    obtain ⟨l, hl, h4⟩ := key
    refine ⟨l, hl, fun l' h5 h6 => ?_⟩
    unfold first
    refine List.find?_eq_some_iff_append.2 ⟨decide_eq_true ⟨about_mono h5 h4, h1.2⟩, as, bs, h2, fun a ha => ?_⟩
    have := h3 a ha
    simp only [Bool.not_eq_true', decide_eq_false_iff_not] at this ⊢
    exact fun h7 => this (mono l' h6 a h7)

theorem beside_mem (some : List (Gate × ℕ)) : ∀ x ∈ some, ∃ y ∈ M.beside some, M.about (.idle [x]) 1 = M.about (.idle [y]) 1 := by
  suffices h : ∀ l : List (Gate × ℕ), let out := l.foldr (fun x (l : List ((Gate × ℕ) × List Rule)) =>
      let own := M.about (.idle [x]) 1
      if l.any (·.2 = own) then l else (x, own) :: l) []
      (∀ y ∈ out, y.2 = M.about (.idle [y.1]) 1) ∧ ∀ x ∈ l, ∃ y ∈ out, y.2 = M.about (.idle [x]) 1 by
    intro x hx
    obtain ⟨h1, h2⟩ := h some
    obtain ⟨y, hy, h3⟩ := h2 x hx
    exact ⟨y.1, List.mem_map.2 ⟨y, hy, rfl⟩, by rw [← h3, h1 y hy]⟩
  intro l
  induction l with
  | nil => simp
  | cons x l ih =>
    dsimp only at ih ⊢
    obtain ⟨h1, h2⟩ := ih
    rw [List.foldr_cons]
    split_ifs with h
    · refine ⟨h1, fun z hz => ?_⟩
      rcases List.mem_cons.1 hz with rfl | hz
      · obtain ⟨y, hy, h3⟩ := List.any_eq_true.1 h
        exact ⟨y, hy, of_decide_eq_true h3⟩
      · exact h2 z hz
    · constructor
      · intro y hy
        rcases List.mem_cons.1 hy with rfl | hy
        · rfl
        · exact h1 y hy
      · intro z hz
        rcases List.mem_cons.1 hz with rfl | hz
        · exact ⟨_, List.mem_cons_self, rfl⟩
        · obtain ⟨y, hy, h3⟩ := h2 z hz
          exact ⟨y, List.mem_cons_of_mem _ hy, h3⟩

theorem others_mem (x : Gate × ℕ) : ∃ y ∈ others, y.1 = x.1 ∧ ∀ r : Rule, touch r x = touch r y := by
  obtain ⟨g, w⟩ := x
  by_cases hg : g.kind = .rotation
  · have key : ∀ v, v ∈ [1, 2, 3] → (g, v) ∈ others := fun v hv =>
      List.mem_flatMap.2 ⟨g, mem_gates g, by rw [if_pos hg]; simp at hv ⊢; exact hv⟩
    by_cases h1 : w = 1
    · subst h1; exact ⟨_, key 1 (by simp), rfl, fun _ => rfl⟩
    · by_cases h2 : w = 2
      · subst h2; exact ⟨_, key 2 (by simp), rfl, fun _ => rfl⟩
      · refine ⟨_, key 3 (by simp), rfl, fun r => ?_⟩
        have : ∀ h, called g h w = called g h 3 := fun h => by unfold called; simp [h1, h2]
        simp only [touch, this]
  · refine ⟨(g, 1), List.mem_flatMap.2 ⟨g, mem_gates g, by rw [if_neg hg]; simp⟩, rfl, fun r => ?_⟩
    have : ∀ h, called g h w = called g h 1 := fun h => by unfold called; simp [hg]
    simp only [touch, this]

theorem find_same {α : Type*} {p q : α → Bool} {l : List α} (h : ∀ x ∈ l, p x = q x) : l.find? p = l.find? q := by
  induction l with
  | nil => rfl
  | cons x l ih => rw [List.find?_cons, List.find?_cons, h x List.mem_cons_self, ih fun y hy => h y (List.mem_cons_of_mem _ hy)]

theorem like_idle {V : Values} {q : ℕ} {l l' : List (Gate × ℕ)} (h : ∀ r ∈ M.rules, r.about (.idle l) 1 = r.about (.idle l') 1) :
    M.first V [q] (.idle l) = M.first V [q] (.idle l') := by
  classical
  unfold first Fits
  refine find_same fun r hr => ?_
  rw [show [q].length = 1 from rfl, h r hr]

theorem beside_like {some : List (Gate × ℕ)} {x : Gate × ℕ} (hx : x ∈ some) :
    ∃ y ∈ M.beside some, ∀ r ∈ M.rules, r.about (.idle [x]) 1 = r.about (.idle [y]) 1 := by
  obtain ⟨y, hy, h⟩ := beside_mem (M := M) some x hx
  refine ⟨y, hy, fun r hr => ?_⟩
  have key : ∀ z, r.about (.idle [z]) 1 = true ↔ r ∈ M.about (.idle [z]) 1 := fun z => by simp [about, hr]
  rw [Bool.eq_iff_iff, key, key, h]

theorem one_like {some : List (Gate × ℕ)} {x : Gate × ℕ} (hx : ∀ y ∈ others, y.1 = x.1 → y ∈ some) :
    ∃ y ∈ M.beside some, ∀ r ∈ M.rules, r.about (.idle [x]) 1 = r.about (.idle [y]) 1 := by
  obtain ⟨y, hy, h1, h2⟩ := others_mem x
  obtain ⟨z, hz, h3⟩ := beside_like (M := M) (hx y hy h1)
  exact ⟨z, hz, fun r hr => by rw [← h3 r hr, about_idle, about_idle]; simp only [List.any_cons, h2 r]⟩


theorem idle_few (V : Values) (q : ℕ) (during : List (Gate × ℕ)) : ∃ x ∈ M.few, M.first V [q] (.idle x) = M.first V [q] (.idle during) := by
  obtain ⟨l, hl, h⟩ := first_idle (M := M) V [q] during
  rcases hl with rfl | ⟨x, hx, rfl⟩
  · exact ⟨[], List.mem_cons_self, h [] (List.Subset.refl _) (List.nil_subset _)⟩
  · obtain ⟨y, hy, h1⟩ := one_like (M := M) (x := x) (some := others) fun _ hy _ => hy
    exact ⟨[y], List.mem_cons_of_mem _ (List.mem_map.2 ⟨y, hy, rfl⟩), by
      rw [← h [x] (List.Subset.refl _) (by simpa using hx)]; exact (like_idle h1).symm⟩

theorem idle_calm (V : Values) (q : ℕ) {during : List (Gate × ℕ)} (hr : ∀ x ∈ during, x.1.reads = false) :
    ∃ x ∈ M.calm, M.first V [q] (.idle x) = M.first V [q] (.idle during) := by
  obtain ⟨l, hl, h⟩ := first_idle (M := M) V [q] during
  rcases hl with rfl | ⟨x, hx, rfl⟩
  · exact ⟨[], List.mem_cons_self, h [] (List.Subset.refl _) (List.nil_subset _)⟩
  · obtain ⟨y, hy, h1⟩ := one_like (M := M) (x := x) (some := others.filter (!·.1.reads)) fun y hy h => List.mem_filter.2 ⟨hy, by rw [h, hr x hx]; rfl⟩
    exact ⟨[y], List.mem_cons_of_mem _ (List.mem_map.2 ⟨y, hy, rfl⟩), by
      rw [← h [x] (List.Subset.refl _) (by simpa using hx)]; exact (like_idle h1).symm⟩

theorem idle_loud (V : Values) (q : ℕ) {during : List (Gate × ℕ)} (hr : ∃ x ∈ during, x.1.reads = true) :
    ∃ y ∈ M.beside (others.filter (·.1.reads)), ∃ x ∈ M.few, M.first V [q] (.idle (y :: x)) = M.first V [q] (.idle during) := by
  obtain ⟨z, hz, hz'⟩ := hr
  obtain ⟨l, hl, h⟩ := first_idle (M := M) V [q] during
  obtain ⟨y, hy, h1⟩ := one_like (M := M) (x := z) (some := others.filter (·.1.reads)) fun y hy h => List.mem_filter.2 ⟨hy, by rw [h]; exact hz'⟩
  have key : ∃ x ∈ M.few, ∀ r ∈ M.rules, r.about (.idle l) 1 = r.about (.idle x) 1 := by
    rcases hl with rfl | ⟨x, hx, rfl⟩
    · exact ⟨[], List.mem_cons_self, fun _ _ => rfl⟩
    · obtain ⟨y, hy, h1⟩ := one_like (M := M) (x := x) (some := others) fun _ hy _ => hy
      exact ⟨[y], List.mem_cons_of_mem _ (List.mem_map.2 ⟨y, hy, rfl⟩), h1⟩
  obtain ⟨x, hx, h2⟩ := key
  refine ⟨y, hy, x, hx, ?_⟩
  rw [← h (z :: l) (List.subset_cons_self _ _) (List.cons_subset.2 ⟨hz, by rcases hl with rfl | ⟨x, hx, rfl⟩ <;> simp_all⟩)]
  exact like_idle fun r hr => by rw [about_pair r y x, about_pair r z l, h1 r hr, h2 r hr]

theorem fine_append {V : Values} {q : ℕ} {k k' : Case} (h : Fine M V [q] k) (h' : Fine M V [q] k') (hk : k.size = 1) (hk' : k'.size = 1)
    {rules : List (Rule × List Happens)} : Fine M V [q] ⟨1, false, k.known ++ k'.known, k.does ++ k'.does, rules, .whole⟩ := by
  refine ⟨⟨.inl rfl, fun x hx => ?_⟩, fun d hd => ?_⟩
  · rcases List.mem_append.1 hx with hx | hx
    · exact h.1.2 x hx
    · exact h'.1.2 x hx
  · rcases List.mem_append.1 hd with hd | hd
    · have := h.2 d hd; rwa [hk] at this
    · have := h'.2 d hd; rwa [hk'] at this

theorem possible_of {V : Values} {S : List Site} (hA : M.Accepts V S) {s : Site} (hs : s ∈ S) {a : Ask} (ha : a ∈ s.asks) :
    ∀ r ∈ M.first V s.qubits a, r.possible a s.qubits.length = true := fun r hr =>
  List.all_eq_true.2 fun h hh => ((hA s hs).2 a ha).2 r hr h (List.mem_filter.1 hh).1 (List.mem_filter.1 hh).2

theorem idle_possible (r : Rule) (l l' : List (Gate × ℕ)) (w : ℕ) : r.possible (.idle l) w = r.possible (.idle l') w := by
  unfold Rule.possible
  congr 1

theorem one_size {a : Ask} {x : ℕ × Bool} {needed : Bool} {k : Case} (hk : k ∈ M.one a x needed) : k.size = x.1 := by
  obtain ⟨b, _, h⟩ := List.mem_filterMap.1 hk
  split at h
  · cases h
  · injection h with h; rw [← h]

/-- The rules that count at a place, each with those of its channels that do. -/
noncomputable def counting (M : Model) (V : Values) (s : Site) : List (Rule × List Happens) := s.asks.flatMap fun a => counted a (M.first V s.qubits a)

theorem counted_idle (l l' : List (Gate × ℕ)) (r : Option Rule) : counted (.idle l) r = counted (.idle l') r := by cases r <;> rfl

theorem halfOf_right {a : Ask} (r : Option Rule) : halfOf a r = .whole ∨ ∃ g, a = .op g (halfOf a r) := by
  unfold halfOf
  split_ifs
  · exact .inl rfl
  · cases a with
    | op g h => exact .inr ⟨g, rfl⟩
    | _ => exact .inl rfl

/-- **There are no other cases.** -/
theorem covered {V : Values} {resting : List ℕ} {c : List Line} (hA : M.Accepts V (sites resting c)) {s : Site} (hs : s ∈ sites resting c) :
    ∃ k ∈ M.cases, Fine M V s.qubits k ∧ M.choices V s = k.does.flatMap (·.choices (M.values V) s.qubits) ∧
      k.rules = M.counting V s ∧ (k.half = .whole ∨ ∃ g, s.asks = [.op g k.half]) := by
  have same : ∀ {a : Ask} {w : ℕ}, w = 1 → M.about a w = M.about a 1 := fun h => by rw [h]
  rcases sites_kinds resting c [] s hs with ⟨g, h, hh, ha⟩ | ⟨name, ha⟩ | ⟨q, during, hq, ha⟩
  · obtain ⟨x, hx, h1, h2, h3, h4, h5⟩ := M.size_mem s.qubits.length
    have h6 := ((hA s hs).2 (.op g h) (by simp [ha])).1 g h rfl
    obtain ⟨k, hk, h7, h8, h9, h10⟩ := one_mem (V := V) (needed := true) h1 (h2 _) (fun r => h3 r (.op g h)) h5 (fun _ => h6.2)
      (possible_of hA hs (by simp [ha]))
    refine ⟨k, ?_, h7, ?_, by unfold counting; rw [ha, List.flatMap_singleton, h9], ?_⟩
    · refine List.mem_append_left _ (List.mem_append_left _ (List.mem_cons_of_mem _ ?_))
      exact List.mem_flatMap.2 ⟨g, mem_gates g, List.mem_flatMap.2 ⟨x, List.mem_filter.2 ⟨hx, by rw [← h4]; exact h6.1⟩, List.mem_flatMap.2 ⟨h, hh, hk⟩⟩⟩
    · unfold choices; rw [ha, List.flatMap_singleton, answer_eq, h8]
    · rw [h10, ha]
      exact (halfOf_right (M.first V s.qubits (.op g h))).imp id fun ⟨g', h'⟩ => ⟨g', by rw [← h']⟩
  · cases h0 : M.first V s.qubits (.mark name) with
    | none =>
      refine ⟨_, List.mem_append_left _ (List.mem_append_left _ List.mem_cons_self), ⟨⟨.inr ⟨rfl, ?_⟩, by simp [Holds]⟩, by simp⟩, ?_, ?_, .inl rfl⟩
      · exact List.length_pos_iff.2 (hA s hs).1.1
      · unfold choices; rw [ha, List.flatMap_singleton, answer_eq, h0]; rfl
      · unfold counting; rw [ha, List.flatMap_singleton, h0]; rfl
    | some r =>
      obtain ⟨x, hx, h1, h2, h3, h4, h5⟩ := M.size_mem s.qubits.length
      have h0' := List.length_pos_iff.2 (hA s hs).1.1
      obtain ⟨k, hk, h7, h8, h9, h10⟩ := one_mem (V := V) (needed := false) h1 (h2 _) (fun r => h3 r (.mark name)) h5 (by simp)
        (possible_of hA hs (by simp [ha]))
      have hx' : 0 < x.1 := by
        have : 3 ≤ M.many := by
          unfold many
          have : ∀ l : List ℕ, 2 ≤ l.foldr max 2 := fun l => by induction l <;> simp_all
          exact Nat.succ_le_succ (this _)
        rcases h1 with h1 | ⟨h1, _⟩
        · omega
        · rcases List.mem_append.1 hx with hx | hx
          · obtain ⟨_, _, rfl⟩ := List.mem_map.1 hx; cases h1
          · obtain rfl := List.mem_singleton.1 hx; show 0 < M.many; omega
      refine ⟨k, List.mem_append_left _ (List.mem_append_right _ ?_), h7, ?_, by unfold counting; rw [ha, List.flatMap_singleton, h9], .inl ?_⟩
      · have h9 : r ∈ M.rules ∧ r.about (.mark name) s.qubits.length = true := by
          classical
          unfold first at h0
          exact ⟨List.mem_of_find?_eq_some h0, (of_decide_eq_true (List.find?_some (p := fun r => decide (M.Fits V s.qubits (.mark name) r)) h0)).1⟩
        refine List.mem_flatMap.2 ⟨name, List.mem_flatMap.2 ⟨r, h9.1, ?_⟩, List.mem_flatMap.2 ⟨x, List.mem_filter.2 ⟨hx, by simpa using hx'⟩, hk⟩⟩
        have h10 := h9.2
        unfold Rule.about at h10
        cases hr : r.spot <;> simp [hr] at h10
        simp [h10.2.1]
      · unfold choices; rw [ha, List.flatMap_singleton, answer_eq, h8]
      · rw [h10]; exact (halfOf_right _).elim id fun ⟨_, h⟩ => by cases h
  · have hw : s.qubits.length = 1 := by rw [hq]; rfl
    have wait : .wait ∈ s.asks → ∃ k ∈ M.one .wait (1, false) false, Fine M V s.qubits k ∧ k.does = doing .wait (M.first V s.qubits .wait) ∧
        k.rules = counted .wait (M.first V s.qubits .wait) ∧ k.half = halfOf .wait (M.first V s.qubits .wait) := fun h =>
      one_mem (.inl hw) (same hw) (fun r => by rw [hw]) (fun d _ _ => by rw [hw]) (by simp) (possible_of hA hs h)
    have idle : ∀ x, .idle during ∈ s.asks → M.first V s.qubits (.idle x) = M.first V s.qubits (.idle during) →
        ∃ k ∈ M.one (.idle x) (1, false) false, Fine M V s.qubits k ∧ k.does = doing (.idle during) (M.first V s.qubits (.idle during)) ∧
          k.rules = counted (.idle during) (M.first V s.qubits (.idle during)) ∧ k.half = halfOf (.idle x) (M.first V s.qubits (.idle during)) := fun x h h1 => by
      obtain ⟨k, h2, h3, h4, h5, h6⟩ := one_mem (V := V) (qs := s.qubits) (a := .idle x) (needed := false) (x := (1, false)) (.inl hw) (same hw)
        (fun r => by rw [hw]) (fun d _ _ => by rw [hw]) (by simp) fun r hr => by
          rw [idle_possible r x during]; exact possible_of hA hs h r (h1 ▸ hr)
      exact ⟨k, h2, h3, by rw [h4, h1]; cases M.first V s.qubits (.idle during) <;> rfl, by rw [h5, h1, counted_idle x during], by rw [h6, h1]⟩
    have half : ∀ {a : Ask} {r : Option Rule}, (∀ g h, a ≠ .op g h) → halfOf a r = .whole := fun h => (halfOf_right _).elim id fun ⟨_, h'⟩ => absurd h' (h _ _)
    rcases ha with ⟨ha, hr⟩ | ha | ⟨ha, hr⟩
    · obtain ⟨x, hx, h1⟩ := idle_calm (M := M) V q hr
      obtain ⟨k, hk, h2, h3, h4, h5⟩ := idle x (by simp [ha]) (by rw [hq]; exact h1)
      refine ⟨k, List.mem_append_right _ (List.mem_append_left _ (List.mem_append_left _ (List.mem_flatMap.2 ⟨x, hx, hk⟩))), h2, ?_,
        by unfold counting; rw [ha, List.flatMap_singleton, h4], .inl (h5.trans (half (by simp)))⟩
      unfold choices; rw [ha, List.flatMap_singleton, answer_eq, h3]
    · obtain ⟨k, hk, h2, h3, h4, h5⟩ := wait (by simp [ha])
      refine ⟨k, List.mem_append_right _ (List.mem_append_left _ (List.mem_append_right _ hk)), h2, ?_,
        by unfold counting; rw [ha, List.flatMap_singleton, h4], .inl (h5.trans (half (by simp)))⟩
      unfold choices; rw [ha, List.flatMap_singleton, answer_eq, h3]
    · obtain ⟨y, hy, x, hx, h1⟩ := idle_loud (M := M) V q hr
      obtain ⟨k, hk, h2, h3, h4, _⟩ := idle (y :: x) (by simp [ha]) (by rw [hq]; exact h1)
      obtain ⟨k', hk', h2', h3', h4', _⟩ := wait (by simp [ha])
      refine ⟨⟨1, false, k.known ++ k'.known, k.does ++ k'.does, k.rules ++ k'.rules, .whole⟩, List.mem_append_right _ (List.mem_append_right _ ?_), ?_, ?_,
        by unfold counting; rw [ha, List.flatMap_cons, List.flatMap_singleton, h4, h4'], .inl rfl⟩
      · exact List.mem_flatMap.2 ⟨y, hy, List.mem_flatMap.2 ⟨x, hx, List.mem_flatMap.2 ⟨k, hk, List.mem_map.2 ⟨k', hk', rfl⟩⟩⟩⟩
      · rw [hq] at h2 h2' ⊢
        exact fine_append h2 h2' (one_size hk) (one_size hk')
      · unfold choices
        rw [ha, List.flatMap_cons, List.flatMap_singleton, answer_eq, answer_eq, h3, h3', List.flatMap_append]
end Model

/-! ## One inequality for each case -/

/-- The numbers of a case. -/
structure Numbers where
  size : ℕ
  more : Bool
  known : Known
  hits : List Hit
deriving DecidableEq

def Case.numbers (k : Case) : Numbers := ⟨k.size, k.more, k.known, k.does.map (·.hit k.size)⟩

/-- All cases, where those with the same numbers are one. -/
def Model.numbered (M : Model) : List Numbers := (M.cases.map Case.numbers).eraseDups

namespace Numbers
variable (n : Numbers) (V : Values) (qs : List ℕ)

def At : Prop := Sized n.size n.more qs.length ∧ Holds V qs n.known

/-- The probability that something happens. -/
noncomputable def any : ℝ := 1 - (n.hits.map fun h => (1 - h.some.at (V.bind h.names qs)) ^ h.times qs.length).prod

/-- It is at most the sum of the numbers. -/
noncomputable def sum : ℝ := (n.hits.map fun h => (h.times qs.length : ℝ) * h.some.at (V.bind h.names qs)).sum

/-- The probability that something happens, and that nobody gets a report. -/
noncomputable def silent : ℝ := (n.hits.map fun h => (1 - h.loud.at (V.bind h.names qs)) ^ h.times qs.length).prod -
  (n.hits.map fun h => (1 - h.some.at (V.bind h.names qs)) ^ h.times qs.length).prod

/-- It is at most the sum of the numbers without a report. -/
noncomputable def silentSum : ℝ := (n.hits.map fun h => (h.times qs.length : ℝ) * (h.some.at (V.bind h.names qs) - h.loud.at (V.bind h.names qs))).sum
end Numbers

theorem put_tame {side : Side} {w : List Letter} {qs : List ℕ} {a : Act} (ha : a ∈ put side w qs) : a.isPauli ∧ ∀ q ∈ a.qubits, q ∈ qs := by
  obtain ⟨x, hx, rfl⟩ := List.mem_map.1 ha
  exact ⟨trivial, fun q hq => by rw [List.mem_singleton.1 hq]; exact (List.of_mem_zip (List.mem_filter.1 hx).1).2⟩

/-- No rule can do more than a Pauli error on the qubits of its place. -/
theorem Does.tame (d : Does) (V : Values) (qs : List ℕ) : ∀ c ∈ d.choices V qs, ∀ o ∈ c.outcomes, ∀ a ∈ o.1, a.isPauli ∧ ∀ q ∈ a.qubits, q ∈ qs := by
  obtain ⟨names, basis, side, channel⟩ := d
  unfold Does.choices
  generalize V.bind names qs = W
  have one : ∀ {q w a}, q ∈ qs → a ∈ put side w [q] → a.isPauli ∧ ∀ q ∈ a.qubits, q ∈ qs := fun hq ha =>
    ⟨(put_tame ha).1, fun p hp => by have := (put_tame ha).2 p hp; rw [List.mem_singleton] at this; exact this ▸ hq⟩
  intro c hc o ho a ha
  cases channel with
  | depolarize r =>
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hc
    obtain ⟨w, _, rfl⟩ := List.mem_map.1 ho
    exact one hq ha
  | depolarize₂ r =>
    obtain rfl := List.mem_singleton.1 hc
    obtain ⟨w, _, rfl⟩ := List.mem_map.1 ho
    exact put_tame ha
  | flip r =>
    obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hc
    obtain rfl := List.mem_singleton.1 ho
    obtain rfl := List.mem_singleton.1 ha
    exact ⟨trivial, fun p hp => by rw [List.mem_singleton.1 hp]; exact hq⟩
  | wrong r =>
    obtain rfl := List.mem_singleton.1 hc
    obtain rfl := List.mem_singleton.1 ho
    obtain rfl := List.mem_singleton.1 ha
    exact ⟨trivial, by simp [Act.qubits]⟩
  | uniform r =>
    obtain rfl := List.mem_singleton.1 hc
    rcases List.mem_append.1 ho with ho | ho <;> obtain ⟨w, _, rfl⟩ := List.mem_map.1 ho
    · exact put_tame ha
    · rcases List.mem_cons.1 ha with rfl | ha
      · exact ⟨trivial, by simp [Act.qubits]⟩
      · exact put_tame ha
  | choice parts others =>
    simp only [Channel.choices] at hc
    split_ifs at hc
    · obtain ⟨q, hq, rfl⟩ := List.mem_map.1 hc
      obtain ⟨w, _, rfl⟩ := List.mem_map.1 ho
      exact one hq ha
    · obtain rfl := List.mem_singleton.1 hc
      obtain ⟨w, _, rfl⟩ := List.mem_map.1 ho
      exact put_tame ha
  | erase r parts others =>
    obtain rfl := List.mem_singleton.1 hc
    rcases List.mem_append.1 ho with ho | ho <;> obtain ⟨w, _, rfl⟩ := List.mem_map.1 ho
    · rcases List.mem_append.1 ha with ha | ha
      · exact put_tame ha
      · obtain rfl := List.mem_singleton.1 ha
        exact ⟨trivial, by simp [Act.qubits]⟩
    · exact put_tame ha

theorem Does.hit_names (d : Does) (w : ℕ) : (d.hit w).names = d.names := by unfold Does.hit; cases d.channel <;> rfl

namespace Model
variable {M : Model}

theorem numbered_mem {k : Case} (hk : k ∈ M.cases) : k.numbers ∈ M.numbered := by
  unfold numbered
  rw [List.mem_eraseDups]
  exact List.mem_map.2 ⟨k, hk, rfl⟩

theorem prod_flatMap {α : Type*} (l : List α) (f : α → List ℝ) : (l.flatMap f).prod = (l.map fun x => (f x).prod).prod := by
  induction l with
  | nil => rfl
  | cons x l ih => simp [ih]

/-- What the numbers of a case say about its channels. -/
theorem numbers_right {V : Values} {qs : List ℕ} {k : Case} (h : Fine M V qs k) :
    k.numbers.At (M.values V) qs ∧
    ((∀ h ∈ k.numbers.hits, h.Valid ((M.values V).bind h.names qs)) → ∀ c ∈ k.does.flatMap (·.choices (M.values V) qs), c.Valid) ∧
    any (k.does.flatMap (·.choices (M.values V) qs)) = k.numbers.any (M.values V) qs := by
  have names : ∀ (d : Does) w, (d.hit w).names = d.names := fun d w => by unfold Does.hit; cases d.channel <;> rfl
  refine ⟨h.1, fun hv c hc => ?_, ?_⟩
  · obtain ⟨d, hd, hc⟩ := List.mem_flatMap.1 hc
    obtain ⟨⟨a, h1⟩, h2, h3⟩ := h.2 d hd
    refine (d.hit_right (M.values V) qs a h1 h2).1 ?_ c hc
    have := hv (d.hit k.size) (List.mem_map.2 ⟨d, hd, rfl⟩)
    rw [names] at this
    rw [h3]; exact this
  · unfold any Numbers.any Case.numbers
    congr 1
    rw [List.map_map, List.map_flatMap, prod_flatMap]
    refine congrArg List.prod (List.map_congr_left fun d hd => ?_)
    obtain ⟨⟨a, h1⟩, h2, h3⟩ := h.2 d hd
    have := (d.hit_right (M.values V) qs a h1 h2).2
    rw [show (d.choices (M.values V) qs).map (fun c => 1 - c.some) = ((d.choices (M.values V) qs).map Choice.some).map (1 - ·) by
      rw [List.map_map]; rfl, this, h3]
    simp [names]

/-- And what they say about reports. -/
theorem numbers_silent {V : Values} {qs : List ℕ} {k : Case} (h : Fine M V qs k) :
    silent (k.does.flatMap (·.choices (M.values V) qs)) = k.numbers.silent (M.values V) qs ∧
    ((k.does.flatMap (·.choices (M.values V) qs)).map fun c => c.some - c.loud).sum = k.numbers.silentSum (M.values V) qs := by
  have h1 : ∀ d ∈ k.does, (d.choices (M.values V) qs).map Choice.some =
      List.replicate ((d.hit k.size).times qs.length) ((d.hit k.size).some.at ((M.values V).bind (d.hit k.size).names qs)) := fun d hd => by
    obtain ⟨⟨a, h1⟩, h2, h3⟩ := h.2 d hd
    rw [(d.hit_right (M.values V) qs a h1 h2).2, h3, d.hit_names]
  have h2 : ∀ d ∈ k.does, (d.choices (M.values V) qs).map Choice.loud =
      List.replicate ((d.hit k.size).times qs.length) ((d.hit k.size).loud.at ((M.values V).bind (d.hit k.size).names qs)) := fun d hd => by
    obtain ⟨⟨a, h1⟩, h2, h3⟩ := h.2 d hd
    rw [d.loud_right (M.values V) qs a h1 h2, h3, d.hit_names]
  have prod : ∀ (f : Choice → ℝ) (g : Hit → Rate), (∀ d ∈ k.does, (d.choices (M.values V) qs).map f =
      List.replicate ((d.hit k.size).times qs.length) ((g (d.hit k.size)).at ((M.values V).bind (d.hit k.size).names qs))) →
      ((k.does.flatMap (·.choices (M.values V) qs)).map fun c => 1 - f c).prod =
        (k.numbers.hits.map fun h => (1 - (g h).at ((M.values V).bind h.names qs)) ^ h.times qs.length).prod := fun f g hf => by
    unfold Case.numbers
    rw [List.map_map, List.map_flatMap, prod_flatMap]
    refine congrArg List.prod (List.map_congr_left fun d hd => ?_)
    rw [show (d.choices (M.values V) qs).map (fun c => 1 - f c) = ((d.choices (M.values V) qs).map f).map (1 - ·) by rw [List.map_map]; rfl, hf d hd]
    simp
  refine ⟨by unfold silent Numbers.silent; rw [prod _ (·.loud) h2, prod _ (·.some) h1], ?_⟩
  unfold Numbers.silentSum Case.numbers
  rw [List.map_map, List.map_flatMap]
  generalize k.does = l at h1 h2
  induction l with
  | nil => rfl
  | cons d l ih =>
    rw [List.flatMap_cons, List.sum_append, List.map_cons, List.sum_cons, ih (fun d hd => h1 d (List.mem_cons_of_mem _ hd)) fun d hd => h2 d (List.mem_cons_of_mem _ hd)]
    congr 1
    have h3 : ((d.choices (M.values V) qs).map fun c => c.some - c.loud).sum = ((d.choices (M.values V) qs).map Choice.some).sum - ((d.choices (M.values V) qs).map Choice.loud).sum := by
      generalize d.choices (M.values V) qs = cs
      induction cs with
      | nil => simp
      | cons c cs ih => simp only [List.map_cons, List.sum_cons, ih]; ring
    rw [h3, h1 d List.mem_cons_self, h2 d List.mem_cons_self]
    simp only [List.sum_replicate, nsmul_eq_mul, Function.comp_apply]
    ring

theorem any_le_sum {V : Values} {qs : List ℕ} {n : Numbers} (h : ∀ h ∈ n.hits, h.Valid (V.bind h.names qs) ∧ 0 ≤ h.some.at (V.bind h.names qs) ∧
    h.some.at (V.bind h.names qs) ≤ 1) : n.any V qs ≤ n.sum V qs := by
  unfold Numbers.any Numbers.sum
  generalize n.hits = l at h
  suffices 0 ≤ (l.map fun h => (1 - h.some.at (V.bind h.names qs)) ^ h.times qs.length).prod ∧
      (l.map fun h => (1 - h.some.at (V.bind h.names qs)) ^ h.times qs.length).prod ≤ 1 ∧
      1 - (l.map fun h => (1 - h.some.at (V.bind h.names qs)) ^ h.times qs.length).prod ≤
        (l.map fun h => (h.times qs.length : ℝ) * h.some.at (V.bind h.names qs)).sum from this.2.2
  induction l with
  | nil => simp
  | cons h' l ih =>
    obtain ⟨h1, h2, h3⟩ := ih fun k hk => h k (List.mem_cons_of_mem _ hk)
    obtain ⟨_, h4, h5⟩ := h h' List.mem_cons_self
    simp only [List.map_cons, List.prod_cons, List.sum_cons]
    generalize h'.some.at (V.bind h'.names qs) = x at h4 h5 ⊢
    generalize h'.times qs.length = m
    have h6 : 0 ≤ (1 - x) ^ m := pow_nonneg (by linarith) m
    have h7 : (1 - x) ^ m ≤ 1 := pow_le_one₀ (by linarith) (by linarith)
    have h8 : 1 - m * x ≤ (1 - x) ^ m := by
      have := one_add_mul_le_pow (a := -x) (by linarith) m
      calc 1 - m * x = 1 + m * -x := by ring
        _ ≤ (1 + -x) ^ m := this
        _ = (1 - x) ^ m := by rw [← sub_eq_add_neg]
    exact ⟨mul_nonneg h6 h1, mul_le_one₀ h7 h1 h2, by nlinarith⟩

/-- **A model keeps its promises if each of its cases does.**  For `each ≤ e` and `unreported ≤ e`, the sum of the numbers of a case is enough. -/
theorem promised {cs : List Numbers} (hcs : M.numbered = cs)
    (valid : ∀ V, M.InRange V → ∀ n ∈ cs, ∀ qs, n.At (M.values V) qs → ∀ h ∈ n.hits, h.Valid ((M.values V).bind h.names qs))
    (each : ∀ e, .each e ∈ M.promises → ∀ V, M.InRange V → ∀ n ∈ cs, ∀ qs, n.At (M.values V) qs →
      (n.sum (M.values V) qs ≤ e.at (V.let_ "w" qs.length) ∧ ∀ h ∈ n.hits, h.some = h.sum ∧ 0 ≤ h.some.at ((M.values V).bind h.names qs)) ∨
      n.any (M.values V) qs ≤ e.at (V.let_ "w" qs.length))
    (unreported : ∀ e, .unreported e ∈ M.promises → ∀ V, M.InRange V → ∀ n ∈ cs, ∀ qs, n.At (M.values V) qs →
      n.silentSum (M.values V) qs ≤ e.at (V.let_ "w" qs.length) ∨ n.silent (M.values V) qs ≤ e.at (V.let_ "w" qs.length))
    (ideal : ∀ zero, .ideal zero ∈ M.promises → ∀ V, M.InRange V → (∀ x ∈ zero, V.number x = 0) → ∀ n ∈ cs, ∀ qs, n.At (M.values V) qs →
      n.any (M.values V) qs = 0)
    (total : ∀ e, .total e ∉ M.promises) : M.Promised := by
  intro V hV resting c hA
  have key : ∀ s ∈ sites resting c, ∃ n ∈ cs, n.At (M.values V) s.qubits ∧ (∀ c ∈ M.choices V s, c.Valid) ∧
      any (M.choices V s) = n.any (M.values V) s.qubits ∧ silent (M.choices V s) = n.silent (M.values V) s.qubits ∧
      ((M.choices V s).map fun c => c.some - c.loud).sum = n.silentSum (M.values V) s.qubits := fun s hs => by
    obtain ⟨k, hk, h1, h2, _⟩ := covered hA hs
    obtain ⟨h3, h4, h5⟩ := numbers_right h1
    have h6 := hcs ▸ numbered_mem hk
    rw [h2]
    exact ⟨_, h6, h3, h4 (valid V hV _ h6 _ h3), h5, numbers_silent h1⟩
  have hv : ∀ i : Fin (sites resting c).length, ∀ d ∈ M.choices V (sites resting c)[i], d.Valid := fun i =>
    (key _ (List.getElem_mem i.2)).choose_spec.2.2.1
  have tame : ∀ i : Fin (sites resting c).length, ∀ d ∈ M.choices V (sites resting c)[i], ∀ o ∈ d.outcomes, ∀ a ∈ o.1,
      a.isPauli ∧ ∀ q ∈ a.qubits, q ∈ (sites resting c)[i].qubits := fun i d hd => by
    obtain ⟨k, _, _, h2, _⟩ := covered hA (List.getElem_mem i.2)
    obtain ⟨x, _, hx⟩ := List.mem_flatMap.1 (h2 ▸ hd)
    exact x.tame _ _ d hx
  refine ⟨fun s hs => (key s hs).choose_spec.2.2.1, fun p hp => ?_⟩
  match p with
  | .range _ _ | .assumed _ => trivial
  | .independent => exact independent_of _
  | .local => exact local_of fun i d hd o ho a ha => (tame i d hd o ho a ha).2
  | .pauli => exact pauli_of fun i d hd o ho a ha => (tame i d hd o ho a ha).1
  | .total e => exact absurd hp (total e)
  | .each e =>
    refine (each_iff hv fun w => e.at (V.let_ "w" w)).2 fun i => ?_
    obtain ⟨n, hn, h1, _, h2, _⟩ := key _ (List.getElem_mem i.2)
    refine h2.trans_le ((each e hp V hV n hn _ h1).elim (fun h3 => ?_) id)
    refine (any_le_sum fun h hh => ?_).trans h3.1
    have h4 := valid V hV n hn _ h1 h hh
    exact ⟨h4, (h3.2 h hh).2, by rw [(h3.2 h hh).1]; exact h4.2.1⟩
  | .unreported e =>
    refine (unreported_iff hv fun w => e.at (V.let_ "w" w)).2 fun i => ?_
    obtain ⟨n, hn, h1, _, _, h2, h3⟩ := key _ (List.getElem_mem i.2)
    exact (unreported e hp V hV n hn _ h1).elim (fun h4 => (silent_le_sum (hv i)).trans (h3.trans_le h4)) h2.trans_le
  | .ideal zero =>
    intro h0
    refine (ideal_iff hv).2 fun i => ?_
    obtain ⟨n, hn, h1, _, h2, _⟩ := key _ (List.getElem_mem i.2)
    exact h2.trans (ideal zero hp V hV h0 n hn _ h1)

/-! ## Which rule fits, by computation -/
end Model

/-- The first rule that fits, if `f` can say which conditions are true.  The outer `none`: it cannot. -/
def pick (f : List String → Cond → Option Bool) (w : ℕ) (a : Ask) : List Rule → Option (Option Rule)
  | [] => some none
  | r :: rs => if r.about a w then match r.cond with
      | none => some (some r)
      | some c => match f r.qubits c with
        | some true => some (some r)
        | some false => pick f w a rs
        | none => none
    else pick f w a rs

theorem pick_right {M : Model} {V : Values} {f : List String → Cond → Option Bool} {qs : List ℕ}
    (hf : ∀ names c b, f names c = some b → (c.at ((M.values V).bind names qs) ↔ b = true)) {a : Ask} {o : Option Rule}
    (h : pick f qs.length a M.rules = some o) : M.first V qs a = o := by
  classical
  unfold Model.first
  generalize M.rules = rs at h
  induction rs with
  | nil => simp_all [pick]
  | cons r rs ih =>
    rw [pick] at h
    rw [List.find?_cons]
    split_ifs at h with h1
    · split at h
      · rename_i h2
        have : M.Fits V qs a r := ⟨h1, by simp [h2]⟩
        simp_all
      · rename_i c h2
        split at h
        · rename_i h3
          have : M.Fits V qs a r := ⟨h1, fun c' hc => by
            obtain rfl : c = c' := by simpa [h2] using hc
            exact (hf _ c _ h3).2 rfl⟩
          simp_all
        · rename_i h3
          have : ¬M.Fits V qs a r := fun H => by simpa using (hf _ c _ h3).1 (H.2 c (by simp [h2]))
          simp only [this, decide_false]
          exact ih h
        · cases h
    · have : ¬M.Fits V qs a r := fun H => h1 H.1
      simp only [this, decide_false]
      exact ih h

namespace Model
variable {M : Model}

/-- Is there a mark whose name rules have, and none for so many qubits? -/
def unknown (M : Model) (s : Site) : Bool := s.asks.any fun a => match a with
  | .mark x => M.rules.any (·.spot = .mark x) && !M.rules.any (·.about a s.qubits.length)
  | _ => false

theorem unknown_right {s : Site} (h : M.unknown s = false) : M.Knows s := fun name hname ⟨r, hr, hr'⟩ => by
  have h1 := List.any_eq_false.1 h _ hname
  by_contra h2
  refine h1 ?_
  simp only [Bool.and_eq_true, List.any_eq_true, decide_eq_true_eq, Bool.not_eq_true', List.any_eq_false]
  exact ⟨⟨r, hr, hr'⟩, fun r hr h3 => h2 ⟨r, hr, h3⟩⟩

/-! ## A circuit that shows that a promise is false -/

/-- What the rules say about a place. -/
noncomputable def asked (M : Model) (V : Values) (s : Site) : List Does := s.asks.flatMap fun a => doing a (M.first V s.qubits a)

/-- The numbers of a place. -/
noncomputable def found (M : Model) (V : Values) (s : Site) : Numbers := ⟨s.qubits.length, false, [], (M.asked V s).map (·.hit s.qubits.length)⟩

theorem about_first {V : Values} {qs : List ℕ} {a : Ask} {r : Rule} (h : M.first V qs a = some r) : r.about a qs.length = true := by
  classical
  unfold first at h
  exact (of_decide_eq_true (List.find?_some (p := fun r => decide (M.Fits V qs a r)) h)).1

theorem choices_asked (V : Values) (s : Site) : M.choices V s = (M.asked V s).flatMap (·.choices (M.values V) s.qubits) := by
  unfold choices asked
  rw [List.flatMap_assoc]
  exact congrArg (s.asks.flatMap ·) (funext fun a => answer_eq M V s.qubits a)

theorem asked_fine {V : Values} {S : List Site} (hA : M.Accepts V S) {s : Site} (hs : s ∈ S) : ∀ d ∈ M.asked V s,
    ∃ a, d.channel.possible a d.names s.qubits.length = true ∧ (d.names = [] ∨ d.names.length = s.qubits.length) := fun d hd => by
  obtain ⟨a, ha, hd⟩ := List.mem_flatMap.1 hd
  cases hr : M.first V s.qubits a with
  | none => rw [hr] at hd; simp [doing] at hd
  | some r =>
    rw [hr] at hd
    obtain ⟨h, hh, rfl⟩ := List.mem_map.1 (show d ∈ r.does a from hd)
    have h8 := about_first hr
    unfold Rule.about at h8
    exact ⟨a, List.all_eq_true.1 (possible_of hA hs ha r hr) h hh, by simpa using (Bool.and_eq_true _ _ |>.mp h8).1⟩

theorem any_found {V : Values} {S : List Site} (hA : M.Accepts V S) {s : Site} (hs : s ∈ S) :
    any (M.choices V s) = (M.found V s).any (M.values V) s.qubits := by
  rw [choices_asked]
  exact (numbers_right (k := ⟨s.qubits.length, false, [], M.asked V s, [], .whole⟩) ⟨⟨.inl rfl, by simp [Holds]⟩, fun d hd =>
    let ⟨a, h1, h2⟩ := asked_fine hA hs d hd; ⟨⟨a, h1⟩, h2, rfl⟩⟩).2.2

theorem silent_found {V : Values} {S : List Site} (hA : M.Accepts V S) {s : Site} (hs : s ∈ S) :
    silent (M.choices V s) = (M.found V s).silent (M.values V) s.qubits := by
  rw [choices_asked]
  exact (numbers_silent (k := ⟨s.qubits.length, false, [], M.asked V s, [], .whole⟩) ⟨⟨.inl rfl, by simp [Holds]⟩, fun d hd =>
    let ⟨a, h1, h2⟩ := asked_fine hA hs d hd; ⟨⟨a, h1⟩, h2, rfl⟩⟩).1

/-- **A place of one circuit where more happens than the text promises.** -/
theorem refuted (V : Values) (hV : M.InRange V) (resting : List ℕ) (c : List Line) (s : Site) (hs : s ∈ sites resting c)
    (hA : M.Accepts V (sites resting c)) (e : Rate) (he : .each e ∈ M.promises)
    (h : e.at (V.let_ "w" s.qubits.length) < (M.found V s).any (M.values V) s.qubits) : ¬M.Promised := fun hM => by
  obtain ⟨hv, hp⟩ := hM V hV resting c hA
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hs
  have h1 := (each_iff (cs := fun i => M.choices V (sites resting c)[i]) (fun i => hv _ (List.getElem_mem i.2)) fun w => e.at (V.let_ "w" w)).1
    (hp _ he) ⟨i, hi⟩
  exact absurd (h.trans_le ((any_found hA hs).symm.trans_le h1)) (lt_irrefl _)

end Model
end LogicalQ.Noise
