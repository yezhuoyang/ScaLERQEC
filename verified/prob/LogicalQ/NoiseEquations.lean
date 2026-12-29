import LogicalQ.NoiseProof
import LogicalQ.NoiseText
/-!
# Promises from both sides

`each ≤ p` is an upper bound: a model in which nothing ever happens keeps it.  `gate₂ = p` says more: at every gate on two qubits, something happens
with the probability `p`, not more and not less.

The first part has to be read.  It says what equations mean, for noise of every kind (`Noise.Equal`), and for a model (`Model.Equal`).  The second part
finds the rows of the table that an equation is about, and proves that one equation between real numbers for each of them is enough.  `Model.upper` names
the places without an equation, and people see them.  So this part and `Group.word` have to be read, too.  `loose_right` says that there are no others.

Equations do not say which error happens: `{Z : p}` and `depolarize(p)` are the same for them.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb

/-! ## What they mean -/

/-- `gate₂ = p`.  The left side says which places it is about, with the words that a rule has.  `idle and wait` has two parts.  The qubits can have names, as
in `gate₂(a, b) = g(a, b)`. -/
structure Equation where
  spots : List Spot
  qubits : List String := []
  rate : Rate
deriving DecidableEq

/-- Is it about a place on `w` qubits that asks for this?  The place has to ask for every part of the left side. -/
def Equation.about (e : Equation) (asks : List Ask) (w : ℕ) : Bool :=
  e.spots ≠ [] && e.spots.all fun spot => asks.any fun a => (Rule.mk spot e.qubits none []).about a w

/-- **What equations say about noise.**  At each place, the first one that is about it counts: something happens there with this probability.  An equation can
use `w`, the number of qubits of the place. -/
def Noise.Equal {S : List Site} (μ : Noise S) (V : Values) (es : List Equation) : Prop :=
  ∀ results i, ∀ e ∈ es.find? (·.about S[i].asks S[i].qubits.length),
    prob (μ results) {f | f i ≠ []} = e.rate.at ((V.let_ "w" S[i].qubits.length).bind e.qubits S[i].qubits)

/-- **What is proved about a model with equations**: they are true for all values in the range, for every circuit that the model accepts, and for every
choice of the qubits that have noise while they rest. -/
def Model.Equal (M : Model) (es : List Equation) : Prop := ∀ V, M.InRange V → ∀ resting circuit, M.Accepts V (sites resting circuit) →
  (M.noise V (sites resting circuit)).Equal V es

/-- What stands before the sign. -/
def Equation.left (e : Equation) : String := match e.spots with
  | [spot] => (Rule.mk spot e.qubits none []).left
  | spots => " and ".intercalate (spots.map fun spot => (Rule.mk spot [] none []).left) ++ given e.qubits

/-- An equation as people write it. -/
def Equation.text (e : Equation) : String := s!"{e.left} = {e.rate.text}"

/-! ## The rows that they are about -/

/-- The left sides, as rules that do nothing. -/
def Equation.rules (e : Equation) : List Rule := e.spots.map fun spot => ⟨spot, e.qubits, none, []⟩

/-- Not `idle during …`: an equation is about all qubits that rest. -/
def Equation.plain (e : Equation) : Bool := e.spots.all fun | .idle names => names = [] | _ => true

/-- Places that are alike for equations: what they ask, how many qubits there are, and which rules can count there. -/
structure Group where
  asks : List Ask
  size : ℕ × Bool
  rules : List (List (Rule × List Happens))

/-- Can there be a number of qubits for both? -/
def overlap (a b : ℕ × Bool) : Bool := match a.2, b.2 with
  | false, false => a.1 = b.1
  | true, false => a.1 ≤ b.1
  | false, true => b.1 ≤ a.1
  | true, true => true

theorem overlap_right {a b : ℕ × Bool} {w : ℕ} (ha : Sized a.1 a.2 w) (hb : Sized b.1 b.2 w) : overlap a b = true := by
  obtain ⟨a, x⟩ := a
  obtain ⟨b, y⟩ := b
  unfold Sized at ha hb
  cases x <;> cases y <;> simp [overlap] at * <;> omega

namespace Model
variable (M : Model)

/-- The rules that can count for a question. -/
def answers (a : Ask) (w : ℕ) (needed : Bool) : List (List (Rule × List Happens)) :=
  ((branches (M.about a w)).filter fun b => (!needed || b.2.isSome) && b.2.all (·.possible a w)).map fun b => counted a b.2

/-- The model, with the left sides of the equations as more rules.  Only the numbers of qubits that they name matter. -/
def joined (es : List Equation) : Model := { M with rules := M.rules ++ es.flatMap (·.rules) }

/-- The marks that the model or an equation names. -/
def marks (es : List Equation) : List String := (M.joined es).rules.filterMap fun r => match r.spot with | .mark x => some x | _ => none

/-- All of them.  A mark that nobody names is missing: nothing happens there. -/
def groups (es : List Equation) : List Group :=
  (gates.flatMap fun g => ((M.joined es).sizes.filter (g.takes ·.1)).flatMap fun x => g.halves.map fun h => ⟨[.op g h], x, M.answers (.op g h) x.1 true⟩) ++
  ((M.marks es).eraseDups.flatMap fun name => (M.joined es).sizes.map fun x => ⟨[.mark name], x, M.answers (.mark name) x.1 false⟩) ++
  [⟨[.idle []], (1, false), M.calm.flatMap fun x => M.answers (.idle x) 1 false⟩, ⟨[.wait], (1, false), M.answers .wait 1 false⟩,
    ⟨[.idle [], .wait], (1, false), (M.beside (others.filter (·.1.reads))).flatMap fun y => M.few.flatMap fun x =>
      (M.answers (.idle (y :: x)) 1 false).flatMap fun a => (M.answers .wait 1 false).map (a ++ ·)⟩]

/-- The numbers of all rows with an equation, and what the equation says. -/
def needed (es : List Equation) : List Short := ((M.groups es).flatMap fun g => match es.find? (·.about g.asks g.size.1) with
  | none => []
  | some e => (M.table.filter fun r => overlap (r.size, r.more) g.size && g.rules.contains r.rules).map fun r =>
      ⟨r.size, r.more, e.qubits, r.hits, e.rate⟩).eraseDups

variable {M}

theorem answers_mem (V : Values) (qs : List ℕ) (a : Ask) {w : ℕ} {needed : Bool} (hw : M.about a qs.length = M.about a w)
    (h : needed = true → (M.first V qs a).isSome) (hp : ∀ r ∈ M.first V qs a, r.possible a w = true) :
    counted a (M.first V qs a) ∈ M.answers a w needed := by
  obtain ⟨b, hb, _, h1⟩ := M.first_eq V qs a
  refine List.mem_map.2 ⟨b, List.mem_filter.2 ⟨hw ▸ hb, ?_⟩, by rw [h1]⟩
  rw [h1, Bool.and_eq_true]
  refine ⟨by cases needed <;> simp_all, ?_⟩
  cases hf : M.first V qs a with
  | none => rfl
  | some r => exact hp r hf

theorem about_same {e : Equation} {asks asks' : List Ask} {w w' : ℕ} (h : ∀ spot ∈ e.spots,
    (asks.any fun a => (Rule.mk spot e.qubits none []).about a w) = asks'.any fun a => (Rule.mk spot e.qubits none []).about a w') :
    e.about asks w = e.about asks' w' := by
  unfold Equation.about
  congr 1
  rw [Bool.eq_iff_iff, List.all_eq_true, List.all_eq_true]
  exact forall₂_congr fun spot hs => by rw [h spot hs]

/-- For rules and for equations, numbers of qubits are alike from some number on. -/
theorem size_both (es : List Equation) (w : ℕ) : ∃ x ∈ (M.joined es).sizes, Sized x.1 x.2 w ∧ (∀ a, M.about a w = M.about a x.1) ∧
    (∀ g : Gate, g.takes w = g.takes x.1) ∧ (∀ e ∈ es, ∀ asks, e.about asks w = e.about asks x.1) ∧ ∀ r : Rule, ∀ a, r.possible a w = r.possible a x.1 := by
  obtain ⟨x, hx, h1, h2, h5, h3, _⟩ := (M.joined es).size_mem w
  have same : ∀ r ∈ M.rules ++ es.flatMap (·.rules), ∀ a, r.about a w = r.about a x.1 := fun r hr a => by
    have := h2 a
    unfold about at this
    have h4 : r ∈ (M.joined es).rules.filter (·.about a w) ↔ r ∈ (M.joined es).rules.filter (·.about a x.1) := by rw [this]
    rw [List.mem_filter, List.mem_filter] at h4
    have hr' : r ∈ (M.joined es).rules := hr
    simp only [hr', true_and] at h4
    exact Bool.eq_iff_iff.2 h4
  refine ⟨x, hx, h1, fun a => List.filter_congr fun r hr => same r (List.mem_append_left _ hr) a, h3, fun e he asks => ?_, h5⟩
  refine about_same fun spot hs => ?_
  congr 1
  funext a
  exact same _ (List.mem_append_right _ (List.mem_flatMap.2 ⟨e, he, List.mem_map.2 ⟨spot, hs, rfl⟩⟩)) a

theorem about_rest {e : Equation} (h : e.plain = true) (during : List (Gate × ℕ)) (more : List Ask) (w : ℕ) :
    e.about (.idle during :: more) w = e.about (.idle [] :: more) w := by
  refine about_same fun spot hs => ?_
  have h1 := List.all_eq_true.1 h spot hs
  simp only [List.any_cons]
  congr 1
  cases spot with
  | idle names => simp only [decide_eq_true_eq] at h1; subst h1; simp [Rule.about]
  | _ => rfl

/-- What a place asks, without the operations of the others. -/
def Ask.plain : Ask → Ask
  | .idle _ => .idle []
  | a => a

/-- **There are no other groups** for a place with an equation or with a rule. -/
theorem grouped {es : List Equation} (hp : es.all (·.plain) = true) {V : Values} {resting : List ℕ} {c : List Line} (hA : M.Accepts V (sites resting c))
    {s : Site} (hs : s ∈ sites resting c) (he : (∃ e, es.find? (·.about s.asks s.qubits.length) = some e) ∨ M.counting V s ≠ []) :
    ∃ g ∈ M.groups es, Sized g.size.1 g.size.2 s.qubits.length ∧ M.counting V s ∈ g.rules ∧ g.asks = s.asks.map Ask.plain ∧
      es.find? (·.about g.asks g.size.1) = es.find? (·.about s.asks s.qubits.length) := by
  obtain ⟨x, hx, h1, h2, h3, h4, h7⟩ := size_both (M := M) es s.qubits.length
  have can : ∀ a ∈ s.asks, ∀ r ∈ M.first V s.qubits a, r.possible a s.qubits.length = true := fun a ha => possible_of hA hs ha
  have same : ∀ asks, es.find? (·.about asks s.qubits.length) = es.find? (·.about asks x.1) := fun asks => find_same fun e he => h4 e he asks
  rcases sites_kinds resting c [] s hs with ⟨g, h, hh, ha⟩ | ⟨name, ha⟩ | ⟨q, during, hq, ha⟩
  · have h6 := ((hA s hs).2 (.op g h) (by simp [ha])).1 g h rfl
    refine ⟨⟨[.op g h], x, M.answers (.op g h) x.1 true⟩, ?_, h1, ?_, by rw [ha]; rfl, by rw [← same, ← ha]⟩
    · refine List.mem_append_left _ (List.mem_append_left _ (List.mem_flatMap.2 ⟨g, mem_gates g, List.mem_flatMap.2 ⟨x, ?_, List.mem_map.2 ⟨h, hh, rfl⟩⟩⟩))
      exact List.mem_filter.2 ⟨hx, by rw [← h3]; exact h6.1⟩
    · unfold counting
      rw [ha, List.flatMap_singleton]
      exact answers_mem V _ _ (h2 _) (fun _ => h6.2) fun r hr => by rw [← h7]; exact can _ (by simp [ha]) r hr
  · have named : ∀ r ∈ (M.joined es).rules, ∀ w, r.about (.mark name) w → name ∈ M.marks es := fun r hr w h => by
      refine List.mem_filterMap.2 ⟨r, hr, ?_⟩
      obtain ⟨spot, qubits, cond, happens⟩ := r
      cases spot <;> simp [Rule.about] at h
      simp [h.2.1]
    have hn : name ∈ M.marks es := by
      rcases he with ⟨e, he⟩ | he
      · have h5 := List.find?_some he
        have h6 := List.mem_of_find?_eq_some he
        rw [ha] at h5
        unfold Equation.about at h5
        rw [Bool.and_eq_true, List.all_eq_true] at h5
        obtain ⟨spot, hs⟩ := List.exists_mem_of_ne_nil _ (of_decide_eq_true h5.1)
        have h7 := h5.2 spot hs
        rw [List.any_cons, List.any_nil, Bool.or_false] at h7
        exact named ⟨spot, e.qubits, none, []⟩ (List.mem_append_right _ (List.mem_flatMap.2 ⟨e, h6, List.mem_map.2 ⟨spot, hs, rfl⟩⟩)) _ h7
      · unfold counting at he
        rw [ha, List.flatMap_singleton] at he
        cases hf : M.first V s.qubits (.mark name) with
        | none => rw [hf] at he; exact absurd rfl he
        | some r =>
          unfold first at hf
          have h5 : M.Fits V s.qubits (.mark name) r := by simpa using List.find?_some hf
          exact named r (List.mem_append_left _ (List.mem_of_find?_eq_some hf)) _ h5.1
    refine ⟨⟨[.mark name], x, M.answers (.mark name) x.1 false⟩, ?_, h1, ?_, by rw [ha]; rfl, by rw [← same, ← ha]⟩
    · exact List.mem_append_left _ (List.mem_append_right _ (List.mem_flatMap.2 ⟨name, List.mem_eraseDups.2 hn, List.mem_map.2 ⟨x, hx, rfl⟩⟩))
    · unfold counting
      rw [ha, List.flatMap_singleton]
      exact answers_mem V _ _ (h2 _) (by simp) fun r hr => by rw [← h7]; exact can _ (by simp [ha]) r hr
  · have hw : s.qubits.length = 1 := by rw [hq]; rfl
    have w1 : ∀ a, M.about a s.qubits.length = M.about a 1 := fun a => by rw [hw]
    have wait : .wait ∈ s.asks → counted .wait (M.first V s.qubits .wait) ∈ M.answers .wait 1 false := fun h =>
      answers_mem V _ _ (w1 _) (by simp) fun r hr => by rw [← hw]; exact can _ h r hr
    have idle : ∀ x, .idle during ∈ s.asks → M.first V [q] (.idle x) = M.first V [q] (.idle during) →
        counted (.idle during) (M.first V s.qubits (.idle during)) ∈ M.answers (.idle x) 1 false := fun x h h' => by
      have h8 := can _ h
      rw [hq, ← h'] at h8
      rw [counted_idle during x, hq, ← h']
      exact answers_mem V [q] _ rfl (by simp) fun r hr => by rw [idle_possible r x during]; exact h8 r hr
    have like : ∀ more, es.find? (·.about (.idle during :: more) s.qubits.length) = es.find? (·.about (.idle [] :: more) 1) := fun more => by
      rw [hw]; exact find_same fun e he => about_rest (List.all_eq_true.1 hp e he) during more 1
    rcases ha with ⟨ha, hr⟩ | ha | ⟨ha, hr⟩
    · obtain ⟨x, hx, h⟩ := idle_calm (M := M) V q hr
      refine ⟨_, List.mem_append_right _ (.head _), .inl hw, ?_, by rw [ha]; rfl, by rw [ha, like]⟩
      · unfold counting
        rw [ha, List.flatMap_singleton]
        exact List.mem_flatMap.2 ⟨x, hx, idle x (by simp [ha]) h⟩
    · refine ⟨_, List.mem_append_right _ (.tail _ (.head _)), .inl hw, ?_, by rw [ha]; rfl, by rw [ha, hw]⟩
      · unfold counting
        rw [ha, List.flatMap_singleton]
        exact wait (by simp [ha])
    · obtain ⟨y, hy, x, hx, h⟩ := idle_loud (M := M) V q hr
      refine ⟨_, List.mem_append_right _ (.tail _ (.tail _ (.head _))), .inl hw, ?_, by rw [ha]; rfl, by rw [ha, like]⟩
      · unfold counting
        rw [ha, List.flatMap_cons, List.flatMap_singleton]
        have both : counted (.idle during) (M.first V s.qubits (.idle during)) ++ counted .wait (M.first V s.qubits .wait) ∈
            (M.answers (.idle (y :: x)) 1 false).flatMap fun a => (M.answers .wait 1 false).map (a ++ ·) :=
          List.mem_flatMap.2 ⟨counted (.idle during) (M.first V s.qubits (.idle during)), idle (y :: x) (by simp [ha]) h, List.mem_map.2
            ⟨counted .wait (M.first V s.qubits .wait), wait (by simp [ha]), rfl⟩⟩
        dsimp only
        refine List.mem_flatMap.2 ⟨y, hy, ?_⟩
        exact List.mem_flatMap.2 ⟨x, hx, both⟩

/-- **One equation for each of these rows is enough.** -/
theorem equal_right {es : List Equation} {l : List Short} (hT : M.TableRight) (hl : (es.all (·.plain), M.needed es) = (true, l))
    (h : ∀ V, M.InRange V → ∀ s ∈ l, ∀ qs : List ℕ, Sized s.size s.more qs.length →
      1 - (s.hits.map fun h => (1 - h.some.at ((M.values V).bind h.names qs)) ^ h.times qs.length).prod =
        s.form.at ((V.let_ "w" qs.length).bind s.names qs)) : M.Equal es := by
  intro V hV resting c hA results i e he
  obtain ⟨hp, hl⟩ := Prod.mk.inj hl
  obtain ⟨r, hr, ⟨h1, h2, _⟩, h3⟩ := hT V hV resting c hA i
  obtain ⟨g, hg, h4, h5, _, h6⟩ := grouped hp hA (List.getElem_mem i.2) (.inl ⟨e, Option.mem_def.1 he⟩)
  refine (h3 results).trans (h V hV ⟨r.size, r.more, e.qubits, r.hits, e.rate⟩ (hl ▸ List.mem_eraseDups.2 (List.mem_flatMap.2 ⟨g, hg, ?_⟩)) _ h2)
  rw [h6.trans (Option.mem_def.1 he)]
  refine List.mem_map.2 ⟨r, List.mem_filter.2 ⟨hr, ?_⟩, rfl⟩
  rw [Bool.and_eq_true, List.contains_iff_mem]
  exact ⟨overlap_right h2 h4, h1 ▸ h5⟩

/-! ## The places without an equation -/

variable (M)

/-- The groups in which rules count, and that no equation is about. -/
def loose (es : List Equation) : List Group := (M.groups es).filter fun g => (es.find? (·.about g.asks g.size.1)).isNone && g.rules.any (· ≠ [])

variable {M}

/-- **There are no others**: at every other place of a circuit that the model accepts, an equation says how much happens, or the model has no rule for it, and
nothing happens. -/
theorem loose_right {es : List Equation} (hp : es.all (·.plain) = true) {V : Values} {resting : List ℕ} {c : List Line} (hA : M.Accepts V (sites resting c))
    {s : Site} (hs : s ∈ sites resting c) : (∃ e, es.find? (·.about s.asks s.qubits.length) = some e) ∨ M.counting V s = [] ∨
      ∃ g ∈ M.loose es, Sized g.size.1 g.size.2 s.qubits.length ∧ g.asks = s.asks.map Ask.plain := by
  by_cases h1 : ∃ e, es.find? (·.about s.asks s.qubits.length) = some e
  · exact .inl h1
  by_cases h2 : M.counting V s = []
  · exact .inr (.inl h2)
  obtain ⟨g, hg, h3, h4, h5, h6⟩ := grouped hp hA hs (.inr h2)
  refine .inr (.inr ⟨g, List.mem_filter.2 ⟨hg, ?_⟩, h3, h5⟩)
  rw [Bool.and_eq_true, h6, Option.isNone_iff_eq_none, List.any_eq_true]
  exact ⟨by rw [Option.eq_none_iff_forall_ne_some]; exact fun e he => h1 ⟨e, he⟩, _, h4, by simp [h2]⟩

end Model

/-- What people call these places. -/
def Group.word (g : Group) : String := match g.asks with
  | [.op gate half] => ((called gate half g.size.1).findSome? fun | .all k => some k.text | _ => none).getD gate.text
  | [.mark x] => s!"at {x}"
  | [.idle _] => "idle"
  | [.wait] => "wait"
  | _ => "idle and wait"

/-- `Model.loose` in words: the places for which there is only an upper bound.  `all other gate₂` are those without an equation, if some have one.  A qubit
of the kind `idle and wait` is also one of the kinds `idle` and `wait`. -/
def Model.upper (M : Model) (es : List Equation) : List String :=
  let every := ((M.groups es).filter (·.rules.any (· ≠ []))).map (·.word)
  let some := (M.loose es).map (·.word)
  let both := "idle and wait"
  every.eraseDups.filterMap fun w =>
    let rests := w = "idle" || w = "wait"
    if w ∉ some || (w = both && ("idle" ∈ some || "wait" ∈ some)) then none
    else if some.count w ≠ every.count w || (rests && both ∈ every && both ∉ some) then .some s!"all other {w}"
    else .some w

namespace Model
variable {M : Model}

/-! ## Wrong equations -/

/-- What an equation says about a place, and what the probability is.  Nothing if no equation is about it. -/
def compared (es : List Equation) (E W : Exact) (s : Site) (hs : List Hit) : Option (Equation × ℚ × ℚ) :=
  (es.find? (·.about s.asks s.qubits.length)).bind fun e => (anyExact W s.qubits hs).bind fun x =>
    (e.rate.exact ((E.let_ "w" s.qubits.length).bind e.qubits s.qubits)).map fun y => (e, x, y)

/-- **Does this example show that an equation is wrong?**  The values have to be in the range, and the model has to accept the circuit. -/
def unequal (M : Model) (es : List Equation) (E : Exact) (resting : List ℕ) (c : List Line) : Bool :=
  M.inRange E && match M.exact E with
    | none => false
    | some W => (sites resting c).all (fun s => (M.siteExact W s).isSome) && (sites resting c).any fun s => match M.siteExact W s with
      | none => false
      | some ds => match compared es E W s (ds.map (·.hit s.qubits.length)) with
        | none => false
        | some (_, x, y) => x ≠ y

/-- The equations that are wrong in this example: each with the probability, and with what it says. -/
def differences (M : Model) (es : List Equation) (E : Exact) (resting : List ℕ) (c : List Line) : List (String × ℚ × ℚ) := match M.exact E with
  | none => []
  | some W => (sites resting c).filterMap fun s => (M.siteExact W s).bind fun ds => (compared es E W s (ds.map (·.hit s.qubits.length))).bind fun (e, x, y) =>
      if x ≠ y then some (e.text, x, y) else none

/-- **Then the model does not keep all of its promises**: numbers are no probabilities, or an equation is wrong. -/
theorem unequal_right {es : List Equation} {E : Exact} {resting : List ℕ} {c : List Line} (h : M.unequal es E resting c = true) :
    ¬(M.Promised ∧ M.Equal es) := fun ⟨hM, hE⟩ => by
  unfold unequal at h
  rw [Bool.and_eq_true] at h
  obtain ⟨h0, h⟩ := h
  split at h
  · cases h
  rename_i W hW
  have hW := exact_right hW
  rw [Bool.and_eq_true, List.all_eq_true, List.any_eq_true] at h
  obtain ⟨h1, s, hs, h2⟩ := h
  have hV := inRange_right h0
  have hA : M.Accepts E.values (sites resting c) := fun t ht => by
    obtain ⟨ds, hds⟩ := Option.isSome_iff_exists.1 (h1 t ht)
    exact (siteExact_right hW hds).1 t (List.mem_singleton.2 rfl)
  split at h2
  · cases h2
  rename_i ds hds
  obtain ⟨_, hds⟩ := siteExact_right hW hds
  split at h2
  · cases h2
  rename_i e x y hb
  unfold compared at hb
  simp only [Option.bind_eq_some_iff, Option.map_eq_some_iff, Prod.mk.injEq] at hb
  obtain ⟨e', he, x', hx, y', hy, rfl, rfl, rfl⟩ := hb
  have h3 : any (M.choices E.values s) = x' := by
    rw [any_found hA hs, hW]; unfold found; rw [hds]; exact anyExact_right hx _ _ _
  have hv := (hM E.values hV resting c hA).1
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hs
  have h4 := (prob_any (cs := fun i => M.choices E.values (sites resting c)[i]) (fun i => hv _ (List.getElem_mem i.2)) ⟨i, hi⟩).symm.trans
    (hE E.values hV resting c hA [] ⟨i, hi⟩ e' (Option.mem_def.2 he))
  have h5 := e'.rate.exact_right hy
  rw [Exact.values_bind, Exact.values_let] at h5
  push_cast at h5
  have h6 : (x' : ℝ) = y' := h3.symm.trans (h4.trans h5)
  exact of_decide_eq_true h2 (by exact_mod_cast h6)
end Model

/-! ## The proof -/

open Lean Elab Tactic Meta

/-- The rows with an equation, computed by Lean's evaluator.  The kernel computes them again. -/
elab "numbered_equations" : tactic => do
  let goal ← getMainGoal
  let type ← instantiateMVars (← goal.getType)
  let (M, es) := (type.getArg! 0, type.getArg! 1)
  let found ← unsafe evalExpr (List Short) (← mkAppM ``List #[mkConst ``Short]) (mkApp2 (mkConst ``Model.needed) M es)
  replaceMainGoal (← goal.apply (← mkAppOptM ``Model.equal_right #[some M, some es, some (toExpr found)]))

/-- The equation of one row. -/
macro "same_rate" M:ident : tactic => `(tactic| first
  | ((case_simp $M) <;> first | ring1 | (field_simp; ring1) | (field_simp; done) | (rates; done))
  | (case_simp $M; done))

/-- The same if the qubits have names: each name in the rule and in the equation becomes its qubit. -/
macro "named_rate" M:ident : tactic => `(tactic|
  (noise_simp $M; try simp only [String.reduceBEq, beq_self_eq_true]; try simp only [*]; try noise_simp $M) <;>
    first | ring1 | (field_simp; ring1) | (field_simp; done) | (rates; done))

/-- `prove_equal model promised` proves `model.Equal equations`, with one equation between real numbers for each row.  The names of the qubits do not matter:
`measure(b) = m(b)` is true for the rule `measure(a) ↦ flip_result(m(a))`.  If the names differ, the qubits get names here, at most eight. -/
macro "prove_equal" M:ident P:ident : tactic => `(tactic|
  (numbered_equations
   · exact Model.table_right $P
   · decide +kernel
   · intro V hV
     obtain ⟨h₁, h₂, h₃⟩ := hV
     noise_simp $M at h₁ h₂ h₃
     try casesm* _ ∧ _
     repeat' first | exact List.forall_mem_nil _ | refine List.forall_mem_cons.2 ⟨?_, ?_⟩
     all_goals
       intro qs hw
       try noise_simp $M at hw
       first
         | same_rate $M
         | (rcases qs with _ | ⟨a, _ | ⟨b, _ | ⟨c, _ | ⟨d, _ | ⟨e, _ | ⟨f, _ | ⟨g, _ | ⟨h, l⟩⟩⟩⟩⟩⟩⟩⟩ <;> first
             | (exfalso; simp only [List.length_cons, List.length_nil] at hw; omega)
             | named_rate $M)))

end LogicalQ.Noise
