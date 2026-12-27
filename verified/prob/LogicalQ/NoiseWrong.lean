import LogicalQ.NoiseCases
import Mathlib.Data.Rat.Cast.Order
/-!
# An example that shows that a promise is wrong

An example is a circuit and exact values for all parameters.  `Model.wrong` computes with fractions whether something is wrong there, and
`Model.wrong_right` says: then the model does not keep its promises.  So Lean's kernel only has to compute.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb

/-! ## Exact numbers -/

/-- Values that are fractions.  A table has the same number everywhere, a set has all qubits or none, and `twin(q)` is `q + 1`.  The `roots` are those
that √ can need. -/
structure Exact where
  number : String → ℚ
  table : String → ℚ
  full : String → Bool
  roots : List ℚ
  qubit : String → ℕ

namespace Exact
variable (E : Exact)

/-- From lists, as they are written in a proof.  What is not there is 0 or empty. -/
def of (numbers tables : List (String × ℚ)) (full : List String) (roots : List ℚ) : Exact :=
  ⟨fun x => (numbers.lookup x).getD 0, fun x => (tables.lookup x).getD 0, fun x => full.contains x, roots, fun _ => 0⟩

noncomputable def values : Values :=
  ⟨fun x => E.number x, fun t _ => E.table t, fun s => if E.full s then Set.univ else ∅, fun _ q => q + 1, E.qubit⟩

def let_ (x : String) (r : ℚ) : Exact := { E with number := fun y => if y = x then r else E.number y }
def bind (names : List String) (qs : List ℕ) : Exact := { E with qubit := fun y => ((names.zip qs).lookup y).getD (E.qubit y) }

theorem values_let (x : String) (r : ℚ) : (E.let_ x r).values = E.values.let_ x r := by
  unfold let_ values Values.let_
  simp only [Values.mk.injEq, and_true]
  funext y
  split_ifs <;> rfl

theorem values_bind (names : List String) (qs : List ℕ) : (E.bind names qs).values = E.values.bind names qs := rfl
end Exact

def Qubit.exact (E : Exact) : Qubit → ℕ
  | name x => E.qubit x
  | num n => n
  | entry _ q => q.exact E + 1

/-- The number, if it is a fraction. -/
def Rate.exact (E : Exact) : Rate → Option ℚ
  | num n d => some (n / 10 ^ d)
  | name x => some (E.number x)
  | entry t _ => some (E.table t)
  | neg a => (a.exact E).map (-·)
  | add a b => (a.exact E).bind fun x => (b.exact E).map (x + ·)
  | sub a b => (a.exact E).bind fun x => (b.exact E).map (x - ·)
  | mul a b => (a.exact E).bind fun x => (b.exact E).map (x * ·)
  | div a b => (a.exact E).bind fun x => (b.exact E).map (x / ·)
  | pow a b => (a.exact E).bind fun x => (b.exact E).bind fun y => if y.den = 1 ∧ 0 ≤ y.num then some (x ^ y.num.toNat) else none
  | sqrt a => (a.exact E).bind fun x => E.roots.find? fun r => 0 ≤ r && r * r = x
  | exp a => (a.exact E).bind fun x => if x = 0 then some 1 else none
  | max a b => (a.exact E).bind fun x => (b.exact E).map (Max.max x ·)
  | min a b => (a.exact E).bind fun x => (b.exact E).map (Min.min x ·)
  | same a => a.exact E

def Cond.exact (E : Exact) : Cond → Option Bool
  | le a b => (a.exact E).bind fun x => (b.exact E).map fun y => decide (x ≤ y)
  | ge a b => (a.exact E).bind fun x => (b.exact E).map fun y => decide (x ≥ y)
  | eq a b => (a.exact E).bind fun x => (b.exact E).map fun y => decide (x = y)
  | ne a b => (a.exact E).bind fun x => (b.exact E).map fun y => decide (x ≠ y)
  | is a b => some (decide (a.exact E = b.exact E))
  | isnt a b => some (decide (a.exact E ≠ b.exact E))
  | mem _ s => some (E.full s)
  | out _ s => some (!E.full s)
  | not c => (c.exact E).map (!·)
  | and c d => (c.exact E).bind fun a => (d.exact E).map (a && ·)
  | or c d => (c.exact E).bind fun a => (d.exact E).map (a || ·)
  | same c => c.exact E

variable {E : Exact}

theorem Qubit.exact_right (q : Qubit) : q.at E.values = q.exact E := by
  induction q with
  | entry t q ih => rw [Qubit.at, ih]; rfl
  | _ => rfl

theorem Rate.exact_right (r : Rate) {x : ℚ} (h : r.exact E = some x) : r.at E.values = x := by
  induction r generalizing x with
  | num n d => simp only [exact, Option.some.injEq] at h; subst h; simp [Rate.at]
  | name y => simp only [exact, Option.some.injEq] at h; subst h; rfl
  | entry t _ => simp only [exact, Option.some.injEq] at h; subst h; rfl
  | neg a ih =>
    simp only [exact, Option.map_eq_some_iff] at h
    obtain ⟨y, h1, rfl⟩ := h
    simp [Rate.at, ih h1]
  | pow a b ih ih' =>
    simp only [exact, Option.bind_eq_some_iff] at h
    obtain ⟨y, h1, z, h2, h3⟩ := h
    split_ifs at h3 with h4
    simp only [Option.some.injEq] at h3
    subst h3
    rw [Rate.at, ih h1, ih' h2]
    have h5 : z = (z.num.toNat : ℚ) := by
      conv_lhs => rw [← Rat.num_div_den z, h4.1]
      have := Int.toNat_of_nonneg h4.2
      push_cast
      rw [div_one]
      exact_mod_cast this.symm
    rw [show ((z : ℚ) : ℝ) = (z.num.toNat : ℝ) by exact_mod_cast congrArg (fun q : ℚ => (q : ℝ)) h5, Real.rpow_natCast]
    push_cast; rfl
  | sqrt a ih =>
    simp only [exact, Option.bind_eq_some_iff] at h
    obtain ⟨y, h1, h2⟩ := h
    have h3 := List.find?_some h2
    simp only [Bool.and_eq_true, decide_eq_true_eq] at h3
    rw [Rate.at, ih h1, ← h3.2]
    push_cast
    exact Real.sqrt_mul_self (by exact_mod_cast h3.1)
  | exp a ih =>
    simp only [exact, Option.bind_eq_some_iff] at h
    obtain ⟨y, h1, h2⟩ := h
    split_ifs at h2 with h3
    simp only [Option.some.injEq] at h2
    subst h2
    rw [Rate.at, ih h1, h3]; simp
  | same a ih => exact ih h
  | add a b ih ih' | sub a b ih ih' | mul a b ih ih' | div a b ih ih' | max a b ih ih' | min a b ih ih' =>
    simp only [exact, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
    obtain ⟨y, h1, z, h2, rfl⟩ := h
    simp [Rate.at, ih h1, ih' h2]

theorem Cond.exact_right (c : Cond) {b : Bool} (h : c.exact E = some b) : c.at E.values ↔ b = true := by
  induction c generalizing b with
  | is x y => simp only [exact, Option.some.injEq] at h; subst h; simp [Cond.at, Qubit.exact_right]
  | isnt x y => simp only [exact, Option.some.injEq] at h; subst h; simp [Cond.at, Qubit.exact_right]
  | mem qs s => simp only [exact, Option.some.injEq] at h; subst h; cases hs : E.full s <;> simp [Cond.at, Exact.values, hs]
  | out qs s => simp only [exact, Option.some.injEq] at h; subst h; cases hs : E.full s <;> simp [Cond.at, Exact.values, hs]
  | not c ih =>
    simp only [exact, Option.map_eq_some_iff] at h
    obtain ⟨a, h1, rfl⟩ := h
    rw [Cond.at, ih h1]; simp
  | and c d ih ih' | or c d ih ih' =>
    simp only [exact, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
    obtain ⟨a, h1, a', h2, rfl⟩ := h
    rw [Cond.at, ih h1, ih' h2]; simp
  | same c ih => exact ih h
  | le x y | ge x y | eq x y | ne x y =>
    simp only [exact, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
    obtain ⟨a, h1, a', h2, rfl⟩ := h
    simp [Cond.at, Rate.exact_right x h1, Rate.exact_right y h2]

/-! ## What the rules say there -/

namespace Model
variable (M : Model)

/-- With the values of `let`. -/
def exact (E : Exact) : Option Exact := M.lets.foldlM (fun E x => (x.2.exact E).map (E.let_ x.1)) E

variable {M}

theorem exact_right {W : Exact} (h : M.exact E = some W) : M.values E.values = W.values := by
  unfold exact at h
  unfold values
  generalize M.lets = l at h
  induction l generalizing E with
  | nil => simp only [List.foldlM_nil, Option.pure_def, Option.some.injEq] at h; rw [h]; rfl
  | cons x l ih =>
    simp only [List.foldlM_cons, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h
    obtain ⟨_, ⟨r, h1, rfl⟩, h2⟩ := h
    rw [List.foldl_cons, x.2.exact_right h1, ← Exact.values_let]
    exact ih h2

/-- Are the values in the range of the text? -/
def inRange (M : Model) (E : Exact) : Bool :=
  M.numbers.all (fun x => 0 ≤ E.number x) && M.tables.all (fun x => 0 ≤ E.table x) && M.promises.all fun
    | .range a b => match a.exact { E with number := fun x => if x ∈ M.tables then E.table x else E.number x }, b.exact E with
      | some x, some y => x ≤ y
      | _, _ => false
    | _ => true

theorem inRange_right (h : M.inRange E = true) : M.InRange E.values := by
  unfold inRange at h
  simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h
  obtain ⟨⟨h1, h2⟩, h3⟩ := h
  refine ⟨fun x hx => by have := h1 x hx; simpa [Exact.values] using this, fun x hx _ => by have := h2 x hx; simpa [Exact.values] using this, fun p hp => ?_⟩
  have h4 := h3 p hp
  cases p with
  | range a b =>
    intro qs
    simp only at h4
    split at h4
    · rename_i x y hx hy
      have e : ({ E with number := fun x => if x ∈ M.tables then E.table x else E.number x } : Exact).values =
          { E.values with number := fun x => if x ∈ M.tables then E.values.table x qs else E.values.number x } := by
        unfold Exact.values
        simp only [Values.mk.injEq, and_true]
        funext y
        split_ifs <;> rfl
      rw [← e, a.exact_right hx, b.exact_right hy]
      exact_mod_cast of_decide_eq_true h4
    · cases h4
  | _ => trivial

/-- What the rule for one question does, if there is one, and if it can be there. -/
def askExact (M : Model) (W : Exact) (qs : List ℕ) (a : Ask) : Option (List Does) :=
  match pick (fun names c => c.exact (W.bind names qs)) qs.length a M.rules with
  | none => none
  | some none => match a with
    | .op .. => none
    | _ => some []
  | some (some r) => if r.possible a qs.length && (match a with | .op g _ => g.takes qs.length | _ => true) then some (r.does a) else none

/-- What happens at a place, if the model accepts it. -/
def siteExact (M : Model) (W : Exact) (s : Site) : Option (List Does) :=
  if s.qubits = [] || M.unknown s then none else (s.asks.mapM (M.askExact W s.qubits)).map List.flatten

theorem askExact_right {W : Exact} (hW : M.values E.values = W.values) {qs : List ℕ} {a : Ask} {ds : List Does} (h : M.askExact W qs a = some ds) :
    ((∀ g h, a = .op g h → g.takes qs.length ∧ (M.first E.values qs a).isSome) ∧
      ∀ r ∈ M.first E.values qs a, ∀ h ∈ r.happens, h.counts r.spot.names a → h.channel.possible a r.qubits qs.length) ∧
    doing a (M.first E.values qs a) = ds := by
  have key : ∀ o, pick (fun names c => c.exact (W.bind names qs)) qs.length a M.rules = some o → M.first E.values qs a = o := fun o ho =>
    pick_right (fun names c b hb => by rw [hW, ← Exact.values_bind]; exact c.exact_right hb) ho
  unfold askExact at h
  split at h
  · cases h
  · rename_i h1
    rw [key _ h1]
    split at h
    · cases h
    · rename_i hn
      simp only [Option.some.injEq] at h
      exact ⟨⟨fun g h hg => absurd hg (hn g h), by simp⟩, h⟩
  · rename_i r h1
    rw [key _ h1]
    split_ifs at h with h3
    simp only [Option.some.injEq] at h
    rw [Bool.and_eq_true] at h3
    refine ⟨⟨fun g h hg => by subst hg; exact ⟨h3.2, rfl⟩, fun r' hr b hb hc => ?_⟩, h⟩
    obtain rfl : r = r' := by simpa using hr
    exact List.all_eq_true.1 h3.1 b (List.mem_filter.2 ⟨hb, hc⟩)

theorem mapM_right {α β : Type*} {f : α → Option β} {l : List α} {y : List β} (h : l.mapM f = some y) : l.map f = y.map some := by
  induction l generalizing y with
  | nil => simp_all
  | cons a l ih =>
    simp only [List.mapM_cons, Option.pure_def, Option.bind_eq_bind, Option.bind_eq_some_iff, Option.some.injEq] at h
    obtain ⟨b, h1, z, h2, rfl⟩ := h
    simp [h1, ih h2]

theorem siteExact_right {W : Exact} (hW : M.values E.values = W.values) {s : Site} {ds : List Does} (h : M.siteExact W s = some ds) :
    M.Accepts E.values [s] ∧ M.asked E.values s = ds := by
  unfold siteExact at h
  split_ifs at h with h1
  simp only [Bool.or_eq_true, decide_eq_true_eq, not_or, Bool.not_eq_true] at h1
  simp only [Option.map_eq_some_iff] at h
  obtain ⟨x, h2, rfl⟩ := h
  have h3 := mapM_right h2
  have h4 : ∀ a ∈ s.asks, ∃ ds, M.askExact W s.qubits a = some ds := fun a ha => by
    have := List.mem_map_of_mem (f := M.askExact W s.qubits) ha
    rw [h3] at this
    obtain ⟨y, _, hy⟩ := List.mem_map.1 this
    exact ⟨y, hy.symm⟩
  constructor
  · intro t ht
    obtain rfl := List.mem_singleton.1 ht
    refine ⟨⟨h1.1, unknown_right h1.2⟩, fun a ha => ?_⟩
    obtain ⟨ds, hds⟩ := h4 a ha
    exact (askExact_right hW hds).1
  · unfold asked
    have : s.asks.map (fun a => some (doing a (M.first E.values s.qubits a))) = x.map some := by
      rw [← h3]
      refine List.map_congr_left fun a ha => ?_
      obtain ⟨ds, hds⟩ := h4 a ha
      rw [hds, (askExact_right hW hds).2]
    rw [show (fun a => some (doing a (M.first E.values s.qubits a))) = some ∘ fun a => doing a (M.first E.values s.qubits a) from rfl, ← List.map_map] at this
    rw [← List.map_injective_iff.2 (Option.some_injective _) this, List.flatMap_def]
end Model

/-! ## What is wrong -/

/-- A number is no probability. -/
def Hit.invalid (h : Hit) (E : Exact) : Bool :=
  h.rates.any (fun r => match r.exact E with | .some x => x < 0 | .none => false) ||
    match h.sum.exact E with | .some x => 1 < x || (h.most.1 / h.most.2 : ℚ) < x | .none => false

theorem Hit.invalid_right {h : Hit} (hi : h.invalid E = true) : ¬h.Valid E.values := fun hv => by
  unfold invalid at hi
  rcases (Bool.or_eq_true _ _).mp hi with hi | hi
  · obtain ⟨r, hr, h1⟩ := List.any_eq_true.1 hi
    split at h1
    · rename_i x hx
      have h2 := hv.1 r hr
      rw [r.exact_right hx] at h2
      have h1 := of_decide_eq_true h1
      have : (x : ℝ) < 0 := by exact_mod_cast h1
      linarith
    · cases h1
  · split at hi
    · rename_i x hx
      have h2 := hv.2
      rw [h.sum.exact_right hx] at h2
      rcases (Bool.or_eq_true _ _).mp hi with h3 | h3
      · have h3 : (1 : ℝ) < x := by exact_mod_cast of_decide_eq_true h3
        linarith [h2.1]
      · have h3 : ((h.most.1 / h.most.2 : ℚ) : ℝ) < x := by exact_mod_cast of_decide_eq_true h3
        push_cast at h3
        linarith [h2.2]
    · cases hi

/-- The probability that something happens. -/
def anyExact (W : Exact) (qs : List ℕ) (hs : List Hit) : Option ℚ :=
  (hs.mapM fun h : Hit => (h.some.exact (W.bind h.names qs)).map fun x => (1 - x) ^ h.times qs.length).map fun l => 1 - l.prod

/-- The probability that something happens, and that nobody gets a report. -/
def silentExact (W : Exact) (qs : List ℕ) (hs : List Hit) : Option ℚ :=
  (hs.mapM fun h : Hit => (h.loud.exact (W.bind h.names qs)).bind fun x => (h.some.exact (W.bind h.names qs)).map fun y =>
    ((1 - x) ^ h.times qs.length, (1 - y) ^ h.times qs.length)).map fun l => (l.map (·.1)).prod - (l.map (·.2)).prod

theorem silentExact_right {W : Exact} {qs : List ℕ} {hs : List Hit} {x : ℚ} (h : silentExact W qs hs = some x) (size : ℕ) (more : Bool) (known : Known) :
    (⟨size, more, known, hs⟩ : Numbers).silent W.values qs = x := by
  unfold silentExact at h
  simp only [Option.map_eq_some_iff] at h
  obtain ⟨l, h1, rfl⟩ := h
  have h2 := Model.mapM_right h1
  unfold Numbers.silent
  suffices (hs.map fun h => (1 - h.loud.at (W.values.bind h.names qs)) ^ h.times qs.length).prod = (((l.map (·.1)).prod : ℚ) : ℝ) ∧
      (hs.map fun h => (1 - h.some.at (W.values.bind h.names qs)) ^ h.times qs.length).prod = (((l.map (·.2)).prod : ℚ) : ℝ) by
    dsimp only; rw [this.1, this.2, Rat.cast_sub]
  clear h1
  induction hs generalizing l with
  | nil => cases l <;> simp_all
  | cons h hs ih =>
    cases l with
    | nil => simp at h2
    | cons y l =>
      simp only [List.map_cons, List.cons.injEq, Option.bind_eq_some_iff, Option.map_eq_some_iff] at h2
      obtain ⟨⟨u, h3, v, h4, rfl⟩, h5⟩ := h2
      obtain ⟨h6, h7⟩ := ih l h5
      constructor
      · rw [List.map_cons, List.prod_cons, h6, ← Exact.values_bind, h.loud.exact_right h3, List.map_cons, List.prod_cons]; push_cast; rfl
      · rw [List.map_cons, List.prod_cons, h7, ← Exact.values_bind, h.some.exact_right h4, List.map_cons, List.prod_cons]; push_cast; rfl

theorem anyExact_right {W : Exact} {qs : List ℕ} {hs : List Hit} {x : ℚ} (h : anyExact W qs hs = some x) (size : ℕ) (more : Bool) (known : Known) :
    (⟨size, more, known, hs⟩ : Numbers).any W.values qs = x := by
  unfold anyExact at h
  simp only [Option.map_eq_some_iff] at h
  obtain ⟨l, h1, rfl⟩ := h
  have h2 := Model.mapM_right h1
  unfold Numbers.any
  push_cast
  congr 1
  congr 1
  clear h1
  induction hs generalizing l with
  | nil => cases l <;> simp_all
  | cons h hs ih =>
    cases l with
    | nil => simp at h2
    | cons y l =>
      simp only [List.map_cons, List.cons.injEq, Option.map_eq_some_iff] at h2
      obtain ⟨⟨z, h3, rfl⟩, h4⟩ := h2
      rw [List.map_cons, List.map_cons, ih l h4, ← Exact.values_bind, h.some.exact_right h3]
      push_cast; rfl

namespace Model
variable {M : Model}

/-- Is something wrong at a place with these channels? -/
def bad (M : Model) (E W : Exact) (qs : List ℕ) (hs : List Hit) : Bool :=
  hs.any (fun h => h.invalid (W.bind h.names qs)) || (match anyExact W qs hs with
    | none => false
    | some x => M.promises.any fun
      | .each e => match e.exact (E.let_ "w" qs.length) with | some y => y < x | none => false
      | .ideal zero => zero.all (fun y => E.number y = 0) && x ≠ 0
      | _ => false) || match silentExact W qs hs with
    | none => false
    | some x => M.promises.any fun
      | .unreported e => match e.exact (E.let_ "w" qs.length) with | some y => y < x | none => false
      | _ => false

/-- **Does this example show that a promise is wrong?**  The values have to be in the range, and the model has to accept the circuit. -/
def wrong (M : Model) (E : Exact) (resting : List ℕ) (c : List Line) : Bool :=
  M.inRange E && match M.exact E with
    | none => false
    | some W => (sites resting c).all (fun s => (M.siteExact W s).isSome) && (sites resting c).any fun s => match M.siteExact W s with
      | none => false
      | some ds => M.bad E W s.qubits (ds.map (·.hit s.qubits.length))

/-- **Then the model does not keep its promises.** -/
theorem wrong_right {resting : List ℕ} {c : List Line} (h : M.wrong E resting c = true) : ¬M.Promised := fun hM => by
  unfold wrong at h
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
  obtain ⟨hv, hp⟩ := hM E.values hV resting c hA
  have hw := any_found hA hs
  have hr := silent_found hA hs
  have hv' : ∀ i : Fin (sites resting c).length, ∀ d ∈ M.choices E.values (sites resting c)[i], d.Valid := fun i => hv _ (List.getElem_mem i.2)
  unfold bad at h2
  rcases (Bool.or_eq_true _ _).mp h2 with h2 | h2
  rcases (Bool.or_eq_true _ _).mp h2 with h2 | h2
  · obtain ⟨h, hh, h3⟩ := List.any_eq_true.1 h2
    obtain ⟨d, hd, rfl⟩ := List.mem_map.1 hh
    have h4 := Hit.invalid_right h3
    rw [Exact.values_bind, ← hW] at h4
    subst hds
    obtain ⟨a, h5, h6⟩ := asked_fine hA hs d hd
    have h7 := d.hit_complete (M.values E.values) s.qubits a h5 h6 (hA s hs).1.1 fun c' hc => hv s hs c' (by
      rw [choices_asked]; exact List.mem_flatMap.2 ⟨d, hd, hc⟩)
    rw [show (d.hit s.qubits.length).names = d.names by unfold Does.hit; cases d.channel <;> rfl] at h4
    exact h4 h7
  · split at h2
    · cases h2
    rename_i x hx
    have h3 : any (M.choices E.values s) = x := by
      rw [hw, hW]; unfold found; rw [hds]; exact anyExact_right hx _ _ _
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hs
    obtain ⟨p, hp', h4⟩ := List.any_eq_true.1 h2
    have h5 := hp p hp'
    split at h4
    · rename_i e
      split at h4
      · rename_i y hy
        have h6 := (each_iff hv' fun w => e.at (E.values.let_ "w" w)).1 h5 ⟨i, hi⟩
        have h7 : (y : ℝ) < x := by exact_mod_cast of_decide_eq_true h4
        have h8 := e.exact_right hy
        rw [Exact.values_let] at h8
        push_cast at h8
        have h9 : any (M.choices E.values (sites resting c)[i]) ≤ e.at (E.values.let_ "w" ((sites resting c)[i].qubits.length : ℕ)) := h6
        rw [h3, h8] at h9
        linarith
      · cases h4
    · rename_i zero
      simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at h4
      have h6 := (ideal_iff hv').1 (h5 fun y hy => by show ((E.number y : ℚ) : ℝ) = 0; exact_mod_cast h4.1 y hy) ⟨i, hi⟩
      have h7 : any (M.choices E.values (sites resting c)[i]) = 0 := h6
      rw [h3] at h7
      exact h4.2 (by exact_mod_cast h7)
    · cases h4
  · split at h2
    · cases h2
    rename_i x hx
    have h3 : silent (M.choices E.values s) = x := by
      rw [hr, hW]; unfold found; rw [hds]; exact silentExact_right hx _ _ _
    obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem hs
    obtain ⟨p, hp', h4⟩ := List.any_eq_true.1 h2
    have h5 := hp p hp'
    split at h4
    · rename_i e
      split at h4
      · rename_i y hy
        have h7 : (y : ℝ) < x := by exact_mod_cast of_decide_eq_true h4
        have h8 := e.exact_right hy
        rw [Exact.values_let] at h8
        push_cast at h8
        have h9 : silent (M.choices E.values (sites resting c)[i]) ≤ e.at (E.values.let_ "w" ((sites resting c)[i].qubits.length : ℕ)) :=
          (unreported_iff hv' fun w => e.at (E.values.let_ "w" w)).1 h5 ⟨i, hi⟩
        rw [h3, h8] at h9
        linarith
      · cases h4
    · cases h4
end Model
end LogicalQ.Noise
