import LogicalQ.NoiseCases
/-!
# The table of a model

`Model.table` has one row for each kind of place: which rules count there, and with what probability something happens.  `Model.table_right` says
that every place of every circuit is in one of the rows, with exactly this probability.  `NoiseText.lean` prints the table.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb

/-- Places that are alike: these rules count there (two for a qubit that rests while others are measured), each with these of its channels, and there
are `size` qubits, or `more`. -/
structure Row where
  rules : List (Rule × List Happens)
  half : Half := .whole
  size : ℕ
  more : Bool := false
deriving DecidableEq

namespace Row
variable (r : Row)

/-- The numbers of all channels. -/
def hits : List Hit := r.rules.flatMap fun x => x.2.map fun h => (⟨x.1.qubits, .X, h.side, h.channel⟩ : Does).hit r.size

/-- Is this place in the row? -/
def At (M : Model) (V : Values) (s : Site) : Prop :=
  M.counting V s = r.rules ∧ Sized r.size r.more s.qubits.length ∧ (r.half = .whole ∨ ∃ g, s.asks = [.op g r.half])

/-- `1 − (1 − p₁)·(1 − p₂)·…`, where the qubits have their names in the rules, and a channel that is there for each of `w` qubits counts `w` times. -/
noncomputable def chance (V : Values) (qs : List ℕ) : ℝ := 1 - (r.hits.map fun h => (1 - h.some.at (V.bind h.names qs)) ^ h.times qs.length).prod
end Row

def Case.row (k : Case) : Row := ⟨k.rules, k.half, k.size, k.more⟩

namespace Model
variable (M : Model)

def rows : List Row := (M.cases.map Case.row).eraseDups

/-- The rows in the order of the rules: those of one rule, those of two, and last those of `wait`.  (All others would come after them.  There are none, but
nobody has to prove it.) -/
def table : List Row :=
  let all := M.rows
  let own := fun rs : List Rule => M.sizes.flatMap fun x => all.filter fun r => r.rules.map (·.1) = rs && (r.size, r.more) = x
  let waits := M.rules.filter fun r => r.spot = .wait
  ((M.rules.filter fun r => r.spot ≠ .wait).flatMap (fun r => own [r]) ++ (M.rules.flatMap fun r => waits.flatMap fun r' => own [r, r']) ++
    waits.flatMap (fun r => own [r]) ++ all).eraseDups

variable {M}

theorem cases_does {k : Case} (hk : k ∈ M.cases) : k.does.map (·.hit k.size) = k.row.hits := by
  have base : ∀ (a : Ask) (o : Option Rule) (w : ℕ), (doing a o).map (·.hit w) =
      (counted a o).flatMap fun x => x.2.map fun h => (⟨x.1.qubits, .X, h.side, h.channel⟩ : Does).hit w := fun a o w => by
    cases o with
    | none => rfl
    | some r =>
      simp only [doing, counted, Option.map_some, Option.getD_some, Option.toList_some, List.map_cons, List.map_nil, List.flatMap_cons, List.flatMap_nil,
        List.append_nil, Rule.does, Rule.counting, List.map_map]
      exact List.map_congr_left fun h _ => by simp only [Function.comp_apply, Does.hit]
  have one : ∀ {a x n}, ∀ k ∈ M.one a x n, k.does.map (·.hit k.size) = k.row.hits := fun k hk => by
    obtain ⟨b, _, h⟩ := List.mem_filterMap.1 hk
    split at h
    · cases h
    · injection h with h; subst h; exact base _ _ _
  unfold cases at hk
  simp only [List.cons_append, List.mem_cons, List.mem_append] at hk
  rcases hk with rfl | (hk | hk) | hk
  · rfl
  · obtain ⟨g, _, h⟩ := List.mem_flatMap.1 hk
    obtain ⟨x, _, h⟩ := List.mem_flatMap.1 h
    obtain ⟨_, _, h⟩ := List.mem_flatMap.1 h
    exact one k h
  · obtain ⟨g, _, h⟩ := List.mem_flatMap.1 hk
    obtain ⟨x, _, h⟩ := List.mem_flatMap.1 h
    exact one k h
  · unfold ofRest at hk
    rcases List.mem_append.1 hk with hk | hk
    · rcases List.mem_append.1 hk with hk | hk
      · obtain ⟨x, _, h⟩ := List.mem_flatMap.1 hk
        exact one k h
      · exact one k hk
    · obtain ⟨y, _, h⟩ := List.mem_flatMap.1 hk
      obtain ⟨x, _, h⟩ := List.mem_flatMap.1 h
      obtain ⟨a, ha, h⟩ := List.mem_flatMap.1 h
      obtain ⟨b, hb, rfl⟩ := List.mem_map.1 h
      have h1 := one a ha
      have h2 := one b hb
      rw [one_size ha] at h1
      rw [one_size hb] at h2
      unfold Row.hits Case.row at h1 h2 ⊢
      simp only [one_size ha, one_size hb] at h1 h2 ⊢
      rw [List.map_append, List.flatMap_append, h1, h2]

/-- **What the table says**: every place of every circuit that the model accepts is in a row, and something happens there with the probability of the
row, for all values in the range. -/
def TableRight (M : Model) : Prop := ∀ V, M.InRange V → ∀ (resting : List ℕ) (c : List Line), M.Accepts V (sites resting c) →
  ∀ i : Fin (sites resting c).length, ∃ r ∈ M.table, r.At M V (sites resting c)[i] ∧
    ∀ results, prob (M.noise V (sites resting c) results) {f | f i ≠ []} = r.chance (M.values V) (sites resting c)[i].qubits

/-- The table of a model that keeps its promises is right. -/
theorem table_right (h : M.Promised) : M.TableRight := by
  intro V hV resting c hA i
  obtain ⟨hv, _⟩ := h V hV resting c hA
  obtain ⟨k, hk, h1, h2, h3, h4⟩ := covered hA (List.getElem_mem i.2)
  refine ⟨k.row, ?_, ⟨h3.symm, h1.1.1, h4⟩, fun results => ?_⟩
  · unfold table
    rw [List.mem_eraseDups]
    refine List.mem_append_right _ ?_
    unfold rows
    rw [List.mem_eraseDups]
    exact List.mem_map.2 ⟨k, hk, rfl⟩
  · refine (prob_any (cs := fun i => M.choices V (sites resting c)[i]) (fun i => hv _ (List.getElem_mem i.2)) i).trans ?_
    refine (congrArg any h2).trans ((numbers_right h1).2.2.trans ?_)
    unfold Numbers.any Case.numbers Row.chance
    simp only [cases_does hk]
    rfl
end Model
end LogicalQ.Noise
