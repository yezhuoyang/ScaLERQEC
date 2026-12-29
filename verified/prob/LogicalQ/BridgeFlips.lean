import LogicalQ.Bridge
import LerProof.EveryLoads
/-!
# What single errors flip in a memory, for every distance and every number of rounds

`Below.flips` lists what each single error of a circuit flips.  For `LerProof.memory d r a b` these are the steps of the graph, or nothing (`memory_flips`), and each step of the
graph is what some error flips (`flips_memory`).  Nothing is counted: the proof goes back through the layers of the circuit once, with `r` as a variable.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Flips
open LogicalQ.Noise (Below)
open LerProof (Op)
open LerProof.Track (effect combine Does)
open LerProof.Memory

/-- **What the single errors flip**, each as a number -/
def _root_.LogicalQ.Noise.Below.flips (t : Below) : List ℕ := t.rows.flatMap (·.map (·.1))

theorem mem_noise {R : ℕ → ℕ} {l : List LerProof.Fault} {t : Below} {v : ℕ} : v ∈ (Below.before R (.noise l) t).flips ↔ (∃ a ∈ l, effect t.x t.z R a = v) ∨ v ∈ t.flips := by
  simp only [Below.flips, Below.before, List.flatMap_cons, List.mem_append, List.mem_map, List.map_map, Function.comp_def]

/-- An option that flips `E` is a named edge, or `E` is nothing. -/
theorem does_cases {names : List ℕ} {E : ℕ} {e : Option ℕ} (h : Does names E e) : E = 0 ∨ E ∈ names := by
  have start := h.flips fun _ => false
  cases e with
  | none =>
    left
    have : DecoderProof.pick names (LerProof.toggle (fun _ => false) none) = DecoderProof.pick names fun _ => false := rfl
    rw [this] at start
    have := congrArg (DecoderProof.pick names (fun _ => false) ^^^ ·) start
    simpa [← Nat.xor_assoc] using this.symm
  | some i =>
    right
    have lt := h.named i rfl
    have other := (Does.edge (List.getElem?_eq_getElem lt)).flips fun _ => false
    have := congrArg (DecoderProof.pick names (fun _ => false) ^^^ ·) (start.symm.trans other)
    simp only [← Nat.xor_assoc, Nat.xor_self, Nat.zero_xor] at this
    exact this ▸ List.getElem_mem lt

variable {d r a b t s : ℕ} {R : ℕ → ℕ} {ops : List Op} {F : Cell → ℕ} {good sure : ℕ → Prop}

/-- **What is known about the operations `ops`, which are the last ones**: one more X on the qubit at `q` flips `F q`, one more Z flips nothing, every error flips something `good`, and
something flips each `v` that is `sure`. -/
structure Shows (d : ℕ) (R : ℕ → ℕ) (good sure : ℕ → Prop) (ops : List Op) (F : Cell → ℕ) : Prop where
  x : ∀ n, (Below.all R ops {}).x n = F (seat d n)
  z : ∀ n, (Below.all R ops {}).z n = 0
  only : ∀ v ∈ (Below.all R ops {}).flips, good v
  each : ∀ v, sure v → v ∈ (Below.all R ops {}).flips

theorem Shows.through : Through d R (Shows d R good sure) where
  gate := fun {ops F F' op} h hop x z => by
    have e : (Below.all R ops {}).x = fun n => F (seat d n) := funext h.x
    have e' : (Below.all R ops {}).z = fun _ => 0 := funext h.z
    have same : (Below.all R (op :: ops) {}).flips = (Below.all R ops {}).flips := by
      show (Below.before R op (Below.all R ops {})).flips = _
      cases op <;> first | rfl | exact absurd rfl (hop _)
    refine ⟨fun n => ?_, fun n => ?_, same ▸ h.only, same ▸ h.each⟩
    · exact (show _ = LerProof.Track.bitsBefore (Below.all R ops {}).x (Below.all R ops {}).z R op n from rfl).trans (by rw [e, e']; exact x n)
    · exact (show _ = LerProof.Track.phasesBefore (Below.all R ops {}).x (Below.all R ops {}).z op n from rfl).trans (by rw [e, e']; exact z n)

theorem Shows.mono {sure' : ℕ → Prop} (h : Shows d R good sure ops F) (le : ∀ v, sure' v → sure v) : Shows d R good sure' ops F := ⟨h.x, h.z, h.only, fun v hv => h.each v (le v hv)⟩

/-- **A layer of noise** -/
theorem Shows.noise {α : Type} {l : List α} {faults : α → List LerProof.Fault} {new : ℕ → Prop} (h : Shows d R good sure ops F)
    (only : ∀ x ∈ l, ∀ f ∈ faults x, good (effect (fun n => F (seat d n)) (fun _ => 0) R f))
    (each : ∀ v, new v → ∃ x ∈ l, ∃ f ∈ faults x, effect (fun n => F (seat d n)) (fun _ => 0) R f = v) :
    Shows d R good (fun v => new v ∨ sure v) (l.map (fun x => .noise (faults x)) ++ ops) F := by
  have layer : ∀ l : List α, (∀ n, (Below.all R (l.map (fun x => .noise (faults x)) ++ ops) {}).x n = F (seat d n)) ∧ (∀ n, (Below.all R (l.map (fun x => .noise (faults x)) ++ ops) {}).z n = 0) ∧
      ∀ v, v ∈ (Below.all R (l.map (fun x => .noise (faults x)) ++ ops) {}).flips ↔ (∃ x ∈ l, ∃ f ∈ faults x, effect (fun n => F (seat d n)) (fun _ => 0) R f = v) ∨ v ∈ (Below.all R ops {}).flips := by
    intro l
    induction l with
    | nil => exact ⟨h.x, h.z, fun v => by simp⟩
    | cons x l ih =>
      obtain ⟨hx, hz, hv⟩ := ih
      refine ⟨hx, hz, fun v => ?_⟩
      show v ∈ (Below.before R _ (Below.all R (l.map _ ++ ops) {})).flips ↔ _
      rw [mem_noise, funext hx, funext hz, hv]
      simp only [List.mem_cons, exists_eq_or_imp, or_assoc]
  obtain ⟨hx, hz, hv⟩ := layer l
  refine ⟨hx, hz, fun v hv' => ?_, fun v hv' => (hv v).2 (hv'.imp (each v) (h.each v))⟩
  rcases (hv v).1 hv' with ⟨x, hx, f, hf, rfl⟩ | h'
  · exact only x hx f hf
  · exact h.only v h'

/-! ## The noise of the model -/

section
variable {p : ℕ} {q q' : Cell}

theorem effect_X (hq : q.1 ≤ 2 * d) (z : List ℕ) : effect (fun n => F (seat d n)) (fun _ => 0) R ⟨p, [num d q], z, []⟩ = F q := by
  have none : combine (fun _ => 0) 0 z = 0 := by induction z with | nil => rfl | cons _ _ ih => rw [combine, ih]; rfl
  simp only [effect, combine, none, seat_num hq, Nat.xor_zero]
theorem effect_Z (z : List ℕ) : effect (fun n => F (seat d n)) (fun _ => 0) R ⟨p, [], z, []⟩ = 0 := by
  have none : combine (fun _ => 0) 0 z = 0 := by induction z with | nil => rfl | cons _ _ ih => rw [combine, ih]; rfl
  simp only [effect, combine, none]
theorem effect_XX (hq : q.1 ≤ 2 * d) (hq' : q'.1 ≤ 2 * d) (z : List ℕ) : effect (fun n => F (seat d n)) (fun _ => 0) R ⟨p, [num d q, num d q'], z, []⟩ = F q ^^^ F q' := by
  have none : combine (fun _ => 0) 0 z = 0 := by induction z with | nil => rfl | cons _ _ ih => rw [combine, ih]; rfl
  simp only [effect, combine, none, seat_num hq, seat_num hq', Nat.xor_zero]
end

/-- Nothing, or a step of the graph -/
def Edge? (d r v : ℕ) : Prop := v = 0 ∨ v ∈ LerProof.Memory.signs d r
theorem edge_flip (odd : d % 2 = 1) (hd : 2 ≤ d) (ht : t < r) (q : Cell) : Edge? d r (LerProof.Memory.flip d r t s q) := does_cases (does odd hd ht q)

/-- `Shows` for the memory -/
abbrev Seen (d r : ℕ) (R : ℕ → ℕ) (sure : ℕ → Prop) (ops : List Op) (F : Cell → ℕ) : Prop := Shows d R (Edge? d r) sure ops F

theorem Shows.flipZ {l : List Cell} (h : Seen d r R sure ops F) : Seen d r R sure (l.map (fun q => .flipZ a (num d q)) ++ ops) F :=
  (h.noise (faults := fun q => [⟨a, [], [num d q], []⟩]) (new := fun _ => False) (fun q _ f hf => by obtain rfl := List.mem_singleton.1 hf; exact .inl (effect_Z _)) fun _ => False.elim).mono fun _ => .inr
theorem Shows.flipX (odd : d % 2 = 1) (hd : 2 ≤ d) (ht : t < r) {l : List Cell} (here : ∀ q ∈ l, q.1 ≤ 2 * d ∧ F q = LerProof.Memory.flip d r t s q) (h : Seen d r R sure ops F) :
    Seen d r R (fun v => (∃ q ∈ l, v = LerProof.Memory.flip d r t s q) ∨ sure v) (l.map (fun q => .flipX a (num d q)) ++ ops) F :=
  h.noise (faults := fun q => [⟨a, [num d q], [], []⟩]) (fun q hq f hf => by
    obtain rfl := List.mem_singleton.1 hf
    rw [effect_X (here q hq).1, (here q hq).2]; exact edge_flip odd hd ht q)
    fun v ⟨q, hq, e⟩ => ⟨q, hq, _, List.mem_singleton.2 rfl, by rw [effect_X (here q hq).1, (here q hq).2, e]⟩
theorem Shows.idle (odd : d % 2 = 1) (hd : 2 ≤ d) (ht : t < r) {l : List Cell} (here : ∀ q ∈ l, q.1 ≤ 2 * d) (h : Seen d r R sure ops (LerProof.Memory.flip d r t s)) :
    Seen d r R (fun v => (∃ q ∈ l, v = LerProof.Memory.flip d r t s q) ∨ sure v) (l.map (fun q => .depolarize1 a (num d q)) ++ ops) (LerProof.Memory.flip d r t s) :=
  h.noise (faults := fun q => [⟨a, [num d q], [], []⟩, ⟨a, [num d q], [num d q], []⟩, ⟨a, [], [num d q], []⟩]) (fun q hq f hf => by
    simp only [List.mem_cons, List.not_mem_nil, or_false] at hf
    rcases hf with rfl | rfl | rfl
    · rw [effect_X (here q hq)]; exact edge_flip odd hd ht q
    · rw [effect_X (here q hq)]; exact edge_flip odd hd ht q
    · exact .inl (effect_Z _))
    fun v ⟨q, hq, e⟩ => ⟨q, hq, _, .head _, by rw [effect_X (here q hq), e]⟩

/-! ## The layers of the memory -/

/-- **Step `s` of a round**: after it, an X on every qubit is one of its errors. -/
theorem Shows.step (odd : d % 2 = 1) (hd : 2 ≤ d) (ht : t < r) (hs : s < 4) (h : Seen d r (LerProof.memory d r a b).turns sure ops (LerProof.Memory.flip d r t (s + 1))) :
    Seen d r (LerProof.memory d r a b).turns (fun v => (∃ q ∈ cells d, v = LerProof.Memory.flip d r t (s + 1) q) ∨ sure v) (LerProof.Memory.step d a s ++ ops) (LerProof.Memory.flip d r t s) := by
  have inside : ∀ q ∈ cells d, q.1 ≤ 2 * d := fun q hq => by rw [mem_cells] at hq; unfold Data CheckX CheckZ at hq; omega
  have quiet := h.idle (a := 5 * a) odd hd ht (l := LerProof.Memory.idle d s) fun q hq => inside q (List.mem_filter.1 hq).1
  have both := quiet.noise (l := LerProof.Memory.gates d s) (faults := fun g => match LerProof.Op.depolarize2 a (num d g.1) (num d g.2) with | .noise l => l | _ => [])
    (new := fun v => ∃ g ∈ LerProof.Memory.gates d s, v = LerProof.Memory.flip d r t (s + 1) g.1 ∨ v = LerProof.Memory.flip d r t (s + 1) g.2) (fun g hg f hf => by
      obtain ⟨h₁, h₂⟩ := gates_here g hg
      have e₁ := edge_flip (s := s + 1) odd hd ht g.1
      have e₂ := edge_flip (s := s + 1) odd hd ht g.2
      have e₃ := edge_flip (s := s) odd hd ht g.1
      rw [flip_on hs g hg] at e₃
      simp only [LerProof.Op.depolarize2, List.mem_cons, List.not_mem_nil, or_false] at hf
      rcases hf with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
        first | (rw [effect_X h₁]; exact e₁) | (rw [effect_X h₂]; exact e₂) | (rw [effect_XX h₁ h₂]; exact e₃) | exact .inl (effect_Z _))
    fun v ⟨g, hg, e⟩ => by
      obtain ⟨h₁, h₂⟩ := gates_here g hg
      rcases e with rfl | rfl
      · exact ⟨g, hg, ⟨a, [num d g.1], [], []⟩, by simp [LerProof.Op.depolarize2], effect_X h₁ _⟩
      · exact ⟨g, hg, ⟨a, [num d g.2], [], []⟩, by simp [LerProof.Op.depolarize2], effect_X h₂ _⟩
  have all := Shows.through.step (t := t) (by omega) hs both
  refine (show Seen d r _ _ (LerProof.Memory.step d a s ++ ops) _ by rw [LerProof.Memory.step, List.append_assoc, List.append_assoc]; exact all).mono fun v hv => ?_
  rcases hv with ⟨q, hq, e⟩ | hv
  · by_cases busy : ∃ g ∈ LerProof.Memory.gates d s, q = g.1 ∨ q = g.2
    · obtain ⟨g, hg, e'⟩ := busy
      exact .inl ⟨g, hg, e'.imp (fun h => by rw [← h]; exact e) fun h => by rw [← h]; exact e⟩
    · refine .inr (.inl ⟨q, List.mem_filter.2 ⟨hq, decide_eq_true fun g hg => ⟨fun h => busy ⟨g, hg, .inl h⟩, fun h => busy ⟨g, hg, .inr h⟩⟩⟩, e⟩)
  · exact .inr (.inr hv)

theorem Shows.between (odd : d % 2 = 1) (hd : 2 ≤ d) (ht : t + 1 < r) (h : Seen d r (LerProof.memory d r a b).turns sure ops (LerProof.Memory.flip d r (t + 1) 0)) :
    Seen d r (LerProof.memory d r a b).turns sure (LerProof.Memory.between d a t ++ ops) (LerProof.Memory.flip d r t 4) := by
  have data := h.idle (a := 5 * a) odd hd ht (l := datas d) fun q hq => right_data hq
  have new := data.flipX (a := 15 * a) (s := 0) odd hd ht (l := checksZ d) fun q hq => ⟨right_Z hq, rfl⟩
  have old := (Shows.through.betweenZ odd (show t < r by omega) new).flipX (a := 15 * a) (s := 4) (t := t) odd hd (by omega) (l := checksZ d) fun q hq => ⟨right_Z hq, rfl⟩
  have turned := Shows.through.betweenX (t := t) odd (Shows.flipZ (a := 15 * a) (l := checksX d) old)
  refine (show Seen d r _ _ (LerProof.Memory.between d a t ++ ops) _ by simp only [LerProof.Memory.between, List.append_assoc]; exact Shows.flipZ (l := checksX d) turned).mono fun v hv => ?_
  exact .inr (.inr (.inr hv))

theorem Shows.finish (odd : d % 2 = 1) (hd : 2 ≤ d) (ht : t + 1 = r) :
    Seen d r (LerProof.memory d r a b).turns (fun _ => False) (LerProof.Memory.finish d a t) (LerProof.Memory.flip d r t 4) := by
  have nothing : Seen d r (LerProof.memory d r a b).turns (fun _ => False) [] fun _ => 0 := ⟨fun _ => rfl, fun _ => rfl, fun _ h => absurd h List.not_mem_nil, fun _ => False.elim⟩
  have old := (Shows.through.finishZ odd ht nothing).flipX (a := 15 * a) (s := 4) (t := t) odd hd (by omega) (l := checksZ d ++ datas d) fun q hq =>
    ⟨right ((List.mem_append.1 hq).elim (fun h => .inr (.inl (mem_checksZ.1 h))) fun h => .inl (mem_datas.1 h)), rfl⟩
  exact (show Seen d r _ _ (LerProof.Memory.finish d a t) _ from Shows.flipZ (l := checksX d) (Shows.through.finishX (t := t) odd old)).mono fun _ => False.elim

/-- What the errors after the steps of the rounds from `t` on flip for sure -/
def Steps (d r t v : ℕ) : Prop := ∃ t' s q, t ≤ t' ∧ t' < r ∧ s < 4 ∧ q ∈ cells d ∧ v = LerProof.Memory.flip d r t' (s + 1) q

theorem Shows.round (odd : d % 2 = 1) (hd : 2 ≤ d) (ht : t < r) (later : ∀ v, Steps d r (t + 1) v → sure v)
    (h : Seen d r (LerProof.memory d r a b).turns sure ops (LerProof.Memory.flip d r t 4)) :
    Seen d r (LerProof.memory d r a b).turns (Steps d r t) (LerProof.Memory.step d a 0 ++ (LerProof.Memory.step d a 1 ++ (LerProof.Memory.step d a 2 ++ (LerProof.Memory.step d a 3 ++ ops))))
      (LerProof.Memory.flip d r t 0) := by
  refine (((((h.step (s := 3) odd hd ht (by omega)).step (s := 2) odd hd ht (by omega)).step (s := 1) odd hd ht (by omega)).step (s := 0) odd hd ht (by omega))).mono fun v ⟨t', s, q, h₁, h₂, h₃, hq, e⟩ => ?_
  by_cases now : t' = t
  · subst now
    obtain rfl | rfl | rfl | rfl : s = 0 ∨ s = 1 ∨ s = 2 ∨ s = 3 := by omega
    · exact .inl ⟨q, hq, e⟩
    · exact .inr (.inl ⟨q, hq, e⟩)
    · exact .inr (.inr (.inl ⟨q, hq, e⟩))
    · exact .inr (.inr (.inr (.inl ⟨q, hq, e⟩)))
  · exact .inr (.inr (.inr (.inr (later v ⟨t', s, q, by omega, h₂, h₃, hq, e⟩))))

theorem Shows.rounds (odd : d % 2 = 1) (hd : 2 ≤ d) (n : ℕ) : ∀ t, t + n + 1 = r →
    Seen d r (LerProof.memory d r a b).turns (Steps d r t) (LerProof.Memory.rounds d a t n) (LerProof.Memory.flip d r t 0) := by
  induction n with
  | zero => exact fun t ht => (Shows.finish odd hd ht).round odd hd (by omega) fun v ⟨t', _, _, h₁, h₂, _⟩ => by omega
  | succ n ih => exact fun t ht => ((ih (t + 1) (by omega)).between odd hd (by omega)).round odd hd (by omega) fun _ h => h

/-- **What single errors flip** in the memory: only steps of the graph, or nothing, and for sure what an X does before the first step on the data, and after each step -/
theorem Shows.memory (odd : d % 2 = 1) (hd : 2 ≤ d) (hr : 1 ≤ r) :
    ∃ F, Seen d r (LerProof.memory d r a b).turns (fun v => (∃ q ∈ datas d, v = LerProof.Memory.flip d r 0 0 q) ∨ Steps d r 0 v) (LerProof.memory d r a b).ops F := by
  have told := Shows.rounds (a := a) (b := b) (r := r) odd hd (r - 1) 0 (by omega)
  have z := told.flipX (a := 15 * a) (s := 0) odd hd hr (l := checksZ d) fun q hq => ⟨right_Z hq, rfl⟩
  have x := Shows.through.startX (Shows.flipZ (a := 15 * a) (l := checksX d) (Shows.through.startZ z))
  have y := x.flipX (a := 15 * a) (s := 0) odd hd hr (l := datas d) fun q hq => ⟨right_data hq, if_neg fun h => not_data_Z h (mem_datas.1 hq)⟩
  refine ⟨_, (show Seen d r _ _ (LerProof.memory d r a b).ops _ by
    simp only [LerProof.memory, start, List.append_assoc]
    exact Shows.through.startData y).mono fun v hv => ?_⟩
  exact hv.imp id .inr

/-- **Each step of the graph is an X at some place.** -/
theorem step_place (odd : d % 2 = 1) (hr : 1 ≤ r) {e : LerProof.Point × LerProof.Point} (he : e ∈ steps d r) :
    (∃ q ∈ datas d, ends d 0 0 q = some e) ∨ ∃ t s q, t < r ∧ s < 4 ∧ q ∈ cells d ∧ ends d t (s + 1) q = some e := by
  obtain ⟨δ, hδ, h, P, Q, low, side⟩ := (mem_steps odd).1 he
  obtain ⟨⟨l, i, j⟩, ⟨l', i', j'⟩⟩ := e
  simp only [shift, Prod.mk.injEq] at h
  unfold Here at P Q; simp only at P Q low side
  obtain ⟨rfl, rfl, rfl⟩ := h
  simp only [kinds, List.mem_cons, List.not_mem_nil, or_false] at hδ
  have data {x y : ℕ} (h : Data d (x, y)) : (x, y) ∈ cells d := mem_cells.2 (.inl h)
  rcases hδ with rfl | rfl | rfl | rfl | rfl | rfl <;> simp only at P Q side ⊢
  · -- to the next level: a data qubit that both checks have met, or none of them
    have here : Data d (2 * l + 1, 4 * i - 2 * l - 1) := by unfold Data; simp only; omega
    right
    by_cases top : j - i < r
    · refine ⟨j - i, 0, _, top, by omega, data here, ?_⟩
      rw [ends, if_pos here, if_neg (by simp only; omega)]
      simp only [seen, Option.some.injEq, Prod.mk.injEq]; simp; omega
    · refine ⟨r - 1, 2, _, by omega, by omega, data here, ?_⟩
      rw [ends, if_pos here, if_neg (by simp only; omega)]
      simp only [seen, Option.some.injEq, Prod.mk.injEq]; simp; omega
  · have here : Data d (2 * l + 1, 4 * i - 2 * l + 1) := by unfold Data; simp only; omega
    by_cases bottom : j = i
    · left
      refine ⟨_, mem_datas.2 here, ?_⟩
      rw [ends, if_pos here, if_pos (by simp only; omega)]
      simp only [seen, Option.some.injEq, Prod.mk.injEq]; simp; omega
    · right
      refine ⟨j - i - 1, 3, _, by omega, by omega, data here, ?_⟩
      rw [ends, if_pos here, if_pos (by simp only; omega)]
      simp only [seen, Option.some.injEq, Prod.mk.injEq]; simp; omega
  · have here : Data d (2 * l + 1, 4 * i - 2 * l + 1) := by unfold Data; simp only; omega
    refine .inr ⟨j - i - 1, 0, _, by omega, by omega, data here, ?_⟩
    rw [ends, if_pos here, if_pos (by simp only; omega)]
    simp only [seen, Option.some.injEq, Prod.mk.injEq]; simp; omega
  · have here : Data d (2 * l + 1, 4 * i - 2 * l - 1) := by unfold Data; simp only; omega
    refine .inr ⟨j - i, 1, _, by omega, by omega, data here, ?_⟩
    rw [ends, if_pos here, if_neg (by simp only; omega)]
    simp only [seen, Option.some.injEq, Prod.mk.injEq]; simp; omega
  · have here : CheckZ d (2 * l, 4 * i - 2 * l) := by unfold CheckZ; simp only; omega
    refine .inr ⟨j - i, 0, _, by omega, by omega, mem_cells.2 (.inr (.inr here)), ?_⟩
    rw [ends, if_neg (not_data_Z here), if_pos here]
    simp only [seen, Option.some.injEq, Prod.mk.injEq]; omega
  · have here : CheckX d (2 * l, 4 * i - 2 * l + 2) := by unfold CheckX; simp only; omega
    refine .inr ⟨j - i - 1, 1, _, by omega, by omega, mem_cells.2 (.inr (.inl here)), ?_⟩
    rw [ends, if_neg (not_data_X here), if_neg (not_Z_X here), if_pos here]
    simp only [seen]; simp; omega

/-- **The steps of the graph are exactly what single errors of the memory flip**, for every odd distance and every number of rounds.  Other errors flip nothing. -/
theorem memory_flips (odd : d % 2 = 1) (hd : 2 ≤ d) (hr : 1 ≤ r) (v : ℕ) :
    (v ∈ (Below.all (LerProof.memory d r a b).turns (LerProof.memory d r a b).ops {}).flips → v = 0 ∨ v ∈ LerProof.Memory.signs d r) ∧
      (v ∈ LerProof.Memory.signs d r → v ∈ (Below.all (LerProof.memory d r a b).turns (LerProof.memory d r a b).ops {}).flips) := by
  obtain ⟨F, h⟩ := Shows.memory (a := a) (b := b) odd hd hr
  refine ⟨h.only v, fun hv => h.each v ?_⟩
  obtain ⟨e, he, rfl⟩ := List.mem_map.1 hv
  have flip {t s : ℕ} {q : Cell} (hq : ends d t s q = some e) : LerProof.Memory.flip d r t s q = code d r e.1 ^^^ code d r e.2 := by rw [LerProof.Memory.flip, hq]; rfl
  rcases step_place odd hr he with ⟨q, hq, h'⟩ | ⟨t, s, q, ht, hs, hq, h'⟩
  · exact .inl ⟨q, hq, (flip h').symm⟩
  · exact .inr ⟨t, s, q, Nat.zero_le _, ht, hs, hq, (flip h').symm⟩
end LogicalQ.Flips
