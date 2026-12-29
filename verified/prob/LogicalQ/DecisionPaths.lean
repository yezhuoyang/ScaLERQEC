import LogicalQ.Decisions
/-!
# The ways through a program with decisions

The rules H-if and H-mean, used at every decision of a program at once.  Then only circuits without decisions are left, and the conditions under which a run takes them:

* `Deciding.H_paths`: `ℙ[φ]` is the sum over all ways to an end, of `ℙ[ the run takes this way ∧ φ ]` in the circuit of this way.
* `Deciding.H_visits`: the mean of the counter is what the first part adds, and for each later part what it adds, times `ℙ[ the run comes to it ]` in the circuit before it.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise
open ScalerProb ScalerCore ScalerCore.Clifford

/-! ## What has to be read -/

/-- The ways to an end: the circuit of each, and when a run takes it. -/
def Deciding.paths : Deciding → List (Straight × ((ℕ → Bool) → Bool))
  | .ends a => [(a, fun _ => true)]
  | .decide a e yes no => (yes.paths.map fun x => (a.then x.1, fun r => e r && x.2 r)) ++ no.paths.map fun x => (a.then x.1, fun r => !e r && x.2 r)

/-- What the first part adds to the counter -/
def Deciding.begins : Deciding → ℕ
  | .ends a | .decide a _ _ _ => a.adds

/-- The parts after a decision: the circuit before each of them, when a run comes to it, and what it adds to the counter. -/
def Deciding.visits : Deciding → List (Straight × ((ℕ → Bool) → Bool) × ℕ)
  | .ends _ => []
  | .decide a e yes no => (a, e, yes.begins) :: (yes.visits.map fun x => (a.then x.1, (fun r => e r && x.2.1 r), x.2.2)) ++
      (a, (fun r => !e r), no.begins) :: no.visits.map fun x => (a.then x.1, (fun r => !e r && x.2.1 r), x.2.2)

/-! ## Sums after a part -/

section After
variable {M : Model} {V : Values} {resting : List ℕ} {n : ℕ} {a : Straight} {p : Pos} {b : Branch} {B : ℝ}

theorem Model.after_zero : M.after V resting n a p b (fun _ => 0) = 0 :=
  le_antisymm (Model.after_le fun _ => ⟨le_rfl, le_rfl⟩) (Model.after_nonneg fun _ => le_rfl)

theorem Model.after_mul (k : ℝ) (f : Branch → ℝ) : M.after V resting n a p b (fun b => k * f b) = k * M.after V resting n a p b f := by
  have one : ∀ l : List Branch, average n l (fun b => k * f b) = k * average n l f := fun l => by
    simp only [average, mul_left_comm _ k, List.sum_map_mul_left, mul_div_assoc]
  simp only [Model.after, one, mul_left_comm _ k, tsum_mul_left]

theorem Model.after_sum {α : Type*} (l : List α) {f : α → Branch → ℝ} (h : ∀ x ∈ l, ∀ b, 0 ≤ f x b ∧ f x b ≤ B) :
    M.after V resting n a p b (fun b => (l.map fun x => f x b).sum) = (l.map fun x => M.after V resting n a p b (f x)).sum := by
  have bound : ∀ l : List α, (∀ x ∈ l, ∀ b, 0 ≤ f x b ∧ f x b ≤ B) → ∀ b, 0 ≤ (l.map fun x => f x b).sum ∧ (l.map fun x => f x b).sum ≤ l.length * B := fun l => by
    induction l with
    | nil => intro _ b; simp
    | cons x l ih =>
      intro h b
      have h1 := h x (by simp) b
      have h2 := ih (fun y hy => h y (by simp [hy])) b
      simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
      constructor <;> linarith
  induction l with
  | nil => exact Model.after_zero
  | cons x l ih =>
    have rest : ∀ y ∈ l, ∀ b, 0 ≤ f y b ∧ f y b ≤ B := fun y hy => h y (by simp [hy])
    simp only [List.map_cons, List.sum_cons]
    rw [Model.after_add (h x (by simp)) (bound l rest), ih rest]

end After

namespace Deciding
variable {M : Model} {V : Values} {resting : List ℕ} {n : ℕ} {start : Start} {ψ : Clifford.State}

theorem mean_zero : ∀ (r : Deciding) (p : Pos) (b : Branch), r.mean M V resting n p b (fun _ => 0) = 0 := fun r p b => by
  have := mean_bounds (M := M) (V := V) (resting := resting) (n := n) (f := fun _ => 0) (B := 0) (fun _ => ⟨le_rfl, le_rfl⟩) r p b
  exact le_antisymm this.2 this.1

theorem paths_right : ∀ (r : Deciding) {p : Pos}, r.Right n p → ∀ x ∈ r.paths, x.1.Right n
  | .ends a, _, h, x, hx => by rw [List.mem_singleton.1 hx]; exact h
  | .decide a e yes no, p, ⟨h1, _, h3, h4⟩, x, hx => by
    simp only [paths, List.mem_append, List.mem_map] at hx
    rcases hx with ⟨y, hy, rfl⟩ | ⟨y, hy, rfl⟩
    · exact h1.then (paths_right yes h3 y hy)
    · exact h1.then (paths_right no h4 y hy)

theorem visits_right : ∀ (r : Deciding) {p : Pos}, r.Right n p → ∀ x ∈ r.visits, x.1.Right n
  | .ends a, _, h, x, hx => by simp [visits] at hx
  | .decide a e yes no, p, ⟨h1, _, h3, h4⟩, x, hx => by
    simp only [visits, List.cons_append, List.mem_cons, List.mem_append, List.mem_map] at hx
    rcases hx with rfl | ⟨y, hy, rfl⟩ | rfl | ⟨y, hy, rfl⟩
    · exact h1
    · exact h1.then (visits_right yes h3 y hy)
    · exact h1
    · exact h1.then (visits_right no h4 y hy)

/-! ## All ways to an end -/

theorem mean_paths {B : ℝ} : ∀ (r : Deciding) {p : Pos} {b : Branch} {f : Branch → ℝ}, r.Right n p → (∀ b, 0 ≤ f b ∧ f b ≤ B) →
    r.mean M V resting n p b f = (r.paths.map fun x => (Deciding.ends x.1).mean M V resting n p b fun b => if x.2 b.recs then f b else 0).sum
  | .ends a, p, b, f, _, _ => by simp [paths]
  | .decide a e yes no, p, b, f, right, h => by
    have ⟨h1, _, h3, h4⟩ := right
    have hB : 0 ≤ B := (h b).1.trans (h b).2
    have cut : ∀ (c : Branch → Bool) {g : Branch → ℝ}, (∀ b, 0 ≤ g b ∧ g b ≤ B) → ∀ b, 0 ≤ (if c b then g b else 0) ∧ (if c b then g b else 0) ≤ B := fun c g hg b => by
      split_ifs; exacts [hg b, ⟨le_rfl, hB⟩]
    have one : ∀ (r : Deciding), r.Right n (after (allOps a.does) p) → (∀ {p : Pos} {b : Branch} {f : Branch → ℝ}, r.Right n p → (∀ b, 0 ≤ f b ∧ f b ≤ B) →
          r.mean M V resting n p b f = (r.paths.map fun x => (Deciding.ends x.1).mean M V resting n p b fun b => if x.2 b.recs then f b else 0).sum) → ∀ c : (ℕ → Bool) → Bool,
        (r.from a).mean M V resting n p b (fun b => if c b.recs then f b else 0) =
          (r.paths.map fun x => (Deciding.ends (a.then x.1)).mean M V resting n p b fun b => if c b.recs && x.2 b.recs then f b else 0).sum := fun r hr ih c => by
      have k := cut (fun b => c b.recs) h
      rw [mean_from h1 hr k]
      simp only [ih hr k]
      rw [Model.after_sum (B := B) _ fun x _ => mean_bounds (cut (fun b => x.2 b.recs) k) _ _]
      congr 1
      refine List.map_congr_left fun x hx => ?_
      rw [show (fun b : Branch => if (c b.recs && x.2 b.recs) = true then f b else 0) = fun b => if x.2 b.recs then (if c b.recs then f b else 0) else 0 from
        funext fun b => by cases c b.recs <;> cases x.2 b.recs <;> rfl]
      exact (Model.after_then h1 (paths_right r hr x hx) (cut (fun b => x.2 b.recs) k)).symm
    rw [mean_if right h, paths, List.map_append, List.sum_append, List.map_map, List.map_map]
    congr 1
    · exact one yes h3 (fun hr hf => mean_paths yes hr hf) e
    · rw [show (fun b : Branch => if e b.recs then 0 else f b) = fun b => if (!e b.recs) = true then f b else 0 from funext fun b => by cases e b.recs <;> rfl]
      exact one no h4 (fun hr hf => mean_paths no hr hf) fun r => !e r

/-- **H-if at every decision**: `ℙ[φ]` at the end of the program is the sum over the ways through it, of the probability that the run takes this way and `φ` holds.  Each term is about a circuit without decisions. -/
theorem H_paths {r : Deciding} (right : r.Right n { recs := start.length }) {Ps : List Product} (hP : ∀ P ∈ Ps, ∀ a ∈ P, a.qubit < n) (φ : (ℕ → Bool) → List Bool → Prop) :
    r.chance M V resting n start ψ Ps φ = (r.paths.map fun x => (Deciding.ends x.1).chance M V resting n start ψ Ps fun r v => x.2 r = true ∧ φ r v).sum := by
  rw [chance, mean_paths r right (holdsIn_bounds hP φ)]
  congr 1
  refine List.map_congr_left fun x _ => ?_
  rw [chance]; congr 1; funext b
  exact (holdsIn_if x.2 b).1.symm

/-! ## The mean of the counter -/

theorem counter_most : ∀ r : Deciding, ∃ m, ∀ s, r.counter s ≤ m
  | .ends a => ⟨a.adds, fun _ => le_rfl⟩
  | .decide a e yes no => by
    obtain ⟨m, hm⟩ := counter_most yes
    obtain ⟨k, hk⟩ := counter_most no
    refine ⟨a.adds + max m k, fun s => ?_⟩
    rw [counter]
    split_ifs
    · exact Nat.add_le_add_left ((hm s).trans (le_max_left _ _)) _
    · exact Nat.add_le_add_left ((hk s).trans (le_max_right _ _)) _

theorem mean_mul (k : ℝ) {f : Branch → ℝ} : ∀ (r : Deciding) (p : Pos) (b : Branch), r.mean M V resting n p b (fun b => k * f b) = k * r.mean M V resting n p b f
  | .ends _, _, _ => Model.after_mul k f
  | .decide a e yes no, p, b => by
    simp only [mean, mean_mul k yes, mean_mul k no]
    rw [← Model.after_mul]
    congr 1; funext b'; split_ifs <;> rfl

private theorem bit (c : (ℕ → Bool) → Bool) (b : Branch) : 0 ≤ (if c b.recs then (1 : ℝ) else 0) ∧ (if c b.recs then (1 : ℝ) else 0) ≤ 1 := by split_ifs <;> simp

theorem mean_visits : ∀ (r : Deciding) {p : Pos} {b : Branch}, r.Right n p → norm n b.state ≠ 0 →
    r.mean M V resting n p b (fun b => (r.counter b.recs : ℝ)) =
      r.begins + (r.visits.map fun x => (x.2.2 : ℝ) * (Deciding.ends x.1.tick).mean M V resting n p b fun b => if x.2.1 b.recs then 1 else 0).sum
  | .ends a, p, b, right, hb => by
    simp only [visits, List.map_nil, List.sum_nil, add_zero, counter, begins]
    exact mean_const _ (.ends a) right hb
  | .decide a e yes no, p, b, right, hb => by
    have ⟨h1, h2, h3, h4⟩ := right
    set q := after (allOps a.does) p with hq
    -- one way on: what it adds first, and the parts after it
    have one : ∀ (r : Deciding), r.Right n q → (∀ {p : Pos} {b : Branch}, r.Right n p → norm n b.state ≠ 0 → r.mean M V resting n p b (fun b => (r.counter b.recs : ℝ)) =
          r.begins + (r.visits.map fun x => (x.2.2 : ℝ) * (Deciding.ends x.1.tick).mean M V resting n p b fun b => if x.2.1 b.recs then 1 else 0).sum) →
        ∀ c : (ℕ → Bool) → Bool, About q.recs c →
        M.after V resting n a.tick p b (fun b' => if c b'.recs then r.mean M V resting n q b' (fun b => (r.counter b.recs : ℝ)) else 0) =
          (r.begins : ℝ) * (Deciding.ends a.tick).mean M V resting n p b (fun b => if c b.recs then 1 else 0) +
          (r.visits.map fun x => (x.2.2 : ℝ) * (Deciding.ends (a.then x.1).tick).mean M V resting n p b fun b => if c b.recs && x.2.1 b.recs then 1 else 0).sum := fun r hr ih c hc => by
      set F : Straight × ((ℕ → Bool) → Bool) × ℕ → Branch → ℝ := fun x b' => (x.2.2 : ℝ) * (Deciding.ends x.1.tick).mean M V resting n q b' fun b => if c b.recs && x.2.1 b.recs then 1 else 0
      have step : ∀ b' : Branch, norm n b'.state ≠ 0 → (if c b'.recs then r.mean M V resting n q b' (fun b => (r.counter b.recs : ℝ)) else 0) =
          (r.begins : ℝ) * (if c b'.recs then 1 else 0) + (r.visits.map fun x => F x b').sum := fun b' h0 => by
        have same : ∀ b'' : Branch, (∀ m < q.recs, b''.recs m = b'.recs m) → c b''.recs = c b'.recs := fun b'' hb => hc _ _ hb
        have parts : ∀ x ∈ r.visits, F x b' = if c b'.recs then (x.2.2 : ℝ) * (Deciding.ends x.1.tick).mean M V resting n q b' (fun b => if x.2.1 b.recs then 1 else 0) else 0 := fun x hx => by
          have hx' : (Deciding.ends x.1.tick).Right n q := (visits_right r hr x hx).tick
          show (x.2.2 : ℝ) * _ = _
          by_cases hc' : c b'.recs = true
          · rw [if_pos hc']; congr 1
            exact mean_congr _ hx' fun b'' _ hb'' => by rw [same b'' hb'', hc', Bool.true_and]
          · rw [if_neg hc', mean_congr _ hx' (g := fun _ => 0) fun b'' _ hb'' => by rw [same b'' hb'']; simp [hc'], mean_zero, mul_zero]
        rw [List.map_congr_left parts]
        by_cases hc' : c b'.recs = true
        · simp only [if_pos hc', mul_one]; exact ih hr h0
        · simp [if_neg hc']
      rw [Model.after_congr h1.tick fun b' h0 _ => step b' h0]
      obtain ⟨m, hm⟩ : ∃ m : ℕ, ∀ x ∈ r.visits, x.2.2 ≤ m := ⟨(r.visits.map (·.2.2)).sum, fun x hx => List.single_le_sum (by simp) _ (List.mem_map_of_mem hx)⟩
      have bounds : ∀ x ∈ r.visits, ∀ b, 0 ≤ F x b ∧ F x b ≤ m := fun x hx b' => by
        have := mean_bounds (M := M) (V := V) (resting := resting) (n := n) (bit fun r => c r && x.2.1 r) (.ends x.1.tick) q b'
        have hx' : (x.2.2 : ℝ) ≤ m := by exact_mod_cast hm x hx
        exact ⟨mul_nonneg (Nat.cast_nonneg _) this.1, by calc _ ≤ (x.2.2 : ℝ) * 1 := mul_le_mul_of_nonneg_left this.2 (Nat.cast_nonneg _)
          _ ≤ m := by rwa [mul_one]⟩
      have total : ∀ l : List (Straight × ((ℕ → Bool) → Bool) × ℕ), (∀ x ∈ l, ∀ b, 0 ≤ F x b ∧ F x b ≤ m) → ∀ b, 0 ≤ (l.map fun x => F x b).sum ∧ (l.map fun x => F x b).sum ≤ l.length * m := fun l => by
        induction l with
        | nil => intro _ b; simp
        | cons x l ih =>
          intro h b
          have h1 := h x (by simp) b
          have h2 := ih (fun y hy => h y (by simp [hy])) b
          simp only [List.map_cons, List.sum_cons, List.length_cons, Nat.cast_add, Nat.cast_one]
          constructor <;> linarith
      rw [Model.after_add (B := (r.begins : ℝ) * 1) (fun b' => ⟨mul_nonneg (Nat.cast_nonneg _) (bit c b').1, mul_le_mul_of_nonneg_left (bit c b').2 (Nat.cast_nonneg _)⟩) (total _ bounds),
        Model.after_mul, Model.after_sum _ bounds]
      congr 2
      refine List.map_congr_left fun x hx => ?_
      show M.after V resting n a.tick p b (fun b' => (x.2.2 : ℝ) * _) = _
      rw [Model.after_mul, Straight.then_tick]
      congr 1
      exact (Model.after_then h1 (visits_right r hr x hx).tick (bit fun r => c r && x.2.1 r)).symm
    -- both ways
    obtain ⟨m, hm⟩ := counter_most yes
    obtain ⟨k, hk⟩ := counter_most no
    have hy : ∀ b' : Branch, 0 ≤ (yes.counter b'.recs : ℝ) ∧ (yes.counter b'.recs : ℝ) ≤ m := fun b' => ⟨Nat.cast_nonneg _, by exact_mod_cast hm _⟩
    have hn : ∀ b' : Branch, 0 ≤ (no.counter b'.recs : ℝ) ∧ (no.counter b'.recs : ℝ) ≤ k := fun b' => ⟨Nat.cast_nonneg _, by exact_mod_cast hk _⟩
    rw [mean, Model.after_congr h1.tick (g := fun b' => (a.adds : ℝ) + ((if e b'.recs then yes.mean M V resting n q b' (fun b => (yes.counter b.recs : ℝ)) else 0) +
        if (!e b'.recs) = true then no.mean M V resting n q b' (fun b => (no.counter b.recs : ℝ)) else 0)) fun b' h0 _ => ?_]
    · have c1 : ∀ b' : Branch, 0 ≤ (if e b'.recs then yes.mean M V resting n q b' (fun b => (yes.counter b.recs : ℝ)) else 0) ∧
          (if e b'.recs then yes.mean M V resting n q b' (fun b => (yes.counter b.recs : ℝ)) else 0) ≤ m := fun b' => by
        split_ifs; exacts [mean_bounds hy yes q b', ⟨le_rfl, Nat.cast_nonneg _⟩]
      have c2 : ∀ b' : Branch, 0 ≤ (if (!e b'.recs) = true then no.mean M V resting n q b' (fun b => (no.counter b.recs : ℝ)) else 0) ∧
          (if (!e b'.recs) = true then no.mean M V resting n q b' (fun b => (no.counter b.recs : ℝ)) else 0) ≤ k := fun b' => by
        split_ifs; exacts [mean_bounds hn no q b', ⟨le_rfl, Nat.cast_nonneg _⟩]
      rw [Model.after_add (B := (a.adds : ℝ)) (B' := (m : ℝ) + k) (fun _ => ⟨Nat.cast_nonneg _, le_rfl⟩) (fun b' => ⟨add_nonneg (c1 b').1 (c2 b').1, add_le_add (c1 b').2 (c2 b').2⟩),
        Model.after_const h1.tick hb, Model.after_add c1 c2, one yes h3 (fun hr h0 => mean_visits yes hr h0) e h2,
        one no h4 (fun hr h0 => mean_visits no hr h0) (fun r => !e r) fun r r' h => congrArg (! ·) (h2 r r' h)]
      simp only [visits, List.map_cons, List.map_append, List.sum_cons, List.sum_append, List.map_map, List.cons_append]
      rw [add_assoc ((yes.begins : ℝ) * _)]
      rfl
    · have same : ∀ b'' : Branch, (∀ m < q.recs, b''.recs m = b'.recs m) → e b''.recs = e b'.recs := fun b'' hb => h2 _ _ hb
      by_cases he : e b'.recs = true
      · simp only [he, if_true, Bool.not_true, Bool.false_eq_true, if_false, add_zero]
        rw [mean_congr yes h3 (g := fun b => (a.adds : ℝ) + yes.counter b.recs) fun b'' _ hb'' => by rw [counter, same b'' hb'', if_pos he]; push_cast; rfl,
          mean_add (B := (a.adds : ℝ)) (fun _ => ⟨Nat.cast_nonneg _, le_rfl⟩) hy, mean_const _ yes h3 h0]
      · have he' : e b'.recs = false := by simpa using he
        simp only [he', Bool.false_eq_true, if_false, Bool.not_false, if_true, zero_add]
        rw [mean_congr no h4 (g := fun b => (a.adds : ℝ) + no.counter b.recs) fun b'' _ hb'' => by rw [counter, same b'' hb'', if_neg he]; push_cast; rfl,
          mean_add (B := (a.adds : ℝ)) (fun _ => ⟨Nat.cast_nonneg _, le_rfl⟩) hn, mean_const _ no h4 h0]

/-- **H-mean at every decision**: the mean of the counter is what the first part adds, plus, for each later part, what it adds times the probability that the run comes to it.  Each probability is about the circuit
before that part, which has no decisions. -/
theorem H_visits {r : Deciding} (right : r.Right n { recs := start.length }) (hψ : norm n ψ ≠ 0) :
    r.expect M V resting n start ψ r.counter = r.begins + (r.visits.map fun x => (x.2.2 : ℝ) * (Deciding.ends x.1.tick).chance M V resting n start ψ [] fun r _ => x.2.1 r = true).sum := by
  rw [expect, mean_visits r right hψ]
  congr 2
  refine List.map_congr_left fun x hx => ?_
  congr 1
  exact mean_congr _ (visits_right r right x hx).tick fun b h0 _ => (holdsIn_results (φ := fun r => x.2.1 r = true) h0).symm

end Deciding
end LogicalQ.Noise
