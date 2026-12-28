import LerProof.EveryLayers
import LerProof.EveryPieces
/-!
# Independent flips in the noise of a memory

The noise SD6 of `memory d r a b` flips every data qubit in each of the `r + 1` layers of changes with at least the
probability `2 p / 3`, and these flips are independent of each other and of all that happens besides (`memory_shakes`).
This is what a lower end needs: the other errors only make it harder for the decoder.
-/
namespace LerProof.Memory
open DecoderProof Track

variable (d den : Nat) (view : (Nat → Bool) → Nat) (R : Nat → Nat)

/-- **Independent flips in the noise of the operations `ops`, which are the last ones.**  One more `X` on the qubit at `q`
flips `F q`, one more `Z` flips nothing.  What is seen in the end is what the difference `s` at this point makes, and the
flips `fs`, and something else (`μ`) that is independent of them. -/
def Shakes (ops : List Op) (F : Cell → Nat) (fs : List (Rat × Nat)) : Prop :=
  Tracks (fun s => view (Sweep.finish ops s).m) (fun n => F (seat d n)) (fun _ => 0) R ∧
    ∃ μ : List (Rat × Nat), (∀ a ∈ μ, 0 ≤ a.1) ∧ rsum μ (·.1) = 1 ∧ ∀ (g : Nat → Rat) (s : PauliFrame),
      outcome den (fun s => g (view s.m)) ops s = rsum μ fun a => a.1 * flipping fs fun v => g (view (Sweep.finish ops s).m ^^^ (a.2 ^^^ v))

/-- What the faults of one operation flip, each with its probability. -/
def options (X Z R : Nat → Nat) (den : Nat) : List Fault → Rat → List (Rat × Nat)
  | [], rest => [(rest, 0)]
  | a :: l, rest => ((a.p : Rat) / den, effect X Z R a) :: options X Z R den l (rest - (a.p : Rat) / den)

variable {d den view R} {ops : List Op} {F : Cell → Nat} {fs : List (Rat × Nat)}

private theorem options_sum {V : PauliFrame → Nat} {X Z R : Nat → Nat} (tr : Tracks V X Z R) (h : Nat → Rat) (s : PauliFrame) (l : List Fault) (rest : Rat) :
    oneOf den (fun s => h (V s)) s l rest = rsum (options X Z R den l rest) fun b => b.1 * h (V s ^^^ b.2) := by
  induction l generalizing rest with
  | nil => simp only [oneOf, options, rsum_cons, rsum_nil, Nat.xor_zero, Rat.add_zero]
  | cons a l ih => rw [oneOf, options, rsum_cons, ih, tr.hit]

private theorem options_mass {X Z R : Nat → Nat} (l : List Fault) (rest : Rat) : rsum (options X Z R den l rest) (·.1) = rest := by
  induction l generalizing rest with
  | nil => simp only [options, rsum_cons, rsum_nil, Rat.add_zero]
  | cons a l ih => rw [options, rsum_cons, ih]; grind

private theorem options_nonneg {X Z R : Nat → Nat} (l : List Fault) {rest : Rat} (small : (((l.map Fault.p).sum : Nat) : Rat) / den ≤ rest) :
    ∀ b ∈ options X Z R den l rest, 0 ≤ b.1 := by
  induction l generalizing rest with
  | nil =>
    intro b hb
    rw [List.mem_singleton.1 hb]
    exact Rat.le_trans (ratio_nonneg _ _) small
  | cons a l ih =>
    rw [List.map_cons, List.sum_cons, Rat.natCast_add, Rat.div_def, Rat.add_mul, ← Rat.div_def, ← Rat.div_def] at small
    exact List.forall_mem_cons.2 ⟨ratio_nonneg _ _, ih (by grind)⟩

private theorem part_le_one {p : Nat} (small : p ≤ den) : (p : Rat) / den ≤ 1 := by
  by_cases z : den = 0
  · subst z
    rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.div_def, Rat.inv_zero, Rat.mul_zero]; decide
  · have pos : (0 : Rat) < den := by exact_mod_cast Nat.pos_of_ne_zero z
    have := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 small) (Rat.le_of_lt (Rat.inv_pos.2 pos))
    rwa [Rat.mul_inv_cancel _ (Rat.ne_of_gt pos), ← Rat.div_def] at this

namespace Shakes

theorem nil (hv : Views R view) : Shakes d den view R [] (fun _ => 0) [] :=
  ⟨⟨fun _ _ => (Nat.xor_zero _).symm, fun _ _ => (Nat.xor_zero _).symm, fun s => hv s.m⟩, [(1, 0)],
    fun a ha => by rw [List.mem_singleton.1 ha]; exact (by decide : (0 : Rat) ≤ 1), by rw [rsum_cons, rsum_nil, Rat.add_zero], fun g s => by
      simp only [outcome, flipping, rsum_cons, rsum_nil, Rat.one_mul, Rat.add_zero, Nat.xor_zero]; rfl⟩

theorem through (fs : List (Rat × Nat)) : Through d R fun ops F => Shakes d den view R ops F fs where
  gate := fun {ops F F' op} ⟨tr, μ, nonneg, one, law⟩ hop x z => by
    refine ⟨by have := tr.before op; rwa [funext x, funext z] at this, μ, nonneg, one, fun g s => ?_⟩
    have : outcome den (fun s => g (view s.m)) (op :: ops) s = outcome den (fun s => g (view s.m)) ops (op.spread s) := by
      cases op <;> first | rfl | exact absurd rfl (hop _)
    rw [this, law]; rfl

/-- What an operation with noise does before the others. -/
private theorem noisy (h : Shakes d den view R ops F fs) (l : List Fault) :
    ∃ μ : List (Rat × Nat), (∀ a ∈ μ, 0 ≤ a.1) ∧ rsum μ (·.1) = 1 ∧
      Tracks (fun s => view (Sweep.finish (.noise l :: ops) s).m) (fun n => F (seat d n)) (fun _ => 0) R ∧
      ∀ (g : Nat → Rat) (s : PauliFrame), outcome den (fun s => g (view s.m)) (.noise l :: ops) s =
        rsum (options (fun n => F (seat d n)) (fun _ => 0) R den l 1) fun b => b.1 *
          rsum μ fun a => a.1 * flipping fs fun v => g (view (Sweep.finish (.noise l :: ops) s).m ^^^ b.2 ^^^ (a.2 ^^^ v)) := by
  obtain ⟨tr, μ, nonneg, one, law⟩ := h
  refine ⟨μ, nonneg, one, tr, fun g s => ?_⟩
  show oneOf den (outcome den (fun s => g (view s.m)) ops) s l 1 = _
  rw [show outcome den (fun s => g (view s.m)) ops = _ from funext (law g)]
  exact options_sum tr (fun u => rsum μ fun a => a.1 * flipping fs fun v => g (u ^^^ (a.2 ^^^ v))) s l 1

/-- **Noise may be forgotten.** -/
theorem drop (h : Shakes d den view R ops F fs) {l : List Fault} (small : (l.map Fault.p).sum ≤ den) : Shakes d den view R (.noise l :: ops) F fs := by
  obtain ⟨μ, nonneg, one, tr, law⟩ := h.noisy l
  refine ⟨tr, Loses.plus (options (fun n => F (seat d n)) (fun _ => 0) R den l 1) μ, Loses.plus_nonneg (options_nonneg l (part_le_one small)) nonneg, ?_, fun g s => ?_⟩
  · have := Loses.rsum_plus (options (fun n => F (seat d n)) (fun _ => 0) R den l 1) μ fun _ => 1
    simp only [Rat.mul_one, one, options_mass] at this; exact this
  · rw [law, Loses.rsum_plus _ _ fun u => flipping fs fun v => g (view (Sweep.finish (.noise l :: ops) s).m ^^^ (u ^^^ v))]
    simp only [Nat.xor_assoc]

/-- **An operation that flips `E` with a probability `ρ` flips it with every smaller probability `q`**, and then once more with the probability `θ`. -/
theorem keep (h : Shakes d den view R ops F fs) {l : List Fault} {E : Nat} {ρ q θ : Rat} (θ₀ : 0 ≤ θ) (θ₁ : θ ≤ 1) (is : ρ = q + θ * (1 - 2 * q))
    (acts : ∀ (f : Nat → Rat), rsum (options (fun n => F (seat d n)) (fun _ => 0) R den l 1) (fun b => b.1 * f b.2) = ρ * f E + (1 - ρ) * f 0) :
    Shakes d den view R (.noise l :: ops) F ((q, E) :: fs) := by
  obtain ⟨μ, nonneg, one, tr, law⟩ := h.noisy l
  have two : ∀ a ∈ [((1 : Rat) - θ, 0), (θ, E)], 0 ≤ a.1 := by
    intro a ha
    simp only [List.mem_cons, List.not_mem_nil, or_false] at ha
    rcases ha with rfl | rfl
    · show 0 ≤ 1 - θ; grind
    · exact θ₀
  refine ⟨tr, Loses.plus [(1 - θ, 0), (θ, E)] μ, Loses.plus_nonneg two nonneg, ?_, fun g s => ?_⟩
  · have := Loses.rsum_plus [(1 - θ, 0), (θ, E)] μ fun _ => 1
    simp only [Rat.mul_one, one, rsum_cons, rsum_nil] at this
    rw [this]; grind
  · let u := view (Sweep.finish (.noise l :: ops) s).m
    let H : Nat → Rat := fun x => rsum μ fun a => a.1 * flipping fs fun v => g (u ^^^ (x ^^^ (a.2 ^^^ v)))
    have left : outcome den (fun s => g (view s.m)) (.noise l :: ops) s = ρ * H E + (1 - ρ) * H 0 := by
      rw [law, ← acts H]
      exact rsum_congr fun b _ => by simp only [H, u, Nat.xor_assoc]
    have right (x : Nat) : rsum μ (fun a => a.1 * flipping ((q, E) :: fs) fun v => g (u ^^^ (x ^^^ a.2 ^^^ v))) = q * H (x ^^^ E) + (1 - q) * H x := by
      simp only [H]
      rw [← rsum_mul, ← rsum_mul, ← rsum_add]
      refine rsum_congr fun a _ => ?_
      have move (v : Nat) : x ^^^ a.2 ^^^ (E ^^^ v) = x ^^^ E ^^^ (a.2 ^^^ v) := by
        rw [Nat.xor_assoc, Nat.xor_assoc, ← Nat.xor_assoc a.2, Nat.xor_comm a.2, Nat.xor_assoc]
      simp only [flipping, move, Nat.xor_assoc]; grind
    rw [left, Loses.rsum_plus _ _ fun x => flipping ((q, E) :: fs) fun v => g (u ^^^ (x ^^^ v))]
    simp only [rsum_cons, rsum_nil, right, Nat.zero_xor, Nat.xor_self]
    rw [is]; grind

/-- Layers of noise that are forgotten. -/
theorem drops {α : Type} {l : List α} {faults : α → List Fault} (h : Shakes d den view R ops F fs) (small : ∀ x ∈ l, ((faults x).map Fault.p).sum ≤ den) :
    Shakes d den view R (l.map (fun x => .noise (faults x)) ++ ops) F fs := by
  induction l with
  | nil => exact h
  | cons x l ih => exact (ih fun y hy => small y (.tail _ hy)).drop (small x (.head _))

/-- A layer of noise that flips `E x` for each of its operations. -/
theorem keeps {α : Type} {l : List α} {faults : α → List Fault} {E : α → Nat} {ρ q θ : Rat} (h : Shakes d den view R ops F fs)
    (θ₀ : 0 ≤ θ) (θ₁ : θ ≤ 1) (is : ρ = q + θ * (1 - 2 * q))
    (acts : ∀ x ∈ l, ∀ (f : Nat → Rat), rsum (options (fun n => F (seat d n)) (fun _ => 0) R den (faults x) 1) (fun b => b.1 * f b.2) = ρ * f (E x) + (1 - ρ) * f 0) :
    Shakes d den view R (l.map (fun x => .noise (faults x)) ++ ops) F (l.map (fun x => (q, E x)) ++ fs) := by
  induction l with
  | nil => exact h
  | cons x l ih => exact (ih fun y hy => acts y (.tail _ hy)).keep θ₀ θ₁ is (acts x (.head _))

end Shakes

/-- An error `X`. -/
theorem flipX_options {p : Nat} {q : Cell} (hq : q.1 ≤ 2 * d) (f : Nat → Rat) :
    rsum (options (fun n => F (seat d n)) (fun _ => 0) R den [⟨p, [num d q], [], []⟩] 1) (fun b => b.1 * f b.2) =
      (p : Rat) / den * f (F q) + (1 - (p : Rat) / den) * f 0 := by
  simp only [options, effect, combine, seat_num hq, Nat.xor_zero, rsum_cons, rsum_nil, Rat.add_zero]

/-- The errors on one qubit: two of three have an `X`. -/
theorem depolarize1_options {p : Nat} {q : Cell} (hq : q.1 ≤ 2 * d) (f : Nat → Rat) :
    rsum (options (fun n => F (seat d n)) (fun _ => 0) R den [⟨p, [num d q], [], []⟩, ⟨p, [num d q], [num d q], []⟩, ⟨p, [], [num d q], []⟩] 1)
      (fun b => b.1 * f b.2) = 2 * ((p : Rat) / den) * f (F q) + (1 - 2 * ((p : Rat) / den)) * f 0 := by
  simp only [options, effect, combine, seat_num hq, Nat.xor_zero, rsum_cons, rsum_nil, Rat.add_zero]; grind

end LerProof.Memory
