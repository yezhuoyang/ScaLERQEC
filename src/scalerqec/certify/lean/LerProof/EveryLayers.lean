import LerProof.EveryResults
/-!
# The layers of gates of a memory

What one more `X` flips before each layer of `memory d r a b` that has no noise.  The layers are the same for every statement
that goes through one gate (`Through`): for the errors of the steps (`EveryLoads`), and for independent flips (`EveryShakes`).
-/
namespace LerProof.Memory
open DecoderProof Track

variable {d r a b t s : Nat}

theorem right {q : Cell} (h : Data d q ∨ CheckZ d q ∨ CheckX d q) : q.1 ≤ 2 * d := (mem_board.1 (mem_board_of h)).1
theorem right_Z {q : Cell} (h : q ∈ checksZ d) : q.1 ≤ 2 * d := right (.inr (.inl (mem_checksZ.1 h)))
theorem right_X {q : Cell} (h : q ∈ checksX d) : q.1 ≤ 2 * d := right (.inr (.inr (mem_checksX.1 h)))
theorem right_data {q : Cell} (h : q ∈ datas d) : q.1 ≤ 2 * d := right (.inl (mem_datas.1 h))

/-- What an `X` flips after the last step of a round is what it flips before the first step of the next round, apart from the
checks `Z`, which are measured in between. -/
theorem flip_next {q : Cell} (h : ¬ CheckZ d q) : flip d r t 4 q = flip d r (t + 1) 0 q := by
  by_cases h₁ : Data d q
  · rcases data_or h₁ with m | m
    · rw [flip_A h₁ m, flip_A h₁ m]; rfl
    · rw [flip_B h₁ m, flip_B h₁ m]; rfl
  by_cases h₂ : CheckX d q
  · rw [(flip_X h₂).1, (flip_X h₂).2.2.2.2]
  · rw [flip_none h₁ h h₂, flip_none h₁ h h₂]

theorem checks_datas_nodup : (checksZ d ++ datas d).Nodup := List.nodup_append.2 ⟨checksZ_nodup, datas_nodup, fun q h q' h' e => by
  subst e; exact not_data_Z (mem_checksZ.1 h) (mem_datas.1 h')⟩

/-- What one more `X` flips before the preparation of the checks. -/
def flipData (d r : Nat) (q : Cell) : Nat := if CheckZ d q then 0 else flip d r 0 0 q

namespace Through
variable {P : List Op → (Cell → Nat) → Prop} (T : Through d (memory d r a b).turns P) {ops : List Op}
include T

/-- The gates of step `s`. -/
theorem step (hd : 0 < d) (hs : s < 4) (h : P ops (flip d r t (s + 1))) :
    P ((Memory.gates d s).map (fun g => .CX (num d g.1) (num d g.2)) ++ ops) (flip d r t s) :=
  T.gates gates_nodup gates_here gates_once gates_apart (flip_on hs) (flip_off hd hs) h

/-- The checks `Z` between two rounds. -/
theorem betweenZ (odd : d % 2 = 1) (ht : t < r) (h : P ops (flip d r (t + 1) 0)) :
    P ((checksZ d).flatMap (fun q => [.M (num d q) (result d t q), .R (num d q)]) ++ ops) (flip d r t 4) :=
  each checksZ_nodup (fun q hq {ops G G'} e e' off now => by
    refine T.m (F := fun q' => if q' = q then 0 else G q') _ (right_Z hq) ?_ (fun q' h => by show G' q' = if q' = q then 0 else G q'; rw [if_neg h, off q' h])
      (T.r (right_Z hq) (if_pos rfl) (fun q' h => if_neg h) now)
    show G' q = (if q = q then 0 else G q) ^^^ _
    rw [if_pos rfl, Nat.zero_xor, e', turns_Z odd ht (mem_checksZ.1 hq), flip_Z (mem_checksZ.1 hq)])
    (fun q hq => flip_next fun h => hq (mem_checksZ.2 h)) h

omit T in
/-- Operations on the checks `X`, where an `X` flips nothing. -/
private theorem onX {B : Cell → List Op} (h : P ops (flip d r t 4))
    (one : ∀ q ∈ checksX d, ∀ {ops : List Op} {G : Cell → Nat}, G q = 0 → P ops G → P (B q ++ ops) G) :
    P ((checksX d).flatMap B ++ ops) (flip d r t 4) :=
  each checksX_nodup (fun q hq {ops G G'} e e' off now => by
    have zero : flip d r t 4 q = 0 := (flip_X (mem_checksX.1 hq)).2.2.2.2
    have same : G' = G := funext fun q' => by
      by_cases h : q' = q
      · rw [h, e, e']
      · exact off q' h
    exact same ▸ one q hq (e.trans zero) now) (fun _ _ => rfl) h

/-- The checks `X` between two rounds. -/
theorem betweenX (odd : d % 2 = 1) (h : P ops (flip d r t 4)) :
    P ((checksX d).flatMap (fun q => [.H (num d q), .M (num d q) (result d t q), .R (num d q), .H (num d q)]) ++ ops) (flip d r t 4) :=
  onX h fun q hq {ops G} g now => T.basis (right_X hq) g (T.m _ (right_X hq) (by rw [turns_X odd (mem_checksX.1 hq), Nat.xor_zero])
    (fun _ _ => rfl) (T.r (right_X hq) g (fun _ _ => rfl) (T.basis (right_X hq) g now)))

/-- The last measurement of the checks `X`. -/
theorem finishX (odd : d % 2 = 1) (h : P ops (flip d r t 4)) :
    P ((checksX d).flatMap (fun q => [.H (num d q), .M (num d q) (result d t q), .H (num d q)]) ++ ops) (flip d r t 4) :=
  onX h fun q hq {ops G} g now => T.basis (right_X hq) g (T.m _ (right_X hq) (by rw [turns_X odd (mem_checksX.1 hq), Nat.xor_zero])
    (fun _ _ => rfl) (T.basis (right_X hq) g now))

/-- The last measurement of the checks `Z` and of the data. -/
theorem finishZ (odd : d % 2 = 1) (ht : t + 1 = r) (h : P [] fun _ => 0) :
    P ((checksZ d ++ datas d).map fun q => .M (num d q) (result d t q)) (flip d r t 4) := by
  have := each (P := P) (l := checksZ d ++ datas d) (F := fun _ => 0) (F' := flip d r t 4) (B := fun q => [.M (num d q) (result d t q)]) checks_datas_nodup
    (fun q hq {ops G G'} e e' off now => by
      have cases := (List.mem_append.1 hq).imp mem_checksZ.1 mem_datas.1
      refine T.m _ (right (cases.elim (fun h => .inr (.inl h)) .inl)) ?_ off now
      rw [e, e', Nat.zero_xor]
      rcases cases with h | h
      · rw [turns_Z odd (by omega) h, flip_Z h]
      · obtain rfl : t = r - 1 := by omega
        rw [turns_data odd (by omega) h])
    (fun q hq => by
      have h₁ : ¬ Data d q := fun h => hq (List.mem_append.2 (.inr (mem_datas.2 h)))
      have h₂ : ¬ CheckZ d q := fun h => hq (List.mem_append.2 (.inl (mem_checksZ.2 h)))
      by_cases h₃ : CheckX d q
      · exact (flip_X h₃).2.2.2.2
      · exact flip_none h₁ h₂ h₃) h
  rwa [← List.map_eq_flatMap, List.append_nil] at this

/-- The preparation of the checks `Z`. -/
theorem startZ (h : P ops (flip d r 0 0)) : P ((checksZ d).map (fun q => .R (num d q)) ++ ops) (flipData d r) := by
  rw [List.map_eq_flatMap]
  exact each checksZ_nodup (fun q hq {ops G G'} e e' off now => T.r (right_Z hq) (e'.trans (if_pos (mem_checksZ.1 hq))) off now)
    (fun q hq => if_neg fun h => hq (mem_checksZ.2 h)) h

/-- The preparation of the checks `X`. -/
theorem startX (h : P ops (flipData d r)) : P ((checksX d).flatMap (fun q => [.R (num d q), .H (num d q)]) ++ ops) (flipData d r) :=
  each checksX_nodup (fun q hq {ops G G'} e e' off now => by
    have zero : flipData d r q = 0 := by rw [flipData, if_neg (not_Z_X (mem_checksX.1 hq)), (flip_X (mem_checksX.1 hq)).1]
    exact T.r (right_X hq) (e'.trans zero) off (T.basis (right_X hq) (e.trans zero) now)) (fun _ _ => rfl) h

/-- The preparation of the data, before which an `X` flips nothing on them. -/
theorem startData (h : P ops (flipData d r)) :
    P ((datas d).map (fun q => .R (num d q)) ++ ops) fun q => if Data d q then 0 else flipData d r q := by
  rw [List.map_eq_flatMap]
  exact each datas_nodup (fun q hq {ops G G'} e e' off now => T.r (right_data hq) (e'.trans (if_pos (mem_datas.1 hq))) off now)
    (fun q hq => if_neg fun h => hq (mem_datas.2 h)) h

end Through

end LerProof.Memory
