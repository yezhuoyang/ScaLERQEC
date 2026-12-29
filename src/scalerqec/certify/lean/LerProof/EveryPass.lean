import LerProof.EveryMemory
import LerProof.Track
/-!
# Going backwards through layers of gates

A memory consists of layers: a gate, a preparation, a measurement or noise at each of many different places.  `Follows` says
what is known about the operations from some point to the end: what one more `X` at each place flips, that one more `Z` flips
nothing, and how likely the errors of each edge are at most.

The rules for layers of gates (`gates`, `each`) hold for every statement that goes through one gate (`Through`).
-/
namespace LerProof.Memory
open DecoderProof Track

/-! ## Places and numbers -/

/-- The place of the qubit with number `n`. -/
def seat (d n : Nat) : Cell := (n % (2 * d + 1), n / (2 * d + 1))

theorem num_seat (d n : Nat) : num d (seat d n) = n := Nat.div_add_mod' n (2 * d + 1)

theorem seat_num {d : Nat} {q : Cell} (h : q.1 ≤ 2 * d) : seat d (num d q) = q := by
  obtain ⟨x, y⟩ := q
  have h : x < 2 * d + 1 := Nat.lt_succ_of_le h
  simp only [seat, num]
  rw [Nat.mul_comm, Nat.mul_add_mod, Nat.mod_eq_of_lt h, Nat.mul_add_div (by omega), Nat.div_eq_of_lt h, Nat.add_zero]

theorem seat_eq {d n : Nat} {q : Cell} (h : q.1 ≤ 2 * d) : n = num d q ↔ seat d n = q :=
  ⟨fun e => e ▸ seat_num h, fun e => e ▸ (num_seat d n).symm⟩

/-! ## Through the gates -/

/-- The statement `P ops F` goes through every gate, where `F q` is what one more `X` on the qubit at `q` flips before the
operations `ops`, which are the last ones, and one more `Z` flips nothing. -/
structure Through (d : Nat) (R : Nat → Nat) (P : List Op → (Cell → Nat) → Prop) : Prop where
  gate : ∀ {ops : List Op} {F F' : Cell → Nat} {op : Op}, P ops F → (∀ l, op ≠ .noise l) →
    (∀ n, bitsBefore (fun n => F (seat d n)) (fun _ => 0) R op n = F' (seat d n)) →
    (∀ n, phasesBefore (fun n => F (seat d n)) (fun _ => 0) op n = 0) → P (op :: ops) F'

namespace Through
variable {d : Nat} {R : Nat → Nat} {P : List Op → (Cell → Nat) → Prop} (T : Through d R P) {ops : List Op} {F F' : Cell → Nat}
include T

theorem cx {c t : Cell} (hc : c.1 ≤ 2 * d) (ht : t.1 ≤ 2 * d) (on : F' c = F c ^^^ F t) (off : ∀ q, q ≠ c → F' q = F q)
    (h : P ops F) : P (.CX (num d c) (num d t) :: ops) F' := by
  refine T.gate h nofun (fun n => ?_) fun n => ?_
  · simp only [bitsBefore, seat_num hc, seat_num ht]
    split
    · next e => rw [(seat_eq hc).1 e, on]
    · next e => exact (off _ fun e' => e ((seat_eq hc).2 e')).symm
  · simp only [phasesBefore, Nat.xor_self, ite_self]

/-- A basis change on a qubit where `X` flips nothing. -/
theorem basis {c : Cell} (hc : c.1 ≤ 2 * d) (zero : F c = 0) (h : P ops F) :
    P (.H (num d c) :: ops) F := by
  refine T.gate h nofun (fun n => ?_) fun n => ?_
  · simp only [bitsBefore]
    split
    · next e => rw [(seat_eq hc).1 e, zero]
    · rfl
  · simp only [phasesBefore, seat_num hc, zero, ite_self]

/-- A preparation. -/
theorem r {c : Cell} (hc : c.1 ≤ 2 * d) (on : F' c = 0) (off : ∀ q, q ≠ c → F' q = F q) (h : P ops F) :
    P (.R (num d c) :: ops) F' := by
  refine T.gate h nofun (fun n => ?_) fun n => ?_
  · simp only [bitsBefore]
    split
    · next e => rw [(seat_eq hc).1 e, on]
    · next e => exact (off _ fun e' => e ((seat_eq hc).2 e')).symm
  · simp only [phasesBefore, ite_self]

/-- A measurement. -/
theorem m {c : Cell} (i : Nat) (hc : c.1 ≤ 2 * d) (on : F' c = F c ^^^ R i) (off : ∀ q, q ≠ c → F' q = F q)
    (h : P ops F) : P (.M (num d c) i :: ops) F' := by
  refine T.gate h nofun (fun n => ?_) fun n => ?_
  · simp only [bitsBefore, seat_num hc]
    split
    · next e => rw [(seat_eq hc).1 e, on]
    · next e => exact (off _ fun e' => e ((seat_eq hc).2 e')).symm
  · simp only [phasesBefore]

/-- **A layer of gates.**  No qubit has two gates. -/
theorem gates {l : List (Cell × Cell)} (nodup : l.Nodup) (here : ∀ g ∈ l, g.1.1 ≤ 2 * d ∧ g.2.1 ≤ 2 * d)
    (once : ∀ g ∈ l, ∀ g' ∈ l, g.1 = g'.1 → g = g') (apart : ∀ g ∈ l, ∀ g' ∈ l, g.2 ≠ g'.1)
    (on : ∀ g ∈ l, F' g.1 = F g.1 ^^^ F g.2) (off : ∀ q, (∀ g ∈ l, q ≠ g.1) → F' q = F q)
    (h : P ops F) :
    P (l.map (fun g => .CX (num d g.1) (num d g.2)) ++ ops) F' := by
  induction l generalizing F' with
  | nil => exact funext (fun q => off q nofun) ▸ h
  | cons g l ih =>
    obtain ⟨new, nodup⟩ := List.nodup_cons.1 nodup
    have fresh : ∀ g' ∈ l, g'.1 ≠ g.1 := fun g' hg' e => new (once g' (.tail _ hg') g (.head _) e ▸ hg')
    have rest := ih (F' := fun q => if q = g.1 then F g.1 else F' q) nodup (fun g' hg' => here g' (.tail _ hg'))
      (fun g' hg' g'' hg'' => once g' (.tail _ hg') g'' (.tail _ hg'')) (fun g' hg' g'' hg'' => apart g' (.tail _ hg') g'' (.tail _ hg''))
      (fun g' hg' => by simp only [if_neg (fresh g' hg')]; exact on g' (.tail _ hg'))
      (fun q hq => by
        show (if q = g.1 then F g.1 else F' q) = F q
        split
        · next e => rw [e]
        · next e => exact off q (List.forall_mem_cons.2 ⟨e, hq⟩))
    refine T.cx (here g (.head _)).1 (here g (.head _)).2 ?_ (fun q hq => ?_) rest
    rotate_left
    · simp only [if_neg hq]
    have other : g.2 ≠ g.1 := apart g (.head _) g (.head _)
    simp only [if_neg other, if_true]
    rw [on g (.head _), off g.2 fun g' hg' => apart g (.head _) g' hg']

omit T in
/-- **The same operations at each of many places.** -/
theorem each {l : List Cell} (nodup : l.Nodup) {B : Cell → List Op}
    (one : ∀ q ∈ l, ∀ {ops : List Op} {G G' : Cell → Nat}, G q = F q → G' q = F' q → (∀ q', q' ≠ q → G' q' = G q') →
      P ops G → P (B q ++ ops) G')
    (off : ∀ q, q ∉ l → F' q = F q) (h : P ops F) :
    P (l.flatMap B ++ ops) F' := by
  induction l generalizing F' with
  | nil => exact funext (fun q => off q nofun) ▸ h
  | cons q l ih =>
    obtain ⟨new, nodup⟩ := List.nodup_cons.1 nodup
    have rest := ih (F' := fun q' => if q' = q then F q else F' q') nodup
      (fun q' hq' {_ _ _} e e' => one q' (.tail _ hq') e (e'.trans (if_neg fun same => by subst same; exact new hq')))
      (fun q' hq' => by
        show (if q' = q then F q else F' q') = F q'
        split
        · next e => rw [e]
        · next e => exact off q' fun h => (List.mem_cons.1 h).elim e hq')
    rw [List.flatMap_cons, List.append_assoc]
    exact one q (.head _) (if_pos rfl) rfl (fun q' hq' => by simp only [if_neg hq']) rest

end Through

/-! ## The rules -/

/-- `w` if the errors are on edge `i`. -/
def hit (w : Nat) (e : Option Nat) (i : Nat) : Nat := if e = some i then w else 0

theorem hit_mul (k w : Nat) (e : Option Nat) (i : Nat) : hit (k * w) e i = k * hit w e i := by unfold hit; split <;> simp

theorem hit_add (v w : Nat) (e : Option Nat) (i : Nat) : hit (v + w) e i = hit v e i + hit w e i := by unfold hit; split <;> simp

variable (d den : Nat) (view : (Nat → Bool) → Nat) (names : List Nat) (R : Nat → Nat)

/-- **What is known about the operations `ops`, which are the last ones**: one more `X` on the qubit at `q` flips `F q`, one more
`Z` flips nothing, and the errors of edge `i` have the numerators `L i` or less together. -/
def Follows (ops : List Op) (F : Cell → Nat) (L : Nat → Nat) : Prop :=
  ∃ cs, Tail den view names R ops (fun n => F (seat d n)) (fun _ => 0) cs ∧ ∀ i, load i cs ≤ L i

variable {d den view names R} {ops : List Op} {F F' : Cell → Nat} {L L' : Nat → Nat}

namespace Follows

theorem nil (hv : Views R view) : Follows d den view names R [] (fun _ => 0) fun _ => 0 := ⟨[], .nil hv, fun _ => Nat.le_refl _⟩

theorem mono (h : Follows d den view names R ops F L) (le : ∀ i, L i ≤ L' i) : Follows d den view names R ops F L' :=
  have ⟨cs, t, l⟩ := h
  ⟨cs, t, fun i => Nat.le_trans (l i) (le i)⟩

theorem congr (h : Follows d den view names R ops F L) (same : ∀ q, F' q = F q) : Follows d den view names R ops F' L :=
  funext same ▸ h

/-- What is known goes through every gate. -/
theorem through (L : Nat → Nat) : Through d R fun ops F => Follows d den view names R ops F L where
  gate := fun ⟨cs, t, l⟩ hop x z => ⟨cs, by have := t.gate hop; rwa [funext x, funext z] at this, l⟩

/-- **A layer of noise.**  Each of the noisy operations adds its errors to the accounts of the edges. -/
theorem noise {α : Type} {l : List α} {faults : α → List Fault} {w : α → Nat → Nat} (h : Follows d den view names R ops F L)
    (one : ∀ x ∈ l, ∃ c, Acts names (fun n => F (seat d n)) (fun _ => 0) R (faults x) c ∧ mass c ≤ den ∧ ∀ i, share i c ≤ w x i) :
    Follows d den view names R (l.map (fun x => .noise (faults x)) ++ ops) F fun i => (l.map (w · i)).sum + L i := by
  induction l with
  | nil => exact h.mono fun i => by simp
  | cons x l ih =>
    obtain ⟨cs, t, le⟩ := ih fun x' hx' => one x' (.tail _ hx')
    obtain ⟨c, acts, small, pays⟩ := one x (.head _)
    refine ⟨c :: cs, t.noise acts small, fun i => ?_⟩
    simp only [load, List.map_cons, List.sum_cons, Nat.add_assoc]
    exact Nat.add_le_add (pays i) (le i)

end Follows

/-! ## The noise of the model -/

section
variable {p : Nat} {q q' : Cell} {e e' e'' : Option Nat}

/-- An error `X`. -/
theorem flipX_acts (hq : q.1 ≤ 2 * d) (does : Does names (F q) e) (small : p ≤ den) :
    ∃ c, Acts names (fun n => F (seat d n)) (fun _ => 0) R [⟨p, [num d q], [], []⟩] c ∧ mass c ≤ den ∧ ∀ i, share i c ≤ hit p e i := by
  have one : effect (fun n => F (seat d n)) (fun _ => 0) R ⟨p, [num d q], [], []⟩ = F q := by
    simp only [effect, combine, seat_num hq, Nat.xor_zero]
  exact ⟨_, .cons (one ▸ does) .nil, by simp only [mass]; omega, fun i => by simp only [share, hit]; omega⟩

/-- An error `Z` flips nothing. -/
theorem flipZ_acts (small : p ≤ den) :
    ∃ c, Acts names (fun n => F (seat d n)) (fun _ => 0) R [⟨p, [], [num d q], []⟩] c ∧ mass c ≤ den ∧ ∀ i, share i c ≤ 0 := by
  have none : effect (fun n => F (seat d n)) (fun _ => 0) R ⟨p, [], [num d q], []⟩ = 0 := by simp only [effect, combine, Nat.xor_zero]
  exact ⟨[(p, .none)], .cons (by rw [none]; exact Does.nothing names) .nil, by simp only [mass]; omega, fun i => by simp [share]⟩

/-- The errors on one qubit: two of three have an `X`. -/
theorem one_acts (hq : q.1 ≤ 2 * d) (does : Does names (F q) e) (small : 3 * p ≤ den) :
    ∃ c, Acts names (fun n => F (seat d n)) (fun _ => 0) R
      [⟨p, [num d q], [], []⟩, ⟨p, [num d q], [num d q], []⟩, ⟨p, [], [num d q], []⟩] c ∧ mass c ≤ den ∧
        ∀ i, share i c ≤ hit (2 * p) e i := by
  have eff (x : List Nat) (z : List Nat) (hz : z = [] ∨ z = [num d q]) :
      effect (fun n => F (seat d n)) (fun _ => 0) R ⟨p, x, z, []⟩ = combine (fun n => F (seat d n)) 0 x := by
    rcases hz with rfl | rfl <;> simp only [effect, combine, Nat.xor_zero]
  have one : combine (fun n => F (seat d n)) 0 [num d q] = F q := by simp only [combine, seat_num hq, Nat.xor_zero]
  refine ⟨_, .cons (e := e) (by rw [eff _ _ (.inl rfl), one]; exact does) (.cons (e := e) (by rw [eff _ _ (.inr rfl), one]; exact does)
    (.cons (e := none) (by rw [eff _ _ (.inr rfl)]; exact Does.nothing names) .nil)), by simp only [mass]; omega, fun i => ?_⟩
  simp only [share, hit]; split <;> simp <;> omega

/-- The errors on two qubits: four of fifteen have an `X` on the first one only, four on the second one only, and four on
both. -/
theorem two_acts (hq : q.1 ≤ 2 * d) (hq' : q'.1 ≤ 2 * d) (does : Does names (F q) e) (does' : Does names (F q') e')
    (both : Does names (F q ^^^ F q') e'') (small : 15 * p ≤ den) :
    ∃ c, Acts names (fun n => F (seat d n)) (fun _ => 0) R [
      ⟨p, [num d q'], [], []⟩, ⟨p, [num d q'], [num d q'], []⟩, ⟨p, [], [num d q'], []⟩,
      ⟨p, [num d q], [], []⟩, ⟨p, [num d q, num d q'], [], []⟩, ⟨p, [num d q, num d q'], [num d q'], []⟩, ⟨p, [num d q], [num d q'], []⟩,
      ⟨p, [num d q], [num d q], []⟩, ⟨p, [num d q, num d q'], [num d q], []⟩, ⟨p, [num d q, num d q'], [num d q, num d q'], []⟩,
      ⟨p, [num d q], [num d q, num d q'], []⟩,
      ⟨p, [], [num d q], []⟩, ⟨p, [num d q'], [num d q], []⟩, ⟨p, [num d q'], [num d q, num d q'], []⟩, ⟨p, [], [num d q, num d q'], []⟩] c ∧
        mass c ≤ den ∧ ∀ i, share i c ≤ hit (4 * p) e i + hit (4 * p) e' i + hit (4 * p) e'' i := by
  have a : F (seat d (num d q)) = F q := by rw [seat_num hq]
  have b : F (seat d (num d q')) = F q' := by rw [seat_num hq']
  have none : Does names 0 none := .nothing names
  refine ⟨[(p, e'), (p, e'), (p, .none), (p, e), (p, e''), (p, e''), (p, e), (p, e), (p, e''), (p, e''), (p, e), (p, .none), (p, e'), (p, e'), (p, .none)],
    ?_, by simp only [mass]; omega, fun i => ?_⟩
  · repeat' first | exact Acts.nil | refine Acts.cons ?_ ?_
    all_goals simp only [effect, combine, a, b, Nat.xor_zero] <;> assumption
  · have none : hit p .none i = 0 := if_neg nofun
    rw [hit_mul, hit_mul, hit_mul]
    show hit p e' i + (hit p e' i + (hit p .none i + (hit p e i + (hit p e'' i + (hit p e'' i + (hit p e i + (hit p e i + (hit p e'' i +
      (hit p e'' i + (hit p e i + (hit p .none i + (hit p e' i + (hit p e' i + (hit p .none i + 0)))))))))))))) ≤ _
    rw [none]
    generalize hit p e i = A, hit p e' i = B, hit p e'' i = C
    clear does does' both small hq hq' a b none
    omega

end

end LerProof.Memory
