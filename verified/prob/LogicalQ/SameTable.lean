import LogicalQ.AsCircuit
import LerProof.SameLaw
import LerProof.Regions
/-!
# A circuit with gates, and the table of a program

A certificate is about a circuit with gates, and `asCircuit` has a table: one row for each place of an error.  `LerProof.sameLaw` says that the errors of both flip the
same with the same probabilities.  It sorts the errors of both circuits, and for a large circuit this needs much memory.

Here the kernel goes through the circuit with gates once, from the last operation to the first, and does not sort: `sameTable` takes the row of each operation out of the
table.  This is quick if the rows are in the same order.

| theorem | says |
| --- | --- |
| `Circuit.table_same` | every sum over the errors is the same |
| `Circuit.near_table` | how likely it is at most that a correction close to a lightest one flips something else than the errors |
| `Circuit.none_or_other_table` | an end that was derived for the circuit, as a sum over the errors of the table |

A lower end from regions of detectors needs no circuit with gates.  `Regions.holds` sorts the errors, too, and `Circuit.regions_table` is the same for a table without this.
-/
namespace LerProof
open DecoderProof LogicalQ.Noise

namespace Syndromes
section
variable (q : Nat) (R : Nat → Nat)

/-- `before`, but the errors of an operation are put in front of the list -/
noncomputable def beforeAll (op : Op) (X Z : Nat) (S : List Kind) (k : Nat → Nat → List Kind → Bool) : Bool :=
  Op.rec (motive := fun _ => Bool → Bool) (fun _ b => b) (fun _ b => b) (fun _ _ b => b) (fun _ _ b => b) (fun _ b => b) (fun _ _ b => b)
    (fun l _ => kind q R X Z l fun c => k X Z (c :: S)) op
    (force (bits q R X Z op) fun X' => force (phases q X Z op) fun Z' => k X' Z' S)

/-- All operations, from the last to the first.  The list is in the order of the circuit. -/
noncomputable def passAll (ops : List Op) : (Nat → Nat → List Kind → Bool) → Bool :=
  List.rec (fun k => k 0 0 []) (fun op _ ih k => ih fun X Z S => beforeAll q R op X Z S k) ops
end

theorem passAll_sound {q : Nat} {R : Nat → Nat} {view : (Nat → Bool) → Nat} (views : Track.Views R view) (small : ∀ i, R i < 2 ^ q) (ops : List Op)
    {k : Nat → Nat → List Kind → Bool} (h : passAll q R ops k = true) : ∃ X Z S, Seen view q R ops X Z S ∧ k X Z S = true := by
  induction ops generalizing k with
  | nil =>
    have zero (j : Nat) : lane q 0 j = 0 := by simp [lane]
    refine ⟨0, 0, [], ⟨⟨fun s j => ?_, fun s j => ?_, fun s i => views _ i⟩, fun _ _ _ => rfl⟩, h⟩
    · rw [zero, Nat.xor_zero]; rfl
    · rw [zero, Nat.xor_zero]; rfl
  | cons op ops ih =>
    obtain ⟨X, Z, S, seen, h⟩ := ih h
    have gate (clean : ∀ den f s, outcome den f (op :: ops) s = outcome den f ops (op.spread s))
        (h : (force (bits q R X Z op) fun X' => force (phases q X Z op) fun Z' => k X' Z' S) = true) :
        ∃ X Z S, Seen view q R (op :: ops) X Z S ∧ k X Z S = true := by
      refine ⟨bits q R X Z op, phases q X Z op, S, ⟨?_, fun den g s => ?_⟩, by rw [force_eq, force_eq] at h; exact h⟩
      · rw [show lane q (bits q R X Z op) = _ from funext (lane_bits small X Z op), show lane q (phases q X Z op) = _ from funext (lane_phases X Z op)]
        exact seen.tracks.before op
      · rw [clean, seen.law]; rfl
    cases op with
    | noise l =>
      obtain ⟨c, same, h⟩ := kind_sound _ _ _ h
      refine ⟨X, Z, c :: S, ⟨seen.tracks, fun den g s => ?_⟩, h⟩
      rw [mean, same]
      show oneOf den _ s l 1 = _
      rw [oneOf_sum, seen.law, Rat.one_mul]
      refine congrArg _ (rsum_congr fun a _ => ?_)
      rw [seen.law, show view (Sweep.finish ops (s.hit a)).m = _ from seen.tracks.hit s a]; rfl
    | _ => exact gate (fun _ _ _ => rfl) h

/-- A row of the table as the errors of an operation -/
def turnedRow (r : List (Nat × Nat)) : Kind := r.map fun x => (x.2, x.1)

/-- `turnedRow`, but errors that flip the same are one, and those that flip nothing are left out, as in `kind` -/
noncomputable def tidyRow (r : List (Nat × Nat)) : (Kind → Bool) → Bool :=
  List.rec (fun k => k []) (fun x _ ih k => ih fun c => Bool.rec (put x.2 x.1 c k) (k c) (Nat.beq x.1 0)) r
@[inherit_doc tidyRow]
noncomputable def tidy (T : List (List (Nat × Nat))) : (List Kind → Bool) → Bool := List.rec (fun k => k []) (fun r _ ih k => ih fun T => tidyRow r fun c => k (c :: T)) T

/-- Take out of the row the entry for the set `e`, whose share has to be `p / c` for the unit `d` of the table. -/
noncomputable def takeOut (c p e : Nat) (r : Kind) : (Kind → Bool) → Bool :=
  List.rec (fun _ => false) (fun x r ih k => Bool.rec (ih fun r => k (x :: r)) (Bool.rec false (k r) (Nat.beq (Nat.mul x.1 c) p)) (Nat.beq x.2 e)) r
/-- Whether both have the same errors. -/
noncomputable def sameRow (c d : Nat) (l : Kind) : Kind → Bool :=
  List.rec (fun r => List.rec true (fun _ _ _ => false) r) (fun a _ ih r => force (Nat.mul a.1 d) fun p => takeOut c p a.2 r ih) l
/-- Take out the first row with these errors. -/
noncomputable def takeRow (c d : Nat) (l : Kind) (T : List Kind) : (List Kind → Bool) → Bool :=
  List.rec (fun _ => false) (fun r T ih k => Bool.rec (ih fun T => k (r :: T)) (k T) (sameRow c d l r)) T
/-- Whether both lists have the same operations, in any order. -/
noncomputable def sameRows (c d : Nat) (S : List Kind) : List Kind → Bool :=
  List.rec (fun T => List.rec true (fun _ _ _ => false) T) (fun l _ ih T => takeRow c d l T ih) S

theorem tidyRow_sound : ∀ {r : List (Nat × Nat)} {k : Kind → Bool}, tidyRow r k = true → ∃ c, (∀ den g, after den (turnedRow r) g = after den c g) ∧ k c = true
  | [], _, h => ⟨[], fun _ _ => rfl, h⟩
  | x :: r, k, h => by
    obtain ⟨c, same, h⟩ := tidyRow_sound (r := r) h
    have open_ (den g v) : after den (turnedRow (x :: r)) g v = after den c g v + (x.2 : Rat) / den * (g (v ^^^ x.1) - g v) := by
      have := congrFun (same den g) v
      rw [turnedRow] at this ⊢
      rw [List.map_cons, ← this]; simp only [after, rsum_cons]; ring
    rw [sel_rec] at h
    split at h
    · next zero =>
      refine ⟨c, fun den g => funext fun v => ?_, h⟩
      rw [open_, Nat.eq_of_beq_eq_true zero, Nat.xor_zero]; ring
    · obtain ⟨c', same', h⟩ := put_sound _ _ _ h
      refine ⟨c', fun den g => funext fun v => ?_, h⟩
      rw [open_, same']; simp only [after, rsum_cons]; ring

theorem tidy_sound : ∀ {T : List (List (Nat × Nat))} {k : List Kind → Bool}, tidy T k = true → ∃ T', (∀ den g, mean den (T.map turnedRow) g = mean den T' g) ∧ k T' = true
  | [], _, h => ⟨[], fun _ _ => rfl, h⟩
  | r :: T, k, h => by
    obtain ⟨T', same, h⟩ := tidy_sound (T := T) h
    obtain ⟨c, same', h⟩ := tidyRow_sound h
    exact ⟨c :: T', fun den g => by rw [List.map_cons, mean, mean, same, same'], h⟩

section
variable {c d : Nat} (hc : 0 < c) (hd : 0 < d)
include hc hd

theorem takeOut_sound {p e a : Nat} (ha : a * d = p) : ∀ {r : Kind} {k : Kind → Bool}, takeOut c p e r k = true →
    ∃ r' : Kind, (∀ g : Nat → Rat, rsum r (fun x => (x.1 : Rat) / d * g x.2) = (a : Rat) / c * g e + rsum r' fun x => (x.1 : Rat) / d * g x.2) ∧ k r' = true
  | [], _, h => by cases h
  | x :: r, k, h => by
    change @Bool.rec (fun _ => Bool) (takeOut c p e r fun r => k (x :: r)) (@Bool.rec (fun _ => Bool) false (k r) (Nat.beq (Nat.mul x.1 c) p)) (Nat.beq x.2 e) = true at h
    rw [sel_rec] at h
    split at h
    · next same =>
      rw [if_true'] at h
      have eq : x.1 * c = a * d := (Nat.eq_of_beq_eq_true h.1).trans ha.symm
      refine ⟨r, fun g => ?_, h.2⟩
      rw [rsum_cons, Nat.eq_of_beq_eq_true same]
      have : (x.1 : Rat) / d = (a : Rat) / c := by
        have cq : (c : ℚ) ≠ 0 := by exact_mod_cast hc.ne'
        have dq : (d : ℚ) ≠ 0 := by exact_mod_cast hd.ne'
        rw [div_eq_div_iff dq cq]; exact_mod_cast eq
      rw [this]
    · obtain ⟨r', sum, h⟩ := takeOut_sound ha h
      refine ⟨x :: r', fun g => ?_, h⟩
      rw [rsum_cons, rsum_cons, sum]; ring

theorem sameRow_sound : ∀ {l r : Kind}, sameRow c d l r = true → ∀ g : Nat → Rat, rsum l (fun a => (a.1 : Rat) / c * g a.2) = rsum r fun x => (x.1 : Rat) / d * g x.2
  | [], [], _, _ => rfl
  | [], _ :: _, h, _ => by cases h
  | a :: l, r, h, g => by
    change force (Nat.mul a.1 d) (fun p => takeOut c p a.2 r (sameRow c d l)) = true at h
    rw [force_eq] at h
    obtain ⟨r', sum, h⟩ := takeOut_sound hc hd rfl h
    rw [rsum_cons, sum, sameRow_sound h]

theorem after_same {l r : Kind} (h : sameRow c d l r = true) (g : Nat → Rat) : after c l g = after d r g := by
  funext v
  rw [after, after, sameRow_sound hc hd h fun e => g (v ^^^ e) - g v]

theorem takeRow_sound {l : Kind} : ∀ {T : List Kind} {k : List Kind → Bool}, takeRow c d l T k = true →
    ∃ r T', (∀ g, after c l g = after d r g) ∧ (∀ g, mean d T g = after d r (mean d T' g)) ∧ k T' = true
  | [], _, h => by cases h
  | r :: T, k, h => by
    change @Bool.rec (fun _ => Bool) (takeRow c d l T fun T => k (r :: T)) (k T) (sameRow c d l r) = true at h
    rw [sel_rec] at h
    split at h
    · next same => exact ⟨r, T, after_same hc hd same, fun _ => rfl, h⟩
    · obtain ⟨r', T', same, sum, h⟩ := takeRow_sound h
      exact ⟨r', r :: T', same, fun g => by rw [mean, mean, sum, after_comm], h⟩

theorem sameRows_sound : ∀ {S T : List Kind}, sameRows c d S T = true → ∀ g, mean c S g = mean d T g
  | [], [], _, _ => rfl
  | [], _ :: _, h, _ => by cases h
  | l :: S, T, h, g => by
    obtain ⟨r, T', same, sum, h⟩ := takeRow_sound hc hd (l := l) h
    rw [sum, mean, sameRows_sound h, same]
end

/-- The rows with the detectors in the order of `sel`, for a table with `D` detectors -/
noncomputable def lookRow (sel : List Nat) (D : Nat) (r : List (Nat × Nat)) : List (Nat × Nat) :=
  r.map fun x => (look sel (Nat.mod x.1 (Nat.pow 2 D)) (Nat.div x.1 (Nat.pow 2 D)), x.2)

/-- `tidy` for these rows -/
noncomputable def tidyLook (sel : List Nat) (D : Nat) (T : List (List (Nat × Nat))) : (List Kind → Bool) → Bool :=
  List.rec (fun k => k []) (fun r _ ih k => ih fun T => tidyRow (lookRow sel D r) fun c => k (c :: T)) T

theorem tidyLook_sound {sel : List Nat} {D : Nat} : ∀ {T : List (List (Nat × Nat))} {k : List Kind → Bool}, tidyLook sel D T k = true →
    ∃ T', (∀ den g, mean den (T.map fun r => turnedRow (lookRow sel D r)) g = mean den T' g) ∧ k T' = true
  | [], _, h => ⟨[], fun _ _ => rfl, h⟩
  | r :: T, k, h => by
    obtain ⟨T', same, h⟩ := tidyLook_sound (T := T) h
    obtain ⟨c, same', h⟩ := tidyRow_sound h
    exact ⟨c :: T', fun den g => by rw [List.map_cons, mean, mean, same, same'], h⟩

/-- All sets of the table together -/
noncomputable def anyRow (T : List (List (Nat × Nat))) : Nat → (Nat → Bool) → Bool :=
  List.rec (fun v k => k v) (fun r _ ih v k => force (List.rec v (fun x _ ih => Nat.lor x.1 ih) r) fun v => ih v k) T

theorem anyRow_sound {n : Nat} : ∀ {T : List (List (Nat × Nat))} {v : Nat}, anyRow T v (fun v => Nat.blt v n) = true → v < n ∧ ∀ r ∈ T, ∀ x ∈ r, x.1 < n
  | [], _, h => ⟨Nat.le_of_ble_eq_true h, by simp⟩
  | r :: T, v, h => by
    change force (List.rec v (fun x _ ih => Nat.lor x.1 ih) r : Nat) (fun v => anyRow T v fun v => Nat.blt v n) = true at h
    rw [force_eq] at h
    obtain ⟨small, rest⟩ := anyRow_sound h
    have row : ∀ r : List (Nat × Nat), (List.rec v (fun x _ ih => Nat.lor x.1 ih) r : Nat) < n → v < n ∧ ∀ x ∈ r, x.1 < n := by
      intro r h
      induction r with
      | nil => exact ⟨h, by simp⟩
      | cons x r ih =>
        have right := ih (Nat.lt_of_le_of_lt Nat.right_le_or h)
        exact ⟨right.1, List.forall_mem_cons.2 ⟨Nat.lt_of_le_of_lt Nat.left_le_or h, right.2⟩⟩
    exact ⟨(row r small).1, List.forall_mem_cons.2 ⟨(row r small).2, rest⟩⟩
end Syndromes

/-- **The check**: the circuit has `D` detectors and `K` observables, and its errors are the rows of the table. -/
noncomputable def sameTable (C : Circuit) (den D K : Nat) (T : Shares) : Bool :=
  Nat.blt 0 C.den &&! Nat.blt 0 den &&! Nat.beq C.detectors.length D &&! Nat.beq C.observables.length K &&!
    force (Nat.add D K) fun q => force (Nat.pow 2 q) fun n => Syndromes.anyRow T 0 (fun v => Nat.blt v n) &&! Syndromes.passAll q C.turns C.ops fun _ _ S =>
      Syndromes.tidy T fun T => Syndromes.sameRows C.den den S T

namespace Circuit
variable {C : Circuit} {den D K : Nat} {T : Shares}

/-- A sum over the errors of a table -/
theorem outcome_table {N : Nat} (g : Nat → Rat) (small : ∀ r ∈ T, ∀ x ∈ r, x.1 < 2 ^ N) (s : PauliFrame) :
    outcome den (fun s => g (word N s.m)) (T.map fun r => .noise (r.map fun x => ⟨x.2, [], [], members N x.1⟩)) s =
      Syndromes.mean den (T.map Syndromes.turnedRow) g (word N s.m) := by
  induction T generalizing s with
  | nil => rfl
  | cons r T ih =>
    rw [List.forall_mem_cons] at small
    rw [List.map_cons, List.map_cons, Syndromes.mean]
    show oneOf den _ s _ 1 = _
    rw [Syndromes.oneOf_sum, ih small.2, Rat.one_mul, Syndromes.after, Syndromes.turnedRow, rsum_map, rsum_map]
    refine congrArg _ (rsum_congr fun x hx => ?_)
    rw [ih small.2, PauliFrame.hit, word_hit (small.1 x hx)]

/-- What the detectors and the observables of a table are -/
theorem asCircuit_parities (m : Nat → Bool) : parities m (asCircuit den D K T).detectors = word (D + K) m % 2 ^ D ∧ parities m (asCircuit den D K T).observables = word (D + K) m / 2 ^ D := by
  obtain ⟨h1, h2⟩ := ofBits_split (D := D) (K := K) m
  have := parities_singles m 0 D
  simp only [Nat.zero_add] at this
  exact ⟨this.trans h1.symm, (parities_singles m D K).trans h2.symm⟩

private theorem word_none (N : Nat) : word N PauliFrame.none.m = 0 := Nat.eq_of_testBit_eq fun i => by rw [word, Nat.testBit_ofBits]; simp [PauliFrame.none]

private theorem turns_lt (C : Circuit) (i : Nat) : C.turns i < 2 ^ (C.detectors.length + C.observables.length) := by
  have := Tables.parities_lt (fun k => decide (k = i)) (C.detectors ++ C.observables)
  rwa [List.length_append] at this

/-- **Every sum over the errors is the same.** -/
theorem table_same (h : sameTable C den D K T = true) (f : Nat → Nat → Rat) : C.expect f = (asCircuit den D K T).expect f := by
  simp only [sameTable, Syndromes.if_true', Syndromes.force_true, Nat.blt_eq] at h
  obtain ⟨pos, pos', dets, obs, small, h⟩ := h
  obtain rfl := Nat.eq_of_beq_eq_true dets
  obtain rfl := Nat.eq_of_beq_eq_true obs
  have small : ∀ r ∈ T, ∀ x ∈ r, x.1 < 2 ^ (C.detectors.length + C.observables.length) := (Syndromes.anyRow_sound small).2
  obtain ⟨X, Z, S, seen, h⟩ := Syndromes.passAll_sound C.seen_views (turns_lt C) C.ops h
  obtain ⟨T', tidied, h⟩ := Syndromes.tidy_sound h
  -- the circuit with gates
  have start : C.seen (Sweep.finish C.ops .none).m = 0 := by rw [Sweep.finish_none]; exact C.seen_none
  have law := seen.law C.den (fun v => f (v % 2 ^ C.detectors.length) (v / 2 ^ C.detectors.length)) .none
  rw [start, Syndromes.sameRows_sound pos pos' h, ← tidied] at law
  have mine : C.expect f = outcome C.den (fun s => (fun v => f (v % 2 ^ C.detectors.length) (v / 2 ^ C.detectors.length)) (C.seen s.m)) C.ops .none := by
    show outcome _ _ _ _ = _
    congr 1; funext s
    have lt := Tables.parities_lt s.m C.detectors
    show _ = f (parities s.m (C.detectors ++ C.observables) % _) (parities s.m (C.detectors ++ C.observables) / _)
    rw [parities_join, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt lt, Nat.add_mul_div_left _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt lt, Nat.zero_add]
  rw [mine, law]
  -- the table
  have e := asCircuit_parities (den := den) (D := C.detectors.length) (K := C.observables.length) (T := T)
  rw [Circuit.expect]
  simp only [e]
  refine Eq.symm ((outcome_table (den := den) (fun v => f (v % 2 ^ C.detectors.length) (v / 2 ^ C.detectors.length)) small .none).trans ?_)
  rw [word_none]

/-- **How likely it is that a correction close to a lightest one flips something else than the errors of the table**: at most the total of a table of chains for the circuit. -/
theorem near_table (h : sameTable C den D K T = true) {G G' : Graph} {part κ : Nat} {U : Rat} (t : C.Chains G' part U κ) (order : G.Perm G') {look : Nat → Nat}
    (same : ∀ s, look s &&& part = s &&& part) :
    (asCircuit den D K T).expect (fun s l => ind (¬ ∀ x, G.Best (look s) x κ → G.observables x = l)) ≤ U := table_same h _ ▸ t.near order same

/-- **An end about `c = ⊥ ∨ c ≠ L(T)`, as a sum over the errors of the table.** -/
theorem none_or_other_table (h : sameTable C den D K T = true) {X : Experiment} {look : Nat → Nat} (shows : C.Shows X look) {E : Nat → Option Nat} {r : Sign}
    {q : Rat} (d : Derives E X X.noneOrOther r q) : r.Holds ((asCircuit den D K T).expect fun s l => ind (E (look s) ≠ some l)) q := by
  rw [← table_same h, ← shows.law fun s l => ind (E s ≠ some l)]
  exact d.sound

/-- `Syndromes.holds` for a table with `D` detectors and one observable -/
noncomputable def holdsTable (Q den D : Nat) (T : Shares) (hints : List (List Nat)) (sel : List Nat) (R : List Syndromes.Region) (l : Nat) : Bool :=
  Nat.ble 8 Q &&! Nat.blt l Q &&! Nat.blt 0 den &&! Nat.beq (scope sel) (Nat.sub (Nat.pow 2 D) 1) &&! Syndromes.anyRow T 0 (fun v => Nat.blt v (Nat.pow 2 (Nat.succ D))) &&!
    Syndromes.tidyLook sel D T fun S => Syndromes.within Q den hints R l S

open Syndromes in
/-- **Every decoder that gets the detectors of the table gives another value than the observable, or none, at least so often.** -/
theorem regions_table {Q : Nat} {hints : List (List Nat)} {sel : List Nat} {R : List Region} {l : Nat} (inside : holdsTable Q den D T hints sel R l = true)
    {A low : Rat} (lost : Lost Q R A) (le : low ≤ (1 - (l : Rat) / Q) * A) (decoder : Nat → Option Nat) :
    low ≤ (asCircuit den D 1 T).expect fun s o => ind (decoder s ≠ some o) := by
  obtain ⟨eight, h⟩ := if_true'.1 inside
  obtain ⟨loss, h⟩ := if_true'.1 h
  obtain ⟨den₀, h⟩ := if_true'.1 h
  obtain ⟨cover, h⟩ := if_true'.1 h
  obtain ⟨small, h⟩ := if_true'.1 h
  have small : ∀ r ∈ T, ∀ x ∈ r, x.1 < 2 ^ (D + 1) := (anyRow_sound small).2
  obtain ⟨S, same, h⟩ := tidyLook_sound h
  have dets : (asCircuit den D 1 T).detectors.length = D := by simp [asCircuit]
  refine every_within (C := asCircuit den D 1 T) eight loss den₀ (by simp [asCircuit]) (by rw [dets]; exact cover) (fun g => ?_) h lost le decoder
  let φ : Nat → Nat := fun v => look sel (v % 2 ^ D) (v / 2 ^ D)
  have linear (a b : Nat) : φ (a ^^^ b) = φ a ^^^ φ b := by
    simp only [φ]
    rw [Nat.xor_mod_two_pow, Nat.xor_div_two_pow, look_xor]
  have none : φ 0 = 0 := by simp only [φ, Nat.zero_mod, Nat.zero_div, look_zero]
  have := outcome_table (den := den) (fun v => g (φ v)) small .none
  rw [word_none, ← mean_moved linear, none] at this
  have rows : (T.map turnedRow).map (fun c => c.map fun a => (a.1, φ a.2)) = T.map fun r => turnedRow (lookRow sel D r) := by
    simp only [List.map_map, Function.comp_def, turnedRow, lookRow]; rfl
  rw [rows, same] at this
  refine Eq.trans ?_ this
  congr 1; funext s
  obtain ⟨h1, h2⟩ := asCircuit_parities (den := den) (D := D) (K := 1) (T := T) s.m
  rw [Syndromes.view, h1, h2]
end Circuit
end LerProof
