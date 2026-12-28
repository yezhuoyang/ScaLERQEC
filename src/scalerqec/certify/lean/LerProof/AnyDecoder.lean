import LerProof.Balance
import LerProof.Sides
import LerProof.Merge
import LerProof.AsFlips
/-!
# The lower end for a circuit

`Balance.Checked.floor_le` is about independent marks on a strip and about any event that meets each pair of patterns.  Here
the marks are the symptoms of a circuit, and the event is that a decoder is wrong.  The result holds for every function `D`
from the detectors to the observables: either for those that read only the detectors of the strip (`Checked.floor`), or for all of
them, with a smaller limit (`Checked.floor_every`).

1. `Sides`: a decoder is wrong for one of the two choices of each walk, if the edges of the strip are the symptoms
   (`Sheet.namedOk`).
2. `Merge`: the marks may be less likely than the symptoms (`Sheet.lessFrom`), if each noisy operation has one fault.
3. `Scatter`, `AsFlips`: a noisy operation with several faults has more noise than independent flips.
4. `Strip`: a decoder that reads only the detectors of the strip does not see the others.
-/
namespace LerProof
open DecoderProof
namespace Grid

namespace Sheet
variable (S : Sheet)

/-- From the edge number `i` on, no symptom of the list is more likely than one half, and the price of the edge is at most
`w (1 - w)`, where `w` is the sum of the probabilities of the faults with this symptom. -/
def lessFrom (den : Nat) : Nat → Graph → Bool
  | _, [] => true
  | i, g :: G => Nat.ble (2 * g.w) den && Nat.ble (S.price i * (den * den)) (2 ^ S.κ * (g.w * (den - g.w))) && lessFrom den (i + 1) G

/-- The probabilities of the marks, as a list. -/
def rates : List Rat := (List.range S.m).map S.π

variable {S}

theorem Facts.π_unit (f : S.Facts) (i : Nat) : 0 ≤ S.π i ∧ S.π i ≤ 1 := by
  have e := f.edge i
  simp only [edgeOk, Bool.and_eq_true, Nat.ble_eq] at e
  have u := Rat.le_of_lt (unitOf_pos S.κ)
  refine ⟨Rat.mul_nonneg Rat.natCast_nonneg u, ?_⟩
  have : (S.price i : Rat) ≤ ((2 ^ S.κ : Nat) : Rat) := by exact_mod_cast e.1.1
  have := Rat.mul_le_mul_of_nonneg_right this u
  rwa [unitOf_mul] at this

theorem Facts.rates_at (f : S.Facts) : (fun i => S.rates.getD i 0) = S.π := by
  funext i
  rw [rates, List.getD_eq_getElem?_getD, List.getElem?_map]
  by_cases hi : i < S.m
  · rw [List.getElem?_range hi]; rfl
  · have out : (List.range S.m)[i]? = none := List.getElem?_eq_none (by simpa using hi)
    rw [out]
    have e := f.outside i (Nat.le_of_not_lt hi)
    rw [π, e]; exact (Rat.zero_mul _).symm

theorem Facts.rates_law (f : S.Facts) : Law S.rates := fun p hp => by
  obtain ⟨i, -, rfl⟩ := List.mem_map.1 hp
  exact f.π_unit i

private theorem less_at {den : Nat} {G : Graph} {i j : Nat} (h : S.lessFrom den i G = true) (hj : j < G.length) :
    2 * (G.map (·.w)).getD j 0 ≤ den ∧
      S.price (i + j) * (den * den) ≤ 2 ^ S.κ * ((G.map (·.w)).getD j 0 * (den - (G.map (·.w)).getD j 0)) := by
  induction G generalizing i j with
  | nil => exact absurd hj (Nat.not_lt_zero _)
  | cons g G ih =>
    simp only [lessFrom, Bool.and_eq_true, Nat.ble_eq] at h
    cases j with
    | zero => exact ⟨h.1.1, h.1.2⟩
    | succ j =>
      have := ih h.2 (j := j) (Nat.lt_of_succ_lt_succ hj)
      rw [show i + 1 + j = i + (j + 1) by omega] at this
      exact this

theorem price_le {p w den κ : Nat} (pos : 0 < den) (half : 2 * w ≤ den) (le : p * (den * den) ≤ 2 ^ κ * (w * (den - w))) :
    (w : Rat) / den ≤ 1 / 2 ∧ p * unitOf κ ≤ (w : Rat) / den * (1 - (w : Rat) / den) := by
  have d : (den : Rat) ≠ 0 := by exact_mod_cast Nat.ne_of_gt pos
  have d0 : (0 : Rat) < den := by exact_mod_cast pos
  have inv := Rat.mul_inv_cancel _ d
  have i0 : 0 ≤ (den : Rat)⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 d0)
  have u0 := Rat.le_of_lt (unitOf_pos κ)
  have unit := unitOf_mul κ
  have half : 2 * (w : Rat) ≤ den := by exact_mod_cast half
  have sub : ((den - w : Nat) : Rat) = den - w := by
    have : ((den - w : Nat) : Rat) + w = den := by exact_mod_cast Nat.sub_add_cancel (by grind)
    grind
  have le : (p : Rat) * (den * den) ≤ ((2 ^ κ : Nat) : Rat) * (w * (den - w)) := by rw [← sub]; exact_mod_cast le
  rw [Rat.div_def]
  constructor
  · have := Rat.mul_le_mul_of_nonneg_right half i0
    grind
  · have := Rat.mul_le_mul_of_nonneg_right (Rat.mul_le_mul_of_nonneg_right (Rat.mul_le_mul_of_nonneg_right le i0) i0) u0
    have a : (p : Rat) * (den * den) * (den : Rat)⁻¹ * (den : Rat)⁻¹ * unitOf κ =
      p * unitOf κ * (den * (den : Rat)⁻¹) * (den * (den : Rat)⁻¹) := by
      grind
    have b : ((2 ^ κ : Nat) : Rat) * (w * (den - w)) * (den : Rat)⁻¹ * (den : Rat)⁻¹ * unitOf κ =
        ((2 ^ κ : Nat) : Rat) * unitOf κ * (w * (den : Rat)⁻¹ * (den * (den : Rat)⁻¹ - w * (den : Rat)⁻¹)) := by grind
    rw [a, b, inv, unit] at this
    grind

end Sheet

/-- A statement holds for the numbers from `lo` on that are less than `hi`. -/
def Part (P : Nat → Prop) (lo hi : Nat) : Prop := ∀ i, lo ≤ i → i < hi → P i

theorem part {p : Nat → Bool} {lo n : Nat} (h : (List.range' lo n).all p = true) : Part (p · = true) lo (lo + n) := fun i a b =>
  List.all_eq_true.1 h i (List.mem_range'_1.2 ⟨a, b⟩)

theorem Part.one {P : Nat → Prop} {i : Nat} (h : P i) : Part P i (i + 1) := fun j a b => by
  rw [show j = i by omega]; exact h

theorem Part.join {P : Nat → Prop} {lo mid hi : Nat} (h : Part P lo mid) (h' : Part P mid hi) : Part P lo hi := fun i a b =>
  (Nat.lt_or_ge i mid).elim (h i a) fun c => h' i c b

theorem Part.mono {P P' : Nat → Prop} {lo hi : Nat} (h : Part P lo hi) (f : ∀ i, P i → P' i) : Part P' lo hi := fun i a b => f i (h i a b)

/-- All checks of the door `s`. -/
noncomputable def Balance.partOk (B : Balance) (s : Nat) : Bool :=
  B.route.stopOk B.route.calm s (B.route.stop s) && B.route.gapsOk s (B.route.stop s) && B.lowDoorOk s &&
    (B.account.lastOk s || B.account.doorOk s)

/-- The checks of the door `s` for the prices, without those of the shares. -/
noncomputable def Balance.partFits (B : Balance) (s : Nat) : Bool :=
  B.route.stopFits s (B.route.stop s) && B.route.gapsOk s (B.route.stop s) && B.lowDoorOk s && (B.account.lastOk s || B.account.doorOk s)

theorem Balance.partOk_fits {B : Balance} {s : Nat} (h : B.partOk s = true) : B.partFits s = true := by
  simp only [partOk, Route.stopOk, partFits, Bool.and_eq_true] at h ⊢
  exact ⟨⟨⟨h.1.1.1.1, h.1.1.2⟩, h.1.2⟩, h.2⟩

/-- The checks of `partOk` for a door with many runs, where one theorem would need too much memory. -/
theorem Balance.partOk_of {B : Balance} {s : Nat} (stop : B.route.stopOk B.route.calm s (B.route.stop s) = true)
    (room : (B.route.gapsOk s (B.route.stop s) && B.lowDoorOk s && B.account.roomOk s) = true) (own : B.account.ownRowsOk s = true)
    (gap : B.account.gapRowsOk s = true) : B.partOk s = true := by
  simp only [Bool.and_eq_true] at room
  simp only [partOk, Account.doorOk, Bool.and_eq_true, Bool.or_eq_true]
  exact ⟨⟨⟨stop, room.1.1⟩, room.1.2⟩, Or.inr ⟨⟨room.2, own⟩, gap⟩⟩

/-- The same without the shares. -/
theorem Balance.partFits_of {B : Balance} {s : Nat} (stop : B.route.stopFits s (B.route.stop s) = true)
    (room : (B.route.gapsOk s (B.route.stop s) && B.lowDoorOk s && B.account.roomOk s) = true) (own : B.account.ownRowsOk s = true)
    (gap : B.account.gapRowsOk s = true) : B.partFits s = true := by
  simp only [Bool.and_eq_true] at room
  simp only [partFits, Account.doorOk, Bool.and_eq_true, Bool.or_eq_true]
  exact ⟨⟨⟨stop, room.1.1⟩, room.1.2⟩, Or.inr ⟨⟨room.2, own⟩, gap⟩⟩

/-- The rows for single rivals at the door `s` are checked, in any number of slices. -/
def Balance.RivalsOk (B : Balance) (s : Nat) : Prop :=
  Account.Slices (B.account.soloOk s) 0 (B.route.stop s).ins.length ∧ Account.Slices (B.account.tailsOk s) 0 (B.route.stop s).tailCount

/-- The checks of the rows for single rivals at the door `s` in one slice. -/
noncomputable def Balance.rivalsOk (B : Balance) (s : Nat) : Bool :=
  B.account.soloOk s 0 (B.route.stop s).ins.length && B.account.tailsOk s 0 (B.route.stop s).tailCount

theorem Balance.rivals_one {B : Balance} (s : Nat) (h : B.rivalsOk s = true) : B.RivalsOk s := by
  have h := Bool.and_eq_true_iff.1 h
  have a := Account.Slices.one h.1
  have b := Account.Slices.one h.2
  rw [Nat.zero_add] at a b
  exact ⟨a, b⟩

theorem Balance.rivals_of {B : Balance} {s ins tails : Nat}
    (len : (Nat.beq (B.route.stop s).ins.length ins && Nat.beq (B.route.stop s).tailCount tails) = true)
    (solo : Account.Slices (B.account.soloOk s) 0 ins) (last : Account.Slices (B.account.tailsOk s) 0 tails) : B.RivalsOk s := by
  simp only [Bool.and_eq_true, Nat.beq_eq] at len
  rw [RivalsOk, len.1, len.2]
  exact ⟨solo, last⟩

/-- **The checks of the kernel for the prices**, in any number of theorems. -/
theorem Balance.prices {B : Balance} (sheet : B.route.sheet.gridOk = true) (ruler : B.route.ruler.allOk = true)
    (shape : B.route.sheet.book.shapeOk = true) (levels : ∀ j ≤ B.route.sheet.top, B.route.sheet.book.levelsOk j = true)
    (covers : B.route.sheet.book.Covers B.route.sheet.grid B.route.sheet.π) (ring : B.route.ringOk = true)
    (forms : B.account.forms.ok B.route.sheet.book B.account.fine B.route.sheet.top = true) (lens : B.account.shapeOk = true)
    (wide : 0 < B.account.width ∧ B.account.bits + B.route.base + B.account.fine < B.account.width)
    (parts : ∀ s < B.route.count, B.partFits s = true) (rivals : ∀ s < B.route.count, B.RivalsOk s)
    (start : B.startOk = true) : B.Facts := by
  have part (s : Nat) (hs : s < B.route.count) := parts s hs
  simp only [partFits, Bool.and_eq_true] at part
  have pos : 0 < B.route.count := by
    have := ring
    simp only [Route.ringOk, Bool.and_eq_true, Nat.blt_eq] at this
    exact this.1.1.1.1
  have each (s : Nat) (hs : s < B.route.count) := (part s hs).1.1.2
  have low (s : Nat) (hs : s < B.route.count) := (part s hs).1.2
  have doors (s : Nat) (hs : s < B.route.count) := (part s hs).2
  have S := Sheet.facts sheet
  have R := Route.facts_of ring fun s hs => Route.stop_facts S (part s hs).1.1.1
  have pages (s : Nat) (hs : s < B.route.count) : B.account.pageOk s = true := by
    have := doors s hs
    simp only [Account.lastOk, Account.doorOk, Account.roomOk, Bool.or_eq_true, Bool.and_eq_true] at this
    rcases this with h | h
    · exact h.1.1.1.2
    · exact h.1.1.1.1.1.2
  have ends (s : Nat) : B.route.gapsOk s (B.route.stop s) = true := by
    rcases Nat.lt_or_ge s B.route.count with h | h
    · exact each s h
    · rw [Account.stop_over (A := B.account) h]; exact each 0 pos
  have Q := Ruler.facts ruler
  exact {
    account := {
      route := R, sheet := S, ruler := Q, book := ⟨shape, levels⟩, covers, forms := Forms.facts forms, start := pos, wide, gaps := ends
      doors := fun s hs => by
        have below : ∀ f ∈ (B.route.stop s).fans, f.next < B.route.count := fun f hf => Nat.lt_trans ((R.stop s).fans f hf).next hs
        rcases Bool.or_eq_true _ _ ▸ doors s hs with h | h
        · exact Or.inr h
        · exact Or.inl (Account.door_facts R Q wide (each s hs)
            (fun f hf => Account.tails_ok R S Q ends wide (pages _ (below f hf)) (rivals _ (below f hf)).2)
            (Account.solo_ok R S Q ends wide (pages s hs) (fun f hf => pages _ (below f hf)) (rivals s hs).1) (Account.shape _ forms lens)
            (fun f hf => pages _ (below f hf)) h) }
    low, start }

/-- **The checks of the kernel**, in any number of theorems, are all that the lower end needs. -/
theorem Balance.facts {B : Balance} (sheet : B.route.sheet.gridOk = true) (ruler : B.route.ruler.allOk = true)
    (shape : B.route.sheet.book.shapeOk = true) (levels : ∀ j ≤ B.route.sheet.top, B.route.sheet.book.levelsOk j = true)
    (covers : B.route.sheet.book.Covers B.route.sheet.grid B.route.sheet.π) (ring : B.route.ringOk = true)
    (teams : ∀ i < B.route.crews, B.route.teamOk i (B.route.team i) = true)
    (forms : B.account.forms.ok B.route.sheet.book B.account.fine B.route.sheet.top = true) (lens : B.account.shapeOk = true)
    (wide : 0 < B.account.width ∧ B.account.bits + B.route.base + B.account.fine < B.account.width)
    (parts : ∀ s < B.route.count, B.partOk s = true) (rivals : ∀ s < B.route.count, B.RivalsOk s)
    (start : B.startOk = true) : B.Checked where
  toFacts := B.prices sheet ruler shape levels covers ring forms lens wide (fun s hs => partOk_fits (parts s hs)) rivals start
  norms := (Route.facts (Sheet.facts sheet) ring (fun s hs => by
    have := parts s hs
    simp only [partOk, Bool.and_eq_true] at this
    exact this.1.1.1) teams).2

namespace Balance
variable {B : Balance}

/-- What the kernel has checked about a circuit in which each noisy operation has one fault, and about the list of its symptoms. -/
structure Marked (B : Balance) (spots : Nat) (C : Circuit) (G : Graph) : Prop where
  named : B.route.sheet.namedOk spots G = true
  less : B.route.sheet.lessFrom C.den 0 G = true
  single : C.ops.all Op.single = true
  swept : ∃ (W : Sweep) (A m n X Z : Nat) (accs : List Nat), W.Read C ∧ W.Rows A m 0 G ∧ W.accountsOk A m C.den n accs = true ∧
    W.Stretches C.den C.ops X Z accs n

/-- **Every decoder is wrong at least so often**, for a circuit in which each noisy operation has one fault. -/
theorem Checked.floor_single (F : B.Checked) {spots : Nat} {C : Circuit} {G : Graph} (marks : B.Marked spots C G) (D : Nat → Nat) :
    (B.floorN : Rat) * unitOf B.unit ≤ C.ler D := by
  obtain ⟨W, A, m, n, X, Z, accs, h₁, h₂, h₃, h₄⟩ := marks.swept
  have sheet : B.route.sheet.Facts := F.account.sheet
  have pos : 0 < C.den := by
    simp only [Sweep.accountsOk, Bool.and_eq_true, Nat.blt_eq] at h₃; exact h₃.1.1.1.1
  have rate (i : Nat) : priceOf G C.den i ≤ 1 / 2 ∧ B.route.sheet.π i ≤ priceOf G C.den i * (1 - priceOf G C.den i) := by
    by_cases hi : i < G.length
    · have := Sheet.less_at marks.less hi
      rw [Nat.zero_add] at this
      exact Sheet.price_le pos this.1 this.2
    · have out : (G.map (·.w)).getD i 0 = 0 := by
        rw [List.getD_eq_getElem?_getD, List.getElem?_eq_none (by simpa using hi)]; rfl
      have len := Sheet.named_length marks.named
      have e := sheet.outside i (by omega)
      rw [priceOf, out, Sheet.π, e]
      exact Sheet.price_le (p := 0) (κ := B.route.sheet.κ) pos (Nat.zero_le _) (Nat.le_of_eq (by simp))
  have at_ (i : Nat) : B.route.sheet.rates.getD i 0 = B.route.sheet.π i := congrFun sheet.rates_at i
  have ok := F.start
  simp only [startOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq] at ok
  refine Sweep.floor_flips h₁ h₂ h₃ h₄ marks.single (ps := B.route.sheet.rates) (fun i => at_ i ▸ (sheet.π_unit i).1) (fun i => (rate i).1)
    (fun i => at_ i ▸ (rate i).2) (fun D => ?_) D
  have law := Product.ofEx sheet.rates_law
  rw [sheet.rates_at] at law
  exact F.floor_le law fun w go y => (sheet.named marks.named).errs sheet.grid_ok (F.account.route.door sheet) ok.1.1.1.1.2 go D y

/-- A lower end for a circuit as a fraction `x / y`, for a circuit with more noise. -/
theorem fraction {x y : Nat} {C C' : Circuit} (least : ∀ D, (B.floorN : Rat) * unitOf B.unit ≤ C'.ler D)
    (more : More C.den C.ops C'.den C'.ops) (detectors : C'.detectors = C.detectors) (observables : C'.observables = C.observables)
    (pos : 0 < y) (value : x * 2 ^ B.unit ≤ y * B.floorN) (D : Nat → Nat) : (x : Rat) / y ≤ C.ler D := by
  refine Circuit.floor_more more detectors observables (fun D => Rat.le_trans ?_ (least D)) D
  have y0 : (0 : Rat) < y := by exact_mod_cast pos
  have inv := Rat.mul_inv_cancel _ (Rat.ne_of_gt y0)
  have i0 : 0 ≤ (y : Rat)⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 y0)
  have u0 := Rat.le_of_lt (unitOf_pos B.unit)
  have unit := unitOf_mul B.unit
  have value : (x : Rat) * ((2 ^ B.unit : Nat) : Rat) ≤ y * B.floorN := by exact_mod_cast value
  have := Rat.mul_le_mul_of_nonneg_right (Rat.mul_le_mul_of_nonneg_right value u0) i0
  rw [Rat.div_def]
  have a : (x : Rat) * ((2 ^ B.unit : Nat) : Rat) * unitOf B.unit * (y : Rat)⁻¹ =
      x * (((2 ^ B.unit : Nat) : Rat) * unitOf B.unit) * (y : Rat)⁻¹ := by
    grind
  have b : (y : Rat) * B.floorN * unitOf B.unit * (y : Rat)⁻¹ = y * (y : Rat)⁻¹ * (B.floorN * unitOf B.unit) := by grind
  rw [a, b, unit, inv] at this
  grind

/-- **Every decoder that reads only the detectors of the mask is wrong at least with the probability `x / y`.**  The circuit
`C'` has no other detectors, and it may keep each flip that a detector of the mask sees.

The hypothesis `reads` is necessary.  For the rotated surface code of distance 3 with 3 rounds and noise 1e-3 this theorem gives
6.7071e-4, and the best decoder of all detectors has the rate 6.1010e-4 (all syndromes enumerated). -/
theorem Checked.floor (F : B.Checked) {spots mask x y : Nat} {C C' : Circuit} {G : Graph} (marks : B.Marked spots C' G)
    (more : More C.den C.ops C'.den C'.ops) (detectors : C'.detectors = (C.keep mask).detectors)
    (observables : C'.observables = C.observables)
    (pos : 0 < y) (value : x * 2 ^ B.unit ≤ y * B.floorN) (D : Nat → Nat) (reads : ∀ s, D s = D (s &&& mask)) :
    (x : Rat) / y ≤ C.ler D :=
  Circuit.floor_strip (mask := mask) (fraction (F.floor_single marks) (C := C.keep mask) more detectors observables pos value) D reads

/-- **Every decoder is wrong at least with the probability `x / y`**, also one that reads all detectors.  No flip of the
circuit `C'` is seen by a detector outside the strip, so these detectors do not help.  `C'` has less noise than for `Checked.floor`,
therefore the bound is smaller: 2.7309e-4 for the circuit named there.  `Pool.Facts.floor_every` also uses other flips and gives
4.4469e-4. -/
theorem Checked.floor_every (F : B.Checked) {spots x y : Nat} {C C' : Circuit} {G : Graph} (marks : B.Marked spots C' G)
    (more : More C.den C.ops C'.den C'.ops) (detectors : C'.detectors = C.detectors) (observables : C'.observables = C.observables)
    (pos : 0 < y) (value : x * 2 ^ B.unit ≤ y * B.floorN) (D : Nat → Nat) : (x : Rat) / y ≤ C.ler D :=
  fraction (F.floor_single marks) more detectors observables pos value D

end Balance
end Grid
end LerProof
