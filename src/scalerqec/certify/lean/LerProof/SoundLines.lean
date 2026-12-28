import LerProof.SoundWindow
/-!
# A checked floor for a circuit: the lines

The pass of `SoundWindow` leaves two numbers for each slot: the numerator `Q` of the listed faults and the numerator `M` of
all faults of its operations.  The certificate cuts the slots into lines.  For each line the kernel checks that its slots
together flip the observable alone, and it computes the numbers of `Line.bounds` with a recurrence for the elementary
symmetric polynomials.  All lines together give

    theorem … : ∀ D, x / y ≤ C.ler D        (`floor_sound`)

for every decoder `D`.
-/
namespace LerProof
open DecoderProof
namespace Line

/-- What the certificate says about a line: the number `n` of its slots, the number `h` of slots that are on in the listed
patterns, the cap for the numerators of the slots, and a number that none of the capped numerators is below. -/
structure Spec where
  n : Nat
  h : Nat
  cap : Nat
  low : Nat

/-! ## The functions of the kernel -/

/-- The coefficients of a polynomial times `den + x z`. -/
noncomputable def mulLin (den x : Nat) (c : List Nat) : Nat → List Nat :=
  List.rec (fun prev => List.cons (Nat.mul x prev) List.nil)
    (fun a _ ih prev => List.cons (Nat.add (Nat.mul den a) (Nat.mul x prev)) (ih a)) c

/-- Entry `i` of a list, or zero. -/
noncomputable def nth (l : List Nat) : Nat → Nat :=
  List.rec (fun _ => 0) (fun a _ ih i => Nat.rec a (fun i _ => ih i) i) l

noncomputable def laneOf (w total j : Nat) : Nat := Nat.mod (Nat.shiftRight total (Nat.mul w j)) (Nat.pow 2 w)

noncomputable def capped (cap q : Nat) : Nat := if! (Nat.ble q cap) then q else cap

/-- The slots `s … s + n - 1` of a line.  `c'` and `c` are the polynomials of the slots so far, with and without the cap, `B` is
the product of `den - M`, and `x` is what the slots flip together. -/
noncomputable def slotsOk (den w : Nat) (names : Bin) (total cap low : Nat) (n : Nat) :
    Nat → List Nat → List Nat → Nat → Nat → (List Nat → List Nat → Nat → Bool) → Bool :=
  Nat.rec (fun _ c' c B x k => if! (Nat.beq x 1) then (k c' c B) else false)
    (fun _ ih s c' c B x k =>
      if! (Nat.ble low (capped cap (laneOf w total (Nat.mul 2 s)))) then
        (ih (Nat.succ s) (mulLin den (capped cap (laneOf w total (Nat.mul 2 s))) c' 0)
          (mulLin den (laneOf w total (Nat.mul 2 s)) c 0)
          (Nat.mul B (Nat.sub den (laneOf w total (Nat.succ (Nat.mul 2 s))))) (Nat.xor x (names.get s)) k)
      else false) n

/-- One line, from slot `s` on.  `F` and `W` add up the floors and the masses of the lines, as numerators over
`den ^ (2 N)` and `den ^ N`. -/
noncomputable def lineOk (den w : Nat) (names : Bin) (total N : Nat) (sp : Spec) (s F W : Nat) (k : Nat → Nat → Nat → Bool) : Bool :=
  if! (Nat.blt sp.n (Nat.mul 2 sp.h)) then (if! (Nat.ble sp.h sp.n) then (if! (Nat.ble sp.n N) then
  (if! (Nat.ble (Nat.mul (Nat.pow sp.cap sp.h) (Nat.pow den (Nat.sub sp.n sp.h)))
      (Nat.mul (Nat.pow sp.low (Nat.sub sp.n sp.h)) (Nat.pow den sp.h))) then
    (slotsOk den w names total sp.cap sp.low sp.n s (List.cons 1 List.nil) (List.cons 1 List.nil) 1 0 (fun c' c B =>
      k (Nat.add s sp.n)
        (Nat.add F (Nat.mul (Nat.mul B (nth c' sp.h)) (Nat.mul (Nat.pow den (Nat.sub N sp.n)) (Nat.pow den (Nat.sub N sp.n)))))
        (Nat.add W (Nat.mul (Nat.add (nth c sp.h) (nth c (Nat.sub sp.n sp.h))) (Nat.pow den (Nat.sub N sp.n))))))
  else false) else false) else false) else false

/-- All lines, one after the other. -/
noncomputable def linesOk (den w : Nat) (names : Bin) (total N : Nat) (specs : List Spec) :
    Nat → Nat → Nat → (Nat → Nat → Bool) → Bool :=
  List.rec (fun _ F W k => k F W) (fun sp _ ih s F W k => lineOk den w names total N sp s F W (fun s F W => ih s F W k)) specs

/-- **The check of a floor.**  `x / y` is at most `(Σ f) (1 - Σ W)` for the lines of the certificate. -/
noncomputable def floorOk (den w : Nat) (names : Bin) (total N : Nat) (specs : List Spec) (x y : Nat) : Bool :=
  if! (Nat.blt 0 y) then
    (linesOk den w names total N specs 0 0 0 fun F W =>
      Nat.ble (Nat.mul x (Nat.mul (Nat.mul (Nat.pow den N) (Nat.pow den N)) (Nat.pow den N)))
        (Nat.mul (Nat.mul y F) (Nat.sub (Nat.pow den N) W)))
  else false

/-! ## What they compute -/

/-- The elementary symmetric polynomials of the numerators, with `den` at the places that are not chosen. -/
def esymN (den : Nat) : List Nat → Nat → Nat
  | [], j => if j = 0 then 1 else 0
  | _ :: v, 0 => den * esymN den v 0
  | x :: v, j + 1 => den * esymN den v (j + 1) + x * esymN den v j

def prodN : List Nat → Nat
  | [] => 1
  | a :: l => a * prodN l

theorem nth_mulLin (den x : Nat) (c : List Nat) (prev j : Nat) :
    nth (mulLin den x c prev) j = den * nth c j + x * nth (prev :: c) j := by
  induction c generalizing prev j with
  | nil => cases j with
    | zero => show x * prev = den * 0 + x * prev; omega
    | succ j => show 0 = den * 0 + x * 0; omega
  | cons a c ih => cases j with
    | zero => rfl
    | succ j => exact ih a j

theorem capped_eq (cap q : Nat) : capped cap q = min q cap := by
  rw [capped, choose_eq, Nat.min_def]; simp only [Nat.ble_eq]

/-- The slots `s … s + n - 1` in front of `ds`, the last one first. -/
def span : Nat → Nat → List Nat → List Nat
  | _, 0, ds => ds
  | s, n + 1, ds => span (s + 1) n (s :: ds)

theorem mem_span {s n : Nat} {ds : List Nat} {r : Nat} : r ∈ span s n ds ↔ r ∈ ds ∨ (s ≤ r ∧ r < s + n) := by
  induction n generalizing s ds with
  | zero =>
    refine ⟨Or.inl, fun h => ?_⟩
    cases h with
    | inl h => exact h
    | inr h => omega
  | succ n ih =>
    rw [span, ih, List.mem_cons]
    constructor
    · intro h
      cases h with
      | inl h => cases h with
        | inl e => exact Or.inr ⟨by omega, by omega⟩
        | inr h => exact Or.inl h
      | inr h => exact Or.inr ⟨by omega, by omega⟩
    · intro h
      cases h with
      | inl h => exact Or.inl (Or.inr h)
      | inr h =>
        by_cases e : r = s
        · exact Or.inl (Or.inl e)
        · exact Or.inr ⟨by omega, by omega⟩

theorem nodup_span {s n : Nat} {ds : List Nat} (nodup : ds.Nodup) (before : ∀ r ∈ ds, r < s) : (span s n ds).Nodup := by
  induction n generalizing s ds with
  | zero => exact nodup
  | succ n ih =>
    refine ih (List.nodup_cons.2 ⟨fun h => Nat.lt_irrefl s (before s h), nodup⟩) fun r hr => ?_
    cases List.mem_cons.1 hr with
    | inl e => omega
    | inr h => exact Nat.lt_succ_of_lt (before r h)

theorem length_span (s n : Nat) (ds : List Nat) : (span s n ds).length = n + ds.length := by
  induction n generalizing s ds with
  | zero => simp [span]
  | succ n ih => rw [span, ih, List.length_cons]; omega

/-- What the kernel knows after the slots `ds`. -/
structure Inv (den w : Nat) (names : Bin) (total cap low : Nat) (ds : List Nat) (c' c : List Nat) (B x : Nat) : Prop where
  c' : ∀ j, nth c' j = esymN den (ds.map fun r => min (lane w total (2 * r)) cap) j
  c : ∀ j, nth c j = esymN den (ds.map fun r => lane w total (2 * r)) j
  B : B = prodN (ds.map fun r => den - lane w total (2 * r + 1))
  x : x = whole names.get ds
  low : ∀ r ∈ ds, low ≤ min (lane w total (2 * r)) cap

theorem slots_sound {den w : Nat} {names : Bin} {total cap low n s : Nat} {c' c : List Nat} {B x : Nat}
    {k : List Nat → List Nat → Nat → Bool} {ds : List Nat} (inv : Inv den w names total cap low ds c' c B x)
    (h : slotsOk den w names total cap low n s c' c B x k = true) :
    ∃ c'₁ c₁ B₁, Inv den w names total cap low (span s n ds) c'₁ c₁ B₁ 1 ∧ k c'₁ c₁ B₁ = true := by
  induction n generalizing s ds c' c B x with
  | zero =>
    obtain ⟨one, h⟩ := test_iff.1 h
    obtain rfl := Nat.eq_of_beq_eq_true one
    exact ⟨c', c, B, inv, h⟩
  | succ n ih =>
    obtain ⟨lo, h⟩ := test_iff.1 h
    have lo : low ≤ min (lane w total (2 * s)) cap := by
      have := Nat.le_of_ble_eq_true lo; rwa [capped_eq] at this
    refine ih ⟨fun j => ?_, fun j => ?_, ?_, ?_, List.forall_mem_cons.2 ⟨lo, inv.low⟩⟩ h
    · rw [nth_mulLin, capped_eq]
      cases j with
      | zero => show _ * nth c' 0 + _ * 0 = den * _; rw [inv.c']; simp only [Nat.mul_zero, Nat.add_zero]
      | succ j => show _ * nth c' (j + 1) + _ * nth c' j = den * _ + _ * _; rw [inv.c', inv.c']; rfl
    · rw [nth_mulLin]
      cases j with
      | zero => show _ * nth c 0 + _ * 0 = den * _; rw [inv.c]; simp only [Nat.mul_zero, Nat.add_zero]
      | succ j => show _ * nth c (j + 1) + _ * nth c j = den * _ + _ * _; rw [inv.c, inv.c]; rfl
    · show B * (den - lane w total (2 * s + 1)) = (den - lane w total (2 * s + 1)) * prodN _
      rw [inv.B, Nat.mul_comm]
    · show x ^^^ names.get s = names.get s ^^^ whole names.get ds
      rw [inv.x, Nat.xor_comm]

/-! ## Numerators and probabilities -/

section
variable {den : Nat} {i : Rat} (hi : (den : Rat) * i = 1)
include hi

theorem esym_scale (v : List Nat) (j : Nat) :
    esym (v.map fun a : Nat => (a : Rat) * i) j = (esymN den v j : Rat) * rpow i v.length := by
  induction v generalizing j with
  | nil =>
    show (if j = 0 then (1 : Rat) else 0) = ((if j = 0 then 1 else 0 : Nat) : Rat) * 1
    by_cases e : j = 0
    · rw [if_pos e, if_pos e, show ((1 : Nat) : Rat) = 1 from rfl]; grind
    · rw [if_neg e, if_neg e, show ((0 : Nat) : Rat) = 0 from rfl]; grind
  | cons a v ih =>
    cases j with
    | zero =>
      show esym (v.map fun a : Nat => (a : Rat) * i) 0 = ((den * esymN den v 0 : Nat) : Rat) * (i * rpow i v.length)
      rw [ih, Rat.natCast_mul]; grind
    | succ j =>
      show esym (v.map fun a : Nat => (a : Rat) * i) (j + 1) + (a : Rat) * i * esym (v.map fun a : Nat => (a : Rat) * i) j
        = ((den * esymN den v (j + 1) + a * esymN den v j : Nat) : Rat) * (i * rpow i v.length)
      rw [ih, ih, Rat.natCast_add, Rat.natCast_mul, Rat.natCast_mul]; grind

omit hi in
theorem quiet_scale (U : Nat → Nat) (rs : List Nat) :
    quiet (fun r => (U r : Rat) * i) rs = (prodN (rs.map U) : Rat) * rpow i rs.length := by
  induction rs with
  | nil => show (1 : Rat) = ((1 : Nat) : Rat) * 1; rw [show ((1 : Nat) : Rat) = 1 from rfl]; grind
  | cons r rs ih =>
    show (U r : Rat) * i * quiet (fun r => (U r : Rat) * i) rs = ((U r * prodN (rs.map U) : Nat) : Rat) * (i * rpow i rs.length)
    rw [ih, Rat.natCast_mul]; grind

omit hi in
theorem rpow_scale (a k : Nat) : rpow ((a : Rat) * i) k = ((a ^ k : Nat) : Rat) * rpow i k := by
  induction k with
  | zero => show (1 : Rat) = ((1 : Nat) : Rat) * 1; rw [show ((1 : Nat) : Rat) = 1 from rfl]; grind
  | succ k ih =>
    show (a : Rat) * i * rpow ((a : Rat) * i) k = ((a ^ k * a : Nat) : Rat) * (i * rpow i k)
    rw [ih, Rat.natCast_mul]; grind

theorem rpow_unit (k : Nat) : ((den ^ k : Nat) : Rat) * rpow i k = 1 := by
  induction k with
  | zero => show ((1 : Nat) : Rat) * 1 = 1; rw [show ((1 : Nat) : Rat) = 1 from rfl]; grind
  | succ k ih =>
    show ((den ^ k * den : Nat) : Rat) * (i * rpow i k) = 1
    rw [Rat.natCast_mul]; grind

theorem rpow_down (m n : Nat) : ((den ^ m : Nat) : Rat) * rpow i (m + n) = rpow i n := by
  induction m with
  | zero => rw [Nat.zero_add]; show ((1 : Nat) : Rat) * _ = _; rw [show ((1 : Nat) : Rat) = 1 from rfl]; grind
  | succ m ih =>
    rw [show m + 1 + n = (m + n) + 1 by omega]
    show ((den ^ m * den : Nat) : Rat) * (i * rpow i (m + n)) = rpow i n
    rw [Rat.natCast_mul, ← ih]; grind

end

/-! ## One line -/

/-- What the pass has established, in the form that the lines need. -/
structure Ground (E : (Draw → Rat) → Rat) (π : Nat → Nat → Rat) (S : Draw → Nat) (Bad : Nat → Prop) (den w total : Nat)
    (names : Bin) (es : List Entry) : Prop where
  pos : 0 < den
  draws : Draws E π
  pair : ∀ v, 1 ≤ ind (Bad v) + ind (Bad (v ^^^ 1))
  ok : ∀ e ∈ es, e.Ok den π S names.get
  distinct : Entry.Distinct es
  q : ∀ r, lane w total (2 * r) = Slot.qsum (Entry.of es r)
  m : ∀ r, lane w total (2 * r + 1) = Slot.msum (Entry.of es r)

section
variable {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} {S : Draw → Nat} {Bad : Nat → Prop} {den w total : Nat}
  {names : Bin} {es : List Entry}

theorem Ground.unit (G : Ground E π S Bad den w total names es) :
    (den : Rat) * (den : Rat)⁻¹ = 1 ∧ 0 ≤ (den : Rat)⁻¹ := by
  have hd : (0 : Rat) < den := by exact_mod_cast G.pos
  exact ⟨Rat.mul_inv_cancel _ (by grind), Rat.le_of_lt (Rat.inv_pos.2 hd)⟩

/-- The probabilities of the slots, from the numerators that the kernel reads. -/
theorem Ground.rates (G : Ground E π S Bad den w total names es) :
    Rates π es (fun r => (lane w total (2 * r) : Rat) * (den : Rat)⁻¹)
      (fun r => ((den - lane w total (2 * r + 1) : Nat) : Rat) * (den : Rat)⁻¹) := by
  obtain ⟨hi, i₀⟩ := G.unit
  have cast₀ (a : Nat) : (0 : Rat) ≤ a := by exact_mod_cast Nat.zero_le a
  have slot (r : Nat) := Slot.bounds G.draws (den := den) (es := Entry.of es r) fun e he =>
    ⟨(G.ok e (List.mem_filter.1 he).1).none, (G.ok e (List.mem_filter.1 he).1).some, (G.ok e (List.mem_filter.1 he).1).le⟩
  have off (r : Nat) : ((den - lane w total (2 * r + 1) : Nat) : Rat) * (den : Rat)⁻¹ ≤ Slot.offP π (Entry.of es r) ∧
      (lane w total (2 * r) : Rat) * (den : Rat)⁻¹ * (((den - lane w total (2 * r + 1) : Nat) : Rat) * (den : Rat)⁻¹)
        ≤ Slot.onP π (Entry.of es r) := by
    obtain ⟨y₀, _, yM, x₀, _, xl⟩ := slot r
    rw [← G.q r, ← G.m r, Rat.div_def, Rat.div_def] at xl
    rw [← G.m r, Rat.div_def] at yM
    by_cases le : lane w total (2 * r + 1) ≤ den
    · have cast : ((den - lane w total (2 * r + 1) : Nat) : Rat) + (lane w total (2 * r + 1) : Rat) = den := by
        rw [← Rat.natCast_add, Nat.sub_add_cancel le]
      generalize ((den - lane w total (2 * r + 1) : Nat) : Rat) = u at *
      generalize (lane w total (2 * r + 1) : Rat) = M at *
      generalize (lane w total (2 * r) : Rat) = Q at *
      generalize (den : Rat)⁻¹ = i at *
      have e : u * i = 1 - M * i := by grind
      rw [e]; exact ⟨yM, xl⟩
    · rw [Nat.sub_eq_zero_of_le (Nat.le_of_lt (Nat.lt_of_not_le le)), show ((0 : Nat) : Rat) = 0 from rfl, Rat.zero_mul,
        Rat.mul_zero]
      exact ⟨y₀, x₀⟩
  refine ⟨fun r => Rat.mul_nonneg (cast₀ _) i₀, fun r => Rat.mul_nonneg (cast₀ _) i₀, fun r => (slot r).2.1,
    fun r => (off r).1, fun r => ?_, fun r => (off r).2⟩
  have := (slot r).2.2.2.2.1
  rwa [← G.q r, Rat.div_def] at this

/-- The window of the slots `rs`, with its numbers. -/
noncomputable def window (π : Nat → Nat → Rat) (den w total cap : Nat) (es : List Entry) (rs : List Nat) (h : Nat) : Window where
  Γ := ops es rs
  L := listed es rs h
  f := quiet (fun r => ((den - lane w total (2 * r + 1) : Nat) : Rat) * (den : Rat)⁻¹) rs
    * esym (rs.map fun r => ((min (lane w total (2 * r)) cap : Nat) : Rat) * (den : Rat)⁻¹) h
  W := mass π es rs h

/-- One line: its window is right, and the kernel has added its numbers. -/
theorem line_sound (G : Ground E π S Bad den w total names es) {N : Nat} {sp : Spec} {s F W : Nat} {k : Nat → Nat → Nat → Bool}
    (h : lineOk den w names total N sp s F W k = true) :
    ∃ F' W', k (s + sp.n) F' W' = true ∧
      (window π den w total sp.cap es (span s sp.n []) sp.h).Ok E (fun o => Bad (S o)) ∧
      (∀ r ∈ span s sp.n [], s ≤ r ∧ r < s + sp.n) ∧
      (F' : Rat) * (rpow (den : Rat)⁻¹ N * rpow (den : Rat)⁻¹ N)
        = (F : Rat) * (rpow (den : Rat)⁻¹ N * rpow (den : Rat)⁻¹ N) + (window π den w total sp.cap es (span s sp.n []) sp.h).f ∧
      (W : Rat) * rpow (den : Rat)⁻¹ N + (window π den w total sp.cap es (span s sp.n []) sp.h).W
        ≤ (W' : Rat) * rpow (den : Rat)⁻¹ N := by
  obtain ⟨hi, i₀⟩ := G.unit
  obtain ⟨half, h⟩ := test_iff.1 h
  obtain ⟨most, h⟩ := test_iff.1 h
  obtain ⟨fit, h⟩ := test_iff.1 h
  obtain ⟨dom, h⟩ := test_iff.1 h
  have half : sp.n < 2 * sp.h := Eq.mp Nat.blt_eq half
  have most : sp.h ≤ sp.n := Nat.le_of_ble_eq_true most
  have fit : sp.n ≤ N := Nat.le_of_ble_eq_true fit
  have dom : sp.cap ^ sp.h * den ^ (sp.n - sp.h) ≤ sp.low ^ (sp.n - sp.h) * den ^ sp.h := Nat.le_of_ble_eq_true dom
  have start : Inv den w names total sp.cap sp.low [] [1] [1] 1 0 :=
    ⟨fun j => by cases j <;> rfl, fun j => by cases j <;> rfl, rfl, rfl, nofun⟩
  obtain ⟨c', c, B, inv, h⟩ := slots_sound start h
  generalize hrs : span s sp.n [] = rs at inv ⊢
  have len : rs.length = sp.n := by rw [← hrs, length_span]; rfl
  have mem (r : Nat) (hr : r ∈ rs) : s ≤ r ∧ r < s + sp.n := by
    rw [← hrs] at hr
    rcases mem_span.1 hr with h | h
    · cases h
    · exact h
  have nodup : rs.Nodup := hrs ▸ nodup_span .nil nofun
  have cast₀ (a : Nat) : (0 : Rat) ≤ a := by exact_mod_cast Nat.zero_le a
  -- the cap
  have dominated : rpow ((sp.cap : Rat) * (den : Rat)⁻¹) sp.h ≤ rpow ((sp.low : Rat) * (den : Rat)⁻¹) (rs.length - sp.h) := by
    rw [len, rpow_scale, rpow_scale]
    have le : ((sp.cap ^ sp.h * den ^ (sp.n - sp.h) : Nat) : Rat) ≤ ((sp.low ^ (sp.n - sp.h) * den ^ sp.h : Nat) : Rat) :=
      Rat.natCast_le_natCast.2 dom
    rw [Rat.natCast_mul, Rat.natCast_mul] at le
    have u₁ := rpow_unit hi (sp.n - sp.h)
    have u₂ := rpow_unit hi sp.h
    have p₁ := rpow_nonneg i₀ sp.h
    have p₂ := rpow_nonneg i₀ (sp.n - sp.h)
    have := Rat.mul_le_mul_of_nonneg_right le (Rat.mul_nonneg p₁ p₂)
    generalize ((sp.cap ^ sp.h : Nat) : Rat) = C at *
    generalize ((sp.low ^ (sp.n - sp.h) : Nat) : Rat) = L at *
    generalize ((den ^ (sp.n - sp.h) : Nat) : Rat) = D₁ at *
    generalize ((den ^ sp.h : Nat) : Rat) = D₂ at *
    generalize rpow (den : Rat)⁻¹ sp.h = I₂ at *
    generalize rpow (den : Rat)⁻¹ (sp.n - sp.h) = I₁ at *
    have e₁ : C * D₁ * (I₂ * I₁) = C * I₂ * (D₁ * I₁) := by grind
    have e₂ : L * D₂ * (I₂ * I₁) = L * I₁ * (D₂ * I₂) := by grind
    rw [e₁, e₂, u₁, u₂, Rat.mul_one, Rat.mul_one] at this
    exact this
  have B := bounds (h := sp.h) G.draws G.pair G.ok G.distinct G.rates nodup inv.x.symm (len ▸ half) (len ▸ most)
    (x' := fun r => ((min (lane w total (2 * r)) sp.cap : Nat) : Rat) * (den : Rat)⁻¹)
    (c := (sp.cap : Rat) * (den : Rat)⁻¹) (l := (sp.low : Rat) * (den : Rat)⁻¹) (Rat.mul_nonneg (cast₀ _) i₀)
    (fun r hr => ⟨Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 (inv.low r hr)) i₀,
      Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 (Nat.min_le_right _ _)) i₀,
      Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 (Nat.min_le_left _ _)) i₀⟩) dominated
  obtain ⟨floor, f₀, massle⟩ := B
  refine ⟨_, _, h, ⟨floor, f₀, mass_le_one G.draws G.ok G.distinct nodup (len ▸ half)⟩, mem, ?_, ?_⟩
  · -- the floor
    show ((F + B * nth c' sp.h * (den ^ (N - sp.n) * den ^ (N - sp.n)) : Nat) : Rat) * _ = _ + quiet _ rs * esym _ sp.h
    have scale := esym_scale hi (rs.map fun r => min (lane w total (2 * r)) sp.cap) sp.h
    rw [List.map_map, List.length_map, len] at scale
    have down := rpow_down hi (N - sp.n) sp.n
    rw [Nat.sub_add_cancel fit] at down
    rw [quiet_scale, show (fun r => ((min (lane w total (2 * r)) sp.cap : Nat) : Rat) * (den : Rat)⁻¹)
      = ((fun a : Nat => (a : Rat) * (den : Rat)⁻¹) ∘ fun r => min (lane w total (2 * r)) sp.cap) from rfl, scale, len,
      ← inv.B, ← inv.c', Rat.natCast_add, Rat.natCast_mul, Rat.natCast_mul, Rat.natCast_mul, ← down]
    grind
  · -- the mass
    show _ + mass π es rs sp.h ≤ ((W + (nth c sp.h + nth c (sp.n - sp.h)) * den ^ (N - sp.n) : Nat) : Rat) * _
    have s₁ := esym_scale hi (rs.map fun r => lane w total (2 * r)) sp.h
    have s₂ := esym_scale hi (rs.map fun r => lane w total (2 * r)) (sp.n - sp.h)
    rw [List.map_map, List.length_map, len] at s₁ s₂
    have down := rpow_down hi (N - sp.n) sp.n
    rw [Nat.sub_add_cancel fit] at down
    rw [len] at massle
    have massle : mass π es rs sp.h ≤ (nth c sp.h : Rat) * rpow (den : Rat)⁻¹ sp.n
        + (nth c (sp.n - sp.h) : Rat) * rpow (den : Rat)⁻¹ sp.n := by
      rw [inv.c, inv.c, ← s₁, ← s₂]; exact massle
    rw [Rat.natCast_add, Rat.natCast_mul, Rat.natCast_add, ← down] at *
    grind

/-- All lines: windows that do not share an operation, with the sums of their numbers. -/
theorem lines_sound (G : Ground E π S Bad den w total names es) {N : Nat} {specs : List Spec} {s F W : Nat}
    {k : Nat → Nat → Bool} (h : linesOk den w names total N specs s F W k = true) :
    ∃ F' W' ws, k F' W' = true ∧ (∀ v ∈ ws, v.Ok E (fun o => Bad (S o))) ∧ Window.Apart ws ∧
      (∀ v ∈ ws, ∀ j ∈ v.Γ, ∃ e ∈ es, e.j = j ∧ s ≤ e.slot) ∧
      (F' : Rat) * (rpow (den : Rat)⁻¹ N * rpow (den : Rat)⁻¹ N)
        = (F : Rat) * (rpow (den : Rat)⁻¹ N * rpow (den : Rat)⁻¹ N) + Window.floors ws ∧
      (W : Rat) * rpow (den : Rat)⁻¹ N + Window.masses ws ≤ (W' : Rat) * rpow (den : Rat)⁻¹ N := by
  induction specs generalizing s F W with
  | nil => exact ⟨F, W, [], h, nofun, .nil, nofun, by simp only [Window.floors]; grind, by simp only [Window.masses]; grind⟩
  | cons sp specs ih =>
    obtain ⟨F₁, W₁, h, ok, mem, eF, eW⟩ := line_sound G
      (show lineOk den w names total N sp s F W (fun s F W => linesOk den w names total N specs s F W k) = true from h)
    obtain ⟨F₂, W₂, ws, h, oks, apart, mems, eF', eW'⟩ := ih h
    have inside (j : Nat) (hj : j ∈ (window π den w total sp.cap es (span s sp.n []) sp.h).Γ) :
        ∃ e ∈ es, e.j = j ∧ s ≤ e.slot ∧ e.slot < s + sp.n := by
      obtain ⟨e, he, slot, same⟩ := mem_ops.1 hj
      exact ⟨e, he, same, mem _ slot⟩
    refine ⟨F₂, W₂, _ :: ws, h, List.forall_mem_cons.2 ⟨ok, oks⟩, List.pairwise_cons.2 ⟨fun v hv j hj hj' => ?_, apart⟩,
      List.forall_mem_cons.2 ⟨fun j hj => ?_, fun v hv j hj => ?_⟩, ?_, ?_⟩
    · obtain ⟨e, he, same, _, lt⟩ := inside j hj
      obtain ⟨e', he', same', ge⟩ := mems v hv j hj'
      obtain rfl := G.distinct.inj he he' (same.trans same'.symm)
      omega
    · obtain ⟨e, he, same, ge, _⟩ := inside j hj
      exact ⟨e, he, same, ge⟩
    · obtain ⟨e, he, same, ge⟩ := mems v hv j hj
      exact ⟨e, he, same, by omega⟩
    · simp only [Window.floors]; grind
    · simp only [Window.masses]; grind

/-- **The floor.**  If the check accepts, every decoder fails at least with the probability `x / y`. -/
theorem ground_floor (G : Ground E π S Bad den w total names es) {N x y : Nat} {specs : List Spec}
    (h : floorOk den w names total N specs x y = true) : (x : Rat) / y ≤ E fun o => ind (Bad (S o)) := by
  obtain ⟨hi, i₀⟩ := G.unit
  obtain ⟨ypos, h⟩ := test_iff.1 h
  obtain ⟨F, W, ws, h, oks, apart, _, eF, eW⟩ := lines_sound G h
  have y₀ : (0 : Rat) < y := by exact_mod_cast (Eq.mp Nat.blt_eq ypos)
  have h : x * (den ^ N * den ^ N * den ^ N) ≤ y * F * (den ^ N - W) := Nat.le_of_ble_eq_true h
  have once := G.draws.floor_once oks apart
  obtain ⟨gain, _, f₀, m₀⟩ := G.draws.gain_ge oks
  have cast₀ (a : Nat) : (0 : Rat) ≤ a := by exact_mod_cast Nat.zero_le a
  have yi : (y : Rat) * (y : Rat)⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
  have yi₀ : 0 ≤ (y : Rat)⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 y₀)
  have unit := rpow_unit hi N
  have r₀ := rpow_nonneg i₀ N
  rw [Rat.div_def]
  by_cases le : W ≤ den ^ N
  · have cast : ((den ^ N - W : Nat) : Rat) + (W : Rat) = ((den ^ N : Nat) : Rat) := by
      rw [← Rat.natCast_add, Nat.sub_add_cancel le]
    have h' : ((x * (den ^ N * den ^ N * den ^ N) : Nat) : Rat) ≤ ((y * F * (den ^ N - W) : Nat) : Rat) :=
      Rat.natCast_le_natCast.2 h
    simp only [Rat.natCast_mul] at h'
    rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.zero_mul, Rat.zero_add] at eF eW
    refine Rat.le_trans ?_ (Rat.le_trans gain once)
    have x₀ := cast₀ x
    have F₀ := cast₀ F
    have W₀ := cast₀ W
    have V₀ := cast₀ (den ^ N - W)
    generalize ((den ^ N : Nat) : Rat) = D at *
    generalize ((den ^ N - W : Nat) : Rat) = V at *
    generalize rpow (den : Rat)⁻¹ N = r at *
    generalize (y : Rat)⁻¹ = yi' at *
    generalize Window.floors ws = fs at *
    generalize Window.masses ws = ms at *
    generalize (x : Rat) = x' at *
    generalize (y : Rat) = y' at *
    generalize (F : Rat) = F' at *
    generalize (W : Rat) = W' at *
    -- `x' D³ ≤ y' F' V`, `D r = 1`, `V + W' = D`, `F' r r = fs`, `ms ≤ W' r`
    have e₃ : V * r = 1 - W' * r := by
      have := congrArg (fun t => t * r) cast
      simp only [unit] at this
      grind
    have V₁ : 0 ≤ 1 - W' * r := e₃ ▸ Rat.mul_nonneg V₀ r₀
    have step₁ := Rat.mul_le_mul_of_nonneg_right h' (Rat.mul_nonneg (Rat.mul_nonneg r₀ r₀) r₀)
    have e₁ : x' * (D * D * D) * (r * r * r) = x' * ((D * r) * (D * r) * (D * r)) := by grind
    have e₂ : y' * F' * V * (r * r * r) = y' * (F' * (r * r) * (V * r)) := by grind
    rw [e₁, e₂, e₃, unit, Rat.one_mul, Rat.one_mul, Rat.mul_one] at step₁
    have step₂ := Rat.mul_le_mul_of_nonneg_right step₁ yi₀
    have e₄ : y' * (F' * (r * r) * (1 - W' * r)) * yi' = (y' * yi') * (F' * (r * r) * (1 - W' * r)) := by grind
    rw [e₄, yi, Rat.one_mul, eF] at step₂
    have step₃ := Rat.mul_le_mul_of_nonneg_left (show 1 - W' * r ≤ 1 - ms by grind) f₀
    exact Rat.le_trans step₂ step₃
  · have zero : x = 0 := by
      rw [Nat.sub_eq_zero_of_le (Nat.le_of_lt (Nat.lt_of_not_le le)), Nat.mul_zero] at h
      have pos : 0 < den ^ N * den ^ N * den ^ N :=
        Nat.mul_pos (Nat.mul_pos (Nat.pow_pos G.pos) (Nat.pow_pos G.pos)) (Nat.pow_pos G.pos)
      cases Nat.eq_zero_or_pos x with
      | inl z => exact z
      | inr p => exact absurd (Nat.le_zero.1 h) (Nat.ne_of_gt (Nat.mul_pos p pos))
    rw [zero, show ((0 : Nat) : Rat) = 0 from rfl, Rat.zero_mul]
    exact G.draws.nonneg fun o => ind_nonneg _

end
end Line

/-! ## The circuit -/

namespace Backward
open Tables (isFill isFill_sound parities_lt)

/-- The masks are what their names say, and all detectors are followed. -/
def masksOk (P : Backward) : Bool :=
  Nat.beq (Nat.succ P.low) (Nat.pow 2 P.K) && isFill P.K 1 P.q P.ones && Nat.ble 66 P.K
    && Nat.beq (Nat.succ P.window) (Nat.pow 2 (Nat.mul 33 P.span)) && Nat.beq (Nat.succ P.keep) (Nat.pow 2 (Nat.add P.count 2))

theorem masks_sound {P : Backward} (h : masksOk P = true) : P.Masks ∧ P.keep + 1 = 2 ^ (P.count + 2) := by
  simp only [masksOk, Bool.and_eq_true, Nat.beq_eq, Nat.ble_eq] at h
  obtain ⟨⟨⟨⟨a, b⟩, c⟩, d⟩, e⟩ := h
  exact ⟨⟨a, c, isFill_sound (by omega) b, d⟩, e⟩

/-- **The lanes of the accounts** are the numerators of the slots. -/
theorem lane_owed {w den : Nat} {es : List Entry} (small : ∀ e ∈ es, e.q ≤ e.m ∧ e.m ≤ den) (room : es.length * den < 2 ^ w)
    (r : Nat) :
    (lane w (owed w es) (2 * r) = Slot.qsum (Entry.of es r) ∧ lane w (owed w es) (2 * r + 1) = Slot.msum (Entry.of es r)) ∧
      Slot.qsum (Entry.of es r) ≤ es.length * den ∧ Slot.msum (Entry.of es r) ≤ es.length * den := by
  induction es generalizing r with
  | nil => simp [owed, Entry.of, Slot.qsum, Slot.msum, lane]
  | cons e es ih =>
    obtain ⟨⟨qm, md⟩, small⟩ := List.forall_mem_cons.1 small
    have step : (e :: es).length * den = es.length * den + den := Nat.succ_mul _ _
    rw [step] at room ⊢
    have ih := fun r => ih small (by omega) r
    have m_lt : e.m < 2 ^ w := by omega
    have q_lt : e.q < 2 ^ w := by omega
    have term : (e.q + e.m <<< w) <<< (2 * w * e.slot) = e.q <<< (w * (2 * e.slot)) + e.m <<< (w * (2 * e.slot + 1)) := by
      simp only [Nat.shiftLeft_eq]
      rw [show 2 * w * e.slot = w * (2 * e.slot) by rw [Nat.mul_comm 2 w, Nat.mul_assoc], Nat.add_mul, Nat.mul_assoc,
        ← Nat.pow_add, show w + w * (2 * e.slot) = w * (2 * e.slot + 1) by rw [Nat.mul_add, Nat.mul_one, Nat.add_comm]]
    have lane_t (j : Nat) : lane w ((e.q + e.m <<< w) <<< (2 * w * e.slot)) j
        = (if j = 2 * e.slot then e.q else 0) + (if j = 2 * e.slot + 1 then e.m else 0) := by
      rw [term, lane_add, lane_single q_lt, lane_single m_lt]
      intro j; rw [lane_single q_lt, lane_single m_lt]; split <;> split <;> omega
    have bound (j : Nat) : lane w (owed w es) j ≤ es.length * den := by
      obtain ⟨⟨a, b⟩, c, d⟩ := ih (j / 2)
      cases Nat.mod_two_eq_zero_or_one j with
      | inl h => rw [show j = 2 * (j / 2) by omega, a]; exact c
      | inr h => rw [show j = 2 * (j / 2) + 1 by omega, b]; exact d
    have all (j : Nat) : lane w (owed w (e :: es)) j
        = lane w ((e.q + e.m <<< w) <<< (2 * w * e.slot)) j + lane w (owed w es) j :=
      lane_add (fun j => by rw [lane_t]; have := bound j; split <;> split <;> omega) j
    have of_cons : Entry.of (e :: es) r = if e.slot = r then e :: Entry.of es r else Entry.of es r := by
      simp only [Entry.of, List.filter_cons, beq_iff_eq]
    obtain ⟨⟨a, b⟩, c, d⟩ := ih r
    rw [all, all, lane_t, lane_t, a, b, of_cons]
    by_cases s : e.slot = r
    · rw [if_pos s]; subst s
      simp only [Slot.qsum, Slot.msum, eq_self, if_true, if_false,
        show (2 * e.slot = 2 * e.slot + 1) = False from eq_false (by omega),
        show (2 * e.slot + 1 = 2 * e.slot) = False from eq_false (by omega)]
      exact ⟨⟨by omega, by omega⟩, by omega, by omega⟩
    · rw [if_neg s]
      simp only [if_false, show (2 * r = 2 * e.slot) = False from eq_false (by omega),
        show (2 * r = 2 * e.slot + 1) = False from eq_false (by omega),
        show (2 * r + 1 = 2 * e.slot) = False from eq_false (by omega),
        show (2 * r + 1 = 2 * e.slot + 1) = False from eq_false (by omega)]
      exact ⟨⟨by omega, by omega⟩, by omega, by omega⟩

/-- With all detectors followed, what is seen tells the detectors and the observable. -/
theorem view_all {P : Backward} {Ci : Circuit} (keep : P.keep + 1 = 2 ^ (P.count + 2))
    (dets : Ci.detectors.length = P.count) (obs : Ci.observables.length = 1) (m : Nat → Bool) :
    view P Ci m >>> 2 = parities m Ci.detectors ∧ view P Ci m % 4 = parities m Ci.observables := by
  have o := parities_lt m Ci.observables
  have d := parities_lt m Ci.detectors
  rw [obs] at o
  rw [dets] at d
  have four : 2 ^ (P.count + 2) = 4 * 2 ^ P.count := by rw [Nat.pow_add]; omega
  have disjoint : parities m Ci.observables &&& parities m Ci.detectors <<< 2 = 0 := by
    apply Nat.eq_of_testBit_eq; intro i
    rw [Nat.testBit_and, Nat.testBit_shiftLeft, Nat.zero_testBit]
    by_cases hi : 2 ≤ i
    · have : parities m Ci.observables < 2 ^ i :=
        Nat.lt_of_lt_of_le (show parities m Ci.observables < 2 ^ 2 by omega) (Nat.pow_le_pow_right (by decide) hi)
      rw [Nat.testBit_lt_two_pow this, Bool.false_and]
    · simp [hi]
  have value : view P Ci m = parities m Ci.observables + 4 * parities m Ci.detectors := by
    rw [view, xor_eq_add disjoint, show P.keep = 2 ^ (P.count + 2) - 1 by omega, Nat.and_two_pow_sub_one_eq_mod,
      Nat.shiftLeft_eq, Nat.mod_eq_of_lt (by omega)]
    omega
  rw [value, Nat.shiftRight_eq_div_pow]
  constructor <;> omega

private theorem sum_eq (accs : List Nat) : (List.rec 0 (fun a _ ih => Nat.add a ih) accs : Nat) = accs.sum := by
  induction accs with
  | nil => rfl
  | cons a accs ih => rw [List.sum_cons, ← ih]; rfl

/-- **A floor for a circuit.**  If the kernel accepts the pass and the lines of a certificate, then every decoder `D` has at
least the logical error rate `x / y`. -/
theorem floor_sound {P : Backward} {Ci : Circuit} {names : Bin} {N b X Z n M x y : Nat} {accs : List Nat}
    {specs : List Line.Spec} (masks : masksOk P = true) (read : P.resultsOk N Ci = true)
    (legs : P.Legs Ci.den names Ci.ops b X Z accs n) (paid : P.paidOk Ci.den n accs = true)
    (floor : Line.floorOk Ci.den P.w names P.total M specs x y = true) (D : Nat → Nat) : (x : Rat) / y ≤ Ci.ler D := by
  obtain ⟨hP, keep⟩ := masks_sound masks
  obtain ⟨dets, obs, hv⟩ := results_sound read
  have start := view_none (P := P) Ci
  obtain ⟨es, tail, sum, len⟩ := legs.sound hP hv start
  simp only [paidOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq, sum_eq] at paid
  obtain ⟨⟨pos, room⟩, total⟩ := paid
  have room : es.length * Ci.den < 2 ^ P.w :=
    Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ (Nat.le_trans tail.short len)) room
  have lanes := lane_owed (w := P.w) (fun e he => ⟨(tail.entries e he).2.2, (tail.entries e he).1.le⟩) room
  rw [← sum, total] at lanes
  -- the decoder
  let Bad : Nat → Prop := fun v => D (v >>> 2) ≠ v % 4
  have pair (v : Nat) : 1 ≤ ind (Bad v) + ind (Bad (v ^^^ 1)) := by
    by_cases b : Bad v
    · rw [ind_true b]; have := ind_nonneg (Bad (v ^^^ 1)); grind
    · have e : D (v >>> 2) = v % 4 := Classical.not_not.1 b
      have b' : Bad (v ^^^ 1) := by
        show D ((v ^^^ 1) >>> 2) ≠ (v ^^^ 1) % 4
        have s : (v ^^^ 1) >>> 2 = v >>> 2 := by rw [Nat.shiftRight_xor_distrib]; simp
        rw [s, e]
        intro eq
        have key (a b : Nat) (h : a % 4 = b % 4) : a.testBit 0 = b.testBit 0 := by
          rw [Nat.testBit_zero, Nat.testBit_zero, show a % 2 = b % 2 by omega]
        have bit := key _ _ eq
        rw [Nat.testBit_xor, show Nat.testBit 1 0 = true by decide] at bit
        cases h : v.testBit 0 <;> rw [h] at bit <;> exact absurd bit (by decide)
      rw [ind_true b']; have := ind_nonneg (Bad v); grind
  have law : Ci.ler D
      = Draw.expect Ci.den (Draw.nums Ci.ops) (fun o => ind (Bad (Draw.sight (view P Ci) Ci.ops o))) Draw.zero := by
    rw [← Draw.law hv start Ci.den (fun v => ind (Bad v)) Ci.ops]
    show outcome Ci.den (fun s => if D (parities s.m Ci.detectors) = parities s.m Ci.observables then 0 else 1) Ci.ops .none
      = outcome Ci.den (fun s => ind (D (view P Ci s.m >>> 2) ≠ view P Ci s.m % 4)) Ci.ops .none
    congr 1; funext s
    obtain ⟨d, o⟩ := view_all keep dets obs s.m
    rw [d, o]
    by_cases e : D (parities s.m Ci.detectors) = parities s.m Ci.observables
    · rw [if_pos e, ind_false (not_not_intro e)]
    · rw [if_neg e, ind_true e]
  rw [law]
  exact Line.ground_floor (E := fun F => Draw.expect Ci.den (Draw.nums Ci.ops) F Draw.zero)
    ⟨pos, Draw.expect_draws pos tail.proper, pair, fun e he => (tail.entries e he).1, tail.distinct,
      fun r => (lanes r).1.1, fun r => (lanes r).1.2⟩ floor

end Backward
end LerProof
