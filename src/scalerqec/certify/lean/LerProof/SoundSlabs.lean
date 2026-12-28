import LerProof.SoundTrellis
/-!
# The kernel checks the windows of several slabs

`Trellis.slabOk` checks one slab, and its floor is the bound.  Here are several slabs that share no slot, such as the
slabs of the rounds of a memory experiment.  Their windows share no operation, so `Draws.floor_once` adds their floors:
the bound is `(Σ f) (1 - Σ W)`, where `W` is the probability that a window shows a listed pattern.  The kernel bounds
`W` by the two elementary symmetric polynomials of the probabilities of the slots, as for the lines.

The check is cut into pieces, each of which is one theorem that the kernel proves by evaluation: the sums over the paths
that begin in one layer (`Trellis.layerOk`), and the rest of one slab (`Trellis.slabStep`).  The certificate says what
each slab adds, so that no piece needs the result of another one, and the kernel needs no more memory than for the
largest piece.  `Trellis.Chain` puts the pieces together.

* `Trellis.layerOk`, `Trellis.slabStep`, `Trellis.sumOk`: the checks.
* `Trellis.ground_chain`, `Backward.chain_sound`: if the kernel accepts, every decoder fails at least that often.
-/
namespace LerProof
open DecoderProof
namespace Trellis
open Line (rpow rpow_nonneg nth laneOf capped capped_eq prodN Ground mulLin esymN nth_mulLin)

/-! ## The mass of the window of a slab -/

section
variable {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} {den : Nat} {S : Draw → Nat} {name : Nat → Nat}
  {es : List Entry} {rs : List Nat}

/-- A smaller number is a floor as well. -/
theorem Floor.lower (hE : Draws E π) {bad : Draw → Prop} {Γ : List Nat} {L : Draw → Rat} {f f' W : Rat}
    (F : Floor E bad Γ L f W) (le : f' ≤ f) : Floor E bad Γ L f' W :=
  { F with floor := fun G G₀ hG => Rat.le_trans (Rat.mul_le_mul_of_nonneg_right le (hE.nonneg G₀)) (F.floor G G₀ hG) }

theorem sel_nonneg (c k : Nat) (bs : List Bool) : 0 ≤ sel c k bs := Rat.add_nonneg (ind_nonneg _) (ind_nonneg _)

theorem sel_le_one {c k : Nat} (ne : c ≠ k) (bs : List Bool) : sel c k bs ≤ 1 := by
  show ind (Line.cnt bs = c) + ind (Line.cnt bs = k) ≤ 1
  by_cases a : Line.cnt bs = c
  · rw [ind_true a, ind_false (fun h => ne (a.symm.trans h))]; grind
  · rw [ind_false a]; have := ind_le_one (Line.cnt bs = k); grind

/-- The listed patterns have at most the probability one. -/
theorem mass_le_one (hE : Draws E π) (ok : ∀ e ∈ es, e.Ok den π S name) (distinct : Entry.Distinct es) (nodup : rs.Nodup)
    {sel : List Bool → Rat} (sel₁ : ∀ bs, sel bs ≤ 1) : mass π es rs sel ≤ 1 := by
  have eq : (E fun o => listed es rs sel o * 1) = mass π es rs sel * E (fun _ => 1) := by
    have form : (fun o => listed es rs sel o * 1) = fun o =>
        rsum (Line.all rs.length) fun bs => sel bs * (Line.shown es rs bs o * 1) := funext fun o => by
      rw [listed, ← rsum_mul_right]; exact rsum_congr fun bs _ => Rat.mul_assoc _ _ _
    rw [form, hE.sum, mass, ← rsum_mul_right]
    exact rsum_congr fun bs _ => by
      rw [hE.mul, Line.shown_expect hE distinct nodup bs (fun j _ => Skips.const 1 j), Rat.mul_assoc]
  have le := hE.mono (F := fun o => listed es rs sel o * 1) (G := fun _ => 1) fun o => by
    show listed es rs sel o * 1 ≤ 1
    rw [Rat.mul_one]
    refine Rat.le_trans (rsum_le fun bs _ => ?_) (Line.shown_sum_le (Line.good_of ok) rs o)
    have := Rat.mul_le_mul_of_nonneg_right (sel₁ bs) (Line.shown_nonneg (Line.good_of ok) rs bs o)
    rwa [Rat.one_mul] at this
  rwa [eq, hE.one, Rat.mul_one] at le

/-- The patterns with `c` or with `k` slots on are at most as likely as the products of the probabilities of their slots. -/
theorem mass_le {x u : Nat → Rat} (R : Line.Rates π es x u) (rs : List Nat) (c k : Nat) :
    mass π es rs (sel c k) ≤ Line.esym (rs.map x) c + Line.esym (rs.map x) k := by
  rw [← Line.esym_eq, ← Line.esym_eq, List.length_map, ← rsum_add, mass]
  refine rsum_le fun bs _ => ?_
  show (ind (Line.cnt bs = c) + ind (Line.cnt bs = k)) * Line.prob π es rs bs
    ≤ ind (Line.cnt bs = c) * Line.pick (rs.map x) bs + ind (Line.cnt bs = k) * Line.pick (rs.map x) bs
  have := Rat.mul_le_mul_of_nonneg_left (Line.prob_le R rs bs)
    (Rat.add_nonneg (ind_nonneg (Line.cnt bs = c)) (ind_nonneg (Line.cnt bs = k)))
  grind

end

/-! ## The functions of the kernel -/

/-- A slab: the layers `ls` of arcs, the potentials `pot` of the nodes, for every node the set `reach` of the nodes to
which gaps are followed, and the numbers of `Trellis.slabOk`. -/
structure Slab where
  pot : Bin
  reach : Bin
  nodes : List Nat
  start : Nat
  fin : Nat
  ls : List (List Arc)
  keys : List Keys
  theta : Nat
  capn : Nat
  low : Nat
  c : Nat
  k : Nat

/-- The coefficients of the product of `den + q z` over the slots.  The kernel evaluates the entries that are asked for
and what they need, which is little for the first entries; the lists are not forced. -/
noncomputable def polyK (den w total : Nat) (rs : List Nat) : List Nat :=
  List.rec (List.cons 1 List.nil) (fun r _ ih => mulLin den (laneOf w total (Nat.mul 2 r)) ih 0) rs

theorem nth_polyK (den w total : Nat) (rs : List Nat) (j : Nat) :
    nth (polyK den w total rs) j = esymN den (rs.map fun r => lane w total (2 * r)) j := by
  induction rs generalizing j with
  | nil =>
    cases j with
    | zero => rfl
    | succ j => show 0 = if j + 1 = 0 then 1 else 0; rw [if_neg (Nat.succ_ne_zero j)]
  | cons r rs ih =>
    show nth (mulLin den (lane w total (2 * r)) (polyK den w total rs) 0) j = _
    rw [nth_mulLin]
    cases j with
    | zero =>
      show den * nth (polyK den w total rs) 0 + lane w total (2 * r) * 0 = den * esymN den _ 0
      rw [ih, Nat.mul_zero, Nat.add_zero]
    | succ j =>
      show den * nth (polyK den w total rs) (j + 1) + lane w total (2 * r) * nth (polyK den w total rs) j
        = den * esymN den _ (j + 1) + lane w total (2 * r) * esymN den _ j
      rw [ih, ih]

/-- The sums over the paths that begin in the layer `A`, where `ls` are the layers behind it. -/
noncomputable def layerOk (q : Nat → Nat) (capn : Nat) (A : List Arc) (ls : List (List Arc)) : Bool :=
  allB (fun a => pushS q A (List.cons (a.tail, 1) List.nil) A (fun fam => bndOk q capn ls fam capn)) A

theorem allOk_nil (q : Nat → Nat) (capn : Nat) : allOk q capn [] = true := rfl

theorem allOk_cons {q : Nat → Nat} {capn : Nat} {A : List Arc} {ls : List (List Arc)} (here : layerOk q capn A ls = true)
    (rest : allOk q capn ls = true) : allOk q capn (A :: ls) = true :=
  test_iff.2 ⟨here, rest⟩

/-- The numbers of a slab as the kernel reads them: capped at `theta`. -/
noncomputable def Slab.rate (w total : Nat) (sp : Slab) : Nat → Nat := fun r => capped sp.theta (laneOf w total (Nat.mul 2 r))

/-- One slab, whose slots are the next ones from `s` on, without the sums over its paths.  `F` and `W` add up the floors
and the masses of the slabs, as numerators over `den ^ (2 N)` and `den ^ N`. -/
noncomputable def slabStep (den w : Nat) (names : Bin) (total N : Nat) (sp : Slab) (s F W : Nat) (cont : Nat → Nat → Nat → Bool) :
    Bool :=
  if! (ascOk (slots sp.ls) s) then
  (if! (allB (fun r => Nat.blt r (Nat.add s (slots sp.ls).length)) (slots sp.ls)) then
  (if! (ascOk sp.nodes 0) then
  (if! (allB (fun A => allB (fun a => Nat.beq (names.get a.slot) (Nat.xor (sp.pot.get a.tail) (sp.pot.get a.head))) A) sp.ls) then
  (if! (Nat.beq (Nat.xor (sp.pot.get sp.start) (sp.pot.get sp.fin)) 1) then
  (if! (allB (fun r => Nat.ble sp.low (laneOf w total (Nat.mul 2 r))) (slots sp.ls)) then
  (if! (Nat.blt sp.k sp.c) then (if! (Nat.beq (Nat.add sp.c sp.k) sp.ls.length) then
  (if! (Nat.ble (Nat.mul (Nat.pow sp.capn sp.c) (Nat.pow den sp.k)) (Nat.mul (Nat.pow sp.low sp.k) (Nat.pow den sp.c))) then
  (if! (Nat.ble (slots sp.ls).length N) then
  (if! (Nat.ble (Nat.add (slots sp.ls).length sp.c) (Nat.mul 2 N)) then
    (dp (sp.rate w total)
      (fun a b => Nat.beq (Nat.mod (Nat.shiftRight (sp.reach.get a) b) 2) 1) sp.nodes sp.fin sp.ls sp.keys
      (fun Fm =>
        strict (Nat.add F (Nat.mul (Nat.mul (prodK den w total (slots sp.ls)) (nth (Fm (Mode.run sp.start)) sp.k))
          (Nat.pow den (Nat.sub (Nat.mul 2 N) (Nat.add (slots sp.ls).length sp.c))))) (fun F' =>
        strict (Nat.add W (Nat.mul (Nat.add (nth (polyK den w total (slots sp.ls)) sp.c)
            (nth (polyK den w total (slots sp.ls)) sp.k)) (Nat.pow den (Nat.sub N (slots sp.ls).length))))
          (fun W' => cont (Nat.add s (slots sp.ls).length) F' W'))))
  else false) else false) else false) else false) else false) else false) else false) else false) else false) else false)
  else false

/-- What a slab hands on: the next slot is `s₁`, the floors are at least `F₁`, and the masses at most `W₁`. -/
noncomputable def reached (s₁ F₁ W₁ : Nat) : Nat → Nat → Nat → Bool :=
  fun s F W => if! (Nat.beq s s₁) then (if! (Nat.ble F₁ F) then Nat.ble W W₁ else false) else false

/-- The checked slabs, one after the other: from the slot `s` on, they take the floors from `F` to at least `Fe` and the
masses from `W` to at most `We`. -/
inductive Chain (den w : Nat) (names : Bin) (total N : Nat) : List Slab → Nat → Nat → Nat → Nat → Nat → Prop
  | done (s F W : Nat) : Chain den w names total N [] s F W F W
  | more (sp : Slab) (sps : List Slab) (s F W s₁ F₁ W₁ Fe We : Nat)
      (paths : allOk (sp.rate w total) sp.capn sp.ls = true)
      (step : slabStep den w names total N sp s F W (reached s₁ F₁ W₁) = true)
      (rest : Chain den w names total N sps s₁ F₁ W₁ Fe We) : Chain den w names total N (sp :: sps) s F W Fe We

/-- **The check of the sum.**  `x / y` is at most `(Σ f) (1 - Σ W)` for the numerators `F` and `W` of the two sums. -/
noncomputable def sumOk (den N F W x y : Nat) : Bool :=
  if! (Nat.blt 0 y) then
    Nat.ble (Nat.mul x (Nat.mul (Nat.mul (Nat.pow den N) (Nat.pow den N)) (Nat.pow den N)))
      (Nat.mul (Nat.mul y F) (Nat.sub (Nat.pow den N) W))
  else false

/-! ## What they prove -/

section
variable {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} {S : Draw → Nat} {Bad : Nat → Prop} {den w total : Nat}
  {names : Bin} {es : List Entry}

/-- One slab: its window is right, and the kernel has added its numbers. -/
theorem slab_sound (G : Ground E π S Bad den w total names es) {N : Nat} {sp : Slab} {s F W : Nat}
    {cont : Nat → Nat → Nat → Bool} (paths : allOk (sp.rate w total) sp.capn sp.ls = true)
    (h : slabStep den w names total N sp s F W cont = true) :
    ∃ F' W' v, cont (s + (slots sp.ls).length) F' W' = true ∧ Window.Ok E (fun o => Bad (S o)) v ∧
      (∀ j ∈ v.Γ, ∃ e ∈ es, e.j = j ∧ s ≤ e.slot ∧ e.slot < s + (slots sp.ls).length) ∧
      (F' : Rat) * (rpow (den : Rat)⁻¹ N * rpow (den : Rat)⁻¹ N)
        = (F : Rat) * (rpow (den : Rat)⁻¹ N * rpow (den : Rat)⁻¹ N) + v.f ∧
      (W : Rat) * rpow (den : Rat)⁻¹ N + v.W ≤ (W' : Rat) * rpow (den : Rat)⁻¹ N := by
  obtain ⟨hi, i₀⟩ := G.unit
  obtain ⟨asc, h⟩ := test_iff.1 h
  obtain ⟨inside, h⟩ := test_iff.1 h
  obtain ⟨ascn, h⟩ := test_iff.1 h
  obtain ⟨arcs, h⟩ := test_iff.1 h
  obtain ⟨logical, h⟩ := test_iff.1 h
  obtain ⟨lows, h⟩ := test_iff.1 h
  obtain ⟨more, h⟩ := test_iff.1 h
  obtain ⟨len, h⟩ := test_iff.1 h
  obtain ⟨dom, h⟩ := test_iff.1 h
  obtain ⟨fit, h⟩ := test_iff.1 h
  obtain ⟨fit₂, h⟩ := test_iff.1 h
  generalize hq' : sp.rate w total = q at paths h
  generalize (fun a b => Nat.beq (Nat.mod (Nat.shiftRight (sp.reach.get a) b) 2) 1) = R at h
  have value := dp_sound _ _ _ _ h
  simp only [strict_eq] at value
  have qmin (r : Nat) : q r = min (lane w total (2 * r)) sp.theta := by rw [← hq']; exact capped_eq sp.theta _
  have cast₀ (a : Nat) : (0 : Rat) ≤ a := by exact_mod_cast Nat.zero_le a
  have hq : ∀ r, (fun r => (q r : Rat) * (den : Rat)⁻¹) r = (q r : Rat) * (den : Rat)⁻¹ := fun _ => rfl
  have more : sp.k < sp.c := Eq.mp Nat.blt_eq more
  have len : sp.c + sp.k = sp.ls.length := Nat.eq_of_beq_eq_true len
  have dom : sp.capn ^ sp.c * den ^ sp.k ≤ sp.low ^ sp.k * den ^ sp.c := Nat.le_of_ble_eq_true dom
  have fit : (slots sp.ls).length ≤ N := Nat.le_of_ble_eq_true fit
  have fit₂ : (slots sp.ls).length + sp.c ≤ 2 * N := Nat.le_of_ble_eq_true fit₂
  have arcs : ∀ A ∈ sp.ls, ∀ a ∈ A, names.get a.slot = sp.pot.get a.tail ^^^ sp.pot.get a.head := fun A hA a ha =>
    Nat.eq_of_beq_eq_true (allB_sound (allB_sound arcs A hA) a ha)
  have logical : sp.pot.get sp.start ^^^ sp.pot.get sp.fin = 1 := Nat.eq_of_beq_eq_true logical
  have lows : ∀ r ∈ slots sp.ls, sp.low ≤ lane w total (2 * r) := fun r hr => Nat.le_of_ble_eq_true (allB_sound lows r hr)
  have range : ∀ r ∈ slots sp.ls, s ≤ r ∧ r < s + (slots sp.ls).length := fun r hr =>
    ⟨(asc_sound asc).2 r hr, Eq.mp Nat.blt_eq (allB_sound inside r hr)⟩
  have nodup := (asc_sound asc).1
  have ne : sp.c ≠ sp.k := by omega
  have floor := Trellis.floor (R := R) (nodes := sp.nodes) (start := sp.start) (fin := sp.fin) G.draws G.pair G.ok G.distinct
    G.rates nodup (asc_sound ascn).1 arcs logical
    (x' := fun r => (q r : Rat) * (den : Rat)⁻¹) (cap := (sp.capn : Rat) * (den : Rat)⁻¹)
    (low := (sp.low : Rat) * (den : Rat)⁻¹)
    (Rat.mul_nonneg (cast₀ _) i₀) (Rat.mul_nonneg (cast₀ _) i₀) (fun r => Rat.mul_nonneg (cast₀ _) i₀)
    (fun r hr => ⟨Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 (lows r hr)) i₀,
      Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 (by rw [qmin]; exact Nat.min_le_left _ _)) i₀⟩)
    (all_sound hq i₀ sp.capn paths) (c := sp.c) (k := sp.k) ne (dominated_of hi i₀ dom)
  have rows := rowsF_sound hq i₀ R sp.nodes sp.fin sp.ls sp.keys (.run sp.start) sp.c sp.k
  rw [val, if_pos len] at rows
  have q₀ := Line.quiet_nonneg G.rates.u_nonneg (slots sp.ls)
  have r₀ (n : Nat) := rpow_nonneg i₀ n
  have qs : Line.quiet (fun r => ((den - lane w total (2 * r + 1) : Nat) : Rat) * (den : Rat)⁻¹) (slots sp.ls)
      = ((prodK den w total (slots sp.ls) : Nat) : Rat) * rpow (den : Rat)⁻¹ (slots sp.ls).length := by
    rw [prodK_eq]; exact Line.quiet_scale (fun r => den - lane w total (2 * r + 1)) (slots sp.ls)
  refine ⟨_, _, ⟨Line.ops es (slots sp.ls), listed es (slots sp.ls) (sel sp.c sp.k),
    Line.quiet (fun r => ((den - lane w total (2 * r + 1) : Nat) : Rat) * (den : Rat)⁻¹) (slots sp.ls)
      * ((nth (rowsF q R sp.nodes sp.fin sp.ls sp.keys (.run sp.start)) sp.k : Rat) * rpow (den : Rat)⁻¹ sp.c),
    mass π es (slots sp.ls) (sel sp.c sp.k)⟩, value,
    ⟨Floor.lower G.draws floor (Rat.mul_le_mul_of_nonneg_left rows q₀),
      Rat.mul_nonneg q₀ (Rat.mul_nonneg (cast₀ _) (r₀ _)),
      mass_le_one G.draws G.ok G.distinct nodup (sel_le_one ne)⟩, fun j hj => ?_, ?_, ?_⟩
  · obtain ⟨e, he, slot, same⟩ := Line.mem_ops.1 hj
    exact ⟨e, he, same, range _ slot⟩
  · -- the floor
    show ((F + prodK den w total (slots sp.ls) * nth (rowsF q R sp.nodes sp.fin sp.ls sp.keys (.run sp.start)) sp.k
      * den ^ (2 * N - ((slots sp.ls).length + sp.c)) : Nat) : Rat) * _ = _ + _ * _
    have down : ((den ^ (2 * N - ((slots sp.ls).length + sp.c)) : Nat) : Rat) * (rpow (den : Rat)⁻¹ N * rpow (den : Rat)⁻¹ N)
        = rpow (den : Rat)⁻¹ (slots sp.ls).length * rpow (den : Rat)⁻¹ sp.c := by
      rw [← rpow_add, show N + N = (2 * N - ((slots sp.ls).length + sp.c)) + ((slots sp.ls).length + sp.c) by omega,
        Line.rpow_down hi, rpow_add]
    rw [qs, Rat.natCast_add, Rat.natCast_mul, Rat.natCast_mul]
    generalize ((den ^ (2 * N - ((slots sp.ls).length + sp.c)) : Nat) : Rat) = D at *
    generalize rpow (den : Rat)⁻¹ N * rpow (den : Rat)⁻¹ N = rr at *
    generalize rpow (den : Rat)⁻¹ (slots sp.ls).length = pn at *
    generalize rpow (den : Rat)⁻¹ sp.c = pc at *
    generalize ((prodK den w total (slots sp.ls) : Nat) : Rat) = B at *
    generalize ((nth (rowsF q R sp.nodes sp.fin sp.ls sp.keys (.run sp.start)) sp.k : Nat) : Rat) = V at *
    have e : (F + B * V * D) * rr = F * rr + B * V * (D * rr) := by grind
    rw [e, down]; grind
  · -- the mass
    show _ + mass π es (slots sp.ls) (sel sp.c sp.k)
      ≤ ((W + (nth (polyK den w total (slots sp.ls)) sp.c + nth (polyK den w total (slots sp.ls)) sp.k)
        * den ^ (N - (slots sp.ls).length) : Nat) : Rat) * _
    have s₁ := Line.esym_scale hi ((slots sp.ls).map fun r => lane w total (2 * r)) sp.c
    have s₂ := Line.esym_scale hi ((slots sp.ls).map fun r => lane w total (2 * r)) sp.k
    rw [List.map_map, List.length_map] at s₁ s₂
    have down := Line.rpow_down hi (N - (slots sp.ls).length) (slots sp.ls).length
    rw [Nat.sub_add_cancel fit] at down
    have massle : mass π es (slots sp.ls) (sel sp.c sp.k)
        ≤ (nth (polyK den w total (slots sp.ls)) sp.c : Rat) * rpow (den : Rat)⁻¹ (slots sp.ls).length
          + (nth (polyK den w total (slots sp.ls)) sp.k : Rat) * rpow (den : Rat)⁻¹ (slots sp.ls).length := by
      rw [nth_polyK, nth_polyK, ← s₁, ← s₂]; exact mass_le G.rates (slots sp.ls) sp.c sp.k
    rw [Rat.natCast_add, Rat.natCast_mul, Rat.natCast_add, ← down] at *
    grind

/-- All slabs: windows that do not share an operation, with the sums of their numbers. -/
theorem chain_sound (G : Ground E π S Bad den w total names es) {N : Nat} {sps : List Slab} {s F W Fe We : Nat}
    (h : Chain den w names total N sps s F W Fe We) :
    ∃ ws, (∀ v ∈ ws, Window.Ok E (fun o => Bad (S o)) v) ∧ Window.Apart ws ∧
      (∀ v ∈ ws, ∀ j ∈ v.Γ, ∃ e ∈ es, e.j = j ∧ s ≤ e.slot) ∧
      (Fe : Rat) * (rpow (den : Rat)⁻¹ N * rpow (den : Rat)⁻¹ N)
        ≤ (F : Rat) * (rpow (den : Rat)⁻¹ N * rpow (den : Rat)⁻¹ N) + Window.floors ws ∧
      (W : Rat) * rpow (den : Rat)⁻¹ N + Window.masses ws ≤ (We : Rat) * rpow (den : Rat)⁻¹ N := by
  obtain ⟨hi, i₀⟩ := G.unit
  have r₀ := rpow_nonneg i₀ N
  induction h with
  | done s F W => exact ⟨[], nofun, .nil, nofun, by simp only [Window.floors]; grind, by simp only [Window.masses]; grind⟩
  | more sp sps s F W s₁ F₁ W₁ Fe We paths step _ ih =>
    obtain ⟨F', W', v, h, ok, mem, eF, eW⟩ := slab_sound G paths step
    obtain ⟨next, h⟩ := test_iff.1 h
    obtain ⟨more, less⟩ := test_iff.1 h
    have next : s + (slots sp.ls).length = s₁ := Nat.eq_of_beq_eq_true next
    have more : ((F₁ : Nat) : Rat) ≤ F' := Rat.natCast_le_natCast.2 (Nat.le_of_ble_eq_true more)
    have less : ((W' : Nat) : Rat) ≤ W₁ := Rat.natCast_le_natCast.2 (Nat.le_of_ble_eq_true less)
    obtain ⟨ws, oks, apart, mems, eF', eW'⟩ := ih
    refine ⟨v :: ws, List.forall_mem_cons.2 ⟨ok, oks⟩, List.pairwise_cons.2 ⟨fun v' hv j hj hj' => ?_, apart⟩,
      List.forall_mem_cons.2 ⟨fun j hj => ?_, fun v' hv j hj => ?_⟩, ?_, ?_⟩
    · obtain ⟨e, he, same, _, lt⟩ := mem j hj
      obtain ⟨e', he', same', ge⟩ := mems v' hv j hj'
      obtain rfl := G.distinct.inj he he' (same.trans same'.symm)
      omega
    · obtain ⟨e, he, same, ge, _⟩ := mem j hj
      exact ⟨e, he, same, ge⟩
    · obtain ⟨e, he, same, ge⟩ := mems v' hv j hj
      exact ⟨e, he, same, by omega⟩
    · have := Rat.mul_le_mul_of_nonneg_right more (Rat.mul_nonneg r₀ r₀)
      simp only [Window.floors]; grind
    · have := Rat.mul_le_mul_of_nonneg_right less r₀
      simp only [Window.masses]; grind

/-- **The floor of several slabs.**  If the checks accept, every decoder fails at least with the probability `x / y`. -/
theorem ground_chain (G : Ground E π S Bad den w total names es) {N x y F W : Nat} {sps : List Slab}
    (chain : Chain den w names total N sps 0 0 0 F W) (h : sumOk den N F W x y = true) :
    (x : Rat) / y ≤ E fun o => ind (Bad (S o)) := by
  obtain ⟨hi, i₀⟩ := G.unit
  obtain ⟨ypos, h⟩ := test_iff.1 h
  obtain ⟨ws, oks, apart, _, eF, eW⟩ := chain_sound G chain
  have y₀ : (0 : Rat) < y := by exact_mod_cast (Eq.mp Nat.blt_eq ypos)
  have h : x * (den ^ N * den ^ N * den ^ N) ≤ y * F * (den ^ N - W) := Nat.le_of_ble_eq_true h
  have once := G.draws.floor_once oks apart
  obtain ⟨gain, _, f₀, m₀⟩ := G.draws.gain_ge oks
  have cast₀ (a : Nat) : (0 : Rat) ≤ a := by exact_mod_cast Nat.zero_le a
  have yi : (y : Rat) * (y : Rat)⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
  have yi₀ : 0 ≤ (y : Rat)⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 y₀)
  have unit := Line.rpow_unit hi N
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
    rw [e₄, yi, Rat.one_mul] at step₂
    have step₃ := Rat.mul_le_mul_of_nonneg_right eF V₁
    have step₄ := Rat.mul_le_mul_of_nonneg_left (show 1 - W' * r ≤ 1 - ms by grind) f₀
    exact Rat.le_trans step₂ (Rat.le_trans step₃ step₄)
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
end Trellis

/-! ## The circuit -/

namespace Backward

private theorem sum_eq (accs : List Nat) : (List.rec 0 (fun a _ ih => Nat.add a ih) accs : Nat) = accs.sum := by
  induction accs with
  | nil => rfl
  | cons a accs ih => rw [List.sum_cons, ← ih]; rfl

/-- **A floor for a circuit, from several slabs.**  If the kernel accepts the pass and the pieces of the slabs of a
certificate, then every decoder `D` has at least the logical error rate `x / y`. -/
theorem chain_sound {P : Backward} {Ci : Circuit} {names : Bin} {N b X Z n M x y F W : Nat} {accs : List Nat}
    {sps : List Trellis.Slab} (masks : masksOk P = true) (read : P.resultsOk N Ci = true)
    (legs : P.Legs Ci.den names Ci.ops b X Z accs n) (paid : P.paidOk Ci.den n accs = true)
    (chain : Trellis.Chain Ci.den P.w names P.total M sps 0 0 0 F W) (bound : Trellis.sumOk Ci.den M F W x y = true)
    (D : Nat → Nat) : (x : Rat) / y ≤ Ci.ler D := by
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
  exact Trellis.ground_chain (E := fun F => Draw.expect Ci.den (Draw.nums Ci.ops) F Draw.zero)
    ⟨pos, Draw.expect_draws pos tail.proper, pair, fun e he => (tail.entries e he).1, tail.distinct,
      fun r => (lanes r).1.1, fun r => (lanes r).1.2⟩ chain bound

end Backward
end LerProof
