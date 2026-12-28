import LerProof.SoundClass
import LerProof.SoundTotals
import LerProof.SoundSlabs
/-!
# The kernel sums over all runs and gaps of a window

The pass of `SoundClass` leaves one account for each slot, the numerator of its rate, and one for each class of operations, a
bound for their number.  Here a window is a graph in layers whose arcs are its slots, and the kernel computes the two sums of
`Paths.sums_floor` for it:

* `graphOk`: the arcs are what the pass took them for, their layers are in order, and the start and the end differ by the
  observable alone;
* `smallOk`: the sums of `SoundTotals` have the room that they need, so that they can be read as digits;
* `Summed`: the two sums are `J` and `K`, which the kernel finds at once or in pieces (`Swept`);
* `valueOk`: the floor `x / z` and the mass `W / z` of the window follow from `J` and `K`.

`Backward.stages_sound` puts the pass and all windows together.  Everything that the certificate says is checked or can only
make the floor smaller: the split of the layers, the moment and its factor, and the table of the reached nodes.
-/
namespace LerProof
open DecoderProof
namespace Paths
open Trellis (Arc strict strict_eq)

/-! ## The checks of a window -/

/-- A window of the certificate: its number `t`, the potentials and the reached nodes of its nodes, the ends, the layers, the split
into `c` layers in runs and `c'` in gaps, the moment `j + 1` with its scale `s`, the logarithm `y` of the base `Y`, the bounds
`2 ^ δ` for the arcs from a node and `2 ^ μ` for the nodes of a layer, the factor `a / b`, and the floor `x / z` and the mass `W / z`
that are claimed, for a common number `z`. -/
structure Spec where
  t : Nat
  pot : Bin
  reach : Bin
  start : Nat
  fin : Nat
  gs : List Fan
  c : Nat
  c' : Nat
  j : Nat
  s : Nat
  y : Nat
  δ : Nat
  μ : Nat
  a : Nat
  b : Nat
  x : Nat
  W : Nat

open Backward (Clear Show debts bill classLane)
open Line (laneOf)

section
variable (F : Format) (info : Bin) (den w total : Nat) (sp : Spec)

/-- An arc: its slot belongs to the window, comes after the slots before, flips what the ends differ by, and the pass has read
its ends as they are; and what is reached from its end is reached from its beginning. -/
noncomputable def arcOk (vs : List Nat) (u : Nat) (a : Nat × Nat) (k : Nat → Bool) (last : Nat) : Bool :=
  strict (info.get a.1) (fun I => strict (sp.reach.get a.2) (fun R =>
    if! (Nat.ble last a.1) then
    (if! (Nat.beq (Nat.shiftRight a.1 F.e) sp.t) then
    (if! (Nat.ble F.M (Nat.mod a.1 (Nat.pow 2 F.e))) then
    (if! (Nat.beq (F.flips I) (Nat.xor (sp.pot.get u) (sp.pot.get a.2))) then
    (if! (Nat.beq (F.tail I) u) then
    (if! (Nat.beq (F.after I) R) then
    (if! (Nat.beq (Nat.land (Nat.shiftRight R a.2) 1) 1) then
    (if! (Nat.beq (Nat.land (sp.reach.get u) R) R) then
    (if! (List.rec false (fun v _ ih => if! (Nat.beq v a.2) then true else ih) vs) then
      (k (Nat.succ a.1)) else false) else false) else false) else false) else false) else false) else false) else false) else false))

/-- The arcs of all layers. -/
noncomputable def fansOk (Gs : List Fan) : (Nat → Bool) → Nat → Bool :=
  List.rec (fun k => k) (fun G Gs ih k last =>
    if! (downOk (tails G) (Nat.succ sp.start)) then
      (List.rec (ih k) (fun g _ ihg last =>
        (List.rec ihg (fun a _ iha last => arcOk F info sp (front sp.fin Gs) g.1 a iha last) g.2 : Nat → Bool) last) G last : Bool)
    else false) Gs

/-- The graph of a window. -/
noncomputable def graphOk : Bool :=
  if! (Nat.beq (Nat.xor (sp.pot.get sp.start) (sp.pot.get sp.fin)) 1) then
  (if! (Nat.beq (Nat.land (Nat.shiftRight (sp.reach.get sp.start) sp.start) 1) 1) then
  (if! (Nat.beq (Nat.add sp.c sp.c') (List.rec 0 (fun _ _ ih => Nat.succ ih) sp.gs)) then
  (if! (Nat.beq sp.c sp.c') then false else fansOk F info sp sp.gs (fun _ => true) 0) else false) else false) else false

/-- The numerators of the slots of the window. -/
noncomputable def rateK (r : Nat) : Nat := laneOf w total r

/-- The sums have the room that they need. -/
noncomputable def smallOk : Bool := roomOk (rateK w total) sp.j sp.s sp.y sp.δ sp.μ sp.start sp.fin sp.gs

/-- The product over the first `n` classes of the window of the numerators of what cannot be seen, and the number of factors. -/
noncomputable def quietK (n : Nat) : (Nat → Nat → Bool) → Bool :=
  Nat.rec (fun k => k 1 0) (fun i ih k => ih (fun U N => strict (laneOf w total (classLane F sp.t i)) (fun m =>
    strict (Nat.mul U (Nat.pow (Nat.sub den (info.get (classLane F sp.t i))) m)) (fun U' => strict (Nat.add N m) (fun N' => k U' N'))))) n

/-- Digit `c` to the base `2 ^ y`. -/
noncomputable def digitK (y c N : Nat) : Nat := Nat.mod (Nat.shiftRight N (Nat.mul y c)) (Nat.pow 2 y)

/-- The sums of the window. -/
def Summed (J K : Nat) : Prop := sums (rateK w total) sp.j sp.s sp.y sp.δ sp.μ sp.start sp.fin sp.gs (areSums J K) = true

/-- The floor and the mass from the sums. -/
noncomputable def valueOk (z J K : Nat) : Bool :=
  if! (Nat.blt 0 z) then (if! (Nat.blt 0 sp.b) then (if! (Nat.blt 0 sp.j) then (if! (Nat.ble sp.W z) then
  (if! (Nat.ble (Nat.mul (Nat.mul (Nat.succ sp.j) sp.a) (Nat.pow den sp.c)) (Nat.mul sp.j sp.b)) then
    (strict (digitK sp.y sp.c J) (fun Jc =>
      if! (if! (Nat.beq sp.W z) then true else
          Nat.ble (Nat.mul z (Nat.add (Nat.mul Jc (Nat.pow den sp.c')) (Nat.mul (digitK sp.y sp.c' J) (Nat.pow den sp.c))))
            (Nat.mul sp.W (Nat.pow den (Nat.add sp.c sp.c')))) then
        (quietK F info den w total sp F.M (fun U N =>
          Nat.ble (Nat.add
              (Nat.mul (Nat.mul sp.x (Nat.pow den N)) (Nat.mul sp.j (Nat.mul (Nat.pow sp.b (Nat.succ sp.j)) (Nat.pow 2 (Nat.mul sp.s sp.c')))))
              (Nat.mul (Nat.mul z U) (Nat.mul (Nat.mul (Nat.pow sp.a (Nat.succ sp.j)) (Nat.pow (Nat.pow den sp.c') sp.j)) (digitK sp.y sp.c K))))
            (Nat.mul (Nat.mul z U) (Nat.mul (Nat.mul (Nat.mul (Nat.succ sp.j) sp.a) (Nat.mul (Nat.pow sp.b sp.j) (Nat.pow 2 (Nat.mul sp.s sp.c')))) Jc))))
      else false))
  else false) else false) else false) else false) else false

end

/-! ## What they prove -/

/-- What the pass leaves to the windows. -/
structure Base (E : (Draw → Rat) → Rat) (π : Nat → Nat → Rat) (S : Draw → Nat) (Bad : Nat → Prop) (F : Format) (info : Bin)
    (den w total : Nat) (es : List Show) : Prop where
  pos : 0 < den
  draws : Draws E π
  pair : ∀ v, 1 ≤ ind (Bad v) + ind (Bad (v ^^^ 1))
  ok : ∀ e ∈ es, e.Ok F info den π S
  distinct : es.Pairwise fun a b => a.j ≠ b.j
  lanes : ∀ r, laneOf w total r = nsum (debts es) fun d => if d.1 = r then d.2 else 0

section
variable {F : Format} {info : Bin}

/-- Two members of a list, in their order. -/
theorem pairwise_or {α : Type} {R : α → α → Prop} {l : List α} (h : l.Pairwise R) {a b : α} (ha : a ∈ l) (hb : b ∈ l) (ne : a ≠ b) :
    R a b ∨ R b a := by
  induction l with
  | nil => cases ha
  | cons x l ih =>
    obtain ⟨first, h⟩ := List.pairwise_cons.1 h
    rcases List.mem_cons.1 ha with rfl | ha'
    · exact .inl (first b ((List.mem_cons.1 hb).resolve_left (Ne.symm ne)))
    · rcases List.mem_cons.1 hb with rfl | hb'
      · exact .inr (first a ha')
      · exact ih h ha' hb'

/-- The operations of a window. -/
def opsOf (F : Format) (es : List Show) (t : Nat) : List Nat := (es.filter fun e => e.lane >>> F.e == t).map (·.j)

/-- The entry of an operation. -/
def entryOf (es : List Show) (j : Nat) : Option Show := es.find? fun e => e.j == j

def quietOf (es : List Show) (j : Nat) : List Nat := match entryOf es j with
  | some e => e.zero
  | none => []

/-- The outcomes of an entry for a slot. -/
def outcomes (cs : List Backward.Cell) (r : Nat) : List Nat := (cs.filter fun c => c.slot == r).flatMap (·.ks)

def cellsOf (es : List Show) (j r : Nat) : List Nat := match entryOf es j with
  | some e => outcomes e.cells r
  | none => []

variable {es : List Show}

theorem entry_eq (distinct : es.Pairwise fun a b => a.j ≠ b.j) {e : Show} (he : e ∈ es) : entryOf es e.j = some e := by
  induction es with
  | nil => cases he
  | cons x es ih =>
    obtain ⟨ne, distinct⟩ := List.pairwise_cons.1 distinct
    rw [entryOf, List.find?_cons]
    rcases List.mem_cons.1 he with rfl | he
    · simp
    · have : (x.j == e.j) = false := by simpa using ne e he
      rw [this]; exact ih distinct he

theorem mem_outcomes {cs : List Backward.Cell} {r k : Nat} : k ∈ outcomes cs r ↔ ∃ c ∈ cs, c.slot = r ∧ k ∈ c.ks := by
  simp only [outcomes, List.mem_flatMap, List.mem_filter, beq_iff_eq, and_assoc]

variable {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} {S : Draw → Nat} {Bad : Nat → Prop} {den w total : Nat}

theorem mem_opsOf {t j : Nat} (h : j ∈ opsOf F es t) : ∃ e ∈ es, e.j = j ∧ e.lane >>> F.e = t := by
  obtain ⟨e, he, rfl⟩ := List.mem_map.1 h
  obtain ⟨he, ht⟩ := List.mem_filter.1 he
  exact ⟨e, he, rfl, by simpa using ht⟩

/-- The cells of the entries do what `Right` asks for. -/
theorem right_of (G : Base E π S Bad F info den w total es) (t : Nat) (rs : List Nat) :
    Right S (opsOf F es t) rs (fun r => F.flips (info.get r)) (quietOf es) (cellsOf es) := by
  have at' {j : Nat} (hj : j ∈ opsOf F es t) : ∃ e ∈ es, e.j = j ∧ quietOf es j = e.zero ∧ ∀ r, cellsOf es j r = outcomes e.cells r := by
    obtain ⟨e, he, rfl, _⟩ := mem_opsOf hj
    have := entry_eq G.distinct he
    exact ⟨e, he, rfl, by rw [quietOf, this], fun r => by rw [cellsOf, this]⟩
  constructor
  · intro j hj; obtain ⟨e, he, _, h, _⟩ := at' hj; rw [h]; exact (G.ok e he).nodup
  · intro j hj o ho; obtain ⟨e, he, rfl, h, _⟩ := at' hj; rw [h] at ho; exact (G.ok e he).still o ho
  · intro j hj r _
    obtain ⟨e, he, _, _, h⟩ := at' hj
    rw [h, outcomes]
    refine List.pairwise_flatMap.2 ⟨fun c hc => (G.ok e he).sorted c (List.mem_filter.1 hc).1, ?_⟩
    exact ((G.ok e he).apart.filter _).imp fun h x hx y hy e => h.1 x hx (by rw [e]; exact hy)
  · intro j hj r _ o ho
    obtain ⟨e, he, rfl, _, h⟩ := at' hj
    rw [h] at ho
    obtain ⟨c, hc, rfl, hk⟩ := mem_outcomes.1 ho
    exact (G.ok e he).effect c hc o hk
  · intro j hj r _ k hk
    obtain ⟨e, he, _, h', h⟩ := at' hj
    rw [h] at hk; rw [h']
    obtain ⟨c, hc, _, hk⟩ := mem_outcomes.1 hk
    exact (G.ok e he).other c hc k hk
  · intro j hj r _ r' _ k hk hk'
    obtain ⟨e, he, _, _, h⟩ := at' hj
    rw [h] at hk hk'
    obtain ⟨c, hc, rfl, hk₁⟩ := mem_outcomes.1 hk
    obtain ⟨c', hc', rfl, hk₂⟩ := mem_outcomes.1 hk'
    by_cases same : c = c'
    · rw [same]
    · rcases pairwise_or (G.ok e he).apart hc hc' same with h | h
      · exact absurd hk₂ (h.1 k hk₁)
      · exact absurd hk₁ (h.1 k hk₂)

theorem distinct_of (G : Base E π S Bad F info den w total es) (t : Nat) : (opsOf F es t).Nodup :=
  List.pairwise_map.2 ((G.distinct.filter _).imp fun h => h)

/-- The rates of the slots are their accounts. -/
theorem rate_of (G : Base E π S Bad F info den w total es) {t r : Nat} (ht : r >>> F.e = t) (hr : F.M ≤ r % 2 ^ F.e) :
    rateOf π (opsOf F es t) (cellsOf es) r = (rateK w total r : Rat) * (den : Rat)⁻¹ := by
  have each : ∀ e ∈ es, (if e.lane >>> F.e = t then rsum (cellsOf es e.j r) (π e.j) else 0)
      = ((nsum e.debts (fun d => if d.1 = r then d.2 else 0) : Nat) : Rat) * (den : Rat)⁻¹ := by
    intro e he
    have ok := G.ok e he
    have ne : e.lane ≠ r := fun h => by have := ok.first; rw [h] at this; omega
    have cells : nsum e.debts (fun d => if d.1 = r then d.2 else 0) = nsum e.cells fun c => if c.slot = r then c.q else 0 := by
      rw [Show.debts, nsum, if_neg ne, Nat.zero_add, nsum_map]
    rw [cells, nsum_rat, ← rsum_mul_right]
    have sum : rsum (cellsOf es e.j r) (π e.j) = rsum e.cells fun c => ((if c.slot = r then c.q else 0 : Nat) : Rat) * (den : Rat)⁻¹ := by
      rw [cellsOf, entry_eq G.distinct he]
      show rsum (outcomes e.cells r) _ = _
      rw [outcomes, rsum_flatMap]
      have rate := ok.rate
      generalize e.cells = cs at rate
      clear cells
      induction cs with
      | nil => rfl
      | cons c cs ih =>
        obtain ⟨hc, rate⟩ := List.forall_mem_cons.1 rate
        rw [rsum_cons, ← ih rate, List.filter_cons]
        by_cases h : c.slot = r
        · rw [if_pos (by simpa using h), if_pos h, rsum_cons, hc, Rat.div_def]
        · rw [if_neg (by simpa using h), if_neg h]
          rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.zero_mul, Rat.zero_add]
    split
    · exact sum
    · next h =>
      have none : rsum e.cells (fun c => ((if c.slot = r then c.q else 0 : Nat) : Rat) * (den : Rat)⁻¹) = rsum e.cells fun _ => 0 :=
        rsum_congr fun c hc => by
          rw [if_neg (fun h' => h (by rw [← ok.home c hc, h', ht]))]; exact Rat.zero_mul _
      rw [none]
      clear none sum cells
      induction e.cells with
      | nil => rfl
      | cons c cs ih => rw [rsum_cons, ← ih, Rat.zero_add]
  have all (es' : List Show) (sub : ∀ e ∈ es', e ∈ es) :
      rsum ((es'.filter fun e => e.lane >>> F.e == t).map (·.j)) (fun j => rsum (cellsOf es j r) (π j))
        = ((nsum (debts es') (fun d => if d.1 = r then d.2 else 0) : Nat) : Rat) * (den : Rat)⁻¹ := by
    induction es' with
    | nil => exact (Rat.zero_mul _).symm
    | cons e es' ih =>
      have ih := ih fun x hx => sub x (List.mem_cons_of_mem _ hx)
      have here := each e (sub e List.mem_cons_self)
      rw [debts, List.flatMap_cons, nsum_append, Rat.natCast_add, Rat.add_mul, ← here, ← ih, List.filter_cons]
      by_cases h : e.lane >>> F.e = t
      · rw [if_pos (by simpa using h), if_pos h, List.map_cons, rsum_cons]
      · rw [if_neg (by simpa using h), if_neg h, Rat.zero_add]
  rw [rateOf, opsOf, all es fun _ h => h, rateK, G.lanes]

/-- No operation serves two slots of a path. -/
theorem free_of (G : Base E π S Bad F info den w total es) (t : Nat) {p : List Nat}
    (path : p.Pairwise fun r r' => (F.after (info.get r)).testBit (F.tail (info.get r')) = true) : Free (opsOf F es t) (cellsOf es) p := by
  intro r hr r' hr' ne j hj
  obtain ⟨e, he, rfl, _⟩ := mem_opsOf hj
  rw [cellsOf, cellsOf, entry_eq G.distinct he]
  show outcomes e.cells r = [] ∨ outcomes e.cells r' = []
  refine Classical.byContradiction fun h => ?_
  obtain ⟨h₁, h₂⟩ := not_or.1 h
  obtain ⟨k, hk⟩ := List.exists_mem_of_ne_nil _ h₁
  obtain ⟨k', hk'⟩ := List.exists_mem_of_ne_nil _ h₂
  obtain ⟨c, hc, rfl, _⟩ := mem_outcomes.1 hk
  obtain ⟨c', hc', rfl, _⟩ := mem_outcomes.1 hk'
  have clear : Clear F info c.slot c'.slot := by
    rcases pairwise_or (G.ok e he).apart hc hc' (fun h => ne (by rw [h])) with h | h
    · exact h.2
    · exact h.2.symm
  obtain ⟨n₁, n₂⟩ := clear
  rcases pairwise_or path hr hr' ne with h | h
  · rw [n₁] at h; cases h
  · rw [n₂] at h; cases h

/-! ### The graph -/

/-- What the check of an arc says. -/
structure ArcOk (F : Format) (info : Bin) (sp : Spec) (u : Nat) (a : Nat × Nat) : Prop where
  home : a.1 >>> F.e = sp.t
  above : F.M ≤ a.1 % 2 ^ F.e
  flips : F.flips (info.get a.1) = sp.pot.get u ^^^ sp.pot.get a.2
  tail : F.tail (info.get a.1) = u
  after : F.after (info.get a.1) = sp.reach.get a.2
  self : (sp.reach.get a.2).testBit a.2 = true
  more : ∀ i, (sp.reach.get a.2).testBit i = true → (sp.reach.get u).testBit i = true

/-- The slots come in order, from `last` on, and `k` goes on behind them. -/
def Asc (last : Nat) (rs : List Nat) (k : Nat → Bool) : Prop :=
  rs.Pairwise (· < ·) ∧ (∀ r ∈ rs, last ≤ r) ∧ ∃ last', last ≤ last' ∧ (∀ r ∈ rs, r < last') ∧ k last' = true

theorem Asc.nil {last : Nat} {k : Nat → Bool} (h : k last = true) : Asc last [] k := ⟨.nil, nofun, last, Nat.le_refl _, nofun, h⟩

theorem Asc.append {last : Nat} {rs rs' : List Nat} {k k' : Nat → Bool} (h : Asc last rs k')
    (next : ∀ last', k' last' = true → Asc last' rs' k) : Asc last (rs ++ rs') k := by
  obtain ⟨p, ge, m, le, lt, h⟩ := h
  obtain ⟨p', ge', m', le', lt', h'⟩ := next m h
  refine ⟨List.pairwise_append.2 ⟨p, p', fun a ha b hb => Nat.lt_of_lt_of_le (lt a ha) (ge' b hb)⟩, fun r hr => ?_, m', by omega,
    fun r hr => ?_, h'⟩
  · rcases List.mem_append.1 hr with h | h
    · exact ge r h
    · exact Nat.le_trans le (ge' r h)
  · rcases List.mem_append.1 hr with h | h
    · exact Nat.lt_of_lt_of_le (lt r h) le'
    · exact lt' r h

theorem bit_of {x i : Nat} (h : Nat.beq (Nat.land (Nat.shiftRight x i) 1) 1 = true) : x.testBit i = true := by
  have h : (x >>> i) &&& 1 = 1 := Nat.eq_of_beq_eq_true h
  rw [Nat.and_one_is_mod] at h
  rw [show i = i + 0 from rfl, ← Nat.testBit_shiftRight, Nat.testBit_zero, h]; rfl

theorem arc_sound {vs : List Nat} {sp : Spec} {u last : Nat} {a : Nat × Nat} {k : Nat → Bool}
    (h : arcOk F info sp vs u a k last = true) : ArcOk F info sp u a ∧ a.2 ∈ vs ∧ last ≤ a.1 ∧ k (a.1 + 1) = true := by
  rw [arcOk, strict_eq, strict_eq] at h
  obtain ⟨h₁, h⟩ := test_iff.1 h
  obtain ⟨h₂, h⟩ := test_iff.1 h
  obtain ⟨h₃, h⟩ := test_iff.1 h
  obtain ⟨h₄, h⟩ := test_iff.1 h
  obtain ⟨h₅, h⟩ := test_iff.1 h
  obtain ⟨h₆, h⟩ := test_iff.1 h
  obtain ⟨h₇, h⟩ := test_iff.1 h
  obtain ⟨h₈, h⟩ := test_iff.1 h
  obtain ⟨h₉, h⟩ := test_iff.1 h
  refine ⟨⟨Nat.eq_of_beq_eq_true h₂, Nat.le_of_ble_eq_true h₃, Nat.eq_of_beq_eq_true h₄, Nat.eq_of_beq_eq_true h₅,
    Nat.eq_of_beq_eq_true h₆, bit_of h₇, fun i hi => ?_⟩, ?_, Nat.le_of_ble_eq_true h₁, h⟩
  · have h₈ : sp.reach.get u &&& sp.reach.get a.2 = sp.reach.get a.2 := Nat.eq_of_beq_eq_true h₈
    rw [← h₈, Nat.testBit_and, Bool.and_eq_true] at hi; exact hi.1
  · suffices gen : ∀ vs : List Nat, (List.rec false (fun v _ ih => if! (Nat.beq v a.2) then true else ih) vs : Bool) = true → a.2 ∈ vs from
      gen vs h₉
    intro vs h₉
    induction vs with
    | nil => cases h₉
    | cons v vs ih =>
      change (if! (Nat.beq v a.2) then true else (List.rec false (fun v _ ih => if! (Nat.beq v a.2) then true else ih) vs) : Bool) = true at h₉
      rw [choose_eq] at h₉
      split at h₉
      · next e => rw [Nat.eq_of_beq_eq_true e]; exact List.mem_cons_self
      · exact List.mem_cons_of_mem _ (ih h₉)

/-- The slots of a layer. -/
def slotsFrom (G : Fan) : List Nat := G.flatMap fun g => g.2.map (·.1)

theorem slots_fan (G : Fan) : (arcsFrom G).map Arc.slot = slotsFrom G := by
  rw [arcsFrom, slotsFrom, List.map_flatMap]
  congr 1; funext g; rw [List.map_map]; rfl

theorem fans_sound {sp : Spec} {Gs : List Fan} {k : Nat → Bool} {last : Nat} (h : fansOk F info sp Gs k last = true) :
    (∀ G ∈ Gs, ∀ g ∈ G, ∀ a ∈ g.2, ArcOk F info sp g.1 a) ∧ Fits sp.fin Gs ∧ Asc last (Gs.flatMap slotsFrom) k := by
  induction Gs generalizing last with
  | nil => exact ⟨nofun, trivial, .nil h⟩
  | cons G Gs ih =>
    let K : Nat → Bool := fansOk F info sp Gs k
    let one (u : Nat) (k : Nat → Bool) (as : List (Nat × Nat)) : Nat → Bool :=
      List.rec k (fun a _ iha last => arcOk F info sp (front sp.fin Gs) u a iha last) as
    let row (G : Fan) : Nat → Bool := List.rec K (fun g _ ihg last => one g.1 ihg g.2 last) G
    obtain ⟨nodup, h⟩ := test_iff.1 (show (if! (downOk (tails G) (Nat.succ sp.start)) then (row G last) else false : Bool) = true from h)
    have arcs (u : Nat) (k : Nat → Bool) (as : List (Nat × Nat)) (last : Nat) (h : one u k as last = true) :
        (∀ a ∈ as, ArcOk F info sp u a ∧ a.2 ∈ front sp.fin Gs) ∧ Asc last (as.map (·.1)) k := by
      induction as generalizing last with
      | nil => exact ⟨nofun, .nil h⟩
      | cons a as ih =>
        obtain ⟨ok, mem, le, h⟩ := arc_sound (show arcOk F info sp (front sp.fin Gs) u a (one u k as) last = true from h)
        obtain ⟨oks, asc⟩ := ih _ h
        refine ⟨List.forall_mem_cons.2 ⟨⟨ok, mem⟩, oks⟩, ?_⟩
        have first : Asc last [a.1] fun l => decide (l = a.1 + 1) :=
          ⟨List.pairwise_singleton _ _, fun r hr => by rw [List.mem_singleton.1 hr]; exact le, a.1 + 1, by omega,
            fun r hr => by rw [List.mem_singleton.1 hr]; omega, decide_eq_true rfl⟩
        exact first.append fun l hl => by rw [of_decide_eq_true hl]; exact asc
    have rows (G : Fan) (last : Nat) (h : row G last = true) :
        (∀ g ∈ G, ∀ a ∈ g.2, ArcOk F info sp g.1 a ∧ a.2 ∈ front sp.fin Gs) ∧ Asc last (slotsFrom G) K := by
      induction G generalizing last with
      | nil => exact ⟨nofun, .nil h⟩
      | cons g G ih =>
        obtain ⟨oks, asc⟩ := arcs g.1 (row G) g.2 last h
        refine ⟨List.forall_mem_cons.2 ⟨oks, ?_⟩, ?_⟩
        · obtain ⟨_, _, m, _, _, h⟩ := asc; exact (ih m h).1
        · rw [slotsFrom, List.flatMap_cons]; exact asc.append fun m hm => (ih m hm).2
    obtain ⟨oks, asc⟩ := rows G last h
    obtain ⟨_, _, m, _, _, hm⟩ := id asc
    obtain ⟨rest, fits, _⟩ := ih hm
    refine ⟨List.forall_mem_cons.2 ⟨fun g hg a ha => (oks g hg a ha).1, rest⟩,
      ⟨(down_sound nodup).1, fun g hg a ha => (oks g hg a ha).2, fits⟩, ?_⟩
    rw [List.flatMap_cons]; exact asc.append fun m hm => (ih hm).2.2

theorem slots_layers (fin : Nat) (Gs : List Fan) : slots (arcsOf (layers fin Gs)) = Gs.flatMap slotsFrom := by
  induction Gs with
  | nil => rfl
  | cons G Gs ih => rw [layers, arcsOf, List.map_cons, slots_cons, ← arcsOf, ih, slots_fan, List.flatMap_cons]

/-- Every arc of the layers has been checked. -/
theorem arcs_all {sp : Spec} {Gs : List Fan} (oks : ∀ G ∈ Gs, ∀ g ∈ G, ∀ a ∈ g.2, ArcOk F info sp g.1 a) :
    ∀ A ∈ arcsOf (layers sp.fin Gs), ∀ a ∈ A, ArcOk F info sp a.tail (a.slot, a.head) := by
  induction Gs with
  | nil => nofun
  | cons G Gs ih =>
    obtain ⟨here, oks⟩ := List.forall_mem_cons.1 oks
    refine List.forall_mem_cons.2 ⟨fun a ha => ?_, ih oks⟩
    obtain ⟨g, hg, ha⟩ := List.mem_flatMap.1 ha
    obtain ⟨b, hb, rfl⟩ := List.mem_map.1 ha
    exact here g hg b hb

/-- On a path, each slot begins where the slots before it reach. -/
theorem path_order {sp : Spec} {ls : List (List Arc)} (oks : ∀ A ∈ ls, ∀ a ∈ A, ArcOk F info sp a.tail (a.slot, a.head)) {u v : Nat}
    (self : (sp.reach.get u).testBit u = true) {p : List Nat} (hp : p ∈ paths ls u v) :
    (∀ r ∈ p, (sp.reach.get u).testBit (F.tail (info.get r)) = true) ∧
      p.Pairwise fun r r' => (F.after (info.get r)).testBit (F.tail (info.get r')) = true := by
  induction ls generalizing u p with
  | nil => simp only [paths] at hp; split at hp <;> simp_all
  | cons A ls ih =>
    obtain ⟨here, oks⟩ := List.forall_mem_cons.1 oks
    obtain ⟨a, ha, rfl, p, hp', rfl⟩ := mem_paths_cons.1 hp
    have ok := here a ha
    obtain ⟨all, rest⟩ := ih oks ok.self hp'
    refine ⟨List.forall_mem_cons.2 ⟨by rw [ok.tail]; exact self, fun r hr => ok.more _ (all r hr)⟩,
      List.pairwise_cons.2 ⟨fun r hr => by rw [ok.after]; exact all r hr, rest⟩⟩

theorem nodes_nodup {fin : Nat} {Gs : List Fan} (fits : Fits fin Gs) : ∀ L ∈ layers fin Gs, L.1.Nodup := by
  induction Gs with
  | nil => nofun
  | cons G Gs ih =>
    obtain ⟨_, _, fits⟩ := fits
    refine List.forall_mem_cons.2 ⟨?_, ih fits⟩
    cases Gs with
    | nil => exact List.nodup_cons.2 ⟨nofun, .nil⟩
    | cons G' Gs => exact fits.1

/-! ### The operations that must be quiet -/

/-- A product over the numbers below `n`. -/
def prodN (f : Nat → Rat) : Nat → Rat
  | 0 => 1
  | n + 1 => prodN f n * f n

theorem prodN_nonneg {f : Nat → Rat} (h : ∀ i, 0 ≤ f i) (n : Nat) : 0 ≤ prodN f n := by
  induction n with
  | zero => show (0 : Rat) ≤ 1; decide
  | succ n ih => exact Rat.mul_nonneg ih (h n)

theorem prodN_le {f g : Nat → Rat} (h : ∀ i, 0 ≤ f i) (le : ∀ i, f i ≤ g i) (n : Nat) : prodN f n ≤ prodN g n := by
  induction n with
  | zero => exact Rat.le_refl
  | succ n ih =>
    have h₁ := Rat.mul_le_mul_of_nonneg_right ih (h n)
    have h₂ := Rat.mul_le_mul_of_nonneg_left (le n) (Rat.le_trans (prodN_nonneg h n) ih)
    exact Rat.le_trans h₁ h₂

theorem prodN_mul (f g : Nat → Rat) (n : Nat) : prodN (fun i => f i * g i) n = prodN f n * prodN g n := by
  induction n with
  | zero => exact (Rat.one_mul _).symm
  | succ n ih => rw [prodN, prodN, prodN, ih]; grind

theorem prodN_single (u : Rat) (a n : Nat) : prodN (fun i => if i = a then u else 1) n = if a < n then u else 1 := by
  induction n with
  | zero => rfl
  | succ n ih =>
    rw [prodN, ih]
    rcases Nat.lt_trichotomy a n with h | rfl | h
    · rw [if_pos h, if_neg (by omega), if_pos (by omega), Rat.mul_one]
    · rw [if_neg (Nat.lt_irrefl _), if_pos rfl, if_pos (Nat.lt_succ_self _), Rat.one_mul]
    · rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), Rat.one_mul]

theorem pow_anti {u : Rat} (u₀ : 0 ≤ u) (u₁ : u ≤ 1) {m n : Nat} (h : m ≤ n) : u ^ n ≤ u ^ m := by
  obtain ⟨k, rfl⟩ := Nat.exists_eq_add_of_le h
  induction k with
  | zero => exact Rat.le_refl
  | succ k ih =>
    have := Rat.mul_le_mul_of_nonneg_left u₁ (Rat.pow_nonneg (n := m + k) u₀)
    rw [show m + (k + 1) = (m + k) + 1 from rfl, Rat.pow_succ]
    exact Rat.le_trans this (by rw [Rat.mul_one]; exact ih (Nat.le_add_right _ _))

/-- What cannot be seen of an operation of the class with this lane. -/
noncomputable def still (info : Bin) (den κ : Nat) : Rat := ((den - info.get κ : Nat) : Rat) * (den : Rat)⁻¹

theorem still_range (hd : 0 < den) (κ : Nat) : 0 ≤ still info den κ ∧ still info den κ ≤ 1 := by
  have d₀ : (0 : Rat) < den := by exact_mod_cast hd
  have i₀ := Rat.le_of_lt (Rat.inv_pos.2 d₀)
  refine ⟨Rat.mul_nonneg (by exact_mod_cast Nat.zero_le _) i₀, ?_⟩
  have := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 (Nat.sub_le den (info.get κ))) i₀
  rwa [Rat.mul_inv_cancel _ (by grind)] at this

theorem quietK_eq (sp : Spec) (n : Nat) (k : Nat → Nat → Bool) : ∃ U N, quietK F info den w total sp n k = k U N ∧
    (U : Rat) * ((den : Rat)⁻¹) ^ N = prodN (fun i => still info den (classLane F sp.t i) ^ laneOf w total (classLane F sp.t i)) n := by
  induction n generalizing k with
  | zero => exact ⟨1, 0, rfl, by rw [Rat.pow_zero, prodN, Rat.mul_one]; rfl⟩
  | succ n ih =>
    obtain ⟨U, N, e, h⟩ := ih fun U N => strict (laneOf w total (classLane F sp.t n)) (fun m =>
      strict (Nat.mul U (Nat.pow (Nat.sub den (info.get (classLane F sp.t n))) m)) (fun U' => strict (Nat.add N m) (fun N' => k U' N')))
    refine ⟨U * (den - info.get (classLane F sp.t n)) ^ laneOf w total (classLane F sp.t n), N + laneOf w total (classLane F sp.t n),
      ?_, ?_⟩
    · show quietK F info den w total sp n _ = _
      rw [e, strict_eq, strict_eq, strict_eq]; rfl
    · show ((U * (den - info.get (classLane F sp.t n)) ^ laneOf w total (classLane F sp.t n) : Nat) : Rat)
        * (den : Rat)⁻¹ ^ (N + laneOf w total (classLane F sp.t n)) = _
      rw [prodN, ← h, Rat.natCast_mul, Rat.natCast_pow, rat_pow_add, still, rat_mul_pow]; grind

/-- **The quiet factor**: the product over the classes is at most the probability that no operation of the window shows anything. -/
theorem quiet_ge (G : Base E π S Bad F info den w total es) (t : Nat) :
    prodN (fun i => still info den (classLane F t i) ^ laneOf w total (classLane F t i)) F.M
      ≤ Cells.chance π (quietOf es) (opsOf F es t) := by
  have range := still_range (info := info) G.pos
  have d₀ : (0 : Rat) < den := by exact_mod_cast G.pos
  have lane (i : Nat) : classLane F t i = 2 ^ F.e * t + i := by show t <<< F.e + i = _; rw [Nat.shiftLeft_eq, Nat.mul_comm]
  have pow₀ (i n : Nat) : 0 ≤ still info den (classLane F t i) ^ n := Rat.pow_nonneg (range _).1
  -- each operation once
  have all (es' : List Show) (sub : ∀ e ∈ es', e ∈ es) :
      prodN (fun i => still info den (classLane F t i) ^ nsum es' fun e => if e.lane = classLane F t i then 1 else 0) F.M
        ≤ Cells.chance π (quietOf es) ((es'.filter fun e => e.lane >>> F.e == t).map (·.j)) := by
    induction es' with
    | nil =>
      have : ∀ n, prodN (fun i => still info den (classLane F t i) ^ nsum ([] : List Show) fun e => if e.lane = classLane F t i then 1 else 0) n = 1 := by
        intro n; induction n with
        | zero => rfl
        | succ n ih => rw [prodN, ih, nsum, Rat.pow_zero, Rat.mul_one]
      rw [this]; exact Rat.le_refl
    | cons e es' ih =>
      have ih := ih fun x hx => sub x (List.mem_cons_of_mem _ hx)
      have ok := G.ok e (sub e List.mem_cons_self)
      have split : (fun i => still info den (classLane F t i) ^ nsum (e :: es') fun e => if e.lane = classLane F t i then 1 else 0)
          = fun i => (if e.lane = classLane F t i then still info den e.lane else 1)
            * still info den (classLane F t i) ^ nsum es' fun e => if e.lane = classLane F t i then 1 else 0 := by
        funext i
        rw [nsum, rat_pow_add]
        by_cases h : e.lane = classLane F t i
        · rw [if_pos h, if_pos h, h, show (1 : Nat) = 0 + 1 from rfl, Rat.pow_succ, Rat.pow_zero, Rat.one_mul]
        · rw [if_neg h, if_neg h, Rat.pow_zero]
      rw [split, prodN_mul, List.filter_cons]
      have first := ok.first
      by_cases h : e.lane >>> F.e = t
      · rw [if_pos (by simpa using h), List.map_cons]
        show _ ≤ rsum (quietOf es e.j) (π e.j) * _
        have same : (fun i => if e.lane = classLane F t i then still info den e.lane else 1)
            = fun i => if i = e.lane % 2 ^ F.e then still info den e.lane else 1 := by
          funext i
          have key : e.lane = classLane F t i ↔ i = e.lane % 2 ^ F.e := by
            have div := Nat.div_add_mod e.lane (2 ^ F.e)
            rw [Nat.shiftRight_eq_div_pow] at h
            rw [lane, ← h]; omega
          by_cases c : i = e.lane % 2 ^ F.e
          · rw [if_pos c, if_pos (key.2 c)]
          · rw [if_neg c, if_neg fun x => c (key.1 x)]
        rw [same, prodN_single, if_pos first]
        have quiet : still info den e.lane ≤ rsum (quietOf es e.j) (π e.j) := by
          rw [quietOf, entry_eq G.distinct (sub e List.mem_cons_self)]
          by_cases le : info.get e.lane ≤ den
          · refine Rat.le_trans ?_ ok.quiet
            have cast : ((den - info.get e.lane : Nat) : Rat) + (info.get e.lane : Rat) = (den : Rat) := by
              rw [← Rat.natCast_add, Nat.sub_add_cancel le]
            have one := Rat.mul_inv_cancel (den : Rat) (by grind)
            rw [still, Rat.div_def]
            have := congrArg (· * (den : Rat)⁻¹) cast
            simp only [one, Rat.add_mul] at this
            grind
          · rw [still, Nat.sub_eq_zero_of_le (Nat.le_of_lt (Nat.lt_of_not_le le)), show ((0 : Nat) : Rat) = 0 from rfl, Rat.zero_mul]
            exact rsum_nonneg fun k _ => G.draws.prob_nonneg _ _
        exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_right quiet (prodN_nonneg (fun i => pow₀ i _) _))
          (Rat.mul_le_mul_of_nonneg_left ih (Rat.le_trans (range _).1 quiet))
      · rw [if_neg (by simpa using h)]
        rw [← prodN_mul]
        refine Rat.le_trans (prodN_le (fun i => ?_) (fun i => ?_) _) ih
        · refine Rat.mul_nonneg ?_ (pow₀ i _)
          split
          · exact (range _).1
          · decide
        · have le : (if e.lane = classLane F t i then still info den e.lane else 1) ≤ 1 := by
            split
            · exact (range _).2
            · exact Rat.le_refl
          have := Rat.mul_le_mul_of_nonneg_right le (pow₀ i (nsum es' fun e => if e.lane = classLane F t i then 1 else 0))
          rwa [Rat.one_mul] at this
  refine Rat.le_trans (prodN_le (fun i => pow₀ i _) (fun i => pow_anti (range _).1 (range _).2 ?_) F.M) (all es fun _ h => h)
  rw [G.lanes, debts, nsum_flatMap]
  refine nsum_le fun e _ => ?_
  rw [Show.debts, nsum]
  exact Nat.le_add_right _ _

/-! ### A window -/

theorem digitK_eq (y c N : Nat) : digitK y c N = N / (2 ^ y) ^ c % 2 ^ y := by
  show N >>> (y * c) % 2 ^ y = _
  rw [Nat.shiftRight_eq_div_pow, Nat.pow_mul]

/-- **One window**: the three checks make the claimed floor and mass true. -/
theorem window_sound (G : Base E π S Bad F info den w total es) {sp : Spec} {z J K : Nat} (graph : graphOk F info sp = true)
    (small : smallOk w total sp = true) (sum : Summed w total sp J K) (value : valueOk F info den w total sp z J K = true) :
    0 < z ∧ ∃ L, Window.Ok E (fun o => Bad (S o)) ⟨opsOf F es sp.t, L, (sp.x : Rat) / z, (sp.W : Rat) / z⟩ := by
  -- the graph
  obtain ⟨ends, graph⟩ := test_iff.1 graph
  obtain ⟨self, graph⟩ := test_iff.1 graph
  obtain ⟨len, graph⟩ := test_iff.1 graph
  rw [choose_eq] at graph
  split at graph
  · cases graph
  rename_i half
  have half : sp.c ≠ sp.c' := fun e => half (by rw [e]; exact Nat.beq_refl _)
  have ends : sp.pot.get sp.start ^^^ sp.pot.get sp.fin = 1 := Nat.eq_of_beq_eq_true ends
  have count (l : List Fan) : (List.rec 0 (fun _ _ ih => Nat.succ ih) l : Nat) = l.length := by
    induction l with
    | nil => rfl
    | cons _ _ ih => rw [List.length_cons, ← ih]
  have len : sp.c + sp.c' = (layers sp.fin sp.gs).length := by
    rw [layers_length, ← count]; exact Nat.eq_of_beq_eq_true len
  obtain ⟨oks, fits, inc, _⟩ := fans_sound graph
  rw [← slots_layers sp.fin] at inc
  have arcs := arcs_all oks
  have ne : layers sp.fin sp.gs ≠ [] := fun e => by rw [e, List.length_nil] at len; omega
  have slot {r : Nat} (hr : r ∈ slots (arcsOf (layers sp.fin sp.gs))) : ∃ A ∈ arcsOf (layers sp.fin sp.gs), ∃ a ∈ A, a.slot = r := by
    obtain ⟨a, ha, rfl⟩ := List.mem_map.1 hr
    obtain ⟨A, hA, ha⟩ := List.mem_flatten.1 ha
    exact ⟨A, hA, a, ha, rfl⟩
  -- the numbers
  obtain ⟨smallJ, smallK, rfl, rfl⟩ := sums_are small fits sum
  obtain ⟨z₀, value⟩ := test_iff.1 value
  obtain ⟨b₀, value⟩ := test_iff.1 value
  obtain ⟨j₀, value⟩ := test_iff.1 value
  obtain ⟨Wz, value⟩ := test_iff.1 value
  obtain ⟨factor, value⟩ := test_iff.1 value
  have z₀ : 0 < z := Eq.mp Nat.blt_eq z₀
  have b₀ : 0 < sp.b := Eq.mp Nat.blt_eq b₀
  have j₀ : 0 < sp.j := Eq.mp Nat.blt_eq j₀
  have Wz : sp.W ≤ z := Nat.le_of_ble_eq_true Wz
  have factor : (sp.j + 1) * sp.a * den ^ sp.c ≤ sp.j * sp.b := Nat.le_of_ble_eq_true factor
  rw [strict_eq] at value
  obtain ⟨mass, value⟩ := test_iff.1 value
  have value : _ = true := value
  obtain ⟨U, N, eq, quiet⟩ := quietK_eq (F := F) (info := info) (den := den) (w := w) (total := total) sp F.M _
  rw [eq] at value
  have value := Nat.le_of_ble_eq_true value
  have digitJ (c : Nat) := part_digit (rateK w total) sp.fin once (layers sp.fin sp.gs) sp.start c smallJ
  have digitQ := part_digit (rateK w total) sp.fin (moment sp.j sp.s) (layers sp.fin sp.gs) sp.start sp.c smallK
  simp only [digitK_eq] at mass value
  rw [digitJ, digitJ] at mass
  rw [digitJ, digitQ] at value
  -- in rational numbers
  have cast₀ (a : Nat) : (0 : Rat) ≤ a := by exact_mod_cast Nat.zero_le a
  have cast₁ {a : Nat} (h : 0 < a) : (0 : Rat) < a := by exact_mod_cast h
  have inv {a : Nat} (h : 0 < a) : (a : Rat) * (a : Rat)⁻¹ = 1 := Rat.mul_inv_cancel _ (by have := cast₁ h; grind)
  have inv₀ {a : Nat} (h : 0 < a) : 0 ≤ (a : Rat)⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 (cast₁ h))
  have invs {a : Nat} (h : 0 < a) (n : Nat) : (a : Rat) ^ n * (a : Rat)⁻¹ ^ n = 1 := by
    rw [← rat_mul_pow, inv h]
    induction n with
    | zero => rfl
    | succ n ih => rw [Rat.pow_succ, ih, Rat.mul_one]
  have i₀ := inv₀ G.pos
  have T₀ : 0 < 2 ^ (sp.s * sp.c') := Nat.two_pow_pos _
  have hl : ((sp.j + 1 : Nat) : Rat) * ((sp.a : Rat) * (sp.b : Rat)⁻¹) ≤ (sp.j : Rat) * (den : Rat)⁻¹ ^ sp.c := by
    have h := Rat.natCast_le_natCast.2 factor
    rw [Rat.natCast_mul, Rat.natCast_mul, Rat.natCast_mul, Rat.natCast_pow] at h
    have h := Rat.mul_le_mul_of_nonneg_right h (Rat.mul_nonneg (Rat.pow_nonneg (n := sp.c) i₀) (inv₀ b₀))
    have e₁ := invs G.pos sp.c
    have e₂ := inv b₀
    generalize (den : Rat) ^ sp.c = D at *
    generalize (den : Rat)⁻¹ ^ sp.c = D' at *
    generalize ((sp.j + 1 : Nat) : Rat) = j1 at *
    generalize (sp.b : Rat)⁻¹ = b' at *
    have a₁ : j1 * (sp.a : Rat) * D * (D' * b') = j1 * (sp.a * b') * (D * D') := by grind
    have a₂ : (sp.j : Rat) * sp.b * (D' * b') = sp.j * D' * (sp.b * b') := by grind
    rw [a₁, a₂, e₁, e₂, Rat.mul_one, Rat.mul_one] at h; exact h
  obtain ⟨L, floor⟩ := sums_floor (Γ := opsOf F es sp.t) (fin := sp.fin) (start := sp.start) (pot := sp.pot.get)
    (name := fun r => F.flips (info.get r)) (quiet := quietOf es) (cell := cellsOf es) (q := rateK w total)
    G.draws G.pair (distinct_of G sp.t) ne (nodes_nodup fits) inc (right_of G sp.t _) (fun A hA a ha => (arcs A hA a ha).flips) ends
    (fun p hp => free_of G sp.t (path_order arcs (bit_of self) hp).2) i₀ (inv G.pos)
    (fun r hr => by obtain ⟨A, hA, a, ha, rfl⟩ := slot hr; exact rate_of G (arcs A hA a ha).home (arcs A hA a ha).above)
    len half (Q := (U : Rat) * (den : Rat)⁻¹ ^ N) (Rat.mul_nonneg (cast₀ _) (Rat.pow_nonneg i₀)) (by rw [quiet]; exact quiet_ge G sp.t)
    (s := sp.s) j₀ (Rat.mul_nonneg (cast₀ sp.a) (inv₀ b₀)) hl
    (e := ((2 ^ (sp.s * sp.c') : Nat) : Rat)⁻¹) (by rw [Rat.mul_comm]; exact inv T₀)
  generalize part (rateK w total) sp.fin once (layers sp.fin sp.gs) sp.start sp.c = J at *
  generalize part (rateK w total) sp.fin once (layers sp.fin sp.gs) sp.start sp.c' = J' at *
  generalize part (rateK w total) sp.fin (moment sp.j sp.s) (layers sp.fin sp.gs) sp.start sp.c = K at *
  refine ⟨z₀, L, ⟨?_, ?_, ?_⟩⟩
  · have low : (sp.x : Rat) / z ≤ (U : Rat) * (den : Rat)⁻¹ ^ N * (sp.j : Rat)⁻¹ * (((sp.j + 1 : Nat) : Rat) * ((sp.a : Rat) * (sp.b : Rat)⁻¹) * J
        - ((sp.a : Rat) * (sp.b : Rat)⁻¹) ^ (sp.j + 1) * (((den : Rat) ^ sp.c') ^ sp.j * ((2 ^ (sp.s * sp.c') : Nat) : Rat)⁻¹) * K) := by
      have h := Rat.natCast_le_natCast.2 value
      simp only [Nat.add_eq, Nat.mul_eq, Nat.pow_eq, Nat.succ_eq_add_one, Rat.natCast_add, Rat.natCast_mul, Rat.natCast_pow] at h
      simp only [Rat.natCast_add, Rat.natCast_pow]
      have T₁ : (2 : Rat) ^ (sp.s * sp.c') * ((2 : Rat) ^ (sp.s * sp.c'))⁻¹ = 1 := by
        have := inv T₀; rwa [Rat.natCast_pow] at this
      have T₂ : 0 ≤ ((2 : Rat) ^ (sp.s * sp.c'))⁻¹ := by
        have := inv₀ T₀; rwa [Rat.natCast_pow] at this
      have h := Rat.mul_le_mul_of_nonneg_right h (Rat.mul_nonneg (Rat.mul_nonneg (Rat.mul_nonneg (inv₀ z₀) (Rat.pow_nonneg (n := N) i₀))
        (Rat.mul_nonneg (inv₀ j₀) (Rat.pow_nonneg (n := sp.j + 1) (inv₀ b₀)))) T₂)
      have e₁ := inv z₀
      have e₂ := invs G.pos N
      have e₃ := inv j₀
      have e₄ := invs b₀ (sp.j + 1)
      have e₅ := inv b₀
      have e₆ := invs b₀ sp.j
      rw [Rat.div_def, rat_mul_pow (sp.a : Rat)]
      rw [show ((2 : Nat) : Rat) = 2 from rfl] at h ⊢
      generalize (2 : Rat) ^ (sp.s * sp.c') = T at *
      generalize T⁻¹ = T' at *
      generalize (sp.a : Rat) ^ (sp.j + 1) = ap at *
      rw [Rat.pow_succ (sp.b : Rat)⁻¹] at h ⊢ e₄
      rw [Rat.pow_succ (sp.b : Rat)] at h e₄
      generalize (sp.b : Rat) ^ sp.j = bq at *
      generalize (sp.b : Rat)⁻¹ ^ sp.j = bq' at *
      generalize (sp.b : Rat)⁻¹ = b' at *
      generalize (den : Rat) ^ N = DN at *
      generalize (den : Rat)⁻¹ ^ N = DN' at *
      generalize ((den : Rat) ^ sp.c') ^ sp.j = Dj at *
      generalize (z : Rat)⁻¹ = z' at *
      generalize (sp.j : Rat)⁻¹ = j' at *
      have a₁ : (sp.x * DN * (sp.j * (bq * sp.b * T)) + z * U * (ap * Dj * K)) * (z' * DN' * (j' * (bq' * b')) * T')
          = sp.x * z' * ((DN * DN') * ((sp.j * j') * ((bq * sp.b * (bq' * b')) * (T * T'))))
            + (z * z') * (U * DN' * j' * (ap * (bq' * b') * (Dj * T') * K)) := by grind
      have a₂ : (z * U * ((sp.j + ((1 : Nat) : Rat)) * sp.a * (bq * T) * J)) * (z' * DN' * (j' * (bq' * b')) * T')
          = (z * z') * ((bq * bq') * ((T * T') * (U * DN' * j' * ((sp.j + ((1 : Nat) : Rat)) * (sp.a * b') * J)))) := by grind
      rw [a₁, a₂, e₁, e₂, e₃, e₄, e₆, T₁] at h
      grind
    have F₁ := Trellis.Floor.lower G.draws floor low
    refine { F₁ with mass := fun g g₀ hg => ?_ }
    by_cases e : sp.W = z
    · show E (fun o => L o * g o) ≤ (sp.W : Rat) / z * E g
      rw [e, Rat.div_def, inv z₀, Rat.one_mul]
      refine G.draws.mono fun o => ?_
      have := Rat.mul_le_mul_of_nonneg_right (F₁.le_one o) (g₀ o)
      rwa [Rat.one_mul] at this
    · refine Rat.le_trans (F₁.mass g g₀ hg) (Rat.mul_le_mul_of_nonneg_right ?_ (G.draws.nonneg g₀))
      show (J : Rat) * _ + _ ≤ (sp.W : Rat) / z
      rw [choose_eq] at mass
      split at mass
      · next h => exact absurd (Nat.eq_of_beq_eq_true h) e
      have h := Rat.natCast_le_natCast.2 (Nat.le_of_ble_eq_true mass)
      simp only [Nat.add_eq, Nat.mul_eq, Nat.pow_eq, Rat.natCast_add, Rat.natCast_mul, Rat.natCast_pow, rat_pow_add] at h
      have h := Rat.mul_le_mul_of_nonneg_right h (Rat.mul_nonneg (inv₀ z₀)
        (Rat.mul_nonneg (Rat.pow_nonneg (n := sp.c) i₀) (Rat.pow_nonneg (n := sp.c') i₀)))
      have e₁ := inv z₀
      have e₂ := invs G.pos sp.c
      have e₃ := invs G.pos sp.c'
      rw [Rat.div_def]
      generalize (den : Rat) ^ sp.c = D at *
      generalize (den : Rat)⁻¹ ^ sp.c = d at *
      generalize (den : Rat) ^ sp.c' = D₂ at *
      generalize (den : Rat)⁻¹ ^ sp.c' = d₂ at *
      generalize (z : Rat)⁻¹ = z' at *
      have a₁ : (z * (J * D₂ + J' * D)) * (z' * (d * d₂)) = (z * z') * (J * d * (D₂ * d₂) + J' * d₂ * (D * d)) := by grind
      have a₂ : (sp.W * (D * D₂)) * (z' * (d * d₂)) = sp.W * z' * ((D * d) * (D₂ * d₂)) := by grind
      rw [a₁, a₂, e₁, e₂, e₃] at h
      grind
  · show 0 ≤ (sp.x : Rat) / z
    rw [Rat.div_def]; exact Rat.mul_nonneg (cast₀ _) (inv₀ z₀)
  · show (sp.W : Rat) / z ≤ 1
    have := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 Wz) (inv₀ z₀)
    rwa [inv z₀, ← Rat.div_def] at this

end

/-! ### All windows -/

/-- The checked windows, one after the other, with numbers from `s` on; `X` and `W` are the sums of the claimed numerators. -/
inductive Chain (F : Format) (info : Bin) (den w total z : Nat) : List Spec → Nat → Nat → Nat → Prop
  | done (s : Nat) : Chain F info den w total z [] s 0 0
  | more (sp : Spec) (sps : List Spec) (s X W J K : Nat) (later : Nat.ble s sp.t = true) (graph : graphOk F info sp = true)
      (small : smallOk w total sp = true) (sum : Summed w total sp J K) (value : valueOk F info den w total sp z J K = true)
      (rest : Chain F info den w total z sps (Nat.succ sp.t) X W) :
      Chain F info den w total z (sp :: sps) s (Nat.add sp.x X) (Nat.add sp.W W)

/-- **The check of the sum**: `x / y` is at most `X / z` for a single window, and at most `(X / z) (1 - W / z)` for several. -/
noncomputable def sumOk (many : Bool) (z X W x y : Nat) : Bool :=
  if! (Nat.blt 0 y) then (if! (Nat.blt 0 z) then
    (if! many then (Nat.ble (Nat.mul x (Nat.mul z z)) (Nat.mul (Nat.mul y X) (Nat.sub z W))) else
      (Nat.ble (Nat.mul x z) (Nat.mul y X)))
  else false) else false

/-- Whether there are several windows. -/
noncomputable def several (sps : List Spec) : Bool := List.rec false (fun _ sps _ => List.rec false (fun _ _ _ => true) sps) sps

section
variable {F : Format} {info : Bin} {es : List Show} {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} {S : Draw → Nat} {Bad : Nat → Prop}
  {den w total : Nat}

theorem chain_sound (G : Base E π S Bad F info den w total es) {z : Nat} {sps : List Spec} {s X W : Nat}
    (h : Chain F info den w total z sps s X W) :
    ∃ ws, (∀ v ∈ ws, Window.Ok E (fun o => Bad (S o)) v) ∧ Window.Apart ws ∧ ws.length = sps.length ∧
      (∀ v ∈ ws, ∀ j ∈ v.Γ, ∃ e ∈ es, e.j = j ∧ s ≤ e.lane >>> F.e) ∧
      Window.floors ws = (X : Rat) / z ∧ Window.masses ws = (W : Rat) / z := by
  induction h with
  | done s =>
    refine ⟨[], nofun, .nil, rfl, nofun, ?_, ?_⟩ <;>
      (simp only [Window.floors, Window.masses]; rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.div_def, Rat.zero_mul])
  | more sp sps s X W J K later graph small sum value _ ih =>
    obtain ⟨_, L, ok⟩ := window_sound G graph small sum value
    obtain ⟨ws, oks, apart, len, mems, f, m⟩ := ih
    have later := Nat.le_of_ble_eq_true later
    refine ⟨_ :: ws, List.forall_mem_cons.2 ⟨ok, oks⟩, List.pairwise_cons.2 ⟨fun v hv j hj hj' => ?_, apart⟩, congrArg Nat.succ len,
      List.forall_mem_cons.2 ⟨fun j hj => ?_, fun v hv j hj => ?_⟩, ?_, ?_⟩
    · obtain ⟨e, he, same, home⟩ := mem_opsOf hj
      obtain ⟨e', he', same', ge⟩ := mems v hv j hj'
      have : e = e' := by
        refine Classical.byContradiction fun ne => ?_
        rcases pairwise_or G.distinct he he' ne with h | h
        · exact h (same.trans same'.symm)
        · exact h (same'.trans same.symm)
      subst this; omega
    · obtain ⟨e, he, same, home⟩ := mem_opsOf hj
      exact ⟨e, he, same, by omega⟩
    · obtain ⟨e, he, same, ge⟩ := mems v hv j hj
      exact ⟨e, he, same, by omega⟩
    · simp only [Window.floors, f]
      rw [show Nat.add sp.x X = sp.x + X from rfl, Rat.natCast_add, Rat.div_def, Rat.div_def, Rat.div_def, Rat.add_mul]
    · simp only [Window.masses, m]
      rw [show Nat.add sp.W W = sp.W + W from rfl, Rat.natCast_add, Rat.div_def, Rat.div_def, Rat.div_def, Rat.add_mul]

/-- **The floor of all windows.** -/
theorem base_floor (G : Base E π S Bad F info den w total es) {z x y X W : Nat} {sps : List Spec}
    (chain : Chain F info den w total z sps 0 X W) (h : sumOk (several sps) z X W x y = true) :
    (x : Rat) / y ≤ E fun o => ind (Bad (S o)) := by
  obtain ⟨ypos, h⟩ := test_iff.1 h
  obtain ⟨z₀, h⟩ := test_iff.1 h
  have z₀ : 0 < z := Eq.mp Nat.blt_eq z₀
  have cast₀ (a : Nat) : (0 : Rat) ≤ a := by exact_mod_cast Nat.zero_le a
  have cast₁ {a : Nat} (h : 0 < a) : (0 : Rat) < a := by exact_mod_cast h
  have y₀ := cast₁ (Eq.mp Nat.blt_eq ypos)
  have inv {a : Nat} (h : 0 < a) : (a : Rat) * (a : Rat)⁻¹ = 1 := Rat.mul_inv_cancel _ (by have := cast₁ h; grind)
  have inv₀ {a : Nat} (h : 0 < a) : 0 ≤ (a : Rat)⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 (cast₁ h))
  have yi := inv (Eq.mp Nat.blt_eq ypos)
  have yi₀ := inv₀ (Eq.mp Nat.blt_eq ypos)
  obtain ⟨ws, oks, apart, len, _, f, m⟩ := chain_sound G chain
  have once := G.draws.floor_once oks apart
  obtain ⟨gain, _, f₀, m₀⟩ := G.draws.gain_ge oks
  have none (e : x = 0) : (x : Rat) / y ≤ E fun o => ind (Bad (S o)) := by
    rw [e, show ((0 : Nat) : Rat) = 0 from rfl, Rat.div_def, Rat.zero_mul]
    exact G.draws.nonneg fun o => ind_nonneg _
  match sps, len, chain, h with
  | [], _, chain, h =>
    cases chain
    have h : x * z ≤ y * 0 := Nat.le_of_ble_eq_true h
    refine none (Nat.eq_zero_of_le_zero ?_)
    exact Nat.le_of_mul_le_mul_right (by omega) z₀
  | [sp], len, _, h =>
    have h : x * z ≤ y * X := Nat.le_of_ble_eq_true h
    obtain ⟨v, rfl⟩ : ∃ v, ws = [v] := List.length_eq_one_iff.1 len
    refine Rat.le_trans ?_ once
    simp only [Window.floors] at f
    simp only [Window.gain, Window.miss]
    have h := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 h) (Rat.mul_nonneg yi₀ (inv₀ z₀))
    rw [Rat.natCast_mul, Rat.natCast_mul] at h
    have e := inv z₀
    rw [Rat.div_def] at f ⊢
    generalize (y : Rat)⁻¹ = y' at *
    generalize (z : Rat)⁻¹ = z' at *
    have a₁ : (x : Rat) * z * (y' * z') = x * y' * (z * z') := by grind
    have a₂ : (y : Rat) * X * (y' * z') = (y * y') * (X * z') := by grind
    rw [a₁, a₂, e, yi, ← f] at h
    grind
  | _ :: _ :: _, _, _, h =>
    have h : x * (z * z) ≤ y * X * (z - W) := Nat.le_of_ble_eq_true h
    by_cases le : W ≤ z
    · refine Rat.le_trans ?_ (Rat.le_trans gain once)
      have cast : ((z - W : Nat) : Rat) = (z : Rat) - W := by
        have : ((z - W : Nat) : Rat) + (W : Rat) = (z : Rat) := by rw [← Rat.natCast_add, Nat.sub_add_cancel le]
        grind
      have h := Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 h) (Rat.mul_nonneg yi₀ (Rat.mul_nonneg (inv₀ z₀) (inv₀ z₀)))
      rw [Rat.natCast_mul, Rat.natCast_mul, Rat.natCast_mul, Rat.natCast_mul, cast] at h
      have e := inv z₀
      rw [f, m, Rat.div_def, Rat.div_def, Rat.div_def]
      generalize (y : Rat)⁻¹ = y' at *
      generalize (z : Rat)⁻¹ = z' at *
      have a₁ : (x : Rat) * (z * z) * (y' * (z' * z')) = x * y' * ((z * z') * (z * z')) := by grind
      have a₂ : (y : Rat) * X * (z - W) * (y' * (z' * z')) = (y * y') * (X * z' * ((z * z') - W * z')) := by grind
      rw [a₁, a₂, e, yi] at h
      grind
    · refine none ?_
      rw [Nat.sub_eq_zero_of_le (Nat.le_of_lt (Nat.lt_of_not_le le)), Nat.mul_zero] at h
      rcases Nat.eq_zero_or_pos x with z | p
      · exact z
      · exact absurd (Nat.le_zero.1 h) (Nat.ne_of_gt (Nat.mul_pos p (Nat.mul_pos z₀ z₀)))

end

end Paths

/-! ## The circuit -/

namespace Backward
open Line (laneOf)

/-- The lanes of the accounts are what is booked on them. -/
theorem lane_bill {w den : Nat} {ds : List (Nat × Nat)} (small : ∀ d ∈ ds, d.2 ≤ den) (room : ds.length * den < 2 ^ w) (r : Nat) :
    lane w (bill w ds) r = Paths.nsum ds (fun d => if d.1 = r then d.2 else 0) ∧
      Paths.nsum ds (fun d => if d.1 = r then d.2 else 0) ≤ ds.length * den := by
  induction ds generalizing r with
  | nil => simp [bill, lane, Paths.nsum]
  | cons d ds ih =>
    obtain ⟨hd, small⟩ := List.forall_mem_cons.1 small
    have step : (d :: ds).length * den = ds.length * den + den := Nat.succ_mul _ _
    rw [step] at room ⊢
    have ih := fun r => ih small (by omega) r
    have lt : d.2 < 2 ^ w := by omega
    have one (r : Nat) : (if d.1 = r then d.2 else 0) ≤ den := by split <;> omega
    rw [bill, lane_add fun j => by rw [lane_single lt, (ih j).1]; have := (ih j).2; split <;> omega, lane_single lt, (ih r).1, Paths.nsum]
    have same : (if r = d.1 then d.2 else 0) = if d.1 = r then d.2 else 0 := by
      by_cases h : d.1 = r
      · rw [if_pos h, if_pos h.symm]
      · rw [if_neg h, if_neg (Ne.symm h)]
    exact ⟨by rw [same], by have := one r; have := (ih r).2; omega⟩

private theorem sum_eq' (accs : List Nat) : (List.rec 0 (fun a _ ih => Nat.add a ih) accs : Nat) = accs.sum := by
  induction accs with
  | nil => rfl
  | cons a accs ih => rw [List.sum_cons, ← ih]; rfl

/-- **A floor for a circuit from windows of shared operations.**  If the kernel accepts the pass and the checks of all windows
of a certificate, then every decoder `D` has at least the logical error rate `x / y`. -/
theorem stages_sound {P : Backward} {Ci : Circuit} {F : Format} {info : Bin} {N b X Z n x y z A W : Nat} {accs : List Nat}
    {sps : List Paths.Spec} (masks : masksOk P = true) (read : P.resultsOk N Ci = true)
    (stages : P.Stages F Ci.den info Ci.ops b X Z accs n) (paid : P.paidOk Ci.den n accs = true)
    (chain : Paths.Chain F info Ci.den P.w P.total z sps 0 A W) (sum : Paths.sumOk (Paths.several sps) z A W x y = true)
    (D : Nat → Nat) : (x : Rat) / y ≤ Ci.ler D := by
  obtain ⟨hP, keep⟩ := masks_sound masks
  obtain ⟨dets, obs, hv⟩ := results_sound read
  have start := view_none (P := P) Ci
  simp only [paidOk, Bool.and_eq_true, Nat.blt_eq, Nat.beq_eq, sum_eq'] at paid
  obtain ⟨⟨pos, room⟩, total⟩ := paid
  obtain ⟨es, tail, owed, len⟩ := stages.sound hP hv start pos
  have room : (debts es).length * Ci.den < 2 ^ P.w := Nat.lt_of_le_of_lt (Nat.mul_le_mul_right _ len) room
  have small : ∀ d ∈ debts es, d.2 ≤ Ci.den := by
    intro d hd
    obtain ⟨e, he, hd⟩ := List.mem_flatMap.1 hd
    rcases List.mem_cons.1 hd with rfl | hd
    · exact pos
    · obtain ⟨c, hc, rfl⟩ := List.mem_map.1 hd
      exact (tail.entries e he).1.small c hc
  have lanes := lane_bill (w := P.w) small room
  rw [← owed, total] at lanes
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
  exact Paths.base_floor (E := fun F => Draw.expect Ci.den (Draw.nums Ci.ops) F Draw.zero)
    ⟨pos, Draw.expect_draws pos tail.proper, pair, fun e he => (tail.entries e he).1, tail.distinct, fun r => (lanes r).1⟩ chain sum

end Backward
end LerProof
