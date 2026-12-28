import LerProof.FewestFit
/-!
# Soundness of the tables of the search for the fewest faults: the rules

The rules that are read off the tables fit the graph.
-/
namespace LerProof.FewestTables
open DecoderProof
open Net (edges)
variable {C : FewestTables} {near far : C.Ref}

/-- The number of classes and of groups at a node. -/
noncomputable def classes (C : FewestTables) (a : Nat) : Nat := min (C.spot a).J 16
noncomputable def groups (C : FewestTables) (a : Nat) : Nat := min (C.spot a).G 16

open Classical in
/-- The rules of the search. -/
noncomputable def Sites.rules (h : C.Sites near far) : Fewest.Rules where
  sees b x := decide (b ≠ C.n) && ((h.data b).find x).isSome
  cut b x := match (h.data b).find x with
    | some p => p.2
    | none => false
  gap := C.cost
  gain := C.saves
  low _ := 0
  top := C.topOf
  close a := C.units ((C.spot a).f + C.height a)
  group b x := if x = C.n + 1 then 0 else match (h.data b).find x with
    | some p => p.1.g.num
    | none => 0
  hide b j v := decide ((b ≤ C.n + 1 ∧ b ≠ C.n ∧ v < C.n) ∧ C.Hides b j v ∧ C.net.Reach b v)
  after a g i := if g < C.groups a then match (pairs (h.data a).arms ((h.data a).choices.at (.of g))).find? (·.1.i == i) with
      | some p => p.2.map Slot.num
      | none => none
    else some 0

theorem zero_lt_classes (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) : 0 < C.classes a := by
  have ok := (h.parts ha).room
  simp only [roomOk, and_rec, Bool.and_eq_true, Nat.blt_eq, h.spot_eq ha] at ok
  have := ok.2.2.1
  unfold classes; omega

theorem zero_lt_groups (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) (hf : a ≠ C.n) : 0 < C.groups a := by
  have ok := (h.parts ha).groups (by rw [h.data_eq ha, h.far_eq]; exact hf)
  simp only [groupsOk, and_rec, Bool.and_eq_true, Nat.blt_eq, h.spot_eq ha] at ok
  have := ok.2.2.2.1
  unfold groups; omega

/-- A gap arrives in a group of the node. -/
theorem group_ok (h : C.Sites near far) {a : Nat} (ha : a ≤ C.n + 1) (hf : a ≠ C.n) {b : Nat} (hb : b < C.n + 2)
    {g : Slot} (join : C.Joins b a g.num) : g.num < C.groups a := by
  have hs := sizes_sound h.sizes
  have kd := hs.kd_ge
  have ok := (h.parts ha).groups (by rw [h.data_eq ha, h.far_eq]; exact hf)
  simp only [groupsOk, and_rec, Bool.and_eq_true, Nat.beq_eq, h.spot_eq ha] at ok
  have none := ok.2.2.2.2.1
  have small := num_lt g
  suffices g.num < (C.spot a).G by unfold groups; omega
  refine Nat.lt_of_not_le fun big => ?_
  have bit := Nat.testBit_and (C.spot a).mem ((2 ^ 16 - 2 ^ (C.spot a).G) * C.ones) (C.kd * b + g.num)
  have none : (C.spot a).mem &&& ((2 ^ 16 - 2 ^ (C.spot a).G) * C.ones) = 0 := none
  have le : 2 ^ 16 ≤ 2 ^ C.kd := Nat.pow_le_pow_right Nat.two_pos kd
  have pos := Nat.two_pow_pos (C.spot a).G
  have at_g := testBit_lane C.kd ((2 ^ 16 - 2 ^ (C.spot a).G) * C.ones) b g.num
  have top : (2 ^ 16 - 2 ^ (C.spot a).G).testBit g.num = true := by
    have less : 2 ^ (C.spot a).G ≤ 2 ^ g.num := Nat.pow_le_pow_right Nat.two_pos big
    have less' : 2 ^ g.num < 2 ^ 16 := Nat.pow_lt_pow_right (by omega) small
    rw [← Nat.sub_add_cancel pos, Nat.testBit_two_pow_sub_succ (by omega), Nat.testBit_two_pow_sub_one]
    simp [small, Nat.not_lt.2 big]
  rw [hs.lane_scale (by omega), if_pos hb, top, decide_eq_true (by omega : g.num < C.kd), Bool.true_and] at at_g
  have join : (C.spot a).mem.testBit (C.kd * b + g.num) = true := join
  rw [none, Nat.zero_testBit, join, ← at_g] at bit
  cases bit

section
variable (h : C.Sites near far)
include h

theorem find_some {b x : Nat} {p : C.Gap × Bool} (e : (h.data b).find x = some p) : p ∈ (h.data b).gaps ∧ p.1.to.a = x :=
  ⟨List.mem_of_find?_eq_some e, by simpa using List.find?_some e⟩

theorem find_of {b : Nat} {p : C.Gap × Bool} (hp : p ∈ (h.data b).gaps) : ∃ p', (h.data b).find p.1.to.a = some p' ∧
    (p.2 = true → p'.2 = true) := by
  have some : ((h.data b).find p.1.to.a).isSome := List.find?_isSome.2 ⟨p, hp, by simp⟩
  obtain ⟨p', e⟩ := Option.isSome_iff_exists.1 some
  refine ⟨p', e, fun cut => ?_⟩
  -- The gaps that may be cut come first.
  simp only [Data.find, Data.gaps, List.find?_append] at e hp
  simp only [List.mem_append, List.mem_map] at hp
  obtain ⟨g, hg, rfl⟩ := hp.resolve_right (fun ⟨g, _, e⟩ => by rw [← e] at cut; cases cut)
  have found : ((List.map (·, true) (h.data b).cuts.list).find? fun p => p.1.to.a == g.to.a).isSome :=
    List.find?_isSome.2 ⟨(g, true), List.mem_map.2 ⟨g, hg, rfl⟩, by simp⟩
  obtain ⟨p'', e'⟩ := Option.isSome_iff_exists.1 found
  rw [e', Option.some_or] at e
  cases e
  obtain ⟨g', -, rfl⟩ := List.mem_map.1 (List.mem_of_find?_eq_some e')
  rfl

/-- The nodes where a gap from `b` ends. -/
theorem mem_ends {b x : Nat} (hx : x ∈ h.rules.ends C.net b) : (b = C.n + 1 ∧ x = C.n + 1) ∨
    b ≠ C.n ∧ x < C.n ∧ x ≠ b ∧ ∃ p ∈ (h.data b).gaps, (h.data b).find x = some p ∧ p.1.to.a = x := by
  simp only [Fewest.Rules.ends, List.mem_append, List.mem_ite_nil_right, List.mem_singleton, List.mem_filter, List.mem_range,
    Bool.and_eq_true, bne_iff_ne, Sites.rules, decide_eq_true_eq, Option.isSome_iff_exists] at hx
  rcases hx with hx | ⟨lt, ne, hf, p, e⟩
  · exact .inl hx
  · exact .inr ⟨hf, lt, ne, p, (find_some h e).1, e, (find_some h e).2⟩

/-- A gap ends where the distance is exact, in a group that knows about it. -/
theorem ends_facts {b x : Nat} (hb : b ≤ C.n + 1) (hx : x ∈ h.rules.ends C.net b) : x ≤ C.n + 1 ∧ x ≠ C.n ∧ b ≠ C.n ∧
    0 < C.E b x ∧ (x = C.n + 1 → b = C.n + 1) ∧ C.net.Reach b x ∧ h.rules.group b x < C.groups x ∧
    (h.rules.group b x ≠ 0 → x < C.n ∧ C.Joins b x (h.rules.group b x)) := by
  have hs := sizes_sound h.sizes
  have W_lt := hs.W_lt
  rcases mem_ends h hx with ⟨rfl, rfl⟩ | ⟨hf, lt, ne, p, hp, e, rfl⟩
  · have group : h.rules.group (C.n + 1) (C.n + 1) = 0 := if_pos rfl
    refine ⟨hb, by omega, by omega, ?_, id, .refl _, ?_, fun x => absurd group x⟩
    · rw [(col_facts h hb).refl]; omega
    · rw [group]; exact zero_lt_groups h hb (by omega)
  · have facts := gap_facts h hb hf
    have hx : p.1.to.a ≤ C.n + 1 := by omega
    have pos : 0 < C.E b p.1.to.a := by have := facts.deep p hp; rw [symm h hb hx]; omega
    have group : h.rules.group b p.1.to.a = p.1.g.num := by
      simp only [Sites.rules, e, if_neg (show ¬p.1.to.a = C.n + 1 by omega)]
    refine ⟨hx, by omega, hf, pos, by omega, (dist_eq h hb hf hx (by omega) pos).1, ?_, fun _ => ⟨lt, ?_⟩⟩
    · rw [group]; exact group_ok h hx (by omega) (Nat.lt_succ_of_le hb) (facts.mem p hp)
    · rw [group]; exact facts.mem p hp

/-- An arm leads to the other end of its link. -/
theorem arm_to {a : Nat} (ha : a ≤ C.n + 1) {A : C.Arm} (hA : A ∈ (h.data a).arms) {c : Nat}
    (hu : C.net.Uses ⟨A.i, a, c⟩) : A.to.a = c := by
  have ends := ((arms_facts h ha).arm A hA).ends
  have ne := (Tables.links_sound (Tables.sizes_sound h.base) h.links A.i hu.1).ends
  have : ((C.base.link A.i).u = a ∧ (C.base.link A.i).v = c) ∨ ((C.base.link A.i).v = a ∧ (C.base.link A.i).u = c) := hu.2.1
  grind

/-- What the rules say about a fault comes from an arm. -/
theorem after_arm {a : Nat} (ha : a ≤ C.n + 1) (hf : a ≠ C.n) {g i c : Nat} (hg : g < C.groups a)
    (hu : C.net.Uses ⟨i, a, c⟩) : ∃ p ∈ pairs (h.data a).arms ((h.data a).choices.at (.of g)),
      p.1.i = i ∧ p.1.to.a = c ∧ h.rules.after a g i = p.2.map Slot.num ∧
      C.GroupFacts a (h.data a).arms g ((h.data a).choices.at (.of g)) := by
  have small : g < 16 := by unfold groups at hg; omega
  have facts : C.GroupFacts a (h.data a).arms g ((h.data a).choices.at (.of g)) := by
    have := group_facts h ha hf (g := .of g) (by rw [num_of small]; unfold groups at hg; omega)
    rwa [num_of small] at this
  obtain ⟨A, hA, hi, -⟩ := ((arms_facts h ha).dart h hu).2 rfl
  have hA := hA
  rw [← facts.all] at hA
  obtain ⟨p, hp, e⟩ := List.mem_map.1 hA
  have some : ((pairs (h.data a).arms ((h.data a).choices.at (.of g))).find? (·.1.i == i)).isSome :=
    List.find?_isSome.2 ⟨p, hp, by rw [e]; simp [hi]⟩
  obtain ⟨p, e⟩ := Option.isSome_iff_exists.1 some
  have hi : p.1.i = i := by simpa using List.find?_some e
  have hp := List.mem_of_find?_eq_some e
  refine ⟨p, hp, hi, arm_to h ha (facts.all ▸ List.mem_map.2 ⟨p, hp, rfl⟩) (hi ▸ hu), ?_, facts⟩
  simp only [Sites.rules, if_pos hg, e]

end

/-- To a hidden node, the way is shorter without the fault. -/
private theorem alone_keep (h : C.Sites near far) {x c v : Nat} (hx : x ≤ C.n + 1) (hf : x ≠ C.n) (hc : c ≤ C.n + 1)
    (hc' : c < C.n) (ne : x ≠ c) (hv : v < C.n) (hr : C.net.Reach c v) (le : C.E v c + C.way x c ≤ C.E v x) :
    C.net.dist x v + C.net.gain x c ≤ C.net.dist c v := by
  obtain ⟨g₁, g₂⟩ := gain_le_way h hx hf (Nat.le_of_lt hc')
  have g₂ := g₂ ne hc'
  have hv' : v ≤ C.n + 1 := by omega
  obtain ⟨-, eq⟩ := dist_eq h hx hf hv' (by omega) (by rw [symm h hx hv']; omega)
  have ge := dist_ge h hc hr
  rw [symm h hx hv'] at eq
  rw [symm h hc hv'] at ge
  omega

/-- A way that leaves the radius passes a node where it could be cut. -/
private theorem exit (h : C.Sites near far) {b x : Nat} (hb : b ≤ C.n + 1) {T : List Dart} {a : Nat} (hT : C.net.Walk a T x)
    (hn : a = C.n + 1 → b = C.n + 1) (ha : C.W < C.E b a) (hx : C.E b x ≤ C.W) :
    ∃ S S' y, C.net.Walk a S y ∧ C.net.Walk y S' x ∧ C.net.len (edges S) + C.net.len (edges S') = C.net.len (edges T) ∧
      0 < C.E b y ∧ C.E b y ≤ C.W := by
  induction T generalizing a with
  | nil => cases hT; omega
  | cons d T ih =>
    obtain ⟨hd, rfl, hT⟩ := hT
    have one := no_shortcut h hd (Nat.lt_succ_of_le hb) hn
    rcases Nat.lt_or_ge C.W (C.E b d.b) with deep | out
    · obtain ⟨S, S', y, h₁, h₂, h₃, h₄⟩ := ih hT (fun e => absurd e hd.2.2.2) deep
      refine ⟨d :: S, S', y, ⟨hd, rfl, h₁⟩, h₂, ?_, h₄⟩
      simp only [edges, List.map_cons, Net.len] at h₃ ⊢; omega
    · exact ⟨[d], T, d.b, ⟨hd, rfl, rfl⟩, hT, by simp [edges, Net.len], by omega, out⟩

theorem rules_fit (h : C.Sites near far) : h.rules.Fit C.net C.K C.u C.κ fun a => C.height a + C.κ := by
  have hs := sizes_sound h.sizes
  have W_lt := hs.W_lt
  have δ_pos : 0 < C.u := (Tables.sizes_sound h.base).δ_pos
  have H {a : Nat} (ha : a ≤ C.n + 1) := height_eq h ha
  refine ⟨δ_pos, hs.K_ge, fun b x hb hx hr => ?_, fun x hx => ?_, fun x hx => ?_, fun b hb hr => ?_,
    fun a T c ha hT ne _ => ?_, fun b x hb hx ne hr hs => ?_, if_pos rfl, fun b x => ?_, fun b x i c hb hx hu e => ?_,
    fun b x i c j hb hx hu e v hv => ?_, fun x i c hu => ?_⟩
  · -- The cost of a gap.
    have hb : b ≤ C.n + 1 := hb
    obtain ⟨hx', -⟩ := ends_facts h hb hx
    have ge := dist_ge h hb hr
    have slope := Net.height_le' (N := C.net) hb hx'
    rw [H hb, H hx'] at slope
    have := Nat.mul_div_le (C.ρ - C.E x b + C.height b - C.height x) C.u
    rw [symm h hb hx'] at ge
    change C.u * C.cost b x + (C.height x + C.κ) ≤ C.net.dist b x + (C.height b + C.κ)
    change C.u * C.cost b x ≤ _ at this
    omega
  · rw [H hx]
    change C.height x + C.κ ≤ C.u * 0 + C.height x + C.κ ∧ C.u * 0 + C.height x + C.κ < C.height x + C.κ + C.u
    omega
  · rw [H hx]
    have := (units_ge h (2 * C.height x + C.κ)).1
    change C.height x + (C.height x + C.κ) ≤ C.u * C.units (2 * C.height x + C.κ)
    omega
  · obtain ⟨T, hT, e⟩ := Net.dist_walk hr
    have f := f_le h hT
    rw [e] at f
    change _ ≤ C.net.dist b C.n at f
    have := (units_ge h ((C.spot b).f + C.height b)).2
    change C.u * C.units ((C.spot b).f + C.height b) + C.κ < C.net.dist b C.n + (C.height b + C.κ) + C.u
    omega
  · -- What a run saves.
    have ha : a ≤ C.n + 1 := ha
    have hc : c ≤ C.n + 1 := hT.end_le (net_ok h) ha
    have near : c ≠ C.n + 1 := fun e => ne (by subst e; exact (Net.Reach.to_near ⟨T, hT⟩ : a = C.n + 1).symm)
    have far : a ≠ C.n := fun e => ne (by subst e; exact (Net.Reach.of_far ⟨T, hT⟩ : c = C.n))
    have := (gain_le_way h ha far (c := c) (by omega)).1
    have := (units_ge h (C.way a c + C.height c - C.height a)).1
    change C.net.gain a c + (C.height c + C.κ) ≤ C.u * C.units (C.way a c + C.height c - C.height a) + (C.height a + C.κ)
    omega
  · -- A gap that leaves the radius is cut.
    have hb : b ≤ C.n + 1 := hb
    have hx : x < C.n := hx
    have hf : b ≠ C.n := fun e => ne (by subst e; exact (Net.Reach.of_far hr : x = C.n))
    have facts := gap_facts h hb hf
    -- It suffices to find a node on a shortest way that is not listed itself.
    suffices found : ∃ y < C.n, y ≠ b ∧ 0 < C.E y b ∧ C.net.Reach y x ∧ C.net.dist b y + C.net.dist y x ≤ C.net.dist b x ∧
        ¬∃ p ∈ (h.data b).gaps, p.1.to.a = y by
      obtain ⟨y, hy, ne', pos, hr', short, out⟩ := found
      have hy' : y ≤ C.n + 1 := by omega
      obtain ⟨p, hp, cut, le⟩ := (facts.cover y hy ne' pos).resolve_left out
      have hm := facts.lt p hp
      have hm' : p.1.to.a ≤ C.n + 1 := by omega
      have deep := facts.deep p hp
      have small := E_lt h hb hf hm' (by omega) (Ne.symm (facts.ne p hp))
      rw [symm h hm' hb] at deep le
      have pos' : 0 < C.E y p.1.to.a := by omega
      obtain ⟨r₁, e₁⟩ := dist_eq h hb hf hm' (by omega) (by omega : 0 < C.E b p.1.to.a)
      obtain ⟨r₂, e₂⟩ := dist_eq h hb hf hy' (by omega) (by rw [symm h hb hy']; exact pos)
      rw [symm h hy' hm'] at le pos'
      obtain ⟨r₃, e₃⟩ := dist_eq h hm' (by omega) hy' (by omega) pos'
      rw [symm h hb hy'] at e₂
      have tri := Net.dist_tri (N := C.net) y hm' (show x ≤ C.n + 1 by omega)
      obtain ⟨p', e', cut'⟩ := find_of h hp
      refine ⟨p.1.to.a, ?_, ?_, r₁, r₃.trans hr', by omega, by omega⟩
      · simp only [Fewest.Rules.ends, List.mem_append, List.mem_filter, List.mem_range, Bool.and_eq_true, bne_iff_ne]
        refine .inr ⟨hm, facts.ne p hp, ?_⟩
        simp only [Sites.rules, e', Option.isSome_some, Bool.and_true, decide_eq_true_eq]; exact hf
      · simp only [Sites.rules, e']; exact cut' cut
    have hx' : x ≤ C.n + 1 := by omega
    have own := (col_facts h hb).refl
    rcases Nat.lt_or_ge C.W (C.E b x) with deep | out
    · refine ⟨x, hx, ne, by rw [symm h hx' hb]; omega, .refl _, by rw [Net.dist_self]; omega, fun ⟨p, hp, e⟩ => ?_⟩
      obtain ⟨p', e', -⟩ := find_of h hp
      rw [e] at e'
      simp only [Sites.rules, e', Option.isSome_some, Bool.and_true, decide_eq_false_iff_not] at hs
      exact hs hf
    · obtain ⟨T, hT, len⟩ := Net.dist_walk hr
      obtain ⟨S, S', y, h₁, h₂, h₃, pos, low⟩ := exit h hb hT id (by omega) out
      have ne' : y ≠ b := fun e => by rw [e] at low; omega
      have hy : y ≤ C.n + 1 := h₁.end_le (net_ok h) hb
      have near : y ≠ C.n + 1 := fun e => ne' (by subst e; exact (Net.Reach.to_near ⟨S, h₁⟩ : b = C.n + 1).symm)
      have far : y ≠ C.n := fun e => by
        subst e; have : x = C.n := Net.Reach.of_far ⟨S', h₂⟩; omega
      have := Net.dist_le h₁; have := Net.dist_le h₂
      refine ⟨y, by omega, ne', by rw [symm h hy hb]; exact pos, ⟨S', h₂⟩, by omega, fun ⟨p, hp, e⟩ => ?_⟩
      have := facts.deep p hp
      rw [e, symm h hy hb] at this; omega
  · -- Class 0 hides no node.
    simp only [Sites.rules, decide_eq_false_iff_not]
    rintro ⟨⟨hb, -, hv⟩, hide, -⟩
    have ok := (h.parts hb).room
    simp only [roomOk, and_rec, Bool.and_eq_true, Nat.beq_eq, h.spot_eq hb] at ok
    exact not_has_zero (C := C) (ok.2.2.2.1 ▸ hs.has_level.2 ⟨hide, by omega⟩)
  · -- A fault that is left out makes the way longer.
    have hb : b ≤ C.n + 1 := hb
    have hc : c ≤ C.n := hu.end_le (net_ok h)
    obtain ⟨hx', hf, hf', pos, near, hr, small, join⟩ := ends_facts h hb hx
    obtain ⟨p, hp, hi, rfl, after, facts⟩ := after_arm h hx' hf small hu
    rw [after] at e
    have none : p.2 = none := by cases o : p.2 with
      | none => rfl
      | some s => rw [o] at e; cases e
    obtain ⟨one, all⟩ := (facts.drop p hp none).resolve_left hu.2.2.2
    have le := all b (by omega) (join one).2
    have ge := dist_ge h hb hr
    obtain ⟨-, eq⟩ := dist_eq h hb hf' (Nat.le_succ_of_le hc) (by omega) (by omega : 0 < C.E b p.1.to.a)
    have := (gain_le_way h hx' hf hc).1
    omega
  · -- What a class hides after a fault.
    have hb : b ≤ C.n + 1 := hb
    obtain ⟨hx', hf, hf', pos, near, hr, small, join⟩ := ends_facts h hb hx
    obtain ⟨p, hp, hi, rfl, after, facts⟩ := after_arm h hx' hf small hu
    have ne : x ≠ p.1.to.a := Net.dart_ne (net_ok h) hu
    rw [after] at e
    simp only [Sites.rules, decide_eq_true_eq] at hv
    obtain ⟨⟨hc, hc', hv⟩, hide, hr'⟩ := hv
    have near' : p.1.to.a ≠ C.n + 1 := hu.2.2.2
    obtain ⟨s, o, rfl⟩ : ∃ s, p.2 = some s ∧ s.num = j := by
      cases o : p.2 with
      | none => rw [o] at e; cases e
      | some s => rw [o] at e; exact ⟨s, rfl, Option.some.inj e⟩
    have v_le : v ≤ C.n + 1 := by omega
    rcases facts.keep p hp s o with alone | ⟨one, -, turned, all⟩
    · exact .inl (alone_keep h hx' hf hc (by omega) ne hv hr' (alone v (by omega) hide))
    · obtain ⟨lt, join⟩ := join one
      obtain ⟨le, pos'⟩ := turned b (by omega) join
      rcases all v (by omega) hide with le' | ⟨le', pos''⟩
      · exact .inl (alone_keep h hx' hf hc (by omega) ne hv hr' le')
      · refine .inr ⟨by change x ≠ C.n + 1; omega, hc', ?_, ?_⟩
        · obtain ⟨-, eq⟩ := dist_eq h hb hf' hc (by omega) pos'
          have ge := dist_ge h hb hr
          rw [H hx', H hc]; omega
        · rw [symm h v_le hx'] at pos'' le'
          obtain ⟨-, eq⟩ := dist_eq h hx' hf v_le (by omega) pos''
          have ge := dist_ge h hc hr'
          rw [symm h hc v_le] at ge
          rw [H hx', H hc]
          change _ ∨ _ ∧ (C.base.link i).u ≠ x
          rw [hi] at le'
          split at le'
          · exact .inl (by omega)
          · rename_i u; exact (Nat.lt_or_eq_of_le (by omega)).imp id fun e => ⟨e, u⟩
  · -- Group 0 allows every fault.
    have hx' : x ≤ C.n + 1 := hu.le (net_ok h)
    have hf : x ≠ C.n := hu.2.2.1
    obtain ⟨p, hp, hi, rfl, after, facts⟩ := after_arm h hx' hf (zero_lt_groups h hx' hf) hu
    have ne : x ≠ p.1.to.a := Net.dart_ne (net_ok h) hu
    cases o : p.2 with
    | none => exact absurd rfl ((facts.drop p hp o).resolve_left hu.2.2.2).1
    | some s =>
      refine ⟨s.num, by rw [after, o]; rfl, fun v hv => ?_⟩
      simp only [Sites.rules, decide_eq_true_eq] at hv
      obtain ⟨⟨hc, hc', hv⟩, hide, hr'⟩ := hv
      have near' : p.1.to.a ≠ C.n + 1 := hu.2.2.2
      have alone := (facts.keep p hp s o).resolve_right fun x => x.1 rfl
      exact alone_keep h hx' hf hc (by omega) ne hv hr' (alone v (by omega) hide)

end LerProof.FewestTables
