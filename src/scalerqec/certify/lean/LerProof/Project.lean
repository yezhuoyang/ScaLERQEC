import LerProof.Graph
/-!
# From the detector error model to the matching graph

A matching decoder treats the connected parts of its graph separately, and only one part carries the observable.  Here
the failure probability on the full model is bounded by that of the part (`project`), where the mechanisms that flip the
same edge are merged.  Naming the detectors of the part by `0 … n-1` then gives a `Net` (`ambiguous_bad`).
-/
namespace LerProof
open DecoderProof

/-- Some choice of edges explains the syndrome. -/
def Reaches (G : Graph) (s : Nat) : Prop := ∃ x, G.syndrome x = s

/-- Some explanation of `s` within `κ` of the lightest one has other observables than `l`. -/
def Ambiguous (G : Graph) (κ s l : Nat) : Prop := ∃ x, G.Best s x κ ∧ G.observables x ≠ l

/-- Probability that an odd number of the mechanisms occurs. -/
def odds (den : Nat) : List Mech → Rat
  | [] => 0
  | m :: ms => (m.p : Rat) / den * (1 - odds den ms) + (1 - (m.p : Rat) / den) * odds den ms

/-- The mechanisms are listed edge by edge: first those that flip the first edge of the part `C`, and so on; the last
ones do not touch the part. -/
inductive Grouped (C den : Nat) : Graph → List Mech → List Rat → Prop
  | nil {ms : List Mech} (h : ∀ m ∈ ms, m.dets &&& C = 0 ∧ m.obs = 0) : Grouped C den [] ms []
  | cons {g : Edge} {G : Graph} {grp ms : List Mech} {ps : List Rat}
      (h : ∀ m ∈ grp, m.dets &&& C = g.dets ∧ m.obs = g.obs) (rest : Grouped C den G ms ps) :
      Grouped C den (g :: G) (grp ++ ms) (odds den grp :: ps)

/-- The graph is the part `G₁` on the detectors `C` followed by edges that touch neither `C` nor an observable. -/
structure Splits (C : Nat) (G₁ G₂ : Graph) : Prop where
  inside : ∀ g ∈ G₁, g.dets &&& C = g.dets
  outside : ∀ g ∈ G₂, g.dets &&& C = 0 ∧ g.obs = 0

/-! ## XOR of chosen masks -/

private theorem ite_xor (a b : Bool) (d : Nat) :
    (if a ^^ b then d else 0) = (if a then d else 0) ^^^ if b then d else 0 := by
  cases a <;> cases b <;> simp

theorem pick_xor (ds : List Nat) (x y : Choice) : pick ds (fun i => x i ^^ y i) = pick ds x ^^^ pick ds y := by
  induction ds generalizing x y with
  | nil => simp [pick]
  | cons d ds ih => simp only [pick, ih, ite_xor]; ac_rfl

theorem pick_and (ds : List Nat) (x : Choice) (C : Nat) : pick ds x &&& C = pick (ds.map (· &&& C)) x := by
  induction ds generalizing x with
  | nil => simp [pick]
  | cons d ds ih => simp only [List.map_cons, pick, Nat.and_xor_distrib_right, ih]; split <;> simp

theorem pick_zero {ds : List Nat} (h : ∀ d ∈ ds, d = 0) (x : Choice) : pick ds x = 0 := by
  induction ds generalizing x with
  | nil => rfl
  | cons d ds ih => simp [pick, h d (by simp), ih fun k hk => h k (by simp [hk])]

theorem pick_inside {ds : List Nat} {C : Nat} (h : ∀ d ∈ ds, d &&& C = d) (x : Choice) :
    pick ds x &&& C = pick ds x := by
  rw [pick_and, List.map_congr_left (g := id) h, List.map_id]

/-! ## The noise on the part -/

theorem odds_le (den : Nat) (h0 : 0 < den) {ms : List Mech} (h : ∀ m ∈ ms, m.p ≤ den) :
    0 ≤ odds den ms ∧ odds den ms ≤ 1 ∧ odds den ms ≤ ((ms.map (·.p)).sum : Nat) / (den : Rat) := by
  induction ms with
  | nil => simp [odds, Rat.div_def]; decide
  | cons m ms ih =>
    obtain ⟨a, b, c⟩ := ih fun k hk => h k (by simp [hk])
    obtain ⟨r, t⟩ := ratio_unit h0 (h m (by simp))
    simp only [odds, List.map_cons, List.sum_cons, Rat.natCast_add, Rat.div_def, Rat.add_mul] at *
    generalize (m.p : Rat) * (den : Rat)⁻¹ = p at *
    generalize odds den ms = o at *
    have pos {x y : Rat} (hx : 0 ≤ x) (hy : y ≤ 1) : 0 ≤ x * (1 - y) := Rat.mul_nonneg hx (by grind)
    have := pos r b; have := pos a t; have := pos (x := 1 - p) (by grind) b; have := Rat.mul_nonneg r a
    clear ih h pos; grind

theorem Grouped.law {C den : Nat} (h0 : 0 < den) {G : Graph} {ms : List Mech} {ps : List Rat}
    (h : Grouped C den G ms ps) (hp : ∀ m ∈ ms, m.p ≤ den) : Law ps := by
  induction h with
  | nil => simp [Law]
  | cons _ _ ih =>
    intro p hm
    rcases List.mem_cons.1 hm with rfl | hm
    · have := odds_le den h0 fun m hm => hp m (List.mem_append_left _ hm)
      exact ⟨this.1, this.2.1⟩
    · exact ih (fun m hm => hp m (List.mem_append_right _ hm)) p hm

/-- Mechanisms that do the same to the part act on it like one mechanism that occurs with their odds. -/
theorem expect_group (den : Nat) {C δ o : Nat} {grp : List Mech} (h : ∀ m ∈ grp, m.dets &&& C = δ ∧ m.obs = o)
    (ms : List Mech) (f : Nat → Nat → Rat) :
    expect den (grp ++ ms) (fun s l => f (s &&& C) l) =
      (1 - odds den grp) * expect den ms (fun s l => f (s &&& C) l)
        + odds den grp * expect den ms fun s l => f ((s &&& C) ^^^ δ) (l ^^^ o) := by
  induction grp generalizing f with
  | nil => simp only [List.nil_append, odds]; grind
  | cons m grp ih =>
    obtain ⟨hd, ho⟩ := h m (by simp)
    have ih := ih fun k hk => h k (by simp [hk])
    simp only [List.cons_append, expect, Nat.and_xor_distrib_right, hd, ho, odds]
    rw [ih f, ih fun s l => f (s ^^^ δ) (l ^^^ o)]
    simp only [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]
    clear ih h; grind

/-- What the noise does to the part is a product law on its edges. -/
theorem Grouped.expect {C den : Nat} {G : Graph} {ms : List Mech} {ps : List Rat} (h : Grouped C den G ms ps)
    (f : Nat → Nat → Rat) :
    expect den ms (fun s l => f (s &&& C) l) = Ex ps fun y => f (G.syndrome y) (G.observables y) := by
  induction h generalizing f with
  | nil h =>
    have := expect_group den h [] f
    simp only [List.append_nil, LerProof.expect, Nat.zero_and, Nat.xor_zero] at this
    rw [this]; show _ = f 0 0; clear this h; grind
  | @cons g G grp ms ps h _ ih =>
    rw [expect_group den h, ih, ih fun s l => f (s ^^^ g.dets) (l ^^^ g.obs)]
    simp only [Ex, Graph.syndrome, Graph.observables, DecoderProof.cons, Bool.false_eq_true, if_false, if_true,
      Nat.zero_xor, Nat.xor_comm]

/-! ## The decoder on the part -/

open DecoderProof.Graph in
/-- A choice on two graphs is a choice on the first and one on the second. -/
theorem _root_.DecoderProof.Graph.split (G₁ G₂ : Graph) (x : Choice) : ∃ x₂,
    Graph.syndrome (G₁ ++ G₂) x = G₁.syndrome x ^^^ G₂.syndrome x₂ ∧
    Graph.observables (G₁ ++ G₂) x = G₁.observables x ^^^ G₂.observables x₂ ∧
    Graph.weight (G₁ ++ G₂) x = G₁.weight x + G₂.weight x₂ := by
  induction G₁ generalizing x with
  | nil => exact ⟨x, by simp [syndrome, observables, weight]⟩
  | cons g G ih =>
    obtain ⟨x₂, a, b, c⟩ := ih fun i => x (i + 1)
    exact ⟨x₂, by simp [syndrome, observables, weight, a, b, c, Nat.xor_assoc, Nat.add_assoc]⟩

open DecoderProof.Graph in
/-- Choices on two graphs make a choice on both. -/
theorem _root_.DecoderProof.Graph.glue (G₁ G₂ : Graph) (y x₂ : Choice) : ∃ z,
    Graph.syndrome (G₁ ++ G₂) z = G₁.syndrome y ^^^ G₂.syndrome x₂ ∧
    Graph.observables (G₁ ++ G₂) z = G₁.observables y ^^^ G₂.observables x₂ ∧
    Graph.weight (G₁ ++ G₂) z = G₁.weight y + G₂.weight x₂ := by
  induction G₁ generalizing y with
  | nil => exact ⟨x₂, by simp [syndrome, observables, weight]⟩
  | cons g G ih =>
    obtain ⟨z, a, b, c⟩ := ih fun i => y (i + 1)
    refine ⟨cons (y 0) z, ?_⟩
    simp only [List.cons_append, syndrome, observables, weight, cons, a, b, c, Nat.xor_assoc, Nat.add_assoc]
    exact ⟨rfl, rfl, rfl⟩

/-- A light explanation on the whole graph is as light on the part. -/
theorem Best.part {C : Nat} {G₁ G₂ : Graph} (h : Splits C G₁ G₂) {κ s : Nat} {x : Choice}
    (hx : Graph.Best (G₁ ++ G₂) s x κ) :
    Graph.Best G₁ (s &&& C) x κ ∧ Graph.observables (G₁ ++ G₂) x = G₁.observables x := by
  obtain ⟨hs, hmin⟩ := hx
  obtain ⟨x₂, ds, os, ws⟩ := Graph.split G₁ G₂ x
  have h₁ : G₁.syndrome x &&& C = G₁.syndrome x := by
    rw [Graph.syndrome_eq]; exact pick_inside (by simpa using h.inside) x
  have h₂ : G₂.syndrome x₂ &&& C = 0 := by
    rw [Graph.syndrome_eq, pick_and]; exact pick_zero (by simpa using fun g hg => (h.outside g hg).1) x₂
  have h₃ : G₂.observables x₂ = 0 := by
    rw [Graph.observables_eq]; exact pick_zero (by simpa using fun g hg => (h.outside g hg).2) x₂
  have hs₁ : G₁.syndrome x = s &&& C := by rw [← hs, ds, Nat.and_xor_distrib_right, h₁, h₂, Nat.xor_zero]
  refine ⟨⟨hs₁, fun y hy => ?_⟩, by rw [os, h₃, Nat.xor_zero]⟩
  obtain ⟨z, hz, _, wz⟩ := Graph.glue G₁ G₂ y x₂
  have := hmin z (by rw [hz, hy, ← hs₁, ← ds, hs])
  omega

open DecoderProof.Graph in
/-- A syndrome that has an explanation has a lightest one. -/
theorem _root_.DecoderProof.Graph.exists_best (G : Graph) {s : Nat} (h : Reaches G s) : ∃ x, G.Best s x := by
  obtain ⟨x, hx⟩ := h
  induction h : G.weight x using Nat.strongRecOn generalizing x with
  | ind n ih =>
    by_cases lighter : ∃ y, G.syndrome y = s ∧ G.weight y < G.weight x
    · obtain ⟨y, hy, lt⟩ := lighter
      exact ih _ (h ▸ lt) y hy rfl
    · exact ⟨x, hx, fun y hy => Nat.le_of_not_lt fun lt => lighter ⟨y, hy, lt⟩⟩

/-- A light explanation on the part extends to one on the whole graph. -/
theorem Best.whole {C : Nat} {G₁ G₂ : Graph} (h : Splits C G₁ G₂) {κ s : Nat} (hs : Reaches (G₁ ++ G₂) s) {y : Choice}
    (hy : Graph.Best G₁ (s &&& C) y κ) :
    ∃ z, Graph.Best (G₁ ++ G₂) s z κ ∧ Graph.observables (G₁ ++ G₂) z = G₁.observables y := by
  -- every explanation of `s` splits into one of `s &&& C` and one of the rest
  have parts (u : Choice) (hu : Graph.syndrome (G₁ ++ G₂) u = s) : ∃ u₂, G₁.syndrome u = s &&& C ∧
      G₂.syndrome u₂ = s ^^^ s &&& C ∧ Graph.weight (G₁ ++ G₂) u = G₁.weight u + G₂.weight u₂ := by
    obtain ⟨u₂, ds, _, ws⟩ := Graph.split G₁ G₂ u
    have h₁ : G₁.syndrome u &&& C = G₁.syndrome u := by
      rw [Graph.syndrome_eq]; exact pick_inside (by simpa using h.inside) u
    have h₂ : G₂.syndrome u₂ &&& C = 0 := by
      rw [Graph.syndrome_eq, pick_and]; exact pick_zero (by simpa using fun g hg => (h.outside g hg).1) u₂
    have hs₁ : G₁.syndrome u = s &&& C := by rw [← hu, ds, Nat.and_xor_distrib_right, h₁, h₂, Nat.xor_zero]
    exact ⟨u₂, hs₁, by rw [← hs₁, ← hu, ds, Nat.xor_comm (G₁.syndrome u), Nat.xor_assoc, Nat.xor_self, Nat.xor_zero], ws⟩
  obtain ⟨x, hx⟩ := hs
  obtain ⟨x₂, _, hx₂, _⟩ := parts x hx
  obtain ⟨v, hv, lightest⟩ := G₂.exists_best ⟨x₂, hx₂⟩
  obtain ⟨z, ds, os, ws⟩ := Graph.glue G₁ G₂ y v
  have none : G₂.observables v = 0 := by
    rw [Graph.observables_eq]; exact pick_zero (by simpa using fun g hg => (h.outside g hg).2) v
  refine ⟨z, ⟨by rw [ds, hy.1, hv, Nat.xor_comm, Nat.xor_assoc, Nat.xor_self, Nat.xor_zero], fun u hu => ?_⟩,
    by rw [os, none, Nat.xor_zero]⟩
  obtain ⟨u₂, hu₁, hu₂, wu⟩ := parts u hu
  have := hy.2 u hu₁
  have := lightest u₂ hu₂
  omega

/-- **Projection.**  Whatever the noise does elsewhere, a decoder within the contract fails only where the part is
ambiguous. -/
theorem project {M : Dem} (hM : M.Proper) {C : Nat} {G₁ G₂ : Graph} (hS : Splits C G₁ G₂) {ps : List Rat}
    (hG : Grouped C M.den G₁ M.mechs ps) (hR : ∀ e, Reaches (G₁ ++ G₂) (M.syndrome e)) (κ : Nat) :
    Pr M.probs (fun e => ∃ D, MinWeight (G₁ ++ G₂) D κ ∧ M.Fails D e)
      ≤ Pr ps fun y => Ambiguous G₁ κ (G₁.syndrome y) (G₁.observables y) := by
  have := hG.expect fun s l => ind (Ambiguous G₁ κ s l)
  rw [expect_eq] at this
  rw [Pr, Pr, ← this]
  refine Pr_mono hM.law (B := fun e => Ambiguous G₁ κ (M.syndrome e &&& C) (M.observables e)) ?_
  rintro e ⟨D, hD, hF⟩
  obtain ⟨x, hx, ho⟩ := hD _ (hR e)
  obtain ⟨hb, hp⟩ := Best.part hS hx
  exact ⟨x, hb, fun h => hF (by rw [← ho, hp, h])⟩

/-! ## Every syndrome of the model can be explained -/

/-- Grow the set `R` of detectors that can be flipped one at a time.  The hint for each edge is `0` to skip it, or
`d + 1` if it adds the detector `d` to a set that contains its other detectors. -/
def spread : Graph → List Nat → Nat → Option Nat
  | _, [], R => some R
  | [], _ :: _, _ => none
  | g :: G, f :: l, R =>
    let new := Nat.shiftLeft 1 (Nat.pred f)
    let others := Nat.xor g.dets new
    cond (Nat.beq f 0) (spread G l R)
      (cond (g.dets.testBit (Nat.pred f) && Nat.beq (Nat.land others R) others) (spread G l (Nat.lor R new)) none)

theorem Reaches.xor {G : Graph} {s t : Nat} : Reaches G s → Reaches G t → Reaches G (s ^^^ t)
  | ⟨x, hx⟩, ⟨y, hy⟩ => ⟨fun i => x i ^^ y i, by rw [← hx, ← hy]; simp only [Graph.syndrome_eq, pick_xor]⟩

theorem Reaches.edge {G : Graph} {g : Edge} (h : g ∈ G) : Reaches G g.dets := by
  induction G with
  | nil => simp at h
  | cons k G ih =>
    rcases List.mem_cons.1 h with rfl | h
    · exact ⟨cons true quiet, by simp [Graph.syndrome_eq, pick_cons, pick_quiet]⟩
    · obtain ⟨x, hx⟩ := ih h
      exact ⟨cons false x, by simpa [Graph.syndrome_eq, pick_cons] using hx⟩

/-- One step of `spread`: an edge adds its detector `d` to a set that contains its other detectors. -/
private theorem Reaches.grow {G : Graph} {g : Edge} (hg : g ∈ G) {R d : Nat} (hR : ∀ s, s &&& R = s → Reaches G s)
    (hd : g.dets.testBit d = true) (ho : (g.dets ^^^ 1 <<< d) &&& R = g.dets ^^^ 1 <<< d) (s : Nat)
    (hs : s &&& (R ||| 1 <<< d) = s) : Reaches G s := by
  have bit (i : Nat) := congrArg (Nat.testBit · i) hs
  have bit' (i : Nat) := congrArg (Nat.testBit · i) ho
  simp only [Nat.testBit_and, Nat.testBit_or, Nat.testBit_xor, Nat.one_shiftLeft, Nat.testBit_two_pow] at bit bit'
  cases h : s.testBit d
  · refine hR s (Nat.eq_of_testBit_eq fun i => ?_)
    have := bit i
    by_cases hi : d = i <;> simp_all
  · have := hR (s ^^^ g.dets) (Nat.eq_of_testBit_eq fun i => by
      have := bit i; have := bit' i
      by_cases hi : d = i <;> cases hs : s.testBit i <;> cases hg : g.dets.testBit i <;> simp_all)
    simpa [Nat.xor_assoc] using this.xor (Reaches.edge hg)

/-- Invariant of `spread`: the edges `K` still to be read belong to `G`, and `G` explains every subset of `R₀`. -/
private theorem spread_reaches {G K : Graph} (hK : ∀ g ∈ K, g ∈ G) {l : List Nat} {R₀ R : Nat}
    (h₀ : ∀ s, s &&& R₀ = s → Reaches G s) (h : spread K l R₀ = some R) : ∀ s, s &&& R = s → Reaches G s := by
  induction K generalizing l R₀ with
  | nil => cases l <;> cases h; exact h₀
  | cons g K ih =>
    rw [List.forall_mem_cons] at hK
    cases l with
    | nil => cases h; exact h₀
    | cons f l =>
      simp only [spread, Bool.cond_eq_ite] at h
      split at h
      · exact ih hK.2 h₀ h
      · split at h
        · rename_i hc
          rw [Bool.and_eq_true] at hc
          exact ih hK.2 (Reaches.grow hK.1 h₀ hc.1 (Nat.eq_of_beq_eq_true hc.2)) h
        · cases h

theorem spread_sound {G : Graph} {l : List Nat} {R : Nat} (h : spread G l 0 = some R) :
    ∀ s, s &&& R = s → Reaches G s := by
  refine spread_reaches (fun _ hg => hg) (fun s hs => ⟨quiet, ?_⟩) h
  rw [Graph.syndrome_eq, pick_quiet, ← hs, Nat.and_zero]

theorem syndrome_within {M : Dem} {R : Nat} (h : ∀ m ∈ M.mechs, m.dets &&& R = m.dets) (e : Choice) :
    M.syndrome e &&& R = M.syndrome e := pick_inside (by simpa using h) e

/-! ## Names for the detectors of the part -/

/-- The mask of a node: one bit for a detector, nothing for the boundary. -/
def spot (N : Net) (det : Nat → Nat) (a : Nat) : Nat := if a < N.n then 1 <<< det a else 0

/-- `N` is the graph `G` with node `a < n` standing for detector `det a`.  The gauge moves the observable to the near
side: `gauge a` tells whether the observable is counted once more for detector `a`. -/
structure Names (G : Graph) (N : Net) (det : Nat → Nat) (gauge : Nat → Bool) : Prop where
  count : N.m = G.length
  inj : ∀ a < N.n, ∀ b < N.n, det a = det b → a = b
  weight : ∀ i (h : i < G.length), N.w i = G[i].w
  dets : ∀ i (h : i < G.length), G[i].dets = spot N det (N.u i) ^^^ spot N det (N.v i)
  obs : ∀ i (h : i < G.length), G[i].obs =
    if N.inc i N.near ^^ ((decide (N.u i < N.n) && gauge (N.u i)) ^^ (decide (N.v i < N.n) && gauge (N.v i)))
    then 1 else 0

private theorem par_head (m : Nat) (f : Nat → Bool) : par (m + 1) f = (f 0 ^^ par m fun i => f (i + 1)) := by
  induction m with
  | zero => simp [par]
  | succ m ih => rw [par, ih, par, Bool.xor_left_comm]

private theorem tot_head (m : Nat) (f : Nat → Nat) : tot (m + 1) f = f 0 + tot m fun i => f (i + 1) := by
  induction m with
  | zero => simp [tot]
  | succ m ih => rw [tot, ih, tot, Nat.add_left_comm]

private theorem par_mix (m : Nat) (f g : Nat → Bool) (c : Bool) :
    par m (fun i => f i ^^ (c && g i)) = (par m f ^^ (c && par m g)) := by
  induction m with
  | zero => simp [par]
  | succ m ih => simp only [par, ih, Bool.and_xor_distrib_left, Bool.xor_assoc, Bool.xor_left_comm]

/-- Each bit of a pick is a parity. -/
theorem testBit_pick {α : Type} {f : α → Nat} {l : List α} {x : Choice} {k : Nat} {c : Nat → Bool}
    (h : ∀ i (hi : i < l.length), (x i && (f l[i]).testBit k) = c i) :
    (pick (l.map f) x).testBit k = par l.length c := by
  induction l generalizing x c with
  | nil => simp [pick, par]
  | cons a l ih =>
    have := ih (x := fun i => x (i + 1)) (c := fun i => c (i + 1)) fun i hi => h (i + 1) (by simpa using hi)
    rw [List.map_cons, pick, Nat.testBit_xor, this, List.length_cons, par_head, ← h 0 (by simp)]
    cases x 0 <;> simp

open DecoderProof.Graph in
theorem _root_.DecoderProof.Graph.weight_eq {G : Graph} {x : Choice} {c : Nat → Nat}
    (h : ∀ i (hi : i < G.length), (if x i then G[i].w else 0) = c i) : G.weight x = tot G.length c := by
  induction G generalizing x c with
  | nil => rfl
  | cons g G ih =>
    have := ih (x := fun i => x (i + 1)) (c := fun i => c (i + 1)) fun i hi => h (i + 1) (by simpa using hi)
    rw [weight, this, List.length_cons, tot_head, ← h 0 (by simp)]; rfl

/-- The parities at the detectors determine how often, modulo two, the chosen edges end in a set `φ` of detectors. -/
private theorem Net.ends {N : Net} {x y : Choice} (h : ∀ a < N.n, N.odd x a = N.odd y a) {n : Nat} (hn : n ≤ N.n)
    {φ : Nat → Bool} (hφ : ∀ a, n ≤ a → φ a = false) :
    (par N.m fun i => x i && (φ (N.u i) ^^ φ (N.v i))) = par N.m fun i => y i && (φ (N.u i) ^^ φ (N.v i)) := by
  induction n generalizing φ with
  | zero => simp [hφ]
  | succ n ih =>
    have split (a : Nat) : φ a = (put φ n false a ^^ (φ n && a == n)) := by
      by_cases ha : a = n <;> simp [put, ha, Bool.beq_eq_decide_eq]
    have term (z : Choice) (i : Nat) : (z i && (φ (N.u i) ^^ φ (N.v i))) =
        ((z i && (put φ n false (N.u i) ^^ put φ n false (N.v i))) ^^ (φ n && (z i && N.inc i n))) := by
      rw [split (N.u i), split (N.v i), inc]
      simp only [Bool.and_xor_distrib_left, Bool.xor_assoc, Bool.xor_left_comm, Bool.and_left_comm]
    have low := ih (by omega) (φ := put φ n false) fun a ha => by
      by_cases h : a = n
      · simp [put, h]
      · simpa [put, h] using hφ a (by omega)
    have last := h n hn
    simp only [odd] at last
    simp only [term, par_mix, low, last]

theorem ambiguous_bad {G : Graph} {N : Net} {det : Nat → Nat} {gauge : Nat → Bool} (h : Names G N det gauge)
    {κ : Nat} (y : Choice) (hy : Ambiguous G κ (G.syndrome y) (G.observables y)) : N.Bad κ y := by
  obtain ⟨x, ⟨hs, hmin⟩, ho⟩ := hy
  have wt (z : Choice) : G.weight z = N.wt z := by
    rw [Net.wt, h.count]; exact Graph.weight_eq fun i hi => by rw [h.weight i hi]
  have odd (z : Choice) {a : Nat} (ha : a < N.n) : (G.syndrome z).testBit (det a) = N.odd z a := by
    have (b : Nat) : (spot N det b).testBit (det a) = (b == a) := by
      rw [Bool.eq_iff_iff]
      by_cases hb : b < N.n
      · simpa [spot, hb, Nat.one_shiftLeft, Nat.testBit_two_pow] using ⟨h.inj b hb a ha, congrArg det⟩
      · simp [spot, hb]; omega
    rw [Graph.syndrome_eq, Net.odd, h.count]
    exact testBit_pick fun i hi => by rw [h.dets i hi, Nat.testBit_xor, this, this, Net.inc]
  have agree : ∀ a < N.n, N.odd x a = N.odd y a := fun a ha => by rw [← odd x ha, ← odd y ha, hs]
  refine ⟨x, fun z hz => ?_, agree, fun near => ho (Nat.eq_of_testBit_eq fun k => ?_)⟩
  · refine wt x ▸ wt z ▸ hmin z (Eq.trans (Nat.eq_of_testBit_eq fun k => ?_) hs)
    have bits (z : Choice) : (G.syndrome z).testBit k
        = par N.m fun i => z i && ((spot N det (N.u i)).testBit k ^^ (spot N det (N.v i)).testBit k) := by
      rw [Graph.syndrome_eq, h.count]; exact testBit_pick fun i hi => by rw [h.dets i hi, Nat.testBit_xor]
    rw [bits, bits]
    exact Net.ends hz (Nat.le_refl _) (φ := fun a => (spot N det a).testBit k) fun a ha => by
      simp [spot, Nat.not_lt.2 ha]
  · let φ (a : Nat) : Bool := (1).testBit k && (decide (a < N.n) && gauge a)
    have bits (z : Choice) : (G.observables z).testBit k =
        ((par N.m fun i => z i && (φ (N.u i) ^^ φ (N.v i))) ^^ ((1).testBit k && N.odd z N.near)) := by
      rw [Graph.observables_eq, Net.odd, ← par_mix, h.count]
      refine testBit_pick fun i hi => ?_
      rw [h.obs i hi, Bool.and_left_comm, ← Bool.and_xor_distrib_left]
      cases N.inc i N.near <;> cases hu : decide (N.u i < N.n) && gauge (N.u i) <;>
        cases hv : decide (N.v i < N.n) && gauge (N.v i) <;> simp [φ, hu, hv]
    rw [bits, bits, near, Net.ends agree (Nat.le_refl _) fun a ha => by simp [φ, Nat.not_lt.2 ha]]

end LerProof
