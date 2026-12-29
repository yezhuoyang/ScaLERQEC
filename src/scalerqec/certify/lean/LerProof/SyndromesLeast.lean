import LerProof.SyndromesTables
/-!
# The exact sum over all syndromes: the lightest weights

`Sub E v w` says that some of the edges `E` flip `v` together and weigh `w`.  `light_sound` says what the table of the kernel means, and
`Edges.best` connects it with the graph of the decoder: a lightest correction weighs what the table says.
-/
namespace LerProof.Syndromes
open DecoderProof

/-- Some of the edges flip `v` together and weigh `w`. -/
inductive Sub : Kind → Nat → Nat → Prop
  | nil : Sub [] 0 0
  | skip {a : Nat × Nat} {E : Kind} {v w : Nat} : Sub E v w → Sub (a :: E) v w
  | take {a : Nat × Nat} {E : Kind} {v w : Nat} : Sub E v w → Sub (a :: E) (v ^^^ a.2) (w + a.1)

theorem Sub.perm {E E' : Kind} (h : E.Perm E') {v w : Nat} (s : Sub E v w) : Sub E' v w := by
  induction h generalizing v w with
  | nil => exact s
  | cons a _ ih => cases s with
    | skip s => exact .skip (ih s)
    | take s => exact .take (ih s)
  | swap a b E => cases s with
    | skip s => cases s with
      | skip s => exact .skip (.skip s)
      | take s => exact .take (.skip s)
    | take s => cases s with
      | skip s => exact .skip (.take s)
      | @take _ _ v w s =>
        rw [show v ^^^ a.2 ^^^ b.2 = v ^^^ b.2 ^^^ a.2 by rw [Nat.xor_assoc, Nat.xor_comm a.2, ← Nat.xor_assoc], Nat.add_right_comm]
        exact .take (.take s)
  | trans _ _ h₁ h₂ => exact h₂ (h₁ s)

section
variable {L : Sizes}

/-- `W` has the lightest weights for the edges `E`. -/
structure Least (L : Sizes) (E : Kind) (n W : Nat) : Prop where
  lt : W < 2 ^ (L.w * 2 ^ n)
  most : ∀ v, lane L.w W v ≤ far
  under : ∀ {v w}, Sub E v w → v < 2 ^ n ∧ lane L.w W v ≤ w
  attained : ∀ {v}, v < 2 ^ n → lane L.w W v < far → Sub E v (lane L.w W v)

theorem Least.perm {E E' : Kind} (h : E.Perm E') {n W : Nat} (l : Least L E n W) : Least L E' n W :=
  ⟨l.lt, l.most, fun s => l.under (s.perm h.symm), fun hv small => (l.attained hv small).perm h⟩

private theorem xor_twice (x d : Nat) : x ^^^ d ^^^ d = x := by rw [Nat.xor_assoc, Nat.xor_self, Nat.xor_zero]

/-- The smaller one of two entries. -/
theorem least_sound {n x y : Nat} {f g : Nat → Nat} (hw : 0 < L.w) (hx : Packs L.w (2 ^ n) x f) (hy : Packs L.w (2 ^ n) y g)
    (lx : ∀ j < 2 ^ n, f j < 2 ^ (L.w - 1)) (ly : ∀ j < 2 ^ n, g j < 2 ^ (L.w - 1)) {k : Nat → Bool} (ok : least L n x y k = true) :
    ∃ z, Packs L.w (2 ^ n) z (fun j => min (f j) (g j)) ∧ k z = true := by
  rw [least, force_true, force_true] at ok
  refine ⟨_, ?_, ok⟩
  have := Packs.least hw hx hy lx ly
  simp only [rep_eq]
  exact this

/-- One more edge. -/
theorem light_step (wide : 43 ≤ L.w) {E : Kind} {a : Nat × Nat} {n m W : Nat} (h : Least L E n W) (hn : n ≤ m) (ha : a.2 < 2 ^ m) (small : a.1 < far)
    {k : Nat → Bool} (ok : (force (Nat.add W (Nat.sub (rep L.w far m) (rep L.w far n))) fun W => turn L m a.2 W fun U =>
      force (Nat.add U (rep L.w a.1 m)) fun U => least L m W U k) = true) : ∃ W', Least L (a :: E) m W' ∧ k W' = true := by
  have hw : 0 < L.w := by omega
  have half : 4 * far ≤ 2 ^ (L.w - 1) := Nat.le_trans (by decide : 4 * far ≤ 2 ^ 42) (Nat.pow_le_pow_right (by decide) (by omega))
  have whole : 2 ^ (L.w - 1) < 2 ^ L.w := Nat.pow_lt_pow_right (by decide) (by omega)
  have grow : 2 ^ n ≤ 2 ^ m := Nat.pow_le_pow_right (by decide) hn
  let T (v : Nat) : Nat := if v < 2 ^ n then lane L.w W v else far
  have T_le (v : Nat) : T v ≤ far := by show (if _ then _ else _) ≤ _; split; exact h.most v; exact Nat.le_refl _
  have hW : Packs L.w (2 ^ m) (W + (rep L.w far m - rep L.w far n)) T := by
    have full : Packs L.w (2 ^ m) (rep L.w far m) fun _ => far := rep_eq .. ▸ Packs.const (by omega)
    have part : Packs L.w (2 ^ m) (rep L.w far n) fun v => if v < 2 ^ n then far else 0 := fun j => by
      rw [rep_eq, Packs.const (by omega) j]
      by_cases hj : j < 2 ^ n
      · rw [if_pos hj, if_pos (by omega)]; exact (if_pos hj).symm
      · rw [if_neg hj]; split
        · exact (if_neg hj).symm
        · rfl
    have rest := full.sub part fun j _ => by split <;> omega
    have old : Packs L.w (2 ^ m) W (lane L.w W) :=
      packs_self (Nat.lt_of_lt_of_le h.lt (Nat.pow_le_pow_right (by decide) (Nat.mul_le_mul_left _ grow)))
    refine (old.add rest fun j _ => ?_).congr fun j _ => ?_
    · have := h.most j; split <;> omega
    · show _ = if _ then _ else _
      split
      · omega
      · next hj => rw [lane_eq_zero h.lt (Nat.le_of_not_lt hj)]; omega
  obtain ⟨U, hU, ok⟩ := turn_sound hw hW ha (force_true.1 ok)
  have one : Packs L.w (2 ^ m) (rep L.w a.1 m) fun _ => a.1 := rep_eq .. ▸ Packs.const (by omega)
  have hU' := hU.add one fun j _ => by have := T_le (j ^^^ a.2); omega
  obtain ⟨W', hW', ok⟩ := least_sound hw hW hU' (fun j _ => by have := T_le j; omega) (fun j _ => by have := T_le (j ^^^ a.2); omega) (k := k)
    (by rw [force_eq] at ok; exact ok)
  refine ⟨W', ⟨lt_of_packs hw hW', fun v => ?_, fun {v w} s => ?_, fun {v} hv less => ?_⟩, ok⟩
  · rw [hW']; split
    · exact Nat.le_trans (Nat.min_le_left _ _) (T_le v)
    · exact Nat.zero_le _
  · cases s with
    | skip s =>
      obtain ⟨hv, le⟩ := h.under s
      refine ⟨by omega, ?_⟩
      rw [hW', if_pos (by omega)]
      refine Nat.le_trans (Nat.min_le_left _ _) ?_
      show (if _ then _ else _) ≤ _
      rwa [if_pos hv]
    | @take _ _ v w s =>
      obtain ⟨hv, le⟩ := h.under s
      have hv' : v ^^^ a.2 < 2 ^ m := Nat.xor_lt_two_pow (by omega) ha
      refine ⟨hv', ?_⟩
      rw [hW', if_pos hv']
      refine Nat.le_trans (Nat.min_le_right _ _) (Nat.add_le_add_right ?_ _)
      rw [xor_twice]
      show (if _ then _ else _) ≤ _
      rwa [if_pos hv]
  · rw [hW', if_pos hv] at less ⊢
    dsimp only at less ⊢
    have attained {u : Nat} (lt : T u < far) : Sub E u (T u) := by
      by_cases hu : u < 2 ^ n
      · have e : T u = lane L.w W u := if_pos hu
        rw [e] at lt ⊢; exact h.attained hu lt
      · have e : T u = far := if_neg hu
        omega
    rcases Nat.le_total (T v) (T (v ^^^ a.2) + a.1) with le | le
    · rw [Nat.min_eq_left le] at less ⊢; exact .skip (attained less)
    · rw [Nat.min_eq_right le] at less ⊢
      have := (attained (u := v ^^^ a.2) (by omega)).take (a := a)
      rwa [xor_twice] at this

/-- **The table of the lightest weights.** -/
theorem light_sound (wide : 43 ≤ L.w) (E : Kind) {E₀ : Kind} {n W : Nat} (h : Least L E₀ n W) {k : Nat → Nat → Bool} (ok : light L E n W k = true) :
    ∃ n' W', Least L (E ++ E₀) n' W' ∧ k n' W' = true := by
  induction E generalizing E₀ n W with
  | nil => exact ⟨n, W, h, ok⟩
  | cons a E ih =>
    change (force (Nat.succ (Nat.log2 a.2)) fun m => if! (Nat.ble n m) then (if! (Nat.blt a.1 far) then (
      force (Nat.add W (Nat.sub (rep L.w far m) (rep L.w far n))) fun W => turn L m a.2 W fun U =>
        force (Nat.add U (rep L.w a.1 m)) fun U => least L m W U fun W => light L E m W k) else false) else false) = true at ok
    obtain ⟨le, ok⟩ := if_true'.1 (force_true.1 ok)
    obtain ⟨small, ok⟩ := if_true'.1 ok
    obtain ⟨W', h', ok⟩ := light_step wide h (Nat.ble_eq ▸ le) Nat.lt_log2_self (Nat.blt_eq ▸ small) ok
    obtain ⟨n', W'', h'', ok⟩ := ih h' ok
    exact ⟨n', W'', h''.perm List.perm_middle, ok⟩

theorem least_start : Least L [] 0 0 where
  lt := Nat.two_pow_pos _
  most v := by simp [lane]
  under s := by cases s; exact ⟨by decide, by simp [lane]⟩
  attained {v} hv _ := by
    obtain rfl : v = 0 := by simpa using hv
    rw [show lane L.w 0 0 = 0 by simp [lane]]; exact .nil
end

/-! ## What is looked at -/

section
variable {sel : List Nat}

theorem look_eq (s l : Nat) : look sel s l = l % 2 + 2 * select sel s := rfl

theorem look_xor (s t l o : Nat) : look sel (s ^^^ t) (l ^^^ o) = look sel s l ^^^ look sel t o := by
  simp only [look_eq, select_xor]
  generalize select sel s = a, select sel t = b
  apply Nat.eq_of_testBit_eq; intro j
  cases j with
  | zero =>
    have low (m c : Nat) : (m % 2 + 2 * c).testBit 0 = m.testBit 0 := by rw [Nat.testBit_zero, Nat.testBit_zero, show (m % 2 + 2 * c) % 2 = m % 2 by omega]
    rw [Nat.testBit_xor, low, low, low, Nat.testBit_xor]
  | succ j =>
    have half (x c : Nat) : (x % 2 + 2 * c) / 2 = c := by omega
    rw [Nat.testBit_xor, Nat.testBit_succ, Nat.testBit_succ, Nat.testBit_succ, half, half, half, Nat.testBit_xor]

theorem look_lt (s l : Nat) : look sel s l < 2 ^ (sel.length + 1) := by
  have := select_lt sel s
  rw [look_eq, Nat.pow_succ]; omega

theorem look_zero : look sel 0 0 = 0 := by rw [look_eq, select_zero]

/-- Two syndromes that differ only in detectors that are looked at. -/
theorem same_of_look {s t l o : Nat} (inside : (s ^^^ t) &&& scope sel = s ^^^ t) (h : look sel s l / 2 = look sel t o / 2) : s = t := by
  simp only [look_eq] at h
  have h : select sel s = select sel t := by omega
  have zero : select sel (s ^^^ t) = select sel 0 := by rw [select_xor, h, Nat.xor_self, select_zero]
  have := select_inj inside (Nat.zero_and _) zero
  rw [← Nat.xor_zero s, ← Nat.xor_self t, ← Nat.xor_assoc, this, Nat.zero_xor]

/-- What a choice of edges flips. -/
noncomputable def glance (sel : List Nat) (G : Graph) (x : Choice) : Nat := look sel (G.syndrome x) (G.observables x)

/-- `E` are the edges of `G` that flip detectors of `sel`.  A choice of edges of `G` has a part in `E`, and this part can be replaced. -/
structure Edges (sel : List Nat) (G : Graph) (E : Kind) : Prop where
  small : ∀ x, G.observables x < 2
  split : ∀ x, ∃ w₁ w₂, Sub E (glance sel G x) w₁ ∧ G.weight x = w₁ + w₂ ∧ ∀ v w, Sub E v w →
    ∃ y, (G.syndrome y ^^^ G.syndrome x) &&& scope sel = G.syndrome y ^^^ G.syndrome x ∧ glance sel G y = v ∧ G.weight y = w + w₂

private theorem cross (a b c d : Nat) : a ^^^ b ^^^ (c ^^^ d) = a ^^^ c ^^^ (b ^^^ d) := by
  rw [Nat.xor_assoc, Nat.xor_assoc, ← Nat.xor_assoc b, Nat.xor_comm b c, Nat.xor_assoc]

private theorem glance_cons (g : Edge) (G : Graph) (x : Choice) :
    glance sel (g :: G) x = (if x 0 then look sel g.dets g.obs else 0) ^^^ glance sel G fun i => x (i + 1) := by
  unfold glance
  rw [Graph.syndrome, Graph.observables, look_xor]
  split <;> first | rfl | rw [look_zero]

/-- **The edges that count.** -/
theorem gather_sound (sel : List Nat) (G : Graph) {k : Kind → Bool} (ok : gather sel (scope sel) G k = true) : ∃ E, Edges sel G E ∧ k E = true := by
  induction G generalizing k with
  | nil =>
    refine ⟨[], ⟨fun _ => show 0 < 2 by decide, fun x => ⟨0, 0, ?_, rfl, fun v w s => ?_⟩⟩, ok⟩
    · show Sub [] (look sel 0 0) 0
      rw [look_zero]; exact .nil
    · cases s; exact ⟨x, by simp [Graph.syndrome], look_zero, rfl⟩
  | cons g G ih =>
    obtain ⟨E, h, ok⟩ := ih ok
    rw [force_true, force_true, sel_rec] at ok
    have shift (b : Bool) (y : Choice) : (fun i => cons b y (i + 1)) = y := rfl
    split at ok
    · next inside =>
      have inside : g.dets &&& scope sel = g.dets := Nat.eq_of_beq_eq_true inside
      obtain ⟨less, ok⟩ := if_true'.1 ok
      have less : g.obs < 2 := Nat.blt_eq ▸ less
      obtain ⟨E', perm, ok⟩ := insert_sound _ _ _ ok
      refine ⟨E', ⟨fun x => ?_, fun x => ?_⟩, ok⟩
      · exact Nat.xor_lt_two_pow (n := 1) (by split; exact less; decide) (h.small _)
      · obtain ⟨w₁, w₂, part, weight, swap⟩ := h.split fun i => x (i + 1)
        refine ⟨w₁ + if x 0 then g.w else 0, w₂, ?_, ?_, fun v w s => ?_⟩
        · refine Sub.perm perm.symm ?_
          rw [glance_cons, Nat.xor_comm]
          cases x 0
          · simp only [Bool.false_eq_true, if_false, Nat.xor_zero, Nat.add_zero]; exact .skip part
          · exact .take part
        · rw [Graph.weight, weight]; omega
        · have s' := s.perm perm
          have go (b : Bool) {v w : Nat} (s : Sub E v w) : ∃ y,
              (Graph.syndrome (g :: G) y ^^^ Graph.syndrome (g :: G) x) &&& scope sel = Graph.syndrome (g :: G) y ^^^ Graph.syndrome (g :: G) x ∧
              glance sel (g :: G) y = (if b then look sel g.dets g.obs else 0) ^^^ v ∧ Graph.weight (g :: G) y = (if b then g.w else 0) + w + w₂ := by
            obtain ⟨y, inner, look, weight⟩ := swap v w s
            refine ⟨cons b y, ?_, ?_, ?_⟩
            · rw [Graph.syndrome, Graph.syndrome, shift, cross, Nat.and_xor_distrib_right, inner]
              congr 1
              rw [Nat.and_xor_distrib_right]
              have (c : Bool) : (if c then g.dets else 0) &&& scope sel = if c then g.dets else 0 := by cases c; exact Nat.zero_and _; exact inside
              rw [this, this]
            · rw [glance_cons, shift, look]; rfl
            · rw [Graph.weight, shift, weight]; show (if b then _ else _) + _ = _; omega
          cases s' with
          | skip s' => have := go false s'; simpa using this
          | take s' => have := go true s'; simpa [Nat.xor_comm, Nat.add_comm, Nat.add_left_comm, Edge.dets, Edge.obs] using this
    · obtain ⟨apart, ok⟩ := if_true'.1 ok
      obtain ⟨zero, ok⟩ := if_true'.1 ok
      have apart : g.dets &&& scope sel = 0 := Nat.eq_of_beq_eq_true apart
      have zero : g.obs = 0 := Nat.eq_of_beq_eq_true zero
      have nothing : look sel g.dets g.obs = 0 := by rw [zero, look_eq, ← select_scope, apart, select_zero]
      have glance_same (x : Choice) : glance sel (g :: G) x = glance sel G fun i => x (i + 1) := by
        rw [glance_cons, nothing]; split <;> exact Nat.zero_xor _
      refine ⟨E, ⟨fun x => ?_, fun x => ?_⟩, ok⟩
      · exact Nat.xor_lt_two_pow (n := 1) (by rw [zero]; split <;> decide) (h.small _)
      · obtain ⟨w₁, w₂, part, weight, swap⟩ := h.split fun i => x (i + 1)
        refine ⟨w₁, w₂ + if x 0 then g.w else 0, by rwa [glance_same], by rw [Graph.weight, weight]; omega, fun v w s => ?_⟩
        obtain ⟨y, inner, look, weight⟩ := swap v w s
        refine ⟨cons (x 0) y, ?_, by rw [glance_same]; exact look, ?_⟩
        · rw [Graph.syndrome, Graph.syndrome, cross]
          show ((if x 0 then g.dets else 0) ^^^ (if x 0 then g.dets else 0) ^^^ _) &&& _ = (if x 0 then g.dets else 0) ^^^ (if x 0 then g.dets else 0) ^^^ _
          rw [Nat.xor_self, Nat.zero_xor]; exact inner
        · rw [Graph.weight, shift, weight]; show (if x 0 then _ else _) + _ = _; omega

/-- A correction that weighs at most `κ` more than a lightest one flips something whose entry is at most `κ` larger than that of the other value of the
observable. -/
theorem Edges.best {L : Sizes} {G : Graph} {E : Kind} {n W κ : Nat} (h : Edges sel G E) (l : Least L E n W) {s : Nat} {x : Choice} (best : G.Best s x κ)
    {u : Nat} (hu : u < 2 ^ n) (same : u / 2 = look sel s (G.observables x) / 2) : lane L.w W (look sel s (G.observables x)) ≤ lane L.w W u + κ := by
  refine Nat.le_of_not_lt fun less => ?_
  obtain ⟨w₁, w₂, part, weight, swap⟩ := h.split x
  have part : Sub E (look sel s (G.observables x)) w₁ := best.1 ▸ part
  obtain ⟨y, inner, look, weight'⟩ := swap _ _ (l.attained hu (Nat.lt_of_le_of_lt (Nat.le_add_right _ κ) (Nat.lt_of_lt_of_le less (l.most _))))
  have syndrome : G.syndrome y = s := by
    refine (same_of_look (l := G.observables y) (o := G.observables x) inner ?_).trans best.1
    show glance sel G y / 2 = _
    rw [look, same, best.1]
  have := best.2 y syndrome
  have := (l.under part).2
  omega
end
end LerProof.Syndromes
