import LerProof.LocalSound
/-!
# How many faults a failure needs, with local tables

These checks establish the thresholds of `LerProof.LocalOrder`: every chain names at least `t` faults.  A threshold is a lane,
and a chain with a slack below it needs more than `k` further faults.  There is one item for each `k < t`.  Again the kernel
looks at one node at a time, but now it compares the lanes of all neighbours at once.  The lanes are shifted by `G`, because a
threshold can lie below all slacks of the search.
-/
namespace LerProof
open DecoderProof

/-- Thresholds for one number of faults, with a lane for each node. -/
structure Level where
  /-- After a run that ended at the node, or a gap that was cut there. -/
  after : Nat
  /-- Before a run that begins at the node. -/
  before : Nat
  /-- At most each of the two, unless that one is above every slack that can occur at the node. -/
  least : Nat

namespace LocalTables
variable (C : LocalTables)

section
variable (near far b : C.Ref) (arms : List C.Arm) (caps : Nat) (levels : List Level)

/-- The largest threshold. -/
def ceiling : Nat := Nat.add C.B (Nat.mul 2 C.G)

/-- `least` does not exceed the other thresholds that matter.  Lane `a` of `caps` is above every slack at `a`. -/
def levelOk (L : Level) : Bool :=
  let top := Nat.mul (ceiling C) C.ones
  fitsOk C.kd (Nat.add C.n 2) C.Hd L.after top && fitsOk C.kd (Nat.add C.n 2) C.Hd L.before top
    && fitsOk C.kd (Nat.add C.n 2) C.Hd L.least top
    && le C L.least (Nat.add L.after (Nat.mul (ceiling C) (cmp C caps L.after)))
    && le C L.least (Nat.add L.before (Nat.mul (ceiling C) (Nat.add (cmp C caps L.before) (one C far))))

/-- Checks that concern all nodes together.  The search begins below the last threshold. -/
noncomputable def levelsOk : Bool :=
  every (levelOk C far caps) levels && fitsOk C.kd (Nat.add C.n 2) C.Hd caps (Nat.mul (Nat.add C.B C.G) C.ones)
    && Nat.blt (Nat.mul 4 (Nat.add (ceiling C) (count levels))) (Nat.pow 2 (Nat.sub C.kd 1))
    && List.rec true (fun L _ _ => Nat.blt (Nat.add C.z C.G) (at' C L.after near)) levels

/-- One in the lanes of the detectors and of the far side that `b` sees, except `b` itself. -/
def around : Nat := drop C (drop C (cmp C C.ones b.s.col) near) b

/-- One in the lanes where a gap from `b` can end. -/
noncomputable def landing : Nat :=
  let D := drop C (around C near b) far
  cond (Nat.beq b.a near.a) (Nat.add D (one C near)) D

/-- The least number of faults that lead from `b` to other nodes. -/
noncomputable def hopsOk : Bool :=
  fitsOk C.kd (Nat.add C.n 2) C.Hd b.s.hop (Nat.mul (count levels) C.ones) && Nat.beq (at' C b.s.hop b) 0
    && every (fun A => Nat.beq b.a far.a || Nat.beq A.to.a near.a || le C b.s.hop (Nat.add A.to.s.hop C.ones)) arms

/-- A gap does not lift the slack over a threshold, and the search does not stop below one. -/
noncomputable def gapsOk (L : Level) : Bool :=
  let v := at' C L.after b
  Nat.ble v (Nat.add b.s.stop C.G)
    && (Nat.beq b.a far.a || le C (Nat.mul v (landing C near far b)) (Nat.add b.s.gap L.least))

/-- A run with `r` or more faults does not lift the slack over the threshold for the faults that remain. -/
noncomputable def runsOk (v : Nat) (l : List Level) : Nat → Bool :=
  List.rec (fun _ => true) (fun L _ ih r =>
    le C (Nat.add (Nat.mul v (Nat.land (cmp C b.s.hop (Nat.mul r C.ones)) (around C near b))) b.s.gain)
      (Nat.add L.least (Nat.mul C.G C.ones)) && ih (Nat.succ r)) l

/-- The checks at node `b` for all numbers of faults. -/
noncomputable def countOk : Bool :=
  hopsOk C near far b arms levels && Nat.beq (at' C caps b) (Nat.succ (Nat.add (capAt C b) C.G))
    && List.rec true (fun L rest ih => gapsOk C near far b L
      && (Nat.beq b.a far.a || runsOk C near b (Nat.add (at' C L.before b) C.G) rest 1) && ih) levels

end

/-- Node `b` has passed the checks. -/
inductive Numbered (near far : C.Ref) (caps : Nat) (levels : List Level) : Nat → Prop
  | mk (b : C.Ref) (arms : List C.Arm) (inner rim : List C.Ref) (site : siteOk C near far b arms inner rim = true)
      (h : countOk C near far b arms caps levels = true) : Numbered near far caps levels b.a

/-- All nodes have passed the checks. -/
structure Counted (near far : C.Ref) (caps : Nat) (levels : List Level) : Prop where
  sites : C.Sites near far
  sizes : levelsOk C near far caps levels = true
  node : ∀ b ≤ C.n + 1, C.Numbered near far caps levels b

/-! ## Soundness -/

variable {C} {near far : C.Ref} {caps : Nat} {levels : List Level}

/-- The thresholds for `k` faults.  The list begins with the largest number. -/
def pick : List Level → Nat → Level
  | [], _ => ⟨0, 0, 0⟩
  | L :: l, k => if k = l.length then L else pick l k

private theorem pick_mem : ∀ {l : List Level} {k : Nat}, k < l.length → pick l k ∈ l
  | [], _, h => by simp at h
  | L :: l, k, h => by
    rw [pick]; split
    · exact List.mem_cons_self
    · exact List.mem_cons_of_mem _ (pick_mem (by simp at h; omega))

/-- What `runsOk` says about `r` faults. -/
private def RunOk (C : LocalTables) (near b : C.Ref) (v r : Nat) (L : Level) : Prop :=
  le C (v * (cmp C b.s.hop (r * C.ones) &&& around C near b) + b.s.gain) (L.least + C.G * C.ones) = true

private theorem runs_all {b : C.Ref} {v : Nat} {l : List Level} {r₀ : Nat} (ok : runsOk C near b v l r₀ = true) :
    ∀ r, r₀ ≤ r → r < r₀ + l.length → RunOk C near b v r (pick l (l.length - 1 - (r - r₀))) := by
  induction l generalizing r₀ with
  | nil => intro r h₁ h₂; simp at h₂; omega
  | cons L l ih =>
    have ok : (le C (v * (cmp C b.s.hop (r₀ * C.ones) &&& around C near b) + b.s.gain) (L.least + C.G * C.ones) &&
      runsOk C near b v l (r₀ + 1)) = true := ok
    rw [Bool.and_eq_true] at ok
    intro r h₁ h₂
    rw [List.length_cons] at h₂ ⊢
    rcases Nat.eq_or_lt_of_le h₁ with rfl | h₁
    · rw [Nat.sub_self, pick, if_pos (by omega)]; exact ok.1
    · have := ih ok.2 r h₁ (by omega)
      rw [pick, if_neg (by omega)]
      rwa [show l.length + 1 - 1 - (r - r₀) = l.length - 1 - (r - (r₀ + 1)) by omega]

/-- What the checks at a node say about each number of faults. -/
private theorem levels_all {b : C.Ref} {l : List Level}
    (ok : List.rec (motive := fun _ => Bool) true (fun L rest ih => gapsOk C near far b L
      && (Nat.beq b.a far.a || runsOk C near b (Nat.add (at' C L.before b) C.G) rest 1) && ih) l = true) :
    ∀ k < l.length, gapsOk C near far b (pick l k) = true ∧ (b.a ≠ far.a → ∀ r, 1 ≤ r → r ≤ k →
      RunOk C near b (at' C (pick l k).before b + C.G) r (pick l (k - r))) := by
  induction l with
  | nil => intro k h; simp at h
  | cons L l ih =>
    simp only [Bool.and_eq_true, Bool.or_eq_true, Nat.beq_eq] at ok
    obtain ⟨⟨gaps, runs⟩, rest⟩ := ok
    intro k hk
    rw [List.length_cons] at hk
    by_cases e : k = l.length
    · subst e
      simp only [pick, if_true]
      refine ⟨gaps, fun ne r h₁ h₂ => ?_⟩
      rw [if_neg (by omega)]
      have := runs_all (runs.resolve_left ne) r h₁ (by omega)
      rwa [show l.length - 1 - (r - 1) = l.length - r by omega] at this
    · have := ih rest k (by omega)
      rw [pick, if_neg e]
      refine ⟨this.1, fun ne r h₁ h₂ => ?_⟩
      rw [pick, if_neg (by omega)]
      exact this.2 ne r h₁ h₂

namespace Counted
variable (h : C.Counted near far caps levels)
include h

theorem parts {b : Nat} (hb : b ≤ C.n + 1) : ∃ r arms inner rim, r.a = b ∧ C.Parts near far r arms inner rim ∧
    countOk C near far r arms caps levels = true := by
  obtain ⟨r, arms, inner, rim, ok, ok'⟩ := h.node b hb
  simp only [siteOk, Bool.and_eq_true] at ok
  exact ⟨r, arms, inner, rim, rfl, ⟨ok.1.1.1, ok.1.1.2, ok.1.2, ok.2⟩, ok'⟩

/-- There is room for all sums. -/
theorem room : 4 * (C.B + 2 * C.G + levels.length) < 2 ^ (C.kd - 1) := by
  have ok := h.sizes
  simp only [levelsOk, count_eq, Bool.and_eq_true, Nat.blt_eq] at ok
  exact ok.1.2

theorem caps_le (j : Nat) : lane C.kd caps j ≤ C.B + C.G ∧ (C.n + 2 ≤ j → lane C.kd caps j = 0) := by
  have hs := sizes_sound h.sites.sizes
  have := h.room; have := hs.width
  have ok := h.sizes
  simp only [levelsOk, fitsOk_eq, Bool.and_eq_true] at ok
  exact hs.fits_sound (c := C.B + C.G) (by omega) ok.1.1.2 j

/-- Lanes of the thresholds. -/
theorem level_le {k : Nat} (hk : k < levels.length) (j : Nat) :
    (lane C.kd (pick levels k).after j ≤ C.B + 2 * C.G ∧ (C.n + 2 ≤ j → lane C.kd (pick levels k).after j = 0)) ∧
    (lane C.kd (pick levels k).before j ≤ C.B + 2 * C.G ∧ (C.n + 2 ≤ j → lane C.kd (pick levels k).before j = 0)) ∧
    (lane C.kd (pick levels k).least j ≤ C.B + 2 * C.G ∧ (C.n + 2 ≤ j → lane C.kd (pick levels k).least j = 0)) := by
  have hs := sizes_sound h.sites.sizes
  have := h.room; have := hs.width
  have ok := h.sizes
  simp only [levelsOk, every_eq, Bool.and_eq_true, List.all_eq_true] at ok
  have ok := ok.1.1.1 _ (pick_mem hk)
  simp only [levelOk, fitsOk_eq, Bool.and_eq_true] at ok
  have small : C.B + 2 * C.G < 2 ^ C.kd := by omega
  exact ⟨hs.fits_sound small ok.1.1.1.1 j, hs.fits_sound small ok.1.1.1.2 j, hs.fits_sound small ok.1.1.2 j⟩

/-- A slack above the cap of a node does not occur there. -/
theorem least_le {k : Nat} (hk : k < levels.length) {a : Nat} (ha : a ≤ C.n + 1) :
    (lane C.kd (pick levels k).least a ≤ lane C.kd (pick levels k).after a ∨
      C.z + C.G + C.rules.cap a < lane C.kd (pick levels k).after a) ∧
    (a ≠ C.n → lane C.kd (pick levels k).least a ≤ lane C.kd (pick levels k).before a ∨
      C.z + C.G + C.rules.cap a < lane C.kd (pick levels k).before a) := by
  have hs := sizes_sound h.sites.sizes
  have := h.room; have := hs.width
  have cap : lane C.kd caps a = C.z + C.rules.cap a + C.G + 1 := by
    obtain ⟨r, arms, inner, rim, rfl, -, ok⟩ := h.parts ha
    simp only [countOk, Bool.and_eq_true, Nat.beq_eq, Sizes.at_eq] at ok
    rw [ok.1.2, capAt, ← r.site_eq]; rfl
  have ok := h.sizes
  simp only [levelsOk, every_eq, Bool.and_eq_true, List.all_eq_true] at ok
  have ok := ok.1.1.1 _ (pick_mem hk)
  simp only [levelOk, Bool.and_eq_true] at ok
  obtain ⟨⟨-, after⟩, before⟩ := ok
  have after := hs.le_sound after a (by omega)
  have before := hs.le_sound before a (by omega)
  have le := h.level_le hk
  have top := h.caps_le
  have c₁ := hs.lane_cmp (x := caps) (y := (pick levels k).after) (fun j => by have := (top j).1; omega)
    (fun j hj => (top j).2 hj) (fun j => by have := (le j).1.1; omega)
  have c₂ := hs.lane_cmp (x := caps) (y := (pick levels k).before) (fun j => by have := (top j).1; omega)
    (fun j hj => (top j).2 hj) (fun j => by have := (le j).2.1.1; omega)
  have m₁ (j : Nat) : lane C.kd ((C.B + 2 * C.G) * cmp C caps (pick levels k).after) j =
      (C.B + 2 * C.G) * lane C.kd (cmp C caps (pick levels k).after) j :=
    lane_mul (fun j => by rw [c₁]; split <;> omega) j
  have s₂ (j : Nat) : lane C.kd (cmp C caps (pick levels k).before + one C far) j =
      lane C.kd (cmp C caps (pick levels k).before) j + if j = far.a then 1 else 0 := by
    rw [lane_add fun j => ?_, hs.lane_one]
    rw [c₂, hs.lane_one]; split <;> split <;> omega
  have m₂ (j : Nat) : lane C.kd ((C.B + 2 * C.G) * (cmp C caps (pick levels k).before + one C far)) j =
      (C.B + 2 * C.G) * lane C.kd (cmp C caps (pick levels k).before + one C far) j := by
    refine lane_mul (fun j => ?_) j
    rw [s₂, c₂]; split <;> split <;> omega
  constructor
  · change _ ≤ lane C.kd ((pick levels k).after + (C.B + 2 * C.G) * cmp C caps (pick levels k).after) a at after
    rw [lane_add fun j => ?_, m₁, c₁, cap] at after
    · split at after <;> omega
    · rw [m₁, c₁]; have := (le j).1.1; split <;> omega
  · intro ne
    change _ ≤ lane C.kd ((pick levels k).before + (C.B + 2 * C.G) * (cmp C caps (pick levels k).before + one C far)) a at before
    rw [lane_add fun j => ?_, m₂, s₂, c₂, cap, if_neg (show ¬a = far.a by rw [h.sites.far_eq]; exact ne)] at before
    · split at before <;> omega
    · rw [m₂, s₂, c₂]; have := (le j).2.1.1; split <;> split <;> omega

/-! ### Numbers of faults -/

theorem hop_small {b : Nat} (hb : b ≤ C.n + 1) (j : Nat) :
    lane C.kd (C.site b).hop j ≤ levels.length ∧ (C.n + 2 ≤ j → lane C.kd (C.site b).hop j = 0) := by
  have hs := sizes_sound h.sites.sizes
  have := h.room; have := hs.width
  obtain ⟨r, arms, inner, rim, rfl, -, ok⟩ := h.parts hb
  simp only [countOk, hopsOk, count_eq, fitsOk_eq, Bool.and_eq_true, ← r.site_eq] at ok
  exact hs.fits_sound (by omega) ok.1.1.1.1 j

/-- A way has at least as many links as the table says. -/
theorem hop_le {T : List Dart} {a c : Nat} (hT : C.net.Walk a T c) (ha : a ≤ C.n + 1) (hc : c ≤ C.n + 1) :
    lane C.kd (C.site a).hop c ≤ T.length := by
  have hs := sizes_sound h.sites.sizes
  have := h.room; have := hs.width
  induction T generalizing a with
  | nil =>
    cases hT
    obtain ⟨r, arms, inner, rim, rfl, -, ok⟩ := h.parts ha
    simp only [countOk, hopsOk, Bool.and_eq_true, Nat.beq_eq, Sizes.at_eq, ← r.site_eq] at ok
    rw [ok.1.1.1.2]; exact Nat.le_refl _
  | cons d T ih =>
    obtain ⟨hu, rfl, hw⟩ := hT
    have hb : d.b ≤ C.n + 1 := Nat.le_succ_of_le (hu.end_le (net_ok h.sites))
    have ih := ih hw hb
    obtain ⟨r, arms, inner, rim, hr, site, ok⟩ := h.parts ha
    simp only [countOk, hopsOk, every_eq, Bool.and_eq_true, List.all_eq_true, Bool.or_eq_true, Nat.beq_eq,
      h.sites.near_eq, h.sites.far_eq] at ok
    obtain ⟨A, hA, -, to⟩ := ((arms_sound h.sites site.arms).dart h.sites hu).2 hr.symm
    have far : d.a ≠ C.n := hu.2.2.1
    have near : d.b ≠ C.n + 1 := hu.2.2.2
    have le := (ok.1.1.2 A hA).resolve_left (by rw [hr, to]; exact not_or.2 ⟨far, near⟩)
    have le := hs.le_sound le c (by omega)
    change _ ≤ lane C.kd (A.to.s.hop + C.ones) c at le
    rw [← r.site_eq, ← A.to.site_eq, hr, to, lane_add fun j => ?_, hs.lane_ones, if_pos (by omega)] at le
    · rw [List.length_cons]; omega
    · rw [hs.lane_ones]; have := (h.hop_small hb j).1; split <;> omega

/-! ### The neighbours of a node -/

omit h in
private theorem two_le (hs : C.Sizes) : 2 ≤ 2 ^ (C.kd - 1) :=
  Nat.pow_le_pow_right Nat.zero_lt_two (by have := hs.width; omega : 1 ≤ C.kd - 1)

private theorem lane_around {r : C.Ref} (hr : r.a ≤ C.n + 1) :
    (∀ j, lane C.kd (around C near r) j ≤ 1) ∧
    ∀ j < C.n + 2, j ≠ r.a → j ≠ C.n + 1 → 0 < C.E j r.a → lane C.kd (around C near r) j = 1 := by
  have hs := sizes_sound h.sites.sizes
  have := two_le hs; have := hs.width; have := hs.room
  have col := col_facts h.sites hr
  have ones := hs.lane_cmp (x := C.ones) (y := r.s.col) (fun j => by rw [hs.lane_ones]; split <;> omega)
    (fun j hj => by rw [hs.lane_ones, if_neg (by omega)])
    (fun j => by rw [← r.site_eq]; have : lane C.kd (C.site r.a).col j ≤ C.ρ := col.small j; omega)
  have le₁ (j : Nat) : lane C.kd (cmp C C.ones r.s.col) j ≤ 1 := by rw [ones]; split <;> omega
  have one := hs.lane_drop le₁ near
  have le₂ (j : Nat) : lane C.kd (drop C (cmp C C.ones r.s.col) near) j ≤ 1 := by
    rw [one]; have := le₁ j; split <;> omega
  have two := hs.lane_drop le₂ r
  refine ⟨fun j => ?_, fun j hj ne ne' pos => ?_⟩
  · rw [around, two]; have := le₂ j; split <;> omega
  · rw [around, two, if_neg ne, one, if_neg (by rw [h.sites.near_eq]; exact ne'), ones, hs.lane_ones, if_pos hj,
      if_pos ⟨hj, by rw [← r.site_eq]; exact pos⟩]

private theorem lane_landing {r : C.Ref} (hr : r.a ≤ C.n + 1) :
    (∀ j, lane C.kd (landing C near far r) j ≤ 1) ∧
    (r.a = C.n + 1 → lane C.kd (landing C near far r) (C.n + 1) = 1) ∧
    ∀ j < C.n, j ≠ r.a → 0 < C.E j r.a → lane C.kd (landing C near far r) j = 1 := by
  have hs := sizes_sound h.sites.sizes
  have := two_le hs; have := hs.width
  obtain ⟨small, one⟩ := h.lane_around hr
  have drop := hs.lane_drop small far
  have near_a := h.sites.near_eq
  have far_a := h.sites.far_eq
  have at_near : lane C.kd (around C near r) (C.n + 1) = 0 := by
    have col := col_facts h.sites hr
    have := hs.room
    have ones := hs.lane_cmp (x := C.ones) (y := r.s.col) (fun j => by rw [hs.lane_ones]; split <;> omega)
      (fun j hj => by rw [hs.lane_ones, if_neg (by omega)])
      (fun j => by rw [← r.site_eq]; have : lane C.kd (C.site r.a).col j ≤ C.ρ := col.small j; omega)
    have le₁ (j : Nat) : lane C.kd (cmp C C.ones r.s.col) j ≤ 1 := by rw [ones]; split <;> omega
    have one := hs.lane_drop le₁ near
    have le₂ (j : Nat) : lane C.kd (LocalTables.drop C (cmp C C.ones r.s.col) near) j ≤ 1 := by
      rw [one]; have := le₁ j; split <;> omega
    rw [around, hs.lane_drop le₂ r, one, near_a, if_pos rfl]; split <;> rfl
  have form (j : Nat) : lane C.kd (landing C near far r) j =
      (if j = far.a then 0 else lane C.kd (around C near r) j) + if r.a = near.a ∧ j = near.a then 1 else 0 := by
    simp only [landing, Bool.cond_eq_ite, Nat.beq_eq]
    split
    · rename_i e
      have := lane_add (k := C.kd) (x := LocalTables.drop C (around C near r) far) (y := LocalTables.one C near) (fun j => by
        rw [drop, hs.lane_one]; have := small j; split <;> split <;> omega) j
      rw [drop, hs.lane_one] at this
      simp only [e, true_and]; exact this
    · rename_i e; rw [drop]; simp only [e, false_and, if_false, Nat.add_zero]
  refine ⟨fun j => ?_, fun e => ?_, fun j hj ne pos => ?_⟩
  · rw [form]
    by_cases x : r.a = near.a ∧ j = near.a
    · rw [if_pos x, x.2, near_a, at_near]; split <;> omega
    · rw [if_neg x]; have := small j; split <;> omega
  · rw [form, at_near, if_neg (show ¬C.n + 1 = far.a by omega),
      if_pos (show r.a = near.a ∧ C.n + 1 = near.a from ⟨e.trans near_a.symm, near_a.symm⟩)]
  · rw [form, if_neg (by omega), one j (by omega) ne (by omega) pos, if_neg (by omega)]

/-! ### The thresholds are sound -/

/-- A run of `r` faults leads from `a` to its neighbour `c`. -/
def Reach (C : LocalTables) (r a c : Nat) : Prop :=
  c ≠ a ∧ C.rules.sees a c = true ∧ ∃ T, C.net.Walk a T c ∧ T.length = r

/-- What one run does to the slack. -/
theorem runs_sound {k r a c : Nat} (h₁ : 1 ≤ r) (h₂ : r ≤ k) (hk : k < levels.length) (hr : Reach C r a c) :
    lane C.kd (pick levels k).before a + C.rules.gain a c ≤ lane C.kd (pick levels (k - r)).least c := by
  obtain ⟨ne, sees, T, hT, len⟩ := hr
  obtain ⟨hf, hc, pos⟩ := of_decide_eq_true sees
  have hs := sizes_sound h.sites.sizes
  have := h.room; have := hs.width
  have ha : a ≤ C.n + 1 := by
    cases T with
    | nil => simp at len; omega
    | cons d T => obtain ⟨hu, rfl, -⟩ := hT; exact hu.le (net_ok h.sites)
  have hop := h.hop_le hT ha (by omega)
  have hop_le := h.hop_small ha
  obtain ⟨b, arms, inner, rim, rfl, -, ok⟩ := h.parts ha
  obtain ⟨small, one⟩ := h.lane_around ha
  simp only [countOk, Bool.and_eq_true] at ok
  have ok := (levels_all ok.2 k hk).2 (by rw [h.sites.far_eq]; exact hf) r h₁ h₂
  have ok := hs.le_sound ok c (by omega)
  have gain_le := (col_facts h.sites ha).gain_le
  have before := h.level_le hk
  have least := h.level_le (k := k - r) (by omega)
  have rs := hs.lane_scale (c := r) (by omega)
  have G := hs.lane_scale (c := C.G) (by omega)
  have c₁ := hs.lane_cmp (x := b.s.hop) (y := r * C.ones) (fun j => by rw [← b.site_eq]; have := (hop_le j).1; omega)
    (fun j hj => by rw [← b.site_eq]; exact (hop_le j).2 hj) (fun j => by rw [rs]; split <;> omega)
  have mask (j : Nat) : lane C.kd (cmp C b.s.hop (r * C.ones) &&& around C near b) j ≤ 1 := by
    rw [lane_and]; exact Nat.le_trans Nat.and_le_right (small j)
  have here : lane C.kd (cmp C b.s.hop (r * C.ones) &&& around C near b) c = 1 := by
    rw [lane_and, c₁, rs, if_pos (show c < C.n + 2 by omega), if_pos ⟨by omega, by rw [← b.site_eq]; omega⟩,
      one c (by omega) ne (by omega) (by rw [← symm h.sites ha (by omega)]; exact pos)]; rfl
  have v_le : at' C (pick levels k).before b + C.G ≤ C.B + 3 * C.G := by
    rw [Sizes.at_eq]; have := (before b.a).2.1.1; omega
  have prod := lane_mul (k := C.kd) (c := at' C (pick levels k).before b + C.G)
    (x := cmp C b.s.hop (r * C.ones) &&& around C near b) fun j => by
      have := mask j
      have := Nat.mul_le_mul v_le this
      omega
  have gain_eq (j : Nat) : lane C.kd b.s.gain j = C.rules.gain b.a j := by rw [← b.site_eq]; rfl
  rw [lane_add fun j => ?_, lane_add fun j => ?_, prod, here, G, if_pos (by omega), gain_eq, Sizes.at_eq] at ok
  · omega
  · rw [G]; have := (least j).2.2.1; split <;> omega
  · rw [prod, gain_eq]
    have := Nat.mul_le_mul v_le (mask j)
    have : C.rules.gain b.a j ≤ C.G := gain_le j
    omega

/-- What one gap does to the slack. -/
theorem gaps_sound {k g a : Nat} (hk : k < levels.length) (hg : g ≤ C.n + 1) (hf : g ≠ C.n)
    (ha : a ∈ C.rules.ends C.net g) :
    lane C.kd (pick levels k).after g ≤ C.rules.gap g a + lane C.kd (pick levels k).least a := by
  have hs := sizes_sound h.sites.sizes
  have := h.room; have := hs.width
  obtain ⟨b, arms, inner, rim, rfl, -, ok⟩ := h.parts hg
  obtain ⟨small, own, one⟩ := h.lane_landing hg
  simp only [countOk, Bool.and_eq_true] at ok
  have ok := (levels_all ok.2 k hk).1
  simp only [gapsOk, Bool.and_eq_true, Bool.or_eq_true, Nat.beq_eq] at ok
  have ok := ok.2.resolve_left (by rw [h.sites.far_eq]; exact hf)
  have level := h.level_le hk
  have col := col_facts h.sites hg
  have gap_le (j : Nat) : lane C.kd (C.site b.a).gap j ≤ C.ρ := Nat.le_trans (col.gap_le j) (Nat.div_le_self ..)
  have room := hs.room
  have prod := lane_mul (k := C.kd) (c := at' C (pick levels k).after b) (x := landing C near far b) fun j => by
    rw [Sizes.at_eq]
    have := Nat.mul_le_mul (level b.a).1.1 (small j)
    omega
  have at_lane (ha : a < C.n + 2) (here : lane C.kd (landing C near far b) a = 1) : lane C.kd (pick levels k).after b.a ≤
      C.rules.gap b.a a + lane C.kd (pick levels k).least a := by
    have le := hs.le_sound ok a ha
    change lane C.kd (at' C (pick levels k).after b * landing C near far b) a ≤ lane C.kd (b.s.gap + (pick levels k).least) a at le
    rw [prod, here, Nat.mul_one, Sizes.at_eq, lane_add fun j => ?_] at le
    · rw [← b.site_eq] at le; exact le
    · rw [← b.site_eq]; have := gap_le j; have := (level j).2.2.1; omega
  rcases List.mem_append.1 ha with ha | ha
  · split at ha
    · rename_i near
      obtain rfl : a = C.n + 1 := List.mem_singleton.1 ha
      exact at_lane (by omega) (own near)
    · simp at ha
  · simp only [List.mem_filter, List.mem_range, Bool.and_eq_true, bne_iff_ne] at ha
    obtain ⟨ha, ne, sees⟩ := ha
    have ha : a < C.n := ha
    exact at_lane (by omega) (one a ha ne (by
      rw [← symm h.sites hg (by omega)]; exact (of_decide_eq_true sees).2.2))

private theorem ends_facts {g a : Nat} (ha : a ∈ C.rules.ends C.net g) : g ≤ C.n + 1 ∧ g ≠ C.n ∧ a ≤ C.n + 1 ∧ a ≠ C.n := by
  rcases List.mem_append.1 ha with ha | ha
  · split at ha
    · rename_i near
      have near : g = C.n + 1 := near
      obtain rfl : a = C.n + 1 := List.mem_singleton.1 ha
      omega
    · simp at ha
  · simp only [List.mem_filter, List.mem_range, Bool.and_eq_true, bne_iff_ne] at ha
    obtain ⟨ha, -, sees⟩ := ha
    have ha : a < C.n := ha
    refine ⟨Nat.le_of_not_lt fun big => ?_, (of_decide_eq_true sees).1, by omega, by omega⟩
    have := (col_facts h.sites (b := a) (by omega)).high g (by omega)
    have := (of_decide_eq_true sees).2.2
    omega

theorem counts : C.rules.Counts C.net (C.z + C.G) levels.length (fun g k => lane C.kd (pick levels k).after g)
    (fun a k => lane C.kd (pick levels k).before a) (Reach C) where

  first _ a d hd ne sees := ⟨ne, sees, [⟨d.1, a, d.2⟩], ⟨Net.mem_darts.1 hd, rfl, rfl⟩, rfl⟩
  next r a c _ _ hr d hd ne sees := by
    obtain ⟨-, -, T, hT, rfl⟩ := hr
    exact ⟨ne, sees, T ++ [⟨d.1, c, d.2⟩], hT.snoc (d := ⟨d.1, c, d.2⟩) (Net.mem_darts.1 hd), by simp⟩
  run r k a c h₁ h₂ hk hr := by
    have := h.runs_sound h₁ h₂ hk hr
    have hc : c ≤ C.n := (of_decide_eq_true hr.2.1).2.1
    rcases (h.least_le (k := k - r) (by omega) (a := c) (by omega)).1 with le | le
    · exact .inl (Nat.le_trans this le)
    · exact .inr le
  run_cut r k a c h₁ h₂ hk hr cut := by
    have := h.runs_sound h₁ h₂ hk hr
    have hc : c ≤ C.n := (of_decide_eq_true hr.2.1).2.1
    have ne : c ≠ C.n := (of_decide_eq_true cut).1
    rcases (h.least_le (k := k - r) (by omega) (a := c) (by omega)).2 ne with le | le
    · exact .inl (Nat.le_trans this le)
    · exact .inr le
  gap g a k ha hk := by
    obtain ⟨hg, hf, ha', ne⟩ := h.ends_facts ha
    have := h.gaps_sound hk hg hf ha
    rcases (h.least_le hk ha').2 ne with le | le
    · exact .inl (by omega)
    · exact .inr le
  gap_cut g a k ha hk _ := by
    obtain ⟨hg, hf, ha', ne⟩ := h.ends_facts ha
    have := h.gaps_sound hk hg hf ha
    rcases (h.least_le hk ha').1 with le | le
    · exact .inl (by omega)
    · exact .inr le
  stop g k hg hk := by
    obtain ⟨b, arms, inner, rim, rfl, -, ok⟩ := h.parts hg
    simp only [countOk, Bool.and_eq_true] at ok
    have ok := (levels_all ok.2 k hk).1
    simp only [gapsOk, Bool.and_eq_true, Nat.ble_eq, Sizes.at_eq, ← b.site_eq] at ok
    have last : C.rules.last b.a = (C.site b.a).stop - (C.z : Int) := rfl
    have le : _ ≤ (C.site b.a).stop + C.G := ok.1
    rw [last]; omega

/-- Every chain names at least as many faults as there are items. -/
theorem order {n : Nat} {F : List Nat} (hF : F ∈ C.rules.found C.net n (.free C.net.near 0)) : levels.length ≤ F.length := by
  refine h.counts.order (net_ok h.sites) (fun pos => ?_) hF
  have ok := h.sizes
  simp only [levelsOk, Bool.and_eq_true] at ok
  cases levels with
  | nil => simp at pos
  | cons L l =>
    have start : C.z + C.G < at' C L.after near := Nat.le_of_ble_eq_true ok.2
    rw [Sizes.at_eq, h.sites.near_eq] at start
    change C.z + C.G < lane C.kd (pick (L :: l) ((L :: l).length - 1)).after (C.n + 1)
    rw [pick, if_pos (by simp)]; exact start

/-- **Local tables, for weaker noise.**  If all fault probabilities are at most `r` times the prices, the bound falls by the
factor `r ^ t`. -/
theorem power {r : Rat} (h₀ : 0 ≤ r) (h₁ : r ≤ 1) {den : Nat} {cs : List Channel} (hc : Exclusive den cs)
    (hq : ∀ i, (LerProof.load i cs : Rat) / den ≤ r * C.base.price i) :
    flipped den (fun y => ind (C.net.Bad C.base.shape.κ y)) cs quiet ≤ r ^ levels.length * C.bound near :=
  bound_eq h.sites ▸ (costs h.sites).power (net_ok h.sites) (rules_fit h.sites) h.order h₀ h₁ hc hq

end Counted

end LocalTables
end LerProof
