import DecoderProof.Rows
/-!
# Why a row is lightest

`held h f x` is the height that `x` has in common with its partner under `f`.  A matching that leaves no blossom twice has the greatest sum of
these (`held_most`), and if a matching has the greatest sum, it leaves no blossom twice (`once_of_most`).  Nothing else is needed about
blossoms: no list of them, and no count of their nodes.
-/
namespace DecoderProof.Rows
variable {k : Nat}

/-! ## Sums over all nodes -/

def total (φ : Fin k → Int) : Int := ((List.finRange k).map φ).sum

private theorem sum_add (φ ψ : Fin k → Int) (l : List (Fin k)) : (l.map fun x => φ x + ψ x).sum = (l.map φ).sum + (l.map ψ).sum := by
  induction l with
  | nil => rfl
  | cons a l ih => simp only [List.map_cons, List.sum_cons, ih]; omega

theorem total_add (φ ψ : Fin k → Int) : total (fun x => φ x + ψ x) = total φ + total ψ := sum_add φ ψ _

theorem total_mul (a : Int) (φ : Fin k → Int) : total (fun x => a * φ x) = a * total φ := by
  unfold total
  induction List.finRange k with
  | nil => simp
  | cons b l ih => simp only [List.map_cons, List.sum_cons, ih, Int.mul_add]

theorem total_congr {φ ψ : Fin k → Int} (h : ∀ x, φ x = ψ x) : total φ = total ψ := by rw [funext h]

theorem total_sub (φ ψ : Fin k → Int) : total (fun x => φ x - ψ x) = total φ - total ψ := by
  have : total (fun x => (φ x - ψ x) + ψ x) = total φ := total_congr fun x => by omega
  rw [total_add] at this; omega

theorem total_le {φ ψ : Fin k → Int} (h : ∀ x, φ x ≤ ψ x) : total φ ≤ total ψ := by
  unfold total
  induction List.finRange k with
  | nil => exact Int.le_refl _
  | cons a l ih => have := h a; simp only [List.map_cons, List.sum_cons]; omega

theorem total_zero : total (fun _ : Fin k => 0) = 0 := by
  unfold total
  induction List.finRange k with
  | nil => rfl
  | cons a l ih => simp only [List.map_cons, List.sum_cons, ih]; rfl

theorem total_nonneg {φ : Fin k → Int} (h : ∀ x, 0 ≤ φ x) : 0 ≤ total φ := total_zero (k := k) ▸ total_le h

/-- One node, and the others. -/
theorem total_one (a : Fin k) (φ : Fin k → Int) : total φ = φ a + total fun x => if x = a then 0 else φ x := by
  have split (l : List (Fin k)) (nd : l.Nodup) : (l.map φ).sum = (if a ∈ l then φ a else 0) + (l.map fun x => if x = a then 0 else φ x).sum := by
    induction l with
    | nil => simp
    | cons b l ih =>
      have ⟨new, nd⟩ := List.nodup_cons.1 nd
      simp only [List.map_cons, List.sum_cons, ih nd, List.mem_cons]
      by_cases e : a = b
      · subst e; rw [if_neg new, if_pos (.inl rfl)]; simp
      · have : ¬ b = a := fun s => e s.symm
        simp only [e, this, false_or, if_false]; omega
  have := split _ (nodup_finRange k)
  rwa [if_pos (List.mem_finRange a)] at this

/-- If no term is negative and the sum is 0, each term is 0. -/
theorem eq_zero_of_total {φ : Fin k → Int} (h : ∀ x, 0 ≤ φ x) (z : total φ ≤ 0) (a : Fin k) : φ a = 0 := by
  have := total_one a φ
  have := total_nonneg (φ := fun x => if x = a then 0 else φ x) fun x => by
    try dsimp only
    split; exact Int.le_refl _; exact h x
  have := h a; omega

/-- If a function is at most 0 but at four nodes, its sum is at most the sum over these. -/
theorem total_four {φ : Fin k → Int} {a b c d : Fin k} (ab : a ≠ b) (ac : a ≠ c) (ad : a ≠ d) (bc : b ≠ c) (bd : b ≠ d) (cd : c ≠ d)
    (h : ∀ x, x ≠ a → x ≠ b → x ≠ c → x ≠ d → φ x ≤ 0) : total φ ≤ φ a + φ b + φ c + φ d := by
  rw [total_one a, total_one b, total_one c, total_one d]
  have := total_le (φ := fun x => if x = d then 0 else if x = c then 0 else if x = b then 0 else if x = a then 0 else φ x) (ψ := fun _ => 0) fun x => by
    have := h x
    try dsimp only
    split; exact Int.le_refl _
    split; exact Int.le_refl _
    split; exact Int.le_refl _
    split; exact Int.le_refl _
    exact this ‹_› ‹_› ‹_› ‹_›
  rw [total_zero] at this
  simp only [Ne.symm ab, Ne.symm ac, Ne.symm ad, Ne.symm bc, Ne.symm bd, Ne.symm cd, if_false] at this ⊢
  omega

/-- The same for two nodes. -/
theorem total_two {φ : Fin k → Int} {a b : Fin k} (ab : a ≠ b) (h : ∀ x, x ≠ a → x ≠ b → φ x ≤ 0) : total φ ≤ φ a + φ b := by
  rw [total_one a, total_one b]
  have := total_le (φ := fun x => if x = b then 0 else if x = a then 0 else φ x) (ψ := fun _ => 0) fun x => by
    have := h x
    try dsimp only
    split; exact Int.le_refl _
    split; exact Int.le_refl _
    exact this ‹_› ‹_›
  rw [total_zero] at this
  simp only [Ne.symm ab, if_false] at this ⊢
  omega

/-- The same for three nodes. -/
theorem total_three {φ : Fin k → Int} {a b c : Fin k} (ab : a ≠ b) (ac : a ≠ c) (bc : b ≠ c) (h : ∀ x, x ≠ a → x ≠ b → x ≠ c → φ x ≤ 0) :
    total φ ≤ φ a + φ b + φ c := by
  rw [total_one a, total_one b, total_one c]
  have := total_le (φ := fun x => if x = c then 0 else if x = b then 0 else if x = a then 0 else φ x) (ψ := fun _ => 0) fun x => by
    have := h x
    try dsimp only
    split; exact Int.le_refl _
    split; exact Int.le_refl _
    split; exact Int.le_refl _
    exact this ‹_› ‹_› ‹_›
  rw [total_zero] at this
  simp only [Ne.symm ab, Ne.symm ac, Ne.symm bc, if_false] at this ⊢
  omega

/-- Two lists without repeats that have the same elements. -/
private theorem perm_of_nodup : ∀ {l l' : List (Fin k)}, l.Nodup → l'.Nodup → (∀ a, a ∈ l ↔ a ∈ l') → l.Perm l'
  | [], l', _, _, same => by
    have : l' = [] := List.eq_nil_iff_forall_not_mem.2 fun a i => List.not_mem_nil ((same a).2 i)
    rw [this]
  | a :: l, l', nd, nd', same => by
    have ⟨new, nd⟩ := List.nodup_cons.1 nd
    refine (List.Perm.cons a (perm_of_nodup nd (nd'.erase a) fun b => ?_)).trans (List.perm_cons_erase ((same a).1 (List.mem_cons_self ..))).symm
    rw [nd'.mem_erase_iff, ← same b, List.mem_cons]
    exact ⟨fun i => ⟨fun e => new (e ▸ i), .inr i⟩, fun ⟨ne, i⟩ => i.resolve_left ne⟩

/-- A sum over all nodes does not change if each term goes to the partner. -/
theorem total_comp {f : Map k} (ff : ∀ v, f (f v) = v) (φ : Fin k → Int) : total (fun x => φ (f x)) = total φ := by
  have perm : ((List.finRange k).map f).Perm (List.finRange k) := by
    refine perm_of_nodup ?_ (nodup_finRange k) fun a => ⟨fun _ => List.mem_finRange a, fun _ => ?_⟩
    · exact List.Pairwise.map (R := (· ≠ ·)) f (fun a b ne e => ne (by rw [← ff a, e, ff])) (nodup_finRange k)
    · exact List.mem_map.2 ⟨f a, List.mem_finRange _, ff a⟩
  have sum {l l' : List (Fin k)} (p : l.Perm l') : (l.map φ).sum = (l'.map φ).sum := by
    induction p with
    | nil => rfl
    | cons a _ ih => simp only [List.map_cons, List.sum_cons, ih]
    | swap a b l => simp only [List.map_cons, List.sum_cons]; omega
    | trans _ _ h h' => exact h.trans h'
  have := sum perm
  rwa [List.map_map] at this

/-- If both partners have the same number, the sum is even. -/
theorem total_even {f : Map k} (ff : ∀ v, f (f v) = v) {φ : Fin k → Int} (same : ∀ v, φ (f v) = φ v) (none : ∀ v, f v = v → φ v = 0) :
    total φ % 2 = 0 := by
  have all : ∀ (n : Nat) (l : List (Fin k)), l.length = n → l.Nodup → (∀ v ∈ l, f v ∈ l) → (l.map φ).sum % 2 = 0 := by
    intro n
    induction n using Nat.strongRecOn with
    | ind n ih =>
      intro l len nodup closed
      match l, len with
      | [], _ => rfl
      | x :: t, len =>
        have ⟨new, nd⟩ := List.nodup_cons.1 nodup
        simp only [List.length_cons] at len
        by_cases e : f x = x
        · have := ih t.length (by omega) t rfl nd fun v i => by
            rcases List.mem_cons.1 (closed v (.tail _ i)) with q | m
            · have : v = x := by rw [← ff v, q, e]
              exact absurd (this ▸ i) new
            · exact m
          rw [List.map_cons, List.sum_cons, none x e]; omega
        · have m : f x ∈ t := (List.mem_cons.1 (closed x (.head _))).resolve_left e
          have l2 := List.length_erase_of_mem m
          have pos := List.length_pos_of_mem m
          have := ih (n - 2) (by omega) (t.erase (f x)) (by omega) (nd.erase _) fun v i => by
            have i := (nd.mem_erase_iff).1 i
            refine (nd.mem_erase_iff).2 ⟨fun e => ?_, ?_⟩
            · have : v = x := by rw [← ff v, e, ff]
              exact new (this ▸ i.2)
            · rcases List.mem_cons.1 (closed v (.tail _ i.2)) with e | m
              · exact absurd (by rw [← e, ff]) i.1
              · exact m
          have split : ∀ {l : List (Fin k)}, f x ∈ l → (l.map φ).sum = φ (f x) + ((l.erase (f x)).map φ).sum := fun {l} m => by
            induction l with
            | nil => cases m
            | cons b l ih =>
              by_cases q : b = f x
              · subst q; rw [List.erase_cons_head]; rfl
              · rw [List.erase_cons_tail (by simpa using q), List.map_cons, List.sum_cons, List.map_cons, List.sum_cons,
                  ih ((List.mem_cons.1 m).resolve_left fun s => q s.symm)]; omega
          rw [List.map_cons, List.sum_cons, split m, same]; omega
  exact all _ _ rfl (nodup_finRange k) fun v _ => List.mem_finRange _

theorem exists_most [Inhabited (Fin k)] (φ : Fin k → Nat) : ∃ a, ∀ x, φ x ≤ φ a := by
  have most (l : List (Fin k)) : ∃ a, ∀ x ∈ l, φ x ≤ φ a := by
    induction l with
    | nil => exact ⟨default, fun _ m => nomatch m⟩
    | cons b l ih =>
      obtain ⟨a, h⟩ := ih
      rcases Nat.le_total (φ a) (φ b) with le | le
      · exact ⟨b, fun x m => (List.mem_cons.1 m).elim (fun e => e ▸ Nat.le_refl _) fun m => Nat.le_trans (h x m) le⟩
      · exact ⟨a, fun x m => (List.mem_cons.1 m).elim (fun e => e ▸ le) (h x)⟩
  obtain ⟨a, h⟩ := most (List.finRange k)
  exact ⟨a, fun x => h x (List.mem_finRange x)⟩

/-! ## Heights -/

section
variable {h : Table k} (H : Heights h)
include H

theorem held_partner {f : Map k} (ff : ∀ v, f (f v) = v) (x : Fin k) : held h f (f x) = held h f x := by
  unfold held; rw [ff, H.sym (f x) x]
  by_cases e : f x = x
  · rw [if_pos e, if_pos e.symm]
  · rw [if_neg e, if_neg fun s => e s.symm]

/-- The heights without the nodes `a` and `x`. -/
def without (h : Table k) (a x : Fin k) : Table k := fun u v => if u = v then h u v else if u = a ∨ u = x ∨ v = a ∨ v = x then 0 else h u v

theorem without_heights (a x : Fin k) : Heights (without h a x) := by
  refine ⟨fun u v => ?_, fun v => ?_, fun u v w ne => ?_⟩
  · have := H.sym u v; unfold without; grind
  · unfold without; rw [if_pos rfl]; exact H.own v
  · have := H.ultra u v w ne; unfold without; grind

/-- What a pair of `f` with the greatest height is worth: without it, the others can still have all but its height. -/
theorem held_drop {f : Map k} (ff : ∀ v, f (f v) = v) {a x : Fin k} (ax : a ≠ x) (most : ∀ u v, u ≠ v → h u v ≤ h a x) :
    ∃ f' : Map k, (∀ v, f' (f' v) = v) ∧ total (fun z => (held h f z : Int)) ≤ 2 * h a x + total fun z => (held (without h a x) f' z : Int) := by
  have sub (f' : Map k) (e : total (fun z => (held h f z : Int) - held (without h a x) f' z) ≤ 2 * h a x) :
      total (fun z => (held h f z : Int)) ≤ 2 * h a x + total fun z => (held (without h a x) f' z : Int) := by
    rw [total_sub] at e; omega
  let f' : Map k := fun z => if z = a ∨ z = x then z else if f z = a then (if f x = x then z else f x) else if f z = x then (if f a = a then z else f a)
    else f z
  have val (z : Fin k) : f' z = if z = a ∨ z = x then z else if f z = a then (if f x = x then z else f x) else if f z = x then (if f a = a then z else f a)
    else f z := rfl
  refine ⟨f', fun z => ?_, sub f' ?_⟩
  · have := ff z; have := ff a; have := ff x
    simp only [val]; grind
  · have none (z : Fin k) (za : z ≠ a) (zx : z ≠ x) (fa : f z ≠ a) (fx : f z ≠ x) : (held h f z : Int) - held (without h a x) f' z ≤ 0 := by
      have : f' z = f z := by rw [val, if_neg (by grind), if_neg fa, if_neg fx]
      have : held (without h a x) f' z = held h f z := by unfold held without; rw [this]; grind
      omega
    have le (z : Fin k) : held h f z ≤ h a x := by
      unfold held; split
      · exact Nat.zero_le _
      · exact most _ _ fun s => ‹¬ _› s.symm
    have fa := ff a; have fx := ff x
    by_cases aa : f a = a
    · by_cases xx : f x = x
      · have := total_two ax (φ := fun z => (held h f z : Int) - held (without h a x) f' z) fun z za zx => none z za zx (by grind) (by grind)
        try dsimp only at this
        have := le a; have := le x; omega
      · have := total_two (a := x) (b := f x) (fun s => xx s.symm) (φ := fun z => (held h f z : Int) - held (without h a x) f' z) fun z za zx => by
          by_cases s : z = a
          · subst s; (try dsimp only); rw [held_own aa]; omega
          · exact none z s za (by grind) (by grind)
        try dsimp only at this
        have := le x; have := le (f x); omega
    · by_cases xx : f x = x
      · have := total_two (a := a) (b := f a) (fun s => aa s.symm) (φ := fun z => (held h f z : Int) - held (without h a x) f' z) fun z za zx => by
          by_cases s : z = x
          · subst s; (try dsimp only); rw [held_own xx]; omega
          · exact none z za s (by grind) (by grind)
        try dsimp only at this
        have := le a; have := le (f a); omega
      · by_cases s : f a = x
        · have := total_two ax (φ := fun z => (held h f z : Int) - held (without h a x) f' z) fun z za zx => none z za zx (by grind) (by grind)
          try dsimp only at this
          have := le a; have := le x; omega
        · have bx : f a ≠ x := s
          have yb : f a ≠ f x := fun e => ax (by rw [← fa, e, fx])
          have ay : a ≠ f x := fun e => s (by rw [e, fx])
          have := total_four ax (fun e => aa e.symm) ay (fun e => s e.symm) (fun e => xx e.symm) yb
            (φ := fun z => (held h f z : Int) - held (without h a x) f' z) fun z za zx zb zy => none z za zx (by grind) (by grind)
          have hb : held (without h a x) f' (f a) = h (f a) (f x) := by
            have : f' (f a) = f x := by rw [val, if_neg (by grind), if_pos fa, if_neg xx]
            unfold held without; rw [this]; grind
          have hy : held (without h a x) f' (f x) = h (f a) (f x) := by
            have : f' (f x) = f a := by rw [val, if_neg (by grind), fx, if_neg (Ne.symm ax), if_pos rfl, if_neg aa]
            unfold held without; rw [this, H.sym (f a) (f x)]; grind
          have ha : held h f a = h a (f a) := if_neg aa
          have hx : held h f x = h x (f x) := if_neg xx
          have pa := held_partner H ff a
          have px := held_partner H ff x
          -- the two pairs that `a` and `x` had, against the one that is left
          have u1 := H.ultra (f a) a (f x) yb
          have u2 := H.ultra a x (f x) ay
          have m1 := most a (f a) fun e => aa e.symm
          have m2 := most x (f x) fun e => xx e.symm
          have s1 := H.sym a (f a)
          simp only [hb, hy, pa, px, ha, hx] at this ⊢
          omega

/-- **A matching that leaves no blossom twice has the greatest heights.** -/
theorem held_most {g : Map k} (gg : ∀ v, g (g v) = v) (once : ∀ v w, v ≠ w → h v w ≤ max (held h g v) (held h g w)) {f : Map k}
    (ff : ∀ v, f (f v) = v) : total (fun z => (held h f z : Int)) ≤ total fun z => (held h g z : Int) := by
  obtain ⟨n, le⟩ : ∃ n : Nat, total (fun z => (held h g z : Int)) ≤ n := ⟨_, Int.self_le_toNat _⟩
  induction n using Nat.strongRecOn generalizing h f g with
  | ind n ih =>
    rcases Nat.eq_zero_or_pos k with e | pos
    · subst e; exact Int.le_refl _
    have : Inhabited (Fin k) := ⟨⟨0, pos⟩⟩
    obtain ⟨a, most⟩ := exists_most (held h g)
    by_cases z : held h g a = 0
    · refine total_le fun x => ?_
      have : held h f x = 0 := by
        unfold held; split
        · rfl
        · rename_i ne
          have := once x (f x) fun s => ne s.symm
          have := most x; have := most (f x); omega
      omega
    · have ax : a ≠ g a := fun s => z (held_own s.symm)
      have ha : held h g a = h a (g a) := if_neg fun s => ax s.symm
      have most (u v : Fin k) (ne : u ≠ v) : h u v ≤ h a (g a) := by
        have := once u v ne; have := most u; have := most v; omega
      obtain ⟨f', ff', le'⟩ := held_drop H ff ax most
      let g' : Map k := fun z => if z = a ∨ z = g a then z else g z
      have val (z : Fin k) : g' z = if z = a ∨ z = g a then z else g z := rfl
      have ga := gg a
      have at_ (z : Fin k) : held (without h a (g a)) g' z = if z = a ∨ z = g a then 0 else held h g z := by
        have := gg z
        unfold held without; rw [val]; grind
      have sum : total (fun z => (held h g z : Int)) = 2 * h a (g a) + total fun z => (held (without h a (g a)) g' z : Int) := by
        rw [total_one a, total_one (g a), total_congr (φ := fun z => (held (without h a (g a)) g' z : Int))
          (ψ := fun x => if x = g a then 0 else if x = a then 0 else (held h g x : Int)) fun z => by (try dsimp only); rw [at_]; grind]
        have := held_partner H gg a
        simp only [Ne.symm ax, if_false, this, ha]; omega
      have pos : 0 < h a (g a) := by omega
      have gg' (z : Fin k) : g' (g' z) = z := by have := gg z; simp only [val]; grind
      have := ih (n - 2 * h a (g a)) (by have := total_nonneg (φ := fun z => (held (without h a (g a)) g' z : Int)) fun _ => Int.natCast_nonneg _; omega)
        (without_heights H a (g a)) gg' (fun v w ne => by
          rw [at_, at_]; have := once v w ne; unfold without; grind) ff' (by omega)
      omega

/-- **And only such a matching has them.** -/
theorem once_of_most {f : Map k} (ff : ∀ v, f (f v) = v)
    (most : ∀ g : Map k, (∀ v, g (g v) = v) → total (fun z => (held h g z : Int)) ≤ total fun z => (held h f z : Int)) (x y : Fin k) (xy : x ≠ y) :
    h x y ≤ max (held h f x) (held h f y) := by
  refine Classical.byContradiction fun no => ?_
  have big : held h f x < h x y ∧ held h f y < h x y := by omega
  have fx := ff x; have fy := ff y
  have xfy : f x ≠ y := fun e => by
    have : held h f x = h x y := by unfold held; rw [e, if_neg (Ne.symm xy)]
    omega
  have yfx : f y ≠ x := fun e => xfy (by rw [← e, ff])
  -- `x` gets the partner `y`, and their partners get each other
  let g : Map k := fun z => if z = x then y else if z = y then x else if z = f x then (if f y = y then z else f y) else
    if z = f y then (if f x = x then z else f x) else f z
  have val (z : Fin k) : g z = if z = x then y else if z = y then x else if z = f x then (if f y = y then z else f y) else
    if z = f y then (if f x = x then z else f x) else f z := rfl
  have gg (z : Fin k) : g (g z) = z := by have := ff z; simp only [val]; grind
  have := most g gg
  have gx : held h g x = h x y := by unfold held; rw [val, if_pos rfl, if_neg (Ne.symm xy)]
  have gy : held h g y = h x y := by unfold held; rw [val, if_neg (Ne.symm xy), if_pos rfl, if_neg xy, H.sym]
  have far (z : Fin k) (zx : z ≠ x) (zy : z ≠ y) (zfx : z ≠ f x) (zfy : z ≠ f y) : (held h f z : Int) - held h g z ≤ 0 := by
    have : held h g z = held h f z := held_congr (by rw [val, if_neg zx, if_neg zy, if_neg zfx, if_neg zfy])
    omega
  have sum : total (fun z => (held h f z : Int) - held h g z) ≥ 0 := by rw [total_sub]; omega
  have hx := held_partner H ff x; have hy := held_partner H ff y
  by_cases xx : f x = x
  · by_cases yy : f y = y
    · have := total_two xy (φ := fun z => (held h f z : Int) - held h g z) fun z zx zy => far z zx zy (by rwa [xx]) (by rwa [yy])
      simp only [gx, gy] at this; omega
    · have := total_three xy (c := f y) (fun e => yfx e.symm) (fun e => yy e.symm) (φ := fun z => (held h f z : Int) - held h g z)
        fun z zx zy zfy => far z zx zy (by rwa [xx]) zfy
      have own : held h g (f y) = 0 := held_own (by rw [val, if_neg yfx, if_neg yy, if_neg (by rwa [xx]), if_pos rfl, if_pos xx])
      have zero := held_own (h := h) xx
      simp only [gx, gy, own, hy, zero] at this; omega
  · by_cases yy : f y = y
    · have := total_three xy (c := f x) (fun e => xx e.symm) (fun e => xfy e.symm) (φ := fun z => (held h f z : Int) - held h g z)
        fun z zx zy zfx => far z zx zy zfx (by rwa [yy])
      have own : held h g (f x) = 0 := held_own (by rw [val, if_neg xx, if_neg xfy, if_pos rfl, if_pos yy])
      have zero := held_own (h := h) yy
      simp only [gx, gy, own, hx, zero] at this; omega
    · have fxy : f x ≠ f y := fun e => xy (by rw [← fx, e, fy])
      have := total_four xy (fun e => xx e.symm) (fun e => yfx e.symm) (fun e => xfy e.symm) (fun e => yy e.symm) fxy
        (φ := fun z => (held h f z : Int) - held h g z) fun z zx zy zfx zfy => far z zx zy zfx zfy
      have ofx : held h g (f x) = h (f x) (f y) := by
        unfold held; rw [val, if_neg xx, if_neg xfy, if_pos rfl, if_neg yy, if_neg (Ne.symm fxy)]
      have ofy : held h g (f y) = h (f x) (f y) := by
        unfold held; rw [val, if_neg yfx, if_neg yy, if_neg (Ne.symm fxy), if_pos rfl, if_neg xx, if_neg fxy, H.sym]
      have ax : held h f x = h x (f x) := if_neg xx
      have ay : held h f y = h y (f y) := if_neg yy
      have u1 := H.ultra (f x) x y xfy
      have u2 := H.ultra (f x) y (f y) fxy
      have s1 := H.sym x (f x)
      simp only [gx, gy, ofx, ofy, hx, hy] at this; omega
end

/-! ## What the slacks say -/

/-- Twice the cost of a pair, and twice its common height, are its slack and the numbers of its two nodes. -/
def Balanced (d c h : Table k) (Y : Fin k → Int) : Prop := ∀ u v, u ≠ v → 2 * (d u v : Int) + 2 * h u v = c u v + Y u + Y v

/-- **Tight pairs that leave no blossom twice are a matching of least cost.** -/
theorem lightest {d c h : Table k} {Y : Fin k → Int} (H : Heights h) (B : Balanced d c h Y) {g : Map k} (gg : ∀ v, g (g v) = v) (gm : ∀ v, g v ≠ v)
    (tight : ∀ v, c v (g v) = 0) (once : ∀ v w, v ≠ w → h v w ≤ max (held h g v) (held h g w)) {f : Map k} (ff : ∀ v, f (f v) = v)
    (fm : ∀ v, f v ≠ v) : total (fun v => (d v (g v) : Int)) ≤ total fun v => (d v (f v) : Int) := by
  have most := held_most H gg once ff
  have hg : total (fun v => 2 * (d v (g v) : Int) + 2 * held h g v) = total fun v => Y v + Y (g v) := total_congr fun v => by
    have := B v (g v) fun e => gm v e.symm
    have := tight v
    show _ + 2 * ((if g v = v then 0 else h v (g v) : Nat) : Int) = _
    rw [if_neg (gm v)]; omega
  have hf : total (fun v => Y v + Y (f v)) ≤ total (fun v => 2 * (d v (f v) : Int) + 2 * held h f v) := total_le fun v => by
    have := B v (f v) fun e => fm v e.symm
    show _ ≤ _ + 2 * ((if f v = v then 0 else h v (f v) : Nat) : Int)
    rw [if_neg (fm v)]; omega
  rw [total_add, total_mul, total_mul, total_add, total_comp gg] at hg
  rw [total_add, total_comp ff, total_add, total_mul, total_mul] at hf
  omega

/-- The numbers of all nodes that a row does not leave out, without those that are free. -/
private theorem row_sum {Y : Fin k → Int} {f : Map k} {u : Fin k} {F : Fin k → Prop} (left : ∀ v, f v = v ↔ v = u ∨ F v) (free : ∀ v, F v → Y v = 0) :
    total (fun v => if f v = v then 0 else Y v) = total Y - Y u := by
  rw [total_one u Y]
  have : total (fun v => if f v = v then 0 else Y v) = total fun v => if v = u then 0 else Y v := total_congr fun v => by
    have := left v; have := free v; grind
  omega

/-- **The slack of two outer nodes is even.** -/
theorem outer_even {d c h : Table k} {Y : Fin k → Int} (H : Heights h) (sym : ∀ u v, d u v = d v u) (B : Balanced d c h Y) {F : Fin k → Prop}
    (free : ∀ v, F v → Y v = 0) {f g : Map k} {u r : Fin k} (ne : u ≠ r) (rf : Row c h f fun v => v = u ∨ F v) (rg : Row c h g fun v => v = r ∨ F v) :
    c u r % 2 = 0 := by
  have even {f : Map k} {u : Fin k} (R : Row c h f fun v => v = u ∨ F v) : (total Y - Y u) % 2 = 0 := by
    rw [← row_sum R.left free]
    have e := total_even R.twice (φ := fun v => if f v = v then 0 else (d v (f v) : Int) + h v (f v)) (fun v => by
      have := R.twice v; have := sym v (f v); have := H.sym v (f v)
      by_cases q : f v = v
      · simp [q]
      · have q' : ¬ v = f v := fun e => q e.symm
        simp only [q, R.twice v, q', if_false]; omega) fun v q => if_pos q
    have : total (fun v => 2 * (if f v = v then 0 else (d v (f v) : Int) + h v (f v))) =
        total (fun v => (if f v = v then 0 else Y v) + (fun v => if f v = v then 0 else Y v) (f v)) := total_congr fun v => by
      by_cases q : f v = v
      · simp [q]
      · have q' : ¬ v = f v := fun e => q e.symm
        have := B v (f v) q'; have := R.tight v
        simp only [q, R.twice v, q', if_false]; omega
    rw [total_mul, total_add, total_comp R.twice fun v => if f v = v then 0 else Y v] at this
    omega
  have := even rf; have := even rg; have := B u r ne
  omega

/-- **Nothing that was reached is lost.**  The heights and the numbers of the nodes change, and the row `g` of `r` stays a row.  No number rises by
more than that of `r`.  Then the number of each node that has a row rises by as much, and this row stays a row, too. -/
theorem Row.rises {d c h c' h' : Table k} {Y Y' : Fin k → Int} (H : Heights h) (H' : Heights h') (B : Balanced d c h Y) (B' : Balanced d c' h' Y')
    (diag : ∀ v, c' v v = 0) {F : Fin k → Prop} {f g : Map k} {u r : Fin k} (rf : Row c h f fun v => v = u ∨ F v)
    (rg : Row c h g fun v => v = r ∨ F v) (rg' : Row c' h' g fun v => v = r ∨ F v) (still : ∀ v, F v → Y' v = Y v)
    (up : Y' u - Y u ≤ Y' r - Y r) : Y' u - Y u = Y' r - Y r ∧ Row c' h' f fun v => v = u ∨ F v := by
  have change {f : Map k} {u : Fin k} (R : Row c h f fun v => v = u ∨ F v) :
      2 * (total (fun v => (held h' f v : Int)) - total fun v => (held h f v : Int)) =
        total (fun v => (c' v (f v) : Int)) + 2 * (total (fun v => Y' v - Y v) - (Y' u - Y u)) := by
    rw [← row_sum (Y := fun v => Y' v - Y v) R.left fun v q => by have := still v q; (try dsimp only); omega, ← total_sub, ← total_mul]
    have : total (fun v => 2 * ((held h' f v : Int) - held h f v)) = total (fun v => (c' v (f v) : Int) +
        ((if f v = v then 0 else Y' v - Y v) + (fun v => if f v = v then 0 else Y' v - Y v) (f v))) := total_congr fun v => by
      by_cases q : f v = v
      · have := diag v; simp [q, held_own, this]
      · have q' : ¬ v = f v := fun e => q e.symm
        have := B v (f v) q'; have := B' v (f v) q'; have := R.tight v
        simp only [q, R.twice v, q', held, if_false]; omega
    rw [this, total_add, total_add, total_comp R.twice fun v => if f v = v then 0 else Y' v - Y v]; omega
  have cf := change rf
  have cg := change rg
  have zero : total (fun v => (c' v (g v) : Int)) = 0 := by
    rw [total_congr (ψ := fun _ => 0) fun v => by rw [rg'.tight v]; rfl]; exact total_zero
  have same : total (fun v => (held h f v : Int)) = total fun v => (held h g v : Int) := by
    have := held_most H rg.twice rg.once rf.twice
    have := held_most H rf.twice rf.once rg.twice
    omega
  have most := held_most H' rg'.twice rg'.once rf.twice
  have pos := total_nonneg (φ := fun v => (c' v (f v) : Int)) fun v => Int.natCast_nonneg _
  refine ⟨by omega, rf.twice, rf.left, fun v => ?_, once_of_most H' rf.twice fun e ee => ?_⟩
  · have := eq_zero_of_total (φ := fun v => (c' v (f v) : Int)) (fun v => Int.natCast_nonneg _) (by omega) v
    omega
  · have := held_most H' rg'.twice rg'.once ee; omega

end DecoderProof.Rows
