import LerProof.WindowPaths
/-!
# Operations that serve several slots

A noisy operation can have faults for several slots.  `cell j r` lists the outcomes of operation `j` that do what slot `r`
does, and `quiet j` those that flip nothing, no fault among them.  A set of slots is *on* if each of them is served by an
operation that shows an outcome of its cell, and all other operations of the window show a quiet outcome.  For this the
operations of the slots must be different ones, and this is so if no two slots of one path have an operation in common
(`Free`).

* `chance_ge`, `chance_le`: the probability of such a pattern is at least the product of the probabilities of the cells times
  the probability that all operations are quiet, and at most the product of the cells.
* `only`: a draw shows one pattern at most.
* `window`: the floor of a list of groups of runs and gaps, see `WindowPaths`.
-/
namespace LerProof
open DecoderProof
namespace Paths

open Trellis (Arc rsum_one_le)
open Cells (chance meets meets_eq Fits)

/-- Some slots, each with the operation that serves it: all ways. -/
def serve (Γ : List Nat) (cell : Nat → Nat → List Nat) : List Nat → List (List (Nat × Nat))
  | [] => [[]]
  | r :: A => (Γ.filter fun j => !(cell j r).isEmpty).flatMap fun j => (serve Γ cell A).map ((r, j) :: ·)

/-- The cell of each operation. -/
def cellOf (quiet : Nat → List Nat) (cell : Nat → Nat → List Nat) : List (Nat × Nat) → Nat → List Nat
  | [], j => quiet j
  | (r, k) :: i, j => if j = k then cell j r else cellOf quiet cell i j

/-- What the cell of each operation flips. -/
def nameOf (name : Nat → Nat) : List (Nat × Nat) → Nat → Nat
  | [], _ => 0
  | (r, k) :: i, j => if j = k then name r else nameOf name i j

/-- The product of the probabilities of the cells. -/
def cellsP (π : Nat → Nat → Rat) (cell : Nat → Nat → List Nat) : List (Nat × Nat) → Rat
  | [] => 1
  | (r, j) :: i => rsum (cell j r) (π j) * cellsP π cell i

/-- The product of the rates of some slots. -/
def prodOf (x : Nat → Rat) : List Nat → Rat
  | [] => 1
  | r :: A => x r * prodOf x A

/-- The probability that some operation shows an outcome for the slot: at most the sum over the operations. -/
def rateOf (π : Nat → Nat → Rat) (Γ : List Nat) (cell : Nat → Nat → List Nat) (r : Nat) : Rat :=
  rsum Γ fun j => rsum (cell j r) (π j)

/-- No two of the slots have an operation in common. -/
def Free (Γ : List Nat) (cell : Nat → Nat → List Nat) (A : List Nat) : Prop :=
  ∀ r ∈ A, ∀ r' ∈ A, r ≠ r' → ∀ j ∈ Γ, cell j r = [] ∨ cell j r' = []

/-- The cells do what they say: outcomes in `quiet j` flip nothing, and those in `cell j r` flip `name r`. -/
structure Right (S : Draw → Nat) (Γ rs : List Nat) (name : Nat → Nat) (quiet : Nat → List Nat) (cell : Nat → Nat → List Nat) :
    Prop where
  quiet_nodup : ∀ j ∈ Γ, (quiet j).Nodup
  quiet_effect : ∀ j ∈ Γ, ∀ o : Draw, o j ∈ quiet j → S o = S (o.set j 0)
  cell_nodup : ∀ j ∈ Γ, ∀ r ∈ rs, (cell j r).Nodup
  cell_effect : ∀ j ∈ Γ, ∀ r ∈ rs, ∀ o : Draw, o j ∈ cell j r → S o = S (o.set j 0) ^^^ name r
  cell_quiet : ∀ j ∈ Γ, ∀ r ∈ rs, ∀ k ∈ cell j r, k ∉ quiet j
  cell_apart : ∀ j ∈ Γ, ∀ r ∈ rs, ∀ r' ∈ rs, ∀ k ∈ cell j r, k ∈ cell j r' → r = r'

section
variable {Γ : List Nat} {quiet : Nat → List Nat} {cell : Nat → Nat → List Nat} {name : Nat → Nat}

theorem snd_mem {i : List (Nat × Nat)} {x : Nat × Nat} (hx : x ∈ i) : x.2 ∈ i.map (·.2) := List.mem_map_of_mem hx

theorem ne_snd {i : List (Nat × Nat)} {k : Nat} (hk : k ∉ i.map (·.2)) {x : Nat × Nat} (hx : x ∈ i) : x.2 ≠ k :=
  fun e => hk (by rw [← e]; exact snd_mem hx)

theorem mem_serve {A : List Nat} {i : List (Nat × Nat)} (h : i ∈ serve Γ cell A) :
    i.map (·.1) = A ∧ ∀ x ∈ i, x.2 ∈ Γ ∧ cell x.2 x.1 ≠ [] := by
  induction A generalizing i with
  | nil => simp only [serve, List.mem_singleton] at h; subst h; exact ⟨rfl, nofun⟩
  | cons r A ih =>
    simp only [serve, List.mem_flatMap, List.mem_map, List.mem_filter] at h
    obtain ⟨j, ⟨hj, ne⟩, i', hi, rfl⟩ := h
    obtain ⟨e, all⟩ := ih hi
    exact ⟨by rw [List.map_cons, e], List.forall_mem_cons.2 ⟨⟨hj, fun e => by simp [e] at ne⟩, all⟩⟩

/-- The slots are served by different operations. -/
theorem serve_apart {A : List Nat} (nodup : A.Nodup) (free : Free Γ cell A) {i : List (Nat × Nat)} (h : i ∈ serve Γ cell A) :
    (i.map (·.2)).Nodup := by
  obtain ⟨e, all⟩ := mem_serve h
  subst e
  refine List.pairwise_map.2 ((List.pairwise_map.1 nodup).imp_of_mem fun {x y} hx hy ne same => ?_)
  rcases free x.1 (List.mem_map_of_mem hx) y.1 (List.mem_map_of_mem hy) ne x.2 (all x hx).1 with e | e
  · exact (all x hx).2 e
  · exact (all y hy).2 (same ▸ e)

theorem serve_nodup (distinct : Γ.Nodup) (A : List Nat) : (serve Γ cell A).Nodup := by
  induction A with
  | nil => simp [serve]
  | cons r A ih =>
    refine List.pairwise_flatMap.2 ⟨fun j _ => List.pairwise_map.2 (ih.imp fun ne e => ne (List.cons.inj e).2), ?_⟩
    refine (distinct.sublist List.filter_sublist).imp fun {j k} ne x hx y hy e => ne ?_
    obtain ⟨_, _, rfl⟩ := List.mem_map.1 hx
    obtain ⟨_, _, rfl⟩ := List.mem_map.1 hy
    exact (Prod.mk.inj (List.cons.inj e).1).2

/-! ## What a pattern flips -/

theorem nameOf_none {i : List (Nat × Nat)} {j : Nat} (h : j ∉ i.map (·.2)) : nameOf name i j = 0 := by
  induction i with
  | nil => rfl
  | cons x i ih =>
    rw [List.map_cons, List.mem_cons, not_or] at h
    obtain ⟨r, k⟩ := x
    rw [nameOf, if_neg h.1, ih h.2]

private theorem flips_set {f : Nat → Nat} {k v : Nat} (h : f k = 0) {Δ : List Nat} (nodup : Δ.Nodup) :
    Cells.flips (fun j => if j = k then v else f j) Δ = (if k ∈ Δ then v else 0) ^^^ Cells.flips f Δ := by
  induction Δ with
  | nil => simp [Cells.flips]
  | cons j Δ ih =>
    obtain ⟨hj, nodup⟩ := List.nodup_cons.1 nodup
    rw [Cells.flips, Cells.flips, ih nodup]
    by_cases e : j = k
    · subst e; simp [hj, h]
    · have : (k ∈ j :: Δ) ↔ k ∈ Δ := by simp [Ne.symm e]
      simp only [if_neg e, this]
      rw [← Nat.xor_assoc, ← Nat.xor_assoc, Nat.xor_comm (f j)]

theorem flips_serve (distinct : Γ.Nodup) {i : List (Nat × Nat)} (apart : (i.map (·.2)).Nodup) (sub : ∀ x ∈ i, x.2 ∈ Γ) :
    Cells.flips (nameOf name i) Γ = turnOf name (i.map (·.1)) := by
  induction i with
  | nil =>
    show Cells.flips (fun _ => 0) Γ = 0
    clear sub apart distinct
    induction Γ with
    | nil => rfl
    | cons j Γ ih => rw [Cells.flips, ih]; rfl
  | cons x i ih =>
    obtain ⟨r, k⟩ := x
    obtain ⟨hk, apart⟩ := List.nodup_cons.1 apart
    have := flips_set (v := name r) (nameOf_none (name := name) hk) distinct
    rw [if_pos (sub _ List.mem_cons_self), ih apart fun x hx => sub x (List.mem_cons_of_mem _ hx)] at this
    exact this

theorem fits_serve {S : Draw → Nat} {rs : List Nat} (right : Right S Γ rs name quiet cell) {i : List (Nat × Nat)}
    (sub : ∀ x ∈ i, x.1 ∈ rs) : Fits S (cellOf quiet cell i) (nameOf name i) Γ := by
  induction i with
  | nil => exact ⟨right.quiet_nodup, fun j hj o ho => (right.quiet_effect j hj o ho).trans (Nat.xor_zero _).symm⟩
  | cons x i ih =>
    obtain ⟨r, k⟩ := x
    have rest := ih fun x hx => sub x (List.mem_cons_of_mem _ hx)
    have hr := sub _ List.mem_cons_self
    refine ⟨fun j hj => ?_, fun j hj o ho => ?_⟩
    · simp only [cellOf]; split
      · exact right.cell_nodup j hj r hr
      · exact rest.nodup j hj
    · simp only [cellOf] at ho
      simp only [nameOf]
      split at ho
      · next e => rw [if_pos e]; exact right.cell_effect j hj r hr o ho
      · next e => rw [if_neg e]; exact rest.effect j hj o ho

/-! ## Probabilities -/

variable {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat}

theorem cell_le_one (h : Draws E π) {l : List Nat} (nodup : l.Nodup) (j : Nat) : rsum l (π j) ≤ 1 := by
  have := h.mono (F := fun o => rsum l fun k => shows j k o * 1) (G := fun _ => 1) fun o => by
    rw [rsum_congr fun k _ => Rat.mul_one _, shows_sum j o nodup]; exact ind_le_one _
  rw [h.one, h.sum, rsum_congr fun k _ => h.indep j k (fun _ => 1) (Skips.const 1 j), h.one] at this
  rwa [rsum_congr fun k _ => Rat.mul_one _] at this

theorem cell_nonneg (h : Draws E π) (l : List Nat) (j : Nat) : 0 ≤ rsum l (π j) := rsum_nonneg fun k _ => h.prob_nonneg j k

private theorem chance_erase (a : Nat → List Nat) {Δ : List Nat} {k : Nat} (hk : k ∈ Δ) :
    chance π a Δ = rsum (a k) (π k) * chance π a (Δ.erase k) := by
  induction Δ with
  | nil => cases hk
  | cons j Δ ih =>
    by_cases e : j = k
    · subst e; rw [List.erase_cons_head]; rfl
    · rw [List.erase_cons_tail (by simpa using e), chance, chance, ih ((List.mem_cons.1 hk).resolve_left (Ne.symm e))]; grind

private theorem chance_congr {a b : Nat → List Nat} {Δ : List Nat} (h : ∀ j ∈ Δ, a j = b j) : chance π a Δ = chance π b Δ := by
  induction Δ with
  | nil => rfl
  | cons j Δ ih => rw [chance, chance, h j List.mem_cons_self, ih fun i hi => h i (List.mem_cons_of_mem _ hi)]

private theorem chance_step {i : List (Nat × Nat)} {r k : Nat} {Δ : List Nat} (distinct : Δ.Nodup) (hk : k ∈ Δ) :
    chance π (cellOf quiet cell ((r, k) :: i)) Δ = rsum (cell k r) (π k) * chance π (cellOf quiet cell i) (Δ.erase k) := by
  rw [chance_erase _ hk, cellOf, if_pos rfl]
  congr 1
  refine chance_congr fun j hj => ?_
  rw [cellOf, if_neg fun e => (List.Nodup.not_mem_erase distinct) (e ▸ hj)]

theorem cellsP_nonneg (h : Draws E π) (i : List (Nat × Nat)) : 0 ≤ cellsP π cell i := by
  induction i with
  | nil => show (0 : Rat) ≤ 1; decide
  | cons x i ih => exact Rat.mul_nonneg (cell_nonneg h _ _) ih

theorem chance_ge (h : Draws E π) {i : List (Nat × Nat)} {Δ : List Nat} (distinct : Δ.Nodup)
    (quiet_nodup : ∀ j ∈ Δ, (quiet j).Nodup) (apart : (i.map (·.2)).Nodup) (sub : ∀ x ∈ i, x.2 ∈ Δ) :
    chance π quiet Δ * cellsP π cell i ≤ chance π (cellOf quiet cell i) Δ := by
  induction i generalizing Δ with
  | nil => rw [cellsP, Rat.mul_one]; exact Rat.le_refl
  | cons x i ih =>
    obtain ⟨r, k⟩ := x
    obtain ⟨hk, apart⟩ := List.nodup_cons.1 apart
    have here := sub _ List.mem_cons_self
    have rest := ih (distinct.erase k) (fun j hj => quiet_nodup j (List.mem_of_mem_erase hj)) apart fun x hx =>
      (List.mem_erase_of_ne (ne_snd hk hx)).2 (sub x (List.mem_cons_of_mem _ hx))
    rw [chance_step distinct here, cellsP, chance_erase quiet here]
    have one := cell_le_one h (quiet_nodup k here) k
    have m₀ := cell_nonneg h (cell k r) k
    have c₀ : 0 ≤ chance π quiet (Δ.erase k) * cellsP π cell i := Rat.mul_nonneg (Cells.chance_nonneg h _ _) (cellsP_nonneg h i)
    have a := Rat.mul_le_mul_of_nonneg_left rest m₀
    have b := Rat.mul_le_mul_of_nonneg_right one (Rat.mul_nonneg m₀ c₀)
    grind

theorem chance_le (h : Draws E π) {i : List (Nat × Nat)} {Δ : List Nat} (distinct : Δ.Nodup)
    (quiet_nodup : ∀ j ∈ Δ, (quiet j).Nodup) (apart : (i.map (·.2)).Nodup) (sub : ∀ x ∈ i, x.2 ∈ Δ) :
    chance π (cellOf quiet cell i) Δ ≤ cellsP π cell i := by
  induction i generalizing Δ with
  | nil =>
    show chance π quiet Δ ≤ 1
    clear sub apart distinct
    induction Δ with
    | nil => exact Rat.le_refl
    | cons j Δ ih =>
      have rest := ih fun i hi => quiet_nodup i (List.mem_cons_of_mem _ hi)
      have one := cell_le_one h (quiet_nodup j List.mem_cons_self) j
      have := Rat.mul_le_mul_of_nonneg_left rest (cell_nonneg h (quiet j) j)
      rw [chance]; grind
  | cons x i ih =>
    obtain ⟨r, k⟩ := x
    obtain ⟨hk, apart⟩ := List.nodup_cons.1 apart
    have here := sub _ List.mem_cons_self
    have rest := ih (distinct.erase k) (fun j hj => quiet_nodup j (List.mem_of_mem_erase hj)) apart fun x hx =>
      (List.mem_erase_of_ne (ne_snd hk hx)).2 (sub x (List.mem_cons_of_mem _ hx))
    rw [chance_step distinct here, cellsP]
    exact Rat.mul_le_mul_of_nonneg_left rest (cell_nonneg h _ _)

/-- Over all ways to serve the slots, the products add up to the product of the rates. -/
theorem serve_sum (A : List Nat) : rsum (serve Γ cell A) (cellsP π cell) = prodOf (rateOf π Γ cell) A := by
  induction A with
  | nil => simp only [serve, rsum_cons, rsum_nil, cellsP, prodOf]; grind
  | cons r A ih =>
    rw [serve, rsum_flatMap, prodOf, rateOf, ← rsum_mul_right, Trellis.rsum_filter]
    refine rsum_congr fun j _ => ?_
    rw [rsum_map]
    show (if _ then rsum _ (fun i => rsum (cell j r) (π j) * cellsP π cell i) else 0) = _
    rw [rsum_mul, ih]
    split
    · rfl
    · next e =>
      have : cell j r = [] := by simpa using e
      rw [this, rsum_nil, Rat.zero_mul]

/-! ## A draw shows one pattern at most -/

/-- Two lists that grow in the first entries and have the same members are equal. -/
private theorem same_list {i i' : List (Nat × Nat)} (h : (i.map (·.1)).Pairwise (· < ·)) (h' : (i'.map (·.1)).Pairwise (· < ·))
    (same : ∀ x, x ∈ i ↔ x ∈ i') : i = i' := by
  induction i generalizing i' with
  | nil =>
    cases i' with
    | nil => rfl
    | cons y i' => exact absurd ((same y).2 List.mem_cons_self) (by simp)
  | cons x i ih =>
    cases i' with
    | nil => exact absurd ((same x).1 List.mem_cons_self) (by simp)
    | cons y i' =>
      rw [List.map_cons, List.pairwise_cons] at h h'
      have lt {z : Nat × Nat} (hz : z ∈ i) : x.1 < z.1 := h.1 _ (List.mem_map_of_mem hz)
      have lt' {z : Nat × Nat} (hz : z ∈ i') : y.1 < z.1 := h'.1 _ (List.mem_map_of_mem hz)
      have e : x = y := by
        rcases List.mem_cons.1 ((same x).1 List.mem_cons_self) with e | hx
        · exact e
        · rcases List.mem_cons.1 ((same y).2 List.mem_cons_self) with e | hy
          · exact e.symm
          · exact absurd (Nat.lt_trans (lt hy) (lt' hx)) (Nat.lt_irrefl _)
      subst e
      rw [ih h.2 h'.2 fun z => ⟨fun hz => ?_, fun hz => ?_⟩]
      · exact (List.mem_cons.1 ((same z).1 (List.mem_cons_of_mem _ hz))).resolve_left fun e =>
          Nat.lt_irrefl _ (e ▸ lt hz)
      · exact (List.mem_cons.1 ((same z).2 (List.mem_cons_of_mem _ hz))).resolve_left fun e =>
          Nat.lt_irrefl _ (e ▸ lt' hz)

/-- What the operations show tells which slots they serve. -/
theorem shown_mem {S : Draw → Nat} {rs : List Nat} (right : Right S Γ rs name quiet cell) {i : List (Nat × Nat)}
    (apart : (i.map (·.2)).Nodup) (inside : ∀ x ∈ i, x.1 ∈ rs ∧ x.2 ∈ Γ) {o : Draw}
    (meets : ∀ j ∈ Γ, o j ∈ cellOf quiet cell i j) (x : Nat × Nat) :
    x ∈ i ↔ x.1 ∈ rs ∧ x.2 ∈ Γ ∧ o x.2 ∈ cell x.2 x.1 := by
  have here {i : List (Nat × Nat)} (apart : (i.map (·.2)).Nodup) {x : Nat × Nat} (hx : x ∈ i) :
      cellOf quiet cell i x.2 = cell x.2 x.1 := by
    induction i with
    | nil => cases hx
    | cons y i ih =>
      obtain ⟨hy, apart⟩ := List.nodup_cons.1 apart
      rcases List.mem_cons.1 hx with e | hx
      · subst e; exact if_pos rfl
      · exact (if_neg (ne_snd hy hx)).trans (ih apart hx)
  have cases_ (i : List (Nat × Nat)) (j : Nat) : cellOf quiet cell i j = quiet j ∨ ∃ r, (r, j) ∈ i ∧ cellOf quiet cell i j = cell j r := by
    induction i with
    | nil => exact .inl rfl
    | cons y i ih =>
      obtain ⟨r, k⟩ := y
      by_cases e : j = k
      · subst e; exact .inr ⟨r, List.mem_cons_self, if_pos rfl⟩
      · have : cellOf quiet cell ((r, k) :: i) j = cellOf quiet cell i j := if_neg e
        rw [this]
        rcases ih with h | ⟨r', h, e'⟩
        · exact .inl h
        · exact .inr ⟨r', List.mem_cons_of_mem _ h, e'⟩
  constructor
  · intro hx
    exact ⟨(inside x hx).1, (inside x hx).2, here apart hx ▸ meets x.2 (inside x hx).2⟩
  · rintro ⟨hr, hj, ho⟩
    have shown := meets x.2 hj
    rcases cases_ i x.2 with e | ⟨r', hx, e⟩
    · exact absurd (e ▸ shown) (right.cell_quiet x.2 hj x.1 hr _ ho)
    · have : x.1 = r' := right.cell_apart x.2 hj x.1 hr r' (inside _ hx).1 _ ho (e ▸ shown)
      have : x = (r', x.2) := by rw [← this]
      rw [this]; exact hx

/-- **A draw shows one pattern at most.** -/
theorem only {S : Draw → Nat} {rs : List Nat} (right : Right S Γ rs name quiet cell) {i i' : List (Nat × Nat)}
    (apart : (i.map (·.2)).Nodup) (apart' : (i'.map (·.2)).Nodup) (inside : ∀ x ∈ i, x.1 ∈ rs ∧ x.2 ∈ Γ)
    (inside' : ∀ x ∈ i', x.1 ∈ rs ∧ x.2 ∈ Γ) (grow : (i.map (·.1)).Pairwise (· < ·)) (grow' : (i'.map (·.1)).Pairwise (· < ·))
    {o : Draw} (m : ∀ j ∈ Γ, o j ∈ cellOf quiet cell i j) (m' : ∀ j ∈ Γ, o j ∈ cellOf quiet cell i' j) : i = i' :=
  same_list grow grow' fun x => (shown_mem right apart inside m x).trans (shown_mem right apart' inside' m' x).symm

/-! ## The groups -/

variable {ls : List (List Arc)} {fin : Nat}

/-- The product over the runs, or over the gaps, of the sums over the paths through them. -/
def tot (x : Nat → Rat) (b : Bool) : List Block → List (List Arc) → Nat → Rat
  | [], _, _ => 1
  | (m, t, v) :: g, ls, u => (if m = b then rsum (paths (ls.take t) u v) (prodOf x) else 1) * tot x b g (ls.drop t) v

theorem prodOf_append (x : Nat → Rat) (A B : List Nat) : prodOf x (A ++ B) = prodOf x A * prodOf x B := by
  induction A with
  | nil => exact (Rat.one_mul _).symm
  | cons r A ih => rw [List.cons_append, prodOf, prodOf, ih, Rat.mul_assoc]

/-- The sets that fill the runs have the product of the sums over the paths. -/
theorem pick_sum (x : Nat → Rat) (b : Bool) (g : List Block) (ls : List (List Arc)) (u : Nat) :
    rsum (pick b g ls u) (prodOf x) = tot x b g ls u := by
  induction g generalizing ls u with
  | nil => simp only [pick, tot, rsum_cons, rsum_nil, prodOf]; grind
  | cons B g ih =>
    obtain ⟨m, t, v⟩ := B
    simp only [pick, tot]
    split
    · rw [rsum_flatMap, ← rsum_mul_right]
      refine rsum_congr fun p _ => ?_
      rw [rsum_map, rsum_congr fun A _ => prodOf_append x p A, rsum_mul, ih]
    · rw [ih, Rat.one_mul]

theorem paths_join {t u v w : Nat} {p q : List Nat} (hp : p ∈ paths (ls.take t) u v) (hq : q ∈ paths (ls.drop t) v w) :
    p ++ q ∈ paths ls u w := by
  induction ls generalizing t u p with
  | nil =>
    simp only [List.take_nil, List.drop_nil, paths] at hp hq ⊢
    split at hp <;> split at hq <;> simp_all
  | cons A ls ih =>
    cases t with
    | zero =>
      simp only [List.take_zero, paths] at hp
      split at hp
      · next e => simp only [List.mem_singleton] at hp; subst hp; subst e; exact hq
      · cases hp
    | succ t =>
      rw [List.take_succ_cons] at hp
      obtain ⟨a, ha, e, p', hp', rfl⟩ := mem_paths_cons.1 hp
      exact mem_paths_cons.2 ⟨a, ha, e, _, ih hp' hq, rfl⟩

/-- If the gaps of a group can be filled too, a set for its runs is on one path. -/
theorem pick_join {b m : Bool} {g : List Block} {u : Nat} (good : Good fin m g ls u) {A B : List Nat} (hA : A ∈ pick b g ls u)
    (hB : B ∈ pick (!b) g ls u) : ∃ p ∈ paths ls u fin, ∀ r ∈ A, r ∈ p := by
  induction g generalizing ls u m A B with
  | nil =>
    simp only [pick, List.mem_singleton] at hA; subst hA
    obtain ⟨rfl, rfl⟩ := good
    exact ⟨[], by simp [paths], nofun⟩
  | cons C g ih =>
    obtain ⟨m', t, v⟩ := C
    obtain ⟨_, _, _, rest⟩ := good
    by_cases e : m' = b
    · subst e
      obtain ⟨p, hp, A', hA', rfl⟩ := mem_pick_same.1 hA
      have hB : B ∈ pick (!m') ((!!m', t, v) :: g) ls u := by rw [Bool.not_not]; exact hB
      rw [pick_other] at hB
      obtain ⟨q, hq, sub⟩ := ih rest hA' hB
      refine ⟨_, paths_join hp hq, fun r hr => ?_⟩
      rcases List.mem_append.1 hr with h | h
      · exact List.mem_append_left _ h
      · exact List.mem_append_right _ (sub r h)
    · obtain rfl := kind_ne e
      rw [pick_other] at hA
      obtain ⟨p, hp, B', hB', rfl⟩ := mem_pick_same.1 hB
      obtain ⟨q, hq, sub⟩ := ih rest hA hB'
      exact ⟨_, paths_join hp hq, fun r hr => List.mem_append_right _ (sub r hr)⟩

/-- The patterns for the runs, or for the gaps, of a group. -/
def patterns (Γ : List Nat) (cell : Nat → Nat → List Nat) (ls : List (List Arc)) (start : Nat) (b : Bool) (g : List Block) :
    List (List (Nat × Nat)) := (pick b g ls start).flatMap (serve Γ cell)

/-- **The floor of some groups of runs and gaps.**  The groups `𝓖` are different and have `c` layers in runs, where `c` is not
half of the layers, and all of them can be filled.  Then any numbers `φ g` that are at most the product of the path sums of
the runs of `g`, and at most the product of those of its gaps, both times the probability that all operations are quiet,
add up to a floor of the window. -/
theorem window (h : Draws E π) {S : Draw → Nat} {Bad : Nat → Prop} (pair : ∀ v, 1 ≤ ind (Bad v) + ind (Bad (v ^^^ 1)))
    (distinct : Γ.Nodup) (inc : Inc ls) (right : Right S Γ (slots ls) name quiet cell) {pot : Nat → Nat} {start : Nat}
    (arcs : ∀ A ∈ ls, ∀ a ∈ A, name a.slot = pot a.tail ^^^ pot a.head) (ends : pot start ^^^ pot fin = 1)
    (free : ∀ p ∈ paths ls start fin, Free Γ cell p) {𝓖 : List (List Block)} (groups : 𝓖.Nodup) {c : Nat}
    (half : 2 * c ≠ ls.length)
    (good : ∀ g ∈ 𝓖, (∃ m, Good fin m g ls start) ∧ size true g = c ∧ ∀ b, pick b g ls start ≠ [])
    {φ : List Block → Rat} (low : ∀ g ∈ 𝓖, ∀ b, φ g ≤ chance π quiet Γ * tot (rateOf π Γ cell) b g ls start) {W : Rat}
    (most : (rsum 𝓖 fun g => tot (rateOf π Γ cell) true g ls start + tot (rateOf π Γ cell) false g ls start) ≤ W) :
    ∃ L, Floor E (fun o => Bad (S o)) Γ L (rsum 𝓖 φ) W := by
  let P := patterns Γ cell ls start
  -- the facts about one pattern
  have facts {g : List Block} (hg : g ∈ 𝓖) {b : Bool} {i : List (Nat × Nat)} (hi : i ∈ P b g) :
      i.map (·.1) ∈ pick b g ls start ∧ (i.map (·.1)).Pairwise (· < ·) ∧ (i.map (·.2)).Nodup ∧
        ∀ x ∈ i, x.1 ∈ slots ls ∧ x.2 ∈ Γ := by
    obtain ⟨A, hA, hi⟩ := List.mem_flatMap.1 hi
    obtain ⟨e, all⟩ := mem_serve hi
    subst e
    have sub := pick_sub hA
    have grow := inc.sublist sub
    obtain ⟨⟨m, gd⟩, _, full⟩ := good g hg
    obtain ⟨B, hB⟩ := List.exists_mem_of_ne_nil _ (full (!b))
    obtain ⟨p, hp, inside⟩ := pick_join gd hA hB
    refine ⟨hA, grow, serve_apart (grow.imp Nat.ne_of_lt) (fun r hr r' hr' => free p hp r (inside r hr) r' (inside r' hr')) hi,
      fun x hx => ⟨sub.subset (List.mem_map_of_mem hx), (all x hx).1⟩⟩
  have fits {g : List Block} (hg : g ∈ 𝓖) {b : Bool} {i : List (Nat × Nat)} (hi : i ∈ P b g) :
      Fits S (cellOf quiet cell i) (nameOf name i) Γ := fits_serve right fun x hx => ((facts hg hi).2.2.2 x hx).1
  have turns {g : List Block} (hg : g ∈ 𝓖) {b : Bool} {i : List (Nat × Nat)} (hi : i ∈ P b g) :
      Cells.flips (nameOf name i) Γ = turn pot b g start := by
    rw [flips_serve distinct (facts hg hi).2.2.1 fun x hx => ((facts hg hi).2.2.2 x hx).2]
    exact pick_turn arcs (facts hg hi).1
  -- a pattern tells its group and its kind
  have known {g g' : List Block} (hg : g ∈ 𝓖) (hg' : g' ∈ 𝓖) {b b' : Bool} {i : List (Nat × Nat)} (hi : i ∈ P b g)
      (hi' : i ∈ P b' g') : b = b' ∧ g = g' := by
    obtain ⟨⟨m, gd⟩, cg, _⟩ := good g hg
    obtain ⟨⟨m', gd'⟩, cg', _⟩ := good g' hg'
    have l := pick_length gd (facts hg hi).1
    have l' := pick_length gd' (facts hg' hi').1
    have a := size_add gd
    have a' := size_add gd'
    have : b = b' := by
      cases b <;> cases b' <;> first | rfl | (exfalso; omega)
    subst this
    exact ⟨rfl, pick_inj inc gd gd' (facts hg hi).1 (facts hg' hi').1⟩
  have each (b : Bool) {g : List Block} (hg : g ∈ 𝓖) : (P b g).Nodup := by
    obtain ⟨⟨m, gd⟩, _, _⟩ := good g hg
    refine List.pairwise_flatMap.2 ⟨fun A _ => serve_nodup distinct A, (pick_nodup inc gd).imp fun ne x hx y hy e => ne ?_⟩
    rw [← (mem_serve hx).1, ← (mem_serve hy).1, e]
  have all : (𝓖.flatMap fun g => P true g ++ P false g).Nodup := by
    refine List.pairwise_flatMap.2 ⟨fun g hg => ?_, groups.imp_of_mem fun {g g'} hg hg' ne x hx y hy e => ne ?_⟩
    · refine List.pairwise_append.2 ⟨each true hg, each false hg, fun x hx y hy e => ?_⟩
      subst e; exact absurd (known hg hg hx hy).1 (by decide)
    · subst e
      rcases List.mem_append.1 hx with hx | hx <;> rcases List.mem_append.1 hy with hy | hy <;> exact (known hg hg' hx hy).2
  have sums (b : Bool) {g : List Block} (hg : g ∈ 𝓖) :
      chance π quiet Γ * tot (rateOf π Γ cell) b g ls start ≤ rsum (P b g) (fun i => chance π (cellOf quiet cell i) Γ) ∧
      rsum (P b g) (fun i => chance π (cellOf quiet cell i) Γ) ≤ tot (rateOf π Γ cell) b g ls start := by
    have total : rsum (P b g) (cellsP π cell) = tot (rateOf π Γ cell) b g ls start := by
      rw [← pick_sum, show P b g = (pick b g ls start).flatMap (serve Γ cell) from rfl, rsum_flatMap]
      exact rsum_congr fun A _ => serve_sum A
    rw [← total, ← rsum_mul]
    exact ⟨rsum_le fun i hi => chance_ge h distinct right.quiet_nodup (facts hg hi).2.2.1 fun x hx => ((facts hg hi).2.2.2 x hx).2,
      rsum_le fun i hi => chance_le h distinct right.quiet_nodup (facts hg hi).2.2.1 fun x hx => ((facts hg hi).2.2.2 x hx).2⟩
  have F := Cells.window h pair distinct (a := cellOf quiet cell) (e := nameOf name) (𝓖 := 𝓖) (As := P true) (Bs := P false)
    (fun g hg i hi => (List.mem_append.1 hi).elim (fits hg) (fits hg)) (fun o => ?one) (σ := fun g => turn pot true g start)
    (fun g hg i hi => turns hg hi) (fun g hg i hi => by
      obtain ⟨⟨m, gd⟩, _, _⟩ := good g hg
      rw [turns hg hi, turn_both pot gd, ends])
    (φ := φ) (fun g hg => Rat.le_trans (low g hg true) (sums true hg).1)
    (fun g hg => Rat.le_trans (low g hg false) (sums false hg).1)
  case one =>
    have flat : Cells.listed (cellOf quiet cell) Γ 𝓖 (P true) (P false) o
        = rsum (𝓖.flatMap fun g => P true g ++ P false g) fun i => meets (cellOf quiet cell i) Γ o := by
      rw [rsum_flatMap]; exact rsum_congr fun g _ => (rsum_append ..).symm
    rw [flat]
    by_cases ex : ∃ i ∈ 𝓖.flatMap fun g => P true g ++ P false g, ∀ j ∈ Γ, o j ∈ cellOf quiet cell i j
    · obtain ⟨i, hi, mi⟩ := ex
      refine Rat.le_trans (rsum_le fun i' hi' => ?_) (rsum_one_le all i (fun i' => ∀ j ∈ Γ, o j ∈ cellOf quiet cell i' j)
        (fun i' hi' m' => ?_) (c := 1) (by decide))
      · obtain ⟨g, hg, hi'⟩ := List.mem_flatMap.1 hi'
        rw [meets_eq ((List.mem_append.1 hi').elim (fits hg) (fits hg)).nodup]
        unfold ind; split <;> exact Rat.le_refl
      · obtain ⟨g, hg, hi⟩ := List.mem_flatMap.1 hi
        obtain ⟨g', hg', hi'⟩ := List.mem_flatMap.1 hi'
        obtain ⟨a, b, c⟩ := (List.mem_append.1 hi).elim (fun x => (facts hg x).2) (fun x => (facts hg x).2)
        obtain ⟨a', b', c'⟩ := (List.mem_append.1 hi').elim (fun x => (facts hg' x).2) (fun x => (facts hg' x).2)
        exact only right b' b c' c a' a m' mi
    · refine Rat.le_trans (Trellis.le_of_eq ((rsum_congr fun i hi => ?_).trans (rsum_zero _))) (by decide)
      obtain ⟨g, hg, hi'⟩ := List.mem_flatMap.1 hi
      rw [meets_eq ((List.mem_append.1 hi').elim (fits hg) (fits hg)).nodup, ind_false fun m => ex ⟨i, hi, m⟩]
  refine ⟨_, F.nonneg, F.le_one, F.inside, F.floor, fun G G₀ hG => Rat.le_trans (F.mass G G₀ hG) ?_⟩
  refine Rat.mul_le_mul_of_nonneg_right (Rat.le_trans (rsum_le fun g hg => ?_) most) (h.nonneg G₀)
  have := (sums true hg).2
  have := (sums false hg).2
  grind

end
end Paths
end LerProof
