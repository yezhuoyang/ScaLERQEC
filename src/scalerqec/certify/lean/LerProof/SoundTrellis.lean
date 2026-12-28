import LerProof.WindowTrellis
import LerProof.SoundLines
/-!
# The kernel checks the window of a slab

`Trellis.floor` gives the floor of a slab as `quiet` times the value of the enumeration `J`.  Here are the functions with
which the kernel computes a number below that value, and checks what the theorem assumes.

The enumeration is exponential as it stands, but its value at a mode only depends on the layers that follow.  So the kernel
computes, layer by layer from the end, a *row* for every mode that the certificate names: entry `k` of the row is the value
with `k` more arcs off, as a numerator.  A mode that is not named counts as zero, which only makes the result smaller, so
nothing has to be proved about the names.  The rows are *forced*: the kernel evaluates a number where it is made, so that
it is not evaluated again each time it is used.
-/
namespace LerProof
open DecoderProof
namespace Trellis
open Line (rpow rpow_nonneg nth)

/-! ## Forced values -/

/-- `k n`, where the kernel evaluates `n` first. -/
noncomputable def strict (n : Nat) (k : Nat → Bool) : Bool := Nat.rec (k 0) (fun m _ => k (Nat.succ m)) n

theorem strict_eq (n : Nat) (k : Nat → Bool) : strict n k = k n := by cases n <;> rfl

/-- `k l`, where the kernel evaluates the list and its entries first. -/
noncomputable def forceL (l : List Nat) : (List Nat → Bool) → Bool :=
  List.rec (fun k => k List.nil) (fun a _ ih k => strict a (fun a' => ih (fun l' => k (List.cons a' l')))) l

theorem forceL_eq (l : List Nat) (k : List Nat → Bool) : forceL l k = k l := by
  induction l generalizing k with
  | nil => rfl
  | cons a l ih => show strict a (fun a' => forceL l (fun l' => k (a' :: l'))) = _; rw [strict_eq, ih]

theorem nbeq {a b : Nat} : Nat.beq a b = true ↔ a = b := ⟨Nat.eq_of_beq_eq_true, fun h => h ▸ Nat.beq_refl a⟩

theorem cast_zero_mul (t : Rat) : ((0 : Nat) : Rat) * t = 0 := by rw [show ((0 : Nat) : Rat) = 0 from rfl, Rat.zero_mul]

/-! ## Rows -/

/-- The sum of two rows. -/
noncomputable def radd (a : List Nat) : List Nat → List Nat :=
  List.rec (fun b => b)
    (fun x _ ih b => List.rec (List.cons x (ih List.nil)) (fun y b' _ => List.cons (Nat.add x y) (ih b')) b) a

theorem nth_radd (a b : List Nat) (k : Nat) : nth (radd a b) k = nth a k + nth b k := by
  induction a generalizing b k with
  | nil => show nth b k = 0 + nth b k; omega
  | cons x a ih =>
    cases b with
    | nil =>
      cases k with
      | zero => rfl
      | succ k => show nth (radd a []) k = nth a k + 0; rw [ih]; rfl
    | cons y b =>
      cases k with
      | zero => rfl
      | succ k => exact ih b k

/-- A row times a number. -/
noncomputable def rscale (q : Nat) (a : List Nat) : List Nat := List.rec List.nil (fun x _ ih => List.cons (Nat.mul q x) ih) a

theorem nth_rscale (q : Nat) (a : List Nat) (k : Nat) : nth (rscale q a) k = q * nth a k := by
  induction a generalizing k with
  | nil => show 0 = q * 0; omega
  | cons x a ih =>
    cases k with
    | zero => rfl
    | succ k => exact ih k

/-- The first `n` entries of a row. -/
noncomputable def cut (a : List Nat) : Nat → List Nat :=
  List.rec (fun _ => List.nil) (fun x _ ih n => Nat.rec List.nil (fun n' _ => List.cons x (ih n')) n) a

theorem nth_cut (a : List Nat) (n k : Nat) : nth (cut a n) k = if k < n then nth a k else 0 := by
  induction a generalizing n k with
  | nil => show 0 = _; split <;> rfl
  | cons x a ih =>
    cases n with
    | zero => show 0 = _; rw [if_neg (by omega)]
    | succ n =>
      cases k with
      | zero => show x = _; rw [if_pos (by omega)]; rfl
      | succ k =>
        show nth (cut a n) k = _
        rw [ih]
        by_cases h : k < n
        · rw [if_pos h, if_pos (by omega)]; rfl
        · rw [if_neg h, if_neg (by omega)]

/-- A sum of numbers. -/
def nsum {α : Type} : List α → (α → Nat) → Nat
  | [], _ => 0
  | a :: l, f => f a + nsum l f

theorem nsum_cast {α : Type} (l : List α) (f : α → Nat) : ((nsum l f : Nat) : Rat) = rsum l fun a => (f a : Rat) := by
  induction l with
  | nil => rw [rsum_nil]; rfl
  | cons a l ih => show ((f a + nsum l f : Nat) : Rat) = _; rw [Rat.natCast_add, ih, rsum_cons]

/-! ## One layer -/

section
variable (q : Nat → Nat) (R : Nat → Nat → Bool) (nodes : List Nat) (A : List Arc) (F : Mode → List Nat)

/-- The arcs that leave `v` are on: the rows after them, times their numerators. -/
noncomputable def onRow (v : Nat) : List Nat :=
  List.rec List.nil
    (fun a _ ih => if! (Nat.beq a.tail v) then radd (rscale (q a.slot) (F (Mode.run a.head))) ih else ih) A

theorem nth_onRow (v k : Nat) :
    nth (onRow q A F v) k = nsum A fun a => if a.tail = v then q a.slot * nth (F (.run a.head)) k else 0 := by
  induction A with
  | nil => rfl
  | cons a A ih =>
    show nth (if! (Nat.beq a.tail v) then radd (rscale (q a.slot) (F (.run a.head))) (onRow q A F v) else onRow q A F v) k
      = (if a.tail = v then q a.slot * nth (F (.run a.head)) k else 0) + nsum A _
    rw [choose_eq]
    by_cases e : a.tail = v
    · rw [if_pos (nbeq.2 e), nth_radd, nth_rscale, ih, if_pos e]
    · rw [if_neg (fun h => e (nbeq.1 h)), ih, if_neg e]; omega

/-- The first arc that leads from `w` towards `u` is off: the row after it, one place further. -/
noncomputable def gapRow (w u : Nat) : List Nat :=
  List.rec List.nil (fun a _ ih => if! (toward R w u a) then List.cons 0 (F (Mode.gap a.head u)) else ih) A

theorem gapRow_zero (w u : Nat) : nth (gapRow R A F w u) 0 = 0 := by
  induction A with
  | nil => rfl
  | cons a A ih =>
    show nth (if! (toward R w u a) then 0 :: F (.gap a.head u) else gapRow R A F w u) 0 = 0
    rw [choose_eq]; split
    · rfl
    · exact ih

theorem gapRow_succ {w u k : Nat} {G : Arc → Rat} {t : Rat} (G₀ : ∀ a, 0 ≤ G a)
    (h : ∀ a, (nth (F (.gap a.head u)) k : Rat) * t ≤ G a) (pre : List Arc) (none : ∀ b ∈ pre, toward R w u b = false) :
    (nth (gapRow R A F w u) (k + 1) : Rat) * t
      ≤ rsum (splits pre A) fun s => if first (toward R w u) s.1 s.2.1 = true then G s.2.1 else 0 := by
  induction A generalizing pre with
  | nil => show ((0 : Nat) : Rat) * t ≤ 0; rw [cast_zero_mul]; exact Rat.le_refl
  | cons a A ih =>
    rw [splits, rsum_cons]
    show (nth (if! (toward R w u a) then 0 :: F (.gap a.head u) else gapRow R A F w u) (k + 1) : Rat) * t
      ≤ (if first (toward R w u) pre a = true then G a else 0)
        + rsum (splits (pre ++ [a]) A) fun s => if first (toward R w u) s.1 s.2.1 = true then G s.2.1 else 0
    rw [choose_eq]
    by_cases p : toward R w u a = true
    · have f : first (toward R w u) pre a = true := by
        simp only [first, p, Bool.true_and, List.all_eq_true, Bool.not_eq_true']
        exact none
      rw [if_pos p, if_pos f]
      have rest : 0 ≤ rsum (splits (pre ++ [a]) A) fun s => if first (toward R w u) s.1 s.2.1 = true then G s.2.1 else 0 :=
        rsum_nonneg fun s _ => by split <;> first | exact G₀ _ | exact Rat.le_refl
      have here : (nth (0 :: F (.gap a.head u)) (k + 1) : Rat) * t ≤ G a := h a
      grind
    · have f : ¬ first (toward R w u) pre a = true := by simp [first, p]
      rw [if_neg p, if_neg f, Rat.zero_add]
      exact ih (pre ++ [a]) fun b hb => by
        rcases List.mem_append.1 hb with hb | hb
        · exact none b hb
        · obtain rfl := List.mem_singleton.1 hb; simpa using p

/-- A gap begins at `v`: it leads to any node that can be reached. -/
noncomputable def gapsRow (v : Nat) : List Nat :=
  List.rec List.nil (fun u _ ih => if! (R v u) then radd (gapRow R A F v u) ih else ih) nodes

theorem nth_gapsRow (v k : Nat) :
    nth (gapsRow R nodes A F v) k = nsum nodes fun u => if R v u = true then nth (gapRow R A F v u) k else 0 := by
  induction nodes with
  | nil => rfl
  | cons u nodes ih =>
    show nth (if! (R v u) then radd (gapRow R A F v u) (gapsRow R nodes A F v) else gapsRow R nodes A F v) k
      = (if R v u = true then nth (gapRow R A F v u) k else 0) + nsum nodes _
    rw [choose_eq]
    by_cases e : R v u = true
    · rw [if_pos e, nth_radd, ih, if_pos e]
    · rw [if_neg e, ih, if_neg e]; omega

/-- **The row of a mode**, from the rows `F` of the layers that follow; there are `len` of them. -/
noncomputable def stepRow (len : Nat) (m : Mode) : List Nat :=
  Mode.rec (fun v => radd (cut (onRow q A F v) (Nat.succ len)) (gapsRow R nodes A F v))
    (fun w u => if! (Nat.beq w u) then cut (onRow q A F u) (Nat.succ len) else gapRow R A F w u) m

end

/-- The value that the rows give: with `len` layers, `c` arcs on and `k` arcs off. -/
noncomputable def val (len : Nat) (F : Mode → List Nat) (m : Mode) (c k : Nat) : Nat := if c + k = len then nth (F m) k else 0

section
variable {x : Nat → Rat} {q : Nat → Nat} {i : Rat} {R : Nat → Nat → Bool} {nodes : List Nat} {KR : Cont} {len : Nat}
  {F : Mode → List Nat}

theorem on_sound (hq : ∀ r, x r = (q r : Rat) * i) (i₀ : 0 ≤ i)
    (h : ∀ m c k, (val len F m c k : Rat) * rpow i c ≤ KR m c k (fun _ _ => 1)) (A : List Arc) (v c k : Nat)
    (e : c + k = len + 1) :
    (nth (cut (onRow q A F v) (len + 1)) k : Rat) * rpow i c ≤ onPart x A KR v c k (fun _ _ => 1) := by
  rw [nth_cut]
  cases c with
  | zero => rw [if_neg (by omega)]; show ((0 : Nat) : Rat) * _ ≤ 0; rw [cast_zero_mul]; exact Rat.le_refl
  | succ c =>
    rw [if_pos (by omega), nth_onRow, nsum_cast, ← rsum_mul_right]
    show _ ≤ rsum (splits [] A) fun s => if s.2.1.tail = v then x s.2.1.slot * KR (.run s.2.1.head) c k (fun _ _ => 1) else 0
    rw [rsum_splits [] A fun a => if a.tail = v then x a.slot * KR (.run a.head) c k (fun _ _ => 1) else 0]
    refine rsum_le fun a _ => ?_
    by_cases t : a.tail = v
    · rw [if_pos t, if_pos t, hq, Rat.natCast_mul]
      have below := h (.run a.head) c k
      rw [val, if_pos (by omega)] at below
      have q₀ : (0 : Rat) ≤ (q a.slot : Rat) * i := Rat.mul_nonneg (by exact_mod_cast Nat.zero_le _) i₀
      have := Rat.mul_le_mul_of_nonneg_left below q₀
      show (q a.slot : Rat) * (nth (F (.run a.head)) k : Rat) * (i * rpow i c) ≤ _
      grind
    · rw [if_neg t, if_neg t]; show ((0 : Nat) : Rat) * _ ≤ 0; rw [cast_zero_mul]; exact Rat.le_refl

theorem gap_sound (K₀ : KR.Nonneg) (h : ∀ m c k, (val len F m c k : Rat) * rpow i c ≤ KR m c k (fun _ _ => 1))
    (R : Nat → Nat → Bool) (A : List Arc) (w u c k : Nat) (e : c + k = len + 1) :
    (nth (gapRow R A F w u) k : Rat) * rpow i c ≤ gapStep R A KR w u c k (fun _ _ => 1) := by
  cases k with
  | zero => rw [gapRow_zero]; show ((0 : Nat) : Rat) * _ ≤ 0; rw [cast_zero_mul]; exact Rat.le_refl
  | succ k =>
    show _ ≤ rsum (splits [] A) fun s =>
      if first (toward R w u) s.1 s.2.1 = true then KR (.gap s.2.1.head u) c k (fun _ _ => 1) else 0
    exact gapRow_succ R A F (G := fun a => KR (.gap a.head u) c k (fun _ _ => 1))
      (fun a => K₀ _ _ _ _ fun _ _ => by show (0 : Rat) ≤ 1; decide)
      (fun a => by have := h (.gap a.head u) c k; rw [val, if_pos (by omega)] at this; exact this) [] nofun

/-- The rows of a layer are below the enumeration, if the rows of the layers that follow are. -/
theorem stepRow_sound (hq : ∀ r, x r = (q r : Rat) * i) (i₀ : 0 ≤ i) (K₀ : KR.Nonneg)
    (h : ∀ m c k, (val len F m c k : Rat) * rpow i c ≤ KR m c k (fun _ _ => 1)) (A : List Arc) (m : Mode) (c k : Nat) :
    (val (len + 1) (stepRow q R nodes A F len) m c k : Rat) * rpow i c ≤ step x R nodes A KR m c k (fun _ _ => 1) := by
  have x₀ : ∀ r, 0 ≤ x r := fun r => by rw [hq]; exact Rat.mul_nonneg (by exact_mod_cast Nat.zero_le _) i₀
  unfold val
  by_cases e : c + k = len + 1
  · rw [if_pos e]
    cases m with
    | run v =>
      show (nth (radd (cut (onRow q A F v) (len + 1)) (gapsRow R nodes A F v)) k : Rat) * rpow i c
        ≤ onPart x A KR v c k (fun _ _ => 1) + rsum (nodes.filter (R v)) fun u => gapStep R A KR v u c k (fun _ _ => 1)
      rw [nth_radd, Rat.natCast_add, nth_gapsRow, nsum_cast, rsum_filter]
      have on := on_sound hq i₀ h A v c k e
      have gaps : rsum nodes (fun u => ((if R v u = true then nth (gapRow R A F v u) k else 0 : Nat) : Rat)) * rpow i c
          ≤ rsum nodes fun u => if R v u = true then gapStep R A KR v u c k (fun _ _ => 1) else 0 := by
        rw [← rsum_mul_right]
        refine rsum_le fun u _ => ?_
        by_cases r : R v u = true
        · rw [if_pos r, if_pos r]; exact gap_sound K₀ h R A v u c k e
        · rw [if_neg r, if_neg r]; show ((0 : Nat) : Rat) * _ ≤ 0; rw [cast_zero_mul]; exact Rat.le_refl
      grind
    | gap w u =>
      show (nth (if! (Nat.beq w u) then cut (onRow q A F u) (len + 1) else gapRow R A F w u) k : Rat) * rpow i c
        ≤ if w = u then onPart x A KR u c k (fun _ _ => 1) else gapStep R A KR w u c k (fun _ _ => 1)
      rw [choose_eq]
      by_cases t : w = u
      · rw [if_pos (nbeq.2 t), if_pos t]; exact on_sound hq i₀ h A u c k e
      · rw [if_neg (fun h' => t (nbeq.1 h')), if_neg t]; exact gap_sound K₀ h R A w u c k e
  · rw [if_neg e, cast_zero_mul]
    exact step_nonneg x₀ A K₀ m c k _ fun _ _ => by show (0 : Rat) ≤ 1; decide

end

/-! ## The rows of all layers -/

/-- The entry of a key, or `d`. -/
noncomputable def assoc {α : Type} (d : α) (l : List (Nat × α)) (key : Nat) : α :=
  List.rec d (fun p _ ih => if! (Nat.beq p.1 key) then p.2 else ih) l

theorem assoc_or {α : Type} (d : α) (l : List (Nat × α)) (key : Nat) :
    assoc d l key = d ∨ ∃ p ∈ l, p.1 = key ∧ assoc d l key = p.2 := by
  induction l with
  | nil => exact .inl rfl
  | cons p l ih =>
    show (if! (Nat.beq p.1 key) then p.2 else assoc d l key) = d
      ∨ ∃ p' ∈ p :: l, p'.1 = key ∧ (if! (Nat.beq p.1 key) then p.2 else assoc d l key) = p'.2
    rw [choose_eq]
    by_cases e : Nat.beq p.1 key = true
    · rw [if_pos e]; exact .inr ⟨p, List.mem_cons_self, nbeq.1 e, rfl⟩
    · rw [if_neg e]
      rcases ih with h | ⟨p', hp', k, v⟩
      · exact .inl h
      · exact .inr ⟨p', List.mem_cons_of_mem _ hp', k, v⟩

/-- The rows of a layer: for the modes after an arc that is on, and for the modes in a gap. -/
abbrev Tab := List (Nat × List Nat) × List (Nat × List (Nat × List Nat))

/-- The modes of a layer for which rows are kept. -/
abbrev Keys := List Nat × List (Nat × List Nat)

/-- The row of a mode in a table; no row means zero. -/
noncomputable def look (T : Tab) (m : Mode) : List Nat :=
  Mode.rec (fun v => assoc List.nil T.1 v) (fun w u => assoc List.nil (assoc List.nil T.2 w) u) m

/-- The rows `f v` for the keys `v`, forced. -/
noncomputable def rowsS (f : Nat → List Nat) (l : List Nat) : (List (Nat × List Nat) → Bool) → Bool :=
  List.rec (fun k => k List.nil) (fun v _ ih k => forceL (f v) (fun row => ih (fun t => k (List.cons (v, row) t)))) l

theorem rowsS_eq (f : Nat → List Nat) (l : List Nat) (k : List (Nat × List Nat) → Bool) :
    rowsS f l k = k (l.map fun v => (v, f v)) := by
  induction l generalizing k with
  | nil => rfl
  | cons v l ih =>
    show forceL (f v) (fun row => rowsS f l (fun t => k ((v, row) :: t))) = _
    rw [forceL_eq, ih]; rfl

/-- The rows `g w u` for the keys `w` with their `u`, forced. -/
noncomputable def gapsS (g : Nat → Nat → List Nat) (l : List (Nat × List Nat)) :
    (List (Nat × List (Nat × List Nat)) → Bool) → Bool :=
  List.rec (fun k => k List.nil) (fun p _ ih k => rowsS (g p.1) p.2 (fun t => ih (fun T => k (List.cons (p.1, t) T)))) l

theorem gapsS_eq (g : Nat → Nat → List Nat) (l : List (Nat × List Nat)) (k : List (Nat × List (Nat × List Nat)) → Bool) :
    gapsS g l k = k (l.map fun p => (p.1, p.2.map fun u => (u, g p.1 u))) := by
  induction l generalizing k with
  | nil => rfl
  | cons p l ih =>
    show rowsS (g p.1) p.2 (fun t => gapsS g l (fun T => k ((p.1, t) :: T))) = _
    rw [rowsS_eq, ih]; rfl

/-- The table of the rows `f` for the keys `K`. -/
def table (f : Mode → List Nat) (K : Keys) : Tab :=
  (K.1.map fun v => (v, f (.run v)), K.2.map fun p => (p.1, p.2.map fun u => (u, f (.gap p.1 u))))

theorem look_table (f : Mode → List Nat) (K : Keys) (m : Mode) : look (table f K) m = [] ∨ look (table f K) m = f m := by
  cases m with
  | run v =>
    rcases assoc_or [] (K.1.map fun v => (v, f (.run v))) v with h | ⟨p, hp, k, e⟩
    · exact .inl h
    · obtain ⟨v', _, rfl⟩ := List.mem_map.1 hp
      have k : v' = v := k
      subst k
      exact .inr e
  | gap w u =>
    rcases assoc_or [] (K.2.map fun p => (p.1, p.2.map fun u => (u, f (.gap p.1 u)))) w with h | ⟨p, hp, k, e⟩
    · refine .inl ?_
      show assoc [] (assoc [] (K.2.map fun p => (p.1, p.2.map fun u => (u, f (.gap p.1 u)))) w) u = []
      rw [h]; rfl
    · obtain ⟨p', _, rfl⟩ := List.mem_map.1 hp
      have k : p'.1 = w := k
      subst k
      have outer : look (table f K) (.gap p'.1 u) = assoc [] (p'.2.map fun u => (u, f (.gap p'.1 u))) u := by
        show assoc [] (assoc [] (K.2.map fun p => (p.1, p.2.map fun u => (u, f (.gap p.1 u)))) p'.1) u = _
        rw [e]
      rw [outer]
      rcases assoc_or [] (p'.2.map fun u => (u, f (.gap p'.1 u))) u with h | ⟨r, hr, k, e⟩
      · exact .inl h
      · obtain ⟨u', _, rfl⟩ := List.mem_map.1 hr
        have k : u' = u := k
        subst k
        exact .inr e

/-- After the last layer. -/
noncomputable def baseRow (fin : Nat) (m : Mode) : List Nat := if! (final fin m) then List.cons 1 List.nil else List.nil

section
variable (q : Nat → Nat) (R : Nat → Nat → Bool) (nodes : List Nat) (fin : Nat)

/-- **The rows of the layers**, from the last layer back, handed to `k`.  The keys say for which modes of each layer rows are
kept. -/
noncomputable def dp : List (List Arc) → List Keys → ((Mode → List Nat) → Bool) → Bool :=
  List.rec (fun _ k => k (baseRow fin))
    (fun A ls ih keys k => List.rec false (fun K ks _ => ih ks (fun F =>
      rowsS (fun v => stepRow q R nodes A F ls.length (Mode.run v)) K.1 (fun t =>
        gapsS (fun w u => stepRow q R nodes A F ls.length (Mode.gap w u)) K.2 (fun T => k (look (t, T)))))) keys)

/-- What `dp` hands on. -/
noncomputable def rowsF : List (List Arc) → List Keys → Mode → List Nat
  | [], _ => baseRow fin
  | _ :: _, [] => fun _ => []
  | A :: ls, K :: ks => look (table (stepRow q R nodes A (rowsF ls ks) ls.length) K)

theorem dp_sound {ls : List (List Arc)} {keys : List Keys} {k : (Mode → List Nat) → Bool}
    (h : dp q R nodes fin ls keys k = true) : k (rowsF q R nodes fin ls keys) = true := by
  induction ls generalizing keys k with
  | nil => exact h
  | cons A ls ih =>
    cases keys with
    | nil => exact absurd h (by show ¬ false = true; decide)
    | cons K ks =>
      have h : dp q R nodes fin ls ks (fun F =>
          rowsS (fun v => stepRow q R nodes A F ls.length (Mode.run v)) K.1 (fun t =>
            gapsS (fun w u => stepRow q R nodes A F ls.length (Mode.gap w u)) K.2 (fun T => k (look (t, T))))) = true := h
      have h := ih h
      rw [rowsS_eq, gapsS_eq] at h
      exact h

end

/-- **The rows are below the enumeration.** -/
theorem rowsF_sound {x : Nat → Rat} {q : Nat → Nat} {i : Rat} (hq : ∀ r, x r = (q r : Rat) * i) (i₀ : 0 ≤ i)
    (R : Nat → Nat → Bool) (nodes : List Nat) (fin : Nat) (ls : List (List Arc)) (keys : List Keys) (m : Mode) (c k : Nat) :
    (val ls.length (rowsF q R nodes fin ls keys) m c k : Rat) * rpow i c ≤ J x R nodes fin ls m c k (fun _ _ => 1) := by
  have x₀ : ∀ r, 0 ≤ x r := fun r => by rw [hq]; exact Rat.mul_nonneg (by exact_mod_cast Nat.zero_le _) i₀
  have one₀ : ∀ (_ _ : List Bool), (0 : Rat) ≤ 1 := fun _ _ => by decide
  induction ls generalizing keys m c k with
  | nil =>
    show (val 0 (baseRow fin) m c k : Rat) * rpow i c ≤ base fin m c k (fun _ _ => 1)
    unfold val
    by_cases e : c + k = 0
    · obtain rfl : c = 0 := by omega
      obtain rfl : k = 0 := by omega
      rw [if_pos e]
      show ((nth (if! (final fin m) then [1] else []) 0 : Nat) : Rat) * 1 ≤ if 0 = 0 ∧ 0 = 0 ∧ final fin m = true then 1 else 0
      rw [choose_eq]
      by_cases f : final fin m = true
      · rw [if_pos f, if_pos ⟨rfl, rfl, f⟩]; show ((1 : Nat) : Rat) * 1 ≤ 1; rw [show ((1 : Nat) : Rat) = 1 from rfl, Rat.mul_one]; exact Rat.le_refl
      · rw [if_neg f, if_neg fun h => f h.2.2]; show ((0 : Nat) : Rat) * 1 ≤ 0; rw [cast_zero_mul]; exact Rat.le_refl
    · rw [if_neg e, cast_zero_mul]; exact base_nonneg m c k _ one₀
  | cons A ls ih =>
    have J₀ := J_nonneg (R := R) (nodes := nodes) (fin := fin) x₀ (A :: ls) m c k _ one₀
    cases keys with
    | nil =>
      have z : val (A :: ls).length (rowsF q R nodes fin (A :: ls) []) m c k = 0 := by
        unfold val; split
        · rfl
        · rfl
      rw [z, cast_zero_mul]; exact J₀
    | cons K ks =>
      rcases look_table (stepRow q R nodes A (rowsF q R nodes fin ls ks) ls.length) K m with h | h
      · have z : val (A :: ls).length (rowsF q R nodes fin (A :: ls) (K :: ks)) m c k = 0 := by
          unfold val; split
          · show nth (look (table (stepRow q R nodes A (rowsF q R nodes fin ls ks) ls.length) K) m) k = 0
            rw [h]; rfl
          · rfl
        rw [z, cast_zero_mul]; exact J₀
      · have same : val (A :: ls).length (rowsF q R nodes fin (A :: ls) (K :: ks)) m c k
            = val (ls.length + 1) (stepRow q R nodes A (rowsF q R nodes fin ls ks) ls.length) m c k := by
          show (if c + k = ls.length + 1 then
            nth (look (table (stepRow q R nodes A (rowsF q R nodes fin ls ks) ls.length) K) m) k else 0) = _
          rw [h]; rfl
        rw [same]
        exact stepRow_sound hq i₀ (J_nonneg x₀ ls) (fun m c k => ih ks m c k) A m c k

/-! ## The sums over the paths -/

/-- All entries have the property. -/
noncomputable def allB {α : Type} (p : α → Bool) (l : List α) : Bool := List.rec true (fun a _ ih => if! (p a) then ih else false) l

theorem allB_sound {α : Type} {p : α → Bool} {l : List α} (h : allB p l = true) : ∀ a ∈ l, p a = true := by
  induction l with
  | nil => nofun
  | cons a l ih =>
    obtain ⟨here, rest⟩ := test_iff.1 (show (if! (p a) then allB p l else false) = true from h)
    exact List.forall_mem_cons.2 ⟨here, ih rest⟩

theorem nsum_zero {α : Type} {l : List α} {f : α → Nat} (h : ∀ a ∈ l, f a = 0) : nsum l f = 0 := by
  induction l with
  | nil => rfl
  | cons a l ih =>
    show f a + nsum l f = 0
    rw [h a List.mem_cons_self, ih fun b hb => h b (List.mem_cons_of_mem _ hb)]

section
variable (q : Nat → Nat)

/-- The weight that arrives at `v'`: over the arcs that lead there. -/
noncomputable def inSum (fam : List (Nat × Nat)) (v' : Nat) (A : List Arc) : Nat :=
  List.rec 0 (fun b _ ih => if! (Nat.beq b.head v') then Nat.add (Nat.mul (assoc 0 fam b.tail) (q b.slot)) ih else ih) A

theorem inSum_eq (fam : List (Nat × Nat)) (v' : Nat) (A : List Arc) :
    inSum q fam v' A = nsum A fun b => if b.head = v' then assoc 0 fam b.tail * q b.slot else 0 := by
  induction A with
  | nil => rfl
  | cons b A ih =>
    show (if! (Nat.beq b.head v') then assoc 0 fam b.tail * q b.slot + inSum q fam v' A else inSum q fam v' A)
      = (if b.head = v' then assoc 0 fam b.tail * q b.slot else 0) + nsum A _
    rw [choose_eq]
    by_cases e : b.head = v'
    · rw [if_pos (nbeq.2 e), ih, if_pos e]
    · rw [if_neg (fun h => e (nbeq.1 h)), ih, if_neg e]; omega

/-- The weights after the layer `all`, forced: for every arc the weight at its head. -/
noncomputable def pushS (all : List Arc) (fam : List (Nat × Nat)) (A : List Arc) : (List (Nat × Nat) → Bool) → Bool :=
  List.rec (fun k => k List.nil)
    (fun a _ ih k => strict (inSum q fam a.head all) (fun s => ih (fun t => k (List.cons (a.head, s) t)))) A

theorem pushS_eq (all : List Arc) (fam : List (Nat × Nat)) (A : List Arc) (k : List (Nat × Nat) → Bool) :
    pushS q all fam A k = k (A.map fun a => (a.head, inSum q fam a.head all)) := by
  induction A generalizing k with
  | nil => rfl
  | cons a A ih =>
    show strict (inSum q fam a.head all) (fun s => pushS q all fam A (fun t => k ((a.head, s) :: t))) = _
    rw [strict_eq, ih]; rfl

theorem assoc_heads (g : Nat → Nat) (v' : Nat) {A : List Arc} (h : ∃ a ∈ A, a.head = v') :
    assoc 0 (A.map fun a => (a.head, g a.head)) v' = g v' := by
  induction A with
  | nil => obtain ⟨a, ha, _⟩ := h; cases ha
  | cons a A ih =>
    show (if! (Nat.beq a.head v') then g a.head else assoc 0 (A.map fun a => (a.head, g a.head)) v') = g v'
    rw [choose_eq]
    by_cases e : a.head = v'
    · rw [if_pos (nbeq.2 e), e]
    · rw [if_neg (fun h' => e (nbeq.1 h'))]
      obtain ⟨b, hb, hv⟩ := h
      rcases List.mem_cons.1 hb with rfl | hb
      · exact absurd hv e
      · exact ih ⟨b, hb, hv⟩

theorem inSum_le (fam : List (Nat × Nat)) (v' : Nat) (A : List Arc) :
    inSum q fam v' A ≤ assoc 0 (A.map fun a => (a.head, inSum q fam a.head A)) v' := by
  by_cases h : ∃ a ∈ A, a.head = v'
  · rw [assoc_heads (fun v => inSum q fam v A) v' h]; exact Nat.le_refl _
  · rw [inSum_eq, nsum_zero fun b hb => if_neg fun e => h ⟨b, hb, e⟩]; exact Nat.zero_le _

/-- The weights stay below the powers of the cap, layer after layer: `bound` is the power for the weights `fam`. -/
noncomputable def bndOk (capn : Nat) : List (List Arc) → List (Nat × Nat) → Nat → Bool :=
  List.rec (fun fam bound => allB (fun p => Nat.ble p.2 bound) fam)
    (fun A _ ih fam bound => if! (allB (fun p => Nat.ble p.2 bound) fam) then
      (pushS q A fam A (fun fam' => ih fam' (Nat.mul bound capn))) else false)

/-- This holds for the paths that begin at the tail of any arc. -/
noncomputable def allOk (capn : Nat) : List (List Arc) → Bool :=
  List.rec true (fun A ls ih =>
    if! (allB (fun a => pushS q A (List.cons (a.tail, 1) List.nil) A (fun fam => bndOk q capn ls fam capn)) A) then ih else false)

end

theorem wt_ext (x : Nat → Rat) (A : List Arc) (fam : List (Nat × Rat)) (v' : Nat) :
    wt (ext x A fam) v' = rsum A fun a => if a.head = v' then wt fam a.tail * x a.slot else 0 := by
  rw [wt, rsum_ext]
  have inner (g : Nat × Rat) : (rsum (splits [] A) fun s =>
      if s.2.1.tail = g.1 then (if (s.2.1.head, g.2 * x s.2.1.slot).1 = v' then (s.2.1.head, g.2 * x s.2.1.slot).2 else 0) else 0)
      = rsum A fun a => if a.head = v' then (if g.1 = a.tail then g.2 else 0) * x a.slot else 0 := by
    rw [rsum_splits [] A fun a => if a.tail = g.1 then (if a.head = v' then g.2 * x a.slot else 0) else 0]
    refine rsum_congr fun a _ => ?_
    by_cases t : a.tail = g.1
    · rw [if_pos t, if_pos t.symm]
    · have z : (if g.1 = a.tail then g.2 else 0) = (0 : Rat) := if_neg fun h => t h.symm
      rw [if_neg t, z, Rat.zero_mul]; split <;> rfl
  rw [rsum_congr fun g _ => inner g, rsum_comm]
  refine rsum_congr fun a _ => ?_
  by_cases hv : a.head = v'
  · rw [if_pos hv, wt, ← rsum_mul_right]
    exact rsum_congr fun g _ => by rw [if_pos hv]
  · rw [if_neg hv]
    exact (rsum_congr fun g _ => if_neg hv).trans (rsum_zero fam)

/-- A family without weight is bounded. -/
theorem bounded_zero {x : Nat → Rat} (x₀ : ∀ r, 0 ≤ x r) {cap : Rat} (cap₀ : 0 ≤ cap) (ls : List (List Arc))
    {fam : List (Nat × Rat)} (t : Nat) (h : ∀ v, wt fam v ≤ 0) : Bounded x cap ls fam t := by
  induction ls generalizing fam t with
  | nil => exact fun v => Rat.le_trans (h v) (rpow_nonneg cap₀ t)
  | cons A ls ih =>
    refine ⟨fun v => Rat.le_trans (h v) (rpow_nonneg cap₀ t), ih (t + 1) fun v' => ?_⟩
    rw [wt_ext]
    refine Rat.le_trans (rsum_le (g := fun _ => 0) fun a _ => ?_) (le_of_eq (rsum_zero A))
    split
    · have := Rat.mul_le_mul_of_nonneg_right (h a.tail) (x₀ a.slot)
      rwa [Rat.zero_mul] at this
    · exact Rat.le_refl

section
variable {x : Nat → Rat} {q : Nat → Nat} {i : Rat}

/-- One layer further, the weights of the kernel are still above the weights of the family. -/
theorem push_sound (hq : ∀ r, x r = (q r : Rat) * i) (i₀ : 0 ≤ i) (A : List Arc) {fam : List (Nat × Nat)}
    {famR : List (Nat × Rat)} {t : Nat} (hw : ∀ v, wt famR v ≤ ((assoc 0 fam v : Nat) : Rat) * rpow i t) (v' : Nat) :
    wt (ext x A famR) v' ≤ ((assoc 0 (A.map fun a => (a.head, inSum q fam a.head A)) v' : Nat) : Rat) * rpow i (t + 1) := by
  have cast₀ (a : Nat) : (0 : Rat) ≤ a := by exact_mod_cast Nat.zero_le a
  have step : wt (ext x A famR) v' ≤ (inSum q fam v' A : Rat) * rpow i (t + 1) := by
    rw [wt_ext, inSum_eq, nsum_cast, ← rsum_mul_right]
    refine rsum_le fun a _ => ?_
    by_cases hv : a.head = v'
    · rw [if_pos hv, if_pos hv, hq, Rat.natCast_mul]
      have := Rat.mul_le_mul_of_nonneg_right (hw a.tail) (Rat.mul_nonneg (cast₀ (q a.slot)) i₀)
      show _ ≤ ((assoc 0 fam a.tail : Nat) : Rat) * (q a.slot : Rat) * (i * rpow i t)
      grind
    · rw [if_neg hv, if_neg hv, cast_zero_mul]; exact Rat.le_refl
  exact Rat.le_trans step (Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 (inSum_le q fam v' A)) (rpow_nonneg i₀ _))

theorem bnd_sound (hq : ∀ r, x r = (q r : Rat) * i) (i₀ : 0 ≤ i) (capn : Nat) (ls : List (List Arc))
    {fam : List (Nat × Nat)} {famR : List (Nat × Rat)} {t : Nat} (hw : ∀ v, wt famR v ≤ ((assoc 0 fam v : Nat) : Rat) * rpow i t)
    (h : bndOk q capn ls fam (capn ^ t) = true) : Bounded x ((capn : Rat) * i) ls famR t := by
  have here {fam : List (Nat × Nat)} {famR : List (Nat × Rat)} {t : Nat}
      (hw : ∀ v, wt famR v ≤ ((assoc 0 fam v : Nat) : Rat) * rpow i t)
      (all : allB (fun p => Nat.ble p.2 (capn ^ t)) fam = true) (v : Nat) : wt famR v ≤ rpow ((capn : Rat) * i) t := by
    have le : assoc 0 fam v ≤ capn ^ t := by
      rcases assoc_or 0 fam v with z | ⟨p, hp, _, e⟩
      · rw [z]; exact Nat.zero_le _
      · rw [e]; exact Nat.le_of_ble_eq_true (allB_sound all p hp)
    rw [Line.rpow_scale]
    exact Rat.le_trans (hw v) (Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 le) (rpow_nonneg i₀ t))
  induction ls generalizing fam famR t with
  | nil => exact here hw h
  | cons A ls ih =>
    obtain ⟨all, h⟩ := test_iff.1 (show (if! (allB (fun p => Nat.ble p.2 (capn ^ t)) fam) then
      (pushS q A fam A (fun fam' => bndOk q capn ls fam' (Nat.mul (capn ^ t) capn))) else false) = true from h)
    rw [pushS_eq] at h
    exact ⟨here hw all, ih (push_sound hq i₀ A hw) h⟩

theorem all_sound (hq : ∀ r, x r = (q r : Rat) * i) (i₀ : 0 ≤ i) (capn : Nat) {ls : List (List Arc)}
    (h : allOk q capn ls = true) : AllBounded x ((capn : Rat) * i) ls := by
  have cast₀ (a : Nat) : (0 : Rat) ≤ a := by exact_mod_cast Nat.zero_le a
  have x₀ : ∀ r, 0 ≤ x r := fun r => by rw [hq]; exact Rat.mul_nonneg (cast₀ _) i₀
  induction ls with
  | nil => trivial
  | cons A ls ih =>
    obtain ⟨starts, rest⟩ := test_iff.1 (show (if! (allB (fun a => pushS q A (List.cons (a.tail, 1) List.nil) A
      (fun fam => bndOk q capn ls fam capn)) A) then allOk q capn ls else false) = true from h)
    refine ⟨fun w => ?_, ih rest⟩
    by_cases tail : ∃ a ∈ A, a.tail = w
    · obtain ⟨a, ha, rfl⟩ := tail
      have ok := allB_sound starts a ha
      rw [pushS_eq] at ok
      have first : ∀ v, wt [(a.tail, (1 : Rat))] v ≤ ((assoc 0 [(a.tail, 1)] v : Nat) : Rat) * rpow i 0 := fun v => by
        show (if a.tail = v then (1 : Rat) else 0) + 0 ≤ ((if! (Nat.beq a.tail v) then 1 else 0 : Nat) : Rat) * 1
        rw [choose_eq]
        by_cases e : a.tail = v
        · rw [if_pos e, if_pos (nbeq.2 e), show ((1 : Nat) : Rat) = 1 from rfl]; grind
        · rw [if_neg e, if_neg (fun h' => e (nbeq.1 h')), cast_zero_mul]; grind
      exact bnd_sound hq i₀ capn ls (t := 1) (push_sound hq i₀ A first) (by rw [Nat.pow_one]; exact ok)
    · refine bounded_zero x₀ (Rat.mul_nonneg (cast₀ _) i₀) ls 1 fun v' => ?_
      rw [wt_ext]
      refine Rat.le_trans (rsum_le (g := fun _ => 0) fun a ha => ?_) (le_of_eq (rsum_zero A))
      split
      · have none : wt [(w, (1 : Rat))] a.tail = 0 := by
          show (if w = a.tail then (1 : Rat) else 0) + 0 = 0
          rw [if_neg fun e => tail ⟨a, ha, e.symm⟩]; grind
        rw [none, Rat.zero_mul]; exact Rat.le_refl
      · exact Rat.le_refl

end

/-! ## The check of a slab -/

open Line (laneOf capped capped_eq prodN Ground)

/-- The numbers ascend, from `s` on. -/
noncomputable def ascOk : List Nat → Nat → Bool :=
  List.rec (fun _ => true) (fun r _ ih s => if! (Nat.ble s r) then ih (Nat.succ r) else false)

theorem asc_sound {l : List Nat} {s : Nat} (h : ascOk l s = true) : l.Nodup ∧ ∀ r ∈ l, s ≤ r := by
  induction l generalizing s with
  | nil => exact ⟨.nil, nofun⟩
  | cons r l ih =>
    obtain ⟨le, rest⟩ := test_iff.1 (show (if! (Nat.ble s r) then ascOk l (Nat.succ r) else false) = true from h)
    have le := Nat.le_of_ble_eq_true le
    obtain ⟨nodup, above⟩ := ih rest
    refine ⟨List.nodup_cons.2 ⟨fun mem => ?_, nodup⟩, List.forall_mem_cons.2 ⟨le, fun r' hr' => ?_⟩⟩
    · have := above r mem; omega
    · have := above r' hr'; omega

/-- The product of the numerators of the probabilities that the slots are off. -/
noncomputable def prodK (den w total : Nat) (rs : List Nat) : Nat :=
  List.rec 1 (fun r _ ih => Nat.mul (Nat.sub den (laneOf w total (Nat.succ (Nat.mul 2 r)))) ih) rs

theorem prodK_eq (den w total : Nat) (rs : List Nat) :
    prodK den w total rs = prodN (rs.map fun r => den - lane w total (2 * r + 1)) := by
  induction rs with
  | nil => rfl
  | cons r rs ih => show (den - lane w total (2 * r + 1)) * prodK den w total rs = _ * _; rw [ih]

/-- **The check of a slab.**  The layers `ls` of arcs, the potentials `pot` of the nodes, and for every node the set `reach`
of the nodes to which gaps are followed.  The numerators of the slots are capped at `theta`; `capn` and `low` are the
numerators of `cap` and `low` in `Trellis.floor`; the listed patterns have `c` or `k` slots on.  `keys` names the modes of
each layer for which the kernel keeps rows.  Then `x / y` is at most the floor. -/
noncomputable def slabOk (den w : Nat) (names : Bin) (total : Nat) (pot reach : Bin) (nodes : List Nat) (start fin : Nat)
    (ls : List (List Arc)) (keys : List Keys) (theta capn low c k x y : Nat) : Bool :=
  if! (Nat.blt 0 y) then (if! (ascOk (slots ls) 0) then (if! (ascOk nodes 0) then
  (if! (allB (fun A => allB (fun a => Nat.beq (names.get a.slot) (Nat.xor (pot.get a.tail) (pot.get a.head))) A) ls) then
  (if! (Nat.beq (Nat.xor (pot.get start) (pot.get fin)) 1) then
  (if! (allB (fun r => Nat.ble low (laneOf w total (Nat.mul 2 r))) (slots ls)) then
  (if! (Nat.blt k c) then (if! (Nat.beq (Nat.add c k) ls.length) then
  (if! (Nat.ble (Nat.mul (Nat.pow capn c) (Nat.pow den k)) (Nat.mul (Nat.pow low k) (Nat.pow den c))) then
  (if! (allOk (fun r => capped theta (laneOf w total (Nat.mul 2 r))) capn ls) then
    (dp (fun r => capped theta (laneOf w total (Nat.mul 2 r)))
      (fun a b => Nat.beq (Nat.mod (Nat.shiftRight (reach.get a) b) 2) 1) nodes fin ls keys
      (fun F => Nat.ble (Nat.mul x (Nat.mul (Nat.pow den (slots ls).length) (Nat.pow den c)))
        (Nat.mul (Nat.mul y (prodK den w total (slots ls))) (nth (F (Mode.run start)) k))))
  else false) else false) else false) else false) else false) else false) else false) else false) else false) else false

theorem dominated_of {den capn low c k : Nat} {i : Rat} (hi : (den : Rat) * i = 1) (i₀ : 0 ≤ i)
    (dom : capn ^ c * den ^ k ≤ low ^ k * den ^ c) : rpow ((capn : Rat) * i) c ≤ rpow ((low : Rat) * i) k := by
  rw [Line.rpow_scale, Line.rpow_scale]
  have le : ((capn ^ c * den ^ k : Nat) : Rat) ≤ ((low ^ k * den ^ c : Nat) : Rat) := Rat.natCast_le_natCast.2 dom
  rw [Rat.natCast_mul, Rat.natCast_mul] at le
  have u₁ := Line.rpow_unit hi k
  have u₂ := Line.rpow_unit hi c
  have p₁ := rpow_nonneg i₀ c
  have p₂ := rpow_nonneg i₀ k
  have := Rat.mul_le_mul_of_nonneg_right le (Rat.mul_nonneg p₁ p₂)
  generalize ((capn ^ c : Nat) : Rat) = C at *
  generalize ((low ^ k : Nat) : Rat) = L at *
  generalize ((den ^ k : Nat) : Rat) = D₁ at *
  generalize ((den ^ c : Nat) : Rat) = D₂ at *
  generalize rpow i c = I₂ at *
  generalize rpow i k = I₁ at *
  have e₁ : C * D₁ * (I₂ * I₁) = C * I₂ * (D₁ * I₁) := by grind
  have e₂ : L * D₂ * (I₂ * I₁) = L * I₁ * (D₂ * I₂) := by grind
  rw [e₁, e₂, u₁, u₂, Rat.mul_one, Rat.mul_one] at this
  exact this

theorem final_le {x y B V Dn Dc rn rc Jv : Rat} (y₀ : 0 < y) (B₀ : 0 ≤ B) (rn₀ : 0 ≤ rn) (rc₀ : 0 ≤ rc)
    (un : Dn * rn = 1) (uc : Dc * rc = 1) (h : x * (Dn * Dc) ≤ y * B * V) (rows : V * rc ≤ Jv) : x / y ≤ B * rn * Jv := by
  have yi : y * y⁻¹ = 1 := Rat.mul_inv_cancel _ (by grind)
  have yi₀ : 0 ≤ y⁻¹ := Rat.le_of_lt (Rat.inv_pos.2 y₀)
  have s₁ := Rat.mul_le_mul_of_nonneg_right h (Rat.mul_nonneg rn₀ rc₀)
  have e₁ : x * (Dn * Dc) * (rn * rc) = x * ((Dn * rn) * (Dc * rc)) := by grind
  rw [e₁, un, uc, Rat.one_mul, Rat.mul_one] at s₁
  have s₂ := Rat.mul_le_mul_of_nonneg_left rows (Rat.mul_nonneg (Rat.le_of_lt y₀) (Rat.mul_nonneg B₀ rn₀))
  have s₃ : x ≤ y * (B * rn * Jv) := by grind
  have s₄ := Rat.mul_le_mul_of_nonneg_right s₃ yi₀
  have e₂ : y * (B * rn * Jv) * y⁻¹ = (y * y⁻¹) * (B * rn * Jv) := by grind
  rw [e₂, yi, Rat.one_mul] at s₄
  rw [Rat.div_def]
  exact s₄

/-- **The floor of a slab.**  If the check accepts, every decoder fails at least with the probability `x / y`. -/
theorem ground_slab {E : (Draw → Rat) → Rat} {π : Nat → Nat → Rat} {S : Draw → Nat} {Bad : Nat → Prop} {den w total : Nat}
    {names : Bin} {es : List Entry} (G : Ground E π S Bad den w total names es) {pot reach : Bin} {nodes : List Nat}
    {start fin : Nat} {ls : List (List Arc)} {keys : List Keys} {theta capn low c k x y : Nat}
    (h : slabOk den w names total pot reach nodes start fin ls keys theta capn low c k x y = true) :
    (x : Rat) / y ≤ E fun o => ind (Bad (S o)) := by
  obtain ⟨hi, i₀⟩ := G.unit
  obtain ⟨ypos, h⟩ := test_iff.1 h
  obtain ⟨asc, h⟩ := test_iff.1 h
  obtain ⟨ascn, h⟩ := test_iff.1 h
  obtain ⟨arcs, h⟩ := test_iff.1 h
  obtain ⟨logical, h⟩ := test_iff.1 h
  obtain ⟨lows, h⟩ := test_iff.1 h
  obtain ⟨more, h⟩ := test_iff.1 h
  obtain ⟨len, h⟩ := test_iff.1 h
  obtain ⟨dom, h⟩ := test_iff.1 h
  obtain ⟨paths, h⟩ := test_iff.1 h
  have value := Nat.le_of_ble_eq_true (dp_sound _ _ _ _ h)
  generalize hq' : (fun r => capped theta (laneOf w total (Nat.mul 2 r))) = q at paths value
  generalize (fun a b => Nat.beq (Nat.mod (Nat.shiftRight (reach.get a) b) 2) 1) = R at value
  have qmin (r : Nat) : q r = min (lane w total (2 * r)) theta := by rw [← hq']; exact capped_eq theta _
  have cast₀ (a : Nat) : (0 : Rat) ≤ a := by exact_mod_cast Nat.zero_le a
  have hq : ∀ r, (fun r => (q r : Rat) * (den : Rat)⁻¹) r = (q r : Rat) * (den : Rat)⁻¹ := fun _ => rfl
  have y₀ : (0 : Rat) < y := by exact_mod_cast (Eq.mp Nat.blt_eq ypos)
  have more : k < c := Eq.mp Nat.blt_eq more
  have len : c + k = ls.length := Nat.eq_of_beq_eq_true len
  have dom : capn ^ c * den ^ k ≤ low ^ k * den ^ c := Nat.le_of_ble_eq_true dom
  have arcs : ∀ A ∈ ls, ∀ a ∈ A, names.get a.slot = pot.get a.tail ^^^ pot.get a.head := fun A hA a ha =>
    Nat.eq_of_beq_eq_true (allB_sound (allB_sound arcs A hA) a ha)
  have logical : pot.get start ^^^ pot.get fin = 1 := Nat.eq_of_beq_eq_true logical
  have lows : ∀ r ∈ slots ls, low ≤ lane w total (2 * r) := fun r hr => Nat.le_of_ble_eq_true (allB_sound lows r hr)
  have floor := Trellis.floor (R := R) (nodes := nodes) (start := start) (fin := fin) G.draws G.pair G.ok G.distinct G.rates
    (asc_sound asc).1 (asc_sound ascn).1 arcs logical
    (x' := fun r => (q r : Rat) * (den : Rat)⁻¹) (cap := (capn : Rat) * (den : Rat)⁻¹) (low := (low : Rat) * (den : Rat)⁻¹)
    (Rat.mul_nonneg (cast₀ _) i₀) (Rat.mul_nonneg (cast₀ _) i₀) (fun r => Rat.mul_nonneg (cast₀ _) i₀)
    (fun r hr => ⟨Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 (lows r hr)) i₀,
      Rat.mul_le_mul_of_nonneg_right (Rat.natCast_le_natCast.2 (by rw [qmin]; exact Nat.min_le_left _ _)) i₀⟩)
    (all_sound hq i₀ capn paths) (c := c) (k := k) (by omega) (dominated_of hi i₀ dom)
  -- the floor is below the failures
  have once := floor.floor (fun _ => 1) (fun _ => by decide) (fun j _ => Skips.const 1 j)
  rw [G.draws.one, Rat.mul_one] at once
  have fails : (E fun o => ind (Bad (S o)) * (listed es (slots ls) (sel c k) o * 1)) ≤ E fun o => ind (Bad (S o)) :=
    G.draws.mono fun o => by
      have := Rat.mul_le_mul_of_nonneg_left (floor.le_one o) (ind_nonneg (Bad (S o)))
      grind
  refine Rat.le_trans ?_ (Rat.le_trans once fails)
  -- the numbers
  have rows := rowsF_sound hq i₀ R nodes fin ls keys (.run start) c k
  rw [val, if_pos len] at rows
  have qs : Line.quiet (fun r => ((den - lane w total (2 * r + 1) : Nat) : Rat) * (den : Rat)⁻¹) (slots ls)
      = ((prodK den w total (slots ls) : Nat) : Rat) * rpow (den : Rat)⁻¹ (slots ls).length := by
    rw [prodK_eq]; exact Line.quiet_scale (fun r => den - lane w total (2 * r + 1)) (slots ls)
  rw [qs]
  have value : ((x * (den ^ (slots ls).length * den ^ c) : Nat) : Rat)
      ≤ ((y * prodK den w total (slots ls) * nth (rowsF q R nodes fin ls keys (.run start)) k : Nat) : Rat) :=
    Rat.natCast_le_natCast.2 value
  simp only [Rat.natCast_mul] at value
  exact final_le y₀ (cast₀ _) (rpow_nonneg i₀ _) (rpow_nonneg i₀ _) (Line.rpow_unit hi _) (Line.rpow_unit hi _) value rows

end Trellis

/-! ## The circuit -/

namespace Backward

private theorem sum_eq (accs : List Nat) : (List.rec 0 (fun a _ ih => Nat.add a ih) accs : Nat) = accs.sum := by
  induction accs with
  | nil => rfl
  | cons a accs ih => rw [List.sum_cons, ← ih]; rfl

/-- **A floor for a circuit, from a slab.**  If the kernel accepts the pass and the slab of a certificate, then every decoder
`D` has at least the logical error rate `x / y`. -/
theorem slab_sound {P : Backward} {Ci : Circuit} {names : Bin} {N b X Z n x y : Nat} {accs : List Nat}
    {pot reach : Bin} {nodes : List Nat} {start fin : Nat} {ls : List (List Trellis.Arc)} {keys : List Trellis.Keys}
    {theta capn low c k : Nat} (masks : masksOk P = true) (read : P.resultsOk N Ci = true)
    (legs : P.Legs Ci.den names Ci.ops b X Z accs n) (paid : P.paidOk Ci.den n accs = true)
    (slab : Trellis.slabOk Ci.den P.w names P.total pot reach nodes start fin ls keys theta capn low c k x y = true)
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
  exact Trellis.ground_slab (E := fun F => Draw.expect Ci.den (Draw.nums Ci.ops) F Draw.zero)
    ⟨pos, Draw.expect_draws pos tail.proper, pair, fun e he => (tail.entries e he).1, tail.distinct,
      fun r => (lanes r).1.1, fun r => (lanes r).1.2⟩ slab

end Backward
end LerProof
