import LerProof.EveryStops
/-!
# The edges close to a curve

An edge is close to a curve if one of its ends is a check with a gap less than `ρ` to a place of the curve.  All of them together have a number of units (`units · x` is how likely an
error on one of them is at most), and `tube` is a program for the largest number that a curve can have: from place to place it adds the edges that are new (`fresh`), and it knows
the level and the column of each place, so it leaves out what is behind the sides.
-/
namespace LerProof.Memory.Ways
open DecoderProof

/-- An edge near a place `Q`, seen from the place `P` before it: level and column of its lower end, with `z` added, its kind, and which of its ends are near to `P` or `Q`. -/
structure Side where
  x : Nat
  y : Nat
  κ : Point
  /-- It is counted for its lower end. -/
  first : Bool
  /-- The lower end is near to `Q`. -/
  n : Bool
  /-- The lower end is near to `P`. -/
  m : Bool
  /-- The upper end is near to `P`. -/
  m' : Bool

/-- What a circuit has to say about the noise for this program: the distance, the units of an edge from its level, its column and its kind, the weights, and how close is close. -/
structure Tube where
  d : Nat
  F : Nat → Nat → Point → Nat
  W : Weights
  ρ : Nat

namespace Tube
variable (B : Tube) {γ : Type}

/-- What is added to each number of a displacement, so that it is not negative. -/
def z : Nat := B.d + B.ρ + 4

/-- A displacement as one number, with 1024 for each coordinate. -/
def enc (v : Int × Int × Int) : Nat := (v.1 + B.z).toNat * 1048576 + ((v.2.1 + B.z).toNat * 1024 + (v.2.2 + B.z).toNat)
/-- What a step of a kind adds to this number. -/
def off (κ : Point) : Nat := κ.1 * 1048576 + (κ.2.1 * 1024 + κ.2.2)

/-- All displacements to a check that is close. -/
def nearby : List (Int × Int × Int) := (offsets (B.d - 2) (B.ρ / B.W.time)).filter fun v => Nat.blt (B.W.gapOf v) B.ρ

/-- An edge near a place: whether it is counted for its lower end, the displacement to the end that counts, and its kind. -/
abbrev Code := Bool × Nat × Point

def codes (l : List Nat) : List Code := l.flatMap fun v => kinds.flatMap fun κ => [(true, v, κ), (false, v, κ)]

/-- From the place `Q` to the lower end. -/
def lower (c : Code) : Nat := bif c.1 then c.2.1 else c.2.1 - off c.2.2

/-- The number is in the list. -/
noncomputable def has (l : List Nat) (a : Nat) : Bool := l.rec false fun b _ more => Nat.beq a b || more

/-- The edge of a code, seen from the place before, from which `δ` less `δ'` leads to `Q`; there is none if `old` is `false`. -/
noncomputable def side (near : List Nat) (old : Bool) (δ δ' : Nat) (c : Code) : Side where
  x := (lower c + δ - δ') / 1048576
  y := (lower c + δ - δ') / 1024 % 1024
  κ := c.2.2
  first := c.1
  n := has near (lower c)
  m := old && has near (lower c + δ - δ')
  m' := old && has near (lower c + δ - δ' + off c.2.2)

/-- An edge with two ends near to the place before is not new. -/
def keep (e : Side) : Bool := !(e.m && e.m')

/-- A truth value first. -/
noncomputable def sure (b : Bool) (k : Bool → γ) : γ := bif b then k true else k false
theorem sure_eq (b : Bool) (k : Bool → γ) : sure b k = k b := by cases b <;> rfl

/-- `side`, with each number first. -/
noncomputable def sideIn (near : List Nat) (old : Bool) (δ δ' : Nat) (c : Code) (k : Side → γ) : γ :=
  force (lower c) fun a => force (a + δ - δ') fun b => force (b / 1048576) fun x => force (b / 1024 % 1024) fun y => force (b + off c.2.2) fun b' =>
    sure (has near a) fun n => sure (old && has near b) fun m => sure (old && has near b') fun m' => k ⟨x, y, c.2.2, c.1, n, m, m'⟩

theorem sideIn_eq (near : List Nat) (old : Bool) (δ δ' : Nat) (c : Code) (k : Side → γ) : sideIn near old δ δ' c k = k (side near old δ δ' c) := by
  simp only [sideIn, force_eq, sure_eq]; rfl

/-- `each`, only the members that are kept. -/
noncomputable def sift {α β : Type} (f : α → (β → γ) → γ) (p : β → Bool) (l : List α) : (List β → γ) → γ :=
  l.rec (fun k => k []) fun a _ more k => f a fun b => bif p b then more fun bs => k (b :: bs) else more k

theorem sift_eq {α β : Type} {f : α → (β → γ) → γ} {g : α → β} (h : ∀ a k, f a k = k (g a)) (p : β → Bool) (l : List α) : ∀ k, sift f p l k = k ((l.map g).filter p) := by
  induction l with
  | nil => intro k; rfl
  | cons a l ih =>
    intro k
    refine (h _ _).trans ?_
    show (bif p (g a) then sift f p l fun bs => k (g a :: bs) else sift f p l k) = _
    rw [ih, ih, List.map_cons, List.filter_cons]
    cases p (g a) <;> rfl

/-- The edges near the end of the displacement `δ - δ'` that may be new. -/
noncomputable def sideList (old : Bool) (δ δ' : Nat) : List Side := ((codes (B.nearby.map B.enc)).map (side (B.nearby.map B.enc) old δ δ')).filter keep

/-- The units of an edge, if it is there and new, seen from level `l` and column `u`. -/
noncomputable def term (l u : Nat) (e : Side) : Nat :=
  force B.z fun z => force (l + e.x) fun a => force (2 * (u + e.y)) fun b => force (a + e.κ.1) fun a' => force (b + 2 * e.κ.2.1) fun b' => force (z + B.d) fun D =>
  bif Nat.ble z a && (Nat.blt a D && (Nat.ble (a + z) b && (Nat.ble b (a + D) && (Nat.ble a' D && (Nat.ble (a' + z) b' && (Nat.ble b' (a' + D) && (Nat.beq e.κ.1 1 || Nat.blt z a))))))) &&
      (((bif e.first then Nat.blt z a else Nat.blt a' D && !(e.n && Nat.blt z a)) && !(e.m && Nat.blt z a)) && !(e.m' && Nat.blt a' D))
    then B.F (a - z) (u + e.y - z) e.κ else 0

/-- The units of all edges of a list. -/
noncomputable def fresh (E : List Side) (l u : Nat) : Nat := nsum E (B.term l u)

/-- There is a place in this column of the level. -/
def column (l u : Nat) : Bool := Nat.ble l (2 * u) && Nat.ble (2 * u) (l + B.d)

/-- The lists of new edges: for the four steps up, for the four additional steps, and for the four steps to level 1. -/
structure Lists where
  up : List Side
  up₁ : List Side
  up₂ : List Side
  up₃ : List Side
  late : List Side
  soon : List Side
  right : List Side
  left : List Side
  one : List Side
  one₁ : List Side
  one₂ : List Side
  one₃ : List Side

noncomputable def lists : Lists where
  up := B.sideList true 1048576 0
  up₁ := B.sideList true 1048577 0
  up₂ := B.sideList true 1049600 0
  up₃ := B.sideList true 1049601 0
  late := B.sideList true 1 0
  soon := B.sideList true 0 1
  right := B.sideList true 1024 0
  left := B.sideList true 0 1024
  one := B.sideList false 1048576 0
  one₁ := B.sideList false 1048577 0
  one₂ := B.sideList false 1049600 0
  one₃ := B.sideList false 1049601 0

/-- A step up, and then `g`. -/
noncomputable def ups (E E₁ E₂ E₃ : List Side) (g : Nat → Nat) (l u : Nat) : Nat :=
  larger (bif B.column (l + 1) u then force (g u) fun G => Nat.add (larger (B.fresh E l u) (B.fresh E₁ l u)) G else 0)
    (bif B.column (l + 1) (u + 1) then force (g (u + 1)) fun G => Nat.add (larger (B.fresh E₂ l u) (B.fresh E₃ l u)) G else 0)

/-- An additional step, and then `g`. -/
noncomputable def turns (T : Lists) (g : Nat → Nat) (l u : Nat) : Nat :=
  larger (Nat.add (larger (B.fresh T.late l u) (B.fresh T.soon l u)) (g u))
    (larger (bif B.column l (u + 1) then Nat.add (B.fresh T.right l u) (g (u + 1)) else 0) (bif Nat.ble 1 u && B.column l (u - 1) then Nat.add (B.fresh T.left l u) (g (u - 1)) else 0))

/-- **All edges that are still new** after a place on level `l` with `k` levels between it and the last one, without an additional step. -/
noncomputable def plain (T : Lists) : Nat → Nat → Nat → Nat
  | 0, _, _ => 0
  | k + 1, l, u => B.ups T.up T.up₁ T.up₂ T.up₃ (plain T k (l + 1)) l u

/-- The same with at most one additional step. -/
noncomputable def bent (T : Lists) : Nat → Nat → Nat → Nat
  | 0, l, u => B.turns T (plain B T 0 l) l u
  | k + 1, l, u => larger (B.ups T.up T.up₁ T.up₂ T.up₃ (bent T k (l + 1)) l u) (B.turns T (plain B T (k + 1) l) l u)

/-- The largest value of a list. -/
noncomputable def largest (l : List Nat) : Nat := l.foldr larger 0

/-- **The units of all edges close to a curve**, for the curve that has most of them. -/
noncomputable def most : Nat := largest ((cols B.d 0).map fun u => B.ups B.lists.one B.lists.one₁ B.lists.one₂ B.lists.one₃ (B.bent B.lists (B.d - 2) 1) 0 u)

/-! ## The program -/

/-- The numbers of all columns of level `l`, with the numbers `A` of level `l + 1`. -/
noncomputable def row (g : Nat → Nat → Nat) (l : Nat) (k : List Nat → γ) : γ := each (fun u k => force (g l u) k) (cols B.d l) k

/-- `plain` and `bent` for level `d - 1 - n`. -/
noncomputable def tables (T : Lists) (n : Nat) : (List Nat → List Nat → γ) → γ :=
  n.rec (fun k => force (B.d - 1) fun l => B.row (fun _ _ => 0) l fun A => B.row (fun l u => B.turns T (look l A) l u) l fun A' => k A A') fun n more k => more fun A A' =>
    force (B.d - 1 - n) fun l' => force (l' - 1) fun l => B.row (fun l u => B.ups T.up T.up₁ T.up₂ T.up₃ (look l' A) l u) l fun C =>
      B.row (fun l u => larger (B.ups T.up T.up₁ T.up₂ T.up₃ (look l' A') l u) (B.turns T (look l C) l u)) l fun C' => k C C'

/-- The lists of new edges, each once. -/
noncomputable def listsIn (k : Lists → γ) : γ :=
  each (fun v k => force (B.enc v) k) B.nearby fun near => each (fun v k => k v) (codes near) fun C =>
  let get (old : Bool) (δ δ' : Nat) (k : List Side → γ) : γ := sift (sideIn near old δ δ') keep C k
  get true 1048576 0 fun a => get true 1048577 0 fun a₁ => get true 1049600 0 fun a₂ => get true 1049601 0 fun a₃ =>
  get true 1 0 fun b => get true 0 1 fun b₁ => get true 1024 0 fun b₂ => get true 0 1024 fun b₃ =>
  get false 1048576 0 fun c => get false 1048577 0 fun c₁ => get false 1049600 0 fun c₂ => get false 1049601 0 fun c₃ => k ⟨a, a₁, a₂, a₃, b, b₁, b₂, b₃, c, c₁, c₂, c₃⟩

/-- **The program.** -/
noncomputable def run (k : Nat → γ) : γ := B.listsIn fun T => B.tables T (B.d - 2) fun _ A' =>
  B.row (fun l u => B.ups T.one T.one₁ T.one₂ T.one₃ (look 1 A') l u) 0 fun M => force (largest M) k
end Tube
end LerProof.Memory.Ways
