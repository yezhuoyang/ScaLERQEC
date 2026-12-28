import LerProof.WindowMoments
import LerProof.SoundTrellis
import LerProof.SoundLines
/-!
# The sums over all runs and gaps, in the kernel

For a graph in layers this computes the two sums of `Paths.sums_floor`, `total` with the weights `once` and `moment`, with a
factor `Y = 2 ^ y` for each layer in a run.  The kernel is slow with lists and fast with large numbers, so

* the path sums from a node to all nodes behind it are one number, with a lane of `L` bits for each node: the path sums of a node
  come from those of its neighbours by one multiplication for each arc.  The nodes are numbered from the end, so that the low bits
  of these numbers differ: the kernel finds numbers in its tables by their low bits.  A lane is read in two steps, by a block of
  `2 ^ μ` lanes: the kernel keeps all results, and with this there are few large ones;
* the four sums from a node on, for the two weights and for groups that begin with a run or with a gap, are one number with four
  fields of `A` bits.

`roomOk` is what makes the lanes and fields wide enough, and the digits to the base `Y` readable: with at most `2 ^ δ` for the
sum of the numbers of the arcs that leave a node, and fewer than `2 ^ μ` nodes in a layer, no sum is larger than
`2 ^ (n (max (δ (j + 1)) (s + 1) + μ))` for `n` layers, see `total_le`.

* `sweep_sound`: what the sweep hands on are the sums, and their digits can be read.
-/
namespace LerProof
open DecoderProof
namespace Paths
open Trellis (Arc strict strict_eq)

/-- A layer for the kernel: for each node where it begins the arcs from there, as pairs of a slot and the end. -/
abbrev Fan := List (Nat × List (Nat × Nat))

/-- The nodes where a layer begins. -/
noncomputable def tails (G : Fan) : List Nat := List.rec List.nil (fun g _ ih => List.cons g.1 ih) G

theorem tails_eq (G : Fan) : tails G = G.map (·.1) := by
  induction G with
  | nil => rfl
  | cons g G ih => rw [List.map_cons, ← ih]; rfl

/-- The nodes where some layers begin. -/
noncomputable def front (fin : Nat) (Gs : List Fan) : List Nat := List.rec (List.cons fin List.nil) (fun G _ _ => tails G) Gs

def arcsFrom (G : Fan) : List Arc := G.flatMap fun g => g.2.map fun a => ⟨a.1, g.1, a.2⟩

/-- The layers in the form of `WindowMoments`. -/
noncomputable def layers (fin : Nat) : List Fan → List Layer
  | [] => []
  | G :: Gs => (front fin Gs, arcsFrom G) :: layers fin Gs

theorem layers_length (fin : Nat) (Gs : List Fan) : (layers fin Gs).length = Gs.length := by
  induction Gs with
  | nil => rfl
  | cons G Gs ih => rw [layers, List.length_cons, List.length_cons, ih]

/-! ## The functions of the kernel -/

/-- What is kept of a node in front of some layers: its path sums to itself and to all nodes behind, and the four sums. -/
inductive Head where
  | mk (v row acc : Nat)

/-- What is kept of the nodes behind: the place of the block and of the lane in it, `2 ^ (s t)` for `t` layers up to the node, and the four sums from there on
at the places where they are needed, those of groups that begin with a gap times `Y ^ t`. -/
inductive Behind where
  | nil
  | cons (base off g a b c d : Nat) (rest : Behind)

/-- The path sums that are kept of node `h`. -/
noncomputable def look (St : List Head) (h : Nat) : Nat :=
  List.rec 0 (fun n _ ih => Head.rec (fun v row _ => if! (Nat.beq v h) then row else ih) n) St

/-- The path sums of a node from its arcs. -/
noncomputable def rowOf (q : Nat → Nat) (St : List Head) (as : List (Nat × Nat)) : Nat :=
  List.rec 0 (fun a _ ih => Nat.add (Nat.mul (q a.1) (look St a.2)) ih) as

/-- The part of one node behind: the path sum is `x`, and `p` is its power `j`. -/
noncomputable def cell (x g a b c d p : Nat) : Nat :=
  Nat.add (Nat.add (Nat.mul x a) b) (Nat.add (Nat.mul (Nat.mul p x) c) (Nat.mul (Nat.succ (Nat.div g p)) d))

/-- The four sums of a node from its path sums. -/
noncomputable def dot (j two block row : Nat) (V : Behind) : Nat :=
  Behind.rec 0 (fun base off g a b c d _ ih =>
    (fun x => if! (Nat.beq x 0) then ih else (Nat.add ih (cell x g a b c d (Nat.pow x j)))) (Nat.mod (Nat.shiftRight (Nat.mod (Nat.shiftRight row base) block) off) two)) V

/-- The nodes where a layer begins. -/
noncomputable def headsOf (q : Nat → Nat) (j L two block : Nat) (St : List Head) (V : Behind) (G : Fan) : (List Head → Bool) → Bool :=
  List.rec (fun k => k List.nil)
    (fun g _ ih k => strict (rowOf q St g.2) (fun row => strict (dot j two block row V) (fun acc =>
      strict (Nat.add (Nat.shiftLeft 1 (Nat.mul L g.1)) row) (fun row' => ih (fun St' => k (List.cons (Head.mk g.1 row' acc) St')))))) G

/-- The nodes behind, one layer further on. -/
noncomputable def moved (Y two : Nat) (V : Behind) : (Behind → Bool) → Bool :=
  Behind.rec (fun k => k Behind.nil)
    (fun base off g a b c d _ ih k => strict (Nat.mul g two) (fun g' => strict (Nat.mul a Y) (fun a' =>
      strict (Nat.mul c Y) (fun c' => ih (fun V' => k (Behind.cons base off g' a' b c' d V')))))) V

/-- Field `i` of the four sums. -/
noncomputable def field (A i acc : Nat) : Nat := Nat.mod (Nat.shiftRight acc (Nat.mul i A)) (Nat.pow 2 A)

/-- The nodes of the next layer in front of the others. -/
noncomputable def joined (Y two A L m : Nat) (St : List Head) (rest : Behind) : (Behind → Bool) → Bool :=
  List.rec (fun k => k rest)
    (fun n _ ih k => Head.rec (fun v _ acc =>
      strict (Nat.mul (field A 1 acc) Y) (fun a => strict (Nat.shiftLeft (field A 0 acc) A) (fun b =>
      strict (Nat.shiftLeft (Nat.mul (field A 3 acc) Y) (Nat.mul 2 A)) (fun c =>
      strict (Nat.shiftLeft (field A 2 acc) (Nat.mul 3 A)) (fun d =>
      strict (Nat.mul (Nat.mul L m) (Nat.div v m)) (fun base => strict (Nat.mul L (Nat.mod v m)) (fun off =>
        ih (fun V' => k (Behind.cons base off two a b c d V'))))))))) n) St

/-- All layers, from the end. -/
noncomputable def sweep (q : Nat → Nat) (j L m Y two A fin : Nat) (Gs : List Fan) : (List Head → Behind → Bool) → Bool :=
  List.rec
    (fun k => strict (Nat.add (Nat.add 1 (Nat.shiftLeft 1 A)) (Nat.add (Nat.shiftLeft 1 (Nat.mul 2 A)) (Nat.shiftLeft 1 (Nat.mul 3 A)))) (fun acc =>
      strict (Nat.shiftLeft 1 (Nat.mul L fin)) (fun row => k (List.cons (Head.mk fin row acc) List.nil) Behind.nil)))
    (fun G _ ih k => ih (fun St V => moved Y two V (fun rest => joined Y two A L m St rest (fun V' =>
      strict (Nat.pow 2 L) (fun lane => strict (Nat.pow 2 (Nat.mul L m)) (fun block =>
        headsOf q j L lane block St V' G (fun St' => k St' V'))))))) Gs

/-- The sums of the first node of the list, if it is the start. -/
noncomputable def atStart (A start : Nat) (k : Nat → Nat → Bool) (St : List Head) (_ : Behind) : Bool :=
  List.rec false (fun n _ _ => Head.rec (fun v _ acc =>
    if! (Nat.beq v start) then (strict (Nat.add (field A 0 acc) (field A 1 acc)) (fun J =>
      strict (Nat.add (field A 2 acc) (field A 3 acc)) (fun K => k J K))) else false) n) St

/-- The length of a list. -/
noncomputable def len {α : Type} (l : List α) : Nat := List.rec 0 (fun _ _ ih => Nat.succ ih) l

/-- `l` in front of `t`. -/
noncomputable def onto (l t : List Nat) : List Nat := List.rec t (fun a _ ih => List.cons a ih) l

/-- All nodes from the start on. -/
noncomputable def nodes (fin : Nat) (Gs : List Fan) : List Nat :=
  List.rec (List.cons fin List.nil) (fun G _ ih => onto (tails G) ih) Gs

/-- The arcs from a node have the numbers of at most `2 ^ δ` together, and the layers have fewer than `2 ^ μ` nodes. -/
noncomputable def narrow (q : Nat → Nat) (δ μ fin : Nat) (Gs : List Fan) : Bool :=
  List.rec true (fun G Gs ih => if! (Nat.blt (len (front fin Gs)) (Nat.pow 2 μ)) then
    (List.rec ih (fun g _ ihg => if! (Nat.ble (List.rec 0 (fun a _ s => Nat.add (q a.1) s) g.2) (Nat.pow 2 δ)) then ihg else false) G)
    else false) Gs

/-- The numbers go down, from below `s`. -/
noncomputable def downOk : List Nat → Nat → Bool :=
  List.rec (fun _ => true) (fun r _ ih s => if! (Nat.blt r s) then ih r else false)

/-- The room that the sums need, and the nodes are different. -/
noncomputable def roomOk (q : Nat → Nat) (j s y δ μ start fin : Nat) (Gs : List Fan) : Bool :=
  if! (downOk (nodes fin Gs) (Nat.succ start)) then
  (if! (Nat.blt (Nat.succ (Nat.mul (len Gs) (Nat.add (Nat.mul δ (Nat.succ j)) μ))) y) then
  (if! (Nat.blt (Nat.succ (Nat.mul (len Gs) (Nat.add (Nat.succ s) μ))) y) then
    (narrow q δ μ fin Gs) else false) else false) else false

/-- The sums, handed on to `k`. -/
noncomputable def sums (q : Nat → Nat) (j s y δ μ start fin : Nat) (Gs : List Fan) (k : Nat → Nat → Bool) : Bool :=
  strict (Nat.mul y (Nat.succ (len Gs))) (fun A => strict (Nat.add (Nat.mul (len Gs) (Nat.succ δ)) μ) (fun L =>
    strict j (fun j => strict (Nat.pow 2 y) (fun Y => strict (Nat.pow 2 s) (fun two =>
      strict (Nat.pow 2 μ) (fun m => sweep q j L m Y two A fin Gs (atStart A start k)))))))

/-! ## Bounds for the sums -/

theorem down_sound {l : List Nat} {s : Nat} (h : downOk l s = true) : l.Nodup ∧ ∀ r ∈ l, r < s := by
  induction l generalizing s with
  | nil => exact ⟨.nil, nofun⟩
  | cons r l ih =>
    obtain ⟨lt, rest⟩ := test_iff.1 (show (if! (Nat.blt r s) then downOk l r else false) = true from h)
    have lt : r < s := Eq.mp Nat.blt_eq lt
    obtain ⟨nodup, below⟩ := ih rest
    exact ⟨List.nodup_cons.2 ⟨fun mem => Nat.lt_irrefl _ (below r mem), nodup⟩,
      List.forall_mem_cons.2 ⟨lt, fun r' hr' => Nat.lt_trans (below r' hr') lt⟩⟩

theorem len_eq {α : Type} (l : List α) : len l = l.length := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.length_cons, ← ih]; rfl

theorem onto_eq (l t : List Nat) : onto l t = l ++ t := by
  induction l with
  | nil => rfl
  | cons a l ih => rw [List.cons_append, ← ih]; rfl

section
variable {q : Nat → Nat}

theorem ways_le {D : Nat} {ls : List (List Arc)} (out : ∀ A ∈ ls, ∀ u, (nsum A fun a => if a.tail = u then q a.slot else 0) ≤ D)
    (u x : Nat) : ways q ls u x ≤ D ^ ls.length := by
  induction ls generalizing u with
  | nil => rw [ways, List.length_nil, Nat.pow_zero]; split <;> decide
  | cons A ls ih =>
    obtain ⟨here, out⟩ := List.forall_mem_cons.1 out
    rw [ways, List.length_cons, Nat.pow_succ]
    refine Nat.le_trans (nsum_le (g := fun a => D ^ ls.length * if a.tail = u then q a.slot else 0) fun a _ => ?_) ?_
    · split
      · rw [Nat.mul_comm]; exact Nat.mul_le_mul_right _ (ih out _)
      · exact Nat.zero_le _
    · rw [nsum_mul]; exact Nat.mul_le_mul_left _ (here u)

theorem spot_range {Ls : List Layer} {p : Nat × Nat} (hp : p ∈ spots Ls) : 1 ≤ p.1 ∧ p.1 ≤ Ls.length := by
  induction Ls generalizing p with
  | nil => cases hp
  | cons L Ls ih =>
    rw [spots] at hp
    rcases List.mem_append.1 hp with h | h
    · obtain ⟨v, _, rfl⟩ := List.mem_map.1 h; exact ⟨Nat.le_refl _, by rw [List.length_cons]; exact Nat.succ_le_succ (Nat.zero_le _)⟩
    · obtain ⟨p', hp', rfl⟩ := List.mem_map.1 h
      have := ih hp'
      exact ⟨Nat.succ_le_succ (Nat.zero_le _), Nat.succ_le_succ this.2⟩

theorem spots_le {E M : Nat} {Ls : List Layer} (small : ∀ L ∈ Ls, L.1.length < M) :
    (nsum (spots Ls) fun p => E ^ p.1 * (E * M) ^ (Ls.length - p.1)) + E ^ Ls.length ≤ (E * M) ^ Ls.length := by
  induction Ls with
  | nil => exact Nat.le_refl _
  | cons L Ls ih =>
    obtain ⟨here, small⟩ := List.forall_mem_cons.1 small
    have ih := Nat.mul_le_mul_left E (ih small)
    rw [spots, nsum_append, nsum_map, nsum_map, List.length_cons]
    have first : (nsum L.1 fun _ => E ^ 1 * (E * M) ^ (Ls.length + 1 - 1)) = L.1.length * (E * (E * M) ^ Ls.length) := by
      rw [Nat.pow_one, Nat.add_sub_cancel]
      generalize E * (E * M) ^ Ls.length = c
      clear here
      induction L.1 with
      | nil => rw [nsum, List.length_nil, Nat.zero_mul]
      | cons a l ih => rw [nsum, ih, List.length_cons, Nat.succ_mul, Nat.add_comm]
    have rest : (nsum (spots Ls) fun p => E ^ (p.1 + 1) * (E * M) ^ (Ls.length + 1 - (p.1 + 1)))
        = E * nsum (spots Ls) fun p => E ^ p.1 * (E * M) ^ (Ls.length - p.1) := by
      rw [← nsum_mul]
      refine nsum_congr fun p _ => ?_
      rw [Nat.pow_succ, Nat.add_sub_add_right, Nat.mul_comm _ E, Nat.mul_assoc]
    rw [first, rest, Nat.pow_succ (m := Ls.length), Nat.pow_succ (n := E * M) (m := Ls.length)]
    rw [Nat.mul_add] at ih
    have goal : L.1.length * (E * (E * M) ^ Ls.length) + E * (E * M) ^ Ls.length ≤ (E * M) ^ Ls.length * (E * M) := by
      rw [← Nat.succ_mul, ← Nat.mul_assoc, Nat.mul_comm ((E * M) ^ Ls.length), Nat.mul_comm E M]
      exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ here)
    rw [Nat.mul_comm (E ^ Ls.length) E]
    omega

/-- **No sum is large.** -/
theorem total_le {fin D E M : Nat} {w : Bool → Nat → Nat → Nat} (weights : ∀ m t x, 1 ≤ t → x ≤ D ^ t → w m t x ≤ E ^ t)
    {Ls : List Layer} (out : ∀ A ∈ arcsOf Ls, ∀ u, (nsum A fun a => if a.tail = u then q a.slot else 0) ≤ D)
    (small : ∀ L ∈ Ls, L.1.length < M) (u : Nat) (m : Bool) : total q fin w Ls u m ≤ (E * M) ^ Ls.length := by
  have gen (n : Nat) : ∀ Ls : List Layer, Ls.length ≤ n → (∀ A ∈ arcsOf Ls, ∀ u, (nsum A fun a => if a.tail = u then q a.slot else 0) ≤ D) →
      (∀ L ∈ Ls, L.1.length < M) → ∀ u m, total q fin w Ls u m ≤ (E * M) ^ Ls.length := by
    induction n with
    | zero =>
      intro Ls hn _ _ u m
      rw [List.length_eq_zero_iff.1 (Nat.le_zero.1 hn), total_nil, List.length_nil, Nat.pow_zero]; split <;> decide
    | succ n ih =>
      intro Ls hn out small u m
      cases Ls with
      | nil => rw [total_nil, List.length_nil, Nat.pow_zero]; split <;> decide
      | cons L Ls =>
        rw [total_cons]
        refine Nat.le_trans (nsum_le fun p hp => ?_) (Nat.le_trans (Nat.le_add_right _ _) (spots_le (E := E) small))
        obtain ⟨one, le⟩ := spot_range hp
        refine Nat.mul_le_mul (weights _ _ _ one ?_) ?_
        · refine Nat.le_trans (ways_le (fun A hA => out A (List.mem_of_mem_take hA)) _ _) ?_
          rw [List.length_take, arcsOf, List.length_map, Nat.min_eq_left le]; exact Nat.le_refl _
        · rw [← List.length_drop]
          refine ih _ (by rw [List.length_drop, List.length_cons] at *; omega) (fun A hA => ?_) (fun L' hL => small L' (List.mem_of_mem_drop hL)) _ _
          rw [arcsOf, List.map_drop] at hA; exact out A (List.mem_of_mem_drop hA)
  exact gen _ Ls (Nat.le_refl _) out small u m

theorem spots_count {M : Nat} {Ls : List Layer} (small : ∀ L ∈ Ls, L.1.length < M) : (spots Ls).length ≤ Ls.length * M := by
  induction Ls with
  | nil => exact Nat.zero_le _
  | cons L Ls ih =>
    obtain ⟨here, small⟩ := List.forall_mem_cons.1 small
    have := ih small
    rw [spots, List.length_append, List.length_map, List.length_map, List.length_cons, Nat.succ_mul]; omega

theorem nsum_const {α : Type} {l : List α} {f : α → Nat} {c : Nat} (h : ∀ a ∈ l, f a ≤ c) : nsum l f ≤ l.length * c := by
  induction l with
  | nil => exact Nat.zero_le _
  | cons a l ih =>
    obtain ⟨here, h⟩ := List.forall_mem_cons.1 h
    have := ih h
    rw [nsum, List.length_cons, Nat.succ_mul]; omega

/-- The path sums of a node, all together. -/
theorem row_le {D M : Nat} (hD : 1 ≤ D) {Ls : List Layer} (out : ∀ A ∈ arcsOf Ls, ∀ u, (nsum A fun a => if a.tail = u then q a.slot else 0) ≤ D)
    (small : ∀ L ∈ Ls, L.1.length < M) (u : Nat) :
    (nsum (spots Ls) fun p => ways q ((arcsOf Ls).take p.1) u p.2) ≤ Ls.length * M * D ^ Ls.length := by
  refine Nat.le_trans (nsum_const (c := D ^ Ls.length) fun p hp => ?_) (Nat.mul_le_mul_right _ (spots_count small))
  refine Nat.le_trans (ways_le (fun A hA => out A (List.mem_of_mem_take hA)) _ _) (Nat.pow_le_pow_right hD ?_)
  rw [List.length_take, arcsOf, List.length_map]; exact Nat.min_le_right _ _

end

/-! ## What the sweep computes -/

section
variable (q : Nat → Nat) (fin j s Y : Nat)

abbrev firstW : Bool → Nat → Nat → Nat := marks Y once
abbrev secondW : Bool → Nat → Nat → Nat := marks Y (moment j s)

/-- The path sums to the nodes behind, in lanes. -/
def lanes (T : Nat) (Ls : List Layer) (u : Nat) : Nat := nsum (spots Ls) fun p => ways q ((arcsOf Ls).take p.1) u p.2 * T ^ p.2

/-- The four sums, in fields. -/
def four (B a b c d : Nat) : Nat := a + b * B + (c * (B * B) + d * (B * B * B))

noncomputable def headAt (T B : Nat) (Gs : List Fan) (v : Nat) : Head :=
  .mk v (T ^ v + lanes q T (layers fin Gs) v)
    (four B (total q fin (firstW Y) (layers fin Gs) v true) (total q fin (firstW Y) (layers fin Gs) v false)
      (total q fin (secondW j s Y) (layers fin Gs) v true) (total q fin (secondW j s Y) (layers fin Gs) v false))

/-- The nodes behind, from what is kept of each. -/
def behindOf {α : Type} (base off g a b c d : α → Nat) : List α → Behind
  | [] => .nil
  | p :: l => .cons (base p) (off p) (g p) (a p) (b p) (c p) (d p) (behindOf base off g a b c d l)

def behindAt (L m B : Nat) (Ls : List Layer) (l : List (Nat × Nat)) : Behind :=
  behindOf (fun p => L * m * (p.2 / m)) (fun p => L * (p.2 % m)) (fun p => 2 ^ (s * p.1))
    (fun p => total q fin (firstW Y) (Ls.drop p.1) p.2 false * Y ^ p.1) (fun p => total q fin (firstW Y) (Ls.drop p.1) p.2 true * B)
    (fun p => total q fin (secondW j s Y) (Ls.drop p.1) p.2 false * Y ^ p.1 * (B * B))
    (fun p => total q fin (secondW j s Y) (Ls.drop p.1) p.2 true * (B * B * B)) l

variable {q fin j s Y}

theorem behindOf_congr {α : Type} {base off g a b c d base' off' g' a' b' c' d' : α → Nat} {l : List α}
    (h : ∀ p ∈ l, base p = base' p ∧ off p = off' p ∧ g p = g' p ∧ a p = a' p ∧ b p = b' p ∧ c p = c' p ∧ d p = d' p) :
    behindOf base off g a b c d l = behindOf base' off' g' a' b' c' d' l := by
  induction l with
  | nil => rfl
  | cons p l ih =>
    obtain ⟨⟨e₀, e₁, e₂, e₃, e₄, e₅, e₆⟩, h⟩ := List.forall_mem_cons.1 h
    rw [behindOf, behindOf, ih h, e₀, e₁, e₂, e₃, e₄, e₅, e₆]

/-- One step of the sums. -/
theorem dot_eq {α : Type} (l : List α) (two block row : Nat) (x base off g a b c d : α → Nat)
    (hx : ∀ p ∈ l, (row >>> base p % block) >>> off p % two = x p) :
    dot j two block row (behindOf base off g a b c d l) = nsum l fun p => if x p = 0 then 0 else
      x p * a p + b p + (x p ^ (j + 1) * c p + (g p / x p ^ j + 1) * d p) := by
  induction l with
  | nil => rfl
  | cons p l ih =>
    obtain ⟨hp, hx⟩ := List.forall_mem_cons.1 hx
    show (if! (Nat.beq ((row >>> base p % block) >>> off p % two) 0) then (dot j two block row (behindOf base off g a b c d l)) else
      (Nat.add (dot j two block row (behindOf base off g a b c d l)) (cell ((row >>> base p % block) >>> off p % two) (g p) (a p) (b p)
        (c p) (d p) (Nat.pow ((row >>> base p % block) >>> off p % two) j))) : Nat) = _
    rw [ih hx, hp, choose_eq, nsum]
    split
    · next h => rw [if_pos (Nat.eq_of_beq_eq_true h), Nat.zero_add]
    · next h =>
      have h : x p ≠ 0 := fun e => h (by rw [e]; rfl)
      rw [if_neg h]
      show _ + (x p * a p + b p + (x p ^ j * x p * c p + (g p / x p ^ j + 1) * d p)) = _
      rw [Nat.add_comm, Nat.pow_succ]

theorem total_first {L : Layer} {Ls : List Layer} (u : Nat) :
    total q fin (firstW Y) (L :: Ls) u true = nsum (spots (L :: Ls)) (fun p =>
        ways q ((arcsOf (L :: Ls)).take p.1) u p.2 * (total q fin (firstW Y) ((L :: Ls).drop p.1) p.2 false * Y ^ p.1)) ∧
      total q fin (firstW Y) (L :: Ls) u false = nsum (spots (L :: Ls)) (fun p =>
        (if ways q ((arcsOf (L :: Ls)).take p.1) u p.2 = 0 then 0 else 1) * total q fin (firstW Y) ((L :: Ls).drop p.1) p.2 true) := by
  constructor
  · rw [total_cons]
    refine nsum_congr fun p _ => ?_
    show ways q _ u p.2 * Y ^ p.1 * _ = _
    rw [Nat.mul_assoc, Nat.mul_comm (Y ^ p.1)]; rfl
  · rw [total_cons]; exact nsum_congr fun p _ => rfl

theorem total_second {L : Layer} {Ls : List Layer} (u : Nat) :
    total q fin (secondW j s Y) (L :: Ls) u true = nsum (spots (L :: Ls)) (fun p =>
        ways q ((arcsOf (L :: Ls)).take p.1) u p.2 ^ (j + 1) * (total q fin (secondW j s Y) ((L :: Ls).drop p.1) p.2 false * Y ^ p.1)) ∧
      total q fin (secondW j s Y) (L :: Ls) u false = nsum (spots (L :: Ls)) (fun p =>
        (if ways q ((arcsOf (L :: Ls)).take p.1) u p.2 = 0 then 0 else 2 ^ (s * p.1) / ways q ((arcsOf (L :: Ls)).take p.1) u p.2 ^ j + 1)
          * total q fin (secondW j s Y) ((L :: Ls).drop p.1) p.2 true) := by
  constructor
  · rw [total_cons]
    refine nsum_congr fun p _ => ?_
    show ways q _ u p.2 ^ (j + 1) * Y ^ p.1 * _ = _
    rw [Nat.mul_assoc, Nat.mul_comm (Y ^ p.1)]; rfl
  · rw [total_cons]; exact nsum_congr fun p _ => rfl

/-- The path sums of a node are sums over its arcs. -/
theorem ways_fan {G : Fan} (distinct : (tails G).Nodup) {g : Nat × List (Nat × Nat)} (hg : g ∈ G) (ls : List (List Arc)) (x : Nat) :
    ways q (arcsFrom G :: ls) g.1 x = nsum g.2 fun a => q a.1 * ways q ls a.2 x := by
  rw [ways, arcsFrom, nsum_flatMap]
  rw [tails_eq] at distinct
  have each (h : Nat × List (Nat × Nat)) :
      (nsum (h.2.map fun a => (⟨a.1, h.1, a.2⟩ : Arc)) fun a => if a.tail = g.1 then q a.slot * ways q ls a.head x else 0)
        = if h.1 = g.1 then nsum h.2 (fun a => q a.1 * ways q ls a.2 x) else 0 := by
    rw [nsum_map]
    split
    · rfl
    · exact nsum_zero _
  rw [nsum_congr fun h _ => each h]
  induction G with
  | nil => cases hg
  | cons h G ih =>
    obtain ⟨no, distinct⟩ := List.nodup_cons.1 distinct
    rw [nsum]
    rcases List.mem_cons.1 hg with rfl | hg
    · have rest : (nsum G fun h => if h.1 = g.1 then nsum h.2 (fun a => q a.1 * ways q ls a.2 x) else 0) = 0 :=
        (nsum_congr fun h' hh => if_neg fun e => no (by
          show g.1 ∈ _; rw [← e]; exact List.mem_map_of_mem (f := fun x => x.1) hh)).trans (nsum_zero _)
      rw [if_pos rfl, rest, Nat.add_zero]
    · rw [if_neg, Nat.zero_add]
      · exact ih distinct hg
      · intro e; exact no (by show h.1 ∈ _; rw [e]; exact List.mem_map_of_mem (f := fun x => x.1) hg)

/-- The path sums of a node that is kept. -/
theorem look_eq (T B : Nat) (Gs : List Fan) (vs : List Nat) {h : Nat} (hh : h ∈ vs) :
    look (vs.map (headAt q fin j s Y T B Gs)) h = T ^ h + lanes q T (layers fin Gs) h := by
  induction vs with
  | nil => cases hh
  | cons v vs ih =>
    show (if! (Nat.beq v h) then _ else look (vs.map (headAt q fin j s Y T B Gs)) h : Nat) = _
    rw [choose_eq]
    split
    · next e => rw [Nat.eq_of_beq_eq_true e]
    · next e => exact ih ((List.mem_cons.1 hh).resolve_left fun x => e (by rw [x]; exact Nat.beq_refl v))

theorem nsum_one {l : List Nat} (nodup : l.Nodup) {h : Nat} (hh : h ∈ l) (f : Nat → Nat) :
    (nsum l fun x => if h = x then f x else 0) = f h := by
  induction l with
  | nil => cases hh
  | cons a l ih =>
    obtain ⟨no, nodup⟩ := List.nodup_cons.1 nodup
    rw [nsum]
    rcases List.mem_cons.1 hh with rfl | hh
    · rw [if_pos rfl, nsum_congr (g := fun _ => 0) fun x hx => if_neg fun e => no (by rw [e]; exact hx), nsum_zero, Nat.add_zero]
    · rw [if_neg fun e => no (by rw [← e]; exact hh), ih nodup hh, Nat.zero_add]

/-- The path sums of the nodes of the next layer, with the arcs that lead there. -/
theorem rowOf_eq (T B : Nat) {G : Fan} {Gs : List Fan} (distinct : (tails G).Nodup) (next : (front fin Gs).Nodup)
    {g : Nat × List (Nat × Nat)} (hg : g ∈ G) (heads : ∀ a ∈ g.2, a.2 ∈ front fin Gs) :
    rowOf q ((front fin Gs).map (headAt q fin j s Y T B Gs)) g.2 = lanes q T (layers fin (G :: Gs)) g.1 := by
  have gen (as : List (Nat × Nat)) (heads : ∀ a ∈ as, a.2 ∈ front fin Gs) :
      rowOf q ((front fin Gs).map (headAt q fin j s Y T B Gs)) as
        = nsum (spots (layers fin (G :: Gs))) fun p =>
          (nsum as fun a => q a.1 * ways q ((arcsOf (layers fin (G :: Gs))).take p.1).tail a.2 p.2) * T ^ p.2 := by
    induction as with
    | nil =>
      show 0 = _
      rw [nsum_congr (g := fun _ => 0) fun p _ => by rw [nsum, Nat.zero_mul], nsum_zero]
    | cons a as ih =>
      show q a.1 * look _ a.2 + rowOf q _ as = _
      rw [ih fun b hb => heads b (List.mem_cons_of_mem _ hb), look_eq T B Gs _ (heads a List.mem_cons_self)]
      have own : T ^ a.2 + lanes q T (layers fin Gs) a.2
          = nsum (spots (layers fin (G :: Gs))) fun p => ways q ((arcsOf (layers fin (G :: Gs))).take p.1).tail a.2 p.2 * T ^ p.2 := by
        rw [layers, spots, nsum_append, nsum_map, nsum_map]
        congr 1
        rw [← nsum_one next (heads a List.mem_cons_self) fun x => T ^ x]
        refine nsum_congr fun x _ => ?_
        show _ = (if a.2 = x then 1 else 0) * T ^ x
        split
        · rw [Nat.one_mul]
        · rw [Nat.zero_mul]
      rw [own, ← nsum_mul, ← nsum_add]
      refine nsum_congr fun p _ => ?_
      rw [nsum, Nat.add_mul, Nat.mul_assoc]
  rw [gen g.2 heads, lanes]
  refine nsum_congr fun p hp => ?_
  obtain ⟨t, ht⟩ : ∃ t, p.1 = t + 1 := ⟨p.1 - 1, by have := (spot_range hp).1; omega⟩
  rw [ht]
  show _ = ways q (arcsFrom G :: (arcsOf (layers fin Gs)).take t) g.1 p.2 * _
  rw [ways_fan distinct hg]; rfl

/-! ### Fields -/

theorem fields {A a b c d : Nat} (ha : a < 2 ^ A) (hb : b < 2 ^ A) (hc : c < 2 ^ A) (hd : d < 2 ^ A) :
    field A 0 (four (2 ^ A) a b c d) = a ∧ field A 1 (four (2 ^ A) a b c d) = b ∧
      field A 2 (four (2 ^ A) a b c d) = c ∧ field A 3 (four (2 ^ A) a b c d) = d := by
  have pos : 0 < 2 ^ A := Nat.two_pow_pos A
  have at' (i acc : Nat) : field A i acc = acc / (2 ^ A) ^ i % 2 ^ A := by
    show acc >>> (i * A) % 2 ^ A = _
    rw [Nat.shiftRight_eq_div_pow, Nat.mul_comm, Nat.pow_mul]
  simp only [at', four]
  generalize 2 ^ A = B at *
  have horner : a + b * B + (c * (B * B) + d * (B * B * B)) = a + B * (b + B * (c + B * d)) := by grind
  have one {x r : Nat} (hx : x < B) : (x + B * r) / B = r := by
    rw [Nat.add_mul_div_left _ _ pos, Nat.div_eq_of_lt hx, Nat.zero_add]
  have low {x r : Nat} (hx : x < B) : (x + B * r) % B = x := by rw [Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt hx]
  rw [horner]
  refine ⟨?_, ?_, ?_, ?_⟩
  · rw [Nat.pow_zero, Nat.div_one, low ha]
  · rw [Nat.pow_one, one ha, low hb]
  · rw [show B ^ 2 = B * B from Nat.pow_two B, ← Nat.div_div_eq_div_mul, one ha, one hb, low hc]
  · rw [show B ^ 3 = B * B * B from by rw [Nat.pow_succ, Nat.pow_two], ← Nat.div_div_eq_div_mul, ← Nat.div_div_eq_div_mul,
      one ha, one hb, one hc, Nat.mod_eq_of_lt hd]

/-! ### The layers -/

theorem nsum_mul_right {α : Type} (l : List α) (c : Nat) (f : α → Nat) : nsum l (fun a => f a * c) = nsum l f * c := by
  rw [Nat.mul_comm, ← nsum_mul]; exact nsum_congr fun a _ => Nat.mul_comm _ _

theorem nsum_key {α : Type} {l : List α} {key : α → Nat} (nodup : (l.map key).Nodup) {a : α} (ha : a ∈ l) (f : α → Nat) :
    (nsum l fun p => if key p = key a then f p else 0) = f a := by
  induction l with
  | nil => cases ha
  | cons b l ih =>
    obtain ⟨no, nodup⟩ := List.nodup_cons.1 nodup
    rw [nsum]
    rcases List.mem_cons.1 ha with rfl | ha
    · rw [if_pos rfl, nsum_congr (g := fun _ => 0) fun x hx => if_neg fun e => no (by rw [← e]; exact List.mem_map_of_mem hx),
        nsum_zero, Nat.add_zero]
    · rw [if_neg fun e => no (by rw [e]; exact List.mem_map_of_mem ha), ih nodup ha, Nat.zero_add]

/-- A lane in a block. -/
theorem in_block (row L v : Nat) {m : Nat} (hm : 0 < m) :
    (row >>> (L * m * (v / m)) % 2 ^ (L * m)) >>> (L * (v % m)) % 2 ^ L = row >>> (L * v) % 2 ^ L := by
  have room : L * (v % m) + L ≤ L * m := by rw [← Nat.mul_succ]; exact Nat.mul_le_mul_left _ (Nat.mod_lt _ hm)
  have place : L * m * (v / m) + L * (v % m) = L * v := by rw [Nat.mul_assoc, ← Nat.mul_add, Nat.div_add_mod]
  refine Nat.eq_of_testBit_eq fun i => ?_
  simp only [Nat.testBit_mod_two_pow, Nat.testBit_shiftRight]
  by_cases h : i < L
  · rw [decide_eq_true h, decide_eq_true (show L * (v % m) + i < L * m by omega), Bool.true_and, Bool.true_and, Bool.true_and, ← place,
      Nat.add_assoc]
  · rw [decide_eq_false h, Bool.false_and, Bool.false_and]

/-- A lane is read as it was written. -/
theorem lane_read {L u : Nat} {Ls : List Layer} (nodup : ((spots Ls).map (·.2)).Nodup)
    (small : (nsum (spots Ls) fun p => ways q ((arcsOf Ls).take p.1) u p.2) < 2 ^ L) {p : Nat × Nat} (hp : p ∈ spots Ls) :
    lanes q (2 ^ L) Ls u >>> (L * p.2) % 2 ^ L = ways q ((arcsOf Ls).take p.1) u p.2 := by
  rw [Nat.shiftRight_eq_div_pow, Nat.pow_mul, lanes, digit _ _ _ small, nsum_key nodup hp]

theorem headsOf_eq {L m A : Nat} (hm : 0 < m) {G : Fan} {Gs : List Fan} (distinct : (tails G).Nodup) (heads : ∀ g ∈ G, ∀ a ∈ g.2, a.2 ∈ front fin Gs)
    (nodup : (front fin Gs ++ (spots (layers fin Gs)).map (·.2)).Nodup)
    (small : ∀ u, (nsum (spots (layers fin (G :: Gs))) fun p => ways q ((arcsOf (layers fin (G :: Gs))).take p.1) u p.2) < 2 ^ L)
    (k : List Head → Bool) :
    headsOf q j L (2 ^ L) (2 ^ (L * m)) ((front fin Gs).map (headAt q fin j s Y (2 ^ L) (2 ^ A) Gs))
      (behindAt q fin j s Y L m (2 ^ A) (layers fin (G :: Gs)) (spots (layers fin (G :: Gs)))) G k
      = k ((front fin (G :: Gs)).map (headAt q fin j s Y (2 ^ L) (2 ^ A) (G :: Gs))) := by
  have nodup' : ((spots (layers fin (G :: Gs))).map (·.2)).Nodup := by
    rw [layers, spots, List.map_append, List.map_map, List.map_map]
    simpa [Function.comp_def] using nodup
  have gen (G' : Fan) (sub : ∀ g ∈ G', g ∈ G) (k : List Head → Bool) :
      headsOf q j L (2 ^ L) (2 ^ (L * m)) ((front fin Gs).map (headAt q fin j s Y (2 ^ L) (2 ^ A) Gs))
        (behindAt q fin j s Y L m (2 ^ A) (layers fin (G :: Gs)) (spots (layers fin (G :: Gs)))) G' k
        = k ((tails G').map (headAt q fin j s Y (2 ^ L) (2 ^ A) (G :: Gs))) := by
    induction G' generalizing k with
    | nil => rfl
    | cons g G' ih =>
      have here := sub g List.mem_cons_self
      show strict (rowOf q _ g.2) (fun row => strict (dot j (2 ^ L) (2 ^ (L * m)) row _) (fun acc => strict (1 <<< (L * g.1) + row) (fun row' =>
        headsOf q j L (2 ^ L) (2 ^ (L * m)) _ _ G' (fun St' => k (Head.mk g.1 row' acc :: St'))))) = _
      rw [strict_eq, strict_eq, strict_eq, ih fun g hg => sub g (List.mem_cons_of_mem _ hg),
        rowOf_eq _ _ distinct (List.nodup_append.1 nodup).1 here (heads g here), behindAt,
        dot_eq (spots (layers fin (G :: Gs))) (2 ^ L) _ _ (fun p => ways q ((arcsOf (layers fin (G :: Gs))).take p.1) g.1 p.2) _ _ _ _ _ _ _
          (fun p hp => (in_block _ L p.2 hm).trans (lane_read nodup' (small g.1) hp))]
      show k (_ :: _) = k (headAt q fin j s Y (2 ^ L) (2 ^ A) (G :: Gs) g.1 :: _)
      rw [headAt, Nat.one_shiftLeft, Nat.pow_mul]
      congr 3
      rw [layers, (total_first (q := q) (fin := fin) (Y := Y) g.1).1, (total_first (q := q) (fin := fin) (Y := Y) g.1).2,
        (total_second (q := q) (fin := fin) (Y := Y) (j := j) (s := s) g.1).1,
        (total_second (q := q) (fin := fin) (Y := Y) (j := j) (s := s) g.1).2, four, ← nsum_mul_right, ← nsum_mul_right, ← nsum_mul_right,
        ← nsum_add, ← nsum_add, ← nsum_add]
      refine nsum_congr fun p _ => ?_
      split
      · next h => simp only [h, Nat.zero_mul, Nat.zero_add, Nat.zero_pow (Nat.succ_pos j)]
      · rw [Nat.one_mul]; simp only [Nat.mul_assoc]
  exact gen G (fun _ h => h) k

theorem moved_eq {α : Type} (two : Nat) (base off g a b c d : α → Nat) (l : List α) (k : Behind → Bool) :
    moved Y two (behindOf base off g a b c d l) k
      = k (behindOf base off (fun p => g p * two) (fun p => a p * Y) b (fun p => c p * Y) d l) := by
  induction l generalizing k with
  | nil => rfl
  | cons p l ih =>
    show strict (g p * two) (fun g' => strict (a p * Y) (fun a' => strict (c p * Y) (fun c' =>
      moved Y two (behindOf base off g a b c d l) (fun V' => k (Behind.cons (base p) (off p) g' a' (b p) c' (d p) V'))))) = _
    rw [strict_eq, strict_eq, strict_eq, ih]; rfl

theorem behindOf_map {α β : Type} (f : α → β) (base off g a b c d : β → Nat) (l : List α) :
    behindOf base off g a b c d (l.map f)
      = behindOf (fun p => base (f p)) (fun p => off (f p)) (fun p => g (f p)) (fun p => a (f p)) (fun p => b (f p)) (fun p => c (f p)) (fun p => d (f p)) l := by
  induction l with
  | nil => rfl
  | cons p l ih => rw [List.map_cons, behindOf, behindOf, ih]

/-- The fields are wide enough for the sums from the nodes in front of `Gs` on. -/
def Wide (q : Nat → Nat) (fin j s Y A : Nat) (Gs : List Fan) : Prop :=
  ∀ u m, total q fin (firstW Y) (layers fin Gs) u m < 2 ^ A ∧ total q fin (secondW j s Y) (layers fin Gs) u m < 2 ^ A

theorem joined_eq {L m A : Nat} {G : Fan} {Gs : List Fan} (wide : Wide q fin j s Y A Gs) (vs : List Nat) (l : List (Nat × Nat))
    (k : Behind → Bool) :
    joined Y (2 ^ s) A L m (vs.map (headAt q fin j s Y (2 ^ L) (2 ^ A) Gs)) (behindAt q fin j s Y L m (2 ^ A) (layers fin (G :: Gs)) l) k
      = k (behindAt q fin j s Y L m (2 ^ A) (layers fin (G :: Gs)) (vs.map (fun v => (1, v)) ++ l)) := by
  induction vs generalizing k with
  | nil => rfl
  | cons v vs ih =>
    show strict (field A 1 (four _ _ _ _ _) * Y) (fun a => strict (field A 0 (four _ _ _ _ _) <<< A) (fun b =>
      strict ((field A 3 (four _ _ _ _ _) * Y) <<< (2 * A)) (fun c => strict (field A 2 (four _ _ _ _ _) <<< (3 * A)) (fun d =>
      strict (L * m * (v / m)) (fun base => strict (L * (v % m)) (fun off =>
        joined Y (2 ^ s) A L m (vs.map _) _ (fun V' => k (Behind.cons base off (2 ^ s) a b c d V')))))))) = _
    obtain ⟨f₀, f₁, f₂, f₃⟩ := fields (wide v true).1 (wide v false).1 (wide v true).2 (wide v false).2
    rw [f₀, f₁, f₂, f₃, strict_eq, strict_eq, strict_eq, strict_eq, strict_eq, strict_eq, ih, List.map_cons, List.cons_append]
    show _ = k (Behind.cons _ _ _ _ _ _ _ _)
    have two : 2 ^ (2 * A) = 2 ^ A * 2 ^ A := by rw [Nat.two_mul, Nat.pow_add]
    have three : 2 ^ (3 * A) = 2 ^ A * 2 ^ A * 2 ^ A := by rw [show 3 * A = A + A + A by omega, Nat.pow_add, Nat.pow_add]
    simp only [Nat.shiftLeft_eq, two, three, Nat.mul_one, Nat.pow_one]
    rfl

/-- The heads of the arcs are nodes of the next layer, and the nodes of a layer are different. -/
def Fits (fin : Nat) : List Fan → Prop
  | [] => True
  | G :: Gs => (tails G).Nodup ∧ (∀ g ∈ G, ∀ a ∈ g.2, a.2 ∈ front fin Gs) ∧ Fits fin Gs

theorem nodes_eq (Gs : List Fan) : nodes fin Gs = front fin Gs ++ (spots (layers fin Gs)).map (·.2) := by
  induction Gs with
  | nil => rfl
  | cons G Gs ih =>
    show onto (tails G) (nodes fin Gs) = tails G ++ _
    rw [onto_eq, ih, layers, spots, List.map_append, List.map_map, List.map_map]
    simp [Function.comp_def]

/-- **The sweep** computes the path sums and the sums over the groups. -/
theorem sweep_eq {L m A : Nat} (hm : 0 < m) {Gs : List Fan} (fits : Fits fin Gs) (nodup : (nodes fin Gs).Nodup)
    (wide : ∀ Gs', Gs' <:+ Gs → Wide q fin j s Y A Gs')
    (small : ∀ Gs', Gs' <:+ Gs → ∀ u, (nsum (spots (layers fin Gs')) fun p => ways q ((arcsOf (layers fin Gs')).take p.1) u p.2) < 2 ^ L)
    (k : List Head → Behind → Bool) :
    sweep q j L m Y (2 ^ s) A fin Gs k = k ((front fin Gs).map (headAt q fin j s Y (2 ^ L) (2 ^ A) Gs))
      (behindAt q fin j s Y L m (2 ^ A) (layers fin Gs) (spots (layers fin Gs))) := by
  induction Gs generalizing k with
  | nil =>
    show strict (1 + 1 <<< A + (1 <<< (2 * A) + 1 <<< (3 * A))) (fun acc => strict (1 <<< (L * fin)) (fun row => k [Head.mk fin row acc] Behind.nil)) = _
    rw [strict_eq, strict_eq]
    show _ = k [headAt q fin j s Y (2 ^ L) (2 ^ A) [] fin] Behind.nil
    have two : 2 ^ (2 * A) = 2 ^ A * 2 ^ A := by rw [Nat.two_mul, Nat.pow_add]
    have three : 2 ^ (3 * A) = 2 ^ A * 2 ^ A * 2 ^ A := by rw [show 3 * A = A + A + A by omega, Nat.pow_add, Nat.pow_add]
    rw [headAt, layers, total_nil, total_nil, total_nil, total_nil, if_pos rfl, four, lanes, spots, nsum, Nat.add_zero, Nat.one_shiftLeft,
      Nat.one_shiftLeft, Nat.one_shiftLeft, Nat.one_shiftLeft, two, three, Nat.pow_mul]
    simp only [Nat.one_mul]
  | cons G Gs ih =>
    obtain ⟨distinct, heads, fits⟩ := fits
    have later : Gs <:+ G :: Gs := List.suffix_cons _ _
    have nodup' : (nodes fin Gs).Nodup := by
      rw [show nodes fin (G :: Gs) = onto (tails G) (nodes fin Gs) from rfl, onto_eq] at nodup
      exact (List.nodup_append.1 nodup).2.1
    show sweep q j L m Y (2 ^ s) A fin Gs (fun St V => moved Y (2 ^ s) V (fun rest => joined Y (2 ^ s) A L m St rest (fun V' =>
      strict (2 ^ L) (fun lane => strict (2 ^ (L * m)) (fun block => headsOf q j L lane block St V' G (fun St' => k St' V')))))) = _
    rw [ih fits nodup' (fun Gs' h => wide Gs' (h.trans later)) (fun Gs' h => small Gs' (h.trans later)), behindAt, moved_eq]
    have vals : behindOf (fun p : Nat × Nat => L * m * (p.2 / m)) (fun p => L * (p.2 % m)) (fun p => 2 ^ (s * p.1) * 2 ^ s)
        (fun p => total q fin (firstW Y) ((layers fin Gs).drop p.1) p.2 false * Y ^ p.1 * Y)
        (fun p => total q fin (firstW Y) ((layers fin Gs).drop p.1) p.2 true * 2 ^ A)
        (fun p => total q fin (secondW j s Y) ((layers fin Gs).drop p.1) p.2 false * Y ^ p.1 * (2 ^ A * 2 ^ A) * Y)
        (fun p => total q fin (secondW j s Y) ((layers fin Gs).drop p.1) p.2 true * (2 ^ A * 2 ^ A * 2 ^ A)) (spots (layers fin Gs))
        = behindAt q fin j s Y L m (2 ^ A) (layers fin (G :: Gs)) ((spots (layers fin Gs)).map fun p => (p.1 + 1, p.2)) := by
      rw [behindAt, behindOf_map]
      refine behindOf_congr fun p _ => ⟨rfl, rfl, ?_, ?_, rfl, ?_, rfl⟩
      · show _ = 2 ^ (s * (p.1 + 1)); rw [Nat.mul_succ, Nat.pow_add]
      · show _ = _ * Y ^ (p.1 + 1); rw [Nat.pow_succ, ← Nat.mul_assoc]; rfl
      · show _ = _ * Y ^ (p.1 + 1) * _; rw [Nat.pow_succ]
        show total q fin (secondW j s Y) ((layers fin Gs).drop p.1) p.2 false * _ * _ * _
          = total q fin (secondW j s Y) ((layers fin Gs).drop p.1) p.2 false * _ * _
        ac_rfl
    rw [vals, joined_eq (wide Gs later)]
    show strict (2 ^ L) _ = _
    rw [strict_eq]
    show strict (2 ^ (L * m)) _ = _
    rw [strict_eq]
    exact headsOf_eq hm distinct heads (by rw [← nodes_eq]; exact nodup') (small _ (List.suffix_refl _)) _

/-! ### The room -/

theorem out_le {G : Fan} {D : Nat} (distinct : (tails G).Nodup) (each : ∀ g ∈ G, (nsum g.2 fun a => q a.1) ≤ D) (u : Nat) :
    (nsum (arcsFrom G) fun a => if a.tail = u then q a.slot else 0) ≤ D := by
  rw [arcsFrom, nsum_flatMap, tails_eq] at *
  have at' (g : Nat × List (Nat × Nat)) : (nsum (g.2.map fun a => (⟨a.1, g.1, a.2⟩ : Arc)) fun a => if a.tail = u then q a.slot else 0)
      = if g.1 = u then nsum g.2 (fun a => q a.1) else 0 := by
    rw [nsum_map]
    split
    · rfl
    · exact nsum_zero _
  rw [nsum_congr fun g _ => at' g]
  induction G with
  | nil => exact Nat.zero_le _
  | cons g G ih =>
    obtain ⟨no, distinct⟩ := List.nodup_cons.1 distinct
    obtain ⟨here, each⟩ := List.forall_mem_cons.1 each
    rw [nsum]
    split
    · next e =>
      rw [nsum_congr (g := fun _ => 0) fun h hh => if_neg fun e' => no (by show g.1 ∈ _; rw [e, ← e']; exact List.mem_map_of_mem (f := fun x => x.1) hh),
        nsum_zero, Nat.add_zero]
      exact here
    · rw [Nat.zero_add]; exact ih distinct each

theorem narrow_sound {δ μ : Nat} {Gs : List Fan} (h : narrow q δ μ fin Gs = true) (fits : Fits fin Gs) :
    (∀ A ∈ arcsOf (layers fin Gs), ∀ u, (nsum A fun a => if a.tail = u then q a.slot else 0) ≤ 2 ^ δ) ∧
      ∀ L ∈ layers fin Gs, L.1.length < 2 ^ μ := by
  induction Gs with
  | nil => exact ⟨nofun, nofun⟩
  | cons G Gs ih =>
    obtain ⟨distinct, _, fits⟩ := fits
    obtain ⟨size, h⟩ := test_iff.1 (show (if! (Nat.blt (len (front fin Gs)) (2 ^ μ)) then
      (List.rec (narrow q δ μ fin Gs) (fun g _ ihg => if! (Nat.ble (List.rec 0 (fun a _ s => Nat.add (q a.1) s) g.2) (Nat.pow 2 δ)) then ihg else false) G)
      else false : Bool) = true from h)
    have size : len (front fin Gs) < 2 ^ μ := Eq.mp Nat.blt_eq size
    rw [len_eq] at size
    have rows (G : Fan) (h : (List.rec (narrow q δ μ fin Gs) (fun g _ ihg =>
          if! (Nat.ble (List.rec 0 (fun a _ s => Nat.add (q a.1) s) g.2) (Nat.pow 2 δ)) then ihg else false) G : Bool) = true) :
        (∀ g ∈ G, (nsum g.2 fun a => q a.1) ≤ 2 ^ δ) ∧ narrow q δ μ fin Gs = true := by
      induction G with
      | nil => exact ⟨nofun, h⟩
      | cons g G ih =>
        obtain ⟨le, h⟩ := test_iff.1 h
        have sum (as : List (Nat × Nat)) : (List.rec 0 (fun a _ s => Nat.add (q a.1) s) as : Nat) = nsum as fun a => q a.1 := by
          induction as with
          | nil => rfl
          | cons a as ih => rw [nsum, ← ih]; rfl
        rw [sum] at le
        exact ⟨List.forall_mem_cons.2 ⟨Nat.le_of_ble_eq_true le, (ih h).1⟩, (ih h).2⟩
    obtain ⟨each, h⟩ := rows G h
    obtain ⟨out, small⟩ := ih h fits
    exact ⟨List.forall_mem_cons.2 ⟨out_le distinct each, out⟩, List.forall_mem_cons.2 ⟨size, small⟩⟩

theorem weights_le {δ e y : Nat} (h₁ : δ * (j + 1) ≤ e) (h₂ : s + 1 ≤ e) (m : Bool) (t x : Nat) (ht : 1 ≤ t) (hx : x ≤ (2 ^ δ) ^ t) :
    firstW (2 ^ y) m t x ≤ (2 ^ (e + y)) ^ t ∧ secondW j s (2 ^ y) m t x ≤ (2 ^ (e + y)) ^ t := by
  have split : (2 ^ (e + y)) ^ t = (2 ^ e) ^ t * (2 ^ y) ^ t := by rw [Nat.pow_add, Nat.mul_pow]
  have one : 1 ≤ (2 ^ (e + y)) ^ t := Nat.pow_pos (Nat.two_pow_pos _)
  have y₁ : 1 ≤ (2 ^ y) ^ t := Nat.pow_pos (Nat.two_pow_pos _)
  cases m
  · constructor
    · show (if x = 0 then 0 else 1) ≤ _
      split
      · exact Nat.zero_le _
      · exact one
    · show (if x = 0 then 0 else 2 ^ (s * t) / x ^ j + 1) ≤ _
      split
      · exact Nat.zero_le _
      refine Nat.le_trans (Nat.succ_le_succ (Nat.div_le_self _ _)) ?_
      have : 2 ^ (s * t) + 1 ≤ 2 ^ (s * t + 1) := by have := Nat.two_pow_pos (s * t); rw [Nat.pow_succ]; omega
      refine Nat.le_trans this ?_
      rw [← Nat.pow_mul]
      refine Nat.pow_le_pow_right (by decide) (Nat.le_trans ?_ (Nat.mul_le_mul_right t (Nat.le_trans h₂ (Nat.le_add_right e y))))
      rw [Nat.succ_mul]; omega
  · constructor
    · show x * (2 ^ y) ^ t ≤ _
      rw [split]
      refine Nat.mul_le_mul_right _ (Nat.le_trans hx (Nat.pow_le_pow_left (Nat.pow_le_pow_right (by decide) (Nat.le_trans ?_ h₁)) t))
      exact Nat.le_mul_of_pos_right _ (Nat.succ_pos _)
    · show x ^ (j + 1) * (2 ^ y) ^ t ≤ _
      rw [split]
      refine Nat.mul_le_mul_right _ (Nat.le_trans (Nat.pow_le_pow_left hx _) ?_)
      rw [← Nat.pow_mul, ← Nat.pow_mul, ← Nat.pow_mul]
      refine Nat.pow_le_pow_right (by decide) ?_
      rw [← Nat.mul_assoc, Nat.mul_right_comm]; exact Nat.mul_le_mul_right t h₁

theorem suffix_layers {Gs' Gs : List Fan} (h : Gs' <:+ Gs) : layers fin Gs' <:+ layers fin Gs := by
  obtain ⟨t, rfl⟩ := h
  induction t with
  | nil => exact List.suffix_refl _
  | cons G t ih => exact ih.trans (List.suffix_cons _ _)

/-- **The sums that are handed on** are the ones of `WindowMoments`, and with `Y = 1` they are less than `2 ^ y`. -/
theorem sums_sound {δ μ y start : Nat} {Gs : List Fan} (room : roomOk q j s y δ μ start fin Gs = true) (fits : Fits fin Gs) :
    total q fin once (layers fin Gs) start true + total q fin once (layers fin Gs) start false < 2 ^ y ∧
    total q fin (moment j s) (layers fin Gs) start true + total q fin (moment j s) (layers fin Gs) start false < 2 ^ y ∧
    ∀ k, sums q j s y δ μ start fin Gs k = true →
      k (total q fin (firstW (2 ^ y)) (layers fin Gs) start true + total q fin (firstW (2 ^ y)) (layers fin Gs) start false)
        (total q fin (secondW j s (2 ^ y)) (layers fin Gs) start true + total q fin (secondW j s (2 ^ y)) (layers fin Gs) start false) = true := by
  obtain ⟨asc, room⟩ := test_iff.1 room
  obtain ⟨r₁, room⟩ := test_iff.1 room
  obtain ⟨r₂, room⟩ := test_iff.1 room
  have r₁ : len Gs * (δ * (j + 1) + μ) + 1 < y := Eq.mp Nat.blt_eq r₁
  have r₂ : len Gs * (s + 1 + μ) + 1 < y := Eq.mp Nat.blt_eq r₂
  obtain ⟨out, few⟩ := narrow_sound room fits
  rw [len_eq] at r₁ r₂
  obtain ⟨e, h₁, h₂, r⟩ : ∃ e, δ * (j + 1) ≤ e ∧ s + 1 ≤ e ∧ Gs.length * (e + μ) + 1 < y := by
    rcases Nat.le_total (δ * (j + 1)) (s + 1) with h | h
    · exact ⟨_, h, Nat.le_refl _, r₂⟩
    · exact ⟨_, Nat.le_refl _, h, r₁⟩
  have bound (y' : Nat) (Gs' : List Fan) (h : Gs' <:+ Gs) (u : Nat) (m : Bool) :
      total q fin (firstW (2 ^ y')) (layers fin Gs') u m ≤ 2 ^ ((e + y' + μ) * Gs'.length) ∧
        total q fin (secondW j s (2 ^ y')) (layers fin Gs') u m ≤ 2 ^ ((e + y' + μ) * Gs'.length) := by
    have sub := (suffix_layers (fin := fin) h).subset
    have out' : ∀ A ∈ arcsOf (layers fin Gs'), ∀ u, (nsum A fun a => if a.tail = u then q a.slot else 0) ≤ 2 ^ δ := fun A hA => by
      obtain ⟨L, hL, rfl⟩ := List.mem_map.1 hA
      exact out _ (List.mem_map_of_mem (sub hL))
    have few' : ∀ L ∈ layers fin Gs', L.1.length < 2 ^ μ := fun L hL => few L (sub hL)
    rw [Nat.pow_mul, Nat.pow_add 2 (e + y') μ, ← layers_length fin Gs']
    exact ⟨total_le (fun m t x ht hx => (weights_le (j := j) (s := s) h₁ h₂ m t x ht hx).1) out' few' u m,
      total_le (fun m t x ht hx => (weights_le (j := j) (s := s) h₁ h₂ m t x ht hx).2) out' few' u m⟩
  have one (w : Bool → Nat → Nat → Nat) : marks (2 ^ 0) w = w := by
    funext m t x; rw [marks, Nat.pow_zero, Nat.one_pow, Nat.mul_one, ite_self]
  have below : 2 * 2 ^ ((e + 0 + μ) * Gs.length) < 2 ^ y := by
    rw [Nat.mul_comm, ← Nat.pow_succ, Nat.add_zero, Nat.mul_comm (e + μ)]
    exact Nat.pow_lt_pow_right (by decide) r
  have b (m : Bool) := bound 0 Gs (List.suffix_refl _) start m
  rw [firstW, secondW, one, one] at b
  refine ⟨by have := (b true).1; have := (b false).1; omega, by have := (b true).2; have := (b false).2; omega, fun k h => ?_⟩
  have h : strict (y * (len Gs + 1)) (fun A => strict (len Gs * (δ + 1) + μ) (fun L => strict j (fun j => strict (2 ^ y) (fun Y =>
    strict (2 ^ s) (fun two => strict (2 ^ μ) (fun m => sweep q j L m Y two A fin Gs (atStart A start k))))))) = true := h
  rw [strict_eq, strict_eq, strict_eq, strict_eq, strict_eq, strict_eq, len_eq] at h
  have wide : ∀ Gs', Gs' <:+ Gs → Wide q fin j s (2 ^ y) (y * (Gs.length + 1)) Gs' := fun Gs' hs u m => by
    have small : (e + y + μ) * Gs'.length < y * (Gs.length + 1) := by
      have len := hs.length_le
      have a₁ : (e + μ) * Gs'.length ≤ Gs.length * (e + μ) := by rw [Nat.mul_comm Gs.length]; exact Nat.mul_le_mul_left _ len
      have a₂ : y * Gs'.length ≤ y * Gs.length := Nat.mul_le_mul_left _ len
      rw [show e + y + μ = (e + μ) + y by omega, Nat.add_mul, Nat.mul_succ]; omega
    have lt := Nat.pow_lt_pow_right (a := 2) (by decide) small
    exact ⟨Nat.lt_of_le_of_lt (bound y Gs' hs u m).1 lt, Nat.lt_of_le_of_lt (bound y Gs' hs u m).2 lt⟩
  rw [sweep_eq (Nat.two_pow_pos μ) fits (down_sound asc).1 wide fun Gs' hs u => ?_] at h
  · cases e' : front fin Gs with
    | nil => rw [e'] at h; cases h
    | cons v vs =>
      rw [e'] at h
      obtain ⟨hv, last⟩ := test_iff.1 h
      have hv : v = start := Nat.eq_of_beq_eq_true hv
      subst hv
      rw [strict_eq, strict_eq] at last
      have w := wide Gs (List.suffix_refl _) v
      obtain ⟨f₀, f₁, f₂, f₃⟩ := fields (w true).1 (w false).1 (w true).2 (w false).2
      have h : k (field _ 0 (four _ _ _ _ _) + field _ 1 (four _ _ _ _ _)) (field _ 2 (four _ _ _ _ _) + field _ 3 (four _ _ _ _ _)) = true := last
      rwa [f₀, f₁, f₂, f₃] at h
  · have sub := (suffix_layers (fin := fin) hs).subset
    refine Nat.lt_of_le_of_lt (row_le (D := 2 ^ δ) (M := 2 ^ μ) (Nat.two_pow_pos _) (fun A hA => ?_) (fun L hL => few L (sub hL)) u) ?_
    · obtain ⟨L, hL, rfl⟩ := List.mem_map.1 hA
      exact out _ (List.mem_map_of_mem (sub hL))
    · rw [layers_length, ← Nat.pow_mul]
      have few : Gs'.length < 2 ^ Gs.length := Nat.lt_of_le_of_lt hs.length_le Nat.lt_two_pow_self
      have long : 2 ^ (δ * Gs'.length) ≤ 2 ^ (δ * Gs.length) := Nat.pow_le_pow_right (by decide) (Nat.mul_le_mul_left _ hs.length_le)
      rw [show Gs.length * (δ + 1) + μ = Gs.length + μ + δ * Gs.length by rw [Nat.mul_succ, Nat.mul_comm]; omega, Nat.pow_add, Nat.pow_add]
      exact Nat.lt_of_le_of_lt (Nat.mul_le_mul_left _ long)
        (Nat.mul_lt_mul_of_pos_right (Nat.mul_lt_mul_of_pos_right few (Nat.two_pow_pos _)) (Nat.two_pow_pos _))

end

/-! ## The sweep in pieces

The kernel keeps all numbers until a theorem is checked.  So a long sweep is cut into several theorems, and what is kept of the
nodes is written out between them. -/

/-- The sweep over some more layers, from what is kept of the ones behind. -/
noncomputable def onward (q : Nat → Nat) (j L m Y two A : Nat) (St : List Head) (V : Behind) (Gs : List Fan) :
    (List Head → Behind → Bool) → Bool :=
  List.rec (fun k => k St V)
    (fun G _ ih k => ih (fun St V => moved Y two V (fun rest => joined Y two A L m St rest (fun V' =>
      strict (Nat.pow 2 L) (fun lane => strict (Nat.pow 2 (Nat.mul L m)) (fun block =>
        headsOf q j L lane block St V' G (fun St' => k St' V'))))))) Gs

noncomputable def sameHeads (l : List Head) : List Head → Bool :=
  List.rec (fun l' => List.rec true (fun _ _ _ => false) l')
    (fun h _ ih l' => List.rec false (fun h' t' _ => Head.rec (fun v r a => Head.rec (fun v' r' a' =>
      if! (Nat.beq v v') then (if! (Nat.beq r r') then (if! (Nat.beq a a') then ih t' else false) else false) else false) h') h) l') l

noncomputable def sameBehind (V : Behind) : Behind → Bool :=
  Behind.rec (fun V' => Behind.rec true (fun _ _ _ _ _ _ _ _ _ => false) V')
    (fun p o g a b c d _ ih V' => Behind.rec false (fun p' o' g' a' b' c' d' W' _ =>
      if! (Nat.beq p p') then (if! (Nat.beq o o') then (if! (Nat.beq g g') then (if! (Nat.beq a a') then (if! (Nat.beq b b') then
      (if! (Nat.beq c c') then (if! (Nat.beq d d') then ih W' else false) else false) else false) else false) else false) else false)
      else false) V') V

/-- The numbers of the sweep, evaluated. -/
noncomputable def withNumbers (L m y s : Nat) (f : Nat → Nat → Nat → Nat → Bool) : Bool :=
  strict L (fun L => strict m (fun m => strict (Nat.pow 2 y) (fun Y => strict (Nat.pow 2 s) (fun two => f L m Y two))))

/-- The first piece: the last layers. -/
noncomputable def lastOk (q : Nat → Nat) (j s y L m A fin : Nat) (Gs : List Fan) (St : List Head) (V : Behind) : Bool :=
  withNumbers L m y s (fun L m Y two => sweep q j L m Y two A fin Gs (fun St' V' => if! (sameHeads St' St) then (sameBehind V' V) else false))

/-- Another piece. -/
noncomputable def pieceOk (q : Nat → Nat) (j s y L m A : Nat) (St : List Head) (V : Behind) (Gs : List Fan) (St' : List Head)
    (V' : Behind) : Bool :=
  withNumbers L m y s (fun L m Y two => onward q j L m Y two A St V Gs (fun S W => if! (sameHeads S St') then (sameBehind W V') else false))

/-- `J` and `K` are what the sums hand on. -/
noncomputable def areSums (J K a b : Nat) : Bool := if! (Nat.beq a J) then (Nat.beq b K) else false

/-- The last step: the sums from what is kept of the start, and the widths are the right ones. -/
noncomputable def endOk (y δ μ start L m A : Nat) (Gs : List Fan) (St : List Head) (V : Behind) (J K : Nat) : Bool :=
  if! (Nat.beq A (Nat.mul y (Nat.succ (len Gs)))) then (if! (Nat.beq L (Nat.add (Nat.mul (len Gs) (Nat.succ δ)) μ)) then
  (if! (Nat.beq m (Nat.pow 2 μ)) then (atStart A start (areSums J K) St V) else false) else false) else false

section
variable {q : Nat → Nat} {j s y L m A fin : Nat}

theorem sameHeads_sound {l l' : List Head} (h : sameHeads l l' = true) : l = l' := by
  induction l generalizing l' with
  | nil => cases l' with
    | nil => rfl
    | cons _ _ => cases h
  | cons a l ih => cases l' with
    | nil => cases h
    | cons b l' =>
      obtain ⟨v, r, a⟩ := a
      obtain ⟨v', r', a'⟩ := b
      obtain ⟨h₁, h⟩ := test_iff.1 h
      obtain ⟨h₂, h⟩ := test_iff.1 h
      obtain ⟨h₃, h⟩ := test_iff.1 h
      rw [Nat.eq_of_beq_eq_true h₁, Nat.eq_of_beq_eq_true h₂, Nat.eq_of_beq_eq_true h₃, ih h]

theorem sameBehind_sound {V V' : Behind} (h : sameBehind V V' = true) : V = V' := by
  induction V generalizing V' with
  | nil => cases V' with
    | nil => rfl
    | cons _ _ _ _ _ _ _ _ => cases h
  | cons p o g a b c d V ih => cases V' with
    | nil => cases h
    | cons p' o' g' a' b' c' d' V' =>
      obtain ⟨h₁, h⟩ := test_iff.1 h
      obtain ⟨h₂, h⟩ := test_iff.1 h
      obtain ⟨h₃, h⟩ := test_iff.1 h
      obtain ⟨h₄, h⟩ := test_iff.1 h
      obtain ⟨h₅, h⟩ := test_iff.1 h
      obtain ⟨h₆, h⟩ := test_iff.1 h
      obtain ⟨h₇, h⟩ := test_iff.1 h
      rw [Nat.eq_of_beq_eq_true h₁, Nat.eq_of_beq_eq_true h₂, Nat.eq_of_beq_eq_true h₃, Nat.eq_of_beq_eq_true h₄,
        Nat.eq_of_beq_eq_true h₅, Nat.eq_of_beq_eq_true h₆, Nat.eq_of_beq_eq_true h₇, ih h]

theorem moved_lands (Y two : Nat) (V : Behind) : ∃ V', ∀ k, moved Y two V k = k V' := by
  induction V with
  | nil => exact ⟨.nil, fun _ => rfl⟩
  | cons p o g a b c d V ih =>
    obtain ⟨V', e⟩ := ih
    refine ⟨.cons p o (g * two) (a * Y) b (c * Y) d V', fun k => ?_⟩
    show strict (g * two) (fun g' => strict (a * Y) (fun a' => strict (c * Y) (fun c' =>
      moved Y two V (fun V' => k (Behind.cons p o g' a' b c' d V'))))) = _
    rw [strict_eq, strict_eq, strict_eq, e]

theorem joined_lands (Y two A L m : Nat) (St : List Head) (rest : Behind) : ∃ V', ∀ k, joined Y two A L m St rest k = k V' := by
  induction St with
  | nil => exact ⟨rest, fun _ => rfl⟩
  | cons h St ih =>
    obtain ⟨V', e⟩ := ih
    obtain ⟨v, r, acc⟩ := h
    refine ⟨.cons (L * m * (v / m)) (L * (v % m)) two (field A 1 acc * Y) (field A 0 acc <<< A) ((field A 3 acc * Y) <<< (2 * A))
      (field A 2 acc <<< (3 * A)) V', fun k => ?_⟩
    show strict (field A 1 acc * Y) (fun a => strict (field A 0 acc <<< A) (fun b =>
      strict ((field A 3 acc * Y) <<< (2 * A)) (fun c => strict (field A 2 acc <<< (3 * A)) (fun d =>
      strict (L * m * (v / m)) (fun base => strict (L * (v % m)) (fun off =>
        joined Y two A L m St rest (fun V' => k (Behind.cons base off two a b c d V')))))))) = _
    rw [strict_eq, strict_eq, strict_eq, strict_eq, strict_eq, strict_eq, e]

theorem headsOf_lands (q : Nat → Nat) (j L lane block : Nat) (St : List Head) (V : Behind) (G : Fan) :
    ∃ St', ∀ k, headsOf q j L lane block St V G k = k St' := by
  induction G with
  | nil => exact ⟨[], fun _ => rfl⟩
  | cons g G ih =>
    obtain ⟨St', e⟩ := ih
    refine ⟨.mk g.1 (1 <<< (L * g.1) + rowOf q St g.2) (dot j lane block (rowOf q St g.2) V) :: St', fun k => ?_⟩
    show strict (rowOf q St g.2) (fun row => strict (dot j lane block row V) (fun acc => strict (1 <<< (L * g.1) + row) (fun row' =>
      headsOf q j L lane block St V G (fun St' => k (Head.mk g.1 row' acc :: St'))))) = _
    rw [strict_eq, strict_eq, strict_eq, e]

/-- Whatever is done with the result, it is the same. -/
theorem onward_lands (q : Nat → Nat) (j L m Y two A : Nat) (St : List Head) (V : Behind) (Gs : List Fan) :
    ∃ St' V', ∀ k, onward q j L m Y two A St V Gs k = k St' V' := by
  induction Gs with
  | nil => exact ⟨St, V, fun _ => rfl⟩
  | cons G Gs ih =>
    obtain ⟨St₁, V₁, e⟩ := ih
    obtain ⟨V₂, e₂⟩ := moved_lands Y two V₁
    obtain ⟨V₃, e₃⟩ := joined_lands Y two A L m St₁ V₂
    obtain ⟨St₄, e₄⟩ := headsOf_lands q j L (2 ^ L) (2 ^ (L * m)) St₁ V₃ G
    refine ⟨St₄, V₃, fun k => ?_⟩
    show onward q j L m Y two A St V Gs (fun St V => moved Y two V (fun rest => joined Y two A L m St rest (fun V' =>
      strict (2 ^ L) (fun lane => strict (2 ^ (L * m)) (fun block => headsOf q j L lane block St V' G (fun St' => k St' V')))))) = _
    rw [e, e₂, e₃, strict_eq, strict_eq, e₄]

/-- What is kept in front of the layers `Gs`. -/
def Swept (q : Nat → Nat) (j s y L m A fin : Nat) (Gs : List Fan) (St : List Head) (V : Behind) : Prop :=
  ∀ k, sweep q j L m (2 ^ y) (2 ^ s) A fin Gs k = k St V

theorem Swept.onward {Gs : List Fan} {St : List Head} {V : Behind} (h : Swept q j s y L m A fin Gs St V) (Gs₁ : List Fan)
    (k : List Head → Behind → Bool) :
    sweep q j L m (2 ^ y) (2 ^ s) A fin (Gs₁ ++ Gs) k = Paths.onward q j L m (2 ^ y) (2 ^ s) A St V Gs₁ k := by
  induction Gs₁ generalizing k with
  | nil => exact h k
  | cons G Gs₁ ih => exact ih _

theorem Swept.none (q : Nat → Nat) (j s y L m A fin : Nat) : Swept q j s y L m A fin []
    [.mk fin (1 <<< (L * fin)) (1 + 1 <<< A + (1 <<< (2 * A) + 1 <<< (3 * A)))] .nil := fun k => by
  show strict (1 + 1 <<< A + (1 <<< (2 * A) + 1 <<< (3 * A))) (fun acc => strict (1 <<< (L * fin)) (fun row => k [Head.mk fin row acc] Behind.nil)) = _
  rw [strict_eq, strict_eq]

theorem Swept.last {Gs : List Fan} {St : List Head} {V : Behind} (h : lastOk q j s y L m A fin Gs St V = true) :
    Swept q j s y L m A fin Gs St V := by
  have h : strict L (fun L => strict m (fun m => strict (2 ^ y) (fun Y => strict (2 ^ s) (fun two =>
    sweep q j L m Y two A fin Gs (fun St' V' => if! (sameHeads St' St) then (sameBehind V' V) else false))))) = true := h
  rw [strict_eq, strict_eq, strict_eq, strict_eq] at h
  have from₀ := (Swept.none q j s y L m A fin).onward Gs
  rw [List.append_nil] at from₀
  obtain ⟨S₁, V₁, e₁⟩ := onward_lands q j L m (2 ^ y) (2 ^ s) A [.mk fin (1 <<< (L * fin)) (1 + 1 <<< A + (1 <<< (2 * A) + 1 <<< (3 * A)))] .nil Gs
  rw [from₀, e₁] at h
  obtain ⟨h₁, h₂⟩ := test_iff.1 h
  intro k
  rw [from₀, e₁, sameHeads_sound h₁, sameBehind_sound h₂]

theorem Swept.more {Gs₁ Gs : List Fan} {St St' : List Head} {V V' : Behind} (h : pieceOk q j s y L m A St V Gs₁ St' V' = true)
    (rest : Swept q j s y L m A fin Gs St V) : Swept q j s y L m A fin (Gs₁ ++ Gs) St' V' := by
  have h : strict L (fun L => strict m (fun m => strict (2 ^ y) (fun Y => strict (2 ^ s) (fun two =>
    Paths.onward q j L m Y two A St V Gs₁ (fun S W => if! (sameHeads S St') then (sameBehind W V') else false))))) = true := h
  rw [strict_eq, strict_eq, strict_eq, strict_eq] at h
  obtain ⟨S₁, V₁, e₁⟩ := onward_lands q j L m (2 ^ y) (2 ^ s) A St V Gs₁
  rw [e₁] at h
  obtain ⟨h₁, h₂⟩ := test_iff.1 h
  intro k
  rw [rest.onward, e₁, sameHeads_sound h₁, sameBehind_sound h₂]

/-- **The sums from the pieces.** -/
theorem Swept.sums {δ μ start J K : Nat} {Gs : List Fan} {St : List Head} {V : Behind} (h : Swept q j s y L m A fin Gs St V)
    (last : endOk y δ μ start L m A Gs St V J K = true) : sums q j s y δ μ start fin Gs (areSums J K) = true := by
  obtain ⟨h₁, last⟩ := test_iff.1 last
  obtain ⟨h₂, last⟩ := test_iff.1 last
  obtain ⟨h₃, last⟩ := test_iff.1 last
  have h₁ : A = y * (len Gs + 1) := Nat.eq_of_beq_eq_true h₁
  have h₂ : L = len Gs * (δ + 1) + μ := Nat.eq_of_beq_eq_true h₂
  have h₃ : m = 2 ^ μ := Nat.eq_of_beq_eq_true h₃
  show strict (y * (len Gs + 1)) (fun A => strict (len Gs * (δ + 1) + μ) (fun L => strict j (fun j => strict (2 ^ y) (fun Y =>
    strict (2 ^ s) (fun two => strict (2 ^ μ) (fun m => sweep q j L m Y two A fin Gs (atStart A start (areSums J K)))))))) = true
  rw [strict_eq, strict_eq, strict_eq, strict_eq, strict_eq, strict_eq, ← h₁, ← h₂, ← h₃, h]
  exact last

/-- The numbers `J` and `K` are the sums of `WindowMoments`, and with `Y = 1` these are less than `2 ^ y`. -/
theorem sums_are {δ μ start J K : Nat} {Gs : List Fan} (room : roomOk q j s y δ μ start fin Gs = true) (fits : Fits fin Gs)
    (sum : sums q j s y δ μ start fin Gs (areSums J K) = true) :
    total q fin once (layers fin Gs) start true + total q fin once (layers fin Gs) start false < 2 ^ y ∧
    total q fin (moment j s) (layers fin Gs) start true + total q fin (moment j s) (layers fin Gs) start false < 2 ^ y ∧
    total q fin (firstW (2 ^ y)) (layers fin Gs) start true + total q fin (firstW (2 ^ y)) (layers fin Gs) start false = J ∧
    total q fin (secondW j s (2 ^ y)) (layers fin Gs) start true + total q fin (secondW j s (2 ^ y)) (layers fin Gs) start false = K := by
  obtain ⟨a, b, read⟩ := sums_sound room fits
  obtain ⟨h₁, h₂⟩ := test_iff.1 (read _ sum)
  exact ⟨a, b, Nat.eq_of_beq_eq_true h₁, Nat.eq_of_beq_eq_true h₂⟩

end
end Paths
end LerProof
