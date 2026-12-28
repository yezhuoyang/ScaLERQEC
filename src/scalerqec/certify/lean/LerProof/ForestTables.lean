import LerProof.ForestState
/-!
# The tables of the search, and how the kernel checks them

The search (`Forest`) does not read the graph.  It reads two tables: an entry for each detector and an entry for each edge,
with all numbers that the search adds, subtracts and compares.  Untrusted code computes these tables.  Here are the checks
which show that they belong to a given graph.  `SoundTables` proves what follows.

A graph is a list of thousands of edges, so no check may look up an edge by its number there.  Two passes are enough:

* The *first pass* goes through the graph once, from the first edge to the last one, and looks up the entries of each edge
  and of its detectors.  The entry of the edge must have the sums of what the entries of its detectors say, and each of these
  detectors must list the edge: it has a one in the field of the edge (`edgeOk`).
* The *second pass* goes through the detectors.  The unit in an entry must be the one that belongs to the edges listed there,
  and there may not be too many of these edges (`siteOk`).

So the entry of a detector lists all edges that it should list.  It lists nothing else, because both passes also add up a
large number, the *total*.  The first pass adds a one in the field of an edge for each of its detectors, and the second pass
adds the ones that the detectors list.  Both must arrive at the same total, but something that does not belong into an entry
would make the second one larger.  In the same way, a second part of the total counts the edges at each detector.

Both passes can be cut into pieces with one theorem for each piece.  `Edges` and `Sites` put the pieces together, and
`Checked` has everything that is checked about a graph.

The kernel evaluates these programs.  So they use bare recursors, and only functions on numbers that the kernel knows.
-/
namespace LerProof
open DecoderProof

namespace Forest

/-! ## Reading tables and lists -/

/-- A search tree.  The entries are at the leaves.  Those with a number below `mid` are on the left. -/
inductive Shelf (α : Type) where
  | leaf (a : α)
  | node (mid : Nat) (l r : Shelf α)

/-- Entry `i` of a tree. -/
noncomputable def Shelf.get {α : Type} (t : Shelf α) : Nat → α :=
  Shelf.rec (fun a _ => a) (fun mid _ _ l r i => if! (Nat.ble mid i) then r i else l i) t

/-- `i` is not in the list. -/
noncomputable def absent (i : Nat) (l : List Nat) : Bool :=
  List.rec true (fun j _ ok => if! (Nat.beq i j) then false else ok) l

/-- The members of the list are below `n`, and none of them occurs twice. -/
noncomputable def distinct (n : Nat) (l : List Nat) : Bool :=
  List.rec true (fun i l ok => Nat.ble (Nat.succ i) n &&! absent i l &&! ok) l

section
variable (X : Layout) (site entry : Nat → Site)

/-! ## The first pass: the edges -/

/-- The number `X.flips G j`, if the edge `j` flips the observables in the list `L`. -/
noncomputable def flipsOf (L : List Nat) : Nat :=
  List.rec 0 (fun i _ sum => Nat.add (Nat.pow 2 (Nat.add X.po (Nat.mul 8 i))) sum) L

/-- Go through the detectors of an edge.  They are in ascending order, and `lo` is a lower bound for the next one.  Each of
them must have a one at the bit `place`.  Then `next` gets four sums over these detectors: their bits, twice their units, how
many there are, and a one in a row of counters with 16 bits. -/
noncomputable def ends (place : Nat) (next : (bits twice count marks : Nat) → Bool) (D : List Nat) :
    (lo bits twice count marks : Nat) → Bool :=
  List.rec (fun lo bits twice count marks => Nat.ble lo X.m &&! next bits twice count marks)
    (fun v _ go lo bits twice count marks => Site.rec
      (fun bit two ones _ => Nat.ble lo v &&! Nat.beq (Nat.land (Nat.shiftRight ones place) 1) 1 &&!
        go (Nat.succ v) (Nat.add bits bit) (Nat.add twice two) (Nat.succ count) (Nat.add marks (Nat.pow 2 (Nat.mul 16 v))))
      (fun _ _ _ _ _ => false) (site v)) D

/-- The entry of the edge `g` with the number `j` is right, and all its detectors list this edge.  Then `next` gets what the
edge adds to the total. -/
noncomputable def edgeOk (j : Nat) (g : Edge) (next : Nat → Bool) : Bool :=
  Site.rec (fun _ _ _ _ => false) (fun mask place flips flag add =>
    Nat.beq place (Nat.add X.pe (Nat.mul X.w j)) &&! Nat.beq flag (Nat.mul 8 (Nat.pow 2 place)) &&! distinct X.k g.L
      &&! Nat.beq flips (flipsOf X g.L) &&! ends X site place (fun bits twice count marks => Nat.ble count 7
        &&! Nat.beq mask (Nat.add bits flag) &&! Nat.beq (Nat.mul 2 add) (Nat.add (Nat.mul 2 flips) twice)
        &&! next (Nat.add marks (Nat.mul count (Nat.pow 2 (Nat.add (Nat.mul 16 X.m) place))))) g.D 0 0 0 0 0) (entry j)

/-- **The first pass** over the edges `G`.  The first of them has the number `j`, and the total of the edges before it is
`t`.  Behind the last one these numbers must be `hi` and `t'`. -/
noncomputable def edgesOk (hi t' : Nat) (G : Graph) : Nat → Nat → Bool :=
  List.rec (fun j t => Nat.beq j hi &&! Nat.beq t t')
    (fun g _ next j t => edgeOk X site entry j g fun more => next (Nat.succ j) (Nat.add t more)) G

/-! ## The second pass: the detectors -/

/-- `S` can be the entry of the detector `c`, and it has at most `most` edges.  Then `next` gets what the detector
adds to the total. -/
noncomputable def siteOk (most c : Nat) (S : Site) (next : Nat → Bool) : Bool :=
  Site.rec (fun bit twice ones flags => Nat.beq bit (Nat.pow 2 (Nat.add 64 c))
      &&! Nat.beq twice (Nat.mul 2 (Nat.add (Nat.add (Nat.add 1 (Nat.mul (X.tag c) (Nat.pow 2 16))) bit) ones))
      &&! Nat.beq flags (Nat.mul 8 ones) &&! Nat.ble (Nat.mod flags (Nat.sub (Nat.pow 2 X.w) 1)) most
      &&! next (Nat.add (Nat.mul (Nat.mod flags (Nat.sub (Nat.pow 2 X.w) 1)) (Nat.pow 2 (Nat.mul 16 c)))
        (Nat.mul (Nat.pow 2 (Nat.mul 16 X.m)) ones)))
    (fun _ _ _ _ _ => false) S

/-- **The second pass** over `k` detectors.  The first of them is `c`, and the total of the detectors before it is `t`.
Behind the last one these numbers must be `hi` and `t'`. -/
noncomputable def sitesOk (most hi t' : Nat) (k : Nat) : Nat → Nat → Bool :=
  Nat.rec (fun c t => Nat.beq c hi &&! Nat.beq t t')
    (fun _ next c t => siteOk X most c (site c) fun more => next (Nat.succ c) (Nat.add t more)) k

/-! ## The other constants -/

/-- The parts of a state do not run into each other, if there are `n` edges, and at most `most` of them at a detector. -/
noncomputable def roomOk (most n : Nat) : Bool :=
  Nat.ble X.W 80 &&! Nat.ble (Nat.add 64 X.m) X.po &&! Nat.ble (Nat.add X.po (Nat.mul 8 X.k)) X.pe
    &&! Nat.ble 5 X.w &&! Nat.beq (Nat.mod (Nat.add X.pe 3) X.w) 0
    &&! Nat.ble (Nat.add most 2) (Nat.pow 2 X.w) &&! Nat.ble most n &&! Nat.ble n 65535

/-- The masks for `n` edges.  Two of them are geometric sums: `(b - 1) (1 + b + … + b ^ (n - 1)) = b ^ n - 1`. -/
noncomputable def masksOk (n : Nat) (M : Masks) : Bool :=
  Nat.beq M.count (Nat.sub (Nat.pow 2 X.w) 1)
    &&! Nat.beq (Nat.mul M.count M.ones) (Nat.mul (Nat.pow 2 X.pe) (Nat.sub (Nat.pow 2 (Nat.mul X.w n)) 1))
    &&! Nat.beq (Nat.mul 255 M.observables) (Nat.mul (Nat.pow 2 X.po) (Nat.sub (Nat.pow 2 (Nat.mul 8 X.k)) 1))
    &&! Nat.beq M.edges (Nat.mul 2 M.ones) &&! Nat.beq M.test (Nat.add (Nat.pow 2 15) (Nat.mul 16 M.ones))
    &&! Nat.beq M.detectors (Nat.mul (Nat.pow 2 64) (Nat.sub (Nat.pow 2 X.m) 1))

/-- `q` describes the edge with the entry `S` as the first edge of a cycle. -/
noncomputable def startOk (S : Site) (q : Cand) : Bool :=
  Site.rec (fun _ _ _ _ => false) (fun _ _ _ flag add => Nat.beq q.flag flag &&! Nat.beq q.add add) S

/-! ## All pieces together -/

/-- The first pass over the edges `G`, put together from pieces.  The first edge has the number `j`, and the total of the
edges before it is `t`.  Behind the last edge these numbers are `hi` and `t'`. -/
inductive Edges : (j t : Nat) → (G : Graph) → (hi t' : Nat) → Prop
  | none {j t : Nat} : Edges j t [] j t
  | piece {j t hi t' : Nat} {G : Graph} (h : edgesOk X site entry hi t' G j t = true) : Edges j t G hi t'
  | join {j₁ t₁ j₂ t₂ j₃ t₃ : Nat} {G₁ G₂ : Graph} (h₁ : Edges j₁ t₁ G₁ j₂ t₂) (h₂ : Edges j₂ t₂ G₂ j₃ t₃) :
      Edges j₁ t₁ (G₁ ++ G₂) j₃ t₃

/-- The second pass from the detector `c`, with the total `t` before it, to the detector `hi`, with the total `t'`. -/
inductive Sites (most : Nat) : (c t hi t' : Nat) → Prop
  | piece {c t hi t' k : Nat} (h : sitesOk X site most hi t' k c t = true) : Sites most c t hi t'
  | join {c₁ t₁ c₂ t₂ c₃ t₃ : Nat} (h₁ : Sites most c₁ t₁ c₂ t₂) (h₂ : Sites most c₂ t₂ c₃ t₃) : Sites most c₁ t₁ c₃ t₃

/-- **The tables belong to the graph.**  There are `n` edges, and no detector has more than `most` of them.  Both passes must
arrive at the same number `total`. -/
structure Checked (most n total : Nat) (G : Graph) : Prop where
  space : roomOk X most n = true
  tags : ∀ c, X.tag c < 2 ^ 38
  edges : Edges X site entry 0 0 G n total
  sites : Sites X site most 0 0 X.m total

end

/-- A tag for each detector.  Any other tags below `2 ^ 38` are right, too. -/
def tagOf (c : Nat) : Nat := Nat.mod (Nat.mul 11400714819323198485 (Nat.succ c)) (Nat.pow 2 38)

end Forest
end LerProof
