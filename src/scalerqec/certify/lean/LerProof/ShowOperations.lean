import Std.Data.HashMap
import LerProof.Acting
import LerProof.LocalCheck
import LerProof.Several
import LerProof.Show
/-!
# The law of the draws, as text

The law of one draw names a list of channels that is computed from the circuit: `Circuit.symptomChannels C G` for the
symptoms `G` of the cluster route, and `Circuit.channels C G` for the edges `G` of the chain route.  A program that makes
draws has a list of its own.  The commands

    show_symptom_operations run.circuit run.graph "file"
    show_part_operations run.circuit run.part "file"

write the first and the second of these lists to a text file, so that the program can compare them.  The file has

    unit 1000                 the denominator of all probabilities
    mark 3 17 | 2             for each entry of `G`, in its order: detectors | observables
    operation 15 4 ; 15 none  for each noisy operation, in the order of the circuit: a probability and a mark for each fault

**This is output, not a proof.**  The circuit and the graph are read from the definitions that the kernel has, and then the
list is evaluated as a program, not by the kernel.  The definitions follow each fault through the circuit, which takes long.
So the program is another one, `Listing.channels`, which goes backwards through the circuit once, and looks up what a result
and an entry of `G` flip in tables.  That it computes the same is proved below (`Listing.ofSymptoms_eq`, `Listing.ofPart_eq`).

The law also names the list of the draws, with prices and a bound.  A program that makes draws has them from a file that it
has read, or from a search of its own.  The commands

    show_search run "file"          for a certificate of `circuit_certificate`
    show_operators run 24 "file"    for a certificate of `cluster_certificate`, up to operators with 24 symptoms

write what the theorems have instead, so that the program can compare its numbers with these.  The first file has

    shape n m δ κ t           nodes, edges, weight of one lane of slack, tolerance, and prices are multiples of 2^-t
    search W ρ s k z B G      heaviest edge, radius, potentials are multiples of 2^-s, and the lanes of the potentials
    gauge g                   the nodes on the other side of the observable, as a hexadecimal mask
    link u v w q              for each edge its ends, its weight and its price
    node d e f stop x y       for each node its detector, its distances, and its two potentials modulo 2^521 - 1

and the second one

    unit 1000                 the denominator of the prices
    largest 12                the largest price of a symptom
    sum 3400                  the sum of all prices
    prices 12 7 …             the price of each symptom, in the order of the graph
    start 5 72                for each start edge of the search its number, and how many symptoms it stands for
    size 6 84                 for each size, at most so many irreducible logical operators consist of so many symptoms

The potentials of a large search have gigabits, so only a remainder of each is written.  The program that compares them divides
its own numbers as well.  Two numbers that differ by accident have the same remainder with a probability of about 2^-521.

This is output as well: the definitions behind the theorems are read, and numbers in them are evaluated by the kernel.
-/
namespace LerProof.Listing
open DecoderProof
open Track (Tracks effect bitsBefore phasesBefore)
open Sweep (finish finish_none)

/-- For some qubits the detectors and observables that one more flip of the qubit changes, as bits of a number. -/
abbrev Sets := Std.HashMap Nat Nat

/-- The set of qubit `q`. -/
def Sets.of (S : Sets) (q : Nat) : Nat := S.getD q 0

/-- The sets for bit flips and for phase flips before a gate, from those after it. -/
def before (R : Nat → Nat) (X Z : Sets) : Op → Sets × Sets
  | .H q => (X.insert q (Z.of q), Z.insert q (X.of q))
  | .S q => (X.insert q (X.of q ^^^ Z.of q), Z)
  | .CX a b => (X.insert a (X.of a ^^^ X.of b), Z.insert b (Z.of b ^^^ Z.of a))
  | .CZ a b => ((X.insert b (X.of b ^^^ Z.of a)).insert a (X.of a ^^^ Z.of b), Z)
  | .R q => (X.insert q 0, Z.insert q 0)
  | .M q i => (X.insert q (X.of q ^^^ R i), Z)
  | .noise _ => (X, Z)

/-- One more operation in front: the sets before it, and its channel if it is noise. -/
def step (R : Nat → Nat) (mark : Nat → Option Nat) (op : Op) (s : (Sets × Sets) × List Channel) :
    (Sets × Sets) × List Channel :=
  match op with
  | .noise l => (s.1, l.map (fun a => (a.p, mark (effect s.1.1.of s.1.2.of R a))) :: s.2)
  | op => (before R s.1.1 s.1.2 op, s.2)

/-- For each result the sets that it belongs to, as bits of a number. -/
def hits (sets : List (List Nat)) : Sets :=
  (sets.zipIdx).foldr (fun l T => l.1.foldr (fun i T => T.insert i (T.getD i 0 ^^^ 1 <<< l.2)) T) ∅

/-- The noisy operations as channels, where the mark of a fault is found from the sets in `sets` that it changes. -/
def channels (sets : List (List Nat)) (mark : Nat → Option Nat) (ops : List Op) : List Channel :=
  let R := hits sets
  (ops.foldr (step R.of mark) ((∅, ∅), [])).2

/-! ## This is the list of the definition -/

/-- The parities after one more result is inverted. -/
private theorem parities_invert (m : Nat → Bool) (i : Nat) (sets : List (List Nat)) :
    parities (invert m [i]) sets = parities m sets ^^^ parities (· == i) sets := by
  have both : invert m [i] = fun j => m j ^^ (j == i) := by
    funext j
    by_cases h : j = i
    · simp [invert, h]
    · simp [invert, h, beq_eq_false_iff_ne.2 h]
  rw [both]
  induction sets with
  | nil => exact (Nat.xor_self 0).symm
  | cons l sets ih =>
    have four (a b c d : Nat) : a ^^^ b ^^^ (c ^^^ d) = a ^^^ c ^^^ (b ^^^ d) := by ac_rfl
    rw [Tables.parities_cons, ih, Tables.parities_cons, Tables.parities_cons, Tables.odd_xor, Nat.shiftLeft_xor_distrib, four]
    congr 1
    cases Tables.odd m l <;> cases Tables.odd (· == i) l <;> rfl

/-- No result is inverted. -/
private theorem parities_none (sets : List (List Nat)) : parities PauliFrame.none.m sets = 0 := by
  have (l : List Nat) : l.foldr (fun i b => PauliFrame.none.m i ^^ b) false = false := by
    induction l with
    | nil => rfl
    | cons i l ih => rw [List.foldr_cons, ih]; rfl
  induction sets with
  | nil => rfl
  | cons l sets ih => rw [parities, ih, this]; rfl

private theorem hits_set (l : List Nat) (b : Nat) (T : Sets) (j : Nat) :
    (l.foldr (fun i T => T.insert i (T.getD i 0 ^^^ b)) T).getD j 0 =
      T.getD j 0 ^^^ (if Tables.odd (· == j) l then b else 0) := by
  induction l with
  | nil => simp [Tables.odd]
  | cons i l ih =>
    rw [List.foldr_cons, Std.HashMap.getD_insert]
    have odd : Tables.odd (· == j) (i :: l) = ((i == j) ^^ Tables.odd (· == j) l) := rfl
    rw [odd]
    by_cases h : i = j
    · subst h
      rw [beq_self_eq_true, if_pos rfl, ih, Nat.xor_assoc]
      cases Tables.odd (· == i) l <;> simp
    · rw [beq_eq_false_iff_ne.2 h, if_neg Bool.false_ne_true, ih, Bool.false_xor]

private theorem hits_from (sets : List (List Nat)) (k j : Nat) :
    ((sets.zipIdx k).foldr (fun l T => l.1.foldr (fun i T => T.insert i (T.getD i 0 ^^^ 1 <<< l.2)) T)
      (∅ : Sets)).getD j 0 = parities (· == j) sets <<< k := by
  induction sets generalizing k with
  | nil => simp [parities]
  | cons l sets ih =>
    rw [List.zipIdx_cons, List.foldr_cons, hits_set, ih, Tables.parities_cons, Nat.shiftLeft_xor_distrib, Nat.xor_comm,
      ← Nat.shiftLeft_add, Nat.add_comm 1 k]
    congr 1
    split <;> simp

/-- The table has what the definition computes for each result. -/
private theorem hits_of (sets : List (List Nat)) : (hits sets).of = fun i => parities (· == i) sets :=
  funext fun j => (hits_from sets 0 j).trans (Nat.shiftLeft_zero)

/-- `before` has the sets that belong before the gate. -/
private theorem before_of (R : Nat → Nat) (X Z : Sets) (op : Op) :
    (before R X Z op).1.of = bitsBefore X.of Z.of R op ∧ (before R X Z op).2.of = phasesBefore X.of Z.of op := by
  constructor <;> funext j <;> cases op <;>
    simp only [before, Sets.of, bitsBefore, phasesBefore, Std.HashMap.getD_insert, beq_iff_eq] <;> grind

/-- The sets are right at each point of the circuit, and the channels are those of the definition. -/
private theorem right (sets : List (List Nat)) (mark : Nat → Option Nat) (ops : List Op) :
    let s := ops.foldr (step (fun i => parities (· == i) sets) mark) ((∅, ∅), [])
    Tracks (fun s => parities (finish ops s).m sets) s.1.1.of s.1.2.of (fun i => parities (· == i) sets) ∧
      s.2 = Track.channels (fun m => mark (parities m sets)) ops := by
  induction ops with
  | nil =>
    have none : Sets.of ∅ = fun _ => 0 := by funext q; simp [Sets.of]
    refine ⟨⟨fun s j => ?_, fun s j => ?_, fun s i => parities_invert s.m i sets⟩, rfl⟩
    · simp only [List.foldr_nil, none, Nat.xor_zero]; rfl
    · simp only [List.foldr_nil, none, Nat.xor_zero]; rfl
  | cons op ops ih =>
    obtain ⟨tracks, same⟩ := ih
    simp only [List.foldr_cons]
    generalize ops.foldr (step (fun i => parities (· == i) sets) mark) ((∅, ∅), []) = s at tracks same ⊢
    have next := tracks.before op
    rw [← (before_of _ s.1.1 s.1.2 op).1, ← (before_of _ s.1.1 s.1.2 op).2] at next
    cases op with
    | noise l =>
      refine ⟨next, ?_⟩
      show _ :: _ = _ :: _
      rw [same]
      congr 1
      refine List.map_congr_left fun a _ => ?_
      have := tracks.hit .none a
      simp only [finish_none, parities_none, Nat.zero_xor] at this
      show (a.p, _) = (a.p, mark _)
      rw [this]
    | _ => exact ⟨next, same⟩

/-- **The program computes the definition.** -/
theorem channels_eq (sets : List (List Nat)) (mark : Nat → Option Nat) (ops : List Op) :
    channels sets mark ops = Track.channels (fun m => mark (parities m sets)) ops := by
  rw [channels, hits_of]
  exact (right sets mark ops).2

/-- What an entry of a graph flips, as the key of a table. -/
structure Mark where
  dets : Nat
  obs : Nat
deriving DecidableEq

/-- `Nat.hash` sees only the last 64 bits, and most of these numbers are zero there. -/
instance : Hashable Mark := ⟨fun g => mixHash (hash (g.dets % (2 ^ 61 - 1))) (hash (g.obs % (2 ^ 61 - 1)))⟩

/-- The number of the first entry of a list that flips the given detectors and observables. -/
def table (rows : List Mark) : Std.HashMap Mark Nat := (rows.zipIdx).foldr (fun g T => T.insert g.1 g.2) ∅

private theorem table_get (rows : List Mark) (i : Nat) (v : Mark) :
    ((rows.zipIdx i).foldr (fun g T => T.insert g.1 g.2) (∅ : Std.HashMap Mark Nat))[v]? =
      (rows.findIdx? (· == v)).map (· + i) := by
  induction rows generalizing i with
  | nil => simp
  | cons g rows ih =>
    rw [List.zipIdx_cons, List.foldr_cons, Std.HashMap.getElem?_insert, ih, List.findIdx?_cons]
    by_cases h : g == v
    · simp [h]
    · simp only [h, Bool.false_eq_true, if_false, Option.map_map]
      congr 1
      funext k
      simp only [Function.comp]
      omega

/-- The first entry of a list that is the given pair, where the first `n` bits of `v` are the first part of the pair. -/
def find (n T : Nat) (rows : Std.HashMap Mark Nat) (v : Nat) : Option Nat := rows[(⟨v % 2 ^ n &&& T, v >>> n⟩ : Mark)]?

/-- What the entries of a graph flip. -/
def rows (G : Graph) : List Mark := G.map fun g => ⟨g.dets, g.obs⟩

private theorem find_eq (C : Circuit) (T : Nat) (G : Graph) (m : Nat → Bool) :
    find C.detectors.length T (table (rows G)) (parities m (C.detectors ++ C.observables)) =
      G.findIdx? fun g => g.dets == parities m C.detectors &&& T && g.obs == parities m C.observables := by
  have lt := Tables.parities_lt m C.detectors
  have get (v : Mark) : (table (rows G))[v]? = (rows G).findIdx? (· == v) :=
    (table_get (rows G) 0 v).trans Option.map_id'
  have first : parities m (C.detectors ++ C.observables) % 2 ^ C.detectors.length = parities m C.detectors := by
    rw [Exact.parities_append, Nat.add_mul_mod_self_left, Nat.mod_eq_of_lt lt]
  have second : parities m (C.detectors ++ C.observables) >>> C.detectors.length = parities m C.observables := by
    rw [Exact.parities_append, Nat.shiftRight_eq_div_pow, Nat.add_mul_div_left _ _ (Nat.two_pow_pos _),
      Nat.div_eq_of_lt lt, Nat.zero_add]
  rw [find, get, first, second, rows, List.findIdx?_map]
  congr 1
  funext g
  apply Bool.eq_iff_iff.2
  rw [Bool.and_eq_true, beq_iff_eq, beq_iff_eq]
  show (Mark.mk _ _ == Mark.mk _ _) = true ↔ _
  rw [beq_iff_eq, Mark.mk.injEq]

/-- The channels for the symptoms of a circuit. -/
def ofSymptoms (C : Circuit) (G : Graph) : List Channel :=
  let r := table (rows G)
  channels (C.detectors ++ C.observables) (find C.detectors.length (2 ^ C.detectors.length - 1) r) C.ops

/-- The channels for a part of a matching graph, which sees only the detectors that it touches. -/
def ofPart (C : Circuit) (G : Graph) : List Channel :=
  let r := table (rows G)
  let T := G.touched
  channels (C.detectors ++ C.observables) (find C.detectors.length T r) C.ops

/-- What is printed for the cluster route is the list in the law of its draws. -/
theorem ofSymptoms_eq (C : Circuit) (G : Graph) : ofSymptoms C G = C.symptomChannels G := by
  rw [ofSymptoms, channels_eq, Circuit.symptomChannels]
  congr 1
  funext m
  rw [find_eq, Circuit.symptom, Nat.and_two_pow_sub_one_of_lt_two_pow (Tables.parities_lt m C.detectors)]

/-- What is printed for the chain route is the list in the law of its draws. -/
theorem ofPart_eq (C : Circuit) (G : Graph) : ofPart C G = C.channels G := by
  rw [ofPart, channels_eq, Circuit.channels]
  congr 1
  funext m
  rw [find_eq, Graph.mark]

end LerProof.Listing

namespace LerProof.Load
open DecoderProof
open Lean Meta Elab Command

private def naturals (e : Expr) : MetaM (List Nat) := do return (← (← entriesOf e).mapM natOf).toList

private def faultOf (e : Expr) : MetaM Fault := do
  let (_, a) ← partsOf e
  return ⟨← natOf a[0]!, ← naturals a[1]!, ← naturals a[2]!, ← naturals a[3]!⟩

private def operationOf (e : Expr) : MetaM Op := do
  let (c, a) ← partsOf e
  if c = ``Op.noise then return .noise (← (← entriesOf a[0]!).mapM faultOf).toList
  match c, (← a.mapM natOf).toList with
  | ``Op.H, [q] => return .H q
  | ``Op.S, [q] => return .S q
  | ``Op.CX, [a, b] => return .CX a b
  | ``Op.CZ, [a, b] => return .CZ a b
  | ``Op.R, [q] => return .R q
  | ``Op.M, [q, i] => return .M q i
  | _, _ => throwError "not an operation: {e}"

/-- The circuit that a definition stands for. -/
def circuitOf (e : Expr) : MetaM Circuit := do
  let (_, a) ← partsOf e
  return ⟨← natOf a[0]!, (← (← entriesOf a[1]!).mapM operationOf).toList, (← (← entriesOf a[2]!).mapM naturals).toList,
    (← (← entriesOf a[3]!).mapM naturals).toList⟩

/-- The graph that a definition stands for. -/
def graphOf (e : Expr) : MetaM Graph := do
  return (← (← entriesOf e).mapM fun g => do
    let (_, a) ← partsOf g
    return (⟨← natOf a[0]!, ← naturals a[1]!, ← naturals a[2]!⟩ : Edge)).toList

/-- The text for a circuit, a graph and a list of channels. -/
def operationsText (C : Circuit) (G : Graph) (cs : List Channel) : String :=
  let join (l : List Nat) := " ".intercalate (l.map toString)
  let fault (a : Nat × Option Nat) := s!"{a.1} {(a.2.map toString).getD "none"}"
  "\n".intercalate (s!"unit {C.den}" :: G.map (fun g => s!"mark {join g.D} | {join g.L}")
    ++ cs.map fun c => "operation " ++ " ; ".intercalate (c.map fault)) ++ "\n"

/-- Write a list of channels to a file. -/
def showOperations (circuit graph : Ident) (path : StrLit) (list : Circuit → Graph → List Channel) : CommandElabM Unit := do
  let ns ← getCurrNamespace
  let start ← IO.monoMsNow
  let C ← liftTermElabM (circuitOf (mkConst (ns ++ circuit.getId)))
  let G ← liftTermElabM (graphOf (mkConst (ns ++ graph.getId)))
  let read ← IO.monoMsNow
  let cs := list C G
  IO.FS.writeFile path.getString (operationsText C G cs)
  logInfo m!"{cs.length} noisy operations written; milliseconds: reading {read - start}, evaluation {(← IO.monoMsNow) - read}"

/-- Write `Circuit.symptomChannels circuit graph` to a file. -/
elab "show_symptom_operations " circuit:ident graph:ident path:str : command => atomically do
  showOperations circuit graph path Listing.ofSymptoms

/-- Write `Circuit.channels circuit graph` to a file. -/
elab "show_part_operations " circuit:ident graph:ident path:str : command => atomically do
  showOperations circuit graph path Listing.ofPart

/-! ## The list of the draws -/

/-- Hexadecimal digits.  Long numbers are cut into halves, because `Nat.toDigits` needs a division of the whole number for
each digit. -/
partial def hexOf (x : Nat) : String :=
  if x < 2 ^ 256 then String.ofList (Nat.toDigits 16 x) else
    let half := x.log2 / 8
    let low := hexOf (x % 2 ^ (4 * half))
    hexOf (x >>> (4 * half)) ++ String.ofList (List.replicate (half - low.length) '0') ++ low

/-- The entries of a tree, from left to right. -/
partial def treeEntries (e : Expr) (out : Array Expr := #[]) : MetaM (Array Expr) := do
  match ← partsOf e with
  | (``Tree.leaf, _) => return out
  | (``Tree.node, #[_, l, _, a, r]) => treeEntries r ((← treeEntries l out).push a)
  | _ => throwError "not a tree: {e}"

/-- The numbers in the fields of a structure, from field `lo` on. -/
def fieldsOf (e : Expr) (lo hi : Nat) : MetaM (Array Nat) := do ((← partsOf e).2.extract lo hi).mapM natOf

private def textLine (what : String) (l : Array Nat) : String := s!"{what} {" ".intercalate (l.toList.map toString)}"

/-- The links, the prices and the potentials of the search `base.search`. -/
def searchText (base : Name) : MetaM (Array String) := do
  let env ← getEnv
  unless env.contains (base ++ `search) && env.contains (base ++ `frame) do
    throwError "{base} does not come from the command circuit_certificate"
  -- the fields of `LocalTables`, of its `Tables`, and of their `Shape`
  let (_, T) ← partsOf (mkConst (base ++ `search))
  let (_, links) ← partsOf T[0]!
  let shape ← fieldsOf links[0]! 0 12
  let #[n, m, δ, κ, _, _, _, t, _, _, _, _] := shape | throwError "{base}.shape has other fields"
  let #[W, ρ, _, _, k, s, z, B, G] ← (T.extract 3 12).mapM natOf | throwError "{base}.search has other fields"
  let some gauge := (← fieldsOf (mkConst (base ++ `frame)) 0 4)[3]? | throwError "{base}.frame has other fields"
  let mut out := #[textLine "shape" #[n, m, δ, κ, t], textLine "search" #[W, ρ, s, k, z, B, G], s!"gauge {hexOf gauge}"]
  for l in ← treeEntries links[1]! do out := out.push (textLine "link" (← fieldsOf l 0 4))
  let rows ← treeEntries links[2]!
  let sites ← treeEntries T[1]!
  unless rows.size = n + 2 && sites.size = n + 2 do throwError "{base}.search has another number of nodes"
  let P := 2 ^ 521 - 1
  for row in rows, site in sites do
    let (d, (_, a)) := ((← fieldsOf row 0 1)[0]!, ← partsOf site)
    out := out.push (textLine "node" (#[d] ++ (← (a.extract 0 3).mapM natOf) ++ #[(← natOf a[7]!) % P, (← natOf a[8]!) % P]))
  return out

/-- Write the search behind the draws of the chain route to a file. -/
elab "show_search " run:ident path:str : command => atomically do
  let lines ← liftTermElabM (searchText ((← getCurrNamespace) ++ run.getId))
  IO.FS.writeFile path.getString ("\n".intercalate lines.toList ++ "\n")

/-- The value of a closed number that the kernel can evaluate. -/
def kernelNat (e : Expr) : MetaM Nat := do
  match Kernel.whnf (← getEnv) {} e with
  | .ok v => natOf v
  | .error _ => throwError "the kernel does not evaluate {e}"

/-- The prices, the start edges and the numbers of logical operators of the certificate `base`. -/
def operatorsText (base : Name) (top : Nat) : MetaM (Array String) := do
  let env ← getEnv
  let (some counted, some price) := (env.find? (base ++ `pass ++ `counted), env.find? (base ++ `price))
    | throwError "{base} does not come from the command cluster_certificate"
  let some unit := price.value? >>= (·.getAppArgs[1]?) | throwError "{base}.price has another form"
  let #[most, sum] := counted.type.getAppArgs.extract 4 6 | throwError "{base}.pass.counted has another form"
  let mut out := #[textLine "unit" #[← natOf unit], textLine "largest" #[← natOf most], textLine "sum" #[← natOf sum]]
  let prices ← (← entriesOf (mkConst (base ++ `symptoms))).mapM fun g => return (← fieldsOf g 0 1)[0]!
  out := out.push (textLine "prices" prices)
  for s in ← entriesOf (mkConst (base ++ `starts)) do
    let (_, a) ← partsOf s
    out := out.push (textLine "start" #[← natOf a[0]!, ← natOf a[2]!])
  for w in [1:top + 1] do
    out := out.push (textLine "size" #[w, ← kernelNat (mkApp (mkConst (base ++ `number)) (lit w))])
  return out

/-- Write the numbers behind the list of the draws of the cluster route to a file. -/
elab "show_operators " run:ident top:num path:str : command => atomically do
  let lines ← liftTermElabM (operatorsText ((← getCurrNamespace) ++ run.getId) top.getNat)
  IO.FS.writeFile path.getString ("\n".intercalate lines.toList ++ "\n")

end LerProof.Load
