import DecoderProof.Searched
/-!
# The memory of the programs that check proposals, made quickly

`Checker.image` is written so that proofs about it are short: it goes through all edges for each detector, many times.  `layout`
goes through them once and makes the same memory (`layout_image`).  Its tables serve all shots.  `Searched.layout` and
`Searched.layout_image` do this for `Searched.image`.
-/
namespace DecoderProof.Checker

/-- Add an edge with its number to the lists of its detectors. -/
def enter (n : Nat) (g : Edge × Nat) (A : Array (List (Nat × Nat))) : Array (List (Nat × Nat)) :=
  match g.1.D with
  | [x] => A.modify x ((n, g.2) :: ·)
  | [x, y] => if x = y then A.modify x ((y, g.2) :: ·) else (A.modify x ((y, g.2) :: ·)).modify y ((x, g.2) :: ·)
  | _ => A

/-- `near` for all detectors. -/
def nears (G : Graph) (n : Nat) : Array (List (Nat × Nat)) := G.zipIdx.foldr (enter n) (Array.replicate n [])

private theorem nears_of (n a : Nat) (h : a < n) : ∀ l : List (Edge × Nat),
    (l.foldr (enter n) (Array.replicate n []))[a]? = some (l.filterMap fun g => (across n a g.1).map (·, g.2))
  | [] => by simp [h]
  | g :: l => by
    have ih := nears_of n a h l
    rw [List.foldr_cons, enter, List.filterMap_cons]
    split
    · rename_i x e
      rw [Array.getElem?_modify, ih]
      by_cases xa : x = a <;> simp [across, e, xa]
    · rename_i x y e
      by_cases xy : x = y
      · subst xy
        rw [if_pos rfl, Array.getElem?_modify, ih]
        by_cases xa : x = a <;> simp [across, e, xa]
      · rw [if_neg xy, Array.getElem?_modify, Array.getElem?_modify, ih]
        by_cases xa : x = a
        · have ya : ¬ y = a := fun h => xy (xa.trans h.symm)
          simp [across, e, xa, ya]
        · by_cases ya : y = a <;> simp [across, e, xa, ya]
    · rename_i one two
      have none : across n a g.1 = none := by
        unfold across
        split
        · rename_i e; exact absurd e (one _)
        · rename_i e; exact absurd e (two _ _)
        · rfl
      rw [none]
      exact ih

private theorem enter_size (n : Nat) (g : Edge × Nat) (A : Array (List (Nat × Nat))) : (enter n g A).size = A.size := by
  unfold enter
  split
  · exact Array.size_modify ..
  · split
    · exact Array.size_modify ..
    · rw [Array.size_modify, Array.size_modify]
  · rfl

theorem nears_eq (G : Graph) (n : Nat) : (nears G n).toList = (List.range n).map (near G n) := by
  have size : (nears G n).size = n := by
    unfold nears
    generalize G.zipIdx = l
    induction l with
    | nil => simp
    | cons g l ih => rw [List.foldr_cons, enter_size, ih]
  apply List.ext_getElem?
  intro a
  rw [Array.getElem?_toList, List.getElem?_map]
  by_cases h : a < n
  · rw [List.getElem?_range h, nears, nears_of n a h]; rfl
  · rw [Array.getElem?_eq_none (by omega), List.getElem?_eq_none (by rw [List.length_range]; omega)]; rfl

/-- For lists of these lengths, one after the other: where each of them starts, and its length. -/
def heads (at_ : Nat) : List Nat → List Nat
  | [] => []
  | l :: ls => at_ :: l :: heads (at_ + 2 * l) ls

private theorem heads_append (ls : List Nat) (at_ l : Nat) : heads at_ (ls ++ [l]) = heads at_ ls ++ [at_ + 2 * ls.sum, l] := by
  induction ls generalizing at_ with
  | nil => simp [heads]
  | cons k ls ih => rw [List.cons_append, heads, ih, heads, List.sum_cons]; simp; omega

private theorem heads_eq (at_ : Nat) (f : Nat → Nat) (n : Nat) :
    (List.range n).flatMap (fun a => [at_ + 2 * ((List.range a).map f).sum, f a]) = heads at_ ((List.range n).map f) := by
  induction n with
  | zero => rfl
  | succ n ih => rw [List.range_succ, List.flatMap_append, ih, List.map_append, List.map_singleton, heads_append]; simp

/-- The tables for a graph, and with them the memory for a syndrome and a proposal. -/
def layout (G : Graph) (n : Nat) : Nat → List Nat → List Nat :=
  let near := (nears G n).toList
  let lengths := near.map List.length
  let lists := 8 + 4 * G.length
  let fired := lists + 2 * n + 2 * lengths.sum
  let rooms := fired + (n + 1) + (n + 1)
  let tables := G.flatMap (record n) ++ (heads (lists + 2 * n) lengths ++ (near.flatMap (·.flatMap fun e => [e.1, rooms + e.2]) ++
    (List.replicate (n + 1) 0 ++ (List.replicate (n + 1) 0 ++ G.map fun g => 2 * g.w))))
  fun s words =>
    let on := firing s n
    [n, fired, fired + (n + 1), rooms + G.length, words.length, 8, lists, G.length] ++ (tables ++ (on.length :: on ++ words.map (· % IR.size)))

/-- **It is the same memory.** -/
theorem layout_image (G : Graph) (n s : Nat) (words : List Nat) : layout G n s words = image G n s words := by
  have lengths : ((List.range n).map (near G n)).map List.length = (List.range n).map fun a => (near G n a).length := by
    rw [List.map_map]; rfl
  unfold layout
  simp only [nears_eq, lengths]
  rw [image, parts, ← heads_eq, List.flatMap_map]
  simp only [places, List.flatten_cons, List.flatten_nil, List.append_nil, List.append_assoc]

end DecoderProof.Checker

namespace DecoderProof.Searched
open IR

/-- The tables for a graph, and with them the memory for a syndrome and a proposal. -/
def layout (G : Graph) (n κ : Nat) : Nat → List Nat → List Nat :=
  let masks := (G.map (·.dets)).zipIdx
  let near := (List.range n).map fun d => (masks.filter fun g => g.1.testBit d).map (·.2)
  let ends := G.map (·.D)
  let weights := G.map (·.w)
  let T := placesOf n G.length κ ends.flatten.length near.flatten.length
  let lists := T.flips + T.m
  let first := [T.n, T.m, T.κ, T.ends, T.near, T.weight, T.flips, T.limit, T.room, T.fired, T.stack, T.proposal, size - 1, 0]
  let tables := heads lists ends ++ (heads (lists + ends.flatten.length) near ++ (weights ++ (G.map (·.obs) ++ (ends.flatten ++
    (near.flatten ++ (weights ++ weights))))))
  let stack := List.replicate (3 * G.length) 0
  fun s words => first ++ (T.proposal + words.length) :: (tables ++
    ((List.range n).map (fun d => (s.testBit d).toNat) ++ (stack ++ words.map (· % size))))

/-- **It is the same memory.** -/
theorem layout_image (G : Graph) (n κ s : Nat) (words : List Nat) : layout G n κ s words = image G n κ s words := by
  have near : ((List.range n).map fun d => (((G.map (·.dets)).zipIdx).filter fun g => g.1.testBit d).map (·.2)) =
      (List.range n).map (edgesAt G) := by
    refine List.map_congr_left fun d _ => ?_
    rw [edgesAt, List.zipIdx_map, List.filter_map, List.map_map]; rfl
  unfold layout
  simp only [near]
  simp only [image, parts, List.flatten_cons, List.flatten_nil, List.append_nil, List.append_assoc, List.cons_append, List.nil_append]

end DecoderProof.Searched
