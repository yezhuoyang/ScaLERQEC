import DecoderProof.Laid
/-!
# The memory of a large graph, computed by the kernel

`tables` looks up each edge by its number, which takes a time with the square of the number of edges.  `quick` goes through the list of the edges
once for the table `g.ends`, and once for each detector for the table `g.near`.  `tables_quick` says that the numbers are the same.  To compare two
long lists the kernel needs little memory with `same`.
-/
namespace DecoderProof.IR.Named
open Plan
variable {M : Plan} {B : Board}

/-- All lists of a table. -/
def lists (B : Board) : Bool → List (List Nat)
  | false => B.graph.map Edge.D
  | true => (List.range B.detectors).map fun d => (B.graph.zipIdx.filter fun g => g.1.D.contains d).map (·.2)

private theorem ends_all (l : Graph) : (List.range l.length).map (fun e => (l[e]?.map Edge.D).getD []) = l.map Edge.D := by
  refine List.ext_getElem? fun i => ?_
  rw [List.getElem?_map, List.getElem?_map]
  by_cases h : i < l.length
  · rw [List.getElem?_range h, List.getElem?_eq_getElem h]
    show some ((l[i]?.map Edge.D).getD []) = some _
    rw [List.getElem?_eq_getElem h]; rfl
  · rw [List.getElem?_eq_none (by simpa using h), List.getElem?_eq_none (Nat.not_lt.1 h)]; rfl

private theorem near_all (l : Graph) (q : Edge → Bool) :
    ((List.range l.length).filter fun e => ((l[e]?).map q).getD false) = (l.zipIdx.filter fun g => q g.1).map (·.2) := by
  have : List.range l.length = l.zipIdx.map (·.2) := by rw [List.zipIdx_map_snd, List.range_eq_range']
  rw [this, List.filter_map]
  congr 1
  refine List.filter_congr fun g i => ?_
  have := (List.mem_zipIdx_iff_getElem? (x := g)).1 i
  show ((l[g.2]?).map q).getD false = _
  rw [this]; rfl

theorem lists_right (near : Bool) : lists B near = (List.range (B.rows near)).map (B.list near) := by
  cases near with
  | false => exact (ends_all B.graph).symm
  | true =>
    refine List.map_congr_left fun d _ => ?_
    rw [← near_all B.graph fun g => g.D.contains d]
    refine List.filter_congr fun e _ => ?_
    show _ = (((B.graph[e]?).map Edge.D).getD []).contains d
    cases B.graph[e]? <;> rfl

/-- The same as `content`. -/
def contentQuick (M : Plan) (B : Board) (s : Nat) : Key → List Nat
  | .list near => let ls := lists B near
    heads (s + ls.length + 1) ls ++ ls.flatten
  | k => content M B s k

/-- The same as `lay`, but the length of each part is in the result. -/
def layQuick (M : Plan) (B : Board) : Nat → List Key → List (Nat × List Nat)
  | _, [] => []
  | s, k :: ks => let c := contentQuick M B s k
    (s, c) :: layQuick M B (s + c.length) ks

/-- The same as `tables`. -/
def quick (M : Plan) (B : Board) (turns : Nat) : List Nat :=
  let laid := layQuick M B M.keys.length M.keys
  let rest := (laid.map (·.2)).flatten
  List.zipWith (fun k p => cellOf B turns (M.keys.length + rest.length) k p.1) M.keys laid ++ rest

theorem tables_quick {turns : Nat} : tables M B turns = quick M B turns := by
  have same (s : Nat) (k : Key) : contentQuick M B s k = content M B s k := by
    cases k <;> try rfl
    show heads _ (lists B _) ++ _ = _
    rw [lists_right]; rfl
  have all (l : List Key) : ∀ s, layQuick M B s l = lay M B s l := by
    induction l with
    | nil => exact fun _ => rfl
    | cons k l ih => intro s; simp only [layQuick, lay, same, ih]
  unfold tables quick rest
  rw [all]

/-- Whether two lists are equal, written with the recursor, so that the kernel keeps no part of the lists that it has compared. -/
noncomputable def same (l : List Nat) : List Nat → Bool :=
  List.rec (fun l' => l'.isEmpty) (fun a _ next l' => List.rec false (fun b rest _ => cond (Nat.beq a b) (next rest) false) l') l

theorem same_right : ∀ {l l' : List Nat}, same l l' = true → l = l'
  | [], [], _ => rfl
  | [], _ :: _, h => nomatch h
  | _ :: _, [], h => nomatch h
  | a :: l, b :: l', h => by
    have h : cond (Nat.beq a b) (same l l') false = true := h
    cases e : Nat.beq a b with
    | true => rw [e] at h; rw [Nat.eq_of_beq_eq_true e, same_right (l := l) (l' := l') h]
    | false => rw [e] at h; exact nomatch h

/-- **These are the numbers in the memory.** -/
theorem tables_of {turns : Nat} {l : List Nat} (h : same (quick M B turns) l = true) : tables M B turns = l := tables_quick.trans (same_right h)

end DecoderProof.IR.Named
