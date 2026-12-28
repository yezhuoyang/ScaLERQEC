import LogicalQ.NoiseTable
/-!
# Short forms of the numbers in a table

`z/3 + z/3 + z/3 + 12·(o/12)` with `z = p·η/(1 + η)` and `o = p/(1 + η)` is `p`, but nobody sees it.  So a table can show both, if `Model.ShortRight` is
proved.  Which short forms there are is an idea of the program that writes the text; that they are right is not.
-/
set_option linter.dupNamespace false
namespace LogicalQ.Noise

/-- `Row.chance` as a rate, for `size` qubits, or for `w`: with one channel `p`, and else `1 − (1 − p)²·(1 − q)`. -/
def Row.some (r : Row) : Rate :=
  let one := !r.more && r.size = 1
  match r.hits with
  | [] => .num 0 0
  | h :: hs =>
    let rest := fun h : Hit =>
      let a := Rate.sub (.num 1 0) h.some
      if one || !h.each then a else .pow a (if r.more then .name "w" else .num r.size 0)
    if hs = [] && (one || !h.each) then h.some else .sub (.num 1 0) (hs.foldl (fun a h => .mul a (rest h)) (rest h))

/-- The names of the qubits in the first rule of a row. -/
def Row.names (r : Row) : List String := (r.rules.head?.map (·.1.qubits)).getD []

/-- The numbers of a row, and a short form of them. -/
structure Short where
  size : ℕ
  more : Bool
  names : List String
  hits : List Hit
  form : Rate
deriving DecidableEq

namespace Model
variable {M : Model} {short : List (Rate × Rate)}

/-- **What the short forms say**: if `(a, b)` is one of them, then in every row that shows `a`, something happens with the probability `b`, for all values in
the range and all qubits. -/
def ShortRight (M : Model) (short : List (Rate × Rate)) : Prop := ∀ V, M.InRange V → ∀ x ∈ short, ∀ r ∈ M.table, r.some = x.1 →
  ∀ qs : List ℕ, Sized r.size r.more qs.length → r.chance (M.values V) qs = x.2.at ((M.values V).bind r.names qs)

def shorts (M : Model) (short : List (Rate × Rate)) : List Short :=
  (short.flatMap fun x => (M.table.filter fun r => r.some = x.1).map fun r => ⟨r.size, r.more, r.names, r.hits, x.2⟩).eraseDups

/-- One equation for each of these rows is enough. -/
theorem short_right {l : List Short} (hl : M.shorts short = l) (h : ∀ V, M.InRange V → ∀ s ∈ l, ∀ qs : List ℕ, Sized s.size s.more qs.length →
    1 - (s.hits.map fun h => (1 - h.some.at ((M.values V).bind h.names qs)) ^ h.times qs.length).prod = s.form.at ((M.values V).bind s.names qs)) :
    M.ShortRight short := fun V hV x hx r hr he qs hq =>
  h V hV ⟨r.size, r.more, r.names, r.hits, x.2⟩ (hl ▸ List.mem_eraseDups.2 (List.mem_flatMap.2
    ⟨x, hx, List.mem_map.2 ⟨r, List.mem_filter.2 ⟨hr, decide_eq_true he⟩, rfl⟩⟩)) qs hq
end Model
end LogicalQ.Noise
