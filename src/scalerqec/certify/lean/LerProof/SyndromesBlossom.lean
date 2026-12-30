import LerProof.SyndromesEnds
import LerProof.OneEvent
/-!
# The exact sum over all syndromes: both ends for `blossom`

`blossom` always has an answer, if there are at most as many detectors as its limit, and it is one of the lightest corrections.  So both ends are about one event,
`c = ⊥ ∨ c ≠ L(T)`, and what is between them are only the syndromes with two lightest corrections that differ, and rounding.
-/
namespace LerProof.Syndromes
open DecoderProof DecoderProof.IR DecoderProof.IR.Named

variable [Named.Limits] {C : Circuit} {X : Experiment} {part : Nat → Nat} {sel : List Nat} {G : Graph} {low high : Rat} {M : Plan} {B : Board} {turns n : Nat} {p : Stmt}

/-- **The lower end for `blossom`** on what it sees of the detectors.  The board has the edges of `G` in another order. -/
theorem blossom_sum_lower (sum : Sum C sel G low high) (shows : C.Shows X part) (same : ∀ s, select sel (part s) = select sel s) (order : B.graph.Perm G)
    (h : Blossoms M B turns p) (r : Reached B) (count : C.detectors.length = n) (size : B.detectors = n) (few : n ≤ cap) : Derives (blossom M B turns p) X X.noneOrOther .ge low :=
  answer_lower (sum.perm order) shows same (blossom_computes h) (blossom_always h r size few) fun T => count ▸ shows.small T

/-- **The upper end for `blossom`** on what it sees of the detectors. -/
theorem blossom_sum_upper (sum : Sum C sel G low high) (shows : C.Shows X part) (same : ∀ s, select sel (part s) = select sel s) (order : B.graph.Perm G)
    (h : Blossoms M B turns p) (r : Reached B) (count : C.detectors.length = n) (size : B.detectors = n) (few : n ≤ cap) : Derives (blossom M B turns p) X X.noneOrOther .le high :=
  answer_upper (sum.perm order) shows same (blossom_computes h) (blossom_always h r size few) fun T => count ▸ shows.small T

end LerProof.Syndromes
