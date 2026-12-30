import DecoderProof.Order
/-!
# One turn of the search, in the registers of the program

The lemmas of `Levels` in the form in which the derivation of `Fewest(K, q)` asks for them: with the program's sums modulo 2^32, and with a name for the level
below (`J = p + 1`).
-/
namespace DecoderProof.IR.Named.Levels
open Table BitRows Eliminate Order

variable {B : Board} {x t s a z : Nat → Bool} {e v nx todo list : Nat → Nat} {T : Choice} {at' b c d f h i j k m n p r r' u w q J K E D W most off on : Nat}
  {l rest : List Nat} {P : Prop}

/-! ## Numbers in registers -/

theorem up (lt : J < 4294967295) : (J + 1) % 4294967296 = J + 1 := by omega
theorem back (pos : ¬n = 0) (le : n ≤ m) (lt : m < 4294967296) : (n + (4294967296 - 1)) % 4294967296 + 1 = n := by omega
theorem down (pos : 0 < J) (le : J ≤ m) (mK : m ≤ K) (hK : K < 2000) : ∃ p, (J + (4294967296 - 1)) % 4294967296 = p ∧ J = p + 1 := ⟨J - 1, by omega, by omega⟩
theorem width (hq : q < 20) : 2 ^ q < 1048576 := Nat.pow_lt_pow_right (by decide) hq

/-! ## How long the lists are -/

theorem ends_le [good : B.Good] : (sumAll (B.ends h) fun _ => 1) ≤ B.detectors := members_le (good.nodup_ends h) fun _ => good.ends_lt
theorem near_few (few : ∀ d, d < B.detectors → (B.near d).length ≤ W) : ∀ d, d < B.detectors → (sumAll (B.near d) fun _ => 1) ≤ W :=
  fun d hd => by rw [sum_ones]; exact few d hd

/-! ## Before the first turn -/

theorem count_more [B.Good] (now : n + (1 + r) = sumAll (B.ends h) fun _ => 1) (low : B.detectors < 1048576) : (n + 1) % 4294967296 + r = sumAll (B.ends h) fun _ => 1 := by
  have := ends_le (B := B) (h := h); omega
theorem count_all [B.Good] (now : n + 0 = sumAll (B.ends h) fun _ => 1) : n ≤ B.detectors := by have := ends_le (B := B) (h := h); omega

theorem most_new (now : n + 0 = sumAll (B.ends h) fun _ => 1) (old : ∀ d, d < h → (sumAll (B.ends d) fun _ => 1) ≤ m) (less : m < n) (hd : d < (h + 1) % 4294967296) :
    (sumAll (B.ends d) fun _ => 1) ≤ n := by
  rcases (by omega : d < h ∨ d = h) with lt | rfl
  · exact Nat.le_trans (old d lt) (Nat.le_of_lt less)
  · exact Nat.le_of_eq now.symm
theorem most_old (now : n + 0 = sumAll (B.ends h) fun _ => 1) (old : ∀ d, d < h → (sumAll (B.ends d) fun _ => 1) ≤ m) (le : n ≤ m) (hd : d < (h + 1) % 4294967296) :
    (sumAll (B.ends d) fun _ => 1) ≤ m := by
  rcases (by omega : d < h ∨ d = h) with lt | rfl
  · exact old d lt
  · exact Nat.le_trans (Nat.le_of_eq now.symm) le

theorem copied_one (old : ∀ d, d < i → z d = a d) (hd : d < (i + 1) % 4294967296) : (if d = i then a i else z d) = a d := by
  by_cases l : d = i
  · rw [if_pos l, l]
  · rw [if_neg l]; exact old d (by omega)

theorem first_left (same : ∀ d, d < i → t d = s d) (none : ∀ i, i < B.graph.length → x i = false) (le : D ≤ i) (hd : d < D) :
    (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat ^^^ if i = B.graph.length then 1 else 0 :=
  next_none (fun d hd => by
    rw [same d (by omega), xorAll_zero fun i mem => by rw [none i (Board.mem_near.1 mem).1]; rfl, Nat.xor_zero]) (Nat.le_refl _) hd

theorem never (none : ∀ i, i < E → x i = false) (hi : i < E) (one : x i = true) : P := by rw [none i hi] at one; cases one

/-! ## The scan for a lit detector -/

theorem lit_next (count : c = sumAll (between 0 d) fun u => (t u).toNat) (yes : t d = true) (hd : d < D) (low : D < 1048576) :
    (c + 1) % 4294967296 = sumAll (between 0 ((d + 1) % 4294967296)) fun u => (t u).toNat := by
  have := lit_low count
  rw [up (by omega), up (by omega)]; exact lit_more count yes
theorem lit_stay (count : c = sumAll (between 0 d) fun u => (t u).toNat) (no : t d = false) (hd : d < D) (low : D < 1048576) :
    c = sumAll (between 0 ((d + 1) % 4294967296)) fun u => (t u).toNat := by
  rw [up (by omega)]; exact lit_same count no
/-- The first lit detector, as the scan says it. -/
abbrev Scanned (B : Board) (t : Nat → Bool) (c d w : Nat) : Prop :=
  c = 0 ∨ ((w < B.detectors ∧ w < d) ∧ t w = true) ∧ ∀ u, u < B.detectors → u < w → t u = false
theorem lit_new (count : c = sumAll (between 0 d) fun u => (t u).toNat) (zero : c < 1) (yes : t d = true) (hd : d < B.detectors) (low : B.detectors < 1048576) :
    Scanned B t n ((d + 1) % 4294967296) d := by
  refine .inr ⟨⟨⟨hd, by omega⟩, yes⟩, fun u _ lt => ?_⟩
  have := sum_has (f := fun u => (t u).toNat) (mem_between.2 ⟨Nat.zero_le u, lt⟩)
  cases o : t u with
  | false => rfl
  | true => simp only [o, Bool.toNat_true] at this; omega
theorem lit_kept (scan : Scanned B t c d w) (pos : ¬c < 1) (hd : d < B.detectors) (low : B.detectors < 1048576) : Scanned B t n ((d + 1) % 4294967296) w := by
  rcases scan with zero | ⟨⟨⟨hw, lt⟩, yes⟩, first⟩
  · omega
  · exact .inr ⟨⟨⟨hw, by omega⟩, yes⟩, first⟩
theorem lit_skip (scan : Scanned B t c d w) (hd : d < B.detectors) (low : B.detectors < 1048576) : Scanned B t c ((d + 1) % 4294967296) w :=
  scan.imp_right fun ⟨⟨⟨hw, lt⟩, yes⟩, first⟩ => ⟨⟨⟨hw, by omega⟩, yes⟩, first⟩
theorem lit_there (scan : Scanned B t c d w) (pos : 1 ≤ c) : Lit B t w := by
  rcases scan with zero | ⟨⟨⟨hw, _⟩, yes⟩, first⟩
  · omega
  · exact ⟨⟨hw, yes⟩, fun d lt => first d (by omega) lt⟩
theorem none_lit (left : ∀ d, d < D → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat) (count : c = sumAll (between 0 n) fun u => (t u).toNat)
    (zero : c < 1) (le : n ≤ D) (ge : D ≤ n) (hd : d < D) : (s d).toNat = xorAll (B.near d) fun i => (x i).toNat := by
  obtain rfl : n = D := Nat.le_antisymm le ge
  exact explained_now left (by omega) hd

/-! ## The list of edges to try -/

theorem list_room (count : n + (1 + r) ≤ sumAll (B.near h) fun _ => 1) (hh : h < B.detectors) (few : ∀ d, d < B.detectors → (B.near d).length ≤ W) : n < W := by
  have := near_few few h hh; omega
theorem list_more (count : n + (1 + r) ≤ sumAll (B.near h) fun _ => 1) : (n + 1) % 4294967296 + r ≤ sumAll (B.near h) fun _ => 1 := by
  omega

/-- What is known of the edges in the list. -/
abbrev Fits (B : Board) (x : Nat → Bool) (r at' i : Nat) : Prop := ((i < B.graph.length ∧ r ≤ i) ∧ x i = false) ∧ ∃ b, b ∈ B.near at' ∧ b = i
theorem listed_yes (before : ∀ i, i < W → i < n → Fits B x r at' (list i)) (there : ∃ b, b ∈ B.near at' ∧ b = h) (le : r ≤ h) (no : x h = false)
    (hi : i < W) (lt : i < (n + 1) % 4294967296) : Fits B x r at' (if i = n then h else list i) :=
  list_yes (P := Fits B x r at') before ⟨⟨⟨by obtain ⟨_, mem, rfl⟩ := there; exact (Board.mem_near.1 mem).1, le⟩, no⟩, there⟩ hi (by omega)

theorem whole_put (before : ∀ d, d ∈ l → r ≤ d → x d = false → (∃ i, i < W ∧ i < n ∧ list i = d) ∨ ∃ i, (i = p ∨ i ∈ rest) ∧ i = d) (hn : n < W) (small : W < 1048576)
    (mem : d ∈ l) (le : r ≤ d) (no : x d = false) : (∃ i, i < W ∧ i < (n + 1) % 4294967296 ∧ (if i = n then p else list i) = d) ∨ ∃ i, i ∈ rest ∧ i = d := by
  rcases before d mem le no with ⟨i, hi, lt, is⟩ | ⟨i, rfl | mem, is⟩
  · exact .inl ⟨i, hi, by omega, by rw [if_neg (by omega)]; exact is⟩
  · exact .inl ⟨n, hn, by omega, by rw [if_pos rfl]; exact is⟩
  · exact .inr ⟨i, mem, is⟩
theorem whole_skip (before : ∀ d, d ∈ l → r ≤ d → x d = false → (∃ i, i < W ∧ i < n ∧ list i = d) ∨ ∃ i, (i = p ∨ i ∈ rest) ∧ i = d) (out : ¬(r ≤ p ∧ x p = false))
    (mem : d ∈ l) (le : r ≤ d) (no : x d = false) : (∃ i, i < W ∧ i < n ∧ list i = d) ∨ ∃ i, i ∈ rest ∧ i = d := by
  rcases before d mem le no with one | ⟨i, rfl | mem, is⟩
  · exact .inl one
  · exact absurd ⟨by rw [is]; exact le, by rw [is]; exact no⟩ out
  · exact .inr ⟨i, mem, is⟩
theorem whole_end (before : ∀ d, d ∈ l → r ≤ d → x d = false → (∃ i, i < W ∧ i < n ∧ list i = d) ∨ ∃ _ : Nat, False) (mem : d ∈ l) (le : r ≤ d) (no : x d = false) :
    ∃ i, i < W ∧ i < n ∧ list i = d := by
  rcases before d mem le no with one | ⟨_, no⟩
  · exact one
  · cases no

theorem in_list (before : ∀ i, i < W → i < n → Fits B x r at' (list i)) (hi : i < W) (lt : i < n) : list i < B.graph.length := (before i hi lt).1.1.1

/-! ## The choice -/

theorem two_more [B.Good] (all : on + off + (1 + r) = sumAll (B.ends h) fun _ => 1) (low : B.detectors < 1048576) : on + off + (1 + r) < 1048576 := by
  have := ends_le (B := B) (h := h); omega
theorem on_yes (before : on + ((t d).toNat + r) = n) (yes : t d = true) (low : on + off + (1 + r') < 1048576) : (on + 1) % 4294967296 + r = n := by
  rw [yes, Bool.toNat_true] at before; omega
theorem on_no (before : on + ((t d).toNat + r) = n) (no : t d = false) : on + r = n := by
  rw [no, Bool.toNat_false] at before; omega

/-- The test in registers. -/
theorem test_words [B.Good] (lit : on + 0 = sumAll (B.ends h) fun d => (t d).toNat) (all : on + off + 0 = sumAll (B.ends h) fun _ => 1)
    (count : c = sumAll (between 0 u) fun d => (t d).toNat) (hu : u ≤ B.detectors) (hm : most ≤ B.detectors) (low : B.detectors < 1048576)
    (jm : j ≤ m) (mK : m ≤ K) (hK : K < 2000) :
    ((c + off) % 4294967296 + most) % 4294967296 ≤ (most * j % 4294967296 + on) % 4294967296 ↔ Passes B t most j c h := by
  have := lit_low count
  have := ends_le (B := B) (h := h)
  have := Nat.mul_le_mul hm (show j ≤ 2000 by omega)
  show _ ↔ c + (sumAll (B.ends h) fun _ => 1) + most ≤ most * j + 2 * sumAll (B.ends h) fun d => (t d).toNat
  omega

theorem choice_new (is : h = list i) (fits : ∀ i, i < W → i < n → Fits B x r at' (list i)) (hi : i < W) (lt : i < n) (pos : 0 < j) (test : Passes B t most j c h) :
    h = E ∨ (((((∃ b, b ∈ B.near at' ∧ b = h) ∧ h < B.graph.length) ∧ r ≤ h) ∧ x h = false) ∧ 0 < j) ∧ Passes B t most j c h := by
  subst is
  have ⟨⟨⟨low, le⟩, no⟩, there⟩ := fits i hi lt
  exact .inr ⟨⟨⟨⟨⟨there, low⟩, le⟩, no⟩, pos⟩, test⟩
theorem tried_none (before : First B t list most j c n i p) (out : n ≤ i) (lt : b < n) (pos : 0 < j) :
    list b < B.graph.length ∧ (Passes B t most j c (list b) → p ≤ list b) := before b (by omega) lt pos
theorem tried_new (is : h = list i) (before : First B t list most j c n i p) (low : h < B.graph.length) (less : h < p) (hb : b < (i + 1) % 4294967296) (lt : b < n) (pos : 0 < j) :
    list b < B.graph.length ∧ (Passes B t most j c (list b) → h ≤ list b) := by
  subst is; exact first_yes before low less b (by omega) lt pos
theorem tried_old (is : h = list i) (before : First B t list most j c n i p) (low : h < B.graph.length) (no : ¬((h < p ∧ 0 < j) ∧ P)) (words : P ↔ Passes B t most j c h)
    (hb : b < (i + 1) % 4294967296) (lt : b < n) (pos : 0 < j) : list b < B.graph.length ∧ (Passes B t most j c (list b) → p ≤ list b) := by
  subst is
  refine first_no before (fun _ => low) (fun _ pos test => ?_) b (by omega) lt pos
  exact Nat.le_of_not_lt fun less => no ⟨⟨less, pos⟩, words.2 test⟩
theorem taken (move : p = E ∨ (((((∃ b, b ∈ l ∧ b = p) ∧ p < E) ∧ r ≤ p) ∧ x p = false) ∧ 0 < j) ∧ P) (hp : p < E) : p ∈ l ∧ r ≤ p ∧ x p = false ∧ 0 < j ∧ P := by
  rcases move with is | ⟨⟨⟨⟨⟨⟨_, mem, rfl⟩, _⟩, le⟩, no⟩, pos⟩, test⟩
  · omega
  · exact ⟨mem, le, no, pos, test⟩

/-! ## An edge is put in -/

theorem push_size (js : J = p + 1) (size : (sumAll (between 0 E) fun i => (x i).toNat) + J = m) (hh : h < E) (no : x h = false) :
    (sumAll (between 0 E) fun i => (if i = h then true else x i).toNat) + p = m := by
  have now := sum_change (f := fun i => (x i).toNat) (g := fun i => (if i = h then true else x i).toNat) hh fun d _ ne => by simp only [if_neg ne]
  simp only [if_true, no, Bool.toNat_true, Bool.toNat_false] at now
  omega
theorem push_listed' (js : J = p + 1) (list : Listed x e E k J m) (jk : J < k) (jm : J ≤ m) :
    Listed (fun i => if i = h then true else x i) (fun a => if a = J then h else e a) E k p m := by subst js; exact push_listed list jk jm
theorem push_apart' (js : J = p + 1) (apart : Apart x e E k J m) (hh : h < E) (no : x h = false) :
    Apart (fun i => if i = h then true else x i) (fun a => if a = J then h else e a) E k p m := by subst js; exact push_apart apart hh no
theorem push_last [B.Good] (js : J = p + 1) (is : w = p) (ended : ¬f = 0 ∨ w = 0 ∧ 0 < m) (none : f < 1)
    (left : ∀ d, d < B.detectors → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat) (hh : h < B.graph.length) (no : x h = false)
    (count : c = sumAll (between 0 u) fun d => (t d).toNat) (hu : u ≤ B.detectors) (all : B.detectors ≤ u) (test : Passes B t most J c h) (hd : d < B.detectors) :
    (s d).toNat = xorAll (B.near d) fun i => (if i = h then true else x i).toNat := by
  obtain rfl : u = B.detectors := Nat.le_antisymm hu all
  obtain rfl : p = 0 := by omega
  subst js; subst count
  exact last_explains left hh no test hd

/-- What is known of a set `T` when the list of the edges to try is done: it comes at a level above, or it goes on here, and none of its edges comes before `p`. -/
abbrev Goes (B : Board) (T x : Choice) (e v nx : Nat → Nat) (k j m w p : Nat) : Prop :=
  Comes B T e v nx k (j + 1) m ∨ ((Above T e B.graph.length k j m ∧ ∀ b, b < k → j < b → b ≤ m → ∀ h, h ∈ B.near (v b) → T h = true → New e k b m h → e b ≤ h) ∧
    ∃ h, h ∈ B.near w ∧ T h = true ∧ x h = false) ∧ ∀ h, h ∈ B.near w → T h = true → x h = false → p ≤ h
theorem search_goes [B.Good] (said : Said B T e v nx k j m) (firsts : Firsts B s e v nx k j m) (on : Listed x e B.graph.length k j m) (apart : Apart x e B.graph.length k j m)
    (small : ∀ i, i < B.graph.length → (sumAll (B.ends i) fun _ => 1) ≤ most)
    (left : ∀ d, d < B.detectors → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat) (happened : Happened B s T)
    (few : (sumAll (between 0 B.graph.length) fun i => (T i).toNat) ≤ m) (size : (sumAll (between 0 B.graph.length) fun i => (x i).toNat) + j = m)
    (count : c = sumAll (between 0 u) fun d => (t d).toNat) (hu : u ≤ B.detectors) (all : B.detectors ≤ u) (scan : Scanned B t c u w) (pos : 1 ≤ c)
    (jk : j < k) (jm : j ≤ m) (same : r = nx j) (whole : ∀ h, h ∈ B.near w → r ≤ h → x h = false → ∃ i, i < W ∧ i < n ∧ list i = h)
    (tried : First B t list most j c n b p) (hb : W ≤ b) : Goes B T x e v nx k j m w p := by
  obtain rfl : u = B.detectors := Nat.le_antisymm hu all
  subst same
  rcases now_or_above (comes_of said) firsts on apart left happened (lit_there scan pos) jk jm with later | ⟨_, above, least, ⟨h, mem, _, yes, no⟩, all⟩
  · exact .inl later
  · exact .inr ⟨⟨⟨above, least⟩, h, mem, yes, no⟩, fun h mem yes no =>
      (chosen small left happened on above few size count whole (fun i hi lt pos => tried i (by omega) lt pos) mem (all h mem yes no) yes no).2⟩

theorem push_first [B.Good] (js : J = p + 1) (firsts : Firsts B s e v nx k J m) (left : ∀ d, d < B.detectors → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat)
    (on : Listed x e B.graph.length k J m) (apart : Apart x e B.graph.length k J m) (scan : Scanned B t c u w) (pos : 1 ≤ c) (jm : J ≤ m) (hh : h < B.graph.length)
    (low : B.graph.length < 1048576) :
    Firsts B s (fun a => if a = J then h else e a) (fun a => if a = J then w else v a) (fun a => if a = p then 0 else if a = J then (h + 1) % 4294967296 else nx a) k p m := by
  subst js
  rw [up (by omega)]
  exact push_firsts firsts (fun d hd => left_now left on apart hd) (lit_there scan pos) jm
theorem push_last_one [B.Good] (js : J = p + 1) (stacked : Stacked B e v nx k J m) (scan : Scanned B t c u w) (pos : 1 ≤ c) (mem : h ∈ B.near w) (low : B.graph.length < 1048576) :
    Stacked B (fun a => if a = J then h else e a) (fun a => if a = J then w else v a) (fun a => if a = p then 0 else if a = J then (h + 1) % 4294967296 else nx a) k p m := by
  subst js
  have := (Board.mem_near.1 mem).1
  rw [up (by omega)]
  exact push_stacked stacked mem (lit_there scan pos).1.1
theorem push_come [B.Good] (js : J = p + 1) (goes : Goes B T x e v nx k J m w h) (firsts : Firsts B s e v nx k J m) (stacked : Stacked B e v nx k J m)
    (left : ∀ d, d < B.detectors → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat)
    (on : Listed x e B.graph.length k J m) (apart : Apart x e B.graph.length k J m) (scan : Scanned B t c u w) (pos : 1 ≤ c) (jk : J < k) (jm : J ≤ m) (mem : h ∈ B.near w)
    (low : B.graph.length < 1048576) :
    Said B T (fun a => if a = J then h else e a) (fun a => if a = J then w else v a) (fun a => if a = p then 0 else if a = J then (h + 1) % 4294967296 else nx a) k p m := by
  have hh := (Board.mem_near.1 mem).1
  refine said_of (push_last_one js stacked scan pos mem low) (push_first js firsts left on apart scan pos jm hh low) ?_
  subst js
  rw [up (by omega)]
  rcases goes with later | ⟨⟨⟨above, least⟩, _⟩, first⟩
  · exact push_above later fun a gt => ⟨if_neg (by omega), if_neg (by omega), by rw [if_neg (by omega), if_neg (by omega)]⟩
  · exact push above least on jk jm mem first

/-- The edges that have been tried at this level are at the same detector. -/
theorem same_place [B.Good] (firsts : Firsts B s e v nx k j m) (left : ∀ d, d < B.detectors → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat)
    (on : Listed x e B.graph.length k j m) (apart : Apart x e B.graph.length k j m) (scan : Scanned B t c u w) (pos : 1 ≤ c) (jk : j < k) (jm : j ≤ m) :
    nx j = 0 ∧ t w = true ∨ ¬nx j = 0 ∧ w = v j := by
  by_cases zero : nx j = 0
  · exact .inl ⟨zero, (lit_there scan pos).1.2⟩
  · exact .inr ⟨zero, same_check firsts (fun d hd => left_now left on apart hd) (lit_there scan pos) jk jm zero⟩

theorem push_tried [B.Good] (few : ∀ d, d < B.detectors → (sumAll (B.near d) fun _ => 1) ≤ W) (count : Counted B todo nx v W k J m) (jk : J < k) (jm : J ≤ m)
    (hat : at' < B.detectors) (here : nx J = 0 ∧ t at' = true ∨ ¬nx J = 0 ∧ at' = v J) (mem : h ∈ B.near at') (le : r ≤ h) (same : r = nx J) :
    (sumAll (B.near at') fun i => if h + 1 < i + 1 then 1 else 0) + 1 ≤ todo J :=
  tried_one few hat (count J jk (Nat.le_refl J) jm) (here.imp (·.1) (·.2)) mem (same ▸ le)

theorem push_counted [B.Good] (js : J = p + 1) (few : ∀ d, d < B.detectors → (sumAll (B.near d) fun _ => 1) ≤ W) (count : Counted B todo nx v W k J m) (jk : J < k) (jm : J ≤ m)
    (hat : at' < B.detectors) (here : nx J = 0 ∧ t at' = true ∨ ¬nx J = 0 ∧ at' = v J) (mem : h ∈ B.near at') (le : r ≤ h) (same : r = nx J) (hh : h < B.graph.length)
    (low : B.graph.length < 1048576) (small : W < 1048576) :
    Counted B (fun a => if a = p then W else if a = J then (todo J + (4294967296 - 1)) % 4294967296 else todo a)
      (fun a => if a = p then 0 else if a = J then (h + 1) % 4294967296 else nx a) (fun a => if a = J then at' else v a) W k p m := by
  intro a ha ge am
  dsimp only
  by_cases o : a = p
  · simp only [if_pos o]; exact ⟨Nat.le_refl W, .inl (by simp)⟩
  · simp only [if_neg o]
    by_cases l : a = J
    · have one := push_tried few count jk jm hat here mem le same
      have most := (count J jk (Nat.le_refl J) jm).1
      simp only [if_pos l]; rw [up (J := h) (by omega)]
      exact ⟨by omega, .inr ⟨⟨by omega, hat⟩, by omega⟩⟩
    · simp only [if_neg l]; exact count a ha (by omega) am

/-- If a detector is lit, the loop has turns for all that is open. -/
theorem turns_now (turns : (∀ d, d < B.detectors → (sumAll (B.near d) fun _ => 1) ≤ W) → (¬f = 0 ∨ (j = 0 ∧ 0 < m) ∧ 0 < w + 1) ∨ n < w + 1)
    (few : ∀ d, d < B.detectors → (sumAll (B.near d) fun _ => 1) ≤ W) (none : f < 1) (ended : ¬f = 0 ∨ j = 0 ∧ 0 < m → ∀ d, d < B.detectors → (s d).toNat = xorAll (B.near d) fun i => (x i).toNat)
    (left : ∀ d, d < B.detectors → (t d).toNat = (s d).toNat ^^^ xorAll (B.near d) fun i => (x i).toNat) (count : c = sumAll (between 0 u) fun d => (t d).toNat)
    (hu : u ≤ B.detectors) (all : B.detectors ≤ u) (some : 1 ≤ c) : n < w + 1 := by
  obtain rfl : u = B.detectors := Nat.le_antisymm hu all
  rcases turns few with (one | ⟨last, _⟩) | lt
  · omega
  · have := lit_zero left (ended (.inr last)); omega
  · exact lt

theorem push_goes (js : J = p + 1) (hq : 2 ≤ q) (jm : J ≤ m) (mK : m ≤ K) (one : 0 < todo J) (most : todo J ≤ 2 ^ q) (small : 2 ^ q < 1048576)
    (turns : opened todo q J m K + passes (2 ^ q) q m K < w + 1) :
    (P ∨ (p = 0 ∧ 0 < m) ∧ 0 < w) ∨
      opened (fun a => if a = p then 2 ^ q else if a = J then (todo J + (4294967296 - 1)) % 4294967296 else todo a) q p m K + passes (2 ^ q) q m K < w := by
  have pos := open_turn (todo := todo) (q := q) jm mK
  rcases p with _ | p
  · exact .inl (.inr ⟨⟨rfl, by omega⟩, by omega⟩)
  · obtain rfl : J = p + 2 := js
    have now := push_turns (K := K) (todo := todo) hq jm mK one
    rw [show (todo (p + 2) + (4294967296 - 1)) % 4294967296 = todo (p + 2) - 1 by omega]
    exact .inr (by omega)

/-! ## An edge is taken out -/

theorem top (apart : Apart x e E k j m) (hk : j + 1 < k) (jm : j + 1 ≤ m) : e (j + 1) < E ∧ x (e (j + 1)) = true := (apart (j + 1) hk (Nat.lt_succ_self j) jm).1
theorem pop_size (size : (sumAll (between 0 E) fun i => (x i).toNat) + j = m) (hh : h < E) (yes : x h = true) :
    (sumAll (between 0 E) fun i => (if i = h then false else x i).toNat) + (j + 1) = m := by have := size_out hh yes; omega
theorem no_choice (goes : Goes B T x e v nx k j m w p) (none : B.graph.length ≤ p) : Comes B T e v nx k (j + 1) m := by
  rcases goes with later | ⟨⟨_, i, mem, yes, no⟩, first⟩
  · exact later
  · have := (Board.mem_near.1 mem).1; have := first i mem yes no; omega
theorem pop_first (firsts : Firsts B s e v nx k j m) : Firsts B s e v nx k (j + 1) m := fun b hb ge le => firsts b hb (by omega) le
theorem pop_last (stacked : Stacked B e v nx k j m) : Stacked B e v nx k (j + 1) m := fun b hb gt le => stacked b hb (by omega) le
theorem pop_come (stacked : Stacked B e v nx k j m) (firsts : Firsts B s e v nx k j m) (goes : Goes B T x e v nx k j m w p) (none : B.graph.length ≤ p) :
    Said B T e v nx k (j + 1) m := said_of (pop_last stacked) (pop_first firsts) (no_choice goes none)
theorem pop_goes (jm : j + 1 ≤ m) (mK : m ≤ K) (turns : opened todo q j m K + passes (2 ^ q) q m K < w + 1) :
    P ∨ opened todo q (j + 1) m K + passes (2 ^ q) q m K < w := .inr (by have := pop_turns (q := q) (todo := todo) jm mK; omega)

/-! ## A new pass -/

theorem empty (list : Listed x e E k j m) (out : m ≤ j) (hi : i < E) (one : x i = true) : P := by
  obtain ⟨_, _, ⟨_, _⟩, _⟩ := list i hi one
  omega
theorem too_late (goes : Goes B T x e v nx k j m w p) (none : B.graph.length ≤ p) (out : m ≤ j) : P := by
  obtain ⟨_, _, ⟨⟨_, _⟩, _⟩, _⟩ := no_choice goes none
  omega
theorem pass_come (hk : m < k) (zero : nx m = 0) : Said B T e v nx k m m :=
  ⟨m, hk, ⟨⟨Nat.le_refl m, Nat.le_refl m⟩, fun b _ gt le => by omega⟩, .inl zero⟩
theorem pass_goes (is : j = m) (mK : m ≤ K) (turns : opened todo q j m K + passes (2 ^ q) q m K < w + 1) :
    P ∨ opened (fun a => if a = m + 1 then 2 ^ q else todo a) q (m + 1) (m + 1) K + passes (2 ^ q) q (m + 1) K < w := by
  subst is; exact .inr (by have := pass_turns (q := q) (todo := todo) mK; omega)

end DecoderProof.IR.Named.Levels
