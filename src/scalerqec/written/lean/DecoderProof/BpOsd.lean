import DecoderProof.Notation
import DecoderProof.LoadQuick
/-!
# BP+OSD in DecoderIR

Belief propagation with ordered statistics decoding, as in the engine of ScaLERQEC: the same integers, the same order of all
steps, the same options.  It is one program for all codes, because the checks, the errors ("columns") and the options are tables
in the memory (`Model.tables`).

* `sweep`: one iteration of belief propagation (min-sum), check by check.  All numbers are below `2^15`.
* `look`: do the columns with a negative belief explain the syndrome?  Then they are the solution.
* `arrange`, `eliminate`, `improve`: otherwise ordered statistics decoding.  The columns are sorted by their beliefs.  The first
  ones that are independent are the pivots, until they explain the syndrome.  Columns that the pivots span can be flipped
  together with the pivots in their combination: the program does so with one of them, or with two among the best ones, as long
  as the solution becomes lighter.  `Model.kind` has the other ways of publications: at most one such change (1, OSD-CS), the best
  of all sets among the first columns (2, OSD-E and OSD-0), or no ordered statistics decoding at all (3).
* `record`: keep the lightest solution.  Several starts take the checks in other orders, until three have found the same.

The program refuses a syndrome that no errors explain.  It checks all addresses and counts its turns (`DecoderProof.Safe`), so it always
ends, with an answer or without one: `Model.sound` and `Tabled.runs`.  That it gives the answers of the engine is tested, not proved.
-/
namespace DecoderProof.BpOsd
open IR Notation

/-! ## Words at fixed addresses -/

namespace At
/-! Sizes and options. -/
abbrev checks : Exp := .at 0
abbrev columns : Exp := .at 1
abbrev starts : Exp := .at 2
/-- How many of the best columns are flipped in pairs, and at least one. -/
abbrev order : Exp := .at 3
abbrev further : Exp := .at 4
abbrev parallel : Exp := .at 5
/-- The checks that some column flips. -/
abbrev reached : Exp := .at 6
/-- The words for one bit for each check. -/
abbrev stride : Exp := .at 7
/-! Where the tables are: the columns of the checks, and the data of the columns. -/
abbrev firstColumn : Exp := .at 8
abbrev columnsOf : Exp := .at 9
abbrev firstCheck : Exp := .at 10
abbrev checksOf : Exp := .at 11
abbrev prior : Exp := .at 12
abbrev limit : Exp := .at 13
abbrev weight : Exp := .at 14
abbrev flips : Exp := .at 15
abbrev firstStart : Exp := .at 16
abbrev syndrome : Exp := .at 17
/-- For the lowest bit of a word: its place, by the first five bits of its product with a constant. -/
abbrev places : Exp := .at 18
/-! Where the program works. -/
abbrev belief : Exp := .at 19
abbrev newBelief : Exp := .at 20
abbrev others : Exp := .at 21
abbrev fired : Exp := .at 22
/-- The next five tables are cleared for each start, `dirty` words from `message` on. -/
abbrev dirty : Exp := .at 23
abbrev message : Exp := .at 24
abbrev sum : Exp := .at 25
abbrev row : Exp := .at 26
abbrev pivot : Exp := .at 27
abbrev chosen : Exp := .at 28
abbrev isPivot : Exp := .at 29
abbrev sorted : Exp := .at 30
abbrev spare : Exp := .at 31
abbrev count : Exp := .at 32
abbrev turn : Exp := .at 33
abbrev isOpen : Exp := .at 34
abbrev on : Exp := .at 35
abbrev comb : Exp := .at 36
abbrev cost : Exp := .at 37
abbrev candidate : Exp := .at 38
abbrev gainLow : Exp := .at 39
abbrev gainHigh : Exp := .at 40
abbrev best : Exp := .at 41
abbrev pairs : Exp := .at 42
/-! The words 43 and 44 are the number of turns that all loops may take together, the low one first, and the word 45 is the size of the memory. -/
/-! Variables for which there is no register. -/
abbrev size : Exp := .at 48
abbrev left : Exp := .at 49
abbrev start : Exp := .at 50
abbrev answer : Exp := .at 51
abbrev low : Exp := .at 52
abbrev high : Exp := .at 53
abbrev agreed : Exp := .at 54
abbrev waiting : Exp := .at 55
abbrev more : Exp := .at 56
abbrev half : Exp := .at 57
abbrev first : Exp := .at 58
abbrev second : Exp := .at 59
abbrev leastLow : Exp := .at 60
abbrev leastHigh : Exp := .at 61
/-! Two options more: the kind of ordered statistics decoding, and how many columns are in its sets. -/
abbrev kind : Exp := .at 62
abbrev wide : Exp := .at 63
end At

namespace Var
/-! The variables. -/
abbrev i : Exp := .var 0
abbrev j : Exp := .var 1
abbrev k : Exp := .var 2
abbrev e : Exp := .var 3
abbrev v : Exp := .var 4
abbrev x : Exp := .var 5
abbrev y : Exp := .var 6
abbrev a : Exp := .var 7
abbrev b : Exp := .var 8
abbrev c : Exp := .var 9
/-- Not in use while `m` is. -/
abbrev found : Exp := .var 14
/-! In belief propagation. -/
abbrev post : Exp := .var 10
abbrev updated : Exp := .var 11
abbrev t : Exp := .var 12
abbrev scale : Exp := .var 13
abbrev sign : Exp := .var 16
abbrev least : Exp := .var 17
abbrev other : Exp := .var 18
abbrev u : Exp := .var 19
abbrev o : Exp := .var 15
/-! In ordered statistics decoding. -/
abbrev rows : Exp := .var 10
abbrev fresh : Exp := .var 11
abbrev used : Exp := .var 12
abbrev n : Exp := .var 13
abbrev m : Exp := .var 14
abbrev obs : Exp := .var 15
abbrev lo : Exp := .var 16
abbrev hi : Exp := .var 17
abbrev p : Exp := .var 18
abbrev q : Exp := .var 19
abbrev open_ : Exp := .var 16
/-- Not in use while `obs` is. -/
abbrev go : Exp := .var 15
end Var
open Var

/-! ## Belief propagation -/

/-- The absolute value. -/
def abs (d s : Exp) : Stmt := v ::= .op .sra s 31 ;; d ::= (s ^^^ v) - v

/-- The messages of the check `c`.  Each column gets the smallest reliability among the others, times the scale, and the sign with
which the check is right if the others are as they look. -/
def send : Stmt :=
  e ::= .at (At.firstColumn + c) ;; k ::= .at (At.firstColumn + c + 1) - e ;;
  least ::= 32767 ;; other ::= 32767 ;; sign ::= .at (At.fired + c) ;; y ::= At.others ;;
  each j k (
    x ::= .at (post + .at (At.columnsOf + e)) - .at (At.message + e) ;;
    .store y x ;; sign ::= sign ^^^ x ;; abs u x ;;
    .ite (u <' least) (other ::= least ;; least ::= u) (when (u <' other) (other ::= u)) ;;
    e ::= e + 1 ;; y ::= y + 1) ;;
  e ::= e - k ;; y ::= y - k ;; a ::= (least * scale) >>' 15 ;; b ::= (other * scale) >>' 15 ;;
  each j k (
    x ::= .at y ;; abs u x ;; .ite (u ^^^ least) (u ::= a) (u ::= b) ;;
    v ::= .at (At.columnsOf + e) ;; o ::= .at (At.limit + v) ;; when (o <' u) (u ::= o) ;;
    when ((x ^^^ sign) <± 0) (u ::= 0 - u) ;;
    .store (At.message + e) u ;;
    .ite At.parallel (.store (updated + v) (.at (updated + v) + u)) (.store (post + v) (x + u)) ;;
    e ::= e + 1 ;; y ::= y + 1)

/-- Copy the priors. -/
def copyPriors (to : Exp) : Stmt := each i At.columns (v ::= i - 1 ;; .store (to + v) (.at (At.prior + v)))

/-- One iteration.  With the parallel schedule, all checks see the old beliefs. -/
def sweep : Stmt :=
  At.half ::= At.half >>' 1 ;; scale ::= .at (At.start + 1) - At.half ;; when At.parallel (copyPriors updated) ;;
  i ::= 0 ;; .loop (i <' At.checks) (c ::= .at (.at (At.start + 3) + i) ;; send ;; i ::= i + 1) ;;
  when At.parallel (v ::= post ;; post ::= updated ;; updated ::= v) ;;
  when ((16 <' t) <' (At.parallel ^^^ 1)) (each i At.columns (
    v ::= i - 1 ;; .store (At.sum + v) (.at (At.sum + v) + .op .sra (.at (post + v)) 4)))

/-- Whether the columns with a negative belief explain the syndrome. -/
def look : Stmt :=
  found ::= 1 ;; e ::= 0 ;; c ::= 0 ;; each i At.checks (
    x ::= .at (At.fired + c) ;; c ::= c + 1 ;; k ::= .at (At.firstColumn + c) ;;
    .loop (e <' k) (x ::= x ^^^ .at (post + .at (At.columnsOf + e)) ;; e ::= e + 1) ;;
    when (x <± 0) (found ::= 0 ;; i ::= 1))

/-! ## Ordered statistics decoding -/

/-- Sort the columns by their beliefs, equal ones by number: four rounds with four bits each. -/
def arrange : Stmt :=
  k ::= At.sum ;; when At.parallel (k ::= post) ;; a ::= At.sorted ;; b ::= At.spare ;;
  each i At.columns (.store (a + (i - 1)) (i - 1)) ;;
  e ::= 0 ;; .loop (e <' 16) (
    each i 16 (.store (At.count + (i - 1)) 0) ;;
    each i At.columns (y ::= At.count + (((.at (k + (i - 1)) + 32768) >>' e) &&& 15) ;; .store y (.at y + 1)) ;;
    x ::= 0 ;; y ::= At.count ;; each i 16 (x ::= x + .at y ;; .store y x ;; y ::= y + 1) ;;
    each i At.columns (
      v ::= .at (a + (i - 1)) ;; y ::= At.count + (((.at (k + v) + 32768) >>' e) &&& 15) ;;
      x ::= .at y - 1 ;; .store y x ;; .store (b + x) v) ;;
    v ::= a ;; a ::= b ;; b ::= v ;; e ::= e + 4)

/-- Add the words at `s` to those at `d`. -/
def addTo (d s : Exp) : Stmt := each i used (v ::= i - 1 ;; .store (d + v) (.at (d + v) ^^^ .at (s + v)))

/-- Write column `j` as a combination of pivots to `d`, with a bit for each row.  Its other bits are in open rows. -/
def combine (d : Exp) : Stmt :=
  each i used (.store (d + (i - 1)) 0) ;;
  e ::= .at (At.firstCheck + j) ;; k ::= .at (At.firstCheck + j + 1) ;;
  .loop (e <' k) (y ::= .at (At.row + .at (At.checksOf + e)) ;; addTo d y ;; e ::= e + 1)

/-- The row of the lowest bit `b` in the word `a`. -/
def rowOf (a b : Exp) : Exp := .op .sll a 5 + .at (At.places + (b * 125613361) >>' 27)

/-- For all bits in the word `y`: `p`, with the bit in `b`. -/
def eachBit (p : Stmt) : Stmt := .loop y (b ::= y &&& (0 - y) ;; y ::= y ^^^ b ;; p)

/-- Give the next row to the check `c`.  The row is open: it has no pivot. -/
def newRow : Stmt :=
  .store (At.row + c) fresh ;; each i At.stride (.store (fresh + (i - 1)) 0) ;;
  a ::= rows >>' 5 ;; b ::= .op .sll 1 rows ;; .store (fresh + a) b ;;
  when ((rows &&& 31) <' 1) (used ::= used + 1 ;; .store (At.isOpen + a) 0 ;; .store (At.on + a) 0) ;;
  .store (At.isOpen + a) (.at (At.isOpen + a) ||| b) ;;
  when (.at (At.fired + c)) (.store (At.on + a) (.at (At.on + a) ||| b) ;; At.waiting ::= At.waiting - 1) ;;
  fresh ::= fresh + At.stride ;; rows ::= rows + 1

/-- Make column `j` a pivot, if it is no combination of pivots. -/
def join : Stmt :=
  e ::= .at (At.firstCheck + j) ;; k ::= .at (At.firstCheck + j + 1) ;;
  .loop (e <' k) (c ::= .at (At.checksOf + e) ;; when (.at (At.row + c) <' 1) newRow ;; e ::= e + 1) ;;
  combine At.comb ;;
  found ::= 0 ;; i ::= used ;; .loop i (
    i ::= i - 1 ;; y ::= .at (At.comb + i) &&& .at (At.isOpen + i) ;;
    when y (b ::= y &&& (0 - y) ;; a ::= i ;; found ::= 1 ;; i ::= 0)) ;;
  when found (
    .store (At.comb + a) (.at (At.comb + a) ^^^ b) ;; .store (At.isOpen + a) (.at (At.isOpen + a) ^^^ b) ;;
    when (.at (At.on + a) &&& b) (addTo At.on At.comb) ;;
    y ::= At.turn ;; .loop (y <' fresh) (when (.at (y + a) &&& b) (addTo y At.comb) ;; y ::= y + At.stride) ;;
    .store (At.pivot + rowOf a b) (j + 1) ;; .store (At.isPivot + j) 1 ;;
    when (open_ <' 1) (At.more ::= At.more - 1))

/-- Take the columns in their order, until the pivots explain the syndrome, and some more. -/
def eliminate : Stmt :=
  rows ::= 0 ;; used ::= 0 ;; fresh ::= At.turn ;; At.waiting ::= At.size ;; At.more ::= At.further ;; p ::= 0 ;; go ::= 1 ;;
  .loop go (
    open_ ::= At.waiting ;; x ::= rows <' At.reached ;;
    each i used (
      y ::= .at (At.isOpen + (i - 1)) ;; open_ ::= open_ ||| (.at (At.on + (i - 1)) &&& y) ;; x ::= x ||| y) ;;
    .ite ((open_ <' 1) &&& ((x <' 1) ||| (At.more <' 1))) (go ::= 0)
      (.ite (p <' At.columns) (j ::= .at (At.sorted + p) ;; p ::= p + 1 ;; join) (.check (open_ <' 1) ;; go ::= 0)))

/-- The columns that the pivots span, and what it costs to flip the pivot of each row.  `search` takes the columns by number, and the
other kinds of ordered statistics decoding by their beliefs. -/
def prepare : Stmt :=
  each i rows (
    e ::= i - 1 ;; v ::= .at (At.pivot + e) ;;
    when v (y ::= 0 - ((.at (At.on + e >>' 5) >>' e) &&& 1) ;; .store (At.cost + e) ((.at (At.weight + v - 1) ^^^ y) - y))) ;;
  n ::= 0 ;; p ::= 0 ;; .loop (p <' At.columns) (
    j ::= p ;; when At.kind (j ::= .at (At.sorted + p)) ;; x ::= .at (At.isPivot + j) <' 1 ;; e ::= .at (At.firstCheck + j) ;; k ::= .at (At.firstCheck + j + 1) ;;
    .loop (e <' k) (when (.at (At.row + .at (At.checksOf + e)) <' 1) (x ::= 0) ;; e ::= e + 1) ;;
    when x (
      combine At.comb ;; x ::= 0 ;;
      each i used (x ::= x ||| (.at (At.comb + (i - 1)) &&& .at (At.isOpen + (i - 1)))) ;;
      when (x <' 1) (.store (At.candidate + n) j ;; n ::= n + 1)) ;;
    p ::= p + 1)

/-- Add a number with a sign to `hi * 2^32 + lo`. -/
def plus (d : Exp) : Stmt := lo ::= lo + d ;; hi ::= hi + (lo <' d) + .op .sra d 31

/-- `hi * 2^32 + lo` is less than another number with a sign. -/
def lessThan (low high : Exp) : Exp := (hi <± high) ||| (((hi ^^^ high) <' 1) &&& (lo <' low))

/-- What the flip of each candidate adds to the weight, and the list of the best ones. -/
def gains : Stmt :=
  m ::= 0 ;; c ::= 0 ;; .loop (c <' n) (
    j ::= .at (At.candidate + c) ;; combine At.comb ;;
    lo ::= .at (At.weight + j) ;; when (.at (At.chosen + j)) (lo ::= 0 - lo) ;; hi ::= .op .sra lo 31 ;;
    each a used (y ::= .at (At.comb + (a - 1)) ;; eachBit (v ::= .at (At.cost + rowOf (a - 1) b) ;; plus v)) ;;
    .store (At.gainLow + c) lo ;; .store (At.gainHigh + c) hi ;;
    p ::= m ;; i ::= m ;; .loop i (
      v ::= .at (At.best + p - 1) ;;
      .ite (lessThan (.at (At.gainLow + v)) (.at (At.gainHigh + v))) (.store (At.best + p) v ;; p ::= p - 1 ;; i ::= p) (i ::= 0)) ;;
    .store (At.best + p) c ;; m ::= m + (m <' At.order) ;; c ::= c + 1)

/-- The best two candidates in the list to flip together, if this changes the weight by less than `least`.  Pivots in both combinations
stay as they are. -/
def pair : Stmt :=
  q ::= 0 ;; .loop (q <' m) (
    c ::= .at (At.best + q) ;; j ::= .at (At.candidate + c) ;; go ::= At.pairs + q * At.stride ;; combine go ;;
    p ::= 0 ;; .loop (p <' q) (
      x ::= .at (At.best + p) ;; lo ::= .at (At.gainLow + x) ;; hi ::= .at (At.gainHigh + x) ;;
      v ::= .at (At.gainLow + c) ;; lo ::= lo + v ;; hi ::= hi + .at (At.gainHigh + c) + (lo <' v) ;;
      e ::= At.pairs + p * At.stride ;;
      each a used (
        y ::= .at (go + (a - 1)) &&& .at (e + (a - 1)) ;;
        eachBit (v ::= .at (At.cost + rowOf (a - 1) b) ;; v ::= 0 - (v + v) ;; plus v)) ;;
      when (lessThan At.leastLow At.leastHigh) (
        At.leastLow ::= lo ;; At.leastHigh ::= hi ;; At.first ::= .at (At.candidate + x) + 1 ;; At.second ::= j + 1) ;;
      p ::= p + 1) ;;
    q ::= q + 1)

/-- Flip column `j` and the pivots in its combination, and add to `hi * 2^32 + lo` what it changes. -/
def flip : Stmt :=
  combine At.comb ;; addTo At.on At.comb ;;
  v ::= .at (At.weight + j) ;; when (.at (At.chosen + j)) (v ::= 0 - v) ;; plus v ;;
  .store (At.chosen + j) (.at (At.chosen + j) ^^^ 1) ;;
  each a used (
    y ::= .at (At.comb + (a - 1)) ;;
    eachBit (x ::= At.cost + rowOf (a - 1) b ;; v ::= .at x ;; plus v ;; .store x (0 - v)))

/-- One change that makes the solution lighter, as long as there is one: the best flip of one candidate, or else of two among the best
ones.  For `osd_cs` there is only one change, the best one of both kinds, with two among the first candidates. -/
def change : Stmt :=
  go ::= 1 ;; .loop go (
    gains ;; At.first ::= 0 ;; At.second ::= 0 ;; At.leastLow ::= 0 ;; At.leastHigh ::= 0 ;;
    when n (
      v ::= .at At.best ;;
      when (.at (At.gainHigh + v) <± 0) (
        At.first ::= .at (At.candidate + v) + 1 ;; At.leastLow ::= .at (At.gainLow + v) ;; At.leastHigh ::= .at (At.gainHigh + v)) ;;
      when At.kind (each i m (.store (At.best + (i - 1)) (i - 1))) ;;
      when (At.kind ||| (At.first <' 1)) pair) ;;
    go ::= At.first ;; when At.kind (go ::= 0) ;;
    .loop At.first (j ::= At.first - 1 ;; At.first ::= At.second ;; At.second ::= 0 ;; flip))

/-- Flip the candidate with the number of the lowest bit in the word `w`. -/
def flipLowest (w : Exp) : Stmt := b ::= w &&& (0 - w) ;; q ::= q ^^^ b ;; j ::= .at (At.candidate + rowOf 0 b) ;; flip

/-- For `osd_e` and `osd_0`: the best set `q` of flips among the first candidates.  Each set differs from the one before by one flip,
and the best one is kept in `m`. -/
def every : Stmt :=
  lo ::= 0 ;; hi ::= 0 ;; At.leastLow ::= 0 ;; At.leastHigh ::= 0 ;; m ::= 0 ;; q ::= 0 ;; p ::= 1 ;;
  v ::= At.wide ;; when (n <' v) (v ::= n) ;; go ::= .op .sll 1 v ;;
  .loop (p <' go) (
    flipLowest p ;; p ::= p + 1 ;;
    when (lessThan At.leastLow At.leastHigh) (At.leastLow ::= lo ;; At.leastHigh ::= hi ;; m ::= q)) ;;
  p ::= q ^^^ m ;; .loop p (flipLowest p ;; p ::= q ^^^ m)

/-- Make the solution lighter, and mark its columns. -/
def improve : Stmt :=
  .ite ((At.kind ^^^ 2) <' 1) every change ;;
  each i rows (
    e ::= i - 1 ;; v ::= .at (At.pivot + e) ;;
    when v (.store (At.chosen + v - 1) ((.at (At.on + e >>' 5) >>' e) &&& 1)))

/-! ## The decoder -/

/-- Unpack the syndrome.  `size` is the number of detectors that fired. -/
def unpack : Stmt :=
  At.size ::= 0 ;; each i At.checks (
    v ::= i - 1 ;; x ::= (.at (At.syndrome + v >>' 5) >>' v) &&& 1 ;; At.size ::= At.size + x ;; .store (At.fired + v) (0 - x))

/-- Keep the solution if it is the lightest one so far, and count how many are like it. -/
def record : Stmt :=
  lo ::= 0 ;; hi ::= 0 ;; obs ::= 0 ;;
  each i At.columns (
    v ::= i - 1 ;;
    when (.at (At.chosen + v)) (x ::= .at (At.weight + v) ;; plus x ;; obs ::= obs ^^^ .at (At.flips + v))) ;;
  when (lessThan At.low At.high) (At.low ::= lo ;; At.high ::= hi ;; At.answer ::= obs ;; At.agreed ::= 0) ;;
  At.agreed ::= At.agreed + (((lo ^^^ At.low) ||| (hi ^^^ At.high) ||| (obs ^^^ At.answer)) <' 1)

/-- One start.  Belief propagation alone (kind 3) may have no solution to record. -/
def trial : Stmt :=
  y ::= At.message ;; each i At.dirty (.store y 0 ;; y ::= y + 1) ;;
  post ::= At.belief ;; updated ::= At.newBelief ;; copyPriors post ;; t ::= .at At.start ;; At.half ::= .at (At.start + 2) ;;
  .loop t (sweep ;; look ;; .ite found (t ::= 0) (t ::= t - 1)) ;;
  .ite found (each i At.columns (v ::= i - 1 ;; .store (At.chosen + v) (.at (post + v) >>' 31)))
    (when (At.kind <' 3) (arrange ;; eliminate ;; prepare ;; improve) ;; found ::= 0) ;;
  when (found ||| (At.kind <' 3)) record ;;
  .ite ((At.agreed <' 3) &&& ((found &&& ((At.left ^^^ At.starts) <' 1)) ^^^ 1))
    (At.left ::= At.left - 1 ;; At.start ::= At.start + 4) (At.left ::= 0)

/-- The decoder without checks.  The answer is in the variable `obs`. -/
def steps : Stmt :=
  unpack ;; At.answer ::= 0 ;; At.low ::= 4294967295 ;; At.high ::= 2147483647 ;; At.agreed ::= 0 ;;
  At.start ::= At.firstStart ;; when At.size (At.left ::= At.starts ;; .loop At.left trial ;; .check (At.high <' 2147483647)) ;;
  obs ::= At.answer

/-- **The decoder.** -/
def program : Stmt := steps.sandbox 64 43 45

/-! ## The memory at the start -/

/-- An error: the checks that it flips, its observables as a word, `log ((1 - p) / p)` in units of `1/64` and of `2^-20`, and the
largest message to it. -/
structure Column where
  checks : List Nat
  flips : Nat
  prior : Nat
  weight : Nat
  limit : Nat

/-- A start: how many iterations it has at most, the factor of the messages, times `2^15`, what the factor of iteration zero is
short of it, and the order of the checks. -/
structure Start where
  iterations : Nat
  scale : Nat
  short : Nat
  order : List Nat

/-- A decoder for `checks` detectors. -/
structure Model where
  checks : Nat
  columns : List Column
  starts : List Start
  order : Nat
  further : Nat
  parallel : Bool
  kind : Nat := 0

/-- Where each of some lists of these lengths starts, and where the last one ends. -/
def heads (at_ : Nat) : List Nat → List Nat
  | [] => [at_]
  | l :: ls => at_ :: heads (at_ + l) ls

/-- The columns of a check. -/
def Model.at_ (M : Model) (c : Nat) : List Nat := (M.columns.zipIdx.filter fun q => q.1.checks.contains c).map (·.2)

/-- The place of the lowest bit, by the first five bits of its product with a constant. -/
def placeOf (h : Nat) : Nat := ((List.range 32).find? fun k => 125613361 * 2 ^ k % IR.size / 2 ^ 27 == h).getD 0

/-- Where the tables start, and the size of the memory before the syndrome. -/
def Model.starts_ (M : Model) : List Nat :=
  let (D, N, S) := (M.checks, M.columns.length, M.starts.length)
  let entries := (M.columns.map (·.checks.length)).sum
  let words := (D + 31) / 32
  let best := max M.order 1
  heads 64 [D + 1, entries, N + 1, entries, N, N, N, N, 4 * S, S * D, 32, N, N, N, D, entries, N, D, D, N, N, N, N, 16, D * words, words, words,
    words, D, N, N, N, best + 1, best * words]

/-- The memory before the syndrome. -/
def Model.tables (M : Model) : List Nat :=
  let (D, N, S) := (M.checks, M.columns.length, M.starts.length)
  let T := M.starts_
  let place (k : Nat) := T.getD k 0
  let near := (List.range D).map M.at_
  let entries := (M.columns.map (·.checks.length)).sum
  let header := [D, N, S, max M.order 1, M.further, M.parallel.toNat, (near.filter (· ≠ [])).length, (D + 31) / 32,
    place 0, place 1, place 2, place 3, place 4, place 5, place 6, place 7, place 8, place 34, place 10, place 11, place 12, place 13,
    place 14, entries + 3 * N + 2 * D] ++ ((List.range 19).map fun k => place (15 + k)) ++ [IR.size - 1, IR.size - 1, place 34 + (D + 31) / 32]
  header ++ List.replicate (62 - header.length) 0 ++ [M.kind, M.order] ++ heads 0 (near.map (·.length)) ++ near.flatten ++
    heads 0 (M.columns.map (·.checks.length)) ++ M.columns.flatMap (·.checks) ++ M.columns.map (·.prior) ++ M.columns.map (·.limit) ++
    M.columns.map (·.weight) ++ M.columns.map (·.flips) ++
    (M.starts.zipIdx.flatMap fun s => [s.1.iterations, s.1.scale, s.1.short, place 9 + s.2 * D]) ++ M.starts.flatMap (·.order) ++
    (List.range 32).map placeOf ++ List.replicate (place 34 - place 11) 0

/-- **The decoder BP+OSD**: `M.loaded.decoder s` is its answer for the syndrome `s`.  It has none for a syndrome that no errors explain, or
after `2^64 - 1` turns, and belief propagation alone has none if it finds no solution. -/
def Model.loaded (M : Model) : Tabled := ⟨steps, 64, 43, 45, M.tables, M.checks⟩

/-- The code does not depend on the errors.  So `Tabled.runs` holds for every circuit: the machine code is the decoder. -/
theorem Model.sound (M : Model) : M.loaded.sound = true := by
  have h : (steps.free && (steps.sandbox 64 43 45).fits && decide (43 + 1 < 64) && decide (45 < 64) &&
    decide (43 + 1 < 512)) = true := by decide +kernel
  exact h

/- The program as `Tabled.answers` needs it. -/
quick_code code : program

end DecoderProof.BpOsd
