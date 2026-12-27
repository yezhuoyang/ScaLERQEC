import DecoderProof.Tabled
import DecoderProof.Load
import Lean.Meta.Eval
/-!
# A program in the form that the kernel executes

`quick_code name : p` writes the program `p : Stmt` as a function of numbers, in which nothing is left to unfold: this is what
`Stmt.quick` says about it, with all names of variables and operations worked out.  It adds

* `name : Quick`, and
* `name_eq : p.quick = name`, which the kernel checks.

`Tabled.answers` proves answers with it.  The program is that with its checks, `Tabled.whole`.
-/
namespace DecoderProof.Load
open Lean Meta Elab Command
open IR (Stmt Exp Quick quickOp less)

private unsafe def stmtOfUnsafe (e : Expr) : MetaM Stmt := evalExpr Stmt (mkConst ``Stmt) e

@[implemented_by stmtOfUnsafe] private opaque stmtOf (e : Expr) : MetaM Stmt

private def numeral (n : Nat) : Expr := mkRawNatLit n

/-- `word m a`, with the place already computed if it is known. -/
private def wordTerm (m a : Expr) : Expr :=
  let place := match a.rawNatLit? with
    | some n => numeral (64 + 32 * n)
    | none => mkApp2 (mkConst ``Nat.add) (numeral 64) (mkApp2 (mkConst ``Nat.mul) (numeral 32) a)
  mkApp2 (mkConst ``Nat.mod) (mkApp2 (mkConst ``Nat.shiftRight) m place) (numeral 4294967296)

private def opTerm (o : IR.Op) (a b : Expr) : MetaM Expr := do
  let name := mkConst (`DecoderProof.IR.Op ++ match o with
    | .add => `add | .sub => `sub | .mul => `mul | .and => `and | .or => `or | .xor => `xor
    | .sll => `sll | .srl => `srl | .sra => `sra | .ltu => `ltu | .lt => `lt)
  let some e ← unfoldDefinition? (mkApp3 (mkConst ``quickOp) name a b) | throwError "no operation"
  let e ← whnfCore e
  if e.isAppOf ``less then return (← unfoldDefinition? e).getD e else return e

private partial def expTerm (v m : Expr) : Exp → MetaM Expr
  | .num n => return numeral n
  | .var x => return wordTerm v (numeral x)
  | .at a => return wordTerm m (← expTerm v m a)
  | .op o a b => do opTerm o (← expTerm v m a) (← expTerm v m b)

private def funTerm (e : Exp) : MetaM Expr :=
  withLocalDeclD `v (mkConst ``Nat) fun v => withLocalDeclD `m (mkConst ``Nat) fun m => do
    mkLambdaFVars #[v, m] (← expTerm v m e)

private partial def term : Stmt → MetaM Expr
  | .skip => return mkConst ``Quick.skip
  | .set x e => return mkApp2 (mkConst ``Quick.set) (numeral x) (← funTerm e)
  | .store a e => return mkApp2 (mkConst ``Quick.store) (← funTerm a) (← funTerm e)
  | .seq p q => return mkApp2 (mkConst ``Quick.seq) (← term p) (← term q)
  | .ite c p q => return mkApp3 (mkConst ``Quick.ite) (← funTerm c) (← term p) (← term q)
  | .loop c p => return mkApp2 (mkConst ``Quick.loop) (← funTerm c) (← term p)
  | .check c => return mkApp (mkConst ``Quick.check) (← funTerm c)

elab "quick_code " name:ident " : " p:term : command => atomically do
  let full := (← getCurrNamespace) ++ name.getId
  liftTermElabM do
    let p ← Term.elabTermEnsuringType p (mkConst ``Stmt)
    Term.synthesizeSyntheticMVarsNoPostponing
    let p ← instantiateMVars p
    let code ← term (← stmtOf p)
    addDecl <| .defnDecl { name := full, levelParams := [], type := mkConst ``Quick, value := code, hints := .abbrev, safety := .safe }
    addDecl <| .thmDecl {
      name := full.appendAfter "_eq", levelParams := [], type := ← mkEq (mkApp (mkConst ``Stmt.quick) p) (mkConst full),
      value := ← mkEqRefl (mkConst full) }

end DecoderProof.Load
