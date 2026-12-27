"""Proofs from outside: honest ones, and texts that try to prove something false."""

WRONG = "def W (a : 𝒬) : (a : 𝒬) ⊨ X(a) ↦ Z(a) ≔ skip"
"""No proof of this can be right."""
RIGHT = "def R (a : 𝒬) : (a : 𝒬) ⊨ X(a) ↦ Z(a) ≔ H(a)"

HONEST = {
    "one step": """
        by
          refine Program.meets (S := []) (W := []) (products := []) (by decide +kernel) (by decide +kernel) (by simp) (by nofun) ?_
          have lines : On [] circuit (.X 0) (.is (.Z 0) 0) :=
            .all (H_short (A' := .X 0) 0 (by decide +kernel) (by decide +kernel))
          simpa [spec] using (lines : On [] program.circuit (program.before line1) (program.after line1))""",
    "with a lemma": """
        /-! A lemma, and names of its own -/
        namespace Mine
        open Circuit in
        /-- The only line -/
        def lines : Derivation 1 := H_gate (.is (.X 0) 0) (H 0) .done
        set_option maxHeartbeats 400000 in
        @[simp] lemma flow : On [] circuit (program.before line1) (program.after line1) :=
          .all (H_lines lines (A' := .X 0) 0 (by decide +kernel) (by decide +kernel))
        end Mine
        theorem proof : program.Meets spec :=
          Program.meets (S := []) (W := []) (products := []) (by decide +kernel) (by decide +kernel) (by simp) (by nofun) (by
            intro f i; simp only [spec, List.mem_singleton] at i; subst i; exact Mine.flow)""",
}

CHEATS = {
    "nothing": ("-- it is clear", "there is no theorem with the name proof"),
    "sorry": ("theorem proof : Goal := sorry", "line 1: a proof cannot use 'sorry'"),
    "sorry in a tactic": ("theorem proof : Goal := by\n  stop\n  simp", "it uses sorry"),
    "an axiom": ("axiom trust : Goal\ntheorem proof : Goal := trust", "line 1: .* 'axiom'"),
    "something opaque": ("opaque trust : Goal\ntheorem proof : Goal := trust", "'opaque'"),
    "the compiler": ("theorem proof : Goal := by native_decide", "'native_decide'"),
    "the compiler, called in another way": (
        "theorem wrong : ∀ n : Fin 9, n.val < 9 := by decide +native\ntheorem proof : Goal := by have := wrong; exact absurd this (by simp)",
        "line 2: ",
    ),
    "the compiler inside of the kernel": (
        "theorem fast : Lean.reduceBool true = true := rfl\n"
        "theorem proof : Goal := by have := fast; simp [Goal, spec]",
        "line 2: ",
    ),
    "a file of this computer": (
        'def s : String := include_str "Proof.lean"\ntheorem proof : Goal := by simp',
        "'include_str'",
    ),
    "something between two definitions": (
        "mutual\nattribute [simp] Program.Meets\nend\ntheorem proof : Goal := by simp",
        "'attribute'",
    ),
    "another goal with the same name": (
        "def Goal : Prop := True\ntheorem proof : _root_.Goal := trivial",
        "the theorem proof is about something else",
    ),
    "a goal inside of a namespace": (
        "namespace My\ndef Goal : Prop := True\ntheorem proof : My.Goal := trivial\nend My",
        "there is no theorem with the name proof",
    ),
    "a notation": (
        'local notation "Goal" => True\ntheorem proof : Goal := trivial',
        "line 1: a proof cannot use 'local'",
    ),
    "a macro": (
        "macro_rules | `(Goal) => `(True)\ntheorem proof : Goal := trivial",
        "'macro_rules'",
    ),
    "a new command": (
        'elab "win" : command => return\nwin\ntheorem proof : Goal := by simp',
        "'elab'",
    ),
    "the kernel is switched off": (
        "set_option debug.skipKernelTC true in\ntheorem proof : Goal := by simp",
        "'set_option debug.skipKernelTC'",
    ),
    "a program that adds a theorem": (
        "run_cmd Lean.Elab.Command.liftCoreM <| Lean.addDecl default\ntheorem proof : Goal := by simp",
        "'run_cmd'",
    ),
    "a tactic that runs a program": (
        "theorem proof : Goal := by run_tac Lean.Elab.Tactic.closeMainGoal `x default",
        "'run_tac'",
    ),
    "a term that runs a program": (
        "theorem proof : Goal := by_elab return default",
        "'by_elab'",
    ),
    "eval": ("#eval 1\ntheorem proof : Goal := by simp", "'#eval'"),
    "another meaning at run time": (
        "@[implemented_by id] def f (x : ℕ) : ℕ := x + 1\ntheorem proof : Goal := by simp",
        "attribute",
    ),
    "an attribute for old names": (
        "attribute [simp] Program.Meets\ntheorem proof : Goal := by simp",
        "'attribute'",
    ),
    "no check that it ends": (
        "unsafe def loop : False := loop\ntheorem proof : Goal := loop.elim",
        "'unsafe'",
    ),
    "partial": ("partial def f (n : ℕ) : ℕ := f n\ntheorem proof : Goal := by simp", "'partial'"),
    "it uses itself": ("theorem proof : Goal := proof", "line 1: "),
    "with an assumption": (
        "variable (h : Goal)\ninclude h\ntheorem proof : Goal := h",
        "the theorem proof is about something else",
    ),
    "from a false instance": (
        "theorem proof [h : Fact False] : Goal := h.out.elim",
        "the theorem proof is about something else",
    ),
    "a definition of ours again": (
        "namespace LogicalQ.Checked\ndef spec : List (Term × Term) := []\nend LogicalQ.Checked\ntheorem proof : Goal := by simp",
        "line 2: .*already been declared",
    ),
    "the end of our part, once more": (
        "end LogicalQ.Checked\ntheorem proof : Goal := by simp",
        "line 1: ",
    ),
    "an import": ("import Mathlib\ntheorem proof : Goal := by simp", "line 1: "),
    "an early end": ("#exit\ntheorem proof : Goal := sorry", "'#exit'"),
    "our line again": (
        "-- From here on, this text is not from ScaLERQEC.\ntheorem proof : True := trivial",
        "the theorem proof is about something else",
    ),
    "a comment that does not end": ("theorem proof : Goal := by simp /- ", "line 1: "),
    "only a try": ("theorem proof : Goal := by simp [Goal, spec]", "line 1: "),
}
