"""The type stub qepg.pyi has the names, the arguments and the documentation of the compiled module,
and the example in QEPG/README.md runs.
"""

import ast
import inspect
import re
from pathlib import Path

import scalerqec
from scalerqec import qepg

STUB = ast.parse((Path(scalerqec.__file__).parent / "qepg.pyi").read_text(encoding="utf-8"))


def names(node):
    """The names that a module or a class of the stub defines."""
    found = {x.name for x in node.body if isinstance(x, (ast.ClassDef, ast.FunctionDef))}
    return found | {x.target.id for x in node.body if isinstance(x, ast.AnnAssign)}


def public(found):
    return {name for name in found if not name.startswith("_")}


def arguments(function):
    """(name, only by keyword?, optional?) for every argument."""
    a = function.args
    required = len(a.args) - len(a.defaults)
    plain = [(x.arg, False, i >= required) for i, x in enumerate(a.args)]
    return plain + [
        (x.arg, True, default is not None) for x, default in zip(a.kwonlyargs, a.kw_defaults)
    ]


def compare(function, runtime):
    head, _, text = runtime.__doc__.partition("\n")  # name(argument: type = default, ...) -> type
    assert arguments(function) == arguments(ast.parse(f"def {head}: ...").body[0]), function.name
    assert (ast.get_docstring(function) or "") == inspect.cleandoc(text), function.name


def test_stub():
    assert public(names(STUB)) == public(dir(qepg))
    assert ast.get_docstring(STUB) == qepg.__doc__
    compared = 0
    for node in STUB.body:
        if isinstance(node, ast.FunctionDef):
            compare(node, getattr(qepg, node.name))
            compared += 1
        elif isinstance(node, ast.ClassDef):
            cls = getattr(qepg, node.name)
            assert public(names(node)) == public(vars(cls)), node.name
            assert ast.get_docstring(node) == inspect.cleandoc(cls.__doc__)
            for method in node.body:
                if (
                    isinstance(method, ast.FunctionDef)
                    and not method.decorator_list
                    and method.name not in ("__int__", "__index__")
                ):
                    compare(method, getattr(cls, method.name))
                    compared += 1
    assert compared > 30


def test_the_example_of_the_readme(monkeypatch):
    root = Path(__file__).parents[2]
    (block,) = re.findall(
        r"^```python\n(.*?)^```",
        (root / "QEPG" / "README.md").read_text(encoding="utf-8"),
        re.MULTILINE | re.DOTALL,
    )
    assert "# the number of fault sites, 33" in block
    monkeypatch.chdir(root)
    space = {}
    exec(block, space)
    assert space["graph"].get_total_noise() == 33
    assert space["det"].shape == (3000, 8) and space["obs"].shape == (3000,)
