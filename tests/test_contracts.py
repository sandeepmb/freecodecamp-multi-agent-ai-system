"""Every public function and method documents its contract."""

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
FILES = [p for p in (ROOT / "src").rglob("*.py") if "generated" not in p.parts]
FILES += [ROOT / "main.py", ROOT / "streamlit_app.py"]


def public(node, prefix=""):
    for child in node.body:
        name = getattr(child, "name", "_")
        if name.startswith("_") and name != "__len__":
            continue
        if isinstance(child, ast.ClassDef):
            yield from public(child, f"{child.name}.")
        elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield prefix + child.name, child


CASES = [
    pytest.param(node, id=f"{path.relative_to(ROOT).as_posix()}::{name}")
    for path in FILES
    for name, node in public(ast.parse(path.read_text(encoding="utf-8")))
]


@pytest.mark.parametrize("node", CASES)
def test_contract_is_documented(node):
    doc = ast.get_docstring(node) or ""
    for heading in ("Preconditions:", "Postconditions:", "Raises:"):
        assert heading in doc, f"missing {heading}"
    for arg in node.args.args:
        if arg.arg not in ("self", "cls"):
            assert arg.arg in doc, f"parameter {arg.arg} is not described"
    returns_value = any(isinstance(n, ast.Return) and n.value is not None for n in ast.walk(node))
    if returns_value:
        assert "Returns" in doc, "missing Returns:"
