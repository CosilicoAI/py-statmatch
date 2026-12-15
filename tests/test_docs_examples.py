"""Python examples in the README and docs import real names and pass real arguments."""

import ast
import importlib
import inspect
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
BLOCK = re.compile(r"^```python\n(.*?)^```", re.DOTALL | re.MULTILINE)


def _problems(page):
    names = {}  # what the page's examples have imported from statmatch so far
    for block in BLOCK.findall(page.read_text(encoding="utf-8")):
        nodes = list(ast.walk(ast.parse(block)))
        for node in nodes:
            if isinstance(node, ast.ImportFrom) and node.module.startswith("statmatch"):
                module = importlib.import_module(node.module)
                for alias in node.names:
                    if hasattr(module, alias.name):
                        names[alias.name] = getattr(module, alias.name)
                    else:
                        yield f"{node.module} has no {alias.name}"
        for node in nodes:
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
                continue
            if node.func.id not in names:
                continue
            signature = inspect.signature(names[node.func.id])
            # "f(..., k=1)" leaves arguments out on purpose.
            partial = any(
                isinstance(a, ast.Constant) and a.value is Ellipsis for a in node.args
            )
            bind = signature.bind_partial if partial else signature.bind
            try:
                bind(*node.args, **{kw.arg: kw.value for kw in node.keywords})
            except TypeError as error:
                yield f"{node.func.id}: {error}"


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_examples_use_the_real_api(page):
    assert list(_problems(page)) == []
