"""Every path the SDK calls is a route the platform serves.

``platform_routes.txt`` holds the platform routes the SDK calls, taken from the platform's OpenAPI
document. A path the SDK builds that is not listed is a typo or a route the platform does not
serve; a listed route nothing builds is stale. Methods are not compared.

The paths are read from the source, not from a run: string literals, f-strings, ``v2(...)``
templates, the path helpers and ``+`` between them.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[2] / "dagnam"
ROUTES = Path(__file__).with_name("platform_routes.txt")
ROOTS = ("/v2/", "/health/")
UPLOAD_STEPS = ("/{}", "/{}/parts", "/{}/complete")
"""What the shared upload helpers append to a reservation path ending ``/uploads``."""
_FRAGMENTS = frozenset({"/v2/", "/v2/{}", "/v2/users/"})
"""Pieces joined or compared at run time, not routes."""
DYNAMIC = {
    "/v2/training/jobs/{}/{}": "_job_action",
    "/v2/training/jobs/{}/run/{}": "_report",
}
"""Paths whose last word is chosen at run time, and the method every such word is passed to."""


def _normalise(text: str) -> str:
    return "/".join(
        "{}" if part.startswith("{") else part for part in text.split("?")[0].split("/")
    )


def _evaluate(node: ast.expr, names: dict[str, str]) -> str | None:
    """The path ``node`` spells, ``{}`` for each value only known at run time, else None."""
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.Name):
        return names.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _evaluate(node.left, names), _evaluate(node.right, names)
        return None if left is None or right is None else left + right
    if isinstance(node, ast.JoinedStr):
        parts = [_evaluate(value, names) for value in node.values]
        # A leading unknown is the API origin: what follows is the path.
        if len(node.values) > 1 and isinstance(node.values[0], ast.FormattedValue):
            parts[0] = parts[0] or ""
        return "".join("{}" if part is None else part for part in parts)
    if isinstance(node, ast.FormattedValue):
        return _evaluate(node.value, names)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id == "v2" and node.args:
            template = _evaluate(node.args[0], names)
            return None if template is None else "/v2" + template
        helper = names.get(f"{node.func.id}()")
        if helper is None:
            return None
        if "\0" not in helper:
            return helper
        suffix = _evaluate(node.args[1], names) if len(node.args) > 1 else ""
        return None if suffix is None else helper.replace("\0", suffix)
    return None


def _helpers(tree: ast.Module) -> Iterator[tuple[str, str]]:
    """Module functions that only return a path; ``\\0`` marks where a ``suffix`` argument goes."""
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and isinstance(node.body[-1], ast.Return):
            value = node.body[-1].value
            path = None if value is None else _evaluate(value, {"suffix": "\0"})
            if path is not None and path.startswith(ROOTS):
                yield f"{node.name}()", path


def _module_names(path: Path, trees: dict[str, ast.Module]) -> dict[str, str]:
    """The path helpers and path constants a module can see: its imports', then its own."""
    tree = trees[_module(path)]
    names: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module in trees:
            exported = dict(_helpers(trees[node.module]))
            for alias in node.names:
                if f"{alias.name}()" in exported:
                    names[f"{alias.name}()"] = exported[f"{alias.name}()"]
    names.update(_helpers(tree))
    return names


def _module(path: Path) -> str:
    return ".".join(path.relative_to(PACKAGE.parent).with_suffix("").parts)


def _paths(node: ast.AST, names: dict[str, str]) -> Iterator[str]:
    """The outermost path expressions under ``node``."""
    if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
        return  # a docstring
    if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
        if f"{node.name}()" in names:
            return  # a helper: its callers are read, with their suffixes
        names = dict(names)
        for inner in ast.walk(node):
            if isinstance(inner, ast.Assign) and isinstance(inner.targets[0], ast.Name):
                value = _evaluate(inner.value, names)
                if value is not None and value.startswith(ROOTS):
                    names[inner.targets[0].id] = value
    if isinstance(node, ast.expr):
        path = _evaluate(node, names)
        if path is not None and path.startswith(ROOTS):
            yield path
            return
    for child in ast.iter_child_nodes(node):
        yield from _paths(child, names)


def _arguments(trees: dict[str, ast.Module], method: str) -> Iterator[ast.expr]:
    """The second argument of every ``<object>.<method>(...)`` call."""
    for tree in trees.values():
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == method
                and len(node.args) > 1
            ):
                yield node.args[1]


def _words(trees: dict[str, ast.Module], method: str) -> set[str]:
    """Every word passed to ``method``; an upload step's ``resource`` is each one transferred."""
    resources = {_evaluate(node, {}) for node in _arguments(trees, "_transfer")}
    found = {
        _evaluate(node, {"resource": resource})
        for node in _arguments(trees, method)
        for resource in resources
        if resource is not None
    }
    return {word for word in found if word is not None}


def sdk_paths() -> set[str]:
    files = sorted(PACKAGE.rglob("*.py"))
    trees = {_module(path): ast.parse(path.read_text(encoding="utf-8")) for path in files}
    found: set[str] = set()
    for path in files:
        tree = trees[_module(path)]
        names = _module_names(path, trees)
        for node in tree.body:  # module constants such as AUDITS_PATH = v2("/audits")
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                value = _evaluate(node.value, names)
                if value is not None:
                    names[node.targets[0].id] = value
        found.update(map(_normalise, _paths(tree, names)))
    found -= _FRAGMENTS
    for template, method in DYNAMIC.items():
        assert template in found, f"{template} is no longer built: update DYNAMIC"
        found.remove(template)
        found.update(template.removesuffix("{}") + word for word in _words(trees, method))
    # A family that spells its own ``complete`` does not go through the shared helpers.
    for path in [p for p in found if p.endswith("/uploads")]:
        if f"{path}/{{}}/complete" not in found:
            found.update(path + step for step in UPLOAD_STEPS)
    return found


def platform_routes() -> set[str]:
    return {_normalise(line) for line in ROUTES.read_text(encoding="utf-8").split()}


def test_every_path_the_sdk_calls_is_served() -> None:
    missing = sorted(sdk_paths() - platform_routes())
    assert missing == [], "the SDK calls paths the platform does not serve"


def test_every_listed_route_is_still_called() -> None:
    stale = sorted(platform_routes() - sdk_paths())
    assert stale == [], "delete the routes nothing calls any more"


@pytest.mark.parametrize(
    ("source", "path"),
    [
        ('v2("/a/{x}", x=y) + "/b"', "/v2/a/{x}/b"),
        ('f"{self.api_url}/v2/a/{quote(x)}/b"', "/v2/a/{}/b"),
        ("f\"{self.api_url}{item(x, '/b')}\"", "/v2/i/{}/b"),
    ],
)
def test_the_scan_reads_each_way_a_path_is_built(source: str, path: str) -> None:
    node = ast.parse(source, mode="eval").body
    assert list(_paths(node, {"item()": "/v2/i/{}\0"})) == [path]
