"""AST compatibility tests enforcing the 3-layer acyclic SDK architecture."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

SDK_ROOT = Path(__file__).resolve().parents[2] / "recon_graphrag"

LAYER_RULES: dict[str, set[str]] = {
    "models": {"models"},
    "utils": {"utils"},
    "providers": {"providers"},
    "llm": {"llm", "providers"},
    "embeddings": {"embeddings", "providers", "models"},
    "observability": {"observability", "llm", "utils"},
    "graphdb": {"graphdb", "models"},
    "extraction": {"extraction", "models", "utils", "providers", "llm", "observability"},
    "resolution": {
        "resolution",
        "models",
        "utils",
        "providers",
        "llm",
        "embeddings",
        "observability",
        "graphdb",
    },
    "communities": {
        "communities",
        "models",
        "utils",
        "providers",
        "llm",
        "embeddings",
        "observability",
        "graphdb",
    },
    "retrieval": {
        "retrieval",
        "models",
        "utils",
        "providers",
        "llm",
        "embeddings",
        "observability",
        "graphdb",
    },
    "pipelines": {
        "pipelines",
        "models",
        "utils",
        "providers",
        "llm",
        "embeddings",
        "observability",
        "graphdb",
        "extraction",
        "resolution",
    },
}


def _imported_sdk_packages(file_path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    imports: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            modules = [node.module]
        for mod in modules:
            if mod == "recon_graphrag" or mod.startswith("recon_graphrag."):
                parts = mod.split(".")
                if len(parts) >= 2:
                    imports.append((node.lineno, parts[1]))
    return imports


def test_sdk_packages_respect_3_layer_acyclic_imports():
    violations: list[str] = []
    for file_path in sorted(SDK_ROOT.rglob("*.py")):
        rel = file_path.relative_to(SDK_ROOT)
        if len(rel.parts) < 2:
            continue
        pkg = rel.parts[0]
        assert pkg in LAYER_RULES, f"Unclassified SDK package {pkg!r} at {rel}"
        allowed = LAYER_RULES[pkg]
        for lineno, target in _imported_sdk_packages(file_path):
            if target not in allowed:
                violations.append(f"{rel}:{lineno}: package {pkg!r} cannot import {target!r}")
    assert not violations, "Layer violations:\n" + "\n".join(violations)


def test_config_package_removed():
    assert not (SDK_ROOT / "config").exists()


def test_root_import_keeps_database_drivers_lazy():
    probe = (
        "import sys, recon_graphrag; "
        "assert 'neo4j' not in sys.modules, 'neo4j imported eagerly'; "
        "assert 'gqlalchemy' not in sys.modules, 'gqlalchemy imported eagerly'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
