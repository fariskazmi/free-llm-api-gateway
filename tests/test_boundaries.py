"""Structural guarantees of the P0 carve-out."""

import ast
import pathlib

ENGINE_DIR = pathlib.Path("src/llm_gateway/engine")
GATEWAY_DIR = pathlib.Path("src/llm_gateway")
ALLOWED_PREFIXES = ("src.llm_gateway",)  # engine may import gateway-internal only
HOST_ONLY = pathlib.Path("src/llm_gateway/_host.py")  # sole exception


def _imports_of(path: pathlib.Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.append(node.module)
    return found


def test_engine_only_touches_the_app_via_host_seam():
    offenders = []
    for path in GATEWAY_DIR.rglob("*.py"):
        if path == HOST_ONLY:
            continue
        for mod in _imports_of(path):
            if mod.startswith("src.") and not mod.startswith(ALLOWED_PREFIXES):
                offenders.append(f"{path}: imports {mod}")
    assert not offenders, "\n".join(offenders)


def test_engine_never_imports_the_legacy_shims():
    offenders = []
    for path in GATEWAY_DIR.rglob("*.py"):
        for mod in _imports_of(path):
            if mod.startswith("src.workers"):
                offenders.append(f"{path}: imports {mod}")
    assert not offenders, "\n".join(offenders)


def test_legacy_paths_resolve_to_the_engine_modules():
    import llm_gateway.engine.model_pool_facade as engine_facade
    import llm_gateway.engine.model_pool_facade as legacy_facade
    from llm_gateway.engine.model_pool_facade import model_pool

    assert legacy_facade.ModelPool is engine_facade.ModelPool
    assert model_pool is engine_facade.model_pool


def test_legacy_setattr_forwards_to_engine(monkeypatch):
    """Tests monkeypatch llm_gateway.engine.model_pool_facade.model_pool — that write must
    be visible through the engine module too."""
    import llm_gateway.engine.model_pool_facade as engine_facade
    import llm_gateway.engine.model_pool_facade as legacy

    sentinel = object()
    monkeypatch.setattr(legacy, "model_pool", sentinel)
    assert engine_facade.model_pool is sentinel


def test_private_parsing_helpers_still_reachable_for_debug_script():
    from llm_gateway.engine.model_pool_facade import (  # noqa: F401
        _clean_malformed_json, _extract_json_payload, _is_schema_fragment,
    )
