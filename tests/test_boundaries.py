"""Structural guarantees of the standalone gateway's layering.

GW is fully standalone (Task G3): there is no host app anymore, so the old
carve-out rule ("engine may only reach mgp's ``src.*`` via ``_host.py``") is
replaced by two sharper rules that still guard the same seam:

1. Nothing under ``llm_gateway/`` may import ``src.*`` at all (the actual
   severance proof at the AST level — no file, anywhere, references the old
   host app's package root). This is the static-analysis mirror of the
   Docker-image runtime check (``import src`` must fail in the built image).
2. ``llm_gateway/infra/*`` is now the host-primitive layer (DB/Redis/logging/
   durable-state), and ``llm_gateway/_host.py`` is the sole seam through which
   the engine/service/admission/client layers reach it. Infra must not import
   back from those upper layers (that would make the seam circular), and the
   upper layers must not reach into ``infra`` directly (that would bypass the
   seam the same way reaching into mgp's ``src.*`` used to).
"""

import ast
import pathlib

PACKAGE_ROOT = pathlib.Path(__file__).resolve().parent.parent / "llm_gateway"
INFRA_DIR = PACKAGE_ROOT / "infra"
HOST_SEAM = PACKAGE_ROOT / "_host.py"
UPPER_LAYERS = ("engine", "service", "admission", "client")
UPPER_LAYER_PREFIXES = tuple(f"llm_gateway.{layer}" for layer in UPPER_LAYERS) + (
    "llm_gateway.control_plane",
)


def _imports_of(path: pathlib.Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.append(node.module)
    return found


def test_no_file_imports_the_old_host_app():
    """Severance proof (AST-level): nothing under llm_gateway/ may import
    ``src`` or ``src.*`` (motorcyclegearpicker's package root). The gateway
    is a standalone package now — there is no host app to reach into."""
    offenders = []
    for path in PACKAGE_ROOT.rglob("*.py"):
        for mod in _imports_of(path):
            if mod == "src" or mod.startswith("src."):
                offenders.append(f"{path}: imports {mod}")
    assert not offenders, "\n".join(offenders)


def test_infra_never_imports_the_upper_layers():
    """``llm_gateway/infra`` is the lowest layer (DB/Redis/logging/durable
    state). If it imported back from engine/service/admission/client/
    control_plane, the host seam would be circular and infra could no longer
    be swapped out independently of the engine built on top of it."""
    offenders = []
    for path in INFRA_DIR.rglob("*.py"):
        for mod in _imports_of(path):
            if mod.startswith(UPPER_LAYER_PREFIXES):
                offenders.append(f"{path}: imports {mod}")
    assert not offenders, "\n".join(offenders)


def test_host_seam_only_reaches_into_infra():
    """``_host.py`` is the sole seam module the upper layers touch for
    persistence/logging/Redis. It may import from ``llm_gateway.infra`` (and
    stdlib/third-party) but never from engine/service/admission/client/
    control_plane -- it exists to decouple those FROM the host, not the
    reverse."""
    offenders = [
        mod
        for mod in _imports_of(HOST_SEAM)
        if mod.startswith("llm_gateway.") and not mod.startswith("llm_gateway.infra")
    ]
    assert not offenders, offenders


def test_upper_layers_touch_infra_only_via_the_host_seam():
    """engine/service/admission/client may import ``llm_gateway._host`` (the
    seam) and each other, but never ``llm_gateway.infra`` directly -- that
    would bypass the seam the same way reaching into mgp's ``src.*`` used to,
    and defeats the point of infra being swappable behind ``_host.py``."""
    offenders = []
    for layer in UPPER_LAYERS:
        for path in (PACKAGE_ROOT / layer).rglob("*.py"):
            for mod in _imports_of(path):
                if mod.startswith("llm_gateway.infra"):
                    offenders.append(f"{path}: imports {mod}")
    assert not offenders, "\n".join(offenders)


def test_private_parsing_helpers_still_reachable_for_debug_script():
    from llm_gateway.engine.model_pool_facade import (  # noqa: F401
        _clean_malformed_json, _extract_json_payload, _is_schema_fragment,
    )
