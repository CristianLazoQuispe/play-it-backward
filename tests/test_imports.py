"""The import contract: `import playbackward` works with numpy alone.

The data and QA halves of the project must never be blocked on a CUDA stack: a machine with only
numpy and pyyaml can reverse a clip, read the pair instrument and evaluate the loss reference.
"""

from __future__ import annotations

import ast
import importlib
import pkgutil
import subprocess
import sys
from pathlib import Path

import playbackward

SRC = Path(playbackward.__file__).resolve().parent
HEAVY = {"torch", "torchvision", "cv2", "mmcv", "mediapipe", "ultralytics"}

# The vendored SLR_2024 pipeline imports torch at module scope, as its original does. The contract
# still holds where it matters: nothing under `playbackward/slr/` or `playbackward/models/slr/` is
# reachable from `import playbackward`, and the subprocess test below is what enforces that.
VENDORED = ("playbackward.slr", "playbackward.models.slr")


def is_vendored(name: str) -> bool:
    return any(name == v or name.startswith(v + ".") for v in VENDORED)


def module_scope_heavy_imports(path: Path, heavy: set[str]) -> list[tuple[int, list[str]]]:
    tree = ast.parse(path.read_text())
    found = []
    for node in tree.body:                                # module scope only, not nested bodies
        names: list[str] = []
        if isinstance(node, ast.Import):
            names = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            names = [node.module.split(".")[0]]
        offending = sorted(set(names) & heavy)
        if offending:
            found.append((node.lineno, offending))
    return found


def test_importing_playbackward_does_not_pull_torch():
    """Run in a subprocess: this suite imports torch elsewhere, so `sys.modules` in process would
    pass for the wrong reason."""
    code = ("import sys; import playbackward; "
            "assert 'torch' not in sys.modules, 'import playbackward pulled in torch'; "
            "assert not [m for m in sys.modules if m.startswith('playbackward.slr')], "
            "'import playbackward pulled in the vendored pipeline'; print('ok')")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_every_module_imports_with_numpy_alone():
    for m in pkgutil.walk_packages(playbackward.__path__, prefix="playbackward."):
        if not is_vendored(m.name):
            importlib.import_module(m.name)


def test_no_module_scope_heavy_import_in_the_package():
    """A heavy dependency may be imported inside a function, never at module scope."""
    offending = {str(p.relative_to(SRC)): hits
                 for p in sorted(SRC.rglob("*.py")) if "slr" not in p.parts
                 if (hits := module_scope_heavy_imports(p, HEAVY))}
    assert not offending, f"module-scope heavy imports: {offending}"


def test_package_has_a_version():
    assert playbackward.__version__
