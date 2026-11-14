"""Shared by every test: the repo root, `scripts/` on the import path, and the `assets` marker.

`scripts/` and its three folders are on `sys.path` so a test can `import train_video` the way the
other scripts do. The
`assets` marker (pyproject.toml) tags the tests that read the real data on this machine, so
`pytest -m "not assets"` is the portable run.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
for sub in ("", "train", "eval", "data"):
    entry = str(REPO_ROOT / "scripts" / sub)
    if entry not in sys.path:
        sys.path.insert(0, entry)


def _skip_hosts_whose_asset_is_absent() -> None:
    """A folder host may import third-party code at build time (hosts/stgcn needs the asset
    `asl_citizen_code`, configs/assets.yaml). Where that checkout is absent, building it skips the
    test instead of failing it, so the portable run stays green on a fresh clone."""
    try:
        import train_slr
    except ImportError:          # no torch: the tests that need it skip themselves
        return
    import pytest

    build = train_slr.build_model

    def build_model(name, *args, **kw):
        try:
            return build(name, *args, **kw)
        except FileNotFoundError as err:
            if name in train_slr.FOLDER_HOSTS:
                pytest.skip(f"host {name}: {err}")
            raise

    train_slr.build_model = build_model


_skip_hosts_whose_asset_is_absent()
