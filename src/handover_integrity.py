"""Verify immutable handover sources while notebooks acquire teaching outputs.

The original M4 manifest pins notebook 04 as historical training evidence.
That exact notebook may be preserved at the one archive path below while the
working notebook receives explanations and real outputs. No data, split,
model, metric, other code file, or arbitrary digest receives this exception.
The manifest and its expected digest are never rewritten.
"""

from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath, PureWindowsPath


OFFICIAL_NOTEBOOK = "notebooks/04_cross_validation.ipynb"
OFFICIAL_NOTEBOOK_SHA256 = "dc4a78c41a7942e8932ea68faae696f450da5894b6933ca093d5398db751b73d"
HISTORICAL_NOTEBOOK = "notebooks/history/04_cross_validation_official_20261109_111834_1dc92972.ipynb"


def _inside_file(root: Path, relative: str) -> Path:
    name = PurePosixPath(relative)
    windows = PureWindowsPath(relative)
    if (not relative or "\\" in relative or name.is_absolute() or windows.drive
            or any(part in ("", ".", "..") for part in relative.split("/"))):
        raise ValueError(f"Unsafe handover source path: {relative!r}")
    path = root / relative
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root) or resolved != path.absolute() or not resolved.is_file():
        raise ValueError(f"Handover source must be an ordinary project file: {relative}")
    return resolved


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve_historical_source(project_root: Path, relative: str, expected_sha256: str) -> Path:
    """Return a SHA-verified source for one entry in the unchanged M4 manifest.

    A byte-identical live file is always accepted first, so older handovers do
    not require an archive. Only the fixed original notebook/digest pair can
    resolve to its exact historical snapshot. Callers must separately protect
    the current notebook against changes during a test; this function makes
    no claim that the edited presentation notebook is the historical file.
    """
    root = Path(project_root).resolve(strict=True)
    live = _inside_file(root, relative)
    if _sha(live) == expected_sha256:
        return live
    if relative != OFFICIAL_NOTEBOOK or expected_sha256 != OFFICIAL_NOTEBOOK_SHA256:
        raise ValueError(f"Original M4 handover checksum changed: {relative}")
    historical = _inside_file(root, HISTORICAL_NOTEBOOK)
    if _sha(historical) != OFFICIAL_NOTEBOOK_SHA256:
        raise ValueError("Historical notebook 04 snapshot differs from the locked M4 checksum")
    return historical
