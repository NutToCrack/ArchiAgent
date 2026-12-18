"""The way in: a drawing becomes vectors, whatever it arrived as.

Three kinds of file turn up, and only one of them needs a neural network:

- **A DXF** is already vectors. It is read as it is; nothing is invented and nothing is installed.
- **A PDF drawn in CAD** holds its lines as lines. ArchiVectorizer reads those exactly, without the network.
- **A scan or a photograph** has pixels, and that is the hard case: ArchiVectorizer's U-Net traces it, which
  needs torch and a trained checkpoint — gigabytes. That is why it is the `scans` extra and not a dependency:
  an architect who only prints models should never have to download it, and when it is missing the answer
  says what to install rather than failing with an import error.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from archi.config import ArchiError

VECTOR = {".dxf"}
PAGES = {".pdf"}
RASTER = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}
READABLE = VECTOR | PAGES | RASTER
INSTALL = ('This drawing is pixels, so it has to be traced first, and that is the "scans" extra: '
           'uv pip install "archi-image[scans]" (about 2 GB, torch and the trained checkpoint). '
           "A DXF, or a PDF drawn in CAD rather than scanned, needs none of it.")


def available() -> bool:
    """Whether the tracer is installed. Checked, never assumed."""
    try:
        import archivectorizer  # noqa: F401
    except Exception:
        return False
    return True


def version() -> str:
    try:
        from importlib.metadata import version as _version

        return _version("archivectorizer")
    except Exception:
        return ""


def to_vectors(source: Path, out_dir: Path, dpi: int | None = None, scale: int | None = None) -> dict[str, Any]:
    """One drawing as a DXF in `out_dir`, and how it got there.

    Returns {"dxf": Path, "route": "copied" | "vector_pdf" | "traced", "seconds": float, "preview": Path|None}.
    """
    import time

    suffix = source.suffix.lower()
    if suffix not in READABLE:
        raise ArchiError(f"Archi reads {', '.join(sorted(READABLE))} as drawings, not "
                         f"{suffix or 'a file with no suffix'}.")
    out_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    if suffix in VECTOR:
        target = out_dir / f"{source.stem}.dxf"
        if source.resolve() != target.resolve():
            shutil.copyfile(source, target)
        return {"dxf": target, "route": "copied", "seconds": round(time.monotonic() - started, 1),
                "preview": None}
    if not available():
        raise ArchiError(INSTALL)
    from archivectorizer import vectorize_image

    result = vectorize_image(str(source), out_dir=str(out_dir), dpi=dpi, scale=scale)
    if not getattr(result, "dxf", None):
        raise ArchiError(f"The tracer read no lines in {source.name}. A sharper scan, or a higher dpi, "
                         f"usually fixes it.")
    return {"dxf": Path(result.dxf), "route": "vector_pdf" if suffix in PAGES else "traced",
            "seconds": round(time.monotonic() - started, 1),
            "preview": Path(result.compare) if getattr(result, "compare", None) else None}
