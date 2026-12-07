#!/usr/bin/env python3
"""Build the upload zips for the demo targets.

One zip per target: test-cases/demo-target.zip and
test-cases/demo-scenarios/<name>.zip. Only source files go in: ground truth,
READMEs and the runbook stay out so no model can read the answers.

    python scripts/build_demo_zip.py
"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent / "test-cases"
SOURCE_SUFFIXES = {".py", ".c", ".h", ".js", ".html"}


def targets() -> list[Path]:
    """Every demo target: a directory that carries a ground_truth.json."""
    found = [ROOT / "demo-target"]
    found += sorted(p.parent for p in (ROOT / "demo-scenarios").glob("*/ground_truth.json"))
    return [t for t in found if t.is_dir()]


def build(src: Path) -> Path:
    out = src.with_suffix(".zip")
    files = sorted(
        p for p in src.rglob("*")
        if p.is_file() and p.suffix in SOURCE_SUFFIXES and "__pycache__" not in p.parts
        # Empty package markers would cost one model call each for nothing.
        and p.stat().st_size > 0
    )
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            # Fixed timestamp so rebuilding an unchanged tree gives the same zip.
            info = zipfile.ZipInfo(path.relative_to(src.parent).as_posix(), date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, path.read_bytes())
    print(f"wrote {out} ({len(files)} files)")
    return out


def main() -> int:
    for src in targets():
        build(src)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
