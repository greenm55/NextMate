"""Validate and snapshot the current trained network under a versioned name."""

from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path

import net


ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate net.npz and create an immutable, versioned model snapshot."
    )
    parser.add_argument("version", help="Version label, for example 0.1.0 or 0.2.0")
    parser.add_argument(
        "--overwrite", action="store_true", help="Replace a checkpoint with the same version label."
    )
    args = parser.parse_args()

    if not re.fullmatch(r"\d+\.\d+\.\d+", args.version):
        parser.error("version must use semantic version format, for example 0.1.0")

    source = net.FILE
    if not source.is_file():
        parser.error(f"Source model not found: {source}")

    try:
        net.load(source)  # Validate the archive and all tensor dimensions first.
    except Exception as exc:
        parser.error(f"Source model is not a readable NexMate checkpoint: {exc}")

    MODELS.mkdir(parents=True, exist_ok=True)
    destination = MODELS / f"nexmate-{args.version}.npz"
    if destination.exists() and not args.overwrite:
        parser.error(f"Checkpoint already exists: {destination}; use --overwrite deliberately.")

    shutil.copy2(source, destination)
    net.load(destination)  # Verify the copied artifact as well.
    print(f"Created checkpoint: {destination.relative_to(ROOT)}")
    print("This file is now independent of future writes to net.npz.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
