#!/usr/bin/env python3
"""
Run LK0's complete puzzle benchmark suite in one command.

Defaults:
- Uses NextMate/data/lk0_puzzle_benchmark.jsonl
- Automatically selects the highest semantic-versioned .npz checkpoint
- Runs search depths 3, 4, and 5
- Defaults to engine version 0.2.1
- Writes timestamped, non-overwriting benchmark results

Version directory layout:
    checkpoint version -> model major
    engine version     -> engine major and update

Example:
    checkpoint 0.2.0 + engine 0.2.1
    -> data/results/model-0/engine-v2/update-1/

The script loads checkpoints locally. It never uploads model data, calls the
Lichess Bot API, or needs an API token. It optionally reads the public
LK0Chess profile to report the current Lichess Blitz Glicko-2 rating.

Puzzle match rate is not a valid conversion to chess-player Elo.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

# Import LK0's production modules from NextMate/, regardless of current folder.
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import chess
    import engine
    import net
except ImportError as exc:
    raise SystemExit(
        "Could not import LK0's project modules. Put this script in "
        "NextMate/LK0_Puzzle_Benchmark_Tools/ and install NextMate's requirements."
    ) from exc


DEFAULT_DEPTHS = (3, 4, 5)
DEFAULT_ENGINE_VERSION = "0.2.1"
DEFAULT_LICHESS_USER = "LK0Chess"

PUZZLE_FILE = PROJECT_ROOT / "data" / "lk0_puzzle_benchmark.jsonl"
RESULTS_ROOT = PROJECT_ROOT / "data" / "results"

VERSION_PATTERN = re.compile(
    r"(?<!\d)v?(\d+)\.(\d+)\.(\d+)(?!\d)",
    re.IGNORECASE,
)

STRICT_VERSION_PATTERN = re.compile(
    r"v?(\d+)\.(\d+)\.(\d+)",
    re.IGNORECASE,
)

SKIP_DIRECTORY_NAMES = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "data",
    "site-packages",
}


def sha256_file(path: Path) -> str:
    """Calculate a file's SHA-256 without loading it all into memory."""
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def git_commit() -> str | None:
    """Return the current Git commit, if this project is in a Git repository."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )

        return result.stdout.strip() or None

    except (OSError, subprocess.SubprocessError):
        return None


def parse_version(path: Path) -> tuple[int, int, int] | None:
    """Extract a semantic version from a checkpoint filename."""
    match = VERSION_PATTERN.search(path.stem)

    if not match:
        return None

    return tuple(int(part) for part in match.groups())


def parse_version_string(value: str) -> tuple[int, int, int] | None:
    """Parse a complete semantic version such as 0.2.1 or v0.2.1."""
    match = STRICT_VERSION_PATTERN.fullmatch(value.strip())

    if not match:
        return None

    return tuple(int(part) for part in match.groups())


def normalize_version_string(value: str) -> str:
    """Validate and normalize a semantic version to X.Y.Z."""
    version = parse_version_string(value)

    if version is None:
        raise ValueError(
            f"Invalid semantic version {value!r}. "
            "Expected a version such as 0.2.1."
        )

    return ".".join(str(part) for part in version)


def discover_latest_checkpoint(
    explicit_path: Path | None,
) -> tuple[Path, str]:
    """
    Find the checkpoint to benchmark.

    An explicit --model path takes priority.

    Otherwise, the highest semantic-versioned .npz checkpoint anywhere
    in the project is selected.

    If no versioned checkpoint exists, root net.npz is accepted as a
    fallback with a warning. The script never silently creates a random
    network for benchmarking.
    """

    if explicit_path is not None:
        path = explicit_path.expanduser()

        if not path.is_absolute():
            path = PROJECT_ROOT / path

        path = path.resolve()

        if not path.is_file():
            raise FileNotFoundError(
                f"Requested model checkpoint not found: {path}"
            )

        version = parse_version(path)

        label = (
            ".".join(map(str, version))
            if version
            else "explicit-unversioned"
        )

        return path, label

    candidates: list[
        tuple[tuple[int, int, int], Path]
    ] = []

    for path in PROJECT_ROOT.rglob("*.npz"):
        try:
            relative_parts = path.relative_to(PROJECT_ROOT).parts

        except ValueError:
            continue

        if any(
            part in SKIP_DIRECTORY_NAMES
            for part in relative_parts
        ):
            continue

        version = parse_version(path)

        if version is not None and path.is_file():
            candidates.append((version, path.resolve()))

    if candidates:
        # Highest semantic version wins.
        # Stable path ordering breaks equal-version ties.
        candidates.sort(
            key=lambda item: (item[0], str(item[1]))
        )

        version, selected = candidates[-1]

        return selected, ".".join(map(str, version))

    fallback = PROJECT_ROOT / "net.npz"

    if fallback.is_file():
        print(
            "WARNING: No versioned .npz checkpoints were found. "
            "Falling back to net.npz; this cannot guarantee that it is the newest model."
        )

        return fallback.resolve(), "unversioned-net.npz"

    raise FileNotFoundError(
        "No versioned model checkpoint was found. Expected files such as "
        "models/nexmate-0.2.0.npz or models/nexmate-0.1.3.npz. "
        "The script will not silently benchmark a randomly initialized network."
    )


def read_puzzles(
    path: Path,
    limit: int | None,
) -> list[dict[str, Any]]:
    """Read and minimally validate the generated JSONL puzzle pack."""

    if not path.is_file():
        raise FileNotFoundError(
            f"Puzzle pack not found: {path}\n"
            "Build it first with LK0_Puzzle_Benchmark_Tools/"
            "build_lk0_puzzle_benchmark.py."
        )

    puzzles: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {path}: {exc}"
                ) from exc

            required = {
                "puzzle_id",
                "rating",
                "rating_band",
                "position_fen",
                "expected_first_move_uci",
                "benchmark_categories",
            }

            missing = required - record.keys()

            if missing:
                raise ValueError(
                    f"Puzzle line {line_number} is missing fields: "
                    f"{', '.join(sorted(missing))}"
                )

            puzzles.append(record)

            if limit is not None and len(puzzles) >= limit:
                break

    if not puzzles:
        raise ValueError(f"No puzzles were found in {path}.")

    return puzzles


def fetch_public_lichess_rating(
    username: str,
) -> dict[str, Any]:
    """
    Retrieve a public, unauthenticated Lichess profile.

    No API token is sent or requested.
    Lichess ratings use Glicko-2, not Elo.
    """

    url = f"https://lichess.org/api/user/{username}"

    try:
        response = requests.get(
            url,
            headers={
                "User-Agent": "LK0-Puzzle-Benchmark/1.0"
            },
            timeout=(5, 12),
        )

        response.raise_for_status()
        payload = response.json()

        blitz = (
            (payload.get("perfs") or {}).get("blitz")
            or {}
        )

        if not blitz or "rating" not in blitz:
            return {
                "available": False,
                "username": username,
                "reason": (
                    "Public profile did not include a Blitz rating."
                ),
            }

        return {
            "available": True,
            "username": payload.get("username", username),
            "rating": blitz.get("rating"),
            "games": blitz.get("games"),
            "rating_deviation": blitz.get("rd"),
            "progress": blitz.get("prog"),
            "rating_system": "Glicko-2",
            "time_control": "Blitz",
            "source_url": f"https://lichess.org/@/{username}",
        }

    except (
        requests.RequestException,
        ValueError,
        TypeError,
    ) as exc:
        return {
            "available": False,
            "username": username,
            "reason": (
                f"Could not retrieve public Lichess profile: {exc}"
            ),
        }


def version_directory_labels(
    checkpoint_version: str,
    engine_version: str,
) -> dict[str, str]:
    """
    Derive the results directory from the independent model and engine versions.

    The checkpoint version determines the model directory:
        checkpoint 0.2.0 -> model-0

    The engine version determines the engine and update directories:
        engine 0.2.1 -> engine-v2/update-1

    Combined example:
        checkpoint 0.2.0
        engine 0.2.1
        -> model-0/engine-v2/update-1
    """

    checkpoint_parts = parse_version_string(checkpoint_version)
    engine_parts = parse_version_string(engine_version)

    if checkpoint_parts is None:
        model_folder = "model-unversioned"
        model_major = "unversioned"

    else:
        model_major = str(checkpoint_parts[0])
        model_folder = f"model-{int(model_major)}"

    if engine_parts is None:
        engine_folder = "engine-unversioned"
        update_folder = "update-unversioned"
        engine_major = "unversioned"
        update = "unversioned"

    else:
        # The second semantic component represents the engine generation.
        # The third semantic component represents the engine update.
        engine_major = str(engine_parts[1])
        update = str(engine_parts[2])

        engine_folder = f"engine-v{int(engine_major)}"
        update_folder = f"update-{int(update)}"

    version_path = (
        f"{model_folder}/{engine_folder}/{update_folder}"
    )

    return {
        "model_folder": model_folder,
        "engine_folder": engine_folder,
        "update_folder": update_folder,
        "version_path": version_path,
        "model_major": model_major,
        "engine_major": engine_major,
        "update": update,
    }


def new_run_directory(
    checkpoint_version: str,
    engine_version: str,
) -> tuple[Path, dict[str, str]]:
    """
    Create a timestamped run directory without overwriting previous results.

    Directory layout is derived from both independent versions.
    Runs on the same day receive suffixes -02, -03, etc.
    """

    labels = version_directory_labels(
        checkpoint_version,
        engine_version,
    )

    version_root = (
        RESULTS_ROOT
        / labels["model_folder"]
        / labels["engine_folder"]
        / labels["update_folder"]
    )

    version_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    date_label = datetime.now().strftime("%d-%m-%Y")

    candidate = version_root / f"run-{date_label}"
    suffix = 2

    while candidate.exists():
        candidate = (
            version_root
            / f"run-{date_label}-{suffix:02d}"
        )
        suffix += 1

    candidate.mkdir()

    return candidate, labels


def validate_puzzle_position(
    record: dict[str, Any],
) -> tuple[chess.Board, chess.Move]:
    """Validate a puzzle FEN and its reference first move."""

    board = chess.Board(record["position_fen"])

    if not board.is_valid():
        raise ValueError(
            f"Puzzle {record['puzzle_id']} has an invalid position."
        )

    expected = chess.Move.from_uci(
        record["expected_first_move_uci"]
    )

    if expected not in board.legal_moves:
        raise ValueError(
            f"Puzzle {record['puzzle_id']} has an illegal reference move "
            f"{expected.uci()}."
        )

    return board, expected


def run_one_depth(
    puzzles: list[dict[str, Any]],
    model: Any,
    depth: int,
    output_dir: Path,
    checkpoint_path: Path,
    checkpoint_version: str,
    engine_version: str,
) -> dict[str, Any]:
    """Run the full puzzle pack at one search depth."""

    rows: list[dict[str, Any]] = []

    category_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "total": 0,
            "matches": 0,
            "times": [],
        }
    )

    band_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "total": 0,
            "matches": 0,
        }
    )

    total_matches = 0
    total_errors = 0
    elapsed_values: list[float] = []

    print(
        f"\n=== Search depth {depth} plies: "
        f"{len(puzzles)} puzzles ==="
    )

    for index, puzzle in enumerate(puzzles, start=1):
        puzzle_id = str(puzzle["puzzle_id"])
        categories = list(
            puzzle.get("benchmark_categories", [])
        )
        rating_band = str(puzzle["rating_band"])

        try:
            board, expected = validate_puzzle_position(puzzle)
            original_fen = board.fen()

            started = time.perf_counter()

            chosen = engine.choose_move(
                board,
                model,
                depth=depth,
            )

            elapsed = time.perf_counter() - started

            if board.fen() != original_fen:
                raise RuntimeError(
                    "Engine modified the input board."
                )

            if (
                chosen is not None
                and chosen not in board.legal_moves
            ):
                raise RuntimeError(
                    f"Engine returned illegal move {chosen.uci()}."
                )

            chosen_uci = (
                chosen.uci()
                if chosen is not None
                else ""
            )

            match = chosen == expected

            total_matches += int(match)
            elapsed_values.append(elapsed)

            band_stats[rating_band]["total"] += 1
            band_stats[rating_band]["matches"] += int(match)

            for category in categories:
                stats = category_stats[category]
                stats["total"] += 1
                stats["matches"] += int(match)
                stats["times"].append(elapsed)

            rows.append({
                "puzzle_id": puzzle_id,
                "rating": puzzle["rating"],
                "rating_band": rating_band,
                "categories": " ".join(categories),
                "engine_move_uci": chosen_uci,
                "reference_move_uci": expected.uci(),
                "reference_mainline_match": match,
                "time_ms": round(elapsed * 1000, 3),
                "popularity": puzzle.get("popularity"),
                "nb_plays": puzzle.get("nb_plays"),
                "lichess_puzzle_url": puzzle.get(
                    "lichess_puzzle_url"
                ),
                "error": "",
            })

        except Exception as exc:
            total_errors += 1

            rows.append({
                "puzzle_id": puzzle_id,
                "rating": puzzle.get("rating"),
                "rating_band": rating_band,
                "categories": " ".join(categories),
                "engine_move_uci": "",
                "reference_move_uci": puzzle.get(
                    "expected_first_move_uci",
                    "",
                ),
                "reference_mainline_match": False,
                "time_ms": "",
                "popularity": puzzle.get("popularity"),
                "nb_plays": puzzle.get("nb_plays"),
                "lichess_puzzle_url": puzzle.get(
                    "lichess_puzzle_url"
                ),
                "error": f"{type(exc).__name__}: {exc}",
            })

        if index % 10 == 0 or index == len(puzzles):
            print(
                f"Depth {depth}: {index}/{len(puzzles)} | "
                f"reference matches {total_matches} | "
                f"errors {total_errors}"
            )

    csv_path = (
        output_dir / "lk0_puzzle_benchmark_results.csv"
    )

    fieldnames = list(rows[0].keys())

    with csv_path.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(rows)

    evaluated = len(rows) - total_errors

    summary: dict[str, Any] = {
        "engine_version": engine_version,
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_version": checkpoint_version,
        "depth_plies": depth,
        "puzzles_requested": len(puzzles),
        "puzzles_evaluated": evaluated,
        "puzzle_errors": total_errors,
        "reference_first_move_matches": total_matches,
        "reference_first_move_match_rate": (
            total_matches / evaluated
            if evaluated
            else None
        ),
        "mean_time_ms": (
            statistics.mean(elapsed_values) * 1000
            if elapsed_values
            else None
        ),
        "median_time_ms": (
            statistics.median(elapsed_values) * 1000
            if elapsed_values
            else None
        ),
        "categories": {},
        "rating_bands": {},
        "scoring_warning": (
            "This is exact agreement with Lichess's stored reference first move. "
            "A mismatch is not conclusive proof of an incorrect move because "
            "alternative valid solutions may exist."
        ),
        "puzzle_elo_warning": (
            "Puzzle ratings and reference-move match rates do not directly "
            "estimate chess-player Elo."
        ),
    }

    for category, stats in sorted(category_stats.items()):
        count = stats["total"]

        summary["categories"][category] = {
            "total": count,
            "matches": stats["matches"],
            "match_rate": (
                stats["matches"] / count
                if count
                else None
            ),
            "mean_time_ms": (
                statistics.mean(stats["times"]) * 1000
                if stats["times"]
                else None
            ),
        }

    for band, stats in sorted(band_stats.items()):
        count = stats["total"]

        summary["rating_bands"][band] = {
            "total": count,
            "matches": stats["matches"],
            "match_rate": (
                stats["matches"] / count
                if count
                else None
            ),
        }

    summary_path = (
        output_dir
        / "lk0_puzzle_benchmark_results_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    return {
        "summary": summary,
        "rows": rows,
        "csv_path": csv_path,
        "summary_path": summary_path,
    }


def build_comparisons(
    depth_results: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    """Compare move selection across search depths."""

    comparisons: dict[str, Any] = {}

    if not depth_results:
        return comparisons

    baseline_depth = min(depth_results)

    baseline_rows = {
        row["puzzle_id"]: row
        for row in depth_results[baseline_depth]["rows"]
        if not row["error"]
    }

    for depth, result in sorted(depth_results.items()):
        if depth == baseline_depth:
            continue

        current_rows = {
            row["puzzle_id"]: row
            for row in result["rows"]
            if not row["error"]
        }

        compared_ids = (
            set(baseline_rows)
            & set(current_rows)
        )

        changed_moves = 0
        changed_to_match = 0
        changed_away_from_match = 0

        for puzzle_id in compared_ids:
            base = baseline_rows[puzzle_id]
            current = current_rows[puzzle_id]

            if (
                base["engine_move_uci"]
                != current["engine_move_uci"]
            ):
                changed_moves += 1

            if (
                not base["reference_mainline_match"]
                and current["reference_mainline_match"]
            ):
                changed_to_match += 1

            if (
                base["reference_mainline_match"]
                and not current["reference_mainline_match"]
            ):
                changed_away_from_match += 1

        baseline_rate = (
            depth_results[baseline_depth]["summary"]
            ["reference_first_move_match_rate"]
        )

        current_rate = (
            result["summary"]
            ["reference_first_move_match_rate"]
        )

        comparisons[str(depth)] = {
            "compared_to_depth": baseline_depth,
            "puzzles_compared": len(compared_ids),
            "engine_move_changed_count": changed_moves,
            "reference_match_improved_count": changed_to_match,
            "reference_match_regressed_count": (
                changed_away_from_match
            ),
            "match_rate_delta": (
                current_rate - baseline_rate
                if (
                    current_rate is not None
                    and baseline_rate is not None
                )
                else None
            ),
        }

    return {
        "baseline_depth": baseline_depth,
        "depth_comparisons": comparisons,
    }


def write_markdown_report(
    path: Path,
    run_id: str,
    engine_version: str,
    version_path: str,
    checkpoint_path: Path,
    checkpoint_version: str,
    checkpoint_hash: str,
    lichess_rating: dict[str, Any],
    depth_results: dict[int, dict[str, Any]],
    comparisons: dict[str, Any],
    puzzle_count: int,
) -> None:
    """Write the human-readable benchmark report."""

    lines = [
        "# LK0 Automated Puzzle Benchmark",
        "",
        f"- Run: `{run_id}`",
        f"- Engine version: `{engine_version}`",
        f"- Checkpoint version: `{checkpoint_version}`",
        f"- Results directory: `{version_path}`",
        f"- Checkpoint: `{checkpoint_path}`",
        f"- Checkpoint SHA-256: `{checkpoint_hash}`",
        f"- Puzzle count: `{puzzle_count}`",
        "",
        "## Playing-strength reference",
        "",
    ]

    if lichess_rating.get("available"):
        lines.extend([
            f"Current public Lichess Blitz rating for "
            f"[{lichess_rating.get('username')}]"
            f"({lichess_rating.get('source_url')}): "
            f"**{lichess_rating.get('rating')}**.",
            "",
            "Lichess uses Glicko-2. This is the account's actual online rating, "
            "not an Elo estimate inferred from puzzle accuracy.",
        ])

        if lichess_rating.get("rating_deviation") is not None:
            lines.append(
                f"- Lichess rating deviation: "
                f"{lichess_rating['rating_deviation']}"
            )

        if lichess_rating.get("games") is not None:
            lines.append(
                f"- Lichess Blitz games recorded: "
                f"{lichess_rating['games']}"
            )

    else:
        lines.extend([
            "Current Lichess rating: **unavailable**.",
            (
                "Reason: "
                + lichess_rating.get(
                    "reason",
                    "No profile data returned.",
                )
            ),
        ])

    lines.extend([
        "",
        "**Puzzle-derived player Elo:** not calculated. A first-move match rate "
        "on Lichess puzzles cannot be converted reliably into player Elo without "
        "a calibrated reference population, time controls, and adjudication of "
        "alternative correct moves.",
        "",
        "## Results by search depth",
        "",
        "| Depth | Evaluated | Reference matches | Match rate | Mean ms | Median ms | Errors |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for depth, result in sorted(depth_results.items()):
        summary = result["summary"]

        rate = summary["reference_first_move_match_rate"]

        rate_text = (
            f"{rate:.1%}"
            if rate is not None
            else "n/a"
        )

        mean_text = (
            f"{summary['mean_time_ms']:.1f}"
            if summary["mean_time_ms"] is not None
            else "n/a"
        )

        median_text = (
            f"{summary['median_time_ms']:.1f}"
            if summary["median_time_ms"] is not None
            else "n/a"
        )

        lines.append(
            f"| {depth} | "
            f"{summary['puzzles_evaluated']} | "
            f"{summary['reference_first_move_matches']} | "
            f"{rate_text} | "
            f"{mean_text} | "
            f"{median_text} | "
            f"{summary['puzzle_errors']} |"
        )

    lines.extend([
        "",
        "## Depth comparison",
        "",
    ])

    if comparisons.get("depth_comparisons"):
        lines.extend([
            "| Depth | Puzzles compared | Moves changed vs baseline | Match gains | Match losses | Match-rate delta |",
            "|---:|---:|---:|---:|---:|---:|",
        ])

        for depth, data in comparisons[
            "depth_comparisons"
        ].items():
            delta = data["match_rate_delta"]

            delta_text = (
                f"{delta:+.1%}"
                if delta is not None
                else "n/a"
            )

            lines.append(
                f"| {depth} | "
                f"{data['puzzles_compared']} | "
                f"{data['engine_move_changed_count']} | "
                f"{data['reference_match_improved_count']} | "
                f"{data['reference_match_regressed_count']} | "
                f"{delta_text} |"
            )

    else:
        lines.append(
            "Only one depth was run; no depth comparison is available."
        )

    lines.extend([
        "",
        "## Interpretation cautions",
        "",
        "- Lichess puzzle ratings are puzzle-difficulty ratings, not player Elo.",
        "- Categories overlap; a puzzle may count in multiple category totals.",
        "- An exact reference first-move mismatch is not necessarily an incorrect move.",
        "- Compare runs only when the puzzle pack, checkpoint, engine revision, and time settings are controlled.",
        "",
    ])

    path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(
        description=(
            "Run LK0's versioned multi-depth puzzle benchmark suite."
        )
    )

    parser.add_argument(
        "--depths",
        nargs="+",
        type=int,
        default=list(DEFAULT_DEPTHS),
        help="Search depths in plies (default: 3 4 5).",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Optional puzzle limit for a smoke test; "
            "omit for the full pack."
        ),
    )

    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help=(
            "Optional explicit checkpoint path. "
            "Otherwise the highest semantic version wins."
        ),
    )

    parser.add_argument(
        "--engine-version",
        type=str,
        default=DEFAULT_ENGINE_VERSION,
        help=(
            "LK0 engine semantic version, separate from the model "
            "checkpoint version (default: 0.2.1)."
        ),
    )

    parser.add_argument(
        "--lichess-user",
        default=DEFAULT_LICHESS_USER,
        help=(
            "Public Lichess username for current Blitz rating lookup "
            "(no token used)."
        ),
    )

    parser.add_argument(
        "--skip-lichess-rating",
        action="store_true",
        help=(
            "Skip the optional public Lichess profile lookup."
        ),
    )

    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        engine_version = normalize_version_string(
            args.engine_version
        )

    except ValueError as exc:
        raise SystemExit(str(exc)) from exc

    depths = sorted(set(args.depths))

    if not depths or any(depth < 1 for depth in depths):
        raise SystemExit(
            "All search depths must be positive integers."
        )

    if args.limit is not None and args.limit < 1:
        raise SystemExit(
            "--limit must be positive."
        )

    checkpoint_path, checkpoint_version = (
        discover_latest_checkpoint(args.model)
    )

    puzzle_records = read_puzzles(
        PUZZLE_FILE,
        args.limit,
    )

    version_labels = version_directory_labels(
        checkpoint_version,
        engine_version,
    )

    print(f"Project: {PROJECT_ROOT}")
    print(f"Puzzle pack: {PUZZLE_FILE}")
    print(f"Puzzles loaded: {len(puzzle_records)}")
    print(f"Selected checkpoint: {checkpoint_path}")
    print(f"Checkpoint version: {checkpoint_version}")
    print(f"Engine version: {engine_version}")
    print(
        f"Results directory: {version_labels['version_path']}"
    )
    print(
        f"Search depths: {', '.join(map(str, depths))}"
    )

    # Verify checkpoint integrity and load it once.
    # No model weights are printed or uploaded.
    checkpoint_hash = sha256_file(checkpoint_path)
    model = net.load(checkpoint_path)

    if args.skip_lichess_rating:
        lichess_rating = {
            "available": False,
            "username": args.lichess_user,
            "reason": (
                "Lookup disabled by --skip-lichess-rating."
            ),
        }

    else:
        print(
            f"Checking public Lichess Blitz rating "
            f"for {args.lichess_user}..."
        )

        lichess_rating = fetch_public_lichess_rating(
            args.lichess_user
        )

    run_dir, version_labels = new_run_directory(
        checkpoint_version,
        engine_version,
    )

    run_id = run_dir.name

    metadata = {
        "run_id": run_id,
        "created_at_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "project_root": str(PROJECT_ROOT),
        "version_directory": version_labels["version_path"],
        "model_major": version_labels["model_major"],
        "engine_major": version_labels["engine_major"],
        "update_number": version_labels["update"],
        "engine_version": engine_version,
        "checkpoint_version": checkpoint_version,
        "git_commit": git_commit(),
        "python_version": sys.version,
        "python_chess_version": getattr(
            chess,
            "__version__",
            "unknown",
        ),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_hash,
        "engine_py_sha256": (
            sha256_file(PROJECT_ROOT / "engine.py")
            if (PROJECT_ROOT / "engine.py").is_file()
            else None
        ),
        "puzzle_pack_path": str(PUZZLE_FILE),
        "puzzle_pack_sha256": sha256_file(PUZZLE_FILE),
        "puzzles_loaded": len(puzzle_records),
        "depths": depths,
        "lichess_public_rating": lichess_rating,
        "model_data_policy": (
            "Checkpoint is loaded locally. "
            "No weights or credentials are uploaded."
        ),
    }

    metadata_path = run_dir / "run_metadata.json"

    metadata_path.write_text(
        json.dumps(
            metadata,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    depth_results: dict[int, dict[str, Any]] = {}

    for depth in depths:
        depth_dir = run_dir / f"depth-{depth}"
        depth_dir.mkdir(parents=True, exist_ok=True)

        depth_results[depth] = run_one_depth(
            puzzles=puzzle_records,
            model=model,
            depth=depth,
            output_dir=depth_dir,
            checkpoint_path=checkpoint_path,
            checkpoint_version=checkpoint_version,
            engine_version=engine_version,
        )

    comparisons = build_comparisons(depth_results)

    combined = {
        "run_metadata": metadata,
        "engine_version": engine_version,
        "checkpoint_version": checkpoint_version,
        "puzzle_count": len(puzzle_records),
        "depth_results": {
            str(depth): result["summary"]
            for depth, result in sorted(
                depth_results.items()
            )
        },
        "depth_comparisons": comparisons,
        "player_rating_interpretation": {
            "public_lichess_blitz_rating": lichess_rating,
            "puzzle_derived_elo_estimate": None,
            "reason": (
                "Puzzle first-move agreement is not calibrated to player Elo. "
                "Use the public Lichess Glicko-2 Blitz rating as the empirical "
                "online strength reference when available."
            ),
        },
    }

    combined_path = run_dir / "combined_summary.json"

    combined_path.write_text(
        json.dumps(
            combined,
            indent=2,
            ensure_ascii=False,
        ) + "\n",
        encoding="utf-8",
    )

    report_path = run_dir / "benchmark_report.md"

    write_markdown_report(
        path=report_path,
        run_id=run_id,
        engine_version=engine_version,
        version_path=version_labels["version_path"],
        checkpoint_path=checkpoint_path,
        checkpoint_version=checkpoint_version,
        checkpoint_hash=checkpoint_hash,
        lichess_rating=lichess_rating,
        depth_results=depth_results,
        comparisons=comparisons,
        puzzle_count=len(puzzle_records),
    )

    print("\n=== LK0 benchmark suite complete ===")
    print(f"Engine version: {engine_version}")
    print(f"Checkpoint version: {checkpoint_version}")
    print(f"Run folder: {run_dir}")
    print(f"Combined summary: {combined_path}")
    print(f"Markdown report: {report_path}")

    for depth, result in sorted(depth_results.items()):
        summary = result["summary"]

        rate = summary["reference_first_move_match_rate"]

        rate_text = (
            f"{rate:.1%}"
            if rate is not None
            else "n/a"
        )

        mean_ms = summary["mean_time_ms"]

        mean_text = (
            f"{mean_ms:.1f} ms"
            if mean_ms is not None
            else "n/a"
        )

        print(
            f"Depth {depth}: "
            f"{summary['reference_first_move_matches']}/"
            f"{summary['puzzles_evaluated']} "
            f"({rate_text}), "
            f"mean {mean_text}, "
            f"errors {summary['puzzle_errors']}"
        )

    if lichess_rating.get("available"):
        print(
            f"Current Lichess Blitz rating: "
            f"{lichess_rating['rating']} "
            "(Glicko-2; not a puzzle-derived Elo estimate)."
        )

    else:
        print(
            "Current Lichess rating unavailable. "
            "No puzzle-derived Elo estimate was fabricated."
        )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())

    except KeyboardInterrupt:
        print(
            "\nBenchmark interrupted. "
            "Completed depth folders are retained."
        )
        raise SystemExit(130)