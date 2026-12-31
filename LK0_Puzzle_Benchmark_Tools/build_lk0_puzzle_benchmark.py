#!/usr/bin/env python3
"""
Build a reproducible LK0 tactical benchmark from the official Lichess puzzle dump.

The script downloads the official CC0 CSV.ZST dump if it is not already present,
streams it, selects up to N real puzzles for each 100-point rating band and
benchmark category, validates the complete UCI solution line with python-chess,
and writes JSONL plus a coverage report.

It does not generate or modify puzzles.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import heapq
import io
import json
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import requests

DATA_URL = "https://database.lichess.org/lichess_db_puzzle.csv.zst"
DATASET_PAGE = "https://database.lichess.org/"
RATING_MIN = 399
RATING_MAX = 3320
RATING_STEP = 100

CATEGORY_ORDER = [
    "forced_mate",
    "tactical_motifs",
    "checkmate_patterns",
    "endgame_positions",
    "defensive_puzzles",
]

CATEGORY_DESCRIPTIONS = {
    "forced_mate": (
        "Lichess puzzles tagged mateIn1 through mateIn5. The precise mate "
        "length remains in the original theme tags."
    ),
    "tactical_motifs": (
        "Lichess-tagged tactical motifs such as forks, pins, skewers, "
        "discovered attacks, sacrifices, deflections, and related themes."
    ),
    "checkmate_patterns": (
        "Named Lichess mating-pattern themes such as back-rank, smothered, "
        "Arabian, Anastasia, Boden, and other named mates."
    ),
    "endgame_positions": (
        "Puzzles tagged endgame by Lichess, including endgame subtypes. "
        "These are endgame puzzles, not necessarily composed endgame studies."
    ),
    "defensive_puzzles": (
        "Puzzles tagged defensiveMove or equality: find a defensive resource "
        "or preserve equality."
    ),
}

MATE_THEMES = {
    "mateIn1", "mateIn2", "mateIn3", "mateIn4", "mateIn5",
}

TACTICAL_THEMES = {
    "advancedPawn",
    "attraction",
    "capturingDefender",
    "clearance",
    "deflection",
    "discoveredAttack",
    "discoveredCheck",
    "doubleCheck",
    "exposedKing",
    "fork",
    "hangingPiece",
    "interference",
    "intermezzo",
    "kingsideAttack",
    "pin",
    "promotion",
    "quietMove",
    "sacrifice",
    "skewer",
    "trappedPiece",
    "underPromotion",
    "xRayAttack",
    "zugzwang",
}

MATE_PATTERN_THEMES = {
    "anastasiaMate",
    "arabianMate",
    "backRankMate",
    "balestraMate",
    "blindSwineMate",
    "bodenMate",
    "cornerMate",
    "doubleBishopMate",
    "dovetailMate",
    "epauletteMate",
    "hookMate",
    "killBoxMate",
    "morphysMate",
    "operaMate",
    "pillsburysMate",
    "smotheredMate",
    "swallowstailMate",
    "triangleMate",
    "vukovicMate",
}

DEFENSIVE_THEMES = {"defensiveMove", "equality"}


def rating_bands() -> list[tuple[int, int]]:
    """Return inclusive 100-point bands spanning 399 through 3320."""
    bands = [(399, 499)]
    low = 500
    while low <= RATING_MAX:
        bands.append((low, min(low + RATING_STEP - 1, RATING_MAX)))
        low += RATING_STEP
    return bands


BANDS = rating_bands()


def band_for(rating: int) -> tuple[int, int] | None:
    if rating < RATING_MIN or rating > RATING_MAX:
        return None
    if rating <= 499:
        return (399, 499)
    low = 500 + ((rating - 500) // RATING_STEP) * RATING_STEP
    return (low, min(low + RATING_STEP - 1, RATING_MAX))


def categories_for(themes: set[str]) -> list[str]:
    categories: list[str] = []

    if themes & MATE_THEMES:
        categories.append("forced_mate")
    if themes & TACTICAL_THEMES:
        categories.append("tactical_motifs")
    if themes & MATE_PATTERN_THEMES:
        categories.append("checkmate_patterns")
    if "endgame" in themes:
        categories.append("endgame_positions")
    if themes & DEFENSIVE_THEMES:
        categories.append("defensive_puzzles")

    return categories


def validate_and_build_record(row: dict[str, str]) -> dict[str, Any] | None:
    """Apply the setup move, then validate every move in the puzzle solution."""
    try:
        import chess
    except ImportError as exc:
        raise SystemExit(
            "Missing python-chess. Install the project's requirements first."
        ) from exc

    puzzle_id = row["PuzzleId"].strip()
    source_fen = row["FEN"].strip()
    raw_moves = row["Moves"].split()
    rating = int(row["Rating"])
    rating_deviation = int(row.get("RatingDeviation") or 999)
    popularity = int(row.get("Popularity") or 0)
    nb_plays = int(row.get("NbPlays") or 0)
    themes = sorted(set(row.get("Themes", "").split()))

    if not puzzle_id or len(raw_moves) < 2:
        return None

    try:
        board = chess.Board(source_fen)
        if not board.is_valid():
            return None

        setup_move = chess.Move.from_uci(raw_moves[0])
        if setup_move not in board.legal_moves:
            return None
        board.push(setup_move)
        puzzle_position_fen = board.fen()

        solution_moves: list[str] = []
        for uci in raw_moves[1:]:
            move = chess.Move.from_uci(uci)
            if move not in board.legal_moves:
                return None
            solution_moves.append(move.uci())
            board.push(move)

        if not solution_moves:
            return None

    except (ValueError, IndexError):
        return None

    bucket = band_for(rating)
    if bucket is None:
        return None

    return {
        "puzzle_id": puzzle_id,
        "rating": rating,
        "rating_deviation": rating_deviation,
        "popularity": popularity,
        "nb_plays": nb_plays,
        "rating_band": f"{bucket[0]}-{bucket[1]}",
        "rating_band_min": bucket[0],
        "rating_band_max": bucket[1],
        "themes": themes,
        "source_fen_before_setup": source_fen,
        "setup_move_uci": setup_move.uci(),
        "position_fen": puzzle_position_fen,
        "solution_moves_uci": solution_moves,
        "expected_first_move_uci": solution_moves[0],
        "source_game_url": row.get("GameUrl", "").strip(),
        "lichess_puzzle_url": f"https://lichess.org/training/{puzzle_id}",
        "benchmark_categories": [],
    }


def quality_key(record: dict[str, Any]) -> tuple[int, int, int, int]:
    """
    Deterministic quality preference:
    popularity first, then useful play count, then lower rating deviation.
    Hash breaks ties reproducibly without relying on input order.
    """
    stable = int(
        hashlib.sha256(record["puzzle_id"].encode("utf-8")).hexdigest()[:12],
        16,
    )
    return (
        int(record["popularity"]),
        min(int(record["nb_plays"]), 1_000_000),
        -int(record["rating_deviation"]),
        stable,
    )


def download_dataset(destination: Path, force: bool = False) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = destination.with_suffix(destination.suffix + ".meta.json")

    if destination.exists() and not force:
        if metadata_path.exists():
            try:
                return json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
        return {
            "source_url": DATA_URL,
            "local_existing_file": True,
            "downloaded_at_utc": None,
            "last_modified": None,
        }

    partial = destination.with_name(destination.name + ".part")
    print(f"Downloading the official Lichess puzzle dump:\n{DATA_URL}")
    print("The source is several hundred megabytes; the download is streamed to disk.")

    try:
        with requests.get(
            DATA_URL,
            stream=True,
            timeout=(30, 180),
            headers={"User-Agent": "LK0-Puzzle-Benchmark/1.0"},
        ) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", "0") or 0)
            downloaded = 0
            with partial.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    downloaded += len(chunk)
                    if total and downloaded % (25 * 1024 * 1024) < 1024 * 1024:
                        print(
                            f"Downloaded {downloaded / (1024 * 1024):.0f} "
                            f"/ {total / (1024 * 1024):.0f} MiB"
                        )
            os.replace(partial, destination)
            metadata = {
                "source_url": DATA_URL,
                "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
                "last_modified": response.headers.get("Last-Modified"),
                "etag": response.headers.get("ETag"),
                "content_length_bytes": total or downloaded,
            }
    except Exception:
        try:
            partial.unlink(missing_ok=True)
        except OSError:
            pass
        raise

    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )
    return metadata


def iter_csv_rows(source: Path) -> Iterator[dict[str, str]]:
    if source.suffix.lower() == ".csv":
        with source.open("r", encoding="utf-8", newline="") as handle:
            yield from csv.DictReader(handle)
        return

    if source.suffix.lower() != ".zst":
        raise SystemExit("Source must be a .csv or .csv.zst file.")

    try:
        import zstandard
    except ImportError as exc:
        raise SystemExit(
            "Missing zstandard. Install it with:\n"
            "  python3 -m pip install zstandard"
        ) from exc

    with source.open("rb") as compressed:
        decompressor = zstandard.ZstdDecompressor()
        with decompressor.stream_reader(compressed) as reader:
            text_stream = io.TextIOWrapper(
                reader,
                encoding="utf-8",
                newline="",
            )
            yield from csv.DictReader(text_stream)


def build_benchmark(
    source: Path,
    output: Path,
    per_cell: int,
    source_metadata: dict[str, Any],
) -> dict[str, Any]:
    if per_cell < 1:
        raise SystemExit("--per-cell must be at least 1.")

    heaps: dict[tuple[tuple[int, int], str], list[tuple[Any, str, dict[str, Any]]]] = {
        (band, category): []
        for band in BANDS
        for category in CATEGORY_ORDER
    }
    candidate_counts: dict[tuple[tuple[int, int], str], int] = defaultdict(int)

    total_rows = 0
    in_rating_range = 0
    valid_tagged_rows = 0

    print("Scanning the source file and selecting real puzzles...")
    for row in iter_csv_rows(source):
        total_rows += 1
        try:
            rating = int(row.get("Rating", "0"))
        except (TypeError, ValueError):
            continue

        bucket = band_for(rating)
        if bucket is None:
            continue
        in_rating_range += 1

        themes = set(row.get("Themes", "").split())
        matched_categories = categories_for(themes)
        if not matched_categories:
            continue

        record = validate_and_build_record(row)
        if record is None:
            continue
        valid_tagged_rows += 1

        key_quality = quality_key(record)
        puzzle_id = record["puzzle_id"]

        for category in matched_categories:
            key = (bucket, category)
            candidate_counts[key] += 1
            heap = heaps[key]
            item = (key_quality, puzzle_id, record)

            if len(heap) < per_cell:
                heapq.heappush(heap, item)
            elif key_quality > heap[0][0]:
                heapq.heapreplace(heap, item)

        if total_rows % 1_000_000 == 0:
            print(
                f"Scanned {total_rows:,} rows; "
                f"{in_rating_range:,} within {RATING_MIN}-{RATING_MAX}."
            )

    selected: dict[str, dict[str, Any]] = {}

    for (bucket, category), heap in heaps.items():
        for _quality, puzzle_id, source_record in heap:
            record = selected.setdefault(
                puzzle_id,
                dict(source_record),
            )
            if category not in record["benchmark_categories"]:
                record["benchmark_categories"].append(category)

    for record in selected.values():
        record["benchmark_categories"].sort(
            key=CATEGORY_ORDER.index
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    ordered_records = sorted(
        selected.values(),
        key=lambda item: (
            item["rating_band_min"],
            item["rating"],
            item["puzzle_id"],
        ),
    )

    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for record in ordered_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    coverage: dict[str, dict[str, Any]] = {}
    shortages: list[dict[str, Any]] = []

    for bucket in BANDS:
        bucket_label = f"{bucket[0]}-{bucket[1]}"
        coverage[bucket_label] = {}

        for category in CATEGORY_ORDER:
            key = (bucket, category)
            selected_count = len(heaps[key])
            candidate_count = candidate_counts[key]

            coverage[bucket_label][category] = {
                "selected": selected_count,
                "requested": per_cell,
                "valid_candidates_in_source": candidate_count,
            }

            if selected_count < per_cell:
                shortages.append({
                    "rating_band": bucket_label,
                    "category": category,
                    "selected": selected_count,
                    "requested": per_cell,
                    "valid_candidates_in_source": candidate_count,
                })

    summary = {
        "benchmark_name": "LK0 Lichess Puzzle Benchmark",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_url": DATA_URL,
        "source_page": DATASET_PAGE,
        "source_metadata": source_metadata,
        "license": "CC0-1.0",
        "rating_range_inclusive": [RATING_MIN, RATING_MAX],
        "rating_band_width": RATING_STEP,
        "rating_band_convention": (
            "399-499, then 500-599 through 3200-3299, "
            "and final partial band 3300-3320."
        ),
        "puzzles_requested_per_category_per_band": per_cell,
        "source_rows_scanned": total_rows,
        "source_rows_in_rating_range": in_rating_range,
        "valid_tagged_rows_in_rating_range": valid_tagged_rows,
        "unique_puzzles_selected": len(ordered_records),
        "category_descriptions": CATEGORY_DESCRIPTIONS,
        "coverage": coverage,
        "shortages": shortages,
        "important_rating_note": (
            "These are Lichess puzzle ratings, not player Elo ratings. "
            "Puzzle ratings describe the puzzle's estimated difficulty."
        ),
        "scoring_note": (
            "The solution line is the Lichess reference mainline. A first-move "
            "mismatch is a reference-line mismatch, not conclusive proof of an "
            "incorrect move: alternative winning moves may exist."
        ),
    }

    summary_path = output.with_name(
        output.stem + "_summary.json"
    )
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("\nBenchmark build complete.")
    print(f"Source rows scanned: {total_rows:,}")
    print(f"Unique puzzles selected: {len(ordered_records):,}")
    print(f"Target: {per_cell} puzzles x {len(BANDS)} bands x {len(CATEGORY_ORDER)} categories")
    print(f"Puzzle file: {output}")
    print(f"Coverage report: {summary_path}")

    if shortages:
        print(f"\nCoverage gaps: {len(shortages)} category/band cells have fewer than {per_cell} puzzles.")
        for item in shortages:
            print(
                f"  {item['rating_band']} {item['category']}: "
                f"{item['selected']}/{item['requested']} "
                f"(available {item['valid_candidates_in_source']})"
            )
        print("No substitute or fabricated puzzles were added.")
    else:
        print("All category/rating-band cells met the requested count.")

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build LK0's real-puzzle benchmark from Lichess's CC0 dump."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("data/lichess_db_puzzle.csv.zst"),
        help="Existing Lichess .csv.zst or uncompressed .csv file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/lk0_puzzle_benchmark.jsonl"),
        help="Output JSONL puzzle pack.",
    )
    parser.add_argument(
        "--per-cell",
        type=int,
        default=3,
        help="Target puzzles per category per rating band (default: 3).",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="Download the current source again, replacing the local dump.",
    )
    args = parser.parse_args()

    if not args.source.exists() or args.refresh:
        if args.source.suffix.lower() != ".zst":
            parser.error("Automatic download requires a .zst source path.")
        metadata = download_dataset(args.source, force=args.refresh)
    else:
        metadata_path = args.source.with_suffix(args.source.suffix + ".meta.json")
        if metadata_path.exists():
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                metadata = {"source_url": DATA_URL, "local_existing_file": True}
        else:
            metadata = {"source_url": DATA_URL, "local_existing_file": True}

    try:
        build_benchmark(
            source=args.source,
            output=args.output,
            per_cell=args.per_cell,
            source_metadata=metadata,
        )
    except KeyboardInterrupt:
        print("\nInterrupted. The source download, if completed, is retained.", file=sys.stderr)
        return 130
    except requests.RequestException as exc:
        print(f"Dataset download failed: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
