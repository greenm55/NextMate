#!/usr/bin/env python3
"""
Run LK0 against a generated Lichess puzzle pack.

This is a local-only benchmark. It loads the selected checkpoint on this
machine and does not contact Lichess or transmit model data.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import chess

import engine
import net


def read_puzzles(path: Path) -> list[dict[str, Any]]:
    puzzles: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(
                    f"Invalid JSON on line {line_number} of {path}: {exc}"
                ) from exc
            puzzles.append(record)
    return puzzles


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark LK0's first move against real Lichess puzzle mainlines."
    )
    parser.add_argument(
        "--puzzles",
        type=Path,
        default=Path("data/lk0_puzzle_benchmark.jsonl"),
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=None,
        help="Optional private .npz checkpoint path. Defaults to net.py's normal checkpoint.",
    )
    parser.add_argument(
        "--depth",
        type=int,
        default=3,
        help="Search depth in plies (default: 3, matching the recent Lichess log setting).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional maximum number of puzzles for a quick smoke test.",
    )
    parser.add_argument(
        "--results",
        type=Path,
        default=Path("data/lk0_puzzle_benchmark_results.csv"),
    )
    args = parser.parse_args()

    if args.depth < 1:
        parser.error("--depth must be at least 1.")
    if not args.puzzles.is_file():
        parser.error(f"Puzzle file not found: {args.puzzles}")

    puzzles = read_puzzles(args.puzzles)
    if args.limit is not None:
        puzzles = puzzles[: max(0, args.limit)]
    if not puzzles:
        parser.error("No puzzles found in the selected file.")

    model = net.load(args.model) if args.model else net.load()

    results: list[dict[str, Any]] = []
    category_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"total": 0, "matches": 0, "times": []}
    )
    band_stats: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "matches": 0}
    )
    total_matches = 0
    elapsed_all: list[float] = []

    print(f"Running {len(puzzles):,} puzzles at depth {args.depth}.")
    print("Score means exact match with the Lichess reference first move, not exhaustive proof of correctness.")

    for index, puzzle in enumerate(puzzles, start=1):
        board = chess.Board(puzzle["position_fen"])
        expected = chess.Move.from_uci(puzzle["expected_first_move_uci"])

        if expected not in board.legal_moves:
            raise RuntimeError(
                f"Stored expected move is illegal for puzzle {puzzle['puzzle_id']}."
            )

        before_fen = board.fen()
        start = time.perf_counter()
        chosen = engine.choose_move(board, model, depth=args.depth)
        elapsed = time.perf_counter() - start

        if board.fen() != before_fen:
            raise RuntimeError(
                f"Engine modified the input board for puzzle {puzzle['puzzle_id']}."
            )

        chosen_uci = chosen.uci() if chosen is not None else ""
        is_match = chosen == expected
        total_matches += int(is_match)
        elapsed_all.append(elapsed)

        band = puzzle["rating_band"]
        band_stats[band]["total"] += 1
        band_stats[band]["matches"] += int(is_match)

        categories = puzzle.get("benchmark_categories", [])
        for category in categories:
            stats = category_stats[category]
            stats["total"] += 1
            stats["matches"] += int(is_match)
            stats["times"].append(elapsed)

        results.append({
            "puzzle_id": puzzle["puzzle_id"],
            "rating": puzzle["rating"],
            "rating_band": band,
            "categories": " ".join(categories),
            "engine_move_uci": chosen_uci,
            "reference_move_uci": expected.uci(),
            "reference_mainline_match": is_match,
            "time_ms": round(elapsed * 1000, 3),
            "popularity": puzzle.get("popularity"),
            "nb_plays": puzzle.get("nb_plays"),
            "lichess_puzzle_url": puzzle.get("lichess_puzzle_url"),
        })

        if index % 25 == 0 or index == len(puzzles):
            print(
                f"{index:>4}/{len(puzzles)} | "
                f"matches {total_matches}/{index} | "
                f"latest {puzzle['puzzle_id']} ({puzzle['rating']})"
            )

    args.results.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(results[0].keys())
    with args.results.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    summary = {
        "benchmark_file": str(args.puzzles),
        "model_path": str(args.model) if args.model else "net.py default checkpoint",
        "depth_plies": args.depth,
        "puzzles_run": len(results),
        "reference_first_move_matches": total_matches,
        "reference_first_move_match_rate": (
            total_matches / len(results) if results else 0.0
        ),
        "mean_time_ms": statistics.mean(elapsed_all) * 1000 if elapsed_all else 0.0,
        "median_time_ms": statistics.median(elapsed_all) * 1000 if elapsed_all else 0.0,
        "categories": {},
        "rating_bands": {},
        "scoring_warning": (
            "This is a reference-mainline first-move match rate. Lichess puzzle "
            "records do not necessarily enumerate every valid alternative move. "
            "A mismatch is not conclusive proof that the engine move is wrong."
        ),
    }

    for category, stats in sorted(category_stats.items()):
        total = stats["total"]
        summary["categories"][category] = {
            "total": total,
            "matches": stats["matches"],
            "match_rate": stats["matches"] / total if total else 0.0,
            "mean_time_ms": (
                statistics.mean(stats["times"]) * 1000
                if stats["times"] else 0.0
            ),
        }

    for band, stats in sorted(band_stats.items()):
        total = stats["total"]
        summary["rating_bands"][band] = {
            "total": total,
            "matches": stats["matches"],
            "match_rate": stats["matches"] / total if total else 0.0,
        }

    summary_path = args.results.with_name(
        args.results.stem + "_summary.json"
    )
    summary_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print("\nBenchmark complete.")
    print(
        f"Reference first-move matches: {total_matches}/{len(results)} "
        f"({summary['reference_first_move_match_rate']:.1%})"
    )
    print(
        f"Mean move time: {summary['mean_time_ms']:.1f} ms | "
        f"Median: {summary['median_time_ms']:.1f} ms"
    )
    print(f"Results: {args.results}")
    print(f"Summary: {summary_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
