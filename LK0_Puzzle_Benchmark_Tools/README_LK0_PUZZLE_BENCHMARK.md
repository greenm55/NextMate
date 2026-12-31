# LK0 Puzzle Benchmark

This package builds and runs a reproducible tactical benchmark using **real Lichess puzzles**. It does not generate, invent, or relabel chess positions.

## Source and license

- Source: [Lichess Open Database — Puzzles](https://database.lichess.org/#puzzles)
- Direct dump: `https://database.lichess.org/lichess_db_puzzle.csv.zst`
- License: CC0
- Dataset page checked: December 31, 2026; the official page reported 6,217,718 puzzles and a dump last updated December 24, 2026.
- Rating range used: **399–3320 inclusive**.
- Rating bands: **100 points**: 399–499, 500–599, ... 3200–3299, 3300–3320.
- Target: **3 puzzles per category per rating band**. If the actual source has fewer than three valid puzzles in a cell, the builder records the shortage. It never fills a gap with an invented puzzle.

Lichess puzzle rating is a puzzle-difficulty rating. It is **not the same thing as a player's Elo rating**.

## Included categories

1. **Forced mate** — `mateIn1` through `mateIn5`; exact mate length remains in the themes.
2. **Tactical motifs** — forks, pins, skewers, discovered attacks, sacrifices, deflections, and other tagged tactical ideas.
3. **Checkmate patterns** — named themes such as back-rank, smothered, Arabian, Anastasia, and Boden mates.
4. **Endgame positions** — puzzles carrying Lichess's `endgame` tag and any endgame subtype. These are endgame puzzles, not necessarily formal composed studies.
5. **Defensive puzzles** — `defensiveMove` and `equality` themes.

A puzzle can belong to more than one category. The JSONL file stores each selected puzzle once and lists all benchmark categories for which it was selected.

## Setup in NextMate

Copy these files into your `NextMate/` project root:

- `build_lk0_puzzle_benchmark.py`
- `run_lk0_puzzle_benchmark.py`

Install the one extra dependency:

```bash
python3 -m pip install zstandard
```

`python-chess`, `requests`, and NumPy are already part of the project's existing dependencies.

## Build the puzzle pack

From the `NextMate/` project root:

```bash
python3 build_lk0_puzzle_benchmark.py
```

The builder downloads the official puzzle dump into:

```text
data/lichess_db_puzzle.csv.zst
```

It then streams the compressed CSV rather than loading all 6.2 million puzzles into memory.

Generated files:

```text
data/lk0_puzzle_benchmark.jsonl
data/lk0_puzzle_benchmark_summary.json
```

To use an already downloaded, uncompressed CSV:

```bash
python3 build_lk0_puzzle_benchmark.py --source data/lichess_db_puzzle.csv
```

To request two puzzles per category/rating band instead of three:

```bash
python3 build_lk0_puzzle_benchmark.py --per-cell 2
```

To refresh the official source dump:

```bash
python3 build_lk0_puzzle_benchmark.py --refresh
```

## Run LK0 against the benchmark

The runner uses the local `net.py` checkpoint and the local `engine.py`. It does not contact Lichess, use API credentials, export weights, or modify the checkpoint.

Run at depth 3 (the default):

```bash
python3 run_lk0_puzzle_benchmark.py
```

Run a quick 10-puzzle smoke test:

```bash
python3 run_lk0_puzzle_benchmark.py --limit 10
```

Choose another depth:

```bash
python3 run_lk0_puzzle_benchmark.py --depth 4
```

Use a specific local checkpoint without sharing it:

```bash
python3 run_lk0_puzzle_benchmark.py --model models/nexmate-0.1.0.npz --depth 3
```

Generated result files:

```text
data/lk0_puzzle_benchmark_results.csv
data/lk0_puzzle_benchmark_results_summary.json
```

## Important Lichess move-order detail

The Lichess CSV's `FEN` is the position **before the opponent's last move**. The first token in `Moves` is that opponent setup move. The puzzle-solving side must move after it. The builder therefore:

1. Loads the source FEN.
2. Applies the first UCI move as the setup move.
3. Stores the resulting position as `position_fen`.
4. Validates and stores all remaining UCI moves as the solution line.
5. Uses the first remaining move as the reference first move.

This matters: feeding the original FEN directly to LK0 would ask it to move for the wrong side in the puzzle.

## Scoring interpretation

The runner reports whether LK0's chosen first move exactly matches the first move in Lichess's stored reference mainline. Lichess does not necessarily enumerate every valid alternative solution. Therefore:

- A match is a reference-mainline match.
- A mismatch is **not automatically a proven blunder**; the engine may have found another valid move.
- Use the results to identify candidate positions for deeper analysis, not as a perfect solved/unsolved label.

The report includes results by category and rating band, plus move time. Keep the search depth, model checkpoint, and engine revision fixed when comparing versions.

## Source documentation

- [Lichess Open Database](https://database.lichess.org/)
- [Lichess puzzle themes](https://lichess.org/training/themes)
- [Hugging Face mirror of the Lichess puzzle data](https://huggingface.co/datasets/Lichess/chess-puzzles)
- [Lichess puzzle theme definitions in the source code](https://github.com/lichess-org/lila/blob/master/modules/puzzle/src/main/PuzzleTheme.scala)
