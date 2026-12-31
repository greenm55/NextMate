# LK0 Automated Puzzle Benchmark

- Run: `run-31-12-2026`
- Engine label: `model-0/engine-v2/update-0`
- Checkpoint: `/Users/milo/CodeProjects_VS_and_AStudio/VS_code/LK0/NextMate/models/nexmate-0.2.0.npz`
- Checkpoint version: `0.2.0`
- Checkpoint SHA-256: `a14ecbfc138a02d86eea7ee6afb525763036ce90a79b3df09eb2e5fbbed7902c`
- Puzzle count: `10`

## Playing-strength estimate

Current public Lichess Blitz rating for [LK0Chess](https://lichess.org/@/LK0Chess): **1424**.

Lichess uses Glicko-2. This is the account's actual online rating, not an Elo estimate inferred from puzzle accuracy.
- Lichess rating deviation: 66
- Lichess Blitz games recorded: 41

**Puzzle-derived player Elo:** not calculated. A first-move match rate on Lichess puzzles cannot be converted reliably into player Elo without a calibrated reference population, time controls, and adjudication of alternative correct moves.

## Results by search depth

| Depth | Evaluated | Reference matches | Match rate | Mean ms | Median ms | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 10 | 8 | 80.0% | 56.1 | 55.2 | 0 |
| 4 | 10 | 10 | 100.0% | 304.5 | 245.6 | 0 |
| 5 | 10 | 9 | 90.0% | 924.0 | 882.5 | 0 |

## Depth comparison

| Depth | Puzzles compared | Moves changed vs baseline | Match gains | Match losses | Match-rate delta |
|---:|---:|---:|---:|---:|---:|
| 4 | 10 | 2 | 2 | 0 | +20.0% |
| 5 | 10 | 1 | 1 | 0 | +10.0% |

## Interpretation cautions

- Lichess puzzle ratings are puzzle-difficulty ratings, not player Elo.
- Categories overlap; a puzzle may count in multiple category totals.
- An exact reference first-move mismatch is not necessarily an incorrect move.
- Compare runs only when the puzzle pack, checkpoint, engine revision, and time settings are controlled.
