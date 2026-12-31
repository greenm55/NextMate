import math
from pathlib import Path

import chess
import numpy as np


FILE = Path(__file__).parent / "net.npz"
HIDDEN = 32
LIMIT = 3.0  # The most the net can add or subtract, in pawns


def inputs(board):
    """Convert the board into active piece-square input indexes."""
    return [
        (0 if p.color else 384) + (p.piece_type - 1) * 64 + square
        for square, p in board.piece_map().items()
    ]


def win_chance(pawns):
    """Calculate White's estimated winning chance, from 0 to 1."""
    return 1 / (1 + math.exp(-max(-30, min(30, pawns / 2))))


class Net:
    def __init__(self):
        self.w1 = np.random.normal(0, 0.1, (768, HIDDEN))
        self.b1 = np.zeros(HIDDEN)
        self.w2 = np.zeros(HIDDEN)

    def forward(self, on):
        # Evaluate both colors symmetrically.
        flipped = [(i + 384) % 768 ^ 56 for i in on]

        mine = np.maximum(0, self.w1[on].sum(axis=0) + self.b1)
        theirs = np.maximum(0, self.w1[flipped].sum(axis=0) + self.b1)

        raw = float((mine - theirs) @ self.w2) / 2
        return flipped, mine, theirs, LIMIT * math.tanh(raw / LIMIT)

    def value(self, board):
        return self.forward(inputs(board))[3]

    def learn(self, board, base, target, rate=0.01):
        """Perform one step of backpropagation."""
        on = inputs(board)
        flipped, mine, theirs, out = self.forward(on)

        error = target - win_chance(base + out)
        step = rate * error * (1 - (out / LIMIT) ** 2) / 2

        back_mine = step * self.w2 * (mine > 0)
        back_theirs = step * self.w2 * (theirs > 0)

        self.w2 += step * (mine - theirs)
        self.w1[on] += back_mine
        self.w1[flipped] -= back_theirs
        self.b1 += back_mine - back_theirs

    def save(self):
        """Save the current network to net.npz."""
        temp = FILE.with_name("net_temp.npz")

        np.savez(
            temp,
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
        )

        temp.replace(FILE)


def load(path=None):
    """
    Load a NexMate network checkpoint.

    Defaults to net.npz.
    An optional path allows loading a versioned checkpoint.
    """
    source = Path(path) if path is not None else FILE

    if not source.is_file():
        raise FileNotFoundError(
            f"NexMate model checkpoint not found: {source}"
        )

    model = Net()

    try:
        with np.load(source, allow_pickle=False) as data:
            required = {"w1", "b1", "w2"}

            if not required.issubset(data.files):
                missing = ", ".join(
                    sorted(required - set(data.files))
                )
                raise ValueError(
                    f"Checkpoint is missing arrays: {missing}"
                )

            w1 = np.asarray(data["w1"], dtype=np.float64)
            b1 = np.asarray(data["b1"], dtype=np.float64)
            w2 = np.asarray(data["w2"], dtype=np.float64)

    except (OSError, ValueError, KeyError) as exc:
        raise ValueError(
            f"Invalid NexMate checkpoint {source}: {exc}"
        ) from exc

    expected = {
        "w1": (768, HIDDEN),
        "b1": (HIDDEN,),
        "w2": (HIDDEN,),
    }

    actual = {
        "w1": w1.shape,
        "b1": b1.shape,
        "w2": w2.shape,
    }

    if actual != expected:
        raise ValueError(
            f"Invalid checkpoint dimensions: "
            f"expected {expected}, got {actual}"
        )

    if not all(
        np.isfinite(array).all()
        for array in (w1, b1, w2)
    ):
        raise ValueError(
            "Checkpoint contains NaN or infinite values."
        )

    model.w1 = w1
    model.b1 = b1
    model.w2 = w2

    return model