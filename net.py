import math
from pathlib import Path
import chess
import numpy as np

FILE = Path(__file__).parent / "net.npz"
HIDDEN = 32
LIMIT = 3.0  # the most the net can add or subtract, in pawns


def inputs(board):  # which of the 768 (color, piece, square) inputs are on
    return [(0 if p.color else 384) + (p.piece_type - 1) * 64 + square
            for square, p in board.piece_map().items()]


def win_chance(pawns):  # White's chance, 0 to 1
    return 1 / (1 + math.exp(-max(-30, min(30, pawns / 2))))


class Net:
    def __init__(self):
        self.w1 = np.random.normal(0, 0.1, (768, HIDDEN))  # inputs -> hidden
        self.b1 = np.zeros(HIDDEN)
        self.w2 = np.zeros(HIDDEN)  # hidden -> output, so it starts by adding 0

    def forward(self, on):
        # look from both colors and subtract, so the net can't favor White or Black
        flipped = [(i + 384) % 768 ^ 56 for i in on]
        mine = np.maximum(0, self.w1[on].sum(axis=0) + self.b1)  # ReLU
        theirs = np.maximum(0, self.w1[flipped].sum(axis=0) + self.b1)
        raw = float((mine - theirs) @ self.w2) / 2
        return flipped, mine, theirs, LIMIT * math.tanh(raw / LIMIT)

    def value(self, board):
        return self.forward(inputs(board))[3]

    def learn(self, board, base, target, rate=0.01):  # one step of backpropagation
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
        temp = FILE.with_name("net_temp.npz")
        np.savez(temp, w1=self.w1, b1=self.b1, w2=self.w2)
        temp.replace(FILE)  # never leaves a half-written file


def load():
    net = Net()
    if FILE.exists():
        with np.load(FILE) as data:
            net.w1, net.b1, net.w2 = data["w1"], data["b1"], data["w2"]
    return net