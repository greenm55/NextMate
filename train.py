import random
import chess
import engine
import net


def pick_move(board, model):  # looks 1 move ahead, so games are fast
    moves = list(board.legal_moves)
    if random.random() < 0.1:  # sometimes explore
        return random.choice(moves)
    random.shuffle(moves)
    sign = 1 if board.turn else -1

    def score(move):
        board.push(move)
        value = engine.MATE if board.is_checkmate() else sign * engine.evaluate(board, model)
        board.pop()
        return value

    return max(moves, key=score)


def play_one(model):  # play against itself; only a game with a winner teaches
    board = chess.Board()
    positions = []
    while not board.is_game_over() and board.ply() < 200:
        board.push(pick_move(board, model))
        if board.ply() > 8 and board.ply() % 4 == 0:
            positions.append(board.copy(stack=False))

    result = {"1-0": 1, "0-1": 0}.get(board.result())
    if result is None:
        return False  # draw or unfinished: no reward for anyone
    random.shuffle(positions)
    for position in positions:
        model.learn(position, engine.handmade(position), result)
    return True


def train(queue=None):
    model = net.load()
    game, decisive = 0, 0
    while True:
        decisive += play_one(model)
        game += 1
        if game % 10 == 0:
            model.save()
            if queue:
                queue.put((game, model))
            else:
                print(f"{game} games, {decisive} with a winner")


if __name__ == "__main__":
    train()