import math
import chess
import engine

DEPTH = 3
CHECK_MATES = 4  # longest mate to look for using only checks


def mates(board, n):  # can the side to move force mate in n moves by checking?
    for move in list(board.legal_moves):
        if not board.gives_check(move):
            continue
        board.push(move)
        found = board.is_checkmate() or (n > 1 and mated(board, n - 1))
        board.pop()
        if found:
            return True
    return False


def mated(board, n):  # does every reply still allow mate in n?
    replies = list(board.legal_moves)
    for move in replies:
        board.push(move)
        lost = mates(board, n)
        board.pop()
        if not lost:
            return False
    return bool(replies)


def mate_text(moves):  # positive means White is winning
    text = f"M{abs(moves)}"
    return (text, 1) if moves > 0 else ("-" + text, 0)


def analyse(board, net):  # returns (label, White's share of the bar)
    if board.is_checkmate():
        return ("0-1", 0) if board.turn else ("1-0", 1)
    if board.is_game_over(claim_draw=True):
        return "0.0", 0.5
    side = 1 if board.turn else -1
    for n in range(1, CHECK_MATES + 1):
        if mates(board, n):
            return mate_text(side * n)
        if mated(board, n):
            return mate_text(-side * n)

    score = engine.search(board, DEPTH, -2 * engine.MATE, 2 * engine.MATE, net)
    if abs(score) >= engine.MATE:  # a mate that includes a quiet move
        moves = (DEPTH - (abs(score) - engine.MATE) + 1) // 2
        return mate_text(side * moves if score > 0 else -side * moves)

    points = round(side * score, 1)
    label = f"{points:+.1f}" if points else "0.0"
    return label, 1 / (1 + math.exp(-max(-30, min(30, points)) / 3))