import math
import random
import chess

POINTS = [1, 3, 3, 5, 8]  # pawn, knight, bishop, rook, queen
MATE = 1000
DEPTH = 4  # half-moves to look ahead; 4 is stronger but much slower


def side_score(board, color):  # positional score for one side, in pawns
    pawns = board.pieces(chess.PAWN, color)
    enemy = board.pieces(chess.PAWN, not color)
    files = [chess.square_file(s) for s in pawns]
    total = 0.0

    for square in pawns:
        f, r = chess.square_file(square), chess.square_rank(square)
        step = r if color else 7 - r  # 1 = starting rank
        total += 0.08 * max(0, step - 2)  # space
        if f - 1 not in files and f + 1 not in files:
            total -= 0.15  # isolated
        if files.count(f) > 1:
            total -= 0.1  # doubled
        if not any(abs(chess.square_file(e) - f) <= 1
                   and (chess.square_rank(e) > r if color else chess.square_rank(e) < r)
                   for e in enemy):
            total += 0.1 * step  # passed

    for piece in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        for square in board.pieces(piece, color):
            if piece != chess.QUEEN:  # so the queen doesn't wander out early
                reach = board.attacks_mask(square) & ~board.occupied_co[color]
                total += 0.03 * chess.popcount(reach)
            if piece == chess.BISHOP:  # own pawns on its color get in the way
                mask = (chess.BB_LIGHT_SQUARES if chess.BB_SQUARES[square]
                        & chess.BB_LIGHT_SQUARES else chess.BB_DARK_SQUARES)
                total -= 0.07 * chess.popcount(int(pawns) & mask)

    if len(board.pieces(chess.BISHOP, color)) == 2:
        total += 0.3
    king = board.king(color)
    if board.pieces(chess.QUEEN, not color):  # keep the king sheltered
        shield = chess.BB_KING_ATTACKS[king] & int(pawns)
        total += 0.1 * chess.popcount(shield)
        if chess.square_rank(king) != (0 if color else 7):
            total -= 0.4
    return total


def positional(board):  # higher is better for White
    return side_score(board, chess.WHITE) - side_score(board, chess.BLACK)


def handmade(board):  # material plus position, in pawns
    material = sum(v * (len(board.pieces(p, chess.WHITE)) - len(board.pieces(p, chess.BLACK)))
                   for p, v in enumerate(POINTS, start=chess.PAWN))
    return material + positional(board)


def evaluate(board, net):  # the net adjusts the handmade score
    return handmade(board) + net.value(board)


def ordered(board, moves):  # captures of big pieces first, so pruning works better
    return sorted(moves, key=lambda m: board.piece_type_at(m.to_square) or 0,
                  reverse=True)


def quiesce(board, alpha, beta, net):  # finish captures before judging
    score = evaluate(board, net) * (1 if board.turn else -1)
    if score >= beta:
        return score
    alpha = max(alpha, score)
    for move in ordered(board, board.generate_legal_captures()):
        board.push(move)
        score = -quiesce(board, -beta, -alpha, net)
        board.pop()
        if score >= beta:
            return score
        alpha = max(alpha, score)
    return alpha


def search(board, depth, alpha, beta, net):  # minimax with alpha-beta pruning
    if board.is_checkmate():
        return -MATE - depth  # prefer faster mates
    if (board.is_stalemate() or board.is_insufficient_material()
            or board.is_repetition(3) or board.is_fifty_moves()):
        return 0
    if depth == 0:
        return quiesce(board, alpha, beta, net)
    for move in ordered(board, board.legal_moves):
        board.push(move)
        score = -search(board, depth - 1, -beta, -alpha, net)
        board.pop()
        if score >= beta:
            return score
        alpha = max(alpha, score)
    return alpha


def choose_move(board, net, depth=DEPTH):
    moves = list(board.legal_moves)
    random.shuffle(moves)  # so ties are random
    best, best_score = None, -math.inf
    for move in ordered(board, moves):
        board.push(move)
        score = -search(board, depth - 1, -math.inf, -best_score, net)
        board.pop()
        if score > best_score:
            best, best_score = move, score
    return best