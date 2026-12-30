import chess

SIZE = 72
LIGHT, DARK = "#eeeed2", "#769656"


def draw(canvas, board, selected=None):
    canvas.delete("all")
    last = board.peek() if board.move_stack else None
    targets = {m.to_square for m in board.legal_moves if m.from_square == selected}

    for square in chess.SQUARES:
        col = chess.square_file(square)
        rank = chess.square_rank(square)
        x, y = col * SIZE, (7 - rank) * SIZE
        cx, cy = x + SIZE / 2, y + SIZE / 2
        light = (col + rank) % 2 == 1

        color = LIGHT if light else DARK
        if square == selected or (last and square in (last.from_square, last.to_square)):
            color = "#f5f682" if light else "#b9ca43"
        canvas.create_rectangle(x, y, x + SIZE, y + SIZE, fill=color, width=0)

        label = DARK if light else LIGHT
        if col == 0:
            canvas.create_text(x + 8, y + 10, text=str(rank + 1), fill=label,
                               font=("Arial", 12, "bold"))
        if rank == 0:
            canvas.create_text(x + SIZE - 8, y + SIZE - 10, text="abcdefgh"[col],
                               fill=label, font=("Arial", 12, "bold"))

        piece = board.piece_at(square)
        if piece:
            symbol = chess.UNICODE_PIECE_SYMBOLS[piece.symbol().lower()]
            font = ("Arial", 48)
            fill, edge = ("white", "black") if piece.color else ("#222222", "#dddddd")
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):  # outline
                canvas.create_text(cx + dx, cy + dy, text=symbol, font=font, fill=edge)
            canvas.create_text(cx, cy, text=symbol, font=font, fill=fill)

        if square in targets:
            canvas.create_oval(cx - 9, cy - 9, cx + 9, cy + 9, fill="#555555", width=0)