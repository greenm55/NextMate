import multiprocessing
import time
import tkinter as tk
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import chess
import board_view
from board_view import SIZE
import engine
import net
import score
import train


class App:
    def __init__(self, root, queue):
        self.root, self.queue = root, queue
        self.pool = ThreadPoolExecutor(max_workers=1)  # keeps buttons responsive
        self.net = net.load()
        self.trained = 0
        self.evaluator = ProcessPoolExecutor(max_workers=1)  # works out the bar
        self.eval_job, self.eval_fen = None, None
        self.delay = 0.5
        self.human = True

        top = tk.Frame(root)
        top.pack()
        self.bar = tk.Canvas(top, width=44, height=8 * SIZE, highlightthickness=0)
        self.bar.pack(side="left")
        self.canvas = tk.Canvas(top, width=8 * SIZE, height=8 * SIZE, highlightthickness=0)
        self.canvas.pack(side="left")
        self.canvas.bind("<Button-1>", self.click)

        buttons = tk.Frame(root)
        buttons.pack()
        for text, command in [
                ("Play", lambda: self.new_game(True)),
                ("Watch", lambda: self.new_game(False)),
                ("◀ Back", self.back),
                ("Pause", self.toggle_pause),
                ("Forward ▶", self.forward),
                ("Slower", lambda: self.set_speed(2)),
                ("Faster", lambda: self.set_speed(0.5)),
                ("Skip game", lambda: self.new_game(self.human))]:
            button = tk.Button(buttons, text=text, command=command)
            button.pack(side="left")
            if text == "Pause":
                self.pause_button = button

        self.status = tk.Label(root)
        self.status.pack()
        self.new_game(True)
        self.tick()

    def new_game(self, human):
        self.human = human
        self.board = chess.Board()
        self.redo = []
        self.selected = None
        self.pending = None
        self.next_time = 0
        self.set_paused(False)
        self.draw()

    def set_paused(self, paused):
        self.paused = paused
        self.pause_button.config(text="Resume" if paused else "Pause")

    def toggle_pause(self):
        self.pending = None
        self.set_paused(not self.paused)
        self.draw()

    def set_speed(self, factor):
        self.delay = max(0.06, min(4, self.delay * factor))
        self.next_time = time.time() + self.delay
        self.draw()

    def back(self):
        self.pending, self.selected = None, None
        self.set_paused(True)
        if self.board.move_stack:
            self.redo.append(self.board.pop())
        self.draw()

    def forward(self):
        self.set_paused(True)
        self.selected = None
        if self.redo:
            self.board.push(self.redo.pop())
        elif self.engine_turn() and not self.pending:
            self.think()
        self.draw()

    def engine_turn(self):
        over = self.board.is_game_over(claim_draw=True)
        return not over and not (self.human and self.board.turn == chess.WHITE)

    def think(self):
        self.pending = self.pool.submit(
            engine.choose_move, self.board.copy(), self.net)

    def click(self, event):
        if not self.human or self.board.turn != chess.WHITE:
            return
        square = chess.square(event.x // SIZE, 7 - event.y // SIZE)
        piece = self.board.piece_at(square)
        if piece and piece.color == chess.WHITE:
            self.selected = square
        elif self.selected is not None:
            try:
                self.board.push(self.board.find_move(self.selected, square))  # promotes to queen
                self.redo.clear()
                self.set_paused(False)
                self.next_time = time.time() + 0.2
            except ValueError:
                pass  # illegal move
            self.selected = None
        self.draw()

    def tick(self):
        while not self.queue.empty():
            self.trained, self.net = self.queue.get()
            self.show_status()

        self.update_bar()
        now = time.time()
        if self.pending:
            if self.pending.done():
                self.board.push(self.pending.result())
                self.pending = None
                self.next_time = now + self.delay
                self.draw()
        elif not self.paused and now >= self.next_time:
            over = self.board.is_game_over(claim_draw=True)
            if self.redo and (not self.human or self.engine_turn()):
                self.board.push(self.redo.pop())
                self.next_time = now + self.delay
                self.draw()
            elif self.engine_turn():
                self.think()
            elif over and not self.human:
                self.new_game(False)  # watch mode starts the next game
        self.root.after(50, self.tick)

    def draw(self):
        board_view.draw(self.canvas, self.board, self.selected)
        self.show_status()

    def update_bar(self):
        if self.eval_job and self.eval_job.done():
            if self.eval_fen == self.board.fen():
                self.show_bar(*self.eval_job.result())
            else:
                self.eval_fen = None  # the board changed, so work it out again
            self.eval_job = None
        if not self.eval_job and self.eval_fen != self.board.fen():
            self.eval_fen = self.board.fen()
            self.eval_job = self.evaluator.submit(score.analyse, self.board.copy(), self.net)

    def show_bar(self, label, share):
        height = 8 * SIZE
        split = height * (1 - share)
        self.bar.delete("all")
        self.bar.create_rectangle(0, 0, 44, split, fill="#333333", width=0)
        self.bar.create_rectangle(0, split, 44, height, fill="#f5f5f5", width=0)
        y, color = (height - 12, "black") if share >= 0.5 else (12, "white")
        self.bar.create_text(22, y, text=label, fill=color, font=("Arial", 11, "bold"))

    def show_status(self):
        if self.board.is_game_over(claim_draw=True):
            state = "Game over: " + self.board.result(claim_draw=True)
        else:
            state = "White to move" if self.board.turn else "Black to move"
        mode = "You vs engine" if self.human else "Engine vs engine"
        self.status.config(text=f"{mode} | {state} | delay {self.delay:.2f}s | "
                                f"trained {self.trained} games")


def main():
    queue = multiprocessing.Queue()
    trainer = multiprocessing.Process(target=train.train, args=(queue,), daemon=True)
    trainer.start()  # separate process, so training doesn't freeze the window

    root = tk.Tk()
    root.title("Chess")
    App(root, queue)
    root.after(200, lambda: root.geometry(
        f"{root.winfo_width() + 1}x{root.winfo_height()}"))  # Tk 9.0 blank-window workaround
    root.mainloop()


if __name__ == "__main__":
    main()