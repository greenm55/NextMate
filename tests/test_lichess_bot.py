import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch
import json
import os

import chess
import numpy as np

import net

import lichess_bot
from lichess_bot import NexMateLichessBot, board_from_uci_moves, challenge_rejection_reason, _parse_time_controls


class ChallengePolicyTests(unittest.TestCase):
    def setUp(self):
        self.challenge = {
            "id": "abc123",
            "rated": True,
            "variant": {"key": "standard"},
            "timeControl": {"type": "clock", "limit": 600, "increment": 0},
            "challenger": {"id": "opponent", "name": "Opponent"},
        }
        self.controls = {(600, 0)}

    def test_accepts_rated_standard_ten_zero(self):
        self.assertIsNone(challenge_rejection_reason(
            self.challenge, busy=False, time_controls=self.controls
        ))

    def test_rejects_casual(self):
        self.challenge["rated"] = False
        self.assertIsNotNone(challenge_rejection_reason(
            self.challenge, busy=False, time_controls=self.controls
        ))

    def test_accepts_casual_when_testing_mode_is_enabled(self):
        self.challenge["rated"] = False
        self.assertIsNone(challenge_rejection_reason(
            self.challenge, busy=False, time_controls=self.controls, rated_only=False
        ))

    def test_rejects_nonstandard_variant(self):
        self.challenge["variant"] = {"key": "chess960"}
        self.assertIsNotNone(challenge_rejection_reason(
            self.challenge, busy=False, time_controls=self.controls
        ))

    def test_rejects_wrong_time_control(self):
        self.challenge["timeControl"]["limit"] = 300
        self.assertIsNotNone(challenge_rejection_reason(
            self.challenge, busy=False, time_controls=self.controls
        ))

    def test_rejects_when_busy(self):
        self.assertEqual(
            challenge_rejection_reason(self.challenge, busy=True, time_controls=self.controls),
            "NexMate is already handling a game or accepted challenge",
        )

    def test_respects_allowlist(self):
        self.assertIsNotNone(challenge_rejection_reason(
            self.challenge,
            busy=False,
            time_controls=self.controls,
            allowed_challengers={"someone_else"},
        ))

    def test_parses_multiple_time_controls(self):
        self.assertEqual(_parse_time_controls("600+0, 600+5"), {(600, 0), (600, 5)})






class RuntimeConfigTests(unittest.TestCase):
    def test_casual_mode_is_the_safe_default(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.npz"
            checkpoint.write_bytes(b"test placeholder")
            with patch.dict(os.environ, {}, clear=True):
                bot = NexMateLichessBot("token", checkpoint, depth=2)
            self.assertFalse(bot.rated_only)

    def test_rated_mode_requires_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.npz"
            checkpoint.write_bytes(b"test placeholder")
            with patch.dict(os.environ, {"NEXMATE_RATED_GAMES": "true"}, clear=True):
                bot = NexMateLichessBot("token", checkpoint, depth=2)
            self.assertTrue(bot.rated_only)


class ModelCheckpointTests(unittest.TestCase):
    def test_loads_valid_checkpoint(self):
        model = net.Net()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"
            np.savez(path, w1=model.w1, b1=model.b1, w2=model.w2)
            loaded = net.load(path)
            self.assertEqual(loaded.w1.shape, (768, net.HIDDEN))
            self.assertEqual(loaded.b1.shape, (net.HIDDEN,))
            self.assertEqual(loaded.w2.shape, (net.HIDDEN,))

    def test_rejects_bad_checkpoint_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.npz"
            np.savez(path, w1=np.zeros((1, 1)), b1=np.zeros(1), w2=np.zeros(1))
            with self.assertRaises(ValueError):
                net.load(path)


class GameStreamTests(unittest.TestCase):
    def test_game_stream_posts_a_legal_engine_move_and_logs_result(self):
        class FakeResponse:
            status_code = 200

            def __init__(self, events):
                self.events = events

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def raise_for_status(self):
                return None

            def iter_lines(self, decode_unicode=True):
                for event in self.events:
                    yield json.dumps(event)

        game_full = {
            "type": "gameFull",
            "id": "game123",
            "white": {"id": "nexmate", "name": "NexMate"},
            "black": {"id": "opponent", "name": "Opponent"},
            "state": {"type": "gameState", "moves": "", "status": "started"},
        }
        game_after_move = {
            "type": "gameFull",
            "id": "game123",
            "white": {"id": "nexmate", "name": "NexMate"},
            "black": {"id": "opponent", "name": "Opponent"},
            "state": {"type": "gameState", "moves": "e2e4", "status": "started"},
        }
        final_state = {
            "type": "gameState",
            "moves": "e2e4",
            "status": "mate",
            "winner": "white",
        }

        with tempfile.TemporaryDirectory() as directory:
            model_file = Path(directory) / "placeholder.npz"
            model_file.write_bytes(b"placeholder")  # constructor checks presence; model is injected below
            bot = NexMateLichessBot("fake-token", model_file, depth=2)
            bot.username = "NexMate"
            bot.user_id = "nexmate"
            bot.model = net.Net()
            posts = []
            responses = [FakeResponse([game_full]), FakeResponse([game_after_move, final_state])]
            with patch.object(lichess_bot.requests, "get", side_effect=responses), \
                 patch.object(bot, "_post", side_effect=lambda path: posts.append(path)), \
                 patch.object(lichess_bot.engine, "choose_move", return_value=chess.Move.from_uci("e2e4")), \
                 patch.object(lichess_bot, "LOG_DIR", Path(directory) / "logs"):
                bot._play_game("game123")

            self.assertEqual(posts, ["/api/bot/game/game123/move/e2e4"])
            log_file = Path(directory) / "logs" / "lichess_games.jsonl"
            self.assertTrue(log_file.is_file())
            record = json.loads(log_file.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(record["result"], "win")
            self.assertEqual(record["model"], "placeholder.npz")

    def test_rebuilds_position_from_uci(self):
        board = board_from_uci_moves("e2e4 e7e5 g1f3 b8c6")
        self.assertEqual(board.ply(), 4)
        self.assertEqual(board.turn, chess.WHITE)
        self.assertEqual(board.san(chess.Move.from_uci("f1c4")), "Bc4")

    def test_rejects_illegal_stream_move(self):
        with self.assertRaises(ValueError):
            board_from_uci_moves("e2e5")


if __name__ == "__main__":
    unittest.main()
