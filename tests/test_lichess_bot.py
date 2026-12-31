
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chess
import numpy as np

import lichess_bot
import net

from lichess_bot import (
    NexMateLichessBot,
    board_from_uci_moves,
    challenge_rejection_reason,
)


class ChallengePolicyTests(unittest.TestCase):

    def setUp(self):
        self.challenge = {
            "id": "abc123",
            "rated": True,
            "variant": {"key": "standard"},
            "timeControl": {
                "type": "clock",
                "limit": 600,
                "increment": 0,
            },
            "challenger": {
                "id": "opponent",
                "name": "Opponent",
            },
        }

    def test_accepts_rated_standard_ten_zero(self):
        self.assertIsNone(
            challenge_rejection_reason(
                self.challenge,
                busy=False,
                allowed_modes={"rated"},
            )
        )

    def test_accepts_casual_when_enabled(self):
        self.challenge["rated"] = False

        self.assertIsNone(
            challenge_rejection_reason(
                self.challenge,
                busy=False,
                allowed_modes={"casual"},
            )
        )

    def test_rejects_casual_when_disabled(self):
        self.challenge["rated"] = False

        self.assertIsNotNone(
            challenge_rejection_reason(
                self.challenge,
                busy=False,
                allowed_modes={"rated"},
            )
        )

    def test_rejects_nonstandard_variant(self):
        self.challenge["variant"] = {"key": "chess960"}

        self.assertIsNotNone(
            challenge_rejection_reason(
                self.challenge,
                busy=False,
            )
        )

    def test_rejects_too_fast_time_control(self):
        self.challenge["timeControl"]["limit"] = 60
        self.challenge["timeControl"]["increment"] = 0

        self.assertIsNotNone(
            challenge_rejection_reason(
                self.challenge,
                busy=False,
            )
        )

    def test_accepts_two_plus_one(self):
        self.challenge["timeControl"]["limit"] = 120
        self.challenge["timeControl"]["increment"] = 1

        self.assertIsNone(
            challenge_rejection_reason(
                self.challenge,
                busy=False,
            )
        )

    def test_rejects_non_clock_game(self):
        self.challenge["timeControl"]["type"] = "correspondence"

        self.assertIsNotNone(
            challenge_rejection_reason(
                self.challenge,
                busy=False,
            )
        )

    def test_rejects_when_busy(self):
        self.assertEqual(
            challenge_rejection_reason(
                self.challenge,
                busy=True,
            ),
            "NexMate is already handling a game or accepted challenge",
        )

    def test_respects_challenger_allowlist(self):
        self.assertIsNotNone(
            challenge_rejection_reason(
                self.challenge,
                busy=False,
                allowed_challengers={"someone_else"},
            )
        )

    def test_accepts_allowed_challenger(self):
        self.assertIsNone(
            challenge_rejection_reason(
                self.challenge,
                busy=False,
                allowed_challengers={"opponent"},
            )
        )


class RuntimeConfigTests(unittest.TestCase):

    def test_default_modes_enable_rated_and_casual(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.npz"
            checkpoint.write_bytes(b"placeholder")

            with patch.dict(os.environ, {}, clear=True):
                bot = NexMateLichessBot(
                    "fake-token",
                    checkpoint,
                    depth=2,
                )

            self.assertEqual(
                bot.allowed_modes,
                {"rated", "casual"},
            )

    def test_can_enable_only_rated_games(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.npz"
            checkpoint.write_bytes(b"placeholder")

            with patch.dict(
                os.environ,
                {"NEXMATE_GAME_MODES": "rated"},
                clear=True,
            ):
                bot = NexMateLichessBot(
                    "fake-token",
                    checkpoint,
                    depth=2,
                )

            self.assertEqual(bot.allowed_modes, {"rated"})

    def test_rejects_invalid_game_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.npz"
            checkpoint.write_bytes(b"placeholder")

            with patch.dict(
                os.environ,
                {"NEXMATE_GAME_MODES": "blitz"},
                clear=True,
            ):
                with self.assertRaises(ValueError):
                    NexMateLichessBot(
                        "fake-token",
                        checkpoint,
                        depth=2,
                    )

    def test_rejects_zero_search_depth(self):
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "model.npz"
            checkpoint.write_bytes(b"placeholder")

            with patch.dict(os.environ, {}, clear=True):
                with self.assertRaises(ValueError):
                    NexMateLichessBot(
                        "fake-token",
                        checkpoint,
                        depth=0,
                    )


class ModelCheckpointTests(unittest.TestCase):

    def test_loads_valid_checkpoint(self):
        model = net.Net()

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.npz"

            np.savez(
                path,
                w1=model.w1,
                b1=model.b1,
                w2=model.w2,
            )

            loaded = net.load(path)

            self.assertEqual(
                loaded.w1.shape,
                (768, net.HIDDEN),
            )
            self.assertEqual(
                loaded.b1.shape,
                (net.HIDDEN,),
            )
            self.assertEqual(
                loaded.w2.shape,
                (net.HIDDEN,),
            )

    def test_rejects_bad_checkpoint_dimensions(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.npz"

            np.savez(
                path,
                w1=np.zeros((1, 1)),
                b1=np.zeros(1),
                w2=np.zeros(1),
            )

            with self.assertRaises(ValueError):
                net.load(path)


class GameStreamTests(unittest.TestCase):

    def test_game_stream_posts_legal_move_and_logs_result(self):

        class FakeResponse:
            status_code = 200

            def __init__(self, events):
                self.events = events

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc_value, traceback):
                return False

            def raise_for_status(self):
                return None

            def iter_lines(
                self,
                decode_unicode=True,
                chunk_size=None,
            ):
                for event in self.events:
                    yield json.dumps(event)

        game_full = {
            "type": "gameFull",
            "id": "game123",
            "white": {
                "id": "nexmate",
                "name": "NexMate",
            },
            "black": {
                "id": "opponent",
                "name": "Opponent",
            },
            "state": {
                "type": "gameState",
                "moves": "",
                "status": "started",
            },
        }

        game_after_move = {
            "type": "gameFull",
            "id": "game123",
            "white": {
                "id": "nexmate",
                "name": "NexMate",
            },
            "black": {
                "id": "opponent",
                "name": "Opponent",
            },
            "state": {
                "type": "gameState",
                "moves": "e2e4",
                "status": "started",
            },
        }

        final_state = {
            "type": "gameState",
            "moves": "e2e4",
            "status": "mate",
            "winner": "white",
        }

        with tempfile.TemporaryDirectory() as directory:
            model_file = Path(directory) / "placeholder.npz"
            model_file.write_bytes(b"placeholder")

            bot = NexMateLichessBot(
                "fake-token",
                model_file,
                depth=2,
            )

            bot.username = "NexMate"
            bot.user_id = "nexmate"
            bot.model = net.Net()

            posts = []

            responses = [
                FakeResponse([game_full]),
                FakeResponse([
                    game_after_move,
                    final_state,
                ]),
            ]

            with (
                patch.object(
                    lichess_bot.requests,
                    "get",
                    side_effect=responses,
                ),
                patch.object(
                    bot,
                    "_post",
                    side_effect=lambda path, data=None: posts.append(path),
                ),
                patch.object(
                    lichess_bot.engine,
                    "choose_move",
                    return_value=chess.Move.from_uci("e2e4"),
                ),
                patch.object(
                    lichess_bot,
                    "LOG_DIR",
                    Path(directory) / "logs",
                ),
            ):
                bot._play_game("game123")

            self.assertEqual(
                posts,
                ["/api/bot/game/game123/move/e2e4"],
            )

            log_file = (
                Path(directory)
                / "logs"
                / "lichess_games.jsonl"
            )

            self.assertTrue(log_file.is_file())

            record = json.loads(
                log_file.read_text(encoding="utf-8").splitlines()[0]
            )

            self.assertEqual(record["result"], "win")
            self.assertEqual(record["model"], "placeholder.npz")

    def test_rebuilds_position_from_uci(self):
        board = board_from_uci_moves(
            "e2e4 e7e5 g1f3 b8c6"
        )

        self.assertEqual(board.ply(), 4)
        self.assertEqual(board.turn, chess.WHITE)

        self.assertEqual(
            board.san(chess.Move.from_uci("f1c4")),
            "Bc4",
        )

    def test_rejects_illegal_stream_move(self):
        with self.assertRaises(ValueError):
            board_from_uci_moves("e2e5")


if __name__ == "__main__":
    unittest.main()
