
import math
import unittest
from unittest.mock import patch

import chess
import numpy as np

import engine
import net


class QuiescenceTests(unittest.TestCase):

    def test_checked_position_searches_a_quiet_blocking_evasion(self):
        board = chess.Board(
            "k3r3/8/8/8/2B5/8/8/4K3 w - - 0 1"
        )

        quiet_block = chess.Move.from_uci("c4e2")

        self.assertTrue(board.is_check())
        self.assertIn(quiet_block, board.legal_moves)
        self.assertFalse(board.is_capture(quiet_block))

        board.push(quiet_block)
        quiet_block_position = board.fen()
        board.pop()

        evaluated_positions = []

        def record_evaluation(position, _model):
            evaluated_positions.append(position.fen())
            return 0.0

        with patch.object(
            engine,
            "evaluate",
            side_effect=record_evaluation,
        ):
            engine.quiesce(
                board,
                -math.inf,
                math.inf,
                net.Net(),
            )

        self.assertIn(
            quiet_block_position,
            evaluated_positions,
            "Quiescence did not examine the quiet blocking move.",
        )

    def test_checkmate_is_scored_as_a_loss_in_quiescence(self):
        board = chess.Board(
            "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1"
        )

        self.assertTrue(board.is_checkmate())

        self.assertEqual(
            engine.quiesce(
                board,
                -math.inf,
                math.inf,
                net.Net(),
            ),
            -engine.MATE,
        )

    def test_quiet_promotions_are_included_in_quiescence(self):
        board = chess.Board(
            "8/P7/7k/8/8/8/8/7K w - - 0 1"
        )

        promotion = chess.Move.from_uci("a7a8q")

        self.assertIn(promotion, board.legal_moves)
        self.assertFalse(board.is_capture(promotion))

        board.push(promotion)
        promoted_position = board.fen()
        board.pop()

        evaluated_positions = []

        def record_evaluation(position, _model):
            evaluated_positions.append(position.fen())
            return 0.0

        with patch.object(
            engine,
            "evaluate",
            side_effect=record_evaluation,
        ):
            engine.quiesce(
                board,
                -math.inf,
                math.inf,
                net.Net(),
            )

        self.assertIn(
            promoted_position,
            evaluated_positions,
        )


class SearchTests(unittest.TestCase):

    def test_choose_move_finds_mate_in_one(self):
        board = chess.Board(
            "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1"
        )

        move = engine.choose_move(
            board,
            net.Net(),
            depth=1,
        )

        self.assertIsNotNone(move)
        self.assertIn(move, board.legal_moves)

        board.push(move)

        self.assertTrue(
            board.is_checkmate(),
            f"Expected a mate-in-one move, but got {move.uci()}",
        )

    def test_choose_move_returns_legal_move(self):
        board = chess.Board()

        move = engine.choose_move(
            board,
            net.Net(),
            depth=2,
        )

        self.assertIsNotNone(move)
        self.assertIn(move, board.legal_moves)

    def test_handmade_evaluation_is_color_symmetric(self):
        board = chess.Board()

        for uci in (
            "e2e4",
            "d7d5",
            "e4d5",
            "d8d5",
            "b1c3",
            "d5d8",
        ):
            board.push_uci(uci)

        self.assertAlmostEqual(
            engine.handmade(board),
            -engine.handmade(board.mirror()),
            places=6,
        )

    def test_network_evaluation_is_color_symmetric_without_checkpoint(self):
        board = chess.Board()

        for uci in (
            "e2e4",
            "d7d5",
            "e4d5",
            "d8d5",
            "b1c3",
            "d5d8",
        ):
            board.push_uci(uci)

        model = net.Net()
        model.w2 = np.linspace(
            -0.2,
            0.2,
            net.HIDDEN,
        )

        self.assertAlmostEqual(
            model.value(board),
            -model.value(board.mirror()),
            places=6,
        )

    def test_search_keeps_existing_five_argument_api(self):
        board = chess.Board()

        score = engine.search(
            board,
            1,
            -math.inf,
            math.inf,
            net.Net(),
        )

        self.assertIsInstance(score, (int, float))


if __name__ == "__main__":
    unittest.main()
