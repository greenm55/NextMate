import json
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


class SearchInstrumentationTests(unittest.TestCase):

    def test_choose_move_collects_search_statistics(self):
        board = chess.Board()
        stats = engine.SearchStats()

        move = engine.choose_move(
            board,
            net.Net(),
            depth=2,
            stats=stats,
        )

        self.assertIsNotNone(move)
        self.assertIn(move, board.legal_moves)

        self.assertEqual(stats.completed_depth, 2)
        self.assertEqual(
            [entry.depth for entry in stats.depths],
            [1, 2],
        )

        self.assertGreater(stats.nodes, 0)
        self.assertGreater(stats.quiescence_nodes, 0)
        self.assertGreater(stats.tt_probes, 0)
        self.assertGreater(stats.total_nodes, 0)

        self.assertGreaterEqual(stats.elapsed_seconds, 0)
        self.assertGreaterEqual(stats.nodes_per_second, 0)

        self.assertEqual(stats.best_move, move)
        self.assertIsNotNone(stats.score)

    def test_statistics_include_per_depth_node_counts(self):
        stats = engine.SearchStats()

        engine.choose_move(
            chess.Board(),
            net.Net(),
            depth=3,
            stats=stats,
        )

        self.assertEqual(len(stats.depths), 3)

        for entry in stats.depths:
            self.assertGreater(entry.nodes, 0)
            self.assertGreaterEqual(entry.quiescence_nodes, 0)
            self.assertGreater(entry.total_nodes, 0)
            self.assertGreaterEqual(entry.elapsed_seconds, 0)

    def test_instrumentation_does_not_change_selected_move(self):
        model = net.Net()

        normal_move = engine.choose_move(
            chess.Board(),
            model,
            depth=2,
        )

        stats = engine.SearchStats()

        measured_move = engine.choose_move(
            chess.Board(),
            model,
            depth=2,
            stats=stats,
        )

        self.assertEqual(normal_move, measured_move)

    def test_statistics_are_reset_between_searches(self):
        stats = engine.SearchStats()

        engine.choose_move(
            chess.Board(),
            net.Net(),
            depth=2,
            stats=stats,
        )

        self.assertEqual(stats.completed_depth, 2)
        self.assertEqual(len(stats.depths), 2)

        engine.choose_move(
            chess.Board(),
            net.Net(),
            depth=1,
            stats=stats,
        )

        self.assertEqual(stats.completed_depth, 1)
        self.assertEqual(len(stats.depths), 1)
        self.assertEqual(stats.depths[0].depth, 1)

    def test_transposition_table_exact_hit_is_counted_correctly(self):
        board = chess.Board()
        move = chess.Move.from_uci("e2e4")

        table = {
            board.fen(): engine._TTEntry(
                depth=1,
                score=0.0,
                flag=engine._EXACT,
                best_move=move,
            )
        }

        stats = engine.SearchStats()

        score = engine.search(
            board,
            1,
            -math.inf,
            math.inf,
            net.Net(),
            table,
            stats,
        )

        self.assertEqual(score, 0.0)
        self.assertEqual(stats.nodes, 1)
        self.assertEqual(stats.tt_probes, 1)
        self.assertEqual(stats.tt_hits, 1)
        self.assertEqual(stats.tt_cutoffs, 1)
        self.assertEqual(stats.tt_move_order_hits, 0)

    def test_transposition_table_move_is_counted_when_used_for_ordering(self):
        board = chess.Board()
        move = chess.Move.from_uci("e2e4")

        table = {
            board.fen(): engine._TTEntry(
                depth=0,
                score=0.0,
                flag=engine._EXACT,
                best_move=move,
            )
        }

        stats = engine.SearchStats()

        engine.search(
            board,
            1,
            -math.inf,
            math.inf,
            net.Net(),
            table,
            stats,
        )

        self.assertEqual(stats.tt_hits, 1)
        self.assertEqual(stats.tt_cutoffs, 0)
        self.assertEqual(stats.tt_move_order_hits, 1)

    def test_statistics_can_be_converted_to_json(self):
        stats = engine.SearchStats()

        engine.choose_move(
            chess.Board(),
            net.Net(),
            depth=1,
            stats=stats,
        )

        serialized = json.dumps(stats.as_dict())

        self.assertIsInstance(serialized, str)
        self.assertIn('"completed_depth": 1', serialized)

    def test_normal_search_does_not_enter_instrumented_path(self):
        board = chess.Board()

        with patch.object(
            engine,
            "_search_instrumented",
            side_effect=AssertionError(
                "Normal search entered the instrumented path."
            ),
        ):
            move = engine.choose_move(
                board,
                net.Net(),
                depth=2,
            )

        self.assertIsNotNone(move)
        self.assertIn(move, board.legal_moves)

    def test_instrumented_search_does_not_enter_normal_path(self):
        board = chess.Board()
        stats = engine.SearchStats()

        with patch.object(
            engine,
            "_search_plain",
            side_effect=AssertionError(
                "Instrumented search entered the normal path."
            ),
        ):
            move = engine.choose_move(
                board,
                net.Net(),
                depth=2,
                stats=stats,
            )

        self.assertIsNotNone(move)
        self.assertIn(move, board.legal_moves)
        self.assertEqual(stats.completed_depth, 2)


if __name__ == "__main__":
    unittest.main()