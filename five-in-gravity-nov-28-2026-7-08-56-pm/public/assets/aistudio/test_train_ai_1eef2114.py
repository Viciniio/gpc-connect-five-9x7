from __future__ import annotations

import builtins
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import gravity_brain as g
from train_ai import _play_game, _sample_stats, _to_lists, _to_tuples, scripted_move


class TrainerTests(unittest.TestCase):
    def test_confidence_gate_is_stricter_than_raw_score(self):
        even = _sample_stats([0.5] * 40)
        mixed = _sample_stats([1.0] * 20 + [0.0] * 20)
        self.assertAlmostEqual(even["score"], 0.5)
        self.assertAlmostEqual(even["lower90"], 0.5)
        self.assertAlmostEqual(mixed["score"], 0.5)
        self.assertLess(mixed["lower90"], 0.5)

    def test_rng_checkpoint_roundtrip(self):
        rng1 = random.Random(20261125)
        state = _to_lists(rng1.getstate())
        rng2 = random.Random(9)
        rng2.setstate(_to_tuples(state))
        self.assertEqual([rng1.random() for _ in range(20)],
                         [rng2.random() for _ in range(20)])

    def test_no_numpy_target_update_uses_full_hard_refresh(self):
        online = g.NtupleModel()
        target = online.clone()
        pos = g.replay([4, 3, 5, 4, 2, 5])
        online.update_afterstate(pos, g.X, 1.0, alpha=0.0003)
        changed_index = next(i for i, (a, b) in enumerate(zip(target.weights, online.weights)) if a != b)
        real_import = builtins.__import__

        def no_numpy(name, *args, **kwargs):
            if name == "numpy":
                raise ImportError("blocked by test")
            return real_import(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=no_numpy):
            target.ema_from(online, tau=0.12)
        self.assertEqual(target.weights[changed_index], online.weights[changed_index])
        self.assertEqual(target.trained_games, online.trained_games)


    def test_training_league_includes_deep_adversarial_sparring(self):
        class FixedRng(random.Random):
            def random(self):
                return 0.70  # adversarial band in the default matchup mixture

            def randrange(self, stop):
                return 0

            def choice(self, seq):
                return seq[0]

        model = g.NtupleModel()
        calls = []

        def fake_search(pos, opponent_model, time_budget=0.12):
            calls.append(time_budget)
            return {"move": g.legal_columns(pos)[0]}

        with patch("train_ai.choose_adversarial_move", side_effect=fake_search):
            result, trajectories, matchup = _play_game(
                model, model.clone(), model, [], FixedRng(2), epsilon=0.0,
                game_no=1, plateau_evals=0, exploration_level=0)
        self.assertEqual(matchup, "adversarial")
        self.assertTrue(calls)
        self.assertTrue(all(abs(x - 0.12) < 1e-9 for x in calls))

        class FakeNative:
            def __init__(self):
                self.calls = 0
            def status(self):
                return {"available": True}
            def choose_move(self, pos, model, time_budget=0.12):
                self.calls += 1
                return {"move": g.legal_columns(pos)[0]}

        fake_native = FakeNative()
        with patch("train_ai.choose_adversarial_move", side_effect=AssertionError("Python fallback used")):
            result, trajectories, matchup = _play_game(
                model, model.clone(), model, [], FixedRng(2), epsilon=0.0,
                game_no=1, plateau_evals=0, exploration_level=0,
                native_engine=fake_native)
        self.assertEqual(matchup, "adversarial")
        self.assertGreater(fake_native.calls, 0)

    def test_scripted_opponents_always_return_legal_columns(self):
        rng = random.Random(88)
        pos = g.Position(0, 0, (0,) * g.W, g.X)
        for _ in range(22):
            if pos.winner:
                break
            move = scripted_move(pos, "attacker", rng)
            self.assertIn(move, g.legal_columns(pos))
            pos = g.apply_move(pos, move)
        self.assertTrue(pos.ply > 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
