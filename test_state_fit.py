"""Check provenance, answer separation, supervision weights and changed-token scoring."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import layer_reserve as reserve
import state_fit as fit
import state_lessons as state
import state_tools as tools
import state_transfer as fresh


class StateFit(unittest.TestCase):
    def test_use_engine_tokenizer_for_both_probes(self):
        engine = SimpleNamespace(tok=object())
        with (
            patch.object(fit.live.pr, "verified_inputs") as verify,
            patch.object(state, "encode_all", return_value="fit") as encode,
            patch.object(fit, "prepare", side_effect=lambda tok, r: (tok, r)),
        ):
            a, b = fit.tokenize(engine, "items")
        verify.assert_called_once_with(engine.tok)
        encode.assert_called_once_with(engine.tok, "items")
        self.assertEqual((a, b), ("fit", [(engine.tok, False), (engine.tok, True)]))

    def test_independent_derivations(self):
        seen = set()
        for level in range(2, 9):
            pairs = state.cases(435 + level, level)
            self.assertEqual(len(pairs), 128)
            for a, b in pairs:
                self.assertTrue(all(x != y for x, y in zip(a, b, strict=True)))
                self.assertTrue({a[0], b[0]}.isdisjoint(seen))
                seen.update((a[0], b[0]))
        for q in state.panel(42, "fit", dict.fromkeys(state.KINDS, 4))[::64]:
            self.assertRaises(ValueError, state.calculate, replace(q, answer="bad"))
        for q in state.panel(42, "eval", dict.fromkeys(state.KINDS, 4))[::32]:
            self.assertRaises(ValueError, state.calculate, q)

    def test_optimization_control(self):
        batch = (
            [([1, 34], [120, 122], [77, 2]), ([5, 34], [121], [78, 2])],
            [([2, 7], [3, 4, 2])],
        )
        a, wa = fit.training_batch(batch, "worked")
        b, wb = fit.training_batch(batch, "brief")
        self.assertEqual(a[-1], b[-1])
        for j, (_, work, answer) in enumerate(batch[0]):
            self.assertEqual(a[j][0], b[j][0])
            self.assertEqual(a[j][1], work + fit.END + answer)
            self.assertEqual(b[j][1], fit.END + answer)
        native, nw = fit.training_batch(batch, "steps")
        closed, cw = fit.training_batch(batch, "answers")
        self.assertEqual(native[-1], closed[-1])
        for j, (_, work, answer) in enumerate(batch[0]):
            self.assertEqual(native[j][1], work + [35] + answer)
            self.assertEqual(closed[j][1], [35] + answer)
        for rows, weights in ((a, wa), (b, wb), (native, nw), (closed, cw)):
            for _, out in rows:
                self.assertAlmostEqual(sum(weights[: len(out)]), 1)
                weights = weights[len(out) :]
            self.assertFalse(weights)

    def test_shared_prefix(self):
        a = ([5, 6, 34], [10, 11, 12], [8, 4, 2])
        b = ([5, 8, 34], [10, 16, 17], [8, 5, 2])
        pair = [a, b]
        self.assertEqual(
            fit.divergence(pair, True), [(a[0] + [10], 11, 16), (b[0] + [10], 16, 11)]
        )
        self.assertEqual(
            fit.divergence(pair, False),
            [(a[0] + fit.END + [8], 4, 5), (b[0] + fit.END + [8], 5, 4)],
        )
        self.assertRaises(ValueError, fit.divergence, [a, a], True)

    def test_jobs(self):
        fits = list(fit.jobs())
        live = list(reserve.jobs(reserve.STATES))
        direct = list(tools.jobs("direct"))
        long = list(tools.jobs("deliberating"))
        jobs = fits + live + direct + long
        self.assertEqual(len(jobs), 20)
        self.assertEqual(len({j.marker for j in jobs}), len(jobs))
        for fitting, trial, guard in zip(fits, live, direct[2:], strict=True):
            self.assertIn(fitting.marker, trial.requires)
            self.assertIn(fitting.marker, guard.requires)
            self.assertIn(reserve.marker("teacher"), trial.requires)
        for a, b in zip(direct, long, strict=True):
            self.assertIn(a.marker, b.requires)
            self.assertIn(tools.task.marker("teacher", "deliberating"), b.requires)

    def test_fresh_groups(self):
        rows = [
            {"uid": q.uid, "pred": q.answer, "done": True, "n": 2}
            for q in fresh.panel()
        ]
        out = fresh.score(rows)
        self.assertEqual(
            [len(out[k]) for k in ("hits", "flip", "stable", "all")], [128, 64, 64, 32]
        )
        rows[0]["pred"] = "bad"
        out = fresh.score(rows)
        self.assertEqual(
            [len(out[k]) for k in ("hits", "flip", "stable", "all")], [127, 63, 63, 31]
        )
        self.assertRaises(ValueError, fresh.score, rows[::-1])
        self.assertRaises(ValueError, fresh.score, rows[:-1])
        self.assertEqual(len(list(fresh.jobs())), 6)
