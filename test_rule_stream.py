import unittest

import numpy as np

import rule_seventh as new
import rule_stream as live
import rule_stream_pack as pack
from rule_family_stats import families


class ReplayTests(unittest.TestCase):
    def test_separation(self):
        def sets(panel):
            return {
                frozenset(new.prior.prior.s.f.names.roles(q.prompt))
                for q in panel.questions()
            }

        before = (*new.prior.prior.t.PANELS.values(), new.prior.prior, new.prior)
        self.assertEqual(len(families(new)), 12)
        self.assertFalse(sets(new) & set().union(*map(sets, before)))
        self.assertEqual(len(sets(new)), 12)
        self.assertNotIn("Seventh", pack.fit.cap.PANELS)
        with self.assertRaises(ValueError):
            new.verified({"direct": [], "deliberating": []})

    def test_packed_projection(self):
        rng = np.random.default_rng(8452)
        v = rng.normal(size=(3072, 12))
        k = rng.normal(size=3072)
        ids = list(range(10, 34))
        buf = pack.encode(ids, v, k, 3.25)
        self.assertEqual(len(buf), 159844)
        self.assertEqual(pack.COEFFICIENTS, 39937)
        self.assertEqual(np.frombuffer(buf, "<i4", count=24).tolist(), ids)
        self.assertEqual(np.frombuffer(buf, "<f4", offset=96, count=1)[0], 3.25)
        cols = np.frombuffer(buf, "<f4", offset=100).reshape(-1, 13)
        np.testing.assert_array_equal(cols[:, :12], v.astype("<f4"))
        np.testing.assert_array_equal(cols[:, 12], k.astype("<f4"))
        with self.assertRaises(ValueError):
            pack.encode(ids, v, k, float("inf"))
        with self.assertRaises(ValueError):
            pack.encode(ids[::-1], v, k, 1)

    def test_live_input_has_no_targets(self):
        a = live.r.payload({"rows": [1], "near": [2]}, [([10, 11, 34], "a", 3)])
        b = live.r.payload({"rows": [1], "near": [2]}, [([10, 11, 34], "b", 4)])
        self.assertEqual(a, b)
        driver = live.sources()[2]
        self.assertNotIn("both-flip", driver)
        self.assertNotIn("i^1", driver)
        self.assertIn("stream.collect(gain,batch,size,prompts);", driver)
        self.assertIn("Immediate rollback failed", driver)
        self.assertIn("Rollback altered replies", driver)
        self.assertIn("Self swap changed answers", driver)
        for name in live.ARMS:
            self.assertEqual(driver.count(f'sample("{name}",'), 1)

    def test_frozen_dependencies(self):
        self.assertIn(live.marker("Fifth"), live.job("Seventh").requires)
        self.assertNotIn(new.marker("teacher", 768), live.job("Seventh").requires)
        self.assertNotIn(new.INPUTS, pack.job().requires)
        self.assertIn(pack.DONE, live.job("Fifth").requires)
        self.assertIn(new.INPUTS, new.job("teacher").requires)
        self.assertEqual(
            new.job("teacher").command[:2], new.prior.job("teacher").command[:2]
        )
        for panel in live.PANELS:
            self.assertEqual(live.job(panel).command[:2], ("flock", ".local/gpu.lock"))


class GuardTests(unittest.TestCase):
    def test_no_route_or_targets(self):
        import rule_stream_guard as guard

        self.assertIn(live.marker("Fifth"), guard.job().requires)
        self.assertNotIn(new.marker("teacher", 768), guard.job().requires)
        self.assertIn("rule_stream_guard.py", guard.job().command)
        code = guard.sources()[-1]
        self.assertIn("Rollback changed reply", code)
        self.assertNotIn("info=think(", code)
        self.assertNotIn("Verdict", code)
        self.assertIn("stream.apply(empty,-20)", code)

    def test_unknown_answers_and_rollback(self):
        import rule_stream_guard as guard

        answers = [([5, 6], "logic", "x")] * guard.BATCH
        lines = ["READ 1.5"]
        for arm in guard.ARMS:
            lines.append(arm)
            lines.extend(["2 100 1 78"] * guard.BATCH)
        lines.append("RESTORED")
        a = guard.parse("\n".join(lines), answers)
        self.assertEqual(a["scores"]["adapter"]["logic"], ["correct"] * guard.BATCH)
        lines[-1] = "ERROR"
        with self.assertRaises(ValueError):
            guard.parse("\n".join(lines), answers)

    def test_gains_on_questions_both_baselines_miss(self):
        import rule_stream_report as report

        cases = {k: {"scores": ["wrong"] * 144} for k in live.ARMS}
        cases["after"]["scores"][0:2] = ["correct"] * 2
        cases["empty"]["scores"][2:4] = ["correct"] * 2
        cases["early-double"]["scores"][2:8] = ["correct"] * 6
        rows, _ = report.rows("Seventh", {"results": cases}, {0, 2})
        self.assertIn(
            "| Seventh | early-double | 6 | 3 | 3 | 1 | 2 | 2 | 1 | 1 | 1 | 1 | 1 |",
            rows,
        )


class ConditionalTests(unittest.TestCase):
    def test_centered_strength_and_compiled_range(self):
        import rule_energy as energy
        import rule_energy_trial as trial
        import rule_stream_guard as guard

        a = np.random.default_rng(439).normal(size=(12, 12))
        self.assertAlmostEqual(energy.energy(a), energy.energy(4 + a))
        self.assertAlmostEqual(energy.energy(2 * a), energy.energy(a) * 4)
        self.assertEqual(energy.energy(np.zeros((3, 12))), 0.0)
        with self.assertRaises(ValueError):
            energy.energy(np.zeros((3, 3)))
        text = trial.sources((4.0, 11.0))[2]
        self.assertIn("x>=4.0 && x<=11.0", text)
        self.assertIn("Conditional tokens disagree", text)
        self.assertNotIn(guard.DONE, energy.job().requires)
        self.assertIn(guard.DONE, trial.job().requires)
        self.assertIn(energy.DONE, trial.job().requires)

    def test_mixed_success(self):
        from unittest.mock import patch

        import rule_stream_guard as guard
        import rule_stream_report as report

        scores = {}
        for arm, flags in zip(
            ("base", "adapter", "conditional"),
            (("correct", "wrong"), ("wrong", "correct"), ("correct", "correct")),
            strict=True,
        ):
            scores[arm] = {
                p + suffix: list(flags) * 72
                for p in guard.r.b.TEST
                for suffix in ("", " extended")
            }
        masks = {k: [0, 1] * 72 for k in scores["base"]}
        masks.update({k: [0] for k in guard.r.test.trial.GUARDS})
        with patch("rule_energy.checked", return_value=(2, 3)):
            rows = report.filter_report({"chosen": masks, "scores": scores})
        self.assertIn("| Extended | 432 | 216 | 0 | 0 | 216 |", rows)

    def test_panel_indices_do_not_collide(self):
        from unittest.mock import patch

        import rule_stream_report as report

        scores = {
            k: {p + " extended": ["wrong"] * 144 for p in live.r.b.TEST}
            for k in ("base", "adapter", "conditional")
        }
        for p in live.r.b.TEST:
            scores["conditional"][p + " extended"][:2] = ["correct"] * 2
        with patch.object(live.r.transfer, "reference", return_value={0, 1}):
            rows = report.overlapping(scores)
        self.assertIn(
            "| First two | conditional | 144 | 2 | 2 | 0 | 4 | 2 | 2 | 2 | 0 | 2 | 0 | 22 | 0.5000 |",
            rows,
        )
