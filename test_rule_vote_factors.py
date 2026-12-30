import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import rule_vote_factors as f
import rule_vote_product_trial as t
import rule_vote_product_write as w


class Factors(unittest.TestCase):
    def test_comparison_requires_all_offsets_for_the_same_wording(self):
        from rule_vote_product_report import complete_comparisons

        hits = {1, 5, 9, 12, 16, 21}
        self.assertEqual(complete_comparisons(hits, "independent"), {(0, 1)})
        self.assertEqual(complete_comparisons(hits, "third"), set())
        self.assertEqual(complete_comparisons(hits | {13, 17}, "third"), {(0, 1)})
        self.assertEqual(len(complete_comparisons(set(range(1440)), "third")), 288)

    def test_matched_changes_use_the_silent_reference(self):
        from rule_vote_product_report import transitions

        good = ["YES 123 3.0", 5, True]
        bad = ["NO 123 3.0", 5, True]
        cite = ["YES 777 3.0", 5, True]
        other = ["YES!", 1, True]
        questions = [(None, ("YES", "123", "3.0"))] * 5
        base = [bad, good, good, good, bad]
        changed = [good, bad, cite, other, good]
        signal = [1, 1, -1, 1, -1]
        self.assertEqual(
            transitions(changed, base, signal, questions), (3, 1, 1, 1, 1, 2, 2, 3)
        )
        self.assertRaises(
            ValueError, transitions, changed, base, signal[:-1], questions
        )
        self.assertRaises(ValueError, transitions, changed, base, [0] * 5, questions)

    def test_no_station_leakage(self):
        import numpy as np

        rng = np.random.default_rng(203)
        x = f.normalize(rng.normal(size=(216, 48)))
        y = f.labels(
            np.array([-1.0, 1.0, 1.0, 1.0, -1.0, -1.0, 1.0, -1.0, -1.0] * 24), 3
        )
        before = f.withheld(x, y)[:18]
        y[:18] *= -1
        after = f.withheld(x, y)[:18]
        np.testing.assert_array_equal(before, after)
        normal = x[18:].T @ x[18:]
        normal.flat[::49] += f.SCALE * normal.trace() / 198
        expected = x[:18] @ np.linalg.solve(normal, x[18:].T @ y[18:])
        np.testing.assert_allclose(before, expected)
        self.assertRaises(ValueError, f.labels, np.ones(216), 3)

    def test_product_identity_and_selection(self):
        import numpy as np

        g = np.linspace(-9, 9, 128)
        v = np.cos(g)
        pair = (g / (1 + np.exp(-g)) + g / (1 + np.exp(g))) * v
        product = f.choices(np.column_stack([np.zeros_like(g), g, v]))["product"]
        np.testing.assert_allclose(pair, product)
        self.assertEqual(f.choose([[1, 1, 1], [1, 2, 2]] * 13), 1)
        self.assertRaises(ValueError, f.choose, [[0, 0, 0]] * 25)

    def test_retain_other_quantized_weights(self):
        import numpy as np

        import bit_tensors

        gg = bit_tensors.library()
        rng = np.random.default_rng(1401)
        raw = rng.integers(0, 256, size=(31, 220), dtype="u1")
        blocks = raw.reshape(-1, 110)
        blocks[:, 108:] = np.array([0.0008], dtype="<f2").view("u1")
        goal = rng.normal(size=31)
        for j in range(0, 512, 16):
            pair = [j, j + 15]
            a, x = w.replace_columns(gg, raw, pair, goal, 1)
            b, y = w.replace_columns(gg, raw, pair, goal, -1)
            c, z = w.replace_columns(gg, raw, pair, goal, 0)
            for out in (a, b, c):
                np.testing.assert_array_equal(
                    out.reshape(-1, 110)[:, 96:], blocks[:, 96:]
                )
            self.assertTrue(np.array_equal(x, y) and np.array_equal(y, z))
        self.assertRaises(ValueError, w.replace_columns, gg, raw, [15, 16], goal, 1)
        self.assertRaises(ValueError, w.replace_columns, gg, raw, [15, 15], goal, 1)

    def test_weakest_and_patch(self):
        import numpy as np

        z = np.ones((11, 32))
        z[:, 0] = 0.0
        z[:, 17:19] = 0.1
        pair, risk = w.weakest(z, np.ones(32))
        self.assertEqual(pair, [17, 18])
        self.assertLess(risk, 0.01)
        with TemporaryDirectory() as folder:
            src = Path(folder) / "before"
            dest = Path(folder) / "after"
            src.write_bytes(b"abcdefg")
            w.copy_changed(src, dest, {1: b"42", 5: b"!"})
            self.assertEqual(dest.read_bytes(), b"a42de!g")
            self.assertEqual(src.read_bytes(), b"abcdefg")
            self.assertRaises(
                ValueError, w.copy_changed, src, dest, {1: b"1234", 2: b"!"}
            )
            self.assertRaises(ValueError, w.copy_changed, src, dest, {7: b"!"})

    def test_new_files_and_rollbacks_registered(self):
        import campaign
        import rule_anchor_trial as a

        queue = list(campaign.plan())
        jobs = {job.key: job for job in queue}
        self.assertEqual(len(jobs), len(queue))
        priority = {job.key for job in t.early_jobs()}
        later = {job.key for job in t.extra_jobs()}
        self.assertFalse(priority & later)
        for job in (*t.early_jobs(), *t.extra_jobs()):
            self.assertEqual(job, jobs[job.key])
        paths = set()
        for s in w.STUDIES:
            target = s.prefix + "-25-on"
            self.assertIn(a.job(target, "direct").key, priority)
            self.assertIn(t.job(s, target, "third").key, priority)
            self.assertIn(s.reset, a.PACKED_RESETS)
            for k in s.ARMS:
                paths.add(s.model(k))
                self.assertIs(a.family(k)[0], s)
                for panel in t.PANELS:
                    self.assertIn(
                        t.marker(s, k, panel), t.job(s, s.reset, panel).requires
                    )
                for panel in a.PANELS:
                    self.assertIn(a.job(k, panel).key, jobs)
        self.assertEqual(len(paths), 12)
