"""Separate held subjects, prerequisite histories and full-command outcomes."""

from unittest import TestCase

import dense_three_route_report as report

p, trace, commands = report.p, report.trace, report.commands


class Routes(TestCase):
    def test_subject_targets_are_invisible_to_their_fold(self):
        import numpy as np

        rng = np.random.default_rng(325)
        h = rng.normal(size=(p.N, 36))
        y = rng.normal(size=(p.N, 5))
        alt = y.copy()
        alt[64:128] *= -1
        k = h @ h.T
        a = p.predict(k, y)
        b = p.predict(k, alt)
        np.testing.assert_array_equal(a[64:128], b[64:128])
        self.assertGreater(np.linalg.norm(a - b), 0.01)

    def test_guard_suppresses_projection_along_guard(self):
        import numpy as np

        h = np.eye(4)
        guards = np.vstack([h[0], h[0], h[3]])
        before, after = p.kernels(h, guards)
        np.testing.assert_array_equal(before, h)
        np.testing.assert_allclose(after, np.diag([0, 1, 1, 0]), atol=1e-7)

    def test_commands_require_every_token(self):
        # Synthetic command shapes. Each name has one held variant or two training variants.
        index = []
        histories = [(None, 47)] * 768
        rest = []
        for subject in range(24):
            for form in range(2 if subject < 12 else 1):
                for offset, (tag, n) in enumerate(
                    zip(commands.p.TAGS, (4, 11, 10, 10), strict=True)
                ):
                    key = subject * 32 + form * 16 + offset
                    for j in range(n):
                        section = (
                            "opening"
                            if not j
                            else "end"
                            if j == n - 1
                            else "verb"
                            if offset < 2 and j == 1
                            else "argument"
                        )
                        value = 2 if j == n - 1 else 47
                        index.append((subject, form, tag, j, section, value, key))
                        if j:
                            rest.append(value)
        pred = [47] * 768 + rest
        self.assertEqual(
            report.score(pred, index, histories), [192, 192, 48, 48, 24, 300, 48, 0, 48]
        )
        pred[-2] = 2
        self.assertEqual(report.score(pred, index, histories)[-3:], [48, 1, 47])
        self.assertRaises(ValueError, report.score, pred[:-1], index, histories)

    def test_action_capture_preserves_runtime(self):
        self.assertEqual(trace.N + len(trace.DUP), 1924)
        for n in (4, 7):
            cpp = trace.program(n)
            for token in trace.WORDS:
                self.assertIn(f"p[{token}]", cpp)
            self.assertIn(f"ffn_swiglu-{25 - n}", cpp)
            self.assertIn("std::max_element(p,p+vocab)", cpp)
            self.assertNotIn("reply.push_back", cpp)
