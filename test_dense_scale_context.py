"""Synthetic controls for projection, duplicate constraints, weighting and file offsets."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import dense_scale_context_solve as s


class ContextTest(TestCase):
    def test_closed_form(self):
        import numpy as np
        from scipy.linalg import null_space

        rng = np.random.default_rng(381)
        x = rng.normal(size=(4, 16))
        x = np.vstack([x, x[0], x[2], x[2] * 2])
        u, n = s.span(x)
        self.assertEqual((u.shape, n), ((16, 4), 5))
        batch = rng.normal(size=(27, 16))
        gram = s.second_moment([batch[:11], batch[11:]], 16)
        np.testing.assert_allclose(gram, batch.T @ batch)
        left = rng.normal(size=(16, 3))
        right = np.linalg.qr(rng.normal(size=(8, 3)))[0].T
        right[0] *= 0.989
        out, stats = s.solve(gram, u, left, right)
        null = null_space(x)
        g = right @ right.T
        # Independent dense solve in coordinates spanning only free dimensions.
        size = null.shape[1] * 3
        system = np.kron(null.T @ gram @ null, g) + stats[0] * np.eye(size)
        target = -(null.T @ gram @ left @ g).ravel()
        exact = left + null @ np.linalg.solve(system, target).reshape(-1, 3)
        np.testing.assert_allclose(out, exact, atol=1e-8)
        np.testing.assert_allclose(x @ out, x @ left, atol=1e-9)
        self.assertLess(stats[4], 1)
        mirror = 2 * left - out
        weights = {"edit": out, "mirror": mirror, "original": left}
        totals = s.projected_energy([batch[:6], batch[6:]], weights, right)
        self.assertLess(totals["edit"], totals["original"])
        self.assertLess(totals["original"], totals["mirror"])
        for k, value in weights.items():
            self.assertAlmostEqual(
                totals[k], float(np.sum((batch @ value @ right) ** 2)), places=8
            )
        self.assertRaises(ValueError, s.span, np.eye(4))
        self.assertRaises(ValueError, s.span, x * 0)
        self.assertRaises(ValueError, s.solve, gram, u, left, right * 0.5)

    def test_whole_histories(self):
        import numpy as np

        lengths = [6, 8, 7]
        x = np.random.default_rng(421).normal(size=(sum(lengths), 4)).astype("<f4")
        with (
            TemporaryDirectory() as folder,
            patch.object(s.src, "READY", Path(folder) / "test.json"),
            patch.object(s.src.h, "width", return_value=4),
        ):
            with s.src.READY.with_suffix(".bin").open("wb") as f:
                start = 0
                for n in lengths:
                    f.write(x[start : start + n].tobytes())
                    f.write(b"Z" * s.src.TAIL)
                    start += n
            y = np.vstack([v.copy() for v in s.rows(lengths, 0, 2, 5)])
            self.assertEqual(len(y), 14)
            np.testing.assert_allclose(y[:6], x[:6] / 12**0.5, rtol=1e-6)
            np.testing.assert_allclose(y[6:], x[6:14] / 4)
            other = np.vstack([v.copy() for v in s.rows(lengths, 2, 3, 3)])
            np.testing.assert_allclose(other, x[14:] / 7**0.5, rtol=1e-6)
            self.assertRaises(ValueError, list, s.rows(lengths, 2, 2))
            self.assertRaises(ValueError, s.src.offsets, [0], 4)

    def test_stored_adapter(self):
        import numpy as np

        import dense_scale_context_fit as d

        rng = np.random.default_rng(56)
        a, b = d.b.A, d.b.B
        base = {
            a: rng.normal(size=(16, 7)).astype("f2"),
            b: rng.normal(size=(3, 16)).astype("f2"),
        }
        weights = rng.normal(size=(7, 12))
        edit = d.modify(base, weights)
        np.testing.assert_allclose(d.confirm(base, edit), weights, rtol=0.001)
        np.testing.assert_array_equal(edit[a][:4], base[a][:4])
        self.assertRaises(ValueError, d.confirm, base, {**edit, b: -base[b]})
        edit[a][0] *= -1
        self.assertRaises(ValueError, d.confirm, base, edit)

    def test_protection_requires_both_draws_and_search(self):
        import dense_scale_context_report as r

        x = {"zero": (10, 4, 0), "copy": (12, 5, 1), "evidence": (10, 5, 1)}
        a = {"zero": (5, 4), "copy": (3, 6), "evidence": (5, 4)}
        e = {"copy": 1, "mirror": 2, "evidence": 0.8}
        ok = [True] * 5
        self.assertTrue(r.passes(e, [x, x], a, ok))
        self.assertRaises(ValueError, r.passes, e, [x], a, ok)
        for bad in [(9, 5, 1), (10, 4, 2), (10, 6, 0)]:
            self.assertFalse(r.passes(e, [x, {**x, "evidence": bad}], a, ok))
        for bad in [(5, 3), (4, 8)]:
            self.assertFalse(r.passes(e, [x, x], {**a, "evidence": bad}, ok))
        self.assertFalse(r.passes({**e, "evidence": 1}, [x, x], a, ok))
        self.assertFalse(r.passes(e, [x, x], a, [False] + ok[1:]))

    def test_search_stages(self):
        import dense_scale_context_losses as l

        first = dict(enumerate(("success", "format", "source", "verdict", "success")))
        after = dict(enumerate(("later", "success", "format", "success", "source")))
        lost, gained = l.transition(first, after, set(range(4)))
        self.assertEqual((sum(lost), sum(gained)), (1, 2))
        self.assertEqual(lost[l.audit.CODES.index("later")], 1)
        self.assertEqual(gained[l.audit.CODES.index("verdict")], 1)

    def test_broader_transfer(self):
        import dense_scale_context_broad as b

        ref = {"unaided": {0}, "evidence": {1}, "games": {1}}
        goal = {**ref, "unaided": {0, 1}}
        scores = dict.fromkeys(b.ORDER, ref)
        self.assertFalse(b.passes(scores, goal))
        self.assertTrue(b.passes({**scores, "copy": goal}, goal))
        self.assertFalse(b.passes({**scores, "copy": {**goal, "games": {2}}}, goal))

    def test_refresh_keeps_previous_results(self):
        import interaction_refresh as refresh

        first = refresh.fresh.TITLE + " earlier"
        end = refresh.exchange.START + " next"
        old = f"before\n{first}\n\n| a |\n\n\n{end}\nafter"
        extra = [first, "", "| a |", "| b |", ""]
        page = refresh.render(old, extra)
        self.assertIn("| a |\n| b |", page)
        self.assertTrue(page.endswith(end + "\nafter"))
        self.assertRaises(ValueError, refresh.render, page, [first, "", "| b |"])
        self.assertRaises(ValueError, refresh.render, page + "\n" + end, extra)
        self.assertRaises(ValueError, refresh.render, page, [*extra, "### Unexpected"])
